"""Greedy generation, three ways.

StaticGenerator   static KV cache sized for one (batch, prompt, new) shape; cache positions are device tensors, so a
                  compiled decode step sees the same program every step. Ported from llm-steering-tpu
                  (batched_steering/generate.py). With dynamic=False this is the "static shapes" recipe.
DynamicGenerator  Hugging Face DynamicCache: the cache and the attention mask grow by one token per step (torch.cat),
                  so every decode step has a new shape. This is how most PyTorch inference code is written.
hf_generate       model.generate(), the out-of-the-box baseline.

All three generate exactly n_new tokens per row (no early stop), so every mode does the same amount of work.
"""
from __future__ import annotations

import torch
from transformers import DynamicCache, StaticCache


def greedy(logits: torch.Tensor) -> torch.Tensor:
    return logits.float().argmax(-1)


class StaticGenerator:
    def __init__(self, lm, batch_size: int, prompt_len: int, n_new: int,
                 compile_backend: str | None = None, compile_mode: str | None = None):
        self.lm, self.B, self.T, self.N = lm, batch_size, prompt_len, n_new
        self.max_len = prompt_len + n_new
        self.cache = StaticCache(config=lm.model.config, max_cache_len=self.max_len)
        self.mask = torch.zeros(batch_size, self.max_len, dtype=torch.long, device=lm.device)
        self.tokens = torch.zeros(batch_size, n_new, dtype=torch.long, device=lm.device)
        self.cache_pos = torch.arange(self.max_len, device=lm.device)
        self.step = self.decode_step
        if compile_backend:   # compile only the 1-token decode step; prefill stays eager (it runs once per batch)
            kw = {"mode": compile_mode} if compile_mode else {}
            self.step = torch.compile(self.decode_step, backend=compile_backend, dynamic=False, **kw)

    def _forward(self, ids, pos, cache_pos):
        out = self.lm.model(input_ids=ids, attention_mask=self.mask, position_ids=pos, cache_position=cache_pos,
                            past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1]

    def decode_step(self, nxt, pos, cache_pos):
        return self._forward(nxt[:, None], pos, cache_pos)

    @torch.no_grad()
    def __call__(self, input_ids, attention_mask, position_ids) -> torch.Tensor:
        B, T = input_ids.shape
        assert (B, T) == (self.B, self.T), f"generator built for {(self.B, self.T)}, got {(B, T)}"
        self.cache.reset()
        self.mask.zero_()
        self.mask[:, :T] = attention_mask
        logits = self._forward(input_ids, position_ids, self.cache_pos[:T])   # prefill
        pos = position_ids[:, -1:] + 1
        for i in range(self.N):
            nxt = greedy(logits)
            self.tokens[:, i] = nxt
            if i == self.N - 1:
                break
            self.mask[:, T + i] = 1
            logits = self.step(nxt, pos, self.cache_pos[T + i:T + i + 1])
            pos = pos + 1
        return self.tokens.clone()


class DynamicGenerator:
    """One instance serves every shape. dynamic: None (TorchTPU's opt-in bounded dynamism), True, or False."""

    def __init__(self, lm, compile_backend: str | None = None, dynamic: bool | None = None):
        self.lm = lm
        self.step = self._forward
        if compile_backend:
            self.step = torch.compile(self._forward, backend=compile_backend, dynamic=dynamic)

    def _forward(self, ids, mask, pos, cache):
        out = self.lm.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                            past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1]

    @torch.no_grad()
    def __call__(self, input_ids, attention_mask, position_ids, n_new: int) -> torch.Tensor:
        cache = DynamicCache(config=self.lm.model.config)
        logits = self._forward(input_ids, attention_mask, position_ids, cache)   # prefill (eager)
        mask, pos, toks = attention_mask, position_ids[:, -1:] + 1, []
        for i in range(n_new):
            nxt = greedy(logits)
            toks.append(nxt)
            if i == n_new - 1:
                break
            mask = torch.cat([mask, mask.new_ones(mask.shape[0], 1)], dim=1)
            logits = self.step(nxt[:, None], mask, pos, cache)
            pos = pos + 1
        return torch.stack(toks, dim=1)


@torch.no_grad()
def hf_generate(lm, input_ids, attention_mask, n_new: int) -> torch.Tensor:
    out = lm.model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=n_new,
                            min_new_tokens=n_new, do_sample=False, pad_token_id=lm.pad_id)
    return out[:, input_ids.shape[1]:]
