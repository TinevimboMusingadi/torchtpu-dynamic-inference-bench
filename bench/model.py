"""Load Qwen3, and turn a batch of variable-length requests into one left-padded batch.

Two ways to pad a batch:
  exact:  pad only to the longest prompt in the batch; batch size as it arrives  -> shapes change every batch
  bucket: pad length, batch size and new-token count up to fixed buckets         -> a handful of shapes repeat
Dummy rows added by batch bucketing copy the first real row (never an all-padding row) and are ignored in results.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
LEN_BUCKETS = (32, 64, 128, 256, 512)
BATCH_BUCKETS = (1, 8, 16, 32)
NEW_BUCKETS = (32, 64, 128)


@dataclass
class LM:
    tok: object
    model: torch.nn.Module
    device: torch.device

    @property
    def dtype(self):
        return next(self.model.parameters()).dtype

    @property
    def pad_id(self) -> int:
        return self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id


def load(model_id: str = DEFAULT_MODEL, device: torch.device | None = None, dtype=torch.float32,
         model=None, tok=None) -> LM:
    torch.set_grad_enabled(False)
    device = device or torch.device("cpu")
    if tok is None:
        tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if model is None:
        if device.type == "tpu":
            # device_map places the weights on the chip (.to("tpu") was reported to leave some on the host)
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="tpu")
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()
    return LM(tok=tok, model=model, device=device)


def bucket(n: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if n <= b:
            return b
    raise ValueError(f"{n} is larger than the largest bucket {buckets[-1]}")


@dataclass
class Batch:
    input_ids: torch.Tensor       # [B_pad, T_pad]
    attention_mask: torch.Tensor  # [B_pad, T_pad]
    position_ids: torch.Tensor    # [B_pad, T_pad]
    n_real: int                   # real rows (the rest are dummy copies of row 0)
    n_new: int                    # tokens to generate (padded in bucket mode)
    n_new_real: int               # tokens the requests asked for
    lens: list[int]               # real prompt lengths

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.input_ids.shape[0], self.input_ids.shape[1], self.n_new)

    @property
    def useful_tokens(self) -> int:
        """Prompt + generated tokens the requests actually needed."""
        return sum(self.lens) + self.n_real * self.n_new_real

    @property
    def computed_tokens(self) -> int:
        """Token positions the device actually processes (padding included)."""
        B, T, N = self.shape
        return B * (T + N)


def make_batch(requests: list[list[int]], n_new: int, pad_id: int, device, padding: str = "exact") -> Batch:
    """Left-pad a list of token-id lists into one batch. padding: "exact" or "bucket"."""
    lens = [len(r) for r in requests]
    T, B, N = max(lens), len(requests), n_new
    if padding == "bucket":
        T, B, N = bucket(T, LEN_BUCKETS), bucket(B, BATCH_BUCKETS), bucket(n_new, NEW_BUCKETS)
    elif padding != "exact":
        raise ValueError(padding)
    rows = requests + [requests[0]] * (B - len(requests))
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, T - len(r):] = torch.tensor(r, dtype=torch.long)
        mask[i, T - len(r):] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return Batch(ids.to(device), mask.to(device), pos.to(device), len(requests), N, n_new, lens)
