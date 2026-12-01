"""Run the benchmark: replay a request trace in one or more modes, time every batch, count compiles, check outputs.

    python -m bench.run --modes eager_exact,compile_bucket --workloads W2,W3
    python -m bench.run --device cpu --model tiny --batches 4 --repeats 1      # smoke test, no download

Modes (shapes x execution):
    eager_exact            static KV cache, batch padded only to its longest prompt   eager
    eager_bucket           static KV cache, length/batch/new tokens padded to buckets  eager
    compile_exact          as eager_exact, decode step torch.compile(dynamic=False)    -> one compile per new shape
    compile_bucket         as eager_bucket, decode step torch.compile(dynamic=False)   -> one compile per bucket
    dyncache_eager         DynamicCache (cache and mask grow with torch.cat)           eager
    dyncache_compile_none  DynamicCache, decode step torch.compile(dynamic=None)       TorchTPU's opt-in bounded dynamism
    dyncache_compile_true  DynamicCache, decode step torch.compile(dynamic=True)       unsupported on TorchTPU (recorded)
    hf_generate            model.generate() with defaults                              out-of-the-box baseline
Each repeat replays the whole trace: repeat 1 includes compiles ("cold"), later repeats show the warm state.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import torch

from . import compiles
from .device import Timer, env_stamp, get_device, set_eager_mode
from .generate import DynamicGenerator, StaticGenerator, hf_generate
from .model import DEFAULT_MODEL, LM, load, make_batch
from .workloads import WORKLOADS, make_trace, request_ids, save_trace

MODES = {
    "eager_exact": dict(kind="static", padding="exact", compile=False),
    "eager_bucket": dict(kind="static", padding="bucket", compile=False),
    "compile_exact": dict(kind="static", padding="exact", compile=True),
    "compile_bucket": dict(kind="static", padding="bucket", compile=True),
    "dyncache_eager": dict(kind="dynamic", padding="exact", compile=False),
    "dyncache_compile_none": dict(kind="dynamic", padding="exact", compile=True, dynamic=None),
    "dyncache_compile_true": dict(kind="dynamic", padding="exact", compile=True, dynamic=True),
    "hf_generate": dict(kind="hf", padding="exact", compile=False),
}


def default_backend(device: torch.device) -> str:
    return {"tpu": "tpu", "cuda": "inductor"}.get(device.type, "eager")


def kv_bytes_per_token(lm: LM) -> int:
    c = lm.model.config
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return 2 * c.num_hidden_layers * c.num_key_value_heads * head_dim * torch.finfo(lm.dtype).bits // 8


class StaticPool:
    """Static generators keyed by shape, kept within a memory budget (least recently used is dropped first)."""

    def __init__(self, lm: LM, budget_gb: float, **gen_kw):
        self.lm, self.budget, self.kw = lm, budget_gb * 1e9, gen_kw
        self.per_token = kv_bytes_per_token(lm)
        self.pool: OrderedDict = OrderedDict()
        self.created = 0

    def get(self, B: int, T: int, N: int) -> StaticGenerator:
        key = (B, T, N)
        if key in self.pool:
            self.pool.move_to_end(key)
            return self.pool[key]
        need = B * (T + N) * self.per_token
        evicted = False
        while self.pool and sum(b * (t + n) for b, t, n in self.pool) * self.per_token + need > self.budget:
            _, old = self.pool.popitem(last=False)
            del old
            evicted = True
        if evicted:   # free the old KV caches now: on TPU they otherwise pile up until allocation fails
            gc.collect()
        self.pool[key] = StaticGenerator(self.lm, B, T, N, **self.kw)
        self.created += 1
        return self.pool[key]


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else float("nan")


def run_mode(lm: LM, mode: str, trace: dict, args) -> dict:
    spec = MODES[mode]
    backend = args.backend or default_backend(lm.device)
    compiles.reset()
    pool, dyn = None, None
    if spec["kind"] == "static":
        kw = {"compile_backend": backend if spec["compile"] else None}
        if spec["compile"] and args.compile_mode:
            kw["compile_mode"] = args.compile_mode
        pool = StaticPool(lm, args.cache_gb, **kw)
    elif spec["kind"] == "dynamic":
        dyn = DynamicGenerator(lm, backend if spec["compile"] else None, spec.get("dynamic"))

    def generate(batch):
        if pool is not None:
            return pool.get(*batch.shape)(batch.input_ids, batch.attention_mask, batch.position_ids)
        if dyn is not None:
            return dyn(batch.input_ids, batch.attention_mask, batch.position_ids, batch.n_new)
        return hf_generate(lm, batch.input_ids, batch.attention_mask, batch.n_new)

    outputs, repeats = {}, []
    for rep in range(args.repeats):
        rows, t_start, truncated = [], time.perf_counter(), False
        for b, spec_b in enumerate(trace["batches"]):
            if time.perf_counter() - t_start > args.time_budget:
                truncated = True
                break
            reqs = [request_ids(trace, b, r) for r in range(len(spec_b["lens"]))]
            batch = make_batch(reqs, spec_b["n_new"], lm.pad_id, lm.device, spec["padding"])
            g0 = compiles.graphs()
            with Timer(lm.device) as t:
                toks = generate(batch)
            new_graphs = compiles.graphs() - g0
            gc.collect()   # outside the timed region: drop this batch's dynamic cache and temporaries
            rows.append({"B": batch.n_real, "B_pad": batch.shape[0], "T": max(batch.lens), "T_pad": batch.shape[1],
                         "N": batch.n_new_real, "N_pad": batch.n_new, "seconds": round(t.seconds, 5),
                         "new_graphs": new_graphs, "useful_tokens": batch.useful_tokens,
                         "computed_tokens": batch.computed_tokens,
                         "generated_tokens": batch.n_real * batch.n_new_real})
            if rep == 0 and len(outputs) < args.check:
                real = toks[:batch.n_real, :batch.n_new_real].cpu().tolist()
                for r, row in enumerate(real):
                    if len(outputs) < args.check:
                        outputs[f"{b}-{r}"] = row
        repeats.append(summarise(rows, truncated))
        print(f"[bench] {mode} {trace['name']} repeat {rep + 1}: {repeats[-1]['summary']}", flush=True)
    created = pool.created if pool else None
    return {"repeats": repeats, "outputs": outputs, "backend": backend if spec["compile"] else None,
            "static_generators_created": created}


def free_device_memory():
    """Between modes: drop every generator and compiled graph so each mode starts with the same free memory."""
    compiles.reset()
    gc.collect()


def summarise(rows: list[dict], truncated: bool) -> dict:
    total = sum(r["seconds"] for r in rows)
    gen = sum(r["generated_tokens"] for r in rows)
    steady = [r for r in rows if r["new_graphs"] == 0]
    steady_s = sum(r["seconds"] for r in steady)
    s = {
        "batches": len(rows), "truncated": truncated, "seconds": round(total, 3),
        "generated_tokens_per_s": round(gen / total, 2) if total else None,
        "p50_s": round(pct([r["seconds"] for r in rows], 0.5), 4),
        "p95_s": round(pct([r["seconds"] for r in rows], 0.95), 4),
        "new_graphs": sum(r["new_graphs"] for r in rows),
        "batches_with_new_graphs": sum(1 for r in rows if r["new_graphs"]),
        "seconds_in_batches_with_new_graphs": round(total - steady_s, 3),
        "steady_tokens_per_s": round(sum(r["generated_tokens"] for r in steady) / steady_s, 2) if steady_s else None,
        "padding_waste": round(sum(r["computed_tokens"] for r in rows) / max(1, sum(r["useful_tokens"] for r in rows)) - 1, 4),
    }
    s["summary"] = (f"{s['generated_tokens_per_s']} tok/s, p95 {s['p95_s']} s, new graphs {s['new_graphs']}, "
                    f"padding waste {s['padding_waste']:.0%}" + (" (truncated)" if truncated else ""))
    return {**s, "rows": rows}


def reference_outputs(lm: LM, trace: dict, keys: list[str]) -> dict:
    """Ground truth: each request alone (batch 1, no padding), eager, static cache, greedy."""
    ref = {}
    for key in keys:
        b, r = map(int, key.split("-"))
        n = trace["batches"][b]["n_new"]
        batch = make_batch([request_ids(trace, b, r)], n, lm.pad_id, lm.device, "exact")
        gen = StaticGenerator(lm, *batch.shape)
        ref[key] = gen(batch.input_ids, batch.attention_mask, batch.position_ids)[0, :n].cpu().tolist()
        del gen
        gc.collect()
    return ref


def compare(outputs: dict, ref: dict) -> dict:
    mism = []
    for k, row in outputs.items():
        if row != ref[k]:
            first = next((i for i, (a, b) in enumerate(zip(row, ref[k])) if a != b), min(len(row), len(ref[k])))
            mism.append({"request": k, "first_diff_token": first})
    return {"checked": len(outputs), "identical": len(outputs) - len(mism), "mismatches": mism}


def tiny_lm(device) -> LM:
    """A 4-layer random Qwen3 with the real tokenizer, for CPU smoke tests (no weights download)."""
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, padding_side="left")
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, tie_word_embeddings=True)
    return load(device=device, model=Qwen3ForCausalLM(cfg).to(device).eval(), tok=tok)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default=None, help="tpu, cuda or cpu (default: best available)")
    p.add_argument("--model", default=DEFAULT_MODEL, help='HF model id, or "tiny" for a random 4-layer Qwen3')
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--workloads", default=",".join(WORKLOADS))
    p.add_argument("--batches", type=int, default=60, help="request batches per trace")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=2, help="1 = cold only; 2+ adds warm passes")
    p.add_argument("--time-budget", type=float, default=900, help="seconds per repeat before the trace is cut short")
    p.add_argument("--check", type=int, default=8, help="requests compared against batch-1 eager reference")
    p.add_argument("--eager", default="strict", choices=["strict", "defer"], help="TorchTPU eager mode")
    p.add_argument("--backend", default=None, help="compile backend (default: tpu / inductor / eager)")
    p.add_argument("--compile-mode", default=None, help='torch.compile mode for static modes, e.g. "reduce-overhead"')
    p.add_argument("--cache-gb", type=float, default=3.0, help="memory budget for kept static KV caches")
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="")
    p.add_argument("--resume", action="store_true", help="skip modes whose result file already exists (spot VMs)")
    args = p.parse_args(argv)

    device = get_device(args.device)
    eager = set_eager_mode(args.eager)
    limits = compiles.raise_recompile_limit()
    dtype = getattr(torch, args.dtype)
    lm = tiny_lm(device) if args.model == "tiny" else load(args.model, device, dtype)
    if args.model == "tiny" and dtype != torch.float32:
        lm.model.to(dtype)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for w in args.workloads.split(","):
        trace = make_trace(w, args.batches, args.seed)
        trace_path = save_trace(trace, out_dir / "traces")
        ref = None
        for mode in args.modes.split(","):
            name = f"{device.type}_{args.dtype}_{eager.replace('/', '')}_{mode}_{w}{('_' + args.tag) if args.tag else ''}.json"
            if args.resume and (out_dir / name).exists():
                print(f"[bench] {mode} {w} skipped (result exists)", flush=True)
                continue
            res = {"env": env_stamp(device), "args": vars(args), "eager_mode": eager, "recompile_limits": limits,
                   "mode": mode, "mode_spec": MODES[mode], "workload": w, "trace": str(trace_path.name)}
            try:
                r = run_mode(lm, mode, trace, args)
                if ref is None:
                    ref = reference_outputs(lm, trace, list(r["outputs"]))
                res.update(r, correctness=compare(r.pop("outputs"), ref))
                res.pop("outputs", None)
                print(f"[bench] {mode} {w} correctness: {res['correctness']['identical']}/{res['correctness']['checked']}",
                      flush=True)
            except Exception as e:  # an unsupported mode is a result too (e.g. dynamic=True on TorchTPU)
                res["error"] = f"{type(e).__name__}: {e}"[:2000]
                res["traceback"] = traceback.format_exc()[-4000:]
                print(f"[bench] {mode} {w} ERROR {res['error'][:300]}", flush=True)
            free_device_memory()
            (out_dir / name).write_text(json.dumps(res, indent=1))
    print("[bench] done", flush=True)


if __name__ == "__main__":
    main()
