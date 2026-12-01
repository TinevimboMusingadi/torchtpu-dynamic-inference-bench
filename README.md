# TorchTPU dynamic-shape inference benchmark

**Question.** How well does TorchTPU handle LLM inference when shapes keep changing (prompt lengths, batch sizes,
generation lengths), and how does that compare with a GPU running the same PyTorch code?

The question came out of [Batched LLM Steering on TPU](https://github.com/TinevimboMusingadi/llm-steering-tpu).
That project avoided dynamic shapes on purpose: padding buckets, a fixed batch size and a static KV cache gave
**1 compiled graph and 0 recompiles** across every sweep. This repo measures what happens when you *don't* do that,
and how much of the cost padding and compiling buy back.

> Status: both runs done for W1-W3 in fp32, same traces (byte-identical trace JSON). Combined table:
> [`results/REPORT.md`](results/REPORT.md); per device: [`results/tpu/`](results/tpu/REPORT.md) (TPU v5e-1, Strict +
> DeferAndFuse + bf16) and [`results/gpu/`](results/gpu/REPORT.md) (NVIDIA L4 on a 4-vCPU g2-standard-4, inductor).
> Not run on GPU: CUDA graphs and bf16 (the VM's time cap ran out). Several GPU compiled modes hit the 240 s per-pass
> budget while inductor was still compiling; those rows are marked "cut at N batches".
> `results/tpu_before_memory_fix/` keeps the first TPU attempt, where old KV caches piled up and every W3 mode ran out
> of memory (fixed in `bench/run.py`).

## What is measured

Qwen3-0.6B, greedy decoding, replaying the same seeded request trace on every device and mode:

| metric | meaning |
|---|---|
| generated tokens/s | tokens the requests asked for, divided by wall time (sync before and after every batch) |
| p50 / p95 latency | per request batch |
| graphs compiled | cold pass (first replay of the trace) and warm pass (later replays) |
| padding waste | token positions computed ÷ token positions needed − 1 |
| outputs = reference | greedy tokens equal each request run alone (batch 1, no padding, eager) |

### Workloads (`bench/workloads.py`)

| id | prompts | batch | new tokens |
|---|---|---|---|
| W1 | all 128 tokens | 32 | 32 (control: nothing dynamic) |
| W2 | long-tailed, 16–512 | 16 | 32 |
| W3 | long-tailed, 16–512 | one of 1, 3, 8, 13, 32 | 32 (a serving queue) |
| W4 | long-tailed, 16–512 | 16 | 16–128 |

### Modes (`bench/run.py`)

| mode | KV cache and shapes | execution |
|---|---|---|
| `eager_exact` | static cache, batch padded to its longest prompt only | eager |
| `eager_bucket` | static cache, length / batch / new tokens padded to buckets | eager |
| `compile_exact` | as `eager_exact` | decode step `torch.compile(dynamic=False)`: one compile per new shape |
| `compile_bucket` | as `eager_bucket` | decode step `torch.compile(dynamic=False)`: one compile per bucket |
| `dyncache_eager` | `DynamicCache` (grows with `torch.cat`) | eager |
| `dyncache_compile_none` | `DynamicCache` | `torch.compile(dynamic=None)`: TorchTPU's opt-in bounded dynamism |
| `dyncache_compile_true` | `DynamicCache` | `torch.compile(dynamic=True)`: documented as unsupported on TorchTPU; the error is recorded |
| `hf_generate` | `model.generate()` defaults | the out-of-the-box baseline |

On TPU the eager modes also run under DeferAndFuse. On GPU the compile backend is inductor, plus an extra run of
`compile_bucket` with CUDA graphs (`mode="reduce-overhead"`), so the GPU baseline is a strong one, not a straw man.

## What the TorchTPU docs say (0.2.0, read 2026-11-29)

- `torch.compile(..., dynamic=True)` is not supported (raises `NotImplementedError`); TorchTPU changes the default
  to `dynamic=False`. `dynamic=None` opts into **experimental bounded dynamism**, optionally with
  `torch._dynamo.mark_dynamic(t, dim, min=..., max=...)`; at most 8 buckets per trace, no data-dependent shapes.
  [Dynamic shapes](https://torchtpu.readthedocs.io/en/0.2.0/dynamic_shapes/)
- `dynamic=False` with a growing `torch.cat` KV cache recompiles on every generated token; the documented LLM
  patterns are a static cache with `dynamic=False`, or a dynamic cache with `dynamic=None`.
  [Muse Glimmer 30B case study](https://torchtpu.readthedocs.io/en/0.2.0/case_studies_muse_glimmer_30b_inference/)
- Eager modes: `torch.tpu.EagerMode.DEFER_NEVER` (Strict, default), `DEFER_AND_FUSE` (`TORCH_TPU_DEFER_AND_FUSE=1`).
  [Execution model](https://torchtpu.readthedocs.io/en/0.2.0/torchtpu_execution_model/)
- First-class dynamic shapes in `torch.compile` are on the roadmap.
  [Google Developers Blog](https://developers.googleblog.com/torchtpu-running-pytorch-natively-on-tpus-at-google-scale/)

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests                                    # CPU, tiny random Qwen3, ~2 min
python -m bench.run --device cpu --model tiny --batches 3 --repeats 1      # smoke test, every mode
# add --resume to skip modes that already have a result file (useful on spot VMs)
```

TPU VM (v5e-1):
```bash
python -m venv ~/venv && . ~/venv/bin/activate
pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
nohup bash scripts/run_tpu.sh > logs/run.log 2>&1 &
```
GPU VM:
```bash
python -m venv ~/venv && . ~/venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
nohup bash scripts/run_gpu.sh > logs/run.log 2>&1 &
```
Then `python scripts/report.py results/tpu results/gpu --out results` writes `results/REPORT.md` and the figures.

Knobs: `BATCHES` (request batches per trace, default 40) and `BUDGET` (seconds per pass before a trace is cut
short, default 600) keep runs inside a fixed VM budget. Truncated passes are marked in the report.

## Fairness rules

- Same model weights, same trace JSON, same bucket sizes on both devices.
- Sync before and after every timed batch; cold (compiles included) and warm passes reported separately.
- Every mode generates exactly the requested number of tokens per row (no early stop), so the work is identical.
- The recompile limit is raised to 1,024 so a compiled mode can't silently fall back to eager after a few shapes.
- bf16 on TPU keeps batches ≤ 128 rows (a known issue at 256 rows, see the steering repo); ours never exceed 32.

## What this is not

One TPU v5e chip against one GPU, a 0.6B model, plain PyTorch + Hugging Face. No vLLM, TensorRT-LLM, paged attention
or continuous batching, so it says nothing about the best possible serving stack on either side. Hourly prices
for both machines will be stated next to the results.

## Layout

```
bench/device.py     device pick (tpu > cuda > cpu), sync, Timer, TorchTPU eager mode, env stamp
bench/model.py      model loading, exact vs bucketed left-padding
bench/generate.py   static-cache generator, DynamicCache generator, model.generate wrapper
bench/workloads.py  seeded traces W1-W4
bench/compiles.py   graph counter and recompile limit
bench/run.py        the benchmark CLI
scripts/            run_tpu.sh, run_gpu.sh, report.py
tests/              CPU tests: every mode computes the same tokens; compile counting works
```

The device helpers and the static-cache generator are adapted from
[llm-steering-tpu](https://github.com/TinevimboMusingadi/llm-steering-tpu) (`batched_steering/device.py`,
`batched_steering/generate.py`).

## Licence

MIT
