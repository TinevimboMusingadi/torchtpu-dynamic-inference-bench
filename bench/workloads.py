"""Seeded request traces. Both devices replay the same JSON, so TPU and GPU see identical work.

A trace is a list of batches; each batch lists its prompt lengths and how many tokens to generate.
Prompt tokens are random ids drawn from a per-request seed (content doesn't matter for speed, and greedy
decoding of the same ids must give the same tokens in every mode, which is what the correctness check uses).
"""
from __future__ import annotations

import json
import math
import random
import zlib
from pathlib import Path

import torch

WORKLOADS = {
    "W1": "steady: every prompt 128 tokens, batch 32, 32 new tokens (control: no dynamism)",
    "W2": "varied prompt lengths (long-tailed, 16-512), batch 16, 32 new tokens",
    "W3": "varied prompt lengths and batch sizes {1,3,8,13,32}, 32 new tokens (a serving queue)",
    "W4": "varied prompt lengths and new-token counts (16-128), batch 16",
}
MAX_LEN = 512
TOKEN_LOW, TOKEN_HIGH = 1000, 100000   # ordinary vocabulary ids, clear of special tokens


def _length(rng: random.Random) -> int:
    return int(min(MAX_LEN, max(16, rng.lognormvariate(math.log(120), 0.9))))


def make_trace(name: str, n_batches: int = 60, seed: int = 0) -> dict:
    rng = random.Random(f"{name}-{seed}")
    batches = []
    for _ in range(n_batches):
        if name == "W1":
            B, lens, n = 32, [128] * 32, 32
        elif name == "W2":
            B, n = 16, 32
            lens = [_length(rng) for _ in range(B)]
        elif name == "W3":
            B, n = rng.choice([1, 3, 8, 13, 32]), 32
            lens = [_length(rng) for _ in range(B)]
        elif name == "W4":
            B = 16
            lens = [_length(rng) for _ in range(B)]
            n = int(min(128, max(16, rng.lognormvariate(math.log(40), 0.6))))
        else:
            raise ValueError(f"unknown workload {name}")
        batches.append({"lens": lens, "n_new": n})
    return {"name": name, "description": WORKLOADS[name], "seed": seed, "batches": batches}


def request_ids(trace: dict, b: int, row: int) -> list[int]:
    """Deterministic prompt token ids for request `row` of batch `b`."""
    # zlib.crc32, not hash(): Python's string hashing is randomised per process
    g = torch.Generator().manual_seed(zlib.crc32(f"{trace['seed']}-{trace['name']}-{b}-{row}".encode()))
    n = trace["batches"][b]["lens"][row]
    return torch.randint(TOKEN_LOW, TOKEN_HIGH, (n,), generator=g).tolist()


def save_trace(trace: dict, folder: str | Path = "data/traces") -> Path:
    path = Path(folder) / f"{trace['name']}_seed{trace['seed']}_{len(trace['batches'])}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, indent=1))
    return path


def load_trace(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
