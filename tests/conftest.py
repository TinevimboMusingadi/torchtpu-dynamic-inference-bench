"""CPU fixtures: a tiny random Qwen3 with the real tokenizer (fast, no weights download), fp32, greedy."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def lm():
    from bench.run import tiny_lm

    return tiny_lm(torch.device("cpu"))
