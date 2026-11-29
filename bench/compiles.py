"""Count compiled graphs, so every timed batch can say whether it triggered a (re)compile.

Uses torch._dynamo's counters (the same ones llm-steering-tpu's bench used). The recompile limit is raised so a
shape-changing workload keeps recompiling instead of silently falling back to eager after a few shapes; that
fallback would make a "compiled" mode quietly measure eager speed.
"""
from __future__ import annotations

RECOMPILE_LIMIT = 1024


def raise_recompile_limit(limit: int = RECOMPILE_LIMIT) -> dict:
    import torch._dynamo as dynamo

    set_to = {}
    for name in ("recompile_limit", "cache_size_limit", "accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(dynamo.config, name):
            setattr(dynamo.config, name, limit)
            set_to[name] = limit
    return set_to


def graphs() -> int:
    from torch._dynamo.utils import counters

    return int(counters["stats"]["unique_graphs"])


def reset() -> None:
    import torch._dynamo as dynamo

    dynamo.reset()
