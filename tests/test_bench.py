"""CPU tests for the benchmark machinery. The point: every mode must compute the same thing, so speed differences
between modes are differences in execution, not in the work done."""
import torch

from bench import compiles
from bench.generate import DynamicGenerator, StaticGenerator, hf_generate
from bench.model import Batch, bucket, make_batch
from bench.workloads import make_trace, request_ids

TRACE = make_trace("W3", n_batches=6, seed=0)


def _reqs(b):
    return [request_ids(TRACE, b, r) for r in range(len(TRACE["batches"][b]["lens"]))]


def _batch_with_rows(min_rows=2):
    return next(b for b in range(len(TRACE["batches"])) if len(TRACE["batches"][b]["lens"]) >= min_rows)


def _alone(lm, req, n):
    batch = make_batch([req], n, lm.pad_id, lm.device, "exact")
    return StaticGenerator(lm, *batch.shape)(batch.input_ids, batch.attention_mask, batch.position_ids)[0].tolist()


def test_traces_are_deterministic():
    assert make_trace("W2", 5, seed=1) == make_trace("W2", 5, seed=1)
    assert make_trace("W2", 5, seed=1) != make_trace("W2", 5, seed=2)
    assert request_ids(TRACE, 0, 0) == request_ids(make_trace("W3", 6, seed=0), 0, 0)
    assert len(request_ids(TRACE, 1, 0)) == TRACE["batches"][1]["lens"][0]


def test_bucket_and_padding_waste():
    assert bucket(1, (1, 8)) == 1 and bucket(3, (1, 8)) == 8
    b = make_batch([[5] * 10, [6] * 30], 20, pad_id=0, device="cpu", padding="bucket")
    assert b.shape == (8, 32, 32) and b.n_real == 2
    assert b.useful_tokens == 10 + 30 + 2 * 20
    assert b.computed_tokens == 8 * (32 + 32)
    assert b.attention_mask[0].sum() == 10 and b.attention_mask[2].sum() == 10   # dummy row copies row 0


def test_bucketed_batch_matches_each_request_alone(lm):
    b = _batch_with_rows()
    reqs, n = _reqs(b), TRACE["batches"][b]["n_new"]
    batch = make_batch(reqs, n, lm.pad_id, lm.device, "bucket")
    out = StaticGenerator(lm, *batch.shape)(batch.input_ids, batch.attention_mask, batch.position_ids)
    for r, req in enumerate(reqs):
        assert out[r, :n].tolist() == _alone(lm, req, n)


def test_static_dynamic_and_hf_generate_agree(lm):
    b = _batch_with_rows()
    reqs, n = _reqs(b), TRACE["batches"][b]["n_new"]
    batch = make_batch(reqs, n, lm.pad_id, lm.device, "exact")
    static = StaticGenerator(lm, *batch.shape)(batch.input_ids, batch.attention_mask, batch.position_ids)
    dynamic = DynamicGenerator(lm)(batch.input_ids, batch.attention_mask, batch.position_ids, n)
    hf = hf_generate(lm, batch.input_ids, batch.attention_mask, n)
    assert torch.equal(static, dynamic)
    assert torch.equal(static, hf)


def test_compiled_static_step_matches_eager_and_counts_one_graph_per_shape(lm):
    compiles.raise_recompile_limit()
    compiles.reset()
    shapes = []
    for b in range(3):
        reqs, n = _reqs(b), TRACE["batches"][b]["n_new"]
        batch = make_batch(reqs, n, lm.pad_id, lm.device, "exact")
        eager = StaticGenerator(lm, *batch.shape)(batch.input_ids, batch.attention_mask, batch.position_ids)
        g0 = compiles.graphs()
        comp = StaticGenerator(lm, *batch.shape, compile_backend="eager")
        out = comp(batch.input_ids, batch.attention_mask, batch.position_ids)
        assert torch.equal(out, eager)
        new = compiles.graphs() - g0
        if batch.shape in shapes:
            assert new == 0, "a shape seen before must not recompile"
        else:
            assert new >= 1, "a new shape under dynamic=False must compile"
            shapes.append(batch.shape)


def test_run_cli_smoke(tmp_path):
    from bench.run import main
    import json

    main(["--device", "cpu", "--model", "tiny", "--batches", "2", "--repeats", "1", "--check", "2",
          "--modes", "eager_exact,compile_bucket", "--workloads", "W1", "--out", str(tmp_path)])
    res = json.loads((tmp_path / "cpu_float32_na_compile_bucket_W1.json").read_text())
    assert "error" not in res
    assert res["correctness"]["identical"] == res["correctness"]["checked"] == 2
    assert res["repeats"][0]["new_graphs"] >= 1          # W1 has one shape: compiled once ...
    assert res["repeats"][0]["batches_with_new_graphs"] == 1   # ... in the first batch only
