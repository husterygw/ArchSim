"""Scalar-only attention must preserve exact work, clocks and state validation."""

from math import ceil, isclose

import pytest

from arch_sim import ArchSim, Unsupported, predict_target
from arch_sim.core.codec import load
from arch_sim.engine.reference import State
from arch_sim.operators.attention.recipes.sm100 import dispatch, runtime
from arch_sim.operators.attention.recipes.sm100.families.v41.replay import (
    TILE,
    TOPK,
    WINDOW,
    token_counts,
)
from arch_sim.registry import problem
from harness.validate.routes import ATT, TARGETS, path


@pytest.mark.parametrize("ratio", [0, 1, 2])
def test_replay_exact_token_counts(ratio):
    for begin, first in [(0, 0), (65, 0), (255, 128), (513, 513), (1023, 896), (4096, 0)]:
        selected = tiles = 0
        for pos in range(begin + 1, begin + 1537):
            count = min(TOPK, pos // ratio) if ratio else 0
            selected += count
            tiles += ceil((min(WINDOW, pos - first) + count) / TILE)
            assert token_counts(begin, pos, first, ratio) == (selected, tiles)


@pytest.mark.parametrize("target", TARGETS)
def test_live_decode_boundaries(target):
    sim = ArchSim(target, scenario=True, cache_size=0)
    for family, b, kv, lengths in [
        ("dense", 1, "fp8", (16, 17, 2560, 2561, 8191)),
        ("dense", 4, "bf16", (511, 512, 513, 1024, 1025, 1281)),
        ("dense", 8, "fp8", (15, 16, 17, 255, 256, 257, 512, 513)),
        ("mla", 2, "bf16", (31, 32, 33, 255, 256, 257, 4096)),
        ("mla", 32, "bf16", (127, 128, 129, 256)),
    ]:
        for n in lengths:
            opts = {"family": family, "phase": "decode", "kv_dtype": kv}
            rows = [{"id": str(i), "query_tokens": 1, "past_tokens": n - 1} for i in range(b)]
            q = {
                "kind": "attention",
                "boundary": "core",
                "workload": dict(opts, execution="vllm_worker", requests=rows),
            }
            ref = predict_target(
                q, target=target, scenario=True, source_profile=path(ATT), solver="reference"
            )
            value = sim.attention(**opts, batch_size=b, q_len=1, past_len=n - 1)
            assert value == sim.latency(q)
            assert isclose(value * 1e6, ref["latency_us"], rel_tol=1e-10, abs_tol=1e-9)
    assert not sim.cache_info().hits


def test_resident_layouts_and_capacity(monkeypatch):
    sim = ArchSim("dv105", scenario=True, cache_size=0)

    def unexpected(*args, **kwargs):
        pytest.fail("repeated capture dispatch or graph construction")

    for fun in ("dense", "absorbed"):
        monkeypatch.setattr(dispatch, fun, unexpected)
    monkeypatch.setattr(runtime, "graph", unexpected)
    monkeypatch.setattr(runtime, "TensorDesc", unexpected)
    for family, b in (("dense", 8), ("mla", 2)):
        opts = {"family": family, "phase": "decode", "batch_size": b, "q_len": 1}
        assert sim.attention(**opts, past_len=255) != sim.attention(**opts, past_len=256)
    monkeypatch.undo()
    row = load("data/suites/single.json")["worker/mla_paged_bf16/b2/long/cold"]
    q = problem(row["problem"])
    resident = sim._runtime
    g = runtime.lower(q, resident.worker, resident.device)
    ts, _ = runtime.allocations(q, g)
    size = sum(t.storage_bytes for t in ts)
    assert g.selection["workspace_bytes"] > 0
    resident.capacity = size
    assert sim.latency(q) > 0
    resident.capacity = size - 1
    with pytest.raises(Unsupported, match="capacity"):
        sim.latency(q)


@pytest.mark.parametrize("family", ["gdn", "kda"])
def test_speculative_state_checked_without_logs(monkeypatch, family):
    sim = ArchSim(cache_size=0)
    q = load("data/suites/single.json")[f"core/prepared/{family}_spec_2"]["problem"]
    w = q["workload"]
    row = w["requests"][0]
    row["accepted_tokens"] = 1
    w["state_versions"] = {row["id"]: {"recurrent": row["past_tokens"]}}
    actions = []
    original = State.transition

    def transition(self, action, ref, *, record):
        assert not record
        actions.append((action, ref.tensor_id))
        return original(self, action, ref, record=record)

    monkeypatch.setattr(State, "transition", transition)
    assert sim.latency(q) > 0
    assert ("commit", "r0.draft0") in actions and ("rollback", "r0.draft1") in actions
    w["state_versions"][row["id"]]["recurrent"] += 1
    with pytest.raises(ValueError, match="state version"):
        sim.latency(q)
