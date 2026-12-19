"""Check scalar predictions against the independent, frozen diagnostic results."""

from copy import deepcopy
from math import isclose
from pathlib import Path

import pytest

from arch_sim import ArchSim, MissingEvidence, Unsupported, predict
from arch_sim.core.codec import load
from harness.validate.routes import TARGETS, path


@pytest.mark.parametrize("target", TARGETS)
def test_resident_suite(target):
    sim = ArchSim(target, scenario=target != "b200")
    for key, row in load("data/suites/single.json").items():
        expected = row["targets"][target]
        q = row["problem"]
        before = deepcopy(q)
        if expected["status"] == "estimated":
            value = sim.latency(q)
            assert isclose(value * 1e6, expected["latency_us"], rel_tol=1e-10, abs_tol=1e-9), key
            assert sim.latency(q) == value
        else:
            error = {"missing_evidence": MissingEvidence, "unsupported": Unsupported}[expected["status"]]
            with pytest.raises(error):
                sim.latency(q)
        assert q == before


def test_device_selection_and_unsupported_profiles():
    with pytest.raises(MissingEvidence):
        ArchSim("b300")
    with pytest.raises(Unsupported):
        ArchSim("h200", scenario=True)
    with pytest.raises(ValueError):
        ArchSim("dv105", scenario=1)
    assert ArchSim("b300_160", scenario=True).device == ArchSim("b300", scenario=True).device
    with pytest.raises(Unsupported):
        ArchSim("dv105", scenario=True).latency(load("configs/workloads/family_v41.json"))


def test_hot_path_without_reads_or_parameter_audits(monkeypatch):
    from arch_sim.operators.recipes import recipes

    sim = ArchSim("dv105", scenario=True, cache_size=0)
    q = load("configs/workloads/production_gemm.json")

    def unexpected(*args, **kwargs):
        pytest.fail("reloaded disk data or ran parameter interventions")

    monkeypatch.setattr(Path, "read_bytes", unexpected)
    monkeypatch.setattr(recipes().attention, "parameters", unexpected)
    monkeypatch.setattr(recipes().families, "active", unexpected)
    assert sim.latency(q) > 0
    assert (
        sim.attention(
            family="deepseek_v4",
            boundary="module",
            phase="decode",
            variant="csa",
            batch_size=1,
            q_len=1,
            past_len=4096,
        )
        > 0
    )
    for _ in range(2):
        assert sim.gemm(128, 4096, 7168, dtype="fp8") > 0
        assert sim.attention(family="dense", phase="decode", batch_size=8, q_len=1, past_len=4095) > 0
        assert (
            sim.moe(
                num_tokens=512,
                hidden_size=4608,
                intermediate_size=2048,
                global_num_experts=6,
                topk=2,
                dtype="fp8",
                distribution="balanced",
            )
            > 0
        )
    assert sim.cache_info() == (0, 8, 0, 0)


def test_lru_eviction_types_and_isolation():
    sim = ArchSim(cache_size=2)

    def cost(m):
        return sim.gemm(m, 4096, 7168, dtype="fp8")

    first = cost(1)
    cost(2)
    assert first == cost(1)
    cost(3)
    cost(2)
    assert sim.cache_info() == (1, 4, 2, 2)
    with pytest.raises(ValueError):
        cost(2.0)
    assert sim.cache_info().currsize == 2
    sim.clear_cache()
    assert sim.cache_info() == (0, 0, 2, 0)
    assert first != ArchSim("dv105", scenario=True).gemm(1, 4096, 7168, dtype="fp8")
    assert sim.cache_info().hits == 0


def test_page_identity_and_state_validation():
    sim = ArchSim()
    w = {"family": "dense", "phase": "decode", "cache": "warm"}
    uniform = sim.attention(**w, batch_size=8, q_len=1, past_len=31)
    rows = [
        {"id": str(i), "query_tokens": 1, "past_tokens": 31, "pages": [2 * i, 2 * i + 1]} for i in range(8)
    ]
    assert sim.attention(**w, requests=rows) == uniform
    rows[1]["pages"][0] = 0
    shared = sim.attention(**w, requests=rows)
    assert shared == sim.attention(**w, requests=rows)
    assert sim.cache_info().hits == 1
    rows[1]["pages"][1] = 0
    with pytest.raises(ValueError):
        sim.attention(**w, requests=rows)
    rows[1].update(past_tokens=30)
    with pytest.raises(ValueError, match="invalid physical page table"):
        sim.attention(**w, requests=rows)
    rows[1]["pages"][1] = 3
    assert sim.attention(**w, requests=rows) > 0
    q = load("configs/workloads/family_v4.json")
    assert sim.latency(q) > 0
    q["workload"]["state_versions"] = {"0": {}}
    with pytest.raises(ValueError, match="state version"):
        sim.latency(q)


def test_rank_local_routing_and_cache_keys():
    sim = ArchSim()
    options = {
        "num_tokens": 64,
        "hidden_size": 4608,
        "intermediate_size": 2048,
        "global_num_experts": 256,
        "topk": 2,
        "ep": 8,
        "dtype": "fp8_block",
    }
    hist = [2] * 32
    t = sim.moe(**options, rank=1, histogram=hist)
    row = load("data/suites/single.json")["expert/fp8_block/32/balanced/automatic"]["problem"]
    row["workload"]["expert_offset"] = 32
    ref = predict(row, profile=path("moe/fp8_block"))
    assert t * 1e6 == pytest.approx(ref["latency_us"])
    assert t == sim.moe(**options, rank=0, histogram=hist)
    hist[0], hist[1] = 4, 0
    assert sim.moe(**options, rank=1, histogram=hist) > 0
    assert sim.cache_info().hits == 0
    with pytest.raises(MissingEvidence):
        sim.moe(**options)
    with pytest.raises(ValueError):
        sim.moe(**options, rank=8, histogram=hist)
    with pytest.raises(ValueError):
        sim.moe(**options, histogram=hist, distribution="balanced")
