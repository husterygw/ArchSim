"""Model-independent coverage of the shared vector services."""

from dataclasses import replace
from pathlib import Path

import pytest

from arch_sim import ArchSim, ExecutionPlan, Unsupported, execute, lower, predict, predict_target
from arch_sim.core.codec import load
from arch_sim.core.errors import MissingEvidence
from arch_sim.operators.common.vector import VectorWork
from harness.calibrate.sm100.vector import build
from microbench.recipes.vector import OPS, PANELS

PROFILE = Path("profiles/sm100/b200/common/vector.json")


def case(op, rows=37):
    kind = "normalization" if "norm" in op else "embedding" if op == "embedding" else "elementwise"
    w = {"op": op, "rows": rows}
    if op in ("qk_norm_rope", "rope"):
        w.update(q_heads=32, kv_heads=2, head_dim=256, rope_dim=64, copy_gate=op == "qk_norm_rope")
    else:
        w.update(width=4096)
    if op == "embedding":
        w.update(vocab_size=129280)
    return {"kind": kind, "workload": w}


@pytest.mark.parametrize("op", OPS)
def test_vector_execution(op):
    q = case(op)
    plan = lower(q, profile=PROFILE)
    assert ExecutionPlan.parse(plan.export()) == plan
    ref = execute(plan, profile=PROFILE, trace="full", sensitivity=True)
    assert ref["status"] == "estimated" and ref["timeline"] and ref["counterfactuals"]
    assert ref["parameter_count"] == len(set(ref["parameters"])) <= 6
    assert set(ref["parameters"]) == ref["counterfactuals"].keys()
    fast = predict(q, profile=PROFILE, solver="exact_fast")
    assert ref["latency_us"] == pytest.approx(fast["latency_us"], rel=1e-12)
    for key in ("plan_hash", "work", "traffic", "state_delta", "geometry", "parameters"):
        assert ref[key] == fast[key], key
    sim = ArchSim()
    assert sim.latency(q) == pytest.approx(ref["latency_us"] * 1e-6)
    assert sim.latency(q) > 0 and sim.cache_info().hits == 1
    assert execute(replace(plan, recipe_id="foreign"), profile=PROFILE)["status"] == "invalid"


@pytest.mark.parametrize("target", ["b200", "b300_148", "b300_160", "dv100p", "dv105"])
def test_transfer(target, monkeypatch):
    monkeypatch.setenv("ARCHSIM_DISABLE_NATIVE", "1")
    sim = ArchSim(target, scenario=True, cache_size=0)
    for op in OPS:
        q = case(op, 8192)
        result = predict_target(
            q, target=target, source_profile=PROFILE, scenario=True, solver="exact_fast"
        )
        assert result["status"] == "estimated"
        assert result["solver_info"]["backend"] == "python"
        assert result["latency_us"] == pytest.approx(sim.latency(q) * 1e6)
        if target != "b200":
            assert result["transfer_kind"] == "scenario_only"
            assert result["scenario_us"]["high"] <= result["latency_us"] <= result["scenario_us"]["low"]
            assert predict_target(q, target=target, source_profile=PROFILE)["status"] == "missing_evidence"


def test_shapes_aliases_and_calibration():
    assert build() == load(PROFILE)
    sim = ArchSim()
    fused = case("gemma_add_rmsnorm")
    assert sim.norm(37, 4096, residual=True, gemma=True) == sim.latency(fused)
    assert sim.qk_norm_rope(37, 32, 2, 256, 64, copy_gate=True) == sim.latency(case("qk_norm_rope"))
    assert sim.elementwise("add", 37, 4096) == sim.latency(case("add"))
    assert sim.embedding(37, 4096, 129280) == sim.latency(case("embedding"))
    result = predict(fused, profile=PROFILE)
    assert not result["geometry"]["aliases"]
    assert {"y", "residual_out"} <= result["work"]["tensor_bytes"].keys()
    assert result["work"]["counts"]["write_bytes"] == 4 * 37 * 4096
    assert result["work"]["counts"]["rsqrt"] == 37
    assert result["work"]["counts"]["shuffle"] > 0
    q = case("embedding", 8192)
    cold = predict(q, profile=PROFILE)
    q["workload"]["unique_tokens"] = 1
    hot = predict(q, profile=PROFILE)
    assert hot["traffic"]["hbm_bytes"] < cold["traffic"]["hbm_bytes"]
    assert hot["traffic"]["l2_bytes"] == cold["traffic"]["l2_bytes"]
    assert hot["work"]["tensor_bytes"]["weight"] == 129280 * 4096 * 2
    assert hot["work"]["counts"]["read_bytes"] == 8192 * (4096 * 2 + 8)


def test_reject_invalid():
    sim = ArchSim()
    for n in (True, 0, -1, 1.5):
        with pytest.raises(ValueError):
            sim.norm(n, 128)
    with pytest.raises(ValueError):
        sim.norm(1, 128, gemma=1)
    with pytest.raises(ValueError):
        sim.qk_norm_rope(2, 8, 3, 128, 64)
    with pytest.raises(ValueError):
        sim.qk_norm_rope(2, 8, 2, 128, 77)
    with pytest.raises(Unsupported):
        sim.embedding(3, 8192, 1 << 30)
    with pytest.raises(ValueError):
        sim.embedding(3, 128, 32, unique_tokens=4)
    with pytest.raises(Unsupported):
        sim.elementwise("missing", 10, 512)
    with pytest.raises(ValueError):
        sim.elementwise("add", 37, 128, gated=True)
    assert (
        predict(case("add"), profile=PROFILE.with_name("production.json"))["status"] == "missing_evidence"
    )
    assert predict(dict(case("add"), precision="fp16"), profile=PROFILE)["status"] == "unsupported"
    assert predict(dict(case("add"), boundary="module"), profile=PROFILE)["status"] == "unsupported"
    assert predict(case("add"), profile=PROFILE, solver="approx_fast")["status"] == "unsupported"


@pytest.mark.parametrize("op", ["silu_mul", "silu_mul_clamp", "situ_mul", "swiglu_oai", "rope"])
def test_backend_boundaries(op):
    q = case(op, 32)
    if op == "rope":
        q["workload"].update(q_heads=64, kv_heads=8, head_dim=128, rope_dim=128)
    else:
        q["workload"]["width"] = 1536
    sim = ArchSim()
    default = sim.latency(q)
    q["workload"]["backend"] = "inductor"
    assert sim.latency(q) == default
    a = predict(q, profile=PROFILE)
    assert a["geometry"]["dispatch"] == "observed_grid"
    q["workload"]["backend"] = "vllm_c"
    b = predict(q, profile=PROFILE)
    assert a["selection"] != b["selection"] and a["plan_hash"] != b["plan_hash"]
    assert sim.latency(q) == pytest.approx(b["latency_us"] * 1e-6)
    if op == "rope":
        assert a["geometry"]["launches"] == 2 and b["geometry"]["launches"] == 1
        assert b["geometry"]["aliases"] == {"rotated_qk": "qkv"}
    q["workload"]["backend"] = "unknown"
    with pytest.raises(Unsupported):
        sim.latency(q)


def test_strided_memory_and_dispatch():
    q = case("qk_norm_rope", 4096)
    ref = predict(q, profile=PROFILE, sensitivity=True)
    assert "strided" in ref["parameters"] and "hbm" not in ref["parameters"]
    assert ref["counterfactuals"]["strided"]["speedup"] > 1
    q = case("silu_mul")
    q["workload"]["width"] = 12345
    assert predict(q, profile=PROFILE)["geometry"]["dispatch"] == "inferred"


@pytest.mark.parametrize(
    "op,backend,extra",
    [
        ("add", None, ""),
        ("embedding", None, "dependent_us"),
        ("silu_mul", "inductor", "cta_per_sm"),
        ("rope", "inductor", "cta_per_sm"),
        ("add_rmsnorm", None, "cta_per_sm row_us dependent_us"),
        ("qk_norm_rope", None, "cta_per_sm row_us dependent_us"),
        ("silu_mul", "vllm_c", "cta_per_sm row_us dependent_us alu"),
        ("rope", "vllm_c", "cta_per_sm row_us dependent_us alu"),
    ],
)
def test_service_budget(op, backend, extra):
    q = case(op, 16384)
    if backend:
        q["workload"]["backend"] = backend
    r = predict(q, profile=PROFILE, sensitivity=True)
    memory = "strided" if op == "qk_norm_rope" else "hbm"
    keys = {"launch_us", "l2", memory, *extra.split()}
    assert set(r["parameters"]) == r["counterfactuals"].keys() == keys
    assert all(x["speedup"] >= 1 - 1e-12 for x in r["counterfactuals"].values())
    if op == "add":
        resident = predict(case("add", 1), profile=PROFILE)
        assert resident["parameters"] == ["l2", "launch_us"]
        assert resident["latency_us"] == pytest.approx(
            load(PROFILE)["params"]["launch_us"] + resident["lanes_us"]["l2"]
        )


def test_compact_dispatch_and_panels():
    doc = load(PROFILE)
    assert set(doc["params"]) == {
        "launch_us",
        "l2",
        "hbm",
        "strided",
        "row_us",
        "dependent_us",
        "cta_per_sm",
        "alu",
    }
    table = doc["dispatch"]
    assert len(table["layouts"]) == 8
    assert sum(map(len, table["routes"].values())) == 60
    grid = VectorWork(32, 4096)
    for op, widths in table["routes"].items():
        for key, index in widths.items():
            assert grid.layout(table, op, key) == table["layouts"][index]
    for invalid in (-1, True, len(table["layouts"])):
        table["routes"]["silu_mul"]["4096"] = invalid
        with pytest.raises(MissingEvidence):
            grid.layout(table, "silu_mul", "4096")
    rows = [n for panel in PANELS.values() for n in panel]
    assert len(set(rows)) == len(rows)
