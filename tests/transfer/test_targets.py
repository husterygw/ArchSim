"""Target structure and causality. No target times are used as a truth set."""

from copy import deepcopy
from math import log

import pytest
from conftest import ROOT

from arch_sim import predict, predict_target
from arch_sim.core.codec import load
from arch_sim.core.errors import MissingEvidence
from arch_sim.operators.common import Unsupported
from arch_sim.transfer.mapping import (
    check_footprint,
    hardware,
    inventory,
    map_profile,
    resolve,
    source_profile,
)
from arch_sim.transfer.solve import compute, templates

PATH = ROOT / "profiles/sm100/b200/common/fixed.json"


def example(name):
    return load(ROOT / f"configs/workloads/{name}.json")


def run(p, device="dv105", **kwargs):
    r = predict_target(p, target=device, source_profile=PATH, scenario=True, **kwargs)
    assert r["status"] == "estimated", r.get("reason")
    return r


def matrix(m, n, k, cache="hot", stages=3):
    return {"kind": "gemm", "workload": {"m": m, "n": n, "k": k, "cache": cache, "stages": stages}}


@pytest.mark.parametrize("kind", ["gemm", "attention", "moe"])
def test_identity(kind):
    p = example(kind)
    r = run(p, "b200")
    original = predict(p, profile=PATH)
    for key in (
        "plan_hash",
        "profile_hash",
        "latency_us",
        "work",
        "traffic",
        "state_delta",
        "resources",
        "parameters",
    ):
        assert r[key] == original[key]
    assert r["speedup_vs_b200"] == 1 and r["transfer_kind"] == "source_replay"


@pytest.mark.parametrize("name", ["b300", "dv100p", "dv105"])
def test_strict_and_conditional(name):
    p = example("gemm")
    r = predict_target(p, target=name, source_profile=PATH)
    assert r["status"] == "missing_evidence" and r["latency_us"] is None
    data = run(p, name)
    assert data["transfer_kind"] == "scenario_only" and data["assumptions"]
    s = data["scenario_us"]
    assert s["low"] >= s["center"] == data["latency_us"] >= s["high"]
    assert data["source_us"] == predict(p, profile=PATH)["latency_us"]
    if name.startswith("dv"):
        assert inventory()[name]["resources"] is None
        assert data["device"]["assumed_resources_from"] == "b200"
    for kind in ("production_gemm", "production_dsa", "production_moe"):
        rejected = predict_target(example(kind), source_profile=PATH, target=name, scenario=True)
        assert rejected["status"] == "unsupported" and rejected["latency_us"] is None


def test_mapping_units_and_provenance():
    src = source_profile(PATH)
    spec, _ = resolve("dv105", True)
    hw, doc, rules = map_profile(src, spec)
    assert hw.sm_count == 80 and hw.l2_bytes == 64 << 20
    assert len(rules) == len(src["params"]) == 49
    actual, original = doc["params"], src["params"]
    assert actual["tc_ns"] / original["tc_ns"] == pytest.approx((2250 / 148) / (300 / 80))
    assert actual["alu_ns"] / original["alu_ns"] == pytest.approx((75 / 148) / (33 / 80))
    assert actual["hbm_bytes_ns"] / original["hbm_bytes_ns"] == pytest.approx(0.6144 / 8)
    assert actual["l2_bytes_ns"] == original["l2_bytes_ns"]
    assert abs(actual["warm_window_bytes"] - original["warm_window_bytes"] * 64 / 126.5) <= 16
    assert inventory()["b200"]["l2_capacity_bytes"] - inventory()["b200"]["inventory_l2_bytes"] == 512 << 10
    unknown = deepcopy(src)
    unknown["params"]["unverified"] = 1.0
    with pytest.raises(MissingEvidence):
        map_profile(unknown, spec)


def test_reject_limits_and_unsupported_features():
    spec, _ = resolve("dv105", True)
    src = source_profile(PATH)
    with pytest.raises(Unsupported):
        hardware(dict(spec, capabilities=["sm100.fixed"]))
    with pytest.raises(MissingEvidence):
        hardware(dict(spec, resources=None))
    for key in (
        "max_threads_per_sm",
        "max_registers_per_thread",
        "registers_per_sm",
        "smem_per_block_bytes",
        "tmem_columns_per_sm",
        "max_warps_per_sm",
    ):
        with pytest.raises(Unsupported, match=key):
            check_footprint("decode", src["footprints"]["decode"], dict(spec["resources"], **{key: 1}))
    assert check_footprint("test", [64, 33, 0, 0], spec["resources"]) == 2 * 1280
    with pytest.raises(Unsupported, match="allocations"):
        compute(templates([example("moe")], PATH), src, dict(spec, memory_capacity_bytes=10))
    p = example("moe")
    p["workload"].update(schedule="static_strided", workers=81)
    assert predict_target(p, source_profile=PATH, target="dv105", scenario=True)["status"] == "unsupported"
    p["workload"]["workers"] = 150
    assert run(p, "b300")["speedup_vs_b200"] is None


def test_compute_and_memory_bounds():
    hot = run(matrix(128, 64, 2048), sensitivity=True)
    cold = run(matrix(128, 6400, 1024, "cold"), sensitivity=True)
    for r in (hot, cold):
        time = r["latency_us"]
        assert time >= r["work"]["issued_flops"] / 300e6
        assert time >= r["traffic"]["dram_fill_bytes"] / 614400
        for intervention in r["sensitivity"]["fixed_plan"].values():
            assert intervention["elasticity"] == pytest.approx(
                -log(intervention["time_us"] / time) / log(1.2)
            )
    h = hot["sensitivity"]["fixed_plan"]
    c = cold["sensitivity"]["fixed_plan"]
    assert h["tensor"]["gain_pct"] > h["hbm"]["gain_pct"] == 0
    assert c["hbm"]["gain_pct"] > c["tensor"]["gain_pct"] > 0


def test_rebuild_capacity_and_waves():
    r = run(matrix(128, 96 * 64, 512), sensitivity=True)
    sms = r["sensitivity"]["relowered"]["num_sms"]
    assert sms["value"] == 96
    assert r["plans"]["call"]["stages"]["matrix"]["waves"] == 2
    assert sms["plans"]["call"]["stages"]["matrix"]["waves"] == 1
    assert sms["plans"]["call"]["plan_hash"] != r["plan_hash"]
    assert sms["gain_pct"] > 0
    r = run(matrix(128, 6656, 3072, stages=2), sensitivity=True)
    l2 = r["sensitivity"]["relowered"]["l2_capacity_bytes"]
    assert l2["traffic"]["dram_fill_bytes"] < r["traffic"]["dram_fill_bytes"]
    assert l2["state_delta"]["resident_bytes"] <= l2["value"]
