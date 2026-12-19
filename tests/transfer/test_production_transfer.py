"""Production source identity, physical schedules and sealed paired diagnostics."""

from copy import deepcopy

import pytest
from conftest import ROOT

from arch_sim import predict, predict_target
from arch_sim.core.codec import load
from arch_sim.core.errors import MissingEvidence
from arch_sim.transfer.mapping import map_profile, resolve, source_profile

PROFILE = ROOT / "profiles/sm100/b200/common/production.json"


def example(kind):
    return load(ROOT / f"configs/workloads/production_{kind}.json")


def run(p, target="dv105", profile=PROFILE, **kw):
    result = predict_target(p, source_profile=profile, target=target, scenario=True, **kw)
    assert result["status"] == "estimated", result.get("reason")
    return result


@pytest.mark.parametrize(("kind", "n"), [("gemm", 10), ("dsa", 13), ("moe", 9)])
def test_replay(kind, n):
    p = example(kind)
    before = deepcopy(p)
    assert predict_target(p, source_profile=PROFILE, target="dv105")["status"] == "missing_evidence"
    b = run(p, "b200")
    native = predict(p, profile=PROFILE, mode="native_partial")
    for k in ("latency_us", "traffic", "parameters", "traffic_by_buffer", "work", "plan_hash"):
        assert b[k] == native[k]
    r = run(p)
    assert p == before and r["source_us"] == native["latency_us"]
    assert len(r["parameters"]) == n and r["target_route"] == r["selection"] == "assumed_same_template"
    assert r["source_selection"] == native["selection"]
    assert r["transfer_kind"] == "scenario_only" and r["device"]["assumed_resources_from"] == "b200"
    assert r["work"]["logical_flops"] == native["work"]["logical_flops"]
    assert r["invocations"]["call"]["peak_ctas"] <= 80
    if kind == "moe":
        assert sum(r["service_us"].values()) == pytest.approx(r["latency_us"])
        assert {s["worker_limit"] for s in r["plans"]["call"]["stages"].values()} == {80}
    else:
        assert r["cluster_slots"] == 40 and r["peak_clusters"] <= 40


def test_recorded_and_rejected():
    p = example("gemm")
    del p["workload"]["leaf"]
    assert run(p)["source_selection"] == "recorded"
    p["workload"]["m"] = 2741
    assert run(p)["source_selection"] == "inferred"
    p["workload"]["strategy"] = "strict"
    assert (
        predict_target(p, target="dv100p", source_profile=PROFILE, scenario=True)["status"]
        == "missing_evidence"
    )
    m = example("moe")
    m["workload"]["signature"] = "wrong"
    for bad in (m, [example("dsa"), p], load(ROOT / "configs/workloads/gemm.json")):
        assert (
            predict_target(bad, target="dv105", source_profile=PROFILE, scenario=True)["status"]
            == "unsupported"
        )


def test_slots_and_perturbations():
    p = example("dsa")
    p["workload"]["requests"][0]["query_tokens"] = 77
    a = run(p, "b300_148", sensitivity=True)
    b = run(p, "b300_160")
    assert run(p, "b300") == b
    assert a["cluster_slots"] == 74 and b["cluster_slots"] == 80
    assert a["work"]["counts"]["waves"] == 2 and b["work"]["counts"]["waves"] == 1
    s = a["sensitivity"]
    assert len(s["fixed_plan"]) == 7
    assert s["relowered"]["num_sms"]["plans"]["call"]["stages"]["attention"]["waves"] == 1
    assert s["relowered"]["l2_capacity_bytes"]["value"] > a["device"]["l2_capacity_bytes"]


def test_mapping_scope():
    source = source_profile(PROFILE)
    old = deepcopy(source)
    spec = resolve("dv100p", True)[0]
    rules = map_profile(source, spec)[2]
    assert old == source and len(rules) == len(source["params"])
    for name, factor in (
        ("hbm_bytes_ns", 1.826 / 8),
        ("tensor_flops_ns", 600 / 2250 * 148 / 80),
        ("sparse_tile", 2250 / 600 * 80 / 148),
        ("launch", 1),
    ):
        assert rules[name]["target"] == pytest.approx(rules[name]["source"] * factor)
    source["params"]["unknown"] = 1
    with pytest.raises(MissingEvidence):
        map_profile(source, spec)
