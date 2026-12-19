"""The execution boundary, frozen dispatch and resource service are distinct."""

from statistics import median

import pytest

from arch_sim import ArchSim, predict, predict_target
from arch_sim.operators.moe.recipes.sm100.dispatch import worker_tactics
from arch_sim.operators.moe.recipes.sm100.signature import ROUTED_BOUNDARY
from harness.validate.accuracy import read, stats
from harness.validate.moe_paths import query
from harness.validate.routes import path
from microbench.recipes.moe.path_evidence import BUCKETS, RAW, symbols, tactics


@pytest.fixture(scope="module")
def controls():
    return read(RAW / "paths.json.gz")["controls"]


def run(q):
    return predict(q, profile=path("moe/" + q["precision"]), solver="exact_fast")


def test_frozen_bucket_replay(controls):
    rows = controls["buckets"]
    assert tactics(rows) == worker_tactics()
    assert len(set(BUCKETS)) == 13
    errors = []
    for r in rows:
        if r["t"] in BUCKETS:
            continue
        q = query(r)
        explicit = query(r)
        del q["workload"]["routing_method"], q["workload"]["autotune"]
        auto = run(q)
        assert auto["status"] == "estimated" and auto["selection"] == "worker_bucket"
        assert auto["parameter_count"] <= 20
        assert [n["kernel"] for n in auto["routes"][0]["stages"]] == symbols(r)
        explicit["workload"]["kernel_names"] = symbols(r)
        assert run(explicit)["latency_us"] == pytest.approx(auto["latency_us"])
        errors.append((auto["latency_us"], median(r["samples_us"])))
    assert len(errors) == 33
    p50, p90 = stats(errors)
    assert p50 < 15 and p90 < 30


@pytest.mark.parametrize("key", ["modular", "modularfp", "buckets"])
def test_public_entry_and_transfer(controls, key):
    r = next(x for x in controls[key] if x["t"] == 4096)
    q = query(r)
    w = q["workload"]
    kwargs = {
        "dtype": q["precision"],
        "num_tokens": 4096,
        "hidden_size": 6144,
        "intermediate_size": 2560,
        "global_num_experts": 160,
        "topk": 8,
        "histogram": w["histogram"],
        "implementation": "modular" if key != "buckets" else "monolithic",
        "routing_method": w["routing_method"],
        "autotune": w["autotune"],
    }
    base = run(q)
    assert base["status"] == "estimated"
    assert ArchSim().moe(**kwargs) * 1e6 == pytest.approx(base["latency_us"])
    if key != "buckets":
        assert base["boundary"] == ROUTED_BOUNDARY
        assert all("Scores" not in x["kernel"] for x in base["routes"][0]["stages"])
    else:
        assert "l2_exposure" not in base["parameters"]
        assert not any(x.get("masked") for x in base["routes"][0]["stages"])
    target = predict_target(
        q,
        source_profile=path("moe/" + q["precision"]),
        target="b300_160",
        scenario=True,
        solver="exact_fast",
    )
    assert target["status"] == "estimated"
    assert ArchSim("b300_160", scenario=True).moe(**kwargs) * 1e6 == pytest.approx(target["latency_us"])


@pytest.mark.parametrize(
    ("fields", "status"),
    [
        ({"backend": "triton"}, "unsupported"),
        ({"implementation": "modular"}, "unsupported"),
        ({"routing_method": "DeepSeekV3"}, "unsupported"),
        ({"all2all_backend": "deepep_v2"}, "unsupported"),
        ({"quantization": "dynamic"}, "unsupported"),
        ({"inter_size": 2048}, "missing_evidence"),
        ({"routing_method": "Renormalize"}, "missing_evidence"),
    ],
)
def test_unknown_protocol_never_uses_default_tactic(controls, fields, status):
    q = query(controls["buckets"][0])
    q["workload"].update(fields)
    assert run(q)["status"] == status


def test_tuned_symbol_validation(controls):
    q = query(controls["buckets"][0])
    q["workload"]["kernel_names"] = symbols(controls["new2"][5])
    assert run(q)["status"] == "unsupported"


def test_ep8_nvfp4_requires_modular(controls):
    q = query(controls["new2"][0])
    w = q["workload"]
    w.update(num_experts=20, ep=8, histogram=w["histogram"][:20])
    assert run(q)["status"] == "unsupported"
