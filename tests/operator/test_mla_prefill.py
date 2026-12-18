from collections import Counter
from copy import deepcopy
from math import prod

import pytest

from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.attention.recipes.sm100.worker import Program, lower
from arch_sim.operators.gemm.recipes.sm100.projection import projection
from arch_sim.transfer.mapping import resolve
from harness.calibrate.sm100.projection import RAW, packed_rates
from harness.validate.accuracy import read, stats
from harness.validate.attention_resources import mla_query
from harness.validate.mla_prefill import match_kernel, replay
from harness.validate.routes import TARGETS, path

PROFILE = inspect(path("attention/production"))


def test_independent_projection_dispatch_and_calibration():
    rates, identity = packed_rates()
    assert PROFILE["module"]["packed_rates"] == rates
    assert PROFILE["sources"]["packed_rates"] == identity
    for dt, rows in read(RAW / "worker.json.gz").items():
        assert len(rows) == 76
        for row in rows:
            m, n, k = row["mnk"]
            plan = Program(PROFILE, source_spec(), "prefill")
            projection(plan, "projection", m, n, k, dt)
            quant, gemm, drain = plan.stages
            assert match_kernel(row["core"]["kernel"], gemm)
            assert row["core"]["sm_mhz"] == [1965, 1965]
            assert gemm["ctas"] == prod(row["core"]["grid"])
            assert quant["grid_ctas"] == prod(row["quant"]["grid"])
            assert gemm["issued_flops"] >= gemm["logical_flops"]
            assert 0 < drain["drain_bytes"] <= gemm["output_bytes"]
            assert quant["scale_groups"] == m * k // (128 if dt == "fp8_block" else 16)
            assert quant["quant_work"]["quant_scale_storage_bytes"] == gemm["activation_scales"]


@pytest.mark.parametrize("dtype", ["fp8_block", "nvfp4"])
@pytest.mark.parametrize("target", TARGETS)
def test_packed_prefill_scaling(dtype, target):
    dev = resolve(target, True)[0]
    query = mla_query(
        {"b": 1, "q": 673, "p": 0, "phase": "context", "cache": "fp8", "gemm": dtype, "compute": "fp8"}
    )
    g = lower(query, PROFILE, dev)
    assert [s["kind"] for s in g.stages].count("dual_norm") == 2
    assert {s["kind"] for s in g.stages if s["kind"].endswith("_quant")} == {
        "current_kv_proj_quant",
        "output_proj_quant",
        "q_proj_quant",
    }
    for s in g.stages:
        if "cluster_tile" not in s:
            continue
        assert s["active_ctas"] <= dev["num_sms"]
        assert s["tiles"] == (s["waves"] - 1) * (dev["num_sms"] // s["cluster"]) + s["tail_clusters"]
        assert s["l2_read_bytes"] >= s["activation_bytes"] + s["weight_bytes"] + s["scale_bytes"]
    for key in ("tensor", "scalar", "hbm", "l2"):
        assert lower(query, PROFILE, dev, key).us <= g.us + 1e-8
    edited = deepcopy(PROFILE)
    edited["module"]["packed_rates"][dtype] /= 2
    assert lower(query, edited, dev).us > g.us


def test_worker_kernel_selection_and_holdout():
    groups, checks, _ = replay()
    assert checks == Counter({("fp8_block", True): 336, ("nvfp4", True): 336})
    assert sorted(map(len, groups.values())) == [36, 36, 48, 48]
    for samples in groups.values():
        p50, p90 = stats(samples)
        assert p50 < 15 and p90 < 30
