"""Check SM100 launch decisions independently of latency snapshots."""

import pytest

from arch_sim import ArchSim, predict_target
from arch_sim.core.codec import load
from arch_sim.core.errors import MissingEvidence, Unsupported
from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.attention.recipes.sm100 import dispatch
from arch_sim.operators.attention.recipes.sm100.families.compile import target
from arch_sim.operators.attention.recipes.sm100.families.delta.recurrent import geometry
from arch_sim.operators.attention.selection import retained
from harness.validate import selection


def limited(**changes):
    d = source_spec()
    return dict(d, resources=dict(d["resources"], **changes))


def test_backend_probes_and_real_workers():
    data = selection.read(selection.DATA)
    assert selection.probes(data) == {"dense": 24, "mla": 192, "fallback": 2}
    groups = selection.worker(data)
    assert len(groups) == 8
    for pairs in groups.values():
        p50, p90 = selection.stats(pairs)
        assert p50 < 15 and p90 < 30


def test_dense_checks_fallback_before_acceptance():
    bank = inspect(selection.path(selection.ATT))["paged"]["bf16"]
    _, sel = dispatch.dense(limited(smem_per_block_bytes=150000), bank, 4)
    assert sel["source_recipe"] == "cluster" and sel["target_recipe"] == "global_split"
    assert "smem_per_block_bytes" in sel["fallback"]
    assert sel["grid"] == [4, 8, 4] and sel["cluster_size"] == 1
    with pytest.raises(Unsupported, match="registers_per_sm"):
        dispatch.dense(limited(registers_per_sm=32768), bank, 4)
    with pytest.raises(Unsupported, match="tma"):
        dispatch.dense(dict(source_spec(), capabilities=[]), bank, 1)
    with pytest.raises(MissingEvidence, match="TMEM"):
        dispatch.dense(limited(tmem_columns_per_sm=256), bank, 8)
    with pytest.raises(MissingEvidence, match="bounds"):
        dispatch.dense(limited(registers_per_sm=None), bank, 8)
    with pytest.raises(MissingEvidence, match="service"):
        dispatch.dense(source_spec(), dict(bank, shell_us={}), 4)
    with pytest.raises(MissingEvidence, match="reduced"):
        retained(limited(smem_per_sm_bytes=150000))


@pytest.mark.parametrize(("family", "heads"), [("gdn", 32), ("kda", 48)])
def test_residency_uses_target_registers(family, heads):
    def layout(device):
        return geometry(family, 32, heads, "worker", target(device))

    full = layout(source_spec())
    half = layout(limited(registers_per_sm=32768))
    assert full["grid"] == half["grid"]
    assert full["resident_ctas_per_sm"] > half["resident_ctas_per_sm"]
    assert full["waves"] < half["waves"]


@pytest.mark.parametrize(
    ("batch", "mode", "merge"), [(2, "separate", True), (32, "persistent_2cta", False)]
)
def test_mla_target_recomputes_reduction_and_workspace(batch, mode, merge):
    row = load("data/suites/single.json")[f"worker/mla_paged_bf16/b{batch}/long/cold"]
    q = row["problem"]

    def run(device, solver):
        return predict_target(
            q, target=device, source_profile=selection.path(row["profile"]), scenario=True, solver=solver
        )

    reference = run("dv105", "reference")
    fast = run("dv105", "exact_fast")
    sel = reference["recipe_selection"]
    assert fast["recipe_selection"] == sel
    assert fast["state_delta"] == reference["state_delta"]
    assert fast["latency_us"] == pytest.approx(reference["latency_us"])
    assert ArchSim("dv105", scenario=True).latency(q) * 1e6 == pytest.approx(reference["latency_us"])
    assert sel["target_recipe"] == mode
    assert bool(sel["reducer"]) == bool(sel["workspace_bytes"]) == merge
    assert bool(reference["geometry"]["launch"]["partial_read_bytes"]) == merge
    base = run("b200", "reference")["recipe_selection"]
    assert base["target_recipe"] == sel["source_recipe"]
    assert bool(base["reducer"]) != merge
