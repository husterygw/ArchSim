"""Check the boundary between calibrated hardware, scenarios and solver selection."""

from dataclasses import replace

import pytest
from conftest import ROOT

from arch_sim import execute, load_device, lower, predict, predict_target
from arch_sim.core.codec import load
from arch_sim.core.errors import Unsupported
from arch_sim.hardware.allocation import claims
from arch_sim.hardware.registry import measured_device, resource_model, specification
from arch_sim.transfer import solve
from arch_sim.transfer.mapping import check_footprint, resolve

BASE = ROOT / "profiles/sm100/b200"
WORK = ROOT / "configs/workloads"


@pytest.mark.parametrize("name", ["a800", "h200", "pro6000", "b300", "dv105"])
def test_no_implicit_native_support(name):
    q = load(WORK / "gemm.json")
    with pytest.raises(Unsupported):
        load_device(name)
    assert predict(q, device=name, profile=BASE / "common/fixed.json")["status"] == "unsupported"
    assert execute(lower(q), device=name)["status"] == "unsupported"


def test_inventory_identity_and_isolation():
    d = load_device()
    assert d == load_device(ROOT / "configs/devices/b200/device.json")
    assert d.profile_hash == "d3489378ab9a62465836a344f1c23150deb3fbe7697bb95aad76b8caf7e08942"
    assert measured_device("NVIDIA B200") == d.device_id
    with pytest.raises(Unsupported):
        measured_device("NVIDIA H200")
    spec = specification()
    assert d.l2_bytes == spec["l2_capacity_bytes"]
    assert d.l2_bytes - spec["inventory_l2_bytes"] == 512 * 1024
    spec["resources"]["registers_per_sm"] = 1
    assert specification()["resources"]["registers_per_sm"] == 65536
    with pytest.raises(Unsupported):
        lower(load(WORK / "gemm.json"), device=replace(d, capabilities=("sm100.fixed",)))


@pytest.mark.parametrize("template", ["nvjet", "down"])
def test_allocation_is_warp_rounded_before_reservation(template):
    footprint = load(BASE / "common/production.json")["footprints"][template]
    assert footprint[0] * footprint[1] == 65280
    hw = load_device()
    allocated = {x.resource.kind: x.amount for x in claims(hw, template, footprint)}
    assert allocated["rf"] == check_footprint(template, footprint, specification()["resources"]) == 65536
    with pytest.raises(Unsupported):
        resource_model(hw).slots(hw.sm_count, 9)


@pytest.mark.parametrize(
    "name,profile",
    [
        ("gemm", "common/fixed"),
        ("production_moe", "common/production"),
        ("fp8", "gemm/fp8"),
        ("moe_nvfp4", "moe/nvfp4"),
        ("attention_mla_module_decode", "attention/production"),
        ("family_v4", "attention/layer"),
        ("family_v41", "attention/layer"),
        ("family_gdn_chunk", "attention/layer"),
    ],
)
@pytest.mark.parametrize(
    "missing,expected",
    [("tmem", "unsupported"), ("tcgen05", "unsupported"), ("resources", "missing_evidence")],
)
def test_both_solvers_reject_incomplete_target(monkeypatch, name, profile, missing, expected):
    q = load(WORK / f"{name}.json")
    path = BASE / f"{profile}.json"
    spec, notes = resolve("b300_160", True)
    if missing == "resources":
        del spec["resources"]["registers_per_sm"]
    else:
        assert missing in lower(q, profile=path).required_capabilities
        spec["capabilities"].remove(missing)
    monkeypatch.setattr(solve, "resolve", lambda *_: (spec, list(notes)))
    for solver in ("reference", "exact_fast"):
        result = predict_target(q, source_profile=path, target="b300_160", scenario=True, solver=solver)
        assert result["status"] == expected and result["latency_us"] is None
        assert ("registers_per_sm" if missing == "resources" else missing) in result["reason"]
