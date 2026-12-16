"""Resolve the measured device and explicit transfer scenarios from one inventory."""

from copy import deepcopy
from functools import lru_cache
from math import isfinite
from pathlib import Path

from arch_sim.core.codec import digest, load
from arch_sim.core.errors import MissingEvidence, Unsupported

from .arch.sm100.capabilities import ARCH
from .device import DeviceSpec, Domain, Pool

DEFAULT_DEVICE = "b200"
ARCHITECTURES = {ARCH.name: ARCH}
RESERVED = {"a100", "a800", "h100", "h200", "pro6000", "sm80", "sm90", "sm120", "custom"}
ALIASES = {"b300_160": "b300"}
ASSETS = Path(__file__).parent / "_assets"
if not ASSETS.is_dir():
    ASSETS = Path(__file__).resolve().parents[2]


def architecture(name):
    if name not in ARCHITECTURES:
        raise Unsupported(f"unregistered resource architecture: {name}")
    return ARCHITECTURES[name]


@lru_cache
def _catalog():
    devices = {}
    for path in sorted((ASSETS / "configs/devices").glob("*/*.json")):
        d = load(path)
        name = d["device_id"]
        if name in devices:
            raise ValueError("duplicate device specification: " + name)
        arch = architecture(d["resource_arch"])
        d["resources"] = None if "assumed_resources_from" in d else dict(arch.limits)
        d["capabilities" if "evidence" in d else "assumed_capabilities"] = list(arch.features)
        devices[name] = d
    return devices


def inventory():
    return deepcopy(_catalog())


def specification(name=DEFAULT_DEVICE):
    if not isinstance(name, str):
        raise Unsupported("unknown target")
    name = ALIASES.get(name, name)
    if name not in _catalog():
        raise Unsupported(f"unknown target: {name}")
    return deepcopy(_catalog()[name])


def resource_model(hw):
    # A scenario can retain the target architecture ID while borrowing another ISA model.
    entry = _catalog().get(hw.device_id)
    return architecture(entry["resource_arch"] if entry else hw.architecture_id)


def measured_device(gpu_name):
    for name, spec in _catalog().items():
        if "evidence" in spec and spec.get("gpu_name") == gpu_name:
            return name
    raise Unsupported(f"no measurement protocol for {gpu_name}")


def load_device(source=DEFAULT_DEVICE):
    if isinstance(source, DeviceSpec):
        return source
    if isinstance(source, str):
        if source in RESERVED and source not in _catalog():
            raise Unsupported(f"device not calibrated: {source}")
        if source in _catalog() or source in ALIASES:
            spec = specification(source)
            if "evidence" not in spec:
                raise Unsupported("target-only device requires an explicit transfer scenario")
            arch = architecture(spec["resource_arch"])
            return DeviceSpec(
                spec["device_id"],
                arch.name,
                spec["num_sms"],
                arch.pools(spec["resources"], published=True),
                {},
                spec["l2_capacity_bytes"],
                tuple(spec["capabilities"]),
                tuple(spec["evidence"]),
            )
    d = dict(source if isinstance(source, dict) else load(source))
    if "resource_arch" in d:
        spec = specification(d["device_id"])
        if "evidence" not in spec:
            raise Unsupported("target-only device requires an explicit transfer scenario")
        if d != load(ASSETS / "configs/devices" / spec["device_id"] / "device.json"):
            raise Unsupported("unverified inventory")
        return load_device(d["device_id"])
    d["pools"] = {k: Pool(**v) for k, v in d.get("pools", {}).items()}
    d["domains"] = {
        k: Domain(**{**v, "curve": tuple(map(tuple, v.get("curve", ())))})
        for k, v in d.get("domains", {}).items()
    }
    for k in ("evidence", "capabilities"):
        d[k] = tuple(d.get(k, ()))
    return DeviceSpec(**d)


def verify_source(hw, required):
    if hw.device_id not in _catalog() or hw != load_device(hw.device_id):
        raise Unsupported("unverified native device")
    arch = architecture(hw.architecture_id)
    arch.validate(arch.limits, hw.capabilities, required)
    return arch


def hardware(spec, required=None):
    """Validate target resources before either solver can consume this device."""
    for key in ("num_sms", "l2_capacity_bytes", "memory_capacity_bytes"):
        if type(spec.get(key)) is not int or spec[key] <= 0:
            raise MissingEvidence("invalid capacity: " + key)
    for key in ("hbm_bandwidth_Bps", "bf16_tensor_flops_s", "scalar_flops_s"):
        x = spec.get(key)
        if type(x) not in (int, float) or not isfinite(x) or x <= 0:
            raise MissingEvidence("invalid peak: " + key)
    arch = architecture(spec["resource_arch"])
    r = spec.get("resources")
    arch.validate(r, spec.get("capabilities", ()), arch.features if required is None else required)
    if spec == _catalog()[DEFAULT_DEVICE]:
        return load_device()
    return DeviceSpec(
        spec["device_id"],
        spec.get("assumed_architecture", spec["architecture"]),
        spec["num_sms"],
        arch.pools(r),
        {},
        spec["l2_capacity_bytes"],
        tuple(spec["capabilities"]),
        (spec["sha256"], digest(spec)),
    )


def source_spec():
    """Independent source inventory for the released calibration protocol."""
    return specification(DEFAULT_DEVICE)
