"""Runtime-only B200 component loading. No calibration dependency."""

from bisect import bisect_left
from dataclasses import asdict
from pathlib import Path

from arch_sim.core.codec import digest, load
from arch_sim.core.validate import require
from arch_sim.resources.service import MissingEvidence

from . import load_device
from .arch.sm100.profile import MOE_LOW, PIPELINE, PRODUCTION, REFERENCE_ENVELOPE, inspect
from .registry import specification

__all__ = [
    "MOE_LOW",
    "PIPELINE",
    "PRODUCTION",
    "Services",
    "bind_profile",
    "inspect",
    "inspect_profile",
    "lookup_primitive",
]


def inspect_profile(path):
    path = Path(path)
    manifest = load(path)
    body = dict(manifest)
    require(body.pop("profile_id") == digest(body), "profile manifest mismatch")
    spec = specification()
    require(
        (body["schema"], body["arch"], body["sku"]) == (1, spec["resource_arch"], spec["device_id"]),
        "unsupported profile",
    )
    require(
        body["reference_envelope"] == REFERENCE_ENVELOPE,
        "unsupported reference protocol",
    )
    parts = {}
    for key, sha in body["components"].items():
        component = (path.parent / key).resolve()
        require(component.is_relative_to(path.resolve().parent), "invalid component path")
        item = load(component)
        require(digest(item) == sha, "component hash mismatch: " + key)
        parts[key] = item
    return {"manifest": manifest, "components": parts}


def lookup_primitive(bundle, component, identifier, *, axis, value, unit):
    """Interpolate one validated, protocol-specific curve, rejecting extrapolation."""
    row = bundle["components"].get(f"primitives/{component}.json", {}).get(identifier)
    if not row or row["status"] != "validated":
        raise MissingEvidence(f"unverified primitive {identifier}")
    require(row["axis"] == axis and row["unit"] == unit, "axis or unit mismatch")
    points = row["points"]
    if type(value) not in (int, float) or not points[0][0] <= value <= points[-1][0]:
        raise MissingEvidence("outside measured domain")
    i = bisect_left(points, value, key=lambda p: p[0])
    x1, y1 = points[i]
    if value == x1:
        return y1
    x0, y0 = points[i - 1]
    return y0 + (value - x0) / (x1 - x0) * (y1 - y0)


def bind_profile(device, path):
    hw = load_device(device)
    bundle = inspect_profile(path)
    parts = bundle["components"]
    require(digest(hw) == digest(parts["device.json"]), "device differs from profile inventory")
    domains = {}
    for name, identifier in bundle["manifest"]["reference_envelope"].items():
        row = parts["primitives/copy.json"][identifier]
        rate = lookup_primitive(
            bundle, "copy", identifier, axis="probe_blocks", value=hw.sm_count, unit="byte/ns"
        )
        require(row["points"][-1][0] == hw.sm_count, "reference CTA count mismatch")
        # Exactly one measured operating point. Never index a probe-block curve with
        # the number of requests currently in the memory queue.
        domains["device." + name] = {
            "primitive_id": name,
            "unit": "byte",
            "policy": "processor_share",
            "rate": rate,
        }
    require(set(domains) == {"device.l2", "device.hbm"}, "incomplete envelope")
    data = asdict(hw)
    data["domains"] = domains
    data["evidence"] = [
        *hw.evidence,
        "profile:" + bundle["manifest"]["profile_id"],
        f"diagnostic envelope: TMA 32KiB x3 at {hw.sm_count} probe CTAs; hot and streaming; no write calibration",
    ]
    return load_device(data)


class Services:
    """Record distinct physical coefficients consumed by the current workload."""

    def __init__(self, profile, speed=None):
        self.pipeline = profile["schema"] in (PIPELINE, PRODUCTION)
        self.protocols = profile.get("protocols", ())
        self.peak = profile.get("peak_bf16_flops_ns_per_sm")
        self.p = profile["params"]
        self.speed = speed or {}
        self.used = set()

    def __getitem__(self, key):
        if key not in self.p:
            raise MissingEvidence("missing native service " + key)
        self.used.add(key)
        return self.p[key]

    def time(self, resource, duration):
        return duration / self.speed.get(resource, 1)
