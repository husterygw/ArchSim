"""Expand pinned B200 calibration references. No probes or external repositories."""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from ..core.codec import digest, load
from .registry import ASSETS, DEFAULT_DEVICE, specification

SERVICES = ASSETS / "profiles" / specification()["resource_arch"] / DEFAULT_DEVICE / "services.json"


@lru_cache(maxsize=1)
def _registry():
    return read_services(SERVICES)


def read_services(path):
    records = load(path)
    if records["id"] != digest(records["services"]):
        raise ValueError("shared service digest mismatch")
    return records["services"]


def expand(doc, registry=None):
    """Resolve only named services. The original profile hash covers the expanded values."""
    if "bindings" not in doc:
        return doc
    entries = doc.pop("bindings")
    if (
        not isinstance(entries, dict)
        or not entries
        or not all(isinstance(v, str) for v in entries.values())
    ):
        raise TypeError("invalid service bindings")
    bank = _registry() if registry is None else registry
    for dest, ref in entries.items():
        parts = dest.split(".")
        target = doc
        for part in parts[:-1]:
            if not isinstance(target.get(part), dict):
                raise TypeError("invalid binding path " + dest)
            target = target[part]
        block, _, field = ref.partition(".")
        if block not in bank or parts[-1] in target:
            raise ValueError("invalid or duplicate service binding " + dest)
        value = bank[block]["values"]
        if field:
            if field not in value:
                raise ValueError("unknown service field " + ref)
            value = value[field]
        target[parts[-1]] = deepcopy(value)
    return doc


def load_profile(path):
    """A standalone calibration bundle owns its bank. Original releases use the package bank."""
    doc = load(path)
    if "bindings" not in doc:
        return doc
    local = Path(path).parent.parent / "services.json"
    return expand(doc, read_services(local) if local.is_file() else None)


def auxiliary_bandwidth(path=None):
    """Sustained reference B/us for the auxiliary transfer protocol."""
    local = Path(path).parent.parent / "services.json" if path else None
    bank = read_services(local) if local and local.is_file() else _registry()
    row = bank["auxiliary"]
    if "reference_hbm_bytes_us" not in row:
        # Older standalone bundles used the packaged reference implicitly.
        row = _registry()["auxiliary"]
    rate = row["reference_hbm_bytes_us"]
    if not isinstance(rate, (int, float)) or not 0 < rate < float("inf"):
        raise ValueError("invalid auxiliary bandwidth")
    return rate
