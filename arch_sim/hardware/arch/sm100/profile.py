"""Resolve offline service coefficients. No workload or measurement imports."""

from math import isfinite
from pathlib import Path

from arch_sim.core.codec import digest
from arch_sim.core.errors import MissingEvidence, Unsupported

from ...calibration import load_profile

PRODUCTION = "b200.production.bf16.1"
LOW = "b200.production.low.1"
FAMILIES = "b200.attention.families.1"
ATTENTION = "b200.attention.worker.1"
MOE_LOW = "b200.moe.low.1"
PIPELINE = "b200.fixed.native.2"
VECTOR = "b200.vector.bf16.2"


def inspect(path, *, family_base=None):
    doc = load_profile(path)
    if doc.get("schema") == "b200.attention.critical.1":
        identity = doc.pop("profile_id")
        if identity != digest(doc):
            raise ValueError("batch profile hash mismatch")
        base = load_profile(family_base or Path(path).with_name("families.json"))
        if (
            base.pop("profile_id") != doc["base"]
            or digest(base) != doc["base"]
            or base["schema"] != FAMILIES
        ):
            raise ValueError("incompatible attention base")
        batch, critical = doc["batch"], doc["critical"]
        if set(batch) != {"v4"} or set(critical) != {"v4"}:
            raise ValueError("unexpected attention layer")
        grids = batch["v4"]["auxiliary_grids"]
        if set(grids) != set(map(str, base["v4"]["v4_projection"]["capture_sizes"])) or any(
            len(row) != 3 or any(type(x) is not int or x <= 0 for x in row) for row in grids.values()
        ):
            raise ValueError("incomplete launch geometry")
        for values, names in (
            (
                {k: v for k, v in batch["v4"].items() if k != "auxiliary_grids"},
                {"inverse_rope_wave_us", "window_update_wave_us"},
            ),
            (critical["v4"], {"main_busy_us", "index_busy_us"}),
        ):
            if set(values) != names or any(
                type(x) is not float or not isfinite(x) or x <= 0 for x in values.values()
            ):
                raise ValueError("invalid layer service")
        return dict(base, batch=batch, critical=critical, profile_id=identity)
    if doc.get("schema") not in (PIPELINE, PRODUCTION, LOW, MOE_LOW, ATTENTION, FAMILIES, VECTOR):
        return None
    identity = doc.pop("profile_id")
    if digest(doc) != identity:
        raise ValueError("native profile hash mismatch")
    if doc["schema"] in (LOW, MOE_LOW, ATTENTION, FAMILIES, VECTOR):
        doc["profile_id"] = identity
        return doc
    if not all(type(x) in (int, float) and isfinite(x) and x >= 0 for x in doc["params"].values()):
        raise ValueError("invalid native service")
    for key in (
        ("l2_bytes_ns", "hbm_bytes_ns")
        if doc["schema"] == PRODUCTION
        else ("l2_bytes_ns", "hbm_bytes_ns", "write_bytes_ns")
    ):
        if doc["params"].get(key, 0) <= 0:
            raise MissingEvidence("invalid service rate " + key)
    if doc["schema"] == PIPELINE:
        if (
            not {
                "prefill_skew",
                "prefill_pressure",
                "decode_first_miss",
                "prefill_first_miss",
                "graph_envelope",
            }
            <= doc["params"].keys()
        ):
            raise MissingEvidence("missing pipeline service")
        for key in ("stream_bytes_ns", "warm_window_bytes", "s2_refill", "s3_refill"):
            if doc["params"].get(key, 0) <= 0:
                raise MissingEvidence("invalid pipeline service " + key)
    templates = {"s2", "s3", "grouped", "decode", "prefill"}
    if doc["schema"] == PRODUCTION:
        if doc.get("protocols") != ["burst", "ring", "physical"]:
            raise Unsupported("requires production protocol")
        peak = doc.get("peak_bf16_flops_ns_per_sm", 0)
        if not isfinite(peak) or peak <= 0 or not 0 <= doc["params"].get("dual_overlap", -1) <= 1:
            raise MissingEvidence("missing dual CTA rates")
        templates = {"nvjet", "dsa", "gate", "down"}
        for key in (
            "ready_ns",
            "tensor_flops_ns",
            "scores_ns",
            "packet_bytes_ns",
            "store_bytes_ns",
            "gather_bytes_ns",
        ):
            if doc["params"].get(key, 0) <= 0:
                raise MissingEvidence("missing production rate " + key)
        if not 0 <= doc["params"].get("dual_overlap", 2) <= 1:
            raise ValueError("invalid overlap")
        if not doc.get("signatures"):
            raise MissingEvidence("missing worker signatures")
    if set(doc["footprints"]) != templates or any(
        len(row) != 4 or any(type(x) != int or x <= 0 for x in row) for row in doc["footprints"].values()
    ):
        raise ValueError("invalid footprint")
    doc["profile_id"] = identity
    return doc


REFERENCE_ENVELOPE = {"l2": "tma.32768.q3.hot", "hbm": "tma.32768.q3.stream"}
