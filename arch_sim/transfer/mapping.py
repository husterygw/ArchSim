"""Map the measured fixed BF16 services by physical scope. No operator timings."""

from dataclasses import asdict
from math import isfinite

from ..core.codec import digest
from ..core.errors import MissingEvidence, Unsupported
from ..core.scaling import DeviceScaling
from ..hardware import load_device
from ..hardware.profile import PIPELINE, PRODUCTION, inspect
from ..hardware.registry import (
    DEFAULT_DEVICE,
    hardware,
    inventory,
    resource_model,
    source_spec,
    specification,
)

__all__ = ["check_footprint", "hardware", "inventory", "map_profile", "resolve", "source_profile"]

# Explicit allowlist. A new service requires a decision on units and scope.
UNMEASURED_RATES = {"l2_bytes_ns", "stream_bytes_ns", "write_bytes_ns"}
UNMEASURED_DELAYS = {
    "cp_latency",
    "cp_miss",
    "exp2_ns",
    "grouped_readout",
    "grouped_wait",
    "grouped_issue",
    "readout",
    "decode_barrier",
    "decode_first_miss",
    "decode_online",
    "decode_pv_sync",
    "prefill_barrier",
    "prefill_first_miss",
    "prefill_online",
    "prefill_pv_sync",
    "prefill_pressure",
    "prefill_skew",
    "wide_online",
    "masked_store",
    "scalar_store",
    "visit",
    "lookup",
    "act_step",
    "s2_issue",
    "s2_miss",
    "s2_ready",
    "s2_refill",
    "s2_wait",
    "s3_issue",
    "s3_miss",
    "s3_ready",
    "s3_refill",
    "s3_wait",
}
STACK = {
    "act_launch",
    "cold",
    "decode_setup",
    "graph_envelope",
    "launch",
    "prefill_setup",
    "reserve",
    "s2_setup",
    "s3_setup",
}


def source_profile(path):
    doc = inspect(path)
    if (
        not doc
        or doc["schema"] not in (PIPELINE, PRODUCTION)
        or digest(doc["device"]) != load_device().profile_hash
    ):
        raise Unsupported("requires B200 fixed or production profile")
    return doc


def resolve(name, scenario):
    spec = specification(name)
    name = spec["device_id"]
    notes = []
    if name != DEFAULT_DEVICE:
        if not scenario:
            raise MissingEvidence(
                f"{name}: unverified fixed kernels and service rates, conditional scenario required"
            )
        spec["capabilities"] = spec["assumed_capabilities"]
        notes = [
            "fixed BF16 source templates and ISA capabilities assumed on " + spec["architecture"],
            "source graph and launch protocol retained",
            "no verified target kernel or latency",
            "L2 throughput and local service cadence lack target probes",
        ]
        if spec.get("assumed_resources_from"):
            spec["resources"] = specification(spec["assumed_resources_from"])["resources"]
            notes.append("SM100 assumed with B200 on-chip limits")
    return spec, notes


def check_footprint(template, footprint, limits, hw=None):
    arch = resource_model(hw or load_device())
    return arch.allocate(template, footprint, limits)["rf"][0]


def map_profile(source, spec, service_factor=1.0, *, required=None, attention=False, moe=False, gemm=False):
    """Factor varies only service rates lacking target peaks, with reciprocal time scaling."""
    if not isfinite(service_factor) or service_factor <= 0:
        raise ValueError("service factor must be positive")
    hw = hardware(spec, required)
    base = source_spec()
    if source["schema"] == PRODUCTION:
        from .production import coefficients

        rules = coefficients(source, spec, base, service_factor, attention=attention, moe=moe, gemm=gemm)
        if spec == base and service_factor == 1:
            return hw, source, rules
        peak = spec["bf16_tensor_flops_s"] / spec["num_sms"] / 1e9
        doc = dict(
            source,
            device=asdict(hw),
            params={k: v["target"] for k, v in rules.items()},
            peak_bf16_flops_ns_per_sm=peak,
            sources={"source_profile": source["profile_id"], "target": digest(spec)},
        )
        for key in ("profile_id", "catalog", "infer"):
            doc.pop(key, None)
        doc["profile_id"] = digest(doc)
        return hw, doc, rules
    known = (
        UNMEASURED_RATES
        | UNMEASURED_DELAYS
        | STACK
        | {"tc_ns", "alu_ns", "hbm_bytes_ns", "warm_window_bytes"}
    )
    missing = known - source["params"].keys()
    if missing:
        raise MissingEvidence("missing source services: " + ", ".join(sorted(missing)))
    factors = {}

    scale = DeviceScaling.between(spec, base)
    for name, x in source["params"].items():
        local = (
            scale.moe_factor(spec, name)
            if moe
            else scale.attention_factor(spec, name)
            if attention
            else scale.gemm_factor(spec, name)
            if gemm
            else 1.0
        )
        if name in ("tc_ns", "alu_ns"):
            peak = "bf16_tensor_flops_s" if name == "tc_ns" else "scalar_flops_s"
            value = x / (scale.tensor_per_sm if name == "tc_ns" else scale.clock)
            rule = "inverse_per_sm_" + peak
        elif name == "hbm_bytes_ns":
            value = x * scale.hbm
            rule = "same_hbm_efficiency"
        elif name == "warm_window_bytes":
            sector = resource_model(hw).sector_bytes
            value = min(hw.l2_bytes, sector * round(x * scale.capacity / sector))
            rule = "same_resident_fraction"
        elif name in UNMEASURED_RATES:
            value = x * service_factor * local
            rule = "conditional_rate"
        elif name in UNMEASURED_DELAYS:
            value = x / (service_factor * local)
            rule = "conditional_delay"
        elif name in STACK:
            value = x
            rule = "same_stack"
        else:
            raise MissingEvidence("unclassified transfer coefficient " + name)
        factors[name] = {"source": x, "target": value, "rule": rule}
    if spec == base and service_factor == 1:
        return hw, source, factors
    doc = dict(
        source,
        device=asdict(hw),
        params={k: v["target"] for k, v in factors.items()},
        protocol="fixed BF16 conditional transfer",
        sources={"source_profile": source["profile_id"], "target": digest(spec)},
    )
    del doc["profile_id"]
    doc["profile_id"] = digest(doc)
    return hw, doc, factors
