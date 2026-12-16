"""Map the measured fixed BF16 services by physical scope. No operator timings."""

from dataclasses import asdict
from math import isfinite
from pathlib import Path

from ..core.codec import digest, load
from ..core.errors import MissingEvidence
from ..core.scaling import DeviceScaling
from ..hardware import DeviceSpec, Pool, load_device
from ..hardware.native import PIPELINE, PRODUCTION, inspect
from ..operators.common import Unsupported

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
REQUIRED = ("sm100.fixed", "tma", "tmem", "tcgen05")
LIMITS = (
    "smem_per_sm_bytes",
    "smem_per_block_bytes",
    "registers_per_sm",
    "registers_per_block",
    "register_allocation_granularity",
    "max_registers_per_thread",
    "max_blocks_per_sm",
    "max_warps_per_sm",
    "max_threads_per_sm",
    "max_threads_per_block",
    "tmem_columns_per_sm",
)


def inventory():
    return load(Path(__file__).with_name("targets.json"))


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
    devices = inventory()
    if name == "b300_160":
        name = "b300"
    if name == "b300_148":
        devices[name] = load(Path(__file__).with_name("b300_148.json"))
    if not isinstance(name, str) or name not in devices:
        raise Unsupported("unknown target")
    spec = devices[name]
    notes = []
    if name != "b200":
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
            spec["resources"] = devices[spec["assumed_resources_from"]]["resources"]
            notes.append("SM100 assumed with B200 on-chip limits")
    return spec, notes


def hardware(spec):
    for key in ("num_sms", "l2_capacity_bytes", "memory_capacity_bytes"):
        if type(spec.get(key)) is not int or spec[key] <= 0:
            raise MissingEvidence("invalid capacity: " + key)
    for key in ("hbm_bandwidth_Bps", "bf16_tensor_flops_s", "scalar_flops_s"):
        x = spec.get(key)
        if type(x) not in (int, float) or not isfinite(x) or x <= 0:
            raise MissingEvidence("invalid peak: " + key)
    r = spec.get("resources") or {}
    missing = [k for k in LIMITS if type(r.get(k)) is not int or r[k] <= 0]
    if missing:
        raise MissingEvidence("missing on-chip bounds: " + ", ".join(missing))
    if not set(REQUIRED) <= set(spec.get("capabilities", ())):
        raise Unsupported("fixed template requires TMA, TMEM and tcgen05")
    if spec == inventory()["b200"]:
        return load_device()
    pools = {
        "sm.cta": Pool("slot", r["max_blocks_per_sm"]),
        "sm.threads": Pool(
            "thread",
            min(r["max_threads_per_sm"], 32 * r["max_warps_per_sm"]),
            per_group=r["max_threads_per_block"],
        ),
        "sm.rf": Pool(
            "register",
            r["registers_per_sm"],
            quantum=r["register_allocation_granularity"],
            per_group=r["registers_per_block"],
        ),
        "sm.smem": Pool("byte", r["smem_per_sm_bytes"], per_group=r["smem_per_block_bytes"]),
        "sm.tmem": Pool("column", r["tmem_columns_per_sm"]),
    }
    return DeviceSpec(
        spec["device_id"],
        spec.get("assumed_architecture", spec["architecture"]),
        spec["num_sms"],
        pools,
        {},
        spec["l2_capacity_bytes"],
        tuple(spec["capabilities"]),
        (spec["sha256"], digest(spec)),
    )


def check_footprint(template, footprint, limits):
    threads, regs, smem, tmem = footprint
    warps = (threads + 31) // 32
    gran = limits["register_allocation_granularity"]
    allocated = warps * ((32 * regs + gran - 1) // gran) * gran
    demand = {
        "smem_per_sm_bytes": smem,
        "smem_per_block_bytes": smem,
        "registers_per_sm": allocated,
        "registers_per_block": allocated,
        "max_registers_per_thread": regs,
        "max_warps_per_sm": warps,
        "max_threads_per_sm": threads,
        "max_threads_per_block": threads,
        "tmem_columns_per_sm": tmem,
        "max_blocks_per_sm": 1,
    }
    exceeded = [k for k, n in demand.items() if n > limits[k]]
    if exceeded:
        raise Unsupported(f"{template} exceeds " + ", ".join(exceeded))
    return allocated


def map_profile(source, spec, service_factor=1.0):
    """Factor varies only service rates lacking target peaks, with reciprocal time scaling."""
    if not isfinite(service_factor) or service_factor <= 0:
        raise ValueError("service factor must be positive")
    hw = hardware(spec)
    base = inventory()["b200"]
    if source["schema"] == PRODUCTION:
        from .production import coefficients

        rules = coefficients(source, spec, base, service_factor)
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
        if name in ("tc_ns", "alu_ns"):
            peak = "bf16_tensor_flops_s" if name == "tc_ns" else "scalar_flops_s"
            value = x / (scale.tensor_per_sm if name == "tc_ns" else scale.clock)
            rule = "inverse_per_sm_" + peak
        elif name == "hbm_bytes_ns":
            value = x * scale.hbm
            rule = "same_hbm_efficiency"
        elif name == "warm_window_bytes":
            value = min(hw.l2_bytes, 32 * round(x * scale.capacity / 32))
            rule = "same_resident_fraction"
        elif name in UNMEASURED_RATES:
            value = x * service_factor
            rule = "conditional_rate"
        elif name in UNMEASURED_DELAYS:
            value = x / service_factor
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
