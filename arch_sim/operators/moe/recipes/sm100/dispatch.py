"""Pinned vLLM/FlashInfer software choices. No timing or GPU dependencies."""

from functools import lru_cache

from arch_sim.core.codec import digest, load
from arch_sim.core.errors import MissingEvidence, Unsupported
from arch_sim.hardware.registry import ASSETS
from arch_sim.operators.moe.auxiliary import MXFP4

from .signature import LOCAL_EXPERT_BOUNDARY, ROUTED_BOUNDARY

OPTIONS = "strategy backend implementation routing_method quantization autotune all2all_backend"
QUANTIZATION = {
    "bf16": "bf16",
    "fp8": "static",
    "fp8_block": "block128",
    "nvfp4": "group16",
    "mxfp4_mxfp8": "mx_group32",
}
INIT_COUNTS = "moe::dev::routing::routingInitExpertCounts"


@lru_cache
def inventory():
    bank = load(ASSETS / "configs/recipes/moe_dispatch.json")
    if bank["digest"] != digest({k: v for k, v in bank.items() if k != "digest"}):
        raise ValueError("MoE dispatch catalogue checksum mismatch")
    return bank


def execution(c, dt, boundary):
    modular = boundary in (LOCAL_EXPERT_BOUNDARY, ROUTED_BOUNDARY)
    impl = "modular" if modular else "monolithic"
    default_route = "DeepseekV4" if dt == MXFP4 else "prepared" if modular else "Renormalize"
    # A normal request follows the measured worker when its full geometry
    # matches. An explicit sequence or protocol keeps the caller's semantics.
    strategy = c.get("strategy", "auto")
    if strategy not in ("auto", "heuristic", "replay", "source_fixed"):
        raise ValueError("unknown MoE selection strategy")
    if strategy != "auto" and any(k in c for k in ("kernel_names", "signature", "autotune")):
        raise ValueError("conflicting kernel selection protocols")
    worker = False
    if (
        dt == "nvfp4"
        and not modular
        and strategy in ("auto", "replay", "source_fixed")
        and not any(k in c for k in ("kernel_names", "routing_method", "autotune"))
    ):
        bank = worker_tactics()
        worker = (
            all(c.get(k) == v for k, v in bank["geometry"].items())
            and bank["minimum"] <= c["num_tokens"] <= bank["buckets"][-1][0]
        )
    if strategy == "replay" and not worker:
        raise MissingEvidence("no matching measured worker replay")
    route = c.get("routing_method", "RenormalizeNaive" if worker else default_route)
    if (
        c.get("backend", "auto") not in ("auto", "flashinfer_trtllm")
        or c.get("implementation", impl) != impl
    ):
        raise Unsupported("requires FlashInfer TRTLLM and a matching MoE boundary")
    if c.get("quantization", QUANTIZATION[dt]) != QUANTIZATION[dt]:
        raise Unsupported("unverified MoE quantization or activation scheme")
    if c.get("all2all_backend", "allgather_reducescatter") != "allgather_reducescatter":
        raise Unsupported("transport may change the expert class and local layout")
    if dt == "nvfp4" and c["ep"] > 1 and not modular:
        raise Unsupported("vLLM NVFP4 EP requires a modular expert boundary")
    if route != default_route and not (not modular and route == "RenormalizeNaive"):
        raise Unsupported("unsupported MoE routing method for this boundary")
    tune = c.get("autotune", worker)
    if type(tune) is not bool:
        raise ValueError("autotune must be boolean")
    if tune and (dt != "nvfp4" or route != "RenormalizeNaive" or modular):
        raise MissingEvidence("no matching worker autotune protocol")
    return {
        "strategy": strategy,
        "backend": "flashinfer_trtllm",
        "implementation": impl,
        "routing_method": route,
        "quantization": QUANTIZATION[dt],
        "autotune": tune,
        "all2all_backend": "allgather_reducescatter",
    }


@lru_cache
def worker_tactics():
    return load(ASSETS / "configs/recipes/moe_tactics.json")


def tuned(c):
    bank = worker_tactics()
    if (
        any(c[k] != v for k, v in bank["geometry"].items())
        or not bank["minimum"] <= c["num_tokens"] <= bank["buckets"][-1][0]
    ):
        raise MissingEvidence("outside the frozen B200 worker tuning buckets")
    # Worker warmup uses round_up=True. Replay the chosen symbols, never a latency.
    idx = next(i for upper, i in bank["buckets"] if upper >= c["num_tokens"])
    return bank["sequences"][idx]


def routing(t, e, prepared):
    """FlashInfer SM100 custom routing and finalize launch rules."""
    if t <= 4:
        labels = ["Block"]
    elif t <= 16 and e <= 512:
        labels = ["DynBlock"]
    elif prepared:
        labels = ["Cluster"] if t <= 8192 else ["Init", "Coop"]
    elif t <= 256:
        labels = ["BlockScores", "Cluster"] if e >= 160 else ["Cluster"]
    else:
        split = e >= 1024 or (e >= 256 and t <= 1024)
        labels = ["BlockScores" if split else "HistogramScores", "Coop"]
    return [
        INIT_COUNTS
        if name == "Init"
        else "moe::dev::routing::"
        + ("" if name == "Coop" else "routingCustom::")
        + "routingIndices"
        + name
        + "Kernel"
        for name in labels
    ]


def auxiliaries(c, gate, down, catalog):
    dt = c["precision"]
    t = c["num_tokens"]
    routes = routing(t, c["global_num_experts"], c["implementation"] == "modular")
    vec = ((c["hidden_size"] + 255) // 256) * min(t, 8192) >= 1184
    combine = next(s for s in catalog["weighted_combine"] if s.endswith("VecLoad") == vec)
    prefix = [] if dt == MXFP4 else [catalog["input_quantization"][0]]
    mid = []
    if dt == "fp8_block":
        if t > 4:
            prefix += catalog["routing_workspace"]
        mid = catalog["activation_and_quantization"]
    return prefix + routes + [gate] + mid + [down, combine]
