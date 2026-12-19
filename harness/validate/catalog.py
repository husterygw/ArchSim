"""Count numeric leaves by contract. Equal numbers alone do not imply a shared service."""

from collections import Counter, defaultdict

from arch_sim.core.codec import load
from arch_sim.hardware.calibration import SERVICES, expand

from .routes import ATT, BASE, FAM, FIXED, PROD, workloads

FAMILY = "attention/families"
LIVE = {k for _, k, _ in workloads()} | {FAMILY}
CAL = {"rate", "primitive", "table", "empirical"}


def leaves(obj, parts=()):
    if not isinstance(obj, (dict, list)):
        return
    for key, value in obj.items() if isinstance(obj, dict) else enumerate(obj):
        name = (*parts, str(key))
        if type(value) in (float, int):
            yield ".".join(name), obj, key
        elif isinstance(value, (dict, list)):
            yield from leaves(value, name)


def category(model, name):
    tokens = name.split(".")
    t = tokens[0]
    if name == "miss_ns":
        return "primitive"
    if t == "linear_services" or (t == "projection" and model.startswith("gemm/")):
        return (
            "rate"
            if tokens[-1]
            in (
                "tc1",
                "tc2",
                "packet",
                "l2",
                "hbm_one",
                "hbm",
                "reduce_rate",
                "l2_one",
                "fp8_block",
                "nvfp4",
            )
            else "primitive"
        )
    if model.startswith("common/primitives/"):
        if "primitives/" in model and ".points." in name:
            return "table" if name.endswith(".1") else "axis"
        return "hardware" if model == "common/primitives/device" else "metadata"
    if model == "common/routes":
        return "dispatch"
    if t in ("device", "sms", "peaks", "peak", "peak_bf16_flops_ns_per_sm") or name.startswith(
        ("hardware.inventory.", "projection.sm", "projection.l2_bytes")
    ):
        return "hardware"
    if t in ("footprints", "signatures") or any(
        x in tokens
        for x in (
            "dispatch",
            "graph_batches",
            "capture_sizes",
            "layout",
            "layouts",
            "index_layout",
            "schedule",
            "auxiliary_grids",
        )
    ):
        return "geometry"
    if any(
        x in tokens
        for x in (
            "nonzero",
            "sources",
            "provenance",
            "calibration_locality",
            "worker_observations",
            "wk_gemm",
            "verified_ratios",
            "verified",
            "dependencies",
        )
    ):
        return "metadata"
    if model.startswith("gemm/"):
        if t == "activation":
            return "primitive"
        if "multigroup" in tokens:
            return "rate" if tokens[-1] == "elements_per_sm_us" else "primitive"
        if t == "rates":
            return "hardware"
        if t in ("hbm", "l2_bw"):
            return "rate"
        if len(tokens) >= 2 and any(k in tokens for k in ("elements", "widths", "ratios", "rows")):
            return "axis"
        if "us" in tokens or t == "cache":
            return "table"
        return "empirical"
    if model.startswith("moe/"):
        if t == "bandwidth" or "rates_per_sm" in tokens:
            return "rate"
        if t == "mask_span_k":
            return "geometry"
        if name in ("aux.overlap", "l2_exposure"):
            return "empirical"
        return "primitive"
    if t in ("params", "tile_rates"):
        if name.endswith(("_bytes_ns", "_flops_ns", "tc_ns", "alu_ns", "exp2_ns")):
            return "rate"
        if name.endswith(("warm_window_bytes", "fraction", "overlap", "window_bytes", "skew", "pressure")):
            return "empirical"
        return "primitive"
    if t in ("ready", "tail", "memory") or name.startswith("hardware.memory.") or "update_us" in tokens:
        return "table"
    if name.endswith("working_set_bytes"):
        return "geometry"
    if "rates" in tokens and "v41_resources" in tokens:
        return "rate"
    if name.startswith("module.packed_rates."):
        return "rate"
    if t == "projection" and tokens[-1] in (
        "bf16",
        "fp8_block",
        "mxfp8",
        "nvfp4",
        "hbm_one",
        "hbm_peak",
        "l2_one",
        "l2_peak",
        "scalar",
        "quant_elements_us",
    ):
        return "rate"
    if any(
        word in name
        for word in (
            "ratio",
            "fraction",
            "factor",
            "credit",
            "miss_requests",
            "resident_kv",
            "exposure",
            "transition",
            "skew",
            "deferred",
            "cyclic_knee",
            "saturation_ctas",
        )
    ):
        return "empirical"
    if t in ("module", "expanded", "absorbed", "pipeline", "delta") and "_us" not in name:
        return "empirical"
    return "primitive"


def canonical(model, name):
    if model.startswith("gemm/") and name.startswith("projection."):
        return "projection:" + name
    # Scope-specific duplicate allowlist, with value equality checked after grouping.
    if model.startswith("moe/") and name.startswith(("aux.", "bandwidth.", "ready.")):
        return "moe:" + name
    if model.startswith("gemm/") and (name.startswith("cache.") or name in ("hbm", "l2_bw")):
        return "low:" + name
    if model in (ATT, FAMILY):
        if name.startswith("tile_rates."):
            return FIXED + ":params." + name.split(".")[-1]
        if name.startswith("projection."):
            return "projection:" + name.replace("projection.parameters.", "projection.")
        if name.startswith(("memory.", "hardware.memory.")):
            return "memory:" + name.removeprefix("hardware.")
        if name.startswith("v41.v41_resources.parameters.rates."):
            return "projection:projection." + name.split(".")[-1]
        if name.startswith("v41.v41_resources.parameters.graph.") or name.endswith(
            (".parameters.aux.vector", ".parameters.projection.split_k")
        ):
            return "projection:projection." + name.split(".")[-1]
    return model + ":" + name


def grade(model, name, kind):
    if name.startswith("linear_services.") or (
        model.startswith("gemm/") and name.startswith("projection.")
    ):
        return "C" if kind == "rate" else "D"
    if kind == "hardware":
        return "A"
    if kind in ("dispatch", "geometry", "axis"):
        return "D"
    if kind == "metadata":
        return "excluded"
    if model in (FIXED, PROD):
        from arch_sim.transfer.mapping import inventory, map_profile, source_profile

        from .routes import path

        rules = map_profile(source_profile(path(model)), inventory()["b200"])[2]
        rule = rules[name.split(".")[-1]]["rule"]
        return (
            "D"
            if rule.startswith(("same_stack", "same_protocol", "conditional", "unchanged", "fixed"))
            else "B"
            if "resident" in rule
            else "C"
        )
    if name.endswith(".elements_per_sm_us") or name.startswith("module.packed_rates."):
        return "C"
    if model.startswith("gemm/") and name in ("hbm", "l2_bw"):
        return "C"
    if model.startswith("moe/") and name.startswith(("bandwidth.", "ready.", "mma_ns.")):
        return "C"
    if model == FAMILY:
        if name.startswith(
            ("hardware.memory.", "projection.parameters.", "v41.v41_resources.parameters.rates.")
        ) and not name.endswith(("launch", "join", "cyclic_knee", "projection.parameters.hbm_one")):
            return "C"
        if name.endswith(
            (
                "v4_decode_resource.main.tile_us",
                "core.first",
                "core.tile",
                "index.scan",
                "index.select",
                "index.publish",
                "kv_tile_us",
                "projection.split_k",
                "aux.vector",
            )
        ):
            return "C"
        return "D"
    if model == FAM:
        return "C"
    # Device-dependent multipliers on the result do not re-calibrate a fitted table.
    if model == ATT and name.startswith(("memory.", "projection.")) and not name.endswith("launch"):
        return "C"
    return "D"


def units(model, name):
    """Units of stored values. Feature coefficients are not hardware throughputs."""
    field = name.split(".")[-1]
    if name.startswith("linear_services.") or (
        model.startswith("gemm/") and name.startswith("projection.")
    ):
        if field in ("tc1", "tc2", "fp8_block", "nvfp4"):
            return "FLOP/us"
        if field == "overlap":
            return "fraction"
        if field in ("hbm_one", "l2_one", "packet", "hbm", "l2", "reduce_rate"):
            return "B/us"
        return "us/K" if field.endswith("_step") else "us"
    if name == "miss_ns":
        return "ns"
    if name.startswith("module.packed_rates."):
        return "element/us/SM"
    if model in (FIXED, PROD) or name.startswith("tile_rates."):
        if field.endswith("bytes_ns"):
            return "B/ns"
        return {
            "tensor_flops_ns": "FLOP/ns/SM",
            "scores_ns": "score/ns",
            "tc_ns": "ns/1048576 FLOP",
            "exp2_ns": "ns/element",
            "act_step": "ns/item",
            "alu_ns": "ns/op",
            "dual_overlap": "fraction",
            "layout_extra": "ratio",
            "warm_window_bytes": "B",
        }.get(field, "ns")
    if model.startswith("gemm/"):
        if name.startswith("activation."):
            return "us"
        if ".multigroup." in name:
            return "element/us/SM" if field == "elements_per_sm_us" else "us"
        if name in ("hbm", "l2_bw"):
            return "B/us"
        return "us" if ".us." in name else "us/recipe feature"
    if model.startswith("moe/"):
        if name.startswith("mma_ns."):
            return "ns"
        if name.startswith("bandwidth."):
            return "B/us"
        if name.startswith("aux.rates_per_sm."):
            return "op/us/SM"
        if name in ("aux.overlap", "l2_exposure"):
            return "ratio"
        return "us/B" if name == "drain" else "us"
    if name.startswith(("memory.", "hardware.memory.")) or field in (
        "hbm_peak",
        "l2_peak",
        "hbm_one",
        "l2_one",
    ):
        return "B/us"
    if field in ("bf16", "mxfp8", "fp8_block", "nvfp4", "scalar"):
        return "FLOP/us"
    if field == "quant_elements_us":
        return "element/us"
    if field.endswith("_bytes"):
        return "B"
    if field.endswith(("_fraction", "_ratio", "_factor", "exposure", "cyclic_knee")):
        return "ratio"
    if field.endswith("_us") or name.startswith(("ready.", "tail.")) or ".update_us." in name:
        return "us"
    if name.startswith("projection."):
        return "us/K" if field.endswith("_step") else "us"
    if (
        field
        in (
            "l2_read_per_operand",
            "l2_miss_requests_per_byte",
            "l2_useful_rate_inverse",
            "l2_miss_extra",
            "read_factor_long",
        )
        or ".l2_fill_transition." in name
    ):
        return "ratio"
    if field == "partial_workspace_bytes_per_cta":
        return "B/CTA"
    if name == "module.convert":
        return "op/head"
    if (
        ".shell_us." in name
        or ".map_us." in name
        or ".cold." in name
        or field in ("join", "vector", "launch", "first", "output_launch", "split_k", "startup", "credit")
    ):
        return "us"
    # Model-specific features include wave counts, tiles, normalized bytes and intercepts.
    # The expression in the named recipe defines the divisor for each vector entry.
    return "us/recipe feature"


def catalog():
    manifest = {}
    local_count = 0
    registry_count = sum(1 for x in load(SERVICES)["services"].values() for _ in leaves(x["values"]))
    aliases = defaultdict(list)
    for file in sorted(BASE.rglob("*.json")):
        if file == BASE / "services.json":
            continue
        key = str(file.relative_to(BASE).with_suffix(""))
        doc = load(file)
        if key in LIVE:
            local_count += sum(category(key, n) in CAL for n, _, _ in leaves(doc))
        refs = doc.get("bindings", {})
        doc = expand(doc)
        counts = Counter()
        items = {}
        for n, obj, k in leaves(doc):
            kind = category(key, n)
            counts[kind] += 1
            if key in LIVE and kind in CAL:
                value = obj[k]
                reference = next(
                    (
                        ref + n[len(prefix) :]
                        for prefix, ref in refs.items()
                        if n == prefix or n.startswith(prefix + ".")
                    ),
                    None,
                )
                items[n] = {
                    "kind": kind,
                    "value": value,
                    "grade": grade(key, n, kind),
                    "unit": units(key, n),
                    "source": reference or "local",
                    "scope": n.split(".")[0],
                }
                aliases[canonical(key, n), value].append(key + ":" + n)
        manifest[key] = {
            "status": "default_audit"
            if key in LIVE
            else "primitive_bundle"
            if key.startswith("common/primitives/")
            else "dispatch"
            if counts["dispatch"]
            else "alternative",
            "profile_id": doc.get("profile_id"),
            "protocol": doc.get("protocol", doc.get("protocols", doc.get("schema"))),
            "numeric": sum(counts.values()),
            "counts": dict(counts),
            "coefficients": items,
        }
    duplicates = [values for values in aliases.values() if len(values) > 1]
    return {
        "files": manifest,
        "physical_slots": {
            "local": local_count,
            "shared": registry_count,
            "total": local_count + registry_count,
        },
        "stored": sum(d["numeric"] for d in manifest.values()),
        "calibration": sum(len(d["coefficients"]) for d in manifest.values()),
        "distinct": len(aliases),
        "duplicates": duplicates,
    }
