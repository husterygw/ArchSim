"""Link runtime fields to actual storage. Never merge equal-valued coefficients."""

from collections import Counter, defaultdict
from functools import lru_cache

from arch_sim.core.codec import load
from arch_sim.hardware.calibration import SERVICES
from arch_sim.transfer.mapping import inventory, map_profile, source_profile

from .catalog import FAMILY
from .routes import ATT, FAM, FIXED, PROD, path


def location(model, name):
    if model == FAM and not name.startswith(("batch.", "critical.")):
        model = FAMILY
    return model + ":" + name


@lru_cache(maxsize=2)
def window_rules(model):
    return map_profile(source_profile(path(model)), inventory()["b200"])[2]


def mechanism(model, name, kind):
    """Scaling of the service term; never promote a fitted slope to a peak."""
    if name == "miss_ns":
        return "per_sm_copy"
    if name.startswith("linear_services."):
        field = name.split(".")[-1]
        if field in ("tc1", "tc2"):
            return "device_tensor"
        if field in ("launch", "reduce_launch", "overlap"):
            return "same_protocol"
        return {
            "l2": "device_l2",
            "hbm": "hbm_ratio",
            "tmem": "per_sm_scalar",
            "reduce_rate": "min_l2_copy",
        }.get(field, "per_sm_copy")
    if model in (FIXED, PROD):
        return window_rules(model)[name.split(".")[-1]]["rule"]
    if model.startswith("gemm/"):
        if name.startswith("projection."):
            field = name.split(".")[-1]
            if field.endswith("_step"):
                return "per_sm_scalar"
            if field.endswith("_fill"):
                return "same_protocol"
            return "per_sm_copy" if field.endswith("_one") else "device_tensor"
        if name.startswith("activation.") or ".multigroup." in name:
            return (
                "per_sm_issue_with_clock"
                if name.endswith(("wave_us", "tile_us", "elements_per_sm_us"))
                else "launch_over_clock"
            )
        if name == "hbm":
            return "hbm_ratio"
        if name == "l2_bw":
            return "device_l2"
        if name.startswith("core."):
            return "same_protocol" if name.endswith(".0") else "per_sm_scalar"
        if name.startswith("services.quant."):
            return ("same_protocol", "device_scalar", "device_scalar", "hbm_ratio")[
                int(name.split(".")[-1])
            ]
        if name.startswith("services.") and name.endswith(".0"):
            return "same_protocol"
        return "device_copy"
    if model.startswith("moe/"):
        if name.startswith("bandwidth."):
            return "hbm_injection_curve" if ".hbm." in name else "copy_injection_over_device_l2"
        if name == "aux.rates_per_sm.exp2":
            return "per_sm_sfu"
        if name in ("drain", "mma_ns.scale_pair"):
            return "per_sm_copy"
        if name.startswith("mma_ns."):
            return "per_sm_issue_floor"
        if name.startswith(("aux.rates_per_sm.", "aux.per_sm_us.")):
            return "rounded_work_per_sm_scalar_proxy"
        if name.startswith("ready."):
            return "local_copy_plus_miss_delay"
        return "same_recipe_recompute_work"
    if name.startswith("tile_rates.") or name.endswith(
        (
            "steady_tile_us",
            "core.first",
            "warm_shell_us",
            "direct_setup_us",
            "split_setup_us",
            "swa.setup_us",
            "compressed.setup_us",
            "split_service_us",
        )
    ):
        return "resource_envelope"
    if model == FAM:
        return "per_sm_scalar_proxy"
    if name.startswith(("memory.", "hardware.memory.")):
        if ".hbm." in name:
            return "hbm_injection_curve" if model == ATT else "recipe_hbm_ratio_or_injection_curve"
        return "packet_scalar_proxy"
    if name.startswith(("projection.", "v41.v41_resources.parameters.rates.")):
        leaf = name.split(".")[-1]
        if model == ATT:
            if leaf in ("bf16", "fp8_block", "nvfp4"):
                return "precision_peak_ratio"
            if leaf.endswith("_step"):
                return "inverse_scalar_clock"
            return {
                "l2_one": "scalar_clock",
                "l2_peak": "scalar_ratio",
                "scalar": "scalar_ratio",
                "hbm_one": "hbm_ratio",
                "hbm_peak": "hbm_ratio",
            }.get(leaf, "constant")
        if leaf in ("bf16", "fp8_block", "mxfp8", "nvfp4"):
            return "fp8_peak_proxy" if leaf == "mxfp8" else "precision_peak_ratio"
        if leaf in ("scalar", "quant_elements_us", "l2_peak"):
            return "scalar_ratio"
        if leaf == "hbm_one" and name.startswith("projection."):
            return "scalar_clock_capped_by_hbm_peak"
        if leaf.endswith(("_step", "_fill")) or leaf in ("split_k", "vector"):
            return "inverse_scalar_clock"
        return {"l2_one": "scalar_clock", "hbm_one": "hbm_ratio", "hbm_peak": "hbm_ratio"}.get(
            leaf, "constant"
        )
    if model == FAMILY and name.endswith(
        ("v4_decode_resource.main.tile_us", "core.tile", "index.scan", "kv_tile_us")
    ):
        return "resource_envelope"
    if (
        model == FAMILY
        and name.startswith("v41.v41_resources.parameters.")
        and name.endswith(
            ("core.first", "projection.split_k", "aux.vector", "index.select", "index.publish")
        )
    ):
        return "inverse_scalar_clock"
    if model == ATT:
        if name.startswith("tile_setup."):
            if name.endswith("combine_step_us"):
                return "per_sm_scalar"
            if name.endswith(("combine_base_us", "m3_merge_us", "m3_prefill_us")):
                return "same_protocol"
            return "inverse_scalar_clock"
        if name.startswith(("ready.", "paged.")):
            return "source_table_or_protocol"
        if name.startswith("tail."):
            return "interpolated_over_scalar_clock"
        if name.startswith("pipeline."):
            return "producer_and_online_envelopes"
        if name.startswith("module.packed_rates."):
            return "per_sm_scalar_proxy"
        if name.startswith("module.core."):
            return "launch_plus_clock_and_hbm_features"
        if name.startswith(("module.fa.", "module.ragged.")):
            return "startup_or_bytes_or_resource_envelope"
        if name.startswith("module.output.quant."):
            return "constant" if name.endswith(".0") else "bytes_over_scalar_ratio"
        if name.startswith("module.output."):
            return "special_output_stream_and_tensor"
        if name.startswith("absorbed."):
            return "latent_geometry_and_exposure"
        if name.startswith("expanded."):
            return "expanded_stage_features"
    # Scope-specific terms can enter several expressions. Record the limit
    # explicitly instead of inferring a hardware law from the field name.
    return "recipe_specific_" + kind


def origin(model, name, kind):
    if name == "miss_ns":
        return "production_tma_delta"
    if model.startswith("gemm/"):
        return "probe_median" if kind == "table" or name.endswith(".cold") else "probe_fit"
    if model.startswith("moe/"):
        return "detached_template_exposure"
    if model == ATT and name.startswith("tile_setup."):
        return "isolated_cuda_graph_probe"
    if model == ATT and name.startswith("module.packed_rates."):
        return "isolated_packed_quantization"
    if model == ATT and (name.startswith(("module.", "expanded."))):
        return "worker_stage_coefficients"
    if model == FAMILY:
        return "imported_family_profile"
    if model == FAM:
        return "publication_and_batch_probes"
    if model in (FIXED, PROD):
        return "frozen_bf16_service"
    return "worker_profile"


def ledger(catalog, cases):
    entries = {}
    registry = load(SERVICES)["services"]
    sources = {}
    for model, doc in catalog["files"].items():
        if not doc["coefficients"]:
            continue
        source = load(path(model))
        sources[model] = {
            "profile_id": doc["profile_id"],
            "protocol": doc["protocol"],
            "sources": source.get("sources", {}),
        }
        for name, field in doc["coefficients"].items():
            address = location(model, name)
            ref = field["source"]
            shared = ref != "local"
            slot = "shared:" + ref if shared else address
            entry = entries.setdefault(
                slot,
                {"value": field["value"], "bindings": {}, "read_hits": 0, "stage_hits": 0, "end_hits": 0},
            )
            if entry["value"] != field["value"] or address in entry["bindings"]:
                raise ValueError("ambiguous calibration " + address)
            entry["bindings"][address] = {
                "kind": field["kind"],
                "grade": field["grade"],
                "unit": field["unit"],
                "origin": "shared_service" if shared else origin(model, name, field["kind"]),
                "rule": mechanism(model, name, field["kind"]),
            }
    if len(entries) != catalog["physical_slots"]["total"]:
        raise ValueError("unaccounted physical calibration")
    index = {key: slot for slot, e in entries.items() for key in e["bindings"]}
    for case in cases.values():
        model = case["profile"]

        def slots(keys, model=model):
            return {index[location(model, k)] for k in keys}

        reads = slots(case["reads"])
        for key in reads:
            entries[key]["read_hits"] += 1
        active = slots(case["delta_us"])
        stages = slots(case["stage_active"])
        for key in active:
            entries[key]["end_hits"] += 1
        for key in stages:
            entries[key]["stage_hits"] += 1
        grades = Counter()
        kinds = Counter()
        for name in case["delta_us"]:
            binding = location(model, name)
            field = entries[index[binding]]["bindings"][binding]
            kinds[field["kind"]] += 1
            grades[field["grade"]] += 1
        case["counts"] = {
            "read_slots": len(reads),
            "stage_slots": len(stages),
            "end_slots": len(active),
            "field_grades": dict(grades),
            "field_kinds": dict(kinds),
            "shared_end": sum(k.startswith("shared:") for k in active),
        }
    return {
        "slots": entries,
        "profiles": sources,
        "shared": {k: {n: v for n, v in rec.items() if n != "values"} for k, rec in registry.items()},
    }


def group(case):
    model = case["profile"]
    if model in (FIXED, PROD):
        return ("fixed/" if model == FIXED else "production/") + case["kind"]
    if model == FAM:
        return "family/" + case["request"]["workload"]["family"]
    if model == ATT:
        w = case["request"]["workload"]
        family = w["family"]
        if family == "dense":
            q, kv = w.get("q_heads", 32), w.get("kv_heads", 8)
            family = "mha" if q == kv else "mqa" if kv == 1 else "gqa"
        return "/".join(("worker", family, case["boundary"], w["phase"]))
    return model


def summary(cases, book):
    rows = defaultdict(list)
    for item in cases.values():
        rows[group(item)].append(item)

    def stats(items):
        return {
            "n": len(items),
            "max_stage": max(a["counts"]["stage_slots"] for a in items),
            "max_end": max(a["counts"]["end_slots"] for a in items),
            "min_end": min(a["counts"]["end_slots"] for a in items),
            "max_d": max(a["counts"]["field_grades"].get("D", 0) for a in items),
            "issued_unknown": sum(a["work"]["issued_flops"] is None for a in items),
            "no_traffic": sum(not a["traffic"] for a in items),
        }

    axes = {}
    for axis in next(iter(cases.values()))["axes"]:
        values = [v["axes"][axis] for v in cases.values()]
        axes[axis] = {
            "unavailable": sum(v["gain_pct"] is None for v in values),
            "stage_changed": sum(bool(v.get("affected_stages")) for v in values),
            "stage_only": sum(bool(v.get("affected_stages")) and v["gain_pct"] == 0 for v in values),
            "faster": sum((v["gain_pct"] or 0) > 0 for v in values),
            "slower": sum((v["gain_pct"] or 0) < 0 for v in values),
        }

    return {
        "axes": axes,
        "n": len(cases),
        "recipes": len({v["recipe"] for v in cases.values()}),
        "groups": {k: stats(v) for k, v in rows.items()},
        "fields": sum(len(slot["bindings"]) for slot in book["slots"].values()),
        "slots": len(book["slots"]),
        "read": sum(bool(slot["read_hits"]) for slot in book["slots"].values()),
        "stage_sensitive": sum(bool(slot["stage_hits"]) for slot in book["slots"].values()),
        "end_sensitive": sum(bool(slot["end_hits"]) for slot in book["slots"].values()),
        "targets": {
            t: dict(Counter(v["targets"][t]["status"] for v in cases.values()))
            for t in next(iter(cases.values()))["targets"]
        },
    }
