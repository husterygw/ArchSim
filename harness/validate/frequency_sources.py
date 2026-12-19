"""Map physical storage slots to timing inputs. Exclude dispatch, holdouts and validation."""

import csv
import gzip
import json
from functools import lru_cache
from pathlib import Path

RAW = Path("data/raw/b200")
SOURCE = Path("data/sources")
NORMAL = "逐行记录 1965"
UNKNOWN = "未知"
SUSPECT = "疑似低频"


def fixed(key):
    if key in {"l2_bytes_ns", "hbm_bytes_ns", "cp_latency", "cp_miss"}:
        name = "ready" if key.startswith("cp") else "kv"
        return "arch_sim.calibration.sm100.transports", [f"primitives/transport/{name}.json"]
    if key.endswith(("_ready", "_miss")) and key.startswith(("s2_", "s3_")):
        return "arch_sim.calibration.sm100.transports", ["primitives/axes/first_ready.json"]
    inputs = {
        "graph_envelope": "pipeline/envelope",
        "warm_window_bytes": "pipeline/retention",
        "prefill_skew": "pipeline/causal",
    }
    if key in inputs:
        return "fixed.build", [f"fixed/{inputs[key]}.json"]
    if (
        key.endswith(("_first_miss", "_pressure", "_issue", "_wait", "_refill"))
        and not key.startswith("grouped")
        or key == "stream_bytes_ns"
    ):
        files = ["fixed/pipeline/probes.json"]
        if key.endswith("_wait"):
            files.append("fixed/controls.json")
        return "fixed.build", files
    if key.startswith(("prefill_", "decode_", "wide_")):
        files = ["fixed/detached.json"]
        if key.endswith("_barrier"):
            files.append("fixed/controls.json")
    elif key in {"cold", "launch", "visit", "lookup", "act_launch", "act_step", "grouped_readout"}:
        files = ["fixed/visitor.json"]
    elif key in {"reserve", "masked_store"}:
        files = ["fixed/pressure.json"]
        if key == "masked_store":
            files.append("fixed/controls.json")
    else:
        files = ["fixed/controls.json"]
    return "controls.build", files


def worker(name):
    group, field, *_ = name.split(".")
    if group == "tile_setup":
        return "components.tile_probes", ["attention/first_tile.json.gz"]
    if field in {"writer", "update_us"} or ".update_us." in name:
        return "writer.fit", ["attention/writer.json"]
    if group == "module":
        if field == "packed_rates":
            return "projection.packed_rates", ["gemm/projection/worker.json.gz"]
        if field in {"ragged", "convert", "fa"}:
            method = "nonsplit" if field == "fa" else "ragged"
            return "mla." + method, [f"attention/{method}.json.gz"]
        source = "mla_worker_module" if field in ("rope", "output_launch") else "mla_worker_decode"
    elif group == "paged":
        source = "worker_paged_decode" + ("_fp8" if field == "fp8" else "")
    elif group == "expanded":
        source = (
            "mla_projection" if field.startswith("fa") or field == "first_us" else "worker_mla_expanded"
        )
    else:
        source = {
            "ready": "resource_profile",
            "pipeline": "paged_pipeline",
            "tail": "page_pipeline",
            "absorbed": "worker_mla_decode",
        }[group]
    return "components.worker", [f"@attention/{source}.json"]


def family(name):
    _, field, *_ = name.split(".")
    sources = {
        "recurrent_resource": ("recurrent.resource", ["recurrent/probes.json"]),
        "recurrent_warp": ("recurrent.warp", ["recurrent/warp.json"]),
        "recurrent_cache": ("recurrent.cache", ["recurrent/cache.json"]),
        "v41_indexer_resource": (
            "v41_indexer.build",
            ["v41_indexer_probes.json.gz", "v41_indexer_worker.json.gz"],
        ),
        "v41_replay_resource": ("v41_replay.build", ["v41_replay_probes.json.gz"]),
        "v4_compressor_resource": (
            "v4_compressor_resource.build",
            ["v4_compressor_worker.json.gz", "v4_compressor_probe.json.gz"],
        ),
    }
    for key, folder in (
        ("chunk_resource", "rm20"),
        ("delta_module_resource", "rm21"),
        ("speculative_resource", "speculative"),
    ):
        if field == key:
            return key + ".build", sorted(
                str(p.relative_to(RAW)) for p in (RAW / "attention" / folder).glob("*.json")
            )
    if field in sources:
        method, files = sources[field]
        return method, ["attention/" + f for f in files]
    source = "resource_profile" if field == "launch_us" else field
    return "components.families", [f"@attention/{source}.json"]


def lineage(slot):
    """Timing source groups relative to raw B200, or data/sources for @ imports."""
    owner, name = slot.split(":")
    group, *rest = name.split(".")
    key = rest[-1] if rest else group
    if owner == "common/fixed":
        return fixed(key)
    if owner == "common/production":
        if group == "linear_services":
            if key == "issue":
                return fixed("s2_issue")
            src = (
                "tensor_bf16"
                if key in ("tc1", "tc2", "overlap", "tmem")
                else "bf16_library"
                if key in ("launch", "drain", "reduce_launch", "reduce_rate")
                else "memory"
            )
            return "dispatch.linear_services", [f"@production/{src}.json"]
        if key in {"l2_bytes_ns", "hbm_bytes_ns", "alu_ns", "launch"}:
            return fixed(key)
        if key == "store_bytes_ns":
            return "production.build", ["production/burst.json"]
        if key == "linear_store":
            return "production.build", ["@production/bf16_library.json", "@production/tensor_bf16.json"]
        source = "dsa_resource"
        if key in {"packet_bytes_ns", "ready_ns", "miss_ns"}:
            source = "memory"
        if key in {"dual_overlap", "tensor_flops_ns"}:
            source = "tensor_bf16"
        if key in {"routing_setup", "combine_setup"}:
            source = "resource_bf16"
        return "production.build", [f"@production/{source}.json"]
    if owner == "attention/production":
        return worker(name)
    if owner == "attention/families":
        return family(name)
    if owner == "attention/layer":
        if group == "batch":
            return "attention.parameters", ["attention/v4_probe_0.json.gz", "attention/v4_grid_0.json.gz"]
        return "attention.coefficients", ["attention/v4_busy.json.gz"]
    if owner == "shared":
        if group == "attention_tile":
            return fixed(key)
        if group == "linear":
            return fixed("l2_bytes_ns" if key == "l2_bw" else "hbm_bytes_ns")
        if group == "packets":
            return "components.worker", ["@attention/resource_profile.json"]
        if group == "projection":
            if key.startswith("nvfp4"):
                return "projection.nv_core", ["gemm/projection/nvfp4.json.gz"]
            src = "probes" if key.startswith("fp8_block") or key in ("bf16_step", "bf16_fill") else "shared"
            return "projection.build", [f"gemm/projection/{src}.json"]
        if group == "auxiliary":
            files = ["moe/services.jsonl"]
            if rest[0] != "rates_per_sm":
                files.append("moe/stages.json.gz")
            return "auxiliary.calibrate", files
        if group == "expert_memory":
            return "moe.build", ["@production/resource_bf16.json"]
        if group == "expert_mma":
            return "expert_tensor.measure", ["moe/mma.json.gz"]
        raise ValueError(slot)
    if owner.startswith("moe/"):
        if group == "aux":
            return "moe.build", ["@moe/low_precision.json"]
        files = ["moe/projections.json.gz"]
        if group in ("bandwidth", "ready"):
            files.append("@production/resource_bf16.json")
        return "flow.calibrate / moe.build", files
    if group == "activation":
        names = (
            ["token"]
            if owner == "gemm/fp8"
            else ["single", "column"]
            if key.startswith(("short", "exact"))
            else ["padded"]
        )
        return "gemm.activation", [f"gemm/activation/{f}.jsonl" for f in names]
    if owner == "gemm/nvfp4" and name == "miss_ns":
        return "production.build", ["@production/memory.json"]
    if owner == "gemm/nvfp4":
        return "gemm.nv", ["gemm/probes/nvfp4.jsonl"]
    if owner == "gemm/fp8":
        return "gemm.dynamic", ["gemm/rotation.jsonl" if group == "core" else "gemm/probes/fp8.json"]
    if owner == "gemm/fp8_block":
        name = "deep_input" if group == "input" else rest[0].split("_")[0] + "_core"
        return "gemm.block", [f"gemm/probes/{name}.json"]
    raise ValueError(slot)


def records(file):
    with (gzip.open if file.suffix == ".gz" else open)(file, "rt", encoding="utf-8-sig") as f:
        if ".jsonl" in file.suffixes:
            yield from map(json.loads, f)
        elif ".csv" in file.suffixes:
            yield from csv.DictReader(f, skipinitialspace=True)
        else:
            yield json.load(f)


@lru_cache(None)
def clocks(file):
    """Inventory and start/end snapshots cannot establish a kernel's clock."""
    samples, snapshots, uuids = [], set(), set()

    def walk(obj):
        if isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            for key, value in obj.items():
                if key == "uuid" and isinstance(value, str):
                    uuids.add(value.removeprefix("GPU-"))
                elif key == "clocks.sm" or str(key).startswith("clocks.current.sm"):
                    snapshots.add(int(str(value).split()[0]))
                elif key == "sm_mhz" and isinstance(value, list):
                    snapshots.update(map(int, value))
                elif key == "sm_mhz":
                    samples.append(int(value))
                else:
                    walk(value)

    complete = True
    for doc in records(file):
        walk(doc)
        rows = doc.get("rows") if isinstance(doc, dict) else None
        if file == RAW / "attention/first_tile.json.gz":
            complete &= bool(rows)
            for row in rows:
                values = [mhz for ts, mhz, *_ in doc["samples"] if row["start"] < ts <= row["end"]]
                complete &= bool(values)
                samples.extend(values)
            continue
        complete &= (
            bool(rows)
            and isinstance(rows, list)
            and all(isinstance(row, dict) and "sm_mhz" in (row.get("clock") or {}) for row in rows)
        )
    state = UNKNOWN
    if 1500 in snapshots or 1500 in samples:
        state = SUSPECT
    elif complete and set(samples) == {1965}:
        state = NORMAL
    return state, samples, snapshots, uuids
