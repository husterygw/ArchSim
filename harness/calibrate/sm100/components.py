"""Extract only service coefficients and launch cards from pinned calibration inputs."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from arch_sim.core.codec import digest, load

from . import (
    chunk_resource,
    delta_module,
    mla,
    recurrent,
    speculative,
    v4_compressor_resource,
    v41_indexer,
    v41_replay,
)
from .attention import ROOT
from .projection import packed_rates
from .stages import evidence
from .writer import fit

SOURCE = Path("data/sources/attention")


def tile_probes(sources):
    from statistics import median

    from microbench.common.clocks import histogram

    from .attention import read

    path = ROOT / "first_tile.json.gz"
    sources["first_tile"] = sha256(path.read_bytes()).hexdigest()
    record = read(path)
    if record["device"] != "NVIDIA B200" or record["vllm"] != "0.32.0":
        raise ValueError("invalid SM100 probes")
    times = {}
    for row in record["rows"]:
        if set(histogram(record, start=row["start"], end=row["end"])) != {"1965"}:
            raise ValueError("uncertified SM clock")
        if row["case"].get("role") == "m3_core":
            main, merge = row["kernels"]
            if (
                "SparseAttentionForwardSm100" not in main["kernel"]
                or "ForwardCombine" not in merge["kernel"]
            ):
                raise ValueError("missing M3 prefill decomposition")
            times["main"] = median(main["samples_us"])
            times["merge"] = median(merge["samples_us"])
            continue
        if row["case"].get("role") == "score":
            (kernel,) = row["kernels"]
            b = row["case"]["b"]
            if kernel["launch"]["grid"] != [b, 256, 1]:
                raise ValueError("unexpected M3 score grid")
            times["score" + str(b)] = median(kernel["samples_us"])
            continue
        if row["case"].get("role") == "combine":
            (kernel,) = [x for x in row["kernels"] if "splitkv_combine" in x["kernel"]]
            times["combine" + str(row["case"]["b"])] = median(kernel["samples_us"])
            continue
        (kernel,) = row["kernels"]
        key = str(row["case"].get("dim", "k2q"))
        if key == "k2q":
            if kernel["kernel"] != "build_k2q_csr":
                raise ValueError("missing reverse index")
        elif "H" + key + "PagedKv" not in kernel["kernel"] or kernel["launch"]["grid"] != [16, 3, 1]:
            raise ValueError("wrong decode kernel")
        times[key] = median(kernel["samples_us"])
    # Separate fixed reduction startup and per-partial issue at 8/64 producers.
    step = (times["combine1"] - times["combine8"]) / (64 - 8)
    # A fixed split grid launches 256 CTAs per request, including empty ranges.
    from math import ceil

    wave = (times["score48"] - times["score3"]) / (ceil(48 * 256 / 148) - ceil(3 * 256 / 148))
    return {
        "m3_prefill_us": times["main"],
        "m3_merge_us": times["merge"],
        "score_wave_us": wave,
        "combine_base_us": times["combine8"] - 8 * step,
        "combine_step_us": step,
        "wide_decode_extra_us": {k: times[k] - times["128"] for k in ("256", "512")},
        "k2q_us": times["k2q"],
    }


def worker(proj):
    sources = {}

    def read(name):
        if name in ("mla_ragged", "mla_nonsplit"):
            key = name.removeprefix("mla_")
            fit_rectangle = mla.ragged if key == "ragged" else mla.nonsplit
            doc = fit_rectangle(ROOT / (key + ".json.gz"))
            data = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode()
        else:
            data = (SOURCE / (name + ".json")).read_bytes()
            doc = json.loads(data)
        sources[name] = sha256(data).hexdigest()
        return doc

    def pick(d, keys):
        return {k: d[k] for k in keys.split()}

    sources["projection"] = proj["id"]
    hw = read("resource_profile")
    paged = {}
    cells = read("page_pipeline")["cells"]
    tails = {}
    for dtype in ("bf16", "fp8"):
        w = read("worker_paged_decode" + ("_fp8" if dtype == "fp8" else ""))
        paged[dtype] = pick(w, "dispatch shell_us update_us cache")
        for batch, card in w["dispatch"].items():
            key = f"{int(batch) * 8}/8/{card['grid'][0]}"
            if card["mode"] == "cluster" and key in cells and cells[key]["eligible"]:
                tails[key] = cells[key]["steady_per_tile"]
    expanded = read("worker_mla_expanded")
    release = read("mla_projection")
    if release["source"] != expanded["id"]:
        raise ValueError("MLA component source mismatch")
    fa = pick(expanded["services"], "concat gather copy merge writer") | release["attention"]
    fa["first_us"] = release["services"]["first_us"]
    layer = read("mla_worker_module")
    decode = read("mla_worker_decode")
    ragged = read("mla_ragged")
    p = {
        "schema": "b200.attention.worker.1",
        "tile_setup": tile_probes(sources),
        "sources": sources,
        "peaks": load("configs/recipes/rates.json"),
        "projection": {
            k: v
            for k, v in proj["parameters"].items()
            if not k.startswith("mxfp8")
            and k not in ("join", "cyclic_knee", "quant_fill", "quant_elements_us")
        },
        "paged": paged,
        "tail": tails,
        "pipeline": read("paged_pipeline")["anchors"],
        "ready": hw["first_ready_extra_us"]["tma"],
        "absorbed": pick(read("worker_mla_decode"), "main dispatch merge update_us"),
        "expanded": fa,
        "module": {
            "rope": layer["glue"]["rope"],
            "reduction": decode["reduction"],
            "core": decode["core"],
            "output": decode["output"]["fp8_block"],
            "output_launch": layer["projection"]["fp8_block"][0],
            "ragged": ragged["coefficients"],
            "convert": ragged["stage_us"]["convert"]["1048576"] / 1048576,
            "fa": read("mla_nonsplit")["coefficients"],
        },
        "memory": hw["memory"],
    }
    p["saturation"] = ["dense/bf16", "paged/bf16"]
    p["module"]["packed_rates"], sources["packed_rates"] = packed_rates()
    return fit(p)


def families(proj):
    raw = load(SOURCE / "resource_profile.json")
    index = v41_indexer.build(raw, evidence("v41_indexer_probes"), evidence("v41_indexer_worker"))
    index.pop("id")
    index["verified_routes"] = load("configs/recipes/attention_routes.json")["v41_indexer"]
    index["id"] = digest(index)
    derived = {
        **recurrent.build(raw),
        "v41_indexer_resource": index,
        "v41_replay_resource": v41_replay.build(raw, evidence("v41_replay_probes")),
        "v4_compressor_resource": v4_compressor_resource.build(
            raw, evidence("v4_compressor_worker"), evidence("v4_compressor_probe")
        ),
    }
    groups = {
        "v4": "v4_projection v4_compressor_resource v4_csa_indexer_resource v4_csa_resource v4_decode_resource dsa_indexer_resource",
        "v41": "v41_resources v41_compressor_resource v41_decode_resource v41_indexer_resource v41_replay_resource",
        "delta": "gdn_packed recurrent_resource recurrent_warp recurrent_cache",
    }
    doc = {
        "schema": "b200.attention.families.1",
        "hardware": {k: raw[k] for k in ("inventory", "memory", "launch_us", "id")},
        "projection": deepcopy(proj),
    }
    for group, names in groups.items():
        doc[group] = {}
        for name in names.split():
            if name in derived:
                doc[group][name] = derived[name]
            else:
                doc[group][name] = load(SOURCE / (name + ".json"))
    for name, module in (
        ("chunk_resource", chunk_resource),
        ("delta_module_resource", delta_module),
        ("speculative_resource", speculative),
    ):
        doc["delta"][name] = module.build(raw, doc)
    doc["delta"]["gdn_packed"] = {k: doc["delta"]["gdn_packed"][k] for k in ("id", "stages")}
    doc["delta"]["gdn_packed"]["stages"] = {"conv": doc["delta"]["gdn_packed"]["stages"]["conv"]}
    projection = doc["projection"]["parameters"]
    resources = doc["v41"]["v41_resources"]
    for group in ("rates", "graph", "projection", "aux"):
        for key in resources["parameters"][group]:
            if resources["parameters"][group][key] != projection[key]:
                raise ValueError(f"Inconsistent shared projection measurement: {key}")
    for k in (
        "mxfp8_fill",
        "mxfp8_step",
        "mxfp8_short_step",
        "quant_fill",
        "quant_elements_us",
        "cyclic_knee",
    ):
        del projection[k]
    return dict(doc, profile_id=digest(doc))
