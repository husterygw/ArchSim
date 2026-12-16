from collections import defaultdict
from statistics import median

import numpy as np

from arch_sim.core.codec import digest
from arch_sim.operators.attention.recipes.sm100.families.v41 import replay as model
from arch_sim.operators.attention.recipes.sm100.families.v41.worker_module import DIMENSIONS

from .stages import nonnegative_fit


def fit(x, y):
    return nonnegative_fit(np.asarray(x), np.asarray(y))


def spec(lengths, hit):
    requests = []
    for i, length in enumerate(lengths):
        past = 8192 if length > 8192 else 0
        requests.append(
            {"id": str(i), "past_tokens": past, "query_tokens": length - past, "prefix_hit_tokens": hit}
        )
    return {
        "family": "deepseek_v41",
        "boundary": "swa_replay",
        "execution": "vllm_worker",
        "requests": requests,
    }


def topology(rows, plan, actual):
    for name, expected in plan.items():
        if actual[name] != expected:
            raise ValueError(
                f"worker {name} differs for {rows}: {str(actual[name])[:120]} != {str(expected)[:120]}"
            )
    expected_pages = sum((r["past"] + r["replay"]) // 128 * 4 for r in rows.values() if r["replay"])
    if actual["protected_pages"] != expected_pages:
        raise ValueError("protected page count mismatch")
    for role, job in model.work(rows, plan).items():
        witness = actual["evidence"][role]
        if witness["gather"] != job["gather"] or witness["writes"] != job["rows"]:
            raise ValueError(f"{role} window mismatch: {witness}, {job}")
        if actual["native"]["samples"] and witness.get("selected", 0) != job["selected"]:
            raise ValueError(f"{role} selected row mismatch")
        if role.endswith("full"):
            for key in ("main", "index"):
                if (witness[key], witness[key + "_outer"]) != (job["published"], job["outer_published"]):
                    raise ValueError(f"{role} publication mismatch: {witness}, {job}")


def build(hw, raw):
    if raw["protocol"] != "v41_replay_probe" or raw["device"] != "NVIDIA B200" or raw["vllm"] != "0.32.0":
        raise ValueError("requires local B200 worker stage evidence")
    cfg = dict(raw["config"])
    schedule = {k: cfg.pop(k) for k in ("graphs", "subgraphs", "threshold")}
    if cfg != DIMENSIONS or schedule["threshold"] != 768:
        raise ValueError("unexpected V4.1 worker")
    design = defaultdict(lambda: ([], []))
    for row in raw["rows"]:
        actual = row["steps"][-1]
        rows = model.requests(spec(row["lengths"], row["hit"]))
        if any(actual[k] and actual[k]["samples"] for k in ("native", "control")):
            raise ValueError("whole-graph time not allowed for calibration")
        topology(rows, model.layout(rows, schedule), actual)
        for path in ("native", "control"):
            if actual[path] is None:
                continue
            plan = model.layout(rows, schedule, control=path == "control")
            layers = model.work(rows, plan)
            for stage, kind, features in model.services(layers, plan, hw["inventory"]["sm_count"]):
                transform = model.resource_features
                kind, features = transform(kind, features)
                x, y = design[kind]
                x.append(features)
                y.append(median(actual[path]["services"][stage]))
    rates = {name: fit(x, y) for name, (x, y) in sorted(design.items())}
    body = {
        "kind": "b200_v41_replay",
        "base_id": hw["id"],
        "probe_id": raw["id"],
        "schedule": schedule,
        "rates": rates,
        "nonzero": sum(bool(v) for vals in rates.values() for v in vals),
    }
    return dict(body, id=digest(body))
