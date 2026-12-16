"""Public workload inventory. No writes to model inputs or profile directories."""

from pathlib import Path

from arch_sim.core.codec import load

BASE = Path("profiles/sm100/b200")
WORK = Path("configs/workloads")
TARGETS = ("b200", "b300_148", "b300_160", "dv100p", "dv105")
FIXED = "common/fixed"
PROD = "common/production"
ATT = "attention/production"
FAM = "attention/layer"


def path(key):
    return BASE / (key + ".json")


def workloads():
    for key, row in load("data/suites/single.json").items():
        yield key, row["profile"], row["problem"]


def impact(t, base):
    return round(100 * (1 - t / base), 5)


def device(change):
    from arch_sim.transfer.mapping import inventory

    d = inventory()["b200"].copy()
    factor = 1
    if change == "hbm":
        d["hbm_bandwidth_Bps"] *= 1.2
    if change == "capacity":
        d["l2_capacity_bytes"] = 32 * round(d["l2_capacity_bytes"] * 1.2 / 32)
    if change == "tensor":
        factor = 1.2
    if change.startswith("sm_"):
        n = d["num_sms"]
        d["num_sms"] = round(n * 1.2)
        if change == "sm_per_sm":
            factor = d["num_sms"] / n
            d["scalar_flops_s"] *= factor
    d["bf16_tensor_flops_s"] *= factor
    return d, factor


AXES = ("tensor", "hbm", "l2", "capacity", "sm_total", "sm_per_sm")


def target_checks(s, key):
    from arch_sim import predict_target

    out = {}
    for t in TARGETS:
        r = predict_target(s, source_profile=path(key), target=t, scenario=True, solver="exact_fast")
        out[t] = {
            k: r[k]
            for k in ("status", "reason", "transfer_kind", "latency_us", "source_us", "scenario_us")
            if k in r
        }
    return out
