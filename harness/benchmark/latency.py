"""Time public CPU calls in microseconds. All comparisons use the frozen suite."""

import argparse
import csv
import sys
from collections import defaultdict
from math import isclose
from statistics import mean, median, quantiles
from time import perf_counter_ns

from arch_sim import ArchSim, predict, predict_target
from arch_sim.core.codec import load
from harness.validate.routes import TARGETS, path


def timed(call, count=1):
    start = perf_counter_ns()
    for _ in range(count):
        value = call()
    return value, (perf_counter_ns() - start) / (1000 * count)


def stats(samples):
    p90 = quantiles(samples, n=10, method="inclusive")[8] if len(samples) > 1 else samples[0]
    return len(samples), round(median(samples), 3), round(p90, 3), round(mean(samples), 3)


def diagnostic(target, q, profile):
    if target == "b200":
        result = predict(q, profile=profile, solver="exact_fast")
    else:
        result = predict_target(
            q, source_profile=profile, target=target, scenario=True, solver="exact_fast"
        )
    return result["latency_us"]


def group(row):
    op = row["problem"]["kind"]
    return "event_" + op if row["profile"].startswith("common/") else op


def benchmark(target, suite, repeat, compare=False):
    if repeat < 1:
        raise ValueError("expected positive repeat count")
    samples = defaultdict(list)
    scenario = target != "b200"
    sim, first = timed(lambda: ArchSim(target, scenario=scenario))
    yield "init", "first", *stats([first]), ""
    initial = []
    for _ in range(repeat):
        plain, cost = timed(lambda: ArchSim(target, scenario=scenario, cache_size=0))
        initial.append(cost)
    yield "init", "repeat", *stats(initial), ""
    for name, row in suite.items():
        expected = row["targets"][target]
        if expected["status"] != "estimated":
            continue
        op = group(row)
        q = row["problem"]
        profile = path(row["profile"])
        # Warm up imports and code paths without retaining any shape result in plain.
        modes = [("uncached", lambda q=q: plain.latency(q), 1e6)]
        if compare:
            modes.append(("diagnostic", lambda q=q, profile=profile: diagnostic(target, q, profile), 1))
        for mode, call, factor in modes:
            call()
            times = []
            for _ in range(repeat):
                value, cost = timed(call)
                if not isclose(value * factor, expected["latency_us"], abs_tol=1e-9, rel_tol=1e-10):
                    raise ValueError((target, name, mode, value))
                times.append(cost)
            samples[op, mode].append(median(times))
        sim.clear_cache()
        result = sim.latency(q)
        if sim.cache_info().currsize:
            times = []
            for _ in range(repeat):
                value, cost = timed(lambda q=q: sim.latency(q), 32)
                if value != result:
                    raise ValueError((target, name, "unstable cache"))
                times.append(cost)
            samples[op, "hit"].append(median(times))
            if sim.cache_info().hits != repeat * 32:
                raise ValueError("expected cache hits")
    for (op, mode), values in sorted(samples.items()):
        yield op, mode, *stats(values), int(mode == "hit")

    def decode(past):
        return sim.attention(family="dense", phase="decode", batch_size=8, q_len=1, past_len=past)

    def ffn():
        return sim.moe(
            num_tokens=512,
            hidden_size=4608,
            intermediate_size=2048,
            global_num_experts=6,
            topk=2,
            dtype="fp8",
            distribution="balanced",
        )

    for label, call in [
        ("gemm", lambda: sim.gemm(128, 4096, 7168, dtype="fp8")),
        ("attention", lambda: decode(4095)),
        ("moe", ffn),
    ]:
        sim.clear_cache()
        call()
        times = [timed(call, 32)[1] for _ in range(100)]
        yield label, "shape_hit", *stats(times), 1

    for mode in ("decode", "mixed"):
        sim.clear_cache()
        times = []
        for past in range(4096, 4224):
            times.append(timed(lambda past=past: decode(past))[1])
            if mode == "mixed":
                times.append(timed(lambda: sim.gemm(128, 4096, 7168, dtype="fp8"))[1])
                times.append(timed(ffn)[1])
        info = sim.cache_info()
        yield "sequence", mode, *stats(times), round(info.hits / (info.misses + info.hits), 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--compare", action="store_true", help="Also time complete diagnostic calls")
    args = parser.parse_args()
    suite = load("data/suites/single.json")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["target", "group", "mode", "n", "p50_us", "p90_us", "mean_us", "hit_rate"])
    for target in [args.target] if args.target else TARGETS:
        for record in benchmark(target, suite, args.repeat, args.compare):
            writer.writerow([target, *record])
