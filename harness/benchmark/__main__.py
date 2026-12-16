"""Measure CPU prediction cost and verify the predicted latency on a fixed suite."""

from argparse import ArgumentParser
from collections import Counter
from math import isclose
from statistics import median
from time import perf_counter_ns

from arch_sim import predict
from arch_sim.core.codec import load
from harness.validate.routes import path


def benchmark(repeat):
    if repeat < 1:
        raise ValueError("Expected positive repeat count")
    suite = load("data/suites/single.json")
    for solver in ("reference", "exact_fast"):
        backends = Counter()
        elapsed = []
        for name, row in suite.items():
            profile = path(row["profile"])
            times = []
            for _ in range(repeat):
                start = perf_counter_ns()
                r = predict(row["problem"], profile=profile, solver=solver)
                times.append((perf_counter_ns() - start) / 1e6)
                expected = row["targets"]["b200"]["latency_us"]
                if r["status"] != "estimated" or not isclose(
                    r["latency_us"], expected, abs_tol=1e-9, rel_tol=1e-10
                ):
                    raise ValueError((name, solver, r.get("reason")))
            elapsed.append(median(times))
            backends[r.get("solver_info", {}).get("backend", "reference")] += 1
        print(solver, dict(backends), f"median {median(elapsed):.3f} ms/call")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    benchmark(parser.parse_args().repeat)
