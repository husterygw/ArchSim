"""Fit stage-level MoE wave rates from detached W13/W2 demands and trace durations."""

import gzip
import json
from math import ceil

import numpy as np

from arch_sim.operators.moe.recipes.sm100.precision import DTYPES
from arch_sim.operators.moe.recipes.sm100.precision import MXFP4 as MX
from arch_sim.operators.moe.recipes.sm100.waves import pipeline


def objective(predicted, measured):
    residual = np.abs(np.log(np.maximum(0.1, predicted) / measured))
    return float(np.mean(np.where(residual < 0.20, residual**2, 0.4 * residual - 0.04)))


def closed_form(data, x, fp4):
    # Longest path in the homogeneous depth-d ring. Each return to the
    # same slot costs either d issue/compute intervals or one dependency chain.
    t, l, h, r, m, k, d, static, _ = data
    startup, l2, hbm, ready, extra = x
    link = np.maximum(l * l2, h * hbm)
    if fp4:
        link = np.maximum(link, m * extra)
    else:
        ready = np.where(static, extra, ready)
    interval = np.maximum(link, t) / k
    chain = np.maximum(link / k, r * ready / np.ceil(k / d)) + t / k
    return (
        startup + chain + np.floor((k - 1) / d) * np.maximum(d * interval, chain) + ((k - 1) % d) * interval
    )


def seed_fit(p, data):
    fp4 = p in ("nvfp4", MX)
    # Positive service domains. Only per-kernel CUDA trace durations are targets.
    axes = [
        np.linspace(0.2, 14, 60),
        np.geomspace(0.3, 4, 50),
        np.geomspace(0.7, 3, 40),
        np.geomspace(0.2, 4, 45),
        np.r_[0.0, np.geomspace(0.0001, 0.10, 55)] if fp4 else np.geomspace(0.2, 4, 45),
    ]
    best = (float("inf"), None)
    for initial in (0.6, 1.0, 1.6):
        x = [4.0, initial, 1.0, initial, 0.004 if fp4 else 1.0]

        def score(x=x):
            return objective(closed_form(data, x, fp4), data[-1])

        for _ in range(5):
            before = x.copy()
            for index, axis in enumerate(axes):
                choices = []
                for value in [x[index], *axis]:
                    x[index] = float(value)
                    choices.append((score(), abs(value - (0 if fp4 and index == 4 else 1)), float(value)))
                x[index] = min(choices)[2]
            if x == before:
                break
        best = min(best, (score(), x))
    fields = ("startup_us", "l2", "hbm", "ready", "mask_us" if fp4 else "static_ready")
    return dict(zip(fields, best[1], strict=True))


def arrays(items):
    parts, steps, depth, static, volume, target = zip(*items, strict=True)
    return (
        np.array(parts).T,
        np.array(steps),
        np.array(depth),
        np.array(static),
        np.array(volume),
        np.array(target),
    )


def estimate(data, x, fp4, drain=0.0):
    parts, k, d, static, volume, _ = data
    repeat, _, t, l, h, r, g = parts
    startup, l2, hbm, ready, extra = x
    link = np.maximum(l * l2, h * hbm)
    if fp4:
        link = np.maximum(l * l2 + g * extra, h * hbm)
    else:
        ready = np.where(static, extra, ready)
    interval = np.maximum(link, t) / k
    chain_time = np.maximum(link / k, r * ready / np.ceil(k / d)) + t / k
    wave = (
        chain_time + np.floor((k - 1) / d) * np.maximum(d * interval, chain_time) + ((k - 1) % d) * interval
    )
    return startup + volume * drain + np.sum(wave * repeat, axis=0)


def fit(p, data, initial, drain=0.0):
    fp4 = p in ("nvfp4", MX)
    fields = ("startup_us", "l2", "hbm", "ready", "mask_us" if fp4 else "static_ready")
    axes = [
        np.linspace(0.1, 18, 60),
        np.geomspace(0.3, 4, 48),
        np.geomspace(0.7, 3, 40),
        np.geomspace(0.2, 5, 44),
        np.geomspace(0.0001, 0.1, 52) if fp4 else np.geomspace(0.2, 5, 44),
    ]

    def score(x):
        return objective(estimate(data, x, fp4, drain), data[-1])

    best = None
    for start in ([initial[k] for k in fields], [5.0, 1.0, 1.0, 1.0, 0.01 if fp4 else 1.0]):
        x = list(start)
        for _ in range(6):
            prev = x.copy()
            for i, axis in enumerate(axes):
                options = []
                for val in [x[i], *axis]:
                    x[i] = float(val)
                    options.append((score(x), abs(x[i] - initial[fields[i]]), x[i]))
                x[i] = min(options)[2]
            if x == prev:
                break
        best = min(best or (float("inf"), []), (score(x), x))
    return dict(zip(fields, best[1], strict=True))


def calibrate():
    with gzip.open("data/raw/b200/moe/projections.json.gz") as f:
        observations = json.load(f)
    initial = {p: seed_fit(p, np.array(observations[p]["seed"]).T) for p in DTYPES}
    datasets = {p: arrays(observations[p]["waves"]) for p in DTYPES}
    candidates = []
    for drain in np.arange(0, 17, 4) / (192 * 128 * 4):
        rates = {}
        losses = {}
        for p, data in datasets.items():
            rates[p] = fit(p, data, initial[p], float(drain))
            estimate_us = estimate(data, list(rates[p].values()), p in ("nvfp4", MX), drain)
            losses[p] = objective(estimate_us, data[-1])
        candidates.append({"drain_us_per_byte": float(drain), "losses": losses, "rates": rates})
    best = min(candidates, key=lambda c: sum(c["losses"].values()))
    model = {
        "scope": "sm100_projection_flow",
        "rates": best["rates"],
        "drain_us_per_byte": best["drain_us_per_byte"],
    }
    seed = model["rates"]["nvfp4"].pop("mask_us")
    return model, fit_mask(observations["matched"], model, seed)


def fit_mask(groups, model, seed):
    """Compare equal-work W13 stages with and without masked rows on uniform expert groups."""
    rates = model["rates"]["nvfp4"]

    def latency(row, span, rate):
        parts, steps, depth, k, volume, fraction, fused, _ = row
        drain = volume * model["drain_us_per_byte"]
        total = rates["startup_us"] + drain
        for i, (repeat, _, tensor, l2, hbm, ready, mask) in enumerate(parts):
            hot = l2 * rates["l2"]
            exposed = max(0.0, mask * min(1.0, span / (steps * k)) * rate - fraction * hot)
            copy = max(hot + exposed, hbm * rates["hbm"])
            duration = pipeline(
                steps, depth, copy / steps, ready * rates["ready"] / ceil(steps / depth), tensor / steps
            )
            total += repeat * duration
            if fused:
                total += max(0.0, drain - duration) * (repeat - int(i == len(parts) - 1))
        return total

    matched = []
    for group in groups:
        (anchor,) = [r for r in group if not r[5]]
        bias = anchor[-1] - latency(anchor, 1, seed)
        matched.extend((r, bias) for r in group if r[5])
    gold = np.array([r[-1] for r, _ in matched])

    def loss(span, rate):
        return objective(np.array([bias + latency(row, span, rate) for row, bias in matched]), gold)

    rates_to_try = [seed, *np.geomspace(0.01, 0.08, 51)]
    scores = []
    for span in sorted({r[1] * r[3] for r, _ in matched}):
        rate = float(min(rates_to_try, key=lambda rate: loss(span, rate)))
        scores.append((loss(span, rate), span, rate))
    if scores[-1][0] <= min(scores)[0]:
        raise ValueError("no evidence for gather saturation")
    _, span, rate = min(scores)
    return {"scope": "sm100_tile_service", "mask_span_k": span, "mask_us": rate}
