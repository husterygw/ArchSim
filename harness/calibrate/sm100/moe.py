"""Build a compact SM100 service profile and a separate timing-free dispatch catalogue."""

from pathlib import Path

from arch_sim.core.codec import digest, load

from . import auxiliary
from . import flow as projection_flow

SOURCE = Path("data/sources/moe")
MX = "mxfp4_mxfp8"


def build(routes):
    flow, tiles = projection_flow.calibrate()
    calibrated = {"flow": flow, "tiles": tiles, "signatures": load(SOURCE / "signatures.json")}
    calibrated["auxiliary"] = auxiliary.calibrate()
    calibrated["resource_bf16"] = load(SOURCE.parent / "production/resource_bf16.json")
    memory = calibrated["resource_bf16"]["memory"]
    mx = load("data/sources/moe/low_precision.json")
    rates = load("configs/recipes/rates.json")
    aux = calibrated["auxiliary"]
    for dt, dispatch in routes.items():
        service = flow["rates"][dt]
        # Fold each measured exposure into its service once. Interpolate from
        # the 1x and 3x SM pressure points; the origin is zero throughput.
        bw = {
            k: [x / service[k] for x in memory["bandwidth"][k]["bytes_per_us"][-2:]] for k in ("hbm", "l2")
        }
        ready = {
            label: [memory["tma_ready_us"][k] * service[label] for k in ("l2", "hbm")]
            for label in ("ready", "static_ready")
            if label in service
        }
        p = {
            "schema": "b200.moe.low.1",
            "precision": dt,
            "protocol": "cuda_graph",
            "catalog": calibrated["signatures"][dt],
            "dispatch_hash": digest(dispatch),
            "startup": service["startup_us"],
            "drain": flow["drain_us_per_byte"],
            "bandwidth": bw,
            "ready": ready,
            "aux": aux if dt != MX else aux | {"overlap": mx["mx_overlap"]},
            "peak": {
                k: r["fp4" if dt == "nvfp4" else "fp8"]
                for k, r in rates.items()
                if dt != MX or k in ("b200", "b300")
            },
            "sources": {k: digest(v) for k, v in calibrated.items()}
            | {
                "mx": digest(mx),
                "peaks": digest(rates),
                "moe": "ff0792b766dd6f149b13488c6ecf032db140646b",
            },
        }
        if dt == "nvfp4":
            p.update({k: v for k, v in calibrated["tiles"].items() if k.startswith("mask")})
        if dt == MX:
            p.update(mask_us=service["mask_us"])
        yield dt, p
