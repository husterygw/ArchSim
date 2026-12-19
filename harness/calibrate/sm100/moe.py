"""Build SM100 service profiles independently of software dispatch."""

from pathlib import Path

from arch_sim.core.codec import digest, load

from . import auxiliary, expert_tensor
from . import flow as projection_flow

SOURCE = Path("data/sources/moe")
MX = "mxfp4_mxfp8"


def build():
    flow, tiles = projection_flow.calibrate()
    calibrated = {"flow": flow, "tiles": tiles, "signatures": load(SOURCE / "signatures.json")}
    calibrated["auxiliary"] = auxiliary.calibrate()
    calibrated["resource_bf16"] = load(SOURCE.parent / "production/resource_bf16.json")
    memory = calibrated["resource_bf16"]["memory"]
    mx = load("data/sources/moe/low_precision.json")
    rates = load("configs/recipes/rates.json")
    aux = calibrated["auxiliary"]
    for dt in calibrated["signatures"]:
        service = flow["rates"][dt]
        # The pressure curve is shared. No kernel trace is a hardware rate.
        bw = {k: memory["bandwidth"][k]["bytes_per_us"][-2:] for k in ("hbm", "l2")}
        ready = [memory["tma_ready_us"][k] for k in ("l2", "hbm")]
        mma, evidence = expert_tensor.measure()
        p = {
            "schema": "b200.moe.low.1",
            "precision": dt,
            "protocol": "cuda_graph",
            "catalog": calibrated["signatures"][dt],
            "startup": service["startup_us"],
            "drain": flow["drain_us_per_byte"],
            "bandwidth": bw,
            "ready": ready,
            "mma_ns": mma,
            "aux": aux if dt != MX else aux | {"overlap": mx["mx_overlap"]},
            "peak": {
                k: r["fp4" if dt == "nvfp4" else "fp8"]
                for k, r in rates.items()
                if dt != MX or k in ("b200", "b300")
            },
            "sources": {k: digest(v) for k, v in calibrated.items()}
            | {
                "mx": digest(mx),
                "mma": evidence,
                "peaks": digest(rates),
                "moe": "ff0792b766dd6f149b13488c6ecf032db140646b",
            },
        }
        if dt in ("fp8", "nvfp4"):
            # Frozen projection exposure, separate from the physical L2 curve.
            p["l2_exposure"] = service["l2"]
        if dt == "nvfp4":
            p.update({k: v for k, v in calibrated["tiles"].items() if k.startswith("mask")})
        if dt == MX:
            p.update(mask_us=service["mask_us"])
        yield dt, p
