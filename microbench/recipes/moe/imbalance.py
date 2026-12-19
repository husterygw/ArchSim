"""Matched tile interventions and independent low precision holdouts on B200."""

import json
import sys
import time
from itertools import groupby
from pathlib import Path

from .cases import MX, case
from .collect import DTYPES, ROOT

OUT = ROOT / "skew"
SMALL = (39, 82, 159, 212, 305, 418, 581, 750, 893, 1220)
LARGE = (96, 384, 1024, 2048, 3072, 4096, 4608, 5632, 6144, 8192)


def holdout(dt, phase="holdout"):
    final = phase == "confirm"
    small = (43, 99, 147, 221, 291, 437, 552, 761, 927, 1177) if final else SMALL
    large = (103, 403, 1009, 1984, 3008, 4001, 4491, 5451, 6016, 7808) if final else LARGE
    shapes = ((5632, 2560), (6912, 2176)) if final else ((5888, 2304), (6400, 2816))
    for shape in shapes:
        for e in (4, 6, 32):
            for j, t in enumerate(small):
                for mode in ("balanced", "power" if j % 2 else "skewed"):
                    yield case(dt, shape, e, t, mode, phase)
    if dt != MX:
        for e in (128, 160):
            for t in large:
                for mode in ("balanced", "power"):
                    yield case(dt, (4608, 2048) if final else (4096, 1792), e, t, mode, phase)


def controls(dt):
    # 4 experts, 6 tile heights of useful rows, 8 allocated M tiles.
    # Vary tail occupancy while keeping the number of full blocks, then
    # redistribute full blocks while retaining each tail's valid extent.
    for e in (4, 32) if dt == MX else (128,):
        local = 2 if dt == MX else 8
        for h in (3072, 4096):
            for m in (64, 192) if dt == "nvfp4" or dt == MX else (64,):
                for label, hist in [
                    ("uniform", [m + m // 2] * 4),
                    ("tails", [m + 1, m + 1, 2 * m - 1, 2 * m - 1]),
                    ("lengths", [m // 2, m + m // 2, m + m // 2, 2 * m + m // 2]),
                    ("mixed", [1, m + 1, 2 * m - 1, 3 * m - 1]),
                ]:
                    t = sum(hist) * e // 4 // local
                    if max(hist) > t:
                        continue
                    for order in ("linear", "random"):
                        c = case(dt, (h, 1536), e, t, label + "_" + order, "probe")
                        yield c | {"counts": hist * (e // 4), "tile_probe": m}


def indices(c, device):
    import torch

    dt, t, e, k, total = (
        c[key] for key in ("precision", "num_tokens", "num_experts", "topk", "global_num_experts")
    )
    mode = c["distribution"]
    local = 2 if dt == MX else k if total == e else 1
    gen = torch.Generator().manual_seed(1009 + t)
    if c["split"] in ("general", "fresh"):
        if mode == "balanced":
            return (torch.arange(t * k, device=device, dtype=torch.int32) % total).reshape(t, k)
        # A global hot expert and a long tail. The hot expert belongs to rank 0.
        scores = torch.rand((t, total), generator=gen).clamp_min(1e-8)
        return (-scores.log() * torch.arange(1, total + 1)).topk(k, largest=False).indices.int().to(device)
    if c["split"] in ("epdev", "epcheck") and mode == "balanced":
        return (torch.arange(t * k, device=device, dtype=torch.int32) % total).reshape(t, k)
    if "counts" in c:
        # No expert occupies more than t consecutive positions.
        ids = torch.arange(e).repeat_interleave(torch.tensor(c["counts"])).view(local, t).T
        if mode.endswith("_random"):
            ids = ids[torch.randperm(t, generator=gen)]
    elif mode == "power":
        scores = torch.rand((t, e), generator=gen).clamp_min(1e-8)
        ids = (-scores.log() * torch.arange(1, e + 1)).topk(local, largest=False).indices
    else:
        return None
    if local < k:
        remote = e + (torch.arange(t)[:, None] * k + torch.arange(k - local)) % (total - e)
        ids = torch.cat((ids, remote), dim=1)
    ordered = ids.sort(dim=1).values
    if (
        ids.shape != (t, k)
        or (ordered[:, 1:] == ordered[:, :-1]).any()
        or ids.min() < 0
        or ids.max() >= total
    ):
        raise ValueError("illegal expert IDs")
    return ids.contiguous().to(device=device, dtype=torch.int32)


def run(dt, phase, stem, *, rows=None):
    import flashinfer
    import torch
    import vllm
    from vllm.v1.worker.workspace import init_workspace_manager

    from .precision import bind_group, v4

    if torch.cuda.get_device_name(0) != "NVIDIA B200" or (vllm.__version__, flashinfer.__version__) != (
        "0.32.0",
        "0.7.0.post1",
    ):
        raise RuntimeError("unexpected B200 stack")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(0)
    init_workspace_manager(device)
    info = {
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "vllm": vllm.__version__,
        "flashinfer": flashinfer.__version__,
        "torch": torch.__version__,
    }
    if rows is None:
        if phase not in ("probe", "holdout", "confirm"):
            raise ValueError("unknown panel")
        rows = list(controls(dt) if phase == "probe" else holdout(dt, phase))
    if stem.endswith("-retry"):
        from microbench.common.clocks import histogram, trace

        src = stem.removesuffix("-retry")
        d = trace(src + ".clock")
        retry = {
            r["case"]["id"]
            for r in map(json.loads, Path(src + ".jsonl").read_text().splitlines())
            if set(histogram(d, start=r["start_s"], end=r["end_s"])) != {"1965"}
        }
        rows = [c for c in rows if c["id"] in retry]
    if dt not in (*DTYPES, "bf16") or len({c["id"] for c in rows}) != len(rows):
        raise ValueError("invalid cases")
    with torch.inference_mode(), Path(stem + ".jsonl").open("x") as out:
        for dims, batch in groupby(rows, lambda c: (c["hidden_size"], c["inter_size"], c["num_experts"])):
            print(dt, dims, flush=True)
            batch = list(batch)
            torch.cuda.empty_cache()
            route, _, bind = bind_group(batch[0], device)
            for c in batch:
                gen = torch.Generator(device=device).manual_seed(c["num_tokens"] + 4863)
                x = (
                    torch.randn(
                        (c["num_tokens"], c["hidden_size"]),
                        device=device,
                        dtype=torch.bfloat16,
                        generator=gen,
                    )
                    * 0.25
                )
                hist, call = bind(x, c["distribution"] == "skewed", indices=indices(c, device))
                if "counts" in c and hist != c["counts"]:
                    raise ValueError("lost routing histogram")
                if stem.endswith("-retry") or (phase in ("confirm", "auto") and c["num_tokens"] >= 3000):
                    time.sleep(0.75)
                for _ in range(4):
                    call()
                torch.cuda.synchronize()
                torch.cuda._sleep(160_000_000)
                torch.cuda.synchronize()
                start = time.time()
                y = v4.time_call(call, 18, x.shape)
                stop = time.time()
                if y["protocol"] != "cuda_graph":
                    raise RuntimeError("graph required")
                row = (
                    info
                    | {"case": c, "route": route, "histogram": hist, "start_s": start, "end_s": stop}
                    | y
                )
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                del call
            del bind


if __name__ == "__main__":
    run(*sys.argv[1:])
