"""Offline SM100 oracle. Only software choices are exported, never execution times."""

import gzip
import re
import sys
from pathlib import Path

from arch_sim.core.codec import encode
from arch_sim.core.errors import MissingEvidence

from .cases import MX
from .shape_inventory import DEST

# Activation, weights, quantization mode and weight layout in the SM100 launcher ABI.
ABI = {
    "bf16": (1052672, 1052672, 0, 2),
    "fp8": (1050629, 1050629, 0, 0),
    "fp8_block": (1050629, 1050629, 1, 2),
    "nvfp4": (17826818, 17826818, 0, 0),
    MX: (17827853, 17826828, 0, 0),
}


def factors(op, dt, h, i, e, k, t):
    a, b, q, layout = ABI[dt]
    return [
        list(r)
        for r in op.trtllm_get_valid_moe_factorizations(
            a, b, q, k, h, h, i, e, 3, True, layout, False, t, False
        )
    ]


def module():
    import flashinfer
    import torch
    from flashinfer.fused_moe.core import gen_trtllm_gen_fused_moe_sm100_module

    if flashinfer.__version__ != "0.7.0.post1" or torch.cuda.get_device_name() != "NVIDIA B200":
        raise ValueError("expected pinned FlashInfer on B200")
    return gen_trtllm_gen_fused_moe_sm100_module(enable_rubin=False).build_and_load()


def shapes():
    import json

    return json.loads(gzip.decompress(DEST.read_bytes()))


def backend(out):
    from .experts import audit
    from .production import select

    rows = []
    for dt, h, i, e, k, tp, ep in sorted({tuple(s[:-1]) for s in shapes()}):
        try:
            if dt == MX:
                *_, route = audit("Pro" if e == 384 else "Flash", ep, geometry=(h, i // tp), tp=tp)
                impl = "modular"
                name = route["moe_backend"]
            else:
                *_, route = select(dt, h, i, e, k, tp=tp, ep=ep, dp=ep)
                impl = route["implementation"]
                name = route["selected_backend"]
            value = [name, impl, route["expert_class"]]
        except (ValueError, NotImplementedError, RuntimeError, AssertionError) as exc:
            value = ["error", type(exc).__name__, str(exc)[:120]]
        rows.append([dt, h, i, e, k, tp, ep, *value])
    Path(out).write_bytes(gzip.compress(encode(rows), mtime=0))


def export(header, out):
    op = module()
    names = re.findall(r'^\{nullptr, [^"]+"([^"]+)"', Path(header).read_text(), re.MULTILINE)
    if len(names) != 6846:
        raise ValueError("unexpected BMM package")
    configs = {}
    rows = []
    for dt in ABI:
        for h, i in [
            (4096, x)
            for x in (
                128,
                192,
                256,
                320,
                384,
                448,
                512,
                640,
                768,
                896,
                1024,
                1152,
                1280,
                1536,
                1792,
                2048,
                2304,
                2560,
                4096,
            )
        ] + [
            (x, 2048)
            for x in (2048, 2176, 2304, 2432, 2560, 2816, 3072, 3328, 3584, 4608, 5120, 6144, 7168)
        ]:
            if i % 128 and dt not in ("fp8", "nvfp4"):
                continue
            for t in (1, 17, 33, 65, 129, 257, 513, 1025):
                try:
                    choices = factors(op, dt, h, i, 8, 8, t)
                except RuntimeError as exc:
                    print(dt, h, i, t, str(exc)[:120], flush=True)
                    continue
                for tile, idx, g, d, anchor in choices:
                    configs[g] = names[g]
                    configs[d] = names[d]
                rows.append([dt, h, i, t, choices])
        print(dt, len(configs), len(rows), flush=True)
    Path(out).write_bytes(gzip.compress(encode([configs, rows]), mtime=0))


def publish(source):
    import json
    from collections import defaultdict
    from graphlib import TopologicalSorter

    from arch_sim.core.codec import digest
    from arch_sim.operators.moe.recipes.sm100.templates import Kernel, priority

    names, rows = json.loads(gzip.decompress(Path(source).read_bytes()))
    kernels = {int(idx): Kernel.decode(int(idx), name) for idx, name in names.items()}
    groups = {dt: {} for dt in ABI}
    for dt in ABI:
        for tile in sorted({r[0] for d, _, _, _, rs in rows if d == dt for r in rs}):
            graph = [defaultdict(set), defaultdict(set)]
            pairs = {}
            for d, h, i, t, rs in rows:
                if d != dt:
                    continue
                choices = [r for r in rs if r[0] == tile]
                if not choices:
                    continue
                for _, idx, a, b, _ in choices:
                    if pairs.setdefault((a, b), idx) != idx:
                        raise ValueError("inconsistent pair")
                anchor = next(r for r in choices if r[-1])
                blocks = 8 + (t * 8 - 8) // tile
                for n, inner, width in [(0, h, 2 * i), (1, i, h)]:
                    j = anchor[2 + n]

                    # Infer the tie order only among equally ranked legal
                    # templates. No shape-indexed lookup is published.
                    def key(x, inner=inner, width=width, blocks=blocks):
                        return priority(kernels[x], inner, width, blocks, 148)

                    for x in sorted({r[2 + n] for r in choices}):
                        before = graph[n][x]
                        if x != j and key(x) == key(j):
                            before.add(j)
            if len(pairs) != len(graph[0]) * len(graph[1]):
                raise ValueError("incomplete factorization")
            a, b = [list(TopologicalSorter(g).static_order()) for g in graph]
            groups[dt][str(tile)] = {
                "w13": a,
                "w2": b,
                "pairs": [[*ab, j] for ab, j in sorted(pairs.items())],
            }
    data = {"stack": "FlashInfer 0.7.0.post1 SM100", "groups": groups, "names": names}
    data["digest"] = digest(data)
    Path("configs/recipes/moe_sm100.json").write_bytes(encode(data) + b"\n")


def sweep(dest):
    from arch_sim.operators.moe.partition import LocalMoEWorkload
    from arch_sim.operators.moe.recipes.sm100.templates import choose, group, legal, tiles

    op = module()
    results = []
    for dt, h, i, total, k, tp, ep, t in shapes():
        local = LocalMoEWorkload.shard(total, h, i, dt, tp, ep, 0)
        h, i = local.physical()
        e = local.local_experts
        if h % 128 or i % 64 or dt == "fp8_block" and i % 128:
            results.append(["alignment"])
            continue
        try:
            rows = factors(op, dt, h, i, e, k, t)
        except RuntimeError:
            results.append(["query_error"])
            continue
        by_tile = tiles(t, k, e, dt)
        legal_ids = set()
        for tile in by_tile:
            ids = group(dt, tile)[2]
            gs = legal(dt, tile, 0, h)
            ds = legal(dt, tile, 1, i)
            legal_ids.update((tile, ids[a.index, b.index], a.index, b.index) for a in gs for b in ds)
        actual = {tuple(x[:4]) for x in rows}
        default = next((x[2:4] for x in rows if x[-1] and x[0] == by_tile[0]), [])
        try:
            inferred = [x.index for x in choose(dt, h, i, e, k, t, 148)]
        except MissingEvidence:
            inferred = []
        results.append(
            [
                "ok" if default else "no_default",
                len(actual),
                len(legal_ids - actual),
                len(actual - legal_ids),
                default,
                inferred,
            ]
        )
    Path(dest).write_bytes(gzip.compress(encode(results), mtime=0))


if __name__ == "__main__":
    {"backend": backend, "export": export, "publish": publish, "sweep": sweep}[sys.argv[1]](*sys.argv[2:])
