"""Version transitions for compressed caches, recurrent states and independent draft slots."""

from dataclasses import replace
from math import ceil

from ...core.plan import TensorDesc, TensorRef
from .layouts import LINEAR, MX, ROUTES, STATE_ROW_BYTES, STATE_ROWS, WEIGHTS


def weights(w):
    family = w["family"]
    if family == "deepseek_v4":
        for name, (fmt, n, k) in LINEAR.items():
            if w["variant"] == "csa" or name in ("input_qkv", "query_projection", "output_projection"):
                yield name, fmt, n, k, 1
        yield "grouped_projection", "fp8_block", 1024, 4096, 8
    elif family == "deepseek_v41":
        m = w.get("mode", "swa")
        for name, (k, n, g, _) in MX.items():
            if name != "index_q" or m in ("full", "reindex"):
                yield name, "mxfp8", n, k, g
        if m in ("full", "reindex"):
            yield "input_index_weight", "bf16", 32, 5120, 1
        if m == "full":
            yield "compressor_projection", "bf16", 1024 * w["compress_ratio"], 5120, 1
            yield "wk", "bf16", 128, 512, 1
    else:
        for name, (n, k) in WEIGHTS[family].items():
            yield name, "bf16", n, k, 1


def bind(w, b, result, raw, *, compact=False):
    storage = 0
    nodes = []
    operations = {}
    tensors = []
    initial = []
    epochs = {}
    requests = w["requests"]
    family = w["family"]
    delta = family in WEIGHTS
    v41 = family == "deepseek_v41"
    speculative = w.get("phase") == "speculative"
    ratio = w.get("compress_ratio", {"csa": 4, "hca": 128}.get(w.get("variant"), 0))
    mode = w.get("mode", "full" if ratio else "swa")

    def tensor(key, size, fmt="uint8", version=0, shape=None, scales=(), *, weight=False):
        nonlocal storage
        storage += size
        if compact:
            return None if weight else TensorRef(key, key, version=version)
        ref = TensorRef(key, key, version=version)
        shape = shape or (size,)
        tensors.append(TensorDesc(ref, shape, shape, size, fmt, scale_refs=scales))
        return ref

    if b == "module":
        for key, fmt, n, k, g in weights(w):
            refs = ()
            if fmt != "bf16":
                size = g * n * k // 32 if fmt == "mxfp8" else g * ceil(n / 128) * ceil(k / 128)
                refs = (tensor(key + ".scale", size, "ue8m0", weight=True),)
            tensor(
                key + ".weight",
                g * n * k * (2 if fmt == "bf16" else 1),
                "bf16" if fmt == "bf16" else "e4m3",
                shape=(g, n, k),
                scales=refs,
                weight=True,
            )

    def action(what, ref, deps):
        if compact:
            # The transition takes zero time. Keep its validation and forward
            # all predecessors, including the barriers between chunk steps.
            operations[len(operations)] = (what, ref)
            return deps
        key = f"state.{len(operations)}.{ref.tensor_id}.{what}"
        operations[key] = (what, ref)
        nodes.append((key, 0.0, deps))
        return (len(nodes) - 1,)

    def write(ref, ver, deps, decision="commit"):
        updated = TensorRef(ref.tensor_id, ref.allocation_id, ref.generation, ver)
        return action(decision, updated, action("publish", updated, deps))

    def join(name, parents):
        if not parents:
            return ()
        if compact:
            return tuple(dict.fromkeys(parents))
        nodes.append((name, 0.0, tuple(dict.fromkeys(parents))))
        return (len(nodes) - 1,)

    before = []
    writes = {}
    reads = {}
    steps = result.get("steps", []) if delta and not speculative else []
    split = len(steps) > 1
    for i, r in enumerate(requests):
        rid = r["id"]
        p = r.get("past_tokens", 0)
        q = r.get("query_tokens", result.get("query_tokens", 1))
        if not compact:
            epochs[rid] = {}

        def state(
            key,
            amount,
            ver,
            after=None,
            stage="finish",
            fmt="uint8",
            shape=None,
            read_after=False,
            i=i,
            rid=rid,
        ):
            ref = tensor(f"r{i}.{key}", amount, fmt, ver, shape)
            initial.append(ref)
            before.extend(action("read", ref, ()))
            if not compact:
                epochs[rid][key] = ver if after is None else after
            if after is not None and after > ver:
                writes.setdefault(stage, []).append((ref, after, read_after))
            return ref

        if delta:
            h = w.get("heads", 96 if family == "kda" else 32)
            size = h * 65536
            take = r.get("accepted_tokens") if speculative else q
            end = p + take if take else None
            shape = (h, 128, 128)
            state("recurrent", size, p, end, fmt="fp32", shape=shape)
            if b == "module" or family == "kda" and w.get("phase", "decode") == "decode":
                state("conv", (h * 3 if family == "kda" else 64) * 128 * 3 * 2, p, end)
            if split:
                offset = 0
                for step_idx, step in enumerate(steps[:-1]):
                    offset += step["tokens"] if "tokens" in step else step["lengths"][i]
                    for ref, _, _ in writes["finish"]:
                        if ref.tensor_id.startswith(f"r{i}."):
                            writes.setdefault(f"advance{step_idx}", []).append((ref, p + offset, True))
            if speculative:
                for j in range(q):
                    slot = tensor(f"r{i}.draft{j}", size, "fp32", shape=shape)
                    reads[slot] = (p + j + 1, j, take)
            continue
        if b == "swa_replay":
            spans = result["cache_delta"][rid]
            for key, width in (("c1_append", 420), ("c2_append", 420), ("swa_rebuild", 528)):
                lo, hi = spans[key]
                state(key, max(1, hi if key != "swa_rebuild" else 128) * width, lo, hi)
            continue
        if b in ("core", "module"):
            state(
                "swa",
                128 * (528 if v41 else 584),
                p if b == "module" else p + 1,
                p + 1,
                "swa" if v41 else "window_update",
                read_after=True,
            )
        if not ratio:
            continue
        full = b == "compressor" or b == "module" and mode == "full"
        total = (p + 1) // ratio
        previous = p // ratio if full else total
        if v41 and full and ratio == 2:
            state("ring", STATE_ROWS * STATE_ROW_BYTES, p, p + 1, "save")
        if b == "core" and ratio != 128:
            state("topk", 2048, p + 1)
        for key in ("main", "index"):
            if b == "compressor" and not v41 and w.get("cache_kind", "main") != key:
                continue
            if key == "index" and (b == "core" or ratio == 128):
                continue
            if key == "main" and b == "indexer":
                continue
            if full and not v41:
                route = ROUTES[f"{w['variant']}_{key}"]
                # C4 pools the current and previous window, C128 only the current window.
                rows = 2 * ratio if ratio == 4 else ratio
                state(
                    key + "_ring",
                    rows * route.state_row_bytes,
                    p,
                    p + 1,
                    key + "_compressor" if b == "module" else "state_update",
                )
            width = 132 if key == "index" else 288 if v41 else 584
            stage = (key + "_store" if v41 else key + "_compressor") if b == "module" else "finish"
            state(
                key,
                max(1, total) * width,
                previous,
                total if full else None,
                stage,
                read_after=b == "module",
            )
        if b in ("indexer", "module") and ratio != 128:
            update = mode in ("full", "reindex")
            stage = "indexer" if b == "module" else "finish"
            state(
                "topk",
                2048,
                p if update else p + 1,
                p + 1 if update else None,
                stage,
                read_after=b == "module",
            )
            if ratio == 1:
                state(
                    "candidates",
                    8192,
                    p if mode == "full" else p + 1,
                    p + 1 if mode == "full" else None,
                    stage,
                )

    def publish(key, deps):
        tails = []
        for ref, ver, consume in writes.pop(key, []):
            edge = write(ref, ver, deps)
            tails.extend(action("read", replace(ref, version=ver), edge) if consume else edge)
        return join(key + ".visible", tails) if tails else deps

    start = join("inputs", before)
    remap = {}
    leaves = set(range(len(raw)))
    step = 0
    barrier = ()
    for i, (key, ns, parents) in enumerate(raw):
        if compact and not split:
            # With no inter-step barrier there is no change to the raw DAG.
            nodes.append((key, round(ns * 2**24) / 2**24, parents))
            if key in writes:
                publish(key, ())
            continue
        leaves.difference_update(parents)
        deps = tuple(j for p in parents for j in remap[p]) if parents else start
        if split:
            current = int(key.split(".", 1)[0])
            if current != step:
                # Wait for every terminal lane before advancing recurrent and conv state.
                terminal = [j for k in range(i) if k in leaves or k in parents for j in remap[k]]
                barrier = publish(f"advance{step}", join(f"step{step}.done", terminal))
                step = current
            deps = tuple(dict.fromkeys(deps + barrier))
        nodes.append((key, round(ns * 2**24) / 2**24, deps))
        remap[i] = publish(key, (len(nodes) - 1,))
    tail = () if compact else join("completed", [j for i in sorted(leaves) for j in remap[i]])
    if reads:
        slots = []
        for ref, (ver, j, take) in reads.items():
            # Pending checkpoints remain private until the caller supplies an acceptance decision.
            slots.extend(write(ref, ver, tail, "rollback" if take and j >= take else "commit"))
        tail = join("checkpoints", slots)
    publish("finish", tail)
    if writes:
        raise ValueError("unbound state publication " + str(list(writes)))
    return tuple(tensors), tuple(initial), nodes, operations, epochs, storage
