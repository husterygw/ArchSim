"""Isolated BF16 CUDA Graph validation. Input shapes are frozen before timing."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from arch_sim.core.codec import load, save

ROWS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 37, 513)
OPS = (
    "rmsnorm",
    "add_rmsnorm",
    "gemma_rmsnorm",
    "gemma_add_rmsnorm",
    "qk_norm_rope",
    "rope",
    "silu_mul",
    "silu_mul_clamp",
    "swiglu_oai",
    "situ_mul",
    "sigmoid_mul",
    "sigmoid_broadcast_mul",
    "add",
    "embedding",
)


def shapes(root):
    if root is None:
        with gzip.open("data/raw/b200/vector/validation.json.gz") as f:
            return json.load(f)["meta"]["models"]
    shapes = {}
    for path in sorted(root.glob("*.json")):
        doc = load(path)
        c = doc.get("text_config", doc)
        h = c["hidden_size"]
        shapes[path.stem] = {
            k: c.get(k)
            for k in (
                "hidden_size",
                "intermediate_size",
                "moe_intermediate_size",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "vocab_size",
            )
        }
        if not h:
            raise ValueError(path)
    return shapes


INDUCTOR = ("silu_mul", "silu_mul_clamp", "situ_mul", "swiglu_oai", "rope")
BLIND_ROWS = (7, 19, 43, 91, 211, 451, 937, 1871, 3721, 7411)
CHECK_ROWS = (3, 11, 23, 77, 192, 768, 1500, 3072, 6144)


PANELS = {
    "main": ROWS,
    "holdout": CHECK_ROWS,
    "blind": BLIND_ROWS,
    "audit": (5, 13, 27, 57, 113, 221, 443, 887, 1753, 3499, 6997),
}


def cases(op, models, rows=ROWS):
    if op == "embedding":
        for c in models.values():
            for n in rows:
                yield {"rows": n, "width": c["hidden_size"], "vocab_size": c["vocab_size"]}
        if rows == ROWS:
            yield {"rows": 8192, "width": 4096, "vocab_size": 248320, "unique_tokens": 64}
    elif op in ("rope", "qk_norm_rope"):
        for model in ("qwen3_32b", "hy3") if op == "rope" else ("qwen35", "qwen36_27b", "minimax_m3"):
            c = models[model]
            d = c["head_dim"]
            for tp in (1, 2, 4, 8):
                for n in rows:
                    yield {
                        "rows": n,
                        "q_heads": c["num_attention_heads"] // tp,
                        "kv_heads": max(1, c["num_key_value_heads"] // tp),
                        "head_dim": d,
                        "rope_dim": d if d == 128 else 64,
                        "copy_gate": d == 256,
                    }
    else:
        widths = {c["hidden_size"] for c in models.values()}
        if "norm" in op:
            widths = {4096, 5120} if "gemma" in op else widths | {128, 256}
        elif op in ("silu_mul", "situ_mul", "swiglu_oai", "silu_mul_clamp"):
            names = {
                "silu_mul": ("qwen3_32b", "dsv3", "hy3", "qwen36_27b"),
                "situ_mul": ("kimi_k3",),
                "swiglu_oai": ("minimax_m3",),
                "silu_mul_clamp": ("dsv4", "dsv4_flash"),
            }[op]
            widths = {
                w // tp
                for m in names
                for w in [models[m]["intermediate_size"], models[m]["moe_intermediate_size"]]
                if w
                for tp in (1, 2, 4, 8)
                if w % tp == 0
            }
        elif op == "sigmoid_mul":
            widths = {
                models[m]["num_attention_heads"] * 256 // tp
                for m in ("qwen35", "qwen36_27b")
                for tp in (1, 2, 4, 8)
            }
        for w in sorted(widths):
            yield from ({"rows": n, "width": w} for n in rows)
        if rows == ROWS and op in ("add", "silu_mul", "rmsnorm"):
            for n in (37, 513):
                yield {"rows": n, "width": 4102}


def compiled(op, inductor=False):
    import torch
    from vllm import ir

    if inductor:
        from types import SimpleNamespace

        from vllm.model_executor.layers import activation
        from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

        obj = SimpleNamespace(
            alpha=1.702 if op == "swiglu_oai" else 1.0,
            limit=7.0,
            swiglu_limit=7.0,
            beta=4.0 if op == "situ_mul" else 0.0,
            linear_beta=25.0,
        )
        target = {
            "silu_mul": activation.SiluAndMul.forward_native,
            "silu_mul_clamp": activation.SiluAndMulWithClamp.forward_native,
            "situ_mul": activation.SituAndMul.forward_native,
            "swiglu_oai": activation.SwigluOAIAndMul.forward_native,
            "rope": RotaryEmbedding.forward_static,
        }[op]
        if op not in ("silu_mul", "rope"):
            target = target.__get__(obj)
        return torch.compile(target, fullgraph=True, dynamic=None if op == "rope" else True)
    if "norm" in op and op != "qk_norm_rope":
        residual = "add" in op
        impl = ir.ops.fused_add_rms_norm if residual else ir.ops.rms_norm
        fn = impl.impls["native"].impl_fn

        def norm(x, w, r):
            weight = w.float() + 1.0 if "gemma" in op else w
            return fn(x, r, weight, 1e-6) if residual else fn(x, weight, 1e-6)

        return torch.compile(norm, fullgraph=True, dynamic=True)
    if op.startswith("sigmoid"):
        return torch.compile(lambda x, y: x * torch.sigmoid(y), fullgraph=True, dynamic=True)


def make(op, w, fn):
    import torch
    from vllm import _custom_ops as ops

    def buf(*size):
        return torch.randn(*size, device="cuda", dtype=torch.bfloat16)

    n = w["rows"]
    if op in ("rope", "qk_norm_rope"):
        h, k, d, r = [w[key] for key in ("q_heads", "kv_heads", "head_dim", "rope_dim")]
        gate = w["copy_gate"]
        pos = torch.arange(n, device="cuda")
        cache = buf(n, r)
        a, b = buf(d), buf(d)
        x = buf(n, (h * (1 + gate) + 2 * k) * d)
        q, key, _ = x.split((h * (1 + gate) * d, k * d, k * d), dim=-1)
        if gate:
            from vllm.model_executor.layers.fused_qk_norm_rope import fused_qk_rmsnorm_rope_gate

            return lambda: fused_qk_rmsnorm_rope_gate(
                q, key, a, b, cache, pos, 1e-6, h, k, d, r, norm_beta=1.0
            )
        if op == "rope" and fn:
            for buf_ in (q, key, cache):
                if n > 1:
                    torch._dynamo.mark_dynamic(buf_, 0)
                torch._dynamo.mark_static(buf_, 1)
            if n > 1:
                torch._dynamo.mark_dynamic(pos, 0)
            return lambda: fn(pos, q, key, d, r, cache, True)
        if op == "rope":
            return lambda: ops.rotary_embedding(pos, q, key, d, cache, True)
        return lambda: ops.fused_qk_norm_rope(x, h, k, k, d, 1e-6, a, b, cache, True, pos)
    d = w["width"]
    if op == "embedding":
        weight = torch.empty((w["vocab_size"], d), device="cuda", dtype=torch.bfloat16)
        u = w.get("unique_tokens", n)
        ids = torch.randperm(w["vocab_size"], device="cuda")[:u][torch.arange(n, device="cuda") % u]
        weight.index_fill_(0, ids, 1.0)
        return lambda: torch.nn.functional.embedding(ids, weight)
    if fn and op in INDUCTOR:
        x = buf(n, 2 * d)
        torch._dynamo.mark_static(x, 1)
        return lambda: fn(x)
    if fn:
        x = buf(n, d)
        torch._dynamo.mark_static(x, 1)
        if "norm" in op:
            weight, res = buf(d), buf(n, d)
            torch._dynamo.mark_static(weight, 0)
            torch._dynamo.mark_static(res, 1)
            return lambda: fn(x, weight, res)
        y = buf(n, 1 if "broadcast" in op else d)
        return lambda: fn(x, y)
    if op == "add":
        x, y = buf(n, d), buf(n, d)
        return lambda: x + y
    x, y = buf(n, 2 * d), buf(n, d)
    func, params = {
        "silu_mul": ("silu_and_mul", ()),
        "silu_mul_clamp": ("silu_and_mul_with_clamp", (7.0, 1.0, 0.0)),
        "situ_mul": ("situ_and_mul", (4.0, 25.0)),
        "swiglu_oai": ("swigluoai_and_mul", (1.702, 7.0)),
    }[op]
    kernel = getattr(torch.ops._C, func)
    return lambda: kernel(y, x, *params)


def collect(args):
    import torch
    import vllm

    from microbench.common.timing import graph, timing

    torch.manual_seed(17)
    torch._dynamo.config.recompile_limit = 128
    if "B200" not in torch.cuda.get_device_name():
        raise RuntimeError("B200 capture required")
    models = shapes(args.models)
    if not models:
        raise ValueError("no model configs")
    args.out.mkdir(parents=True, exist_ok=True)
    save(
        args.out / "source.json",
        {
            "torch": torch.__version__,
            "vllm": vllm.__version__,
            "gpu": torch.cuda.get_device_name(),
            "models": models,
            "protocol": "warm_cuda_graph",
            "seed": 17,
            "inductor": args.inductor,
            "panel": args.panel,
        },
    )
    with torch.inference_mode():
        for op in args.ops or (INDUCTOR if args.inductor else OPS):
            fn = compiled(op, args.inductor)
            seen = set()
            with (args.out / (op + ".jsonl")).open("w") as f:
                for w in cases(op, models, PANELS[args.panel]):
                    if args.smoke and w["rows"] != 32 or tuple(w.items()) in seen:
                        continue
                    seen.add(tuple(w.items()))
                    call = make(op, w, fn)
                    call()
                    count = 16

                    def batch(call=call, count=count):
                        for _ in range(count):
                            call()

                    g = graph(batch)
                    samples = timing(g, count)
                    f.write(
                        json.dumps(
                            [w, round(median(samples), 6), [round(x, 6) for x in samples]],
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    del g, call, batch
            print(op, len(seen), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ops", nargs="+", choices=OPS)
    p.add_argument(
        "--models", type=Path, help="Override the frozen model shapes with llminfersim model JSON files"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--inductor", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    p.set_defaults(panel="main")
    for panel in sorted(PANELS.keys() - {"main"}):
        group.add_argument("--" + panel, action="store_const", const=panel, dest="panel")
    args = p.parse_args()
    if args.inductor and args.ops and set(args.ops) - set(INDUCTOR):
        p.error("only the alternate compiled routes accept --inductor")
    collect(args)
