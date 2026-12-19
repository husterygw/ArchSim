import torch

from . import experts as v4
from .cases import MX
from .production import prepare

LOCAL_EXPERT_BOUNDARY = "prepared_mxfp8_to_local_combined_tokens"


def bind_group(c, device):
    h, i, e, p = c["hidden_size"], c["inter_size"], c["num_experts"], c["precision"]
    storage = {}
    rng = torch.Generator(device=device).manual_seed(4863)
    if p == MX:
        config, moe, method, route = v4.audit(
            "Pro" if e == 6 else "Flash", c["ep"], geometry=(h, i), tp=c.get("tp", 1)
        )
        w13, w2, quant = v4.setup_experts(config, moe, method, device)
        experts = method.experts_cls(moe, quant)
        route["boundary"] = LOCAL_EXPERT_BOUNDARY
        for name, x in (("w13", w13), ("w2", w2), ("scale13", quant.w1_scale), ("scale2", quant.w2_scale)):
            storage[name] = {"shape": list(x.shape), "bytes": x.nbytes, "dtype": str(x.dtype)}

        def bind(x, skew, *, indices=None):
            if indices is None:
                ids, weights = v4.routing_inputs(len(x), moe, device, skew)
            else:
                ids = indices
                weights = torch.full_like(ids, 1 / moe.experts_per_token, dtype=torch.float32)
            hist, _ = v4.histogram(ids, moe)
            from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
                _quantize_and_setup_dispatch,
            )

            a, _, scale = _quantize_and_setup_dispatch(x, quant)
            return hist, lambda: v4.local_compute(experts, a, scale, w13, w2, ids, weights)
    else:

        def weight(n, k):
            return torch.empty((e, n, k), device=device, dtype=torch.bfloat16).normal_(
                std=k**-0.5, generator=rng
            )

        fn, route = prepare(
            p,
            weight(2 * i, h),
            weight(h, i),
            c["topk"],
            ep=c["ep"],
            tp=c.get("tp", 1),
            dp=c.get("dp", 1),
            disposable=True,
            storage=storage,
        )
        if route["implementation"] != "monolithic" and p != "nvfp4":
            raise ValueError("unverified execution boundary")

        def bind(x, skew, *, indices=None):
            if indices is not None:
                hist = torch.bincount(indices[indices < e].long(), minlength=e).tolist()
                if route["implementation"] == "modular":
                    return hist, fn(
                        x, indices, torch.full_like(indices, 1 / c["topk"], dtype=torch.float32)
                    )
                return hist, fn(x, indices)
            k = c["topk"]
            row = torch.arange(len(x), device=device, dtype=torch.int32)[:, None]
            col = torch.arange(k, device=device, dtype=torch.int32)[None, :]
            # In an EP group, select one local and one remote expert per token.
            local = k if c["ep"] == 1 else 1
            ids = (row * local + col) % e
            if skew:
                ids = torch.where(col == 0, 0, 1 + (row * max(1, local - 1) + col - 1) % (e - 1))
                if local == 1:
                    ids[:, 0] = torch.where(row[:, 0] % 3 == 0, row[:, 0] % e, 0)
            if local < k:
                ids[:, local:] = e + (row + col[:, local:]) % (c["global_num_experts"] - e)
            hist = torch.bincount(ids[ids < e].long(), minlength=e).tolist()
            return hist, fn(x, ids)

    return route, storage, bind
