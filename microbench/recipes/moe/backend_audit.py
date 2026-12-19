"""Query vLLM's installed MoE oracles without allocating checkpoint weights."""

import json
import sys
from pathlib import Path

import torch
from vllm.model_executor.layers.fused_moe.router.router_factory import create_fused_moe_router

from .experts import audit
from .production import __version__, select


def routes():
    # Each configuration describes one logical rank. No collective is executed.
    for ep in (1, 8, 64):
        transports = ["allgather_reducescatter"]
        if ep > 1:
            transports += ["deepep_v2", "flashinfer_nvlink_two_sided"]
        for transport in transports:
            for model, h, i, e, k in (
                ("Qwen3-Coder", 6144, 2560, 160, 8),
                ("DeepSeek-V3", 7168, 2048, 256, 8),
                ("softmax_control", 6144, 2560, 160, 8),
            ):
                if e % ep:
                    continue
                router = create_fused_moe_router(
                    top_k=k,
                    global_num_experts=e,
                    renormalize=model != "softmax_control",
                    **(
                        {
                            "use_grouped_topk": True,
                            "num_expert_group": 8,
                            "topk_group": 4,
                            "scoring_func": "sigmoid",
                            "e_score_correction_bias": torch.zeros(e, dtype=torch.float32, device="cuda"),
                        }
                        if model == "DeepSeek-V3"
                        else {}
                    ),
                )
                for dt in ("bf16", "fp8", "fp8_dynamic", "fp8_block", "nvfp4"):
                    routing = router.routing_method_type.name
                    row = {
                        "model": model,
                        "ep": ep,
                        "transport": transport,
                        "precision": dt,
                        "routing": routing,
                    }
                    try:
                        *_, r = select(dt, h, i, e, k, routing=routing, ep=ep, dp=ep, transport=transport)
                        yield row | {
                            "backend": r["selected_backend"],
                            "experts": r["expert_class"],
                            "implementation": r["implementation"],
                        }
                    except (ValueError, NotImplementedError, RuntimeError) as exc:
                        yield row | {"error": str(exc)}
            if ep == 1:
                continue
            for model in ("Pro", "Flash"):
                row = {
                    "model": "DeepSeek-V4-" + model,
                    "ep": ep,
                    "transport": transport,
                    "precision": "mxfp4_mxfp8",
                    "routing": "DeepseekV4",
                }
                try:
                    *_, r = audit(model, ep, transport=transport)
                    yield row | {
                        "backend": r["moe_backend"],
                        "experts": r["expert_class"],
                        "implementation": "modular" if r["expert_class"].endswith("Modular") else "other",
                    }
                except (ValueError, NotImplementedError, RuntimeError) as exc:
                    yield row | {"error": str(exc)}


if __name__ == "__main__":
    if torch.cuda.get_device_name() != "NVIDIA B200" or __version__ != "0.32.0":
        raise ValueError("requires B200 and vLLM 0.32")
    with Path(sys.argv[1]).open("x") as out:
        json.dump(
            {"vllm": __version__, "device": torch.cuda.get_device_name(), "rows": list(routes())},
            out,
            indent=2,
        )
