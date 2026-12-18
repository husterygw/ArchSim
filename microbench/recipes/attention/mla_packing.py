"""Check the existing expanded MLA services against the compiled worker layouts."""

import argparse
from functools import partial
from math import ceil
from pathlib import Path

from arch_sim.core.codec import save
from microbench.recipes.gemm.block_services import window


def collect():
    import torch
    import vllm
    from flashinfer.concat_ops import concat_mla_k
    from vllm._custom_ops import concat_and_cache_mla

    if torch.cuda.get_device_name(0) != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("expected B200 and vLLM 0.32.0")
    results = []
    with torch.inference_mode(), torch.device("cuda"):
        scale = torch.ones(1)
        for m in (16, 80, 192, 320, 768, 1536, 3072):
            latent = torch.ones((m, 512), dtype=torch.bfloat16)
            rope = torch.ones((m, 1, 64), dtype=torch.bfloat16)
            keys = torch.ones((m, 128, 256), dtype=torch.bfloat16)[:, :, :128]
            output = torch.empty((m, 128, 192), dtype=torch.bfloat16)
            slots = torch.arange(m, dtype=torch.long)
            row = {"tokens": m, "concat": window(partial(concat_mla_k, output, keys, rope))}
            if not (output == 1).all():
                raise ValueError("bad concat")
            for kv, dtype in [("auto", torch.bfloat16), ("fp8", torch.uint8)]:
                cache = torch.empty((ceil(m / 32), 32, 576), dtype=dtype)
                row[kv] = window(
                    partial(concat_and_cache_mla, latent, rope.squeeze(1), cache, slots, kv, scale)
                )
                values = cache if kv == "auto" else cache.view(torch.float8_e4m3fn).float()
                if not (values.view(-1, 576)[:m] == 1).all():
                    raise ValueError("bad cache")
            results.append(row)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    save(cli.parse_args().out, collect())
