import json
from hashlib import sha256

MX = "mxfp4_mxfp8"
KEYS = ("precision", "num_tokens", "hidden_size", "inter_size", "num_experts", "topk", "distribution")


def identity(case):
    return sha256(json.dumps([case[key] for key in KEYS], separators=(",", ":")).encode()).hexdigest()[:20]


def case(p, shape, e, t, d, split):
    ep = (8 if e == 32 else 64) if (p == MX or (p == "fp8_block" and e <= 32)) else 1
    c = {
        "precision": p,
        "hidden_size": shape[0],
        "inter_size": shape[1],
        "num_experts": e,
        "global_num_experts": e * ep,
        "expert_offset": 0,
        "num_tokens": t,
        "topk": 6 if p == MX else 2 if e < 64 else 8,
        "distribution": d,
        "tp": 1,
        "ep": ep,
        "split": split,
    }
    return c | {"id": identity(c)}
