"""Cluster selection and sparse index traffic."""

from .services import read_profile

PROFILE = "dsa_indexer_resource.json"

PAGE = 64

KEY_BYTES = 132

PAGE_BYTES = PAGE * KEY_BYTES

SPLIT = 256

CAPACITY = 65536

TOPK = 2048


def load_indexer_profile(hardware, path=None):
    profile = read_profile(PROFILE, path)
    if (profile.get("kind"), profile.get("base_id")) != ("b200_dsa_indexer_decode", hardware["id"]):
        raise ValueError("incompatible B200 DSA indexer profile")
    return profile


def selection_route(batch, length):
    if batch <= 64:
        return "cooperative", "cooperative"
    return "persistent", "sampled" if length == CAPACITY else "filtered"


def selection_launch(batch, length):
    backend, _kernel = selection_route(batch, length)
    if backend == "cooperative":
        cluster = next(ctas for limit, ctas in ((4, 16), (8, 8), (33, 4), (64, 2)) if batch <= limit)
        return [batch, cluster, 1], cluster
    return [batch, 1, 1], 1


def cache_miss_fraction(payload, hardware, measured, state):
    if state == "cold":
        return 1.0
    lower, upper = measured["l2_fill_transition"]
    demand = (payload["unique_index_cache_bytes"] + payload["logits_valid_bytes"]) / hardware["inventory"][
        "l2_bytes"
    ]
    return max(0.0, min(1.0, (demand - lower) / (upper - lower)))


def scan_traffic(payload, fraction, measured):
    miss_bytes = fraction * payload["unique_index_cache_bytes"]
    store_bytes = payload["logits_tile_bytes"] * measured["logit_sector_factor"]
    l2 = (
        payload["requested_index_cache_bytes"]
        + payload["page_table_bytes"]
        + payload["q_weight_bytes"]
        + store_bytes
        + miss_bytes * measured["l2_miss_extra"]
    )
    return {
        "scan_l2_bytes": l2,
        "index_hbm_read_bytes": miss_bytes,
        "scan_hbm_bytes": miss_bytes + fraction * payload["logits_valid_bytes"],
    }
