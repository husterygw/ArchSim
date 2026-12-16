"""Local MoE requests and expert identities."""

from arch_sim.core.validate import integer, require

from ..common import check_fields

LOCAL = "prepared_local_experts_to_uncombined_rows"


def execution(q):
    cache = q.get("cache", "hot")
    banks = integer(q.get("banks", 2 if cache == "rotating" else 1))
    require(cache in ("hot", "cold", "rotating") and (cache == "rotating") == (banks > 1), "invalid banks")
    opts = q.get("execution", {})
    check_fields(opts, "warmup_cycles repeats weight_sequence reuse_activation")
    seq = list(opts.get("weight_sequence", range(banks)))
    require(seq and all(integer(i, 0) < banks for i in seq), "invalid weight sequence")
    repeats = integer(opts.get("repeats", 8 if cache == "hot" else len(seq)))
    warmup = integer(opts.get("warmup_cycles", 0 if cache == "cold" else 3), 0)
    reuse = opts.get("reuse_activation", True)
    require(type(reuse) is bool and repeats % len(seq) == 0, "invalid execution")
    require(cache != "cold" or (not warmup and repeats == 1), "invalid cold graph")
    return {"warmup_cycles": warmup, "repeats": repeats, "weight_sequence": seq, "reuse_activation": reuse}


def experts(q):
    require(("experts" in q) != ("histogram" in q), "provide local histogram or experts")
    raw = q.get("experts")
    if raw is None:
        raw = [{"id": i, "rows": m} for i, m in enumerate(q["histogram"])]
    result = []
    for e in raw:
        check_fields(e, "id rows weight capacity")
        i = integer(e["id"], 0)
        m = integer(e["rows"], 0)
        w = e.get("weight", str(i))
        require(isinstance(w, str) and w, "invalid weight")
        result.append({"id": i, "rows": m, "capacity": integer(e.get("capacity", m), m), "weight": w})
    require(result and len({x["id"] for x in result}) == len(result), "empty or duplicate experts")
    return result
