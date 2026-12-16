"""Request geometry shared by contiguous causal attention recipes."""

from arch_sim.core.validate import integer, name

from ..common import Unsupported, check_fields


def uniform_requests(q):
    requests = q["requests"]
    if not requests:
        raise ValueError("empty batch")
    sizes = set()
    ids = []
    for r in requests:
        check_fields(r, "id past_tokens query_tokens")
        name(r["id"])
        ids.append(r["id"])
        sizes.add((integer(r.get("past_tokens", 0), 0), integer(r["query_tokens"])))
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate request")
    if len(sizes) != 1:
        raise Unsupported("ragged inputs use a different recipe")
    past, new = sizes.pop()
    return ids, past, new
