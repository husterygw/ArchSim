"""Commit accepted request state without replaying the kernel."""


def decision(past, q, count):
    if type(count) is not int or not 1 <= count <= q:
        raise ValueError("accepted prefix exceeds verification length")
    return {
        "version": past + count,
        "slot": count - 1,
        "conv_offset": count - 1,
        "discarded_slots": list(range(count, q)),
    }


def commit_speculative(result, accepted):
    """Resolve outstanding decisions without replay or mutation. Return next request fields."""
    if not isinstance(accepted, dict) or set(accepted) != set(result["pending"]):
        raise ValueError("resolve exactly the pending request ids")
    committed = dict(result["committed"])
    for key, take in accepted.items():
        committed[key] = decision(result["state_versions"][key], result["query_tokens"], take)
    return [
        {
            "id": k,
            "past_tokens": committed[k]["version"],
            "previous_accepted_tokens": committed[k]["slot"] + 1,
        }
        for k in result["state_versions"]
    ]
