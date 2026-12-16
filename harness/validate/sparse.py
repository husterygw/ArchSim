"""Independent sparse controls. Index order, physical placement and working set."""

import numpy as np


def arrays(n, mode):
    rng = np.random.default_rng(4900 + n)
    table = np.arange((n + 63) // 64, dtype=np.int32)
    if mode == "pages":
        rng.shuffle(table)
        if np.all(table == np.arange(len(table))):
            table = table[::-1].copy()
    ids = np.full((n, min(n, 2048)), -1, dtype=np.int32)
    for i, row in enumerate(ids):
        count = min(i + 1, 2048)
        row[:count] = np.arange(i + 1 - count, i + 1)
        if mode == "shuffle":
            rng.shuffle(row[:count])
        if mode == "spread" and i >= 2048:
            row[:] = np.linspace(0, i, 2048, dtype=np.int32)
    return table, ids


def spec(n, mode):
    table, ids = arrays(n, mode)
    req = {
        "id": "a",
        "past_tokens": 0,
        "query_tokens": n,
        "selected_ids": ids.tolist(),
        "page_table": table.tolist(),
    }
    return {
        "kind": "attention",
        "boundary": "core",
        "workload": {"family": "dsa", "q_heads": 128, "requests": [req]},
    }
