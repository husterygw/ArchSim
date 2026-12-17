"""Resident vocabulary allocation is separate from the accessed lookup rows."""

from arch_sim.operators.common import divup


def embedding(g, w):
    n, d = g.rows, g.width
    vocab = g.dim(w, "vocab_size")
    unique = g.dim(w, "unique_tokens", min(vocab, n))
    if unique > min(n, vocab):
        raise ValueError("invalid distinct token count")
    g.tensor("weight", vocab, d)
    g.read = g.tensor("indices", n, encoding="int64") + 2 * n * d
    g.write = g.tensor("out", n, d)
    g.reuse = 2 * (n - unique) * d
    g.ops["integer"] = n * divup(d, 8)
    if n <= 16:
        g.route = "index_select_small"
        g.grid(divup(d, 128), 128, 28)
        g.serial_passes = 2 * n
    else:
        g.route = "vectorized_gather"
        g.grid(n * divup(d, 2048), 256, 24)
        g.serial_passes = 1
