from arch_sim.hardware.arch.sm100.instructions import MMA_SHAPE
from arch_sim.operators.common import divup


def matmul(tiles, k):
    m, n, atom_k = MMA_SHAPE
    tile_k = 64
    steps = divup(k, tile_k)
    return steps, 2 * tiles * steps * m * n * tile_k, tiles * steps * (tile_k // atom_k)
