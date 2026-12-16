"""Release sampling coordinates shared by the FP8 probe drivers and offline builders."""

from itertools import product
from pathlib import Path

from arch_sim.core.codec import load as read

CONFIG = Path("configs/recipes/grids.json")


def coordinates(grid):
    return set(product(grid["rows"], grid["widths"]))


def aligned_pack_grid():
    return {"rows": [4, 128, 1024, 16384], "widths": [128, 4096, 65536]}


def input_points(family):
    grid = read(CONFIG)[family]
    if family == "fp8":
        return coordinates(grid)
    if family == "deep":
        grid["pack"]["aligned"] = aligned_pack_grid()
    quant = coordinates(grid["quant"])
    pack = set().union(*(coordinates(t) for t in grid.get("pack", {}).values()))
    return quant, pack
