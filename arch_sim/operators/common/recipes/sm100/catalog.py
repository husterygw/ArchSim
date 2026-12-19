"""SM100 execution recipes and their supported software protocols."""

from arch_sim.operators.attention.recipes.sm100 import family_runtime as families
from arch_sim.operators.attention.recipes.sm100 import fixed as dense
from arch_sim.operators.attention.recipes.sm100 import runtime as attention
from arch_sim.operators.gemm.recipes.sm100 import bf16
from arch_sim.operators.gemm.recipes.sm100 import fixed as matrix
from arch_sim.operators.gemm.recipes.sm100 import runtime as linear
from arch_sim.operators.gemm.recipes.sm100.dispatch import inventory, select
from arch_sim.operators.moe.recipes.sm100 import fixed as grouped
from arch_sim.operators.moe.recipes.sm100 import runtime as experts

from . import production, vector, workers
from .compiled import coefficients
from .matmul import stream_ns
from .program import program

FIXED = {
    "gemm": ("gemm.sm100.fixed_bf16", matrix),
    "attention": ("attention.sm100.dense_fixed_bf16", dense),
    "moe": ("moe.sm100.grouped_fixed_bf16", grouped),
}
RUNNERS = {
    vector.SCHEMA: vector.run,
    families.SCHEMA: families.run,
    attention.SCHEMA: attention.run,
    experts.MOE_LOW: experts.run,
    linear.SCHEMA: linear.run,
}
__all__ = [
    "FIXED",
    "RUNNERS",
    "bf16",
    "coefficients",
    "inventory",
    "production",
    "program",
    "select",
    "stream_ns",
    "workers",
]


def stage_recipe(p):
    if p.kind in vector.KINDS:
        return vector
    if p.kind == "gemm" and p.precision in linear.KINDS:
        return linear
    if p.kind == "moe" and p.precision in experts.DTYPES:
        return experts
    if families.matches(p):
        return families
    if attention.matches(p):
        return attention
    return None
