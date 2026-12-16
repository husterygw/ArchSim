"""Explicit registration only. A reserved package never enables execution."""

from functools import lru_cache
from importlib import import_module

from arch_sim.core.errors import Unsupported
from arch_sim.hardware.registry import resource_model, source_spec


@lru_cache
def _catalog(arch):
    if arch == "sm100":
        return import_module(".common.recipes.sm100.catalog", __package__)
    raise Unsupported("no registered recipes for " + arch)


def recipes(hw=None):
    return _catalog(resource_model(hw).name if hw else source_spec()["resource_arch"])
