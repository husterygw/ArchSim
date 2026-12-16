"""Set ARCHSIM_BUILD_NATIVE=1 for an optional C++20 build with pybind11 installed."""

import os

from setuptools import setup

extensions = []
if os.getenv("ARCHSIM_BUILD_NATIVE") == "1":
    from pybind11.setup_helpers import Pybind11Extension

    extensions.append(
        Pybind11Extension(
            "arch_sim.fast._native",
            ["arch_sim/fast/native/bindings.cpp"],
            depends=[
                "arch_sim/fast/native/" + name + ".hpp"
                for name in ("stage", "memory", "attention", "matrix")
            ],
            cxx_std=20,
            extra_compile_args=["-O3", "-fno-fast-math", "-ffp-contract=off"],
        )
    )
setup(ext_modules=extensions)
