"""Set ARCHSIM_BUILD_NATIVE=1 for an optional C++20 build with pybind11 installed."""

import os
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithInventory(build_py):
    """Ship the source inventory and shared banks with wheels, once per device."""

    def run(self):
        super().run()
        if self.editable_mode:
            return
        root = Path(self.build_lib) / "arch_sim/hardware/_assets"
        for pattern in (
            "configs/devices/*/*.json",
            "configs/recipes/moe_tactics.json",
            "configs/recipes/moe_dispatch.json",
            "configs/recipes/moe_sm100.json",
            "profiles/*/*/**/*.json",
        ):
            for src in Path(".").glob(pattern):
                dst = root / src
                self.mkpath(str(dst.parent))
                self.copy_file(str(src), str(dst))


extensions = []
if os.getenv("ARCHSIM_BUILD_NATIVE") == "1":
    from pybind11.setup_helpers import Pybind11Extension

    extensions.append(
        Pybind11Extension(
            "arch_sim.fast._native",
            ["arch_sim/fast/native/bindings.cpp"],
            depends=[
                "arch_sim/fast/native/" + name + ".hpp"
                for name in ("stage", "memory", "sm100/attention", "sm100/matrix", "sm100/dispatch")
            ],
            cxx_std=20,
            extra_compile_args=["-O3", "-fno-fast-math", "-ffp-contract=off"],
        )
    )
setup(ext_modules=extensions, cmdclass={"build_py": BuildWithInventory})
