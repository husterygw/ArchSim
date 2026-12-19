"""Fast execution of an already validated native plan. No device fitting."""

import os
import sysconfig
from dataclasses import dataclass

from ..core.errors import Unsupported
from ..engine.windows import Windows
from ..hardware.profile import PIPELINE, PRODUCTION
from ..hardware.registry import resource_model
from .python import ExactWindows


@dataclass(frozen=True)
class FastEligibility:
    implementation: type
    reason: str | None = None

    @classmethod
    def check(cls, engine, allow_native=True):
        doc, _ = engine.native
        if doc["schema"] != PIPELINE and not (
            doc["schema"] == PRODUCTION and {"ring", "physical"} <= set(doc.get("protocols", ()))
        ):
            raise Unsupported("exact_fast requires fixed or production")
        if engine.trace != "summary":
            return cls(Windows, "full trace requires reference")
        if os.getenv("ARCHSIM_DISABLE_NATIVE") == "1" or not allow_native:
            return cls(ExactWindows, "C++ disabled")
        try:
            from .compiled import Compiled, _native
        except (ImportError, OSError):
            return cls(ExactWindows, "C++ extension unavailable")
        if getattr(_native, "architecture", None) != resource_model(engine.hw).name:
            return cls(ExactWindows, "C++ architecture mismatch")
        if _native.contract != 2:
            return cls(ExactWindows, "C++ contract mismatch")
        return cls(Compiled)


def solve(engine, solver="reference", *, latency_only=False):
    if solver == "reference":
        return engine.run()
    if solver != "exact_fast":
        raise Unsupported("unknown native solver")
    choice = FastEligibility.check(engine)
    runtime = choice.implementation(engine, *engine.native, engine.speed)
    if latency_only:
        return runtime.run(latency_only=True)
    result = runtime.run()
    info = {
        "requested": solver,
        "used": "reference" if choice.implementation is Windows else solver,
        "backend": "python",
        "fallback": choice.reason,
        "events": result["event_count"],
        "reused_cycles": result["reused_cycles"],
    }
    if isinstance(runtime, ExactWindows):
        cache = runtime.stream_ns.cache_info()
        info["stream_reuses"] = cache.hits
        info["stream_calls"] = cache.hits + cache.misses
    elif choice.implementation is not Windows:
        from . import _native

        info.update(
            backend="cpp",
            compiler=_native.compiler,
            contract=_native.contract,
            abi=sysconfig.get_config_var("SOABI"),
            flags=["-std=c++20", "-O3", "-fno-fast-math", "-ffp-contract=off"],
            native_events=runtime.accelerated,
            stream_calls=runtime.store.core.stream_calls,
            stream_reuses=runtime.store.core.stream_reuses,
        )
    result["solver_info"] = info
    return result
