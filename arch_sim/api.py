"""Compose the isolated baseline, geometry front ends and device reference engine."""

from dataclasses import asdict

from .core.codec import digest
from .core.errors import Unsupported
from .core.plan import ExecutionPlan, TensorRef
from .core.result import PredictionResult
from .engine.binding import Invocation
from .engine.reference import Engine
from .hardware import load_device
from .hardware.profile import bind_profile
from .hardware.registry import DEFAULT_DEVICE, resource_model
from .memory.cache import RegionCache
from .operators.recipes import recipes
from .registry import lower, problem
from .resources.service import MissingEvidence


def _failure(status, reason, kind="diagnostic"):
    return PredictionResult(
        status=status,
        model_kind=kind,
        latency_us=None,
        reason=str(reason),
        resources=None,
        timeline=None,
        state_delta=None,
        traffic=None,
    )


class Session:
    """Each run starts a new timeline. Retain committed versions and physical residency on success."""

    def __init__(self, device=DEFAULT_DEVICE, state=(), *, granule_bytes=None, profile=None):
        from .hardware.profile import inspect

        self.profile = profile
        self.native = inspect(profile) if profile else None
        self.device = (
            load_device(device) if profile is None or self.native else bind_profile(device, profile)
        )
        if granule_bytes is None:
            granule_bytes = resource_model(self.device).sector_bytes if self.native else 32
        self.cache = RegionCache(self.device.l2_bytes, granule_bytes)
        self.state = tuple(x if isinstance(x, TensorRef) else TensorRef(**x) for x in state or ())

    def reset_cache(self):
        """Cold initialization outside the measured program."""
        self.cache = RegionCache(self.device.l2_bytes, self.cache.granule)

    def run(
        self, invocations, dependencies=(), *, solver="reference", trace="summary", sensitivity=False
    ) -> PredictionResult:
        if (solver != "reference" and (self.native is None or solver != "exact_fast")) or trace not in (
            "summary",
            "full",
        ):
            return _failure("unsupported", "unsupported solver or trace mode")
        header = {
            "model_kind": "diagnostic",
            "device_id": self.device.device_id,
            "profile_hash": self.device.profile_hash,
            "coverage": ["explicit_events", "capacity", "exact_bypass"],
            "assumptions": ["no inferred cache or memory service", "first-fit contiguous SM placement"],
            "counterfactuals": None,
        }
        try:
            calls = []
            for x in invocations:
                if isinstance(x, Invocation):
                    calls.append(x)
                else:
                    row = dict(x)
                    if isinstance(row["plan"], dict):
                        row["plan"] = ExecutionPlan.parse(row["plan"])
                    calls.append(Invocation(**row))
            if any(not isinstance(x.plan, ExecutionPlan) for x in calls):
                raise ValueError("expected execution plan")
            deps = tuple(dependencies or ())
            if len(calls) != 1 or deps:
                return _failure(
                    "unsupported", "single-operator session requires one independent invocation"
                )
            if any(not isinstance(c.plan.provider.policy, str) for c in calls):
                raise ValueError("invalid policy")
            if self.native is not None:
                from .native import run as native_run

                run = recipes(self.device).RUNNERS.get(self.native["schema"], native_run)
                if (
                    not calls
                    or self.state
                    or self.cache.granule != resource_model(self.device).sector_bytes
                ):
                    return _failure(
                        "unsupported",
                        "native plans require graph-local state and the registered sector size",
                        "native",
                    )
                try:
                    return run(
                        calls, self.device, self.profile, self.native, deps, trace, sensitivity, solver
                    )
                except Unsupported as e:
                    return _failure("unsupported", e, "native")
                except MissingEvidence as e:
                    return _failure("missing_evidence", e, "native")
            if sensitivity:
                return _failure("unsupported", "requires a native profile")
            cached = any(
                e.access and e.access.cache_policy != "bypass"
                for c in calls
                for g in c.plan.workgroups
                for e in g.program.events
            )
            cache = RegionCache(self.device.l2_bytes, self.cache.granule, self.cache.entries)
            if cached:
                header["coverage"].append("c1")
                header["assumptions"] = [
                    "fully associative LRU; simultaneous L2 demand and HBM fill",
                    "first-fit contiguous SM placement",
                ]
            header["run_hash"] = digest(
                dict(
                    engine="reference.1" if not cached else "reference.c1",
                    **({"initial_cache": cache.entries, "granule": cache.granule} if cached else {}),
                    device=header["profile_hash"],
                    solver=solver,
                    state=[asdict(s) for s in self.state],
                    program=[asdict(c) for c in calls],
                    dependencies=deps,
                )
            )
            p = calls[0].plan
            header.update(
                work=asdict(p.accounting),
                boundary=p.boundary,
                plan_hash=p.plan_hash,
                workload_hash=p.workload_hash or None,
                evidence=sorted(set(self.device.evidence).union(p.evidence)),
            )
            result = Engine(calls, self.device, deps, self.state, trace, cache).run()
            if result["status"] == "estimated":
                self.cache = cache
                self.state = tuple(TensorRef(**t) for t in result["state_delta"]["visible"])
            return {**header, **result}
        except MissingEvidence as e:
            return {**header, **_failure("missing_evidence", e)}
        except (KeyError, ValueError, TypeError) as e:
            return {**header, **_failure("invalid", e)}


def execute(
    plan,
    *,
    device=DEFAULT_DEVICE,
    state=(),
    solver="reference",
    trace="summary",
    profile=None,
    granule_bytes=None,
    sensitivity=False,
):
    try:
        return Session(device, state, profile=profile, granule_bytes=granule_bytes).run(
            [{"id": "call", "plan": plan}], solver=solver, trace=trace, sensitivity=sensitivity
        )
    except Unsupported as e:
        return _failure("unsupported", e)
    except (MissingEvidence, FileNotFoundError) as e:
        return _failure("missing_evidence", e)
    except (ValueError, TypeError, KeyError) as e:
        return _failure("invalid", e)


def predict(
    spec,
    *,
    device=DEFAULT_DEVICE,
    recipe=None,
    mode="native",
    solver="reference",
    trace="summary",
    state=(),
    profile=None,
    sensitivity=False,
):
    try:
        p = problem(spec)

        if mode not in ("native", "native_partial"):
            raise Unsupported("unsupported execution mode")
        if (
            solver == "exact_fast"
            and p.precision == "bf16"
            and recipes().stage_recipe(p) is None
            and not (p.kind == "attention" and p.workload.get("execution") == "vllm_worker")
            and mode in ("native", "native_partial")
            and trace == "summary"
            and profile
            and not state
        ):
            from .fast.inputs import predict_one

            return predict_one(p, device, profile, recipe, mode, sensitivity)
        plan = lower(p, device=device, recipe=recipe, mode=mode, profile=profile)
        return execute(
            plan,
            device=device,
            state=state,
            solver=solver,
            trace=trace,
            profile=profile,
            sensitivity=sensitivity,
        )
    except Unsupported as e:
        return _failure("unsupported", e)
    except (MissingEvidence, FileNotFoundError) as e:
        return _failure("missing_evidence", e, mode)
    except (KeyError, ValueError, TypeError) as e:
        return _failure("invalid", e, mode)
