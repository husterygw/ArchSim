"""ArchSim CPU tools. JSON paths are resolved relative to the invoking directory."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .api import execute, predict
from .calibration import SUPPORTED
from .core.codec import load, save
from .core.plan import ExecutionPlan
from .hardware.profile import inspect_profile
from .hardware.registry import DEFAULT_DEVICE
from .registry import lower


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)

    def new(group, name):
        sub = group.add_parser(name)
        sub.add_argument("--out", type=Path)
        return sub

    target = new(commands, "predict-target")
    target.add_argument("--problem", required=True, type=Path)
    target.add_argument("--source-profile", required=True, type=Path)
    target.add_argument("--target", required=True)
    target.add_argument("--solver", default="reference")
    target.add_argument("--scenario", action="store_true")
    target.add_argument("--sensitivity", action="store_true")
    profiles = commands.add_parser("profile").add_subparsers(dest="action", required=True)
    build = profiles.add_parser("build")
    build.add_argument("--device", choices=SUPPORTED, default=DEFAULT_DEVICE)
    build.add_argument("--raw", type=Path, default=None)
    build.add_argument("--imports", type=Path, default=Path("data/sources/imports"))
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--report", type=Path)
    inspect = new(commands, "inspect-profile")
    inspect.add_argument("--profile", type=Path, required=True)
    for k, source in [
        ("lower", "problem"),
        ("inspect-plan", "plan"),
        ("run", "plan"),
        ("predict", "problem"),
    ]:
        cmd = new(commands, k)
        cmd.add_argument("--" + source, type=Path, required=True)
        if k != "inspect-plan":
            cmd.add_argument("--device", default=DEFAULT_DEVICE)
        if k == "run":
            cmd.add_argument("--profile", type=Path)
            cmd.add_argument("--granule-bytes", type=int)
        if source == "problem":
            cmd.add_argument("--profile", type=Path)
            cmd.add_argument("--recipe")
            cmd.add_argument(
                "--mode",
                choices=("native", "native_partial"),
                default="native",
            )
        if k in ("run", "predict"):
            cmd.add_argument("--sensitivity", action="store_true")
            cmd.add_argument("--solver", default="reference")
            cmd.add_argument("--trace", choices=("full", "summary"), default="summary")
    return p.parse_args(argv)


def dispatch(a):
    if a.command == "predict-target":
        from .transfer import predict_target

        return predict_target(
            load(a.problem),
            source_profile=a.source_profile,
            target=a.target,
            scenario=a.scenario,
            solver=a.solver,
            sensitivity=a.sensitivity,
        )
    if a.command == "inspect-profile":
        from .hardware.profile import inspect

        return inspect(a.profile) or inspect_profile(a.profile)
    if a.command == "profile":
        from .calibration import build

        r = build(a.raw or Path("data/raw") / a.device / "primitives", a.imports, a.out, a.device)
        if a.report:
            save(a.report, r)
        return {
            "profile_id": r["profile_id"],
            "summary": r["summary"],
            "diagnostic_only": r["diagnostic_only"],
        }
    if a.command == "inspect-plan":
        plan = ExecutionPlan.parse(load(a.plan))
        return {
            "plan_hash": plan.plan_hash,
            "recipe": plan.recipe_id,
            "boundary": plan.boundary,
            "work": asdict(plan.accounting),
            "task_provider": asdict(plan.provider),
            "requirements": plan.primitive_requirements,
            "capabilities": plan.required_capabilities,
            "groups": len(plan.workgroups),
            "evidence": plan.evidence,
        }
    if a.command == "lower":
        return lower(
            load(a.problem), device=a.device, recipe=a.recipe, mode=a.mode, profile=a.profile
        ).export()
    opts = {"sensitivity": a.sensitivity, "solver": a.solver, "trace": a.trace}
    if a.command == "predict":
        return predict(
            load(a.problem), device=a.device, recipe=a.recipe, mode=a.mode, profile=a.profile, **opts
        )
    if a.command == "run":
        return execute(
            load(a.plan), device=a.device, profile=a.profile, granule_bytes=a.granule_bytes, **opts
        )


def main(argv=None):
    args = parse(argv)
    try:
        result = dispatch(args)
        if args.out and getattr(args, "action", None) != "build":
            save(args.out, result)
        else:
            print(json.dumps(result, indent=2, allow_nan=False))
        return int(
            result.get("passed") is False
            or result.get("status") in ("invalid", "no_progress", "unsupported", "missing_evidence")
        )
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
