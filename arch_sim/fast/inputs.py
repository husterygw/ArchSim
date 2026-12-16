"""Single-use native plans. Caller-owned plans still go through normal rebinding."""

import json
from dataclasses import fields
from hashlib import sha256

from ..core.errors import Unsupported
from ..engine.binding import Invocation
from ..hardware import load_device
from ..hardware.profile import inspect
from ..registry import lower


def content_id(data):
    # Same canonical JSON as codec.digest, without recursively copying index lists.
    def project(node):
        return {f.name: getattr(node, f.name) for f in fields(node)}

    return sha256(
        json.dumps(
            data,
            default=project,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def predict_one(p, device, profile, recipe, mode, sensitivity):
    from ..native import run
    from ..operators.recipes import recipes
    from ..transfer.production import seed

    hw = load_device(device)
    doc = inspect(profile)
    if doc is None or "profiles" in doc:
        raise Unsupported("requires a native profile")
    expanded = None
    rows = []
    if (
        hw == load_device()
        and recipes(hw).production.matches(p)
        and p.kind == "attention"
        and recipe is None
    ):
        # seed validates the original list before compact lowering. Restore
        # the problem for the native plan hash and actual physical accesses.
        plan = seed(p, profile, rows)
        expanded = vars(p)
    else:
        plan = lower(p, device=device, profile=profile, recipe=recipe, mode=mode)
    return run(
        [Invocation("call", plan)],
        hw,
        profile,
        doc,
        (),
        "summary",
        sensitivity,
        "exact_fast",
        fresh=True,
        expanded=expanded,
        physical_rows=rows or None,
    )
