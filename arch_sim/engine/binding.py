"""Validate all resource bindings before time advances."""

from dataclasses import dataclass

from arch_sim.core.plan import ExecutionPlan
from arch_sim.core.validate import name, number, require, validate
from arch_sim.memory import check_access
from arch_sim.resources.placement import Placement, domain_key
from arch_sim.resources.service import MissingEvidence


@dataclass(frozen=True)
class Invocation:
    id: str
    plan: ExecutionPlan
    arrival_ns: float = 0


def bind(invocations, hw, dependencies, providers=None):
    claims = Placement(hw)
    require(len(invocations) == 1 and not dependencies, "expected a single invocation")
    for inv in invocations:
        name(inv.id)
        number(inv.arrival_ns)
        plan = validate(inv.plan)
        if not set(plan.required_capabilities) <= set(hw.capabilities):
            raise MissingEvidence("missing architecture capability")
        if providers is not None and inv.id in providers:
            require(not plan.workgroups and plan.provider.policy.startswith("native."), "wrong provider")
            continue
        if not plan.workgroups or plan.provider.policy != "static":
            raise MissingEvidence("geometry only, physical events required")
        available = {d.primitive_id for d in hw.domains.values()}
        if not set(plan.primitive_requirements) <= available:
            raise MissingEvidence("missing primitive")
        for g in plan.workgroups:
            require(
                g.width <= hw.sm_count and (not g.affinity or max(g.affinity) < hw.sm_count),
                "invalid group width or affinity",
            )
            for c in g.claims:
                claims.demand(c)
            for op in g.program.events:
                if op.claim:
                    claims.demand(op.claim)
                if op.ready_ns and op.action not in ("service", "access", "delay"):
                    raise ValueError("ready delay only on timed actions")
                if op.access:
                    check_access(op.access, hw)
                    d = hw.domains.get("device." + op.access.route_id)
                    if d is None:
                        raise MissingEvidence("missing access route")
                    require(
                        (d.unit, d.primitive_id) == ("byte", op.access.route_id), "incorrect access service"
                    )
                if op.service:
                    spec = op.service
                    d = hw.domains.get(domain_key(spec.resource))
                    if d is None:
                        raise MissingEvidence(f"missing domain {spec.resource.kind}")
                    require(
                        d.unit == spec.unit and d.primitive_id == spec.primitive_id,
                        "unit or primitive mismatch",
                    )
                    if spec.resource.scope == "sm" and g.width != 1:
                        raise MissingEvidence("multi-SM service needs explicit role mapping")
                    if d.policy in ("fixed_slots", "exclusive_compound"):
                        require(
                            spec.quantity == 1 and spec.issue_limit is None,
                            "fixed service requires one event",
                        )
                    require(
                        not spec.covered_resources or d.policy == "exclusive_compound", "ambiguous coverage"
                    )
                    for r in spec.covered_resources:
                        if domain_key(r) not in hw.domains:
                            raise MissingEvidence("unbound compound resource")
