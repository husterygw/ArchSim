"""Static invariants for declarative plans. Repeated windows use local event IDs."""

from graphlib import CycleError, TopologicalSorter
from math import isfinite, prod

from .codec import encode

UNITS = {"byte", "instruction", "operation", "transaction", "event", "step"}
CAPACITY = {"byte", "register", "column", "slot", "thread", "credit", "warp", "cta"}
PHASES = {"issued", "ready", "completed", "released"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(v, minimum=1):
    require(type(v) is int and v >= minimum, "expected integer >= " + str(minimum))
    return v


def number(v):
    require(type(v) in (int, float) and isfinite(v) and v >= 0, "invalid amount or time")
    return v


def name(k):
    require(isinstance(k, str) and k and "/" not in k, "invalid id")


def index(items, attr):
    result = {}
    for obj in items:
        key = getattr(obj, attr)
        name(key)
        require(key not in result, f"duplicate id {key}")
        result[key] = obj
    return result


def ordered(edges):
    require(all(k in edges for deps in edges.values() for k in deps), "unknown predecessor")
    try:
        return tuple(TopologicalSorter(edges).static_order())
    except CycleError as e:
        raise ValueError("dependency cycle") from e


def refcheck(t):
    name(t.tensor_id)
    name(t.allocation_id)
    integer(t.generation, 0)
    integer(t.version, 0)


def resource(r):
    name(r.kind)
    require(r.scope in ("sm", "device"), "unknown resource scope")


def capacity(c, lifetime):
    name(c.claim_id)
    integer(c.amount)
    resource(c.resource)
    require(c.lifetime == lifetime and c.unit in CAPACITY, "bad claim lifetime/unit")


def validate_group(group, tensors):
    require(group.kind in ("cluster", "cta", "persistent_worker", "measured_cohort"), "bad group")
    integer(group.width)
    require(group.width == 1 or group.kind == "cluster", "multi-SM placement needs cluster")
    if group.affinity:
        require(len(set(group.affinity)) == len(group.affinity) == group.width, "invalid affinity")
        for sm in group.affinity:
            integer(sm, 0)
    static = index(group.claims, "claim_id")
    for c in group.claims:
        capacity(c, "group")
    integer(group.program.repeat)
    ops = index(group.program.events, "event_id")
    require(ops, "empty workgroup")
    edges = {k: [r.event_id for r in op.predecessors] for k, op in ops.items()}
    order = ordered(edges)
    held = {}
    released = {}
    states = {}

    def depends(end, start, completed=False):
        visited = set()
        stack = [end]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            for r in ops[node].predecessors:
                if completed and r.phase not in ("completed", "released"):
                    continue
                if r.event_id == start:
                    return True
                stack.append(r.event_id)
        return False

    for k in order:
        op = ops[k]
        require(all(r.phase in PHASES for r in op.predecessors), "unknown phase")
        action = op.action
        number(op.delay_ns)
        number(op.ready_ns)
        require(action == "delay" or not op.delay_ns, "delay must be a separate event")
        require(
            action
            in (
                "service",
                "access",
                "delay",
                "join",
                "claim",
                "release",
                "publish",
                "commit",
                "rollback",
                "read",
            ),
            "unknown event action",
        )
        for field in ("service", "access", "claim", "release", "state"):
            expected = action == field or (
                field == "state" and action in ("publish", "commit", "rollback", "read")
            )
            require((getattr(op, field) is not None) == expected, "one action per event")
        if op.service:
            d = op.service
            resource(d.resource)
            name(d.primitive_id)
            require(
                d.unit in UNITS and number(d.quantity) > 0 and number(d.weight) > 0, "invalid work or unit"
            )
            if d.issue_limit is not None:
                require(number(d.issue_limit) > 0, "invalid issue cap")
            for ref in d.covered_resources:
                resource(ref)
            require(
                len({d.resource, *d.covered_resources}) == 1 + len(d.covered_resources),
                "duplicate coverage",
            )
        if op.access:
            a = op.access
            name(a.route_id)
            require(
                a.mode in ("read", "write", "prefetch", "atomic") and a.spans and a.consumer, "bad access"
            )
            desc = tensors.get(a.tensor.tensor_id)
            require(desc and desc.ref == a.tensor, "invalid tensor reference")
            for start, size in a.spans:
                require(integer(start, 0) + integer(size) <= desc.storage_bytes, "access out of bounds")
        if op.claim:
            c = op.claim
            capacity(c, "event")
            require(c.claim_id not in held and c.claim_id not in static, "duplicate claim")
            held[c.claim_id] = k
        if op.release is not None:
            tag = op.release
            require(
                tag in held and tag not in released and depends(k, held[tag], True), "unmatched release"
            )
            released[tag] = k
        if op.state:
            refcheck(op.state)
            if action != "read":
                require(group.program.repeat == 1, "repeated state mutation needs explicit versions")
                prev = states.setdefault(op.state, {})
                if action == "publish":
                    require(not prev, "duplicate publication")
                else:
                    require(
                        "publish" in prev and len(prev) == 1 and depends(k, prev["publish"], True),
                        "invalid state decision",
                    )
                prev[action] = k
    for op in ops.values():
        for tag in op.uses:
            if tag in static:
                continue
            require(
                tag in held
                and tag in released
                and depends(op.event_id, held[tag], True)
                and depends(released[tag], op.event_id, True),
                "consumer outside claim lifetime",
            )
    for ref, actions in states.items():
        require("commit" in actions or "rollback" in actions, "unresolved state publication")
    require(held.keys() == released.keys(), "unreleased dynamic claim")
    for op in ops.values():
        if op.action == "read" and op.state in states:
            decision = states[op.state]
            require(
                "commit" in decision and depends(op.event_id, decision["commit"], True),
                "read before commit",
            )
    return states


def validate(plan):
    encode(plan)
    return validate_fields(plan)


def validate_fields(plan):
    """In-memory plans share all IR checks without a JSON serialization round trip."""
    require(plan.schema_version == 1 and plan.recipe_id and plan.boundary, "invalid schema or boundary")
    require(
        plan.provider.policy == "static" or (not plan.workgroups and plan.primitive_requirements),
        "cannot execute a geometry provider as an event plan",
    )
    if plan.precision:
        require(
            all(isinstance(x, str) and x for x in vars(plan.precision).values()),
            "invalid compute precision",
        )
    tensors = {}
    for t in plan.tensors:
        refcheck(t.ref)
        require(t.ref.tensor_id not in tensors, "duplicate tensor")
        tensors[t.ref.tensor_id] = t
        integer(t.storage_bytes, 0)
        integer(t.view_offset_bytes, 0)
        require(t.logical_shape and t.storage_shape, "empty shape")
        if t.strides_bytes is not None:
            require(len(t.strides_bytes) == len(t.logical_shape), "strides rank")
            for stride in t.strides_bytes:
                integer(stride, 0)
        for x in (*t.logical_shape, *t.storage_shape):
            integer(x, 0)
        width = {"bf16": 2, "fp32": 4, "e4m3": 1, "ue8m0": 1, "e2m1x2": 1}.get(t.encoding)
        if width:
            require(prod(t.storage_shape) * width <= t.storage_bytes, "short tensor allocation")
    for t in tensors.values():
        for ref in t.scale_refs:
            require(ref.tensor_id in tensors and tensors[ref.tensor_id].ref == ref, "missing scale")
    a = plan.accounting
    integer(a.logical_flops, 0)
    if a.issued_flops is not None:
        require(integer(a.issued_flops, 0) >= a.logical_flops, "issued < logical")
    for x in (*a.counts.values(), *a.tensor_bytes.values()):
        integer(x, 0)
    seen = set()
    for state in plan.initial_state:
        refcheck(state)
        key = state.tensor_id, state.allocation_id, state.generation
        require(key not in seen, "duplicate initial state")
        seen.add(key)
    groups = index(plan.workgroups, "group_id")
    require(groups or plan.primitive_requirements, "empty executable plan")
    order = ordered({k: g.after for k, g in groups.items()})
    owners = set()
    for g in groups.values():
        for event in g.program.events:
            if event.charge_id is not None:
                name(event.charge_id)
                require(event.action in ("access", "service"), "charge owner must consume service")
                require(event.charge_id not in owners, "duplicate physical charge owner")
                owners.add(event.charge_id)
    writers = {}
    ancestors = {}
    for k in order:
        group = groups[k]
        ancestors[k] = set(group.after).union(*(ancestors[x] for x in group.after))
        for ref, decisions in validate_group(group, tensors).items():
            require(ref not in writers and ref not in plan.initial_state, "state version already written")
            writers[ref] = (k, decisions)
    for k, g in groups.items():
        for event in g.program.events:
            if event.action == "read" and event.state in writers:
                owner, decisions = writers[event.state]
                require(
                    (owner == k or owner in ancestors[k]) and "commit" in decisions,
                    "missing state dependency",
                )
    return plan
