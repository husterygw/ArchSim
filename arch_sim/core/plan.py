"""Versioned declarative IR. All time quantities inside the IR are nanoseconds."""

from dataclasses import asdict, dataclass, field
from typing import Literal

from .codec import digest


@dataclass(frozen=True)
class TensorRef:
    tensor_id: str
    allocation_id: str
    generation: int = 0
    version: int = 0


@dataclass(frozen=True)
class TensorDesc:
    ref: TensorRef
    logical_shape: tuple[int, ...]
    storage_shape: tuple[int, ...]
    storage_bytes: int
    encoding: str = "bf16"
    layout_id: str = "contiguous"
    view_offset_bytes: int = 0
    strides_bytes: tuple[int, ...] | None = None
    scale_refs: tuple[TensorRef, ...] = ()


@dataclass(frozen=True)
class ComputePrecision:
    instruction_id: str
    a_format: str = "bf16"
    b_format: str = "bf16"
    acc_format: str = "fp32"
    output_format: str = "bf16"
    scale_contract: str = "none"


@dataclass(frozen=True)
class ProblemSpec:
    kind: Literal["gemm", "attention", "moe", "normalization", "elementwise", "embedding"]
    workload: dict
    boundary: str
    device_scope: str = "device0"
    precision: str = "bf16"


@dataclass(frozen=True)
class WorkAmount:
    logical_flops: int = 0
    issued_flops: int | None = None
    counts: dict = field(default_factory=dict)
    tensor_bytes: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ResourceRef:
    kind: str
    scope: str = "device"


@dataclass(frozen=True)
class ResourceDemand:
    resource: ResourceRef
    primitive_id: str
    quantity: float
    unit: str
    issue_limit: float | None = None
    weight: float = 1
    covered_resources: tuple[ResourceRef, ...] = ()


@dataclass(frozen=True)
class AccessDemand:
    tensor: TensorRef
    spans: tuple[tuple[int, int], ...]
    mode: str
    route_id: str
    consumer: str
    transaction_rule: str = "exact"
    cache_policy: str = "bypass"


@dataclass(frozen=True)
class CapacityDemand:
    claim_id: str
    resource: ResourceRef
    amount: int
    unit: str
    lifetime: str = "group"


@dataclass(frozen=True)
class EventRef:
    event_id: str
    phase: str = "completed"


@dataclass(frozen=True)
class EventSpec:
    event_id: str
    action: str
    predecessors: tuple[EventRef, ...] = ()
    service: ResourceDemand | None = None
    access: AccessDemand | None = None
    claim: CapacityDemand | None = None
    release: str | None = None
    state: TensorRef | None = None
    delay_ns: float = 0
    ready_ns: float = 0
    evidence_ids: tuple[str, ...] = ()
    charge_id: str | None = None
    uses: tuple[str, ...] = ()


@dataclass(frozen=True)
class TileProgram:
    """A bounded window. Local dependencies bind within the current iteration."""

    events: tuple[EventSpec, ...]
    repeat: int = 1


@dataclass(frozen=True)
class WorkgroupSpec:
    group_id: str
    program: TileProgram
    kind: str = "cta"
    claims: tuple[CapacityDemand, ...] = ()
    width: int = 1
    affinity: tuple[int, ...] = ()
    after: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskProviderSpec:
    policy: str = "static"
    parameters: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionPlan:
    recipe_id: str
    boundary: str
    workgroups: tuple[WorkgroupSpec, ...] = ()
    accounting: WorkAmount = field(default_factory=WorkAmount)
    tensors: tuple[TensorDesc, ...] = ()
    provider: TaskProviderSpec = field(default_factory=TaskProviderSpec)
    workload_hash: str = ""
    precision: ComputePrecision | None = None
    initial_state: tuple[TensorRef, ...] = ()
    required_capabilities: tuple[str, ...] = ()
    primitive_requirements: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    schema_version: int = 1

    @property
    def plan_hash(self):
        return digest(self)

    def export(self):
        return dict(asdict(self), plan_hash=self.plan_hash)

    @classmethod
    def parse(cls, raw):
        from .validate import validate

        body = dict(raw)
        expected = body.pop("plan_hash", None)
        plan = decode(cls, body)
        if expected is not None and plan.plan_hash != expected:
            raise ValueError("plan hash mismatch")
        validate(plan)
        return plan


def decode(cls, value):
    """Deserialize only declared dataclasses and tuples. No dynamic class imports."""
    from dataclasses import fields, is_dataclass
    from types import UnionType
    from typing import get_args, get_origin

    if get_origin(cls) is UnionType:
        if value is None and type(None) in get_args(cls):
            return None
        return decode(get_args(cls)[0], value)
    if get_origin(cls) is tuple:
        if not isinstance(value, (tuple, list)):
            raise ValueError("expected array")
        args = get_args(cls)
        if args[-1] != Ellipsis and len(args) != len(value):
            raise ValueError("tuple size mismatch")
        return tuple(decode(args[0] if args[-1] == Ellipsis else args[i], v) for i, v in enumerate(value))
    if is_dataclass(cls):
        types = {f.name: f.type for f in fields(cls)}
        if not isinstance(value, dict) or value.keys() - types.keys():
            raise ValueError(f"invalid {cls.__name__}")
        return cls(**{k: decode(types[k], v) for k, v in value.items()})
    return value
