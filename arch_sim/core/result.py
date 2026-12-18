"""Public result schema, with null for metrics not evaluated."""

from typing import TypedDict


class PredictionResult(TypedDict, total=False):
    status: str
    model_kind: str
    solver_info: dict
    selection: str
    recipe_selection: dict
    service_us: dict
    opaque: list
    parameter_count: int
    parameters: list
    boundary: str
    device_id: str
    workload_hash: str
    plan_hash: str
    profile_hash: str
    run_hash: str
    latency_us: float | None
    makespan_us: float | None
    reason: str
    work: dict
    traffic: dict | None
    resources: dict | None
    state_delta: dict | None
    timeline: list | None
    invocations: dict
    coverage: list
    assumptions: list
    evidence: list
    wait_graph: dict
    counterfactuals: dict | None
