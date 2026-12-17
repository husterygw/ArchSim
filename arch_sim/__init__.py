"""ArchSim single-device physical plan and reference API."""

from .api import Session, execute, predict
from .core.errors import MissingEvidence, Unsupported
from .core.plan import ExecutionPlan, ProblemSpec
from .core.result import PredictionResult
from .engine.binding import Invocation
from .hardware import load_device
from .hardware.profile import inspect_profile, lookup_primitive
from .latency import ArchSim
from .operators.attention.speculative import commit_speculative
from .registry import lower
from .transfer import predict_target

__all__ = [
    "ArchSim",
    "ExecutionPlan",
    "Invocation",
    "MissingEvidence",
    "PredictionResult",
    "ProblemSpec",
    "Session",
    "Unsupported",
    "commit_speculative",
    "execute",
    "inspect_profile",
    "load_device",
    "lookup_primitive",
    "lower",
    "predict",
    "predict_target",
]
