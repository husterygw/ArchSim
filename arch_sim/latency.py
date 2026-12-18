"""Shape-to-seconds API for one device and one rank per simulation worker."""

from collections import OrderedDict, namedtuple
from math import isfinite

from .core.errors import MissingEvidence, Unsupported
from .core.plan import ProblemSpec
from .core.validate import integer
from .fast.resident import Resident
from .hardware.registry import DEFAULT_DEVICE
from .registry import problem

CacheInfo = namedtuple("CacheInfo", "hits misses maxsize currsize")


class _Uncached(Exception):
    """Explicit indices can cost more to copy and hash than to recompute."""


def _key(value):
    # Keep Python's True, 1 and 1.0 distinct, including inside mutable request arrays.
    kind = type(value)
    if kind is int or kind is str or value is None:
        return value
    if kind is dict:
        if len(value) > 128 or "selected_ids" in value or "page_table" in value:
            raise _Uncached
        keys = tuple(sorted(value))
        return dict, keys, tuple(_key(value[k]) for k in keys)
    if kind in (list, tuple) and len(value) <= 256:
        return kind, tuple(map(_key, value))
    if kind is bool or kind is float:
        return kind, value
    raise _Uncached


class ArchSim:
    """Predict isolated latency in seconds using a snapshot of the released profiles.

    Non-B200 devices require scenario=True. Each instance owns its result cache.
    Run one instance per worker. No request state or simulated cache is carried over.
    """

    def __init__(self, device=DEFAULT_DEVICE, *, scenario=False, cache_size=8192):
        if type(scenario) is not bool:
            raise ValueError("scenario must be a boolean")
        self._limit = integer(cache_size, 0)
        self._cache = OrderedDict()
        self.clear_cache()
        self._runtime = Resident(device, scenario)

    @property
    def device(self):
        return self._runtime.hw.device_id

    def cache_info(self):
        return CacheInfo(self._hits, self._misses, self._limit, len(self._cache))

    def clear_cache(self):
        self._cache.clear()
        self._hits = self._misses = 0

    def _predict(self, q, uniform=None):
        key = None
        if self._limit:
            try:
                key = (q.kind, q.precision, q.boundary, q.device_scope, uniform, _key(q.workload))
            except _Uncached:
                pass
            hit = self._cache.get(key)
            if hit is not None:
                self._hits += 1
                self._cache.move_to_end(key)
                return hit
        self._misses += 1
        if uniform is not None and q.workload["family"] not in ("dense", "mla"):
            batch, query, past = uniform
            q.workload["requests"] = [
                {"id": str(i), "query_tokens": query, "past_tokens": past} for i in range(batch)
            ]
        try:
            seconds = self._runtime.latency_us(q, uniform) * 1e-6
        except FileNotFoundError as exc:
            raise MissingEvidence(str(exc)) from exc
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid {q.kind} input: {exc}") from exc
        if not isfinite(seconds) or seconds < 0:
            raise ValueError("invalid predicted latency")
        if key is not None:
            self._cache[key] = seconds
            if len(self._cache) > self._limit:
                self._cache.popitem(last=False)
        return seconds

    def latency(self, spec):
        """Accept the existing predict() problem dict or ProblemSpec."""
        try:
            q = problem(spec)
        except (TypeError, KeyError) as exc:
            raise ValueError(f"invalid problem: {exc}") from exc
        return self._predict(q)

    def norm(self, rows, width, *, residual=False, gemma=False):
        """BF16 normalization with optional residual add and Gemma weight convention."""
        if type(residual) != bool or type(gemma) != bool:
            raise ValueError("residual and gemma must be boolean")
        op = ("gemma_" if gemma else "") + ("add_" if residual else "") + "rmsnorm"
        return self._predict(
            ProblemSpec("normalization", {"rows": rows, "width": width, "op": op}, "kernel")
        )

    def qk_norm_rope(self, tokens, q_heads, kv_heads, head_dim, rope_dim, *, copy_gate=False):
        """Fused Q/K normalization, RoPE and optional raw gate copy."""
        w = {
            "op": "qk_norm_rope",
            "rows": tokens,
            "q_heads": q_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "rope_dim": rope_dim,
            "copy_gate": copy_gate,
        }
        return self._predict(ProblemSpec("normalization", w, "kernel"))

    def elementwise(self, kind, rows, width=None, **options):
        """Width is the output width. RoPE uses local head geometry instead."""
        w = dict(op=kind, rows=rows, **options)
        if width is not None:
            w["width"] = width
        return self._predict(ProblemSpec("elementwise", w, "kernel"))

    def embedding(self, tokens, hidden_size, vocab_size, *, unique_tokens=None):
        """Single-rank vocabulary lookup, excluding TP collectives."""
        w = {"op": "embedding", "rows": tokens, "width": hidden_size, "vocab_size": vocab_size}
        if unique_tokens is not None:
            w["unique_tokens"] = unique_tokens
        return self._predict(ProblemSpec("embedding", w, "kernel"))

    def gemm(self, m, n, k, *, dtype="bf16", layout="TN", **options):
        """Six-weight library call, including the selected precision's quantization."""
        w = dict(m=m, n=n, k=k, layout=layout, **options)
        return self._predict(ProblemSpec("gemm", w, "library", precision=dtype))

    def attention(
        self,
        *,
        family,
        phase,
        batch_size=None,
        q_len=None,
        past_len=None,
        requests=None,
        boundary="core",
        **options,
    ):
        """Use either a uniform shape or explicit requests with query_tokens and past_tokens."""
        w = dict(family=family, phase=phase, **options)
        if family in ("dense", "mla") or boundary in ("module", "swa_replay"):
            w.setdefault("execution", "vllm_worker")
        uniform = None
        if requests is None:
            uniform = integer(batch_size), integer(q_len), integer(past_len, 0)
            if family in ("dense", "mla") and batch_size > 32:
                raise ValueError("expected 1..32 requests")
        else:
            if any(x is not None for x in (batch_size, q_len, past_len)):
                raise ValueError("provide either requests or a uniform shape")
            w["requests"] = requests
        return self._predict(ProblemSpec("attention", w, boundary), uniform)

    def moe(
        self,
        *,
        num_tokens,
        hidden_size,
        intermediate_size,
        global_num_experts,
        topk,
        dtype,
        ep=1,
        rank=0,
        histogram=None,
        distribution=None,
        **options,
    ):
        """Predict rank-local work. A supplied histogram covers the local experts only."""
        if integer(global_num_experts) % integer(ep) or integer(rank, 0) >= ep:
            raise ValueError("invalid expert partition or rank")
        if "expert_offset" in options or "histograms" in options:
            raise ValueError("use rank and a single local histogram, or pass a complete spec to latency()")
        if histogram is not None and distribution is not None:
            raise ValueError("histogram and distribution are mutually exclusive")
        if histogram is None and distribution != "balanced":
            raise MissingEvidence("provide a local histogram or explicitly request balanced routing")
        local = global_num_experts // ep
        w = dict(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            inter_size=intermediate_size,
            num_experts=local,
            topk=topk,
            ep=ep,
            **options,
        )
        if histogram is not None:
            w["histogram"] = list(histogram)
        catalog = self._runtime.catalog
        boundary = catalog.production.BOUNDARY
        if dtype == "bf16":
            if distribution is not None:
                raise Unsupported("BF16 production requires an observed histogram and signature")
        else:
            w.update(global_num_experts=global_num_experts, expert_offset=rank * local)
            if distribution is not None:
                w["distribution"] = distribution
            boundary = catalog.experts.production_boundary(dtype)
        return self._predict(ProblemSpec("moe", w, boundary, precision=dtype))
