"""Shape-to-seconds API for one device and one rank per simulation worker."""

from collections import OrderedDict, namedtuple
from math import isfinite

from .core.errors import MissingEvidence, Unsupported
from .core.plan import ProblemSpec
from .core.validate import integer
from .fast.resident import Resident
from .hardware.registry import DEFAULT_DEVICE
from .operators.moe.partition import LocalMoEWorkload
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
        if len(value) > 128 or "indices" in value or "selected_ids" in value or "page_table" in value:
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

    def _lookup(self, key):
        hit = self._cache.get(key)
        if hit is not None:
            self._hits += 1
            self._cache.move_to_end(key)
        return hit

    def _predict(self, q, uniform=None, *, scalar_key=None):
        key = scalar_key
        if self._limit and key is None:
            try:
                key = (q.kind, q.precision, q.boundary, q.device_scope, uniform, _key(q.workload))
            except _Uncached:
                pass
            if (hit := self._lookup(key)) is not None:
                return hit
        self._misses += 1
        if uniform is not None and not (
            q.workload.get("execution") == "vllm_worker"
            and q.workload["family"] in ("dense", "mla", "msa", "dsa")
        ):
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
        if family == "deepseek_v4" and "compress_ratio" in w:
            ratio = integer(w.pop("compress_ratio"), 0)
            variant = {0: "swa", 4: "csa", 128: "hca"}.get(ratio)
            if variant is None or w.setdefault("variant", variant) != variant:
                raise Unsupported("invalid V4 compression variant")
        if family == "deepseek_v41" and boundary == "module":
            w.setdefault("mode", "full" if w.get("compress_ratio") else "swa")
        if family in ("gdn", "kda") and phase == "speculative" and q_len is not None:
            w.setdefault("draft_tokens", integer(q_len) - 1)
        if family in ("dense", "mla", "msa") or boundary in ("module", "swa_replay"):
            w.setdefault("execution", "vllm_worker")
        if family == "dsa":
            # Preserve the compiled BF16 core where a prepared page table
            # or captured uniform first-prompt geometry is available.
            prepared = (
                phase == "prefill"
                and boundary == "core"
                and not any(key in options for key in ("topk", "indices", "kv_dtype", "strategy", "tp"))
                and options.get("q_heads", 128) == 128
            )
            if prepared:
                if requests is None:
                    batch, tokens = integer(batch_size), integer(q_len)
                else:
                    if (
                        not isinstance(requests, list)
                        or not requests
                        or not all(isinstance(r, dict) for r in requests)
                    ):
                        raise ValueError("nonempty request list required")
                    batch, tokens = len(requests), integer(requests[0].get("query_tokens"))
                    prepared = all(r.get("query_tokens") == tokens and "pages" not in r for r in requests)
                prepared = (
                    prepared
                    and batch <= 128
                    and batch * tokens <= 8192
                    and not 1024 < tokens <= 2048
                    and tokens != 4096
                )
            if not prepared:
                w.setdefault("execution", "vllm_worker")
        uniform = None
        if requests is None:
            uniform = integer(batch_size), integer(q_len), integer(past_len, 0)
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
        tp=1,
        rank=0,
        histogram=None,
        distribution=None,
        **options,
    ):
        """Return seconds for one rank. ArchSim selects kernels from the shape.

        Supply local expert counts or distribution="balanced". Explicit
        execution options are for reproducing a measured protocol.
        """
        key = None
        if (
            self._limit
            and not options
            and histogram is None
            and distribution == "balanced"
            and type(dtype) is str
        ):
            # Check exact types before lookup so True / 1.0 cannot reuse an integer hit.
            dims = (num_tokens, hidden_size, intermediate_size, global_num_experts, topk, ep, tp, rank)
            if all(type(x) is int for x in dims):
                key = ("moe.balanced", dtype, *dims)
                if (hit := self._lookup(key)) is not None:
                    return hit
        local = LocalMoEWorkload.shard(
            global_num_experts, hidden_size, intermediate_size, dtype, tp, ep, rank
        )
        return self._moe(local, num_tokens, topk, histogram, distribution, options, key)

    def moe_local(
        self,
        *,
        num_tokens,
        hidden_size,
        intermediate_size,
        global_num_experts,
        local_num_experts,
        topk,
        dtype,
        expert_offset=0,
        histogram=None,
        distribution=None,
        expert_ids=None,
        **options,
    ):
        """Predict seconds from an already partitioned, contiguous expert range.

        Local dimensions are logical (before backend alignment). No TP division.
        """
        if expert_ids is not None:
            ids = tuple(integer(x, 0) for x in expert_ids)
            if (
                len(ids) != integer(local_num_experts)
                or len(set(ids)) != len(ids)
                or max(ids) >= integer(global_num_experts)
            ):
                raise ValueError("invalid expert mapping")
            if ids != tuple(range(ids[0], ids[0] + len(ids))):
                raise Unsupported("TRTLLM requires contiguous expert IDs, remap before dispatch")
            if expert_offset not in (0, ids[0]):
                raise ValueError("conflicting expert_offset")
            expert_offset = ids[0]
        local = LocalMoEWorkload(
            global_num_experts, local_num_experts, expert_offset, hidden_size, intermediate_size, dtype
        )
        return self._moe(local, num_tokens, topk, histogram, distribution, options)

    def _moe(self, local, t, k, histogram, distribution, options, key=None):
        if {"signature", "kernel_names"} & options.keys():
            raise ValueError("use latency(spec) or predict() for explicit MoE kernel selection")
        if {
            "expert_offset",
            "histograms",
            "ep",
            "tp",
            "rank",
            "num_experts",
            "inter_size",
        } & options.keys():
            raise ValueError("ambiguous local workload")
        if histogram is not None and distribution is not None:
            raise ValueError("histogram and distribution are mutually exclusive")
        if histogram is None and distribution != "balanced":
            raise MissingEvidence("provide a local histogram or explicitly request balanced routing")
        if integer(k) > local.global_experts:
            raise ValueError("topk exceeds global experts")
        h, i = local.physical()
        dt = local.dtype
        w = dict(
            num_tokens=t,
            hidden_size=h,
            inter_size=i,
            num_experts=local.local_experts,
            global_num_experts=local.global_experts,
            expert_offset=local.offset,
            topk=k,
            **options,
        )
        if histogram is not None:
            w["histogram"] = list(histogram)
        else:
            w["distribution"] = distribution
        catalog = self._runtime.catalog
        boundary = catalog.production.BOUNDARY
        if dt != "bf16":
            if dt not in catalog.experts.DTYPES:
                raise Unsupported("unknown MoE precision")
            implementation = options.get("implementation")
            if dt == "nvfp4" and local.local_experts < local.global_experts and implementation is None:
                implementation = "modular"
            boundary = catalog.experts.production_boundary(dt, implementation)
        return self._predict(ProblemSpec("moe", w, boundary, precision=dt), scalar_key=key)
