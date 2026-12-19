"""Shape-to-worker contracts outside the original launch catalogue."""

import pytest

from arch_sim import ArchSim, predict, predict_target
from arch_sim.core.errors import MissingEvidence, Unsupported
from harness.validate.attention_series import busy
from harness.validate.routes import ATT, TARGETS, path

PROFILE = path(ATT)


def problem(family, phase="decode", b=2, t=1, p=4096, boundary="module", **options):
    requests = [{"id": str(j), "query_tokens": t, "past_tokens": p} for j in range(b)]
    return {
        "kind": "attention",
        "boundary": boundary,
        "workload": dict(execution="vllm_worker", family=family, phase=phase, requests=requests, **options),
    }


@pytest.mark.parametrize(
    "q",
    [
        problem("dense", "prefill", 3, 191, 0, "core", head_dim=192),
        problem("dense", "chunk", 8, 65, 2049, "core", window_size=128),
        problem("dense", b=96, boundary="core", q_heads=8, kv_heads=2, head_dim=512),
        problem("mla", tp=4, q_heads=32, projection_dtype="fp8_block"),
        problem("mla", "chunk", 3, 128, 8193, q_heads=64, kv_dtype="fp8"),
        problem("msa", "prefill", 1, 512, 0, projection_dtype="nvfp4"),
        problem("msa", kv_dtype="fp8"),
        problem("msa", projection_dtype="fp8_block"),
        problem("dsa", kv_dtype="fp8"),
        problem("dsa", "prefill", 1, 1536, 0),
    ],
)
def test_worker_replay(q):
    result = predict(q, profile=PROFILE, solver="reference", trace="full", sensitivity=True)
    assert result["status"] == "estimated", result
    assert result["parameter_count"] > 0
    assert result["latency_us"] == pytest.approx(sum(result["service_us"].values()))
    assert result["latency_us"] == pytest.approx(1e6 * ArchSim().latency(q))
    assert all(v["speedup"] >= 1 - 1e-10 for v in result["counterfactuals"].values())
    for target in TARGETS[1:]:
        r = predict_target(q, source_profile=PROFILE, target=target, scenario=True, solver="exact_fast")
        assert r["status"] == "estimated", r
        assert r["latency_us"] == pytest.approx(1e6 * ArchSim(target, scenario=True).latency(q))
        assert r["source_us"] == pytest.approx(result["latency_us"])


def test_m3_fusion_and_publication():
    q = problem("msa")
    r = predict(q, profile=PROFILE, trace="full")
    assert r["geometry"]["backend"] == "M3_TRITON_SPLIT_K"
    assert r["geometry"]["score_grid"] == [2, 256, 1]
    assert r["geometry"]["splits"] == 16
    assert all(t["version"] == 1 for t in r["state_delta"]["visible"])
    assert {t["tensor_id"] for t in r["state_delta"]["visible"]} == {"kv", "index_cache"}
    stages = r["service_us"]
    assert {"kv_update", "index_scores", "block_topk", "core", "sparse_merge"} <= stages.keys()
    assert "k2q_csr" not in stages
    pre = predict(problem("msa", "prefill", 1, 64, 0), profile=PROFILE)
    assert pre["geometry"]["backend"] == "M3_SPARSE_SM100"
    assert "k2q_csr" in pre["service_us"]


def test_decode_and_prefill_dispatch():
    for length, expected in [
        (1024, "FLASHMLA_SPARSE"),
        (1025, "FLASH_ATTN"),
        (2048, "FLASH_ATTN"),
        (2049, "FLASHMLA_SPARSE"),
    ]:
        r = predict(problem("dsa", "prefill", 1, length, 0), profile=PROFILE)
        assert r["geometry"]["backend"] == expected
        assert ("index_scores" in r["service_us"]) == (expected != "FLASH_ATTN")
    for b, n, kernel in [(64, 65536, "cooperative"), (65, 65536, "sampled"), (65, 65535, "filtered")]:
        r = predict(problem("dsa", b=b, p=n - 1, boundary="indexer"), profile=PROFILE)
        assert r["geometry"]["selector"] == kernel


def test_local_heads_strict_and_manual():
    sim = ArchSim()
    w = {
        "family": "dense",
        "phase": "decode",
        "batch_size": 2,
        "q_len": 1,
        "past_len": 4096,
        "q_heads": 16,
        "kv_heads": 4,
    }
    auto = sim.attention(**w, tp=2)
    assert auto == sim.attention(**w, tp=1)
    assert auto == sim.attention(**w, strategy="explicit", kernel="FLASHINFER")
    with pytest.raises(Unsupported):
        sim.attention(**w, strategy="explicit", kernel="FLASH_ATTN")
    with pytest.raises(MissingEvidence):
        sim.attention(**w, strategy="strict")
    with pytest.raises(Unsupported):
        sim.attention(**w, window_size=128, head_dim=96)
    for family, heads in (("gdn", 16), ("kda", 12)):
        a = {
            "family": family,
            "phase": "decode",
            "heads": heads,
            "batch_size": 4,
            "q_len": 1,
            "past_len": 8192,
        }
        assert sim.attention(**a, tp=2) == sim.attention(**a)


def test_indexed_rows():
    sim = ArchSim()
    args = {"family": "msa", "phase": "decode", "batch_size": 1, "q_len": 1, "past_len": 256, "topk": 2}
    assert sim.attention(**args, indices=[[0, 2]]) > 0
    for ids in ([[0, 0]], [[0, 1]], [[1, 3]], [[2]], None):
        with pytest.raises(ValueError):
            sim.attention(**args, indices=ids)
    base = dict(args, family="dsa")
    a = predict(problem("dsa", b=1, p=256, boundary="core", topk=2, indices=[[1, 65]]), profile=PROFILE)
    assert a["geometry"]["selected_pages"] == 2
    assert sim.attention(**base, indices=[[1, 65]]) == pytest.approx(a["latency_us"] * 1e-6)


def test_overlap_not_double_counted():
    assert busy([[0, 5], [3, 4], [4, 1], [10, 2]]) == 9


def test_worker_confirmation():
    from harness.validate.attention_series import measure
    from microbench.recipes.attention.series_evidence import HOLDOUT, LOCAL, read

    seen = set()
    dev, _, _ = measure(read(LOCAL), False, seen)
    confirm, rows, groups = measure(read(HOLDOUT), True, seen)
    assert dev["all"] == 2394
    assert (confirm["all"], confirm["excluded"]) == (2310, 22)
    assert confirm["matched"] == 1920
    assert confirm["correct"] >= 0.85 * confirm["pairs"] > 0
    assert len(groups[True, "合计"]) == 1920
    assert len(groups[False, "合计"]) == 368
    assert sum("图内" in r and "通过" in r for r in rows) >= 29
    assert sum("图内" in r and "MSA " in r and "通过" in r for r in rows) == 8


def test_v4_auto_and_sparse_request_list():
    sim = ArchSim()
    v4 = {
        "family": "deepseek_v4",
        "phase": "decode",
        "boundary": "module",
        "batch_size": 1,
        "q_len": 1,
        "past_len": 4096,
    }
    assert sim.attention(**v4, compress_ratio=4) == sim.attention(**v4, variant="csa")
    for t in (1536, 4096):
        args = {"family": "dsa", "phase": "prefill"}
        req = [{"id": "a", "past_tokens": 0, "query_tokens": t}]
        assert sim.attention(**args, requests=req) == sim.attention(
            **args, batch_size=1, q_len=t, past_len=0
        )
