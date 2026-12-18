"""Resource perturbations with a fixed workload and frozen B200 calibration."""

import itertools
from copy import deepcopy

import pytest

from arch_sim.core.codec import load
from arch_sim.core.errors import MissingEvidence
from arch_sim.hardware.profile import inspect
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.attention.recipes.sm100.critical import compile_work
from arch_sim.operators.attention.recipes.sm100.families.compile import components
from arch_sim.operators.attention.recipes.sm100.family_runtime import scale
from arch_sim.operators.attention.recipes.sm100.pipeline import Tile, pipeline_rates, supplies
from arch_sim.operators.attention.recipes.sm100.worker import lower
from arch_sim.registry import problem
from arch_sim.transfer.mapping import map_profile, resolve
from harness.validate.routes import path

SOURCE = source_spec()
WORKER = inspect(path("attention/production"))
LAYER = inspect(path("attention/layer"))


def test_shared_rates_and_device_scope():
    src = inspect(path("common/fixed"))
    prod = inspect(path("common/production"))
    assert (
        LAYER["tile_rates"]
        == WORKER["tile_rates"]
        == {k: src["params"][k] for k in ("tc_ns", "alu_ns", "exp2_ns")}
    )
    d = dict(SOURCE, service_ratios={"copy": 0.25, "sfu": 0.5, "l2": 0.75})
    fixed = map_profile(src, d, attention=True)[1]["params"]
    dsa = map_profile(prod, d, attention=True)[1]["params"]
    assert fixed["cp_latency"] == src["params"]["cp_latency"] * 4
    assert fixed["exp2_ns"] == src["params"]["exp2_ns"] * 2
    assert dsa["scores_ns"] == prod["params"]["scores_ns"] / 2
    assert dsa["gather_bytes_ns"] == prod["params"]["gather_bytes_ns"] / 4
    assert dsa["l2_bytes_ns"] == prod["params"]["l2_bytes_ns"] * 0.75
    assert map_profile(src, d)[1]["params"] == src["params"]
    for v in (0, -1, True, float("nan")):
        with pytest.raises(MissingEvidence):
            supplies(WORKER, SOURCE, dict(d, service_ratios={"sfu": v}))


def test_precision_and_per_sm():
    d = resolve("b300_148", True)[0]
    rates = supplies(LAYER, SOURCE, d)
    assert rates["nvfp4"] == pytest.approx(14 / 9)
    assert rates["mxfp8"] == rates["fp8"] == rates["fp8_block"] == 1
    _, env = components(LAYER, "deepseek_v4", SOURCE, d)
    assert env.profiles["projection"]["parameters"]["nvfp4"] == pytest.approx(
        LAYER["projection"]["parameters"]["nvfp4"] * 14 / 9
    )
    tile = Tile(64, 64, 512, 512, 528)
    ref = tile.lanes(pipeline_rates(WORKER), rates, 1, interval=2)
    assert max(ref.values()) == 2
    assert tile.lanes(pipeline_rates(WORKER), rates, 2, interval=2) == pytest.approx(
        {k: t * 2 for k, t in ref.items()}
    )


@pytest.mark.parametrize("batch,mode", [(1, "internal_split_v"), (2, "internal_full_v"), (4, "separate")])
def test_mla_same_issued_work_and_distinct_boundaries(batch, mode):
    q = load("configs/workloads/attention_mla_module_decode.json")
    q["workload"].update(
        kv_dtype="bf16",
        projection_dtype="bf16",
        requests=[{"id": str(i), "past_tokens": 4095 // batch, "query_tokens": 1} for i in range(batch)],
    )
    full = lower(problem(q), WORKER, SOURCE)
    sq = deepcopy(q)
    sq["boundary"] = "core"
    standalone = lower(problem(sq), WORKER, SOURCE)
    assert full.info["core_mode"] == standalone.info["core_mode"] == mode
    assert full.info["launch"] == standalone.info["launch"]
    qty = full.info["launch"]
    w = full.info["core_tile"]
    assert (
        qty["issued_tensor_flops"]
        == (w["qk_flops"] + w["pv_flops"]) * qty["active_ctas"] * qty["max_serial_tiles"]
    )
    assert any(s["kind"] == "core_reduction" for s in full.stages) == (batch >= 3)
    for target in (
        scale(SOURCE, 0.5, "tensor"),
        dict(SOURCE, service_ratios={"copy": 0.5}),
        dict(SOURCE, service_ratios={"sfu": 0.5}),
    ):
        assert lower(problem(sq), WORKER, target).us > standalone.us
        assert lower(problem(q), WORKER, target).us > full.us
    q["workload"]["kv_dtype"] = "fp8"
    fp8 = lower(problem(q), WORKER, SOURCE)
    assert fp8.info["core_tile"]["precision"] == "fp8"
    assert fp8.info["launch"]["unique_kv_bytes"] * 2 == qty["unique_kv_bytes"]
    assert fp8.info["launch"]["output_write_bytes"] == qty["output_write_bytes"]


@pytest.mark.parametrize("key", ["family_v4", "family_split", "family_v41", "family_index1reindex"])
def test_fused_components_respond_without_reusing_mutable_state(key):
    q = load("data/suites/single.json")[key]["problem"]

    def run(device):
        return compile_work(q["workload"], q["boundary"], LAYER, SOURCE, device)[0]

    before = run(SOURCE)
    for axis in ("copy", "tensor"):
        d = scale(SOURCE, 0.5, axis) if axis == "tensor" else dict(SOURCE, service_ratios={axis: 0.5})
        after = run(d)
        assert after["latency_us"] > before["latency_us"]
        assert after["tile_pipelines"].keys() == before["tile_pipelines"].keys()
    assert run(SOURCE)["tile_pipelines"] == before["tile_pipelines"]


def test_gdn_occupancy_dirty_writeback_and_throughput():
    def run(b, cache, d=SOURCE):
        w = {
            "family": "gdn",
            "phase": "decode",
            "cache": cache,
            "requests": [{"id": str(i)} for i in range(b)],
        }
        return compile_work(w, "core", LAYER, SOURCE, d)[0]

    hot = run(32, "hot")
    assert hot["geometry"]["resident_ctas_per_sm"] == 8
    assert hot["traffic"]["dirty_eviction_bytes"] > 0
    assert 0 < run(48, "hot")["traffic"]["state_read_miss_fraction"] < 1
    cold = run(64, "cold")["traffic"]
    assert cold["estimated_hbm_read_bytes"] == 128 << 20
    assert 0 < cold["estimated_hbm_write_bytes"] < 128 << 20
    assert run(64, "rotating")["traffic"]["estimated_hbm_bytes"] == 256 << 20
    slow = run(32, "hot", scale(SOURCE, 0.5, "scalar_l2"))
    assert slow["service_us"]["warp_issue"] == 2 * hot["service_us"]["warp_issue"]


@pytest.mark.parametrize("kv,width", [("bf16", 2), ("fp8", 1)])
def test_paged_pipeline_credit_and_online(kv, width):
    key = f"worker/dense_{kv}/b1/long/after_kv_write"
    q = problem(load("data/suites/single.json")[key]["problem"])
    program = lower(q, WORKER, SOURCE)
    (stage,) = [s for s in program.stages if s["kind"] == "attention"]
    coeff = WORKER["pipeline"][str(stage["ctas"])]
    repeats = program.info["serial_tiles"] - 1
    assert program.info["core_tile"]["copy_bytes"] == 256 * 256 * width
    lanes = stage["lanes"]
    assert max(lanes["qk_pv"], lanes["copy"]) == pytest.approx(
        max(0, coeff["pipe"] * repeats - coeff["credit"])
    )
    assert max(lanes["scalar"], lanes["sfu"]) == pytest.approx(coeff["online"] * repeats)
    pipe = program.info["decode_pipeline"]
    assert pipe["depth"] == repeats + 1
    fill = sum(pipe["latency_us"].values())
    # These two control shapes stream at the memory bottleneck.
    assert stage["us"] == pytest.approx(fill + max(lanes.values()))


def test_replay_independent_evidence():
    from harness.validate.accuracy import read
    from harness.validate.attention_resources import gdn, mla

    panel = read("data/raw/b200/validation/attention_resources.json.gz")
    # Keep the different cards, probe intervention and worker boundary distinct.
    groups, _ = gdn(panel["gdn"])
    assert len(groups) == 16
    assert len(mla(panel["mla"])) == 8
    assert len({(x["batch"], x["cache"]) for x in panel["counters"]}) == 36


@pytest.mark.parametrize("resource", ["hbm", "l2", "copy", "qk_pv", "scalar", "sfu"])
@pytest.mark.parametrize("depth", [1, 2, 5])
def test_decode_pipeline_overlap_and_serialization(resource, depth):
    from arch_sim.isolated import fast
    from arch_sim.operators.attention.recipes.sm100.pipeline import DecodePipeline

    tile = Tile(16, 256, 576, 256, 1152)
    work = {"copy": 0.3, "qk_pv": 0.2, "scalar": 0.1, "sfu": 0.1}
    pipe = DecodePipeline.from_tile(depth, tile, work, 0.5)
    lanes = {
        k: (2.0 if k == resource else 0.05) * (depth if k in ("hbm", "l2") else depth - 1)
        for k in ("hbm", "l2", *work)
    }
    nodes = [("start", 0, ())]
    (last,) = pipe.emit(nodes, "core", 0, lanes)
    ends = fast(nodes)[1]
    first = max(lanes["hbm"], lanes["l2"]) / depth
    expected = first + 0.5 * sum(work.values()) + (depth - 1) * 2
    assert ends[last] == pytest.approx(expected * 1000)
    assert pipe.duration(lanes) == pytest.approx(expected)
    # The combined MMA issue interval is paid once for the two products.
    assert sum(ns for name, ns, _ in nodes if name.endswith(".qk_pv")) == pytest.approx(
        lanes["qk_pv"] * 1000
    )
    ids = {name: i for i, (name, _, _) in enumerate(nodes)}
    for i in range(1, depth):
        now = f"core.tile{i}."
        then = f"core.tile{i - 1}."
        assert ids[then + "qk_pv"] in nodes[ids[now + "qk.issue"]][2]
        assert ids[then + "pv.ready"] in nodes[ids[now + "pv.ready"]][2]
        assert ids[now + "sfu.ready"] in nodes[ids[now + "pv.ready"]][2]


@pytest.mark.parametrize(
    "family,batch,length", [("mla", 1, 4095), ("mla", 2, 4094), ("mla", 4, 2046), ("dense", 8, 4096)]
)
def test_paged_critical_split_and_reduction(family, batch, length):
    from arch_sim import ArchSim, predict
    from arch_sim.hardware import load_device
    from arch_sim.operators.attention.recipes.sm100.runtime import build, graph

    key = f"worker/{'mla_paged' if family == 'mla' else 'dense'}_bf16/b{batch}/long/after_kv_write"
    q = load("data/suites/single.json")[key]["problem"]
    q["workload"]["requests"] = [
        {"id": str(j), "past_tokens": length - 1, "query_tokens": 1} for j in range(batch)
    ]
    plan, prog = build(problem(q), load_device(), WORKER)
    nodes, _ = graph("core", plan.initial_state[0], prog)
    depth = prog.info["decode_pipeline"]["depth"]
    assert sum(tag.endswith(".pv.ready") for tag, _, _ in nodes) == depth
    if family == "mla" and batch >= 3:
        merge = next(parents for tag, _, parents in nodes if tag.endswith(".merge"))
        assert len(merge) == 1 and nodes[merge[0]][0].endswith(".pv.ready")
    ref = predict(q, profile=path("attention/production"), solver="reference")
    assert ref["latency_us"] == pytest.approx(prog.us)
    assert ArchSim().latency(q) * 1e6 == pytest.approx(prog.us)


def test_decode_measurement_replay():
    from harness.validate.accuracy import stats
    from harness.validate.decode import replay

    groups, count = replay()
    assert count > 0
    failed = set()
    for label, pairs in groups.items():
        p50, p90 = stats(pairs)
        if p50 >= 15 or p90 >= 30:
            failed.add(label)
    # Keep the reported miss visible. A fixed model should also pass.
    assert failed <= {"GQA.bf16.write.after_kv_write"}
    assert len(groups) == 14


@pytest.mark.parametrize("family,packets", [("gdn", 1), ("kda", 4)])
def test_state_wave_resources_and_publication(family, packets):
    from arch_sim import ArchSim, predict
    from harness.validate.attention_resources import requests

    w = {"family": family, "phase": "decode", "execution": "vllm_worker", "requests": requests(17, 1, 64)}
    core, nodes = compile_work(w, "core", LAYER, SOURCE, SOURCE)
    module, layer = compile_work(w, "module", LAYER, SOURCE, SOURCE)
    assert core["latency_us"] == module["core"]["latency_us"]
    assert [key for key, _, _ in nodes] == [
        key.removeprefix("0.core.") for key, _, _ in layer if key.startswith("0.core.")
    ]
    pipe = core["tile_pipelines"]["recurrent"]
    assert pipe["packets_per_cta"] == packets
    assert pipe["buffer_depth"] == min(2, packets)
    g = core["geometry"]
    assert g["waves"] > 1 and g["graph_batch"] == 24
    assert g["issued_heads"] == (24 * 96 if family == "kda" else 17 * 32)
    assert g["unique_heads"] == (18 * 96 if family == "kda" else 17 * 32)
    spans = {s["stage"]: s for s in core["trace"]}
    assert spans["publish"]["start_us"] == pytest.approx(core["latency_us"])
    for tier in ("l2", "hbm"):
        total = core["traffic"][f"estimated_{tier}_bytes"]
        for op in ("read", "write"):
            fraction = core["traffic"][f"estimated_{tier}_{op}_bytes"] / total
            assert sum(ns for key, ns, _ in nodes if key.endswith(tier + "_" + op)) / 1000 == pytest.approx(
                core["service_us"][tier] * fraction
            )
    for i in range(g["waves"]):
        prefix = f"wave{i}."
        for j in range(packets):
            key = prefix + f"packet{j}."
            stages = [
                "hbm_read",
                "l2_read",
                "registers",
                "decay",
                "matvec",
                "residual",
                "rank_one",
                "readout",
            ]
            chain = [spans[key + s] for s in stages]
            assert all(a["end_us"] <= b["start_us"] for a, b in itertools.pairwise(chain))
            assert key + "rank_one" in spans[key + "l2_write"]["deps"]
            assert key + "hbm_write" in spans[prefix + "done"]["deps"]
            if j >= 2:
                assert prefix + f"packet{j - 2}.registers" in spans[key + "hbm_read"]["deps"]
    for boundary in ("core", "module"):
        q = {"kind": "attention", "precision": "bf16", "boundary": boundary, "workload": w}
        fast = predict(q, profile=path("attention/layer"), solver="exact_fast")
        ref = predict(q, profile=path("attention/layer"), solver="reference")
        assert fast["latency_us"] == pytest.approx(ref["latency_us"])
        assert ArchSim().latency(q) * 1e6 == pytest.approx(ref["latency_us"])
        assert fast["state_delta"] == ref["state_delta"]
        assert all(v["recurrent"] == 65 for v in ref["versions"].values())


def test_state_capacity_and_target_resources():
    from harness.validate.state_decode import simulate

    result = simulate(LAYER, "kda", 14, "hot")
    flow = result["traffic"]
    assert (
        0
        < flow["estimated_hbm_read_bytes"]
        < flow["estimated_hbm_write_bytes"]
        < flow["state_footprint_bytes"]
    )
    for factor in (0.5, 2):
        d = dict(SOURCE, l2_capacity_bytes=int(factor * SOURCE["l2_capacity_bytes"]))
        other = simulate(LAYER, "kda", 14, "hot", target=d)
        assert other["traffic"]["state_read_miss_fraction"] == int(factor < 1)
    for family in ("gdn", "kda"):
        base = simulate(LAYER, family, 32, "worker")
        slow = simulate(LAYER, family, 32, "worker", target=scale(SOURCE, 0.5, "hbm"))
        assert slow["service_us"]["hbm"] > base["service_us"]["hbm"]
        assert slow["latency_us"] > base["latency_us"]
        small = simulate(LAYER, family, 32, "worker", target=dict(SOURCE, num_sms=74))
        assert small["geometry"]["waves"] > base["geometry"]["waves"]


def test_state_decode_measurements():
    from harness.validate.accuracy import read, stats
    from harness.validate.state_decode import eviction, recurrent

    data = read("data/raw/b200/validation/state_decode.json.gz")
    groups, _ = recurrent(data, LAYER)
    assert len(groups) == 12
    for k, rows in groups.items():
        p50, p90 = stats(rows)
        assert p50 < 15 and p90 < 30, k
    workers, effects, controls = eviction(data["gqa"])
    assert [len(group) for group in workers.values()] == [24, 24]
    assert len(effects) == 6 and len(controls) == 12
