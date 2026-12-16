from dataclasses import replace

from conftest import claim, dev, group, plan, service

from arch_sim import execute
from arch_sim.core.plan import EventRef, EventSpec, ResourceRef
from arch_sim.hardware import Domain


def test_dynamic_arrival_no_stale_completion(hw):
    p = plan(
        service("read", qty=8192),
        EventSpec("wait", "delay", delay_ns=1000),
        service("other", qty=2048, deps=("wait",)),
    )
    r = execute(p, device=hw, trace="full")
    assert r["event_count"] == 3 and r["makespan_us"] == 5
    assert sorted(e["complete_ns"] for e in r["timeline"]) == [1000, 3000, 5000]
    assert max(len(e.get("rates", [])) for e in r["timeline"]) == 3
    assert r == execute(p, device=hw, trace="full")


def test_dynamic_fifo_changes_rate(hw):
    d = Domain("l2", "byte", "fifo_dynamic", curve=((1, 1), (2, 2)), axis="inflight_requests")
    hw = replace(hw, domains={"device.l2": d})
    p = plan(
        service("read", qty=5000),
        EventSpec("wait", "delay", delay_ns=1000),
        service("other", qty=5000, deps=("wait",)),
    )
    r = execute(p, device=hw, trace="full")
    assert sorted(e["complete_ns"] for e in r["timeline"]) == [1000, 3000, 8000]
    assert r["resources"]["service"]["device.l2"]["queue_wait_ns"] == 2000


def test_weighted_and_capped_share():
    p = plan(service("a", qty=2, issue_limit=0.5), service("b", qty=6, weight=2))
    r = execute(p, device=dev(rate=2), trace="full")
    assert r["makespan_us"] == 0.004
    assert {row["rates"][0][2] for row in r["timeline"]} == {0.5, 1.5}


def test_independent_sm_same_l2(hw):
    def run(affinity):
        g = tuple(
            group(service("c", "mma"), service("mem", qty=2048), key="sm" + str(i), affinity=(sm,))
            for i, sm in enumerate((0, affinity))
        )
        return execute(replace(plan(), workgroups=g), device=hw)

    assert run(0)["makespan_us"] == 8
    assert run(1)["makespan_us"] == 4
    assert run(1)["resources"]["service"]["device.l2"]["busy_ns"] == 2000


def test_capacity_blocks_until_retirement(hw):
    def run(kib):
        caps = (claim("rf", "rf", 32768, "register"), claim("mem", "smem", kib * 1024, "byte"))
        p = plan(EventSpec("x", "delay", delay_ns=10), claims=caps, affinity=(0,))
        return execute(
            replace(p, workgroups=tuple(replace(p.workgroups[0], group_id=str(i)) for i in range(4))),
            device=hw,
        )

    assert run(32)["makespan_us"] == 0.020 and run(64)["makespan_us"] == 0.040
    assert run(32)["resources"]["capacity"]["sm[0].rf"]["peak"] == 65536
    assert all(x["live"] == 0 for x in run(32)["resources"]["capacity"].values())


def test_atomic_cluster_acquisition(hw):
    def job(id, sms, duration):
        return group(
            EventSpec("t", "delay", delay_ns=duration),
            key=id,
            claims=(claim("slot", "cta", 2),),
            kind="cluster",
            width=len(sms),
            affinity=sms,
        )

    r = execute(
        replace(plan(), workgroups=(job("a", (1,), 10), job("b", (0, 1), 10), job("c", (0,), 20))),
        device=hw,
        trace="full",
    )
    assert sorted(e["issue_ns"] for e in r["timeline"]) == [0, 0, 20]
    assert r["makespan_us"] == 0.030


def test_exclusive_compound_blocks_covered_resources(hw):
    p = plan(service("a", "fused", covered_resources=(ResourceRef("l2"),)), service("b", qty=2048))
    assert execute(p, device=hw)["makespan_us"] == 2
    q = plan(service("a", "l2", covered_resources=(ResourceRef("l2"),)))
    assert execute(q, device=hw)["status"] == "invalid"


def test_dual_stage_ring(hw):
    events = []
    for i in range(4):
        events.append(service(f"copy{i}", "copy", deps=() if i < 2 else (f"mma{i - 2}",)))
        after = [EventRef(f"copy{i}", "ready")]
        if i:
            after.append(f"mma{i - 1}")
        events.append(service(f"mma{i}", "mma", deps=after))
    r = execute(plan(*events), device=hw, trace="full")
    assert r["latency_us"] == 19
    by_id = {v["event_id"].split("/")[-1]: v for v in r["timeline"]}
    assert by_id["copy2"]["issue_ns"] == by_id["mma0"]["complete_ns"] == 7000


def test_no_progress_is_not_a_finite_prediction(hw):
    events = []
    for k in ("a", "b"):
        events.append(EventSpec(k, "claim", claim=claim(k, "slot", 2, "credit", "device", "event")))
    for k in ("a", "b"):
        events.append(EventSpec("free" + k, "release", (EventRef("a"), EventRef("b")), release=k))
    r = execute(plan(*events), device=hw)
    assert r["status"] == "no_progress" and r["latency_us"] is None
    assert "device.slot" in r["wait_graph"]
