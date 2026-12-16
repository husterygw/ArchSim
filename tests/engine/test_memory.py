from dataclasses import replace

import pytest
from conftest import dev, plan, service

from arch_sim import Invocation, Session
from arch_sim.core.plan import AccessDemand, EventRef, EventSpec, TensorDesc, TensorRef
from arch_sim.hardware import Domain
from arch_sim.memory.cache import RegionCache


def session(capacity=64):
    hw = dev(rate=4)
    return Session(
        replace(
            hw,
            l2_bytes=capacity,
            domains={**hw.domains, "device.hbm": Domain("hbm", "byte", "processor_share", 1)},
        )
    )


def access(
    addr="W",
    mode="read",
    lo=0,
    n=32,
    *,
    generation=0,
    version=0,
    alias="x",
    policy="c1",
    rule="aligned",
    offset=0,
    spans=None,
):
    ref = TensorRef(alias, addr, generation, version)
    a = AccessDemand(ref, spans or ((lo, n),), mode, "l2", alias, rule, policy)
    return replace(
        plan(EventSpec("op", "access", access=a)),
        tensors=(TensorDesc(ref, (128,), (128,), 256, view_offset_bytes=offset),),
    )


def run(s, *plans, serial=False):
    tensors = []
    events = []
    for i, p in enumerate(plans):
        e = p.workgroups[0].program.events[0]
        if e.access:
            desc = p.tensors[0]
            ref = replace(desc.ref, tensor_id="tensor" + str(i))
            tensors.append(replace(desc, ref=ref))
            e = replace(e, access=replace(e.access, tensor=ref))
        events.append(
            replace(e, event_id=str(i), predecessors=(EventRef(str(i - 1)),) if serial and i else ())
        )
    p = plans[0] if len(plans) == 1 else replace(plan(*events), tensors=tuple(tensors))
    r = s.run([Invocation("call", p)], trace="full")
    assert r["status"] == "estimated", r
    return r


def test_same_allocation_merges_and_different_generation_does_not():
    a = access()
    r = run(session(), a, access(alias="y", version=2))
    t = r["traffic"]
    assert (t["requested_bytes"], t["unique_bytes"], t["dram_fill_bytes"], t["l2_read_bytes"]) == (
        64,
        32,
        32,
        64,
    )
    assert (t["cache_hits"], t["pending_merges"], t["cache_misses"]) == (0, 1, 1)
    assert r["resources"]["service"]["device.hbm"]["served"] == 32
    assert [x["finish_ns"] for x in r["invocations"].values()] == [32]
    for other in (access("Z"), access(generation=1)):
        r = run(session(), a, other)
        assert r["traffic"]["dram_fill_bytes"] == 64 and r["makespan_us"] == 0.064


def test_partial_overlap_transactions_and_prefetch():
    r = run(session(128), access(n=64, mode="prefetch"), access(offset=32, n=64))
    t = r["traffic"]
    assert (t["pending_merges"], t["unique_bytes"], t["dram_fill_bytes"]) == (1, 96, 96)
    t = run(session(), access(spans=((3, 12), (12, 22))))["traffic"]
    assert (t["requested_bytes"], t["unique_bytes"], t["transaction_bytes"]) == (34, 31, 64)
    assert run(session(), access(lo=15, n=2, rule="exact"))["traffic"]["l2_read_bytes"] == 2


def test_fill_is_not_a_hit_before_completion():
    s = session()
    r = run(s, access(), access())
    assert r["traffic"]["cache_hits"] == 0 and r["traffic"]["pending_merges"] == 1
    assert run(s, access())["traffic"]["cache_hits"] == 1


@pytest.mark.parametrize("order,misses", [("AABB", 2), ("ABAB", 4)])
def test_one_panel_order(order, misses):
    r = run(session(32), *(access(i) for i in order), serial=True)
    assert r["traffic"]["cache_misses"] == misses
    assert r["traffic"]["dram_fill_bytes"] == misses * 32


def test_stateful_dirty_cache():
    s = session(32)
    write = access(mode="write")
    t = run(s, write, write, serial=True)["traffic"]
    assert (t["dram_fill_bytes"], t["dirty_bytes"], t["dirty_added_bytes"]) == (0, 32, 32)
    t = run(s, access())["traffic"]
    assert t["cache_hits"] == 1
    r = run(s, access("other"))
    assert r["traffic"]["dram_writeback_bytes"] == 32 and r["traffic"]["dirty_bytes"] == 0
    assert r["resources"]["service"]["device.hbm"]["served"] == 64
    assert r["latency_us"] == 0.064
    assert run(s, access(mode="write", n=8))["traffic"]["dram_fill_bytes"] == 32


def test_partial_dirty_eviction_and_read_after_write():
    s = session(64)
    r = run(s, access(mode="write", n=64), access(), serial=True)
    assert r["invocations"]["call"]["finish_ns"] == 24
    assert run(s, access("other"))["traffic"]["dram_writeback_bytes"] == 32
    assert run(s, access())["traffic"]["cache_hits"] == 1
    assert run(s, access(lo=32))["traffic"]["cache_misses"] == 1


def test_cache_state_and_rollback_are_independent():
    s = session()
    ref = TensorRef("x", "W", 0, 1)
    p = access(mode="write")
    a = p.workgroups[0].program.events[0]
    p = replace(
        plan(
            a,
            EventSpec("p", "publish", (EventRef("op"),), state=ref),
            EventSpec("r", "rollback", (EventRef("p"),), state=ref),
        ),
        tensors=p.tensors,
    )
    run(s, p)
    assert not s.state
    assert run(s, access())["traffic"]["cache_hits"] == 1
    s.reset_cache()
    cold = run(s, access())
    hot = run(s, access())
    assert cold["run_hash"] != hot["run_hash"] and hot["latency_us"] < cold["latency_us"]


def test_streaming_and_oversize_do_not_evict():
    s = session(32)
    run(s, access())
    assert run(s, access("B", policy="streaming"))["traffic"]["bypass_bytes"] == 32
    assert run(s, access("B", n=64))["traffic"]["bypass_bytes"] == 64
    assert run(s, access())["traffic"]["cache_hits"] == 1
    assert run(s, access("B", mode="write", n=64))["traffic"]["direct_store_bytes"] == 64


def test_c1_requires_evidence_and_legal_granules():
    with pytest.raises(ValueError):
        RegionCache(128, 33)
    assert Session(dev()).run([Invocation("a", access())])["status"] == "missing_evidence"
    assert session().run([Invocation("a", access(mode="atomic"))])["status"] == "missing_evidence"
    assert run(session(), plan(service("direct", qty=32)), access())["latency_us"] == 0.032


def test_streaming_partial_write_waits_for_old_data():
    s = session(32)
    r = run(s, access(mode="write", n=2, policy="streaming"))
    phases = {c["action"]: c for c in r["timeline"][0]["transactions"]}
    assert phases["store"]["issue_ns"] >= phases["fill"]["complete_ns"]
    assert r["traffic"]["resident_bytes"] == 0


def test_failure_does_not_commit_cache():
    s = session()
    invalid = plan(EventSpec("a", "read", state=TensorRef("kv", "kv", 0, 2)))
    p = access()
    combined = replace(
        plan(
            p.workgroups[0].program.events[0],
            replace(invalid.workgroups[0].program.events[0], predecessors=(EventRef("op"),)),
        ),
        tensors=p.tensors,
    )
    assert s.run([Invocation("a", combined)])["status"] == "invalid"
    assert run(s, access())["traffic"]["cache_misses"] == 1


def test_same_sector_alias_and_new_allocations_randomized():
    from collections import OrderedDict
    from random import Random

    rng = Random(74)
    expected = OrderedDict()
    s = session(128)
    for _ in range(100):
        addr = rng.choice(["a", "b"])
        line = rng.randrange(8)
        write = rng.choice([True, False])
        key = (addr, line)
        old = expected.pop(key, None)
        expected[key] = write or bool(old)
        dirty = len(expected) > 4 and expected.popitem(last=False)[1]
        r = run(s, access(addr, "write" if write else "read", lo=line * 32))["traffic"]
        assert r["dram_fill_bytes"] == 32 * (old is None and not write)
        assert r["dram_writeback_bytes"] == 32 * dirty
        assert r["dirty_bytes"] == 32 * sum(expected.values())
