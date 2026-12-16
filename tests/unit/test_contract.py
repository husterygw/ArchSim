from dataclasses import replace

import pytest
from conftest import claim, dev, plan, service

from arch_sim import ExecutionPlan, Invocation, Session, execute, load_device
from arch_sim.core.codec import digest, encode
from arch_sim.core.plan import AccessDemand, EventRef, EventSpec, TensorDesc, TensorRef
from arch_sim.core.validate import validate
from arch_sim.hardware import Domain


def test_roundtrip_and_corruption():
    p = plan(service("a", qty=8), EventSpec("b", "join", (EventRef("a", "ready"),)))
    import json

    data = json.loads(encode(p.export()))
    assert ExecutionPlan.parse(data) == p
    data["workgroups"][0]["program"]["events"][0]["service"]["quantity"] += 1
    with pytest.raises(ValueError, match="hash"):
        ExecutionPlan.parse(data)
    assert digest({"a": 3, "b": 2}) == digest({"b": 2, "a": 3})
    with pytest.raises(ValueError):
        digest({"x": float("nan")})


@pytest.mark.parametrize(
    "events",
    [
        (service("a"), service("a")),
        (service("a", deps=["b"]), service("b", deps=["a"])),
        (service("a", deps=[EventRef("b", "issued")]),),
        (service("a", qty=-1),),
        (service("a", deps=[EventRef("b", "unknown")]), service("b")),
        (replace(service("a"), delay_ns=1),),
        (replace(service("a"), service=replace(service("a").service, unit="us")),),
        (EventSpec("r", "release", release="missing"),),
        (EventSpec("a", "claim", claim=claim("a", "cta", 1, lifetime="event")),),
        (EventSpec("x", "delay", delay_ns=-1),),
    ],
)
def test_illegal_plans(events):
    with pytest.raises(ValueError):
        validate(plan(*events))


def test_scope_and_rate_validation(hw):
    bad = replace(service("a"), service=replace(service("a").service, unit="instruction"))
    assert execute(plan(bad), device=hw)["status"] == "invalid"
    with pytest.raises(ValueError, match="axis"):
        replace(
            hw,
            domains={
                "device.link": Domain("link", "byte", "fifo_dynamic", curve=((1, 3),), axis="probe_blocks")
            },
        )
    with pytest.raises(ValueError):
        replace(hw, sm_count=0)
    assert execute(plan(service("x")), device=load_device())["status"] == "missing_evidence"


def test_alias_and_generation(hw):
    def run(generation):
        a = TensorRef("a", "storage")
        b = TensorRef("b", "storage", generation, 3)

        def access(t):
            return EventSpec(
                t.tensor_id, "access", access=AccessDemand(t, ((0, 64),), "read", "l2", "buffer")
            )

        p = replace(
            plan(access(a), access(b)),
            tensors=(
                TensorDesc(a, (32,), (32,), 64),
                TensorDesc(b, (32,), (32,), 64, view_offset_bytes=16),
            ),
        )
        return execute(p, device=hw)["traffic"]

    assert run(0)["unique_bytes"] == 80 and run(1)["unique_bytes"] == 128
    assert run(0)["requested_bytes"] == run(0)["served_bytes"] == 128 and run(0)["dram_fill_bytes"] is None


def test_memory_policy_requires_explicit_evidence(hw):
    t = TensorRef("q", "buf")
    a = AccessDemand(t, ((0, 32),), "read", "l2", "consumer", cache_policy="hot")

    def run(d):
        return execute(
            replace(plan(EventSpec("a", "access", access=d)), tensors=(TensorDesc(t, (16,), (16,), 32),)),
            device=hw,
        )["status"]

    assert run(a) == "missing_evidence"
    assert run(replace(a, spans=((1, 32),))) == "invalid"


def test_state_versions_and_rollback(hw):
    s = TensorRef("kv", "shared", 0, 1)
    v = replace(s, version=2)

    def write(action):
        return plan(EventSpec("p", "publish", state=v), EventSpec("d", action, (EventRef("p"),), state=v))

    def read(x):
        return plan(EventSpec("r", "read", state=x))

    session = Session(hw, [s])
    assert session.run([Invocation("p", write("rollback"))])["state_delta"]["visible"][0]["version"] == 1
    assert session.run([Invocation("r", read(v))])["status"] == "invalid"
    assert session.run([Invocation("w", write("commit"))])["status"] == "estimated"
    assert session.run([Invocation("x", read(v))])["status"] == "estimated"
    assert session.run([Invocation("r", read(s))])["status"] == "invalid"
    assert session.state == (v,)
    with pytest.raises(ValueError):
        validate(
            plan(EventSpec("p", "publish", state=v), EventSpec("r", "read", (EventRef("p"),), state=v))
        )


def test_phases_and_release(hw):
    p = plan(
        EventSpec("producer", "delay", delay_ns=2, ready_ns=3),
        *(
            EventSpec(phase, "join", (EventRef("producer", phase),))
            for phase in ("completed", "issued", "ready", "released")
        ),
    )
    r = execute(p, device=hw, trace="full")
    by_id = {row["event_id"].split("/")[-1]: row["issue_ns"] for row in r["timeline"]}
    assert by_id == {"producer": 0, "issued": 0, "completed": 2, "released": 2, "ready": 5}


def test_lazy_windows_and_no_trace(hw):
    p = plan(service("a", qty=2048), repeat=4096)
    r = execute(p, device=hw)
    assert r["latency_us"] == 4096 and r["event_count"] == 4096 and r["timeline"] is None
    small = execute(plan(service("a", qty=2048), repeat=2), device=hw, trace="full")
    assert [r["event_id"] for r in small["timeline"]] == ["call/worker/0/a", "call/worker/1/a"]


def test_derived_hashes(hw):
    p = plan(service("a", qty=2048))
    a = execute(p, device=hw)
    b = execute(p, device=dev(rate=1))
    assert a["plan_hash"] == b["plan_hash"] and a["run_hash"] != b["run_hash"]
    assert a["profile_hash"] != b["profile_hash"] and a["latency_us"] != b["latency_us"]
    assert execute(p, device=hw, state=[TensorRef("a", "a")])["run_hash"] != a["run_hash"]
    assert execute(p, device=hw, solver="fast")["status"] == "unsupported"


def test_credits_and_rounded_limits(hw):
    c = claim("buffer", "slot", 2, "credit", "device", "event")
    p = plan(
        EventSpec("claim", "claim", claim=c),
        EventSpec("use", "delay", (EventRef("claim"),), delay_ns=12),
        EventSpec("free", "release", (EventRef("use"),), release="buffer"),
        claims=(claim("smem", "smem", 129, "byte"),),
    )
    r = execute(
        replace(p, workgroups=tuple(replace(p.workgroups[0], group_id=k) for k in ("a", "b"))), device=hw
    )
    assert r["makespan_us"] == 0.024
    assert r["resources"]["capacity"]["sm[0].smem"]["peak"] == 512
    assert r["resources"]["capacity"]["device.slot"]["live"] == 0


def test_buffer_cannot_be_released_before_last_consumer(hw):
    c = claim("buffer", "slot", 1, "credit", "device", "event")
    take = EventSpec("acquire", "claim", claim=c)
    use = replace(service("consume", "mma", deps=["acquire"]), uses=("buffer",))
    early = EventSpec("free", "release", (EventRef("consume", "issued"),), release="buffer")
    assert execute(plan(take, use, early), device=hw)["status"] == "invalid"
    safe = replace(early, predecessors=(EventRef("consume"),))
    assert execute(plan(take, use, safe), device=hw)["latency_us"] == 4


def test_unique_owner_for_logical_span():
    p = plan(replace(service("first"), charge_id="a"), replace(service("second"), charge_id="a"))
    with pytest.raises(ValueError, match="duplicate physical charge"):
        validate(p)
