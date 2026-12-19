#pragma once
#include "../stage.hpp"

inline Steps Stage::matrix(Tile x, double now) {
    int depth = int(q("depth"));
    int count = (k + 63) / 64;
    if (name == "grouped") {
        now = phase("visitor", now, q("visitor"));
        co_yield now;
    }
    const double issue = q("issue"), wait = q("wait"), latency = q("ready");
    array<double, 3> slots{};
    auto copy = [&](int i, double t) {
        Bytes width = 32 * ((min<Bytes>(64, k - 64 * i) + 15) / 16);
        Service::Request req(rt, t);
        req.add({label, "a", x.e, x.r, i, activation}, x.m * width);
        req.add({label, "b", x.w, x.c, i, weight}, x.n * width);
        auto [deadline, miss] = req.finish();
        if (depth == 2)
            deadline = max(deadline, rt.bus("ingress", t, req.n));
        double delay = latency + q("miss") * miss;
        if (i >= depth) {
            if (name == "grouped")
                delay -= issue;
            else
                delay =
                    miss ? q("refill") : min(latency - issue, (depth - 1) * (p("tc_ns") + wait + issue));
        }
        slots.at(i % depth) = span("tma", t, max(deadline, t + rt.scaled("copy", max(0., delay))));
    };
    for (int i = 0; i < min(count, depth); ++i)
        copy(i, now);
    for (int i = 0; i < count; ++i) {
        double start = max(now, slots.at(i % depth));
        if (start > now)
            span("copy_wait", now, start);
        now = phase("tensor", start, p("tc_ns"));
        now = phase("commit", now, wait);
        if (i + depth < count) {
            now = phase("copy", now, issue);
            co_yield now;
            copy(i + depth, now);
        }
    }
    now = phase("tmem", now, q("readout"));
    co_yield now;
    auto n = x.m * x.n * 2;
    double end = rt.store(now, {label, "out", x.e, x.r, x.c}, n, 4 * n);
    end = max(end, now + rt.scaled("l2", n / p("write_bytes_ns")));
    double duration = p("masked_store") + (p("scalar_store") - p("masked_store")) * n / 16384;
    co_return max(end, phase("scalar", now, duration));
}

inline Steps Stage::production(Tile x, double t) {
    bool linear = name == "nvjet", gate = name == "gate";
    Service::Request req(rt, t);
    if (label == "w2") {
        for (int i = 0; i < k / (128 * width); ++i)
            req.add({"fused", "x", x.e, x.r, i}, x.m * 256 * width);
    } else
        req.add({label, "a", x.e, x.r, 0, activation}, x.m * 2 * k);
    req.add({label, "b", x.e, x.c, 0, weight}, x.n * 2 * k * (gate ? 2 : 1));
    auto [ready, miss] = req.finish();
    int count = (k + (linear ? 63 : 127)) / (linear ? 64 : 128);
    double delay = p("ready_ns") + miss * p("miss_ns"), end;
    if (linear) {
        double latency = rt.scaled("copy", delay);
        double interval = rt.scaled("copy", double((x.m + x.n) * k) / count / p("packet_bytes_ns"));
        double burst = q("burst"), mma = q("mma");
        span("copy", t, t + latency);
        auto signature = make_pair(latency, interval);
        if (count > 16)
            ++rt.stream_calls;
        if (count > 16 && streams.contains(signature)) {
            end = streams.at(signature);
            ++rt.stream_reuses;
        } else if (count > 16 && latency <= 5 * min(burst, mma)) {
            double initial = latency + 5 * max(interval, burst) + burst;
            end = max(max(initial, latency + 6 * interval) + (count - 6) * mma,
                      latency + (count - 1) * interval + mma);
        } else {
            array<double, 6> slots{};
            end = 0;
            for (int j = 0; j < count; ++j) {
                double start = max(max(j * interval, slots[j % 6]) + latency, end);
                end = start + (j < 6 ? burst : mma);
                slots[j % 6] = end;
                if (count <= 16)
                    span("tensor", t + start, t + end);
            }
        }
        if (count > 16)
            streams.emplace(signature, end);
        end += t;
        if (count > 16)
            span("tensor", end - 6 * burst - (count - 6) * mma, end);
        double stall = (1 - p("dual_overlap")) * max(0, count - 6) * min(interval, mma);
        double done = max(end + stall, ready + (count <= 6 ? burst : mma));
        if (done > end)
            span("handoff", end, done);
        end = done;
    } else {
        double start = phase("copy", t, delay);
        int depth = static_cast<int>(q("depth"));
        ready = max(ready, t + ((count + depth - 1) / depth) * (start - t));
        end = max(ready, phase("tensor", start,
                               2. * q("height") * 128 * (gate ? 2 : 1) * count * 128 / p("tensor_flops_ns")));
    }
    co_yield end;
    Bytes size = 2 * x.m * x.n;
    auto bus = rt.store(end, {gate ? "fused" : label, "x", x.e, x.r, x.c}, size, size);
    if (!linear)
        co_return bus;
    drain = max(drain, bus);
    double handoff = phase("tmem", end, p("linear_store"));
    co_return max(handoff, phase("writeout", end, x.m * x.n / p("store_bytes_ns")));
}
