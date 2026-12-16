#pragma once
#include "../stage.hpp"

inline Steps Stage::dense(Tile x, double now) {
    bool decode = name == "decode";
    int count = x.c, bk = int(q("bk")), copies = 0;
    double mma = q("mma"), sync = q("sync"), lat = q("latency");
    // K/V credits are released at the same QK and PV suspension points as in Dense.
    array<double, 8> keys{}, values{};
    auto refill = [&](double t) {
        if (copies >= 2 * count)
            return;
        int j = copies++;
        bool key = decode ? (j == 0 || (j % 2 && j < 2 * count - 1)) : j % 2 == 0;
        int i = decode ? (key ? (j + 1) / 2 : (j == 2 * count - 1 ? count - 1 : j / 2 - 1)) : j / 2;
        Bytes head = decode ? x.w : x.w / int(q("group"));
        auto [end, miss] =
            rt.read(t, {key ? "K" : "V", "", x.e, head, i}, 256 * min<Bytes>(bk, x.n - i * bk));
        double finish = max(end, t + rt.scaled("copy", lat + q("cold") * miss));
        (key ? keys : values)[i % 8] = span(decode ? "cp_async" : "tma", t, finish);
    };
    for (int i = 0; i < (decode ? 8 : 3); ++i)
        refill(now);
    Bytes total = x.m * int(q("ratio")) * 256;
    auto [end, miss] = rt.read(now, {"Q", "", x.e, x.w, x.r}, total);
    if (miss)
        coefficients["used_first"] = 1;
    end = max(end, now + rt.scaled("copy", lat + (miss ? q("first_miss") : 0)));
    span("q_ready", now, end);
    double skew = q("skew") * max(0., 2 * (double(active) / sms) - 1);
    now = max(now, end);
    double softmax = now;
    array<double, 2> scores{};
    for (int i = 0; i <= count; ++i) {
        if (i < count) {
            double start = max({now, keys[i % 8], scores[i % 2]});
            if (start > now)
                span("qk_wait", now, start);
            now = phase("tensor", start, mma);
            co_yield now;
            refill(now);
            double z = phase("tmem", max(softmax, now), q("barrier"));
            z = phase("alu", z, q("alu"));
            z = phase("sfu", z, q("exp"));
            z = phase("reduction", z, q("reduce"));
            z = phase("copy", z, q("pressure") * (double(active) / sms));
            if (!i && skew)
                z = phase("reduction", z, skew);
            scores[i % 2] = softmax = phase("tmem", z, sync);
        }
        if (i) {
            int j = i - 1;
            double start = max({now, scores[j % 2], values[j % 8]});
            if (start > now)
                span("pv_wait", now, start);
            now = phase("commit", phase("tensor", start, mma), sync);
            co_yield now;
            scores[j % 2] = now;
            refill(now);
        }
    }
    double write = rt.store(now, {"out", "", x.e, x.w, x.r}, total, total);
    co_return max(write, now + rt.scaled("l2", total / p("write_bytes_ns")));
}

inline Steps Stage::sparse(Tile x, double t) {
    const double ratio = 576. / 1088, shell = p("sparse_shell"), gather = p("gather_bytes_ns"),
                 tile = p("sparse_tile");
    auto [query, miss] = rt.read(t, {"query", "a", x.e}, 128 * 1152);
    double first = 1152 * 128 / min(gather, rt.rate.at("l2") / (sms / 2));
    double exposed = max(0., p("sparse_fill") - first - tile);
    query = max(query, phase("copy", t, p("ready_ns") + miss * p("miss_ns")));
    double now = phase("tmem", query, ratio * shell + exposed);
    co_yield now;
    double last = now, next = 0;
    array<double, 2> scores{}, values{};
    int count = (x.m + 127) / 128;
    for (int i = 0; i <= count; ++i) {
        if (i < count) {
            int size = min<Bytes>(128, x.m - 128 * i);
            auto ids = x.ids + 128 * i;
            Service::Request idx(rt, now);
            for (int j = 0; j < 2; ++j)
                idx.add({"mapped", "a", x.e, i}, 512);
            double indices = max(idx.finish().first, phase("copy", now, p("ready_ns")));
            co_yield indices;
            auto fetch = [&](int width) {
                Service::Request req(rt, indices);
                for (int j = 0; j < size; ++j)
                    req.add({"latent", "kv", ids[j]}, width);
                return req.finish().first;
            };
            double kt = fetch(1152), vt = fetch(1024);
            int gaps = 0;
            for (int j = 0; j < size; j += 32)
                for (int v = j + 1; v < min(size, j + 32); ++v)
                    if (ids[v] - ids[v - 1] != 1) {
                        ++gaps;
                        break;
                    }
            double scattered = double(gaps) / ((size + 31) / 32);
            kt = max(kt, indices + 1152 * size / gather * (1 + scattered * p("layout_extra")));
            values[i % 2] = max(vt, indices + 1024 * size / gather);
            span("gather_k", indices, kt);
            span("gather_v", indices, values[i % 2]);
            double start = max(kt, last);
            last = phase("tensor", start, ratio * tile);
            scores[i % 2] = phase("sfu", last, 128 * 128 / p("scores_ns"));
            next = start + (last - start) * 192 / 576;
        }
        if (i) {
            int j = (i - 1) % 2;
            double begin = max({last, values[j], scores[j]});
            last = phase("tensor", begin, (1 - ratio) * tile);
            next = max(next, begin);
        }
        if (i < count) {
            now = next;
            co_yield now;
        }
    }
    double finish = phase("tmem", last, (1 - ratio) * shell);
    co_yield finish;
    co_return rt.store(finish, {"out", "x", x.e}, 128 * 1032, 128 * 1032);
}
