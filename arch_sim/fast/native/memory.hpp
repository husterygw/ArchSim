#pragma once
#include <algorithm>
#include <array>
#include <deque>
#include <list>
#include <map>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <queue>
#include <string>
#include <unordered_map>

namespace py = pybind11;
using namespace std;
using Bytes = int64_t;

// Intern only the non-numeric dimension (request or weight identity).
// Execution is isolated, so the invocation namespace is implicit.
struct Key {
    string name, kind;
    Bytes a = 0, b = 0, c = 0, bank = 0;
    bool operator==(const Key &) const = default;
};
struct Hash {
    size_t operator()(const Key &k) const {
        size_t h = hash<string>{}(k.name) ^ (hash<string>{}(k.kind) << 1);
        for (auto i : {k.a, k.b, k.c, k.bank})
            h = (h ^ size_t(i)) * 1099511628211ull;
        return h;
    }
};

struct Panel {
    Bytes size;
    list<Key>::iterator pos;
};
struct Fill {
    double end;
    Key key;
    Bytes size;
};
struct Cache {
    Bytes capacity, used = 0, dirty = 0;
    map<string, Bytes> stats;
    list<Key> lru;
    unordered_map<Key, Panel, Hash> resident;
    unordered_map<Key, double, Hash> pending;
    deque<Fill> fills;
    explicit Cache(Bytes capacity) : capacity(capacity) {}
    void touch(Panel &p) {
        lru.splice(lru.end(), lru, p.pos);
    }
    Bytes install(const Key &key, Bytes n, bool write) {
        auto old = resident.find(key);
        if (old != resident.end()) {
            auto size = old->second.size;
            if (abs(size) != n)
                throw py::value_error("alias changes physical panel dimensions");
            if (size < 0) {
                dirty -= n;
                stats["dirty_replaced_bytes"] += n;
            }
            old->second.size = write ? -n : n;
            touch(old->second);
        } else {
            used += n;
            lru.push_back(key);
            resident.emplace(key, Panel{write ? -n : n, prev(lru.end())});
        }
        if (write) {
            dirty += n;
            stats["dirty_created_bytes"] += n;
        }
        Bytes written = 0;
        while (used > capacity) {
            const auto &victim = lru.front();
            auto size = resident.at(victim).size;
            used -= abs(size);
            if (size < 0) {
                written -= size;
                dirty += size;
            }
            resident.erase(victim);
            lru.pop_front();
        }
        stats["dram_writeback_bytes"] += written;
        return written;
    }
    Bytes settle(double t) {
        Bytes wb = 0;
        while (!fills.empty() && fills.front().end <= t) {
            auto &f = fills.front();
            pending.erase(f.key);
            wb += install(f.key, f.size, false);
            fills.pop_front();
        }
        return wb;
    }
    // Equality compares the entire ordered state, without a hash collision risk.
    vector<pair<Key, Bytes>> snapshot() const {
        if (!pending.empty())
            throw runtime_error("pending snapshot");
        vector<pair<Key, Bytes>> out;
        out.reserve(resident.size());
        for (auto &k : lru)
            out.emplace_back(k, resident.at(k).size);
        return out;
    }
};

struct Ledger {
    map<string, double> service, queue;
    map<string, Bytes> volume;
    map<string, map<string, Bytes>> buffers;
    size_t events = 0;
};
struct Service {
    Cache cache;
    py::dict ids;
    map<string, double> rate, speed, tail;
    Ledger log;
    size_t stream_calls = 0, stream_reuses = 0;
    bool breakdown;
    Service(Bytes capacity, map<string, double> rate, map<string, double> speed, bool breakdown)
        : cache(capacity), rate(move(rate)), speed(move(speed)), breakdown(breakdown) {}
    Bytes intern(py::handle x) {
        if (!ids.contains(x))
            ids[x] = py::int_(ids.size());
        return ids[x].cast<Bytes>();
    }
    Key key(py::tuple k, Bytes bank) {
        auto name = k[0].cast<string>();
        if (name == "external")
            return {name, ""};
        if (name == "K" || name == "V" || name == "Q" || (name == "out" && k.size() == 4))
            return {name, "", intern(k[1]), k[2].cast<Bytes>(), k[3].cast<Bytes>(), bank};
        auto kind = k[1].cast<string>();
        Key a{name, kind, 0, 0, 0, bank};
        if (k.size() > 2)
            a.a = (kind == "b" && k.size() == 5) ? intern(k[2]) : k[2].cast<Bytes>();
        if (k.size() > 3)
            a.b = k[3].cast<Bytes>();
        if (k.size() > 4)
            a.c = k[4].cast<Bytes>();
        return a;
    }
    double scaled(const string &name, double dt) {
        auto i = speed.find(name);
        return i == speed.end() ? dt : dt / i->second;
    }
    double span(const string &name, double t, double end) {
        ++log.events;
        log.service[name] += end - t;
        return end;
    }
    double phase(const string &name, double t, double dt) { return span(name, t, t + scaled(name, dt)); }
    double bus(const string &name, double t, Bytes n) {
        auto &end = tail[name];
        auto start = max(t, end);
        if (start > t)
            log.queue[name] += start - t;
        end = start + n / rate.at(name);
        log.volume[name] += n;
        return span(name, start, end);
    }
    struct Request {
        Service &rt;
        double t, end;
        Bytes n = 0, miss = 0;
        bool waiting = false;
        Request(Service &rt, double t) : rt(rt), t(t), end(t) {
            auto wb = rt.cache.settle(t);
            if (wb)
                rt.bus("hbm", t, wb);
        }
        void add(const Key &key, Bytes size) {
            auto &c = rt.cache;
            n += size;
            if (rt.breakdown)
                rt.log.buffers[key.name]["read_bytes"] += size;
            if (auto it = c.resident.find(key); it != c.resident.end()) {
                c.touch(it->second);
                c.stats["hit_bytes"] += size;
            } else if (auto p = c.pending.find(key); p != c.pending.end()) {
                c.stats["merged_bytes"] += size;
                waiting = true;
                end = max(end, p->second);
            } else {
                if (rt.breakdown)
                    rt.log.buffers[key.name]["fill_bytes"] += size;
                miss += size;
                auto e = rt.bus("hbm", t, size);
                c.pending.emplace(key, e);
                c.fills.push_back({e, key, size});
                end = max(end, e);
            }
        }
        pair<double, bool> finish() {
            rt.cache.stats["read_bytes"] += n;
            rt.cache.stats["dram_fill_bytes"] += miss;
            return {max(end, rt.bus("l2", t, n)), waiting || miss > 0};
        }
    };
    pair<double, bool> read(double t, const Key &key, Bytes n) {
        Request req(*this, t);
        req.add(key, n);
        return req.finish();
    }
    double store(double t, const Key &key, Bytes n, Bytes sectors) {
        auto wb = cache.settle(t);
        if (cache.pending.contains(key))
            throw runtime_error("overwriting pending fill");
        wb += cache.install(key, n, true);
        if (breakdown)
            log.buffers[key.name]["store_bytes"] += sectors;
        cache.stats["output_bytes"] += n;
        cache.stats["store_sector_bytes"] += sectors;
        double end = bus("l2", t, sectors);
        return wb ? max(end, bus("hbm", t, wb)) : end;
    }
};
