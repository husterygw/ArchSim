#pragma once
#include "memory.hpp"
#include <cmath>
#include <coroutine>

// Every yield is the same shared-resource boundary as the Python visitor.
struct Steps {
    struct promise_type {
        double next = 0;
        exception_ptr failure;
        Steps get_return_object() { return {coroutine_handle<promise_type>::from_promise(*this)}; }
        suspend_always initial_suspend() noexcept { return {}; }
        suspend_always final_suspend() noexcept { return {}; }
        suspend_always yield_value(double t) {
            next = t;
            return {};
        }
        void return_value(double t) { next = t; }
        void unhandled_exception() { failure = current_exception(); }
    };
    coroutine_handle<promise_type> h;
};

struct Tile {
    Bytes e = 0, w = 0, r = 0, c = 0, m = 0, n = 0;
    const int64_t *ids = nullptr;
};

struct Stage {
    Service &rt;
    string name, label;
    vector<Tile> tasks;
    map<string, double> params;
    map<string, double> coefficients;
    int sms, width, grid, active = 0, peak = 0;
    Bytes weight, activation, k = 0;
    bool persistent;
    // One stage has one K, one burst rate and one steady MMA rate.
    // Only the local recurrence can be reused. FIFO traffic is always issued.
    map<pair<double, double>, double> streams;
    double drain = 0;
    vector<int> retirement;
    bool audit;
    double p(const string &name) { return params.at(name); }
    double q(const string &name) { return coefficients.at(name); }
    double phase(const string &name, double t, double dt) { return rt.phase(name, t, dt); }
    double span(const string &name, double t, double end) { return rt.span(name, t, end); }

    Stage(Service &rt, py::object kernel, map<string, double> params, map<string, double> coefficients,
          int sms, Bytes weight, Bytes activation, bool first, bool audit)
        : rt(rt), name(kernel.attr("template").cast<string>()),
          label(kernel.attr("label").cast<string>()), params(move(params)),
          coefficients(move(coefficients)), sms(sms), width(kernel.attr("width").cast<int>()),
          weight(weight), activation(first ? activation : 0), audit(audit) {
        auto v = kernel.attr("visitor");
        if (py::hasattr(v, "k"))
            k = v.attr("k").cast<Bytes>();
        for (auto item : kernel.attr("tasks")) {
            py::sequence a = py::reinterpret_borrow<py::sequence>(item);
            auto i = [&](int j) { return a[j].cast<Bytes>(); };
            if (name == "dsa") {
                auto buf = py::reinterpret_borrow<py::buffer>(a[1]).request();
                if (buf.itemsize != 8 || buf.ndim != 1 || buf.strides[0] != 8 || buf.size < 1)
                    throw py::value_error("expected contiguous int64 indices");
                tasks.push_back({i(0), 0, 0, 0, buf.size, 0, static_cast<const int64_t *>(buf.ptr)});
            } else if (name == "prefill" || name == "decode") {
                tasks.push_back({rt.intern(a[0]), i(1), i(2), i(3), i(4), i(5)});
            } else if (a.size() == 6) {
                tasks.push_back({i(0), rt.intern(a[1]), i(2), i(3), i(4), i(5)});
            } else
                tasks.push_back({i(0), 0, i(1), i(2), i(3), i(4)});
        }
        auto workers = kernel.attr("workers");
        persistent = !workers.is_none();
        grid = tasks.size();
        if (persistent)
            grid = min(grid, workers.cast<int>());
    }
    Steps matrix(Tile x, double now);
    Steps production(Tile x, double now);
    Steps dense(Tile x, double now);
    Steps sparse(Tile x, double now);
    Steps start(int i, double t) {
        if (name == "dsa")
            return sparse(tasks.at(i), t);
        if (name == "prefill" || name == "decode")
            return dense(tasks.at(i), t);
        if (name == "nvjet" || name == "gate" || name == "down")
            return production(tasks.at(i), t);
        return matrix(tasks.at(i), t);
    }

    // Same-time worker events settle in enqueue order before admitting new CTAs.
    py::tuple run(double clock, double reserve, deque<int> free, vector<Bytes> demand) {
        struct Worker {
            int index;
            double began;
            vector<int> slots;
            coroutine_handle<Steps::promise_type> h{};
            ~Worker() {
                if (h)
                    h.destroy();
            }
        };
        using Event = tuple<double, uint64_t, int>;
        priority_queue<Event, vector<Event>, greater<Event>> events;
        uint64_t serial = 0;
        int issued = 0, retired = 0;
        vector<Worker> workers(grid);
        vector<vector<double>> area(sms, vector<double>(demand.size(), 0));
        vector<bool> used(sms);
        auto advance = [&](int id) {
            auto &w = workers[id];
            if (w.h && w.h.done()) {
                w.h.destroy();
                w.h = nullptr;
                ++retired;
                if (audit)
                    retirement.push_back(w.index);
                w.index += grid;
                if (!persistent || w.index >= int(tasks.size())) {
                    for (int sm : w.slots) {
                        for (size_t j = 0; j < demand.size(); ++j)
                            area[sm][j] += demand[j] * (clock - w.began);
                        free.push_back(sm);
                    }
                    active -= width;
                    return;
                }
            }
            if (!w.h)
                w.h = start(w.index, clock).h;
            w.h.resume();
            auto &state = w.h.promise();
            if (state.failure)
                rethrow_exception(state.failure);
            if (state.next < clock)
                throw runtime_error("nonmonotone window");
            events.emplace(state.next, serial++, id);
        };
        while (issued < grid || !events.empty()) {
            if (!events.empty()) {
                clock = get<0>(events.top());
                while (!events.empty() && get<0>(events.top()) == clock) {
                    auto id = get<2>(events.top());
                    events.pop();
                    advance(id);
                }
            }
            while (issued < grid && int(free.size()) >= width) {
                int id = issued++;
                auto &w = workers[id];
                w.index = id;
                w.began = clock;
                for (int j = 0; j < width; ++j) {
                    used.at(free.front()) = true;
                    w.slots.push_back(free.front());
                    free.pop_front();
                }
                active += width;
                peak = max(active, peak);
                double t = phase("reserve", clock, reserve);
                if (t > clock)
                    events.emplace(t, serial++, id);
                else
                    advance(id);
            }
            if (events.empty() && issued < grid)
                throw runtime_error("insufficient SM slots");
        }
        if (retired != int(tasks.size()) || active)
            throw runtime_error("retirement mismatch");
        return py::make_tuple(max(clock, drain), free, used, area, peak, retirement);
    }
};
