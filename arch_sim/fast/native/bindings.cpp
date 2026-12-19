#include "sm100/dispatch.hpp"

struct Snapshot {
    vector<pair<Key, Bytes>> values;
    bool operator==(const Snapshot &) const = default;
};

PYBIND11_MODULE(_native, m) {
    m.attr("compiler") = __VERSION__;
    m.attr("contract") = 2;
    m.attr("architecture") = "sm100";
    // Topologically ordered, fixed-duration services with explicit predecessor edges.
    m.def("critical_path", [](const vector<double> &duration, const vector<vector<size_t>> &parents) {
        if (duration.size() != parents.size()) throw py::value_error("inconsistent graph");
        vector<double> ends;
        ends.reserve(duration.size());
        for (size_t i=0; i<duration.size(); ++i) {
            if (!isfinite(duration[i]) || duration[i] < 0) throw py::value_error("invalid duration");
            double start = 0;
            for (size_t j : parents[i]) {
                if (j >= i) throw py::value_error("non-topological edge");
                start = max(start, ends[j]);
            }
            ends.push_back(start + duration[i]);
        }
        return ends;
    });
    // Serial barriers between sets of independent, uncontended services.
    m.def("isolated", [](const vector<vector<double>> &stages) {
        double now = 0;
        for (auto &stage : stages) {
            if (stage.empty()) throw py::value_error("empty stage");
            double end = now;
            for (double ns : stage) {
                if (!isfinite(ns) || ns < 0) throw py::value_error("invalid service");
                end = max(end, now + ns);
            }
            now = end;
        }
        return now;
    });
    py::class_<Snapshot>(m, "Snapshot").def("__eq__", &Snapshot::operator==);
    py::class_<Service>(m, "Service")
        .def(py::init<Bytes, map<string, double>, map<string, double>, bool>())
        .def_readonly("stream_calls", &Service::stream_calls)
        .def_readonly("stream_reuses", &Service::stream_reuses)
        .def("install", [](Service &s, py::tuple k, Bytes n,
                           bool dirty) { s.cache.install(s.key(k, 0), n, dirty); })
        .def("capacity", [](Service &s, Bytes n) { s.cache.capacity = n; })
        .def("snapshot", [](Service &s) { return Snapshot{s.cache.snapshot()}; })
        .def("reset",
             [](Service &s) {
                 s.cache.stats.clear();
                 s.cache.stats["dirty_initial_bytes"] = s.cache.dirty;
                 s.log = {};
                 s.tail.clear();
             })
        .def("stats",
             [](Service &s) {
                 if (!s.cache.pending.empty())
                     throw runtime_error("pending fills");
                 return py::make_tuple(s.cache.stats, s.cache.used, s.cache.dirty);
             })
        .def("read",
             [](Service &s, double t, py::object panels) {
                 Service::Request a(s, t);
                 for (auto x : panels) {
                     auto pair = py::reinterpret_borrow<py::tuple>(x);
                     a.add(s.key(pair[0].cast<py::tuple>(), 0), pair[1].cast<Bytes>());
                 }
                 return a.finish();
             })
        .def("store", [](Service &s, double t, py::tuple key, Bytes n,
                         Bytes sectors) { return s.store(t, s.key(key, 0), n, sectors); })
        .def("flush",
             [](Service &s) {
                 auto &a = s.log;
                 auto out = py::make_tuple(a.service, a.queue, a.volume, a.buffers, a.events);
                 a = {};
                 return out;
             })
        .def("stage", [](Service &s, py::object kernel, map<string, double> params,
                         map<string, double> coeff, int sms, Bytes weight, Bytes activation, bool first,
                         double clock, double reserve, deque<int> free, vector<Bytes> demand,
                         bool audit) {
            Stage stage(s, kernel, move(params), move(coeff), sms, weight, activation, first, audit);
            auto out = stage.run(clock, reserve, move(free), move(demand));
            return py::make_tuple(out, stage.coefficients.contains("used_first"));
        });
}
