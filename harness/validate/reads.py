"""Observe numeric profile accesses in one unperturbed Python schedule."""


def observed(profile, fields, run):
    """Wrap only containers that lead to calibration fields, leaving values unchanged."""
    seen = set()

    class Mapping(dict):
        # Force dict(mapping) to use the mapping protocol instead of a raw table copy.
        def __iter__(self):
            return super().__iter__()

        def copy(self):
            return dict(self)

        def __getitem__(self, key):
            value = super().__getitem__(key)
            if key in self.labels:
                seen.add(self.labels[key])
            return value

        def get(self, key, default=None):
            if key in self:
                return self[key]
            return default

        def items(self):
            return ((key, self[key]) for key in self)

        def values(self):
            return (self[key] for key in self)

    class Sequence(list):
        def __getitem__(self, key):
            if isinstance(key, slice):
                return [self[j] for j in range(*key.indices(len(self)))]
            value = super().__getitem__(key)
            j = key if key >= 0 else key + len(self)
            if j in self.labels:
                seen.add(self.labels[j])
            return value

        def __iter__(self):
            return (self[j] for j in range(len(self)))

    nodes = {}
    for name, _, _ in fields:
        node = nodes
        for part in name.split("."):
            node = node.setdefault(part, {})

    def wrap(obj, tree, prefix):
        data = Mapping(obj) if isinstance(obj, dict) else Sequence(obj)
        data.labels = {}
        for part, child in tree.items():
            key = part if isinstance(obj, dict) else int(part)
            label = prefix + part
            if not child:
                data.labels[key] = label
            else:
                data[key] = wrap(obj[key], child, label + ".")
        return data

    time, _ = run(wrap(profile, nodes, ""))
    return time, seen
