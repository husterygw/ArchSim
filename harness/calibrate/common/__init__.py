from copy import deepcopy

from arch_sim.core.codec import digest, save
from arch_sim.hardware.calibration import expand


def publish(path, doc, bindings, bank):
    doc.pop("profile_id", None)
    doc["profile_id"] = digest(doc)
    compact = deepcopy(doc)
    for field in bindings:
        *keys, leaf = field.split(".")
        dest = compact
        for key in keys:
            dest = dest[key]
        del dest[leaf]
    compact["bindings"] = bindings
    if expand(deepcopy(compact), bank) != doc:
        raise ValueError(f"Shared service drift in {path}")
    save(path, compact)
