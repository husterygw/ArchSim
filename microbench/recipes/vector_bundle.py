"""Package profiler metadata separately from measured durations for offline replay."""

import argparse
import gzip
import json
from math import isfinite
from pathlib import Path

from arch_sim.core.codec import encode, load, save

from .vector import INDUCTOR, OPS, PANELS, cases


def panel(part, manual, generated, source):
    for folder, ops, compiled in ((manual, OPS, False), (generated, INDUCTOR, True)):
        meta = load(folder / "source.json")
        for k in ("models", "torch", "vllm", "gpu", "protocol", "seed"):
            if source[k] != meta[k]:
                raise ValueError("protocol mismatch")
        if meta["panel"] != part or meta["inductor"] != compiled:
            raise ValueError("invalid split or backend")
        for op in ops:
            expected = {encode(w) for w in cases(op, meta["models"], PANELS[part])}
            for line in (folder / (op + ".jsonl")).read_text().splitlines():
                w, t, samples = json.loads(line)
                expected.remove(encode(w))
                if (
                    len(samples) != 5
                    or not all(isfinite(x) and x > 0 for x in samples)
                    or sorted(samples)[2] != t
                ):
                    raise ValueError("invalid timing")
                if op in INDUCTOR:
                    w["backend"] = "inductor" if compiled else "vllm_c"
                yield [part, op, w, samples]
            if expected:
                raise ValueError("missing measurement")


def bundle(root, out):
    source = load(root / "main/source.json")
    measurements = []
    for part in PANELS:
        measurements.extend(panel(part, root / part, root / (part + "-compiled"), source))
    records = {
        "base": load(root / "main/dispatch.json"),
        "compiled": load(root / "main-compiled/dispatch.json"),
    }
    out.mkdir(parents=True, exist_ok=True)
    save(out / "dispatch.json", records)
    meta = {k: v for k, v in source.items() if k not in ("inductor", "panel")}
    (out / "validation.json.gz").write_bytes(
        gzip.compress(encode({"meta": meta, "measurements": measurements}), mtime=0)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    bundle(**vars(p.parse_args()))
