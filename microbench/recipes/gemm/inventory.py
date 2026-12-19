"""One-time import. No archive latency or predicted schedule enters software selection."""

import csv
import gzip
import json
import sys
from hashlib import sha256
from pathlib import Path

from arch_sim.core.codec import encode

ROOT = Path("data/raw/b200/validation")
SHAPES = ROOT / "linear_shapes.json.gz"
LOCAL = ROOT / "linear_local.json.gz"
FIXED = ROOT / "linear_fixed.json.gz"
ROTATION = ROOT / "linear_rotation.json.gz"
PAIRED = ROOT / "linear_bf16_pairs.json.gz"
HOLDOUT = ROOT / "linear_holdout.json.gz"
FRESH = ROOT / "linear_fresh.json.gz"
TYPES = ("bf16", "fp8", "fp8_block", "nvfp4")


def dump(path, data):
    path.write_bytes(gzip.compress(encode(data), mtime=0))


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def export(parquet, raw):
    import duckdb

    sets = {}
    for dt in TYPES:
        sql = "select distinct m,n,k from read_parquet(?) where gemm_dtype=? order by n,k,m"
        sets[dt] = duckdb.sql(sql, params=[str(parquet), "bfloat16" if dt == "bf16" else dt]).fetchall()
    shapes = sets["bf16"]
    if len(shapes) != 35742 or not all(group == shapes for group in sets.values()):
        raise ValueError("changed shape inventory")
    dump(SHAPES, shapes)
    pairs = []
    fingerprints = []
    for d in ("b200_sxm", "b300_sxm"):
        f = parquet.parents[3] / d / parquet.relative_to(parquet.parents[2])
        rows = duckdb.sql(
            "select m,n,k,latency from read_parquet(?) where gemm_dtype='bfloat16' order by n,k,m",
            params=[str(f)],
        ).fetchall()
        if [r[:3] for r in rows] != shapes:
            raise ValueError("BF16 archives are not paired")
        pairs.append([r[3] * 1000 for r in rows])
        fingerprints.append(sha(f))
    dump(PAIRED, {"shapes": sha(SHAPES), "vllm": "0.24.0", "source_sha256": fingerprints, "us": pairs})
    fixed = raw / "validation/fixed_abba.json"
    if sha(fixed) != json.loads((fixed.parent / "manifest.json").read_text())["files"][fixed.name]:
        raise ValueError("mismatched fixed schedule measurements")
    dump(FIXED, json.loads(fixed.read_bytes()))
    # Retain only measured columns in the canonical shape order.
    sources = {}
    times = {}
    valid = set(shapes)
    for dt in TYPES:
        measurements = {}

        def add(shape, value, measurements=measurements):
            key = tuple(shape)
            if key in valid:
                if key in measurements or not 0 < float(value) < float("inf"):
                    raise ValueError(key)
                measurements[key] = float(value)

        if dt == "bf16":
            p = raw / "validation/library_b200.csv"
            assert sha(p) == json.loads((p.parent / "manifest.json").read_text())["files"][p.name]
            sources[dt] = [sha(p)]
            with p.open() as stream:
                for r in csv.DictReader(stream):
                    add([int(r[k]) for k in "mnk"], r["measured_us"])
        else:
            base = raw / dt
            nv = dt == "nvfp4"
            files = sorted(base.glob("local/time*.jsonl" if nv else "measurements/*/rows.jsonl.gz"))
            if len(files) != 7:
                raise ValueError(dt)
            sources[dt] = []
            for p in files:
                meta = p.with_suffix(".manifest.json") if nv else p.with_name("manifest.json")
                if json.loads(meta.read_text())["identity"]["vllm"] != "0.32.0":
                    raise ValueError(meta)
                if not nv:
                    assert (
                        sha(p)
                        == json.loads((base / "checksums.json").read_text())[str(p.relative_to(base))]
                    )
                sources[dt].append(sha(p))
                with open(p) if nv else gzip.open(p, "rt") as stream:
                    for r in map(json.loads, stream):
                        if r["status"] == "ok":
                            if not nv and r["protocol"] != "six_weight_graph":
                                raise ValueError(p)
                            add(r["shape"], r["w6" if nv else "us"])
        times[dt] = [measurements[s] for s in shapes]
    dump(
        LOCAL,
        {
            "protocol": "six_weight_graph",
            "vllm": "0.32.0",
            "clock": "unverified",
            "source_sha256": sources,
            "shapes": sha(SHAPES),
            "us": times,
        },
    )


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
