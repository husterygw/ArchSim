"""Offline corpus import. The simulator never imports archive timings or routes."""

from hashlib import sha256
from pathlib import Path

from .series_evidence import SHAPES, write


def panel(path, root, cols, version, name, hashes):
    import duckdb

    if not path.exists():
        return {}
    hashes[str(path.relative_to(root))] = sha256(path.read_bytes()).hexdigest()
    data = duckdb.read_parquet(str(path))
    if data.columns != cols or cols[-1] != "latency":
        raise ValueError("unexpected archive schema")
    out = {}
    for row in data.fetchall():
        if row[1] != version or row[3] != name:
            raise ValueError((name, row[:4]))
        key = row[4:-1]
        if key in out:
            raise ValueError("duplicate row")
        out[key] = round(row[-1] * 1e3, 7)
    return out


def import_panel(ops, aic):
    import duckdb

    tables = []
    for family in ("attention", "mla_module", "msa", "gdn", "kda", "sparse_attention"):
        root = aic if family == "sparse_attention" else ops / family / "calibration"
        sub = Path(family) if root == aic else Path()
        for file in sorted((root / "b200_sxm" / sub / "vllm").glob("*/*perf.parquet")):
            name = file.name.split("_perf")[0]
            if family == "sparse_attention" and not name.startswith(("dsa_", "dsv4_")):
                continue
            src = duckdb.read_parquet(str(file))
            cols = src.columns
            version = src.limit(1).fetchall()[0][1]
            other = root / "b300_sxm" / file.relative_to(root / "b200_sxm")
            hashes = {}

            src, dst = (panel(item, root, cols, version, name, hashes) for item in (file, other))
            if not src:
                raise ValueError("empty panel")
            tables.append(
                {
                    "name": name,
                    "version": version,
                    "columns": cols[4:-1],
                    "hashes": hashes,
                    "rows": [[*k, us, dst.get(k)] for k, us in sorted(src.items())],
                }
            )
    return tables


if __name__ == "__main__":
    write(
        SHAPES,
        import_panel(
            Path("../ops_simu/data"),
            Path("../aiconfigurator/aic-core/src/aiconfigurator_core/systems/data"),
        ),
    )
