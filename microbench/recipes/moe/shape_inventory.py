"""Export only distinct MoE shapes. This offline step requires DuckDB."""

import gzip
import sys
from pathlib import Path

from arch_sim.core.codec import encode

DEST = Path("data/raw/b200/moe/auto_shapes.json.gz")
PRECISIONS = {
    "bfloat16": "bf16",
    "fp8": "fp8",
    "fp8_block": "fp8_block",
    "nvfp4": "nvfp4",
    "w4a8_mxfp4_mxfp8": "mxfp4_mxfp8",
}


def export(source):
    import duckdb

    columns = "moe_dtype, hidden_size, inter_size, num_experts, topk, moe_tp_size, moe_ep_size, num_tokens"
    rows = duckdb.sql(
        f"select distinct {columns} from read_parquet(?) order by all", params=[str(source)]
    ).fetchall()
    shapes = [[PRECISIONS[dt], *shape] for dt, *shape in rows if dt in PRECISIONS]
    DEST.write_bytes(gzip.compress(encode(shapes), mtime=0))


if __name__ == "__main__":
    export(sys.argv[1])
