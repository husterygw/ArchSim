"""Independent NCU controls for the streaming K loop without global stores."""

import csv
import io
import subprocess

from microbench.primitives.collect import flags

from .calibrate import B, save, sha, start
from .probes import ROOT


def collect():
    doc = {"start": start(), "rows": []}
    for b in (74, 128, 148):
        for m in (16, 128):
            params = {
                "m": m,
                "n": 64 * b,
                "k": 4096,
                "batch": 1,
                "steps": 64,
                "samples": 30,
                "cache": "hot",
            }
            binary = B / "round2/loop2"
            cmd = [
                "ncu",
                "--csv",
                "--page",
                "raw",
                "--cache-control",
                "none",
                "--clock-control",
                "none",
                "--kernel-name",
                "regex:sm100_kernel",
                "--launch-skip",
                "24",
                "--launch-count",
                "1",
                "--metrics",
                "dram__bytes_read.sum,lts__t_sectors_op_read.sum",
                str(binary),
                *flags(params),
            ]
            r = subprocess.run(cmd, text=True, capture_output=True, timeout=120, check=True)
            rows = list(
                csv.reader(io.StringIO("\n".join(l for l in r.stdout.splitlines() if l.startswith('"'))))
            )
            values = dict(zip(rows[0], rows[-1]))
            sample = {
                "blocks": b,
                "m": m,
                "read_bytes": int(values["dram__bytes_read.sum"].replace(",", "")),
                "l2_sectors": int(values["lts__t_sectors_op_read.sum"].replace(",", "")),
            }
            print(sample, flush=True)
            doc["rows"].append(sample)
    doc["binary"] = sha(binary.read_bytes())
    save(ROOT / "retention.json", doc)


if __name__ == "__main__":
    collect()
