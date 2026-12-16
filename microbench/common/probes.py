"""Common process, inventory and sample validation for device-specific probe suites."""

import csv
import hashlib
import json
import subprocess

FIELDS = "index,uuid,name,driver_version,utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu"


def output(*args):
    return subprocess.check_output(args, text=True, timeout=180)


def inventory(index):
    line = output("nvidia-smi", "-i", str(index), "--query-gpu=" + FIELDS, "--format=csv,noheader,nounits")
    return dict(zip(FIELDS.split(","), next(csv.reader([line], skipinitialspace=True)), strict=True))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def flags(job):
    return [v for k, a in job.items() for v in ("--" + k, str(a))]


def series(binary, jobs):
    lines = "".join(" ".join(flags(j)) + "\n" for j in jobs)
    result = subprocess.run(
        [binary, "--server"], input=lines, text=True, capture_output=True, timeout=240, check=True
    )
    rows = []
    for job, line in zip(jobs, result.stdout.splitlines(), strict=True):
        row = json.loads(line)
        if not row.get("correct") or len(row["samples_us"]) < 7:
            raise ValueError((job, line[:160], result.stderr[-400:]))
        for k in ["body_ns", "cta_ns", "cta_cycles", "trace_ns"]:
            row.pop(k, None)
        rows.append(dict(job=job, **row))
    return rows
