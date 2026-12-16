"""Collect one MLA worker cohort in a dedicated Python process."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .mla import collect
from .panel import COHORTS, panel, worker_path


def main(index):
    dt, (cache, compute) = COHORTS[int(index)]
    out = worker_path(dt, cache, compute)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    rows = panel(dt, cache, compute)
    with TemporaryDirectory() as td:
        work = Path(td)
        collect(rows, work, 3, 32, 1024 << 20)
        results = [json.loads((work / f"{i}.json").read_text()) for i in range(len(rows))]
        with out.open("x") as stream:
            json.dump(results, stream, allow_nan=False)


if __name__ == "__main__":
    main(sys.argv[1])
