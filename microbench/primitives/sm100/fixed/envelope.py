import subprocess
from statistics import median

from .calibrate import RAW, B, save, sha, start

if __name__ == "__main__":
    gpu = start()
    binary = B / "round2/envelope"
    samples = {
        n: list(map(float, v))
        for n, *v in map(str.split, subprocess.check_output([binary], text=True).splitlines())
    }
    print({k: median(x) for k, x in samples.items()})
    save(
        RAW / "pipeline/envelope.json",
        {"start": gpu, "binary": sha(binary.read_bytes()), "samples_ns": samples},
    )
