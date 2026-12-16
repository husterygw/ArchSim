"""Rebuild measured profiles offline. The release is only read by verify()."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from arch_sim.core.codec import digest, load
from arch_sim.core.errors import Unsupported
from arch_sim.hardware.calibration import SERVICES
from arch_sim.hardware.registry import DEFAULT_DEVICE, specification

from . import sm100

BUILDERS = {("sm100", "b200"): sm100.rebuild}
PUBLISHED = Path("profiles") / specification()["resource_arch"] / DEFAULT_DEVICE


def rebuild(out, device=DEFAULT_DEVICE):
    key = (specification(device)["resource_arch"], device)
    if key not in BUILDERS:
        raise Unsupported("no calibration protocol for " + device)
    return BUILDERS[key](out)


def verify():
    with TemporaryDirectory() as folder:
        actual = rebuild(Path(folder))
    expected = {
        f.relative_to(PUBLISHED): digest(load(f))
        for f in PUBLISHED.rglob("*.json")
        if f != PUBLISHED / "services.json"
    }
    if actual.pop(Path("services.json")) != digest(load(SERVICES)):
        raise ValueError("Shared service drift")
    changes = sorted(str(k) for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    if changes:
        raise ValueError(f"Profile drift: {changes}")
    return len(actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="New directory. Without this flag compare against the release."
    )
    parser.add_argument("--device", choices=[device for arch, device in BUILDERS], default=DEFAULT_DEVICE)
    args = parser.parse_args()
    if args.out:
        print("Built", len(rebuild(args.out, args.device)), "files")
    else:
        print("Verified", verify(), "profiles and shared services")
