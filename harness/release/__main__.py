"""Verify the source tree, offline measurements, published profiles and reports."""

import argparse
from hashlib import sha256
from pathlib import Path

from arch_sim.core.codec import load, save
from harness.calibrate.__main__ import verify

MANIFEST = Path("manifest.json")
ROOTS = (
    ".github",
    "arch_sim",
    "configs",
    "data",
    "docs",
    "harness",
    "microbench",
    "profiles",
    "reports",
    "tests",
)
TOP = (
    ".gitattributes",
    ".gitignore",
    "MANIFEST.in",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
    "setup.py",
)


def files():
    for name in TOP:
        yield Path(name)
    for root in ROOTS:
        for f in Path(root).rglob("*"):
            if "__pycache__" in f.parts or f.suffix in {".so", ".pyc", ".pyd"}:
                continue
            if f.is_symlink():
                raise ValueError(f"Unexpected symlink {f}")
            if f.is_file():
                yield f


def hashes():
    result = {}
    unique = set()
    reserved = {"aux", "nul", "prn", "con", *(f"{s}{n}" for n in range(1, 10) for s in ("com", "lpt"))}
    for f in files():
        name = f.as_posix()
        key = name.casefold()
        if key in unique or any(part.split(".")[0].casefold() in reserved for part in f.parts):
            raise ValueError(f"Nonportable path {name}")
        unique.add(key)
        result[name] = sha256(f.read_bytes()).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Update checksums after an intentional release change"
    )
    args = parser.parse_args()
    current = hashes()
    if args.write:
        verify()
        save(MANIFEST, {"sha256": current})
    expected = load(MANIFEST)["sha256"]
    changed = sorted(k for k in current.keys() | expected.keys() if current.get(k) != expected.get(k))
    if changed:
        raise SystemExit("Release drift\n" + "\n".join(changed))
    print("Verified", len(current), "files")


if __name__ == "__main__":
    main()
