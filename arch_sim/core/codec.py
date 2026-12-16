"""Canonical JSON used for content IDs. No floats representing NaN or infinity."""

import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path


def encode(obj):
    return json.dumps(
        asdict(obj) if is_dataclass(obj) else obj,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
