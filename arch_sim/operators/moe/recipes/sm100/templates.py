"""SM100 TRTLLM software inventory and launcher arithmetic. No timing inputs."""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil

from arch_sim.core.codec import digest, load
from arch_sim.core.errors import MissingEvidence
from arch_sim.hardware.registry import ASSETS

from .signature import TRTLLM_TILE


@dataclass(frozen=True)
class Kernel:
    index: int
    symbol: str
    k: int
    split: int
    unroll: bool
    persistent: bool
    scale_ldg: bool
    width: int

    @classmethod
    def decode(cls, index, symbol):
        m = TRTLLM_TILE.search(symbol)
        if not m or "_transOut_" not in symbol or int(m["a"]) != 128 or int(m["c1"]) != 1:
            raise ValueError("unhandled software template")
        return cls(
            index,
            symbol,
            int(m["k"]),
            int(m["c2"]),
            "u2_s" in symbol,
            "_schPd" in symbol,
            "_ldgstsSf_" in symbol or "_ldgSf_" in symbol,
            int(m["c0"]),
        )

    def valid(self, inner):
        # Every split must have work. A 2x unrolled loop needs even
        # iteration counts on both full and clamped K partitions.
        steps = ceil(inner / self.k)
        full = ceil(steps / self.split)
        last = steps - full * (self.split - 1)
        return (
            last > 0
            and not (self.scale_ldg and inner % self.k)
            and not (self.unroll and (full % 2 or last % 2))
        )


@lru_cache
def bank():
    raw = load(ASSETS / "configs/recipes/moe_sm100.json")
    if raw["digest"] != digest({k: v for k, v in raw.items() if k != "digest"}):
        raise ValueError("invalid SM100 MoE software inventory")
    return raw


@lru_cache
def group(dt, tile):
    raw = bank()
    rows = raw["groups"][dt][str(tile)]

    def decode(ids):
        return tuple(Kernel.decode(j, raw["names"][str(j)]) for j in ids)

    return decode(rows["w13"]), decode(rows["w2"]), {(a, b): idx for a, b, idx in rows["pairs"]}


def tiles(t, k, e, dt):
    ladder = (8, 16, 32, 64, 128) + ((192, 256) if dt in ("nvfp4", "mxfp4_mxfp8") else ())
    center = 1 << ((t * k - 1) // e).bit_length()
    j = ladder.index(min(ladder[-1], max(8, center)))
    return ladder[max(0, j - 1) : j + 3]


@lru_cache(maxsize=4096)
def legal(dt, tile, stage, inner):
    return tuple(x for x in group(dt, tile)[stage] if x.valid(inner))


def priority(x, inner, width, blocks, sms):
    # For K <= both tile depths prefer the smaller tile. Otherwise
    # prefer the larger depth. Order of equivalent configs is exported.
    grid = blocks * ceil(width / (128 * x.width)) * x.width * x.split
    return (x.k >= inner, -x.k if x.k >= inner else x.k, x.unroll, x.persistent == (grid > sms))


@lru_cache(maxsize=8192)
def choose(dt, h, i, e, k, t, sms, tile=None):
    tile = tile or tiles(t, k, e, dt)[0]
    first = min(e, t * k)
    blocks = first + (t * k - first) // tile

    def best(stage, inner, width):
        seq = legal(dt, tile, stage, inner)
        if not seq:
            raise MissingEvidence("no legal projection for K or split")
        return max(seq, key=lambda x: priority(x, inner, width, blocks, sms))

    a = best(0, h, 2 * i)
    b = best(1, i, h)
    if (a.index, b.index) not in group(dt, tile)[2]:
        raise MissingEvidence("no executable projection pair")
    return a, b
