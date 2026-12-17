"""Logical tensors, accesses and launch demands of one isolated call."""

from dataclasses import dataclass, field
from math import prod

from arch_sim.core.errors import MissingEvidence
from arch_sim.core.plan import TensorDesc, TensorRef, WorkAmount
from arch_sim.core.validate import integer
from arch_sim.operators.common import Unsupported


@dataclass
class VectorWork:
    rows: int
    width: int
    route: str = ""
    blocks: int = 0
    threads: int = 0
    registers: int = 0
    serial_passes: int = 0
    launches: int = 1
    dispatch: str = "inferred"
    read: int = 0
    write: int = 0
    reuse: int = 0
    reload: int = 0
    ops: dict = field(default_factory=dict)
    aliases: dict = field(default_factory=dict)
    tensors: list = field(default_factory=list)

    def layout(self, table, op, key):
        index = table["routes"].get(op, {}).get(key)
        if index is None:
            return None
        layouts = table["layouts"]
        if type(index) is not int or not 0 <= index < len(layouts):
            raise MissingEvidence("invalid vector dispatch index")
        layout = layouts[index]
        if len(layout) != (2 if op == "rope" else 1) or any(
            len(grid) != 3 or any(type(n) is not int or n <= 0 for n in grid) for grid in layout
        ):
            raise MissingEvidence("invalid vector launch geometry")
        self.dispatch = "observed_grid"
        return layout

    @staticmethod
    def dim(w, key, default=None):
        n = integer(w.get(key, default))
        if n >= 2**31:
            raise Unsupported("dimension exceeds signed int32")
        return n

    def grid(self, blocks, threads, registers):
        self.blocks, self.threads, self.registers = blocks, threads, registers

    def tensor(self, key, *shape, encoding="bf16"):
        size = prod(shape) * (8 if encoding == "int64" else 2)
        self.tensors.append(TensorDesc(TensorRef(key, key), shape, shape, size, encoding))
        return size

    def check(self, capacity):
        if sum(t.storage_bytes for t in self.tensors) > capacity or self.blocks >= 2**31:
            raise Unsupported("vector allocation or grid exceeds device limits")

    def work(self):
        return WorkAmount(
            sum(self.ops.get(k, 0) for k in ("alu", "reduction_add", "exp2", "rsqrt")),
            counts=dict(
                self.ops,
                blocks=self.blocks,
                threads=self.threads,
                read_bytes=self.read,
                write_bytes=self.write,
                reuse_bytes=self.reuse,
                reload_bytes=self.reload,
            ),
            tensor_bytes={t.ref.tensor_id: t.storage_bytes for t in self.tensors},
        )
