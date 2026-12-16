"""Logical projection dimensions and state storage layouts for attention families."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Route:
    ratio: int
    head_dim: int
    record_bytes: int
    state_page_tokens: int
    cache_kind: str

    @property
    def state_row_bytes(self):
        return 2 * self.head_dim * (2 if self.ratio == 4 else 1) * 4

    @property
    def stages(self):
        return ("state_update", "pool", "store") if self.ratio == 128 else ("state_update", "commit")


ROUTES = {
    "csa_main": Route(4, 512, 584, 4, "main"),
    "csa_index": Route(4, 128, 132, 4, "index"),
    "hca_main": Route(128, 512, 584, 8, "main"),
}

STATE_ROWS, STATE_ROW_BYTES = 8, 4096

LINEAR = {
    "input_qkv": ("fp8_block", 1536, 4096),
    "query_projection": ("fp8_block", 32768, 1024),
    "output_projection": ("fp8_block", 4096, 8192),
    "index_query": ("fp8_block", 8192, 1024),
    "main_gate": ("bf16", 2048, 4096),
    "index_gate": ("bf16", 512, 4096),
    "index_weight": ("bf16", 64, 4096),
}

MX = {
    "input_qkv": (5120, 1792, 1, 1),
    "query": (1280, 32768, 1, 0),
    "index_q": (1280, 4096, 1, 1),
    "output_b": (8192, 5120, 1, 1),
    "output_grouped": (4096, 1024, 8, 0),
}

WEIGHTS = {
    "kda": {"qkvgfab": (49376, 7168), "fb": (12288, 128), "output": (7168, 12288)},
    "gdn": {"qkvz": (12288, 4096), "ba": (64, 4096), "output": (4096, 4096)},
}
