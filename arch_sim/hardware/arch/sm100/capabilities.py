"""Registered implementation for the SM100 resource model."""

from types import MappingProxyType

from ...capability import Architecture
from .allocation import allocate
from .instructions import FEATURES, MAX_CLUSTER_SIZE, SECTOR_BYTES
from .resources import LIMITS, pools

ARCH = Architecture(
    "sm100", FEATURES, SECTOR_BYTES, MappingProxyType(LIMITS), pools, allocate, MAX_CLUSTER_SIZE
)
