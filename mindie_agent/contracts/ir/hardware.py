# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# Preserve the existing enum string representation.

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ._validate import (
    require_finite_nonneg,
    require_finite_pos,
    require_finite_ratio,
    require_nonempty_str,
    require_nonneg_int,
    require_pos_int,
)
from .types import CollectiveKind, DType, HardwareLinkTier

# Measured turnaround is a service multiplier on the shorter direction.
# It can exceed one on buses that stall when switching direction.
MAX_HBM_RW_ALPHA = 2.0


def hbm_service_time(read: float, write: float, alpha: float) -> float:
    """Service time for a mixed transfer in the input time unit."""
    return max(read, write) + alpha * min(read, write)


class ChipArch(str, Enum):
    ASCEND_910B_A2 = "ascend_910b_a2"
    ASCEND_910C_A3 = "ascend_910c_a3"
    ASCEND_950_A5 = "ascend_950_a5"


@dataclass(frozen=True, slots=True)
class NominalComputeRate:
    """Nominal per-die peak throughput for one dtype."""

    dtype: DType
    tflops_per_die: float

    def __post_init__(self) -> None:
        require_finite_pos(self.tflops_per_die, "tflops_per_die")


@dataclass(frozen=True, slots=True)
class ComputeUnitSpec:
    cube_cores_per_die: int
    vector_cores_per_die: int
    nominal_clock_mhz: float
    cube_peaks: tuple[NominalComputeRate, ...]
    vector_peaks: tuple[NominalComputeRate, ...]
    base_launch_us: float
    aclgraph_replay_us: float
    superkernel_launch_us: float
    supported_dtypes: tuple[DType, ...]

    def __post_init__(self) -> None:
        require_pos_int(self.cube_cores_per_die, "cube_cores_per_die")
        require_pos_int(self.vector_cores_per_die, "vector_cores_per_die")
        require_finite_pos(self.nominal_clock_mhz, "nominal_clock_mhz")
        require_finite_nonneg(self.base_launch_us, "base_launch_us")
        require_finite_nonneg(self.aclgraph_replay_us, "aclgraph_replay_us")
        require_finite_nonneg(self.superkernel_launch_us, "superkernel_launch_us")
        if not self.cube_peaks:
            raise ValueError("cube_peaks: must be non-empty")
        if not self.vector_peaks:
            raise ValueError("vector_peaks: must be non-empty")
        if not self.supported_dtypes:
            raise ValueError("supported_dtypes: must be non-empty")
        for label, seq in (("cube_peaks", self.cube_peaks), ("vector_peaks", self.vector_peaks)):
            keys = [e.dtype.value for e in seq]
            if len(set(keys)) != len(keys) or keys != sorted(keys):
                raise ValueError(f"{label}: entries must have unique dtypes sorted by dtype.value")
        dt_vals = [d.value for d in self.supported_dtypes]
        if len(set(dt_vals)) != len(dt_vals) or dt_vals != sorted(dt_vals):
            raise ValueError("supported_dtypes: must be unique and sorted by value")

    def cube_peak_flops_per_s(self, dtype: DType) -> float:
        for entry in self.cube_peaks:
            if entry.dtype is dtype:
                return entry.tflops_per_die * 1e12
        raise KeyError(f"unsupported cube peak dtype: {dtype.value}")

    def vector_peak_flops_per_s(self, dtype: DType) -> float:
        for entry in self.vector_peaks:
            if entry.dtype is dtype:
                return entry.tflops_per_die * 1e12
        raise KeyError(f"unsupported vector peak dtype: {dtype.value}")


@dataclass(frozen=True, slots=True)
class MemorySpec:
    hbm_capacity_bytes_per_die: int
    hbm_bandwidth_gbps_per_die: float
    hbm_read_gbps_per_die: float
    hbm_write_gbps_per_die: float
    hbm_rw_alpha: float
    l2_capacity_bytes_per_die: int
    l2_bandwidth_gbps_per_die: float
    l2_sector_bytes: int
    ub_capacity_bytes_per_vector_core: int
    l1_capacity_bytes_per_cube_core: int
    hbm_alignment_bytes: int

    def __post_init__(self) -> None:
        require_pos_int(self.hbm_capacity_bytes_per_die, "hbm_capacity_bytes_per_die")
        require_finite_pos(self.hbm_bandwidth_gbps_per_die, "hbm_bandwidth_gbps_per_die")
        require_finite_pos(self.hbm_read_gbps_per_die, "hbm_read_gbps_per_die")
        require_finite_pos(self.hbm_write_gbps_per_die, "hbm_write_gbps_per_die")
        require_finite_nonneg(self.hbm_rw_alpha, "hbm_rw_alpha")
        if self.hbm_rw_alpha > MAX_HBM_RW_ALPHA:
            raise ValueError(f"hbm_rw_alpha exceeds {MAX_HBM_RW_ALPHA}")
        require_pos_int(self.l2_capacity_bytes_per_die, "l2_capacity_bytes_per_die")
        require_finite_pos(self.l2_bandwidth_gbps_per_die, "l2_bandwidth_gbps_per_die")
        require_pos_int(self.l2_sector_bytes, "l2_sector_bytes")
        require_pos_int(self.ub_capacity_bytes_per_vector_core, "ub_capacity_bytes_per_vector_core")
        require_pos_int(self.l1_capacity_bytes_per_cube_core, "l1_capacity_bytes_per_cube_core")
        require_pos_int(self.hbm_alignment_bytes, "hbm_alignment_bytes")
        if self.l2_capacity_bytes_per_die >= self.hbm_capacity_bytes_per_die:
            raise ValueError(
                "l2_capacity_bytes_per_die must be strictly < hbm_capacity_bytes_per_die"
            )


@dataclass(frozen=True, slots=True)
class CollectiveProtocolBand:
    collective: CollectiveKind
    payload_min_bytes: int
    payload_max_bytes: int | None
    algorithm: str
    startup_us: float
    efficiency_ratio: float

    def __post_init__(self) -> None:
        require_nonneg_int(self.payload_min_bytes, "payload_min_bytes")
        if self.payload_max_bytes is not None and self.payload_max_bytes <= self.payload_min_bytes:
            raise ValueError("payload_max_bytes must be > payload_min_bytes")
        require_nonempty_str(self.algorithm, "algorithm")
        require_finite_nonneg(self.startup_us, "startup_us")
        require_finite_ratio(self.efficiency_ratio, "efficiency_ratio")


@dataclass(frozen=True, slots=True)
class FabricLinkSpec:
    tier: HardwareLinkTier
    unidirectional_bw_gbps: float
    bidirectional_bw_gbps: float
    base_latency_us: float
    switch_hops: int
    switch_hop_latency_us: float
    protocol_overhead_ratio: float
    root_complex_id: str | None
    switch_id: str | None
    protocol_bands: tuple[CollectiveProtocolBand, ...]

    def __post_init__(self) -> None:
        require_finite_pos(self.unidirectional_bw_gbps, "unidirectional_bw_gbps")
        require_finite_pos(self.bidirectional_bw_gbps, "bidirectional_bw_gbps")
        if self.bidirectional_bw_gbps < self.unidirectional_bw_gbps:
            raise ValueError("bidirectional_bw_gbps must be >= unidirectional_bw_gbps")
        require_finite_nonneg(self.base_latency_us, "base_latency_us")
        require_nonneg_int(self.switch_hops, "switch_hops")
        require_finite_nonneg(self.switch_hop_latency_us, "switch_hop_latency_us")
        require_finite_ratio(self.protocol_overhead_ratio, "protocol_overhead_ratio")
        if self.root_complex_id is not None:
            require_nonempty_str(self.root_complex_id, "root_complex_id")
        if self.switch_id is not None:
            require_nonempty_str(self.switch_id, "switch_id")


@dataclass(frozen=True, slots=True)
class TopologySpec:
    num_nodes: int
    packages_per_node: int
    dies_per_package: int
    total_dies: int
    intra_package_tier: HardwareLinkTier | None
    intra_node_tier: HardwareLinkTier
    inter_node_tier: HardwareLinkTier | None
    links: tuple[FabricLinkSpec, ...]

    def __post_init__(self) -> None:
        require_pos_int(self.num_nodes, "num_nodes")
        require_pos_int(self.packages_per_node, "packages_per_node")
        require_pos_int(self.dies_per_package, "dies_per_package")
        expected_dies = self.num_nodes * self.packages_per_node * self.dies_per_package
        if self.total_dies != expected_dies:
            raise ValueError(
                f"total_dies={self.total_dies} != num_nodes*packages_per_node*dies_per_package ({expected_dies})"
            )
        if self.dies_per_package > 1 and self.intra_package_tier is None:
            raise ValueError("dies_per_package > 1 (e.g. A3 dual-Die) requires intra_package_tier")
        if self.num_nodes > 1 and self.inter_node_tier is None:
            raise ValueError("num_nodes > 1 requires inter_node_tier")
        if not self.links:
            raise ValueError("links: must be non-empty")
        tiers = [lk.tier.value for lk in self.links]
        if len(set(tiers)) != len(tiers) or tiers != sorted(tiers):
            raise ValueError("links: must have unique LinkTier sorted by tier.value")
        tier_set = {lk.tier for lk in self.links}
        for req_name, req_tier in (
            ("intra_package_tier", self.intra_package_tier),
            ("intra_node_tier", self.intra_node_tier),
            ("inter_node_tier", self.inter_node_tier),
        ):
            if req_tier is not None and req_tier not in tier_set:
                raise ValueError(f"{req_name}={req_tier.value} missing from links")


@dataclass(frozen=True, slots=True)
class HardwareSpec:
    sku: str
    chip_arch: ChipArch
    soc_name: str
    compute: ComputeUnitSpec
    memory: MemorySpec
    topology: TopologySpec
    provenance: str

    def __post_init__(self) -> None:
        require_nonempty_str(self.sku, "sku")
        require_nonempty_str(self.soc_name, "soc_name")
        require_nonempty_str(self.provenance, "provenance")
