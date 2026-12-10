# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import math
from dataclasses import dataclass, field
from typing import Literal

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import JsonObject

from .domain_types import SramBufferBytes
from .total_values import Slot

PipeName = Literal[
    "aic_cube", "aic_mte1", "aic_mte2", "aic_fixpipe", "aic_scalar",
    "aiv_vec", "aiv_mte2", "aiv_mte3", "aiv_scalar",
    "aicpu", "sdma", "hccl_wire", "host_dispatch",
]
PipeSpanKind = Literal[
    "service", "hbm_backpressure_stall", "flag_wait", "cv_sync_wait", "tile_setup", "tile_drain"
]
PipeSyncKind = Literal["HardEvent_SetWaitFlag", "FFTS_CrossCore", "Barrier"]


@dataclass(frozen=True, slots=True)
class _TickFields:
    num_ns: int
    den: int


@dataclass(frozen=True, slots=True, init=False)
class RationalTick(_TickFields):
    """GCD-normalized exact rational sub-ns timestamp (num / den ns)."""

    def __init__(self, num_ns: int, den: int = 1) -> None:
        if den <= 0:
            raise ValueError("den must be > 0")
        divisor = math.gcd(num_ns, den)
        _TickFields.__init__(self, num_ns // divisor, den // divisor)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "den": encode(self.den),
            "num_ns": encode(self.num_ns),
        }


@dataclass(frozen=True, slots=True)
class PipeSpan:
    pipe: PipeName
    kind: PipeSpanKind
    start_tick: RationalTick
    end_tick: RationalTick
    ping_pong_slot: int = 0
    tile_index: int = 0
    sync_kind: PipeSyncKind | Literal[""] = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "end_tick": encode(self.end_tick),
            "kind": encode(self.kind),
            "ping_pong_slot": encode(self.ping_pong_slot),
            "pipe": encode(self.pipe),
            "start_tick": encode(self.start_tick),
            "sync_kind": encode(self.sync_kind),
            "tile_index": encode(self.tile_index),
        }


@dataclass(frozen=True, slots=True)
class PipeSyncEdge:
    src_span_idx: int
    dst_span_idx: int
    sync_kind: PipeSyncKind

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dst_span_idx": encode(self.dst_span_idx),
            "src_span_idx": encode(self.src_span_idx),
            "sync_kind": encode(self.sync_kind),
        }


@dataclass(frozen=True, slots=True)
class PeriodicFoldSummary:
    anchor_tick: RationalTick
    period_tick: RationalTick
    repeats: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "anchor_tick": encode(self.anchor_tick),
            "period_tick": encode(self.period_tick),
            "repeats": encode(self.repeats),
        }


@dataclass(frozen=True, slots=True)
class KernelPipelineSchedule:
    """Authoritative intra-kernel pipe schedule + full-step pipe_busy_ns union + msprof PMU ratios."""

    occurrence_key: tuple[int, int, int, str]
    duration_ns: int                                # Per-call duration_ns (never repeat-expanded!)
    spans: tuple[PipeSpan, ...]                     # Bounded ring (<=96 representative spans)
    sync_edges: tuple[PipeSyncEdge, ...] = ()
    periodic_fold: Slot[PeriodicFoldSummary] = field(default_factory=Slot.empty)
    pipe_busy_ns: tuple[tuple[PipeName, int], ...] = ()  # Full-step union per pipe (NOT ring sum!)
    sram_peaks_bytes: tuple[SramBufferBytes, ...] = ()
    hbm_backpressure_stall_ns: int = 0
    flag_wait_ns: int = 0
    cv_sync_wait_ns: int = 0
    aic_mac_ratio: float = 0.0
    aic_mte1_ratio: float = 0.0
    aic_mte2_ratio: float = 0.0
    aic_fixpipe_ratio: float = 0.0
    aic_scalar_ratio: float = 0.0
    aiv_vec_ratio: float = 0.0
    aiv_mte2_ratio: float = 0.0
    aiv_mte3_ratio: float = 0.0
    hbm_stall_ratio: float = 0.0
    flag_wait_ratio: float = 0.0
    cv_sync_wait_ratio: float = 0.0
    schema_version: Literal["sim.kernel_pipeline_schedule/1"] = field(
        init=False, default="sim.kernel_pipeline_schedule/1"
    )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "aic_fixpipe_ratio": encode(self.aic_fixpipe_ratio),
            "aic_mac_ratio": encode(self.aic_mac_ratio),
            "aic_mte1_ratio": encode(self.aic_mte1_ratio),
            "aic_mte2_ratio": encode(self.aic_mte2_ratio),
            "aic_scalar_ratio": encode(self.aic_scalar_ratio),
            "aiv_mte2_ratio": encode(self.aiv_mte2_ratio),
            "aiv_mte3_ratio": encode(self.aiv_mte3_ratio),
            "aiv_vec_ratio": encode(self.aiv_vec_ratio),
            "cv_sync_wait_ns": encode(self.cv_sync_wait_ns),
            "cv_sync_wait_ratio": encode(self.cv_sync_wait_ratio),
            "duration_ns": encode(self.duration_ns),
            "flag_wait_ns": encode(self.flag_wait_ns),
            "flag_wait_ratio": encode(self.flag_wait_ratio),
            "hbm_backpressure_stall_ns": encode(self.hbm_backpressure_stall_ns),
            "hbm_stall_ratio": encode(self.hbm_stall_ratio),
            "occurrence_key": encode(self.occurrence_key),
            "periodic_fold": encode(self.periodic_fold),
            "pipe_busy_ns": encode(self.pipe_busy_ns),
            "schema_version": encode(self.schema_version),
            "spans": encode(self.spans),
            "sram_peaks_bytes": encode(self.sram_peaks_bytes),
            "sync_edges": encode(self.sync_edges),
        }


@dataclass(frozen=True, slots=True)
class KernelMicroarchTelemetry:
    """Single-origin kernel tiling, wave efficiency, SRAM high-water & roofline telemetry."""

    l1_tile: tuple[int, int, int] = (0, 0, 0)
    l0_tile: tuple[int, int, int] = (0, 0, 0)
    split_k: int = 1
    swizzle_dir: int = 0
    db_depth: int = 2
    active_aic: int = 0
    total_aic: int = 0
    active_aiv: int = 0
    total_aiv: int = 0
    output_tiles: int = 0
    full_waves: int = 0
    tail_tiles: int = 0
    wave_eff_pct: float = 0.0
    small_m_padding_waste_pct: float = 0.0
    sram_high_water_bytes: tuple[SramBufferBytes, ...] = ()
    sram_limit_bytes: tuple[SramBufferBytes, ...] = ()
    aic_aiv_path: str = "gm_bounce"                 # "l0c_to_ub_direct" | "fixpipe_l1" | "gm_bounce"
    gm_bounce_bytes: int = 0
    gap_attribution_us: float = 0.0
    achieved_tflops: float = 0.0
    achieved_bw_gbps: float = 0.0
    arithmetic_intensity: float = 0.0
    roofline_ceiling_us: float = 0.0
    block_dim: int = 0
    mix_block_dim: int = 0
    l2_traffic_bytes: int = 0
    workspace_bytes: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "achieved_bw_gbps": encode(self.achieved_bw_gbps),
            "achieved_tflops": encode(self.achieved_tflops),
            "active_aic": encode(self.active_aic),
            "active_aiv": encode(self.active_aiv),
            "aic_aiv_path": encode(self.aic_aiv_path),
            "arithmetic_intensity": encode(self.arithmetic_intensity),
            "block_dim": encode(self.block_dim),
            "db_depth": encode(self.db_depth),
            "full_waves": encode(self.full_waves),
            "gap_attribution_us": encode(self.gap_attribution_us),
            "gm_bounce_bytes": encode(self.gm_bounce_bytes),
            "l0_tile": encode(self.l0_tile),
            "l1_tile": encode(self.l1_tile),
            "l2_traffic_bytes": encode(self.l2_traffic_bytes),
            "mix_block_dim": encode(self.mix_block_dim),
            "output_tiles": encode(self.output_tiles),
            "roofline_ceiling_us": encode(self.roofline_ceiling_us),
            "small_m_padding_waste_pct": encode(self.small_m_padding_waste_pct),
            "split_k": encode(self.split_k),
            "sram_high_water_bytes": encode(self.sram_high_water_bytes),
            "sram_limit_bytes": encode(self.sram_limit_bytes),
            "swizzle_dir": encode(self.swizzle_dir),
            "tail_tiles": encode(self.tail_tiles),
            "total_aic": encode(self.total_aic),
            "total_aiv": encode(self.total_aiv),
            "wave_eff_pct": encode(self.wave_eff_pct),
            "workspace_bytes": encode(self.workspace_bytes),
        }


@dataclass(frozen=True, slots=True)
class KernelDesignCard:
    op_family: str
    abi_symbol: str
    action_class: Literal["tile_rebalance", "fusion_eliminate_gm", "quant_upgrade", "comm_overlap", "new_kernel_abi"]
    current_us: float
    target_bound_us: float
    expected_saving_us: float
    required_sram_bytes: int
    target_backend: Literal["AscendC", "CATLASS", "TileLang", "Triton", "CANN_ACLNN"]
    status: Literal["verified_bound", "proposed_unvalidated", "capability_gap"]
    rationale: str
