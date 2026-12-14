# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure Triton AIV and mixed AIV/Cube lowering to the shared leaf execution IR."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from math import gcd, isfinite, log2
from typing import Final, Literal

from mindie_agent.contracts.cann_abi import CANN_VERSION_TIMELINE
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.ir.bindings import (
    DieMicroarchSpec,
    DTypeCode,
    ModelingError,
    PrimitiveId,
    ResolvedHardwareEnv,
    StridedColdSurfacePoint,
)
from mindie_agent.sim.ir.domain_types import SealedStackState
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    ExtendedPipeName,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
    WorkUnit,
)
from mindie_agent.sim.ir.memory_ledger import LeafCapacityError
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot

from .profiles import (
    TritonDot,
    TritonProgramSpec,
    TritonProgramWork,
    TritonTransfer,
)

_MS_PER_SECOND = 1_000
_US_PER_MS = 1_000
_NS_PER_MS = 1_000_000
_NS_PER_SEC = 1_000_000_000
_BYTES_PER_GB: Final[float] = 1_000_000_000.0
_OPS_PER_TFLOP_MS = 1e9
_SINGLE_BUFFER_SLOTS: Final[Literal[1]] = 1
_DOUBLE_BUFFER_SLOTS: Final[Literal[2]] = 2
_MIX_AIV_PER_AIC_SUBBLOCKS: Final[int] = 2
_A5_SIMT_ONLY_UB_CAPACITY_BYTES: Final[int] = 120 * 1024
_ATOMIC_WORD_BYTES: Final[int] = 4
_ATOMIC_CONTENTION_CHUNK_BYTES: Final[int] = 1024
_SUBBLOCK_LOOP_CONTROL_OPS: Final[int] = 2
_SUBBLOCK_UB_PASSES: Final[int] = 2
_WAVE_SCALAR_SETUP_OPS: Final[int] = 4
_INPLACE_COPY_IMPL: Final[str] = "aclnnInplaceCopy"
_TRITON_V360_MULTIBUFFER_ARCHS: Final[frozenset[str]] = frozenset({"A3", "A5"})
_TRITON_DYNAMIC_CV_ARCHS: Final[frozenset[str]] = frozenset({"A5"})
_AIC_OWNED_PIPES: Final[frozenset[str]] = frozenset({"aic", "mte1", "mte2_aic", "fixpipe"})
_TRITON_SINGLE_BUFFER_FLAGS = frozenset({
    "triton_single_buffer", "triton_disable_double_buffer", "ascendir_single_buffer",
})
_TRITON_DOUBLE_BUFFER_FLAGS = frozenset({
    "triton_double_buffer", "ascendir_double_buffer",
})
_TRITON_DISABLE_DYNAMIC_CV_FLAGS = frozenset({"triton_disable_dynamic_cv_pipeline"})
_TRITON_ENABLE_DYNAMIC_CV_FLAGS = frozenset({"triton_enable_dynamic_cv_pipeline"})
TRITON_BUFFER_FEATURE_FLAGS: Final[frozenset[str]] = _TRITON_SINGLE_BUFFER_FLAGS | _TRITON_DOUBLE_BUFFER_FLAGS
_TRITON_DOUBLE_BUFFER_MIN_CANN_RANK = CANN_VERSION_TIMELINE["9.0"]


def resolve_triton_buffers(
    spec: TritonProgramSpec,
    hw: ResolvedHardwareEnv,
    *,
    op: PhysicalKernelOp | None = None,
    stack: SealedStackState | None = None,
) -> Literal[1, 2]:
    """Resolve triton-ascend@v3.6.0 multibuffer depth (1 or 2) from stack, arch, and flags.

    Under triton-ascend@v3.6.0 (`NPUOptions.multibuffer = True`), both A3 and A5
    enable depth-2 intra-program multibuffering by default on CANN >= 9.0.
    """
    flags = frozenset(op.abi_binding.active_feature_flags) if op is not None else frozenset()
    disable = bool(flags & _TRITON_SINGLE_BUFFER_FLAGS)
    enable = bool(flags & _TRITON_DOUBLE_BUFFER_FLAGS)
    if disable and enable:
        raise ModelingError(f"triton_conflicting_buffer_policy:{spec.implementation_id}")
    if disable:
        return _SINGLE_BUFFER_SLOTS
    if enable:
        return _DOUBLE_BUFFER_SLOTS
    if (hw.runtime_env.present
            and hw.runtime_env.value.cann_version.timeline_rank < _TRITON_DOUBLE_BUFFER_MIN_CANN_RANK):
        return _SINGLE_BUFFER_SLOTS
    if hw.soc_arch in _TRITON_V360_MULTIBUFFER_ARCHS:
        return _DOUBLE_BUFFER_SLOTS
    if (stack is not None and stack.stack_revision.present
            and stack.stack_revision.value == StackReleasePin.IDEAL_TARGET and spec.work.buffered_bytes > 0):
        return _DOUBLE_BUFFER_SLOTS
    return spec.buffers


def resolve_dynamic_cv_pipeline(
    spec: TritonProgramSpec,
    hw: ResolvedHardwareEnv,
    *,
    op: PhysicalKernelOp | None = None,
) -> bool:
    """Resolve triton-ascend@v3.6.0 `enable_dynamic_cv_pipeline` policy.

    On Ascend 950 (A5) with CANN >= 9.0, `enable_dynamic_cv_pipeline` defaults
    to True (`enable_mixed_cv=True`, `set_workspace_multibuffer=0`,
    `disable_auto_inject_block_sync=True`); on A2/A3 it defaults to False.
    """
    flags = frozenset(op.abi_binding.active_feature_flags) if op is not None else frozenset()
    disable = bool(flags & _TRITON_DISABLE_DYNAMIC_CV_FLAGS)
    enable = bool(flags & _TRITON_ENABLE_DYNAMIC_CV_FLAGS)
    if disable and enable:
        raise ModelingError(f"triton_conflicting_dynamic_cv_policy:{spec.implementation_id}")
    if disable:
        return False
    if enable:
        return hw.soc_arch in _TRITON_DYNAMIC_CV_ARCHS
    if (hw.runtime_env.present
            and hw.runtime_env.value.cann_version.timeline_rank < _TRITON_DOUBLE_BUFFER_MIN_CANN_RANK):
        return False
    return hw.soc_arch in _TRITON_DYNAMIC_CV_ARCHS


def resolve_ub_capacity_bytes(work: TritonProgramWork, arch: DieMicroarchSpec) -> int:
    """Resolve effective per-AIV UB capacity across A5's three compilation regimes.

    On A5 (`simt_supported=True`):
    - Pure SIMD (`simt_instructions == 0`): full `arch.ub_bytes` (248 KiB)
    - Mixed SIMD+SIMT template (`simt > 0` and SIMD ops `> 0`): `arch.ub_bytes - simt_ub_carveout_bytes` (216 KiB)
    - Pure SIMT (`simt > 0` and SIMD ops `== 0`): `min(arch.ub_bytes, 120 KiB)`
    On A2/A3 (`simt_supported=False`): full `arch.ub_bytes` (192 KiB).
    """
    if not arch.simt_supported or work.simt_instructions <= 0:
        return arch.ub_bytes
    has_simd = bool(work.vector_ops or work.reduction_ops or work.sfu_ops or work.epilogue_ops)
    if has_simd:
        return arch.ub_bytes - arch.simt_ub_carveout_bytes
    return min(arch.ub_bytes, _A5_SIMT_ONLY_UB_CAPACITY_BYTES)


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def _aligned_bytes(access: TritonTransfer, granule: int) -> int:
    rows, size = access.rows, access.row_bytes
    if access.pattern == "contiguous":
        return _ceil_div(rows * size, granule) * granule
    if access.pattern == "indirect":
        return rows * _ceil_div(size, granule) * granule
    stride = access.stride_bytes
    # Count the union of touched sectors, excluding the shared boundary
    # sector and sectors that fall entirely between neighboring rows.
    first_row = _ceil_div(size, granule)
    if rows == 1:
        return first_row * granule
    period = min(rows - 1, granule // gcd(stride, granule))
    increments = tuple(
        _ceil_div(row * stride + size, granule)
        - max(row * stride // granule, _ceil_div((row - 1) * stride + size, granule))
        for row in range(1, period + 1)
    )
    cycles, tail = divmod(rows - 1, period)
    return (first_row + cycles * sum(increments) + sum(increments[:tail])) * granule


def _interpolate_rate(points: Sequence[tuple[float, float]], target: float) -> float:
    if target <= points[0][0]:
        return points[0][1]
    for (lo, low_rate), (hi, high_rate) in pairwise(points):
        if hi > lo and target < hi:
            fraction = (target - lo) / (hi - lo)
            return low_rate + fraction * (high_rate - low_rate)
    return points[-1][1]


def _strided_cold_rate(
    surface: tuple[StridedColdSurfacePoint, ...], row_bytes: int, stride_bytes: int,
) -> float:
    if not surface or row_bytes <= 0 or stride_bytes <= 0:
        return 0.0
    points = [point for point in surface if point.l2_cached and point.stride_bytes > 0 and point.bps_p50 > 0.0]
    if not points:
        points = [point for point in surface if point.stride_bytes > 0 and point.bps_p50 > 0.0]
    if not points:
        return 0.0
    curves: dict[int, list[tuple[float, float]]] = {}
    for point in points:
        curves.setdefault(point.row_bytes, []).append((log2(point.stride_bytes), point.bps_p50))
    log_stride = log2(stride_bytes)
    row_rates: list[tuple[float, float]] = []
    rate = 0.0
    for width, curve in sorted(curves.items()):
        rate = max(rate, _interpolate_rate(sorted(curve), log_stride))
        row_rates.append((float(width), rate))
    return _interpolate_rate(row_rates, float(row_bytes))


def _address_issues(accesses: tuple[TritonTransfer, ...]) -> int:
    return sum(access.rows * ((access.pattern == "indirect") + (access.index_bytes == 8)
                              + access.masked) * access.bank_conflict_degree for access in accesses)


def _active_cores(partition: tuple[int, ...], installed: int, pipe: str) -> tuple[int, ...]:
    if len(set(partition)) != len(partition) or any(not 0 <= core < installed for core in partition):
        raise ModelingError(f"triton_invalid_core_partition:{pipe}")
    return partition or tuple(range(installed))


def _has_pre_dot_aiv_work(work: TritonProgramWork) -> bool:
    return bool(work.vector_ops or work.reduction_ops or work.sfu_ops or work.simt_instructions)


def _has_post_dot_aiv_work(work: TritonProgramWork) -> bool:
    return bool(work.epilogue_ops or work.writes)


@dataclass(frozen=True, slots=True)
class _DotStorage:
    spill: bool
    gm_source: bool
    handoff_bytes: int
    ub_bytes: int


@dataclass(frozen=True, slots=True)
class _ProgramStorage:
    ub_bytes: int
    dots: tuple[_DotStorage, ...]
    effective_buffers: Literal[1, 2] = _SINGLE_BUFFER_SLOTS
    subblocks: int = 1
    ub_spill_bytes: int = 0

    @property
    def spill_bytes(self) -> int:
        return self.ub_spill_bytes + max((dot.handoff_bytes for dot in self.dots if dot.spill), default=0)


@dataclass(frozen=True, slots=True)
class _Launch:
    spec: TritonProgramSpec
    hw: ResolvedHardwareEnv
    arch: DieMicroarchSpec
    stream: StreamOverlapContract
    die: int
    aiv: tuple[int, ...]
    aic: tuple[int, ...]
    buffers: Literal[1, 2]
    dynamic_cv_pipeline: bool = False

    @property
    def is_mix(self) -> bool:
        return bool(self.spec.work.dots)

    @property
    def wave_width(self) -> int:
        # triton-ascend@v3.6.0 driver.py:969 caps mix launches at aic_count
        # and binds 2 AIV sub-blocks per AIC via auto_bind_sub_block.
        return len(self.aic) if self.is_mix else len(self.aiv)

    def aic_units(self, programs: int) -> tuple[int, ...]:
        return self.aic[:min(len(self.aic), max(0, programs))]

    def aiv_units(self, programs: int) -> tuple[int, ...]:
        if programs <= 0:
            return ()
        scale = _MIX_AIV_PER_AIC_SUBBLOCKS if self.is_mix else 1
        return self.aiv[:min(len(self.aiv), programs * scale)]

    def pipe_placement(self, pipe: PipeName, programs: int) -> PipePlacement:
        units = self.aic_units(programs) if pipe in _AIC_OWNED_PIPES else self.aiv_units(programs)
        return PipePlacement(pipe, units)

    @property
    def vector_ops_per_ms(self) -> float:
        peak = next((rate for name, rate in reversed(self.hw.vector_peaks_tflops) if name == "vector"), 0.0)
        rate = peak * _OPS_PER_TFLOP_MS
        if not isfinite(rate) or rate <= 0:
            raise ModelingError("triton_vector_service_rate_required")
        return rate

    @property
    def l2_capacity(self) -> int:
        return int(self.arch.l2_bytes * self.arch.l2_effective_fraction)

    def storage(self, work: TritonProgramWork) -> _ProgramStorage:
        available = resolve_ub_capacity_bytes(work, self.arch)
        if available <= 0:
            raise LeafCapacityError(f"triton_ub_unavailable:{self.spec.implementation_id}:{available}")
        effective_buffers: Literal[1, 2] = self.buffers
        required_ub = work.ub_working_bytes + (effective_buffers - 1) * work.buffered_bytes
        if required_ub > available and effective_buffers > _SINGLE_BUFFER_SLOTS:
            # Degrade intra-program multibuffering (2 -> 1) before spilling UB.
            effective_buffers = _SINGLE_BUFFER_SLOTS
            required_ub = work.ub_working_bytes
        subblocks = 1
        ub_spill_bytes = 0
        ub = required_ub
        if required_ub > available:
            # AscendIR automatically decomposes over-UB program blocks into
            # sequential subblocks, spilling excess live bytes through workspace.
            subblocks = _ceil_div(required_ub, available)
            ub_spill_bytes = required_ub - available
            ub = available
        gm_source = not _has_pre_dot_aiv_work(work)
        post_aiv = _has_post_dot_aiv_work(work)
        ws_buffer_slots = _SINGLE_BUFFER_SLOTS if self.dynamic_cv_pipeline else effective_buffers
        dots: list[_DotStorage] = []
        for dot in work.dots:
            left, right = dot.operand_bytes
            for pool, size, capacity in (("l1", left + right, self.arch.l1_bytes),
                                         ("l0a", left, self.arch.l0a_bytes), ("l0b", right, self.arch.l0b_bytes),
                                         ("l0c", dot.accumulator_bytes, self.arch.l0c_bytes)):
                if size > capacity:
                    raise LeafCapacityError(f"triton_dot_capacity_exceeded:{pool}:{size}>{capacity}")
            operand_handoff = 0 if gm_source else left + right
            accum_handoff = dot.accumulator_bytes if post_aiv else 0
            handoff = operand_handoff + accum_handoff
            resident = required_ub + handoff * ws_buffer_slots
            if resident > available and effective_buffers > _SINGLE_BUFFER_SLOTS:
                effective_buffers = _SINGLE_BUFFER_SLOTS
                required_ub = work.ub_working_bytes
                ws_buffer_slots = _SINGLE_BUFFER_SLOTS
                resident = required_ub + handoff
                if ub_spill_bytes == 0:
                    ub = required_ub
            direct_ok = (
                (gm_source or self.arch.has_ub_to_l1)
                and (not post_aiv or self.arch.has_l0c_to_ub)
            )
            spill = bool(handoff) and (subblocks > 1 or resident > available or not direct_ok)
            if spill:
                # Stream handoff operands/accumulator through a sector-sized
                # UB slot reused between GM transfers.
                slot_bytes = self.arch.l2_sector_bytes * effective_buffers
                if slot_bytes > available:
                    raise LeafCapacityError(f"triton_dot_spill_ub_capacity_exceeded:{slot_bytes}>{available}")
                needed = required_ub + slot_bytes
                if needed > available:
                    subblocks = max(subblocks, _ceil_div(needed, available))
                    ub_spill_bytes = max(ub_spill_bytes, needed - available)
                    resident = available
                else:
                    resident = needed
            dots.append(_DotStorage(spill, gm_source, handoff, resident))
        return _ProgramStorage(
            max((dot.ub_bytes for dot in dots), default=ub), tuple(dots),
            effective_buffers=effective_buffers, subblocks=subblocks, ub_spill_bytes=ub_spill_bytes,
        )

    def access(self, transfer: TritonTransfer, programs: int, direction: Literal["read", "write"],
               pipe: PipeName, *, hits: int = 0) -> DirectionalHbmAccess:
        sector = self.arch.l2_sector_bytes
        aligned = _aligned_bytes(transfer, sector)
        burst = _aligned_bytes(transfer, self.arch.hbm_burst_granule_bytes)
        return DirectionalHbmAccess(
            self.die, direction, transfer.rows * transfer.row_bytes * programs,
            aligned * programs, aligned * hits, aligned * (programs - hits), sector,
            burst * (programs - hits), pipe, operand_port=transfer.operand_port,
        )

    def shared_l2_working_set(self) -> int:
        if not self.spec.shared_read.present:
            return 0
        shared = self.spec.shared_read.value
        if shared.programs_per_row == 1 or self.hw.l2_service_bytes_per_s <= 0:
            return 0
        # Every concurrently touched coefficient row must fit. A row reused by
        # the next wave can then stay hot after the preceding wave drains.
        row = _ceil_div(shared.row_bytes, self.arch.l2_line_bytes) * self.arch.l2_line_bytes
        width = min(self.spec.grid_programs, self.wave_width)
        groups = min(_ceil_div(self.spec.grid_programs, shared.programs_per_row),
                     _ceil_div(width - 1, shared.programs_per_row) + 1)
        size = row * groups
        return size if size <= self.l2_capacity else 0

    def _calibrated_pipe_per_core(self, pipe: PipeName, nominal_per_core: float) -> float:
        if pipe == "mte2_aiv":
            measured = self.hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core")
            return min(nominal_per_core, measured.value) if measured.found else nominal_per_core
        if pipe == "mte2_aic":
            measured = self.hw.primitive_band("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core")
            return min(nominal_per_core, measured.value) if measured.found else nominal_per_core
        if pipe == "mte3":
            measured = self.hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
            return min(nominal_per_core, measured.value) if measured.found else nominal_per_core
        return nominal_per_core

    def copy_cap(self, pipe: PipeName, programs: int) -> tuple[PipeCapTerm, ...]:
        rates = dict(self.arch.pipe_rates_per_s)
        if rates.get(pipe, 0.0) <= 0:
            return ()
        if pipe in _AIC_OWNED_PIPES:
            installed = self.arch.aic_count
            active = len(self.aic_units(programs))
        else:
            installed = self.arch.aiv_count
            active = len(self.aiv_units(programs))
        if active <= 0 or installed <= 0:
            return ()
        nominal_per_core = self.arch.chip_pipe_rate(pipe) / installed
        per_core = self._calibrated_pipe_per_core(pipe, nominal_per_core)
        return (PipeCapTerm(pipe, per_core * active / _MS_PER_SECOND),)

    def _hbm_copy_caps(
        self, items: tuple[tuple[TritonTransfer, DirectionalHbmAccess], ...], programs: int,
    ) -> tuple[PipeCapTerm, ...]:
        by_dir: dict[Literal["read", "write"], list[tuple[TritonTransfer, DirectionalHbmAccess]]] = {
            "read": [], "write": [],
        }
        for transfer, access in items:
            if access.dram_service_bytes > 0:
                by_dir[access.direction].append((transfer, access))
        caps: list[PipeCapTerm] = []
        for direction, group in by_dir.items():
            if not group:
                continue
            metric = "hbm_read_bytes_per_s" if direction == "read" else "hbm_write_bytes_per_s"
            nominal_gbps = self.arch.hbm_read_gbps if direction == "read" else self.arch.hbm_write_gbps
            base_bps = self.hw.primitive_band("P01_datacopy", metric).value_or(nominal_gbps * _BYTES_PER_GB)
            if direction == "read" and all(access.copy_pipe == "mte2_aic" for _, access in group):
                active_aic = len(self.aic_units(programs))
                if active_aic > 0:
                    cold_aic = self.hw.cold_aic_hbm_bw(active_aic)
                    if cold_aic.found:
                        base_bps = min(base_bps, cold_aic.value) if base_bps > 0 else cold_aic.value
            if base_bps <= 0.0:
                continue
            total_dram = 0.0
            total_sec = 0.0
            for transfer, access in group:
                rate_bps = base_bps
                if transfer.pattern == "indirect":
                    gather = self.hw.gather_cold_bw(transfer.row_bytes, scatter=(direction == "write"))
                    if gather.found:
                        rate_bps = min(rate_bps, gather.value)
                elif transfer.pattern == "strided" and transfer.rows > 1 and transfer.stride_bytes > transfer.row_bytes:
                    strided = _strided_cold_rate(
                        self.hw.primitive_binding.strided_cold_surface, transfer.row_bytes, transfer.stride_bytes,
                    )
                    if strided > 0.0:
                        rate_bps = min(rate_bps, strided)
                total_dram += access.dram_service_bytes
                total_sec += access.dram_service_bytes / rate_bps
            if total_dram > 0.0 and total_sec > 0.0:
                hbm_pipe: PipeName = "hbm_r" if direction == "read" else "hbm_w"
                caps.append(PipeCapTerm(hbm_pipe, (total_dram / total_sec) / _MS_PER_SECOND))
        return tuple(caps)

    def copy_stage(
        self, name: str, items: tuple[tuple[TritonTransfer, DirectionalHbmAccess], ...], programs: int,
    ) -> LeafStageSpec:
        # Directional access owns both copy and DRAM service. Work totals are
        # computed from these records after the stage schedule is assembled.
        accesses = tuple(access for _, access in items)
        pipes = {access.copy_pipe: None for access in accesses}
        pipe_caps = tuple(cap for pipe in pipes for cap in self.copy_cap(pipe, programs))
        hbm_caps = self._hbm_copy_caps(items, programs)
        placement = tuple(self.pipe_placement(pipe, programs) for pipe in pipes)
        return LeafStageSpec(
            name, caps=pipe_caps + hbm_caps, placement=placement,
            hbm_accesses=accesses, stream_id=self.stream.stream_id,
        )

    def vector_stage(self, name: str, counts: tuple[tuple[int, int], ...], primitive: PrimitiveId,
                     metric: str, *, precision: Literal[DTypeCode.FP32] | None = None,
                     simt: bool = False) -> LeafStageSpec | None:
        total: float = sum(issued * programs for issued, programs in counts)
        if not total:
            return None
        active_programs = sum(programs for _, programs in counts)
        aiv_cores = self.aiv_units(active_programs)
        generic_per_ms = self.vector_ops_per_ms
        peak_per_aiv = generic_per_ms * _MS_PER_SECOND / self.arch.aiv_count
        measured = self.hw.primitive_band(primitive, metric)
        band = measured.value if measured.found else None
        dtype_ops: tuple[tuple[ComputePrecision, float], ...] = ()
        if simt:
            if not self.arch.simt_supported:
                raise ModelingError("triton_simt_unsupported")
            if band is None:
                capacity = self.hw.primitive_band(primitive, "simt_ops_per_s_per_aiv", stat="certified_upper_capacity")
                band = capacity.value if capacity.found else None
            # A warp instruction issues at most once per cycle in the absence
            # of a measured P11 rate. The replay row uses equivalent vector work.
            band = band or self.arch.clock_hz
            if not isfinite(band) or band <= 0:
                raise ModelingError("triton_simt_service_rate_required")
            total *= peak_per_aiv / band
            longest = max(issued for issued, _ in counts) * peak_per_aiv / band
            per_aiv_ms = peak_per_aiv / _MS_PER_SECOND
        else:
            precision_peak = next((peak for name, peak in reversed(self.hw.vector_peaks_tflops)
                                   if name == precision), 0.0)
            precision_per_ms = precision_peak * _OPS_PER_TFLOP_MS
            scale = generic_per_ms / precision_per_ms if precision_per_ms > 0 else 1.0
            if precision is DTypeCode.FP32 and precision_per_ms > 0:
                dtype_ops = (("fp32", total),)
            longest = max(issued for issued, _ in counts)
            per_aiv_ms = min(peak_per_aiv / scale, band or peak_per_aiv) / _MS_PER_SECOND
        subblock_factor = len(aiv_cores) / active_programs if active_programs > 0 else 1.0
        effective_units = min(float(len(self.aiv)), (total / longest) * subblock_factor)
        cap = effective_units * per_aiv_ms
        if not simt:
            total *= scale
            cap *= scale
        return LeafStageSpec(
            name, ResourceWorkTerms(aiv_ops=total, aiv_ops_by_dtype=dtype_ops),
            caps=(PipeCapTerm("aiv", cap),), placement=(PipePlacement("aiv", aiv_cores),),
            stream_id=self.stream.stream_id,
        )

    def scalar_stage(self, name: str, instructions: int, programs: int) -> Iterator[LeafStageSpec]:
        if instructions:
            if not isfinite(self.arch.clock_hz) or self.arch.clock_hz <= 0:
                raise ModelingError("triton_scalar_clock_required")
            yield LeafStageSpec(
                name, latency_ms=instructions * _MS_PER_SECOND / self.arch.clock_hz,
                keep_empty=True, placement=(PipePlacement("aiv", self.aiv_units(programs)),),
                stream_id=self.stream.stream_id,
            )

    def atomic_rmw_stage(
        self, name: str, work: tuple[tuple[TritonProgramWork, int], ...], programs: int,
    ) -> Iterator[LeafStageSpec]:
        total_updates = sum(program.atomic_updates * count for program, count in work)
        if total_updates <= 0:
            return
        logical_bytes = total_updates * _ATOMIC_WORD_BYTES
        sector = self.arch.l2_sector_bytes
        aligned_bytes = _ceil_div(logical_bytes, sector) * sector
        # Bill 1x logical atomic payload against P04.atomic_rmw_bytes_per_s
        # without read+write double-counting.
        access = DirectionalHbmAccess(
            self.die, "write", logical_bytes, aligned_bytes, 0, aligned_bytes,
            sector, float(logical_bytes), "mte3",
        )
        atomic_bps = self.hw.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s").value_or(0.0)
        if atomic_bps <= 0.0:
            atomic_bps = next(
                (rate for mode, rate in self.arch.service_mode_rates_per_s if mode == "hbm_atomic_rmw"),
                0.0,
            )
        if atomic_bps <= 0.0:
            atomic_bps = self.hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s").value_or(
                self.arch.hbm_write_gbps * _BYTES_PER_GB,
            )
        aiv_cores = self.aiv_units(programs)
        caps = self.copy_cap("mte3", programs)
        if atomic_bps > 0.0:
            caps += (PipeCapTerm("hbm_w", atomic_bps / _MS_PER_SECOND),)
        max_contention = max(program.atomic_contention for program, _ in work)
        contention_ms = 0.0
        if max_contention > 1:
            cont_ns = self.hw.primitive_band("P04_mte3_store", "atomic_contention_ns_per_core_1kib").value_or(0.0)
            if cont_ns > 0.0:
                kib = max(1.0, logical_bytes / _ATOMIC_CONTENTION_CHUNK_BYTES)
                contention_ms = (max_contention - 1) * len(aiv_cores) * kib * cont_ns / _NS_PER_MS
            elif isfinite(self.arch.clock_hz) and self.arch.clock_hz > 0:
                contention_ms = max(p.atomic_updates * (p.atomic_contention - 1) for p, _ in work) * _MS_PER_SECOND / self.arch.clock_hz
        yield LeafStageSpec(
            name, latency_ms=contention_ms, caps=caps,
            placement=(PipePlacement("mte3", aiv_cores),),
            hbm_accesses=(access,), stream_id=self.stream.stream_id,
        )

    def _cv_sync_ms(self, *, spill: bool = False) -> float:
        if (
            not spill
            and self.dynamic_cv_pipeline
            and self.hw.dispatch_envelope.present
            and self.hw.dispatch_envelope.value.mode4_supported
        ):
            mode4 = self.hw.primitive_band("P13_crosscore_sync", "mode4_intra_block_ns")
            if mode4.found:
                return mode4.value / _NS_PER_MS
        return self.hw.dispatch_envelope.value.paired_sync_ms if self.hw.dispatch_envelope.present else 0.0

    def _p12_sync_terms_ns(self) -> tuple[float, float, float]:
        if not isfinite(self.arch.clock_hz) or self.arch.clock_hz <= 0:
            raise ModelingError("triton_scalar_clock_required")
        flag_ns = self.hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0.0)
        mte2_v_ns = self.hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(flag_ns)
        v_mte3_ns = self.hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(flag_ns)
        barrier = self.hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns")
        barrier_ns = barrier.value if barrier.found else _NS_PER_SEC / self.arch.clock_hz
        return mte2_v_ns, barrier_ns, v_mte3_ns

    def dot_stages(
        self, name: str, dot: TritonDot, storage: _DotStorage, width: int, *, post_aiv: bool,
    ) -> Iterator[LeafStageSpec]:
        left, right = (TritonTransfer(1, size) for size in dot.operand_bytes)
        accumulator = TritonTransfer(1, dot.accumulator_bytes)
        aic_cores = self.aic_units(width)
        aiv_cores = self.aiv_units(width)
        shells, last = divmod(width, len(self.aic))
        cube_slots = shells + bool(last)
        self.hw.native_cube_peak_tflops(dot.operand_dtype)
        sync_ms = self._cv_sync_ms(spill=storage.spill)
        if storage.gm_source:
            # GM-sourced operands load directly into L1 via MTE2_AIC (zero phantom MTE3).
            yield self.copy_stage(
                f"{name}_load_operands",
                tuple((transfer, self.access(transfer, width, "read", "mte2_aic")) for transfer in (left, right)),
                width,
            )
        elif storage.spill:
            yield self.copy_stage(
                f"{name}_stage_operands",
                tuple((transfer, self.access(transfer, width, "write", "mte3")) for transfer in (left, right)),
                width,
            )
            yield LeafStageSpec(
                f"{name}_aiv_to_aic", latency_ms=sync_ms, keep_empty=True,
                placement=(PipePlacement("aiv", aiv_cores), PipePlacement("aic", aic_cores)),
                stream_id=self.stream.stream_id,
            )
            yield self.copy_stage(
                f"{name}_load_operands",
                tuple((transfer, self.access(transfer, width, "read", "mte2_aic")) for transfer in (left, right)),
                width,
            )
        else:
            yield LeafStageSpec(
                f"{name}_ub_to_l1", ResourceWorkTerms(mte3_bytes=width * (left.row_bytes + right.row_bytes)),
                caps=self.copy_cap("mte3", width), placement=(PipePlacement("mte3", aiv_cores),),
                stream_id=self.stream.stream_id,
            )
            yield LeafStageSpec(
                f"{name}_aiv_to_aic", latency_ms=sync_ms, keep_empty=True,
                placement=(PipePlacement("aiv", aiv_cores), PipePlacement("aic", aic_cores)),
                stream_id=self.stream.stream_id,
            )
        yield LeafStageSpec(
            f"{name}_l1_to_l0", ResourceWorkTerms(mte1_bytes=width * (left.row_bytes + right.row_bytes)),
            caps=self.copy_cap("mte1", width), placement=(PipePlacement("mte1", aic_cores),),
            stream_id=self.stream.stream_id,
        )
        yield LeafStageSpec(
            f"{name}_cube_fp32_accum", ResourceWorkTerms(aic_flops=((dot.operand_dtype, dot.flops * width),)),
            caps=(PipeCapTerm("aic", width / (cube_slots * self.arch.aic_count)),),
            placement=(PipePlacement("aic", aic_cores),),
            stream_id=self.stream.stream_id,
        )
        if not post_aiv:
            yield self.copy_stage(
                f"{name}_store_accumulator",
                ((accumulator, self.access(accumulator, width, "write", "fixpipe")),),
                width,
            )
            return
        if storage.spill:
            yield self.copy_stage(
                f"{name}_spill_accumulator",
                ((accumulator, self.access(accumulator, width, "write", "fixpipe")),),
                width,
            )
            yield LeafStageSpec(
                f"{name}_aic_to_aiv", latency_ms=sync_ms, keep_empty=True,
                placement=(PipePlacement("aic", aic_cores), PipePlacement("aiv", aiv_cores)),
                stream_id=self.stream.stream_id,
            )
            yield self.copy_stage(
                f"{name}_reload_accumulator",
                ((accumulator, self.access(accumulator, width, "read", "mte2_aiv")),),
                width,
            )
        else:
            yield LeafStageSpec(
                f"{name}_l0c_to_ub", ResourceWorkTerms(fixpipe_bytes=width * accumulator.row_bytes),
                caps=self.copy_cap("fixpipe", width), placement=(PipePlacement("fixpipe", aic_cores),),
                stream_id=self.stream.stream_id,
            )
            yield LeafStageSpec(
                f"{name}_aic_to_aiv", latency_ms=sync_ms, keep_empty=True,
                placement=(PipePlacement("aic", aic_cores), PipePlacement("aiv", aiv_cores)),
                stream_id=self.stream.stream_id,
            )

    def subblock_stages(
        self, name: str, pairs: tuple[tuple[TritonProgramWork, _ProgramStorage, int], ...], width: int,
    ) -> Iterator[LeafStageSpec]:
        if not any(storage.subblocks > 1 for _, storage, _ in pairs):
            return
        spill_writes = tuple(
            (transfer, self.access(transfer, count, "write", "mte3"))
            for _, storage, count in pairs if storage.ub_spill_bytes > 0
            for transfer in (TritonTransfer(1, storage.ub_spill_bytes),)
        )
        if spill_writes:
            yield self.copy_stage(f"{name}_ub_spill", spill_writes, width)
        total_spill = sum(storage.ub_spill_bytes * count for _, storage, count in pairs if storage.ub_spill_bytes > 0)
        rates = dict(self.arch.pipe_rates_per_s)
        aiv_cores = self.aiv_units(width)
        active = Slot.of(max(1, len(aiv_cores)))
        extended: list[PipeWorkTerm] = []
        caps: list[PipeCapTerm] = []
        placement: list[PipePlacement] = []
        ub_transfer_ms = 0.0
        if total_spill > 0:
            if "ub_read_bytes" in rates and "ub_write_bytes" in rates:
                ub_pipes: tuple[ExtendedPipeName, ...] = ("ub_read_bytes", "ub_write_bytes")
                for pipe in ub_pipes:
                    extended.append(PipeWorkTerm(pipe, total_spill, "bytes"))
                    caps.append(PipeCapTerm(pipe, self.arch.chip_pipe_rate(pipe, active_units=active) / _MS_PER_SECOND))
                    placement.append(PipePlacement(pipe, aiv_cores))
            else:
                ub_rate = self.hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv")
                if ub_rate.found and ub_rate.value > 0:
                    ub_transfer_ms = (
                        _SUBBLOCK_UB_PASSES * total_spill / (len(aiv_cores) * ub_rate.value) * _MS_PER_SECOND
                    )
        if not placement:
            placement.append(PipePlacement("aiv", aiv_cores))
        extra_subblocks = max(storage.subblocks - 1 for _, storage, _ in pairs)
        mte2_v_ns, barrier_ns, v_mte3_ns = self._p12_sync_terms_ns()
        sync_ms = extra_subblocks * (mte2_v_ns + barrier_ns + v_mte3_ns) / _NS_PER_MS
        scalar_ops = max(
            (storage.subblocks - 1) * (len(program.reads) + len(program.writes) + _SUBBLOCK_LOOP_CONTROL_OPS)
            for program, storage, _ in pairs if storage.subblocks > 1
        )
        scalar_ms = scalar_ops * _MS_PER_SECOND / self.arch.clock_hz
        yield LeafStageSpec(
            f"{name}_ub_subblock_schedule", ResourceWorkTerms(extended=tuple(extended)),
            latency_ms=sync_ms + scalar_ms + ub_transfer_ms, caps=tuple(caps),
            placement=tuple(placement), keep_empty=True, stream_id=self.stream.stream_id,
        )
        spill_reads = tuple(
            (transfer, self.access(transfer, count, "read", "mte2_aiv"))
            for _, storage, count in pairs if storage.ub_spill_bytes > 0
            for transfer in (TritonTransfer(1, storage.ub_spill_bytes),)
        )
        if spill_reads:
            yield self.copy_stage(f"{name}_ub_reload", spill_reads, width)

    def _intracore_sync_stage(
        self,
        name: str,
        work: tuple[tuple[TritonProgramWork, int], ...],
        width: int,
        *,
        has_load: bool,
        compute_stages: int,
        has_store: bool,
    ) -> LeafStageSpec | None:
        if not (has_load or compute_stages or has_store):
            return None
        mte2_v_ns, barrier_ns, v_mte3_ns = self._p12_sync_terms_ns()
        sync_ns = 0.0
        if has_load and (compute_stages or has_store):
            sync_ns += mte2_v_ns
        if compute_stages > 0:
            sync_ns += compute_stages * barrier_ns
        if has_store and (compute_stages or has_load):
            sync_ns += v_mte3_ns
        transfer_count = max((len(program.reads) + len(program.writes) for program, _ in work), default=0)
        scalar_ms = (transfer_count + _WAVE_SCALAR_SETUP_OPS) * _MS_PER_SECOND / self.arch.clock_hz
        total_ms = sync_ns / _NS_PER_MS + scalar_ms
        if total_ms <= 0.0:
            return None
        return LeafStageSpec(
            f"{name}_intracore_sync",
            latency_ms=total_ms,
            keep_empty=True,
            placement=(PipePlacement("aiv", self.aiv_units(width)),),
            stream_id=self.stream.stream_id,
        )

    def wave_stages(self, name: str, width: int, shared_hits: int, main_storage: _ProgramStorage,
                    tail_storage: _ProgramStorage | None = None) -> Iterable[LeafStageSpec]:
        spec = self.spec
        regular = width - (tail_storage is not None)
        pairs: tuple[tuple[TritonProgramWork, _ProgramStorage, int], ...] = (
            ((spec.work, main_storage, regular),) if regular else ()
        )
        if spec.tail_work.present and tail_storage is not None:
            pairs += ((spec.tail_work.value, tail_storage, 1),)
        work: tuple[tuple[TritonProgramWork, int], ...] = tuple((program, count) for program, _, count in pairs)
        reads = tuple(
            (transfer, self.access(transfer, count, "read", "mte2_aiv"))
            for program, count in work for transfer in program.reads if transfer.pattern != "indirect"
        )
        if spec.shared_read.present:
            shared_transfer = TritonTransfer(1, spec.shared_read.value.row_bytes)
            reads += ((shared_transfer, self.access(shared_transfer, width, "read", "mte2_aiv", hits=shared_hits)),)
        if reads:
            yield self.copy_stage(f"{name}_load", reads, width)
        yield from self.scalar_stage(
            f"{name}_scalar_address", max(p.scalar_ops + _address_issues(p.reads) for p, _ in work), width,
        )
        gathers = tuple(
            (transfer, self.access(transfer, count, "read", "mte2_aiv"))
            for program, count in work for transfer in program.reads if transfer.pattern == "indirect"
        )
        if gathers:
            yield self.copy_stage(f"{name}_gather", gathers, width)
        precision = spec.work.vector_precision.value if spec.work.vector_precision.present else None
        compute_stages = 0
        for stage in (
            self.vector_stage(f"{name}_vector", tuple((p.vector_ops, n) for p, n in work),
                              "P07_vec_alu", "vec_alu_ops_per_s_per_aiv", precision=precision),
            self.vector_stage(f"{name}_reduce", tuple((p.reduction_ops, n) for p, n in work),
                              "P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv", precision=precision),
            self.vector_stage(f"{name}_sfu", tuple((p.sfu_ops, n) for p, n in work),
                              "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv", precision=precision),
            self.vector_stage(f"{name}_simt", tuple((p.simt_instructions, n) for p, n in work),
                              "P11_simt", "simt_warp_instructions_per_s_per_aiv", simt=True),
        ):
            if stage is not None:
                compute_stages += 1
                yield stage
        post_aiv = any(_has_post_dot_aiv_work(program) for program, _ in work)
        for idx, (dot, storage) in enumerate(zip(spec.work.dots, main_storage.dots, strict=True)):
            for repeat in range(dot.repeats):
                # If the short tile affects residency, keep its handoff on the
                # same path as the rest of the wave and reserve that path's GM bytes.
                if tail_storage is not None and not storage.spill and tail_storage.dots[idx].spill:
                    storage = tail_storage.dots[idx]
                yield from self.dot_stages(f"{name}_dot{idx}_{repeat}", dot, storage, width, post_aiv=post_aiv)
        yield from self.subblock_stages(name, pairs, width)
        if (epilogue := self.vector_stage(f"{name}_epilogue", tuple((p.epilogue_ops, n) for p, n in work),
                                          "P07_vec_alu", "vec_alu_ops_per_s_per_aiv", precision=precision)) is not None:
            compute_stages += 1
            yield epilogue
        yield from self.scalar_stage(f"{name}_scalar_store", max(_address_issues(p.writes) for p, _ in work), width)
        has_atomics = any(program.atomic_updates > 0 for program, _ in work)
        yield from self.atomic_rmw_stage(f"{name}_atomic_rmw", work, width)
        writes = tuple(
            (transfer, self.access(transfer, count, "write", "mte3"))
            for program, count in work for transfer in program.writes
        )
        if writes:
            yield self.copy_stage(f"{name}_store", writes, width)
        if (sync_stage := self._intracore_sync_stage(
            name, work, width, has_load=bool(reads or gathers), compute_stages=compute_stages,
            has_store=bool(writes or has_atomics),
        )) is not None:
            yield sync_stage

    def waves(self, main: _ProgramStorage, tail: _ProgramStorage | None) -> tuple[TileWaveSpec, ...]:
        width = self.wave_width
        full, last = divmod(self.spec.grid_programs - (tail is not None), width)
        if tail is not None:
            last += 1
        shared = self.spec.shared_read
        group = shared.value.programs_per_row if shared.present and self.shared_l2_working_set() else 1
        # Full waves repeat after their launch width realigns with the shared
        # row boundaries. Put the exact repeating sequence in one phase.
        period = group // gcd(width, group)
        cycles, remainder = divmod(full, period)

        def stages(start: int, count: int, cohort_width: int,
                   tail_storage: _ProgramStorage | None = None) -> tuple[LeafStageSpec, ...]:
            result: list[LeafStageSpec] = []
            for i in range(count):
                first = start + i * cohort_width
                cold_rows = _ceil_div(first + cohort_width, group) - _ceil_div(first, group)
                result.extend(self.wave_stages(f"wave{i}", cohort_width, cohort_width - cold_rows, main, tail_storage))
            return tuple(result)

        owner = self.aic[0] if self.is_mix else self.aiv[0]
        waves: list[TileWaveSpec] = []
        for wave_stages, repeats in (
            (stages(0, period, width) if cycles else (), cycles),
            (stages(0, remainder, width), 1),
            (stages(full * width, 1, last, tail) if last else (), 1),
        ):
            if wave_stages:
                edges = tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(wave_stages))
                phase = WavePhaseSpec("triton_grid", wave_stages, edges, repeat_count=repeats)
                # Non-persistent STARS program waves execute sequentially per core
                # without cross-wave UB ping-pong (`slots_depth = 1`).
                waves.append(TileWaveSpec(len(waves), (owner,), (phase,), slots_depth=_SINGLE_BUFFER_SLOTS))
        return tuple(waves)


def _work_totals(waves: tuple[TileWaveSpec, ...]) -> tuple[ResourceWorkTerms, MemoryFootprintDelta]:
    cube: defaultdict[ComputePrecision, float] = defaultdict(int)
    copy: defaultdict[PipeName, float] = defaultdict(int)
    extended: defaultdict[tuple[ExtendedPipeName, WorkUnit], float] = defaultdict(float)
    vector: float = 0
    hits = misses = read = write = 0
    for wave in waves:
        for stage, count in wave.stage_runs():
            work = stage.work
            for dtype, flops in work.aic_flops:
                cube[dtype] += flops * count
            vector += work.aiv_ops * count
            copy["mte1"] += work.mte1_bytes * count
            copy["mte3"] += work.mte3_bytes * count
            copy["fixpipe"] += work.fixpipe_bytes * count
            for term in work.extended:
                extended[term.pipe, term.unit] += term.amount * count
            for access in stage.hbm_accesses:
                copy[access.copy_pipe] += access.aligned_bytes * count
                hits += access.hit_bytes * count
                misses += access.miss_bytes * count
                if access.direction == "read":
                    read += round(access.dram_service_bytes) * count
                else:
                    write += round(access.dram_service_bytes) * count
    extended_terms = tuple(
        PipeWorkTerm(pipe, amount, unit) for (pipe, unit), amount in sorted(extended.items())
    )
    return ResourceWorkTerms(
        aic_flops=tuple(sorted(cube.items())), aiv_ops=vector, mte1_bytes=copy["mte1"],
        mte2_aic_bytes=copy["mte2_aic"], mte2_aiv_bytes=copy["mte2_aiv"], mte3_bytes=copy["mte3"],
        fixpipe_bytes=copy["fixpipe"], hbm_read_bytes=read, hbm_write_bytes=write, l2_bytes=hits,
        extended=extended_terms,
    ), MemoryFootprintDelta(l2_hit_bytes=hits, l2_miss_bytes=misses, hbm_read_bytes=read, hbm_write_bytes=write)


def _launch_floor(launch: _Launch, work: ResourceWorkTerms) -> LowerBoundFloor:
    if not launch.spec.grid_programs:
        return LowerBoundFloor()
    floors = dict(launch.arch.invocation_floors_ms)
    if work.aic_flops:
        minimum = 0.0
        for kind in ("mix", "cube", "vector"):
            if kind in floors:
                minimum = max(minimum, floors[kind])
    else:
        minimum = 0.0
        if "vector" in floors:
            minimum = floors["vector"]
        if launch.hw.dispatch_envelope.present:
            # Triton launches pay full STARS dispatch + device prologue/epilogue;
            # never collapse onto A5's 0.877 us empty-vector aclnn floor.
            minimum = max(minimum, launch.hw.dispatch_envelope.value.aiv_full_die_floor_ms)
        active_aiv = len(launch.aiv_units(min(launch.spec.grid_programs, launch.wave_width)))
        aiv_all = launch.hw.primitive_band("P15_rts_stars", "min_kernel_floor_allcore_ns")
        if aiv_all.found and active_aiv > 1 and launch.arch.aiv_count > 1:
            aiv_1 = launch.hw.primitive_band("P15_rts_stars", "min_kernel_floor_aiv_ns")
            base_ns = aiv_1.value if aiv_1.found else minimum * _NS_PER_MS
            span = max(0.0, aiv_all.value - base_ns)
            frac = min(1.0, (active_aiv - 1) / (launch.arch.aiv_count - 1))
            minimum = max(minimum, (base_ns + frac * span) / _NS_PER_MS)
        elif aiv_all.found and active_aiv >= launch.arch.aiv_count:
            minimum = max(minimum, aiv_all.value / _NS_PER_MS)
    uses_simt = launch.spec.work.simt_instructions or (
        launch.spec.tail_work.present and launch.spec.tail_work.value.simt_instructions
    )
    setup_ns = launch.hw.primitive_band("P11_simt", "simt_launch_ns").value_or(0.0) if uses_simt else 0.0
    return LowerBoundFloor(minimum_ms=minimum, setup_ms=setup_ns / _NS_PER_MS, provenance="hardware_invocation")


def _lower_bound(launch: _Launch, work: ResourceWorkTerms, floor: LowerBoundFloor) -> TheoreticalLowerBound:
    def hbm_us(byte_count: float, bw_gbps: float) -> float:
        if not byte_count:
            return 0.0
        if not isfinite(bw_gbps) or bw_gbps <= 0:
            raise ModelingError("triton_hbm_bandwidth_required")
        return byte_count / (bw_gbps * _MS_PER_SECOND)

    read = hbm_us(work.hbm_read_bytes, launch.arch.hbm_read_gbps)
    write = hbm_us(work.hbm_write_bytes, launch.arch.hbm_write_gbps)
    alpha = launch.arch.hbm_rw_alpha
    hbm = hbm_service_time(read, write, alpha)
    vector = work.aiv_ops / launch.vector_ops_per_ms if work.aiv_ops else 0.0
    cube = sum(flops / (launch.hw.native_cube_peak_tflops(dtype) * _OPS_PER_TFLOP_MS)
               for dtype, flops in work.aic_flops)
    compute = max(vector, cube) * _US_PER_MS
    invocation = max(floor.minimum_ms, floor.setup_ms) * _US_PER_MS
    return TheoreticalLowerBound(compute, hbm, 0.0, invocation, l_star_us=max(compute, hbm, invocation))


def evaluate_triton_program(
    spec: TritonProgramSpec,
    hw: ResolvedHardwareEnv,
    *,
    op: PhysicalKernelOp | None = None,
    stack: SealedStackState | None = None,
) -> LeafExecutionProgram:
    """Lower a resolved Triton launch, retaining the caller's physical lineage when supplied."""
    if not hw.microarch.present or hw.microarch.value.aiv_count <= 0:
        raise ModelingError("triton_aiv_microarch_required")
    arch = hw.microarch.value
    if min(arch.l2_sector_bytes, arch.l2_line_bytes, arch.hbm_burst_granule_bytes) <= 0:
        raise ModelingError("triton_memory_granule_required")
    stream = op.stream_overlap.value if op and op.stream_overlap.present else StreamOverlapContract(
        op.stream_id if op else 0, "compute_main",
    )
    family = op.family if op else "triton"
    occurrence = op.occurrence_key if op else (0, 0, 0, spec.implementation_id)
    abi = op.validate_executable_abi() if op else None
    if abi is not None and (
        abi.launch_path != "triton"
        or (
            abi.implementation_id != spec.implementation_id
            and not (abi.implementation_id == _INPLACE_COPY_IMPL and abi.aclnn_symbol == spec.implementation_id)
        )
    ):
        raise ModelingError(f"triton_program_abi_mismatch:{spec.implementation_id}:{abi.implementation_id}")
    capture = op.capture_eligibility.value if op and op.capture_eligibility.present else CaptureEligibility(
        True, op.capture_mode if op else "eager", "device_kernel",
    )
    aiv = _active_cores(stream.aiv_core_partition, arch.aiv_count, "aiv")
    aic = _active_cores(stream.aic_core_partition, arch.aic_count, "aic")
    if spec.grid_programs and spec.work.dots and not aic:
        raise ModelingError("triton_dot_cube_required")
    buffers = resolve_triton_buffers(spec, hw, op=op, stack=stack)
    dynamic_cv = resolve_dynamic_cv_pipeline(spec, hw, op=op)
    launch = _Launch(spec, hw, arch, stream, occurrence[2], aiv, aic, buffers, dynamic_cv_pipeline=dynamic_cv)
    empty = _ProgramStorage(0, ())
    main = launch.storage(spec.work) if spec.grid_programs > spec.tail_work.present else empty
    tail = launch.storage(spec.tail_work.value) if spec.tail_work.present else None
    if spec.grid_programs == 1 and tail is not None:
        main = tail
    waves = launch.waves(main, tail)
    totals, memory = _work_totals(waves)
    floor = _launch_floor(launch, totals)
    bound = _lower_bound(launch, totals, floor)
    lineage = CaptureAndCalibrationLineage(
        occurrence, op.source_logical_ids if op else (), family, spec.implementation_id,
        abi.aclnn_symbol if abi else spec.implementation_id, "MIX" if totals.aic_flops else "AIV",
        capture, bound, hw.primitive_binding.manifest_sha256, abi.upstream_source_ref if abi else "",
    )
    dots = spec.work.dots if spec.grid_programs else ()
    concurrent_width = launch.wave_width
    last_wave_width = (spec.grid_programs - 1) % concurrent_width + 1 if spec.grid_programs else 0
    tail_wave_workspace = (
        main.spill_bytes * max(0, last_wave_width - 1) + tail.spill_bytes
        if tail is not None else 0
    )
    workspace = max(main.spill_bytes * min(concurrent_width, spec.grid_programs), tail_wave_workspace)
    memory = replace(memory, workspace_peak_bytes=workspace + (op.workspace_bytes if op else 0),
                     ub_peak_bytes=max(main.ub_bytes, tail.ub_bytes if tail else 0),
                     l1_peak_bytes=max((sum(dot.operand_bytes) for dot in dots), default=0),
                     l0a_peak_bytes=max((dot.operand_bytes[0] for dot in dots), default=0),
                     l0b_peak_bytes=max((dot.operand_bytes[1] for dot in dots), default=0),
                     l0c_peak_bytes=max((dot.accumulator_bytes for dot in dots), default=0),
                     l2_working_set_bytes=launch.shared_l2_working_set())
    return LeafExecutionProgram(
        occurrence, family, spec.implementation_id, "periodic_waves" if waves else "dag", totals, lineage,
        stream, emitted_ports=op.output_ports if op else (), tile_waves=waves, floor=floor, memory_delta=memory,
    )
