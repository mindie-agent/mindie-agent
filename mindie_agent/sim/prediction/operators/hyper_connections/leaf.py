# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""[Role] Build rank-local hyper-connection programs and intermediate storage lifetimes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from math import ceil, isqrt, prod
from typing import Literal, NotRequired, TypedDict

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    CohortSpec,
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    ParallelBranchSpec,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttnResParams,
    HyperConnKernelSpec,
    MhcParams,
    hyper_connection_gate_mix_work,
    rms_work,
)
from mindie_agent.sim.ir.physical_plan import (
    HC_COMBINE,
    HC_COMBINE_FINAL,
    HC_COMBINE_NORM,
    HC_INJECTION_LOGIT_OPS,
    HC_PRE_SYMBOLS,
    PhysicalKernelOp,
    hc_combine_arithmetic,
    hc_post_arithmetic,
    hc_pre_arithmetic,
    text_gated_arithmetic,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import Work
from mindie_agent.sim.schema.physical_mechanisms import DAV_3510_PRESET
from mindie_agent.sim.schema.step import MS_PER_SECOND, NS_PER_MS

from .residual_geometry import RESIDUAL_SLOT_BYTES, residual_grid

FP32_BYTES = 4
_POST_D_TILE = 2048
_POST_COEFFICIENT_ALIGNMENT_BYTES = 32
_POST_SCRATCH_ELEMS = 64


def _align(value: int, multiple: float) -> float:
    return ((value + multiple - 1) // multiple) * multiple


class _PostStorageView(TypedDict):
    hc: int
    dtype: str
    coefficient_dtype: NotRequired[str]


class _HcView(_PostStorageView):
    tokens: int
    hidden: int
    mixed: NotRequired[int]


def _memory(
    *, read: float = 0, write: float = 0, vector: float = 0,
    matrix: Mapping[str, float] | None = None, read_role: str = "mte2", write_role: str = "mte3",
) -> Work:
    resources: dict[str, float] = {}
    if read:
        resources[read_role] = read
    if write:
        resources[write_role] = write
    if vector:
        resources["vector"] = vector
    if read + write:
        resources["hbm"] = read + write
    return Work(dict(matrix or {}), resources)


def post_chunk_work(
    view: _PostStorageView, cols: int, *, first: bool, read_role: str = "mte2", write_role: str = "mte3",
) -> tuple[tuple[str, Work], ...]:
    """One source D-loop, with coefficient reads once per token."""
    hc, size = view["hc"], dtype_bytes(view["dtype"])
    coefficient_size = dtype_bytes(view.get("coefficient_dtype", "fp32"))
    coefficients = (hc + hc * hc) * coefficient_size if first else 0
    return (
        ("coefficients", _memory(read=coefficients, read_role=read_role)),
        ("load_x", _memory(read=cols * size, read_role=read_role)),
        ("x_cast_and_post", _memory(vector=cols * (hc + (size < FP32_BYTES)))),
        ("load_residual", _memory(read=cols * hc * size, read_role=read_role)),
        ("residual_cast_mix", _memory(
            vector=cols * (2 * hc * hc + hc * (size < FP32_BYTES)))),
        ("cast_output", _memory(vector=cols * hc * (size < FP32_BYTES))),
        ("store", _memory(write=cols * hc * size, write_role=write_role)),
    )


def post_buffer_bytes(view: _PostStorageView, *, tile: int = _POST_D_TILE) -> float:
    """Explicit source UB reservations for one vector owner, fixed D tile."""
    hc, item, coefficient = (view["hc"], dtype_bytes(view["dtype"]),
                             dtype_bytes(view.get("coefficient_dtype", "fp32")))
    coefficient_align = _align(hc, _POST_COEFFICIENT_ALIGNMENT_BYTES // coefficient)
    input_queue = 2 * hc * tile * item
    output_queue = 2 * hc * tile * item
    casts = hc * tile * FP32_BYTES * 2 if item == 2 else 0
    coefficient_casts = (hc * FP32_BYTES + hc * coefficient_align * FP32_BYTES
                         if coefficient == 2 else 0)
    return (input_queue + output_queue + casts + coefficient_casts
            + 2 * hc * coefficient + 2 * hc * coefficient_align * coefficient
            + 2 * _POST_SCRATCH_ELEMS * FP32_BYTES + hc * tile * FP32_BYTES)


# Caller citations used when projecting source evidence.
_ATTN_RES_FWD_KERNEL = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "csrc/attention/attn_res_fwd/op_kernel/attn_res_fwd_apt.cpp",
    "3411733e34c104833f56a7982fcdcb2c87f5d62573f2d3377625f44cd263f692",
)
_CALLER_CSRC_MOE_HC_PRE = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "csrc/moe/hc_pre/op_kernel/hc_pre.cpp",
    "f82d059c1721f56271ecedc65b0ceb69cb24705a9c201dad33e58ccd6d5cdbf8",
)

_NO_WORK = ResourceWorkTerms()
_ATTN_RES_FUSION = "attn_res_prefix_fusion"
_TILEKERNELS_PRE = "tilekernels.mhc_pre_big_fuse_fwd"
_NATIVE_PRE = HC_PRE_SYMBOLS
_NATIVE_POST = frozenset({"HcPost", "hc_post", "_C_ascend.hc_post", "_C_ascend.npu_hc_post"})
_TRITON_COMBINE = frozenset({HC_COMBINE, HC_COMBINE_FINAL, HC_COMBINE_NORM})
_GATE_MIX_TILE = 512
_COMBINE_TILE = 512
_COMBINE_FINAL_TILE = 1024
_FP32_BITS = 32
_GATE_MIX_LIVE_VECTORS = 3
_COMBINE_NORM_LIVE_VECTORS = 3
_HC_SCALE_COEFFICIENTS = 3
_HC_AFFINE_SPLIT_OPS = 5  # Scale, inverse-RMS multiply, learned scale, bias, gate.
_ENGRAM_GATE_REDUCTIONS = 3
_ENGRAM_GATE_ELEMENT_OPS = 7
_ENGRAM_GATE_SCALAR_OPS = 19
_ENGRAM_CHANNEL_WEIGHT_TENSORS = 2
_PLE_GATE_OPS_PER_ELEM = 6
_PLE_GATE_READ_HC_FACTOR = 2
_PLE_GATE_WRITE_HC_FACTOR = 2
# HardwareConfig::getVectorStartupLatency (triton-ascend) and upstream HcPre
# Part-1 SyncAll + Part-2 Sinkhorn serial vector dependency chain:
# Arch35 keeps the normalization in registers. Arch22 explicitly drains
# the vector pipe between UB reduction, epsilon addition and broadcast.
_HC_VECTOR_DEPENDENCY_CYCLES = 35
_HC_RMS_OPS = 3  # Add epsilon, square root, reciprocal.
_HC_AFFINE_OPS = 3  # RMS scale, learned scale and bias.
_HC_GATE_OPS_PER_STREAM = 16  # Pre and post sigmoid gates.
_HC_SINKHORN_SOFTMAX_DEPS = 16
_HC_PRE_POST_GATE_DEPS = 14
_HC_CV_LOOP_K_SIZE = 1024
_HC_PAIRED_SYNC_DIRECTIONS = 2
# TextGatedResidual tiling & split-K geometry (ops-transformer/mhc/text_gated_residual).
_TGR_SMALL_M_THRESH_A5 = 896
_TGR_SMALL_M_THRESH_A2 = 1024
_TGR_A5_TUNED_SMALL_M_GATE = 1216
_TGR_A5_TUNED_SMALL_M_NO_GATE = 1280
_TGR_A2_TUNED_SMALL_M_MAX = 8192
_TGR_A2_TUNED_FULLB_M_MAX = 384
_TGR_A2_FULLB_M_MAX = 512
_TGR_TUNED_MIN_AIC = 16
_TGR_TUNED_D = 10240
_TGR_TUNED_R = 320
_TGR_TUNED_C = 4
_TGR_TUNED_H = 2560
_TGR_K_ALIGN = 32
_TGR_GATE_PARTIAL_COLS_ALIGN = 32
_TGR_A2_WS_ALIGN = 16
_TGR_A5_MAX_SPLITK = 14
_TGR_A5_A1B4_M_MAX = 512
_TGR_A5_A1B4_N4K_M_MAX = 64
_TGR_A5_A1B4_RESERVE_MIN_AIC = 24
_TGR_A5_A1B4_N_TILES = 4
_TGR_A5_A1B4_MIN_SPLIT = 4
_TGR_A5_DOWN_TILE_N = 160
_TGR_A5_DOWN_TILE_M_SMALL = 128
_TGR_A5_DOWN_TILE_M_LARGE = 256
_TGR_A5_GATE_TILE_M = 128
_TGR_A5_C1_TILE_NH = 96
_TGR_A5_C1_TM_SMALL = 128
_TGR_A5_C1_TM_LARGE = 256
_TGR_A5_C1_LK_SMALL = 128
_TGR_A5_C1_L0K_SMALL = 32
_TGR_A5_C1_LK_LARGE = 320
_TGR_A5_C1_L0K_LARGE = 64
_TGR_A5_C1_PINGPONG_SLOTS = 2
_TGR_A5_C1_EMIT_FLAG_BASE = 5
_TGR_A5_C1_RELEASE_FLAG_BASE = 7
_TGR_A2_FULLB_SPLITK = 10
_TGR_A2_SMALL_L1N0 = 64
_TGR_A2_SMALL_C0_M = 32
_TGR_A2_L1N1 = 256
_TGR_A2_C1_L1M = 128
_TGR_A2_C1_L1K = 320
_TGR_MTASK_LARGE = 128
_TGR_MTASK_MEDIUM = 64
_TGR_MTASK_SMALL = 32
_TGR_ROW_GRAIN_BYTES = 32
_TGR_MAX_ROW_GRAIN = 32
_TGR_SUBBLOCK_PAIR = 2
_TGR_SUBBLOCK_SINGLE = 1
_TGR_C0_PINGPONG_SLOTS = 2
_TGR_RING_XN_SLOTS = 3
_TGR_RING_DOWN_SLOTS = 2
_TGR_V2_STRIPE_ROWS = 16
_TGR_V2_ACC_MAX_ROWS = 128
_TGR_V2_TEMP_BUFFERS = 3
_TGR_V2_CHANNEL_OPS_PER_ELEM = 6
_TGR_V2_PIPE_V_BARRIERS_BASE = 9
_TGR_V2_PIPE_V_BARRIERS_FIRST_CHANNEL = 10
_TGR_SPLITK_REDUCE_UB_BYTES = 192 * 1024
_HC_PRE_PAIR_RANK = 2
_HC_PRE_TENSOR_RANK = 3


def _align_up(value: int, alignment: int) -> int:
    return _ceil_div(value, alignment) * alignment


def _fits_l2(arch: DieMicroarchSpec, size: int) -> bool:
    return _align_up(size, arch.l2_sector_bytes) <= arch.l2_bytes * arch.l2_effective_fraction


def _invocation_floor_ms(arch: DieMicroarchSpec, *, has_matrix: bool) -> float:
    floors = dict(arch.invocation_floors_ms)
    if has_matrix:
        if "mix" in floors:
            return floors["mix"]
        if "cube" in floors:
            return floors["cube"]
        return 0.0
    if "vector" in floors:
        return floors["vector"]
    return 0.0


def _ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


@dataclass(frozen=True, slots=True)
class _Storage:
    bits: int
    scale_group: int = 0

    def tensor(self, rows: int, width: int) -> int:
        scale = _ceil_div(width, self.scale_group) if self.scale_group else 0
        return rows * (_ceil_div(width * self.bits, 8) + scale)


def _precision(dtype: str, hw: ResolvedHardwareEnv) -> tuple[_Storage, ComputePrecision]:
    match dtype:
        case "bf16" | "bfloat16":
            return _Storage(16), "bf16"
        case "fp16" | "float16":
            return _Storage(16), "fp16"
        case "fp32" | "float32":
            return _Storage(32), "fp32"
        case "w8a8" | "int8":
            return _Storage(8), "int8"
        case "fp8" | "fp8_e4m3" | "fp8_e5m2":
            precision: ComputePrecision = "fp8_e5m2" if dtype == "fp8_e5m2" else "fp8_e4m3"
            return _Storage(8), precision if hw.soc_arch == "A5" else "bf16"
        case "mxfp4" | "mx_fp4" | "mxfp4_e2m1":
            return _Storage(4, 32), "mxfp4" if hw.soc_arch == "A5" else "bf16"
        case "mxfp8" | "mx_fp8" | "mxfp8_e4m3":
            return _Storage(8, 32), "mxfp8" if hw.soc_arch == "A5" else "bf16"
        case _:
            raise ValueError(f"hyper_connections_unsupported_dtype:{dtype}")


def _port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(port.port_name == name for port in ports)), EMPTY_SLOT)


def _port_at(ports: tuple[TensorPortContract, ...], index: int) -> Slot[PortName]:
    return Slot.of(PortName(name)) if index < len(ports) and (name := ports[index].port_name) else EMPTY_SLOT


def _coefficient_planes(
    first: int, second: int, first_port: Slot[PortName], second_port: Slot[PortName],
) -> tuple[int, int]:
    # A legacy aggregate without operand declarations retains its original copy footprint.
    return (first, second) if first_port.present or second_port.present else (first + second, 0)


@dataclass(slots=True)
class _Schedule:
    arch: DieMicroarchSpec
    die: int
    stream_id: int
    inputs: tuple[TensorPortContract, ...]
    outputs: tuple[TensorPortContract, ...]
    stages: list[LeafStageSpec] = field(default_factory=list)
    edges: list[SyncEdge] = field(default_factory=list)
    workspace: int = 0
    ub: int = 0

    def input_port(self, *names: str) -> Slot[PortName]:
        return _port(self.inputs, *names)

    def output_port(self, *names: str) -> Slot[PortName]:
        return _port(self.outputs, *names)

    def stage(self, name: str, *, work: ResourceWorkTerms = _NO_WORK,
              accesses: tuple[DirectionalHbmAccess, ...] = (), latency_ms: float = 0.0,
              placement: tuple[PipePlacement, ...] = (),
              caps: tuple[PipeCapTerm, ...] = (),
              after: tuple[str, ...] | None = None) -> None:
        if after is not None:
            for src in after:
                self.edges.append(SyncEdge(src, name))
        elif self.stages:
            self.edges.append(SyncEdge(self.stages[-1].stage_id, name))
        pipe_uses: tuple[tuple[PipeName, bool], ...] = (
            ("mte1", bool(work.mte1_bytes)),
            ("fixpipe", bool(work.fixpipe_bytes) or any(access.copy_pipe == "fixpipe" for access in accesses)),
        )
        all_caps = (
            *tuple(
                PipeCapTerm(pipe, self.arch.chip_pipe_rate(pipe) / 1e3, rate_scope="chip_total")
                for pipe, used in pipe_uses
                if used
            ),
            *caps,
        )
        self.stages.append(LeafStageSpec(name, work, latency_ms=latency_ms, stream_id=self.stream_id,
                                         caps=all_caps, hbm_accesses=accesses, placement=placement))

    def move(self, name: str, *sizes: int, pipe: PipeName = "mte2_aiv",
             direction: Literal["read", "write"] = "read", resident: bool = False,
             owners: tuple[int, ...] = (), latency_ms: float = 0.0,
             operand_ports: tuple[Slot[PortName], ...] = (),
             caps: tuple[PipeCapTerm, ...] = (),
             after: tuple[str, ...] | None = None) -> None:
        resident = resident and any(pipe == "l2" for pipe, _ in self.arch.pipe_rates_per_s)
        sector = self.arch.l2_sector_bytes
        burst = self.arch.hbm_burst_granule_bytes
        accesses = []
        for index, size in enumerate(sizes):
            if size:
                aligned = _ceil_div(size, sector) * sector
                hit = aligned if resident else 0
                misses = aligned - hit
                accesses.append(DirectionalHbmAccess(
                    self.die, direction, size, aligned, hit, misses, sector,
                    _ceil_div(misses, burst) * burst, pipe,
                    operand_port=operand_ports[index] if index < len(operand_ports) else EMPTY_SLOT,
                ))
        if accesses:
            self.stage(name, accesses=tuple(accesses), latency_ms=latency_ms,
                       placement=(PipePlacement(pipe, owners),) if owners else (), caps=caps, after=after)

    def vector(self, name: str, ops: int, *, owners: tuple[int, ...] = (), latency_ms: float = 0.0,
               after: tuple[str, ...] | None = None) -> None:
        if ops:
            self.stage(name, work=ResourceWorkTerms(aiv_ops=ops, aiv_ops_by_dtype=(("fp32", ops),)),
                       latency_ms=latency_ms, placement=(PipePlacement("aiv", owners),) if owners else (),
                       after=after)

    def matrix(self, name: str, rows: int, k: int, n: int, storage: _Storage, precision: ComputePrecision,
               *, weight_storage: _Storage | None = None, splits: int = 1, extra_column: bool = False,
               operand_loaded: bool = False, operand_port: Slot[PortName] = EMPTY_SLOT,
               weight_port: Slot[PortName] = EMPTY_SLOT, owners: tuple[int, ...] = (),
               k_padded: int = 0, operand_reuses: int = 1,
               read_caps: tuple[PipeCapTerm, ...] = (),
               after: tuple[str, ...] | None = None) -> None:
        effective_k = max(k, k_padded)
        operand = storage.tensor(rows, k)
        weights = (weight_storage or storage).tensor(n, k)
        operand_l1 = storage.tensor(rows, effective_k)
        weights_l1 = (weight_storage or storage).tensor(n, effective_k)
        self.move(f"{name}_inputs", 0 if operand_loaded else operand, weights, pipe="mte2_aic",
                  owners=owners, operand_ports=(operand_port, weight_port), caps=read_caps, after=after)
        if storage.bits < 16 and precision == "bf16":
            self.vector(f"{name}_dequant", (rows + n) * effective_k)
            operand_l1, weights_l1 = 2 * rows * effective_k, 2 * n * effective_k
        placement = (PipePlacement("aic", owners), PipePlacement("mte1", owners)) if owners else ()
        self.stage(name, work=ResourceWorkTerms(
            aic_flops=((precision, 2 * rows * effective_k * n),),
            mte1_bytes=operand_l1 * operand_reuses + weights_l1,
        ), placement=placement)
        if extra_column:
            self.vector(f"{name}_sum_squares", rows * (2 * effective_k - splits))

    def materialize(self, name: str, size: int, *, from_cube: bool = False,
                    consumer_pipe: PipeName = "mte2_aiv",
                    writers: tuple[int, ...] = (), readers: tuple[int, ...] = ()) -> None:
        self.workspace = max(self.workspace, size)
        self.move(f"{name}_store", size, pipe="fixpipe" if from_cube else "mte3", direction="write",
                  owners=writers)
        resident = _fits_l2(self.arch, size)
        self.move(f"{name}_reload", size, pipe=consumer_pipe, resident=resident, owners=readers)


def _aic_owners(op: PhysicalKernelOp, schedule: _Schedule, grid: int) -> tuple[int, ...]:
    stream = op.stream_overlap.value if op.stream_overlap.present else None
    available = (stream.aic_core_partition if stream else ()) or tuple(range(schedule.arch.aic_count))
    return available[:grid]


def _aiv_owners(op: PhysicalKernelOp, schedule: _Schedule, grid: int) -> tuple[int, ...]:
    stream = op.stream_overlap.value if op.stream_overlap.present else None
    available = (stream.aiv_core_partition if stream else ()) or tuple(range(schedule.arch.aiv_count))
    return available[:grid]


def _reg_base(hw: ResolvedHardwareEnv) -> bool:
    return hw.arch_preset == DAV_3510_PRESET or (not hw.arch_preset and hw.soc_arch == "A5")


def _triton_mix(schedule: _Schedule, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> bool:
    implementation = op.abi_binding.implementation_id
    if implementation not in _TRITON_COMBINE and implementation != "_hc_gate_mix_kernel":
        return False
    # The low-rank Triton kernels have two equally shaped gate-mix inputs
    # or a residual [T,C*H] and a block result [T,H]. Use the physical
    # layouts to distinguish them from the projected mHC pre-mix fallback.
    if len(op.inputs) < 2:
        return False
    residual, block, *args = op.inputs
    if len(residual.logical_shape) != 2 or len(block.logical_shape) != 2:
        return False
    rows, expanded = residual.logical_shape
    gate_mix = implementation == "_hc_gate_mix_kernel"
    if gate_mix:
        if not op.outputs or len(op.outputs[0].logical_shape) != 2:
            return False
        width = op.outputs[0].logical_shape[-1]
    else:
        width = block.logical_shape[-1]
    if (rows != block.logical_shape[0] or width <= 0 or expanded < width or expanded % width
            or (gate_mix and block.logical_shape != residual.logical_shape)
            or (not gate_mix and op.outputs and op.outputs[0].logical_shape != residual.logical_shape)):
        return False
    streams = expanded // width
    if not rows:
        return True
    norm = implementation == HC_COMBINE_NORM
    final = implementation == HC_COMBINE_FINAL
    tile = 1 << (width - 1).bit_length() if norm else _COMBINE_FINAL_TILE if final else _COMBINE_TILE
    if gate_mix:
        tile = _GATE_MIX_TILE
    tiles = _ceil_div(width, tile)
    programs = rows * tiles * (1 if gate_mix else streams)
    owners = _aiv_owners(op, schedule, programs)
    if gate_mix:
        # hc.py:165-186 loads a gate and value for each stream, then
        # reduces the sigmoid-weighted streams in FP32 before the store.
        schedule.move("gate_mix_inputs", residual.payload_bytes, block.payload_bytes, owners=owners,
                      operand_ports=(_port_at(schedule.inputs, 0), _port_at(schedule.inputs, 1)))
        schedule.vector("gate_mix", hyper_connection_gate_mix_work(rows, width, streams), owners=owners)
        schedule.move("gate_mix_output", op.outputs[0].payload_bytes,
                      pipe="mte3", direction="write", owners=owners,
                      operand_ports=(_port_at(schedule.outputs, 0),))
        schedule.ub = _Storage(_FP32_BITS).tensor(_GATE_MIX_LIVE_VECTORS, tile)
        return True

    if norm and (not args or len(op.outputs) != 2):
        raise ValueError("hyper_connections_combine_norm_requires_weight_and_two_outputs")
    weight = args[-1] if norm else None
    injection = args[0] if len(args) > int(norm) else None
    # The same block output is loaded once per stream. Reuse through L2
    # still issues MTE2 work for each of those source loads.
    residual_port = _port_at(schedule.inputs, 0)
    block_port = _port_at(schedule.inputs, 1)
    injection_port = _port_at(schedule.inputs, 2)
    schedule.move("combine_inputs", residual.payload_bytes, block.payload_bytes,
                  injection.payload_bytes if injection else 0, owners=owners,
                  operand_ports=(residual_port, block_port, injection_port))
    l2_eff = schedule.arch.l2_bytes * schedule.arch.l2_effective_fraction
    schedule.move("broadcast_block_output", block.payload_bytes * (streams - 1),
                  resident=block.payload_bytes <= l2_eff, owners=owners, operand_ports=(block_port,))
    if injection and tiles > 1:
        schedule.move("broadcast_injection", injection.payload_bytes * (tiles - 1),
                      resident=injection.payload_bytes <= l2_eff, owners=owners, operand_ports=(injection_port,))
    schedule.vector("combine", hc_combine_arithmetic(rows, width, streams, injection is not None)
                    + (HC_INJECTION_LOGIT_OPS * programs if injection and not final else 0), owners=owners)
    if weight is not None:
        # hc.py:595-612 stores the rounded residual and normalizes its
        # register value. The normalization has no residual HBM reload.
        schedule.move("store_combined", op.outputs[0].payload_bytes, pipe="mte3", direction="write", owners=owners,
                      operand_ports=(schedule.output_port("combined"),))
        weight_port = _port_at(schedule.inputs, len(op.inputs) - 1)
        schedule.move("norm_weights", weight.payload_bytes, owners=owners, operand_ports=(weight_port,))
        weight_uses = rows * (streams if weight.logical_shape == (width,) else 1)
        weights_resident = weight.payload_bytes <= l2_eff
        schedule.move("reuse_norm_weights", weight.payload_bytes * (weight_uses - 1),
                      resident=weights_resident, owners=owners, operand_ports=(weight_port,))
        schedule.vector("grouped_rmsnorm", sum(rms_work(rows * streams, width, weight_offset=True)),
                        owners=owners)
    result = op.outputs[-1].payload_bytes if op.outputs else residual.payload_bytes
    schedule.move("store_hc_output", result, pipe="mte3", direction="write", owners=owners,
                  operand_ports=(schedule.output_port("norm", "normalized"),) if norm else
                  (_port_at(schedule.outputs, len(op.outputs) - 1),) if op.outputs else ())
    schedule.ub = _Storage(_FP32_BITS).tensor(_COMBINE_NORM_LIVE_VECTORS if norm else 2, tile)
    return True


def _native_post_membase(schedule: _Schedule, op: PhysicalKernelOp, spec: HyperConnKernelSpec,
                         hw: ResolvedHardwareEnv) -> None:
    params = spec.mhc.value if spec.mhc.present else None
    assert params is not None
    rows, width, streams = spec.tokens, spec.hidden_size, params.hc_mult
    owners = _aiv_owners(op, schedule, rows)
    view: _PostStorageView = {"hc": streams, "dtype": spec.dtype}
    schedule.ub = int(post_buffer_bytes(view))
    load_flag = (hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0.0)) / 1e6
    store_flag = (hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0.0)) / 1e6
    pipe_barrier = (hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns").value_or(0.0)) / 1e6
    waves = _ceil_div(rows, len(owners))
    # MemBase HcPost owns whole rows. Each D tile loads the block result
    # before forming its contribution, then accumulates the residual streams.
    previous_compute = None
    x_port = schedule.input_port("x", "input")
    residual_port = schedule.input_port("residual")
    post_port, comb_port = schedule.input_port("post"), schedule.input_port("comb", "comb_frag")
    result_port = schedule.output_port("y", "out", "output")
    for index, offset in enumerate(range(0, width, _POST_D_TILE)):
        cols = min(width - offset, _POST_D_TILE)
        for name, work in post_chunk_work(view, cols, first=index == 0):
            amounts = work.resources
            stage = f"{name}.{index}"
            size = int(amounts.get("hbm", 0)) * rows
            if amounts.get("mte3"):
                previous_compute = schedule.stages[-1].stage_id
                schedule.move(stage, size, pipe="mte3", direction="write",
                              owners=owners, latency_ms=waves * store_flag, operand_ports=(result_port,))
            elif name == "coefficients" and size:
                post_size = rows * streams * FP32_BYTES
                planes = _coefficient_planes(post_size, size - post_size, post_port, comb_port)
                schedule.move(stage, *planes, owners=owners, operand_ports=(post_port, comb_port))
            elif size:
                schedule.move(stage, size, owners=owners, operand_ports=(x_port if name == "load_x" else residual_port,))
                if name == "load_x" and previous_compute is not None:
                    # The double-buffered queues let the next MTE2 load
                    # begin while the previous tile's MTE3 store drains.
                    schedule.edges[-1] = SyncEdge(previous_compute, stage)
                    if index >= 2:
                        schedule.edges.append(SyncEdge(f"store.{index - 2}", stage))
            else:
                barriers = 2 * streams if name == "residual_cast_mix" else 1
                flag = load_flag if name in {"x_cast_and_post", "residual_cast_mix"} else 0.0
                schedule.vector(stage, int(amounts.get("vector", 0)) * rows, owners=owners,
                                latency_ms=waves * (flag + barriers * pipe_barrier))


def _split_sinkhorn(schedule: _Schedule, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> bool:
    if op.abi_binding.implementation_id != "hc_sinkhorn" or len(op.inputs) != 1:
        return False
    mixes = op.inputs[0]
    if len(mixes.logical_shape) != 2:
        return False
    rows, mixed = mixes.logical_shape
    streams = isqrt(mixed + 1) - 1
    if not rows or streams < 1 or streams * (streams + 2) != mixed:
        return False
    spec = op.spec
    iterations = spec.mhc.value.sinkhorn_iters if spec.kind == "hyper_conn" and spec.mhc.present else 0
    if iterations <= 0:
        return False
    owners = _aiv_owners(op, schedule, rows)
    schedule.move("sinkhorn_inputs", mixes.payload_bytes, owners=owners, operand_ports=(_port_at(schedule.inputs, 0),))
    # Stable row softmax, then a column pass and alternating row/column
    # passes. The coefficient block stays in UB throughout.
    barrier = (hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns").value_or(0.0)) / 1e6
    waves = _ceil_div(rows, len(owners))
    gates, softmax, normalization = MhcParams(streams, mixed, iterations).split_sinkhorn_work(rows)
    schedule.vector("sinkhorn_gates", gates, owners=owners)
    schedule.vector("sinkhorn_softmax", softmax, owners=owners, latency_ms=2 * waves * barrier)
    passes = 2 * iterations - 1
    schedule.vector("sinkhorn_normalize", normalization,
                    owners=owners, latency_ms=2 * passes * waves * barrier)
    schedule.move("sinkhorn_outputs", mixes.payload_bytes, pipe="mte3", direction="write", owners=owners,
                  operand_ports=(_port_at(schedule.outputs, 0),) if len(schedule.outputs) == 1 else ())
    schedule.ub = _Storage(_FP32_BITS).tensor(1, mixed + streams)
    return True


def _hc_pre_serial_ms(
    hw: ResolvedHardwareEnv,
    arch: DieMicroarchSpec,
    rows: int,
    width: int,
    streams: int,
    sinkhorn_iters: int,
    owners: tuple[int, ...],
    *,
    arch22_membase: bool,
) -> tuple[float, float]:
    """Return Part-1 cross-core sync latency and Part-2 Sinkhorn serial latency in ms."""
    sync_all_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0) / NS_PER_MS
    part1_sync_ms = sync_all_ms
    if arch22_membase and width > 0 and streams > 0:
        total_k = width * streams
        k_blocks = min(max(1, arch.aic_count), max(1, _ceil_div(total_k, _HC_CV_LOOP_K_SIZE)))
        k_chunks_per_core = _ceil_div(total_k, k_blocks * _HC_CV_LOOP_K_SIZE)
        paired_ms = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0.0) / NS_PER_MS
        part1_sync_ms += _HC_PAIRED_SYNC_DIRECTIONS * k_chunks_per_core * paired_ms
    clock = arch.clock_hz
    cycle_ms = MS_PER_SECOND / clock if clock else 0.0
    waves = _ceil_div(rows, max(1, len(owners)))
    half_steps = max(0, 2 * sinkhorn_iters - 1) if sinkhorn_iters > 0 else 0
    serial_deps = _HC_PRE_POST_GATE_DEPS + (
        _HC_SINKHORN_SOFTMAX_DEPS + half_steps * (2 * streams + 1)
        if sinkhorn_iters > 0
        else 0
    )
    startup = serial_deps * _HC_VECTOR_DEPENDENCY_CYCLES * cycle_ms
    barriers = half_steps * (streams + 1) if arch22_membase else 0
    fence = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns").value_or(0.0) / NS_PER_MS
    # Each coefficient issues an FP32 divide in each normalization pass;
    # the initial softmax also exponentiates each coefficient.
    sfu = hw.primitive_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
    special_ms = (half_steps + 2) * streams * streams * MS_PER_SECOND / sfu.value if sfu.found and sinkhorn_iters else 0.0
    sinkhorn_ms = waves * (startup + barriers * fence + special_ms)
    return part1_sync_ms, sinkhorn_ms


def _hc_pre_rows(op: PhysicalKernelOp, spec: HyperConnKernelSpec) -> int:
    """Resolve explicit ``[M, C, H]`` token rows from producer input without double-dividing ``C``."""
    params = spec.mhc.value if spec.mhc.present else None
    if params is None:
        return spec.tokens
    streams, hidden = params.hc_mult, spec.hidden_size
    if streams < 1 or hidden < 1:
        return spec.tokens
    if op.input_ports and op.input_ports[0].logical_shape:
        shape = op.input_ports[0].logical_shape
    elif op.inputs and op.inputs[0].logical_shape:
        shape = op.inputs[0].logical_shape
    else:
        return spec.tokens
    expanded = streams * hidden
    if len(shape) >= _HC_PRE_TENSOR_RANK and shape[-_HC_PRE_PAIR_RANK:] == (streams, hidden):
        rows = prod(shape[:-_HC_PRE_PAIR_RANK])
    elif len(shape) >= _HC_PRE_PAIR_RANK and shape[-1] in {expanded, hidden}:
        rows = prod(shape[:-1])
    elif len(shape) == 1 and shape[0] % expanded == 0:
        rows = shape[0] // expanded
    else:
        rows = spec.tokens
    return rows if rows > 0 else spec.tokens


def _mhc(schedule: _Schedule, op: PhysicalKernelOp, spec: HyperConnKernelSpec, storage: _Storage,
         precision: ComputePrecision, implementation: str, hw: ResolvedHardwareEnv) -> None:
    params = spec.mhc.value if spec.mhc.present else None
    if params is None or params.hc_mult < 1 or params.split_k < 1 or params.sinkhorn_iters < 0:
        raise ValueError("hyper_connections_invalid_mhc_params")
    precomputed = spec.variant in {"mhc_sinkhorn", "mhc_pre_mix"} or implementation in {_TILEKERNELS_PRE, "_hc_gate_mix_kernel"}
    native_pre = (implementation in _NATIVE_PRE or spec.variant == "mhc_fused_native") and not precomputed
    t = _hc_pre_rows(op, spec) if native_pre else spec.tokens
    h, c, s = spec.hidden_size, params.hc_mult, params.split_k
    x, y = storage.tensor(t * c, h), storage.tensor(t, h)
    post_bytes, comb_bytes = FP32_BYTES * t * c, FP32_BYTES * t * c * c
    result_port = schedule.output_port("y", "out", "output", "hidden_states")
    if spec.variant == "mhc_post_mix" or implementation in _NATIVE_POST:
        post_port, comb_port = schedule.input_port("post"), schedule.input_port("comb", "comb_frag")
        planes = _coefficient_planes(post_bytes, comb_bytes, post_port, comb_port)
        schedule.move("post_inputs", x, y, *planes, operand_ports=(
            schedule.input_port("residual"), schedule.input_port("x", "input"), post_port, comb_port,
        ))
        schedule.vector("post_mix", hc_post_arithmetic(t, h, c))
        if params.has_collapse:
            schedule.vector("collapse_and_norm", t * (h * (2 * c + 3) + 2))
        schedule.move("post_output", y if params.has_collapse else x, pipe="mte3", direction="write",
                      operand_ports=(result_port,))
        return

    mix = params.n_mix or c * (c + 2)
    k = h * c
    if not 1 <= s <= k or mix < c * (c + 2):
        raise ValueError("hyper_connections_invalid_mhc_projection")
    partials = 4 * t * s * (mix + 1)
    residual_port = schedule.input_port("residual", "x", "input", "hidden_states")
    if precomputed:
        schedule.move("precomputed_projection", partials,
                      operand_ports=(schedule.input_port("partials", "projection", "mixes"),))
    else:
        schedule.matrix("projection", t, k, mix, storage, "hf32" if native_pre else precision,
                        weight_storage=_Storage(_FP32_BITS) if native_pre else None, splits=s, extra_column=True,
                        operand_port=residual_port, weight_port=schedule.input_port("hc_fn", "phi", "weight", "fn"))
        projection_ub = 4 * (mix + 1)
        if spec.fused_ub_resident and schedule.arch.has_l0c_to_ub and s == 1 and projection_ub <= schedule.arch.ub_bytes:
            schedule.ub = projection_ub
            schedule.stage("projection_to_ub", work=ResourceWorkTerms(fixpipe_bytes=partials))
        else:
            schedule.materialize("projection_partials", partials, from_cube=True)
    part2_owners = _aiv_owners(op, schedule, t) if native_pre else ()
    part1_sync_ms, sinkhorn_ms = (
        _hc_pre_serial_ms(hw, schedule.arch, t, h, c, params.sinkhorn_iters, part2_owners, arch22_membase=False)
        if native_pre
        else (0.0, 0.0)
    )
    base_port = schedule.input_port("hc_base", "base", "bias")
    scale_port = schedule.input_port("hc_scale", "scale", "alpha")
    planes = _coefficient_planes(mix * FP32_BYTES, _HC_SCALE_COEFFICIENTS * FP32_BYTES, base_port, scale_port)
    schedule.move("coefficient_inputs", *planes, latency_ms=part1_sync_ms, operand_ports=(base_port, scale_port))
    half_steps = 2 * params.sinkhorn_iters
    entries, adds = c * c, c * (c - 1)
    sinkhorn = adds + 3 * entries + half_steps * (adds + entries) + max(0, half_steps - 1) * c
    schedule.vector("merge_and_normalize", t * ((mix + 1) * (s - 1) + _HC_RMS_OPS + _HC_AFFINE_OPS * mix + _HC_GATE_OPS_PER_STREAM * c + sinkhorn),
                    owners=part2_owners, latency_ms=sinkhorn_ms)
    schedule.move("residual_inputs", x, operand_ports=(residual_port,))
    schedule.vector("pre_mix", t * h * (2 * c - 1), owners=part2_owners)
    post_port, comb_port = schedule.output_port("post"), schedule.output_port("comb", "comb_frag")
    planes = _coefficient_planes(post_bytes, comb_bytes, post_port, comb_port)
    schedule.move("pre_outputs", y, *planes, pipe="mte3", direction="write",
                  operand_ports=(result_port, post_port, comb_port))


def _native_pre_membase(schedule: _Schedule, op: PhysicalKernelOp, spec: HyperConnKernelSpec,
                        storage: _Storage, hw: ResolvedHardwareEnv) -> None:
    params = spec.mhc.value
    rows = _hc_pre_rows(op, spec)
    width, streams, mixed = spec.hidden_size, params.hc_mult, params.n_mix
    _, coefficient_ops, mix_ops = hc_pre_arithmetic(replace(spec, tokens=rows))
    # The membase cube consumes an FP32 GM workspace produced by paired
    # vector cores. The register-based kernel feeds its cube directly.
    elements = rows * width * streams
    schedule.move("read_projection_x", storage.tensor(rows, width * streams), operand_ports=(schedule.input_port("x"),))
    schedule.vector("cast_projection_x", elements)
    schedule.materialize("projection_x_fp32", elements * FP32_BYTES, consumer_pipe="mte2_aic")
    schedule.matrix("projection", rows, width * streams, mixed, _Storage(_FP32_BITS), "hf32",
                    operand_loaded=True, weight_port=schedule.input_port("hc_fn"))
    schedule.materialize("projection_and_rms_partials", rows * params.split_k * (mixed + 1) * FP32_BYTES,
                         from_cube=True)
    part2_owners = _aiv_owners(op, schedule, rows)
    part1_sync_ms, sinkhorn_ms = _hc_pre_serial_ms(
        hw, schedule.arch, rows, width, streams, params.sinkhorn_iters, part2_owners, arch22_membase=True,
    )
    schedule.move("coefficient_inputs", _HC_SCALE_COEFFICIENTS * FP32_BYTES, mixed * FP32_BYTES,
                  latency_ms=part1_sync_ms,
                  operand_ports=(schedule.input_port("hc_scale"), schedule.input_port("hc_base")))
    schedule.vector("rms_gates_sinkhorn", coefficient_ops, owners=part2_owners, latency_ms=sinkhorn_ms)
    schedule.vector("pre_mix", mix_ops, owners=part2_owners)
    schedule.move("pre_outputs", storage.tensor(rows, width), rows * streams * FP32_BYTES,
                  rows * streams * streams * FP32_BYTES, pipe="mte3", direction="write",
                  operand_ports=(schedule.output_port("output", "y"), schedule.output_port("post"),
                                 schedule.output_port("comb", "comb_frag")))


def _sync_vectors(schedule: _Schedule, hw: ResolvedHardwareEnv, name: str) -> None:
    latency = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0)
    if latency:
        schedule.stage(name, latency_ms=latency / NS_PER_MS)


def _slot_exchange(
    schedule: _Schedule, hw: ResolvedHardwareEnv, name: str, slots: int,
    writers: tuple[int, ...], readers: tuple[int, ...], *, fanout: int = 1,
) -> None:
    """Exchange scalar slots through GM, including every consumer's MTE2 request."""
    nbytes = slots * RESIDUAL_SLOT_BYTES
    schedule.move(f"{name}_store", nbytes, pipe="mte3", direction="write", owners=writers)
    _sync_vectors(schedule, hw, f"{name}_sync")
    fits = schedule.workspace <= schedule.arch.l2_effective_fraction * schedule.arch.l2_bytes
    schedule.move(f"{name}_reload", nbytes * fanout, owners=readers, resident=fits)


def _native_attn_res(
    schedule: _Schedule, op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: HyperConnKernelSpec,
    storage: _Storage, params: AttnResParams,
) -> None:
    """Project AttnResFwd's prefix, bank and materialization aliases at the kernel boundary."""
    t, h = spec.tokens, spec.hidden_size
    history = params.valid_history
    rows = history + 1
    if params.need_backward or storage.bits != 16 or params.token_stride < h * params.capacity:
        raise ValueError("hyper_connections_invalid_attn_res_forward")
    chain = {"prefix_out", "hidden_states", "materialized"}
    if not chain.issubset(p.port_name for p in schedule.outputs):
        raise ValueError("hyper_connections_attn_res_chain_outputs_missing")
    all_cores = _aiv_owners(op, schedule, schedule.arch.aiv_count)
    grid = residual_grid(t, h, len(all_cores), schedule.arch.ub_bytes, _reg_base(hw), params)
    schedule.ub, schedule.workspace = grid.scratch, grid.workspace
    workers = all_cores[:grid.workers]
    # Whole-row groups keep the leader's BF16 prefix for their second pass.
    output = (tuple(workers[i * len(workers) // t] for i in range(t))
              if grid.cooperative and not grid.split_hidden else workers[:t * grid.output_splits])
    score_owners = workers[:t * rows * grid.score_splits]
    prefix_owners = workers if grid.split_hidden else output
    add, bypass, score, mix, norm = params.arithmetic(t, h)
    row = storage.tensor(1, h)
    payload = row * t
    prefix = schedule.input_port("prefix_sum", "activation")
    addend = schedule.input_port("addend")
    bank = schedule.input_port("block_residual", "history")
    bank_out = schedule.output_port("block_residual")
    raw = schedule.output_port("prefix_out")
    if not prefix.present or params.fuse_add != addend.present or (history and not bank.present):
        raise ValueError("hyper_connections_attn_res_chain_operand_missing")
    if bank_out.present and history >= params.capacity:
        raise ValueError("hyper_connections_attn_res_bank_overflow")
    schedule.move("prefix_inputs", payload, payload * params.fuse_add, owners=prefix_owners,
                  operand_ports=(prefix, addend))
    schedule.vector("prefix_add", add, owners=prefix_owners)
    # Resident and reload kernels use the prefix queue for both stores.
    # Cooperative workers only publish a distinct prefix when fusedAdd is set.
    publish = params.fuse_add or (bank_out.present and not grid.cooperative)
    schedule.move("publish_prefix", payload * publish, payload * bank_out.present,
                  direction="write", pipe="mte3", owners=prefix_owners, operand_ports=(raw, bank_out))
    if history:
        schedule.move("history_inputs", history * payload, owners=score_owners, operand_ports=(bank,))
        proj = schedule.input_port("proj_weight")
        weight = schedule.input_port("norm_weight")
        copies = t * rows if grid.split_hidden else len(score_owners)
        fits = (history * payload + 2 * row) <= schedule.arch.l2_effective_fraction * schedule.arch.l2_bytes
        schedule.move("score_weights", row, row, owners=score_owners, operand_ports=(proj, weight))
        schedule.move("shared_score_weights", row * (copies - 1), row * (copies - 1), owners=score_owners,
                      resident=fits, operand_ports=(proj, weight))
        if grid.split_hidden:
            partials = t * rows * grid.score_splits
            _slot_exchange(schedule, hw, "candidate_rms", partials, score_owners, score_owners, fanout=grid.score_splits)
            if partials > len(workers):
                # A worker with several slices no longer owns its first slice in UB.
                schedule.move("score_slice_reload", payload, payload * params.fuse_add, payload * history,
                              copies * row, copies * row, owners=score_owners, resident=fits,
                              operand_ports=(prefix, addend, bank, proj, weight))
        schedule.vector("history_scores", score, owners=score_owners)
        if grid.cooperative:
            # A token-group leader retains its local scores, so only the
            # other lanes publish scalar slots. The allocation covers all rows.
            own = _ceil_div(rows, grid.group_size) if grid.group_size else 0
            slots = t * (rows - own) * grid.score_splits
            _slot_exchange(schedule, hw, "history_scores", slots, score_owners, output, fanout=grid.output_splits)
            if grid.split_hidden or (not grid.group_size and t * rows > grid.workers):
                schedule.move("prefix_reload", payload, owners=output, resident=fits,
                              operand_ports=(raw if params.fuse_add else prefix,))
        schedule.move("history_reloads", (history - grid.cached_history) * payload, owners=output, resident=fits,
                      operand_ports=(bank,))
        schedule.vector("history_mix", mix, owners=output)
    else:
        schedule.vector("prefix_bypass", bypass, owners=output)
    if params.save_materialized:
        schedule.move("materialized", payload, pipe="mte3", direction="write", owners=output,
                      operand_ports=(schedule.output_port("materialized"),))
    if params.output_norm:
        if grid.split_hidden:
            _slot_exchange(schedule, hw, "output_rms", t * grid.output_splits, output, output, fanout=grid.output_splits)
        gamma = schedule.input_port("output_norm_weight")
        gamma_count = len(output) if grid.cache_gamma else t
        schedule.move("output_norm_weights", row, owners=output, operand_ports=(gamma,))
        schedule.move("output_norm_weight_reuse", (gamma_count - 1) * row, owners=output, resident=True,
                      operand_ports=(gamma,))
        schedule.vector("output_norm", norm, owners=output)
    schedule.move("prefix_output", payload, pipe="mte3", direction="write", owners=output,
                  operand_ports=(schedule.output_port("hidden_states"),))


def _attn_res(schedule: _Schedule, spec: HyperConnKernelSpec, storage: _Storage, fused: bool) -> None:
    params = spec.attn_res.value if spec.attn_res.present else None
    if params is None or not 0 <= params.valid_history <= params.capacity or params.need_backward:
        raise ValueError("hyper_connections_invalid_attn_res_forward")
    t, h, history = spec.tokens, spec.hidden_size, params.valid_history
    add, bypass, score, mix, norm = params.arithmetic(t, h)
    payload = storage.tensor(t, h)
    row = storage.tensor(1, h)
    schedule.move("prefix_inputs", payload, payload if params.fuse_add else 0, operand_ports=(
        schedule.input_port("prefix_sum", "activation"), schedule.input_port("addend"),
    ))
    if params.fuse_add:
        schedule.vector("prefix_add", add)
        if not fused:
            schedule.materialize("prefix_sum", payload)
    if history:
        history_port = schedule.input_port("block_residual", "history")
        # A padded history plane uses independent token rows. A dense plane is contiguous.
        size = row if params.token_stride > t else payload
        history_planes = history * (t if params.token_stride > t else 1)
        # Aggregate equal-size DMA transactions without expanding token/history pairs.
        sector, burst = schedule.arch.l2_sector_bytes, schedule.arch.hbm_burst_granule_bytes
        aligned = _ceil_div(size, sector) * sector * history_planes
        service = _ceil_div(_ceil_div(size, sector) * sector, burst) * burst * history_planes
        schedule.stage("history_inputs", accesses=(DirectionalHbmAccess(
            schedule.die, "read", t * history * row, aligned, 0, aligned, sector, service, "mte2_aiv",
            operand_port=history_port,
        ),))
        schedule.move("score_weights", row, row, operand_ports=(
            schedule.input_port("proj_weight"), schedule.input_port("norm_weight"),
        ))
        rows = history + 1
        schedule.vector("history_scores", score)
        if not fused:
            schedule.materialize("history_scores", 4 * t * rows)
        if fused:
            ub = params.ub_overhead_bytes + (1 + params.cached_rows) * row + 4 * (h + rows)
            if ub > schedule.arch.ub_bytes:
                raise ValueError("hyper_connections_attn_res_ub_exceeded")
            schedule.ub = ub
            reload_rows = max(0, rows - 1 - params.cached_rows)
            if reload_rows:
                # The second history pass reuses rows already staged in this invocation.
                schedule.move("history_reloads", reload_rows * payload, resident=(
                    history * payload + 2 * row <= schedule.arch.l2_bytes * schedule.arch.l2_effective_fraction
                ), operand_ports=(history_port,))
        schedule.vector("history_mix", mix)
    else:
        schedule.vector("prefix_bypass", bypass)
    if params.output_norm:
        if not fused:
            schedule.materialize("mixed_prefix", payload)
        schedule.move("output_norm_weights", row, operand_ports=(schedule.input_port("output_norm_weight"),))
        schedule.vector("output_norm", norm)
    schedule.move("prefix_output", payload, pipe="mte3", direction="write",
                  operand_ports=(schedule.output_port("hidden_states", "output", "y"),))


@dataclass(frozen=True, slots=True)
class _TextGateTiling:
    small_m: bool
    is_a5: bool
    is_tuned: bool
    a1b4_small: bool
    a2_fullb: bool
    used_aic: int
    m_task: int
    down_tile_m: int
    down_tile_n: int
    down_split_k: int
    gate_split_k: int
    down_n_tiles: int
    down_aics: int
    gate_aics: int
    gate_aic_offset: int
    c1_stripes: int
    c1_aics: int
    down_k_padded: int
    gate_k_padded: int
    single_aiv: bool
    fused_reduce_v1: bool
    gate_ws_cols: int
    workspace_bytes: int


@dataclass(frozen=True, slots=True)
class _TgrSyncLatencies:
    aiv_sync_ms: float
    cv_sync_ms: float
    mte2_v_ms: float
    v_mte3_ms: float
    pipe_v_ms: float
    pipe_all_ms: float


def _row_aiv_owners(rows: int, row_bytes: int, pool: tuple[int, ...]) -> tuple[int, ...]:
    grain = 1
    while row_bytes > 0 and ((row_bytes * grain) & (_TGR_ROW_GRAIN_BYTES - 1)) != 0 and grain < _TGR_MAX_ROW_GRAIN:
        grain *= 2
    return pool[:max(1, min(len(pool), _ceil_div(rows, grain)))]


def _tgr_dim_tiles(total: int, tile: int) -> tuple[int, ...]:
    return tuple(min(tile, total - offset) for offset in range(0, total, tile))


def _tgr_splitk_tile_ks(d: int, split_k: int) -> tuple[int, ...]:
    """Partition ``d`` across ``split_k`` tiles via ``divmod(k_blocks, split_k)`` without over-ceiling."""
    if split_k <= 1:
        return (d,)
    k_blocks = max(1, _ceil_div(d, _TGR_K_ALIGN))
    q, rem = divmod(k_blocks, split_k)
    tiles: list[int] = []
    consumed = 0
    for idx in range(split_k):
        nominal = (q + int(idx < rem)) * _TGR_K_ALIGN
        actual = min(nominal, max(0, d - consumed))
        if actual > 0:
            tiles.append(actual)
            consumed += actual
    return tuple(tiles) if tiles else (d,)


def _tgr_sync_latencies_ms(hw: ResolvedHardwareEnv, *, single_aiv: bool) -> _TgrSyncLatencies:
    """Resolve P12 intracore and P13 cross-core sync latencies from sealed hardware bands."""
    aiv_sync_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0) / NS_PER_MS
    paired_band = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns")
    if _reg_base(hw) and not single_aiv:
        intra_band = hw.primitive_band("P13_crosscore_sync", "mode4_intra_block_ns")
        cv_sync_ms = (intra_band.value if intra_band.found else paired_band.value_or(0.0)) / NS_PER_MS
    else:
        cv_sync_ms = paired_band.value_or(0.0) / NS_PER_MS
    flag_default_ns = hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0.0)
    mte2_v_band = hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns")
    mte2_v_ms = (mte2_v_band.value if mte2_v_band.found else flag_default_ns) / NS_PER_MS
    v_mte3_band = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns")
    v_mte3_ms = (v_mte3_band.value if v_mte3_band.found else flag_default_ns) / NS_PER_MS
    pipe_v_band = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns")
    pipe_v_ns = pipe_v_band.value if pipe_v_band.found else flag_default_ns
    pipe_v_ms = pipe_v_ns / NS_PER_MS
    pipe_all_band = hw.primitive_band("P12_intracore_flag", "pipe_all_barrier_ns")
    pipe_all_ms = (pipe_all_band.value if pipe_all_band.found else pipe_v_ns) / NS_PER_MS
    return _TgrSyncLatencies(aiv_sync_ms, cv_sync_ms, mte2_v_ms, v_mte3_ms, pipe_v_ms, pipe_all_ms)


def _tgr_aic_read_caps(
    hw: ResolvedHardwareEnv,
    arch: DieMicroarchSpec,
    active_aics: int,
    cohort_aics: int,
) -> tuple[PipeCapTerm, ...]:
    """Intersect effective-owner P01 AIC read bandwidth with chip total BW cap without double-counting."""
    active = max(1, min(arch.aic_count, active_aics))
    cohort = max(1, min(active, cohort_aics))
    share = cohort / active
    nominal_mte2 = arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(active))
    warm = hw.warm_aic_mte2_bw(active)
    if warm.found:
        warm_mte2_bps = min(nominal_mte2, warm.value)
    else:
        hit_band = hw.primitive_band("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core")
        warm_mte2_bps = min(nominal_mte2, hit_band.value * active) if hit_band.found else nominal_mte2
    nominal_hbm_r = arch.hbm_read_gbps * 1e9
    hbm_r_bps = min(
        nominal_hbm_r,
        hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(nominal_hbm_r),
    )
    cold = hw.cold_aic_hbm_bw(active)
    if cold.found:
        cold_hbm_bps = min(hbm_r_bps, cold.value)
    else:
        aic_dram = next((rate for mode, rate in arch.service_mode_rates_per_s if mode == "mte2_aic_dram"), 0.0)
        cold_hbm_bps = min(hbm_r_bps, aic_dram) if aic_dram > 0.0 else hbm_r_bps
    cold_hbm_bps = min(cold_hbm_bps, warm_mte2_bps)
    cohort_hbm_bps = cold_hbm_bps * share
    cohort_mte2_bps = warm_mte2_bps * share
    if cohort < active:
        cohort_cold = hw.cold_aic_hbm_bw(cohort)
        if cohort_cold.found:
            cohort_hbm_bps = min(cohort_hbm_bps, min(hbm_r_bps, cohort_cold.value))
        cohort_warm = hw.warm_aic_mte2_bw(cohort)
        if cohort_warm.found:
            cohort_mte2_bps = min(cohort_mte2_bps, cohort_warm.value)
        cohort_hbm_bps = min(cohort_hbm_bps, cohort_mte2_bps)
    caps: list[PipeCapTerm] = []
    if cohort_hbm_bps > 0.0:
        caps.append(PipeCapTerm("hbm_r", cohort_hbm_bps / MS_PER_SECOND, rate_scope="chip_total"))
    if cohort_mte2_bps > 0.0:
        caps.append(PipeCapTerm("mte2_aic", cohort_mte2_bps / MS_PER_SECOND, rate_scope="chip_total"))
    return tuple(caps)


def _text_gate_tiling_a5_small(
    m: int, h: int, d: int, r: int, has_gate: bool, is_bf16: bool, is_tuned: bool,
    storage: _Storage, aic_num: int, k_blocks: int, gate_ws_cols: int,
) -> _TextGateTiling:
    used_aic = max(1, aic_num)
    a1b4_small = is_tuned and is_bf16 and (
        m <= _TGR_A5_A1B4_M_MAX or (not has_gate and m < _TGR_SMALL_M_THRESH_A5)
    )
    n4k_reserve = (
        used_aic // _TGR_A5_A1B4_N_TILES
        if (has_gate and used_aic >= _TGR_A5_A1B4_RESERVE_MIN_AIC) else 0
    )
    n4k_split = (used_aic - n4k_reserve) // _TGR_A5_A1B4_N_TILES
    use_a1b4_n4k = a1b4_small and m <= _TGR_A5_A1B4_N4K_M_MAX and n4k_split >= _TGR_A5_A1B4_MIN_SPLIT
    if use_a1b4_n4k:
        down_tile_m = m
        down_tile_n = max(1, _ceil_div(r, _TGR_A5_A1B4_N_TILES))
        down_split_k = min(n4k_split, k_blocks)
        gate_split_k = down_split_k if has_gate else 0
        down_n_tiles = _TGR_A5_A1B4_N_TILES
        down_aics = min(used_aic, down_n_tiles * down_split_k)
        gate_aic_offset = down_aics if (has_gate and n4k_reserve > 0 and used_aic > down_aics) else 0
        gate_aics = (
            min(used_aic - gate_aic_offset, gate_split_k) if gate_aic_offset
            else (min(used_aic, gate_split_k) if has_gate else 0)
        )
        single_aiv = m < used_aic
        fused_reduce_v1 = True
        ws_split_k = down_split_k
    else:
        down_tile_m = _TGR_A5_DOWN_TILE_M_SMALL if m <= _TGR_A5_DOWN_TILE_M_LARGE else _TGR_A5_DOWN_TILE_M_LARGE
        down_tile_n = _TGR_A5_DOWN_TILE_N
        down_n_tiles = _ceil_div(r, down_tile_n)
        down_mn = _ceil_div(m, down_tile_m) * down_n_tiles
        down_split_k = max(1, min(_TGR_A5_MAX_SPLITK, k_blocks, used_aic // down_mn))
        down_aics = min(used_aic, down_mn * down_split_k)
        if has_gate:
            gate_mn = _ceil_div(m, _TGR_A5_GATE_TILE_M)
            gate_split_k = max(1, min(_TGR_A5_MAX_SPLITK, k_blocks, used_aic // gate_mn))
            gate_aics = min(used_aic, gate_mn * gate_split_k)
        else:
            gate_split_k = 0
            gate_aics = 0
        gate_aic_offset = 0
        single_aiv = False
        fused_reduce_v1 = False
        ws_split_k = _TGR_A5_MAX_SPLITK
    c1_stripes = _ceil_div(h, _TGR_A5_C1_TILE_NH)
    c1_aics = max(1, min(used_aic, c1_stripes))
    raw_cols = r + gate_ws_cols
    workspace_bytes = (
        storage.tensor(m, d) + storage.tensor(m, r)
        + _TGR_C0_PINGPONG_SLOTS * storage.tensor(m, raw_cols)
        + _TGR_C0_PINGPONG_SLOTS * m * raw_cols * FP32_BYTES * ws_split_k
        + storage.tensor(m, d)
    )
    return _TextGateTiling(
        True, True, is_tuned and is_bf16, use_a1b4_n4k, False,
        used_aic, m, down_tile_m, down_tile_n, down_split_k, gate_split_k, down_n_tiles,
        down_aics, gate_aics, gate_aic_offset, c1_stripes, c1_aics,
        d, d if has_gate else 0,
        single_aiv, fused_reduce_v1, gate_ws_cols, workspace_bytes,
    )


def _text_gate_tiling_a2_small(
    m: int, d: int, r: int, c: int, has_gate: bool, is_bf16: bool, is_tuned: bool,
    storage: _Storage, aic_num: int, k_blocks: int, gate_ws_cols: int,
) -> _TextGateTiling:
    fullb_max_m = _TGR_A2_TUNED_FULLB_M_MAX if (is_bf16 and has_gate) else _TGR_A2_FULLB_M_MAX
    a2_fullb = is_tuned and m <= fullb_max_m
    c1_stripes = _ceil_div(d, _TGR_A2_L1N1)
    if a2_fullb:
        m_task = _TGR_MTASK_LARGE if m > _TGR_MTASK_LARGE else _TGR_MTASK_MEDIUM
        used_aic = max(1, aic_num)
        down_tile_m = m_task
        down_tile_n = _TGR_A5_DOWN_TILE_N
        down_split_k = min(_TGR_A2_FULLB_SPLITK, k_blocks)
        gate_split_k = down_split_k if has_gate else 0
        down_n_tiles = _ceil_div(r, down_tile_n)
        down_aics = min(used_aic, down_split_k * down_n_tiles)
        gate_aics = min(used_aic, gate_split_k) if has_gate else 0
        gate_aic_offset = 0
        single_aiv = m <= _TGR_A5_A1B4_N4K_M_MAX and m < used_aic
        fused_reduce_v1 = True
        ws_split_k = down_split_k
    else:
        if m >= _TGR_MTASK_LARGE:
            m_task = _align_up(_ceil_div(m, _TGR_SUBBLOCK_PAIR), _TGR_MTASK_SMALL)
        elif m >= _TGR_MTASK_MEDIUM:
            m_task = _TGR_MTASK_LARGE
        else:
            m_task = _TGR_MTASK_SMALL
        n_concat = r + (c if has_gate else 0)
        n_slice_c0 = _ceil_div(n_concat, _TGR_A2_SMALL_L1N0)
        c0_loops = n_slice_c0 * _ceil_div(m_task, _TGR_A2_SMALL_C0_M)
        used_aic = max(1, min(aic_num, max(c0_loops, c1_stripes)))
        down_tile_m = _TGR_A2_SMALL_C0_M
        down_tile_n = _TGR_A2_SMALL_L1N0
        down_split_k = 1
        gate_split_k = 1 if has_gate else 0
        down_n_tiles = _ceil_div(r, down_tile_n)
        m_tiles = _ceil_div(min(m, m_task), down_tile_m)
        down_aics = max(1, min(used_aic, m_tiles * down_n_tiles))
        if has_gate and used_aic > down_aics:
            gate_aic_offset = down_aics
            gate_aics = max(1, min(used_aic - gate_aic_offset, m_tiles))
        else:
            gate_aic_offset = 0
            gate_aics = max(1, min(used_aic, m_tiles)) if has_gate else 0
        single_aiv = False
        fused_reduce_v1 = False
        ws_split_k = 1
    c1_aics = max(1, min(used_aic, c1_stripes))
    n_ws = _align_up(r + (c if has_gate else 0), _TGR_A2_WS_ALIGN)
    splitk_ws = (
        _TGR_C0_PINGPONG_SLOTS * m_task * n_ws * FP32_BYTES * ws_split_k
        if ws_split_k > 1 else 0
    )
    workspace_bytes = (
        storage.tensor(m, d) + storage.tensor(m, r)
        + _TGR_C0_PINGPONG_SLOTS * m_task * (r + (c if has_gate else 0)) * FP32_BYTES
        + splitk_ws
        + storage.tensor(m, d)
    )
    return _TextGateTiling(
        True, False, is_tuned and is_bf16 and has_gate, False, a2_fullb,
        used_aic, m_task, down_tile_m, down_tile_n, down_split_k, gate_split_k, down_n_tiles,
        down_aics, gate_aics, gate_aic_offset, c1_stripes, c1_aics,
        d, d if has_gate else 0,
        single_aiv, fused_reduce_v1, gate_ws_cols, workspace_bytes,
    )


def _text_gate_tiling(
    spec: HyperConnKernelSpec, storage: _Storage, hw: ResolvedHardwareEnv, aic_num: int,
) -> _TextGateTiling:
    params = spec.text_gated.value
    m, h, d, r, c = spec.tokens, spec.hidden_size, params.d_dim, params.rank, params.hc_mult
    has_gate = params.has_gate
    is_a5 = _reg_base(hw)
    is_bf16 = spec.dtype in {"bf16", "bfloat16"}
    is_tuned = (
        aic_num >= _TGR_TUNED_MIN_AIC and d == _TGR_TUNED_D and r == _TGR_TUNED_R
        and c == _TGR_TUNED_C and h == _TGR_TUNED_H
    )
    if is_a5:
        a5_tuned = is_tuned and is_bf16
        small_thresh = (
            (_TGR_A5_TUNED_SMALL_M_GATE if has_gate else _TGR_A5_TUNED_SMALL_M_NO_GATE) + 1
            if a5_tuned else _TGR_SMALL_M_THRESH_A5
        )
    else:
        a2_tuned = is_tuned and is_bf16 and has_gate
        small_thresh = (_TGR_A2_TUNED_SMALL_M_MAX + 1) if a2_tuned else _TGR_SMALL_M_THRESH_A2

    k_blocks = max(1, _ceil_div(d, _TGR_K_ALIGN))
    gate_ws_cols = _align_up(c, _TGR_GATE_PARTIAL_COLS_ALIGN) if (is_a5 and has_gate) else (c if has_gate else 0)
    if m < small_thresh:
        if is_a5:
            return _text_gate_tiling_a5_small(
                m, h, d, r, has_gate, is_bf16, is_tuned, storage, aic_num, k_blocks, gate_ws_cols,
            )
        return _text_gate_tiling_a2_small(
            m, d, r, c, has_gate, is_bf16, is_tuned, storage, aic_num, k_blocks, gate_ws_cols,
        )

    m_task = _TGR_MTASK_LARGE
    if _ceil_div(m, m_task) < aic_num:
        m_task = _TGR_MTASK_MEDIUM
    task_num = _ceil_div(m, m_task)
    used_aic = max(1, min(aic_num, task_num))
    c0_cols = (_align_up(r, _TGR_K_ALIGN) + gate_ws_cols) if is_a5 else (r + (c if has_gate else 0))
    c0_rows = _TGR_MTASK_LARGE if is_a5 else m_task
    c0_slot = storage.tensor(c0_rows, c0_cols) if is_a5 else c0_rows * c0_cols * FP32_BYTES
    workspace_bytes = (
        used_aic * _TGR_RING_XN_SLOTS * storage.tensor(m_task, d)
        + used_aic * _TGR_RING_DOWN_SLOTS * storage.tensor(m_task, r)
        + used_aic * _TGR_C0_PINGPONG_SLOTS * c0_slot
        + storage.tensor(m, d)
    )
    return _TextGateTiling(
        False, is_a5, False, False, False,
        used_aic, m_task, m_task, r, 1, 1 if has_gate else 0, 1,
        used_aic, used_aic if has_gate else 0, 0, used_aic, used_aic,
        d, d if has_gate else 0, False, False, gate_ws_cols, workspace_bytes,
    )


def _emit_tgr_aic_cohort(
    schedule: _Schedule,
    prefix: str,
    owners: tuple[int, ...],
    *,
    x_bytes: int,
    w_bytes: int,
    flops: int,
    mte1_bytes: int,
    fix_bytes: int,
    x_resident: bool,
    w_port: Slot[PortName],
    caps: tuple[PipeCapTerm, ...],
    precision: ComputePrecision,
    storage: _Storage,
    dequant_elems: int,
    after: tuple[str, ...] | None,
) -> str:
    """Emit one AIC cohort's GM loads, optional A2 dequant, Cube matmul, and Fixpipe store."""
    w_after = after
    if x_bytes > 0:
        schedule.move(
            f"{prefix}_x_reload", x_bytes, pipe="mte2_aic",
            resident=x_resident, owners=owners, caps=caps, after=after,
        )
        w_after = None
    schedule.move(
        f"{prefix}_w_read", w_bytes, pipe="mte2_aic",
        owners=owners, operand_ports=(w_port,), caps=caps, after=w_after,
    )
    eff_mte1 = mte1_bytes
    if storage.bits < 16 and precision == "bf16" and dequant_elems > 0:
        schedule.vector(f"{prefix}_dequant", dequant_elems)
        eff_mte1 = 2 * dequant_elems
    placement = (PipePlacement("aic", owners), PipePlacement("mte1", owners)) if owners else ()
    schedule.stage(
        f"{prefix}_matmul",
        work=ResourceWorkTerms(aic_flops=((precision, flops),), mte1_bytes=eff_mte1),
        placement=placement,
    )
    store_name = f"{prefix}_store"
    schedule.move(store_name, fix_bytes, pipe="fixpipe", direction="write", owners=owners)
    return store_name


def _text_gate_a5_c0_small(
    schedule: _Schedule,
    hw: ResolvedHardwareEnv,
    tiling: _TextGateTiling,
    storage: _Storage,
    precision: ComputePrecision,
    *,
    t: int,
    d: int,
    r: int,
    gates: int,
    aic_pool: tuple[int, ...],
    v0_tail: str,
    x_c0_resident: bool,
    w_down_port: Slot[PortName],
    w_gate_port: Slot[PortName],
) -> tuple[list[str], int, int]:
    """Emit A5 small-M C0 down+gate cohorts with exact divmod split-K and owner-local dependencies."""
    pool = aic_pool[:tiling.used_aic]
    m_tiles = (t,) if tiling.a1b4_small else _tgr_dim_tiles(t, tiling.down_tile_m)
    n_tiles = _tgr_dim_tiles(r, tiling.down_tile_n)
    down_k_tiles = _tgr_splitk_tile_ks(d, tiling.down_split_k)
    down_tasks = [(am, an, ak) for am in m_tiles for an in n_tiles for ak in down_k_tiles]

    per_owner_down: dict[int, list[tuple[int, int, int]]] = {}
    for task_idx, task in enumerate(down_tasks):
        owner = pool[task_idx % len(pool)]
        if owner not in per_owner_down:
            per_owner_down[owner] = []
        per_owner_down[owner].append(task)

    down_groups: dict[tuple[int, int, int, int, int, int], list[int]] = {}
    for owner, tasks in per_owner_down.items():
        x_core = sum(storage.tensor(am, ak) for am, _, ak in tasks)
        w_core = sum(storage.tensor(an, ak) for _, an, ak in tasks)
        flops_core = sum(2 * am * ak * an for am, an, ak in tasks)
        mte1_core = x_core + w_core
        fix_core = sum(
            am * an * FP32_BYTES if tiling.down_split_k > 1 else storage.tensor(am, an)
            for am, an, _ in tasks
        )
        dq_core = sum((am + an) * ak for am, an, ak in tasks)
        key = (x_core, w_core, flops_core, mte1_core, fix_core, dq_core)
        if key not in down_groups:
            down_groups[key] = []
        down_groups[key].append(owner)

    active_down = len(per_owner_down)
    gate_disjoint = bool(gates) and tiling.gate_aic_offset > 0
    active_c0 = active_down + (tiling.gate_aics if gate_disjoint else 0)
    owner_down_tail: dict[int, str] = {}
    down_tails: list[str] = []
    for idx, (key, owners_list) in enumerate(down_groups.items()):
        x_core, w_core, flops_core, mte1_core, fix_core, dq_core = key
        owners = tuple(owners_list)
        cnt = len(owners)
        caps = _tgr_aic_read_caps(hw, schedule.arch, active_c0, cnt)
        tail = _emit_tgr_aic_cohort(
            schedule, f"down_c{idx}", owners,
            x_bytes=x_core * cnt, w_bytes=w_core * cnt, flops=flops_core * cnt,
            mte1_bytes=mte1_core * cnt, fix_bytes=fix_core * cnt,
            x_resident=x_c0_resident, w_port=w_down_port, caps=caps,
            precision=precision, storage=storage, dequant_elems=dq_core * cnt,
            after=(v0_tail,),
        )
        down_tails.append(tail)
        for owner in owners:
            owner_down_tail[owner] = tail

    down_partial_bytes = (
        tiling.down_split_k * t * r * FP32_BYTES if tiling.down_split_k > 1 else storage.tensor(t, r)
    )
    gate_partial_bytes = 0
    if not gates:
        return down_tails, down_partial_bytes, gate_partial_bytes

    gate_m_tiles = (t,) if tiling.a1b4_small else _tgr_dim_tiles(t, _TGR_A5_GATE_TILE_M)
    gate_k_tiles = _tgr_splitk_tile_ks(d, tiling.gate_split_k)
    gate_tasks = [(gm, gk) for gm in gate_m_tiles for gk in gate_k_tiles]
    gate_pool = pool[tiling.gate_aic_offset:] if gate_disjoint else pool
    per_owner_gate: dict[int, list[tuple[int, int]]] = {}
    for task_idx, gtask in enumerate(gate_tasks):
        owner = gate_pool[task_idx % len(gate_pool)]
        if owner not in per_owner_gate:
            per_owner_gate[owner] = []
        per_owner_gate[owner].append(gtask)

    gate_groups: dict[tuple[str, int, int, int, int, int, int], list[int]] = {}
    for owner, gtasks in per_owner_gate.items():
        pred = owner_down_tail[owner] if (not gate_disjoint and owner in owner_down_tail) else v0_tail
        gx_core = sum(storage.tensor(gm, gk) for gm, gk in gtasks)
        gw_core = sum(storage.tensor(gates, gk) for _, gk in gtasks)
        gflops_core = sum(2 * gm * gk * gates for gm, gk in gtasks)
        gmte1_core = gx_core + gw_core
        gfix_core = sum(
            gm * tiling.gate_ws_cols * FP32_BYTES if tiling.gate_split_k > 1 else storage.tensor(gm, gates)
            for gm, _ in gtasks
        )
        gdq_core = sum((gm + gates) * gk for gm, gk in gtasks)
        gkey = (pred, gx_core, gw_core, gflops_core, gmte1_core, gfix_core, gdq_core)
        if gkey not in gate_groups:
            gate_groups[gkey] = []
        gate_groups[gkey].append(owner)

    active_gate = active_c0 if gate_disjoint else len(per_owner_gate)
    consumed_down_tails: set[str] = set()
    gate_tails: list[str] = []
    for idx, (gkey, owners_list) in enumerate(gate_groups.items()):
        pred, gx_core, gw_core, gflops_core, gmte1_core, gfix_core, gdq_core = gkey
        owners = tuple(owners_list)
        cnt = len(owners)
        caps = _tgr_aic_read_caps(hw, schedule.arch, active_gate, cnt)
        tail = _emit_tgr_aic_cohort(
            schedule, f"gate_c{idx}", owners,
            x_bytes=gx_core * cnt, w_bytes=gw_core * cnt, flops=gflops_core * cnt,
            mte1_bytes=gmte1_core * cnt, fix_bytes=gfix_core * cnt,
            x_resident=x_c0_resident, w_port=w_gate_port, caps=caps,
            precision=precision, storage=storage, dequant_elems=gdq_core * cnt,
            after=(pred,),
        )
        gate_tails.append(tail)
        if pred != v0_tail:
            consumed_down_tails.add(pred)

    gate_partial_bytes = (
        tiling.gate_split_k * t * tiling.gate_ws_cols * FP32_BYTES
        if tiling.gate_split_k > 1 else storage.tensor(t, gates)
    )
    c0_tails = [tail for tail in down_tails if tail not in consumed_down_tails] + gate_tails
    return c0_tails, down_partial_bytes, gate_partial_bytes


def _text_gate_a2_c0_small(
    schedule: _Schedule,
    hw: ResolvedHardwareEnv,
    tiling: _TextGateTiling,
    storage: _Storage,
    precision: ComputePrecision,
    *,
    t: int,
    d: int,
    r: int,
    gates: int,
    aic_pool: tuple[int, ...],
    v0_tail: str,
    x_c0_resident: bool,
    w_down_port: Slot[PortName],
    w_gate_port: Slot[PortName],
) -> tuple[list[str], int, int]:
    """Emit A3 non-specialized small-M C0: ``ceil(R/64)`` down tiles + independent gate tail tile."""
    pool = aic_pool[:tiling.used_aic]
    m_tiles = _tgr_dim_tiles(t, _TGR_A2_SMALL_C0_M)
    down_n_tiles = _tgr_dim_tiles(r, _TGR_A2_SMALL_L1N0)
    all_tasks: list[tuple[bool, int, int]] = []
    for am in m_tiles:
        for an in down_n_tiles:
            all_tasks.append((False, am, an))
        if gates:
            all_tasks.append((True, am, gates))

    wave_size = len(pool)
    prev_wave_tails: tuple[str, ...] = (v0_tail,)
    for wave_idx, offset in enumerate(range(0, len(all_tasks), wave_size)):
        wave_tasks = all_tasks[offset:offset + wave_size]
        active_wave = len(wave_tasks)
        down_groups: dict[tuple[int, int], list[int]] = {}
        gate_groups: dict[tuple[int, int], list[int]] = {}
        for slot_idx, (is_gate, am, an) in enumerate(wave_tasks):
            owner = pool[slot_idx]
            target = gate_groups if is_gate else down_groups
            key = (am, an)
            if key not in target:
                target[key] = []
            target[key].append(owner)
        wave_tails: list[str] = []
        for idx, ((am, an), owners_list) in enumerate(down_groups.items()):
            owners = tuple(owners_list)
            cnt = len(owners)
            caps = _tgr_aic_read_caps(hw, schedule.arch, active_wave, cnt)
            x_tile = storage.tensor(am, d) * cnt
            w_tile = storage.tensor(an, d) * cnt
            tail = _emit_tgr_aic_cohort(
                schedule, f"a2_c0_w{wave_idx}_down_{idx}", owners,
                x_bytes=x_tile, w_bytes=w_tile, flops=2 * am * d * an * cnt,
                mte1_bytes=x_tile + w_tile, fix_bytes=storage.tensor(am, an) * cnt,
                x_resident=x_c0_resident, w_port=w_down_port, caps=caps,
                precision=precision, storage=storage, dequant_elems=(am + an) * d * cnt,
                after=prev_wave_tails,
            )
            wave_tails.append(tail)
        for idx, ((am, an), owners_list) in enumerate(gate_groups.items()):
            owners = tuple(owners_list)
            cnt = len(owners)
            caps = _tgr_aic_read_caps(hw, schedule.arch, active_wave, cnt)
            x_tile = storage.tensor(am, d) * cnt
            w_tile = storage.tensor(an, d) * cnt
            tail = _emit_tgr_aic_cohort(
                schedule, f"a2_c0_w{wave_idx}_gate_{idx}", owners,
                x_bytes=x_tile, w_bytes=w_tile, flops=2 * am * d * an * cnt,
                mte1_bytes=x_tile + w_tile, fix_bytes=storage.tensor(am, an) * cnt,
                x_resident=x_c0_resident, w_port=w_gate_port, caps=caps,
                precision=precision, storage=storage, dequant_elems=(am + an) * d * cnt,
                after=prev_wave_tails,
            )
            wave_tails.append(tail)
        prev_wave_tails = tuple(wave_tails)
    return list(prev_wave_tails), storage.tensor(t, r), (storage.tensor(t, gates) if gates else 0)


def _text_gate_splitk_reduce(
    schedule: _Schedule, tiling: _TextGateTiling, storage: _Storage,
    t: int, r: int, gates: int, act_bytes: int, gate_bytes: int,
    down_partial_bytes: int, gate_partial_bytes: int,
    launched_aivs: tuple[int, ...], v1_owners: tuple[int, ...],
    sync: _TgrSyncLatencies,
    ws_reduce_down: int, ws_reduce_gate: int, ws_v1_raw: int,
) -> None:
    need_down_reduce = tiling.down_split_k > 1
    need_gate_reduce = bool(gates) and tiling.gate_split_k > 1
    if not need_down_reduce and not need_gate_reduce:
        raw_bytes = act_bytes + gate_bytes
        schedule.move("down_output_reload", raw_bytes, pipe="mte2_aiv",
                      resident=_fits_l2(schedule.arch, ws_v1_raw), owners=v1_owners)
        return
    if need_down_reduce:
        reduce_down_owners = (
            v1_owners if tiling.fused_reduce_v1
            else launched_aivs[:max(1, min(len(launched_aivs), _ceil_div(t * r, _TGR_K_ALIGN)))]
        )
        max_elems_chunk = max(1, _TGR_SPLITK_REDUCE_UB_BYTES // (FP32_BYTES * (tiling.down_split_k + 1)))
        down_waves = max(1, _ceil_div(t * r, len(reduce_down_owners) * max_elems_chunk))
        schedule.move("splitk_down_partials_reload", down_partial_bytes, pipe="mte2_aiv",
                      resident=_fits_l2(schedule.arch, ws_reduce_down), owners=reduce_down_owners)
        schedule.vector(
            "splitk_down_reduce", t * r * tiling.down_split_k, owners=reduce_down_owners,
            latency_ms=down_waves * (sync.mte2_v_ms + (tiling.down_split_k - 1) * sync.pipe_v_ms),
        )
        if not tiling.fused_reduce_v1:
            schedule.move(
                "splitk_down_reduced_store", act_bytes, pipe="mte3", direction="write",
                owners=reduce_down_owners,
                latency_ms=down_waves * sync.v_mte3_ms + sync.pipe_all_ms,
            )
    if need_gate_reduce:
        reduce_gate_owners = _row_aiv_owners(t, storage.tensor(1, gates), launched_aivs)
        gate_waves = _ceil_div(t, len(reduce_gate_owners))
        schedule.move("splitk_gate_partials_reload", gate_partial_bytes, pipe="mte2_aiv",
                      resident=_fits_l2(schedule.arch, ws_reduce_gate), owners=reduce_gate_owners)
        schedule.vector(
            "splitk_gate_reduce", t * gates * tiling.gate_split_k, owners=reduce_gate_owners,
            latency_ms=gate_waves * (sync.mte2_v_ms + (tiling.gate_split_k - 1) * sync.pipe_v_ms),
        )
        if not tiling.fused_reduce_v1:
            schedule.move(
                "splitk_gate_reduced_store", gate_bytes, pipe="mte3", direction="write",
                owners=reduce_gate_owners,
                latency_ms=gate_waves * sync.v_mte3_ms + sync.pipe_all_ms,
            )
    if not tiling.fused_reduce_v1:
        if sync.aiv_sync_ms > 0.0:
            schedule.stage("splitk_reduce_sync", latency_ms=sync.aiv_sync_ms)
        raw_bytes = act_bytes + gate_bytes
        schedule.move("down_output_reload", raw_bytes, pipe="mte2_aiv",
                      resident=_fits_l2(schedule.arch, ws_v1_raw), owners=v1_owners)


def _text_gate_a5_c1_epilogue(
    schedule: _Schedule,
    hw: ResolvedHardwareEnv,
    tiling: _TextGateTiling,
    storage: _Storage,
    precision: ComputePrecision,
    *,
    t: int,
    h: int,
    r: int,
    channels: int,
    aic_pool: tuple[int, ...],
    launched_aivs: tuple[int, ...],
    subblocks: int,
    v1_tail: str,
    sync: _TgrSyncLatencies,
    small_sync_ms: float,
    act_c1_resident: bool,
    c1_slot_resident: bool,
    v0_to_v2_resident: bool,
    w_up_port: Slot[PortName],
    mixed_port: Slot[PortName],
) -> None:
    """Emit A5 small-M C1+V2 2-slot ping-pong (``slot = c & 1``) across ``NH=96`` stripes."""
    small_tile = t <= _TGR_A5_C1_TM_SMALL
    tm = _TGR_A5_C1_TM_SMALL if small_tile else _TGR_A5_C1_TM_LARGE
    act_resident_l1 = (not small_tile) and r <= _TGR_A5_C1_LK_LARGE
    m_tiles = _tgr_dim_tiles(t, tm)
    h_stripes = _tgr_dim_tiles(h, _TGR_A5_C1_TILE_NH)
    stripe_tasks = [(am, an) for am in m_tiles for an in h_stripes]
    pool = aic_pool[:tiling.used_aic]

    per_cid: dict[int, list[tuple[int, int]]] = {}
    for idx, task in enumerate(stripe_tasks):
        cid = idx % len(pool)
        if cid not in per_cid:
            per_cid[cid] = []
        per_cid[cid].append(task)

    cohorts: dict[tuple[int, int, int, int], list[int]] = {}
    for cid, tasks in per_cid.items():
        am_sum = sum(am for am, _ in tasks)
        elems_core = sum(am * an for am, an in tasks)
        an_sum = sum(an for _, an in tasks)
        max_am = max(am for am, _ in tasks)
        key = (am_sum, an_sum, elems_core, max_am)
        if key not in cohorts:
            cohorts[key] = []
        cohorts[key].append(cid)

    active_c1 = len(per_cid)
    drain_tails: list[str] = []
    for cohort_idx, (key, cid_list) in enumerate(cohorts.items()):
        am_sum, an_sum, elems_core, max_am = key
        cube_owners = tuple(pool[cid] for cid in cid_list)
        cnt = len(cube_owners)
        active_sub = max(1, min(max_am, subblocks))
        vec_list = [
            launched_aivs[cid * subblocks + sub]
            for cid in cid_list
            for sub in range(active_sub)
            if cid * subblocks + sub < len(launched_aivs)
        ]
        vec_owners = tuple(vec_list) if vec_list else launched_aivs[:1]
        c1_caps = _tgr_aic_read_caps(hw, schedule.arch, active_c1, cnt)

        pfx = f"c1_s{cohort_idx}"
        act_slice = storage.tensor(am_sum, r) * cnt
        w_up_slice = storage.tensor(an_sum, r) * cnt
        up_slice = storage.tensor(elems_core, 1) * cnt
        up_flops = 2 * elems_core * r * cnt
        up_mte1 = act_slice + w_up_slice
        rows_per_aiv = max(1, _ceil_div(am_sum, active_sub))
        v2_stripes = _ceil_div(rows_per_aiv, _TGR_V2_STRIPE_ROWS)

        prev_cube_done: str | None = None
        prev_aiv_done: str | None = None
        slot_release: dict[int, str] = {}
        for ch in range(channels):
            slot = ch & 1
            emit_flag = _TGR_A5_C1_EMIT_FLAG_BASE + slot
            release_flag = _TGR_A5_C1_RELEASE_FLAG_BASE + slot
            cube_deps: list[str] = [v1_tail if prev_cube_done is None else prev_cube_done]
            if slot in slot_release and slot_release[slot] not in cube_deps:
                cube_deps.append(slot_release[slot])
            cube_after = tuple(cube_deps)

            need_act_reload = (ch == 0) or (not act_resident_l1)
            w_after: tuple[str, ...] | None = cube_after
            if need_act_reload:
                schedule.move(
                    f"{pfx}_c{ch}_act_reload", act_slice, pipe="mte2_aic",
                    resident=act_c1_resident, owners=cube_owners, caps=c1_caps, after=cube_after,
                )
                w_after = None
            schedule.move(
                f"{pfx}_c{ch}_w_up_read", w_up_slice, pipe="mte2_aic",
                owners=cube_owners, operand_ports=(w_up_port,), caps=c1_caps, after=w_after,
            )
            schedule.stage(
                f"{pfx}_c{ch}_up_matmul",
                work=ResourceWorkTerms(aic_flops=((precision, up_flops),), mte1_bytes=up_mte1),
                placement=(PipePlacement("aic", cube_owners), PipePlacement("mte1", cube_owners)),
            )
            schedule.move(
                f"{pfx}_c{ch}_up_store", up_slice, pipe="fixpipe", direction="write", owners=cube_owners,
            )
            emit_stage = f"{pfx}_c{ch}_emit_f{emit_flag}"
            schedule.stage(emit_stage, latency_ms=sync.pipe_all_ms + sync.cv_sync_ms)
            prev_cube_done = emit_stage

            aiv_after = (emit_stage,) if prev_aiv_done is None else (emit_stage, prev_aiv_done)
            schedule.move(
                f"{pfx}_c{ch}_up_reload", up_slice, pipe="mte2_aiv",
                resident=c1_slot_resident, owners=vec_owners, after=aiv_after,
            )
            schedule.move(
                f"{pfx}_c{ch}_xn_reload", up_slice, pipe="mte2_aiv",
                resident=v0_to_v2_resident, owners=vec_owners,
            )
            pipe_v_barriers = (
                _TGR_V2_PIPE_V_BARRIERS_FIRST_CHANNEL if ch == 0 else _TGR_V2_PIPE_V_BARRIERS_BASE
            )
            v2_intracore_ms = v2_stripes * (sync.mte2_v_ms + pipe_v_barriers * sync.pipe_v_ms)
            mix_ops = elems_core * cnt * (
                _TGR_V2_CHANNEL_OPS_PER_ELEM + int(ch == channels - 1)
            )
            schedule.vector(f"{pfx}_c{ch}_v2_mix", mix_ops, owners=vec_owners, latency_ms=v2_intracore_ms)
            if ch == channels - 1:
                schedule.move(
                    f"{pfx}_text_output", up_slice, pipe="mte3", direction="write",
                    owners=vec_owners, latency_ms=v2_stripes * sync.v_mte3_ms,
                    operand_ports=(mixed_port,),
                )
            release_stage = f"{pfx}_c{ch}_release_f{release_flag}"
            schedule.stage(release_stage, latency_ms=v2_stripes * sync.pipe_all_ms + sync.cv_sync_ms)
            slot_release[slot] = release_stage
            prev_aiv_done = release_stage

        drain_deps = tuple(slot_release[s] for s in sorted(slot_release))
        drain_stage = f"{pfx}_slot_drain"
        schedule.stage(drain_stage, latency_ms=sync.pipe_all_ms, after=drain_deps)
        drain_tails.append(drain_stage)

    if small_sync_ms > 0.0:
        schedule.stage("epilogue_sync_all", latency_ms=small_sync_ms, after=tuple(drain_tails))
    elif len(drain_tails) > 1:
        schedule.stage("c1_epilogue_join", after=tuple(drain_tails))


def _text_gate_a2_c1_small(
    schedule: _Schedule,
    hw: ResolvedHardwareEnv,
    tiling: _TextGateTiling,
    storage: _Storage,
    precision: ComputePrecision,
    *,
    t: int,
    h: int,
    d: int,
    r: int,
    mixing: int,
    aic_pool: tuple[int, ...],
    launched_aivs: tuple[int, ...],
    subblocks: int,
    v1_tail: str,
    sync: _TgrSyncLatencies,
    small_sync_ms: float,
    act_c1_resident: bool,
    c1_v2_resident: bool,
    v0_to_v2_resident: bool,
    w_up_port: Slot[PortName],
    mixed_port: Slot[PortName],
) -> None:
    """Emit A3 non-specialized small-M C1 wave schedule (``ceil(D/256)`` tiles) + V2 epilogue."""
    pool = aic_pool[:tiling.used_aic]
    m_tiles = _tgr_dim_tiles(t, _TGR_A2_C1_L1M)
    n_tiles = _tgr_dim_tiles(d, _TGR_A2_L1N1)
    c1_tasks = [(am, an) for am in m_tiles for an in n_tiles]
    act_l1_resident = t <= _TGR_A2_C1_L1M and r <= _TGR_A2_C1_L1K

    wave_size = len(pool)
    prev_tails: tuple[str, ...] = (v1_tail,)
    for wave_idx, offset in enumerate(range(0, len(c1_tasks), wave_size)):
        wave_tasks = c1_tasks[offset:offset + wave_size]
        active_wave = len(wave_tasks)
        groups: dict[tuple[int, int], list[int]] = {}
        for slot_idx, key in enumerate(wave_tasks):
            if key not in groups:
                groups[key] = []
            groups[key].append(pool[slot_idx])
        wave_tails: list[str] = []
        for idx, ((am, an), owners_list) in enumerate(groups.items()):
            owners = tuple(owners_list)
            cnt = len(owners)
            caps = _tgr_aic_read_caps(hw, schedule.arch, active_wave, cnt)
            need_act = (wave_idx == 0) or (not act_l1_resident)
            act_slice = storage.tensor(am, r) * cnt
            w_slice = storage.tensor(an, r) * cnt
            tail = _emit_tgr_aic_cohort(
                schedule, f"a2_c1_w{wave_idx}_g{idx}", owners,
                x_bytes=act_slice if need_act else 0, w_bytes=w_slice,
                flops=2 * am * r * an * cnt, mte1_bytes=act_slice + w_slice,
                fix_bytes=storage.tensor(am, an) * cnt,
                x_resident=act_c1_resident, w_port=w_up_port, caps=caps,
                precision=precision, storage=storage, dequant_elems=(am + an) * r * cnt,
                after=prev_tails,
            )
            wave_tails.append(tail)
        prev_tails = tuple(wave_tails)

    if sync.cv_sync_ms > 0.0:
        schedule.stage("c1_v2_sync", latency_ms=sync.cv_sync_ms, after=prev_tails)
    elif len(prev_tails) > 1:
        schedule.stage("c1_v2_join", after=prev_tails)

    v2_owners = launched_aivs[:max(1, min(len(launched_aivs), tiling.c1_aics * min(t, subblocks)))]
    x_bytes = storage.tensor(t, d)
    schedule.move("up_output_reload", x_bytes, pipe="mte2_aiv", resident=c1_v2_resident, owners=v2_owners)
    schedule.move("normalized_input_for_mix", x_bytes, pipe="mte2_aiv", resident=v0_to_v2_resident, owners=v2_owners)
    schedule.vector("gated_reduction", mixing, owners=v2_owners)
    schedule.move("text_output", storage.tensor(t, h), pipe="mte3", direction="write",
                  owners=v2_owners, operand_ports=(mixed_port,))
    if small_sync_ms > 0.0:
        schedule.stage("epilogue_sync_all", latency_ms=small_sync_ms)


def _text_gate_ring_c0(
    schedule: _Schedule,
    hw: ResolvedHardwareEnv,
    tiling: _TextGateTiling,
    storage: _Storage,
    precision: ComputePrecision,
    *,
    t: int,
    d: int,
    r: int,
    gates: int,
    x: int,
    act_bytes: int,
    gate_bytes: int,
    aic_pool: tuple[int, ...],
    v0_tail: str,
    x_c0_resident: bool,
    w_down_port: Slot[PortName],
    w_gate_port: Slot[PortName],
) -> tuple[list[str], int, int]:
    """Emit large-M ring or A3 fullB C0 down+gate projections with effective-owner P01 read caps."""
    down_owners = aic_pool[:tiling.down_aics]
    down_caps = _tgr_aic_read_caps(hw, schedule.arch, len(down_owners), len(down_owners))
    schedule.move("normalized_input_reload", x * tiling.down_n_tiles, pipe="mte2_aic",
                  resident=x_c0_resident, owners=down_owners, caps=down_caps, after=(v0_tail,))
    schedule.matrix("down_projection", t, d, r, storage, precision,
                    splits=tiling.down_split_k, operand_loaded=True, weight_port=w_down_port,
                    owners=down_owners, k_padded=tiling.down_k_padded,
                    operand_reuses=tiling.down_n_tiles, read_caps=down_caps)
    down_partial_bytes = (
        tiling.down_split_k * t * r * FP32_BYTES if tiling.down_split_k > 1 else act_bytes
    )
    schedule.move(
        "splitk_down_partials_store" if tiling.down_split_k > 1 else "down_output_store",
        down_partial_bytes, pipe="fixpipe", direction="write", owners=down_owners,
    )
    c0_tails = [schedule.stages[-1].stage_id]

    gate_partial_bytes = 0
    if gates:
        gate_owners = aic_pool[tiling.gate_aic_offset:tiling.gate_aic_offset + tiling.gate_aics]
        gate_caps = _tgr_aic_read_caps(hw, schedule.arch, len(gate_owners), len(gate_owners))
        gate_after = (v0_tail,) if tiling.gate_aic_offset > 0 else None
        schedule.move("gate_input_reload", x, pipe="mte2_aic", resident=x_c0_resident,
                      owners=gate_owners, caps=gate_caps, after=gate_after)
        schedule.matrix("gate_projection", t, d, gates, storage, precision,
                        splits=tiling.gate_split_k, operand_loaded=True, weight_port=w_gate_port,
                        owners=gate_owners, k_padded=tiling.gate_k_padded, read_caps=gate_caps)
        gate_partial_bytes = (
            tiling.gate_split_k * t * tiling.gate_ws_cols * FP32_BYTES
            if tiling.gate_split_k > 1 else gate_bytes
        )
        schedule.move(
            "splitk_gate_partials_store" if tiling.gate_split_k > 1 else "gate_output_store",
            gate_partial_bytes, pipe="fixpipe", direction="write", owners=gate_owners,
        )
        if tiling.gate_aic_offset > 0:
            c0_tails.append(schedule.stages[-1].stage_id)
        else:
            c0_tails = [schedule.stages[-1].stage_id]
    return c0_tails, down_partial_bytes, gate_partial_bytes


def _text_gate(schedule: _Schedule, op: PhysicalKernelOp, hw: ResolvedHardwareEnv,
               spec: HyperConnKernelSpec, storage: _Storage, precision: ComputePrecision) -> None:
    params = spec.text_gated.value if spec.text_gated.present else None
    if params is None or min(params.hc_mult, params.d_dim, params.rank) < 1:
        raise ValueError("hyper_connections_invalid_text_gate_params")
    t, h, d, r, c = spec.tokens, spec.hidden_size, params.d_dim, params.rank, params.hc_mult
    _, norm_work, activation, mixing, gates = text_gated_arithmetic(spec)
    aic_pool = _aic_owners(op, schedule, schedule.arch.aic_count)
    aiv_pool = _aiv_owners(op, schedule, schedule.arch.aiv_count)
    tiling = _text_gate_tiling(spec, storage, hw, len(aic_pool))
    subblocks = _TGR_SUBBLOCK_SINGLE if tiling.single_aiv else _TGR_SUBBLOCK_PAIR
    launched_aivs = aiv_pool[:max(1, min(len(aiv_pool), tiling.used_aic * subblocks))]
    sync = _tgr_sync_latencies_ms(hw, single_aiv=tiling.single_aiv)
    small_sync_ms = sync.aiv_sync_ms if tiling.small_m else 0.0

    x = storage.tensor(t, d)
    act_bytes = storage.tensor(t, r)
    gate_bytes = storage.tensor(t, gates)
    w_down_bytes = storage.tensor(r, d)
    w_gate_bytes = storage.tensor(gates, d)
    w_up_bytes = storage.tensor(d, r)
    x_c0_resident = _fits_l2(schedule.arch, x + w_down_bytes + w_gate_bytes)

    schedule.workspace = max(schedule.workspace, tiling.workspace_bytes)
    nh = min(h, _TGR_A5_C1_TILE_NH)
    stripe_rows = min(t, _TGR_V2_STRIPE_ROWS)
    v2_ub = (
        min(t, _TGR_V2_ACC_MAX_ROWS) * nh * FP32_BYTES
        + _TGR_V2_TEMP_BUFFERS * (storage.tensor(stripe_rows, nh) + stripe_rows * nh * FP32_BYTES)
    )
    schedule.ub = max(schedule.ub, min(schedule.arch.ub_bytes, v2_ub))

    x_port = schedule.input_port("x", "input", "hidden_states")
    gamma_port = schedule.input_port("gamma", "norm_weight")
    w_down_port = schedule.input_port("w_down", "down_weight")
    w_gate_port = schedule.input_port("w_gate")
    w_up_port = schedule.input_port("w_up", "up_weight")
    mixed_port = schedule.output_port("mixed", "y", "output")
    inject_port = schedule.output_port("inject", "gate", "gates")

    # Stage 1: input/residual load -> RMSNorm (V0) -> publish normalized_input -> P13 sync.
    v0_owners = _row_aiv_owners(t, storage.tensor(1, d), launched_aivs)
    schedule.move("text_input", x, FP32_BYTES * d * int(params.has_gamma),
                  owners=v0_owners, operand_ports=(x_port, gamma_port))
    schedule.vector("input_rms", sum(norm_work), owners=v0_owners)
    schedule.move("normalized_input_store", x, pipe="mte3", direction="write", owners=v0_owners)
    if small_sync_ms + sync.cv_sync_ms > 0.0:
        schedule.stage("v0_sync_all" if tiling.small_m else "v0_sync",
                       latency_ms=small_sync_ms + sync.cv_sync_ms)
    v0_tail = schedule.stages[-1].stage_id

    # Stage 2 & 3: C0 down + gate projection -> partial/raw publication (GM workspace).
    if tiling.small_m and tiling.is_a5:
        c0_tails, down_partial_bytes, gate_partial_bytes = _text_gate_a5_c0_small(
            schedule, hw, tiling, storage, precision,
            t=t, d=d, r=r, gates=gates, aic_pool=aic_pool, v0_tail=v0_tail,
            x_c0_resident=x_c0_resident, w_down_port=w_down_port, w_gate_port=w_gate_port,
        )
    elif tiling.small_m and not tiling.a2_fullb:
        c0_tails, down_partial_bytes, gate_partial_bytes = _text_gate_a2_c0_small(
            schedule, hw, tiling, storage, precision,
            t=t, d=d, r=r, gates=gates, aic_pool=aic_pool, v0_tail=v0_tail,
            x_c0_resident=x_c0_resident, w_down_port=w_down_port, w_gate_port=w_gate_port,
        )
    else:
        c0_tails, down_partial_bytes, gate_partial_bytes = _text_gate_ring_c0(
            schedule, hw, tiling, storage, precision,
            t=t, d=d, r=r, gates=gates, x=x, act_bytes=act_bytes, gate_bytes=gate_bytes,
            aic_pool=aic_pool, v0_tail=v0_tail, x_c0_resident=x_c0_resident,
            w_down_port=w_down_port, w_gate_port=w_gate_port,
        )

    # Stage 4: cross-core reduction (P13 SyncAll / barrier) + V1 activation/gating.
    c0_sync_ms = sync.cv_sync_ms + small_sync_ms
    if c0_sync_ms > 0.0:
        schedule.stage("splitk_c0_sync" if tiling.down_split_k > 1 else "c0_sync",
                       latency_ms=c0_sync_ms, after=tuple(c0_tails))
    elif len(c0_tails) > 1:
        schedule.stage("c0_join", after=tuple(c0_tails))

    ws_reduce_down = down_partial_bytes + w_down_bytes + w_gate_bytes
    ws_reduce_gate = gate_partial_bytes + down_partial_bytes + w_gate_bytes
    ws_v1_raw = act_bytes + gate_bytes
    v1_row_cols = gates if gates else r
    v1_owners = _row_aiv_owners(t, storage.tensor(1, v1_row_cols), launched_aivs)
    _text_gate_splitk_reduce(
        schedule, tiling, storage, t, r, gates, act_bytes, gate_bytes,
        down_partial_bytes, gate_partial_bytes, launched_aivs, v1_owners,
        sync, ws_reduce_down, ws_reduce_gate, ws_v1_raw,
    )

    schedule.vector("down_activation", activation, owners=v1_owners)
    schedule.move("activated_lowrank_store", act_bytes, pipe="mte3", direction="write", owners=v1_owners)
    if gates:
        schedule.move("inject_output", gate_bytes, pipe="mte3", direction="write",
                      owners=v1_owners, operand_ports=(inject_port,))
    if small_sync_ms + sync.cv_sync_ms > 0.0:
        schedule.stage("v1_sync_all" if tiling.small_m else "v1_sync",
                       latency_ms=small_sync_ms + sync.cv_sync_ms)
    v1_tail = schedule.stages[-1].stage_id

    # Stage 5: up-projection (C1) -> vector gating/weighted sum (V2) -> output publication.
    act_c1_resident = _fits_l2(schedule.arch, act_bytes + w_up_bytes)
    c1_slot_resident = _fits_l2(schedule.arch, _TGR_A5_C1_PINGPONG_SLOTS * storage.tensor(t, h) + storage.tensor(h, r))
    c1_v2_resident = _fits_l2(schedule.arch, x + w_up_bytes)
    v0_to_v2_resident = _fits_l2(
        schedule.arch, x + w_down_bytes + w_gate_bytes + w_up_bytes + down_partial_bytes + gate_partial_bytes + act_bytes,
    )

    if tiling.small_m and tiling.is_a5:
        _text_gate_a5_c1_epilogue(
            schedule, hw, tiling, storage, precision,
            t=t, h=h, r=r, channels=c, aic_pool=aic_pool, launched_aivs=launched_aivs,
            subblocks=subblocks, v1_tail=v1_tail, sync=sync, small_sync_ms=small_sync_ms,
            act_c1_resident=act_c1_resident, c1_slot_resident=c1_slot_resident,
            v0_to_v2_resident=v0_to_v2_resident, w_up_port=w_up_port, mixed_port=mixed_port,
        )
        return
    if tiling.small_m and not tiling.a2_fullb:
        _text_gate_a2_c1_small(
            schedule, hw, tiling, storage, precision,
            t=t, h=h, d=d, r=r, mixing=mixing, aic_pool=aic_pool, launched_aivs=launched_aivs,
            subblocks=subblocks, v1_tail=v1_tail, sync=sync, small_sync_ms=small_sync_ms,
            act_c1_resident=act_c1_resident, c1_v2_resident=c1_v2_resident,
            v0_to_v2_resident=v0_to_v2_resident, w_up_port=w_up_port, mixed_port=mixed_port,
        )
        return

    c1_owners = aic_pool[:tiling.c1_aics]
    c1_caps = _tgr_aic_read_caps(hw, schedule.arch, len(c1_owners), len(c1_owners))
    v2_owners = (
        launched_aivs[:max(1, min(len(launched_aivs), tiling.c1_aics * min(t, subblocks)))]
        if tiling.small_m else launched_aivs
    )
    act_broadcast = tiling.c1_aics if tiling.small_m else 1
    schedule.move("activated_lowrank_reload", act_bytes * act_broadcast, pipe="mte2_aic",
                  resident=act_c1_resident, owners=c1_owners, caps=c1_caps)
    schedule.matrix("up_projection", t, r, d, storage, precision,
                    operand_loaded=True, weight_port=w_up_port, owners=c1_owners,
                    operand_reuses=act_broadcast, read_caps=c1_caps)
    schedule.move("up_output_store", x, pipe="fixpipe", direction="write", owners=c1_owners)
    if sync.cv_sync_ms > 0.0:
        schedule.stage("c1_v2_sync", latency_ms=sync.cv_sync_ms)
    schedule.move("up_output_reload", x, pipe="mte2_aiv", resident=c1_v2_resident, owners=v2_owners)
    schedule.move("normalized_input_for_mix", x, pipe="mte2_aiv", resident=v0_to_v2_resident, owners=v2_owners)
    schedule.vector("gated_reduction", mixing, owners=v2_owners)
    schedule.move("text_output", storage.tensor(t, h), pipe="mte3", direction="write",
                  owners=v2_owners, operand_ports=(mixed_port,))
    if small_sync_ms > 0.0:
        schedule.stage("epilogue_sync_all", latency_ms=small_sync_ms)


def _engram(schedule: _Schedule, spec: HyperConnKernelSpec, storage: _Storage) -> None:
    params = spec.engram_gate.value if spec.engram_gate.present else None
    if params is None or not 0 <= params.active_tokens <= spec.tokens or params.branches < 1:
        raise ValueError("hyper_connections_invalid_engram_params")
    rows, h = spec.tokens * params.branches, spec.hidden_size
    chunk = min(params.chunk_dim or h, h, (schedule.arch.ub_bytes - 12) // 12)
    if chunk < 1:
        raise ValueError("hyper_connections_engram_ub_exceeded")
    schedule.ub = chunk * 12 + 12
    size = storage.tensor(rows, h)
    query_port = schedule.input_port("hidden", "hidden_states", "x", "query", "q")
    schedule.move("engram_gate_inputs", size, size, storage.tensor(1, h), storage.tensor(1, h), rows,
                  operand_ports=(query_port, schedule.input_port("kv", "key", "k"),
                                 schedule.input_port("query_weight", "q_weight"),
                                 schedule.input_port("key_weight", "k_weight"),
                                 schedule.input_port("token_mask", "active_mask", "mask")))
    schedule.vector("engram_reduce_and_gate", rows * (3 * (h - 1) + 5 * h + 21))
    schedule.move("engram_values", size, size * int(chunk < h),
                  operand_ports=(schedule.input_port("kv", "value", "v"), query_port))
    schedule.vector("engram_add", 2 * rows * h)
    schedule.move("engram_output", size, pipe="mte3", direction="write",
                  operand_ports=(schedule.output_port("output", "y", "out"),))


def _auxiliary_hc_work(op: PhysicalKernelOp, implementation: str) -> tuple[int, int, int]:
    """Derive ``(read_bytes, vector_ops, write_bytes)`` for split HC, Mean, and Engram/PLE gates."""
    spec = op.spec
    if implementation == cann_symbols.Mean:
        if spec.kind != "hyper_conn":
            raise ValueError("hyper_connections_mean_requires_hyper_conn_spec")
        rows, hidden = spec.tokens, spec.hidden_size
        elem = int(dtype_bytes(spec.dtype))
        streams = (
            spec.mhc.value.hc_mult if spec.mhc.present
            else (op.inputs[0].logical_shape[-1] // hidden if op.inputs and op.inputs[0].logical_shape and hidden else 1)
        )
        read = op.inputs[0].payload_bytes if op.inputs else rows * streams * hidden * elem
        write = op.outputs[0].payload_bytes if op.outputs else rows * hidden * elem
        return read, rows * hidden * streams, write
    if implementation in {HC_COMBINE, HC_COMBINE_FINAL}:
        if spec.kind == "hyper_conn":
            rows, hidden = spec.tokens, spec.hidden_size
            streams = spec.mhc.value.hc_mult if spec.mhc.present else 1
            elem = int(dtype_bytes(spec.dtype))
            if spec.variant == "mhc_pre_mix":
                return (
                    rows * streams * (hidden * elem + FP32_BYTES),
                    rows * hidden * (2 * streams - 1),
                    rows * hidden * elem,
                )
            has_injection = any(port.port_name == "injection" for port in op.input_ports)
            injected = has_injection or len(op.inputs) > 2
            if implementation == HC_COMBINE_FINAL and not injected:
                return (
                    rows * streams * (hidden * elem + FP32_BYTES),
                    2 * rows * hidden * streams,
                    rows * hidden * elem,
                )
            return (
                rows * (streams * hidden + hidden + (streams if injected else 0)) * elem,
                hc_combine_arithmetic(rows, hidden, streams, injected),
                rows * streams * hidden * elem,
            )
        if spec.kind != "vector_norm":
            raise ValueError("hyper_connections_combine_requires_typed_spec")
        elem_in = int(dtype_bytes(spec.input_dtype))
        elem_out = int(dtype_bytes(spec.output_dtype))
        read = sum(tensor.payload_bytes for tensor in op.inputs) if op.inputs else spec.rows * spec.width * elem_in
        write = sum(tensor.payload_bytes for tensor in op.outputs) if op.outputs else spec.rows * spec.width * elem_out
        return read, spec.rows * spec.width, write
    if spec.kind != "vector_norm":
        raise ValueError("hyper_connections_auxiliary_requires_vector_norm_spec")
    elem_in = int(dtype_bytes(spec.input_dtype))
    elem_out = int(dtype_bytes(spec.output_dtype))
    if implementation == "hc_inv_rms":
        if op.inputs and len(op.inputs[0].logical_shape) >= 2:
            rows = op.inputs[0].logical_shape[0]
            cols = prod(op.inputs[0].logical_shape[1:])
        else:
            rows, cols = spec.rows, spec.width
        read = op.inputs[0].payload_bytes if op.inputs else rows * cols * elem_in
        write = op.outputs[0].payload_bytes if op.outputs else rows * elem_out
        return read, rows * (2 * cols + _HC_RMS_OPS), write
    if implementation == "hc_affine":
        rows, mixed = spec.rows, spec.width
        read = (rows * (mixed + 1) + mixed + _HC_SCALE_COEFFICIENTS) * elem_in
        return read, rows * mixed * _HC_AFFINE_SPLIT_OPS, rows * mixed * elem_out
    if implementation == "_engram_gate_kernel":
        if len(op.outputs) == 1 and len(op.outputs[0].logical_shape) == 3:
            tokens, hc_mult, hidden = op.outputs[0].logical_shape
            branch_rows = tokens * hc_mult
            read = (
                (tokens * (_ENGRAM_CHANNEL_WEIGHT_TENSORS * hc_mult + 1)
                 + _ENGRAM_CHANNEL_WEIGHT_TENSORS * hc_mult) * hidden * elem_in
                if tokens > 0 else 0
            )
            ops = (
                branch_rows * (
                    _ENGRAM_GATE_REDUCTIONS * max(0, hidden - 1)
                    + _ENGRAM_GATE_ELEMENT_OPS * hidden
                    + _ENGRAM_GATE_SCALAR_OPS
                )
                if branch_rows > 0 else 0
            )
            return read, ops, branch_rows * hidden * elem_out
        if op.inputs and len(op.inputs[0].logical_shape) == 2 and op.outputs:
            tokens, kv_width = op.inputs[0].logical_shape
            if len(op.outputs) == 2:
                hc_hidden = op.outputs[1].logical_shape[-1]
            else:
                hc_hidden = op.outputs[0].logical_shape[-1] // _PLE_GATE_WRITE_HC_FACTOR
            hidden = kv_width - hc_hidden
            if hidden > 0 and hc_hidden % hidden == 0:
                hc_mult = hc_hidden // hidden
                read = (_PLE_GATE_READ_HC_FACTOR * hc_mult + 1) * hidden * tokens * elem_in
                ops = max(1, tokens * hc_mult * hidden) * _PLE_GATE_OPS_PER_ELEM
                write = _PLE_GATE_WRITE_HC_FACTOR * hc_mult * hidden * tokens * elem_out
                return read, ops, write
        read = sum(tensor.payload_bytes for tensor in op.inputs) if op.inputs else spec.rows * spec.width * elem_in
        write = sum(tensor.payload_bytes for tensor in op.outputs) if op.outputs else spec.rows * spec.width * elem_out
        return read, spec.rows * spec.width, write
    raise ValueError(f"hyper_connections_auxiliary_unsupported:{implementation}")


@dataclass(frozen=True, slots=True)
class HyperConnectionsLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        if (reg_base := _reg_base_a5_program(op, hw)).present:
            return reg_base.value
        if not hw.microarch.present:
            raise ValueError("hyper_connections_requires_spec_and_microarchitecture")
        abi = op.validate_executable_abi()
        schedule = _Schedule(hw.microarch.value, op.occurrence_key[2], op.stream_id, op.input_ports, op.output_ports)
        if _triton_mix(schedule, op, hw) or _split_sinkhorn(schedule, op, hw):
            return _program(op, hw, schedule)
        if abi.implementation_id in {cann_symbols.Mean, HC_COMBINE, HC_COMBINE_FINAL} or (
            op.spec.kind == "vector_norm"
            and abi.implementation_id in {"_engram_gate_kernel", "hc_inv_rms", "hc_affine"}
        ):
            read_bytes, vector_ops, write_bytes = _auxiliary_hc_work(op, abi.implementation_id)
            schedule.move("load_inputs", read_bytes,
                          operand_ports=(_port_at(schedule.inputs, 0),) if len(schedule.inputs) == 1 else ())
            schedule.vector("compute", vector_ops)
            schedule.move("store_outputs", write_bytes, pipe="mte3", direction="write",
                          operand_ports=(_port_at(schedule.outputs, 0),) if len(schedule.outputs) == 1 else ())
            return _program(op, hw, schedule)
        if op.spec.kind != "hyper_conn":
            raise ValueError("hyper_connections_requires_spec_and_microarchitecture")
        spec = op.spec
        if spec.tokens < 0 or (spec.tokens and spec.hidden_size < 1):
            raise ValueError("hyper_connections_invalid_shape")
        if spec.tokens:
            storage, precision = _precision(spec.dtype, hw)
            match spec.variant:
                case "attn_res_prefix":
                    if spec.attn_res.present and spec.attn_res.value.fused_chain:
                        _native_attn_res(schedule, op, hw, spec, storage, spec.attn_res.value)
                    else:
                        _attn_res(schedule, spec, storage, _ATTN_RES_FUSION in abi.active_feature_flags)
                case "text_gated_residual":
                    _text_gate(schedule, op, hw, spec, storage, precision)
                case "engram_gate":
                    _engram(schedule, spec, storage)
                case _:
                    if (hw.soc_arch == "A3" and abi.implementation_id in _NATIVE_PRE
                            and spec.variant == "mhc_fused_native" and spec.mhc.present and spec.mhc.value.n_mix):
                        _native_pre_membase(schedule, op, spec, storage, hw)
                    elif (hw.soc_arch in {"A2", "A3"} and abi.implementation_id in _NATIVE_POST
                            and spec.mhc.present and spec.mhc.value.hc_mult > 0 and not spec.mhc.value.has_collapse
                            and precision in {"bf16", "fp32"} and not storage.scale_group
                            and int(post_buffer_bytes({"hc": spec.mhc.value.hc_mult, "dtype": spec.dtype}))
                            <= hw.microarch.value.ub_bytes):
                        _native_post_membase(schedule, op, spec, hw)
                    else:
                        _mhc(schedule, op, spec, storage, precision, abi.implementation_id, hw)
        return _program(op, hw, schedule)


def _program(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, schedule: _Schedule, *,
    branches: tuple[ParallelBranchSpec, ...] = (), waves: tuple[TileWaveSpec, ...] = (),
) -> LeafExecutionProgram:
    abi, arch = op.abi_binding, schedule.arch
    if schedule.stages and any(stage.work.aic_flops for stage in schedule.stages):
        # The AIC signals Fixpipe at the producer boundary.
        flag_ns = hw.primitive_band("P12_intracore_flag", "flag_m_fix_ns")
        if flag_ns.found:
            flag_ms = flag_ns.value / NS_PER_MS
            schedule.stages = [replace(stage, latency_ms=max(stage.latency_ms, flag_ms))
                               if stage.work.fixpipe_bytes or any(a.copy_pipe == "fixpipe" for a in stage.hbm_accesses)
                               else stage for stage in schedule.stages]
    stage_runs = (
        *((stage, 1) for stage in schedule.stages),
        *((stage, 1) for branch in branches for stage in branch.stages),
        *(run for wave in waves for run in wave.stage_runs()),
        *(run for branch in branches for wave in branch.tile_waves for run in wave.stage_runs()),
    )
    accesses = tuple((a, count) for stage, count in stage_runs for a in stage.hbm_accesses)
    matrix = tuple((dtype, amount * count) for stage, count in stage_runs
                   for dtype, amount in stage.work.aic_flops)
    vector = sum(stage.work.total_aiv_ops * count for stage, count in stage_runs)
    read = sum(int(a.dram_service_bytes) * count for a, count in accesses if a.direction == "read")
    write = sum(int(a.dram_service_bytes) * count for a, count in accesses if a.direction == "write")
    hits = sum(a.hit_bytes * count for a, count in accesses)
    misses = sum(a.miss_bytes * count for a, count in accesses)

    def copy_bytes(pipe: PipeName) -> int:
        return sum(a.aligned_bytes * count for a, count in accesses if a.copy_pipe == pipe)

    fixpipe = copy_bytes("fixpipe") + sum(stage.work.fixpipe_bytes * count for stage, count in stage_runs)
    work = ResourceWorkTerms(
        aic_flops=matrix, aiv_ops=vector, aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
        hbm_read_bytes=read, hbm_write_bytes=write, l2_bytes=hits, fixpipe_bytes=fixpipe,
        mte1_bytes=sum(stage.work.mte1_bytes * count for stage, count in stage_runs),
        mte2_aic_bytes=copy_bytes("mte2_aic"), mte2_aiv_bytes=copy_bytes("mte2_aiv"),
        mte3_bytes=copy_bytes("mte3") + sum(stage.work.mte3_bytes * count for stage, count in stage_runs),
    )
    read_us, write_us = read / (arch.hbm_read_gbps * 1000), write / (arch.hbm_write_gbps * 1000)
    hbm = hbm_service_time(read_us, write_us, arch.hbm_rw_alpha)
    cube = sum(n / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, n in matrix)
    compute = max(cube, work.vector_time_us(dict(hw.vector_peaks_tflops)))
    if fixpipe:
        compute = max(compute, fixpipe * 1e6 / arch.chip_pipe_rate("fixpipe"))
    capture = op.capture_eligibility.value_or(CaptureEligibility(
        True, op.capture_mode, "aclgraph_replay" if op.capture_mode != "eager" else "eager_host_dispatch",
    ))
    if not stage_runs:
        capture = CaptureEligibility(False, op.capture_mode, "device_kernel")
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
        "MIX" if matrix else "AIV", capture, TheoreticalLowerBound(compute, hbm, 0, l_star_us=max(compute, hbm)),
        hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )
    minimum_ms = _invocation_floor_ms(arch, has_matrix=bool(matrix)) if stage_runs else 0.0
    kind: Literal["parallel_branches", "periodic_waves", "dag"] = "parallel_branches" if branches else "periodic_waves" if waves else "dag"
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, kind, work, lineage,
        op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main")), emitted_ports=op.output_ports,
        stages=tuple(schedule.stages), sync_edges=tuple(schedule.edges), branches=branches, tile_waves=waves,
        floor=LowerBoundFloor(minimum_ms=minimum_ms, provenance="hardware_invocation" if minimum_ms else "none"),
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=schedule.workspace, ub_peak_bytes=schedule.ub,
            l2_hit_bytes=hits, l2_miss_bytes=misses, hbm_read_bytes=read, hbm_write_bytes=write,
        ),
    )



HC_STREAMS = 4
_COMB_COEFFS = HC_STREAMS ** 2
MIXED_COEFFS = 2 * HC_STREAMS + _COMB_COEFFS
PARTIAL_VALUES_PER_ROW = MIXED_COEFFS + 1  # Includes the RMS partial.

_BF16_ALIGN_ELEMS = 16
_FP32_ALIGN_ELEMS = 8
_HIDDEN_ALIGNMENT = 32
_MAX_HIDDEN = 32768
MAX_M_L1 = 256
_K_SPLIT_ALIGNMENT = 256
_K_L1_ALIGNMENT = 128
_MAX_K_L1 = 1024
_K_MICRO_ALIGNMENT = 32
_CUBE_N = 32
_STAGE1_CAST_SCRATCH_BYTES_PER_ROW = 32
_RMS_ACCUMULATOR_LANES = 64
MK_SPLIT_TILING_KEY = 1000
M_SPLIT_TILING_KEY = 1001
_ASCENDC_SYSTEM_WORKSPACE_BYTES = 16 * 1024 * 1024
_PRE_CUBE_BUFFERS = {'l1': 512 * 1024, 'l0a': 65536, 'l0b': 65536, 'l0c': 262144}
_K_PARTIAL_EXTRA_REDUCTIONS = 3
_K_PARTIAL_REDUCTION_THRESHOLD = 4
_NORMALIZE_OPS_PER_ROW = 27
_GATE_OPS_PER_COEFF = 7
_MIX_OPS_PER_STREAM = 3

_SINKHORN_INITIAL_OPS = 2 * 16 + 4 * (8 + 4 + 4 + 8 + 4 + 4) + 3 * 4 + 4 + 16
_SINKHORN_ITERATION_OPS = 4 * (8 + 4 + 4 + 4) + 4 + 16
POST_D_TILE = 4096
_POST_COEFF_BYTES = (HC_STREAMS + _COMB_COEFFS) * FP32_BYTES
_POST_INPUT_BYTES_PER_COLUMN = (1 + HC_STREAMS) * 2
_POST_MIX_OPS_PER_COLUMN = 56
_POST_OUTPUT_BYTES_PER_COLUMN = HC_STREAMS * 2

def _source_align(n: int, unit: int) -> int:
    return ceil(n / unit) * unit

def memory(*, read: int = 0, write: int = 0, role: str = 'mte2_aiv', vector: int = 0) -> Work:
    return Work(resources={k: v for k, v in {
        'hbm': read + write, role: read, 'mte3': write, 'vector': vector}.items() if v})

@dataclass(frozen=True, slots=True)
class HbmSpan:
    """Equal-sized independent GM transfers issued by a source phase."""

    size: int
    count: int = 1
    operand_port: Slot[PortName] = EMPTY_SLOT

@dataclass(frozen=True)
class Phase:
    name: str
    work: Work
    dependencies: tuple[str, ...] = ()
    owner: int = 0
    domain: int = 1
    hbm_spans: tuple[HbmSpan, ...] = ()
    operand_port: Slot[PortName] = EMPTY_SLOT
    serial_latency: Slot[float] = EMPTY_SLOT

def check_capacity(geometry: _HcSourceGeometry, sizes: Mapping[str, int]) -> None:
    for pool, amount in sizes.items():
        if geometry.buffers.get(pool, 0) < amount:
            raise ModelingError(f'hc_arch35_{pool}_capacity:{amount}>{geometry.buffers.get(pool, 0)}')

@dataclass(frozen=True)
class PreGeometry:
    rows: int
    hidden: int
    cores: int
    aivs: int
    k_span: int
    k_parts: int
    m_l1: int
    k_l1: int
    m_ub: int
    k_ub: int
    row_former: int
    row_factor: int
    d_factor: int
    first_ub: int
    second_ub: int
    m_dim: int = 1
    k_dim: int = 1
    single_core_m: int = 0
    m_tiles: int = 1
    k_block_num: int = 0
    tiling_key: int = MK_SPLIT_TILING_KEY
    m_cnt: int = 1
    m_rounds: int = 1
    m_main: int = 0

    @property
    def width(self) -> int:
        return HC_STREAMS * self.hidden

def second_ub(kparts: int, rows: int, d: int) -> int:
    # hc_pre_m_k_split_core_arch35.h:276-293, not the old D-split scratch.
    rms_partials = kparts * _source_align(rows, _FP32_ALIGN_ELEMS)
    projection_partials = kparts * rows * MIXED_COEFFS
    scale_scratch = (2 + HC_STREAMS) * _FP32_ALIGN_ELEMS
    return (2 * rows * HC_STREAMS * _source_align(d, _BF16_ALIGN_ELEMS) * 2
            + 2 * (rms_partials + projection_partials) * FP32_BYTES
            + 2 * rows * _source_align(d, _BF16_ALIGN_ELEMS) * 2
            + 2 * rows * _FP32_ALIGN_ELEMS * FP32_BYTES
            + 2 * rows * _COMB_COEFFS * FP32_BYTES
            + scale_scratch * FP32_BYTES + rows * MIXED_COEFFS * FP32_BYTES)

def pre_geometry(view: _HcView, geometry: _HcSourceGeometry) -> PreGeometry:
    rows, hidden = int(view['tokens']), int(view['hidden'])
    cores = geometry.compute_units
    aivs = geometry.resource_units.get('vector', 0)
    if (view['dtype'] != 'bf16' or view['hc'] != HC_STREAMS or view.get('mixed', MIXED_COEFFS) != MIXED_COEFFS
            or rows < 1 or hidden % _HIDDEN_ALIGNMENT or not _HIDDEN_ALIGNMENT <= hidden <= _MAX_HIDDEN
            or cores < 1 or aivs != 2 * cores):
        raise ModelingError('hc_pre_arch35_source_geometry_invalid')
    # hc_pre_tiling_arch35.h:295-429 (retained revision 175ef4d4...):
    # M_L1_MAX_SIZE=256 is the per-core M L1 tile, never an M row limit.
    # mDimNum splits rows across AIC; each M core covers singleCoreM rows in
    # ceil(singleCoreM/mL1Size) finite L1 tiles.  kDimNum splits K; kL1Size is
    # the per-core L1 K tile.  Keep the source's two-aiv-per-aic mapping.
    k_size = HC_STREAMS * hidden
    m_dim = min(cores, max(1, ceil(rows / MAX_M_L1)))
    single_core_m = _source_align(ceil(rows / m_dim), _BF16_ALIGN_ELEMS)
    m_l1 = min(MAX_M_L1, single_core_m)
    m_cnt = ceil(rows / m_l1)
    m_rounds = ceil(m_cnt / m_dim)
    m_main = m_cnt % m_dim
    m_tiles = m_rounds
    k_dim = max(1, cores // m_dim)
    split_k = _source_align(ceil(k_size / k_dim), _K_SPLIT_ALIGNMENT)
    k_block = ceil(k_size / split_k)
    kspan = split_k
    kparts = k_block
    kl1 = min((_K_L1_ALIGNMENT * MAX_M_L1) // m_l1, _MAX_K_L1) // _K_L1_ALIGNMENT * _K_L1_ALIGNMENT
    mub, kub = ceil(m_l1 / 2), kl1 // 2
    first = (2 * mub * _source_align(kub, _BF16_ALIGN_ELEMS) * 2 + 2 * _source_align(mub, _FP32_ALIGN_ELEMS) * FP32_BYTES
             + mub * (_source_align(kub, _FP32_ALIGN_ELEMS) * FP32_BYTES + _STAGE1_CAST_SCRATCH_BYTES_PER_ROW)
             + _source_align(mub, _FP32_ALIGN_ELEMS) * _source_align(kub, _FP32_ALIGN_ELEMS) * FP32_BYTES * 2)
    former = ceil(rows / aivs)
    capacity = geometry.buffers.get('ub', 0)
    factor, d = 1, hidden
    if second_ub(kparts, factor, d) > capacity:
        divisor = 2
        while divisor <= hidden:
            d = ceil(hidden / divisor)
            if second_ub(kparts, factor, d) <= capacity:
                break
            divisor += 1
        else:
            raise ModelingError('hc_pre_arch35_stage2_ub_insufficient')
        d = d // _HIDDEN_ALIGNMENT * _HIDDEN_ALIGNMENT if d > _HIDDEN_ALIGNMENT else d
    else:
        while factor < former and second_ub(kparts, factor + 1, d) <= capacity:
            factor += 1
    second = second_ub(kparts, factor, d)
    check_capacity(geometry, {'ub': max(first, second), **_PRE_CUBE_BUFFERS})
    return PreGeometry(rows, hidden, cores, aivs, kspan, kparts, m_l1, kl1,
                       mub, kub, former, factor, d, first, second,
                       m_dim, k_dim, single_core_m, m_tiles, k_block,
                       M_SPLIT_TILING_KEY if k_dim == 1 else MK_SPLIT_TILING_KEY, m_cnt, m_rounds, m_main)

def cast_rms_ops(rows: int, cols: int, *, accumulate: bool) -> int:
    # Cast, square, source accumulator lanes, scale/reduce, optional previous
    # partial. ND->NZ movement is a separate dependent stage below.
    lanes = _RMS_ACCUMULATOR_LANES if cols > _RMS_ACCUMULATOR_LANES else cols
    return rows * (2 * cols + (_source_align(cols, _RMS_ACCUMULATOR_LANES) if cols > _RMS_ACCUMULATOR_LANES else cols)
                   + lanes + max(0, lanes - 1) + bool(accumulate))

def pre_owner_tiles(g: PreGeometry, m_core: int) -> tuple[int, int]:
    m_cnt = ceil(g.rows / g.m_l1)
    rounds, main = divmod(m_cnt, g.m_dim)
    start = m_core * rounds + min(m_core, main)
    return start * g.m_l1, rounds + (m_core < main)

def pre_owner(
    g: PreGeometry, owner: int, *, msplit: bool = False,
    round_deps: Sequence[tuple[str | None, str | None]] | None = None,
    panel_sample: int | None = None, initializes: bool = True, schedule: _Schedule,
) -> tuple[Phase, ...]:
    """Literal source K-panel/M-tile DAG; one owner = (M core, K part).

    ``msplit`` selects the key1001 HcPreMSplitCorePart1 local path: no
    workspace projection/rms HBM stores and no global K-partial stage.

    Owner indexes are the source AIC owners; a core with singleCoreM > mL1
    executes its finite M L1 tiles serially.  MTE1 releases L1 before Cube
    finishes L0; fixed input/UB rings and tile tails are retained.
    """
    phase_list = []
    weight_port = schedule.input_port("hc_fn", "phi", "weight", "fn")
    residual_port = schedule.input_port("residual", "x", "input", "hidden_states")

    def emit(
        phases: list[Phase], tails: dict[str, str], name: str, work: Work,
        dependencies: Sequence[str] = (), *, aiv: int | None = None, fifo_pipes: tuple[str, ...] = (),
        operand_port: Slot[PortName] = EMPTY_SLOT,
    ) -> str:
        deps = list(dependencies)
        for pipe in fifo_pipes:
            if pipe in tails:
                deps.append(tails[pipe])
            tails[pipe] = name
        phases.append(Phase(name, work, tuple({dep: None for dep in deps}),
                            owner if aiv is None else 2 * owner + aiv,
                            g.cores if aiv is None else g.aivs, operand_port=operand_port))
        return name

    m_core, k_part = divmod(owner, g.k_parts)
    m_start, m_tiles = pre_owner_tiles(g, m_core)
    k_start = k_part * g.k_span
    width = min(g.k_span, g.width - k_start)
    if panel_sample is not None:
        width = min(width, panel_sample)
    if width <= 0:
        return ()
    tile_tails: tuple[str, ...] = ()
    for tile in range(m_tiles):
        row_start = m_start + tile * g.m_l1
        rows = min(g.m_l1, g.rows - row_start)
        if rows <= 0:
            break
        m_pad = _source_align(rows, _BF16_ALIGN_ELEMS)
        # Key1001 assigns ceil(rows/2) to even AIV (sub=0) to match local Stage2 UB;
        # Key1000 assigns floor(rows/2) to even AIV (hc_pre_m_k_split_core_arch35.h:123).
        row_split = ((rows + 1) // 2, rows // 2) if msplit else (rows // 2, rows - rows // 2)
        prefix = f'm{tile}.' if m_tiles > 1 else ''
        phases: list[Phase] = []
        tails: dict[str, str] = {}
        releases: list[str] = []
        cubes: list[str] = []
        operands: list[str] = []
        ub_stores: tuple[list[str], list[str]] = ([], [])
        input_frees: tuple[list[str], list[str]] = ([], [])
        prev_round = round_deps[tile - 1] if (round_deps and tile > 0) else (None, None)
        for panel, offset in enumerate(range(0, width, g.k_l1)):
            cols = min(g.k_l1, width - offset)
            reuse = (releases[panel - 2],) if panel >= 2 else ()
            b = emit(phases, tails, f'{prefix}p{panel}.weight',
                     memory(read=MIXED_COEFFS * cols * FP32_BYTES, role='mte2_aic'),
                     (*tile_tails, *reuse) if panel == 0 else reuse,
                     fifo_pipes=('weight_read',), operand_port=weight_port)
            ready_a = []
            for sub, count in enumerate(row_split):
                for chunk, start in enumerate(range(0, cols, g.k_ub)):
                    kk = min(g.k_ub, cols - start)
                    tag = f'{prefix}p{panel}.v{sub}.c{chunk}'
                    input_reuse = ((input_frees[sub][-2],)
                                   if len(input_frees[sub]) >= 2 else ())
                    if panel == 0 and chunk == 0 and (previous := prev_round[sub]) is not None:
                        input_reuse = (*input_reuse, previous)
                    load = emit(phases, tails, tag + '.read',
                                memory(read=count * kk * 2), input_reuse,
                                aiv=sub, fifo_pipes=(f'read{sub}',), operand_port=residual_port)
                    # Cast scratch is single-slot: the preceding transpose must
                    # consume it. Input queue can fetch two chunks ahead.
                    cast = emit(phases, tails, tag + '.cast_rms', Work(resources={
                        'vector': cast_rms_ops(
                            count, kk, accumulate=not initializes or k_start + offset + start > 0)}),
                        (load,), aiv=sub, fifo_pipes=(f'vector{sub}',))
                    input_frees[sub].append(cast)
                    index = len(ub_stores[sub])
                    dep = (ub_stores[sub][index - 2],) if index >= 2 else ()
                    trans = emit(phases, tails, tag + '.transpose',
                                 Work(resources={'vector': count * kk}),
                                 (cast, *dep), aiv=sub,
                                 fifo_pipes=(f'vector{sub}',))
                    put = emit(phases, tails, tag + '.publish_l1',
                               Work(resources={'mte3': count * kk * FP32_BYTES}),
                               (trans, *reuse), aiv=sub, fifo_pipes=(f'write{sub}',))
                    ub_stores[sub].append(put)
                ready_a.append(ub_stores[sub][-1])
            # Source divides before multiplying: M80 uses K96, not K102.
            step = (MAX_M_L1 // max(g.m_l1, _K_MICRO_ALIGNMENT)) * _K_MICRO_ALIGNMENT
            for micro, start in enumerate(range(0, cols, step)):
                kk = min(step, cols - start)
                deps = [b, *ready_a]
                if len(cubes) >= 2:
                    deps.append(cubes[-2])
                operand = emit(phases, tails, f'{prefix}p{panel}.k{micro}.operands',
                               Work(resources={
                                   'mte1': (m_pad + _CUBE_N) * _source_align(kk, _FP32_ALIGN_ELEMS) * FP32_BYTES}),
                               deps, fifo_pipes=('operand',))
                operands.append(operand)
                cube = emit(phases, tails, f'{prefix}p{panel}.k{micro}.cube',
                            Work(matrix={'hf32': 2 * m_pad * _CUBE_N * kk}),
                            (operand,), fifo_pipes=('cube',))
                cubes.append(cube)
            releases.append(operands[-1])
        projection = emit(phases, tails,
                          prefix + ('projection_local' if msplit else 'projection_out'),
                          Work(resources={'fixpipe': rows * MIXED_COEFFS * FP32_BYTES,
                                          **({} if msplit else {'hbm': rows * MIXED_COEFFS * FP32_BYTES})}),
                          (cubes[-1],))
        rms = []
        for sub, count in enumerate(row_split):
            rms.append(emit(phases, tails,
                            f'{prefix}rms_out{sub}',
                            Work() if msplit else memory(write=count * FP32_BYTES),
                            (tails[f'vector{sub}'],), aiv=sub,
                            fifo_pipes=(f'write{sub}',)))
        tile_tails = (projection, *rms)
        phase_list.extend(phases)
    return tuple(phase_list)

def pre_second_owner(
    g: PreGeometry, owner: int, iterations: int, *,
    dependencies: tuple[str, ...] = (), msplit: bool = False, schedule: _Schedule,
    sinkhorn_ms: float = 0.0,
) -> tuple[Phase, ...]:
    owned = min(g.row_former, g.rows - owner * g.row_former)
    phases = []
    base_port = schedule.input_port("hc_base", "base", "bias")
    scale_port = schedule.input_port("hc_scale", "scale", "alpha")
    residual_port = schedule.input_port("residual", "x", "input", "hidden_states")
    result_port = schedule.output_port("y", "out", "output", "hidden_states")
    post_port, comb_port = schedule.output_port("post"), schedule.output_port("comb", "comb_frag")

    def emit(
        name: str, work: Work, dependencies: tuple[str, ...] = (), *,
        operand_port: Slot[PortName] = EMPTY_SLOT, serial_latency: Slot[float] = EMPTY_SLOT,
    ) -> str:
        phases.append(Phase(
            name, work, dependencies, owner, g.aivs,
            operand_port=operand_port, serial_latency=serial_latency,
        ))
        return name

    base = emit('base', memory(read=MIXED_COEFFS * FP32_BYTES), dependencies, operand_port=base_port)
    previous = base
    store_tail = None
    for batch, start in enumerate(range(0, owned, g.row_factor)):
        rows = min(g.row_factor, owned - start)
        tag = f'b{batch}'
        if msplit:
            load = previous
        else:
            load = emit(tag + '.partials',
                        memory(read=rows * g.k_parts * PARTIAL_VALUES_PER_ROW * FP32_BYTES), (previous,))
        # hcScale GetValue is payload only; no undocumented scalar latency.
        extra_reductions = (_K_PARTIAL_EXTRA_REDUCTIONS
                            if g.k_parts >= _K_PARTIAL_REDUCTION_THRESHOLD else 0)
        normalize_ops = (g.k_parts + extra_reductions) * PARTIAL_VALUES_PER_ROW + _NORMALIZE_OPS_PER_ROW
        norm = emit(tag + '.normalize', Work(resources={'vector': rows * normalize_ops}), (load,))
        pre_scale = emit(tag + '.pre_scale', Work(resources={'hbm': FP32_BYTES}), (norm,), operand_port=scale_port)
        prior = emit(tag + '.pre', Work(resources={'vector': rows * HC_STREAMS * _GATE_OPS_PER_COEFF}), (pre_scale,))
        for chunk, col in enumerate(range(0, g.hidden, g.d_factor)):
            d = min(g.d_factor, g.hidden - col)
            read = emit(f'{tag}.d{chunk}.read', memory(read=rows * HC_STREAMS * d * 2), (prior,),
                        operand_port=residual_port)
            calc = emit(f'{tag}.d{chunk}.mix', Work(resources={
                'vector': rows * d * (HC_STREAMS * _MIX_OPS_PER_STREAM + 1)}), (read,))
            deps = (calc, store_tail) if store_tail else (calc,)
            store_tail = emit(f'{tag}.d{chunk}.store', memory(write=rows * d * 2), deps,
                              operand_port=result_port)
            prior = calc
        post_scale = emit(tag + '.post_scale', Work(resources={'hbm': FP32_BYTES}), (prior,), operand_port=scale_port)
        post = emit(tag + '.post', Work(resources={'vector': rows * HC_STREAMS * _GATE_OPS_PER_COEFF}), (post_scale,))
        assert store_tail is not None
        post_store = emit(tag + '.post_out', memory(write=rows * HC_STREAMS * FP32_BYTES), (post, store_tail),
                          operand_port=post_port)
        comb_scale = emit(tag + '.comb_scale', Work(resources={'hbm': FP32_BYTES}), (post,), operand_port=scale_port)
        # RowGroup reductions use two arithmetic instructions with four active
        # lanes, not an ideal three-add reduction. Register permutations and
        # issue latency remain unpriced in this elementary-operation envelope.
        sink = emit(tag + '.sinkhorn', Work(resources={'vector': rows * (
            _SINKHORN_INITIAL_OPS + max(0, iterations - 1) * _SINKHORN_ITERATION_OPS)}), (comb_scale,),
            serial_latency=Slot.of(sinkhorn_ms) if sinkhorn_ms else EMPTY_SLOT)
        store_tail = emit(tag + '.comb_out', memory(write=rows * _COMB_COEFFS * FP32_BYTES),
                          (sink, post_store), operand_port=comb_port)
        previous = store_tail
    return tuple(phases)

def pre_workspace_breakdown(g: PreGeometry) -> tuple[int, int, int]:
    """Return ``(payload_bytes, reserved_bytes, total_bytes)`` matching upstream GetWorkspaceSize."""
    if g.tiling_key != MK_SPLIT_TILING_KEY:
        return 0, 0, 0
    payload = g.rows * g.k_parts * PARTIAL_VALUES_PER_ROW * FP32_BYTES
    reserved = _ASCENDC_SYSTEM_WORKSPACE_BYTES
    return payload, reserved, payload + reserved

def post_geometry(view: _HcView, geometry: _HcSourceGeometry) -> int:
    if (view['dtype'] != 'bf16' or view['hc'] != HC_STREAMS
            or view.get('coefficient_dtype', 'fp32') != 'fp32'
            or view['hidden'] % _HIDDEN_ALIGNMENT or not _HIDDEN_ALIGNMENT <= view['hidden'] <= _MAX_HIDDEN
            or view['tokens'] < 1):
        raise ModelingError('hc_post_arch35_source_geometry_invalid')
    # Double X/residual/output queues + FP32 sum scratch. Source reserves full
    # D4096 even for a short last chunk and casts the full output scratch.
    input_bytes = POST_D_TILE * _POST_INPUT_BYTES_PER_COLUMN
    output_bytes = POST_D_TILE * _POST_OUTPUT_BYTES_PER_COLUMN
    size = 2 * (input_bytes + output_bytes + _POST_COEFF_BYTES) + HC_STREAMS * POST_D_TILE * FP32_BYTES
    check_capacity(geometry, {'ub': size})
    return size

def post_owner(view: _HcView, owner: int, rows: int, units: int, schedule: _Schedule) -> tuple[Phase, ...]:
    phases = []
    post_port, comb_port = schedule.input_port("post"), schedule.input_port("comb", "comb_frag")
    x_port, residual_port = schedule.input_port("x", "input"), schedule.input_port("residual")
    result_port = schedule.output_port("y", "out", "output")
    last_compute, last_store = None, None
    for row in range(rows):
        name = f'r{row}'
        deps: tuple[str, ...] = (last_compute,) if last_compute else ()
        phases.append(Phase(
            name + '.coeff', memory(read=_POST_COEFF_BYTES), deps, owner, units,
            hbm_spans=(HbmSpan(HC_STREAMS * FP32_BYTES, operand_port=post_port),
                       HbmSpan(_COMB_COEFFS * FP32_BYTES, operand_port=comb_port)),
        ))
        prior = name + '.coeff'
        for chunk, col in enumerate(range(0, view['hidden'], POST_D_TILE)):
            d = min(POST_D_TILE, view['hidden'] - col)
            tag = f'{name}.d{chunk}'
            # The residual streams are contiguous only when the copy spans D.
            stream_spans = (HbmSpan(HC_STREAMS * d * 2) if d == view['hidden']
                            else HbmSpan(d * 2, HC_STREAMS))
            phases.append(Phase(
                tag + '.read', memory(read=_POST_INPUT_BYTES_PER_COLUMN * d), (prior,), owner, units,
                hbm_spans=(HbmSpan(d * 2, operand_port=x_port), replace(stream_spans, operand_port=residual_port)),
            ))
            phases.append(Phase(tag + '.mix', Work(resources={'vector': _POST_MIX_OPS_PER_COLUMN * d}),
                                (tag + '.read',), owner, units))
            phases.append(Phase(tag + '.cast', Work(resources={'vector': HC_STREAMS * POST_D_TILE}),
                                (tag + '.mix',), owner, units))
            last_compute = prior = tag + '.cast'
            deps = (prior, last_store) if last_store else (prior,)
            last_store = tag + '.write'
            phases.append(Phase(
                last_store, memory(write=_POST_OUTPUT_BYTES_PER_COLUMN * d), deps, owner, units,
                hbm_spans=(replace(stream_spans, operand_port=result_port),),
            ))
    return tuple(phases)


_PANEL_REUSE_DEPTH = 2
_HC_POST_DATA_PORTS = 2
_HC_POST_X_RANK = 2


@dataclass(frozen=True, slots=True)
class _HcSourceGeometry:
    compute_units: int
    resource_units: Mapping[str, int]
    buffers: Mapping[str, int]


def _source_stage(
    schedule: _Schedule, name: str, phase: Phase, owners: tuple[int, ...], flag_ms: float,
) -> LeafStageSpec:
    arch = schedule.arch
    count = len(owners)
    resources = phase.work.resources
    hbm = int(resources.get("hbm", 0))
    mte1 = resources.get("mte1", 0)
    fixpipe = resources.get("fixpipe", 0)
    mte3 = resources.get("mte3", 0)
    vector = resources.get("vector", 0)
    matrix = phase.work.matrix.get("hf32", 0)
    accesses: tuple[DirectionalHbmAccess, ...] = ()
    placement: list[PipePlacement] = []
    if hbm:
        direction: Literal["read", "write"]
        pipe: PipeName
        sector = arch.l2_sector_bytes
        burst = arch.hbm_burst_granule_bytes
        if fixpipe or mte3:
            direction = "write"
            pipe = "fixpipe" if fixpipe else "mte3"
        else:
            direction = "read"
            pipe = "mte2_aic" if resources.get("mte2_aic") else "mte2_aiv"
        spans = phase.hbm_spans or (HbmSpan(hbm, operand_port=phase.operand_port),)
        if sum(span.size * span.count for span in spans) != hbm:
            raise ValueError(f"hc_arch35_hbm_span_mismatch:{phase.name}")
        accesses = tuple(
            DirectionalHbmAccess(
                schedule.die, direction, span.size * transfers, aligned * transfers,
                0, aligned * transfers, sector, (aligned + (-aligned % burst)) * transfers, pipe,
                operand_port=span.operand_port,
            )
            for span in spans
            for aligned in (span.size + (-span.size % sector),)
            for transfers in (span.count * count,)
        )
        placement.append(PipePlacement(pipe, owners))
    else:
        if fixpipe:
            placement.append(PipePlacement("fixpipe", owners))
        if mte3:
            placement.append(PipePlacement("mte3", owners))
    if mte1:
        placement.append(PipePlacement("mte1", owners))
    if matrix:
        placement.append(PipePlacement("aic", owners))
    if vector:
        placement.append(PipePlacement("aiv", owners))
    caps = tuple(
        PipeCapTerm(term.pipe, arch.chip_pipe_rate(term.pipe) / 1e3)
        for term in placement if term.pipe in {"mte1", "fixpipe"}
    )
    return LeafStageSpec(
        name,
        ResourceWorkTerms(
            aic_flops=(("hf32", matrix * count),) if matrix else (),
            aiv_ops=vector * count,
            aiv_ops_by_dtype=(("fp32", vector * count),) if vector else (),
            mte1_bytes=mte1 * count,
            fixpipe_bytes=fixpipe * count if not hbm else 0,
            mte3_bytes=mte3 * count if not hbm else 0,
        ),
        latency_ms=phase.serial_latency.value if phase.serial_latency.present else (flag_ms if fixpipe else 0.0),
        stream_id=schedule.stream_id,
        keep_empty=True,
        caps=caps,
        placement=tuple(placement),
        cohort=Slot.of(CohortSpec(count, tuple(p.pipe for p in placement), tuple(
            (p.pipe, tuple((owner,) for owner in owners)) for p in placement
        ))) if count > 1 and placement else Slot.empty(),
        hbm_accesses=accesses,
    )


@dataclass(frozen=True, slots=True)
class _SourceLowering:
    schedule: _Schedule
    aic: tuple[int, ...]
    aiv: tuple[int, ...]
    flag_ms: float
    sinkhorn_ms: float

    def phase(
        self, name: str, source: Sequence[Phase], owners: Callable[[Phase], tuple[int, ...]],
        repeats: int = 1, *, source_loop: str | None = None,
    ) -> WavePhaseSpec:
        def stage_id(key: str) -> str:
            if source_loop and key.startswith(source_loop) and "." in key:
                index, suffix = key.split(".", 1)
                if index[1:].isdigit():
                    return f"{name}.{source_loop}0.{suffix}"
            return f"{name}.{key}"

        def index(key: str) -> int | None:
            prefix = key.split(".", 1)[0]
            if source_loop and prefix.startswith(source_loop) and prefix[1:].isdigit():
                return int(prefix[1:])
            return None

        names = {phase.name for phase in source}
        last = max((i for p in source if (i := index(p.name)) is not None), default=None)
        stages = tuple(_source_stage(self.schedule, stage_id(p.name), p, owners(p), self.flag_ms)
                       for p in source)
        edges = []
        for phase in source:
            for dep in phase.dependencies:
                if dep in names:
                    edges.append(SyncEdge(stage_id(dep), stage_id(phase.name)))
                elif (prior := index(dep)) is not None:
                    current = last if last is not None else prior + 1
                    lag = current - prior
                    edges.append(SyncEdge(stage_id(dep), stage_id(phase.name), "loop_lag", lag))
        return WavePhaseSpec(name, stages, tuple(edges), repeats)


def _coincident_runs(groups: Iterable[Sequence[WavePhaseSpec]]) -> Iterator[WavePhaseSpec]:
    """Combine independent owner runs on a shared wave clock."""
    changes: defaultdict[int, list[tuple[WavePhaseSpec, bool]]] = defaultdict(list)
    for phases in groups:
        start = 0
        for phase in phases:
            end = start + phase.repeat_count
            changes[start].append((phase, True))
            changes[end].append((phase, False))
            start = end
    active = {}
    boundaries = sorted(changes)
    for start, end in pairwise(boundaries):
        for phase, enabled in changes[start]:
            if enabled:
                active[id(phase)] = phase
            else:
                del active[id(phase)]
        yield WavePhaseSpec(
            f"owners.{start}", tuple(stage for phase in active.values() for stage in phase.stages),
            tuple(edge for phase in active.values() for edge in phase.sync_edges), end - start,
        )


def _pre_panels(
    lower: _SourceLowering, name: str, g: PreGeometry, rows: int, width: int,
    aics: tuple[int, ...], even: tuple[int, ...], odd: tuple[int, ...], *,
    local: bool, initializes: bool = True,
) -> tuple[WavePhaseSpec, ...]:
    # The first panel initializes RMS, steady panels accumulate, and the final
    # short panel keeps its own GM access sizes and Cube microtile work.
    full, tail = divmod(width, g.k_l1)
    sampled = min(full, _PANEL_REUSE_DEPTH + 1)
    sample = replace(g, rows=rows, m_dim=1, k_parts=1, k_span=width)
    phases = pre_owner(sample, 0, msplit=local, panel_sample=sampled * g.k_l1 + tail,
                       initializes=initializes, schedule=lower.schedule)
    panels: defaultdict[str, list[Phase]] = defaultdict(list)
    terminal = []
    for phase in phases:
        if phase.name.startswith("p") and "." in phase.name:
            panels[phase.name.split(".", 1)[0]].append(phase)
        else:
            terminal.append(phase)

    def owners(phase: Phase) -> tuple[int, ...]:
        return (even, odd)[phase.owner] if phase.domain == g.aivs else aics

    runs = tuple(lower.phase(name, panel, owners, full - sampled + 1 if index == sampled - 1 else 1,
                             source_loop="p")
                 for index, panel in enumerate(panels.values()))
    return (*runs, lower.phase(name, terminal, owners, source_loop="p"))


def _vector_rows(
    lower: _SourceLowering, name: str, g: PreGeometry, rows: int, units: tuple[int, ...],
    iterations: int, *, local: bool = False, base: bool = True,
) -> tuple[WavePhaseSpec, ...]:
    full, tail = divmod(rows, g.row_factor)
    sample = replace(g, rows=min(g.row_factor, rows), row_former=min(g.row_factor, rows))
    phases = pre_second_owner(sample, 0, iterations, msplit=local, schedule=lower.schedule,
                              sinkhorn_ms=lower.sinkhorn_ms)

    def owners(_phase: Phase) -> tuple[int, ...]:
        return units

    runs = [lower.phase(f"{name}.setup", phases[:1], owners)] if base else []
    if full:
        runs.append(lower.phase(f"{name}.rows", phases[1:], owners, full))
    if tail:
        tail_g = replace(sample, rows=tail, row_former=tail)
        phases = pre_second_owner(tail_g, 0, iterations, msplit=local, schedule=lower.schedule,
                                  sinkhorn_ms=lower.sinkhorn_ms)
        runs.append(lower.phase(f"{name}.tail", phases[1:], owners))
    return tuple(runs)


def _wave(phases: Iterable[WavePhaseSpec], owner: int, *, repeats: int = 1, slots: int = 1) -> TileWaveSpec:
    return TileWaveSpec(0, (owner,), tuple(phases), slots_depth=slots, wave_repeats=repeats)


def _after_previous(phases: Iterable[WavePhaseSpec], prior: WavePhaseSpec) -> Iterator[WavePhaseSpec]:
    """Keep the vector batches ordered on the two-slot panel clock."""
    for phase in phases:
        incoming = {edge.dst_stage for edge in phase.sync_edges}
        roots = tuple(stage.stage_id for stage in phase.stages if stage.stage_id not in incoming)
        # On the first iteration wait for the preceding phase. On subsequent
        # iterations wait for the preceding batch, whose stage names are stable.
        names = {stage.stage_id for stage in (*prior.stages, *phase.stages)}
        yield replace(phase, sync_edges=(*phase.sync_edges, *(
            SyncEdge(src, dst, "loop_lag", 1) for src in sorted(names) for dst in roots
        )))
        prior = phase


def _pre_split(
    lower: _SourceLowering, g: PreGeometry, iterations: int, hw: ResolvedHardwareEnv,
) -> tuple[TileWaveSpec, ...]:
    cohorts: defaultdict[tuple[int, int, bool], list[int]] = defaultdict(list)
    for owner in range(g.m_dim * g.k_parts):
        m_core, k_part = divmod(owner, g.k_parts)
        start, _ = pre_owner_tiles(g, m_core)
        rows = min(g.m_l1, g.rows - start)
        width = min(g.k_span, g.width - k_part * g.k_span)
        cohorts[rows, width, k_part == 0].append(owner)
    first = []
    for index, ((rows, width, initializes), owners) in enumerate(cohorts.items()):
        # Split-K shards after the first accumulate from their first panel.
        first.append(_pre_panels(lower, f"pre.{index}", g, rows, width,
                                 tuple(lower.aic[i] for i in owners),
                                 tuple(lower.aiv[2 * i] for i in owners),
                                 tuple(lower.aiv[2 * i + 1] for i in owners),
                                 local=False, initializes=initializes))
    barrier_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aic_barrier_ns")
    if not barrier_ns.found:
        # A5 ships an unmeasured AIC band and a calibrated mode-0 AIV band.
        barrier_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns")
    if not barrier_ns.found:
        raise ModelingError("hc_pre_arch35_p13_mode0_calibration_required")
    barrier = LeafStageSpec("pre.k_partials_ready", latency_ms=barrier_ns.value / 1e6,
                            stream_id=lower.schedule.stream_id, keep_empty=True)
    second: defaultdict[int, list[int]] = defaultdict(list)
    for start in range(0, g.rows, g.row_former):
        second[min(g.row_former, g.rows - start)].append(lower.aiv[start // g.row_former])
    vector = tuple(_vector_rows(lower, f"pre_vector.{i}", g, rows, tuple(units), iterations)
                   for i, (rows, units) in enumerate(second.items()))
    anchor = lower.aic[0]
    return (_wave(_coincident_runs(first), anchor, slots=2),
            _wave((WavePhaseSpec(barrier.stage_id, (barrier,)),), anchor),
            _wave(_coincident_runs(vector), lower.aiv[0]))


def _pre_local(lower: _SourceLowering, g: PreGeometry, iterations: int) -> Iterator[ParallelBranchSpec]:
    cohorts: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
    for owner in range(g.m_dim):
        start, tiles = pre_owner_tiles(g, owner)
        full, tail = divmod(min(g.rows - start, tiles * g.m_l1), g.m_l1)
        cohorts[full, tail].append(owner)
    for index, ((full, tail), owners) in enumerate(cohorts.items()):
        name = f"pre.{index}"
        aics = tuple(lower.aic[i] for i in owners)
        even = tuple(lower.aiv[2 * i] for i in owners)
        odd = tuple(lower.aiv[2 * i + 1] for i in owners)
        waves = []
        for rows, repeats, base in ((g.m_l1, bool(full), True), (g.m_l1, full - 1, False),
                                    (tail, bool(tail), not full)):
            if repeats <= 0:
                continue
            panels = _pre_panels(lower, name, g, rows, g.width, aics, even, odd, local=True)
            vector = tuple(_vector_rows(lower, f"{name}.v{sub}", g, count, units, iterations,
                                        local=True, base=base)
                           for sub, (count, units) in enumerate((((rows + 1) // 2, even), (rows // 2, odd))))
            vector_runs = _after_previous(_coincident_runs(vector), panels[-1])
            waves.append(_wave((*panels, *vector_runs), aics[0], repeats=int(repeats), slots=2))
        yield ParallelBranchSpec(name, lower.schedule.stream_id, tile_waves=tuple(waves))


def _reg_base_a5_program(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> Slot[LeafExecutionProgram]:
    """Run BF16 native hyper-connections through compact source-owner schedules on A5."""
    spec = op.spec
    implementation = op.abi_binding.implementation_id
    if (hw.soc_arch != "A5" or not hw.microarch.present or spec.kind != "hyper_conn"
            or spec.tokens <= 0 or spec.dtype not in {"bf16", "bfloat16"}
            or spec.variant not in {"mhc_fused_native", "mhc_post_mix"}
            or implementation not in _NATIVE_PRE | _NATIVE_POST):
        return EMPTY_SLOT
    op.validate_executable_abi()
    arch = hw.microarch.value
    if not spec.mhc.present:
        raise ValueError("hyper_connections_invalid_mhc_params")
    params = spec.mhc.value
    if params.has_collapse:
        return EMPTY_SLOT
    stream = op.stream_overlap
    aic = (stream.value.aic_core_partition if stream.present else ()) or tuple(range(arch.aic_count))
    aiv_partition = stream.value.aiv_core_partition if stream.present else ()
    aiv = aiv_partition or tuple(unit for owner in aic for unit in (2 * owner, 2 * owner + 1))
    pair_count = min(len(aic), max(1, len(aiv) // 2))
    geometry = _HcSourceGeometry(
        pair_count, {"vector": 2 * pair_count},
        {"l1": arch.l1_bytes, "l0a": arch.l0a_bytes, "l0b": arch.l0b_bytes,
         "l0c": arch.l0c_bytes, "ub": arch.ub_bytes},
    )
    schedule = _Schedule(arch, op.occurrence_key[2], op.stream_id, op.input_ports, op.output_ports)
    flag_ns = hw.primitive_band("P12_intracore_flag", "flag_m_fix_ns").value_or(0.0)
    # One register-resident batch per owner. _vector_rows repeats the batch
    # for full tiles and tails, and _pre_split already emits the SyncAll.
    native_pre = implementation in _NATIVE_PRE and spec.variant == "mhc_fused_native"
    chain_ms = _hc_pre_serial_ms(hw, arch, 1, spec.hidden_size, params.hc_mult, params.sinkhorn_iters,
                                 aiv, arch22_membase=False)[1] if native_pre else 0.0
    lower = _SourceLowering(schedule, aic, aiv if len(aiv) > 1 else aiv * 2, flag_ns / NS_PER_MS, chain_ms)
    token_count = _hc_pre_rows(op, spec) if native_pre else spec.tokens
    view: _HcView = {"tokens": token_count, "hidden": spec.hidden_size, "hc": params.hc_mult,
                     "dtype": "bf16"}
    if spec.variant == "mhc_post_mix" or implementation in _NATIVE_POST:
        coeff_dtypes = {port.dtype for port in op.input_ports if port.port_name in {"post", "comb"}}
        if coeff_dtypes - {DTypeCode.FP32}:
            return EMPTY_SLOT
        if implementation in _NATIVE_POST and len(op.inputs) >= _HC_POST_DATA_PORTS and op.outputs:
            # Eager HcPost publishes a flat residual allocation. X carries
            # the token and hidden axes needed to view its residual streams.
            x, residual = op.inputs[:_HC_POST_DATA_PORTS]
            if len(x.logical_shape) == _HC_POST_X_RANK:
                tokens, hidden = x.logical_shape
                if tokens > 0 and hidden > 0:
                    streams, tail = divmod(prod(residual.logical_shape), tokens * hidden)
                    if tail == 0 and streams > 0 and prod(op.outputs[0].logical_shape) == tokens * streams * hidden:
                        token_count = tokens
                        view.update({"tokens": tokens, "hidden": hidden, "hc": streams})
        schedule.ub = post_geometry(view, geometry)
        aiv = aiv_partition or tuple(range(arch.aiv_count))
        owners = min(token_count, len(aiv))
        rows, tail = divmod(token_count, owners)
        branches = []
        for units, count in ((aiv[:tail], rows + 1), (aiv[tail:owners], rows)):
            if units:
                name = f"post.{units[0]}"
                sample = post_owner(view, 0, 2, 1, schedule)
                row = tuple(p for p in sample if p.name.startswith("r1."))
                def owners_for_post(_phase: Phase, cohort: tuple[int, ...] = units) -> tuple[int, ...]:
                    return cohort

                phase = lower.phase(name, row, owners_for_post, count, source_loop="r")
                branches.append(ParallelBranchSpec(name, op.stream_id, tile_waves=(
                    _wave((phase,), units[0], slots=_PANEL_REUSE_DEPTH),
                )))
        return Slot.of(_program(op, hw, schedule, branches=tuple(branches)))

    view["mixed"] = params.n_mix or MIXED_COEFFS
    tiling = pre_geometry(view, geometry)
    schedule.ub = max(tiling.first_ub, tiling.second_ub)
    if tiling.tiling_key == M_SPLIT_TILING_KEY:
        return Slot.of(_program(op, hw, schedule, branches=tuple(_pre_local(lower, tiling, params.sinkhorn_iters))))
    _, _, schedule.workspace = pre_workspace_breakdown(tiling)
    return Slot.of(_program(op, hw, schedule, waves=_pre_split(lower, tiling, params.sinkhorn_iters, hw)))


HYPER_CONNECTIONS_DESCRIPTOR = LeafKernelDescriptor(
    "hyper_connections", frozenset({"hyper_conn", "vector_norm"}),
    frozenset({
        "mhc_fused_native", "mhc_pre_mix", "mhc_post_mix", "mhc_sinkhorn",
        "hc_inv_rms", "hc_affine", "hc_sinkhorn",
        "text_gated_residual", "engram_gate", *_NATIVE_PRE, *_NATIVE_POST, "_C_ascend.attn_res_fwd",
        "AttnResFwd", "attn_res_fwd", cann_symbols.TextGatedResidual, "ascend_attn_res_prefix", _TILEKERNELS_PRE, "_hc_gate_mix_kernel",
        "_engram_gate_kernel",
        *_TRITON_COMBINE, cann_symbols.Mean,
    }),
    HyperConnectionsLeaf(), frozenset({_ATTN_RES_FUSION}),
    upstream_sources=(_CALLER_CSRC_MOE_HC_PRE.relative_path, _ATTN_RES_FWD_KERNEL.relative_path,
                      "ops-transformer/mhc/text_gated_residual"),
)
