# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Typed execution programs for rank-local hyper-connections."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from math import ceil, isqrt, prod
from typing import Literal, NotRequired, TypedDict

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import PortName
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
from mindie_agent.sim.schema.step import MS_PER_SECOND, NS_PER_MS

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
_CALLER_CSRC_ATTENTION_ATTN_RES_FWD_CALLER = SourceRef('', '', 'vllm-ascend/csrc/attention/attn_res_fwd', '')
_CALLER_CSRC_MOE_HC_PRE = SourceRef('', '', 'vllm-ascend/csrc/moe/hc_pre', '')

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
              placement: tuple[PipePlacement, ...] = ()) -> None:
        if self.stages:
            self.edges.append(SyncEdge(self.stages[-1].stage_id, name))
        caps = tuple(
            PipeCapTerm(pipe, self.arch.chip_pipe_rate(pipe) / 1e3, rate_scope="chip_total")
            for pipe, used in (
                ("mte1", bool(work.mte1_bytes)),
                ("fixpipe", bool(work.fixpipe_bytes) or any(access.copy_pipe == "fixpipe" for access in accesses)),
            )
            if used
        )
        self.stages.append(LeafStageSpec(name, work, latency_ms=latency_ms, stream_id=self.stream_id,
                                         caps=caps, hbm_accesses=accesses, placement=placement))

    def move(self, name: str, *sizes: int, pipe: PipeName = "mte2_aiv",
             direction: Literal["read", "write"] = "read", resident: bool = False,
             owners: tuple[int, ...] = (), latency_ms: float = 0.0,
             operand_ports: tuple[Slot[PortName], ...] = ()) -> None:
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
                       placement=(PipePlacement(pipe, owners),) if owners else ())

    def vector(self, name: str, ops: int, *, owners: tuple[int, ...] = (), latency_ms: float = 0.0) -> None:
        if ops:
            self.stage(name, work=ResourceWorkTerms(aiv_ops=ops, aiv_ops_by_dtype=(("fp32", ops),)),
                       latency_ms=latency_ms, placement=(PipePlacement("aiv", owners),) if owners else ())

    def matrix(self, name: str, rows: int, k: int, n: int, storage: _Storage, precision: ComputePrecision,
               *, weight_storage: _Storage | None = None, splits: int = 1, extra_column: bool = False,
               operand_loaded: bool = False, operand_port: Slot[PortName] = EMPTY_SLOT,
               weight_port: Slot[PortName] = EMPTY_SLOT) -> None:
        operand = storage.tensor(rows, k)
        weights = (weight_storage or storage).tensor(n, k)
        self.move(f"{name}_inputs", 0 if operand_loaded else operand, weights, pipe="mte2_aic",
                  operand_ports=(operand_port, weight_port))
        if storage.bits < 16 and precision == "bf16":
            self.vector(f"{name}_dequant", (rows + n) * k)
            operand, weights = 2 * rows * k, 2 * n * k
        self.stage(name, work=ResourceWorkTerms(
            aic_flops=((precision, 2 * rows * k * n),), mte1_bytes=operand + weights,
        ))
        if extra_column:
            self.vector(f"{name}_sum_squares", rows * (2 * k - splits))

    def materialize(self, name: str, size: int, *, from_cube: bool = False,
                    consumer_pipe: PipeName = "mte2_aiv") -> None:
        self.workspace = max(self.workspace, size)
        self.move(f"{name}_store", size, pipe="fixpipe" if from_cube else "mte3", direction="write")
        resident = _ceil_div(size, self.arch.l2_sector_bytes) * self.arch.l2_sector_bytes <= (
            self.arch.l2_bytes * self.arch.l2_effective_fraction
        )
        self.move(f"{name}_reload", size, pipe=consumer_pipe, resident=resident)


def _aiv_owners(op: PhysicalKernelOp, schedule: _Schedule, grid: int) -> tuple[int, ...]:
    stream = op.stream_overlap.value if op.stream_overlap.present else None
    available = (stream.aiv_core_partition if stream else ()) or tuple(range(schedule.arch.aiv_count))
    return available[:grid]


def _captured_issue(schedule: _Schedule, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> None:
    # Eager STARS pacing is charged by the evaluator. Graph replay has one
    # host submission but each captured Triton grid still issues on device.
    if op.capture_mode != "eager" and hw.dispatch_envelope.present:
        schedule.stage("aiv_grid_issue", latency_ms=hw.dispatch_envelope.value.aiv_first_issue_ms)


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
    _captured_issue(schedule, op, hw)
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
    _captured_issue(schedule, op, hw)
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
    _captured_issue(schedule, op, hw)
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


def _mhc(schedule: _Schedule, op: PhysicalKernelOp, spec: HyperConnKernelSpec, storage: _Storage,
         precision: ComputePrecision, implementation: str, hw: ResolvedHardwareEnv) -> None:
    params = spec.mhc.value if spec.mhc.present else None
    if params is None or params.hc_mult < 1 or params.split_k < 1 or params.sinkhorn_iters < 0:
        raise ValueError("hyper_connections_invalid_mhc_params")
    t, h, c, s = spec.tokens, spec.hidden_size, params.hc_mult, params.split_k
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
    precomputed = spec.variant in {"mhc_sinkhorn", "mhc_pre_mix"} or implementation in {_TILEKERNELS_PRE, "_hc_gate_mix_kernel"}
    native_pre = implementation in _NATIVE_PRE and not precomputed
    residual_port = schedule.input_port("residual", "x", "input", "hidden_states")
    if native_pre:
        _captured_issue(schedule, op, hw)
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
    rows, width, streams, mixed = spec.tokens, spec.hidden_size, params.hc_mult, params.n_mix
    _, coefficient_ops, mix_ops = hc_pre_arithmetic(spec)
    _captured_issue(schedule, op, hw)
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


def _text_gate(schedule: _Schedule, spec: HyperConnKernelSpec, storage: _Storage,
               precision: ComputePrecision) -> None:
    params = spec.text_gated.value if spec.text_gated.present else None
    if params is None or min(params.hc_mult, params.d_dim, params.rank) < 1:
        raise ValueError("hyper_connections_invalid_text_gate_params")
    t, h, d, r = spec.tokens, spec.hidden_size, params.d_dim, params.rank
    _, norm_work, activation, mixing, gates = text_gated_arithmetic(spec)
    x = storage.tensor(t, d)
    x_port = schedule.input_port("x", "input", "hidden_states")
    schedule.move("text_input", x, FP32_BYTES * d * int(params.has_gamma),
                  operand_ports=(x_port, schedule.input_port("gamma", "norm_weight")))
    schedule.vector("input_rms", sum(norm_work))
    schedule.materialize("normalized_input", x, consumer_pipe="mte2_aic")
    schedule.matrix("down_projection", t, d, r, storage, precision, operand_loaded=True,
                    weight_port=schedule.input_port("w_down", "down_weight"))
    if gates:
        schedule.matrix("gate_projection", t, d, gates, storage, precision, operand_loaded=True,
                        weight_port=schedule.input_port("w_gate"))
    schedule.materialize("down_output", storage.tensor(t, r + gates), from_cube=True)
    schedule.vector("down_activation", activation)
    schedule.materialize("activated_lowrank", storage.tensor(t, r), consumer_pipe="mte2_aic")
    schedule.matrix("up_projection", t, r, d, storage, precision, operand_loaded=True,
                    weight_port=schedule.input_port("w_up", "up_weight"))
    schedule.materialize("up_output", x, from_cube=True)
    schedule.move("normalized_input_for_mix", x, resident=x <= schedule.arch.l2_bytes * schedule.arch.l2_effective_fraction)
    schedule.vector("gated_reduction", mixing)
    schedule.move("text_output", storage.tensor(t, h), storage.tensor(t, gates),
                  pipe="mte3", direction="write", operand_ports=(
                      schedule.output_port("mixed", "y", "output"), schedule.output_port("inject", "gate", "gates"),
                  ))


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
                    _attn_res(schedule, spec, storage, _ATTN_RES_FUSION in abi.active_feature_flags)
                case "text_gated_residual":
                    _text_gate(schedule, spec, storage, precision)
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
            schedule.stages = [replace(stage, latency_ms=flag_ns.value / 1e6)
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
    hbm = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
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
    minimum_ms = next((ms for role, ms in arch.invocation_floors_ms if role == "cube"), 0.0) if (
        stage_runs and abi.implementation_id in _NATIVE_PRE and matrix
    ) else 0.0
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
    token_count = spec.tokens
    view: _HcView = {"tokens": token_count, "hidden": spec.hidden_size, "hc": params.hc_mult,
                     "dtype": "bf16"}
    if spec.variant == "mhc_post_mix" or implementation in _NATIVE_POST:
        coeff_dtypes = {port.dtype for port in op.input_ports if port.port_name in {"post", "comb"}}
        if coeff_dtypes - {"fp32", "float32"}:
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

    _captured_issue(schedule, op, hw)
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
    upstream_sources=(_CALLER_CSRC_MOE_HC_PRE.relative_path, _CALLER_CSRC_ATTENTION_ATTN_RES_FWD_CALLER.relative_path,
                      "ops-transformer/mhc/text_gated_residual"),
)
