# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed Kimi Delta Attention physics over rank-local sequence and head geometry."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal

from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DieMicroarchSpec, DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    CoreType,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    KDA_DIAGONAL_TILE,
    KdaCallerAbi,
    KdaParams,
    RecurrentKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.kda.native_chunk import native_chunk_stages
from mindie_agent.sim.prediction.operators.kda.native_recurrent import recurrent_schedule
from mindie_agent.sim.prediction.operators.kda.native_work import (
    ELEMENT_BYTES,
    gate_work,
    recurrent_cube_caps,
    work_terms,
)
from mindie_agent.sim.prediction.operators.triton import (
    TritonDot,
    TritonProgramSpec,
    TritonProgramWork,
    TritonTransfer,
    evaluate_triton_program,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model_types import QuantSpec

_US_PER_MS = 1000.0


def _resolve_kda_f_quant(quant: QuantSpec) -> QuantSpec:
    """Derive ``kda.f`` representation from declared ``(kda.f_a, kda.f_b)`` factors.

    When a mixed checkpoint declares ``kda.f_a`` and ``kda.f_b`` as BF16 without
    a raw ``kda.f`` tensor, the load-time composition ``F = F_b @ F_a`` is BF16
    and must not be shadowed by a quantized generic ``kda`` default.
    """
    overrides = dict(quant.category_overrides)
    if "kda.f" in overrides or "kda.f" in quant.exclusions:
        return quant
    fa_fmt = quant.for_category("kda.f_a").format_for("kda.f_a")
    fb_fmt = quant.for_category("kda.f_b").format_for("kda.f_b")
    if fa_fmt == "bf16" and fb_fmt == "bf16":
        if "kda.f_a" in overrides:
            new_overrides = (*quant.category_overrides, ("kda.f", overrides["kda.f_a"]))
            return replace(
                quant,
                exclusions=tuple({name: None for name in (*quant.exclusions, "kda.f")}),
                category_overrides=new_overrides,
            )
        return replace(quant, exclusions=tuple({name: None for name in (*quant.exclusions, "kda.f")}))
    return quant

def validate_snapshot(spec: RecurrentKernelSpec) -> None:
    """Validate the rank-local seed inventory before producing state traffic."""
    size = len(spec.lengths)
    slots, initial = tuple((index.value if index.present else None) for index in spec.cache_indices), spec.has_initial_state
    if (slots and len(slots) != size) or (initial and len(initial) != size):
        raise ValueError("kda_snapshot_sequence_count_mismatch")
    if any(slot is not None and (type(slot) is not int or slot < -1) for slot in slots):
        raise ValueError("kda_snapshot_invalid_slot")
    if any(type(present) is not bool for present in initial):
        raise ValueError("kda_snapshot_invalid_presence")
    if slots and initial and any(
        rows and present and (slot is None or slot < 0)
        for rows, present, slot in zip(spec.lengths, initial, slots, strict=True)
    ):
        raise ValueError("kda_snapshot_seed_slot_required")


_SAFE_GATE_VECTOR_OPS = 5
TRITON_CHUNK_KDA_MAX_K = 256  # kda.py:905 & chunk_delta_h.py:299 assert K <= 256


# Upstream vllm_ascend/ops/triton/kda tiling & op-count constants (zero fitted timings)
FP32_BYTES = 4
STATE_TILE_BV = 64
STATE_PANEL_BK = 64
OUT_TILE_BV = 128  # kda.py:1156: chunk_gla_fwd_kernel_o triton.Config({"BK": 64, "BV": 128})
STATE_VEC_U_PASSES = 3
STATE_MASK_CAST_PASSES = 6  # chunk_delta_h.py:161-244: b_w/b_k masks+casts, b_v mask+cast, gk exp2
SOLVE_TRIL_ROW_OPS_MULT = 4  # solve_tril.py:221-236: neg-load, bcast+mul, reduce, where
TRITON_SOLVE_SKIP_ROWS = 2  # solve_tril.py:221-236: range(block_start + 2, min(block_end, rows))
INTER_PAIR_ALU_MULT = 7  # kda.py:736-746: 3*(sub+mul) + scale
INTER_PAIR_EXP2_MULT = 3  # kda.py:736,739,743: 3 exp2 calls per (pair, i_k)
TRITON_DIAG_BLOCK = KDA_DIAGONAL_TILE
TRITON_INV_MERGE_DOTS = 16  # solve_tril.py:255-287: 16 IEEE FP32 16x16x16 dots
KDA_INTER = "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter"
KDA_INTRA = "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra"
KDA_INVERSE = "merge_16x16_to_64x64_inverse_kernel_kda"
KDA_STATE = "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_kda"
KDA_OUTPUT = "chunk_gla_fwd_kernel_o"
KDA_GATE = "kda_gate_fwd_kernel"


def _ceil_div(value: int, width: int) -> int:
    return (value + width - 1) // width


def _rows(rows: int, width: int, stride: int = 0, *, masked: bool = False) -> TritonTransfer:
    if stride > width:
        return TritonTransfer(rows, width, "strided", stride, masked=masked)
    return TritonTransfer(rows, width, masked=masked)


def _bind_transfer(transfer: TritonTransfer, ports: tuple[TensorPortContract, ...], name: str) -> TritonTransfer:
    port: Slot[PortName] = Slot.of(PortName(name)) if any(p.port_name == name for p in ports) else EMPTY_SLOT
    return replace(transfer, operand_port=port)


@dataclass(frozen=True, slots=True)
class _ChunkGeometry:
    params: KdaParams
    dtype: Literal["bf16", "fp16"]
    state_bytes: int
    input_ports: tuple[TensorPortContract, ...]
    output_ports: tuple[TensorPortContract, ...]

    def read(self, name: str, transfer: TritonTransfer) -> TritonTransfer:
        return _bind_transfer(transfer, self.input_ports, name)

    def write(self, name: str, transfer: TritonTransfer) -> TritonTransfer:
        return _bind_transfer(transfer, self.output_ports, name)

    @property
    def key_panels(self) -> int:
        return _ceil_div(self.params.dk, STATE_PANEL_BK)

    def gate(self, rows: int) -> TritonProgramWork:
        p = self.params
        gate = self.read("g", _rows(rows, p.dk * int(dtype_bytes(p.gate_dtype))))
        auxiliary = tuple(self.read(name, _rows(1, size)) for name, size in (
            ("a", FP32_BYTES * p.has_a_log), ("g_bias", FP32_BYTES * p.dk * p.has_dt_bias),
        ) if size)
        return TritonProgramWork(
            reads=(gate, *auxiliary), writes=(self.write("y", _rows(rows, p.dk * FP32_BYTES)),),
            vector_ops=rows * p.dk * ((_SAFE_GATE_VECTOR_OPS if p.safe_gate else 2) + p.has_dt_bias) + 2 * p.has_a_log,
            sfu_ops=2 * rows * p.dk + p.has_a_log,
            ub_working_bytes=rows * p.dk * FP32_BYTES,
        )

    def scores(self, rows: int, *, inter: bool) -> TritonProgramWork:
        p = self.params
        bc = min(TRITON_DIAG_BLOCK, p.chunk_size)
        block_count = _ceil_div(rows, bc)
        bk = max(_next_power_of_2(p.dk), TRITON_DIAG_BLOCK)
        score_stride = p.heads * p.chunk_size * FP32_BYTES
        beta_bytes = int(dtype_bytes(p.beta_dtype))
        if inter:
            pairs = block_count * (block_count - 1) // 2
            stores = tuple(
                _rows(min(bc, rows - i * bc), i * bc * FP32_BYTES, score_stride, masked=rows < p.chunk_size)
                for i in range(1, block_count)
            )
            reads = (
                self.read("q", _rows(rows - bc, p.dk * 2, p.key_heads * p.dk * 2)),
                self.read("k", _rows(rows, p.dk * 2, p.key_heads * p.dk * 2)),
                self.read("gk", _rows(rows, p.dk * FP32_BYTES, p.heads * p.dk * FP32_BYTES)),
                self.read("beta", _rows(rows - bc, beta_bytes, p.heads * beta_bytes)),
            )
            return TritonProgramWork(
                reads=reads, writes=tuple(self.write(name, store) for name in ("a", "aqk") for store in stores),
                vector_ops=pairs * INTER_PAIR_ALU_MULT * bc * p.dk,
                sfu_ops=pairs * INTER_PAIR_EXP2_MULT * bc * p.dk,
                dots=(TritonDot(bc, bc, STATE_PANEL_BK, "fp32", 2 * pairs * self.key_panels),),
            )
        scores = _rows(rows, rows * FP32_BYTES, score_stride, masked=rows < bc)
        vector_ops, sfu_ops, reduction_ops = p.intra_score_work(rows)
        return TritonProgramWork(
            reads=(
                self.read("q", _rows(rows, p.dk * 2, p.key_heads * p.dk * 2)),
                self.read("k", _rows(rows, p.dk * 2, p.key_heads * p.dk * 2)),
                self.read("gk", _rows(rows, p.dk * FP32_BYTES, p.heads * p.dk * FP32_BYTES)),
                self.read("beta", _rows(rows, beta_bytes, p.heads * beta_bytes)),
            ),
            writes=(self.write("a", scores), self.write("aqk", scores)),
            vector_ops=vector_ops, sfu_ops=sfu_ops, reduction_ops=reduction_ops,
            ub_working_bytes=bc * bk * FP32_BYTES,
        )

    def inverse(self, rows: int) -> TritonProgramWork:
        p = self.params
        bc = min(TRITON_DIAG_BLOCK, p.chunk_size)
        blocks = tuple((min(bc, rows - start), start + bc) for start in range(0, rows, bc))
        dep_rows = sum(max(0, live - TRITON_SOLVE_SKIP_ROWS) for live, _ in blocks)
        return TritonProgramWork(
            reads=tuple(self.read("a", _rows(live, width * FP32_BYTES, p.heads * p.chunk_size * FP32_BYTES))
                        for live, width in blocks),
            writes=tuple(self.write("ai", _rows(live, width * 2, p.heads * p.chunk_size * 2))
                         for live, width in blocks),
            vector_ops=dep_rows * SOLVE_TRIL_ROW_OPS_MULT * bc * bc,
            reduction_ops=dep_rows * bc * bc,
            dots=(TritonDot(bc, bc, bc, "fp32", TRITON_INV_MERGE_DOTS),),
        )

    def state(self, rows: int, bv: int, *, seed: bool, publish: bool) -> tuple[TritonProgramWork, TritonProgramWork]:
        p = self.params
        bt, bk = p.chunk_size, STATE_PANEL_BK
        padded_k = self.key_panels * bk
        state = _rows(bv, p.dk * self.state_bytes, masked=bv < STATE_TILE_BV)
        snapshot = _rows(bv, p.dk * 2, masked=bv < STATE_TILE_BV)
        key = _rows(rows, p.dk * 2, p.heads * p.dk * 2, masked=rows < bt)
        value = _rows(rows, bv * 2, p.heads * p.dv * 2, masked=rows < bt or bv < STATE_TILE_BV)
        gate = _rows(1, p.dk * FP32_BYTES)
        resident_state = padded_k * STATE_TILE_BV * FP32_BYTES
        seed_reads = (self.read("h0", state),) if seed else ()
        residual = TritonProgramWork(
            reads=(*seed_reads, self.read("w", key), self.read("u", value), self.read("gk", gate)),
            writes=(self.write("h", snapshot), self.write("v_new", value)),
            vector_ops=STATE_MASK_CAST_PASSES * bt * padded_k + 2 * bv * p.dk,
            sfu_ops=p.dk,
            epilogue_ops=STATE_MASK_CAST_PASSES * STATE_TILE_BV * padded_k + STATE_VEC_U_PASSES * bt * STATE_TILE_BV,
            ub_working_bytes=resident_state,
            dots=(TritonDot(bt, STATE_TILE_BV, bk, "fp32", self.key_panels),),
        )
        update = TritonProgramWork(
            reads=(self.read("k", key),), writes=(self.write("ht", state),) if publish else (),
            vector_ops=STATE_MASK_CAST_PASSES * bt * padded_k,
            epilogue_ops=STATE_TILE_BV * padded_k,
            ub_working_bytes=resident_state,
            dots=(TritonDot(bk, STATE_TILE_BV, bt, self.dtype, self.key_panels),),
        )
        return residual, update

    def output(self, rows: int, bv: int) -> TritonProgramWork:
        p = self.params
        bt = p.chunk_size
        key = _rows(rows, p.dk * 2, p.key_heads * p.dk * 2, masked=rows < bt)
        gate = _rows(rows, p.dk * FP32_BYTES, p.heads * p.dk * FP32_BYTES, masked=rows < bt)
        value = _rows(rows, bv * 2, p.heads * p.dv * 2, masked=rows < bt or bv < OUT_TILE_BV)
        score = _rows(rows, bt * FP32_BYTES, p.heads * bt * FP32_BYTES, masked=rows < bt)
        snapshot = _rows(bv, p.dk * 2, masked=bv < OUT_TILE_BV)
        return TritonProgramWork(
            reads=(self.read("q", key), self.read("g", gate), self.read("v", value),
                   self.read("a", score), self.read("h", snapshot)),
            writes=(self.write("o", value),),
            # kda.py:1227-1262: scale and gate Q, mask/cast Aqk, accumulate
            # the two contributions and cast the result back to V's dtype.
            vector_ops=2 * rows * p.dk + bt * bt,
            epilogue_ops=2 * rows * bv,
            sfu_ops=rows * p.dk,
            dots=(
                TritonDot(bt, OUT_TILE_BV, STATE_PANEL_BK, self.dtype, self.key_panels),
                TritonDot(bt, OUT_TILE_BV, bt, self.dtype),
            ),
        )


@dataclass(frozen=True, slots=True)
class _LaunchGroup:
    programs: tuple[TritonProgramSpec, ...]
    repeats: int = 1


def _chunk_launches(
    geometry: _ChunkGeometry, spec: RecurrentKernelSpec, kernel: str, aiv_count: int,
    *, publish: bool = True,
) -> tuple[_LaunchGroup, ...]:
    p = geometry.params
    bt = p.chunk_size
    if kernel == KDA_STATE:
        initial = spec.has_initial_state or (p.has_initial_state,) * len(spec.lengths)
        slots = tuple((index.value if index.present else None) for index in spec.cache_indices) or (0,) * len(spec.lengths)
        runs = Counter(
            (length, present and slot is not None and slot >= 0)
            for length, present, slot in zip(spec.lengths, initial, slots, strict=True) if length
        )
        groups = []
        full_v, tail_v = divmod(p.dv, STATE_TILE_BV)
        for (length, seeded), sequences in runs.items():
            full, tail = divmod(length, bt)
            # A program owns a value tile for the entire sequence. Keep the
            # residual and state update ordered within each resident cohort.
            for bv, tiles in ((STATE_TILE_BV, full_v), (tail_v, bool(tail_v))):
                cohorts, last = divmod(sequences * p.heads * tiles, aiv_count)
                for width, count in ((aiv_count, cohorts), (last, bool(last))):
                    if count == 0:
                        continue
                    first = min(length, bt)
                    middle = full - 1 - (not tail)
                    steps = [(first, seeded, publish and length <= bt, 1)]
                    if middle > 0:
                        steps.append((bt, False, False, middle))
                    if length > bt:
                        steps.append((tail or bt, False, publish, 1))
                    body = tuple(
                        _LaunchGroup(
                            tuple(TritonProgramSpec(kernel, width, work) for work in
                                  geometry.state(rows, bv, seed=seed, publish=commit)),
                            repeats,
                        )
                        for rows, seed, commit, repeats in steps
                    )
                    if len(body) == 1:
                        groups.append(replace(body[0], repeats=count))
                    else:
                        groups.extend(body * count)
        return tuple(groups)

    chunks: Counter[int] = Counter()
    for length in spec.lengths:
        full, tail = divmod(length, bt)
        if full:
            chunks[bt] += full
        if tail:
            chunks[tail] += 1
    programs = []
    bc = min(TRITON_DIAG_BLOCK, bt)
    for rows, count in chunks.items():
        grid = count * p.heads
        if kernel == KDA_INTER and rows > bc:
            programs.append(TritonProgramSpec(kernel, grid, geometry.scores(rows, inter=True)))
        elif kernel == KDA_INTRA:
            full, tail = divmod(rows, bc)
            if full:
                programs.append(TritonProgramSpec(kernel, grid * full, geometry.scores(bc, inter=False)))
            if tail:
                programs.append(TritonProgramSpec(kernel, grid, geometry.scores(tail, inter=False)))
        elif kernel == KDA_INVERSE:
            programs.append(TritonProgramSpec(kernel, grid, geometry.inverse(rows)))
        elif kernel == KDA_OUTPUT:
            full, tail = divmod(p.dv, OUT_TILE_BV)
            if full:
                programs.append(TritonProgramSpec(kernel, grid * full, geometry.output(rows, OUT_TILE_BV)))
            if tail:
                programs.append(TritonProgramSpec(kernel, grid, geometry.output(rows, tail)))
        elif kernel == KDA_GATE:
            programs.append(TritonProgramSpec(kernel, grid, geometry.gate(rows)))
    return tuple(_LaunchGroup((program,)) for program in programs)


def _build_launch_groups(
    groups: tuple[_LaunchGroup, ...], hw: ResolvedHardwareEnv, op: PhysicalKernelOp | None = None,
    *, implementation: str,
) -> LeafExecutionProgram:
    # The shared engine owns all GM alignment, directional MTE accounting,
    # partition caps and Cube handoff storage. A launch can have several grid
    # classes. Compose their stages without charging additional kernel launches.
    empty = evaluate_triton_program(TritonProgramSpec(implementation, 0, TritonProgramWork()), hw, op=op)
    work: list[tuple[ResourceWorkTerms, int]] = []
    memory: list[tuple[MemoryFootprintDelta, int]] = []
    waves: list[TileWaveSpec] = []
    floor = LowerBoundFloor()
    for group in groups:
        stages: list[LeafStageSpec] = []
        for index, launch in enumerate(group.programs):
            program = evaluate_triton_program(replace(launch, implementation_id=implementation), hw, op=op)
            work.append((program.total_work, group.repeats))
            memory.append((program.memory_delta, group.repeats))
            if program.floor.minimum_ms > floor.minimum_ms:
                floor = program.floor
            if len(group.programs) == 1:
                start = len(waves)
                waves.extend(
                    replace(wave, wave_signature_id=start + offset, wave_repeats=wave.wave_repeats * group.repeats)
                    for offset, wave in enumerate(program.tile_waves)
                )
            else:
                stages.extend(
                    replace(stage, stage_id=f"kernel{index}_{stage_index}_{copy}_{stage.stage_id}")
                    for stage_index, (stage, count) in enumerate(program.stage_runs()) for copy in range(count)
                )
        if stages:
            chain = tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages))
            waves.append(TileWaveSpec(len(waves), (0,), (WavePhaseSpec("chunk", tuple(stages), chain),),
                                      slots_depth=1, wave_repeats=group.repeats))
    if not waves:
        return empty
    total = _sum_work(work)
    total = replace(total, aic_flops=tuple(sorted(total.aic_flops)))
    arch = hw.microarch.value
    read_us = total.hbm_read_bytes / (arch.hbm_read_gbps * 1000)
    write_us = total.hbm_write_bytes / (arch.hbm_write_gbps * 1000)
    hbm_us = hbm_service_time(read_us, write_us, arch.hbm_rw_alpha)
    cube_us = sum(amount / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, amount in total.aic_flops)
    vector_us = total.vector_time_us(dict(hw.vector_peaks_tflops))
    compute_us = max(cube_us, vector_us)
    invocation_us = floor.minimum_ms * 1000
    bound = replace(empty.lineage.theoretical_bound, compute_floor_us=compute_us, hbm_floor_us=hbm_us,
                    launch_floor_us=invocation_us, l_star_us=max(compute_us, hbm_us, invocation_us))
    lineage = replace(empty.lineage, core_type="MIX" if total.aic_flops else "AIV", theoretical_bound=bound)
    footprint_total = MemoryFootprintDelta(
        ub_peak_bytes=max(delta.ub_peak_bytes for delta, _ in memory),
        l1_peak_bytes=max(delta.l1_peak_bytes for delta, _ in memory),
        l0a_peak_bytes=max(delta.l0a_peak_bytes for delta, _ in memory),
        l0b_peak_bytes=max(delta.l0b_peak_bytes for delta, _ in memory),
        l0c_peak_bytes=max(delta.l0c_peak_bytes for delta, _ in memory),
        workspace_peak_bytes=max(delta.workspace_peak_bytes for delta, _ in memory),
        l2_working_set_bytes=max(delta.l2_working_set_bytes for delta, _ in memory),
        hbm_read_bytes=sum(delta.hbm_read_bytes * repeats for delta, repeats in memory),
        hbm_write_bytes=sum(delta.hbm_write_bytes * repeats for delta, repeats in memory),
        l2_miss_bytes=sum(delta.l2_miss_bytes * repeats for delta, repeats in memory),
        l2_hit_bytes=sum(delta.l2_hit_bytes * repeats for delta, repeats in memory),
    )
    return replace(empty, execution_kind="periodic_waves", tile_waves=tuple(waves), total_work=total,
                   lineage=lineage, memory_delta=footprint_total, floor=floor)


def build_triton_kda_leaf(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
    abi = op.abi_binding
    kernel = abi.implementation_id
    spec = op.spec
    if abi.launch_path != "triton" or kernel != abi.aclnn_symbol:
        raise ModelingError(f"kda_snapshot_abi_mismatch:{op.occurrence_key}:{kernel}")
    if kernel == KDA_GATE and isinstance(spec, VectorNormKernelSpec):

        columns = spec.width
        if not spec.rows or not columns:
            return evaluate_triton_program(TritonProgramSpec(kernel, 0, TritonProgramWork()), hw, op=op)
        gate = _rows(1, columns * element_bytes(spec.input_dtype))
        output = _rows(1, columns * element_bytes(spec.output_dtype))
        scale = _rows(1, FP32_BYTES)
        bias = (_bind_transfer(_rows(1, FP32_BYTES * columns), op.input_ports, "g_bias"),) if spec.has_bias else ()
        work = TritonProgramWork(
            reads=(_bind_transfer(gate, op.input_ports, "g"), _bind_transfer(scale, op.input_ports, "a"), *bias),
            writes=(_bind_transfer(output, op.output_ports, "y"),),
            vector_ops=columns * (2 + spec.has_bias), sfu_ops=2 * columns + 1,
            ub_working_bytes=columns * FP32_BYTES,
        )
        return evaluate_triton_program(TritonProgramSpec(kernel, spec.rows, work), hw, op=op)
    if not isinstance(spec, RecurrentKernelSpec) or not spec.kda.present:
        raise ModelingError(f"triton_kda_requires_recurrent_geometry:{op.occurrence_key}:{kernel}")
    validate_snapshot(spec)
    p = spec.kda.value
    if (min(p.heads, p.key_heads, p.dk, p.dv, p.chunk_size) <= 0 or p.heads % p.key_heads
            or p.dk > TRITON_CHUNK_KDA_MAX_K or any(length < 0 for length in spec.lengths)):
        raise ModelingError(f"triton_kda_invalid_geometry:{op.occurrence_key}")
    if not hw.microarch.present or not hw.microarch.value.aiv_count:
        raise ModelingError("triton_aiv_microarch_required")
    overlap = (op.stream_overlap.value if op.stream_overlap.present else None)
    aiv_count = len(overlap.aiv_core_partition) if overlap and overlap.aiv_core_partition else hw.microarch.value.aiv_count
    dtype: Literal["bf16", "fp16"] = "bf16"
    if spec.dtype in {"fp16", "float16"}:
        dtype = "fp16"
    geometry = _ChunkGeometry(p, dtype, int(dtype_bytes(spec.state_dtype)), op.input_ports, op.output_ports)
    groups = _chunk_launches(geometry, spec, kernel, aiv_count, publish=p.inplace_final_state)
    if spec.fused_qk_l2norm_ops and groups:
        owners = min(aiv_count, spec.fused_qk_l2norm_ops)
        per_owner, tail = divmod(spec.fused_qk_l2norm_ops, owners)
        normalize = tuple(
            _LaunchGroup((TritonProgramSpec(kernel, count, TritonProgramWork(vector_ops=ops)),))
            for count, ops in ((owners - tail, per_owner), (tail, per_owner + 1)) if count
        )
        groups = (*normalize, *groups)
    return _build_launch_groups(groups, hw, op, implementation=kernel)


def _next_power_of_2(value: int) -> int:
    power = 1
    while power < value:
        power <<= 1
    return power


def recurrent_pipe_time_us(work: ResourceWorkTerms, arch: DieMicroarchSpec) -> float:
    return max(
        (amount * 1e6 / arch.chip_pipe_rate(pipe) for pipe, amount in (
            ("mte1", work.mte1_bytes),
            ("fixpipe", work.fixpipe_bytes),
            ("mte2_aic", work.mte2_aic_bytes),
            ("mte2_aiv", work.mte2_aiv_bytes),
            ("mte3", work.mte3_bytes),
        ) if amount),
        default=0.0,
    )


def element_bytes(dtype: str) -> int:
    width = dtype_bytes(dtype)
    if not width.is_integer():
        raise ModelingError(f"linear_attention_requires_byte_addressable_dtype:{dtype}")
    return int(width)


# Caller citations used when projecting source evidence.
_CALLER_OPS_KIMI_KDA_PY = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/ops/kimi_kda.py",
    "af37687463f9b34ca4797bdcefb14c333d3b70b2956d6aa1f15217815d5fbc10",
)
_CALLER_OPS_TRITON_KDA_KDA_PY = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/ops/triton/kda/kda.py",
    "1e45592a0675af7dfcc879368f3d1f4ec0065455b2f49109c27a11a586516d5e",
)

# Recurrent operands stay floating point even when the projections use quantized weights.
_ACTIVATION: dict[str, Literal["bf16", "fp16"]] = {
    "bf16": "bf16", "bfloat16": "bf16", "fp16": "fp16", "float16": "fp16",
    "w8a8": "bf16", "int8": "bf16", "fp8": "bf16", "fp8_e4m3": "bf16",
    "fp8_e5m2": "bf16", "mxfp4": "bf16", "mxfp8": "bf16",
}
_VARIANTS = frozenset({"kda_prepare", "kda_chunk_prefill", "kda_recurrent_decode", "kda_state_gather_scatter"})
_NATIVE_CHUNK = 64
_WY_MAX_TOKENS = 8
_WY_PAIR_OPS = 4  # Pairwise WY gate, scale, multiply and accumulate.
_STATE_VECTOR_PASSES = 8  # Generic direct path including the state cast.
_NATIVE_HEAD_DIM = 128
_STANDALONE_KDA_IDS = frozenset({
    "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_inter", "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra",
    "merge_16x16_to_64x64_inverse_kernel_kda",
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_kda", "chunk_gla_fwd_kernel_o", "kda_gate_fwd_kernel",
})


def beta_contract(
    caller_variant: Literal["glm", "kimi", "generic"], activation_dtype: str, *,
    use_sigmoid: bool, beta_dtype: str,
) -> tuple[bool, str]:
    """Resolve the recurrent beta operand at the caller boundary."""
    if caller_variant == KdaCallerAbi.PREPROCESSED_FP32.value:
        return False, "fp32"
    if caller_variant == KdaCallerAbi.ACTIVATION_SIGMOID.value:
        return True, activation_dtype
    return use_sigmoid, beta_dtype


def _sum_work(work: Iterable[tuple[ResourceWorkTerms, int]]) -> ResourceWorkTerms:
    terms = tuple(work)
    cube: defaultdict[ComputePrecision, float] = defaultdict(int)
    vector: defaultdict[ComputePrecision, float] = defaultdict(int)
    for term, repeats in terms:
        for dtype, amount in term.aic_flops:
            cube[dtype] = cube.get(dtype, 0.0) + amount * repeats
        for dtype, amount in term.aiv_ops_by_dtype:
            vector[dtype] = vector.get(dtype, 0.0) + amount * repeats
    return ResourceWorkTerms(
        aic_flops=tuple(cube.items()), aiv_ops_by_dtype=tuple(vector.items()),
        aiv_ops=sum(term.aiv_ops * repeats for term, repeats in terms),
        mte1_bytes=sum(term.mte1_bytes * repeats for term, repeats in terms),
        mte2_aic_bytes=sum(term.mte2_aic_bytes * repeats for term, repeats in terms),
        mte2_aiv_bytes=sum(term.mte2_aiv_bytes * repeats for term, repeats in terms),
        mte3_bytes=sum(term.mte3_bytes * repeats for term, repeats in terms),
        fixpipe_bytes=sum(term.fixpipe_bytes * repeats for term, repeats in terms),
        hbm_read_bytes=sum(term.hbm_read_bytes * repeats for term, repeats in terms),
        hbm_write_bytes=sum(term.hbm_write_bytes * repeats for term, repeats in terms),
        l2_bytes=sum(term.l2_bytes * repeats for term, repeats in terms),
        extended=tuple(replace(item, amount=item.amount * repeats)
                       for term, repeats in terms for item in term.extended),
    )


def _state_reads(spec: RecurrentKernelSpec, p: KdaParams) -> int:
    initial = spec.has_initial_state or (p.has_initial_state,) * len(spec.lengths)
    slots = tuple((index.value if index.present else None) for index in spec.cache_indices) or (0,) * len(spec.lengths)
    return sum(bool(rows and present and slot is not None and slot >= 0)
               for rows, present, slot in zip(spec.lengths, initial, slots, strict=True))


def _decode(
    spec: RecurrentKernelSpec, p: KdaParams, dtype: ComputePrecision, elem: int, abi: ResolvedAbiCapability,
) -> Iterator[tuple[str, ResourceWorkTerms]]:
    tokens = sum(spec.lengths)
    tasks = sum(length > 0 for length in spec.lengths) * p.heads
    rows = tokens * p.heads
    k, v = p.dk, p.dv
    state = k * v * ELEMENT_BYTES[spec.state_dtype]
    recover = spec.speculative.present and spec.speculative.value.recover_ssm_enabled
    # RecoverSSM verify can explicitly request raw beta on a Kimi caller.
    kimi_abi = abi.implementation_id == "kda_recurrent_fp32_preprocessed_beta"
    caller = "kimi" if kimi_abi else p.caller_variant
    sigmoid, beta_dtype = (p.use_beta_sigmoid, p.beta_dtype) if recover else beta_contract(
        caller, dtype, use_sigmoid=p.use_beta_sigmoid, beta_dtype=p.beta_dtype,
    )
    beta_count = rows if (p.is_beta_headwise or p.caller_variant != "generic"
                          or abi.implementation_id.startswith("kda_recurrent_")) else rows * v
    gate_read, gate_ops = gate_work(p, rows, tasks)
    normalize = p.use_qk_l2norm_in_kernel or "kda_in_kernel_l2norm" in abi.active_feature_flags
    qkv = tokens * (2 * p.key_heads * k + p.heads * v) * elem
    read = qkv + rows * k * ELEMENT_BYTES[p.gate_dtype] + gate_read + beta_count * ELEMENT_BYTES[beta_dtype]
    read += _state_reads(spec, p) * p.heads * state
    # RecoverSSM records the FP32 correction and the two activation-precision K/G rows.
    recover_rows = sum(q for q in spec.lengths if recover and q > 1) * p.heads
    recover_tasks = sum(recover and q > 1 for q in spec.lengths) * p.heads
    state_rows = rows - recover_rows if p.inplace_final_state else tasks - recover_tasks
    write = rows * v * elem + state_rows * state + recover_rows * (4 * v + 2 * k * elem)
    prep = rows * ((6 + 6 * normalize) * k + v) + gate_ops + 2 * beta_count * sigmoid
    yield "load_operands", work_terms(read=read)
    yield "prepare_vectors", work_terms(vector=prep)
    wy_lengths = tuple(length for length in spec.lengths if p.wy_cube_verify and 2 <= length <= _WY_MAX_TOKENS)
    wy_tokens = sum(wy_lengths) * p.heads
    direct_rows = rows - wy_tokens
    direct_tasks = tasks - len(wy_lengths) * p.heads
    yield "recurrent_update", work_terms(vector=direct_tasks * k * v + direct_rows * (_STATE_VECTOR_PASSES * k + 1) * v)
    if wy_lengths:
        pairs = sum(q * (q - 1) // 2 for q in wy_lengths) * p.heads
        squares = sum(q * q for q in wy_lengths) * p.heads
        cast = len(wy_lengths) * p.heads * k * v if state == 4 * k * v else 0
        yield "wy_prepare", work_terms(vector=cast + _WY_PAIR_OPS * (squares * k + pairs + wy_tokens * k) + wy_tokens * v)
        yield "wy_state_products", work_terms(
            cube=4 * wy_tokens * k * v, dtype=dtype,
            mte1=(2 * wy_tokens * k + 2 * len(wy_lengths) * p.heads * k * v) * elem,
            fixpipe=2 * wy_tokens * v * 4,
        )
        yield "wy_epilogue", work_terms(vector=_WY_PAIR_OPS * (squares + wy_tokens) * v)
    yield "publish", work_terms(write=write)


def _prepare(
    p: KdaParams, dtype: ComputePrecision, elem: int, rows: int, chunks: int, pairs: int,
) -> Iterator[tuple[str, ResourceWorkTerms]]:
    k, v = p.dk, p.dv
    gate_read, gate_ops = gate_work(p, rows, chunks)
    gate_bytes = rows * k * 4
    yield "gate_prefix", work_terms(read=rows * k * ELEMENT_BYTES[p.gate_dtype] + gate_read,
                               write=gate_bytes, vector=gate_ops + (rows - chunks) * k)
    # The triangular KKT and QK products share the materialized gate prefix.
    scores = pairs * 4
    operand_bytes = (2 * rows + 2 * pairs) * k * elem
    yield "causal_scores", work_terms(
        read=2 * rows * k * elem + gate_bytes, cube=4 * pairs * k,
        dtype=dtype, mte1=operand_bytes, fixpipe=2 * scores, write=2 * scores,
    )
    # Forward substitution performs a multiply/subtract for each strict predecessor.
    strict_pairs = pairs - rows
    yield "wy_factors", work_terms(read=scores + rows * (k + v) * elem + rows * ELEMENT_BYTES[p.beta_dtype],
                              write=rows * (k + v) * elem,
                              vector=2 * strict_pairs * (k + v) + rows * (k + v))


def _prefill(
    spec: RecurrentKernelSpec, p: KdaParams, dtype: ComputePrecision, elem: int,
) -> Iterator[tuple[str, ResourceWorkTerms]]:
    rows = sum(spec.lengths) * p.heads
    splits = tuple(divmod(length, p.chunk_size) for length in spec.lengths)
    full_chunks = sum(full for full, _ in splits)
    chunks = (full_chunks + sum(tail > 0 for _, tail in splits)) * p.heads
    pairs = (full_chunks * p.chunk_size * (p.chunk_size + 1) // 2
             + sum(tail * (tail + 1) // 2 for _, tail in splits)) * p.heads
    yield from _prepare(p, dtype, elem, rows, chunks, pairs)
    if spec.variant == "kda_prepare":
        return
    k, v = p.dk, p.dv
    state = k * v * ELEMENT_BYTES[spec.state_dtype]
    yield "load_state", work_terms(read=_state_reads(spec, p) * p.heads * state)
    yield "chunk_state_products", work_terms(
        read=rows * (2 * k + v) * elem,
        cube=4 * rows * k * v, dtype=dtype,
        mte1=(rows * (2 * k + v) + chunks * k * v) * elem,
        fixpipe=(rows * v + chunks * k * v) * 4,
    )
    yield "chunk_state_update", work_terms(vector=rows * v + chunks * (2 * k + 2 * k * v))
    yield "chunk_output", work_terms(
        read=4 * pairs + rows * (k + v) * elem, cube=2 * (rows * k + pairs) * v,
        dtype=dtype, mte1=(rows * (k + v) + chunks * k * v + pairs) * elem,
        fixpipe=rows * v * 4, write=rows * v * elem + sum(q > 0 for q in spec.lengths) * p.heads * state,
    )


def _stages(
    spec: RecurrentKernelSpec, p: KdaParams, dtype: ComputePrecision, abi: ResolvedAbiCapability,
) -> Iterator[tuple[str, ResourceWorkTerms]]:
    elem = ELEMENT_BYTES[dtype]
    if spec.variant == "kda_state_gather_scatter":
        state = p.heads * p.dk * p.dv * ELEMENT_BYTES[spec.state_dtype]
        yield "gather", work_terms(read=_state_reads(spec, p) * state)
        yield "scatter", work_terms(write=sum(q > 0 for q in spec.lengths) * state)
    elif spec.variant == "kda_recurrent_decode":
        yield from _decode(spec, p, dtype, elem, abi)
    else:
        yield from _prefill(spec, p, dtype, elem)


@dataclass(frozen=True, slots=True)
class KdaLeaf:
    """Build a local KDA DAG from the resolved ABI and L0 recurrent spec."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        if (op.family != KDA_DESCRIPTOR.family_name
                or abi.implementation_id not in KDA_DESCRIPTOR.owned_implementation_ids):
            raise ValueError(f"leaf_descriptor_binding_mismatch:{op.occurrence_key}:{abi.implementation_id}")
        if not abi.active_feature_flags <= KDA_DESCRIPTOR.declared_feature_flags:
            raise ValueError(f"leaf_feature_ownership_mismatch:{op.occurrence_key}")
        if op.hccl_group.present:
            raise ValueError(f"kda_collectives_require_separate_occurrence:{op.occurrence_key}")
        if abi.implementation_id in _STANDALONE_KDA_IDS:

            return build_triton_kda_leaf(op, hw)
        if abi.implementation_id == "kda_chunk_fla":
            matches_abi = (abi.launch_path, abi.aclnn_symbol) == ("fla_npu", "fla_npu_stable::npu_chunk_kda_fwd")
        else:
            signature = lookup_abi_signature("RecurrentKda")
            matches_abi = (
                abi.launch_path != "triton" and signature is not None and abi.aclnn_symbol in signature.aliases
            )
        if not matches_abi:
            raise ValueError(f"kda_snapshot_abi_mismatch:{op.occurrence_key}:{abi.implementation_id}")


        arch = (hw.microarch.value if hw.microarch.present else None)
        if arch is None:
            raise ValueError("kda_requires_resolved_microarchitecture")
        spec = op.spec
        if spec.kind != "recurrent" or spec.variant not in _VARIANTS or not spec.kda.present:
            raise ValueError(f"kda_recurrent_spec_required:{op.occurrence_key}")
        p = spec.kda.value
        if min(p.heads, p.key_heads, p.dk, p.dv, p.chunk_size) <= 0 or p.heads % p.key_heads:
            raise ValueError(f"kda_invalid_head_geometry:{op.occurrence_key}")
        if any(q < 0 for q in spec.lengths):
            raise ValueError(f"kda_negative_sequence_length:{op.occurrence_key}")
        validate_snapshot(spec)
        if spec.variant == "kda_recurrent_decode":
            implementations: dict[str, str] = {
                KdaCallerAbi.PREPROCESSED_FP32: "kda_recurrent_fp32_preprocessed_beta",
                KdaCallerAbi.ACTIVATION_SIGMOID: "kda_recurrent_raw_beta",
            }
            expected = implementations.get(p.caller_variant)
            if expected is not None and abi.implementation_id != expected:
                raise ValueError(f"kda_snapshot_caller_abi_mismatch:{op.occurrence_key}:{abi.implementation_id}")
            step = (spec.speculative.value if spec.speculative.present else None)
            if step and step.recover_ssm_enabled and (
                step.step_role != "target_verify" or any(q > step.verify_width for q in spec.lengths)
            ):
                raise ValueError(f"kda_snapshot_verify_span_mismatch:{op.occurrence_key}")
        dtype = _ACTIVATION[spec.dtype]
        native_chunk = (
            abi.implementation_id == "kda_chunk_fla" and spec.variant == "kda_chunk_prefill" and dtype == "bf16"
            and p.dk == p.dv == _NATIVE_HEAD_DIM and p.chunk_size == _NATIVE_CHUNK
            and spec.state_dtype in {"fp32", "float32"} and any(spec.lengths)
        )
        overlap = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
        workspace = op.workspace_bytes
        waves: tuple[TileWaveSpec, ...] = ()
        # P03 contributes a setup for each distinct Cube-to-vector handoff.
        setup_ns_band = hw.primitive_band("P03_fixpipe", "setup_ns")
        setup_ns = setup_ns_band.value if setup_ns_band.found else None
        native_decode = (
            abi.implementation_id != "kda_chunk_fla" and spec.variant == "kda_recurrent_decode" and any(spec.lengths)
            and p.dk == _NATIVE_HEAD_DIM and p.dv in {_NATIVE_HEAD_DIM, 2 * _NATIVE_HEAD_DIM}
            and not (spec.speculative.present and spec.speculative.value.recover_ssm_enabled)
            and not (p.wy_cube_verify and any(2 <= q <= _WY_MAX_TOKENS for q in spec.lengths))
        )
        ub = 0
        recurrence_edges: tuple[SyncEdge, ...] = ()
        if native_decode:
            preprocessed = abi.implementation_id == "kda_recurrent_fp32_preprocessed_beta"
            native = replace(
                p, use_beta_sigmoid=not preprocessed,
                beta_dtype=DTypeCode.FP32 if preprocessed else parse_dtype_code(dtype),
                use_qk_l2norm_in_kernel=p.use_qk_l2norm_in_kernel or "kda_in_kernel_l2norm" in abi.active_feature_flags,
            )
            stages, recurrence_edges, ub = recurrent_schedule(op, spec, hw, overlap, native)
        elif native_chunk:
            stages, waves, workspace = native_chunk_stages(spec, p, hw, overlap)
            workspace = max(op.workspace_bytes, workspace)
            stages = tuple(replace(stage, stream_id=op.stream_id) for stage in stages)
        else:
            work = tuple(_stages(spec, p, dtype, abi)) if any(spec.lengths) else ()
            stages = tuple(
                LeafStageSpec(name, terms, latency_ms=(setup_ns or 0.0) * 1e-6 if terms.fixpipe_bytes else 0.0,
                              stream_id=op.stream_id, caps=recurrent_cube_caps(
                                  terms, hw, arch, len(overlap.aic_core_partition) or arch.aic_count,
                              ))
                for name, terms in work if terms != ResourceWorkTerms()
            )
        total = _sum_work((
            *((stage.work, 1) for stage in stages),
            *((stage.work, count) for wave in waves for stage, count in wave.stage_runs()),
        ))
        edges = recurrence_edges if native_decode else tuple(
            SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages)
        )
        misses = sum(a.miss_bytes for stage in stages for a in stage.hbm_accesses)
        memory = MemoryFootprintDelta(
            workspace_peak_bytes=workspace, ub_peak_bytes=ub, hbm_read_bytes=int(total.hbm_read_bytes),
            hbm_write_bytes=int(total.hbm_write_bytes), l2_miss_bytes=misses if native_decode else int(total.total_hbm_bytes),
        )
        cube = sum(n / (hw.native_cube_peak_tflops(d) * 1e6) for d, n in total.aic_flops)
        vector = total.vector_time_us(dict(hw.vector_peaks_tflops))
        read_us = total.hbm_read_bytes / (arch.hbm_read_gbps * 1000)
        write_us = total.hbm_write_bytes / (arch.hbm_write_gbps * 1000)
        hbm = hbm_service_time(read_us, write_us, arch.hbm_rw_alpha)
        compute = max(cube, vector, recurrent_pipe_time_us(total, arch))
        capture = op.capture_eligibility.value_or(CaptureEligibility(False, "eager", "device_kernel"))
        core_type: CoreType = "MIX" if cube and vector else "AIC" if cube else "AIV"
        floor_role = "mix" if core_type == "MIX" else "cube" if core_type == "AIC" else "vector"
        floor_ms = (
            next((ms for role, ms in reversed(arch.invocation_floors_ms) if role == floor_role), 0.0)
            if total != ResourceWorkTerms() else 0.0
        )
        floor = LowerBoundFloor(minimum_ms=floor_ms, provenance="hardware_invocation" if floor_ms > 0.0 else "none")
        launch_us = floor_ms * _US_PER_MS
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id,
            abi.aclnn_symbol, core_type, capture,
            TheoreticalLowerBound(compute, hbm, launch_us, l_star_us=max(compute, hbm, launch_us)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "periodic_waves" if waves else "dag", total, lineage,
            overlap, emitted_ports=op.output_ports, stages=stages, sync_edges=edges,
            tile_waves=waves, floor=floor, memory_delta=memory,
        )


KDA_DESCRIPTOR = LeafKernelDescriptor(
    "kda", frozenset({"recurrent", "vector_norm"}),
    frozenset({
        "kda_recurrent_raw_beta", "kda_recurrent_fp32_preprocessed_beta", "kda_chunk_fla",
    }) | _STANDALONE_KDA_IDS,
    KdaLeaf(),
    supports_periodic_waves=True,
    declared_feature_flags=frozenset({
        "kda_in_kernel_l2norm", "kda_pcp_head_sharding", "recurrent_decode_native_kernels",
    }),
    upstream_sources=(_CALLER_OPS_KIMI_KDA_PY.relative_path, _CALLER_OPS_TRITON_KDA_KDA_PY.relative_path),
)
