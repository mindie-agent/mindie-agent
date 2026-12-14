# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""GDN standalone, GDN decode-wave, and generic recurrent decode-wave helpers.

[Role] Provide typed GDN and recurrent decode-wave stage builders for ``recurrent.leaf``.
[Invariants] Preserve active owner waves, intra-core vStep tiling, and resource conservation.
[Timeouts & Locks] Pure in-memory calculations; no locks or I/O.
[Side-Effect Policy] Zero import side effects; returns immutable stage specs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import ceil
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    ExtendedPipeName,
    LeafStageSpec,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.leaf_specs import (
    GDN_DECODE_VECTOR_LANE_ALIGNMENT,
    RecurrentKernelSpec,
    gdn_decode_token_vector_ops,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import align_up, dtype_bytes

_FP32_RECORD_BYTES: Final = 4
_BF16_BYTES: Final = 2
_FLOPS_PER_MAC: Final = 2
_QK_INPUT_COUNT: Final = 2
_GDN_HUPDATE_K_SLICE: Final = 64
_GDN_HUPDATE_K_SLICES: Final = 2
_GDN_PREFIX_STATE_READS: Final = 6
_GDN_PREFIX_STATE_WRITES: Final = 4
_MX_GROUP_ELEMENTS: Final = 32
_GDN_MAX_MTP_ROWS: Final = 8
_GDN_VSTEP_ALIGNMENT: Final = 8
_GDN_ARCH22_UB_RESERVE_BYTES: Final = 128
_GDN_ARCH22_QK_BYTES_PER_ROW: Final = 12
_GDN_ARCH22_V_BYTES_PER_ROW: Final = 6
_GDN_ARCH22_GATE_BETA_BYTES_PER_ROW: Final = 10
_GDN_ARCH22_V_SCRATCH_BYTES: Final = 12
_GDN_ARCH35_STATE_TILE_ELEMENTS: Final = 8192
_GDN_ARCH35_VSTEP_LIMIT: Final = 256
_GDN_ARCH35_STATE_QUEUE_COUNT: Final = 3
_GDN_ARCH35_SCRATCH_UB_BYTES: Final = (2 * 32 + 5 * 16 + 2) * 1024
_GDN_ARCH22_COMPUTE_BARRIERS: Final = 11
_GDN_ARCH35_COMPUTE_BARRIERS: Final = 8
_MS_PER_S: Final = 1000
_NS_PER_MS: Final = 1_000_000
_NS_PER_S: Final = 1_000_000_000

GDN_STANDALONE_IMPLEMENTATIONS: Final[frozenset[str]] = frozenset({
    "gdn_recurrent_output",
    "pcp_gdn_hupdate",
    "pcp_gdn_prefix_scan",
})
_GDN_CUBE_PRECISION: Final[Mapping[str, ComputePrecision]] = MappingProxyType({
    "fp16": "fp16",
    "float16": "fp16",
    "bf16": "bf16",
    "bfloat16": "bf16",
})


def supply_bytes(elements: int, dtype: str) -> int:
    """Packed MX storage includes the scale byte of each whole 32-element block."""
    if dtype in {"mxfp4", "mx_fp4", "mxfp4_e2m1", "mxfp8", "mx_fp8", "mxfp8_e4m3"}:
        return ceil(elements / _MX_GROUP_ELEMENTS) * round(_MX_GROUP_ELEMENTS * dtype_bytes(dtype))
    if dtype == "w8a8":
        dtype = "int8"
    return ceil(elements * dtype_bytes(dtype))


def copy_work(read: float, write: float) -> ResourceWorkTerms:
    """Build MTE2/MTE3 + HBM resource work for a pure vector-side DMA transfer."""
    return ResourceWorkTerms(
        mte2_aiv_bytes=read,
        mte3_bytes=write,
        hbm_read_bytes=read,
        hbm_write_bytes=write,
    )


def copy_stage(name: str, work: ResourceWorkTerms, pipe: PipeName, owners: tuple[int, ...]) -> LeafStageSpec:
    """Build a single-pipe placed copy stage."""
    return LeafStageSpec(name, work, placement=(PipePlacement(pipe, owners),))


def active_rows(spec: RecurrentKernelSpec, initial: bool) -> tuple[tuple[int, bool], ...]:
    """Filter live positive-length sequence rows and pair each with its warm-state flag."""
    slots = tuple((i.value if i.present else None) for i in spec.cache_indices) or (None,) * len(spec.lengths)
    initialized = spec.has_initial_state or (initial,) * len(spec.lengths)
    return tuple(
        (n, w)
        for n, s, w in zip(spec.lengths, slots, initialized, strict=True)
        if n > 0 and (s is None or s >= 0)
    )


def gdn_standalone_work(op: PhysicalKernelOp, spec: RecurrentKernelSpec, implementation: str) -> ResourceWorkTerms:
    """Derive standalone GDN/PCP recurrence work strictly from typed RecurrentKernelSpec and ports."""
    if not spec.gdn.present:
        raise ValueError("gdn_kernel_requires_gdn_params")
    g, lengths = spec.gdn.value, spec.lengths
    rows, chunk = sum(lengths), g.chunk_size
    chunks = sum(ceil(q / chunk) for q in lengths)
    if implementation == "pcp_gdn_hupdate":
        phi_bytes = len(lengths) * g.hv * g.dk * g.dk * _FP32_RECORD_BYTES
        kt, ks = _GDN_HUPDATE_K_SLICE, _GDN_HUPDATE_K_SLICES
        pairs = chunks * g.hv * (ks * kt) ** 2
        act_flops, fp32_flops = _FLOPS_PER_MAC * pairs * chunk, _FLOPS_PER_MAC * pairs * ks * kt
        vec_ops = chunks * g.hv * (chunk * (_QK_INPUT_COUNT + ks * kt) + (_QK_INPUT_COUNT * ks * ks + ks) * kt * kt)
        read = g.hv * (
            chunks * g.dk * g.dk * _FP32_RECORD_BYTES
            + rows * (_QK_INPUT_COUNT * g.dk * _BF16_BYTES + _FP32_RECORD_BYTES)
        )
        write = phi_bytes + chunks * g.hv * g.dk * g.dk * _FP32_RECORD_BYTES
        aic: tuple[tuple[ComputePrecision, float], ...] = (
            (("bf16", float(act_flops)), ("fp32", float(fp32_flops))) if chunks else ()
        )
    elif implementation == "pcp_gdn_prefix_scan":
        out_s = (
            op.output_ports[0].logical_shape if op.output_ports and op.output_ports[0].logical_shape
            else op.outputs[0].logical_shape if op.outputs and op.outputs[0].logical_shape else ()
        )
        in_s = (
            op.input_ports[0].logical_shape if op.input_ports and op.input_ports[0].logical_shape
            else op.inputs[0].logical_shape if op.inputs and op.inputs[0].logical_shape else ()
        )
        if not (out_s or in_s):
            raise ValueError("pcp_gdn_prefix_scan_requires_peer_port_shape")
        peers = out_s[0] if out_s else max(0, in_s[0] - 1)
        phi_bytes = len(lengths) * g.hv * g.dk * g.dk * _FP32_RECORD_BYTES
        state_bytes = len(lengths) * g.hv * g.dk * g.dv * _FP32_RECORD_BYTES
        work = peers * len(lengths) * g.hv * g.dk * g.dv
        aic = (("fp32", float(_FLOPS_PER_MAC * work * g.dk)),) if work else ()
        vec_ops = _QK_INPUT_COUNT * work
        read = (1 + peers * _GDN_PREFIX_STATE_READS) * state_bytes + peers * phi_bytes
        write = (1 + peers * _GDN_PREFIX_STATE_WRITES) * state_bytes
    else:
        state_elems = g.hv * g.dk * g.dv
        state_bytes = round(state_elems * dtype_bytes(spec.state_dtype))
        pairs = sum((q // chunk) * chunk * chunk + (q % chunk) ** 2 for q in lengths)
        flops = _FLOPS_PER_MAC * (rows * state_elems + pairs * g.hv * (g.dk + g.dv))
        if spec.dtype not in _GDN_CUBE_PRECISION:
            raise ValueError(f"unsupported_gdn_standalone_dtype:{spec.dtype}")
        precision = _GDN_CUBE_PRECISION[spec.dtype]
        aic = ((precision, float(flops)),) if flops else ()
        vec_ops = pairs * g.hv
        read = chunks * state_bytes + rows * (_QK_INPUT_COUNT * g.dk + g.dv) * g.hv * _BF16_BYTES
        write = rows * g.hv * g.dv * _BF16_BYTES
    return ResourceWorkTerms(
        aic_flops=aic,
        aiv_ops_by_dtype=(("fp32", float(vec_ops)),) if vec_ops else (),
        mte2_aiv_bytes=float(read),
        mte3_bytes=float(write),
        hbm_read_bytes=float(read),
        hbm_write_bytes=float(write),
    )


def _gdn_decode_tile(dk: int, dv: int, heads: int, state_item: int, hw: ResolvedHardwareEnv) -> tuple[int, int]:
    """Compute intra-core serial vStep and UB footprint matching CANN RecurrentGatedDeltaRule."""
    arch = hw.microarch.value
    a_dk = align_up(dk, GDN_DECODE_VECTOR_LANE_ALIGNMENT)
    a_dv = align_up(dv, GDN_DECODE_VECTOR_LANE_ALIGNMENT)
    if hw.soc_arch == "A5":
        v_step = _GDN_ARCH35_STATE_TILE_ELEMENTS // a_dk
        if v_step > _GDN_ARCH35_VSTEP_LIMIT:
            v_step = _GDN_ARCH35_VSTEP_LIMIT - 1
        v_step = (v_step // GDN_DECODE_VECTOR_LANE_ALIGNMENT) * GDN_DECODE_VECTOR_LANE_ALIGNMENT
        if v_step < GDN_DECODE_VECTOR_LANE_ALIGNMENT:
            raise ValueError("gdn_decode_ub_capacity")
        ub_peak = (
            _GDN_ARCH35_STATE_QUEUE_COUNT * _GDN_ARCH35_STATE_TILE_ELEMENTS * state_item
            + _GDN_ARCH35_SCRATCH_UB_BYTES
        )
        if ub_peak > arch.ub_bytes:
            raise ValueError("gdn_decode_ub_capacity")
        return min(v_step, a_dv), ub_peak
    a_nv = align_up(heads, GDN_DECODE_VECTOR_LANE_ALIGNMENT)
    fixed = _GDN_ARCH22_UB_RESERVE_BYTES + _GDN_MAX_MTP_ROWS * (
        _GDN_ARCH22_QK_BYTES_PER_ROW * a_dk
        + _GDN_ARCH22_V_BYTES_PER_ROW * a_dv
        + _GDN_ARCH22_GATE_BETA_BYTES_PER_ROW * a_nv
    )
    coeff = (2 * state_item + 2 * _FP32_RECORD_BYTES) * a_dk + _GDN_ARCH22_V_SCRATCH_BYTES
    max_step = (arch.ub_bytes - fixed) // coeff // _GDN_VSTEP_ALIGNMENT * _GDN_VSTEP_ALIGNMENT
    if max_step < _GDN_VSTEP_ALIGNMENT:
        raise ValueError("gdn_decode_ub_capacity")
    passes = ceil(dv / max_step)
    v_step = align_up(ceil(dv / passes), _GDN_VSTEP_ALIGNMENT)
    return min(v_step, a_dv), arch.ub_bytes - _GDN_ARCH22_UB_RESERVE_BYTES


def gdn_decode_waves(
    spec: RecurrentKernelSpec, stage: LeafStageSpec, units: tuple[int, ...], hw: ResolvedHardwareEnv,
) -> tuple[tuple[LeafStageSpec, ...], int]:
    """Schedule RecurrentGatedDeltaRule with B*NV core cap, serial intra-core vStep, and measured primitives."""
    gdn = spec.gdn.value
    heads, dk, dv = gdn.hv, gdn.dk, gdn.dv
    rows = active_rows(spec, True)
    if not rows:
        return (), 0
    arch = hw.microarch.value
    arch35 = hw.soc_arch == "A5"
    state_item = supply_bytes(1, spec.state_dtype)
    act_item = supply_bytes(1, spec.dtype)
    gate_item = supply_bytes(1, gdn.gate_dtype)
    beta_item = supply_bytes(1, gdn.beta_dtype)
    v_step, ub_peak = _gdn_decode_tile(dk, dv, heads, state_item, hw)
    a_dk = align_up(dk, GDN_DECODE_VECTOR_LANE_ALIGNMENT)
    a_dv = align_up(dv, GDN_DECODE_VECTOR_LANE_ALIGNMENT)

    load_band = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core")
    store_band = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
    alu_band = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
    sfu_band = hw.primitive_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
    reduce_band = hw.primitive_band("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv")
    cast_band = hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv")
    flag_in_ms = hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0.0) / _NS_PER_MS
    flag_out_ms = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0.0) / _NS_PER_MS
    barrier_band = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns")
    barrier_ns = barrier_band.value if barrier_band.found else (_NS_PER_S / arch.clock_hz if arch.clock_hz else 0.0)
    barrier_ms = barrier_ns / _NS_PER_MS
    compute_barriers = _GDN_ARCH35_COMPUTE_BARRIERS if arch35 else _GDN_ARCH22_COMPUTE_BARRIERS
    register_pipes = frozenset(pipe for pipe, _ in arch.pipe_rates_per_s)

    def dma_stage(
        name: str, amount: int, direction: Literal["read", "write"], owners: tuple[int, ...],
        *, gather_row_bytes: int = 0,
    ) -> LeafStageSpec:
        reading = direction == "read"
        pipe: PipeName = "mte2_aiv" if reading else "mte3"
        band = load_band if reading else store_band
        caps: tuple[PipeCapTerm, ...] = (PipeCapTerm(pipe, band.value * len(owners) / _MS_PER_S),) if band.found else ()
        if gather_row_bytes:
            gather = hw.gather_cold_bw(gather_row_bytes)
            if gather.found:
                caps += (PipeCapTerm("hbm_r", gather.value / _MS_PER_S),)
        work = copy_work(amount, 0) if reading else copy_work(0, amount)
        return replace(
            copy_stage(name, work, pipe, owners),
            caps=caps,
            latency_ms=flag_in_ms if reading else flag_out_ms,
        )

    def ub_copy_stage(name: str, read_bytes: int, write_bytes: int, owners: tuple[int, ...]) -> LeafStageSpec | None:
        if not arch35:
            return None
        raw_terms: tuple[tuple[ExtendedPipeName, int], ...] = (
            ("ub_read_bytes", read_bytes),
            ("ub_write_bytes", write_bytes),
        )
        terms = tuple(
            PipeWorkTerm(pipe, amount, "bytes")
            for pipe, amount in raw_terms
            if amount and pipe in register_pipes
        )
        if not terms:
            return None
        caps = tuple(
            PipeCapTerm(term.pipe, arch.chip_pipe_rate(term.pipe, active_units=Slot.of(len(owners))) / _MS_PER_S)
            for term in terms
        )
        placement = tuple(PipePlacement(term.pipe, owners) for term in terms)
        return LeafStageSpec(name, ResourceWorkTerms(extended=terms), caps=caps, placement=placement)

    def compute_stage(
        name: str, ops: int, reduction: int, special: int, casts: int, owners: tuple[int, ...],
    ) -> LeafStageSpec:
        alu = max(0, ops - reduction - special - casts)
        breakdown = (
            (alu, alu_band.value_or(0.0)),
            (reduction, reduce_band.value_or(0.0)),
            (special, sfu_band.value_or(0.0)),
            (casts, cast_band.value_or(0.0) / _FP32_RECORD_BYTES),
        )
        caps: tuple[PipeCapTerm, ...] = ()
        if ops and all(rate > 0.0 for count, rate in breakdown if count):
            seconds = sum(count / rate for count, rate in breakdown if count)
            caps = (PipeCapTerm("aiv", len(owners) * ops / (seconds * _MS_PER_S)),)
        return LeafStageSpec(
            name,
            ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)),
            latency_ms=compute_barriers * barrier_ms,
            caps=caps,
            placement=(PipePlacement("aiv", owners),),
        )

    stages: list[LeafStageSpec] = []
    seen_core_batch: set[tuple[int, int]] = set()
    aiv_count = len(units)
    total_tasks = len(rows) * heads
    remaining_preprocess = spec.gdn_decode_preprocess_work()
    remaining_head_tokens = heads * sum(length for length, _ in rows)
    base_tile_overhead = gdn_decode_token_vector_ops(a_dk, a_dv, 0)

    for start in range(0, total_tasks, aiv_count):
        no = start // aiv_count
        wave_tasks = tuple(
            (task // heads, rows[task // heads][0])
            for task in range(start, min(start + aiv_count, total_tasks))
        )
        # ERR-4: active_aiv = min(aiv_count, B * NV); never split v_tiles across cores.
        owners = units[:len(wave_tasks)]
        wave_tokens = sum(seq_len for _, seq_len in wave_tasks)
        if not arch35:
            # Arch22 CopyInGamaBeta loads the full NV width once per (AIV, batch),
            # amplifying gamma+beta traffic by NV when heads spread across cores.
            gb_owners: list[int] = []
            gb_bytes = 0
            for owner, (batch_i, seq_len) in zip(owners, wave_tasks, strict=True):
                if (owner, batch_i) not in seen_core_batch:
                    seen_core_batch.add((owner, batch_i))
                    gb_owners.append(owner)
                    gb_bytes += seq_len * heads * (gate_item + beta_item)
            if gb_owners and gb_bytes:
                stages.append(dma_stage(f"{stage.stage_id}.{no}.gama_beta_load", gb_bytes, "read", tuple(gb_owners)))
            qkv_bytes = wave_tokens * (_QK_INPUT_COUNT * dk + dv) * act_item
        else:
            qkv_bytes = wave_tokens * ((_QK_INPUT_COUNT * dk + dv) * act_item + gate_item + beta_item)
        stages.append(dma_stage(f"{stage.stage_id}.{no}.qkv_load", qkv_bytes, "read", owners))

        max_seq = max(seq_len for _, seq_len in wave_tasks)
        for v_idx, v_start in enumerate(range(0, dv, v_step)):
            tile_v = min(v_step, dv - v_start)
            tile_state_bytes = supply_bytes(dk * tile_v, spec.state_dtype)
            first_tile = v_idx == 0
            v_prefix = f"{stage.stage_id}.{no}.v{v_idx}"
            # State read is constant 1x per sequence (split across intra-core vStep tiles).
            stages.append(dma_stage(
                f"{v_prefix}.state_load", len(owners) * tile_state_bytes, "read", owners,
                gather_row_bytes=tile_state_bytes,
            ))
            ub_load = ub_copy_stage(
                f"{v_prefix}.state_ub_load",
                len(owners) * a_dk * tile_v * state_item,
                len(owners) * a_dk * tile_v * _FP32_RECORD_BYTES,
                owners,
            )
            if ub_load is not None:
                stages.append(ub_load)

            per_head_tile_ops = (
                gdn_decode_token_vector_ops(a_dk, a_dv, tile_v)
                - (0 if first_tile else base_tile_overhead)
            )
            for step_i in range(max_seq):
                active = tuple(owner for owner, (_, q) in zip(owners, wave_tasks, strict=True) if q > step_i)
                t_prefix = f"{v_prefix}.t{step_i}"
                preprocess = 0
                if first_tile and remaining_head_tokens > 0:
                    preprocess = remaining_preprocess * len(active) // remaining_head_tokens
                    remaining_preprocess -= preprocess
                    remaining_head_tokens -= len(active)
                ops = len(active) * per_head_tile_ops + preprocess
                reduction = len(active) * 2 * (a_dk - 1) * tile_v
                special = len(active) * (a_dk if arch35 else min(heads, a_dk)) if first_tile else 0
                casts = len(active) * (((_QK_INPUT_COUNT * a_dk + a_dv) if first_tile else 0) + tile_v)
                stages.append(compute_stage(f"{t_prefix}.compute", ops, reduction, special, casts, active))
                out_bytes = len(active) * supply_bytes(tile_v, spec.dtype)
                stages.append(dma_stage(f"{t_prefix}.output", out_bytes, "write", active))
                ub_store = ub_copy_stage(
                    f"{t_prefix}.state_ub_store",
                    len(active) * a_dk * tile_v * _FP32_RECORD_BYTES,
                    len(active) * a_dk * tile_v * state_item,
                    active,
                )
                if ub_store is not None:
                    stages.append(ub_store)
                # State write is constant T_q x per sequence (unconditional per token).
                stages.append(dma_stage(f"{t_prefix}.state_store", len(active) * tile_state_bytes, "write", active))
    return tuple(stages), ub_peak


def decode_waves(
    spec: RecurrentKernelSpec, stage: LeafStageSpec, units: tuple[int, ...], hw: ResolvedHardwareEnv,
    *, records: bool = False,
) -> tuple[LeafStageSpec, ...]:
    """Place one head task per AIV and retain each ragged cohort's service width."""
    replay = spec.variant == "recover_ssm_commit"
    if spec.gdn.present:
        heads, dk, dv = spec.gdn.value.hv, spec.gdn.value.dk, spec.gdn.value.dv
        warm, save = spec.gdn.value.use_initial_state, spec.gdn.value.output_final_state
    elif spec.kda.present:
        heads, dk, dv = spec.kda.value.heads, spec.kda.value.dk, spec.kda.value.dv
        warm, save = spec.kda.value.has_initial_state, spec.kda.value.inplace_final_state
    else:
        raise ValueError("recurrent_decode_geometry_missing")
    rows = active_rows(spec, warm or replay)
    if replay:
        rows = tuple((length, True) for length, _ in rows)
    head_tokens = heads * sum(length for length, _ in rows)
    state_per_head = supply_bytes(heads * dk * dv, spec.state_dtype) / heads
    input_state = heads * sum(initial for _, initial in rows) * state_per_head
    checkpoint_per_token = save and spec.speculative.present and not (records or replay)
    terminal_state = replay or (save and not records and not checkpoint_per_token)
    terminal_write = len(rows) * heads * state_per_head if terminal_state else 0
    input_per_token = (stage.work.hbm_read_bytes - input_state) / head_tokens
    kda_records = records and spec.kda.present
    terminal_output = supply_bytes(dv, spec.dtype) if kda_records else 0
    output_rows = head_tokens - len(rows) * heads if kda_records else head_tokens
    output_bytes = stage.work.hbm_write_bytes - terminal_write - len(rows) * heads * terminal_output
    output_per_token = output_bytes / output_rows if output_rows else 0
    # Replay scales the initial state once before applying the accepted prefix.
    replay_init_ops = 2 * dk * dv if replay else 0
    ops_per_token = (stage.work.total_aiv_ops - len(rows) * heads * replay_init_ops) / head_tokens
    arch22_kda = hw.soc_arch == "A3" and spec.variant == "kda_recurrent_decode" and spec.kda.present
    alu_rate = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(0.0) if arch22_kda else 0.0
    reduce_rate = hw.primitive_band("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv").value_or(0.0) if arch22_kda else 0.0
    load_rate = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core").value_or(0.0) if arch22_kda else 0.0
    store_rate = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv").value_or(0.0) if arch22_kda else 0.0

    def state_transfer(name: str, direction: Literal["read", "write"], owners: tuple[int, ...]) -> LeafStageSpec:
        amount = len(owners) * state_per_head
        reading = direction == "read"
        pipe: PipeName = "mte2_aiv" if reading else "mte3"
        rate = load_rate if reading else store_rate
        copy = copy_stage(name, copy_work(amount, 0) if reading else copy_work(0, amount), pipe, owners)
        return replace(copy, caps=(PipeCapTerm(pipe, rate / _MS_PER_S, "per_aiv"),)) if rate else copy

    stages: list[LeafStageSpec] = []
    aiv_count = len(units)
    for start in range(0, len(rows) * heads, aiv_count):
        no = start // aiv_count
        wave = tuple(rows[task // heads] for task in range(start, min(start + aiv_count, len(rows) * heads)))
        owners = units[:len(wave)]
        warm_owners = tuple(owner for owner, (_, initial) in zip(owners, wave, strict=True) if initial)
        if warm_owners:
            stages.append(state_transfer(f"{stage.stage_id}.{no}.state_load", "read", warm_owners))
        previous = 0
        for end in sorted({length for length, _ in wave}):
            active = tuple(owner for owner, (length, _) in zip(owners, wave, strict=True) if length > previous)
            tokens = (end - previous) * len(active)
            prefix = f"{stage.stage_id}.{no}.{previous}"
            stages.append(copy_stage(f"{prefix}.input", copy_work(tokens * input_per_token, 0), "mte2_aiv", active))
            ops = tokens * ops_per_token + (len(active) * replay_init_ops if previous == 0 else 0)
            caps: tuple[PipeCapTerm, ...] = ()
            if alu_rate > 0 and reduce_rate > 0:
                dot_reductions = 2 * tokens * dv * (dk - 1)
                service_s = (ops - dot_reductions) / alu_rate + dot_reductions / reduce_rate
                caps = (PipeCapTerm("aiv", ops * len(active) / (service_s * _MS_PER_S)),)
            stages.append(LeafStageSpec(
                f"{prefix}.update",
                ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)),
                caps=caps,
                placement=(PipePlacement("aiv", active),),
            ))
            final_rows = sum(length == end for length, _ in wave) if kda_records else 0
            output = (tokens - final_rows) * output_per_token + final_rows * terminal_output
            if output:
                stages.append(copy_stage(f"{prefix}.output", copy_work(0, output), "mte3", active))
            previous = end
        if terminal_state:
            stages.append(state_transfer(f"{stage.stage_id}.{no}.checkpoint", "write", owners))
    return tuple(stages)
