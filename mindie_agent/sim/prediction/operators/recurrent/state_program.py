# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Finite vector recurrence with persistent per-head state.

[Role] Execute decay, state dot, delta, rank-one update and output dot.
[Invariants] A token consumes the preceding token's updated state. State is
  loaded once per head wave; each speculative checkpoint is written.
  Dot products and rank-one updates use vector service in this recipe.
[Timeouts & Locks] A bounded pipeline window, no device or host I/O.
[Side-Effect Policy] Submits only to the shared virtual engine.
"""
from bisect import bisect_right
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil
from typing import Literal

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import CacheCommitKernelSpec, KdaCallerAbi, RecurrentKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.engine import Allocation
from mindie_agent.sim.prediction.ownership import read_role, unit_group
from mindie_agent.sim.prediction.program import KernelProgram, PipelineProgram, Stage
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="attention/recurrent_gated_delta_rule/op_kernel/arch35/recurrent_gated_delta_rule_arch35.h",
        source_sha256="5590f9a236f83660df7b216af2d535c4cb07a8ccd96fa07ebc6be3f78c9a03c2",
    ),
)

REPLAY_OPERAND_BYTES = int(dtype_bytes("fp32"))
DEFAULT_AIV_UB_BUDGET_BYTES = 192 * 1024
VECTOR_LANE_ALIGNMENT = 16


def _strip_storage_bytes(dk: int, v_cols: int, working_state_byte: int) -> int:
    return 2 * dk * v_cols * working_state_byte + (2 * dk + 2 * v_cols) * REPLAY_OPERAND_BYTES


def _resolve_value_strips(dk: int, dv: int, working_state_byte: int, ub_budget: int) -> tuple[int, ...]:
    """Tile ``dv`` into UB-resident strips bounded by ``ub_budget``."""
    if _strip_storage_bytes(dk, dv, working_state_byte) <= ub_budget:
        return (dv,)
    min_storage = _strip_storage_bytes(dk, 1, working_state_byte)
    if min_storage > ub_budget:
        raise ModelingError(f"recurrent_vector_ub_capacity_exceeded:{min_storage}:{ub_budget}")
    available = ub_budget - 2 * dk * REPLAY_OPERAND_BYTES
    per_col = 2 * dk * working_state_byte + 2 * REPLAY_OPERAND_BYTES
    raw_v = available // per_col
    v_step = (raw_v // VECTOR_LANE_ALIGNMENT) * VECTOR_LANE_ALIGNMENT if raw_v >= VECTOR_LANE_ALIGNMENT else raw_v
    v_step = max(1, min(dv, v_step))
    full, tail = divmod(dv, v_step)
    return (v_step,) * full + ((tail,) if tail else ())


@dataclass(frozen=True)
class RecurrentVector:
    state_pool: str = "ub"

    def lower(self, context):
        op, names = context.op, context.resource_names
        meta = dict(op.metadata)
        q, heads, dk, dv = (meta[key] for key in ("tokens", "heads", "dk", "dv"))
        sequences = tuple(sequence for sequence in
                           meta.get("sequence_tokens", (q,)) if sequence > 0)
        state_dtype = meta.get("state_dtype", "fp32")
        state_byte = dtype_bytes(state_dtype)
        if meta.get("state_element_bytes", state_byte) != state_byte:
            raise ValueError("recurrent_vector_state_element_bytes_mismatch")
        if not sequences:
            # A physical graph may allocate state rows with no active sequence.
            # The host grid remains; the source recurrence does no state work.
            return KernelProgram(())
        units = context.resource_units.get("vector", context.core_count)
        vector = names["vector"]
        operand_read = read_role(names, aiv=0)
        pool = context.pool_names.get(self.state_pool)
        # Ascend AIV upcasts BF16/FP16 state into FP32 (4B/elem) working UB
        # buffers alongside the state-dot temporary and vector inputs/delta.
        working_state_byte = max(REPLAY_OPERAND_BYTES, int(state_byte))
        if pool is not None:
            pool_cap = int(context.pool_capacities.get(self.state_pool, 0) or 0)
            if pool_cap > 0:
                ub_budget = pool_cap
            elif context.datapath is not None:
                ub_budget = int(context.datapath.usable_bytes(self.state_pool))
            else:
                ub_budget = DEFAULT_AIV_UB_BUDGET_BYTES
            strips = _resolve_value_strips(dk, dv, working_state_byte, ub_budget)
        else:
            strips = (dv,)
        waves, ends = [], [0]
        for wave_idx, start in enumerate(range(0, heads * len(sequences), units)):
            lengths = tuple(sequences[head // heads]
                            for head in range(start, min(start + units, heads * len(sequences))))
            for strip_idx, strip_v in enumerate(strips):
                waves.append((wave_idx, strip_idx, strip_v, lengths))
                ends.append(ends[-1] + max(lengths))
        per_head_state = dk * dv * state_byte
        steps = sum(sequences) * heads
        read_per_step = (op.mte2_bytes - len(sequences) * heads * per_head_state) / steps
        act_byte = dtype_bytes(op.dtype or "bf16")
        v_read_per_step = min(max(read_per_step, 0.0), dv * act_byte)
        shared_read_per_step = read_per_step - v_read_per_step
        write_per_step = op.mte3_bytes / steps

        def copies(label, amount, role, active, after):
            if role not in names:
                return [Stage(label, {names["hbm"]: amount}, after=after)]
            # Shared copy pipes retain each active AIV's work. A union of pipe
            # IDs would distribute a ragged wave equally and borrow idle share.
            loads = {}
            for owner in active:
                targets = unit_group(
                    owner, units, context.resource_units.get(role, context.core_count))
                for target in targets:
                    loads[target] = loads.get(target, 0) + 1 / len(targets)
            groups = {}
            for target, owners in loads.items():
                groups.setdefault(owners, []).append(target)
            return [Stage(
                f"{label}{index}",
                {names["hbm"]: amount * owners * len(targets) / len(active),
                 names[role]: amount * owners * len(targets) / len(active)},
                after=after, placement={names[role]: tuple(targets)})
                for index, (owners, targets) in enumerate(groups.items())]

        def tile(index):
            slot = bisect_right(ends, index) - 1
            wave_idx, strip_idx, strip_v, wave_lengths = waves[slot]
            token = index - ends[slot]
            active = tuple(unit for unit, length in enumerate(wave_lengths) if token < length)
            active_heads = len(active)
            strip_frac = strip_v / dv
            initial_state = active_heads * dk * strip_v * state_byte if token == 0 else 0
            # First strip loads shared Q/K/gate/beta operands before key_dot/query_dot;
            # subsequent strips stream only their dv-slice of V, conserving total MTE2 bytes.
            operand_read_per_head = (shared_read_per_step if strip_idx == 0 else 0.0) + v_read_per_step * strip_frac
            read = operand_read_per_head * active_heads + initial_state
            write = write_per_step * active_heads * strip_frac
            storage = _strip_storage_bytes(dk, strip_v, working_state_byte)
            alloc_name = f"state{wave_idx}" if len(strips) == 1 else f"state{wave_idx}_v{strip_idx}"
            allocations = (() if pool is None else
                           (Allocation(alloc_name, pool, storage,
                                       tuple(range(len(wave_lengths)))),))
            placement = {vector: active}
            counts = (
                ("decay", active_heads * dk * strip_v),
                ("key_dot", active_heads * strip_v * (2 * dk - 1)),
                ("delta", 2 * active_heads * strip_v),
                ("update", 2 * active_heads * dk * strip_v),
                ("query_dot", active_heads * strip_v * (2 * dk - 1)),
            )
            stages = [Stage("state", acquire=allocations if token == 0 else ())]
            loads = copies("load", read, operand_read, active, ("state",))
            stages.extend(loads)
            predecessors = tuple(stage.name for stage in loads)
            for name, work in counts:
                stages.append(Stage(name, {vector: work}, after=predecessors,
                                    placement=placement))
                predecessors = (name,)
            stores = copies("store", write, "mte3", active, ("query_dot",))
            stages.extend(stores)
            stages.append(Stage("checkpoint", after=tuple(stage.name for stage in stores),
                                free=allocations if index == ends[slot + 1] - 1 else ()))
            return stages

        return PipelineProgram(ends[-1], 1, tile, context.minimum_ms, context.setup_ms)


def _supply_bytes(elements: int, dtype: str) -> int:
    """Packed MX storage includes the scale byte of each whole 32-element block."""
    if dtype in {"mxfp4", "mx_fp4", "mxfp4_e2m1", "mxfp8", "mx_fp8", "mxfp8_e4m3"}:
        return ceil(elements / 32) * round(32 * dtype_bytes(dtype))
    return ceil(elements * dtype_bytes("int8" if dtype == "w8a8" else dtype))


def _copy(read: int, write: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(mte2_aiv_bytes=read, mte3_bytes=write,
                             hbm_read_bytes=read, hbm_write_bytes=write)


def _vector(ops: int, *, read: int = 0, write: int = 0) -> ResourceWorkTerms:
    return replace(_copy(read, write), aiv_ops_by_dtype=(("fp32", ops),) if ops else ())


def _cube(precision: ComputePrecision, flops: int, read: int, result: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(aic_flops=((precision, flops),), mte1_bytes=read,
                             mte2_aic_bytes=read, hbm_read_bytes=read,
                             fixpipe_bytes=result, hbm_write_bytes=result)


def _active_rows(spec: RecurrentKernelSpec, initial: bool) -> tuple[tuple[int, bool], ...]:
    slots = spec.cache_indices or (None,) * len(spec.lengths)
    initialized = spec.has_initial_state or (initial,) * len(spec.lengths)
    return tuple((length, warm) for length, slot, warm in zip(spec.lengths, slots, initialized, strict=True)
                 if length > 0 and (slot is None or slot >= 0))


def _state_copy(spec: CacheCommitKernelSpec) -> tuple[LeafStageSpec, ...]:
    if spec.variant != "ssm_state_commit":
        raise ValueError(f"recurrent_cache_commit_variant:{spec.variant}")
    contract = spec.speculative
    if contract is None or not contract.mrv2_aligned_ssm_copy or not spec.slot_count:
        return ()
    # The post-accept caller resolves the block crossing and supplies the selected
    # row size, including the surviving convolution history if it shares this copy.
    size = spec.slot_count * spec.row_bytes
    return (LeafStageSpec("aligned_state_copy", _copy(size, size)),)


def _decode(spec: RecurrentKernelSpec, *, records: bool = False) -> tuple[LeafStageSpec, ...]:
    gdn, kda = spec.gdn, spec.kda
    if gdn is not None:
        heads, dk, dv = gdn.hv, gdn.dk, gdn.dv
        key_heads, query_heads = gdn.hk, gdn.hq
        warm, save = gdn.use_initial_state, gdn.output_final_state
        gate, beta = gdn.gate_dtype, gdn.beta_dtype
        gate_width = 1
    elif kda is not None:
        heads, dk, dv = kda.heads, kda.dk, kda.dv
        key_heads = query_heads = kda.key_heads
        warm, save = kda.has_initial_state, kda.inplace_final_state
        gate, beta = kda.gate_dtype, kda.beta_dtype
        gate_width = dk
    else:
        raise ValueError("recurrent_decode_geometry_missing")
    rows = _active_rows(spec, warm)
    tokens = sum(length for length, _ in rows)
    if not tokens:
        return ()
    state_elements = heads * dk * dv
    state_bytes = _supply_bytes(state_elements, spec.state_dtype)
    read = _supply_bytes(tokens * ((key_heads + query_heads) * dk + heads * dv), spec.dtype)
    read += _supply_bytes(tokens * heads * gate_width, gate) + _supply_bytes(tokens * heads, beta)
    read += sum(is_warm for _, is_warm in rows) * state_bytes
    write = _supply_bytes(tokens * heads * dv, spec.dtype)
    parameters = spec.recover_ssm
    if records and parameters is not None:
        if len(rows) > parameters.max_num_seqs:
            raise ValueError("recover_ssm_verify_exceeds_record_capacity")
        per_token = parameters.record_bytes_per_token or heads * (
            4 * (dk + dv + 1) if gdn is not None else
            4 * dv + _supply_bytes(2 * dk, parameters.kg_dtype)
        )
        write += tokens * per_token
        write += len(rows) * state_bytes
    elif save:
        # The ordinary speculative kernel publishes one state slot per verified
        # token. Non-speculative decode publishes one terminal state per request.
        write += (tokens if spec.speculative is not None else len(rows)) * state_bytes
    norm_ops = 5 * tokens * (key_heads + query_heads) * dk if kda and kda.use_qk_l2norm_in_kernel else 0
    # State decay, K dot, rank-one correction, then Q dot. The two dots and
    # rank-one update each issue a multiply-add per state element.
    ops = tokens * (7 * state_elements + 2 * heads * dv) + norm_ops
    return (LeafStageSpec("verify_records" if records else "recurrent_update", _vector(ops, read=read, write=write)),)


def _recover_commit(spec: RecurrentKernelSpec) -> tuple[LeafStageSpec, ...]:
    parameters, contract = spec.recover_ssm, spec.speculative
    if parameters is None or contract is None:
        raise ValueError("recover_ssm_commit_linkage_missing")
    if not contract.recover_ssm_enabled:
        return ()
    gdn, kda = spec.gdn, spec.kda
    if gdn is not None:
        heads, dk, dv = gdn.hv, gdn.dk, gdn.dv
        per_head = 4 * (dk + dv + 1)
        key_ops = 2
    elif kda is not None:
        heads, dk, dv = kda.heads, kda.dk, kda.dv
        per_head = 4 * dv + _supply_bytes(2 * dk, parameters.kg_dtype)
        key_ops = 9
    else:
        raise ValueError("recover_ssm_commit_geometry_missing")
    rows = _active_rows(spec, True)
    if len(rows) > parameters.max_num_seqs:
        raise ValueError("recover_ssm_commit_exceeds_record_capacity")
    # Each length is the accepted prefix for the corresponding live row.
    tokens = sum(length for length, _ in rows)
    if not tokens:
        return ()
    elements = heads * dk * dv
    size = len(rows) * _supply_bytes(elements, spec.state_dtype)
    records = tokens * (parameters.record_bytes_per_token or heads * per_head)
    ops = 2 * (tokens + len(rows)) * elements + tokens * heads * dk * key_ops
    return (LeafStageSpec("replay_accepted_prefix", _vector(ops, read=size + records, write=size)),)


def _prefill(spec: RecurrentKernelSpec, abi: str, hw: ResolvedHardwareEnv, rank: int) -> tuple[LeafStageSpec, ...]:
    gdn, kda = spec.gdn, spec.kda
    if gdn is not None:
        heads, key_heads, query_heads, dk, dv = gdn.hv, gdn.hk, gdn.hq, gdn.dk, gdn.dv
        warm, save = gdn.use_initial_state, gdn.output_final_state
        bt = gdn.bt
    elif kda is not None:
        heads, key_heads, query_heads, dk, dv = kda.heads, kda.key_heads, kda.key_heads, kda.dk, kda.dv
        warm, save = kda.has_initial_state, True
        bt = kda.chunk_size
    else:
        raise ValueError("recurrent_prefill_geometry_missing")
    rows = _active_rows(spec, warm)
    tokens = sum(length for length, _ in rows)
    if not tokens:
        return ()
    chunks = sum(ceil(length / bt) for length, _ in rows)
    dtype = spec.dtype
    # The recurrent dot consumes FP16/BF16 working operands even when the
    # activation arrives through a packed or quantized input port.
    precision: ComputePrecision = "fp16" if dtype in {"fp16", "float16"} else "bf16"
    keys = tokens * (key_heads + query_heads) * dk
    values = tokens * heads * dv
    state_size = _supply_bytes(heads * dk * dv, spec.state_dtype)
    initial_size = sum(is_warm for _, is_warm in rows) * state_size
    final_size = len(rows) * state_size if save else 0
    stages = []
    if gdn is not None and gdn.qkvz_ba_reshape:
        packed = _supply_bytes(keys + 2 * values + 2 * tokens * heads, dtype)
        stages.append(LeafStageSpec("qkvz_ba_split_reshape", _copy(packed, packed)))
    external_norm = abi == "gdn_prefill_fla_chunk64_external_qk_kv"
    if external_norm:
        qk_bytes = _supply_bytes(keys, dtype)
        stages.append(LeafStageSpec("external_qk_l2norm", _vector(5 * keys, read=qk_bytes, write=qk_bytes)))
        if initial_size:
            stages.append(LeafStageSpec("initial_kv_state_transpose", _copy(initial_size, initial_size)))
    if kda is not None and kda.caller_variant == KdaCallerAbi.PREPROCESSED_FP32 and initial_size:
        stages.append(LeafStageSpec("gather_selected_rows", _copy(initial_size, initial_size)))
    if kda is not None and kda.use_qk_l2norm_in_kernel:
        stages.append(LeafStageSpec("in_kernel_qk_l2norm", _vector(5 * keys)))
    # M and N are both BT on the issued dot, including a ragged final tile.
    # The GM mask stores only valid rows, with BT FP32 columns per row.
    products = 2 if kda is not None else 1
    issued_pairs = chunks * bt * bt * heads
    score_bytes = 4 * products * tokens * bt * heads
    fixpipe_setup_ns = hw.primitive_band("P03_fixpipe", "setup_ns")
    stages.append(LeafStageSpec("chunk_scores", _cube(precision, 2 * products * issued_pairs * dk,
                                                      _supply_bytes(keys, dtype), score_bytes),
                                latency_ms=(fixpipe_setup_ns or 0.0) / 1e6))
    wy_elements = tokens * heads * (dk + dv)
    wy_bytes = _supply_bytes(wy_elements, precision)
    stages.append(LeafStageSpec("wy_transform", _cube(precision, 2 * issued_pairs * (dk + dv),
                                                       score_bytes + _supply_bytes(wy_elements, dtype), wy_bytes)))
    stages.append(LeafStageSpec("chunk_state_update", _vector(tokens * heads * dk * dv,
                                                               read=initial_size + wy_bytes, write=final_size)))
    out_bytes = _supply_bytes(values, dtype)
    output_inputs = wy_bytes + score_bytes
    arch = hw.microarch
    # The WY and score producers precede this read. Bound the complete working
    # set conservatively before granting intra-invocation L2 residency.
    footprint = out_bytes + output_inputs + sum(stage.work.total_hbm_bytes for stage in stages)
    if (arch is not None and any(pipe == "l2" and rate > 0 for pipe, rate in arch.pipe_rates_per_s)
            and footprint <= arch.l2_bytes * arch.l2_effective_fraction):
        access = DirectionalHbmAccess(
            rank, "read", output_inputs, output_inputs, output_inputs, 0,
            arch.l2_sector_bytes, 0, "mte2_aic",
        )
        stages.append(LeafStageSpec("reload_chunk_intermediates", hbm_accesses=(access,)))
        output_work = replace(_cube(precision, 2 * issued_pairs * dv, 0, out_bytes), mte1_bytes=output_inputs)
    else:
        output_work = _cube(precision, 2 * issued_pairs * dv, output_inputs, out_bytes)
    stages.append(LeafStageSpec("chunk_output", output_work))
    if external_norm and final_size:
        stages.append(LeafStageSpec("final_kv_state_transpose", _copy(final_size, final_size)))
    if kda is not None and kda.caller_variant == KdaCallerAbi.PREPROCESSED_FP32 and final_size:
        stages.append(LeafStageSpec("scatter_selected_rows", _copy(final_size, final_size)))
    return tuple(stages)


def _sum_work(stages: tuple[LeafStageSpec, ...]) -> ResourceWorkTerms:
    work = tuple(stage.work for stage in stages)
    l2_hits = sum(access.hit_bytes for stage in stages for access in stage.hbm_accesses)
    return ResourceWorkTerms(
        aic_flops=tuple(term for w in work for term in w.aic_flops),
        aiv_ops_by_dtype=tuple(term for w in work for term in w.aiv_ops_by_dtype),
        mte1_bytes=sum(w.mte1_bytes for w in work),
        mte2_aic_bytes=sum(w.mte2_aic_bytes for w in work) + l2_hits,
        mte2_aiv_bytes=sum(w.mte2_aiv_bytes for w in work),
        mte3_bytes=sum(w.mte3_bytes for w in work),
        fixpipe_bytes=sum(w.fixpipe_bytes for w in work),
        hbm_read_bytes=sum(w.hbm_read_bytes for w in work),
        hbm_write_bytes=sum(w.hbm_write_bytes for w in work),
        hccl_bytes=sum(w.hccl_bytes for w in work),
        l2_bytes=l2_hits,
    )


@dataclass(frozen=True, slots=True)
class RecurrentLeaf:
    """Execute recurrence and state commits from the sealed physical occurrence."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        spec, abi = op.spec, op.abi_binding
        match spec:
            case CacheCommitKernelSpec():
                stages = _state_copy(spec)
            case RecurrentKernelSpec(variant="recover_ssm_commit"):
                stages = _recover_commit(spec)
            case RecurrentKernelSpec(variant="recover_ssm_verify"):
                if spec.recover_ssm is None or spec.speculative is None:
                    raise ValueError("recover_ssm_verify_linkage_missing")
                stages = _decode(spec, records=spec.speculative.recover_ssm_enabled)
            case RecurrentKernelSpec(variant="gdn_decode" | "kda_recurrent_decode"):
                stages = _decode(spec)
            case RecurrentKernelSpec(variant="gdn_prefill_chunk32" | "gdn_prefill_chunk64" | "kda_chunk_prefill"):
                stages = _prefill(spec, abi.implementation_id, hw, op.occurrence_key[2])
            case _:
                raise ValueError(f"unsupported_recurrent_leaf_spec:{spec}")
        if op.declared_work.hccl_bytes:
            group = op.hccl_group
            if group is None or group.fabric_tier is None or op.occurrence_key[2] not in group.ranks:
                raise ValueError("recurrent_communication_requires_rank_and_fabric_tier")
            stages += (LeafStageSpec("state_exchange", ResourceWorkTerms(hccl_bytes=op.declared_work.hccl_bytes)),)
        stages = tuple(replace(stage, stream_id=op.stream_id) for stage in stages)
        work = _sum_work(stages)
        core = "HCCL" if work.hccl_bytes else "MIX" if work.aic_flops else "AIV"
        capture = op.capture_eligibility or CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode, "device_kernel",
        )
        arch = hw.microarch
        cube_cut = sum(amount / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, amount in work.aic_flops)
        vector_cut = work.vector_time_us(dict(hw.vector_peaks_tflops))
        fixpipe_rate = dict(arch.pipe_rates_per_s).get("fixpipe") if arch else None
        fixpipe_cut = work.fixpipe_bytes * 1e6 / fixpipe_rate if fixpipe_rate else 0.0
        compute_cut = max(cube_cut, vector_cut, fixpipe_cut)
        read_rate = arch.hbm_read_gbps if arch else hw.hbm_peak_gbps
        write_rate = arch.hbm_write_gbps if arch else hw.hbm_peak_gbps
        alpha = arch.hbm_rw_alpha if arch else 1.0
        hbm_r_us = work.hbm_read_bytes / (read_rate * 1000)
        hbm_w_us = work.hbm_write_bytes / (write_rate * 1000)
        hbm_cut = max(hbm_r_us + alpha * hbm_w_us, hbm_w_us + alpha * hbm_r_us)
        wire_cut = 0.0
        if work.hccl_bytes and op.hccl_group is not None and op.hccl_group.effective_rank_peak_gbps:
            wire_cut = work.hccl_bytes / (op.hccl_group.effective_rank_peak_gbps * 1000)
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            core, capture,
            TheoreticalLowerBound(compute_cut, hbm_cut, wire_cut, l_star_us=max(compute_cut, hbm_cut, wire_cut)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        edges = tuple(SyncEdge(left.stage_id, right.stage_id) for left, right in pairwise(stages))
        read, write = round(work.hbm_read_bytes), round(work.hbm_write_bytes)
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage,
            op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main"),
            emitted_ports=op.output_ports, stages=stages, sync_edges=edges,
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes,
                                              l2_hit_bytes=round(work.l2_bytes), l2_miss_bytes=read + write,
                                              hbm_read_bytes=read, hbm_write_bytes=write),
        )


RECURRENT_DESCRIPTOR = LeafKernelDescriptor(
    family_name="recurrent",
    supported_spec_kinds=frozenset({"recurrent", "cache_commit"}),
    owned_implementation_ids=frozenset({
        "recurrent_composite",
        "gdn_recoverssm_commit", "gdn_recoverssm_verify", "kda_recoverssm_commit", "kda_recoverssm_verify",
        "ssm_state_commit",
    }),
    kernel=RecurrentLeaf(),
    declared_feature_flags=frozenset(),
)
