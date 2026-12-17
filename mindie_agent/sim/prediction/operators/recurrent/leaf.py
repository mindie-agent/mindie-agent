# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Track A recurrent state physics with per-owner placement and explicit state transfers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil
from typing import Final, Literal, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import ResolvedHardwareEnv, StageRole
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    CoreType,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    GDN_DECODE_VECTOR_LANE_ALIGNMENT,
    KDA_NATIVE_DECODE_DIM,
    CacheCommitKernelSpec,
    KdaCallerAbi,
    RecurrentKernelSpec,
    RecurrentStateTransfer,
    VectorNormKernelSpec,
    gdn_decode_token_vector_ops,
)
from mindie_agent.sim.ir.op_enums import DeviceArch, OperandName, StepRole, TransferPipe
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.physical_plan import KernelVariant, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    DirectedPeerFlow,
    WireExchangeOptions,
    WireRoundTraffic,
    emit_wire_exchange_stages,
    resolve_fabric_route,
    resolve_hccl_executor,
)
from mindie_agent.sim.prediction.operators.triton import (
    RECURRENT_TRITON_KERNELS,
    TRITON_BUFFER_FEATURE_FLAGS,
    evaluate_triton_program,
    triton_program_for_op,
)
from mindie_agent.sim.schema.common import align_up
from mindie_agent.sim.schema.workload import RequestView

from .gdn_kernels import (
    GDN_STANDALONE_IMPLEMENTATIONS,
    active_rows,
    copy_stage,
    copy_work,
    decode_waves,
    gdn_commit_stages,
    gdn_decode_operands,
    gdn_decode_waves,
    gdn_standalone_work,
    gdn_verify_stages,
    supply_bytes,
)

_FP32_RECORD_BYTES: Final = 4
_GDN_STATE_PRODUCTS: Final = 2  # W @ H and K.T @ V_new
_QK_L2NORM_OPS_PER_ELEMENT: Final = 5
_RECURRENT_DECODE_OPS_PER_STATE_ELEMENT: Final = 7
_KDA_KEY_REPLAY_OPS_PER_ELEMENT: Final = 9

ASYNC_COMMIT_STREAM: Final = "recover_ssm_commit_aux"
COMMIT_INTENT_STAGE: Final = "commit_intent"
_RECURRENT_TRITON_IDS = frozenset(kernel.value for kernel in RECURRENT_TRITON_KERNELS)

KDA_RECOVER_SSM_VERIFY: Final = "_kda_recoverssm_verify_kernel"

def recover_ssm_enabled(fields: tuple[tuple[str, JsonValue], ...], *, declared: bool) -> bool:
    return declared


def async_recover_ssm_commit_enabled(fields: tuple[tuple[str, JsonValue], ...]) -> bool:
    keys = {"async_recover_ssm_commit", "wy_cube_speculative_verify"}
    for name, value in reversed(fields):
        if name in keys:
            if value:
                return True
            keys.remove(name)
    return False


class _HasRecurrentExecution(Protocol):
    @property
    def execution(self) -> OpExecutionContract: ...


def is_recover_ssm_intent(op: _HasRecurrentExecution) -> bool:
    """Identify a deferred commit awaiting the acceptance boundary."""
    return op.execution.recurrent.state_contract.text_or() == COMMIT_INTENT_STAGE

def is_recover_ssm_verify_view(view: RequestView) -> bool:
    return view.phase == "decode" and view.q_len > 1 and not view.padding


def _vector(ops: int, *, read: int = 0, write: int = 0) -> ResourceWorkTerms:
    return replace(copy_work(read, write), aiv_ops_by_dtype=(("fp32", ops),) if ops else ())


def _cube(precision: ComputePrecision, flops: int, read: int, result: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(aic_flops=((precision, flops),), mte1_bytes=read,
                             mte2_aic_bytes=read, hbm_read_bytes=read,
                             fixpipe_bytes=result, hbm_write_bytes=result)


def _state_copy_work(spec: CacheCommitKernelSpec) -> tuple[LeafStageSpec, ...]:
    if spec.variant != "ssm_state_commit":
        raise ValueError(f"recurrent_cache_commit_variant:{spec.variant}")
    contract = (spec.speculative.value if spec.speculative.present else None)
    if contract is None or not contract.mrv2_aligned_ssm_copy or not spec.slot_count:
        return ()
    # The post-accept caller resolves the block crossing and supplies the selected
    # row size, including the surviving convolution history if it shares this copy.
    size = spec.slot_count * spec.row_bytes
    return (LeafStageSpec("aligned_state_copy", copy_work(size, size)),)


def _decode(
    spec: RecurrentKernelSpec, *, records: bool = False, cached_kda_factors: bool = False,
) -> tuple[LeafStageSpec, ...]:
    gdn, kda = (spec.gdn.value if spec.gdn.present else None), (spec.kda.value if spec.kda.present else None)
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
    native_gdn_decode = gdn is not None and not records
    rows = active_rows(spec, True if native_gdn_decode else warm)
    tokens = sum(length for length, _ in rows)
    if not tokens:
        return ()
    state_elements = heads * dk * dv
    state_bytes = supply_bytes(state_elements, spec.state_dtype)
    read = supply_bytes(tokens * ((key_heads + query_heads) * dk + heads * dv), spec.dtype)
    read += supply_bytes(tokens * heads * gate_width, gate) + supply_bytes(tokens * heads, beta)
    read += (len(rows) if native_gdn_decode else sum(is_warm for _, is_warm in rows)) * state_bytes
    write = supply_bytes(tokens * heads * dv, spec.dtype)
    parameters = (spec.recover_ssm.value if spec.recover_ssm.present else None)
    if records and parameters is not None:
        if len(rows) > parameters.max_num_seqs:
            raise ValueError("recover_ssm_verify_exceeds_record_capacity")
        per_token = parameters.record_bytes_per_token or heads * (
            _FP32_RECORD_BYTES * (dk + dv + 1) if gdn is not None else
            _FP32_RECORD_BYTES * dv + supply_bytes(2 * dk, parameters.kg_dtype)
        )
        if cached_kda_factors:
            # The caller disables the raw gate store and keeps the raw key.
            # Decay and the normalized key occupy two additional BF16 rows.
            per_token += heads * (supply_bytes(2 * dk, "bf16") - supply_bytes(dk, parameters.kg_dtype))
        # recoverssm.py emits the final KDA token separately after the
        # query_len - 1 loop. Replay may consume the entire accepted prefix.
        write += tokens * per_token
    elif native_gdn_decode:
        # Native RecurrentGatedDeltaRule always loads initial state once per
        # sequence and writes updated state for every token regardless of
        # speculative metadata.
        write += tokens * state_bytes
    elif save:
        # The ordinary speculative kernel publishes one state slot per verified
        # token. Non-speculative decode publishes one terminal state per request.
        write += (tokens if spec.speculative.present else len(rows)) * state_bytes
    # State decay, K dot, rank-one correction, then Q dot. The two dots and
    # rank-one update each issue a multiply-add per state element.
    if kda is not None:
        ops = kda.reference_decode_work(tokens)
    elif native_gdn_decode:
        aligned_k = align_up(dk, GDN_DECODE_VECTOR_LANE_ALIGNMENT)
        aligned_v = align_up(dv, GDN_DECODE_VECTOR_LANE_ALIGNMENT)
        ops = tokens * heads * gdn_decode_token_vector_ops(aligned_k, aligned_v, dv) + spec.gdn_decode_preprocess_work()
    else:
        ops = (
            tokens * (_RECURRENT_DECODE_OPS_PER_STATE_ELEMENT * state_elements + 2 * heads * dv)
            + spec.gdn_decode_preprocess_work()
        )
    return (LeafStageSpec(
        "verify_records" if records else "recurrent_update", _vector(ops, read=read, write=write),
        stage_role=StageRole.RECURRENT_VERIFY if records else StageRole.RECURRENT_STEP,
    ),)


def _kda_recover_commit(spec: RecurrentKernelSpec, *, cached_kda_factors: bool) -> tuple[LeafStageSpec, ...]:
    parameters, contract = (spec.recover_ssm.value if spec.recover_ssm.present else None), (spec.speculative.value if spec.speculative.present else None)
    if parameters is None or contract is None:
        raise ValueError("recover_ssm_commit_linkage_missing")
    if not contract.recover_ssm_enabled:
        return ()
    if not spec.kda.present:
        raise ValueError("recover_ssm_commit_geometry_missing")
    kda = spec.kda.value
    heads, dk, dv = kda.heads, kda.dk, kda.dv
    per_head = _FP32_RECORD_BYTES * dv + supply_bytes(2 * dk, parameters.kg_dtype)
    record_bytes = parameters.record_bytes_per_token or heads * per_head
    lengths = tuple(length for length in spec.recover_commit_lengths() if length > 0)
    if len(lengths) > parameters.max_num_seqs:
        raise ValueError("recover_ssm_commit_exceeds_record_capacity")
    # Each length is the accepted prefix for the corresponding live row.
    tokens = sum(lengths)
    if not tokens:
        return ()
    elements = heads * dk * dv
    size = parameters.num_layers * len(lengths) * supply_bytes(elements, spec.state_dtype)
    records = parameters.num_layers * tokens * record_bytes
    # Cached KDA replay consumes normalized K and the precomputed decay.
    key_ops = 2 if cached_kda_factors else _KDA_KEY_REPLAY_OPS_PER_ELEMENT
    ops = spec.recover_commit_work() + parameters.num_layers * tokens * heads * dk * key_ops
    return (LeafStageSpec(
        "replay_accepted_prefix", _vector(ops, read=size + records, write=size), stage_role=StageRole.RECURRENT_STEP,
    ),)


def _prefill(spec: RecurrentKernelSpec, hw: ResolvedHardwareEnv, rank: int) -> tuple[LeafStageSpec, ...]:
    gdn, kda = (spec.gdn.value if spec.gdn.present else None), (spec.kda.value if spec.kda.present else None)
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
    rows = active_rows(spec, warm)
    tokens = sum(length for length, _ in rows)
    if not tokens:
        return ()
    chunks = sum(ceil(length / bt) for length, _ in rows)
    dtype = spec.dtype
    # The recurrent dot consumes FP16/BF16 working operands even when the
    # activation arrives through a packed or quantized input port.
    precision: ComputePrecision = "bf16"
    if dtype in {"fp16", "float16"}:
        precision = "fp16"
    keys = tokens * (key_heads + query_heads) * dk
    values = tokens * heads * dv
    state_size = supply_bytes(heads * dk * dv, spec.state_dtype)
    initial_size = sum(is_warm for _, is_warm in rows) * state_size
    final_size = len(rows) * state_size if save else 0
    stages = []
    if gdn is not None and gdn.qkvz_ba_reshape:
        packed = supply_bytes(keys + 2 * values + 2 * tokens * heads, dtype)
        stages.append(LeafStageSpec("qkvz_ba_split_reshape", copy_work(packed, packed)))
    external_norm = spec.variant == KernelVariant.GDN_PREFILL_CHUNK64.value and hw.soc_arch in {DeviceArch.A2, DeviceArch.A3}
    if external_norm:
        qk_bytes = supply_bytes(keys, dtype)
        stages.append(LeafStageSpec("external_qk_l2norm", _vector(_QK_L2NORM_OPS_PER_ELEMENT * keys, read=qk_bytes, write=qk_bytes)))
        if initial_size:
            stages.append(LeafStageSpec("initial_kv_state_transpose", copy_work(initial_size, initial_size)))
    if kda is not None and kda.caller_variant == KdaCallerAbi.PREPROCESSED_FP32.value and initial_size:
        stages.append(LeafStageSpec("gather_selected_rows", copy_work(initial_size, initial_size)))
    if kda is not None and kda.use_qk_l2norm_in_kernel:
        stages.append(LeafStageSpec("in_kernel_qk_l2norm", _vector(_QK_L2NORM_OPS_PER_ELEMENT * keys)))
    # M and N are both BT on the issued dot, including a ragged final tile.
    # The GM mask stores only valid rows, with BT FP32 columns per row.
    products = 2 if kda is not None else 1
    issued_pairs = chunks * bt * bt * heads
    score_bytes = 4 * products * tokens * bt * heads
    fixpipe_setup_ns_band = hw.primitive_band("P03_fixpipe", "setup_ns")
    fixpipe_setup_ns = fixpipe_setup_ns_band.value if fixpipe_setup_ns_band.found else None
    stages.append(LeafStageSpec("chunk_scores", _cube(precision, 2 * products * issued_pairs * dk,
                                                      supply_bytes(keys, dtype), score_bytes),
                                latency_ms=(fixpipe_setup_ns or 0.0) / 1e6))
    wy_elements = tokens * heads * (dk + dv)
    wy_bytes = supply_bytes(wy_elements, precision)
    stages.append(LeafStageSpec("wy_transform", _cube(precision, 2 * issued_pairs * (dk + dv),
                                                       score_bytes + supply_bytes(wy_elements, dtype), wy_bytes)))
    out_bytes = supply_bytes(values, dtype)
    if gdn is not None:
        # H remains a serial dependency between chunks of one sequence.
        # Each state product issues BT rows even when the final GM store is masked.
        blocks = chunks * heads
        plane = dk * dv
        padded = blocks * bt
        panel = supply_bytes(blocks * plane, precision)
        correction = supply_bytes(values, precision)
        state_ops = 2 * (blocks * plane + padded * dv)
        update = _vector(state_ops, read=initial_size, write=final_size + panel + correction)
        update = replace(
            update, aic_flops=((precision, 2 * _GDN_STATE_PRODUCTS * padded * plane),),
            mte1_bytes=supply_bytes(padded * (2 * dk + dv) + blocks * plane, precision),
            mte2_aic_bytes=wy_bytes + supply_bytes(tokens * heads * dk, dtype),
            hbm_read_bytes=initial_size + wy_bytes + supply_bytes(tokens * heads * dk, dtype),
            fixpipe_bytes=(padded * dv + blocks * plane) * _FP32_RECORD_BYTES,
        )
        output_inputs = panel + correction
        output_flops = 2 * (issued_pairs * (dk + dv) + padded * plane)
        output_external = supply_bytes(keys, dtype) + supply_bytes(tokens * heads, gdn.gate_dtype)
    else:
        update = _vector(tokens * heads * dk * dv, read=initial_size + wy_bytes, write=final_size)
        output_inputs = wy_bytes + score_bytes
        output_flops = 2 * issued_pairs * dv
        output_external = 0
    stages.append(LeafStageSpec("chunk_state_update", update))
    arch = (hw.microarch.value if hw.microarch.present else None)
    # The WY and score producers precede this read. Bound the complete working
    # set conservatively before granting intra-invocation L2 residency.
    footprint = out_bytes + output_inputs + output_external + sum(stage.work.total_hbm_bytes for stage in stages)
    if (arch is not None and footprint <= arch.l2_bytes * arch.l2_effective_fraction
            and hw.l2_service_bytes_per_s > 0):
        access = DirectionalHbmAccess(
            rank, "read", output_inputs, output_inputs, output_inputs, 0,
            arch.l2_sector_bytes, 0, "mte2_aic", operand_port=EMPTY_SLOT,
        )
        stages.append(LeafStageSpec("reload_chunk_intermediates", hbm_accesses=(access,)))
        output_work = replace(_cube(precision, output_flops, output_external, out_bytes),
                              mte1_bytes=output_inputs + output_external)
    else:
        output_work = _cube(precision, output_flops, output_inputs + output_external, out_bytes)
    stages.append(LeafStageSpec("chunk_output", output_work))
    if external_norm and final_size:
        stages.append(LeafStageSpec("final_kv_state_transpose", copy_work(final_size, final_size)))
    if kda is not None and kda.caller_variant == KdaCallerAbi.PREPROCESSED_FP32.value and final_size:
        stages.append(LeafStageSpec("scatter_selected_rows", copy_work(final_size, final_size)))
    return tuple(stages)


def _sum_work(stages: tuple[LeafStageSpec, ...]) -> ResourceWorkTerms:
    work = tuple(stage.work for stage in stages)
    l2_hits = sum(access.hit_bytes for stage in stages for access in stage.hbm_accesses)
    return ResourceWorkTerms(
        aic_flops=tuple(t for w in work for t in w.aic_flops),
        aiv_ops_by_dtype=tuple(t for w in work for t in w.aiv_ops_by_dtype),
        mte1_bytes=sum(w.mte1_bytes for w in work), mte2_aic_bytes=sum(w.mte2_aic_bytes for w in work) + l2_hits,
        mte2_aiv_bytes=sum(w.mte2_aiv_bytes for w in work), mte3_bytes=sum(w.mte3_bytes for w in work),
        fixpipe_bytes=sum(w.fixpipe_bytes for w in work), hbm_read_bytes=sum(w.hbm_read_bytes for w in work),
        hbm_write_bytes=sum(w.hbm_write_bytes for w in work), hccl_bytes=sum(w.hccl_bytes for w in work),
        l2_bytes=l2_hits + sum(w.l2_bytes for w in work), extended=tuple(t for w in work for t in w.extended),
    )


@dataclass(frozen=True, slots=True)
class RecurrentLeaf:
    """Execute recurrence and state commits with per-owner placement and fabric bindings."""

    def _build_base_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        spec = op.spec
        stages: tuple[LeafStageSpec, ...]
        ub_peak = 0
        match spec:
            case RecurrentKernelSpec() if abi.implementation_id in GDN_STANDALONE_IMPLEMENTATIONS:
                work = gdn_standalone_work(op, spec, abi.implementation_id)
                stages = (LeafStageSpec(abi.implementation_id, work),)
            case CacheCommitKernelSpec():
                stages = _state_copy_work(spec)
            case RecurrentKernelSpec(variant="recover_ssm_commit"):
                if spec.gdn.present:
                    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
                    units = stream.aiv_core_partition or tuple(range(hw.microarch.value.aiv_count))
                    stages, ub_peak = gdn_commit_stages(gdn_decode_operands(spec, op.input_ports), hw, units)
                else:
                    stages = _kda_recover_commit(spec, cached_kda_factors=hw.soc_arch == DeviceArch.A5)
            case RecurrentKernelSpec(variant="recover_ssm_verify"):
                if not spec.recover_ssm.present or not spec.speculative.present:
                    raise ValueError("recover_ssm_verify_linkage_missing")
                if spec.gdn.present and spec.speculative.value.recover_ssm_enabled:
                    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
                    units = stream.aiv_core_partition or tuple(range(hw.microarch.value.aiv_count))
                    stages, ub_peak = gdn_verify_stages(gdn_decode_operands(spec, op.input_ports), hw, units,
                                                        op.input_ports)
                else:
                    stages = _decode(
                        spec, records=spec.speculative.value.recover_ssm_enabled,
                        cached_kda_factors=spec.kda.present and hw.soc_arch == DeviceArch.A5,
                    )
            case RecurrentKernelSpec(variant="gdn_decode" | "kda_recurrent_decode"):
                stages = _decode(spec)
            case RecurrentKernelSpec(variant="gdn_prefill_chunk32" | "gdn_prefill_chunk64" | "kda_chunk_prefill"):
                stages = _prefill(spec, hw, op.occurrence_key[2])
            case _:
                raise ValueError(f"unsupported_recurrent_leaf_spec:{spec}")
        stages = tuple(replace(stage, stream_id=op.stream_id) for stage in stages)
        work = _sum_work(stages)
        core: CoreType = "HCCL" if work.hccl_bytes else "MIX" if work.aic_flops else "AIV"
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode, "device_kernel",
        ))
        arch = (hw.microarch.value if hw.microarch.present else None)
        cube_cut = sum(amount / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, amount in work.aic_flops)
        vector_cut = work.vector_time_us(dict(hw.vector_peaks_tflops))
        compute_cut = max(cube_cut, vector_cut)
        if work.fixpipe_bytes:
            if arch is None:
                raise ValueError("recurrent_fixpipe_requires_die_microarch")
            compute_cut = max(compute_cut, work.fixpipe_bytes * 1e6 / arch.chip_pipe_rate("fixpipe"))
        read_rate = arch.hbm_read_gbps if arch else hw.hbm_peak_gbps
        write_rate = arch.hbm_write_gbps if arch else hw.hbm_peak_gbps
        alpha = arch.hbm_rw_alpha if arch else 1.0
        hbm_r_us = work.hbm_read_bytes / (read_rate * 1000)
        hbm_w_us = work.hbm_write_bytes / (write_rate * 1000)
        hbm_cut = hbm_service_time(hbm_r_us, hbm_w_us, alpha)
        wire_cut = 0.0
        if work.hccl_bytes and op.hccl_group.present and op.hccl_group.value.effective_rank_peak_gbps:
            wire_cut = work.hccl_bytes / (op.hccl_group.value.effective_rank_peak_gbps * 1000)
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
            op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main")),
            emitted_ports=op.output_ports, stages=stages, sync_edges=edges,
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes, ub_peak_bytes=ub_peak,
                                              l2_hit_bytes=round(work.l2_bytes), l2_miss_bytes=read + write,
                                              hbm_read_bytes=read, hbm_write_bytes=write),
        )

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        spec = op.spec
        if isinstance(spec, (RecurrentKernelSpec, VectorNormKernelSpec)) and spec.triton_program.present:
            return evaluate_triton_program(spec.triton_program.value, hw, op=op)
        if abi.implementation_id in _RECURRENT_TRITON_IDS:
            return evaluate_triton_program(triton_program_for_op(op), hw, op=op)
        program = self._build_base_program(op, hw)
        if not isinstance(spec, RecurrentKernelSpec):
            return program
        exchanges: tuple[LeafStageSpec, ...] = ()
        if spec.state_transfers.present and spec.state_transfers.value:
            exchanges, link_floor, hccl_bytes = _state_transfers(op, hw, spec, spec.state_transfers.value)
            bound = program.lineage.theoretical_bound
            bound = replace(bound, link_floor_us=link_floor,
                            l_star_us=max(bound.compute_floor_us, bound.hbm_floor_us, bound.launch_floor_us, link_floor))
            lineage = replace(
                program.lineage,
                core_type="HCCL" if hccl_bytes else program.lineage.core_type,
                theoretical_bound=bound,
            )
            program = replace(program, lineage=lineage,
                              total_work=replace(
                                  program.total_work,
                                  hccl_bytes=hccl_bytes,
                                  extended=tuple(term for stage in exchanges for term in stage.work.extended),
                              ))
        stage_list: list[LeafStageSpec] = []
        native_edges: tuple[SyncEdge, ...] = ()
        for stage in program.stages:
            if stage.stage_role in {StageRole.RECURRENT_STEP, StageRole.RECURRENT_VERIFY}:
                if not hw.microarch.present:
                    raise ValueError("recurrent_decode_requires_die_microarch")
                units = program.stream_overlap.aiv_core_partition or tuple(range(hw.microarch.value.aiv_count))
                if (hw.soc_arch == DeviceArch.A5 and abi.aclnn_symbol in _RECURRENT_KDA_SYMBOLS
                        and spec.variant == "kda_recurrent_decode" and spec.kda.present
                        and spec.kda.value.dk == spec.kda.value.dv == KDA_NATIVE_DECODE_DIM):
                    native, native_edges = _native_kda_decode(op, hw, units)
                    stage_list.extend(native)
                    memory = program.memory_delta
                    work = _sum_work(native)
                    elapsed_compute = work.vector_time_us(dict(hw.vector_peaks_tflops))
                    r = work.hbm_read_bytes / (hw.microarch.value.hbm_read_gbps * 1000)
                    w = work.hbm_write_bytes / (hw.microarch.value.hbm_write_gbps * 1000)
                    elapsed_hbm = max(r, w) + hw.microarch.value.hbm_rw_alpha * min(r, w)
                    bound = program.lineage.theoretical_bound
                    bound = replace(bound, compute_floor_us=elapsed_compute, hbm_floor_us=elapsed_hbm,
                                    l_star_us=max(elapsed_compute, elapsed_hbm, bound.link_floor_us))
                    program = replace(
                        program, total_work=replace(
                            work, hccl_bytes=program.total_work.hccl_bytes,
                            extended=work.extended + program.total_work.extended,
                        ),
                        lineage=replace(program.lineage, theoretical_bound=bound),
                        memory_delta=replace(memory, ub_peak_bytes=max(memory.ub_peak_bytes, _native_kda_ub_bytes()),
                                             hbm_read_bytes=int(work.hbm_read_bytes),
                                             hbm_write_bytes=int(work.hbm_write_bytes),
                                             l2_miss_bytes=int(work.total_hbm_bytes)),
                    )
                elif (stage.stage_role is StageRole.RECURRENT_STEP
                      and spec.variant == "gdn_decode" and spec.gdn.present):
                    gdn_stages, ub_peak = gdn_decode_waves(spec, stage, units, hw, op.input_ports)
                    stage_list.extend(gdn_stages)
                    memory = program.memory_delta
                    work = _sum_work(gdn_stages)
                    elapsed_compute = work.vector_time_us(dict(hw.vector_peaks_tflops))
                    r = work.hbm_read_bytes / (hw.microarch.value.hbm_read_gbps * 1000)
                    w = work.hbm_write_bytes / (hw.microarch.value.hbm_write_gbps * 1000)
                    elapsed_hbm = hbm_service_time(r, w, hw.microarch.value.hbm_rw_alpha)
                    bound = program.lineage.theoretical_bound
                    bound = replace(bound, compute_floor_us=elapsed_compute, hbm_floor_us=elapsed_hbm,
                                    l_star_us=max(elapsed_compute, elapsed_hbm, bound.link_floor_us))
                    program = replace(
                        program, total_work=replace(
                            work, hccl_bytes=program.total_work.hccl_bytes,
                            extended=work.extended + program.total_work.extended,
                        ),
                        lineage=replace(program.lineage, theoretical_bound=bound),
                        memory_delta=replace(memory, ub_peak_bytes=max(memory.ub_peak_bytes, ub_peak),
                                             hbm_read_bytes=round(work.hbm_read_bytes),
                                             hbm_write_bytes=round(work.hbm_write_bytes),
                                             l2_miss_bytes=round(work.total_hbm_bytes)),
                    )
                else:
                    stage_list.extend(decode_waves(
                        spec, stage, units, hw, records=(stage.stage_role is StageRole.RECURRENT_VERIFY),
                    ))
            else:
                stage_list.append(stage)
        compute_stages = tuple(replace(stage, stream_id=op.stream_id) for stage in stage_list)
        exchange_stages = tuple(replace(stage, stream_id=op.stream_id) for stage in exchanges)
        stages = (*compute_stages, *exchange_stages)
        native_ids = {edge.dst_stage for edge in native_edges}
        edges: list[SyncEdge] = []
        previous_stage: str | None = None
        for stage in compute_stages:
            sid = stage.stage_id
            if previous_stage is not None and sid not in native_ids:
                edges.append(SyncEdge(previous_stage, sid))
            previous_stage = sid
        if previous_stage is not None:
            for exchange in exchange_stages:
                edges.append(SyncEdge(previous_stage, exchange.stage_id))
        return replace(program, stages=stages, sync_edges=(*edges, *native_edges))




PIPELINE_SLOTS = 2
_KDA_INPUT_WINDOW = 4  # ops-transformer/attention/recurrent_kda/op_kernel/recurrent_kda_struct.h:24
_RECURRENT_KDA_SIG = lookup_abi_signature("RecurrentKda")
_RECURRENT_KDA_SYMBOLS = frozenset(
    {
        "RecurrentKda",
        *((*_RECURRENT_KDA_SIG.aliases, _RECURRENT_KDA_SIG.abi_id) if _RECURRENT_KDA_SIG is not None else ()),
    }
)


# recurrent_kda_arch35.h:21-33,542-568 reserves FP32 capacity for all state banks.
_KDA_STATE_BANKS = 3
_KDA_ACTIVATION_QUEUES = 4  # Q, K, V and output
_KDA_BETA_ROW_ALIGNMENT = 32


# recurrent_kda_arch35.h:127-191,235-314. Per two V rows, or per K row.
_KDA_V_FIRST_PREDICT_ISSUES = 10
_KDA_V_FIRST_UPDATE_ISSUES = 24
_KDA_K_FIRST_PREDICT_ISSUES = 5
_KDA_K_FIRST_UPDATE_ISSUES = 14
_KDA_V_FIRST_CAST_ISSUES = 12
_KDA_K_FIRST_CAST_ISSUES = 6


# triton-ascend HardwareConfig.cpp:323,1122-1130.
_KDA_DRAM_READ_CYCLES = 200
_KDA_MTE2_STARTUP_CYCLES = 50
_KDA_MTE3_STARTUP_CYCLES = 40


# recurrent_kda_arch35.h:713-730 issues Q, K, V, gate and beta independently.
_KDA_INPUT_DMA_COUNT = 5


@dataclass(frozen=True, slots=True)
class _KdaService:
    """Per-owner DMA and vector ceilings for one KDA state layout."""

    hw: ResolvedHardwareEnv
    stripe: int
    indexed: bool
    vector_rate: float | None
    register_pipes: frozenset[str]
    rows: int
    state: int

    def copy(
        self, name: str, amount: int, pipe: Literal["mte2_aiv", "mte3"], owners: tuple[int, ...],
        rate: float | None, latency_ms: float, *, state_dma: bool = False,
    ) -> LeafStageSpec:
        work = copy_work(amount, 0) if pipe == TransferPipe.MTE2_AIV.value else copy_work(0, amount)
        caps: tuple[PipeCapTerm, ...] = (PipeCapTerm(pipe, rate * len(owners) / 1000),) if rate else ()
        if state_dma:
            hw = self.hw
            arch = hw.microarch.value
            read = pipe == TransferPipe.MTE2_AIV.value
            metric = "hbm_read_bytes_per_s" if read else "hbm_write_bytes_per_s"
            peak = (arch.hbm_read_gbps if read else arch.hbm_write_gbps) * 1e9
            base = hw.primitive_band("P01_datacopy", metric).value_or(peak)
            cold = hw.gather_cold_bw(self.stripe, scatter=self.indexed).value_or(peak)
            cap = min(peak, base, cold) * len(owners) / (arch.aiv_count * 1000)
            caps += (PipeCapTerm("hbm_r" if read else "hbm_w", cap),)
        return replace(copy_stage(name, work, pipe, owners), caps=caps, latency_ms=latency_ms)

    def vector(self, name: str, work: ResourceWorkTerms, owners: tuple[int, ...]) -> LeafStageSpec:
        vector_rate = self.vector_rate
        placement = (PipePlacement("aiv", owners), *(PipePlacement(term.pipe, owners) for term in work.extended))
        caps = (PipeCapTerm("aiv", vector_rate * len(owners) / 1000),) if vector_rate else ()
        return LeafStageSpec(name, work, placement=placement, caps=caps)

    def state_pass(
        self, name: str, ops: int, issues: int, owners: tuple[int, ...], *, update: bool = False,
    ) -> LeafStageSpec:
        terms = (
            PipeWorkTerm("pipe_v_issue", len(owners) * self.rows * issues, "instructions"),
            PipeWorkTerm("ub_read_bytes", len(owners) * self.state, "bytes"),
            PipeWorkTerm("ub_write_bytes", len(owners) * self.state * update, "bytes"),
        )
        work = ResourceWorkTerms(
            aiv_ops_by_dtype=(("fp32", len(owners) * ops),),
            extended=tuple(term for term in terms if term.amount and term.pipe in self.register_pipes),
        )
        return self.vector(name, work, owners)


def _native_kda_decode(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, units: tuple[int, ...],
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...]]:
    """Run the Arch35 two-pass VF recurrence with explicit checkpoints."""
    spec = op.spec
    if not isinstance(spec, RecurrentKernelSpec):
        raise ValueError("recurrent_decode_geometry_missing")
    p = spec.kda.value
    requests = active_rows(spec, p.has_initial_state)
    state = supply_bytes(p.dk * p.dv, spec.state_dtype)
    act = supply_bytes(1, spec.dtype)
    beta = supply_bytes(1, p.beta_dtype)
    gate = supply_bytes(1, p.gate_dtype)
    verify = (spec.speculative.present and spec.speculative.value.step_role == StepRole.TARGET_VERIFY.value
              and not spec.speculative.value.recover_ssm_enabled)
    indexed = verify or bool(spec.cache_indices) or any(port.port_name == OperandName.SSM_STATE_INDICES.value for port in op.input_ports)
    flag_in = (hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0)) / 1e6
    flag_out = (hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0)) / 1e6
    mutex = (hw.primitive_band("P14_mutex_block_mmad", "mutex_xpipe_handoff_ns").value_or(0)) / 1e6
    load_rate_band = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core")
    load_rate = load_rate_band.value if load_rate_band.found else None
    store_rate_band = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
    store_rate = store_rate_band.value if store_rate_band.found else None
    vector_rate_band = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
    vector_rate = vector_rate_band.value if vector_rate_band.found else None
    arch = hw.microarch.value
    cycle_ms = 1000 / arch.nominal_clock_hz if arch.nominal_clock_hz else 0.0
    cold_read_ms = _KDA_DRAM_READ_CYCLES * cycle_ms
    load_issue_ms = _KDA_MTE2_STARTUP_CYCLES * cycle_ms
    store_issue_ms = _KDA_MTE3_STARTUP_CYCLES * cycle_ms
    register_pipes = frozenset(pipe for pipe, _ in arch.pipe_rates_per_s)
    low_precision_state = spec.state_dtype not in {"fp32", "float32"}
    if p.state_v_first:
        rows = p.dv // 2
        predict_issues = _KDA_V_FIRST_PREDICT_ISSUES
        update_issues = _KDA_V_FIRST_UPDATE_ISSUES + _KDA_V_FIRST_CAST_ISSUES * low_precision_state
    else:
        rows = p.dk
        predict_issues = _KDA_K_FIRST_PREDICT_ISSUES
        update_issues = _KDA_K_FIRST_UPDATE_ISSUES + _KDA_K_FIRST_CAST_ISSUES * low_precision_state
    coefficient_ops, predict_ops, update_ops = p.native_decode_step_work()
    stages: list[LeafStageSpec] = []
    edges: list[SyncEdge] = []

    service = _KdaService(
        hw, state if p.state_v_first else state // p.dk, indexed, vector_rate, register_pipes, rows, state,
    )

    tasks = len(requests) * p.heads
    for start in range(0, tasks, len(units)):
        cohort = tuple(requests[task // p.heads] for task in range(start, min(start + len(units), tasks)))
        owners = units[:len(cohort)]
        prefix = f"kda_bank.{start}"
        warm = tuple(owner for owner, (_, seed) in zip(owners, cohort, strict=True) if seed)
        ready = tuple(stage.stage_id for stage in stages[-1:])
        if warm:
            load = service.copy(f"{prefix}.state_load", len(warm) * state, "mte2_aiv", warm, load_rate,
                        load_issue_ms + cold_read_ms + mutex, state_dma=True)
            edges.extend(SyncEdge(source, load.stage_id) for source in ready)
            stages.append(load)
            ready = (load.stage_id,)
        aux = (p.has_a_log + p.dk * p.has_dt_bias) * supply_bytes(1, "fp32") if p.use_gate_in_kernel else 0
        if aux:
            load = service.copy(f"{prefix}.gate_parameters", len(owners) * aux, "mte2_aiv", owners, load_rate,
                        load_issue_ms + cold_read_ms + mutex)
            edges.extend(SyncEdge(source, load.stage_id) for source in ready)
            stages.append(load)
            ready = (load.stage_id,)
        longest = max(q for q, _ in cohort)
        windows: list[tuple[str, str]] = []
        checkpoints_pending: list[str | None] = []
        previous_update: str | None = None
        previous_input: str | None = None
        for window in range(0, longest, _KDA_INPUT_WINDOW):
            active = tuple(owner for owner, (q, _) in zip(owners, cohort, strict=True) if q > window)
            tokens = sum(min(q - window, _KDA_INPUT_WINDOW) for q, _ in cohort if q > window)
            reads = tokens * ((2 * p.dk + p.dv) * act + p.dk * gate + beta)
            load = service.copy(f"{prefix}.{window}.input", reads, "mte2_aiv", active, load_rate,
                        _KDA_INPUT_DMA_COUNT * load_issue_ms + cold_read_ms)
            handoff = LeafStageSpec(f"{prefix}.{window}.input_ready", latency_ms=flag_in + mutex, keep_empty=True)
            edges.extend(SyncEdge(source, load.stage_id) for source in ready)
            if previous_input:
                edges.append(SyncEdge(previous_input, load.stage_id))
            previous_input = load.stage_id
            if len(windows) >= PIPELINE_SLOTS:
                old_input, old_output = windows[-PIPELINE_SLOTS]
                edges.append(SyncEdge(old_input, load.stage_id))
                edges.append(SyncEdge(old_output, handoff.stage_id))
            edges.append(SyncEdge(load.stage_id, handoff.stage_id))
            stages.extend((load, handoff))
            for i in range(window, min(window + _KDA_INPUT_WINDOW, longest)):
                live = tuple(owner for owner, (q, _) in zip(owners, cohort, strict=True) if q > i)
                coefficients = service.vector(f"{prefix}.{i}.coefficients",
                                      ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", len(live) * coefficient_ops),)), live)
                edges.append(SyncEdge(handoff.stage_id, coefficients.stage_id))
                if previous_update:
                    edges.append(SyncEdge(previous_update, coefficients.stage_id))
                # recurrent_kda_arch35.h:127-191,235-314. The hot loop reads
                # the old UB bank twice and writes the new bank once.
                predict = service.state_pass(f"{prefix}.{i}.predict", predict_ops, predict_issues, live)
                update = service.state_pass(f"{prefix}.{i}.update", update_ops, update_issues, live, update=True)
                stages.extend((coefficients, predict, update))
                edges.extend((SyncEdge(coefficients.stage_id, predict.stage_id),
                              SyncEdge(predict.stage_id, update.stage_id)))
                if len(checkpoints_pending) >= _KDA_STATE_BANKS:
                    old_checkpoint = checkpoints_pending[-_KDA_STATE_BANKS]
                    if old_checkpoint:
                        edges.append(SyncEdge(old_checkpoint, update.stage_id))
                previous_update = update.stage_id
                checkpoints = tuple(owner for owner, (q, _) in zip(owners, cohort, strict=True)
                                    if q > i and (indexed or q == i + 1))
                if checkpoints:
                    store = service.copy(f"{prefix}.{i}.checkpoint", len(checkpoints) * state, "mte3", checkpoints,
                                 store_rate, store_issue_ms + flag_out + mutex, state_dma=True)
                    edges.append(SyncEdge(update.stage_id, store.stage_id))
                    if i and (previous_checkpoint := checkpoints_pending[-1]):
                        edges.append(SyncEdge(previous_checkpoint, store.stage_id))
                    stages.append(store)
                    checkpoints_pending.append(store.stage_id)
                else:
                    checkpoints_pending.append(None)
            store = service.copy(f"{prefix}.{window}.output", tokens * p.dv * act, "mte3", active, store_rate,
                         store_issue_ms + flag_out + mutex)
            if previous_update is None:
                raise ValueError("recurrent_kda_output_requires_state_update")
            edges.append(SyncEdge(previous_update, store.stage_id))
            edges.extend(SyncEdge(checkpoint, store.stage_id)
                         for checkpoint in checkpoints_pending[window:] if checkpoint)
            if windows:
                edges.append(SyncEdge(windows[-1][1], store.stage_id))
            stages.append(store)
            windows.append((previous_update, store.stage_id))
    return tuple(stages), tuple(edges)


def _native_kda_ub_bytes() -> int:
    fp32 = supply_bytes(1, "fp32")
    bf16 = supply_bytes(1, "bf16")
    window_elems = _KDA_INPUT_WINDOW * KDA_NATIVE_DECODE_DIM
    state = _KDA_STATE_BANKS * KDA_NATIVE_DECODE_DIM**2 * fp32
    inputs = 2 * (window_elems * (_KDA_ACTIVATION_QUEUES * bf16 + fp32)
                  + _KDA_INPUT_WINDOW * _KDA_BETA_ROW_ALIGNMENT)
    parameters = 2 * KDA_NATIVE_DECODE_DIM * fp32
    prediction = KDA_NATIVE_DECODE_DIM * fp32
    return state + inputs + parameters + prediction


def _state_transfers(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: RecurrentKernelSpec,
    transfers: tuple[RecurrentStateTransfer, ...],
) -> tuple[tuple[LeafStageSpec, ...], float, int]:
    """Map each claimed wire byte to a directed shared fabric port via L3 fabric physics."""
    group = op.hccl_group.value if op.hccl_group.present else None
    if group is None or not hw.fabric.present or group.fabric_tier == "infer":
        raise ValueError("recurrent_state_transfer_requires_fabric_binding")
    if not hw.fabric.value.tier(group.fabric_tier).found:
        raise ValueError(f"recurrent_state_transfer_requires_fabric_tier:{group.fabric_tier}")
    rank = op.occurrence_key[2]
    route = resolve_fabric_route(hw, group, local_die=rank)
    tier_name: str = route.tier.tier
    tx_flows: list[DirectedPeerFlow] = []
    rx_flows: list[DirectedPeerFlow] = []
    for item in transfers:
        route_key, port = item.route, item.port
        if (route_key.src_die == route_key.dst_die or str(route_key.fabric_tier) != tier_name
                or route_key.src_die not in group.ranks or route_key.dst_die not in group.ranks
                or type(item.byte_count) is not int or item.byte_count <= 0
                or route_key.port_or_rail_id != port.port_or_rail_id):
            raise ValueError("recurrent_state_transfer_invalid_route")
        direction: Literal["tx", "rx"]
        if rank == route_key.src_die and route_key.direction in {"tx", "bidir"}:
            direction, peer_die = "tx", route_key.dst_die
        elif rank == route_key.dst_die and route_key.direction in {"rx", "bidir"}:
            direction, peer_die = "rx", route_key.src_die
        else:
            raise ValueError("recurrent_state_transfer_invalid_direction")
        if port.direction not in {direction, "bidir"}:
            raise ValueError("recurrent_state_transfer_invalid_port_direction")
        directed_port = replace(port, direction=direction) if port.direction == "bidir" else port
        flow = DirectedPeerFlow(route.ranks.index(peer_die), item.byte_count, Slot.of(directed_port))
        (tx_flows if direction == "tx" else rx_flows).append(flow)
    tx_total, rx_total = sum(flow.byte_count for flow in tx_flows), sum(flow.byte_count for flow in rx_flows)
    peak_dir = max(tx_total, rx_total)
    executor = resolve_hccl_executor(op, hw, route, collective="state_transfer", payload_bytes=peak_dir, dtype=spec.state_dtype)
    rd = WireRoundTraffic(
        "state_exchange", tuple(tx_flows), tuple(rx_flows),
        busiest_pair_bytes=max((flow.byte_count for flow in (*tx_flows, *rx_flows)), default=0),
        busiest_endpoint_bytes=peak_dir, wire_bytes=tx_total + rx_total,
    )
    emission = emit_wire_exchange_stages(
        route, executor, (rd,),
        WireExchangeOptions(collective="state_transfer", captured=(op.capture_mode == "aclgraph_full"),
                            charge_startup=False, charge_memory_copy=False),
    )
    return emission.stages, emission.link_floor_us, max(emission.total_tx_bytes, emission.total_rx_bytes)


RECURRENT_DESCRIPTOR = LeafKernelDescriptor(
    family_name="recurrent", supported_spec_kinds=frozenset({"recurrent", "cache_commit", "vector_norm"}),
    owned_implementation_ids=frozenset({
        cann_symbols.ChunkGatedDeltaRule, cann_symbols.RecurrentGatedDeltaRule, "ChunkKdaFwd", "RecurrentKda",
        "triton_chunk_kda", "_commit_gdn_state_kernel", "_gdn_recoverssm_verify_kernel", KDA_RECOVER_SSM_VERIFY,
        "gdn_recoverssm_commit", "gdn_recoverssm_verify", "kda_recoverssm_commit", "kda_recoverssm_verify", "ssm_state_commit",
    }) | GDN_STANDALONE_IMPLEMENTATIONS | _RECURRENT_TRITON_IDS,
    kernel=RecurrentLeaf(), declared_feature_flags=TRITON_BUFFER_FEATURE_FLAGS, supports_periodic_waves=True,
)
