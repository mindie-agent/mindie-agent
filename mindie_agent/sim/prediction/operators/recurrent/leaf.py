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
from typing import Final, Literal, Protocol, runtime_checkable

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.sim.ir import FabricPortKey, PhysicalRouteKey, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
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
    DeliveryTerm,
    DirectionalHbmAccess,
    FabricPipeWork,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import CacheCommitKernelSpec, KdaCallerAbi, RecurrentKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.workload import RequestView

_FP32_RECORD_BYTES: Final = 4
_MX_GROUP_ELEMENTS: Final = 32
_QK_L2NORM_OPS_PER_ELEMENT: Final = 5
_RECURRENT_DECODE_OPS_PER_STATE_ELEMENT: Final = 7
_KDA_KEY_REPLAY_OPS_PER_ELEMENT: Final = 9

ASYNC_COMMIT_STREAM: Final = "recover_ssm_commit_aux"
COMMIT_INTENT_STAGE: Final = "commit_intent"
_GDN_STANDALONE_IMPLEMENTATIONS = frozenset({
    "gdn_recurrent_output", "pcp_gdn_hupdate", "pcp_gdn_prefix_scan",
})


def recover_ssm_enabled(fields: tuple[tuple[str, JsonValue], ...], *, declared: bool) -> bool:
    enabled = next((value for name, value in reversed(fields) if name == "recover_ssm"), False)
    return declared or bool(enabled)


def async_recover_ssm_commit_enabled(fields: tuple[tuple[str, JsonValue], ...]) -> bool:
    keys = {"async_recover_ssm_commit", "wy_cube_speculative_verify"}
    for name, value in reversed(fields):
        if name in keys:
            if value:
                return True
            keys.remove(name)
    return False


def is_recover_ssm_intent(op: OpSpec) -> bool:
    """Identify a deferred commit awaiting the acceptance boundary."""
    return op.execution.recurrent.state_contract.text_or() == COMMIT_INTENT_STAGE

def is_recover_ssm_verify_view(view: RequestView) -> bool:
    return view.phase == "decode" and view.q_len > 1 and not view.padding


def _supply_bytes(elements: int, dtype: str) -> int:
    """Packed MX storage includes the scale byte of each whole 32-element block."""
    if dtype in {"mxfp4", "mx_fp4", "mxfp4_e2m1", "mxfp8", "mx_fp8", "mxfp8_e4m3"}:
        return ceil(elements / _MX_GROUP_ELEMENTS) * round(_MX_GROUP_ELEMENTS * dtype_bytes(dtype))
    if dtype == "w8a8":
        dtype = "int8"
    return ceil(elements * dtype_bytes(dtype))


def _copy_work(read: float, write: float) -> ResourceWorkTerms:
    return ResourceWorkTerms(mte2_aiv_bytes=read, mte3_bytes=write,
                             hbm_read_bytes=read, hbm_write_bytes=write)


def _vector(ops: int, *, read: int = 0, write: int = 0) -> ResourceWorkTerms:
    return replace(_copy_work(read, write), aiv_ops_by_dtype=(("fp32", ops),) if ops else ())


def _cube(precision: ComputePrecision, flops: int, read: int, result: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(aic_flops=((precision, flops),), mte1_bytes=read,
                             mte2_aic_bytes=read, hbm_read_bytes=read,
                             fixpipe_bytes=result, hbm_write_bytes=result)


def _active_rows(spec: RecurrentKernelSpec, initial: bool) -> tuple[tuple[int, bool], ...]:
    slots = tuple((index.value if index.present else None) for index in spec.cache_indices) or (None,) * len(spec.lengths)
    initialized = spec.has_initial_state or (initial,) * len(spec.lengths)
    return tuple((length, warm) for length, slot, warm in zip(spec.lengths, slots, initialized, strict=True)
                 if length > 0 and (slot is None or slot >= 0))


def _state_copy_work(spec: CacheCommitKernelSpec) -> tuple[LeafStageSpec, ...]:
    if spec.variant != "ssm_state_commit":
        raise ValueError(f"recurrent_cache_commit_variant:{spec.variant}")
    contract = (spec.speculative.value if spec.speculative.present else None)
    if contract is None or not contract.mrv2_aligned_ssm_copy or not spec.slot_count:
        return ()
    # The post-accept caller resolves the block crossing and supplies the selected
    # row size, including the surviving convolution history if it shares this copy.
    size = spec.slot_count * spec.row_bytes
    return (LeafStageSpec("aligned_state_copy", _copy_work(size, size)),)


def _decode(spec: RecurrentKernelSpec, *, records: bool = False) -> tuple[LeafStageSpec, ...]:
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
    parameters = (spec.recover_ssm.value if spec.recover_ssm.present else None)
    if records and parameters is not None:
        if len(rows) > parameters.max_num_seqs:
            raise ValueError("recover_ssm_verify_exceeds_record_capacity")
        per_token = parameters.record_bytes_per_token or heads * (
            _FP32_RECORD_BYTES * (dk + dv + 1) if gdn is not None else
            _FP32_RECORD_BYTES * dv + _supply_bytes(2 * dk, parameters.kg_dtype)
        )
        write += tokens * per_token
        write += len(rows) * state_bytes
    elif save:
        # The ordinary speculative kernel publishes one state slot per verified
        # token. Non-speculative decode publishes one terminal state per request.
        write += (tokens if spec.speculative.present else len(rows)) * state_bytes
    norm_ops = _QK_L2NORM_OPS_PER_ELEMENT * tokens * (key_heads + query_heads) * dk if kda and kda.use_qk_l2norm_in_kernel else 0
    # State decay, K dot, rank-one correction, then Q dot. The two dots and
    # rank-one update each issue a multiply-add per state element.
    ops = tokens * (_RECURRENT_DECODE_OPS_PER_STATE_ELEMENT * state_elements + 2 * heads * dv) + norm_ops
    return (LeafStageSpec("verify_records" if records else "recurrent_update", _vector(ops, read=read, write=write)),)


def _recover_commit(spec: RecurrentKernelSpec) -> tuple[LeafStageSpec, ...]:
    parameters, contract = (spec.recover_ssm.value if spec.recover_ssm.present else None), (spec.speculative.value if spec.speculative.present else None)
    if parameters is None or contract is None:
        raise ValueError("recover_ssm_commit_linkage_missing")
    if not contract.recover_ssm_enabled:
        return ()
    gdn, kda = (spec.gdn.value if spec.gdn.present else None), (spec.kda.value if spec.kda.present else None)
    if gdn is not None:
        heads, dk, dv = gdn.hv, gdn.dk, gdn.dv
        per_head = _FP32_RECORD_BYTES * (dk + dv + 1)
        key_ops = 2
    elif kda is not None:
        heads, dk, dv = kda.heads, kda.dk, kda.dv
        per_head = _FP32_RECORD_BYTES * dv + _supply_bytes(2 * dk, parameters.kg_dtype)
        key_ops = _KDA_KEY_REPLAY_OPS_PER_ELEMENT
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
    rows = _active_rows(spec, warm)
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
    state_size = _supply_bytes(heads * dk * dv, spec.state_dtype)
    initial_size = sum(is_warm for _, is_warm in rows) * state_size
    final_size = len(rows) * state_size if save else 0
    stages = []
    if gdn is not None and gdn.qkvz_ba_reshape:
        packed = _supply_bytes(keys + 2 * values + 2 * tokens * heads, dtype)
        stages.append(LeafStageSpec("qkvz_ba_split_reshape", _copy_work(packed, packed)))
    external_norm = abi == cann_symbols.ChunkGatedDeltaRuleArch22
    if external_norm:
        qk_bytes = _supply_bytes(keys, dtype)
        stages.append(LeafStageSpec("external_qk_l2norm", _vector(_QK_L2NORM_OPS_PER_ELEMENT * keys, read=qk_bytes, write=qk_bytes)))
        if initial_size:
            stages.append(LeafStageSpec("initial_kv_state_transpose", _copy_work(initial_size, initial_size)))
    if kda is not None and kda.caller_variant == KdaCallerAbi.PREPROCESSED_FP32.value and initial_size:
        stages.append(LeafStageSpec("gather_selected_rows", _copy_work(initial_size, initial_size)))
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
    arch = (hw.microarch.value if hw.microarch.present else None)
    # The WY and score producers precede this read. Bound the complete working
    # set conservatively before granting intra-invocation L2 residency.
    footprint = out_bytes + output_inputs + sum(stage.work.total_hbm_bytes for stage in stages)
    if (arch is not None and footprint <= arch.l2_bytes * arch.l2_effective_fraction
            and hw.l2_service_bytes_per_s > 0):
        access = DirectionalHbmAccess(
            rank, "read", output_inputs, output_inputs, output_inputs, 0,
            arch.l2_sector_bytes, 0, "mte2_aic", operand_port=EMPTY_SLOT,
        )
        stages.append(LeafStageSpec("reload_chunk_intermediates", hbm_accesses=(access,)))
        output_work = replace(_cube(precision, 2 * issued_pairs * dv, 0, out_bytes), mte1_bytes=output_inputs)
    else:
        output_work = _cube(precision, 2 * issued_pairs * dv, output_inputs, out_bytes)
    stages.append(LeafStageSpec("chunk_output", output_work))
    if external_norm and final_size:
        stages.append(LeafStageSpec("final_kv_state_transpose", _copy_work(final_size, final_size)))
    if kda is not None and kda.caller_variant == KdaCallerAbi.PREPROCESSED_FP32.value and final_size:
        stages.append(LeafStageSpec("scatter_selected_rows", _copy_work(final_size, final_size)))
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
        extended=tuple(term for w in work for term in w.extended),
    )


@dataclass(frozen=True, slots=True)
class RecurrentLeaf:
    """Execute recurrence and state commits from the sealed physical occurrence."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        spec = op.spec
        stages: tuple[LeafStageSpec, ...]
        match spec:
            case RecurrentKernelSpec() if abi.implementation_id in _GDN_STANDALONE_IMPLEMENTATIONS:
                work = op.declared_work
                if work.total_aiv_ops and not work.aiv_ops_by_dtype:
                    work = replace(work, aiv_ops_by_dtype=(("fp32", work.total_aiv_ops),))
                if not (work.mte2_aiv_bytes or work.mte2_aic_bytes):
                    work = replace(work, mte2_aiv_bytes=work.hbm_read_bytes)
                stages = (LeafStageSpec(abi.implementation_id, work),)
            case CacheCommitKernelSpec():
                stages = _state_copy_work(spec)
            case RecurrentKernelSpec(variant="recover_ssm_commit"):
                stages = _recover_commit(spec)
            case RecurrentKernelSpec(variant="recover_ssm_verify"):
                if not spec.recover_ssm.present or not spec.speculative.present:
                    raise ValueError("recover_ssm_verify_linkage_missing")
                stages = _decode(spec, records=spec.speculative.value.recover_ssm_enabled)
            case RecurrentKernelSpec(variant="gdn_decode" | "kda_recurrent_decode"):
                stages = _decode(spec)
            case RecurrentKernelSpec(variant="gdn_prefill_chunk32" | "gdn_prefill_chunk64" | "kda_chunk_prefill"):
                stages = _prefill(spec, abi.implementation_id, hw, op.occurrence_key[2])
            case _:
                raise ValueError(f"unsupported_recurrent_leaf_spec:{spec}")
        if op.declared_work.hccl_bytes:
            group = (op.hccl_group.value if op.hccl_group.present else None)
            if group is None or group.fabric_tier == "infer" or op.occurrence_key[2] not in group.ranks:
                raise ValueError("recurrent_communication_requires_rank_and_fabric_tier")
            peak = group.effective_rank_peak_gbps
            caps = (PipeCapTerm("hccl", peak * 1e6, rate_scope="chip_total"),) if peak else ()
            stages += (LeafStageSpec(
                "state_exchange", ResourceWorkTerms(hccl_bytes=op.declared_work.hccl_bytes), caps=caps,
            ),)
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
        hbm_cut = max(hbm_r_us + alpha * hbm_w_us, hbm_w_us + alpha * hbm_r_us)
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
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes,
                                              l2_hit_bytes=round(work.l2_bytes), l2_miss_bytes=read + write,
                                              hbm_read_bytes=read, hbm_write_bytes=write),
        )




PIPELINE_SLOTS = 2
_KDA_VF_DIM = 128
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
_KDA_QK_NORMALIZE_OPS = 8
_KDA_SAFE_DECAY_OPS = 8
_KDA_SOFTPLUS_DECAY_OPS = 10
_KDA_SIGMOID_OPS = 4


# triton-ascend HardwareConfig.cpp:323,1122-1130.
_KDA_DRAM_READ_CYCLES = 200
_KDA_MTE2_STARTUP_CYCLES = 50
_KDA_MTE3_STARTUP_CYCLES = 40


# recurrent_kda_arch35.h:713-730 issues Q, K, V, gate and beta independently.
_KDA_INPUT_DMA_COUNT = 5


@dataclass(frozen=True, slots=True)
class _RecurrentLeafStateTransfer:
    """An explicitly placed recurrent-state send or receive."""

    route: PhysicalRouteKey
    port: FabricPortKey
    byte_count: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "byte_count": encode(self.byte_count),
            "port": encode(self.port),
            "route": encode(self.route),
        }


RecurrentStateTransfer = _RecurrentLeafStateTransfer

@dataclass(frozen=True, slots=True, kw_only=True)
class PlacedRecurrentKernelSpec(RecurrentKernelSpec):
    state_transfers: tuple[_RecurrentLeafStateTransfer, ...]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = RecurrentKernelSpec.canonical_fields(self, encode)
        fields["state_transfers"] = encode(self.state_transfers)
        return fields


@runtime_checkable
class _PlacedRecurrentSpec(Protocol):
    @property
    def state_transfers(self) -> tuple[_RecurrentLeafStateTransfer, ...]: ...


def _copy_stage(name: str, work: ResourceWorkTerms, pipe: PipeName, owners: tuple[int, ...]) -> LeafStageSpec:
    return LeafStageSpec(name, work, placement=(PipePlacement(pipe, owners),))


def _decode_waves(
    spec: RecurrentKernelSpec, stage: LeafStageSpec, units: tuple[int, ...],
) -> tuple[LeafStageSpec, ...]:
    """Place one head task per AIV and retain each ragged cohort's service width."""
    replay = spec.variant == "recover_ssm_commit"
    records = stage.stage_id == "verify_records"
    if spec.gdn.present:
        heads, dk, dv = spec.gdn.value.hv, spec.gdn.value.dk, spec.gdn.value.dv
        warm, save = spec.gdn.value.use_initial_state, spec.gdn.value.output_final_state
    elif spec.kda.present:
        heads, dk, dv = spec.kda.value.heads, spec.kda.value.dk, spec.kda.value.dv
        warm, save = spec.kda.value.has_initial_state, spec.kda.value.inplace_final_state
    else:
        raise ValueError("recurrent_decode_geometry_missing")
    rows = _active_rows(spec, warm or replay)
    if replay:
        rows = tuple((length, True) for length, _ in rows)
    head_tokens = heads * sum(length for length, _ in rows)
    state_per_head = _supply_bytes(heads * dk * dv, spec.state_dtype) / heads
    input_state = heads * sum(initial for _, initial in rows) * state_per_head
    checkpoint_per_token = save and spec.speculative.present and not (records or replay)
    terminal_state = records or replay or (save and not checkpoint_per_token)
    terminal_write = len(rows) * heads * state_per_head if terminal_state else 0
    input_per_token = (stage.work.hbm_read_bytes - input_state) / head_tokens
    output_per_token = (stage.work.hbm_write_bytes - terminal_write) / head_tokens
    # Replay scales the initial state once before applying the accepted prefix.
    replay_init_ops = 2 * dk * dv if replay else 0
    ops_per_token = (stage.work.total_aiv_ops - len(rows) * heads * replay_init_ops) / head_tokens
    stages = []
    aiv_count = len(units)
    for start in range(0, len(rows) * heads, aiv_count):
        no = start // aiv_count
        wave = tuple(rows[task // heads] for task in range(start, min(start + aiv_count, len(rows) * heads)))
        owners = units[:len(wave)]
        warm_owners = tuple(owner for owner, (_, initial) in zip(owners, wave, strict=True) if initial)
        if warm_owners:
            stages.append(_copy_stage(
                f"{stage.stage_id}.{no}.state_load",
                _copy_work(len(warm_owners) * state_per_head, 0), "mte2_aiv", warm_owners,
            ))
        previous = 0
        for end in sorted({length for length, _ in wave}):
            active = tuple(owner for owner, (length, _) in zip(owners, wave, strict=True) if length > previous)
            tokens = (end - previous) * len(active)
            prefix = f"{stage.stage_id}.{no}.{previous}"
            stages.append(_copy_stage(f"{prefix}.input", _copy_work(tokens * input_per_token, 0), "mte2_aiv", active))
            ops = tokens * ops_per_token + (len(active) * replay_init_ops if previous == 0 else 0)
            stages.append(LeafStageSpec(
                f"{prefix}.update", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ops),)),
                placement=(PipePlacement("aiv", active),),
            ))
            if output_per_token:
                stages.append(_copy_stage(f"{prefix}.output", _copy_work(0, tokens * output_per_token), "mte3", active))
            previous = end
        if terminal_state:
            stages.append(_copy_stage(
                f"{stage.stage_id}.{no}.checkpoint",
                _copy_work(0, len(owners) * state_per_head), "mte3", owners,
            ))
    return tuple(stages)


def _native_kda_decode(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, units: tuple[int, ...],
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...]]:
    """Run the Arch35 two-pass VF recurrence with explicit checkpoints."""
    spec = op.spec
    if not isinstance(spec, RecurrentKernelSpec):
        raise ValueError("recurrent_decode_geometry_missing")
    p = spec.kda.value
    requests = _active_rows(spec, p.has_initial_state)
    state = _supply_bytes(p.dk * p.dv, spec.state_dtype)
    act = _supply_bytes(1, spec.dtype)
    beta = _supply_bytes(1, p.beta_dtype)
    gate = _supply_bytes(1, p.gate_dtype)
    indexed = bool(spec.speculative.present or any(
        port.port_name == "ssm_state_indices" for port in op.input_ports
    ))
    flag_in = (hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(0)) / 1e6
    flag_out = (hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0)) / 1e6
    mutex = (hw.primitive_band("P14_mutex_block_mmad", "mutex_xpipe_handoff_ns").value_or(0)) / 1e6
    load_rate_band = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core")
    load_rate = load_rate_band.value if load_rate_band.found else None
    store_rate_band = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
    store_rate = store_rate_band.value if store_rate_band.found else None
    vector_rate_band = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
    vector_rate = vector_rate_band.value if vector_rate_band.found else None
    envelope = (hw.dispatch_envelope.value if hw.dispatch_envelope.present else None)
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
    elements = p.dk * p.dv
    predict_ops = (2 * p.dk - 1) * p.dv
    update_ops = predict_ops + elements + 2 * elements + 2 * p.dv
    coefficient_ops = 2 * p.dk
    coefficient_ops += _KDA_QK_NORMALIZE_OPS * p.dk if p.use_qk_l2norm_in_kernel else 0
    decay = (_KDA_SAFE_DECAY_OPS if p.safe_gate else _KDA_SOFTPLUS_DECAY_OPS) + p.has_dt_bias
    coefficient_ops += p.dk * (decay if p.use_gate_in_kernel else 1)
    if p.use_beta_sigmoid:
        coefficient_ops += _KDA_SIGMOID_OPS + p.allow_neg_eigval
    stages = [LeafStageSpec("kda_dispatch", latency_ms=envelope.aiv_first_issue_ms, keep_empty=True)] if envelope else []
    edges: list[SyncEdge] = []

    def copy(
        name: str, amount: int, pipe: Literal["mte2_aiv", "mte3"], owners: tuple[int, ...],
        rate: float | None, latency_ms: float,
    ) -> LeafStageSpec:
        work = _copy_work(amount, 0) if pipe == "mte2_aiv" else _copy_work(0, amount)
        caps = (PipeCapTerm(pipe, rate * len(owners) / 1000),) if rate else ()
        return replace(_copy_stage(name, work, pipe, owners), caps=caps, latency_ms=latency_ms)

    def vector(name: str, work: ResourceWorkTerms, owners: tuple[int, ...]) -> LeafStageSpec:
        placement = (PipePlacement("aiv", owners), *(PipePlacement(term.pipe, owners) for term in work.extended))
        caps = (PipeCapTerm("aiv", vector_rate * len(owners) / 1000),) if vector_rate else ()
        return LeafStageSpec(name, work, placement=placement, caps=caps)

    def state_pass(
        name: str, ops: int, issues: int, owners: tuple[int, ...], *, update: bool = False,
    ) -> LeafStageSpec:
        terms = (
            PipeWorkTerm("pipe_v_issue", len(owners) * rows * issues, "instructions"),
            PipeWorkTerm("ub_read_bytes", len(owners) * state, "bytes"),
            PipeWorkTerm("ub_write_bytes", len(owners) * state * update, "bytes"),
        )
        work = ResourceWorkTerms(
            aiv_ops_by_dtype=(("fp32", len(owners) * ops),),
            extended=tuple(term for term in terms if term.amount and term.pipe in register_pipes),
        )
        return vector(name, work, owners)

    tasks = len(requests) * p.heads
    for start in range(0, tasks, len(units)):
        cohort = tuple(requests[task // p.heads] for task in range(start, min(start + len(units), tasks)))
        owners = units[:len(cohort)]
        prefix = f"kda_bank.{start}"
        warm = tuple(owner for owner, (_, seed) in zip(owners, cohort, strict=True) if seed)
        ready = tuple(stage.stage_id for stage in stages[-1:])
        if warm:
            load = copy(f"{prefix}.state_load", len(warm) * state, "mte2_aiv", warm, load_rate,
                        load_issue_ms + cold_read_ms + mutex)
            edges.extend(SyncEdge(source, load.stage_id) for source in ready)
            stages.append(load)
            ready = (load.stage_id,)
        aux = (p.has_a_log + p.dk * p.has_dt_bias) * _supply_bytes(1, "fp32") if p.use_gate_in_kernel else 0
        if aux:
            load = copy(f"{prefix}.gate_parameters", len(owners) * aux, "mte2_aiv", owners, load_rate,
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
            load = copy(f"{prefix}.{window}.input", reads, "mte2_aiv", active, load_rate,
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
                coefficients = vector(f"{prefix}.{i}.coefficients",
                                      ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", len(live) * coefficient_ops),)), live)
                edges.append(SyncEdge(handoff.stage_id, coefficients.stage_id))
                if previous_update:
                    edges.append(SyncEdge(previous_update, coefficients.stage_id))
                # recurrent_kda_arch35.h:127-191,235-314. The hot loop reads
                # the old UB bank twice and writes the new bank once.
                predict = state_pass(f"{prefix}.{i}.predict", predict_ops, predict_issues, live)
                update = state_pass(f"{prefix}.{i}.update", update_ops, update_issues, live, update=True)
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
                    store = copy(f"{prefix}.{i}.checkpoint", len(checkpoints) * state, "mte3", checkpoints,
                                 store_rate, store_issue_ms + flag_out + mutex)
                    edges.append(SyncEdge(update.stage_id, store.stage_id))
                    if i and (previous_checkpoint := checkpoints_pending[-1]):
                        edges.append(SyncEdge(previous_checkpoint, store.stage_id))
                    stages.append(store)
                    checkpoints_pending.append(store.stage_id)
                else:
                    checkpoints_pending.append(None)
            store = copy(f"{prefix}.{window}.output", tokens * p.dv * act, "mte3", active, store_rate,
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
    fp32 = _supply_bytes(1, "fp32")
    bf16 = _supply_bytes(1, "bf16")
    window_elems = _KDA_INPUT_WINDOW * _KDA_VF_DIM
    state = _KDA_STATE_BANKS * _KDA_VF_DIM**2 * fp32
    inputs = 2 * (window_elems * (_KDA_ACTIVATION_QUEUES * bf16 + fp32)
                  + _KDA_INPUT_WINDOW * _KDA_BETA_ROW_ALIGNMENT)
    parameters = 2 * _KDA_VF_DIM * fp32
    prediction = _KDA_VF_DIM * fp32
    return state + inputs + parameters + prediction


def _state_transfers(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: _PlacedRecurrentSpec,
) -> tuple[tuple[LeafStageSpec, ...], float]:
    """Map each claimed wire byte to a directed shared fabric port."""
    group = (op.hccl_group.value if op.hccl_group.present else None)
    if group is None or not hw.fabric.present or group.fabric_tier == "infer":
        raise ValueError("recurrent_state_transfer_requires_fabric_binding")
    tier = (tier_entry.value if (tier_entry := hw.fabric.value.tier(group.fabric_tier)).found else None)
    if tier is None:
        raise ValueError(f"recurrent_state_transfer_requires_fabric_tier:{group.fabric_tier}")
    rank = op.occurrence_key[2]
    if sum(item.byte_count for item in spec.state_transfers) != op.declared_work.hccl_bytes:
        raise ValueError("recurrent_state_transfer_byte_mismatch")
    peak = min(group.effective_rank_peak_gbps or tier.physical_peak_gbps, tier.physical_peak_gbps)
    rate = peak * tier.service_bw_gbps / tier.physical_peak_gbps
    if tier.switch_capacity_gbps.present:
        peak = min(peak, tier.switch_capacity_gbps.value)
        rate = min(rate, tier.switch_capacity_gbps.value)
    stages: list[LeafStageSpec] = []
    tier_name: str = tier.tier
    for i, item in enumerate(spec.state_transfers):
        route, port = item.route, item.port
        if (route.src_die == route.dst_die or route.fabric_tier != tier_name
                or route.src_die not in group.ranks or route.dst_die not in group.ranks
                or type(item.byte_count) is not int or item.byte_count <= 0
                or route.port_or_rail_id != port.port_or_rail_id):
            raise ValueError("recurrent_state_transfer_invalid_route")
        direction: Literal["tx", "rx"]
        if rank == route.src_die and route.direction in {"tx", "bidir"}:
            direction = "tx"
        elif rank == route.dst_die and route.direction in {"rx", "bidir"}:
            direction = "rx"
        else:
            raise ValueError("recurrent_state_transfer_invalid_direction")
        if port.direction not in {direction, "bidir"}:
            raise ValueError("recurrent_state_transfer_invalid_port_direction")
        work = FabricPipeWork("hccl_tx" if direction == "tx" else "hccl_rx", item.byte_count, "bytes", port)
        stages.append(LeafStageSpec(
            f"state_exchange.{i}", ResourceWorkTerms(extended=(work,)),
            latency_ms=(tier.latency_us + tier.switch_hops * tier.switch_hop_latency_us) / 1_000,
            latency_from_first_service=True,
            caps=(PipeCapTerm("hccl", rate * 1e6),),
            deliveries=(DeliveryTerm(f"hccl_{direction}_bytes", item.byte_count),),
        ))
    tx_bytes = sum(term.amount for st in stages for term in st.work.extended if term.pipe == "hccl_tx")
    rx_bytes = sum(term.amount for st in stages for term in st.work.extended if term.pipe == "hccl_rx")
    peak_dir_bytes = max(tx_bytes, rx_bytes) if (tx_bytes or rx_bytes) else op.declared_work.hccl_bytes
    return tuple(stages), peak_dir_bytes / (peak * 1_000)


@dataclass(frozen=True, slots=True)
class PlacedRecurrentLeaf(RecurrentLeaf):
    """Apply AIV head placement and explicit fabric bindings to recurrent work."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        spec = op.spec
        if not isinstance(spec, RecurrentKernelSpec):
            return RecurrentLeaf.build_program(self, op, hw)
        # The legacy chunk recipe keys its layout on the catalog ID. Keep
        # the occurrence's implementation ID and provenance on the receipt.
        if (spec.variant.startswith("gdn_prefill_")
                and abi.abi_id and abi.abi_id != abi.implementation_id
                and abi.implementation_id != cann_symbols.ChunkGatedDeltaRuleArch22):
            native_op = replace(op, abi_binding=replace(abi, implementation_id=abi.abi_id))
            program = RecurrentLeaf.build_program(self, native_op, hw)
            program = replace(program, implementation_id=abi.implementation_id,
                              lineage=replace(program.lineage, implementation_id=abi.implementation_id))
        else:
            program = RecurrentLeaf.build_program(self, op, hw)
        exchanges: tuple[LeafStageSpec, ...] = ()
        if isinstance(spec, _PlacedRecurrentSpec) and (spec.state_transfers or op.declared_work.hccl_bytes):
            exchanges, link_floor = _state_transfers(op, hw, spec)
            bound = program.lineage.theoretical_bound
            bound = replace(bound, link_floor_us=link_floor,
                            l_star_us=max(bound.compute_floor_us, bound.hbm_floor_us, bound.launch_floor_us, link_floor))
            program = replace(program, lineage=replace(program.lineage, theoretical_bound=bound),
                              total_work=replace(program.total_work, extended=tuple(
                                  term for stage in exchanges for term in stage.work.extended
                              )))
        stage_list: list[LeafStageSpec] = []
        native_edges: tuple[SyncEdge, ...] = ()
        for stage in program.stages:
            if stage.stage_id == "state_exchange" and exchanges:
                stage_list.extend(exchanges)
            elif stage.stage_id in {"recurrent_update", "verify_records", "replay_accepted_prefix"}:
                if not hw.microarch.present:
                    raise ValueError("recurrent_decode_requires_die_microarch")
                units = program.stream_overlap.aiv_core_partition or tuple(range(hw.microarch.value.aiv_count))
                if (hw.soc_arch == "A5" and abi.aclnn_symbol in _RECURRENT_KDA_SYMBOLS
                        and spec.variant == "kda_recurrent_decode" and spec.kda.present
                        and spec.kda.value.dk == spec.kda.value.dv == _KDA_VF_DIM):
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
                else:
                    stage_list.extend(_decode_waves(spec, stage, units))
            else:
                stage_list.append(stage)
        stages = tuple(replace(stage, stream_id=op.stream_id) for stage in stage_list)
        native_ids = {edge.dst_stage for edge in native_edges}
        edges: list[SyncEdge] = []
        exchange_ids = frozenset(stage.stage_id for stage in exchanges)
        previous_stages: list[str] = []
        idx = 0
        while idx < len(stages):
            if stages[idx].stage_id in exchange_ids:
                group: list[str] = []
                while idx < len(stages) and stages[idx].stage_id in exchange_ids:
                    group.append(stages[idx].stage_id)
                    idx += 1
                for src in previous_stages:
                    for dst in group:
                        edges.append(SyncEdge(src, dst))
                previous_stages = group
            else:
                sid = stages[idx].stage_id
                for src in previous_stages:
                    if sid not in native_ids:
                        edges.append(SyncEdge(src, sid))
                previous_stages = [sid]
                idx += 1
        return replace(program, stages=stages, sync_edges=(*edges, *native_edges))


RECURRENT_DESCRIPTOR = LeafKernelDescriptor(
    family_name="recurrent",
    supported_spec_kinds=frozenset({"recurrent", "cache_commit"}),
    owned_implementation_ids=frozenset({
        cann_symbols.ChunkGatedDeltaRule, cann_symbols.ChunkGatedDeltaRuleArch22, cann_symbols.ChunkGatedDeltaRuleArch35,
        cann_symbols.RecurrentGatedDeltaRule, "ChunkKdaFwd", "RecurrentKda",
        "triton_chunk_kda",
        "_commit_gdn_state_kernel", "_gdn_recoverssm_verify_kernel", "_kda_recoverssm_verify_kernel",
        "gdn_recoverssm_commit", "gdn_recoverssm_verify", "kda_recoverssm_commit", "kda_recoverssm_verify",
        "ssm_state_commit",
    }) | _GDN_STANDALONE_IMPLEMENTATIONS,
    kernel=PlacedRecurrentLeaf(),
    declared_feature_flags=frozenset(),
)
