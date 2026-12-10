# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build the logical recurrent attention layer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import ceil
from types import ModuleType
from typing import TYPE_CHECKING, Protocol, TypedDict, Unpack

from mindie_agent.sim.catalog.attention_common import AttentionResult
from mindie_agent.sim.catalog.config import config_mapping
from mindie_agent.sim.catalog.ops import comm_op, vector_op
from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import (
    KDA_NATIVE_DECODE_DIM,
    CausalConvParams,
    GdnParams,
    KdaParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
    gdn_gate_work,
    kda_gate_work,
)
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
    OpPointwiseContract,
    OpRecurrentContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.op_semantics import OpAlgebraicSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.prediction.frontend import kda_projection_builders
from mindie_agent.sim.prediction.frontend.context_parallel_builders import pcp_uniform_peer_rows
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_pcp_hidden_gather_restore,
    emit_pcp_restore_unpermute,
)
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.lowering import Builder
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    GDN_CHUNK64_TOKENS,
)
from mindie_agent.sim.prediction.operators.recurrent.leaf import KDA_RECOVER_SSM_VERIFY
from mindie_agent.sim.prediction.projections import (
    kda_nonmixed_affine_realizations,
    kda_projections,
)
from mindie_agent.sim.prediction.tensors import TensorLowering
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import wire_integer
from mindie_agent.sim.schema.parallel import GlobalRank

from . import recurrent_linear_geometry
from .gdn_linear_builders import (
    GdnDecodeOptions,
    _gdn_decode,
    _gdn_gating,
    _gdn_prefill,
    _gdn_projections,
)
from .kda_speculative_builders import (
    KDA_RECOVER_VERIFY_SOURCE as _KDA_RECOVER_VERIFY_SOURCE,
)
from .kda_speculative_builders import (
    KDA_RECURRENT_ABI as _KDA_RECURRENT_ABI,
)
from .kda_speculative_builders import (
    KDA_RECURRENT_SOURCE as _KDA_RECURRENT_SOURCE,
)
from .kda_speculative_builders import (
    build_kda_spec_scatter_contract,
    build_kda_write_output_contract,
)
from .recurrent_builders import record_head_bytes
from .recurrent_linear_geometry import (
    BF16_BYTES,
    CONV,
    DECODE_OPS_PER_STATE_ELEMENT,
    DEFAULT_CHUNK_TOKENS,
    FLOPS_PER_MAC,
    GATING,
    GDN_GATING_OPS_PER_HEAD,
    GDN_L2_NORM_OPS,
    GDN_RECURRENT_RECIPE,
    KDA_BETA_OPS,
    KDA_DECAY_OPS,
    KDA_DECLARED_UB_BYTES,
    KDA_HEAD_TILE_ALIGNMENT,
    KDA_HOST_KEY_WORKSPACE_ROWS,
    KDA_HOST_UB_GUARD_BYTES,
    KDA_MAX_QUERY_ROWS,
    KDA_PREFILL_STATE,
    KDA_PRODUCT_COUNT,
    KDA_RECURRENT_ARCH22,
    KDA_RECURRENT_ARCH35,
    KDA_SOLVE_COST_EXPONENT,
    KDA_SYNC_BUFFER_BYTES,
    KDA_VALUE_TILE_ALIGNMENT,
    OUTPUT_NORM_GATE_OPS_PER_ELEMENT,
    PREFILL_OPS_PER_STATE_ELEMENT,
    QK_INPUTS,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView


    _CacheIds = dict[int | tuple[str, int], str]
    _LayerIds = dict[int, str]
    _MemberViews = tuple[tuple[RequestView, ...], ...]
    _GbsaCache = dict[tuple[int, int, int, int, int, int, int, str], str]

    class _LinearOptions(TypedDict, total=False):
        quant: QuantSpec | None
        cache_ids: _CacheIds
        topk_ids: _LayerIds
        index_cache_ids: _LayerIds
        candidate_ids: _LayerIds
        stage_of: Callable[[int], int]
        cp_interleave_size: int
        reuse_index_selection: bool
        shared_topk: _LayerIds
        dcp_cohort_views_by_member: _MemberViews | None
        dcp_local_pos: int
        gbsa_metadata_cache: _GbsaCache | None


    class _Communicate(Protocol):
        def __call__(
            self, name: str, deps: tuple[str, ...], volume: float, family: str,
            axis: str = ..., /, *, dtype: str, shape: tuple[int, ...] = ...,
        ) -> str: ...


_recurrent_frontend: ModuleType = recurrent_linear_geometry


def _option_text(options: Mapping[str, JsonValue], key: str, default: str) -> str:
    value = options.get(key, JsonNull.NULL)
    if value is JsonNull.NULL:
        return default
    if isinstance(value, str):
        return value
    raise ModelingError(f"recurrent_option_text_required:{key}")


def _option_int(options: Mapping[str, JsonValue], key: str, default: int) -> int:
    value = options.get(key, JsonNull.NULL)
    return default if value is JsonNull.NULL else wire_integer(value, f"recurrent_option_integer_required:{key}")


def _tensor_layouts(runtime: Software | None) -> Mapping[str, Mapping[str, str]]:
    layouts: dict[str, Mapping[str, str]] = {}
    if runtime is not None:
        for operator, raw in runtime.tensor_layouts.items():
            if isinstance(raw, Mapping):
                layouts[operator] = {port: _option_text(raw, port, "") for port in raw}
    return layouts


def _gdn_options(options: Mapping[str, JsonValue]) -> GdnDecodeOptions:
    programs = options.get("gating_programs", JsonNull.NULL)
    return GdnDecodeOptions(
        _option_int(options, "cache_index_row_stride", 1),
        _option_text(options, "recurrent_implementation", "analytical"),
        Slot.of(_option_int(options, "gating_programs", 1)) if programs is not JsonNull.NULL else EMPTY_SLOT,
    )


def _emit_vector(
    b: Builder, name: str, deps: tuple[str, ...], elements: int, operations: int, *,
    family: str = "elementwise", dtype: str = "", shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
    recipe: str = "",
    read_bytes_override: Slot[float] = EMPTY_SLOT, write_bytes_override: Slot[float] = EMPTY_SLOT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT, ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
) -> str:
    return b.add(vector_op(
        op_id=b.prefix + "." + name, deps=deps, elements=elements, ops_per_element=operations,
        recipe=recipe or name, family=family, dtype=dtype or b.model.activation_dtype, shape=shape,
        read_bytes_override=read_bytes_override, write_bytes_override=write_bytes_override,
        execution=execution, ports=ports, quant_contract=quant_contract, semantics=semantics, **b.common,
    ))


def _emit_linear_output(
    b: Builder, deps: tuple[str, ...], gate: str, tokens: int, heads: int, dv: int, tp: int,
) -> AttentionResult:
    kind, hidden = b.plan.attention, b.model.hidden_size
    dtype = b.model.activation_dtype
    item = dtype_bytes(dtype)
    width = heads * dv
    native_kind = "_layer_norm_fwd_1pass_kernel_npu" if kind == "gdn" else "layer_norm_gated_fwd_kernel"
    normalized = _emit_vector(
        b, "linear_output_norm_gate", (*deps, gate), tokens * width, OUTPUT_NORM_GATE_OPS_PER_ELEMENT,
        shape=Slot.of((tokens * heads, dv)), read_bytes_override=Slot.of((QK_INPUTS * tokens * width + dv) * item),
        write_bytes_override=Slot.of(tokens * width * item),
        execution=OpExecutionContract(
            pointwise=OpPointwiseContract(norm_type=Slot.of("rmsnorm"), norm_has_weight=Slot.of(True),
                                         norm_has_bias=Slot.of(False), reduction_width=Slot.of(dv),
                                         gate_present=Slot.of(True)),
            recurrent=OpRecurrentContract(recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(kind))),
            lowering=OpLoweringContract(native_kinds=(SymbolName(native_kind), SymbolName("FusedRMSNormGated"))),
            fusion=OpFusionContract(fusion_role=Slot.of("gated_rmsnorm"), member_recipes=("rmsnorm", "gate")),
        ),
    )
    last = b.matrix("linear_output", (normalized,), tokens, hidden, width, category=f"{kind}.o")
    if tp > 1:
        last = b.add(comm_op(
            op_id=b.prefix + ".linear_reduce", deps=(last,), family="allreduce", recipe="linear_reduce",
            link_bytes=QK_INPUTS * (tp - 1) / tp * tokens * hidden * item, shape=(tokens, hidden), dtype=dtype,
            sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(tp)),
            **b.common,
        ))
    return AttentionResult(ops=b.ops, last=last)


def _pcp_placement(b: Builder) -> tuple[int, tuple[str, ...], str]:
    placement = b.common
    stage, requests, phase = placement["stage"], placement["requests"], placement["phase"]
    if not isinstance(stage, int) or not isinstance(requests, tuple) or not isinstance(phase, str):
        raise ModelingError("kda_pcp_placement_invalid")
    return stage, requests, phase


def _kda_pcp_entry(
    b: Builder, deps: str, views: Sequence[RequestView], tokens: int, pcp: int, runtime: Software | None,
) -> tuple[str, Sequence[RequestView], int]:
    prefill = any(view.phase == "prefill" for view in views)
    peer_rows, global_rows = (pcp_uniform_peer_rows(views, pcp, local_rows=tokens)
                             if prefill else (tokens, tokens * pcp))
    plan: LayerPlan = b.plan
    model: ModelSpec = b.model
    ops: list[OpSpec] = b.ops
    prefix: str = b.prefix
    stage, requests, phase = _pcp_placement(b)
    compact = plan.kda_batch_chunk_norm
    restored_rows = global_rows if compact else peer_rows * pcp
    gather = emit_pcp_hidden_gather_restore(
        ops, prefix=prefix, gather_name="kda_pcp_gather", restore_name="kda_pcp_restore",
        stage=stage, layer=plan.index, requests=requests, mode=phase,
        dep=deps, local_rows=tokens, global_rows=restored_rows, hidden=model.hidden_size,
        pcp=pcp, act_dtype=model.activation_dtype, runtime=runtime, source="kda_pcp",
        per_peer_rows=peer_rows, restore_meta=() if compact else (("pcp_zero_mask_padding", True),),
    )
    global_views = tuple(
        replace(view, q_len=view.global_q_len, query_ranges=((0, view.global_q_len),))
        if view.phase == "prefill" and view.global_q_len else view
        for view in views
    )
    return gather, global_views, restored_rows


def _kda_output(
    b: Builder, outputs: tuple[str, ...], gate: str, tokens: int, heads: int, dv: int,
    parallel: ParallelSpec, *, pcp: int, local_tokens: int, gathered: bool, prefill: bool,
) -> AttentionResult:
    if pcp == 1:
        return _emit_linear_output(b, outputs, gate, tokens, heads, dv, parallel.tp)
    result = _emit_linear_output(b, outputs, gate, tokens, heads, dv, 1)
    model: ModelSpec = b.model
    plan: LayerPlan = b.plan
    ops: list[OpSpec] = b.ops
    communicate: _Communicate = b.communicate
    hidden = model.hidden_size
    dtype = model.activation_dtype
    row_bytes = hidden * dtype_bytes(dtype)
    if gathered and prefill and plan.kda_batch_chunk_norm:
        last = communicate(
            "kda_pcp_reduce_scatter", (result.last,), local_tokens * row_bytes * (pcp - 1),
            "reduce_scatter", "pcp", dtype=dtype, shape=(local_tokens, hidden),
        )
    else:
        last = communicate(
            "kda_pcp_allreduce", (result.last,), QK_INPUTS * (pcp - 1) / pcp * tokens * row_bytes,
            "allreduce", "pcp", dtype=dtype, shape=(tokens, hidden),
        )
        if gathered:
            prefix: str = b.prefix
            stage, requests, phase = _pcp_placement(b)
            last = emit_pcp_restore_unpermute(
                ops, prefix=prefix, name="kda_pcp_scatter", stage=stage, layer=plan.index,
                requests=requests, mode=phase, dep=last,
                global_rows=local_tokens, row_bytes=row_bytes, dtype=dtype,
                meta_extra=(("pcp_zero_mask_padding", True),) if not plan.kda_batch_chunk_norm else (),
            )
    tp = parallel.tp
    if tp > 1:
        last = communicate("linear_reduce", (last,), QK_INPUTS * (tp - 1) / tp * local_tokens * row_bytes,
                             "allreduce", dtype=dtype, shape=(local_tokens, hidden))
    return AttentionResult(ops=ops, last=last)


def _kda_prefill(
    b: Builder, conv: tuple[str, ...], decay: str, beta: str,
    shape: tuple[int, int, int, int], execution: OpExecutionContract, geometry: RecurrentKernelSpec,
    *, beta_preprocessed: bool, native: bool,
) -> str:
    """Declare the packed KDA prefill products, WY transform, recurrence, and output."""
    tokens, heads, dk, dv = shape
    chunk = execution.recurrent.chunk.value
    chunks = execution.recurrent.chunks.value
    lengths = geometry.lengths
    dtype = geometry.dtype
    pairs = sum(min(chunk, length - start) ** 2
                for length in lengths for start in range(0, length, chunk))
    active_tokens = sum(lengths)
    item = dtype_bytes(dtype)
    scores = pairs * heads * dtype_bytes("fp32")
    state = chunks * heads * dk * dv * dtype_bytes(geometry.state_dtype)

    if not beta_preprocessed:
        beta = _emit_vector(b, "linear_beta_sigmoid", (beta,), tokens * heads, KDA_BETA_OPS,
                        family="sigmoid", dtype="fp32", shape=Slot.of((tokens, heads)))
    gated = _emit_vector(b, "delta_gates", (decay, beta), tokens * heads * dk, KDA_DECAY_OPS,
                     dtype=dtype, shape=Slot.of((tokens, heads, dk)))
    out_dtype = Slot.of(parse_dtype_code(dtype))
    ports = OpPortContract(tensor_outputs=(
        TensorGeometry(PortName("output"), out_dtype, Slot.of(shape)),
    ))
    products = b.work(
        "chunk_products", (gated, *conv), shape, family="recurrent_local", dtype=dtype,
        flops=FLOPS_PER_MAC * KDA_PRODUCT_COUNT * pairs * heads * dk,
        write=KDA_PRODUCT_COUNT * scores, execution=execution, ports=ports,
    )
    solved = b.work(
        "triangular_solve", (products,), (chunks, heads, chunk, chunk),
        family="triangular_solve", dtype=dtype, read=scores, write=scores,
        flops=sum(min(chunk, length - start) ** KDA_SOLVE_COST_EXPONENT
                  for length in lengths for start in range(0, length, chunk)) * heads,
    )
    wy = b.work(
        "wy_transform", (solved,), shape, family="recurrent_local", dtype=dtype,
        flops=FLOPS_PER_MAC * pairs * heads * (dk + dv), read=scores,
        write=active_tokens * heads * (dk + dv) * item, execution=execution, ports=ports,
    )
    scan = b.work(
        "recurrent_scan0", (wy, *conv), shape, family="recurrent_scan",
        recipe=f"vllm_{KDA_PREFILL_STATE}" if native else "recurrent_scan0",
        dtype=dtype, execution=execution, ports=ports, read=state, write=state,
        flops=PREFILL_OPS_PER_STATE_ELEMENT * active_tokens * heads * dk * dv,
    )
    if native:
        b.ops[-1] = replace(b.ops[-1], source_boundary="kernel")
    ports = OpPortContract(tensor_outputs=(
        TensorGeometry(PortName("output"), out_dtype, Slot.of((tokens, heads, dv))),
    ))
    return b.work(
        "recurrent_output", (scan, *conv), shape, family="recurrent_output", dtype=dtype,
        flops=FLOPS_PER_MAC * (active_tokens * dk + pairs) * heads * dv,
        read=state, write=active_tokens * heads * dv * item, execution=execution, ports=ports,
    )


def _wy_cube_speculative_verify(
    runtime: Software | None, feature_plan: ResolvedFeaturePlan | None,
) -> bool:
    if feature_plan is not None:
        return feature_plan.speculative.wy_cube_speculative_verify
    if runtime is None:
        return False
    if runtime.engine_feature_essence.present:
        return runtime.engine_feature_essence.value.speculative.cube_speculative_verify
    return bool(declared_field(runtime.metadata, "wy_cube_speculative_verify").value_or(False))


def _kda_pcp_sharding_enabled(
    runtime: Software | None, feature_plan: ResolvedFeaturePlan | None,
) -> bool:
    if feature_plan is not None:
        return feature_plan.parallel.kda_pcp_head_sharding
    if runtime is None:
        return True
    entries = runtime.metadata
    feature_report = config_mapping(
        declared_field(entries, "feature_track_report").value_or(JsonNull.NULL),
    )
    excluded = feature_report.get("explicit_excluded")
    if isinstance(excluded, (tuple, list)) and "kda_pcp_head_sharding" in excluded:
        return False
    explicit = declared_field(entries, "kda_pcp_head_sharding")
    if explicit.present:
        return bool(explicit.value)
    return declared_field(entries, "kda_parallel_axis").value_or("") != "tp"


def _kda_decode(
    b: Builder, deps: tuple[str, ...], views: Sequence[RequestView], implementation: str,
    options: Mapping[str, JsonValue], keys: int, heads: int, dk: int, dv: int,
    runtime: Software | None, *, feature_plan: ResolvedFeaturePlan | None = None,
) -> str:
    """Declare the selected RecurrentKda call and its speculative state outputs."""
    lengths = tuple(view.q_len for view in views)
    rows = sum(lengths)
    speculative = any(q > 1 for q in lengths)
    recover = speculative and runtime is not None and runtime.recover_ssm
    stride = max(lengths)
    if recover and runtime is not None:
        proposals = max(resolve_speculative_proposals(runtime),
                        max(view.draft_proposal_tokens for view in views))
        stride = _option_int(options, "record_stride", max(stride, proposals + 1))
        if stride < max(lengths):
            raise ModelingError("recurrent_kda_record_stride_below_query_width")
    wy = speculative and _wy_cube_speculative_verify(runtime, feature_plan)
    state_dtype = b.plan.recurrent_state_dtype
    arch22 = implementation == KDA_RECURRENT_ARCH22
    internal_beta = recover or bool(options.get("use_beta_sigmoid", False))
    beta_dtype = "bf16" if recover else _option_text(options, "beta_dtype", "bf16" if internal_beta else "fp32")
    gate_dtype = "bf16" if recover else _option_text(options, "gate_dtype", "bf16")
    has_a_log = bool(options.get("has_a_log", True))
    has_dt_bias = bool(options.get("has_dt_bias", True))
    safe_gate = bool(options.get("safe_gate", True))
    state_item, fp32 = dtype_bytes(state_dtype), dtype_bytes("fp32")
    state = dk * dv * state_item

    # In the source work floor, Arch22 reuses one beta row per sequence.
    # Arch35 loads it for each value head and applies sigmoid in each value tile.
    beta_loads = rows * (1 if arch22 else heads)
    aligned_heads = align_up(heads, KDA_HEAD_TILE_ALIGNMENT)
    fixed = KDA_MAX_QUERY_ROWS * (fp32 * (QK_INPUTS * dk + aligned_heads) + BF16_BYTES * dv)
    working = (fixed + KDA_SYNC_BUFFER_BYTES + KDA_HOST_UB_GUARD_BYTES
               + KDA_MAX_QUERY_ROWS * fp32 * (dv + KDA_HOST_KEY_WORKSPACE_ROWS * dk + aligned_heads))
    per_value = QK_INPUTS * state_item * dk + BF16_BYTES + KDA_MAX_QUERY_ROWS * (dk + 1)
    value_step = int((KDA_DECLARED_UB_BYTES - working) // per_value) // KDA_VALUE_TILE_ALIGNMENT * KDA_VALUE_TILE_ALIGNMENT
    if value_step < KDA_VALUE_TILE_ALIGNMENT:
        raise ModelingError("recurrent_kda_source_ub_has_no_valid_value_tile")
    head_rows = rows * heads
    request_heads = len(lengths) * heads
    read = (request_heads * (state + fp32 * (int(has_a_log) + dk * int(has_dt_bias)))
            + head_rows * ((QK_INPUTS * dk + dv) * BF16_BYTES + dk * dtype_bytes(gate_dtype))
            + beta_loads * heads * dtype_bytes(beta_dtype))
    geometry = RecurrentKernelSpec(
        variant="recover_ssm_verify" if recover else "kda_recurrent_decode", lengths=lengths,
        state_dtype=parse_dtype_code(state_dtype),
        cache_indices=tuple(view.state_slot for view in views), has_initial_state=(True,) * len(views),
        recover_ssm=Slot.of(RecoverSsmParams(
            max_num_seqs=max(runtime.max_num_seqs, len(views)), kg_dtype=DTypeCode.BF16, single_checkpoint=True,
        )) if recover and runtime is not None else EMPTY_SLOT,
        kda=Slot.of(KdaParams(
            heads, keys, dk, dv, use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid=internal_beta, safe_gate=safe_gate,
            allow_neg_eigval=bool(options.get("allow_neg_eigval")), has_a_log=has_a_log,
            has_dt_bias=has_dt_bias, state_v_first=True,
            gate_dtype=parse_dtype_code(gate_dtype), beta_dtype=parse_dtype_code(beta_dtype),
            wy_cube_verify=wy, inplace_final_state=not recover,
        )),
    )
    params = geometry.kda.value
    vector = (head_rows * sum(params.native_decode_step_work()) if not arch22 and dk == dv == KDA_NATIVE_DECODE_DIM
              else params.reference_decode_work(rows))
    state_dtype_code = DTypeCode(state_dtype)
    scan_inputs: tuple[TensorGeometry, ...] = (
        TensorGeometry(PortName("q"), Slot.of(DTypeCode.BF16), Slot.of((rows, keys, dk))),
        TensorGeometry(PortName("k"), Slot.of(DTypeCode.BF16), Slot.of((rows, keys, dk))),
        TensorGeometry(PortName("v"), Slot.of(DTypeCode.BF16), Slot.of((rows, heads, dv))),
    )
    if recover:
        scan_inputs = (
            *scan_inputs,
            TensorGeometry(PortName("raw_g"), Slot.of(DTypeCode.BF16), Slot.of((rows, keys, dk))),
            TensorGeometry(PortName("raw_beta"), Slot.of(DTypeCode.BF16), Slot.of((rows, heads))),
            TensorGeometry(PortName("state"), Slot.of(state_dtype_code), Slot.of((len(views), heads, dv, dk))),
        )
    scan_outputs: tuple[TensorGeometry, ...] = (
        TensorGeometry(PortName("out"), Slot.of(DTypeCode.BF16), Slot.of((rows, heads, dv))),
    )
    if recover:
        scan_outputs = (
            *scan_outputs,
            TensorGeometry(PortName("replay"), Slot.of(DTypeCode.FP32), Slot.of((len(views), stride, heads, dv, dk))),
        )
    scan_call = NativeCallDeclaration(
        abi_id=Slot.of(KDA_RECOVER_SSM_VERIFY if recover else _KDA_RECURRENT_ABI),
        caller=Slot.of(KDA_RECOVER_SSM_VERIFY if recover else "RecurrentKda"),
        source=Slot.of(_KDA_RECOVER_VERIFY_SOURCE if recover else _KDA_RECURRENT_SOURCE),
        inputs=scan_inputs,
        outputs=scan_outputs,
        native_kinds=(KDA_RECOVER_SSM_VERIFY,) if recover else ("RecurrentKda",),
    )
    execution = OpExecutionContract(
        lowering=OpLoweringContract(
            native_kind=Slot.of(SymbolName("RecurrentKda")), implementation=Slot.of(implementation),
            invocation_class=Slot.of("vector"), program_kind=Slot.of("recurrent_vector"),
            kernel=Slot.of(SymbolName(KDA_RECOVER_SSM_VERIFY)) if recover else EMPTY_SLOT,
            native_call=Slot.of(scan_call),
            resource_work=Slot.of(ResourceWorkTerms(mte2_aiv_bytes=read)),
        ),
        recurrent=OpRecurrentContract(
            recurrent_attention_kind=Slot.of("kda"), dk=Slot.of(dk), dv=Slot.of(dv),
            recover_ssm=Slot.of(recover), wy_cube_speculative_verify=Slot.of(wy),
            state_contract=Slot.of("compact_record" if recover else "inplace_per_query_checkpoint"),
            history_shape=Slot.of((len(views), stride, heads, dv, dk)) if recover else EMPTY_SLOT,
        ),
        kernels=Slot.of(KernelExecutionDeclarations(
            recurrent=Slot.of(geometry), key_heads=Slot.of(keys), native_requests=Slot.of(len(views)),
        )),
    )
    record = record_head_bytes(dk, dv, b.model.activation_dtype)
    writes = sum(q * heads * (record if recover and q > 1 else state) for q in lengths)
    recipe = "kda_recurrent_raw_beta" if internal_beta else f"vllm_{implementation}"
    op_id = b.work(
        "recurrent_scan0", tuple(dict.fromkeys(deps, False)), (rows, heads, dk, dv),
        family="recurrent_scan", dtype="bf16", recipe=recipe,
        read=read, write=writes + head_rows * dv * BF16_BYTES, vector=vector, execution=execution,
        ports=OpPortContract(
            tensor_inputs=scan_inputs,
            tensor_outputs=scan_outputs,
        ),
    )
    b.ops[-1] = replace(b.ops[-1], layout="TND", source_boundary="kernel",
                        coverage="source_selected_recurrent_kernel",
                        requests=tuple(view.request_id for view in views))
    output_writeback = bool(options["output_writeback"]) if "output_writeback" in options else b.plan.kda_output_writeback
    if recover:
        commit: Callable[[Builder, str, Sequence[RequestView], int, int, int, int], None] = _recurrent_frontend.emit_commit_op
        commit(b, op_id, views, keys, heads, dk, dv)
    elif output_writeback and all(view.q_len == 1 for view in views):
        # Upstream ``glm5next/ops/kda.py:48`` & ``output_writeback.py:40``: pure decode
        # writes the recurrent output buffer via Triton ``_write_output``.
        out_shape, out_bytes, ports, write_semantics, write_exec = build_kda_write_output_contract(
            source_op_id=op_id, rows=rows, heads=heads, dv=dv, num_views=len(views),
        )
        op_id = _emit_vector(
            b, "recurrent_write_output", (op_id,), rows * heads * dv, 0,
            dtype="bf16", shape=Slot.of(out_shape),
            read_bytes_override=Slot.of(out_bytes), write_bytes_override=Slot.of(out_bytes),
            ports=ports, semantics=Slot.of(write_semantics), execution=write_exec,
        )
    elif output_writeback and any(view.q_len > 1 for view in views):
        # Upstream ``glm5next/kda.py:772-775``: non-RecoverSSM speculative decode
        # scatters ``spec_output`` into ``core_attn_out`` via ``index_copy_``.
        out_shape, read_b, write_b, scatter_ports, scatter_sem, scatter_exec = build_kda_spec_scatter_contract(
            source_op_id=op_id, rows=rows, heads=heads, dv=dv,
        )
        op_id = _emit_vector(
            b, "recurrent_write_output", (op_id,), rows * heads * dv, 0,
            family="tensor_copy", recipe="kda_spec_output_scatter",
            dtype="bf16", shape=Slot.of(out_shape),
            read_bytes_override=Slot.of(read_b), write_bytes_override=Slot.of(write_b),
            ports=scatter_ports, semantics=Slot.of(scatter_sem), execution=scatter_exec,
        )
    return op_id


def linear(
    *, prefix: str, plan: LayerPlan, views: Sequence[RequestView], stage: int,
    deps: str, model: ModelSpec, parallel: ParallelSpec, mode: str,
    padded_tokens: int, policy: AttentionPolicy | None = None, runtime: Software | None = None,
    feature_plan: ResolvedFeaturePlan | None = None, machine: Hardware | None = None,
    physical_rank: int | None = None, explicit_physical_rank: bool = False, **_: Unpack[_LinearOptions],
) -> AttentionResult:
    """Emit the layer's logical operators for the hub's recurrent and convolution leaves."""
    kind = plan.attention
    if kind not in {"gdn", "kda"}:
        raise ModelingError(f"unmodeled_recurrent_attention:{kind}")

    build: Callable[[str, LayerPlan, int, Sequence[RequestView], ModelSpec, str], Builder] = Builder
    b = build(prefix, plan, stage, views, model, mode)
    work = b.work
    hidden = model.hidden_size
    tokens = padded_tokens
    sharded = kind == "kda" and parallel.pcp > 1 and _kda_pcp_sharding_enabled(runtime, feature_plan)
    kda_pcp = parallel.pcp if sharded else 1
    gathered = sharded and (not plan.kda_batch_chunk_norm or any(view.phase == "prefill" for view in views))
    if gathered:
        deps, views, tokens = _kda_pcp_entry(b, deps, views, tokens, kda_pcp, runtime)
    active = tuple(view for view in views if not view.padding)
    lengths = tuple(view.q_len if not view.padding else 0 for view in views)
    decode = bool(active) and all(view.phase == "decode" for view in active)
    lowerings = runtime.kernels.get("lowerings", {}) if runtime is not None else {}
    selector = ("gdn_decode" if decode else "gdn_prefill") if kind == "gdn" else "kda"
    selected = select(lowerings, selector)
    options = dict(selected.options) if selected else {}

    analytical_prefill = (
        selected is None and parallel.pcp == 1
        and bool(views) and all(view.phase == "prefill" and view.q_len > 0 for view in views)
    )
    tp = parallel.tp
    head_shards = tp * kda_pcp
    total_keys = plan.linear_key_heads or plan.linear_heads
    keys = ceil(total_keys / head_shards)
    heads = ceil((plan.linear_value_heads or plan.linear_heads) / head_shards)
    dk = plan.linear_key_head_dim or plan.linear_head_dim
    dv = plan.linear_head_dim
    if kind == "gdn":
        if tp > total_keys and (tp % total_keys or QK_INPUTS * total_keys * dk % tp):
            raise ModelingError(f"gdn_decode_requires_divisible_key_head_replication:{total_keys}:{tp}")
        if heads % keys:
            raise ModelingError("gdn_decode_requires_integer_value_to_key_head_ratio")
    key_width, value_width = keys * dk, heads * dv
    channels = QK_INPUTS * key_width + value_width
    dtype = model.activation_dtype

    tensors = TensorLowering(b, _tensor_layouts(runtime))
    tensor_views: kda_projection_builders._ProjectionTensors = tensors
    chunk = policy.recurrent_chunk if policy is not None else DEFAULT_CHUNK_TOKENS
    if type(chunk) is not int or chunk <= 0:
        raise ModelingError("recurrent_chunk_must_be_positive")
    recurrent_inputs: tuple[str, ...]
    conv_deps: tuple[str, ...]
    if kind == "gdn":
        recover = runtime is not None and runtime.recover_ssm
        if decode and dtype == "bf16" and (selected or recover and any(view.q_len > 1 for view in active)):
            return _gdn_decode(
                b, tensors, views, deps, tokens, channels, keys, heads, dk, dv, tp, _gdn_options(options), runtime,
                analytical_recipe="decode_recurrent_scan" if selected else "recurrent_scan0",
            )
        if ((selected or parallel.pcp > 1) and runtime is not None and dtype == "bf16"
                and any(view.phase == "prefill" for view in views)):
            pcp_rank = None
            if parallel.pcp > 1 and explicit_physical_rank and physical_rank is not None:
                if machine is None:
                    raise ModelingError(f"gdn_pcp_rank_requires_placement:{physical_rank}")
                coord = machine.validate_placement(parallel).coord_for_physical_rank(GlobalRank(physical_rank))
                pcp_rank = coord.pcp_lane
            binding = select(lowerings, "gdn_decode")
            decode_options = _gdn_options(binding.options if binding is not None else {})
            return _gdn_prefill(
                b, tensors, views, deps, tokens, channels, keys, heads, dk, dv, tp, runtime,
                chunk=GDN_CHUNK64_TOKENS if parallel.pcp > 1 else chunk, pcp=parallel.pcp,
                pcp_rank=pcp_rank, decode_options=decode_options,
            )
        conv_view, gate_view, gate_inputs = _gdn_projections(
            b, tensors, deps, tokens, keys, heads, dk, dv, tp, "analytical",
        )
        conv_input = tensor_views.require(conv_view, "short_convolution", "input",
                                     name="convolution_input_contiguous")
        conv_deps = (conv_input.producer,)
        gate_views = tuple(tensor_views.require(view, "gdn_gating", name, name=f"gate_{name}_contiguous")
                           for name, view in zip(("beta", "alpha"), gate_inputs, strict=True))
        gate_deps = tuple({view.producer: None for view in gate_views})
        gate = gate_view.producer
        if not analytical_prefill:
            gated = _emit_vector(b,
                GATING, gate_deps, tokens * heads, GDN_GATING_OPS_PER_HEAD,
                family="gdn_gating", shape=Slot.of((tokens, heads)),
                execution=OpExecutionContract(recurrent=OpRecurrentContract(recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(kind)))),
            )
            recurrent_inputs = (gated,)
    else:
        if decode and runtime is not None and runtime.recover_ssm and any(view.q_len > 1 for view in active):
            options.update(use_beta_sigmoid=True, beta_dtype="bf16")
        projection = select(lowerings, "kda_input_projection")
        if projection is not None:
            from mindie_agent.sim.prediction.transforms import activation_quantization

            if decode and all(view.q_len == 1 for view in active):
                options.update(use_beta_sigmoid=False, beta_dtype="fp32")
            projected = kda_projection_builders.lower(
                b, tensors, plan=plan, tokens=tokens, hidden=hidden, key_width=key_width,
                value_width=value_width, heads=heads, dk=dk, deps=deps,
                beta_preprocessed=not bool(options.get("use_beta_sigmoid", False)),
                quantize=activation_quantization,
            )
            qkv = projected["sources"]
            gate = projected["output_gate"]
            beta = projected["raw_beta"] if bool(options.get("use_beta_sigmoid", False)) else projected["beta"]
            decay = projected["decay"]
        else:
            qkv, gate, beta, decay = kda_projections(
                b, plan=plan, tokens=tokens, hidden=hidden, key_width=key_width,
                value_width=value_width, heads=heads, dk=dk, deps=deps,
                runtime=runtime, machine=machine,
            )
        if projection is None:
            recover = decode and runtime is not None and runtime.recover_ssm and any(v.q_len > 1 for v in active)
            conv_deps, gate, beta = kda_nonmixed_affine_realizations(
                b, plan=plan, qkv=qkv, gate=gate, beta=beta, tokens=tokens, heads=heads,
                decode=decode, analytical_prefill=analytical_prefill,
                use_beta_sigmoid="use_beta_sigmoid" in options and bool(options["use_beta_sigmoid"]),
                recover=recover, beta_ops=KDA_BETA_OPS,
            )
        else:
            conv_deps = tuple({producer: None for producer in qkv})
        recurrent_inputs = (decay, beta)

    initial = tuple(bool(view.context or view.state_version) and not view.padding for view in views)
    indices = tuple(view.state_slot if not view.padding else EMPTY_SLOT for view in views)
    conv = conv_deps
    if plan.conv_kernel and (analytical_prefill or (kind == "kda" and decode)):
        item = dtype_bytes(dtype)
        rows = sum(lengths)
        history = max(0, plan.conv_kernel - 1) * len(active)
        conv_params = CausalConvParams(
            channels, plan.conv_kernel, mode="incremental" if decode else "varlen",
            has_bias=False, activation="none", state_history_slots=max(0, plan.conv_kernel - 1),
        )
        conv = (_emit_vector(b,
            "short_convolution", conv_deps, sum(conv_params.arithmetic(lengths, indices)), 1,
            shape=Slot.of((tokens, channels)),
            read_bytes_override=Slot.of((rows + history + plan.conv_kernel) * channels * item),
            write_bytes_override=Slot.of((rows + history) * channels * item),
            execution=OpExecutionContract(
                recurrent=OpRecurrentContract(kernel_width=Slot.of(plan.conv_kernel)),
                pointwise=OpPointwiseContract(activation=Slot.of("none")),
                kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(RecurrentKernelSpec(
                    variant="causal_conv_update" if decode else "causal_conv_prefill", lengths=lengths,
                    dtype=parse_dtype_code(dtype), state_dtype=parse_dtype_code(plan.conv_state_dtype),
                    cache_indices=indices, has_initial_state=initial,
                    causal_conv=Slot.of(conv_params),
                )))),
            ),
        ),)
    elif plan.conv_kernel:
        conv_shape = (tokens, channels)
        total = sum(lengths)
        history = plan.conv_kernel - 1
        weights = plan.conv_kernel * channels
        previous = sum(view.context > 0 for view in active) * history
        item = dtype_bytes(dtype)
        conv_params = CausalConvParams(
            channels, plan.conv_kernel, mode="incremental" if decode else "varlen",
            has_bias=False, activation="silu", state_history_slots=history, seq_lengths=lengths,
        )
        conv = (work(
            "short_convolution", conv_deps, conv_shape, family="conv1d", dtype=dtype,
            read=((total + previous) * channels + weights) * item,
            write=(total + len(active) * history) * channels * item,
            vector=sum(conv_params.arithmetic(lengths, indices)),
            recipe=CONV if decode and kind == "gdn" and selected else "short_convolution",
            execution=OpExecutionContract(
                recurrent=OpRecurrentContract(kernel_width=Slot.of(plan.conv_kernel), state_history_slots=Slot.of(history)),
                pointwise=OpPointwiseContract(activation=Slot.of("silu")),
                fusion=OpFusionContract(fusion_role=Slot.of("short_convolution")),
                kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(RecurrentKernelSpec(
                    variant="causal_conv_update" if decode else "causal_conv_prefill",
                    lengths=lengths, dtype=parse_dtype_code(dtype), state_dtype=parse_dtype_code(plan.conv_state_dtype),
                    cache_indices=indices, has_initial_state=initial, causal_conv=Slot.of(conv_params),
                )))),
            ),
        ),)

    if (kind == "kda" and selected and selected.name in {KDA_RECURRENT_ARCH22, KDA_RECURRENT_ARCH35}
            and decode and all(1 <= view.q_len <= KDA_MAX_QUERY_ROWS for view in active)):
        scan = _kda_decode(
            b, (*conv, *recurrent_inputs), active, selected.name, options, keys, heads, dk, dv,
            runtime, feature_plan=feature_plan,
        )
        return _kda_output(b, (scan,), gate, tokens, heads, dv, parallel,
                           pcp=kda_pcp, local_tokens=padded_tokens, gathered=gathered, prefill=False)

    native_prefill = kind == "gdn" and not decode and selected is not None
    chunks = sum(ceil(length / chunk) for length in lengths)
    recurrent = OpRecurrentContract(
        recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(kind)), dk=Slot.of(dk), dv=Slot.of(dv),
        chunk=Slot.of(chunk), chunks=Slot.of(chunks), state_slots=tuple(index.value for index in indices if index.present),
        has_initial_state=Slot.of(any(initial)),
    )
    kda_params = KdaParams(
        heads, keys, dk, dv, chunk_size=chunk, safe_gate=bool(options.get("safe_gate", True)),
        use_beta_sigmoid=bool(options.get("use_beta_sigmoid")), has_a_log=bool(options.get("has_a_log")),
        has_dt_bias=bool(options.get("has_dt_bias")), allow_neg_eigval=bool(options.get("allow_neg_eigval")),
        gate_dtype=parse_dtype_code(_option_text(options, "gate_dtype", "fp32")),
        beta_dtype=parse_dtype_code(_option_text(options, "beta_dtype", "fp32")),
        has_initial_state=any(initial),
    )
    if kind == "kda":
        recipe = selected.name if selected else "kda"
        family = "kda"
    elif decode:
        recipe = GDN_RECURRENT_RECIPE if _gdn_options(options).implementation == "arch35_fp32" else "decode_recurrent_scan"
        family = "recurrent_vector"
    else:
        recipe = selected.name if selected else "gdn"
        family = "gdn"
    geometry = RecurrentKernelSpec(
        variant=("kda_recurrent_decode" if decode else "kda_chunk_prefill") if kind == "kda"
        else "gdn_decode" if decode else "gdn_prefill_chunk64",
        lengths=lengths, dtype=parse_dtype_code(dtype), state_dtype=parse_dtype_code(plan.recurrent_state_dtype),
        cache_indices=indices,
        has_initial_state=initial, kda=Slot.of(kda_params) if kind == "kda" else EMPTY_SLOT,
        gdn=Slot.of(GdnParams(keys, keys, heads, dk, dv, chunk_size=chunk, use_initial_state=any(initial)))
        if kind == "gdn" else EMPTY_SLOT,
    )
    execution = OpExecutionContract(
        recurrent=recurrent, fusion=OpFusionContract(fusion_role=Slot.of(op_enums.parse_fusion_role(family))),
        kernels=Slot.of(KernelExecutionDeclarations(
            recurrent=Slot.of(geometry), sequence_lengths=Slot.of(lengths), key_heads=Slot.of(keys),
            packed_gdn_prefill_inputs=Slot.of(kind == "gdn" and not decode),
            packed_gdn_decode_inputs=Slot.of(kind == "gdn" and decode),
        )),
    )
    shape = (tokens, heads, dk, dv)
    if analytical_prefill:
        normalized = _emit_vector(b,
            "qk_l2norm", conv, tokens * QK_INPUTS * key_width, GDN_L2_NORM_OPS,
            execution=OpExecutionContract(recurrent=OpRecurrentContract(batch_chunk_norm=Slot.of(plan.kda_batch_chunk_norm))),
        )
        if kind == "gdn" and dtype == "bf16":
            rows = sum(lengths)
            gated = _gdn_gating(b, tuple(view.narrow(0, 0, rows) for view in gate_views), rows, heads)
        elif kind == "gdn":
            fp32 = dtype_bytes("fp32")
            gated = _emit_vector(b,
                "delta_gates", gate_deps, sum(gdn_gate_work(tokens * heads, dtype, dtype, dtype)), 1,
                family="gdn_gating", shape=Slot.of((tokens, heads)),
                read_bytes_override=Slot.of((tokens + QK_INPUTS) * heads * fp32),
                write_bytes_override=Slot.of(tokens * heads * (fp32 + dtype_bytes(dtype))),
                ports=OpPortContract(outputs=(PortName("fp32_decay"), PortName("activation_beta"))),
                execution=OpExecutionContract(kernels=Slot.of(KernelExecutionDeclarations(key_heads=Slot.of(keys)))) ,
            )
        else:
            gate_item = dtype_bytes("fp32")
            gated = _emit_vector(b,
                "delta_gates", (decay, beta), sum(kda_gate_work(tokens, heads, dk)), 1,
                shape=Slot.of((tokens, heads, dk)),
                read_bytes_override=Slot.of(tokens * heads * dk * dtype_bytes(dtype)
                                            + (tokens * heads + heads + heads * dk) * gate_item),
                quant_contract=OpQuantContract(dt_bias_dtype=Slot.of(DTypeCode.FP32), beta_dtype=Slot.of(DTypeCode.FP32)),
                execution=OpExecutionContract(recurrent=OpRecurrentContract(dk=Slot.of(dk))),
            )
        analytical: Callable[
            [Builder, Sequence[RequestView], str, str, int, int, int, int, int], tuple[str, ...]
        ] = _recurrent_frontend._analytical_prefill_views
        outputs = analytical(b, views, normalized, gated, chunk, keys, heads, dk, dv)
        if kind == "gdn":
            gate = tensor_views.require(
                tensor_views.reshape(gate_view, (tokens * heads, dv), name="output_gate_reshape"),
                "linear_output_norm_gate", "gate", name="output_gate_contiguous",
            ).producer
    elif kind == "kda" and not decode:
        outputs = (_kda_prefill(b, conv, decay, beta, shape, execution, geometry,
                                beta_preprocessed=projection is not None and not bool(options.get("use_beta_sigmoid")),
                                native=selected is not None and selected.name in {
                                    "ascend_kda_chunk_state", "ascend_kda_chunk_prepare_state",
                                }),)
    else:
        state_elements = heads * dk * dv
        state_bytes = state_elements * dtype_bytes(plan.recurrent_state_dtype)
        active_tokens = sum(lengths)
        qkv_bytes = active_tokens * channels * dtype_bytes(dtype)
        output_bytes = active_tokens * value_width * dtype_bytes(dtype)
        scan = work(
            ("recurrent_scan0" if kind == "kda" else "decode_recurrent_scan") if decode
            else "gdn_state" if native_prefill else "recurrent_scan",
            (*conv, *recurrent_inputs), shape, family="recurrent_scan", recipe=recipe, dtype=dtype,
            read=qkv_bytes + sum(bool(view.context or view.state_version) for view in active) * state_bytes,
            write=output_bytes + len(active) * state_bytes,
            vector=(DECODE_OPS_PER_STATE_ELEMENT if decode else PREFILL_OPS_PER_STATE_ELEMENT)
            * active_tokens * state_elements,
            execution=execution, ports=OpPortContract(tensor_outputs=(
                TensorGeometry(PortName("output"), Slot.of(parse_dtype_code(dtype)), Slot.of((tokens, heads, dv))),
            )),
        )
        outputs = (scan,)
    if kind == "kda":
        return _kda_output(b, outputs, gate, tokens, heads, dv, parallel, pcp=kda_pcp,
                           local_tokens=padded_tokens, gathered=gathered,
                           prefill=all(view.phase == "prefill" for view in active))
    return _emit_linear_output(b, outputs, gate, tokens, heads, dv, tp)
