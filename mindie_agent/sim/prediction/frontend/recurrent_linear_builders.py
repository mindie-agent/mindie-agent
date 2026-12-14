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
from dataclasses import dataclass, replace
from math import ceil
from typing import TYPE_CHECKING, TypedDict, Unpack

from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals
from mindie_agent.sim.ir import leaf_specs as ls
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir import op_execution_contracts as oec
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import NativeCallDeclaration, TensorGeometry
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.prediction.frontend import context_parallel_geometry as _cp_geo
from mindie_agent.sim.prediction.frontend import kda_projection_builders
from mindie_agent.sim.prediction.frontend.context_parallel_builders import pcp_uniform_peer_rows
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_pcp_hidden_gather_restore_logical,
    emit_pcp_restore_unpermute_logical,
)
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.lowering import Builder
from mindie_agent.sim.prediction.operators.linear_attention.leaf import GDN_CHUNK64_TOKENS
from mindie_agent.sim.prediction.operators.recurrent.leaf import KDA_RECOVER_SSM_VERIFY
from mindie_agent.sim.prediction.projections import (
    kda_nonmixed_affine_realizations_logical,
    kda_projections_logical,
)
from mindie_agent.sim.prediction.tensors import LogicalTensorLowering
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.json_wire import wire_integer
from mindie_agent.sim.schema.parallel import GlobalRank

from . import kda_speculative_builders as ksb
from . import recurrent_linear_geometry as rlg
from .gdn_linear_builders import (
    GdnDecodeOptions,
    _gdn_decode_logical,
    _gdn_gating_logical,
    _gdn_prefill_logical,
    _gdn_projections_logical,
)
from .recurrent_builders import record_head_bytes
from .recurrent_linear_geometry import RecurrentSsaContext

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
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

_OUTPUT_NORM_FUSION = oec.OpFusionContract(fusion_role=Slot.of("gated_rmsnorm"), member_recipes=("rmsnorm", "gate"))


@dataclass(frozen=True, slots=True)
class LogicalLinearResult:
    """Pure SSA recurrent attention layer output contract."""

    nodes: tuple[LogicalOpNode, ...] = ()
    last: str = ""
    cache_store_id: Slot[str] = EMPTY_SLOT
    index_store_id: Slot[str] = EMPTY_SLOT
    topk_id: Slot[str] = EMPTY_SLOT
    candidate_id: Slot[str] = EMPTY_SLOT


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


def _option_bool(options: Mapping[str, JsonValue], key: str, default: bool) -> bool:
    return bool(options[key]) if key in options else default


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


def _wy_cube_speculative_verify(
    runtime: Software | None, feature_plan: ResolvedFeaturePlan | None,
) -> bool:
    if feature_plan is not None:
        return feature_plan.speculative.wy_cube_speculative_verify
    if runtime is None:
        return False
    if runtime.engine_feature_essence.present:
        return runtime.engine_feature_essence.value.speculative.cube_speculative_verify
    return runtime.speculative_input.wy_cube_speculative_verify


def _kda_pcp_sharding_enabled(
    runtime: Software | None, feature_plan: ResolvedFeaturePlan | None,
) -> bool:
    if feature_plan is not None:
        return feature_plan.parallel.kda_pcp_head_sharding
    if runtime is None:
        return True
    report = runtime.stack_context.feature_track_report
    if (
        report.present
        and report.value.explicit_excluded.present
        and "kda_pcp_head_sharding" in report.value.explicit_excluded.value
    ):
        return False
    explicit = runtime.sharding_overrides.kda_pcp_head_sharding
    if explicit.present:
        return explicit.value
    return runtime.sharding_overrides.kda_parallel_axis != "tp"


def _kda_decode_read_bytes(
    *, views: Sequence[RequestView], lengths: tuple[int, ...], state_dtype: str,
    arch22: bool, gate_dtype: str, beta_dtype: str, has_a_log: bool, has_dt_bias: bool,
    heads: int, dk: int, dv: int,
) -> float:
    rows, state_item, fp32 = sum(lengths), dtype_bytes(state_dtype), dtype_bytes("fp32")
    state, beta_loads = dk * dv * state_item, rows * (1 if arch22 else heads)
    aligned_heads = align_up(heads, rlg.KDA_HEAD_TILE_ALIGNMENT)
    fixed = rlg.KDA_MAX_QUERY_ROWS * (fp32 * (rlg.QK_INPUTS * dk + aligned_heads) + rlg.BF16_BYTES * dv)
    working = (fixed + rlg.KDA_SYNC_BUFFER_BYTES + rlg.KDA_HOST_UB_GUARD_BYTES
               + rlg.KDA_MAX_QUERY_ROWS * fp32 * (dv + rlg.KDA_HOST_KEY_WORKSPACE_ROWS * dk + aligned_heads))
    per_value = rlg.QK_INPUTS * state_item * dk + rlg.BF16_BYTES + rlg.KDA_MAX_QUERY_ROWS * (dk + 1)
    value_step = int((rlg.KDA_DECLARED_UB_BYTES - working) // per_value) // rlg.KDA_VALUE_TILE_ALIGNMENT * rlg.KDA_VALUE_TILE_ALIGNMENT
    if value_step < rlg.KDA_VALUE_TILE_ALIGNMENT:
        raise ModelingError("recurrent_kda_source_ub_has_no_valid_value_tile")
    return (
        len(lengths) * heads * (state + fp32 * (int(has_a_log) + dk * int(has_dt_bias)))
        + rows * heads * ((rlg.QK_INPUTS * dk + dv) * rlg.BF16_BYTES + dk * dtype_bytes(gate_dtype))
        + beta_loads * heads * dtype_bytes(beta_dtype)
    )


def build_kda_prefill_logical(
    ctx: RecurrentSsaContext, *, conv: tuple[str, ...], decay: str, beta: str,
    shape: tuple[int, int, int, int], execution: oec.OpExecutionContract, geometry: ls.RecurrentKernelSpec,
    beta_preprocessed: bool, native: bool,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Declare packed KDA prefill products, WY transform, recurrence, and output in pure SSA."""
    tokens, heads, dk, dv = shape
    chunk, chunks = execution.recurrent.chunk.value, execution.recurrent.chunks.value
    dtype = geometry.dtype
    nodes: list[LogicalOpNode] = []
    if not beta_preprocessed:
        beta_node = rlg._ssa_vector_node(ctx, "linear_beta_sigmoid", (beta,), (tokens, heads), family="sigmoid", dtype="fp32")
        nodes.append(beta_node)
        beta = beta_node.op_id
    gated = rlg._ssa_vector_node(
        ctx, "delta_gates", (decay, beta), (tokens, heads, dk), dtype=dtype,
        execution=oec.OpExecutionContract(recurrent=oec.OpRecurrentContract(dk=Slot.of(dk))),
    )
    out_dtype = Slot.of(parse_dtype_code(dtype))
    ports = OpPortContract(tensor_outputs=(TensorGeometry(PortName("output"), out_dtype, Slot.of(shape)),))
    product_exec = replace(execution, lowering=replace(
        execution.lowering, native_kind=Slot.of(SymbolName("chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra")),
    ))
    products = rlg._ssa_node(ctx, "chunk_products", (gated.op_id, *conv), shape, family="recurrent_local", dtype=dtype, execution=product_exec, ports=ports)
    solved = rlg._ssa_node(ctx, "triangular_solve", (products.op_id,), (chunks, heads, chunk, chunk), family="triangular_solve", dtype=dtype)
    wy_exec = replace(execution, lowering=replace(execution.lowering, native_kind=Slot.of(SymbolName("recompute_w_u_fwd_kernel"))))
    wy = rlg._ssa_node(ctx, "wy_transform", (solved.op_id,), shape, family="recurrent_local", dtype=dtype, execution=wy_exec, ports=ports)
    scan = rlg._ssa_node(ctx, "recurrent_scan0", (wy.op_id, *conv), shape, family="recurrent_scan", dtype=dtype, execution=execution, ports=ports, source_boundary="kernel" if native else "")
    out_ports = OpPortContract(tensor_outputs=(TensorGeometry(PortName("output"), out_dtype, Slot.of((tokens, heads, dv))),))
    out = rlg._ssa_node(ctx, "recurrent_output", (scan.op_id, *conv), shape, family="recurrent_output", dtype=dtype, execution=execution, ports=out_ports)
    nodes.extend((gated, products, solved, wy, scan, out))
    return tuple(nodes), out.op_id


def build_kda_decode_logical(
    ctx: RecurrentSsaContext, *, deps: tuple[str, ...], views: Sequence[RequestView],
    plan: LayerPlan, model: ModelSpec, implementation: str, options: Mapping[str, JsonValue],
    keys: int, heads: int, dk: int, dv: int, runtime: Software | None,
    feature_plan: ResolvedFeaturePlan | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Declare RecurrentKda decode scan and optional commit/writeback in pure SSA."""
    lengths = tuple(v.q_len for v in views)
    rows, speculative = sum(lengths), any(q > 1 for q in lengths)
    recover, stride = speculative and runtime is not None and runtime.recover_ssm, max(lengths)
    if recover and runtime is not None:
        proposals = max(resolve_speculative_proposals(runtime), max(v.draft_proposal_tokens for v in views))
        stride = _option_int(options, "record_stride", max(stride, proposals + 1))
        if stride < max(lengths):
            raise ModelingError("recurrent_kda_record_stride_below_query_width")
    wy, state_dtype, arch22 = speculative and _wy_cube_speculative_verify(runtime, feature_plan), plan.recurrent_state_dtype, implementation == rlg.KDA_RECURRENT_ARCH22
    internal_beta = recover or _option_bool(options, "use_beta_sigmoid", False)
    beta_dtype = "bf16" if recover else _option_text(options, "beta_dtype", "bf16" if internal_beta else "fp32")
    gate_dtype = "bf16" if recover else _option_text(options, "gate_dtype", "bf16")
    has_a_log, has_dt_bias, safe_gate = _option_bool(options, "has_a_log", True), _option_bool(options, "has_dt_bias", True), _option_bool(options, "safe_gate", True)
    read = _kda_decode_read_bytes(
        views=views, lengths=lengths, state_dtype=state_dtype, arch22=arch22, gate_dtype=gate_dtype,
        beta_dtype=beta_dtype, has_a_log=has_a_log, has_dt_bias=has_dt_bias, heads=heads, dk=dk, dv=dv,
    )
    geometry = ls.RecurrentKernelSpec(
        variant="recover_ssm_verify" if recover else "kda_recurrent_decode", lengths=lengths,
        state_dtype=parse_dtype_code(state_dtype), cache_indices=tuple(v.state_slot for v in views), has_initial_state=(True,) * len(views),
        recover_ssm=Slot.of(ls.RecoverSsmParams(
            max_num_seqs=max(runtime.max_num_seqs, len(views)), kg_dtype=DTypeCode.BF16, single_checkpoint=True,
        )) if recover and runtime is not None else EMPTY_SLOT,
        kda=Slot.of(ls.KdaParams(
            heads, keys, dk, dv, use_qk_l2norm_in_kernel=True, use_beta_sigmoid=internal_beta, safe_gate=safe_gate,
            allow_neg_eigval=bool(options.get("allow_neg_eigval")), has_a_log=has_a_log, has_dt_bias=has_dt_bias,
            state_v_first=True, gate_dtype=parse_dtype_code(gate_dtype), beta_dtype=parse_dtype_code(beta_dtype),
            wy_cube_verify=wy, inplace_final_state=not recover,
        )),
    )
    state_dtype_code = DTypeCode(state_dtype)
    scan_inputs: tuple[TensorGeometry, ...] = (
        TensorGeometry(PortName("q"), Slot.of(DTypeCode.BF16), Slot.of((rows, keys, dk))),
        TensorGeometry(PortName("k"), Slot.of(DTypeCode.BF16), Slot.of((rows, keys, dk))),
        TensorGeometry(PortName("v"), Slot.of(DTypeCode.BF16), Slot.of((rows, heads, dv))),
    )
    if recover:
        scan_inputs = (*scan_inputs,
                       TensorGeometry(PortName("raw_g"), Slot.of(DTypeCode.BF16), Slot.of((rows, keys, dk))),
                       TensorGeometry(PortName("raw_beta"), Slot.of(DTypeCode.BF16), Slot.of((rows, heads))),
                       TensorGeometry(PortName("state"), Slot.of(state_dtype_code), Slot.of((len(views), heads, dv, dk))))
    scan_outputs: tuple[TensorGeometry, ...] = (TensorGeometry(PortName("out"), Slot.of(DTypeCode.BF16), Slot.of((rows, heads, dv))),)
    if recover:
        scan_outputs = (*scan_outputs, TensorGeometry(PortName("replay"), Slot.of(DTypeCode.FP32), Slot.of((len(views), stride, heads, dv, dk))))
    scan_call = NativeCallDeclaration(
        abi_id=Slot.of(KDA_RECOVER_SSM_VERIFY if recover else ksb.KDA_RECURRENT_ABI),
        caller=Slot.of(KDA_RECOVER_SSM_VERIFY if recover else "RecurrentKda"),
        source=Slot.of(ksb.KDA_RECOVER_VERIFY_SOURCE if recover else ksb.KDA_RECURRENT_SOURCE),
        inputs=scan_inputs, outputs=scan_outputs, native_kinds=(KDA_RECOVER_SSM_VERIFY,) if recover else ("RecurrentKda",),
    )
    scan_node = rlg._ssa_node(
        ctx, "recurrent_scan0", tuple(dict.fromkeys(deps, False)), (rows, heads, dk, dv),
        family="recurrent_scan", dtype="bf16", source_boundary="kernel", requests=tuple(v.request_id for v in views),
        ports=OpPortContract(tensor_inputs=scan_inputs, tensor_outputs=scan_outputs),
        execution=oec.OpExecutionContract(
            lowering=oec.OpLoweringContract(
                native_kind=Slot.of(SymbolName("RecurrentKda")), implementation=Slot.of(implementation),
                invocation_class=Slot.of("vector"), program_kind=Slot.of("recurrent_vector"),
                kernel=Slot.of(SymbolName(KDA_RECOVER_SSM_VERIFY)) if recover else EMPTY_SLOT,
                native_call=Slot.of(scan_call), resource_work=Slot.of(ResourceWorkTerms(mte2_aiv_bytes=read)),
            ),
            recurrent=oec.OpRecurrentContract(
                recurrent_attention_kind=Slot.of("kda"), dk=Slot.of(dk), dv=Slot.of(dv),
                recover_ssm=Slot.of(recover), wy_cube_speculative_verify=Slot.of(wy),
                state_contract=Slot.of("compact_record" if recover else "inplace_per_query_checkpoint"),
                history_shape=Slot.of((len(views), stride, heads, dv, dk)) if recover else EMPTY_SLOT,
            ),
            kernels=Slot.of(KernelExecutionDeclarations(
                recurrent=Slot.of(geometry), key_heads=Slot.of(keys), native_requests=Slot.of(len(views)),
            )),
        ),
    )
    output_writeback = bool(options["output_writeback"]) if "output_writeback" in options else plan.kda_output_writeback
    if recover:
        return rlg.emit_commit_op_logical(
            scan_node, views, prefix=ctx.prefix, plan=plan, model=model, keys=keys, heads=heads, dk=dk, dv=dv,
        ), scan_node.op_id
    if output_writeback and all(v.q_len == 1 for v in views):
        out_shape, _, ports, write_sem, write_exec = ksb.build_kda_write_output_contract(
            source_op_id=scan_node.op_id, rows=rows, heads=heads, dv=dv, num_views=len(views),
        )
        write_node = rlg._ssa_vector_node(ctx, "recurrent_write_output", (scan_node.op_id,), out_shape, dtype="bf16",
                                          ports=ports, semantics=Slot.of(write_sem), execution=write_exec)
        return (scan_node, write_node), write_node.op_id
    if output_writeback and any(v.q_len > 1 for v in views):
        out_shape, _, _, scatter_ports, scatter_sem, scatter_exec = ksb.build_kda_spec_scatter_contract(
            source_op_id=scan_node.op_id, rows=rows, heads=heads, dv=dv,
        )
        write_node = rlg._ssa_vector_node(ctx, "recurrent_write_output", (scan_node.op_id,), out_shape, family="tensor_copy",
                                          dtype="bf16", ports=scatter_ports, semantics=Slot.of(scatter_sem), execution=scatter_exec)
        return (scan_node, write_node), write_node.op_id
    return (scan_node,), scan_node.op_id


def build_recurrent_short_conv_logical(
    ctx: RecurrentSsaContext, *, deps: tuple[str, ...], plan: LayerPlan, dtype: str,
    tokens: int, channels: int, lengths: tuple[int, ...], indices: tuple[Slot[int], ...],
    initial: tuple[bool, ...], decode: bool, vector_variant: bool,
) -> tuple[LogicalOpNode, ...]:
    """Emit causal short convolution as a pure SSA LogicalOpNode."""
    history = max(0, plan.conv_kernel - 1) if vector_variant else plan.conv_kernel - 1
    conv_params = ls.CausalConvParams(
        channels, plan.conv_kernel, mode="incremental" if decode else "varlen",
        has_bias=False, activation="none" if vector_variant else "silu",
        state_history_slots=history, seq_lengths=() if vector_variant else lengths,
    )
    kernel = ls.RecurrentKernelSpec(
        variant="causal_conv_update" if decode else "causal_conv_prefill", lengths=lengths,
        dtype=parse_dtype_code(dtype), state_dtype=parse_dtype_code(plan.conv_state_dtype),
        cache_indices=indices, has_initial_state=initial, causal_conv=Slot.of(conv_params),
    )
    if vector_variant:
        return (rlg._ssa_vector_node(
            ctx, "short_convolution", deps, (tokens, channels), dtype=dtype,
            execution=oec.OpExecutionContract(
                recurrent=oec.OpRecurrentContract(kernel_width=Slot.of(plan.conv_kernel)),
                pointwise=oec.OpPointwiseContract(activation=Slot.of("none")),
                kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(kernel))),
            ),
        ),)
    return (rlg._ssa_node(
        ctx, "short_convolution", deps, (tokens, channels), family="conv1d", dtype=dtype,
        execution=oec.OpExecutionContract(
            recurrent=oec.OpRecurrentContract(kernel_width=Slot.of(plan.conv_kernel), state_history_slots=Slot.of(history)),
            pointwise=oec.OpPointwiseContract(activation=Slot.of("silu")),
            fusion=oec.OpFusionContract(fusion_role=Slot.of("short_convolution")),
            kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(kernel))),
        ),
    ),)


def build_recurrent_analytical_gates_logical(
    ctx: RecurrentSsaContext, *, kind: str, dtype: str, conv: tuple[str, ...],
    gate_deps: tuple[str, ...], decay: str, beta: str, tokens: int, key_width: int,
    keys: int, heads: int, dk: int, batch_chunk_norm: bool,
) -> tuple[LogicalOpNode, ...]:
    """Emit analytical prefill QK L2 norm and optional non-bf16/KDA delta gates in pure SSA."""
    norm_node = rlg._ssa_vector_node(
        ctx, "qk_l2norm", conv, (tokens * rlg.QK_INPUTS * key_width,), dtype=dtype,
        execution=oec.OpExecutionContract(recurrent=oec.OpRecurrentContract(batch_chunk_norm=Slot.of(batch_chunk_norm))),
    )
    if kind == "gdn" and dtype == "bf16":
        return (norm_node,)
    if kind == "gdn":
        gate_node = rlg._ssa_vector_node(
            ctx, "delta_gates", gate_deps, (tokens, heads), family="gdn_gating", dtype=dtype,
            ports=OpPortContract(outputs=(PortName("fp32_decay"), PortName("activation_beta"))),
            execution=oec.OpExecutionContract(kernels=Slot.of(KernelExecutionDeclarations(key_heads=Slot.of(keys)))),
        )
    else:
        gate_node = rlg._ssa_vector_node(
            ctx, "delta_gates", (decay, beta), (tokens, heads, dk), dtype=dtype,
            quant=OpQuantContract(dt_bias_dtype=Slot.of(DTypeCode.FP32), beta_dtype=Slot.of(DTypeCode.FP32)),
            execution=oec.OpExecutionContract(recurrent=oec.OpRecurrentContract(dk=Slot.of(dk))),
        )
    return (norm_node, gate_node)


def build_recurrent_generic_scan_logical(
    ctx: RecurrentSsaContext, *, kind: str, decode: bool, native_prefill: bool,
    deps: tuple[str, ...], shape: tuple[int, int, int, int], dtype: str,
    execution: oec.OpExecutionContract, tokens: int, heads: int, dv: int,
) -> tuple[LogicalOpNode, ...]:
    """Emit generic recurrent scan as a pure SSA LogicalOpNode."""
    name = (("recurrent_scan0" if kind == "kda" else "decode_recurrent_scan") if decode
            else "gdn_state" if native_prefill else "recurrent_scan")
    return (rlg._ssa_node(
        ctx, name, deps, shape, family="recurrent_scan", dtype=dtype, execution=execution,
        ports=OpPortContract(tensor_outputs=(
            TensorGeometry(PortName("output"), Slot.of(parse_dtype_code(dtype)), Slot.of((tokens, heads, dv))),
        )),
    ),)


def build_kda_pcp_output_collectives_logical(
    ctx: RecurrentSsaContext, *, source_id: str, tokens: int, local_tokens: int, hidden: int,
    dtype: str, pcp: int, gathered: bool, prefill: bool, batch_chunk_norm: bool,
) -> tuple[LogicalOpNode, ...]:
    """Emit KDA PCP output collective as a pure SSA LogicalOpNode."""
    if gathered and prefill and batch_chunk_norm:
        return (rlg._ssa_collective_node(
            ctx, "kda_pcp_reduce_scatter", (source_id,), (local_tokens, hidden),
            kind="reduce_scatter", axis="pcp", group_size=pcp, dtype=dtype, declare_group_size=False,
        ),)
    return (rlg._ssa_collective_node(
        ctx, "kda_pcp_allreduce", (source_id,), (tokens, hidden),
        kind="allreduce", axis="pcp", group_size=pcp, dtype=dtype, declare_group_size=False,
    ),)


def _emit_linear_output_logical(
    b: Builder, nodes: list[LogicalOpNode], deps: tuple[str, ...], gate: str,
    tokens: int, heads: int, dv: int, tp: int,
) -> str:
    return rlg.append_linear_output_logical(
        b, nodes, deps, gate, tokens, heads, dv, tp, fusion=_OUTPUT_NORM_FUSION, declare_norm_group=False,
    )


def _pcp_placement(b: Builder) -> tuple[int, tuple[str, ...], str]:
    placement = b.common
    stage, requests, phase = placement["stage"], placement["requests"], placement["phase"]
    if not isinstance(stage, int) or not isinstance(requests, tuple) or not isinstance(phase, str):
        raise ModelingError("kda_pcp_placement_invalid")
    return stage, requests, phase


def _kda_pcp_entry_logical(
    b: Builder, nodes: list[LogicalOpNode], deps: str, views: Sequence[RequestView],
    tokens: int, pcp: int, runtime: Software | None,
) -> tuple[str, Sequence[RequestView], int]:
    prefill = any(v.phase == "prefill" for v in views)
    peer_rows, global_rows = pcp_uniform_peer_rows(views, pcp, local_rows=tokens) if prefill else (tokens, tokens * pcp)
    stage, requests, phase = _pcp_placement(b)
    compact = b.plan.kda_batch_chunk_norm
    restored_rows = global_rows if compact else peer_rows * pcp
    hidden, dtype = b.model.hidden_size, b.model.activation_dtype
    emitted, gather = emit_pcp_hidden_gather_restore_logical(
        prefix=b.prefix, gather_name="kda_pcp_gather", restore_name="kda_pcp_restore",
        stage=stage, layer=b.plan.index, requests=requests, mode=phase, dep=deps, local_rows=tokens,
        global_rows=restored_rows, hidden=hidden, pcp=pcp, act_dtype=dtype,
        runtime=runtime, source="kda_pcp", per_peer_rows=peer_rows,
        restore_meta=() if compact else (("pcp_zero_mask_padding", True),),
    )
    if emitted:
        eb, quantized = dtype_bytes(dtype), emitted[0].semantic_kind == "quantize"
        per_peer, idx = (emitted[1] if quantized else emitted[0]).sharding.pcp_peer_rows.value, 0
        if quantized:
            out_b = float(per_peer * hidden * _cp_geo.INT8_BYTES + per_peer * _cp_geo.FP32_BYTES)
            rlg.emit_pipe_node(nodes, emitted[idx], rlg.pipe_work(
                aiv=float(per_peer * hidden) * _cp_geo.QUANT_VECTOR_OPS, read_aiv=float(per_peer * hidden) * eb, write_gm=out_b,
            ))
            idx, shard_bytes = idx + 1, out_b
        else:
            shard_bytes = float(per_peer * hidden) * eb
        rlg.emit_pipe_node(nodes, emitted[idx], rlg.pipe_work(hccl=shard_bytes * (pcp - 1)))
        idx += 1
        if quantized:
            g_in = float(per_peer * pcp * hidden * _cp_geo.INT8_BYTES + per_peer * pcp * _cp_geo.FP32_BYTES)
            rlg.emit_pipe_node(nodes, emitted[idx], rlg.pipe_work(
                aiv=float(per_peer * pcp * hidden) * _cp_geo.DEQUANT_VECTOR_OPS, read_aiv=g_in, write_gm=float(per_peer * pcp * hidden) * eb,
            ))
            idx += 1
        if idx < len(emitted):
            nbytes = float(restored_rows) * float(hidden) * eb
            rlg.emit_pipe_node(nodes, emitted[idx], rlg.pipe_work(
                aiv=float(max(1, round(nbytes / max(1.0, eb)))) * _cp_geo.UNPERMUTE_VECTOR_OPS, read_aiv=nbytes, write_gm=nbytes,
            ))
    global_views = tuple(
        replace(v, q_len=v.global_q_len, query_ranges=((0, v.global_q_len),))
        if v.phase == "prefill" and v.global_q_len else v for v in views
    )
    return gather, global_views, restored_rows


def _kda_output_logical(
    b: Builder, nodes: list[LogicalOpNode], outputs: tuple[str, ...], gate: str,
    tokens: int, heads: int, dv: int, parallel: ParallelSpec, *,
    pcp: int, local_tokens: int, gathered: bool, prefill: bool,
) -> str:
    if pcp == 1:
        return _emit_linear_output_logical(b, nodes, outputs, gate, tokens, heads, dv, parallel.tp)
    last = _emit_linear_output_logical(b, nodes, outputs, gate, tokens, heads, dv, 1)
    hidden, dtype = b.model.hidden_size, b.model.activation_dtype
    row_bytes, ctx = hidden * dtype_bytes(dtype), rlg._placement_from_builder(b)
    (pcp_node,) = build_kda_pcp_output_collectives_logical(
        ctx, source_id=last, tokens=tokens, local_tokens=local_tokens, hidden=hidden,
        dtype=dtype, pcp=pcp, gathered=gathered, prefill=prefill, batch_chunk_norm=b.plan.kda_batch_chunk_norm,
    )
    if gathered and prefill and b.plan.kda_batch_chunk_norm:
        last = rlg.emit_pipe_node(nodes, pcp_node, rlg.pipe_work(hccl=local_tokens * row_bytes * (pcp - 1)))
    else:
        last = rlg.emit_pipe_node(nodes, pcp_node, rlg.pipe_work(hccl=rlg.QK_INPUTS * (pcp - 1) / pcp * tokens * row_bytes))
        if gathered:
            stage, requests, phase = _pcp_placement(b)
            rest_node = emit_pcp_restore_unpermute_logical(
                prefix=b.prefix, name="kda_pcp_scatter", stage=stage, layer=b.plan.index,
                requests=requests, mode=phase, dep=last, global_rows=local_tokens, row_bytes=row_bytes,
                dtype=dtype, meta_extra=(("pcp_zero_mask_padding", True),) if not b.plan.kda_batch_chunk_norm else (),
            )
            if rest_node is not None:
                nbytes = float(local_tokens) * float(row_bytes)
                elems = max(1, round(nbytes / max(1.0, dtype_bytes(dtype))))
                last = rlg.emit_pipe_node(nodes, rest_node, rlg.pipe_work(
                    aiv=float(elems) * _cp_geo.UNPERMUTE_VECTOR_OPS, read_aiv=nbytes, write_gm=nbytes,
                ))
    if parallel.tp > 1:
        last = rlg.emit_pipe_node(
            nodes,
            rlg._ssa_collective_node(
                ctx, "linear_reduce", (last,), (local_tokens, hidden),
                kind="allreduce", axis="tp", group_size=parallel.tp, dtype=dtype, declare_group_size=False,
            ),
            rlg.pipe_work(hccl=rlg.QK_INPUTS * (parallel.tp - 1) / parallel.tp * local_tokens * row_bytes),
        )
    return last


def _kda_prefill_logical(
    b: Builder, nodes: list[LogicalOpNode], conv: tuple[str, ...], decay: str, beta: str,
    shape: tuple[int, int, int, int], execution: oec.OpExecutionContract, geometry: ls.RecurrentKernelSpec,
    *, beta_preprocessed: bool, native: bool,
) -> str:
    """Emit packed KDA prefill nodes with bound pipe work directly onto ``nodes`` in pure SSA."""
    ctx = rlg._placement_from_builder(b)
    kda_nodes, out_id = build_kda_prefill_logical(
        ctx, conv=conv, decay=decay, beta=beta, shape=shape, execution=execution,
        geometry=geometry, beta_preprocessed=beta_preprocessed, native=native,
    )
    tokens, heads, dk, dv = shape
    chunk, lengths, dtype = execution.recurrent.chunk.value, geometry.lengths, geometry.dtype
    pairs = sum(min(chunk, length - start) ** 2 for length in lengths for start in range(0, length, chunk))
    active_tokens, item = sum(lengths), dtype_bytes(dtype)
    scores = pairs * heads * dtype_bytes("fp32")
    state = execution.recurrent.chunks.value * heads * dk * dv * dtype_bytes(geometry.state_dtype)
    comp_dt = rlg._compute_precision_code(dtype)
    idx = 0
    if not beta_preprocessed:
        b_size = tokens * heads * dtype_bytes("fp32")
        rlg.emit_pipe_node(nodes, kda_nodes[idx], rlg.pipe_work(aiv=float(tokens * heads * rlg.KDA_BETA_OPS), read_aiv=b_size, write_gm=b_size))
        idx += 1
    gated_n, prod_n, solv_n, wy_n, scan_n, out_n = kda_nodes[idx:]
    g_size = tokens * heads * dk * item
    solve_flops = sum(min(chunk, seq_len - s) ** rlg.KDA_SOLVE_COST_EXPONENT for seq_len in lengths for s in range(0, seq_len, chunk)) * heads
    nodes.extend((
        rlg.with_pipe_work(gated_n, rlg.pipe_work(aiv=float(tokens * heads * dk * rlg.KDA_DECAY_OPS), read_aiv=g_size, write_gm=g_size)),
        rlg.with_pipe_work(prod_n, rlg.pipe_work(aic=((comp_dt, float(rlg.FLOPS_PER_MAC * rlg.KDA_PRODUCT_COUNT * pairs * heads * dk)),),
                                                 read_aiv=0.0, write_gm=rlg.KDA_PRODUCT_COUNT * scores)),
        rlg.with_pipe_work(solv_n, rlg.pipe_work(aic=((comp_dt, float(solve_flops)),), read_aiv=scores, write_gm=scores)),
        rlg.with_pipe_work(wy_n, rlg.pipe_work(aic=((comp_dt, float(rlg.FLOPS_PER_MAC * pairs * heads * (dk + dv))),),
                                               read_aiv=scores, write_gm=active_tokens * heads * (dk + dv) * item)),
        rlg.with_pipe_work(scan_n, rlg.pipe_work(aic=((comp_dt, float(rlg.PREFILL_OPS_PER_STATE_ELEMENT * active_tokens * heads * dk * dv)),),
                                                 read_aiv=state, write_gm=state),
                           implementation=f"vllm_{rlg.KDA_PREFILL_STATE}" if native else ""),
        rlg.with_pipe_work(out_n, rlg.pipe_work(aic=((comp_dt, float(rlg.FLOPS_PER_MAC * (active_tokens * dk + pairs) * heads * dv)),),
                                                read_aiv=state, write_gm=active_tokens * heads * dv * item)),
    ))
    return out_id


def _kda_decode_logical(
    b: Builder, nodes: list[LogicalOpNode], deps: tuple[str, ...], views: Sequence[RequestView],
    implementation: str, options: Mapping[str, JsonValue], keys: int, heads: int, dk: int, dv: int,
    runtime: Software | None, *, feature_plan: ResolvedFeaturePlan | None = None,
) -> str:
    """Emit KDA decode scan and optional commit/writeback with bound pipe work onto ``nodes``."""
    kda_nodes, out_id = build_kda_decode_logical(
        rlg._placement_from_builder(b), deps=deps, views=views, plan=b.plan, model=b.model, implementation=implementation,
        options=options, keys=keys, heads=heads, dk=dk, dv=dv, runtime=runtime, feature_plan=feature_plan,
    )
    scan_node, lengths = kda_nodes[0], tuple(v.q_len for v in views)
    rows, head_rows = sum(lengths), sum(lengths) * heads
    recover, arch22 = (any(q > 1 for q in lengths) and runtime is not None and runtime.recover_ssm), implementation == rlg.KDA_RECURRENT_ARCH22
    params = scan_node.execution.kernels.value.recurrent.value.kda.value
    vector = (head_rows * sum(params.native_decode_step_work()) if not arch22 and dk == dv == ls.KDA_NATIVE_DECODE_DIM
              else params.reference_decode_work(rows))
    read = scan_node.execution.lowering.resource_work.value.mte2_aiv_bytes
    state, record = dk * dv * dtype_bytes(b.plan.recurrent_state_dtype), record_head_bytes(dk, dv, b.model.activation_dtype)
    writes = sum(q * heads * (record if recover and q > 1 else state) for q in lengths)
    rlg.emit_pipe_node(nodes, scan_node, rlg.pipe_work(aiv=float(vector), read_aiv=read, write_gm=writes + head_rows * dv * rlg.BF16_BYTES))
    if len(kda_nodes) > 1:
        extra = kda_nodes[1]
        if recover:
            rlg.emit_pipe_node(nodes, extra, rlg.pipe_work(), implementation="recover_ssm_commit")
        elif all(v.q_len == 1 for v in views):
            _, out_bytes, _, _, _ = ksb.build_kda_write_output_contract(source_op_id=scan_node.op_id, rows=rows, heads=heads, dv=dv, num_views=len(views))
            rlg.emit_pipe_node(nodes, extra, rlg.pipe_work(read_aiv=out_bytes, write_gm=out_bytes))
        else:
            _, read_b, write_b, _, _, _ = ksb.build_kda_spec_scatter_contract(source_op_id=scan_node.op_id, rows=rows, heads=heads, dv=dv)
            rlg.emit_pipe_node(nodes, extra, rlg.pipe_work(read_aiv=read_b, write_gm=write_b), implementation="kda_spec_output_scatter")
    return out_id


def linear_logical(
    *, prefix: str, plan: LayerPlan, views: Sequence[RequestView], stage: int,
    deps: str, model: ModelSpec, parallel: ParallelSpec, mode: str,
    padded_tokens: int, policy: AttentionPolicy | None = None, runtime: Software | None = None,
    feature_plan: ResolvedFeaturePlan | None = None, machine: Hardware | None = None,
    physical_rank: int | None = None, explicit_physical_rank: bool = False, **_: Unpack[_LinearOptions],
) -> LogicalLinearResult:
    """Emit the layer's pure SSA logical operators for the hub's recurrent and convolution leaves."""
    kind = plan.attention
    if kind not in {"gdn", "kda"}:
        raise ModelingError(f"unmodeled_recurrent_attention:{kind}")
    b = Builder(prefix, plan, stage, views, model, mode)
    nodes: list[LogicalOpNode] = []
    hidden, tokens = model.hidden_size, padded_tokens
    sharded = kind == "kda" and parallel.pcp > 1 and _kda_pcp_sharding_enabled(runtime, feature_plan)
    kda_pcp = parallel.pcp if sharded else 1
    gathered = sharded and (not plan.kda_batch_chunk_norm or any(v.phase == "prefill" for v in views))
    if gathered:
        deps, views, tokens = _kda_pcp_entry_logical(b, nodes, deps, views, tokens, kda_pcp, runtime)
    ctx, active = rlg._placement_from_builder(b), tuple(v for v in views if not v.padding)
    lengths = tuple(v.q_len if not v.padding else 0 for v in views)
    decode = bool(active) and all(v.phase == "decode" for v in active)
    lowerings = runtime.kernels["lowerings"] if runtime is not None and "lowerings" in runtime.kernels else {}
    selected = select(lowerings, ("gdn_decode" if decode else "gdn_prefill") if kind == "gdn" else "kda")
    options = dict(selected.options) if selected else {}
    analytical_prefill = selected is None and parallel.pcp == 1 and bool(views) and all(v.phase == "prefill" and v.q_len > 0 for v in views)
    tp, head_shards = parallel.tp, parallel.tp * kda_pcp
    total_keys = plan.linear_key_heads or plan.linear_heads
    keys, heads = ceil(total_keys / head_shards), ceil((plan.linear_value_heads or plan.linear_heads) / head_shards)
    dk, dv = plan.linear_key_head_dim or plan.linear_head_dim, plan.linear_head_dim
    if kind == "gdn":
        if tp > total_keys and (tp % total_keys or rlg.QK_INPUTS * total_keys * dk % tp):
            raise ModelingError(f"gdn_decode_requires_divisible_key_head_replication:{total_keys}:{tp}")
        if heads % keys:
            raise ModelingError("gdn_decode_requires_integer_value_to_key_head_ratio")
    key_width, value_width = keys * dk, heads * dv
    channels, dtype = rlg.QK_INPUTS * key_width + value_width, model.activation_dtype
    tensors = LogicalTensorLowering(
        nodes, prefix=b.prefix, common=b.common, activation_dtype=model.activation_dtype,
        contracts=_tensor_layouts(runtime),
    )
    chunk = policy.recurrent_chunk if policy is not None else rlg.DEFAULT_CHUNK_TOKENS
    if type(chunk) is not int or chunk <= 0:
        raise ModelingError("recurrent_chunk_must_be_positive")
    recurrent_inputs: tuple[str, ...]
    conv_deps: tuple[str, ...]
    gate_deps: tuple[str, ...] = ()
    decay, beta, projection = "", "", None
    if kind == "gdn":
        if decode and dtype == "bf16" and (selected or any(v.q_len > 1 for v in active)):
            last = _gdn_decode_logical(b, nodes, tensors, views, deps, tokens, channels, keys, heads, dk, dv, tp, _gdn_options(options), runtime)
            return LogicalLinearResult(nodes=tuple(nodes), last=last)
        if (selected or parallel.pcp > 1) and runtime is not None and dtype == "bf16" and any(v.phase == "prefill" for v in views):
            pcp_rank = None
            if parallel.pcp > 1 and explicit_physical_rank and physical_rank is not None:
                if machine is None:
                    raise ModelingError(f"gdn_pcp_rank_requires_placement:{physical_rank}")
                pcp_rank = machine.validate_placement(parallel).coord_for_physical_rank(GlobalRank(physical_rank)).pcp_lane
            binding = select(lowerings, "gdn_decode")
            last = _gdn_prefill_logical(
                b, nodes, tensors, views, deps, tokens, channels, keys, heads, dk, dv, tp, runtime,
                chunk=GDN_CHUNK64_TOKENS if parallel.pcp > 1 else chunk, pcp=parallel.pcp, pcp_rank=pcp_rank,
                decode_options=_gdn_options(binding.options if binding is not None else {}),
            )
            return LogicalLinearResult(nodes=tuple(nodes), last=last)
        conv_view, gate_view, gate_inputs = _gdn_projections_logical(b, nodes, tensors, deps, tokens, keys, heads, dk, dv, tp, "analytical")
        conv_deps = (tensors.require(conv_view, "short_convolution", "input", name="convolution_input_contiguous").producer,)
        gate_views = tuple(tensors.require(v, "gdn_gating", n, name=f"gate_{n}_contiguous")
                           for n, v in zip(("beta", "alpha"), gate_inputs, strict=True))
        gate_deps, gate = tuple({v.producer: None for v in gate_views}), gate_view.producer
        if not analytical_prefill:
            g_size = tokens * heads * dtype_bytes(dtype)
            recurrent_inputs = (rlg.emit_pipe_node(
                nodes,
                rlg._ssa_vector_node(
                    ctx, rlg.GATING, gate_deps, (tokens, heads), family="gdn_gating", dtype=dtype,
                    execution=oec.OpExecutionContract(recurrent=oec.OpRecurrentContract(
                        recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(kind)),
                    )),
                ),
                rlg.pipe_work(aiv=float(tokens * heads * rlg.GDN_GATING_OPS_PER_HEAD), read_aiv=g_size, write_gm=g_size),
            ),)
    else:
        if decode and runtime is not None and runtime.recover_ssm and any(v.q_len > 1 for v in active):
            options.update(use_beta_sigmoid=True, beta_dtype="bf16")
        projection = select(lowerings, "kda_input_projection")
        if projection is not None:
            from mindie_agent.sim.prediction.transforms import activation_quantization_logical

            if decode and all(v.q_len == 1 for v in active):
                options.update(use_beta_sigmoid=False, beta_dtype="fp32")
            projected = kda_projection_builders.lower_logical(
                b, nodes, tensors, plan=plan, tokens=tokens, hidden=hidden, key_width=key_width,
                value_width=value_width, heads=heads, dk=dk, deps=deps,
                beta_preprocessed=not _option_bool(options, "use_beta_sigmoid", False),
                quantize_logical=activation_quantization_logical,
            )
            qkv, gate, decay = projected["sources"], projected["output_gate"], projected["decay"]
            beta = projected["raw_beta"] if _option_bool(options, "use_beta_sigmoid", False) else projected["beta"]
            conv_deps = tuple({producer: None for producer in qkv})
        else:
            qkv, gate, beta, decay = kda_projections_logical(
                b, nodes, plan=plan, tokens=tokens, hidden=hidden, key_width=key_width,
                value_width=value_width, heads=heads, dk=dk, deps=deps, runtime=runtime, machine=machine,
            )
            recover = decode and runtime is not None and runtime.recover_ssm and any(v.q_len > 1 for v in active)
            conv_deps, gate, beta = kda_nonmixed_affine_realizations_logical(
                b, nodes, plan=plan, qkv=qkv, gate=gate, beta=beta, tokens=tokens, heads=heads,
                decode=decode, analytical_prefill=analytical_prefill,
                use_beta_sigmoid="use_beta_sigmoid" in options and bool(options["use_beta_sigmoid"]),
                recover=recover, beta_ops=rlg.KDA_BETA_OPS,
            )
        recurrent_inputs = (decay, beta)

    initial = tuple(bool(v.context or v.state_version) and not v.padding for v in views)
    indices, conv = tuple(v.state_slot if not v.padding else EMPTY_SLOT for v in views), conv_deps
    if plan.conv_kernel:
        vec_conv = analytical_prefill or (kind == "kda" and decode)
        (conv_node,) = build_recurrent_short_conv_logical(
            ctx, deps=conv_deps, plan=plan, dtype=dtype, tokens=tokens, channels=channels,
            lengths=lengths, indices=indices, initial=initial, decode=decode, vector_variant=vec_conv,
        )
        conv_params = conv_node.execution.kernels.value.recurrent.value.causal_conv.value
        item, total = dtype_bytes(dtype), sum(lengths)
        if vec_conv:
            hist = max(0, plan.conv_kernel - 1) * len(active)
            c_work, c_impl = rlg.pipe_work(
                aiv=float(sum(conv_params.arithmetic(lengths, indices))),
                read_aiv=(total + hist + plan.conv_kernel) * channels * item, write_gm=(total + hist) * channels * item,
            ), ""
        else:
            hist, prev = plan.conv_kernel - 1, sum(v.context > 0 for v in active) * (plan.conv_kernel - 1)
            c_work, c_impl = rlg.pipe_work(
                aiv=float(sum(conv_params.arithmetic(lengths, indices))),
                read_aiv=((total + prev) * channels + plan.conv_kernel * channels) * item,
                write_gm=(total + len(active) * hist) * channels * item,
            ), (rlg.CONV if decode and kind == "gdn" and selected else "")
        conv = (rlg.emit_pipe_node(nodes, conv_node, c_work, implementation=c_impl),)

    if (kind == "kda" and selected and selected.name in {rlg.KDA_RECURRENT_ARCH22, rlg.KDA_RECURRENT_ARCH35}
            and decode and all(1 <= v.q_len <= rlg.KDA_MAX_QUERY_ROWS for v in active)):
        scan = _kda_decode_logical(
            b, nodes, (*conv, *recurrent_inputs), active, selected.name, options,
            keys, heads, dk, dv, runtime, feature_plan=feature_plan,
        )
        last = _kda_output_logical(
            b, nodes, (scan,), gate, tokens, heads, dv, parallel,
            pcp=kda_pcp, local_tokens=padded_tokens, gathered=gathered, prefill=False,
        )
        return LogicalLinearResult(nodes=tuple(nodes), last=last)

    native_prefill = kind == "gdn" and not decode and selected is not None
    chunks = sum(ceil(length / chunk) for length in lengths)
    recurrent = oec.OpRecurrentContract(
        recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(kind)), dk=Slot.of(dk), dv=Slot.of(dv),
        chunk=Slot.of(chunk), chunks=Slot.of(chunks), state_slots=tuple(i.value for i in indices if i.present),
        has_initial_state=Slot.of(any(initial)),
    )
    kda_params = ls.KdaParams(
        heads, keys, dk, dv, chunk_size=chunk, safe_gate=_option_bool(options, "safe_gate", True),
        use_beta_sigmoid=bool(options.get("use_beta_sigmoid")), has_a_log=bool(options.get("has_a_log")),
        has_dt_bias=bool(options.get("has_dt_bias")), allow_neg_eigval=bool(options.get("allow_neg_eigval")),
        gate_dtype=parse_dtype_code(_option_text(options, "gate_dtype", "fp32")),
        beta_dtype=parse_dtype_code(_option_text(options, "beta_dtype", "fp32")), has_initial_state=any(initial),
    )
    if kind == "kda":
        scan_impl, family = selected.name if selected else "kda", "kda"
    elif decode:
        scan_impl, family = (rlg.GDN_RECURRENT_RECIPE if _gdn_options(options).implementation == "arch35_fp32" else "decode_recurrent_scan"), "recurrent_vector"
    else:
        scan_impl, family = selected.name if selected else "gdn", "gdn"
    geometry = ls.RecurrentKernelSpec(
        variant=("kda_recurrent_decode" if decode else "kda_chunk_prefill") if kind == "kda"
        else "gdn_decode" if decode else "gdn_prefill_chunk64",
        lengths=lengths, dtype=parse_dtype_code(dtype), state_dtype=parse_dtype_code(plan.recurrent_state_dtype),
        cache_indices=indices, has_initial_state=initial, kda=Slot.of(kda_params) if kind == "kda" else EMPTY_SLOT,
        gdn=Slot.of(ls.GdnParams(keys, keys, heads, dk, dv, chunk_size=chunk, use_initial_state=any(initial))) if kind == "gdn" else EMPTY_SLOT,
    )
    execution = oec.OpExecutionContract(
        recurrent=recurrent, fusion=oec.OpFusionContract(fusion_role=Slot.of(op_enums.parse_fusion_role(family))),
        kernels=Slot.of(KernelExecutionDeclarations(
            recurrent=Slot.of(geometry), sequence_lengths=Slot.of(lengths), key_heads=Slot.of(keys),
            packed_gdn_prefill_inputs=Slot.of(kind == "gdn" and not decode), packed_gdn_decode_inputs=Slot.of(kind == "gdn" and decode),
        )),
    )
    shape = (tokens, heads, dk, dv)
    if analytical_prefill:
        ag_nodes = build_recurrent_analytical_gates_logical(
            ctx, kind=kind, dtype=dtype, conv=conv, gate_deps=gate_deps, decay=decay, beta=beta,
            tokens=tokens, key_width=key_width, keys=keys, heads=heads, dk=dk, batch_chunk_norm=plan.kda_batch_chunk_norm,
        )
        norm_elems = tokens * rlg.QK_INPUTS * key_width
        norm_size = norm_elems * dtype_bytes(dtype)
        nodes.append(rlg.with_pipe_work(ag_nodes[0], rlg.pipe_work(
            aiv=float(norm_elems * rlg.GDN_L2_NORM_OPS), read_aiv=norm_size, write_gm=norm_size,
        )))
        if len(ag_nodes) > 1:
            fp32 = dtype_bytes("fp32")
            if kind == "gdn":
                nodes.append(rlg.with_pipe_work(ag_nodes[1], rlg.pipe_work(
                    aiv=float(sum(ls.gdn_gate_work(tokens * heads, dtype, dtype, dtype))),
                    read_aiv=(tokens + rlg.QK_INPUTS) * heads * fp32, write_gm=tokens * heads * (fp32 + dtype_bytes(dtype)),
                )))
            else:
                kda_g_ops = sum(ls.kda_gate_work(tokens, heads, dk))
                nodes.append(rlg.with_pipe_work(ag_nodes[1], rlg.pipe_work(
                    aiv=float(kda_g_ops), write_gm=float(kda_g_ops) * dtype_bytes(dtype),
                    read_aiv=tokens * heads * dk * dtype_bytes(dtype) + (tokens * heads + heads + heads * dk) * fp32,
                )))
        normalized = ag_nodes[0].op_id
        gated = (
            _gdn_gating_logical(b, nodes, tuple(v.narrow(0, 0, sum(lengths)) for v in gate_views), sum(lengths), heads)
            if kind == "gdn" and dtype == "bf16" else ag_nodes[1].op_id
        )
        outputs = rlg.append_analytical_prefill_views_logical(
            nodes, prefix=b.prefix, plan=plan, model=model, stage=ctx.stage, requests=ctx.requests,
            phase=ctx.phase, views=views, normalized=normalized, gated=gated, chunk=chunk,
            keys=keys, heads=heads, dk=dk, dv=dv,
        )
        if kind == "gdn":
            gate = tensors.require(tensors.reshape(gate_view, (tokens * heads, dv), name="output_gate_reshape"),
                                   "linear_output_norm_gate", "gate", name="output_gate_contiguous").producer
    elif kind == "kda" and not decode:
        outputs = (_kda_prefill_logical(
            b, nodes, conv, decay, beta, shape, execution, geometry,
            beta_preprocessed=projection is not None and not bool(options.get("use_beta_sigmoid")),
            native=selected is not None and selected.name in {"ascend_kda_chunk_state", "ascend_kda_chunk_prepare_state"},
        ),)
    else:
        (scan_node,) = build_recurrent_generic_scan_logical(
            ctx, kind=kind, decode=decode, native_prefill=native_prefill, deps=(*conv, *recurrent_inputs),
            shape=shape, dtype=dtype, execution=execution, tokens=tokens, heads=heads, dv=dv,
        )
        state_elements, active_tokens = heads * dk * dv, sum(lengths)
        state_bytes = state_elements * dtype_bytes(plan.recurrent_state_dtype)
        outputs = (rlg.emit_pipe_node(
            nodes, scan_node,
            rlg.pipe_work(
                aiv=float((rlg.DECODE_OPS_PER_STATE_ELEMENT if decode else rlg.PREFILL_OPS_PER_STATE_ELEMENT) * active_tokens * state_elements),
                read_aiv=active_tokens * channels * dtype_bytes(dtype) + sum(bool(v.context or v.state_version) for v in active) * state_bytes,
                write_gm=active_tokens * value_width * dtype_bytes(dtype) + len(active) * state_bytes,
            ),
            implementation=scan_impl,
        ),)
    last = (
        _kda_output_logical(b, nodes, outputs, gate, tokens, heads, dv, parallel, pcp=kda_pcp,
                            local_tokens=padded_tokens, gathered=gathered, prefill=all(v.phase == "prefill" for v in active))
        if kind == "kda" else _emit_linear_output_logical(b, nodes, outputs, gate, tokens, heads, dv, tp)
    )
    return LogicalLinearResult(nodes=tuple(nodes), last=last)
