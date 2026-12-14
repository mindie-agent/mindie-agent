# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build GDN projection, gate, state and convolution declarations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
from math import ceil
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.ir import leaf_specs as ls
from mindie_agent.sim.ir import op_contracts as oc
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir import op_execution_contracts as oec
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, PortName, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    GDN_DECODE_VECTOR_LANE_ALIGNMENT as VECTOR_LANE_ALIGNMENT,
)
from mindie_agent.sim.ir.leaf_specs import (
    gdn_decode_token_vector_ops as token_vector_ops,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, SourceBoundaryKind
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    RewriteExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.recurrent_builders import gdn_record_head_bytes
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    GDN_CHUNK32_TOKENS,
    GDN_CHUNK64_TOKENS,
    GDN_HEAD_DIM_K,
    state_value_step,
)
from mindie_agent.sim.prediction.projections import gdn_input_projections_logical
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.structure_groups import declare_group as _declare_group
from mindie_agent.sim.prediction.structure_groups import source_reference as _source_reference
from mindie_agent.sim.prediction.tensors import LogicalTensorLowering
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.json_codec import freeze_json
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.operators import PCP_GDN_HUPDATE_RECIPE
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.schema.workload import RequestView

from . import gdn_call_builders as gcb
from . import recurrent_linear_geometry as rlg
from .recurrent_linear_geometry import RecurrentSsaContext

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.lowering import Builder

declare_group = _declare_group
source_reference: Callable[[str, str], dict[str, str]] = _source_reference
CONV, GATING, GDN_RECURRENT_RECIPE = rlg.CONV, rlg.GATING, rlg.GDN_RECURRENT_RECIPE
GDN_VERIFY_KERNEL = gcb.GDN_VERIFY_KERNEL
_GDN_HUPDATE_K_SLICE = 64
_GDN_HUPDATE_K_SLICES = 2
_GDN_PREFIX_STATE_READS = 6
_GDN_PREFIX_STATE_WRITES = 4
_GDN_CONV_SPEC_RETAINED_ROWS = 2
_DECODE_CALLER = oec.OpLoweringContract(invocation_class=Slot.of("vector"), caller=Slot.of("ascend_gdn_decode"))


@dataclass(frozen=True, slots=True)
class GdnDecodeOptions:
    """Runtime options for the shared GDN decode builder."""

    index_stride: int
    implementation: str
    gating_programs: Slot[int] = EMPTY_SLOT


def _gdn_state_execution(
    views: Sequence[RequestView], initial: tuple[bool, ...],
    operation: Literal["gather_read", "scatter_publish"], dtype: str,
) -> oec.OpExecutionContract:
    return oec.OpExecutionContract(
        recurrent=oec.OpRecurrentContract(
            recurrent_attention_kind=Slot.of("gdn"), state_layout=Slot.of("V,K"),
            operation=Slot.of(op_enums.parse_recurrent_operation(operation)),
            state_rows=Slot.of(sum(not view.padding for view in views)),
        ),
        kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(ls.RecurrentKernelSpec(
            state_dtype=parse_dtype_code(dtype), cache_indices=tuple(v.state_slot for v in views),
            has_initial_state=initial,
        )))),
        rewrite=Slot.of(RewriteExecutionDeclaration(state_effect=Slot.of(operation == "scatter_publish"))),
    )


def _gdn_state_node_logical(
    ctx: RecurrentSsaContext, name: str, deps: Sequence[str], state_shape: tuple[int, ...], *,
    family: Literal["state_gather", "state_scatter"], dtype: str,
    views: Sequence[RequestView], initial: tuple[bool, ...],
    operation: Literal["gather_read", "scatter_publish"], primary_output: str = "",
) -> LogicalOpNode:
    ports = oc.OpPortContract(primary_output=Slot.of(PortName(primary_output))) if primary_output else oc.EMPTY_OP_PORT_CONTRACT
    return rlg._ssa_node(
        ctx, name, deps, state_shape, family=family, dtype=dtype,
        ports=ports, execution=_gdn_state_execution(views, initial, operation, dtype),
    )


def _gdn_prefix_execution(
    heads: int, dk: int, dv: int, lengths: tuple[int, ...], chunk: int, chunks: int,
) -> oec.OpExecutionContract:
    return oec.OpExecutionContract(
        attention=oec.OpAttentionContract(heads=Slot.of(heads), sequence_tokens=lengths),
        recurrent=oec.OpRecurrentContract(
            recurrent_attention_kind=Slot.of("gdn"), dk=Slot.of(dk), dv=Slot.of(dv),
            chunk=Slot.of(chunk), chunks=Slot.of(chunks),
        ),
    )


def _gdn_gating_node_logical(
    ctx: RecurrentSsaContext, inputs: tuple[TensorValue, ...], rows: int, heads: int, *,
    options: GdnDecodeOptions | None = None, name: str = "delta_gates",
    source_boundary: SourceBoundaryKind = "",
) -> LogicalOpNode:
    programs = options.gating_programs if options is not None else EMPTY_SLOT
    if programs.value_or(1) < 1:
        raise ModelingError("gdn_gating_requires_positive_program_count")
    bindings = tuple((v.producer, v.output) for v in inputs if isinstance(v.output, str))
    ports = rlg._with_input_bindings(
        oc.OpPortContract(
            tensor_inputs=tuple(rlg._value_geometry(v, r) for v, r in zip(inputs, ("beta", "alpha"), strict=True)),
            outputs=(PortName("fp32_decay"), PortName("bf16_beta")),
        ),
        bindings,
    )
    return rlg._ssa_node(
        ctx, name, tuple({v.producer: None for v in inputs}), (rows, heads),
        family="gdn_gating", dtype="bf16", ports=ports, source_boundary=source_boundary,
        execution=oec.OpExecutionContract(lowering=replace(
            _DECODE_CALLER if options is not None else oec.OpLoweringContract(),
            source=Slot.of(DeclarationSource(
                GATING, path=str(rlg.GDN_GATING_SOURCE["path"]), sha256=str(rlg.GDN_GATING_SOURCE["sha256"]),
            )),
            launch_count=programs,
        )),
    )


def build_gdn_chunk32_kernels_logical(
    ctx: RecurrentSsaContext, *, inputs: tuple[TensorValue, ...], source_values: tuple[TensorValue, ...],
    gather_id: str, lengths: tuple[int, ...], initial: tuple[bool, ...],
    rows: int, keys: int, heads: int, dk: int, dv: int, chunks: int, state_shape: tuple[int, ...],
) -> tuple[LogicalOpNode, ...]:
    """Build Chunk32 prepare, state, and output kernels as pure SSA LogicalOpNodes."""
    chunk, roles = GDN_CHUNK32_TOKENS, ("q", "k", "v", "gate", "beta")
    execution = oec.OpExecutionContract(
        attention=oec.OpAttentionContract(heads=Slot.of(heads), sequence_tokens=lengths),
        lowering=oec.OpLoweringContract(structure_block=Slot.of("attention")),
        recurrent=oec.OpRecurrentContract(
            chunk=Slot.of(chunk), chunks=Slot.of(chunks), dk=Slot.of(dk), dv=Slot.of(dv),
            recurrent_attention_kind=Slot.of("gdn"),
        ),
        kernels=Slot.of(KernelExecutionDeclarations(
            key_heads=Slot.of(keys), lengths=Slot.of(lengths),
            recurrent=Slot.of(ls.RecurrentKernelSpec(
                variant="gdn_prefill_chunk32", lengths=lengths,
                gdn=Slot.of(ls.GdnParams(keys, keys, heads, dk, dv, chunk_size=chunk, bt=chunk)),
                has_initial_state=initial,
            )),
        )),
    )
    prep_builder = LogicalGraphBuilder(
        prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=ctx.role, stage=ctx.stage, requests=ctx.requests,
    )
    prep_builder.recurrent(
        prep_builder.input("x", (1, heads, rows, dk), DTypeCode.BF16),
        kind="recurrent_vector", family=Slot.of(OpFamilyId("gdn_prepare")), output_dtype=Slot.of(DTypeCode.BF16),
        output_layout=Slot.of(replace(TensorLayout.contiguous((1, heads, rows, dk)), storage_shape=(1, heads, chunks * chunk, dk))),
        name="gdn_prepare",
    )
    (raw_prep,) = prep_builder.emit_logical_nodes()
    prep_node = replace(
        raw_prep, data_deps=tuple(v.producer for v in inputs), source_boundary="kernel",
        ports=replace(
            raw_prep.ports,
            tensor_inputs=tuple(rlg._value_geometry(v, r) for r, v in zip(roles, inputs, strict=True)),
            source_views=tuple(rlg._value_geometry(v, r) for r, v in zip(roles, source_values, strict=True)),
        ),
        execution=replace(execution, lowering=replace(execution.lowering, implementation=Slot.of("gdn_prepare_arch35_chunk32"))),
    )
    sk = execution.kernels.value
    s_rec = replace(sk.recurrent.value, gdn=Slot.of(replace(sk.recurrent.value.gdn.value, stage="chunk32_state")))
    state_node = rlg._ssa_node(
        ctx, "gdn_state", (prep_node.op_id, gather_id), state_shape,
        family="gdn_state", dtype="fp32", source_boundary="kernel",
        execution=replace(
            execution, lowering=replace(execution.lowering, implementation=Slot.of("gdn_state_arch35_chunk32")),
            kernels=Slot.of(replace(sk, recurrent=Slot.of(s_rec))),
        ),
    )
    output_node = rlg._ssa_node(
        ctx, "gdn_output", (prep_node.op_id, state_node.op_id), (1, rows, heads, dv),
        family="gdn_output", dtype="bf16", source_boundary="kernel",
        execution=replace(execution, lowering=replace(execution.lowering, implementation=Slot.of("gdn_output_arch35_chunk32"))),
    )
    return (prep_node, state_node, output_node)


def build_gdn_pcp_prefix_logical(
    ctx: RecurrentSsaContext, *, states: tuple[str, ...], lengths: tuple[int, ...],
    heads: int, dk: int, dv: int, chunk: int, chunks: int, pcp: int,
) -> tuple[LogicalOpNode, ...]:
    """Build PCP GDN prefix update, allgathers, and prefix scan in pure SSA."""
    prefix_exec = _gdn_prefix_execution(heads, dk, dv, lengths, chunk, chunks)
    update_node = rlg._ssa_node(
        ctx, PCP_GDN_HUPDATE_RECIPE, states, (len(lengths), heads, dk, dk),
        family="recurrent_scan", dtype="fp32", source_boundary="kernel",
        sharding=oc.OpShardingContract(pcp=Slot.of(pcp), idle_pcp_hupdate=Slot.of(not chunks)),
        execution=prefix_exec,
    )
    state_gather = rlg._ssa_collective_node(
        ctx, "pcp_gdn_state_gather", states, (pcp, len(lengths), heads, dk, dv),
        kind="allgather", axis="pcp", group_size=pcp, dtype="fp32", declare_group_size=False,
    )
    phi_gather = rlg._ssa_collective_node(
        ctx, "pcp_gdn_hupdate_gather", (update_node.op_id,), (pcp, len(lengths), heads, dk, dk),
        kind="allgather", axis="pcp", group_size=pcp, dtype="fp32", declare_group_size=False,
    )
    scan_node = rlg._ssa_node(
        ctx, "pcp_gdn_prefix_scan", (state_gather.op_id, phi_gather.op_id),
        (pcp - 1, len(lengths), heads, dk, dv), family="recurrent_scan", dtype="fp32", execution=prefix_exec,
    )
    return (update_node, state_gather, phi_gather, scan_node)


def build_gdn_decode_conv_logical(
    ctx: RecurrentSsaContext, *, conv_input: TensorValue, index_producer: str,
    rows: int, tokens: int, channels: int, width: int, stride: int,
    lengths: tuple[int, ...], slots: tuple[int, ...], state_write_bytes: float,
    conv_state_dtype: str, conv_params: ls.CausalConvParams,
    cache_indices: tuple[Slot[int], ...], has_initial_state: tuple[bool, ...], name_prefix: str = "",
) -> tuple[LogicalOpNode, ...]:
    """Build GDN decode short convolution via ``LogicalGraphBuilder.emit_logical_nodes``."""
    conv_builder = LogicalGraphBuilder(
        prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=ctx.role, stage=ctx.stage, requests=ctx.requests,
    )
    conv_builder.recurrent(
        conv_builder.input("x", (rows, channels), DTypeCode.BF16),
        kind="short_convolution", output_dtype=Slot.of(DTypeCode.BF16),
        output_layout=Slot.of(replace(TensorLayout.contiguous((rows, channels)), storage_shape=(tokens, channels))),
        name=name_prefix + "short_convolution",
    )
    (raw_conv,) = conv_builder.emit_logical_nodes()
    ports = (rlg._with_input_bindings(raw_conv.ports, ((conv_input.producer, conv_input.output),))
             if isinstance(conv_input.output, str) else raw_conv.ports)
    return (replace(
        raw_conv, data_deps=tuple({k: None for k in (conv_input.producer, index_producer)}),
        source_boundary="kernel", ports=ports,
        execution=oec.OpExecutionContract(
            lowering=_DECODE_CALLER,
            attention=oec.OpAttentionContract(
                sequence_tokens=lengths, physical_query_rows=Slot.of(tokens), query_rows=Slot.of(rows),
                cache_index_row_stride=Slot.of(stride), cache_index_dtype=Slot.of(DTypeCode.INT32),
            ),
            recurrent=oec.OpRecurrentContract(
                kernel_width=Slot.of(width), state_layout=Slot.of("slots_history_channels"),
                state_contract=Slot.of("conv_history_slots_history_channels"), state_slots=slots,
                state_write_bytes=Slot.of(state_write_bytes),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(ls.RecurrentKernelSpec(
                variant="causal_conv_update", lengths=lengths, state_dtype=parse_dtype_code(conv_state_dtype),
                causal_conv=Slot.of(conv_params), cache_indices=cache_indices,
                has_initial_state=has_initial_state,
            )))),
        ),
    ),)


def build_gdn_decode_scan_logical(
    ctx: RecurrentSsaContext, *, scan_deps: tuple[str, ...], rows: int, tokens: int,
    keys: int, heads: int, dk: int, dv: int, active: tuple[RequestView, ...],
    active_lengths: tuple[int, ...], lengths: tuple[int, ...], state_dtype: str,
    decay_dtype: DTypeCode, recurrence: str, recover: bool, fused: bool,
    norm_ops: float, gate_ops: float, recover_params: Slot[ls.RecoverSsmParams],
    ports: oc.OpPortContract, name_prefix: str = "", fla: Slot[NativeCallDeclaration] = EMPTY_SLOT,
) -> tuple[LogicalOpNode, ...]:
    """Build GDN decode recurrence scan as a pure SSA LogicalOpNode."""
    return (rlg._ssa_node(
        ctx, name_prefix + "decode_recurrent_scan", scan_deps, (rows, heads, dk, dv),
        family="recurrent_vector", dtype="bf16", source_boundary="kernel" if fused else "", ports=ports,
        execution=oec.OpExecutionContract(
            lowering=replace(
                _DECODE_CALLER, structure_block=Slot.of("attention"), implementation=Slot.of(recurrence),
                native_kind=Slot.of(SymbolName(GDN_VERIFY_KERNEL)) if recover else (
                    Slot.of(SymbolName(fla.value.abi_id.value)) if fla.present else EMPTY_SLOT
                ), native_implementation=fla,
            ),
            attention=oec.OpAttentionContract(
                heads=Slot.of(heads), sequence_tokens=active_lengths,
                physical_query_rows=Slot.of(tokens), query_rows=Slot.of(rows),
            ),
            recurrent=oec.OpRecurrentContract(
                recurrent_attention_kind=Slot.of("gdn"), dk=Slot.of(dk), dv=Slot.of(dv), recover_ssm=Slot.of(recover),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(
                key_heads=Slot.of(keys), packed_gdn_decode_inputs=Slot.of(True),
                lengths=Slot.of(active_lengths), sequence_lengths=Slot.of(lengths),
                recurrent=Slot.of(ls.RecurrentKernelSpec(
                    variant="recover_ssm_verify" if recover else "gdn_decode",
                    lengths=active_lengths, state_dtype=parse_dtype_code(state_dtype),
                    gdn=Slot.of(ls.GdnParams(keys, keys, heads, dk, dv, gate_dtype=decay_dtype)),
                    fused_qk_l2norm_ops=int(norm_ops), fused_gdn_gate_ops=int(gate_ops),
                    gdn_launch_lengths=lengths if fla.present else (),
                    recover_ssm=recover_params, cache_indices=tuple(v.state_slot for v in active),
                    has_initial_state=tuple(bool(v.context or v.state_version) for v in active),
                )),
            )),
        ),
    ),)


def _gdn_chunk32_logical(
    b: Builder, nodes: list[LogicalOpNode], tensors: LogicalTensorLowering,
    conv: str, gated: str, raw_beta: TensorValue,
    views: Sequence[RequestView], keys: int, heads: int, dk: int, dv: int,
) -> TensorValue:
    """Emit Chunk32 prefill kernels and state gather/scatter directly onto ``nodes`` in pure SSA."""
    ctx, lengths = rlg._placement_from_builder(b), tuple(v.q_len for v in views)
    rows, chunk = sum(lengths), GDN_CHUNK32_TOKENS
    chunks = sum(ceil(length / chunk) for length in lengths)
    item, fp32, key_width, value_width = dtype_bytes("bf16"), dtype_bytes("fp32"), keys * dk, heads * dv
    qkv = tensors.result(conv, (rows, rlg.QK_INPUTS * key_width + value_width))
    planes = (("q", keys, dk, 0), ("k", keys, dk, key_width), ("v", heads, dv, rlg.QK_INPUTS * key_width))
    packed = tensors.concatenate_flat(
        [tensors.reshape(qkv.narrow(1, off, c * d), (rows * c * d,), name=f"{n}_flat") for n, c, d, off in planes],
        "qkv_concatenate",
    )
    state_shape, state_elements = (len(views), heads, dv, dk), heads * dv * dk
    state_blocks = ceil(state_elements / rlg.GDN_STATE_BLOCK_ELEMENTS)
    initial = tuple(v.context > 0 and not v.padding for v in views)
    active, region_start = sum(not v.padding for v in views), len(nodes)
    gather = rlg.emit_pipe_node(
        nodes,
        _gdn_state_node_logical(
            ctx, "gather_recurrent_state", (conv,), state_shape, family="state_gather",
            dtype="fp32", views=views, initial=initial, operation="gather_read", primary_output="initial_state",
        ),
        rlg.pipe_work(
            read_aiv=sum(initial) * state_elements * fp32 + state_blocks * (len(views) + sum(initial) * fp32),
            write_gm=len(views) * state_elements * fp32,
        ),
    )
    gate, beta = tensors.result(gated, (1, rows, heads), "fp32", output="fp32_decay"), tensors.reshape(raw_beta, (1, rows, heads), name="raw_beta_view")
    gate_first = tensors.contiguous(gate.permute((0, 2, 1)), "g_head_first", reason="fla_BSN_to_BNS")
    beta_first = tensors.contiguous(beta.permute((0, 2, 1)), "beta_head_first", reason="fla_BSN_to_BNS")
    values = tuple(tensors.reshape(packed.narrow(0, rows * off, rows * c * d), (1, rows, c, d), name=f"{n}_view") for n, c, d, off in planes)
    head_first = tuple(tensors.contiguous(v.permute(rlg.SWAP_SEQUENCE_AND_HEAD_AXES), f"{n}_head_first", reason="fla_BSND_to_BNSD")
                       for (n, _, _, _), v in zip(planes, values, strict=True))
    prep_node, state_node, output_node = build_gdn_chunk32_kernels_logical(
        ctx, inputs=(*head_first, gate_first, beta_first), source_values=(*values, gate, beta),
        gather_id=gather, lengths=lengths, initial=initial, rows=rows, keys=keys, heads=heads,
        dk=dk, dv=dv, chunks=chunks, state_shape=state_shape,
    )
    chunk_pairs, gqa = chunks * heads * chunk * chunk, heads // keys
    prep_read = rows * (rlg.QK_INPUTS * key_width * item + value_width * item + heads * (fp32 + item) + (key_width + heads * (dk + dv)) * item)
    prep_write = rows * (rlg.QK_INPUTS * keys * (dk * item + fp32) + heads * (fp32 + chunk * item))
    prep_hbm_read = rows * (rlg.QK_INPUTS * key_width * item + value_width * item + heads * (fp32 + item) + (key_width + rlg.QK_INPUTS * heads * (dk + dv)) * item)
    s_grp = min(rlg.GDN_MAX_TASK_GROUP_HEADS, gqa, ceil(len(views) * heads / rlg.GDN_CHUNK32_AIC_CORES))
    o_grp = min(rlg.GDN_MAX_TASK_GROUP_HEADS, gqa)
    state_flops, state_ops = prep_node.execution.kernels.value.recurrent.value.gdn_chunk32_state_work()
    nodes.extend((
        rlg.with_pipe_work(prep_node, rlg.pipe_work(
            aic=(("bf16", float(rlg.FLOPS_PER_MAC * chunks * chunk * chunk * (key_width + heads * (dk + dv)))),),
            read_aiv=prep_read, write_gm=prep_write, hbm_read=prep_hbm_read, hbm_write=prep_write,
            aiv=float(rows * (rlg.QK_INPUTS * key_width * rlg.GDN_L2_NORM_OPS + heads * (dk + dv) * rlg.GDN_PREPARE_SCALE_OPS)
                      + chunks * heads * (chunk * rlg.GDN_GATE_CUMSUM_OPS + chunk * chunk * rlg.GDN_CAUSAL_DECAY_OPS + rlg.GDN_CHUNK32_INVERSE_OPS)),
        )),
        rlg.with_pipe_work(state_node, rlg.pipe_work(
            aic=(("bf16", float(state_flops)),), aiv=float(state_ops),
            read_aiv=len(views) * state_elements * fp32 + rows * (value_width * item + heads * fp32)
            + (rows * (key_width * ceil(gqa / s_grp) + heads * (dk + dv)) + chunks * state_elements) * item,
            write_gm=len(views) * state_elements * fp32 + chunks * state_elements * item + rows * value_width * item,
        )),
        rlg.with_pipe_work(output_node, rlg.pipe_work(
            aic=(("bf16", float(rlg.FLOPS_PER_MAC * (chunk_pairs * dk + chunks * chunk * state_elements + rows * value_width * chunk))),),
            read_aiv=(rlg.QK_INPUTS * key_width * ceil(gqa / o_grp) * rows + chunks * state_elements + rows * value_width) * item + rows * heads * fp32,
            write_gm=rows * value_width * item,
            aiv=float(chunk_pairs * rlg.GDN_CAUSAL_DECAY_OPS + rows * value_width * rlg.GDN_OUTPUT_FUSE_OPS),
        )),
    ))
    prepare, state, output = prep_node.op_id, state_node.op_id, output_node.op_id
    for name, count in (("q_hat", keys), ("k_hat", keys)):
        val = tensors.contiguous(tensors.result(prepare, (1, count, rows, dk), output=name).permute(rlg.SWAP_SEQUENCE_AND_HEAD_AXES),
                                 f"{name}_export", reason="fla_requested_normalized_output")
        tensors.copy_into(val, TensorValue("", val.dtype, val.layout, output=f"caller:{name}"), f"{name}_caller_copy")
    for name, shape, dtype in (("q_rstd", (1, keys, rows), "fp32"), ("k_rstd", (1, keys, rows), "fp32"),
                               ("A", (1, heads, rows, chunk), "bf16"), ("g_cumsum", (1, heads, rows), "fp32")):
        val = tensors.result(prepare, shape, dtype, output=name)
        if name == "g_cumsum":
            val = tensors.contiguous(val.permute((0, 2, 1)), "g_cumsum_export", reason="fla_requested_cumsum_output")
        tensors.copy_into(val, TensorValue("", val.dtype, val.layout, output=f"caller:{name}"), f"{name}_caller_copy")
    rlg.emit_pipe_node(
        nodes, _gdn_state_node_logical(ctx, "scatter_recurrent_state", (state,), state_shape, family="state_scatter",
                                       dtype="fp32", views=views, initial=initial, operation="scatter_publish", primary_output="persistent_cache"),
        rlg.pipe_work(read_aiv=active * (state_elements + state_blocks) * fp32, write_gm=active * state_elements * fp32),
    )
    region = nodes[region_start:]
    ids = {node.op_id for node in region}
    declare_group(
        nodes, key=b.prefix + ".gdn_chunk", role="gdn_chunk", family="gdn",
        members=tuple(node.op_id for node in region),
        entries=tuple(node.op_id for node in region if any(dep not in ids for dep in node.data_deps) or not node.data_deps),
        anchor=output, block="attention",
        view=freeze_json(project_json({"tokens": rows, "heads": heads, "key_heads": keys, "key_width": dk, "value_width": dv,
              "dtype": "bf16", "state_dtype": "fp32", "sequence_tokens": lengths, "chunk": chunk, "pcp": 1})),
        implementation=freeze_json(project_json({"native_kind": "ChunkGatedDeltaRuleFwd",
                        "native_kinds": ("ChunkGatedDeltaRuleFwdPrepare", "ChunkFwdH", "ChunkFwdO"),
                        "selection": "arch35_gdn_prefill_composite", "conditions": {"pcp": 1, "chunk": chunk, "state_dtype": "fp32"}})),
        source=freeze_json(project_json(source_reference(rlg.SOURCES[0].relative_path,
                                "AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused"))),
        fusion_status="fused_existing", fusion_reason="arch35_native_gdn_prefill_composite", native_fusion_eligible=False,
    )
    return tensors.result(output, (rows, heads, dv))


def _gdn_gating_logical(
    b: Builder, nodes: list[LogicalOpNode], inputs: tuple[TensorValue, ...], rows: int, heads: int, *,
    options: GdnDecodeOptions | None = None, name: str = "delta_gates", source_boundary: SourceBoundaryKind = "",
) -> str:
    """Emit GDN gating node with bound pipe work directly onto ``nodes`` in pure SSA."""
    item, fp32, elements = rlg.BF16_BYTES, dtype_bytes("fp32"), rows * heads
    return rlg.emit_pipe_node(
        nodes, _gdn_gating_node_logical(rlg._placement_from_builder(b), inputs, rows, heads, options=options, name=name, source_boundary=source_boundary),
        rlg.pipe_work(aiv=float(sum(ls.gdn_gate_work(elements, inputs[1].dtype, inputs[0].dtype, "bf16"))),
                      read_aiv=rlg.QK_INPUTS * heads * (rows * item + fp32), write_gm=elements * (fp32 + item)),
        implementation=GATING,
    )


def _gdn_projections_logical(
    b: Builder, nodes: list[LogicalOpNode], tensors: LogicalTensorLowering, deps: str, tokens: int,
    keys: int, heads: int, dk: int, dv: int, tp: int,
    caller: Literal["prefill", "decode", "analytical"], runtime: Software | None = None,
) -> tuple[TensorValue, TensorValue, tuple[TensorValue, TensorValue]]:
    total_keys = b.plan.linear_key_heads or b.plan.linear_heads
    replication, key_width, value_width = (tp // total_keys if tp > total_keys else 1), keys * dk, heads * dv
    channels = rlg.QK_INPUTS * key_width + value_width
    conv, gate, (beta, alpha) = gdn_input_projections_logical(
        b, nodes, tensors, deps=deps, tokens=tokens, hidden=b.model.hidden_size,
        conv_width=rlg.QK_INPUTS * key_width // replication + value_width, value_width=value_width, heads=heads,
    )
    ctx = rlg._placement_from_builder(b)
    if replication > 1:
        packed = rlg.emit_pipe_node(
            nodes, rlg._ssa_collective_node(
                ctx, "gdn_key_head_replicate", (conv.producer,), (tokens, channels),
                kind="allgather", axis="local_tp", group_size=replication, dtype=b.model.activation_dtype,
                sharding_extra=oc.OpShardingContract(local_tp_width=Slot.of(replication), local_tp_stride=Slot.of(1), steps=Slot.of(replication - 1)),
            ),
            rlg.pipe_work(hccl=tokens * rlg.QK_INPUTS * key_width * dtype_bytes(b.model.activation_dtype) * (replication - 1) / replication),
        )
        conv = tensors.result(packed, (tokens, channels))
    split_nodes, (conv, gate, beta, alpha) = gcb.emit_gdn_projection_split_logical(
        prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=ctx.role, stage=ctx.stage, requests=ctx.requests,
        gdn_layout=b.plan.gdn_layout, act_dtype=b.model.activation_dtype,
        conv=conv, gate=gate, beta=beta, alpha=alpha, tokens=tokens, channels=channels,
        value_width=value_width, heads=heads, caller=caller, decode_caller=_DECODE_CALLER, runtime=runtime,
    )
    nodes.extend(split_nodes)
    return conv, gate, (beta, alpha)


def _rows_for_phase_logical(
    b: Builder, nodes: list[LogicalOpNode], tensors: LogicalTensorLowering, value: TensorValue,
    ranges: tuple[tuple[int, int], ...], phase: str, role: str,
) -> TensorValue:
    if all(left + size == right for (left, size), (right, _) in pairwise(ranges)):
        return value.narrow(0, ranges[0][0], sum(size for _, size in ranges))
    rows = sum(size for _, size in ranges)
    shape, size = (rows, *value.layout.shape[1:]), rows * (value.layout.elements // value.layout.shape[0]) * dtype_bytes(value.dtype)
    ports = oc.OpPortContract(source_views=tuple(rlg._value_geometry(value.narrow(0, s, c), role) for s, c in ranges))
    if isinstance(value.output, str):
        ports = rlg._with_input_bindings(ports, ((value.producer, value.output),))
    copy = rlg.emit_pipe_node(
        nodes, rlg._ssa_node(
            rlg._placement_from_builder(b), f"{phase}_{role}_gather", (value.producer,), shape, family="tensor_copy",
            dtype=value.dtype, ports=ports, execution=oec.OpExecutionContract(lowering=oec.OpLoweringContract(tensor_copy_kind=Slot.of("gather"))),
        ),
        rlg.pipe_work(read_aiv=size, write_gm=size),
    )
    return tensors.result(copy, shape, value.dtype)


def _gdn_prefill_logical(
    b: Builder, nodes: list[LogicalOpNode], tensors: LogicalTensorLowering, views: Sequence[RequestView],
    deps: str, tokens: int, channels: int, keys: int, heads: int, dk: int, dv: int,
    tp: int, runtime: Software, *, chunk: int, pcp: int, pcp_rank: int | None, decode_options: GdnDecodeOptions,
) -> str:
    value_width = heads * dv
    conv, z, gates = _gdn_projections_logical(b, nodes, tensors, deps, tokens, keys, heads, dk, dv, tp, "prefill")
    zero = rlg.emit_pipe_node(
        nodes, rlg._ssa_node(rlg._placement_from_builder(b), "core_output_zero", (deps,), (tokens, heads, dv), family="tensor_fill", dtype="bf16"),
        rlg.pipe_work(aiv=float(tokens * value_width), read_aiv=0.0, write_gm=tokens * value_width * rlg.BF16_BYTES),
    )
    destination = tensors.result(zero, (tokens, heads, dv))
    offsets = tuple(zip(views, tuple(accumulate((v.q_len for v in views), initial=0))[:-1], strict=True))
    copied: list[str] = []
    prefix_deps: tuple[str, ...] = ()
    for phase in ("prefill", "decode"):
        part = tuple((view, offset) for view, offset in offsets if view.phase == phase)
        if not part:
            continue
        branch = tuple(view for view, _ in part)
        ranges = tuple((offset, view.q_len) for view, offset in part if view.q_len > 0)
        branch_rows = sum(count for _, count in ranges)
        if not branch_rows and phase == "decode":
            continue
        branch_conv = _rows_for_phase_logical(b, nodes, tensors, conv, ranges, phase, "conv") if ranges else conv.narrow(0, 0, 0)
        branch_gates = tuple(_rows_for_phase_logical(b, nodes, tensors, value, ranges, phase, role) if ranges else value.narrow(0, 0, 0)
                             for role, value in zip(("beta", "alpha"), gates, strict=True))
        if phase == "prefill":
            output = _gdn_prefill_core_logical(
                b, nodes, tensors, branch, branch_conv, branch_gates, channels, keys, heads, dk, dv,
                runtime, chunk=chunk, pcp=pcp, pcp_rank=pcp_rank,
            )
            if output is None:
                continue
            if isinstance(output, str):
                prefix_deps = (output,)
                continue
        else:
            scan = _gdn_decode_core_logical(
                b, nodes, tensors, branch, deps, branch_rows, channels, keys, heads, dk, dv, decode_options,
                runtime, branch_conv, branch_gates, name_prefix="mixed_decode_",
            )
            output = tensors.result(scan, (branch_rows, heads, dv))
        if all(left + size == right for (left, size), (right, _) in pairwise(ranges)):
            name = "core_output_copy" if len(part) == len(views) else f"{phase}_core_output_copy"
            copied.append(tensors.copy_into(output, destination.narrow(0, ranges[0][0], branch_rows), name).producer)
        else:
            packed_offsets = tuple(accumulate((count for _, count in ranges), initial=0))[:-1]
            for index, ((start, count), packed) in enumerate(zip(ranges, packed_offsets, strict=True)):
                copied.append(tensors.copy_into(
                    output.narrow(0, packed, count), destination.narrow(0, start, count), f"{phase}_core_output_copy{index}",
                ).producer)
    gate = tensors.require(tensors.reshape(z, (tokens * heads, dv), name="output_gate_reshape"),
                           "linear_output_norm_gate", "gate", name="output_gate_contiguous")
    mixed = len({view.phase for view in views}) > 1
    state_writes = tuple(node.op_id for node in nodes if node.semantic_kind == "state_scatter") if mixed else ()
    ports = oc.OpPortContract(control_edges=Slot.of(tuple(oc.ControlEdgeRecord(NodeId(op)) for op in state_writes))
                              if state_writes else EMPTY_SLOT)
    return rlg.append_linear_output_logical(
        b, nodes, (*(tuple(copied) or (zero,)), *prefix_deps, *state_writes),
        gate.producer, tokens, heads, dv, tp, ports=ports,
    )


def _gdn_prefill_core_logical(
    b: Builder, nodes: list[LogicalOpNode], tensors: LogicalTensorLowering, views: Sequence[RequestView],
    conv_view: TensorValue, gate_views: tuple[TensorValue, ...], channels: int, keys: int, heads: int,
    dk: int, dv: int, runtime: Software, *, chunk: int, pcp: int, pcp_rank: int | None,
) -> TensorValue | str | None:
    rows, dtype, item = sum(view.q_len for view in views), "bf16", rlg.BF16_BYTES
    if not rows:
        return _gdn_pcp_prefix_logical(b, nodes, (conv_view.producer,), views, heads, dk, dv, chunk, pcp) if pcp > 1 else None
    gates = tuple(tensors.contiguous(value, f"{name}_contiguous", reason="gdn_split_ba.contiguous")
                  for name, value in zip(("beta", "alpha"), gate_views, strict=True))
    conv_input = tensors.contiguous(conv_view, "convolution_input_contiguous", reason="causal_conv1d_fn.contiguous")
    width, lengths = b.plan.conv_kernel, tuple(view.q_len for view in views)
    initial = tuple(view.context > 0 and not view.padding for view in views)
    state_slots = tuple(view.state_slot if view.state_slot.value_or(0) else EMPTY_SLOT for view in views)
    draft = runtime.speculative_input.draft_proposal_count
    ctx = rlg._placement_from_builder(b)
    conv_deps: tuple[str, ...] = (conv_input.producer,)
    if pcp > 1:
        tail = rlg.emit_pipe_node(nodes, rlg._ssa_collective_node(
            ctx, "pcp_conv_tail_gather", conv_deps, (pcp, len(views), width - 1, channels),
            kind="allgather", axis="pcp", group_size=pcp, dtype=dtype, declare_group_size=False,
        ), rlg.pipe_work(hccl=(pcp - 1) * len(views) * (width - 1) * channels * item))
        conv_deps = (*conv_deps, tail)
    conv_params = ls.CausalConvParams(
        channels, width, "varlen", has_bias=False, activation="silu",
        state_history_slots=width - 1 + draft, null_block_id=Slot.of(0), seq_lengths=lengths,
    )
    conv = rlg.emit_pipe_node(nodes, rlg._ssa_node(
        ctx, "short_convolution", conv_deps, (rows, channels), family="causal_conv1d_fn", dtype=dtype, source_boundary="kernel",
        execution=oec.OpExecutionContract(
            recurrent=oec.OpRecurrentContract(
                kernel_width=Slot.of(width), state_history_slots=Slot.of(width - 1 + draft), state_layout=Slot.of("slots_history_channels"),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(ls.RecurrentKernelSpec(
                variant="causal_conv_prefill", lengths=lengths, dtype=parse_dtype_code(dtype), state_dtype=parse_dtype_code(dtype),
                causal_conv=Slot.of(conv_params), has_initial_state=initial, cache_indices=state_slots,
            )))),
        ),
    ), rlg.pipe_work(
        aiv=float(sum(conv_params.arithmetic(lengths, state_slots))),
        read_aiv=(rows + width + sum(initial) * (width - 1)) * channels * item,
        write_gm=(rows + sum(not view.padding for view in views) * (width - 1)) * channels * item,
    ), implementation="causal_conv1d_arch35_fn")
    gated = _gdn_gating_logical(b, nodes, gates, rows, heads)
    if chunk == GDN_CHUNK32_TOKENS and pcp == 1:
        return _gdn_chunk32_logical(b, nodes, tensors, conv, gated, gates[0], views, keys, heads, dk, dv)
    return _gdn_chunked_logical(b, nodes, tensors, views, conv, gated, rows, keys, heads, dk, dv, chunk, pcp, pcp_rank)


def _gdn_pcp_prefix_logical(
    b: Builder, nodes: list[LogicalOpNode], states: tuple[str, ...], views: Sequence[RequestView],
    heads: int, dk: int, dv: int, chunk: int, pcp: int,
) -> str:
    """Emit PCP prefix update, collectives, and prefix scan with pipe work onto ``nodes``."""
    ctx, lengths = rlg._placement_from_builder(b), tuple(v.q_len for v in views if not v.padding)
    rows, chunks = sum(lengths), sum(ceil(q / chunk) for q in lengths)
    update_node, state_gather, phi_gather, scan_node = build_gdn_pcp_prefix_logical(
        ctx, states=states, lengths=lengths, heads=heads, dk=dk, dv=dv, chunk=chunk, chunks=chunks, pcp=pcp,
    )
    fp32, kt, ks, peers = dtype_bytes("fp32"), _GDN_HUPDATE_K_SLICE, _GDN_HUPDATE_K_SLICES, pcp - 1
    phi_bytes, state_bytes = len(lengths) * heads * dk * dk * fp32, len(lengths) * heads * dk * dv * fp32
    pairs = chunks * heads * (ks * kt) ** 2
    act_flops, fp32_flops = rlg.FLOPS_PER_MAC * pairs * chunk, rlg.FLOPS_PER_MAC * pairs * ks * kt
    work = peers * len(lengths) * heads * dk * dv
    nodes.extend((
        rlg.with_pipe_work(update_node, rlg.pipe_work(
            aic=(("bf16", float(act_flops)), ("fp32", float(fp32_flops))) if chunks else (),
            aiv=float(chunks * heads * (chunk * (rlg.QK_INPUTS + ks * kt) + (rlg.QK_INPUTS * ks * ks + ks) * kt * kt)),
            read_aiv=heads * (chunks * dk * dk * fp32 + rows * (rlg.QK_INPUTS * dk * rlg.BF16_BYTES + fp32)),
            write_gm=phi_bytes + chunks * heads * dk * dk * fp32,
        )),
        rlg.with_pipe_work(state_gather, rlg.pipe_work(hccl=peers * state_bytes)),
        rlg.with_pipe_work(phi_gather, rlg.pipe_work(hccl=peers * phi_bytes)),
        rlg.with_pipe_work(scan_node, rlg.pipe_work(
            aic=(("fp32", float(rlg.FLOPS_PER_MAC * work * dk)),), aiv=float(rlg.QK_INPUTS * work),
            read_aiv=(1 + peers * _GDN_PREFIX_STATE_READS) * state_bytes + peers * phi_bytes,
            write_gm=(1 + peers * _GDN_PREFIX_STATE_WRITES) * state_bytes,
        )),
    ))
    return scan_node.op_id


def _gdn_chunked_logical(
    b: Builder, nodes: list[LogicalOpNode], tensors: LogicalTensorLowering, views: Sequence[RequestView],
    conv: str, gated: str, rows: int, keys: int, heads: int, dk: int, dv: int,
    chunk: int, pcp: int, pcp_rank: int | None,
) -> TensorValue:
    ctx, state_dtype = rlg._placement_from_builder(b), b.plan.recurrent_state_dtype
    state_bytes = heads * dk * dv * dtype_bytes(state_dtype)
    blocks = ceil(heads * dk * dv / rlg.GDN_STATE_BLOCK_ELEMENTS)
    initial = tuple(bool(v.context or v.state_version) and not v.padding for v in views)
    active, state_shape = sum(not v.padding for v in views), (len(views), heads, dv, dk)
    gather = rlg.emit_pipe_node(nodes, _gdn_state_node_logical(
        ctx, "gather_recurrent_state", (conv,), state_shape, family="state_gather",
        dtype=state_dtype, views=views, initial=initial, operation="gather_read",
    ), rlg.pipe_work(read_aiv=sum(initial) * state_bytes + blocks * (len(views) + sum(initial) * dtype_bytes("int32")), write_gm=len(views) * state_bytes))
    norm_elems = rows * rlg.QK_INPUTS * keys * dk
    norm_bytes = norm_elems * dtype_bytes(b.model.activation_dtype)
    normalized = rlg.emit_pipe_node(nodes, rlg._ssa_vector_node(
        ctx, "qk_l2norm", (conv,), (rows, rlg.QK_INPUTS * keys * dk), dtype=b.model.activation_dtype,
        execution=oec.OpExecutionContract(lowering=oec.OpLoweringContract(native_kind=Slot.of(SymbolName("l2norm_fwd")))),
    ), rlg.pipe_work(aiv=float(norm_elems * rlg.GDN_L2_NORM_OPS), read_aiv=norm_bytes, write_gm=norm_bytes))
    first = len(nodes)
    outputs = rlg.append_analytical_prefill_views_logical(
        nodes, prefix=b.prefix, plan=b.plan, model=b.model, stage=ctx.stage, requests=ctx.requests,
        phase=ctx.phase, views=views, normalized=normalized, gated=gated, chunk=chunk, keys=keys,
        heads=heads, dk=dk, dv=dv, gdn_initial_state=gather,
    )
    nodes[first:] = gcb.bind_gdn_chunk_ports_logical(
        nodes[first:], prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=ctx.role, stage=ctx.stage,
        requests=ctx.requests, views=views, normalized=normalized, conv=conv, gated=gated,
        rows=rows, keys=keys, heads=heads, dk=dk, dv=dv, chunk=chunk, state_dtype=state_dtype,
    )
    results, scans = set(outputs), tuple(node for node in nodes[first:] if node.semantic_kind == "recurrent_scan")
    states = tuple(node.op_id for node in scans)
    publish = states
    if pcp > 1:
        end = tuple(node for node in nodes[first:] if node.op_id in results)
        nodes[first:] = [node for node in nodes[first:] if node.op_id not in results]
        prefix = _gdn_pcp_prefix_logical(b, nodes, states, views, heads, dk, dv, GDN_CHUNK64_TOKENS, pcp)
        publish = (prefix,)
        if pcp_rank != 0:
            rerun: dict[str, str] = {}
            for index, scan_node in enumerate(scans):
                op_id = f"{b.prefix}.pcp_gdn_fwd_h_rerun{index}"
                rerun[scan_node.op_id] = rlg.emit_pipe_node(
                    nodes, replace(scan_node, op_id=op_id, data_deps=tuple(dep for dep in scan_node.data_deps if dep != gather) + (prefix,)),
                    implementation="pcp_gdn_fwd_h_rerun",
                )
            end = tuple(replace(node, data_deps=tuple(lookup_or(rerun, dep, dep) for dep in node.data_deps)) for node in end)
        nodes.extend(end)
    elif states:
        wb_ports = rlg._with_input_bindings(
            oc.OpPortContract(materialized=Slot.of(False), primary_output=Slot.of(PortName("ht"))),
            tuple((state, "ht") for state in states),
        )
        publish = (rlg.emit_pipe_node(nodes, rlg._ssa_node(
            ctx, "chunk_state_writeback", states, state_shape, family="tensor_view", dtype=state_dtype, ports=wb_ports,
        ), rlg.pipe_work()),)
    rlg.emit_pipe_node(nodes, _gdn_state_node_logical(
        ctx, "scatter_recurrent_state", publish, state_shape, family="state_scatter",
        dtype=state_dtype, views=views, initial=initial, operation="scatter_publish",
    ), rlg.pipe_work(read_aiv=active * (state_bytes + blocks * dtype_bytes("int32")), write_gm=active * state_bytes))
    values = tuple(tensors.result(op_id, (v.q_len * heads * dv,))
                   for op_id, v in zip(outputs, (v for v in views if v.q_len), strict=True))
    if len(values) == 1:
        return tensors.result(values[0].producer, (rows, heads, dv))
    return tensors.reshape(tensors.concatenate_flat(values, "prefill_output_concatenate"), (rows, heads, dv), name="prefill_output_view")


def _gdn_decode_logical(
    b: Builder, nodes: list[LogicalOpNode], tensors: LogicalTensorLowering, views: Sequence[RequestView],
    deps: str, tokens: int, channels: int, keys: int, heads: int, dk: int, dv: int, tp: int,
    options: GdnDecodeOptions, runtime: Software | None,
) -> str:
    """Declare the decode caller over the physical input and capture buffers in pure SSA."""
    conv_input, gate, gates = _gdn_projections_logical(b, nodes, tensors, deps, tokens, keys, heads, dk, dv, tp, "decode", runtime)
    _, capture_scope = GraphPolicy().select(tuple(views), runtime) if runtime is not None else (None, "none")
    core_tokens = tokens if capture_scope == "full" else sum(view.q_len for view in views)
    scan = _gdn_decode_core_logical(
        b, nodes, tensors, views, deps, core_tokens, channels, keys, heads, dk, dv, options, runtime,
        conv_input, gates,
    )
    return rlg.append_linear_output_logical(
        b, nodes, (scan,), gate.producer, tokens, heads, dv, tp, gate_output=gate.output,
        ports=oc.OpPortContract(tensor_inputs=(rlg._value_geometry(gate, "gate"),)), lowering=_DECODE_CALLER,
    )


def _gdn_decode_core_logical(
    b: Builder, nodes: list[LogicalOpNode], tensors: LogicalTensorLowering, views: Sequence[RequestView],
    deps: str, tokens: int, channels: int, keys: int, heads: int, dk: int, dv: int,
    options: GdnDecodeOptions, runtime: Software | None, conv_input: TensorValue,
    gates: tuple[TensorValue, ...], *, name_prefix: str = "",
) -> str:
    ctx, physical_lengths = rlg._placement_from_builder(b), tuple(v.q_len for v in views)
    physical_rows = sum(physical_lengths)
    if tokens < physical_rows:
        raise ModelingError(f"gdn_decode_capture_rows_below_physical:{tokens}:{physical_rows}")
    extra, zero_slots = tokens - physical_rows, 0
    if extra:
        if not views or any(v.padding for v in views) or len(set(physical_lengths)) != 1 or not physical_lengths[0] or extra % physical_lengths[0]:
            raise ModelingError(f"gdn_decode_capture_requires_exact_uniform_partition:{extra}")
        zero_slots = extra // physical_lengths[0]
    lengths = (*physical_lengths, *((0,) * zero_slots))
    active = tuple(v for v in views if not v.padding and v.q_len > 0)
    active_lengths = tuple(v.q_len for v in active)
    offsets = tuple(o for v, o in zip(views, tuple(accumulate(physical_lengths, initial=0))[:-1], strict=True) if not v.padding and v.q_len > 0)
    rows, item, fp32, key_width, value_width = sum(active_lengths), rlg.BF16_BYTES, dtype_bytes("fp32"), keys * dk, heads * dv
    stride = options.index_stride
    if type(stride) is not int or stride < 1:
        raise ModelingError("gdn_decode_cache_index_row_stride_requires_positive_integer")
    indices = tensors.result(deps, (len(lengths), stride), "int32", output="causal_cache_indices")
    index_column = tensors.contiguous(indices.narrow(1, 0, 1), "state_indices_contiguous", reason="_normalize_causal_cache_indices.contiguous")
    width, width_max = b.plan.conv_kernel, max(active_lengths, default=1)
    history, speculative = width - 1, width_max > 1
    state_write_rows, history_reads = sum(history + q - 1 for q in active_lengths), len(active) * history
    spec_reloads = rows + len(active) * _GDN_CONV_SPEC_RETAINED_ROWS if speculative else 0
    conv_read, conv_write = rows + history_reads + len(active) * width + spec_reloads, rows + (spec_reloads if speculative else state_write_rows)
    slots = tuple(v.state_slot.value if v.state_slot.present else i for i, v in enumerate(views) if not v.padding)
    cache_indices = tuple(Slot.of(-1 if v.padding else v.state_slot.value_or(i)) for i, v in enumerate(views)) + (Slot.of(-1),) * zero_slots
    conv_params = ls.CausalConvParams(
        channels, width, has_bias=False, activation="silu", rolling_update=True,
        state_history_slots=history + width_max - 1, seq_lengths=lengths,
    )
    conv = rlg.emit_pipe_node(nodes, build_gdn_decode_conv_logical(
        ctx, conv_input=conv_input, index_producer=index_column.producer, rows=rows, tokens=tokens,
        channels=channels, width=width, stride=stride, lengths=lengths, slots=slots,
        state_write_bytes=float(state_write_rows * channels * item), conv_state_dtype=b.plan.conv_state_dtype,
        conv_params=conv_params, cache_indices=cache_indices,
        has_initial_state=tuple(bool(v.context or v.state_version) and not v.padding for v in views) + (False,) * zero_slots,
        name_prefix=name_prefix,
    )[0], rlg.pipe_work(
        aiv=float(sum(conv_params.arithmetic(lengths, cache_indices))), read_aiv=conv_read * channels * item,
        write_gm=conv_write * channels * item, hbm_read=(rows + history_reads) * channels * item, hbm_write=conv_write * channels * item,
    ))
    recurrence = options.implementation
    if recurrence not in {"arch35_fp32", "analytical"}:
        raise ModelingError(f"gdn_decode_recurrent_implementation_unknown:{recurrence}")
    native = recurrence == "arch35_fp32" and dk == dv == GDN_HEAD_DIM_K
    recover = speculative and runtime is not None and runtime.recover_ssm
    fused = native or recover or (not name_prefix and dk == dv == GDN_HEAD_DIM_K and gcb.ascend_fused_gdn_decode(runtime))
    gated = "" if fused else _gdn_gating_logical(b, nodes, gates, tokens, heads, options=options, name=name_prefix + "delta_gates", source_boundary="kernel")
    packed = tensors.result(conv, (tokens, channels))
    values = tuple(tensors.reshape(packed.narrow(1, off, c * d), (1, tokens, c, d), name=f"{n}_view")
                   for n, c, d, off in (("q", keys, dk, 0), ("k", keys, dk, key_width), ("v", heads, dv, rlg.QK_INPUTS * key_width)))
    param_ids: tuple[str, ...] = ()
    projections = values
    if fused:
        beta, decay = (tensors.reshape(v, (1, tokens, heads), name="raw_gate_view") for v in gates)
        param_nodes, param_ids = gcb.gdn_decode_parameters_logical(
            prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=ctx.role, stage=ctx.stage, requests=ctx.requests, heads=heads,
        )
        nodes.extend(param_nodes)
        scan_deps = tuple(dict.fromkeys((conv, *(v.producer for v in gates), *param_ids), True))
    else:
        norm_nodes, normalized = gcb.emit_decode_qk_norm_logical(
            prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=ctx.role, stage=ctx.stage, requests=ctx.requests,
            act_dtype=b.model.activation_dtype, values=values[:rlg.QK_INPUTS], rows=rows, keys=keys, dk=dk,
            caller=_DECODE_CALLER, name_prefix=name_prefix,
        )
        nodes.extend(norm_nodes)
        scan_deps = (*normalized, conv, gated)
        projections = (*(tensors.result(pid, (1, tokens, keys, dk)) for pid in normalized), values[-1])
        decay = tensors.result(gated, (1, tokens, heads), "fp32", output="fp32_decay")
        beta = tensors.result(gated, (1, tokens, heads), "bf16", output="bf16_beta")
    state_dtype = b.plan.recurrent_state_dtype
    launch_lengths = tuple(0 if v.padding else v.q_len for v in views) + (0,) * zero_slots
    fla = gcb.fla_recurrent_call(
        runtime, values=projections, beta=beta, decay=decay, tokens=tokens, lengths=launch_lengths,
        slots=slots, heads=heads, state_dtype=state_dtype, recover=recover, spec_decode=speculative, fused_parameters=param_ids,
    )
    state_item = dtype_bytes(state_dtype)
    state_bytes, record_bytes = heads * dk * dv * state_item, heads * gdn_record_head_bytes(dk, dv)
    checkpoint_rows = sum(q for q in active_lengths if not recover or q == 1)
    write = checkpoint_rows * state_bytes + (rows - checkpoint_rows) * record_bytes + rows * value_width * item
    read = len(active) * state_bytes + rows * ((rlg.QK_INPUTS * key_width + value_width) * item + heads * (rlg.QK_INPUTS * item if fused else fp32 + item))
    hbm_read, vector = read, rows * heads * dk * dv * rlg.DECODE_OPS_PER_STATE_ELEMENT
    if native and not recover and not fla.present:
        ak, av = align_up(dk, VECTOR_LANE_ALIGNMENT), align_up(dv, VECTOR_LANE_ALIGNMENT)
        step = state_value_step(ak)
        if not step:
            raise ModelingError("source_recurrent_gdn_state_tile_exceeds_32k_buffer")
        vector = rows * heads * token_vector_ops(ak, av, dv)
        hbm_read += rows * heads * (state_item + item * ceil(dv / step))
    norm_width = heads * dk if fla.present else key_width
    norm_ops = rows * rlg.QK_INPUTS * norm_width * rlg.GDN_L2_NORM_OPS if fused else 0
    gate_ops = sum(ls.gdn_gate_work(rows * heads, "bf16", "bf16", "bf16")) if fused else 0
    vector += norm_ops + gate_ops
    state_views = tuple(
        rlg._value_geometry(v.narrow(1, start, q), role)
        for start, q in zip(offsets, active_lengths, strict=True)
        for role, v in zip(("q", "k", "v", "decay", "beta"), (*values, decay, beta), strict=True)
    )
    recover_params = Slot.of(ls.RecoverSsmParams(
        max_num_seqs=runtime.max_num_seqs if runtime is not None else len(active), record_bytes_per_token=record_bytes,
    )) if recover else EMPTY_SLOT
    base_ports = (
        gcb.gdn_verify_outputs(tokens, rows - checkpoint_rows, heads, dk, dv) if recover
        else gcb.gdn_fla_outputs(fla.value) if fla.present
        else oc.OpPortContract(output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of((tokens, heads, dv)))))
    )
    scan = rlg.emit_pipe_node(nodes, build_gdn_decode_scan_logical(
        ctx, scan_deps=scan_deps, rows=rows, tokens=tokens, keys=keys, heads=heads, dk=dk, dv=dv,
        active=active, active_lengths=active_lengths, lengths=launch_lengths, state_dtype=state_dtype, fla=fla,
        decay_dtype=decay.dtype, recurrence=recurrence, recover=recover, fused=fused,
        norm_ops=norm_ops, gate_ops=gate_ops, recover_params=recover_params,
        ports=replace(base_ports, source_views=state_views), name_prefix=name_prefix,
    )[0], rlg.pipe_work(aiv=float(vector), read_aiv=read, write_gm=write, hbm_read=hbm_read, hbm_write=write))
    if recover:
        rlg.emit_commit_op_in_place_logical(nodes, scan, active, prefix=b.prefix, plan=b.plan, model=b.model, keys=keys, heads=heads, dk=dk, dv=dv)
    return scan
