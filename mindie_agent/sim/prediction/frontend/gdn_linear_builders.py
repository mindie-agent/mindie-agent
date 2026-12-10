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

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
from math import ceil
from typing import TYPE_CHECKING, Literal, Protocol

from mindie_agent.sim.catalog.attention_common import AttentionResult
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, parse_dtype_code
from mindie_agent.sim.ir.domain_types import PortName, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    CausalConvParams,
    GdnParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
    gdn_gate_work,
)
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, OpPortContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpRecurrentContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    RewriteExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, NullToken, Slot
from mindie_agent.sim.prediction.frontend.gdn_call_builders import (
    GDN_VERIFY_KERNEL,
    bind_gdn_chunk_ports,
    emit_decode_qk_norm,
    gdn_decode_parameters,
    gdn_verify_outputs,
)
from mindie_agent.sim.prediction.frontend.recurrent_builders import gdn_record_head_bytes
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    GDN_CHUNK32_TOKENS,
    GDN_CHUNK64_TOKENS,
    GDN_HEAD_DIM_K,
    VECTOR_LANE_ALIGNMENT,
    state_value_step,
    token_vector_ops,
)
from mindie_agent.sim.prediction.operators.recurrent.leaf import recover_ssm_enabled
from mindie_agent.sim.prediction.program.implementation_audit import add_input_ports
from mindie_agent.sim.prediction.projections import (
    gdn_input_projections,
)
from mindie_agent.sim.prediction.structure_groups import declare_group as _declare_group
from mindie_agent.sim.prediction.structure_groups import source_reference as _source_reference
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field, freeze_json
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.operators import PCP_GDN_HUPDATE_RECIPE
from mindie_agent.sim.schema.tensors import TensorValue
from mindie_agent.sim.schema.workload import RequestView

from .recurrent_linear_geometry import (
    BF16_BYTES,
    CONV,
    DECODE_OPS_PER_STATE_ELEMENT,
    FLOPS_PER_MAC,
    GATING,
    GDN_CAUSAL_DECAY_OPS,
    GDN_CHUNK32_AIC_CORES,
    GDN_CHUNK32_INVERSE_OPS,
    GDN_GATE_CUMSUM_OPS,
    GDN_GATING_SOURCE,
    GDN_L2_NORM_OPS,
    GDN_MAX_TASK_GROUP_HEADS,
    GDN_OUTPUT_FUSE_OPS,
    GDN_PREPARE_SCALE_OPS,
    GDN_RECURRENT_RECIPE,
    GDN_STATE_BLOCK_ELEMENTS,
    QK_INPUTS,
    SOURCES,
    SWAP_SEQUENCE_AND_HEAD_AXES,
    _analytical_prefill_views,
    _linear_output,
    _value_geometry,
    emit_commit_op,
)

if TYPE_CHECKING:
    from collections.abc import MutableSequence

    from mindie_agent.sim.prediction.lowering import Builder
    from mindie_agent.sim.prediction.tensors import TensorLowering
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.stack import StackValue


class _GdnTensorLowering(Protocol):
    def result(
        self, producer: str, shape: tuple[int, ...], dtype: str | None = None, *, output: int | str = 0,
    ) -> TensorValue: ...

    def contiguous(
        self, value: TensorValue, name: str, *, reason: str, dtype: str | None = None,
    ) -> TensorValue: ...

    def require(self, value: TensorValue, consumer: str, argument: str, *, name: str) -> TensorValue: ...

    def copy_into(self, value: TensorValue, destination: TensorValue, name: str) -> TensorValue: ...

    def concatenate_flat(self, values: Iterable[TensorValue], name: str) -> TensorValue: ...

    def reshape(self, value: TensorValue, shape: tuple[int, ...], *, name: str) -> TensorValue: ...


class _DeclareGdnGroup(Protocol):
    def __call__(
        self, ops: MutableSequence[OpSpec], /, *, key: str, role: str, family: str,
        members: Sequence[str], entries: Sequence[str], anchor: str,
        view: StackValue | None, implementation: StackValue,
        source: StackValue | None = ..., block: str | None = ...,
        scope_role: str | None = ..., coverage: StackValue | None = ...,
        fusion_status: str | None = ..., fusion_reason: str | None = ...,
        native_fusion_eligible: bool = ...,
    ) -> None: ...


declare_group: _DeclareGdnGroup = _declare_group
source_reference: Callable[[str, str], dict[str, str]] = _source_reference

@dataclass(frozen=True, slots=True)
class GdnDecodeOptions:
    """Runtime options for the shared GDN decode builder."""

    index_stride: int
    implementation: str
    gating_programs: Slot[int] = EMPTY_SLOT


def _gdn_chunk32(
    b: Builder, tensors: TensorLowering, conv: str, gated: str, raw_beta: TensorValue,
    views: Sequence[RequestView], keys: int, heads: int, dk: int, dv: int,
) -> TensorValue:
    """Declare the three Chunk32 calls and the caller's state and layout transfers."""
    lowering: _GdnTensorLowering = tensors
    lengths = tuple(view.q_len for view in views)
    rows = sum(lengths)
    chunk = GDN_CHUNK32_TOKENS
    chunks = sum(ceil(length / chunk) for length in lengths)
    item, fp32 = dtype_bytes("bf16"), dtype_bytes("fp32")
    key_width, value_width = keys * dk, heads * dv
    qkv = lowering.result(conv, (rows, QK_INPUTS * key_width + value_width))
    planes = (("q", keys, dk, 0), ("k", keys, dk, key_width),
              ("v", heads, dv, QK_INPUTS * key_width))
    flat = [lowering.reshape(qkv.narrow(1, offset, count * dim), (rows * count * dim,),
                            name=f"{name}_flat") for name, count, dim, offset in planes]
    packed = lowering.concatenate_flat(flat, "qkv_concatenate")

    state_shape = (len(views), heads, dv, dk)
    state_elements = heads * dv * dk
    state_blocks = ceil(state_elements / GDN_STATE_BLOCK_ELEMENTS)
    initial = tuple(view.context > 0 and not view.padding for view in views)
    active = sum(not view.padding for view in views)
    region_start = len(b.ops)
    gather = b.work(
        "gather_recurrent_state", (conv,), state_shape, family="state_gather", dtype="fp32",
        read=sum(initial) * state_elements * fp32 + state_blocks * (len(views) + sum(initial) * fp32),
        write=len(views) * state_elements * fp32,
        ports=OpPortContract(primary_output=Slot.of(PortName("initial_state"))),
        execution=_gdn_state_execution(views, initial, "gather_read", "fp32"),
    )
    gate = lowering.result(gated, (1, rows, heads), "fp32", output="fp32_decay")
    beta = lowering.reshape(raw_beta, (1, rows, heads), name="raw_beta_view")
    gate_first = lowering.contiguous(gate.permute((0, 2, 1)), "g_head_first", reason="fla_BSN_to_BNS")
    beta_first = lowering.contiguous(beta.permute((0, 2, 1)), "beta_head_first", reason="fla_BSN_to_BNS")
    values = tuple(
        lowering.reshape(packed.narrow(0, rows * offset, rows * count * dim),
                        (1, rows, count, dim), name=f"{name}_view")
        for name, count, dim, offset in planes
    )
    head_first = tuple(
        lowering.contiguous(value.permute(SWAP_SEQUENCE_AND_HEAD_AXES), f"{name}_head_first", reason="fla_BSND_to_BNSD")
        for (name, _, _, _), value in zip(planes, values, strict=True)
    )
    inputs = (*head_first, gate_first, beta_first)
    execution = OpExecutionContract(
        attention=OpAttentionContract(heads=Slot.of(heads), sequence_tokens=lengths),
        lowering=OpLoweringContract(structure_block=Slot.of("attention")),
        recurrent=OpRecurrentContract(
            chunk=Slot.of(chunk), chunks=Slot.of(chunks), dk=Slot.of(dk), dv=Slot.of(dv),
            recurrent_attention_kind=Slot.of("gdn"),
        ),
        kernels=Slot.of(KernelExecutionDeclarations(
            key_heads=Slot.of(keys), lengths=Slot.of(lengths),
            recurrent=Slot.of(RecurrentKernelSpec(
                variant="gdn_prefill_chunk32", lengths=lengths,
                gdn=Slot.of(GdnParams(keys, keys, heads, dk, dv, chunk_size=chunk, bt=chunk)),
                has_initial_state=initial,
            )),
        )),
    )
    roles = ("q", "k", "v", "gate", "beta")
    chunk_pairs = chunks * heads * chunk * chunk
    prepare = b.work(
        "gdn_prepare", tuple(value.producer for value in inputs), (1, heads, rows, dk),
        family="gdn_prepare", recipe="gdn_prepare_arch35_chunk32", dtype="bf16",
        flops=FLOPS_PER_MAC * chunks * chunk * chunk * (key_width + heads * (dk + dv)),
        read=rows * (QK_INPUTS * key_width * item + value_width * item + heads * (fp32 + item)
                     + (key_width + heads * (dk + dv)) * item),
        write=rows * (QK_INPUTS * keys * (dk * item + fp32) + heads * (fp32 + chunk * item)),
        vector=rows * (QK_INPUTS * key_width * GDN_L2_NORM_OPS
                       + heads * (dk + dv) * GDN_PREPARE_SCALE_OPS)
        + chunks * heads * (chunk * GDN_GATE_CUMSUM_OPS
                            + chunk * chunk * GDN_CAUSAL_DECAY_OPS + GDN_CHUNK32_INVERSE_OPS),
        hbm_read=rows * (QK_INPUTS * key_width * item + value_width * item + heads * (fp32 + item)
                         + (key_width + QK_INPUTS * heads * (dk + dv)) * item),
        ports=OpPortContract(
            tensor_inputs=tuple(_value_geometry(value, role) for role, value in zip(roles, inputs, strict=True)),
            source_views=tuple(_value_geometry(value, role)
                               for role, value in zip(roles, (*values, gate, beta), strict=True)),
        ),
        execution=replace(execution, lowering=replace(
            execution.lowering, implementation=Slot.of("gdn_prepare_arch35_chunk32"),
        )),
    )
    b.ops[-1] = replace(b.ops[-1], source_boundary="kernel", padded_shape=(1, heads, chunks * chunk, dk),
                        launch_shape=(1, heads, chunks * chunk, dk))

    gqa = heads // keys
    group = min(GDN_MAX_TASK_GROUP_HEADS, gqa, ceil(len(views) * heads / GDN_CHUNK32_AIC_CORES))
    state_flops, state_ops = execution.kernels.value.recurrent.value.gdn_chunk32_state_work()
    state = b.work(
        "gdn_state", (prepare, gather), state_shape, family="gdn_state",
        recipe="gdn_state_arch35_chunk32", dtype="fp32",
        flops=state_flops, matrix_flops=(("bf16", state_flops),),
        read=len(views) * state_elements * fp32 + rows * (value_width * item + heads * fp32)
        + (rows * (key_width * ceil(gqa / group) + heads * (dk + dv)) + chunks * state_elements) * item,
        write=len(views) * state_elements * fp32 + chunks * state_elements * item + rows * value_width * item,
        vector=state_ops,
        execution=replace(execution, lowering=replace(
            execution.lowering, implementation=Slot.of("gdn_state_arch35_chunk32"),
        )),
    )
    b.ops[-1] = replace(b.ops[-1], source_boundary="kernel")
    group = min(GDN_MAX_TASK_GROUP_HEADS, gqa)
    output = b.work(
        "gdn_output", (prepare, state), (1, rows, heads, dv), family="gdn_output",
        recipe="gdn_output_arch35_chunk32", dtype="bf16",
        flops=FLOPS_PER_MAC * (chunk_pairs * dk + chunks * chunk * state_elements + rows * value_width * chunk),
        read=(QK_INPUTS * key_width * ceil(gqa / group) * rows
              + chunks * state_elements + rows * value_width) * item + rows * heads * fp32,
        write=rows * value_width * item,
        vector=chunk_pairs * GDN_CAUSAL_DECAY_OPS + rows * value_width * GDN_OUTPUT_FUSE_OPS,
        execution=replace(execution, lowering=replace(
            execution.lowering, implementation=Slot.of("gdn_output_arch35_chunk32"),
        )),
    )
    b.ops[-1] = replace(b.ops[-1], source_boundary="kernel", layout="BSND")
    for name, count in (("q_hat", keys), ("k_hat", keys)):
        value = lowering.result(prepare, (1, count, rows, dk), output=name)
        value = lowering.contiguous(value.permute(SWAP_SEQUENCE_AND_HEAD_AXES), f"{name}_export",
                                   reason="fla_requested_normalized_output")
        lowering.copy_into(value, TensorValue("", value.dtype, value.layout, output=f"caller:{name}"),
                          f"{name}_caller_copy")
    for name, shape, dtype in (("q_rstd", (1, keys, rows), "fp32"), ("k_rstd", (1, keys, rows), "fp32"),
                               ("A", (1, heads, rows, chunk), "bf16"),
                               ("g_cumsum", (1, heads, rows), "fp32")):
        value = lowering.result(prepare, shape, dtype, output=name)
        if name == "g_cumsum":
            value = lowering.contiguous(value.permute((0, 2, 1)), "g_cumsum_export",
                                       reason="fla_requested_cumsum_output")
        lowering.copy_into(value, TensorValue("", value.dtype, value.layout, output=f"caller:{name}"),
                          f"{name}_caller_copy")
    b.work(
        "scatter_recurrent_state", (state,), state_shape, family="state_scatter", dtype="fp32",
        read=active * (state_elements + state_blocks) * fp32, write=active * state_elements * fp32,
        ports=OpPortContract(primary_output=Slot.of(PortName("persistent_cache"))),
        execution=_gdn_state_execution(views, initial, "scatter_publish", "fp32"),
    )
    region = b.ops[region_start:]
    ids = {op.op_id for op in region}
    declare_group(
        b.ops, key=b.prefix + ".gdn_chunk", role="gdn_chunk", family="gdn",
        members=tuple(op.op_id for op in region),
        entries=tuple(op.op_id for op in region if any(dep not in ids for dep in op.deps) or not op.deps),
        anchor=output, block="attention",
        view=freeze_json(project_json({"tokens": rows, "heads": heads, "key_heads": keys, "key_width": dk, "value_width": dv,
              "dtype": "bf16", "state_dtype": "fp32", "sequence_tokens": lengths, "chunk": chunk, "pcp": 1})),
        implementation=freeze_json(project_json({"native_kind": "ChunkGatedDeltaRuleFwd",
                        "native_kinds": ("ChunkGatedDeltaRuleFwdPrepare", "ChunkFwdH", "ChunkFwdO"),
                        "selection": "arch35_gdn_prefill_composite",
                        "conditions": {"pcp": 1, "chunk": chunk, "state_dtype": "fp32"}})),
        source=freeze_json(project_json(source_reference(SOURCES[0].relative_path,
                                "AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused"))),
        fusion_status="fused_existing", fusion_reason="arch35_native_gdn_prefill_composite",
        native_fusion_eligible=False,
    )
    return lowering.result(output, (rows, heads, dv))


def _gdn_state_execution(
    views: Sequence[RequestView], initial: tuple[bool, ...],
    operation: Literal["gather_read", "scatter_publish"], dtype: str,
) -> OpExecutionContract:
    return OpExecutionContract(
        recurrent=OpRecurrentContract(
            recurrent_attention_kind=Slot.of("gdn"), state_layout=Slot.of("V,K"),
            operation=Slot.of(op_enums.parse_recurrent_operation(operation)), state_rows=Slot.of(sum(not view.padding for view in views)),
        ),
        kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(RecurrentKernelSpec(
            state_dtype=parse_dtype_code(dtype), cache_indices=tuple(view.state_slot for view in views), has_initial_state=initial,
        )))),
        rewrite=Slot.of(RewriteExecutionDeclaration(state_effect=Slot.of(operation == "scatter_publish"))),
    )


def _gdn_gating(
    b: Builder, inputs: tuple[TensorValue, ...], rows: int, heads: int, *,
    options: GdnDecodeOptions | None = None, name: str = "delta_gates",
) -> str:
    item, fp32 = BF16_BYTES, dtype_bytes("fp32")
    programs = options.gating_programs if options is not None else EMPTY_SLOT
    owners = programs.value_or(1)
    if owners < 1:
        raise ModelingError("gdn_gating_requires_positive_program_count")
    elements = rows * heads
    read = QK_INPUTS * heads * (rows * item + fp32)
    write = elements * (fp32 + item)
    gated = b.work(
        name, tuple({value.producer: None for value in inputs}), (rows, heads),
        family="gdn_gating", recipe=GATING, dtype="bf16",
        read=read, write=write,
        vector=sum(gdn_gate_work(elements, inputs[1].dtype, inputs[0].dtype, "bf16")),
        execution=OpExecutionContract(lowering=replace(
            _DECODE_CALLER if options is not None else OpLoweringContract(),
            source=Slot.of(DeclarationSource(
                GATING, path=str(GDN_GATING_SOURCE["path"]), sha256=str(GDN_GATING_SOURCE["sha256"]),
            )),
            launch_count=programs,
        )),
        ports=OpPortContract(
            tensor_inputs=tuple(_value_geometry(value, role) for value, role in zip(inputs, ("beta", "alpha"), strict=True)),
            outputs=(PortName("fp32_decay"), PortName("bf16_beta")),
        ),
    )
    ports = tuple({"op": value.producer, "output": value.output}
                  for value in inputs if isinstance(value.output, str))
    b.ops[-1] = add_input_ports(b.ops[-1], ports)
    return gated


def _gdn_projections(
    b: Builder, tensors: TensorLowering, deps: str, tokens: int,
    keys: int, heads: int, dk: int, dv: int, tp: int,
    caller: Literal["prefill", "decode", "analytical"],
) -> tuple[TensorValue, TensorValue, tuple[TensorValue, TensorValue]]:
    lowering: _GdnTensorLowering = tensors
    total_keys = b.plan.linear_key_heads or b.plan.linear_heads
    replication = tp // total_keys if tp > total_keys else 1
    key_width, value_width = keys * dk, heads * dv
    channels = QK_INPUTS * key_width + value_width
    projected = QK_INPUTS * key_width // replication + value_width
    conv, gate, (beta, alpha) = gdn_input_projections(
        b, tensors, deps=deps, tokens=tokens, hidden=b.model.hidden_size,
        conv_width=projected, value_width=value_width, heads=heads,
    )
    item = dtype_bytes(b.model.activation_dtype)
    if replication > 1:
        packed = b.communicate(
            "gdn_key_head_replicate", (conv.producer,),
            tokens * QK_INPUTS * key_width * item * (replication - 1) / replication,
            "allgather", "local_tp", shape=(tokens, channels),
            comm_group_size=replication, local_tp_width=replication, local_tp_stride=1,
            steps=replication - 1,
        )
        conv = lowering.result(packed, (tokens, channels))
    if caller != "prefill" and b.plan.gdn_layout == "interleaved":
        widths = (channels, value_width, heads, heads)
        names = ("mixed_qkv", "z", "beta", "alpha")
        elems = tokens * sum(widths)
        split_name = "fused_qkvzba_split_reshape_cat"
        split = b.vector(
            split_name, tuple({value.producer: None for value in (conv, gate, beta, alpha)}),
            elems, 1, family="tensor_copy", shape=Slot.of((tokens, sum(widths))),
            read_bytes_override=Slot.of(elems * item), write_bytes_override=Slot.of(elems * item),
            returns=names,
            execution=OpExecutionContract(
                lowering=replace(_DECODE_CALLER if caller == "decode" else OpLoweringContract(),
                                 native_kind=Slot.of(SymbolName(split_name))),
                kernels=Slot.of(KernelExecutionDeclarations(interleaved_qkvzba=Slot.of(True))),
            ),
            ports=OpPortContract(output_count=Slot.of(len(names)), tensor_outputs=tuple(
                TensorGeometry(PortName(name), dtype=Slot.of(DTypeCode(b.model.activation_dtype)),
                               shape=Slot.of((tokens, width)), storage_bytes=Slot.of(int(tokens * width * item)))
                for name, width in zip(names, widths, strict=True)
            )),
        )
        conv, gate, beta, alpha = (
            lowering.result(split, (tokens, width), output=name)
            for name, width in zip(names, widths, strict=True)
        )
    return conv, gate, (beta, alpha)


def _rows_for_phase(
    b: Builder, tensors: TensorLowering, value: TensorValue, ranges: tuple[tuple[int, int], ...],
    phase: str, role: str,
) -> TensorValue:
    lowering: _GdnTensorLowering = tensors
    if all(left + size == right for (left, size), (right, _) in pairwise(ranges)):
        return value.narrow(0, ranges[0][0], sum(size for _, size in ranges))
    rows = sum(size for _, size in ranges)
    shape = (rows, *value.layout.shape[1:])
    size = rows * (value.layout.elements // value.layout.shape[0]) * dtype_bytes(value.dtype)
    copy = b.work(
        f"{phase}_{role}_gather", (value.producer,), shape, family="tensor_copy",
        dtype=value.dtype, read=size, write=size,
        ports=OpPortContract(source_views=tuple(
            _value_geometry(value.narrow(0, start, count), role) for start, count in ranges
        )),
        execution=OpExecutionContract(lowering=OpLoweringContract(tensor_copy_kind=Slot.of("gather"))),
    )
    if isinstance(value.output, str):
        b.ops[-1] = add_input_ports(b.ops[-1], ({"op": value.producer, "output": value.output},))
    return lowering.result(copy, shape, value.dtype)


def _gdn_prefill(
    b: Builder, tensors: TensorLowering, views: Sequence[RequestView],
    deps: str, tokens: int, channels: int, keys: int, heads: int, dk: int, dv: int,
    tp: int, runtime: Software, *, chunk: int, pcp: int, pcp_rank: int | None,
    decode_options: GdnDecodeOptions,
) -> AttentionResult:
    lowering: _GdnTensorLowering = tensors
    value_width = heads * dv
    conv, z, gates = _gdn_projections(b, tensors, deps, tokens, keys, heads, dk, dv, tp, "prefill")
    zero = b.work("core_output_zero", (deps,), (tokens, heads, dv), vector=tokens * value_width,
                  write=tokens * value_width * BF16_BYTES, family="tensor_fill", dtype="bf16")
    destination = lowering.result(zero, (tokens, heads, dv))
    row_offsets = tuple(accumulate((view.q_len for view in views), initial=0))[:-1]
    offsets = tuple(zip(views, row_offsets, strict=True))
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
        branch_conv = _rows_for_phase(b, tensors, conv, ranges, phase, "conv") if ranges else conv.narrow(0, 0, 0)
        branch_gates = tuple(_rows_for_phase(b, tensors, value, ranges, phase, role) if ranges else value.narrow(0, 0, 0)
                             for role, value in zip(("beta", "alpha"), gates, strict=True))
        if phase == "prefill":
            output = _gdn_prefill_core(
                b, tensors, branch, branch_conv, branch_gates, channels, keys, heads, dk, dv,
                runtime, chunk=chunk, pcp=pcp, pcp_rank=pcp_rank,
            )
            if output is None:
                continue
            if isinstance(output, str):
                prefix_deps = (output,)
                continue
        else:
            scan = _gdn_decode_core(
                b, tensors, branch, deps, branch_rows, channels, keys, heads, dk, dv, decode_options,
                runtime, branch_conv, branch_gates, name_prefix="mixed_decode_",
            )
            output = lowering.result(scan, (branch_rows, heads, dv))
        if all(left + size == right for (left, size), (right, _) in pairwise(ranges)):
            name = "core_output_copy" if len(part) == len(views) else f"{phase}_core_output_copy"
            copied.append(lowering.copy_into(output, destination.narrow(0, ranges[0][0], branch_rows), name).producer)
        else:
            packed_offsets = tuple(accumulate((count for _, count in ranges), initial=0))[:-1]
            for index, ((start, count), packed) in enumerate(zip(ranges, packed_offsets, strict=True)):
                copied.append(lowering.copy_into(
                    output.narrow(0, packed, count), destination.narrow(0, start, count),
                    f"{phase}_core_output_copy{index}",
                ).producer)
    gate = lowering.reshape(z, (tokens * heads, dv), name="output_gate_reshape")
    gate = lowering.require(gate, "linear_output_norm_gate", "gate", name="output_gate_contiguous")
    output_deps = tuple(copied) or (zero,)
    # A mixed iteration must complete both branches' state writes before
    # publishing the joined output. The decode scan already supplies its own output.
    mixed = len({view.phase for view in views}) > 1
    state_writes = tuple(op.op_id for op in b.ops if op.family == "state_scatter") if mixed else ()
    ports = OpPortContract(control_edges=Slot.of(tuple(ControlEdgeRecord(NodeId(op)) for op in state_writes))
                           if state_writes else EMPTY_SLOT)
    return _linear_output(b, (*output_deps, *prefix_deps, *state_writes), gate.producer, tokens, heads, dv, tp,
                          ports=ports)


def _gdn_prefill_core(
    b: Builder, tensors: TensorLowering, views: Sequence[RequestView], conv_view: TensorValue,
    gate_views: tuple[TensorValue, ...], channels: int, keys: int, heads: int, dk: int, dv: int,
    runtime: Software, *, chunk: int, pcp: int, pcp_rank: int | None,
) -> TensorValue | str | None:
    lowering: _GdnTensorLowering = tensors
    rows = sum(view.q_len for view in views)
    dtype, item = "bf16", BF16_BYTES
    if not rows:
        if pcp > 1:
            return _gdn_pcp_prefix(b, (conv_view.producer,), views, heads, dk, dv, chunk, pcp)
        return None
    gates = tuple(lowering.contiguous(value, f"{name}_contiguous", reason="gdn_split_ba.contiguous")
                  for name, value in zip(("beta", "alpha"), gate_views, strict=True))
    conv_input = lowering.contiguous(conv_view, "convolution_input_contiguous",
                                    reason="causal_conv1d_fn.contiguous")
    width = b.plan.conv_kernel
    lengths = tuple(view.q_len for view in views)
    initial = tuple(view.context > 0 and not view.padding for view in views)
    # The simulator's synthetic first slot is a request ordinal. The varlen
    # caller reserves zero as its null block and needs an absent cache index.
    state_slots = tuple(view.state_slot if view.state_slot.value_or(0) else EMPTY_SLOT for view in views)
    draft_value = declared_field(runtime.metadata, "draft_proposal_tokens").value_or(0)
    if draft_value is None or draft_value is NullToken.NULL:
        draft_value = 0
    if not isinstance(draft_value, (str, int)):
        raise ModelingError("operator_code_expected:draft_proposal_tokens")
    draft = int(draft_value or 0)
    conv_deps: tuple[str, ...] = (conv_input.producer,)
    if pcp > 1:
        tail = b.communicate(
            "pcp_conv_tail_gather", conv_deps,
            (pcp - 1) * len(views) * (width - 1) * channels * item, "allgather", "pcp",
            shape=(pcp, len(views), width - 1, channels), dtype=dtype,
        )
        conv_deps = (*conv_deps, tail)
    conv_params = CausalConvParams(
        channels, width, "varlen", has_bias=False, activation="silu",
        state_history_slots=width - 1 + draft, null_block_id=Slot.of(0), seq_lengths=lengths,
    )
    conv = b.work(
        "short_convolution", conv_deps, (rows, channels), family="causal_conv1d_fn",
        dtype=dtype, recipe="causal_conv1d_arch35_fn",
        vector=sum(conv_params.arithmetic(lengths, state_slots)),
        read=(rows + width + sum(initial) * (width - 1)) * channels * item,
        write=(rows + sum(not view.padding for view in views) * (width - 1)) * channels * item,
        execution=OpExecutionContract(
            recurrent=OpRecurrentContract(kernel_width=Slot.of(width), state_history_slots=Slot.of(width - 1 + draft),
                                          state_layout=Slot.of("slots_history_channels")),
            kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(RecurrentKernelSpec(
                variant="causal_conv_prefill", lengths=lengths,
                dtype=parse_dtype_code(dtype), state_dtype=parse_dtype_code(dtype),
                causal_conv=Slot.of(conv_params),
                has_initial_state=initial, cache_indices=state_slots,
            )))),
        ),
    )
    b.ops[-1] = replace(b.ops[-1], source_boundary="kernel", layout="TN",
                        notes=("source-selected arch35 runMode=0 varlen FN",))
    gated = _gdn_gating(b, gates, rows, heads)
    if chunk == GDN_CHUNK32_TOKENS and pcp == 1:
        return _gdn_chunk32(b, tensors, conv, gated, gates[0], views, keys, heads, dk, dv)
    return _gdn_chunked(b, tensors, views, conv, gated, rows, keys, heads, dk, dv, chunk, pcp, pcp_rank)


_GDN_HUPDATE_K_SLICE = 64
_GDN_HUPDATE_K_SLICES = 2
_GDN_PREFIX_STATE_READS = 6
_GDN_PREFIX_STATE_WRITES = 4


def _gdn_pcp_prefix(
    b: Builder, states: tuple[str, ...], views: Sequence[RequestView],
    heads: int, dk: int, dv: int, chunk: int, pcp: int,
) -> str:
    lengths = tuple(view.q_len for view in views if not view.padding)
    rows, chunks = sum(lengths), sum(ceil(q / chunk) for q in lengths)
    fp32 = dtype_bytes("fp32")
    phi_bytes = len(lengths) * heads * dk * dk * fp32
    state_bytes = len(lengths) * heads * dk * dv * fp32
    kt = _GDN_HUPDATE_K_SLICE
    ks = _GDN_HUPDATE_K_SLICES
    pairs = chunks * heads * (ks * kt) ** 2
    act_flops = FLOPS_PER_MAC * pairs * chunk
    fp32_flops = FLOPS_PER_MAC * pairs * ks * kt
    update = b.work(
        PCP_GDN_HUPDATE_RECIPE, states, (len(lengths), heads, dk, dk), dtype="fp32", family="recurrent_scan",
        flops=act_flops + fp32_flops,
        matrix_flops=(("bf16", act_flops), ("fp32", fp32_flops)) if chunks else (),
        vector=chunks * heads * (chunk * (QK_INPUTS + ks * kt) + (QK_INPUTS * ks * ks + ks) * kt * kt),
        read=heads * (chunks * dk * dk * fp32 + rows * (QK_INPUTS * dk * BF16_BYTES + fp32)),
        write=phi_bytes + chunks * heads * dk * dk * fp32,
        execution=_gdn_prefix_execution(heads, dk, dv, lengths, chunk, chunks),
    )
    b.ops[-1] = replace(b.ops[-1], source_boundary="kernel", sharding=OpShardingContract(
        pcp=Slot.of(pcp), idle_pcp_hupdate=Slot.of(not chunks),
    ))
    peers = pcp - 1
    state = b.communicate("pcp_gdn_state_gather", states, peers * state_bytes, "allgather", "pcp",
                          dtype="fp32", shape=(pcp, len(lengths), heads, dk, dv))
    phi = b.communicate("pcp_gdn_hupdate_gather", (update,), peers * phi_bytes, "allgather", "pcp",
                        dtype="fp32", shape=(pcp, len(lengths), heads, dk, dk))
    work = peers * len(lengths) * heads * dk * dv
    return b.work(
        "pcp_gdn_prefix_scan", (state, phi), (peers, len(lengths), heads, dk, dv),
        flops=FLOPS_PER_MAC * work * dk, vector=QK_INPUTS * work,
        read=(1 + peers * _GDN_PREFIX_STATE_READS) * state_bytes + peers * phi_bytes,
        write=(1 + peers * _GDN_PREFIX_STATE_WRITES) * state_bytes,
        family="recurrent_scan", dtype="fp32",
        execution=_gdn_prefix_execution(heads, dk, dv, lengths, chunk, chunks),
    )


def _gdn_prefix_execution(
    heads: int, dk: int, dv: int, lengths: tuple[int, ...], chunk: int, chunks: int,
) -> OpExecutionContract:
    return OpExecutionContract(
        attention=OpAttentionContract(heads=Slot.of(heads), sequence_tokens=lengths),
        recurrent=OpRecurrentContract(recurrent_attention_kind=Slot.of("gdn"), dk=Slot.of(dk), dv=Slot.of(dv),
                                      chunk=Slot.of(chunk), chunks=Slot.of(chunks)),
    )


def _gdn_chunked(
    b: Builder, tensors: TensorLowering, views: Sequence[RequestView], conv: str, gated: str,
    rows: int, keys: int, heads: int, dk: int, dv: int, chunk: int, pcp: int, pcp_rank: int | None,
) -> TensorValue:
    lowering: _GdnTensorLowering = tensors
    state_dtype = b.plan.recurrent_state_dtype
    state_bytes = heads * dk * dv * dtype_bytes(state_dtype)
    blocks = ceil(heads * dk * dv / GDN_STATE_BLOCK_ELEMENTS)
    initial = tuple(bool(view.context or view.state_version) and not view.padding for view in views)
    padding = tuple(i for i, view in enumerate(views) if view.padding)
    state_shape = (len(views), heads, dv, dk)
    gather = b.work(
        "gather_recurrent_state", (conv,), state_shape, family="state_gather", dtype=state_dtype,
        read=sum(initial) * state_bytes + blocks * (len(views) + sum(initial) * dtype_bytes("int32")),
        write=len(views) * state_bytes,
        execution=_gdn_state_execution(views, initial, "gather_read", state_dtype),
    )
    normalized = b.vector("qk_l2norm", (conv,), rows * QK_INPUTS * keys * dk, GDN_L2_NORM_OPS,
                          shape=Slot.of((rows, QK_INPUTS * keys * dk)))
    first = len(b.ops)
    outputs = _analytical_prefill_views(b, views, normalized, gated, chunk, keys, heads, dk, dv,
                                        gdn_initial_state=gather)
    bind_gdn_chunk_ports(b, first, views, normalized, conv, gated, rows, keys, heads, dk, dv, chunk, state_dtype)
    results = set(outputs)
    scans = tuple(op for op in b.ops[first:] if op.recipe == "chunk_fwd_h")
    states = tuple(op.op_id for op in scans)
    publish = states
    if pcp > 1:
        end = tuple(op for op in b.ops[first:] if op.op_id in results)
        b.ops[first:] = [op for op in b.ops[first:] if op.op_id not in results]
        prefix = _gdn_pcp_prefix(b, states, views, heads, dk, dv, GDN_CHUNK64_TOKENS, pcp)
        publish = (prefix,)
        if pcp_rank != 0:
            rerun = {}
            for index, op in enumerate(scans):
                op_id = f"{b.prefix}.pcp_gdn_fwd_h_rerun{index}"
                b.add(replace(op, op_id=op_id, deps=tuple(dep for dep in op.deps if dep != gather) + (prefix,),
                              recipe="pcp_gdn_fwd_h_rerun"))
                rerun[op.op_id] = op_id
            end = tuple(replace(op, deps=tuple(rerun.get(dep, dep) for dep in op.deps)) for op in end)
        b.ops.extend(end)
    elif states:
        # Each request writes its final state into a disjoint row of the
        # caller's packed writeback tensor.
        writeback = b.work(
            "chunk_state_writeback", states, state_shape, family="tensor_view", dtype=state_dtype,
            ports=OpPortContract(materialized=Slot.of(False), primary_output=Slot.of(PortName("ht"))),
        )
        b.ops[-1] = add_input_ports(b.ops[-1], tuple({"op": state, "output": "ht"} for state in states))
        publish = (writeback,)
    active = len(views) - len(padding)
    b.work(
        "scatter_recurrent_state", publish, state_shape, family="state_scatter", dtype=state_dtype,
        read=active * (state_bytes + blocks * dtype_bytes("int32")), write=active * state_bytes,
        execution=_gdn_state_execution(views, initial, "scatter_publish", state_dtype),
    )
    values = tuple(lowering.result(op_id, (view.q_len * heads * dv,))
                   for op_id, view in zip(outputs, (v for v in views if v.q_len), strict=True))
    if len(values) == 1:
        return lowering.result(values[0].producer, (rows, heads, dv))
    packed = lowering.concatenate_flat(values, "prefill_output_concatenate")
    return lowering.reshape(packed, (rows, heads, dv), name="prefill_output_view")


def _gdn_decode(
    b: Builder, tensors: TensorLowering, views: Sequence[RequestView], deps: str, tokens: int,
    channels: int, keys: int, heads: int, dk: int, dv: int, tp: int, options: GdnDecodeOptions,
    runtime: Software | None, *, analytical_recipe: str = "decode_recurrent_scan",
) -> AttentionResult:
    """Declare the decode caller over the physical input and capture buffers."""
    conv_input, gate, gates = _gdn_projections(b, tensors, deps, tokens, keys, heads, dk, dv, tp, "decode")
    _, capture_scope = GraphPolicy().select(tuple(views), runtime) if runtime is not None else (None, "none")
    core_tokens = tokens if capture_scope == "full" else sum(view.q_len for view in views)
    scan = _gdn_decode_core(
        b, tensors, views, deps, core_tokens, channels, keys, heads, dk, dv, options, runtime,
        conv_input, gates, analytical_recipe=analytical_recipe,
    )
    return _linear_output(
        b, (scan,), gate.producer, tokens, heads, dv, tp, gate_output=gate.output,
        ports=OpPortContract(tensor_inputs=(_value_geometry(gate, "gate"),)), lowering=_DECODE_CALLER,
    )


_GDN_CONV_SPEC_RETAINED_ROWS = 2


_DECODE_CALLER = OpLoweringContract(invocation_class=Slot.of("vector"), caller=Slot.of("ascend_gdn_decode"))


def _gdn_decode_core(
    b: Builder, tensors: TensorLowering, views: Sequence[RequestView], deps: str, tokens: int,
    channels: int, keys: int, heads: int, dk: int, dv: int, options: GdnDecodeOptions,
    runtime: Software | None, conv_input: TensorValue, gates: tuple[TensorValue, ...],
    *, name_prefix: str = "", analytical_recipe: str = "decode_recurrent_scan",
) -> str:
    lowering: _GdnTensorLowering = tensors
    physical_lengths = tuple(view.q_len for view in views)
    physical_rows = sum(physical_lengths)
    if tokens < physical_rows:
        raise ModelingError(f"gdn_decode_capture_rows_below_physical:{tokens}:{physical_rows}")
    extra = tokens - physical_rows
    zero_slots = 0
    if extra:
        if (not views or any(view.padding for view in views)
                or len(set(physical_lengths)) != 1
                or not physical_lengths[0] or extra % physical_lengths[0]):
            raise ModelingError(f"gdn_decode_capture_requires_exact_uniform_partition:{extra}")
        zero_slots = extra // physical_lengths[0]
    lengths = (*physical_lengths, *((0,) * zero_slots))
    active = tuple(view for view in views if not view.padding and view.q_len > 0)
    active_lengths = tuple(view.q_len for view in active)
    row_offsets = tuple(accumulate(physical_lengths, initial=0))[:-1]
    offsets = tuple(offset for view, offset in zip(views, row_offsets, strict=True)
                    if not view.padding and view.q_len > 0)
    rows = sum(active_lengths)
    item, fp32 = BF16_BYTES, dtype_bytes("fp32")
    key_width, value_width = keys * dk, heads * dv
    stride = options.index_stride
    if type(stride) is not int or stride < 1:
        raise ModelingError("gdn_decode_cache_index_row_stride_requires_positive_integer")
    indices = lowering.result(deps, (len(lengths), stride), "int32", output="causal_cache_indices")
    index_column = lowering.contiguous(indices.narrow(1, 0, 1), "state_indices_contiguous",
                                      reason="_normalize_causal_cache_indices.contiguous")
    width = b.plan.conv_kernel
    history = width - 1
    width_max = max(active_lengths, default=1)
    speculative = width_max > 1
    state_write_rows = sum(history + q - 1 for q in active_lengths)
    history_reads = len(active) * history
    spec_reloads = rows + len(active) * _GDN_CONV_SPEC_RETAINED_ROWS if speculative else 0
    conv_read = rows + history_reads + len(active) * width + spec_reloads
    conv_write = rows + (spec_reloads if speculative else state_write_rows)
    slots = tuple(view.state_slot.value if view.state_slot.present else index
                  for index, view in enumerate(views) if not view.padding)
    cache = tuple(
        -1 if view.padding else view.state_slot.value_or(index)
        for index, view in enumerate(views)
    ) + (-1,) * zero_slots
    cache_indices = tuple(Slot.of(slot) for slot in cache)
    conv_params = CausalConvParams(
        channels, width, has_bias=False, activation="silu", rolling_update=True,
        state_history_slots=history + width_max - 1, seq_lengths=lengths,
    )
    conv = b.work(
        name_prefix + "short_convolution", tuple({key: None for key in (conv_input.producer, index_column.producer)}), (rows, channels),
        family="short_convolution", dtype="bf16", recipe=CONV,
        read=conv_read * channels * item, write=conv_write * channels * item,
        hbm_read=(rows + history_reads) * channels * item,
        vector=sum(conv_params.arithmetic(lengths, cache_indices)),
        execution=OpExecutionContract(
            lowering=_DECODE_CALLER,
            attention=OpAttentionContract(
                sequence_tokens=lengths, physical_query_rows=Slot.of(tokens), query_rows=Slot.of(rows),
                cache_index_row_stride=Slot.of(stride), cache_index_dtype=Slot.of(DTypeCode.INT32),
            ),
            recurrent=OpRecurrentContract(
                kernel_width=Slot.of(width), state_layout=Slot.of("slots_history_channels"),
                state_contract=Slot.of("conv_history_slots_history_channels"), state_slots=slots,
                state_write_bytes=Slot.of(float(state_write_rows * channels * item)),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(RecurrentKernelSpec(
                variant="causal_conv_update", lengths=lengths, state_dtype=parse_dtype_code(b.plan.conv_state_dtype),
                causal_conv=Slot.of(conv_params),
                cache_indices=cache_indices,
                has_initial_state=tuple(bool(v.context or v.state_version) and not v.padding
                                        for v in views) + (False,) * zero_slots,
            )))),
        ),
    )
    b.ops[-1] = replace(b.ops[-1], source_boundary="kernel", padded_shape=(tokens, channels))
    if isinstance(conv_input.output, str):
        b.ops[-1] = add_input_ports(b.ops[-1], ({"op": conv_input.producer, "output": conv_input.output},))
    recurrence = options.implementation
    if recurrence not in {"arch35_fp32", "analytical"}:
        raise ModelingError(f"gdn_decode_recurrent_implementation_unknown:{recurrence}")
    native = recurrence == "arch35_fp32" and dk == dv == GDN_HEAD_DIM_K
    recover = speculative and runtime is not None and recover_ssm_enabled(runtime.metadata, declared=runtime.recover_ssm)
    fused = native or recover
    gated = ""
    if not fused:
        gated = _gdn_gating(b, gates, tokens, heads, options=options, name=name_prefix + "delta_gates")
        b.ops[-1] = replace(b.ops[-1], source_boundary="kernel")
    packed = lowering.result(conv, (tokens, channels))
    values = tuple(
        lowering.reshape(packed.narrow(1, offset, count * dim), (1, tokens, count, dim), name=f"{name}_view")
        for name, count, dim, offset in (("q", keys, dk, 0), ("k", keys, dk, key_width),
                                         ("v", heads, dv, QK_INPUTS * key_width))
    )
    if fused:
        beta, decay = (lowering.reshape(value, (1, tokens, heads), name="raw_gate_view") for value in gates)
        scan_deps = tuple(dict.fromkeys((conv, *(value.producer for value in gates), *gdn_decode_parameters(b, heads)), True))
    else:
        normalized = emit_decode_qk_norm(b, values[:QK_INPUTS], rows, keys, dk, _DECODE_CALLER, name_prefix)
        scan_deps = (*normalized, conv, gated)
        decay = lowering.result(gated, (1, tokens, heads), "fp32", output="fp32_decay")
        beta = lowering.result(gated, (1, tokens, heads), "bf16", output="bf16_beta")
    state_dtype = b.plan.recurrent_state_dtype
    state_item = dtype_bytes(state_dtype)
    state_bytes = heads * dk * dv * state_item
    record_bytes = heads * gdn_record_head_bytes(dk, dv)
    checkpoint_rows = sum(q for q in active_lengths if not recover or q == 1)
    write = checkpoint_rows * state_bytes + (rows - checkpoint_rows) * record_bytes + rows * value_width * item
    read = len(active) * state_bytes + rows * ((QK_INPUTS * key_width + value_width) * item
                                               + heads * (QK_INPUTS * item if fused else fp32 + item))
    hbm_read = read
    vector = rows * heads * dk * dv * DECODE_OPS_PER_STATE_ELEMENT
    if native and not recover:
        ak, av = align_up(dk, VECTOR_LANE_ALIGNMENT), align_up(dv, VECTOR_LANE_ALIGNMENT)
        step = state_value_step(ak)
        if not step:
            raise ModelingError("source_recurrent_gdn_state_tile_exceeds_32k_buffer")
        vector = rows * heads * token_vector_ops(ak, av, dv)
        hbm_read += rows * heads * (state_item + item * ceil(dv / step))
    norm_ops = rows * QK_INPUTS * key_width * GDN_L2_NORM_OPS if fused else 0
    gate_ops = sum(gdn_gate_work(rows * heads, "bf16", "bf16", "bf16")) if fused else 0
    vector += norm_ops + gate_ops
    state_views = tuple(
        _value_geometry(value.narrow(1, start, q), role)
        for start, q in zip(offsets, active_lengths, strict=True)
        for role, value in zip(("q", "k", "v", "decay", "beta"), (*values, decay, beta), strict=True)
    )
    recover_params = Slot.of(RecoverSsmParams(
        max_num_seqs=runtime.max_num_seqs if runtime is not None else len(active),
        record_bytes_per_token=record_bytes,
    )) if recover else EMPTY_SLOT
    ports = gdn_verify_outputs(tokens, rows - checkpoint_rows, heads, dk, dv) if recover else (
        OpPortContract(output_shape=Slot.of((tokens, heads, dv))))
    scan = b.work(
        name_prefix + "decode_recurrent_scan", scan_deps,
        (rows, heads, dk, dv), family="recurrent_vector", dtype="bf16",
        recipe=GDN_VERIFY_KERNEL if recover else GDN_RECURRENT_RECIPE if native else analytical_recipe,
        read=read, hbm_read=hbm_read, write=write, vector=vector,
        ports=replace(ports, source_views=state_views),
        execution=OpExecutionContract(
            lowering=replace(_DECODE_CALLER, structure_block=Slot.of("attention"),
                             implementation=Slot.of(recurrence),
                             native_kind=Slot.of(SymbolName(GDN_VERIFY_KERNEL)) if recover else EMPTY_SLOT),
            attention=OpAttentionContract(heads=Slot.of(heads), sequence_tokens=active_lengths,
                                          physical_query_rows=Slot.of(tokens), query_rows=Slot.of(rows)),
            recurrent=OpRecurrentContract(
                recurrent_attention_kind=Slot.of("gdn"), dk=Slot.of(dk), dv=Slot.of(dv),
                recover_ssm=Slot.of(recover),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(
                key_heads=Slot.of(keys), packed_gdn_decode_inputs=Slot.of(True), lengths=Slot.of(active_lengths),
                sequence_lengths=Slot.of(lengths),
                recurrent=Slot.of(RecurrentKernelSpec(
                    variant="recover_ssm_verify" if recover else "gdn_decode", lengths=active_lengths,
                    state_dtype=parse_dtype_code(state_dtype),
                    gdn=Slot.of(GdnParams(keys, keys, heads, dk, dv, gate_dtype=decay.dtype)),
                    fused_qk_l2norm_ops=norm_ops, fused_gdn_gate_ops=gate_ops,
                    recover_ssm=recover_params, cache_indices=tuple(view.state_slot for view in active),
                    has_initial_state=tuple(bool(view.context or view.state_version) for view in active),
                )),
            )),
        ),
    )
    if fused:
        b.ops[-1] = replace(b.ops[-1], source_boundary="kernel")
    if recover:
        emit_commit_op(b, scan, active, keys, heads, dk, dv)
    return scan
