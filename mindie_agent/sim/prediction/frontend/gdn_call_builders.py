# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declare standalone GDN calls and their caller-visible tensor boundaries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeAlias

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName, parse_stack_revision
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import CausalConvParams, GdnParams, RecurrentKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
    OpRecurrentContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, NullToken, Slot
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    GDN_CHUNK32_HEAD_DIM_V,
    GDN_CHUNK64_GQA_RATIOS,
    GDN_CHUNK64_TOKENS,
    GDN_HEAD_DIM_K,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaBridgePhase
from mindie_agent.sim.schema.abi import AbiQueryKey
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

from .recurrent_linear_geometry import (
    GDN_L2_NORM_OPS,
    RecurrentSsaContext,
    _ssa_node,
    _ssa_phase,
    _ssa_vector_node,
    _tensor_layout,
    _value_geometry,
    _with_input_bindings,
    pipe_work,
    with_pipe_work,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.workload import RequestView

    _LedgerValue: TypeAlias = (
        JsonValue | None | Mapping[str, "_LedgerValue"] | Sequence["_LedgerValue"]
    )

GATING_RECIPE = "fused_gdn_gating_fp32_call"
GATING_SOURCE = DeclarationSource(
    name="fused_gdn_gating",
    path="data/observations/sources/gdn-image-c3d00a196905/fused_gdn_gating.py.txt",
    sha256="5587bf3440e64eda125899f5de2d1ab609061e2b5336f847af101ada51d81058",
)
GATING_KERNEL_LINES = (14, 56)
GATING_WRAPPER_LINES = (59, 101)
GATING_ELEMENT_OPS = 13
GDN_VERIFY_KERNEL = "_gdn_recoverssm_verify_kernel"
GATING_INPUTS = 2
GATING_OUTPUTS = 2
GATING_SOFTPLUS_THRESHOLD = 20.0
MIN_CU_SEQLENS_ENTRIES = 2
CONV_WIDTHS = frozenset({2, 3, 4})
CONV_CHANNEL_ALIGNMENT = 16
CONV_OPS_PER_TAP = 2
SILU_OPS_PER_ELEMENT = 5
QK_PLANES = 2
PREFILL_OPS_PER_STATE_ELEMENT = 4
MAX_INT32 = (1 << 31) - 1
QK_SCALE_EXPONENT = -0.5
CHUNK_INDEX_FIELDS = 2
TRIANGULAR_DIAGONAL_TILE = 16
CONV_WRAPPER_SOURCE_LINES = (1018, 1078)
SCAN_WRAPPER_SOURCE_LINES = (1472, 1516)
WRAPPER_SOURCE = MappingProxyType({
    "archive": "data/observations/sources/gdn-prefill-image-c3d00a196905/sources.tar.gz",
    "member": "ops/ascendc/_stable.py",
    "sha256": "d6be8820bb54e0177cf92e396099011402f97066b0974a2f1a8a90187f08aae0",
})
_CHUNK_STAGE_GROUP_SIZE: Final = 5
_CHUNK_PRODUCTS_NATIVE_KINDS = frozenset({
    SymbolName("chunk_scaled_dot_kkt_fwd_kernel"),
    SymbolName("chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra"),
})
_WY_TRANSFORM_NATIVE_KIND = SymbolName("recompute_w_u_fwd_kernel")
_CONV_PREFILL_RECIPE = "causal_conv1d_arch35_fn"
_SCAN_PREFILL_RECIPE = "gdn_prefill_fla_chunk64_external_qk_kv"

_CallReportValue: TypeAlias = (
    "NullToken | bool | int | float | str | None | tuple[_CallReportValue, ...] | _CallReportArray | _CallReportObject"
)


def ascend_fused_gdn_decode(runtime: Software | None) -> bool:
    """Return True when the Ascend stack activates fused GDN decode recurrence."""
    if runtime is None or runtime.stack_impl in {"raw_eager", "raw-eager"}:
        return False
    report_slot = runtime.stack_context.feature_track_report
    if not report_slot.present:
        return False
    report = report_slot.value
    if report.explicit_excluded.present and "recurrent_decode_native_kernels" in report.explicit_excluded.value:
        return False
    return any(entry.mechanism_id == "recurrent_decode_native_kernels" for entry in report.active_mechanisms)


def ascend_fused_gdn_prepare(runtime: Software | None) -> bool:
    """Return True when Ascend nightly activates ``fused_gdn_prepare_kernel`` on A3/A5."""
    if runtime is None or runtime.stack_impl in {"raw_eager", "raw-eager"}:
        return False
    if not runtime.stack_version or parse_stack_revision(runtime.stack_version) != StackReleasePin.ASCEND_NIGHTLY:
        return False
    return runtime.stack_context.target_arch in {"A3", "A5"}


def gdn_ssa_phase(phase: str) -> tuple[LogicalRole, SsaBridgePhase]:
    return _ssa_phase(phase)


def gdn_verify_outputs(tokens: int, rows: int, heads: int, dk: int, dv: int) -> OpPortContract:
    out_shape = (tokens, heads, dv)
    return OpPortContract(
        primary_output=Slot.of(PortName("out")),
        output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(out_shape))),
        tensor_outputs=(
            _gdn_chunk_tensor("out", DTypeCode.BF16, out_shape),
            _gdn_chunk_tensor("replay", DTypeCode.FP32, (rows, heads, dk + dv + 1)),
        ),
    )


def gdn_fla_outputs(call: NativeCallDeclaration) -> OpPortContract:
    """Declare ``out`` and mutable in-place ``state`` Ref outputs for ``RecurrentGatedDeltaRuleV2``."""
    out = call.outputs[0]
    state = next((port for port in call.inputs if port.port == PortName("state")), None)
    if state is None:
        raise ModelingError("gdn_fla_outputs_missing_state_input")
    return OpPortContract(
        primary_output=Slot.of(out.port),
        output_layout=Slot.of(TensorLayoutDeclaration(shape=out.shape)),
        tensor_outputs=(out, state),
    )


def gdn_state_abi_evidence(query: AbiQueryKey, call: Slot[RecurrentKernelSpec]) -> AbiQueryKey:
    """Use the sealed FP32 launch as evidence for the source-declared BF16 state specialization."""
    if (not call.present or not call.value.gdn.present or call.value.state_dtype != "bf16"
            or call.value.variant not in {"recover_ssm_verify", "recover_ssm_commit"}):
        return query
    return replace(
        query,
        operands=tuple(replace(port, dtype="fp32") if port.role == "state" else port for port in query.operands),
        outputs=tuple(replace(port, dtype="fp32") if port.role == "state_out" else port for port in query.outputs),
    )


def emit_gdn_projection_split_logical(
    *, prefix: str, layer_idx: int, role: LogicalRole, stage: int, requests: tuple[str, ...],
    gdn_layout: str, act_dtype: str, conv: TensorValue, gate: TensorValue, beta: TensorValue, alpha: TensorValue,
    tokens: int, channels: int, value_width: int, heads: int,
    caller: str, decode_caller: OpLoweringContract, runtime: Software | None = None,
) -> tuple[tuple[LogicalOpNode, ...], tuple[TensorValue, TensorValue, TensorValue, TensorValue]]:
    """Emit interleaved QKVZBA split or nightly ``fused_gdn_prepare_kernel`` as pure SSA nodes."""
    interleaved = gdn_layout == "interleaved"
    prepare = (
        # a28bbccfd attention/gdn.py:565-574. Single-row packed views
        # are already contiguous and bypass the fused copy.
        tokens > 1 and gdn_layout == "standard" and channels > 0 and value_width > 0
        and act_dtype in {"bf16", "fp16", "fp32"}
        and ascend_fused_gdn_prepare(runtime)
    )
    if not (prepare or (interleaved and caller != "prefill")):
        return (), (conv, gate, beta, alpha)
    widths = (channels, value_width, heads, heads)
    names = ("mixed_qkv", "z", "beta", "alpha")
    act_dt = DTypeCode(act_dtype)
    item = dtype_bytes(act_dtype)
    split_name = "fused_qkvzba_split_reshape_cat" if interleaved else "fused_gdn_prepare"
    native_symbol = split_name if interleaved else "fused_gdn_prepare_kernel"
    base_lowering = decode_caller if caller == "decode" else OpLoweringContract()
    place = RecurrentSsaContext(prefix, layer_idx, role, role, stage, requests)
    elems = tokens * sum(widths)
    size = elems * item
    node = with_pipe_work(
        _ssa_vector_node(
            place, split_name, tuple({value.producer: None for value in (conv, gate, beta, alpha)}),
            (tokens, sum(widths)), family="tensor_copy", dtype=act_dt,
            returns=names, source_boundary="kernel" if prepare else "",
            execution=OpExecutionContract(
                lowering=replace(base_lowering, native_kind=Slot.of(SymbolName(native_symbol))),
                kernels=Slot.of(KernelExecutionDeclarations(interleaved_qkvzba=Slot.of(True))) if interleaved else EMPTY_SLOT,
            ),
            ports=OpPortContract(output_count=Slot.of(len(names)), tensor_outputs=tuple(
                TensorGeometry(PortName(name), dtype=Slot.of(act_dt),
                               shape=Slot.of((tokens, width)), storage_bytes=Slot.of(int(tokens * width * item)))
                for name, width in zip(names, widths, strict=True)
            )),
        ),
        pipe_work(aiv=float(elems), read_aiv=size, write_gm=size),
    )
    split = node.op_id
    return (node,), (
        TensorValue(split, act_dt, TensorLayout.contiguous((tokens, channels)), output="mixed_qkv"),
        TensorValue(split, act_dt, TensorLayout.contiguous((tokens, value_width)), output="z"),
        TensorValue(split, act_dt, TensorLayout.contiguous((tokens, heads)), output="beta"),
        TensorValue(split, act_dt, TensorLayout.contiguous((tokens, heads)), output="alpha"),
    )


def emit_decode_qk_norm_logical(
    *, prefix: str, layer_idx: int, role: LogicalRole, stage: int, requests: tuple[str, ...],
    act_dtype: str, values: tuple[TensorValue, ...], rows: int, keys: int, dk: int,
    caller: OpLoweringContract, name_prefix: str,
) -> tuple[tuple[LogicalOpNode, ...], tuple[str, ...]]:
    """Emit decode Q/K L2 normalization as pure SSA nodes."""
    place = RecurrentSsaContext(prefix, layer_idx, role, role, stage, requests)
    elems = rows * keys * dk
    size = elems * dtype_bytes(act_dtype)
    work = pipe_work(aiv=float(elems * GDN_L2_NORM_OPS), read_aiv=size, write_gm=size)
    nodes: list[LogicalOpNode] = []
    for name, value in zip(("q", "k"), values, strict=True):
        node = with_pipe_work(
            _ssa_vector_node(
                place, f"{name_prefix}decode_{name}_l2norm", (value.producer,),
                (1, rows, keys, dk), dtype=act_dtype,
                ports=OpPortContract(source_layout=Slot.of(_tensor_layout(value.layout))),
                execution=OpExecutionContract(lowering=replace(caller, native_kind=Slot.of(SymbolName("l2norm_fwd")))),
            ),
            work, implementation=f"decode_{name}_l2norm",
        )
        nodes.append(node)
    return tuple(nodes), tuple(node.op_id for node in nodes)


def fla_recurrent_call(
    runtime: Software | None, *, values: tuple[TensorValue, ...], beta: TensorValue, decay: TensorValue,
    tokens: int, lengths: tuple[int, ...], slots: tuple[int, ...], heads: int, state_dtype: str,
    recover: bool, spec_decode: bool, fused_parameters: tuple[str, ...],
) -> Slot[NativeCallDeclaration]:
    """Project the pinned FLA wheel's mutable state, metadata and strided QKV views."""
    if (runtime is None or runtime.stack_impl in {"raw_eager", "raw-eager"} or recover
            or not runtime.stack_version or parse_stack_revision(runtime.stack_version) not in {
                StackReleasePin.ASCEND_V0340RC1, StackReleasePin.ASCEND_NIGHTLY, StackReleasePin.ASCEND_QWEN4_PREVIEW,
            } or any(v.layout.shape[-1] != GDN_HEAD_DIM_K or v.dtype != DTypeCode.BF16 for v in values)):
        return EMPTY_SLOT

    def squeezed(value: TensorValue, name: str) -> TensorGeometry:
        geo = _value_geometry(value, name)
        source = geo.layout.value
        shape = Slot.of(value.layout.shape[1:])
        storage_elements = (
            Slot.of(prod(source.storage_shape.value))
            if source.storage_shape.present else source.storage_elements
        )
        return replace(
            geo,
            shape=shape,
            layout=Slot.of(replace(
                source, shape=shape, strides=source.strides[1:], storage_elements=storage_elements,
            )),
        )

    # The ABI uses the materialized state span, not a token-by-head state copy.
    state_span = max(tokens, max(slots, default=-1) + 1)
    state = _gdn_chunk_tensor("state", DTypeCode(state_dtype), (state_span, heads, GDN_HEAD_DIM_K, GDN_HEAD_DIM_K))
    batch = len(lengths)
    lengths_port = _gdn_chunk_tensor("actual_seq_lengths", DTypeCode.INT32, (batch + 1,))
    indices = _gdn_chunk_tensor("ssm_state_indices", DTypeCode.INT32, (tokens,))
    accepted = (_gdn_chunk_tensor("num_accepted_tokens", DTypeCode.INT32, (batch,)),) if spec_decode else ()
    weights = tuple(
        replace(_gdn_chunk_tensor(role, DTypeCode.FP32, (heads,)), producer=Slot.of(NodeId(pid)))
        for role, pid in zip(("A_log", "dt_bias") if fused_parameters else (), fused_parameters, strict=True)
    )
    projections = tuple(squeezed(v, n) for v, n in zip(values, ("query", "key", "value"), strict=True))
    return Slot.of(NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.RecurrentGatedDeltaRuleV2), implementation=Slot.of("ascend_gdn_decode"),
        batch=Slot.of(batch), query_rows=Slot.of(tokens),
        inputs=(*projections, squeezed(beta, "beta"), state, lengths_port, indices,
                squeezed(decay, "g"), *accepted, *weights),
        outputs=(_gdn_chunk_tensor("out", DTypeCode.BF16, (tokens, heads, GDN_HEAD_DIM_K)),),
    ))


def gdn_decode_parameters_logical(
    *, prefix: str, layer_idx: int, role: LogicalRole, stage: int, requests: tuple[str, ...], heads: int,
) -> tuple[tuple[LogicalOpNode, ...], tuple[str, ...]]:
    """Emit resident GDN decode parameter views as pure SSA nodes."""
    place = RecurrentSsaContext(prefix, layer_idx, role, role, stage, requests)
    zero_work = pipe_work()
    nodes = tuple(
        with_pipe_work(_ssa_node(
            place, name, (), (heads,), family="view", dtype=DTypeCode.FP32,
            ports=OpPortContract(
                primary_output=Slot.of(PortName(name)),
                materialization=Slot.of("view"),
                source_input=Slot.of(PortName("model_parameter")),
                materialized=Slot.of(True),
            ),
        ), zero_work)
        for name in ("gdn_A_log", "gdn_dt_bias")
    )
    return nodes, tuple(node.op_id for node in nodes)


@dataclass(frozen=True, slots=True)
class _CallReportField:
    name: str
    value: _CallReportValue


@dataclass(frozen=True, slots=True)
class _CallReportObject:
    fields: tuple[_CallReportField, ...]


@dataclass(frozen=True, slots=True)
class _CallReportArray:
    values: tuple[_CallReportValue, ...]


def _report_value(value: _LedgerValue) -> _CallReportValue:
    match value:
        case Mapping():
            return _CallReportObject(tuple(_CallReportField(k, _report_value(v)) for k, v in value.items()))
        case list():
            return _CallReportArray(tuple(map(_report_value, value)))
        case None | NullToken() | bool() | int() | float() | str():
            return value
        case _:
            return tuple(map(_report_value, value))


def _ledger_value(value: _CallReportValue) -> _LedgerValue:
    match value:
        case _CallReportObject(fields):
            return {f.name: _ledger_value(f.value) for f in fields}
        case _CallReportArray(values):
            return list(map(_ledger_value, values))
        case tuple():
            return tuple(map(_ledger_value, value))
        case _:
            return value


@dataclass(frozen=True, slots=True)
class GDNLogicalCall:
    nodes: tuple[LogicalOpNode, ...]
    ledger_fields: tuple[_CallReportField, ...]
    limitations: tuple[str, ...]
    phase: SsaBridgePhase = "prefill"

    @classmethod
    def from_report(
        cls, nodes: tuple[LogicalOpNode, ...], ledger: Mapping[str, _LedgerValue],
        limitations: tuple[str, ...], *, phase: SsaBridgePhase = "prefill",
    ) -> GDNLogicalCall:
        return cls(nodes, tuple(_CallReportField(k, _report_value(v)) for k, v in ledger.items()), limitations, phase)

    @property
    def ledger(self) -> dict[str, _LedgerValue]:
        return {f.name: _ledger_value(f.value) for f in self.ledger_fields}


@dataclass(frozen=True, slots=True)
class GDNCall:
    ops: tuple[LogicalOpNode, ...]
    ledger_fields: tuple[_CallReportField, ...]
    limitations: tuple[str, ...]

    @classmethod
    def from_report(
        cls, ops: tuple[LogicalOpNode, ...], ledger: Mapping[str, _LedgerValue], limitations: tuple[str, ...],
    ) -> GDNCall:
        return cls(ops, tuple(_CallReportField(k, _report_value(v)) for k, v in ledger.items()), limitations)

    @property
    def ledger(self) -> dict[str, _LedgerValue]:
        return {f.name: _ledger_value(f.value) for f in self.ledger_fields}


def _positive(params: Mapping[str, JsonValue], name: str) -> int:
    value = params.get(name)
    if type(value) is not int or value < 1:
        raise ModelingError(f"gdn_call_requires_positive_integer:{name}")
    return value


def _partition(params: Mapping[str, JsonValue], role: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    raw_lengths = params.get("lengths")
    raw_starts = params.get("cu_seqlens", params.get("query_start_loc"))
    starts: tuple[int, ...] = ()
    if raw_starts not in (None, NullToken.NULL):
        if not isinstance(raw_starts, (list, tuple)) or len(raw_starts) < MIN_CU_SEQLENS_ENTRIES:
            raise ModelingError(f"gdn_{role}_cu_seqlens_must_be_nonempty_sequence")
        if any(type(value) is not int for value in raw_starts):
            raise ModelingError(f"gdn_{role}_cu_seqlens_must_be_integers")
        starts = tuple(value for value in raw_starts if type(value) is int)
        if starts[0] != 0 or any(left > right for left, right in pairwise(starts)):
            raise ModelingError(f"gdn_{role}_cu_seqlens_must_be_monotonic_from_zero")
    if raw_lengths not in (None, NullToken.NULL):
        if not isinstance(raw_lengths, (list, tuple)) or not raw_lengths:
            raise ModelingError(f"gdn_{role}_lengths_must_be_nonempty_sequence")
        if any(type(value) is not int or value < 0 for value in raw_lengths):
            raise ModelingError(f"gdn_{role}_lengths_must_be_nonnegative_ints")
        lengths = tuple(value for value in raw_lengths if type(value) is int)
        if starts and starts != tuple(accumulate(lengths, initial=0)):
            raise ModelingError(f"gdn_{role}_lengths_cu_seqlens_mismatch")
    elif starts:
        lengths = tuple(right - left for left, right in pairwise(starts))
    else:
        lengths = (_positive(params, "tokens"),) * _positive(params, "batch")
    if params.get("batch") not in (None, NullToken.NULL) and params["batch"] != len(lengths):
        raise ModelingError(f"gdn_{role}_partition_batch_mismatch")
    starts = tuple(accumulate(lengths, initial=0))
    if starts[-1] <= 0:
        raise ModelingError(f"gdn_{role}_partition_total_must_be_positive")
    return lengths, starts


def _gating_logical(params: Mapping[str, JsonValue]) -> GDNLogicalCall:
    rows, heads = _positive(params, "rows"), _positive(params, "heads")
    dtypes = ("a_dtype", "b_dtype", "a_log_dtype", "dt_bias_dtype")
    if any(lookup_or(params, name, "fp32") != "fp32" for name in dtypes):
        raise ModelingError("gdn_gating_call_requires_fp32_arguments")
    if lookup_or(params, "layout", "contiguous") != "contiguous":
        raise ModelingError("gdn_gating_call_requires_contiguous_arguments")
    if (lookup_or(params, "beta", 1.0) != 1.0
            or lookup_or(params, "threshold", GATING_SOFTPLUS_THRESHOLD) != GATING_SOFTPLUS_THRESHOLD):
        raise ModelingError("gdn_gating_call_requires_default_softplus_arguments")
    phase = lookup_or(params, "phase", "prefill")
    if not isinstance(phase, str):
        raise ModelingError("gdn_gating_call_phase_requires_text")
    role, bridge_phase = gdn_ssa_phase(phase)
    shape = (rows, heads)
    builder = LogicalGraphBuilder(layer_idx=0, role=role, stage=0, requests=())
    alpha_val = builder.input("alpha", shape, DTypeCode.FP32)
    beta_val = builder.input("beta", shape, DTypeCode.FP32)
    builder.recurrent(
        alpha_val, kind="gdn_gating", output_dtype=Slot.of(DTypeCode.FP32),
        output_ports=(PortName("g"), PortName("beta")),
        extra_inputs=((PortName("alpha"), alpha_val), (PortName("beta"), beta_val)),
        name="gating",
    )
    (raw_node,) = builder.emit_logical_nodes()
    gate_inputs = tuple(g for g in raw_node.ports.tensor_inputs if g.port.value in {"alpha", "beta"})
    node = replace(
        raw_node,
        ports=replace(raw_node.ports, outputs=(PortName("g"), PortName("beta")), tensor_inputs=gate_inputs),
        execution=OpExecutionContract(lowering=OpLoweringContract(source=Slot.of(GATING_SOURCE))),
    )
    ledger: dict[str, _LedgerValue] = {
        "call": "triton_fused_gdn_gating",
        "arguments": {"rows": rows, "heads": heads, **dict.fromkeys(dtypes, "fp32"),
                      "layout": "contiguous", "beta": 1.0, "threshold": GATING_SOFTPLUS_THRESHOLD},
        "device_kernels": [{"op_id": node.op_id, "component": "fused_gdn_gating_kernel",
                            "source": {
                                "path": GATING_SOURCE.path, "sha256": GATING_SOURCE.sha256,
                                "kernel_lines": list(GATING_KERNEL_LINES),
                                "wrapper_lines": list(GATING_WRAPPER_LINES),
                            }}],
        "outputs": {name: {"shape": [1, rows, heads], "dtype": "fp32"} for name in ("g", "beta")},
        "boundary": "device_work_of_complete_call",
    }
    return GDNLogicalCall.from_report(
        (node,), ledger, ("Host allocation, dispatch and event gaps are outside this call.",), phase=bridge_phase,
    )


def _conv_prefill_logical(params: Mapping[str, JsonValue]) -> GDNLogicalCall:
    lengths, starts = _partition(params, "conv_call")
    batch, tokens = len(lengths), starts[-1]
    dim, width = _positive(params, "conv_width"), _positive(params, "kernel")
    if dim % CONV_CHANNEL_ALIGNMENT or width not in CONV_WIDTHS or tokens > MAX_INT32:
        raise ModelingError("gdn_conv_call_geometry_outside_source_domain")
    if params.get("input_dtype") != "bf16":
        raise ModelingError("gdn_conv_call_requires_bf16_arguments")
    if lookup_or(params, "layout", "contiguous") != "contiguous":
        raise ModelingError("gdn_conv_call_requires_contiguous_arguments")
    bias = lookup_or(params, "bias", False)
    if not isinstance(bias, bool):
        raise ModelingError("gdn_conv_call_bias_must_be_bool")
    if lookup_or(params, "activation", "silu") != "silu":
        raise ModelingError("gdn_conv_call_requires_silu_activation")
    if lookup_or(params, "initial_state", False) is not False:
        raise ModelingError("gdn_conv_call_requires_no_initial_state")
    raw_indices = params.get("cache_indices")
    indices: tuple[int, ...] | None
    if raw_indices in (None, NullToken.NULL):
        indices = None if "cache_indices" in params else tuple(range(1, batch + 1))
    elif (not isinstance(raw_indices, (list, tuple)) or len(raw_indices) != batch
          or any(type(index) is not int or index < 0 for index in raw_indices)):
        raise ModelingError("gdn_conv_call_cache_indices_must_be_nonnegative_and_match_batch")
    else:
        indices = tuple(index for index in raw_indices if type(index) is int)
    rows = params.get("state_rows")
    if rows in (None, NullToken.NULL):
        rows = params.get("state_cache_rows")
        if rows == "batch+1":
            rows = batch + 1
    if rows not in (None, NullToken.NULL) and (type(rows) is not int or rows <= max(indices or (), default=0)):
        raise ModelingError("gdn_conv_call_state_rows_below_cache_index")
    history = width - 1
    kernel = RecurrentKernelSpec(
        variant="causal_conv_prefill", lengths=lengths, state_dtype=DTypeCode.BF16,
        has_initial_state=(False,) * batch,
        cache_indices=tuple(Slot.of(index) for index in indices) if indices is not None else (),
        causal_conv=Slot.of(CausalConvParams(
            channels=dim, kernel_width=width, mode="varlen", has_bias=bias,
            state_history_slots=history, state_rows=rows if type(rows) is int else 0,
            null_block_id=Slot.of(0), seq_lengths=lengths,
        )),
    )
    builder = LogicalGraphBuilder(layer_idx=0, role="prefill", stage=0, requests=())
    x_val = builder.input("x", (tokens, dim), DTypeCode.BF16)
    builder.recurrent(
        x_val, kind="conv1d", recurrent_spec=Slot.of(kernel),
        output_dtype=Slot.of(DTypeCode.BF16), name="convolution",
    )
    (raw_node,) = builder.emit_logical_nodes()
    node = replace(
        raw_node,
        execution=OpExecutionContract(
            recurrent=OpRecurrentContract(
                kernel_width=Slot.of(width), state_history_slots=Slot.of(history),
                state_rows=Slot.of(rows) if type(rows) is int else EMPTY_SLOT,
            ),
            fusion=OpFusionContract(fusion_role=Slot.of("causal_conv1d")),
            kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(kernel))),
        ),
    )
    ledger: dict[str, _LedgerValue] = {
        "call": "fla_npu.ops.ascendc.causal_conv1d_fn",
        "arguments": {
            "fusion_role": "causal_conv1d", "lengths": lengths, "channels": dim,
            "width": width, "mode": "varlen", "activation": "silu", "has_bias": bias,
            "has_initial_state": (False,) * batch, "state_history_slots": history,
            "state_dtype": "bf16", "null_block_id": 0, "pad_slot_id": -1,
            "query_start_loc": list(starts), "dim": dim, "dtype": "bf16",
            "bias": bias, "cache_indices": indices, "metadata_placement": "device",
            **({"state_rows": rows} if type(rows) is int else {}),
        },
        "wrapper_source": {**WRAPPER_SOURCE, "lines": list(CONV_WRAPPER_SOURCE_LINES)},
        "device_kernels": [{"op_id": node.op_id, "component": "CausalConv1d FN runMode=0",
                            "source_revision": "a4a795857868729fbdbb0118c1e06c8655a7b31b"}],
        "outputs": {"out": {"shape": [tokens, dim], "dtype": "bf16"},
                    "state": {"shape": [rows, history, dim], "dtype": "bf16",
                              "mutation": "selected cache rows receive final history"}},
        "boundary": "device_work_of_complete_call",
    }
    return GDNLogicalCall.from_report((node,), ledger, (
        "The logical work estimate counts tensor reads, outputs, and state history writes.",
        "Host adapter, allocation and event work is outside this call.",
    ), phase="prefill")


def _scan_prefill_logical(params: Mapping[str, JsonValue]) -> GDNLogicalCall:
    lengths, starts = _partition(params, "scan_prefill")
    batch, tokens = len(lengths), starts[-1]
    heads, keys = _positive(params, "v_heads"), _positive(params, "k_heads")
    dk, dv = _positive(params, "k_dim"), _positive(params, "v_dim")
    chunk = _positive(params, "chunk")
    if (chunk, dk, dv) != (GDN_CHUNK64_TOKENS, GDN_HEAD_DIM_K, GDN_CHUNK32_HEAD_DIM_V):
        raise ModelingError("gdn_scan_prefill_requires_chunk64_k128_v128")
    if heads % keys or heads // keys not in GDN_CHUNK64_GQA_RATIOS:
        raise ModelingError("gdn_scan_prefill_requires_integral_qk_v_head_grouping")
    scale: float = dk ** QK_SCALE_EXPONENT
    selected = (
        ("phase", "prefill"), ("scale", scale),
        ("chunk_size", chunk), ("a_log", NullToken.NULL), ("dt_bias", NullToken.NULL),
        ("input_dtype", "bf16"), ("gate_dtype", "fp32"), ("beta_dtype", "bf16"),
        ("state_dtype", "fp32"), ("layout", "BSND"),
        ("use_exp2", True), ("use_qk_l2norm_in_kernel", True),
        ("allow_neg_eigval", False), ("disable_recompute", True),
        ("state_v_first", True), ("output_final_state", True),
        ("use_gate_in_kernel", False), ("use_beta_sigmoid_in_kernel", False),
        ("return_intermediate_states", False), ("initial_state", True),
    )
    parameters: Mapping[str, JsonValue | None] = params
    for name, expected in selected:
        value = lookup_or(parameters, name, expected)
        if value is None and expected is NullToken.NULL:
            continue
        if value != expected or (isinstance(expected, bool) and value is not expected):
            raise ModelingError(f"gdn_scan_prefill_argument_not_selected:{name}")
    chunks = sum((length + chunk - 1) // chunk for length in lengths)
    kernel = RecurrentKernelSpec(
        variant="gdn_prefill_chunk64", lengths=lengths,
        gdn=Slot.of(GdnParams(keys, keys, heads, dk, dv, chunk_size=chunk)),
    )
    builder = LogicalGraphBuilder(layer_idx=0, role="prefill", stage=0, requests=())
    q_val = builder.input("q", (tokens, keys, dk), DTypeCode.BF16)
    builder.recurrent(
        q_val, kind="recurrent_scan", recurrent_spec=Slot.of(kernel),
        output_dtype=Slot.of(DTypeCode.BF16), name="gdn_scan_prefill",
    )
    (raw_node,) = builder.emit_logical_nodes()
    node = replace(
        raw_node,
        execution=OpExecutionContract(
            recurrent=OpRecurrentContract(
                recurrent_attention_kind=Slot.of("gdn"), chunk=Slot.of(chunk),
                chunks=Slot.of(chunks), dk=Slot.of(dk), dv=Slot.of(dv),
            ),
            fusion=OpFusionContract(fusion_role=Slot.of("gdn")),
            kernels=Slot.of(KernelExecutionDeclarations(
                recurrent=Slot.of(kernel), packed_gdn_prefill_inputs=Slot.of(True),
            )),
        ),
    )
    chunk_indices = [
        value
        for sequence, length in enumerate(lengths)
        for local in range((length + chunk - 1) // chunk)
        for value in (sequence, local)
    ]
    initial: dict[str, _LedgerValue] = {"shape": [batch, heads, dv, dk], "dtype": "fp32", "layout": "V,K"}
    inputs: dict[str, _LedgerValue] = {
        "q": {"shape": [1, tokens, keys, dk], "dtype": "bf16", "layout": "BSND"},
        "k": {"shape": [1, tokens, keys, dk], "dtype": "bf16", "layout": "BSND"},
        "v": {"shape": [1, tokens, heads, dv], "dtype": "bf16", "layout": "BSND"},
        "g": {"shape": [1, tokens, heads], "dtype": "fp32", "layout": "BSN"},
        "beta": {"shape": [1, tokens, heads], "dtype": "bf16", "layout": "BSN"},
        "initial_state": initial,
    }
    ledger: dict[str, _LedgerValue] = {
        "call": "fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd",
        "arguments": {
            **{name: value for name, value in selected if value is not NullToken.NULL},
            "lengths": list(lengths), "batch": batch, "tokens": tokens,
            "chunks": chunks, "cu_seqlens": starts,
            "chunk_indices": {"count": chunks, "entries_per_chunk": CHUNK_INDEX_FIELDS,
                              "values": chunk_indices, "shape": [len(chunk_indices)]},
        },
        "wrapper_source": {**WRAPPER_SOURCE, "lines": list(SCAN_WRAPPER_SOURCE_LINES)},
        "inputs": inputs,
        "outputs": {"o": {"shape": [1, tokens, heads, dv], "dtype": "bf16", "layout": "BSND"},
                    "final_state": initial},
        "exports": {
            "q_hat": inputs["q"], "k_hat": inputs["k"],
            "q_rstd": {"shape": [1, keys, tokens], "dtype": "fp32", "layout": "BNS"},
            "k_rstd": {"shape": [1, keys, tokens], "dtype": "fp32", "layout": "BNS"},
            "A": {"shape": [1, heads, tokens, chunk], "dtype": "bf16", "layout": "BNSC"},
            "g_cumsum": inputs["g"],
        },
        "boundary": "device_work_of_complete_call",
    }
    return GDNLogicalCall.from_report((node,), ledger, (
        "The logical estimate covers the chunk recurrence and declared exports.",
        "Serving projections, gating, convolution and input allocation are outside this call.",
    ), phase="prefill")


def make_call_logical(role: str, params: Mapping[str, JsonValue]) -> GDNLogicalCall:
    """Build the pure SSA logical operator and argument ledger for a supported call."""
    match role:
        case "gating":
            return _gating_logical(params)
        case "conv_prefill":
            return _conv_prefill_logical(params)
        case "scan_prefill":
            return _scan_prefill_logical(params)
        case _:
            raise ModelingError(f"gdn_call_branch_not_implemented:{role}")


def _gdn_chunk_view_logical(
    place: RecurrentSsaContext, name: str, value: TensorValue, role: str, *, scratch: bool = False,
) -> LogicalOpNode:
    """Publish a packed slice or intermediate as a pure SSA LogicalOpNode."""
    geometry = _value_geometry(value, role)
    if scratch:
        geometry = replace(geometry, producer=EMPTY_SLOT, producer_port=EMPTY_SLOT)
    else:
        geometry = replace(geometry, storage_bytes=Slot.of(0))
    ports = _with_input_bindings(
        OpPortContract(
            materialized=Slot.of(scratch),
            alias_of=EMPTY_SLOT if scratch else Slot.of(NodeId(value.producer)),
            tensor_outputs=(geometry,), primary_output=Slot.of(geometry.port),
        ),
        ((value.producer, str(value.output)),),
    )
    execution = (
        OpExecutionContract(lowering=OpLoweringContract(launch_count=Slot.of(0)))
        if scratch else OpExecutionContract()
    )
    return with_pipe_work(
        _ssa_node(
            place, name, (value.producer,), value.layout.shape,
            family="tensor_fill" if scratch else "tensor_view", dtype=value.dtype,
            ports=ports, execution=execution,
        ),
        pipe_work(),
    )


def _gdn_chunk_outputs_logical(
    node: LogicalOpNode, outputs: tuple[TensorGeometry, ...], *, deps: tuple[str, ...] | None = None,
) -> LogicalOpNode:
    return replace(
        node,
        data_deps=node.data_deps if deps is None else deps,
        ports=replace(node.ports, tensor_outputs=outputs, primary_output=Slot.of(outputs[0].port)),
    )


def _gdn_chunk_tensor(role: str, dtype: DTypeCode, shape: tuple[int, ...]) -> TensorGeometry:
    return TensorGeometry(PortName(role), dtype=Slot.of(dtype), shape=Slot.of(shape))


def bind_gdn_chunk_ports_logical(
    stages: Sequence[LogicalOpNode], *, prefix: str, layer_idx: int, role: LogicalRole,
    stage: int, requests: tuple[str, ...], views: Sequence[RequestView],
    normalized: str, conv: str, gated: str, rows: int, keys: int, heads: int,
    dk: int, dv: int, chunk: int, state_dtype: str,
) -> tuple[LogicalOpNode, ...]:
    """Bind GDN chunk stages to packed K/V views and gate outputs in pure SSA (0 `.recipe`)."""
    active = tuple((index, view.q_len) for index, view in enumerate(views) if view.q_len)
    if len(stages) != len(active) * _CHUNK_STAGE_GROUP_SIZE:
        raise ModelingError("gdn_chunk_stage_sequence_invalid")
    place = RecurrentSsaContext(prefix, layer_idx, role, role, stage, requests)
    key_width = keys * dk
    k = TensorValue(normalized, DTypeCode.BF16, TensorLayout.contiguous((rows, QK_PLANES * key_width)))
    v = TensorValue(conv, DTypeCode.BF16, TensorLayout.contiguous((rows, QK_PLANES * key_width + heads * dv)))
    gate_layout = TensorLayout.contiguous((1, rows, heads))
    beta = TensorValue(gated, DTypeCode.BF16, gate_layout, "bf16_beta")
    decay = TensorValue(gated, DTypeCode.FP32, gate_layout, "fp32_decay")
    emitted: list[LogicalOpNode] = []
    offset = 0
    for pos, (index, count) in enumerate(active):
        base = pos * _CHUNK_STAGE_GROUP_SIZE
        product, solve, wy, scan, out = stages[base : base + _CHUNK_STAGE_GROUP_SIZE]
        if (
            product.semantic_kind != "recurrent_local"
            or not product.execution.lowering.native_kind.present
            or product.execution.lowering.native_kind.value not in _CHUNK_PRODUCTS_NATIVE_KINDS
            or solve.semantic_kind != "triangular_solve"
            or wy.semantic_kind != "recurrent_local"
            or wy.execution.lowering.native_kind != Slot.of(_WY_TRANSFORM_NATIVE_KIND)
            or scan.semantic_kind != "recurrent_scan"
            or out.semantic_kind != "recurrent_output"
        ):
            raise ModelingError(f"gdn_chunk_stage_contract_mismatch:{index}")
        key = _gdn_chunk_view_logical(place, f"chunk_k_view{index}", k.narrow(0, offset, count).narrow(1, key_width, key_width), "k")
        value = _gdn_chunk_view_logical(place, f"chunk_v_view{index}", v.narrow(0, offset, count).narrow(1, QK_PLANES * key_width, heads * dv), "v")
        beta_view = _gdn_chunk_view_logical(place, f"chunk_beta_view{index}", beta.narrow(1, offset, count), "bf16_beta")
        gate = _gdn_chunk_view_logical(place, f"chunk_gate_cumsum{index}", decay.narrow(1, offset, count), "g_cumsum", scratch=True)
        offset += count
        score_shape = (1, count, heads, chunk)
        product_out = _gdn_chunk_outputs_logical(
            product, (_gdn_chunk_tensor("a", DTypeCode.FP32, score_shape),),
            deps=(key.op_id, beta_view.op_id, gate.op_id),
        )
        diag_shape = (1, count, heads, TRIANGULAR_DIAGONAL_TILE)
        diagonal = TensorValue(product_out.op_id, DTypeCode.FP32, TensorLayout.contiguous(diag_shape), "a")
        diagonal_view = _gdn_chunk_view_logical(place, f"chunk_diagonal_inverse{index}", diagonal, "ad", scratch=True)
        solve_out = _gdn_chunk_outputs_logical(
            solve, (_gdn_chunk_tensor("ai", DTypeCode.BF16, score_shape),),
            deps=(product_out.op_id, diagonal_view.op_id),
        )
        state_shape = (heads, dk, dv)
        scan_outputs = (
            _gdn_chunk_tensor("h", DTypeCode.BF16, ((count + chunk - 1) // chunk, *state_shape)),
            _gdn_chunk_tensor("v_new", DTypeCode.BF16, (count, heads, dv)),
            _gdn_chunk_tensor("ht", DTypeCode(state_dtype), state_shape),
        )
        wy_out = _gdn_chunk_outputs_logical(
            wy,
            (_gdn_chunk_tensor("w", DTypeCode.BF16, (1, count, heads, dk)),
             _gdn_chunk_tensor("u", DTypeCode.BF16, (1, count, heads, dv))),
            deps=(key.op_id, value.op_id, beta_view.op_id, solve_out.op_id, gate.op_id),
        )
        scan_out = _gdn_chunk_outputs_logical(scan, scan_outputs)
        emitted.extend((key, value, beta_view, gate, product_out, diagonal_view, solve_out, wy_out, scan_out, out))
    return tuple(emitted)


def _bind_gdn_call_work(role: str, node: LogicalOpNode) -> LogicalOpNode:
    """Bind standalone GDN call hardware pipe work and implementation onto the SSA node."""
    if role == "gating":
        rows, heads = node.logical_outputs[0].shape
        fp32_bytes = dtype_bytes("fp32")
        reads = float(GATING_INPUTS * fp32_bytes * (rows * heads + heads))
        writes = float(GATING_OUTPUTS * fp32_bytes * rows * heads)
        work = ResourceWorkTerms(
            aiv_ops=float(rows * heads * GATING_ELEMENT_OPS), mte2_aiv_bytes=reads,
            mte3_bytes=writes, hbm_read_bytes=reads, hbm_write_bytes=writes,
        )
        return with_pipe_work(node, work, implementation=GATING_RECIPE)
    if role == "conv_prefill":
        kernel = node.execution.kernels.value.recurrent.value
        conv = kernel.causal_conv.value
        tokens, dim, width, history, bias = (
            sum(kernel.lengths), conv.channels, conv.kernel_width, conv.state_history_slots, conv.has_bias,
        )
        active_states = sum(
            length > 0 and (not kernel.cache_indices or kernel.cache_indices[idx].value_or(0) != 0)
            for idx, length in enumerate(kernel.lengths)
        )
        item = dtype_bytes("bf16")
        reads = float((tokens + width + int(bias)) * dim * item)
        writes = float((tokens + active_states * history) * dim * item)
        work = ResourceWorkTerms(
            aiv_ops=float(tokens * dim * (CONV_OPS_PER_TAP * width + SILU_OPS_PER_ELEMENT + int(bias))),
            mte2_aiv_bytes=reads, mte3_bytes=writes, hbm_read_bytes=reads, hbm_write_bytes=writes,
        )
        return with_pipe_work(node, work, implementation=_CONV_PREFILL_RECIPE)
    kernel = node.execution.kernels.value.recurrent.value
    gdn, batch, tokens = kernel.gdn.value, len(kernel.lengths), sum(kernel.lengths)
    keys, heads, dk, dv, chunk = gdn.hk, gdn.hv, gdn.dk, gdn.dv, gdn.chunk_size
    bf16, fp32 = dtype_bytes("bf16"), dtype_bytes("fp32")
    qk_b, val_b, gate_b = QK_PLANES * tokens * keys * dk * bf16, tokens * heads * dv * bf16, tokens * heads * fp32
    beta_b, state_b = tokens * heads * bf16, batch * heads * dv * dk * fp32
    exports = qk_b + QK_PLANES * tokens * keys * fp32 + tokens * heads * chunk * bf16 + gate_b
    reads, writes = float(qk_b + val_b + gate_b + beta_b + state_b), float(val_b + state_b + exports)
    work = ResourceWorkTerms(
        aiv_ops=float(PREFILL_OPS_PER_STATE_ELEMENT * tokens * heads * dk * dv),
        mte2_aiv_bytes=reads, mte3_bytes=writes, hbm_read_bytes=reads, hbm_write_bytes=writes,
    )
    return with_pipe_work(node, work, implementation=_SCAN_PREFILL_RECIPE)


def make_call(role: str, params: Mapping[str, JsonValue]) -> GDNCall:
    """Build a pure SSA ``GDNCall`` with bound hardware pipe work terms."""
    logical = make_call_logical(role, params)
    return GDNCall((_bind_gdn_call_work(role, logical.nodes[0]),), logical.ledger_fields, logical.limitations)
