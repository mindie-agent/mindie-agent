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
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeAlias

from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.leaf_specs import CausalConvParams, GdnParams, RecurrentKernelSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
    OpRecurrentContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, NullToken, Slot
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    GDN_CHUNK32_HEAD_DIM_V,
    GDN_CHUNK64_GQA_RATIOS,
    GDN_CHUNK64_TOKENS,
    GDN_HEAD_DIM_K,
)
from mindie_agent.sim.prediction.program.implementation_audit import add_input_ports
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

from .recurrent_linear_geometry import GDN_L2_NORM_OPS, _tensor_layout, _value_geometry

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindie_agent.sim.prediction.lowering import Builder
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


def emit_decode_qk_norm(
    b: Builder, values: tuple[TensorValue, ...], rows: int, keys: int, dk: int,
    caller: OpLoweringContract, prefix: str,
) -> tuple[str, ...]:
    normalized = []
    for name, value in zip(("q", "k"), values, strict=True):
        recipe = f"decode_{name}_l2norm"
        normalized.append(b.vector(
            prefix + recipe, (value.producer,), rows * keys * dk, GDN_L2_NORM_OPS,
            shape=Slot.of((1, rows, keys, dk)),
            ports=OpPortContract(source_layout=Slot.of(_tensor_layout(value.layout))),
            execution=OpExecutionContract(lowering=caller),
        ))
        b.ops[-1] = replace(b.ops[-1], recipe=recipe)
    return tuple(normalized)


def gdn_verify_outputs(tokens: int, rows: int, heads: int, dk: int, dv: int) -> OpPortContract:
    return OpPortContract(
        primary_output=Slot.of(PortName("out")),
        output_shape=Slot.of((tokens, heads, dv)),
        tensor_outputs=(
            _gdn_chunk_tensor("out", DTypeCode.BF16, (tokens, heads, dv)),
            _gdn_chunk_tensor("replay", DTypeCode.FP32, (rows, heads, dk + dv + 1)),
        ),
    )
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


_CallReportValue: TypeAlias = (
    "NullToken | bool | int | float | str | None | tuple[_CallReportValue, ...] | _CallReportArray | _CallReportObject"
)


def gdn_decode_parameters(b: Builder, heads: int) -> tuple[str, ...]:
    parameters = []
    for name in ("gdn_A_log", "gdn_dt_bias"):
        parameters.append(b.parameter_view(name, (heads,), "fp32"))
        op = b.ops[-1]
        b.ops[-1] = op.with_ports(replace(op.ports, materialized=Slot.of(True)))
    return tuple(parameters)


def gdn_verify_query_ports(call: RecurrentKernelSpec) -> tuple[OperandPortSig, ...]:
    gdn, tokens = call.gdn.value, sum(call.lengths)
    batch = len(call.lengths)
    return (
        OperandPortSig.create("q", call.dtype, "ND", False, (tokens, gdn.hq, gdn.dk), "dense", (), "none", ()),
        OperandPortSig.create("k", call.dtype, "ND", False, (tokens, gdn.hk, gdn.dk), "dense", (), "none", ()),
        OperandPortSig.create("v", call.dtype, "ND", False, (tokens, gdn.hv, gdn.dv), "dense", (), "none", ()),
        OperandPortSig.create("state", call.state_dtype, "ND", False, (batch, gdn.hv, gdn.dv, gdn.dk),
                              "dense", (), "none", ()),
        OperandPortSig.create("query_start_loc", "int32", "ND", False, (batch + 1,), "none", (), "none", ()),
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
            return _CallReportObject(tuple(_CallReportField(key, _report_value(item)) for key, item in value.items()))
        case list():
            return _CallReportArray(tuple(map(_report_value, value)))
        case None | NullToken() | bool() | int() | float() | str():
            return value
        case _:
            return tuple(map(_report_value, value))


def _ledger_value(value: _CallReportValue) -> _LedgerValue:
    match value:
        case _CallReportObject(fields):
            return {field.name: _ledger_value(field.value) for field in fields}
        case _CallReportArray(values):
            return list(map(_ledger_value, values))
        case tuple():
            return tuple(map(_ledger_value, value))
        case _:
            return value


@dataclass(frozen=True, slots=True)
class GDNCall:
    ops: tuple[OpSpec, ...]
    ledger_fields: tuple[_CallReportField, ...]
    limitations: tuple[str, ...]

    @classmethod
    def from_report(
        cls, ops: tuple[OpSpec, ...], ledger: Mapping[str, _LedgerValue], limitations: tuple[str, ...],
    ) -> GDNCall:
        return cls(ops, tuple(_CallReportField(name, _report_value(value)) for name, value in ledger.items()), limitations)

    @property
    def ledger(self) -> dict[str, _LedgerValue]:
        return {field.name: _ledger_value(field.value) for field in self.ledger_fields}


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


def _gating(params: Mapping[str, JsonValue]) -> GDNCall:
    rows, heads = _positive(params, "rows"), _positive(params, "heads")
    dtypes = ("a_dtype", "b_dtype", "a_log_dtype", "dt_bias_dtype")
    if any(params.get(name, "fp32") != "fp32" for name in dtypes):
        raise ModelingError("gdn_gating_call_requires_fp32_arguments")
    if params.get("layout", "contiguous") != "contiguous":
        raise ModelingError("gdn_gating_call_requires_contiguous_arguments")
    if params.get("beta", 1.0) != 1.0 or params.get("threshold", GATING_SOFTPLUS_THRESHOLD) != GATING_SOFTPLUS_THRESHOLD:
        raise ModelingError("gdn_gating_call_requires_default_softplus_arguments")
    phase = params.get("phase", "prefill")
    if not isinstance(phase, str):
        raise ModelingError("gdn_gating_call_phase_requires_text")
    shape = (rows, heads)
    fp32_bytes = dtype_bytes("fp32")
    reads = GATING_INPUTS * fp32_bytes * (rows * heads + heads)
    writes = GATING_OUTPUTS * fp32_bytes * rows * heads
    op = OpSpec(
        "gating", "gdn_gating", phase, 0, 0, (), shape, shape, shape, shape,
        vector_ops=rows * heads * GATING_ELEMENT_OPS, hbm_bytes=reads + writes,
        mte2_bytes=reads, mte3_bytes=writes, dtype="fp32", recipe=GATING_RECIPE,
        returns=("g", "beta"),
        ports=OpPortContract(outputs=(PortName("g"), PortName("beta"))),
        execution=OpExecutionContract(lowering=OpLoweringContract(source=Slot.of(GATING_SOURCE))),
        precision_abi=EMPTY_SLOT,
    )
    ledger: dict[str, _LedgerValue] = {
        "call": "triton_fused_gdn_gating",
        "arguments": {"rows": rows, "heads": heads, **dict.fromkeys(dtypes, "fp32"),
                      "layout": "contiguous", "beta": 1.0, "threshold": GATING_SOFTPLUS_THRESHOLD},
        "device_kernels": [{"op_id": op.op_id, "component": "fused_gdn_gating_kernel",
                            "source": {
                                "path": GATING_SOURCE.path, "sha256": GATING_SOURCE.sha256,
                                "kernel_lines": list(GATING_KERNEL_LINES),
                                "wrapper_lines": list(GATING_WRAPPER_LINES),
                            }}],
        "outputs": {name: {"shape": [1, rows, heads], "dtype": "fp32"} for name in ("g", "beta")},
        "boundary": "device_work_of_complete_call",
    }
    return GDNCall.from_report((op,), ledger, ("Host allocation, dispatch and event gaps are outside this call.",))


def _conv_prefill(params: Mapping[str, JsonValue]) -> GDNCall:
    lengths, starts = _partition(params, "conv_call")
    batch, tokens = len(lengths), starts[-1]
    dim, width = _positive(params, "conv_width"), _positive(params, "kernel")
    if dim % CONV_CHANNEL_ALIGNMENT or width not in CONV_WIDTHS or tokens > MAX_INT32:
        raise ModelingError("gdn_conv_call_geometry_outside_source_domain")
    if params.get("input_dtype") != "bf16":
        raise ModelingError("gdn_conv_call_requires_bf16_arguments")
    if params.get("layout", "contiguous") != "contiguous":
        raise ModelingError("gdn_conv_call_requires_contiguous_arguments")
    bias = params.get("bias", False)
    if not isinstance(bias, bool):
        raise ModelingError("gdn_conv_call_bias_must_be_bool")
    if params.get("activation", "silu") != "silu":
        raise ModelingError("gdn_conv_call_requires_silu_activation")
    if params.get("initial_state", False) is not False:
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
    shape = (tokens, dim)
    active_states = sum(
        length > 0 and (indices is None or indices[index] != 0)
        for index, length in enumerate(lengths)
    )
    item = dtype_bytes("bf16")
    reads = (tokens + width + int(bias)) * dim * item
    writes = (tokens + active_states * history) * dim * item
    op = OpSpec(
        "convolution", "conv1d", "prefill", 0, 0, (), shape, shape, shape, shape,
        dtype="bf16", recipe="causal_conv1d_arch35_fn",
        execution=OpExecutionContract(
            recurrent=OpRecurrentContract(
                kernel_width=Slot.of(width), state_history_slots=Slot.of(history),
                state_rows=Slot.of(rows) if type(rows) is int else EMPTY_SLOT,
            ),
            fusion=OpFusionContract(fusion_role=Slot.of("causal_conv1d")),
            kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(kernel))),
        ),
        vector_ops=tokens * dim * (CONV_OPS_PER_TAP * width + SILU_OPS_PER_ELEMENT + int(bias)),
        hbm_bytes=reads + writes, mte2_bytes=reads, mte3_bytes=writes, precision_abi=EMPTY_SLOT,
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
        "device_kernels": [{"op_id": op.op_id, "component": "CausalConv1d FN runMode=0",
                            "source_revision": "a4a795857868729fbdbb0118c1e06c8655a7b31b"}],
        "outputs": {"out": {"shape": [tokens, dim], "dtype": "bf16"},
                    "state": {"shape": [rows, history, dim], "dtype": "bf16",
                              "mutation": "selected cache rows receive final history"}},
        "boundary": "device_work_of_complete_call",
    }
    return GDNCall.from_report((op,), ledger, (
        "The logical work estimate counts tensor reads, outputs, and state history writes.",
        "Host adapter, allocation and event work is outside this call.",
    ))


def _scan_prefill(params: Mapping[str, JsonValue]) -> GDNCall:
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
        value = parameters.get(name, expected)
        if value is None and expected is NullToken.NULL:
            continue
        if value != expected or (isinstance(expected, bool) and value is not expected):
            raise ModelingError(f"gdn_scan_prefill_argument_not_selected:{name}")
    shape = (tokens, heads, dk, dv)
    chunks = sum((length + chunk - 1) // chunk for length in lengths)
    kernel = RecurrentKernelSpec(
        variant="gdn_prefill_chunk64", lengths=lengths,
        gdn=Slot.of(GdnParams(keys, keys, heads, dk, dv, chunk_size=chunk)),
    )
    bf16, fp32 = dtype_bytes("bf16"), dtype_bytes("fp32")
    qk_bytes = QK_PLANES * tokens * keys * dk * bf16
    value_bytes = tokens * heads * dv * bf16
    gate_bytes = tokens * heads * fp32
    beta_bytes = tokens * heads * bf16
    state_bytes = batch * heads * dv * dk * fp32
    exports = qk_bytes + QK_PLANES * tokens * keys * fp32 + tokens * heads * chunk * bf16 + gate_bytes
    reads = qk_bytes + value_bytes + gate_bytes + beta_bytes + state_bytes
    writes = value_bytes + state_bytes + exports
    op = OpSpec(
        "gdn_scan_prefill", "recurrent_scan", "prefill", 0, 0, (), shape, shape, shape, shape,
        dtype="bf16", recipe="gdn_prefill_fla_chunk64_external_qk_kv",
        ports=OpPortContract(output_shape=Slot.of((tokens, heads, dv))),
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
        vector_ops=PREFILL_OPS_PER_STATE_ELEMENT * tokens * heads * dk * dv,
        hbm_bytes=reads + writes, mte2_bytes=reads, mte3_bytes=writes, precision_abi=EMPTY_SLOT,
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
    return GDNCall.from_report((op,), ledger, (
        "The logical estimate covers the chunk recurrence and declared exports.",
        "Serving projections, gating, convolution and input allocation are outside this call.",
    ))


def make_call(role: str, params: Mapping[str, JsonValue]) -> GDNCall:
    """Build the logical operator and argument ledger for a supported call."""
    match role:
        case "gating":
            return _gating(params)
        case "conv_prefill":
            return _conv_prefill(params)
        case "scan_prefill":
            return _scan_prefill(params)
        case _:
            raise ModelingError(f"gdn_call_branch_not_implemented:{role}")


def _gdn_chunk_view(b: Builder, name: str, value: TensorValue, role: str, *, scratch: bool = False) -> str:
    """Publish a packed slice or an intermediate already priced by the chunk stage."""
    geometry = _value_geometry(value, role)
    if scratch:
        geometry = replace(geometry, producer=EMPTY_SLOT, producer_port=EMPTY_SLOT)
    else:
        geometry = replace(geometry, storage_bytes=Slot.of(0))
    output = b.work(
        name, (value.producer,), value.layout.shape, family="tensor_fill" if scratch else "tensor_view",
        dtype=value.dtype,
        ports=OpPortContract(
            materialized=Slot.of(scratch), alias_of=EMPTY_SLOT if scratch else Slot.of(NodeId(value.producer)),
            tensor_outputs=(geometry,), primary_output=Slot.of(geometry.port),
        ),
        execution=OpExecutionContract(lowering=OpLoweringContract(launch_count=Slot.of(0))) if scratch
        else OpExecutionContract(),
    )
    b.ops[-1] = add_input_ports(b.ops[-1], ({"op": value.producer, "output": str(value.output)},))
    return output


def _gdn_chunk_outputs(
    op: OpSpec, outputs: tuple[TensorGeometry, ...],
) -> OpSpec:
    return op.with_ports(replace(op.ports, tensor_outputs=outputs, primary_output=Slot.of(outputs[0].port)))


def _gdn_chunk_tensor(role: str, dtype: DTypeCode, shape: tuple[int, ...]) -> TensorGeometry:
    return TensorGeometry(PortName(role), dtype=Slot.of(dtype), shape=Slot.of(shape))


def bind_gdn_chunk_ports(
    b: Builder, first: int, views: Sequence[RequestView], normalized: str, conv: str, gated: str,
    rows: int, keys: int, heads: int, dk: int, dv: int, chunk: int, state_dtype: str,
) -> None:
    """Bind the chunk kernels to packed K/V views and the two distinct gate outputs."""
    stages = tuple(b.ops[first:])
    del b.ops[first:]
    stage_by_recipe = {op.recipe: op for op in stages if op.recipe != "chunk_fwd_h"}
    scans = iter(op for op in stages if op.recipe == "chunk_fwd_h")
    key_width = keys * dk
    k = TensorValue(normalized, DTypeCode.BF16, TensorLayout.contiguous((rows, QK_PLANES * key_width)))
    v = TensorValue(conv, DTypeCode.BF16, TensorLayout.contiguous((rows, QK_PLANES * key_width + heads * dv)))
    gate_layout = TensorLayout.contiguous((1, rows, heads))
    beta = TensorValue(gated, DTypeCode.BF16, gate_layout, "bf16_beta")
    decay = TensorValue(gated, DTypeCode.FP32, gate_layout, "fp32_decay")
    offset = 0
    for index, view in enumerate(views):
        count = view.q_len
        if not count:
            continue
        key = _gdn_chunk_view(b, f"chunk_k_view{index}", k.narrow(0, offset, count).narrow(1, key_width, key_width), "k")
        value = _gdn_chunk_view(b, f"chunk_v_view{index}", v.narrow(0, offset, count).narrow(1, QK_PLANES * key_width, heads * dv), "v")
        beta_view = _gdn_chunk_view(b, f"chunk_beta_view{index}", beta.narrow(1, offset, count), "bf16_beta")
        # Local cumsum prepares the FP32 gate argument within the products stage.
        gate = _gdn_chunk_view(b, f"chunk_gate_cumsum{index}", decay.narrow(1, offset, count),
                               "g_cumsum", scratch=True)
        offset += count
        score_shape = (1, count, heads, chunk)
        product = stage_by_recipe[f"chunk_products{index}"]
        product = _gdn_chunk_outputs(
            replace(product, deps=(key, beta_view, gate)),
            (_gdn_chunk_tensor("a", DTypeCode.FP32, score_shape),),
        )
        b.ops.append(product)
        # The triangular stage includes the 16x16 pre-inverse and the merge.
        diag_shape = (1, count, heads, TRIANGULAR_DIAGONAL_TILE)
        diagonal = TensorValue(product.op_id, DTypeCode.FP32, TensorLayout.contiguous(diag_shape), "a")
        diagonal_view = _gdn_chunk_view(b, f"chunk_diagonal_inverse{index}", diagonal, "ad", scratch=True)
        solve = stage_by_recipe[f"triangular_solve{index}"]
        solve = _gdn_chunk_outputs(
            replace(solve, deps=(product.op_id, diagonal_view)),
            (_gdn_chunk_tensor("ai", DTypeCode.BF16, score_shape),),
        )
        b.ops.append(solve)
        wy = stage_by_recipe[f"wy_transform{index}"]
        scan = next(scans)
        state_shape = (heads, dk, dv)
        scan_outputs = (
            _gdn_chunk_tensor("h", DTypeCode.BF16, ((count + chunk - 1) // chunk, *state_shape)),
            _gdn_chunk_tensor("v_new", DTypeCode.BF16, (count, heads, dv)),
            _gdn_chunk_tensor("ht", DTypeCode(state_dtype), state_shape),
        )
        b.ops.extend((
            _gdn_chunk_outputs(
                replace(wy, deps=(key, value, beta_view, solve.op_id, gate)),
                (_gdn_chunk_tensor("w", DTypeCode.BF16, (1, count, heads, dk)),
                 _gdn_chunk_tensor("u", DTypeCode.BF16, (1, count, heads, dv))),
            ),
            _gdn_chunk_outputs(scan, scan_outputs),
            stage_by_recipe[f"recurrent_output{index}"],
        ))
