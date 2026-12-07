# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Operator call builders, activation calls and direct call-cost evaluation.

[Role] Construct standalone operator call graphs and evaluate call costs
  through the canonical runtime Engine.
[Invariants] Preserves exact tensor shapes, dtypes, and operator binding contracts.
[Timeouts & Locks] Pure simulation; no locks.
[Side-Effect Policy] Read-only."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypedDict, TypeGuard

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.symbols import (
    CANN_ADD_RMS_NORM_RECIPE,
    CANN_CALL_NAMESPACE,
    CANN_CALL_OP_ID,
    CANN_DYNAMIC_QUANT_RECIPE,
    CANN_ERROR_ATTENTION_ATTRS_REQUIRES_MAPPING,
    CANN_ERROR_ATTENTION_BLOCK_SIZE_INVALID,
    CANN_ERROR_ATTENTION_CAUSAL_REQUIRES_BOOLEAN,
    CANN_ERROR_ATTENTION_HEAD_NUM_MISMATCH,
    CANN_ERROR_ATTENTION_KEY_GEOMETRY_MISMATCH,
    CANN_ERROR_ATTENTION_KEY_INVALID,
    CANN_ERROR_ATTENTION_KV_DTYPE_UNSUPPORTED,
    CANN_ERROR_ATTENTION_LAYOUT_INVALID,
    CANN_ERROR_ATTENTION_LAYOUT_UNSUPPORTED,
    CANN_ERROR_ATTENTION_NEXT_TOKENS_INVALID,
    CANN_ERROR_ATTENTION_OUTPUT_DTYPE_UNSUPPORTED,
    CANN_ERROR_ATTENTION_PRE_TOKENS_INVALID,
    CANN_ERROR_ATTENTION_QUERY_DTYPE_UNSUPPORTED,
    CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_BATCH,
    CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_GEOMETRY,
    CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_HEAD_DIM,
    CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_HEADS,
    CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_KEY_TOKENS,
    CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_KV_HEADS,
    CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_QUERY_TOKENS,
    CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_V_HEAD_DIM,
    CANN_ERROR_ATTENTION_ROLE_GEOMETRY_MISMATCH,
    CANN_ERROR_ATTENTION_ROLE_HIDDEN_NOT_DIVISIBLE_BY_HEADS,
    CANN_ERROR_ATTENTION_ROLE_LAYOUT_RANK_MISMATCH,
    CANN_ERROR_ATTENTION_ROLE_PAGED_BLOCK_SIZE_MISMATCH,
    CANN_ERROR_ATTENTION_ROLE_REQUIRES_HEAD_NUM_FOR_LAYOUT,
    CANN_ERROR_ATTENTION_ROLE_REQUIRES_RANK_THREE_OR_FOUR,
    CANN_ERROR_ATTENTION_SEQLEN_COUNT_MISMATCH,
    CANN_ERROR_ATTENTION_SEQLEN_KV_EXCEEDS_TENSOR,
    CANN_ERROR_ATTENTION_SEQLEN_KV_NON_MONOTONIC,
    CANN_ERROR_ATTENTION_SEQLEN_KV_TOTAL_MISMATCH,
    CANN_ERROR_ATTENTION_SEQLEN_Q_EXCEEDS_TENSOR,
    CANN_ERROR_ATTENTION_SEQLEN_Q_NON_MONOTONIC,
    CANN_ERROR_ATTENTION_SEQLEN_Q_TOTAL_MISMATCH,
    CANN_ERROR_ATTENTION_SPARSE_MODE_INVALID,
    CANN_ERROR_ATTENTION_VALUE_GEOMETRY_MISMATCH,
    CANN_ERROR_CALL_ACTIVATION_DTYPE_UNSUPPORTED,
    CANN_ERROR_CALL_API_UNSUPPORTED,
    CANN_ERROR_CALL_ARGUMENTS_REQUIRES_MAPPING,
    CANN_ERROR_CALL_DTYPE_UNSUPPORTED,
    CANN_ERROR_CALL_KIND_UNSUPPORTED,
    CANN_ERROR_CALL_LIMITATIONS_REQUIRES_SEQUENCE,
    CANN_ERROR_CALL_NOTES_REQUIRES_SEQUENCE,
    CANN_ERROR_CALL_OUTPUT_DTYPE_UNSUPPORTED,
    CANN_ERROR_CALL_PHASE_INVALID,
    CANN_ERROR_CALL_PHASE_UNSUPPORTED,
    CANN_ERROR_CALL_REQUIRES_API_SYMBOL,
    CANN_ERROR_CALL_SOURCE_REQUIRES_MAPPING,
    CANN_ERROR_CALL_TENSOR_DTYPE_UNSUPPORTED,
    CANN_ERROR_CALL_TENSOR_SHAPE_INVALID,
    CANN_ERROR_CALL_WEIGHT_DTYPE_UNSUPPORTED,
    CANN_ERROR_DYNAMIC_QUANT_OUTPUT_DTYPE_UNSUPPORTED,
    CANN_ERROR_DYNAMIC_QUANT_SMOOTH_SCALES_SHAPE_MISMATCH,
    CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID,
    CANN_ERROR_GROUPED_MATMUL_GROUP_LIST_NON_MONOTONIC,
    CANN_ERROR_GROUPED_MATMUL_GROUP_LIST_TYPE_INVALID,
    CANN_ERROR_GROUPED_MATMUL_GROUP_TYPE_INVALID,
    CANN_ERROR_GROUPED_MATMUL_K_EXCEEDS_OPERAND,
    CANN_ERROR_GROUPED_MATMUL_REQUIRES_ACTIVE_EXPERT,
    CANN_ERROR_GROUPED_MATMUL_REQUIRES_POSITIVE_GROUPS,
    CANN_ERROR_GROUPED_MATMUL_WEIGHT_GROUP_MISMATCH,
    CANN_ERROR_INPLACE_COPY_BROADCAST_MISMATCH,
    CANN_ERROR_INPLACE_COPY_OUTPUT_DTYPE_UNSUPPORTED,
    CANN_ERROR_MATMUL_NZ_WEIGHT_REQUIRES_RANK_AT_LEAST_FOUR,
    CANN_ERROR_MATMUL_REQUIRES_POSITIVE_K,
    CANN_ERROR_MATMUL_REQUIRES_POSITIVE_M,
    CANN_ERROR_MATMUL_REQUIRES_POSITIVE_N,
    CANN_ERROR_MATMUL_REQUIRES_RANK_AT_LEAST_TWO_ACTIVATION,
    CANN_ERROR_MATMUL_REQUIRES_RANK_AT_LEAST_TWO_OUTPUT,
    CANN_ERROR_MATMUL_REQUIRES_RANK_AT_LEAST_TWO_WEIGHT,
    CANN_ERROR_MATMUL_SHAPE_REQUIRES_M_N_K,
    CANN_ERROR_MATMUL_WEIGHT_BATCH_MISMATCH,
    CANN_ERROR_MATMUL_WEIGHT_K_DIMENSION_MISMATCH,
    CANN_ERROR_MATMUL_WEIGHT_N_DIMENSION_MISMATCH,
    CANN_ERROR_RMSNORM_GAMMA_SHAPE_MISMATCH,
    CANN_ERROR_SWIGLU_SPLIT_AXIS_INVALID,
    CANN_ERROR_VECTOR_KIND_UNSUPPORTED,
    CANN_ERROR_VECTOR_REQUIRES_POSITIVE_COLUMNS,
    CANN_ERROR_VECTOR_REQUIRES_POSITIVE_ELEMENTS,
    CANN_ERROR_VECTOR_REQUIRES_POSITIVE_ROWS,
    CANN_FLASH_ATTENTION_SCORE_RECIPE,
    CANN_FUSED_INFER_ATTENTION_SCORE_RECIPE,
    CANN_GROUPED_MATMUL_RECIPE,
    CANN_INPLACE_COPY_RECIPE,
    CANN_MATMUL_RECIPE,
    CANN_NATIVE_ABI_SCHEMA,
    CANN_NATIVE_KIND_KEY,
    CANN_QUALIFIED_ENTRY_PREFIX,
    CANN_QUANT_BATCH_MATMUL_V3_RECIPE,
    CANN_RMS_NORM_RECIPE,
    CANN_SWIGLU_RECIPE,
)
from mindie_agent.contracts.abi_signatures import AbiSignatureTemplate, lookup_abi_signature
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams
from mindie_agent.sim.ir.op_contracts import AttentionTensorView, OpPortContract, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_enums import TensorLayout, parse_numeric_format, parse_tensor_layout
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMoeContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    AttentionSemantics,
    LinearSemantics,
    NormPointwiseSemantics,
    QuantPlaneSpec,
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.common import dtype_bytes as dtype_bytes
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    normalize_json_object,
    plain_json_object,
    project_json,
)
from mindie_agent.sim.schema.operators import OpSpec

from .evaluation import (
    ExecutionProgramSelection,
    ReportValue,
    select_callback_programs,
    select_execution_programs,
)
from .graph_analysis import graph_costs
from .program.binding import Recipe
from .runtime.host_submission import SubmissionPolicy, submission_policy_for
from .structure import parse_case

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model_types import QuantSpec

    from .execution.streams import _MetadataValue
    from .frontend.grouped_call_builders import GroupedCallback
    from .graph_analysis import _ExecutionSummary, _ResourceRow
    from .runtime.state import _TaskTraceRecord

_CallArguments = Mapping[str, ReportValue]
_Shape = tuple[int, ...]
_TensorShape = tuple[str, _Shape] | tuple[None, None]

class _CallCostReport(TypedDict):
    schema: str
    boundary: str
    duration_ms: float
    input_ready_ms: float
    complete_ms: float
    protocol: Mapping[str, ReportValue]
    single_call: Mapping[str, ReportValue]
    operator_occurrences: int
    execution: _ExecutionSummary
    resources: list[_ResourceRow]
    parameters: Mapping[str, _MetadataValue]
    events: list[_TaskTraceRecord]
    assumptions: list[str]


_CALL_OPERATOR_BUDGET = 8192
_SUBMISSION_KEYS: frozenset[str] = frozenset(SubmissionPolicy().canonical_fields(project_json))
_US_PER_MS = 1000


def _submission_boundary(declaration: Mapping[str, JsonTree] | None) -> dict[str, JsonTree]:
    boundary = dict(declaration or {})
    outside = boundary.keys() - _SUBMISSION_KEYS - {"launch_overhead_us"}
    if outside:
        raise ModelingError("call_submission_outside_callback_boundary:" + ",".join(sorted(outside)))
    if "launch_overhead_us" in boundary:
        raw = boundary.pop("launch_overhead_us")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw < 0:
            raise ModelingError("submission_cost_invalid:launch_overhead_us")
        launch_ms = raw / _US_PER_MS
        if boundary.setdefault("kernel_launch_ms", launch_ms) != launch_ms:
            raise ModelingError("call_submission_launch_overhead_conflict")
    return boundary


def call_costs(case: Case | _CallArguments, ops: Iterable[OpSpec], *, recipes: ExecutionProgramSelection | Mapping[str, Recipe] | None = None,
               invocations: int | float = 1, mode: str = "eager",
               include_submission: bool = False, submission: Mapping[str, JsonTree] | None = None,
               input_ready_ms: float = 0, max_operators: int = _CALL_OPERATOR_BUDGET,
               trace_limit: int = 0) -> _CallCostReport:
    """Compose timed invocations, returning a device/submitted graph boundary.

    ``graph`` means one replay containing all invocations; ``eager`` submits
    each expanded kernel/API node separately. This models the declared queue,
    not Python allocator behavior, event-record overhead or unknown dispatch.
    """
    if (not isinstance(invocations, int) or isinstance(invocations, bool)
            or invocations < 1 or max_operators < 1):
        raise ModelingError("call_requires_positive_invocations_and_operator_budget")
    if mode not in {"eager", "graph"}:
        raise ModelingError("call_mode_requires_eager_or_graph")
    parsed = parse_case(case)
    submission = {**_submission_boundary(parsed.runtime.submission), **_submission_boundary(submission)}
    replay = submission.get("graph_replay_ms")
    if replay is not None and (
        mode != "graph" or isinstance(replay, bool) or not isinstance(replay, (int, float))
        or not math.isfinite(replay) or replay < 0
    ):
        raise ModelingError("call_replay_service_requires_graph_mode_and_nonnegative_finite_time")
    submission_policy_for(submission)
    parsed = replace(parsed, runtime=replace(
        parsed.runtime, submission=submission, async_scheduling=False))
    if isinstance(recipes, Mapping):
        book = select_callback_programs(recipes)
    else:
        book = recipes if recipes is not None else select_execution_programs(parsed.runtime.kernels)
    from .program.recipes import uses_leaf_program

    declared_ops = tuple(ops)
    if any(uses_leaf_program(op) for op in declared_ops):
        from .frontend.leaf_replay import LeafReplayPrograms

        book = LeafReplayPrograms(book, parsed)
    single = tuple(book.expand(declared_ops))
    if len(single) * invocations > max_operators:
        raise ModelingError("call_expanded_operator_budget_exceeded")
    identifiers = {op.op_id for op in single}
    if len(identifiers) != len(single):
        raise ModelingError("call_duplicate_operator_id")
    if any(set(op.deps) - identifiers for op in single):
        raise ModelingError("call_requires_complete_callback_dependencies")
    repeated_list = []
    stream_tail: dict[tuple[int, str], str] = {}
    for index in range(invocations):
        for op in single:
            new_id = f"call{index}/{op.op_id}"
            new_deps = [f"call{index}/{dep}" for dep in op.deps]
            stream_key = (op.stage, op.stream or "main")
            prev_on_stream = stream_tail.get(stream_key)
            if prev_on_stream is not None and prev_on_stream not in new_deps:
                new_deps.append(prev_on_stream)
            stream_tail[stream_key] = new_id
            repeated_list.append(replace(op, op_id=new_id, deps=tuple(new_deps)))
    repeated = tuple(repeated_list)
    report = graph_costs(
        parsed, repeated, recipes=book, input_ready_ms=input_ready_ms,
        include_submission=include_submission,
        replay_scope="full" if mode == "graph" else "none",
        isolated=False, trace_limit=trace_limit,
    )
    return {
        "schema": "mindie-sim.call-costs/1",
        "boundary": report["boundary"], "duration_ms": report["duration_ms"],
        "input_ready_ms": input_ready_ms, "complete_ms": report["complete_ms"],
        "protocol": {"invocations": invocations, "mode": mode,
                     "include_submission": include_submission,
                     "submission": dict(submission or {})},
        "single_call": {
            "expanded_operators": len(single),
            "families": dict(Counter(op.family for op in single)),
            "source_boundaries": dict(Counter(op.source_boundary or "declared"
                                              for op in single)),
        },
        "operator_occurrences": report["operator_occurrences"],
        "execution": report["execution"], "resources": report["resources"],
        "parameters": report["parameters"], "events": report["events"],
        "assumptions": [
            "A graph protocol is one replay containing every declared invocation.",
            "Eager nodes queue on their declared streams; host submission can overlap device work.",
            "Repeated calls preserve per-stream order; no implicit cross-stream callback fence is added.",
            "Input preparation and warmup outside the timed callback are excluded.",
            "Undeclared allocator, Python dispatch and event-record costs are not inferred.",
            "Device/submitted graph boundaries are not relabeled as observed event spans.",
        ],
    }


# API topology and expression work, independent of measured event durations.
# SiLU x/(1+exp(-x)): negate, exp, add, divide. Tanh GELU uses two
# multiplications for x^3, three scalar products, two additions, tanh and
# the final product. All count as nominal vector-lane operations here.
class _ActivationCallDeclaration(TypedDict):
    api: tuple[str, ...]
    layout: str
    steps: tuple[tuple[str, int, int], ...]


ACTIVATION_CALLS: Mapping[str, _ActivationCallDeclaration] = MappingProxyType({
    "swiglu_fused": {
        "api": ("torch_npu.npu_swiglu(dim=-1)",),
        "layout": "contiguous_gate_first",
        "steps": (("swiglu", 5, 2),),
    },
    "swiglu_separate": {
        "api": ("torch.nn.functional.silu", "Tensor.mul"),
        "layout": "separate_contiguous_gate_up",
        "steps": (("silu", 4, 1), ("multiply", 1, 2)),
    },
    "geglu_separate": {
        "api": ("torch.nn.functional.gelu(approximate=tanh)", "Tensor.mul"),
        "layout": "separate_contiguous_gate_up",
        "steps": (("gelu_tanh", 9, 1), ("multiply", 1, 2)),
    },
    "silu_standalone": {
        "api": ("torch.nn.functional.silu",),
        "layout": "contiguous",
        "steps": (("silu", 4, 1),),
    },
    "gelu_standalone": {
        "api": ("torch.nn.functional.gelu(approximate=tanh)",),
        "layout": "contiguous",
        "steps": (("gelu_tanh", 9, 1),),
    },
})


@dataclass(frozen=True)
class ActivationCallSpec:
    variant: str
    tokens: int
    intermediate: int
    dtype: str = "bf16"
    phase: str = "prefill"

    def __post_init__(self) -> None:
        if self.variant not in ACTIVATION_CALLS:
            raise ModelingError(f"activation_call_variant_unsupported:{self.variant}")
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 1
               for value in (self.tokens, self.intermediate)):
            raise ModelingError("activation_call_requires_positive_integer_tensor_shape")
        if self.dtype not in {"bf16", "bfloat16"}:
            raise ModelingError(f"activation_call_dtype_unsupported:{self.dtype}")
        if self.phase not in {"prefill", "decode"}:
            raise ModelingError(f"activation_call_phase_unsupported:{self.phase}")


@dataclass(frozen=True)
class ActivationCall:
    spec: ActivationCallSpec
    ops: tuple[OpSpec, ...]
    recipes: ExecutionProgramSelection
    coverage: dict[str, JsonTree]


def build_activation_call(spec: ActivationCallSpec) -> ActivationCall:
    """Construct one complete closure; the common call runner owns repetition."""
    declaration = ACTIVATION_CALLS[spec.variant]
    elements = spec.tokens * spec.intermediate
    tensor_bytes = elements * 2
    shape = (spec.tokens, spec.intermediate)
    ops: list[OpSpec] = []
    for ordinal, (operation, lane_ops, inputs) in enumerate(declaration["steps"]):
        op = vector_op(
            op_id=f"activation_api{ordinal}", deps=(ops[-1].op_id,) if ops else (),
            stage=0, layer=0, requests=(), elements=elements,
            ops_per_element=lane_ops, dtype="bf16", family=operation, phase=spec.phase,
            recipe=f"analytic_api_{operation}", shape=Slot.of(shape),
            read_bytes_override=Slot.of(inputs * tensor_bytes), write_bytes_override=Slot.of(tensor_bytes),
        )
        lowering = replace(op.execution.lowering, api=Slot.of(str(declaration["api"][ordinal])))
        ops.append(op.with_execution(replace(op.execution, lowering=lowering)))
    separate = len(ops) == 2
    coverage: dict[str, JsonTree] = {
        "model": "analytic_activation_call/1",
        "abstraction": "api_resource_envelope",
        "variant": spec.variant,
        "phase": spec.phase,
        "shape": {"tokens": spec.tokens, "intermediate": spec.intermediate},
        "dtype": "bf16",
        "layout": declaration["layout"],
        "api_sequence": list(declaration["api"]),
        "api_calls": len(ops),
        "native_kernel_count": None,
        "input_residency": "allocated_and_initialized_before_timed_call",
        "intermediate": (
            {"shape": list(shape), "dtype": "bf16", "bytes": tensor_bytes,
             "producer": ops[0].op_id, "consumer": ops[1].op_id,
             "lifetime": "activation_return_through_multiply_read"}
            if separate else None),
        "output": {"shape": list(shape), "dtype": "bf16", "bytes": tensor_bytes},
        "hbm_bytes": sum(op.hbm_bytes for op in ops),
        "vector_lane_operations": sum(op.vector_ops for op in ops),
        "unresolved": [
            "loaded_kernel_binary",
            "native_api_internal_dispatch_and_kernel_count",
            "instruction_class_service_for_exp_divide_and_tanh",
            "cache_residency_and_backend_tile_mapping",
            "host_api_allocator_and_event_dispatch_gaps",
        ],
        "interpretation": (
            "Complete declared API dataflow; analytical device service estimate, "
            "not an identified native kernel implementation or event duration."
        ),
    }
    return ActivationCall(spec, tuple(ops), select_callback_programs({}), coverage)

def _required_signature(operator_name: str) -> AbiSignatureTemplate:
    signature = lookup_abi_signature(op_type=operator_name)
    if signature is None:
        raise ModelingError(f"standalone_call_abi_unregistered:{operator_name}")
    return signature


NATIVE_DEFAULT_DTYPE = "bf16"
NATIVE_GROUPED_KIND = "grouped"
NATIVE_ATTENTION_KIND = "attention"
NATIVE_VECTOR_KIND = "vector"

NATIVE_PHASES = frozenset({"prefill", "decode", "mixed", "primitive"})
NATIVE_MATRIX_DTYPES = frozenset({"bf16", "bfloat16", "fp16", "float16",
                                 "fp32", "float32", "int8", "w8a8",
                                 "fp8", "fp8_e4m3", "fp8_e5m2",
                                 "int4", "w4a8", "mxfp4"})
NATIVE_VECTOR_DTYPES = frozenset({"bf16", "bfloat16", "fp16", "float16",
                                 "fp32", "float32"})
NATIVE_ATTENTION_QUERY_DTYPES = NATIVE_VECTOR_DTYPES | frozenset({
    "fp8", "fp8_e4m3", "fp8_e5m2", "int8",
})
NATIVE_ATTENTION_KV_DTYPES = NATIVE_ATTENTION_QUERY_DTYPES | frozenset({
    "int4", "mxfp4",
})
MATRIX_MIN_RANK = 2
NZ_WEIGHT_MIN_RANK = 4
MATMUL_SHAPE_DIMS = 3
ATTN_UNBATCHED_RANK = 3
ATTN_BATCHED_RANK = 4
FLOPS_PER_FMA = 2
ATTENTION_SOFTMAX_OPS_PER_PAIR = 5
FLASH_ATTN_SOFTMAX_STATS_LAST_DIM = 8
FLASH_ATTN_SOFTMAX_STATS_TENSORS = 2
RMSNORM_OPS_PER_ELEM = 5
ADD_RMSNORM_OPS_PER_ELEM = 6
SWIGLU_OPS_PER_ELEM = 5
SWIGLU_SPLIT_PARTS = 2
DYNAMIC_QUANT_OPS_PER_ELEM = 4
DYNAMIC_QUANT_SMOOTH_OPS_PER_ELEM = 1
CAST_OPS_PER_ELEM = 1.0
GROUP_LIST_TYPE_CUMULATIVE = 0
GROUP_LIST_TYPE_COUNTS = 1
GROUP_LIST_TYPE_INDEX_COUNT = 2
GROUP_LIST_PAIR_LEN = 2
GROUP_TYPE_M = 0
GROUP_TYPE_K = 2
SPARSE_MODE_DEFAULT_MASK = 0
SPARSE_MODE_ALL_MASK = 1
SPARSE_MODE_LEFT_UP_CAUSAL = 2
SPARSE_MODE_RIGHT_DOWN_CAUSAL = 3
SPARSE_MODE_BAND = 4
CANN_DEFAULT_BAND_TOKENS = 2147483647
ATTN_PAGED_CACHE_RANK = 3
ATTN_PAGED_4D_CACHE_RANK = 4
NATIVE_QUANT_OUTPUT_DTYPES = frozenset({"int8", "int4", "fp8", "fp8_e4m3", "fp8_e5m2"})
NATIVE_SMOOTH_SCALE_KEYS = (
    "smoothScalesOptional", "smooth_scales_optional", "smooth_scales", "smoothScales",
)
NATIVE_ATTENTION_LAYOUTS = frozenset({"BNSD", "BSND", "BNSD_NBSD", "BSH", "SBH", "TND"})
NATIVE_ATTN_MASK_KEYS = ("atten_mask", "attenMaskOptional", "attn_mask", "mask")
NATIVE_ATTN_BLOCK_TABLE_KEYS = ("block_table", "block_tables")
NATIVE_ATTN_SEQLEN_Q_KEYS = (
    "actual_seq_lengths", "actual_seq_qlen", "actual_seq_len_q", "cu_seqlens_q",
)
NATIVE_ATTN_SEQLEN_KV_KEYS = (
    "actual_seq_lengths_kv", "actual_seq_kvlen", "actual_seq_len_kv", "cu_seqlens_k",
)
NATIVE_DTYPE_CANONICAL = MappingProxyType({
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "fp8": "fp8_e4m3",
    "w8a8": "int8",
    "w4a8": "int4",
})


def _is_mapping(value: ReportValue) -> TypeGuard[_CallArguments]:
    return isinstance(value, Mapping)


def _is_sequence(value: ReportValue) -> TypeGuard[Sequence[ReportValue]]:
    return isinstance(value, Sequence)


def _array_or_none(value: ReportValue) -> Sequence[ReportValue] | None:
    if value is None or _is_sequence(value):
        return value
    if _is_mapping(value):
        return tuple(value)
    raise TypeError(f"{type(value).__name__} is not iterable")


def _mapping(value: ReportValue, reason: str) -> dict[str, ReportValue]:
    if not _is_mapping(value):
        raise ModelingError(reason)
    return dict(value)


def _text(value: ReportValue, reason: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(reason)
    return value.strip()


def _positive_integer(value: ReportValue, reason: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelingError(reason)
    return value


def _nonnegative_integer(value: ReportValue, reason: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(reason)
    return value


def _signed_integer(value: ReportValue, reason: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelingError(reason)
    return value


def _dtype(value: ReportValue, allowed: Set[str], reason: str) -> str:
    dtype = _text(value or NATIVE_DEFAULT_DTYPE, reason).lower()
    if dtype not in allowed:
        raise ModelingError(f"{reason}:{dtype}")
    dtype_bytes(dtype)
    return dtype


def _boolean(value: ReportValue, reason: str) -> bool:
    if not isinstance(value, bool):
        raise ModelingError(reason)
    return value


def _phase(value: ReportValue) -> str:
    phase = _text(value or "primitive", CANN_ERROR_CALL_PHASE_INVALID)
    if phase not in NATIVE_PHASES:
        raise ModelingError(CANN_ERROR_CALL_PHASE_UNSUPPORTED.format(phase=phase))
    return phase


def _shape(value: ReportValue, name: str) -> _Shape:
    if _is_mapping(value):
        value = value.get("shape")
    if isinstance(value, (str, bytes)) or not _is_sequence(value) or not value:
        raise ModelingError(CANN_ERROR_CALL_TENSOR_SHAPE_INVALID.format(name=name))
    shape = []
    for item in value:
        shape.append(_positive_integer(item, CANN_ERROR_CALL_TENSOR_SHAPE_INVALID.format(name=name)))
    return tuple(shape)


def _tensor(arguments: _CallArguments, *names: str) -> _TensorShape:
    tensors = arguments.get("tensors")
    if not _is_mapping(tensors):
        return None, None
    for name in names:
        raw = tensors.get(name)
        if raw is None:
            continue
        return name, _shape(raw, name)
    return None, None


def _canonical_dtype(dtype: str) -> str:
    return NATIVE_DTYPE_CANONICAL.get(dtype, dtype)


def _leading_batch_shape(shape: _Shape) -> _Shape:
    return shape[:-2] if len(shape) > 2 else ()


def _broadcast_batch_shape(left: _Shape, right: _Shape) -> _Shape:
    max_len = max(len(left), len(right))
    left_pad = (1,) * (max_len - len(left)) + left
    right_pad = (1,) * (max_len - len(right)) + right
    result = []
    for a, b in zip(left_pad, right_pad, strict=True):
        if a == b:
            result.append(a)
        elif a == 1:
            result.append(b)
        elif b == 1:
            result.append(a)
        else:
            raise ModelingError(CANN_ERROR_MATMUL_WEIGHT_BATCH_MISMATCH)
    return tuple(result)


def _parse_indexed_group_list(raw: Sequence[ReportValue]) -> tuple[int, ...]:
    pairs = []
    for item in raw:
        if (isinstance(item, (str, bytes))
                or not _is_sequence(item)
                or len(item) != GROUP_LIST_PAIR_LEN):
            raise ModelingError(CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID)
        expert_idx = _nonnegative_integer(
            item[0], CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID)
        count = _nonnegative_integer(
            item[1], CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID)
        pairs.append((expert_idx, count))
    return tuple(count for _, count in pairs)


def _expert_rows_and_semantics(arguments: _CallArguments) -> tuple[_Shape, str] | tuple[None, None]:
    attrs = arguments.get("attrs")
    attrs = attrs if _is_mapping(attrs) else {}
    if arguments.get("expert_rows") is not None:
        raw = arguments["expert_rows"]
        explicit_direct = True
    elif arguments.get("group_list") is not None:
        raw = arguments["group_list"]
        explicit_direct = False
    else:
        return None, None
    if isinstance(raw, (str, bytes)) or not _is_sequence(raw) or not raw:
        raise ModelingError(CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID)
    if explicit_direct:
        values = tuple(_nonnegative_integer(
            value, CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID) for value in raw)
        counts, semantics = values, "direct_counts"
    else:
        raw_type = arguments.get("group_list_type", attrs.get("group_list_type"))
        if raw_type is not None:
            list_type = _nonnegative_integer(
                raw_type, CANN_ERROR_GROUPED_MATMUL_GROUP_LIST_TYPE_INVALID)
            if list_type not in (
                GROUP_LIST_TYPE_CUMULATIVE,
                GROUP_LIST_TYPE_COUNTS,
                GROUP_LIST_TYPE_INDEX_COUNT,
            ):
                raise ModelingError(CANN_ERROR_GROUPED_MATMUL_GROUP_LIST_TYPE_INVALID)
        else:
            list_type = None
        if list_type == GROUP_LIST_TYPE_INDEX_COUNT:
            counts, semantics = _parse_indexed_group_list(raw), "indexed_counts"
        else:
            values = tuple(_nonnegative_integer(
                value, CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID) for value in raw)
            monotonic = len(values) > 1 and all(
                values[idx] >= values[idx - 1] for idx in range(1, len(values))
            )
            if list_type == GROUP_LIST_TYPE_CUMULATIVE:
                if not monotonic and len(values) > 1:
                    raise ModelingError(CANN_ERROR_GROUPED_MATMUL_GROUP_LIST_NON_MONOTONIC)
                counts = tuple(
                    values[0] if idx == 0 else values[idx] - values[idx - 1]
                    for idx in range(len(values))
                )
                semantics = "cumulative_offsets"
            elif list_type == GROUP_LIST_TYPE_COUNTS or not monotonic:
                counts, semantics = values, "direct_counts"
            else:
                counts = tuple(
                    values[0] if idx == 0 else values[idx] - values[idx - 1]
                    for idx in range(len(values))
                )
                semantics = "cumulative_offsets"
    if not any(counts):
        raise ModelingError(CANN_ERROR_GROUPED_MATMUL_REQUIRES_ACTIVE_EXPERT)
    return counts, semantics


def _expert_rows(arguments: _CallArguments) -> _Shape | None:
    rows, _ = _expert_rows_and_semantics(arguments)
    return rows


def _grouped_matmul_axis(arguments: _CallArguments) -> int:
    attrs = arguments.get("attrs")
    attrs = attrs if _is_mapping(attrs) else {}
    raw = arguments.get("group_type", attrs.get("group_type", GROUP_TYPE_M))
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ModelingError(CANN_ERROR_GROUPED_MATMUL_GROUP_TYPE_INVALID)
    return raw


def _tensor_layout(arguments: _CallArguments, *names: str) -> str:
    tensors = arguments.get("tensors")
    if _is_mapping(tensors):
        for name in names:
            raw = tensors.get(name)
            if _is_mapping(raw) and raw.get("layout") is not None:
                return str(raw["layout"]).strip().upper()
    return ""


def _optional_tensor_shape(arguments: _CallArguments, *names: str) -> _TensorShape:
    tensors = arguments.get("tensors")
    if not _is_mapping(tensors):
        return None, None
    for name in names:
        raw = tensors.get(name)
        if raw is None:
            continue
        if _is_mapping(raw) and raw.get("shape") is None:
            continue
        return name, _shape(raw, name)
    return None, None


def _matrix_geometry(arguments: _CallArguments, kind: str, symbol: str = "") -> tuple[int, int, int, int, int, TensorLayout]:
    """Return ``(m, n, k, groups, group_type, weight_layout)`` for one standalone matrix ABI."""
    attrs = arguments.get("attrs")
    attrs = attrs if _is_mapping(attrs) else {}
    _, x_shape = _tensor(arguments, "x", "input", "activation", "a")
    _, w_shape = _tensor(arguments, "weight", "w", "b")
    _, out_shape = _optional_tensor_shape(arguments, "out", "output", "y")
    if x_shape is None and arguments.get("x_shape") is not None:
        x_shape = _shape(arguments["x_shape"], "x_shape")
    if w_shape is None and arguments.get("weight_shape") is not None:
        w_shape = _shape(arguments["weight_shape"], "weight_shape")
    transpose_a = bool(arguments.get("transpose_a", attrs.get("transpose_a", False)))
    transpose_b = bool(arguments.get("transpose_b", attrs.get("transpose_b", False)))
    x_batch_dims: _Shape = ()
    m: int | None = None
    k: int | None = None
    shape = arguments.get("shape")
    if x_shape is None and shape is not None:
        shape = _shape(shape, "shape")
        if len(shape) != MATMUL_SHAPE_DIMS:
            raise ModelingError(CANN_ERROR_MATMUL_SHAPE_REQUIRES_M_N_K)
        m, n, k = shape
        shape = None
    else:
        n = None
    if x_shape is not None:
        if len(x_shape) < MATRIX_MIN_RANK:
            raise ModelingError(CANN_ERROR_MATMUL_REQUIRES_RANK_AT_LEAST_TWO_ACTIVATION)
        x_batch_dims = _leading_batch_shape(x_shape)
        m, k = (x_shape[-1], x_shape[-2]) if transpose_a else x_shape[-2:]
    w_batch_dims: _Shape = ()
    weight_count = 1
    w_layout = _tensor_layout(arguments, "weight", "w", "b")
    is_nz_weight = w_layout == "FRACTAL_NZ" or (
        str(symbol).endswith("WeightNz")
        and w_shape is not None
        and len(w_shape) >= NZ_WEIGHT_MIN_RANK
    )
    if w_shape is not None:
        if is_nz_weight:
            if len(w_shape) < NZ_WEIGHT_MIN_RANK:
                raise ModelingError(CANN_ERROR_MATMUL_NZ_WEIGHT_REQUIRES_RANK_AT_LEAST_FOUR)
            w_batch_dims = w_shape[:-NZ_WEIGHT_MIN_RANK]
            weight_count = math.prod(w_batch_dims) if w_batch_dims else 1
            c1, r1, r0, c0 = w_shape[-NZ_WEIGHT_MIN_RANK:]
            padded_r, padded_c = r1 * r0, c1 * c0
            padded_n, padded_k = (padded_r, padded_c) if transpose_b else (padded_c, padded_r)
            if k is not None and k > padded_k:
                raise ModelingError(CANN_ERROR_MATMUL_WEIGHT_K_DIMENSION_MISMATCH)
            k = padded_k if k is None else k
            if out_shape is not None:
                if len(out_shape) < MATRIX_MIN_RANK:
                    raise ModelingError(CANN_ERROR_MATMUL_REQUIRES_RANK_AT_LEAST_TWO_OUTPUT)
                out_n = out_shape[-1]
                if out_n > padded_n:
                    raise ModelingError(CANN_ERROR_MATMUL_WEIGHT_N_DIMENSION_MISMATCH)
                n = out_n
            else:
                n = padded_n
        else:
            if len(w_shape) < MATRIX_MIN_RANK:
                raise ModelingError(CANN_ERROR_MATMUL_REQUIRES_RANK_AT_LEAST_TWO_WEIGHT)
            w_batch_dims = _leading_batch_shape(w_shape)
            weight_count = math.prod(w_batch_dims) if w_batch_dims else 1
            first, second = w_shape[-2:]
            n = first if transpose_b else second
            weight_k = second if transpose_b else first
            if k is not None and weight_k != k:
                raise ModelingError(CANN_ERROR_MATMUL_WEIGHT_K_DIMENSION_MISMATCH)
            k = weight_k if k is None else k
    group_type = _grouped_matmul_axis(arguments) if kind == NATIVE_GROUPED_KIND else GROUP_TYPE_M
    rows = _expert_rows(arguments) if kind == NATIVE_GROUPED_KIND else None
    if rows is not None and group_type == GROUP_TYPE_K:
        k_grouped = sum(rows)
        if k is not None and k_grouped > k:
            raise ModelingError(CANN_ERROR_GROUPED_MATMUL_K_EXCEEDS_OPERAND)
        k = k_grouped
        groups = sum(1 for value in rows if value)
        batch = math.prod(x_batch_dims) if x_batch_dims else 1
    elif rows is not None:
        m, groups = sum(rows), sum(1 for value in rows if value)
        batch = 1
    elif kind == NATIVE_GROUPED_KIND:
        batch = math.prod(x_batch_dims) if x_batch_dims else 1
        groups = _positive_integer(
            arguments.get("groups", weight_count),
            CANN_ERROR_GROUPED_MATMUL_REQUIRES_POSITIVE_GROUPS)
        if weight_count not in (1, groups):
            raise ModelingError(CANN_ERROR_GROUPED_MATMUL_WEIGHT_GROUP_MISMATCH)
    else:
        out_batch = _broadcast_batch_shape(x_batch_dims, w_batch_dims)
        batch = math.prod(out_batch) if out_batch else 1
        groups = max(1, weight_count)
    m = _positive_integer(arguments.get("m", m),
                          CANN_ERROR_MATMUL_REQUIRES_POSITIVE_M) * batch
    n = _positive_integer(arguments.get("n", n),
                          CANN_ERROR_MATMUL_REQUIRES_POSITIVE_N)
    k = _positive_integer(arguments.get("k", k),
                          CANN_ERROR_MATMUL_REQUIRES_POSITIVE_K)
    weight_layout = parse_tensor_layout("FRACTAL_NZ" if is_nz_weight else (w_layout or "ND"))
    return m, n, k, groups, group_type, weight_layout


def _default_matrix_output_dtype(activation: str, weight: str) -> str:
    floats = [_canonical_dtype(d) for d in (activation, weight) if d in NATIVE_VECTOR_DTYPES]
    if not floats:
        return NATIVE_DEFAULT_DTYPE
    if "fp32" in floats:
        return "fp32"
    if all(d == "fp16" for d in floats):
        return "fp16"
    return NATIVE_DEFAULT_DTYPE


def _quant_spec(symbol: str, kind: str, arguments: _CallArguments) -> tuple[QuantSpec, str]:
    from mindie_agent.sim.schema.model_types import QuantSpec
    quantized = kind == NATIVE_GROUPED_KIND or "QuantBatchMatmul" in symbol
    activation = _dtype(
        arguments.get("activation_dtype") or arguments.get("dtype")
        or _optional_tensor_dtype(
            arguments, ("x", "input", "a"), NATIVE_MATRIX_DTYPES,
            CANN_ERROR_CALL_ACTIVATION_DTYPE_UNSUPPORTED)
        or ("int8" if quantized else NATIVE_DEFAULT_DTYPE),
        NATIVE_MATRIX_DTYPES, CANN_ERROR_CALL_ACTIVATION_DTYPE_UNSUPPORTED)
    default_weight = ("int8" if quantized and activation == "int8"
                      else activation)
    weight = _dtype(
        arguments.get("weight_dtype")
        or _optional_tensor_dtype(
            arguments, ("weight", "w", "b"), NATIVE_MATRIX_DTYPES,
            CANN_ERROR_CALL_WEIGHT_DTYPE_UNSUPPORTED)
        or default_weight,
        NATIVE_MATRIX_DTYPES, CANN_ERROR_CALL_WEIGHT_DTYPE_UNSUPPORTED)
    output = _dtype(
        arguments.get("output_dtype")
        or _optional_tensor_dtype(
            arguments, ("output", "out", "y"), NATIVE_VECTOR_DTYPES,
            CANN_ERROR_CALL_OUTPUT_DTYPE_UNSUPPORTED)
        or _default_matrix_output_dtype(activation, weight),
        NATIVE_VECTOR_DTYPES, CANN_ERROR_CALL_OUTPUT_DTYPE_UNSUPPORTED)
    return QuantSpec(
        name=_GROUPED_RECIPE if kind == NATIVE_GROUPED_KIND
        else _QUANT_RECIPE if quantized else _MATRIX_RECIPE,
        weight_format=weight, activation_format=activation,
        output_format=output), activation


def _build_matrix(arguments: _CallArguments, symbol: str, kind: str, recipe: str, family: str) -> tuple[OpSpec, int]:
    from dataclasses import replace

    from mindie_agent.sim.catalog.ops import gemm_op
    m, n, k, groups, group_type, weight_layout = _matrix_geometry(
        arguments, kind, symbol=symbol,
    )
    quant, activation = _quant_spec(symbol, kind, arguments)
    rows, group_encoding = _expert_rows_and_semantics(arguments) if kind == NATIVE_GROUPED_KIND else (None, "none")
    encoding: Literal["key_value", "cumsum", "count", "none"] = (
        "key_value" if group_encoding == "indexed_counts" else
        "cumsum" if group_encoding == "cumulative_offsets" else "count" if rows is not None else "none"
    )
    grouped = kind == NATIVE_GROUPED_KIND
    execution = OpExecutionContract(
        lowering=OpLoweringContract(
            api=Slot.of(symbol), aclnn_symbol=Slot.of(SymbolName(symbol)), program_kind=Slot.of("matmul"),
            matrix_groups=Slot.of(groups), matrix_group_rows=tuple(rows or ()),
            matrix_mapping_domain=Slot.of("k" if group_type == GROUP_TYPE_K else "aggregate_experts")
            if grouped else EMPTY_SLOT,
            matrix_weight_bank_groups=Slot.of(1 if group_type == GROUP_TYPE_K else int(groups)),
        ),
        matrix=Slot.of(MatrixExecutionDeclaration(
            group_list_values=Slot.of(tuple(rows)) if rows is not None else EMPTY_SLOT,
            grouped=Slot.of(GroupedMatrixParams(
                group_rows=tuple(rows or ()), allocated_rows=m, group_list_type=encoding,
            )) if grouped else EMPTY_SLOT,
        )),
        moe=OpMoeContract(
            routing_basis=Slot.of("probability_moments") if grouped else EMPTY_SLOT,
            expected_active_experts=Slot.of(float(groups)) if grouped else EMPTY_SLOT,
        ),
    )
    # K-axis grouped matmul reads X[M, K_total] and W[K_total, N] once while
    # emitting one [M, N] output matrix per active group.
    weight_banks = 1 if group_type == GROUP_TYPE_K else groups
    op = gemm_op(
        op_id=CANN_CALL_OP_ID, deps=(), stage=0, layer=0, requests=(),
        m=m, n=n, k=k, quant=quant, category="linear",
        phase=_phase(arguments.get("phase")), recipe=recipe, family=family,
        weight_count=weight_banks, activation_dtype=activation, execution=execution,
        quant_contract=OpQuantContract(weight_layout=Slot.of(weight_layout)),
    )
    op = op.with_execution(replace(
        op.execution, lowering=replace(op.execution.lowering, matrix_groups=Slot.of(groups)),
    ))
    op = op.with_semantics(LinearSemantics(
        group_mode="grouped" if grouped else "none", group_list_encoding=encoding,
        act_quant=QuantPlaneSpec("unquantized", DTypeCode(_canonical_dtype(activation))),
        weight_quant=QuantPlaneSpec("unquantized", DTypeCode(_canonical_dtype(quant.weight_format))),
        output_quant=QuantPlaneSpec("unquantized", DTypeCode(_canonical_dtype(quant.output_format))),
    ))
    if group_type == GROUP_TYPE_K:
        out_bytes = float(groups * m * n) * dtype_bytes(quant.output_format)
        op = replace(op, mte3_bytes=out_bytes, hbm_bytes=op.mte2_bytes + out_bytes)
    return op, groups


def _optional_tensor_dtype(arguments: _CallArguments, names: Sequence[str], allowed: Set[str], reason: str) -> str | None:
    tensors = arguments.get("tensors")
    if _is_mapping(tensors):
        for name in names:
            raw = tensors.get(name)
            if _is_mapping(raw) and raw.get("dtype"):
                return _dtype(raw["dtype"], allowed, reason)
    return None


def _tensor_dtype(arguments: _CallArguments, names: Sequence[str], fallback: str) -> str:
    tensors = arguments.get("tensors")
    if _is_mapping(tensors):
        for name in names:
            raw = tensors.get(name)
            if _is_mapping(raw) and raw.get("dtype"):
                return _dtype(raw["dtype"], NATIVE_VECTOR_DTYPES,
                              CANN_ERROR_CALL_TENSOR_DTYPE_UNSUPPORTED)
    return _dtype(arguments.get("dtype", fallback), NATIVE_VECTOR_DTYPES,
                  CANN_ERROR_CALL_DTYPE_UNSUPPORTED)


def _vector_tensor_shape(arguments: _CallArguments) -> _TensorShape:
    name, shape = _tensor(arguments, "x", "input", "src", "self", "dst", "output")
    if name is not None and shape is not None:
        return name, shape
    for key in ("x_shape", "shape"):
        if arguments.get(key) is not None:
            return key, _shape(arguments[key], key)
    return None, None


def _vector_geometry(arguments: _CallArguments, *, kind: str = "") -> tuple[int, int]:
    _, shape = _vector_tensor_shape(arguments)
    if shape is not None:
        if kind in {"rmsnorm", "add_rmsnorm"}:
            _, gamma_shape = _tensor(arguments, "gamma", "weight")
            if gamma_shape is not None:
                norm_rank = len(gamma_shape)
                if norm_rank > len(shape) or shape[-norm_rank:] != gamma_shape:
                    raise ModelingError(CANN_ERROR_RMSNORM_GAMMA_SHAPE_MISMATCH)
                default_rows = math.prod(shape[:-norm_rank]) if len(shape) > norm_rank else 1
                default_cols = math.prod(gamma_shape)
            else:
                default_rows = math.prod(shape[:-1]) if len(shape) > 1 else 1
                default_cols = shape[-1]
        else:
            default_rows = math.prod(shape[:-1]) if len(shape) > 1 else 1
            default_cols = shape[-1]
        rows = arguments.get("rows", arguments.get("tokens", default_rows))
        columns = arguments.get(
            "columns", arguments.get(
                "cols", arguments.get(
                    "hidden", arguments.get("width", default_cols))))
        return _positive_integer(rows, CANN_ERROR_VECTOR_REQUIRES_POSITIVE_ROWS), \
            _positive_integer(columns, CANN_ERROR_VECTOR_REQUIRES_POSITIVE_COLUMNS)
    if "elements" in arguments:
        elements = _positive_integer(arguments["elements"],
                                     CANN_ERROR_VECTOR_REQUIRES_POSITIVE_ELEMENTS)
        return 1, elements
    return (_positive_integer(arguments.get("rows", arguments.get("tokens")),
                              CANN_ERROR_VECTOR_REQUIRES_POSITIVE_ROWS),
            _positive_integer(arguments.get(
                "columns", arguments.get("cols", arguments.get(
                    "hidden", arguments.get("width")))),
                CANN_ERROR_VECTOR_REQUIRES_POSITIVE_COLUMNS))


def _swiglu_geometry(arguments: _CallArguments) -> tuple[int, int, tuple[int, int]]:
    attrs = arguments.get("attrs")
    attrs = attrs if _is_mapping(attrs) else {}
    _, raw_shape = _tensor(arguments, "x", "input")
    if raw_shape is None:
        for key in ("x_shape", "shape"):
            if arguments.get(key) is not None:
                raw_shape = _shape(arguments[key], key)
                break
    if raw_shape is not None:
        raw_dim = attrs.get("dim", arguments.get("dim", -1))
        if isinstance(raw_dim, bool) or not isinstance(raw_dim, int):
            raise ModelingError(CANN_ERROR_SWIGLU_SPLIT_AXIS_INVALID)
        rank = len(raw_shape)
        axis = raw_dim + rank if raw_dim < 0 else raw_dim
        if axis < 0 or axis >= rank or raw_shape[axis] % SWIGLU_SPLIT_PARTS != 0:
            raise ModelingError(CANN_ERROR_SWIGLU_SPLIT_AXIS_INVALID)
        out_shape = tuple(
            dim // SWIGLU_SPLIT_PARTS if idx == axis else dim
            for idx, dim in enumerate(raw_shape)
        )
        out_rows = math.prod(out_shape[:-1]) if len(out_shape) > 1 else 1
        out_cols = out_shape[-1]
        return math.prod(raw_shape), math.prod(out_shape), (out_rows, out_cols)
    rows, columns = _vector_geometry(arguments, kind="swiglu")
    out_elements = rows * columns
    return SWIGLU_SPLIT_PARTS * out_elements, out_elements, (rows, columns)


def _broadcast_compatible(src_shape: _Shape, dst_shape: _Shape) -> bool:
    if len(src_shape) > len(dst_shape):
        return False
    offset = len(dst_shape) - len(src_shape)
    return all(
        src_dim == dst_shape[offset + idx] or src_dim == 1
        for idx, src_dim in enumerate(src_shape)
    )


class _VectorFields(TypedDict, total=False):
    input_format: str
    output_format: str
    copy_semantics: str
    activation_kind: str
    gate_layout: str
    reduction_width: int
    norm_has_weight: bool
    norm_has_residual: bool
    norm_gamma_dtype: str
    primary_output: str
    activation_scale_format: str
    activation_scale_shape: tuple[int, ...]
    activation_scale_bytes: float
    smooth_scales_dtype: str


_VectorWork = tuple[str, int, float, float, float, tuple[int, int], _VectorFields]


def _tensor_copy_work(arguments: _CallArguments) -> _VectorWork:
    dtype = _tensor_dtype(arguments, ("src", "x", "input", "self"),
                          NATIVE_DEFAULT_DTYPE)
    dst_dtype = _optional_tensor_dtype(
        arguments, ("self", "dst", "output", "out"), NATIVE_VECTOR_DTYPES,
        CANN_ERROR_INPLACE_COPY_OUTPUT_DTYPE_UNSUPPORTED)
    target = _dtype(arguments.get("output_dtype") or dst_dtype or dtype,
                    NATIVE_VECTOR_DTYPES,
                    CANN_ERROR_INPLACE_COPY_OUTPUT_DTYPE_UNSUPPORTED)
    _, src_shape = _tensor(arguments, "src", "x", "input")
    _, dst_shape = _tensor(arguments, "self", "dst", "output", "out")
    if src_shape is not None and dst_shape is not None:
        if not _broadcast_compatible(src_shape, dst_shape):
            raise ModelingError(CANN_ERROR_INPLACE_COPY_BROADCAST_MISMATCH)
        src_elements = math.prod(src_shape)
        dst_elements = math.prod(dst_shape)
        rows = math.prod(dst_shape[:-1]) if len(dst_shape) > 1 else 1
        columns = dst_shape[-1]
    else:
        rows, columns = _vector_geometry(arguments, kind="tensor_copy")
        src_elements = dst_elements = rows * columns
    read = src_elements * dtype_bytes(dtype)
    write = dst_elements * dtype_bytes(target)
    cast_ops = (CAST_OPS_PER_ELEM
                if _canonical_dtype(dtype) != _canonical_dtype(target) else 0.0)
    return dtype, dst_elements, cast_ops, read, write, (rows, columns), {
        "input_format": dtype, "output_format": target,
        "copy_semantics": "inplace_copy_into_destination"}


def _vector_work(kind: str, arguments: _CallArguments) -> _VectorWork:
    if kind == "swiglu":
        dtype = _tensor_dtype(arguments, ("x", "input", "gate"), NATIVE_DEFAULT_DTYPE)
        in_elements, out_elements, out_shape = _swiglu_geometry(arguments)
        act_bytes = dtype_bytes(dtype)
        read = in_elements * act_bytes
        write = out_elements * act_bytes
        return dtype, out_elements, SWIGLU_OPS_PER_ELEM, read, write, out_shape, {
            "activation_kind": "swiglu", "gate_layout": "gate_first"}
    if kind == "tensor_copy":
        return _tensor_copy_work(arguments)
    rows, columns = _vector_geometry(arguments, kind=kind)
    elements = rows * columns
    if kind == "rmsnorm":
        dtype = _tensor_dtype(arguments, ("x", "input", "gamma"), NATIVE_DEFAULT_DTYPE)
        gamma_dtype = _optional_tensor_dtype(
            arguments, ("gamma", "weight"), NATIVE_VECTOR_DTYPES,
            CANN_ERROR_CALL_TENSOR_DTYPE_UNSUPPORTED) or dtype
        act_bytes = dtype_bytes(dtype)
        gamma_bytes = columns * dtype_bytes(gamma_dtype)
        read = elements * act_bytes + gamma_bytes
        write = elements * act_bytes + rows * dtype_bytes("fp32")
        return dtype, elements, RMSNORM_OPS_PER_ELEM, read, write, (rows, columns), {
            "reduction_width": columns, "norm_has_weight": True,
            "norm_gamma_dtype": gamma_dtype}
    if kind == "add_rmsnorm":
        dtype = _tensor_dtype(arguments, ("x", "residual", "gamma"),
                              NATIVE_DEFAULT_DTYPE)
        gamma_dtype = _optional_tensor_dtype(
            arguments, ("gamma", "weight"), NATIVE_VECTOR_DTYPES,
            CANN_ERROR_CALL_TENSOR_DTYPE_UNSUPPORTED) or dtype
        residual_dtype = _optional_tensor_dtype(
            arguments, ("residual",), NATIVE_VECTOR_DTYPES,
            CANN_ERROR_CALL_TENSOR_DTYPE_UNSUPPORTED) or dtype
        act_bytes = dtype_bytes(dtype)
        res_bytes = dtype_bytes(residual_dtype)
        read = elements * (act_bytes + res_bytes) + columns * dtype_bytes(gamma_dtype)
        write = elements * (act_bytes + res_bytes) + rows * dtype_bytes("fp32")
        return dtype, elements, ADD_RMSNORM_OPS_PER_ELEM, read, write, (rows, columns), {
            "reduction_width": columns, "norm_has_weight": True,
            "norm_has_residual": True, "norm_gamma_dtype": gamma_dtype}
    if kind == "quantize":
        dtype = _tensor_dtype(arguments, ("x", "input"), NATIVE_DEFAULT_DTYPE)
        output = _dtype(
            arguments.get("output_dtype")
            or _optional_tensor_dtype(
                arguments, ("y", "out", "output"), NATIVE_QUANT_OUTPUT_DTYPES,
                CANN_ERROR_DYNAMIC_QUANT_OUTPUT_DTYPE_UNSUPPORTED)
            or "int8",
            NATIVE_QUANT_OUTPUT_DTYPES,
            CANN_ERROR_DYNAMIC_QUANT_OUTPUT_DTYPE_UNSUPPORTED)
        _, smooth_shape = _tensor(arguments, *NATIVE_SMOOTH_SCALE_KEYS)
        if smooth_shape is None:
            for key in NATIVE_SMOOTH_SCALE_KEYS:
                if arguments.get(key) is not None:
                    smooth_shape = _shape(arguments[key], key)
                    break
        smooth_read = 0.0
        smooth_dtype = None
        if smooth_shape is not None:
            if smooth_shape[-1] != columns:
                raise ModelingError(CANN_ERROR_DYNAMIC_QUANT_SMOOTH_SCALES_SHAPE_MISMATCH)
            smooth_dtype = _optional_tensor_dtype(
                arguments, NATIVE_SMOOTH_SCALE_KEYS, NATIVE_VECTOR_DTYPES,
                CANN_ERROR_CALL_TENSOR_DTYPE_UNSUPPORTED) or dtype
            smooth_read = math.prod(smooth_shape) * dtype_bytes(smooth_dtype)
        read = elements * dtype_bytes(dtype) + smooth_read
        scale_bytes = float(rows * dtype_bytes("fp32"))
        write = elements * dtype_bytes(output) + scale_bytes
        ops_per_elem = DYNAMIC_QUANT_OPS_PER_ELEM + (
            DYNAMIC_QUANT_SMOOTH_OPS_PER_ELEM if smooth_shape is not None else 0
        )
        extra: _VectorFields = {
            "input_format": dtype, "output_format": output,
            "primary_output": "payload",
            "activation_scale_format": "fp32", "activation_scale_shape": (rows,),
            "activation_scale_bytes": scale_bytes,
        }
        if smooth_dtype is not None:
            extra["smooth_scales_dtype"] = smooth_dtype
        return dtype, elements, ops_per_elem, read, write, (rows, columns), extra
    raise ModelingError(CANN_ERROR_VECTOR_KIND_UNSUPPORTED.format(kind=kind))


def _build_vector(arguments: _CallArguments, symbol: str, vector_kind: str, recipe: str, family: str) -> OpSpec:
    from mindie_agent.sim.catalog.ops import vector_op
    dtype, elements, ops_per_element, read, write, shape, extra = _vector_work(
        vector_kind, arguments)
    returns = ("activation_scales",) if vector_kind == "quantize" else ()
    pointwise = OpPointwiseContract(
        activation=Slot.of("swiglu") if vector_kind == "swiglu" else EMPTY_SLOT,
        reduction_width=Slot.of(extra["reduction_width"]) if "reduction_width" in extra else EMPTY_SLOT,
        norm_has_weight=Slot.of(True) if vector_kind in {"rmsnorm", "add_rmsnorm"} else EMPTY_SLOT,
    )
    op = vector_op(
        op_id=CANN_CALL_OP_ID, deps=(), stage=0, layer=0, requests=(),
        elements=elements, ops_per_element=ops_per_element, dtype=dtype,
        family=family, phase=_phase(arguments.get("phase")), recipe=recipe,
        shape=Slot.of(shape), read_bytes_override=Slot.of(float(read)),
        write_bytes_override=Slot.of(float(write)), returns=returns,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(api=Slot.of(symbol), aclnn_symbol=Slot.of(SymbolName(symbol))),
            pointwise=pointwise,
        ),
        ports=OpPortContract(primary_output=Slot.of(PortName("payload")) if returns else EMPTY_SLOT),
        quant_contract=OpQuantContract(
            input_format=Slot.of(parse_numeric_format(extra["input_format"])) if "input_format" in extra else EMPTY_SLOT,
            output_format=Slot.of(parse_numeric_format(extra["output_format"])) if "output_format" in extra else EMPTY_SLOT,
            activation_scale_format=Slot.of("fp32") if returns else EMPTY_SLOT,
            activation_scale_shape=Slot.of(extra["activation_scale_shape"]) if "activation_scale_shape" in extra else EMPTY_SLOT,
            activation_scale_bytes=Slot.of(extra["activation_scale_bytes"]) if "activation_scale_bytes" in extra else EMPTY_SLOT,
        ),
    )
    if vector_kind in {"swiglu", "rmsnorm", "add_rmsnorm"}:
        return op.with_semantics(NormPointwiseSemantics(
            op_kind="rmsnorm" if vector_kind == "rmsnorm" else
            "add_rmsnorm" if vector_kind == "add_rmsnorm" else "pointwise",
            eps=EMPTY_SLOT, gamma_offset=0.0, has_weight=pointwise.norm_has_weight.value_or(False),
            has_norm_bias=False, residual_order="pre_add_emit_both" if vector_kind == "add_rmsnorm" else "none",
            gated_norm_order="none", variance_reduction=EMPTY_SLOT,
            activation=ActivationScalarSpec("swiglu" if vector_kind == "swiglu" else "none"), cast_spec=EMPTY_SLOT,
        ))
    return op


def _first_integer(arguments: _CallArguments, *names: str, default: int | None = None) -> ReportValue:
    for name in names:
        if arguments.get(name) is not None:
            return arguments[name]
    return default


def _decode_attention_tensor(shape: _Shape, layout: str | None, *, role: str, expected_heads: int | None = None, head_dim: int | None = None) -> tuple[int, int, int, int]:
    """Decode ``(batch, heads, tokens, dim)`` honoring CANN ``input_layout``."""
    if layout is None:
        if len(shape) == ATTN_BATCHED_RANK:
            batch, heads, tokens, dim = shape
            return batch, heads, tokens, dim
        if len(shape) == ATTN_UNBATCHED_RANK:
            heads, tokens, dim = shape
            return 1, heads, tokens, dim
        raise ModelingError(CANN_ERROR_ATTENTION_ROLE_REQUIRES_RANK_THREE_OR_FOUR.format(role=role))
    if layout in {"BNSD", "BNSD_NBSD"}:
        if len(shape) != ATTN_BATCHED_RANK:
            raise ModelingError(CANN_ERROR_ATTENTION_ROLE_LAYOUT_RANK_MISMATCH.format(role=role, layout=layout))
        batch, heads, tokens, dim = shape
        return batch, heads, tokens, dim
    if layout == "BSND":
        if len(shape) != ATTN_BATCHED_RANK:
            raise ModelingError(CANN_ERROR_ATTENTION_ROLE_LAYOUT_RANK_MISMATCH.format(role=role, layout=layout))
        batch, tokens, heads, dim = shape
        return batch, heads, tokens, dim
    if layout == "TND":
        if len(shape) != ATTN_UNBATCHED_RANK:
            raise ModelingError(CANN_ERROR_ATTENTION_ROLE_LAYOUT_RANK_MISMATCH.format(role=role, layout=layout))
        tokens, heads, dim = shape
        return 1, heads, tokens, dim
    if layout in {"BSH", "SBH"}:
        if len(shape) != ATTN_UNBATCHED_RANK:
            raise ModelingError(CANN_ERROR_ATTENTION_ROLE_LAYOUT_RANK_MISMATCH.format(role=role, layout=layout))
        batch, tokens, hidden = shape if layout == "BSH" else (shape[1], shape[0], shape[2])
        if expected_heads is not None:
            if hidden % expected_heads != 0:
                raise ModelingError(CANN_ERROR_ATTENTION_ROLE_HIDDEN_NOT_DIVISIBLE_BY_HEADS.format(role=role))
            return batch, expected_heads, tokens, hidden // expected_heads
        if head_dim is not None and hidden % head_dim == 0:
            return batch, hidden // head_dim, tokens, head_dim
        raise ModelingError(CANN_ERROR_ATTENTION_ROLE_REQUIRES_HEAD_NUM_FOR_LAYOUT.format(role=role, layout=layout))
    raise ModelingError(CANN_ERROR_ATTENTION_LAYOUT_UNSUPPORTED.format(layout=layout))


def _extract_block_table_shape(arguments: _CallArguments, attrs: _CallArguments) -> _Shape | None:
    tensors = arguments.get("tensors")
    for source in (tensors, attrs, arguments):
        if not _is_mapping(source):
            continue
        for key in NATIVE_ATTN_BLOCK_TABLE_KEYS:
            raw = source.get(key)
            if raw is None:
                continue
            if _is_mapping(raw):
                if raw.get("shape") is not None:
                    return _shape(raw["shape"], key)
                vals = raw.get("values")
                if _is_sequence(vals) and vals and _is_sequence(vals[0]):
                    return (len(vals), len(vals[0]))
                return (1, 1)
            if _is_sequence(raw) and not isinstance(raw, (str, bytes)) and raw:
                if _is_sequence(raw[0]) and not isinstance(raw[0], (str, bytes)):
                    return (len(raw), len(raw[0]))
                return (1, len(raw))
    return None


def _decode_paged_cache_tensor(
    shape: _Shape, *, role: str, head_dim: int, expected_kv_heads: int | None,
    declared_block_size: int | None, has_block_table: bool,
) -> tuple[int, int, int, int] | None:
    """Decode vLLM-Ascend 3D packed ``[pages, block, kv_heads*D]`` or 4D paged cache."""
    if len(shape) == ATTN_PAGED_CACHE_RANK:
        num_pages, page_size, packed_width = shape
        if not has_block_table and (declared_block_size is None or page_size != declared_block_size):
            return None
        if declared_block_size is not None and page_size != declared_block_size:
            raise ModelingError(CANN_ERROR_ATTENTION_ROLE_PAGED_BLOCK_SIZE_MISMATCH.format(role=role))
        if role == "key":
            if expected_kv_heads is not None:
                if packed_width != expected_kv_heads * head_dim:
                    raise ModelingError(CANN_ERROR_ATTENTION_KEY_GEOMETRY_MISMATCH)
                kv_heads, dim = expected_kv_heads, head_dim
            elif packed_width % head_dim == 0:
                kv_heads, dim = packed_width // head_dim, head_dim
            else:
                raise ModelingError(CANN_ERROR_ATTENTION_KEY_GEOMETRY_MISMATCH)
        else:
            if expected_kv_heads is None or packed_width % expected_kv_heads != 0:
                raise ModelingError(CANN_ERROR_ATTENTION_VALUE_GEOMETRY_MISMATCH)
            kv_heads, dim = expected_kv_heads, packed_width // expected_kv_heads
        return num_pages, page_size, kv_heads, dim
    if len(shape) == ATTN_PAGED_4D_CACHE_RANK and has_block_table:
        num_pages, page_size, kv_heads, dim = shape
        if declared_block_size is not None and page_size != declared_block_size:
            raise ModelingError(CANN_ERROR_ATTENTION_ROLE_PAGED_BLOCK_SIZE_MISMATCH.format(role=role))
        if role == "key" and dim != head_dim:
            raise ModelingError(CANN_ERROR_ATTENTION_KEY_GEOMETRY_MISMATCH)
        if expected_kv_heads is not None and kv_heads != expected_kv_heads:
            raise ModelingError(CANN_ERROR_ATTENTION_ROLE_GEOMETRY_MISMATCH.format(role=role))
        return num_pages, page_size, kv_heads, dim
    return None


def _extract_int_sequence(arguments: _CallArguments, attrs: _CallArguments, keys: Sequence[str]) -> _Shape | None:
    tensors = arguments.get("tensors")
    for source in (attrs, arguments, tensors):
        if not _is_mapping(source):
            continue
        for key in keys:
            raw = source.get(key)
            if raw is None:
                continue
            if _is_mapping(raw):
                raw = raw.get("values", raw.get("data"))
            if isinstance(raw, (str, bytes)) or not _is_sequence(raw) or not raw:
                continue
            return tuple(_nonnegative_integer(v, CANN_ERROR_ATTENTION_KEY_INVALID.format(key=key)) for v in raw)
    return None


def _difference_cumulative(values: _Shape, reason: str) -> _Shape:
    if any(values[idx] < values[idx - 1] for idx in range(1, len(values))):
        raise ModelingError(reason)
    return tuple(
        values[0] if idx == 0 else values[idx] - values[idx - 1]
        for idx in range(len(values))
    )


def _attention_request_pairs(arguments: _CallArguments, attrs: _CallArguments, *, layout: str | None, paged: bool, batch: int, query_tokens: int, key_tokens: int) -> tuple[tuple[int, int], ...] | None:
    """Resolve per-request ``((q_len, kv_len), ...)`` pairs for packed TND or batched calls."""
    raw_q = _extract_int_sequence(arguments, attrs, NATIVE_ATTN_SEQLEN_Q_KEYS)
    raw_kv = _extract_int_sequence(arguments, attrs, NATIVE_ATTN_SEQLEN_KV_KEYS)
    if raw_q is None and raw_kv is None:
        return None
    if layout == "TND":
        raw_q = raw_q if raw_q is not None else raw_kv
        raw_kv = raw_kv if raw_kv is not None else raw_q
        assert raw_q is not None and raw_kv is not None
        if len(raw_q) != len(raw_kv):
            raise ModelingError(CANN_ERROR_ATTENTION_SEQLEN_COUNT_MISMATCH)
        q_lens = _difference_cumulative(raw_q, CANN_ERROR_ATTENTION_SEQLEN_Q_NON_MONOTONIC)
        if sum(q_lens) != query_tokens:
            raise ModelingError(CANN_ERROR_ATTENTION_SEQLEN_Q_TOTAL_MISMATCH)
        if paged:
            kv_lens = raw_kv
        else:
            kv_lens = _difference_cumulative(raw_kv, CANN_ERROR_ATTENTION_SEQLEN_KV_NON_MONOTONIC)
            if sum(kv_lens) != key_tokens:
                raise ModelingError(CANN_ERROR_ATTENTION_SEQLEN_KV_TOTAL_MISMATCH)
        return tuple(zip(q_lens, kv_lens, strict=True))
    if raw_q is None:
        q_lens = (query_tokens,) * batch
    else:
        q_lens = raw_q * batch if len(raw_q) == 1 and batch > 1 else raw_q
        if len(q_lens) != batch:
            raise ModelingError(CANN_ERROR_ATTENTION_SEQLEN_COUNT_MISMATCH)
        if any(value > query_tokens for value in q_lens):
            raise ModelingError(CANN_ERROR_ATTENTION_SEQLEN_Q_EXCEEDS_TENSOR)
    if raw_kv is None:
        kv_lens = (key_tokens,) * batch
    else:
        kv_lens = raw_kv * batch if len(raw_kv) == 1 and batch > 1 else raw_kv
        if len(kv_lens) != batch:
            raise ModelingError(CANN_ERROR_ATTENTION_SEQLEN_COUNT_MISMATCH)
        if not paged and any(value > key_tokens for value in kv_lens):
            raise ModelingError(CANN_ERROR_ATTENTION_SEQLEN_KV_EXCEEDS_TENSOR)
    return tuple(zip(q_lens, kv_lens, strict=True))


def _sum_ints(lo: int, hi: int) -> int:
    return (hi - lo + 1) * (lo + hi) // 2 if lo <= hi else 0


def _band_visible_pairs(
    query_tokens: int, key_tokens: int, *,
    pre_tokens: int, next_tokens: int, top_left: bool = False,
) -> int:
    """Exact O(1) visible query-key pair count for CANN band sparse attention."""
    if query_tokens <= 0 or key_tokens <= 0:
        return 0
    shift = 0 if top_left else (key_tokens - query_tokens)
    lo_off = shift - pre_tokens
    hi_off = shift + next_tokens
    if hi_off < lo_off:
        return 0
    q_lo = max(0, -hi_off)
    q_hi = min(query_tokens - 1, key_tokens - 1 - lo_off)
    if q_lo > q_hi:
        return 0
    uncapped_end = min(q_hi, key_tokens - 1 - hi_off)
    hi_sum = (
        _sum_ints(q_lo, uncapped_end) + (uncapped_end - q_lo + 1) * hi_off
        if q_lo <= uncapped_end else 0
    )
    capped_start = max(q_lo, key_tokens - hi_off)
    if capped_start <= q_hi:
        hi_sum += (q_hi - capped_start + 1) * (key_tokens - 1)
    pos_start = max(q_lo, -lo_off)
    lo_sum = (
        _sum_ints(pos_start, q_hi) + (q_hi - pos_start + 1) * lo_off
        if pos_start <= q_hi else 0
    )
    return hi_sum - lo_sum + (q_hi - q_lo + 1)


def _band_touched_kv_tokens(
    query_tokens: int, key_tokens: int, *,
    pre_tokens: int, next_tokens: int, top_left: bool = False,
) -> int:
    """Exact count of distinct KV positions touched by CANN band sparse attention."""
    if query_tokens <= 0 or key_tokens <= 0:
        return 0
    shift = 0 if top_left else (key_tokens - query_tokens)
    lo_off = shift - pre_tokens
    hi_off = shift + next_tokens
    if hi_off < lo_off:
        return 0
    q_lo = max(0, -hi_off)
    q_hi = min(query_tokens - 1, key_tokens - 1 - lo_off)
    if q_lo > q_hi:
        return 0
    k_lo = max(0, q_lo + lo_off)
    k_hi = min(key_tokens - 1, q_hi + hi_off)
    return max(0, k_hi - k_lo + 1)


def _visible_pairs(
    query_tokens: int, key_tokens: int, *, causal: bool, top_left_causal: bool,
    band_window: tuple[int, int] | None = None,
) -> int:
    if band_window is not None:
        return _band_visible_pairs(
            query_tokens, key_tokens,
            pre_tokens=band_window[0], next_tokens=band_window[1], top_left=False,
        )
    if not causal:
        return query_tokens * key_tokens
    visible = min(query_tokens, key_tokens)
    if top_left_causal:
        return visible * (visible + 1) // 2 + (query_tokens - visible) * key_tokens
    return visible * key_tokens - visible * (visible - 1) // 2


def _attention_geometry(arguments: _CallArguments, attrs: _CallArguments) -> tuple[int, int, int, int, int, int, int, str | None, bool, int]:
    """[Cohesive-Pipeline] Compute unified attention tensor and KV geometry for one layer call."""
    raw_layout = attrs.get("input_layout", arguments.get("input_layout"))
    layout = None
    if raw_layout is not None:
        layout = _text(raw_layout, CANN_ERROR_ATTENTION_LAYOUT_INVALID).upper()
        if layout not in NATIVE_ATTENTION_LAYOUTS:
            raise ModelingError(CANN_ERROR_ATTENTION_LAYOUT_UNSUPPORTED.format(layout=layout))
    declared_heads = _first_integer(attrs, "head_num", "num_heads", "heads")
    if declared_heads is None:
        declared_heads = _first_integer(arguments, "head_num", "num_heads", "heads")
    if declared_heads is not None:
        declared_heads = _positive_integer(
            declared_heads, CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_HEADS)
    declared_kv_heads = _first_integer(attrs, "kv_heads", "num_key_value_heads")
    if declared_kv_heads is None:
        declared_kv_heads = _first_integer(arguments, "kv_heads", "num_key_value_heads")
    if declared_kv_heads is not None:
        declared_kv_heads = _positive_integer(
            declared_kv_heads, CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_KV_HEADS)
    raw_block_size = arguments.get("block_size", attrs.get("block_size"))
    declared_block_size = (
        _positive_integer(raw_block_size, CANN_ERROR_ATTENTION_BLOCK_SIZE_INVALID)
        if raw_block_size is not None else None
    )
    block_table_shape = _extract_block_table_shape(arguments, attrs)
    has_block_table = block_table_shape is not None
    paged = declared_block_size is not None or has_block_table
    tensors = arguments.get("tensors")
    query = None
    if _is_mapping(tensors):
        for name in ("query", "q", "query_shape", "q_shape"):
            raw = tensors.get(name)
            if raw is not None:
                query = _shape(raw, name)
                break
    if query is None:
        for name in ("query_shape", "q_shape", "shape"):
            if arguments.get(name) is not None:
                query = _shape(arguments[name], name)
                break
    kv_heads: int | None
    key_tokens: ReportValue
    v_head_dim: ReportValue
    if query is None:
        batch = _positive_integer(arguments.get("batch", 1),
                                  CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_BATCH)
        heads = _positive_integer(declared_heads,
                                  CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_HEADS)
        query_tokens = _positive_integer(
            _first_integer(arguments, "query_tokens", "q_len", "seq_len", "query_len"),
            CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_QUERY_TOKENS)
        key_tokens = _positive_integer(
            _first_integer(arguments, "key_tokens", "kv_len", "kv_seq_len",
                           default=query_tokens),
            CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_KEY_TOKENS)
        head_dim = _positive_integer(
            _first_integer(arguments, "head_dim", "d"),
            CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_HEAD_DIM)
        v_head_dim = _positive_integer(
            _first_integer(arguments, "v_head_dim", "value_head_dim",
                           default=head_dim),
            CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_V_HEAD_DIM)
        kv_heads = _positive_integer(
            declared_kv_heads if declared_kv_heads is not None else heads,
            CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_KV_HEADS)
        return (batch, heads, query_tokens, key_tokens, head_dim, v_head_dim,
                kv_heads, layout, paged, declared_block_size or 0)
    batch, heads, query_tokens, head_dim = _decode_attention_tensor(
        query, layout, role="query", expected_heads=declared_heads)
    if declared_heads is not None and heads != declared_heads:
        raise ModelingError(CANN_ERROR_ATTENTION_HEAD_NUM_MISMATCH)
    key_tokens = _first_integer(arguments, "key_tokens", "kv_len",
                                "kv_seq_len", default=None)
    kv_heads = declared_kv_heads
    block_size = declared_block_size or 0
    key_shape = None
    if _is_mapping(tensors):
        for name in ("key", "k", "key_shape", "kv_shape"):
            raw = tensors.get(name)
            if raw is not None:
                key_shape = _shape(raw, name)
                break
    if key_shape is None:
        for name in ("key_shape", "kv_shape"):
            if arguments.get(name) is not None:
                key_shape = _shape(arguments[name], name)
                break
    paged_cache_layout = False
    if key_shape is not None:
        decoded_paged = (
            _decode_paged_cache_tensor(
                key_shape, role="key", head_dim=head_dim,
                expected_kv_heads=declared_kv_heads,
                declared_block_size=declared_block_size,
                has_block_table=has_block_table,
            )
            if paged else None
        )
        if decoded_paged is not None:
            paged_cache_layout = True
            num_pages, page_size, shape_heads, _ = decoded_paged
            block_size = declared_block_size or page_size
            kv_heads = shape_heads if kv_heads is None else kv_heads
            if key_tokens is None:
                if block_table_shape is not None:
                    key_tokens = block_table_shape[-1] * page_size
                else:
                    key_tokens = num_pages * page_size
        else:
            key_batch, shape_heads, shape_tokens, shape_dim = _decode_attention_tensor(
                key_shape, layout, role="key",
                expected_heads=declared_kv_heads, head_dim=head_dim)
            if key_batch != batch or shape_dim != head_dim:
                raise ModelingError(CANN_ERROR_ATTENTION_KEY_GEOMETRY_MISMATCH)
            key_tokens = shape_tokens if key_tokens is None else key_tokens
            kv_heads = shape_heads if kv_heads is None else kv_heads
    value_shape = None
    if _is_mapping(tensors):
        for name in ("value", "v", "value_shape", "v_shape"):
            raw = tensors.get(name)
            if raw is not None:
                value_shape = _shape(raw, name)
                break
    if value_shape is None:
        for name in ("value_shape", "v_shape"):
            if arguments.get(name) is not None:
                value_shape = _shape(arguments[name], name)
                break
    v_head_dim = _first_integer(arguments, "v_head_dim", "value_head_dim",
                               default=None)
    if value_shape is not None:
        decoded_v_paged = (
            _decode_paged_cache_tensor(
                value_shape, role="value", head_dim=head_dim,
                expected_kv_heads=kv_heads or declared_kv_heads,
                declared_block_size=block_size or declared_block_size,
                has_block_table=has_block_table or paged_cache_layout,
            )
            if paged_cache_layout else None
        )
        if decoded_v_paged is not None:
            _, _, value_heads, shape_v_dim = decoded_v_paged
            kv_heads = value_heads if kv_heads is None else kv_heads
            v_head_dim = shape_v_dim
        else:
            value_batch, value_heads, value_tokens, shape_v_dim = _decode_attention_tensor(
                value_shape, layout, role="value",
                expected_heads=kv_heads or declared_kv_heads, head_dim=head_dim)
            if value_batch != batch:
                raise ModelingError(CANN_ERROR_ATTENTION_VALUE_GEOMETRY_MISMATCH)
            key_tokens = value_tokens if key_tokens is None else key_tokens
            if value_tokens != key_tokens:
                raise ModelingError(CANN_ERROR_ATTENTION_VALUE_GEOMETRY_MISMATCH)
            kv_heads = value_heads if kv_heads is None else kv_heads
            if value_heads != kv_heads:
                raise ModelingError(CANN_ERROR_ATTENTION_VALUE_GEOMETRY_MISMATCH)
            v_head_dim = shape_v_dim
    key_tokens = _positive_integer(
        query_tokens if key_tokens is None else key_tokens,
        CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_KEY_TOKENS)
    kv_heads = _positive_integer(
        heads if kv_heads is None else kv_heads,
        CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_KV_HEADS)
    v_head_dim = _positive_integer(
        head_dim if v_head_dim is None else v_head_dim,
        CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_V_HEAD_DIM)
    if batch < 1 or heads < 1 or query_tokens < 1 or head_dim < 1:
        raise ModelingError(CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_GEOMETRY)
    return (batch, heads, query_tokens, key_tokens, head_dim, v_head_dim,
            kv_heads, layout, paged, block_size)


def _iter_scalar_leaves(value: ReportValue) -> Iterator[ReportValue]:
    if _is_sequence(value) and not isinstance(value, (str, bytes)):
        for item in value:
            yield from _iter_scalar_leaves(item)
    else:
        yield value


def _mask_entry(arguments: _CallArguments, attrs: _CallArguments) -> ReportValue:
    tensors = arguments.get("tensors")
    for source in (tensors, attrs, arguments):
        if _is_mapping(source):
            for key in NATIVE_ATTN_MASK_KEYS:
                if source.get(key) is not None:
                    return source[key]
    return None


def _attention_has_mask(arguments: _CallArguments, attrs: _CallArguments) -> bool:
    if _mask_entry(arguments, attrs) is not None:
        return True
    return bool(attrs.get("has_atten_mask") or arguments.get("has_atten_mask"))


def _mask_is_all_unmasked(arguments: _CallArguments, attrs: _CallArguments) -> bool:
    entry = _mask_entry(arguments, attrs)
    if entry is None:
        return True
    if _is_mapping(entry):
        if entry.get("all_false") is True or entry.get("mask_kind") == "none":
            return True
        vals = entry.get("values", entry.get("data"))
        if vals is not None:
            leaves = list(_iter_scalar_leaves(vals))
            return bool(leaves) and all(not bool(item) for item in leaves)
        return False
    if _is_sequence(entry) and not isinstance(entry, (str, bytes)):
        leaves = list(_iter_scalar_leaves(entry))
        return bool(leaves) and all(not bool(item) for item in leaves)
    return False


def _softmax_scale(attrs: _CallArguments, head_dim: int) -> float:
    value = attrs.get("scale_value", 1.0 / math.sqrt(head_dim))
    if not isinstance(value, (int, float, str)):
        raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")
    return float(value)


def _attention_op(arguments: _CallArguments, symbol: str, recipe: str, *, entry: str | None = None) -> OpSpec:
    """[Cohesive-Pipeline] Build a single aclnn attention OpSpec from declared call arguments and geometry."""
    from mindie_agent.sim.schema.operators import OpSpec
    attrs = arguments.get("attrs")
    attrs = (_mapping(attrs, CANN_ERROR_ATTENTION_ATTRS_REQUIRES_MAPPING)
             if attrs is not None else {})
    (batch, heads, query_tokens, key_tokens, head_dim, v_head_dim, kv_heads,
     layout, paged, block_size) = _attention_geometry(arguments, attrs)
    sparse_mode = attrs.get("sparse_mode", arguments.get("sparse_mode"))
    sparse_mode = (_nonnegative_integer(sparse_mode,
                                        CANN_ERROR_ATTENTION_SPARSE_MODE_INVALID)
                   if sparse_mode is not None else None)
    raw_pre = _first_integer(attrs, "pre_tokens", "preTokens")
    if raw_pre is None:
        raw_pre = _first_integer(arguments, "pre_tokens", "preTokens")
    pre_tokens = (
        _signed_integer(raw_pre, CANN_ERROR_ATTENTION_PRE_TOKENS_INVALID)
        if raw_pre is not None else None
    )
    raw_next = _first_integer(attrs, "next_tokens", "nextTokens")
    if raw_next is None:
        raw_next = _first_integer(arguments, "next_tokens", "nextTokens")
    next_tokens = (
        _signed_integer(raw_next, CANN_ERROR_ATTENTION_NEXT_TOKENS_INVALID)
        if raw_next is not None else None
    )
    has_mask = _attention_has_mask(arguments, attrs)
    band_window = None
    if sparse_mode == SPARSE_MODE_BAND:
        eff_pre = CANN_DEFAULT_BAND_TOKENS if pre_tokens is None else pre_tokens
        eff_next = CANN_DEFAULT_BAND_TOKENS if next_tokens is None else next_tokens
        band_window = (eff_pre, eff_next)
    if "causal" in attrs:
        causal = _boolean(attrs["causal"], CANN_ERROR_ATTENTION_CAUSAL_REQUIRES_BOOLEAN)
    elif "causal" in arguments:
        causal = _boolean(arguments["causal"], CANN_ERROR_ATTENTION_CAUSAL_REQUIRES_BOOLEAN)
    elif band_window is not None:
        causal = band_window[1] <= 0
    elif sparse_mode in (SPARSE_MODE_LEFT_UP_CAUSAL, SPARSE_MODE_RIGHT_DOWN_CAUSAL):
        causal = True
    elif sparse_mode == SPARSE_MODE_ALL_MASK or not has_mask or _mask_is_all_unmasked(arguments, attrs):
        causal = False
    else:
        causal = True
    top_left_causal = sparse_mode in (SPARSE_MODE_DEFAULT_MASK, SPARSE_MODE_LEFT_UP_CAUSAL)
    req_pairs = _attention_request_pairs(
        arguments, attrs, layout=layout, paged=paged, batch=batch,
        query_tokens=query_tokens, key_tokens=key_tokens)
    if req_pairs is not None:
        total_pairs = sum(
            _visible_pairs(
                q_i, k_i, causal=causal, top_left_causal=top_left_causal,
                band_window=band_window,
            )
            for q_i, k_i in req_pairs
        )
        effective_batch = len(req_pairs)
        total_q_tokens = sum(q_i for q_i, _ in req_pairs)
        total_kv_tokens = sum(
            _band_touched_kv_tokens(
                q_i, k_i, pre_tokens=band_window[0], next_tokens=band_window[1],
            )
            if band_window is not None else k_i
            for q_i, k_i in req_pairs
        )
    else:
        total_pairs = batch * _visible_pairs(
            query_tokens, key_tokens, causal=causal, top_left_causal=top_left_causal,
            band_window=band_window,
        )
        effective_batch = batch
        total_q_tokens = batch * query_tokens
        touched_kv = (
            _band_touched_kv_tokens(
                query_tokens, key_tokens,
                pre_tokens=band_window[0], next_tokens=band_window[1],
            )
            if band_window is not None else key_tokens
        )
        total_kv_tokens = batch * touched_kv
    query_dtype = _dtype(
        arguments.get("query_dtype")
        or _optional_tensor_dtype(
            arguments, ("query", "q"), NATIVE_ATTENTION_QUERY_DTYPES,
            CANN_ERROR_ATTENTION_QUERY_DTYPE_UNSUPPORTED)
        or NATIVE_DEFAULT_DTYPE,
        NATIVE_ATTENTION_QUERY_DTYPES, CANN_ERROR_ATTENTION_QUERY_DTYPE_UNSUPPORTED)
    key_dtype = _dtype(
        arguments.get("key_dtype") or arguments.get("kv_dtype")
        or _optional_tensor_dtype(
            arguments, ("key", "k"), NATIVE_ATTENTION_KV_DTYPES,
            CANN_ERROR_ATTENTION_KV_DTYPE_UNSUPPORTED)
        or query_dtype,
        NATIVE_ATTENTION_KV_DTYPES, CANN_ERROR_ATTENTION_KV_DTYPE_UNSUPPORTED)
    value_dtype = _dtype(
        arguments.get("value_dtype") or arguments.get("kv_dtype")
        or _optional_tensor_dtype(
            arguments, ("value", "v"), NATIVE_ATTENTION_KV_DTYPES,
            CANN_ERROR_ATTENTION_KV_DTYPE_UNSUPPORTED)
        or key_dtype,
        NATIVE_ATTENTION_KV_DTYPES, CANN_ERROR_ATTENTION_KV_DTYPE_UNSUPPORTED)
    output_dtype = _dtype(
        arguments.get("output_dtype")
        or _optional_tensor_dtype(
            arguments, ("output", "out"), NATIVE_ATTENTION_QUERY_DTYPES,
            CANN_ERROR_ATTENTION_OUTPUT_DTYPE_UNSUPPORTED)
        or query_dtype,
        NATIVE_ATTENTION_QUERY_DTYPES, CANN_ERROR_ATTENTION_OUTPUT_DTYPE_UNSUPPORTED)
    query_bytes = total_q_tokens * heads * head_dim * dtype_bytes(query_dtype)
    key_bytes = total_kv_tokens * kv_heads * head_dim * dtype_bytes(key_dtype)
    value_bytes = total_kv_tokens * kv_heads * v_head_dim * dtype_bytes(value_dtype)
    kv_bytes = key_bytes + value_bytes
    is_flash_score = (entry or symbol) == _FLASH_SIGNATURE.abi_id
    softmax_stats_bytes = (
        FLASH_ATTN_SOFTMAX_STATS_TENSORS * total_q_tokens * heads
        * FLASH_ATTN_SOFTMAX_STATS_LAST_DIM * dtype_bytes("fp32")
        if is_flash_score else 0
    )
    output_bytes = (
        total_q_tokens * heads * v_head_dim * dtype_bytes(output_dtype)
        + softmax_stats_bytes
    )
    flops = float(FLOPS_PER_FMA * heads * total_pairs * (head_dim + v_head_dim))
    vector_ops = float(ATTENTION_SOFTMAX_OPS_PER_PAIR * heads * total_pairs)
    if layout == "TND":
        view_q = [query_tokens, heads, head_dim]
        view_k = [key_tokens, kv_heads, head_dim]
        view_v = [key_tokens, kv_heads, v_head_dim]
        view_o = [query_tokens, heads, v_head_dim]
    elif layout == "BNSD_NBSD":
        view_q = [batch, heads, query_tokens, head_dim]
        view_k = [batch, kv_heads, key_tokens, head_dim]
        view_v = [batch, kv_heads, key_tokens, v_head_dim]
        view_o = [heads, batch, query_tokens, v_head_dim]
    else:
        view_q = [batch, heads, query_tokens, head_dim]
        view_k = [batch, kv_heads, key_tokens, head_dim]
        view_v = [batch, kv_heads, key_tokens, v_head_dim]
        view_o = [batch, heads, query_tokens, v_head_dim]
    def tensor(port: str, dtype: str, shape: Sequence[int]) -> Slot[TensorGeometry]:
        return Slot.of(TensorGeometry(PortName(port), dtype=Slot.of(DTypeCode(_canonical_dtype(dtype))), shape=Slot.of(tuple(shape))))

    if layout is None:
        raise ValueError("slot_none_entry")
    operand_layout = parse_tensor_layout("BNSD" if layout == "BNSD_NBSD" else layout)
    view = AttentionTensorView(
        kind=Slot.of("paged_gqa" if paged else "dense_gqa"),
        query_layout=Slot.of(operand_layout),
        kv_layout=Slot.of("paged" if paged else operand_layout),
        query=tensor("query", query_dtype, view_q), key=tensor("key", key_dtype, view_k),
        value=tensor("value", value_dtype, view_v), output=tensor("output", output_dtype, view_o),
    )
    extra_returns = ("softmax_max", "softmax_sum") if is_flash_score else ()
    stats_shape = (
        (query_tokens, heads, FLASH_ATTN_SOFTMAX_STATS_LAST_DIM) if layout == "TND"
        else (batch, heads, query_tokens, FLASH_ATTN_SOFTMAX_STATS_LAST_DIM)
    )
    outputs = tuple(tensor(port, "fp32", stats_shape).value for port in extra_returns)
    return OpSpec(
        op_id=CANN_CALL_OP_ID, family="attention", phase=_phase(arguments.get("phase")),
        stage=0, layer=0, requests=(),
        semantic_shape=(batch, heads, query_tokens, head_dim),
        local_shape=(batch, heads, query_tokens, head_dim),
        padded_shape=(batch, heads, query_tokens, head_dim),
        launch_shape=(batch, heads, query_tokens, head_dim),
        flops=flops, vector_ops=vector_ops,
        hbm_bytes=query_bytes + kv_bytes + output_bytes,
        mte2_bytes=query_bytes + kv_bytes, mte3_bytes=output_bytes,
        dtype=query_dtype, recipe=recipe, layout=layout, returns=extra_returns,
        ports=OpPortContract(tensor_outputs=outputs),
        semantics=Slot.of(AttentionSemantics(
            variant="mha_gqa", q_heads_local=heads, kv_heads_local=kv_heads, qk_nope_dim=head_dim,
            qk_rope_dim=0, v_head_dim=v_head_dim, kv_lora_rank=EMPTY_SLOT,
            softmax_scale=_softmax_scale(attrs, head_dim),
            score_reduction=ReductionTreeSpec((-1,), ReductionOrderKind.PAIRWISE_TREE, 0, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW),
            mask_kind="causal" if causal else "none", sliding_window=EMPTY_SLOT, has_attention_sinks=False,
            position_convention="paged_slot_index" if paged else "contiguous_offset",
            k_cache_plane=QuantPlaneSpec("unquantized", DTypeCode(_canonical_dtype(key_dtype))),
            v_cache_plane=QuantPlaneSpec("unquantized", DTypeCode(_canonical_dtype(value_dtype))), kv_owner_layer_id=0, cp_semantics=EMPTY_SLOT,
        )),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(api=Slot.of(symbol), aclnn_symbol=Slot.of(SymbolName(symbol))),
            attention=OpAttentionContract(
                attention_tensor_view=Slot.of(view), head_dim=Slot.of(head_dim),
                heads=Slot.of(heads), attention_batch=Slot.of(effective_batch),
                query_rows=Slot.of(query_tokens), context_rows=Slot.of(key_tokens),
                v_head_dim=Slot.of(v_head_dim), noncausal=Slot.of(not causal),
                sparse_mode=Slot.of(sparse_mode) if sparse_mode is not None else EMPTY_SLOT,
                page_size=Slot.of(block_size) if paged else EMPTY_SLOT,
            ),
        ),
    )





@dataclass(frozen=True)
class CallDefinition:
    ops: tuple[OpSpec, ...]
    recipes: ExecutionProgramSelection | Mapping[str, Recipe]
    ledger: Mapping[str, JsonTree]
    limitations: tuple[str, ...]


def _activation(arguments: _CallArguments) -> CallDefinition:
    allowed = ("variant", "tokens", "intermediate", "dtype", "phase")
    unexpected = [name for name in arguments if name not in allowed]
    if unexpected:
        name = unexpected[0]
        raise TypeError(f"ActivationCallSpec.__init__() got an unexpected keyword argument '{name}'")
    missing = [name for name in ("variant", "tokens", "intermediate") if name not in arguments]
    if missing:
        raise TypeError(f"ActivationCallSpec.__init__() missing required arguments: {', '.join(missing)}")
    variant = arguments["variant"]
    if not isinstance(variant, str) or variant not in ACTIVATION_CALLS:
        raise ModelingError(f"activation_call_variant_unsupported:{variant}")
    reason = "activation_call_requires_positive_integer_tensor_shape"
    tokens = _positive_integer(arguments["tokens"], reason)
    intermediate = _positive_integer(arguments["intermediate"], reason)
    if "dtype" in arguments:
        dtype = arguments["dtype"]
        if not isinstance(dtype, str):
            raise ModelingError(f"activation_call_dtype_unsupported:{dtype}")
    else:
        dtype = "bf16"
    phase = arguments.get("phase", "prefill")
    if not isinstance(phase, str):
        raise ModelingError(f"activation_call_phase_unsupported:{phase}")
    call = build_activation_call(ActivationCallSpec(variant, tokens, intermediate, dtype, phase))
    return CallDefinition(call.ops, call.recipes, call.coverage,
                          _string_list(call.coverage["unresolved"], "activation_call_unresolved_requires_sequence"))


def _gdn(arguments: _CallArguments) -> CallDefinition:
    from mindie_agent.sim.prediction.frontend.gdn_call_builders import make_call
    role = arguments["role"]
    if not isinstance(role, str):
        raise ModelingError(f"gdn_call_branch_not_implemented:{role}")
    call = make_call(role, normalize_json_object({key: value for key, value in arguments.items()
                                                if key != "role"}))
    return CallDefinition(call.ops, {}, call.ledger, call.limitations)


def _quantized_grouped(arguments: _CallArguments) -> CallDefinition:
    from mindie_agent.sim.prediction.frontend.grouped_call_builders import (
        build_quantized_grouped_call,
    )
    call = build_quantized_grouped_call(plain_json_object(normalize_json_object(arguments)))
    return CallDefinition(call.ops, call.recipes, call.ledger, call.limitations)


def _quantized_grouped_source(arguments: _CallArguments) -> GroupedCallback:
    from mindie_agent.sim.prediction.frontend.grouped_call_builders import (
        build_quantized_grouped_source_call,
    )
    return build_quantized_grouped_source_call(plain_json_object(normalize_json_object(arguments)))


# ---------------------------------------------------------------------------
# Canonical standalone aclnn ABI declarations
# ---------------------------------------------------------------------------
#
# The ABI symbol selects exactly one declared physical operator.  The recipe
# field selects the physical mechanism class (never a measured duration and
# never a piecewise replay plan); the Engine prices
# the declared work.
NATIVE_MATRIX_KIND = "matrix"

# The signature catalog owns the canonical symbols. This table selects the
# simulation recipe, including aliases accepted by the standalone API.
_MATRIX = "Matmul"
_GROUPED = "GroupedMatmul"
_FLASH = "FlashAttentionScore"
_FUSED_INFER = "FusedInferAttentionScore"
_QUANT_MATRIX = "QuantBatchMatmulV3"
_RMS = "RmsNorm"
_ADD_RMS = "AddRmsNorm"
_DYNAMIC_QUANT = "DynamicQuant"


_MATRIX_RECIPE = CANN_MATMUL_RECIPE
_GROUPED_RECIPE = CANN_GROUPED_MATMUL_RECIPE
_QUANT_RECIPE = CANN_QUANT_BATCH_MATMUL_V3_RECIPE
_FLASH_SIGNATURE = _required_signature(_FLASH)
NATIVE_ABI_REGISTRY = MappingProxyType({
    _required_signature(_MATRIX).abi_id: (NATIVE_MATRIX_KIND, _MATRIX_RECIPE, "gemm", "SteadyMatmul"),
    _required_signature(_QUANT_MATRIX).abi_id: (NATIVE_MATRIX_KIND, _QUANT_RECIPE, "gemm", "SteadyMatmul"),
    # Published spelling of the standalone V3 declaration.
    cann_symbols.QuantBatchMatmulV3: (NATIVE_MATRIX_KIND, _QUANT_RECIPE, "gemm", "SteadyMatmul"),
    _required_signature(_GROUPED).abi_id: (NATIVE_GROUPED_KIND, _GROUPED_RECIPE,
                                          "grouped_gemm", "ExpectedGroupedMatmul"),
    _FLASH_SIGNATURE.abi_id: (NATIVE_ATTENTION_KIND, CANN_FLASH_ATTENTION_SCORE_RECIPE,
                              "attention", "TiledFlashAndPagedAttentionRecipe"),
    _required_signature(_FUSED_INFER).abi_id: (NATIVE_ATTENTION_KIND, CANN_FUSED_INFER_ATTENTION_SCORE_RECIPE,
                                              "attention", "TiledFlashAndPagedAttentionRecipe"),
    **{
        _required_signature(symbol).abi_id: (NATIVE_VECTOR_KIND, recipe, family,
                                             "AIVTiledVectorAndGatherRecipe")
        for symbol, recipe, family in (
            (_RMS, CANN_RMS_NORM_RECIPE, "rmsnorm"), (_ADD_RMS, CANN_ADD_RMS_NORM_RECIPE, "add_rmsnorm"),
            ("SwiGlu", CANN_SWIGLU_RECIPE, "swiglu"), (_DYNAMIC_QUANT, CANN_DYNAMIC_QUANT_RECIPE, "quantize"),
            ("InplaceCopy", CANN_INPLACE_COPY_RECIPE, "tensor_copy"),
        )
    },
})
_NATIVE_ABI_ALIASES = MappingProxyType({
    cann_symbols.MatmulV2: cann_symbols.Matmul,
    cann_symbols.MatmulV3: cann_symbols.Matmul,
    cann_symbols.MatmulWeightNz: cann_symbols.Matmul,
    "QuantBatchMatmulV4": "QuantBatchMatmulV3",
    cann_symbols.QuantMatmulWeightNz: cann_symbols.QuantBatchMatmulV3,
    cann_symbols.GroupedMatmulV2: cann_symbols.GroupedMatmul,
    cann_symbols.GroupedMatmulV3: cann_symbols.GroupedMatmul,
    cann_symbols.GroupedMatmulV4: cann_symbols.GroupedMatmul,
    cann_symbols.GroupedMatmulV5: cann_symbols.GroupedMatmul,
    cann_symbols.GroupedMatmulWeightNz: cann_symbols.GroupedMatmul,
    cann_symbols.FlashAttentionScoreV2: cann_symbols.FlashAttentionScore,
    cann_symbols.FusedInferAttentionScoreV2: cann_symbols.FusedInferAttentionScore,
    cann_symbols.FusedInferAttentionScoreV3: cann_symbols.FusedInferAttentionScore,
    cann_symbols.FusedInferAttentionScoreV4: cann_symbols.FusedInferAttentionScore,
    cann_symbols.RmsNormV2: cann_symbols.RmsNorm,
    cann_symbols.AddRmsNormV2: cann_symbols.AddRmsNorm,
    cann_symbols.DynamicQuantV2: cann_symbols.DynamicQuant,
})


def _string_list(value: ReportValue, reason: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not _is_sequence(value):
        raise ModelingError(reason)
    return tuple(str(item) for item in value)


def _symbol(arguments: _CallArguments) -> str:
    raw = arguments.get("api", arguments.get("symbol"))
    if raw is None:
        raw = arguments.get("aclnn_symbol", arguments.get("entry"))
    if _is_mapping(raw):
        raw = (raw.get("entry") or raw.get("aclnn_symbol")
               or raw.get("symbol"))
    symbol = _text(raw, CANN_ERROR_CALL_REQUIRES_API_SYMBOL)
    if symbol.startswith(CANN_QUALIFIED_ENTRY_PREFIX):
        symbol = symbol.split(".", 1)[1]
    return symbol


def resolve_native_abi(symbol: str) -> tuple[str, tuple[str, str, str, str]]:
    """Resolve one exact ABI symbol or explicit same-semantics alias."""
    symbol = _text(symbol, CANN_ERROR_CALL_REQUIRES_API_SYMBOL)
    if symbol in NATIVE_ABI_REGISTRY:
        return symbol, NATIVE_ABI_REGISTRY[symbol]
    target = _NATIVE_ABI_ALIASES.get(symbol)
    if target is not None:
        return target, NATIVE_ABI_REGISTRY[target]
    raise ModelingError(CANN_ERROR_CALL_API_UNSUPPORTED.format(symbol=symbol))


def _source(arguments: _CallArguments) -> _CallArguments | None:
    raw = arguments.get("source")
    if raw is None:
        return None
    return _mapping(raw, CANN_ERROR_CALL_SOURCE_REQUIRES_MAPPING)


def _attach_abi(op: OpSpec, arguments: _CallArguments, symbol: str, kind: str) -> OpSpec:
    """Carry the ABI identity on the ordinary native-call metadata path."""
    from .native_binding import declare_native_call
    attrs: dict[str, ReportValue] = {CANN_NATIVE_KIND_KEY: kind, "aclnn_symbol": symbol}
    if op.layout == "BNSD_NBSD":
        # The invocation spells out both the BNSD operands and the NBSD output.
        # Keep that spelling in the ABI receipt while the view stores operands.
        view = op.execution.attention.attention_tensor_view.value
        attrs["query_layout"] = op.layout
        attrs["kv_layout"] = "paged" if view.kv_layout.text_or("") == "paged" else op.layout
    typed: dict[str, ReportValue] = {
        "dtype": op.dtype or None,
        "layout": op.layout or "contiguous",
        "shapes": {"local": list(op.local_shape)},
        "attrs": attrs,
    }
    return declare_native_call(
        op, api={"namespace": CANN_CALL_NAMESPACE, "entry": symbol,
                 "aclnn_symbol": symbol, "version": "1"},
        source=_source(arguments), typed=typed,
        kernels=_array_or_none(arguments.get("kernels")))


def _recipes(kind: str, recipe: str) -> tuple[ExecutionProgramSelection, Recipe | None]:
    from mindie_agent.sim.prediction.frontend.matrix_replay import MatrixReplayRecipe

    if kind in {NATIVE_MATRIX_KIND, NATIVE_GROUPED_KIND}:
        selected = MatrixReplayRecipe()
        return select_callback_programs({recipe: selected}), selected
    if kind in {NATIVE_ATTENTION_KIND, NATIVE_VECTOR_KIND}:
        return select_callback_programs({}), None
    raise ModelingError(CANN_ERROR_CALL_KIND_UNSUPPORTED.format(kind=kind))


def build_native_call(arguments: _CallArguments) -> CallDefinition:
    """Lower one standalone aclnn ABI invocation to one physical operator.

    The symbol resolves through ``NATIVE_ABI_REGISTRY``; the returned program
    selection names the physical mechanism class.  There is no piecewise replay
    sidecar and no second timing engine here.
    """
    arguments = _mapping(arguments, CANN_ERROR_CALL_ARGUMENTS_REQUIRES_MAPPING)
    symbol = _symbol(arguments)
    entry, (kind, recipe, family, mechanism) = resolve_native_abi(symbol)
    if kind == NATIVE_ATTENTION_KIND:
        op = _attention_op(arguments, symbol, recipe, entry=entry)
    elif kind == NATIVE_VECTOR_KIND:
        op = _build_vector(arguments, symbol, family, recipe, family)
    else:
        op, _groups = _build_matrix(arguments, symbol, kind, recipe, family)
    op = _attach_abi(op, arguments, symbol, kind)
    recipes, selected = _recipes(kind, recipe)
    ledger: dict[str, JsonTree] = {
        "schema": CANN_NATIVE_ABI_SCHEMA,
        "api": symbol,
        "resolved_abi": entry,
        "kind": kind,
        "operator": {"op_id": op.op_id, "family": op.family,
                     "recipe": op.recipe, "dtype": op.dtype,
                     "local_shape": list(op.local_shape)},
        "physical_recipe": {"class": "AttentionLeaf" if selected is None else type(selected).__name__,
                            "mechanism": mechanism},
        "work": {"flops": op.flops, "vector_ops": op.vector_ops,
                 "hbm_bytes": op.hbm_bytes, "mte2_bytes": op.mte2_bytes,
                 "mte3_bytes": op.mte3_bytes},
        "timed_region": {
            "call": symbol, "starts": "before_abi_dispatch",
            "ends": "after_abi_dispatch_returns_output",
            "input_allocation_and_initialization": "outside",
        },
        "unresolved": [
            "identified_historical_compiled_kernel_binary",
            "native_api_host_dispatch_and_output_allocator_cost",
            "internal_kernel_tiling_and_dispatch",
            "graph_replay_launch_gap_and_runtime_scheduling",
        ],
    }
    if arguments.get("notes") is not None:
        ledger["notes"] = list(_string_list(
            arguments["notes"], CANN_ERROR_CALL_NOTES_REQUIRES_SEQUENCE))
    limitations = _string_list(ledger["unresolved"], CANN_ERROR_CALL_LIMITATIONS_REQUIRES_SEQUENCE)
    if arguments.get("limitations") is not None:
        limitations += _string_list(
            arguments["limitations"], CANN_ERROR_CALL_LIMITATIONS_REQUIRES_SEQUENCE)
    return CallDefinition((op,), recipes, ledger, limitations)


CALL_BUILDERS: Mapping[str, Callable[[_CallArguments], CallDefinition | GroupedCallback]] = MappingProxyType({
    "activation": _activation, "gdn": _gdn, "quantized_grouped": _quantized_grouped,
    "quantized_grouped_source": _quantized_grouped_source, CANN_CALL_NAMESPACE: build_native_call,
})


def build_call(declaration: _CallArguments) -> CallDefinition | GroupedCallback:
    """Build one callback; repetition/submission belongs to ``call_costs``."""
    declaration = _mapping(declaration, "call_declaration_requires_mapping")
    name = declaration.get("builder")
    if not isinstance(name, str) or name not in CALL_BUILDERS:
        raise ModelingError(f"call_builder_unsupported:{name}")
    arguments = declaration.get("arguments", {})
    return CALL_BUILDERS[name](_mapping(arguments, "call_arguments_requires_mapping"))


NATIVE_ABI_ALIASES = _NATIVE_ABI_ALIASES
NATIVE_ABI_SCHEMA = CANN_NATIVE_ABI_SCHEMA

__all__ = (
    "CALL_BUILDERS", "CallDefinition", "NATIVE_ABI_ALIASES", "NATIVE_ABI_REGISTRY",
    "NATIVE_ABI_SCHEMA", "build_call", "build_native_call", "resolve_native_abi",
)
