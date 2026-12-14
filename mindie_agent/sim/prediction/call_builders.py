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
from mindie_agent.contracts.abi_signatures import AbiSignatureTemplate, lookup_abi_signature
from mindie_agent.sim.catalog.ops import (
    FP4_FORMATS,
    FP8_FORMATS,
    W4A16_DEQUANT_OPS_PER_WEIGHT,
    W4A16_WEIGHT_FORMATS,
    activation_scales,
    compute_dtype_for,
    matrix_output_format,
    packed_weight_bytes,
    packed_weight_format,
    precision_abi_for_gemm,
    weight_block_slot,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, ResourceKey
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_program import ComputePrecision, ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams, int8_dequant_ops_per_output
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import AttentionTensorView, OpPortContract, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalMatrixGeometry,
    LogicalOpAttributes,
    MatrixEpilogueContract,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_enums import (
    TensorLayout,
    parse_kernel_family,
    parse_numeric_format,
    parse_tensor_layout,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMoeContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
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

from .evaluation import (
    ExecutionProgramSelection,
    ReportValue,
    expand_programs_logical,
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
_HIGH_PRECISION_GEMM_FORMATS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_BF16_ELEMENT_BYTES = 2
_SEPARATE_ACTIVATION_STEPS = 2


@dataclass(frozen=True, slots=True)
class _CallProjectionMeta:
    """Declared ABI dtype, shape, and layout carried alongside a pure-SSA call node."""
    dtype: str
    shape: _Shape
    layout: str = ""


def _ssa_role(phase: str) -> LogicalRole:
    match phase:
        case "prefill" | "decode" | "mixed":
            return phase
        case "primitive":
            return "decode"
        case _:
            raise ModelingError(cann_symbols.CANN_ERROR_CALL_PHASE_UNSUPPORTED.format(phase=phase))


_COMPUTE_PRECISION_MAP: Mapping[str, ComputePrecision] = MappingProxyType({
    "bf16": "bf16", "bfloat16": "bf16", "fp16": "fp16", "float16": "fp16",
    "fp32": "fp32", "float32": "fp32", "hf32": "hf32",
    "int8": "int8", "w8a8": "int8", "int4": "int4", "w4a8": "int4",
    "fp8": "fp8_e4m3", "fp8_e4m3": "fp8_e4m3", "fp8_e5m2": "fp8_e5m2",
    "hifloat8": "hifloat8", "mxfp8": "mxfp8", "mxfp4": "mxfp4",
    "fp4": "fp4_e2m1", "fp4_e2m1": "fp4_e2m1",
})


def _compute_precision(dtype: str) -> ComputePrecision:
    if dtype in _COMPUTE_PRECISION_MAP:
        return _COMPUTE_PRECISION_MAP[dtype]
    raise ModelingError(f"unsupported_compute_precision:{dtype}")


def _dtype_code(dtype: str) -> DTypeCode:
    match dtype:
        case "fp4":
            return DTypeCode.FP4_E2M1
        case _:
            return DTypeCode(_canonical_dtype(dtype))


def _make_tensor_spec(name: str, shape: _Shape, dtype: str, storage_bytes: float | None = None) -> TensorSpec:
    b = round(storage_bytes) if storage_bytes is not None else round(math.prod(shape) * dtype_bytes(dtype))
    return TensorSpec(name, shape, _dtype_code(dtype), b)


def _repeat_logical_nodes(
    single: tuple[LogicalOpNode, ...], invocations: int, max_operators: int,
) -> tuple[LogicalOpNode, ...]:
    """Validate and repeat one single-call SSA graph across invocations."""
    if len(single) * invocations > max_operators:
        raise ModelingError("call_expanded_operator_budget_exceeded")
    identifiers = {node.op_id for node in single}
    if len(identifiers) != len(single):
        raise ModelingError("call_duplicate_operator_id")
    if any((set(node.data_deps) | set(node.control_deps)) - identifiers for node in single):
        raise ModelingError("call_requires_complete_callback_dependencies")
    repeated: list[LogicalOpNode] = []
    stream_tail: dict[tuple[int, str], str] = {}
    for index in range(invocations):
        prefix = f"call{index}/"
        for node in single:
            new_id = f"{prefix}{node.op_id}"
            new_deps = [f"{prefix}{dep}" for dep in node.data_deps]
            stream_key = (node.stage, node.stream or "main")
            prev = stream_tail.get(stream_key)
            if prev is not None and prev not in new_deps:
                new_deps.append(prev)
            stream_tail[stream_key] = new_id
            repeated.append(replace(
                node, op_id=new_id, data_deps=tuple(new_deps),
                control_deps=tuple(f"{prefix}{dep}" for dep in node.control_deps),
                input_producers=tuple((slot, f"{prefix}{prod}", port) for slot, prod, port in node.input_producers),
            ))
    return tuple(repeated)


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


def call_costs(
    case: Case | _CallArguments,
    ops: Iterable[LogicalOpNode],
    *,
    recipes: ExecutionProgramSelection | Mapping[str, Recipe] | None = None,
    invocations: int | float = 1,
    mode: str = "eager",
    include_submission: bool = False,
    submission: Mapping[str, JsonTree] | None = None,
    input_ready_ms: float = 0,
    max_operators: int = _CALL_OPERATOR_BUDGET,
    trace_limit: int = 0,
) -> _CallCostReport:
    """Compose timed invocations, returning a device/submitted graph boundary."""
    if not isinstance(invocations, int) or isinstance(invocations, bool) or invocations < 1 or max_operators < 1:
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
    parsed = replace(parsed, runtime=replace(parsed.runtime, submission=submission, async_scheduling=False))
    book = (
        select_callback_programs(recipes) if isinstance(recipes, Mapping)
        else recipes if recipes is not None else select_execution_programs(parsed.runtime.kernels)
    )
    from .program.recipes import uses_leaf_program

    single_nodes = tuple(ops)
    if any(uses_leaf_program(node) for node in single_nodes):
        from .frontend.leaf_replay import LeafReplayPrograms

        book = LeafReplayPrograms(book, parsed)
    single_nodes = expand_programs_logical(book, single_nodes)
    repeated = _repeat_logical_nodes(single_nodes, invocations, max_operators)
    families_count = dict(Counter(str(node.semantic_kind) for node in single_nodes))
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
            "expanded_operators": len(single_nodes),
            "families": families_count,
            "source_boundaries": dict(Counter(node.source_boundary or "declared" for node in single_nodes)),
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
    ops: tuple[LogicalOpNode, ...]
    recipes: ExecutionProgramSelection
    coverage: dict[str, JsonTree]
    nodes: tuple[LogicalOpNode, ...] = ()


def _build_activation_nodes_logical(
    spec: ActivationCallSpec,
) -> tuple[tuple[LogicalOpNode, ...], dict[str, JsonTree]]:
    declaration = ACTIVATION_CALLS[spec.variant]
    elements = spec.tokens * spec.intermediate
    tensor_bytes = elements * _BF16_ELEMENT_BYTES
    shape = (spec.tokens, spec.intermediate)
    nodes: list[LogicalOpNode] = []
    for ordinal, (operation, lane_ops, inputs) in enumerate(declaration["steps"]):
        family = parse_kernel_family(operation)
        recipe = f"analytic_api_{operation}"
        prev_id = nodes[-1].op_id if nodes else ""
        work = ResourceWorkTerms(
            aiv_ops=float(elements * lane_ops), hbm_read_bytes=float(inputs * tensor_bytes),
            hbm_write_bytes=float(tensor_bytes), mte2_aiv_bytes=float(inputs * tensor_bytes),
            mte3_bytes=float(tensor_bytes),
        )
        node = LogicalOpNode(
            op_id=f"activation_api{ordinal}", semantic_kind=family, layer_idx=0, role=_ssa_role(spec.phase),
            logical_inputs=(nodes[-1].logical_outputs[0],) if nodes else (),
            logical_outputs=(TensorSpec("y", shape, DTypeCode.BF16, tensor_bytes),),
            data_deps=(prev_id,) if prev_id else (), control_deps=(), quant_role=family,
            input_producers=((0, prev_id, "y"),) if prev_id else (),
            quant=OpQuantContract(
                input_format=Slot.of(DTypeCode.BF16),
                output_format=Slot.of(DTypeCode.BF16),
            ),
            execution=OpExecutionContract(lowering=OpLoweringContract(
                api=Slot.of(str(declaration["api"][ordinal])), implementation=Slot.of(recipe),
                semantic_family=Slot.of(OpFamilyId(operation)), resource_work=Slot.of(work),
            )),
        )
        nodes.append(node)
    work_items = [n.execution.lowering.resource_work.value for n in nodes]
    coverage: dict[str, JsonTree] = {
        "model": "analytic_activation_call/1", "abstraction": "api_resource_envelope",
        "variant": spec.variant, "phase": spec.phase,
        "shape": {"tokens": spec.tokens, "intermediate": spec.intermediate},
        "dtype": "bf16", "layout": declaration["layout"],
        "api_sequence": list(declaration["api"]), "api_calls": len(nodes), "native_kernel_count": None,
        "input_residency": "allocated_and_initialized_before_timed_call",
        "intermediate": (
            {"shape": list(shape), "dtype": "bf16", "bytes": tensor_bytes,
             "producer": nodes[0].op_id, "consumer": nodes[1].op_id,
             "lifetime": "activation_return_through_multiply_read"}
            if len(nodes) == _SEPARATE_ACTIVATION_STEPS else None
        ),
        "output": {"shape": list(shape), "dtype": "bf16", "bytes": tensor_bytes},
        "hbm_bytes": sum(item.total_hbm_bytes for item in work_items),
        "vector_lane_operations": sum(item.aiv_ops for item in work_items),
        "unresolved": [
            "loaded_kernel_binary", "native_api_internal_dispatch_and_kernel_count",
            "instruction_class_service_for_exp_divide_and_tanh",
            "cache_residency_and_backend_tile_mapping", "host_api_allocator_and_event_dispatch_gaps",
        ],
        "interpretation": (
            "Complete declared API dataflow; analytical device service estimate, "
            "not an identified native kernel implementation or event duration."
        ),
    }
    return tuple(nodes), coverage


def build_activation_call(spec: ActivationCallSpec) -> ActivationCall:
    """Construct one complete closure; the common call runner owns repetition."""
    nodes, coverage = _build_activation_nodes_logical(spec)
    return ActivationCall(spec, nodes, select_callback_programs({}), coverage, nodes=nodes)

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
    phase = _text(value or "primitive", cann_symbols.CANN_ERROR_CALL_PHASE_INVALID)
    if phase not in NATIVE_PHASES:
        raise ModelingError(cann_symbols.CANN_ERROR_CALL_PHASE_UNSUPPORTED.format(phase=phase))
    return phase


def _shape(value: ReportValue, name: str) -> _Shape:
    if _is_mapping(value):
        value = value.get("shape")
    if isinstance(value, (str, bytes)) or not _is_sequence(value) or not value:
        raise ModelingError(cann_symbols.CANN_ERROR_CALL_TENSOR_SHAPE_INVALID.format(name=name))
    shape = []
    for item in value:
        shape.append(_positive_integer(item, cann_symbols.CANN_ERROR_CALL_TENSOR_SHAPE_INVALID.format(name=name)))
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


def _first_in_sources(sources: Sequence[ReportValue], keys: Sequence[str], default: int | None = None) -> ReportValue:
    for src in sources:
        if _is_mapping(src):
            for key in keys:
                if (val := src.get(key)) is not None:
                    return val
    return default


def _named_shape(arguments: _CallArguments, tensor_keys: Sequence[str], arg_keys: Sequence[str] = ()) -> _Shape | None:
    _, shape = _tensor(arguments, *tensor_keys)
    if shape is not None:
        return shape
    for key in arg_keys:
        if arguments.get(key) is not None:
            return _shape(arguments[key], key)
    return None


def _broadcast_batch_shape(left: _Shape, right: _Shape) -> _Shape:
    max_len = max(len(left), len(right))
    result: list[int] = []
    for a, b in zip((1,) * (max_len - len(left)) + left, (1,) * (max_len - len(right)) + right, strict=True):
        if a == b or b == 1:
            result.append(a)
        elif a == 1:
            result.append(b)
        else:
            raise ModelingError(cann_symbols.CANN_ERROR_MATMUL_WEIGHT_BATCH_MISMATCH)
    return tuple(result)


def _parse_indexed_group_list(raw: Sequence[ReportValue]) -> tuple[int, ...]:
    counts: list[int] = []
    for item in raw:
        if isinstance(item, (str, bytes)) or not _is_sequence(item) or len(item) != GROUP_LIST_PAIR_LEN:
            raise ModelingError(cann_symbols.CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID)
        _nonnegative_integer(item[0], cann_symbols.CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID)
        counts.append(_nonnegative_integer(item[1], cann_symbols.CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID))
    return tuple(counts)


def _expert_rows_and_semantics(arguments: _CallArguments) -> tuple[_Shape, str] | tuple[None, None]:
    attrs = raw_attrs if _is_mapping(raw_attrs := arguments.get("attrs")) else {}
    if arguments.get("expert_rows") is not None:
        raw, explicit_direct = arguments["expert_rows"], True
    elif arguments.get("group_list") is not None:
        raw, explicit_direct = arguments["group_list"], False
    else:
        return None, None
    if isinstance(raw, (str, bytes)) or not _is_sequence(raw) or not raw:
        raise ModelingError(cann_symbols.CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID)
    if explicit_direct:
        counts = tuple(_nonnegative_integer(v, cann_symbols.CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID) for v in raw)
        semantics = "direct_counts"
    else:
        raw_type = arguments.get("group_list_type", attrs.get("group_list_type"))
        list_type = (
            _nonnegative_integer(raw_type, cann_symbols.CANN_ERROR_GROUPED_MATMUL_GROUP_LIST_TYPE_INVALID)
            if raw_type is not None else None
        )
        if list_type not in (None, GROUP_LIST_TYPE_CUMULATIVE, GROUP_LIST_TYPE_COUNTS, GROUP_LIST_TYPE_INDEX_COUNT):
            raise ModelingError(cann_symbols.CANN_ERROR_GROUPED_MATMUL_GROUP_LIST_TYPE_INVALID)
        if list_type == GROUP_LIST_TYPE_INDEX_COUNT:
            counts, semantics = _parse_indexed_group_list(raw), "indexed_counts"
        else:
            values = tuple(_nonnegative_integer(v, cann_symbols.CANN_ERROR_GROUPED_MATMUL_EXPERT_ROWS_INVALID) for v in raw)
            monotonic = len(values) > 1 and all(values[i] >= values[i - 1] for i in range(1, len(values)))
            if list_type == GROUP_LIST_TYPE_CUMULATIVE or (list_type != GROUP_LIST_TYPE_COUNTS and monotonic):
                counts = _difference_cumulative(values, cann_symbols.CANN_ERROR_GROUPED_MATMUL_GROUP_LIST_NON_MONOTONIC)
                semantics = "cumulative_offsets"
            else:
                counts, semantics = values, "direct_counts"
    if not any(counts):
        raise ModelingError(cann_symbols.CANN_ERROR_GROUPED_MATMUL_REQUIRES_ACTIVE_EXPERT)
    return counts, semantics


def _grouped_matmul_axis(arguments: _CallArguments) -> int:
    attrs = raw_attrs if _is_mapping(raw_attrs := arguments.get("attrs")) else {}
    raw = arguments.get("group_type", attrs.get("group_type", GROUP_TYPE_M))
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ModelingError(cann_symbols.CANN_ERROR_GROUPED_MATMUL_GROUP_TYPE_INVALID)
    return raw


def _tensor_layout(arguments: _CallArguments, *names: str) -> str:
    if _is_mapping(tensors := arguments.get("tensors")):
        for name in names:
            if _is_mapping(raw := tensors.get(name)) and raw.get("layout") is not None:
                return str(raw["layout"]).strip().upper()
    return ""


def _optional_tensor_shape(arguments: _CallArguments, *names: str) -> _TensorShape:
    if _is_mapping(tensors := arguments.get("tensors")):
        for name in names:
            raw = tensors.get(name)
            if raw is not None and (not _is_mapping(raw) or raw.get("shape") is not None):
                return name, _shape(raw, name)
    return None, None


def _matrix_geometry(arguments: _CallArguments, kind: str, symbol: str = "") -> tuple[int, int, int, int, int, TensorLayout]:
    """Return ``(m, n, k, groups, group_type, weight_layout)`` for one standalone matrix ABI."""
    attrs = raw_attrs if _is_mapping(raw_attrs := arguments.get("attrs")) else {}
    x_shape = _named_shape(arguments, ("x", "input", "activation", "a"), ("x_shape",))
    w_shape = _named_shape(arguments, ("weight", "w", "b"), ("weight_shape",))
    _, out_shape = _optional_tensor_shape(arguments, "out", "output", "y")
    transpose_a = bool(arguments.get("transpose_a", attrs.get("transpose_a", False)))
    transpose_b = bool(arguments.get("transpose_b", attrs.get("transpose_b", False)))
    x_batch_dims: _Shape = ()
    m: int | None = None
    n: int | None = None
    k: int | None = None
    if x_shape is None and arguments.get("shape") is not None:
        shape = _shape(arguments["shape"], "shape")
        if len(shape) != MATMUL_SHAPE_DIMS:
            raise ModelingError(cann_symbols.CANN_ERROR_MATMUL_SHAPE_REQUIRES_M_N_K)
        m, n, k = shape
    elif x_shape is not None:
        if len(x_shape) < MATRIX_MIN_RANK:
            raise ModelingError(cann_symbols.CANN_ERROR_MATMUL_REQUIRES_RANK_AT_LEAST_TWO_ACTIVATION)
        x_batch_dims = _leading_batch_shape(x_shape)
        m, k = (x_shape[-1], x_shape[-2]) if transpose_a else x_shape[-2:]
    w_batch_dims: _Shape = ()
    weight_count = 1
    w_layout = _tensor_layout(arguments, "weight", "w", "b")
    is_nz_weight = w_layout == "FRACTAL_NZ" or (
        str(symbol).endswith("WeightNz") and w_shape is not None and len(w_shape) >= NZ_WEIGHT_MIN_RANK
    )
    if w_shape is not None:
        if is_nz_weight:
            if len(w_shape) < NZ_WEIGHT_MIN_RANK:
                raise ModelingError(cann_symbols.CANN_ERROR_MATMUL_NZ_WEIGHT_REQUIRES_RANK_AT_LEAST_FOUR)
            w_batch_dims = w_shape[:-NZ_WEIGHT_MIN_RANK]
            weight_count = math.prod(w_batch_dims) if w_batch_dims else 1
            c1, r1, r0, c0 = w_shape[-NZ_WEIGHT_MIN_RANK:]
            padded_n, padded_k = (r1 * r0, c1 * c0) if transpose_b else (c1 * c0, r1 * r0)
            if k is not None and k > padded_k:
                raise ModelingError(cann_symbols.CANN_ERROR_MATMUL_WEIGHT_K_DIMENSION_MISMATCH)
            k = padded_k if k is None else k
            if out_shape is not None:
                if len(out_shape) < MATRIX_MIN_RANK:
                    raise ModelingError(cann_symbols.CANN_ERROR_MATMUL_REQUIRES_RANK_AT_LEAST_TWO_OUTPUT)
                if out_shape[-1] > padded_n:
                    raise ModelingError(cann_symbols.CANN_ERROR_MATMUL_WEIGHT_N_DIMENSION_MISMATCH)
                n = out_shape[-1]
            else:
                n = padded_n
        else:
            if len(w_shape) < MATRIX_MIN_RANK:
                raise ModelingError(cann_symbols.CANN_ERROR_MATMUL_REQUIRES_RANK_AT_LEAST_TWO_WEIGHT)
            w_batch_dims = _leading_batch_shape(w_shape)
            weight_count = math.prod(w_batch_dims) if w_batch_dims else 1
            first, second = w_shape[-2:]
            n, weight_k = (first, second) if transpose_b else (second, first)
            if k is not None and weight_k != k:
                raise ModelingError(cann_symbols.CANN_ERROR_MATMUL_WEIGHT_K_DIMENSION_MISMATCH)
            k = weight_k if k is None else k
    group_type = _grouped_matmul_axis(arguments) if kind == NATIVE_GROUPED_KIND else GROUP_TYPE_M
    rows = _expert_rows_and_semantics(arguments)[0] if kind == NATIVE_GROUPED_KIND else None
    if rows is not None and group_type == GROUP_TYPE_K:
        if k is not None and sum(rows) > k:
            raise ModelingError(cann_symbols.CANN_ERROR_GROUPED_MATMUL_K_EXCEEDS_OPERAND)
        k, groups, batch = sum(rows), sum(1 for v in rows if v), (math.prod(x_batch_dims) if x_batch_dims else 1)
    elif rows is not None:
        m, groups, batch = sum(rows), sum(1 for v in rows if v), 1
    elif kind == NATIVE_GROUPED_KIND:
        batch = math.prod(x_batch_dims) if x_batch_dims else 1
        groups = _positive_integer(arguments.get("groups", weight_count), cann_symbols.CANN_ERROR_GROUPED_MATMUL_REQUIRES_POSITIVE_GROUPS)
        if weight_count not in (1, groups):
            raise ModelingError(cann_symbols.CANN_ERROR_GROUPED_MATMUL_WEIGHT_GROUP_MISMATCH)
    else:
        out_batch = _broadcast_batch_shape(x_batch_dims, w_batch_dims)
        batch, groups = (math.prod(out_batch) if out_batch else 1), max(1, weight_count)
    m = _positive_integer(arguments.get("m", m), cann_symbols.CANN_ERROR_MATMUL_REQUIRES_POSITIVE_M) * batch
    n = _positive_integer(arguments.get("n", n), cann_symbols.CANN_ERROR_MATMUL_REQUIRES_POSITIVE_N)
    k = _positive_integer(arguments.get("k", k), cann_symbols.CANN_ERROR_MATMUL_REQUIRES_POSITIVE_K)
    return m, n, k, groups, group_type, parse_tensor_layout("FRACTAL_NZ" if is_nz_weight else (w_layout or "ND"))


def _default_matrix_output_dtype(activation: str, weight: str) -> str:
    floats = [_canonical_dtype(d) for d in (activation, weight) if d in NATIVE_VECTOR_DTYPES]
    if "fp32" in floats:
        return "fp32"
    return "fp16" if floats and all(d == "fp16" for d in floats) else NATIVE_DEFAULT_DTYPE


def _quant_spec(symbol: str, kind: str, arguments: _CallArguments) -> tuple[QuantSpec, str]:
    from mindie_agent.sim.schema.model_types import QuantSpec

    quantized = kind == NATIVE_GROUPED_KIND or "QuantBatchMatmul" in symbol
    activation = _dtype(
        arguments.get("activation_dtype") or arguments.get("dtype")
        or _optional_tensor_dtype(arguments, ("x", "input", "a"), NATIVE_MATRIX_DTYPES, cann_symbols.CANN_ERROR_CALL_ACTIVATION_DTYPE_UNSUPPORTED)
        or ("int8" if quantized else NATIVE_DEFAULT_DTYPE),
        NATIVE_MATRIX_DTYPES, cann_symbols.CANN_ERROR_CALL_ACTIVATION_DTYPE_UNSUPPORTED,
    )
    weight = _dtype(
        arguments.get("weight_dtype")
        or _optional_tensor_dtype(arguments, ("weight", "w", "b"), NATIVE_MATRIX_DTYPES, cann_symbols.CANN_ERROR_CALL_WEIGHT_DTYPE_UNSUPPORTED)
        or activation,
        NATIVE_MATRIX_DTYPES, cann_symbols.CANN_ERROR_CALL_WEIGHT_DTYPE_UNSUPPORTED,
    )
    output = _dtype(
        arguments.get("output_dtype")
        or _optional_tensor_dtype(arguments, ("output", "out", "y"), NATIVE_VECTOR_DTYPES, cann_symbols.CANN_ERROR_CALL_OUTPUT_DTYPE_UNSUPPORTED)
        or _default_matrix_output_dtype(activation, weight),
        NATIVE_VECTOR_DTYPES, cann_symbols.CANN_ERROR_CALL_OUTPUT_DTYPE_UNSUPPORTED,
    )
    name = _GROUPED_RECIPE if kind == NATIVE_GROUPED_KIND else _QUANT_RECIPE if quantized else _MATRIX_RECIPE
    return QuantSpec(name=name, weight_format=weight, activation_format=activation, output_format=output), activation


_INT8_SCALE_OFFSET_COLS = 2


_SIMPLE_MATRIX_LAYOUTS: Mapping[str, str] = MappingProxyType({
    "fp32": "fp32", "float32": "fp32", "int8": "int8_per_channel", "w8a8": "int8_per_channel",
    "fp16": "fp16", "float16": "fp16",
})


def _matrix_layout_name(fmt: str, quant: QuantSpec) -> str:
    if fmt in FP4_FORMATS:
        return f"fp4_group{max(1, quant.expert_block)}_packed"
    if fmt in W4A16_WEIGHT_FORMATS:
        return (
            f"int4_group{int(quant.expert_block)}_packed" if int(quant.expert_block) > 1
            else "int4_packed_per_channel"
        )
    if fmt in FP8_FORMATS:
        return (
            f"fp8_block{quant.weight_block[0]}x{quant.weight_block[1]}_{quant.scale_format}"
            if quant.weight_block[0] > 0 else "fp8_rowwise"
        )
    if fmt in _SIMPLE_MATRIX_LAYOUTS:
        return _SIMPLE_MATRIX_LAYOUTS[fmt]
    return "bf16"


def _build_matrix_logical(
    arguments: _CallArguments, symbol: str, kind: str, recipe: str, family: str,
) -> tuple[LogicalOpNode, _CallProjectionMeta]:
    m, n, k, groups, group_type, weight_layout = _matrix_geometry(arguments, kind, symbol=symbol)
    quant, activation = _quant_spec(symbol, kind, arguments)
    resolved_q = quant.for_category("linear")
    rows, group_encoding = _expert_rows_and_semantics(arguments) if kind == NATIVE_GROUPED_KIND else (None, "none")
    encoding: Literal["key_value", "cumsum", "count", "none"] = (
        "key_value" if group_encoding == "indexed_counts" else
        "cumsum" if group_encoding == "cumulative_offsets" else "count" if rows is not None else "none"
    )
    grouped = kind == NATIVE_GROUPED_KIND
    phase = _phase(arguments.get("phase"))
    compute, default_act = compute_dtype_for(resolved_q, "linear")
    act = activation or default_act
    out_dtype = matrix_output_format(
        resolved_q, "linear", activation_dtype=act, prequant=resolved_q.native_format or "",
    )
    weight_banks = 1 if group_type == GROUP_TYPE_K else groups
    weight_bytes = (
        packed_weight_bytes(resolved_q, n, k, "linear", count=max(1, weight_banks)) if m else 0.0
    )
    input_bytes = float(m * k) * float(dtype_bytes(act))
    out_mult = groups if group_type == GROUP_TYPE_K else 1
    output_bytes = float(out_mult * m * n) * float(dtype_bytes(out_dtype))
    group, scale_format, scale_shape, scale_bytes = activation_scales(resolved_q, act, m, k)
    mte2_bytes = input_bytes + weight_bytes + scale_bytes
    flops = float(FLOPS_PER_FMA * m * n * k)
    fmt = packed_weight_format(resolved_q, "linear")
    unit_total = float(resolved_q.matrix_bytes(n, k, "linear"))
    weight_elements = weight_bytes / (unit_total / float(n * k)) if unit_total > 0 else 0.0
    abi = precision_abi_for_gemm(
        resolved_q, "linear", activation_dtype=act, output_dtype=out_dtype, compute_dtype=compute,
        prequant_dtype=resolved_q.native_format or "",
        act_group=Slot.of(group if scale_bytes > 0 else 0),
        act_scale_format=Slot.of(scale_format if scale_bytes > 0 else ""),
        act_scale_bytes=Slot.of(scale_bytes),
    )
    quant_contract = OpQuantContract(
        weight_layout=Slot.of(weight_layout), linear_method=Slot.of(abi.linear_method),
        precision_abi_signature=Slot.of(abi.abi_signature), weight_block=weight_block_slot(abi),
        weight_format=Slot.of(parse_numeric_format(fmt)), weight_dtype=Slot.of(_dtype_code(fmt)),
        activation_format=Slot.of(_dtype_code(act)), input_format=Slot.of(parse_numeric_format(act)),
        output_format=Slot.of(parse_numeric_format(out_dtype)),
        compute_format=Slot.of(parse_numeric_format(compute)),
        compute_format_origin=Slot.of(op_enums.parse_compute_format_origin("catalog_default")),
        packed_weight_bytes=Slot.of(int(weight_bytes)),
        weight_payload_bytes=(
            Slot.of(weight_bytes * resolved_q.matrix_payload_bytes(n, k, "linear") / unit_total)
            if unit_total > 0 else EMPTY_SLOT
        ),
        activation_group_size=Slot.of(group) if scale_bytes > 0 else EMPTY_SLOT,
        activation_scale_format=Slot.of(op_enums.parse_scale_format(scale_format)) if scale_bytes > 0 else EMPTY_SLOT,
        activation_scale_shape=Slot.of(scale_shape) if scale_bytes > 0 else EMPTY_SLOT,
        activation_scale_bytes=Slot.of(scale_bytes) if scale_bytes > 0 else EMPTY_SLOT,
    )
    groupwise_dequant = (
        fmt in W4A16_WEIGHT_FORMATS and compute not in {"int8", "int4"} and m > 0 and weight_elements > 0
    )
    if fmt not in _HIGH_PRECISION_GEMM_FORMATS:
        quant_contract = replace(
            quant_contract,
            weight_scale_format=Slot.of(op_enums.parse_scale_format(resolved_q.execution_weight_scale_format())),
            weight_scale_bytes=Slot.of(resolved_q.execution_weight_scale_bytes()),
            dequant=Slot.of(op_enums.parse_dequantization(
                "groupwise_fused" if groupwise_dequant
                else "fused" if fmt in FP4_FORMATS | W4A16_WEIGHT_FORMATS else "none",
            )),
        )
    vector_ops = 0.0
    if groupwise_dequant:
        quant_contract = replace(
            quant_contract, dequant_ops_per_weight=Slot.of(float(W4A16_DEQUANT_OPS_PER_WEIGHT)),
            dequant_weight_elements=Slot.of(weight_elements),
        )
        vector_ops = W4A16_DEQUANT_OPS_PER_WEIGHT * weight_elements
    if fmt in {"int8", "w8a8"} and act == "int8" and group >= k and out_dtype in _HIGH_PRECISION_GEMM_FORMATS:
        meta_cols = 1 if resolved_q.execution_int8_weight_metadata() == "scale_only" else _INT8_SCALE_OFFSET_COLS
        scale_kind: Literal["scale_only", "scale_offset"] = "scale_only" if meta_cols == 1 else "scale_offset"
        col_width = meta_cols * resolved_q.execution_weight_scale_bytes()
        operations = int8_dequant_ops_per_output(out_dtype)
        vector_ops = float(operations * m * n)
        quant_contract = replace(
            quant_contract, int8_weight_metadata=Slot.of(scale_kind),
            matrix_epilogue=Slot.of(MatrixEpilogueContract(
                scale_bytes, weight_bytes * col_width / (k + col_width), operations,
            )),
        )
    kernel_family = parse_kernel_family(family)
    work = ResourceWorkTerms(
        aic_flops=((_compute_precision(compute), flops),) if flops else (),
        aiv_ops=vector_ops, hbm_read_bytes=mte2_bytes, hbm_write_bytes=output_bytes,
        mte2_aic_bytes=mte2_bytes, mte3_bytes=output_bytes,
    )
    execution = OpExecutionContract(
        lowering=OpLoweringContract(
            api=Slot.of(symbol), aclnn_symbol=Slot.of(SymbolName(symbol)),
            implementation=Slot.of(recipe), semantic_family=Slot.of(OpFamilyId(family)),
            program_kind=Slot.of("matmul"), matrix_groups=Slot.of(groups),
            matrix_group_rows=tuple(rows or ()),
            matrix_mapping_domain=Slot.of("k" if group_type == GROUP_TYPE_K else "aggregate_experts")
            if grouped else EMPTY_SLOT,
            matrix_weight_bank_groups=Slot.of(weight_banks), resource_work=Slot.of(work),
        ),
        matrix=Slot.of(MatrixExecutionDeclaration(
            matrix_shape=Slot.of((m, n, k)), quant_category=Slot.of(ResourceKey("linear")),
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
    node = LogicalOpNode(
        op_id=cann_symbols.CANN_CALL_OP_ID, semantic_kind=kernel_family, layer_idx=0, role=_ssa_role(phase),
        logical_inputs=(), logical_outputs=(_make_tensor_spec("y", (m, n), out_dtype, output_bytes),),
        data_deps=(), control_deps=(), quant_role=kernel_family,
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(m, n, k))),
        quant=quant_contract, execution=execution,
        semantics=Slot.of(LinearSemantics(
            group_mode="grouped" if grouped else "none", group_list_encoding=encoding,
            act_quant=QuantPlaneSpec("unquantized", _dtype_code(activation)),
            weight_quant=QuantPlaneSpec("unquantized", _dtype_code(quant.weight_format)),
            output_quant=QuantPlaneSpec("unquantized", _dtype_code(quant.output_format)),
        )),
    )
    return node, _CallProjectionMeta(
        dtype=compute, shape=(m, n, k), layout=_matrix_layout_name(fmt, resolved_q),
    )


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
                              cann_symbols.CANN_ERROR_CALL_TENSOR_DTYPE_UNSUPPORTED)
    return _dtype(arguments.get("dtype", fallback), NATIVE_VECTOR_DTYPES,
                  cann_symbols.CANN_ERROR_CALL_DTYPE_UNSUPPORTED)


def _vector_geometry(arguments: _CallArguments, *, kind: str = "") -> tuple[int, int]:
    shape = _named_shape(arguments, ("x", "input", "src", "self", "dst", "output"), ("x_shape", "shape"))
    if shape is not None:
        gamma = _tensor(arguments, "gamma", "weight")[1] if kind in {"rmsnorm", "add_rmsnorm"} else None
        if gamma is not None:
            if len(gamma) > len(shape) or shape[-len(gamma):] != gamma:
                raise ModelingError(cann_symbols.CANN_ERROR_RMSNORM_GAMMA_SHAPE_MISMATCH)
            default_rows = math.prod(shape[:-len(gamma)]) if len(shape) > len(gamma) else 1
            default_cols = math.prod(gamma)
        else:
            default_rows, default_cols = (math.prod(shape[:-1]) if len(shape) > 1 else 1), shape[-1]
        rows = arguments.get("rows", arguments.get("tokens", default_rows))
        cols = _first_in_sources((arguments,), ("columns", "cols", "hidden", "width"), default_cols)
        return (
            _positive_integer(rows, cann_symbols.CANN_ERROR_VECTOR_REQUIRES_POSITIVE_ROWS),
            _positive_integer(cols, cann_symbols.CANN_ERROR_VECTOR_REQUIRES_POSITIVE_COLUMNS),
        )
    if "elements" in arguments:
        return 1, _positive_integer(arguments["elements"], cann_symbols.CANN_ERROR_VECTOR_REQUIRES_POSITIVE_ELEMENTS)
    return (
        _positive_integer(arguments.get("rows", arguments.get("tokens")), cann_symbols.CANN_ERROR_VECTOR_REQUIRES_POSITIVE_ROWS),
        _positive_integer(
            _first_in_sources((arguments,), ("columns", "cols", "hidden", "width")),
            cann_symbols.CANN_ERROR_VECTOR_REQUIRES_POSITIVE_COLUMNS,
        ),
    )


def _swiglu_geometry(arguments: _CallArguments) -> tuple[int, int, tuple[int, int]]:
    attrs = raw_attrs if _is_mapping(raw_attrs := arguments.get("attrs")) else {}
    raw_shape = _named_shape(arguments, ("x", "input"), ("x_shape", "shape"))
    if raw_shape is not None:
        raw_dim = attrs.get("dim", arguments.get("dim", -1))
        if isinstance(raw_dim, bool) or not isinstance(raw_dim, int):
            raise ModelingError(cann_symbols.CANN_ERROR_SWIGLU_SPLIT_AXIS_INVALID)
        rank = len(raw_shape)
        axis = raw_dim + rank if raw_dim < 0 else raw_dim
        if axis < 0 or axis >= rank or raw_shape[axis] % SWIGLU_SPLIT_PARTS != 0:
            raise ModelingError(cann_symbols.CANN_ERROR_SWIGLU_SPLIT_AXIS_INVALID)
        out_shape = tuple(dim // SWIGLU_SPLIT_PARTS if idx == axis else dim for idx, dim in enumerate(raw_shape))
        return math.prod(raw_shape), math.prod(out_shape), (math.prod(out_shape[:-1]) if len(out_shape) > 1 else 1, out_shape[-1])
    rows, columns = _vector_geometry(arguments, kind="swiglu")
    return SWIGLU_SPLIT_PARTS * rows * columns, rows * columns, (rows, columns)


def _broadcast_compatible(src_shape: _Shape, dst_shape: _Shape) -> bool:
    if len(src_shape) > len(dst_shape):
        return False
    offset = len(dst_shape) - len(src_shape)
    return all(src_dim in (1, dst_shape[offset + idx]) for idx, src_dim in enumerate(src_shape))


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
    dtype = _tensor_dtype(arguments, ("src", "x", "input", "self"), NATIVE_DEFAULT_DTYPE)
    dst_dtype = _optional_tensor_dtype(
        arguments, ("self", "dst", "output", "out"), NATIVE_VECTOR_DTYPES,
        cann_symbols.CANN_ERROR_INPLACE_COPY_OUTPUT_DTYPE_UNSUPPORTED,
    )
    target = _dtype(arguments.get("output_dtype") or dst_dtype or dtype, NATIVE_VECTOR_DTYPES, cann_symbols.CANN_ERROR_INPLACE_COPY_OUTPUT_DTYPE_UNSUPPORTED)
    _, src_shape = _tensor(arguments, "src", "x", "input")
    _, dst_shape = _tensor(arguments, "self", "dst", "output", "out")
    if src_shape is not None and dst_shape is not None:
        if not _broadcast_compatible(src_shape, dst_shape):
            raise ModelingError(cann_symbols.CANN_ERROR_INPLACE_COPY_BROADCAST_MISMATCH)
        src_el, dst_el = math.prod(src_shape), math.prod(dst_shape)
        rows, columns = (math.prod(dst_shape[:-1]) if len(dst_shape) > 1 else 1), dst_shape[-1]
    else:
        rows, columns = _vector_geometry(arguments, kind="tensor_copy")
        src_el = dst_el = rows * columns
    cast_ops = CAST_OPS_PER_ELEM if _canonical_dtype(dtype) != _canonical_dtype(target) else 0.0
    return dtype, dst_el, cast_ops, src_el * dtype_bytes(dtype), dst_el * dtype_bytes(target), (rows, columns), {
        "input_format": dtype, "output_format": target, "copy_semantics": "inplace_copy_into_destination",
    }


def _vector_work(kind: str, arguments: _CallArguments) -> _VectorWork:
    if kind == "swiglu":
        dtype = _tensor_dtype(arguments, ("x", "input", "gate"), NATIVE_DEFAULT_DTYPE)
        in_el, out_el, out_shape = _swiglu_geometry(arguments)
        b = dtype_bytes(dtype)
        return dtype, out_el, SWIGLU_OPS_PER_ELEM, in_el * b, out_el * b, out_shape, {
            "activation_kind": "swiglu", "gate_layout": "gate_first",
        }
    if kind == "tensor_copy":
        return _tensor_copy_work(arguments)
    rows, columns = _vector_geometry(arguments, kind=kind)
    elements = rows * columns
    if kind in {"rmsnorm", "add_rmsnorm"}:
        dtype = _tensor_dtype(arguments, ("x", "residual", "gamma") if kind == "add_rmsnorm" else ("x", "input", "gamma"), NATIVE_DEFAULT_DTYPE)
        gamma_dt = _optional_tensor_dtype(arguments, ("gamma", "weight"), NATIVE_VECTOR_DTYPES, cann_symbols.CANN_ERROR_CALL_TENSOR_DTYPE_UNSUPPORTED) or dtype
        res_b = dtype_bytes(_optional_tensor_dtype(arguments, ("residual",), NATIVE_VECTOR_DTYPES, cann_symbols.CANN_ERROR_CALL_TENSOR_DTYPE_UNSUPPORTED) or dtype) if kind == "add_rmsnorm" else 0.0
        per_el = dtype_bytes(dtype) + res_b
        read = elements * per_el + columns * dtype_bytes(gamma_dt)
        write = elements * per_el + rows * dtype_bytes("fp32")
        fields: _VectorFields = {"reduction_width": columns, "norm_has_weight": True, "norm_gamma_dtype": gamma_dt}
        if kind == "add_rmsnorm":
            fields["norm_has_residual"] = True
        return dtype, elements, ADD_RMSNORM_OPS_PER_ELEM if kind == "add_rmsnorm" else RMSNORM_OPS_PER_ELEM, read, write, (rows, columns), fields
    if kind == "quantize":
        dtype = _tensor_dtype(arguments, ("x", "input"), NATIVE_DEFAULT_DTYPE)
        output = _dtype(
            arguments.get("output_dtype")
            or _optional_tensor_dtype(arguments, ("y", "out", "output"), NATIVE_QUANT_OUTPUT_DTYPES, cann_symbols.CANN_ERROR_DYNAMIC_QUANT_OUTPUT_DTYPE_UNSUPPORTED)
            or "int8",
            NATIVE_QUANT_OUTPUT_DTYPES, cann_symbols.CANN_ERROR_DYNAMIC_QUANT_OUTPUT_DTYPE_UNSUPPORTED,
        )
        smooth_shape = _named_shape(arguments, NATIVE_SMOOTH_SCALE_KEYS, NATIVE_SMOOTH_SCALE_KEYS)
        smooth_read, smooth_dtype = 0.0, None
        if smooth_shape is not None:
            if smooth_shape[-1] != columns:
                raise ModelingError(cann_symbols.CANN_ERROR_DYNAMIC_QUANT_SMOOTH_SCALES_SHAPE_MISMATCH)
            smooth_dtype = _optional_tensor_dtype(arguments, NATIVE_SMOOTH_SCALE_KEYS, NATIVE_VECTOR_DTYPES, cann_symbols.CANN_ERROR_CALL_TENSOR_DTYPE_UNSUPPORTED) or dtype
            smooth_read = math.prod(smooth_shape) * dtype_bytes(smooth_dtype)
        scale_bytes = float(rows * dtype_bytes("fp32"))
        extra: _VectorFields = {
            "input_format": dtype, "output_format": output, "primary_output": "payload",
            "activation_scale_format": "fp32", "activation_scale_shape": (rows,), "activation_scale_bytes": scale_bytes,
        }
        if smooth_dtype is not None:
            extra["smooth_scales_dtype"] = smooth_dtype
        return (
            dtype, elements, DYNAMIC_QUANT_OPS_PER_ELEM + (DYNAMIC_QUANT_SMOOTH_OPS_PER_ELEM if smooth_shape is not None else 0),
            elements * dtype_bytes(dtype) + smooth_read, elements * dtype_bytes(output) + scale_bytes, (rows, columns), extra,
        )
    raise ModelingError(cann_symbols.CANN_ERROR_VECTOR_KIND_UNSUPPORTED.format(kind=kind))


def _build_vector_logical(
    arguments: _CallArguments, symbol: str, vector_kind: str, recipe: str, family: str,
) -> tuple[LogicalOpNode, _CallProjectionMeta]:
    dtype, elements, ops_per_element, read, write, shape, extra = _vector_work(vector_kind, arguments)
    phase = _phase(arguments.get("phase"))
    returns = ("activation_scales",) if vector_kind == "quantize" else ()
    pointwise = OpPointwiseContract(
        activation=Slot.of("swiglu") if vector_kind == "swiglu" else EMPTY_SLOT,
        reduction_width=Slot.of(extra["reduction_width"]) if "reduction_width" in extra else EMPTY_SLOT,
        norm_has_weight=Slot.of(True) if vector_kind in {"rmsnorm", "add_rmsnorm"} else EMPTY_SLOT,
    )
    in_fmt = extra.get("input_format") or dtype
    out_fmt = extra.get("output_format") or dtype
    quant_contract = OpQuantContract(
        input_format=Slot.of(parse_numeric_format(in_fmt)),
        output_format=Slot.of(parse_numeric_format(out_fmt)),
        activation_scale_format=Slot.of(DTypeCode.FP32) if returns else EMPTY_SLOT,
        activation_scale_shape=Slot.of(extra["activation_scale_shape"]) if "activation_scale_shape" in extra else EMPTY_SLOT,
        activation_scale_bytes=Slot.of(extra["activation_scale_bytes"]) if "activation_scale_bytes" in extra else EMPTY_SLOT,
    )
    work = ResourceWorkTerms(
        aiv_ops=float(max(0, elements)) * float(ops_per_element),
        hbm_read_bytes=float(read), hbm_write_bytes=float(write),
        mte2_aiv_bytes=float(read), mte3_bytes=float(write),
    )
    outputs = [_make_tensor_spec("payload" if returns else "y", shape, out_fmt)]
    if returns and "activation_scale_shape" in extra and "activation_scale_bytes" in extra:
        outputs.append(TensorSpec(
            "activation_scales", extra["activation_scale_shape"], DTypeCode.FP32, round(extra["activation_scale_bytes"]),
        ))
    semantics: Slot[NormPointwiseSemantics] = (
        Slot.of(NormPointwiseSemantics(
            op_kind="rmsnorm" if vector_kind == "rmsnorm" else
            "add_rmsnorm" if vector_kind == "add_rmsnorm" else "pointwise",
            eps=EMPTY_SLOT, gamma_offset=0.0, has_weight=pointwise.norm_has_weight.value_or(False),
            has_norm_bias=False, residual_order="pre_add_emit_both" if vector_kind == "add_rmsnorm" else "none",
            gated_norm_order="none", variance_reduction=EMPTY_SLOT,
            activation=ActivationScalarSpec("swiglu" if vector_kind == "swiglu" else "none"), cast_spec=EMPTY_SLOT,
        )) if vector_kind in {"swiglu", "rmsnorm", "add_rmsnorm"} else EMPTY_SLOT
    )
    kernel_family = parse_kernel_family(family)
    node = LogicalOpNode(
        op_id=cann_symbols.CANN_CALL_OP_ID, semantic_kind=kernel_family, layer_idx=0, role=_ssa_role(phase),
        logical_inputs=(), logical_outputs=tuple(outputs), data_deps=(), control_deps=(), quant_role=kernel_family,
        ports=OpPortContract(primary_output=Slot.of(PortName("payload")) if returns else EMPTY_SLOT),
        quant=quant_contract, semantics=semantics,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                api=Slot.of(symbol), aclnn_symbol=Slot.of(SymbolName(symbol)),
                implementation=Slot.of(recipe), semantic_family=Slot.of(OpFamilyId(family)),
                resource_work=Slot.of(work),
            ),
            pointwise=pointwise,
        ),
    )
    return node, _CallProjectionMeta(dtype=dtype, shape=shape)


def _decode_attention_tensor(
    shape: _Shape, layout: str | None, *, role: str, expected_heads: int | None = None, head_dim: int | None = None,
) -> tuple[int, int, int, int]:
    """Decode ``(batch, heads, tokens, dim)`` honoring CANN ``input_layout``."""
    if layout is None:
        if len(shape) == ATTN_BATCHED_RANK:
            return shape[0], shape[1], shape[2], shape[3]
        if len(shape) == ATTN_UNBATCHED_RANK:
            return 1, shape[0], shape[1], shape[2]
        raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_ROLE_REQUIRES_RANK_THREE_OR_FOUR.format(role=role))
    if layout in {"BNSD", "BNSD_NBSD", "BSND"}:
        if len(shape) != ATTN_BATCHED_RANK:
            raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_ROLE_LAYOUT_RANK_MISMATCH.format(role=role, layout=layout))
        return (shape[0], shape[2], shape[1], shape[3]) if layout == "BSND" else (shape[0], shape[1], shape[2], shape[3])
    if layout == "TND":
        if len(shape) != ATTN_UNBATCHED_RANK:
            raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_ROLE_LAYOUT_RANK_MISMATCH.format(role=role, layout=layout))
        return 1, shape[1], shape[0], shape[2]
    if layout in {"BSH", "SBH"}:
        if len(shape) != ATTN_UNBATCHED_RANK:
            raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_ROLE_LAYOUT_RANK_MISMATCH.format(role=role, layout=layout))
        batch, tokens, hidden = shape if layout == "BSH" else (shape[1], shape[0], shape[2])
        if expected_heads is not None:
            if hidden % expected_heads != 0:
                raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_ROLE_HIDDEN_NOT_DIVISIBLE_BY_HEADS.format(role=role))
            return batch, expected_heads, tokens, hidden // expected_heads
        if head_dim is not None and hidden % head_dim == 0:
            return batch, hidden // head_dim, tokens, head_dim
        raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_ROLE_REQUIRES_HEAD_NUM_FOR_LAYOUT.format(role=role, layout=layout))
    raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_LAYOUT_UNSUPPORTED.format(layout=layout))


def _extract_block_table_shape(arguments: _CallArguments, attrs: _CallArguments) -> _Shape | None:
    for source in (arguments.get("tensors"), attrs, arguments):
        if not _is_mapping(source):
            continue
        for key in NATIVE_ATTN_BLOCK_TABLE_KEYS:
            if (raw := source.get(key)) is None:
                continue
            if _is_mapping(raw):
                if raw.get("shape") is not None:
                    return _shape(raw["shape"], key)
                vals = raw.get("values")
                return (len(vals), len(vals[0])) if _is_sequence(vals) and vals and _is_sequence(vals[0]) else (1, 1)
            if _is_sequence(raw) and not isinstance(raw, (str, bytes)) and raw:
                return (len(raw), len(raw[0])) if _is_sequence(raw[0]) and not isinstance(raw[0], (str, bytes)) else (1, len(raw))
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
            raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_ROLE_PAGED_BLOCK_SIZE_MISMATCH.format(role=role))
        if role == "key":
            if expected_kv_heads is not None:
                if packed_width != expected_kv_heads * head_dim:
                    raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_KEY_GEOMETRY_MISMATCH)
                return num_pages, page_size, expected_kv_heads, head_dim
            if packed_width % head_dim != 0:
                raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_KEY_GEOMETRY_MISMATCH)
            return num_pages, page_size, packed_width // head_dim, head_dim
        if expected_kv_heads is None or packed_width % expected_kv_heads != 0:
            raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_VALUE_GEOMETRY_MISMATCH)
        return num_pages, page_size, expected_kv_heads, packed_width // expected_kv_heads
    if len(shape) == ATTN_PAGED_4D_CACHE_RANK and has_block_table:
        num_pages, page_size, kv_heads, dim = shape
        if declared_block_size is not None and page_size != declared_block_size:
            raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_ROLE_PAGED_BLOCK_SIZE_MISMATCH.format(role=role))
        if role == "key" and dim != head_dim:
            raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_KEY_GEOMETRY_MISMATCH)
        if expected_kv_heads is not None and kv_heads != expected_kv_heads:
            raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_ROLE_GEOMETRY_MISMATCH.format(role=role))
        return num_pages, page_size, kv_heads, dim
    return None


def _extract_int_sequence(arguments: _CallArguments, attrs: _CallArguments, keys: Sequence[str]) -> _Shape | None:
    for source in (attrs, arguments, arguments.get("tensors")):
        if not _is_mapping(source):
            continue
        for key in keys:
            if (raw := source.get(key)) is None:
                continue
            if _is_mapping(raw):
                raw = raw.get("values", raw.get("data"))
            if not isinstance(raw, (str, bytes)) and _is_sequence(raw) and raw:
                return tuple(_nonnegative_integer(v, cann_symbols.CANN_ERROR_ATTENTION_KEY_INVALID.format(key=key)) for v in raw)
    return None


def _difference_cumulative(values: _Shape, reason: str) -> _Shape:
    if any(values[idx] < values[idx - 1] for idx in range(1, len(values))):
        raise ModelingError(reason)
    return tuple(values[0] if idx == 0 else values[idx] - values[idx - 1] for idx in range(len(values)))


def _attention_request_pairs(
    arguments: _CallArguments, attrs: _CallArguments, *, layout: str | None, paged: bool,
    batch: int, query_tokens: int, key_tokens: int,
) -> tuple[tuple[int, int], ...] | None:
    """Resolve per-request ``((q_len, kv_len), ...)`` pairs for packed TND or batched calls."""
    raw_q = _extract_int_sequence(arguments, attrs, NATIVE_ATTN_SEQLEN_Q_KEYS)
    raw_kv = _extract_int_sequence(arguments, attrs, NATIVE_ATTN_SEQLEN_KV_KEYS)
    if raw_q is None and raw_kv is None:
        return None
    if layout == "TND":
        raw_q, raw_kv = (raw_q if raw_q is not None else raw_kv), (raw_kv if raw_kv is not None else raw_q)
        assert raw_q is not None and raw_kv is not None
        if len(raw_q) != len(raw_kv):
            raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_SEQLEN_COUNT_MISMATCH)
        q_lens = _difference_cumulative(raw_q, cann_symbols.CANN_ERROR_ATTENTION_SEQLEN_Q_NON_MONOTONIC)
        if sum(q_lens) != query_tokens:
            raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_SEQLEN_Q_TOTAL_MISMATCH)
        kv_lens = raw_kv if paged else _difference_cumulative(raw_kv, cann_symbols.CANN_ERROR_ATTENTION_SEQLEN_KV_NON_MONOTONIC)
        if not paged and sum(kv_lens) != key_tokens:
            raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_SEQLEN_KV_TOTAL_MISMATCH)
        return tuple(zip(q_lens, kv_lens, strict=True))
    q_lens = (query_tokens,) * batch if raw_q is None else (raw_q * batch if len(raw_q) == 1 and batch > 1 else raw_q)
    if len(q_lens) != batch:
        raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_SEQLEN_COUNT_MISMATCH)
    if raw_q is not None and any(v > query_tokens for v in q_lens):
        raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_SEQLEN_Q_EXCEEDS_TENSOR)
    kv_lens = (key_tokens,) * batch if raw_kv is None else (raw_kv * batch if len(raw_kv) == 1 and batch > 1 else raw_kv)
    if len(kv_lens) != batch:
        raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_SEQLEN_COUNT_MISMATCH)
    if raw_kv is not None and not paged and any(v > key_tokens for v in kv_lens):
        raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_SEQLEN_KV_EXCEEDS_TENSOR)
    return tuple(zip(q_lens, kv_lens, strict=True))


def _sum_ints(lo: int, hi: int) -> int:
    return (hi - lo + 1) * (lo + hi) // 2 if lo <= hi else 0


def _band_query_bounds(
    query_tokens: int, key_tokens: int, *, pre_tokens: int, next_tokens: int, top_left: bool = False,
) -> tuple[int, int, int, int] | None:
    if query_tokens <= 0 or key_tokens <= 0:
        return None
    shift = 0 if top_left else (key_tokens - query_tokens)
    lo_off, hi_off = shift - pre_tokens, shift + next_tokens
    if hi_off < lo_off:
        return None
    q_lo, q_hi = max(0, -hi_off), min(query_tokens - 1, key_tokens - 1 - lo_off)
    return (q_lo, q_hi, lo_off, hi_off) if q_lo <= q_hi else None


def _band_visible_pairs(
    query_tokens: int, key_tokens: int, *, pre_tokens: int, next_tokens: int, top_left: bool = False,
) -> int:
    """Exact O(1) visible query-key pair count for CANN band sparse attention."""
    bounds = _band_query_bounds(query_tokens, key_tokens, pre_tokens=pre_tokens, next_tokens=next_tokens, top_left=top_left)
    if bounds is None:
        return 0
    q_lo, q_hi, lo_off, hi_off = bounds
    uncapped = min(q_hi, key_tokens - 1 - hi_off)
    hi_sum = _sum_ints(q_lo, uncapped) + (uncapped - q_lo + 1) * hi_off if q_lo <= uncapped else 0
    if (capped := max(q_lo, key_tokens - hi_off)) <= q_hi:
        hi_sum += (q_hi - capped + 1) * (key_tokens - 1)
    pos = max(q_lo, -lo_off)
    lo_sum = _sum_ints(pos, q_hi) + (q_hi - pos + 1) * lo_off if pos <= q_hi else 0
    return hi_sum - lo_sum + (q_hi - q_lo + 1)


def _band_touched_kv_tokens(
    query_tokens: int, key_tokens: int, *, pre_tokens: int, next_tokens: int, top_left: bool = False,
) -> int:
    """Exact count of distinct KV positions touched by CANN band sparse attention."""
    bounds = _band_query_bounds(query_tokens, key_tokens, pre_tokens=pre_tokens, next_tokens=next_tokens, top_left=top_left)
    if bounds is None:
        return 0
    q_lo, q_hi, lo_off, hi_off = bounds
    return max(0, min(key_tokens - 1, q_hi + hi_off) - max(0, q_lo + lo_off) + 1)


def _visible_pairs(
    query_tokens: int, key_tokens: int, *, causal: bool, top_left_causal: bool, band_window: tuple[int, int] | None = None,
) -> int:
    if band_window is not None:
        return _band_visible_pairs(query_tokens, key_tokens, pre_tokens=band_window[0], next_tokens=band_window[1])
    if not causal:
        return query_tokens * key_tokens
    vis = min(query_tokens, key_tokens)
    return vis * (vis + 1) // 2 + (query_tokens - vis) * key_tokens if top_left_causal else vis * key_tokens - vis * (vis - 1) // 2


def _attention_geometry(arguments: _CallArguments, attrs: _CallArguments) -> tuple[int, int, int, int, int, int, int, str | None, bool, int]:
    """[Cohesive-Pipeline] Compute unified attention tensor and KV geometry for one layer call."""
    raw_layout = attrs.get("input_layout", arguments.get("input_layout"))
    layout = _text(raw_layout, cann_symbols.CANN_ERROR_ATTENTION_LAYOUT_INVALID).upper() if raw_layout is not None else None
    if layout is not None and layout not in NATIVE_ATTENTION_LAYOUTS:
        raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_LAYOUT_UNSUPPORTED.format(layout=layout))
    raw_heads = _first_in_sources((attrs, arguments), ("head_num", "num_heads", "heads"))
    declared_heads = _positive_integer(raw_heads, cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_HEADS) if raw_heads is not None else None
    raw_kv_heads = _first_in_sources((attrs, arguments), ("kv_heads", "num_key_value_heads"))
    declared_kv_heads = _positive_integer(raw_kv_heads, cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_KV_HEADS) if raw_kv_heads is not None else None
    raw_block = arguments.get("block_size", attrs.get("block_size"))
    declared_block = _positive_integer(raw_block, cann_symbols.CANN_ERROR_ATTENTION_BLOCK_SIZE_INVALID) if raw_block is not None else None
    block_table_shape = _extract_block_table_shape(arguments, attrs)
    has_block_table = block_table_shape is not None
    paged = declared_block is not None or has_block_table
    query = _named_shape(arguments, ("query", "q", "query_shape", "q_shape"), ("query_shape", "q_shape", "shape"))
    kv_heads: int | None
    key_tokens: ReportValue
    v_head_dim: ReportValue
    if query is None:
        batch = _positive_integer(arguments.get("batch", 1), cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_BATCH)
        heads = _positive_integer(declared_heads, cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_HEADS)
        query_tokens = _positive_integer(_first_in_sources((arguments,), ("query_tokens", "q_len", "seq_len", "query_len")), cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_QUERY_TOKENS)
        key_tokens = _positive_integer(_first_in_sources((arguments,), ("key_tokens", "kv_len", "kv_seq_len"), query_tokens), cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_KEY_TOKENS)
        head_dim = _positive_integer(_first_in_sources((arguments,), ("head_dim", "d")), cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_HEAD_DIM)
        v_head_dim = _positive_integer(_first_in_sources((arguments,), ("v_head_dim", "value_head_dim"), head_dim), cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_V_HEAD_DIM)
        kv_heads = _positive_integer(heads if declared_kv_heads is None else declared_kv_heads, cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_KV_HEADS)
        return batch, heads, query_tokens, key_tokens, head_dim, v_head_dim, kv_heads, layout, paged, declared_block or 0
    batch, heads, query_tokens, head_dim = _decode_attention_tensor(query, layout, role="query", expected_heads=declared_heads)
    if declared_heads is not None and heads != declared_heads:
        raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_HEAD_NUM_MISMATCH)
    key_tokens = _first_in_sources((arguments,), ("key_tokens", "kv_len", "kv_seq_len"))
    kv_heads, block_size, paged_cache = declared_kv_heads, declared_block or 0, False
    if (key_shape := _named_shape(arguments, ("key", "k", "key_shape", "kv_shape"), ("key_shape", "kv_shape"))) is not None:
        decoded = (
            _decode_paged_cache_tensor(key_shape, role="key", head_dim=head_dim, expected_kv_heads=declared_kv_heads,
                                       declared_block_size=declared_block, has_block_table=has_block_table)
            if paged else None
        )
        if decoded is not None:
            paged_cache, (num_pages, page_size, shape_heads, _) = True, decoded
            block_size, kv_heads = declared_block or page_size, shape_heads if kv_heads is None else kv_heads
            if key_tokens is None:
                key_tokens = (block_table_shape[-1] if block_table_shape is not None else num_pages) * page_size
        else:
            key_batch, shape_heads, shape_tokens, shape_dim = _decode_attention_tensor(key_shape, layout, role="key", expected_heads=declared_kv_heads, head_dim=head_dim)
            if key_batch != batch or shape_dim != head_dim:
                raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_KEY_GEOMETRY_MISMATCH)
            key_tokens = shape_tokens if key_tokens is None else key_tokens
            kv_heads = shape_heads if kv_heads is None else kv_heads
    v_head_dim = _first_in_sources((arguments,), ("v_head_dim", "value_head_dim"))
    if (value_shape := _named_shape(arguments, ("value", "v", "value_shape", "v_shape"), ("value_shape", "v_shape"))) is not None:
        decoded_v = (
            _decode_paged_cache_tensor(value_shape, role="value", head_dim=head_dim, expected_kv_heads=kv_heads or declared_kv_heads,
                                       declared_block_size=block_size or declared_block, has_block_table=has_block_table or paged_cache)
            if paged_cache else None
        )
        if decoded_v is not None:
            _, _, value_heads, v_head_dim = decoded_v
            kv_heads = value_heads if kv_heads is None else kv_heads
        else:
            v_batch, v_heads, v_tokens, v_head_dim = _decode_attention_tensor(value_shape, layout, role="value", expected_heads=kv_heads or declared_kv_heads, head_dim=head_dim)
            key_tokens = v_tokens if key_tokens is None else key_tokens
            kv_heads = v_heads if kv_heads is None else kv_heads
            if v_batch != batch or v_tokens != key_tokens or v_heads != kv_heads:
                raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_VALUE_GEOMETRY_MISMATCH)
    key_tokens = _positive_integer(query_tokens if key_tokens is None else key_tokens, cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_KEY_TOKENS)
    kv_heads = _positive_integer(heads if kv_heads is None else kv_heads, cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_KV_HEADS)
    v_head_dim = _positive_integer(head_dim if v_head_dim is None else v_head_dim, cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_V_HEAD_DIM)
    if batch < 1 or heads < 1 or query_tokens < 1 or head_dim < 1:
        raise ModelingError(cann_symbols.CANN_ERROR_ATTENTION_REQUIRES_POSITIVE_GEOMETRY)
    return batch, heads, query_tokens, key_tokens, head_dim, v_head_dim, kv_heads, layout, paged, block_size


def _iter_scalar_leaves(value: ReportValue) -> Iterator[ReportValue]:
    if _is_sequence(value) and not isinstance(value, (str, bytes)):
        for item in value:
            yield from _iter_scalar_leaves(item)
    else:
        yield value


def _mask_entry(arguments: _CallArguments, attrs: _CallArguments) -> ReportValue:
    return _first_in_sources((arguments.get("tensors"), attrs, arguments), NATIVE_ATTN_MASK_KEYS)


def _attention_has_mask(arguments: _CallArguments, attrs: _CallArguments) -> bool:
    return _mask_entry(arguments, attrs) is not None or bool(attrs.get("has_atten_mask") or arguments.get("has_atten_mask"))


def _mask_is_all_unmasked(arguments: _CallArguments, attrs: _CallArguments) -> bool:
    entry = _mask_entry(arguments, attrs)
    if entry is None:
        return True
    if _is_mapping(entry):
        if entry.get("all_false") is True or entry.get("mask_kind") == "none":
            return True
        entry = entry.get("values", entry.get("data"))
    if entry is not None and _is_sequence(entry) and not isinstance(entry, (str, bytes)):
        leaves = list(_iter_scalar_leaves(entry))
        return bool(leaves) and all(not bool(item) for item in leaves)
    return False


def _softmax_scale(attrs: _CallArguments, head_dim: int) -> float:
    value = attrs.get("scale_value", 1.0 / math.sqrt(head_dim))
    if not isinstance(value, (int, float, str)):
        raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")
    return float(value)


def _resolve_attn_dtype(
    arguments: _CallArguments, arg_keys: Sequence[str], tensor_keys: Sequence[str],
    fallback: str, allowed: Set[str], reason: str,
) -> str:
    raw = _first_in_sources((arguments,), arg_keys) or _optional_tensor_dtype(arguments, tensor_keys, allowed, reason) or fallback
    return _dtype(raw, allowed, reason)


def _build_attention_logical(
    arguments: _CallArguments, symbol: str, recipe: str, *, entry: str | None = None,
) -> tuple[LogicalOpNode, _CallProjectionMeta]:
    """[Cohesive-Pipeline] Build a single aclnn attention LogicalOpNode from call arguments."""
    attrs = _mapping(raw_attrs, cann_symbols.CANN_ERROR_ATTENTION_ATTRS_REQUIRES_MAPPING) if (raw_attrs := arguments.get("attrs")) is not None else {}
    (batch, heads, query_tokens, key_tokens, head_dim, v_head_dim, kv_heads,
     layout, paged, block_size) = _attention_geometry(arguments, attrs)
    raw_sparse = attrs["sparse_mode"] if "sparse_mode" in attrs else arguments.get("sparse_mode")
    sparse_mode = _nonnegative_integer(raw_sparse, cann_symbols.CANN_ERROR_ATTENTION_SPARSE_MODE_INVALID) if raw_sparse is not None else None
    raw_pre = _first_in_sources((attrs, arguments), ("pre_tokens", "preTokens"))
    pre_tokens = _signed_integer(raw_pre, cann_symbols.CANN_ERROR_ATTENTION_PRE_TOKENS_INVALID) if raw_pre is not None else None
    raw_next = _first_in_sources((attrs, arguments), ("next_tokens", "nextTokens"))
    next_tokens = _signed_integer(raw_next, cann_symbols.CANN_ERROR_ATTENTION_NEXT_TOKENS_INVALID) if raw_next is not None else None
    band_window = (
        (CANN_DEFAULT_BAND_TOKENS if pre_tokens is None else pre_tokens,
         CANN_DEFAULT_BAND_TOKENS if next_tokens is None else next_tokens)
        if sparse_mode == SPARSE_MODE_BAND else None
    )
    if "causal" in attrs or "causal" in arguments:
        causal = _boolean(attrs["causal"] if "causal" in attrs else arguments["causal"], cann_symbols.CANN_ERROR_ATTENTION_CAUSAL_REQUIRES_BOOLEAN)
    elif band_window is not None:
        causal = band_window[1] <= 0
    elif sparse_mode in (SPARSE_MODE_LEFT_UP_CAUSAL, SPARSE_MODE_RIGHT_DOWN_CAUSAL):
        causal = True
    else:
        causal = not (sparse_mode == SPARSE_MODE_ALL_MASK or not _attention_has_mask(arguments, attrs) or _mask_is_all_unmasked(arguments, attrs))
    top_left_causal = sparse_mode in (SPARSE_MODE_DEFAULT_MASK, SPARSE_MODE_LEFT_UP_CAUSAL)
    req_pairs = _attention_request_pairs(arguments, attrs, layout=layout, paged=paged, batch=batch, query_tokens=query_tokens, key_tokens=key_tokens)
    if req_pairs is not None:
        total_pairs = sum(_visible_pairs(q_i, k_i, causal=causal, top_left_causal=top_left_causal, band_window=band_window) for q_i, k_i in req_pairs)
        effective_batch, total_q_tokens = len(req_pairs), sum(q_i for q_i, _ in req_pairs)
        total_kv_tokens = sum(_band_touched_kv_tokens(q_i, k_i, pre_tokens=band_window[0], next_tokens=band_window[1]) if band_window is not None else k_i for q_i, k_i in req_pairs)
    else:
        total_pairs = batch * _visible_pairs(query_tokens, key_tokens, causal=causal, top_left_causal=top_left_causal, band_window=band_window)
        effective_batch, total_q_tokens = batch, batch * query_tokens
        total_kv_tokens = batch * (_band_touched_kv_tokens(query_tokens, key_tokens, pre_tokens=band_window[0], next_tokens=band_window[1]) if band_window is not None else key_tokens)
    query_dtype = _resolve_attn_dtype(arguments, ("query_dtype",), ("query", "q"), NATIVE_DEFAULT_DTYPE, NATIVE_ATTENTION_QUERY_DTYPES, cann_symbols.CANN_ERROR_ATTENTION_QUERY_DTYPE_UNSUPPORTED)
    key_dtype = _resolve_attn_dtype(arguments, ("key_dtype", "kv_dtype"), ("key", "k"), query_dtype, NATIVE_ATTENTION_KV_DTYPES, cann_symbols.CANN_ERROR_ATTENTION_KV_DTYPE_UNSUPPORTED)
    value_dtype = _resolve_attn_dtype(arguments, ("value_dtype", "kv_dtype"), ("value", "v"), key_dtype, NATIVE_ATTENTION_KV_DTYPES, cann_symbols.CANN_ERROR_ATTENTION_KV_DTYPE_UNSUPPORTED)
    output_dtype = _resolve_attn_dtype(arguments, ("output_dtype",), ("output", "out"), query_dtype, NATIVE_ATTENTION_QUERY_DTYPES, cann_symbols.CANN_ERROR_ATTENTION_OUTPUT_DTYPE_UNSUPPORTED)
    query_bytes = float(total_q_tokens * heads * head_dim * dtype_bytes(query_dtype))
    kv_bytes = float(total_kv_tokens * kv_heads * (head_dim * dtype_bytes(key_dtype) + v_head_dim * dtype_bytes(value_dtype)))
    is_flash_score = (entry or symbol) == _FLASH_SIGNATURE.abi_id
    stats_each_bytes = float(total_q_tokens * heads * FLASH_ATTN_SOFTMAX_STATS_LAST_DIM * dtype_bytes("fp32")) if is_flash_score else 0.0
    primary_out_bytes = float(total_q_tokens * heads * v_head_dim * dtype_bytes(output_dtype))
    output_bytes = primary_out_bytes + FLASH_ATTN_SOFTMAX_STATS_TENSORS * stats_each_bytes
    flops = float(FLOPS_PER_FMA * heads * total_pairs * (head_dim + v_head_dim))
    vector_ops = float(ATTENTION_SOFTMAX_OPS_PER_PAIR * heads * total_pairs)
    view_q: _Shape
    view_k: _Shape
    view_v: _Shape
    view_o: _Shape
    if layout == "TND":
        view_q, view_k = (query_tokens, heads, head_dim), (key_tokens, kv_heads, head_dim)
        view_v, view_o = (key_tokens, kv_heads, v_head_dim), (query_tokens, heads, v_head_dim)
    else:
        view_q, view_k = (batch, heads, query_tokens, head_dim), (batch, kv_heads, key_tokens, head_dim)
        view_v = (batch, kv_heads, key_tokens, v_head_dim)
        view_o = (heads, batch, query_tokens, v_head_dim) if layout == "BNSD_NBSD" else (batch, heads, query_tokens, v_head_dim)

    def _tensor_geom(port: str, dt: str, shape: Sequence[int]) -> Slot[TensorGeometry]:
        return Slot.of(TensorGeometry(PortName(port), dtype=Slot.of(_dtype_code(dt)), shape=Slot.of(tuple(shape))))

    if layout is None:
        raise ValueError("slot_none_entry")
    operand_layout = parse_tensor_layout("BNSD" if layout == "BNSD_NBSD" else layout)
    view = AttentionTensorView(
        kind=Slot.of("paged_gqa" if paged else "dense_gqa"),
        query_layout=Slot.of(operand_layout), kv_layout=Slot.of("paged" if paged else operand_layout),
        query=_tensor_geom("query", query_dtype, view_q), key=_tensor_geom("key", key_dtype, view_k),
        value=_tensor_geom("value", value_dtype, view_v), output=_tensor_geom("output", output_dtype, view_o),
    )
    extra_returns = ("softmax_max", "softmax_sum") if is_flash_score else ()
    stats_shape = (
        (query_tokens, heads, FLASH_ATTN_SOFTMAX_STATS_LAST_DIM) if layout == "TND"
        else (batch, heads, query_tokens, FLASH_ATTN_SOFTMAX_STATS_LAST_DIM)
    )
    outputs_geom = tuple(_tensor_geom(port, "fp32", stats_shape).value for port in extra_returns)
    logical_outputs = (
        _make_tensor_spec("output", view_o, output_dtype, primary_out_bytes),
        *(TensorSpec(port, stats_shape, DTypeCode.FP32, round(stats_each_bytes)) for port in extra_returns),
    )
    phase = _phase(arguments.get("phase"))
    work = ResourceWorkTerms(
        aic_flops=((_compute_precision(query_dtype), flops),) if flops else (),
        aiv_ops=vector_ops, hbm_read_bytes=query_bytes + kv_bytes, hbm_write_bytes=output_bytes,
        mte2_aic_bytes=query_bytes + kv_bytes, mte3_bytes=output_bytes,
    )
    local_shape = (batch, heads, query_tokens, head_dim)
    node = LogicalOpNode(
        op_id=cann_symbols.CANN_CALL_OP_ID, semantic_kind="attention", layer_idx=0, role=_ssa_role(phase),
        logical_inputs=(), logical_outputs=logical_outputs, data_deps=(), control_deps=(), quant_role="attention",
        ports=OpPortContract(tensor_outputs=outputs_geom),
        semantics=Slot.of(AttentionSemantics(
            variant="mha_gqa", q_heads_local=heads, kv_heads_local=kv_heads, qk_nope_dim=head_dim,
            qk_rope_dim=0, v_head_dim=v_head_dim, kv_lora_rank=EMPTY_SLOT,
            softmax_scale=_softmax_scale(attrs, head_dim),
            score_reduction=ReductionTreeSpec(
                (-1,), ReductionOrderKind.PAIRWISE_TREE, 0, DTypeCode.FP32,
                RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW,
            ),
            mask_kind="causal" if causal else "none", sliding_window=EMPTY_SLOT, has_attention_sinks=False,
            position_convention="paged_slot_index" if paged else "contiguous_offset",
            k_cache_plane=QuantPlaneSpec("unquantized", _dtype_code(key_dtype)),
            v_cache_plane=QuantPlaneSpec("unquantized", _dtype_code(value_dtype)),
            kv_owner_layer_id=0, cp_semantics=EMPTY_SLOT,
        )),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                api=Slot.of(symbol), aclnn_symbol=Slot.of(SymbolName(symbol)),
                implementation=Slot.of(recipe), resource_work=Slot.of(work),
            ),
            attention=OpAttentionContract(
                attention_tensor_view=Slot.of(view), head_dim=Slot.of(head_dim), heads=Slot.of(heads),
                attention_batch=Slot.of(effective_batch), query_rows=Slot.of(query_tokens),
                context_rows=Slot.of(key_tokens), v_head_dim=Slot.of(v_head_dim), noncausal=Slot.of(not causal),
                sparse_mode=Slot.of(sparse_mode) if sparse_mode is not None else EMPTY_SLOT,
                page_size=Slot.of(block_size) if paged else EMPTY_SLOT,
            ),
        ),
    )
    return node, _CallProjectionMeta(dtype=query_dtype, shape=local_shape, layout=layout)


@dataclass(frozen=True)
class CallDefinition:
    ops: tuple[LogicalOpNode, ...]
    recipes: ExecutionProgramSelection | Mapping[str, Recipe]
    ledger: Mapping[str, JsonTree]
    limitations: tuple[str, ...]
    nodes: tuple[LogicalOpNode, ...] = ()


def _activation(arguments: _CallArguments) -> CallDefinition:
    allowed = ("variant", "tokens", "intermediate", "dtype", "phase")
    if unexpected := [name for name in arguments if name not in allowed]:
        raise TypeError(f"ActivationCallSpec.__init__() got an unexpected keyword argument '{unexpected[0]}'")
    if missing := [name for name in ("variant", "tokens", "intermediate") if name not in arguments]:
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
    raw_phase = arguments.get("phase")
    phase = "prefill" if raw_phase is None else raw_phase
    if not isinstance(phase, str):
        raise ModelingError(f"activation_call_phase_unsupported:{phase}")
    call = build_activation_call(ActivationCallSpec(variant, tokens, intermediate, dtype, phase))
    return CallDefinition(
        call.ops, call.recipes, call.coverage,
        _string_list(call.coverage["unresolved"], "activation_call_unresolved_requires_sequence"),
        nodes=call.nodes,
    )


def _gdn(arguments: _CallArguments) -> CallDefinition:
    from mindie_agent.sim.prediction.frontend.gdn_call_builders import make_call
    role = arguments["role"]
    if not isinstance(role, str):
        raise ModelingError(f"gdn_call_branch_not_implemented:{role}")
    call = make_call(role, normalize_json_object({key: value for key, value in arguments.items()
                                                if key != "role"}))
    return CallDefinition(call.ops, {}, call.ledger, call.limitations, nodes=call.ops)


def _quantized_grouped(arguments: _CallArguments) -> CallDefinition:
    from mindie_agent.sim.prediction.frontend.grouped_call_builders import (
        build_quantized_grouped_call,
    )
    call = build_quantized_grouped_call(plain_json_object(normalize_json_object(arguments)))
    return CallDefinition(call.ops, call.recipes, call.ledger, call.limitations, nodes=call.ops)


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


_MATRIX_RECIPE = cann_symbols.CANN_MATMUL_RECIPE
_GROUPED_RECIPE = cann_symbols.CANN_GROUPED_MATMUL_RECIPE
_QUANT_RECIPE = cann_symbols.CANN_QUANT_BATCH_MATMUL_V3_RECIPE
_FLASH_SIGNATURE = _required_signature(_FLASH)
NATIVE_ABI_REGISTRY = MappingProxyType({
    _required_signature(_MATRIX).abi_id: (NATIVE_MATRIX_KIND, _MATRIX_RECIPE, "gemm", "SteadyMatmul"),
    _required_signature(_QUANT_MATRIX).abi_id: (NATIVE_MATRIX_KIND, _QUANT_RECIPE, "gemm", "SteadyMatmul"),
    # Published spelling of the standalone V3 declaration.
    cann_symbols.QuantBatchMatmulV3: (NATIVE_MATRIX_KIND, _QUANT_RECIPE, "gemm", "SteadyMatmul"),
    _required_signature(_GROUPED).abi_id: (NATIVE_GROUPED_KIND, _GROUPED_RECIPE,
                                          "grouped_gemm", "ExpectedGroupedMatmul"),
    _FLASH_SIGNATURE.abi_id: (NATIVE_ATTENTION_KIND, cann_symbols.CANN_FLASH_ATTENTION_SCORE_RECIPE,
                              "attention", "TiledFlashAndPagedAttentionRecipe"),
    _required_signature(_FUSED_INFER).abi_id: (NATIVE_ATTENTION_KIND, cann_symbols.CANN_FUSED_INFER_ATTENTION_SCORE_RECIPE,
                                              "attention", "TiledFlashAndPagedAttentionRecipe"),
    **{
        _required_signature(symbol).abi_id: (NATIVE_VECTOR_KIND, recipe, family,
                                             "AIVTiledVectorAndGatherRecipe")
        for symbol, recipe, family in (
            (_RMS, cann_symbols.CANN_RMS_NORM_RECIPE, "rmsnorm"), (_ADD_RMS, cann_symbols.CANN_ADD_RMS_NORM_RECIPE, "add_rmsnorm"),
            ("SwiGlu", cann_symbols.CANN_SWIGLU_RECIPE, "swiglu"), (_DYNAMIC_QUANT, cann_symbols.CANN_DYNAMIC_QUANT_RECIPE, "quantize"),
            ("InplaceCopy", cann_symbols.CANN_INPLACE_COPY_RECIPE, "tensor_copy"),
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
    symbol = _text(raw, cann_symbols.CANN_ERROR_CALL_REQUIRES_API_SYMBOL)
    if symbol.startswith(cann_symbols.CANN_QUALIFIED_ENTRY_PREFIX):
        symbol = symbol.split(".", 1)[1]
    return symbol


def resolve_native_abi(symbol: str) -> tuple[str, tuple[str, str, str, str]]:
    """Resolve one exact ABI symbol or explicit same-semantics alias."""
    symbol = _text(symbol, cann_symbols.CANN_ERROR_CALL_REQUIRES_API_SYMBOL)
    if symbol in NATIVE_ABI_REGISTRY:
        return symbol, NATIVE_ABI_REGISTRY[symbol]
    target = _NATIVE_ABI_ALIASES.get(symbol)
    if target is not None:
        return target, NATIVE_ABI_REGISTRY[target]
    raise ModelingError(cann_symbols.CANN_ERROR_CALL_API_UNSUPPORTED.format(symbol=symbol))


def _source(arguments: _CallArguments) -> _CallArguments | None:
    raw = arguments.get("source")
    if raw is None:
        return None
    return _mapping(raw, cann_symbols.CANN_ERROR_CALL_SOURCE_REQUIRES_MAPPING)


def _attach_abi_logical(
    node: LogicalOpNode,
    arguments: _CallArguments,
    symbol: str,
    kind: str,
    *,
    declared_layout: str = "",
    declared_dtype: str = "",
    declared_shape: Slot[_Shape] = EMPTY_SLOT,
) -> LogicalOpNode:
    """Carry the ABI identity on the ordinary native-call metadata path."""
    from .native_binding import declare_native_call

    attrs: dict[str, ReportValue] = {cann_symbols.CANN_NATIVE_KIND_KEY: kind, "aclnn_symbol": symbol}
    if declared_layout == "BNSD_NBSD":
        view = node.execution.attention.attention_tensor_view.value
        attrs["query_layout"] = declared_layout
        attrs["kv_layout"] = "paged" if view.kv_layout.text_or("") == "paged" else declared_layout
    shape = declared_shape.value if declared_shape.present else ()
    if not shape:
        if node.logical_attrs.matrix_geometry.present:
            geo = node.logical_attrs.matrix_geometry.value
            shape = (geo.m, geo.n, geo.k)
        elif node.logical_outputs:
            shape = node.logical_outputs[0].shape
    dtype_text = (
        declared_dtype or node.quant.compute_format.text_or("") or node.quant.input_format.text_or("")
        or (node.logical_outputs[0].dtype.value if node.logical_outputs else "")
    )
    typed: dict[str, ReportValue] = {
        "dtype": dtype_text or None,
        "layout": declared_layout or "contiguous",
        "shapes": {"local": list(shape)},
        "attrs": attrs,
    }
    return declare_native_call(
        node, api={"namespace": cann_symbols.CANN_CALL_NAMESPACE, "entry": symbol,
                   "aclnn_symbol": symbol, "version": "1"},
        source=_source(arguments), typed=typed,
        kernels=_array_or_none(arguments.get("kernels")),
    )


def _recipes(kind: str, recipe: str) -> tuple[ExecutionProgramSelection, Recipe | None]:
    from mindie_agent.sim.prediction.frontend.matrix_replay import MatrixReplayRecipe

    if kind in {NATIVE_MATRIX_KIND, NATIVE_GROUPED_KIND}:
        selected = MatrixReplayRecipe()
        return select_callback_programs({recipe: selected}), selected
    if kind in {NATIVE_ATTENTION_KIND, NATIVE_VECTOR_KIND}:
        return select_callback_programs({}), None
    raise ModelingError(cann_symbols.CANN_ERROR_CALL_KIND_UNSUPPORTED.format(kind=kind))


def build_native_call(arguments: _CallArguments) -> CallDefinition:
    """Lower one standalone aclnn ABI invocation to one physical operator."""
    arguments = _mapping(arguments, cann_symbols.CANN_ERROR_CALL_ARGUMENTS_REQUIRES_MAPPING)
    symbol = _symbol(arguments)
    entry, (kind, recipe, family, mechanism) = resolve_native_abi(symbol)
    if kind == NATIVE_ATTENTION_KIND:
        node, meta = _build_attention_logical(arguments, symbol, recipe, entry=entry)
    elif kind == NATIVE_VECTOR_KIND:
        node, meta = _build_vector_logical(arguments, symbol, family, recipe, family)
    else:
        node, meta = _build_matrix_logical(arguments, symbol, kind, recipe, family)
    node = _attach_abi_logical(
        node, arguments, symbol, kind,
        declared_layout=meta.layout, declared_dtype=meta.dtype, declared_shape=Slot.of(meta.shape),
    )
    recipes, selected = _recipes(kind, recipe)
    terms = node.execution.lowering.resource_work.value_or(ResourceWorkTerms())
    ledger: dict[str, JsonTree] = {
        "schema": cann_symbols.CANN_NATIVE_ABI_SCHEMA,
        "api": symbol,
        "resolved_abi": entry,
        "kind": kind,
        "operator": {
            "op_id": node.op_id, "family": node.semantic_kind,
            "recipe": node.execution.lowering.implementation.value_or(""),
            "dtype": meta.dtype, "local_shape": list(meta.shape),
        },
        "physical_recipe": {
            "class": "AttentionLeaf" if selected is None else type(selected).__name__, "mechanism": mechanism,
        },
        "work": {
            "flops": terms.total_aic_flops, "vector_ops": terms.aiv_ops, "hbm_bytes": terms.total_hbm_bytes,
            "mte2_bytes": terms.mte2_aic_bytes + terms.mte2_aiv_bytes, "mte3_bytes": terms.mte3_bytes,
        },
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
        ledger["notes"] = list(_string_list(arguments["notes"], cann_symbols.CANN_ERROR_CALL_NOTES_REQUIRES_SEQUENCE))
    limitations = _string_list(ledger["unresolved"], cann_symbols.CANN_ERROR_CALL_LIMITATIONS_REQUIRES_SEQUENCE)
    if arguments.get("limitations") is not None:
        limitations += _string_list(arguments["limitations"], cann_symbols.CANN_ERROR_CALL_LIMITATIONS_REQUIRES_SEQUENCE)
    return CallDefinition((node,), recipes, ledger, limitations, nodes=(node,))


CALL_BUILDERS: Mapping[str, Callable[[_CallArguments], CallDefinition | GroupedCallback]] = MappingProxyType({
    "activation": _activation, "gdn": _gdn, "quantized_grouped": _quantized_grouped,
    "quantized_grouped_source": _quantized_grouped_source, cann_symbols.CANN_CALL_NAMESPACE: build_native_call,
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
NATIVE_ABI_SCHEMA = cann_symbols.CANN_NATIVE_ABI_SCHEMA

__all__ = (
    "CALL_BUILDERS", "CallDefinition", "NATIVE_ABI_ALIASES", "NATIVE_ABI_REGISTRY",
    "NATIVE_ABI_SCHEMA", "build_call", "build_native_call", "resolve_native_abi",
)
