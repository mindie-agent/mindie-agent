# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Complete INT8/FRACTAL_NZ grouped-matmul API callback.

[Role] Declare the retained ``torch_npu.npu_grouped_matmul`` W8A8 dynamic
  callback and bind its equal-row expert geometry to the common matrix core.
[Invariants] Expert counts are explicit direct counts. Nonempty counts are
  equal, empty experts retain their ids and read no weight payload. Logical M
  is their sum. INT8 payloads, FP32 scales, INT32 accumulation and BF16 output
  remain separate. One API/kernel boundary spans all active groups.
[Timeouts & Locks] Pure bounded geometry; no I/O, device work or locks.
[Side-Effect Policy] Returns descriptors, explicit program bindings and a ledger.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    MatrixEpilogueContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixTilingDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.engine import Allocation
from mindie_agent.sim.prediction.fusion_regions import node_matrix_shape, node_primary_dtype
from mindie_agent.sim.prediction.mechanism import Geometry, OperatorPlan, PlannedRecipe, Work
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import (
    IMPLEMENTATION_ID,
    QuantGroupedTiling,
    plan_quant_grouped,
)
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import MatrixEpilogue
from mindie_agent.sim.prediction.ownership import read_role
from mindie_agent.sim.prediction.program.binding import Recipe as Recipe
from mindie_agent.sim.prediction.program.binding import RecipeContext
from mindie_agent.sim.prediction.program.pipeline import PipelineProgram
from mindie_agent.sim.prediction.program.refill import RefillPipeline
from mindie_agent.sim.prediction.program.stages import KernelProgram, ParallelProgram, Stage
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

from .matrix_replay import MatrixReplayRecipe

if TYPE_CHECKING:
    class _BindPhase(Protocol):
        def __call__(self, work: Work, /, *, kernel: str) -> RecipeContext: ...

TARGET_BACKEND: Literal["ascend"] = "ascend"


def _ssa_role(phase: str) -> LogicalRole:
    match phase:
        case ("prefill" | "decode" | "mixed" | "denoise"
              | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify"):
            return phase
        case "primitive":
            return "decode"
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


API = "torch_npu.npu_grouped_matmul"
PRODUCER_PATH = "capture://calibration/qwen35-grouped/probe_grouped_graph.py"
PRODUCER_SHA256 = "e04e38ccf8a6f27be886ad7db9856fa97491c1cf9d41bd11cf3efa170edb8e5a"
NZ_DOC_SHA256 = "08e07b078ca73626df3a135bff230c9b7b61108b235e0f98f22420f4c94f9733"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-ascend",
        revision="7a7ed073c481d5e3a2fc2194c5b879efb2d373c0",
        relative_path="csrc/gmm/grouped_matmul_swiglu_quant_v2/op_host/op_api/gmm_dsq_base.h",
        source_sha256=NZ_DOC_SHA256,
    ),
)
MAX_INT8_NZ_EXPERTS = 1024
NZ_TILE_K = 16
NZ_TILE_N = 32
NZ_LAYOUT: op_enums.TensorLayout = "FRACTAL_NZ"
_GROUPED_OUTPUT_DTYPE = "bfloat16"
FP32_BYTES = 4
INT32_ACCUMULATOR_BYTES = int(dtype_bytes("int32"))
INT64_BYTES = 8
BF16_BYTES = 2
INT8_BYTES = 1
EPILOGUE_CONTRACT = "int32_scale_per_token_per_channel_to_bf16/1"
_EPILOGUE_VECTOR_OPS_PER_OUTPUT = 4  # Two casts and two scale multiplies.
RECIPE_NAME = "quantized_grouped_int8_nz"
_LIMITATIONS = (
    "identified_historical_compiled_kernel_binary_and_internal_dispatch",
    "native_api_host_dispatch_and_output_allocator_cost",
    "fractal_nz_internal_tiled_load_order_and_alignment",
    "scalar_group_list_and_epilogue_instruction_schedule",
    "native_accumulator_to_vector_storage_transfer_port_and_work",
    "graph_replay_launch_gap_and_runtime_scheduling",
)

_GROUPED_ARGUMENT_DEFAULTS: dict[str, int | str] = {
    "split_item": 2,
    "group_type": 0,
    "group_list_type": 1,
    "weight_layout": NZ_LAYOUT,
    "x_dtype": "int8",
    "weight_dtype": "int8",
    "scale_dtype": "float32",
    "per_token_scale_dtype": "float32",
}


ALLOWED_ARGUMENTS = {
    "expert_rows", "k", "n", "phase", "split_item", "group_type",
    "group_list_type", "output_dtype", "weight_layout", "x_dtype",
    "weight_dtype", "scale_dtype", "per_token_scale_dtype", "bias",
}


def _integer(value: GroupedCallbackValue, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ModelingError(f"quantized_grouped_{name}_requires_integer_at_least_{minimum}")
    return value


def _fixed(arguments: Mapping[str, GroupedCallbackValue], name: str, expected: int | str) -> None:
    value = arguments.get(name, expected)
    if value != expected:
        raise ModelingError(f"quantized_grouped_api_argument_unsupported:{name}={value!r}")


@dataclass(frozen=True, slots=True)
class _GroupedCallbackFields:
    expert_rows: tuple[int, ...]
    k: int
    n: int
    phase: str = "primitive"
    split_item: int = 2
    group_type: int = 0
    group_list_type: int = 1
    output_dtype: str = "bfloat16"
    weight_layout: str = NZ_LAYOUT
    x_dtype: str = "int8"
    weight_dtype: str = "int8"
    scale_dtype: str = "float32"
    per_token_scale_dtype: str = "float32"
    bias: None = None


@dataclass(frozen=True, slots=True, init=False)
class GroupedCallbackSpec(_GroupedCallbackFields):
    def __init__(
        self, expert_rows: tuple[int, ...], k: int, n: int, phase: str = "primitive",
        split_item: int = 2, group_type: int = 0, group_list_type: int = 1,
        output_dtype: str = "bfloat16", weight_layout: str = NZ_LAYOUT, x_dtype: str = "int8",
        weight_dtype: str = "int8", scale_dtype: str = "float32",
        per_token_scale_dtype: str = "float32", bias: None = None,
    ) -> None:
        if not expert_rows:
            raise ModelingError("quantized_grouped_expert_rows_must_not_be_empty")
        if len(expert_rows) > MAX_INT8_NZ_EXPERTS:
            raise ModelingError(
                f"quantized_grouped_expert_count_exceeds_limit:{len(expert_rows)}:{MAX_INT8_NZ_EXPERTS}"
            )
        rows = tuple(_integer(value, "expert_row_count", minimum=0)
                     for value in expert_rows)
        positive = {value for value in rows if value}
        if not positive:
            raise ModelingError(
                "quantized_grouped_requires_at_least_one_nonempty_expert")
        if len(positive) > 1:
            raise ModelingError(
                "quantized_grouped_requires_uniform_nonempty_expert_rows")
        _integer(k, "k")
        _integer(n, "n")
        if k % NZ_TILE_K or n % NZ_TILE_N:
            raise ModelingError(
                "quantized_grouped_fractal_nz_requires_whole_tiles:"
                f"k%{NZ_TILE_K}=0,n%{NZ_TILE_N}=0")
        if phase not in {"primitive", "prefill", "decode", "mixed"}:
            raise ModelingError(f"quantized_grouped_phase_unsupported:{phase}")
        declared = {
            "split_item": split_item, "group_type": group_type, "group_list_type": group_list_type,
            "weight_layout": weight_layout, "x_dtype": x_dtype, "weight_dtype": weight_dtype,
            "scale_dtype": scale_dtype, "per_token_scale_dtype": per_token_scale_dtype,
        }
        for name, expected in _GROUPED_ARGUMENT_DEFAULTS.items():
            actual = declared[name]
            if actual != expected:
                raise ModelingError(f"quantized_grouped_branch_unsupported:{name}={actual!r}")
        if output_dtype not in {"bf16", "bfloat16"}:
            raise ModelingError(
                f"quantized_grouped_output_dtype_unsupported:{output_dtype}")
        if bias is not None:
            raise ModelingError("quantized_grouped_bias_must_be_none")
        _GroupedCallbackFields.__init__(self, rows, k, n, phase, split_item, group_type, group_list_type,
                                        "bfloat16", weight_layout, x_dtype, weight_dtype, scale_dtype,
                                        per_token_scale_dtype, bias)

    @property
    def experts(self) -> int:
        return len(self.expert_rows)

    @property
    def active_ids(self) -> tuple[int, ...]:
        return tuple(index for index, rows in enumerate(self.expert_rows) if rows)

    @property
    def empty_ids(self) -> tuple[int, ...]:
        return tuple(index for index, rows in enumerate(self.expert_rows) if not rows)

    @property
    def groups(self) -> int:
        return len(self.active_ids)

    @property
    def tokens_per_expert(self) -> int:
        return next((rows for rows in self.expert_rows if rows), 0)

    @property
    def rows(self) -> int:
        return sum(self.expert_rows)

    @property
    def nz_storage_shape(self) -> tuple[int, ...]:
        return (self.experts, self.n // NZ_TILE_N, self.k // NZ_TILE_K,
                NZ_TILE_K, NZ_TILE_N)


GroupedCallbackValue: TypeAlias = (
    "None | bool | int | float | str | Sequence[GroupedCallbackValue] | Mapping[str, GroupedCallbackValue]"
)


@dataclass(frozen=True, slots=True)
class GroupedCallback:
    spec: GroupedCallbackSpec
    ops: tuple[LogicalOpNode, ...]
    recipes: Mapping[str, Recipe | PlannedRecipe]
    ledger: dict[str, GroupedCallbackValue]
    limitations: tuple[str, ...]


def _parse_arguments(arguments: Mapping[str, GroupedCallbackValue]) -> GroupedCallbackSpec:
    """Parse the narrow public builder arguments, refusing every other branch."""
    if not isinstance(arguments, Mapping):
        raise ModelingError("quantized_grouped_arguments_must_be_mapping")
    unknown = set(arguments) - ALLOWED_ARGUMENTS
    if unknown:
        raise ModelingError(
            "quantized_grouped_arguments_unsupported:" + ",".join(sorted(unknown)))
    if "expert_rows" not in arguments or "k" not in arguments or "n" not in arguments:
        raise ModelingError("quantized_grouped_requires_expert_rows_k_and_n")
    rows = arguments["expert_rows"]
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ModelingError("quantized_grouped_expert_rows_must_be_sequence")
    for name, expected in _GROUPED_ARGUMENT_DEFAULTS.items():
        _fixed(arguments, name, expected)
    output_dtype = arguments.get("output_dtype", _GROUPED_OUTPUT_DTYPE)
    if not isinstance(output_dtype, str) or output_dtype not in {"bf16", "bfloat16"}:
        raise ModelingError(
            f"quantized_grouped_output_dtype_unsupported:{output_dtype!r}")
    if arguments.get("bias", None) is not None:
        raise ModelingError("quantized_grouped_bias_must_be_none")
    phase = arguments.get("phase", "primitive")
    if not isinstance(phase, str):
        raise ModelingError(f"quantized_grouped_phase_unsupported:{phase}")
    return GroupedCallbackSpec(
        tuple(_integer(row, "expert_row_count", minimum=0) for row in rows),
        _integer(arguments["k"], "k"), _integer(arguments["n"], "n"),
        phase=phase, output_dtype=output_dtype,
    )


def _epilogue_record(spec: GroupedCallbackSpec) -> dict[str, GroupedCallbackValue]:
    vector_ops = _EPILOGUE_VECTOR_OPS_PER_OUTPUT * spec.rows * spec.n
    return {
        "contract": EPILOGUE_CONTRACT,
        "vector_ops": vector_ops,
        "operations_per_output": _EPILOGUE_VECTOR_OPS_PER_OUTPUT,
        "operations": (
            "read_int32_accumulator",
            "cast_int32_to_fp32",
            "multiply_fp32_per_channel_scale",
            "multiply_fp32_per_token_scale",
            "cast_bf16",
            "store_bf16_output",
        ),
        "accumulator_dtype": "int32",
        "accumulator_bytes": INT32_ACCUMULATOR_BYTES * spec.rows * spec.n,
        "output_dtype": "bfloat16",
        "output_bytes": BF16_BYTES * spec.rows * spec.n,
        "ordering": "after_complete_int32_accumulation_before_output_store",
        "service_status": "shared_matrix_final_k_epilogue",
    }


def _geometry(spec: GroupedCallbackSpec) -> dict[str, int | tuple[int, ...]]:
    groups = spec.groups
    rows = spec.rows
    counts = INT64_BYTES * spec.experts
    payload = INT8_BYTES * rows * spec.k
    activation_scales = FP32_BYTES * rows
    weight_payload = INT8_BYTES * groups * spec.k * spec.n
    weight_scales = FP32_BYTES * groups * spec.n
    packed_weight = weight_payload + weight_scales
    output = BF16_BYTES * rows * spec.n
    return {
        "experts": spec.experts,
        "expert_rows": spec.expert_rows,
        "active_expert_ids": spec.active_ids,
        "empty_expert_ids": spec.empty_ids,
        "active_groups": groups,
        "tokens_per_active_expert": spec.tokens_per_expert,
        "logical_m": rows,
        "n": spec.n,
        "k": spec.k,
        "flops": 2 * rows * spec.n * spec.k,
        "activation_payload_bytes": payload,
        "activation_scale_bytes": activation_scales,
        "weight_payload_bytes": weight_payload,
        "weight_scale_bytes": weight_scales,
        "packed_weight_bytes": packed_weight,
        "output_bytes": output,
        "group_list_scan_bytes": counts,
        "weight_bank_residency_bytes": INT8_BYTES * spec.experts * spec.k * spec.n,
        "weight_scale_bank_residency_bytes": FP32_BYTES * spec.experts * spec.n,
        "mte2_bytes": payload + activation_scales + packed_weight,
        "mte3_bytes": output,
        "hbm_bytes": payload + activation_scales + packed_weight + counts + output,
    }


def _ledger(spec: GroupedCallbackSpec, geometry: dict[str, int | tuple[int, ...]]) -> dict[str, GroupedCallbackValue]:
    return {
        "model": "analytic_grouped_int8_fractal_nz_call/1",
        "coverage_basis": "analytic_tensor_dataflow_and_shared_matrix_program",
        "identified_historical_compiled_kernel": None,
        "producer": {"path": PRODUCER_PATH, "sha256": PRODUCER_SHA256},
        "layout_source": SOURCES[0].to_dict(),
        "api": {
            "name": API,
            "x": "int8 [M,K] ND",
            "weight": f"int8 [E,K,N] {NZ_LAYOUT}",
            "scale": "float32 [E,N] per-channel",
            "bias": None,
            "per_token_scale": "float32 [M]",
            "split_item": 2,
            "group_type": 0,
            "group_list": "int64 direct counts [E]",
            "group_list_type": 1,
            "output_dtype": "bfloat16",
            "outputs": 1,
        },
        "geometry": geometry,
        "quantization": {
            "activation": "int8_dynamic_per_token",
            "weight": "int8_per_channel",
            "compute": "int8",
            "accumulation": "int32",
            "output": "bfloat16",
            "activation_quantization_timed": False,
            "weight_nz_conversion_timed": False,
        },
        "matrix": {
            "recipe": RECIPE_NAME,
            "core_recipe": "mapped_matmul",
            "matrix_groups": spec.groups,
            "equal_rows_per_group": spec.tokens_per_expert,
            "one_api_kernel_boundary": True,
            "global_dense_collapse": False,
            "epilogue": _epilogue_record(spec),
        },
        "group_list_fetch": {
            "bytes": spec.experts * INT64_BYTES,
            "policy": "one_shared_argument_fetch_before_grouped_compute",
            "scope": "analytic_hbm_argument_traffic",
            "per_core_scalar_instruction_schedule": "unresolved",
            "included_in_matrix_operands": False,
        },
        "timed_region": {
            "call": API,
            "starts": "before_python_api_call",
            "ends": "after_python_api_call_returns_output_0",
            "input_allocation_and_initialization": "outside",
            "activation_quantization": "outside",
            "weight_nz_conversion": "outside",
            "count_tensor_construction": "outside",
            "output_allocation": "inside_api_closure_unresolved",
            "api_host_dispatch": "inside_api_closure_unresolved",
            "runtime": "selected_case_device_and_submission_not_capture_timing",
        },
        "unresolved": list(_LIMITATIONS),
        "interpretation": (
            "Complete retained API dataflow with exact declared tensor arithmetic; "
            "not an identified historical compiled kernel or measured duration."
        ),
    }


def build_quantized_grouped_call_logical(
    arguments: Mapping[str, GroupedCallbackValue],
) -> tuple[GroupedCallbackSpec, tuple[LogicalOpNode, ...]]:
    """Build the pure SSA ``LogicalOpNode`` for the retained INT8/FRACTAL_NZ branch."""
    spec = _parse_arguments(arguments)
    rows, cols = spec.rows, spec.n
    weight_shape = (spec.experts, spec.k, cols)
    scale_bytes = spec.groups * cols * FP32_BYTES
    activation_bytes = rows * FP32_BYTES
    weight_bytes = spec.groups * spec.k * cols * INT8_BYTES + scale_bytes
    count_bytes = spec.experts * INT64_BYTES
    epilogue = MatrixEpilogueContract(
        activation_bytes, scale_bytes, _EPILOGUE_VECTOR_OPS_PER_OUTPUT,
    )
    builder = LogicalGraphBuilder(
        layer_idx=0, role=_ssa_role(spec.phase), stage=0, requests=(),
    )
    x_val = builder.input("x", (rows, spec.k), DTypeCode.INT8)
    builder.grouped_matmul(
        x_val, weight_shape=weight_shape, group_rows=spec.expert_rows, transpose_b=False,
        weight_storage_shape=Slot.of(spec.nz_storage_shape), weight_layout=NZ_LAYOUT,
        group_list_encoding="count",
        output_dtype=Slot.of(parse_dtype_code(spec.output_dtype)),
        weight_dtype=Slot.of(parse_dtype_code(spec.weight_dtype)),
        compute_dtype=Slot.of(parse_dtype_code(spec.x_dtype)),
        accum_dtype=DTypeCode.INT32, epilogue=Slot.of(epilogue), tile_alignment=1,
        name="grouped_matmul",
    )
    (emitted,) = builder.emit_logical_nodes(stage=0, requests=())
    node = replace(
        emitted,
        quant=replace(
            emitted.quant,
            output_format=Slot.of(op_enums.parse_numeric_format(spec.output_dtype)),
            activation_scale_format=Slot.of(op_enums.parse_scale_format(spec.per_token_scale_dtype)),
            activation_scale_bytes=Slot.of(float(activation_bytes)),
            activation_scale_shape=Slot.of((rows,)),
            weight_scale_format=Slot.of(op_enums.parse_scale_format(spec.scale_dtype)),
            weight_scale_shape=Slot.of((spec.experts, cols)),
            packed_weight_bytes=Slot.of(weight_bytes),
        ),
        execution=replace(
            emitted.execution,
            lowering=replace(
                emitted.execution.lowering,
                api=Slot.of(API),
                source=Slot.of(DeclarationSource("capture_producer", path=PRODUCER_PATH, sha256=PRODUCER_SHA256)),
            ),
            operands=Slot.of(OperandExecutionDeclaration(
                group_list_dtype=Slot.of(DTypeCode.INT64), group_list_shape=Slot.of((spec.experts,)),
                group_list_scan_bytes=Slot.of(float(count_bytes)),
            )),
        ),
    )
    return spec, (node,)


def _grouped_work_terms(spec: GroupedCallbackSpec) -> ResourceWorkTerms:
    """Compute exact grouped matmul resource work terms from ``GroupedCallbackSpec``."""
    rows, cols = spec.rows, spec.n
    activation_bytes = rows * FP32_BYTES
    weight_bytes = spec.groups * spec.k * cols * INT8_BYTES + spec.groups * cols * FP32_BYTES
    count_bytes = spec.experts * INT64_BYTES
    mte2 = float(rows * spec.k + activation_bytes + weight_bytes)
    mte3 = float(rows * cols * BF16_BYTES)
    return ResourceWorkTerms(
        aic_flops=(("int8", float(2 * rows * cols * spec.k)),),
        aiv_ops=float(rows * cols * _EPILOGUE_VECTOR_OPS_PER_OUTPUT),
        mte2_aic_bytes=mte2,
        mte3_bytes=mte3,
        hbm_read_bytes=mte2 + float(count_bytes),
        hbm_write_bytes=mte3,
    )


def _bind_grouped_node(
    spec: GroupedCallbackSpec, node: LogicalOpNode, *, implementation: str,
) -> LogicalOpNode:
    """Attach explicit callback implementation and resource work terms onto ``node``."""
    return replace(
        node,
        execution=replace(
            node.execution,
            lowering=replace(
                node.execution.lowering,
                implementation=Slot.of(implementation),
                resource_work=Slot.of(_grouped_work_terms(spec)),
            ),
        ),
    )


def build_quantized_grouped_call(arguments: Mapping[str, GroupedCallbackValue]) -> GroupedCallback:
    """Build pure SSA ``GroupedCallback`` over ``build_quantized_grouped_call_logical``."""
    spec, (raw_node,) = build_quantized_grouped_call_logical(arguments)
    node = _bind_grouped_node(spec, raw_node, implementation=RECIPE_NAME)
    MatrixEpilogue.from_op(node)
    return GroupedCallback(
        spec, (node,), MappingProxyType({RECIPE_NAME: _GroupedCallbackMatmul()}),
        _ledger(spec, _geometry(spec)), _LIMITATIONS,
    )


class _GroupedCallbackMatmul(MatrixReplayRecipe):
    """Fetch the count argument without adding it to matrix operand traffic."""

    def lower(self, context: RecipeContext) -> KernelProgram:
        node = context.op
        if not isinstance(node, LogicalOpNode):
            raise ModelingError("quantized_grouped_requires_operator")
        count_bytes = node.execution.operands.value_or(OperandExecutionDeclaration()).group_list_scan_bytes.value_or(0.0)
        rw = node.execution.lowering.resource_work.value_or(ResourceWorkTerms())
        compute_dt = node.quant.compute_format.text_or(node_primary_dtype(node).value)
        bind_phase: _BindPhase = context.for_phase
        matrix_context = bind_phase(
            Work(
                matrix={compute_dt: rw.total_aic_flops},
                resources={
                    "hbm": rw.total_hbm_bytes - count_bytes,
                    "mte2": rw.mte2_aic_bytes + rw.mte2_aiv_bytes,
                    "mte3": rw.mte3_bytes,
                    "vector": rw.aiv_ops,
                },
            ),
            kernel="quantized_grouped_matrix",
        )
        return KernelProgram((
            Stage("setup", latency=context.setup_ms),
            Stage("group_counts", {context.resource_names["hbm"]: count_bytes},
                  after=("setup",)),
            Stage("matrix", after=("group_counts",),
                  program=Slot.of(self.lower_logical(node, matrix_context))),
        ), minimum_ms=context.minimum_ms)


_FRACTAL_M = 16
_FRACTAL_N = 16
_INT8_FRACTAL_K = 32
_SOURCE_OUTPUT_PARTITIONS = 2
_SOURCE_OUTPUT_ALIGNMENT = 8
_SOURCE_OUTPUT_CHUNKS = 4
_SOURCE_BUFFER_ALIGNMENT = 32
_SOURCE_BUFFER_SLOTS = 2
_ARCH35_PRESET = "npu_arch_3510"
_SOURCE_COMPUTE_TILE_LIMIT = 128
_SOURCE_GROUP_SCANS_PER_OWNER = 3


_SOURCE_LIMITATIONS = (
    "historical_loaded_binary_tiling_and_source_branch_identity",
    "actual_host_tiling_and_MatmulImpl_inner_load_instruction_selection",
    "scalar_group_scan_address_control_and_cross_core_handshake_service",
    "NZ_transactions_cache_residency_and_instruction_startup",
    "host_dispatch_output_allocation_and_graph_internal_submission_gaps",
)

_TileShape = tuple[int, int]


def _source_owner_program(
    context: RecipeContext, node: LogicalOpNode, tiling: QuantGroupedTiling, core: int,
    tiles: tuple[_TileShape, ...], k_slices: tuple[int, ...],
    subtile_flops: Callable[[int, int, int, tuple[int, int, int]], tuple[int, ...]],
    dims: tuple[int, int, int], compute_m: int, compute_n: int,
) -> KernelProgram:
    """Bind source-ordered L1 refills and partitioned Fixpipe publication."""
    cores = context.core_count
    total_m, n, k = node_matrix_shape(node)
    epilogue = MatrixEpilogue.from_op(node)
    inputs, weights = epilogue.operands(node)
    groups = node.execution.lowering.matrix_groups.value_or(1)
    names = context.resource_names
    operand_role = read_role(names)
    scale_role = read_role(names, aiv=0)
    partitions = _SOURCE_OUTPUT_PARTITIONS
    aivs = cores * partitions
    if context.resource_units.get("vector") != aivs or context.pool_units.get("ub") != aivs:
        raise ModelingError("matrix_output_vector_partition_topology_mismatch")
    for role in ("hbm", "cube", "mte1", scale_role, "vector", "mte3", "fixpipe"):
        if role not in names:
            raise ModelingError(f"matrix_output_resource_required:{role}")
    row_scale_width = epilogue.row_scale_bytes / total_m
    column_scale_width = epilogue.column_scale_bytes / (groups * n)
    resident_rows = math.ceil(tiling.base_m / partitions)
    resident_columns = math.ceil(tiling.base_n / _SOURCE_OUTPUT_ALIGNMENT) * _SOURCE_OUTPUT_ALIGNMENT
    resident = (resident_rows * resident_columns * INT32_ACCUMULATOR_BYTES
                + tiling.base_n * column_scale_width
                + math.ceil(resident_rows * row_scale_width / _SOURCE_BUFFER_ALIGNMENT) * _SOURCE_BUFFER_ALIGNMENT
                + _SOURCE_BUFFER_SLOTS * math.ceil(resident_rows / _SOURCE_OUTPUT_CHUNKS) * tiling.base_n * BF16_BYTES)
    buffers = tuple(context.allocate(f"partition{i}", "ub", resident, (core * partitions + i,))
                    for i in range(partitions))
    slices = len(k_slices)
    admitted = node.execution.operands.value_or(OperandExecutionDeclaration()).admitted_l2_read_hit_bytes.value_or(0.0)
    full_reads = inputs + weights + epilogue.row_scale_bytes + epilogue.column_scale_bytes
    read_scale = 1.0 - min(max(0.0, admitted), full_reads) / full_reads

    def output(rows: int, cols: int) -> KernelProgram:
        per_partition = math.ceil(rows / partitions)
        programs = []
        for partition, part_rows in enumerate((per_partition, rows - per_partition)):
            if not part_rows:
                continue
            owner = core * partitions + partition
            placement = context.owned(owner, aivs, ("vector", scale_role, "mte3"))
            scale_hbm = (epilogue.row_scale_bytes + epilogue.column_scale_bytes) * (part_rows * cols / (total_m * n))
            chunks = min(_SOURCE_OUTPUT_CHUNKS, part_rows)
            chunk_rows = math.ceil(part_rows / chunks)

            def chunk(index: int, *, part_rows: int = part_rows, chunk_rows: int = chunk_rows,
                      placement: dict[str, tuple[int, ...]] = placement) -> tuple[Stage, Stage]:
                height = min(chunk_rows, part_rows - index * chunk_rows)
                size = height * cols * BF16_BYTES
                return (
                    Stage("vector", context.bind(Work(resources={"vector": epilogue.operations_per_output * height * cols})),
                          placement=placement),
                    Stage("store", context.bind(Work(resources={"hbm": size, "mte3": size})),
                          after=("vector",), placement=placement),
                )

            programs.append(KernelProgram((
                Stage("scales", context.bind(Work(resources={
                    scale_role: part_rows * row_scale_width + cols * column_scale_width,
                    "hbm": scale_hbm,
                })), placement=placement),
                Stage("output", after=("scales",), program=Slot.of(
                    PipelineProgram(math.ceil(part_rows / chunk_rows), _SOURCE_BUFFER_SLOTS, chunk))),
            )))
        published = per_partition * partitions * cols * INT32_ACCUMULATOR_BYTES
        return KernelProgram((
            Stage("publish", context.bind(Work(resources={"fixpipe": published})),
                  placement=context.owned(core, cores, ("fixpipe",))),
            Stage("partitions", after=("publish",), program=Slot.of(ParallelProgram(tuple(programs)))),
        ))

    def alloc(name: str, pool: str, size: float) -> tuple[Allocation, ...]:
        return (context.allocate(name, pool, size, (core,)),) if pool in context.pool_names else ()

    def panel(
        index: int,
    ) -> tuple[Stage, tuple[tuple[tuple[Stage, ...], bool], ...], tuple[Allocation, ...]]:
        wave, kk = divmod(index, slices)
        rows, cols = tiles[wave]
        kd = k_slices[kk]
        k_fraction = kd / k
        tile_fraction = rows * cols / (total_m * n)
        a_copy = inputs * rows / total_m * k_fraction
        b_copy = weights * cols / (n * groups) * k_fraction
        reads = (inputs * tile_fraction * k_fraction + weights * tile_fraction * k_fraction) * read_scale
        l1 = alloc(f"panel{index}", "l1", a_copy + b_copy)
        l0c = alloc(f"accumulator{wave}", "l0c", rows * cols * INT32_ACCUMULATOR_BYTES)
        inner_n = math.ceil(cols / compute_n)
        flops = subtile_flops(rows, cols, kd, dims)
        steps = []
        for part, issued in enumerate(flops):
            mi, ni = divmod(part, inner_n)
            a = min(compute_m, rows - mi * compute_m)
            b = min(compute_n, cols - ni * compute_n)
            left, right = max(a_copy * a / rows, a * kd), max(b_copy * b / cols, b * kd)
            local = (*alloc(f"a{index}:{part}", "l0a", left), *alloc(f"b{index}:{part}", "l0b", right))
            stages = [
                Stage("operand", {names["mte1"]: left + right}, acquire=local,
                      placement=context.owned(core, cores, ("mte1",))),
                Stage("matrix", context.bind(Work(matrix={"int8": issued})), after=("operand",), free=local,
                      acquire=l0c if kk == 0 and part == 0 else (),
                      placement=context.owned(core, cores, ("cube", "vector"))),
            ]
            last = part == len(flops) - 1
            if last and kk == slices - 1:
                stages.append(Stage("output", after=("matrix",), free=l0c, program=Slot.of(output(rows, cols))))
            steps.append((tuple(stages), last))
        load = Stage("load", {names[operand_role]: a_copy + b_copy, names["hbm"]: reads},
                     acquire=l1, placement=context.owned(core, cores, (operand_role,)))
        return load, tuple(steps), l1

    pipeline = RefillPipeline(len(tiles) * slices, _SOURCE_BUFFER_SLOTS, _SOURCE_BUFFER_SLOTS, panel, slices)
    return KernelProgram((
        Stage("reserve_output", acquire=buffers),
        Stage("body", after=("reserve_output",), program=Slot.of(pipeline)),
        Stage("release_output", after=("body",), free=buffers),
    ))



def build_quantized_grouped_source_call_logical(
    arguments: Mapping[str, GroupedCallbackValue],
) -> tuple[GroupedCallbackSpec, QuantGroupedTiling, tuple[LogicalOpNode, ...]]:
    """Build pure SSA ``LogicalOpNode`` with explicit source-tiling contract."""
    raw = dict(arguments)
    declared_tiling = raw.pop("tiling", None)
    if declared_tiling is None:
        raise ModelingError("source_grouped_requires_explicit_tiling")
    if not isinstance(declared_tiling, Mapping):
        raise ModelingError("source_grouped_tiling_requires_mapping")
    if declared_tiling.keys() != {"base_m", "base_n", "base_k", "used_cores"}:
        raise ModelingError("source_grouped_tiling_fields_invalid")
    base_m, base_n, base_k, used_cores = (
        declared_tiling[key] for key in ("base_m", "base_n", "base_k", "used_cores")
    )
    if type(base_m) is not int or type(base_n) is not int or type(base_k) is not int or type(used_cores) is not int:
        raise ModelingError("source_grouped_tiling_requires_integer_fields")
    tiling = QuantGroupedTiling(base_m, base_n, base_k, used_cores)
    spec, (base_node,) = build_quantized_grouped_call_logical(raw)
    node = replace(
        base_node, source_boundary="kernel",
        execution=replace(base_node.execution, matrix=Slot.of(replace(
            base_node.execution.matrix.value,
            tiling=Slot.of(MatrixTilingDeclaration(
                tile_m=Slot.of(tiling.base_m), tile_n=Slot.of(tiling.base_n), tile_k=Slot.of(tiling.base_k),
            )),
        ))),
        provenance=OpaqueProvenance.from_diagnostic("historical_dispatch_identified", "False"),
    )
    return spec, tiling, (node,)


def build_quantized_grouped_source_call(arguments: Mapping[str, GroupedCallbackValue]) -> GroupedCallback:
    """[Cohesive-Pipeline] Pure SSA grouped source callback over ``build_quantized_grouped_source_call_logical``."""
    spec, tiling, (raw_node,) = build_quantized_grouped_source_call_logical(arguments)
    base_ledger = _ledger(spec, _geometry(spec))
    original = _bind_grouped_node(spec, raw_node, implementation=IMPLEMENTATION_ID)
    rw = original.execution.lowering.resource_work.value_or(ResourceWorkTerms())
    MatrixEpilogue.from_op(original)
    schedule = plan_quant_grouped(spec.expert_rows, spec.n, spec.k, tiling)
    compute_m = math.gcd(_SOURCE_COMPUTE_TILE_LIMIT, tiling.base_m)
    compute_n = math.gcd(_SOURCE_COMPUTE_TILE_LIMIT, tiling.base_n)
    counts = spec.experts * INT64_BYTES
    base_resources = {
        "hbm": rw.total_hbm_bytes - counts, "mte2": rw.mte2_aic_bytes + rw.mte2_aiv_bytes,
        "mte3": rw.mte3_bytes, "vector": rw.aiv_ops,
    }
    # This ledger counts declared copies, not native cache transactions or
    # scalar instructions. It streams the same finite rectangular partition.
    copies = inner = scales = publish = 0
    for owner in range(tiling.used_cores):
        for tile in schedule.iter_owner_tiles(owner):
            copies += (tile.m + tile.n) * spec.k
            inner += (tile.m * spec.k * math.ceil(tile.n / compute_n)
                      + tile.n * spec.k * math.ceil(tile.m / compute_m))
            scales += FP32_BYTES * (tile.m + tile.n * min(2, tile.m))
            publish += math.ceil(tile.m / 2) * 2 * tile.n * INT32_ACCUMULATOR_BYTES

    def _int8_fractal_dims(geometry: Geometry) -> tuple[int, int, int]:
        waves = geometry.datapath.subtile_wave if geometry.datapath else ()
        wave = next((item for item in waves if item.native_mode == "int8"), None)
        if wave is not None:
            return int(wave.tile_m), int(wave.tile_n), int(wave.tile_k)
        return _FRACTAL_M, _FRACTAL_N, _INT8_FRACTAL_K

    def _tile_subtile_flops(tile_m: int, tile_n: int, kd: int, dims: tuple[int, int, int]) -> tuple[int, ...]:
        tm, tn, tk = dims
        inner_n = math.ceil(tile_n / compute_n)
        count = math.ceil(tile_m / compute_m) * inner_n
        k_issues = math.ceil(kd / tk)
        unit = 2 * tm * tn * tk
        out = []
        for part in range(count):
            ai = min(compute_m, tile_m - (part // inner_n) * compute_m)
            bi = min(compute_n, tile_n - (part % inner_n) * compute_n)
            out.append(math.ceil(ai / tm) * math.ceil(bi / tn) * k_issues * unit)
        return tuple(out)

    def plan_logical(node: LogicalOpNode, geometry: Geometry) -> OperatorPlan:
        del node
        arch = geometry.compute_arch
        datapath = geometry.datapath
        has_l0c_to_ub = bool(datapath.has_l0c_to_ub) if datapath is not None else False
        if arch is None or arch.preset != _ARCH35_PRESET or not has_l0c_to_ub:
            preset = arch.preset if arch is not None else "unknown"
            raise ModelingError(f"source_grouped_requires_arch35_l0c_to_ub:{preset}")
        if tiling.used_cores > geometry.compute_units:
            raise ModelingError("source_grouped_tiling_exceeds_physical_owners")
        dims = _int8_fractal_dims(geometry)
        nk = math.ceil(spec.k / tiling.base_k)
        k_slices = tuple(min(tiling.base_k, spec.k - kk * tiling.base_k) for kk in range(nk))
        issued_flops = sum(
            sum(_tile_subtile_flops(tile.m, tile.n, kd, dims))
            for owner in range(tiling.used_cores)
            for tile in schedule.iter_owner_tiles(owner)
            for kd in k_slices
        )
        phase_work = Work(matrix={"int8": issued_flops}, resources=base_resources)
        operand_role = read_role(geometry.resource_units)
        scale_role = read_role(geometry.resource_units, aiv=0)
        resources = {"hbm": rw.total_hbm_bytes, "mte1": inner, "fixpipe": publish,
                     "vector": rw.aiv_ops, "mte3": rw.mte3_bytes}
        resources[operand_role] = resources.get(operand_role, 0) + copies
        resources[scale_role] = resources.get(scale_role, 0) + scales

        def execute(context: RecipeContext) -> KernelProgram:
            bind_phase: _BindPhase = context.for_phase
            matrix_context = bind_phase(phase_work, kernel=IMPLEMENTATION_ID + ":matrix")
            programs = tuple(
                _source_owner_program(matrix_context, original, tiling, owner, tiles, k_slices,
                                      _tile_subtile_flops, dims, compute_m, compute_n)
                for owner in range(tiling.used_cores)
                if (tiles := tuple((tile.m, tile.n) for tile in schedule.iter_owner_tiles(owner)))
            )
            program = KernelProgram((
                Stage("setup", latency=matrix_context.setup_ms),
                Stage("cores", after=("setup",), program=Slot.of(ParallelProgram(programs))),
            ), minimum_ms=matrix_context.minimum_ms)
            return KernelProgram((
                Stage("group_counts", {context.resource_names["hbm"]: counts}),
                Stage("matrix", after=("group_counts",), program=Slot.of(program)),
            ))

        return OperatorPlan(Work({"int8": issued_flops}, resources), execute)

    summary = schedule.summary()
    matrix = base_ledger["matrix"]
    if not isinstance(matrix, Mapping):
        raise ModelingError("source_grouped_requires_matrix_ledger")
    ledger: dict[str, GroupedCallbackValue] = {
        **base_ledger,
        "model": IMPLEMENTATION_ID,
        "coverage_basis": "pinned_source_schedule_with_declared_tiling_and_shared_matrix_core",
        "source_schedule": summary,
        "nz_access": {
            "storage": "[E,N/32,K/16,16,32]",
            "k_panel": tiling.base_k,
            "whole_k16_n32_blocks": True,
            "partial_k_panel": "one_range_per_N32_block_with_full_K_stride",
            "storage_spans": "schedule.iter_weight_spans; not_native_DMA_transactions",
            "bandwidth_work": "payload_bytes_with_ideal_shared_HBM_reuse",
        },
        "matrix": {
            **matrix, "recipe": IMPLEMENTATION_ID,
            "core_recipe": "hierarchical_matmul",
            "tiling_basis": "caller_declared_not_recovered_host_dispatch",
            "inner_mapping": {
                "compute_m": compute_m, "compute_n": compute_n,
                "basis": "shared_core_divisor_mapping_not_native_MatmulImpl_dispatch",
            },
            "owner_boundary": "next_tile_waits_for_local_output_completion",
        },
        "output_path": {
            "transfer": "fixpipe_int32_to_two_vector_local_buffers",
            "row_split": "ceil_half_with_empty_partition_skipped",
            "publication_bytes": publish,
            "private_scale_bytes": scales,
            "buffer_lifetime": "owner_invocation",
            "useful_store_bytes": rw.mte3_bytes,
        },
        "group_control": {
            "original_groups": spec.experts,
            "launched_matrix_owners": tiling.used_cores,
            "source_group_visits": spec.experts * tiling.used_cores * _SOURCE_GROUP_SCANS_PER_OWNER,
            "count_hbm_policy": "one_shared_cached_argument_fetch",
            "scalar_issue_and_handshake_service": "unresolved_not_charged",
        },
        "unresolved": list(_SOURCE_LIMITATIONS),
        "interpretation": (
            "Explicit source-geometry scenario; no historical dispatch identification, "
            "timing calibration, event-boundary equality or accuracy claim."
        ),
    }
    recipes = MappingProxyType({IMPLEMENTATION_ID: PlannedRecipe(build_logical=plan_logical)})
    return GroupedCallback(spec, (original,), recipes, ledger, _SOURCE_LIMITATIONS)


# Public result name used by the capture reader.
QuantizedGroupedCall = GroupedCallback
