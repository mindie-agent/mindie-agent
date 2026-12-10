# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure forward CATLASS (K2) and FuseRegion (K3) executable replay binding.

[Role] Resolve bound CATLASS (K2) and FuseRegion (K3) template edits into
  executable ``PlannedRecipe`` + ``FusedRegionSummary`` pairs for rewrite replay
  and verification without importing ``mindie_sim.optimization``.
[Invariants] Replay specialization and obligation derivation share one
  deterministic template lowering path; zero reverse op/recipe guessing and zero
  hardcoded model geometry defaults (no 96/7168).
[Timeouts & Locks] Local finite template specialization and lowering; no locks or I/O.
[Side-Effect Policy] Pure read-only capability queries and recipe construction.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import Field, dataclass, replace
from math import prod
from types import MappingProxyType
from typing import (
    ClassVar,
    Literal,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    Unpack,
    get_args,
    overload,
    runtime_checkable,
)

from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import ValidatedDomainId, canonical_sha256, domain_id_text
from mindie_agent.sim.ir.leaf_program import CohortSpec, LeafStageSpec
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    HyperConnKernelSpec,
    RecurrentKernelSpec,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    FuseRegionDeclaration,
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    MatrixTilingDeclaration,
    RegionEdgeDeclaration,
    RegionTensorObligation,
    RewriteExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import LinearSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.contracts import Event
from mindie_agent.sim.prediction.runtime.engine_types import Allocation
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    HbmBusSpec,
    MemoryAccessPattern,
    _merge_byte_intervals,
)
from mindie_agent.sim.prediction.runtime.stage import Program, ProgramRuntime, Stage
from mindie_agent.sim.prediction.runtime.tile_solver import AlgorithmKind, TileShape
from mindie_agent.sim.rewrite.template_calibration import SEALED_TILELANG_CALIBRATION
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.operators import (
    OpSpec,
    TensorPrecisionABI,
    Work,
    operator_choice,
)
from mindie_agent.sim.schema.physical_mechanisms import MAIN_STREAM, StreamPlan
from mindie_agent.sim.schema.step import RankOps
from mindie_agent.sim.templates import (
    PeriodicCatlassProgram as _PeriodicCatlassProgram,
)
from mindie_agent.sim.templates import (
    StreamingCatlassProgram as _StreamingCatlassProgram,
)
from mindie_agent.sim.templates.catlass_catalog import (
    CatlassProblem,
    streamk_partition,
)
from mindie_agent.sim.templates.contracts import (
    CatlassKernelSpec,
    DslKernelSpec,
    EdgeRouteBinding,
    EvgKind,
    EvgVisitorNode,
    FusedRegionSummary,
    SemanticWorkItem,
    TemplateLoweringResult,
    TensorRangeObligation,
    TileLangCubeEpilogue,
    TileLangDispatchMode,
)
from mindie_agent.sim.templates.dsl_catalog import (
    ATTN_RES,
    COMMIT_KDA,
    FLASH_KDA,
    MEGA_KDA,
    MLA_CACHE_PAGE_SIZE,
    MLA_PROLOG,
    MQSMLA,
    QSLI,
    AttnResProblem,
    CommitRecurrentKdaProblem,
    DslProblem,
    FlashKdaProblem,
    MegaRecurrentKdaProblem,
    MixedQuantSparseMlaProblem,
    MlaPrologProblem,
    QsliProblem,
)
from mindie_agent.sim.templates.fuse_region import _RecipeContextLike
from mindie_agent.sim.templates.registry import _RegionOptions, builtin_template_catalog

from .apply import AppliedPlan, ResolvedScenario, TemplateBinding, _die, _path
from .dual_cert import _register_summary_resolver
from .schema import (
    FuseRegion,
    TemplateParameter,
    TemplateTier,
    _StructuredValue,
    canonical_recipe_content,
)

OperatorPlan = CanonicalOriginSpine.OperatorPlan
PlannedRecipe = CanonicalOriginSpine.PlannedRecipe
bind_stream_owners = CanonicalOriginSpine.bind_stream_owners
_ReplayRecipe: TypeAlias = CanonicalOriginSpine.ReplayRecipe

MATRIX_RANK = 3
_PAIR_LEN = 2
_GROUPED_FAMILIES = frozenset({"grouped_gemm", "grouped_matmul", "grouped_moe", "mc2"})
_MX_MODES = frozenset({"mxfp8", "mxfp4", "a8w4_mx"})
_MX_SCALE_GROUP_SIZE = 32
_FP8_FORMATS = frozenset({"fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2"})
_FP4_FORMATS = frozenset({"fp4", "fp4_e2m1"})
_EMPTY_MATRIX = MatrixExecutionDeclaration()
_EMPTY_BACKING = MatrixBackingDeclaration()
_EMPTY_TILING = MatrixTilingDeclaration()
_EMPTY_REWRITE = RewriteExecutionDeclaration()
_CATLASS_FIELDS: Mapping[str, Callable[[CatlassKernelSpec], str | int | tuple[int, ...]]] = MappingProxyType({
    "dispatch_policy": lambda spec: spec.dispatch_policy,
    "scheduler": lambda spec: spec.scheduler,
    "splitk_factor": lambda spec: spec.splitk_factor,
    "swizzle_offset": lambda spec: spec.swizzle_offset,
    "swizzle_direction": lambda spec: spec.swizzle_direction,
    "l1_tile_shape": lambda spec: spec.l1_tile_shape,
    "l0_tile_shape": lambda spec: spec.l0_tile_shape,
    "stages": lambda spec: spec.stages,
    "epilogue_kind": lambda spec: spec.epilogue_kind,
    "simt_thread_block_dim": lambda spec: (
        spec.simt_thread_block_dim.value if spec.simt_thread_block_dim.present else ""
    ),
})
_PIPE_ROLE_MAP = MappingProxyType({
    "mte2_aic": "mte2",
    "mte2_aiv": "mte2",
    "vec_alu": "vector",
    "vec_reduce": "vector",
    "vec_sfu": "vector",
    "sort_topk": "vector",
    "aiv_simt": "vector",
})

__all__ = (
    "MATRIX_RANK",
    "streamk_crossing_partials",
    "_dsl_declarations",
    "_declared_regions",
    "_convex_members",
    "_matrix_problem",
    "_region_lowerer",
    "_catlass_spec_params",
    "bind_catalog_recipe",
    "replay_catalog_binding",
)


_TemplateParams: TypeAlias = tuple[TemplateParameter, ...]
_AllocReplacements: TypeAlias = tuple[tuple[str, str], ...]
_MemoValue: TypeAlias = _StructuredValue
_T = TypeVar("_T")


class _AccessRecord(Protocol):
    __dataclass_fields__: ClassVar[dict[str, Field[_StructuredValue]]]

    @property
    def pattern(self) -> MemoryAccessPattern: ...

_AccessRecordT = TypeVar("_AccessRecordT", bound=_AccessRecord)


class _CatalogLowerer(Protocol):
    def __call__(
        self, datapath: DatapathCapabilitySpec, *, die: int, region_id: str,
        context: _RecipeContextLike | None = None,
    ) -> TemplateLoweringResult: ...


class _RegionBinding(_RegionOptions, total=False):
    die: int


@runtime_checkable
class _ResourceWorkProgram(Protocol):
    @property
    def resource_work(self) -> Iterable[tuple[str, float]]: ...


@runtime_checkable
class _ContextProgram(Protocol):
    def with_context(self, datapath: DatapathCapabilitySpec, context: _RecipeContextLike) -> Program: ...


@runtime_checkable
class _HbmProgram(Protocol):
    @property
    def hbm_bus(self) -> HbmBusSpec | None: ...


@runtime_checkable
class _StagedProgram(Protocol):
    @property
    def stages(self) -> Iterable[Stage]: ...


def _domain_id_value(identity: ValidatedDomainId) -> str:
    return identity.value


def _stage_program(program: Program) -> Iterable[Stage]:
    if isinstance(program, _StagedProgram):
        return program.stages
    raise AttributeError(f"'{type(program).__name__}' object has no attribute 'stages'")




class _UnusedLowering(Protocol):
    def __call__(self, *args: Hashable, **kwargs: Hashable) -> None: ...


_CatalogMemo: TypeAlias = dict[
    tuple[_MemoValue, ...], tuple[_CatalogLowerer, TemplateLoweringResult, CatlassProblem | None, str, int],
]
_ExplicitLowering: TypeAlias = tuple[
    Literal["explicit"], _ReplayRecipe, FusedRegionSummary, None, tuple[int, int], int, _UnusedLowering, None,
]
_MemoizedLowering: TypeAlias = tuple[
    Literal["memo"], Program | None, FusedRegionSummary, DatapathCapabilitySpec,
    tuple[int, int], int, _CatalogLowerer, TemplateLoweringResult,
]
_SummaryResolver: TypeAlias = Callable[
    [ResolvedScenario, RankOps, OpSpec, TemplateBinding | None, AppliedPlan, StreamPlan | None],
    FusedRegionSummary | None,
]
_ResolverFactory: TypeAlias = Callable[[], _SummaryResolver]

_scenario_path: Callable[[ResolvedScenario, int, int], DatapathCapabilitySpec] = _path
_scenario_die: Callable[[ResolvedScenario, int, int], Device] = _die
_register_resolver: Callable[[_ResolverFactory], _ResolverFactory] = _register_summary_resolver


def _unused_lowering(*args: Hashable, **kwargs: Hashable) -> None:
    return None


def _catlass_spec_tuple(specs: tuple[CatlassKernelSpec, ...] | tuple[DslKernelSpec, ...]) -> TypeGuard[tuple[CatlassKernelSpec, ...]]:
    return all(isinstance(spec, CatlassKernelSpec) for spec in specs)


def _is_resource_counter(value: Counter[str]) -> TypeGuard[dict[str, float]]:
    # Counts carry physical work and the standard Counter accepts fractional amounts.
    return isinstance(value, Counter)


def streamk_crossing_partials(b_tot: int, g_k: int, c_aic: int) -> int:
    """Return exact StreamK cross-tile partial count for ``(b_tot, g_k, c_aic)``."""
    if b_tot < 0 or g_k < 1 or c_aic < 0:
        raise ValueError("invalid StreamK geometry")
    return streamk_partition(b_tot, g_k, c_aic).partial_count if c_aic else 0


def _weight_allocation_id(backing: MatrixBackingDeclaration) -> str | None:
    allocation = backing.allocation_id
    return allocation.value.value if allocation.present else None


def _matrix_has_bias(op: OpSpec) -> bool:
    semantics = op.semantics.value if op.semantics.present else None
    return semantics.has_bias if isinstance(semantics, LinearSemantics) else op.execution.pointwise.bias.value_or(False)


_CATLASS_DTYPE_ALIASES: Mapping[str, str] = MappingProxyType({
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "float8_e4m3fn": "fp8_e4m3",
    "float8_e4m3": "fp8_e4m3",
    "fp8_e4m3fn": "fp8_e4m3",
    "fp8_e4m3": "fp8_e4m3",
    "float8_e5m2": "fp8_e5m2",
    "float4_e2m1": "fp4_e2m1",
    "fp4": "fp4_e2m1",
    "ue8m0": "fp8_e8m0",
})
_ABI_METHOD_MX_MODES: Mapping[str, str] = MappingProxyType({
    "mx_fp8": "mxfp8",
    "mx_fp4": "mxfp4",
})


def _norm_catlass_dtype(raw: str) -> str:
    tok = str(raw or "").strip().lower()
    return _CATLASS_DTYPE_ALIASES.get(tok, tok)


def _weight_backing_offset(backing: MatrixBackingDeclaration) -> int:
    if not backing.weight_ranges:
        return 0
    merged = _merge_byte_intervals(tuple((span.start, span.stop) for span in backing.weight_ranges))
    if len(merged) != 1:
        raise ModelingError("rewrite_catlass_disjoint_weight_ranges")
    return merged[0][0]


def _weight_backing_version(backing: MatrixBackingDeclaration) -> int:
    version = backing.weight_tensor_version.value_or(backing.tensor_version.value_or(0))
    return max(0, version)


def _is_mx_weight_block(dims: tuple[int, ...]) -> bool:
    return bool(dims) and dims[-1] == _MX_SCALE_GROUP_SIZE and all(dim == 1 for dim in dims[:-1])


def _is_mx_group_size(
    op: OpSpec, backing: MatrixBackingDeclaration, p_abi: TensorPrecisionABI | None = None,
) -> bool:
    """True when declared activation/weight microscaling group size matches hardware MX32."""
    if backing.mx_scale_group.value_or(0) == _MX_SCALE_GROUP_SIZE:
        return True
    if p_abi is not None:
        wt_block = p_abi.weight_block or op.quant.weight_block.value_or(())
        act_group = p_abi.act_group_size or op.quant.activation_group_size.value_or(0)
    else:
        wt_block = op.quant.weight_block.value_or(())
        act_group = op.quant.activation_group_size.value_or(0) or op.quant.group_size.value_or(0)
    if wt_block and not _is_mx_weight_block(wt_block):
        return False
    if act_group and act_group != _MX_SCALE_GROUP_SIZE:
        return False
    return act_group == _MX_SCALE_GROUP_SIZE or _is_mx_weight_block(wt_block)


def _catlass_accumulation_dtype(input_dtype: str) -> str:
    """Resolve the accumulation type implied by the CATLASS input format."""
    if input_dtype == "int8":
        return "int32"
    return "fp32"


def _resolve_catlass_precisions(op: OpSpec, matrix: MatrixExecutionDeclaration) -> tuple[str, str, str, str, str | None]:
    """Derive ``(dtype_a, dtype_b, dtype_c, dtype_acc, mx_mode)`` from the bound precision and matrix declarations."""
    quant = op.quant
    activation_format = quant.activation_format.value.value if quant.activation_format.present else ""
    input_dtype = quant.dtype_a.value.value if quant.dtype_a.present else ""
    weight_dtype = quant.dtype_b.value.value if quant.dtype_b.present else ""
    weight_format = quant.weight_format.text_or("")
    output_format = quant.output_format.text_or("")
    accum_dtype = quant.accum_dtype.value.value if quant.accum_dtype.present else matrix.dtype_acc.text_or("")
    backing = matrix.backing.value_or(_EMPTY_BACKING)
    p_abi = op.precision_abi.value if op.precision_abi.present else None
    if p_abi is not None:
        dtype_a = _norm_catlass_dtype(p_abi.input_dtype or op.dtype)
        dtype_b = _norm_catlass_dtype(p_abi.weight_dtype or p_abi.input_dtype or op.dtype)
        dtype_c = _norm_catlass_dtype(p_abi.output_dtype or op.dtype)
        dtype_acc = _norm_catlass_dtype(p_abi.accum_dtype or _catlass_accumulation_dtype(dtype_a))
        for field_name, expected, declared in (
            ("dtype_a", dtype_a, (input_dtype, activation_format)),
            ("dtype_b", dtype_b, (weight_dtype, weight_format)),
            ("dtype_c", dtype_c, (matrix.dtype_c.text_or(""), output_format)),
            ("dtype_acc", dtype_acc, (accum_dtype,)),
        ):
            for raw_val in declared:
                if raw_val is not None and str(raw_val).strip() and _norm_catlass_dtype(raw_val) != expected:
                    raise ModelingError(
                        f"rewrite_catlass_precision_abi_conflict:{op.op_id}:{field_name}"
                    )
        scale_fmt = _norm_catlass_dtype(
            p_abi.weight_scale_dtype or quant.weight_scale_format.text_or("")
        )
        mode = matrix.native_matrix_mode.text_or("")
        abi_method_mode = _ABI_METHOD_MX_MODES.get(p_abi.linear_method)
        mx_mode = mode if mode in _MX_MODES else None
        needs_mx = mx_mode is None and (
            abi_method_mode is not None
            or (scale_fmt == "fp8_e8m0" and _is_mx_group_size(op, backing, p_abi))
        )
    else:
        dtype_a = _norm_catlass_dtype(input_dtype or activation_format or op.dtype)
        dtype_b = _norm_catlass_dtype(weight_dtype or weight_format or op.dtype)
        dtype_c = _norm_catlass_dtype(matrix.dtype_c.text_or(output_format or op.dtype))
        dtype_acc = _norm_catlass_dtype(accum_dtype) if accum_dtype else _catlass_accumulation_dtype(dtype_a)
        scale_fmt = _norm_catlass_dtype(quant.weight_scale_format.text_or(""))
        mode = matrix.native_matrix_mode.text_or(op.dtype)
        abi_method_mode = _ABI_METHOD_MX_MODES.get(quant.linear_method.value if quant.linear_method.present else "")
        mx_mode = mode if mode in _MX_MODES else None
        needs_mx = mx_mode is None and (
            abi_method_mode is not None
            or (scale_fmt == "fp8_e8m0" and _is_mx_group_size(op, backing))
        )
    if needs_mx:
        if dtype_a in _FP8_FORMATS and dtype_b in _FP8_FORMATS:
            mx_mode = "mxfp8"
        elif dtype_a in _FP4_FORMATS and dtype_b in _FP4_FORMATS:
            mx_mode = "mxfp4"
        elif dtype_a in (_FP8_FORMATS | {"int8"}) and dtype_b in (_FP4_FORMATS | {"int4"}):
            mx_mode = "a8w4_mx"
        elif abi_method_mode is not None:
            mx_mode = abi_method_mode
    return dtype_a, dtype_b, dtype_c, dtype_acc, mx_mode


def _matrix_problem(op: OpSpec) -> CatlassProblem | None:
    if op.source_boundary == "call":
        return None
    matrix = op.execution.matrix.value_or(_EMPTY_MATRIX)
    backing = matrix.backing.value_or(_EMPTY_BACKING)
    weight_id = _weight_allocation_id(backing)
    b_base_byte = _weight_backing_offset(backing) if weight_id is not None else 0
    b_version = _weight_backing_version(backing) if weight_id is not None else 0
    if matrix.catlass_problem.present:
        declared = matrix.catlass_problem.value
        return CatlassProblem(
            declared.m, declared.n, declared.k,
            dtype_a=declared.dtype_a.value_or("bf16"), dtype_b=declared.dtype_b.value_or("bf16"),
            dtype_c=declared.dtype_c.value_or("bf16"), dtype_acc=declared.dtype_acc.value_or("fp32"),
            groups=declared.groups.value_or(()), a_id=domain_id_text(declared.a_id, "a"),
            b_id=weight_id or domain_id_text(declared.b_id, "b"), c_id=domain_id_text(declared.c_id, "c"),
            has_bias=declared.has_bias.value_or(False), mx_mode=declared.mx_mode,
            indices=declared.indices, physical_m=declared.physical_m, indices_id=domain_id_text(declared.indices_id, "indices"),
            b_base_byte=declared.b_base_byte.value_or(0) or b_base_byte,
            b_version=declared.b_version.value_or(0) or b_version,
        )
    shape = matrix.matrix_shape.value_or(op.local_shape)
    if len(shape) != MATRIX_RANK or min(shape, default=0) <= 0 or op.link_bytes or op.vector_ops:
        return None
    if sum(flops for _, flops in op.matrix_flops or ((op.dtype, op.flops),)) != _PAIR_LEN * prod(shape):
        return None
    groups = op.sharding.group_rows
    if op.family in _GROUPED_FAMILIES and not groups:
        return None
    dtype_a, dtype_b, dtype_c, dtype_acc, mx_mode = _resolve_catlass_precisions(op, matrix)
    p_abi = op.precision_abi.value if op.precision_abi.present else None
    has_weight_scale = bool(
        op.quant.weight_scale_format.text_or("")
        or (p_abi is not None and p_abi.weight_scale_dtype)
    )
    if (dtype_a != dtype_b and not mx_mode) or (has_weight_scale and not mx_mode):
        return None
    m, n, k = shape
    return CatlassProblem(
        m, n, k, dtype_a, dtype_b, dtype_c, dtype_acc,
        groups=groups, a_id=f"{op.op_id}:a", b_id=weight_id or f"{op.op_id}:b",
        c_id=f"{op.op_id}:c", has_bias=_matrix_has_bias(op), mx_mode=Slot.of(mx_mode) if mx_mode is not None else EMPTY_SLOT,
        b_base_byte=b_base_byte, b_version=b_version,
    )


class _CatlassOptions(TypedDict, total=False):
    l1_tiles: Iterable[tuple[int, int, int]]
    l0_tiles: Slot[Iterable[tuple[int, int, int]]]
    stage_options: Slot[Iterable[tuple[int, int, int, int, int]]]
    simt_thread_blocks: Iterable[tuple[int, int, int]]
    swizzle_offsets: Iterable[int]


_EVG_KINDS: tuple[EvgKind, ...] = get_args(EvgKind)


def _catlass_specs(
    op: OpSpec, problem: CatlassProblem, datapath: DatapathCapabilitySpec, aic: int, aiv: int,
    template_id: str | None = None,
) -> tuple[CatlassKernelSpec, ...]:
    matrix = op.execution.matrix.value_or(_EMPTY_MATRIX)
    tiling = matrix.tiling.value_or(_EMPTY_TILING)
    options: _CatlassOptions = {}
    if tiling.l1_tile_shape.present:
        options["l1_tiles"] = (tiling.l1_tile_shape.value,)
    if tiling.l0_tile_shape.present:
        options["l0_tiles"] = Slot.of((tiling.l0_tile_shape.value,))
    if tiling.mutex_stages.present:
        options["stage_options"] = Slot.of((tiling.mutex_stages.value,))
    if tiling.simt_thread_block_dim.present:
        options["simt_thread_blocks"] = (tiling.simt_thread_block_dim.value,)
    if tiling.swizzle_offsets:
        options["swizzle_offsets"] = tiling.swizzle_offsets
    evg_tree = tuple(EvgVisitorNode(
        node.node_id, operator_choice(node.kind, _EVG_KINDS), node.dtype.text_or(problem.dtype_acc),
        node.layout.value_or("RowMajor"), node.inputs, node.aux_tensor_id.map(_domain_id_value), node.scalar_param,
    ) for node in matrix.evg_tree)
    specs = builtin_template_catalog().enumerate(
        "K2", problem, datapath, template_id=Slot.of(template_id) if template_id is not None else EMPTY_SLOT,
        aic_budget=Slot.of(aic), aiv_budget=Slot.of(aiv),
        evg_tree=evg_tree, enable_unit_flag=matrix.enable_unit_flag.value_or(False),
        enable_l1_resident=matrix.l1_resident_slot_match.value_or(False), **options,
    )

    if _catlass_spec_tuple(specs):
        return specs
    raise ModelingError("rewrite_catlass_unexpected_catalog_specs")


def _dsl_template_problem(
    kernel: str,
    leaf: RecurrentKernelSpec | AttentionKernelSpec | SparseIndexerKernelSpec | HyperConnKernelSpec,
    op: OpSpec,
) -> DslProblem:
    match kernel, leaf:
        case _, RecurrentKernelSpec() as recurrent if recurrent.kda.present:
            kda = recurrent.kda.value
            if kernel == FLASH_KDA:
                return FlashKdaProblem(
                    recurrent.lengths, kda.heads, kda.key_heads, has_initial_state=any(recurrent.has_initial_state),
                )
            if kernel == MEGA_KDA and recurrent.lengths and len(set(recurrent.lengths)) == 1:
                tp = op.sharding.tp.value_or(1)
                replay = recurrent.speculative.map(lambda spec: spec.transient_slots_per_req)
                return MegaRecurrentKdaProblem(
                    len(recurrent.lengths), tp, recurrent.lengths[0], kda.heads * tp, kda.heads * kda.dv * tp,
                    replay_capacity=replay,
                )
            if kernel == COMMIT_KDA:
                return CommitRecurrentKdaProblem(recurrent.lengths, kda.heads)
        case _, AttentionKernelSpec() as attention:
            return _attention_dsl_problem(kernel, attention)
        case _, SparseIndexerKernelSpec() as indexer if kernel == QSLI:
            return QsliProblem(
                indexer.query_tokens, indexer.scanned_rows, indexer.topk_items, indexer.s2_splits,
                pa_block_size=indexer.block_size,
            )
        case _, HyperConnKernelSpec() as hyper_conn if kernel == ATTN_RES:
            return AttnResProblem(hyper_conn.tokens, hyper_conn.hidden_size, hyper_conn.dtype)
    raise ModelingError(f"dsl_problem_type_mismatch:{kernel}")


def _attention_dsl_problem(kernel: str, leaf: AttentionKernelSpec) -> DslProblem:
    if kernel == MLA_PROLOG and leaf.prolog.present:
        prolog = leaf.prolog.value
        return MlaPrologProblem(
            leaf.query_tokens, prolog.hidden_size, prolog.q_lora_rank,
            prolog.kv_lora_rank + prolog.qk_rope_head_dim, leaf.num_q_heads,
            prolog.qk_nope_head_dim, prolog.qk_rope_head_dim,
            return_qr=prolog.do_rope, cache_layout=leaf.kv_layout,
            cache_page_size=leaf.paged.value.page_size if leaf.paged.present else MLA_CACHE_PAGE_SIZE,
        )
    if kernel == MQSMLA and leaf.paged.present:
        paged = leaf.paged.value
        return MixedQuantSparseMlaProblem(
            paged.ori_bank_tokens, paged.cmp_bank_tokens, leaf.query_tokens, leaf.num_q_heads,
            leaf.num_kv_heads, leaf.head_dim, paged.kv_splits,
            topk_indices=paged.selection_lists, page_size=paged.page_size, has_sink=paged.has_sinks,
        )
    raise ModelingError(f"dsl_problem_type_mismatch:{kernel}")


def _dsl_declarations(op: OpSpec) -> Iterator[tuple[int, str, DslProblem, tuple[str, ...]]]:
    rewrite = op.execution.rewrite.value_or(_EMPTY_REWRITE)
    for index, variant in enumerate(rewrite.dsl_variants or rewrite.dsl.entries):
        base = rewrite.dsl.value_or(variant)
        problem = variant.problem if variant.problem.present else base.problem
        if not problem.present:
            continue
        identifier = "dsl." + variant.kernel.value.removeprefix("dsl.")
        kernel = "dsl." + identifier.removeprefix("dsl.").partition(".")[0]
        members = tuple(member.value for member in (variant.members or base.members)) or (op.op_id,)
        yield index, identifier, _dsl_template_problem(kernel, problem.value, op), members


def _convex_members(ops: Sequence[OpSpec], ids: tuple[str, ...]) -> tuple[OpSpec, ...]:
    if len(ids) != len(set(ids)) or not ids:
        return ()
    members = set(ids)
    by_id = {op.op_id: op for op in ops}
    ordered = tuple(op for op in ops if op.op_id in members)
    if tuple(op.op_id for op in ordered) != ids or any(
        op.link_bytes or (op.execution.transport.present and op.execution.transport.value.collective.present
                          and op.execution.transport.value.collective.value.collective_barrier.value_or(False))
        for op in ordered
    ):
        return ()
    internal: set[str] = set()
    outside: list[str] = []
    for op in ordered:
        if any(dep in members and dep not in internal for dep in op.deps):
            return ()
        internal.add(op.op_id)
        outside.extend(dep for dep in op.deps if dep not in members)
    seen: set[str] = set()
    while outside:
        dep = outside.pop()
        if dep in members:
            return ()
        if dep in by_id and dep not in seen:
            seen.add(dep)
            outside.extend(by_id[dep].deps)
    return ordered


def _declared_regions(ops: Sequence[OpSpec]) -> Iterator[tuple[str, int, FuseRegionDeclaration]]:
    for op in ops:
        rewrite = op.execution.rewrite.value_or(_EMPTY_REWRITE)
        for index, declaration in enumerate(rewrite.fuse_regions):
            if declaration.numerically_equivalent.value_or(False) and declaration.compiler_options.present:
                yield op.op_id, index, declaration


def _region_edge(edge: RegionEdgeDeclaration) -> EdgeRouteBinding:
    return EdgeRouteBinding(
        edge.src_op.value, edge.producer_version, edge.view_id, edge.dst_op.value,
        edge.iter_kind.value, edge.route_kind.value, edge.src_owner_axis.value, edge.dst_owner_axis.value,
        edge.representation.value, edge.layout.value, edge.ring_depth.value_or(1),
        edge.in_place_mutates.value_or(False),
    )


def _region_obligation(value: RegionTensorObligation) -> TensorRangeObligation:
    return TensorRangeObligation(
        value.die, value.allocation_id.value, value.tensor_version,
        tuple((span.start, span.stop) for span in value.ranges),
        value.initial_residency.value, value.required_final_visibility.value,
        tuple(AddressRun(run.base_byte, run.stride_bytes, run.rows, run.row_bytes) for run in value.address_runs),
    )


def _region_stage(stage: LeafStageSpec) -> Stage:
    if stage.work.fabric_work or stage.hbm_accesses or any(cap.rate_scope != "chip_total" for cap in stage.caps):
        raise ModelingError(f"rewrite_region_stage_requires_bound_service:{stage.stage_id}")
    terms = stage.work
    work: dict[str, float] = defaultdict(float, {
        "cube": terms.total_aic_flops, "vector": terms.total_aiv_ops, "mte1": terms.mte1_bytes,
        "mte2": terms.mte2_aic_bytes + terms.mte2_aiv_bytes, "mte3": terms.mte3_bytes,
        "fixpipe": terms.fixpipe_bytes, "hbm_read": terms.hbm_read_bytes, "hbm_write": terms.hbm_write_bytes,
        "l2": terms.l2_bytes, "link": terms.hccl_bytes, "aicpu": terms.aicpu_ms,
    })
    for term in terms.extended:
        work[term.pipe] += term.amount
    cohort = stage.cohort.value_or(CohortSpec())
    return Stage(
        stage.stage_id, {name: amount for name, amount in work.items() if amount},
        latency=stage.latency_ms, latency_from_first_service=stage.latency_from_first_service,
        caps={cap.pipe_name: cap.max_rate for cap in stage.caps},
        placement={placement.pipe: placement.units for placement in stage.placement},
        acquire=tuple(Allocation(row.name, row.pool, row.size_bytes, row.units) for row in stage.allocations if row.action == "acquire"),
        free=tuple(Allocation(row.name, row.pool, row.size_bytes, row.units) for row in stage.allocations if row.action == "release"),
        deliveries=tuple((term.counter_id, term.amount) for term in stage.deliveries),
        coupled=stage.coupled, priority=stage.priority, keep_empty=stage.keep_empty,
        cohort_size=cohort.cohort_size, cohort_widened=cohort.widened_pipes, cohort_members=dict(cohort.member_units),
    )


_REGION_REDUCTIONS: tuple[AlgorithmKind, ...] = ("resident_1pass", "online_reduce", "chunk_recurrence", "row_split_2pass")
_REGION_DISPATCH: tuple[TileLangDispatchMode, ...] = get_args(TileLangDispatchMode)
_REGION_EPILOGUES: tuple[TileLangCubeEpilogue, ...] = get_args(TileLangCubeEpilogue)


def _region_lowerer(
    declaration: FuseRegionDeclaration, members: Sequence[OpSpec], graph_ops: Sequence[OpSpec],
) -> _CatalogLowerer:
    compiler = declaration.compiler_options.value
    algorithm: str = compiler.reduction_class.text_or("resident_1pass")
    dma = compiler.tilelang_dma_pattern.value_or("rw11")
    dispatch: str = compiler.tilelang_dispatch_mode.text_or("aclgraph")
    epilogue: str = compiler.tilelang_cube_epilogue.value_or("fixpipe")
    if (algorithm not in _REGION_REDUCTIONS
            or dma not in ("rw11", "rw21")
            or dispatch not in _REGION_DISPATCH
            or epilogue not in _REGION_EPILOGUES):
        raise ModelingError(f"rewrite_region_compiler_option_invalid:{declaration.region_id.value}")
    options: _RegionBinding = {
        "dependencies": {op.op_id: op.deps for op in graph_ops},
        "edge_routes": tuple(_region_edge(edge) for edge in declaration.edge_routes),
        "edge_bytes": {item.port.value: int(item.bytes) for item in compiler.edge_bytes},
        "op_stages": {stage.stage_id: _region_stage(stage) for stage in compiler.op_stages},
        "live_in_obligations": tuple(map(_region_obligation, declaration.live_in_obligations)),
        "live_out_obligations": tuple(map(_region_obligation, declaration.live_out_obligations)),
        "backend": declaration.backend.text_or("dsl_mix"),
        "tile_count": compiler.tile_count.value_or(1),
        "reduction_class": operator_choice(algorithm, _REGION_REDUCTIONS),
        "resource_units": {item.resource: item.units for item in compiler.resource_units},
        "l2_reservation_bytes": compiler.l2_reservation_bytes.value_or(0),
        "uses_simt": compiler.uses_simt.value_or(False),
        "tilelang_stages": compiler.tilelang_stages,
        "tilelang_dma_pattern": dma,
        "tilelang_dispatch_mode": operator_choice(dispatch, _REGION_DISPATCH),
        "tilelang_cube_epilogue": operator_choice(epilogue, _REGION_EPILOGUES),
        "tilelang_vector_mode": compiler.tilelang_vector_mode.text_or(""),
        "tilelang_blockscaled": compiler.tilelang_blockscaled.value_or(False),
        "tilelang_hf32": compiler.tilelang_hf32.value_or(False),
        "sku": compiler.sku.value_or(""),
    }
    if compiler.tile_shape.present:
        options["tile_shape"] = TileShape(*compiler.tile_shape.value)

    def lower(
        datapath: DatapathCapabilitySpec, *, region_id: str, context: _RecipeContextLike | None = None,
        **binding: Unpack[_RegionBinding],
    ) -> TemplateLoweringResult:
        merged: _RegionBinding = {**options, **binding}
        if "calibration_source" in merged:
            raise TypeError(
                "mindie_agent.sim.templates.fuse_region.compile_fuse_region() "
                "got multiple values for keyword argument 'calibration_source'"
            )
        merged["calibration_source"] = Slot.of(SEALED_TILELANG_CALIBRATION)
        _, result = builtin_template_catalog().compile_region(
            region_id, tuple(op.op_id for op in members), datapath,
            context=Slot.of(context) if context is not None else EMPTY_SLOT,
            **merged,
        )
        return result

    return lower


def _catlass_spec_params(spec: CatlassKernelSpec) -> dict[str, str | int]:
    params: dict[str, str | int] = {}
    for key, read_field in _CATLASS_FIELDS.items():
        value = read_field(spec)
        params[key] = ",".join(map(str, value)) if isinstance(value, tuple) else value
    return params


def _catalog_lowerer(
    op: OpSpec, members: Sequence[OpSpec], graph_ops: Sequence[OpSpec], datapath: DatapathCapabilitySpec,
    tier: TemplateTier, identifier: str, params: _TemplateParams, limits: tuple[int, int],
) -> _CatalogLowerer:
    if identifier.startswith("dsl."):
        raise ModelingError(f"dsl_reference_lowering_retired:{op.op_id}:{identifier}")
    catalog = builtin_template_catalog()
    options = {param.name: param.value for param in params}
    if len(options) != len(params):
        raise ModelingError(f"rewrite_template_params_invalid:{op.op_id}")
    aic = options.pop("aic_budget", limits[0])
    aiv = options.pop("aiv_budget", limits[1])
    aic_limit, aiv_limit = limits
    if type(aic) is not int or not 0 <= aic <= aic_limit or type(aiv) is not int or not 0 <= aiv <= aiv_limit:
        raise ModelingError(f"rewrite_template_core_budget_invalid:{op.op_id}")
    if tier == "K2":
        problem = _matrix_problem(op)
        if problem is not None and options.keys() <= _CATLASS_FIELDS.keys():
            for spec in _catlass_specs(op, problem, datapath, aic, aiv, identifier):
                spec_params = _catlass_spec_params(spec)
                if all(spec_params[key] == value for key, value in options.items()):
                    def lower_catlass(
                        datapath: DatapathCapabilitySpec, *, die: int, region_id: str,
                        context: _RecipeContextLike | None = None, selected_spec: CatlassKernelSpec = spec,
                    ) -> TemplateLoweringResult:
                        result = catalog.lower(
                            "K2", selected_spec, problem, datapath, die=die, region_id=region_id,
                            context=Slot.of(context) if context is not None else EMPTY_SLOT,
                        )
                        if isinstance(result, TemplateLoweringResult):
                            return result
                        raise ModelingError("rewrite_catlass_unexpected_lowering_result")

                    return lower_catlass
    elif tier == "K3":
        index = options.pop("declaration", None)
        declaring_op = options.pop("declaring_op", None)
        if not options and op.family == "rewrite_fused" and (index is None or type(index) is int):
            ids = tuple(member.op_id for member in members)
            sources = members if (declaring_op is None or any(m.op_id == declaring_op for m in members)) else graph_ops
            matches = [
                entry for source_op, ordinal, entry in _declared_regions(sources)
                if entry.region_id.value == identifier and tuple(member.value for member in entry.op_ids) == ids
                and (declaring_op is None or source_op == declaring_op)
                and (index is None or ordinal == index)
            ]
            if len(matches) == 1:
                return _region_lowerer(matches[0], members, graph_ops)
            if len(matches) > 1:
                raise ModelingError(f"rewrite_template_recipe_unbound:{op.op_id}:{identifier}")
    raise ModelingError(f"rewrite_template_recipe_unbound:{op.op_id}:{identifier}")


@dataclass(frozen=True, slots=True)
class _CatalogReplayProgram:
    """Keep directional row registration intact through static DAG coalescing."""

    program: Program

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        return self.program.start(engine, name, ready, owner=owner)


def bind_catalog_recipe(
    op: OpSpec, members: Sequence[OpSpec], datapath: DatapathCapabilitySpec, *, tier: TemplateTier,
    identifier: str, params: _TemplateParams, limits: tuple[int, int], die: int, replica: int,
    graph_ops: Sequence[OpSpec] | None = None,
) -> tuple[_ReplayRecipe, FusedRegionSummary]:
    """Resolve the edit against its problem and use one specialization for audit and execution."""
    lower = _catalog_lowerer(
        op, members, graph_ops if graph_ops is not None else members,
        datapath, tier, identifier, params, limits,
    )
    result = lower(datapath, die=die, region_id=op.op_id)
    raw = result.summary
    summary = replace(
        raw,
        op_ids=tuple(member.op_id for member in members),
        semantic_work=tuple(
            replace(item, die=die, replica=replica, pp_stage=op.stage)
            for item in raw.semantic_work
        ),
    )
    resources = Counter[str]()
    if not _is_resource_counter(resources):
        raise TypeError("rewrite_catalog_resource_counter_invalid")
    if isinstance(result.program, _ResourceWorkProgram):
        for role, amount in result.program.resource_work:
            if role != "cube":
                resources[_PIPE_ROLE_MAP.get(role, role)] += amount
    else:
        for stage in _stage_program(result.program):
            for role, amount in stage.work.items():
                if role != "cube":
                    resources[_PIPE_ROLE_MAP.get(role, role)] += amount
    work = Work(dict(summary.issued_cube_flops_by_dtype), resources)

    def program(context: _RecipeContextLike) -> Program:
        dp = context.template_datapath or datapath
        if isinstance(result.program, _ContextProgram):
            bound = result.program.with_context(dp, context)
        else:
            bound = lower(dp, context=context, die=die, region_id=op.op_id).program
        if isinstance(bound, (_PeriodicCatlassProgram, _StreamingCatlassProgram)):
            return _CatalogReplayProgram(bound) if bound.hbm_bus.present else bound
        return _CatalogReplayProgram(bound) if isinstance(bound, _HbmProgram) and bound.hbm_bus is not None else bound

    return PlannedRecipe(lambda _op, _geometry: OperatorPlan(work, program)), summary



def replay_catalog_binding(
    scenario: ResolvedScenario, entry: RankOps, op: OpSpec, binding: TemplateBinding | None,
    applied: AppliedPlan | None, stream: StreamPlan | None,
) -> tuple[_ReplayRecipe, FusedRegionSummary] | None:
    members: tuple[OpSpec, ...]
    if binding and binding.tier in {"K2", "K3"} and binding.template_id.startswith(("catlass.", "dsl.")):
        tier, identifier, params = binding.tier, binding.template_id, binding.params
        members = (op,)
    elif op.family == "rewrite_fused" and op.execution.rewrite.value_or(_EMPTY_REWRITE).fusion_tier.text_or("") == "K3_dsl_pipeline":
        if applied is None:
            raise AttributeError("'NoneType' object has no attribute 'plan'")
        edit = next(edit for edit in applied.plan.edits if op.op_id == f"rewrite:{edit.edit_id}")
        operation = edit.operation
        if (
            not isinstance(operation, FuseRegion)
            or len(operation.kernel_boundaries) != 1
            or any(ref.kind != "atom" for ref in operation.members)
        ):
            return None
        ids = {ref.id for ref in operation.members}
        members = tuple(member for member in entry.ops if member.op_id in ids)
        boundary, = operation.kernel_boundaries
        tier, identifier, params = "K3", boundary.abi_id, boundary.params
        if not identifier.startswith("dsl.") and not any(
            decl.region_id.value == identifier for _, _, decl in _declared_regions(entry.ops)
        ):
            return None
    else:
        return None
    path = _scenario_path(scenario, entry.replica, op.stage)
    limits = path.aic_count, path.aiv_count
    if stream is not None:
        assignments = dict(stream.assignments)
        owners = bind_stream_owners(stream, path)[assignments.get(op.op_id, MAIN_STREAM)]
        limits = owners.aic_limit, owners.aiv_limit
    recipe, summary = bind_catalog_recipe(
        op, members, path, tier=tier, identifier=identifier, params=params, limits=limits,
        die=_scenario_die(scenario, entry.replica, op.stage).rank, replica=entry.replica, graph_ops=entry.ops,
    )
    if binding and op.family == "rewrite_fused":
        if applied is None:
            raise AttributeError("'NoneType' object has no attribute 'absorbed_atoms'")
        summary = replace(summary, op_ids=applied.absorbed_by_region()[op.op_id])
    return recipe, summary


_MAX_CATALOG_MEMO_ENTRIES = 128
def _norm_catalog_op(op: OpSpec) -> str:
    return canonical_sha256(op.semantic_projection())


def _can_retag_problem_ids(problem: CatlassProblem) -> bool:
    raw = (problem.a_id, problem.b_id, problem.c_id, problem.indices_id)
    distinct = tuple(x for x in raw if x)
    if len(set(distinct)) != len(distinct):
        return False
    return not any(x != y and y.startswith(x + ":") for x in distinct for y in distinct)


def _alloc_id_replacements(old_problem: CatlassProblem | None, new_problem: CatlassProblem | None) -> tuple[tuple[str, str], ...]:
    if old_problem is None or new_problem is None:
        return ()
    pairs = (
        (old_problem.a_id, new_problem.a_id),
        (old_problem.b_id, new_problem.b_id),
        (old_problem.c_id, new_problem.c_id),
        (old_problem.indices_id, new_problem.indices_id),
    )
    return tuple((src, dst) for src, dst in pairs if src and dst and src != dst)


def _remap_alloc_id(value: str, replacements: tuple[tuple[str, str], ...]) -> str:
    for src, dst in replacements:
        if value == src:
            return dst
        if value.startswith(src + ":"):
            return dst + value[len(src):]
    return value


@overload
def _retag_access_record(rec: _AccessRecordT, target_die: int, replacements: _AllocReplacements) -> _AccessRecordT: ...


@overload
def _retag_access_record(rec: None, target_die: int, replacements: _AllocReplacements) -> None: ...


def _retag_access_record(
    rec: _AccessRecordT | None, target_die: int, replacements: _AllocReplacements,
) -> _AccessRecordT | None:
    if rec is None:
        return None
    pat = rec.pattern
    new_tensor = _remap_alloc_id(pat.tensor_id, replacements) if replacements else pat.tensor_id
    reuse = pat.reuse_key
    if reuse.present:
        rkey = reuse.value
        rk_backing = _remap_alloc_id(rkey.backing_allocation, replacements) if replacements else rkey.backing_allocation
        rk_stream = (
            _remap_alloc_id(rkey.reuse_stream, replacements)
            if (replacements and rkey.reuse_stream)
            else rkey.reuse_stream
        )
        reuse = Slot.of(replace(rkey, die=target_die, backing_allocation=rk_backing, reuse_stream=rk_stream))
    return replace(rec, pattern=replace(pat, die=target_die, tensor_id=new_tensor, reuse_key=reuse))


def _retag_summary_for_site(
    raw_summary: FusedRegionSummary,
    op_ids: tuple[str, ...],
    *,
    die: int,
    replica: int,
    stage: int,
    op_id: str,
    alloc_replacements: tuple[tuple[str, str], ...] = (),
) -> FusedRegionSummary:
    """Stamp exact per-site ``(die, replica, pp_stage, region_id, alloc_ids)`` on a pure summary."""
    old_rid = raw_summary.region_id
    old_prefix = f"{old_rid}:"
    new_prefix = f"{op_id}:"

    def _retag_work(item: SemanticWorkItem) -> SemanticWorkItem:
        wid = item.work_id
        if old_rid != op_id and wid.startswith(old_prefix):
            wid = new_prefix + wid[len(old_prefix):]
        return replace(item, work_id=wid, die=die, replica=replica, pp_stage=stage)

    def _retag_obligations(items: tuple[TensorRangeObligation, ...]) -> tuple[TensorRangeObligation, ...]:
        if alloc_replacements:
            return tuple(
                replace(item, die=die, allocation_id=_remap_alloc_id(item.allocation_id, alloc_replacements))
                for item in items
            )
        return tuple(replace(item, die=die) for item in items)

    return replace(
        raw_summary.with_obligations(
            _retag_obligations(raw_summary.read_obligations),
            _retag_obligations(raw_summary.write_obligations),
        ),
        region_id=op_id,
        op_ids=op_ids,
        semantic_work=tuple(_retag_work(item) for item in raw_summary.semantic_work),
    )


def _retag_catalog_program_for_site(
    program: _PeriodicCatlassProgram | _StreamingCatlassProgram,
    target_die: int,
    raw_summary_for_site: FusedRegionSummary,
    *,
    new_problem: CatlassProblem | None = None,
    alloc_replacements: tuple[tuple[str, str], ...] = (),
) -> _PeriodicCatlassProgram | _StreamingCatlassProgram | None:
    """Clone a pure lowered ``with_context`` catalog program onto ``(target_die, new_problem)``."""
    same_rid = program.summary.region_id == raw_summary_for_site.region_id
    if program.die == target_die and not alloc_replacements and same_rid:
        return program
    if program.context.present or any(
        state.present for state in (program.hbm_bus, program.initial_state, program.live_state)
    ):
        return None
    eff_problem = new_problem if new_problem is not None else program.problem
    if isinstance(program, _PeriodicCatlassProgram):
        retagged_waves = tuple(
            tuple(
                replace(
                    cohort,
                    phases=tuple(
                        replace(
                            phase,
                            panels=tuple(
                                replace(
                                    panel,
                                    gm_a=_retag_access_record(panel.gm_a, target_die, alloc_replacements),
                                    scale_a=Slot.of(_retag_access_record(panel.scale_a.value, target_die, alloc_replacements)) if panel.scale_a.present else EMPTY_SLOT,
                                    gm_b=_retag_access_record(panel.gm_b, target_die, alloc_replacements),
                                    scale_b=Slot.of(_retag_access_record(panel.scale_b.value, target_die, alloc_replacements)) if panel.scale_b.present else EMPTY_SLOT,
                                )
                                for panel in phase.panels
                            ),
                        )
                        for phase in cohort.phases
                    ),
                    drain=_retag_access_record(cohort.drain, target_die, alloc_replacements),
                )
                for cohort in wave_cohorts
            )
            for wave_cohorts in program.waves
        )
        return replace(
            program, die=target_die, problem=eff_problem,
            waves=retagged_waves, summary=raw_summary_for_site,
        )
    return replace(program, die=target_die, problem=eff_problem, summary=raw_summary_for_site)


def _resolve_catalog_request(
    op: OpSpec, template: TemplateBinding | None, applied: AppliedPlan, atomic_entry: RankOps,
) -> tuple[TemplateTier, str, _TemplateParams, tuple[OpSpec, ...], bool] | None:
    if template and template.tier in {"K2", "K3"} and template.template_id.startswith(("catlass.", "dsl.")):
        return template.tier, template.template_id, template.params, (op,), False
    if op.family == "rewrite_fused" and op.execution.rewrite.value_or(_EMPTY_REWRITE).fusion_tier.text_or("") == "K3_dsl_pipeline":
        edit = next(edit for edit in applied.plan.edits if op.op_id == f"rewrite:{edit.edit_id}")
        operation = edit.operation
        if (
            not isinstance(operation, FuseRegion)
            or len(operation.kernel_boundaries) != 1
            or any(ref.kind != "atom" for ref in operation.members)
        ):
            return None
        ids = {ref.id for ref in operation.members}
        members = tuple(member for member in atomic_entry.ops if member.op_id in ids)
        boundary, = operation.kernel_boundaries
        identifier = boundary.abi_id
        if identifier.startswith("dsl."):
            return "K3", identifier, boundary.params, members, False
        if any(decl.region_id.value == identifier for _, _, decl in _declared_regions(atomic_entry.ops)):
            return "K3", identifier, boundary.params, members, True
    return None


def _memoized_catalog_lowering(
    scenario: ResolvedScenario,
    atomic_entry: RankOps,
    op: OpSpec,
    template: TemplateBinding | None,
    applied: AppliedPlan,
    stream: StreamPlan | None,
    catalog_memo: _CatalogMemo,
    *,
    need_program: bool,
) -> _ExplicitLowering | _MemoizedLowering | None:
    """Resolve one K2/K3 site via cross-layer/cross-replica memo with exact per-site retagging."""
    req = _resolve_catalog_request(op, template, applied, atomic_entry)
    if req is None:
        return None
    tier, tpl_id, params, members, is_explicit_region = req
    if is_explicit_region:
        bound = replay_catalog_binding(scenario, atomic_entry, op, template, applied, stream)
        if bound is None:
            return None
        recipe, summary = bound
        return ("explicit", recipe, summary, None, (0, 0), 0, _unused_lowering, None)
    path = _scenario_path(scenario, atomic_entry.replica, op.stage)
    limits = (path.aic_count, path.aiv_count)
    if stream is not None:
        assignments = dict(stream.assignments)
        owners = bind_stream_owners(stream, path)[assignments.get(op.op_id, MAIN_STREAM)]
        limits = (owners.aic_limit, owners.aiv_limit)
    die = _scenario_die(scenario, atomic_entry.replica, op.stage).rank

    problem = _matrix_problem(op) if (tier == "K2" and tpl_id.startswith("catlass.")) else None
    if problem is not None and _can_retag_problem_ids(problem):
        matrix = op.execution.matrix.value_or(_EMPTY_MATRIX)
        catlass_opts = canonical_recipe_content((matrix.tiling, matrix.evg_tree, matrix.enable_unit_flag,
                                           matrix.l1_resident_slot_match))
        norm_problem = replace(problem, a_id="__a__", b_id="__b__", c_id="__c__", indices_id="__idx__")
        memo_key: tuple[_MemoValue, ...] = (
            "K2_norm", tpl_id, canonical_recipe_content(params), canonical_recipe_content(norm_problem),
            catlass_opts, canonical_recipe_content(replace(path, ub_peer_edges=())), limits,
        )
    else:
        problem = None
        memo_key = (
            tier, tpl_id, canonical_recipe_content(params),
            _norm_catalog_op(op),
            tuple(_norm_catalog_op(member) for member in members),
            canonical_recipe_content(replace(path, ub_peer_edges=())), limits,
        )
    cached = catalog_memo.get(memo_key)
    if cached is None:
        lower = _catalog_lowerer(op, members, atomic_entry.ops, path, tier, tpl_id, params, limits)
        result = lower(path, die=die, region_id=op.op_id)
        if len(catalog_memo) >= _MAX_CATALOG_MEMO_ENTRIES:
            catalog_memo.pop(next(iter(catalog_memo)))
        catalog_memo[memo_key] = (lower, result, problem, op.op_id, die)
        src_problem, src_op_id, src_die = problem, op.op_id, die
        site_prog = result.program if need_program else None
    else:
        lower, result, src_problem, src_op_id, src_die = cached
        site_prog = None
    alloc_repls = _alloc_id_replacements(src_problem, problem) if (src_problem is not None and problem is not None) else ()
    if need_program and site_prog is None:
        if isinstance(result.program, (_PeriodicCatlassProgram, _StreamingCatlassProgram)):
            raw_for_site = _retag_summary_for_site(
                result.summary, (op.op_id,),
                die=die, replica=0, stage=0, op_id=op.op_id,
                alloc_replacements=alloc_repls,
            )
            site_prog = _retag_catalog_program_for_site(
                result.program, die, raw_for_site, new_problem=problem, alloc_replacements=alloc_repls,
            )
            if site_prog is None:
                local_lower = (
                    lower if not alloc_repls
                    else _catalog_lowerer(op, members, atomic_entry.ops, path, tier, tpl_id, params, limits)
                )
                site_prog = local_lower(path, die=die, region_id=op.op_id).program
        elif not alloc_repls and src_op_id == op.op_id and src_die == die:
            site_prog = result.program
        else:
            # Programs without ``with_context`` are lowered lazily per executing site
            # via ``site.lower(dp, context=context, die=site.die, region_id=site.op_id)``.
            site_prog = None
    op_ids = (
        applied.absorbed_by_region()[op.op_id]
        if (template and op.family == "rewrite_fused")
        else tuple(member.op_id for member in members)
    )
    summary = _retag_summary_for_site(
        result.summary, op_ids, die=die, replica=atomic_entry.replica, stage=op.stage,
        op_id=op.op_id, alloc_replacements=alloc_repls,
    )
    site_lower = (
        lower if (not alloc_repls and src_op_id == op.op_id)
        else _catalog_lowerer(op, members, atomic_entry.ops, path, tier, tpl_id, params, limits)
    )
    return ("memo", site_prog, summary, path, limits, die, site_lower, result)


def bind_memoized_catalog_recipe(
    scenario: ResolvedScenario, atomic_entry: RankOps, op: OpSpec, template: TemplateBinding | None,
    applied: AppliedPlan, stream: StreamPlan | None, catalog_memo: _CatalogMemo,
) -> tuple[_ReplayRecipe, FusedRegionSummary] | None:
    """Bind one K2/K3 template op via memoized catalog lowering."""
    resolved = _memoized_catalog_lowering(
        scenario, atomic_entry, op, template, applied, stream, catalog_memo, need_program=True,
    )
    if resolved is None:
        return None
    if resolved[0] == "explicit":
        return resolved[1], resolved[2]
    _, site_prog, summary, path, _limits, die, site_lower, result = resolved
    resources: dict[str, float] = defaultdict(float)
    pairs = (
        result.program.resource_work
        if isinstance(result.program, _ResourceWorkProgram)
        else ((role, amount) for stage in _stage_program(result.program) for role, amount in stage.work.items())
    )
    for role, amount in pairs:
        if role != "cube":
            resources[_PIPE_ROLE_MAP.get(role, role)] += amount
    work = Work(dict(summary.issued_cube_flops_by_dtype), resources)

    def program(context: _RecipeContextLike) -> Program:
        dp = context.template_datapath or path
        bound: Program = (
            site_prog.with_context(dp, context)
            if isinstance(site_prog, _ContextProgram)
            else site_lower(dp, context=context, die=die, region_id=op.op_id).program
        )
        if isinstance(bound, (_PeriodicCatlassProgram, _StreamingCatlassProgram)):
            return _CatalogReplayProgram(bound) if bound.hbm_bus.present else bound
        return _CatalogReplayProgram(bound) if isinstance(bound, _HbmProgram) and bound.hbm_bus is not None else bound

    return PlannedRecipe(lambda _op, _geom: OperatorPlan(work, program)), summary


@_register_resolver
def _catalog_summary_resolver() -> _SummaryResolver:
    """Create a summary resolver with a fresh memo for each binding check."""
    memo: _CatalogMemo = {}

    def resolve(
        scenario: ResolvedScenario, atomic_entry: RankOps, op: OpSpec, template: TemplateBinding | None,
        applied: AppliedPlan, stream: StreamPlan | None,
    ) -> FusedRegionSummary | None:
        resolved = _memoized_catalog_lowering(
            scenario, atomic_entry, op, template, applied, stream, memo, need_program=False,
        )
        return None if resolved is None else resolved[2]

    return resolve
