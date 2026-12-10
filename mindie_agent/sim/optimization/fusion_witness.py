# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Forward executable fusion witness generation and discrete hardware legality gates.

[Role] Generate and verify executable fusion witnesses directly from single-source
  ``ResolvedScenario`` contracts, ``ResolvedLayerGeometry``, ``SemanticRegion``
  boundaries, 1:1 ``OpSpec``s, and canonical K2 CATLASS / K3 TileLang/DSL problem
  builders over dependency edges and declared kernel alternatives.
[Invariants] Strictly one-way firewall (AG020-B/C): zero imports of
  ``backends.abi_registry`` or ``rewrite.algebra``, zero ``.recipe`` substring
  matching, and zero silent UB/SRAM clamping (``ub_peak > ub_wall`` fails closed
  with ``ub_capacity_overflow``). Pure hardware physical feasibility checks
  delegate to L3 operators (``mc2/megamoe.py``, ``paged_mla/paged_mla.py``,
  ``linear_attention/common.py``); CANN software ABI alignment stays in L1
  ``backends/abi_registry.py``. Identity shipping plan is always seeded
  (``U_fused <= U_cur <= T_sim``).
[Timeouts & Locks] Finite deterministic enumeration and bounded oracle replay; no
  module locks, device contexts, or external I/O.
[Side-Effect Policy] Pure read-only analysis returning frozen witness records.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import prod
from re import error as RegexError
from re import fullmatch
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, TypeVar, runtime_checkable

from mindie_agent.contracts.reconciliation import SuperKernelAdmissionEvidence
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import ValidatedDomainId, canonical_sha256, parse_dtype_code
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalNodeKey, SuperKernelRegionSpec
from mindie_agent.sim.ir.op_semantics import LinearSemantics, RecurrentSemantics, VectorSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import (
    GroupedGemmTailSplitLegality as GroupedGemmTailSplitLegality,
)
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import (
    check_grouped_gemm_tail_split_legality as check_grouped_gemm_tail_split_legality,
)
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    DEFAULT_KEY_TILE as LINEAR_DEFAULT_KEY_TILE,
)
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    DEFAULT_VALUE_TILE as LINEAR_DEFAULT_VALUE_TILE,
)
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    DIAG_BLOCK_WIDTH as LINEAR_DIAG_BLOCK_WIDTH,
)
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    FP32_BYTES as LINEAR_FP32_BYTES,
)
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    GDN_CHUNK64_TOKENS,
    RECOVER_SSM_FAMILIES,
    LinearAttentionContract,
    WyChunkWork,
    analyze_state_residency,
    build_recover_ssm_commit,
    build_recover_ssm_verify,
    check_linear_attn_physical_feasibility,
    compute_wy_chunk_work,
)
from mindie_agent.sim.prediction.operators.linear_attention.leaf import (
    SYNC_SCRATCH_BYTES as LINEAR_SYNC_SCRATCH_BYTES,
)
from mindie_agent.sim.prediction.operators.mc2.leaf import check_megamoe_physical_feasibility
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import (
    PagedMlaSyncContract,
    check_flash_mla_physical_feasibility,
    resolve_paged_mla_native_abi,
    resolve_paged_mla_sync_contract,
)
from mindie_agent.sim.prediction.runtime.exposed_observer import (
    ObservedInterval,
    attribute_stream0_intervals,
)
from mindie_agent.sim.prediction.runtime.stage import Stage
from mindie_agent.sim.prediction.runtime.tile_solver import (
    LiveBufferSpec,
    TileInfeasibleError,
    TileShape,
)
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.primitives.tilelang import try_load_tilelang_calibration
from mindie_agent.sim.rewrite.apply import (
    AppliedPlan,
    ResolvedScenario,
    has_illegal_cross_precision_merge,
)
from mindie_agent.sim.rewrite.catalog_replay import (
    _EMPTY_BACKING,
    _EMPTY_MATRIX,
    _catlass_spec_params,
    _catlass_specs,
    _convex_members,
    _dsl_declarations,
    _matrix_has_bias,
    _resolve_catlass_precisions,
    _weight_allocation_id,
    _weight_backing_offset,
    _weight_backing_version,
    streamk_crossing_partials,
)
from mindie_agent.sim.rewrite.schema import (
    CollectiveTransform,
    Edit,
    FuseRegion,
    HoistOrDeduplicate,
    KernelBoundary,
    OpRef,
    PipelineTiles,
    PortRef,
    RewriteOp,
    RewritePlan,
    SelectTemplate,
    StreamSchedule,
    TemplateParameter,
    WeightPrefetch,
    plan_sha256,
)
from mindie_agent.sim.rewrite.template_calibration import SEALED_TILELANG_CALIBRATION
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.hardware import PhysicalRankMap
from mindie_agent.sim.schema.json_wire import WireEncoder
from mindie_agent.sim.schema.memory import ResidentGrantEntry, ResidentMemoryReceipt
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import OpSpec, control_dependency_names
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.physical_mechanisms import MAIN_STREAM
from mindie_agent.sim.schema.scenario import (
    ResolvedLayerGeometry,
    resolve_layer_geometry,
)
from mindie_agent.sim.schema.step import (
    OperatorSequenceRow,
    OpOccurrence,
    RankOps,
    StepEvaluation,
    StepRequest,
)
from mindie_agent.sim.schema.subgraphs import SemanticRegion
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.templates.catlass_catalog import (
    CatlassProblem,
    build_catlass_problem_from_op,
    packed_bytes,
)
from mindie_agent.sim.templates.contracts import (
    KDA_HEAD_DIM,
    CatlassKernelSpec,
    DslKernelSpec,
    EdgeRouteBinding,
    FusedRegionSummary,
    FuseRegionSpec,
    MatrixEngine,
    MegaKernelFeasibilityProof,
    SemanticWorkItem,
    TemplateLoweringResult,
    TensorRangeObligation,
    ceil_div,
)
from mindie_agent.sim.templates.dsl_catalog import (
    COMMIT_KDA,
    FLASH_KDA,
    KDA_AIC_CORE_LIMIT,
    KDA_CHUNK,
    MEGA_AIC_QUOTAS,
    MEGA_KDA,
    MQSMLA,
    QSLI,
    QSLI_MAX_CUBE_WORKERS,
    CommitRecurrentKdaProblem,
    DslProblem,
    FlashKdaProblem,
    MegaRecurrentKdaProblem,
)
from mindie_agent.sim.templates.fuse_region import compile_fuse_region
from mindie_agent.sim.templates.registry import builtin_template_catalog
from mindie_agent.sim.templates.tile_geometry import validate_live_buffer_owners

from .abi_attribution import norm_quant_abi_symbol
from .dual_bound import NS_PER_MS

Memory = CanonicalOriginSpine.Memory
build_semantic_regions = CanonicalOriginSpine.build_semantic_regions

if TYPE_CHECKING:
    from mindie_agent.sim.rewrite.oracle import EvalBudget, FullPlanEvaluation, ScenarioDossier

PREVIOUS_EDIT_REF = "__prev_edit__"
_SCALAR_TILE_SHAPE = TileShape(1, 1, 1)
_GEMM_SHAPE_RANK = 3
_FP32_UPCAST_BYTES = 4
_DEFAULT_ALIGNMENT_BYTES = 32
_DOUBLE_BUFFER_RING_DEPTH = 2
_SINGLE_BUFFER_RING_DEPTH = 1
_MAX_CATLASS_TEMPLATES_PER_SITE = 4
_STREAMK_MAX_WAVES = 4
_REQUIRED_VERIFICATION_GATES = 5
_MAIN_STREAM_INDEX = 0
_AUX_STREAM_INDEX = 1
_COMM_STREAM_INDEX = 2
_UB_OVERFLOW_REJECT_REASON = "ub_capacity_overflow"

_ATTN_REGION_KINDS = frozenset({"softmax_attention", "latent_attention"})
_LINEAR_ATTN_REGION_KINDS = frozenset({"linear_attention", "speculative_control"})
_LINEAR_ATTN_DSL_KERNELS = frozenset({FLASH_KDA, MEGA_KDA, COMMIT_KDA})
_GDN_CHUNK32_FUSED_ABI = "gdn_chunk32"
_CATLASS_TEMPLATE_PRIORITY: tuple[str, ...] = (
    "catlass.grouped_mx_swiglu_mx_quant",
    "catlass.grouped_slice_m",
    "catlass.mx_matmul",
    "catlass.basic_pingpong",
    "catlass.swizzle",
    "catlass.mutex_block_mmad",
    "catlass.streamk",
    "catlass.multi_core_splitk",
)
_CATLASS_TEMPLATE_RANK: Mapping[str, int] = MappingProxyType({tid: idx for idx, tid in enumerate(_CATLASS_TEMPLATE_PRIORITY)})

_NORM_FAMILIES = frozenset({"rmsnorm", "layernorm", "rmsnorm_quant", "add_rmsnorm_quant", "add_rmsnorm"})
_QUANT_FAMILIES = frozenset({"quantize", "rmsnorm_quant", "add_rmsnorm_quant"})
_RESIDUAL_FAMILIES = frozenset({"add", "residual", "residual_add", "elementwise"})
_NON_FUSABLE_VECTOR_FAMILIES = frozenset({"barrier", "copy", "pad", "event", "sync", "control"})
_NON_DATA_PRODUCER_FAMILIES = frozenset({
    "barrier", "event", "sync", "control", "acceptance",
    "eager_split_barrier", "d2h_sync", "host_d2h_sync",
})
_FUSE_REGION_ROUTE_AXES = MappingProxyType({"l0c": "aic", "l1": "aic", "ub": "aiv"})

@dataclass(frozen=True, slots=True)
class FlashMlaScoreSlotCheck:
    """Hardware sync legality record grounded in L3 ``paged_mla.py`` (``score_release0``)."""

    is_flash: bool
    score_slots: int
    release_stages: tuple[str, ...]
    passed: bool
    reason: str

    @classmethod
    def evaluate(
        cls,
        *,
        is_flash: bool,
        score_slots: int,
        release_stages: tuple[str, ...],
        required_ub_bytes: int = 0,
        available_ub_bytes: int = 0,
    ) -> FlashMlaScoreSlotCheck:
        passed, reason = validate_flash_mla_score_slot_sync(
            is_flash=is_flash,
            score_slots=score_slots,
            release_stages=release_stages,
            required_ub_bytes=required_ub_bytes,
            available_ub_bytes=available_ub_bytes,
        )
        normalized = tuple(str(stage).strip() for stage in release_stages if str(stage).strip())
        return cls(
            is_flash=bool(is_flash),
            score_slots=int(score_slots),
            release_stages=normalized,
            passed=passed,
            reason=reason,
        )


@dataclass(frozen=True, slots=True)
class LinearAttnWyStateCheck:
    """Legality result for GDN/KDA WY ``q(q-1)/2`` transform, FP32 UB state residency, and RecoverSSM."""

    operation: str
    chunk_tokens: int
    strict_lower_pairs: int
    wy_transform_flops: int
    wy_vector_ops: int
    state_dtype: str
    owner_ub_bytes: int
    ub_wall_bytes: int
    is_recover_ssm: bool
    rollback_depth: int
    snapshot_ring_bytes: int
    passed: bool
    reason: str
    detail: str


@dataclass(frozen=True, slots=True)
class _WitnessCompileMemo:
    """Invocation-scoped memo table for repeated witness compilations across identical layer archetypes."""

    vector_ub: dict[
        tuple[Hashable, ...],
        tuple[FuseRegionSpec | None, tuple[int, ...], int, WitnessRejection | None],
    ] = field(default_factory=dict)
    catlass_top: dict[tuple[Hashable, ...], tuple[tuple[CatlassKernelSpec, int | None], ...]] = field(default_factory=dict)
    dsl_specs: dict[tuple[Hashable, ...], tuple[tuple[DslKernelSpec, ...], tuple[str, str] | None]] = field(default_factory=dict)
    dp_keys: dict[int, tuple[DatapathCapabilitySpec, str]] = field(default_factory=dict)

    def datapath_key(self, dp: DatapathCapabilitySpec) -> str:
        """Reuse the canonical datapath digest while this memo holds the object."""
        entry = self.dp_keys.get(id(dp))
        if entry is not None and entry[0] is dp:
            return entry[1]
        key = canonical_sha256(dp)
        self.dp_keys[id(dp)] = (dp, key)
        return key


@dataclass(frozen=True, slots=True)
class _WitnessScenarioContext:
    """Single-source typed scenario bindings derived directly from ``ResolvedScenario``."""

    model: ModelSpec | None = None
    parallel: ParallelSpec | None = None
    ops_by_replica: Mapping[int, Mapping[str, OpSpec]] = field(default_factory=dict)
    active_replica: int = 0
    explicit_replica: int | None = None
    placement: PhysicalRankMap | None = None
    placed_datapaths: Mapping[tuple[int, int], DatapathCapabilitySpec] = field(default_factory=dict)
    layer_geometries: Mapping[int, ResolvedLayerGeometry] = field(default_factory=dict)
    compile_memo: _WitnessCompileMemo | None = None

    def geometry_for(self, layer_idx: int) -> ResolvedLayerGeometry | None:
        if layer_idx in self.layer_geometries:
            return self.layer_geometries[layer_idx]
        if self.model is not None and self.parallel is not None and layer_idx >= 0:
            return resolve_layer_geometry(self.model, self.parallel, layer_idx)
        return None


@dataclass(frozen=True, slots=True)
class WitnessRejection:
    """Structured rejection reason from forward generation or hardware legality gates."""

    candidate_id: str
    family: str
    reason: str
    detail: str = ""
    region_ids: tuple[str, ...] = ()

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "candidate_id": encode(self.candidate_id),
            "family": encode(self.family),
            "reason": encode(self.reason),
            "detail": encode(self.detail),
            "region_ids": encode(self.region_ids),
        }


@dataclass(frozen=True, slots=True)
class WitnessProvenance:
    name: str
    value: str


@dataclass(frozen=True, slots=True)
class WitnessCandidate:
    """One forward-generated executable fusion or kernel-template witness candidate."""

    candidate_id: str
    family: str
    region_ids: tuple[str, ...]
    operations: tuple[RewriteOp, ...]
    plan: RewritePlan | None = None
    catlass_spec: CatlassKernelSpec | None = None
    dsl_spec: DslKernelSpec | None = None
    fuse_spec: FuseRegionSpec | None = None
    streamk_partials: int | None = None
    ub_peak_bytes: int = 0
    ub_wall_bytes: int = 0
    extra_hbm_workspace_bytes: int = 0
    placed_hbm_workspaces: tuple[ResidentGrantEntry, ...] = ()
    provenance: tuple[WitnessProvenance, ...] = ()


@dataclass(frozen=True, slots=True)
class WitnessExposure:
    op_id: str
    exposed_ns: int


@dataclass(frozen=True, slots=True)
class ForwardWitnessResult:
    """Verified forward witness evaluation outcome from ``Engine`` + ``ExposedObserver``."""

    best_plan: RewritePlan
    best_eval: FullPlanEvaluation
    best_wall_ns: int
    identity_wall_ns: int
    winning_candidate: WitnessCandidate | None
    memory_receipt: ResidentMemoryReceipt
    exposed_intervals: tuple[WitnessExposure, ...]
    catlass_specs: tuple[CatlassKernelSpec, ...] = ()
    dsl_specs: tuple[DslKernelSpec, ...] = ()
    fuse_specs: tuple[FuseRegionSpec, ...] = ()
    evaluated_count: int = 0
    accepted_candidates: tuple[WitnessCandidate, ...] = ()
    rejections: tuple[WitnessRejection, ...] = ()


def _error_code_and_detail(exc: Exception) -> tuple[str, str]:
    text = str(exc).strip()
    if not text:
        return type(exc).__name__, ""
    code, _, detail = text.partition(":")
    return code or type(exc).__name__, detail


def _op_is_matrix(op: OpSpec) -> bool:
    return float(op.flops or 0.0) > 0.0 or any(float(fl or 0.0) > 0.0 for _, fl in (op.matrix_flops or ()))


def _op_execution_domain(op: OpSpec) -> tuple[int, str, str]:
    return int(op.stage), str(op.phase), str(op.stream or MAIN_STREAM)


def _bind_witness_operation(
    operation: RewriteOp, prev_edit_id: str | None, *, substitute: bool = True,
) -> tuple[RewriteOp, tuple[str, ...]]:
    deps: list[str] = []

    def ref(value: OpRef) -> OpRef:
        if value.kind == "result_of":
            if substitute and value.id == PREVIOUS_EDIT_REF:
                if prev_edit_id is None:
                    raise ModelingError("witness_prev_edit_ref_without_predecessor")
                value = replace(value, id=prev_edit_id)
            deps.append(value.id)
        return value

    def port(value: PortRef) -> PortRef:
        return replace(value, op=ref(value.op))

    def targeted(value: CollectiveTransform | PipelineTiles | SelectTemplate) -> RewriteOp:
        return replace(value, target=ref(value.target))

    match operation:
        case FuseRegion():
            operation = replace(
                operation, members=tuple(map(ref, operation.members)),
                preserve_ports=tuple(map(port, operation.preserve_ports)),
                kernel_boundaries=tuple(replace(k, members=tuple(map(ref, k.members))) for k in operation.kernel_boundaries),
            )
        case StreamSchedule():
            operation = replace(operation, assignments=tuple((ref(source), lane) for source, lane in operation.assignments))
        case WeightPrefetch():
            operation = replace(operation, target_port=port(operation.target_port), window_anchor=port(operation.window_anchor))
        case HoistOrDeduplicate():
            operation = replace(operation, targets=tuple(map(ref, operation.targets)))
        case CollectiveTransform() | PipelineTiles() | SelectTemplate():
            operation = targeted(operation)
    return operation, tuple(dict.fromkeys(deps, True))


def append_witness_operations(
    plan: RewritePlan,
    stage: str,
    operations: Sequence[RewriteOp],
) -> RewritePlan:
    """Append forward witness operations to ``plan``, wiring chained ``PREVIOUS_EDIT_REF`` edits."""
    edits = list(plan.edits)
    existing = {edit.edit_id for edit in edits}
    prev_edit_id: str | None = None
    bundle_id: str | None = None
    for index, raw_op in enumerate(operations):
        operation, after = _bind_witness_operation(raw_op, prev_edit_id)
        stem = f"{stage}_{index}"
        edit_id = stem
        suffix = 0
        while edit_id in existing:
            suffix += 1
            edit_id = f"{stem}_{suffix}"
        if index == 0 and len(operations) > 1:
            bundle_id = edit_id
        edits.append(Edit(edit_id=edit_id, after=after, operation=operation, bundle_id=bundle_id))
        existing.add(edit_id)
        prev_edit_id = edit_id
    return replace(plan, edits=tuple(edits))


def _external_preserve_ports(
    members: Sequence[OpSpec],
    ops_by_id: Mapping[str, OpSpec],
) -> tuple[PortRef, ...]:
    """Emit ``PortRef`` entries for any non-tail member read by an op outside ``members``."""
    member_ids = {op.op_id for op in members}
    tail_id = members[-1].op_id
    externally_read = {
        dep
        for op in ops_by_id.values()
        if op.op_id not in member_ids
        for dep in op.deps
        if dep in member_ids and dep != tail_id
    }
    return tuple(
        PortRef(OpRef("atom", member.op_id), "output", 0)
        for member in members[:-1]
        if member.op_id in externally_read
    )


def _data_deps_for_op(op: OpSpec, ops_by_id: Mapping[str, OpSpec]) -> tuple[str, ...]:
    controls = control_dependency_names(op, ops_by_id)
    out: list[str] = []
    for dep in op.deps:
        if dep in controls or dep.startswith("control:"):
            continue
        prod_op = ops_by_id.get(dep)
        if prod_op is not None and prod_op.family in _NON_DATA_PRODUCER_FAMILIES:
            continue
        out.append(dep)
    return tuple(out)


def _is_chain_convex(chain: Sequence[OpSpec], ops_by_id: Mapping[str, OpSpec]) -> bool:
    members = {op.op_id for op in chain}
    arcs = tuple(
        (dep, op.op_id) for op in ops_by_id.values()
        for dep in (*op.deps, *control_dependency_names(op, ops_by_id)) if dep in ops_by_id
    )
    return bool(members) and _fusion_region_problem(members, set(ops_by_id), arcs) is None


def _build_fuse_candidate(
    *,
    candidate_id: str,
    family: str,
    region_ids: tuple[str, ...],
    chain: Sequence[OpSpec],
    ops_by_id: Mapping[str, OpSpec],
    abi_id: str,
    fusion_tier: Literal["K1_shipping", "K2_epilogue", "K3_dsl_pipeline"],
    backend_target: Literal["tilelang", "ascendc", "catlass"],
    ub_peak_bytes: int = 0,
    ub_wall_bytes: int = 0,
    extra_hbm_workspace_bytes: int = 0,
    dsl_spec: DslKernelSpec | None = None,
    fuse_spec: FuseRegionSpec | None = None,
    provenance: tuple[WitnessProvenance, ...] = (),
) -> tuple[WitnessCandidate | None, WitnessRejection | None]:
    """Build a ``FuseRegion`` witness candidate with fail-closed UB capacity enforcement (zero clamping)."""
    if ub_wall_bytes > 0 and ub_peak_bytes > ub_wall_bytes:
        return None, WitnessRejection(
            candidate_id=candidate_id,
            family=family,
            reason=_UB_OVERFLOW_REJECT_REASON,
            detail=f"ub_peak={ub_peak_bytes}>ub_wall={ub_wall_bytes}",
            region_ids=region_ids,
        )
    refs = tuple(OpRef("atom", item.op_id) for item in chain)
    fuse_op = FuseRegion(
        members=refs,
        preserve_ports=_external_preserve_ports(chain, ops_by_id),
        kernel_boundaries=(KernelBoundary(abi_id, refs),),
        fusion_tier=fusion_tier,
        backend_target=backend_target,
        ub_peak_bytes=ub_peak_bytes,
        ub_wall_bytes=ub_wall_bytes,
    )
    return WitnessCandidate(
        candidate_id=candidate_id,
        family=family,
        region_ids=region_ids,
        operations=(fuse_op,),
        dsl_spec=dsl_spec,
        fuse_spec=fuse_spec,
        ub_peak_bytes=ub_peak_bytes,
        ub_wall_bytes=ub_wall_bytes,
        extra_hbm_workspace_bytes=extra_hbm_workspace_bytes,
        provenance=provenance,
    ), None


def _enumerate_dsl_specs(
    problem: DslProblem,
    datapath: DatapathCapabilitySpec,
    *,
    template_id: str,
    aic_budget: int,
    aiv_budget: int,
    candidate_id: str,
    family: str,
    region_ids: tuple[str, ...],
    all_variants: bool = False,
    compile_memo: _WitnessCompileMemo | None = None,
) -> tuple[tuple[DslKernelSpec, ...], WitnessRejection | None]:
    """Enumerate K3 DSL template variants and map ``ModelingError`` fail-closed to ``WitnessRejection``."""
    cache_key: tuple[Hashable, ...] | None = None
    if compile_memo is not None:
        try:
            key = (
                compile_memo.datapath_key(datapath),
                template_id,
                bool(all_variants),
                int(aic_budget),
                int(aiv_budget),
                problem,
            )
            hash(key)
            cache_key = key
        except TypeError:
            cache_key = None
        if cache_key is not None and cache_key in compile_memo.dsl_specs:
            cached_specs, cached_err = compile_memo.dsl_specs[cache_key]
            if cached_err is not None:
                return (), WitnessRejection(candidate_id, family, cached_err[0], cached_err[1], region_ids)
            return cached_specs, None
    try:
        enumerated = builtin_template_catalog().enumerate(
            "K3",
            problem,
            datapath,
            template_id=Slot.of(template_id),
            all_variants=all_variants,
            aic_budget=Slot.of(int(aic_budget)),
            aiv_budget=Slot.of(int(aiv_budget)),
        )
        dsl_specs: list[DslKernelSpec] = []
        for spec in enumerated:
            if not isinstance(spec, DslKernelSpec):
                raise ModelingError("dsl_template_spec_mismatch")
            dsl_specs.append(spec)
        specs = tuple(dsl_specs)
        if compile_memo is not None and cache_key is not None:
            compile_memo.dsl_specs[cache_key] = (specs, None)
        return specs, None
    except ModelingError as exc:
        code, detail = _error_code_and_detail(exc)
        if compile_memo is not None and cache_key is not None:
            compile_memo.dsl_specs[cache_key] = ((), (code, detail))
        return (), WitnessRejection(candidate_id, family, code, detail, region_ids)


def _check_direct_private_l1_route(
    datapath: DatapathCapabilitySpec,
    *,
    src_pool: str,
    dst_pool: str,
    representation: str,
    owners: tuple[int, int],
    view_id: str,
) -> tuple[str, str] | None:
    """Enforce cross-AIC private L1 rejection and validate same-owner L1->L1 routes."""
    src_owner, dst_owner = owners
    if src_pool in {"l0c", "l1"} and dst_pool == "l1" and src_owner != dst_owner:
        return "fuse_region_private_l1_unreachable", f"{view_id}:{src_pool}->{dst_pool}:owners={owners}"
    if src_pool == "l1" and dst_pool == "l1":
        try:
            datapath.route(src_pool, dst_pool, representation, Slot.of(owners))
        except ModelingError as exc:
            return _error_code_and_detail(exc)
    return None


def validate_fuse_region_hardware_legality(
    region_id: str,
    op_ids: Sequence[str],
    datapath: DatapathCapabilitySpec,
    *,
    dependencies: Mapping[str, Sequence[str]],
    op_stages: Mapping[str, Stage],
    edge_routes: Sequence[EdgeRouteBinding],
    edge_bytes: Mapping[str, int],
    live_buffers: Sequence[LiveBufferSpec] = (),
    tile_shape: TileShape = _SCALAR_TILE_SHAPE,
    tile_count: int = 1,
    reduction_class: Literal["resident_1pass", "online_reduce", "chunk_recurrence", "row_split_2pass"] = "resident_1pass",
    backend: Literal["catlass_evg", "dsl_mix", "dsl_vec", "tla_simt", "tilelang_simt", "tilelang_simd"] = "dsl_vec",
    live_in_obligations: Sequence[TensorRangeObligation] = (),
    live_out_obligations: Sequence[TensorRangeObligation] = (),
    semantic_work: Sequence[SemanticWorkItem] = (),
    edge_owners: Mapping[str, tuple[int, int]] | None = None,
    extra_route_checks: Sequence[tuple[str, str, str, tuple[int, int], str]] = (),
    uses_simt: bool = False,
    family: str = 'norm_quant_epilogue',
    region_ids: tuple[str, ...] = (),
) -> tuple[FuseRegionSpec | None, TemplateLoweringResult | None, WitnessRejection | None]:
    """Gate 1: validate private L1 routing, live-buffer pool owners, and ``compile_fuse_region``."""
    eff_regions = region_ids or (region_id,)
    try:
        validate_live_buffer_owners(live_buffers)
    except ModelingError as exc:
        code, detail = _error_code_and_detail(exc)
        return None, None, WitnessRejection(region_id, family, code, detail, eff_regions)

    for src_pool, dst_pool, rep, owners, view_id in extra_route_checks:
        err = _check_direct_private_l1_route(
            datapath, src_pool=src_pool, dst_pool=dst_pool, representation=rep, owners=owners, view_id=view_id,
        )
        if err is not None:
            return None, None, WitnessRejection(region_id, family, err[0], err[1], eff_regions)

    for edge in edge_routes:
        if edge.route_kind == "gm_spill":
            continue
        src_pool, dst_pool = edge.route_kind.split("->")
        owners = (edge_owners or {}).get(edge.view_id, (0, 0))
        expected_axes = (_FUSE_REGION_ROUTE_AXES.get(src_pool), _FUSE_REGION_ROUTE_AXES.get(dst_pool))
        if (edge.src_owner_axis, edge.dst_owner_axis) != expected_axes:
            return None, None, WitnessRejection(
                region_id, family, "fuse_region_route_owner_axis_mismatch",
                f"{edge.view_id}:{edge.src_owner_axis}->{edge.dst_owner_axis}", eff_regions,
            )

    try:
        spec, lowering = compile_fuse_region(
            region_id,
            tuple(op_ids),
            datapath,
            dependencies=dependencies,
            op_stages=op_stages,
            edge_routes=tuple(edge_routes),
            edge_bytes=edge_bytes,
            live_buffers=tuple(live_buffers),
            tile_shape=tile_shape,
            tile_count=tile_count,
            reduction_class=reduction_class,
            backend=backend,
            calibration_source=Slot.of(SEALED_TILELANG_CALIBRATION),
            live_in_obligations=tuple(live_in_obligations),
            live_out_obligations=tuple(live_out_obligations),
            semantic_work=tuple(semantic_work),
            edge_owners=edge_owners or {},
            uses_simt=uses_simt,
        )
    except (ModelingError, TileInfeasibleError) as exc:
        code, detail = _error_code_and_detail(exc)
        return None, None, WitnessRejection(region_id, family, code, detail, eff_regions)
    return spec, lowering, None


def _build_vector_chain_edges(
    chain: Sequence[OpSpec],
    width: int,
    depth: int,
) -> tuple[list[EdgeRouteBinding], dict[str, int], dict[str, tuple[int, int]]]:
    edges: list[EdgeRouteBinding] = []
    edge_bytes: dict[str, int] = {}
    edge_owners: dict[str, tuple[int, int]] = {}
    for src_op, dst_op in zip(chain[:-1], chain[1:], strict=True):
        if src_op.op_id not in dst_op.deps:
            continue
        edge_dt = str(src_op.quant.output_format.text_or() or src_op.dtype).strip().lower()
        vid = f"{src_op.op_id}->{dst_op.op_id}"
        edges.append(EdgeRouteBinding(
            src_op=src_op.op_id, producer_version=0, view_id=vid, dst_op=dst_op.op_id,
            iter_kind="tile_pipelined", route_kind="ub->ub", src_owner_axis="aiv",
            dst_owner_axis="aiv", representation=edge_dt, layout="contiguous", ring_depth=depth,
        ))
        edge_bytes[vid] = max(_DEFAULT_ALIGNMENT_BYTES, packed_bytes(width, edge_dt))
        edge_owners[vid] = (0, 0)
    return edges, edge_bytes, edge_owners


def _compile_vector_chain_ub_witness(
    chain: Sequence[OpSpec],
    datapath: DatapathCapabilitySpec,
    *,
    region_id: str,
    family: str,
    region_ids: tuple[str, ...],
    allow_tilelang: bool = True,
    allow_online_reduce: bool = True,
    buffer_prefix: str = "ub",
    compile_memo: _WitnessCompileMemo | None = None,
) -> tuple[FuseRegionSpec | None, WitnessRejection | None]:
    """Shared Gate-1 UB vector-chain compiler for Norm+Quant, MoE Act+Quant, and Attention Preprocess."""
    op_ids = tuple(op.op_id for op in chain)
    op_set = set(op_ids)
    pos_by_op = {oid: idx for idx, oid in enumerate(op_ids)}
    shapes = [tuple(int(d) for d in op.local_shape) for op in chain if op.local_shape]
    if not shapes:
        return None, WitnessRejection(region_id, family, "missing_tensor_shape", "", region_ids)
    nd_shapes = [sh for sh in shapes if len(sh) >= 2]
    ref_shapes = nd_shapes if nd_shapes else shapes
    width = max(1, max(sh[-1] for sh in ref_shapes))
    rows = max(1, max(prod(sh[:-1]) if len(sh) > 1 else 1 for sh in ref_shapes))
    in_dt = chain[0].dtype
    out_dt = str(chain[-1].quant.output_format.text_or() or chain[-1].dtype).strip().lower()
    try:
        in_b, out_b = packed_bytes(width, in_dt), packed_bytes(width, out_dt)
        for op in chain:
            packed_bytes(1, op.dtype)
            if output_format := op.quant.output_format.text_or():
                packed_bytes(1, str(output_format))
        ext_in = max(1, int(round(float(chain[0].mte2_bytes or packed_bytes(rows * width, in_dt)))))
        ext_out = max(1, int(round(float(chain[-1].mte3_bytes or packed_bytes(rows * width, out_dt)))))
    except ModelingError as exc:
        code, detail = _error_code_and_detail(exc)
        return None, WitnessRejection(region_id, family, code, detail, region_ids)
    live_in = (TensorRangeObligation(0, f"{region_id}:in", 0, ((0, ext_in),), "hbm_cold", "owner"),)
    live_out = (TensorRangeObligation(0, f"{region_id}:out", 0, ((0, ext_out),), "onchip_resident", "device"),)
    calibration = try_load_tilelang_calibration(str(datapath.arch_id)) if allow_tilelang else None
    tl_cal = calibration.value if calibration is not None and calibration.found else None

    struct_key: tuple[Hashable, ...] | None = None
    if compile_memo is not None:
        chain_sig = tuple(
            (
                tuple(int(d) for d in op.local_shape),
                str(op.dtype).strip().lower(),
                str(op.quant.output_format.text_or() or op.dtype).strip().lower(),
                op.family,
                max(0, int(round(float(op.vector_ops or 0.0)))),
                tuple(pos_by_op[dep] for dep in op.deps if dep in pos_by_op),
            )
            for op in chain
        )
        struct_key = (
            compile_memo.datapath_key(datapath),
            tl_cal.to_binding() if tl_cal is not None else None,
            bool(allow_tilelang),
            bool(allow_online_reduce),
            buffer_prefix,
            width,
            rows,
            in_b,
            out_b,
            ext_in,
            ext_out,
            chain_sig,
        )
        cached = compile_memo.vector_ub.get(struct_key)
        if cached is not None:
            cached_spec, order_indices, cached_depth, cached_rej = cached
            if cached_spec is not None:
                adapted_edges, _, _ = _build_vector_chain_edges(chain, width, cached_depth)
                adapted_order = tuple(op_ids[idx] for idx in order_indices)
                return replace(
                    cached_spec,
                    region_id=region_id,
                    op_ids=adapted_order,
                    live_in_obligations=live_in,
                    live_out_obligations=live_out,
                    edge_routes=tuple(adapted_edges),
                ), None
            if cached_rej is not None:
                return None, WitnessRejection(region_id, family, cached_rej.reason, cached_rej.detail, region_ids)

    dependencies = {op.op_id: tuple(dep for dep in op.deps if dep in op_set) for op in chain}
    admitted: tuple[MatrixEngine, ...] = (
        ("aiv_simd", "aiv_simt") if allow_tilelang and datapath.simt_ub_carveout_bytes > 0 else ("aiv_simd",)
    )
    op_stages: dict[str, Stage] = {}
    semantic_work: list[SemanticWorkItem] = []
    for op in chain:
        vec_total = max(0, int(round(float(op.vector_ops or 0.0))))
        per_tile_vec = float(vec_total) / float(rows) if vec_total > 0 else 0.0
        op_stages[op.op_id] = Stage(name=op.op_id, work={"vector": per_tile_vec} if per_tile_vec > 0.0 else {})
        work_kind: Literal["vector_reduce", "vector_alu"] = (
            "vector_reduce" if (allow_tilelang and (op.family in _NORM_FAMILIES or op.family in _QUANT_FAMILIES)) else "vector_alu"
        )
        semantic_work.append(SemanticWorkItem(
            work_id=op.op_id, kind=work_kind, dtype=parse_dtype_code(op.dtype),
            logical_ops=vec_total, admitted_engines=admitted,
        ))

    has_tl = tl_cal is not None
    backends: tuple[Literal["tilelang_simd", "tilelang_simt", "dsl_vec"], ...] = (
        ("tilelang_simd", "tilelang_simt", "dsl_vec") if has_tl else ("dsl_vec",)
    )
    configs: tuple[tuple[int, Literal["resident_1pass", "online_reduce"]], ...] = (
        ((_DOUBLE_BUFFER_RING_DEPTH, "resident_1pass"), (_SINGLE_BUFFER_RING_DEPTH, "online_reduce"))
        if allow_online_reduce
        else ((_DOUBLE_BUFFER_RING_DEPTH, "resident_1pass"), (_SINGLE_BUFFER_RING_DEPTH, "resident_1pass"))
    )
    row_in_b = max(_DEFAULT_ALIGNMENT_BYTES, in_b)
    row_out_b = max(_DEFAULT_ALIGNMENT_BYTES, out_b)
    row_fp32_b = max(_DEFAULT_ALIGNMENT_BYTES, width * _FP32_UPCAST_BYTES)
    last_rej: WitnessRejection | None = None

    for backend in backends:
        uses_simt = backend == "tilelang_simt"
        for depth, red_cls in configs:
            edges, edge_bytes, edge_owners = _build_vector_chain_edges(chain, width, depth)
            live_buffers = (
                LiveBufferSpec(f"{buffer_prefix}_in", "ub", row_in_b, 0, 1, owner_kind="aiv", slots=depth),
                LiveBufferSpec(f"{buffer_prefix}_fp32", "ub", row_fp32_b, 0, 2, owner_kind="aiv", slots=1),
                LiveBufferSpec(f"{buffer_prefix}_out", "ub", row_out_b, 1, 2, owner_kind="aiv", slots=depth),
            )
            spec, _lowering, rej = validate_fuse_region_hardware_legality(
                region_id, op_ids, datapath, dependencies=dependencies, op_stages=op_stages,
                edge_routes=edges, edge_bytes=edge_bytes, live_buffers=live_buffers,
                tile_shape=TileShape(1, width, 1), tile_count=rows, reduction_class=red_cls,
                backend=backend, live_in_obligations=live_in, live_out_obligations=live_out,
                semantic_work=semantic_work, edge_owners=edge_owners, uses_simt=uses_simt,
                family=family, region_ids=region_ids,
            )
            if spec is not None and rej is None:
                if compile_memo is not None and struct_key is not None:
                    order_indices = tuple(pos_by_op[oid] for oid in spec.op_ids)
                    compile_memo.vector_ub[struct_key] = (spec, order_indices, depth, None)
                return spec, None
            last_rej = rej
    if (
        compile_memo is not None
        and struct_key is not None
        and last_rej is not None
        and region_id not in last_rej.detail
        and not any(oid in last_rej.detail for oid in op_ids)
    ):
        compile_memo.vector_ub[struct_key] = (None, (), 0, last_rej)
    return None, last_rej


def _catlass_problem_key(
    problem: CatlassProblem,
    op: OpSpec,
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    *,
    compile_memo: _WitnessCompileMemo,
) -> tuple[Hashable, ...]:
    matrix = op.execution.matrix.value_or(_EMPTY_MATRIX)
    options = matrix.tiling, matrix.evg_tree, matrix.enable_unit_flag, matrix.l1_resident_slot_match
    dp_key = compile_memo.datapath_key(datapath)
    return (
        dp_key,
        int(aic_budget),
        int(aiv_budget),
        problem.m,
        problem.n,
        problem.k,
        problem.dtype_a,
        problem.dtype_b,
        problem.dtype_c,
        problem.dtype_acc,
        problem.groups,
        problem.has_bias,
        problem.mx_mode,
        problem.indices,
        problem.physical_m,
        problem.b_base_byte,
        problem.b_version,
        options,
    )


def _catlass_select_params(spec: CatlassKernelSpec) -> tuple[TemplateParameter, ...]:
    params = tuple(TemplateParameter(name, value) for name, value in _catlass_spec_params(spec).items())
    return (*params, TemplateParameter("aic_budget", spec.aic_budget), TemplateParameter("aiv_budget", spec.aiv_budget))


def _dedup_and_order_catlass(specs: Sequence[CatlassKernelSpec | DslKernelSpec]) -> list[CatlassKernelSpec]:
    first_by_template: dict[str, CatlassKernelSpec] = {}
    for spec in specs:
        if not isinstance(spec, CatlassKernelSpec):
            raise ModelingError("catlass_template_spec_mismatch")
        first_by_template.setdefault(spec.template_id, spec)
    def template_key(spec: CatlassKernelSpec) -> tuple[int, str]:
        return _CATLASS_TEMPLATE_RANK.get(spec.template_id, len(_CATLASS_TEMPLATE_PRIORITY)), spec.template_id

    return sorted(first_by_template.values(), key=template_key)


def _enumerate_top_catlass_specs(
    problem: CatlassProblem,
    op: OpSpec,
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    *,
    compile_memo: _WitnessCompileMemo | None = None,
) -> tuple[tuple[CatlassKernelSpec, int | None], ...]:
    if aic_budget <= 0:
        return ()
    cache_key = (
        _catlass_problem_key(problem, op, datapath, aic_budget, aiv_budget, compile_memo=compile_memo)
        if compile_memo is not None
        else None
    )
    if compile_memo is not None and cache_key is not None and cache_key in compile_memo.catlass_top:
        return compile_memo.catlass_top[cache_key]
    try:
        specs = _catlass_specs(op, problem, datapath, aic_budget, aiv_budget)
    except ModelingError:
        if compile_memo is not None and cache_key is not None:
            compile_memo.catlass_top[cache_key] = ()
        return ()
    out: list[tuple[CatlassKernelSpec, int | None]] = []
    for spec in _dedup_and_order_catlass(specs):
        tm, tn, tk = spec.l1_tile_shape
        b_tot = ceil_div(problem.m, tm) * ceil_div(problem.n, tn)
        if spec.scheduler == "multi_core_splitk" and b_tot >= spec.aic_budget:
            continue
        if (
            spec.scheduler == "streamk"
            and b_tot >= spec.aic_budget
            and (b_tot % spec.aic_budget == 0 or b_tot >= _STREAMK_MAX_WAVES * spec.aic_budget)
        ):
            continue
        partials = streamk_crossing_partials(b_tot, ceil_div(problem.k, tk), spec.aic_budget) if spec.scheduler == "streamk" else None
        out.append((spec, partials))
        if len(out) >= _MAX_CATLASS_TEMPLATES_PER_SITE:
            break
    result = tuple(out)
    if compile_memo is not None and cache_key is not None:
        compile_memo.catlass_top[cache_key] = result
    return result


def _siblings_precision_compatible(members: Sequence[OpSpec]) -> tuple[bool, str]:
    if has_illegal_cross_precision_merge(members):
        return False, "cross_precision_merge_forbidden"
    abis = [op.precision_abi.value for op in members if op.precision_abi.present]
    if len(abis) >= 2:
        ref = abis[0]
        for other in abis[1:]:
            if not ref.is_fusion_compatible(other):
                return False, f"precision_abi_signature_mismatch:{ref.linear_method}:{other.linear_method}"
    return True, ""


def _sibling_merge_candidates(
    sib_key: str,
    reg_ids: tuple[str, ...],
    members: tuple[OpSpec, ...],
    ops_by_id: Mapping[str, OpSpec],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    scenario_context: _WitnessScenarioContext,
    family: str,
) -> tuple[list[WitnessCandidate], list[WitnessRejection]]:
    """Build legal merged sibling GEMM + K2 CATLASS candidates for a multi-op sibling group."""
    compatible, detail = _siblings_precision_compatible(members)
    if not compatible:
        return [], [WitnessRejection(f"sibling_merge:{sib_key}", family, "precision_abi_mismatch", detail, reg_ids)]
    sib_set = {op.op_id for op in members}
    shapes_ok = all(len(op.local_shape) == _GEMM_SHAPE_RANK and min(op.local_shape) > 0 for op in members)
    mk_pairs = {(int(op.local_shape[0]), int(op.local_shape[2])) for op in members} if shapes_ok else set()
    domains = {_op_execution_domain(op) for op in members}
    independent = all(not (set(op.deps) & sib_set) for op in members)
    shared_inputs = len({_data_deps_for_op(op, ops_by_id) for op in members}) == 1
    no_comm_or_vec = all(not op.link_bytes and not op.vector_ops for op in members)
    if not (shapes_ok and len(mk_pairs) == 1 and len(domains) == 1 and independent and shared_inputs and no_comm_or_vec):
        return [], []
    base_cand, _ = _build_fuse_candidate(
        candidate_id=f"sibling_merge:{sib_key}",
        family=family,
        region_ids=reg_ids,
        chain=members,
        ops_by_id=ops_by_id,
        abi_id="gemm",
        fusion_tier="K2_epilogue",
        backend_target="catlass",
        provenance=(WitnessProvenance("sibling_group_key", sib_key), WitnessProvenance("merge_arity", str(len(members)))),
    )
    assert base_cand is not None
    out = [base_cand]
    geom = scenario_context.geometry_for(members[0].layer if members[0].layer >= 0 else 0)
    if geom is None:
        return out, []
    problem_lookup = build_catlass_problem_from_op(members[0], layer_geometry=geom, arch_id=str(datapath.arch_id))
    if not problem_lookup.found:
        return out, []
    base_prob = problem_lookup.value
    merged_n = sum(int(op.local_shape[1]) for op in members)
    merged_prob = replace(base_prob, n=merged_n, b_id=f"{sib_key}:b", c_id=f"{sib_key}:c")
    fuse_op = base_cand.operations[0]
    for spec, partials in _enumerate_top_catlass_specs(
        merged_prob, members[0], datapath, aic_budget, aiv_budget,
        compile_memo=scenario_context.compile_memo,
    ):
        select_op = SelectTemplate(OpRef("result_of", PREVIOUS_EDIT_REF), "K2", spec.template_id, _catlass_select_params(spec))
        out.append(WitnessCandidate(
            candidate_id=f"sibling_merge_k2:{sib_key}:{spec.template_id}",
            family=family,
            region_ids=reg_ids,
            operations=(fuse_op, select_op),
            catlass_spec=spec,
            streamk_partials=partials,
            extra_hbm_workspace_bytes=int(spec.workspace_bytes),
            provenance=(
                WitnessProvenance("sibling_group_key", sib_key),
                WitnessProvenance("template_id", spec.template_id),
                WitnessProvenance("scheduler", spec.scheduler),
            ),
        ))
    return out, []


def _is_fusable_norm_chain_op(op: OpSpec) -> bool:
    if _op_is_matrix(op) or op.link_bytes > 0.0 or op.family in _NON_FUSABLE_VECTOR_FAMILIES:
        return False
    return (
        op.family in _NORM_FAMILIES
        or op.family in _QUANT_FAMILIES
        or op.family in _RESIDUAL_FAMILIES
        or op.execution.lowering.structure_role.text_or() == "residual"
    )


def _is_residual_op(op: OpSpec) -> bool:
    return op.family in _RESIDUAL_FAMILIES or op.execution.lowering.structure_role.text_or() == "residual"


def _collect_upstream_norm_regions(
    linear_region: SemanticRegion,
    region_by_op: Mapping[str, SemanticRegion],
    ops_by_id: Mapping[str, OpSpec],
) -> list[SemanticRegion]:
    """Trace contiguous ``[residual] -> norm -> [quant]`` ``norm_residual`` regions feeding ``linear_region``."""
    upstream: list[SemanticRegion] = []
    seen_reg_ids: set[str] = set()
    frontier: list[tuple[SemanticRegion, bool]] = []

    for dep_id in linear_region.entry_op_ids:
        reg = region_by_op.get(dep_id)
        if reg is None or reg.kind != "norm_residual" or reg.region_id in seen_reg_ids:
            continue
        if reg.scope != linear_region.scope or reg.stage != linear_region.stage:
            continue
        reg_ops = [ops_by_id[oid] for oid in reg.op_ids if oid in ops_by_id]
        if not reg_ops or not any(_is_fusable_norm_chain_op(op) for op in reg_ops):
            continue
        seen_reg_ids.add(reg.region_id)
        upstream.append(reg)
        if not all(_is_residual_op(op) for op in reg_ops):
            frontier.append((reg, any(op.family in _NORM_FAMILIES for op in reg_ops)))

    while frontier:
        cur_reg, already_has_norm = frontier.pop(0)
        for prev_dep in cur_reg.entry_op_ids:
            prev_reg = region_by_op.get(prev_dep)
            if prev_reg is None or prev_reg.kind != "norm_residual" or prev_reg.region_id in seen_reg_ids:
                continue
            if prev_reg.scope != cur_reg.scope or prev_reg.stage != cur_reg.stage or not (0 <= cur_reg.layer - prev_reg.layer <= 1):
                continue
            prev_ops = [ops_by_id[oid] for oid in prev_reg.op_ids if oid in ops_by_id]
            if not prev_ops:
                continue
            prev_has_norm = any(op.family in _NORM_FAMILIES for op in prev_ops)
            prev_has_res = any(_is_residual_op(op) for op in prev_ops)
            if already_has_norm and not prev_has_res:
                continue
            if not already_has_norm and not (prev_has_norm or prev_has_res):
                continue
            seen_reg_ids.add(prev_reg.region_id)
            upstream.insert(0, prev_reg)
            if not already_has_norm and prev_has_norm:
                frontier.append((prev_reg, True))
    return upstream


def _extract_norm_quant_chain(
    linear_region: SemanticRegion,
    region_by_op: Mapping[str, SemanticRegion],
    ops_by_id: Mapping[str, OpSpec],
) -> tuple[tuple[OpSpec, ...], tuple[str, ...]]:
    """Trace backward from ``linear_region`` into upstream ``[residual] -> norm -> [quant]`` region(s)."""
    upstream_regs = _collect_upstream_norm_regions(linear_region, region_by_op, ops_by_id)
    if not upstream_regs:
        return (), ()
    reg_op_set = {oid for reg in upstream_regs for oid in reg.op_ids if oid in ops_by_id}
    reach = {oid for oid in linear_region.entry_op_ids if oid in reg_op_set}
    stack = list(reach)
    while stack:
        cur_op = ops_by_id[stack.pop()]
        if _is_residual_op(cur_op) and cur_op.family not in _NORM_FAMILIES and cur_op.family not in _QUANT_FAMILIES:
            continue
        for dep in cur_op.deps:
            if dep in reg_op_set and dep not in reach and _is_fusable_norm_chain_op(ops_by_id[dep]):
                reach.add(dep)
                stack.append(dep)
    op_order = {oid: idx for idx, oid in enumerate(ops_by_id)}
    chain = tuple(ops_by_id[oid] for oid in sorted(reach, key=op_order.__getitem__)
                  if _is_fusable_norm_chain_op(ops_by_id[oid]))
    if len(chain) < 2 or len({_op_execution_domain(op) for op in chain}) != 1:
        return (), ()
    if not _is_chain_convex(chain, ops_by_id):
        trimmed = tuple(op for op in chain if op.family in _NORM_FAMILIES or op.family in _QUANT_FAMILIES)
        if len(trimmed) < 2 or not _is_chain_convex(trimmed, ops_by_id):
            return (), ()
        chain = trimmed
    used_reg_ids = tuple(dict.fromkeys((region_by_op[op.op_id].region_id for op in chain if op.op_id in region_by_op), True))
    return chain, used_reg_ids


def validate_megamoe_hardware_contract(
    datapath: DatapathCapabilitySpec,
    *,
    arch_family: str = "",
    ep_world_size: int,
    num_experts: int,
    hidden_dim: int,
    activation: str = "swiglu",
    required_sram_bytes: int = 0,
    available_sram_bytes: int | None = None,
    aic_budget: int,
    aiv_budget: int,
) -> tuple[bool, str]:
    """Gate 3: delegate pure MegaMoE hardware-physics feasibility to L3 ``mc2/megamoe.py``.

    Checks ONLY physical hardware capability (A2 unsupported, Arch35 ``has_l0c_to_ub``,
    un-clamped ``MEGAMOE_BUFFERS`` SRAM capacity fit, ``E % ep == 0``, valid mathematical
    activation). CANN software-ABI alignment and expert-count limits live exclusively in
    L1 ``backends/abi_registry.py`` so physically feasible ABI-blocked candidates classify
    as ``extend_abi``.
    """
    if int(aic_budget) < 1:
        return False, "megamoe_requires_aic_owners"
    if int(aiv_budget) < 1:
        return False, "megamoe_requires_aiv_owners"
    avail = int(datapath.usable_bytes("ub")) if available_sram_bytes is None else int(available_sram_bytes)
    verdict = check_megamoe_physical_feasibility(
        arch_family=arch_family,
        datapath=datapath,
        num_experts=num_experts,
        ep_world_size=ep_world_size,
        hidden_dim=hidden_dim,
        activation=activation,
        required_sram_bytes=int(required_sram_bytes),
        available_sram_bytes=avail,
    )
    return verdict.feasible, verdict.reason_code


def _extract_scenario_context(
    scenario: ResolvedScenario,
    regions: Sequence[SemanticRegion],
    *,
    ops_by_replica: Mapping[int, Mapping[str, OpSpec]] | None = None,
    active_replica: int = 0,
    explicit_replica: int | None = None,
    placed_datapaths: Mapping[tuple[int, int], DatapathCapabilitySpec] | None = None,
) -> _WitnessScenarioContext:
    """Extract typed scenario bindings directly from ``ResolvedScenario`` (zero ``getattr`` soup)."""
    ops_map = dict(ops_by_replica or {})
    placed_dp_map = {
        (int(k[0]), int(k[1])): v
        for k, v in (placed_datapaths or {}).items()
    }
    case = scenario.case
    placement = case.machine.validate_placement(case.runtime.parallel)
    contract = scenario.scenario_contract
    model = contract.model
    parallel = contract.parallel.value_or(scenario.case.runtime.parallel)
    layer_indices = {int(reg.layer) for reg in regions if int(reg.layer) >= 0}
    if model.layers > 0:
        layer_indices.add(0)
    geometries = {idx: resolve_layer_geometry(model, parallel, idx) for idx in sorted(layer_indices)}
    return _WitnessScenarioContext(
        model=model,
        parallel=parallel,
        ops_by_replica=ops_map,
        active_replica=int(active_replica),
        explicit_replica=explicit_replica,
        placement=placement,
        placed_datapaths=placed_dp_map,
        layer_geometries=geometries,
    )


def _op_matrix_group_rows(op: OpSpec) -> tuple[int, ...]:
    """Read exact per-expert row counts, prioritizing canonical ``matrix_group_rows``."""
    return op.execution.lowering.matrix_group_rows or op.sharding.group_rows


def _build_grouped_catlass_problem(op: OpSpec, preserved_histogram: tuple[int, ...]) -> CatlassProblem | None:
    """Build a grouped K2 ``CatlassProblem`` preserving exact per-expert row counts."""
    if op.source_boundary == "call" or op.link_bytes or op.vector_ops:
        return None
    matrix = op.execution.matrix.value_or(_EMPTY_MATRIX)
    op_rows = _op_matrix_group_rows(op)
    if not op_rows and not matrix.catlass_problem.present:
        return None
    eff_histogram = op_rows if op_rows else preserved_histogram
    shape = matrix.matrix_shape.value_or(op.local_shape)
    if len(shape) != _GEMM_SHAPE_RANK or min(shape) <= 0 or not eff_histogram or sum(eff_histogram) != shape[0]:
        return None
    actual_flops = sum(flops for _, flops in (op.matrix_flops or ((op.dtype, op.flops),)))
    if actual_flops != 2 * prod(shape):
        return None
    dtype_a, dtype_b, dtype_c, dtype_acc, mx_mode = _resolve_catlass_precisions(op, matrix)
    p_abi = op.precision_abi.value if op.precision_abi.present else None
    has_weight_scale = bool(op.quant.weight_scale_format.text_or() or (p_abi is not None and p_abi.weight_scale_dtype))
    if (dtype_a != dtype_b and not mx_mode) or (has_weight_scale and not mx_mode):
        return None
    backing = matrix.backing.value_or(_EMPTY_BACKING)
    weight_id = _weight_allocation_id(backing)
    b_base_byte = _weight_backing_offset(backing) if weight_id is not None else 0
    b_version = _weight_backing_version(backing) if weight_id is not None else 0
    return CatlassProblem(
        m=shape[0], n=shape[1], k=shape[2], dtype_a=dtype_a, dtype_b=dtype_b, dtype_c=dtype_c,
        dtype_acc=dtype_acc, groups=eff_histogram, a_id=f"{op.op_id}:a",
        b_id=weight_id or f"{op.op_id}:b", c_id=f"{op.op_id}:c", has_bias=_matrix_has_bias(op),
        mx_mode=Slot.of(mx_mode) if mx_mode is not None else EMPTY_SLOT, b_base_byte=b_base_byte, b_version=b_version,
    )


@dataclass(frozen=True, slots=True)
class _ParticipantScope:
    """One participating ``(replica, stage, local_rank, die_id)`` execution site."""

    replica: int
    stage: int
    rank: int | None
    die_id: int | None
    datapath: DatapathCapabilitySpec
    ops_by_id: Mapping[str, OpSpec]


def _make_placed_workspace_grant(
    cand_id: str,
    owner_key: str,
    ws_bytes: int,
    participant: _ParticipantScope,
    *,
    is_catalog_backing: bool = False,
) -> ResidentGrantEntry:
    """Construct one placed HBM workspace declaration with unresolved lifetime endpoints."""
    rep, stg, local_rk, die_id = participant.replica, participant.stage, participant.rank, participant.die_id
    scope_parts = [f"r{rep}", f"s{stg}"]
    if die_id is not None:
        scope_parts.append(f"d{die_id}")
    scope_suffix = f":{'.'.join(scope_parts)}"
    rank_suffix = f".k{local_rk}" if local_rk is not None else ""
    gid = f"witness_workspace:{cand_id}{scope_suffix}{rank_suffix}"
    backing_id = f"workspace:{owner_key}{scope_suffix}" if is_catalog_backing else gid
    size = max(0, int(ws_bytes))
    return ResidentGrantEntry(
        grant_id=gid,
        category="rewrite_workspace",
        physical_backing_id=backing_id,
        generation=0,
        tier="hbm",
        runtime_bytes=size,
        allocated_bytes=size,
        valid_bytes=size,
        lifetime=f"witness:{cand_id}",
        reclaimable=False,
        release_event="",
        replica=Slot.of(rep),
        stage=Slot.of(stg),
        rank=Slot.of(local_rk) if local_rk is not None else EMPTY_SLOT,
        die_id=Slot.of(die_id) if die_id is not None else EMPTY_SLOT,
    )


def _resolve_stage_participants(
    stage: int,
    replicas: Sequence[int],
    ctx: _WitnessScenarioContext,
    default_datapath: DatapathCapabilitySpec,
) -> tuple[_ParticipantScope, ...]:
    """Enumerate participating ``(replica, stage, local_rank, die_id)`` sites with per-die datapaths."""
    out: list[_ParticipantScope] = []
    stg = int(stage)
    for rep in replicas:
        rep_ops = ctx.ops_by_replica.get(rep, {})
        override_dp = ctx.placed_datapaths.get((rep, stg))
        if ctx.placement is not None:
            ranks = ctx.placement.stage_ranks(rep, stg)
            if not ranks:
                raise ModelingError(f"witness_stage_ranks_required:{rep}:{stg}")
            for lane, rank in enumerate(ranks):
                die = ctx.placement.die_for_rank(rank)
                p_dp = datapath_for_die(die)
                out.append(_ParticipantScope(rep, stg, lane, int(rank), p_dp, rep_ops))
            continue
        p_dp = override_dp if override_dp is not None else default_datapath
        out.append(_ParticipantScope(rep, stg, None, None, p_dp, rep_ops))
    return tuple(out)


def validate_flash_mla_score_slot_sync(
    *,
    is_flash: bool,
    score_slots: int,
    release_stages: tuple[str, ...],
    required_ub_bytes: int = 0,
    available_ub_bytes: int = 0,
) -> tuple[bool, str]:
    """Delegate FlashMLA/PagedMLA ``score_release0`` sync & UB fit to the L3 paged MLA dispatch leaf."""
    verdict = check_flash_mla_physical_feasibility(
        is_flash=is_flash,
        score_slots=score_slots,
        release_stages=release_stages,
        required_ub_bytes=required_ub_bytes,
        available_ub_bytes=available_ub_bytes,
    )
    return verdict.feasible, verdict.reason_code


def _extract_flash_mla_sync_contract(
    op: OpSpec, datapath: DatapathCapabilitySpec, *, force_flash: bool,
) -> PagedMlaSyncContract:
    """Resolve the native ABI's score-slot count and release order."""
    arch_id = str(datapath.arch_id)
    native_abi = resolve_paged_mla_native_abi(op, arch_id=arch_id, force_flash=force_flash)
    return resolve_paged_mla_sync_contract(
        op, datapath.aic_count, arch_id=arch_id, requested_abi=native_abi, force_flash=force_flash,
    )


def _wy_total_matrix_flops(work: WyChunkWork) -> int:
    return (
        int(work.kkt_flops) + int(work.qkt_flops) + int(work.offdiag_inv_flops)
        + int(work.kcd_flops) + int(work.u_flops) + int(work.r_flops)
        + int(work.o_inter_flops) + int(work.delta_flops) + int(work.o_intra_flops)
    )


def _demanded_state_ub_bytes(
    operation: str, lengths: tuple[int, ...], dtype: str, bt: int, bv: int, bk: int, live_copies: int,
) -> int:
    tile = LINEAR_FP32_BYTES * int(bv) * int(bk)
    gate_width = int(bk) if operation.startswith("kda_") else 1
    is_recurrent = operation.endswith("_recurrent")
    scratch_tokens = min(max(lengths, default=1), int(bt)) if is_recurrent else int(bt)
    operand_elements = scratch_tokens * (2 * int(bk) + int(bv) + 1)
    operand_bytes = packed_bytes(operand_elements, dtype)
    if is_recurrent:
        operand_bytes = max(operand_bytes, operand_elements * LINEAR_FP32_BYTES)
    scratch = operand_bytes + scratch_tokens * LINEAR_FP32_BYTES * (gate_width + int(bv))
    return int(live_copies) * tile + scratch + LINEAR_SYNC_SCRATCH_BYTES


def validate_linear_attn_wy_and_state_equivalence(
    *,
    operation: str,
    lengths: tuple[int, ...],
    hq: int,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    chunk_tokens: int,
    datapath: DatapathCapabilitySpec,
    dtype: str = "bf16",
    state_dtype: str = "fp32",
    bt: int = GDN_CHUNK64_TOKENS,
    bv: int = LINEAR_DEFAULT_VALUE_TILE,
    bk: int = LINEAR_DEFAULT_KEY_TILE,
    live_copies: int = _SINGLE_BUFFER_RING_DEPTH,
    persistent: bool = False,
    wy_transform_flops_accounted: int = 0,
    wy_transform_enabled: bool = True,
    is_recover_ssm: bool = False,
    rollback_depth: int = 0,
    recover_family: str = "gdn",
    accepted_tokens: int = 0,
) -> LinearAttnWyStateCheck:
    """Delegate GDN/KDA WY, FP32 UB state residency, and ``RecoverSSM`` legality to L3 ``linear_attention``."""
    ub_wall = int(datapath.usable_bytes("ub"))
    norm_state = str(state_dtype or "").strip().lower()
    eff_bt = int(bt)
    eff_c = min(int(chunk_tokens), eff_bt) if int(chunk_tokens) > 0 and eff_bt > 0 else int(chunk_tokens)
    strict_pairs = eff_c * (eff_c - 1) // 2 if eff_c > 1 else 0
    raw_depth = 0 if isinstance(rollback_depth, bool) else int(rollback_depth)
    required_wy_flops, wy_vec_ops = 0, 0

    def _record(passed: bool, reason: str, detail: str, *, wy_flops: int = 0, owner_ub: int = 0, ring_b: int = 0, depth: int = raw_depth) -> LinearAttnWyStateCheck:
        return LinearAttnWyStateCheck(
            operation=operation, chunk_tokens=eff_c, strict_lower_pairs=strict_pairs,
            wy_transform_flops=wy_flops, wy_vector_ops=wy_vec_ops, state_dtype=norm_state,
            owner_ub_bytes=owner_ub, ub_wall_bytes=ub_wall, is_recover_ssm=is_recover_ssm,
            rollback_depth=depth, snapshot_ring_bytes=ring_b, passed=passed, reason=reason, detail=detail,
        )

    eff_wy_flops = 0
    if eff_c > 1:
        try:
            wy_work = compute_wy_chunk_work(eff_c, int(dk), int(dv), eff_bt)
        except ModelingError as exc:
            code, detail = _error_code_and_detail(exc)
            return _record(False, code, detail)
        required_wy_flops = _wy_total_matrix_flops(wy_work)
        wy_vec_ops = int(wy_work.vector_ops)
        eff_accounted = int(wy_transform_flops_accounted)
        eff_wy_flops = eff_accounted if (wy_transform_enabled and eff_accounted >= required_wy_flops) else 0

    pre = check_linear_attn_physical_feasibility(
        chunk_size=eff_c, wy_transform_flops=eff_wy_flops, state_dtype=norm_state,
        required_ub_bytes=0, available_ub_bytes=ub_wall, is_recover_ssm=False, rollback_depth=0,
    )
    if not pre.feasible:
        return _record(False, pre.reason_code, pre.detail, wy_flops=max(0, eff_wy_flops))

    contract_abi = _GDN_CHUNK32_FUSED_ABI if eff_bt == LINEAR_DIAG_BLOCK_WIDTH else ""
    try:
        contract = LinearAttentionContract(
            operation=operation, lengths=tuple(int(v) for v in lengths),
            hq=int(hq), hk=int(hk), hv=int(hv), dk=int(dk), dv=int(dv),
            bt=eff_bt, bv=int(bv), bk=int(bk), dtype=dtype, state_dtype=norm_state,
            abi=contract_abi, chunk32=eff_bt == LINEAR_DIAG_BLOCK_WIDTH,
        )
        owner_ub = int(analyze_state_residency(contract, datapath, persistent=persistent, live_copies=int(live_copies)).owner_ub_bytes)
    except TileInfeasibleError:
        owner_ub = max(ub_wall + 1, _demanded_state_ub_bytes(operation, lengths, dtype, eff_bt, int(bv), int(bk), int(live_copies)))
    except ModelingError as exc:
        code, detail = _error_code_and_detail(exc)
        return _record(False, code, detail, wy_flops=required_wy_flops)

    verdict = check_linear_attn_physical_feasibility(
        chunk_size=eff_c, wy_transform_flops=eff_wy_flops, state_dtype=norm_state,
        required_ub_bytes=owner_ub, available_ub_bytes=ub_wall,
        is_recover_ssm=is_recover_ssm, rollback_depth=rollback_depth,
    )
    if not verdict.feasible:
        return _record(False, verdict.reason_code, verdict.detail, wy_flops=required_wy_flops, owner_ub=owner_ub)

    snapshot_ring_bytes, eff_depth = 0, 0
    if is_recover_ssm:
        eff_depth = raw_depth
        fam = str(recover_family or "gdn").strip().lower()
        fam = fam if fam in RECOVER_SSM_FAMILIES else "gdn"
        seq_count = max(1, len(lengths))
        max_len = max((int(v) for v in lengths), default=1)
        q_ring = max(eff_depth, max_len)
        if eff_depth < q_ring:
            return _record(
                False,
                "recover_ssm_rollback_depth_insufficient",
                f"rollback_depth={eff_depth}<required_q={q_ring}",
                wy_flops=required_wy_flops,
                owner_ub=owner_ub,
                depth=eff_depth,
            )
        verify_plan = build_recover_ssm_verify(
            fam, int(dk), int(dv), q=q_ring, heads=int(hv), sequences=seq_count, state_dtype=norm_state, kg_dtype=dtype,
        )
        if int(accepted_tokens) > q_ring:
            return _record(
                False,
                "recover_ssm_accepted_tokens_exceeds_ring",
                f"accepted_tokens={int(accepted_tokens)}>q_ring={q_ring}",
                wy_flops=required_wy_flops,
                owner_ub=owner_ub,
                depth=eff_depth,
            )
        if int(accepted_tokens) > 0:
            build_recover_ssm_commit(
                fam, int(dk), int(dv), q=q_ring, a=int(accepted_tokens),
                heads=int(hv), sequences=seq_count, state_dtype=norm_state, kg_dtype=dtype,
            )
        snapshot_ring_bytes = int(verify_plan.state_read_bytes) + int(verify_plan.record_write_bytes)

    return _record(
        True, verdict.reason_code,
        f"c={eff_c}:pairs={strict_pairs}:ub={owner_ub}/{ub_wall}:ring={snapshot_ring_bytes}",
        wy_flops=required_wy_flops, owner_ub=owner_ub, ring_b=snapshot_ring_bytes, depth=eff_depth,
    )


def _select_mega_aic_quota(aic_budget: int) -> int:
    eligible = [q for q in MEGA_AIC_QUOTAS if q <= int(aic_budget)]
    return max(eligible) if eligible else MEGA_AIC_QUOTAS[0]


class _WyCheckOptions(TypedDict):
    dk: int
    dv: int
    datapath: DatapathCapabilitySpec
    dtype: str
    state_dtype: str
    bt: int
    bv: int
    bk: int
    live_copies: int
    wy_transform_flops_accounted: int
    wy_transform_enabled: bool
    recover_family: str


def _direct_dsl_wy_check(
    kernel: str, problem: DslProblem, op: OpSpec, region: SemanticRegion, datapath: DatapathCapabilitySpec,
    members: Sequence[OpSpec],
) -> LinearAttnWyStateCheck:
    """Validate WY compute, FP32 UB residency, and RecoverSSM depth for a direct K3 DSL op."""
    recover_slots = tuple(slot for slot in region.state_slots if slot.kind == "recover_ssm_ring")
    slot_depth = max((int(slot.rollback_depth) for slot in recover_slots), default=0)
    recurrent = op.execution.recurrent
    semantics = op.semantics.value if op.semantics.present else None
    dk = recurrent.dk.value_or(KDA_HEAD_DIM)
    dv = recurrent.dv.value_or(KDA_HEAD_DIM)
    state_dtype = op.quant.state_dtype
    if not state_dtype.present and isinstance(semantics, RecurrentSemantics) and semantics.ssm_state_plane.present:
        state_dtype = Slot.of(semantics.ssm_state_plane.value.state_dtype)
    if not state_dtype.present:
        raise ModelingError(f"dsl_wy_state_dtype_required:{op.op_id}")
    common_kw = _WyCheckOptions(
        dk=dk, dv=dv, datapath=datapath,
        dtype=op.dtype,
        state_dtype=state_dtype.value.value,
        bt=recurrent.chunk.value_or(KDA_CHUNK),
        bv=min(LINEAR_DEFAULT_VALUE_TILE, dv),
        bk=min(LINEAR_DEFAULT_KEY_TILE, dk),
        live_copies=_SINGLE_BUFFER_RING_DEPTH,
        wy_transform_flops_accounted=round(sum(
            member.flops for member in members if member.recipe.rstrip("0123456789") == "wy_transform"
        )),
        wy_transform_enabled=semantics.wy_transform_enabled if isinstance(semantics, RecurrentSemantics) else True,
        recover_family="kda",
    )
    if kernel == FLASH_KDA and isinstance(problem, FlashKdaProblem):
        lengths = tuple(int(v) for v in problem.lengths)
        depth = slot_depth
        return validate_linear_attn_wy_and_state_equivalence(
            operation="kda_prefill", lengths=lengths, hq=int(problem.query_heads), hk=int(problem.query_heads),
            hv=int(problem.value_heads), chunk_tokens=min(max(lengths, default=1), KDA_CHUNK),
            is_recover_ssm=bool(recover_slots) or recurrent.recover_ssm.value_or(False),
            rollback_depth=depth, **common_kw,
        )
    if kernel == MEGA_KDA and isinstance(problem, MegaRecurrentKdaProblem):
        local_h = max(1, int(problem.num_heads) // max(1, int(problem.tp)))
        lengths = (int(problem.sequence),) * max(1, int(problem.batch) * int(problem.tp))
        is_rec = bool(recover_slots) or bool(problem.conv_accepted) or recurrent.recover_ssm.value_or(False)
        replay_depth = problem.replay_capacity.value_or(problem.sequence) or problem.sequence
        depth = slot_depth or (replay_depth if is_rec else 0)
        return validate_linear_attn_wy_and_state_equivalence(
            operation="kda_recurrent", lengths=lengths, hq=local_h, hk=local_h, hv=local_h,
            chunk_tokens=min(int(problem.sequence), KDA_CHUNK), is_recover_ssm=is_rec, rollback_depth=depth, **common_kw,
        )
    accepted = tuple(int(v) for v in problem.accepted) if isinstance(problem, CommitRecurrentKdaProblem) else ()
    heads = int(problem.heads) if isinstance(problem, CommitRecurrentKdaProblem) else 1
    lengths = tuple(max(1, v) for v in accepted) or (1,)
    if slot_depth > 0:
        depth = slot_depth
    elif isinstance(problem, CommitRecurrentKdaProblem) and problem.replay_capacity.present:
        depth = problem.replay_capacity.value
    else:
        depth = max(accepted, default=0)
    return validate_linear_attn_wy_and_state_equivalence(
        operation="recover_ssm_commit", lengths=lengths, hq=heads, hk=heads, hv=heads, chunk_tokens=1,
        is_recover_ssm=True, rollback_depth=depth, accepted_tokens=max(accepted, default=0), **common_kw,
    )


def _discover_executable_witnesses(
    ops: tuple[OpSpec, ...],
    regions: tuple[SemanticRegion, ...],
    datapath: DatapathCapabilitySpec,
    aic: int,
    aiv: int,
    context: _WitnessScenarioContext,
    *,
    families: Sequence[str] | None,
    bottlenecks: Mapping[str, float],
    site_limit: int | None,
) -> tuple[list[WitnessCandidate], list[WitnessRejection]]:
    """Walk typed rewrite sites and bind their logical alternatives to executable kernels."""
    by_id = {op.op_id: op for op in ops}
    by_op = {oid: region for region in regions for oid in region.op_ids}
    siblings: dict[str, list[SemanticRegion]] = defaultdict(list)
    for item in regions:
        if item.sibling_group_key:
            siblings[item.sibling_group_key].append(item)
    measured = defaultdict(float, bottlenecks)

    def by_exposure(op: OpSpec) -> float:
        return -measured[op.op_id]

    order = sorted(ops, key=by_exposure)
    candidates: list[WitnessCandidate] = []
    rejections: list[WitnessRejection] = []
    seen_groups: set[str] = set()
    seen_chains: set[tuple[str, ...]] = set()
    sites = 0

    for op in order:
        if site_limit is not None and sites >= site_limit:
            break
        region = by_op.get(op.op_id)
        if region is None or op.op_id.startswith("rewrite:"):
            continue
        found: list[WitnessCandidate] = []
        family = _region_witness_track(region)
        group = region.sibling_group_key
        geom = context.geometry_for(max(0, op.layer))
        if families is None or family in families:
            if group and group not in seen_groups:
                seen_groups.add(group)
                group_regions = siblings[group]
                members = tuple(by_id[oid] for oid in dict.fromkeys((
                    oid for item in group_regions for oid in item.op_ids
                ), True) if oid in by_id and _op_is_matrix(by_id[oid]))
                if len(members) > 1:
                    merged, rejected = _sibling_merge_candidates(
                        group, tuple(item.region_id for item in group_regions), members, by_id,
                        datapath, aic, aiv, context, family=family,
                    )
                    found.extend(merged)
                    rejections.extend(rejected)
            if _op_is_matrix(op):
                rows = _op_matrix_group_rows(op)
                problem = None
                if rows:
                    problem = _build_grouped_catlass_problem(op, rows)
                elif geom is not None:
                    problem_lookup = build_catlass_problem_from_op(op, layer_geometry=geom, arch_id=str(datapath.arch_id))
                    if problem_lookup.found:
                        problem = problem_lookup.value
                if problem is not None:
                    for spec, partials in _enumerate_top_catlass_specs(
                        problem, op, datapath, aic, aiv, compile_memo=context.compile_memo,
                    ):
                        select = SelectTemplate(OpRef("atom", op.op_id), "K2", spec.template_id, _catlass_select_params(spec))
                        found.append(WitnessCandidate(
                            f"{op.op_id}:{spec.template_id}", family, (region.region_id,), (select,),
                            catlass_spec=spec, streamk_partials=partials,
                            extra_hbm_workspace_bytes=int(spec.workspace_bytes),
                        ))
            dsl, rejected = _declared_dsl_witnesses(op, region, ops, datapath, aic, aiv, family, context.compile_memo)
            found.extend(dsl)
            rejections.extend(rejected)
        if region.kind == "linear_projection" and (families is None or "norm_quant_epilogue" in families):
            chain, region_ids = _extract_norm_quant_chain(region, by_op, by_id)
            for start in range(len(chain) - 1):
                for stop in range(start + 2, len(chain) + 1):
                    members = chain[start:stop]
                    key = tuple(member.op_id for member in members)
                    if key in seen_chains or not _is_chain_convex(members, by_id):
                        continue
                    seen_chains.add(key)
                    candidate, rejection = _resident_vector_witness(
                        members, (*region_ids, region.region_id), by_id, datapath, op, context.compile_memo,
                    )
                    if candidate is not None:
                        found.append(candidate)
                    if rejection is not None:
                        rejections.append(rejection)
        if found:
            sites += 1
            candidates.extend(found)
    return candidates, rejections


def _region_witness_track(region: SemanticRegion) -> str:
    # The ladder selects these report groupings when calling the shared discovery API.
    if region.kind in _ATTN_REGION_KINDS:
        return "attention_mla_sparse"
    if region.kind in _LINEAR_ATTN_REGION_KINDS:
        return "linear_attn_recover_ssm"
    if region.moe_phase_op_ids:
        return "moe_block"
    return "sibling_projection" if region.kind == "linear_projection" else region.kind


def _resident_vector_witness(
    chain: Sequence[OpSpec], region_ids: tuple[str, ...], by_id: Mapping[str, OpSpec],
    datapath: DatapathCapabilitySpec, consumer: OpSpec, memo: _WitnessCompileMemo | None,
) -> tuple[WitnessCandidate | None, WitnessRejection | None]:
    family = "norm_quant_epilogue"
    candidate_id = f"resident:{chain[0].op_id}:{chain[-1].op_id}"
    if not any(op.family in _NORM_FAMILIES for op in chain):
        return None, None
    spec, rejection = _compile_vector_chain_ub_witness(
        chain, datapath, region_id=candidate_id, family=family, region_ids=region_ids, compile_memo=memo,
    )
    if spec is None:
        return None, rejection
    ub = next((peak for peak in spec.tile_solution.pool_peaks if peak.pool == "ub"), None)
    quant = consumer.precision_abi.value.activation_quant_mode if consumer.precision_abi.present else "none"
    has_quant = any(op.family in _QUANT_FAMILIES for op in chain)
    abi_id = "add_rmsnorm"
    if has_quant:
        abi_id = norm_quant_abi_symbol(quant == "dynamic_mx32")
    return _build_fuse_candidate(
        candidate_id=candidate_id, family=family, region_ids=region_ids, chain=chain, ops_by_id=by_id,
        abi_id=abi_id, fusion_tier="K2_epilogue",
        backend_target="tilelang" if spec.backend.startswith("tilelang") else "ascendc",
        ub_peak_bytes=ub.peak_bytes if ub else 0, ub_wall_bytes=ub.capacity_bytes if ub else datapath.usable_bytes("ub"),
        fuse_spec=spec,
    )


def _declared_dsl_witnesses(
    op: OpSpec, region: SemanticRegion, ops: Sequence[OpSpec], datapath: DatapathCapabilitySpec,
    aic: int, aiv: int, family: str, memo: _WitnessCompileMemo | None,
) -> tuple[list[WitnessCandidate], list[WitnessRejection]]:
    candidates: list[WitnessCandidate] = []
    rejections: list[WitnessRejection] = []
    ub_wall = datapath.usable_bytes("ub")
    for index, identifier, problem, members in _dsl_declarations(op):
        chain = _convex_members(ops, members)
        if op.op_id not in members or not chain:
            continue
        kernel = "dsl." + identifier.removeprefix("dsl.").partition(".")[0]
        candidate_id = f"{op.op_id}:{identifier}"
        extra_ub = extra_ws = 0
        aic_budget = min(aic, QSLI_MAX_CUBE_WORKERS) if kernel == QSLI else aic
        if kernel in _LINEAR_ATTN_DSL_KERNELS:
            try:
                wy = _direct_dsl_wy_check(kernel, problem, op, region, datapath, chain)
            except ModelingError as exc:
                reason, detail = _error_code_and_detail(exc)
                rejections.append(WitnessRejection(candidate_id, family, reason, detail, (region.region_id,)))
                continue
            if not wy.passed:
                rejections.append(WitnessRejection(candidate_id, family, wy.reason, wy.detail, (region.region_id,)))
                continue
            extra_ub, extra_ws = wy.owner_ub_bytes, wy.snapshot_ring_bytes
            aic_budget = _select_mega_aic_quota(aic) if kernel == MEGA_KDA else min(aic, KDA_AIC_CORE_LIMIT)
        elif kernel == MQSMLA:
            try:
                contract = _extract_flash_mla_sync_contract(op, datapath, force_flash=True)
            except ModelingError as exc:
                reason, detail = _error_code_and_detail(exc)
                rejections.append(WitnessRejection(candidate_id, family, reason, detail, (region.region_id,)))
                continue
            ok, reason = validate_flash_mla_score_slot_sync(
                is_flash=contract.is_flash, score_slots=contract.score_slots, release_stages=contract.release_stages,
            )
            if not ok:
                rejections.append(WitnessRejection(candidate_id, family, reason, str(contract.score_slots), (region.region_id,)))
                continue
        specs, rejection = _enumerate_dsl_specs(
            problem, datapath, template_id=identifier, aic_budget=aic_budget, aiv_budget=aiv,
            candidate_id=candidate_id, family=family, region_ids=(region.region_id,), all_variants=True,
            compile_memo=memo,
        )
        if rejection is not None:
            rejections.append(rejection)
        refs = tuple(OpRef("atom", member) for member in members)
        tail = chain[-1]
        for spec in specs:
            ub_peak = max(int(spec.ub_peak_bytes), extra_ub)
            if ub_peak > ub_wall:
                rejections.append(WitnessRejection(
                    candidate_id, family, _UB_OVERFLOW_REJECT_REASON, f"{ub_peak}>{ub_wall}", (region.region_id,),
                ))
                continue
            params = (
                TemplateParameter("aic_budget", spec.aic_budget),
                TemplateParameter("aiv_budget", spec.aiv_budget),
                TemplateParameter("declaration", index),
            )
            operation: RewriteOp
            if len(refs) == 1:
                operation = SelectTemplate(refs[0], "K3", spec.kernel_id, params)
            elif tail.ports.retained_ports.present:
                ports = tuple(
                    PortRef(refs[-1], port.port_id.value)
                    for port in tail.ports.retained_ports.value
                )
                boundary = KernelBoundary(spec.kernel_id, refs, (
                    *params, TemplateParameter("declaring_op", op.op_id),
                    TemplateParameter("variant", spec.template_variant),
                ))
                operation = FuseRegion(refs, ports, (boundary,), "K3_dsl_pipeline", backend_target="tilelang",
                                       ub_peak_bytes=ub_peak, ub_wall_bytes=ub_wall)
            else:
                continue
            candidates.append(WitnessCandidate(
                f"{op.op_id}:{spec.kernel_id}", family, (region.region_id,), (operation,), dsl_spec=spec,
                ub_peak_bytes=ub_peak, ub_wall_bytes=ub_wall,
                extra_hbm_workspace_bytes=int(spec.workspace_bytes_total) + extra_ws,
            ))
    return candidates, rejections


def _scenario_ops_and_regions(
    scenario: ResolvedScenario,
    *,
    replica: int | None = None,
    executable: Sequence[RankOps] | None = None,
) -> tuple[tuple[OpSpec, ...], tuple[SemanticRegion, ...], dict[int, dict[str, OpSpec]], int]:
    raw_atomic = executable if executable is not None else scenario.atomic_ops
    ops_by_replica: dict[int, dict[str, OpSpec]] = {}
    for entry in raw_atomic:
        rep_map = ops_by_replica.setdefault(entry.replica, {})
        for op in entry.ops:
            rep_map.setdefault(op.op_id, op)
    if replica is not None:
        active_replica = int(replica)
        selected_map = ops_by_replica.get(active_replica, {})
    elif ops_by_replica:
        active_replica = min(ops_by_replica)
        selected_map = ops_by_replica[active_replica]
    else:
        active_replica = 0
        selected_map = {}
    ops = tuple(selected_map.values())
    regions = tuple(region for region in scenario.semantic_regions if region.replica == active_replica)
    if not regions and ops:
        regions = build_semantic_regions(
            ops,
            parallel=scenario.scenario_contract.parallel.value_or(scenario.case.runtime.parallel),
            quant_plan=scenario.runtime_quant_plan,
            stack_id=scenario.stack_id,
        )
    return ops, regions, ops_by_replica, active_replica


def _attach_candidate_placed_workspaces(
    cand: WitnessCandidate,
    regions_by_id: Mapping[str, SemanticRegion],
    ctx: _WitnessScenarioContext,
    datapath: DatapathCapabilitySpec,
) -> WitnessCandidate:
    """Attach placed ``ResidentGrantEntry`` declarations onto any witness with HBM workspace."""
    if cand.placed_hbm_workspaces or int(cand.extra_hbm_workspace_bytes) <= 0:
        return cand
    target_reps = (
        (ctx.explicit_replica,) if ctx.explicit_replica is not None
        else (tuple(sorted(ctx.ops_by_replica)) or (ctx.active_replica,))
    )
    cand_op_ids = _candidate_operation_op_ids(cand)
    stage = 0
    for rid in cand.region_ids:
        reg = regions_by_id.get(rid)
        if reg is not None:
            stage = int(reg.stage)
            break
    operation = cand.operations[0] if len(cand.operations) == 1 else None
    catalog_target = operation.target if isinstance(operation, SelectTemplate) and operation.target.kind == "atom" else None
    is_catalog = catalog_target is not None
    owner_key = catalog_target.id if catalog_target is not None else cand.candidate_id
    participants = _resolve_stage_participants(stage, target_reps, ctx, datapath)
    if cand_op_ids:
        matched = [p for p in participants if any(oid in p.ops_by_id for oid in cand_op_ids)]
        if matched:
            participants = tuple(matched)
    grants = tuple(
        _make_placed_workspace_grant(
            cand.candidate_id, owner_key, int(cand.extra_hbm_workspace_bytes), p, is_catalog_backing=is_catalog,
        )
        for p in participants
    )
    return replace(cand, placed_hbm_workspaces=grants) if grants else cand


def generate_forward_witness_candidates(
    scenario: ResolvedScenario | ScenarioDossier,
    *,
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    families: Sequence[str] | None = None,
    bottleneck_ops: Mapping[str, float] | None = None,
    base_plan: RewritePlan | None = None,
    replica: int | None = None,
    placed_datapaths: Mapping[tuple[int, int], DatapathCapabilitySpec] | None = None,
    compile_memo: _WitnessCompileMemo | None = None,
    executable: Sequence[RankOps] | None = None,
    site_limit: int | None = None,
) -> tuple[tuple[WitnessCandidate, ...], tuple[WitnessRejection, ...]]:
    """Generate forward executable witness candidates strictly from ``SemanticRegion``s + ``OpSpec``s."""
    if not isinstance(datapath, DatapathCapabilitySpec):
        raise ModelingError(f"witness_datapath_required:{type(datapath).__name__}")
    from mindie_agent.sim.rewrite.oracle import ScenarioDossier, _baseline

    default_bottlenecks: dict[str, float] = {}
    if isinstance(scenario, ScenarioDossier):
        plan_ref = base_plan if base_plan is not None else scenario.mainline_plan
        eff_scenario = _baseline(scenario.handle, plan_ref).scenario
        default_bottlenecks = {row.op_id: row.duration_ms for row in scenario.bottleneck_ops}
    else:
        eff_scenario = scenario
    ops, regions, ops_by_replica, active_replica = _scenario_ops_and_regions(eff_scenario, replica=replica, executable=executable)
    if not ops or not regions:
        return (), ()
    aic = int(aic_budget)
    aiv = int(aiv_budget)
    regions_by_id = {reg.region_id: reg for reg in regions}
    b_map = bottleneck_ops if bottleneck_ops is not None else default_bottlenecks
    eff_memo = compile_memo if compile_memo is not None else _WitnessCompileMemo()
    explicit_rep = None if replica is None else int(replica)
    try:
        scen_ctx = replace(
            _extract_scenario_context(
                eff_scenario,
                regions,
                ops_by_replica=ops_by_replica,
                active_replica=active_replica,
                explicit_replica=explicit_rep,
                placed_datapaths=placed_datapaths,
            ),
            compile_memo=eff_memo,
        )

        if scen_ctx.placement is not None:
            replicas = tuple(ops_by_replica) if explicit_rep is None else (explicit_rep,)
            for rep in replicas:
                stages = {int(op.stage) for op in ops_by_replica[rep].values()}
                stages.update(int(region.stage) for region in regions
                              if any(oid in ops_by_replica[rep] for oid in region.op_ids))
                for stage in sorted(stages):
                    if not scen_ctx.placement.stage_ranks(rep, stage):
                        raise ModelingError(f"witness_stage_ranks_required:{rep}:{stage}")
    except ModelingError as exc:
        return (), (WitnessRejection(
            "scenario_placement", "placement", "witness_physical_placement_invalid", str(exc),
        ),)

    candidates, rejections = _discover_executable_witnesses(
        ops, regions, datapath, aic, aiv, scen_ctx,
        families=families, bottlenecks=b_map, site_limit=site_limit,
    )
    return (
        tuple(_attach_candidate_placed_workspaces(c, regions_by_id, scen_ctx, datapath) for c in candidates),
        tuple(rejections),
    )


def _stream_index_for_name(stream_name: str) -> int:
    low = str(stream_name or MAIN_STREAM).strip().lower()
    if low == MAIN_STREAM:
        return _MAIN_STREAM_INDEX
    return _COMM_STREAM_INDEX if ("comm" in low or "hccl" in low) else _AUX_STREAM_INDEX


def exact_cse_operations(scenario: ResolvedScenario) -> tuple[HoistOrDeduplicate, ...]:
    """Find duplicate pure calls under the same operands, request and placement."""
    duplicates: dict[str, set[str]] = {}
    for entry in scenario.atomic_ops:
        for op in entry.ops:
            rewrite = op.execution.rewrite
            if not rewrite.present or not rewrite.value.pure.value_or(False) or op.link_bytes:
                continue
            signature = canonical_sha256((entry.replica, replace(op, op_id="").semantic_projection()))
            duplicates.setdefault(signature, set()).add(op.op_id)
    return tuple(dict.fromkeys((
        HoistOrDeduplicate(tuple(OpRef("atom", op_id) for op_id in sorted(op_ids)))
        for op_ids in duplicates.values() if len(op_ids) > 1
    ), True))


def whole_block_feasibility(
    scenario: ResolvedScenario,
) -> Iterator[tuple[SemanticRegion, tuple[str, ...], MegaKernelFeasibilityProof]]:
    """Surface representative placed inner proofs for actual attention and expert regions."""
    from itertools import accumulate

    from mindie_agent.sim.prediction.operators.mc2.leaf import prove_megamoe_kernel
    from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import (
        prove_paged_mla_mega_kernel,
        resolve_paged_mla_sync_contract,
    )
    parallel = scenario.case.runtime.parallel
    placement = scenario.case.machine.validate_placement(parallel)
    dies = {die.rank: die for die in scenario.case.machine.dies}
    seen = set()
    for entry in scenario.atomic_ops:
        replica = entry.replica
        by_id = {op.op_id: op for op in entry.ops}
        views = scenario.atomic_step.graph.request_views.get(replica, ())
        offsets = tuple(accumulate((view.logical_q_len for view in views if not view.padding), initial=0))
        for region in scenario.semantic_regions:
            core_ops = tuple(by_id[op_id] for op_id in region.op_ids if op_id in by_id)
            if not core_ops or region.kind not in (*_ATTN_REGION_KINDS, "linear_attention", "moe_block"):
                continue
            block = "ffn" if region.kind == "moe_block" else "attention"
            ops = tuple(
                op for op in entry.ops if op.stage == region.stage and op.layer == region.layer
                and op.execution.lowering.structure_block.text_or() == block
                and op.execution.lowering.structure_role.text_or() != "residual"
            ) or core_ops
            rank = placement.stage_ranks(replica, region.stage)[0]
            path = datapath_for_die(dies[rank])
            key = region.kind, path.signature
            if key in seen:
                continue
            seen.add(key)
            if region.kind == "moe_block":
                rows = next((counts for op in ops if (counts := _op_matrix_group_rows(op))), ())
                essence = scenario.case.runtime.engine_feature_essence
                proof = prove_megamoe_kernel(
                    path, ep=parallel.ep, tp=parallel.tp,
                    sp=essence.present and essence.value.sequence_parallel.enabled,
                    expert_rows=rows, routed_assignments=offsets[-1] * scenario.case.model.top_k,
                )
            elif (paged := next((
                (op, contract.value.geometry.paged.value)
                for op in ops if (contract := op.execution.attention.attention_contract).present
                and contract.value.geometry.paged.present and contract.value.geometry.mla.present
            ), None)) is not None:
                mla, geometry = paged
                sync = resolve_paged_mla_sync_contract(mla, path.aic_count, arch_id=path.arch_id)
                proof = prove_paged_mla_mega_kernel(
                    path, sync, tp=parallel.tp, dcp=parallel.cp, pcp=parallel.pcp,
                    offsets=offsets, real_rows=offsets[-1], page_size=geometry.page_size,
                    page_mapping_verified=False, chunk_order_verified=False, internal_collective_boundaries=(),
                )
            else:
                pools = dict(path.buffers)
                proof = MegaKernelFeasibilityProof(
                    False, 0, pools.get("l1", 0), 0, pools.get("ub", 0), False, False,
                    f"TP{parallel.tp}/DCP{parallel.cp}/PCP{parallel.pcp}", (), False, (), 0,
                    ("attention_whole_region_schedule_unverified",),
                )
            yield region, tuple(op.op_id for op in ops), proof


def _attribute_witness_exposure(step_eval: StepEvaluation) -> tuple[WitnessExposure, ...]:
    """Attribute conserved Stream-0 wall time on ``step_eval`` via ``attribute_stream0_intervals``."""
    wall_ns = max(0, round(float(step_eval.span_ms) * NS_PER_MS))
    if wall_ns == 0:
        return ()
    id_by_occ: dict[OpOccurrence, str] = {}
    occ_label: dict[str, str] = {}
    intervals: list[ObservedInterval] = []
    indexed_rows: list[tuple[str, OperatorSequenceRow]] = []
    for idx, row in enumerate(step_eval.operators):
        if row.start_ms.status != "present" or row.end_ms.status != "present":
            continue
        start_ns = min(wall_ns, max(0, round(float(row.start_ms.value if row.start_ms.status == "present" else None) * NS_PER_MS)))
        end_ns = min(wall_ns, max(start_ns, round(float(row.end_ms.value if row.end_ms.status == "present" else None) * NS_PER_MS)))
        key = str(idx)
        id_by_occ.setdefault(row.occurrence, key)
        occ_label[key] = row.occurrence.op_id
        indexed_rows.append((key, row))
        stream_name = str(row.stream or MAIN_STREAM)
        intervals.append(ObservedInterval(
            occurrence_id=key, stream=stream_name, stream_index=_stream_index_for_name(stream_name),
            start_ns=start_ns, end_ns=end_ns, ordinal=int(row.ordinal),
            label=row.occurrence.op_id, replica=int(row.occurrence.replica),
        ))
    causal_preds = {
        key: preds
        for key, row in indexed_rows
        if (preds := tuple(id_by_occ[pred] for pred in row.predecessors if pred in id_by_occ))
    }
    exposure = attribute_stream0_intervals(intervals, start_ns=0, terminal_ns=wall_ns, causal_preds=causal_preds)
    by_op: dict[str, int] = defaultdict(int)
    for key, dur in exposure.exposed_ns_by_op.items():
        if dur > 0:
            by_op[occ_label[key]] += int(dur)
    if exposure.idle_or_wait_ns > 0:
        by_op["step:wait"] += int(exposure.idle_or_wait_ns)
    return tuple(WitnessExposure(op_id, duration) for op_id, duration in by_op.items())


def _summary_hbm_workspace_bytes(summary: FusedRegionSummary) -> int:
    """Extract exact HBM workspace bytes owned by one ``FusedRegionSummary``."""
    spec = _optional_slot(summary.spec)
    if isinstance(spec, CatlassKernelSpec):
        return max(0, int(spec.workspace_bytes))
    if isinstance(spec, DslKernelSpec):
        return max(0, int(spec.workspace_bytes_total))
    return 0


def _candidate_operation_op_ids(cand: WitnessCandidate) -> tuple[str, ...]:
    """Collect target atom op IDs owned by ``cand`` for workspace placement and interval resolution."""
    op_ids: list[str] = []
    for operation in cand.operations:
        if isinstance(operation, FuseRegion):
            op_ids.extend(ref.id for ref in operation.members if ref.kind == "atom")
        elif isinstance(operation, SelectTemplate) and operation.target.kind == "atom":
            op_ids.append(operation.target.id)
    return tuple(dict.fromkeys(op_ids, True))


def _index_step_op_timings(
    step_eval: StepEvaluation | None,
) -> tuple[dict[tuple[int, str], list[tuple[int, int | None, int | None, int | None]]], dict[tuple[int, str], set[str]]]:
    """Index per-(replica, op_id) intervals and pipeline-owner mappings from ``StepEvaluation``."""
    op_timing: dict[tuple[int, str], list[tuple[int, int | None, int | None, int | None]]] = defaultdict(list)
    member_to_owners: dict[tuple[int, str], set[str]] = defaultdict(set)
    if step_eval is None:
        return op_timing, member_to_owners
    for row in step_eval.operators:
        st_ns = max(0, round(float(row.start_ms.value if row.start_ms.status == "present" else None) * NS_PER_MS)) if row.start_ms.status == "present" else None
        en_ns = max(0, round(float(row.end_ms.value if row.end_ms.status == "present" else None) * NS_PER_MS)) if row.end_ms.status == "present" else None
        op_timing[(int(row.occurrence.replica), str(row.occurrence.op_id))].append((
            int(row.occurrence.stage),
            _optional_slot(row.occurrence.rank),
            st_ns,
            en_ns,
        ))
    for pipe in step_eval.pipelines:
        rep = int(pipe.owner.replica)
        owner_id = str(pipe.owner.op_id)
        for oid in (*pipe.member_op_ids, *pipe.absorbed_source_op_ids):
            member_to_owners[(rep, str(oid))].add(owner_id)
        for m_occ in pipe.member_occurrences:
            member_to_owners[(int(m_occ.replica), str(m_occ.op_id))].add(owner_id)
    return op_timing, member_to_owners


def _resolve_op_set_interval(
    op_ids: Sequence[str],
    reps: set[int],
    op_timing: Mapping[tuple[int, str], Sequence[tuple[int, int | None, int | None, int | None]]],
    member_to_owners: Mapping[tuple[int, str], set[str]],
    *,
    stage: int | None = None,
) -> tuple[int | None, int | None]:
    """Resolve ``[acquire_ns, release_ns)`` covering ``op_ids`` (including fused pipeline owners)."""
    id_set = {str(oid) for oid in op_ids if str(oid)}
    if not id_set:
        return None, None
    starts: list[int] = []
    ends: list[int] = []
    for (rep, oid), rows in op_timing.items():
        if reps and rep not in reps:
            continue
        matched = oid in id_set or any(oid in member_to_owners.get((rep, tid), ()) for tid in id_set)
        if not matched:
            continue
        for row_stage, _, st_ns, en_ns in rows:
            if stage is not None and row_stage != stage:
                continue
            if st_ns is not None:
                starts.append(st_ns)
            if en_ns is not None:
                ends.append(en_ns)
    return (min(starts) if starts else None), (max(ends) if ends else None)


def _summary_placements(summary: FusedRegionSummary) -> tuple[tuple[int | None, int | None, int | None], ...]:
    """Extract distinct placed ``(replica, stage, die_id)`` coordinates from a ``FusedRegionSummary``."""
    sem_work = summary.semantic_work
    coords = tuple(dict.fromkeys(((int(w.replica), int(w.pp_stage), int(w.die)) for w in sem_work), True))
    if coords:
        return coords
    return ((None, None, None),)


@runtime_checkable
class _WorkspaceBacking(Protocol):
    workspace_backing_id: str


@runtime_checkable
class _WorkspaceGeneration(Protocol):
    workspace_generation: int


@runtime_checkable
class _WorkspaceAlias(Protocol):
    workspace_alias_of: str


def _summary_workspace_backing_and_gen(
    summary: FusedRegionSummary,
    rep_scope: int | None,
    stg_scope: int | None,
    die_scope: int | None,
    seen_ws_gids: set[str],
    idx: int,
) -> tuple[str, str, int]:
    scope_parts: list[str] = []
    if rep_scope is not None:
        scope_parts.append(f"r{rep_scope}")
    if stg_scope is not None:
        scope_parts.append(f"s{stg_scope}")
    if die_scope is not None:
        scope_parts.append(f"d{die_scope}")
    scope_suffix = f":{'.'.join(scope_parts)}" if scope_parts else ""
    base_gid = f"workspace:{summary.region_id}{scope_suffix}"
    ws_gid = base_gid if base_gid not in seen_ws_gids else f"{base_gid}#{idx}"
    seen_ws_gids.add(ws_gid)
    backing_id = (summary.workspace_backing_id.strip() or ws_gid) if isinstance(summary, _WorkspaceBacking) else ws_gid
    generation = summary.workspace_generation if isinstance(summary, _WorkspaceGeneration) else 0
    return ws_gid, backing_id, generation


def collect_rewrite_memory_grants(
    *,
    applied: AppliedPlan | None = None,
    region_summaries: Sequence[FusedRegionSummary] = (),
    step_eval: StepEvaluation | None = None,
    extra_workspace_bytes: int = 0,
    extra_grants: Sequence[ResidentGrantEntry] = (),
    candidate_id: str = "",
) -> tuple[ResidentGrantEntry, ...]:
    """Build per-backing ``ResidentGrantEntry`` records for prefetch, SRAM scratch, and HBM workspaces.

    Emits one distinct ``ResidentGrantEntry`` per placed region/workspace preserving its
    backing identity, generation, die placement, and ``[acquire_ns, release_ns)`` lifetime so
    overlapping distinct-backing workspaces sum while sequential non-overlapping
    workspaces reuse and aliased backings bill once.
    """
    op_timing, member_to_owners = _index_step_op_timings(step_eval)
    op_stage = {
        (int(rk.replica), str(op.op_id)): int(op.stage)
        for rk in (applied.executable if applied is not None else ())
        for op in rk.ops
    }
    grants: list[ResidentGrantEntry] = []
    for lease in (applied.prefetch_leases if applied is not None else ()):
        if int(lease.max_bytes) <= 0:
            continue
        rep = int(lease.replica)
        tgt_rows: Sequence[tuple[int, int | None, int | None, int | None]] = op_timing.get((rep, str(lease.target_op)), ())
        anc_rows: Sequence[tuple[int, int | None, int | None, int | None]] = op_timing.get((rep, str(lease.window_anchor_op)), ())
        tgt_stage = tgt_rows[0][0] if tgt_rows else op_stage.get((rep, str(lease.target_op)))
        anc_ends = [r[3] for r in anc_rows if r[3] is not None]
        tgt_ends = [r[3] for r in tgt_rows if r[3] is not None]
        gid = f"prefetch:r{rep}:{lease.edit_id}:{lease.target_op}:{lease.port_name}"
        grants.append(ResidentGrantEntry(
            grant_id=gid, category="prefetch_staging", physical_backing_id=gid, tier=str(lease.pool),
            runtime_bytes=int(lease.max_bytes), allocated_bytes=int(lease.max_bytes), valid_bytes=int(lease.max_bytes),
            lifetime=f"window:{lease.window_anchor_op}->{lease.target_op}", reclaimable=True,
            release_event=str(lease.target_op), replica=Slot.of(rep), stage=Slot.of(tgt_stage) if tgt_stage is not None else EMPTY_SLOT,
            physical_unit_ids=lease.physical_unit_ids,
            acquire_ns=Slot.of(max(anc_ends)) if anc_ends else EMPTY_SLOT,
            release_ns=Slot.of(max(tgt_ends)) if tgt_ends else EMPTY_SLOT,
        ))
    seen_ws_gids: set[str] = set()
    for idx, summary in enumerate(region_summaries):
        match_ids = (str(summary.region_id), *summary.op_ids)
        ws_b = _summary_hbm_workspace_bytes(summary)
        for rep_scope, stg_scope, die_scope in _summary_placements(summary):
            rep_filter = {rep_scope} if rep_scope is not None else set()
            acq_ns, rel_ns = _resolve_op_set_interval(match_ids, rep_filter, op_timing, member_to_owners, stage=stg_scope)
            for pool, peak_b in summary.sram_peaks_bytes:
                if int(peak_b) > 0:
                    gid = f"scratch:{summary.region_id}:{pool}"
                    grants.append(ResidentGrantEntry(
                        grant_id=gid, category="rewrite_scratch", physical_backing_id=gid, tier=str(pool),
                        runtime_bytes=int(peak_b), allocated_bytes=int(peak_b), valid_bytes=int(peak_b),
                        lifetime=f"region:{summary.region_id}", reclaimable=True, release_event=str(summary.region_id),
                        replica=Slot.of(rep_scope) if rep_scope is not None else EMPTY_SLOT, stage=Slot.of(stg_scope) if stg_scope is not None else EMPTY_SLOT, die_id=Slot.of(die_scope) if die_scope is not None else EMPTY_SLOT,
                        acquire_ns=Slot.of(acq_ns) if acq_ns is not None else EMPTY_SLOT, release_ns=Slot.of(rel_ns) if rel_ns is not None else EMPTY_SLOT,
                    ))
            if ws_b > 0:
                ws_gid, backing_id, generation = _summary_workspace_backing_and_gen(
                    summary, rep_scope, stg_scope, die_scope, seen_ws_gids, idx,
                )
                alias_of = summary.workspace_alias_of.strip() if isinstance(summary, _WorkspaceAlias) else ""
                grants.append(ResidentGrantEntry(
                    grant_id=ws_gid, category="rewrite_workspace", physical_backing_id=backing_id,
                    alias_of=alias_of, generation=generation, tier="hbm",
                    runtime_bytes=ws_b, allocated_bytes=ws_b, valid_bytes=ws_b,
                    lifetime=f"region:{summary.region_id}", reclaimable=True, release_event=str(summary.region_id),
                    replica=Slot.of(rep_scope) if rep_scope is not None else EMPTY_SLOT, stage=Slot.of(stg_scope) if stg_scope is not None else EMPTY_SLOT, die_id=Slot.of(die_scope) if die_scope is not None else EMPTY_SLOT,
                    acquire_ns=Slot.of(acq_ns) if acq_ns is not None else EMPTY_SLOT, release_ns=Slot.of(rel_ns) if rel_ns is not None else EMPTY_SLOT,
                ))
    for grant in extra_grants:
        if int(grant.allocated_bytes or grant.runtime_bytes) > 0:
            grants.append(grant)
    extra_ws = max(0, int(extra_workspace_bytes))
    if extra_ws > 0:
        gid = f"witness_workspace:{candidate_id or 'plan'}"
        grants.append(ResidentGrantEntry(
            grant_id=gid, category="rewrite_workspace", physical_backing_id=gid, tier="hbm",
            runtime_bytes=extra_ws, allocated_bytes=extra_ws, valid_bytes=extra_ws,
            lifetime=f"witness:{candidate_id or 'plan'}", reclaimable=False, release_event="",
        ))
    return tuple(grants)


def _resolve_receipt_batch_per_dp(case: Case, seqs: int | tuple[int, ...]) -> int | tuple[int, ...]:
    """Map scalar or per-replica tuple ``StepRequest.sequences`` onto DP batch counts without dropping tuples."""
    if not (isinstance(seqs, (tuple, list)) and seqs):
        return max(0, int(seqs)) if (isinstance(seqs, int) and not isinstance(seqs, bool)) else 1
    per_rep = tuple(max(0, int(s)) for s in seqs)
    dp = max(1, int(case.runtime.parallel.dp))
    if len(per_rep) == dp:
        return per_rep
    if len(set(per_rep)) == 1:
        return per_rep[0]
    if dp == 1:
        return max(per_rep)
    cohorts = CanonicalOriginSpine.resolve_cohorts

    groups = tuple(tuple(int(r) for r in g) for g in cohorts(case.runtime.parallel, case.machine))
    if groups and all(len(g) == len(per_rep) for g in groups):
        by_rep = [0] * dp
        for group in groups:
            for pos, rep in enumerate(group):
                if 0 <= rep < dp:
                    by_rep[rep] = per_rep[pos]
        return tuple(by_rep)
    return tuple(per_rep[rep] if rep < len(per_rep) else per_rep[-1] for rep in range(dp))


def _summary_placed_workspace_keys(
    region_summaries: Sequence[FusedRegionSummary],
) -> set[tuple[int | None, int | None, int | None, str, int]]:
    """Collect placed ``(replica, stage, die_id, physical_backing_id, generation)`` keys covered by summaries."""
    covered: set[tuple[int | None, int | None, int | None, str, int]] = set()
    seen_ws_gids: set[str] = set()
    for idx, summary in enumerate(region_summaries):
        if _summary_hbm_workspace_bytes(summary) <= 0:
            continue
        for rep_scope, stg_scope, die_scope in _summary_placements(summary):
            _, backing_id, generation = _summary_workspace_backing_and_gen(
                summary, rep_scope, stg_scope, die_scope, seen_ws_gids, idx,
            )
            covered.add((rep_scope, stg_scope, die_scope, backing_id, generation))
    return covered


def _case_placement_index(
    case: Case | None,
) -> tuple[dict[tuple[int, int], tuple[tuple[int, int], ...]], dict[tuple[int, int, int], int]]:
    """Build ``(replica, stage) -> ((local_rank, die_id), ...)`` and reverse lookup from ``PhysicalRankMap``."""
    stage_coords: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    phys_to_local: dict[tuple[int, int, int], int] = {}
    if case is None:
        return stage_coords, phys_to_local
    machine = case.machine
    parallel = case.runtime.parallel
    placement = machine.validate_placement(parallel)
    total_reps = max(1, int(parallel.external_dp) * int(parallel.dp))
    for rep in range(total_reps):
        for stg in range(max(1, int(parallel.pp))):
            ranks = placement.stage_ranks(rep, stg)
            coords = tuple((lane, int(placement.die_for_rank(pr).rank)) for lane, pr in enumerate(ranks))
            stage_coords[(rep, stg)] = coords
            for lane, die_id in coords:
                phys_to_local[(rep, stg, die_id)] = lane
    return stage_coords, phys_to_local


def _resolve_op_placements_from_eval(
    op_ids: Sequence[str],
    op_timing: Mapping[tuple[int, str], Sequence[tuple[int, int | None, int | None, int | None]]],
    member_to_owners: Mapping[tuple[int, str], set[str]],
    stage_coords: Mapping[tuple[int, int], tuple[tuple[int, int], ...]],
    *,
    replica_hint: int | None = None,
    stage_hint: int | None = None,
    die_hint: int | None = None,
) -> tuple[tuple[int, int, int | None, int], ...]:
    """Resolve concrete ``(replica, stage, local_rank, die_id)`` placements from ``step_eval`` occurrences."""
    id_set = {str(oid) for oid in op_ids if str(oid)}
    if not id_set:
        return ()
    resolved: list[tuple[int, int, int | None, int]] = []
    seen: set[tuple[int, int, int | None, int]] = set()
    for (rep, oid), rows in op_timing.items():
        if replica_hint is not None and rep != replica_hint:
            continue
        if oid not in id_set and not any(oid in member_to_owners.get((rep, tid), ()) for tid in id_set):
            continue
        for row_stage, occ_rank, _, _ in rows:
            if stage_hint is not None and row_stage != stage_hint:
                continue
            coords = stage_coords.get((rep, row_stage))
            if stage_coords:
                if coords is None or (occ_rank is not None and all(die != occ_rank for _, die in coords)):
                    raise ModelingError(f"witness_occurrence_placement_invalid:{rep}:{row_stage}:{occ_rank}")
                for local_rk, die_id in coords:
                    if die_hint is not None and die_id != die_hint:
                        continue
                    tup = (rep, row_stage, local_rk, die_id)
                    if tup not in seen:
                        seen.add(tup)
                        resolved.append(tup)
            elif occ_rank is not None and (die_hint is None or occ_rank == die_hint):
                unplaced = (rep, row_stage, None, int(occ_rank))
                if unplaced not in seen:
                    seen.add(unplaced)
                    resolved.append(unplaced)
    return tuple(resolved)


def _expand_entry_placements(
    entry: ResidentGrantEntry,
    op_ids: Sequence[str],
    op_timing: Mapping[tuple[int, str], Sequence[tuple[int, int | None, int | None, int | None]]],
    member_to_owners: Mapping[tuple[int, str], set[str]],
    stage_coords: Mapping[tuple[int, int], tuple[tuple[int, int], ...]],
    phys_to_local: Mapping[tuple[int, int, int], int],
) -> tuple[tuple[int, int, int | None, int], ...]:
    """Expand one candidate workspace declaration onto concrete placed ``(replica, stage, rank, die_id)`` tuples."""
    replica = _optional_slot(entry.replica)
    stage = _optional_slot(entry.stage)
    die_id = _optional_slot(entry.die_id)
    if replica is not None and stage is not None and die_id is not None:
        local_rk = _optional_slot(entry.rank)
        placed_lane = phys_to_local.get((replica, stage, die_id))
        if stage_coords and (placed_lane is None or (local_rk is not None and local_rk != placed_lane)):
            raise ModelingError(f"witness_grant_placement_invalid:{replica}:{stage}:{die_id}")
        if local_rk is None:
            local_rk = placed_lane
        return ((replica, stage, local_rk, die_id),)
    if replica is not None and stage is not None:
        coords = stage_coords.get((replica, stage))
        if coords:
            return tuple((replica, stage, lane, physical_id) for lane, physical_id in coords)
    return _resolve_op_placements_from_eval(
        op_ids, op_timing, member_to_owners, stage_coords,
        replica_hint=replica, stage_hint=stage, die_hint=die_id,
    )


def materialize_candidate_workspace_grants(
    records: Sequence[tuple[WitnessCandidate, tuple[str, ...]]],
    region_summaries: Sequence[FusedRegionSummary],
    step_eval: StepEvaluation | None,
    *,
    case: Case | None = None,
) -> tuple[tuple[ResidentGrantEntry, ...], WitnessRejection | None]:
    """Single placed grant materializer serving ladder and standalone forward-witness admission.

    Resolves member IDs through ``step_eval.operators``, fused pipeline owners, and
    ``absorbed_source_op_ids``; preserves ``(replica, stage, rank, die_id)`` and backing
    interval ``[min(start), max(end))`` (whole-step non-reclaimable when placement is known
    but endpoints are unavailable); rejects unknown placement fail-closed instead of emitting
    wildcard grants; deduplicates against summary workspaces strictly by
    ``(replica, stage, die_id, physical_backing_id, generation)``.
    """
    if not records:
        return (), None
    op_timing, member_to_owners = _index_step_op_timings(step_eval)
    try:
        stage_coords, phys_to_local = _case_placement_index(case)
    except ModelingError as exc:
        cand = records[0][0]
        return (), WitnessRejection(cand.candidate_id, cand.family, "witness_physical_placement_invalid",
                                    str(exc), cand.region_ids)
    summary_covered = _summary_placed_workspace_keys(region_summaries)

    merged_by_key: dict[tuple[int, int, int | None, int, str, int], ResidentGrantEntry] = {}
    ordered_keys: list[tuple[int, int, int | None, int, str, int]] = []

    for rec_idx, (cand, raw_op_ids) in enumerate(records):
        op_ids = tuple(raw_op_ids) if raw_op_ids else _candidate_operation_op_ids(cand)
        if cand.placed_hbm_workspaces:
            declarations = cand.placed_hbm_workspaces
        else:
            scalar_ws = max(
                max(0, int(cand.extra_hbm_workspace_bytes)),
                max(0, int(cand.catlass_spec.workspace_bytes)) if cand.catlass_spec is not None else 0,
                max(0, int(cand.dsl_spec.workspace_bytes_total)) if cand.dsl_spec is not None else 0,
            )
            if scalar_ws <= 0:
                continue
            declarations = (ResidentGrantEntry(
                grant_id=f"witness_workspace:{cand.candidate_id}",
                category="rewrite_workspace",
                physical_backing_id=f"witness_workspace:{cand.candidate_id}",
                generation=0,
                tier="hbm",
                runtime_bytes=scalar_ws,
                allocated_bytes=scalar_ws,
                valid_bytes=scalar_ws,
                lifetime=f"witness:{cand.candidate_id}",
            ),)

        for entry in declarations:
            ws_bytes = max(0, int(entry.allocated_bytes or entry.runtime_bytes))
            if ws_bytes <= 0:
                continue
            try:
                placements = _expand_entry_placements(
                    entry, op_ids, op_timing, member_to_owners, stage_coords, phys_to_local,
                )
            except ModelingError as exc:
                return (), WitnessRejection(cand.candidate_id, cand.family, "witness_physical_placement_invalid",
                                            str(exc), cand.region_ids)
            if not placements:
                return (), WitnessRejection(
                    candidate_id=cand.candidate_id,
                    family=cand.family or "memory_gate",
                    reason="witness_workspace_placement_unknown",
                    detail=f"ops={','.join(op_ids)}:backing={entry.physical_backing_id}",
                    region_ids=cand.region_ids,
                )
            gen = int(entry.generation)
            for rep, stg, local_rk, die_id in placements:
                base_backing = entry.physical_backing_id or entry.grant_id
                backing_id = (
                    base_backing if len(placements) == 1
                    else f"{base_backing}:r{rep}.s{stg}.d{die_id}"
                )
                if (rep, stg, die_id, backing_id, gen) in summary_covered:
                    continue
                acq_ns = _optional_slot(entry.acquire_ns)
                rel_ns = _optional_slot(entry.release_ns)
                if acq_ns is None or rel_ns is None or rel_ns <= acq_ns:
                    acq_ns, rel_ns = _resolve_op_set_interval(op_ids, {rep}, op_timing, member_to_owners, stage=stg)
                reclaimable = acq_ns is not None and rel_ns is not None and rel_ns > acq_ns
                mkey = (rep, stg, local_rk, die_id, backing_id, gen)
                existing = merged_by_key.get(mkey)
                if existing is not None:
                    comb_bytes = max(int(existing.allocated_bytes), ws_bytes)
                    ex_recl = existing.reclaimable and reclaimable
                    comb_acq = min(existing.acquire_ns.value, acq_ns) if (ex_recl and existing.acquire_ns.present and acq_ns is not None) else None
                    comb_rel = max(existing.release_ns.value, rel_ns) if (ex_recl and existing.release_ns.present and rel_ns is not None) else None
                    merged_by_key[mkey] = replace(
                        existing,
                        runtime_bytes=comb_bytes,
                        allocated_bytes=comb_bytes,
                        valid_bytes=comb_bytes,
                        reclaimable=bool(comb_acq is not None and comb_rel is not None and comb_rel > comb_acq),
                        release_event=(existing.release_event or str(cand.candidate_id)) if ex_recl else "",
                        acquire_ns=Slot.of(comb_acq) if comb_acq is not None else EMPTY_SLOT,
                        release_ns=Slot.of(comb_rel) if comb_rel is not None else EMPTY_SLOT,
                    )
                    continue
                gid = (
                    entry.grant_id if len(placements) == 1 and rec_idx == 0
                    else f"{entry.grant_id}:r{rep}.s{stg}.d{die_id}" + (f"#{rec_idx}" if rec_idx > 0 else "")
                )
                merged_by_key[mkey] = ResidentGrantEntry(
                    grant_id=gid,
                    category=entry.category or "rewrite_workspace",
                    physical_backing_id=backing_id,
                    alias_of=entry.alias_of,
                    generation=gen,
                    tier=entry.tier or "hbm",
                    runtime_bytes=ws_bytes,
                    allocated_bytes=ws_bytes,
                    valid_bytes=ws_bytes,
                    lifetime=entry.lifetime or f"witness:{cand.candidate_id}",
                    reclaimable=reclaimable,
                    release_event=(entry.release_event or str(cand.candidate_id)) if reclaimable else "",
                    replica=Slot.of(rep),
                    stage=Slot.of(stg),
                    rank=Slot.of(local_rk) if local_rk is not None else EMPTY_SLOT,
                    die_id=Slot.of(die_id),
                    acquire_ns=Slot.of(acq_ns) if reclaimable and acq_ns is not None else EMPTY_SLOT,
                    release_ns=Slot.of(rel_ns) if reclaimable and rel_ns is not None else EMPTY_SLOT,
                )
                ordered_keys.append(mkey)
    return tuple(merged_by_key[k] for k in ordered_keys), None


def _witness_allocation_context_digest(
    plan: RewritePlan, grants: Sequence[ResidentGrantEntry], step_eval: StepEvaluation,
) -> str:
    payload = {
        "plan_sha256": plan_sha256(plan),
        "grants": [grant.to_dict() for grant in grants],
        "ops": [(row.occurrence.replica, row.occurrence.op_id, row.shape, row.dtype) for row in step_eval.operators],
        "pipelines": [
            (p.owner.replica, p.owner.op_id, p.implementation, p.member_op_ids, p.absorbed_source_op_ids)
            for p in step_eval.pipelines
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


_T = TypeVar("_T")


def _optional_slot(slot: Slot[_T]) -> _T | None:
    return slot.value if slot.present else None


class _ReceiptRequest(TypedDict):
    phase: str
    occurrence: str
    extra_grants: Sequence[ResidentGrantEntry]
    allocation_context_digest: str


class _ReceiptMemory(Protocol):
    def resident_memory_receipt(
        self, *, phase: str, occurrence: str, extra_grants: Sequence[ResidentGrantEntry],
        allocation_context_digest: str, sequence_tokens: int | None = None,
        batch_per_dp: int | Sequence[int] = 0, query_tokens: int | None = None,
        request_views: Sequence[RequestView] | None = None,
        request_views_by_replica: Mapping[int, Sequence[RequestView]] | Sequence[Sequence[RequestView]] | None = None,
    ) -> ResidentMemoryReceipt: ...


def _query_witness_memory_receipt(
    mem: _ReceiptMemory,
    case: Case,
    request: StepRequest,
    *,
    lowered_views: Mapping[int, tuple[RequestView, ...]] | None = None,
    grants: Sequence[ResidentGrantEntry] = (),
    occurrence: str = "forward_witness",
    allocation_context_digest: str = "",
) -> ResidentMemoryReceipt:
    ctx_tok = max(0, int(request.context or 0))
    q_tok = max(1, int(request.tokens or 1))
    seq_len = max(1, ctx_tok + q_tok)
    batch_per_dp = _resolve_receipt_batch_per_dp(case, request.sequences)
    raw_by_replica = request.requests_by_replica
    raw_reqs = request.requests
    common: _ReceiptRequest = dict(
        phase=request.phase,
        occurrence=occurrence,
        extra_grants=grants,
        allocation_context_digest=allocation_context_digest,
    )
    dp = max(1, int(case.runtime.parallel.dp))
    if raw_by_replica:
        return mem.resident_memory_receipt(request_views_by_replica=dict(raw_by_replica), **common)
    if raw_reqs:
        return mem.resident_memory_receipt(request_views=tuple(raw_reqs), **common)
    if lowered_views is not None and all(rep in lowered_views for rep in range(dp)):
        return mem.resident_memory_receipt(request_views_by_replica=lowered_views, **common)
    return mem.resident_memory_receipt(sequence_tokens=seq_len, batch_per_dp=batch_per_dp, query_tokens=q_tok, **common)


def _lowered_views_cache_key(
    lowered_views: Mapping[int, tuple[RequestView, ...]] | None,
) -> tuple[tuple[int, tuple[RequestView, ...]], ...] | None:
    return tuple(sorted(lowered_views.items())) if lowered_views is not None else None


@dataclass(frozen=True, slots=True)
class _WitnessMemoryCache:
    """Invocation-scoped cache reusing ``Memory(case)``, ``base_receipt``, and grant receipts across trials."""

    memory_by_case: dict[int, tuple[Case, _ReceiptMemory]] = field(default_factory=dict)
    receipt_by_ctx: dict[
        tuple[int, int, tuple[tuple[int, tuple[RequestView, ...]], ...] | None],
        tuple[Case, StepRequest, Mapping[int, tuple[RequestView, ...]] | None,
              ResidentMemoryReceipt, dict[tuple[ResidentGrantEntry, ...], ResidentMemoryReceipt]],
    ] = field(default_factory=dict)


def _resolve_witness_memory_context(
    cache: _WitnessMemoryCache,
    case: Case,
    request: StepRequest,
    lowered_views: Mapping[int, tuple[RequestView, ...]] | None,
    *,
    occurrence: str = "forward_witness_base",
) -> tuple[_ReceiptMemory, ResidentMemoryReceipt, dict[tuple[ResidentGrantEntry, ...], ResidentMemoryReceipt]]:
    """Construct and cache ``Memory(case)`` once per ``case`` and ``base_receipt`` once per ``(case, request, views)``."""
    case_id = id(case)
    mem_entry = cache.memory_by_case.get(case_id)
    if mem_entry is None:
        mem: _ReceiptMemory = Memory(case)
        cache.memory_by_case[case_id] = (case, mem)
    else:
        mem = mem_entry[1]
    ctx_key = (case_id, id(request), _lowered_views_cache_key(lowered_views))
    entry = cache.receipt_by_ctx.get(ctx_key)
    if entry is None:
        base_receipt = _query_witness_memory_receipt(
            mem,
            case,
            request,
            lowered_views=lowered_views,
            grants=(),
            occurrence=occurrence,
            allocation_context_digest="",
        )
        grants_cache: dict[tuple[ResidentGrantEntry, ...], ResidentMemoryReceipt] = {(): base_receipt}
        entry = (case, request, lowered_views, base_receipt, grants_cache)
        cache.receipt_by_ctx[ctx_key] = entry
    return mem, entry[3], entry[4]


def _reject_oversized_scalar_workspace(
    candidate: WitnessCandidate,
    base_receipt: ResidentMemoryReceipt,
) -> WitnessRejection | None:
    """Reject an unplaced workspace that cannot fit on any die."""
    if candidate.placed_hbm_workspaces or not base_receipt.dies:
        return None
    workspace_bytes = int(candidate.extra_hbm_workspace_bytes)
    max_usable = max(die.usable_hbm_bytes for die in base_receipt.dies)
    if workspace_bytes <= max_usable:
        return None
    return WitnessRejection(
        candidate_id=candidate.candidate_id,
        family=candidate.family or "memory_gate",
        reason="resident_memory_oom",
        detail=f"workspace={workspace_bytes}>max_usable={max_usable}",
        region_ids=candidate.region_ids,
    )


def recompute_witness_memory_receipt(
    case: Case,
    request: StepRequest,
    *,
    plan: RewritePlan,
    applied: AppliedPlan,
    region_summaries: Sequence[FusedRegionSummary],
    step_eval: StepEvaluation,
    extra_workspace_bytes: int = 0,
    extra_grants: Sequence[ResidentGrantEntry] = (),
    lowered_views: Mapping[int, tuple[RequestView, ...]] | None = None,
    candidate_id: str = "",
    family: str = "",
    region_ids: tuple[str, ...] = (),
    occurrence: str = "forward_witness",
    memory_model: _ReceiptMemory | None = None,
    base_receipt: ResidentMemoryReceipt | None = None,
    receipt_cache: dict[tuple[ResidentGrantEntry, ...], ResidentMemoryReceipt] | None = None,
) -> tuple[ResidentMemoryReceipt, WitnessRejection | None]:
    """Gate 4: recompute dynamic ``ResidentMemoryReceipt`` and reject OOM candidates fail-closed."""
    grants = collect_rewrite_memory_grants(
        applied=applied,
        region_summaries=region_summaries,
        step_eval=step_eval,
        extra_workspace_bytes=extra_workspace_bytes,
        extra_grants=extra_grants,
        candidate_id=candidate_id,
    )
    ctx_digest = _witness_allocation_context_digest(plan, grants, step_eval)
    cached: ResidentMemoryReceipt | None = None
    if not grants and base_receipt is not None:
        cached = base_receipt
    elif receipt_cache is not None and grants in receipt_cache:
        cached = receipt_cache[grants]
    if cached is not None:
        occ_str = str(occurrence)
        receipt = (
            cached
            if (cached.occurrence == occ_str and cached.allocation_context_digest == ctx_digest)
            else replace(cached, occurrence=occ_str, allocation_context_digest=ctx_digest)
        )
    else:
        mem = memory_model if memory_model is not None else Memory(case)
        receipt = _query_witness_memory_receipt(
            mem,
            case,
            request,
            lowered_views=lowered_views,
            grants=grants,
            occurrence=occurrence,
            allocation_context_digest=ctx_digest,
        )
        if receipt_cache is not None:
            receipt_cache[grants] = receipt
    for die in receipt.dies:
        if die.historical_peak_bytes > die.usable_hbm_bytes:
            return receipt, WitnessRejection(
                candidate_id=candidate_id or plan_sha256(plan), family=family or "memory_gate",
                reason="resident_memory_oom",
                detail=f"die={die.die_id}:peak={die.historical_peak_bytes}>usable={die.usable_hbm_bytes}",
                region_ids=region_ids,
            )
    return receipt, None


def _is_full_eval_accepted(evaluation: FullPlanEvaluation) -> tuple[bool, str, str]:
    receipt = evaluation.verification
    gates = receipt.gates
    if len(gates) != _REQUIRED_VERIFICATION_GATES or receipt.scope != "full":
        return False, "verification_incomplete", f"gates={len(gates)}:scope={receipt.scope}"
    for gate in gates:
        if not gate.passed:
            return False, str(gate.reason or gate.name or "gate_failed"), str(gate.detail or "")
    return True, "", ""


def evaluate_forward_witnesses(
    dossier: ScenarioDossier,
    candidates: Sequence[WitnessCandidate],
    *,
    primitive_table: PrimitiveTable,
    budget: EvalBudget | None = None,
    base_plan: RewritePlan | None = None,
    max_candidates: int | None = None,
    allow_unbound_formula: bool = False,
) -> ForwardWitnessResult:
    """Evaluate forward witness candidates on the single ``Engine`` + ``ExposedObserver`` + ``ResidentMemoryLedger``."""
    if not isinstance(primitive_table, PrimitiveTable):
        raise ModelingError(f"primitive_table_type_invalid:{type(primitive_table).__name__}")
    from mindie_agent.sim.rewrite.oracle import EvalBudget as _EvalBudget
    from mindie_agent.sim.rewrite.oracle import _baseline, finalize_plan
    from mindie_agent.sim.rewrite.verify import SoundnessInversionError

    from .abi_attribution import tag_discovered_fusions

    eff_budget = budget if budget is not None else _EvalBudget()
    seed_plan = base_plan if base_plan is not None else dossier.mainline_plan
    seed_eval = finalize_plan(
        dossier.handle, seed_plan, budget=eff_budget,
        primitive_table=primitive_table, allow_unbound_formula=bool(allow_unbound_formula),
    )
    seed_scenario = _baseline(dossier.handle, seed_plan).scenario
    tagged, _ = tag_discovered_fusions(
        tuple(c.operations[0] for c in candidates if c.plan is None
              and len(c.operations) == 1 and isinstance(c.operations[0], FuseRegion)),
        scenario=seed_scenario, ops=tuple(op for rank in seed_scenario.atomic_ops for op in rank.ops),
        track="shipping",
    )
    tags = dict(tagged)
    seed_wall_ns = int(seed_eval.wall_ns)
    seed_views = seed_scenario.atomic_step.graph.request_views
    mem_ctx_cache = _WitnessMemoryCache()
    seed_mem, seed_base_receipt, seed_grants_cache = _resolve_witness_memory_context(
        mem_ctx_cache, seed_scenario.case, seed_scenario.step, seed_views, occurrence="witness_identity_base",
    )
    seed_receipt, _ = recompute_witness_memory_receipt(
        seed_scenario.case, seed_scenario.step, plan=seed_plan, applied=seed_eval.applied,
        region_summaries=seed_eval.region_summaries, step_eval=seed_eval.step_eval,
        lowered_views=seed_views, candidate_id="identity_seed", occurrence="witness_identity",
        memory_model=seed_mem, base_receipt=seed_base_receipt, receipt_cache=seed_grants_cache,
    )
    best_plan, best_eval, best_wall_ns, best_receipt = seed_plan, seed_eval, seed_wall_ns, seed_receipt
    best_exposed = _attribute_witness_exposure(seed_eval.step_eval)
    winning_candidate: WitnessCandidate | None = None

    seen_digests: set[str] = {plan_sha256(seed_plan)}
    accepted: list[WitnessCandidate] = []
    rejections: list[WitnessRejection] = []
    evaluated = 0
    limit = len(candidates) if max_candidates is None else max(0, int(max_candidates))

    for cand in candidates:
        if evaluated >= limit:
            break
        try:
            operations = cand.operations
            admitted = tags.get(operations[0]) if len(operations) == 1 and isinstance(operations[0], FuseRegion) else None
            if admitted is not None:
                operations = (admitted,)
            cand_plan = cand.plan if cand.plan is not None else append_witness_operations(
                seed_plan, f"fw_{cand.family}", operations,
            )
            digest = plan_sha256(cand_plan)
        except ModelingError as exc:
            code, detail = _error_code_and_detail(exc)
            rejections.append(WitnessRejection(cand.candidate_id, cand.family, code, detail, cand.region_ids))
            continue
        if digest in seen_digests and cand.extra_hbm_workspace_bytes <= 0 and not cand.placed_hbm_workspaces:
            continue
        seen_digests.add(digest)
        evaluated += 1
        try:
            cand_eval = finalize_plan(
                dossier.handle, cand_plan, budget=eff_budget,
                primitive_table=primitive_table, allow_unbound_formula=bool(allow_unbound_formula),
            )
        except (SoundnessInversionError, TimeoutError):
            raise
        except (ModelingError, ValueError, KeyError) as exc:
            code, detail = _error_code_and_detail(exc)
            rejections.append(WitnessRejection(cand.candidate_id, cand.family, code, detail, cand.region_ids))
            continue

        ok, fail_reason, fail_detail = _is_full_eval_accepted(cand_eval)
        if not ok:
            rejections.append(WitnessRejection(cand.candidate_id, cand.family, fail_reason, fail_detail, cand.region_ids))
            continue

        cand_scen = _baseline(dossier.handle, cand_plan).scenario
        cand_grants, place_rej = materialize_candidate_workspace_grants(
            ((cand, _candidate_operation_op_ids(cand)),),
            cand_eval.region_summaries,
            cand_eval.step_eval,
            case=cand_scen.case,
        )
        if place_rej is not None:
            rejections.append(place_rej)
            continue
        cand_views = cand_scen.atomic_step.graph.request_views
        cand_mem, cand_base_receipt, cand_grants_cache = _resolve_witness_memory_context(
            mem_ctx_cache, cand_scen.case, cand_scen.step, cand_views, occurrence="witness_candidate_base",
        )
        cand_receipt, oom_rej = recompute_witness_memory_receipt(
            cand_scen.case, cand_scen.step, plan=cand_plan, applied=cand_eval.applied,
            region_summaries=cand_eval.region_summaries, step_eval=cand_eval.step_eval,
            extra_grants=cand_grants, lowered_views=cand_views,
            candidate_id=cand.candidate_id, family=cand.family,
            region_ids=cand.region_ids, occurrence="witness_candidate",
            memory_model=cand_mem, base_receipt=cand_base_receipt, receipt_cache=cand_grants_cache,
        )
        if oom_rej is not None:
            rejections.append(oom_rej)
            continue

        accepted.append(cand)
        cand_wall_ns = int(cand_eval.wall_ns)
        if cand_wall_ns < best_wall_ns:
            best_plan, best_eval, best_wall_ns, best_receipt = cand_plan, cand_eval, cand_wall_ns, cand_receipt
            best_exposed = _attribute_witness_exposure(cand_eval.step_eval)
            winning_candidate = cand

    summary_specs = [s.spec.value for s in best_eval.region_summaries if s.spec.present]
    if winning_candidate is not None:
        summary_specs.extend(s for s in (winning_candidate.catlass_spec, winning_candidate.dsl_spec, winning_candidate.fuse_spec) if s is not None)
    dedup_specs = tuple(dict.fromkeys(summary_specs, True))
    return ForwardWitnessResult(
        best_plan=best_plan, best_eval=best_eval, best_wall_ns=best_wall_ns, identity_wall_ns=seed_wall_ns,
        winning_candidate=winning_candidate, memory_receipt=best_receipt, exposed_intervals=best_exposed,
        catlass_specs=tuple(s for s in dedup_specs if isinstance(s, CatlassKernelSpec)),
        dsl_specs=tuple(s for s in dedup_specs if isinstance(s, DslKernelSpec)),
        fuse_specs=tuple(s for s in dedup_specs if isinstance(s, FuseRegionSpec)),
        evaluated_count=evaluated, accepted_candidates=tuple(accepted), rejections=tuple(rejections),
    )


@dataclass(frozen=True, slots=True)
class FusionTerm:
    port: int
    coefficient: int = 1


@dataclass(frozen=True, slots=True)
class FusionValue:
    """Exact integer affine expression over a finite set of storage ports."""

    constant: int = 0
    terms: tuple[FusionTerm, ...] = ()

    def __post_init__(self) -> None:
        if (type(self.constant) is not int
                or any(type(term.port) is not int or term.port < 0
                       or type(term.coefficient) is not int or term.coefficient == 0 for term in self.terms)
                or tuple(sorted({term.port for term in self.terms})) != tuple(term.port for term in self.terms)):
            raise ModelingError("fusion_invalid_finite_expression")

    @property
    def read_ports(self) -> frozenset[int]:
        return frozenset(term.port for term in self.terms)


@dataclass(frozen=True, slots=True)
class FusionGuard:
    """A zero test selecting between two affine assignments."""

    port: int
    when_zero: FusionValue
    otherwise: FusionValue

    def __post_init__(self) -> None:
        if (type(self.port) is not int or self.port < 0 or self.port in self.when_zero.read_ports
                or self.when_zero == self.otherwise):
            raise ModelingError("fusion_invalid_finite_guard")

    @property
    def read_ports(self) -> frozenset[int]:
        return self.when_zero.read_ports | self.otherwise.read_ports | {self.port}


_FusionAssignment = FusionValue | FusionGuard


@dataclass(frozen=True, slots=True)
class FusionWrite:
    port: int
    value: _FusionAssignment


@dataclass(frozen=True, slots=True)
class FusionCheckpoint:
    site: LogicalNodeKey
    writes: tuple[FusionWrite, ...] = ()
    effects: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FusionPortEdge:
    producer: LogicalNodeKey
    consumer: LogicalNodeKey
    port: int
    version: int
    observer: int


@dataclass(frozen=True, slots=True)
class FusionOrderEdge:
    producer: LogicalNodeKey
    consumer: LogicalNodeKey
    kind: Literal["effect", "synchronization"]
    identity: str


@dataclass(frozen=True, slots=True)
class FusionObserver:
    site: LogicalNodeKey
    port: int


@dataclass(frozen=True, slots=True)
class ValidAliasWitness:
    site: LogicalNodeKey
    out_port: int
    original_port: int
    original_producer: LogicalNodeKey
    original_version: int
    real_port: int
    real_producer: LogicalNodeKey
    real_version: int | None


@dataclass(frozen=True, slots=True)
class ValidFoldWitness:
    site: LogicalNodeKey
    out_port: int
    original_port: int
    original_producer: LogicalNodeKey
    original_version: int
    constant: int


@dataclass(frozen=True, slots=True)
class FusionDeliveryKey:
    producer: LogicalNodeKey
    consumers: tuple[LogicalNodeKey, ...]
    port: int
    version: int
    coherence_domain: ValidatedDomainId


@dataclass(frozen=True, slots=True)
class FusionTransaction:
    transaction_id: str
    key: FusionDeliveryKey
    kind: Literal["read", "write", "spill"]
    bytes: int
    first_use: int
    last_use: int


@dataclass(frozen=True, slots=True)
class FusionResidence:
    residence_id: str
    key: FusionDeliveryKey
    life_lo: int
    life_hi: int
    capacity_bytes: int


@dataclass(frozen=True, slots=True)
class FusionGraph:
    body: tuple[FusionCheckpoint, ...]
    edges: tuple[FusionPortEdge, ...] = ()
    order_edges: tuple[FusionOrderEdge, ...] = ()
    observers: tuple[FusionObserver, ...] = ()
    exports: tuple[int, ...] = ()
    transactions: tuple[FusionTransaction, ...] = ()
    supported_fences: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class FusionWork:
    """Work charged to the replacement kernel by its schedule."""

    write_bytes: int = 0
    spill_bytes: int = 0
    fences: tuple[str, ...] = ()
    dcci: int = 0
    exposed_launches: int = 0

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 0 for n in (self.write_bytes, self.spill_bytes, self.dcci, self.exposed_launches)):
            raise ModelingError("fusion_work_quantity_invalid")


@dataclass(frozen=True, slots=True)
class FusionEquivalenceWitness:
    region: SuperKernelRegionSpec
    checkpoints: tuple[FusionCheckpoint, ...]
    # The original sites outside the region and a fresh quotient vertex.
    quotient_order: tuple[LogicalNodeKey, ...]
    quotient_site: LogicalNodeKey
    crossing_ports: tuple[FusionPortEdge, ...] = ()
    discharged_edges: tuple[FusionPortEdge, ...] = ()
    operand_witnesses: tuple[ValidAliasWitness | ValidFoldWitness, ...] = ()
    transactions: tuple[FusionTransaction, ...] = ()
    added_transactions: tuple[FusionTransaction, ...] = ()
    residences: tuple[FusionResidence, ...] = ()
    work: FusionWork = FusionWork()
    compiler_receipt: SuperKernelAdmissionEvidence | None = None
    precision_budget: int = 0


@dataclass(frozen=True, slots=True)
class _FusionSelect:
    test: _FusionScalar
    when_zero: _FusionScalar
    otherwise: _FusionScalar


@dataclass(frozen=True, slots=True)
class _FusionCoefficient:
    atom: int | _FusionSelect
    coefficient: int


@dataclass(frozen=True, slots=True)
class _FusionScalar:
    constant: int = 0
    terms: frozenset[_FusionCoefficient] = frozenset()

    def within(self, other: _FusionScalar, budget: int) -> bool:
        # Matching symbolic terms cancel identically over all initial states.
        return self.terms == other.terms and abs(self.constant - other.constant) <= budget


_FusionBody = dict[LogicalNodeKey, dict[int, _FusionAssignment]]
_FusionState = dict[int, _FusionScalar]
_DEFAULT_DCCI_PATTERNS = (".*",)


def _fusion_identity(port: int) -> FusionValue:
    return FusionValue(terms=(FusionTerm(port),))


def _fusion_writes(checkpoint: FusionCheckpoint) -> dict[int, _FusionAssignment]:
    writes: dict[int, _FusionAssignment] = {}
    ports: set[int] = set()
    for write in checkpoint.writes:
        if type(write.port) is not int or write.port < 0 or write.port in ports:
            raise ModelingError("fusion_invalid_checkpoint_write")
        ports.add(write.port)
        value = write.value
        identity = _fusion_identity(write.port)
        if isinstance(value, FusionGuard):
            if value.port == write.port and value.when_zero == FusionValue() and value.otherwise == identity:
                continue
        elif not isinstance(value, FusionValue):
            raise ModelingError("fusion_invalid_finite_expression")
        if value != identity:
            writes[write.port] = value
    return writes


def _fusion_eval(value: _FusionAssignment, state: _FusionState) -> _FusionScalar:
    if isinstance(value, FusionGuard):
        test = _fusion_value(state, value.port)
        if not test.terms:
            return _fusion_eval(value.otherwise if test.constant else value.when_zero, state)
        when_zero = _fusion_eval(value.when_zero, state)
        otherwise = _fusion_eval(value.otherwise, state)
        if when_zero == otherwise:
            return when_zero
        return _FusionScalar(terms=frozenset({_FusionCoefficient(_FusionSelect(test, when_zero, otherwise), 1)}))

    constant = value.constant
    coefficients: Counter[int | _FusionSelect] = Counter()
    for term in value.terms:
        operand = _fusion_value(state, term.port)
        constant += term.coefficient * operand.constant
        for part in operand.terms:
            coefficients[part.atom] += term.coefficient * part.coefficient
    return _FusionScalar(constant, frozenset(_FusionCoefficient(atom, n) for atom, n in coefficients.items() if n))


def _fusion_value(state: _FusionState, port: int) -> _FusionScalar:
    value = state.get(port)
    return _FusionScalar(terms=frozenset({_FusionCoefficient(port, 1)})) if value is None else value


def _fusion_reads(writes: Mapping[int, _FusionAssignment]) -> set[int]:
    return {port for expr in writes.values() for port in expr.read_ports}


def _fusion_independent(left: Mapping[int, _FusionAssignment], right: Mapping[int, _FusionAssignment]) -> bool:
    # Finitary pure simultaneous assignments with disjoint Bernstein footprints commute.
    return not (left.keys() & right.keys() or left.keys() & _fusion_reads(right) or right.keys() & _fusion_reads(left))


def _fusion_walk(
    start: set[_T], adjacency: Mapping[_T, set[_T]], allowed: set[_T],
) -> set[_T]:
    visited = set(start)
    pending = list(start)
    while pending:
        neighbors = (adjacency.get(pending.pop(), set()) & allowed) - visited
        visited.update(neighbors)
        pending.extend(neighbors)
    return visited


def _fusion_region_problem(
    members: set[_T], sites: set[_T], arcs: Sequence[tuple[_T, _T]],
) -> Literal["fusion_region_disconnected", "fusion_region_nonconvex"] | None:
    successors: dict[_T, set[_T]] = defaultdict(set)
    neighbors: dict[_T, set[_T]] = defaultdict(set)
    for src, dst in arcs:
        successors[src].add(dst)
        neighbors[src].add(dst)
        neighbors[dst].add(src)
    if _fusion_walk({next(iter(members))}, neighbors, members) != members:
        return "fusion_region_disconnected"
    outside = sites - members
    exits = {dst for src, dst in arcs if src in members and dst in outside}
    reachable = _fusion_walk(exits, successors, outside)
    if any(src in reachable and dst in members for src, dst in arcs):
        return "fusion_region_nonconvex"
    return None


def _fusion_order(
    graph: FusionGraph, witness: FusionEquivalenceWitness, old: _FusionBody, new: _FusionBody,
) -> tuple[tuple[LogicalNodeKey, ...], tuple[FusionPortEdge, ...]]:
    members = set(witness.region.members)
    if not members or len(members) != len(witness.region.members) or not members <= old.keys():
        raise ModelingError("fusion_invalid_region")
    site = witness.quotient_site
    if site in old or len(witness.checkpoints) != len(members) or {c.site for c in witness.checkpoints} != members:
        raise ModelingError("fusion_invalid_checkpoint_membership")
    expected = (old.keys() - members) | {site}
    order = witness.quotient_order
    if len(expected) != len(order) or set(order) != expected:
        raise ModelingError("fusion_invalid_quotient_order")

    old_index = {node: i for i, node in enumerate(old)}
    new_index = {node: i for i, node in enumerate(order)}
    arcs = tuple((e.producer, e.consumer) for e in graph.edges) + tuple(
        (e.producer, e.consumer) for e in graph.order_edges
    )
    if any(src not in old or dst not in old or old_index[src] >= old_index[dst] for src, dst in arcs):
        raise ModelingError("fusion_original_order_not_dag")
    if issue := _fusion_region_problem(members, set(old), arcs):
        raise ModelingError(issue)
    for src, dst in arcs:
        q_src, q_dst = site if src in members else src, site if dst in members else dst
        if q_src != q_dst and new_index[q_src] >= new_index[q_dst]:
            raise ModelingError("fusion_quotient_precedence")

    crossing = tuple(e for e in graph.edges if (e.producer in members) != (e.consumer in members))
    if crossing != witness.crossing_ports:
        raise ModelingError("fusion_crossing_ports_mismatch")
    body_order = tuple(node for q in order for node in (
        tuple(c.site for c in witness.checkpoints) if q == site else (q,)
    ))
    positions = {node: i for i, node in enumerate(body_order)}
    if any(positions[e.producer] >= positions[e.consumer] for e in graph.order_edges):
        raise ModelingError("fusion_effect_or_synchronization_precedence")
    discharged = set(witness.discharged_edges)
    if len(discharged) != len(witness.discharged_edges) or not discharged <= set(graph.edges):
        raise ModelingError("fusion_invalid_edge_discharge")
    for edge in graph.edges:
        src, dst = edge.producer, edge.consumer
        if edge in discharged:
            if (src not in members or dst not in members
                    or edge.port in (_fusion_reads(old[dst]) | _fusion_reads(new[dst]))
                    or not _fusion_independent(old[src], old[dst])
                    or not _fusion_independent(new[src], new[dst])):
                raise ModelingError("fusion_invalid_edge_discharge")
        elif positions[src] >= positions[dst]:
            raise ModelingError("fusion_retained_dependency_reversed")
    old_order = tuple(old)
    if old_order != body_order:
        for index, left_site in enumerate(old_order):
            for right_site in old_order[index + 1:]:
                if positions[left_site] > positions[right_site] and not all(
                    _fusion_independent(left[left_site], right[right_site])
                    for left in (old, new) for right in (old, new)
                ):
                    raise ModelingError("fusion_bernstein_inversion")
    return body_order, crossing


@dataclass(frozen=True, slots=True)
class _FusionReplay:
    before: dict[LogicalNodeKey, _FusionState]
    after: dict[LogicalNodeKey, _FusionState]
    reaching: dict[tuple[LogicalNodeKey, int], LogicalNodeKey]
    final: _FusionState


def _fusion_replay(
    body: _FusionBody, order: tuple[LogicalNodeKey, ...], tracked: Mapping[LogicalNodeKey, set[int]],
) -> _FusionReplay:
    before: dict[LogicalNodeKey, _FusionState] = {}
    after: dict[LogicalNodeKey, _FusionState] = {}
    reaching: dict[tuple[LogicalNodeKey, int], LogicalNodeKey] = {}
    definitions: dict[int, LogicalNodeKey] = {}
    state: _FusionState = {}
    for site in order:
        watched = tracked[site]
        before[site] = {p: state[p] for p in watched if p in state}
        reaching.update(((site, port), definitions[port]) for port in watched if port in definitions)
        state.update({p: _fusion_eval(value, state) for p, value in body[site].items()})
        after[site] = {p: state[p] for p in watched if p in state}
        definitions.update((port, site) for port in body[site])
    return _FusionReplay(before, after, reaching, state)


def _fusion_tracked_ports(
    graph: FusionGraph, witness: FusionEquivalenceWitness, old: _FusionBody, new: _FusionBody,
) -> dict[LogicalNodeKey, set[int]]:
    ports = {site: set(old[site]) | set(new[site]) | _fusion_reads(old[site]) | _fusion_reads(new[site])
             for site in old}
    for edge in graph.edges:
        ports[edge.producer].update((edge.port, edge.observer))
        ports[edge.consumer].update((edge.port, edge.observer))
    for edge in witness.crossing_ports:
        ports[witness.checkpoints[-1].site].add(edge.port)
    for point in graph.observers:
        if point.site not in old:
            raise ModelingError("fusion_observer_site_invalid")
        ports[point.site].add(point.port)
    for proof in witness.operand_witnesses:
        if proof.site not in old:
            raise ModelingError("fusion_original_operand_witness_invalid")
        ports[proof.site].add(proof.original_port)
        if isinstance(proof, ValidAliasWitness):
            ports[proof.site].add(proof.real_port)
    return ports


def _fusion_operands(
    witness: FusionEquivalenceWitness, old: _FusionBody, new: _FusionBody, original: _FusionReplay,
    actual: _FusionReplay, edges: tuple[FusionPortEdge, ...],
) -> None:
    incoming: dict[tuple[LogicalNodeKey, int], set[tuple[LogicalNodeKey, int]]] = defaultdict(set)
    for edge in edges:
        incoming[edge.consumer, edge.port].add((edge.producer, edge.version))
    aliases: set[tuple[LogicalNodeKey, int, int]] = set()
    dropped: set[tuple[LogicalNodeKey, int, int]] = set()
    exact: set[tuple[LogicalNodeKey, int]] = set()
    for proof in witness.operand_witnesses:
        site, out, port = proof.site, proof.out_port, proof.original_port
        key = (site, port)
        binding = (site, out, port)
        actual_output = new[site].get(out)
        realized_reads = actual_output.read_ports if actual_output is not None else frozenset()
        if (site not in witness.region.members or binding in dropped
                or out not in old[site] or port not in old[site][out].read_ports
                or port in realized_reads
                or incoming[key] != {(proof.original_producer, proof.original_version)}
                or any(replay.reaching.get(key) != proof.original_producer for replay in (original, actual))):
            raise ModelingError("fusion_original_operand_witness_invalid")
        if isinstance(proof, ValidAliasWitness):
            real = proof.real_port
            expected = set() if proof.real_version is None else {(proof.real_producer, proof.real_version)}
            if (incoming[site, real] != expected
                    or real not in realized_reads
                    or any(replay.reaching.get((site, real)) != proof.real_producer
                           or _fusion_value(replay.before[site], real) != _fusion_value(replay.before[site], port)
                           for replay in (original, actual))):
                raise ModelingError("fusion_alias_witness_invalid")
            aliases.add((site, out, real))
        elif any(_fusion_value(replay.before[site], port) != _FusionScalar(proof.constant)
                 for replay in (original, actual)):
            raise ModelingError("fusion_fold_witness_invalid")
        dropped.add(binding)
        exact.add((site, out))

    for site in witness.region.members:
        if new[site].keys() - old[site].keys():
            raise ModelingError("fusion_checkpoint_write_footprint")
        before = actual.before[site]
        for port, old_value in old[site].items():
            new_value = new[site].get(port, _fusion_identity(port))
            old_reads = old_value.read_ports
            new_reads = new_value.read_ports if port in new[site] else frozenset()
            if (any((site, port, p) not in aliases for p in new_reads - old_reads)
                    or any((site, port, p) not in dropped for p in old_reads - new_reads)):
                raise ModelingError("fusion_checkpoint_operand_identity")
            budget = 0 if (site, port) in exact else witness.precision_budget
            if not _fusion_eval(new_value, before).within(_fusion_eval(old_value, before), budget):
                raise ModelingError("fusion_checkpoint_fidelity")
            if not _fusion_value(actual.after[site], port).within(
                _fusion_value(original.after[site], port), witness.precision_budget,
            ):
                raise ModelingError("fusion_checkpoint_delta")


def _fusion_publications(
    graph: FusionGraph, witness: FusionEquivalenceWitness, body_order: tuple[LogicalNodeKey, ...],
    crossing: tuple[FusionPortEdge, ...], edges: tuple[FusionPortEdge, ...],
    original: _FusionReplay, actual: _FusionReplay,
) -> None:
    budget = witness.precision_budget
    members = set(witness.region.members)
    for edge in edges:
        src, dst, port = edge.producer, edge.consumer, edge.port
        produced = _fusion_value(actual.after[src], port)
        consumed = _fusion_value(actual.before[dst], port)
        if (not consumed.within(produced, budget)
                or not consumed.within(_fusion_value(original.before[dst], port), budget)
                or not produced.within(_fusion_value(original.after[src], port), budget)
                or original.reaching.get((dst, port)) != src or actual.reaching.get((dst, port)) != src):
            raise ModelingError("fusion_edge_operand_mismatch")
        if src in members and dst in members and not _fusion_value(actual.after[dst], edge.observer).within(
            _fusion_value(original.after[dst], edge.observer), budget,
        ):
            raise ModelingError("fusion_internal_observer_mismatch")
    points: dict[LogicalNodeKey, list[FusionObserver]] = defaultdict(list)
    for point in (*graph.observers, *(FusionObserver(e.producer, e.observer) for e in crossing)):
        points[point.site].append(point)
    old_nodes = {c.site: c for c in graph.body}
    new_nodes = old_nodes | {c.site: c for c in witness.checkpoints}

    def trace(
        nodes: Mapping[LogicalNodeKey, FusionCheckpoint], order: Sequence[LogicalNodeKey], replay: _FusionReplay,
    ) -> tuple[tuple[LogicalNodeKey, str | FusionObserver, _FusionScalar], ...]:
        events: list[tuple[LogicalNodeKey, str | FusionObserver, _FusionScalar]] = []
        for site in order:
            events.extend((site, effect, _FusionScalar()) for effect in nodes[site].effects)
            events.extend((site, obs, _fusion_value(replay.after[site], obs.port)) for obs in points[site])
        return tuple(events)

    old_trace = trace(old_nodes, tuple(old_nodes), original)
    new_trace = trace(new_nodes, body_order, actual)
    if len(old_trace) != len(new_trace) or any(
        (u, a) != (v, b) or not x.within(y, budget)
        for (u, a, x), (v, b, y) in zip(old_trace, new_trace, strict=True)
    ):
        raise ModelingError("fusion_observer_or_effect_trace_mismatch")
    done = actual.after[witness.checkpoints[-1].site]
    for edge in crossing:
        replacement = done if edge.producer in members else actual.after[edge.producer]
        if not _fusion_value(replacement, edge.port).within(_fusion_value(original.after[edge.producer], edge.port), budget):
            raise ModelingError("fusion_crossing_publication_mismatch")
    for port in (*graph.exports, *(e.observer for e in crossing)):
        if not _fusion_value(actual.final, port).within(_fusion_value(original.final, port), budget):
            raise ModelingError("fusion_final_export_mismatch")


def _fusion_work(graph: FusionGraph, witness: FusionEquivalenceWitness) -> FusionWork:
    old = {tx.transaction_id: tx for tx in graph.transactions}
    new = {tx.transaction_id: tx for tx in witness.transactions}
    added = {tx.transaction_id: tx for tx in witness.added_transactions}
    gone = {w.transaction_id: w for w in witness.region.eliminations}
    if (len(old) != len(graph.transactions) or len(new) != len(witness.transactions)
            or len(added) != len(witness.added_transactions) or len(gone) != len(witness.region.eliminations)
            or old.keys() & added.keys() or old.keys() - new.keys() != gone.keys()
            or (old | added) != (new | {key: old[key] for key in gone})):
        raise ModelingError("fusion_transaction_conservation")
    members = set(witness.region.members)
    sites = {c.site for c in graph.body}
    for tx in (*old.values(), *added.values()):
        if (any(type(n) is not int or n < 0 for n in (tx.first_use, tx.last_use, tx.bytes, tx.key.port, tx.key.version))
                or tx.first_use > tx.last_use
                or tx.key.producer not in sites or not set(tx.key.consumers) <= sites):
            raise ModelingError("fusion_transaction_invalid")
    if any(tx.key.producer not in members for tx in added.values()):
        raise ModelingError("fusion_added_transaction_outside_region")
    residences = {r.residence_id: r for r in witness.residences}
    if len(residences) != len(witness.residences):
        raise ModelingError("fusion_duplicate_residence")
    occupancy: dict[str, Counter[int]] = defaultdict(Counter)
    for identity, eliminated in gone.items():
        tx = old[identity]
        residence = residences.get(eliminated.replacement_residence_id)
        if (residence is None or residence.key != tx.key or tx.key.producer not in members
                or any(type(n) is not int for n in (residence.life_lo, residence.life_hi, residence.capacity_bytes))
                or not set(tx.key.consumers) <= members
                or not 0 <= residence.life_lo <= eliminated.life_lo <= tx.first_use
                <= tx.last_use <= eliminated.life_hi <= residence.life_hi
                or not 0 <= tx.bytes == eliminated.bytes <= eliminated.capacity_bytes == residence.capacity_bytes
                or eliminated.version != tx.key.version or not eliminated.producer.present
                or eliminated.producer.value != tx.key.producer or eliminated.consumers != tx.key.consumers
                or not eliminated.coherence_domain.present or eliminated.coherence_domain.value != tx.key.coherence_domain):
            raise ModelingError(f"fusion_elimination_witness_invalid:{identity}")
        occupancy[residence.residence_id][eliminated.life_lo] += tx.bytes
        occupancy[residence.residence_id][eliminated.life_hi + 1] -= tx.bytes
    for identity, events in occupancy.items():
        used = 0
        for time in sorted(events):
            used += events[time]
            if used > residences[identity].capacity_bytes:
                raise ModelingError(f"fusion_residence_overcommitted:{identity}")

    fences = tuple(e.identity for e in graph.order_edges if e.kind == "synchronization"
                   and (e.producer in members or e.consumer in members))
    if not set(fences) <= graph.supported_fences:
        raise ModelingError("fusion_unsupported_barrier")
    region, receipt = witness.region, witness.compiler_receipt
    patterns = region.dcci_after_kernel_end.value_or(_DEFAULT_DCCI_PATTERNS)
    if (patterns != _DEFAULT_DCCI_PATTERNS or region.compiler_receipt_sha256.present or receipt is not None) and (
        receipt is None or not region.compiler_receipt_sha256.present
        or (receipt.region_id, receipt.abi_symbol, receipt.compiler_revision, receipt.compiler_receipt_sha256,
            receipt.dcci_after_kernel_end) != (region.region_id, region.abi_symbol, region.compiler_revision,
                                                region.compiler_receipt_sha256.value, patterns)
    ):
        raise ModelingError("fusion_dcci_compiler_receipt_mismatch")
    try:
        dcci = int(any(fullmatch(pattern, region.abi_symbol) is not None for pattern in patterns))
    except RegexError as exc:
        raise ModelingError("fusion_dcci_pattern_invalid") from exc
    kernel_tx = tuple(tx for tx in new.values() if tx.key.producer in members)
    return FusionWork(
        write_bytes=sum(tx.bytes for tx in kernel_tx if tx.kind == "write"),
        spill_bytes=sum(tx.bytes for tx in kernel_tx if tx.kind == "spill"),
        fences=fences, dcci=dcci, exposed_launches=1,
    )


def verify_fusion_equivalence(graph: FusionGraph, witness: FusionEquivalenceWitness) -> FusionWork:
    """Verify INV-FUSION-EQUIV and return the charged work of the replacement.

    The original graph and the realized program are supplied by lowering. The
    checkpoints are the executable semantic body. Expressions denote exact
    simultaneous integer assignments with zero guards. Symbolic replay checks
    all initial states and computes finite read support from the program itself.
    Effects and fences retain their own identities and causal edges.
    """
    if type(witness.precision_budget) is not int or witness.precision_budget < 0:
        raise ModelingError("fusion_precision_budget_invalid")
    if len(set(graph.edges)) != len(graph.edges) or any(
        type(n) is not int or n < 0 for edge in graph.edges for n in (edge.port, edge.version, edge.observer)
    ):
        raise ModelingError("fusion_invalid_port_edge")
    old = {c.site: _fusion_writes(c) for c in graph.body}
    if len(old) != len(graph.body):
        raise ModelingError("fusion_duplicate_original_site")
    new = old | {c.site: _fusion_writes(c) for c in witness.checkpoints}
    order, crossing = _fusion_order(graph, witness, old, new)
    discharged = set(witness.discharged_edges)
    live = tuple(edge for edge in graph.edges if edge not in discharged)
    tracked = _fusion_tracked_ports(graph, witness, old, new)
    original = _fusion_replay(old, tuple(old), tracked)
    actual = _fusion_replay(new, order, tracked)
    _fusion_operands(witness, old, new, original, actual, live)
    _fusion_publications(graph, witness, order, crossing, live, original, actual)
    expected = _fusion_work(graph, witness)
    if witness.work != expected:
        raise ModelingError("fusion_work_billing_mismatch")
    return expected


__all__ = (
    "PREVIOUS_EDIT_REF",
    "FusionCheckpoint", "FusionDeliveryKey", "FusionEquivalenceWitness", "FusionGraph", "FusionGuard",
    "FusionObserver", "FusionOrderEdge", "FusionPortEdge", "FusionResidence",
    "FusionTerm", "FusionTransaction", "FusionValue", "FusionWork", "FusionWrite",
    "ValidAliasWitness", "ValidFoldWitness", "verify_fusion_equivalence",
    "FlashMlaScoreSlotCheck",
    "ForwardWitnessResult",
    "GroupedGemmTailSplitLegality",
    "LinearAttnWyStateCheck",
    "WitnessCandidate",
    "WitnessExposure",
    "WitnessProvenance",
    "WitnessRejection",
    "append_witness_operations",
    "check_grouped_gemm_tail_split_legality",
    "collect_rewrite_memory_grants",
    "evaluate_forward_witnesses",
    "generate_forward_witness_candidates",
    "materialize_candidate_workspace_grants",
    "recompute_witness_memory_receipt",
    "validate_flash_mla_score_slot_sync",
    "validate_fuse_region_hardware_legality",
    "validate_linear_attn_wy_and_state_equivalence",
    "validate_megamoe_hardware_contract",
)


@dataclass(frozen=True, slots=True)
class GraphAlias:
    """An identity cast whose single input and result are physically identical."""

    kernel: PhysicalKernelOp
    producer_id: str
    producer_port: str


@dataclass(frozen=True, slots=True)
class PhysicalRegionSite:
    """One block occurrence, with its per-rank compute partitions and external cuts."""

    region_id: str
    family: str
    phases: tuple[tuple[PhysicalKernelOp, ...], ...]
    boundaries: tuple[str, ...] = ()
    layouts: tuple[str, ...] = ()
    blocking_reasons: tuple[str, ...] = ()
    inner_proof: MegaKernelFeasibilityProof | None = None

    @property
    def members(self) -> tuple[PhysicalKernelOp, ...]:
        return tuple(kernel for phase in self.phases for kernel in phase)


def identity_cast_aliases(plan: PhysicalKernelPlan) -> tuple[GraphAlias, ...]:
    """Find redundant conversions using the materialized input and output port contracts."""
    result: list[GraphAlias] = []
    for _, kernels in plan.kernels_by_rank:
        by_id = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
        readers = Counter((port.producer_op_id, port.producer_port_name)
                          for kernel in kernels for port in kernel.input_ports)
        for kernel in kernels:
            if not (isinstance(kernel.spec, VectorNormKernelSpec) and kernel.spec.variant == "cast"
                    and len(kernel.input_ports) == len(kernel.output_ports) == 1
                    and not kernel.control_deps and not kernel.stream_overlap.present):
                continue
            incoming, = kernel.input_ports
            outgoing, = kernel.output_ports
            if readers[incoming.producer_op_id, incoming.producer_port_name] != 1 or not readers[
                kernel.occurrence_key[-1], outgoing.port_name
            ]:
                continue
            producer = by_id.get(incoming.producer_op_id)
            if producer is None or producer.stream_id != kernel.stream_id:
                continue
            if replace(incoming, port_name=outgoing.port_name, producer_op_id="", producer_port_name="") != outgoing:
                continue
            if any(alias.kernel.occurrence_key == producer.occurrence_key for alias in result):
                continue
            result.append(GraphAlias(kernel, incoming.producer_op_id, incoming.producer_port_name))
    return tuple(result)


def _physical_cut(kernel: PhysicalKernelOp) -> bool:
    return kernel.spec.kind in {"collective", "moe_dispatch", "aicpu_comm", "host_transfer"} or kernel.hccl_group.present


def _vector_region_leaf(kernel: PhysicalKernelOp, op: OpSpec) -> bool:
    spec = kernel.spec
    semantics = op.semantics.value if op.semantics.present else None
    if (not isinstance(spec, VectorNormKernelSpec) or not spec.vector_terms.present
            or not isinstance(semantics, VectorSemantics) or spec.vector_terms.value != semantics
            or not semantics.terms or not semantics.outputs
            or spec.affine_transfer.present or spec.speculative.present):
        return False
    if any(term.kind == "indexed_move" or term.source_index.present or term.destination_index.present
           for term in semantics.terms):
        return False
    definitions = {name.value: (port.dtype, port.logical_shape) for name, port in semantics.inputs}
    for term in semantics.terms:
        operand_dtype = term.conversion.value.src_dtype.value if term.conversion.present else term.dtype.value
        for index, operand in enumerate(term.operands):
            expected = "bool" if term.kind == "select" and index == 0 else operand_dtype
            if isinstance(operand, str) and definitions[operand][0] != expected:
                return False
        definitions[term.result] = term.output_dtype.value, term.output_shape
    return (
        all(definitions[name.value] == (port.dtype, port.logical_shape) for name, port in semantics.outputs)
        and all(not port.quant_already_materialized and not port.scale_bytes
                for port in (*kernel.input_ports, *kernel.output_ports))
        and Counter((port.dtype, port.logical_shape) for _, port in semantics.inputs)
        == Counter((port.dtype, port.logical_shape) for port in kernel.input_ports)
        and {(port.port_name, port.dtype, port.logical_shape) for _, port in semantics.outputs}
        == {(port.port_name, port.dtype, port.logical_shape) for port in kernel.output_ports}
    )


def _local_region_buffers(kernel: PhysicalKernelOp, op: OpSpec) -> bool:
    rewrite = op.execution.rewrite
    if (op.execution.attention.cache_visible.value_or(False)
            or (rewrite.present and rewrite.value.state_effect.value_or(False))
            or op.ports.output_port_aliases or kernel.control_deps
            or (kernel.stream_overlap.present
                and (kernel.stream_overlap.value.signal_events or kernel.stream_overlap.value.wait_events))):
        return False
    reads = {layout.affine_view.value.alloc_id for layout in kernel.inputs if layout.affine_view.present}
    writes = [layout.affine_view.value.alloc_id for layout in kernel.outputs if layout.affine_view.present]
    return (not reads.intersection(writes) and len(writes) == len(set(writes))
            and all(not layout.affine_view.present or layout.affine_version.present
                    for layout in (*kernel.inputs, *kernel.outputs)))


def _logical_op_for_kernel(specs: Mapping[tuple[int, str], OpSpec], kernel: PhysicalKernelOp) -> OpSpec:
    replica, _, _, op_id = kernel.occurrence_key
    if (replica, op_id) not in specs:
        if op_id.endswith(".aicpu_comm"):
            op_id = op_id.removesuffix(".aicpu_comm")
        elif op_id.endswith(".rope_precompute"):
            op_id = op_id.removesuffix(".rope_precompute")
    return specs[replica, op_id]


def local_physical_regions(
    kernels: Sequence[PhysicalKernelOp], specs: Mapping[tuple[int, str], OpSpec], *, mixed: bool,
) -> Iterator[tuple[PhysicalKernelOp, ...]]:
    """Select serial dependency chains in a shared stream and capture segment."""
    chain: list[PhysicalKernelOp] = []
    for kernel in kernels:
        op = _logical_op_for_kernel(specs, kernel)
        eligible = (
            kernel.occurrence_key[-1] == op.op_id and not op.link_bytes and not _physical_cut(kernel)
            and _local_region_buffers(kernel, op)
            and (_vector_region_leaf(kernel, op) or (
                mixed and kernel.spec.kind == "matrix" and op.semantics.present
                and isinstance(op.semantics.value, LinearSemantics)
            ))
        )
        connected = bool(chain) and kernel.capture_mode == chain[-1].capture_mode and (
            kernel.stream_id == chain[-1].stream_id and all(kernel.occurrence_key[i] == chain[-1].occurrence_key[i] for i in range(3))
            and chain[-1].occurrence_key[-1] in kernel.data_deps
            and op.layer == _logical_op_for_kernel(specs, chain[-1]).layer
        )
        if not eligible or not connected:
            if len(chain) > 1 and (not mixed or any(item.spec.kind == "matrix" for item in chain)
                                   and any(item.spec.kind == "vector_norm" for item in chain)):
                yield tuple(chain)
            chain = []
        if eligible:
            chain.append(kernel)
    if len(chain) > 1 and (not mixed or any(item.spec.kind == "matrix" for item in chain)
                           and any(item.spec.kind == "vector_norm" for item in chain)):
        yield tuple(chain)


_MAX_ATTENTION_COMPUTE_PARTITIONS = 3


def whole_physical_regions(
    scenario: ResolvedScenario, kernels: Sequence[PhysicalKernelOp], specs: Mapping[tuple[int, str], OpSpec],
) -> Iterator[PhysicalRegionSite]:
    """Read complete block slices and partition attention at physical collectives."""
    from mindie_agent.sim.prediction.operators.mc2.leaf import prove_local_megamoe_schedule
    from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import (
        attention_row_layouts,
    )

    parallel = scenario.case.runtime.parallel
    replica, _, rank, _ = kernels[0].occurrence_key
    die = next(die for die in scenario.case.machine.dies if die.rank == rank)
    path = datapath_for_die(die)
    views = scenario.atomic_step.graph.request_views[replica]
    block_kind = {
        (region.stage, region.layer, "ffn" if region.kind == "moe_block" else "attention"): region.kind
        for region in scenario.semantic_regions
        if region.kind in (*_ATTN_REGION_KINDS, "linear_attention", "moe_block")
    }
    blocks: defaultdict[tuple[int, int, str], list[PhysicalKernelOp]] = defaultdict(list)
    for kernel in kernels:
        op = _logical_op_for_kernel(specs, kernel)
        lowering = op.execution.lowering
        block_key = (op.stage, op.layer, lowering.structure_block.text_or())
        if block_key in block_kind and lowering.structure_role.text_or() != "residual":
            blocks[block_key].append(kernel)

    for (stage, layer, block), members in blocks.items():
        region_id = f"r{replica}:s{stage}:l{layer}:{block}"
        kind = block_kind[stage, layer, block]
        cuts = tuple(kernel.occurrence_key[-1] for kernel in members if _physical_cut(kernel))
        partitions: list[tuple[PhysicalKernelOp, ...]] = []
        current: list[PhysicalKernelOp] = []
        for member in members:
            if _physical_cut(member):
                if current:
                    partitions.append(tuple(current))
                    current = []
            else:
                current.append(member)
        if current:
            partitions.append(tuple(current))
        if not partitions:
            continue
        layouts: tuple[str, ...] = ()
        reasons: tuple[str, ...] = ()
        proof = None
        if kind == "moe_block":
            proof = prove_local_megamoe_schedule(path, tuple(kernel.spec for kernel in members),
                                                ep=parallel.ep, tp=parallel.tp, boundaries=cuts)
            reasons = proof.blocking_reasons
            layouts = proof.supported_layouts
        else:
            attention = tuple(kernel for kernel in members if isinstance(kernel.spec, AttentionKernelSpec)
                              and not kernel.spec.prolog.present)
            if attention:
                kind = "latent_attention" if any(isinstance(kernel.spec, AttentionKernelSpec) and kernel.spec.mla.present for kernel in attention) else "softmax_attention"
            layouts = attention_row_layouts(
                tuple(kernel.spec for kernel in members), views,
                declared_sequences=tuple(
                    tuple((entry.query, entry.context - entry.query) for entry in
                          _logical_op_for_kernel(specs, kernel).execution.attention.sequences)
                    for kernel in attention
                ),
            )
            if not layouts:
                reasons = ("attention_row_layout_unverified",)
            if not (parallel.tp % parallel.cp == 0 and len(partitions) <= _MAX_ATTENTION_COMPUTE_PARTITIONS):
                reasons = (*reasons, "attention_collective_partition_limit")
        if any(len({(kernel.stream_id, kernel.capture_mode) for kernel in phase}) > 1 for phase in partitions):
            reasons = (*reasons, "whole_region_cross_stream_or_capture_boundary")
        yield PhysicalRegionSite(region_id, kind, tuple(partitions), cuts, layouts, reasons, proof)
