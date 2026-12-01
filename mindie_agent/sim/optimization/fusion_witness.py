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
  builders across an extensible family registry.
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
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from fractions import Fraction
from math import prod
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal

from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.primitives.tilelang import try_load_tilelang_calibration
from mindie_agent.sim.rewrite.apply import ResolvedScenario, has_illegal_cross_precision_merge
from mindie_agent.sim.rewrite.catalog_replay import (
    _CATLASS_FIELDS,
    _convex_members,
    _dsl_declarations,
    _encode_spec_value,
    _resolve_catlass_precisions,
    _weight_allocation_id,
    _weight_backing_offset,
    _weight_backing_version,
    streamk_crossing_partials,
)
from mindie_agent.sim.rewrite.schema import (
    Edit,
    FuseRegion,
    KernelBoundary,
    OpRef,
    PortRef,
    RewritePlan,
    SelectTemplate,
    plan_sha256,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import ArchId, DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.hardware import PhysicalRankMap
from mindie_agent.sim.schema.memory import ResidentGrantEntry, ResidentMemoryReceipt
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import OpSpec, control_dependency_names
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.physical_mechanisms import MAIN_STREAM
from mindie_agent.sim.schema.scenario import (
    ResolvedLayerGeometry,
    RuntimeQuantPlan,
    resolve_layer_geometry,
)
from mindie_agent.sim.schema.step import StepEvaluation, StepRequest
from mindie_agent.sim.schema.subgraphs import SemanticRegion
from mindie_agent.sim.schema.workload import RequestView, commit_tokens_for_view

from .dual_bound import NS_PER_MS

Memory = CanonicalOriginSpine.Memory
build_semantic_regions = CanonicalOriginSpine.build_semantic_regions
MX_DTYPES = CanonicalOriginSpine.MX_DTYPES
QuantGroupedTiling = CanonicalOriginSpine.QuantGroupedTiling
plan_quant_grouped = CanonicalOriginSpine.plan_quant_grouped
LINEAR_DEFAULT_KEY_TILE = CanonicalOriginSpine.DEFAULT_KEY_TILE
LINEAR_DEFAULT_VALUE_TILE = CanonicalOriginSpine.DEFAULT_VALUE_TILE
LINEAR_DIAG_BLOCK_WIDTH = CanonicalOriginSpine.DIAG_BLOCK_WIDTH
LINEAR_FP32_BYTES = CanonicalOriginSpine.FP32_BYTES
RECOVER_SSM_FAMILIES = CanonicalOriginSpine.RECOVER_SSM_FAMILIES
LINEAR_SYNC_SCRATCH_BYTES = CanonicalOriginSpine.SYNC_SCRATCH_BYTES
LinearAttentionContract = CanonicalOriginSpine.LinearAttentionContract
WyChunkWork = CanonicalOriginSpine.WyChunkWork
analyze_state_residency = CanonicalOriginSpine.analyze_state_residency
build_recover_ssm_commit = CanonicalOriginSpine.build_recover_ssm_commit
build_recover_ssm_verify = CanonicalOriginSpine.build_recover_ssm_verify
check_linear_attn_physical_feasibility = CanonicalOriginSpine.check_linear_attn_physical_feasibility
compute_wy_chunk_work = CanonicalOriginSpine.compute_wy_chunk_work
GDN_CHUNK32_TOKENS = CanonicalOriginSpine.GDN_CHUNK32_TOKENS
GDN_CHUNK64_TOKENS = CanonicalOriginSpine.GDN_CHUNK64_TOKENS
GDN_HEAD_DIM_K = CanonicalOriginSpine.GDN_HEAD_DIM_K
can_run_gdn_chunk32 = CanonicalOriginSpine.can_run_gdn_chunk32
can_run_gdn_chunk64 = CanonicalOriginSpine.can_run_gdn_chunk64
MIN_WY_SPECULATIVE_TOKENS = CanonicalOriginSpine.MIN_WY_SPECULATIVE_TOKENS
_gmm2_in_dim = CanonicalOriginSpine._gmm2_in_dim
_mx_row_bytes = CanonicalOriginSpine._mx_row_bytes
canonical_megamoe_activation = CanonicalOriginSpine.canonical_megamoe_activation
check_megamoe_physical_feasibility = CanonicalOriginSpine.check_megamoe_physical_feasibility
DENSE_MAX_PHYSICAL_HEADS = CanonicalOriginSpine.DENSE_MAX_PHYSICAL_HEADS
DSL_FLASH_ABI = CanonicalOriginSpine.DSL_FLASH_ABI
DSL_MQS_ABI = CanonicalOriginSpine.DSL_MQS_ABI
FIA_ABI = CanonicalOriginSpine.FIA_ABI
FLASH_ABI = CanonicalOriginSpine.FLASH_ABI
MQS_ABI = CanonicalOriginSpine.MQS_ABI
MQS_ABIS = CanonicalOriginSpine.MQS_ABIS
resolve_paged_mla_native_abi = CanonicalOriginSpine.resolve_paged_mla_native_abi
PAGED_MLA_BUFFERS = CanonicalOriginSpine.BUFFERS
FIA_MLA_REQUIRED_RELEASE_STAGES = CanonicalOriginSpine.FIA_MLA_REQUIRED_RELEASE_STAGES
FIA_MLA_REQUIRED_SCORE_SLOTS = CanonicalOriginSpine.FIA_MLA_REQUIRED_SCORE_SLOTS
FLASH_MLA_BUFFERS = CanonicalOriginSpine.FLASH_BUFFERS
FLASH_HEAD_TILE = CanonicalOriginSpine.FLASH_HEAD_TILE
FLASH_KEY_TILE = CanonicalOriginSpine.FLASH_KEY_TILE
FLASH_MLA_RELEASE_STAGES = CanonicalOriginSpine.FLASH_MLA_RELEASE_STAGES
FLASH_MLA_REQUIRED_SCORE_SLOTS = CanonicalOriginSpine.FLASH_MLA_REQUIRED_SCORE_SLOTS
PAGED_MLA_HEAD_TILE = CanonicalOriginSpine.HEAD_TILE
PAGED_MLA_KEY_TILE = CanonicalOriginSpine.KEY_TILE
PagedMlaSyncContract = CanonicalOriginSpine.PagedMlaSyncContract
check_flash_mla_physical_feasibility = CanonicalOriginSpine.check_flash_mla_physical_feasibility
resolve_paged_mla_sync_contract = CanonicalOriginSpine.resolve_paged_mla_sync_contract
Stage = CanonicalOriginSpine.Stage
ObservedInterval = CanonicalOriginSpine.ObservedInterval
attribute_stream0_intervals = CanonicalOriginSpine.attribute_stream0_intervals
LiveBufferSpec = CanonicalOriginSpine.LiveBufferSpec
TileInfeasibleError = CanonicalOriginSpine.TileInfeasibleError
TileShape = CanonicalOriginSpine.TileShape
CatlassProblem = CanonicalOriginSpine.CatlassProblem
build_catlass_problem_from_op = CanonicalOriginSpine.build_catlass_problem_from_op
dtype_name = CanonicalOriginSpine.dtype_name
CatlassKernelSpec = CanonicalOriginSpine.CatlassKernelSpec
DslKernelSpec = CanonicalOriginSpine.DslKernelSpec
EdgeRouteBinding = CanonicalOriginSpine.EdgeRouteBinding
FuseRegionSpec = CanonicalOriginSpine.FuseRegionSpec
SemanticWorkItem = CanonicalOriginSpine.SemanticWorkItem
TemplateLoweringResult = CanonicalOriginSpine.TemplateLoweringResult
TensorRangeObligation = CanonicalOriginSpine.TensorRangeObligation
ceil_div = CanonicalOriginSpine.ceil_div
ATTN_RES = CanonicalOriginSpine.ATTN_RES
COMMIT_KDA = CanonicalOriginSpine.COMMIT_KDA
FLASH_KDA = CanonicalOriginSpine.FLASH_KDA
KDA_AIC_CORE_LIMIT = CanonicalOriginSpine.KDA_AIC_CORE_LIMIT
KDA_CHUNK = CanonicalOriginSpine.KDA_CHUNK
KDA_HEAD_DIM = CanonicalOriginSpine.KDA_HEAD_DIM
MEGA_AIC_QUOTAS = CanonicalOriginSpine.MEGA_AIC_QUOTAS
MEGA_KDA = CanonicalOriginSpine.MEGA_KDA
MLA_KV_LORA_DIM = CanonicalOriginSpine.MLA_KV_LORA_DIM
MLA_PROLOG = CanonicalOriginSpine.MLA_PROLOG
MQSMLA = CanonicalOriginSpine.MQSMLA
QSLI = CanonicalOriginSpine.QSLI
QSLI_MAX_CUBE_WORKERS = CanonicalOriginSpine.QSLI_MAX_CUBE_WORKERS
CommitRecurrentKdaProblem = CanonicalOriginSpine.CommitRecurrentKdaProblem
FlashKdaProblem = CanonicalOriginSpine.FlashKdaProblem
MegaRecurrentKdaProblem = CanonicalOriginSpine.MegaRecurrentKdaProblem
build_commit_recurrent_kda_problem_from_region = CanonicalOriginSpine.build_commit_recurrent_kda_problem_from_region
build_flash_kda_problem_from_region = CanonicalOriginSpine.build_flash_kda_problem_from_region
build_mega_recurrent_kda_problem_from_region = CanonicalOriginSpine.build_mega_recurrent_kda_problem_from_region
build_mla_prolog_problem_from_region = CanonicalOriginSpine.build_mla_prolog_problem_from_region
build_mqsmla_problem_from_region = CanonicalOriginSpine.build_mqsmla_problem_from_region
build_qsli_problem_from_region = CanonicalOriginSpine.build_qsli_problem_from_region
resolve_step_request_views = CanonicalOriginSpine.resolve_step_request_views
compile_fuse_region = CanonicalOriginSpine.compile_fuse_region
validate_live_buffer_owners = CanonicalOriginSpine.validate_live_buffer_owners
builtin_template_catalog = CanonicalOriginSpine.builtin_template_catalog

if TYPE_CHECKING:
    from mindie_agent.sim.rewrite.oracle import EvalBudget, FullPlanEvaluation, ScenarioDossier

PREVIOUS_EDIT_REF = "__prev_edit__"
WITNESS_FAMILY_SIBLING_PROJECTION = "sibling_projection"
WITNESS_FAMILY_NORM_QUANT_EPILOGUE = "norm_quant_epilogue"
WITNESS_FAMILY_MOE_BLOCK = "moe_block"
WITNESS_FAMILY_ATTENTION_MLA_SPARSE = "attention_mla_sparse"
WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM = "linear_attn_recover_ssm"
FORWARD_WITNESS_FAMILIES: tuple[str, ...] = (
    WITNESS_FAMILY_SIBLING_PROJECTION,
    WITNESS_FAMILY_NORM_QUANT_EPILOGUE,
    WITNESS_FAMILY_MOE_BLOCK,
    WITNESS_FAMILY_ATTENTION_MLA_SPARSE,
    WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM,
)

_GEMM_SHAPE_RANK = 3
_FP32_UPCAST_BYTES = 4
_DEFAULT_ALIGNMENT_BYTES = 32
_DOUBLE_BUFFER_RING_DEPTH = 2
_SINGLE_BUFFER_RING_DEPTH = 1
_MAX_CATLASS_TEMPLATES_PER_SITE = 4
_STREAMK_MAX_WAVES = 4
_MAX_FAMILY_CANDIDATES = 16
_MAX_MOE_K2_TEMPLATES_PER_SITE = 2
_REQUIRED_VERIFICATION_GATES = 5
_MAIN_STREAM_INDEX = 0
_AUX_STREAM_INDEX = 1
_COMM_STREAM_INDEX = 2
_UB_OVERFLOW_REJECT_REASON = "ub_capacity_overflow"

_ARCH35_ID = ArchId("npu_arch_3510")
_ARCH35_MX_GMM_ABI = "aclnnGroupedMatmulSwigluMxQuant"
_GROUPED_SWIGLU_V2_ABI = "aclnnGroupedMatmulSwigluQuantV2"
_MOE_SWIGLU_QUANT_ABI = "aclnnSwiGluQuant"
_MOE_SITU_QUANT_ABI = "aclnnDequantSituQuant"
_MOE_MEGAMOE_ABI = "aclnnMegaMoe"
_MOE_FUSED_GMM_ACT_ABI = "FusedGroupedMatmulActivation"
_MOE_COLLECTIVE_FAMILIES = frozenset({"alltoall", "alltoallv", "allgather", "reduce_scatter", "allreduce"})
_MOE_PROTECTED_EFFECTS = frozenset({"moe_weighted_unpermute", "moe_ep_dispatch", "moe_ep_combine"})
_MOE_TIER_ACT_QUANT = 0
_MOE_TIER_K2 = 1
_MOE_TIER_MEGAMOE = 2
_MOE_TIER_GROUPED_ACT = 3

_ATTENTION_DSL_KERNELS = frozenset({MLA_PROLOG, QSLI, MQSMLA, ATTN_RES})
_FLASH_MLA_SPLIT_STATS_SCALARS = 16
_ATTN_REGION_KINDS = frozenset({"softmax_attention", "latent_attention"})
_FLASH_MLA_ABIS = frozenset({FLASH_ABI, DSL_FLASH_ABI})
_ATTENTION_PREPROCESS_FAMILIES = frozenset({
    "rotary", "cache_store", "kv_cache_write", "qkv_preprocess",
    "rmsnorm", "layernorm", "quantize", "cast", "elementwise",
})
_ATTENTION_CORE_FAMILIES = frozenset({
    "attention", "compressed_attention", "attention_qk", "attention_softmax",
    "attention_pv", "attention_merge", "dcp_logsumexp_attention_update", "mla",
})
_INDEXER_FAMILIES = frozenset({
    "indexer", "lightning_indexer", "pooled_indexer", "index_pool",
    "index_projection", "indexer_slot_manage", "key_pool", "topk",
})
_MLA_PROLOG_ABI = "aclnnMlaPrologV4WeightNz"
_MLA_PROLOG_V3_ABI = "aclnnMlaPrologV3"
_QSLI_FUSED_ABI = "aclnnQuantSparseLightningIndexer"
_FLASH_ATTN_FUSED_ABI = "aclnnFlashAttentionScore"
_QKV_PREPROCESS_FUSED_ABI = "FusedAttentionPreprocess"
_ATTN_EPILOGUE_FUSED_ABI = "FusedAttentionEpilogue"
_ATTN_TIER_RANK_DSL = 0
_ATTN_TIER_RANK_MLA = 1
_ATTN_TIER_RANK_SPARSE = 2
_ATTN_TIER_RANK_PREPROCESS = 3

_LINEAR_ATTN_REGION_KINDS = frozenset({"linear_attention", "speculative_control"})
_LINEAR_ATTN_DSL_KERNELS = frozenset({FLASH_KDA, MEGA_KDA, COMMIT_KDA})
_LINEAR_ATTN_CORE_FAMILIES = frozenset({
    "gdn", "gdn_gating", "gdn_output", "gdn_prepare", "gdn_state",
    "kda", "kda_prefill", "kda_recurrent", "recurrent_local",
    "recurrent_output", "recurrent_scan", "recurrent_vector", "triangular_solve",
})
_LINEAR_ATTN_CONV_FAMILIES = frozenset({
    "causal_conv1d", "causal_conv1d_fn", "short_convolution", "conv_state_copy",
})
_LINEAR_ATTN_NORM_GATE_FAMILIES = frozenset({"norm_gate", "elementwise", "cast", "rmsnorm"})
_RECOVER_SSM_OP_FAMILIES = frozenset({"recover_ssm", "acceptance", "token_commit"})
_RECOVER_SSM_SPEC_STAGES = frozenset({"commit_intent", "commit", "state_publish", "plan", "conv_compact"})
_LINEAR_STATE_SLOT_KINDS = frozenset({"linear_conv_recurrent", "recover_ssm_ring"})
_LINEAR_ATTN_AUTO_WY_FLOPS = -1
_LINEAR_TIER_RANK_DSL = 0
_LINEAR_TIER_RANK_RECOVER_SSM = 1
_LINEAR_TIER_RANK_GDN_WY = 2
_LINEAR_TIER_RANK_NORM_GATE = 3
_GDN_CHUNK64_FUSED_ABI = "aclnnChunkGatedDeltaRule"
_GDN_CHUNK32_FUSED_ABI = "gdn_chunk32"
_GDN_WY_CUBE_VERIFY_ABI = "aclnnRecurrentGatedDeltaRuleWyCubeVerify"
_KDA_CHUNK_FUSED_ABI = "ChunkKdaFwd"
_KDA_RECURRENT_FUSED_ABI = "RecurrentKda"
_RECOVER_SSM_VERIFY_COMMIT_ABI = "FusedRecoverSsmVerifyCommit"
_LINEAR_NORM_GATE_FUSED_ABI = "FusedRMSNormGated"
_GDN_CHUNK32_ARCH_REJECT_REASON = "gdn_chunk32_requires_arch35"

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
_MOE_K2_GROUPED_TEMPLATES: tuple[str, ...] = (
    "catlass.grouped_mx_swiglu_mx_quant",
    "catlass.grouped_slice_m",
)
_CATLASS_TEMPLATE_RANK: dict[str, int] = {tid: idx for idx, tid in enumerate(_CATLASS_TEMPLATE_PRIORITY)}

_NORM_FAMILIES = frozenset({"rmsnorm", "layernorm", "rmsnorm_quant", "add_rmsnorm_quant", "add_rmsnorm"})
_QUANT_FAMILIES = frozenset({"quantize", "rmsnorm_quant", "add_rmsnorm_quant"})
_RESIDUAL_FAMILIES = frozenset({"add", "residual", "residual_add", "elementwise"})
_NON_FUSABLE_VECTOR_FAMILIES = frozenset({"barrier", "copy", "pad", "event", "sync", "control"})
_NON_DATA_PRODUCER_FAMILIES = frozenset({
    "barrier", "event", "sync", "control", "acceptance",
    "eager_split_barrier", "d2h_sync", "host_d2h_sync",
})
_FUSE_REGION_ROUTE_AXES = {"l0c": "aic", "l1": "aic", "ub": "aiv"}

WitnessFamilyGenerator = Callable[
    [
        Sequence[SemanticRegion],
        Mapping[str, OpSpec],
        DatapathCapabilitySpec,
        int,
        int,
        Mapping[str, float],
    ],
    tuple[tuple["WitnessCandidate", ...], tuple["WitnessRejection", ...]],
]


@dataclass(frozen=True, slots=True)
class GroupedGemmTailSplitLegality:
    """Gate 2 legality record grounded in ``quant_grouped_schedule.py``."""

    preserved_histogram: tuple[int, ...]
    group_count: int
    nonempty_group_count: int
    last_group_index: int
    last_nonempty_group_index: int
    trailing_empty_groups: int
    tail_split_permitted: bool
    zero_groups_skip_owner_rotation: bool
    reason: str
    schedule_last_group_splits: bool | None = None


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
class _LinearRegionGeometry:
    """Typed forward geometry derived from ``ResolvedLayerGeometry``, ``RuntimeQuantPlan``, and ``StepRequest``."""

    style: str
    operation: str
    lengths: tuple[int, ...]
    hq: int
    hk: int
    hv: int
    dk: int
    dv: int
    chunk_tokens: int
    bt: int
    bv: int
    bk: int
    dtype: str
    state_dtype: str
    live_copies: int
    is_prefill: bool
    is_recover_ssm: bool
    rollback_depth: int
    accepted_tokens: int


def _freeze_cache_value(value: Any) -> Any:
    """Losslessly normalize an object graph into an immutable, hashable structural key."""
    if value is None or isinstance(value, (bool, int, str, bytes)):
        return (type(value).__qualname__, value)
    if isinstance(value, float):
        return ("float", value.hex() if math.isfinite(value) else repr(value))
    if isinstance(value, Fraction):
        return ("Fraction", value.numerator, value.denominator)
    if is_dataclass(value) and not isinstance(value, type):
        cls = type(value)
        return (
            "dataclass",
            cls.__module__,
            cls.__qualname__,
            tuple((f.name, _freeze_cache_value(getattr(value, f.name))) for f in fields(value)),
        )
    if isinstance(value, Mapping):
        items = sorted(
            ((_freeze_cache_value(k), _freeze_cache_value(v)) for k, v in value.items()),
            key=lambda kv: repr(kv[0]),
        )
        return ("mapping", tuple(items))
    if isinstance(value, (tuple, list)):
        return (type(value).__qualname__, tuple(_freeze_cache_value(item) for item in value))
    if isinstance(value, (frozenset, set)):
        return (type(value).__qualname__, tuple(sorted((_freeze_cache_value(item) for item in value), key=repr)))
    return (type(value).__qualname__, value)


def _datapath_cache_key(dp: DatapathCapabilitySpec) -> tuple[Any, ...]:
    """Build a lossless immutable structural key traversing every field of ``DatapathCapabilitySpec``."""
    return ("DatapathCapabilitySpec", _freeze_cache_value(dp))


@dataclass(slots=True)
class _WitnessCompileMemo:
    """Invocation-scoped memo table for repeated witness compilations across identical layer archetypes."""

    vector_ub: dict[
        tuple[Any, ...],
        tuple[FuseRegionSpec | None, tuple[int, ...], int, WitnessRejection | None],
    ] = field(default_factory=dict)
    catlass_top: dict[tuple[Any, ...], tuple[tuple[CatlassKernelSpec, int | None], ...]] = field(default_factory=dict)
    catlass_moe: dict[tuple[Any, ...], tuple[CatlassKernelSpec, ...]] = field(default_factory=dict)
    dsl_specs: dict[tuple[Any, ...], tuple[tuple[DslKernelSpec, ...], tuple[str, str] | None]] = field(default_factory=dict)
    dp_keys: dict[int, tuple[DatapathCapabilitySpec, tuple[Any, ...]]] = field(default_factory=dict)

    def datapath_key(self, dp: DatapathCapabilitySpec) -> tuple[Any, ...]:
        """Return lossless structural key for ``dp`` while caching per live object within this memo."""
        entry = self.dp_keys.get(id(dp))
        if entry is not None and entry[0] is dp:
            return entry[1]
        key = _datapath_cache_key(dp)
        self.dp_keys[id(dp)] = (dp, key)
        return key


@dataclass(frozen=True, slots=True)
class _WitnessScenarioContext:
    """Single-source typed scenario bindings derived directly from ``ResolvedScenario``."""

    arch_family: str = ""
    model: ModelSpec | None = None
    parallel: ParallelSpec | None = None
    quant_plan: RuntimeQuantPlan | None = None
    step_request: StepRequest | None = None
    replica_routing_counts: Mapping[int, tuple[int, ...]] = field(default_factory=dict)
    replica_request_views: Mapping[int, tuple[RequestView, ...]] = field(default_factory=dict)
    ops_by_replica: Mapping[int, Mapping[str, OpSpec]] = field(default_factory=dict)
    active_replica: int = 0
    explicit_replica: int | None = None
    placement: PhysicalRankMap | None = None
    placed_datapaths: Mapping[tuple[int, int], DatapathCapabilitySpec] = field(default_factory=dict)
    recover_ssm_enabled: bool = False
    layer_geometries: Mapping[int, ResolvedLayerGeometry] = field(default_factory=dict)
    layer_activations: Mapping[int, str] = field(default_factory=dict)
    compile_memo: _WitnessCompileMemo | None = None

    def geometry_for(self, layer_idx: int) -> ResolvedLayerGeometry | None:
        if layer_idx in self.layer_geometries:
            return self.layer_geometries[layer_idx]
        if self.model is not None and self.parallel is not None and layer_idx >= 0:
            return resolve_layer_geometry(self.model, self.parallel, layer_idx)
        return None

    def activation_for(self, layer_idx: int) -> str:
        return self.layer_activations.get(layer_idx, "")

    def routing_counts_for(self, replica: int | None = None) -> tuple[int, ...]:
        rep = self.active_replica if replica is None else int(replica)
        return self.replica_routing_counts.get(rep, ())

    def request_views_for(self, replica: int | None = None) -> tuple[RequestView, ...] | None:
        rep = self.active_replica if replica is None else int(replica)
        return self.replica_request_views.get(rep)


@dataclass(frozen=True, slots=True)
class WitnessRejection:
    """Structured rejection reason from forward generation or hardware legality gates."""

    candidate_id: str
    family: str
    reason: str
    detail: str = ""
    region_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class WitnessCandidate:
    """One forward-generated executable fusion or kernel-template witness candidate."""

    candidate_id: str
    family: str
    region_ids: tuple[str, ...]
    operations: tuple[Any, ...]
    plan: RewritePlan | None = None
    catlass_spec: CatlassKernelSpec | None = None
    dsl_spec: DslKernelSpec | None = None
    fuse_spec: FuseRegionSpec | None = None
    streamk_partials: int | None = None
    ub_peak_bytes: int = 0
    ub_wall_bytes: int = 0
    extra_hbm_workspace_bytes: int = 0
    placed_hbm_workspaces: tuple[ResidentGrantEntry, ...] = ()
    provenance: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class ForwardWitnessResult:
    """Verified forward witness evaluation outcome from ``Engine`` + ``ExposedObserver``."""

    best_plan: RewritePlan
    best_eval: FullPlanEvaluation
    best_wall_ns: int
    identity_wall_ns: int
    winning_candidate: WitnessCandidate | None
    memory_receipt: ResidentMemoryReceipt
    exposed_intervals: tuple[tuple[str, int], ...]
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


def _resolve_op_dtype_bytes(dtype_name_raw: str) -> int:
    tok = str(dtype_name_raw or "bf16").strip().lower()
    try:
        return max(1, int(round(float(dtype_bytes(tok)))))
    except ModelingError:
        return int(dtype_bytes("bf16"))


def _op_is_matrix(op: OpSpec) -> bool:
    return float(op.flops or 0.0) > 0.0 or any(float(fl or 0.0) > 0.0 for _, fl in (op.matrix_flops or ()))


def _op_execution_domain(op: OpSpec) -> tuple[int, str, str]:
    return int(op.stage), str(op.phase), str(op.stream or MAIN_STREAM)


def _substitute_prev_edit_ref(value: Any, prev_edit_id: str | None) -> Any:
    if isinstance(value, OpRef):
        if value.kind == "result_of" and value.id == PREVIOUS_EDIT_REF:
            if not prev_edit_id:
                raise ModelingError("witness_prev_edit_ref_without_predecessor")
            return replace(value, id=prev_edit_id)
        return value
    if isinstance(value, tuple):
        return tuple(_substitute_prev_edit_ref(item, prev_edit_id) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        updates = {}
        for field_name in value.__dataclass_fields__:
            old_val = getattr(value, field_name)
            new_val = _substitute_prev_edit_ref(old_val, prev_edit_id)
            if new_val != old_val:
                updates[field_name] = new_val
        return replace(value, **updates) if updates else value
    return value


def _collect_result_of_deps(value: Any) -> tuple[str, ...]:
    if isinstance(value, OpRef):
        return (value.id,) if value.kind == "result_of" else ()
    if isinstance(value, tuple):
        return tuple(dict.fromkeys(dep for item in value for dep in _collect_result_of_deps(item)))
    if is_dataclass(value) and not isinstance(value, type):
        return tuple(dict.fromkeys(
            dep
            for field_name in value.__dataclass_fields__
            for dep in _collect_result_of_deps(getattr(value, field_name))
        ))
    return ()


def append_witness_operations(
    plan: RewritePlan,
    stage: str,
    operations: Sequence[Any],
) -> RewritePlan:
    """Append forward witness operations to ``plan``, wiring chained ``PREVIOUS_EDIT_REF`` edits."""
    edits = list(plan.edits)
    existing = {edit.edit_id for edit in edits}
    prev_edit_id: str | None = None
    for index, raw_op in enumerate(operations):
        operation = _substitute_prev_edit_ref(raw_op, prev_edit_id)
        stem = f"{stage}_{index}"
        edit_id = stem
        suffix = 0
        while edit_id in existing:
            suffix += 1
            edit_id = f"{stem}_{suffix}"
        after = _collect_result_of_deps(operation)
        edits.append(Edit(edit_id=edit_id, after=after, operation=operation))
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
    chain_ids = {op.op_id for op in chain}
    succs: dict[str, list[str]] = defaultdict(list)
    for op in ops_by_id.values():
        for dep in op.deps:
            if dep in ops_by_id:
                succs[dep].append(op.op_id)
    pending = [nxt for oid in chain_ids for nxt in succs.get(oid, ()) if nxt not in chain_ids]
    visited: set[str] = set()
    while pending:
        cur = pending.pop()
        if cur in chain_ids:
            return False
        if cur in visited:
            continue
        visited.add(cur)
        pending.extend(succs.get(cur, ()))
    return True


def _has_internal_dependency(chain: Sequence[OpSpec]) -> bool:
    chain_ids = {op.op_id for op in chain}
    return any(dep in chain_ids for op in chain for dep in op.deps)


def _extract_convex_chain(
    candidates: Sequence[OpSpec],
    ops_by_id: Mapping[str, OpSpec],
    op_order: Mapping[str, int],
    *,
    allow_copy: bool,
) -> tuple[OpSpec, ...]:
    """Select the longest same-domain convex subchain (length >= 2) with an internal edge."""
    blocked_families = (
        _NON_FUSABLE_VECTOR_FAMILIES - {"copy"} if allow_copy else _NON_FUSABLE_VECTOR_FAMILIES
    )
    unique_ops: list[OpSpec] = []
    seen_ids: set[str] = set()
    for op in candidates:
        if op.op_id in seen_ids or op.op_id not in ops_by_id:
            continue
        if op.link_bytes > 0.0 or op.family in blocked_families or dict(op.metadata).get("collective_barrier"):
            continue
        seen_ids.add(op.op_id)
        unique_ops.append(op)
    unique_ops.sort(key=lambda item: op_order.get(item.op_id, 0))
    if len(unique_ops) < 2:
        return ()

    by_domain: dict[tuple[int, str, str], list[OpSpec]] = defaultdict(list)
    for op in unique_ops:
        by_domain[_op_execution_domain(op)].append(op)

    ordered_groups = sorted(by_domain.values(), key=lambda grp: (-len(grp), op_order.get(grp[0].op_id, 0)))
    for group in ordered_groups:
        if len(group) < 2:
            continue
        if _has_internal_dependency(group) and _is_chain_convex(group, ops_by_id):
            return tuple(group)
        for length in range(len(group) - 1, 1, -1):
            for start in range(0, len(group) - length + 1):
                sub = group[start : start + length]
                if _has_internal_dependency(sub) and _is_chain_convex(sub, ops_by_id):
                    return tuple(sub)
    return ()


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
    provenance: tuple[tuple[str, str], ...] = (),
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
    problem: Any,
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
    cache_key: tuple[Any, ...] | None = None
    if compile_memo is not None:
        try:
            key = (
                compile_memo.datapath_key(datapath),
                template_id,
                bool(all_variants),
                int(aic_budget),
                int(aiv_budget),
                _freeze_cache_value(problem),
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
        specs = tuple(builtin_template_catalog().enumerate(
            "K3",
            problem,
            datapath,
            template_id=template_id,
            all_variants=all_variants,
            aic_budget=int(aic_budget),
            aiv_budget=int(aiv_budget),
        ))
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
            datapath.route(src_pool, dst_pool, representation, owners)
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
    tile_shape: TileShape = TileShape(1, 1, 1),
    tile_count: int = 1,
    reduction_class: Literal["resident_1pass", "online_reduce", "chunk_recurrence", "row_split_2pass"] = "resident_1pass",
    backend: Literal["catlass_evg", "dsl_mix", "dsl_vec", "tla_simt", "tilelang_simt", "tilelang_simd"] = "dsl_vec",
    live_in_obligations: Sequence[TensorRangeObligation] = (),
    live_out_obligations: Sequence[TensorRangeObligation] = (),
    semantic_work: Sequence[SemanticWorkItem] = (),
    edge_owners: Mapping[str, tuple[int, int]] | None = None,
    extra_route_checks: Sequence[tuple[str, str, str, tuple[int, int], str]] = (),
    uses_simt: bool = False,
    family: str = WITNESS_FAMILY_NORM_QUANT_EPILOGUE,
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
            live_in_obligations=tuple(live_in_obligations),
            live_out_obligations=tuple(live_out_obligations),
            semantic_work=tuple(semantic_work),
            edge_owners=edge_owners,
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
    for src_op, dst_op in zip(chain, chain[1:]):
        if src_op.op_id not in dst_op.deps:
            continue
        edge_dt = str(dict(src_op.metadata).get("output_format") or src_op.dtype or "bf16").strip().lower()
        vid = f"{src_op.op_id}->{dst_op.op_id}"
        edges.append(EdgeRouteBinding(
            src_op=src_op.op_id, producer_version=0, view_id=vid, dst_op=dst_op.op_id,
            iter_kind="tile_pipelined", route_kind="ub->ub", src_owner_axis="aiv",
            dst_owner_axis="aiv", representation=edge_dt, layout="contiguous", ring_depth=depth,
        ))
        edge_bytes[vid] = max(_DEFAULT_ALIGNMENT_BYTES, width * _resolve_op_dtype_bytes(edge_dt))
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
    in_b = _resolve_op_dtype_bytes(chain[0].dtype)
    out_dt = str(dict(chain[-1].metadata).get("output_format") or chain[-1].dtype or "bf16").strip().lower()
    out_b = _resolve_op_dtype_bytes(out_dt)

    ext_in = max(1, int(round(float(chain[0].mte2_bytes or (rows * width * in_b)))))
    ext_out = max(1, int(round(float(chain[-1].mte3_bytes or (rows * width * out_b)))))
    live_in = (TensorRangeObligation(0, f"{region_id}:in", 0, ((0, ext_in),), "hbm_cold", "owner"),)
    live_out = (TensorRangeObligation(0, f"{region_id}:out", 0, ((0, ext_out),), "onchip_resident", "device"),)
    tl_cal = try_load_tilelang_calibration(str(datapath.arch_id)) if allow_tilelang else None

    struct_key: tuple[Any, ...] | None = None
    if compile_memo is not None:
        chain_sig = tuple(
            (
                tuple(int(d) for d in op.local_shape),
                str(op.dtype or "bf16").strip().lower(),
                str(dict(op.metadata).get("output_format") or op.dtype or "bf16").strip().lower(),
                op.family,
                max(0, int(round(float(op.vector_ops or 0.0)))),
                tuple(pos_by_op[dep] for dep in op.deps if dep in pos_by_op),
            )
            for op in chain
        )
        struct_key = (
            compile_memo.datapath_key(datapath),
            _freeze_cache_value(tl_cal),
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
    admitted = ("aiv_simd", "aiv_simt") if (allow_tilelang and datapath.simt_ub_carveout_bytes > 0) else ("aiv_simd",)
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
            work_id=op.op_id, kind=work_kind, dtype=str(op.dtype or "bf16"),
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
    row_in_b = max(_DEFAULT_ALIGNMENT_BYTES, width * in_b)
    row_out_b = max(_DEFAULT_ALIGNMENT_BYTES, width * out_b)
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
    op_meta: Mapping[str, Any],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    *,
    compile_memo: _WitnessCompileMemo | None = None,
) -> tuple[Any, ...] | None:
    try:
        meta_key = (
            tuple(op_meta["l1_tile_shape"]) if "l1_tile_shape" in op_meta else None,
            tuple(op_meta["l0_tile_shape"]) if "l0_tile_shape" in op_meta else None,
            tuple(op_meta["mutex_stages"]) if "mutex_stages" in op_meta else None,
            tuple(op_meta["simt_thread_block_dim"]) if "simt_thread_block_dim" in op_meta else None,
            tuple(op_meta["swizzle_offsets"]) if "swizzle_offsets" in op_meta else None,
            tuple(op_meta.get("evg_tree", ())),
            bool(op_meta.get("enable_unit_flag")),
            bool(op_meta.get("l1_resident_slot_match")),
        )
        dp_key = compile_memo.datapath_key(datapath) if compile_memo is not None else _datapath_cache_key(datapath)
        key = (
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
            meta_key,
        )
        hash(key)
        return key
    except TypeError:
        return None


def _catlass_select_params(spec: CatlassKernelSpec) -> tuple[tuple[str, str | int | bool], ...]:
    params = tuple((key, _encode_spec_value(getattr(spec, key))) for key in _CATLASS_FIELDS)
    return params + (("aic_budget", spec.aic_budget), ("aiv_budget", spec.aiv_budget))


def _dedup_and_order_catlass(specs: Sequence[CatlassKernelSpec]) -> list[CatlassKernelSpec]:
    first_by_template: dict[str, CatlassKernelSpec] = {}
    for spec in specs:
        first_by_template.setdefault(spec.template_id, spec)
    return sorted(
        first_by_template.values(),
        key=lambda sp: (_CATLASS_TEMPLATE_RANK.get(sp.template_id, len(_CATLASS_TEMPLATE_PRIORITY)), sp.template_id),
    )


def _enumerate_top_catlass_specs(
    problem: CatlassProblem,
    op_meta: Mapping[str, Any],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    *,
    compile_memo: _WitnessCompileMemo | None = None,
) -> tuple[tuple[CatlassKernelSpec, int | None], ...]:
    if aic_budget <= 0:
        return ()
    cache_key = (
        _catlass_problem_key(problem, op_meta, datapath, aic_budget, aiv_budget, compile_memo=compile_memo)
        if compile_memo is not None
        else None
    )
    if compile_memo is not None and cache_key is not None and cache_key in compile_memo.catlass_top:
        return compile_memo.catlass_top[cache_key]
    options: dict[str, Any] = {}
    for meta_key, param_name in (
        ("l1_tile_shape", "l1_tiles"),
        ("l0_tile_shape", "l0_tiles"),
        ("mutex_stages", "stage_options"),
        ("simt_thread_block_dim", "simt_thread_blocks"),
    ):
        if meta_key in op_meta:
            options[param_name] = (tuple(op_meta[meta_key]),)
    if "swizzle_offsets" in op_meta:
        options["swizzle_offsets"] = tuple(op_meta["swizzle_offsets"])
    try:
        specs = builtin_template_catalog().enumerate(
            "K2", problem, datapath, aic_budget=aic_budget, aiv_budget=aiv_budget,
            evg_tree=tuple(op_meta.get("evg_tree", ())),
            enable_unit_flag=bool(op_meta.get("enable_unit_flag")),
            enable_l1_resident=bool(op_meta.get("l1_resident_slot_match")),
            **options,
        )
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
    abis = [op.precision_abi for op in members if op.precision_abi is not None]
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
    score: float,
) -> tuple[list[tuple[float, WitnessCandidate]], list[WitnessRejection]]:
    """Build legal merged sibling GEMM + K2 CATLASS candidates for a multi-op sibling group."""
    compatible, detail = _siblings_precision_compatible(members)
    if not compatible:
        return [], [WitnessRejection(f"sibling_merge:{sib_key}", WITNESS_FAMILY_SIBLING_PROJECTION, "precision_abi_mismatch", detail, reg_ids)]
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
        family=WITNESS_FAMILY_SIBLING_PROJECTION,
        region_ids=reg_ids,
        chain=members,
        ops_by_id=ops_by_id,
        abi_id="gemm",
        fusion_tier="K2_epilogue",
        backend_target="catlass",
        provenance=(("sibling_group_key", sib_key), ("merge_arity", str(len(members)))),
    )
    assert base_cand is not None
    out: list[tuple[float, WitnessCandidate]] = [(score, base_cand)]
    geom = scenario_context.geometry_for(members[0].layer if members[0].layer >= 0 else 0)
    base_prob = (
        build_catlass_problem_from_op(members[0], layer_geometry=geom, arch_id=str(datapath.arch_id))
        if geom is not None
        else None
    )
    if base_prob is None:
        return out, []
    merged_n = sum(int(op.local_shape[1]) for op in members)
    merged_prob = replace(base_prob, n=merged_n, b_id=f"{sib_key}:b", c_id=f"{sib_key}:c")
    fuse_op = base_cand.operations[0]
    for spec, partials in _enumerate_top_catlass_specs(
        merged_prob, dict(members[0].metadata), datapath, aic_budget, aiv_budget,
        compile_memo=scenario_context.compile_memo,
    ):
        select_op = SelectTemplate(OpRef("result_of", PREVIOUS_EDIT_REF), "K2", spec.template_id, _catlass_select_params(spec))
        out.append((score, WitnessCandidate(
            candidate_id=f"sibling_merge_k2:{sib_key}:{spec.template_id}",
            family=WITNESS_FAMILY_SIBLING_PROJECTION,
            region_ids=reg_ids,
            operations=(fuse_op, select_op),
            catlass_spec=spec,
            streamk_partials=partials,
            extra_hbm_workspace_bytes=int(spec.workspace_bytes),
            provenance=(("sibling_group_key", sib_key), ("template_id", spec.template_id), ("scheduler", spec.scheduler)),
        )))
    return out, []


def _generate_sibling_projection_candidates(
    regions: Sequence[SemanticRegion],
    ops_by_id: Mapping[str, OpSpec],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    bottleneck_ops: Mapping[str, float],
    *,
    scenario_context: _WitnessScenarioContext,
) -> tuple[tuple[WitnessCandidate, ...], tuple[WitnessRejection, ...]]:
    """Family 1: forward QKV / GateUp / QKVZBA sibling merging + K2 CATLASS witnesses."""
    ctx = scenario_context
    by_group: dict[str, list[SemanticRegion]] = defaultdict(list)
    for reg in regions:
        if reg.kind == "linear_projection" and reg.sibling_group_key:
            by_group[reg.sibling_group_key].append(reg)

    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []
    arch_id = str(datapath.arch_id)

    for sib_key, group_regions in by_group.items():
        reg_ids = tuple(reg.region_id for reg in group_regions)
        member_ids = tuple(dict.fromkeys(oid for reg in group_regions for oid in reg.op_ids if oid in ops_by_id))
        members = tuple(ops_by_id[oid] for oid in member_ids if _op_is_matrix(ops_by_id[oid]))
        if not members:
            continue
        score = max((float(bottleneck_ops.get(op.op_id, 0.0)) for op in members), default=0.0)
        if len(members) >= 2:
            merged_cands, merged_rejs = _sibling_merge_candidates(
                sib_key, reg_ids, members, ops_by_id, datapath, aic_budget, aiv_budget, ctx, score,
            )
            candidates.extend(merged_cands)
            rejections.extend(merged_rejs)
        for op in members:
            geom = ctx.geometry_for(op.layer if op.layer >= 0 else 0)
            problem = build_catlass_problem_from_op(op, layer_geometry=geom, arch_id=arch_id) if geom is not None else None
            if problem is None:
                continue
            op_score = float(bottleneck_ops.get(op.op_id, score))
            for spec, partials in _enumerate_top_catlass_specs(
                problem, dict(op.metadata), datapath, aic_budget, aiv_budget,
                compile_memo=ctx.compile_memo,
            ):
                select_op = SelectTemplate(OpRef("atom", op.op_id), "K2", spec.template_id, _catlass_select_params(spec))
                candidates.append((op_score, WitnessCandidate(
                    candidate_id=f"sibling_k2:{op.op_id}:{spec.template_id}",
                    family=WITNESS_FAMILY_SIBLING_PROJECTION,
                    region_ids=reg_ids,
                    operations=(select_op,),
                    catlass_spec=spec,
                    streamk_partials=partials,
                    extra_hbm_workspace_bytes=int(spec.workspace_bytes),
                    provenance=(("sibling_group_key", sib_key), ("template_id", spec.template_id), ("scheduler", spec.scheduler)),
                )))

    def _sort_key(item: tuple[float, WitnessCandidate]) -> tuple[float, int, int, str]:
        sc, cand = item
        is_single = 0 if cand.candidate_id.startswith("sibling_merge") else 1
        tpl_rank = (
            _CATLASS_TEMPLATE_RANK.get(cand.catlass_spec.template_id, len(_CATLASS_TEMPLATE_PRIORITY))
            if cand.catlass_spec is not None else -1
        )
        return (-sc, is_single, tpl_rank, cand.candidate_id)

    candidates.sort(key=_sort_key)
    return tuple(cand for _, cand in candidates), tuple(rejections)


def _is_fusable_norm_chain_op(op: OpSpec) -> bool:
    if _op_is_matrix(op) or op.link_bytes > 0.0 or op.family in _NON_FUSABLE_VECTOR_FAMILIES:
        return False
    return (
        op.family in _NORM_FAMILIES
        or op.family in _QUANT_FAMILIES
        or op.family in _RESIDUAL_FAMILIES
        or dict(op.metadata).get("structure_role") == "residual"
    )


def _is_residual_op(op: OpSpec) -> bool:
    return op.family in _RESIDUAL_FAMILIES or dict(op.metadata).get("structure_role") == "residual"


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
    chain = tuple(sorted(
        (ops_by_id[oid] for oid in reach if _is_fusable_norm_chain_op(ops_by_id[oid])),
        key=lambda op: op_order.get(op.op_id, 0),
    ))
    if len(chain) < 2 or len({_op_execution_domain(op) for op in chain}) != 1:
        return (), ()
    if not _is_chain_convex(chain, ops_by_id):
        trimmed = tuple(op for op in chain if op.family in _NORM_FAMILIES or op.family in _QUANT_FAMILIES)
        if len(trimmed) < 2 or not _is_chain_convex(trimmed, ops_by_id):
            return (), ()
        chain = trimmed
    used_reg_ids = tuple(dict.fromkeys(region_by_op[op.op_id].region_id for op in chain if op.op_id in region_by_op))
    return chain, used_reg_ids


def _generate_norm_quant_epilogue_candidates(
    regions: Sequence[SemanticRegion],
    ops_by_id: Mapping[str, OpSpec],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    bottleneck_ops: Mapping[str, float],
    *,
    scenario_context: _WitnessScenarioContext | None = None,
) -> tuple[tuple[WitnessCandidate, ...], tuple[WitnessRejection, ...]]:
    """Family 2: forward Norm+Quant / Add+Norm+Quant UB epilogue witnesses."""
    del aic_budget, aiv_budget
    compile_memo = scenario_context.compile_memo if scenario_context is not None else None
    region_by_op = {oid: reg for reg in regions for oid in reg.op_ids}
    seen_chains: set[tuple[str, ...]] = set()
    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []

    for lin_reg in regions:
        if lin_reg.kind != "linear_projection":
            continue
        consumer_ops = tuple(ops_by_id[oid] for oid in lin_reg.op_ids if oid in ops_by_id)
        if not consumer_ops:
            continue
        quant_modes = {
            op.precision_abi.activation_quant_mode
            for op in consumer_ops
            if op.precision_abi is not None and op.precision_abi.activation_quant_mode != "none"
        }
        chain, src_reg_ids = _extract_norm_quant_chain(lin_reg, region_by_op, ops_by_id)
        if not chain or not any(op.family in _NORM_FAMILIES for op in chain):
            continue
        has_quant = any(op.family in _QUANT_FAMILIES for op in chain)
        if not quant_modes and not has_quant and not lin_reg.sibling_group_key:
            continue
        chain_ids = tuple(op.op_id for op in chain)
        if chain_ids in seen_chains:
            continue
        seen_chains.add(chain_ids)
        all_reg_ids = (*src_reg_ids, lin_reg.region_id)
        cand_id = f"norm_quant_epilogue:{chain[0].op_id}->{chain[-1].op_id}"
        fuse_spec, rej = _compile_vector_chain_ub_witness(
            chain, datapath, region_id=cand_id, family=WITNESS_FAMILY_NORM_QUANT_EPILOGUE,
            region_ids=all_reg_ids, compile_memo=compile_memo,
        )
        if fuse_spec is None:
            if rej is not None:
                rejections.append(rej)
            continue
        ub_peak = int(next((p.peak_bytes for p in fuse_spec.tile_solution.pool_peaks if p.pool == "ub"), 0))
        ub_wall = int(next((p.capacity_bytes for p in fuse_spec.tile_solution.pool_peaks if p.pool == "ub"), datapath.usable_bytes("ub")))
        if quant_modes or has_quant:
            abi_id = "aclnnAddRmsNormDynamicMxQuant" if "dynamic_mx32" in quant_modes else "aclnnAddRmsNormDynamicQuant"
            tier: Literal["K1_shipping", "K2_epilogue"] = "K1_shipping"
        else:
            abi_id, tier = "add_rmsnorm", "K2_epilogue"
        cand, ub_rej = _build_fuse_candidate(
            candidate_id=cand_id, family=WITNESS_FAMILY_NORM_QUANT_EPILOGUE, region_ids=all_reg_ids,
            chain=chain, ops_by_id=ops_by_id, abi_id=abi_id, fusion_tier=tier,
            backend_target="tilelang" if fuse_spec.backend.startswith("tilelang") else "ascendc",
            ub_peak_bytes=ub_peak, ub_wall_bytes=ub_wall, fuse_spec=fuse_spec,
            provenance=(
                ("compiled_backend", fuse_spec.backend),
                ("reduction_class", fuse_spec.reduction_class),
                ("consumer_region", lin_reg.region_id),
            ),
        )
        if cand is not None:
            score = sum(float(bottleneck_ops.get(oid, 0.0)) for oid in chain_ids)
            candidates.append((score, cand))
        elif ub_rej is not None:
            rejections.append(ub_rej)

    candidates.sort(key=lambda item: (-item[0], item[1].candidate_id))
    return tuple(cand for _, cand in candidates[:_MAX_FAMILY_CANDIDATES]), tuple(rejections)


def check_grouped_gemm_tail_split_legality(
    group_rows_histogram: Sequence[int],
    *,
    n: int | None = None,
    k: int | None = None,
    tiling: QuantGroupedTiling | None = None,
) -> GroupedGemmTailSplitLegality:
    """Gate 2: validate Grouped GEMM trailing empty-expert tail-splitting legality."""
    validated: list[int] = []
    for raw in group_rows_histogram:
        if isinstance(raw, bool) or not isinstance(raw, Integral) or int(raw) < 0:
            raise ModelingError(f"grouped_gemm_histogram_invalid_row_count:{raw!r}")
        validated.append(int(raw))
    preserved = tuple(validated)
    group_count = len(preserved)
    if group_count == 0:
        return GroupedGemmTailSplitLegality((), 0, 0, -1, -1, 0, False, True, "empty_group_histogram", None)

    nonempty_indices = [idx for idx, rows in enumerate(preserved) if rows > 0]
    nonempty_count = len(nonempty_indices)
    last_group_index = group_count - 1
    last_nonempty_index = nonempty_indices[-1] if nonempty_indices else -1
    trailing_empty = (last_group_index - last_nonempty_index) if nonempty_indices else group_count

    if nonempty_count == 0:
        tail_permitted, reason = False, "all_experts_empty"
    elif preserved[-1] == 0:
        tail_permitted, reason = False, "trailing_empty_expert_disables_tail_split"
    else:
        tail_permitted, reason = True, "original_last_group_tail_split_permitted"

    schedule_splits: bool | None = None
    if n is not None and k is not None and tiling is not None:
        try:
            sched = plan_quant_grouped(preserved, n=int(n), k=int(k), tiling=tiling)
            schedule_splits = bool(sched.summary()["geometry"]["last_group_splits"])
        except ValueError as exc:
            code, _ = _error_code_and_detail(exc)
            tail_permitted, schedule_splits, reason = False, False, code

    return GroupedGemmTailSplitLegality(
        preserved_histogram=preserved, group_count=group_count, nonempty_group_count=nonempty_count,
        last_group_index=last_group_index, last_nonempty_group_index=last_nonempty_index,
        trailing_empty_groups=trailing_empty, tail_split_permitted=tail_permitted,
        zero_groups_skip_owner_rotation=True, reason=reason, schedule_last_group_splits=schedule_splits,
    )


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
    scenario: Any,
    regions: Sequence[SemanticRegion],
    *,
    ops_by_replica: Mapping[int, Mapping[str, OpSpec]] = (),
    active_replica: int = 0,
    explicit_replica: int | None = None,
    placed_datapaths: Mapping[tuple[int, int], DatapathCapabilitySpec] | None = None,
) -> _WitnessScenarioContext:
    """Extract typed scenario bindings directly from ``ResolvedScenario`` (zero ``getattr`` soup)."""
    ops_map = dict(ops_by_replica) if isinstance(ops_by_replica, Mapping) else {}
    placed_dp_map = {
        (int(k[0]), int(k[1])): v
        for k, v in (placed_datapaths or {}).items()
    }
    if not isinstance(scenario, ResolvedScenario):
        return _WitnessScenarioContext(
            ops_by_replica=ops_map,
            active_replica=int(active_replica),
            explicit_replica=explicit_replica,
            placed_datapaths=placed_dp_map,
        )
    contract = scenario.scenario_contract
    model = contract.model
    parallel = contract.parallel
    machine = scenario.case.machine
    arch_family = str(machine.arch_family or (machine.dies[0].arch_family if machine.dies else ""))
    placement: PhysicalRankMap | None = None
    if machine is not None and parallel is not None and getattr(machine, "dies", ()):
        try:
            placement = machine.validate_placement(parallel)
        except ModelingError:
            placement = None
    rt = scenario.case.runtime
    recover_ssm = bool(rt.recover_ssm or dict(rt.metadata).get("recover_ssm", False))

    replica_routing_counts: dict[int, tuple[int, ...]] = {}
    target_graphs = scenario.atomic_step.graph.target_graphs
    if target_graphs is not None and hasattr(target_graphs, "program"):
        raw_graphs = getattr(target_graphs, "graphs", None)
        rep_candidates = sorted(
            {int(r) for r in ops_map}
            | ({int(r) for r in raw_graphs} if isinstance(raw_graphs, Mapping) else set())
            | {int(active_replica)}
        )
        for rep in rep_candidates:
            try:
                prog = target_graphs.program(rep)
                routing = getattr(getattr(prog, "work", None), "routing", None)
                raw_counts = (
                    getattr(routing, "local_expert_rows", None)
                    or getattr(routing, "local_expert_logical_counts", None)
                )
                if raw_counts:
                    replica_routing_counts[rep] = tuple(int(c) for c in raw_counts)
            except (KeyError, IndexError, ValueError, ModelingError):
                continue

    replica_request_views: dict[int, tuple[RequestView, ...]] = {}
    raw_views = getattr(scenario.atomic_step.graph, "request_views", None)
    if isinstance(raw_views, Mapping):
        for rep, views in raw_views.items():
            replica_request_views[int(rep)] = tuple(views)

    layer_indices = {int(reg.layer) for reg in regions if int(reg.layer) >= 0}
    if model.layers > 0:
        layer_indices.add(0)
    geometries = {idx: resolve_layer_geometry(model, parallel, idx) for idx in sorted(layer_indices)}
    activations = {
        int(lp.index): str(lp.ffn_activation).strip().lower()
        for lp in model.layer_plans
        if lp.ffn_activation
    }
    return _WitnessScenarioContext(
        arch_family=arch_family,
        model=model,
        parallel=parallel,
        quant_plan=scenario.runtime_quant_plan,
        step_request=scenario.step,
        replica_routing_counts=replica_routing_counts,
        replica_request_views=replica_request_views,
        ops_by_replica=ops_map,
        active_replica=int(active_replica),
        explicit_replica=explicit_replica,
        placement=placement,
        placed_datapaths=placed_dp_map,
        recover_ssm_enabled=recover_ssm,
        layer_geometries=geometries,
        layer_activations=activations,
    )


def _is_protected_moe_comm_or_unpermute(op: OpSpec, protected_ids: frozenset[str]) -> bool:
    if op.op_id in protected_ids or op.family in _MOE_COLLECTIVE_FAMILIES or float(op.link_bytes or 0.0) > 0.0:
        return True
    return bool(_MOE_PROTECTED_EFFECTS & set(dict(op.metadata).get("semantic_effects") or ()))


def _op_matrix_group_rows(op: OpSpec) -> tuple[int, ...]:
    """Read exact per-expert row counts, prioritizing canonical ``matrix_group_rows``."""
    meta = dict(op.metadata)
    for key in ("matrix_group_rows", "group_rows"):
        raw = meta.get(key)
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) > 0:
            return tuple(int(v) for v in raw)
    return ()


def _resolve_moe_region_histogram(
    up_ops: Sequence[OpSpec],
    down_ops: Sequence[OpSpec],
    scenario_ctx: _WitnessScenarioContext,
    *,
    replica: int | None = None,
) -> tuple[int, ...]:
    """Resolve exact per-replica per-expert row histogram without altering expert indices."""
    declared_local_experts: int | None = None
    for op in (*up_ops, *down_ops):
        rows = _op_matrix_group_rows(op)
        if rows:
            return rows
        raw_local = dict(op.metadata).get("local_experts")
        if isinstance(raw_local, Integral) and not isinstance(raw_local, bool) and int(raw_local) > 0:
            declared_local_experts = int(raw_local)
    ledger_counts = scenario_ctx.routing_counts_for(replica)
    if ledger_counts and declared_local_experts is not None and len(ledger_counts) != declared_local_experts:
        return ()
    return ledger_counts


def _extract_moe_region_spec(
    region: SemanticRegion,
    phase_map: Mapping[str, tuple[OpSpec, ...]],
    scenario_ctx: _WitnessScenarioContext,
    histogram: tuple[int, ...],
) -> dict[str, Any]:
    """Derive typed MoE physical geometry, precision ABI, activation, and EP fields."""
    up_ops = phase_map.get("grouped_expert_gemm_up", ())
    act_ops = phase_map.get("gated_activation", ())
    down_ops = phase_map.get("grouped_expert_gemm_down", ())
    primary_up = up_ops[0] if up_ops else None
    primary_down = down_ops[0] if down_ops else None
    up_meta = dict(primary_up.metadata) if primary_up is not None else {}
    geom = scenario_ctx.geometry_for(int(region.layer))

    ep_world_size = geom.ep if geom is not None else max(
        (int(r.group_size) for r in region.irreducible_reshards if r.axis == "ep"), default=1,
    )
    hidden_dim = geom.hidden_size if geom is not None else 0
    if primary_up is not None and len(primary_up.local_shape) == _GEMM_SHAPE_RANK:
        hidden_dim = int(primary_up.local_shape[2])
    elif primary_down is not None and len(primary_down.local_shape) == _GEMM_SHAPE_RANK:
        hidden_dim = int(primary_down.local_shape[1])

    moe_inter = geom.moe_intermediate_size if geom is not None else 0
    if primary_down is not None and len(primary_down.local_shape) == _GEMM_SHAPE_RANK:
        moe_inter = int(primary_down.local_shape[2])
    elif primary_up is not None and len(primary_up.local_shape) == _GEMM_SHAPE_RANK and moe_inter <= 0:
        moe_inter = max(1, int(primary_up.local_shape[1]) // 2)

    num_experts = geom.num_routed_experts if (geom is not None and geom.num_routed_experts > 0) else (
        len(histogram) * ep_world_size if histogram else 0
    )
    if histogram:
        routed_rows = sum(histogram)
    elif primary_up is not None and primary_up.local_shape:
        routed_rows = max(0, int(primary_up.local_shape[0]))
    elif primary_down is not None and primary_down.local_shape:
        routed_rows = max(0, int(primary_down.local_shape[0]))
    else:
        routed_rows = 0

    activation = next(
        (op.family for op in act_ops if canonical_megamoe_activation(op.family) is not None),
        "",
    )
    if not activation:
        activation = scenario_ctx.activation_for(int(region.layer)) or "swiglu"

    p_abi = primary_up.precision_abi if primary_up is not None else None
    raw_in = (p_abi.input_dtype if p_abi is not None and p_abi.input_dtype else "") or (primary_up.dtype if primary_up else "bf16")
    raw_wt = (p_abi.weight_dtype if p_abi is not None and p_abi.weight_dtype else "") or raw_in
    input_dtype = dtype_name(raw_in)
    weight_dtype = dtype_name(raw_wt)
    mx_mode: str | None = None
    if primary_up is not None:
        try:
            _, _, _, _, mx_mode = _resolve_catlass_precisions(primary_up, up_meta)
        except ModelingError:
            mx_mode = None

    return {
        "arch_family": scenario_ctx.arch_family,
        "ep_world_size": ep_world_size,
        "num_experts": num_experts,
        "hidden_dim": hidden_dim,
        "moe_intermediate": moe_inter,
        "routed_rows": routed_rows,
        "activation": activation,
        "input_dtype": input_dtype,
        "weight_dtype": weight_dtype,
        "mx_mode": mx_mode,
    }


def _build_grouped_catlass_problem(op: OpSpec, preserved_histogram: tuple[int, ...]) -> CatlassProblem | None:
    """Build a grouped K2 ``CatlassProblem`` preserving exact per-expert row counts."""
    if op.source_boundary == "call" or op.link_bytes or op.vector_ops:
        return None
    meta = dict(op.metadata)
    op_rows = _op_matrix_group_rows(op)
    if not op_rows and meta.get("catlass_problem") is None:
        return None
    eff_histogram = op_rows if op_rows else preserved_histogram
    shape = tuple(int(dim) for dim in (meta.get("matrix_shape") or op.local_shape or ()))
    if len(shape) != _GEMM_SHAPE_RANK or min(shape) <= 0 or not eff_histogram or sum(eff_histogram) != shape[0]:
        return None
    actual_flops = sum(flops for _, flops in (op.matrix_flops or ((op.dtype, op.flops),)))
    if actual_flops != 2 * prod(shape):
        return None
    try:
        dtype_a, dtype_b, dtype_c, dtype_acc, mx_mode = _resolve_catlass_precisions(op, meta)
    except ModelingError:
        return None
    p_abi = op.precision_abi
    has_weight_scale = bool(meta.get("weight_scale_format") or (p_abi is not None and p_abi.weight_scale_dtype))
    if (dtype_a != dtype_b and not mx_mode) or (has_weight_scale and not mx_mode):
        return None
    weight_id = _weight_allocation_id(meta)
    try:
        b_base_byte = _weight_backing_offset(meta) if weight_id is not None else 0
    except ModelingError:
        return None
    b_version = _weight_backing_version(meta) if weight_id is not None else 0
    return CatlassProblem(
        m=shape[0], n=shape[1], k=shape[2], dtype_a=dtype_a, dtype_b=dtype_b, dtype_c=dtype_c,
        dtype_acc=dtype_acc, groups=eff_histogram, a_id=f"{op.op_id}:a",
        b_id=weight_id or f"{op.op_id}:b", c_id=f"{op.op_id}:c", has_bias=bool(meta.get("has_bias")),
        mx_mode=mx_mode, b_base_byte=b_base_byte, b_version=b_version,
    )


def _select_megamoe_member_chain(phase_map: Mapping[str, tuple[OpSpec, ...]], ops_by_id: Mapping[str, OpSpec]) -> tuple[OpSpec, ...]:
    """Select the maximal convex, single-domain MegaMoE member chain inside an MoE region."""
    dispatch_ops = phase_map.get("cross_rank_dispatch", ())
    up_ops = phase_map.get("grouped_expert_gemm_up", ())
    act_ops = phase_map.get("gated_activation", ())
    down_ops = phase_map.get("grouped_expert_gemm_down", ())
    combine_ops = phase_map.get("cross_rank_combine", ())
    op_order = {oid: idx for idx, oid in enumerate(ops_by_id)}

    for raw_members in ((*dispatch_ops, *up_ops, *act_ops, *down_ops, *combine_ops), (*up_ops, *act_ops, *down_ops)):
        dedup = tuple(sorted({op.op_id: op for op in raw_members}.values(), key=lambda op: op_order.get(op.op_id, 0)))
        if len(dedup) < 2 or len({_op_execution_domain(op) for op in dedup}) != 1:
            continue
        link_scopes = {op.link_scope for op in dedup if float(op.link_bytes or 0.0) > 0.0}
        if len(link_scopes) <= 1 and _is_chain_convex(dedup, ops_by_id):
            return dedup
    return ()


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
        replica=rep,
        stage=stg,
        rank=local_rk,
        die_id=die_id,
        acquire_ns=None,
        release_ns=None,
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
            try:
                stage_ranks = ctx.placement.stage_ranks(rep, stg)
            except ModelingError:
                stage_ranks = ()
            if stage_ranks:
                first_dp = datapath_for_die(ctx.placement.die_for_rank(stage_ranks[0]))
                use_override = (
                    override_dp is not None
                    and _datapath_cache_key(override_dp) != _datapath_cache_key(first_dp)
                )
                for lane, phys_rank in enumerate(stage_ranks):
                    die_obj = ctx.placement.die_for_rank(phys_rank)
                    p_dp = override_dp if use_override else datapath_for_die(die_obj)
                    out.append(_ParticipantScope(rep, stg, lane, int(die_obj.rank), p_dp, rep_ops))
                continue
        p_dp = override_dp if override_dp is not None else default_datapath
        out.append(_ParticipantScope(rep, stg, None, None, p_dp, rep_ops))
    return tuple(out)


def _operation_intersection_key(operation: Any) -> tuple[Any, ...]:
    """Canonical executable identity for intersecting shared edits across participants."""
    if isinstance(operation, FuseRegion):
        bounds = tuple((kb.abi_id, kb.members, kb.params) for kb in operation.kernel_boundaries)
        return ("FuseRegion", operation.members, operation.preserve_ports, bounds, operation.fusion_tier, operation.backend_target)
    if isinstance(operation, SelectTemplate):
        return ("SelectTemplate", operation.target, operation.tier, operation.template_id, operation.params)
    return ("Other", _freeze_cache_value(operation))


def _dedup_and_order_catlass_variants(specs: Sequence[CatlassKernelSpec]) -> tuple[CatlassKernelSpec, ...]:
    """Order CATLASS variants deterministically, deduplicating only by full executable selection params."""
    by_exec_key: dict[tuple[str, tuple[tuple[str, str | int | bool], ...]], CatlassKernelSpec] = {}
    for spec in specs:
        by_exec_key.setdefault((spec.template_id, _catlass_select_params(spec)), spec)
    ordered = sorted(
        by_exec_key.values(),
        key=lambda sp: (
            _CATLASS_TEMPLATE_RANK.get(sp.template_id, len(_CATLASS_TEMPLATE_PRIORITY)),
            sp.template_id,
            _catlass_select_params(sp),
        ),
    )
    return tuple(ordered)


def _build_moe_megamoe_candidate(
    region: SemanticRegion,
    phase_map: Mapping[str, tuple[OpSpec, ...]],
    spec: Mapping[str, Any],
    ops_by_id: Mapping[str, OpSpec],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    score: float,
    participant: _ParticipantScope,
) -> tuple[tuple[float, WitnessCandidate] | None, WitnessRejection | None]:
    """Path A: gate MegaMoE/MC2 strictly on L3 physical hardware feasibility."""
    cand_id = f"moe_megamoe:{region.region_id}"
    ok, reason = validate_megamoe_hardware_contract(
        datapath,
        arch_family=str(spec["arch_family"]),
        ep_world_size=int(spec["ep_world_size"]),
        num_experts=int(spec["num_experts"]),
        hidden_dim=int(spec["hidden_dim"]),
        activation=str(spec["activation"]),
        aic_budget=aic_budget,
        aiv_budget=aiv_budget,
    )
    if not ok:
        detail = f"ep={spec['ep_world_size']}:E={spec['num_experts']}:H={spec['hidden_dim']}:act={spec['activation']}"
        return None, WitnessRejection(cand_id, WITNESS_FAMILY_MOE_BLOCK, reason, detail, (region.region_id,))
    members = _select_megamoe_member_chain(phase_map, ops_by_id)
    if not members:
        return None, WitnessRejection(cand_id, WITNESS_FAMILY_MOE_BLOCK, "megamoe_non_convex_or_split_domain", "", (region.region_id,))
    gmm2_in = _gmm2_in_dim(int(spec["moe_intermediate"]), str(spec["activation"]))
    ws_bytes = max(0, int(round(int(spec["routed_rows"]) * _mx_row_bytes(gmm2_in, str(spec["input_dtype"])))))
    cand, rej = _build_fuse_candidate(
        candidate_id=cand_id, family=WITNESS_FAMILY_MOE_BLOCK, region_ids=(region.region_id,),
        chain=members, ops_by_id=ops_by_id, abi_id=_MOE_MEGAMOE_ABI,
        fusion_tier="K3_dsl_pipeline", backend_target="ascendc", extra_hbm_workspace_bytes=ws_bytes,
        provenance=(
            ("moe_path", "megamoe_mc2"), ("contract_status", reason),
            ("ep_world_size", str(spec["ep_world_size"])), ("activation", str(spec["activation"])),
        ),
    )
    if cand is None:
        return None, rej
    placed = (_make_placed_workspace_grant(cand_id, cand_id, ws_bytes, participant),)
    return (score, replace(cand, placed_hbm_workspaces=placed)), None


def _build_moe_explicit_alltoall_candidates(
    region: SemanticRegion,
    phase_map: Mapping[str, tuple[OpSpec, ...]],
    spec: Mapping[str, Any],
    tail_legality: GroupedGemmTailSplitLegality,
    ops_by_id: Mapping[str, OpSpec],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    score: float,
    *,
    participant: _ParticipantScope,
    compile_memo: _WitnessCompileMemo | None = None,
) -> tuple[list[tuple[float, WitnessCandidate]], list[WitnessRejection]]:
    """Path B: explicit AllToAll + fused grouped-GEMM/SwiGLU/Quant preserving ``moe_weighted_unpermute``."""
    protected_ids = frozenset(
        op.op_id for op in (*phase_map.get("cross_rank_dispatch", ()), *phase_map.get("cross_rank_combine", ()))
    )
    up_ops = tuple(op for op in phase_map.get("grouped_expert_gemm_up", ()) if not _is_protected_moe_comm_or_unpermute(op, protected_ids))
    act_ops = tuple(op for op in phase_map.get("gated_activation", ()) if not _is_protected_moe_comm_or_unpermute(op, protected_ids))
    down_ops = tuple(op for op in phase_map.get("grouped_expert_gemm_down", ()) if not _is_protected_moe_comm_or_unpermute(op, protected_ids))
    op_order = {oid: idx for idx, oid in enumerate(ops_by_id)}

    out_cands: list[tuple[float, WitnessCandidate]] = []
    out_rejs: list[WitnessRejection] = []
    base_prov = (
        ("preserves_explicit_alltoall", "true"),
        ("preserves_moe_weighted_unpermute", "true"),
        ("tail_split_permitted", str(tail_legality.tail_split_permitted).lower()),
        ("tail_split_reason", tail_legality.reason),
        ("trailing_empty_groups", str(tail_legality.trailing_empty_groups)),
    )

    if len(act_ops) >= 2 and int(spec["routed_rows"]) > 0:
        act_chain = tuple(sorted(act_ops, key=lambda op: op_order.get(op.op_id, 0)))
        if len({_op_execution_domain(op) for op in act_chain}) == 1 and _is_chain_convex(act_chain, ops_by_id):
            act_id = f"moe_act_quant:{region.region_id}"
            fuse_spec, rej = _compile_vector_chain_ub_witness(
                act_chain, datapath, region_id=act_id, family=WITNESS_FAMILY_MOE_BLOCK,
                region_ids=(region.region_id,), allow_tilelang=False, allow_online_reduce=False,
                compile_memo=compile_memo,
            )
            if fuse_spec is not None and rej is None:
                ub_peak = int(next((p.peak_bytes for p in fuse_spec.tile_solution.pool_peaks if p.pool == "ub"), 0))
                ub_wall = int(next((p.capacity_bytes for p in fuse_spec.tile_solution.pool_peaks if p.pool == "ub"), datapath.usable_bytes("ub")))
                act_abi = _MOE_SITU_QUANT_ABI if str(spec["activation"]) in {"situ", "situglu"} else _MOE_SWIGLU_QUANT_ABI
                cand, ub_rej = _build_fuse_candidate(
                    candidate_id=act_id, family=WITNESS_FAMILY_MOE_BLOCK, region_ids=(region.region_id,),
                    chain=act_chain, ops_by_id=ops_by_id, abi_id=act_abi, fusion_tier="K1_shipping",
                    backend_target="ascendc", ub_peak_bytes=ub_peak, ub_wall_bytes=ub_wall, fuse_spec=fuse_spec,
                    provenance=(("moe_path", "explicit_alltoall_act_quant"), ("kernel_abi", act_abi), *base_prov),
                )
                if cand is not None:
                    out_cands.append((score, cand))
                elif ub_rej is not None:
                    out_rejs.append(ub_rej)
            elif rej is not None:
                out_rejs.append(rej)

    if up_ops and act_ops and aic_budget >= 1 and aiv_budget >= 1:
        gmm_act_chain = tuple(sorted({op.op_id: op for op in (*up_ops, *act_ops)}.values(), key=lambda op: op_order.get(op.op_id, 0)))
        if len(gmm_act_chain) >= 2 and len({_op_execution_domain(op) for op in gmm_act_chain}) == 1 and _is_chain_convex(gmm_act_chain, ops_by_id):
            gmm_id = f"moe_grouped_act:{region.region_id}"
            if datapath.has_l0c_to_ub:
                is_mx = spec["mx_mode"] is not None or str(spec["input_dtype"]) in MX_DTYPES or str(spec["weight_dtype"]) in MX_DTYPES
                gmm_abi, ws_bytes, can_emit = (_ARCH35_MX_GMM_ABI if is_mx else _GROUPED_SWIGLU_V2_ABI), 0, True
            elif datapath.has_path("l0c", "gm"):
                gmm_abi = _GROUPED_SWIGLU_V2_ABI if str(spec["input_dtype"]) in {"int8", "w4a8"} else _MOE_FUSED_GMM_ACT_ABI
                ws_bytes = int(spec["routed_rows"]) * 2 * max(1, int(spec["moe_intermediate"])) * _FP32_UPCAST_BYTES
                can_emit = True
            else:
                gmm_abi, ws_bytes, can_emit = _MOE_FUSED_GMM_ACT_ABI, 0, False
                out_rejs.append(WitnessRejection(gmm_id, WITNESS_FAMILY_MOE_BLOCK, "grouped_gemm_requires_l0c_to_gm", "", (region.region_id,)))
            if can_emit:
                cand, ub_rej = _build_fuse_candidate(
                    candidate_id=gmm_id, family=WITNESS_FAMILY_MOE_BLOCK, region_ids=(region.region_id,),
                    chain=gmm_act_chain, ops_by_id=ops_by_id, abi_id=gmm_abi, fusion_tier="K3_dsl_pipeline",
                    backend_target="ascendc", extra_hbm_workspace_bytes=ws_bytes,
                    provenance=(("moe_path", "explicit_alltoall_grouped_act"), ("kernel_abi", gmm_abi), *base_prov),
                )
                if cand is not None:
                    placed = (_make_placed_workspace_grant(gmm_id, gmm_id, ws_bytes, participant),)
                    out_cands.append((score, replace(cand, placed_hbm_workspaces=placed)))
                elif ub_rej is not None:
                    out_rejs.append(ub_rej)

    if aic_budget >= 1 and tail_legality.preserved_histogram:
        for gmm_op in (*up_ops, *down_ops):
            problem = _build_grouped_catlass_problem(gmm_op, tail_legality.preserved_histogram)
            if problem is None:
                continue
            cache_key = (
                _catlass_problem_key(problem, {}, datapath, aic_budget, aiv_budget, compile_memo=compile_memo)
                if compile_memo is not None
                else None
            )
            if compile_memo is not None and cache_key is not None and cache_key in compile_memo.catlass_moe:
                ordered_specs = compile_memo.catlass_moe[cache_key]
            else:
                try:
                    specs = builtin_template_catalog().enumerate(
                        "K2", problem, datapath, template_ids=_MOE_K2_GROUPED_TEMPLATES,
                        aic_budget=aic_budget, aiv_budget=aiv_budget,
                    )
                except ModelingError:
                    if compile_memo is not None and cache_key is not None:
                        compile_memo.catlass_moe[cache_key] = ()
                    continue
                ordered_specs = _dedup_and_order_catlass_variants(specs)
                if compile_memo is not None and cache_key is not None:
                    compile_memo.catlass_moe[cache_key] = ordered_specs
            for tpl_spec in ordered_specs:
                select_op = SelectTemplate(OpRef("atom", gmm_op.op_id), "K2", tpl_spec.template_id, _catlass_select_params(tpl_spec))
                k2_id = f"moe_k2:{gmm_op.op_id}:{tpl_spec.template_id}"
                ws_b = max(0, int(tpl_spec.workspace_bytes))
                placed = (_make_placed_workspace_grant(k2_id, gmm_op.op_id, ws_b, participant, is_catalog_backing=True),)
                out_cands.append((score, WitnessCandidate(
                    candidate_id=k2_id,
                    family=WITNESS_FAMILY_MOE_BLOCK, region_ids=(region.region_id,),
                    operations=(select_op,), catlass_spec=tpl_spec, extra_hbm_workspace_bytes=ws_b,
                    placed_hbm_workspaces=placed,
                    provenance=(("moe_path", "explicit_alltoall_k2_grouped"), ("template_id", tpl_spec.template_id), *base_prov),
                )))
    return out_cands, out_rejs


def _enumerate_moe_participant_candidates(
    region: SemanticRegion,
    participant: _ParticipantScope,
    ctx: _WitnessScenarioContext,
    aic_budget: int,
    aiv_budget: int,
    score: float,
) -> tuple[list[tuple[float, WitnessCandidate]], list[WitnessRejection], GroupedGemmTailSplitLegality] | None:
    """Enumerate all untruncated local MoE candidates for one participating rank/replica."""
    rep_ops = participant.ops_by_id
    phase_map = {
        phase: tuple(rep_ops[oid] for oid in oids if oid in rep_ops)
        for phase, oids in region.moe_phase_op_ids
    }
    up_ops = phase_map.get("grouped_expert_gemm_up", ())
    down_ops = phase_map.get("grouped_expert_gemm_down", ())
    if (not up_ops and not down_ops) or (up_ops and down_ops and {op.op_id for op in up_ops} == {op.op_id for op in down_ops}):
        return None
    histogram = _resolve_moe_region_histogram(up_ops, down_ops, ctx, replica=participant.replica)
    tail_legality = check_grouped_gemm_tail_split_legality(histogram)
    spec = _extract_moe_region_spec(region, phase_map, ctx, tail_legality.preserved_histogram)
    local_cands: list[tuple[float, WitnessCandidate]] = []
    local_rejs: list[WitnessRejection] = []
    if up_ops and down_ops:
        megamoe_cand, megamoe_rej = _build_moe_megamoe_candidate(
            region, phase_map, spec, rep_ops, participant.datapath, aic_budget, aiv_budget, score, participant,
        )
        if megamoe_cand is not None:
            local_cands.append(megamoe_cand)
        if megamoe_rej is not None:
            local_rejs.append(megamoe_rej)
    path_b_cands, path_b_rejs = _build_moe_explicit_alltoall_candidates(
        region, phase_map, spec, tail_legality, rep_ops, participant.datapath, aic_budget, aiv_budget, score,
        participant=participant, compile_memo=ctx.compile_memo,
    )
    local_cands.extend(path_b_cands)
    local_rejs.extend(path_b_rejs)
    return local_cands, local_rejs, tail_legality


def _intersect_moe_region_candidates(
    per_participant: Sequence[tuple[list[tuple[float, WitnessCandidate]], GroupedGemmTailSplitLegality]],
) -> list[tuple[float, WitnessCandidate]]:
    """Intersect local MoE variants across all participants before applying any per-site/family caps."""
    if not per_participant:
        return []
    first_cands, _ = per_participant[0]
    by_participant_key: list[dict[tuple[Any, ...], tuple[float, WitnessCandidate]]] = []
    for local_cands, _ in per_participant:
        keyed: dict[tuple[Any, ...], tuple[float, WitnessCandidate]] = {}
        for sc, cand in local_cands:
            vkey = tuple(_operation_intersection_key(op) for op in cand.operations)
            keyed.setdefault(vkey, (sc, cand))
        by_participant_key.append(keyed)

    shared_tail_ok = all(leg.tail_split_permitted for _, leg in per_participant)
    disallow_reason = next(
        (leg.reason for _, leg in per_participant if not leg.tail_split_permitted),
        "original_last_group_tail_split_permitted",
    )
    max_trailing_empty = max((leg.trailing_empty_groups for _, leg in per_participant), default=0)

    merged: list[tuple[float, WitnessCandidate]] = []
    k2_counts_by_op: dict[str, int] = defaultdict(int)
    seen_cid_counts: dict[str, int] = defaultdict(int)
    seen_keys: set[tuple[Any, ...]] = set()
    for sc, first_cand in first_cands:
        vkey = tuple(_operation_intersection_key(op) for op in first_cand.operations)
        if vkey in seen_keys or not all(vkey in pmap for pmap in by_participant_key[1:]):
            continue
        seen_keys.add(vkey)
        instances = [pmap[vkey][1] for pmap in by_participant_key]
        prov_map = dict(first_cand.provenance)
        if prov_map.get("uses_tail_split") == "true" and not shared_tail_ok:
            continue
        if first_cand.candidate_id.startswith("moe_k2:") and first_cand.operations:
            target_id = getattr(getattr(first_cand.operations[0], "target", None), "id", first_cand.candidate_id)
            if k2_counts_by_op[target_id] >= _MAX_MOE_K2_TEMPLATES_PER_SITE:
                continue
            k2_counts_by_op[target_id] += 1
        updated_prov = []
        for k, v in first_cand.provenance:
            if k == "tail_split_permitted":
                updated_prov.append((k, str(shared_tail_ok).lower()))
            elif k == "tail_split_reason":
                updated_prov.append((k, disallow_reason))
            elif k == "trailing_empty_groups":
                updated_prov.append((k, str(max_trailing_empty)))
            else:
                updated_prov.append((k, v))
        placed_grants = tuple(g for inst in instances for g in inst.placed_hbm_workspaces)
        max_ws = max((int(g.allocated_bytes) for g in placed_grants), default=max(int(i.extra_hbm_workspace_bytes) for i in instances))
        ub_peak = max(int(i.ub_peak_bytes) for i in instances)
        positive_walls = [int(i.ub_wall_bytes) for i in instances if int(i.ub_wall_bytes) > 0]
        ub_wall = min(positive_walls) if positive_walls else 0
        base_cid = first_cand.candidate_id
        cid_idx = seen_cid_counts[base_cid]
        seen_cid_counts[base_cid] = cid_idx + 1
        final_cid = base_cid if cid_idx == 0 else f"{base_cid}:v{cid_idx}"
        merged.append((
            sc,
            replace(
                first_cand,
                candidate_id=final_cid,
                ub_peak_bytes=ub_peak,
                ub_wall_bytes=ub_wall,
                extra_hbm_workspace_bytes=max_ws,
                placed_hbm_workspaces=placed_grants,
                provenance=tuple(updated_prov),
            ),
        ))
    return merged


def _generate_moe_block_candidates(
    regions: Sequence[SemanticRegion],
    ops_by_id: Mapping[str, OpSpec],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    bottleneck_ops: Mapping[str, float],
    *,
    scenario_context: _WitnessScenarioContext,
) -> tuple[tuple[WitnessCandidate, ...], tuple[WitnessRejection, ...]]:
    """Family 3: forward MoE / MC2 / MegaMoE + explicit AllToAll + grouped GEMM witnesses."""
    del ops_by_id
    ctx = scenario_context
    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []
    target_replicas = (
        (ctx.explicit_replica,) if ctx.explicit_replica is not None
        else (tuple(sorted(ctx.ops_by_replica)) or (ctx.active_replica,))
    )

    for region in regions:
        if region.kind != "moe_block":
            continue
        score = sum(float(bottleneck_ops.get(oid, 0.0)) for oid in region.op_ids)
        all_participants = _resolve_stage_participants(int(region.stage), target_replicas, ctx, datapath)
        active_participants = [
            p for p in all_participants
            if any(
                oid in p.ops_by_id
                for phase, oids in region.moe_phase_op_ids
                if phase in {"grouped_expert_gemm_up", "grouped_expert_gemm_down"}
                for oid in oids
            )
        ]
        if not active_participants:
            continue
        shared_aic = min(int(aic_budget), *(int(p.datapath.aic_count) for p in active_participants))
        shared_aiv = min(int(aiv_budget), *(int(p.datapath.aiv_count) for p in active_participants))
        per_participant: list[tuple[list[tuple[float, WitnessCandidate]], GroupedGemmTailSplitLegality]] = []
        for participant in active_participants:
            res = _enumerate_moe_participant_candidates(region, participant, ctx, shared_aic, shared_aiv, score)
            if res is None:
                continue
            local_cands, local_rejs, tail_legality = res
            rejections.extend(local_rejs)
            per_participant.append((local_cands, tail_legality))
        candidates.extend(_intersect_moe_region_candidates(per_participant))

    def _sort_key(item: tuple[float, WitnessCandidate]) -> tuple[float, int, str]:
        sc, cand = item
        if cand.candidate_id.startswith("moe_act_quant:"):
            tier = _MOE_TIER_ACT_QUANT
        elif cand.candidate_id.startswith("moe_k2:"):
            tier = _MOE_TIER_K2
        elif cand.candidate_id.startswith("moe_megamoe:"):
            tier = _MOE_TIER_MEGAMOE
        else:
            tier = _MOE_TIER_GROUPED_ACT
        return (-sc, tier, cand.candidate_id)

    candidates.sort(key=_sort_key)
    return tuple(cand for _, cand in candidates[:_MAX_FAMILY_CANDIDATES]), tuple(rejections)


def validate_flash_mla_score_slot_sync(
    *,
    is_flash: bool,
    score_slots: int,
    release_stages: tuple[str, ...],
    required_ub_bytes: int = 0,
    available_ub_bytes: int = 0,
) -> tuple[bool, str]:
    """Delegate FlashMLA/PagedMLA ``score_release0`` sync & UB fit to L3 ``paged_mla.py``."""
    verdict = check_flash_mla_physical_feasibility(
        is_flash=is_flash,
        score_slots=score_slots,
        release_stages=release_stages,
        required_ub_bytes=required_ub_bytes,
        available_ub_bytes=available_ub_bytes,
    )
    return verdict.feasible, verdict.reason_code


def _extract_flash_mla_sync_contract(
    op: OpSpec,
    meta: Mapping[str, Any],
    datapath: DatapathCapabilitySpec,
    *,
    force_flash: bool,
    requested_abi: str | None = None,
) -> tuple[PagedMlaSyncContract, int, tuple[str, ...]]:
    """Derive canonical ``PagedMlaSyncContract``, score slots, and release stages via single ABI owner."""
    arch_id = str(datapath.arch_id)
    native_abi = resolve_paged_mla_native_abi(
        op, arch_id=arch_id, requested_abi=requested_abi, force_flash=force_flash,
    )
    contract = resolve_paged_mla_sync_contract(
        op, datapath.aic_count, arch_id=arch_id, requested_abi=native_abi, force_flash=force_flash,
    )
    geom_map = meta.get("paged_mla_geometry") if isinstance(meta.get("paged_mla_geometry"), Mapping) else {}
    raw_slots = meta.get("flash_mla_score_slots") if "flash_mla_score_slots" in meta else geom_map.get("score_slots")
    score_slots = int(raw_slots) if raw_slots is not None else contract.score_slots

    raw_stages = meta.get("flash_mla_release_stages") if "flash_mla_release_stages" in meta else geom_map.get("release_stages")
    if isinstance(raw_stages, (tuple, list)):
        release_stages = tuple(str(s).strip() for s in raw_stages if str(s).strip())
    elif isinstance(raw_stages, str) and raw_stages.strip():
        release_stages = tuple(tok.strip() for tok in raw_stages.split(",") if tok.strip())
    else:
        release_stages = contract.release_stages
    return contract, score_slots, release_stages


def _build_flash_mla_alternative_op(op: OpSpec, *, target_abi: str = FLASH_ABI) -> OpSpec:
    """Build a target-declared FlashMLA alternative ``OpSpec`` preserving physical geometry & dispatch."""
    meta = dict(op.metadata)
    for key in (
        "requested_abi", "aclnn_symbol", "native_attention_abi",
        "flash_mla_score_slots", "flash_mla_release_stages", "is_flash_mla",
    ):
        meta.pop(key, None)
    raw_contract = meta.get("paged_mla_contract")
    if isinstance(raw_contract, Mapping):
        cleaned_contract = {k: v for k, v in raw_contract.items() if k != "abi"}
        cleaned_contract["abi"] = target_abi
        meta["paged_mla_contract"] = cleaned_contract
    raw_geom = meta.get("paged_mla_geometry")
    if isinstance(raw_geom, Mapping):
        cleaned_geom = {
            k: v for k, v in raw_geom.items()
            if k not in {"native_abi", "score_slots", "release_stages"}
        }
        meta["paged_mla_geometry"] = cleaned_geom
    meta["requested_abi"] = target_abi
    return replace(op, metadata=tuple(meta.items()))


def _views_explicitly_empty(views: Sequence[RequestView] | None) -> bool:
    """True iff explicit request views were supplied and contain zero active logical queries."""
    return views is not None and not any(not v.padding and int(v.logical_q_len) > 0 for v in views)


def _compute_paged_mla_split_workspace(attn_op: OpSpec) -> int:
    geom = dict(attn_op.metadata).get("paged_mla_geometry")
    if not isinstance(geom, Mapping):
        return 0
    splits = int(geom.get("effective_kv_splits") or geom.get("kv_splits") or 1)
    if splits <= 1:
        return 0
    queries = max(1, int(geom.get("active_sequence_count") or 1))
    heads = max(1, int(geom.get("heads") or PAGED_MLA_HEAD_TILE))
    return splits * queries * heads * ((MLA_KV_LORA_DIM + _FLASH_MLA_SPLIT_STATS_SCALARS) * _FP32_UPCAST_BYTES)


def _build_direct_dsl_candidates(
    region: SemanticRegion,
    region_ops: Sequence[OpSpec],
    all_ops: Sequence[OpSpec],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    score: float,
    *,
    family: str,
    allowed_kernels: frozenset[str],
    prefix: str,
    aic_for_kernel: Callable[[str, int], int],
    precheck: Callable[[OpSpec, str, Any, Mapping[str, Any]], tuple[int, int, tuple[tuple[str, str], ...], WitnessRejection | None]],
    compile_memo: _WitnessCompileMemo | None = None,
) -> tuple[list[tuple[float, WitnessCandidate]], list[WitnessRejection], set[str]]:
    """Shared binder for direct ``catalog_replay``-eligible K3 DSL ops with fail-closed UB check."""
    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []
    covered_ops: set[str] = set()
    ub_wall = int(datapath.usable_bytes("ub"))
    state_tag = ",".join(slot.kind for slot in region.state_slots)

    for op in region_ops:
        meta = dict(op.metadata)
        for index, identifier, problem, members in _dsl_declarations(op):
            kernel = "dsl." + identifier.removeprefix("dsl.").partition(".")[0]
            if kernel not in allowed_kernels or op.op_id not in members or not _convex_members(all_ops, members):
                continue
            extra_ub, extra_ws, extra_prov, pre_rej = precheck(op, kernel, problem, meta)
            if pre_rej is not None:
                rejections.append(pre_rej)
                continue
            specs, enum_rej = _enumerate_dsl_specs(
                problem, datapath, template_id=identifier,
                aic_budget=aic_for_kernel(kernel, aic_budget), aiv_budget=aiv_budget,
                candidate_id=f"{prefix}:{kernel}:{op.op_id}", family=family,
                region_ids=(region.region_id,), all_variants=True, compile_memo=compile_memo,
            )
            if enum_rej is not None:
                rejections.append(enum_rej)
                continue
            refs = tuple(OpRef("atom", oid) for oid in members)
            tail_meta = next((dict(item.metadata) for item in all_ops if item.op_id == members[-1]), {})
            for spec in specs:
                ub_peak = max(0, int(spec.ub_peak_bytes), extra_ub)
                cand_id = f"{prefix}:{spec.kernel_id}:{op.op_id}"
                if ub_wall > 0 and ub_peak > ub_wall:
                    rejections.append(WitnessRejection(cand_id, family, _UB_OVERFLOW_REJECT_REASON, f"ub_peak={ub_peak}>ub_wall={ub_wall}", (region.region_id,)))
                    continue
                params: tuple[tuple[str, str | int | bool], ...] = (
                    ("aic_budget", spec.aic_budget), ("aiv_budget", spec.aiv_budget), ("declaration", index),
                )
                if len(refs) == 1:
                    edit_op: Any = SelectTemplate(refs[0], "K3", spec.kernel_id, params)
                elif "dsl_preserve_ports" in tail_meta:
                    full_params = params + (("declaring_op", op.op_id), ("variant", spec.template_variant))
                    edit_op = FuseRegion(
                        refs, tuple(tail_meta["dsl_preserve_ports"]), (KernelBoundary(spec.kernel_id, refs, full_params),),
                        fusion_tier="K3_dsl_pipeline", backend_target="tilelang",
                        ub_peak_bytes=ub_peak, ub_wall_bytes=ub_wall,
                    )
                else:
                    continue
                covered_ops.update(members)
                candidates.append((score, WitnessCandidate(
                    candidate_id=cand_id, family=family, region_ids=(region.region_id,),
                    operations=(edit_op,), dsl_spec=spec, ub_peak_bytes=ub_peak, ub_wall_bytes=ub_wall,
                    extra_hbm_workspace_bytes=max(0, int(spec.workspace_bytes_total)) + extra_ws,
                    provenance=(("dsl_kernel", spec.kernel_id), ("dsl_variant", spec.template_variant), *extra_prov, ("state_slots", state_tag)),
                )))
    return candidates, rejections, covered_ops


def _build_mla_prolog_witness_candidates(
    region: SemanticRegion,
    all_ops: Sequence[OpSpec],
    ops_by_id: Mapping[str, OpSpec],
    op_order: Mapping[str, int],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    scenario_context: _WitnessScenarioContext,
    score: float,
) -> tuple[list[tuple[float, WitnessCandidate]], list[WitnessRejection]]:
    """Build forward ``dsl.mla_prolog_v4`` witnesses delegating problem construction to ``dsl_catalog``."""
    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []
    seen_groups: set[tuple[str, ...]] = set()
    geom = scenario_context.geometry_for(int(region.layer))
    q_plan, step_req = scenario_context.quant_plan, scenario_context.step_request
    rep_views = scenario_context.request_views_for()
    replica = scenario_context.active_replica
    problem = (
        build_mla_prolog_problem_from_region(
            region, geom, q_plan, step_req, ops_by_id, request_views=rep_views, replica=replica,
        )
        if (geom is not None and q_plan is not None and step_req is not None and not _views_explicitly_empty(rep_views))
        else None
    )
    ub_wall = int(datapath.usable_bytes("ub"))

    for op in all_ops:
        if int(op.stage) != int(region.stage) or int(op.layer) != int(region.layer):
            continue
        for decl in dict(op.metadata).get("structure_subgraphs") or ():
            if not isinstance(decl, Mapping) or decl.get("role") != "mla_prolog":
                continue
            member_ids = tuple(str(oid) for oid in (decl.get("op_ids") or ()) if str(oid) in ops_by_id)
            if len(member_ids) < 2 or member_ids in seen_groups:
                continue
            seen_groups.add(member_ids)
            chain = _extract_convex_chain(tuple(ops_by_id[oid] for oid in member_ids), ops_by_id, op_order, allow_copy=True)
            if len(chain) < 2:
                continue
            cand_id = f"mla_prolog:{region.region_id}:{chain[0].op_id}"
            dsl_spec: DslKernelSpec | None = None
            if problem is not None:
                specs, enum_rej = _enumerate_dsl_specs(
                    problem, datapath, template_id=MLA_PROLOG, aic_budget=aic_budget, aiv_budget=aiv_budget,
                    candidate_id=cand_id, family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, region_ids=(region.region_id,),
                    compile_memo=scenario_context.compile_memo,
                )
                dsl_spec = specs[0] if specs else None
                if enum_rej is not None:
                    rejections.append(enum_rej)
            if dsl_spec is not None:
                cand, ub_rej = _build_fuse_candidate(
                    candidate_id=cand_id, family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, region_ids=(region.region_id,),
                    chain=chain, ops_by_id=ops_by_id, abi_id=_MLA_PROLOG_ABI, fusion_tier="K3_dsl_pipeline",
                    backend_target="tilelang", ub_peak_bytes=max(0, int(dsl_spec.ub_peak_bytes)), ub_wall_bytes=ub_wall,
                    extra_hbm_workspace_bytes=max(0, int(dsl_spec.workspace_bytes_total)), dsl_spec=dsl_spec,
                    provenance=(("attention_path", "mla_prolog_dsl"), ("dsl_kernel", dsl_spec.kernel_id), ("dsl_variant", dsl_spec.template_variant)),
                )
            else:
                cand, ub_rej = _build_fuse_candidate(
                    candidate_id=cand_id, family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, region_ids=(region.region_id,),
                    chain=chain, ops_by_id=ops_by_id, abi_id=_MLA_PROLOG_V3_ABI, fusion_tier="K1_shipping",
                    backend_target="ascendc", provenance=(("attention_path", "mla_prolog_shipping"),),
                )
            if cand is not None:
                candidates.append((score, cand))
            elif ub_rej is not None:
                rejections.append(ub_rej)
    return candidates, rejections


def _build_qsli_witness_candidates(
    region: SemanticRegion,
    region_ops: Sequence[OpSpec],
    ops_by_id: Mapping[str, OpSpec],
    op_order: Mapping[str, int],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    scenario_context: _WitnessScenarioContext,
    score: float,
    direct_dsl_ops: set[str],
) -> tuple[list[tuple[float, WitnessCandidate]], list[WitnessRejection]]:
    """Build forward ``dsl.quant_sparse_lightning_indexer`` witnesses via ``dsl_catalog``."""
    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []
    indexer_ops = tuple(op for op in region_ops if op.family in _INDEXER_FAMILIES)
    if not indexer_ops or ({op.op_id for op in indexer_ops} <= direct_dsl_ops):
        return candidates, rejections

    geom = scenario_context.geometry_for(int(region.layer))
    q_plan, step_req = scenario_context.quant_plan, scenario_context.step_request
    rep_views = scenario_context.request_views_for()
    replica = scenario_context.active_replica
    qsli_prob = (
        build_qsli_problem_from_region(
            region, geom, q_plan, step_req, ops_by_id, request_views=rep_views, replica=replica,
        )
        if (geom is not None and q_plan is not None and step_req is not None and not _views_explicitly_empty(rep_views))
        else None
    )
    qsli_id = f"qsli:{region.region_id}:{indexer_ops[0].op_id}"
    qsli_spec: DslKernelSpec | None = None
    if qsli_prob is not None:
        specs, enum_rej = _enumerate_dsl_specs(
            qsli_prob, datapath, template_id=QSLI, aic_budget=min(int(aic_budget), QSLI_MAX_CUBE_WORKERS),
            aiv_budget=aiv_budget, candidate_id=qsli_id, family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE,
            region_ids=(region.region_id,), compile_memo=scenario_context.compile_memo,
        )
        qsli_spec = specs[0] if specs else None
        if enum_rej is not None:
            rejections.append(enum_rej)

    idx_pool = tuple(op for op in region_ops if op.family in _INDEXER_FAMILIES or op.family in {"rotary", "cast", "quantize"})
    idx_chain = _extract_convex_chain(idx_pool, ops_by_id, op_order, allow_copy=False)
    if len(idx_chain) >= 2 and any(op.family in _INDEXER_FAMILIES for op in idx_chain):
        ub_wall = int(datapath.usable_bytes("ub"))
        ub_peak = max(0, int(qsli_spec.ub_peak_bytes)) if qsli_spec is not None else 0
        cand, ub_rej = _build_fuse_candidate(
            candidate_id=qsli_id, family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, region_ids=(region.region_id,),
            chain=idx_chain, ops_by_id=ops_by_id, abi_id=_QSLI_FUSED_ABI,
            fusion_tier="K3_dsl_pipeline" if qsli_spec is not None else "K2_epilogue",
            backend_target="tilelang" if qsli_spec is not None else "ascendc",
            ub_peak_bytes=ub_peak, ub_wall_bytes=ub_wall if qsli_spec is not None else 0,
            extra_hbm_workspace_bytes=max(0, int(qsli_spec.workspace_bytes_total)) if qsli_spec is not None else 0,
            dsl_spec=qsli_spec,
            provenance=(("attention_path", "sparse_lightning_indexer"), ("dsl_kernel", qsli_spec.kernel_id if qsli_spec is not None else "")),
        )
        if cand is not None:
            candidates.append((score, cand))
        elif ub_rej is not None:
            rejections.append(ub_rej)
    return candidates, rejections


def _build_flash_and_mqsmla_candidates(
    region: SemanticRegion,
    region_ops: Sequence[OpSpec],
    ops_by_id: Mapping[str, OpSpec],
    op_order: Mapping[str, int],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    scenario_context: _WitnessScenarioContext,
    score: float,
    direct_dsl_ops: set[str],
) -> tuple[list[tuple[float, WitnessCandidate]], list[WitnessRejection]]:
    """[Cohesive-Pipeline] Build forward MQSMLA and FlashMLA/PagedMLA witnesses gated by L3 ``paged_mla`` physics."""
    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []
    attn_ops = tuple(op for op in region_ops if op.family in _ATTENTION_CORE_FAMILIES)
    if not attn_ops:
        return candidates, rejections

    slot_kinds = {slot.kind for slot in region.state_slots}
    primary_attn = attn_ops[-1]
    attn_meta = dict(primary_attn.metadata)
    is_mqs_dsl = str(attn_meta.get("dsl_kernel") or "").strip() == MQSMLA
    flash_id = f"flash_mla:{region.region_id}:{primary_attn.op_id}"
    try:
        contract, score_slots, release_stages = _extract_flash_mla_sync_contract(
            primary_attn, attn_meta, datapath, force_flash=is_mqs_dsl,
        )
    except ModelingError as exc:
        code, detail = _error_code_and_detail(exc)
        rejections.append(WitnessRejection(flash_id, WITNESS_FAMILY_ATTENTION_MLA_SPARSE, code, detail, (region.region_id,)))
        return candidates, rejections
    is_flash = contract.is_flash
    ub_wall = int(datapath.usable_bytes("ub"))
    base_ub_need = int(contract.ub_bytes)
    sync_check = FlashMlaScoreSlotCheck.evaluate(
        is_flash=is_flash, score_slots=score_slots, release_stages=release_stages,
        required_ub_bytes=base_ub_need, available_ub_bytes=ub_wall,
    )
    if not sync_check.passed:
        rejections.append(WitnessRejection(
            flash_id, WITNESS_FAMILY_ATTENTION_MLA_SPARSE, sync_check.reason,
            f"is_flash={is_flash}:slots={score_slots}:stages={','.join(release_stages)}:ub={base_ub_need}/{ub_wall}",
            (region.region_id,),
        ))
        return candidates, rejections

    mqs_spec: DslKernelSpec | None = None
    is_sparse = "dsa_sparse_index" in slot_kinds or "n_ori" in attn_meta or "n_cmp" in attn_meta
    if is_sparse and primary_attn.op_id not in direct_dsl_ops:
        geom = scenario_context.geometry_for(int(region.layer))
        q_plan, step_req = scenario_context.quant_plan, scenario_context.step_request
        rep_views = scenario_context.request_views_for()
        replica = scenario_context.active_replica
        mqs_prob = (
            build_mqsmla_problem_from_region(
                region, geom, q_plan, step_req, ops_by_id, request_views=rep_views, replica=replica,
            )
            if (geom is not None and q_plan is not None and step_req is not None and not _views_explicitly_empty(rep_views))
            else None
        )
        if mqs_prob is not None:
            specs, enum_rej = _enumerate_dsl_specs(
                mqs_prob, datapath, template_id=MQSMLA, aic_budget=aic_budget, aiv_budget=aiv_budget,
                candidate_id=f"mqsmla:{region.region_id}:{primary_attn.op_id}",
                family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, region_ids=(region.region_id,),
                compile_memo=scenario_context.compile_memo,
            )
            mqs_spec = specs[0] if specs else None
            if enum_rej is not None:
                rejections.append(enum_rej)

    attn_pool = tuple(op for op in region_ops if op.family in _ATTENTION_CORE_FAMILIES or op.family in {"copy", "rotary", "cache_store"})
    attn_chain = _extract_convex_chain(attn_pool, ops_by_id, op_order, allow_copy=True)
    if len(attn_chain) >= 2 and any(op.family in _ATTENTION_CORE_FAMILIES for op in attn_chain):
        if mqs_spec is not None:
            cand_id = f"mqsmla:{region.region_id}:{primary_attn.op_id}"
            abi_id = contract.native_abi if contract.native_abi in MQS_ABIS else MQS_ABI
            ws_bytes, ub_peak = max(0, int(mqs_spec.workspace_bytes_total)), max(0, int(mqs_spec.ub_peak_bytes))
            tier: Literal["K3_dsl_pipeline", "K1_shipping"] = "K3_dsl_pipeline"
            backend_t: Literal["tilelang", "ascendc"] = "tilelang"
        else:
            cand_id = flash_id if is_flash else f"paged_mla:{region.region_id}:{primary_attn.op_id}"
            abi_id = contract.native_abi
            ws_bytes, ub_peak = _compute_paged_mla_split_workspace(primary_attn), base_ub_need
            tier, backend_t = "K1_shipping", "ascendc"
        tile_meta = f"{contract.head_tile}x{contract.key_tile}"
        cand, ub_rej = _build_fuse_candidate(
            candidate_id=cand_id, family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, region_ids=(region.region_id,),
            chain=attn_chain, ops_by_id=ops_by_id, abi_id=abi_id, fusion_tier=tier, backend_target=backend_t,
            ub_peak_bytes=ub_peak, ub_wall_bytes=ub_wall, extra_hbm_workspace_bytes=ws_bytes, dsl_spec=mqs_spec,
            provenance=(
                ("attention_path", "mqsmla_dsl" if mqs_spec is not None else ("flash_mla" if is_flash else "paged_mla")),
                ("native_abi", abi_id),
                ("flash_mla_score_slots", str(sync_check.score_slots)),
                ("flash_mla_release_stages", ",".join(sync_check.release_stages)),
                ("flash_mla_sync_status", sync_check.reason),
                ("tile_geometry", tile_meta),
            ),
        )
        if cand is not None:
            candidates.append((score, cand))
        elif ub_rej is not None:
            rejections.append(ub_rej)

        # When Arch35 paged MLA resolves to FIA_ABI, validate an explicit target-declared FlashMLA alternative.
        geom_map = attn_meta.get("paged_mla_geometry") if isinstance(attn_meta.get("paged_mla_geometry"), Mapping) else {}
        if mqs_spec is None and contract.native_abi == FIA_ABI and datapath.arch_id == _ARCH35_ID and bool(geom_map):
            alt_id = f"flash_mla_alt:{region.region_id}:{primary_attn.op_id}"
            alt_op = _build_flash_mla_alternative_op(primary_attn, target_abi=FLASH_ABI)
            try:
                alt_contract, alt_slots, alt_stages = _extract_flash_mla_sync_contract(
                    alt_op, dict(alt_op.metadata), datapath, force_flash=True, requested_abi=FLASH_ABI,
                )
            except ModelingError as exc:
                code, detail = _error_code_and_detail(exc)
                rejections.append(WitnessRejection(alt_id, WITNESS_FAMILY_ATTENTION_MLA_SPARSE, code, detail, (region.region_id,)))
                return candidates, rejections
            flash_ub_need = int(alt_contract.ub_bytes)
            alt_sync = FlashMlaScoreSlotCheck.evaluate(
                is_flash=alt_contract.is_flash,
                score_slots=alt_slots,
                release_stages=alt_stages,
                required_ub_bytes=flash_ub_need,
                available_ub_bytes=ub_wall,
            )
            if not alt_sync.passed:
                rejections.append(WitnessRejection(
                    alt_id, WITNESS_FAMILY_ATTENTION_MLA_SPARSE, alt_sync.reason,
                    f"is_flash={alt_contract.is_flash}:slots={alt_sync.score_slots}:ub={flash_ub_need}/{ub_wall}",
                    (region.region_id,),
                ))
            else:
                alt_cand, alt_ub_rej = _build_fuse_candidate(
                    candidate_id=alt_id, family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, region_ids=(region.region_id,),
                    chain=attn_chain, ops_by_id=ops_by_id, abi_id=alt_contract.native_abi, fusion_tier="K1_shipping",
                    backend_target="ascendc", ub_peak_bytes=flash_ub_need, ub_wall_bytes=ub_wall,
                    extra_hbm_workspace_bytes=_compute_paged_mla_split_workspace(primary_attn),
                    provenance=(
                        ("attention_path", "flash_mla_alternative"),
                        ("native_abi", alt_contract.native_abi),
                        ("flash_mla_score_slots", str(alt_sync.score_slots)),
                        ("flash_mla_release_stages", ",".join(alt_sync.release_stages)),
                        ("flash_mla_sync_status", alt_sync.reason),
                        ("tile_geometry", f"{alt_contract.head_tile}x{alt_contract.key_tile}"),
                    ),
                )
                if alt_cand is not None:
                    candidates.append((score, alt_cand))
                elif alt_ub_rej is not None:
                    rejections.append(alt_ub_rej)
    return candidates, rejections


def _build_softmax_and_preprocess_candidates(
    region: SemanticRegion,
    region_ops: Sequence[OpSpec],
    ops_by_id: Mapping[str, OpSpec],
    op_order: Mapping[str, int],
    datapath: DatapathCapabilitySpec,
    score: float,
    *,
    compile_memo: _WitnessCompileMemo | None = None,
) -> tuple[list[tuple[float, WitnessCandidate]], list[WitnessRejection]]:
    """Build forward GQA/SWA/MLA preprocess UB and unfused softmax attention witnesses."""
    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []
    slot_kinds = {slot.kind for slot in region.state_slots}
    attn_mode = (
        "swa_window" if "swa_window" in slot_kinds
        else ("dsa_sparse" if "dsa_sparse_index" in slot_kinds else ("mla_latent" if "mla_latent_rope" in slot_kinds else "standard_kv"))
    )

    prep_ops = tuple(op for op in region_ops if not _op_is_matrix(op) and op.family in _ATTENTION_PREPROCESS_FAMILIES)
    prep_chain = _extract_convex_chain(prep_ops, ops_by_id, op_order, allow_copy=False)
    if len(prep_chain) >= 2:
        prep_id = f"attn_preprocess:{region.region_id}:{prep_chain[0].op_id}->{prep_chain[-1].op_id}"
        fuse_spec, rej = _compile_vector_chain_ub_witness(
            prep_chain, datapath, region_id=prep_id, family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE,
            region_ids=(region.region_id,), buffer_prefix="attn_ub", compile_memo=compile_memo,
        )
        if fuse_spec is not None:
            ub_peak = int(next((p.peak_bytes for p in fuse_spec.tile_solution.pool_peaks if p.pool == "ub"), 0))
            ub_wall = int(next((p.capacity_bytes for p in fuse_spec.tile_solution.pool_peaks if p.pool == "ub"), datapath.usable_bytes("ub")))
            cand, ub_rej = _build_fuse_candidate(
                candidate_id=prep_id, family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, region_ids=(region.region_id,),
                chain=prep_chain, ops_by_id=ops_by_id, abi_id=_QKV_PREPROCESS_FUSED_ABI, fusion_tier="K2_epilogue",
                backend_target="tilelang" if fuse_spec.backend.startswith("tilelang") else "ascendc",
                ub_peak_bytes=ub_peak, ub_wall_bytes=ub_wall, fuse_spec=fuse_spec,
                provenance=(("attention_path", "preprocess_ub"), ("attention_mode", attn_mode), ("compiled_backend", fuse_spec.backend)),
            )
            if cand is not None:
                candidates.append((score, cand))
            elif ub_rej is not None:
                rejections.append(ub_rej)
        elif rej is not None:
            rejections.append(rej)

    if region.kind != "softmax_attention":
        return candidates, rejections
    core_pool = tuple(op for op in region_ops if op.family in _ATTENTION_CORE_FAMILIES or op.family in {"rotary", "cache_store", "elementwise"})
    core_chain = _extract_convex_chain(core_pool, ops_by_id, op_order, allow_copy=False)
    if len(core_chain) >= 2 and any(op.family in _ATTENTION_CORE_FAMILIES for op in core_chain):
        has_unfused_qk = any(op.family in {"attention_qk", "attention_softmax", "attention_pv"} for op in core_chain)
        cand, ub_rej = _build_fuse_candidate(
            candidate_id=f"softmax_attn:{region.region_id}:{core_chain[0].op_id}->{core_chain[-1].op_id}",
            family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, region_ids=(region.region_id,),
            chain=core_chain, ops_by_id=ops_by_id,
            abi_id=_FLASH_ATTN_FUSED_ABI if has_unfused_qk else _ATTN_EPILOGUE_FUSED_ABI,
            fusion_tier="K1_shipping" if has_unfused_qk else "K2_epilogue", backend_target="ascendc",
            provenance=(
                ("attention_path", "softmax_core" if has_unfused_qk else "softmax_epilogue"),
                ("attention_mode", attn_mode), ("state_slots", ",".join(sorted(slot_kinds))),
            ),
        )
        if cand is not None:
            candidates.append((score, cand))
        elif ub_rej is not None:
            rejections.append(ub_rej)
    return candidates, rejections


def _generate_attention_mla_sparse_candidates(
    regions: Sequence[SemanticRegion],
    ops_by_id: Mapping[str, OpSpec],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    bottleneck_ops: Mapping[str, float],
    *,
    scenario_context: _WitnessScenarioContext,
) -> tuple[tuple[WitnessCandidate, ...], tuple[WitnessRejection, ...]]:
    """Family 4: forward Attention / MLA / Sparse K3 DSL + FlashMLA ``score_release0`` witnesses."""
    ctx = scenario_context
    all_ops = tuple(ops_by_id.values())
    op_order = {op.op_id: idx for idx, op in enumerate(all_ops)}
    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []

    for region in regions:
        if region.kind not in _ATTN_REGION_KINDS:
            continue
        region_ops = tuple(ops_by_id[oid] for oid in region.op_ids if oid in ops_by_id)
        if not region_ops:
            continue
        score = sum(float(bottleneck_ops.get(oid, 0.0)) for oid in region.op_ids)

        def _attn_precheck(
            op: OpSpec, kernel: str, _problem: Any, meta: Mapping[str, Any], _reg: SemanticRegion = region,
        ) -> tuple[int, int, tuple[tuple[str, str], ...], WitnessRejection | None]:
            if kernel == MQSMLA or bool(meta.get("is_flash_mla", False)) or "flash_mla_score_slots" in meta:
                try:
                    contract, slots, stages = _extract_flash_mla_sync_contract(
                        op, meta, datapath, force_flash=(kernel == MQSMLA or bool(meta.get("is_flash_mla", False))),
                    )
                except ModelingError as exc:
                    code, detail = _error_code_and_detail(exc)
                    return 0, 0, (), WitnessRejection(
                        f"attn_dsl:{kernel}:{op.op_id}", WITNESS_FAMILY_ATTENTION_MLA_SPARSE,
                        code, detail, (_reg.region_id,),
                    )
                sync_ok, sync_reason = validate_flash_mla_score_slot_sync(
                    is_flash=contract.is_flash, score_slots=slots, release_stages=stages,
                )
                if not sync_ok:
                    return 0, 0, (), WitnessRejection(
                        f"attn_dsl:{kernel}:{op.op_id}", WITNESS_FAMILY_ATTENTION_MLA_SPARSE,
                        sync_reason, f"slots={slots}:stages={','.join(stages)}", (_reg.region_id,),
                    )
            return 0, 0, (("region_kind", _reg.kind),), None

        direct_cands, direct_rejs, direct_ops = _build_direct_dsl_candidates(
            region, region_ops, all_ops, datapath, aic_budget, aiv_budget, score,
            family=WITNESS_FAMILY_ATTENTION_MLA_SPARSE, allowed_kernels=_ATTENTION_DSL_KERNELS,
            prefix="attn_dsl",
            aic_for_kernel=lambda k, b: min(int(b), QSLI_MAX_CUBE_WORKERS) if k == QSLI else int(b),
            precheck=_attn_precheck,
            compile_memo=ctx.compile_memo,
        )
        candidates.extend(direct_cands)
        rejections.extend(direct_rejs)

        if region.kind == "latent_attention":
            for builder_res in (
                _build_mla_prolog_witness_candidates(region, all_ops, ops_by_id, op_order, datapath, aic_budget, aiv_budget, ctx, score),
                _build_qsli_witness_candidates(region, region_ops, ops_by_id, op_order, datapath, aic_budget, aiv_budget, ctx, score, direct_ops),
                _build_flash_and_mqsmla_candidates(region, region_ops, ops_by_id, op_order, datapath, aic_budget, aiv_budget, ctx, score, direct_ops),
            ):
                candidates.extend(builder_res[0])
                rejections.extend(builder_res[1])

        prep_cands, prep_rejs = _build_softmax_and_preprocess_candidates(
            region, region_ops, ops_by_id, op_order, datapath, score, compile_memo=ctx.compile_memo,
        )
        candidates.extend(prep_cands)
        rejections.extend(prep_rejs)

    def _rank(item: tuple[float, WitnessCandidate]) -> tuple[float, int, str]:
        sc, cand = item
        if cand.candidate_id.startswith("attn_dsl:"):
            tier = _ATTN_TIER_RANK_DSL
        elif cand.candidate_id.startswith(("mla_prolog:", "mqsmla:", "flash_mla:", "paged_mla:", "flash_mla_alt:")):
            tier = _ATTN_TIER_RANK_MLA
        elif cand.candidate_id.startswith("qsli:"):
            tier = _ATTN_TIER_RANK_SPARSE
        else:
            tier = _ATTN_TIER_RANK_PREPROCESS
        return (-sc, tier, cand.candidate_id)

    candidates.sort(key=_rank)
    dedup: list[WitnessCandidate] = []
    seen: set[str] = set()
    for _, cand in candidates:
        if cand.candidate_id not in seen:
            seen.add(cand.candidate_id)
            dedup.append(cand)
            if len(dedup) >= _MAX_FAMILY_CANDIDATES:
                break
    return tuple(dedup), tuple(rejections)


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
    raw_elem = _resolve_op_dtype_bytes(dtype)
    qkv_elem = max(LINEAR_FP32_BYTES, raw_elem) if is_recurrent else raw_elem
    beta_elem = max(LINEAR_FP32_BYTES, raw_elem) if is_recurrent else raw_elem
    scratch_tokens = min(max(lengths, default=1), int(bt)) if is_recurrent else int(bt)
    scratch = scratch_tokens * (
        (2 * int(bk) + int(bv)) * qkv_elem + gate_width * LINEAR_FP32_BYTES + beta_elem + LINEAR_FP32_BYTES * int(bv)
    )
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
    wy_transform_flops_accounted: int = _LINEAR_ATTN_AUTO_WY_FLOPS,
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
        eff_accounted = required_wy_flops if int(wy_transform_flops_accounted) == _LINEAR_ATTN_AUTO_WY_FLOPS else int(wy_transform_flops_accounted)
        eff_wy_flops = eff_accounted if (wy_transform_enabled and eff_accounted >= required_wy_flops) else 0

    pre = check_linear_attn_physical_feasibility(
        chunk_size=eff_c, wy_transform_flops=eff_wy_flops, state_dtype=norm_state,
        required_ub_bytes=0, available_ub_bytes=ub_wall, is_recover_ssm=False, rollback_depth=0,
    )
    if not pre.feasible:
        return _record(False, pre.reason_code, pre.detail, wy_flops=max(0, eff_wy_flops))

    contract_meta: dict[str, Any] = {"chunk32": True} if eff_bt == LINEAR_DIAG_BLOCK_WIDTH else {}
    contract_abi = _GDN_CHUNK32_FUSED_ABI if eff_bt == LINEAR_DIAG_BLOCK_WIDTH else ""
    try:
        contract = LinearAttentionContract(
            operation=operation, lengths=tuple(int(v) for v in lengths),
            hq=int(hq), hk=int(hk), hv=int(hv), dk=int(dk), dv=int(dv),
            bt=eff_bt, bv=int(bv), bk=int(bk), dtype=dtype, state_dtype=norm_state,
            abi=contract_abi, metadata=contract_meta,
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


def _step_sequence_lengths(
    step_request: StepRequest | None,
    region_ops: Sequence[OpSpec],
    *,
    request_views: Sequence[RequestView] | None = None,
    replica: int = 0,
) -> tuple[int, ...]:
    if request_views is not None:
        return tuple(int(v.logical_q_len) for v in request_views if not v.padding and int(v.logical_q_len) > 0)
    if step_request is not None:
        raw_reqs = step_request.requests
        if isinstance(raw_reqs, Mapping):
            if replica in raw_reqs:
                return tuple(
                    int(v.logical_q_len) for v in raw_reqs[replica]
                    if not v.padding and int(v.logical_q_len) > 0
                )
        elif raw_reqs:
            return tuple(
                int(v.logical_q_len) for v in raw_reqs
                if not v.padding and int(v.logical_q_len) > 0
            )
        views = resolve_step_request_views(step_request, replica=replica, request_views=None)
        return tuple(int(v.logical_q_len) for v in views if not v.padding and int(v.logical_q_len) > 0)
    first_tok = int(region_ops[0].local_shape[0]) if region_ops and region_ops[0].local_shape else 1
    return (max(1, first_tok),)


def _find_recurrent_cache_abi(region: SemanticRegion, quant_plan: RuntimeQuantPlan | None) -> Any:
    if quant_plan is None:
        return None
    for slot in region.state_slots:
        if slot.kind in _LINEAR_STATE_SLOT_KINDS:
            abi = quant_plan.cache_abi_for(slot.cache_producer_key)
            if abi is not None:
                return abi
    for abi in quant_plan.recurrent_state_abi:
        if abi.scope == region.scope and abi.native_layer == region.layer:
            return abi
    return None


def _resolve_linear_region_geometry(
    region: SemanticRegion,
    region_ops: Sequence[OpSpec],
    scenario_context: _WitnessScenarioContext,
) -> _LinearRegionGeometry | None:
    """Resolve typed linear-attention and RecoverSSM geometry from L0 contracts (zero metadata guessing)."""
    geom = scenario_context.geometry_for(int(region.layer))
    step_req = scenario_context.step_request
    rep_views = scenario_context.request_views_for()
    replica = scenario_context.active_replica
    if _views_explicitly_empty(rep_views):
        return None
    lengths = _step_sequence_lengths(step_req, region_ops, request_views=rep_views, replica=replica)
    if not lengths:
        return None
    rec_abi = _find_recurrent_cache_abi(region, scenario_context.quant_plan)

    if region.subgraph_kind == "kda_linear_attn":
        style = "kda"
    elif region.subgraph_kind == "gdn_linear_attn":
        style = "gdn"
    elif (geom is not None and geom.attention_type == "kda") or any(op.family == "kda" for op in region_ops):
        style = "kda"
    else:
        style = "gdn"

    tp_div = geom.tp if geom is not None else 1
    hv = max(1, geom.linear_num_value_heads // tp_div) if (geom is not None and geom.linear_num_value_heads > 0) else 1
    hk = max(1, geom.linear_num_key_heads // tp_div) if (geom is not None and geom.linear_num_key_heads > 0) else hv
    if hv % hk != 0:
        hk = hv
    hq = hk
    dk = geom.linear_key_head_dim if (geom is not None and geom.linear_key_head_dim > 0) else GDN_HEAD_DIM_K
    dv = geom.linear_value_head_dim if (geom is not None and geom.linear_value_head_dim > 0) else GDN_HEAD_DIM_K
    bt = GDN_CHUNK64_TOKENS
    bv = min(LINEAR_DEFAULT_VALUE_TILE, dv)
    bk = min(LINEAR_DEFAULT_KEY_TILE, dk)

    core_ops = tuple(op for op in region_ops if op.family in (_LINEAR_ATTN_CORE_FAMILIES | _RECOVER_SSM_OP_FAMILIES))
    primary_op = core_ops[0] if core_ops else region_ops[0]
    model_act_dt = str(scenario_context.model.activation_dtype).strip().lower() if scenario_context.model is not None else ""
    op_act_dt = str((primary_op.precision_abi.input_dtype if primary_op.precision_abi and primary_op.precision_abi.input_dtype else primary_op.dtype) or "bf16").strip().lower()
    dtype = model_act_dt or op_act_dt
    state_dtype = "fp32"
    if rec_abi is not None and rec_abi.planes:
        payload = next((p for p in rec_abi.planes if p.plane_kind == "payload"), rec_abi.planes[0])
        if payload.dtype:
            state_dtype = str(payload.dtype).strip().lower()

    recover_slots = tuple(slot for slot in region.state_slots if slot.kind == "recover_ssm_ring")
    has_recover_op = region.kind == "speculative_control" or any(
        op.family in _RECOVER_SSM_OP_FAMILIES or str(dict(op.metadata).get("recover_ssm_stage") or "") in _RECOVER_SSM_SPEC_STAGES
        for op in region_ops
    )
    is_recover_ssm = bool(recover_slots) or has_recover_op or scenario_context.recover_ssm_enabled
    slot_depth = max((int(slot.rollback_depth) for slot in recover_slots), default=0)
    abi_depth = int(rec_abi.rollback_slots) if rec_abi is not None else 0
    rollback_depth = max(slot_depth, abi_depth) if is_recover_ssm else 0

    req_phase = str(step_req.phase).strip().lower() if step_req is not None else ""
    is_prefill = (
        req_phase == "prefill"
        or any(str(op.phase or "").strip().lower() == "prefill" for op in region_ops)
        or (req_phase != "decode" and max(lengths) >= LINEAR_DIAG_BLOCK_WIDTH)
    )
    accepted_tokens = 0
    explicit_views: tuple[RequestView, ...] = ()
    if rep_views is not None:
        explicit_views = tuple(v for v in rep_views if not v.padding)
    elif step_req is not None and step_req.requests:
        raw_reqs = step_req.requests.get(replica, ()) if isinstance(step_req.requests, Mapping) else step_req.requests
        explicit_views = tuple(v for v in raw_reqs if not v.padding)
    if explicit_views and not is_prefill:
        commit_counts = [
            commit_tokens_for_view(view)
            for view in explicit_views
            if (
                int(getattr(view, "draft_advanced_tokens", 0)) > 0
                or bool(getattr(view, "draft_acceptance_resolved", False))
                or int(getattr(view, "q_len", 1)) <= 1
                or region.kind == "speculative_control"
            )
        ]
        if commit_counts:
            accepted_tokens = max(commit_counts)
    operation = (
        "recover_ssm_commit" if region.kind == "speculative_control"
        else (("kda_prefill" if is_prefill else "kda_recurrent") if style == "kda" else ("gdn_prefill" if is_prefill else "gdn_recurrent"))
    )
    chunk_tokens = 1 if operation == "recover_ssm_commit" else min(max(lengths), bt)
    return _LinearRegionGeometry(
        style=style, operation=operation, lengths=lengths, hq=hq, hk=hk, hv=hv, dk=dk, dv=dv,
        chunk_tokens=chunk_tokens, bt=bt, bv=bv, bk=bk, dtype=dtype, state_dtype=state_dtype,
        live_copies=_SINGLE_BUFFER_RING_DEPTH, is_prefill=is_prefill, is_recover_ssm=is_recover_ssm,
        rollback_depth=rollback_depth, accepted_tokens=accepted_tokens,
    )


def _direct_dsl_wy_check(
    kernel: str, problem: Any, meta: Mapping[str, Any], region: SemanticRegion, datapath: DatapathCapabilitySpec,
) -> LinearAttnWyStateCheck:
    """Validate WY compute, FP32 UB residency, and RecoverSSM depth for a direct K3 DSL op."""
    recover_slots = tuple(slot for slot in region.state_slots if slot.kind == "recover_ssm_ring")
    slot_depth = max((int(slot.rollback_depth) for slot in recover_slots), default=0)
    common_kw = dict(
        dk=KDA_HEAD_DIM, dv=KDA_HEAD_DIM, datapath=datapath,
        dtype=str(meta.get("dtype") or "bf16").strip().lower(),
        state_dtype=str(meta.get("state_dtype") or "fp32").strip().lower(),
        bt=KDA_CHUNK,
        bv=int(meta.get("bv") or min(LINEAR_DEFAULT_VALUE_TILE, KDA_HEAD_DIM)),
        bk=int(meta.get("bk") or min(LINEAR_DEFAULT_KEY_TILE, KDA_HEAD_DIM)),
        live_copies=int(meta.get("state_live_copies") or _SINGLE_BUFFER_RING_DEPTH),
        wy_transform_flops_accounted=int(meta.get("wy_transform_flops_accounted", _LINEAR_ATTN_AUTO_WY_FLOPS)),
        wy_transform_enabled=bool(meta.get("wy_transform_enabled", True)),
        recover_family="kda",
    )
    if kernel == FLASH_KDA and isinstance(problem, FlashKdaProblem):
        lengths = tuple(int(v) for v in problem.lengths)
        depth = int(meta["rollback_depth"]) if "rollback_depth" in meta else slot_depth
        return validate_linear_attn_wy_and_state_equivalence(
            operation="kda_prefill", lengths=lengths, hq=int(problem.query_heads), hk=int(problem.query_heads),
            hv=int(problem.value_heads), chunk_tokens=min(max(lengths, default=1), KDA_CHUNK),
            is_recover_ssm=bool(recover_slots) or bool(meta.get("recover_ssm", False)),
            rollback_depth=depth, **common_kw,
        )
    if kernel == MEGA_KDA and isinstance(problem, MegaRecurrentKdaProblem):
        local_h = max(1, int(problem.num_heads) // max(1, int(problem.tp)))
        lengths = (int(problem.sequence),) * max(1, int(problem.batch) * int(problem.tp))
        is_rec = bool(recover_slots) or bool(problem.conv_accepted) or bool(meta.get("recover_ssm", False))
        depth = int(meta["rollback_depth"]) if "rollback_depth" in meta else (slot_depth or (int(problem.replay_capacity or problem.sequence) if is_rec else 0))
        return validate_linear_attn_wy_and_state_equivalence(
            operation="kda_recurrent", lengths=lengths, hq=local_h, hk=local_h, hv=local_h,
            chunk_tokens=min(int(problem.sequence), KDA_CHUNK), is_recover_ssm=is_rec, rollback_depth=depth, **common_kw,
        )
    accepted = tuple(int(v) for v in problem.accepted) if isinstance(problem, CommitRecurrentKdaProblem) else ()
    heads = int(problem.heads) if isinstance(problem, CommitRecurrentKdaProblem) else 1
    lengths = tuple(max(1, v) for v in accepted) or (1,)
    if "rollback_depth" in meta:
        depth = int(meta["rollback_depth"])
    elif slot_depth > 0:
        depth = slot_depth
    elif isinstance(problem, CommitRecurrentKdaProblem) and problem.replay_capacity is not None:
        depth = int(problem.replay_capacity)
    else:
        depth = max(accepted, default=0)
    return validate_linear_attn_wy_and_state_equivalence(
        operation="recover_ssm_commit", lengths=lengths, hq=heads, hk=heads, hv=heads, chunk_tokens=1,
        is_recover_ssm=True, rollback_depth=depth, accepted_tokens=max(accepted, default=0), **common_kw,
    )


def _build_kda_dsl_and_fused_candidates(
    region: SemanticRegion,
    region_ops: Sequence[OpSpec],
    ops_by_id: Mapping[str, OpSpec],
    op_order: Mapping[str, int],
    geom: _LinearRegionGeometry,
    wy_check: LinearAttnWyStateCheck,
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    scenario_context: _WitnessScenarioContext,
    score: float,
    direct_ops: set[str],
) -> tuple[list[tuple[float, WitnessCandidate]], list[WitnessRejection]]:
    """Build forward K3 ``dsl.flash_kda`` / ``dsl.mega_recurrent_kda`` and K1 KDA witnesses via ``dsl_catalog``."""
    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []
    core_pool = tuple(op for op in region_ops if op.op_id not in direct_ops and op.family in (_LINEAR_ATTN_CORE_FAMILIES | _LINEAR_ATTN_CONV_FAMILIES))
    chain = _extract_convex_chain(core_pool, ops_by_id, op_order, allow_copy=True)
    if len(chain) < 2 or has_illegal_cross_precision_merge(chain):
        return candidates, rejections

    cand_prefix = f"kda_dsl:{region.region_id}:{chain[0].op_id}"
    layer_geom = scenario_context.geometry_for(int(region.layer))
    q_plan, step_req = scenario_context.quant_plan, scenario_context.step_request
    dsl_specs: tuple[DslKernelSpec, ...] = ()
    if layer_geom is not None and q_plan is not None and step_req is not None:
        rep_views = scenario_context.request_views_for()
        replica = scenario_context.active_replica
        prob: Any = None
        tpl_id = FLASH_KDA
        eff_aic = min(int(aic_budget), KDA_AIC_CORE_LIMIT)
        if not _views_explicitly_empty(rep_views):
            if not geom.is_prefill:
                prob = build_mega_recurrent_kda_problem_from_region(
                    region, layer_geom, q_plan, step_req, ops_by_id, request_views=rep_views, replica=replica,
                )
                if prob is not None:
                    tpl_id, eff_aic = MEGA_KDA, _select_mega_aic_quota(aic_budget)
            if prob is None:
                prob = build_flash_kda_problem_from_region(
                    region, layer_geom, q_plan, step_req, ops_by_id, request_views=rep_views, replica=replica,
                )
        if prob is not None:
            dsl_specs, enum_rej = _enumerate_dsl_specs(
                prob, datapath, template_id=tpl_id, aic_budget=eff_aic, aiv_budget=aiv_budget,
                candidate_id=cand_prefix, family=WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM,
                region_ids=(region.region_id,), all_variants=True, compile_memo=scenario_context.compile_memo,
            )
            if enum_rej is not None:
                rejections.append(enum_rej)

    abi_id = _KDA_CHUNK_FUSED_ABI if geom.is_prefill else _KDA_RECURRENT_FUSED_ABI
    base_prov = (
        ("wy_strict_lower_pairs", str(wy_check.strict_lower_pairs)),
        ("wy_transform_flops", str(wy_check.wy_transform_flops)),
        ("state_dtype", wy_check.state_dtype),
        ("snapshot_ring_bytes", str(wy_check.snapshot_ring_bytes)),
    )
    if dsl_specs:
        for spec in dsl_specs:
            ub_peak = max(int(spec.ub_peak_bytes), wy_check.owner_ub_bytes)
            cand, ub_rej = _build_fuse_candidate(
                candidate_id=f"{cand_prefix}:{spec.template_variant}", family=WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM,
                region_ids=(region.region_id,), chain=chain, ops_by_id=ops_by_id, abi_id=abi_id,
                fusion_tier="K3_dsl_pipeline", backend_target="tilelang",
                ub_peak_bytes=ub_peak, ub_wall_bytes=wy_check.ub_wall_bytes,
                extra_hbm_workspace_bytes=max(0, int(spec.workspace_bytes_total)) + wy_check.snapshot_ring_bytes,
                dsl_spec=spec,
                provenance=(("linear_path", "kda_dsl"), ("dsl_kernel", spec.kernel_id), ("dsl_variant", spec.template_variant), *base_prov),
            )
            if cand is not None:
                candidates.append((score, cand))
            elif ub_rej is not None:
                rejections.append(ub_rej)
        return candidates, rejections

    cand, ub_rej = _build_fuse_candidate(
        candidate_id=f"kda_wy:{region.region_id}:{chain[0].op_id}", family=WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM,
        region_ids=(region.region_id,), chain=chain, ops_by_id=ops_by_id, abi_id=abi_id,
        fusion_tier="K1_shipping", backend_target="ascendc",
        ub_peak_bytes=wy_check.owner_ub_bytes, ub_wall_bytes=wy_check.ub_wall_bytes,
        extra_hbm_workspace_bytes=wy_check.snapshot_ring_bytes,
        provenance=(("linear_path", "kda_shipping_wy"), *base_prov),
    )
    if cand is not None:
        candidates.append((score, cand))
    elif ub_rej is not None:
        rejections.append(ub_rej)
    return candidates, rejections


def _build_gdn_wy_candidates(
    region: SemanticRegion,
    region_ops: Sequence[OpSpec],
    ops_by_id: Mapping[str, OpSpec],
    op_order: Mapping[str, int],
    geom: _LinearRegionGeometry,
    wy_check: LinearAttnWyStateCheck,
    datapath: DatapathCapabilitySpec,
    score: float,
) -> tuple[list[tuple[float, WitnessCandidate]], list[WitnessRejection]]:
    """Build forward Arch35 GDN WY chunk (Chunk64/Chunk32) and WY cube-verify witnesses."""
    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []
    core_pool = tuple(op for op in region_ops if op.family in (_LINEAR_ATTN_CORE_FAMILIES | _LINEAR_ATTN_CONV_FAMILIES))
    chain = _extract_convex_chain(core_pool, ops_by_id, op_order, allow_copy=True)
    if len(chain) < 2 or has_illegal_cross_precision_merge(chain):
        return candidates, rejections

    is_arch35 = datapath.arch_id == _ARCH35_ID
    if (not geom.is_prefill) and max(geom.lengths) >= MIN_WY_SPECULATIVE_TOKENS:
        abi_id = _GDN_WY_CUBE_VERIFY_ABI
        mode_tag = "arch35_gdn_wy_cube_verify" if is_arch35 else "gdn_wy_verify"
        cand_id = f"gdn_wy_verify:{region.region_id}:{chain[0].op_id}"
    else:
        c64_ok = can_run_gdn_chunk64(geom.hk, geom.hv, geom.dk, geom.dv, activation_dtype=geom.dtype, state_dtype=geom.state_dtype)
        abi_id = _GDN_CHUNK64_FUSED_ABI
        mode_tag = "arch35_gdn_wy_chunk64" if (is_arch35 and c64_ok) else "gdn_wy_chunk"
        cand_id = f"gdn_wy:{region.region_id}:{chain[0].op_id}"

    cand, ub_rej = _build_fuse_candidate(
        candidate_id=cand_id, family=WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM, region_ids=(region.region_id,),
        chain=chain, ops_by_id=ops_by_id, abi_id=abi_id,
        fusion_tier="K3_dsl_pipeline" if is_arch35 else "K1_shipping",
        backend_target="tilelang" if is_arch35 else "ascendc",
        ub_peak_bytes=wy_check.owner_ub_bytes, ub_wall_bytes=wy_check.ub_wall_bytes,
        extra_hbm_workspace_bytes=wy_check.snapshot_ring_bytes,
        provenance=(
            ("linear_path", mode_tag), ("wy_strict_lower_pairs", str(wy_check.strict_lower_pairs)),
            ("wy_transform_flops", str(wy_check.wy_transform_flops)), ("wy_vector_ops", str(wy_check.wy_vector_ops)),
            ("state_dtype", wy_check.state_dtype), ("owner_ub_bytes", str(wy_check.owner_ub_bytes)),
            ("snapshot_ring_bytes", str(wy_check.snapshot_ring_bytes)),
        ),
    )
    if cand is not None:
        candidates.append((score, cand))
    elif ub_rej is not None:
        rejections.append(ub_rej)

    if geom.is_prefill and can_run_gdn_chunk32(geom.hk, geom.hv, geom.dk, geom.dv, activation_dtype=geom.dtype, state_dtype=geom.state_dtype):
        c32_id = f"gdn_wy_chunk32:{region.region_id}:{chain[0].op_id}"
        if not is_arch35:
            rejections.append(WitnessRejection(c32_id, WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM, _GDN_CHUNK32_ARCH_REJECT_REASON, f"arch={datapath.arch_id}", (region.region_id,)))
        else:
            c32_check = validate_linear_attn_wy_and_state_equivalence(
                operation="gdn_chunk32", lengths=geom.lengths, hq=geom.hq, hk=geom.hk, hv=geom.hv,
                dk=geom.dk, dv=geom.dv, chunk_tokens=min(max(geom.lengths), GDN_CHUNK32_TOKENS),
                datapath=datapath, dtype=geom.dtype, state_dtype=geom.state_dtype, bt=GDN_CHUNK32_TOKENS,
                bv=geom.bv, bk=geom.bk, live_copies=geom.live_copies, is_recover_ssm=geom.is_recover_ssm,
                rollback_depth=geom.rollback_depth, recover_family="gdn", accepted_tokens=geom.accepted_tokens,
            )
            if not c32_check.passed:
                rejections.append(WitnessRejection(c32_id, WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM, c32_check.reason, c32_check.detail, (region.region_id,)))
            else:
                c32_cand, c32_ub_rej = _build_fuse_candidate(
                    candidate_id=c32_id, family=WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM, region_ids=(region.region_id,),
                    chain=chain, ops_by_id=ops_by_id, abi_id=_GDN_CHUNK32_FUSED_ABI,
                    fusion_tier="K3_dsl_pipeline", backend_target="tilelang",
                    ub_peak_bytes=c32_check.owner_ub_bytes, ub_wall_bytes=c32_check.ub_wall_bytes,
                    extra_hbm_workspace_bytes=c32_check.snapshot_ring_bytes,
                    provenance=(
                        ("linear_path", "arch35_gdn_wy_chunk32"),
                        ("wy_strict_lower_pairs", str(c32_check.strict_lower_pairs)),
                        ("wy_transform_flops", str(c32_check.wy_transform_flops)),
                        ("state_dtype", c32_check.state_dtype), ("owner_ub_bytes", str(c32_check.owner_ub_bytes)),
                    ),
                )
                if c32_cand is not None:
                    candidates.append((score, c32_cand))
                elif c32_ub_rej is not None:
                    rejections.append(c32_ub_rej)
    return candidates, rejections


def _build_recover_ssm_candidates(
    region: SemanticRegion,
    region_ops: Sequence[OpSpec],
    ops_by_id: Mapping[str, OpSpec],
    op_order: Mapping[str, int],
    geom: _LinearRegionGeometry,
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    scenario_context: _WitnessScenarioContext,
    score: float,
    direct_ops: set[str],
) -> tuple[list[tuple[float, WitnessCandidate]], list[WitnessRejection]]:
    """Build forward ``RecoverSSM`` verify+commit and K3 ``dsl.commit_recurrent_kda`` witnesses."""
    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []
    rec_check = validate_linear_attn_wy_and_state_equivalence(
        operation="recover_ssm_commit" if region.kind == "speculative_control" else geom.operation,
        lengths=geom.lengths, hq=geom.hq, hk=geom.hk, hv=geom.hv, dk=geom.dk, dv=geom.dv,
        chunk_tokens=1 if region.kind == "speculative_control" else geom.chunk_tokens,
        datapath=datapath, dtype=geom.dtype, state_dtype=geom.state_dtype, bt=geom.bt,
        bv=geom.bv, bk=geom.bk, live_copies=geom.live_copies, is_recover_ssm=True,
        rollback_depth=geom.rollback_depth, recover_family=geom.style, accepted_tokens=geom.accepted_tokens,
    )
    cand_id = f"recover_ssm:{region.region_id}:{region_ops[0].op_id}"
    if not rec_check.passed:
        rejections.append(WitnessRejection(cand_id, WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM, rec_check.reason, rec_check.detail, (region.region_id,)))
        return candidates, rejections

    eligible_ops = tuple(op for op in region_ops if op.op_id not in direct_ops)
    chain = _extract_convex_chain(eligible_ops, ops_by_id, op_order, allow_copy=True)
    if len(chain) < 2 or has_illegal_cross_precision_merge(chain):
        return candidates, rejections

    commit_spec: DslKernelSpec | None = None
    layer_geom = scenario_context.geometry_for(int(region.layer))
    q_plan, step_req = scenario_context.quant_plan, scenario_context.step_request
    rep_views = scenario_context.request_views_for()
    replica = scenario_context.active_replica
    commit_prob = (
        build_commit_recurrent_kda_problem_from_region(
            region, layer_geom, q_plan, step_req, ops_by_id, request_views=rep_views, replica=replica,
        )
        if (layer_geom is not None and q_plan is not None and step_req is not None and not _views_explicitly_empty(rep_views))
        else None
    )
    if commit_prob is not None:
        specs, enum_rej = _enumerate_dsl_specs(
            commit_prob, datapath, template_id=COMMIT_KDA, aic_budget=min(int(aic_budget), KDA_AIC_CORE_LIMIT),
            aiv_budget=aiv_budget, candidate_id=f"commit_kda:{region.region_id}",
            family=WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM, region_ids=(region.region_id,),
            compile_memo=scenario_context.compile_memo,
        )
        commit_spec = specs[0] if specs else None
        if enum_rej is not None:
            rejections.append(enum_rej)

    ub_peak = max(rec_check.owner_ub_bytes, int(commit_spec.ub_peak_bytes) if commit_spec is not None else 0)
    ws_total = rec_check.snapshot_ring_bytes + (int(commit_spec.workspace_bytes_total) if commit_spec is not None else 0)
    cand, ub_rej = _build_fuse_candidate(
        candidate_id=cand_id, family=WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM, region_ids=(region.region_id,),
        chain=chain, ops_by_id=ops_by_id, abi_id=_RECOVER_SSM_VERIFY_COMMIT_ABI,
        fusion_tier="K3_dsl_pipeline" if commit_spec is not None else "K1_shipping",
        backend_target="tilelang" if commit_spec is not None else "ascendc",
        ub_peak_bytes=ub_peak, ub_wall_bytes=rec_check.ub_wall_bytes,
        extra_hbm_workspace_bytes=ws_total, dsl_spec=commit_spec,
        provenance=(
            ("linear_path", "recover_ssm_verify_commit"), ("recover_family", geom.style),
            ("rollback_depth", str(rec_check.rollback_depth)),
            ("snapshot_ring_bytes", str(rec_check.snapshot_ring_bytes)),
            ("wy_strict_lower_pairs", str(rec_check.strict_lower_pairs)),
        ),
    )
    if cand is not None:
        candidates.append((score, cand))
    elif ub_rej is not None:
        rejections.append(ub_rej)
    return candidates, rejections


def _generate_linear_attn_recover_ssm_candidates(
    regions: Sequence[SemanticRegion],
    ops_by_id: Mapping[str, OpSpec],
    datapath: DatapathCapabilitySpec,
    aic_budget: int,
    aiv_budget: int,
    bottleneck_ops: Mapping[str, float],
    *,
    scenario_context: _WitnessScenarioContext,
) -> tuple[tuple[WitnessCandidate, ...], tuple[WitnessRejection, ...]]:
    """Family 5: forward KDA / GDN WY ``q(q-1)/2`` & ``RecoverSSM`` witnesses."""
    ctx = scenario_context
    all_ops = tuple(ops_by_id.values())
    op_order = {op.op_id: idx for idx, op in enumerate(all_ops)}
    candidates: list[tuple[float, WitnessCandidate]] = []
    rejections: list[WitnessRejection] = []
    ub_wall = int(datapath.usable_bytes("ub"))

    for region in regions:
        if region.kind not in _LINEAR_ATTN_REGION_KINDS:
            continue
        region_ops = tuple(ops_by_id[oid] for oid in region.op_ids if oid in ops_by_id)
        if not region_ops:
            continue
        score = sum(float(bottleneck_ops.get(oid, 0.0)) for oid in region.op_ids)

        def _lin_precheck(
            op: OpSpec, kernel: str, problem: Any, meta: Mapping[str, Any], _reg: SemanticRegion = region,
        ) -> tuple[int, int, tuple[tuple[str, str], ...], WitnessRejection | None]:
            wy = _direct_dsl_wy_check(kernel, problem, meta, _reg, datapath)
            if not wy.passed:
                return 0, 0, (), WitnessRejection(
                    f"linear_dsl:{kernel}:{op.op_id}", WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM,
                    wy.reason, wy.detail, (_reg.region_id,),
                )
            prov = (
                ("wy_strict_lower_pairs", str(wy.strict_lower_pairs)),
                ("wy_transform_flops", str(wy.wy_transform_flops)),
                ("state_dtype", wy.state_dtype),
                ("snapshot_ring_bytes", str(wy.snapshot_ring_bytes)),
            )
            return wy.owner_ub_bytes, wy.snapshot_ring_bytes, prov, None

        direct_cands, direct_rejs, direct_ops = _build_direct_dsl_candidates(
            region, region_ops, all_ops, datapath, aic_budget, aiv_budget, score,
            family=WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM, allowed_kernels=_LINEAR_ATTN_DSL_KERNELS,
            prefix="linear_dsl",
            aic_for_kernel=lambda k, b: _select_mega_aic_quota(b) if k == MEGA_KDA else min(int(b), KDA_AIC_CORE_LIMIT),
            precheck=_lin_precheck,
            compile_memo=ctx.compile_memo,
        )
        candidates.extend(direct_cands)
        rejections.extend(direct_rejs)

        geom = _resolve_linear_region_geometry(region, region_ops, ctx)
        if geom is None:
            continue
        if region.kind == "linear_attention":
            wy_check = validate_linear_attn_wy_and_state_equivalence(
                operation=geom.operation, lengths=geom.lengths, hq=geom.hq, hk=geom.hk, hv=geom.hv,
                dk=geom.dk, dv=geom.dv, chunk_tokens=geom.chunk_tokens, datapath=datapath,
                dtype=geom.dtype, state_dtype=geom.state_dtype, bt=geom.bt, bv=geom.bv, bk=geom.bk,
                live_copies=geom.live_copies, is_recover_ssm=geom.is_recover_ssm,
                rollback_depth=geom.rollback_depth, recover_family=geom.style, accepted_tokens=geom.accepted_tokens,
            )
            if not wy_check.passed:
                rejections.append(WitnessRejection(f"linear_attn:{region.region_id}", WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM, wy_check.reason, wy_check.detail, (region.region_id,)))
            else:
                if geom.style == "kda":
                    fam_cands, fam_rejs = _build_kda_dsl_and_fused_candidates(
                        region, region_ops, ops_by_id, op_order, geom, wy_check, datapath, aic_budget, aiv_budget, ctx, score, direct_ops,
                    )
                else:
                    fam_cands, fam_rejs = _build_gdn_wy_candidates(region, region_ops, ops_by_id, op_order, geom, wy_check, datapath, score)
                candidates.extend(fam_cands)
                rejections.extend(fam_rejs)

                vec_pool = tuple(op for op in region_ops if op.family in _LINEAR_ATTN_NORM_GATE_FAMILIES and not _op_is_matrix(op))
                ng_chain = _extract_convex_chain(vec_pool, ops_by_id, op_order, allow_copy=False)
                if len(ng_chain) >= 2 and not has_illegal_cross_precision_merge(ng_chain):
                    ng_cand, ng_rej = _build_fuse_candidate(
                        candidate_id=f"linear_norm_gate:{region.region_id}:{ng_chain[0].op_id}",
                        family=WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM, region_ids=(region.region_id,),
                        chain=ng_chain, ops_by_id=ops_by_id, abi_id=_LINEAR_NORM_GATE_FUSED_ABI,
                        fusion_tier="K1_shipping", backend_target="ascendc", ub_wall_bytes=ub_wall,
                        provenance=(("linear_path", "linear_norm_gate"),),
                    )
                    if ng_cand is not None:
                        candidates.append((score, ng_cand))
                    elif ng_rej is not None:
                        rejections.append(ng_rej)

        if region.kind == "speculative_control" or geom.is_recover_ssm:
            rec_cands, rec_rejs = _build_recover_ssm_candidates(
                region, region_ops, ops_by_id, op_order, geom, datapath, aic_budget, aiv_budget, ctx, score, direct_ops,
            )
            candidates.extend(rec_cands)
            rejections.extend(rec_rejs)

    def _rank(item: tuple[float, WitnessCandidate]) -> tuple[float, int, str]:
        sc, cand = item
        if cand.candidate_id.startswith(("linear_dsl:", "kda_dsl:")):
            tier = _LINEAR_TIER_RANK_DSL
        elif cand.candidate_id.startswith("recover_ssm:"):
            tier = _LINEAR_TIER_RANK_RECOVER_SSM
        elif cand.candidate_id.startswith(("gdn_wy", "kda_wy:")):
            tier = _LINEAR_TIER_RANK_GDN_WY
        else:
            tier = _LINEAR_TIER_RANK_NORM_GATE
        return (-sc, tier, cand.candidate_id)

    candidates.sort(key=_rank)
    dedup: list[WitnessCandidate] = []
    seen: set[str] = set()
    for _, cand in candidates:
        if cand.candidate_id not in seen:
            seen.add(cand.candidate_id)
            dedup.append(cand)
            if len(dedup) >= _MAX_FAMILY_CANDIDATES:
                break
    return tuple(dedup), tuple(rejections)


_BUILTIN_CONTEXT_FAMILIES: dict[str, Callable[..., tuple[tuple[WitnessCandidate, ...], tuple[WitnessRejection, ...]]]] = {
    WITNESS_FAMILY_SIBLING_PROJECTION: _generate_sibling_projection_candidates,
    WITNESS_FAMILY_NORM_QUANT_EPILOGUE: _generate_norm_quant_epilogue_candidates,
    WITNESS_FAMILY_MOE_BLOCK: _generate_moe_block_candidates,
    WITNESS_FAMILY_ATTENTION_MLA_SPARSE: _generate_attention_mla_sparse_candidates,
    WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM: _generate_linear_attn_recover_ssm_candidates,
}
_WITNESS_FAMILY_REGISTRY: dict[str, WitnessFamilyGenerator] = {}


def register_witness_family(family: str, generator: WitnessFamilyGenerator) -> None:
    """Register an additional forward witness family."""
    key = str(family or "").strip()
    if not key:
        raise ModelingError("witness_family_name_required")
    _WITNESS_FAMILY_REGISTRY[key] = generator
    _BUILTIN_CONTEXT_FAMILIES.pop(key, None)


def _scenario_ops_and_regions(
    scenario: Any,
    *,
    replica: int | None = None,
) -> tuple[tuple[OpSpec, ...], tuple[SemanticRegion, ...], dict[int, dict[str, OpSpec]], int]:
    raw_atomic = getattr(scenario, "atomic_ops", ()) or ()
    ops_by_replica: dict[int, dict[str, OpSpec]] = {}
    bare_ops: dict[str, OpSpec] = {}
    for entry in raw_atomic:
        if isinstance(entry, OpSpec):
            bare_ops.setdefault(entry.op_id, entry)
        else:
            rep = int(getattr(entry, "replica", 0) or 0)
            rep_map = ops_by_replica.setdefault(rep, {})
            for op in getattr(entry, "ops", ()):
                rep_map.setdefault(op.op_id, op)
    if bare_ops and not ops_by_replica:
        ops_by_replica[0] = bare_ops
    if replica is not None:
        active_replica = int(replica)
        selected_map = ops_by_replica.get(active_replica, {})
    elif ops_by_replica:
        ordered_reps = sorted(ops_by_replica)
        active_replica = ordered_reps[0]
        selected_map = {}
        for rep in ordered_reps:
            for oid, op in ops_by_replica[rep].items():
                selected_map.setdefault(oid, op)
    else:
        active_replica = 0
        selected_map = {}
    ops = tuple(selected_map.values())
    regions = tuple(getattr(scenario, "semantic_regions", ()) or ())
    if not regions and ops and isinstance(scenario, ResolvedScenario):
        regions = build_semantic_regions(
            ops,
            parallel=scenario.scenario_contract.parallel,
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
    is_catalog = (
        len(cand.operations) == 1
        and isinstance(cand.operations[0], SelectTemplate)
        and cand.operations[0].target.kind == "atom"
    )
    owner_key = cand.operations[0].target.id if is_catalog else cand.candidate_id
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
    scenario: Any,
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
) -> tuple[tuple[WitnessCandidate, ...], tuple[WitnessRejection, ...]]:
    """Generate forward executable witness candidates strictly from ``SemanticRegion``s + ``OpSpec``s."""
    if not isinstance(datapath, DatapathCapabilitySpec):
        raise ModelingError(f"witness_datapath_required:{type(datapath).__name__}")
    eff_scenario = scenario
    if hasattr(scenario, "handle") and hasattr(scenario, "mainline_plan"):
        from mindie_agent.sim.rewrite.oracle import _baseline

        plan_ref = base_plan if base_plan is not None else scenario.mainline_plan
        eff_scenario = _baseline(scenario.handle, plan_ref).scenario
    ops, regions, ops_by_replica, active_replica = _scenario_ops_and_regions(eff_scenario, replica=replica)
    if not ops or not regions:
        return (), ()
    aic = int(aic_budget)
    aiv = int(aiv_budget)
    ops_by_id = {op.op_id: op for op in ops}
    regions_by_id = {reg.region_id: reg for reg in regions}
    default_families = tuple(dict.fromkeys((*FORWARD_WITNESS_FAMILIES, *_WITNESS_FAMILY_REGISTRY)))
    selected_families = tuple(families) if families is not None else default_families
    b_map = dict(bottleneck_ops if bottleneck_ops is not None else (getattr(scenario, "bottleneck_ops", ()) or ()))
    eff_memo = compile_memo if compile_memo is not None else _WitnessCompileMemo()
    explicit_rep = None if replica is None else int(replica)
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

    all_cands: list[WitnessCandidate] = []
    all_rejs: list[WitnessRejection] = []
    for fam in selected_families:
        ctx_gen = _BUILTIN_CONTEXT_FAMILIES.get(fam)
        if ctx_gen is not None:
            cands, rejs = ctx_gen(regions, ops_by_id, datapath, aic, aiv, b_map, scenario_context=scen_ctx)
        else:
            gen = _WITNESS_FAMILY_REGISTRY.get(fam)
            if gen is None:
                raise ModelingError(f"witness_family_unknown:{fam}")
            cands, rejs = gen(regions, ops_by_id, datapath, aic, aiv, b_map)
        all_cands.extend(_attach_candidate_placed_workspaces(c, regions_by_id, scen_ctx, datapath) for c in cands)
        all_rejs.extend(rejs)
    return tuple(all_cands), tuple(all_rejs)


def _stream_index_for_name(stream_name: str) -> int:
    low = str(stream_name or MAIN_STREAM).strip().lower()
    if low == MAIN_STREAM:
        return _MAIN_STREAM_INDEX
    return _COMM_STREAM_INDEX if ("comm" in low or "hccl" in low) else _AUX_STREAM_INDEX


def _attribute_witness_exposure(step_eval: StepEvaluation) -> tuple[tuple[str, int], ...]:
    """Attribute conserved Stream-0 wall time on ``step_eval`` via ``attribute_stream0_intervals``."""
    wall_ns = max(0, round(float(step_eval.span_ms) * NS_PER_MS))
    if wall_ns == 0:
        return ()
    id_by_occ = {}
    occ_label: dict[str, str] = {}
    intervals: list[ObservedInterval] = []
    indexed_rows: list[tuple[str, Any]] = []
    for idx, row in enumerate(step_eval.operators):
        if row.start_ms is None or row.end_ms is None:
            continue
        start_ns = min(wall_ns, max(0, round(float(row.start_ms) * NS_PER_MS)))
        end_ns = min(wall_ns, max(start_ns, round(float(row.end_ms) * NS_PER_MS)))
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
    exposure = attribute_stream0_intervals(intervals, start_ns=0, terminal_ns=wall_ns, causal_preds=causal_preds or None)
    by_op: dict[str, int] = defaultdict(int)
    for key, dur in exposure.exposed_ns_by_op.items():
        if dur > 0:
            by_op[occ_label[key]] += int(dur)
    if exposure.idle_or_wait_ns > 0:
        by_op["step:wait"] += int(exposure.idle_or_wait_ns)
    return tuple(by_op.items())


def _summary_hbm_workspace_bytes(summary: Any) -> int:
    """Extract exact HBM workspace bytes owned by one ``FusedRegionSummary``."""
    spec = getattr(summary, "spec", None)
    if isinstance(spec, CatlassKernelSpec):
        return max(0, int(spec.workspace_bytes))
    if isinstance(spec, DslKernelSpec):
        return max(0, int(spec.workspace_bytes_total))
    return max(0, int(getattr(summary, "workspace_bytes", 0) or 0))


def _candidate_operation_op_ids(cand: WitnessCandidate) -> tuple[str, ...]:
    """Collect target atom op IDs owned by ``cand`` for workspace placement and interval resolution."""
    op_ids: list[str] = []
    for operation in cand.operations:
        if isinstance(operation, FuseRegion):
            op_ids.extend(ref.id for ref in operation.members if ref.kind == "atom")
        elif isinstance(operation, SelectTemplate) and operation.target.kind == "atom":
            op_ids.append(operation.target.id)
    return tuple(dict.fromkeys(op_ids))


def _index_step_op_timings(
    step_eval: StepEvaluation | None,
) -> tuple[dict[tuple[int, str], list[tuple[int, int | None, int | None, int | None]]], dict[tuple[int, str], set[str]]]:
    """Index per-(replica, op_id) intervals and pipeline-owner mappings from ``StepEvaluation``."""
    op_timing: dict[tuple[int, str], list[tuple[int, int | None, int | None, int | None]]] = defaultdict(list)
    member_to_owners: dict[tuple[int, str], set[str]] = defaultdict(set)
    if step_eval is None:
        return op_timing, member_to_owners
    for row in step_eval.operators:
        st_ns = max(0, round(float(row.start_ms) * NS_PER_MS)) if row.start_ms is not None else None
        en_ns = max(0, round(float(row.end_ms) * NS_PER_MS)) if row.end_ms is not None else None
        op_timing[(int(row.occurrence.replica), str(row.occurrence.op_id))].append((
            int(row.occurrence.stage),
            int(row.occurrence.rank) if row.occurrence.rank is not None else None,
            st_ns,
            en_ns,
        ))
    for pipe in step_eval.pipelines:
        rep = int(pipe.owner.replica)
        owner_id = str(pipe.owner.op_id)
        for oid in (*pipe.member_op_ids, *pipe.absorbed_source_op_ids):
            member_to_owners[(rep, str(oid))].add(owner_id)
        for m_occ in getattr(pipe, "member_occurrences", ()):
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


def _summary_placements(summary: Any) -> tuple[tuple[int | None, int | None, int | None], ...]:
    """Extract distinct placed ``(replica, stage, die_id)`` coordinates from a ``FusedRegionSummary``."""
    sem_work = getattr(summary, "semantic_work", ())
    coords = tuple(dict.fromkeys((int(w.replica), int(w.pp_stage), int(w.die)) for w in sem_work))
    if coords:
        return coords
    return ((None, None, None),)


def _summary_workspace_backing_and_gen(
    summary: Any,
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
    backing_id = str(getattr(summary, "workspace_backing_id", "") or "").strip() or ws_gid
    generation = int(getattr(summary, "workspace_generation", 0) or 0)
    return ws_gid, backing_id, generation


def collect_rewrite_memory_grants(
    *,
    applied: Any = None,
    region_summaries: Sequence[Any] = (),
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
        for rk in getattr(applied, "executable", ())
        for op in getattr(rk, "ops", ())
    }
    grants: list[ResidentGrantEntry] = []
    for lease in getattr(applied, "prefetch_leases", ()):
        if int(lease.max_bytes) <= 0:
            continue
        rep = int(lease.replica)
        tgt_rows = op_timing.get((rep, str(lease.target_op)), ())
        anc_rows = op_timing.get((rep, str(lease.window_anchor_op)), ())
        tgt_stage = tgt_rows[0][0] if tgt_rows else op_stage.get((rep, str(lease.target_op)))
        anc_ends = [r[3] for r in anc_rows if r[3] is not None]
        tgt_ends = [r[3] for r in tgt_rows if r[3] is not None]
        gid = f"prefetch:r{rep}:{lease.edit_id}:{lease.target_op}:{lease.port_name}"
        grants.append(ResidentGrantEntry(
            grant_id=gid, category="prefetch_staging", physical_backing_id=gid, tier=str(lease.pool),
            runtime_bytes=int(lease.max_bytes), allocated_bytes=int(lease.max_bytes), valid_bytes=int(lease.max_bytes),
            lifetime=f"window:{lease.window_anchor_op}->{lease.target_op}", reclaimable=True,
            release_event=str(lease.target_op), replica=rep, stage=tgt_stage,
            physical_unit_ids=tuple(int(u) for u in (getattr(lease, "physical_unit_ids", ()) or ())),
            acquire_ns=max(anc_ends) if anc_ends else None,
            release_ns=max(tgt_ends) if tgt_ends else None,
        ))
    seen_ws_gids: set[str] = set()
    for idx, summary in enumerate(region_summaries):
        match_ids = (str(summary.region_id), *(str(oid) for oid in getattr(summary, "op_ids", ())))
        ws_b = _summary_hbm_workspace_bytes(summary)
        for rep_scope, stg_scope, die_scope in _summary_placements(summary):
            rep_filter = {rep_scope} if rep_scope is not None else set()
            acq_ns, rel_ns = _resolve_op_set_interval(match_ids, rep_filter, op_timing, member_to_owners, stage=stg_scope)
            for pool, peak_b in getattr(summary, "sram_peaks_bytes", ()):
                if int(peak_b) > 0:
                    gid = f"scratch:{summary.region_id}:{pool}"
                    grants.append(ResidentGrantEntry(
                        grant_id=gid, category="rewrite_scratch", physical_backing_id=gid, tier=str(pool),
                        runtime_bytes=int(peak_b), allocated_bytes=int(peak_b), valid_bytes=int(peak_b),
                        lifetime=f"region:{summary.region_id}", reclaimable=True, release_event=str(summary.region_id),
                        replica=rep_scope, stage=stg_scope, die_id=die_scope,
                        acquire_ns=acq_ns, release_ns=rel_ns,
                    ))
            if ws_b > 0:
                ws_gid, backing_id, generation = _summary_workspace_backing_and_gen(
                    summary, rep_scope, stg_scope, die_scope, seen_ws_gids, idx,
                )
                alias_of = str(getattr(summary, "workspace_alias_of", "") or "").strip()
                grants.append(ResidentGrantEntry(
                    grant_id=ws_gid, category="rewrite_workspace", physical_backing_id=backing_id,
                    alias_of=alias_of, generation=generation, tier="hbm",
                    runtime_bytes=ws_b, allocated_bytes=ws_b, valid_bytes=ws_b,
                    lifetime=f"region:{summary.region_id}", reclaimable=True, release_event=str(summary.region_id),
                    replica=rep_scope, stage=stg_scope, die_id=die_scope,
                    acquire_ns=acq_ns, release_ns=rel_ns,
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


def _witness_extra_grants(
    *,
    applied: Any,
    region_summaries: Sequence[Any],
    extra_workspace_bytes: int,
    candidate_id: str,
    step_eval: StepEvaluation | None = None,
    extra_grants: Sequence[ResidentGrantEntry] = (),
) -> tuple[ResidentGrantEntry, ...]:
    return collect_rewrite_memory_grants(
        applied=applied,
        region_summaries=region_summaries,
        step_eval=step_eval,
        extra_workspace_bytes=extra_workspace_bytes,
        extra_grants=extra_grants,
        candidate_id=candidate_id,
    )


def _resolve_receipt_batch_per_dp(case: Any, seqs: Any) -> int | tuple[int, ...]:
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
    region_summaries: Sequence[Any],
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
    case: Any,
) -> tuple[dict[tuple[int, int], tuple[tuple[int, int], ...]], dict[tuple[int, int, int], int]]:
    """Build ``(replica, stage) -> ((local_rank, die_id), ...)`` and reverse lookup from ``PhysicalRankMap``."""
    stage_coords: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    phys_to_local: dict[tuple[int, int, int], int] = {}
    machine = getattr(case, "machine", None)
    parallel = getattr(getattr(case, "runtime", None), "parallel", None)
    if machine is None or parallel is None or not getattr(machine, "dies", ()):
        return stage_coords, phys_to_local
    try:
        placement = machine.validate_placement(parallel)
    except ModelingError:
        return stage_coords, phys_to_local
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
            if coords:
                for local_rk, die_id in coords:
                    if die_hint is not None and die_id != die_hint:
                        continue
                    tup = (rep, row_stage, local_rk, die_id)
                    if tup not in seen:
                        seen.add(tup)
                        resolved.append(tup)
            elif occ_rank is not None and (die_hint is None or occ_rank == die_hint):
                tup = (rep, row_stage, None, int(occ_rank))
                if tup not in seen:
                    seen.add(tup)
                    resolved.append(tup)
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
    if entry.replica is not None and entry.stage is not None and entry.die_id is not None:
        local_rk = entry.rank
        if local_rk is None:
            local_rk = phys_to_local.get((int(entry.replica), int(entry.stage), int(entry.die_id)))
        return ((int(entry.replica), int(entry.stage), local_rk, int(entry.die_id)),)
    if entry.replica is not None and entry.stage is not None:
        coords = stage_coords.get((int(entry.replica), int(entry.stage)))
        if coords:
            return tuple((int(entry.replica), int(entry.stage), lane, die_id) for lane, die_id in coords)
    return _resolve_op_placements_from_eval(
        op_ids, op_timing, member_to_owners, stage_coords,
        replica_hint=entry.replica, stage_hint=entry.stage, die_hint=entry.die_id,
    )


def materialize_candidate_workspace_grants(
    records: Sequence[tuple[WitnessCandidate, tuple[str, ...]]],
    region_summaries: Sequence[Any],
    step_eval: StepEvaluation | None,
    *,
    case: Any = None,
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
    stage_coords, phys_to_local = _case_placement_index(case)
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
            placements = _expand_entry_placements(
                entry, op_ids, op_timing, member_to_owners, stage_coords, phys_to_local,
            )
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
                acq_ns, rel_ns = (
                    (entry.acquire_ns, entry.release_ns)
                    if (entry.acquire_ns is not None and entry.release_ns is not None and entry.release_ns > entry.acquire_ns)
                    else _resolve_op_set_interval(op_ids, {rep}, op_timing, member_to_owners, stage=stg)
                )
                reclaimable = acq_ns is not None and rel_ns is not None and rel_ns > acq_ns
                mkey = (rep, stg, local_rk, die_id, backing_id, gen)
                existing = merged_by_key.get(mkey)
                if existing is not None:
                    comb_bytes = max(int(existing.allocated_bytes), ws_bytes)
                    ex_recl = existing.reclaimable and reclaimable
                    comb_acq = min(existing.acquire_ns, acq_ns) if (ex_recl and existing.acquire_ns is not None and acq_ns is not None) else None
                    comb_rel = max(existing.release_ns, rel_ns) if (ex_recl and existing.release_ns is not None and rel_ns is not None) else None
                    merged_by_key[mkey] = replace(
                        existing,
                        runtime_bytes=comb_bytes,
                        allocated_bytes=comb_bytes,
                        valid_bytes=comb_bytes,
                        reclaimable=bool(comb_acq is not None and comb_rel is not None and comb_rel > comb_acq),
                        release_event=(existing.release_event or str(cand.candidate_id)) if ex_recl else "",
                        acquire_ns=comb_acq,
                        release_ns=comb_rel,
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
                    replica=rep,
                    stage=stg,
                    rank=local_rk,
                    die_id=die_id,
                    acquire_ns=acq_ns if reclaimable else None,
                    release_ns=rel_ns if reclaimable else None,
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


def _query_witness_memory_receipt(
    mem: Memory,
    case: Any,
    request: StepRequest,
    *,
    lowered_views: Mapping[int, Any] | None = None,
    grants: Sequence[ResidentGrantEntry] = (),
    occurrence: str = "forward_witness",
    allocation_context_digest: str = "",
) -> ResidentMemoryReceipt:
    ctx_tok = max(0, int(request.context or 0))
    q_tok = max(1, int(request.tokens or 1))
    seq_len = max(1, ctx_tok + q_tok)
    batch_per_dp = _resolve_receipt_batch_per_dp(case, request.sequences)
    raw_by_replica = getattr(request, "request_views_by_replica", None)
    if raw_by_replica is None:
        raw_by_replica = getattr(request, "requests_by_replica", None)
    raw_reqs = request.requests or ()
    common = dict(
        phase=request.phase,
        occurrence=occurrence,
        extra_grants=grants,
        allocation_context_digest=allocation_context_digest,
    )
    dp = max(1, int(case.runtime.parallel.dp))
    if raw_by_replica is not None:
        return mem.resident_memory_receipt(request_views_by_replica=raw_by_replica, **common)
    if isinstance(raw_reqs, Mapping):
        return mem.resident_memory_receipt(request_views_by_replica=raw_reqs, **common)
    if raw_reqs:
        return mem.resident_memory_receipt(request_views=tuple(raw_reqs), **common)
    if isinstance(lowered_views, Mapping) and all(rep in lowered_views for rep in range(dp)):
        return mem.resident_memory_receipt(request_views_by_replica=lowered_views, **common)
    return mem.resident_memory_receipt(sequence_tokens=seq_len, batch_per_dp=batch_per_dp, query_tokens=q_tok, **common)


def _lowered_views_cache_key(lowered_views: Mapping[int, Any] | None) -> Any:
    if lowered_views is None:
        return None
    if isinstance(lowered_views, Mapping):
        try:
            key = tuple(
                (int(rep), tuple(vs) if isinstance(vs, (tuple, list)) else vs)
                for rep, vs in sorted(lowered_views.items(), key=lambda item: int(item[0]))
            )
            hash(key)
            return key
        except (TypeError, ValueError):
            return ("id", id(lowered_views))
    return ("id", id(lowered_views))


@dataclass(slots=True)
class _WitnessMemoryCache:
    """Invocation-scoped cache reusing ``Memory(case)``, ``base_receipt``, and grant receipts across trials."""

    memory_by_case: dict[int, tuple[Any, Memory]] = field(default_factory=dict)
    receipt_by_ctx: dict[
        tuple[Any, ...],
        tuple[Any, Any, Any, ResidentMemoryReceipt, dict[tuple[ResidentGrantEntry, ...], ResidentMemoryReceipt]],
    ] = field(default_factory=dict)


def _resolve_witness_memory_context(
    cache: _WitnessMemoryCache,
    case: Any,
    request: StepRequest,
    lowered_views: Mapping[int, Any] | None,
    *,
    occurrence: str = "forward_witness_base",
) -> tuple[Memory, ResidentMemoryReceipt, dict[tuple[ResidentGrantEntry, ...], ResidentMemoryReceipt]]:
    """Construct and cache ``Memory(case)`` once per ``case`` and ``base_receipt`` once per ``(case, request, views)``."""
    case_id = id(case)
    mem_entry = cache.memory_by_case.get(case_id)
    if mem_entry is None:
        mem = Memory(case)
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


def recompute_witness_memory_receipt(
    case: Any,
    request: StepRequest,
    *,
    plan: RewritePlan,
    applied: Any,
    region_summaries: Sequence[Any],
    step_eval: StepEvaluation,
    extra_workspace_bytes: int = 0,
    extra_grants: Sequence[ResidentGrantEntry] = (),
    lowered_views: Mapping[int, Any] | None = None,
    candidate_id: str = "",
    family: str = "",
    region_ids: tuple[str, ...] = (),
    occurrence: str = "forward_witness",
    memory_model: Memory | None = None,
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
    gates = tuple(getattr(receipt, "gates", ()))
    if len(gates) != _REQUIRED_VERIFICATION_GATES or getattr(receipt, "scope", "") != "full":
        return False, "verification_incomplete", f"gates={len(gates)}:scope={getattr(receipt, 'scope', '')}"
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

    eff_budget = budget if budget is not None else _EvalBudget()
    seed_plan = base_plan if base_plan is not None else dossier.mainline_plan
    seed_eval = finalize_plan(
        dossier.handle, seed_plan, budget=eff_budget,
        primitive_table=primitive_table, allow_unbound_formula=bool(allow_unbound_formula),
    )
    seed_scenario = _baseline(dossier.handle, seed_plan).scenario
    seed_wall_ns = int(seed_eval.wall_ns)
    seed_views = getattr(getattr(getattr(seed_scenario, "atomic_step", None), "graph", None), "request_views", None)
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
            cand_plan = cand.plan if cand.plan is not None else append_witness_operations(seed_plan, f"fw_{cand.family}", cand.operations)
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
        cand_views = getattr(getattr(getattr(cand_scen, "atomic_step", None), "graph", None), "request_views", None)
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

    summary_specs = [s.spec for s in getattr(best_eval, "region_summaries", ()) if s.spec is not None]
    if winning_candidate is not None:
        summary_specs.extend(s for s in (winning_candidate.catlass_spec, winning_candidate.dsl_spec, winning_candidate.fuse_spec) if s is not None)
    dedup_specs = tuple(dict.fromkeys(summary_specs))
    return ForwardWitnessResult(
        best_plan=best_plan, best_eval=best_eval, best_wall_ns=best_wall_ns, identity_wall_ns=seed_wall_ns,
        winning_candidate=winning_candidate, memory_receipt=best_receipt, exposed_intervals=best_exposed,
        catlass_specs=tuple(s for s in dedup_specs if isinstance(s, CatlassKernelSpec)),
        dsl_specs=tuple(s for s in dedup_specs if isinstance(s, DslKernelSpec)),
        fuse_specs=tuple(s for s in dedup_specs if isinstance(s, FuseRegionSpec)),
        evaluated_count=evaluated, accepted_candidates=tuple(accepted), rejections=tuple(rejections),
    )


__all__ = (
    "FORWARD_WITNESS_FAMILIES",
    "PREVIOUS_EDIT_REF",
    "WITNESS_FAMILY_ATTENTION_MLA_SPARSE",
    "WITNESS_FAMILY_LINEAR_ATTN_RECOVER_SSM",
    "WITNESS_FAMILY_MOE_BLOCK",
    "WITNESS_FAMILY_NORM_QUANT_EPILOGUE",
    "WITNESS_FAMILY_SIBLING_PROJECTION",
    "FlashMlaScoreSlotCheck",
    "ForwardWitnessResult",
    "GroupedGemmTailSplitLegality",
    "LinearAttnWyStateCheck",
    "WitnessCandidate",
    "WitnessRejection",
    "append_witness_operations",
    "check_grouped_gemm_tail_split_legality",
    "collect_rewrite_memory_grants",
    "evaluate_forward_witnesses",
    "generate_forward_witness_candidates",
    "materialize_candidate_workspace_grants",
    "recompute_witness_memory_receipt",
    "register_witness_family",
    "validate_flash_mla_score_slot_sync",
    "validate_fuse_region_hardware_legality",
    "validate_linear_attn_wy_and_state_equivalence",
    "validate_megamoe_hardware_contract",
)
