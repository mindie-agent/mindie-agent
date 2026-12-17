# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic pure L2 solvers for parallel topology, block geometry, quant, capture, and MoE comm.

[Role] Transform L0 ``SimulationSpec`` intent plus ``ModelSpec`` structural
  traits and declarative ``StackProfileRule`` capabilities into frozen solved
  sub-plans, emitting explicit ``ResolvedFieldEntry`` and ``NormalizationEntry``
  records for every derived value or conditional downgrade. Implements P-22
  sparse KV offload admission, QSA+GDN+PLE CPU length-sync resolution,
  ``force_eplb`` transport/communicator planning, and joint MC2/MSO/EPLB/offload
  validation.
[Invariants] Strictly pure deterministic functions (no I/O, no RNG, no model-name
  branching per AG014). Separates allocator ``allocator_block_size`` from backend
  ``kernel_block_size``, multiplies decode capture buckets by ``verify_width``,
  and downgrades ``fused_mc2=3 -> 2`` with an explicit ``NormalizationEntry``
  whenever MegaMoe shared-expert fusion preconditions are unsatisfied.
[Timeouts & Locks] Pure finite arithmetic; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

import ast
import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.sim.catalog.checkpoint_reader import _SUPPORTED_HF_QUANT_METHODS
from mindie_agent.sim.catalog.expert_slots import NGP18_REASON, a5_w8a8_dynamic_level3
from mindie_agent.sim.catalog.hf_config import lookup_exact_quant_preset
from mindie_agent.sim.catalog.paired_sfa import minimum_block_size
from mindie_agent.sim.catalog.qwen4_components import is_qwen4_exp_ple
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.feature_plan import (
    ForceEplbMode,
    ForceEplbTransportKind,
    qualified_force_eplb_mode,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec as SchemaParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.spec.diagnostics import invalid_value_error
from mindie_agent.sim.spec.overrides import UNSET, is_set, resolve_or
from mindie_agent.sim.spec.receipt import NormalizationEntry, ResolvedFieldEntry
from mindie_agent.sim.spec.types import (
    GraphCaptureMode,
    HcclExpansionMode,
    MoeCommModeKind,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SpeculationMethod,
    SpeculationSpec,
    WorkloadSpec,
)

from . import modes
from .contracts import (
    QUANT_PROTOCOL_PRESETS,
    CaptureBucketContext,
    ModelStructuralTraits,
    MoeCommPredicateBranch,
    MoeCommSelectedType,
    MoeCommSelectorDecision,
    MoeCommSelectorInputs,
    QuantRequest,
    QuantRequestKind,
    SolvedBlockGeometry,
    SolvedCapturePlan,
    SolvedMoeCommPlan,
    SolvedParallelTopology,
    SolvedQuantBinding,
    SolvedSpeculationGeometry,
    check_cli_moe_comm_override,
    check_moe_comm_inputs,
    extract_model_traits,
    impl_select_capture_bucket,
    uses_gated_ring_indexer,
    uses_weighted_pool_indexer,
)
from .stack_rules import (
    DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    DEFAULT_STACK_ID,
    INDEX_KERNEL_BLOCK_ALIGN,
    INDEX_KERNEL_BLOCK_MAX,
    PAIRED_SFA_MIN_MANAGER_BLOCK,
    SUPPORTED_INDEX_KERNEL_BLOCK_SIZES,
    ArchFamilyId,
    StackProfileRule,
    classify_stack_release,
    lookup_quant_rule,
    resolve_stack_policy_bundle,
)
from .stack_rules_matrix import (
    ASCEND_FORWARD_CONTEXT_BLOB,
    ASCEND_FORWARD_CONTEXT_PATH,
    NPU_COMMUNICATOR_PATH,
    STACK_RELEASE_MANIFESTS,
    TOKEN_DISPATCHER_PATH,
    ApplicabilityDomain,
    SourceBlobAnchor,
    SourceBlobRole,
    StackFrameworkId,
    StackReleaseManifest,
)

DEFAULT_MAX_NUM_SEQS: Final[int] = 256
DEFAULT_MAX_NUM_BATCHED_TOKENS: Final[int] = 8192
FUSED_MC2_DISABLED: Final[int] = 0
FUSED_MC2_DISPATCH_COMBINE: Final[int] = 1
FUSED_MC2_MEGAMOE: Final[int] = 2
FUSED_MC2_MEGAMOE_SHARED: Final[int] = 3
_A2_MC2_MIN_EP_WORLD_SIZE: Final[int] = 16
_A2_MC2_MAX_EXPERTS_PER_RANK: Final[int] = 16
_MC2_TOKENS_PER_RANK_LIMIT: Final[int] = 512
_MEGA_MOE_TOKENS_PER_RANK_LIMIT: Final[int] = 4096
ASCEND_FORWARD_CONTEXT_SELECTOR_BLOB: Final[str] = ASCEND_FORWARD_CONTEXT_BLOB
_A5_SELECTOR_FUNC_NAME: Final[str] = "_select_capacity_and_world_size_moe_comm_method"
_AST_MAX_CALL_DEPTH: Final[int] = 32
_AST_MAX_LOOP_ITERS: Final[int] = 1024
_COMMIT_PREFIX_MIN_LEN: Final[int] = 8
_A3_HIERARCHY_EP_ALIGNMENT: Final[int] = 16
_MEGAMOE_MAX_EP: Final[int] = 64
_HIERARCHY_MAX_EXPERTS: Final[int] = 512
_A5_BLOCK_FP8_RECIPES: Final[frozenset[str]] = frozenset({"fp8", "fp8_block", "fp8_e4m3", "fp8_e4m3fn", "hf_fp8_block"})
_A5_RC1_MX_MEGAMOE_RECIPES: Final[frozenset[str]] = frozenset({"mxfp8", "w8a8_mxfp8", "mxfp8_mxfp4", "w4a8_mxfp", "w4a4_mxfp4"})
_A3_INT_MEGAMOE_L3_RECIPES: Final[frozenset[str]] = frozenset({"w8a8", "w8a8_dynamic", "w8a8_int8", "w8a8c8", "w4a8", "w4a8_dynamic"})

_BASE_DECODE_BATCH_TIERS: Final[tuple[int, ...]] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
_BASE_PIECEWISE_TOKEN_TIERS: Final[tuple[int, ...]] = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
_A5_ONLY_HCCL_MODES: Final[frozenset[HcclExpansionMode]] = frozenset({"CCU_SCHED", "CCU_MS"})
_PACKED_SFA_CACHE_DTYPES: Final[frozenset[str]] = frozenset({"fp8", "fp8_e4m3", "fp8_e4m3fn", "int8", "c8", "turboquant_4bit_nc"})
_QUANT_SOURCE_REF: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/quantization/quant_config.py"
_BLOCK_SOURCE_REF: Final[str] = "vllm-ascend@main:vllm_ascend/attention/sfa_v1.py"
_CAPTURE_SOURCE_REF: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/compilation/acl_graph.py"
_MC2_SOURCE_REF: Final[str] = "vllm-ascend@main:vllm_ascend/ascend_config.py"
_FORCE_EPLB_SOURCE_REF: Final[str] = "vllm-ascend@main:vllm_ascend/ops/fused_moe/force_eplb.py"
_SPEC_SOURCE_REF: Final[str] = "vllm-ascend@v0.19.0rc1:vllm_ascend/spec_decode/mtp_proposer.py"

QwenSpeculatorClass = Literal["none", "AscendMTPSpeculator", "NgramGPUSpeculator", "other"]
QwenSteadyBranch = Literal["none", "steady_copy_plus_wait", "steady_eligible_no_copy_skip"]
Mc2CommAlgorithm = Literal["default", "fullmesh", "hierarchy", "fullmesh_v2"]


@dataclass(frozen=True, slots=True)
class Qwen4ExpLengthSyncDecision:
    """Deterministic CPU length-sync skip vs copy+wait decision for QSA+GDN+PLE models."""

    applies: bool
    can_skip_cpu_length_sync: bool
    speculator_class: QwenSpeculatorClass
    init_sync_required: bool
    steady_branch: QwenSteadyBranch
    sparse_kv_offload_rejected_reason: str = ""

    def to_dict(self) -> JsonObject:
        return {
            "applies": self.applies,
            "can_skip_cpu_length_sync": self.can_skip_cpu_length_sync,
            "speculator_class": self.speculator_class,
            "init_sync_required": self.init_sync_required,
            "steady_branch": self.steady_branch,
            "sparse_kv_offload_rejected_reason": self.sparse_kv_offload_rejected_reason,
        }


@dataclass(frozen=True, slots=True)
class SolvedForceEplbPlan:
    """Resolved Force-EPLB communicator mode, realized transport, and kernel descriptors."""

    enabled: bool
    mode: ForceEplbMode
    transport: ForceEplbTransportKind
    kernel_source_kind: str
    native_protocol_kind: str
    token_partition_kind: str


@dataclass(frozen=True, slots=True)
class JointOffloadAndEplbConstraints:
    """Optional joint constraints for MC2, MSO, EPLB, mix placement, and expert offload."""

    mc2_comm_alg: Mc2CommAlgorithm = "default"
    dynamic_eplb: bool = False
    mix_placement: bool = False
    expert_offload_enabled: bool = False
    num_device_experts: int | None = None
    rl_enabled: bool = False
    generic_cpu_offload: bool = False
    use_v2_model_runner: bool = True
    sleep_mode: bool = False
    has_lora: bool = False
    has_kv_transfer: bool = False
    mega_moe_max_tokens: int = 0
    combine_quant_mode: int = 0


def _fact_value(values: tuple[tuple[str, JsonValue], ...], key: str) -> JsonValue:
    return next((item for field, item in reversed(values) if field == key), JsonNull.NULL)


def _is_qsa_layer(layer: LayerPlan) -> bool:
    return layer.attention == modes.LayerAttention.GQA and (
        layer.indexer_kind == modes.Indexer.QSA
        or (not layer.indexer_kind and layer.indexer and layer.indexer_type == modes.Indexer.FULL and not layer.compress_ratio)
    )


def eligible_qwen4_exp_builders(layers: Iterable[LayerPlan]) -> bool:
    """Qualify the modeled QSA + GDN structural layer inventory without inspecting model names."""
    inventory = tuple(layers)
    return any(_is_qsa_layer(layer) for layer in inventory) and all(
        layer.attention == modes.LayerAttention.GDN or _is_qsa_layer(layer) for layer in inventory
    )


def uncompressed_index_topk(model: ModelSpec) -> int:
    """Return declared uncompressed HF ``index_topk`` (>0), or 0 when compressed or QSA-only."""
    if any(layer.compress_ratio > 0 for layer in model.layer_plans):
        return 0
    declared = _fact_value(model.catalog_facts, "index_topk")
    return declared if type(declared) is int and declared > 0 else 0


def classify_structural_family(
    model: ModelSpec,
    traits: ModelStructuralTraits | None = None,
) -> str:
    """Classify a ``ModelSpec`` onto its finite structural-family capability key (AG014-safe)."""
    if model.domain == modes.ModelDomain.DIFFUSION.value:
        return "diffusion_dit"
    st = traits if traits is not None else extract_model_traits(model)
    plans = model.layer_plans
    if st.has_kda and st.has_mla:
        return "kda_mla"
    if st.has_gdn:
        if is_qwen4_exp_ple(model.engram) and eligible_qwen4_exp_builders(plans):
            return "gdn_qsa_ple_hc"
        return "gdn_gqa_hybrid"
    if st.has_mla:
        return "mla_compressed_csa2" if any(p.compress_ratio > 0 or p.indexer_type == modes.Indexer.C4 for p in plans) else "mla_dsa"
    if any(p.indexer_kind == modes.Indexer.REGION_CSA or p.indexer_type == modes.Indexer.REGION_CSA for p in plans):
        return "gqa_region_csa"
    if any(p.indexer for p in plans) and st.is_moe:
        return "gqa_blockmax_moe"
    if any((p.window > 0) or (p.kv_owner_layer_id >= 0 and p.kv_owner_layer_id != p.index) for p in plans):
        return "gqa_sliding_shared_kv"
    return "gqa_dense"


def resolve_qwen4_exp_length_sync(
    model: ModelSpec,
    *,
    hardware: str,
    speculator_class: QwenSpeculatorClass,
    pcp: int,
    dcp: int,
    sparse_kv_offload_enabled: bool = False,
    pp_exact_count_override: bool = False,
    realtime_multimodal_encoder: bool = False,
    eligible_builders: bool,
    init_sync_stream_available: bool = True,
) -> Qwen4ExpLengthSyncDecision:
    """Resolve CPU length-sync skip vs copy+wait and P-22 sparse offload rules structurally."""
    applies = is_qwen4_exp_ple(model.engram) and eligible_qwen4_exp_builders(model.layer_plans)
    if not applies:
        return Qwen4ExpLengthSyncDecision(False, False, speculator_class, False, "none")
    rejected = ""
    if sparse_kv_offload_enabled:
        if hardware.strip().upper() == modes.AscendFamily.A5:
            rejected = "P-22:sparse_kv_offload_a2_a3_only"
        elif not uncompressed_index_topk(model):
            rejected = "P-22:sparse_kv_offload_requires_uncompressed_index_topk"
    skip = (
        speculator_class == modes.SpeculatorClass.MTP.value
        and pcp == 1
        and dcp == 1
        and not (sparse_kv_offload_enabled or pp_exact_count_override or realtime_multimodal_encoder)
        and eligible_builders
        and init_sync_stream_available
    )
    branch: QwenSteadyBranch = "none"
    if not rejected and speculator_class != modes.SpeculatorClass.NONE.value:
        branch = "steady_eligible_no_copy_skip" if skip else "steady_copy_plus_wait"
    return Qwen4ExpLengthSyncDecision(True, skip, speculator_class, skip, branch, rejected)


def solve_qwen4_exp_length_sync_for_scenario(
    model: ModelSpec,
    arch_family: ArchFamilyId,
    parallel: SolvedParallelTopology,
    opt: OptimizationSpec,
    speculation: SolvedSpeculationGeometry,
    *,
    use_v2_model_runner: bool = True,
    pp_exact_count_override: bool = False,
    realtime_multimodal_encoder: bool = False,
    init_sync_stream_available: bool = True,
) -> Qwen4ExpLengthSyncDecision:
    """Bridge L2 scenario contracts into ``resolve_qwen4_exp_length_sync``."""
    method = "" if not use_v2_model_runner else speculation.method
    speculator: QwenSpeculatorClass = (
        "AscendMTPSpeculator" if method == modes.Speculator.MTP.value
        else "NgramGPUSpeculator" if method == modes.Speculator.NGRAM.value
        else "none" if not method or method == modes.Speculator.NONE.value
        else "other"
    )
    draft = model.auxiliary.value.mtp if model.auxiliary.present else EMPTY_SLOT
    eligible = eligible_qwen4_exp_builders(model.layer_plans) and (
        draft.present and eligible_qwen4_exp_builders(draft.value.layer_plans)
    )
    return resolve_qwen4_exp_length_sync(
        model,
        hardware=arch_family.lower(),
        speculator_class=speculator,
        pcp=parallel.pcp,
        dcp=parallel.dcp,
        sparse_kv_offload_enabled=resolve_or(opt.sparse_kv_offload, False),
        pp_exact_count_override=pp_exact_count_override,
        realtime_multimodal_encoder=realtime_multimodal_encoder,
        eligible_builders=eligible,
        init_sync_stream_available=init_sync_stream_available,
    )


def validate_sparse_kv_offload(
    model: ModelSpec,
    arch_family: ArchFamilyId,
    *,
    sparse_kv_offload: bool,
    kv_cache_dtype: str = "bf16",
    parallel: SolvedParallelTopology | None = None,
    topk_buffer_size: int = -1,
    proposal_tokens: int = 0,
) -> int:
    """Enforce P-22 sparse KV offload hardware, index_topk, topology, and packed-SFA guards."""
    if not sparse_kv_offload:
        return 0
    if arch_family == modes.AscendFamily.A5:
        raise ModelingError("P-22:sparse_kv_offload_a2_a3_only")
    topk = uncompressed_index_topk(model)
    if topk <= 0:
        raise ModelingError("P-22:sparse_kv_offload_requires_uncompressed_index_topk")
    if parallel is not None and (parallel.pcp > 1 or parallel.dcp > 1 or parallel.pp > 1):
        raise ModelingError("P-22:sparse_kv_offload_requires_pcp_dcp_pp_1")
    if kv_cache_dtype.strip().lower() in _PACKED_SFA_CACHE_DTYPES:
        raise ModelingError("P-22:sparse_kv_offload_forbids_packed_sfa_cache")
    eff_buf = (1 + max(0, proposal_tokens)) * 2048 if topk_buffer_size == -1 else topk_buffer_size
    if eff_buf < topk:
        raise ModelingError(f"P-22:sparse_kv_offload_buffer_below_topk:{eff_buf}<{topk}")
    return topk


def mega_moe_model_eligible(
    *,
    hidden_size: int,
    moe_intermediate_size: int,
    ep_world: int,
    num_experts: int,
    top_k: int,
    quant_method: str = "none",
    routed_expert_hidden_size: int | None = None,
) -> bool:
    """Deterministic MegaMoe hardware/shape/quant eligibility predicate."""
    width = hidden_size if routed_expert_hidden_size is None else routed_expert_hidden_size
    q_rule = lookup_quant_rule(quant_method)
    quant_ok = q_rule.supports_megamoe if q_rule is not None else False
    return (
        1024 <= width <= 8192 and width % 512 == 0
        and 256 <= moe_intermediate_size <= 4096 and moe_intermediate_size % 128 == 0
        and 2 <= ep_world <= _MEGAMOE_MAX_EP
        and num_experts > 0 and num_experts % ep_world == 0
        and 1 <= top_k <= 16 and quant_ok
    )


def _even_partition(total_layers: int, stages: int) -> tuple[int, ...]:
    base, rem = divmod(total_layers, stages)
    return tuple(base + (1 if idx < rem else 0) for idx in range(stages))


def solve_parallel_topology(
    parallel: ParallelSpec,
    num_devices: int,
    model: ModelSpec,
) -> tuple[SolvedParallelTopology, tuple[ResolvedFieldEntry, ...], tuple[NormalizationEntry, ...]]:
    """Validate and solve multi-axis parallel degrees, head sharding, and PP layer partition."""
    tp, dp, ep = resolve_or(parallel.tp, 1), resolve_or(parallel.dp, 1), resolve_or(parallel.ep, 1)
    pp, pcp, dcp = resolve_or(parallel.pp, 1), resolve_or(parallel.pcp, 1), resolve_or(parallel.dcp, 1)
    sp = resolve_or(parallel.sp, False)

    world_size = dp * pp * pcp * tp
    if world_size != num_devices:
        raise invalid_value_error("hardware.num_devices", num_devices, reason=f"Parallel world_size dp*pp*pcp*tp ({dp}*{pp}*{pcp}*{tp}={world_size}) != hardware.num_devices ({num_devices}).", suggested_fix=f"Set hardware.num_devices={world_size} or adjust parallel axes.", code="SIM_RESOLVE_WORLD_SIZE_MISMATCH")
    if dcp > tp * pcp * dp:
        raise invalid_value_error("parallel.dcp", dcp, reason=f"dcp ({dcp}) exceeds tp*pcp*dp ({tp * pcp * dp}).", suggested_fix=f"Set parallel.dcp <= {tp * pcp * dp}.", code="SIM_RESOLVE_DCP_INVALID")
    ep_domain = dp * pcp * tp
    if ep > ep_domain or (ep > 1 and ep_domain % ep != 0):
        raise invalid_value_error("parallel.ep", ep, reason=f"ep ({ep}) must divide dp*pcp*tp ({ep_domain}).", suggested_fix=f"Choose parallel.ep dividing {ep_domain}.", code="SIM_RESOLVE_EP_INVALID")
    etp = tp // ep if ep <= tp and tp % ep == 0 else 1

    if model.num_heads > 0:
        if model.num_heads % tp != 0:
            raise invalid_value_error("parallel.tp", tp, reason=f"Model num_heads ({model.num_heads}) is not divisible by tp ({tp}).", suggested_fix=f"Choose tp dividing {model.num_heads}.", code="SIM_RESOLVE_HEADS_INDIVISIBLE")
        local_q_heads = model.num_heads // tp
        kv_heads = model.num_kv_heads if model.num_kv_heads > 0 else model.num_heads
        if kv_heads >= tp:
            if kv_heads % tp != 0:
                raise invalid_value_error("parallel.tp", tp, reason=f"Model num_kv_heads ({kv_heads}) is not divisible by tp ({tp}).", suggested_fix=f"Choose tp dividing {kv_heads}.", code="SIM_RESOLVE_KV_HEADS_INDIVISIBLE")
            local_kv = kv_heads // tp
        else:
            if tp % kv_heads != 0:
                raise invalid_value_error("parallel.tp", tp, reason=f"KV head replication requires tp ({tp}) multiple of num_kv_heads ({kv_heads}).", suggested_fix=f"Choose tp as a multiple of {kv_heads}.", code="SIM_RESOLVE_KV_REPLICATION_INVALID")
            local_kv = 1
    else:
        local_q_heads, local_kv = 0, 0

    if is_set(parallel.pp_layer_partition):
        partition = parallel.pp_layer_partition
        if len(partition) != pp or sum(partition) != model.layers:
            raise invalid_value_error("parallel.pp_layer_partition", partition, reason=f"pp_layer_partition {partition} must have {pp} stages summing to model.layers={model.layers}.", suggested_fix=f"Provide {pp} positive integers summing to {model.layers}.", code="SIM_RESOLVE_PP_PARTITION_MISMATCH")
    else:
        if pp > model.layers:
            raise invalid_value_error("parallel.pp", pp, reason=f"pp ({pp}) exceeds model.layers ({model.layers}).", suggested_fix=f"Set parallel.pp <= {model.layers}.", code="SIM_RESOLVE_PP_EXCEEDS_LAYERS")
        partition = _even_partition(model.layers, pp)

    scoped_tp = resolve_or(parallel.scoped_tp, ())
    for scope_name, width in scoped_tp:
        if (tp * dp) % width != 0:
            raise invalid_value_error(
                f"parallel.scoped_tp.{scope_name}",
                width,
                reason=f"fine_grained_tp_not_divisor_of_stage:{width}!|{tp * dp} (scoped_tp width ({width}) must divide tp*dp ({tp * dp})).",
                suggested_fix=f"Choose a divisor of {tp * dp}.",
                code="SIM_RESOLVE_SCOPED_TP_INVALID",
            )

    resolved = (
        ResolvedFieldEntry("parallel.tp", str(tp), "explicit_caller" if is_set(parallel.tp) else "default"),
        ResolvedFieldEntry("parallel.dp", str(dp), "explicit_caller" if is_set(parallel.dp) else "default"),
        ResolvedFieldEntry("parallel.ep", str(ep), "explicit_caller" if is_set(parallel.ep) else "default"),
        ResolvedFieldEntry("parallel.pp", str(pp), "explicit_caller" if is_set(parallel.pp) else "default"),
        ResolvedFieldEntry("parallel.etp", str(etp), "stack_solver"),
    )
    return (
        SolvedParallelTopology(
            tp=tp, dp=dp, ep=ep, pp=pp, pcp=pcp, dcp=dcp, etp=etp, sp=sp,
            world_size=world_size, pp_layer_partition=partition,
            local_query_heads=local_q_heads, local_kv_heads=local_kv, scoped_tp=scoped_tp,
            shared_expert_dp=resolve_or(parallel.shared_expert_dp, False),
            redundant_experts_per_rank=resolve_or(parallel.redundant_experts_per_rank, 0),
            linear_sharding=resolve_or(parallel.linear_sharding, ()),
            pcp_o_proj_weight_sharding=resolve_or(parallel.pcp_o_proj_weight_sharding, False),
            dcp_q_replicate=resolve_or(parallel.dcp_q_replicate, False),
        ),
        resolved,
        (),
    )


def solve_block_geometry(
    traits: ModelStructuralTraits,
    workload: WorkloadSpec,
    profile: StackProfileRule,
    proposal_tokens: int,
    *,
    explicit_index_kernel_block_size: int | None = None,
    sparse_kv_offload: bool = False,
    model: ModelSpec | None = None,
    arch_family: ArchFamilyId | None = None,
    parallel: SolvedParallelTopology | None = None,
    kv_cache_dtype: str = "bf16",
    recover_ssm: bool = False,
) -> tuple[SolvedBlockGeometry, tuple[ResolvedFieldEntry, ...], tuple[NormalizationEntry, ...]]:
    """Separate paged KV ``allocator_block_size`` from backend ``kernel_block_size``."""
    norms: list[NormalizationEntry] = []
    if sparse_kv_offload and model is not None and arch_family is not None:
        validate_sparse_kv_offload(
            model, arch_family, sparse_kv_offload=True, kv_cache_dtype=kv_cache_dtype,
            parallel=parallel, proposal_tokens=proposal_tokens,
        )
    requested_declared = is_set(workload.block_size)
    allocator_block = resolve_or(workload.block_size, profile.default_block_size)
    if allocator_block < INDEX_KERNEL_BLOCK_ALIGN or allocator_block % INDEX_KERNEL_BLOCK_ALIGN != 0:
        raise invalid_value_error("workload.block_size", allocator_block, reason=f"block_size must be a positive multiple of {INDEX_KERNEL_BLOCK_ALIGN}.", suggested_fix=f"Use a multiple of {INDEX_KERNEL_BLOCK_ALIGN}, e.g. 64, 128, or 256.", code="SIM_RESOLVE_BLOCK_SIZE_ALIGN")

    is_paired_sfa = traits.cache_allocator == modes.CacheAllocator.PAIRED_SFA
    if is_paired_sfa and (not requested_declared or allocator_block == DEFAULT_INDEX_KERNEL_BLOCK_SIZE):
        kblock = explicit_index_kernel_block_size if explicit_index_kernel_block_size in SUPPORTED_INDEX_KERNEL_BLOCK_SIZES else DEFAULT_INDEX_KERNEL_BLOCK_SIZE
        min_mgr = PAIRED_SFA_MIN_MANAGER_BLOCK if (proposal_tokens > 0 or allocator_block <= DEFAULT_INDEX_KERNEL_BLOCK_SIZE) else allocator_block
        if model is not None:
            eff_model = (
                replace(model, kv_dtype=kv_cache_dtype, quant=Slot.of(replace(model.quant.value, kv_dtype=kv_cache_dtype)))
                if kv_cache_dtype and model.quant.present and (kv_cache_dtype != model.kv_dtype or kv_cache_dtype != model.quant.value.kv_dtype)
                else model
            )
            rt_par = SchemaParallelSpec(tp=parallel.tp, pcp=parallel.pcp, cp=parallel.dcp) if parallel is not None else SchemaParallelSpec()
            role = resolve_or(workload.role, "colocated").strip().lower()
            phases = ("prefill",) if role == modes.DeploymentRole.PD_PREFILL else ("decode",) if role == modes.DeploymentRole.PD_DECODE else ("prefill", "decode")
            phys_min = minimum_block_size(eff_model, proposals=proposal_tokens, runtime=Slot.of(Software(parallel=rt_par, recover_ssm=recover_ssm)), phases=phases, kernel_block_size=Slot.of(kblock), base_block_size=allocator_block)
            if phys_min > 0:
                min_mgr = max(min_mgr, phys_min)
        if min_mgr > allocator_block:
            norms.append(NormalizationEntry("workload.block_size", str(allocator_block), str(min_mgr), f"paired_sfa cache allocator lifts manager allocator_block_size to cover paired kernel pages ({kblock}).", "BLOCK_PAIRED_SFA_MANAGER_LIFT", _BLOCK_SOURCE_REF))
            allocator_block = min_mgr

    if explicit_index_kernel_block_size is not None:
        if explicit_index_kernel_block_size not in SUPPORTED_INDEX_KERNEL_BLOCK_SIZES:
            raise invalid_value_error("resolve.kernel_block_size", explicit_index_kernel_block_size, reason=f"index_kernel_block_size must be in {SUPPORTED_INDEX_KERNEL_BLOCK_SIZES}.", suggested_fix="Choose 16, 32, 64, or 128.", code="SIM_RESOLVE_KERNEL_BLOCK_UNSUPPORTED")
        kernel_block = explicit_index_kernel_block_size
    elif not traits.has_dsa_indexer:
        kernel_block = allocator_block
    elif is_paired_sfa:
        kernel_block = DEFAULT_INDEX_KERNEL_BLOCK_SIZE
    elif allocator_block in SUPPORTED_INDEX_KERNEL_BLOCK_SIZES:
        kernel_block = allocator_block
    else:
        divisors = [cand for cand in reversed(SUPPORTED_INDEX_KERNEL_BLOCK_SIZES) if allocator_block % cand == 0]
        kernel_block = divisors[0] if divisors else min(allocator_block, INDEX_KERNEL_BLOCK_MAX)

    if allocator_block % kernel_block != 0:
        raise invalid_value_error("workload.block_size", allocator_block, reason=f"allocator_block_size ({allocator_block}) must be divisible by kernel_block_size ({kernel_block}).", suggested_fix=f"Choose a multiple of {kernel_block}.", code="SIM_RESOLVE_KERNEL_BLOCK_MISMATCH")
    sub_blocks = allocator_block // kernel_block
    if traits.has_dsa_indexer and kernel_block != allocator_block:
        norms.append(NormalizationEntry("resolve.kernel_block_size", str(allocator_block), str(kernel_block), f"Sparse indexer kernel page size is capped at {kernel_block} while paged KV allocator uses {allocator_block} ({sub_blocks} kernel pages per manager block).", "BLOCK_INDEX_KERNEL_SPLIT", _BLOCK_SOURCE_REF))
    resolved = (
        ResolvedFieldEntry("resolve.allocator_block_size", str(allocator_block), "explicit_caller" if requested_declared else "stack_rule", source_ref=_BLOCK_SOURCE_REF),
        ResolvedFieldEntry("resolve.kernel_block_size", str(kernel_block), "stack_solver", source_ref=_BLOCK_SOURCE_REF),
    )
    return (
        SolvedBlockGeometry(allocator_block, kernel_block, sub_blocks, traits.cache_allocator or "standard", traits.has_dsa_indexer),
        resolved,
        tuple(norms),
    )


def _dtype_bytes(token: str) -> float:
    rule = lookup_quant_rule(token)
    return rule.weight_bytes_per_elem if rule is not None else 2.0


def _requires_a5_isa(token: str) -> bool:
    rule = lookup_quant_rule(token)
    return rule.requires_a5_isa if rule is not None else False


def solve_quant_binding(
    model: ModelSpec,
    opt: OptimizationSpec,
    arch_family: ArchFamilyId,
) -> tuple[SolvedQuantBinding, tuple[ResolvedFieldEntry, ...], tuple[NormalizationEntry, ...]]:
    """Resolve weight/activation/KV/indexer precision bindings with ISA and P-22 offload checks."""
    norms: list[NormalizationEntry] = []
    declared_quant = model.quantization or (model.quant.value.name if model.quant.present else "")
    request = QuantRequest.from_options(opt)
    raw_quant = request.key if request.kind is not QuantRequestKind.UNSET else (declared_quant or modes.Loader.NONE).strip().lower()
    if raw_quant == modes.ModelPrecision.MODELOPT_MXFP8:
        quant_method = "mxfp8"
        norms.append(NormalizationEntry("opt.quant", raw_quant, quant_method, "Normalized ModelOpt MXFP8 quant recipe alias to mxfp8.", "QUANT_RECIPE_ALIAS", _QUANT_SOURCE_REF))
    elif raw_quant == modes.ModelPrecision.W8A8_MXFP8_W4A8_MXFP:
        # The checkpoint names both projection schemes. Unlike QuaRot
        # MXFP8_MXFP4, this preset does not imply an FP8 KV/index cache.
        quant_method = "w4a8_mxfp"
        norms.append(NormalizationEntry(
            "opt.quant", raw_quant, quant_method, "MXFP8 linear weights and MXFP4 routed experts.",
            "QUANT_RECIPE_ALIAS", _QUANT_SOURCE_REF,
        ))
    elif raw_quant in _SUPPORTED_HF_QUANT_METHODS and raw_quant.endswith("_fp8"):
        is_moe_model = model.num_experts > 0 or any(p.num_experts > 0 for p in model.layer_plans)
        quant_method = "mxfp8_mxfp4" if is_moe_model else "fp8"
        norms.append(NormalizationEntry("opt.quant", raw_quant, quant_method, f"Normalized HF FP8 quant recipe alias {raw_quant!r} to {quant_method}.", "QUANT_RECIPE_ALIAS", _QUANT_SOURCE_REF))
    else:
        quant_method = raw_quant
    if (_requires_a5_isa(quant_method) or quant_method == modes.ModelPrecision.MXFP8_MXFP4) and arch_family != modes.AscendFamily.A5:
        raise invalid_value_error("opt.quant", quant_method, reason=f"Quantization format {quant_method!r} requires Ascend A5 (got {arch_family}).", suggested_fix="Use w8a8/bf16 on A2/A3 or target an A5 SKU.", code="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED")
    weight_dtype = model.weight_dtype.strip().lower() if quant_method in {modes.Loader.NONE, modes.Loader.AUTO} else quant_method
    explicit_float = request.key if request.kind is QuantRequestKind.FLOAT else ""
    activation_dtype = explicit_float or model.activation_dtype.strip().lower()
    if not activation_dtype:
        raise invalid_value_error("model.activation_dtype", model.activation_dtype, reason="ModelSpec must declare activation_dtype.", suggested_fix="Provide an explicit activation_dtype in the model catalog.", code="SIM_RESOLVE_MODEL_DTYPE_MISSING")
    base_q = model.quant.value if model.quant.present else QuantSpec(name=activation_dtype, native_format=activation_dtype)
    preset_res = (
        lookup_exact_quant_preset(quant_method, base_q)
        if request.kind is QuantRequestKind.PRESET and quant_method
        else None
    )
    if (
        request.kind is QuantRequestKind.PRESET
        and lookup_quant_rule(quant_method) is None
        and not (preset_res is not None and preset_res.found)
        and quant_method not in QUANT_PROTOCOL_PRESETS
        and not (model.quant.present and quant_method == model.quant.value.name.strip().lower())
    ):
        known = ", ".join(sorted(QUANT_PROTOCOL_PRESETS))
        raise invalid_value_error(
            "opt.quant",
            opt.quant,
            reason=f"Unknown quantization preset {opt.quant!r} (normalized {quant_method!r}).",
            suggested_fix=(
                f"Use a supported preset ({known}) or omit --quant to auto-detect from a local checkpoint directory."
            ),
            code="SIM_RESOLVE_QUANT_UNKNOWN",
        )
    raw_kv = opt.kv_cache_dtype.strip().lower() if is_set(opt.kv_cache_dtype) else "auto"
    raw_idx = opt.indexer_kv_dtype.strip().lower() if is_set(opt.indexer_kv_dtype) else "auto"
    preset_kv = explicit_float if (explicit_float and model.kv_dtype.strip().lower() == model.activation_dtype.strip().lower()) else ""
    preset_idx = ""
    if (
        (raw_kv == modes.CacheFormat.AUTO or raw_idx == modes.CacheFormat.AUTO)
        and preset_res is not None
        and preset_res.found
    ):
        preset_spec = preset_res.value
        if preset_spec.kv_dtype and preset_spec.kv_dtype != preset_spec.native_format:
            preset_kv = preset_spec.kv_dtype.strip().lower()
        if preset_spec.index_dtype and preset_spec.index_dtype != preset_spec.native_format:
            preset_idx = preset_spec.index_dtype.strip().lower()
    kv_dtype = (preset_kv or model.kv_dtype.strip().lower()) if raw_kv == modes.CacheFormat.AUTO else raw_kv
    if not kv_dtype:
        raise invalid_value_error("opt.kv_cache_dtype", raw_kv, reason="Neither ModelSpec.kv_dtype nor opt.kv_cache_dtype is declared.", suggested_fix="Provide an explicit kv_cache_dtype.", code="SIM_RESOLVE_KV_DTYPE_MISSING")
    if _requires_a5_isa(kv_dtype) and arch_family != modes.AscendFamily.A5:
        raise invalid_value_error("opt.kv_cache_dtype", kv_dtype, reason=f"KV cache dtype {kv_dtype!r} requires Ascend A5 (got {arch_family}).", suggested_fix="Use bf16/fp16/int8 KV cache on A2/A3 or target an A5 SKU.", code="SIM_RESOLVE_KV_DTYPE_ISA_UNSUPPORTED")
    indexer_dtype = (preset_idx or kv_dtype) if raw_idx == modes.CacheFormat.AUTO else raw_idx
    if arch_family == modes.AscendFamily.A5 and uses_gated_ring_indexer(model):
        # DeviceOperator selects both the 4-bit query and cache kernels.
        if raw_idx not in {modes.CacheFormat.AUTO, DTypeCode.MXFP4, DTypeCode.FP4_E2M1}:
            raise invalid_value_error(
                "opt.indexer_kv_dtype", raw_idx, reason="The packed gated-ring indexer requires MXFP4.",
                suggested_fix="Use auto or mxfp4.", code="SIM_RESOLVE_INDEXER_DTYPE_ISA_UNSUPPORTED",
            )
        indexer_dtype = "mxfp4"
    if uses_weighted_pool_indexer(model):
        # Both pins' get_indexer_k_dtype select the scatter implementation
        # independently of the weight checkpoint and the attention KV cache.
        indexer_dtype = "fp8_e4m3" if arch_family == modes.AscendFamily.A5 else "int8"
        aliases = {"fp8", "fp8_e4m3", "fp8_e4m3fn"} if arch_family == modes.AscendFamily.A5 else {"int8"}
        if raw_idx != modes.CacheFormat.AUTO and raw_idx not in aliases:
            raise invalid_value_error(
                "opt.indexer_kv_dtype", raw_idx,
                reason=f"The {arch_family} weighted-pool indexer stores {indexer_dtype} keys.",
                suggested_fix=f"Use auto or {indexer_dtype}.", code="SIM_RESOLVE_INDEXER_DTYPE_ISA_UNSUPPORTED",
            )
    if _requires_a5_isa(indexer_dtype) and arch_family != modes.AscendFamily.A5:
        raise invalid_value_error("opt.indexer_kv_dtype", indexer_dtype, reason=f"Indexer KV dtype {indexer_dtype!r} requires Ascend A5 (got {arch_family}).", suggested_fix="Use int8/bf16 indexer KV dtype on A2/A3 or target an A5 SKU.", code="SIM_RESOLVE_INDEXER_DTYPE_ISA_UNSUPPORTED")

    validate_sparse_kv_offload(model, arch_family, sparse_kv_offload=resolve_or(opt.sparse_kv_offload, False), kv_cache_dtype=kv_dtype)

    q_rule = lookup_quant_rule(weight_dtype)
    weight_nz_mode = 1 if (arch_family in {modes.AscendFamily.A2, modes.AscendFamily.A3} and q_rule is not None and q_rule.prefers_weight_nz_on_a2_a3) else 0
    resolved = (
        ResolvedFieldEntry("opt.quant", quant_method, "explicit_caller" if is_set(opt.quant) else "model_catalog", source_ref=_QUANT_SOURCE_REF),
        ResolvedFieldEntry("opt.kv_cache_dtype", kv_dtype, "explicit_caller" if is_set(opt.kv_cache_dtype) else "model_catalog", source_ref=_QUANT_SOURCE_REF),
        ResolvedFieldEntry("opt.indexer_kv_dtype", indexer_dtype, "explicit_caller" if is_set(opt.indexer_kv_dtype) else "stack_solver", source_ref=_QUANT_SOURCE_REF),
        ResolvedFieldEntry("resolve.weight_nz_mode", str(weight_nz_mode), "stack_solver", source_ref=_QUANT_SOURCE_REF),
    )
    return (
        SolvedQuantBinding(
            quant_method, weight_dtype, activation_dtype, kv_dtype, indexer_dtype,
            _dtype_bytes(weight_dtype), _dtype_bytes(kv_dtype), _dtype_bytes(indexer_dtype),
        ),
        resolved,
        tuple(norms),
    )


def solve_speculation_geometry(
    traits: ModelStructuralTraits,
    speculation: SpeculationSpec,
    profile: StackProfileRule,
) -> tuple[SolvedSpeculationGeometry, tuple[ResolvedFieldEntry, ...], tuple[NormalizationEntry, ...]]:
    """Resolve MTP / EAGLE / DFlash / DSpark / ngram verify width and SSM rollback behavior."""
    norms: list[NormalizationEntry] = []
    method: SpeculationMethod = "none" if speculation.method is UNSET else speculation.method
    proposals = resolve_or(speculation.proposal_tokens, 0)
    if proposals > 0 and method == modes.Speculator.NONE.value:
        raise invalid_value_error("speculation.method", method, reason=f"proposal_tokens={proposals} requires a non-'none' speculative method.", suggested_fix="Set speculation.method (e.g. 'mtp', 'eagle3', 'dflash', 'draft_model').", code="SIM_RESOLVE_SPEC_METHOD_REQUIRED")
    if method != modes.Speculator.NONE.value and proposals == 0:
        proposals = 1
        norms.append(NormalizationEntry("speculation.proposal_tokens", "UNSET", "1", f"Speculative method {method!r} defaults proposal_tokens to 1 when omitted.", "SPEC_DEFAULT_PROPOSAL_WIDTH", _SPEC_SOURCE_REF))
    verify_width = 1 + proposals
    acceptance = (
        float(speculation.observed_acceptance_length) if is_set(speculation.observed_acceptance_length)
        else float(speculation.acceptance_length) if is_set(speculation.acceptance_length)
        else 1.0
    )
    if is_set(speculation.recover_ssm):
        recover_ssm = speculation.recover_ssm and profile.supports_gdn_mtp_recover_ssm
    else:
        recover_ssm = bool(traits.has_recurrent and method == modes.Speculator.MTP.value and proposals > 0 and profile.supports_gdn_mtp_recover_ssm)
    resolved = (
        ResolvedFieldEntry("speculation.method", method, "explicit_caller" if is_set(speculation.method) else "default", source_ref=_SPEC_SOURCE_REF),
        ResolvedFieldEntry("speculation.verify_width", str(verify_width), "stack_solver", source_ref=_SPEC_SOURCE_REF),
        ResolvedFieldEntry("speculation.recover_ssm", str(recover_ssm), "explicit_caller" if is_set(speculation.recover_ssm) else "stack_solver", source_ref=_SPEC_SOURCE_REF),
    )
    return (
        SolvedSpeculationGeometry(
            method, proposals, verify_width, acceptance,
            resolve_or(speculation.draft_model, ""), resolve_or(speculation.draft_enforce_eager, False), recover_ssm,
        ),
        resolved,
        tuple(norms),
    )


def solve_capture_plan(
    opt: OptimizationSpec,
    workload: WorkloadSpec,
    profile: StackProfileRule,
    verify_width: int,
) -> tuple[SolvedCapturePlan, tuple[ResolvedFieldEntry, ...], tuple[NormalizationEntry, ...]]:
    """Compute ACLGraph decode/verify capture buckets scaled strictly by ``verify_width``."""
    norms: list[NormalizationEntry] = []
    eager_track = is_set(opt.feature_track) and opt.feature_track == modes.FeatureTrack.EAGER
    requested_mode: GraphCaptureMode = (
        ("eager" if eager_track else profile.default_graph_capture)
        if opt.graph_capture is UNSET else opt.graph_capture
    )
    if not profile.allows_graph_capture and requested_mode != modes.CaptureMode.EAGER.value:
        norms.append(NormalizationEntry("opt.graph_capture", requested_mode, "eager", f"Stack {profile.stack_id!r} forbids graph capture; forced to eager.", "RAW_EAGER_CAPTURE_DISABLED", profile.source_ref))
        capture_mode: GraphCaptureMode = "eager"
    elif is_set(opt.cudagraph_capture_sizes) and not opt.cudagraph_capture_sizes:
        if requested_mode != modes.CaptureMode.EAGER.value:
            norms.append(NormalizationEntry("opt.graph_capture", requested_mode, "eager", "Empty opt.cudagraph_capture_sizes=() disables ACLGraph capture (eager mode).", "CAPTURE_EMPTY_SIZES_EAGER", _CAPTURE_SOURCE_REF))
        capture_mode = "eager"
    else:
        capture_mode = requested_mode

    torch_compile = False if (not profile.allows_graph_capture or capture_mode == modes.CaptureMode.EAGER.value) else resolve_or(opt.torch_compile, True)
    requested_npugraph_ex = resolve_or(opt.npugraph_ex, False)
    npugraph_ex = requested_npugraph_ex and profile.supports_npugraph_ex and capture_mode != modes.CaptureMode.EAGER.value
    requested_super_kernel = resolve_or(opt.enable_super_kernel, False)
    super_kernel = requested_super_kernel and npugraph_ex and profile.supports_super_kernel
    if requested_super_kernel and not super_kernel:
        norms.append(NormalizationEntry(
            "opt.enable_super_kernel", "true", "false",
            "SuperKernel requires an enabled NpuGraphEx capture on a supported stack.",
            "CAPTURE_SUPER_KERNEL_UNAVAILABLE", profile.source_ref,
        ))
    if requested_npugraph_ex and not npugraph_ex:
        norms.append(NormalizationEntry("opt.npugraph_ex", "true", "false", f"Stack {profile.stack_id!r}:{profile.track!r} / capture={capture_mode!r} does not enable npugraph_ex.", "CAPTURE_NPUGRAPH_EX_UNAVAILABLE", profile.source_ref))
    max_seqs = resolve_or(workload.max_num_seqs, DEFAULT_MAX_NUM_SEQS)
    max_batched = resolve_or(workload.max_num_batched_tokens, DEFAULT_MAX_NUM_BATCHED_TOKENS)
    max_decode_slots = max_seqs * verify_width
    explicit_sizes = tuple(sorted(set(opt.cudagraph_capture_sizes))) if is_set(opt.cudagraph_capture_sizes) else ()
    decode_buckets: tuple[int, ...] = ()
    piecewise_buckets: tuple[int, ...] = ()
    if capture_mode in {modes.CaptureMode.FULL, modes.CaptureMode.FULL_DECODE_ONLY, modes.CaptureMode.FULL_AND_PIECEWISE}:
        if explicit_sizes:
            decode_buckets = explicit_sizes
        else:
            scaled = [tier * verify_width for tier in _BASE_DECODE_BATCH_TIERS if tier <= max_seqs]
            if max_decode_slots not in scaled:
                scaled.append(max_decode_slots)
            decode_buckets = tuple(sorted(set(scaled)))
    if capture_mode in {modes.CaptureMode.PIECEWISE, modes.CaptureMode.FULL_AND_PIECEWISE}:
        if explicit_sizes and capture_mode == modes.CaptureMode.PIECEWISE.value:
            piecewise_buckets = explicit_sizes
        else:
            pw = [tier for tier in _BASE_PIECEWISE_TOKEN_TIERS if tier <= max_batched]
            if max_batched not in pw:
                pw.append(max_batched)
            piecewise_buckets = tuple(sorted(set(pw)))

    resolved_list = [
        ResolvedFieldEntry("opt.graph_capture", capture_mode, "explicit_caller" if (is_set(opt.graph_capture) and capture_mode == opt.graph_capture) else "stack_rule", source_ref=_CAPTURE_SOURCE_REF),
        ResolvedFieldEntry("resolve.capture_verify_stride", str(verify_width), "stack_solver", source_ref=_CAPTURE_SOURCE_REF),
    ]
    if is_set(opt.cudagraph_capture_sizes):
        resolved_list.append(ResolvedFieldEntry("opt.cudagraph_capture_sizes", ",".join(str(b) for b in explicit_sizes), "explicit_caller", source_ref=_CAPTURE_SOURCE_REF))
    return SolvedCapturePlan(capture_mode, torch_compile, npugraph_ex, super_kernel, verify_width, decode_buckets, piecewise_buckets), tuple(resolved_list), tuple(norms)


def select_capture_bucket(
    capture: SolvedCapturePlan,
    phase: str,
    active_tokens: int,
) -> tuple[int, int]:
    """Return ``(padded_tokens, capture_bucket)`` for ``phase`` and ``active_tokens``."""
    return impl_select_capture_bucket(
        CaptureBucketContext(
            capture_mode=capture.capture_mode,
            phase=phase,
            active_tokens=active_tokens,
            decode_capture_buckets=capture.decode_capture_buckets,
            piecewise_capture_buckets=capture.piecewise_capture_buckets,
        )
    )


def solve_force_eplb_plan(
    arch_family: ArchFamilyId,
    traits: ModelStructuralTraits,
    parallel: SolvedParallelTopology,
    opt: OptimizationSpec,
    *,
    num_experts: int = 0,
) -> SolvedForceEplbPlan:
    """Solve Force-EPLB communicator qualification, transport control, and kernel descriptors."""
    if not resolve_or(opt.force_eplb, False):
        return SolvedForceEplbPlan(False, "off", "", "", "", "")
    mode = qualified_force_eplb_mode(
        arch_family, traits.is_moe, parallel.sp, parallel.tp, parallel.dp,
        parallel.ep, parallel.dcp, parallel.pcp, expert_tp=parallel.etp,
    )
    if mode == modes.EplbMode.OFF.value:
        raise ModelingError(
            f"force_eplb_requires_compatible_communicator:{arch_family}:"
            f"tp={parallel.tp}:dp={parallel.dp}:ep={parallel.ep}:dcp={parallel.dcp}"
        )
    requested_comm: MoeCommModeKind = "auto" if opt.moe_comm_mode is UNSET else opt.moe_comm_mode
    if requested_comm == modes.Communication.AUTO.value:
        a2_allgather = arch_family == modes.AscendFamily.A2 and (
            parallel.ep < _A2_MC2_MIN_EP_WORLD_SIZE
            or (num_experts > 0 and num_experts // max(1, parallel.ep) > _A2_MC2_MAX_EXPERTS_PER_RANK)
        )
        transport: ForceEplbTransportKind = "allgather" if a2_allgather else "mc2"
    elif requested_comm == modes.Communication.ALLGATHER.value:
        transport = "allgather"
    elif requested_comm == modes.Communication.ALLTOALL.value:
        transport = "alltoall"
    elif requested_comm == modes.Communication.MC2.value:
        transport = "mc2"
    else:
        raise ModelingError(f"force_eplb_moe_comm_mode_unsupported:{requested_comm}")

    if transport == modes.Communication.MC2.value:
        return SolvedForceEplbPlan(
            True, mode, transport, f"ascend_{mode}",
            "arch35_fullmesh" if arch_family == modes.AscendFamily.A5 else "arch22_v2_caller",
            "ascend_mc2_tp_slice" if mode == modes.EplbMode.MC2_TP.value else "",
        )
    return SolvedForceEplbPlan(True, mode, transport, f"ascend_{transport}_force_eplb", "", "")


def validate_mc2_hardware_guards(
    arch_family: ArchFamilyId,
    parallel: SolvedParallelTopology,
    *,
    combine_quant_mode: int = 0,
    mc2_comm_alg: Mc2CommAlgorithm = "default",
) -> None:
    """Enforce CANN A3 MC2 combine-quant and 16-aligned hierarchical EP bounds."""
    if arch_family != modes.AscendFamily.A5 and combine_quant_mode != 0:
        raise ModelingError(f"combine_quant_mode_unsupported_arch:{arch_family.lower()}:mode={combine_quant_mode}")
    if (
        arch_family == modes.AscendFamily.A3
        and mc2_comm_alg == modes.Mc2Algorithm.HIERARCHY.value
        and (parallel.ep < _A3_HIERARCHY_EP_ALIGNMENT or parallel.ep % _A3_HIERARCHY_EP_ALIGNMENT != 0)
    ):
        raise ModelingError(f"mc2_comm_alg_hierarchy_requires_ep16_aligned:a3:ep={parallel.ep}")


def validate_mc2_mso_eplb_offload_joint(
    *,
    arch_family: ArchFamilyId,
    parallel: SolvedParallelTopology,
    effective_fused_mc2: int,
    multistream_shared_expert: bool,
    force_eplb: bool,
    num_experts: int,
    joint: JointOffloadAndEplbConstraints,
) -> None:
    """Enforce joint MC2 / MSO / EPLB / mix-placement / expert-offload constraints."""
    if joint.mega_moe_max_tokens < 0:
        raise ModelingError("mega_moe_max_tokens_must_be_non_negative")
    if force_eplb and joint.dynamic_eplb:
        raise ModelingError("force_eplb_mutually_exclusive_with_dynamic_eplb")
    if joint.combine_quant_mode != 0:
        validate_mc2_hardware_guards(
            arch_family, parallel, combine_quant_mode=joint.combine_quant_mode, mc2_comm_alg="default",
        )
    if joint.mc2_comm_alg == modes.Mc2Algorithm.FULLMESH_V2.value and arch_family != modes.AscendFamily.A3:
        raise ModelingError(f"mc2_comm_alg_fullmesh_v2_requires_a3:{arch_family}")
    if joint.mc2_comm_alg == modes.Mc2Algorithm.HIERARCHY.value:
        if arch_family == modes.AscendFamily.A5:
            raise ModelingError("mc2_comm_alg_hierarchy_unsupported_on_a5")
        if effective_fused_mc2 > FUSED_MC2_DISABLED:
            raise ModelingError("fused_mc2_mutually_exclusive_with_hierarchy_comm")
        validate_mc2_hardware_guards(
            arch_family, parallel, combine_quant_mode=joint.combine_quant_mode, mc2_comm_alg=joint.mc2_comm_alg,
        )
        total_experts = num_experts + (parallel.redundant_experts_per_rank * parallel.ep if joint.dynamic_eplb else 0)
        if total_experts > _HIERARCHY_MAX_EXPERTS:
            raise ModelingError(f"mc2_hierarchy_exceeds_512_experts:{total_experts}")
    if joint.mix_placement and (parallel.shared_expert_dp or multistream_shared_expert):
        raise ModelingError("mix_placement_forbids_shared_expert_dp_and_mso")
    if joint.expert_offload_enabled:
        if arch_family != modes.AscendFamily.A5:
            raise ModelingError(f"expert_offload_requires_a5:{arch_family}")
        if not joint.use_v2_model_runner:
            raise ModelingError("expert_offload_requires_model_runner_v2")
        if joint.sleep_mode:
            raise ModelingError("expert_offload_forbids_sleep_mode")
        if joint.num_device_experts is None or joint.num_device_experts <= 0:
            raise ModelingError("expert_offload_requires_positive_num_device_experts")
        if (parallel.tp, parallel.dp, parallel.pp, parallel.pcp, parallel.dcp, parallel.ep) != (1, 1, 1, 1, 1, 1):
            raise ModelingError("expert_offload_requires_single_rank_parallel")
        for active, name in (
            (joint.has_lora, "lora_config"), (joint.has_kv_transfer, "kv_transfer_config"),
            (joint.generic_cpu_offload, "generic_cpu_offload"), (joint.mix_placement, "mix_placement"),
            (force_eplb, "enable_force_eplb"), (effective_fused_mc2 > FUSED_MC2_DISABLED, "enable_fused_mc2"),
            (multistream_shared_expert, "multistream_overlap_shared_expert"),
            (parallel.shared_expert_dp, "enable_shared_expert_dp"),
            (joint.dynamic_eplb, "dynamic_eplb"), (joint.rl_enabled, "rl_config"),
        ):
            if active:
                raise ModelingError(f"expert_offload_incompatible_with:{name}")


def solve_moe_comm_and_overlap(
    traits: ModelStructuralTraits,
    opt: OptimizationSpec,
    parallel: SolvedParallelTopology,
    env: RuntimeEnv,
    profile: StackProfileRule,
    arch_family: ArchFamilyId,
    *,
    joint: JointOffloadAndEplbConstraints | None = None,
    num_experts: int = 0,
    quant_method: str = "",
) -> tuple[SolvedMoeCommPlan, tuple[ResolvedFieldEntry, ...], tuple[NormalizationEntry, ...]]:
    """[Cohesive-Pipeline] Solve coupled stack-arch, MC2, MegaMoe shared-expert fusion, MSO, Force-EPLB, and HCCL."""
    norms: list[NormalizationEntry] = []
    if arch_family not in profile.supported_arch_families:
        raise invalid_value_error("hardware.sku", arch_family, reason=f"Stack {profile.stack_id!r} does not support Ascend arch {arch_family!r}.", suggested_fix=f"Use one of {sorted(profile.supported_arch_families)} or switch env.stack.", code="SIM_RESOLVE_STACK_ARCH_UNSUPPORTED")
    if resolve_or(opt.sparse_kv_offload, False) and (parallel.pcp > 1 or parallel.dcp > 1 or parallel.pp > 1):
        raise ModelingError("P-22:sparse_kv_offload_requires_pcp_dcp_pp_1")

    hccl_mode: HcclExpansionMode = profile.default_hccl_mode(arch_family) if env.hccl_op_expansion_mode is UNSET else env.hccl_op_expansion_mode
    if hccl_mode in _A5_ONLY_HCCL_MODES and arch_family != modes.AscendFamily.A5:
        raise invalid_value_error("env.hccl_op_expansion_mode", hccl_mode, reason=f"HCCL expansion mode {hccl_mode!r} is supported on A5 only (got {arch_family}).", suggested_fix="Use env.hccl_op_expansion_mode='AIV' on A2/A3.", code="SIM_RESOLVE_HCCL_MODE_UNSUPPORTED")

    force_plan = solve_force_eplb_plan(arch_family, traits, parallel, opt, num_experts=num_experts)

    requested_mc2 = resolve_or(opt.fused_mc2, FUSED_MC2_DISABLED)
    eff_quant = (quant_method or (opt.quant if is_set(opt.quant) else "")).strip().lower()
    megamoe_provider_ok = (
        bool(env.installed_providers & {"cann_ops_megamoe", "cann_ops_transformer"})
        if is_set(env.installed_providers)
        else (arch_family in {modes.AscendFamily.A3, modes.AscendFamily.A5} and profile.allows_optional_fusions)
    )
    effective_mc2 = requested_mc2
    megamoe_shared_fusion = False

    if not profile.allows_optional_fusions:
        if requested_mc2 > FUSED_MC2_DISABLED:
            norms.append(NormalizationEntry("opt.fused_mc2", str(requested_mc2), "0", f"Stack {profile.stack_id!r} disables optional fusions including fused_mc2.", "RAW_EAGER_MC2_DISABLED", profile.source_ref))
        effective_mc2 = FUSED_MC2_DISABLED
    elif (
        requested_mc2 == FUSED_MC2_MEGAMOE_SHARED
        and profile.stack_id != modes.StackFramework.IDEAL_TARGET
        and a5_w8a8_dynamic_level3(arch_family, requested_mc2, eff_quant)
        and not traits.has_gated_shared_expert
    ):
        raise ModelingError(NGP18_REASON)
    elif (
        requested_mc2 == FUSED_MC2_MEGAMOE_SHARED
        and arch_family == modes.AscendFamily.A5
        and is_set(opt.quant)
        and eff_quant in _A5_BLOCK_FP8_RECIPES
    ):
        norms.append(NormalizationEntry("opt.fused_mc2", "3", "0", f"Ascend A5 block-FP8 ({eff_quant!r}) MegaMoE level-3 downgrades to unfused V3 dispatch/combine.", "MC2_A5_FP8_L3_DOWNGRADE", _MC2_SOURCE_REF))
        effective_mc2 = FUSED_MC2_DISABLED
    elif (
        requested_mc2 == FUSED_MC2_DISABLED
        and force_plan.enabled
        and force_plan.transport == modes.Communication.MC2.value
        and opt.fused_mc2 is UNSET
        and not resolve_or(opt.multistream_shared_expert, False)
    ):
        if arch_family in {modes.AscendFamily.A3, modes.AscendFamily.A5} and traits.is_moe and parallel.ep > 1:
            effective_mc2 = FUSED_MC2_DISPATCH_COMBINE
    elif requested_mc2 > FUSED_MC2_DISABLED and (arch_family not in {modes.AscendFamily.A3, modes.AscendFamily.A5} or not traits.is_moe or parallel.ep <= 1):
        norms.append(NormalizationEntry("opt.fused_mc2", str(requested_mc2), "0", f"fused_mc2={requested_mc2} requires MoE model with EP > 1 on A3/A5 (got arch={arch_family}, is_moe={traits.is_moe}, ep={parallel.ep}).", "MC2_INELIGIBLE_DOWNGRADE", _MC2_SOURCE_REF))
        effective_mc2 = FUSED_MC2_DISABLED
    elif requested_mc2 >= FUSED_MC2_MEGAMOE and (not megamoe_provider_ok or parallel.ep > _MEGAMOE_MAX_EP):
        norms.append(NormalizationEntry("opt.fused_mc2", str(requested_mc2), str(FUSED_MC2_DISABLED), "MegaMoe requires provider and EP <= 64; downgraded to fused_mc2=0.", "MC2_PROVIDER_DOWNGRADE", _MC2_SOURCE_REF))
        effective_mc2 = FUSED_MC2_DISABLED
    elif requested_mc2 == FUSED_MC2_MEGAMOE_SHARED:
        if traits.has_latent_moe:
            raise invalid_value_error(
                "opt.fused_mc2", requested_mc2,
                reason="MegaMoe shared-expert fusion (fused_mc2=3) does not support latent-MoE models.",
                suggested_fix="Set opt.fused_mc2=2.", code="SIM_RESOLVE_MC2_LATENT_MOE_UNSUPPORTED",
            )
        rc1_shared_dp_ok = profile.stack_id == DEFAULT_STACK_ID and profile.track == modes.StackRelease.RC1.value and parallel.shared_expert_dp
        rc1_mx_ok = (
            profile.stack_id == DEFAULT_STACK_ID
            and profile.track == modes.StackRelease.RC1.value
            and arch_family == modes.AscendFamily.A5
            and is_set(opt.quant)
            and eff_quant in _A5_RC1_MX_MEGAMOE_RECIPES
        )
        a3_l3_ok = (
            arch_family == modes.AscendFamily.A3
            and eff_quant in _A3_INT_MEGAMOE_L3_RECIPES
            and (profile.supports_megamoe_shared_fusion or rc1_shared_dp_ok)
        )
        a5_l3_ok = (
            arch_family == modes.AscendFamily.A5
            and (profile.supports_megamoe_shared_fusion or rc1_shared_dp_ok or rc1_mx_ok)
        )
        can_fuse_shared = (
            (a5_l3_ok or a3_l3_ok)
            and traits.has_shared_expert
            and not traits.has_gated_shared_expert
        )
        if can_fuse_shared:
            megamoe_shared_fusion, effective_mc2 = True, FUSED_MC2_MEGAMOE_SHARED
        else:
            reasons: list[str] = []
            if traits.has_gated_shared_expert:
                reasons.append("model uses gated shared expert")
            if not traits.has_shared_expert:
                reasons.append("model has no shared expert")
            if arch_family not in {modes.AscendFamily.A3, modes.AscendFamily.A5}:
                reasons.append(f"arch {arch_family} unsupported")
            elif arch_family == modes.AscendFamily.A3 and eff_quant not in _A3_INT_MEGAMOE_L3_RECIPES:
                reasons.append(f"A3 MegaMoe level-3 requires int8/w4a8 quant (got {eff_quant!r})")
            if not (profile.supports_megamoe_shared_fusion or rc1_shared_dp_ok or rc1_mx_ok):
                reasons.append(f"stack track {profile.track!r} lacks MegaMoe shared-expert fusion")
            norms.append(NormalizationEntry("opt.fused_mc2", "3", "2", f"Conditionally downgraded fused_mc2=3 -> 2 (MegaMoe without shared-expert fusion): {'; '.join(reasons)}.", "MC2_SHARED_EXPERT_DOWNGRADE", _MC2_SOURCE_REF))
            effective_mc2 = FUSED_MC2_MEGAMOE

    eager_track = is_set(opt.feature_track) and opt.feature_track == modes.FeatureTrack.EAGER
    mix_or_offload = joint is not None and (joint.mix_placement or joint.expert_offload_enabled)
    if is_set(opt.multistream_shared_expert):
        requested_mso = opt.multistream_shared_expert
        if requested_mso and effective_mc2 > FUSED_MC2_DISABLED:
            norms.append(NormalizationEntry("opt.multistream_shared_expert", "true", "false", f"multistream_shared_expert is mutually exclusive with active fused_mc2={effective_mc2}.", "MSO_MC2_MUTEX", _MC2_SOURCE_REF))
            effective_mso = False
        elif requested_mso and not traits.has_shared_expert:
            norms.append(NormalizationEntry("opt.multistream_shared_expert", "true", "false", "Model has no shared expert; multistream_shared_expert disabled.", "MSO_NO_SHARED_EXPERT", _MC2_SOURCE_REF))
            effective_mso = False
        else:
            effective_mso = requested_mso and profile.supports_multistream_shared_expert
    else:
        effective_mso = (
            profile.supports_multistream_shared_expert
            and profile.allows_optional_fusions
            and not eager_track
            and traits.is_moe
            and traits.has_shared_expert
            and parallel.ep > 1
            and requested_mc2 == FUSED_MC2_DISABLED
            and effective_mc2 == FUSED_MC2_DISABLED
            and not mix_or_offload
        )
        requested_mso = effective_mso

    requested_comm: MoeCommModeKind = "auto" if opt.moe_comm_mode is UNSET else opt.moe_comm_mode
    if force_plan.enabled:
        effective_comm: MoeCommModeKind = force_plan.transport or "mc2"
    elif requested_comm == modes.Communication.AUTO.value:
        effective_comm = "mc2" if effective_mc2 > FUSED_MC2_DISABLED else ("auto" if traits.is_moe and parallel.ep > 1 else "allgather")
    else:
        effective_comm = requested_comm

    if joint is not None:
        validate_mc2_mso_eplb_offload_joint(
            arch_family=arch_family, parallel=parallel, effective_fused_mc2=effective_mc2,
            multistream_shared_expert=effective_mso, force_eplb=force_plan.enabled, num_experts=num_experts, joint=joint,
        )

    mlapo = resolve_or(opt.mlapo, False) and traits.has_mla and profile.supports_mlapo
    flashcomm1 = resolve_or(opt.flashcomm1, False) and profile.allows_optional_fusions
    sfa_dcp_idx = resolve_or(opt.sfa_dcp_sharded_indexer, False) and traits.has_dsa_indexer and profile.supports_sfa_dcp_sharded_indexer
    prefill_mc2 = resolve_or(opt.prefill_mc2, False) and effective_mc2 > FUSED_MC2_DISABLED

    resolved = [
        ResolvedFieldEntry("env.hccl_op_expansion_mode", hccl_mode, "explicit_caller" if is_set(env.hccl_op_expansion_mode) else "stack_rule", source_ref=profile.source_ref),
        ResolvedFieldEntry("opt.fused_mc2", str(effective_mc2), "stack_solver" if effective_mc2 != requested_mc2 else ("explicit_caller" if is_set(opt.fused_mc2) else "default"), source_ref=_MC2_SOURCE_REF, raw_value=str(requested_mc2)),
        ResolvedFieldEntry("opt.multistream_shared_expert", str(effective_mso), "stack_solver" if effective_mso != requested_mso else ("explicit_caller" if is_set(opt.multistream_shared_expert) else "default"), source_ref=_MC2_SOURCE_REF),
        ResolvedFieldEntry("opt.moe_comm_mode", effective_comm, "stack_solver", source_ref=_MC2_SOURCE_REF),
        ResolvedFieldEntry("opt.force_eplb_mode", force_plan.mode, "stack_solver", source_ref=_FORCE_EPLB_SOURCE_REF),
    ]
    if force_plan.enabled:
        resolved.append(ResolvedFieldEntry("opt.force_eplb_transport", force_plan.transport, "stack_solver", source_ref=_FORCE_EPLB_SOURCE_REF))
    return (
        SolvedMoeCommPlan(
            effective_comm, requested_mc2, effective_mc2, megamoe_provider_ok, megamoe_shared_fusion,
            prefill_mc2, effective_mso, force_plan.mode, mlapo, flashcomm1, sfa_dcp_idx, hccl_mode,
        ),
        tuple(resolved),
        tuple(norms),
    )


def compute_mc2_tokens_capacity(
    *,
    tensor_parallel_size: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    verify_width: int,
    decode_capture_buckets: tuple[int, ...],
    graph_capture_mode: GraphCaptureMode,
    prefill_mc2: bool,
    effective_fused_mc2: int = 0,
    megamoe_supported: bool = False,
) -> int:
    """Compute upstream ``set_mc2_tokens_capacity`` offline without runtime imports."""
    tp = max(1, int(tensor_parallel_size))
    if prefill_mc2:
        raw_max_tokens = max(1, int(max_num_batched_tokens))
    elif graph_capture_mode != modes.CaptureMode.EAGER.value and decode_capture_buckets:
        raw_max_tokens = max(decode_capture_buckets)
    else:
        raw_max_tokens = max(1, int(max_num_seqs) * max(1, int(verify_width)))
    tokens_per_tp_rank = (raw_max_tokens + tp - 1) // tp
    rank_limit = (
        _MEGA_MOE_TOKENS_PER_RANK_LIMIT
        if (effective_fused_mc2 > FUSED_MC2_DISABLED and megamoe_supported)
        else _MC2_TOKENS_PER_RANK_LIMIT
    )
    return min(tokens_per_tp_rank, rank_limit) * tp


def compute_git_blob_sha1(source_bytes: bytes) -> str:
    """Compute the canonical Git object SHA-1 digest for ``source_bytes``."""
    return hashlib.sha1(b"blob " + str(len(source_bytes)).encode("ascii") + b"\0" + source_bytes).hexdigest()


@dataclass(frozen=True, slots=True)
class Mc2CapacityInputs:
    """Raw caller parameters corresponding to upstream ``set_mc2_tokens_capacity``."""

    max_num_seqs: int
    max_num_batched_tokens: int
    verify_width: int
    decode_capture_buckets: tuple[int, ...]
    graph_capture_mode: GraphCaptureMode
    prefill_mc2: bool
    effective_fused_mc2: int = 0
    megamoe_supported: bool = False


@dataclass(frozen=True, slots=True)
class HostSourceArtifact:
    """One pure-Host Python source file participating in upstream chain AST verification."""

    relative_path: str
    source_bytes: bytes
    expected_blob_sha1: str | None = None
    role: SourceBlobRole = "caller_context"
    entry_function: str | None = None


HostAstVerificationStatus = Literal["verified", "verified_rejection", "capability_gap"]


@dataclass(frozen=True, slots=True)
class HostAstVerificationResult:
    """Structured outcome of pure-Host AST caller-chain verification."""

    status: HostAstVerificationStatus
    contract_decision: MoeCommSelectorDecision | None
    host_comm_type: MoeCommSelectedType | None
    host_ep_world_size: int | None
    host_max_tokens_across_dp: int | None
    host_mc2_tokens_capacity: int | None
    contract_rejected_reason: str | None = None
    host_rejected_reason: str | None = None
    observed_blob_anchors: tuple[SourceBlobAnchor, ...] = ()
    capability_gaps: tuple[CapabilityGap, ...] = ()
    verified_chain_steps: tuple[str, ...] = ()


def _evaluate_moe_comm_contract_outcome(
    inputs: MoeCommSelectorInputs,
    *,
    stack_pin: str = "v0.34.0rc1@f76408ca",
    framework: StackFrameworkId = "vllm_ascend",
) -> tuple[MoeCommSelectorDecision | None, str | None]:
    effective_ep, max_tokens, cap, early, rejection = check_moe_comm_inputs(inputs)
    if rejection is not None:
        return None, rejection
    if early is not None:
        return early, None
    cli_dec, cli_rejection = check_cli_moe_comm_override(inputs, effective_ep, max_tokens, cap)
    if cli_rejection is not None:
        return None, cli_rejection
    if cli_dec is not None:
        return cli_dec, None
    release_id = classify_stack_release(stack_pin)
    bundle = resolve_stack_policy_bundle(framework, release_id, ApplicabilityDomain(arch_family=inputs.arch_family))
    return bundle.moe.select_moe_comm_mode(bundle.moe, inputs), None


def _select_moe_comm_contract_core(
    inputs: MoeCommSelectorInputs,
    *,
    stack_pin: str = "v0.34.0rc1@f76408ca",
    framework: StackFrameworkId = "vllm_ascend",
) -> MoeCommSelectorDecision:
    decision, rejection = _evaluate_moe_comm_contract_outcome(inputs, stack_pin=stack_pin, framework=framework)
    if rejection is not None or decision is None:
        raise ModelingError(rejection or "moe_comm_selector_rejected")
    return decision


def select_moe_comm_contract(
    inputs: MoeCommSelectorInputs,
    *,
    host_source_bytes: bytes | None = None,
    expected_blob: str = ASCEND_FORWARD_CONTEXT_SELECTOR_BLOB,
    stack_pin: str = "v0.34.0rc1@f76408ca",
    framework: StackFrameworkId = "vllm_ascend",
) -> MoeCommSelectorDecision:
    """Evaluate the versioned MoE communication contract from explicit raw inputs.

    When ``host_source_bytes`` is supplied, cross-checks the contract fail-closed against the
    pinned pure-Host AST (across ``A2``/``A3``/``A5`` and full function bodies) before returning.
    """
    if host_source_bytes is not None:
        decision, _ = verify_moe_comm_contract_against_source(
            host_source_bytes,
            inputs,
            expected_blob=expected_blob,
            stack_pin=stack_pin,
            framework=framework,
        )
        return decision
    return _select_moe_comm_contract_core(inputs, stack_pin=stack_pin, framework=framework)


class _HostAstRejectedError(Exception):
    pass


class _HostAstUnprovableError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class _HostAstEnumValue:
    enum_name: str
    member_name: str


@dataclass(frozen=True, slots=True)
class _HostAstFunctionRef:
    module_path: str
    qualname: str
    node: ast.FunctionDef


@dataclass(frozen=True, slots=True)
class _HostAstClassRef:
    module_path: str
    class_name: str


@dataclass(frozen=True, slots=True)
class _HostAstBuiltinRef:
    name: str


@dataclass(frozen=True, slots=True)
class _HostAstUnresolvedSymbol:
    qualname: str


@dataclass(frozen=True, slots=True)
class _HostAstBoundMethod:
    receiver: _HostAstNamespace
    fn_ref: _HostAstFunctionRef


@dataclass(frozen=True, slots=True)
class _HostAstNamespace:
    name: str
    attrs: dict[str, HostAstValue]
    class_ref: _HostAstClassRef | None = None


@dataclass(frozen=True, slots=True)
class _HostAstRecord:
    """A dictionary literal in the restricted host-language evaluator."""

    fields: Mapping[str, HostAstValue]

    def __len__(self) -> int:
        return len(self.fields)


HostAstValue: TypeAlias = (
    None
    | bool
    | int
    | float
    | str
    | _HostAstEnumValue
    | _HostAstFunctionRef
    | _HostAstClassRef
    | _HostAstBuiltinRef
    | _HostAstUnresolvedSymbol
    | _HostAstBoundMethod
    | _HostAstNamespace
    | tuple["HostAstValue", ...]
    | list["HostAstValue"]
    | _HostAstRecord
)


@dataclass(slots=True)
class _HostClassSpec:
    module_path: str
    class_name: str
    enum_members: dict[str, _HostAstEnumValue]
    class_attrs: dict[str, HostAstValue]
    methods: dict[str, _HostAstFunctionRef]


@dataclass(slots=True)
class _HostModuleSpec:
    relative_path: str
    dotted_name: str
    globals_env: dict[str, HostAstValue]
    functions: dict[str, _HostAstFunctionRef]
    classes: dict[str, _HostClassSpec]
    assigns: list[tuple[ast.expr, ast.expr]]
    imports: list[ast.Import | ast.ImportFrom]


_PURE_STDLIB_BUILTINS: Final[frozenset[str]] = frozenset({
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate",
    "int", "len", "list", "max", "min", "range", "round", "sorted", "str", "sum", "tuple",
})
_OBSERVED_AST_SCALAR_VARS: Final[frozenset[str]] = frozenset({
    "ep_world_size",
    "effective_ep_world_size",
    "effective_ep",
    "num_tokens",
    "max_tokens",
    "max_tokens_across_dp",
    "mc2_tokens_capacity",
})
_CANONICAL_COMM_NAME_MAP: Final[dict[str, MoeCommSelectedType]] = {
    "local": "local",
    "allgather": "allgather",
    "mc2": "mc2",
    "alltoall": "alltoall",
    "alltoallv": "alltoall",
    "ep_alltoall": "alltoall",
}
_REQUIRED_CHAIN_PATHS: Final[tuple[str, ...]] = (
    ASCEND_FORWARD_CONTEXT_PATH,
    NPU_COMMUNICATOR_PATH,
    TOKEN_DISPATCHER_PATH,
)
_ENTRY_FUNCTION_CANDIDATES: Final[tuple[str, ...]] = (
    "select_moe_comm_for_forward",
    "resolve_moe_comm_chain",
    "set_ascend_forward_context",
    "select_moe_comm_method",
    _A5_SELECTOR_FUNC_NAME,
    "_select_moe_comm_method",
)


def _module_dotted_name(relative_path: str) -> str:
    clean = relative_path.strip().lstrip("/")
    if clean.endswith(".py"):
        clean = clean[:-3]
    if clean.endswith("/__init__"):
        clean = clean[: -len("/__init__")]
    return clean.replace("/", ".")


def _index_class_def(module_path: str, cls_node: ast.ClassDef) -> _HostClassSpec:
    is_enum = any(
        (isinstance(base, ast.Name) and base.id == "Enum")
        or (isinstance(base, ast.Attribute) and base.attr == "Enum")
        for base in cls_node.bases
    )
    enum_members: dict[str, _HostAstEnumValue] = {}
    class_attrs: dict[str, HostAstValue] = {}
    methods: dict[str, _HostAstFunctionRef] = {}
    for stmt in cls_node.body:
        if isinstance(stmt, ast.FunctionDef):
            methods[stmt.name] = _HostAstFunctionRef(module_path, f"{cls_node.name}.{stmt.name}", stmt)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            attr_name = stmt.targets[0].id
            if is_enum:
                ev = _HostAstEnumValue(cls_node.name, attr_name)
                enum_members[attr_name] = ev
                class_attrs[attr_name] = ev
            elif isinstance(stmt.value, ast.Constant) and (
                stmt.value.value is None or isinstance(stmt.value.value, (bool, int, float, str))
            ):
                class_attrs[attr_name] = stmt.value.value
    return _HostClassSpec(module_path, cls_node.name, enum_members, class_attrs, methods)


def _parse_host_modules(artifacts: tuple[HostSourceArtifact, ...]) -> dict[str, _HostModuleSpec]:
    modules: dict[str, _HostModuleSpec] = {}
    for art in artifacts:
        try:
            tree = ast.parse(art.source_bytes.decode("utf-8"))
        except SyntaxError as exc:
            raise _HostAstUnprovableError(f"syntax_error:{art.relative_path}:line_{exc.lineno}") from exc
        dotted = _module_dotted_name(art.relative_path)
        functions: dict[str, _HostAstFunctionRef] = {}
        classes: dict[str, _HostClassSpec] = {}
        assigns: list[tuple[ast.expr, ast.expr]] = []
        imports: list[ast.Import | ast.ImportFrom] = []
        globals_env: dict[str, HostAstValue] = {}
        for stmt in tree.body:
            match stmt:
                case ast.FunctionDef():
                    functions[stmt.name] = _HostAstFunctionRef(art.relative_path, stmt.name, stmt)
                    globals_env[stmt.name] = functions[stmt.name]
                case ast.ClassDef():
                    cls_spec = _index_class_def(art.relative_path, stmt)
                    classes[stmt.name] = cls_spec
                    globals_env[stmt.name] = _HostAstClassRef(art.relative_path, stmt.name)
                case ast.Assign() if len(stmt.targets) == 1:
                    assigns.append((stmt.targets[0], stmt.value))
                case ast.AnnAssign() if stmt.value is not None:
                    assigns.append((stmt.target, stmt.value))
                case ast.Import() | ast.ImportFrom():
                    imports.append(stmt)
                case _:
                    pass
        modules[art.relative_path] = _HostModuleSpec(
            relative_path=art.relative_path,
            dotted_name=dotted,
            globals_env=globals_env,
            functions=functions,
            classes=classes,
            assigns=assigns,
            imports=imports,
        )
    return modules


def _bind_module_imports(modules: dict[str, _HostModuleSpec], seed_moe_enum: bool) -> dict[str, _HostModuleSpec]:
    by_dotted: dict[str, _HostModuleSpec] = {mod.dotted_name: mod for mod in modules.values()}
    for mod in modules.values():
        if seed_moe_enum and "MoECommType" not in mod.globals_env:
            mod.globals_env["MoECommType"] = _HostAstNamespace(
                "MoECommType",
                {
                    "LOCAL": _HostAstEnumValue("MoECommType", "LOCAL"),
                    "ALLGATHER": _HostAstEnumValue("MoECommType", "ALLGATHER"),
                    "MC2": _HostAstEnumValue("MoECommType", "MC2"),
                    "ALLTOALL": _HostAstEnumValue("MoECommType", "ALLTOALL"),
                },
            )
        for imp in mod.imports:
            if isinstance(imp, ast.Import):
                for alias in imp.names:
                    local_name = alias.asname if alias.asname is not None else alias.name.split(".")[0]
                    if alias.name == "math":
                        mod.globals_env[local_name] = _HostAstNamespace(
                            "math",
                            {"ceil": _HostAstBuiltinRef("math.ceil"), "floor": _HostAstBuiltinRef("math.floor")},
                        )
                    elif alias.name in by_dotted:
                        target_mod = by_dotted[alias.name]
                        mod.globals_env[local_name] = _HostAstNamespace(alias.name, target_mod.globals_env)
                    else:
                        mod.globals_env[local_name] = _HostAstUnresolvedSymbol(alias.name)
            elif isinstance(imp, ast.ImportFrom) and imp.module is not None:
                mod_name = imp.module
                for alias in imp.names:
                    local_name = alias.asname if alias.asname is not None else alias.name
                    if mod_name == "math" and alias.name in {"ceil", "floor"}:
                        mod.globals_env[local_name] = _HostAstBuiltinRef(f"math.{alias.name}")
                    elif mod_name == "enum" and alias.name in {"Enum", "auto"}:
                        mod.globals_env[local_name] = _HostAstBuiltinRef(f"enum.{alias.name}")
                    elif mod_name in by_dotted and alias.name in by_dotted[mod_name].globals_env:
                        mod.globals_env[local_name] = by_dotted[mod_name].globals_env[alias.name]
                    else:
                        mod.globals_env[local_name] = _HostAstUnresolvedSymbol(f"{mod_name}.{alias.name}")
    return modules


class _HostAstEvaluator:
    """Deterministic pure-Host Python AST evaluator across a supplied module set."""

    def __init__(self, modules: dict[str, _HostModuleSpec]) -> None:
        self.modules = modules
        self.call_depth = 0
        self.called_modules: set[str] = set()
        self.called_functions: list[str] = []
        self.observed_vars: dict[str, int] = {}
        self.last_capacity_return: int | None = None
        for mod in self.modules.values():
            for target_expr, value_expr in mod.assigns:
                if isinstance(target_expr, ast.Name):
                    mod.globals_env[target_expr.id] = self._eval_expr(value_expr, mod.globals_env)

    def _record_scalar_if_observed(self, name: str, val: HostAstValue) -> None:
        if name in _OBSERVED_AST_SCALAR_VARS and isinstance(val, int) and not isinstance(val, bool):
            self.observed_vars[name] = val

    def _extract_raised_reason(self, exc_node: ast.expr | None, env: dict[str, HostAstValue]) -> str:
        if exc_node is None:
            return "host_ast_reraise"
        if isinstance(exc_node, ast.Call):
            fn_name = ast.unparse(exc_node.func)
            if exc_node.args:
                arg_val = self._eval_expr(exc_node.args[0], env)
                if isinstance(arg_val, str):
                    return arg_val
            return fn_name
        return ast.unparse(exc_node)

    def _bind_call_args(
        self,
        fn_ref: _HostAstFunctionRef,
        pos_args: list[HostAstValue],
        kw_args: dict[str, HostAstValue],
    ) -> dict[str, HostAstValue]:
        mod = self.modules[fn_ref.module_path]
        frame: dict[str, HostAstValue] = dict(mod.globals_env)
        args_spec = fn_ref.node.args
        all_params = list(args_spec.posonlyargs) + list(args_spec.args)
        defaults = args_spec.defaults
        default_start = len(all_params) - len(defaults)
        for idx, arg_node in enumerate(all_params):
            pname = arg_node.arg
            if idx < len(pos_args):
                frame[pname] = pos_args[idx]
            elif pname in kw_args:
                frame[pname] = kw_args[pname]
            elif idx >= default_start:
                frame[pname] = self._eval_expr(defaults[idx - default_start], mod.globals_env)
            else:
                raise _HostAstUnprovableError(f"missing_arg:{fn_ref.qualname}:{pname}")
        for idx, kwonly_node in enumerate(args_spec.kwonlyargs):
            pname = kwonly_node.arg
            if pname in kw_args:
                frame[pname] = kw_args[pname]
            elif idx < len(args_spec.kw_defaults) and args_spec.kw_defaults[idx] is not None:
                kw_def = args_spec.kw_defaults[idx]
                if kw_def is not None:
                    frame[pname] = self._eval_expr(kw_def, mod.globals_env)
            else:
                raise _HostAstUnprovableError(f"missing_kwonly_arg:{fn_ref.qualname}:{pname}")
        return frame

    def call_function(
        self,
        fn_ref: _HostAstFunctionRef,
        pos_args: list[HostAstValue],
        kw_args: dict[str, HostAstValue],
    ) -> HostAstValue:
        if self.call_depth >= _AST_MAX_CALL_DEPTH:
            raise _HostAstUnprovableError(f"max_call_depth_exceeded:{fn_ref.qualname}")
        self.called_modules.add(fn_ref.module_path)
        trace_tag = f"{fn_ref.module_path}:{fn_ref.qualname}"
        if trace_tag not in self.called_functions:
            self.called_functions.append(trace_tag)
        frame = self._bind_call_args(fn_ref, pos_args, kw_args)
        self.call_depth += 1
        try:
            returned, val = self._exec_block(fn_ref.node.body, frame)
        finally:
            self.call_depth -= 1
        result: HostAstValue = val if returned else None
        if fn_ref.node.name in {"set_mc2_tokens_capacity", "compute_mc2_tokens_capacity"} and isinstance(result, int) and not isinstance(result, bool):
            self.last_capacity_return = result
        return result

    def _exec_block(self, stmts: list[ast.stmt], env: dict[str, HostAstValue]) -> tuple[bool, HostAstValue]:
        for stmt in stmts:
            returned, val = self._exec_stmt(stmt, env)
            if returned:
                return True, val
        return False, None

    def _as_int(self, val: HostAstValue) -> int | None:
        match val:
            case bool():
                return None
            case int():
                return val
            case _:
                return None

    def _as_num(self, val: HostAstValue) -> int | float | None:
        match val:
            case bool():
                return None
            case int() | float():
                return val
            case _:
                return None

    def _as_seq(self, val: HostAstValue) -> tuple[HostAstValue, ...] | list[HostAstValue] | None:
        match val:
            case tuple() | list():
                return val
            case _:
                return None

    def _assign_target(self, target: ast.expr, value: HostAstValue, env: dict[str, HostAstValue]) -> None:
        match target:
            case ast.Name():
                env[target.id] = value
                self._record_scalar_if_observed(target.id, value)
                return
            case ast.Attribute():
                owner = self._eval_expr(target.value, env)
                match owner:
                    case _HostAstNamespace():
                        owner.attrs[target.attr] = value
                        self._record_scalar_if_observed(target.attr, value)
                        return
                    case _:
                        raise _HostAstUnprovableError(f"unsupported_attr_assign:{ast.unparse(target)}")
            case ast.Tuple() | ast.List():
                seq = self._as_seq(value)
                if seq is not None and len(target.elts) == len(seq):
                    for sub_target, sub_val in zip(target.elts, seq, strict=True):
                        self._assign_target(sub_target, sub_val, env)
                    return
                raise _HostAstUnprovableError("unsupported_unpack_assign")
            case _:
                raise _HostAstUnprovableError(f"unsupported_assign_target:{type(target).__name__}")

    def _exec_stmt(self, stmt: ast.stmt, env: dict[str, HostAstValue]) -> tuple[bool, HostAstValue]:
        match stmt:
            case ast.Pass():
                return False, None
            case ast.Expr():
                self._eval_expr(stmt.value, env)
                return False, None
            case ast.Return():
                return True, (self._eval_expr(stmt.value, env) if stmt.value is not None else None)
            case ast.Assign():
                val = self._eval_expr(stmt.value, env)
                for tgt in stmt.targets:
                    self._assign_target(tgt, val, env)
                return False, None
            case ast.AnnAssign():
                if stmt.value is not None:
                    self._assign_target(stmt.target, self._eval_expr(stmt.value, env), env)
                return False, None
            case ast.AugAssign():
                cur = self._eval_expr(stmt.target, env)
                rhs = self._eval_expr(stmt.value, env)
                self._assign_target(stmt.target, self._apply_binop(stmt.op, cur, rhs), env)
                return False, None
            case ast.If():
                branch = stmt.body if bool(self._eval_expr(stmt.test, env)) else stmt.orelse
                return self._exec_block(branch, env)
            case ast.For():
                return self._exec_for(stmt, env)
            case ast.Assert():
                if not bool(self._eval_expr(stmt.test, env)):
                    msg = self._eval_expr(stmt.msg, env) if stmt.msg is not None else ast.unparse(stmt.test)
                    raise _HostAstRejectedError(f"host_ast_assert_failed:{msg}")
                return False, None
            case ast.Raise():
                raise _HostAstRejectedError(self._extract_raised_reason(stmt.exc, env))
            case _:
                raise _HostAstUnprovableError(f"unsupported_stmt:{type(stmt).__name__}")

    def _exec_for(self, stmt: ast.For, env: dict[str, HostAstValue]) -> tuple[bool, HostAstValue]:
        seq = self._as_seq(self._eval_expr(stmt.iter, env))
        if seq is None:
            raise _HostAstUnprovableError("unsupported_for_iter")
        if len(seq) > _AST_MAX_LOOP_ITERS:
            raise _HostAstUnprovableError(f"loop_exceeds_max_iters:{len(seq)}")
        for item in seq:
            self._assign_target(stmt.target, item, env)
            returned, val = self._exec_block(stmt.body, env)
            if returned:
                return True, val
        return self._exec_block(stmt.orelse, env)

    def _eval_expr(self, node: ast.expr, env: dict[str, HostAstValue]) -> HostAstValue:
        match node:
            case ast.Constant():
                match node.value:
                    case None | bool() | int() | float() | str() as scalar:
                        return scalar
                    case _ as other:
                        raise _HostAstUnprovableError(f"unsupported_constant:{type(other).__name__}")
            case ast.Name():
                if node.id in env:
                    bound = env[node.id]
                    match bound:
                        case _HostAstUnresolvedSymbol():
                            raise _HostAstUnprovableError(f"unresolved_external_symbol:{bound.qualname}")
                        case _:
                            return bound
                if node.id in _PURE_STDLIB_BUILTINS:
                    return _HostAstBuiltinRef(node.id)
                raise _HostAstUnprovableError(f"unknown_symbol:{node.id}")
            case ast.Attribute():
                return self._eval_attribute(node, env)
            case ast.Tuple() | ast.Set():
                return tuple(self._eval_expr(elt, env) for elt in node.elts)
            case ast.List():
                return [self._eval_expr(elt, env) for elt in node.elts]
            case ast.Dict():
                return self._eval_dict(node, env)
            case ast.Subscript():
                return self._eval_subscript(node, env)
            case ast.UnaryOp():
                return self._eval_unary(node, env)
            case ast.BinOp():
                return self._apply_binop(node.op, self._eval_expr(node.left, env), self._eval_expr(node.right, env))
            case ast.BoolOp():
                return self._eval_boolop(node, env)
            case ast.Compare():
                return self._eval_compare(node, env)
            case ast.IfExp():
                return self._eval_expr(node.body, env) if bool(self._eval_expr(node.test, env)) else self._eval_expr(node.orelse, env)
            case ast.ListComp() | ast.GeneratorExp():
                return self._eval_comprehension(node, env)
            case ast.Call():
                return self._eval_call(node, env)
            case _:
                raise _HostAstUnprovableError(f"unsupported_expr:{type(node).__name__}")

    def _eval_dict(self, node: ast.Dict, env: dict[str, HostAstValue]) -> _HostAstRecord:
        result: dict[str, HostAstValue] = {}
        for k_node, v_node in zip(node.keys, node.values, strict=True):
            if k_node is None:
                raise _HostAstUnprovableError("dict_unpack_unsupported")
            k_val = self._eval_expr(k_node, env)
            match k_val:
                case str():
                    result[k_val] = self._eval_expr(v_node, env)
                case _:
                    raise _HostAstUnprovableError("non_str_dict_key_unsupported")
        return _HostAstRecord(MappingProxyType(result))

    def _eval_subscript(self, node: ast.Subscript, env: dict[str, HostAstValue]) -> HostAstValue:
        container = self._eval_expr(node.value, env)
        key = self._eval_expr(node.slice, env)
        match container:
            case tuple() | list():
                idx = self._as_int(key)
                if idx is not None:
                    return container[idx]
            case _HostAstRecord(fields=fields) if isinstance(key, str) and key in fields:
                return fields[key]
            case _:
                pass
        raise _HostAstUnprovableError(f"unsupported_subscript:{type(container).__name__}")

    def _eval_attribute(self, node: ast.Attribute, env: dict[str, HostAstValue]) -> HostAstValue:
        owner = self._eval_expr(node.value, env)
        match owner:
            case _HostAstUnresolvedSymbol():
                raise _HostAstUnprovableError(f"unresolved_external_symbol:{owner.qualname}.{node.attr}")
            case _HostAstEnumValue():
                if node.attr == "value":
                    return owner.member_name.lower()
                if node.attr == "name":
                    return owner.member_name
            case _HostAstClassRef():
                cls_spec = self.modules[owner.module_path].classes[owner.class_name]
                if node.attr in cls_spec.enum_members:
                    return cls_spec.enum_members[node.attr]
                if node.attr in cls_spec.class_attrs:
                    return cls_spec.class_attrs[node.attr]
                if node.attr in cls_spec.methods:
                    return cls_spec.methods[node.attr]
            case _HostAstNamespace():
                if node.attr in owner.attrs:
                    return owner.attrs[node.attr]
                if owner.class_ref is not None:
                    cls_spec = self.modules[owner.class_ref.module_path].classes[owner.class_ref.class_name]
                    if node.attr in cls_spec.methods:
                        return _HostAstBoundMethod(owner, cls_spec.methods[node.attr])
                    if node.attr in cls_spec.class_attrs:
                        return cls_spec.class_attrs[node.attr]
            case str() if node.attr in {"lower", "upper", "strip"}:
                return _HostAstBuiltinRef(f"str.{node.attr}:{owner}")
            case _:
                pass
        raise _HostAstUnprovableError(f"unknown_attribute:{ast.unparse(node)}")

    def _eval_unary(self, node: ast.UnaryOp, env: dict[str, HostAstValue]) -> HostAstValue:
        operand = self._eval_expr(node.operand, env)
        match node.op:
            case ast.Not():
                return not bool(operand)
            case ast.USub():
                num = self._as_num(operand)
                if num is not None:
                    return -num
            case ast.UAdd():
                num = self._as_num(operand)
                if num is not None:
                    return num
            case _:
                pass
        raise _HostAstUnprovableError(f"unsupported_unary:{type(node.op).__name__}")

    def _apply_binop(self, op: ast.operator, left: HostAstValue, right: HostAstValue) -> HostAstValue:
        match (op, left, right):
            case (ast.Add(), str(), str()):
                return left + right
            case _:
                pass
        lhs = self._as_num(left)
        rhs = self._as_num(right)
        if lhs is None or rhs is None:
            raise _HostAstUnprovableError(f"unsupported_binop_types:{type(op).__name__}")
        match op:
            case ast.Add():
                return lhs + rhs
            case ast.Sub():
                return lhs - rhs
            case ast.Mult():
                return lhs * rhs
            case ast.Div():
                if rhs == 0:
                    raise _HostAstRejectedError("host_ast_zero_division")
                return lhs / rhs
            case ast.FloorDiv():
                li, ri = self._as_int(lhs), self._as_int(rhs)
                if li is None or ri is None:
                    raise _HostAstUnprovableError("unsupported_floordiv_types")
                if ri == 0:
                    raise _HostAstRejectedError("host_ast_zero_floordiv")
                return li // ri
            case ast.Mod():
                li, ri = self._as_int(lhs), self._as_int(rhs)
                if li is None or ri is None:
                    raise _HostAstUnprovableError("unsupported_mod_types")
                if ri == 0:
                    raise _HostAstRejectedError("host_ast_zero_mod")
                return li % ri
            case _:
                raise _HostAstUnprovableError(f"unsupported_binop:{type(op).__name__}")

    def _eval_boolop(self, node: ast.BoolOp, env: dict[str, HostAstValue]) -> HostAstValue:
        last_val: HostAstValue = None
        match node.op:
            case ast.And():
                for val_node in node.values:
                    last_val = self._eval_expr(val_node, env)
                    if not bool(last_val):
                        return last_val
                return last_val
            case _:
                for val_node in node.values:
                    last_val = self._eval_expr(val_node, env)
                    if bool(last_val):
                        return last_val
                return last_val

    def _compare_pair(self, op: ast.cmpop, left: HostAstValue, right: HostAstValue) -> bool:
        match op:
            case ast.Is():
                return left is right
            case ast.IsNot():
                return left is not right
            case ast.Eq():
                return left == right
            case ast.NotEq():
                return left != right
            case ast.In() | ast.NotIn():
                match right:
                    case tuple() | list():
                        hit = left in right
                    case _HostAstRecord(fields=fields):
                        hit = left in fields
                    case str():
                        match left:
                            case str():
                                hit = left in right
                            case _:
                                raise _HostAstUnprovableError("unsupported_str_membership_lhs")
                    case _:
                        raise _HostAstUnprovableError("unsupported_membership_rhs")
                return hit if type(op) is ast.In else (not hit)
            case _:
                pass
        lhs = self._as_num(left)
        rhs = self._as_num(right)
        if lhs is None or rhs is None:
            raise _HostAstUnprovableError(f"unsupported_ordering:{type(op).__name__}")
        match op:
            case ast.Lt():
                return lhs < rhs
            case ast.LtE():
                return lhs <= rhs
            case ast.Gt():
                return lhs > rhs
            case ast.GtE():
                return lhs >= rhs
            case _:
                raise _HostAstUnprovableError(f"unsupported_cmp:{type(op).__name__}")

    def _eval_compare(self, node: ast.Compare, env: dict[str, HostAstValue]) -> bool:
        left = self._eval_expr(node.left, env)
        for op, comp_node in zip(node.ops, node.comparators, strict=True):
            right = self._eval_expr(comp_node, env)
            if not self._compare_pair(op, left, right):
                return False
            left = right
        return True

    def _eval_comprehension(self, node: ast.ListComp | ast.GeneratorExp, env: dict[str, HostAstValue]) -> list[HostAstValue]:
        if len(node.generators) != 1 or node.generators[0].is_async:
            raise _HostAstUnprovableError("multi_generator_comprehension_unsupported")
        gen = node.generators[0]
        seq = self._as_seq(self._eval_expr(gen.iter, env))
        if seq is None:
            raise _HostAstUnprovableError("comprehension_non_sequence_iter")
        if len(seq) > _AST_MAX_LOOP_ITERS:
            raise _HostAstUnprovableError("comprehension_exceeds_max_iters")
        out: list[HostAstValue] = []
        sub_env = dict(env)
        for item in seq:
            self._assign_target(gen.target, item, sub_env)
            if all(bool(self._eval_expr(cond, sub_env)) for cond in gen.ifs):
                out.append(self._eval_expr(node.elt, sub_env))
        return out

    def _eval_call(self, node: ast.Call, env: dict[str, HostAstValue]) -> HostAstValue:
        if any(type(arg) is ast.Starred for arg in node.args) or any(kw.arg is None for kw in node.keywords):
            raise _HostAstUnprovableError("starred_call_unsupported")
        callee = self._eval_expr(node.func, env)
        pos_args = [self._eval_expr(arg, env) for arg in node.args]
        kw_args = {kw.arg: self._eval_expr(kw.value, env) for kw in node.keywords if kw.arg is not None}
        match callee:
            case _HostAstFunctionRef():
                return self.call_function(callee, pos_args, kw_args)
            case _HostAstBoundMethod():
                return self.call_function(callee.fn_ref, [callee.receiver, *pos_args], kw_args)
            case _HostAstClassRef():
                cls_spec = self.modules[callee.module_path].classes[callee.class_name]
                inst = _HostAstNamespace(cls_spec.class_name, dict(cls_spec.class_attrs), class_ref=callee)
                if "__init__" in cls_spec.methods:
                    self.call_function(cls_spec.methods["__init__"], [inst, *pos_args], kw_args)
                return inst
            case _HostAstBuiltinRef():
                return self._eval_builtin(callee.name, pos_args)
            case _:
                raise _HostAstUnprovableError(f"unprovable_call:{ast.unparse(node.func)}")

    def _eval_builtin(self, name: str, args: list[HostAstValue]) -> HostAstValue:
        if name.startswith("str."):
            method_part, raw_text = name.split(":", 1)
            if method_part == "str.lower":
                return raw_text.lower()
            if method_part == "str.upper":
                return raw_text.upper()
            return raw_text.strip()
        if name in {"max", "min"}:
            return self._eval_minmax(name, args)
        if len(args) == 1:
            arg = args[0]
            match name:
                case "len":
                    match arg:
                        case tuple() | list() | _HostAstRecord() | str():
                            return len(arg)
                        case _:
                            pass
                case "sum":
                    seq = self._as_seq(arg)
                    if seq is not None:
                        return sum(self._extract_nums(seq, "sum"))
                case "all" | "any":
                    seq = self._as_seq(arg)
                    if seq is not None:
                        return all(bool(x) for x in seq) if name == "all" else any(bool(x) for x in seq)
                case "int":
                    match arg:
                        case bool() | int() | float() | str():
                            return int(arg)
                        case _:
                            pass
                case "bool":
                    return bool(arg)
                case "str":
                    return str(arg)
                case "abs":
                    num = self._as_num(arg)
                    if num is not None:
                        return abs(num)
                case "math.ceil" | "math.floor":
                    num = self._as_num(arg)
                    if num is not None:
                        return math.ceil(num) if name == "math.ceil" else math.floor(num)
                case _:
                    pass
        if name == "range" and 1 <= len(args) <= 3:
            int_args: list[int] = []
            for raw_arg in args:
                iv = self._as_int(raw_arg)
                if iv is None:
                    raise _HostAstUnprovableError("range_non_int")
                int_args.append(iv)
            if len(int_args) == 1:
                return list(range(int_args[0]))
            if len(int_args) == 2:
                return list(range(int_args[0], int_args[1]))
            return list(range(int_args[0], int_args[1], int_args[2]))
        raise _HostAstUnprovableError(f"unsupported_builtin:{name}")

    def _extract_nums(self, items: tuple[HostAstValue, ...] | list[HostAstValue], caller: str) -> list[int | float]:
        nums: list[int | float] = []
        for item in items:
            num = self._as_num(item)
            if num is None:
                raise _HostAstUnprovableError(f"{caller}_non_numeric")
            nums.append(num)
        return nums

    def _eval_minmax(self, name: str, args: list[HostAstValue]) -> HostAstValue:
        if len(args) == 1:
            seq = self._as_seq(args[0])
            items: list[HostAstValue] = list(seq) if seq is not None else args
        elif len(args) >= 1:
            items = args
        else:
            raise _HostAstRejectedError(f"host_ast_empty_{name}")
        if not items:
            raise _HostAstRejectedError(f"host_ast_empty_{name}")
        nums = self._extract_nums(items, name)
        return max(nums) if name == "max" else min(nums)


def _build_raw_vllm_config(
    inputs: MoeCommSelectorInputs,
    cap_inputs: Mc2CapacityInputs | None,
) -> _HostAstNamespace:
    c = cap_inputs
    parallel_ns = _HostAstNamespace("ParallelConfig", {
        "world_size_across_dp": inputs.world_size_across_dp, "pipeline_parallel_size": inputs.pipeline_parallel_size,
        "tensor_parallel_size": inputs.tensor_parallel_size, "data_parallel_size": inputs.dp_size,
        "enable_expert_parallel": inputs.enable_expert_parallel, "ep_size": inputs.ep_world_size,
        "moe_comm_mode": inputs.requested_comm_mode, "comm_mode": inputs.requested_comm_mode,
    })
    lora_ns: HostAstValue = _HostAstNamespace("LoraConfig", {"enabled": True}) if inputs.has_lora else None
    model_ns = _HostAstNamespace("ModelConfig", {
        "is_moe": inputs.is_moe, "num_experts_per_tok": inputs.num_experts_per_tok,
        "local_physical_experts": inputs.local_physical_experts,
    })
    add_ns = _HostAstNamespace("AdditionalConfig", {
        "moe_comm_mode": inputs.requested_comm_mode, "enable_mc2": True,
        "combine_quant_mode": inputs.combine_quant_mode, "fused_mc2": inputs.effective_fused_mc2,
    })
    sched_ns = _HostAstNamespace("SchedulerConfig", {
        "max_num_seqs": c.max_num_seqs if c is not None else DEFAULT_MAX_NUM_SEQS,
        "max_num_batched_tokens": c.max_num_batched_tokens if c is not None else DEFAULT_MAX_NUM_BATCHED_TOKENS,
    })
    comp_ns = _HostAstNamespace("CompilationConfig", {
        "cudagraph_capture_sizes": list(c.decode_capture_buckets) if c is not None else [],
        "cudagraph_mode": c.graph_capture_mode if c is not None else "eager",
    })
    spec_ns = _HostAstNamespace("SpeculativeConfig", {"num_speculative_tokens": max(0, c.verify_width - 1) if c is not None else 0})
    return _HostAstNamespace("VllmConfig", {
        "parallel_config": parallel_ns, "lora_config": lora_ns, "model_config": model_ns,
        "additional_config": add_ns, "scheduler_config": sched_ns,
        "compilation_config": comp_ns, "speculative_config": spec_ns,
    })


def _build_entry_raw_arg_map(
    inputs: MoeCommSelectorInputs,
    cap_inputs: Mc2CapacityInputs | None,
) -> tuple[dict[str, HostAstValue], _HostAstNamespace]:
    vllm_cfg = _build_raw_vllm_config(inputs, cap_inputs)
    fwd_ctx = _HostAstNamespace("AscendForwardContext", {"moe_comm_type": None})
    raw_max_tokens = max(inputs.dp_valid_tokens) if inputs.dp_valid_tokens else 0
    c = cap_inputs
    cap_ns = _HostAstNamespace("Mc2CapacityInputs", {
        "max_num_seqs": c.max_num_seqs if c is not None else DEFAULT_MAX_NUM_SEQS,
        "max_num_batched_tokens": c.max_num_batched_tokens if c is not None else DEFAULT_MAX_NUM_BATCHED_TOKENS,
        "verify_width": c.verify_width if c is not None else 1,
        "decode_capture_buckets": list(c.decode_capture_buckets) if c is not None else [],
        "graph_capture_mode": c.graph_capture_mode if c is not None else "eager",
        "prefill_mc2": c.prefill_mc2 if c is not None else False,
        "effective_fused_mc2": c.effective_fused_mc2 if c is not None else inputs.effective_fused_mc2,
        "megamoe_supported": c.megamoe_supported if c is not None else False,
    })
    dp_list: list[HostAstValue] = list(inputs.dp_valid_tokens)
    arg_map: dict[str, HostAstValue] = {
        "vllm_config": vllm_cfg, "dp_valid_tokens": dp_list, "num_tokens_across_dp": dp_list, "dp_tokens": dp_list,
        "num_tokens": raw_max_tokens, "max_tokens": raw_max_tokens, "max_tokens_across_dp": raw_max_tokens,
        "num_experts_per_tok": inputs.num_experts_per_tok, "top_k": inputs.num_experts_per_tok,
        "local_physical_experts": inputs.local_physical_experts, "num_local_experts": inputs.local_physical_experts,
        "mc2_tokens_capacity": inputs.mc2_tokens_capacity, "capacity": inputs.mc2_tokens_capacity,
        "arch_family": inputs.arch_family, "soc_version": inputs.arch_family, "hw_arch": inputs.arch_family,
        "requested_comm_mode": inputs.requested_comm_mode, "comm_mode": inputs.requested_comm_mode,
        "cli_comm_mode": inputs.requested_comm_mode, "has_lora": inputs.has_lora,
        "enable_expert_parallel": inputs.enable_expert_parallel, "is_moe": inputs.is_moe,
        "dp_size": inputs.dp_size, "ep_world_size": inputs.ep_world_size,
        "combine_quant_mode": inputs.combine_quant_mode, "effective_fused_mc2": inputs.effective_fused_mc2,
        "has_shared_expert": inputs.has_shared_expert, "capacity_cfg": cap_ns, "mc2_capacity_inputs": cap_ns,
        "forward_context": fwd_ctx,
    }
    return arg_map, fwd_ctx


def _select_entry_function(
    modules: dict[str, _HostModuleSpec],
    artifacts: tuple[HostSourceArtifact, ...],
    explicit_entry: str | None,
    prefer_leaf_selector: bool = False,
) -> _HostAstFunctionRef:
    primary_art = artifacts[0]
    for art in artifacts:
        if art.entry_function is not None or art.relative_path == ASCEND_FORWARD_CONTEXT_PATH:
            primary_art = art
            break
    mod = modules[primary_art.relative_path]
    target_name = explicit_entry if explicit_entry is not None else primary_art.entry_function
    if target_name is not None:
        if target_name in mod.functions:
            return mod.functions[target_name]
        raise _HostAstUnprovableError(f"entry_function_missing:{primary_art.relative_path}:{target_name}")
    if prefer_leaf_selector and _A5_SELECTOR_FUNC_NAME in mod.functions:
        return mod.functions[_A5_SELECTOR_FUNC_NAME]
    for candidate in _ENTRY_FUNCTION_CANDIDATES:
        if candidate in mod.functions:
            return mod.functions[candidate]
    for fn_name, fn_ref in mod.functions.items():
        if fn_name.startswith(("select_", "_select_", "resolve_")) and "capacity" not in fn_name:
            return fn_ref
    raise _HostAstUnprovableError(f"selector_entrypoint_not_found:{primary_art.relative_path}")


def _map_comm_value(val: HostAstValue) -> MoeCommSelectedType:
    raw: str | None = None
    if isinstance(val, _HostAstEnumValue):
        raw = val.member_name.lower()
    elif isinstance(val, str):
        raw = val.strip().lower()
    if raw is not None and raw in _CANONICAL_COMM_NAME_MAP:
        return _CANONICAL_COMM_NAME_MAP[raw]
    raise _HostAstUnprovableError(f"unknown_comm_return_value:{val!r}")


def _extract_host_outcome(
    ret_val: HostAstValue,
    fwd_ctx: _HostAstNamespace,
    evaluator: _HostAstEvaluator,
) -> tuple[MoeCommSelectedType, int | None, int | None, int | None]:
    result_dict: Mapping[str, HostAstValue] | None = None
    match ret_val:
        case _HostAstNamespace(attrs=fields) | _HostAstRecord(fields=fields):
            result_dict = fields
    if result_dict is not None:
        comm_val: HostAstValue = None
        for key in ("comm_type", "moe_comm_type", "comm_method"):
            if key in result_dict:
                comm_val = result_dict[key]
                break
        comm_type = _map_comm_value(comm_val)
    elif ret_val is not None:
        comm_type = _map_comm_value(ret_val)
    elif fwd_ctx.attrs["moe_comm_type"] is not None:
        comm_type = _map_comm_value(fwd_ctx.attrs["moe_comm_type"])
    else:
        raise _HostAstUnprovableError("missing_comm_return_value")

    host_ep = _first_int_from_sources(result_dict, evaluator.observed_vars, ("ep_world_size", "effective_ep_world_size", "effective_ep"))
    host_max_tokens = _first_int_from_sources(result_dict, evaluator.observed_vars, ("max_tokens_across_dp", "max_tokens", "num_tokens"))
    host_cap = _first_int_from_sources(result_dict, evaluator.observed_vars, ("mc2_tokens_capacity",))
    if host_cap is None:
        host_cap = evaluator.last_capacity_return
    return comm_type, host_ep, host_max_tokens, host_cap


def _first_int_from_sources(
    result_dict: Mapping[str, HostAstValue] | None,
    observed: dict[str, int],
    keys: tuple[str, ...],
) -> int | None:
    if result_dict is not None:
        for key in keys:
            if key in result_dict:
                val = result_dict[key]
                if isinstance(val, int) and not isinstance(val, bool):
                    return val
    for key in keys:
        if key in observed:
            return observed[key]
    return None


def _execute_host_chain_ast(
    artifacts: tuple[HostSourceArtifact, ...],
    inputs: MoeCommSelectorInputs,
    cap_inputs: Mc2CapacityInputs | None,
    *,
    explicit_entry: str | None,
    seed_moe_enum: bool,
    prefer_leaf_selector: bool = False,
) -> tuple[MoeCommSelectedType | None, int | None, int | None, int | None, str | None, str | None, tuple[str, ...]]:
    try:
        modules = _bind_module_imports(_parse_host_modules(artifacts), seed_moe_enum=seed_moe_enum)
        entry_fn = _select_entry_function(modules, artifacts, explicit_entry, prefer_leaf_selector=prefer_leaf_selector)
        evaluator = _HostAstEvaluator(modules)
        raw_arg_map, fwd_ctx = _build_entry_raw_arg_map(inputs, cap_inputs)
        pos_args: list[HostAstValue] = []
        for param in list(entry_fn.node.args.posonlyargs) + list(entry_fn.node.args.args):
            if param.arg in raw_arg_map:
                pos_args.append(raw_arg_map[param.arg])
            else:
                raise _HostAstUnprovableError(f"unsupported_entry_param:{entry_fn.qualname}:{param.arg}")
        kw_args: dict[str, HostAstValue] = {}
        for kw_param in entry_fn.node.args.kwonlyargs:
            if kw_param.arg in raw_arg_map:
                kw_args[kw_param.arg] = raw_arg_map[kw_param.arg]
        ret_val = evaluator.call_function(entry_fn, pos_args, kw_args)
        comm_type, host_ep, host_max_tokens, host_cap = _extract_host_outcome(ret_val, fwd_ctx, evaluator)
        return comm_type, host_ep, host_max_tokens, host_cap, None, None, tuple(evaluator.called_functions)
    except _HostAstRejectedError as exc:
        return None, None, None, None, str(exc), None, ()
    except _HostAstUnprovableError as exc:
        return None, None, None, None, None, str(exc), ()


def _hashes_head_match(expected_head: str, observed_head: str) -> bool:
    exp = expected_head.strip().lower()
    obs = observed_head.strip().lower()
    if len(exp) < _COMMIT_PREFIX_MIN_LEN or len(obs) < _COMMIT_PREFIX_MIN_LEN:
        return exp == obs
    return exp.startswith(obs) or obs.startswith(exp)


def _check_manifest_and_blobs(
    *,
    artifacts: tuple[HostSourceArtifact, ...],
    manifest: StackReleaseManifest,
    required_chain_paths: tuple[str, ...],
    observed_head_commit: str | None,
    observed_upstream_version: str | None,
    observed_blob_anchors: tuple[SourceBlobAnchor, ...],
    verify_manifest_anchors: bool,
    arch_family: ArchFamilyId,
) -> tuple[tuple[SourceBlobAnchor, ...], list[CapabilityGap]]:
    recorded_anchors: list[SourceBlobAnchor] = []
    supplied_paths: dict[str, tuple[HostSourceArtifact, str]] = {}
    for art in artifacts:
        actual_blob = compute_git_blob_sha1(art.source_bytes)
        if art.expected_blob_sha1 is not None and actual_blob != art.expected_blob_sha1:
            raise ModelingError(
                f"moe_comm_host_source_blob_mismatch:{art.relative_path}:{actual_blob}!={art.expected_blob_sha1}"
            )
        recorded_anchors.append(SourceBlobAnchor(art.relative_path, actual_blob, art.role))
        supplied_paths[art.relative_path] = (art, actual_blob)

    gaps: list[CapabilityGap] = []
    if observed_head_commit is not None and not _hashes_head_match(manifest.head_commit, observed_head_commit):
        gaps.append(
            CapabilityGap(
                gap_id=f"stack_head_divergence:{manifest.release_pin}",
                code="STACK_VERSION_HEAD_DIVERGENCE",
                gap_scope="framework_shipping",
                stack_id=manifest.framework,
                stack_revision=manifest.release_pin,
                feature_or_knob="head_commit",
                reason=(
                    f"Target pin {manifest.release_pin} (head={manifest.head_commit}) diverges from observed "
                    f"stack commit {observed_head_commit}; shared single-file blob does not establish chain parity."
                ),
                hw_arch=arch_family,
                remediation="Align stack pin and collect all chain blob anchors for the target commit.",
            )
        )
    if observed_upstream_version is not None and observed_upstream_version != manifest.upstream_version:
        gaps.append(
            CapabilityGap(
                gap_id=f"stack_version_divergence:{manifest.release_pin}",
                code="STACK_VERSION_HEAD_DIVERGENCE",
                gap_scope="framework_shipping",
                stack_id=manifest.framework,
                stack_revision=manifest.release_pin,
                feature_or_knob="upstream_version",
                reason=(
                    f"Target upstream_version={manifest.upstream_version} diverges from observed "
                    f"upstream_version={observed_upstream_version}."
                ),
                hw_arch=arch_family,
                remediation="Verify against a matching stack release manifest.",
            )
        )

    for req_path in required_chain_paths:
        if req_path not in supplied_paths:
            gaps.append(
                CapabilityGap(
                    gap_id=f"missing_chain_file:{req_path}",
                    code="HOST_AST_CHAIN_FILE_MISSING",
                    gap_scope="framework_shipping",
                    stack_id=manifest.framework,
                    stack_revision=manifest.release_pin,
                    feature_or_knob=req_path,
                    reason=f"Required upstream caller-chain file {req_path!r} was not supplied for pure-Host AST verification.",
                    hw_arch=arch_family,
                    remediation="Supply all caller -> communicator -> dispatcher source artifacts.",
                )
            )

    observed_by_path: dict[str, SourceBlobAnchor] = {anc.relative_path: anc for anc in observed_blob_anchors}
    if verify_manifest_anchors or observed_by_path:
        for req_path in required_chain_paths:
            expected_anc = manifest.anchor_for(req_path)
            obs_anc = observed_by_path.get(req_path)
            if expected_anc is None and (verify_manifest_anchors or obs_anc is not None):
                gaps.append(
                    CapabilityGap(
                        gap_id=f"unanchored_manifest_blob:{manifest.release_id}:{req_path}",
                        code="STACK_MANIFEST_CHAIN_UNANCHORED",
                        gap_scope="framework_shipping",
                        stack_id=manifest.framework,
                        stack_revision=manifest.release_pin,
                        feature_or_knob=req_path,
                        reason=(
                            f"Manifest {manifest.release_pin} has no pinned Git blob anchor for {req_path!r}; "
                            f"sharing an earlier file blob does not prove downstream chain equivalence."
                        ),
                        hw_arch=arch_family,
                        remediation="Anchor downstream caller-chain blob hashes in STACK_RELEASE_MANIFESTS.",
                    )
                )
            elif expected_anc is not None and obs_anc is not None and expected_anc.blob_sha1 != obs_anc.blob_sha1:
                gaps.append(
                    CapabilityGap(
                        gap_id=f"blob_anchor_mismatch:{manifest.release_id}:{req_path}",
                        code="HOST_AST_BLOB_ANCHOR_MISMATCH",
                        gap_scope="framework_shipping",
                        stack_id=manifest.framework,
                        stack_revision=manifest.release_pin,
                        feature_or_knob=req_path,
                        reason=f"Expected blob {expected_anc.blob_sha1} != observed {obs_anc.blob_sha1} for {req_path!r}.",
                        hw_arch=arch_family,
                        remediation="Re-verify AST against the updated upstream blob.",
                    )
                )
    return tuple(recorded_anchors), gaps


def verify_moe_comm_chain_against_sources(
    artifacts: tuple[HostSourceArtifact, ...],
    inputs: MoeCommSelectorInputs,
    *,
    stack_pin: str = "v0.34.0rc1@f76408ca",
    framework: StackFrameworkId = "vllm_ascend",
    mc2_capacity_inputs: Mc2CapacityInputs | None = None,
    required_chain_paths: tuple[str, ...] = _REQUIRED_CHAIN_PATHS,
    explicit_entry: str | None = None,
    observed_head_commit: str | None = None,
    observed_upstream_version: str | None = None,
    observed_blob_anchors: tuple[SourceBlobAnchor, ...] = (),
    verify_manifest_anchors: bool = False,
    seed_moe_enum: bool = False,
    prefer_leaf_selector: bool = False,
) -> HostAstVerificationResult:
    """Verify full upstream MoE comm caller chain against pure-Host Python AST and pinned manifests.

    Enforces:
      - Fail-closed blob SHA-1 integrity and non-circular raw-input evaluation across ``A2``/``A3``/``A5``.
      - Full AST statement/call-chain interpretation (DP max, capacity/group-width thresholds, PP interaction, CLI overrides, rejections).
      - Strict distinction between stack release pin, commit HEAD, and per-file Git blob anchors, returning
        structured ``CapabilityGap`` entries instead of false verification when source cannot prove equivalence.
    """
    if not artifacts:
        raise ModelingError("moe_comm_host_chain_empty_artifacts")
    release_id = classify_stack_release(stack_pin)
    manifest = STACK_RELEASE_MANIFESTS[(framework, release_id)]
    recorded_anchors, gaps = _check_manifest_and_blobs(
        artifacts=artifacts,
        manifest=manifest,
        required_chain_paths=required_chain_paths,
        observed_head_commit=observed_head_commit,
        observed_upstream_version=observed_upstream_version,
        observed_blob_anchors=observed_blob_anchors,
        verify_manifest_anchors=verify_manifest_anchors,
        arch_family=inputs.arch_family,
    )
    contract_decision, contract_rejected = _evaluate_moe_comm_contract_outcome(
        inputs, stack_pin=stack_pin, framework=framework,
    )
    (
        host_comm,
        host_ep,
        host_max_tokens,
        host_cap,
        host_rejected,
        unprovable_reason,
        chain_steps,
    ) = _execute_host_chain_ast(
        artifacts,
        inputs,
        mc2_capacity_inputs,
        explicit_entry=explicit_entry,
        seed_moe_enum=seed_moe_enum,
        prefer_leaf_selector=prefer_leaf_selector,
    )

    if unprovable_reason is not None:
        gaps.append(
            CapabilityGap(
                gap_id=f"host_ast_unprovable:{unprovable_reason}",
                code="HOST_AST_CHAIN_UNPROVABLE",
                gap_scope="framework_shipping",
                stack_id=framework,
                stack_revision=manifest.release_pin,
                feature_or_knob="moe_comm_chain_ast",
                reason=f"Pure-Host AST cannot prove upstream MoE communication behavior: {unprovable_reason}",
                hw_arch=inputs.arch_family,
                remediation="Supply missing module definitions or model the unprovable upstream construct.",
            )
        )
        return HostAstVerificationResult(
            "capability_gap", contract_decision, None, None, None, None,
            contract_rejected, None, recorded_anchors, tuple(gaps), chain_steps,
        )

    if contract_rejected is not None and host_rejected is not None:
        return HostAstVerificationResult(
            "capability_gap" if gaps else "verified_rejection", None, None, None, None, None,
            contract_rejected, host_rejected, recorded_anchors, tuple(gaps), chain_steps,
        )

    if (contract_rejected is not None) != (host_rejected is not None):
        raise ModelingError(f"moe_comm_selector_contract_source_mismatch:contract_rejected={contract_rejected}:host_rejected={host_rejected}")
    if contract_decision is None or host_comm is None:
        raise ModelingError("moe_comm_selector_contract_source_mismatch:incomplete_outcome")
    mismatches: list[str] = []
    if host_comm != contract_decision.comm_type:
        mismatches.append(f"comm=({contract_decision.comm_type}!={host_comm})")
    if host_ep is not None and host_ep != contract_decision.effective_ep_world_size:
        mismatches.append(f"ep=({contract_decision.effective_ep_world_size}!={host_ep})")
    if host_max_tokens is not None and host_max_tokens != contract_decision.max_tokens_across_dp:
        mismatches.append(f"max_tokens=({contract_decision.max_tokens_across_dp}!={host_max_tokens})")
    if host_cap is not None and host_cap != contract_decision.mc2_tokens_capacity:
        mismatches.append(f"capacity=({contract_decision.mc2_tokens_capacity}!={host_cap})")
    if mismatches:
        raise ModelingError("moe_comm_selector_contract_source_mismatch:" + ",".join(mismatches))
    return HostAstVerificationResult(
        "capability_gap" if gaps else "verified", contract_decision, host_comm, host_ep, host_max_tokens, host_cap,
        None, None, recorded_anchors, tuple(gaps), chain_steps,
    )


def verify_moe_comm_contract_against_source(
    source_bytes: bytes,
    inputs: MoeCommSelectorInputs,
    *,
    expected_blob: str = ASCEND_FORWARD_CONTEXT_SELECTOR_BLOB,
    stack_pin: str = "v0.34.0rc1@f76408ca",
    framework: StackFrameworkId = "vllm_ascend",
) -> tuple[MoeCommSelectorDecision, MoeCommSelectedType]:
    """Dual-control cross-check: verify offline selector contract against pure-Host AST across A2/A3/A5.

    Evaluates full AST control flow (no ``body[-4:]`` tail assumption, no A5-only gate, no
    circular contract-output injection) and fails closed with ``ModelingError`` on any mismatch.
    """
    artifact = HostSourceArtifact(
        relative_path=ASCEND_FORWARD_CONTEXT_PATH,
        source_bytes=source_bytes,
        expected_blob_sha1=expected_blob,
        role="caller_context",
    )
    result = verify_moe_comm_chain_against_sources(
        (artifact,),
        inputs,
        stack_pin=stack_pin,
        framework=framework,
        required_chain_paths=(ASCEND_FORWARD_CONTEXT_PATH,),
        seed_moe_enum=True,
        prefer_leaf_selector=True,
    )
    if result.status == modes.HostVerification.VERIFIED_REJECTION.value:
        raise ModelingError(f"moe_comm_selector_verified_rejection:{result.contract_rejected_reason}")
    if result.status == modes.HostVerification.CAPABILITY_GAP.value:
        reasons = ";".join(gap.reason for gap in result.capability_gaps)
        raise ModelingError(f"moe_comm_host_ast_unprovable:{reasons}")
    if result.contract_decision is None or result.host_comm_type is None:
        raise ModelingError("moe_comm_selector_contract_source_mismatch:empty_decision")
    return result.contract_decision, result.host_comm_type


__all__ = [
    "ASCEND_FORWARD_CONTEXT_SELECTOR_BLOB", "DEFAULT_MAX_NUM_BATCHED_TOKENS", "DEFAULT_MAX_NUM_SEQS",
    "FUSED_MC2_DISABLED", "FUSED_MC2_DISPATCH_COMBINE", "FUSED_MC2_MEGAMOE", "FUSED_MC2_MEGAMOE_SHARED",
    "HostAstVerificationResult", "HostAstVerificationStatus", "HostSourceArtifact",
    "JointOffloadAndEplbConstraints", "Mc2CapacityInputs", "Mc2CommAlgorithm", "ModelStructuralTraits",
    "MoeCommPredicateBranch", "MoeCommSelectedType", "MoeCommSelectorDecision", "MoeCommSelectorInputs",
    "Qwen4ExpLengthSyncDecision", "QwenSpeculatorClass", "QwenSteadyBranch",
    "SolvedBlockGeometry", "SolvedCapturePlan", "SolvedForceEplbPlan", "SolvedMoeCommPlan",
    "SolvedParallelTopology", "SolvedQuantBinding", "SolvedSpeculationGeometry",
    "classify_structural_family", "compute_git_blob_sha1", "compute_mc2_tokens_capacity", "eligible_qwen4_exp_builders",
    "extract_model_traits", "mega_moe_model_eligible", "resolve_qwen4_exp_length_sync",
    "select_capture_bucket", "select_moe_comm_contract", "solve_block_geometry", "solve_capture_plan",
    "solve_force_eplb_plan", "solve_moe_comm_and_overlap", "solve_parallel_topology",
    "solve_qwen4_exp_length_sync_for_scenario", "solve_quant_binding", "solve_speculation_geometry",
    "uncompressed_index_topk", "validate_mc2_hardware_guards", "validate_mc2_mso_eplb_offload_joint",
    "validate_sparse_kv_offload", "verify_moe_comm_chain_against_sources", "verify_moe_comm_contract_against_source",
]
