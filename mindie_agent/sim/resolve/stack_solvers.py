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

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Final, Literal

from mindie_agent.sim.catalog.checkpoint_reader import _SUPPORTED_HF_QUANT_METHODS
from mindie_agent.sim.catalog.expert_slots import NGP18_REASON, a5_w8a8_dynamic_level3
from mindie_agent.sim.catalog.hf_config import lookup_exact_quant_preset
from mindie_agent.sim.catalog.paired_sfa import minimum_block_size
from mindie_agent.sim.catalog.qwen4_components import is_qwen4_exp_ple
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

from .contracts import (
    ModelStructuralTraits,
    SolvedBlockGeometry,
    SolvedCapturePlan,
    SolvedMoeCommPlan,
    SolvedParallelTopology,
    SolvedQuantBinding,
    SolvedSpeculationGeometry,
    extract_model_traits,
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
    lookup_quant_rule,
)

DEFAULT_MAX_NUM_SEQS: Final[int] = 256
DEFAULT_MAX_NUM_BATCHED_TOKENS: Final[int] = 8192
FUSED_MC2_DISABLED: Final[int] = 0
FUSED_MC2_DISPATCH_COMBINE: Final[int] = 1
FUSED_MC2_MEGAMOE: Final[int] = 2
FUSED_MC2_MEGAMOE_SHARED: Final[int] = 3
_A2_MC2_MIN_EP_WORLD_SIZE: Final[int] = 16
_A2_MC2_MAX_EXPERTS_PER_RANK: Final[int] = 16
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
    return layer.attention == "gqa" and (
        layer.indexer_kind == "qsa"
        or (not layer.indexer_kind and layer.indexer and layer.indexer_type == "full" and not layer.compress_ratio)
    )


def eligible_qwen4_exp_builders(layers: Iterable[LayerPlan]) -> bool:
    """Qualify the modeled QSA + GDN structural layer inventory without inspecting model names."""
    inventory = tuple(layers)
    return any(_is_qsa_layer(layer) for layer in inventory) and all(
        layer.attention == "gdn" or _is_qsa_layer(layer) for layer in inventory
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
    if model.domain == "diffusion":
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
        return "mla_compressed_csa2" if any(p.compress_ratio > 0 or p.indexer_type == "c4" for p in plans) else "mla_dsa"
    if any(p.indexer_kind == "region_csa" or p.indexer_type == "region_csa" for p in plans):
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
        if hardware.strip().lower() == "a5":
            rejected = "P-22:sparse_kv_offload_a2_a3_only"
        elif not uncompressed_index_topk(model):
            rejected = "P-22:sparse_kv_offload_requires_uncompressed_index_topk"
    skip = (
        speculator_class == "AscendMTPSpeculator"
        and pcp == 1
        and dcp == 1
        and not (sparse_kv_offload_enabled or pp_exact_count_override or realtime_multimodal_encoder)
        and eligible_builders
        and init_sync_stream_available
    )
    branch: QwenSteadyBranch = "none"
    if not rejected and speculator_class != "none":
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
        "AscendMTPSpeculator" if method == "mtp"
        else "NgramGPUSpeculator" if method == "ngram"
        else "none" if method in {"", "none"}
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
    if arch_family == "A5":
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

    is_paired_sfa = traits.cache_allocator == "paired_sfa"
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
            phases = ("prefill",) if role == "pd_prefill" else ("decode",) if role == "pd_decode" else ("prefill", "decode")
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
    raw_quant = opt.quant.strip().lower() if is_set(opt.quant) else (model.quantization or "none").strip().lower()
    if raw_quant == "modelopt_mxfp8":
        quant_method = "mxfp8"
        norms.append(NormalizationEntry("opt.quant", raw_quant, quant_method, "Normalized ModelOpt MXFP8 quant recipe alias to mxfp8.", "QUANT_RECIPE_ALIAS", _QUANT_SOURCE_REF))
    elif raw_quant in _SUPPORTED_HF_QUANT_METHODS and raw_quant.endswith("_fp8"):
        is_moe_model = model.num_experts > 0 or any(p.num_experts > 0 for p in model.layer_plans)
        quant_method = "mxfp8_mxfp4" if is_moe_model else "fp8"
        norms.append(NormalizationEntry("opt.quant", raw_quant, quant_method, f"Normalized HF FP8 quant recipe alias {raw_quant!r} to {quant_method}.", "QUANT_RECIPE_ALIAS", _QUANT_SOURCE_REF))
    else:
        quant_method = raw_quant
    if (_requires_a5_isa(quant_method) or quant_method == "mxfp8_mxfp4") and arch_family != "A5":
        raise invalid_value_error("opt.quant", quant_method, reason=f"Quantization format {quant_method!r} requires Ascend A5 (got {arch_family}).", suggested_fix="Use w8a8/bf16 on A2/A3 or target an A5 SKU.", code="SIM_RESOLVE_QUANT_ISA_UNSUPPORTED")
    weight_dtype = model.weight_dtype.strip().lower() if quant_method in {"none", "auto"} else quant_method
    activation_dtype = model.activation_dtype.strip().lower()
    if not activation_dtype:
        raise invalid_value_error("model.activation_dtype", model.activation_dtype, reason="ModelSpec must declare activation_dtype.", suggested_fix="Provide an explicit activation_dtype in the model catalog.", code="SIM_RESOLVE_MODEL_DTYPE_MISSING")
    raw_kv = opt.kv_cache_dtype.strip().lower() if is_set(opt.kv_cache_dtype) else "auto"
    raw_idx = opt.indexer_kv_dtype.strip().lower() if is_set(opt.indexer_kv_dtype) else "auto"
    preset_kv = ""
    preset_idx = ""
    if (
        (raw_kv == "auto" or raw_idx == "auto")
        and is_set(opt.quant)
        and quant_method not in {"", "none", "auto", "ascend", "bf16", "bfloat16", "fp16", "float16"}
    ):
        base_q = model.quant.value if model.quant.present else QuantSpec(name=activation_dtype, native_format=activation_dtype)
        preset_res = lookup_exact_quant_preset(quant_method, base_q)
        if preset_res.found:
            preset_spec = preset_res.value
            if preset_spec.kv_dtype and preset_spec.kv_dtype != preset_spec.native_format:
                preset_kv = preset_spec.kv_dtype.strip().lower()
            if preset_spec.index_dtype and preset_spec.index_dtype != preset_spec.native_format:
                preset_idx = preset_spec.index_dtype.strip().lower()
    kv_dtype = (preset_kv or model.kv_dtype.strip().lower()) if raw_kv == "auto" else raw_kv
    if not kv_dtype:
        raise invalid_value_error("opt.kv_cache_dtype", raw_kv, reason="Neither ModelSpec.kv_dtype nor opt.kv_cache_dtype is declared.", suggested_fix="Provide an explicit kv_cache_dtype.", code="SIM_RESOLVE_KV_DTYPE_MISSING")
    if _requires_a5_isa(kv_dtype) and arch_family != "A5":
        raise invalid_value_error("opt.kv_cache_dtype", kv_dtype, reason=f"KV cache dtype {kv_dtype!r} requires Ascend A5 (got {arch_family}).", suggested_fix="Use bf16/fp16/int8 KV cache on A2/A3 or target an A5 SKU.", code="SIM_RESOLVE_KV_DTYPE_ISA_UNSUPPORTED")
    indexer_dtype = (preset_idx or kv_dtype) if raw_idx == "auto" else raw_idx
    if _requires_a5_isa(indexer_dtype) and arch_family != "A5":
        raise invalid_value_error("opt.indexer_kv_dtype", indexer_dtype, reason=f"Indexer KV dtype {indexer_dtype!r} requires Ascend A5 (got {arch_family}).", suggested_fix="Use int8/bf16 indexer KV dtype on A2/A3 or target an A5 SKU.", code="SIM_RESOLVE_INDEXER_DTYPE_ISA_UNSUPPORTED")

    validate_sparse_kv_offload(model, arch_family, sparse_kv_offload=resolve_or(opt.sparse_kv_offload, False), kv_cache_dtype=kv_dtype)

    q_rule = lookup_quant_rule(weight_dtype)
    weight_nz_mode = 1 if (arch_family in {"A2", "A3"} and q_rule is not None and q_rule.prefers_weight_nz_on_a2_a3) else 0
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
    if proposals > 0 and method == "none":
        raise invalid_value_error("speculation.method", method, reason=f"proposal_tokens={proposals} requires a non-'none' speculative method.", suggested_fix="Set speculation.method (e.g. 'mtp', 'eagle3', 'dflash', 'draft_model').", code="SIM_RESOLVE_SPEC_METHOD_REQUIRED")
    if method != "none" and proposals == 0:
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
        recover_ssm = bool(traits.has_recurrent and method == "mtp" and proposals > 0 and profile.supports_gdn_mtp_recover_ssm)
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
    eager_track = is_set(opt.feature_track) and opt.feature_track == "eager"
    requested_mode: GraphCaptureMode = (
        ("eager" if eager_track else profile.default_graph_capture)
        if opt.graph_capture is UNSET else opt.graph_capture
    )
    if not profile.allows_graph_capture and requested_mode != "eager":
        norms.append(NormalizationEntry("opt.graph_capture", requested_mode, "eager", f"Stack {profile.stack_id!r} forbids graph capture; forced to eager.", "RAW_EAGER_CAPTURE_DISABLED", profile.source_ref))
        capture_mode: GraphCaptureMode = "eager"
    elif is_set(opt.cudagraph_capture_sizes) and not opt.cudagraph_capture_sizes:
        if requested_mode != "eager":
            norms.append(NormalizationEntry("opt.graph_capture", requested_mode, "eager", "Empty opt.cudagraph_capture_sizes=() disables ACLGraph capture (eager mode).", "CAPTURE_EMPTY_SIZES_EAGER", _CAPTURE_SOURCE_REF))
        capture_mode = "eager"
    else:
        capture_mode = requested_mode

    torch_compile = False if (not profile.allows_graph_capture or capture_mode == "eager") else resolve_or(opt.torch_compile, True)
    requested_npugraph_ex = resolve_or(opt.npugraph_ex, False)
    npugraph_ex = requested_npugraph_ex and profile.supports_npugraph_ex and capture_mode != "eager"
    if requested_npugraph_ex and not npugraph_ex:
        norms.append(NormalizationEntry("opt.npugraph_ex", "true", "false", f"Stack {profile.stack_id!r}:{profile.track!r} / capture={capture_mode!r} does not enable npugraph_ex.", "CAPTURE_NPUGRAPH_EX_UNAVAILABLE", profile.source_ref))
    max_seqs = resolve_or(workload.max_num_seqs, DEFAULT_MAX_NUM_SEQS)
    max_batched = resolve_or(workload.max_num_batched_tokens, DEFAULT_MAX_NUM_BATCHED_TOKENS)
    max_decode_slots = max_seqs * verify_width
    explicit_sizes = tuple(sorted(set(opt.cudagraph_capture_sizes))) if is_set(opt.cudagraph_capture_sizes) else ()
    decode_buckets: tuple[int, ...] = ()
    piecewise_buckets: tuple[int, ...] = ()
    if capture_mode in {"full", "full_decode_only", "full_and_piecewise"}:
        if explicit_sizes:
            decode_buckets = explicit_sizes
        else:
            scaled = [tier * verify_width for tier in _BASE_DECODE_BATCH_TIERS if tier <= max_seqs]
            if max_decode_slots not in scaled:
                scaled.append(max_decode_slots)
            decode_buckets = tuple(sorted(set(scaled)))
    if capture_mode in {"piecewise", "full_and_piecewise"}:
        if explicit_sizes and capture_mode == "piecewise":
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
    return SolvedCapturePlan(capture_mode, torch_compile, npugraph_ex, verify_width, decode_buckets, piecewise_buckets), tuple(resolved_list), tuple(norms)


def select_capture_bucket(
    capture: SolvedCapturePlan,
    phase: str,
    active_tokens: int,
) -> tuple[int, int]:
    """Return ``(padded_tokens, capture_bucket)`` for ``phase`` and ``active_tokens``."""
    if capture.capture_mode == "eager":
        return active_tokens, 0
    if phase in {"decode", "verify"}:
        for bucket in capture.decode_capture_buckets:
            if bucket >= active_tokens:
                return bucket, bucket
        if capture.capture_mode == "piecewise":
            for bucket in capture.piecewise_capture_buckets:
                if bucket >= active_tokens:
                    return bucket, bucket
        return active_tokens, 0
    if capture.capture_mode in {"piecewise", "full_and_piecewise"}:
        for bucket in capture.piecewise_capture_buckets:
            if bucket >= active_tokens:
                return bucket, bucket
    elif capture.capture_mode == "full":
        for bucket in capture.decode_capture_buckets:
            if bucket >= active_tokens:
                return bucket, bucket
    return active_tokens, 0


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
    if mode == "off":
        raise ModelingError(
            f"force_eplb_requires_compatible_communicator:{arch_family}:"
            f"tp={parallel.tp}:dp={parallel.dp}:ep={parallel.ep}:dcp={parallel.dcp}"
        )
    requested_comm: MoeCommModeKind = "auto" if opt.moe_comm_mode is UNSET else opt.moe_comm_mode
    if requested_comm == "auto":
        a2_allgather = arch_family == "A2" and (
            parallel.ep < _A2_MC2_MIN_EP_WORLD_SIZE
            or (num_experts > 0 and num_experts // max(1, parallel.ep) > _A2_MC2_MAX_EXPERTS_PER_RANK)
        )
        transport: ForceEplbTransportKind = "allgather" if a2_allgather else "mc2"
    elif requested_comm == "allgather":
        transport = "allgather"
    elif requested_comm == "alltoall":
        transport = "alltoall"
    elif requested_comm == "mc2":
        transport = "mc2"
    else:
        raise ModelingError(f"force_eplb_moe_comm_mode_unsupported:{requested_comm}")

    if transport == "mc2":
        return SolvedForceEplbPlan(
            True, mode, transport, f"ascend_{mode}",
            "arch35_fullmesh" if arch_family == "A5" else "arch22_v2_caller",
            "ascend_mc2_tp_slice" if mode == "mc2_tp" else "",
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
    if arch_family != "A5" and combine_quant_mode != 0:
        raise ModelingError(f"combine_quant_mode_unsupported_arch:{arch_family.lower()}:mode={combine_quant_mode}")
    if (
        arch_family == "A3"
        and mc2_comm_alg == "hierarchy"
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
    if joint.mc2_comm_alg == "fullmesh_v2" and arch_family != "A3":
        raise ModelingError(f"mc2_comm_alg_fullmesh_v2_requires_a3:{arch_family}")
    if joint.mc2_comm_alg == "hierarchy":
        if arch_family == "A5":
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
        if arch_family != "A5":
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
    """Solve coupled stack-arch, MC2, MegaMoe shared-expert fusion, MSO, Force-EPLB, and HCCL."""
    norms: list[NormalizationEntry] = []
    if arch_family not in profile.supported_arch_families:
        raise invalid_value_error("hardware.sku", arch_family, reason=f"Stack {profile.stack_id!r} does not support Ascend arch {arch_family!r}.", suggested_fix=f"Use one of {sorted(profile.supported_arch_families)} or switch env.stack.", code="SIM_RESOLVE_STACK_ARCH_UNSUPPORTED")
    if resolve_or(opt.sparse_kv_offload, False) and (parallel.pcp > 1 or parallel.dcp > 1 or parallel.pp > 1):
        raise ModelingError("P-22:sparse_kv_offload_requires_pcp_dcp_pp_1")

    hccl_mode: HcclExpansionMode = profile.default_hccl_mode(arch_family) if env.hccl_op_expansion_mode is UNSET else env.hccl_op_expansion_mode
    if hccl_mode in _A5_ONLY_HCCL_MODES and arch_family != "A5":
        raise invalid_value_error("env.hccl_op_expansion_mode", hccl_mode, reason=f"HCCL expansion mode {hccl_mode!r} is supported on A5 only (got {arch_family}).", suggested_fix="Use env.hccl_op_expansion_mode='AIV' on A2/A3.", code="SIM_RESOLVE_HCCL_MODE_UNSUPPORTED")

    force_plan = solve_force_eplb_plan(arch_family, traits, parallel, opt, num_experts=num_experts)

    requested_mc2 = resolve_or(opt.fused_mc2, FUSED_MC2_DISABLED)
    eff_quant = (quant_method or (opt.quant if is_set(opt.quant) else "")).strip().lower()
    megamoe_provider_ok = (
        bool(env.installed_providers & {"cann_ops_megamoe", "cann_ops_transformer"})
        if is_set(env.installed_providers)
        else (arch_family in {"A3", "A5"} and profile.allows_optional_fusions)
    )
    effective_mc2 = requested_mc2
    megamoe_shared_fusion = False

    if not profile.allows_optional_fusions:
        if requested_mc2 > FUSED_MC2_DISABLED:
            norms.append(NormalizationEntry("opt.fused_mc2", str(requested_mc2), "0", f"Stack {profile.stack_id!r} disables optional fusions including fused_mc2.", "RAW_EAGER_MC2_DISABLED", profile.source_ref))
        effective_mc2 = FUSED_MC2_DISABLED
    elif (
        requested_mc2 == FUSED_MC2_MEGAMOE_SHARED
        and profile.stack_id != "ideal_target"
        and a5_w8a8_dynamic_level3(arch_family, requested_mc2, eff_quant)
        and not traits.has_gated_shared_expert
    ):
        raise ModelingError(NGP18_REASON)
    elif (
        requested_mc2 == FUSED_MC2_MEGAMOE_SHARED
        and arch_family == "A5"
        and is_set(opt.quant)
        and eff_quant in _A5_BLOCK_FP8_RECIPES
    ):
        norms.append(NormalizationEntry("opt.fused_mc2", "3", "0", f"Ascend A5 block-FP8 ({eff_quant!r}) MegaMoE level-3 downgrades to unfused V3 dispatch/combine.", "MC2_A5_FP8_L3_DOWNGRADE", _MC2_SOURCE_REF))
        effective_mc2 = FUSED_MC2_DISABLED
    elif (
        requested_mc2 == FUSED_MC2_DISABLED
        and force_plan.enabled
        and force_plan.transport == "mc2"
        and opt.fused_mc2 is UNSET
        and not resolve_or(opt.multistream_shared_expert, False)
    ):
        if arch_family in {"A3", "A5"} and traits.is_moe and parallel.ep > 1:
            effective_mc2 = FUSED_MC2_DISPATCH_COMBINE
    elif requested_mc2 > FUSED_MC2_DISABLED and (arch_family not in {"A3", "A5"} or not traits.is_moe or parallel.ep <= 1):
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
        rc1_shared_dp_ok = profile.stack_id == DEFAULT_STACK_ID and profile.track == "rc1" and parallel.shared_expert_dp
        rc1_mx_ok = (
            profile.stack_id == DEFAULT_STACK_ID
            and profile.track == "rc1"
            and arch_family == "A5"
            and is_set(opt.quant)
            and eff_quant in _A5_RC1_MX_MEGAMOE_RECIPES
        )
        a3_l3_ok = (
            arch_family == "A3"
            and eff_quant in _A3_INT_MEGAMOE_L3_RECIPES
            and (profile.supports_megamoe_shared_fusion or rc1_shared_dp_ok)
        )
        a5_l3_ok = (
            arch_family == "A5"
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
            if arch_family not in {"A3", "A5"}:
                reasons.append(f"arch {arch_family} unsupported")
            elif arch_family == "A3" and eff_quant not in _A3_INT_MEGAMOE_L3_RECIPES:
                reasons.append(f"A3 MegaMoe level-3 requires int8/w4a8 quant (got {eff_quant!r})")
            if not (profile.supports_megamoe_shared_fusion or rc1_shared_dp_ok or rc1_mx_ok):
                reasons.append(f"stack track {profile.track!r} lacks MegaMoe shared-expert fusion")
            norms.append(NormalizationEntry("opt.fused_mc2", "3", "2", f"Conditionally downgraded fused_mc2=3 -> 2 (MegaMoe without shared-expert fusion): {'; '.join(reasons)}.", "MC2_SHARED_EXPERT_DOWNGRADE", _MC2_SOURCE_REF))
            effective_mc2 = FUSED_MC2_MEGAMOE

    eager_track = is_set(opt.feature_track) and opt.feature_track == "eager"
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
    elif requested_comm == "auto":
        effective_comm = "mc2" if effective_mc2 > FUSED_MC2_DISABLED else ("alltoall" if traits.is_moe and parallel.ep > 1 else "allgather")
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


__all__ = [
    "DEFAULT_MAX_NUM_BATCHED_TOKENS", "DEFAULT_MAX_NUM_SEQS", "FUSED_MC2_DISABLED",
    "FUSED_MC2_DISPATCH_COMBINE", "FUSED_MC2_MEGAMOE", "FUSED_MC2_MEGAMOE_SHARED",
    "JointOffloadAndEplbConstraints", "Mc2CommAlgorithm", "ModelStructuralTraits",
    "Qwen4ExpLengthSyncDecision", "QwenSpeculatorClass", "QwenSteadyBranch",
    "SolvedBlockGeometry", "SolvedCapturePlan", "SolvedForceEplbPlan", "SolvedMoeCommPlan",
    "SolvedParallelTopology", "SolvedQuantBinding", "SolvedSpeculationGeometry",
    "classify_structural_family", "eligible_qwen4_exp_builders", "extract_model_traits",
    "mega_moe_model_eligible", "resolve_qwen4_exp_length_sync", "select_capture_bucket",
    "solve_block_geometry", "solve_capture_plan", "solve_force_eplb_plan",
    "solve_moe_comm_and_overlap", "solve_parallel_topology", "solve_qwen4_exp_length_sync_for_scenario",
    "solve_quant_binding", "solve_speculation_geometry", "uncompressed_index_topk",
    "validate_mc2_hardware_guards", "validate_mc2_mso_eplb_offload_joint", "validate_sparse_kv_offload",
]
