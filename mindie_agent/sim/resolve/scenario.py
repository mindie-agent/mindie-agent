# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Static deployment scenario resolution (Stage 1 of clean-sheet L2 pipeline).

[Role] Resolve static deployment facts once from ``SimulationSpec``: catalog
  ``ModelSpec``, orthogonal structural traits, Ascend SKU + verified L0
  ``PrimitiveTable`` with dual SHA-256 digests (``table_sha256`` and
  ``effective_table_sha256``), stack profile, solved parallel/block/quant/
  speculation/capture/MoE-comm sub-plans, weight layout, capacity envelope,
  and auditable ``CompositionReceipt``.
[Invariants] Strictly static and reusable across arbitrary dynamic
  ``resolve_step(scenario, request)`` calls (varying batch sizes, context
  lengths, and phases). Never imports legacy ``stacks/``, ``compose/``,
  ``public/``, ``prediction/``, or deleted ``schema/{case,scenario,stack}``.
[Timeouts & Locks] Bounded local catalog/primitive JSON loads via cached L1
  loaders; no device probes or locks.
[Side-Effect Policy] Read-only over bundled catalog and primitive tables.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Final

from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.backends import ascend_profiles, resolve_ascend_sku
from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
    read_local_checkpoint_quant,
)
from mindie_agent.sim.catalog.config import _with_language_model_scope
from mindie_agent.sim.catalog.expert_slots import (
    SP_MOE_PIPELINE_REASON,
    flashcomm1_pipeline_supported,
)
from mindie_agent.sim.catalog.loading import (
    ModelCatalogMiss,
    has_builtin_model,
    load_model,
    normalize_model,
)
from mindie_agent.sim.catalog.model_validation import (
    canonical_quant_preset_key,
    stage_e_quant_class,
    validate_plane1_executable_model,
)
from mindie_agent.sim.catalog.npu_checkpoints import lookup_eco_tech_repo, normalize_model_key
from mindie_agent.sim.catalog.quant import lookup_quant_recipe
from mindie_agent.sim.catalog.qwen4_components import is_qwen4_exp_ple
from mindie_agent.sim.catalog.specs import build_model_spec
from mindie_agent.sim.catalog.weights import stage_weight_bytes
from mindie_agent.sim.ir.bindings import DTypeCode, canonical_sha256
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.primitives import PrimitiveTable, load_primitives
from mindie_agent.sim.schema.checkpoint import _ABS_HOME_PREFIX_RE
from mindie_agent.sim.schema.common import ModelingError, UnsupportedDcpError
from mindie_agent.sim.schema.json_wire import decode_json_object, encode_json
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import (
    MX_SCALE_GROUP_SIZE,
    EngramStorageMode,
    LayerPlan,
    LayerSequence,
    QuantSpec,
)
from mindie_agent.sim.spec.diagnostics import invalid_value_error
from mindie_agent.sim.spec.overrides import UNSET, Maybe, is_set, resolve_or
from mindie_agent.sim.spec.receipt import (
    CalibrationBadge,
    CalibrationStatus,
    CompositionReceipt,
    FieldSourceKind,
    NormalizationEntry,
    ResolvedFieldEntry,
)
from mindie_agent.sim.spec.types import (
    AdmissionTier,
    ExpertOverrides,
    OptimizationSpec,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)

from . import modes
from .contracts import (
    _QUANT_PROTOCOL_SPECS,
    AscendProfileFields,
    QuantRequest,
    QuantRequestKind,
    SolvedDiffusionPlan,
    SolvedServingPolicy,
    has_checkpoint_quantization,
    layer_owns_token_kv,
    refine_quant_binding,
    solve_diffusion_plan,
    solve_serving_policy,
)
from .quantization import resolve_checkpoint_model
from .stack_rules import (
    DEFAULT_STACK_ID,
    DEFAULT_STACK_PIN,
    ArchFamilyId,
    StackPolicyBundle,
    StackProfileRule,
    TraitImplementationRule,
    lookup_trait_rules,
    resolve_stack_policy_bundle,
    resolve_stack_profile,
)
from .stack_rules_matrix import ApplicabilityDomain, StackDomainId
from .stack_solvers import (
    DEFAULT_MAX_NUM_BATCHED_TOKENS,
    DEFAULT_MAX_NUM_SEQS,
    FUSED_MC2_DISABLED,
    FUSED_MC2_MEGAMOE,
    ModelStructuralTraits,
    SolvedBlockGeometry,
    SolvedCapturePlan,
    SolvedMoeCommPlan,
    SolvedParallelTopology,
    SolvedQuantBinding,
    SolvedSpeculationGeometry,
    eligible_qwen4_exp_builders,
    extract_model_traits,
    solve_block_geometry,
    solve_capture_plan,
    solve_moe_comm_and_overlap,
    solve_parallel_topology,
    solve_quant_binding,
    solve_speculation_geometry,
)

DEFAULT_GPU_MEMORY_UTILIZATION: float = 0.90
DEFAULT_FALLBACK_MAX_MODEL_LEN: int = 32768
_GATED_MLP_PROJECTION_COUNT: int = 3
_K_AND_V_PLANES: int = 2
_FP32_BYTES: int = 4
_BF16_BYTES: int = 2
_DEFAULT_RANKS_PER_NODE_A2: int = 8
_DEFAULT_RANKS_PER_NODE_A3: int = 16
_DEFAULT_RANKS_PER_NODE_A5: int = 8
_RECURRENT_KINDS: frozenset[str] = frozenset({"gdn", "kda", "mamba"})
_LOW_PIECEWISE_TOKEN_TIERS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
_KDA_DSPARK_ALLOWED_PD_CONNECTORS: frozenset[str] = frozenset({
    "MooncakeConnectorV2",
    "MooncakePullConnector",
})
_GDN_RECOVERSSM_ALLOWED_PD_CONNECTORS: frozenset[str] = _KDA_DSPARK_ALLOWED_PD_CONNECTORS | frozenset({
    "MooncakeConnector",
    "MooncakeConnectorV1",
})
_BODY_SCOPED_TP_KEYS: frozenset[str] = frozenset({
    "o_proj_tp", "oproj_tp", "oproj_tensor_parallel_size", "o_proj", "attention_output",
    "mlp_tp", "mlp_tensor_parallel_size", "mlp", "dense_mlp", "ffn",
    "shared_expert_tp", "shared_expert_tensor_parallel_size", "shared_expert",
    "g_proj_tp", "gproj_tp", "gproj_tensor_parallel_size",
})
_SHARED_SWIGLU_ALIGNMENT: int = 64
_RC1_ALIGNMENT_PIN: str = "v0.34.0rc1"
# Stock RC1/Nightly vLLM ModelConfig registries reject QSA-indexed GBSA checkpoints that ship a
# dedicated release pin (``StackReleasePin`` value ``<model_key>@<sha>``); they require that pin.
_STOCK_QSA_UNSUPPORTED_PINS: frozenset[str] = frozenset({
    StackReleasePin.ASCEND_V0340RC1.value, StackReleasePin.ASCEND_NIGHTLY.value,
})
_DEDICATED_CHECKPOINT_PINS: dict[str, StackReleasePin] = {pin.value.split("@", 1)[0]: pin for pin in StackReleasePin}


@dataclass(frozen=True, slots=True)
class HardwarePrimitivesBinding:
    """Resolved Ascend hardware SKU and verified L0 ``PrimitiveTable`` binding."""

    sku: str
    arch_family: ArchFamilyId
    num_devices: int
    ranks_per_node: int
    hbm_bytes_per_device: int
    l2_bytes_per_device: int
    aic_count: int
    aiv_count: int
    primitive_table: PrimitiveTable
    table_sha256: str
    effective_table_sha256: str
    calibration_status: CalibrationStatus


@dataclass(frozen=True, slots=True)
class WeightLayoutSummary:
    """Static sharded weight footprint across pipeline stages and draft models."""

    total_body_params: int
    per_rank_weight_bytes: int
    per_stage_weight_bytes: tuple[int, ...]
    max_stage_weight_bytes: int
    draft_weight_bytes: int
    weight_dtype: str
    engram_cpu_offload: bool


@dataclass(frozen=True, slots=True)
class CapacityEnvelope:
    """Static scheduler capacities and per-token/per-sequence state footprints."""

    max_model_len: int
    max_num_seqs: int
    max_num_batched_tokens: int
    allocator_block_size: int
    kernel_block_size: int
    kv_bytes_per_token_per_rank: int
    recurrent_state_bytes_per_seq_per_rank: int
    gpu_memory_utilization: float


@dataclass(frozen=True, slots=True)
class ResolvedScenario:
    """Immutable static deployment facts reusable across arbitrary batch/ctx steps."""

    spec: SimulationSpec
    model_spec: ModelSpec
    model_traits: ModelStructuralTraits
    hardware: HardwarePrimitivesBinding
    table_sha256: str
    effective_table_sha256: str
    stack_profile: StackProfileRule
    parallel: SolvedParallelTopology
    block_geometry: SolvedBlockGeometry
    quant: SolvedQuantBinding
    speculation: SolvedSpeculationGeometry
    capture: SolvedCapturePlan
    moe_comm: SolvedMoeCommPlan
    weight_layout: WeightLayoutSummary
    capacity: CapacityEnvelope
    active_rules: tuple[TraitImplementationRule, ...]
    spec_digest: str
    resolved_digest: str
    receipt: CompositionReceipt
    admission_tier: AdmissionTier
    serving: SolvedServingPolicy = field(default_factory=SolvedServingPolicy)
    diffusion: SolvedDiffusionPlan = field(default_factory=SolvedDiffusionPlan)

    @property
    def stack_policy_bundle(self) -> StackPolicyBundle:
        """Return the versioned ``StackPolicyBundle`` for this resolved scenario."""
        domain: StackDomainId = (
            "diffusion"
            if self.model_traits.is_diffusion
            else ("vlm" if self.model_traits.has_vision else "llm")
        )
        release = _stack_pin_for_model(self.spec, self.model_spec)
        return resolve_stack_policy_bundle(
            self.stack_profile.stack_id,
            release,
            ApplicabilityDomain(workload_domain=domain, arch_family=self.hardware.arch_family),
        )


def _stack_pin_for_model(spec: SimulationSpec, model: ModelSpec) -> str:
    """Use the manifest's dedicated release only when the caller left the pin open."""
    if is_set(spec.env.stack_pin):
        return spec.env.stack_pin
    pin = _DEDICATED_CHECKPOINT_PINS.get(normalize_model_key(model.name))
    if pin is not None and eligible_qwen4_exp_builders(model.layer_plans):
        return pin.value
    return DEFAULT_STACK_PIN


def _default_ranks_per_node(arch: ArchFamilyId) -> int:
    if arch == modes.AscendFamily.A3:
        return _DEFAULT_RANKS_PER_NODE_A3
    return _DEFAULT_RANKS_PER_NODE_A5 if arch == modes.AscendFamily.A5 else _DEFAULT_RANKS_PER_NODE_A2


def _resolve_hardware_binding(spec: SimulationSpec, resolved: list[ResolvedFieldEntry]) -> HardwarePrimitivesBinding:
    try:
        canonical_sku, _alias_note = resolve_ascend_sku(spec.hardware.sku)
    except ModelingError as exc:
        raise invalid_value_error(
            "hardware.sku", spec.hardware.sku, reason=str(exc),
            suggested_fix="Provide a registered Ascend SKU (e.g. Ascend910_9362, Ascend950DT_9582, Ascend910B4).",
            code="SIM_RESOLVE_UNKNOWN_SKU",
        ) from exc

    profiles = ascend_profiles()
    profile = profiles.get(canonical_sku)
    derived_entry = DERIVED_ASCEND_SKUS.get(canonical_sku) if profile is None else None
    table_sku = canonical_sku
    if profile is None and derived_entry is not None:
        table_sku = derived_entry["base"]
        profile = profiles.get(table_sku)
    if profile is None:
        raise invalid_value_error(
            "hardware.sku", canonical_sku, reason=f"No Ascend hardware profile registered for {canonical_sku!r}.",
            suggested_fix="Use a registered Ascend SKU from bundled hardware profiles.", code="SIM_RESOLVE_PROFILE_MISSING",
        )
    fields = AscendProfileFields.decode(profile, canonical_sku)
    arch_family: ArchFamilyId = fields.architecture.value

    try:
        table = load_primitives(table_sku)
    except ModelingError as exc:
        raise invalid_value_error(
            "hardware.sku", canonical_sku, reason=f"Failed to load verified L0 primitive table: {exc}",
            suggested_fix="Verify bundled primitive tables in mindie_agent/sim/_data/primitives/.",
            code="SIM_RESOLVE_PRIMITIVE_TABLE_FAILED",
        ) from exc

    fp = table.provenance.silicon_fingerprint
    if derived_entry is not None:
        hbm_bytes = derived_entry["memory_bytes"]
        aic_count = derived_entry["aic_count"]
        aiv_count = (fp.aiv_count * aic_count) // max(1, fp.aic_count)
    else:
        hbm_bytes = fields.memory_bytes.value_or(fp.hbm_gib * (1024 ** 3))
        aic_count, aiv_count = fp.aic_count, fp.aiv_count
    ranks_per_node = spec.hardware.ranks_per_node if is_set(spec.hardware.ranks_per_node) else _default_ranks_per_node(arch_family)

    total_prims = len(table.primitives)
    cal_prims = sum(1 for cell in table.primitives.values() if cell.status == modes.CellStatus.CALIBRATED.value)
    if not table.provenance.calibrated:
        badge: CalibrationBadge = "uncalibrated"
    elif table.sku != canonical_sku:
        badge = "transferred"
    else:
        badge = "calibrated" if cal_prims == total_prims else "partially_calibrated"

    cal_status = CalibrationStatus(
        sku=canonical_sku, badge=badge, calibrated=table.provenance.calibrated,
        calibrated_primitives=cal_prims, total_primitives=total_prims,
        cann_version=table.cann_version, capture_uri=table.provenance.capture_uri, warnings=table.warnings,
    )
    table_sha, eff_table_sha = table.envelope_sha256, table.canonical_envelope_sha256()

    resolved.append(ResolvedFieldEntry("hardware.sku", canonical_sku, "hardware_profile", raw_value=spec.hardware.sku))
    resolved.append(ResolvedFieldEntry("hardware.arch_family", arch_family, "hardware_profile"))
    resolved.append(ResolvedFieldEntry("hardware.ranks_per_node", str(ranks_per_node), "explicit_caller" if is_set(spec.hardware.ranks_per_node) else "hardware_profile"))
    return HardwarePrimitivesBinding(
        sku=canonical_sku, arch_family=arch_family, num_devices=spec.hardware.num_devices,
        ranks_per_node=ranks_per_node, hbm_bytes_per_device=hbm_bytes, l2_bytes_per_device=fp.l2_bytes,
        aic_count=aic_count, aiv_count=aiv_count, primitive_table=table,
        table_sha256=table_sha, effective_table_sha256=eff_table_sha, calibration_status=cal_status,
    )


def _resize_layer_plans(plans: LayerSequence[LayerPlan], depth: int) -> LayerSequence[LayerPlan]:
    """Give every repeated body its own native IDs and keep sharing within that body."""
    period = len(plans)
    native_stride = max(max(plan.native_layer_id, plan.index) for plan in plans) + 1

    def project(index: int) -> LayerPlan:
        cycle, position = divmod(index, period)
        template = plans[position]
        offset = cycle * period

        def owner(layer: int) -> int:
            if layer < 0:
                return layer
            return offset + layer if offset + layer < depth else index

        native = template.native_layer_id
        if native >= 0:
            native += cycle * native_stride
        elif cycle:
            native = cycle * native_stride + position
        return replace(
            template, index=index, native_layer_id=native,
            kv_owner_layer_id=owner(template.kv_owner_layer_id),
            index_k_owner_layer_id=index if template.owns_index_k else owner(template.index_k_owner_layer_id),
            topk_owner_layer_id=owner(template.topk_owner_layer_id),
            candidate_source_layer_id=owner(template.candidate_source_layer_id),
            index_source_layer_id=owner(template.index_source_layer_id),
        )

    return LayerSequence.from_layers(project(index) for index in range(depth))


def _apply_expert_model_overrides(
    model: ModelSpec,
    expert: ExpertOverrides,
    norms: list[NormalizationEntry],
) -> ModelSpec:
    updated = model
    if is_set(expert.layers) and expert.layers != updated.layers:
        base_plans = updated.layer_plans
        if not base_plans:
            raise invalid_value_error(
                "expert.layers",
                expert.layers,
                reason="Cannot override layers on a model with empty layer_plans.",
                suggested_fix="Use a model with non-empty layer_plans or remove expert.layers.",
                code="SIM_RESOLVE_EXPERT_OVERRIDE_UNSUPPORTED",
            )
        new_plans = _resize_layer_plans(base_plans, expert.layers)
        norms.append(
            NormalizationEntry(
                field_path="expert.layers",
                requested_value=str(expert.layers),
                effective_value=str(expert.layers),
                reason=f"Mutated model layer count from {updated.layers} to {expert.layers} via expert override.",
                rule_id="EXPERT_LAYER_OVERRIDE",
            )
        )
        updated = replace(updated, layers=expert.layers, body_layers=expert.layers, layer_plans=new_plans)

    has_moe = updated.num_experts > 0 or any(plan.ffn == modes.Ffn.MOE or plan.num_experts > 0 for plan in updated.layer_plans)
    if not has_moe:
        if expert.promote_dense_to_moe is True:
            if not is_set(expert.n_routed_experts) or not is_set(expert.num_experts_per_tok):
                raise invalid_value_error(
                    "expert.promote_dense_to_moe",
                    True,
                    reason="Promoting a dense model to MoE requires both expert.n_routed_experts and expert.num_experts_per_tok.",
                    suggested_fix="Provide both expert.n_routed_experts and expert.num_experts_per_tok.",
                    code="SIM_RESOLVE_EXPERT_OVERRIDE_UNSUPPORTED",
                )
            new_exp = expert.n_routed_experts
            new_topk = expert.num_experts_per_tok
            if new_topk > new_exp:
                raise invalid_value_error(
                    "expert.num_experts_per_tok",
                    new_topk,
                    reason=f"num_experts_per_tok ({new_topk}) cannot exceed n_routed_experts ({new_exp}).",
                    suggested_fix="Set expert.num_experts_per_tok <= expert.n_routed_experts.",
                    code="SIM_RESOLVE_EXPERT_OVERRIDE_INVALID",
                )
            moe_plans = LayerSequence.from_layers(
                replace(
                    plan,
                    ffn="moe",
                    num_experts=new_exp,
                    top_k=new_topk,
                    moe_intermediate_size=(
                        plan.moe_intermediate_size
                        if plan.moe_intermediate_size > 0
                        else (updated.moe_intermediate_size if updated.moe_intermediate_size > 0 else plan.intermediate_size)
                    ),
                    intermediate_size=0,
                )
                for plan in updated.layer_plans
            )
            eff_moe_inter = (
                updated.moe_intermediate_size
                if updated.moe_intermediate_size > 0
                else updated.intermediate_size
            )
            norms.append(
                NormalizationEntry(
                    field_path="expert.promote_dense_to_moe",
                    requested_value=f"E={new_exp},K={new_topk}",
                    effective_value=f"moe(E={new_exp},K={new_topk})",
                    reason=f"Promoted dense model {updated.name!r} to MoE via expert override.",
                    rule_id="EXPERT_PROMOTE_DENSE_TO_MOE",
                )
            )
            updated = replace(
                updated,
                ffn="moe",
                num_experts=new_exp,
                top_k=new_topk,
                moe_intermediate_size=eff_moe_inter,
                layer_plans=moe_plans,
            )
        elif is_set(expert.n_routed_experts) or is_set(expert.num_experts_per_tok):
            offending_path = "expert.n_routed_experts" if is_set(expert.n_routed_experts) else "expert.num_experts_per_tok"
            offending_val = expert.n_routed_experts if is_set(expert.n_routed_experts) else expert.num_experts_per_tok
            raise invalid_value_error(
                offending_path,
                offending_val,
                reason=f"Cannot override MoE expert geometry on dense model {updated.name!r} without expert.promote_dense_to_moe=True.",
                suggested_fix="Set expert.promote_dense_to_moe=True alongside n_routed_experts and num_experts_per_tok, or remove expert MoE overrides.",
                code="SIM_RESOLVE_EXPERT_OVERRIDE_UNSUPPORTED",
            )
    else:
        if expert.promote_dense_to_moe is True:
            raise invalid_value_error(
                "expert.promote_dense_to_moe",
                True,
                reason=f"Model {updated.name!r} already has MoE layers; promote_dense_to_moe is only valid on dense models.",
                suggested_fix="Remove expert.promote_dense_to_moe=True when targeting an MoE model.",
                code="SIM_RESOLVE_EXPERT_OVERRIDE_UNSUPPORTED",
            )
        if is_set(expert.n_routed_experts) or is_set(expert.num_experts_per_tok):
            new_exp = expert.n_routed_experts if is_set(expert.n_routed_experts) else updated.num_experts
            new_topk = expert.num_experts_per_tok if is_set(expert.num_experts_per_tok) else updated.top_k
            if new_exp < 1 or new_topk < 1 or new_topk > new_exp:
                bad_path = "expert.num_experts_per_tok" if is_set(expert.num_experts_per_tok) else "expert.n_routed_experts"
                bad_val = new_topk if is_set(expert.num_experts_per_tok) else new_exp
                raise invalid_value_error(
                    bad_path,
                    bad_val,
                    reason=f"Effective num_experts_per_tok ({new_topk}) must satisfy 1 <= top_k <= n_routed_experts ({new_exp}).",
                    suggested_fix="Ensure expert.num_experts_per_tok <= effective n_routed_experts.",
                    code="SIM_RESOLVE_EXPERT_OVERRIDE_INVALID",
                )
            if is_set(expert.n_routed_experts) and new_exp != updated.num_experts:
                norms.append(
                    NormalizationEntry(
                        field_path="expert.n_routed_experts",
                        requested_value=str(new_exp),
                        effective_value=str(new_exp),
                        reason=f"Mutated routed expert count from {updated.num_experts} to {new_exp} via expert override.",
                        rule_id="EXPERT_N_ROUTED_OVERRIDE",
                    )
                )
            if is_set(expert.num_experts_per_tok) and new_topk != updated.top_k:
                norms.append(
                    NormalizationEntry(
                        field_path="expert.num_experts_per_tok",
                        requested_value=str(new_topk),
                        effective_value=str(new_topk),
                        reason=f"Mutated top_k from {updated.top_k} to {new_topk} via expert override.",
                        rule_id="EXPERT_TOP_K_OVERRIDE",
                    )
                )
            new_plans = LayerSequence.from_layers(
                replace(plan, num_experts=new_exp, top_k=new_topk) if plan.num_experts > 0 else plan
                for plan in updated.layer_plans
            )
            updated = replace(updated, num_experts=new_exp, top_k=new_topk, layer_plans=new_plans)

    if expert.language_model_only is True:
        updated = _with_language_model_scope(updated, True)
    return updated


def _layer_param_counts(
    plan: LayerPlan,
    hidden: int,
    parallel: SolvedParallelTopology,
) -> tuple[int, int, int, int]:
    """Return ``(dense_total, dense_rank, routed_total, routed_rank)`` params for one body layer."""
    tp = parallel.tp
    if plan.attention == modes.LayerAttention.MLA:
        qk_dim = plan.qk_nope_head_dim + plan.qk_rope_head_dim
        q_params = (
            hidden * plan.q_lora_rank + plan.q_lora_rank * plan.num_heads * qk_dim
            if plan.q_lora_rank > 0
            else hidden * plan.num_heads * qk_dim
        )
        kv_a = hidden * (plan.kv_lora_rank + plan.qk_rope_head_dim)
        kv_b = plan.kv_lora_rank * plan.num_heads * (plan.qk_nope_head_dim + plan.v_head_dim)
        o_params = plan.num_heads * plan.v_head_dim * hidden
        idx_params = (
            hidden * (plan.index_heads * plan.index_dim + plan.index_dim)
            if plan.indexer and plan.index_dim > 0
            else 0
        )
        attn_total = q_params + kv_a + kv_b + o_params + idx_params
        attn_rank = math.ceil(attn_total / tp)
    elif plan.attention in _RECURRENT_KINDS:
        key_dim = max(1, plan.linear_key_heads) * max(1, plan.linear_key_head_dim)
        val_dim = max(1, plan.linear_value_heads or plan.linear_heads) * max(1, plan.linear_head_dim)
        attn_total = hidden * (2 * key_dim + 2 * val_dim) + val_dim * hidden + max(1, plan.conv_kernel) * (2 * key_dim + val_dim)
        attn_rank = math.ceil(attn_total / tp)
    else:
        q_dim = plan.num_heads * plan.head_dim
        kv_heads = plan.num_kv_heads if plan.num_kv_heads > 0 else plan.num_heads
        kv_dim = kv_heads * plan.head_dim
        attn_total = hidden * (q_dim + _K_AND_V_PLANES * kv_dim) + q_dim * hidden
        local_q = parallel.local_query_heads * plan.head_dim
        local_kv = parallel.local_kv_heads * plan.head_dim
        attn_rank = hidden * (local_q + _K_AND_V_PLANES * local_kv) + local_q * hidden

    if plan.num_experts > 0:
        moe_inter = plan.moe_intermediate_size if plan.moe_intermediate_size > 0 else plan.intermediate_size
        per_expert = _GATED_MLP_PROJECTION_COUNT * hidden * moe_inter
        routed_total = plan.num_experts * per_expert
        router_params = hidden * plan.num_experts
        local_experts = math.ceil(plan.num_experts / parallel.ep) + parallel.redundant_experts_per_rank
        routed_rank = math.ceil(local_experts * per_expert / parallel.etp)
        shared_inter = plan.shared_intermediate_size if plan.shared_intermediate_size > 0 else moe_inter
        shared_total = plan.num_shared_experts * _GATED_MLP_PROJECTION_COUNT * hidden * shared_inter
        shared_div = 1 if parallel.shared_expert_dp else tp
        shared_rank = math.ceil(shared_total / shared_div)
        return attn_total + shared_total + router_params, attn_rank + shared_rank + router_params, routed_total, routed_rank

    ffn_total = _GATED_MLP_PROJECTION_COUNT * hidden * plan.intermediate_size
    ffn_rank = math.ceil(ffn_total / tp)
    return attn_total + ffn_total, attn_rank + ffn_rank, 0, 0


def _resolve_engram_offload(
    model: ModelSpec, requested: Maybe[bool], resolved: list[ResolvedFieldEntry],
) -> bool:
    """Choose table placement once, after checkpoint storage has been resolved."""
    if not model.engram.present:
        if requested is True:
            raise invalid_value_error(
                "opt.engram_cpu_offload", True, reason="The model has no Engram or PLE tables.",
                suggested_fix="Omit opt.engram_cpu_offload or select a model with Engram or PLE tables.",
            )
        return False
    storage = EngramStorageMode(model.engram.value.storage_mode)
    # Sim has historically used host lookups for BF16. Explicit settings win.
    offloaded = resolve_or(requested, storage in {EngramStorageMode.DEVICE_BF16, EngramStorageMode.HOST_FP8_E8M0})
    resolved.append(ResolvedFieldEntry(
        "opt.engram_cpu_offload", str(offloaded), "explicit_caller" if is_set(requested) else "stack_rule",
        source_ref=storage.value,
    ))
    return offloaded


def _compute_weight_layout(
    model: ModelSpec,
    parallel: SolvedParallelTopology,
    quant: SolvedQuantBinding,
    speculation: SolvedSpeculationGeometry,
    *,
    node_ranks: int,
    engram_cpu_offload: bool,
) -> WeightLayoutSummary:
    hidden = model.hidden_size
    dense_bpe = quant.weight_bytes_per_elem
    expert_bpe = quant.expert_weight_bytes_per_elem if quant.expert_weight_bytes_per_elem > 0 else dense_bpe
    layer_totals: list[int] = []
    layer_rank_bytes: list[int] = []
    for plan in model.layer_plans:
        d_tot, d_rank, r_tot, r_rank = _layer_param_counts(plan, hidden, parallel)
        layer_totals.append(d_tot + r_tot)
        layer_rank_bytes.append(int(math.ceil(d_rank * dense_bpe + r_rank * expert_bpe)))

    vocab_params = model.vocab_size * hidden
    embed_tables = 1 if model.tie_word_embeddings else _K_AND_V_PLANES
    total_body_params = sum(layer_totals) + embed_tables * vocab_params
    embed_rank_bytes = int(math.ceil((vocab_params / parallel.tp) * _BF16_BYTES))

    stage_bytes: list[int] = []
    offset = 0
    num_stages = len(parallel.pp_layer_partition)
    for stage_idx, count in enumerate(parallel.pp_layer_partition):
        sb = sum(layer_rank_bytes[offset : offset + count])
        if stage_idx == 0:
            sb += embed_rank_bytes
        if stage_idx == num_stages - 1 and not model.tie_word_embeddings:
            sb += embed_rank_bytes
        stage_bytes.append(sb)
        offset += count

    draft_bytes = 0
    if speculation.method != modes.Speculator.NONE.value and layer_rank_bytes:
        draft_bytes = layer_rank_bytes[-1]

    if model.engram.present:
        # Placement only moves tables. Gates and projections still live on the device.
        total_body_params += sum(t.rows * t.width for t in model.engram.value.tables)
        placement, _, _ = parallel.runtime_placement()
        stage_bytes = [math.ceil(size) for size in stage_weight_bytes(
            model, placement, node_ranks, layer_partition=Slot.of(parallel.pp_layer_partition),
            include_engram_tables=Slot.of(not engram_cpu_offload),
            enable_shared_expert_dp=parallel.shared_expert_dp,
            enable_pcp_o_proj_weight_sharding=parallel.pcp_o_proj_weight_sharding,
            dcp_q_replicate=parallel.dcp_q_replicate,
        )]
    per_stage = tuple(stage_bytes)
    return WeightLayoutSummary(
        total_body_params=total_body_params, per_rank_weight_bytes=sum(per_stage),
        per_stage_weight_bytes=per_stage, max_stage_weight_bytes=max(per_stage, default=0),
        draft_weight_bytes=draft_bytes, weight_dtype=quant.weight_dtype,
        engram_cpu_offload=engram_cpu_offload,
    )


def _compute_capacity_envelope(
    model: ModelSpec, parallel: SolvedParallelTopology, block_geom: SolvedBlockGeometry,
    quant: SolvedQuantBinding, spec: SimulationSpec, gpu_memory_utilization: float,
) -> CapacityEnvelope:
    max_model_len = (
        spec.workload.max_model_len if is_set(spec.workload.max_model_len)
        else (model.max_position_embeddings if model.max_position_embeddings > 0 else DEFAULT_FALLBACK_MAX_MODEL_LEN)
    )
    max_num_seqs = spec.workload.max_num_seqs if is_set(spec.workload.max_num_seqs) else DEFAULT_MAX_NUM_SEQS
    max_num_batched = (
        spec.workload.max_num_batched_tokens if is_set(spec.workload.max_num_batched_tokens)
        else DEFAULT_MAX_NUM_BATCHED_TOKENS
    )

    kv_per_tok, rec_per_seq = 0, 0
    if not model.lowering_hints.dit_config.present:
        mla_cfg = model.mla.value if model.mla.present else None
        stage_kv_per_tok: list[int] = []
        stage_rec_per_seq: list[int] = []
        offset = 0
        for count in parallel.pp_layer_partition:
            kv_bytes, rec_bytes = 0, 0
            for plan in model.layer_plans[offset : offset + count]:
                if plan.attention in _RECURRENT_KINDS:
                    rec_elems = (
                        plan.state_bytes if plan.state_bytes > 0
                        else plan.recurrent_state_elements * _FP32_BYTES + plan.conv_state_elements * _BF16_BYTES
                    )
                    rec_bytes += int(math.ceil(rec_elems / parallel.tp))
                elif layer_owns_token_kv(plan):
                    if plan.attention == modes.LayerAttention.MLA:
                        kv_lora = plan.kv_lora_rank if plan.kv_lora_rank > 0 else (mla_cfg.kv_lora_rank if mla_cfg else 0)
                        qk_rope = plan.qk_rope_head_dim if plan.qk_rope_head_dim > 0 else (mla_cfg.qk_rope_head_dim if mla_cfg else 0)
                        idx_dim = plan.index_dim if plan.index_dim > 0 else (mla_cfg.index_head_dim if mla_cfg else 0)
                        mla_row = (kv_lora + qk_rope) * quant.kv_bytes_per_elem
                        idx_row = (idx_dim * quant.indexer_bytes_per_elem) if plan.indexer and idx_dim > 0 else 0.0
                        kv_bytes += int(math.ceil((mla_row + idx_row) / parallel.dcp))
                    else:
                        head_dim = plan.head_dim if plan.head_dim > 0 else model.head_dim
                        gqa_row = _K_AND_V_PLANES * parallel.local_kv_heads * head_dim * quant.kv_bytes_per_elem
                        kv_bytes += int(math.ceil(gqa_row / parallel.dcp))
            stage_kv_per_tok.append(kv_bytes)
            stage_rec_per_seq.append(rec_bytes)
            offset += count
        kv_per_tok = max(stage_kv_per_tok, default=0)
        rec_per_seq = max(stage_rec_per_seq, default=0)

    return CapacityEnvelope(
        max_model_len=max_model_len, max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched,
        allocator_block_size=block_geom.allocator_block_size, kernel_block_size=block_geom.kernel_block_size,
        kv_bytes_per_token_per_rank=kv_per_tok, recurrent_state_bytes_per_seq_per_rank=rec_per_seq,
        gpu_memory_utilization=gpu_memory_utilization,
    )


def _select_active_rules(
    traits: ModelStructuralTraits,
    capture: SolvedCapturePlan,
    moe_comm: SolvedMoeCommPlan,
    speculation: SolvedSpeculationGeometry,
    arch_family: ArchFamilyId,
) -> tuple[TraitImplementationRule, ...]:
    rules: list[TraitImplementationRule] = []
    if traits.has_gqa:
        rules.extend(lookup_trait_rules("attention", "gqa", arch_family))
    if traits.has_mla:
        rules.extend(lookup_trait_rules("attention", "mla", arch_family))
    if traits.has_dsa_indexer:
        rules.extend(lookup_trait_rules("attention", "mla_dsa", arch_family))
    if traits.has_gdn:
        rules.extend(lookup_trait_rules("attention", "gdn", arch_family))
    if traits.is_moe:
        if moe_comm.effective_fused_mc2 >= FUSED_MC2_MEGAMOE:
            rules.extend(lookup_trait_rules("ffn", "moe_megamoe", arch_family))
        elif moe_comm.effective_fused_mc2 > FUSED_MC2_DISABLED:
            rules.extend(lookup_trait_rules("ffn", "moe_mc2", arch_family))
        else:
            rules.extend(lookup_trait_rules("ffn", "moe_alltoall", arch_family))
    else:
        rules.extend(lookup_trait_rules("ffn", "dense", arch_family))
    if traits.cache_allocator == modes.CacheAllocator.PAIRED_SFA:
        rules.extend(lookup_trait_rules("cache", "paired_sfa", arch_family))
    else:
        rules.extend(lookup_trait_rules("cache", "paged_kv", arch_family))
    if capture.capture_mode != modes.CaptureMode.EAGER.value:
        rules.extend(lookup_trait_rules("capture", capture.capture_mode, arch_family))
    if moe_comm.multistream_shared_expert:
        rules.extend(lookup_trait_rules("overlap", "mso_shared_expert", arch_family))
    if speculation.method == modes.Speculator.MTP.value and speculation.proposal_tokens > 0:
        rules.extend(lookup_trait_rules("speculation", "mtp", arch_family))
        if speculation.recover_ssm:
            rules.extend(lookup_trait_rules("speculation", "mtp_recover_ssm", arch_family))
    return tuple(rules)


def _compute_resolved_digest(
    *, spec_digest: str, model_name: str, hardware: HardwarePrimitivesBinding,
    stack_profile: StackProfileRule, parallel: SolvedParallelTopology, block_geom: SolvedBlockGeometry,
    quant: SolvedQuantBinding, speculation: SolvedSpeculationGeometry, capture: SolvedCapturePlan,
    moe_comm: SolvedMoeCommPlan, capacity: CapacityEnvelope, admission_tier: AdmissionTier,
    serving: SolvedServingPolicy, diffusion: SolvedDiffusionPlan,
) -> str:
    payload: JsonObject = {
        "admission_tier": admission_tier, "allocator_block_size": block_geom.allocator_block_size,
        "arch_family": hardware.arch_family, "capture_mode": capture.capture_mode,
        "dcp": parallel.dcp, "deployment_role": serving.deployment_role,
        "diffusion_cfg_branches": diffusion.cfg_branches, "diffusion_infer_steps": diffusion.infer_steps,
        "diffusion_options": [[k, v] for k, v in diffusion.options], "dp": parallel.dp,
        "effective_fused_mc2": moe_comm.effective_fused_mc2,
        "effective_table_sha256": hardware.effective_table_sha256,
        "ep": parallel.ep, "etp": parallel.etp, "expert_weight_dtype": quant.expert_weight_dtype,
        "force_eplb_mode": moe_comm.force_eplb_mode, "hccl_mode": moe_comm.hccl_op_expansion_mode,
        "indexer_kv_dtype": quant.indexer_kv_dtype, "kernel_block_size": block_geom.kernel_block_size,
        "kv_cache_dtype": quant.kv_cache_dtype, "max_model_len": capacity.max_model_len,
        "max_num_seqs": capacity.max_num_seqs,
        "megamoe_shared_expert_fusion": moe_comm.megamoe_shared_expert_fusion,
        "model": model_name, "moe_comm_mode": moe_comm.moe_comm_mode,
        "multistream_shared_expert": moe_comm.multistream_shared_expert,
        "num_devices": hardware.num_devices, "pcp": parallel.pcp,
        "pd_kv_transfer": serving.pd_kv_transfer, "pp": parallel.pp,
        "pp_layer_partition": [int(n) for n in parallel.pp_layer_partition],
        "proposal_tokens": speculation.proposal_tokens, "quant_method": quant.quant_method,
        "recover_ssm": speculation.recover_ssm, "sku": hardware.sku, "sp": parallel.sp,
        "spec_digest": spec_digest, "spec_method": speculation.method,
        "stack_id": stack_profile.stack_id, "stack_track": stack_profile.track,
        "table_sha256": hardware.table_sha256, "tp": parallel.tp,
        "tpot_slo_ms": serving.tpot_slo_ms if serving.tpot_slo_ms is not None else -1.0,
        "ttft_slo_ms": serving.ttft_slo_ms if serving.ttft_slo_ms is not None else -1.0,
        "verify_width": speculation.verify_width, "weight_dtype": quant.weight_dtype,
    }
    if parallel.sfa_dcp_force_tmajor_restore:
        payload["sfa_dcp_force_tmajor_restore"] = True
    encoded: JsonValue = payload
    wire = encode_json(encoded, compact=True, ensure_ascii=True)
    return hashlib.sha256(wire.encode("ascii")).hexdigest()


def _sanitize_model_name(raw_name: str, source_path: Path | None = None) -> str:
    text = raw_name.strip()
    if source_path is not None:
        fallback = (
            source_path.name
            if source_path.is_dir()
            else (
                source_path.parent.name
                if source_path.stem == "config" and source_path.parent.name
                else source_path.stem
            )
        )
        if fallback:
            return fallback
    if _ABS_HOME_PREFIX_RE.match(text) or Path(text).is_absolute():
        path = Path(text)
        label = path.parent.name if path.stem == "config" and path.parent.name else (path.stem or path.name)
        return label or "checkpoint"
    return text


def _looks_like_explicit_hf_config_path(raw_model: str) -> bool:
    stripped = raw_model.strip()
    if not stripped:
        return False
    if stripped.lower().endswith(".json"):
        return True
    candidate = Path(stripped).expanduser()
    return candidate.exists()


def _resolve_model_from_string_ref(
    raw_model: str,
    launch_receipt: Maybe[CompositionReceipt],
    norm_entries: list[NormalizationEntry],
) -> tuple[ModelSpec, FieldSourceKind, str]:
    if has_builtin_model(raw_model):
        return load_model(raw_model), "model_catalog", "model_catalog"
    candidate_path = Path(raw_model).expanduser()
    if candidate_path.exists():
        loaded = load_model(raw_model)
        safe_name = _sanitize_model_name(loaded.name, candidate_path)
        resolved = loaded if loaded.name == safe_name else replace(loaded, name=safe_name)
        return resolved, "explicit_caller", "hf_config_path"
    candidates: list[tuple[str, str]] = []
    if is_set(launch_receipt):
        for entry in launch_receipt.resolved_fields:
            if entry.field_path == "launch.served_model_name" and entry.value.strip():
                candidates.append((entry.value.strip(), "--served-model-name"))
        for norm in launch_receipt.normalizations:
            if norm.field_path == "model" and (orig_base := Path(norm.requested_value.strip()).name.strip()):
                candidates.append((orig_base, "launch.model.basename"))
    curated_repo = lookup_eco_tech_repo(raw_model).value_or(raw_model)
    curated = lookup_curated_checkpoint(curated_repo)
    if curated.present:
        loaded = load_model(curated_repo)
        qspec = quant_spec_from_checkpoint_map(curated.value)
        eff_kv = qspec.kv_dtype or loaded.kv_dtype
        return (
            replace(
                loaded,
                quantization=qspec.name or loaded.quantization,
                weight_dtype=qspec.weight_format or loaded.weight_dtype,
                kv_dtype=eff_kv,
                quant=Slot.of(qspec),
            ),
            "model_catalog",
            "curated_checkpoint",
        )
    if ("/" in raw_model or "\\" in raw_model) and (base := candidate_path.name.strip()):
        candidates.append((base, "path.basename"))
        if (norm_base := normalize_model_key(base)) and norm_base != base:
            candidates.append((norm_base, "path.basename_normalized"))
    for cand, src_ref in candidates:
        if has_builtin_model(cand):
            matched = load_model(cand)
            norm_entries.append(NormalizationEntry(
                field_path="model", requested_value=raw_model, effective_value=matched.name,
                reason=f"Local model path {raw_model!r} does not exist; matched catalog model {matched.name!r} via {src_ref}.",
                rule_id="RESOLVE_MODEL_PATH_CATALOG_MATCH", source_ref=src_ref,
            ))
            return matched, "model_catalog", src_ref
    return load_model(raw_model), "model_catalog", "model_catalog"


def _resolve_model_spec(
    spec: SimulationSpec,
    launch_receipt: Maybe[CompositionReceipt],
    resolved_entries: list[ResolvedFieldEntry],
    norm_entries: list[NormalizationEntry],
) -> ModelSpec:
    """Single authoritative model resolution entry for catalog, HF path, inline config, and ExpertOverrides."""
    raw_model = spec.model
    if is_set(spec.model_config):
        inline_cfg = spec.model_config
        try:
            cfg_obj = inline_cfg.to_dict()
        except ValueError as exc:
            raise invalid_value_error(
                "model_config",
                inline_cfg.name,
                reason=f"Invalid inline model_config payload: {exc}",
                suggested_fix="Provide a valid HuggingFace config.json mapping.",
                code="SIM_RESOLVE_MODEL_CONFIG_INVALID",
            ) from exc
        if _looks_like_explicit_hf_config_path(raw_model):
            raw_path = Path(raw_model).expanduser()
            cfg_file = (raw_path / "config.json") if raw_path.is_dir() else raw_path
            matches_path = False
            if cfg_file.is_file():
                try:
                    path_obj = decode_json_object(cfg_file.read_text(encoding="utf-8"))
                except TimeoutError:
                    raise
                except (OSError, ValueError) as exc:
                    raise invalid_value_error(
                        "model_config",
                        raw_model,
                        reason=f"Cannot combine local HF config path {raw_model!r} with inline model_config ({exc}).",
                        suggested_fix="Provide either a valid local HF config path via model=... or an inline model_config, not both.",
                        code="SIM_RESOLVE_MODEL_CONFLICT",
                    ) from exc
                matches_path = path_obj == cfg_obj
            if not matches_path:
                raise invalid_value_error(
                    "model_config",
                    raw_model,
                    reason=f"Cannot combine local HF config path {raw_model!r} with conflicting inline model_config.",
                    suggested_fix="Provide either a local HF config path via model=... or a matching inline model_config, not conflicting ones.",
                    code="SIM_RESOLVE_MODEL_CONFLICT",
                )
        safe_key = _sanitize_model_name(inline_cfg.name)
        try:
            loaded = build_model_spec(safe_key, cfg_obj)
        except ModelingError as exc:
            raise invalid_value_error(
                "model_config",
                inline_cfg.name,
                reason=str(exc),
                suggested_fix="Provide a complete, supported HuggingFace config.json mapping for model_config.",
                code="SIM_RESOLVE_MODEL_CONFIG_INVALID",
            ) from exc
        resolved_entries.append(
            ResolvedFieldEntry("model", loaded.name, "explicit_caller", source_ref="model_config", raw_value=raw_model)
        )
        if raw_model != loaded.name:
            norm_entries.append(
                NormalizationEntry(
                    field_path="model",
                    requested_value=raw_model,
                    effective_value=loaded.name,
                    reason=f"Authoritatively resolved inline model_config ({inline_cfg.name!r}) overriding model selector {raw_model!r}.",
                    rule_id="RESOLVE_INLINE_MODEL_CONFIG",
                    source_ref="model_config",
                )
            )
    else:
        try:
            loaded, src_kind, src_ref = _resolve_model_from_string_ref(raw_model, launch_receipt, norm_entries)
        except ModelCatalogMiss as exc:
            raise invalid_value_error(
                "model",
                raw_model,
                reason=str(exc),
                suggested_fix="Provide a registered catalog model key, path to HuggingFace config.json, or inline model_config.",
                code="SIM_RESOLVE_MODEL_UNKNOWN",
            ) from exc
        except ModelingError as exc:
            raise invalid_value_error(
                "model",
                raw_model,
                reason=str(exc),
                suggested_fix="Provide a valid, supported HuggingFace config.json or registered catalog model.",
                code="SIM_RESOLVE_MODEL_CONFIG_INVALID",
            ) from exc
        resolved_entries.append(
            ResolvedFieldEntry("model", loaded.name, src_kind, source_ref=src_ref, raw_value=raw_model)
        )
    return normalize_model(_apply_expert_model_overrides(loaded, spec.expert, norm_entries))


def resolve_model_declaration(spec: SimulationSpec) -> tuple[ModelSpec, OptimizationSpec]:
    """Bind disk evidence while the solver still holds the original selector."""
    model = _resolve_model_spec(spec, UNSET, [], [])
    return _resolve_ascend_quant_opt(
        spec.model, model, spec.opt, [], allow_disk_quant_desc=not is_set(spec.model_config),
    )


_MXFP4_FORMAT_TOKENS: Final[frozenset[str]] = frozenset({
    DTypeCode.MXFP4.value,
    "mx_fp4",
    DTypeCode.FP4_E2M1.value,
    "fp4",
})
_MXFP8_FORMAT_TOKENS: Final[frozenset[str]] = frozenset({
    DTypeCode.MXFP8.value,
    "mx_fp8",
    "mxfp8_e4m3",
})
_FP8_FORMAT_TOKENS: Final[frozenset[str]] = frozenset({
    "fp8",
    DTypeCode.FP8_E4M3.value,
    "fp8_e4m3fn",
})
_MX_SCALE_TOKENS: Final[frozenset[str]] = frozenset({
    DTypeCode.FP8_E8M0.value,
    "e8m0",
    "ue8m0",
})
_FLOAT_FORMAT_TOKENS: Final[frozenset[str]] = frozenset({
    DTypeCode.BF16.value,
    "bfloat16",
    DTypeCode.FP16.value,
    "float16",
    DTypeCode.FP32.value,
    "float32",
    "float",
})
_INT4_FORMAT_TOKENS: Final[frozenset[str]] = frozenset({
    DTypeCode.INT4.value,
    "w4a8",
    "w4a8_dynamic",
    "w4a16",
    "w4a4",
})
_INT8_FORMAT_TOKENS: Final[frozenset[str]] = frozenset({
    DTypeCode.INT8.value,
    "w8a8",
    "w8a8_dynamic",
    "w8a8_static",
    "w8a16",
})
_REQUEST_QUANT_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "w4a8_c8": "w4a8c8",
    "w8a8_c8": "w8a8c8",
    "w8a8s": "w8a8_static",
    "w8a8_dyn": "w8a8_dynamic",
    "w8a8_pertoken": "w8a8_dynamic",
    "mx_fp4": "mxfp4",
    "fp4": "mxfp4",
    "fp4_e2m1": "mxfp4",
    "mx_fp8": "mxfp8",
    "mxfp8_w8a8": "mxfp8",
    "mxfp8_dynamic": "mxfp8",
    "modelopt_mxfp8": "mxfp8",
})
_S8S4_GROUP_SIZE: Final[int] = 256
_INT4_DEFAULT_GROUP_SIZE: Final[int] = 128
_FP8_BLOCK_GROUP_SIZE: Final[int] = 128
_PER_CHANNEL_GROUP_SIZE: Final[int] = 1
_EXPLICIT_MIXED_FP8_MXFP4_KEY: Final[str] = "fp8_dynamic+mxfp4_experts"
_RECOMMENDABLE_QUANT_RECIPES: Final[tuple[str, ...]] = (
    "w4a8_mxfp",
    "mxfp8_mxfp4",
    "w4a4_mxfp4",
    "mxfp4",
    "mxfp8",
    "mxfp4_routed_only",
    "fp8",
    "w4a8",
    "w8a8",
    "w4a16",
    "w8a16",
    "w4a4",
)


@dataclass(frozen=True, slots=True)
class _ProjectionQuantSignature:
    weight_dtype: str
    act_dtype: str
    scale_format: str
    group_size: int
    is_mx: bool

    def key(self) -> tuple[str, str, str, int]:
        return (self.weight_dtype, self.act_dtype, self.scale_format, self.group_size)


@dataclass(frozen=True, slots=True)
class _QuantSemantics:
    linear: _ProjectionQuantSignature
    expert: _ProjectionQuantSignature
    canonical_recipe: str


@dataclass(frozen=True, slots=True)
class CheckpointQuantMismatch:
    """Structured mismatch between an explicit ``--quant`` request and checkpoint precision."""

    reason: str
    suggested_fix: str


def _normalize_quant_scale(raw: str) -> str:
    tok = raw.strip().lower().replace("-", "_")
    if tok in _MX_SCALE_TOKENS:
        return DTypeCode.FP8_E8M0.value
    if tok in {DTypeCode.BF16.value, "bfloat16"}:
        return DTypeCode.BF16.value
    if tok in {DTypeCode.FP16.value, "float16"}:
        return DTypeCode.FP16.value
    if tok in {DTypeCode.FP32.value, "float32"}:
        return DTypeCode.FP32.value
    if tok in {"", "none"}:
        return "none"
    return tok


def _normalize_quant_dtype(raw: str, *, is_mx: bool) -> str:
    tok = raw.strip().lower().replace("-", "_")
    if tok in _MXFP4_FORMAT_TOKENS:
        return DTypeCode.MXFP4.value
    if tok in _MXFP8_FORMAT_TOKENS:
        return DTypeCode.MXFP8.value
    if tok in _FP8_FORMAT_TOKENS:
        return DTypeCode.MXFP8.value if is_mx else DTypeCode.FP8_E4M3.value
    if tok in _INT4_FORMAT_TOKENS:
        return DTypeCode.INT4.value
    if tok in _INT8_FORMAT_TOKENS:
        return DTypeCode.INT8.value
    if tok in {DTypeCode.BF16.value, "bfloat16"}:
        return DTypeCode.BF16.value
    if tok in {DTypeCode.FP16.value, "float16"}:
        return DTypeCode.FP16.value
    if tok in {DTypeCode.FP32.value, "float32"}:
        return DTypeCode.FP32.value
    return tok


def _normalize_projection_signature(
    raw_weight: str,
    raw_act: str,
    raw_scale: str,
    group_size: int,
) -> _ProjectionQuantSignature:
    w_tok = raw_weight.strip().lower().replace("-", "_")
    a_tok = raw_act.strip().lower().replace("-", "_")
    if w_tok in _FLOAT_FORMAT_TOKENS:
        return _ProjectionQuantSignature(
            weight_dtype=_normalize_quant_dtype(w_tok, is_mx=False),
            act_dtype=_normalize_quant_dtype(a_tok or w_tok, is_mx=False),
            scale_format="none",
            group_size=0,
            is_mx=False,
        )
    scale = _normalize_quant_scale(raw_scale)
    explicit_mx_weight = w_tok in _MXFP4_FORMAT_TOKENS or w_tok in _MXFP8_FORMAT_TOKENS
    is_mx = explicit_mx_weight or (
        scale == DTypeCode.FP8_E8M0.value
        and w_tok in _FP8_FORMAT_TOKENS
        and group_size in {0, MX_SCALE_GROUP_SIZE}
    )
    if explicit_mx_weight:
        scale = DTypeCode.FP8_E8M0.value
        eff_group = group_size if group_size > 0 else MX_SCALE_GROUP_SIZE
    elif is_mx:
        eff_group = MX_SCALE_GROUP_SIZE
    else:
        eff_group = group_size
    return _ProjectionQuantSignature(
        weight_dtype=_normalize_quant_dtype(w_tok, is_mx=is_mx),
        act_dtype=_normalize_quant_dtype(a_tok, is_mx=is_mx),
        scale_format=scale,
        group_size=eff_group,
        is_mx=is_mx,
    )


def _qspec_linear_group(qspec: QuantSpec) -> int:
    if qspec.weight_block and qspec.weight_block[-1] > 0:
        return qspec.weight_block[-1]
    if qspec.activation_group_size > 0:
        return qspec.activation_group_size
    return 0


def _qspec_expert_group(routed: QuantSpec, raw_exp_w: str, raw_exp_scale: str) -> int:
    w_tok = raw_exp_w.strip().lower().replace("-", "_")
    scale = _normalize_quant_scale(raw_exp_scale)
    if (
        w_tok in _FP8_FORMAT_TOKENS
        and scale != DTypeCode.FP8_E8M0.value
        and routed.weight_block
        and routed.weight_block[-1] > 0
    ):
        return routed.weight_block[-1]
    if routed.expert_block > 0:
        return routed.expert_block
    if routed.weight_block and routed.weight_block[-1] > 0:
        return routed.weight_block[-1]
    return 0


def _profile_from_qspec(
    qspec: QuantSpec,
    *,
    canonical_recipe: str = "",
    force_group_size: int = 0,
) -> Slot[_QuantSemantics]:
    lin_raw_w = qspec.weight_format
    lin_raw_a = qspec.activation_format
    lin_raw_s = qspec.scale_format
    lin_group = force_group_size if force_group_size > 0 else _qspec_linear_group(qspec)
    linear = _normalize_projection_signature(lin_raw_w, lin_raw_a, lin_raw_s, lin_group)

    routed = qspec.for_category("routed_expert")
    exp_raw_w = qspec.format_for("routed_expert") or routed.expert_weight_format or routed.weight_format or lin_raw_w
    exp_raw_a = routed.activation_format or lin_raw_a
    exp_raw_s = routed.scale_format or lin_raw_s
    exp_group = (
        force_group_size
        if force_group_size > 0
        else _qspec_expert_group(routed, exp_raw_w, exp_raw_s)
    )
    expert = _normalize_projection_signature(exp_raw_w, exp_raw_a, exp_raw_s, exp_group)

    if (
        (not linear.weight_dtype and not expert.weight_dtype)
        or (linear.weight_dtype in _FLOAT_FORMAT_TOKENS and expert.weight_dtype in _FLOAT_FORMAT_TOKENS)
    ):
        return EMPTY_SLOT
    return Slot.of(_QuantSemantics(linear=linear, expert=expert, canonical_recipe=canonical_recipe))


def _proto_projection_signature(raw_w: str, raw_a: str, *, key: str) -> _ProjectionQuantSignature:
    w_tok = raw_w.strip().lower().replace("-", "_")
    a_tok = raw_a.strip().lower().replace("-", "_")
    if w_tok in _FLOAT_FORMAT_TOKENS:
        return _normalize_projection_signature(w_tok, a_tok, "none", 0)
    if w_tok in _MXFP4_FORMAT_TOKENS or w_tok in _MXFP8_FORMAT_TOKENS or (
        w_tok in _FP8_FORMAT_TOKENS and "mxfp" in key
    ):
        return _normalize_projection_signature(w_tok, a_tok, DTypeCode.FP8_E8M0.value, MX_SCALE_GROUP_SIZE)
    if w_tok in _FP8_FORMAT_TOKENS:
        return _normalize_projection_signature(w_tok, a_tok, DTypeCode.FP32.value, _FP8_BLOCK_GROUP_SIZE)
    if a_tok in _FLOAT_FORMAT_TOKENS and w_tok in (_INT4_FORMAT_TOKENS | _INT8_FORMAT_TOKENS):
        return _normalize_projection_signature(w_tok, a_tok, DTypeCode.BF16.value, _INT4_DEFAULT_GROUP_SIZE)
    grp = _INT4_DEFAULT_GROUP_SIZE if w_tok in _INT4_FORMAT_TOKENS else _PER_CHANNEL_GROUP_SIZE
    return _normalize_projection_signature(w_tok, a_tok, DTypeCode.FP32.value, grp)


def _profile_from_request(raw_key: str) -> Slot[_QuantSemantics]:
    norm = raw_key.strip().lower().replace("-", "_")
    alias = _REQUEST_QUANT_ALIASES.get(norm)
    key = alias if alias is not None else norm
    rec = lookup_quant_recipe(key)
    if rec.found:
        canon = rec.value.projection_preset
        force_group = _S8S4_GROUP_SIZE if canon == "w4a8" else 0
        return _profile_from_qspec(rec.value.spec, canonical_recipe=canon, force_group_size=force_group)
    proto = _QUANT_PROTOCOL_SPECS.get(key)
    if proto is None:
        return EMPTY_SLOT
    raw_w, raw_a, raw_e, _, _ = proto
    if key == _EXPLICIT_MIXED_FP8_MXFP4_KEY:
        linear = _normalize_projection_signature(raw_w, raw_a, DTypeCode.FP32.value, _FP8_BLOCK_GROUP_SIZE)
        expert = _normalize_projection_signature(raw_e, raw_a, DTypeCode.FP8_E8M0.value, MX_SCALE_GROUP_SIZE)
        return Slot.of(_QuantSemantics(linear=linear, expert=expert, canonical_recipe=key))
    linear = _proto_projection_signature(raw_w, raw_a, key=key)
    expert = _proto_projection_signature(raw_e, raw_a, key=key)
    if linear.weight_dtype in _FLOAT_FORMAT_TOKENS and expert.weight_dtype in _FLOAT_FORMAT_TOKENS:
        return EMPTY_SLOT
    if expert.weight_dtype == DTypeCode.INT4.value and expert.act_dtype in _FLOAT_FORMAT_TOKENS:
        canon = "w4a16"
    elif linear.weight_dtype == DTypeCode.FP8_E4M3.value and expert.weight_dtype == DTypeCode.FP8_E4M3.value:
        canon = "fp8"
    else:
        canon = key
    return Slot.of(_QuantSemantics(linear=linear, expert=expert, canonical_recipe=canon))


def _quant_profiles_compatible(req: _QuantSemantics, ckpt: _QuantSemantics) -> bool:
    if (
        req.linear.is_mx == ckpt.linear.is_mx
        and req.expert.is_mx == ckpt.expert.is_mx
        and req.linear.key() == ckpt.linear.key()
        and req.expert.key() == ckpt.expert.key()
    ):
        return True
    # ModelSlim W8A8_DYNAMIC+W4A8_DYNAMIC / W4A8_DYNAMIC checkpoints encode per-channel
    # signed INT8/INT4 tags (group_size=1) that correspond to the signed CLI `--quant w4a8` preset.
    return (
        not req.linear.is_mx
        and not req.expert.is_mx
        and not ckpt.linear.is_mx
        and not ckpt.expert.is_mx
        and req.canonical_recipe == "w4a8"
        and req.linear.scale_format == DTypeCode.FP32.value
        and ckpt.linear.scale_format == DTypeCode.FP32.value
        and req.expert.scale_format == DTypeCode.FP32.value
        and ckpt.expert.scale_format == DTypeCode.FP32.value
        and req.linear.act_dtype == DTypeCode.INT8.value
        and ckpt.linear.act_dtype == DTypeCode.INT8.value
        and req.expert.act_dtype == DTypeCode.INT8.value
        and ckpt.expert.act_dtype == DTypeCode.INT8.value
        and req.expert.weight_dtype == DTypeCode.INT4.value
        and ckpt.expert.weight_dtype == DTypeCode.INT4.value
        and req.linear.weight_dtype == DTypeCode.INT4.value
        and ckpt.linear.weight_dtype in {DTypeCode.INT8.value, DTypeCode.INT4.value}
        and ckpt.linear.group_size in {_PER_CHANNEL_GROUP_SIZE, req.linear.group_size}
        and ckpt.expert.group_size in {_PER_CHANNEL_GROUP_SIZE, req.expert.group_size}
    )


def _recipe_protocol_consistent(key: str, profile: _QuantSemantics) -> bool:
    proto = _QUANT_PROTOCOL_SPECS.get(key)
    if proto is None:
        return True
    raw_w, raw_a, raw_e, _, _ = proto
    proto_lin_w = _normalize_quant_dtype(raw_w, is_mx=profile.linear.is_mx)
    proto_lin_a = _normalize_quant_dtype(raw_a, is_mx=profile.linear.is_mx)
    proto_exp_w = _normalize_quant_dtype(raw_e, is_mx=profile.expert.is_mx)
    return (
        proto_lin_w == profile.linear.weight_dtype
        and proto_lin_a == profile.linear.act_dtype
        and proto_exp_w == profile.expert.weight_dtype
    )


def _resolve_recommended_quant_recipe(ckpt: _QuantSemantics, *, preferred: str) -> str:
    candidates: list[str] = []
    norm_pref = preferred.strip().lower().replace("-", "_")
    if norm_pref in _RECOMMENDABLE_QUANT_RECIPES:
        candidates.append(norm_pref)
    for recipe in _RECOMMENDABLE_QUANT_RECIPES:
        if recipe not in candidates:
            candidates.append(recipe)
    for candidate in candidates:
        cand_slot = _profile_from_request(candidate)
        if not cand_slot.present:
            continue
        cand = cand_slot.value
        if _quant_profiles_compatible(cand, ckpt) and _recipe_protocol_consistent(candidate, cand):
            return candidate
    return ""


def _profile_from_checkpoint(qspec: QuantSpec) -> Slot[_QuantSemantics]:
    raw_slot = _profile_from_qspec(qspec)
    if not raw_slot.present:
        return EMPTY_SLOT
    raw = raw_slot.value
    canon_opt = canonical_quant_preset_key(qspec)
    preferred = canon_opt if canon_opt is not None else ""
    recommended = _resolve_recommended_quant_recipe(raw, preferred=preferred)
    return Slot.of(_QuantSemantics(linear=raw.linear, expert=raw.expert, canonical_recipe=recommended))


def _projection_family(sig: _ProjectionQuantSignature) -> str:
    if sig.is_mx:
        return "MXFP"
    if sig.weight_dtype in {DTypeCode.INT4.value, DTypeCode.INT8.value}:
        return "signed INT"
    if sig.weight_dtype in _FLOAT_FORMAT_TOKENS:
        return "float"
    return "FP8"


def _format_projection_signature(sig: _ProjectionQuantSignature) -> str:
    parts = [
        f"weight={sig.weight_dtype}",
        f"act={sig.act_dtype}",
        f"scale={sig.scale_format}",
    ]
    if sig.group_size > 0:
        parts.append(f"group_size={sig.group_size}")
    return f"[{', '.join(parts)}]"


def _describe_quant_profile(profile: _QuantSemantics) -> str:
    lin, exp = profile.linear, profile.expert
    lin_fam = _projection_family(lin)
    exp_fam = _projection_family(exp)
    if (
        lin.is_mx == exp.is_mx
        and lin.act_dtype == exp.act_dtype
        and lin.scale_format == exp.scale_format
        and lin.group_size == exp.group_size
    ):
        family = exp_fam if lin_fam == exp_fam else f"mixed {lin_fam}/{exp_fam}"
        parts = [
            f"linear={lin.weight_dtype}",
            f"act={lin.act_dtype}",
            f"expert={exp.weight_dtype}",
            f"scale={lin.scale_format}",
        ]
        if lin.group_size > 0:
            parts.append(f"group_size={lin.group_size}")
        return f"{family} ({', '.join(parts)})"
    family = lin_fam if lin_fam == exp_fam else f"mixed {lin_fam}/{exp_fam}"
    return (
        f"{family} (linear={_format_projection_signature(lin)}, "
        f"expert={_format_projection_signature(exp)})"
    )


def detect_checkpoint_quant_mismatch(
    request: QuantRequest, qspec: QuantSpec, raw_quant: str,
) -> Slot[CheckpointQuantMismatch]:
    """Compare normalized per-projection semantics of an explicit ``--quant`` against a checkpoint."""
    if request.kind is not QuantRequestKind.PRESET:
        return EMPTY_SLOT
    ckpt_slot = _profile_from_checkpoint(qspec)
    if not ckpt_slot.present:
        return EMPTY_SLOT
    req_slot = _profile_from_request(request.key)
    if not req_slot.present:
        return EMPTY_SLOT
    ckpt = ckpt_slot.value
    req = req_slot.value
    if _quant_profiles_compatible(req, ckpt):
        return EMPTY_SLOT
    ckpt_label = qspec.name.strip() if qspec.name.strip() else ckpt.canonical_recipe
    if ckpt.canonical_recipe:
        fix = f"Omit --quant to auto-resolve from checkpoint or pass --quant {ckpt.canonical_recipe}."
    else:
        fix = "Omit --quant to auto-resolve from checkpoint."
    reason = (
        f"--quant {raw_quant} selects {_describe_quant_profile(req)}, "
        f"which conflicts with checkpoint's {ckpt_label} {_describe_quant_profile(ckpt)}; "
        f"{fix[0].lower()}{fix[1:]}"
    )
    return Slot.of(CheckpointQuantMismatch(reason=reason, suggested_fix=fix))


def _check_checkpoint_quant_conflict(
    request: QuantRequest, qspec: QuantSpec, raw_quant: str,
) -> None:
    """Reject explicit ``--quant`` overrides whose per-projection precision conflicts with the checkpoint."""
    mismatch = detect_checkpoint_quant_mismatch(request, qspec, raw_quant)
    if not mismatch.present:
        return
    raise invalid_value_error(
        "opt.quant",
        raw_quant,
        reason=mismatch.value.reason,
        suggested_fix=mismatch.value.suggested_fix,
        code="SIM_RESOLVE_QUANT_CHECKPOINT_MISMATCH",
    )


def _request_selects_checkpoint_quant(request: QuantRequest, qspec: QuantSpec, recipe: str) -> bool:
    if request.kind is not QuantRequestKind.PRESET:
        return request.selects_checkpoint(recipe)
    norm = request.key.strip().lower().replace("-", "_")
    alias = _REQUEST_QUANT_ALIASES.get(norm)
    alias_key = alias if alias is not None else norm
    rec = lookup_quant_recipe(alias_key)
    if rec.found and rec.value.cache_bits.present and qspec.kv_dtype.strip().lower() != DTypeCode.INT8.value:
        return False
    ckpt_slot = _profile_from_checkpoint(qspec)
    req_slot = _profile_from_request(request.key)
    if ckpt_slot.present and req_slot.present:
        if not _quant_profiles_compatible(req_slot.value, ckpt_slot.value):
            return False
        if request.selects_checkpoint(recipe):
            return True
        if req_slot.value.canonical_recipe == _EXPLICIT_MIXED_FP8_MXFP4_KEY:
            return True
        return (
            bool(ckpt_slot.value.canonical_recipe)
            and req_slot.value.canonical_recipe == ckpt_slot.value.canonical_recipe
        )
    return request.selects_checkpoint(recipe)


def _resolve_ascend_quant_opt(
    raw_model: str,
    model_spec: ModelSpec,
    opt: OptimizationSpec,
    norm_entries: list[NormalizationEntry],
    *,
    allow_disk_quant_desc: bool = True,
) -> tuple[ModelSpec, OptimizationSpec]:
    request = QuantRequest.from_options(opt)
    if is_set(opt.quant_spec) or request.kind in (QuantRequestKind.FLOAT, QuantRequestKind.NONE):
        return model_spec, opt
    raw_quant = opt.quant if is_set(opt.quant) else ""
    if allow_disk_quant_desc and (path := Path(raw_model).expanduser()).exists():
        root = path if path.is_dir() else path.parent
        checkpoint = read_local_checkpoint_quant(
            root, native=model_spec.activation_dtype or model_spec.weight_dtype,
            has_engram=model_spec.engram.present,
        )
        if checkpoint.table_mode.present and model_spec.engram.present:
            mode = checkpoint.table_mode.value
            model_spec = replace(
                model_spec, engram=Slot.of(replace(model_spec.engram.value, storage_mode=mode)),
                quant=Slot.of(mode.bind(model_spec.quant.value)) if model_spec.quant.present else EMPTY_SLOT,
            )
            norm_entries.append(NormalizationEntry(
                field_path="model.engram.storage_mode", requested_value="unset", effective_value=mode.value,
                reason="Resolved lookup table storage from checkpoint tensor metadata.",
                rule_id="RESOLVE_CHECKPOINT_ENGRAM_STORAGE", source_ref="checkpoint",
            ))
        if checkpoint.description.present:
            qspec = checkpoint.description.value
            _check_checkpoint_quant_conflict(request, qspec, raw_quant)
            recipe = canonical_quant_preset_key(qspec) or qspec.name.strip().lower()
            if _request_selects_checkpoint_quant(request, qspec, recipe):
                norm_entries.append(NormalizationEntry(
                    field_path="opt.quant", requested_value=request.key, effective_value=recipe,
                    reason="Bound the local ModelSlim weight and cache rules before applying overrides.",
                    rule_id="RESOLVE_ASCEND_QUANT_DESCRIPTION", source_ref="quant_model_description.json",
                ))
                model_spec = replace(
                    model_spec, quantization=recipe, quant=Slot.of(qspec),
                    weight_dtype=qspec.weight_format or model_spec.weight_dtype,
                    kv_dtype=qspec.kv_dtype or model_spec.kv_dtype,
                )
                return model_spec, replace(opt, quant=UNSET)
        elif model_spec.quant.present:
            _check_checkpoint_quant_conflict(request, model_spec.quant.value, raw_quant)
    if not request.selects_loader:
        if has_checkpoint_quantization(model_spec):
            if model_spec.quant.present:
                _check_checkpoint_quant_conflict(request, model_spec.quant.value, raw_quant)
            ckpt_recipe = (
                canonical_quant_preset_key(model_spec.quant.value)
                if model_spec.quant.present
                else None
            )
            if request.selects_checkpoint(model_spec.quantization) or (
                model_spec.quant.present
                and _request_selects_checkpoint_quant(
                    request, model_spec.quant.value, ckpt_recipe if ckpt_recipe is not None else model_spec.quantization,
                )
            ):
                return model_spec, replace(opt, quant=UNSET)
        return model_spec, opt
    default_q = (model_spec.quantization or model_spec.weight_dtype).strip()
    if not default_q:
        raise ModelingError("model_quant_declaration_missing")
    norm_entries.append(NormalizationEntry(
        field_path="opt.quant", requested_value=request.key, effective_value=default_q,
        reason=f"Normalized the {request.key} loader selector to the model default {default_q!r}.",
        rule_id="RESOLVE_ASCEND_QUANT_BACKEND_DEFAULT", source_ref="opt.quant",
    ))
    return model_spec, replace(opt, quant=UNSET)


def _is_structural_v41_latent_mqa(layers: LayerSequence) -> bool:
    """Detect latent-MQA + gated-ring window-compressed models from structural LayerPlan fields (AG014-safe)."""
    if not layers:
        return False
    return any(layer.compressor_kind == modes.Compressor.GATED_RING for layer in layers) and all(
        layer.attention == modes.LayerAttention.MLA
        and layer.mla_variant == modes.MlaVariant.LATENT_MQA
        and layer.cache_kind == modes.CacheKind.WINDOW_COMPRESSED
        and layer.head_dim == 512
        and layer.qk_rope_head_dim == 64
        and (not layer.compress_ratio or layer.compressor_kind == modes.Compressor.GATED_RING)
        for layer in layers
    )


def _validate_shipping_scenario_contracts(
    model_spec: ModelSpec,
    traits: ModelStructuralTraits,
    stack_profile: StackProfileRule,
    parallel: SolvedParallelTopology,
    quant: SolvedQuantBinding,
    speculation: SolvedSpeculationGeometry,
    serving: SolvedServingPolicy,
    capture: SolvedCapturePlan,
    moe_comm: SolvedMoeCommPlan,
    workload: WorkloadSpec,
    arch_family: ArchFamilyId,
    spec_speculation: SpeculationSpec,
    spec_opt: OptimizationSpec,
    stack_pin: str,
    enforce_production_admission: bool,
) -> None:
    """Enforce shipping-stack cross-group NGP admission guards (AG014-safe)."""
    dedicated_pin = _DEDICATED_CHECKPOINT_PINS.get(normalize_model_key(model_spec.name))
    if (
        dedicated_pin is not None
        and stack_pin in _STOCK_QSA_UNSUPPORTED_PINS
        and eligible_qwen4_exp_builders(model_spec.layer_plans)
    ):
        raise ModelingError(f"stack_release_model_architecture_unsupported:{stack_pin}:requires={dedicated_pin.value}")
    if (
        is_set(spec_opt.mlapo)
        and spec_opt.mlapo is True
        and not traits.has_mla
    ):
        raise ModelingError("mla_prolog_fusion:MX-06:mla_prolog_role_dtype_or_abi")
    if (parallel.sp or moe_comm.flashcomm1_enabled) and parallel.pp > 1:
        has_kda_hc = any(p.attention == modes.LayerAttention.KDA and p.hc_mult > 1 for p in model_spec.layer_plans)
        if not flashcomm1_pipeline_supported(parallel.pp, traits.is_moe, kda_with_hyper_connections=has_kda_hc):
            raise ModelingError(SP_MOE_PIPELINE_REASON if traits.is_moe else "MX-03:flashcomm1_topology_or_model")
    if (
        is_set(spec_speculation.recover_ssm)
        and spec_speculation.recover_ssm is True
        and is_qwen4_exp_ple(model_spec.engram)
        and eligible_qwen4_exp_builders(model_spec.layer_plans)
    ):
        raise ModelingError("replayssm_arch_unsupported:qwen4_exp_ple_forbids_explicit_recover_ssm")
    if (
        is_set(spec_speculation.recover_ssm)
        and spec_speculation.recover_ssm is True
        and speculation.proposal_tokens > 0
        and (parallel.pp > 1 or parallel.dcp > 1 or (traits.has_gdn and parallel.pcp > 1))
    ):
        raise ModelingError("MX-10:recover_ssm_method_or_topology")
    mixed_mx = (
        (quant.weight_dtype in {modes.CacheFormat.FP8, DTypeCode.FP8_E4M3} and quant.expert_weight_dtype == DTypeCode.MXFP4)
        or quant.quant_method.strip().lower() in {modes.ModelPrecision.W4A8_MXFP, modes.ModelPrecision.MXFP8_MXFP4, modes.ModelPrecision.FP8_DYNAMIC_MXFP4_EXPERTS}
    )
    if (
        enforce_production_admission
        and parallel.dcp > 1
        and traits.cache_allocator == modes.CacheAllocator.PAIRED_SFA
        and traits.has_dsa_indexer
        and traits.has_kda
        and mixed_mx
        and quant.kv_cache_dtype.strip().lower() not in {DTypeCode.INT8, modes.CacheFormat.C8, modes.CacheFormat.FP8, DTypeCode.FP8_E4M3, modes.CacheFormat.FP8_E4M3FN, DTypeCode.FP8_E5M2}
    ):
        raise ModelingError(
            f"NGP#19:paired_sfa_dcp_requires_native_c8_or_fp8_kv:{quant.kv_cache_dtype}:dcp={parallel.dcp}"
        )
    if (
        arch_family == modes.AscendFamily.A5
        and serving.deployment_role != modes.DeploymentRole.PD_PREFILL.value
        and quant.activation_dtype == DTypeCode.BF16
        and _is_structural_v41_latent_mqa(model_spec.layer_plans)
    ):
        for layer in model_spec.layer_plans:
            local_q_heads = layer.num_heads // max(1, parallel.tp)
            if local_q_heads < 64 or local_q_heads % 16 != 0:
                raise ModelingError(
                    f"mqsmla_head_geometry_unsupported:mqsmla_local_q_heads={local_q_heads}:requires_n1_ge_64_aligned_16"
                )
    if workload.recompute_scheduler_enable is True and serving.deployment_role != modes.DeploymentRole.PD_DECODE.value:
        raise ModelingError(f"recompute_scheduler_enable_requires_pd_decode:role={serving.deployment_role}")
    shards_body = any(
        key.strip().lower() in _BODY_SCOPED_TP_KEYS and width > 1
        for key, width in parallel.scoped_tp
    )
    if shards_body and capture.capture_mode != modes.CaptureMode.EAGER.value:
        recomp_active = (
            workload.recompute_scheduler_enable is True
            or (workload.recompute_scheduler_enable is UNSET and serving.deployment_role == modes.DeploymentRole.PD_DECODE.value)
        )
        if not recomp_active:
            raise ModelingError("ascend_config_rejected:3c:Graph-only fine-grained TP requires recompute_scheduler_enable=true")
    if speculation.recover_ssm and serving.pd_kv_transfer.strip():
        conn = serving.pd_kv_transfer.strip()
        if traits.has_gdn and conn not in _GDN_RECOVERSSM_ALLOWED_PD_CONNECTORS:
            raise ModelingError(f"recover_ssm_topology_ineligible:gdn_recoverssm_unsupported_kv_connector:{conn}")
        if traits.has_kda and speculation.method == modes.Speculator.DSPARK.value and conn not in _KDA_DSPARK_ALLOWED_PD_CONNECTORS:
            raise ModelingError(f"recover_ssm_topology_ineligible:kda_dspark_unsupported_kv_connector:{conn}")
    if (
        stack_profile.track == modes.StackRelease.RC1.value
        and stack_profile.allows_optional_fusions
        and not parallel.shared_expert_dp
        and parallel.tp > 1
        and quant.weight_dtype in {DTypeCode.INT8, DTypeCode.INT4}
        and quant.quant_activation_dtype == DTypeCode.INT8
    ):
        for plan in model_spec.layer_plans:
            if plan.num_shared_experts > 0 and plan.shared_intermediate_size > 0 and plan.shared_intermediate_size % parallel.tp == 0:
                gate_width = 2 * (plan.shared_intermediate_size // parallel.tp)
                if gate_width % _SHARED_SWIGLU_ALIGNMENT:
                    raise ModelingError(
                        f"NGP#17:dequant_swiglu_quant_v2_lastdim_alignment:{_RC1_ALIGNMENT_PIN}:"
                        f"lastdim={gate_width}:requires_multiple_of_{_SHARED_SWIGLU_ALIGNMENT}"
                    )


def resolve_scenario(
    spec: SimulationSpec,
    *,
    launch_receipt: Maybe[CompositionReceipt] = UNSET,
    enforce_production_admission: bool = False,
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION,
    pre_resolved_model: Maybe[ModelSpec] = UNSET,
) -> ResolvedScenario:
    """Resolve the unique model source before solving deployment mechanisms."""
    bound = Slot.of(pre_resolved_model) if is_set(pre_resolved_model) else EMPTY_SLOT
    return _resolve_scenario(
        spec, bound, launch_receipt=launch_receipt,
        enforce_production_admission=enforce_production_admission, gpu_memory_utilization=gpu_memory_utilization,
        apply_expert_to_bound=is_set(pre_resolved_model),
    )


def resolve_bound_scenario(
    spec: SimulationSpec, model: ModelSpec, *, sfa_dcp_force_tmajor_restore: bool = False,
) -> ResolvedScenario:
    """Consume an already bound model without looking it up by its display name."""
    if spec.model != model.name or is_set(spec.model_config) or spec.expert != ExpertOverrides():
        raise ModelingError("bound_model_conflicting_source")
    return _resolve_scenario(
        spec, Slot.of(model), launch_receipt=UNSET,
        enforce_production_admission=spec.admission_tier == modes.AdmissionTier.CERTIFIED_SHIPPING.value,
        gpu_memory_utilization=DEFAULT_GPU_MEMORY_UTILIZATION,
        sfa_dcp_force_tmajor_restore=sfa_dcp_force_tmajor_restore,
    )


def _resolve_scenario(
    spec: SimulationSpec, bound_model: Slot[ModelSpec], *,
    launch_receipt: Maybe[CompositionReceipt], enforce_production_admission: bool,
    gpu_memory_utilization: float,
    apply_expert_to_bound: bool = False,
    sfa_dcp_force_tmajor_restore: bool = False,
) -> ResolvedScenario:
    """[Cohesive-Pipeline] Resolve a SimulationSpec into a verified ResolvedScenario."""
    if enforce_production_admission:
        spec.validate_admission_for_production()
    if not (0.0 < gpu_memory_utilization <= 1.0):
        raise invalid_value_error(
            "gpu_memory_utilization", gpu_memory_utilization,
            reason="gpu_memory_utilization must lie in (0, 1].",
            suggested_fix="Pass a fraction in (0.0, 1.0], e.g. 0.90.", code="SIM_RESOLVE_MEMORY_UTIL_INVALID",
        )

    resolved_entries: list[ResolvedFieldEntry] = []
    norm_entries: list[NormalizationEntry] = []

    if bound_model.present:
        model_spec = bound_model.value
        resolved_entries.append(ResolvedFieldEntry(
            "model", model_spec.name, "model_catalog" if apply_expert_to_bound else "explicit_caller",
            source_ref="" if apply_expert_to_bound else "case.model", raw_value=spec.model,
        ))
        if apply_expert_to_bound:
            model_spec = normalize_model(_apply_expert_model_overrides(model_spec, spec.expert, norm_entries))
    else:
        model_spec = _resolve_model_spec(spec, launch_receipt, resolved_entries, norm_entries)
    traits = extract_model_traits(model_spec)

    hardware = _resolve_hardware_binding(spec, resolved_entries)
    default_stack = modes.StackFramework.DIFFUSION_NATIVE.value if traits.is_diffusion else DEFAULT_STACK_ID
    stack_name = spec.env.stack if is_set(spec.env.stack) else default_stack
    stack_pin = _stack_pin_for_model(spec, model_spec)
    stack_profile = resolve_stack_profile(stack_name, stack_pin)
    resolved_entries.append(ResolvedFieldEntry(
        "env.stack_track", f"{stack_profile.stack_id}:{stack_profile.track}",
        "explicit_caller" if is_set(spec.env.stack_pin) else "stack_rule", source_ref=stack_profile.source_ref,
    ))

    parallel, par_res, par_norm = solve_parallel_topology(spec.parallel, hardware.num_devices, model_spec)
    if stack_profile.stack_id != modes.StackFramework.IDEAL_TARGET and parallel.dcp > 1:
        sfa_dcp_ok = traits.has_dsa_indexer and traits.cache_allocator == modes.CacheAllocator.PAIRED_SFA
        if parallel.dcp > parallel.tp or not (traits.has_mla or sfa_dcp_ok):
            raise UnsupportedDcpError("dcp_requires_mla_or_sfa_sparse_and_dcp_le_tp")
        if parallel.dcp_q_replicate and (traits.has_dsa_indexer or parallel.pcp > 1):
            parallel = replace(parallel, dcp_q_replicate=False)
            norm_entries.append(NormalizationEntry(
                "parallel.dcp_q_replicate", "true", "false",
                "Ascend Q replication requires dense MLA without prefill context parallelism.",
                "DCP_Q_REPLICATE_INELIGIBLE", "attention/context_parallel/common_cp.py:use_dcp_q_replicate",
            ))
    if not isinstance(sfa_dcp_force_tmajor_restore, bool):
        raise ModelingError("sfa_dcp_restore_flag_must_be_boolean")
    if sfa_dcp_force_tmajor_restore:
        if not traits.has_dsa_indexer or parallel.dcp <= 1 or parallel.tp <= 1:
            raise UnsupportedDcpError("sfa_dcp_restore_requires_sparse_query_gather")
        parallel = replace(parallel, sfa_dcp_force_tmajor_restore=True)
        resolved_entries.append(ResolvedFieldEntry(
            "parallel.sfa_dcp_force_tmajor_restore", "true", "explicit_caller",
            source_ref="attention/context_parallel/sfa_cp.py:_finish_dcp_packed_gather",
        ))
    resolved_entries.extend(par_res)
    norm_entries.extend(par_norm)

    speculation, sp_res, sp_norm = solve_speculation_geometry(traits, spec.speculation, stack_profile)
    resolved_entries.extend(sp_res)
    norm_entries.extend(sp_norm)

    model_spec, effective_opt = _resolve_ascend_quant_opt(
        spec.model,
        model_spec,
        spec.opt,
        norm_entries,
        allow_disk_quant_desc=not bound_model.present and not is_set(spec.model_config),
    )
    raw_q_tok = (effective_opt.quant if is_set(effective_opt.quant) else (model_spec.quantization or "")).strip().lower()
    raw_kv_tok = effective_opt.kv_cache_dtype.strip().lower() if is_set(effective_opt.kv_cache_dtype) else "auto"
    if (
        hardware.arch_family == modes.AscendFamily.A5
        and _is_structural_v41_latent_mqa(model_spec.layer_plans)
        and raw_kv_tok == modes.CacheFormat.AUTO
        and raw_q_tok and raw_q_tok not in {modes.Loader.NONE, DTypeCode.BF16, modes.FloatAlias.BF16, DTypeCode.FP16, modes.FloatAlias.FP16, DTypeCode.FP32, modes.ModelPrecision.W8A8C8, modes.ModelPrecision.W4A8C8}
    ):
        effective_opt = replace(effective_opt, kv_cache_dtype="fp8_e4m3")
    quant, q_res, q_norm = solve_quant_binding(model_spec, effective_opt, hardware.arch_family)
    quant = refine_quant_binding(model_spec, effective_opt, quant, hardware.arch_family)
    if stack_profile.stack_id != modes.StackFramework.IDEAL_TARGET:
        validated_model = model_spec
        if is_set(effective_opt.quant):
            eff_q = QuantSpec(
                name=quant.quant_method, weight_format=quant.weight_dtype,
                activation_format=quant.activation_dtype, expert_weight_format=quant.expert_weight_dtype,
                native_format=quant.activation_dtype, kv_dtype=quant.kv_cache_dtype, index_dtype=quant.indexer_kv_dtype,
            )
            req_q_method = quant.quant_method.strip().lower()
            declared_q_method = (
                req_q_method
                if (req_q_method.startswith("w4a16") or req_q_method == modes.ModelPrecision.COMPRESSED_TENSORS_W4A16)
                else ""
            )
            validated_model = replace(
                model_spec, quantization=quant.quant_method, weight_dtype=quant.weight_dtype, quant=Slot.of(eff_q),
                lowering_hints=replace(model_spec.lowering_hints, quant_method=declared_q_method, declared_quant_method=""),
            )
        validate_plane1_executable_model(
            validated_model,
            language_model_only=bool(spec.expert.language_model_only) if is_set(spec.expert.language_model_only) else False,
            infer_text_scope=True, effective_quant_class=stage_e_quant_class(validated_model),
            allow_unmerged_shipping=(spec.admission_tier == modes.AdmissionTier.COUNTERFACTUAL_HYPOTHESIS.value and not enforce_production_admission),
        )
        if any(
            str(plan.attention).lower() == modes.LayerAttention.KDA and plan.gate_rank > 0 and not plan.kda_beta_in_kernel
            for plan in model_spec.layer_plans
        ):
            raise ModelingError("kda_mixed_projection_requires_integral_equal_heads_and_full_rank_bf16_gate")
    resolved_entries.extend(q_res)
    norm_entries.extend(q_norm)

    block_geom, blk_res, blk_norm = solve_block_geometry(
        traits, spec.workload, stack_profile, speculation.proposal_tokens,
        model=model_spec, arch_family=hardware.arch_family, parallel=parallel,
        kv_cache_dtype=quant.kv_cache_dtype, recover_ssm=speculation.recover_ssm,
    )
    resolved_entries.extend(blk_res)
    norm_entries.extend(blk_norm)

    serving, srv_res, srv_norm = solve_serving_policy(traits, spec.workload)
    resolved_entries.extend(srv_res)
    norm_entries.extend(srv_norm)

    diffusion, diff_res = solve_diffusion_plan(model_spec, traits, spec.expert)
    resolved_entries.extend(diff_res)

    capture, cap_res, cap_norm = solve_capture_plan(
        effective_opt, spec.workload, stack_profile, speculation.verify_width,
    )
    if capture.capture_mode in {modes.CaptureMode.PIECEWISE, modes.CaptureMode.FULL_AND_PIECEWISE} and capture.piecewise_capture_buckets:
        pw_cap = max(capture.piecewise_capture_buckets)
        low_tiers = tuple(t for t in _LOW_PIECEWISE_TOKEN_TIERS if t <= pw_cap)
        if low_tiers:
            merged_pw = tuple(sorted(set(low_tiers) | set(capture.piecewise_capture_buckets)))
            capture = replace(capture, piecewise_capture_buckets=merged_pw)
    resolved_entries.extend(cap_res)
    norm_entries.extend(cap_norm)

    moe_comm, mc2_res, mc2_norm = solve_moe_comm_and_overlap(
        traits, effective_opt, parallel, spec.env, stack_profile, hardware.arch_family,
        num_experts=model_spec.num_experts, quant_method=quant.quant_method,
    )
    if (
        hardware.arch_family == modes.AscendFamily.A2
        and traits.is_moe
        and parallel.ep > 1
        and parallel.dp > 1
        and spec.opt.moe_comm_mode is UNSET
        and moe_comm.effective_fused_mc2 == FUSED_MC2_DISABLED
        and moe_comm.moe_comm_mode in {modes.Communication.AUTO, modes.Communication.ALLTOALL}
    ):
        moe_comm = replace(moe_comm, moe_comm_mode="allgather")
        mc2_res = tuple(
            replace(entry, value="allgather") if entry.field_path == "opt.moe_comm_mode" else entry
            for entry in mc2_res
        )
    resolved_entries.extend(mc2_res)
    norm_entries.extend(mc2_norm)

    if stack_profile.stack_id != modes.StackFramework.IDEAL_TARGET:
        _validate_shipping_scenario_contracts(
            model_spec, traits, stack_profile, parallel, quant, speculation, serving, capture, moe_comm, spec.workload,
            hardware.arch_family, spec.speculation, effective_opt, stack_pin, enforce_production_admission,
        )

    placement_model = model_spec
    if model_spec.engram.present:
        placement_model = resolve_checkpoint_model(
            model_spec, quant, spec.opt, arch_family=hardware.arch_family,
            stack_profile=stack_profile, speculation=speculation,
        )
    weight_layout = _compute_weight_layout(
        placement_model, parallel, quant, speculation, node_ranks=min(hardware.ranks_per_node, hardware.num_devices),
        engram_cpu_offload=_resolve_engram_offload(placement_model, spec.opt.engram_cpu_offload, resolved_entries),
    )
    capacity = _compute_capacity_envelope(model_spec, parallel, block_geom, quant, spec, gpu_memory_utilization)
    active_rules = _select_active_rules(traits, capture, moe_comm, speculation, hardware.arch_family)

    spec_digest = spec.spec_digest
    # A display name is insufficient for distinct in-memory models. Preserve
    # the public spec digest, bind the typed contract in the resolved digest.
    resolved_digest = _compute_resolved_digest(
        spec_digest=(
            canonical_sha256((spec_digest, model_spec))
            if bound_model.present or model_spec.engram.present else spec_digest
        ),
        model_name=model_spec.name, hardware=hardware, stack_profile=stack_profile,
        parallel=parallel, block_geom=block_geom, quant=quant, speculation=speculation, capture=capture,
        moe_comm=moe_comm, capacity=capacity, admission_tier=spec.admission_tier, serving=serving, diffusion=diffusion,
    )

    base_receipt = launch_receipt if is_set(launch_receipt) else CompositionReceipt()
    receipt = base_receipt.merge_with(
        resolved_fields=resolved_entries, normalizations=norm_entries, calibration_status=hardware.calibration_status,
        table_sha256=hardware.table_sha256, effective_table_sha256=hardware.effective_table_sha256,
        spec_digest=spec_digest, resolved_digest=resolved_digest, admission_tier=spec.admission_tier,
        warnings=hardware.calibration_status.warnings,
    )

    return ResolvedScenario(
        spec=spec, model_spec=model_spec, model_traits=traits, hardware=hardware,
        table_sha256=hardware.table_sha256, effective_table_sha256=hardware.effective_table_sha256,
        stack_profile=stack_profile, parallel=parallel, block_geometry=block_geom, quant=quant,
        speculation=speculation, capture=capture, moe_comm=moe_comm, weight_layout=weight_layout,
        capacity=capacity, active_rules=active_rules, spec_digest=spec_digest, resolved_digest=resolved_digest,
        receipt=receipt, admission_tier=spec.admission_tier, serving=serving, diffusion=diffusion,
    )


__all__ = [
    "DEFAULT_FALLBACK_MAX_MODEL_LEN",
    "DEFAULT_GPU_MEMORY_UTILIZATION",
    "CapacityEnvelope",
    "HardwarePrimitivesBinding",
    "ResolvedScenario",
    "WeightLayoutSummary",
    "resolve_scenario",
]
