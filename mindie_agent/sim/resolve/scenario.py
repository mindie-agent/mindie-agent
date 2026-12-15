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
from dataclasses import dataclass, field, replace
from pathlib import Path

from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.backends import ascend_profiles, resolve_ascend_sku
from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
    read_modelslim_description_file,
)
from mindie_agent.sim.catalog.expert_slots import (
    SP_MOE_PIPELINE_REASON,
    flashcomm1_pipeline_supported,
)
from mindie_agent.sim.catalog.loading import has_builtin_model, load_model, normalize_model
from mindie_agent.sim.catalog.model_validation import (
    stage_e_quant_class,
    validate_plane1_executable_model,
)
from mindie_agent.sim.catalog.npu_checkpoints import lookup_eco_tech_repo, normalize_model_key
from mindie_agent.sim.catalog.qwen4_components import is_qwen4_exp_ple
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue, Slot
from mindie_agent.sim.primitives import PrimitiveTable, load_primitives
from mindie_agent.sim.schema.checkpoint import _ABS_HOME_PREFIX_RE
from mindie_agent.sim.schema.common import ModelingError, UnsupportedDcpError
from mindie_agent.sim.schema.json_wire import encode_json
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan, LayerSequence, QuantSpec
from mindie_agent.sim.spec.diagnostics import invalid_value_error
from mindie_agent.sim.spec.overrides import UNSET, Maybe, is_set
from mindie_agent.sim.spec.receipt import (
    CalibrationBadge,
    CalibrationStatus,
    CompositionReceipt,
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

from .contracts import (
    SolvedDiffusionPlan,
    SolvedServingPolicy,
    layer_owns_token_kv,
    refine_quant_binding,
    solve_diffusion_plan,
    solve_serving_policy,
)
from .stack_rules import (
    DEFAULT_STACK_ID,
    DEFAULT_STACK_PIN,
    ArchFamilyId,
    StackProfileRule,
    TraitImplementationRule,
    lookup_trait_rules,
    resolve_stack_profile,
)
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


def _narrow_arch(raw: str, sku: str) -> ArchFamilyId:
    upper = raw.strip().upper()
    if upper == "A2":
        return "A2"
    if upper == "A3":
        return "A3"
    if upper == "A5":
        return "A5"
    raise invalid_value_error(
        "hardware.sku", sku,
        reason=f"Unsupported Ascend architecture family {raw!r} for SKU {sku!r}.",
        suggested_fix="Select an A2, A3, or A5 Ascend SKU.", code="SIM_RESOLVE_ARCH_UNSUPPORTED",
    )


def _default_ranks_per_node(arch: ArchFamilyId) -> int:
    if arch == "A3":
        return _DEFAULT_RANKS_PER_NODE_A3
    return _DEFAULT_RANKS_PER_NODE_A5 if arch == "A5" else _DEFAULT_RANKS_PER_NODE_A2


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
    arch_raw = profile.get("architecture")
    arch_family = _narrow_arch(str(arch_raw) if isinstance(arch_raw, str) else "", canonical_sku)

    try:
        table = load_primitives(table_sku)
    except ModelingError as exc:
        raise invalid_value_error(
            "hardware.sku", canonical_sku, reason=f"Failed to load verified L0 primitive table: {exc}",
            suggested_fix="Verify bundled primitive tables in mindie_agent/sim/_data/primitives/.",
            code="SIM_RESOLVE_PRIMITIVE_TABLE_FAILED",
        ) from exc

    device_raw = profile.get("device")
    device_map = device_raw if isinstance(device_raw, dict) else {}
    raw_mem = device_map.get("memory_bytes")
    fp = table.provenance.silicon_fingerprint
    if derived_entry is not None:
        hbm_bytes = derived_entry["memory_bytes"]
        aic_count = derived_entry["aic_count"]
        aiv_count = (fp.aiv_count * aic_count) // max(1, fp.aic_count)
    else:
        hbm_bytes = int(raw_mem) if isinstance(raw_mem, int) and not isinstance(raw_mem, bool) else fp.hbm_gib * (1024 ** 3)
        aic_count, aiv_count = fp.aic_count, fp.aiv_count
    ranks_per_node = spec.hardware.ranks_per_node if is_set(spec.hardware.ranks_per_node) else _default_ranks_per_node(arch_family)

    total_prims = len(table.primitives)
    cal_prims = sum(1 for cell in table.primitives.values() if cell.status == "calibrated")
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


def _apply_expert_model_overrides(
    model: ModelSpec,
    expert: ExpertOverrides,
    norms: list[NormalizationEntry],
) -> ModelSpec:
    updated = model
    if is_set(expert.layers) and expert.layers != updated.layers:
        base_plans = updated.layer_plans
        new_plans = LayerSequence.from_layers(
            replace(
                bp,
                index=idx,
                kv_owner_layer_id=idx if bp.kv_owner_layer_id == bp.index else bp.kv_owner_layer_id,
                index_k_owner_layer_id=(
                    idx if (bp.owns_index_k or bp.index_k_owner_layer_id == bp.index) else bp.index_k_owner_layer_id
                ),
            )
            for idx in range(expert.layers)
            for bp in (base_plans[idx % len(base_plans)],)
        )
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
    if is_set(expert.n_routed_experts) or is_set(expert.num_experts_per_tok):
        new_exp = expert.n_routed_experts if is_set(expert.n_routed_experts) else updated.num_experts
        new_topk = expert.num_experts_per_tok if is_set(expert.num_experts_per_tok) else updated.top_k
        new_plans = LayerSequence.from_layers(
            replace(plan, num_experts=new_exp, top_k=new_topk) if plan.num_experts > 0 else plan
            for plan in updated.layer_plans
        )
        updated = replace(updated, num_experts=new_exp, top_k=new_topk, layer_plans=new_plans)
    return updated


def _layer_param_counts(
    plan: LayerPlan,
    hidden: int,
    parallel: SolvedParallelTopology,
) -> tuple[int, int, int, int]:
    """Return ``(dense_total, dense_rank, routed_total, routed_rank)`` params for one body layer."""
    tp = parallel.tp
    if plan.attention == "mla":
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


def _compute_weight_layout(
    model: ModelSpec,
    parallel: SolvedParallelTopology,
    quant: SolvedQuantBinding,
    speculation: SolvedSpeculationGeometry,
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
    if speculation.method != "none" and layer_rank_bytes:
        draft_bytes = layer_rank_bytes[-1]

    per_stage = tuple(stage_bytes)
    return WeightLayoutSummary(
        total_body_params=total_body_params, per_rank_weight_bytes=sum(per_stage),
        per_stage_weight_bytes=per_stage, max_stage_weight_bytes=max(per_stage, default=0),
        draft_weight_bytes=draft_bytes, weight_dtype=quant.weight_dtype,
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
                    if plan.attention == "mla":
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
    if traits.cache_allocator == "paired_sfa":
        rules.extend(lookup_trait_rules("cache", "paired_sfa", arch_family))
    else:
        rules.extend(lookup_trait_rules("cache", "paged_kv", arch_family))
    if capture.capture_mode != "eager":
        rules.extend(lookup_trait_rules("capture", capture.capture_mode, arch_family))
    if moe_comm.multistream_shared_expert:
        rules.extend(lookup_trait_rules("overlap", "mso_shared_expert", arch_family))
    if speculation.method == "mtp" and speculation.proposal_tokens > 0:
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


def _resolve_model_spec(
    raw_model: str, launch_receipt: Maybe[CompositionReceipt], norm_entries: list[NormalizationEntry],
) -> ModelSpec:
    if has_builtin_model(raw_model):
        return load_model(raw_model)
    candidate_path = Path(raw_model).expanduser()
    if candidate_path.exists():
        loaded = load_model(raw_model)
        safe_name = _sanitize_model_name(loaded.name, candidate_path)
        return loaded if loaded.name == safe_name else replace(loaded, name=safe_name)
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
        return replace(
            loaded,
            quantization=qspec.name or loaded.quantization,
            weight_dtype=qspec.weight_format or loaded.weight_dtype,
            kv_dtype=eff_kv,
            quant=Slot.of(qspec),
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
            return matched
    return load_model(raw_model)


def _resolve_ascend_quant_opt(
    raw_model: str, model_spec: ModelSpec, opt: OptimizationSpec, norm_entries: list[NormalizationEntry],
) -> OptimizationSpec:
    if not is_set(opt.quant) or opt.quant.strip().lower() != "ascend":
        return opt
    model_path = Path(raw_model).expanduser()
    if model_path.exists():
        base_dir = model_path if model_path.is_dir() else model_path.parent
        desc_path = base_dir / "quant_model_description.json"
        if desc_path.is_file():
            qmap = read_modelslim_description_file(desc_path, checkpoint_id=f"local/{base_dir.name or model_spec.name}")
            qspec = quant_spec_from_checkpoint_map(qmap)
            eff_q = qspec.name.strip().lower() or model_spec.quantization or model_spec.weight_dtype
            norm_entries.append(NormalizationEntry(
                field_path="opt.quant", requested_value="ascend", effective_value=eff_q,
                reason="Resolved --quantization ascend from local quant_model_description.json.",
                rule_id="RESOLVE_ASCEND_QUANT_DESCRIPTION", source_ref="quant_model_description.json",
            ))
            return replace(opt, quant=eff_q, kv_cache_dtype=opt.kv_cache_dtype if is_set(opt.kv_cache_dtype) else (qspec.kv_dtype or UNSET))
    default_q = (model_spec.quantization or model_spec.weight_dtype).strip()
    if not default_q:
        raise ModelingError("model_quant_declaration_missing")
    norm_entries.append(NormalizationEntry(
        field_path="opt.quant", requested_value="ascend", effective_value=default_q,
        reason=f"vLLM-Ascend --quantization ascend selects backend loader; without local quant_model_description.json, normalized to model default {default_q!r}.",
        rule_id="RESOLVE_ASCEND_QUANT_BACKEND_DEFAULT", source_ref="opt.quant",
    ))
    return replace(opt, quant=UNSET)


def _is_structural_v41_latent_mqa(layers: LayerSequence) -> bool:
    """Detect latent-MQA + gated-ring window-compressed models from structural LayerPlan fields (AG014-safe)."""
    if not layers:
        return False
    return any(layer.compressor_kind == "gated_ring" for layer in layers) and all(
        layer.attention == "mla"
        and layer.mla_variant == "latent_mqa"
        and layer.cache_kind == "window_compressed"
        and layer.head_dim == 512
        and layer.qk_rope_head_dim == 64
        and (not layer.compress_ratio or layer.compressor_kind == "gated_ring")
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
        has_kda_hc = any(p.attention == "kda" and p.hc_mult > 1 for p in model_spec.layer_plans)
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
        (quant.weight_dtype in {"fp8", "fp8_e4m3"} and quant.expert_weight_dtype == "mxfp4")
        or quant.quant_method.strip().lower() in {"w4a8_mxfp", "mxfp8_mxfp4", "fp8_dynamic+mxfp4_experts"}
    )
    if (
        enforce_production_admission
        and parallel.dcp > 1
        and traits.cache_allocator == "paired_sfa"
        and traits.has_dsa_indexer
        and traits.has_kda
        and mixed_mx
        and quant.kv_cache_dtype.strip().lower() not in {"int8", "c8", "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2"}
    ):
        raise ModelingError(
            f"NGP#19:paired_sfa_dcp_requires_native_c8_or_fp8_kv:{quant.kv_cache_dtype}:dcp={parallel.dcp}"
        )
    if (
        arch_family == "A5"
        and serving.deployment_role != "pd_prefill"
        and quant.activation_dtype == "bf16"
        and _is_structural_v41_latent_mqa(model_spec.layer_plans)
    ):
        for layer in model_spec.layer_plans:
            local_q_heads = layer.num_heads // max(1, parallel.tp)
            if local_q_heads < 64 or local_q_heads % 16 != 0:
                raise ModelingError(
                    f"mqsmla_head_geometry_unsupported:mqsmla_local_q_heads={local_q_heads}:requires_n1_ge_64_aligned_16"
                )
    if workload.recompute_scheduler_enable is True and serving.deployment_role != "pd_decode":
        raise ModelingError(f"recompute_scheduler_enable_requires_pd_decode:role={serving.deployment_role}")
    shards_body = any(
        key.strip().lower() in _BODY_SCOPED_TP_KEYS and width > 1
        for key, width in parallel.scoped_tp
    )
    if shards_body and capture.capture_mode != "eager":
        recomp_active = (
            workload.recompute_scheduler_enable is True
            or (workload.recompute_scheduler_enable is UNSET and serving.deployment_role == "pd_decode")
        )
        if not recomp_active:
            raise ModelingError("ascend_config_rejected:3c:Graph-only fine-grained TP requires recompute_scheduler_enable=true")
    if speculation.recover_ssm and serving.pd_kv_transfer.strip():
        conn = serving.pd_kv_transfer.strip()
        if traits.has_gdn and conn not in _GDN_RECOVERSSM_ALLOWED_PD_CONNECTORS:
            raise ModelingError(f"recover_ssm_topology_ineligible:gdn_recoverssm_unsupported_kv_connector:{conn}")
        if traits.has_kda and speculation.method == "dspark" and conn not in _KDA_DSPARK_ALLOWED_PD_CONNECTORS:
            raise ModelingError(f"recover_ssm_topology_ineligible:kda_dspark_unsupported_kv_connector:{conn}")
    if (
        stack_profile.track == "rc1"
        and stack_profile.allows_optional_fusions
        and not parallel.shared_expert_dp
        and parallel.tp > 1
        and quant.weight_dtype in {"int8", "int4"}
        and quant.quant_activation_dtype == "int8"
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
) -> ResolvedScenario:
    """Resolve static deployment facts once from ``SimulationSpec`` for reuse across steps."""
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

    try:
        model_spec = _resolve_model_spec(spec.model, launch_receipt, norm_entries)
    except ModelingError as exc:
        raise invalid_value_error(
            "model", spec.model, reason=str(exc),
            suggested_fix="Provide a registered catalog model key or path to a HuggingFace config.json.",
            code="SIM_RESOLVE_MODEL_UNKNOWN",
        ) from exc
    resolved_entries.append(ResolvedFieldEntry("model", model_spec.name, "model_catalog", raw_value=spec.model))
    model_spec = normalize_model(_apply_expert_model_overrides(model_spec, spec.expert, norm_entries))
    traits = extract_model_traits(model_spec)

    hardware = _resolve_hardware_binding(spec, resolved_entries)
    stack_name = spec.env.stack if is_set(spec.env.stack) else DEFAULT_STACK_ID
    stack_pin = spec.env.stack_pin if is_set(spec.env.stack_pin) else DEFAULT_STACK_PIN
    stack_profile = resolve_stack_profile(stack_name, stack_pin)
    resolved_entries.append(ResolvedFieldEntry(
        "env.stack_track", f"{stack_profile.stack_id}:{stack_profile.track}",
        "explicit_caller" if is_set(spec.env.stack_pin) else "stack_rule", source_ref=stack_profile.source_ref,
    ))

    parallel, par_res, par_norm = solve_parallel_topology(spec.parallel, hardware.num_devices, model_spec)
    if stack_profile.stack_id != "ideal_target" and parallel.dcp > 1:
        sfa_dcp_ok = traits.has_dsa_indexer and traits.cache_allocator == "paired_sfa"
        if parallel.dcp > parallel.tp or not (traits.has_mla or sfa_dcp_ok):
            raise UnsupportedDcpError("dcp_requires_mla_or_sfa_sparse_and_dcp_le_tp")
    resolved_entries.extend(par_res)
    norm_entries.extend(par_norm)

    speculation, sp_res, sp_norm = solve_speculation_geometry(traits, spec.speculation, stack_profile)
    resolved_entries.extend(sp_res)
    norm_entries.extend(sp_norm)

    effective_opt = _resolve_ascend_quant_opt(spec.model, model_spec, spec.opt, norm_entries)
    raw_q_tok = (effective_opt.quant if is_set(effective_opt.quant) else (model_spec.quantization or "")).strip().lower()
    raw_kv_tok = effective_opt.kv_cache_dtype.strip().lower() if is_set(effective_opt.kv_cache_dtype) else "auto"
    if (
        hardware.arch_family == "A5"
        and _is_structural_v41_latent_mqa(model_spec.layer_plans)
        and raw_kv_tok == "auto"
        and raw_q_tok not in {"", "none", "bf16", "bfloat16", "fp16", "float16", "fp32", "w8a8c8", "w4a8c8"}
    ):
        effective_opt = replace(effective_opt, kv_cache_dtype="fp8_e4m3")
    quant, q_res, q_norm = solve_quant_binding(model_spec, effective_opt, hardware.arch_family)
    quant = refine_quant_binding(model_spec, effective_opt, quant, hardware.arch_family)
    if stack_profile.stack_id != "ideal_target":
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
                if (req_q_method.startswith("w4a16") or req_q_method == "compressed_tensors_w4a16")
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
            allow_unmerged_shipping=(spec.admission_tier == "counterfactual_hypothesis" and not enforce_production_admission),
        )
        if any(
            str(plan.attention).lower() == "kda" and plan.gate_rank > 0 and not plan.kda_beta_in_kernel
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
    if capture.capture_mode in {"piecewise", "full_and_piecewise"} and capture.piecewise_capture_buckets:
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
        hardware.arch_family == "A2"
        and traits.is_moe
        and parallel.ep > 1
        and parallel.dp > 1
        and spec.opt.moe_comm_mode is UNSET
        and moe_comm.effective_fused_mc2 == FUSED_MC2_DISABLED
        and moe_comm.moe_comm_mode == "alltoall"
    ):
        moe_comm = replace(moe_comm, moe_comm_mode="allgather")
        mc2_res = tuple(
            replace(entry, value="allgather") if entry.field_path == "opt.moe_comm_mode" else entry
            for entry in mc2_res
        )
    resolved_entries.extend(mc2_res)
    norm_entries.extend(mc2_norm)

    if stack_profile.stack_id != "ideal_target":
        _validate_shipping_scenario_contracts(
            model_spec, traits, stack_profile, parallel, quant, speculation, serving, capture, moe_comm, spec.workload,
            hardware.arch_family, spec.speculation, effective_opt, stack_pin, enforce_production_admission,
        )

    weight_layout = _compute_weight_layout(model_spec, parallel, quant, speculation)
    capacity = _compute_capacity_envelope(model_spec, parallel, block_geom, quant, spec, gpu_memory_utilization)
    active_rules = _select_active_rules(traits, capture, moe_comm, speculation, hardware.arch_family)

    spec_digest = spec.spec_digest
    resolved_digest = _compute_resolved_digest(
        spec_digest=spec_digest, model_name=model_spec.name, hardware=hardware, stack_profile=stack_profile,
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
