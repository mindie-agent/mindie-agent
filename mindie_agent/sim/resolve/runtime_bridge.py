# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strongly-typed L2 bridge from ``ResolvedScenario``/``ResolvedStep`` to backend contracts.

[Role] Map clean-sheet ``ResolvedScenario`` and ``ResolvedStep`` records directly
  into backend ``Case``, ``Software``, ``StepRequest``, ``ScenarioContract``,
  ``RuntimeQuantPlan``, ``StackLoweringPlan``, and ``PrimitiveTable`` contracts
  with zero ``dict <-> Case`` round-trips, and expose the L2 built-in
  ``register_stack_hooks`` bootstrap entry point.
[Invariants] Strictly L2 (imports only L0..L2); AG017 canonical owner of
  ``StackLoweringPlan`` construction; zero model-name branching (AG014);
  zero legacy ``stacks/`` or ``compose/`` imports.
[Timeouts & Locks] Pure in-memory contract construction; no I/O or locks.
[Side-Effect Policy] Returns immutable frozen dataclasses without mutating inputs.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.contracts.ir.spine import LinearShardingRole
from mindie_agent.contracts.stage_e_admission import (
    CertificationStatus,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS
from mindie_agent.sim.catalog.checkpoint_reader import (
    _SUPPORTED_HF_QUANT_METHODS,
    curated_default_rows,
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.companion_drafts import (
    COMPANION_DRAFTS,
    MLA_COMPANION_PROFILES,
    CompanionDraft,
)
from mindie_agent.sim.catalog.draft import declared_draft_for_method
from mindie_agent.sim.catalog.hf_config import exact_quant_preset
from mindie_agent.sim.catalog.kimi import kimi_dspark_for_checkpoint
from mindie_agent.sim.catalog.loading import normalize_model
from mindie_agent.sim.hardware_derivation import derive_hardware_sku
from mindie_agent.sim.ir.bindings import DEFAULT_HCCL_BUFFSIZE_MIB, DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.cache_abi import CachePlaneABI, CacheStateABI
from mindie_agent.sim.ir.feature_plan import (
    CapturedExecutionMode,
    ResolvedMoeComm,
    SpeculativeDraftMode,
    StageEAdmissionModeKind,
)
from mindie_agent.sim.ir.linear_sharding import EMPTY_LINEAR_SHARDING, LinearShardingPlan
from mindie_agent.sim.ir.stack_protocol import ServingStackAdapter
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.primitives.loader import ANALYTICAL_TRANSFER_SOURCES, load_primitives
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.checkpoint import (
    CacheQuantRule,
    CheckpointOrigin,
    CheckpointProvenance,
    CheckpointQuantMap,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec, RequestSpec, WorkloadSpec
from mindie_agent.sim.schema.model_types import AuxiliarySpec, NativeKeypoolCallerSpec, QuantSpec
from mindie_agent.sim.schema.operators import KernelReadiness, TensorPrecisionABI
from mindie_agent.sim.schema.parallel import ParallelSpec as SchemaParallelSpec
from mindie_agent.sim.schema.parallel import right_padded_sequence_parallel
from mindie_agent.sim.schema.runtime_contracts import (
    Case,
    ProviderPackageDeclaration,
    RuntimeAdmissionPolicy,
    RuntimeEnvironmentDeclaration,
    RuntimeShardingOverrides,
    RuntimeSpeculativeInput,
    RuntimeStackContext,
    Software,
)
from mindie_agent.sim.schema.runtime_evidence import ScopedTpOverride
from mindie_agent.sim.schema.runtime_receipt import (
    SingleSpineContractReceipt,
    SpineRequestedOptions,
)
from mindie_agent.sim.schema.scenario_contracts import (
    ConcurrencyLimits,
    DeploymentMode,
    ReadyStateAssumption,
    ScenarioContract,
)
from mindie_agent.sim.schema.scenario_tradeoffs import OptimizationMode
from mindie_agent.sim.schema.speculative import SpeculativeSpec as SchemaSpeculativeSpec
from mindie_agent.sim.schema.stack_admission import (
    CaptureMode,
    RewriteTrack,
    StackTrack,
    WorkloadDomain,
    WorkUnitKind,
)
from mindie_agent.sim.schema.stack_contracts import (
    CaptureBucketRule,
    LaunchConfigIngress,
    ResolvedStackOptions,
    RuntimeQuantPlan,
    RuntimeStackAdapter,
    StackHooks,
    StackLoweringPlan,
    StackRuntimePolicy,
    StackValue,
    compute_model_checkpoint_fingerprint,
    load_five_tuple_ledger,
    resolve_checkpoint_cache_abis,
)
from mindie_agent.sim.schema.stack_quant import (
    PreparedWeightSpec,
    resolve_checkpoint_tensor_abi,
    resolve_synthetic_preset_tag,
)
from mindie_agent.sim.schema.stack_scheduling import PdKvTransferSpec, SchedulingContract
from mindie_agent.sim.schema.step import Phase, StepRequest
from mindie_agent.sim.schema.workload import RequestView, SpeculativeWorkloadPolicy
from mindie_agent.sim.spec.overrides import is_set, resolve_or

from .scenario import ResolvedScenario
from .stack_rules import (
    DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    DEFAULT_STACK_ID,
    STACK_PROFILE_RULES,
    normalize_stack_id,
)
from .stack_solvers import (
    Qwen4ExpLengthSyncDecision,
    SolvedForceEplbPlan,
    solve_force_eplb_plan,
    solve_qwen4_exp_length_sync_for_scenario,
)
from .step import ResolvedStep

_BLOCK_DRAFT_METHODS: Final[frozenset[str]] = frozenset({"dspark", "dflash", "dflash2"})
_CAPTURE_MODE_TO_SCHEMA: Final[Mapping[str, CaptureMode]] = MappingProxyType({
    "none": "none", "eager": "none", "piecewise": "piecewise",
    "full": "full", "full_decode_only": "full", "full_and_piecewise": "full_and_piecewise",
})
_CAPTURE_MODE_TO_RUNTIME: Final[Mapping[str, tuple[str, CapturedExecutionMode]]] = MappingProxyType({
    "none": ("none", "NONE"), "eager": ("none", "NONE"), "piecewise": ("piecewise", "PIECEWISE"),
    "full": ("full", "DECODE_ONLY_GRAPH_CAPTURE"),
    "full_decode_only": ("full", "DECODE_ONLY_GRAPH_CAPTURE"),
    "full_and_piecewise": ("piecewise", "FULL_AND_PIECEWISE"),
})
_WIRE_CAPTURE_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "NONE": "EAGER", "EAGER": "EAGER", "PIECEWISE": "PIECEWISE", "FULL": "FULL",
    "FULL_DECODE_ONLY": "DECODE_ONLY_GRAPH_CAPTURE",
    "DECODE_ONLY_GRAPH_CAPTURE": "DECODE_ONLY_GRAPH_CAPTURE",
    "FULL_AND_PIECEWISE": "FULL_AND_PIECEWISE",
})
_DEFAULT_CANN_BY_ARCH: Final[Mapping[str, str]] = MappingProxyType({"A2": "9.3", "A3": "9.3", "A5": "9.3"})
_REPLICA_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:iter_)?r|rep|replica|dp|capacity)(\d+)[_:-]|^(?:decode|prefill|verify|denoise|req):(\d+)(?::|$)"
)
_SCOPED_LINEAR_ROLES: Final[Mapping[str, tuple[LinearShardingRole, ...]]] = MappingProxyType({
    "attention_input": (LinearShardingRole.ATTENTION_INPUT,), "qkv_tp": (LinearShardingRole.ATTENTION_INPUT,),
    "qkv": (LinearShardingRole.ATTENTION_INPUT,),
    "qkv_iproj_tp": (LinearShardingRole.ATTENTION_INPUT,),
    "qkv_iproj_tensor_parallel_size": (LinearShardingRole.ATTENTION_INPUT,),
    "g_proj_tp": (LinearShardingRole.ATTENTION_INPUT,), "gproj_tp": (LinearShardingRole.ATTENTION_INPUT,),
    "gproj_tensor_parallel_size": (LinearShardingRole.ATTENTION_INPUT,),
    "gate_tp": (LinearShardingRole.ATTENTION_INPUT,),
    "gate_tensor_parallel_size": (LinearShardingRole.ATTENTION_INPUT,),
    "attention_output": (LinearShardingRole.ATTENTION_OUTPUT,),
    "o_proj_tp": (LinearShardingRole.ATTENTION_OUTPUT,), "o_proj": (LinearShardingRole.ATTENTION_OUTPUT,),
    "oproj_tp": (LinearShardingRole.ATTENTION_OUTPUT,),
    "oproj_tensor_parallel_size": (LinearShardingRole.ATTENTION_OUTPUT,),
    "o_proj_tensor_parallel_size": (LinearShardingRole.ATTENTION_OUTPUT,),
    "attention": (LinearShardingRole.ATTENTION_INPUT, LinearShardingRole.ATTENTION_OUTPUT),
    "attn": (LinearShardingRole.ATTENTION_INPUT, LinearShardingRole.ATTENTION_OUTPUT),
    "dense_mlp": (LinearShardingRole.DENSE_MLP,), "mlp": (LinearShardingRole.DENSE_MLP,),
    "mlp_tp": (LinearShardingRole.DENSE_MLP,), "mlp_tensor_parallel_size": (LinearShardingRole.DENSE_MLP,),
    "ffn": (LinearShardingRole.DENSE_MLP,),
    "shared_expert": (LinearShardingRole.SHARED_EXPERT,), "shared_expert_tp": (LinearShardingRole.SHARED_EXPERT,),
    "shared_expert_tensor_parallel_size": (LinearShardingRole.SHARED_EXPERT,),
    "linear_attention": (LinearShardingRole.LINEAR_ATTENTION,), "gdn": (LinearShardingRole.LINEAR_ATTENTION,),
    "kda": (LinearShardingRole.LINEAR_ATTENTION,), "logits": (LinearShardingRole.LOGITS,),
})
_EMBED_TP_KEYS: Final[frozenset[str]] = frozenset({
    "embedding_tp", "embed_tp", "embed_tp_size", "embedding",
    "embedding_tensor_parallel_size", "embed_tensor_parallel_size",
})
_LMHEAD_TP_KEYS: Final[frozenset[str]] = frozenset({
    "lmhead_tp", "lm_head_tp", "lmhead_tp_size", "lm_head", "lmhead",
    "lmhead_tensor_parallel_size", "lm_head_tensor_parallel_size",
})
_OPROJ_TP_KEYS: Final[frozenset[str]] = frozenset({
    "o_proj_tp", "o_proj", "oproj_tp", "oproj_tensor_parallel_size", "o_proj_tensor_parallel_size", "attention_output",
})
_MLP_TP_KEYS: Final[frozenset[str]] = frozenset({
    "mlp_tp", "mlp", "mlp_tensor_parallel_size", "dense_mlp", "ffn",
})
_GPROJ_TP_KEYS: Final[frozenset[str]] = frozenset({
    "g_proj_tp", "gproj_tp", "gproj_tensor_parallel_size", "gate_tp", "gate_tensor_parallel_size",
})
_QKV_IPROJ_TP_KEYS: Final[frozenset[str]] = frozenset({"qkv_iproj_tp", "qkv_iproj_tensor_parallel_size"})
_SHARED_EXPERT_TP_KEYS: Final[frozenset[str]] = frozenset({
    "shared_expert_tp", "shared_expert_tensor_parallel_size", "shared_expert",
})
_UNQUANT_TOKENS: Final[frozenset[str]] = frozenset({"", "none", "auto", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_QUANT_PRESET_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "hf_fp8_block": "fp8", "fp8_block": "fp8", "fp8_e4m3": "fp8", "fp8_e4m3fn": "fp8",
    "mxfp8_w8a8": "mxfp8", "mxfp8_dynamic": "mxfp8", "modelopt_mxfp8": "mxfp8",
    "w8a8_dyn": "w8a8_dynamic", "w8a8_pertoken": "w8a8_dynamic",
})
_CHECKPOINT_QUANT_TAG_ALIASES: Final[Mapping[str, tuple[str, str]]] = MappingProxyType({
    "HF_FP8_BLOCK": ("FP8_BLOCK", "FP8_BLOCK"), "FP8_E4M3FN": ("FP8_E4M3", "FP8_E4M3"),
    "W8A8_STATIC": ("W8A8", "W8A8"), "W8A8C8": ("W8A8", "W8A8"),
    "W8A8_DYN": ("W8A8_DYNAMIC", "W8A8_DYNAMIC"), "W8A8_PERTOKEN": ("W8A8_DYNAMIC", "W8A8_DYNAMIC"),
    "W8A8+W8A8_DYNAMIC": ("W8A8", "W8A8_DYNAMIC"), "W8A8+W4A8_DYNAMIC": ("W8A8", "W4A8_DYNAMIC"),
    "W8A8_DYNAMIC+W4A8_DYNAMIC": ("W8A8_DYNAMIC", "W4A8_DYNAMIC"),
    "W4A8C8": ("W8A8_DYNAMIC", "W4A8_DYNAMIC"), "MXFP8_W8A8": ("W8A8_MXFP8", "W8A8_MXFP8"),
    "MODELOPT_MXFP8": ("W8A8_MXFP8", "W8A8_MXFP8"),
    "W8A8_MXFP8+W4A4_MXFP4": ("W8A8_MXFP8", "W4A4_MXFP4"),
    "W8A8_MXFP8+W4A8_MXFP": ("W8A8_MXFP8", "W4A8_MXFP"),
    "FP8_DYNAMIC+MXFP4_EXPERTS": ("FP8_DYNAMIC", "W4A8_MXFP"),
    "HIFP8": ("FP8_DYNAMIC", "FP8_DYNAMIC"), "HIFLOAT8": ("FP8_DYNAMIC", "FP8_DYNAMIC"),
})
_EXTRA_COMPANION_BY_GEOMETRY: Final[Mapping[tuple[str, int], tuple[str, CompanionDraft]]] = MappingProxyType({
    ("eagle3", 3072): (
        "published/eagle3-h3072",
        CompanionDraft("eagle3", 1, 3072, 8192, 24, 8, 128, 32000, 196608, target_layers=(1, 30, 58)),
    ),
})
_EMPTY_JSON: Final[Mapping[str, JsonValue]] = MappingProxyType({})
_EMPTY_SOURCE_INDEX: Final[Mapping[str, SourceRef]] = MappingProxyType({})
_SPEC_METHOD_TO_DRAFT_MODE: Final[Mapping[str, SpeculativeDraftMode]] = MappingProxyType({
    "mtp": "mtp", "eagle": "eagle", "eagle3": "eagle3", "dflash": "dflash",
    "dflash2": "dflash2", "dspark": "dspark", "ngram": "ngram", "draft_model": "draft_model",
})
_DYNAMIC_MOE_STACK_IDS: Final[frozenset[str]] = frozenset(
    p.stack_id for p in STACK_PROFILE_RULES.values()
    if p.allows_optional_fusions and "llm" in p.supported_domains
)
_VALID_REWRITE_CLASSES: Final[Mapping[str, KernelReadiness]] = MappingProxyType({
    "shipping": "shipping", "proposed_pr": "proposed_pr",
    "synthesized_target": "synthesized_target", "tiler_extension": "tiler_extension",
})
_VALID_REWRITE_TRACKS: Final[Mapping[str, RewriteTrack]] = MappingProxyType({
    "config": "config", "framework": "framework", "kernel_new": "kernel_new", "kernel_tune": "kernel_tune",
})
_POOL_PROJECTION_CATEGORIES: Final[tuple[str, str]] = ("indexer.pool_projection", "indexer.pool_gate")
_FP32_SCALE_BYTES: Final[int] = 4
_KV_CACHE_TAG_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "fp8_e4m3fn": "FP8_E4M3",
    "mx_fp8": "MXFP8",
    "mxfp8_e4m3": "MXFP8",
})
_LINEAR_CACHE_ATTN_KINDS: Final[frozenset[str]] = frozenset({
    "kda", "gdn", "mamba", "gla", "deltanet", "lightning", "retnet",
})
_CURATED_MATCHABLE_QUANTS: Final[frozenset[str]] = frozenset({
    "w8a8_dynamic", "w8a8_mxfp8", "mxfp8", "w4a4_mxfp4", "mxfp4", "w4a8_dynamic", "w4a8", "w4a8_mxfp",
})


def _curated_matches_explicit_quant(
    qmap: CheckpointQuantMap,
    raw_q_str: str,
    *,
    declared_preset: str,
) -> bool:
    mqt = qmap.model_quant_type.strip().lower()
    tags = frozenset(
        rule.raw_tag.strip().lower() for rule in qmap.rules if rule.raw_tag.strip().lower() not in {"", "float"}
    )
    if not tags:
        return False
    if raw_q_str == "w8a8_dynamic":
        return mqt == "w8a8_dynamic" and tags <= {"w8a8_dynamic"}
    if raw_q_str in {"w8a8_mxfp8", "mxfp8"}:
        return mqt == "w8a8_mxfp8" and tags <= {"w8a8_mxfp8"}
    if raw_q_str in {"w4a4_mxfp4", "mxfp4"}:
        return mqt == "w4a4_mxfp4" and "w4a4_mxfp4" in tags and tags <= {"w4a4_mxfp4", "w8a8_mxfp8"}
    if raw_q_str in {"w4a8_dynamic", "w4a8"}:
        return (
            mqt in {"w4a8_dynamic", "w4a8"}
            and "w4a8_dynamic" in tags
            and not (tags & {"w4a8_mxfp", "w8a8_mxfp8", "w4a4_mxfp4"})
        )
    if raw_q_str == "w4a8_mxfp":
        return (mqt == "w4a8_mxfp" or declared_preset == "w4a8_mxfp") and any(
            "mxfp" in tag or "w4a8" in tag for tag in tags
        )
    return False


def _match_curated_quant_checkpoint(
    model_name: str,
    raw_q_str: str,
    *,
    hw_family: str,
) -> Slot[CheckpointQuantMap]:
    """Match an explicit quant preset to the model's curated shipping checkpoint when exact."""
    canon_low = model_name.strip().lower()
    raw_low = raw_q_str.strip().lower()
    hw_low = hw_family.strip().lower()
    if not canon_low or raw_low not in _CURATED_MATCHABLE_QUANTS:
        return EMPTY_SLOT
    rows = [
        (hardware.strip().lower(), repo, preset.strip().lower(), opts)
        for model, hardware, repo, preset, opts in curated_default_rows()
        if model.strip().lower() == canon_low
    ]
    if not rows:
        return EMPTY_SLOT
    ordered = [row for row in rows if row[0] == hw_low] + [row for row in rows if row[0] != hw_low]
    seen: set[str] = set()
    for _, repo, preset, opts in ordered:
        candidates: list[tuple[str, str]] = [(repo, preset)]
        for key in ("w8a8_repo_id", "w4a8_repo_id"):
            alt_repo = opts.get(key)
            if isinstance(alt_repo, str) and alt_repo:
                candidates.append((alt_repo, ""))
        raw_alts = opts.get("alternatives")
        if isinstance(raw_alts, (list, tuple)):
            for alt_repo in raw_alts:
                if isinstance(alt_repo, str) and alt_repo:
                    candidates.append((alt_repo, ""))
        for cand_repo, decl_preset in candidates:
            if cand_repo in seen:
                continue
            seen.add(cand_repo)
            found = lookup_curated_checkpoint(cand_repo)
            if not found.present:
                continue
            qmap = found.value
            if qmap.source_format == "unquantized_native" or not (qmap.rules or qmap.layer_exceptions):
                continue
            if qmap.cache_rule.kv_tag or qmap.cache_rule.index_tag:
                continue
            if _curated_matches_explicit_quant(qmap, raw_low, declared_preset=decl_preset):
                return Slot.of(qmap)
    return EMPTY_SLOT


def _canonical_backend_stack_id(stack_id: str) -> str:
    return StackReleasePin.IDEAL_TARGET.value if normalize_stack_id(stack_id) == "ideal_target" else stack_id


@dataclass(frozen=True, slots=True)
class RuntimeBridgeBundle:
    """Typed backend compilation/execution bundle bridged from one ``ResolvedStep``."""

    scenario: ResolvedScenario
    step: ResolvedStep
    case: Case
    request: StepRequest
    request_views: Mapping[int, tuple[RequestView, ...]]
    scenario_contract: ScenarioContract
    quant_plan: RuntimeQuantPlan
    lowering_plan: StackLoweringPlan
    primitive_table: PrimitiveTable
    admission_mode: SimulationAdmissionMode


def _apply_quant_to_model(scenario: ResolvedScenario) -> ModelSpec:
    model = scenario.model_spec
    q, opt = scenario.quant, scenario.spec.opt
    cur = model.quant.value if model.quant.present else QuantSpec(name="bf16")
    updated_quant = cur
    if is_set(opt.quant):
        method = q.quant_method.strip().lower()
        if method in {"bf16", "bfloat16", "fp16", "float16"}:
            canon = "bf16" if method in {"bf16", "bfloat16"} else "fp16"
            updated_quant = replace(
                cur, name=canon, weight_format=canon, activation_format=canon,
                expert_weight_format=canon, native_format=canon,
            )
        elif method not in {"", "none", "auto", "ascend"}:
            curated_match = _match_curated_quant_checkpoint(
                model.name, opt.quant, hw_family=scenario.hardware.arch_family,
            )
            if curated_match.present:
                preset = quant_spec_from_checkpoint_map(curated_match.value)
            else:
                alias_key = (
                    "mxfp8_mxfp4"
                    if (method in _SUPPORTED_HF_QUANT_METHODS and method.endswith("_fp8"))
                    else _QUANT_PRESET_ALIASES.get(method)
                )
                preset_key = alias_key if alias_key is not None else q.quant_method
                preset = exact_quant_preset(preset_key, cur)
            kv_keep = preset.kv_dtype if preset.kv_dtype != preset.native_format else cur.kv_dtype
            merged_overrides = dict(cur.category_overrides)
            merged_overrides.update(preset.category_overrides)
            updated_quant = replace(
                preset,
                kv_dtype=kv_keep,
                index_dtype=cur.index_dtype,
                index_scale_dtype=cur.index_scale_dtype,
                category_overrides=tuple(sorted(merged_overrides.items())),
            )
    eff_kv = q.kv_cache_dtype
    if eff_kv and eff_kv != updated_quant.kv_dtype:
        updated_source = updated_quant.source
        if eff_kv not in {"mxfp8", "mx_fp8", "mxfp8_e4m3", "fp8", "fp8_e4m3"}:
            updated_source = tuple((k, v) for k, v in updated_quant.source if k != "kv_cache_tag")
        updated_quant = replace(updated_quant, kv_dtype=eff_kv, source=updated_source)
    kv_model_updated = bool(updated_quant.kv_dtype) and updated_quant.kv_dtype != model.kv_dtype
    pool_capacity = max((plan.index_kpool for plan in model.layer_plans), default=1)
    has_kpool = pool_capacity > 1
    idx_dtype = q.indexer_kv_dtype if is_set(opt.indexer_kv_dtype) else updated_quant.index_dtype
    idx_norm = idx_dtype.strip().lower()
    idx_scale = updated_quant.index_scale_dtype
    if is_set(opt.indexer_kv_dtype) and idx_norm in {"fp8", "fp8_e4m3"} and (
        updated_quant.index_dtype.strip().lower() not in {"fp8", "fp8_e4m3"}
        or idx_scale in {"", "none"}
    ):
        idx_scale = "fp32"
    if has_kpool:
        if idx_norm in {"fp8", "fp8_e4m3"}:
            idx_scale = "fp32"
        elif idx_norm == "int8":
            idx_scale = "fp16"
        elif idx_norm == "bf16":
            idx_scale = "none"
    elif is_set(opt.indexer_kv_dtype) and idx_norm == "int8" and idx_scale in {"", "none"}:
        idx_scale = "fp16"
    if idx_dtype != updated_quant.index_dtype or idx_scale != updated_quant.index_scale_dtype:
        updated_quant = replace(updated_quant, index_dtype=idx_dtype, index_scale_dtype=idx_scale)
    cache_policy = model.cache_policy
    track = resolve_or(opt.feature_track, scenario.stack_profile.default_feature_track)
    if has_kpool and scenario.stack_profile.allows_optional_fusions and track != "eager":
        if not cache_policy.native_keypool_caller.present:
            cache_policy = replace(
                cache_policy,
                native_keypool_caller=Slot.of(NativeKeypoolCallerSpec(tail_capacity=pool_capacity, enabled=True)),
            )
        native_fmt = updated_quant.native_format or model.activation_dtype
        explicit = dict(updated_quant.category_overrides)
        additions = tuple(
            (cat, (("activation_format", native_fmt), ("weight_format", native_fmt)))
            for cat in _POOL_PROJECTION_CATEGORIES
            if not any(".".join(cat.split(".")[: idx + 1]) in explicit for idx in range(len(cat.split("."))))
        )
        if additions:
            updated_quant = replace(
                updated_quant,
                category_overrides=tuple(sorted((*updated_quant.category_overrides, *additions))),
            )
    policy_changed = cache_policy != model.cache_policy
    if model.quant.present and updated_quant == cur and not kv_model_updated and not policy_changed:
        return model
    if kv_model_updated:
        return replace(model, quant=Slot.of(updated_quant), kv_dtype=updated_quant.kv_dtype, cache_policy=cache_policy)
    return replace(model, quant=Slot.of(updated_quant), cache_policy=cache_policy)


def _attach_companion_draft(model: ModelSpec, scenario: ResolvedScenario) -> ModelSpec:
    sp = scenario.speculation
    method = "eagle3" if sp.method == "eagle" else sp.method
    if method in {"none", "ngram", "draft_model"} or sp.proposal_tokens <= 0:
        return model
    target_kind = "dflash" if method == "dflash2" else method
    if target_kind not in {"eagle3", "dflash", "dspark"}:
        return model
    explicit = sp.draft_model.strip().lower()
    if explicit:
        if explicit in COMPANION_DRAFTS:
            draft_spec = COMPANION_DRAFTS[explicit].bind(model, sp.draft_model)
            aux = model.auxiliary.value if model.auxiliary.present else AuxiliarySpec()
            new_aux = replace(aux, dspark=Slot.of(draft_spec)) if method in _BLOCK_DRAFT_METHODS else replace(aux, mtp=Slot.of(draft_spec))
            return replace(model, auxiliary=Slot.of(new_aux))
        if explicit in MLA_COMPANION_PROFILES:
            bound_slot = kimi_dspark_for_checkpoint(model, sp.draft_model)
            if bound_slot.present:
                bound = replace(bound_slot.value, checkpoint_repo=sp.draft_model)
                draft_spec = MLA_COMPANION_PROFILES[explicit].bind(bound, model)
                aux = model.auxiliary.value if model.auxiliary.present else AuxiliarySpec()
                new_aux = replace(aux, dspark=Slot.of(draft_spec)) if method in _BLOCK_DRAFT_METHODS else replace(aux, mtp=Slot.of(draft_spec))
                return replace(model, auxiliary=Slot.of(new_aux))
    if declared_draft_for_method(model, method).present:
        return model
    if model.auxiliary.present:
        existing = model.auxiliary.value.dspark if method in _BLOCK_DRAFT_METHODS else model.auxiliary.value.mtp
        if existing.present and existing.value.is_synthetic:
            return model
    chosen: tuple[str, CompanionDraft] | None = None
    norm_name = model.name.strip().lower().replace("_", "-")
    repo_matches = [
        repo for repo, comp in COMPANION_DRAFTS.items()
        if comp.kind == target_kind and comp.hidden_size == model.hidden_size
    ]
    if repo_matches:
        def _match_rank(repo: str) -> tuple[int, str]:
            return (0 if norm_name in repo.replace("_", "-") else 1, repo)

        repo_matches.sort(key=_match_rank)
        chosen = (repo_matches[0], COMPANION_DRAFTS[repo_matches[0]])
    elif (geo_match := _EXTRA_COMPANION_BY_GEOMETRY.get((target_kind, model.hidden_size))) is not None:
        chosen = geo_match
    if chosen is None:
        return model
    repo_key, comp = chosen
    draft_spec = comp.bind(model, sp.draft_model or repo_key)
    aux = model.auxiliary.value if model.auxiliary.present else AuxiliarySpec()
    new_aux = replace(aux, dspark=Slot.of(draft_spec)) if method in _BLOCK_DRAFT_METHODS else replace(aux, mtp=Slot.of(draft_spec))
    return replace(model, auxiliary=Slot.of(new_aux))


def _resolve_hardware_contract(scenario: ResolvedScenario) -> Hardware:
    hw = scenario.hardware
    hw_spec: dict[str, JsonValue] = {"backend": "ascend", "num_devices": hw.num_devices}
    if is_set(scenario.spec.hardware.ranks_per_node):
        hw_spec["ranks_per_node"] = min(hw.num_devices, hw.ranks_per_node)
    if hw.sku in DERIVED_ASCEND_SKUS:
        der = DERIVED_ASCEND_SKUS[hw.sku]
        base = parse_hardware({**hw_spec, "sku": der["base"]})
        return derive_hardware_sku(base, sku=hw.sku, aic_count=der["aic_count"], memory_bytes=der["memory_bytes"])
    return parse_hardware({**hw_spec, "sku": hw.sku})


def _resolve_scoped_sharding(
    scoped_tp: tuple[tuple[str, int], ...],
    linear_sharding: tuple[tuple[str, int], ...],
) -> tuple[LinearShardingPlan, ScopedTpOverride, bool]:
    placements: dict[LinearShardingRole, int] = {}
    embed_tp = lmhead_tp = o_proj_tp = mlp_tp = qkv_iproj_tp = g_proj_tp = shared_expert_tp = 0
    for raw_key, width in (*linear_sharding, *scoped_tp):
        key = raw_key.strip().lower()
        if key in _EMBED_TP_KEYS:
            embed_tp = width
        elif key in _LMHEAD_TP_KEYS:
            lmhead_tp = width
        else:
            scoped_roles = _SCOPED_LINEAR_ROLES.get(key)
            for role in (scoped_roles if scoped_roles is not None else ()):
                placements[role] = width
            if key in _OPROJ_TP_KEYS:
                o_proj_tp = width
            elif key in _MLP_TP_KEYS:
                mlp_tp = width
            elif key in _GPROJ_TP_KEYS:
                g_proj_tp = width
            elif key in _QKV_IPROJ_TP_KEYS:
                qkv_iproj_tp = width
            elif key in _SHARED_EXPERT_TP_KEYS:
                shared_expert_tp = width
    plan = LinearShardingPlan(tuple(placements.items())) if placements else EMPTY_LINEAR_SHARDING
    override = ScopedTpOverride(
        o_proj_tp_size=o_proj_tp, mlp_tp_size=mlp_tp, lmhead_tp_size=lmhead_tp, embed_tp_size=embed_tp,
        qkv_iproj_tp_size=qkv_iproj_tp, g_proj_tp_size=g_proj_tp, shared_expert_tp_size=shared_expert_tp,
    )
    has_scoped = bool(scoped_tp) and any((
        o_proj_tp, mlp_tp, lmhead_tp, embed_tp, qkv_iproj_tp, g_proj_tp, shared_expert_tp,
    ))
    return plan, override, has_scoped


def _require_declared_dtype(value: str, field: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ModelingError(f"missing_declared_{field}")
    return cleaned


def _build_port_abis_for_model(
    model: ModelSpec,
    quant_tag: str,
    dep_role: str,
) -> tuple[tuple[tuple[str, int, str], TensorPrecisionABI], ...]:
    qspec = model.quant.value if model.quant.present else QuantSpec(name=model.weight_dtype)
    native = _require_declared_dtype(qspec.native_format or model.activation_dtype, "native_dtype")
    raw_tag = quant_tag.strip() or qspec.name.strip()
    float_abi = TensorPrecisionABI("dense", native, native, native, native)
    if raw_tag.lower() in _UNQUANT_TOKENS or (qspec.weight_format in {"bf16", "fp16", "fp32"} and qspec.expert_weight_format in {"bf16", "fp16", "fp32"}):
        dense_abi = float_abi
        routed_abi = float_abi
    else:
        norm_tag = raw_tag.lower().replace("-", "_")
        alias_pair = (
            ("FP8_DYNAMIC", "W4A8_MXFP")
            if (norm_tag in _SUPPORTED_HF_QUANT_METHODS and norm_tag.endswith("_fp8"))
            else _CHECKPOINT_QUANT_TAG_ALIASES.get(raw_tag.upper().replace("-", "_"))
        )
        dense_tag = alias_pair[0] if alias_pair is not None else resolve_synthetic_preset_tag(raw_tag, is_routed_expert=False)
        routed_tag = alias_pair[1] if alias_pair is not None else resolve_synthetic_preset_tag(raw_tag, is_routed_expert=True)
        dense_abi = resolve_checkpoint_tensor_abi(dense_tag, native, role=dep_role, is_routed_expert=Slot.of(False))
        routed_abi = resolve_checkpoint_tensor_abi(routed_tag, native, role=dep_role, is_routed_expert=Slot.of(True))

    def _for_cat(cat: str, default_abi: TensorPrecisionABI) -> TensorPrecisionABI:
        if qspec.for_category(cat).weight_format.strip().lower() in {"bf16", "fp16", "fp32"}:
            return float_abi
        return default_abi

    entries: list[tuple[tuple[str, int, str], TensorPrecisionABI]] = []
    seen_coords: set[tuple[str, int, str]] = set()

    def _add_entry(coord: tuple[str, int, str], abi: TensorPrecisionABI) -> None:
        if coord not in seen_coords:
            seen_coords.add(coord)
            entries.append((coord, abi))

    for layer in model.layer_plans:
        lid = layer.native_layer_id if layer.native_layer_id >= 0 else layer.index
        if layer.attention == "gdn":
            for proj in ("in_proj_qkv", "in_proj_qkvz", "in_proj_z", "in_proj_ba", "out_proj"):
                _add_entry(("target", lid, f"linear_attn.{proj}"), dense_abi)
        elif layer.attention == "mla":
            mla_cats = (
                ("q_a_proj", "mla.q_a"),
                ("q_b_proj", "mla.q_b"),
                ("kv_a_proj_with_mqa", "mla.kv_a"),
                ("kv_b_proj", "mla.kv_b"),
                ("o_proj", "mla.o"),
            )
            layer_ids = (lid, layer.index) if layer.index != lid else (lid,)
            for proj, cat in mla_cats:
                proj_abi = _for_cat(cat, dense_abi)
                _add_entry(("target", lid, f"self_attn.{proj}"), proj_abi)
                for target_lid in layer_ids:
                    _add_entry(("target", target_lid, f"mla.{proj}"), proj_abi)
            if layer.mla_output_gate:
                gate_abi = _for_cat("mla.g", dense_abi)
                for target_lid in layer_ids:
                    _add_entry(("target", target_lid, "mla.g_proj"), gate_abi)
            if layer.indexer:
                wk_abi = _for_cat("indexer.wk", dense_abi)
                wp_abi = _for_cat("indexer.weights", dense_abi)
                for target_lid in layer_ids:
                    _add_entry(("target", target_lid, "indexer.wk"), wk_abi)
                    _add_entry(("target", target_lid, "indexer.weights_proj"), wp_abi)
        else:
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _add_entry(("target", lid, f"self_attn.{proj}"), dense_abi)
        if layer.num_experts > 0:
            _add_entry(("target", lid, "mlp.experts.gate_up_proj"), routed_abi)
            _add_entry(("target", lid, "mlp.experts.down_proj"), routed_abi)
            if layer.num_shared_experts > 0:
                _add_entry(("target", lid, "mlp.shared_experts.gate_up_proj"), _for_cat("shared_expert.gate_up", dense_abi))
                _add_entry(("target", lid, "mlp.shared_experts.down_proj"), _for_cat("shared_expert.down", dense_abi))
        else:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                _add_entry(("target", lid, f"mlp.{proj}"), dense_abi)
    return tuple(entries)


def _build_port_abis(
    model: ModelSpec,
    scenario: ResolvedScenario,
    dep_role: str,
) -> tuple[tuple[tuple[str, int, str], TensorPrecisionABI], ...]:
    return _build_port_abis_for_model(model, scenario.quant.quant_method, dep_role)


def _resolve_providers(scenario: ResolvedScenario) -> ProviderPackageDeclaration:
    env = scenario.spec.env
    if is_set(env.installed_providers):
        return ProviderPackageDeclaration(installed_providers=tuple(sorted(env.installed_providers)), installed_providers_declared=True)
    defaults = ["cann_ops_transformer", "fla_npu"] if scenario.model_traits.has_recurrent else ["cann_ops_transformer"]
    return ProviderPackageDeclaration(installed_providers=tuple(sorted(defaults)), installed_providers_declared=False)


def _resolve_runtime_environment(scenario: ResolvedScenario) -> RuntimeEnvironmentDeclaration:
    env = scenario.spec.env
    arch_family = scenario.hardware.arch_family
    if arch_family not in _DEFAULT_CANN_BY_ARCH:
        raise ModelingError(f"unsupported_cann_arch:{arch_family}")
    cann_version = resolve_or(env.cann_version, _DEFAULT_CANN_BY_ARCH[arch_family])
    tq_raw = resolve_or(env.task_queue_level, 2)
    return RuntimeEnvironmentDeclaration(
        expansion_mode=resolve_or(env.hccl_op_expansion_mode, ""),
        stack_expansion_mode=scenario.moe_comm.hccl_op_expansion_mode,
        task_queue_level=int(tq_raw) if isinstance(tq_raw, int) else 2,
        hccl_buffsize_mib=resolve_or(env.hccl_buffsize_mib, DEFAULT_HCCL_BUFFSIZE_MIB),
        hccl_buffsize_ep_mib=Slot.of(env.hccl_buffsize_ep_mib) if is_set(env.hccl_buffsize_ep_mib) else EMPTY_SLOT,
        hccl_intra_roce_enable=resolve_or(env.hccl_intra_roce_enable, False),
        hccl_intra_pcie_enable=resolve_or(env.hccl_intra_pcie_enable, False),
        hccl_algorithms=EMPTY_SLOT,
        hccl_algo_overrides=env.hccl_algorithms if is_set(env.hccl_algorithms) else (),
        allocator_settings=",".join(f"{k}:{v}" for k, v in env.allocator_settings) if is_set(env.allocator_settings) else "",
        cann_version=cann_version, packages=_resolve_providers(scenario),
        configured_hccl_buffsize_mib=Slot.of(env.hccl_buffsize_mib) if is_set(env.hccl_buffsize_mib) else EMPTY_SLOT,
    )


def _resolve_stack_track(scenario: ResolvedScenario) -> StackTrack:
    raw = resolve_or(scenario.spec.opt.feature_track, scenario.stack_profile.default_feature_track)
    if raw == "eager":
        return "eager"
    if raw == "proposed":
        return "proposed"
    if raw == "target":
        return "target"
    return "shipping"


def _resolve_deployment_mode(scenario: ResolvedScenario) -> DeploymentMode:
    role = resolve_or(scenario.spec.workload.role, "colocated")
    if role in {"prefill", "pd_prefill"}:
        return "pd_prefill"
    if role in {"decode", "pd_decode"}:
        return "pd_decode"
    if role == "pd_disaggregated":
        return "pd_disaggregated"
    return "colocated"


def _parse_pd_transfer_spec(raw: str, dep_mode: DeploymentMode) -> Slot[PdKvTransferSpec]:
    text = raw.strip()
    if not text and dep_mode != "pd_disaggregated":
        return EMPTY_SLOT
    parts = [p.strip().lower() for p in text.split(":") if p.strip()] if text else []
    proto: Literal["v1", "v2"] | None = "v1" if parts and parts[0] == "v1" else ("v2" if parts and parts[0] == "v2" else None)
    path: Literal["ubmem", "roce"] | None = (
        "ubmem" if len(parts) >= 2 and parts[1] == "ubmem"
        else ("roce" if len(parts) >= 2 and parts[1] == "roce" else None)
    )
    rel: Literal["transfer_complete", "ack", "delayed_free"] | None = (
        "delayed_free" if len(parts) >= 3 and parts[2] == "delayed_free"
        else "ack" if len(parts) >= 3 and parts[2] == "ack"
        else ("transfer_complete" if len(parts) >= 3 and parts[2] == "transfer_complete" else None)
    )
    return Slot.of(PdKvTransferSpec("blocking", protocol=proto, transport_path=path, release_policy=rel))


def _pd_transfer_from_kernels(kernels: Mapping[str, JsonValue]) -> Slot[PdKvTransferSpec]:
    raw = kernels.get("pd_kv_transfer")
    if not isinstance(raw, Mapping):
        return EMPTY_SLOT
    p_raw = str(raw.get("protocol") or "").strip().lower()
    t_raw = str(raw.get("transport_path") or "").strip().lower()
    r_raw = str(raw.get("release_policy") or "").strip().lower()
    proto: Literal["v1", "v2"] | None = "v1" if p_raw == "v1" else ("v2" if p_raw == "v2" else None)
    path: Literal["ubmem", "roce"] | None = "ubmem" if t_raw == "ubmem" else ("roce" if t_raw == "roce" else None)
    rel: Literal["transfer_complete", "ack", "delayed_free"] | None = (
        "delayed_free" if r_raw == "delayed_free"
        else "ack" if r_raw == "ack"
        else ("transfer_complete" if r_raw == "transfer_complete" else None)
    )
    return Slot.of(PdKvTransferSpec("blocking", protocol=proto, transport_path=path, release_policy=rel))


def _resolve_speculative_input(scenario: ResolvedScenario) -> RuntimeSpeculativeInput:
    sp = scenario.speculation
    if sp.method == "none" or sp.proposal_tokens <= 0:
        return RuntimeSpeculativeInput()
    mapped_draft = _SPEC_METHOD_TO_DRAFT_MODE.get(sp.method)
    draft_mode: SpeculativeDraftMode = mapped_draft if mapped_draft is not None else ""
    return RuntimeSpeculativeInput(
        spec_method=sp.method,
        draft_mode=draft_mode,
        num_speculative_tokens=sp.proposal_tokens,
        num_speculative_tokens_declared=True,
        draft_proposal_tokens=sp.proposal_tokens,
        draft_proposal_tokens_declared=True,
        draft_accept_tokens=Slot.of(sp.expected_acceptance_length),
        draft_enforce_eager=Slot.of(sp.draft_enforce_eager),
        draft_model_name=sp.draft_model,
    )


def _resolve_admission_mode(scenario: ResolvedScenario) -> SimulationAdmissionMode:
    if scenario.admission_tier != "certified_shipping":
        return SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    if not scenario.hardware.primitive_table.provenance.calibrated:
        return SimulationAdmissionMode.CERTIFIED_SHIPPING
    ledger = load_five_tuple_ledger()
    has_ledger_entry = any(
        entry.family == scenario.model_spec.name
        and entry.hw_sku == scenario.hardware.sku
        and entry.status in {CertificationStatus.CERTIFIED, CertificationStatus.LOCKED}
        for entry in ledger.entries
    )
    if has_ledger_entry:
        return SimulationAdmissionMode.CERTIFIED_SHIPPING
    return SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _build_checkpoint_map(model: ModelSpec, scenario: ResolvedScenario) -> CheckpointQuantMap:
    q = scenario.quant
    model_quant = model.quant.value if model.quant.present else QuantSpec(name=model.weight_dtype)
    is_unquant = q.quant_method in {"", "bf16", "fp16", "none"}
    origin: CheckpointOrigin = "unquantized_native" if is_unquant else "explicit_synthetic_preset"
    checkpoint_tag = q.quant_method if q.quant_method else model.weight_dtype
    provenance = CheckpointProvenance(
        checkpoint_id=f"{model.name}:{checkpoint_tag}",
        source_format="unquantized_native" if is_unquant else "explicit_synthetic_preset",
        origin=origin,
    )
    idx_scale = "" if model_quant.index_scale_dtype in {"", "none"} else model_quant.index_scale_dtype
    cache_rule = CacheQuantRule(
        kv_tag=q.kv_cache_dtype, index_tag=q.indexer_kv_dtype if scenario.model_traits.has_dsa_indexer else "",
        index_scale_dtype=idx_scale if scenario.model_traits.has_dsa_indexer else "",
        provenance="native" if q.kv_cache_dtype == model_quant.kv_dtype else "cli_override",
    )
    return CheckpointQuantMap(
        provenance=provenance, native_float_dtype=model_quant.native_format or model.activation_dtype,
        model_quant_type=q.quant_method, cache_rule=cache_rule,
    )


def _build_cache_state_abis(
    model: ModelSpec,
    checkpoint: CheckpointQuantMap,
    parallel: SchemaParallelSpec,
    *,
    role: str,
    phase: str,
    kv_block_size: int,
    index_kernel_block_size: int = 0,
    pp_layer_partition: Slot[tuple[int, ...]] = EMPTY_SLOT,
    kda_parallel_axis: Literal["tp", "tp_x_pcp"] = "tp_x_pcp",
) -> tuple[tuple[CacheStateABI, ...], tuple[CacheStateABI, ...], tuple[CacheStateABI, ...]]:
    if model.domain == "diffusion" or not model.layer_plans:
        return (), (), ()
    rule = checkpoint.cache_rule
    native_float = checkpoint.native_float_dtype or model.activation_dtype
    kv_low = rule.kv_tag.strip().lower()
    if kv_low in {"turboquant_4bit_nc", "int4"}:
        return (), (), ()
    kv_alias = _KV_CACHE_TAG_ALIASES.get(kv_low)
    norm_kv = kv_alias if kv_alias is not None else rule.kv_tag
    layer_scoped_kv = list(rule.layer_scoped_kv)
    if norm_kv.strip().lower() in {"int8", "c8", "kv_c8"}:
        existing_lids = {lid for lid, _ in layer_scoped_kv}
        for plan in model.layer_plans:
            if plan.attention == "mla":
                lid = plan.native_layer_id if plan.native_layer_id >= 0 else plan.index
                if lid not in existing_lids:
                    layer_scoped_kv.append((lid, "INT8_DYNAMIC"))
    idx_low = rule.index_tag.strip().lower()
    idx_alias = _KV_CACHE_TAG_ALIASES.get(idx_low)
    norm_idx = idx_alias if idx_alias is not None else rule.index_tag
    if norm_kv.strip().upper() in {"MXFP8", "MXFP8_DYNAMIC", "W8A8_MXFP8"}:
        for plan in model.layer_plans:
            if plan.attention not in {"mla", *_LINEAR_CACHE_ATTN_KINDS} and plan.cache_kind != "none":
                kd = plan.head_dim or model.head_dim
                vd = plan.v_head_dim or kd
                if kv_block_size % 64 != 0 or kd % 64 != 0 or vd % 32 != 0:
                    return (), (), ()
    delegated_rule = replace(
        rule, kv_tag=norm_kv, index_tag=norm_idx, layer_scoped_kv=tuple(layer_scoped_kv),
    )
    idx_kb_slot = (
        Slot.of(index_kernel_block_size)
        if (index_kernel_block_size > 0 and kv_block_size >= index_kernel_block_size and kv_block_size % index_kernel_block_size == 0)
        else EMPTY_SLOT
    )
    raw_kv, raw_idx, raw_rec = resolve_checkpoint_cache_abis(
        tuple(model.layer_plans), replace(checkpoint, cache_rule=delegated_rule), parallel, native_float,
        role=role, phase=phase, kv_block_size=kv_block_size, index_kernel_block_size=idx_kb_slot,
        kda_parallel_axis=kda_parallel_axis, pp_layer_partition=pp_layer_partition,
    )
    plan_by_native = {
        (plan.native_layer_id if plan.native_layer_id >= 0 else plan.index): plan
        for plan in model.layer_plans
    }
    kv_abis = tuple(
        replace(abi, kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE)
        if abi.component_role == "mla_latent" and model.cache_policy.cache_allocator == "paired_sfa"
        else abi
        for abi in raw_kv
    )
    idx_abis: list[CacheStateABI] = []
    for abi in raw_idx:
        pool = max(1, abi.pooling_ratio)
        if pool > 1:
            matched_plan = plan_by_native.get(abi.native_layer)
            idx_dim = int((matched_plan.index_dim if matched_plan is not None else 0) or abi.planes[0].logical_shape[-1])
            planes = [replace(p, allocation_frequency="token_group") for p in abi.planes]
            if matched_plan is not None and matched_plan.attention == "gqa":
                tail_slots = 2 * pool
                tail_bytes = tail_slots * idx_dim * int(dtype_bytes(native_float))
                tail_plane = CachePlaneABI(
                    plane_id="index_tail", plane_kind="suffix",
                    logical_axes=("tail_slot", "index_dim"),
                    logical_shape=(tail_slots, idx_dim), physical_shape=(tail_slots, idx_dim),
                    dtype=parse_dtype_code(native_float), layout="ND",
                    allocation_frequency="request_slot", write_trigger="append", bytes_per_unit=tail_bytes,
                )
            else:
                caller = model.cache_policy.native_keypool_caller
                raw_cap = caller.value.tail_capacity if (caller.present and caller.value.tail_capacity > 0) else pool
                tail_slots = max(1, int(raw_cap))
                tail_bytes = tail_slots * 2 * idx_dim * _FP32_SCALE_BYTES
                tail_plane = CachePlaneABI(
                    plane_id="index_tail", plane_kind="suffix",
                    logical_axes=("tail_slot", "vector", "index_dim"),
                    logical_shape=(tail_slots, 2, idx_dim), physical_shape=(tail_slots, 2, idx_dim),
                    dtype=DTypeCode.FP32, layout="ND",
                    allocation_frequency="request_slot", write_trigger="append", bytes_per_unit=tail_bytes,
                )
            planes.append(tail_plane)
            idx_abis.append(replace(abi, planes=tuple(planes), tail_slots=tail_slots))
        else:
            idx_abis.append(abi)
    return kv_abis, tuple(idx_abis), raw_rec


def _build_prepared_weights(
    model: ModelSpec,
    parallel: SchemaParallelSpec,
) -> tuple[PreparedWeightSpec, ...]:
    kda_plans = [
        plan for plan in model.layer_plans
        if plan.attention == "kda" and plan.gate_rank <= 0 and plan.packed_input_projection
    ]
    if not kda_plans:
        return ()
    kda_layers = tuple(plan.native_layer_id if plan.native_layer_id >= 0 else plan.index for plan in kda_plans)
    lin_heads = int(kda_plans[0].linear_heads or model.num_heads)
    lin_dim = int(kda_plans[0].linear_head_dim or model.head_dim)
    local_proj = max(1, (lin_heads * lin_dim) // max(1, parallel.tp))
    return (
        PreparedWeightSpec(
            "kda.prepared_f_matmul",
            ("f_a_proj.weight", "f_b_proj.weight"),
            "matmul_f_b_f_a_bf16",
            "target",
            kda_layers,
            (local_proj, int(model.hidden_size)),
            "bf16",
            "ND",
            retains_source_tensors=True,
            lifetime="persistent",
        ),
    )


def _build_stack_options(
    scenario: ResolvedScenario, track: StackTrack, *,
    force_plan: SolvedForceEplbPlan, length_sync: Qwen4ExpLengthSyncDecision,
    stack_version: str,
) -> ResolvedStackOptions:
    mc, cap, sp = scenario.moe_comm, scenario.capture, scenario.speculation
    stack_id = _canonical_backend_stack_id(scenario.stack_profile.stack_id)
    requested: list[tuple[str, StackValue]] = [
        ("enable_fused_mc2", mc.requested_fused_mc2),
        ("enable_mlapo", resolve_or(scenario.spec.opt.mlapo, mc.mlapo_enabled)), ("sp", scenario.parallel.sp),
    ]
    if is_set(scenario.spec.opt.multistream_shared_expert):
        requested.append(("multistream_overlap_shared_expert", scenario.spec.opt.multistream_shared_expert))
    effective: list[tuple[str, StackValue]] = [
        ("enable_fused_mc2", mc.effective_fused_mc2), ("multistream_overlap_shared_expert", mc.multistream_shared_expert),
        ("enable_mlapo", mc.mlapo_enabled), ("sp", scenario.parallel.sp),
        ("force_eplb_mode", force_plan.mode), ("stack_revision", stack_version),
        ("kv_block_size", scenario.block_geometry.allocator_block_size),
        ("index_kernel_block_size", scenario.block_geometry.kernel_block_size),
    ]
    if is_set(scenario.spec.opt.enable_super_kernel):
        sk_flag = bool(scenario.spec.opt.enable_super_kernel)
        requested.append(("enable_super_kernel", sk_flag))
        effective.append(("enable_super_kernel", sk_flag))
    if force_plan.enabled:
        effective.append(("force_eplb_transport", force_plan.transport))
    if length_sync.applies:
        effective.append(("qwen4_exp_length_sync", length_sync.to_dict()))
    dispositions: list[tuple[str, str, str]] = []
    if mc.requested_fused_mc2 == 3 and mc.effective_fused_mc2 == 2:
        dispositions.append(("enable_fused_mc2", "downgraded", "megamoe_model_ineligible"))
    elif mc.requested_fused_mc2 > mc.effective_fused_mc2:
        dispositions.append(("enable_fused_mc2", "downgraded", "hardware_or_stack_ineligible"))
    spec_slot: Slot[SchemaSpeculativeSpec] = EMPTY_SLOT
    if sp.method != "none" and sp.proposal_tokens > 0:
        per_token = min(1.0, max(0.0, (sp.expected_acceptance_length - 1.0) / sp.proposal_tokens))
        spec_slot = Slot.of(SchemaSpeculativeSpec(
            draft_len=sp.proposal_tokens, acceptance=tuple(per_token for _ in range(sp.proposal_tokens)),
            acceptance_mode="marginal", source=sp.method, label=sp.method,
        ))
    return ResolvedStackOptions(
        stack_id=stack_id, track=track, requested_mechanisms=tuple(requested),
        effective_mechanisms=tuple(effective), dispositions=tuple(dispositions),
        graph_capture_mode=_CAPTURE_MODE_TO_SCHEMA[cap.capture_mode],
        graph_capture_keys=cap.decode_capture_buckets, piecewise_capture_keys=cap.piecewise_capture_buckets,
        speculative=spec_slot,
    )


def _build_default_workload(scenario: ResolvedScenario) -> WorkloadSpec:
    wl = scenario.spec.workload
    prompt, output, bs = resolve_or(wl.prompt_tokens, 1024), resolve_or(wl.output_tokens, 128), resolve_or(wl.concurrency, 1)
    return WorkloadSpec(requests=tuple(RequestSpec(request_id=f"req_{i}", arrival_ms=0.0, prompt_tokens=prompt, output_tokens=output) for i in range(bs)), synthetic=True)


def bridge_scenario_to_contracts(
    scenario: ResolvedScenario,
) -> tuple[Case, ScenarioContract, RuntimeQuantPlan, StackLoweringPlan]:
    """Map static ``ResolvedScenario`` directly to strongly-typed backend contracts."""
    hw_binding = scenario.hardware
    hardware = _resolve_hardware_contract(scenario)
    model = normalize_model(_attach_companion_draft(_apply_quant_to_model(scenario), scenario))
    par = scenario.parallel
    linear_sharding, requested_scoped_tp, has_scoped_tp = _resolve_scoped_sharding(
        par.scoped_tp, par.linear_sharding,
    )
    rc1_unprefixed_embed = (
        requested_scoped_tp.embed_tp_size > 1
        and scenario.stack_profile.unprefixed_recurrent_embedding
        and scenario.model_traits.has_gdn
        and any(plan.norm_unit_offset for plan in model.layer_plans)
    )
    actual_scoped_tp = (
        replace(requested_scoped_tp, embed_tp_size=1)
        if rc1_unprefixed_embed
        else requested_scoped_tp
    )
    embed_tp = actual_scoped_tp.embed_tp_size
    lmhead_tp = actual_scoped_tp.lmhead_tp_size
    o_proj_tp = actual_scoped_tp.o_proj_tp_size
    mlp_tp = actual_scoped_tp.mlp_tp_size
    schema_parallel = SchemaParallelSpec(
        tp=par.tp, dp=par.dp, ep=par.ep, pp=par.pp, pcp=par.pcp, dcp=par.dcp,
        expert_tp=Slot.of(par.etp) if par.ep > 1 else EMPTY_SLOT,
        redundant_experts_per_rank=par.redundant_experts_per_rank, linear_sharding=linear_sharding,
    )
    track = _resolve_stack_track(scenario)
    runtime_env = _resolve_runtime_environment(scenario)
    cap, mc, sp = scenario.capture, scenario.moe_comm, scenario.speculation
    rt_cap_mode, captured_exec_mode = _CAPTURE_MODE_TO_RUNTIME[cap.capture_mode]
    admission_mode = _resolve_admission_mode(scenario)
    stage_e_mode_str: StageEAdmissionModeKind = (
        SimulationAdmissionMode.CERTIFIED_SHIPPING.value
        if admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING
        else SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value
    )
    raw_stack_id = scenario.stack_profile.stack_id
    stack_id = _canonical_backend_stack_id(raw_stack_id)
    if raw_stack_id == DEFAULT_STACK_ID:
        stack_version = (
            StackReleasePin.ASCEND_V0340RC1.value
            if scenario.stack_profile.track == "rc1"
            else StackReleasePin.ASCEND_NIGHTLY.value
        )
    elif stack_id == StackReleasePin.IDEAL_TARGET.value:
        stack_version = StackReleasePin.IDEAL_TARGET.value
    else:
        stack_version = f"{stack_id}@{scenario.stack_profile.track}"
    force_plan = solve_force_eplb_plan(
        hw_binding.arch_family, scenario.model_traits, par, scenario.spec.opt, num_experts=model.num_experts,
    )
    length_sync = solve_qwen4_exp_length_sync_for_scenario(
        model, hw_binding.arch_family, par, scenario.spec.opt, sp,
    )
    if length_sync.sparse_kv_offload_rejected_reason:
        raise ModelingError(length_sync.sparse_kv_offload_rejected_reason)
    dep_mode = _resolve_deployment_mode(scenario)
    deployment_role = "colocated" if dep_mode == "colocated" else dep_mode
    mega_ok = mc.effective_fused_mc2 in {2, 3} and "cann_ops_transformer" in runtime_env.installed_providers
    moe_recipe = "alltoall" if force_plan.enabled else ("mc2" if mc.effective_fused_mc2 > 0 else "alltoall")
    fused_level: Literal[0, 1, 2, 3] = (
        3 if mc.effective_fused_mc2 == 3 else 2 if mc.effective_fused_mc2 == 2 else 1 if mc.effective_fused_mc2 == 1 else 0
    )
    kernels_map: dict[str, JsonValue] = {"lowerings": {}}
    routing_map: dict[str, JsonValue] = {}
    pd_transfer_slot = _parse_pd_transfer_spec(scenario.serving.pd_kv_transfer, dep_mode)
    if pd_transfer_slot.present:
        tx = pd_transfer_slot.value
        kernels_map["pd_kv_transfer"] = {
            "mode": tx.mode,
            "protocol": tx.protocol or "",
            "transport_path": tx.transport_path or "",
            "release_policy": tx.release_policy,
        }
    has_moe = scenario.model_traits.is_moe
    is_raw_eager = not scenario.stack_profile.allows_optional_fusions or (track == "eager" and not force_plan.enabled)
    is_capture_eager = cap.capture_mode == "eager" or is_raw_eager or track == "eager"
    sp_explicit = is_set(scenario.spec.parallel.sp)
    fc1_explicit = is_set(scenario.spec.opt.flashcomm1)
    default_moe_sp = (
        has_moe
        and par.tp > 1
        and par.ep >= par.tp
        and par.ep % par.tp == 0
        and not is_raw_eager
        and track != "eager"
        and stack_id != StackReleasePin.IDEAL_TARGET.value
        and (not sp_explicit or par.sp)
        and (not fc1_explicit or mc.flashcomm1_enabled)
    )
    if (par.sp or mc.flashcomm1_enabled or default_moe_sp) and par.tp > 1:
        sp_decl: dict[str, JsonValue] = dict(right_padded_sequence_parallel(enable_expert_parallel=has_moe))
        attns = {plan.attention for plan in model.layer_plans}
        has_unit_offset = any(bool(plan.norm_unit_offset) for plan in model.layer_plans) or any(
            name == "normalization" and isinstance(val, Mapping) and bool(val.get("norm_weight_offset"))
            for name, val in model.catalog_facts
        )
        if (
            has_moe
            and attns == {"gqa"}
            and not has_unit_offset
            and not any(plan.q_output_gate or plan.indexer for plan in model.layer_plans)
        ):
            sp_decl["sp_scope"] = "moe_flashcomm1_only"
        kernels_map["sequence_parallel"] = sp_decl
    if force_plan.enabled:
        routing_map["policy"] = "balanced"
        kernels_map["force_eplb_source"] = {"kind": force_plan.kernel_source_kind, "global_bs": 0}
        if force_plan.native_protocol_kind:
            kernels_map["native_moe_protocol"] = {"kind": force_plan.native_protocol_kind, "global_bs": 0}
        if force_plan.token_partition_kind:
            kernels_map["moe_token_partition"] = {
                "kind": force_plan.token_partition_kind, "padding": "right_to_tp", "layer_scopes": ["body"],
            }
    sharding_overrides = RuntimeShardingOverrides(
        o_proj_tp_size=o_proj_tp, mlp_tp_size=mlp_tp, lmhead_tp_size=lmhead_tp, embed_tp_size=embed_tp,
        scoped_tp_config=Slot.of(actual_scoped_tp) if has_scoped_tp else EMPTY_SLOT,
        enable_flashcomm1=mc.flashcomm1_enabled,
        sp_enabled=Slot.of(par.sp) if sp_explicit else EMPTY_SLOT,
        force_eplb_mode=force_plan.mode, force_eplb_transport=force_plan.transport,
        moe_comm_mode=force_plan.transport if force_plan.enabled else mc.moe_comm_mode,
        enable_shared_expert_dp=par.shared_expert_dp,
        enable_sfa_dcp_sharded_indexer=(
            Slot.of(mc.sfa_dcp_sharded_indexer)
            if is_set(scenario.spec.opt.sfa_dcp_sharded_indexer)
            else EMPTY_SLOT
        ),
        dcp_q_replicate=par.dcp_q_replicate, enable_pcp_o_proj_weight_sharding=par.pcp_o_proj_weight_sharding,
    )
    rewrite_classes = frozenset(
        _VALID_REWRITE_CLASSES[c] for c in scenario.stack_profile.allowed_rewrite_classes if c in _VALID_REWRITE_CLASSES
    ) or frozenset({"shipping"})
    rewrite_tracks = tuple(
        _VALID_REWRITE_TRACKS[t] for t in scenario.stack_profile.allowed_rewrite_tracks if t in _VALID_REWRITE_TRACKS
    )
    opt_mode: OptimizationMode = (
        "modeling"
        if (
            stack_id == StackReleasePin.IDEAL_TARGET.value or scenario.spec.admission_tier == "counterfactual_hypothesis"
            or any(c != "shipping" for c in rewrite_classes) or any(t != "config" for t in rewrite_tracks)
        )
        else "simulation"
    )
    spine_contract: Slot[SingleSpineContractReceipt] = (
        Slot.of(
            SingleSpineContractReceipt(
                stack_id=stack_id,
                stack_track=track,
                deployment_mode=dep_mode,
                requested_options=SpineRequestedOptions(scoped_tp_config=Slot.of(requested_scoped_tp)),
            )
        )
        if has_scoped_tp
        else EMPTY_SLOT
    )
    software = Software(
        max_num_batched_tokens=scenario.capacity.max_num_batched_tokens,
        max_num_seqs=scenario.capacity.max_num_seqs, max_model_len=scenario.capacity.max_model_len,
        kv_block_size=scenario.block_geometry.allocator_block_size,
        gpu_memory_utilization=scenario.capacity.gpu_memory_utilization, parallel=schema_parallel,
        async_scheduling=resolve_or(scenario.spec.workload.async_scheduling, False),
        pp_layer_partition=Slot.of(par.pp_layer_partition) if par.pp > 1 else EMPTY_SLOT,
        graph_mode="none" if is_capture_eager else "auto", graph_capture_mode="none" if is_capture_eager else rt_cap_mode,
        enable_torch_compile=False if is_capture_eager else cap.torch_compile,
        enable_npugraph_ex=False if is_capture_eager else cap.npugraph_ex,
        graph_capture_keys=() if is_capture_eager else cap.decode_capture_buckets,
        piecewise_capture_keys=() if is_capture_eager else cap.piecewise_capture_buckets,
        multistream_overlap_shared_expert=mc.multistream_shared_expert, moe_recipe=moe_recipe,
        mtp_acceptance_length=Slot.of(sp.expected_acceptance_length), recover_ssm=sp.recover_ssm,
        stack_impl=stack_id, stack_version=stack_version, kernels=kernels_map, routing=routing_map,
        submission={"device_only": False, "framework_dispatch_ms": 0.0},
        kv_block_size_defaulted=not is_set(scenario.spec.workload.block_size),
        resolved_moe_comm=Slot.of(ResolvedMoeComm(fused_level, mega_ok)), environment=Slot.of(runtime_env),
        stack_context=RuntimeStackContext(
            stack_id=stack_id, feature_track=track, stack_track=track, deployment_role=deployment_role,
            target_arch=hw_binding.arch_family, hardware_sku=hw_binding.sku, raw_eager=is_raw_eager,
            captured_execution_mode="NONE" if is_capture_eager else captured_exec_mode,
            model_runner_v2=Slot.of(False), optimization_mode=opt_mode,
        ),
        admission=RuntimeAdmissionPolicy(
            stage_e_admission_mode=stage_e_mode_str,
            model_checkpoint_fingerprint=compute_model_checkpoint_fingerprint(model),
        ),
        speculative_input=_resolve_speculative_input(scenario), sharding_overrides=sharding_overrides,
        spine_contract=spine_contract,
    )
    workload = _build_default_workload(scenario)
    case = Case(machine=hardware, model=model, workload=workload, runtime=software)
    checkpoint = _build_checkpoint_map(model, scenario)
    stack_options = _build_stack_options(
        scenario, track, force_plan=force_plan, length_sync=length_sync, stack_version=stack_version,
    )
    kv_cache_abi, index_cache_abi, recurrent_state_abi = _build_cache_state_abis(
        model, checkpoint, schema_parallel,
        role=deployment_role, phase="decode",
        kv_block_size=software.kv_block_size,
        index_kernel_block_size=scenario.block_geometry.kernel_block_size,
        pp_layer_partition=software.pp_layer_partition,
    )
    quant_plan = RuntimeQuantPlan(
        checkpoint_digest=checkpoint.digest(), stack_id=stack_id, provenance=checkpoint.provenance.origin,
        port_abis=_build_port_abis(model, scenario, deployment_role),
        kv_cache_abi=kv_cache_abi, index_cache_abi=index_cache_abi, recurrent_state_abi=recurrent_state_abi,
        prepared_weights=_build_prepared_weights(model, schema_parallel),
    )
    lowering_plan = StackLoweringPlan(
        stack_id=stack_id, track=track, allowed_rewrite_classes=rewrite_classes, allowed_rewrite_tracks=rewrite_tracks,
        scheduling=SchedulingContract(pd_kv_transfer=pd_transfer_slot),
    )
    is_diffusion = model.domain == "diffusion" or scenario.stack_profile.supported_domains == frozenset({"diffusion"})
    domain: WorkloadDomain = "diffusion" if is_diffusion else "llm"
    work_unit: WorkUnitKind = "denoise_timestep" if is_diffusion else "prefill_decode_step"
    ready_state: Slot[ReadyStateAssumption] = (
        Slot.of(ReadyStateAssumption(
            source="pre_populated_hbm", context_tokens=resolve_or(scenario.spec.workload.prompt_tokens, 1024), layout="ND",
        ))
        if dep_mode == "pd_decode" else EMPTY_SLOT
    )
    spec_policy: Slot[SpeculativeWorkloadPolicy] = (
        Slot.of(SpeculativeWorkloadPolicy.create(spec_method=sp.method, num_speculative_tokens=sp.proposal_tokens))
        if sp.method != "none" and sp.proposal_tokens > 0 else EMPTY_SLOT
    )
    contract_devices = max(2, hw_binding.num_devices) if dep_mode == "pd_disaggregated" else hw_binding.num_devices
    scenario_contract = ScenarioContract(
        deployment_mode=dep_mode, deployment_mode_origin="serving_pool", workload_domain=domain,
        work_unit_kind=work_unit, model=model, checkpoint=checkpoint, stack_id=stack_id, stack_track=track,
        stack_options=stack_options, quant_plan=quant_plan, lowering_plan=lowering_plan, hardware=hardware,
        primitive_table_digest=scenario.effective_table_sha256, optimization_mode=opt_mode,
        limits=ConcurrencyLimits(
            runtime_max_num_seqs=Slot.of(scenario.capacity.max_num_seqs),
            runtime_max_num_seqs_origin="resolved_scenario",
        ),
        workload=Slot.of(workload), num_devices=Slot.of(contract_devices),
        allow_solver_pd_split=(dep_mode == "pd_disaggregated"),
        ready_state=ready_state,
        pd_transfer=pd_transfer_slot if dep_mode == "pd_disaggregated" else EMPTY_SLOT,
        speculative_policy=spec_policy, parallel=Slot.of(schema_parallel),
    )
    return case, scenario_contract, quant_plan, lowering_plan


def _parse_view_replica(request_id: str, dp: int) -> int | None:
    match = _REPLICA_ID_RE.match(request_id)
    if match is None:
        return None
    raw = match.group(1) if match.group(1) is not None else match.group(2)
    idx = int(raw)
    return idx if 0 <= idx < dp else None


def _distribute_requests_by_replica(
    views: tuple[RequestView, ...],
    dp: int,
    *,
    replicate_implicit: bool = False,
) -> Mapping[int, tuple[RequestView, ...]]:
    if dp > 1 and replicate_implicit:
        return MappingProxyType({
            replica: tuple(replace(view, request_id=f"r{replica}_{view.request_id}") for view in views)
            for replica in range(dp)
        })
    buckets: dict[int, list[RequestView]] = {replica: [] for replica in range(dp)}
    parsed = tuple(_parse_view_replica(v.request_id, dp) for v in views) if dp > 1 else ()
    if dp > 1 and views and all(r is not None for r in parsed):
        for view, replica in zip(views, parsed, strict=True):
            if replica is not None:
                buckets[replica].append(view)
    else:
        for idx, view in enumerate(views):
            buckets[idx % dp].append(view)
    return MappingProxyType({replica: tuple(items) for replica, items in buckets.items()})


def _step_phase_to_backend(step: ResolvedStep) -> Phase:
    return "prefill" if step.phase == "prefill" else ("denoise_step" if step.phase == "denoise" else "decode")


def _normalize_view_for_backend(view: RequestView) -> RequestView:
    return replace(view, semantic_phase="decode") if view.semantic_phase == "verify" else view


def bridge_step_to_runtime(step: ResolvedStep) -> RuntimeBridgeBundle:
    """Bridge a dynamic ``ResolvedStep`` into a complete typed backend bundle."""
    case, scenario_contract, quant_plan, lowering_plan = bridge_scenario_to_contracts(step.scenario)
    dp = step.scenario.parallel.dp
    normalized_views = tuple(_normalize_view_for_backend(v) for v in step.request_views)
    replicate_implicit = dp > 1 and not step.request.request_views
    views_by_replica = _distribute_requests_by_replica(normalized_views, dp, replicate_implicit=replicate_implicit)
    all_views = (
        tuple(v for replica in range(dp) for v in views_by_replica[replica])
        if replicate_implicit
        else normalized_views
    )
    phase = _step_phase_to_backend(step)
    max_q = max((v.q_len for v in all_views), default=1)
    max_ctx = max((v.context for v in all_views), default=0)
    admission_mode = _resolve_admission_mode(step.scenario)
    per_replica_counts = tuple(len(views_by_replica[r]) if r in views_by_replica else 0 for r in range(dp))
    sequences: int | tuple[int, ...] = (
        per_replica_counts
        if dp > 1
        else (per_replica_counts[0] if per_replica_counts else len(all_views))
    )
    request = StepRequest(
        phase=phase, tokens=max_q, context=max_ctx, sequences=sequences, scope="model",
        requests=all_views, padded_tokens=step.padded_tokens,
        requests_by_replica=tuple(sorted(views_by_replica.items())),
        state_version=step.state_version,
        workload_profile_sha256="", admission_mode=admission_mode,
    )
    primitive_table = step.scenario.hardware.primitive_table
    parent_sku = ANALYTICAL_TRANSFER_SOURCES.get(step.scenario.hardware.sku)
    if (
        parent_sku is not None
        and not primitive_table.provenance.calibrated
        and primitive_table.sku == step.scenario.hardware.sku
    ):
        primitive_table = load_primitives(parent_sku)
    return RuntimeBridgeBundle(
        scenario=step.scenario, step=step, case=case, request=request, request_views=views_by_replica,
        scenario_contract=scenario_contract, quant_plan=quant_plan, lowering_plan=lowering_plan,
        primitive_table=primitive_table, admission_mode=admission_mode,
    )


def _normalize_wire_payload(payload: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    out: dict[str, JsonValue] = dict(payload)
    raw_mode = out.get("graph_capture_mode")
    if isinstance(raw_mode, str):
        key = raw_mode.strip().upper()
        mapped_mode = _WIRE_CAPTURE_ALIASES.get(key)
        out["graph_capture_mode"] = mapped_mode if mapped_mode is not None else key
    return out


def _noop_recommend_config(
    model_or_key: ModelSpec | str, sku: str, arch: str, *,
    role: Slot[str] = EMPTY_SLOT, model: Slot[ModelSpec] = EMPTY_SLOT,
) -> JsonObject:
    del model_or_key, sku, arch, role, model
    return {}


_SHIPPING_STACK_POLICY: Final[StackRuntimePolicy] = StackRuntimePolicy(
    recommend_config=Slot.of(_noop_recommend_config),
    reject_dual_batch_overlap=True,
    quantized_kv_producer_overrides=True,
    profile_kv_pool_startup=True,
)


def _encode_abi_wire(payload: Mapping[str, JsonValue]) -> JsonObject: return dict(_normalize_wire_payload(payload))
def _hardware_backend(_hardware: Hardware) -> str: return "ascend"
def _runtime_policy(stack_id: str) -> StackRuntimePolicy: return _SHIPPING_STACK_POLICY if normalize_stack_id(stack_id) in _DYNAMIC_MOE_STACK_IDS else StackRuntimePolicy()
def _source_index() -> Mapping[str, SourceRef]: return _EMPTY_SOURCE_INDEX
def _supports_dynamic_moe_comm(stack_id: str) -> bool: return normalize_stack_id(stack_id) in _DYNAMIC_MOE_STACK_IDS


def _unsupported_legacy_adapter(stack_id: str) -> RuntimeStackAdapter | ServingStackAdapter[LaunchConfigIngress]:
    raise ModelingError(f"clean_slate_resolve_replaces_legacy_stack_adapter:{stack_id}")


def _unsupported_resolve_adapter(
    requested_stack: Slot[str | Path | Mapping[str, JsonValue]] = EMPTY_SLOT,
    workload_domain: WorkloadDomain = "llm", work_unit: Slot[WorkUnitKind] = EMPTY_SLOT,
    hardware_family: Slot[str] = EMPTY_SLOT,
) -> RuntimeStackAdapter:
    del requested_stack, workload_domain, work_unit, hardware_family
    raise ModelingError("clean_slate_resolve_replaces_legacy_stack_adapter")


def _default_capture_rule(runtime: JsonObject, metadata: JsonObject, *, raw_eager: bool) -> CaptureBucketRule:
    del runtime, metadata
    return CaptureBucketRule(mode="none" if raw_eager else "full")


def _no_vendor_launch(_path: str, _revision: Slot[str]) -> Slot[Mapping[str, JsonValue]]: return EMPTY_SLOT


def register_stack_hooks() -> StackHooks:
    """Built-in L2 ``mindie_agent.sim.bootstrap`` entry point (zero legacy ``stacks/``)."""
    return StackHooks(
        default_stack_id=DEFAULT_STACK_ID, get_adapter=_unsupported_legacy_adapter, resolve_adapter=_unsupported_resolve_adapter,
        runtime_policy=_runtime_policy, hardware_backend=_hardware_backend, capture_rule=_default_capture_rule,
        normalize_wire=_normalize_wire_payload, normalize_abi_wire=_normalize_wire_payload, encode_abi_wire=_encode_abi_wire,
        source_index=_source_index, inspect_vendor_launch=_no_vendor_launch, supports_dynamic_moe_comm=_supports_dynamic_moe_comm,
    )


def bridge_case_to_contracts(case: Case, request: StepRequest) -> tuple[ScenarioContract, RuntimeQuantPlan, StackLoweringPlan]:
    """Derive typed spine contracts directly from a backend ``(Case, StepRequest)``."""
    model, hardware, rt = case.model, case.machine, case.runtime
    sc = rt.stack_context
    stack_id = _canonical_backend_stack_id(sc.stack_id or rt.stack_impl or DEFAULT_STACK_ID)
    raw_track = sc.stack_track or sc.feature_track
    track: StackTrack = "eager" if (sc.raw_eager or raw_track == "eager") else ("proposed" if raw_track == "proposed" else ("target" if raw_track == "target" else "shipping"))
    raw_role = sc.deployment_role
    dep_mode: DeploymentMode = (
        "pd_prefill" if (raw_role in {"prefill", "pd_prefill"} or (raw_role == "pd_disaggregated" and request.phase == "prefill"))
        else ("pd_decode" if (raw_role in {"decode", "pd_decode"} or raw_role == "pd_disaggregated") else "colocated")
    )
    qspec = model.quant.value if model.quant.present else QuantSpec(name=model.weight_dtype)
    quant_tag = _require_declared_dtype(qspec.name.strip() or model.weight_dtype.strip(), "quant_tag")
    is_unquant = quant_tag.lower() in _UNQUANT_TOKENS
    origin: CheckpointOrigin = "unquantized_native" if is_unquant else "explicit_synthetic_preset"
    has_indexer = any(lp.index_topk > 0 for lp in model.layer_plans)
    kv_tag = _require_declared_dtype(qspec.kv_dtype or model.kv_dtype, "kv_dtype")
    native_dtype = _require_declared_dtype(qspec.native_format or model.activation_dtype, "native_dtype")
    idx_scale = "" if qspec.index_scale_dtype in {"", "none"} else qspec.index_scale_dtype
    checkpoint = CheckpointQuantMap(
        provenance=CheckpointProvenance(
            checkpoint_id=f"{model.name}:{quant_tag}",
            source_format="unquantized_native" if is_unquant else "explicit_synthetic_preset",
            origin=origin,
        ),
        native_float_dtype=native_dtype, model_quant_type=quant_tag,
        cache_rule=CacheQuantRule(
            kv_tag=kv_tag, index_tag=(qspec.index_dtype or kv_tag) if has_indexer else "",
            index_scale_dtype=idx_scale if has_indexer else "", provenance="native",
        ),
    )
    kda_axis: Literal["tp", "tp_x_pcp"] = "tp" if rt.sharding_overrides.kda_parallel_axis == "tp" else "tp_x_pcp"
    kv_cache_abi, index_cache_abi, recurrent_state_abi = _build_cache_state_abis(
        model, checkpoint, rt.parallel,
        role=dep_mode, phase="prefill" if request.phase == "prefill" else "decode",
        kv_block_size=rt.kv_block_size,
        index_kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
        pp_layer_partition=rt.pp_layer_partition,
        kda_parallel_axis=kda_axis,
    )
    quant_plan = RuntimeQuantPlan(
        checkpoint_digest=checkpoint.digest(), stack_id=stack_id, provenance=origin,
        port_abis=_build_port_abis_for_model(model, quant_tag, dep_mode),
        kv_cache_abi=kv_cache_abi, index_cache_abi=index_cache_abi, recurrent_state_abi=recurrent_state_abi,
        prepared_weights=_build_prepared_weights(model, rt.parallel),
    )
    opt_mode: OptimizationMode = sc.optimization_mode if sc.optimization_mode in {"simulation", "modeling"} else ("modeling" if stack_id == StackReleasePin.IDEAL_TARGET.value else "simulation")
    lowering_plan = StackLoweringPlan(stack_id=stack_id, track=track, scheduling=SchedulingContract(pd_kv_transfer=_pd_transfer_from_kernels(rt.kernels)))
    req_mech: dict[str, StackValue] = {}
    default_rev = StackReleasePin.IDEAL_TARGET.value if stack_id == StackReleasePin.IDEAL_TARGET.value else f"{stack_id}@{track}"
    eff_mech: dict[str, StackValue] = {"stack_revision": rt.stack_version or default_rev}
    if "sequence_parallel" in rt.kernels or rt.sharding_overrides.enable_flashcomm1:
        req_mech["sp"] = eff_mech["sp"] = True
        eff_mech["enable_flashcomm1"] = rt.sharding_overrides.enable_flashcomm1
    if rt.multistream_overlap_shared_expert:
        req_mech["multistream_overlap_shared_expert"] = eff_mech["multistream_overlap_shared_expert"] = True
    if rt.resolved_moe_comm.present:
        req_mech["enable_fused_mc2"] = eff_mech["enable_fused_mc2"] = rt.resolved_moe_comm.value.enable_fused_mc2
    stack_options = ResolvedStackOptions(stack_id=stack_id, track=track, requested_mechanisms=tuple(sorted(req_mech.items())), effective_mechanisms=tuple(sorted(eff_mech.items())))
    domain: WorkloadDomain = "diffusion" if model.domain == "diffusion" else "llm"
    work_unit: WorkUnitKind = "denoise_timestep" if domain == "diffusion" else "prefill_decode_step"
    ready_state: Slot[ReadyStateAssumption] = Slot.of(ReadyStateAssumption(source="pre_populated_hbm", context_tokens=max(1, request.context or 1024), layout="ND")) if dep_mode == "pd_decode" else EMPTY_SLOT
    spec_in = rt.speculative_input
    spec_policy: Slot[SpeculativeWorkloadPolicy] = Slot.of(SpeculativeWorkloadPolicy.create(spec_method=spec_in.spec_method, num_speculative_tokens=spec_in.num_speculative_tokens)) if (spec_in.spec_method and spec_in.num_speculative_tokens > 0) else EMPTY_SLOT
    scenario_contract = ScenarioContract(
        deployment_mode=dep_mode, deployment_mode_origin="serving_pool", workload_domain=domain, work_unit_kind=work_unit,
        model=model, checkpoint=checkpoint, stack_id=stack_id, stack_track=track, stack_options=stack_options,
        quant_plan=quant_plan, lowering_plan=lowering_plan, hardware=hardware, primitive_table_digest="", optimization_mode=opt_mode,
        limits=ConcurrencyLimits(runtime_max_num_seqs=Slot.of(rt.max_num_seqs), runtime_max_num_seqs_origin="case_runtime"),
        workload=Slot.of(case.workload), num_devices=Slot.of(max(1, len(hardware.dies))),
        ready_state=ready_state, speculative_policy=spec_policy, parallel=Slot.of(rt.parallel),
    )
    return scenario_contract, quant_plan, lowering_plan


__all__ = ["RuntimeBridgeBundle", "bridge_case_to_contracts", "bridge_scenario_to_contracts", "bridge_step_to_runtime", "register_stack_hooks"]
