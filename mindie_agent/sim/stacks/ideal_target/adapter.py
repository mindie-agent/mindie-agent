# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Hardware-limit target-modeling ``RuntimeStackAdapter`` (``ideal-target``).

[Role] Implement the built-in ``ideal-target`` runtime stack plugin for pure
  hardware-limit and Pillar A/B/C target modeling on ``Engine`` across LLM,
  VLM, and Diffusion workloads while preserving exact on-disk
  ``CheckpointQuantMap`` precision boundaries.
[Invariants] Strictly honors ``CheckpointQuantMap`` lookup precedence
  (``layer_exceptions`` -> ``ignored_modules`` -> ``rules``), never guesses
  unknown weight tags, allocates zero redundant prepared weight copies, never
  fabricates LLM KV-Cache on diffusion phases, and never imports ``export/``
  or ``compose/``.
[Timeouts & Locks] Bounded read of sibling ``manifest.json`` (< 50 MiB); pure
  in-memory planning thereafter; no locks.
[Side-Effect Policy] Read-only over local manifest and immutable L0 contracts;
  zero filesystem writes or device context initialization.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from mindie_agent.sim.catalog.cache_ownership import _draft_cache_parallel
from mindie_agent.sim.catalog.draft import draft_quant, optional_draft_spec
from mindie_agent.sim.catalog.draft_geometry import draft_layer_plans
from mindie_agent.sim.catalog.draft_spec import effective_draft_context_cap
from mindie_agent.sim.catalog.npu_checkpoints import _classify_from_quant_spec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap, ModelScope, TensorQuantRule
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import is_wire_null, wire_array
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec, QuantSpec
from mindie_agent.sim.schema.operators import (
    KERNEL_READINESS_VALUES,
    KernelReadiness,
    TensorPrecisionABI,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import (
    CAPTURE_MODES,
    FRAMEWORK_REWRITE_KINDS,
    REWRITE_TRACKS,
    CacheStateABI,
    CaptureBucketRule,
    CaptureMode,
    FrameworkRewriteKind,
    IterationDecision,
    IterationSchedulerState,
    LaunchConfigCodec,
    ResolvedStackOptions,
    RewriteTrack,
    RuntimeQuantPlan,
    SchedulerDone,
    SchedulingContract,
    StackCapabilitySpec,
    StackLoweringPlan,
    StackTrack,
    StackValue,
    StarsSubmitPolicy,
    StreamLaneBudget,
    StreamOverlapPolicy,
    WaitForEvent,
    resolve_checkpoint_cache_abis,
    resolve_checkpoint_tensor_abi,
    validate_checkpoint_cache_tags,
)
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from ..protocol import (
    checkpoint_layer_prefix,
    checkpoint_layer_roles,
    load_builtin_manifest,
    manifest_capabilities,
    manifest_labels,
    native_float_dtype,
    positive_option_int,
    ready_requests_by_priority,
    resolve_stack_tensor_quant,
    stack_integer,
    stack_label,
    stack_layer_plans,
    stack_partition,
    stars_replay_mode,
)

MANIFEST_PATH = Path(__file__).resolve().parents[2] / "_data" / "stacks" / "ideal_target.json"
DEFAULT_KV_BLOCK_SIZE = 128
DEFAULT_LATENT_PATCHES = 4096
DEFAULT_CFG_BRANCHES = 2
DEFAULT_TEXT_ENCODE_TOKENS = 256
DEFAULT_FULL_CAPTURE_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
DEFAULT_PIECEWISE_BUCKETS: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048)
DEFAULT_STARS_FIFO_LANES = 2
DEFAULT_STARS_QUEUE_DEPTH = 8
MX_BLOCK_ELEMENTS = 32
FP8_BLOCK_ELEMENTS = 128
INT4_GROUP_ELEMENTS = 128
FP32_SCALE_BYTES = 4
FP16_SCALE_BYTES = 2
E8M0_SCALE_BYTES = 1
KV_CACHE_PLANES = 2
DIFFUSION_PHASES = frozenset({"denoise_step", "vae_decode", "text_encode"})
LLM_PHASES = frozenset({"prefill", "decode", "mixed"})
_ZERO_NEURAL_DRAFT_METHODS = frozenset({"ngram", "ngram_gpu"})
_NONCAUSAL_BLOCK_DRAFT_METHODS = frozenset({"dspark", "dflash"})

class _DraftCachePlacement(Protocol):
    def __call__(self, model: ModelSpec, parallel: ParallelSpec, draft_kind: str, /, *, interleave: int) -> ParallelSpec: ...


_draft_cache_placement: _DraftCachePlacement = _draft_cache_parallel
_draft_quantization: Callable[[ModelSpec, DraftSpec], QuantSpec] = draft_quant
_draft_layers: Callable[[ModelSpec, str], tuple[LayerPlan, ...]] = draft_layer_plans
_draft_context_cap: Callable[[DraftSpec, Sequence[tuple[str, JsonValue]]], int] = effective_draft_context_cap


_abi_for_raw_tag = resolve_checkpoint_tensor_abi


def _draft_role_aliases(logical_role: str) -> tuple[str, ...]:
    """Expand canonical unfused draft role names to checkpoint naming conventions."""
    if logical_role == "self_attn.q_a_proj":
        return (logical_role, "attn.wq_a")
    if logical_role == "self_attn.q_b_proj":
        return (logical_role, "attn.wq_b")
    if logical_role == "self_attn.kv_a_proj_with_mqa":
        return (logical_role, "attn.wkv")
    if logical_role == "self_attn.o_proj":
        return (logical_role, "attn.wo_a", "attn.wo_b")
    if logical_role.startswith("mlp.experts."):
        parts = logical_role.split(".")
        if len(parts) == 4:
            eid, proj = parts[2], parts[3]
            short = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}.get(proj)
            if short:
                return (logical_role, f"ffn.experts.{eid}.{short}")
    if logical_role.startswith("mlp.shared_experts."):
        proj = logical_role.rsplit(".", 1)[-1]
        short = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}.get(proj)
        singular = f"mlp.shared_expert.{proj}"
        return (
            (logical_role, singular, f"ffn.shared_experts.{short}")
            if short else (logical_role, singular)
        )
    return (logical_role,)


def _draft_native_base_layers(model: ModelSpec) -> int:
    """Resolve the untrimmed target body layer count for appended-layer MTP lookup."""
    facts = dict(model.catalog_facts)
    source_layers = facts.get("source_body_layers", 0)
    mlp_layers = facts.get("mlp_layer_types")
    layers = facts.get("layer_types")
    return max(
        int(model.body_layers or model.layers),
        stack_integer(source_layers, "ideal_target_source_layers_invalid") if source_layers else 0,
        len(mlp_layers) if isinstance(mlp_layers, (tuple, list, str, dict)) else 0,
        len(layers) if isinstance(layers, (tuple, list, str, dict)) else 0,
    )


def _resolve_draft_tag_and_rule(
    checkpoint: CheckpointQuantMap,
    *,
    draft_kind: str,
    prefix: str,
    local_idx: int,
    offset_id: int,
    logical_role: str,
    expert_id: Slot[int],
    draft_qspec: Slot[QuantSpec] = EMPTY_SLOT,
    native_dtype: str = "bf16",
) -> tuple[str, str, Slot[TensorQuantRule]]:
    """Resolve one neural draft tensor against checkpoint draft/offset paths."""
    draft_prefix = "dspark.layers" if draft_kind == "dspark" else "mtp.layers"
    role_aliases = _draft_role_aliases(logical_role)
    candidates: list[tuple[str, ModelScope, int]] = []
    for role_alias in role_aliases:
        candidates.append((f"{draft_prefix}.{local_idx}.{role_alias}", "draft", local_idx))
        candidates.append((f"{draft_kind}.{local_idx}.{role_alias}", "draft", local_idx))
    for role_alias in role_aliases:
        candidates.append((f"{draft_prefix}.{offset_id}.{role_alias}", "draft", offset_id))
        candidates.append((f"{prefix}.{offset_id}.{role_alias}", "draft", offset_id))
        candidates.append((f"{prefix}.{offset_id}.{role_alias}", "target", offset_id))
    index = checkpoint.rule_index
    for tensor_path, scope_try, lid_try in candidates:
        weight_path = f"{tensor_path}.weight"
        for probe in (tensor_path, weight_path):
            exc = checkpoint.resolve_exception_or_ignored(
                probe, scope=scope_try, source_native_layer_id=Slot.of(lid_try), expert_id=expert_id,
            )
            if exc.found:
                return tensor_path, exc.value, EMPTY_SLOT
        for probe in (tensor_path, weight_path):
            rule = index.resolve_rule(
                probe, scope=scope_try, source_native_layer_id=Slot.of(lid_try), expert_id=expert_id,
            )
            if rule.found:
                return tensor_path, rule.value.raw_tag, Slot.of(rule.value)
    primary_path = candidates[0][0]
    if checkpoint.source_format == "modelslim_description":
        return primary_path, "FLOAT", EMPTY_SLOT
    if (
        checkpoint.source_format in {"explicit_synthetic_preset", "unquantized_native"}
        and draft_qspec.present
    ):
        role_cat = "routed_expert" if expert_id.present else "dense"
        classified = _classify_from_quant_spec(role_cat, draft_qspec.value, native_format=native_dtype)
        return primary_path, classified.raw_tag, EMPTY_SLOT
    raw_tag, matched_rule = resolve_stack_tensor_quant(
        checkpoint,
        primary_path,
        scope="draft",
        source_native_layer_id=Slot.of(local_idx),
        expert_id=expert_id,
    )
    return primary_path, raw_tag, matched_rule


def _draft_invocation_count(spec_method: str, spec_k: int) -> int:
    k = max(0, int(spec_k))
    if k <= 0:
        return 0
    norm = str(spec_method or "").strip().lower()
    if norm in _ZERO_NEURAL_DRAFT_METHODS:
        return 0
    if norm in _NONCAUSAL_BLOCK_DRAFT_METHODS:
        return 1
    return k


def _normalize_capture_mode(raw: JsonValue, default: CaptureMode) -> CaptureMode:
    if is_wire_null(raw):
        return default
    text = str(raw).strip().lower()
    if text == "eager":
        return "none"
    if text not in CAPTURE_MODES:
        raise ModelingError(f"ideal_target_capture_mode_invalid:{raw!r}")
    return stack_label(text, CAPTURE_MODES, "capture_mode")


def _schedule_one_step(
    state: IterationSchedulerState,
    *,
    phase: str,
    speculative_k: int,
    effective: Mapping[str, StackValue],
) -> IterationDecision:
    if not state.ready_request_ids:
        if state.in_flight_completions:
            next_ms = min(ts for _, ts in state.in_flight_completions)
            return WaitForEvent(reason="completion", until_ms=Slot.of(next_ms))
        return SchedulerDone(completed_requests=len(state.request_progress))
    priorities = dict(state.request_priorities)
    progress = {rid: (ctx, rem) for rid, ctx, rem in state.request_progress}
    prefixes = dict(state.prefix_hits)
    ordered = ready_requests_by_priority(state)
    views: list[RequestView] = []
    batch_budget = state.max_num_batched_tokens
    used_tokens = 0
    if phase in DIFFUSION_PHASES:
        if phase == "denoise_step":
            q_len = stack_integer(effective.get("tokens_per_denoise_step", DEFAULT_LATENT_PATCHES * DEFAULT_CFG_BRANCHES), "ideal_target_diffusion_option_invalid")
            exec_mode = "denoise_timestep"
        elif phase == "text_encode":
            q_len = stack_integer(effective.get("text_encode_tokens", DEFAULT_TEXT_ENCODE_TOKENS), "ideal_target_diffusion_option_invalid")
            exec_mode = "text_encode"
        else:
            q_len = stack_integer(effective.get("latent_patches", DEFAULT_LATENT_PATCHES), "ideal_target_diffusion_option_invalid")
            exec_mode = "vae_decode"
        for rid in ordered:
            if len(views) >= state.max_num_seqs:
                break
            if used_tokens + q_len > batch_budget:
                continue
            views.append(
                RequestView.create(
                    request_id=rid,
                    q_len=q_len,
                    context=0,
                    samples=False,
                    phase=phase,
                    semantic_phase=phase,
                    execution_mode=exec_mode,
                    priority=priorities.get(rid, 0),
                    draft_verify=False,
                    draft_prepare=False,
                )
            )
            used_tokens += q_len
    else:
        input_budget = (
            min(batch_budget, state.max_num_input_tokens.value)
            if state.max_num_input_tokens.present
            else batch_budget
        )
        used_input_tokens = 0
        for rid in ordered:
            if len(views) >= state.max_num_seqs or used_tokens >= batch_budget:
                break
            ctx, rem = progress.get(rid, (0, 0 if phase == "decode" else 1))
            is_decode_req = phase == "decode" or (phase == "mixed" and rem <= 0)
            if is_decode_req:
                q_len = 1
                draft_proposals = speculative_k
                step_tokens = q_len + draft_proposals
                if used_tokens + step_tokens > batch_budget:
                    continue
                req_phase = "decode"
                samples = True
            else:
                raw_q = max(1, rem)
                avail = min(batch_budget - used_tokens, input_budget - used_input_tokens)
                if avail <= 0:
                    continue
                if state.chunked_prefill:
                    q_len = min(raw_q, avail)
                elif raw_q <= avail:
                    q_len = raw_q
                else:
                    continue
                draft_proposals = 0
                step_tokens = q_len
                req_phase = "prefill"
                samples = q_len >= raw_q
                used_input_tokens += q_len
            views.append(
                RequestView.create(
                    request_id=rid,
                    q_len=q_len,
                    context=ctx,
                    samples=samples,
                    phase=req_phase,
                    prefix_tokens=prefixes.get(rid, 0),
                    priority=priorities.get(rid, 0),
                    draft_verify=(draft_proposals > 0),
                    draft_prepare=(draft_proposals > 0),
                    draft_proposal_tokens=draft_proposals,
                )
            )
            used_tokens += step_tokens
    if not views:
        if state.in_flight_completions:
            next_ms = min(ts for _, ts in state.in_flight_completions)
            return WaitForEvent(reason="completion", until_ms=Slot.of(next_ms))
        raise ModelingError(
            f"iteration_step_exceeds_token_budget:stack=ideal-target:phase={phase}:budget={batch_budget}"
        )
    return IterationPlan(
        requests=tuple(views),
        reason="scheduled",
        all_request_ids=state.ready_request_ids,
    )


class IdealTargetStackAdapter:
    """Pure hardware-limit / target-modeling ``RuntimeStackAdapter``."""

    default_track: Slot[StackTrack] = Slot.of("target")

    def __init__(self, manifest: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT) -> None:
        raw = dict(manifest.value) if manifest.present else dict(load_builtin_manifest(MANIFEST_PATH, "ideal-target"))
        self._manifest = raw
        self._capabilities = manifest_capabilities(raw)

    def capabilities(self) -> StackCapabilitySpec:
        return self._capabilities

    def default_checkpoint_for(
        self, canonical_model: str, hardware: Hardware
    ) -> Slot[str]:
        del canonical_model, hardware
        return Slot()

    def resolve_options(
        self,
        model: ModelSpec,
        hardware: Hardware,
        parallel: ParallelSpec,
        *,
        role: str,
        track: StackTrack,
        requested_options: Mapping[str, JsonValue],
        field_origins: Mapping[str, str],
    ) -> ResolvedStackOptions:
        del model, field_origins
        if track not in self._capabilities.supported_tracks:
            raise ModelingError(
                f"stack_track_unsupported:stack={self._capabilities.stack_id}:track={track}"
            )
        req = dict(requested_options)
        dispositions: list[tuple[str, str, str]] = []
        enforce_eager = req.get("enforce_eager") is True or track == "eager"
        default_cap: CaptureMode = "none" if enforce_eager else "full_and_piecewise"
        cap_mode: CaptureMode = "none" if enforce_eager else _normalize_capture_mode(req.get("capture_mode", JsonNull.NULL), default_cap)
        declared_k = req.get("speculative_k", JsonNull.NULL)
        if is_wire_null(declared_k) or not declared_k:
            declared_k = req.get("num_speculative_tokens", JsonNull.NULL)
        spec_k = stack_integer(declared_k, "ideal_target_speculative_tokens_invalid") if not is_wire_null(declared_k) else 0
        spec_cfg_req = req.get("speculative_config")
        declared_method = req.get("spec_method", JsonNull.NULL)
        if (is_wire_null(declared_method) or not declared_method) and isinstance(spec_cfg_req, dict):
            declared_method = spec_cfg_req.get("method", JsonNull.NULL)
        spec_method = str(declared_method).strip().lower() if declared_method and not is_wire_null(declared_method) else ""
        verify_stride = max(1, 1 + spec_k)
        full_keys = (
            ()
            if cap_mode in {"none", "piecewise"}
            else tuple(k * verify_stride for k in DEFAULT_FULL_CAPTURE_BUCKETS)
        )
        pw_keys = () if cap_mode in {"none", "full", "decode_only_graph_capture"} else DEFAULT_PIECEWISE_BUCKETS
        capture_rule = CaptureBucketRule(
            mode=cap_mode,
            full_keys=full_keys,
            piecewise_keys=pw_keys,
            verify_stride=verify_stride,
            fallback_mode="piecewise" if cap_mode == "full_and_piecewise" else "eager",
        )
        raw_kv_block = req.get("kv_block_size", JsonNull.NULL)
        kv_block_size = (
            positive_option_int(raw_kv_block, "ideal_target_kv_block_size_invalid")
            if not is_wire_null(raw_kv_block)
            else DEFAULT_KV_BLOCK_SIZE
        )
        overlaps: tuple[str, ...] = ()
        stream_policy: Slot[StreamOverlapPolicy] = EMPTY_SLOT
        if track == "target" and not enforce_eager:
            overlaps = ("shared_expert", "comm_compute") if parallel.world_size > 1 else ("shared_expert",)
            stream_policy = Slot.of(StreamOverlapPolicy(
                lanes=(
                    StreamLaneBudget(stream_id="main", die_id=0),
                    StreamLaneBudget(stream_id="aux", die_id=0),
                ),
                service_terminal="step_done",
                enabled_overlaps=overlaps,
            ))
        opt_mode = str(req.get("optimization_mode", "modeling" if track == "target" else "simulation")).strip().lower()
        if opt_mode not in {"simulation", "modeling"}:
            raise ModelingError(f"ideal_target_optimization_mode_invalid:{opt_mode!r}")
        for key in sorted(req):
            dispositions.append((key, "accepted", "ideal_target_option_applied"))
        effective: dict[str, StackValue] = {
            "capture_mode": "eager" if cap_mode == "none" else cap_mode,
            "kv_block_size": kv_block_size,
            "optimization_mode": opt_mode,
            "role": role,
            "arch_family": hardware.arch_family,
            "pillar_abc_exploration": (track == "target" and opt_mode == "modeling"),
            "speculative_k": spec_k,
        }
        if spec_method:
            effective["spec_method"] = spec_method
        if req.get("kv_cache_dtype") and req["kv_cache_dtype"] is not JsonNull.NULL:
            effective["kv_cache_dtype"] = str(req["kv_cache_dtype"]).strip()
        if req.get("kv_cache_dtype_explicit") and req["kv_cache_dtype_explicit"] is not JsonNull.NULL:
            effective["kv_cache_dtype_explicit"] = bool(req["kv_cache_dtype_explicit"])
        if req.get("indexer_kv_dtype") and req["indexer_kv_dtype"] is not JsonNull.NULL:
            effective["indexer_kv_dtype"] = str(req["indexer_kv_dtype"]).strip()
        if req.get("indexer_kv_dtype_explicit") and req["indexer_kv_dtype_explicit"] is not JsonNull.NULL:
            effective["indexer_kv_dtype_explicit"] = bool(req["indexer_kv_dtype_explicit"])
        if req.get("pp_layer_partition") and req["pp_layer_partition"] is not JsonNull.NULL:
            part_vals: list[int] = []
            for v in wire_array(req["pp_layer_partition"], "ideal_target_pp_partition_invalid"):
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise ModelingError(f"ideal_target_pp_partition_invalid:{v!r}")
                part_vals.append(int(v))
            effective["pp_layer_partition"] = tuple(part_vals)
        if not is_wire_null(req.get("draft_max_model_len", JsonNull.NULL)):
            effective["draft_max_model_len"] = positive_option_int(
                req["draft_max_model_len"], "ideal_target_draft_max_model_len_invalid",
            )
        if any(k in req for k in ("latent_patches", "cfg_branches", "text_encode_tokens")):
            patches = positive_option_int(req.get("latent_patches", DEFAULT_LATENT_PATCHES), "diffusion_latent_patches_invalid")
            cfg = positive_option_int(req.get("cfg_branches", DEFAULT_CFG_BRANCHES), "diffusion_cfg_branches_invalid")
            text_toks = positive_option_int(req.get("text_encode_tokens", DEFAULT_TEXT_ENCODE_TOKENS), "diffusion_text_tokens_invalid")
            effective["latent_patches"] = patches
            effective["cfg_branches"] = cfg
            effective["text_encode_tokens"] = text_toks
            effective["tokens_per_denoise_step"] = patches * cfg
        return ResolvedStackOptions(
            stack_id=self._capabilities.stack_id,
            track=track,
            requested_mechanisms=tuple(sorted(req.items())),
            effective_mechanisms=tuple(sorted(effective.items())),
            dispositions=tuple(dispositions),
            capture_rule=Slot.of(capture_rule),
            graph_capture_mode=cap_mode,
            graph_capture_keys=full_keys,
            piecewise_capture_keys=pw_keys,
            stream_policy=stream_policy,
            collective_policy=(("overlap_enabled", bool(overlaps)),),
        )

    def resolve_quant_instantiation(
        self,
        model: ModelSpec,
        checkpoint: CheckpointQuantMap,
        hardware: Hardware,
        parallel: ParallelSpec,
        options: ResolvedStackOptions,
        *,
        role: str,
        phase: str,
    ) -> RuntimeQuantPlan:
        """[Cohesive-Pipeline] Resolve target-stack tensor, cache, and recurrent quantization ABIs in one pass."""
        del hardware
        if phase not in self._capabilities.supported_phases:
            raise ModelingError(
                f"stack_phase_unsupported:stack={self._capabilities.stack_id}:phase={phase}"
            )
        native_dtype = native_float_dtype(model, checkpoint, error=f"ideal_target_native_dtype_required:{model.name}")
        for tag in sorted(checkpoint.all_rule_tags):
            _abi_for_raw_tag(tag, native_dtype)
        validate_checkpoint_cache_tags(checkpoint, native_dtype)
        layers = stack_layer_plans(model)
        is_diffusion = phase in DIFFUSION_PHASES
        prefix = checkpoint_layer_prefix(checkpoint, is_diffusion=is_diffusion)
        port_abis: list[tuple[tuple[str, int, str], TensorPrecisionABI]] = []
        dispositions: list[tuple[str, str, str]] = []
        for plan in layers:
            native_id = plan.native_layer_id if plan.native_layer_id >= 0 else plan.index
            for logical_role, expert_id in checkpoint_layer_roles(plan, checkpoint, is_diffusion=is_diffusion):
                tensor_path = f"{prefix}.{native_id}.{logical_role}"
                raw_tag, matched_rule = resolve_stack_tensor_quant(
                    checkpoint,
                    tensor_path,
                    scope="target",
                    source_native_layer_id=Slot.of(native_id),
                    expert_id=expert_id,
                )
                abi = _abi_for_raw_tag(
                    raw_tag, native_dtype, matched_rule,
                    role=role, is_routed_expert=Slot.of(expert_id.present),
                )
                port_abis.append((("target", plan.index, logical_role), abi))
                dispositions.append((tensor_path, raw_tag, "checkpoint_precision_honored"))
        eff = dict(options.effective_mechanisms)
        spec_k = stack_integer(eff.get("speculative_k") or 0, "ideal_target_speculative_tokens_invalid")
        spec_method = str(eff.get("spec_method", "") or "")
        draft_invocations = _draft_invocation_count(spec_method, spec_k)
        aux = model.auxiliary.value if model.auxiliary.present else None
        draft_kind = ""
        draft_plans: tuple[LayerPlan, ...] = ()
        draft_geometry: Slot[DraftSpec] = EMPTY_SLOT
        draft_qspec: Slot[QuantSpec] = EMPTY_SLOT
        if not is_diffusion and draft_invocations > 0 and aux is not None:
            draft_kind = (
                "dspark"
                if (spec_method in _NONCAUSAL_BLOCK_DRAFT_METHODS and aux.dspark.present)
                else ("mtp" if aux.mtp.present else ("dspark" if aux.dspark.present else ""))
            )
            if draft_kind:
                draft_spec = optional_draft_spec(model, draft_kind)
                draft_geometry = Slot.of(draft_spec)
                if model.quant.present:
                    draft_qspec = Slot.of(_draft_quantization(model, draft_spec))
                draft_plans = _draft_layers(model, draft_kind)
                start_id = _draft_native_base_layers(model)
                for d_plan in draft_plans:
                    local_idx = int(d_plan.index)
                    offset_id = (
                        int(d_plan.native_layer_id)
                        if int(d_plan.native_layer_id) >= 0
                        else (start_id + local_idx)
                    )
                    for logical_role, expert_id in checkpoint_layer_roles(d_plan, checkpoint, is_diffusion=False):
                        d_path, d_tag, d_rule = _resolve_draft_tag_and_rule(
                            checkpoint,
                            draft_kind=draft_kind,
                            prefix=prefix,
                            local_idx=local_idx,
                            offset_id=offset_id,
                            logical_role=logical_role,
                            expert_id=expert_id,
                            draft_qspec=draft_qspec,
                            native_dtype=native_dtype,
                        )
                        d_abi = _abi_for_raw_tag(
                            d_tag, native_dtype, d_rule,
                            role=role, is_routed_expert=Slot.of(expert_id.present),
                        )
                        port_abis.append((("draft", local_idx, logical_role), d_abi))
                        dispositions.append((d_path, d_tag, "checkpoint_precision_honored"))

        if is_diffusion:
            kv_abis: tuple[CacheStateABI, ...] = ()
            idx_abis: tuple[CacheStateABI, ...] = ()
            rec_abis: tuple[CacheStateABI, ...] = ()
        else:
            kv_block = stack_integer(eff.get("kv_block_size") or DEFAULT_KV_BLOCK_SIZE, "ideal_target_kv_block_size_invalid")
            pp_part = stack_partition(eff.get("pp_layer_partition", JsonNull.NULL))
            default_kv_tag = str(eff.get("kv_cache_dtype") or "")
            default_idx_tag = str(eff.get("indexer_kv_dtype") or "")
            kv_abis, idx_abis, rec_abis = resolve_checkpoint_cache_abis(
                layers, checkpoint, parallel, native_dtype,
                role=role, phase=phase, kv_block_size=kv_block,
                pp_layer_partition=pp_part, total_layers=Slot.of(model.layers),
                default_kv_tag=default_kv_tag, default_index_tag=default_idx_tag,
                kv_tag_override_explicit=bool(eff.get("kv_cache_dtype_explicit", False)),
                index_tag_override_explicit=bool(eff.get("indexer_kv_dtype_explicit", False)),
            )
            if draft_plans:
                raw_dml = stack_integer(eff.get("draft_max_model_len") or 0, "ideal_target_draft_max_model_len_invalid")
                d_cap_val = _draft_context_cap(draft_geometry.value, (("draft_max_model_len", raw_dml),))
                d_cap = Slot.of(d_cap_val) if d_cap_val > 0 else EMPTY_SLOT
                draft_kv_tag = draft_qspec.value.kv_dtype.strip() if draft_qspec.present else ""
                draft_idx_tag = draft_qspec.value.index_dtype.strip() if draft_qspec.present else ""
                target_kv_low = model.kv_dtype.strip().lower()
                target_idx_low = (
                    model.quant.value.index_dtype.strip().lower()
                    if model.quant.present else ""
                )
                eff_draft_kv = (
                    draft_kv_tag.upper()
                    if (draft_kv_tag and (draft_kv_tag.lower() != target_kv_low or not checkpoint.cache_rule.kv_tag))
                    else checkpoint.cache_rule.kv_tag
                )
                eff_draft_idx = (
                    draft_idx_tag.upper()
                    if (draft_idx_tag and (draft_idx_tag.lower() != target_idx_low or not checkpoint.cache_rule.index_tag))
                    else checkpoint.cache_rule.index_tag
                )
                draft_cache_rule = replace(
                    checkpoint.cache_rule,
                    kv_tag=eff_draft_kv,
                    index_tag=eff_draft_idx,
                    layer_scoped_kv=(),
                    layer_scoped_index=(),
                )
                draft_ckpt = replace(checkpoint, cache_rule=draft_cache_rule)
                draft_parallel = _draft_cache_placement(model, parallel, draft_kind, interleave=kv_block)
                orig_digest = checkpoint.digest()
                last_stage = max(0, int(parallel.pp) - 1)
                d_kv, d_idx, d_rec = resolve_checkpoint_cache_abis(
                    draft_plans, draft_ckpt, draft_parallel, native_dtype,
                    role=role, phase=phase, kv_block_size=kv_block,
                    stage=Slot.of(last_stage),
                    default_kv_tag=draft_kv_tag or default_kv_tag,
                    default_index_tag=draft_idx_tag or default_idx_tag,
                )
                d_kv = tuple(replace(abi, checkpoint_digest=orig_digest, draft_context_cap=d_cap) for abi in d_kv)
                d_idx = tuple(replace(abi, checkpoint_digest=orig_digest, draft_context_cap=d_cap) for abi in d_idx)
                d_rec = tuple(replace(abi, checkpoint_digest=orig_digest, draft_context_cap=d_cap) for abi in d_rec)
                kv_abis = (*kv_abis, *d_kv)
                idx_abis = (*idx_abis, *d_idx)
                rec_abis = (*rec_abis, *d_rec)
        return RuntimeQuantPlan(
            checkpoint_digest=checkpoint.digest(),
            stack_id=self._capabilities.stack_id,
            port_abis=tuple(port_abis),
            packed_groups=(),
            kv_cache_abi=kv_abis,
            index_cache_abi=idx_abis,
            recurrent_state_abi=rec_abis,
            prepared_weights=(),
            dispositions=tuple(dispositions),
            provenance=checkpoint.provenance.origin,
        )

    def select_lowering_plan(
        self,
        model: ModelSpec,
        quant_plan: RuntimeQuantPlan,
        hardware: Hardware,
        parallel: ParallelSpec,
        options: ResolvedStackOptions,
    ) -> StackLoweringPlan:
        del model, quant_plan, hardware, parallel
        eff = dict(options.effective_mechanisms)
        opt_mode = str(eff.get("optimization_mode", "modeling" if options.track == "target" else "simulation"))
        spec_k = stack_integer(eff.get("speculative_k") or 0, "ideal_target_speculative_tokens_invalid")
        spec_method = str(eff.get("spec_method", "") or "")
        draft_invocations = _draft_invocation_count(spec_method, spec_k)
        if options.track == "eager":
            allowed_tracks: tuple[RewriteTrack, ...] = ()
            allowed_classes: frozenset[KernelReadiness] = frozenset({"shipping"})
            allowed_fw: tuple[FrameworkRewriteKind, ...] = ()
            passes: tuple[str, ...] = ()
        elif opt_mode == "simulation" or options.track in {"shipping", "proposed"}:
            allowed_tracks = ("config",)
            allowed_classes = (
                frozenset({"shipping", "proposed_pr"})
                if options.track == "proposed"
                else frozenset({"shipping"})
            )
            allowed_fw = ()
            passes = ("activation_quantization",)
        else:
            allowed_tracks = tuple(stack_label(label, REWRITE_TRACKS, "allowed_rewrite_tracks") for label in manifest_labels(self._manifest["allowed_rewrite_tracks"], "allowed_rewrite_tracks"))
            allowed_classes = frozenset(stack_label(label, KERNEL_READINESS_VALUES, "allowed_rewrite_classes") for label in manifest_labels(self._manifest["allowed_rewrite_classes"], "allowed_rewrite_classes"))
            allowed_fw = tuple(stack_label(label, FRAMEWORK_REWRITE_KINDS, "allowed_framework_rewrites") for label in manifest_labels(self._manifest["allowed_framework_rewrites"], "allowed_framework_rewrites"))
            passes = manifest_labels(self._manifest.get("lowering_passes", ["activation_quantization"]), "lowering_passes")
        replay_mode = stars_replay_mode(options.capture_rule, options.graph_capture_mode)
        scheduling = SchedulingContract(
            capture_bucket_rule=options.capture_rule,
            stars_submit_policy=(
                StarsSubmitPolicy(
                    die_id=0,
                    stream_id="main",
                    owner_kind="aic",
                    fifo_lanes=DEFAULT_STARS_FIFO_LANES,
                    queue_depth=DEFAULT_STARS_QUEUE_DEPTH,
                    replay_mode=replay_mode,
                ),
            ),
            stream_overlap_policy=options.stream_policy,
            chunked_prefill_enabled=True,
            speculative_proposal_count=spec_k,
            draft_invocation_count=draft_invocations,
        )
        return StackLoweringPlan(
            stack_id=self._capabilities.stack_id,
            track=options.track,
            recipe_bindings=(),
            lowering_passes=passes,
            allowed_rewrite_classes=allowed_classes,
            allowed_rewrite_tracks=allowed_tracks,
            allowed_framework_rewrites=allowed_fw,
            scheduling=scheduling,
            binding_origins=(("stack", "stack_profile"),),
            collective_policy=options.collective_policy,
        )

    def plan_iteration(
        self,
        model: ModelSpec,
        state: IterationSchedulerState,
        options: ResolvedStackOptions,
        *,
        phase: str,
    ) -> IterationDecision:
        del model
        if phase not in self._capabilities.supported_phases:
            raise ModelingError(
                f"stack_phase_unsupported:stack={self._capabilities.stack_id}:phase={phase}"
            )
        eff = dict(options.effective_mechanisms)
        spec_k = stack_integer(eff.get("speculative_k") or 0, "ideal_target_speculative_tokens_invalid")
        return _schedule_one_step(state, phase=phase, speculative_k=spec_k, effective=eff)

    @property
    def launch_codec(self) -> Slot[LaunchConfigCodec]:
        return Slot()


__all__ = ["IdealTargetStackAdapter", "MANIFEST_PATH"]
