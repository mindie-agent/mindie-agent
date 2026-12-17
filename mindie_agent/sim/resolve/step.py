# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dynamic single-step execution policy resolution (Stage 2 of clean-sheet L2).

[Role] Bind a reusable static ``ResolvedScenario`` with one dynamic
  ``StepWorkloadRequest`` (``DecodeRequest``, ``PrefillRequest``,
  ``VerifyRequest``, or ``DenoiseRequest``) to produce a frozen ``ResolvedStep``
  carrying canonical ``RequestView`` rows, capture bucket & verify width,
  active execution mechanisms, logical ``kv_step_read_tokens``, and a
  deterministic step-level ``resolved_digest``.
[Invariants] Strictly pure and fast; never re-loads catalog models or hardware
  primitive tables. ``kv_step_read_tokens`` reflects actual logical per-step
  reads (bounded by ``index_topk`` under DSA), never full allocated KV pool size.
[Timeouts & Locks] Pure frozen computation; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from typing import Final, Literal

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder, canonical_sha256
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue, LookupResult
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import encode_json
from mindie_agent.sim.schema.step import Phase, Scope, StepRequest
from mindie_agent.sim.spec.diagnostics import invalid_value_error
from mindie_agent.sim.spec.overrides import is_set
from mindie_agent.sim.spec.types import (
    DecodeRequest,
    DenoiseRequest,
    GraphCaptureMode,
    PrefillRequest,
    RequestView,
    StepWorkloadRequest,
    VerifyRequest,
)

from . import modes
from .deployment import resolve_admission_mode
from .scenario import ResolvedScenario
from .stack_solvers import select_capture_bucket

StepPhaseKind = Literal["prefill", "decode", "verify", "denoise"]

_REPLICA_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:iter_)?r|rep|replica|dp|capacity)(\d+)[_:-]|^(?:decode|prefill|verify|denoise|req):(\d+)(?::|$)"
)


@dataclass(frozen=True, slots=True)
class StepIdentity:
    """First-class explicit step execution identity across DP, requests, padding, speculation, state, and capture."""

    scenario_resolved_digest: str = ""
    phase: StepPhaseKind = "decode"
    capture_mode: GraphCaptureMode = "eager"
    capture_bucket: int = 0
    verify_width: int = 1
    recover_ssm_active: bool = False
    state_version: int = 0
    requests_by_replica: tuple[tuple[int, tuple[RequestView, ...]], ...] = ()
    per_rank_valid_tokens: tuple[int, ...] = ()
    per_rank_allocated_tokens: tuple[int, ...] = ()
    per_rank_capture_buckets: tuple[int, ...] = ()
    kv_step_read_tokens: int = 0
    active_mechanisms: tuple[str, ...] = ()
    implicit_replicated: bool = False
    denoise_step_index: int = -1
    denoise_total_steps: int = 0
    denoise_cfg_scale: int = 1
    identity_sha256: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "scenario_resolved_digest": encode(self.scenario_resolved_digest),
            "phase": encode(self.phase),
            "capture_mode": encode(self.capture_mode),
            "capture_bucket": encode(self.capture_bucket),
            "verify_width": encode(self.verify_width),
            "recover_ssm_active": encode(self.recover_ssm_active),
            "state_version": encode(self.state_version),
            "requests_by_replica": encode(self.requests_by_replica),
            "per_rank_valid_tokens": encode(self.per_rank_valid_tokens),
            "per_rank_allocated_tokens": encode(self.per_rank_allocated_tokens),
            "per_rank_capture_buckets": encode(self.per_rank_capture_buckets),
            "kv_step_read_tokens": encode(self.kv_step_read_tokens),
            "active_mechanisms": encode(self.active_mechanisms),
            "implicit_replicated": encode(self.implicit_replicated),
            "denoise_step_index": encode(self.denoise_step_index),
            "denoise_total_steps": encode(self.denoise_total_steps),
            "denoise_cfg_scale": encode(self.denoise_cfg_scale),
            "identity_sha256": encode(self.identity_sha256),
        }


@dataclass(frozen=True, slots=True)
class ResolvedStep:
    """Dynamic single-step execution policy paired with its static ``ResolvedScenario``."""

    scenario: ResolvedScenario
    phase: StepPhaseKind
    request: StepWorkloadRequest
    request_views: tuple[RequestView, ...]
    batch_size: int
    padded_batch_size: int
    active_tokens: int
    padded_tokens: int
    capture_bucket: int
    capture_mode: GraphCaptureMode
    verify_width: int
    active_mechanisms: tuple[str, ...]
    kv_step_read_tokens: int
    allocator_block_size: int
    kernel_block_size: int
    spec_digest: str
    resolved_digest: str
    table_sha256: str
    effective_table_sha256: str
    state_version: int = 0
    requests_by_replica: tuple[tuple[int, tuple[RequestView, ...]], ...] = ()
    per_rank_valid_tokens: tuple[int, ...] = ()
    per_rank_allocated_tokens: tuple[int, ...] = ()
    per_rank_capture_buckets: tuple[int, ...] = ()
    step_identity: StepIdentity = StepIdentity()


def _effective_kv_read_for_context(scenario: ResolvedScenario, context_len: int) -> int:
    traits = scenario.model_traits
    if traits.kv_owner_layers <= 0:
        return 0
    if traits.has_dsa_indexer and traits.index_topk > 0:
        return min(context_len, traits.index_topk)
    return context_len


def _build_decode_views(
    request: DecodeRequest,
    proposal_tokens: int,
) -> tuple[RequestView, ...]:
    if request.request_views:
        return request.request_views
    ctxs = request.context_lens if is_set(request.context_lens) else (request.ctx,) * request.bs
    return tuple(
        RequestView.create(
            request_id=f"dec_{idx}",
            q_len=1,
            context=ctx,
            samples=True,
            phase="decode",
            prefix_tokens=min(request.kv_hit_tokens, ctx),
            draft_verify=proposal_tokens > 0,
            draft_proposal_tokens=proposal_tokens,
        )
        for idx, ctx in enumerate(ctxs)
    )


def _build_verify_views(request: VerifyRequest) -> tuple[RequestView, ...]:
    if request.request_views:
        return request.request_views
    ctxs = request.context_lens if is_set(request.context_lens) else (request.ctx,) * request.bs
    accepted = request.accepted_tokens if is_set(request.accepted_tokens) else 0
    return tuple(
        RequestView.create(
            request_id=f"ver_{idx}",
            q_len=request.verify_width,
            context=ctx,
            samples=True,
            phase="decode",
            semantic_phase="verify",
            execution_mode="verify",
            draft_verify=True,
            draft_proposal_tokens=request.proposal_tokens,
            draft_accepted_tokens=accepted,
            draft_advanced_tokens=1 + accepted if is_set(request.accepted_tokens) else 0,
            draft_acceptance_resolved=is_set(request.accepted_tokens),
        )
        for idx, ctx in enumerate(ctxs)
    )


def _build_prefill_views(request: PrefillRequest, *, prepare_draft: bool) -> tuple[RequestView, ...]:
    if request.request_views:
        return request.request_views
    prompts = request.prompt_lens if is_set(request.prompt_lens) else (request.prompt_len,) * request.bs
    out: list[RequestView] = []
    for idx, prompt in enumerate(prompts):
        prefix = min(request.prefix_len, max(0, prompt - 1))
        remaining = max(1, prompt - prefix)
        q_len = min(remaining, request.chunk_tokens) if is_set(request.chunk_tokens) else remaining
        samples = q_len >= remaining
        out.append(
            RequestView.create(
                request_id=f"pre_{idx}",
                q_len=q_len,
                context=prefix,
                samples=samples,
                phase="prefill",
                prompt_tokens=prompt,
                prefix_tokens=prefix,
                draft_verify=False,
                draft_prepare=prepare_draft,
            )
        )
    return tuple(out)


def _build_denoise_views(request: DenoiseRequest) -> tuple[RequestView, ...]:
    if request.request_views:
        return request.request_views
    effective_bs = request.bs * request.cfg_scale_factor
    return tuple(
        RequestView.create(
            request_id=f"den_{idx}",
            q_len=request.latent_tokens,
            context=0,
            samples=False,
            phase="denoise_step",
            draft_verify=False,
            draft_prepare=False,
        )
        for idx in range(effective_bs)
    )


def _collect_active_mechanisms(
    scenario: ResolvedScenario,
    phase: StepPhaseKind,
    capture_bucket: int,
    verify_width: int,
    recover_ssm_active: bool,
) -> tuple[str, ...]:
    mechs: list[str] = [rule.implementation_id for rule in scenario.active_rules]
    if capture_bucket > 0:
        mechs.append(f"aclgraph_captured:{scenario.capture.capture_mode}")
    else:
        mechs.append("eager_execution")
    if scenario.parallel.tp > 1:
        mechs.append("tp_collective")
    if scenario.parallel.ep > 1 and scenario.model_traits.is_moe:
        mechs.append(f"ep_comm:{scenario.moe_comm.moe_comm_mode}")
    if scenario.moe_comm.megamoe_shared_expert_fusion:
        mechs.append("megamoe_shared_expert_fusion")
    if scenario.moe_comm.mlapo_enabled and phase in {modes.ExecutionPhase.DECODE, modes.ExecutionPhase.VERIFY}:
        mechs.append("mlapo_fused_prolog")
    if verify_width > 1 and phase in {modes.ExecutionPhase.DECODE, modes.ExecutionPhase.VERIFY}:
        mechs.append(f"speculative_verify_width:{verify_width}")
    if recover_ssm_active and phase in {modes.ExecutionPhase.DECODE, modes.ExecutionPhase.VERIFY}:
        mechs.append("recover_ssm_state_rollback")
    if scenario.serving.deployment_role != modes.DeploymentRole.COLOCATED.value:
        mechs.append(f"role:{scenario.serving.deployment_role}")
    if phase == modes.ExecutionPhase.DENOISE.value and scenario.diffusion.is_diffusion:
        mechs.append("dit_denoise_step")
        if scenario.diffusion.dit_cache_method and scenario.diffusion.dit_cache_method != modes.DiffusionDefault.NO_CACHE:
            mechs.append(f"dit_cache:{scenario.diffusion.dit_cache_method}")
        if scenario.diffusion.sparse_attention_op and scenario.diffusion.sparse_attention_op != modes.DiffusionDefault.NO_SPARSE:
            mechs.append(f"dit_sparse_attn:{scenario.diffusion.sparse_attention_op}")
    seen: set[str] = set()
    ordered: list[str] = []
    for item in mechs:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


def _parse_view_replica(request_id: str, dp: int) -> int | None:
    match = _REPLICA_ID_RE.match(request_id)
    if match is None:
        return None
    raw = match.group(1) if match.group(1) is not None else match.group(2)
    idx = int(raw)
    return idx if 0 <= idx < dp else None


def _resolve_dp_placement(
    views: tuple[RequestView, ...],
    dp: int,
    *,
    replicate_implicit: bool,
) -> tuple[tuple[int, tuple[RequestView, ...]], ...]:
    """Resolve explicit per-DP-rank ordered request placement once at the step boundary."""
    if dp > 1 and replicate_implicit:
        return tuple(
            (replica, tuple(replace(view, request_id=f"r{replica}_{view.request_id}") for view in views))
            for replica in range(dp)
        )
    buckets: dict[int, list[RequestView]] = {replica: [] for replica in range(dp)}
    parsed = tuple(_parse_view_replica(v.request_id, dp) for v in views) if dp > 1 else ()
    if dp > 1 and views and all(r is not None for r in parsed):
        for view, replica in zip(views, parsed, strict=True):
            if replica is not None:
                buckets[replica].append(view)
    else:
        for idx, view in enumerate(views):
            buckets[idx % dp].append(view)
    return tuple((replica, tuple(buckets[replica])) for replica in range(dp))


def _valid_query_tokens_for_view(view: RequestView, phase: StepPhaseKind, verify_width: int) -> int:
    if view.padding:
        return 0
    if view.phase == modes.ExecutionPhase.DECODE and view.draft_proposal_tokens > 0:
        return view.verify_query_len
    if phase == modes.ExecutionPhase.VERIFY.value and verify_width > 1:
        return max(view.q_len, verify_width)
    return view.q_len


def _allocated_query_tokens_for_view(view: RequestView, phase: StepPhaseKind, verify_width: int) -> int:
    return max(view.physical_q_len, _valid_query_tokens_for_view(view, phase, verify_width))


def _step_resolved_digest(
    *,
    scenario_digest: str,
    phase: StepPhaseKind,
    capture_mode: GraphCaptureMode,
    batch_size: int,
    padded_batch_size: int,
    active_tokens: int,
    padded_tokens: int,
    capture_bucket: int,
    verify_width: int,
    recover_ssm_active: bool,
    kv_step_read_tokens: int,
    active_mechanisms: tuple[str, ...],
    requests_by_replica: tuple[tuple[int, tuple[RequestView, ...]], ...],
    per_rank_valid_tokens: tuple[int, ...],
    per_rank_allocated_tokens: tuple[int, ...],
    per_rank_capture_buckets: tuple[int, ...],
    implicit_replicated: bool,
    denoise_step_index: int = -1,
    denoise_total_steps: int = 0,
    denoise_cfg_scale: int = 1,
    state_version: int = 0,
) -> str:
    payload: JsonObject = {
        "active_mechanisms": list(active_mechanisms),
        "active_tokens": active_tokens,
        "batch_size": batch_size,
        "capture_bucket": capture_bucket,
        "capture_mode": capture_mode,
        "denoise_cfg_scale": denoise_cfg_scale,
        "denoise_step_index": denoise_step_index,
        "denoise_total_steps": denoise_total_steps,
        "implicit_replicated": implicit_replicated,
        "kv_step_read_tokens": kv_step_read_tokens,
        "padded_batch_size": padded_batch_size,
        "padded_tokens": padded_tokens,
        "per_rank_allocated_tokens": list(per_rank_allocated_tokens),
        "per_rank_capture_buckets": list(per_rank_capture_buckets),
        "per_rank_valid_tokens": list(per_rank_valid_tokens),
        "phase": phase,
        "recover_ssm_active": recover_ssm_active,
        "requests_by_replica_sha256": canonical_sha256(requests_by_replica),
        "scenario_resolved_digest": scenario_digest,
        "state_version": state_version,
        "verify_width": verify_width,
    }
    encoded: JsonValue = payload
    wire = encode_json(encoded, compact=True, ensure_ascii=True)
    return hashlib.sha256(wire.encode("ascii")).hexdigest()


def _select_scaled_verify_bucket(
    scenario: ResolvedScenario,
    phase: StepPhaseKind,
    active_tokens: int,
    verify_width: int,
) -> tuple[int, int]:
    """Scale capture buckets when a dynamic ``VerifyRequest`` overrides scenario verify width."""
    capture = scenario.capture
    if capture.capture_mode == modes.CaptureMode.EAGER.value:
        return active_tokens, 0
    if verify_width == capture.verify_stride:
        return select_capture_bucket(capture, phase, active_tokens)
    base_stride = max(1, capture.verify_stride)
    scaled_buckets = tuple(
        sorted({(bucket // base_stride) * verify_width for bucket in capture.decode_capture_buckets if bucket >= base_stride})
    )
    for bucket in scaled_buckets:
        if bucket >= active_tokens:
            return bucket, bucket
    return active_tokens, 0


def resolve_step(
    scenario: ResolvedScenario,
    request: StepWorkloadRequest,
    *,
    state_version: int = 0,
    placement: tuple[tuple[int, tuple[RequestView, ...]], ...] = (),
) -> ResolvedStep:
    """Resolve one dynamic step against a reusable static ``ResolvedScenario``."""
    if type(state_version) is not int or state_version < 0:
        raise invalid_value_error(
            "state_version",
            state_version,
            reason="state_version must be a non-negative integer.",
            suggested_fix="Pass state_version >= 0.",
            code="SIM_RESOLVE_STATE_VERSION_INVALID",
        )
    denoise_step_index = -1
    denoise_total_steps = 0
    denoise_cfg_scale = 1
    match request:
        case DecodeRequest():
            phase: StepPhaseKind = "decode"
            proposal_tokens = scenario.speculation.proposal_tokens
            verify_width = 1 + proposal_tokens
            views = _build_decode_views(request, proposal_tokens)
            batch_size = len(views)
            active_tokens = sum(_valid_query_tokens_for_view(view, phase, verify_width) for view in views)
            allocated_tokens = sum(_allocated_query_tokens_for_view(view, phase, verify_width) for view in views)
            bucket_padded, capture_bucket = _select_scaled_verify_bucket(
                scenario, phase, allocated_tokens, verify_width,
            )
            padded_tokens = max(allocated_tokens, bucket_padded)
            padded_batch_size = max(batch_size, padded_tokens // verify_width) if capture_bucket > 0 else batch_size
            kv_reads = sum(
                _effective_kv_read_for_context(scenario, view.kv_len) for view in views if not view.padding
            )
            recover_ssm_active = scenario.speculation.recover_ssm and proposal_tokens > 0
        case VerifyRequest():
            phase = "verify"
            verify_width = request.verify_width
            views = _build_verify_views(request)
            batch_size = len(views)
            active_tokens = sum(_valid_query_tokens_for_view(view, phase, verify_width) for view in views)
            allocated_tokens = sum(_allocated_query_tokens_for_view(view, phase, verify_width) for view in views)
            bucket_padded, capture_bucket = _select_scaled_verify_bucket(
                scenario, phase, allocated_tokens, verify_width,
            )
            padded_tokens = max(allocated_tokens, bucket_padded)
            padded_batch_size = max(batch_size, padded_tokens // verify_width) if capture_bucket > 0 else batch_size
            kv_reads = sum(
                _effective_kv_read_for_context(scenario, view.context + verify_width)
                for view in views
                if not view.padding
            )
            recover_ssm_active = (
                request.recover_ssm
                if is_set(request.recover_ssm)
                else (scenario.speculation.recover_ssm or scenario.model_traits.has_recurrent)
            )
        case PrefillRequest():
            phase = "prefill"
            verify_width = 1
            views = _build_prefill_views(
                request,
                prepare_draft=(
                    scenario.speculation.method in {modes.Speculator.MTP, modes.Speculator.EAGLE, modes.Speculator.EAGLE3, modes.Speculator.DSPARK, modes.Speculator.DFLASH, modes.Speculator.DFLASH2}
                    and scenario.speculation.proposal_tokens > 0
                ),
            )
            batch_size = len(views)
            active_tokens = sum(_valid_query_tokens_for_view(view, phase, verify_width) for view in views)
            allocated_tokens = sum(_allocated_query_tokens_for_view(view, phase, verify_width) for view in views)
            bucket_padded, capture_bucket = select_capture_bucket(scenario.capture, phase, allocated_tokens)
            padded_tokens = max(allocated_tokens, bucket_padded)
            padded_batch_size = batch_size
            kv_reads = sum(
                _effective_kv_read_for_context(scenario, view.kv_len) for view in views if not view.padding
            )
            recover_ssm_active = False
        case DenoiseRequest():
            phase = "denoise"
            verify_width = 1
            views = _build_denoise_views(request)
            batch_size = len(views)
            active_tokens = sum(_valid_query_tokens_for_view(view, phase, verify_width) for view in views)
            allocated_tokens = sum(_allocated_query_tokens_for_view(view, phase, verify_width) for view in views)
            bucket_padded, capture_bucket = select_capture_bucket(scenario.capture, phase, allocated_tokens)
            padded_tokens = max(allocated_tokens, bucket_padded)
            padded_batch_size = batch_size
            kv_reads = 0
            recover_ssm_active = False
            denoise_step_index = request.step_index
            denoise_total_steps = request.total_steps
            denoise_cfg_scale = request.cfg_scale_factor
        case _:
            raise invalid_value_error(
                "request",
                request,
                reason=f"Unsupported StepWorkloadRequest type {type(request).__name__}.",
                suggested_fix="Pass DecodeRequest, PrefillRequest, VerifyRequest, or DenoiseRequest.",
            )

    dp = scenario.parallel.dp
    implicit_replicated = dp > 1 and not request.request_views and not placement
    if placement:
        groups = dict(placement)
        if len(groups) != len(placement) or any(type(rank) is not int or not 0 <= rank < dp for rank in groups):
            raise ModelingError("step_replica_placement_invalid")
        if tuple(view for _, group in placement for view in group) != views:
            raise ModelingError("step_replica_views_mismatch")
        requests_by_replica = tuple((rank, LookupResult.find(groups, rank).value_or(())) for rank in range(dp))
    else:
        requests_by_replica = _resolve_dp_placement(views, dp, replicate_implicit=implicit_replicated)
    per_rank_valid: list[int] = []
    per_rank_allocated: list[int] = []
    per_rank_buckets: list[int] = []
    for _replica, rank_views in requests_by_replica:
        rank_valid = sum(_valid_query_tokens_for_view(v, phase, verify_width) for v in rank_views)
        rank_alloc = sum(_allocated_query_tokens_for_view(v, phase, verify_width) for v in rank_views)
        if phase in {modes.ExecutionPhase.DECODE, modes.ExecutionPhase.VERIFY}:
            _, rank_bucket = _select_scaled_verify_bucket(scenario, phase, rank_alloc, verify_width)
        else:
            _, rank_bucket = select_capture_bucket(scenario.capture, phase, rank_alloc)
        per_rank_valid.append(rank_valid)
        per_rank_allocated.append(rank_alloc)
        per_rank_buckets.append(rank_bucket)
    per_rank_valid_tokens = tuple(per_rank_valid)
    per_rank_allocated_tokens = tuple(per_rank_allocated)
    per_rank_capture_buckets = tuple(per_rank_buckets)

    active_mechanisms = _collect_active_mechanisms(
        scenario, phase, capture_bucket, verify_width, recover_ssm_active,
    )
    step_digest = _step_resolved_digest(
        scenario_digest=scenario.resolved_digest,
        phase=phase,
        capture_mode=scenario.capture.capture_mode,
        batch_size=batch_size,
        padded_batch_size=padded_batch_size,
        active_tokens=active_tokens,
        padded_tokens=padded_tokens,
        capture_bucket=capture_bucket,
        verify_width=verify_width,
        recover_ssm_active=recover_ssm_active,
        kv_step_read_tokens=kv_reads,
        active_mechanisms=active_mechanisms,
        requests_by_replica=requests_by_replica,
        per_rank_valid_tokens=per_rank_valid_tokens,
        per_rank_allocated_tokens=per_rank_allocated_tokens,
        per_rank_capture_buckets=per_rank_capture_buckets,
        implicit_replicated=implicit_replicated,
        denoise_step_index=denoise_step_index,
        denoise_total_steps=denoise_total_steps,
        denoise_cfg_scale=denoise_cfg_scale,
        state_version=state_version,
    )
    step_identity = StepIdentity(
        scenario_resolved_digest=scenario.resolved_digest,
        phase=phase,
        capture_mode=scenario.capture.capture_mode,
        capture_bucket=capture_bucket,
        verify_width=verify_width,
        recover_ssm_active=recover_ssm_active,
        state_version=state_version,
        requests_by_replica=requests_by_replica,
        per_rank_valid_tokens=per_rank_valid_tokens,
        per_rank_allocated_tokens=per_rank_allocated_tokens,
        per_rank_capture_buckets=per_rank_capture_buckets,
        kv_step_read_tokens=kv_reads,
        active_mechanisms=active_mechanisms,
        implicit_replicated=implicit_replicated,
        denoise_step_index=denoise_step_index,
        denoise_total_steps=denoise_total_steps,
        denoise_cfg_scale=denoise_cfg_scale,
        identity_sha256=step_digest,
    )
    return ResolvedStep(
        scenario=scenario,
        phase=phase,
        request=request,
        request_views=views,
        batch_size=batch_size,
        padded_batch_size=padded_batch_size,
        active_tokens=active_tokens,
        padded_tokens=padded_tokens,
        capture_bucket=capture_bucket,
        capture_mode=scenario.capture.capture_mode,
        verify_width=verify_width,
        active_mechanisms=active_mechanisms,
        kv_step_read_tokens=kv_reads,
        allocator_block_size=scenario.block_geometry.allocator_block_size,
        kernel_block_size=scenario.block_geometry.kernel_block_size,
        spec_digest=scenario.spec_digest,
        resolved_digest=step_digest,
        table_sha256=scenario.table_sha256,
        effective_table_sha256=scenario.effective_table_sha256,
        state_version=state_version,
        requests_by_replica=requests_by_replica,
        per_rank_valid_tokens=per_rank_valid_tokens,
        per_rank_allocated_tokens=per_rank_allocated_tokens,
        per_rank_capture_buckets=per_rank_capture_buckets,
        step_identity=step_identity,
    )


def _step_phase_to_backend(step: ResolvedStep) -> Phase:
    return "prefill" if step.phase == modes.ExecutionPhase.PREFILL.value else ("denoise_step" if step.phase == modes.ExecutionPhase.DENOISE.value else "decode")


def _normalize_view_for_backend(view: RequestView) -> RequestView:
    return replace(view, semantic_phase="decode") if view.semantic_phase == modes.ExecutionPhase.VERIFY else view


def resolve_step_request(
    step: ResolvedStep, *, scope: Scope = "model",
    scheduled: tuple[tuple[int, tuple[RequestView, ...]], ...] | None = None,
) -> StepRequest:
    """Normalize ordered views at the request boundary, retaining explicit DP placement."""
    dp = step.scenario.parallel.dp
    if not step.requests_by_replica:
        raise ModelingError("resolved_step_missing_explicit_dp_placement")
    ranks = step.requests_by_replica if scheduled is None else scheduled
    if len(set(rank for rank, _ in ranks)) != len(ranks) or any(rank < 0 or rank >= dp for rank, _ in ranks):
        raise ModelingError("step_request_invalid_dp_placement")
    by_rank = {
        rank: tuple(_normalize_view_for_backend(view) for view in views)
        for rank, views in sorted(ranks)
    }
    active = tuple(view for views in by_rank.values() for view in views)
    filled = scheduled is None and dp > 1 and active and any(not views for views in by_rank.values())
    if filled:
        template = active[0]
        by_rank = {
            rank: views or (replace(
                template, request_id=f"pad_r{rank}", q_len=1, context=max(1, template.context),
                padding=True, samples=False,
            ),)
            for rank, views in by_rank.items()
        }
    # Preserve user order when views were distributed from a flat input.
    all_views = (
        tuple(view for views in by_rank.values() for view in views)
        if scheduled is not None or filled or step.step_identity.implicit_replicated
        else tuple(_normalize_view_for_backend(view) for view in step.request_views)
    )
    counts = tuple(len(LookupResult.find(by_rank, rank).value_or(())) for rank in range(dp))
    return StepRequest(
        phase=_step_phase_to_backend(step), tokens=max((v.q_len for v in all_views), default=1),
        context=max((v.context for v in all_views), default=0),
        sequences=counts if dp > 1 else len(all_views), scope=scope,
        requests=all_views, padded_tokens=step.padded_tokens, requests_by_replica=tuple(by_rank.items()),
        state_version=step.state_version, workload_profile_sha256=step.resolved_digest,
        admission_mode=resolve_admission_mode(step.scenario),
    )


__all__ = [
    "resolve_step_request",
    "ResolvedStep",
    "StepIdentity",
    "StepPhaseKind",
    "resolve_step",
]
