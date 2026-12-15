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
from dataclasses import dataclass
from typing import Literal

from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
from mindie_agent.sim.schema.json_wire import encode_json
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

from .scenario import ResolvedScenario
from .stack_solvers import select_capture_bucket

StepPhaseKind = Literal["prefill", "decode", "verify", "denoise"]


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


def _build_prefill_views(request: PrefillRequest) -> tuple[RequestView, ...]:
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
                draft_prepare=False,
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
    if scenario.moe_comm.mlapo_enabled and phase in {"decode", "verify"}:
        mechs.append("mlapo_fused_prolog")
    if verify_width > 1 and phase in {"decode", "verify"}:
        mechs.append(f"speculative_verify_width:{verify_width}")
    if recover_ssm_active and phase in {"decode", "verify"}:
        mechs.append("recover_ssm_state_rollback")
    if scenario.serving.deployment_role != "colocated":
        mechs.append(f"role:{scenario.serving.deployment_role}")
    if phase == "denoise" and scenario.diffusion.is_diffusion:
        mechs.append("dit_denoise_step")
        if scenario.diffusion.dit_cache_method and scenario.diffusion.dit_cache_method != "no_cache":
            mechs.append(f"dit_cache:{scenario.diffusion.dit_cache_method}")
        if scenario.diffusion.sparse_attention_op and scenario.diffusion.sparse_attention_op != "no_sparse":
            mechs.append(f"dit_sparse_attn:{scenario.diffusion.sparse_attention_op}")
    seen: set[str] = set()
    ordered: list[str] = []
    for item in mechs:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


def _step_resolved_digest(
    *,
    scenario_digest: str,
    phase: StepPhaseKind,
    batch_size: int,
    padded_batch_size: int,
    active_tokens: int,
    padded_tokens: int,
    capture_bucket: int,
    verify_width: int,
    kv_step_read_tokens: int,
    active_mechanisms: tuple[str, ...],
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
        "denoise_cfg_scale": denoise_cfg_scale,
        "denoise_step_index": denoise_step_index,
        "denoise_total_steps": denoise_total_steps,
        "kv_step_read_tokens": kv_step_read_tokens,
        "padded_batch_size": padded_batch_size,
        "padded_tokens": padded_tokens,
        "phase": phase,
        "scenario_resolved_digest": scenario_digest,
        "verify_width": verify_width,
    }
    if state_version > 0:
        payload["state_version"] = state_version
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
    if capture.capture_mode == "eager":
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


def _decode_active_tokens(
    request: DecodeRequest, views: tuple[RequestView, ...], verify_width: int,
) -> int:
    if request.request_views:
        return sum(
            view.verify_query_len
            if (view.phase == "decode" and view.draft_proposal_tokens > 0)
            else view.q_len
            for view in views
        )
    return len(views) * verify_width


def resolve_step(
    scenario: ResolvedScenario,
    request: StepWorkloadRequest,
    *,
    state_version: int = 0,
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
            active_tokens = _decode_active_tokens(request, views, verify_width)
            padded_tokens, capture_bucket = _select_scaled_verify_bucket(
                scenario, phase, active_tokens, verify_width,
            )
            padded_batch_size = max(batch_size, padded_tokens // verify_width) if capture_bucket > 0 else batch_size
            kv_reads = sum(_effective_kv_read_for_context(scenario, view.kv_len) for view in views)
            recover_ssm_active = scenario.speculation.recover_ssm and proposal_tokens > 0
        case VerifyRequest():
            phase = "verify"
            verify_width = request.verify_width
            views = _build_verify_views(request)
            batch_size = len(views)
            active_tokens = batch_size * verify_width
            padded_tokens, capture_bucket = _select_scaled_verify_bucket(
                scenario, phase, active_tokens, verify_width,
            )
            padded_batch_size = max(batch_size, padded_tokens // verify_width) if capture_bucket > 0 else batch_size
            kv_reads = sum(
                _effective_kv_read_for_context(scenario, view.context + verify_width) for view in views
            )
            recover_ssm_active = (
                request.recover_ssm
                if is_set(request.recover_ssm)
                else (scenario.speculation.recover_ssm or scenario.model_traits.has_recurrent)
            )
        case PrefillRequest():
            phase = "prefill"
            verify_width = 1
            views = _build_prefill_views(request)
            batch_size = len(views)
            active_tokens = sum(view.q_len for view in views)
            padded_tokens, capture_bucket = select_capture_bucket(scenario.capture, phase, active_tokens)
            padded_batch_size = batch_size
            kv_reads = sum(
                _effective_kv_read_for_context(scenario, view.kv_len) for view in views
            )
            recover_ssm_active = False
        case DenoiseRequest():
            phase = "denoise"
            verify_width = 1
            views = _build_denoise_views(request)
            batch_size = len(views)
            active_tokens = sum(view.q_len for view in views)
            padded_tokens, capture_bucket = select_capture_bucket(scenario.capture, phase, active_tokens)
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

    active_mechanisms = _collect_active_mechanisms(
        scenario, phase, capture_bucket, verify_width, recover_ssm_active,
    )
    step_digest = _step_resolved_digest(
        scenario_digest=scenario.resolved_digest,
        phase=phase,
        batch_size=batch_size,
        padded_batch_size=padded_batch_size,
        active_tokens=active_tokens,
        padded_tokens=padded_tokens,
        capture_bucket=capture_bucket,
        verify_width=verify_width,
        kv_step_read_tokens=kv_reads,
        active_mechanisms=active_mechanisms,
        denoise_step_index=denoise_step_index,
        denoise_total_steps=denoise_total_steps,
        denoise_cfg_scale=denoise_cfg_scale,
        state_version=state_version,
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
    )


__all__ = [
    "ResolvedStep",
    "StepPhaseKind",
    "resolve_step",
]
