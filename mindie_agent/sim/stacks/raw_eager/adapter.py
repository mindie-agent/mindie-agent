# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure eager baseline ``RuntimeStackAdapter`` (``raw-eager``).

[Role] Implement the built-in ``raw-eager`` baseline stack plugin with
  ``capture_mode="eager"``, zero graph capture, zero optional fusions, zero
  prepared weight copies, and ``allowed_rewrite_tracks=()``.
[Invariants] Accepts only ``track="eager"``, rejects capture/fusion requests in
  explicit ``dispositions`` without enabling them, honors on-disk
  ``CheckpointQuantMap`` precision verbatim, never fabricates LLM KV-Cache on
  diffusion phases, and never imports ``export/``, ``compose/``, or
  ``stacks.registry``.
[Timeouts & Locks] Bounded read of sibling ``manifest.json`` (< 50 MiB); pure
  in-memory planning thereafter; no locks.
[Side-Effect Policy] Read-only over local manifest and immutable L0 contracts;
  zero filesystem writes or device context initialization.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import TensorPrecisionABI
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import (
    CacheStateABI,
    CaptureBucketRule,
    IterationDecision,
    IterationSchedulerState,
    LaunchConfigCodec,
    ResolvedStackOptions,
    RuntimeQuantPlan,
    SchedulerDone,
    SchedulingContract,
    StackCapabilitySpec,
    StackLoweringPlan,
    StackTrack,
    StackValue,
    StarsSubmitPolicy,
    WaitForEvent,
    resolve_checkpoint_cache_abis,
    resolve_checkpoint_tensor_abi,
)
from mindie_agent.sim.schema.json_wire import is_wire_null, wire_array
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from ..protocol import (
    checkpoint_layer_prefix,
    checkpoint_layer_roles,
    load_builtin_manifest,
    manifest_capabilities,
    native_float_dtype,
    positive_option_int,
    ready_requests_by_priority,
    resolve_stack_tensor_quant,
    stack_integer,
    stack_layer_plans,
    stack_partition,
)

MANIFEST_PATH = Path(__file__).resolve().parents[2] / "_data" / "stacks" / "raw_eager.json"
DEFAULT_KV_BLOCK_SIZE = 128
DEFAULT_LATENT_PATCHES = 4096
DEFAULT_CFG_BRANCHES = 2
DEFAULT_TEXT_ENCODE_TOKENS = 256
MX_BLOCK_ELEMENTS = 32
FP8_BLOCK_ELEMENTS = 128
INT4_GROUP_ELEMENTS = 128
FP32_SCALE_BYTES = 4
FP16_SCALE_BYTES = 2
E8M0_SCALE_BYTES = 1
KV_CACHE_PLANES = 2
DIFFUSION_PHASES = frozenset({"denoise_step", "vae_decode", "text_encode"})
_REJECTED_EAGER_OPTION_KEYS = frozenset({
    "capture_mode",
    "graph_capture_mode",
    "aclgraph",
    "enable_fusion",
    "enable_multistream",
    "enable_fused_mc2",
    "lowering_passes",
    "speculative_k",
})
_abi_for_raw_tag = resolve_checkpoint_tensor_abi


class RawEagerStackAdapter:
    """Pure eager baseline ``RuntimeStackAdapter`` with zero rewrites and zero capture."""

    capture_mode: str = "eager"

    default_track: Slot[StackTrack] = Slot.of("eager")

    def __init__(self, manifest: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT) -> None:
        raw = dict(manifest.value) if manifest.present else dict(load_builtin_manifest(MANIFEST_PATH, "raw-eager"))
        self._manifest = raw
        self.capture_mode = str(raw.get("capture_mode", "eager"))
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
        del model, hardware, parallel, field_origins
        if track != "eager":
            raise ModelingError(
                f"stack_track_unsupported:stack={self._capabilities.stack_id}:track={track}"
            )
        req = dict(requested_options)
        dispositions: list[tuple[str, str, str]] = []
        for key, value in sorted(req.items()):
            is_eager_noop = (
                key in {"capture_mode", "graph_capture_mode"}
                and str(value).strip().lower() in {"eager", "none"}
            )
            if key in _REJECTED_EAGER_OPTION_KEYS and not is_eager_noop and not is_wire_null(value) and value not in (False, 0, "", ()):
                dispositions.append((key, "rejected", "raw_eager_disables_graph_capture_and_fusions"))
            else:
                dispositions.append((key, "accepted", "raw_eager_baseline"))
        capture_rule = CaptureBucketRule(mode="none", fallback_mode="eager")
        raw_kv_block = req.get("kv_block_size", JsonNull.NULL)
        kv_block_size = (
            positive_option_int(raw_kv_block, "raw_eager_kv_block_size_invalid")
            if not is_wire_null(raw_kv_block)
            else DEFAULT_KV_BLOCK_SIZE
        )
        effective: dict[str, StackValue] = {
            "capture_mode": "eager",
            "automatic_optional_fusions": False,
            "kv_block_size": kv_block_size,
            "role": role,
        }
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
            for v in wire_array(req["pp_layer_partition"], "raw_eager_pp_partition_invalid"):
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise ModelingError(f"raw_eager_pp_partition_invalid:{v!r}")
                part_vals.append(int(v))
            effective["pp_layer_partition"] = tuple(part_vals)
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
            track="eager",
            requested_mechanisms=tuple(sorted(req.items())),
            effective_mechanisms=tuple(sorted(effective.items())),
            dispositions=tuple(dispositions),
            capture_rule=Slot.of(capture_rule),
            graph_capture_mode="none",
            graph_capture_keys=(),
            piecewise_capture_keys=(),
            splitting_ops=(),
            speculative=Slot(),
            stream_policy=Slot(),
            collective_policy=(("overlap_enabled", False),),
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
        del hardware
        if phase not in self._capabilities.supported_phases:
            raise ModelingError(
                f"stack_phase_unsupported:stack={self._capabilities.stack_id}:phase={phase}"
            )
        native_dtype = native_float_dtype(model, checkpoint, error="raw_eager_native_float_dtype_required")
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
                dispositions.append((tensor_path, raw_tag, "raw_eager_unfused_checkpoint_precision"))
        for rule in checkpoint.rules:
            _abi_for_raw_tag(rule.raw_tag, native_dtype, Slot.of(rule))
        for exc in checkpoint.layer_exceptions:
            _abi_for_raw_tag(exc.raw_tag, native_dtype)

        if is_diffusion:
            kv_abis: tuple[CacheStateABI, ...] = ()
            idx_abis: tuple[CacheStateABI, ...] = ()
            rec_abis: tuple[CacheStateABI, ...] = ()
        else:
            eff = dict(options.effective_mechanisms)
            kv_block = stack_integer(eff.get("kv_block_size") or DEFAULT_KV_BLOCK_SIZE, "raw_eager_kv_block_size_invalid")
            pp_part = stack_partition(eff.get("pp_layer_partition", JsonNull.NULL))
            kv_abis, idx_abis, rec_abis = resolve_checkpoint_cache_abis(
                layers, checkpoint, parallel, native_dtype,
                role=role, phase=phase, kv_block_size=kv_block,
                pp_layer_partition=pp_part, total_layers=Slot.of(model.layers),
                default_kv_tag=str(eff.get("kv_cache_dtype") or ""),
                default_index_tag=str(eff.get("indexer_kv_dtype") or ""),
                kv_tag_override_explicit=bool(eff.get("kv_cache_dtype_explicit", False)),
                index_tag_override_explicit=bool(eff.get("indexer_kv_dtype_explicit", False)),
            )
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
        if options.track != "eager":
            raise ModelingError(
                f"stack_track_unsupported:stack={self._capabilities.stack_id}:track={options.track}"
            )
        scheduling = SchedulingContract(
            capture_bucket_rule=Slot.of(CaptureBucketRule(mode='none', fallback_mode='eager')),
            stars_submit_policy=(
                StarsSubmitPolicy(
                    die_id=0,
                    stream_id="main",
                    owner_kind="aic",
                    fifo_lanes=1,
                    queue_depth=1,
                    replay_mode="eager",
                ),
            ),
            stream_overlap_policy=Slot(),
            chunked_prefill_enabled=True,
            speculative_proposal_count=0,
            draft_invocation_count=0,
        )
        return StackLoweringPlan(
            stack_id=self._capabilities.stack_id,
            track="eager",
            recipe_bindings=(),
            lowering_passes=(),
            allowed_rewrite_classes=frozenset({"shipping"}),
            allowed_rewrite_tracks=(),
            allowed_framework_rewrites=(),
            scheduling=scheduling,
            binding_origins=(("stack", "stack_profile"),),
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
        if not state.ready_request_ids:
            if state.in_flight_completions:
                next_ms = min(ts for _, ts in state.in_flight_completions)
                return WaitForEvent(reason="completion", until_ms=Slot.of(next_ms))
            return SchedulerDone(completed_requests=len(state.request_progress))
        eff = dict(options.effective_mechanisms)
        priorities = dict(state.request_priorities)
        progress = {rid: (ctx, rem) for rid, ctx, rem in state.request_progress}
        ordered = ready_requests_by_priority(state)
        views: list[RequestView] = []
        batch_budget = state.max_num_batched_tokens
        used_tokens = 0
        if phase in DIFFUSION_PHASES:
            if phase == "denoise_step":
                q_len = stack_integer(eff.get("tokens_per_denoise_step", DEFAULT_LATENT_PATCHES * DEFAULT_CFG_BRANCHES), "raw_eager_diffusion_option_invalid")
                exec_mode = "denoise_timestep"
            elif phase == "text_encode":
                q_len = stack_integer(eff.get("text_encode_tokens", DEFAULT_TEXT_ENCODE_TOKENS), "raw_eager_diffusion_option_invalid")
                exec_mode = "text_encode"
            else:
                q_len = stack_integer(eff.get("latent_patches", DEFAULT_LATENT_PATCHES), "raw_eager_diffusion_option_invalid")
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
                    if used_tokens + q_len > batch_budget:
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
                        priority=priorities.get(rid, 0),
                        draft_verify=False,
                        draft_prepare=False,
                    )
                )
                used_tokens += q_len
        if not views:
            if state.in_flight_completions:
                next_ms = min(ts for _, ts in state.in_flight_completions)
                return WaitForEvent(reason="completion", until_ms=Slot.of(next_ms))
            raise ModelingError(
                f"iteration_step_exceeds_token_budget:stack={self._capabilities.stack_id}:phase={phase}:budget={batch_budget}"
            )
        return IterationPlan(
            requests=tuple(views),
            reason="scheduled",
            all_request_ids=state.ready_request_ids,
        )

    @property
    def launch_codec(self) -> Slot[LaunchConfigCodec]:
        return Slot()


__all__ = ["MANIFEST_PATH", "RawEagerStackAdapter"]
