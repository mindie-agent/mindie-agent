# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed structural draft, MTP, DSpark and Eagle3 auxiliary specifications.

[Role]
  Declare geometry, context-projection mode, execution schedule and cache
  sharding contracts for optional auxiliary proposal and verification heads.

[Invariants]
  * Context independence, projection layout and DCP sharding are explicit
    structural fields; execution and residency never inspect ``source.kind``.
  * Execution schedules come from ``ALLOWED_EXECUTION_MODES`` and context
    projection modes come from ``ALLOWED_CONTEXT_PROJECTION_MODES``.

[Timeouts & Locks]
  Pure immutable dataclass construction and validation; no I/O or locks.

[Side-Effect Policy]
  No filesystem, network or global state mutation.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import is_wire_null, literal_names, wire_integer
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import (
    ALLOWED_CONTEXT_PROJECTION_MODES,
    ALLOWED_EXECUTION_MODES,
    DEFAULT_DRAFT_PP_STAGES,
    REAL_CHECKPOINT_PROVENANCE,
    DraftSpec,
)
from mindie_agent.sim.schema.workload import (
    SYNTHETIC_EAGLE3_GQA_PROVENANCE,
    RequestView,
    SpeculativeMethod,
    is_mtp_speculative_method,
    is_supported_speculative_method,
    normalize_speculative_method,
)

MAX_SPECULATIVE_TOKENS = 15
GEMM_FLOPS_PER_MAC = 2
GQA_KV_BANK_MULTIPLIER = 2
MLA_KV_BANK_MULTIPLIER = 1
NGRAM_CPU_PROVENANCE = "ngram_cpu_match"
NO_DRAFT_PROVENANCE = "none"

SpeculativeArchetype = Literal["none", "mtp", "dspark", "eagle", "eagle3", "draft_model", "ngram"]
SPECULATIVE_ARCHETYPES: frozenset[str] = frozenset({
    "none", "mtp", "dspark", "eagle", "eagle3", "draft_model", "ngram",
})
SPECULATIVE_METHODS: frozenset[str] = frozenset(literal_names(SpeculativeMethod))
SpeculativeDraftProvenance = Literal[
    "real_checkpoint", "ngram_cpu_match", "synthetic_eagle3_gqa", "none",
]
SPECULATIVE_DRAFT_PROVENANCES: frozenset[str] = frozenset({
    REAL_CHECKPOINT_PROVENANCE,
    NGRAM_CPU_PROVENANCE,
    SYNTHETIC_EAGLE3_GQA_PROVENANCE,
    NO_DRAFT_PROVENANCE,
})
_METHOD_TO_ARCHETYPE: dict[str, SpeculativeArchetype] = {
    "none": "none",
    "mtp": "mtp",
    "dspark": "dspark",
    "dflash": "dspark",
    "dflash2": "dspark",
    "eagle": "eagle",
    "eagle3": "eagle3",
    "draft_model": "draft_model",
    "ngram": "ngram",
}
def _check_nonneg_int(value: int, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


def _check_pos_int(value: int, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


@dataclass(frozen=True, slots=True)
class DSparkPreparePlan:
    """Prefill context-initialization contract for DSpark (zero routed MoE FFN)."""

    prompt_tokens: int
    draft_tp: int
    draft_layers: int
    zero_ffn_context_init: bool = True
    skip_write_when_slot_mapping_none: bool = True
    rd2h_tail_valid_bytes: int = 0
    exact_gemm_flops: int = 0
    target_layer_ids: tuple[int, ...] = ()
    block_size: int = 1

    def __post_init__(self) -> None:
        _check_nonneg_int(self.prompt_tokens, "dspark_prepare_prompt_invalid")
        _check_pos_int(self.draft_tp, "dspark_prepare_tp_invalid")
        _check_pos_int(self.draft_layers, "dspark_prepare_layers_invalid")
        _check_nonneg_int(self.rd2h_tail_valid_bytes, "dspark_prepare_rd2h_invalid")
        _check_nonneg_int(self.exact_gemm_flops, "dspark_prepare_flops_invalid")
        _check_pos_int(self.block_size, "dspark_prepare_block_size_invalid")
        for layer in self.target_layer_ids:
            _check_nonneg_int(layer, "dspark_prepare_target_layer_invalid")
        if len(set(self.target_layer_ids)) != len(self.target_layer_ids):
            raise ModelingError("dspark_prepare_duplicate_target_layer_ids")
        if not isinstance(self.zero_ffn_context_init, bool) or not isinstance(self.skip_write_when_slot_mapping_none, bool):
            raise ModelingError("dspark_prepare_flags_invalid")

    def to_dict(self) -> JsonObject:
        return {
            "prompt_tokens": self.prompt_tokens,
            "draft_tp": self.draft_tp,
            "draft_layers": self.draft_layers,
            "zero_ffn_context_init": self.zero_ffn_context_init,
            "skip_write_when_slot_mapping_none": self.skip_write_when_slot_mapping_none,
            "rd2h_tail_valid_bytes": self.rd2h_tail_valid_bytes,
            "exact_gemm_flops": self.exact_gemm_flops,
            "target_layer_ids": list(self.target_layer_ids),
            "block_size": self.block_size,
        }


@dataclass(frozen=True, slots=True)
class DraftStepSchedule:
    """Resolved per-step proposal schedule across MTP, DSpark, EAGLE/EAGLE3, and NGram."""

    archetype: SpeculativeArchetype
    serial: bool
    num_steps: int
    body_q_len_per_step: tuple[int, ...]
    selected_logit_rows_per_req: tuple[int, ...]
    physical_draft_sp_rows: tuple[int, ...] = ()
    step_replay_scopes: tuple[str, ...] = ()
    markov_chain_steps: int = 0

    def __post_init__(self) -> None:
        if self.archetype not in SPECULATIVE_ARCHETYPES:
            raise ModelingError(f"draft_step_schedule_archetype_invalid:{self.archetype!r}")
        if not isinstance(self.serial, bool):
            raise ModelingError("draft_step_schedule_serial_invalid")
        steps = _check_nonneg_int(self.num_steps, "draft_step_schedule_num_steps_invalid")
        for values, code in (
            (self.body_q_len_per_step, "draft_step_schedule_body_q_invalid"),
            (self.physical_draft_sp_rows, "draft_step_schedule_sp_rows_invalid"),
            (self.selected_logit_rows_per_req, "draft_step_schedule_logits_invalid"),
        ):
            for value in values:
                _check_nonneg_int(value, code)
        markov = _check_nonneg_int(self.markov_chain_steps, "draft_step_schedule_markov_invalid")
        body_q = self.body_q_len_per_step
        if self.archetype in {"none", "ngram"}:
            if steps != 0 or body_q or self.physical_draft_sp_rows or self.selected_logit_rows_per_req or markov != 0:
                raise ModelingError(f"draft_step_schedule_zero_neural_violated:{self.archetype}")
        elif body_q and len(body_q) != steps:
            raise ModelingError(f"draft_step_schedule_length_mismatch:body_q={len(body_q)}!=steps={steps}")

    def to_dict(self) -> JsonObject:
        return {
            "archetype": self.archetype,
            "serial": self.serial,
            "num_steps": self.num_steps,
            "body_q_len_per_step": list(self.body_q_len_per_step),
            "physical_draft_sp_rows": list(self.physical_draft_sp_rows),
            "selected_logit_rows_per_req": list(self.selected_logit_rows_per_req),
            "step_replay_scopes": list(self.step_replay_scopes),
            "markov_chain_steps": self.markov_chain_steps,
        }


@dataclass(frozen=True, slots=True)
class _SpeculativeExecutionFields:
    archetype: SpeculativeArchetype
    spec_method: SpeculativeMethod
    num_speculative_tokens: int
    requires_draft_spec: bool
    draft_kv_dtype: str = "bf16"
    draft_tp: int = 1
    draft_pp: int = 1
    draft_dcp: int = 1
    draft_ep_enabled: bool = False
    draft_eplb_enabled: bool = False
    neural_draft_forwards: int = 0
    requires_draft_prepare: bool = False
    sample_from_anchor: bool = False
    hc_collapse_before_sp_gather: bool = False
    connector_kind: str = "none"
    layout_kind: str = "standard"
    optimization_mode: Literal["simulation", "modeling"] = "simulation"
    allow_synthetic_gqa: bool = False
    draft_provenance: SpeculativeDraftProvenance = "real_checkpoint"
    acceptance_rate: Slot[float] = EMPTY_SLOT

@dataclass(frozen=True, slots=True, init=False)
class SpeculativeExecutionContract(_SpeculativeExecutionFields):
    """Single-owner speculative execution contract encoding real-vs-synthetic draft policy."""

    def __init__(
        self, archetype: SpeculativeArchetype, spec_method: str,
        num_speculative_tokens: int, requires_draft_spec: bool,
        draft_kv_dtype: str = "bf16", draft_tp: int = 1, draft_pp: int = 1, draft_dcp: int = 1,
        draft_ep_enabled: bool = False, draft_eplb_enabled: bool = False,
        neural_draft_forwards: int = 0, requires_draft_prepare: bool = False,
        sample_from_anchor: bool = False, hc_collapse_before_sp_gather: bool = False,
        connector_kind: str = "none", layout_kind: str = "standard",
        optimization_mode: Literal["simulation", "modeling"] = "simulation",
        allow_synthetic_gqa: bool = False,
        draft_provenance: SpeculativeDraftProvenance = "real_checkpoint",
        acceptance_rate: Slot[float] = EMPTY_SLOT,
    ) -> None:
        _SpeculativeExecutionFields.__init__(
            self, archetype=archetype, spec_method=canonical_speculative_method(spec_method),
            num_speculative_tokens=num_speculative_tokens, requires_draft_spec=requires_draft_spec,
            draft_kv_dtype=draft_kv_dtype, draft_tp=draft_tp, draft_pp=draft_pp, draft_dcp=draft_dcp,
            draft_ep_enabled=draft_ep_enabled, draft_eplb_enabled=draft_eplb_enabled,
            neural_draft_forwards=neural_draft_forwards, requires_draft_prepare=requires_draft_prepare,
            sample_from_anchor=sample_from_anchor, hc_collapse_before_sp_gather=hc_collapse_before_sp_gather,
            connector_kind=connector_kind, layout_kind=layout_kind, optimization_mode=optimization_mode,
            allow_synthetic_gqa=allow_synthetic_gqa, draft_provenance=draft_provenance, acceptance_rate=acceptance_rate,
        )
        self._validate()

    def _validate(self) -> None:
        if self.archetype not in SPECULATIVE_ARCHETYPES:
            raise ModelingError(f"speculative_contract_archetype_invalid:{self.archetype!r}")
        if _METHOD_TO_ARCHETYPE[self.spec_method] != self.archetype:
            raise ModelingError(
                f"speculative_contract_method_archetype_mismatch:{self.spec_method}!={self.archetype}"
            )
        spec_k = _check_nonneg_int(self.num_speculative_tokens, "speculative_contract_k_invalid")
        if spec_k > MAX_SPECULATIVE_TOKENS:
            raise ModelingError(f"speculative_contract_k_exceeds_max:{spec_k}>{MAX_SPECULATIVE_TOKENS}")
        _check_pos_int(self.draft_tp, "speculative_contract_draft_tp_invalid")
        _check_pos_int(self.draft_pp, "speculative_contract_draft_pp_invalid")
        _check_pos_int(self.draft_dcp, "speculative_contract_draft_dcp_invalid")
        _check_nonneg_int(self.neural_draft_forwards, "speculative_contract_forwards_invalid")
        if self.optimization_mode not in {"simulation", "modeling"}:
            raise ModelingError(f"speculative_contract_mode_invalid:{self.optimization_mode!r}")
        if not isinstance(self.allow_synthetic_gqa, bool) or not isinstance(self.requires_draft_spec, bool):
            raise ModelingError("speculative_contract_bool_flags_invalid")
        if self.draft_provenance not in SPECULATIVE_DRAFT_PROVENANCES:
            raise ModelingError(f"speculative_contract_provenance_invalid:{self.draft_provenance!r}")
        self._validate_mode_and_archetype(spec_k)
        if self.acceptance_rate.present:
            rate = self.acceptance_rate.value
            if isinstance(rate, bool):
                raise ModelingError("speculative_contract_acceptance_rate_invalid")
            if not math.isfinite(rate) or rate < 0.0 or rate > 1.0:
                raise ModelingError(f"speculative_contract_acceptance_rate_range:{rate!r}")

    def _validate_mode_and_archetype(self, spec_k: int) -> None:
        if self.allow_synthetic_gqa:
            if self.optimization_mode != "modeling":
                raise ModelingError("speculative_contract_simulation_forbids_synthetic_gqa")
            if self.spec_method != "eagle3":
                raise ModelingError(f"speculative_contract_synthetic_gqa_requires_eagle3:{self.spec_method!r}")
            if spec_k < 1:
                raise ModelingError("speculative_contract_synthetic_gqa_requires_positive_k")
            if self.draft_provenance != SYNTHETIC_EAGLE3_GQA_PROVENANCE:
                raise ModelingError(f"speculative_contract_synthetic_provenance_required:{self.draft_provenance!r}")
        elif self.draft_provenance == SYNTHETIC_EAGLE3_GQA_PROVENANCE:
            raise ModelingError("speculative_contract_synthetic_provenance_without_opt_in")
        if self.archetype == "none":
            if spec_k != 0 or self.requires_draft_spec or self.neural_draft_forwards != 0:
                raise ModelingError("speculative_contract_none_must_be_inactive")
            if self.draft_provenance != NO_DRAFT_PROVENANCE:
                raise ModelingError(f"speculative_contract_none_provenance_invalid:{self.draft_provenance!r}")
        elif self.archetype == "ngram":
            if spec_k < 1 or self.requires_draft_spec or self.neural_draft_forwards != 0 or self.requires_draft_prepare:
                raise ModelingError("speculative_contract_ngram_must_have_zero_neural_draft")
            if self.draft_provenance != NGRAM_CPU_PROVENANCE:
                raise ModelingError(f"speculative_contract_ngram_provenance_invalid:{self.draft_provenance!r}")
        else:
            if spec_k < 1 or not self.requires_draft_spec:
                raise ModelingError(f"speculative_contract_neural_requires_draft_and_k:{self.archetype}")

    def require_draft_for_execution(self, candidate: Slot[DraftSpec]) -> Slot[DraftSpec]:
        """Fail fast when a real draft is missing or a synthetic draft enters simulation."""
        if self.archetype in {"none", "ngram"}:
            if candidate.present:
                raise ModelingError(f"speculative_contract_forbids_neural_draft:{self.archetype}")
            return EMPTY_SLOT
        if not candidate.present:
            raise ModelingError(
                f"speculative_contract_missing_real_draft_spec:method={self.spec_method}:mode={self.optimization_mode}"
            )
        draft = candidate.value
        if draft.is_synthetic:
            if self.optimization_mode != "modeling" or not self.allow_synthetic_gqa:
                raise ModelingError("speculative_contract_rejects_synthetic_draft_without_modeling_opt_in")
            if draft.draft_provenance != SYNTHETIC_EAGLE3_GQA_PROVENANCE:
                raise ModelingError("speculative_contract_synthetic_draft_provenance_mismatch")
            if draft.kind != "eagle3" or draft.attention_kind != "gqa" or draft.execution_mode != "eagle3_serial":
                raise ModelingError(
                    f"speculative_contract_synthetic_draft_must_be_eagle3_gqa:"
                    f"kind={draft.kind}:attn={draft.attention_kind}:mode={draft.execution_mode}"
                )
        elif self.draft_provenance == SYNTHETIC_EAGLE3_GQA_PROVENANCE:
            raise ModelingError("speculative_contract_real_draft_conflicts_with_synthetic_provenance")
        if not draft_compatible_with_spec_method(draft, self.spec_method):
            raise ModelingError(
                f"speculative_contract_draft_incompatible_with_method:{self.spec_method}:{draft.kind}"
            )
        is_block_draft = bool(
            draft.kind in {"dspark", "mtp_dspark", "dflash"}
            or (draft.noncausal_query_block and draft.block_size > 1)
            or draft.execution_mode == "block_dspark"
        )
        if self.archetype == "dspark" and not is_block_draft:
            raise ModelingError(
                f"speculative_contract_draft_incompatible_with_archetype:{self.archetype}:{draft.kind}"
            )
        if self.archetype == "eagle3" and (draft.kind not in {"eagle", "eagle3"} or is_block_draft):
            raise ModelingError(
                f"speculative_contract_draft_incompatible_with_archetype:{self.archetype}:{draft.kind}"
            )
        draft.validate()
        return candidate

    def validate_dcp_spec_gate(
        self,
        draft_spec: Slot[DraftSpec],
        parallel: ParallelSpec,
        *,
        dynamic_spec_widths: bool = False,
        use_v2_model_runner: bool = True,
        draft_tp_override: Slot[int] = EMPTY_SLOT,
        spec_draft_tp: Slot[int] = EMPTY_SLOT,
    ) -> None:
        """Validate draft availability and verbatim VA/platform.py:2253-2321,2143 DCP/PCP precedence."""
        dcp = int(parallel.dcp or 1)
        pcp = int(parallel.pcp or 1)
        target_tp = int(parallel.tp or 1)
        if dcp < 1:
            raise ModelingError(f"speculative_contract_parallel_dcp_invalid:{dcp}")
        if dcp > 1 and dynamic_spec_widths:
            raise ModelingError("dynamic_spec_decode_incompatible_with_dcp")
        candidate = self.require_draft_for_execution(draft_spec)
        if candidate.present and self.draft_dcp > dcp:
            raise ModelingError(f"speculative_contract_draft_dcp_exceeds_target:{self.draft_dcp}>{dcp}")
        if dcp <= 1 or not candidate.present:
            return
        checked = candidate.value
        if use_v2_model_runner and self.archetype == "dspark" and checked.attention_kind != "mla":
            return
        if checked.attention_kind == "mla":
            return
        if pcp > 1:
            if pcp != dcp:
                raise ModelingError(f"eagle_gqa_draft_dcp_incompatible:pcp={pcp}!=dcp={dcp}")
            return
        if draft_tp_override.present and draft_tp_override.value > 0:
            eff_draft_tp = draft_tp_override.value
        elif spec_draft_tp.present and spec_draft_tp.value > 0:
            eff_draft_tp = spec_draft_tp.value
        elif self.draft_tp > 1:
            eff_draft_tp = int(self.draft_tp)
        else:
            eff_draft_tp = target_tp
        h_kv = int(checked.num_kv_heads)
        h_q = int(checked.num_heads)
        if (
            h_kv <= 0
            or eff_draft_tp <= h_kv
            or dcp > (eff_draft_tp // h_kv)
            or h_q % h_kv != 0
            or (h_q // h_kv) % dcp != 0
        ):
            raise ModelingError(
                f"eagle_gqa_draft_dcp_incompatible:tp={eff_draft_tp}:h_q={h_q}:h_kv={h_kv}:dcp={dcp}"
            )

    def build_step_schedule(
        self, batch_views: Sequence[RequestView], *, capture_bucket: int = 0,
    ) -> DraftStepSchedule:
        """Build the deterministic per-step draft schedule for the active decode batch."""
        if self.archetype in {"none", "ngram"}:
            return DraftStepSchedule(
                archetype=self.archetype, serial=False, num_steps=0,
                body_q_len_per_step=(), selected_logit_rows_per_req=(),
            )
        active_reqs = [v for v in batch_views if not v.padding]
        if not active_reqs:
            return DraftStepSchedule(
                archetype=self.archetype, serial=(self.archetype != "dspark"), num_steps=0,
                body_q_len_per_step=(), selected_logit_rows_per_req=(),
            )
        verify_rows = 0
        proposing_count = 0
        dspark_q_valid = 0
        max_req_k = 0
        for view in active_reqs:
            q_len = int(view.q_len or 1)
            prop = int(view.draft_proposal_tokens or 0)
            req_k = view.next_draft_proposal_tokens.value_or(
                self.num_speculative_tokens if prop > 0 or view.draft_verify else 0,
            )
            if prop > 0:
                verify_rows += max(q_len, 1 + prop)
            elif view.draft_verify or req_k > 0:
                verify_rows += max(q_len, 1)
            if req_k > 0:
                proposing_count += 1
                max_req_k = max(max_req_k, req_k)
                dspark_q_valid += req_k + (0 if self.sample_from_anchor else 1)
        if proposing_count <= 0 or self.num_speculative_tokens <= 0 or max_req_k <= 0:
            return DraftStepSchedule(
                archetype=self.archetype, serial=(self.archetype != "dspark"), num_steps=0,
                body_q_len_per_step=(), selected_logit_rows_per_req=(),
            )
        cap = _check_nonneg_int(capture_bucket, "draft_step_schedule_capture_bucket_invalid")
        if self.archetype == "dspark":
            q_valid = dspark_q_valid
            q_phys = self.draft_tp * ((max(q_valid, cap) + self.draft_tp - 1) // self.draft_tp)
            return DraftStepSchedule(
                archetype="dspark",
                serial=False,
                num_steps=1,
                body_q_len_per_step=(q_valid,),
                physical_draft_sp_rows=(q_phys,),
                selected_logit_rows_per_req=(min(self.num_speculative_tokens, max_req_k),),
                step_replay_scopes=("draft_block",),
                markov_chain_steps=min(self.num_speculative_tokens, max_req_k),
            )
        steps = min(self.num_speculative_tokens, max_req_k)
        body_q = (verify_rows,) + (proposing_count,) * (steps - 1)
        sp_rows_tuple = tuple(
            self.draft_tp * ((max(q, cap) + self.draft_tp - 1) // self.draft_tp)
            for q in body_q
        )
        return DraftStepSchedule(
            archetype=self.archetype,
            serial=True,
            num_steps=steps,
            body_q_len_per_step=body_q,
            physical_draft_sp_rows=sp_rows_tuple,
            selected_logit_rows_per_req=(1,) * steps,
            step_replay_scopes=tuple(f"draft_step_{idx}" for idx in range(steps)),
            markov_chain_steps=0,
        )

    def build_prepare_plan(
        self,
        prompt_len: int,
        *,
        draft_spec: DraftSpec,
        page_tokens: int = 0,
        row_bytes: int = 0,
        kernel_rows: int = 0,
    ) -> DSparkPreparePlan:
        """Build the DSpark prefill context-initialization plan (zero routed FFN)."""
        if self.archetype != "dspark":
            raise ModelingError(f"speculative_contract_prepare_plan_requires_dspark:{self.archetype}")
        checked = self.require_draft_for_execution(Slot.of(draft_spec)).value
        prompt = _check_nonneg_int(prompt_len, "dspark_prepare_prompt_len_invalid")
        input_flops = GEMM_FLOPS_PER_MAC * prompt * checked.input_width * checked.hidden_size
        ctx_mode = str(checked.context_projection_mode or "").strip()
        if not ctx_mode or ctx_mode == "none":
            raise ModelingError("dspark_prepare_requires_context_projection_mode")
        if ctx_mode == "shared_compressed_kv":
            proj_width = (
                checked.kv_lora_rank
                if checked.kv_lora_rank > 0
                else (MLA_KV_BANK_MULTIPLIER * checked.kv_width)
            )
        elif ctx_mode == "per_layer_qkv":
            proj_width = checked.q_width + GQA_KV_BANK_MULTIPLIER * checked.kv_width
        elif checked.attention_kind == "gqa":
            proj_width = GQA_KV_BANK_MULTIPLIER * checked.kv_width
        else:
            mla_qkv = checked.q_lora_rank + checked.kv_lora_rank + checked.qk_rope_head_dim
            proj_width = mla_qkv if mla_qkv > 0 else (MLA_KV_BANK_MULTIPLIER * checked.kv_width)
        kv_flops = GEMM_FLOPS_PER_MAC * prompt * checked.hidden_size * proj_width * checked.layers
        rd2h_bytes = (
            dspark_rd2h_transfer_bytes(
                prompt, page_tokens=page_tokens, row_bytes=row_bytes, kernel_rows=kernel_rows,
            )
            if page_tokens > 0 and row_bytes > 0
            else 0
        )
        return DSparkPreparePlan(
            prompt_tokens=prompt,
            draft_tp=self.draft_tp,
            draft_layers=checked.layers,
            zero_ffn_context_init=True,
            skip_write_when_slot_mapping_none=True,
            rd2h_tail_valid_bytes=rd2h_bytes,
            exact_gemm_flops=int(input_flops + kv_flops),
            target_layer_ids=checked.target_layer_ids,
            block_size=checked.block_size,
        )


def dspark_rd2h_transfer_bytes(
    prompt_tokens: int,
    *,
    page_tokens: int,
    row_bytes: int,
    kernel_rows: int = 0,
) -> int:
    """Compute final-page valid-row prorated SFA RD2H transfer length (dspark_kv.py:180-194)."""
    prompt = _check_nonneg_int(prompt_tokens, "dspark_rd2h_prompt_invalid")
    page = _check_pos_int(page_tokens, "dspark_rd2h_page_tokens_invalid")
    row_pitch = _check_nonneg_int(row_bytes, "dspark_rd2h_row_bytes_invalid")
    if prompt == 0 or row_pitch == 0:
        return 0
    sub_rows = _check_pos_int(kernel_rows, "dspark_rd2h_kernel_rows_invalid") if kernel_rows > 0 else page
    num_pages = (prompt + page - 1) // page
    total = 0
    for logical_idx in range(num_pages):
        remaining = min(page, prompt - logical_idx * page)
        num_kernels = (page + sub_rows - 1) // sub_rows
        for kernel_idx in range(num_kernels):
            rows = min(sub_rows, max(remaining - kernel_idx * sub_rows, 0))
            if rows > 0:
                total += rows * row_pitch
    return int(total)


def parse_draft_max_position_embeddings(
    config: Mapping[str, JsonValue], *, is_standalone_draft: bool = False,
) -> int:
    """Extract an explicit draft context-length cap from HF/companion config mappings."""
    def _cap(value: JsonValue, field: str) -> int:
        if is_wire_null(value):
            return 0
        error = f"draft_context_cap_invalid:{field}:{value!r}"
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ModelingError(error)
        try:
            parsed = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelingError(error) from exc
        if parsed < 0 or (not isinstance(value, str) and parsed != value):
            raise ModelingError(error)
        return parsed

    for key in (
        "dspark_max_model_len",
        "dspark_max_position_embeddings",
        "draft_max_model_len",
        "draft_max_position_embeddings",
        "mtp_max_model_len",
        "mtp_max_position_embeddings",
    ):
        found = _cap(config.get(key, JsonNull.NULL), key)
        if found > 0:
            return found
    for nested_key in (
        "dspark_config",
        "dflash_config",
        "draft_config",
        "speculative_config",
        "mtp_config",
    ):
        nested = config.get(nested_key)
        if isinstance(nested, dict):
            for key in ("draft_max_model_len", "max_model_len", "max_position_embeddings"):
                found = _cap(nested.get(key, JsonNull.NULL), f"{nested_key}.{key}")
                if found > 0:
                    return found
    if is_standalone_draft:
        for key in ("max_model_len", "max_position_embeddings"):
            found = _cap(config.get(key, JsonNull.NULL), key)
            if found > 0:
                return found
    return 0


def effective_draft_context_cap(
    draft: DraftSpec, runtime_fields: Sequence[tuple[str, JsonValue]],
) -> int:
    """Return the smallest positive declared context-length cap for a drafter."""
    candidates = [draft.max_position_embeddings]
    cap = next(
        (value for key, value in reversed(runtime_fields) if key == "draft_max_model_len"), JsonNull.NULL,
    )
    if not is_wire_null(cap) and cap:
        candidates.append(wire_integer(cap, "draft_context_cap_invalid:draft_max_model_len"))
    spec_cfg = next(
        (value for key, value in reversed(runtime_fields) if key == "speculative_config"), JsonNull.NULL,
    )
    if isinstance(spec_cfg, dict):
        for key in ("draft_max_model_len", "max_model_len", "max_position_embeddings"):
            cfg_cap = spec_cfg.get(key, JsonNull.NULL)
            if not is_wire_null(cfg_cap) and cfg_cap:
                candidates.append(wire_integer(cfg_cap, f"draft_context_cap_invalid:{key}"))
    return min((candidate for candidate in candidates if candidate > 0), default=0)


SUPPORTED_SPECULATIVE_METHODS = SPECULATIVE_METHODS - {"none"}
MTP_SPECULATIVE_METHOD_ALIASES: frozenset[str] = frozenset({"mtp"})


def canonical_speculative_method(method: str) -> SpeculativeMethod:
    """Return the canonical family spelling including the inactive method."""
    family = normalize_speculative_method(method)
    return family.value if family.present else "none"


def draft_compatible_with_spec_method(draft: DraftSpec, method: str) -> bool:
    """Single source of truth for speculative method vs attached DraftSpec compatibility."""
    family = normalize_speculative_method(method)
    if not family.present:
        return True
    norm = family.value
    is_block = bool(
        draft.kind in {"dspark", "mtp_dspark", "dflash"}
        or draft.noncausal_query_block
        or draft.execution_mode == "block_dspark"
    )
    if norm == "ngram":
        return False
    if norm in {"dspark", "dflash", "dflash2"}:
        return is_block
    if norm == "mtp":
        return draft.kind in {"mtp", "dspark", "mtp_dspark"}
    if norm in {"eagle", "eagle3"}:
        return draft.kind in {"eagle", "eagle3"} and not is_block
    if norm == "draft_model":
        return draft.kind in {"draft_model", "standalone_draft"} and not is_block
    return False


def validate_fia_speculative_tokens(num_speculative_tokens: int) -> int:
    """Strict contract check: reject explicit K < 0 or K > 15 (Ascend FIA 16-token ceiling)."""
    if isinstance(num_speculative_tokens, bool) or not isinstance(num_speculative_tokens, int):
        raise ModelingError(f"ascend_fia_speculative_tokens_invalid:{num_speculative_tokens!r}")
    requested = int(num_speculative_tokens)
    if requested < 0 or requested > MAX_SPECULATIVE_TOKENS:
        raise ModelingError(
            f"ascend_fia_speculative_tokens_exceeds_limit:{requested}>{MAX_SPECULATIVE_TOKENS}"
        )
    return requested


def optional_draft_spec(model: ModelSpec, kind: str) -> DraftSpec:
    if not model.auxiliary.present:
        raise ModelingError("catalog_draft_missing")
    aux = model.auxiliary.value
    dspark_mode = kind in {"dspark", "verify", "draft_verify"}
    draft = aux.dspark if dspark_mode else aux.mtp
    if not draft.present:
        if dspark_mode and aux.mtp.present and aux.mtp.value.kind in {"mtp_dspark", "dspark"}:
            draft = aux.mtp
        elif not dspark_mode and aux.dspark.present:
            raise ModelingError("catalog_draft_mode_unavailable:mtp")
        elif dspark_mode:
            raise ModelingError("catalog_draft_mode_unavailable:dspark")
    if not draft.present:
        raise ModelingError("catalog_draft_mode_missing")
    draft.value.validate()
    return draft.value


__all__ = [
    "ALLOWED_CONTEXT_PROJECTION_MODES",
    "ALLOWED_EXECUTION_MODES",
    "DEFAULT_DRAFT_PP_STAGES",
    "MAX_SPECULATIVE_TOKENS",
    "MTP_SPECULATIVE_METHOD_ALIASES",
    "NGRAM_CPU_PROVENANCE",
    "NO_DRAFT_PROVENANCE",
    "REAL_CHECKPOINT_PROVENANCE",
    "SPECULATIVE_ARCHETYPES",
    "SPECULATIVE_DRAFT_PROVENANCES",
    "SPECULATIVE_METHODS",
    "SUPPORTED_SPECULATIVE_METHODS",
    "DSparkPreparePlan",
    "DraftStepSchedule",
    "SpeculativeArchetype",
    "SpeculativeDraftProvenance",
    "SpeculativeExecutionContract",
    "SpeculativeMethod",
    "canonical_speculative_method",
    "draft_compatible_with_spec_method",
    "dspark_rd2h_transfer_bytes",
    "effective_draft_context_cap",
    "is_mtp_speculative_method",
    "is_supported_speculative_method",
    "normalize_speculative_method",
    "parse_draft_max_position_embeddings",
    "validate_fia_speculative_tokens",
]
