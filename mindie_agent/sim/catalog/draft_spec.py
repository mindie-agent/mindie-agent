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
from typing import Any, Literal

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import (
    ALLOWED_CONTEXT_PROJECTION_MODES,
    ALLOWED_EXECUTION_MODES,
    DEFAULT_DRAFT_PP_STAGES,
    REAL_CHECKPOINT_PROVENANCE,
    DraftSpec,
)
from mindie_agent.sim.schema.workload import SYNTHETIC_EAGLE3_GQA_PROVENANCE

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
SpeculativeMethod = Literal[
    "none", "mtp", "dspark", "dflash", "eagle", "eagle3", "draft_model", "ngram", "ngram_gpu",
]
SPECULATIVE_METHODS: frozenset[str] = frozenset({
    "none", "mtp", "dspark", "dflash", "eagle", "eagle3", "draft_model", "ngram", "ngram_gpu",
})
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
    "eagle": "eagle",
    "eagle3": "eagle3",
    "draft_model": "draft_model",
    "ngram": "ngram",
    "ngram_gpu": "ngram",
}
def _check_nonneg_int(value: Any, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)


def _check_pos_int(value: Any, code: str) -> int:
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
        object.__setattr__(self, "prompt_tokens", _check_nonneg_int(self.prompt_tokens, "dspark_prepare_prompt_invalid"))
        object.__setattr__(self, "draft_tp", _check_pos_int(self.draft_tp, "dspark_prepare_tp_invalid"))
        object.__setattr__(self, "draft_layers", _check_pos_int(self.draft_layers, "dspark_prepare_layers_invalid"))
        object.__setattr__(
            self, "rd2h_tail_valid_bytes", _check_nonneg_int(self.rd2h_tail_valid_bytes, "dspark_prepare_rd2h_invalid")
        )
        object.__setattr__(
            self, "exact_gemm_flops", _check_nonneg_int(self.exact_gemm_flops, "dspark_prepare_flops_invalid")
        )
        object.__setattr__(self, "block_size", _check_pos_int(self.block_size, "dspark_prepare_block_size_invalid"))
        layer_ids = tuple(_check_nonneg_int(v, "dspark_prepare_target_layer_invalid") for v in self.target_layer_ids)
        if len(set(layer_ids)) != len(layer_ids):
            raise ModelingError("dspark_prepare_duplicate_target_layer_ids")
        object.__setattr__(self, "target_layer_ids", layer_ids)
        if not isinstance(self.zero_ffn_context_init, bool) or not isinstance(self.skip_write_when_slot_mapping_none, bool):
            raise ModelingError("dspark_prepare_flags_invalid")

    def to_dict(self) -> dict[str, Any]:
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
    body_q_len_per_step: tuple[int, ...] = ()
    physical_draft_sp_rows: tuple[int, ...] = ()
    selected_logit_rows_per_req: tuple[int, ...] = ()
    step_replay_scopes: tuple[str, ...] = ()
    markov_chain_steps: int = 0

    def __post_init__(self) -> None:
        if self.archetype not in SPECULATIVE_ARCHETYPES:
            raise ModelingError(f"draft_step_schedule_archetype_invalid:{self.archetype!r}")
        if not isinstance(self.serial, bool):
            raise ModelingError("draft_step_schedule_serial_invalid")
        steps = _check_nonneg_int(self.num_steps, "draft_step_schedule_num_steps_invalid")
        object.__setattr__(self, "num_steps", steps)
        body_q = tuple(_check_nonneg_int(v, "draft_step_schedule_body_q_invalid") for v in self.body_q_len_per_step)
        sp_rows = tuple(_check_nonneg_int(v, "draft_step_schedule_sp_rows_invalid") for v in self.physical_draft_sp_rows)
        logits = tuple(_check_nonneg_int(v, "draft_step_schedule_logits_invalid") for v in self.selected_logit_rows_per_req)
        scopes = tuple(str(s) for s in self.step_replay_scopes)
        object.__setattr__(self, "body_q_len_per_step", body_q)
        object.__setattr__(self, "physical_draft_sp_rows", sp_rows)
        object.__setattr__(self, "selected_logit_rows_per_req", logits)
        object.__setattr__(self, "step_replay_scopes", scopes)
        markov = _check_nonneg_int(self.markov_chain_steps, "draft_step_schedule_markov_invalid")
        object.__setattr__(self, "markov_chain_steps", markov)
        if self.archetype in {"none", "ngram"}:
            if steps != 0 or body_q or sp_rows or logits or markov != 0:
                raise ModelingError(f"draft_step_schedule_zero_neural_violated:{self.archetype}")
        elif body_q and len(body_q) != steps:
            raise ModelingError(f"draft_step_schedule_length_mismatch:body_q={len(body_q)}!=steps={steps}")

    def to_dict(self) -> dict[str, Any]:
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
class SpeculativeExecutionContract:
    """Single-owner speculative execution contract encoding real-vs-synthetic draft policy."""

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
    draft_provenance: SpeculativeDraftProvenance = REAL_CHECKPOINT_PROVENANCE
    acceptance_rate: float | None = None

    def __post_init__(self) -> None:
        if self.spec_method not in SPECULATIVE_METHODS:
            raise ModelingError(f"speculative_contract_method_invalid:{self.spec_method!r}")
        if self.archetype not in SPECULATIVE_ARCHETYPES:
            raise ModelingError(f"speculative_contract_archetype_invalid:{self.archetype!r}")
        if _METHOD_TO_ARCHETYPE[self.spec_method] != self.archetype:
            raise ModelingError(
                f"speculative_contract_method_archetype_mismatch:{self.spec_method}!={self.archetype}"
            )
        spec_k = _check_nonneg_int(self.num_speculative_tokens, "speculative_contract_k_invalid")
        if spec_k > MAX_SPECULATIVE_TOKENS:
            raise ModelingError(f"speculative_contract_k_exceeds_max:{spec_k}>{MAX_SPECULATIVE_TOKENS}")
        object.__setattr__(self, "num_speculative_tokens", spec_k)
        object.__setattr__(self, "draft_tp", _check_pos_int(self.draft_tp, "speculative_contract_draft_tp_invalid"))
        object.__setattr__(self, "draft_pp", _check_pos_int(self.draft_pp, "speculative_contract_draft_pp_invalid"))
        object.__setattr__(self, "draft_dcp", _check_pos_int(self.draft_dcp, "speculative_contract_draft_dcp_invalid"))
        object.__setattr__(
            self, "neural_draft_forwards", _check_nonneg_int(self.neural_draft_forwards, "speculative_contract_forwards_invalid")
        )
        if self.optimization_mode not in {"simulation", "modeling"}:
            raise ModelingError(f"speculative_contract_mode_invalid:{self.optimization_mode!r}")
        if not isinstance(self.allow_synthetic_gqa, bool) or not isinstance(self.requires_draft_spec, bool):
            raise ModelingError("speculative_contract_bool_flags_invalid")
        if self.draft_provenance not in SPECULATIVE_DRAFT_PROVENANCES:
            raise ModelingError(f"speculative_contract_provenance_invalid:{self.draft_provenance!r}")
        self._validate_mode_and_archetype(spec_k)
        if self.acceptance_rate is not None:
            if isinstance(self.acceptance_rate, bool):
                raise ModelingError("speculative_contract_acceptance_rate_invalid")
            rate = float(self.acceptance_rate)
            if not math.isfinite(rate) or rate < 0.0 or rate > 1.0:
                raise ModelingError(f"speculative_contract_acceptance_rate_range:{rate!r}")
            object.__setattr__(self, "acceptance_rate", rate)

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

    def require_draft_for_execution(self, draft: DraftSpec | None) -> DraftSpec | None:
        """Fail fast when a real draft is missing or a synthetic draft enters simulation."""
        if self.archetype in {"none", "ngram"}:
            if draft is not None:
                raise ModelingError(f"speculative_contract_forbids_neural_draft:{self.archetype}")
            return None
        if draft is None:
            raise ModelingError(
                f"speculative_contract_missing_real_draft_spec:method={self.spec_method}:mode={self.optimization_mode}"
            )
        if not isinstance(draft, DraftSpec):
            raise ModelingError("speculative_contract_draft_type_invalid")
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
        return draft

    def validate_dcp_spec_gate(
        self,
        draft_spec: DraftSpec | None,
        parallel: Any,
        *,
        dynamic_spec_widths: bool = False,
        use_v2_model_runner: bool = True,
        draft_tp_override: int | None = None,
        spec_draft_tp: int | None = None,
    ) -> None:
        """Validate draft availability and verbatim VA/platform.py:2253-2321,2143 DCP/PCP precedence."""
        dcp = int(getattr(parallel, "dcp", 1) or 1)
        pcp = int(getattr(parallel, "pcp", 1) or 1)
        target_tp = int(getattr(parallel, "tp", 1) or 1)
        if dcp < 1:
            raise ModelingError(f"speculative_contract_parallel_dcp_invalid:{dcp}")
        if dcp > 1 and dynamic_spec_widths:
            raise ModelingError("dynamic_spec_decode_incompatible_with_dcp")
        checked = self.require_draft_for_execution(draft_spec)
        if checked is not None and self.draft_dcp > dcp:
            raise ModelingError(f"speculative_contract_draft_dcp_exceeds_target:{self.draft_dcp}>{dcp}")
        if dcp <= 1:
            return
        if self.spec_method in {"ngram", "ngram_gpu"} or self.archetype in {"none", "ngram"} or checked is None:
            return
        if use_v2_model_runner and self.archetype == "dspark" and checked.attention_kind != "mla":
            return
        if checked.attention_kind == "mla":
            return
        if pcp > 1:
            if pcp != dcp:
                raise ModelingError(f"eagle_gqa_draft_dcp_incompatible:pcp={pcp}!=dcp={dcp}")
            return
        if draft_tp_override is not None and int(draft_tp_override) > 0:
            eff_draft_tp = int(draft_tp_override)
        elif spec_draft_tp is not None and int(spec_draft_tp) > 0:
            eff_draft_tp = int(spec_draft_tp)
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
        self, batch_views: Sequence[Any], *, capture_bucket: int = 0,
    ) -> DraftStepSchedule:
        """Build the deterministic per-step draft schedule for the active decode batch."""
        if self.archetype in {"none", "ngram"}:
            return DraftStepSchedule(archetype=self.archetype, serial=False, num_steps=0)
        active_reqs = [v for v in batch_views if not getattr(v, "padding", False)]
        if not active_reqs:
            return DraftStepSchedule(
                archetype=self.archetype, serial=(self.archetype != "dspark"), num_steps=0,
            )
        verify_rows = 0
        proposing_count = 0
        dspark_q_valid = 0
        max_req_k = 0
        for view in active_reqs:
            q_len = int(getattr(view, "q_len", 1) or 1)
            prop = int(getattr(view, "draft_proposal_tokens", 0) or 0)
            raw_next = getattr(view, "next_draft_proposal_tokens", None)
            req_k = (
                int(raw_next)
                if raw_next is not None
                else (self.num_speculative_tokens if (prop > 0 or getattr(view, "draft_verify", False)) else 0)
            )
            if prop > 0:
                verify_rows += max(q_len, 1 + prop)
            elif getattr(view, "draft_verify", False) or req_k > 0:
                verify_rows += max(q_len, 1)
            if req_k > 0:
                proposing_count += 1
                max_req_k = max(max_req_k, req_k)
                dspark_q_valid += req_k + (0 if self.sample_from_anchor else 1)
        if proposing_count <= 0 or self.num_speculative_tokens <= 0 or max_req_k <= 0:
            return DraftStepSchedule(
                archetype=self.archetype, serial=(self.archetype != "dspark"), num_steps=0,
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
        draft_spec: DraftSpec | None = None,
        page_tokens: int = 0,
        row_bytes: int = 0,
        kernel_rows: int = 0,
    ) -> DSparkPreparePlan:
        """Build the DSpark prefill context-initialization plan (zero routed FFN)."""
        checked = self.require_draft_for_execution(draft_spec)
        if self.archetype != "dspark" or checked is None:
            raise ModelingError(f"speculative_contract_prepare_plan_requires_dspark:{self.archetype}")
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
    config: Mapping[str, Any], *, is_standalone_draft: bool = False,
) -> int:
    """Extract an explicit draft context-length cap from HF/companion config mappings."""
    def _pos_int(value: Any) -> int:
        if isinstance(value, bool) or value is None:
            return 0
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return 0
        return parsed if parsed > 0 else 0

    for key in (
        "dspark_max_model_len",
        "dspark_max_position_embeddings",
        "draft_max_model_len",
        "draft_max_position_embeddings",
        "mtp_max_model_len",
        "mtp_max_position_embeddings",
    ):
        found = _pos_int(config.get(key))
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
        if isinstance(nested, Mapping):
            for key in ("draft_max_model_len", "max_model_len", "max_position_embeddings"):
                found = _pos_int(nested.get(key))
                if found > 0:
                    return found
    if is_standalone_draft:
        for key in ("max_model_len", "max_position_embeddings"):
            found = _pos_int(config.get(key))
            if found > 0:
                return found
    return 0


def effective_draft_context_cap(draft: Any, runtime: Any) -> int:
    """Return the smallest positive declared context-length cap for a drafter."""
    candidates: list[int] = []
    spec_cap = int(getattr(draft, "max_position_embeddings", 0) or 0)
    if spec_cap > 0:
        candidates.append(spec_cap)
    if isinstance(runtime, Mapping):
        meta = dict(runtime)
    else:
        meta = dict(getattr(runtime, "metadata", ()) or ())
    rt_cap = int(meta.get("draft_max_model_len") or 0)
    if rt_cap > 0:
        candidates.append(rt_cap)
    spec_cfg = meta.get("speculative_config")
    if isinstance(spec_cfg, Mapping):
        for key in ("draft_max_model_len", "max_model_len", "max_position_embeddings"):
            cfg_cap = int(spec_cfg.get(key) or 0)
            if cfg_cap > 0:
                candidates.append(cfg_cap)
    return min(candidates) if candidates else 0


SUPPORTED_SPECULATIVE_METHODS: frozenset[str] = frozenset({
    "ngram", "ngram_gpu", "eagle", "eagle3", "mtp",
    "deepseek_mtp", "qwen3_5_mtp", "dflash", "dspark", "draft_model",
})
MTP_SPECULATIVE_METHOD_ALIASES: frozenset[str] = frozenset({
    "mtp", "deepseek_mtp", "qwen3_5_mtp",
})
SERIAL_MTP_STRICT_METHODS: frozenset[str] = frozenset({"qwen3_5_mtp"})


def canonical_speculative_method(method: str | None) -> str:
    """Normalize upstream vLLM MTP method enum aliases to canonical family name."""
    norm = str(method or "none").strip().lower()
    if norm in MTP_SPECULATIVE_METHOD_ALIASES:
        return "mtp"
    return norm or "none"


def is_mtp_speculative_method(method: str | None) -> bool:
    """Return True for any upstream vLLM MTP speculative method enum."""
    return str(method or "").strip().lower() in MTP_SPECULATIVE_METHOD_ALIASES


def is_supported_speculative_method(method: str | None, *, allow_none: bool = False) -> bool:
    """Return True when ``method`` is a documented Ascend V2 speculative method."""
    norm = str(method or "").strip().lower()
    if allow_none and norm == "none":
        return True
    return norm in SUPPORTED_SPECULATIVE_METHODS


def draft_compatible_with_spec_method(draft: Any, method: str | None) -> bool:
    """Single source of truth for speculative method vs attached DraftSpec compatibility."""
    norm = str(method or "").strip().lower()
    if not norm or norm == "none":
        return True
    is_block = bool(
        draft.kind in {"dspark", "mtp_dspark", "dflash"}
        or getattr(draft, "noncausal_query_block", False)
        or getattr(draft, "execution_mode", "") == "block_dspark"
    )
    if norm in {"ngram", "ngram_gpu"}:
        return False
    if norm in {"dspark", "dflash"}:
        return is_block
    if norm in SERIAL_MTP_STRICT_METHODS:
        return draft.kind == "mtp" and not is_block
    if norm in MTP_SPECULATIVE_METHOD_ALIASES:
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
    aux = model.auxiliary
    if aux is None:
        raise ModelingError("catalog_draft_missing")
    dspark_mode = kind in {"dspark", "verify", "draft_verify"}
    draft = aux.dspark if dspark_mode else aux.mtp
    if draft is None:
        if dspark_mode and aux.mtp is not None and aux.mtp.kind in {"mtp_dspark", "dspark"}:
            draft = aux.mtp
        elif not dspark_mode and aux.dspark is not None:
            raise ModelingError("catalog_draft_mode_unavailable:mtp")
        elif dspark_mode:
            raise ModelingError("catalog_draft_mode_unavailable:dspark")
    if draft is None:
        raise ModelingError("catalog_draft_mode_missing")
    draft.validate()
    return draft


__all__ = [
    "ALLOWED_CONTEXT_PROJECTION_MODES",
    "ALLOWED_EXECUTION_MODES",
    "DEFAULT_DRAFT_PP_STAGES",
    "MAX_SPECULATIVE_TOKENS",
    "MTP_SPECULATIVE_METHOD_ALIASES",
    "NGRAM_CPU_PROVENANCE",
    "NO_DRAFT_PROVENANCE",
    "REAL_CHECKPOINT_PROVENANCE",
    "SERIAL_MTP_STRICT_METHODS",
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
    "parse_draft_max_position_embeddings",
    "validate_fia_speculative_tokens",
]
