# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Serving iteration contracts.

[Role] Describe scheduled token work separately from output commits.
[Invariants] Padding is not output; proposal and accepted counts are separate.
[Timeouts & Locks] Finite immutable records, no locks or I/O.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, TypedDict, Unpack

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.overrides import Override

from .common import ModelingError

SYNTHETIC_EAGLE3_GQA_PROVENANCE = "synthetic_eagle3_gqa"


SpeculativeMethod = Literal[
    "none", "mtp", "dspark", "dflash", "dflash2", "eagle", "eagle3", "draft_model", "ngram",
]

_SPECULATIVE_SUFFIX_FAMILIES: tuple[SpeculativeMethod, ...] = ("mtp", "dflash", "eagle3", "eagle")


def _speculative_method_family(raw: JsonValue) -> Slot[SpeculativeMethod]:
    if raw is JsonNull.NULL:
        return Slot[SpeculativeMethod].of("none")
    if not isinstance(raw, str):
        return EMPTY_SLOT
    method = raw.strip().lower()
    if method in {"", "none", "off"}:
        return Slot[SpeculativeMethod].of("none")
    if method in {"dflash2", "dflash_2"}:
        return Slot[SpeculativeMethod].of("dflash2")
    if method in {"ngram", "ngram_gpu", "prompt_lookup"}:
        return Slot[SpeculativeMethod].of("ngram")
    for family in _SPECULATIVE_SUFFIX_FAMILIES:
        if method == family or (method.endswith("_" + family) and method.removesuffix("_" + family)):
            return Slot.of(family)
    if method == "dspark":
        return Slot[SpeculativeMethod].of("dspark")
    if method == "draft_model":
        return Slot[SpeculativeMethod].of("draft_model")
    return EMPTY_SLOT


def normalize_speculative_method(raw: JsonValue) -> Slot[SpeculativeMethod]:
    """Resolve a serving method to its simulator family."""
    family = _speculative_method_family(raw)
    if not family.present:
        raise ModelingError(f"speculative_method_unsupported:{raw}")
    return EMPTY_SLOT if family.value == "none" else family


def is_mtp_speculative_method(method: JsonValue) -> bool:
    """Return True for any upstream vLLM MTP speculative method enum."""
    method_family = _speculative_method_family(method)
    return method_family.present and method_family.value == "mtp"


def is_supported_speculative_method(method: JsonValue, *, allow_none: bool = False) -> bool:
    """Return True when the declaration has a supported method family."""
    family = _speculative_method_family(method)
    return family.present and (allow_none or family.value != "none")


def resolve_prefix_split(prompt_tokens: int, declared_hit_tokens: int) -> tuple[int, int]:
    """Return cached and computed tokens, retaining a suffix token for sampling."""
    hit_tokens = max(0, min(declared_hit_tokens, prompt_tokens - 1))
    return hit_tokens, max(1, prompt_tokens - hit_tokens)


def _prefill_step_token_budget(
    max_num_batched_tokens: int, max_num_input_tokens: Slot[int] = EMPTY_SLOT,
) -> int:
    """Apply a positive input-token cap to the per-step batch budget."""
    budget = max(1, max_num_batched_tokens)
    if max_num_input_tokens.present and max_num_input_tokens.value > 0:
        return min(budget, max_num_input_tokens.value)
    return budget


@dataclass(frozen=True, slots=True)
class SpeculativeWorkloadPolicy:
    """Explicit speculative-decoding policy separating real stacks from synthetic exploration.

    Actual deployment simulation requires a real speculative checkpoint
    (``allow_synthetic_gqa=False``). Hypothetical modeling may explicitly opt
    into a synthetic EAGLE3 GQA draft by setting ``allow_synthetic_gqa=True``
    with mandatory provenance tag ``"synthetic_eagle3_gqa"``.
    """

    spec_method: SpeculativeMethod = "none"
    num_speculative_tokens: int = 0
    allow_synthetic_gqa: bool = False
    synthetic_draft_provenance: str = ""

    @classmethod
    def create(
        cls, spec_method: JsonValue = JsonNull.NULL, num_speculative_tokens: int = 0,
        allow_synthetic_gqa: bool = False, synthetic_draft_provenance: str = "",
    ) -> SpeculativeWorkloadPolicy:
        provenance = synthetic_draft_provenance
        if allow_synthetic_gqa and not provenance.strip():
            provenance = SYNTHETIC_EAGLE3_GQA_PROVENANCE
        method: SpeculativeMethod = "none"
        normalized = normalize_speculative_method(spec_method)
        if normalized.present:
            method = normalized.value
        return cls(method, num_speculative_tokens, allow_synthetic_gqa, provenance)

    def __post_init__(self) -> None:
        if isinstance(self.num_speculative_tokens, bool) or not isinstance(self.num_speculative_tokens, int) or self.num_speculative_tokens < 0:
            raise ModelingError(f"speculative_workload_tokens_invalid:{self.num_speculative_tokens!r}")
        if not isinstance(self.allow_synthetic_gqa, bool):
            raise ModelingError("speculative_workload_allow_synthetic_invalid")
        if self.num_speculative_tokens > 0 and self.spec_method == "none":
            raise ModelingError("speculative_workload_method_required_for_positive_tokens")
        if self.allow_synthetic_gqa:
            if self.spec_method != "eagle3":
                raise ModelingError(f"synthetic_gqa_requires_eagle3_method:{self.spec_method!r}")
            if self.num_speculative_tokens < 1:
                raise ModelingError("synthetic_gqa_requires_positive_speculative_tokens")
            if self.synthetic_draft_provenance.strip() != SYNTHETIC_EAGLE3_GQA_PROVENANCE:
                raise ModelingError(f"synthetic_gqa_provenance_mismatch:{self.synthetic_draft_provenance!r}")
        elif self.synthetic_draft_provenance:
            raise ModelingError(
                f"synthetic_gqa_provenance_forbids_disabled_opt_in:{self.synthetic_draft_provenance!r}"
            )

    def to_dict(self) -> JsonObject:
        return {
            "spec_method": self.spec_method,
            "num_speculative_tokens": self.num_speculative_tokens,
            "allow_synthetic_gqa": self.allow_synthetic_gqa,
            "synthetic_draft_provenance": self.synthetic_draft_provenance,
        }

    def wire_fields(self, _encode: CanonicalValueEncoder) -> JsonObject:
        return self.to_dict()


@dataclass(frozen=True, slots=True)
class PrefixIdentity:
    cache_key: str = ""
    generation: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.generation, bool) or self.generation < 0:
            raise ModelingError("prefix_generation_requires_nonnegative_int")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cache_key": encode(self.cache_key),
            "generation": encode(self.generation),
        }


@dataclass(frozen=True, slots=True)
class RecoverSsmBoundary:
    null_block_id: int
    source_state_idx: Override[Slot[int]] = Override()
    final_state_idx: Slot[int] = EMPTY_SLOT
    boundary_state_idx: Slot[int] = EMPTY_SLOT
    boundary_tokens: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "null_block_id": encode(self.null_block_id),
            "source_state_idx": encode(self.source_state_idx.entries),
            "final_state_idx": encode(self.final_state_idx),
            "boundary_state_idx": encode(self.boundary_state_idx),
            "boundary_tokens": encode(self.boundary_tokens),
        }

    def to_dict(self) -> JsonObject:
        result: JsonObject = {"null_block_id": self.null_block_id, "boundary_tokens": self.boundary_tokens}
        if self.source_state_idx.specified:
            result["source_state_idx"] = self.source_state_idx.value.value if self.source_state_idx.value.present else JsonNull.NULL
        for name, slot in (("final_state_idx", self.final_state_idx),
                           ("boundary_state_idx", self.boundary_state_idx)):
            if slot.present:
                result[name] = slot.value
        return result


class _RequestViewOptions(TypedDict, total=False):
    prefix_tokens: int
    priority: int
    padding: bool
    semantic_phase: str
    execution_mode: str
    media_encoded: bool
    draft_verify: bool
    draft_prepare: bool
    draft_proposal_tokens: int
    draft_accepted_tokens: int
    draft_advanced_tokens: int
    draft_acceptance_resolved: bool
    prompt_tokens: int
    global_q_len: int
    query_ranges: tuple[tuple[int, int], ...]
    padded_q_len: int
    padded_seq_len: int
    state_version: int
    state_slot: Slot[int]
    state_generation: int
    previous_state_publication: str
    next_draft_proposal_tokens: Slot[int]
    mamba_block_table: tuple[int, ...]
    recover_ssm_boundary: Slot[RecoverSsmBoundary]


@dataclass(frozen=True)
class RequestView:
    request_id: str
    q_len: int
    context: int
    samples: bool
    phase: str
    prefix_tokens: int = 0
    priority: int = 0
    padding: bool = False
    semantic_phase: str = ""
    execution_mode: str = ""
    media_encoded: bool = False
    draft_verify: bool = True
    draft_prepare: bool = True
    draft_proposal_tokens: int = 0
    draft_accepted_tokens: int = 0
    # Integer commits sampled or allocated by the acceptance policy.
    draft_advanced_tokens: int = 0
    prompt_tokens: int = 0
    global_q_len: int = 0
    query_ranges: tuple[tuple[int, int], ...] = ()
    #: Physical prefix-pool identity of the request's immutable prefix.
    prefix_identity: PrefixIdentity = PrefixIdentity()
    #: Optional outer physical tensor padding lengths for rectangular BSND/BNSD/BSH layouts.
    padded_q_len: int = 0
    padded_seq_len: int = 0
    #: Monotonic per-request recurrent/KV state version, slot & prior publication.
    state_version: int = 0
    state_slot: Slot[int] = EMPTY_SLOT
    state_generation: int = 0
    previous_state_publication: str = ""
    #: Next-step speculative proposal width decoupled from the current verified width.
    next_draft_proposal_tokens: Slot[int] = EMPTY_SLOT
    #: Optional typed Mamba/SSM block table row & boundary descriptor for align-mode RecoverSSM.
    mamba_block_table: tuple[int, ...] = field(default_factory=tuple)
    recover_ssm_boundary: Slot[RecoverSsmBoundary] = EMPTY_SLOT
    draft_acceptance_resolved: bool = False

    @classmethod
    def create(
        cls, request_id: str, q_len: int, context: int, samples: bool, phase: str, *,
        prefix_cache_key: str = "", prefix_generation: int = 0, **options: Unpack[_RequestViewOptions],
    ) -> RequestView:
        options["semantic_phase"] = options.get("semantic_phase") or phase
        options["execution_mode"] = options.get("execution_mode") or phase
        # A padding view is a physical graph allocation, not an active
        # request.  It has no logical history; any active context belongs to
        # the graph/source declaration, never to this pseudo-request.
        return cls(
            request_id, q_len, 0 if options.get("padding", False) else context, samples, phase,
            prefix_identity=PrefixIdentity(prefix_cache_key, prefix_generation), **options,
        )

    @property
    def prefix_cache_key(self) -> str:
        return self.prefix_identity.cache_key

    @classmethod
    def from_mapping(cls, row: JsonObject) -> RequestView:
        """Decode a legacy request view carried by a serialized operator."""
        def integer(name: str, default: JsonValue = JsonNull.NULL) -> int:
            value = row.get(name, default)
            if type(value) is not int:
                raise ModelingError(f"request_view_integer_required:{name}")
            return value

        def flag(name: str, default: JsonValue = JsonNull.NULL) -> bool:
            value = row.get(name, default)
            if not isinstance(value, bool):
                raise ModelingError(f"request_view_boolean_required:{name}")
            return value

        def text(name: str, default: JsonValue = JsonNull.NULL) -> str:
            value = row.get(name, default)
            if not isinstance(value, str):
                raise ModelingError(f"request_view_text_required:{name}")
            return value

        query_ranges = row.get("query_ranges", [])
        if not isinstance(query_ranges, list):
            raise ModelingError("request_view_query_ranges_invalid")
        ranges: list[tuple[int, int]] = []
        for span in query_ranges:
            if not isinstance(span, list) or len(span) != 2:
                raise ModelingError("request_view_query_range_invalid")
            start, end = span
            if type(start) is not int or type(end) is not int:
                raise ModelingError("request_view_query_range_invalid")
            ranges.append((start, end))
        block_table = row.get("mamba_block_table", [])
        if not isinstance(block_table, list):
            raise ModelingError("request_view_mamba_block_table_invalid")
        blocks: list[int] = []
        for block in block_table:
            if type(block) is not int:
                raise ModelingError("request_view_mamba_block_table_invalid")
            blocks.append(block)
        return cls.create(
            text("request_id"), integer("q_len"), integer("context"), flag("samples"), text("phase"),
            prefix_cache_key=text("prefix_cache_key", ""), prefix_generation=integer("prefix_generation", 0),
            prefix_tokens=integer("prefix_tokens", 0), priority=integer("priority", 0), padding=flag("padding", False),
            semantic_phase=text("semantic_phase", ""), execution_mode=text("execution_mode", ""),
            media_encoded=flag("media_encoded", False), draft_verify=flag("draft_verify", True),
            draft_prepare=flag("draft_prepare", True), draft_proposal_tokens=integer("draft_proposal_tokens", 0),
            draft_accepted_tokens=integer("draft_accepted_tokens", 0),
            draft_advanced_tokens=integer("draft_advanced_tokens", 0),
            draft_acceptance_resolved=flag("draft_acceptance_resolved", False),
            prompt_tokens=integer("prompt_tokens", 0), global_q_len=integer("global_q_len", 0),
            query_ranges=tuple(ranges), padded_q_len=integer("padded_q_len", 0),
            padded_seq_len=integer("padded_seq_len", 0), state_version=integer("state_version", 0),
            state_slot=_wire_int_slot(row, "state_slot"), state_generation=integer("state_generation", 0),
            previous_state_publication=text("previous_state_publication", ""),
            next_draft_proposal_tokens=_wire_int_slot(row, "next_draft_proposal_tokens"),
            mamba_block_table=tuple(blocks), recover_ssm_boundary=_wire_recover_ssm_boundary(row),
        )

    @classmethod
    def from_profile_sequence(
        cls, sequence: Mapping[str, JsonValue], *, phase: str, query: int, context: int,
    ) -> RequestView:
        """Build an active view from a neutral capture sequence and its step geometry."""
        request_id = sequence.get("request_id")
        if not isinstance(request_id, str) or not request_id.strip():
            raise ModelingError("profile_step_sequence_request_id_required")
        numbers: dict[str, int] = {}
        for key, default in (("prompt_tokens", 0), ("prefix_tokens", 0), ("prefix_generation", 0),
                             ("draft_proposal_tokens", 0), ("draft_accepted_tokens", 0)):
            value = sequence.get(key, default)
            if type(value) is not int or value < 0:
                raise ModelingError(f"profile_step_sequence_invalid:{request_id}:{key}")
            numbers[key] = value
        if numbers["prefix_tokens"] > context:
            raise ModelingError(f"profile_step_sequence_prefix_exceeds_context:{request_id}")
        prefix_key = sequence.get("prefix_cache_key", "")
        if not isinstance(prefix_key, str):
            raise ModelingError(f"profile_step_sequence_invalid:{request_id}:prefix_cache_key")
        toggles: dict[str, bool] = {}
        for key, default in (("samples", phase == "decode"), ("media_encoded", False)):
            value = sequence.get(key, default)
            if type(value) is not bool:
                raise ModelingError(f"profile_step_sequence_invalid:{request_id}:{key}")
            toggles[key] = value
        return cls.create(
            request_id=request_id, phase=phase, q_len=query, context=context,
            prefix_cache_key=prefix_key, prefix_generation=numbers["prefix_generation"],
            draft_prepare=False, draft_verify=numbers["draft_proposal_tokens"] > 0,
            prompt_tokens=numbers["prompt_tokens"], prefix_tokens=numbers["prefix_tokens"],
            draft_proposal_tokens=numbers["draft_proposal_tokens"],
            draft_accepted_tokens=numbers["draft_accepted_tokens"],
            samples=toggles["samples"], media_encoded=toggles["media_encoded"],
        )

    @property
    def logical_q_len(self) -> int:
        return 0 if self.padding else self.q_len

    @property
    def verify_query_len(self) -> int:
        """Count target query rows including speculative proposals exactly once."""
        q_len = int(self.q_len or 0)
        if self.padding:
            return q_len
        proposals = int(self.draft_proposal_tokens or 0)
        if self.phase == "decode" and proposals > 0:
            return 1 + proposals
        return q_len + proposals

    @property
    def kv_len(self) -> int:
        if self.padding:
            return 0
        return self.context + (self.global_q_len or self.q_len)

    @property
    def physical_q_len(self) -> int:
        """Outer physical query stride (``padded_q_len`` for BSND/BNSD/BSH, else ``q_len``)."""
        return max(int(self.q_len), int(self.padded_q_len))

    @property
    def physical_kv_len(self) -> int:
        """Outer physical KV stride (``padded_seq_len`` for BSND/BNSD/BSH, else ``kv_len``)."""
        return max(int(self.kv_len), int(self.padded_seq_len))

    def to_dict(self) -> JsonObject:
        payload: JsonObject = {
            "request_id": self.request_id, "q_len": self.q_len,
            "context": self.context, "kv_len": self.kv_len,
            "samples": self.samples, "phase": self.phase,
            "semantic_phase": self.semantic_phase,
            "execution_mode": self.execution_mode,
            "prefix_tokens": self.prefix_tokens, "priority": self.priority,
            "padding": self.padding,
            "media_encoded": self.media_encoded,
            "draft_verify": self.draft_verify,
            "draft_prepare": self.draft_prepare,
            "draft_proposal_tokens": self.draft_proposal_tokens,
            "draft_accepted_tokens": self.draft_accepted_tokens,
            "draft_advanced_tokens": self.draft_advanced_tokens,
            "prompt_tokens": self.prompt_tokens,
            # The execution geometry may have been split across CP/PCP ranks.
            # ``kv_len`` above is derived from ``global_q_len``, so omitting the
            # global width and owned query spans would export an inconsistent
            # request: its cache length could no longer be reconstructed from
            # the local ``q_len``.
            "global_q_len": self.global_q_len,
            "query_ranges": [[start, stop] for start, stop in self.query_ranges],
            "prefix_cache_key": self.prefix_cache_key,
        }
        if self.mamba_block_table:
            payload["mamba_block_table"] = list(self.mamba_block_table)
        if self.recover_ssm_boundary.present:
            payload["recover_ssm_boundary"] = self.recover_ssm_boundary.value.to_dict()
        if self.prefix_identity.generation:
            payload["prefix_generation"] = self.prefix_identity.generation
        if self.draft_acceptance_resolved:
            payload["draft_acceptance_resolved"] = True
        if self.padded_q_len:
            payload["padded_q_len"] = self.padded_q_len
        if self.padded_seq_len:
            payload["padded_seq_len"] = self.padded_seq_len
        if self.state_version:
            payload["state_version"] = self.state_version
        if self.state_slot.present:
            payload["state_slot"] = self.state_slot.value
        if self.state_generation:
            payload["state_generation"] = self.state_generation
        if self.previous_state_publication:
            payload["previous_state_publication"] = self.previous_state_publication
        if self.next_draft_proposal_tokens.present:
            payload["next_draft_proposal_tokens"] = self.next_draft_proposal_tokens.value
        return payload

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        payload: JsonObject = {
            "context": encode(self.context),
            "draft_acceptance_resolved": encode(self.draft_acceptance_resolved),
            "draft_accepted_tokens": encode(self.draft_accepted_tokens),
            "draft_advanced_tokens": encode(self.draft_advanced_tokens),
            "draft_prepare": encode(self.draft_prepare),
            "draft_proposal_tokens": encode(self.draft_proposal_tokens),
            "draft_verify": encode(self.draft_verify),
            "execution_mode": encode(self.execution_mode),
            "global_q_len": encode(self.global_q_len),
            "mamba_block_table": encode(self.mamba_block_table),
            "media_encoded": encode(self.media_encoded),
            "next_draft_proposal_tokens": encode(self.next_draft_proposal_tokens),
            "padded_q_len": encode(self.padded_q_len),
            "padded_seq_len": encode(self.padded_seq_len),
            "padding": encode(self.padding),
            "phase": encode(self.phase),
            "prefix_identity": encode(self.prefix_identity),
            "prefix_tokens": encode(self.prefix_tokens),
            "previous_state_publication": encode(self.previous_state_publication),
            "priority": encode(self.priority),
            "prompt_tokens": encode(self.prompt_tokens),
            "q_len": encode(self.q_len),
            "query_ranges": encode(self.query_ranges),
            "recover_ssm_boundary": encode(self.recover_ssm_boundary),
            "request_id": encode(self.request_id),
            "samples": encode(self.samples),
            "semantic_phase": encode(self.semantic_phase),
            "state_generation": encode(self.state_generation),
            "state_slot": encode(self.state_slot),
            "state_version": encode(self.state_version),
        }
        return payload


def _wire_int_slot(row: JsonObject, name: str) -> Slot[int]:
    value = row.get(name, JsonNull.NULL)
    if value is JsonNull.NULL:
        return EMPTY_SLOT
    if type(value) is not int:
        raise ModelingError(f"request_view_integer_required:{name}")
    return Slot.of(value)


_RECOVER_SSM_NULL_BLOCK_ID = -1


def _wire_recover_ssm_boundary(row: JsonObject) -> Slot[RecoverSsmBoundary]:
    entry = row.get("recover_ssm_boundary", JsonNull.NULL)
    if entry is JsonNull.NULL or entry == {} or entry == []:
        return EMPTY_SLOT
    if isinstance(entry, list):
        fields: JsonObject = {}
        for pair in entry:
            if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str):
                raise ModelingError("request_view_recover_ssm_boundary_invalid")
            fields[pair[0]] = pair[1]
    elif isinstance(entry, dict):
        fields = entry
    else:
        raise ModelingError("request_view_recover_ssm_boundary_invalid")
    return Slot.of(RecoverSsmBoundary(
        null_block_id=_wire_int_slot(fields, "null_block_id").value_or(_RECOVER_SSM_NULL_BLOCK_ID),
        source_state_idx=(Override.of(_wire_int_slot(fields, "source_state_idx"))
                          if "source_state_idx" in fields else Override()),
        final_state_idx=_wire_int_slot(fields, "final_state_idx"),
        boundary_state_idx=_wire_int_slot(fields, "boundary_state_idx"),
        boundary_tokens=_wire_int_slot(fields, "boundary_tokens").value_or(0),
    ))


@dataclass(frozen=True)
class IterationPlan:
    requests: tuple[RequestView, ...]
    iteration: int = 0
    reason: str = "scheduled"
    #: Declared full output length per scheduled request.  Carries the target
    #: acceptance lookup key without inferring it from a table average.
    output_tokens: tuple[tuple[str, int], ...] = ()
    all_request_ids: tuple[str, ...] = ()
    request_statuses: tuple[tuple[str, str], ...] = ()

    @property
    def valid_tokens(self) -> int:
        return sum(view.logical_q_len for view in self.requests)

    @property
    def modes(self) -> set[str]:
        return {view.phase for view in self.requests}

    def to_dict(self) -> JsonObject:
        return {
            "iteration": self.iteration,
            "reason": self.reason,
            "requests": [view.to_dict() for view in self.requests],
            "valid_tokens": self.valid_tokens,
            "mode": selected_mode(self),
            # Acceptance lookup key and completion/status bindings are part of
            # the scheduled plan, not derivable from the request rows.
            "output_tokens": [[request, tokens] for request, tokens in self.output_tokens],
            "all_request_ids": list(self.all_request_ids),
            "request_statuses": [[request, status] for request, status in self.request_statuses],
        }


def selected_mode(plan: IterationPlan) -> str:
    if not plan.requests:
        return "idle"
    modes = plan.modes
    if modes == {"decode"}:
        return "decode"
    if modes == {"prefill"}:
        return "prefill"
    return "mixed"


def commit_tokens_for_view(view: RequestView) -> int:
    """Integer commitment only; never averages, silently commits all q, or clamps overlarge values."""
    verified_window = view.q_len + max(0, view.draft_proposal_tokens)
    raw_advanced = view.draft_advanced_tokens
    if isinstance(raw_advanced, bool) or not isinstance(raw_advanced, int):
        raise ModelingError(
            "recover_ssm_commit_requires_resolved_integer_advancement:"
            + str(view.request_id))
    if raw_advanced < 0 or raw_advanced > verified_window:
        raise ModelingError(
            f"recover_ssm_commit_advancement_out_of_range:{view.request_id}:{raw_advanced}:{verified_window}")
    if raw_advanced > 0:
        return int(raw_advanced)
    if view.draft_acceptance_resolved:
        return 0
    if verified_window > 1:
        raise ModelingError(
            "recover_ssm_commit_requires_resolved_integer_advancement:"
            + str(view.request_id))
    return 1


__all__ = [
    "SYNTHETIC_EAGLE3_GQA_PROVENANCE",
    "SpeculativeWorkloadPolicy",
    "PrefixIdentity",
    "RecoverSsmBoundary",
    "RequestView",
    "IterationPlan",
    "selected_mode",
    "commit_tokens_for_view",
]
