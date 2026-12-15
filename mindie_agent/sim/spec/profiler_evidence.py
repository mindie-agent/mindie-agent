# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Non-causal profiler structural provenance and step-geometry evidence contracts.

[Role] Carry step-level sequence geometry and provenance metadata extracted from
  profiler captures without leaking observed latencies into forward prediction.
[Invariants] Strictly L0 frozen records; ``no_forward_latency_leakage=True`` is
  enforced at certified production admission boundaries.
[Timeouts & Locks] Pure frozen value validation; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, TypeVar

from mindie_agent.sim.ir.total_values import JsonObject, JsonValue

from .diagnostics import validate_allowed_keys
from .overrides import UNSET, Maybe, is_set
from .validation import (
    PROFILER_PHASES,
    PROFILER_SCOPES,
    ProfilerStepPhase,
    ProfilerStepScope,
    as_str_map,
    narrow_literal,
    opt_bool,
    opt_int,
    opt_int_pairs,
    opt_int_tuple,
    put_scalars,
    req_bool,
    req_int,
    req_seq,
    req_str,
    require_bool,
    require_member,
    require_nonneg_int,
    wire_int_tuple,
    wire_maybe,
)

_EVIDENCE_TOP_KEYS: Final[frozenset[str]] = frozenset({
    "source_kind", "no_forward_latency_leakage", "schema_version", "parser_version",
    "source_path", "quantization_initialization", "steps", "multi_step",
})
_EVIDENCE_STEP_KEYS: Final[frozenset[str]] = frozenset({
    "step_id", "selection_basis", "scenario", "phase", "scope", "query_tokens",
    "context_tokens", "sequences", "replica_assignment", "media_tokens_per_sequence",
    "image_size", "chunk_id",
})
_EVIDENCE_SEQ_KEYS: Final[frozenset[str]] = frozenset({
    "request_id", "prompt_tokens", "prefix_tokens", "prefix_generation",
    "draft_proposal_tokens", "draft_accepted_tokens", "prefix_cache_key",
    "samples", "media_encoded",
})
_PROFILER_PHASE_MAP: Final[dict[str, ProfilerStepPhase]] = {"": "", "prefill": "prefill", "decode": "decode"}
_PROFILER_SCOPE_MAP: Final[dict[str, ProfilerStepScope]] = {"": "", "model": "model", "body": "body"}


@dataclass(frozen=True, slots=True)
class ProfilerSequenceEvidence:
    """Closed per-sequence geometry record captured from a profiler step."""

    request_id: str
    prompt_tokens: int = 0
    prefix_tokens: int = 0
    prefix_generation: int = 0
    draft_proposal_tokens: int = 0
    draft_accepted_tokens: int = 0
    prefix_cache_key: str = ""
    samples: Maybe[bool] = UNSET
    media_encoded: bool = False

    def canonical_wire(self) -> JsonObject:
        return {
            "draft_accepted_tokens": self.draft_accepted_tokens,
            "draft_proposal_tokens": self.draft_proposal_tokens,
            "media_encoded": self.media_encoded,
            "prefix_cache_key": self.prefix_cache_key,
            "prefix_generation": self.prefix_generation,
            "prefix_tokens": self.prefix_tokens,
            "prompt_tokens": self.prompt_tokens,
            "request_id": self.request_id,
            "samples": wire_maybe(self.samples),
        }


@dataclass(frozen=True, slots=True)
class ProfilerStepEvidence:
    """Closed per-step geometry evidence without any observed timing leakage."""

    step_id: str = ""
    selection_basis: str = ""
    scenario: str = ""
    phase: ProfilerStepPhase = ""
    scope: ProfilerStepScope = ""
    query_tokens: tuple[int, ...] = ()
    context_tokens: tuple[int, ...] = ()
    sequences: tuple[ProfilerSequenceEvidence, ...] = ()
    replica_assignment: tuple[tuple[str, int], ...] = ()
    media_tokens_per_sequence: Maybe[int] = UNSET
    image_size: Maybe[tuple[int, ...]] = UNSET
    chunk_id: int = 0

    def __post_init__(self) -> None:
        require_member(self.phase, PROFILER_PHASES, "profiler_evidence.steps.phase")
        require_member(self.scope, PROFILER_SCOPES, "profiler_evidence.steps.scope")
        require_nonneg_int(self.chunk_id, "profiler_evidence.steps.chunk_id")

    def canonical_wire(self) -> JsonObject:
        return {
            "chunk_id": self.chunk_id,
            "context_tokens": list(self.context_tokens),
            "image_size": wire_int_tuple(self.image_size),
            "media_tokens_per_sequence": wire_maybe(self.media_tokens_per_sequence),
            "phase": self.phase,
            "query_tokens": list(self.query_tokens),
            "replica_assignment": [[k, v] for k, v in sorted(self.replica_assignment)],
            "scenario": self.scenario,
            "scope": self.scope,
            "selection_basis": self.selection_basis,
            "sequences": [seq.canonical_wire() for seq in self.sequences],
            "step_id": self.step_id,
        }


@dataclass(frozen=True, slots=True)
class ProfilerEvidence:
    """Non-causal profiler structural provenance and step geometry evidence."""

    source_kind: str = ""
    no_forward_latency_leakage: bool = True
    schema_version: str = ""
    parser_version: str = ""
    source_path: str = ""
    quantization_initialization: str = ""
    steps: tuple[ProfilerStepEvidence, ...] = ()
    multi_step: bool = False

    def __post_init__(self) -> None:
        require_bool(self.no_forward_latency_leakage, "profiler_evidence.no_forward_latency_leakage")
        require_bool(self.multi_step, "profiler_evidence.multi_step")

    def canonical_wire(self) -> JsonObject:
        return {
            "multi_step": self.multi_step,
            "no_forward_latency_leakage": self.no_forward_latency_leakage,
            "parser_version": self.parser_version,
            "quantization_initialization": self.quantization_initialization,
            "schema_version": self.schema_version,
            "source_kind": self.source_kind,
            "source_path": self.source_path,
            "steps": [step.canonical_wire() for step in self.steps],
        }


def encode_profiler_evidence(ev: ProfilerEvidence) -> JsonObject:
    """Encode ``ProfilerEvidence`` to clean ``sim.spec/1`` JSON mapping (omitting ``UNSET``)."""
    steps_out: list[JsonValue] = []
    for st in ev.steps:
        seqs_out: list[JsonValue] = []
        for sq in st.sequences:
            sq_doc: JsonObject = {
                "draft_accepted_tokens": sq.draft_accepted_tokens,
                "draft_proposal_tokens": sq.draft_proposal_tokens,
                "media_encoded": sq.media_encoded,
                "prefix_cache_key": sq.prefix_cache_key,
                "prefix_generation": sq.prefix_generation,
                "prefix_tokens": sq.prefix_tokens,
                "prompt_tokens": sq.prompt_tokens,
                "request_id": sq.request_id,
            }
            put_scalars(sq_doc, (("samples", sq.samples),))
            seqs_out.append(sq_doc)
        st_doc: JsonObject = {
            "chunk_id": st.chunk_id,
            "context_tokens": list(st.context_tokens),
            "phase": st.phase,
            "query_tokens": list(st.query_tokens),
            "replica_assignment": {k: v for k, v in sorted(st.replica_assignment)},
            "scenario": st.scenario,
            "scope": st.scope,
            "selection_basis": st.selection_basis,
            "sequences": seqs_out,
            "step_id": st.step_id,
        }
        put_scalars(st_doc, (("media_tokens_per_sequence", st.media_tokens_per_sequence),))
        if is_set(st.image_size):
            st_doc["image_size"] = list(st.image_size)
        steps_out.append(st_doc)
    return {
        "multi_step": ev.multi_step,
        "no_forward_latency_leakage": ev.no_forward_latency_leakage,
        "parser_version": ev.parser_version,
        "quantization_initialization": ev.quantization_initialization,
        "schema_version": ev.schema_version,
        "source_kind": ev.source_kind,
        "source_path": ev.source_path,
        "steps": steps_out,
    }


_V = TypeVar("_V")


def decode_profiler_evidence(raw: Mapping[str, _V]) -> ProfilerEvidence:
    """Decode ``ProfilerEvidence`` from a validated ``sim.spec/1`` mapping."""
    validate_allowed_keys(raw, _EVIDENCE_TOP_KEYS, section="profiler_evidence")
    steps_raw = req_seq(raw, "steps", "profiler_evidence.steps") if "steps" in raw else ()
    steps: list[ProfilerStepEvidence] = []
    for idx, item in enumerate(steps_raw):
        st_sec = f"profiler_evidence.steps[{idx}]"
        st_map = as_str_map(item, st_sec)
        validate_allowed_keys(st_map, _EVIDENCE_STEP_KEYS, section=st_sec)
        seqs_raw = req_seq(st_map, "sequences", f"{st_sec}.sequences") if "sequences" in st_map else ()
        seqs: list[ProfilerSequenceEvidence] = []
        for sidx, sitem in enumerate(seqs_raw):
            sec = f"{st_sec}.sequences[{sidx}]"
            sq_map = as_str_map(sitem, sec)
            validate_allowed_keys(sq_map, _EVIDENCE_SEQ_KEYS, section=sec)
            seqs.append(ProfilerSequenceEvidence(
                request_id=req_str(sq_map, "request_id", f"{sec}.request_id"),
                prompt_tokens=req_int(sq_map, "prompt_tokens", f"{sec}.prompt_tokens") if "prompt_tokens" in sq_map else 0,
                prefix_tokens=req_int(sq_map, "prefix_tokens", f"{sec}.prefix_tokens") if "prefix_tokens" in sq_map else 0,
                prefix_generation=req_int(sq_map, "prefix_generation", f"{sec}.prefix_generation") if "prefix_generation" in sq_map else 0,
                draft_proposal_tokens=req_int(sq_map, "draft_proposal_tokens", f"{sec}.draft_proposal_tokens") if "draft_proposal_tokens" in sq_map else 0,
                draft_accepted_tokens=req_int(sq_map, "draft_accepted_tokens", f"{sec}.draft_accepted_tokens") if "draft_accepted_tokens" in sq_map else 0,
                prefix_cache_key=req_str(sq_map, "prefix_cache_key", f"{sec}.prefix_cache_key") if "prefix_cache_key" in sq_map else "",
                samples=opt_bool(sq_map, "samples", f"{sec}.samples"),
                media_encoded=req_bool(sq_map, "media_encoded", f"{sec}.media_encoded") if "media_encoded" in sq_map else False,
            ))
        q_toks = opt_int_tuple(st_map, "query_tokens", f"{st_sec}.query_tokens")
        c_toks = opt_int_tuple(st_map, "context_tokens", f"{st_sec}.context_tokens")
        rep_pairs = opt_int_pairs(st_map, "replica_assignment", f"{st_sec}.replica_assignment")
        steps.append(ProfilerStepEvidence(
            step_id=req_str(st_map, "step_id", f"{st_sec}.step_id") if "step_id" in st_map else "",
            selection_basis=req_str(st_map, "selection_basis", f"{st_sec}.selection_basis") if "selection_basis" in st_map else "",
            scenario=req_str(st_map, "scenario", f"{st_sec}.scenario") if "scenario" in st_map else "",
            phase=narrow_literal(st_map, "phase", _PROFILER_PHASE_MAP, f"{st_sec}.phase") if "phase" in st_map else "",
            scope=narrow_literal(st_map, "scope", _PROFILER_SCOPE_MAP, f"{st_sec}.scope") if "scope" in st_map else "",
            query_tokens=q_toks if is_set(q_toks) else (),
            context_tokens=c_toks if is_set(c_toks) else (),
            sequences=tuple(seqs),
            replica_assignment=rep_pairs if is_set(rep_pairs) else (),
            media_tokens_per_sequence=opt_int(st_map, "media_tokens_per_sequence", f"{st_sec}.media_tokens_per_sequence"),
            image_size=opt_int_tuple(st_map, "image_size", f"{st_sec}.image_size"),
            chunk_id=req_int(st_map, "chunk_id", f"{st_sec}.chunk_id") if "chunk_id" in st_map else 0,
        ))
    return ProfilerEvidence(
        source_kind=req_str(raw, "source_kind", "profiler_evidence.source_kind") if "source_kind" in raw else "",
        no_forward_latency_leakage=req_bool(raw, "no_forward_latency_leakage", "profiler_evidence.no_forward_latency_leakage") if "no_forward_latency_leakage" in raw else True,
        schema_version=req_str(raw, "schema_version", "profiler_evidence.schema_version") if "schema_version" in raw else "",
        parser_version=req_str(raw, "parser_version", "profiler_evidence.parser_version") if "parser_version" in raw else "",
        source_path=req_str(raw, "source_path", "profiler_evidence.source_path") if "source_path" in raw else "",
        quantization_initialization=req_str(raw, "quantization_initialization", "profiler_evidence.quantization_initialization") if "quantization_initialization" in raw else "",
        steps=tuple(steps),
        multi_step=req_bool(raw, "multi_step", "profiler_evidence.multi_step") if "multi_step" in raw else False,
    )


__all__ = [
    "ProfilerEvidence",
    "ProfilerSequenceEvidence",
    "ProfilerStepEvidence",
    "decode_profiler_evidence",
    "encode_profiler_evidence",
]
