# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Request progress and draft acceptance.

[Role] Track committed request progress and derive integer draft acceptance.
[Invariants] Only verified token advances commit. Padding never produces tokens.
[Timeouts & Locks] Bounded per-request state and in-memory acceptance policy.
[Side-Effect Policy] Updates per-request progress, acceptance credit and token
  timelines.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Protocol, TypeAlias

from mindie_agent.sim.ir.feature_plan import (
    KvCacheExecutionPolicy,
    MicrobatchSchedulePolicy,
)
from mindie_agent.sim.ir.total_values import JsonNull, JsonValue
from mindie_agent.sim.schema.case import Case as CaseSpec
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import parse_json
from mindie_agent.sim.schema.model import RequestSpec
from mindie_agent.sim.schema.speculative import SpeculativeSpec
from mindie_agent.sim.schema.workload import RequestView

from ..capacity.contracts import _HoldBindingValue
from ..execution.serving_io import TokenTimeline, _TimelineValue
from ..runtime.contracts import Event, LocalBoundaryToken

if TYPE_CHECKING:
    from ..capacity import Memory


def _memory_restart_state(memory: Memory) -> str:
    return repr((
        memory.budget_version, tuple(sorted(memory.owners.items())),
        tuple(sorted(memory.request_versions.items())), tuple(sorted(memory.grants.items())),
        tuple(sorted(memory.retired_requests)),
        tuple((request, tuple(sorted(readers.items())))
              for request, readers in sorted(memory.async_consumer_holds.items())),
    ))


_FeedbackValue: TypeAlias = "None | JsonValue | Sequence[_FeedbackValue] | Mapping[str, _FeedbackValue]"


class _TimedBoundary(Protocol):
    @property
    def sequence(self) -> int: ...
    @property
    def time(self) -> float | None: ...


def _describe_boundary(boundary: _TimedBoundary) -> _FeedbackValue:
    return {"sequence": boundary.sequence, "time_ms": boundary.time}


def _describe_hold(value: _HoldBindingValue) -> _FeedbackValue:
    if isinstance(value, (Event, LocalBoundaryToken)):
        return _describe_boundary(value)
    return value


_DRAFT_ACCEPTANCE_HASH_BITS = 64
_NON_NEURAL_SPEC_METHODS = frozenset({"ngram", "ngram_gpu"})
_DSPARK_SPEC_METHODS = frozenset({"dspark", "dflash"})


def microbatch_policy(runtime: Software) -> MicrobatchSchedulePolicy:
    if runtime.engine_feature_essence.present:
        return runtime.engine_feature_essence.value.microbatch
    return MicrobatchSchedulePolicy(pp_microbatches=runtime.pp_microbatches)


def cache_execution_policy(runtime: Software) -> KvCacheExecutionPolicy | None:
    return runtime.engine_feature_essence.value.kv_cache if runtime.engine_feature_essence.present else None


@dataclass(slots=True)
class Progress:
    request: RequestSpec
    computed: int = 0
    generated: int = 0
    first_token_ms: float | None = None
    finish_ms: float | None = None
    last_token_ms: float | None = None
    admission_ms: float | None = None
    itl_sum: float = 0
    itl_count: int = 0
    itl_max: float = 0
    iterations: int = 0
    decode_steps: int = 0
    started: bool = False
    preemptions: int = 0
    #: Preempted logical request waiting for a real async reader release.
    waiting_for_release: bool = False
    recompute_to: int = 0
    reason: str | None = None
    media_encoded: bool = False
    proposed: int = 0
    accepted: int = 0
    rolled_back: int = 0
    acceptance_credit: float = 0
    release_ms: float = 0
    location: str = "prefill"
    #: Monotonic counter of applied state transitions (commit, preemption or
    #: rollback).  It is not a token identity and never replaces ``computed``.
    state_version: int = 0
    #: Monotonic slot allocation generation (increments on preemption/re-admission).
    state_generation: int = 0
    #: Causal handle of the last committed state publication for this request.
    last_state_publication: str = ""
    #: Context reserved by the batch currently in flight.  Visible only after
    #: ``commit`` so consumers cannot read a candidate state.
    pending_context: int | None = None
    reserved_tokens: int = 0
    host_result: TokenTimeline = field(default_factory=TokenTimeline)
    client_delivery: TokenTimeline = field(default_factory=TokenTimeline)

    def __post_init__(self) -> None:
        # A fully cached prefix still needs its final hidden state for sampling.
        self.computed = min(self.request.prefix_tokens, max(0, self.request.prompt_tokens - 1))
        self.media_encoded = self.request.media_encoded
        self.release_ms = self.request.arrival_ms

    @property
    def prompt_target(self) -> int:
        return max(self.request.prompt_tokens, self.recompute_to)

    @property
    def done(self) -> bool:
        return self.finish_ms is not None or self.reason is not None

    def commit(self, view: RequestView, at_ms: float) -> None:
        advance = 0
        if view.phase == "decode":
            if not view.draft_verify and int(view.q_len) != 1:
                raise ModelingError(
                    "non_speculative_decode_forward_must_commit_one_token:"
                    + view.request_id)
            advance = int(view.draft_advanced_tokens) if view.draft_verify else 1
            advance = min(advance, self.request.output_tokens - self.generated)
            self.computed += advance
            self.decode_steps += 1
            self.proposed += view.draft_proposal_tokens
            self.accepted += max(0, advance - 1)
            self.rolled_back += max(0, view.draft_proposal_tokens - advance + 1)
        else:
            self.computed += view.q_len
            if view.samples and not self.generated:
                advance = min(1, self.request.output_tokens)
        self.iterations += 1
        if advance:
            if self.first_token_ms is None:
                self.first_token_ms = at_ms
                self.itl_count += advance - 1
            else:
                assert self.last_token_ms is not None
                gap = at_ms - self.last_token_ms
                self.itl_sum += gap
                self.itl_count += advance
                self.itl_max = max(self.itl_max, gap)
            self.last_token_ms = at_ms
            self.generated += advance
        if view.q_len and self.request.media_tokens:
            self.media_encoded = True
        if self.generated >= self.request.output_tokens:
            self.finish_ms = at_ms
        self.state_version += 1
        self.pending_context = None
        self.reserved_tokens = 0

    def restart_state(self) -> str:
        # Slots and timelines are value records. This also retains the draft
        # credit, decode draw position and the unrounded release clock.
        return repr(self)

    def to_dict(self) -> dict[str, _TimelineValue]:
        arrival = self.release_ms if math.isfinite(self.release_ms) else self.request.arrival_ms
        return {
            "request_id": self.request.request_id, "arrival_ms": arrival,
            "admission_ms": self.admission_ms, "prompt_tokens": self.request.prompt_tokens,
            "output_tokens": self.request.output_tokens, "generated_tokens": self.generated,
            "first_token_abs_ms": self.first_token_ms, "finish_ms": self.finish_ms,
            "last_token_abs_ms": self.last_token_ms,
            "ttft_ms": None if self.first_token_ms is None else self.first_token_ms - arrival,
            "tpot_ms": ((self.finish_ms - self.first_token_ms) / (self.request.output_tokens - 1)
                        if self.finish_ms is not None and self.first_token_ms is not None
                        and self.request.output_tokens > 1 else None),
            "e2e_ms": None if self.finish_ms is None else self.finish_ms - arrival,
            "status": "served" if self.finish_ms is not None else "unserved",
            "reason": self.reason, "iterations": self.iterations, "preemptions": self.preemptions,
            "state_version": self.state_version,
            "visible_context_tokens": self.computed,
            "committed_tokens": self.generated,
            "pending_context_tokens": self.pending_context,
            "reserved_tokens": self.reserved_tokens,
            "token_event_semantics": "committed_batch" if self.proposed else "discrete",
            "itl": {"count": self.itl_count,
                    "mean_ms": self.itl_sum / self.itl_count if self.itl_count else None,
                    "max_ms": self.itl_max if self.itl_count else None},
            "speculative": {"proposed_tokens": self.proposed, "accepted_tokens": self.accepted,
                            "rolled_back_tokens": self.rolled_back},
        }


def _trace(value: JsonValue, request: str, fallback: str) -> tuple[int, ...]:
    data = parse_json(value) if isinstance(value, str) and value else value
    if isinstance(data, dict):
        data = data.get(request, data.get(fallback, []))
    if not data or data is JsonNull.NULL:
        return ()
    if not isinstance(data, list):
        raise ModelingError("draft_trace_requires_list")
    return tuple(_draft_int(item) for item in data)


def _draft_int(value: JsonValue) -> int:
    if not isinstance(value, (int, float, str)):
        raise ModelingError("draft_value_requires_number")
    return int(value)


@dataclass(frozen=True, slots=True)
class _DraftInputs:
    method: str
    mode: str
    single_spine: bool
    proposal: int | None
    speculative: SpeculativeSpec | None
    accepted: float | None
    accepted_trace: tuple[int, ...]
    proposal_trace: tuple[int, ...]
    seed: int

    @classmethod
    def from_software(cls, runtime: Software, request: str) -> _DraftInputs:
        def field_value(name: str) -> JsonValue:
            return declared_field(runtime.metadata, name).value_or(JsonNull.NULL)

        method = field_value("spec_method")
        mode = field_value("draft_mode")
        width = declared_field(runtime.metadata, "draft_proposal_tokens")
        raw = field_value("speculative")
        spec = None
        if raw and raw is not JsonNull.NULL:
            decoded = parse_json(raw) if isinstance(raw, str) else raw
            if not isinstance(decoded, dict):
                raise ModelingError("draft_speculative_requires_record")
            spec = SpeculativeSpec.from_mapping(decoded)
        accepted = field_value("draft_accept_tokens")
        proposal = width.value if width.present else field_value("num_speculative_tokens")
        seed = field_value("random_seed")
        return cls(
            (str(method or "") if method is not JsonNull.NULL else "").strip().lower(),
            (str(mode or "") if mode is not JsonNull.NULL else "").strip().lower(),
            declared_field(runtime.metadata, "single_spine").present,
            None if proposal is JsonNull.NULL else _draft_int(proposal or 0),
            spec,
            float(accepted) if isinstance(accepted, (int, float, str)) else None,
            _trace(field_value("draft_accept_trace"), request, "accepted"),
            _trace(field_value("draft_proposal_trace"), request, "proposals"),
            0 if seed is JsonNull.NULL else _draft_int(seed),
        )


@dataclass(frozen=True, slots=True)
class DraftPolicy:
    mode: str = ""
    proposal: int = 0
    mean: float | None = 1.0
    trace: tuple[int, ...] = field(default_factory=tuple)
    basis: str = "disabled"
    distribution: tuple[float, ...] = field(default_factory=tuple)
    seed: int = 0
    proposal_trace: tuple[int, ...] = field(default_factory=tuple)

    @property
    def is_neural(self) -> bool:
        return bool(self.mode) and self.mode not in _NON_NEURAL_SPEC_METHODS

    @property
    def requires_draft_prepare(self) -> bool:
        return self.is_neural

    def proposal_for_step(self, state: Progress, remaining: int, budget: int) -> int:
        cap = min(self.proposal, max(0, remaining - 1), max(0, budget - 1))
        if cap <= 0:
            return 0
        if state.decode_steps < len(self.proposal_trace):
            return min(cap, max(0, int(self.proposal_trace[state.decode_steps])))
        return cap

    def next_proposal_for_step(self, next_decode_step: int, remaining_after: int) -> int:
        """Next-step draft proposal width decoupled from the current step's verify width."""
        cap = min(self.proposal, max(0, remaining_after - 1))
        if cap <= 0:
            return 0
        if next_decode_step < len(self.proposal_trace):
            return min(cap, max(0, int(self.proposal_trace[next_decode_step])))
        return cap

    @classmethod
    def for_request(cls, case: CaseSpec, request: RequestSpec) -> DraftPolicy:
        from mindie_agent.sim.catalog.draft_spec import (
            is_supported_speculative_method,
            validate_fia_speculative_tokens,
        )

        runtime = case.runtime
        if runtime.engine_feature_essence.present:
            policy = runtime.engine_feature_essence.value.speculative
            count = policy.num_speculative_tokens
            if policy.method == "none" or not count:
                return cls()
            typed_mode = "eagle3" if policy.method == "eagle" else policy.method
            if not is_supported_speculative_method(typed_mode):
                raise ModelingError(f"unsupported_speculative_method:{typed_mode}")
            probabilities = (
                policy.conditional_accept_probs if policy.acceptance_mode == "conditional"
                else (policy.uniform_alpha,) * count
            )
            survival = [1.0]
            for probability in probabilities:
                survival.append(survival[-1] * probability)
            typed_distribution = tuple(left - right for left, right in pairwise((*survival, 0.0)))
            return cls(typed_mode, count, sum(survival), basis="declared_distribution", distribution=typed_distribution)
        metadata = _DraftInputs.from_software(runtime, request.request_id)
        aux = case.model.auxiliary
        mtp = aux.value.mtp.value if aux.present and aux.value.mtp.present else None
        spec_method = metadata.method
        mode = metadata.mode
        if spec_method == "medusa" or mode == "medusa":
            raise ModelingError("unsupported_speculative_method_on_ascend_v2:medusa")
        if spec_method and not is_supported_speculative_method(spec_method, allow_none=True):
            raise ModelingError(f"unsupported_speculative_method:{spec_method}")
        if spec_method == "none" or mode == "none":
            return cls()
        non_neural = spec_method in _NON_NEURAL_SPEC_METHODS or mode in _NON_NEURAL_SPEC_METHODS
        if non_neural:
            mode = spec_method if spec_method in _NON_NEURAL_SPEC_METHODS else mode
        elif not mode and spec_method:
            mode = spec_method
        # Composed cases declare the runtime policy independently of the
        # catalog's auxiliary weights. An omitted width there means disabled.
        default_prop = mtp.proposal_tokens if mtp is not None and not non_neural and not metadata.single_spine else 0
        proposal = default_prop if metadata.proposal is None else metadata.proposal
        acceptance = runtime.mtp_acceptance_for_output(request.output_tokens)
        mean = acceptance.value if acceptance.present else None
        if not mode and mtp is not None and (proposal > 0 or (mean is not None and mean > 1)):
            mode = "mtp"
        basis = "declared_mean_integer_credit"
        distribution: tuple[float, ...] = tuple()
        spec = metadata.speculative
        allow_dspark = (
            runtime.dspark.present
            and not non_neural
            and (not spec_method or spec_method in _DSPARK_SPEC_METHODS)
            and (not mode or mode in _DSPARK_SPEC_METHODS)
        )
        if allow_dspark:
            spec = runtime.dspark.value.step_spec()
            mode, proposal, mean = "dspark", spec.draft_len, spec.expected_committed_tokens()
            basis = "declared_distribution"
            distribution = spec.acceptance_distribution()
        elif spec is not None:
            proposal, mean = spec.draft_len, spec.expected_committed_tokens()
            if not mode and mtp is not None:
                mode = "mtp"
            basis = "declared_distribution"
            distribution = spec.acceptance_distribution()
        accepted = metadata.accepted
        if accepted is not None:
            mean, basis = float(accepted) + 1.0, "declared_acceptance"
            distribution = ()
        trace, proposal_trace = metadata.accepted_trace, metadata.proposal_trace
        if trace:
            basis = "declared_trace_then_mean"
        if not mode and mean is not None and mean > 1:
            raise ValueError("draft_structure_required_for_speculative_acceptance")
        if not mode:
            return cls()
        if proposal == 0 and distribution == (1.0,):
            return cls(basis="confidence_declined_all_proposals")
        if proposal > 0:
            proposal = validate_fia_speculative_tokens(proposal)
        if (
            proposal <= 0
            or (mean is not None and not 1 <= mean <= proposal + 1)
            or any(value < 0 or value > proposal for value in trace)
            or any(value < 0 or value > proposal for value in proposal_trace)
        ):
            raise ValueError("draft_acceptance_exceeds_declared_proposals")
        return cls(mode, proposal, None if mean is None else float(mean), trace, basis, distribution,
                   metadata.seed, proposal_trace)

    def committed(self, state: Progress, proposal: int) -> int:
        if state.decode_steps < len(self.trace):
            return 1 + min(proposal, self.trace[state.decode_steps])
        if self.distribution:
            material = f"{self.seed}:{state.request.request_id}:{state.decode_steps}".encode()
            draw = int.from_bytes(hashlib.sha256(material).digest()[:8], "big") / (1 << _DRAFT_ACCEPTANCE_HASH_BITS)
            cumulative = 0.0
            for accepted, probability in enumerate(self.distribution):
                cumulative += probability
                if draw < cumulative:
                    return 1 + min(proposal, accepted)
            return 1 + proposal
        if self.mean is None:
            raise ModelingError(f"speculative_acceptance_length_required:{state.request.request_id}")
        credit = state.acceptance_credit + (self.mean - 1) * proposal / max(1, self.proposal)
        credited_tokens = math.floor(credit + 1e-12)
        state.acceptance_credit = credit - credited_tokens
        return 1 + credited_tokens


def running_first(state: Progress) -> tuple[bool, int, float, str]:
    return not state.started, state.request.priority, state.request.arrival_ms, state.request.request_id
