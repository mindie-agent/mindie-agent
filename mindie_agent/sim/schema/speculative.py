# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Acceptance distributions, independent of execution cost.

[Role] Convert prefix marginals or conditional probabilities to accepted counts.
[Invariants] Commit = accepted prefix + one verified bonus token. No step-time
  constants or output-rate formulas participate in this declaration.
[Timeouts & Locks] Pure probability arithmetic, no I/O.
[Side-Effect Policy] Immutable records.
"""
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.json_wire import WireEncoder

from .common import ModelingError

_PMF_SUM_TOLERANCE = 1e-8
_GEOMETRIC_CANCELLATION_THRESHOLD = 1e-6


def _probabilities(values: Sequence[JsonValue]) -> tuple[float, ...]:
    if isinstance(values, str):
        raise ModelingError("acceptance_probability_invalid")
    probabilities: list[float] = []
    for value in values:
        if not isinstance(value, (int, float)):
            raise ModelingError("acceptance_probability_invalid")
        probabilities.append(value)
    return tuple(probabilities)


@dataclass(frozen=True)
class SpeculativeSpec:
    draft_len: int
    acceptance: tuple[float, ...] = field(default_factory=tuple)
    acceptance_mode: str = "marginal"
    accepted_distribution: Slot[tuple[float, ...]] = EMPTY_SLOT
    source: str = ""
    label: str = ""

    def __post_init__(self) -> None:
        if self.draft_len < 0 or self.acceptance_mode not in {"marginal", "conditional"}:
            raise ModelingError("speculative_proposal_or_acceptance_mode_invalid")
        if self.acceptance and self.accepted_distribution.present:
            raise ModelingError("speculative_acceptance_ambiguous")
        if self.accepted_distribution.present:
            values = self.accepted_distribution.value
            if len(values) != self.draft_len + 1:
                raise ModelingError("speculative_distribution_must_cover_all_accepted_counts")
        else:
            values = self.acceptance
            if len(values) != self.draft_len:
                raise ModelingError("speculative_acceptance_requires_each_proposal_position")
            if self.acceptance_mode == "marginal" and any(a < b for a, b in pairwise(values)):
                raise ModelingError("prefix_acceptance_must_be_nonincreasing")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ModelingError("acceptance_probability_invalid")
        if self.accepted_distribution.present:
            total = math.fsum(values)
            if total <= 0 or abs(total - 1.0) > _PMF_SUM_TOLERANCE:
                raise ModelingError("speculative_distribution_must_cover_all_accepted_counts")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue | Sequence[JsonValue]]) -> "SpeculativeSpec":
        names = {"draft_len", "acceptance", "acceptance_mode", "accepted_distribution", "source", "label"}
        # ``num_speculative_tokens`` is the upstream vLLM spelling of the
        # declared draft length.  A repeated declaration must agree.
        aliases = {"num_speculative_tokens"}
        unknown = raw.keys() - names - aliases
        if unknown:
            raise ModelingError("speculative_unknown_fields:" + ",".join(sorted(unknown)))
        draft_len = raw.get("draft_len")
        if "num_speculative_tokens" in raw:
            tokens = raw["num_speculative_tokens"]
            if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
                raise ModelingError("speculative_num_speculative_tokens_invalid")
            if "draft_len" in raw and (
                not isinstance(draft_len, (int, float, str)) or int(draft_len) != tokens
            ):
                raise ModelingError(
                    f"speculative_draft_len_conflict:{draft_len}!={tokens}")
            draft_len = tokens
        if not isinstance(draft_len, int):
            raise ModelingError("speculative_proposal_or_acceptance_mode_invalid")
        acceptance = raw.get("acceptance", ())
        distribution = raw.get("accepted_distribution")
        mode, source, label = raw.get("acceptance_mode", "marginal"), raw.get("source", ""), raw.get("label", "")
        if (not isinstance(acceptance, Sequence) or not isinstance(mode, str)
                or not isinstance(source, str) or not isinstance(label, str)):
            raise ModelingError("speculative_proposal_or_acceptance_mode_invalid")
        accepted: Slot[tuple[float, ...]] = EMPTY_SLOT
        if distribution is not None and distribution is not JsonNull.NULL:
            if not isinstance(distribution, Sequence):
                raise ModelingError("speculative_distribution_must_cover_all_accepted_counts")
            accepted = Slot.of(_probabilities(distribution))
        return cls(draft_len, _probabilities(acceptance), mode, accepted, source, label)

    def acceptance_marginals(self) -> tuple[float, ...]:
        if self.accepted_distribution.present:
            normalized = self.acceptance_distribution()
            return tuple(
                min(1.0, math.fsum(normalized[index + 1:])) for index in range(self.draft_len)
            )
        if self.acceptance_mode == "marginal":
            return self.acceptance
        result: list[float] = []
        survival: float = 1
        for probability in self.acceptance:
            survival *= probability
            result.append(survival)
        return tuple(result)

    def acceptance_distribution(self) -> tuple[float, ...]:
        if self.accepted_distribution.present:
            values = self.accepted_distribution.value
            total = math.fsum(values)
            return tuple(value / total for value in values)
        survival = (1.0, *self.acceptance_marginals(), 0.0)
        return tuple(a - b for a, b in pairwise(survival))

    def expected_committed_tokens(self) -> float:
        return 1.0 + math.fsum(self.acceptance_marginals())

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "draft_len": encode(self.draft_len),
            "acceptance": encode(self.acceptance),
            "acceptance_mode": encode(self.acceptance_mode),
            "accepted_distribution": encode(self.accepted_distribution),
            "source": encode(self.source),
            "label": encode(self.label),
        }


def compute_speculative_accept_step(accept_rate: JsonValue, draft_tokens: JsonValue) -> float:
    """Expected committed tokens in one verification step.

    Use the stable exponential difference near one to avoid cancellation.
    """
    if isinstance(accept_rate, bool) or not isinstance(accept_rate, (int, float)):
        raise ModelingError("speculative_accept_rate_invalid")
    rate = float(accept_rate)
    if not math.isfinite(rate) or rate < 0 or rate > 1.0:
        raise ModelingError("speculative_accept_rate_invalid")
    if (not isinstance(draft_tokens, int) or isinstance(draft_tokens, bool)
            or draft_tokens < 0):
        raise ModelingError("speculative_draft_tokens_invalid")
    if rate == 0.0 or draft_tokens == 0:
        return 1.0
    count = draft_tokens + 1
    if rate == 1.0:
        return float(count)
    gap = 1.0 - rate
    if gap < _GEOMETRIC_CANCELLATION_THRESHOLD:
        expected = -math.expm1(count * math.log1p(-gap)) / gap
        return min(expected, math.nextafter(float(count), 0.0))
    return (1.0 - rate ** count) / gap
