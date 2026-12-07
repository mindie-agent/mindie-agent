# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Block drafter acceptance and confidence policy.

[Role] Choose the verified proposal prefix from declared confidence scores.
[Invariants] Structural draft work is computed by the frontend. This policy
  contains probabilities only, never measured proposal/verify durations.
[Timeouts & Locks] O(proposal length), no I/O.
[Side-Effect Policy] Immutable records.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from mindie_agent.sim.ir.total_values import JsonValue

from .common import ModelingError
from .speculative import SpeculativeSpec, _probabilities


@dataclass(frozen=True)
class DsparkSpec:
    draft_len: int
    acceptance: tuple[float, ...]
    acceptance_mode: str = "marginal"
    confidence: tuple[float, ...] = field(default_factory=tuple)
    confidence_threshold: float = 0
    source: str = ""
    label: str = ""

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue | Sequence[JsonValue]]) -> "DsparkSpec":
        allowed = {"draft_len", "acceptance", "acceptance_mode", "confidence",
                   "confidence_threshold", "source", "label"}
        unknown = set(raw) - allowed
        if unknown:
            raise ModelingError("dspark_unknown_fields:" + ",".join(sorted(unknown)))
        draft_len, acceptance = raw["draft_len"], raw["acceptance"]
        confidence = raw.get("confidence", ())
        threshold = raw.get("confidence_threshold", 0)
        mode, source, label = raw.get("acceptance_mode", "marginal"), raw.get("source", ""), raw.get("label", "")
        if (not isinstance(draft_len, int) or not isinstance(acceptance, Sequence)
                or not isinstance(confidence, Sequence) or not isinstance(threshold, (int, float))
                or not isinstance(mode, str) or not isinstance(source, str) or not isinstance(label, str)):
            raise ModelingError("dspark_invalid_fields")
        result = cls(draft_len, _probabilities(acceptance), mode, _probabilities(confidence),
                     threshold, source, label)
        result.step_spec()
        return result

    def step_spec(self) -> SpeculativeSpec:
        declared = SpeculativeSpec(self.draft_len, self.acceptance, self.acceptance_mode)
        if self.confidence and len(self.confidence) != self.draft_len:
            raise ModelingError("confidence_requires_each_proposal_position")
        if any(not 0 <= value <= 1 for value in (*self.confidence, self.confidence_threshold)):
            raise ModelingError("confidence_probability_invalid")
        emitted = self.draft_len
        for index, score in enumerate(self.confidence):
            if score < self.confidence_threshold:
                emitted = index
                break
        return SpeculativeSpec(emitted, declared.acceptance_marginals()[:emitted],
                               source=self.source, label=self.label)
