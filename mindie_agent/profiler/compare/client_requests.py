# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compare delivered throughput separately from output agreement and optional labelled guards.

[Role] Align two client logs by stable workload key, never by completion order or response ID.
[Invariants] Timed waves use the inventory calculation. An observed ratio is not an accuracy verdict.
[Timeouts & Locks] Each local input is a bounded snapshot. No network access or locks.
[Side-Effect Policy] Return counts and positions only. Never serialize prompts, keys, texts or token IDs.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain, zip_longest
from pathlib import Path

from ..sources.errors import ProfilerUsageError
from ..sources.request_timings import (
    client_service_metrics,
    client_wave_summary,
    read_client_log,
    read_client_rows,
)

_PROMPT_SHA256 = re.compile(r"[0-9a-f]{64}")
_GUARD_LINE_PREVIEW = 16


@dataclass(frozen=True, slots=True)
class _Completion:
    prompt_sha256: str
    group: int
    prompt_tokens: int
    token_ids: list[int]
    finish_reason: str
    text: str | None


def _identity(row: dict[str, object]) -> tuple[str, str]:
    key, prompt = row.get("key"), row.get("prompt_sha256")
    if not isinstance(key, str) or not key.strip():
        raise ProfilerUsageError("Request comparison needs stable nonempty key values")
    if not isinstance(prompt, str) or not _PROMPT_SHA256.fullmatch(prompt):
        raise ProfilerUsageError("Request comparison requires a lowercase prompt_sha256")
    if "echoed_prompt_sha256" in row and row["echoed_prompt_sha256"] != prompt:
        raise ProfilerUsageError("echoed_prompt_sha256 disagrees with prompt_sha256")
    return key, prompt


def _index(rows: Iterable[dict[str, object]]) -> dict[str, _Completion]:
    indexed = {}
    for row in rows:
        key, prompt = _identity(row)
        if key in indexed:
            raise ProfilerUsageError("Duplicate request key within a workload")
        finish, text = row.get("finish_reason"), row.get("text")
        group, length, tokens = row.get("group"), row.get("prompt_tokens"), row.get("token_ids")
        if row.get("error") or not isinstance(finish, str) or finish not in ("stop", "length"):
            raise ProfilerUsageError("Expected successful completions with finish_reason stop or length")
        if type(group) is not int or group < 0 or type(length) is not int or length < 0:
            raise ProfilerUsageError("Expected nonnegative integer group and prompt_tokens")
        if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise ProfilerUsageError("Request comparison requires nonempty integer token_ids")
        if text is not None and not isinstance(text, str):
            raise ProfilerUsageError("Invalid completion text")
        if "usage_tokens" in row and (type(row["usage_tokens"]) is not int or row["usage_tokens"] != len(tokens)):
            raise ProfilerUsageError("Invalid completion text or usage_tokens inconsistent with token_ids")
        indexed[key] = _Completion(prompt, group, length, tokens, finish, text)
    return indexed


def _differences(left: dict[str, _Completion], right: dict[str, _Completion]) -> dict[str, object]:
    """Count differences on identical inputs. Report the first position without disclosing either value."""
    mismatches = input_mismatches = length_mismatches = 0
    first = None
    for index, (key, a) in enumerate(left.items()):
        if key not in right:
            continue
        b = right[key]
        if (a.prompt_sha256, a.group, a.prompt_tokens) != (b.prompt_sha256, b.group, b.prompt_tokens):
            input_mismatches += 1
            continue
        length_mismatches += len(a.token_ids) != len(b.token_ids)
        if a != b:
            mismatches += 1
            if first is None:
                first = {"request_index": index, "group": a.group}
                if a.token_ids != b.token_ids:
                    first["token_index"] = next(
                        i for i, (x, y) in enumerate(zip_longest(a.token_ids, b.token_ids)) if x != y
                    )
    missing, added = len(left.keys() - right.keys()), len(right.keys() - left.keys())
    aligned = not (missing or added or input_mismatches)
    return {
        "baseline_requests": len(left), "candidate_requests": len(right),
        "missing_keys": missing, "extra_keys": added, "input_mismatches": input_mismatches,
        "matched_inputs": aligned, "length_mismatches": length_mismatches,
        "output_mismatches": mismatches, "matched_outputs": aligned and not mismatches,
        "first_output_difference": first,
    }


def _score_guard(
    path: Path, left: dict[str, _Completion], right: dict[str, _Completion],
) -> dict[str, object]:
    digest, rows = read_client_rows(path)
    seen: set[str] = set()
    baseline_correct = candidate_correct = both_wrong = same_wrong = 0
    lost_lines: list[int] = []
    gained_lines: list[int] = []
    for number, row in rows:
        answer = row.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ProfilerUsageError(
                "--guard-reference needs independent JSONL labels with key, prompt_sha256 and a nonempty "
                "answer. For output agreement alone keep --guard-kind and omit --guard-reference."
            )
        key, prompt = _identity(row)
        if (key in seen or key not in left or key not in right
                or left[key].prompt_sha256 != prompt or right[key].prompt_sha256 != prompt):
            raise ProfilerUsageError("Guard reference must match both sets of unique keys and prompt hashes")
        seen.add(key)
        a, b = left[key].text, right[key].text
        if a is None or b is None:
            raise ProfilerUsageError("Guard scoring requires text outputs in both request logs")
        a, b = a.strip(), b.strip()
        baseline_correct += a == answer
        candidate_correct += b == answer
        both_wrong += a != answer and b != answer
        same_wrong += a == b != answer
        if a == answer != b and len(lost_lines) < _GUARD_LINE_PREVIEW:
            lost_lines.append(number)
        if b == answer != a and len(gained_lines) < _GUARD_LINE_PREVIEW:
            gained_lines.append(number)
    if seen != left.keys() or seen != right.keys():
        raise ProfilerUsageError("Guard reference must cover all guard keys in both logs")
    return {
        "reference_sha256": digest, "baseline_correct": baseline_correct,
        "candidate_correct": candidate_correct, "both_wrong": both_wrong, "same_wrong": same_wrong,
        "lost": len(seen) - candidate_correct - both_wrong, "lost_label_lines": lost_lines,
        "gained": len(seen) - baseline_correct - both_wrong, "gained_label_lines": gained_lines,
    }


def compare_client_requests(
    baseline: Path, candidate: Path, kind: str, guard_kind: str | None, guard_reference: Path | None,
    guard_logs: tuple[Path, Path] | None = None,
) -> dict[str, object]:
    """Compare equivalent timed workloads. Optional guard requests are never pooled into rates."""
    inline = guard_kind if guard_logs is None else None
    a, b = read_client_log(baseline, kind, inline), read_client_log(candidate, kind, inline)
    before, after = client_wave_summary(a), client_wave_summary(b)
    before["request_kind"], after["request_kind"] = kind, kind
    before["guard_kind"], after["guard_kind"] = guard_kind, guard_kind
    diff = _differences(
        _index(chain.from_iterable(a.groups.values())), _index(chain.from_iterable(b.groups.values())),
    )
    guard = None
    if guard_kind is not None:
        if guard_logs is None:
            left, right = _index(a.guards), _index(b.guards)
            guard = _differences(left, right)
        else:
            first, second = (read_client_log(path, guard_kind) for path in guard_logs)
            left = _index(chain.from_iterable(first.groups.values()))
            right = _index(chain.from_iterable(second.groups.values()))
            guard = _differences(left, right)
            guard.update(baseline_log_sha256=first.sha256, candidate_log_sha256=second.sha256)
        if guard_reference is not None:
            guard.update(_score_guard(guard_reference, left, right))
    base_rate, cand_rate = before["median_tokens_per_s"], after["median_tokens_per_s"]
    baseline_metrics = client_service_metrics(a, base_rate if isinstance(base_rate, (float, int)) else None)
    candidate_metrics = client_service_metrics(b, cand_rate if isinstance(cand_rate, (float, int)) else None)
    matched = bool(diff["matched_inputs"] and not diff["length_mismatches"]
                   and before["matched_load"] and after["matched_load"])
    ratio = None
    if matched and isinstance(base_rate, (float, int)) and isinstance(cand_rate, (float, int)):
        ratio = cand_rate / base_rate
    review = not diff["matched_outputs"]
    if guard is not None:
        incorrect = guard_reference is not None and guard["candidate_correct"] != guard["candidate_requests"]
        review = review or not guard["matched_outputs"] or incorrect
    reason = None
    if not diff["matched_inputs"]:
        reason = {"code": "request_inputs_mismatch", "message": "Check request keys, groups, prompt hashes and lengths."}
    elif not matched:
        reason = {"code": "request_load_mismatch", "message": "Check concurrency and input/output lengths across waves."}
    elif review:
        reason = {"code": "output_review_required", "message": "Check output drift and guard results independently of timing."}
    return {
        "mode": "client_requests", "matched_load": matched,
        "status": "not_comparable" if not matched else "comparable_with_limitations" if review else "comparable",
        "first_reason": reason, "accuracy": "review_required" if review else "not_assessed",
        "baseline_tokens_per_s": base_rate, "candidate_tokens_per_s": cand_rate, "observed_ratio": ratio,
        "baseline_metrics": baseline_metrics, "candidate_metrics": candidate_metrics,
        "guard": guard, **diff, "baseline": before, "candidate": after,
    }
