# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Strict three-state condition applicability matcher (matched / unknown / mismatch).

[Invariants]
- Three-state aggregation lattice: mismatch > unknown > matched (never guesses on missing keys).
- Normalizes Ascend framework aliases and validates constraints via packaging.requirements.Requirement.
- Evaluates version ranges via packaging.specifiers.SpecifierSet while explicitly skipping
  <redacted:<kind>:<12hex>> placeholders (never crashes on redacted or malformed version strings).
- Supports exact_set and recursive nested mappings.
- Zero sqlite3 or state_store imports; pure CPU evaluation.
[Timeouts & Locks] None.
[Side-Effect Policy] None.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from mindie_agent.core.observability import record_degraded
from mindie_agent.knowledge.api import (
    ApplicabilityResult,
    ApplicabilityState,
    ConditionMismatch,
)

__all__ = (
    "FRAMEWORK_ALIASES",
    "REDACTED_PLACEHOLDER_RE",
    "combine_applicability",
    "is_redacted_placeholder",
    "match_conditions",
    "mismatches_to_mapping",
    "normalize_framework_name",
)

REDACTED_PLACEHOLDER_RE = re.compile(r"^<redacted:[a-z0-9-]+:[0-9a-f]{12}>$")
_VERSION_SPEC_PREFIXES = ("<", ">", "=", "!", "~")
_ANY_TOKENS = frozenset({"any", "general"})

FRAMEWORK_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "vllmascend": "vllm-ascend",
        "vllm_ascend": "vllm-ascend",
        "vllm-ascend": "vllm-ascend",
        "xllm-service": "xllm",
        "xllm_service": "xllm",
        "xllm": "xllm",
        "mindiesd": "mindie-sd",
        "mindie_sd": "mindie-sd",
        "mindie-sd": "mindie-sd",
        "mindiellm": "mindie-llm",
        "mindie_llm": "mindie-llm",
        "mindie-llm": "mindie-llm",
        "vllmomni": "vllm-omni",
        "vllm_omni": "vllm-omni",
        "vllm-omni": "vllm-omni",
    }
)


def is_redacted_placeholder(value: Any) -> bool:
    """Return True iff value is a <redacted:<kind>:<12hex>> placeholder string."""
    return isinstance(value, str) and bool(REDACTED_PLACEHOLDER_RE.match(value.strip()))


def normalize_framework_name(name: str) -> str:
    """Normalize a framework identifier using canonical Ascend aliases."""
    compact = name.strip().lower().replace("_", "-")
    return FRAMEWORK_ALIASES.get(compact, compact)


def _is_unknown_token(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() == "unknown"


def _contains_unknown(value: Any) -> bool:
    if _is_unknown_token(value):
        return True
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_is_unknown_token(item) for item in value)
    return False


def _is_any_expected(value: Any) -> bool:
    if isinstance(value, str) and value.strip().lower() in _ANY_TOKENS:
        return True
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(isinstance(item, str) and item.strip().lower() in _ANY_TOKENS for item in value)
    return False


def _is_version_specifier_str(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if not stripped or is_redacted_placeholder(stripped):
        return False
    return stripped.startswith(_VERSION_SPEC_PREFIXES)


def _canonical_item_key(value: Any) -> str:
    if isinstance(value, str):
        return json.dumps(value.strip().lower(), ensure_ascii=False)
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


@functools.lru_cache(maxsize=2048)
def _parse_requirement_cached(text: str) -> Requirement | None:
    try:
        return Requirement(text)
    except InvalidRequirement as exc:
        record_degraded("condition_requirement_invalid", type(exc).__name__)
        return None


@functools.lru_cache(maxsize=2048)
def _parse_specifier_set_cached(text: str) -> SpecifierSet | None:
    try:
        return SpecifierSet(text)
    except InvalidSpecifier as exc:
        record_degraded("condition_specifier_invalid", type(exc).__name__)
        return None


@functools.lru_cache(maxsize=2048)
def _parse_version_cached(text: str) -> Version | None:
    try:
        return Version(text)
    except InvalidVersion as exc:
        record_degraded("condition_version_invalid", type(exc).__name__)
        return None


@functools.lru_cache(maxsize=2048)
def _parse_expected_framework_str(text: str) -> tuple[str, SpecifierSet] | None:
    if not text or is_redacted_placeholder(text):
        return None
    req = _parse_requirement_cached(text)
    if req is None or req.marker is not None or req.url is not None or req.extras:
        return None
    return normalize_framework_name(req.name), req.specifier


def _parse_expected_framework_req(raw: Any) -> tuple[str, SpecifierSet] | None:
    if not isinstance(raw, str):
        return None
    return _parse_expected_framework_str(raw.strip())


def _parse_observed_framework(
    raw: Any,
    *,
    sibling_version: Any = None,
) -> tuple[str, Version | None] | None:
    if is_redacted_placeholder(raw):
        return None
    if isinstance(raw, Mapping):
        raw_name = raw.get("name")
        raw_ver = raw.get("version", sibling_version)
        if not isinstance(raw_name, str) or not raw_name.strip() or is_redacted_placeholder(raw_name):
            return None
        parsed_ver: Version | None = None
        if raw_ver is not None and not _is_unknown_token(raw_ver):
            if is_redacted_placeholder(raw_ver):
                return None
            parsed_ver = _parse_version_cached(str(raw_ver).strip())
            if parsed_ver is None:
                return None
        return normalize_framework_name(raw_name), parsed_ver

    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or _is_unknown_token(text):
        return None

    parts = text.split()
    if len(parts) == 2 and not any(op in parts[0] for op in _VERSION_SPEC_PREFIXES):
        ver = _parse_version_cached(parts[1])
        if ver is None:
            return None
        return normalize_framework_name(parts[0]), ver

    req = _parse_requirement_cached(text)
    if req is None or req.marker is not None or req.url is not None or req.extras:
        return None

    norm_name = normalize_framework_name(req.name)
    specs = list(req.specifier)
    if not specs:
        if sibling_version is not None and not _is_unknown_token(sibling_version):
            if is_redacted_placeholder(sibling_version):
                return None
            sib_ver = _parse_version_cached(str(sibling_version).strip())
            if sib_ver is None:
                return None
            return norm_name, sib_ver
        return norm_name, None
    if len(specs) == 1 and specs[0].operator in ("==", "==="):
        spec_ver = _parse_version_cached(specs[0].version)
        if spec_ver is None:
            return None
        return norm_name, spec_ver
    return None


def _eval_framework(
    full_key: str,
    expected: Any,
    observed_val: Any,
    observed_map: Mapping[str, Any],
) -> ApplicabilityResult:
    exp_items = list(expected) if isinstance(expected, (list, tuple, set, frozenset)) else [expected]
    parsed_reqs: list[tuple[str, SpecifierSet]] = []
    for item in exp_items:
        parsed = _parse_expected_framework_req(item)
        if parsed is None:
            return ApplicabilityResult(
                state="unknown",
                missing_conditions=(full_key,),
                reasons=(f"{full_key}: unsupported or redacted framework requirement {item!r}",),
            )
        parsed_reqs.append(parsed)

    obs_items = (
        list(observed_val)
        if isinstance(observed_val, (list, tuple, set, frozenset))
        else [observed_val]
    )
    if not obs_items:
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: observed framework list is empty",),
        )

    sibling_ver = observed_map.get("framework_version")
    saw_unknown = False
    for obs_raw in obs_items:
        parsed_obs = _parse_observed_framework(obs_raw, sibling_version=sibling_ver)
        if parsed_obs is None:
            saw_unknown = True
            continue
        obs_name, obs_ver = parsed_obs
        matching_name_specs = [spec for req_name, spec in parsed_reqs if req_name == obs_name]
        if not matching_name_specs:
            return ApplicabilityResult(
                state="mismatch",
                mismatched_conditions=(
                    ConditionMismatch(
                        key=full_key,
                        required=expected,
                        observed=observed_val,
                        reason=f"framework {obs_name!r} does not match required {expected!r}",
                    ),
                ),
                reasons=(f"{full_key}: framework mismatch ({obs_name!r})",),
            )

        item_matched = False
        item_unknown = False
        for req_spec in matching_name_specs:
            if len(req_spec) == 0:
                item_matched = True
                break
            if obs_ver is None:
                item_unknown = True
            elif obs_ver in req_spec:
                item_matched = True
                break

        if item_matched:
            continue
        if item_unknown:
            saw_unknown = True
            continue
        return ApplicabilityResult(
            state="mismatch",
            mismatched_conditions=(
                ConditionMismatch(
                    key=full_key,
                    required=expected,
                    observed=observed_val,
                    reason=(
                        f"framework {obs_name}=={obs_ver} outside required specifier {expected!r}"
                    ),
                ),
            ),
            reasons=(f"{full_key}: framework version mismatch ({obs_name}=={obs_ver})",),
        )

    if saw_unknown:
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: missing or unparseable framework version",),
        )
    return ApplicabilityResult(state="matched")


def _eval_exact_set(full_key: str, required_items: Any, observed_val: Any) -> ApplicabilityResult:
    if not isinstance(required_items, (list, tuple, set, frozenset)) or _contains_unknown(
        required_items
    ):
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: invalid or unknown exact_set requirement",),
        )
    if not isinstance(observed_val, (list, tuple, set, frozenset)):
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: exact_set requires an observed list",),
        )
    if _contains_unknown(observed_val) or any(is_redacted_placeholder(x) for x in observed_val):
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: observed exact_set contains unknown/redacted entry",),
        )
    req_set = {_canonical_item_key(x) for x in required_items}
    obs_set = {_canonical_item_key(x) for x in observed_val}
    if req_set == obs_set:
        return ApplicabilityResult(state="matched")
    return ApplicabilityResult(
        state="mismatch",
        mismatched_conditions=(
            ConditionMismatch(
                key=full_key,
                required={"exact_set": list(required_items)},
                observed=list(observed_val),
                reason="exact_set mismatch",
            ),
        ),
        reasons=(f"{full_key}: exact_set mismatch",),
    )


def _eval_version_spec(full_key: str, expected_spec: str, observed_val: Any) -> ApplicabilityResult:
    if is_redacted_placeholder(observed_val) or isinstance(
        observed_val, (list, tuple, set, frozenset, Mapping)
    ):
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: observed value cannot be compared against version specifier",),
        )
    spec_set = _parse_specifier_set_cached(expected_spec.strip())
    obs_ver = _parse_version_cached(str(observed_val).strip())
    if spec_set is None or obs_ver is None:
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: unparseable version or specifier",),
        )
    if obs_ver in spec_set:
        return ApplicabilityResult(state="matched")
    return ApplicabilityResult(
        state="mismatch",
        mismatched_conditions=(
            ConditionMismatch(
                key=full_key,
                required=expected_spec,
                observed=observed_val,
                reason=f"version {obs_ver} does not satisfy {spec_set}",
            ),
        ),
        reasons=(f"{full_key}: version {obs_ver} fails {spec_set}",),
    )


def _scalar_equals(expected_item: Any, observed_item: Any) -> bool:
    if isinstance(expected_item, bool) or isinstance(observed_item, bool):
        return type(expected_item) is type(observed_item) and expected_item == observed_item
    if isinstance(expected_item, str) and isinstance(observed_item, str):
        return expected_item.strip().lower() == observed_item.strip().lower()
    return bool(expected_item == observed_item)


def _eval_membership(full_key: str, expected: Any, observed_val: Any) -> ApplicabilityResult:
    allowed = list(expected) if isinstance(expected, (list, tuple, set, frozenset)) else [expected]
    if any(is_redacted_placeholder(item) for item in allowed):
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: redacted placeholder skipped",),
        )

    obs_items = (
        list(observed_val)
        if isinstance(observed_val, (list, tuple, set, frozenset))
        else [observed_val]
    )
    if not obs_items:
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: empty observed value",),
        )
    if any(is_redacted_placeholder(item) for item in obs_items):
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: observed redacted placeholder skipped",),
        )

    saw_unknown = False
    for obs_item in obs_items:
        matched_any = False
        item_unknown = False
        for exp_item in allowed:
            if _is_version_specifier_str(exp_item):
                sub = _eval_version_spec(full_key, exp_item, obs_item)
                if sub.state == "matched":
                    matched_any = True
                    break
                if sub.state == "unknown":
                    item_unknown = True
            elif _scalar_equals(exp_item, obs_item):
                matched_any = True
                break
        if matched_any:
            continue
        if item_unknown:
            saw_unknown = True
            continue
        return ApplicabilityResult(
            state="mismatch",
            mismatched_conditions=(
                ConditionMismatch(
                    key=full_key,
                    required=expected,
                    observed=observed_val,
                    reason=f"observed {obs_item!r} not in allowed {expected!r}",
                ),
            ),
            reasons=(f"{full_key}: observed {obs_item!r} not allowed",),
        )

    if saw_unknown:
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: unparseable version comparison",),
        )
    return ApplicabilityResult(state="matched")


def _eval_single_condition(
    full_key: str,
    leaf_key: str,
    expected: Any,
    observed_map: Mapping[str, Any],
) -> ApplicabilityResult:
    if _contains_unknown(expected):
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: required condition is unknown",),
        )

    has_observed = leaf_key in observed_map
    observed_val = observed_map.get(leaf_key)

    if has_observed and _contains_unknown(observed_val):
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: observed condition is unknown",),
        )

    if _is_any_expected(expected):
        return ApplicabilityResult(state="matched")

    if not has_observed or observed_val is None:
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: missing from observed conditions",),
        )

    if is_redacted_placeholder(expected) or is_redacted_placeholder(observed_val):
        return ApplicabilityResult(
            state="unknown",
            missing_conditions=(full_key,),
            reasons=(f"{full_key}: redacted placeholder skipped",),
        )

    if leaf_key == "framework":
        return _eval_framework(full_key, expected, observed_val, observed_map)

    if isinstance(expected, Mapping):
        if len(expected) == 1 and "exact_set" in expected:
            return _eval_exact_set(full_key, expected["exact_set"], observed_val)
        if not isinstance(observed_val, Mapping):
            return ApplicabilityResult(
                state="mismatch",
                mismatched_conditions=(
                    ConditionMismatch(
                        key=full_key,
                        required=expected,
                        observed=observed_val,
                        reason="expected nested mapping",
                    ),
                ),
                reasons=(f"{full_key}: expected nested mapping",),
            )
        return _match_conditions_prefixed(expected, observed_val, prefix=full_key)

    if _is_version_specifier_str(expected):
        return _eval_version_spec(full_key, expected, observed_val)

    return _eval_membership(full_key, expected, observed_val)


def combine_applicability(results: Sequence[ApplicabilityResult]) -> ApplicabilityResult:
    """Aggregate multiple ApplicabilityResult values under strict lattice: mismatch > unknown > matched."""
    if not results:
        return ApplicabilityResult(state="matched")

    missing: list[str] = []
    missing_seen: set[str] = set()
    mismatches: list[ConditionMismatch] = []
    mismatch_seen: set[tuple[str, str]] = set()
    reasons: list[str] = []
    reason_seen: set[str] = set()
    saw_unknown = False

    for res in results:
        if res.state == "unknown":
            saw_unknown = True
        for key in res.missing_conditions:
            if key not in missing_seen:
                missing_seen.add(key)
                missing.append(key)
        for mm in res.mismatched_conditions:
            sig = (mm.key, mm.reason)
            if sig not in mismatch_seen:
                mismatch_seen.add(sig)
                mismatches.append(mm)
        for reason in res.reasons:
            if reason not in reason_seen:
                reason_seen.add(reason)
                reasons.append(reason)

    state: ApplicabilityState
    if mismatches:
        state = "mismatch"
    elif missing or saw_unknown:
        state = "unknown"
    else:
        state = "matched"

    return ApplicabilityResult(
        state=state,
        missing_conditions=tuple(missing),
        mismatched_conditions=tuple(mismatches),
        reasons=tuple(reasons),
    )


def _match_conditions_prefixed(
    required: Mapping[str, Any],
    observed: Mapping[str, Any] | None,
    *,
    prefix: str = "",
) -> ApplicabilityResult:
    if not required:
        return ApplicabilityResult(state="matched")
    obs_map = observed if observed is not None else {}
    sub_results: list[ApplicabilityResult] = []
    for key, expected in required.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        sub_results.append(_eval_single_condition(full_key, str(key), expected, obs_map))
    return combine_applicability(sub_results)


def match_conditions(
    required: Mapping[str, Any],
    observed: Mapping[str, Any] | None,
) -> ApplicabilityResult:
    """Evaluate required unit conditions against observed runtime conditions (3-state verdict)."""
    return _match_conditions_prefixed(required, observed, prefix="")


def mismatches_to_mapping(
    mismatches: Sequence[ConditionMismatch],
) -> Mapping[str, Mapping[str, Any]]:
    """Convert ConditionMismatch tuple to frozen response mapping keyed by condition name."""
    if not mismatches:
        return MappingProxyType({})
    return MappingProxyType(
        {
            mm.key: MappingProxyType(
                {
                    "required": mm.required,
                    "observed": mm.observed,
                    "reason": mm.reason,
                }
            )
            for mm in mismatches
        }
    )
