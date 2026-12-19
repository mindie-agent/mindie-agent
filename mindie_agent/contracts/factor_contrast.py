# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen stdlib-only contracts for W3 single-factor contrasts, same-source JIT sets, and serving rollback.

[Role]
  Define immutable, fail-closed boundary DTOs shared across `contracts/kernel.py`,
  `kernel/`, `integrations/`, and `exp/`:
  1. Strict 3-category experiment separation (`pipe_drop_diagnostic` vs
     `single_factor_contrast` vs `serving_ab_rollback`).
  2. Canonical single-factor registry aligned with
     `corpora/evidence/operators/l4-deepgemm-ascend-residency-epilogue-and-peer-overlap-ablation.json`.
  3. Recomputable `SpecializedSourceSet` / `effective_source_digest` resolving
     same-source JIT specialization honestly without tag forgery.
  4. Measured `HostGapProvenance` rejecting hand-filled/synthesized host gaps.
  5. Complete 8-dimension `StepWorkloadSignature` alignment & multi-rank checks.
  6. `FactorContrast`, `FactorialInteraction2x2`, `RollbackVerification`, and
     `ServingAbRollbackRecord`.

[Invariants]
  * Pure Python stdlib ONLY (zero I/O, zero `core/`, `exp/`, or `kernel/` imports).
  * All boundary DTOs are `@dataclass(frozen=True, slots=True)` with fail-fast `__post_init__`.
  * `SpecializedSourceSet.effective_source_digest` is recomputed strictly from
    `base_repo_source_sha256`, `compile_inputs_sha256`, and compiled `entries`
    (never from arbitrary labels or tags).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, get_args

FACTOR_CONTRAST_SCHEMA: Literal["mindie-factor-contrast/1"] = "mindie-factor-contrast/1"
SERVING_AB_ROLLBACK_SCHEMA: Literal["mindie-serving-ab-rollback/1"] = "mindie-serving-ab-rollback/1"
SERVING_COMPARISON_MANIFEST_SCHEMA: Literal["mindie-serving-comparison-manifest/1"] = (
    "mindie-serving-comparison-manifest/1"
)
SERVING_CLIENT_TRIALS_SCHEMA: Literal["mindie-serving-client-trials/1"] = "mindie-serving-client-trials/1"
SERVING_ROLLBACK_RECEIPT_SCHEMA: Literal["mindie-serving-rollback-receipt/1"] = "mindie-serving-rollback-receipt/1"
SPECIALIZED_SOURCE_SET_SCHEMA: Literal["mindie-specialized-source-set/1"] = "mindie-specialized-source-set/1"
HOST_GAP_PROVENANCE_SCHEMA: Literal["mindie-host-gap-provenance/1"] = "mindie-host-gap-provenance/1"
CANONICAL_ABLATION_CORPUS_RELPATH = (
    "corpora/evidence/operators/"
    "l4-deepgemm-ascend-residency-epilogue-and-peer-overlap-ablation.json"
)

ExperimentClass = Literal[
    "pipe_drop_diagnostic",
    "single_factor_contrast",
    "serving_ab_rollback",
    "config_only",
    "standard",
]
EXPERIMENT_CLASSES: tuple[ExperimentClass, ...] = get_args(ExperimentClass)

BuildPurposeTag = Literal["release", "debug_trace", "pipe_drop", "sanitizer", "cycle_trace"]
PersistedBuildPurposeTag = Literal["release", "debug_trace", "pipe_drop", "sanitizer", "cycle_trace", "unknown"]
VALID_BUILD_PURPOSE_TAGS: frozenset[str] = frozenset(get_args(BuildPurposeTag))
VALID_PERSISTED_BUILD_PURPOSE_TAGS: frozenset[str] = frozenset(get_args(PersistedBuildPurposeTag))
NON_PROMOTABLE_PURPOSES: frozenset[str] = frozenset(
    {"debug_trace", "pipe_drop", "sanitizer", "cycle_trace"}
)

CanonicalFactorId = Literal[
    "resident_panel",
    "epilogue_materialization",
    "sparse_snapshot_reuse",
    "megamoe_peer_overlap",
]
CANONICAL_FACTOR_IDS: tuple[CanonicalFactorId, ...] = get_args(CanonicalFactorId)

CounterDirection = Literal["increase", "decrease"]
FactorMechanismVerdict = Literal[
    "confirmed",
    "falsified",
    "unverified_missing_counters",
    "incomparable_counters",
]
SpecializedSourceRole = Literal[
    "primary_source",
    "generated_header",
    "template_source",
    "included_header",
]
VALID_SPECIALIZED_SOURCE_ROLES: frozenset[str] = frozenset(get_args(SpecializedSourceRole))
WorkloadRole = Literal["prefill", "decode", "mixed"]
VALID_WORKLOAD_ROLES: frozenset[str] = frozenset(get_args(WorkloadRole))
OpPipeMetricState = Literal["value", "measured_zero", "unobserved", "not_applicable"]
VALID_OP_PIPE_STATES: frozenset[str] = frozenset(get_args(OpPipeMetricState))
ServingAcceptanceVerdict = Literal[
    "accepted_for_serving",
    "rejected_regressed_rollback_verified",
    "rejected_regressed_rollback_failed",
    "rejected_evidence_invalid",
]
VALID_SERVING_VERDICTS: frozenset[str] = frozenset(get_args(ServingAcceptanceVerdict))

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ZERO_SHA256 = "0" * 64
_FORBIDDEN_SINGLE_FACTOR_DRIFT_KEYS: frozenset[str] = frozenset(
    {
        "tile_shape",
        "tile_bm",
        "tile_bn",
        "tile_bk",
        "precision",
        "dtype",
        "quant_recipe",
        "topology",
        "sku",
        "workload_signature",
        "cann_version",
        "torch_npu_version",
        "driver_version",
    }
)


def _require_hex64(value: str, label: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{label} must be a 64-char lowercase hex SHA-256 string")
    norm = value.removeprefix("sha256:").lower()
    if not _HEX64_RE.fullmatch(norm) or norm == _ZERO_SHA256:
        raise ValueError(f"invalid or all-zero {label}: {value!r}")
    return norm


def _require_nonempty(value: str, label: str) -> str:
    if type(value) is not str or not value.strip() or "\x00" in value:
        raise ValueError(f"{label} must be a nonempty string without NUL bytes")
    return value


def _require_finite(
    value: float | int, label: str, *, positive: bool = False, nonnegative: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    fval = float(value)
    if positive and fval <= 0.0:
        raise ValueError(f"{label} must be > 0, got {fval!r}")
    if nonnegative and fval < 0.0:
        raise ValueError(f"{label} must be >= 0, got {fval!r}")
    return fval


def _normalize_logical_posix_path(raw: str) -> str:
    _require_nonempty(raw, "logical_path")
    if "\\" in raw or raw.startswith("/"):
        raise ValueError(f"logical_path must be a relative POSIX path: {raw!r}")
    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"logical_path escapes root or is empty: {raw!r}")
    return "/".join(parts)


@dataclass(frozen=True, slots=True)
class FactorAliasSpec:
    """Explicit alias mapping to a canonical corpus factor ID with polarity semantics."""

    alias: str
    canonical_id: CanonicalFactorId
    polarity_inverted: bool
    direction_note: str


@dataclass(frozen=True, slots=True)
class CanonicalFactorSpec:
    """Canonical single-factor ablation specification anchored to l4-deepgemm-ascend corpus."""

    factor_id: CanonicalFactorId
    kind: Literal["performance"]
    hypothesis: str
    baseline_description: str
    candidate_description: str
    witness: str
    falsifier: str
    allowed_parameters: tuple[str, ...]
    required_derived_changes: tuple[str, ...]
    expected_counter_directions: tuple[tuple[str, CounterDirection], ...]
    corpus_source: str = CANONICAL_ABLATION_CORPUS_RELPATH

    def __post_init__(self) -> None:
        if self.factor_id not in CANONICAL_FACTOR_IDS:
            raise ValueError(f"unknown canonical factor_id: {self.factor_id!r}")
        _require_nonempty(self.hypothesis, "hypothesis")
        _require_nonempty(self.falsifier, "falsifier")
        if not self.allowed_parameters:
            raise ValueError(f"factor {self.factor_id!r} must declare allowed_parameters")


CANONICAL_SINGLE_FACTORS: Mapping[str, CanonicalFactorSpec] = {
    "resident_panel": CanonicalFactorSpec(
        factor_id="resident_panel",
        kind="performance",
        hypothesis=(
            "Retaining an eligible A or B panel lowers executed refill bytes "
            "at the corresponding boundary."
        ),
        baseline_description="Refill the eligible panel at each use.",
        candidate_description="Retain it through the last legally placed consumer.",
        witness=(
            "L1 refills, P05 bytes and worst-owner waits. A complete equal-panel "
            "4x8 cold rectangle has 64 requests over 12 distinct panels under ideal retention."
        ),
        falsifier=(
            "Eligible repeated work shows no refill-byte reduction, an owner "
            "exceeds L1/flags, or output parity fails."
        ),
        allowed_parameters=(
            "resident_panel",
            "resident_panel_owner",
            "resident_panel_axis",
            "retain_a_panel",
            "retain_b_panel",
        ),
        required_derived_changes=(
            "l1_panel_lifetime_schedule",
            "panel_release_barrier",
            "specialized_header_sha256",
            "physical_entry",
        ),
        expected_counter_directions=(
            ("l1_refill_bytes", "decrease"),
            ("p05_bytes", "decrease"),
        ),
    ),
    "epilogue_materialization": CanonicalFactorSpec(
        factor_id="epilogue_materialization",
        kind="performance",
        hypothesis=(
            "A resident AIV epilogue removes one BF16 GM store and reload for "
            "4*M*N logical bytes."
        ),
        baseline_description="Materialize the dense BF16 epilogue input in GM.",
        candidate_description="Hand off directly to the eligible AIV epilogue.",
        witness="P03 source/destination bytes, MTE3 and terminal scale/output stores.",
        falsifier=(
            "The paired ledger fails the 4*M*N delta, an observable intermediate "
            "was removed, or output/padding parity fails."
        ),
        allowed_parameters=(
            "epilogue_materialization",
            "epilogue_handoff",
            "fixpipe_to_aiv_handoff",
            "materialize_bf16_gm",
        ),
        required_derived_changes=(
            "handoff_ring_slot_count",
            "aiv_epilogue_sync_events",
            "specialized_header_sha256",
            "physical_entry",
        ),
        expected_counter_directions=(
            ("p03_gm_bytes", "decrease"),
            ("mte3_bytes", "decrease"),
        ),
    ),
    "sparse_snapshot_reuse": CanonicalFactorSpec(
        factor_id="sparse_snapshot_reuse",
        kind="performance",
        hypothesis=(
            "FIRST then REUSE replaces repeated selected-page gathers with "
            "132*U or 68*U compact bytes per read."
        ),
        baseline_description="Use FIRST for each matching score invocation.",
        candidate_description="Use FIRST once and REUSE on a valid generation.",
        witness=(
            "Count page gathers, compact reads and writes, and the break-even "
            "reuse count with FIRST charged."
        ),
        falsifier=(
            "Reuse retains page-gather demand, stale generations pass admission, "
            "or matched logits differ."
        ),
        allowed_parameters=(
            "sparse_snapshot_reuse",
            "snapshot_mode",
            "snapshot_reuse_generation_guard",
        ),
        required_derived_changes=(
            "compact_snapshot_buffer_bytes",
            "snapshot_generation_key",
            "specialized_header_sha256",
            "physical_entry",
        ),
        expected_counter_directions=(
            ("page_gather_count", "decrease"),
            ("compact_snapshot_reads", "increase"),
        ),
    ),
    "megamoe_peer_overlap": CanonicalFactorSpec(
        factor_id="megamoe_peer_overlap",
        kind="performance",
        hypothesis=(
            "Legal peer windows hide part of pull/push service behind "
            "independent local work at fixed payload."
        ),
        baseline_description="Serialize eligible local work and peer service.",
        candidate_description="Overlap only when both dependencies and resources allow it.",
        witness=(
            "Paired peer/compute intervals, ring credit retirement, conserved "
            "payload and drained graph P50."
        ),
        falsifier=(
            "No peer/compute intersection is exposed, ordered completion or "
            "payload conservation fails, or paired drained graph P50 shows no improvement."
        ),
        allowed_parameters=(
            "megamoe_peer_overlap",
            "peer_overlap",
            "peer_overlap_window_mode",
        ),
        required_derived_changes=(
            "credit_ring_depth",
            "peer_overlap_stream_events",
            "specialized_header_sha256",
            "physical_entry",
        ),
        expected_counter_directions=(
            ("peer_compute_intersection_us", "increase"),
        ),
    ),
}

FACTOR_ALIASES: Mapping[str, FactorAliasSpec] = {
    "epilogue_handoff": FactorAliasSpec(
        alias="epilogue_handoff",
        canonical_id="epilogue_materialization",
        polarity_inverted=True,
        direction_note=(
            "epilogue_handoff=True corresponds to epilogue_materialization candidate "
            "(direct Fixpipe->AIV handoff, no GM materialization); "
            "epilogue_handoff=False corresponds to baseline (GM materialization enabled)."
        ),
    ),
    "peer_overlap": FactorAliasSpec(
        alias="peer_overlap",
        canonical_id="megamoe_peer_overlap",
        polarity_inverted=False,
        direction_note=(
            "peer_overlap=True maps directly (same polarity) to megamoe_peer_overlap candidate."
        ),
    ),
}


def resolve_canonical_factor(factor_id: str) -> tuple[CanonicalFactorSpec, bool]:
    """Resolve a canonical factor ID or registered alias into `(CanonicalFactorSpec, polarity_inverted)`."""
    if type(factor_id) is not str or not factor_id.strip():
        raise ValueError("factor_id must be a nonempty string")
    key = factor_id.strip()
    if key in CANONICAL_SINGLE_FACTORS:
        return CANONICAL_SINGLE_FACTORS[key], False
    alias = FACTOR_ALIASES.get(key)
    if alias is not None:
        return CANONICAL_SINGLE_FACTORS[alias.canonical_id], alias.polarity_inverted
    valid = sorted((*CANONICAL_SINGLE_FACTORS.keys(), *FACTOR_ALIASES.keys()))
    raise ValueError(
        f"unknown single-factor ID {factor_id!r}; expected canonical corpus factor in {valid}"
    )


def validate_single_factor_isolation(
    factor_id: str,
    changed_parameters: Mapping[str, tuple[str, str]] | Sequence[tuple[str, str, str]],
) -> tuple[CanonicalFactorSpec, bool, tuple[tuple[str, str, str], ...]]:
    """Verify F vs F-i mutates ONLY parameters permitted for a single registered factor.

    Rejects empty diffs, unknown factor IDs, and drift in fixed invariants (tile shape,
    precision, topology, SKU, workload) which must be recorded as combined experiments.
    """
    spec, inverted = resolve_canonical_factor(factor_id)
    rows: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    if isinstance(changed_parameters, Mapping):
        for key, pair in sorted(changed_parameters.items()):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(f"changed_parameters[{key!r}] must be a (baseline, candidate) pair")
            rows.append((str(key), str(pair[0]), str(pair[1])))
    else:
        for entry in changed_parameters:
            if not isinstance(entry, tuple) or len(entry) != 3:
                raise ValueError("changed_parameters rows must be (param, baseline, candidate) triples")
            rows.append((str(entry[0]), str(entry[1]), str(entry[2])))

    normalized: list[tuple[str, str, str]] = []
    for param, before, after in sorted(rows, key=lambda item: item[0]):
        _require_nonempty(param, "changed_parameter.name")
        if param in seen:
            raise ValueError(f"duplicate changed parameter: {param!r}")
        seen.add(param)
        if before == after:
            raise ValueError(f"changed parameter {param!r} has identical baseline and candidate value {before!r}")
        normalized.append((param, before, after))

    if not normalized:
        raise ValueError(
            f"single-factor contrast for {spec.factor_id!r} requires at least one differing parameter"
        )

    allowed_primary = frozenset(spec.allowed_parameters)
    allowed_all = allowed_primary | frozenset(spec.required_derived_changes)
    drift_violations = sorted(p for p, _, _ in normalized if p in _FORBIDDEN_SINGLE_FACTOR_DRIFT_KEYS)
    if drift_violations:
        raise ValueError(
            f"single-factor isolation violated for {spec.factor_id!r}: fixed invariant(s) changed "
            f"{drift_violations}; record as a combined multi-factor experiment instead"
        )
    disallowed = sorted(p for p, _, _ in normalized if p not in allowed_all)
    if disallowed:
        raise ValueError(
            f"single-factor isolation violated for {spec.factor_id!r}: unrelated parameter(s) changed "
            f"{disallowed} outside allowed set {sorted(allowed_all)}"
        )
    if not any(p in allowed_primary for p, _, _ in normalized):
        raise ValueError(
            f"single-factor contrast for {spec.factor_id!r} must toggle at least one primary "
            f"factor parameter in {sorted(allowed_primary)}"
        )
    return spec, inverted, tuple(normalized)


@dataclass(frozen=True, slots=True)
class SpecializedSourceEntry:
    """One actual compiled source file or generated specialization header participating in a build."""

    logical_path: str
    role: str
    content_sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        norm_path = _normalize_logical_posix_path(self.logical_path)
        if norm_path != self.logical_path:
            raise ValueError(
                f"SpecializedSourceEntry.logical_path must be normalized relative POSIX path, "
                f"got {self.logical_path!r} (expected {norm_path!r})"
            )
        if self.role not in VALID_SPECIALIZED_SOURCE_ROLES:
            raise ValueError(
                f"unsupported SpecializedSourceEntry.role {self.role!r}; "
                f"expected one of {sorted(VALID_SPECIALIZED_SOURCE_ROLES)}"
            )
        norm_sha = _require_hex64(self.content_sha256, "SpecializedSourceEntry.content_sha256")
        if norm_sha != self.content_sha256:
            raise ValueError("SpecializedSourceEntry.content_sha256 must be lowercase 64-hex without prefix")
        if type(self.size_bytes) is not int or self.size_bytes <= 0:
            raise ValueError(f"SpecializedSourceEntry.size_bytes must be positive int, got {self.size_bytes!r}")


@dataclass(frozen=True, slots=True)
class CompileInputsSpec:
    """Canonical non-tag compile inputs participating in a JIT or Direct-ELF build."""

    sku: str
    abi_sha256: str
    defines: tuple[tuple[str, str], ...] = ()
    flags: tuple[str, ...] = ()
    entries: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty(self.sku, "CompileInputsSpec.sku")
        norm_abi = _require_hex64(self.abi_sha256, "CompileInputsSpec.abi_sha256")
        if norm_abi != self.abi_sha256:
            raise ValueError("CompileInputsSpec.abi_sha256 must be lowercase 64-hex")
        seen_defines: set[str] = set()
        for pair in self.defines:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("CompileInputsSpec.defines entries must be (name, value) tuples")
            k, v = pair
            _require_nonempty(k, "define.name")
            if type(v) is not str or "\x00" in v:
                raise ValueError(f"invalid define value for {k!r}")
            if k in seen_defines:
                raise ValueError(f"duplicate define key {k!r}")
            seen_defines.add(k)
        if tuple(sorted(self.defines)) != self.defines:
            raise ValueError("CompileInputsSpec.defines must be sorted uniquely by key")
        for flag in self.flags:
            _require_nonempty(flag, "compile flag")
        for entry in self.entries:
            _require_nonempty(entry, "entry")
        if len(set(self.entries)) != len(self.entries):
            raise ValueError("CompileInputsSpec.entries must be unique")

    def digest(self) -> str:
        payload = {
            "schema": "mindie-compile-inputs/1",
            "sku": self.sku,
            "abi_sha256": self.abi_sha256,
            "defines": [[k, v] for k, v in self.defines],
            "flags": list(self.flags),
            "entries": list(self.entries),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def recompute_effective_source_digest(
    base_repo_source_sha256: str,
    compile_inputs_sha256: str,
    entries: Sequence[SpecializedSourceEntry],
) -> str:
    """Recompute deterministic 64-hex effective source digest strictly from compiled bytes & compile inputs.

    Descriptive metadata (`logical_path`, `role`, `generator_id`, `template_version`, config tags)
    are intentionally excluded so renaming paths or mutating labels on identical compiled bytes
    can NEVER forge a distinct `effective_source_digest`.
    """
    base_sha = _require_hex64(base_repo_source_sha256, "base_repo_source_sha256")
    inputs_sha = _require_hex64(compile_inputs_sha256, "compile_inputs_sha256")
    if not entries:
        raise ValueError("SpecializedSourceSet requires at least one compiled source/header entry")
    if len({item.logical_path for item in entries}) != len(entries):
        raise ValueError("SpecializedSourceSet contains duplicate logical_path entries")
    semantic_contents = sorted({(item.content_sha256, item.size_bytes) for item in entries})
    canonical = {
        "schema": SPECIALIZED_SOURCE_SET_SCHEMA,
        "base_repo_source_sha256": base_sha,
        "compile_inputs_sha256": inputs_sha,
        "compiled_contents": [
            {
                "content_sha256": content_sha,
                "size_bytes": size_bytes,
            }
            for content_sha, size_bytes in semantic_contents
        ],
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class SpecializedSourceSet:
    """Recomputable compiled source + generated specialization header set for same-source JIT tuning."""

    base_repo_source_sha256: str
    generator_id: str
    template_version: str
    compile_inputs_sha256: str
    entries: tuple[SpecializedSourceEntry, ...]
    effective_source_digest: str

    def __post_init__(self) -> None:
        base_sha = _require_hex64(self.base_repo_source_sha256, "base_repo_source_sha256")
        if base_sha != self.base_repo_source_sha256:
            raise ValueError("base_repo_source_sha256 must be lowercase 64-hex without prefix")
        _require_nonempty(self.generator_id, "generator_id")
        _require_nonempty(self.template_version, "template_version")
        inputs_sha = _require_hex64(self.compile_inputs_sha256, "compile_inputs_sha256")
        if inputs_sha != self.compile_inputs_sha256:
            raise ValueError("compile_inputs_sha256 must be lowercase 64-hex without prefix")
        if not self.entries:
            raise ValueError("SpecializedSourceSet.entries must be non-empty")
        if any(not isinstance(item, SpecializedSourceEntry) for item in self.entries):
            raise ValueError("SpecializedSourceSet.entries must contain SpecializedSourceEntry instances")
        paths = [item.logical_path for item in self.entries]
        if len(set(paths)) != len(paths) or paths != sorted(paths):
            raise ValueError("SpecializedSourceSet.entries must be sorted with unique logical_path")
        expected = recompute_effective_source_digest(
            self.base_repo_source_sha256,
            self.compile_inputs_sha256,
            self.entries,
        )
        actual = _require_hex64(self.effective_source_digest, "effective_source_digest")
        if actual != self.effective_source_digest or actual != expected:
            raise ValueError(
                f"forged or stale effective_source_digest {self.effective_source_digest!r}; "
                f"recomputed {expected!r}"
            )

    @classmethod
    def from_entries(
        cls,
        *,
        base_repo_source_sha256: str,
        generator_id: str,
        template_version: str,
        compile_inputs_sha256: str,
        entries: Sequence[SpecializedSourceEntry],
    ) -> SpecializedSourceSet:
        base_sha = _require_hex64(base_repo_source_sha256, "base_repo_source_sha256")
        inputs_sha = _require_hex64(compile_inputs_sha256, "compile_inputs_sha256")
        ordered = tuple(sorted(entries, key=lambda item: item.logical_path))
        digest = recompute_effective_source_digest(base_sha, inputs_sha, ordered)
        return cls(
            base_repo_source_sha256=base_sha,
            generator_id=generator_id,
            template_version=template_version,
            compile_inputs_sha256=inputs_sha,
            entries=ordered,
            effective_source_digest=digest,
        )

    @property
    def prefixed_effective_digest(self) -> str:
        return f"sha256:{self.effective_source_digest}"

    @property
    def prefixed_base_repo_digest(self) -> str:
        return f"sha256:{self.base_repo_source_sha256}"

    def compiled_content_key(self) -> tuple[str, tuple[tuple[str, int], ...]]:
        """Return pure compiled bytes + compile-inputs key independent of descriptive logical_path/role/tags."""
        return (
            self.compile_inputs_sha256,
            tuple(sorted({(item.content_sha256, item.size_bytes) for item in self.entries})),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": SPECIALIZED_SOURCE_SET_SCHEMA,
            "base_repo_source_sha256": self.base_repo_source_sha256,
            "generator_id": self.generator_id,
            "template_version": self.template_version,
            "compile_inputs_sha256": self.compile_inputs_sha256,
            "entries": [
                {
                    "logical_path": item.logical_path,
                    "role": item.role,
                    "content_sha256": item.content_sha256,
                    "size_bytes": item.size_bytes,
                }
                for item in self.entries
            ],
            "effective_source_digest": self.effective_source_digest,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> SpecializedSourceSet:
        if not isinstance(raw, Mapping):
            raise ValueError("specialized_source_set must be a JSON object")
        allowed = {
            "schema",
            "base_repo_source_sha256",
            "generator_id",
            "template_version",
            "compile_inputs_sha256",
            "entries",
            "effective_source_digest",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"unexpected specialized_source_set field(s): {unknown}")
        if "schema" in raw and raw["schema"] != SPECIALIZED_SOURCE_SET_SCHEMA:
            raise ValueError(
                f"unsupported specialized_source_set schema {raw['schema']!r}; "
                f"expected {SPECIALIZED_SOURCE_SET_SCHEMA!r}"
            )
        raw_entries = raw.get("entries")
        if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes)) or not raw_entries:
            raise ValueError("specialized_source_set.entries must be a nonempty list")
        parsed_entries: list[SpecializedSourceEntry] = []
        for item in raw_entries:
            if not isinstance(item, Mapping):
                raise ValueError("each specialized_source_set entry must be an object")
            lp = item.get("logical_path")
            role = item.get("role")
            sha = item.get("content_sha256")
            sz = item.get("size_bytes")
            if type(lp) is not str or type(role) is not str or type(sha) is not str or type(sz) is not int:
                raise ValueError("specialized_source_set entry missing required typed fields")
            parsed_entries.append(SpecializedSourceEntry(lp, role, sha, sz))
        base_sha = raw.get("base_repo_source_sha256")
        gen_id = raw.get("generator_id")
        tpl_ver = raw.get("template_version")
        inputs_sha = raw.get("compile_inputs_sha256")
        eff_sha = raw.get("effective_source_digest")
        if (
            type(base_sha) is not str
            or type(gen_id) is not str
            or type(tpl_ver) is not str
            or type(inputs_sha) is not str
            or type(eff_sha) is not str
        ):
            raise ValueError("specialized_source_set missing required string fields")
        return cls(
            base_repo_source_sha256=base_sha.removeprefix("sha256:").lower(),
            generator_id=gen_id,
            template_version=tpl_ver,
            compile_inputs_sha256=inputs_sha.removeprefix("sha256:").lower(),
            entries=tuple(parsed_entries),
            effective_source_digest=eff_sha.removeprefix("sha256:").lower(),
        )


def _normalize_optional_digest(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().removeprefix("sha256:").lower()
    return cleaned if cleaned else None


def verify_specialized_source_distinctness(
    baseline: SpecializedSourceSet | None,
    candidate: SpecializedSourceSet | None,
    *,
    baseline_source_digest: str | None = None,
    candidate_source_digest: str | None = None,
) -> tuple[bool, str | None]:
    """Verify two SpecializedSourceSets genuinely differ in compiled content or compile inputs.

    When only one side supplies a ``SpecializedSourceSet``, fails closed if the other arm's
    plain repo digest matches ``base_repo_source_sha256`` so same-repo arms must both
    declare a ``SpecializedSourceSet`` for apples-to-apples ``compiled_content_key()`` comparison.
    """
    if baseline is None and candidate is None:
        return True, None
    if baseline is not None and candidate is not None:
        if baseline.effective_source_digest == candidate.effective_source_digest:
            return False, "specialized_source_set_identical_to_baseline"
        if baseline.compiled_content_key() == candidate.compiled_content_key():
            return False, "forged_specialized_source_tag_only_mutation"
        return True, None
    active = candidate if candidate is not None else baseline
    assert active is not None
    if not any(entry.role in ("generated_header", "primary_source", "template_source") for entry in active.entries):
        return False, "specialized_source_set_missing_compiled_source_entry"
    other_digest = _normalize_optional_digest(
        baseline_source_digest if candidate is not None else candidate_source_digest
    )
    if other_digest is not None and other_digest == active.base_repo_source_sha256:
        return False, "asymmetric_specialized_source_set_on_same_repo"
    return True, None


@dataclass(frozen=True, slots=True)
class HostGapProvenance:
    """Measured trace-timestamp provenance proving host-gap values are NOT hand-filled."""

    source: Literal["measured_trace_timestamps"]
    baseline_trace_sha256: str
    candidate_trace_sha256: str
    baseline_span_us: float
    baseline_kernel_union_us: float
    candidate_span_us: float
    candidate_kernel_union_us: float
    baseline_first_start_us: float | None = None
    baseline_last_end_us: float | None = None
    candidate_first_start_us: float | None = None
    candidate_last_end_us: float | None = None
    baseline_trace_path: str | None = None
    candidate_trace_path: str | None = None

    def __post_init__(self) -> None:
        if self.source != "measured_trace_timestamps":
            raise ValueError(
                f"hand_filled_host_gap_rejected: unsupported host_gap provenance source {self.source!r}; "
                "must be 'measured_trace_timestamps'"
            )
        b_sha = _require_hex64(self.baseline_trace_sha256, "baseline_trace_sha256")
        c_sha = _require_hex64(self.candidate_trace_sha256, "candidate_trace_sha256")
        if b_sha == c_sha:
            raise ValueError(
                "hand_filled_host_gap_rejected: baseline_trace_sha256 and candidate_trace_sha256 must differ"
            )
        b_span = _require_finite(self.baseline_span_us, "baseline_span_us", positive=True)
        b_union = _require_finite(self.baseline_kernel_union_us, "baseline_kernel_union_us", positive=True)
        c_span = _require_finite(self.candidate_span_us, "candidate_span_us", positive=True)
        c_union = _require_finite(self.candidate_kernel_union_us, "candidate_kernel_union_us", positive=True)
        tol = 1e-6
        if b_union > b_span + tol or c_union > c_span + tol:
            raise ValueError("host_gap provenance kernel_union_us cannot exceed span_us")
        for label, lo, hi, span_val in (
            ("baseline", self.baseline_first_start_us, self.baseline_last_end_us, b_span),
            ("candidate", self.candidate_first_start_us, self.candidate_last_end_us, c_span),
        ):
            if (lo is None) != (hi is None):
                raise ValueError(f"{label} first_start_us and last_end_us must be supplied together")
            if lo is not None and hi is not None:
                lo_f = _require_finite(lo, f"{label}_first_start_us", nonnegative=True)
                hi_f = _require_finite(hi, f"{label}_last_end_us", positive=True)
                if hi_f <= lo_f:
                    raise ValueError(f"{label}_last_end_us must exceed {label}_first_start_us")
                if hi_f - lo_f + 1e-4 < span_val:
                    raise ValueError(
                        f"{label}_span_us ({span_val}) exceeds measured timestamp interval ({hi_f - lo_f})"
                    )
        if self.baseline_trace_path is not None:
            _require_nonempty(self.baseline_trace_path, "baseline_trace_path")
        if self.candidate_trace_path is not None:
            _require_nonempty(self.candidate_trace_path, "candidate_trace_path")

    @property
    def baseline_host_gap_us(self) -> float:
        return max(0.0, self.baseline_span_us - self.baseline_kernel_union_us)

    @property
    def candidate_host_gap_us(self) -> float:
        return max(0.0, self.candidate_span_us - self.candidate_kernel_union_us)

    def matches_gaps(self, baseline_gap_us: float, candidate_gap_us: float, *, tol: float = 1e-4) -> bool:
        return (
            abs(self.baseline_host_gap_us - baseline_gap_us) <= tol
            and abs(self.candidate_host_gap_us - candidate_gap_us) <= tol
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": HOST_GAP_PROVENANCE_SCHEMA,
            "source": self.source,
            "baseline_trace_sha256": self.baseline_trace_sha256,
            "candidate_trace_sha256": self.candidate_trace_sha256,
            "baseline_span_us": self.baseline_span_us,
            "baseline_kernel_union_us": self.baseline_kernel_union_us,
            "candidate_span_us": self.candidate_span_us,
            "candidate_kernel_union_us": self.candidate_kernel_union_us,
            "baseline_first_start_us": self.baseline_first_start_us,
            "baseline_last_end_us": self.baseline_last_end_us,
            "candidate_first_start_us": self.candidate_first_start_us,
            "candidate_last_end_us": self.candidate_last_end_us,
            "baseline_trace_path": self.baseline_trace_path,
            "candidate_trace_path": self.candidate_trace_path,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> HostGapProvenance:
        if not isinstance(raw, Mapping):
            raise ValueError("hand_filled_host_gap_rejected: host_gap_provenance must be a JSON object")
        if raw.get("manual_override") is True or raw.get("synthesized") is True or raw.get("hand_filled") is True:
            raise ValueError("hand_filled_host_gap_rejected: manual/synthesized host-gap override is forbidden")
        if "schema" in raw and raw["schema"] != HOST_GAP_PROVENANCE_SCHEMA:
            raise ValueError(f"unsupported host_gap_provenance schema: {raw['schema']!r}")
        src = raw.get("source")
        if src != "measured_trace_timestamps":
            raise ValueError(
                f"hand_filled_host_gap_rejected: host_gap_provenance.source must be "
                f"'measured_trace_timestamps', got {src!r}"
            )
        b_sha = raw.get("baseline_trace_sha256")
        c_sha = raw.get("candidate_trace_sha256")
        if type(b_sha) is not str or type(c_sha) is not str:
            raise ValueError("host_gap_provenance requires baseline_trace_sha256 and candidate_trace_sha256")
        b_span = raw.get("baseline_span_us")
        b_union = raw.get("baseline_kernel_union_us")
        c_span = raw.get("candidate_span_us")
        c_union = raw.get("candidate_kernel_union_us")
        if (
            isinstance(b_span, bool)
            or not isinstance(b_span, (int, float))
            or isinstance(b_union, bool)
            or not isinstance(b_union, (int, float))
            or isinstance(c_span, bool)
            or not isinstance(c_span, (int, float))
            or isinstance(c_union, bool)
            or not isinstance(c_union, (int, float))
        ):
            raise ValueError("host_gap_provenance requires numeric span_us and kernel_union_us fields")
        opt_fields: dict[str, float | None] = {}
        for key in (
            "baseline_first_start_us",
            "baseline_last_end_us",
            "candidate_first_start_us",
            "candidate_last_end_us",
        ):
            val = raw.get(key)
            if val is None:
                opt_fields[key] = None
            elif isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"host_gap_provenance.{key} must be numeric or null")
            else:
                opt_fields[key] = float(val)
        b_path_raw = raw.get("baseline_trace_path")
        c_path_raw = raw.get("candidate_trace_path")
        if b_path_raw is not None and type(b_path_raw) is not str:
            raise ValueError("host_gap_provenance.baseline_trace_path must be string or null")
        if c_path_raw is not None and type(c_path_raw) is not str:
            raise ValueError("host_gap_provenance.candidate_trace_path must be string or null")
        return cls(
            source="measured_trace_timestamps",
            baseline_trace_sha256=b_sha.removeprefix("sha256:").lower(),
            candidate_trace_sha256=c_sha.removeprefix("sha256:").lower(),
            baseline_span_us=float(b_span),
            baseline_kernel_union_us=float(b_union),
            candidate_span_us=float(c_span),
            candidate_kernel_union_us=float(c_union),
            baseline_first_start_us=opt_fields["baseline_first_start_us"],
            baseline_last_end_us=opt_fields["baseline_last_end_us"],
            candidate_first_start_us=opt_fields["candidate_first_start_us"],
            candidate_last_end_us=opt_fields["candidate_last_end_us"],
            baseline_trace_path=b_path_raw,
            candidate_trace_path=c_path_raw,
        )


@dataclass(frozen=True, slots=True)
class StepWorkloadSignature:
    """Complete 8-dimension step-level workload signature for strict AB/BA serving alignment."""

    step_id: str
    rank: int
    role: WorkloadRole
    ctx_lengths: tuple[int, ...]
    effective_rows: int
    concurrency: int
    graph_bucket: int | None
    quant_recipe: str
    kv_layout: str
    kv_usage_blocks: int
    mtp_accepted_tokens: int = 0
    padded_rows: int | None = None
    routing_digest: str | None = None
    fallback_allowed: bool = False
    fallback_occurred: bool = False

    def __post_init__(self) -> None:
        _require_nonempty(self.step_id, "StepWorkloadSignature.step_id")
        if type(self.rank) is not int or self.rank < 0:
            raise ValueError(f"StepWorkloadSignature.rank must be non-negative int, got {self.rank!r}")
        if self.role not in VALID_WORKLOAD_ROLES:
            raise ValueError(
                f"StepWorkloadSignature.role must be one of {sorted(VALID_WORKLOAD_ROLES)}, got {self.role!r}"
            )
        if not self.ctx_lengths or any(type(v) is not int or v < 0 for v in self.ctx_lengths):
            raise ValueError("StepWorkloadSignature.ctx_lengths must be a nonempty tuple of non-negative ints")
        if tuple(sorted(self.ctx_lengths)) != self.ctx_lengths:
            raise ValueError("StepWorkloadSignature.ctx_lengths must be sorted ascending")
        if type(self.effective_rows) is not int or self.effective_rows <= 0:
            raise ValueError("StepWorkloadSignature.effective_rows must be a positive int")
        if type(self.concurrency) is not int or self.concurrency <= 0:
            raise ValueError("StepWorkloadSignature.concurrency must be a positive int")
        if self.graph_bucket is not None and (type(self.graph_bucket) is not int or self.graph_bucket <= 0):
            raise ValueError("StepWorkloadSignature.graph_bucket must be a positive int or None")
        _require_nonempty(self.quant_recipe, "StepWorkloadSignature.quant_recipe")
        _require_nonempty(self.kv_layout, "StepWorkloadSignature.kv_layout")
        if type(self.kv_usage_blocks) is not int or self.kv_usage_blocks < 0:
            raise ValueError("StepWorkloadSignature.kv_usage_blocks must be a non-negative int")
        if type(self.mtp_accepted_tokens) is not int or self.mtp_accepted_tokens < 0:
            raise ValueError("StepWorkloadSignature.mtp_accepted_tokens must be a non-negative int")
        if self.padded_rows is not None and (
            type(self.padded_rows) is not int or self.padded_rows < self.effective_rows
        ):
            raise ValueError("StepWorkloadSignature.padded_rows must be int >= effective_rows")
        if self.routing_digest is not None:
            _require_hex64(self.routing_digest, "StepWorkloadSignature.routing_digest")
        if type(self.fallback_allowed) is not bool or type(self.fallback_occurred) is not bool:
            raise ValueError("fallback_allowed and fallback_occurred must be booleans")

    @property
    def alignment_tuple(
        self,
    ) -> tuple[
        str,
        tuple[int, ...],
        int,
        int,
        int | None,
        str,
        str,
        int,
        int,
        int | None,
        str | None,
    ]:
        return (
            self.role,
            self.ctx_lengths,
            self.effective_rows,
            self.concurrency,
            self.graph_bucket,
            self.quant_recipe.strip().lower(),
            self.kv_layout.strip().lower(),
            self.kv_usage_blocks,
            self.mtp_accepted_tokens,
            self.padded_rows,
            self.routing_digest,
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> StepWorkloadSignature:
        if not isinstance(raw, Mapping):
            raise ValueError("step workload signature must be a JSON object")
        raw_ctx = raw.get("ctx_lengths")
        ctx_tuple: tuple[int, ...]
        if type(raw_ctx) is int:
            ctx_tuple = (raw_ctx,)
        elif isinstance(raw_ctx, (list, tuple)):
            if any(type(v) is not int for v in raw_ctx):
                raise ValueError("ctx_lengths entries must be integers")
            ctx_tuple = tuple(sorted(int(v) for v in raw_ctx))
        else:
            raise ValueError("step workload signature requires integer sequence ctx_lengths")
        raw_role = raw.get("role")
        role: WorkloadRole
        if raw_role == "prefill":
            role = "prefill"
        elif raw_role == "decode":
            role = "decode"
        elif raw_role == "mixed":
            role = "mixed"
        else:
            raise ValueError(f"step workload signature role must be prefill/decode/mixed, got {raw_role!r}")
        step_id = raw.get("step_id")
        raw_rank = raw.get("rank")
        rank = 0 if raw_rank is None else raw_rank
        eff_rows = raw.get("effective_rows")
        conc = raw.get("concurrency")
        bucket = raw.get("graph_bucket")
        quant = raw.get("quant_recipe")
        kv_layout = raw.get("kv_layout")
        kv_usage = raw.get("kv_usage_blocks")
        raw_mtp = raw.get("mtp_accepted_tokens")
        mtp = 0 if raw_mtp is None else raw_mtp
        padded = raw.get("padded_rows")
        routing = raw.get("routing_digest")
        raw_fb_allowed = raw.get("fallback_allowed")
        fb_allowed = False if raw_fb_allowed is None else raw_fb_allowed
        raw_fb_occ = raw.get("fallback_occurred")
        fb_occ = False if raw_fb_occ is None else raw_fb_occ
        if (
            type(step_id) is not str
            or type(rank) is not int
            or type(eff_rows) is not int
            or type(conc) is not int
            or type(quant) is not str
            or type(kv_layout) is not str
            or type(kv_usage) is not int
            or type(mtp) is not int
            or type(fb_allowed) is not bool
            or type(fb_occ) is not bool
        ):
            raise ValueError("step workload signature missing or invalid typed required field(s)")
        if bucket is not None and type(bucket) is not int:
            raise ValueError("graph_bucket must be int or null")
        if padded is not None and type(padded) is not int:
            raise ValueError("padded_rows must be int or null")
        if routing is not None and type(routing) is not str:
            raise ValueError("routing_digest must be string or null")
        return cls(
            step_id=step_id,
            rank=rank,
            role=role,
            ctx_lengths=ctx_tuple,
            effective_rows=eff_rows,
            concurrency=conc,
            graph_bucket=bucket,
            quant_recipe=quant,
            kv_layout=kv_layout,
            kv_usage_blocks=kv_usage,
            mtp_accepted_tokens=mtp,
            padded_rows=padded,
            routing_digest=routing,
            fallback_allowed=fb_allowed,
            fallback_occurred=fb_occ,
        )


@dataclass(frozen=True, slots=True)
class StepWorkloadAlignmentResult:
    """Result of strict multi-rank 8-dimension step workload alignment verification."""

    aligned: bool
    expected_ranks: tuple[int, ...]
    baseline_ranks: tuple[int, ...]
    candidate_ranks: tuple[int, ...]
    missing_ranks: tuple[int, ...]
    per_rank_step_counts: tuple[tuple[int, int, int], ...]
    mismatches: tuple[str, ...]


def verify_step_workload_alignment(
    baseline_steps: Sequence[StepWorkloadSignature],
    candidate_steps: Sequence[StepWorkloadSignature],
    *,
    expected_ranks: Sequence[int] | None = None,
) -> StepWorkloadAlignmentResult:
    """Strictly align baseline vs candidate step workloads across every expected rank and all 8 dimensions."""
    mismatches: list[str] = []
    if not baseline_steps:
        mismatches.append("missing_baseline_steps")
    if not candidate_steps:
        mismatches.append("missing_candidate_steps")

    base_by_rank: dict[int, list[StepWorkloadSignature]] = {}
    cand_by_rank: dict[int, list[StepWorkloadSignature]] = {}
    for row in baseline_steps:
        base_by_rank.setdefault(row.rank, []).append(row)
    for row in candidate_steps:
        cand_by_rank.setdefault(row.rank, []).append(row)

    base_ranks = tuple(sorted(base_by_rank))
    cand_ranks = tuple(sorted(cand_by_rank))
    if expected_ranks is not None:
        if not expected_ranks or any(type(r) is not int or r < 0 for r in expected_ranks):
            raise ValueError("expected_ranks must be a nonempty sequence of non-negative integers")
        req_ranks = tuple(sorted(set(expected_ranks)))
    else:
        req_ranks = tuple(sorted(set(base_ranks) | set(cand_ranks)))

    missing_base = [r for r in req_ranks if r not in base_by_rank]
    missing_cand = [r for r in req_ranks if r not in cand_by_rank]
    missing_all = tuple(sorted(set(missing_base) | set(missing_cand)))
    if missing_base:
        mismatches.append(f"missing_rank_in_baseline:{missing_base}")
    if missing_cand:
        mismatches.append(f"missing_rank_in_candidate:{missing_cand}")

    dim_names = (
        "role",
        "ctx_lengths",
        "effective_rows",
        "concurrency",
        "graph_bucket",
        "quant_recipe",
        "kv_layout",
        "kv_usage_blocks",
        "mtp_accepted_tokens",
        "padded_rows",
        "routing_digest",
    )
    per_rank_counts: list[tuple[int, int, int]] = []
    for rank in req_ranks:
        b_rows: list[StepWorkloadSignature] = base_by_rank.get(rank) or []
        c_rows: list[StepWorkloadSignature] = cand_by_rank.get(rank) or []
        per_rank_counts.append((rank, len(b_rows), len(c_rows)))
        if not b_rows or not c_rows:
            continue
        if len(b_rows) != len(c_rows):
            mismatches.append(f"rank{rank}:step_count_mismatch:{len(b_rows)}!={len(c_rows)}")
        for dim_idx, dim_name in enumerate(dim_names):
            b_dist = Counter(row.alignment_tuple[dim_idx] for row in b_rows)
            c_dist = Counter(row.alignment_tuple[dim_idx] for row in c_rows)
            if b_dist != c_dist:
                mismatches.append(
                    f"rank{rank}:workload_{dim_name}_mismatch:baseline={dict(b_dist)}!=candidate={dict(c_dist)}"
                )
        b_full = Counter(row.alignment_tuple for row in b_rows)
        c_full = Counter(row.alignment_tuple for row in c_rows)
        if b_full != c_full and not any(m.startswith(f"rank{rank}:workload_") for m in mismatches):
            mismatches.append(f"rank{rank}:joint_step_workload_multiset_mismatch")
        for row in c_rows:
            if row.fallback_occurred and not row.fallback_allowed:
                mismatches.append(f"rank{rank}:disallowed_fallback_in_step:{row.step_id}")

    return StepWorkloadAlignmentResult(
        aligned=not mismatches,
        expected_ranks=req_ranks,
        baseline_ranks=base_ranks,
        candidate_ranks=cand_ranks,
        missing_ranks=missing_all,
        per_rank_step_counts=tuple(per_rank_counts),
        mismatches=tuple(mismatches),
    )


@dataclass(frozen=True, slots=True)
class OpPipeCounterSnapshot:
    """Versioned, unit-qualified counter reading from `profiler op-pipe` for factor mechanism verification."""

    metric_name: str
    state: OpPipeMetricState
    value: float | None
    tool_version: str
    normalized_unit: str
    sampling_scope: str
    window_start_ns: int
    window_end_ns: int
    missing_reason: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.metric_name, "OpPipeCounterSnapshot.metric_name")
        if self.state not in VALID_OP_PIPE_STATES:
            raise ValueError(f"unsupported OpPipeCounterSnapshot.state: {self.state!r}")
        _require_nonempty(self.tool_version, "OpPipeCounterSnapshot.tool_version")
        _require_nonempty(self.normalized_unit, "OpPipeCounterSnapshot.normalized_unit")
        _require_nonempty(self.sampling_scope, "OpPipeCounterSnapshot.sampling_scope")
        if (
            type(self.window_start_ns) is not int
            or type(self.window_end_ns) is not int
            or self.window_start_ns < 0
            or self.window_end_ns <= self.window_start_ns
        ):
            raise ValueError("OpPipeCounterSnapshot requires 0 <= window_start_ns < window_end_ns")
        if self.state in ("unobserved", "not_applicable"):
            if self.value is not None:
                raise ValueError("unobserved/not_applicable counter must have value=None")
            _require_nonempty(self.missing_reason or "", "missing_reason")
        elif self.state == "measured_zero":
            if _require_finite(self.value if self.value is not None else math.nan, "value") != 0.0:
                raise ValueError("measured_zero counter must have value == 0")
        else:
            if _require_finite(self.value if self.value is not None else math.nan, "value") == 0.0:
                raise ValueError("zero counter must use state='measured_zero'")


@dataclass(frozen=True, slots=True)
class OpPipeEvidenceRef:
    """Reference to one side (`F-i` or `F`) of `profiler op-pipe` counter evidence."""

    report_sha256: str
    report_path: str
    tool_version: str
    sampling_scope: str
    window_start_ns: int
    window_end_ns: int
    counters: tuple[OpPipeCounterSnapshot, ...] = ()

    def __post_init__(self) -> None:
        norm = _require_hex64(self.report_sha256, "OpPipeEvidenceRef.report_sha256")
        if norm != self.report_sha256:
            raise ValueError("OpPipeEvidenceRef.report_sha256 must be lowercase 64-hex")
        _require_nonempty(self.report_path, "OpPipeEvidenceRef.report_path")
        _require_nonempty(self.tool_version, "OpPipeEvidenceRef.tool_version")
        _require_nonempty(self.sampling_scope, "OpPipeEvidenceRef.sampling_scope")
        if (
            type(self.window_start_ns) is not int
            or type(self.window_end_ns) is not int
            or self.window_start_ns < 0
            or self.window_end_ns <= self.window_start_ns
        ):
            raise ValueError("OpPipeEvidenceRef requires 0 <= window_start_ns < window_end_ns")


@dataclass(frozen=True, slots=True)
class CounterDelta:
    """Comparable counter delta between baseline F-i and candidate F."""

    metric_name: str
    expected_direction: CounterDirection
    baseline_value: float | None
    candidate_value: float | None
    delta: float | None
    normalized_unit: str
    direction_matched: bool | None
    note: str = ""


@dataclass(frozen=True, slots=True)
class FactorialInteraction2x2:
    """2x2 factorial interaction report T11 - T10 - T01 + T00 for coupled factor checks."""

    factor_a: CanonicalFactorId
    factor_b: CanonicalFactorId
    t00_us: float
    t01_us: float
    t10_us: float
    t11_us: float
    interaction_us: float
    uncertainty_us: float
    synergistic: bool

    def __post_init__(self) -> None:
        if self.factor_a not in CANONICAL_FACTOR_IDS or self.factor_b not in CANONICAL_FACTOR_IDS:
            raise ValueError("FactorialInteraction2x2 requires canonical factor IDs")
        if self.factor_a == self.factor_b:
            raise ValueError("FactorialInteraction2x2 requires two distinct factors")
        t00 = _require_finite(self.t00_us, "t00_us", positive=True)
        t01 = _require_finite(self.t01_us, "t01_us", positive=True)
        t10 = _require_finite(self.t10_us, "t10_us", positive=True)
        t11 = _require_finite(self.t11_us, "t11_us", positive=True)
        inter = _require_finite(self.interaction_us, "interaction_us")
        _require_finite(self.uncertainty_us, "uncertainty_us", nonnegative=True)
        expected = t11 - t10 - t01 + t00
        if abs(inter - expected) > 1e-6:
            raise ValueError(f"interaction_us ({inter}) must equal t11 - t10 - t01 + t00 ({expected})")


@dataclass(frozen=True, slots=True)
class FactorContrast:
    """Immutable single-factor F vs F-i ablation contrast record stored in `exp-ledger.sqlite3`."""

    contrast_id: str
    campaign_id: str
    node_id: str | None
    factor_id: CanonicalFactorId
    requested_factor_id: str
    polarity_inverted: bool
    experiment_class: Literal["single_factor_contrast"]
    build_purpose: Literal["release"]
    baseline_exp_id: str
    candidate_exp_id: str
    changed_parameters: tuple[tuple[str, str, str], ...]
    fixed_conditions_digest: str
    baseline_median_us: float | None
    candidate_median_us: float | None
    timing_delta_us: float | None
    speedup_ratio: float | None
    ci_lower_ratio: float | None
    paired_rounds: int
    independent_block_count: int
    ablation_retained: bool
    mechanism_status: FactorMechanismVerdict
    counter_deltas: tuple[CounterDelta, ...] = ()
    baseline_op_pipe_ref: OpPipeEvidenceRef | None = None
    candidate_op_pipe_ref: OpPipeEvidenceRef | None = None
    problems: tuple[str, ...] = ()
    idempotency_key: str = ""
    bound_journal_rev: int = 0
    created_at_utc: str = ""
    schema: Literal["mindie-factor-contrast/1"] = FACTOR_CONTRAST_SCHEMA

    def __post_init__(self) -> None:
        _require_nonempty(self.contrast_id, "FactorContrast.contrast_id")
        _require_nonempty(self.campaign_id, "FactorContrast.campaign_id")
        if self.factor_id not in CANONICAL_FACTOR_IDS:
            raise ValueError(f"invalid canonical factor_id: {self.factor_id!r}")
        if self.experiment_class != "single_factor_contrast":
            raise ValueError(
                f"FactorContrast strictly requires experiment_class='single_factor_contrast', "
                f"got {self.experiment_class!r}"
            )
        if self.build_purpose != "release":
            raise ValueError(
                f"diagnostic build purpose {self.build_purpose!r} is strictly blocked from "
                "FactorContrast and promotion"
            )
        _require_nonempty(self.baseline_exp_id, "FactorContrast.baseline_exp_id")
        _require_nonempty(self.candidate_exp_id, "FactorContrast.candidate_exp_id")
        if self.baseline_exp_id == self.candidate_exp_id:
            raise ValueError("baseline_exp_id and candidate_exp_id must be distinct")
        _require_hex64(self.fixed_conditions_digest, "fixed_conditions_digest")
        if type(self.ablation_retained) is not bool:
            raise ValueError("ablation_retained must be a boolean")
        if type(self.bound_journal_rev) is not int or self.bound_journal_rev < 0:
            raise ValueError("bound_journal_rev must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class ServingMetricsSnapshot:
    """Client-observed serving metrics required for serving AB/BA acceptance."""

    ttft_p50_ms: float
    ttft_p95_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    throughput_tok_s: float
    error_rate: float
    peak_hbm_bytes: int
    task_quality_score: float

    def __post_init__(self) -> None:
        _require_finite(self.ttft_p50_ms, "ttft_p50_ms", positive=True)
        _require_finite(self.ttft_p95_ms, "ttft_p95_ms", positive=True)
        _require_finite(self.tpot_p50_ms, "tpot_p50_ms", positive=True)
        _require_finite(self.tpot_p95_ms, "tpot_p95_ms", positive=True)
        _require_finite(self.throughput_tok_s, "throughput_tok_s", positive=True)
        er = _require_finite(self.error_rate, "error_rate", nonnegative=True)
        if er > 1.0:
            raise ValueError(f"error_rate must lie in [0, 1], got {er!r}")
        if type(self.peak_hbm_bytes) is not int or self.peak_hbm_bytes <= 0:
            raise ValueError("peak_hbm_bytes must be a positive int")
        _require_finite(self.task_quality_score, "task_quality_score", nonnegative=True)


def compute_serving_comparison_digest(
    *,
    campaign_id: str,
    candidate_exp_id: str,
    baseline_exp_id: str,
    launch_command_sha256: str,
    workload_digest: str,
    overlay_sha256: str,
    evidence_rev: int,
) -> str:
    """Compute canonical 64-hex comparison identity binding serving acceptance to exact deployment & revision."""
    _require_nonempty(campaign_id, "campaign_id")
    _require_nonempty(candidate_exp_id, "candidate_exp_id")
    _require_nonempty(baseline_exp_id, "baseline_exp_id")
    if type(evidence_rev) is not int or evidence_rev < 0:
        raise ValueError(f"evidence_rev must be non-negative int, got {evidence_rev!r}")
    payload = {
        "schema": "mindie-serving-comparison-id/1",
        "campaign_id": campaign_id,
        "candidate_exp_id": candidate_exp_id,
        "baseline_exp_id": baseline_exp_id,
        "launch_command_sha256": _require_hex64(launch_command_sha256, "launch_command_sha256"),
        "workload_digest": _require_hex64(workload_digest, "workload_digest"),
        "overlay_sha256": _require_hex64(overlay_sha256, "overlay_sha256"),
        "evidence_rev": evidence_rev,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class ServingComparisonManifest:
    """Frozen pre-execution serving comparison manifest binding arms, runs, overlays, ranks, and artifacts."""

    comparison_id: str
    campaign_id: str
    baseline_exp_id: str
    candidate_exp_id: str
    baseline_run_id: str
    candidate_run_id: str
    launch_command_sha256: str
    baseline_overlay_sha256: str
    candidate_overlay_sha256: str
    weights_sha256: str
    state_format: str
    request_stream_sha256: str
    expected_ranks: tuple[int, ...]
    candidate_kernel_id: str
    baseline_expected_sha256: str
    candidate_expected_sha256: str
    rollback_run_id: str | None = None
    expected_arm_orders: tuple[Literal["AB", "BA"], ...] = ("AB", "BA")
    schema: Literal["mindie-serving-comparison-manifest/1"] = SERVING_COMPARISON_MANIFEST_SCHEMA

    def __post_init__(self) -> None:
        _require_nonempty(self.comparison_id, "ServingComparisonManifest.comparison_id")
        _require_nonempty(self.campaign_id, "ServingComparisonManifest.campaign_id")
        _require_nonempty(self.baseline_exp_id, "ServingComparisonManifest.baseline_exp_id")
        _require_nonempty(self.candidate_exp_id, "ServingComparisonManifest.candidate_exp_id")
        if self.baseline_exp_id == self.candidate_exp_id:
            raise ValueError("ServingComparisonManifest baseline_exp_id and candidate_exp_id must differ")
        _require_nonempty(self.baseline_run_id, "ServingComparisonManifest.baseline_run_id")
        _require_nonempty(self.candidate_run_id, "ServingComparisonManifest.candidate_run_id")
        if self.baseline_run_id.strip() == self.candidate_run_id.strip():
            raise ValueError("ServingComparisonManifest baseline_run_id and candidate_run_id must differ")
        if self.rollback_run_id is not None:
            rb_run = _require_nonempty(self.rollback_run_id, "ServingComparisonManifest.rollback_run_id").strip()
            if rb_run in (self.baseline_run_id.strip(), self.candidate_run_id.strip()):
                raise ValueError(
                    "ServingComparisonManifest rollback_run_id must differ from baseline_run_id and candidate_run_id"
                )
        norm_launch = _require_hex64(self.launch_command_sha256, "ServingComparisonManifest.launch_command_sha256")
        norm_base_ov = _require_hex64(self.baseline_overlay_sha256, "ServingComparisonManifest.baseline_overlay_sha256")
        norm_cand_ov = _require_hex64(
            self.candidate_overlay_sha256, "ServingComparisonManifest.candidate_overlay_sha256"
        )
        if norm_base_ov == norm_cand_ov:
            raise ValueError(
                "ServingComparisonManifest baseline_overlay_sha256 and candidate_overlay_sha256 must differ"
            )
        norm_weights = _require_hex64(self.weights_sha256, "ServingComparisonManifest.weights_sha256")
        _require_nonempty(self.state_format, "ServingComparisonManifest.state_format")
        norm_stream = _require_hex64(self.request_stream_sha256, "ServingComparisonManifest.request_stream_sha256")
        if (
            not self.expected_ranks
            or any(type(r) is not int or r < 0 for r in self.expected_ranks)
            or tuple(sorted(set(self.expected_ranks))) != self.expected_ranks
        ):
            raise ValueError(
                "ServingComparisonManifest.expected_ranks must be a nonempty sorted tuple of unique non-negative ints"
            )
        _require_nonempty(self.candidate_kernel_id, "ServingComparisonManifest.candidate_kernel_id")
        norm_base_sha = _require_hex64(
            self.baseline_expected_sha256, "ServingComparisonManifest.baseline_expected_sha256"
        )
        norm_cand_sha = _require_hex64(
            self.candidate_expected_sha256, "ServingComparisonManifest.candidate_expected_sha256"
        )
        if norm_base_sha == norm_cand_sha:
            raise ValueError(
                "ServingComparisonManifest baseline_expected_sha256 and candidate_expected_sha256 must differ"
            )
        if not self.expected_arm_orders or any(o not in ("AB", "BA") for o in self.expected_arm_orders):
            raise ValueError("ServingComparisonManifest.expected_arm_orders must contain only 'AB'/'BA'")
        ab_cnt = sum(1 for o in self.expected_arm_orders if o == "AB")
        ba_cnt = sum(1 for o in self.expected_arm_orders if o == "BA")
        if ab_cnt < 1 or ba_cnt < 1 or abs(ab_cnt - ba_cnt) > 1:
            raise ValueError(
                "ServingComparisonManifest.expected_arm_orders must include balanced AB and BA arms"
            )
        if self.schema != SERVING_COMPARISON_MANIFEST_SCHEMA:
            raise ValueError(
                f"unsupported ServingComparisonManifest schema {self.schema!r}; "
                f"expected {SERVING_COMPARISON_MANIFEST_SCHEMA!r}"
            )
        for raw_val, norm_val, name in (
            (self.launch_command_sha256, norm_launch, "launch_command_sha256"),
            (self.baseline_overlay_sha256, norm_base_ov, "baseline_overlay_sha256"),
            (self.candidate_overlay_sha256, norm_cand_ov, "candidate_overlay_sha256"),
            (self.weights_sha256, norm_weights, "weights_sha256"),
            (self.request_stream_sha256, norm_stream, "request_stream_sha256"),
            (self.baseline_expected_sha256, norm_base_sha, "baseline_expected_sha256"),
            (self.candidate_expected_sha256, norm_cand_sha, "candidate_expected_sha256"),
        ):
            if raw_val != norm_val:
                raise ValueError(f"ServingComparisonManifest.{name} must be lowercase 64-hex without prefix")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "comparison_id": self.comparison_id,
            "campaign_id": self.campaign_id,
            "baseline_exp_id": self.baseline_exp_id,
            "candidate_exp_id": self.candidate_exp_id,
            "baseline_run_id": self.baseline_run_id,
            "candidate_run_id": self.candidate_run_id,
            "rollback_run_id": self.rollback_run_id,
            "launch_command_sha256": self.launch_command_sha256,
            "baseline_overlay_sha256": self.baseline_overlay_sha256,
            "candidate_overlay_sha256": self.candidate_overlay_sha256,
            "weights_sha256": self.weights_sha256,
            "state_format": self.state_format,
            "request_stream_sha256": self.request_stream_sha256,
            "expected_ranks": list(self.expected_ranks),
            "expected_arm_orders": list(self.expected_arm_orders),
            "candidate_kernel_id": self.candidate_kernel_id,
            "baseline_expected_sha256": self.baseline_expected_sha256,
            "candidate_expected_sha256": self.candidate_expected_sha256,
        }

    def manifest_digest(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> ServingComparisonManifest:
        if not isinstance(raw, Mapping):
            raise ValueError("ServingComparisonManifest must be a JSON object")
        if "schema" in raw and raw["schema"] != SERVING_COMPARISON_MANIFEST_SCHEMA:
            raise ValueError(
                f"unsupported ServingComparisonManifest schema {raw['schema']!r}; "
                f"expected {SERVING_COMPARISON_MANIFEST_SCHEMA!r}"
            )
        raw_ranks = raw.get("expected_ranks")
        if not isinstance(raw_ranks, Sequence) or isinstance(raw_ranks, (str, bytes)) or not raw_ranks:
            raise ValueError("ServingComparisonManifest requires nonempty expected_ranks list")
        if any(type(r) is not int or r < 0 for r in raw_ranks):
            raise ValueError("ServingComparisonManifest.expected_ranks must contain non-negative ints")
        ranks_tuple = tuple(sorted(set(int(r) for r in raw_ranks)))
        raw_orders_obj = raw.get("expected_arm_orders")
        raw_orders: object = ("AB", "BA") if raw_orders_obj is None else raw_orders_obj
        if not isinstance(raw_orders, Sequence) or isinstance(raw_orders, (str, bytes)) or not raw_orders:
            raise ValueError("ServingComparisonManifest.expected_arm_orders must be a nonempty list")
        orders_list: list[Literal["AB", "BA"]] = []
        for item in raw_orders:
            if item == "AB":
                orders_list.append("AB")
            elif item == "BA":
                orders_list.append("BA")
            else:
                raise ValueError(f"invalid expected_arm_orders entry: {item!r}")

        def _req_s(key: str) -> str:
            val = raw.get(key)
            if type(val) is not str or not val.strip():
                raise ValueError(f"ServingComparisonManifest missing nonempty string {key!r}")
            return val.strip()

        rb_run_raw = raw.get("rollback_run_id")
        if rb_run_raw is not None and (type(rb_run_raw) is not str or not rb_run_raw.strip()):
            raise ValueError("ServingComparisonManifest.rollback_run_id must be nonempty string or null")
        return cls(
            comparison_id=_req_s("comparison_id"),
            campaign_id=_req_s("campaign_id"),
            baseline_exp_id=_req_s("baseline_exp_id"),
            candidate_exp_id=_req_s("candidate_exp_id"),
            baseline_run_id=_req_s("baseline_run_id"),
            candidate_run_id=_req_s("candidate_run_id"),
            rollback_run_id=rb_run_raw.strip() if isinstance(rb_run_raw, str) else None,
            launch_command_sha256=_require_hex64(_req_s("launch_command_sha256"), "launch_command_sha256"),
            baseline_overlay_sha256=_require_hex64(_req_s("baseline_overlay_sha256"), "baseline_overlay_sha256"),
            candidate_overlay_sha256=_require_hex64(_req_s("candidate_overlay_sha256"), "candidate_overlay_sha256"),
            weights_sha256=_require_hex64(_req_s("weights_sha256"), "weights_sha256"),
            state_format=_req_s("state_format"),
            request_stream_sha256=_require_hex64(_req_s("request_stream_sha256"), "request_stream_sha256"),
            expected_ranks=ranks_tuple,
            expected_arm_orders=tuple(orders_list),
            candidate_kernel_id=_req_s("candidate_kernel_id"),
            baseline_expected_sha256=_require_hex64(_req_s("baseline_expected_sha256"), "baseline_expected_sha256"),
            candidate_expected_sha256=_require_hex64(
                _req_s("candidate_expected_sha256"), "candidate_expected_sha256"
            ),
        )


@dataclass(frozen=True, slots=True)
class RollbackVerification:
    """Verified rollback re-test proving baseline A re-hit, candidate B stopped, and metric restored."""

    rollback_run_id: str
    rollback_receipt_path: str
    baseline_expected_sha256: str
    rollback_measured_loaded_sha256: str | None
    baseline_rehit_count: int
    candidate_dispatches_after_rollback: int
    overlay_files_restored: bool
    state_and_quality_restored: bool
    baseline_metric: float
    rollback_metric: float | None
    rollback_tolerance_pct: float
    rollback_verified: bool
    problems: tuple[str, ...] = ()
    rollback_receipt_sha256: str = ""
    baseline_overlay_sha256: str = ""
    rollback_trials_sha256: str = ""
    restored_overlay_manifest_sha256: str = ""
    rollback_hit_receipt_digests: tuple[tuple[int, str], ...] = ()
    rollback_metrics: ServingMetricsSnapshot | None = None
    comparison_id: str = ""

    def __post_init__(self) -> None:
        _require_nonempty(self.rollback_run_id, "rollback_run_id")
        _require_nonempty(self.rollback_receipt_path, "rollback_receipt_path")
        base_sha = _require_hex64(self.baseline_expected_sha256, "baseline_expected_sha256")
        meas_sha = (
            _require_hex64(self.rollback_measured_loaded_sha256, "rollback_measured_loaded_sha256")
            if self.rollback_measured_loaded_sha256 is not None
            else None
        )
        if self.rollback_receipt_sha256:
            _require_hex64(self.rollback_receipt_sha256, "rollback_receipt_sha256")
        if self.baseline_overlay_sha256:
            _require_hex64(self.baseline_overlay_sha256, "baseline_overlay_sha256")
        if self.rollback_trials_sha256:
            _require_hex64(self.rollback_trials_sha256, "rollback_trials_sha256")
        if self.restored_overlay_manifest_sha256:
            _require_hex64(self.restored_overlay_manifest_sha256, "restored_overlay_manifest_sha256")
        for r_idx, r_sha in self.rollback_hit_receipt_digests:
            if type(r_idx) is not int or r_idx < 0:
                raise ValueError("rollback_hit_receipt_digests ranks must be non-negative ints")
            _require_hex64(r_sha, f"rollback_hit_receipt_digests[rank={r_idx}]")
        if self.rollback_metrics is not None and not isinstance(self.rollback_metrics, ServingMetricsSnapshot):
            raise ValueError("rollback_metrics must be a ServingMetricsSnapshot or None")
        if type(self.baseline_rehit_count) is not int or self.baseline_rehit_count < 0:
            raise ValueError("baseline_rehit_count must be non-negative int")
        if (
            type(self.candidate_dispatches_after_rollback) is not int
            or self.candidate_dispatches_after_rollback < 0
        ):
            raise ValueError("candidate_dispatches_after_rollback must be non-negative int")
        if type(self.overlay_files_restored) is not bool or type(self.state_and_quality_restored) is not bool:
            raise ValueError("overlay_files_restored and state_and_quality_restored must be booleans")
        b_val = _require_finite(self.baseline_metric, "baseline_metric", positive=True)
        r_val = (
            _require_finite(self.rollback_metric, "rollback_metric", positive=True)
            if self.rollback_metric is not None
            else None
        )
        tol = _require_finite(self.rollback_tolerance_pct, "rollback_tolerance_pct", nonnegative=True)
        if tol > 1.0:
            raise ValueError("rollback_tolerance_pct must be a fraction in [0, 1]")
        if type(self.rollback_verified) is not bool:
            raise ValueError("rollback_verified must be a boolean")
        if self.rollback_verified and (
            not self.rollback_receipt_sha256
            or not self.baseline_overlay_sha256
            or not self.rollback_trials_sha256
            or not self.rollback_hit_receipt_digests
            or meas_sha != base_sha
            or self.baseline_rehit_count < 1
            or self.candidate_dispatches_after_rollback > 0
            or not self.overlay_files_restored
            or not self.state_and_quality_restored
            or r_val is None
            or abs(r_val - b_val) / b_val > tol + 1e-12
            or bool(self.problems)
        ):
            raise ValueError("rollback_verified=True contradicts rollback verification invariants")


@dataclass(frozen=True, slots=True)
class ServingAbRollbackRecord:
    """Mandatory serving AB/BA + rollback acceptance record stored in `exp-ledger.sqlite3`."""

    acceptance_id: str
    campaign_id: str
    node_id: str | None
    baseline_exp_id: str
    candidate_exp_id: str
    experiment_class: Literal["serving_ab_rollback"]
    build_purpose: Literal["release"]
    launch_command_sha256: str
    overlay_sha256: str
    weights_sha256: str
    state_format: str
    request_stream_sha256: str
    local_speedup_x: float | None
    baseline_metrics: ServingMetricsSnapshot
    candidate_metrics: ServingMetricsSnapshot
    net_wall_delta_us: float
    device_savings_us: float
    host_gap_delta_us: float
    host_gap_provenance_verified: bool
    workload_aligned: bool
    loaded_sha_attributed: bool
    expected_ranks: tuple[int, ...]
    observed_ranks: tuple[int, ...]
    missing_ranks: tuple[int, ...]
    serving_regressed: bool
    rollback: RollbackVerification | None
    verdict: ServingAcceptanceVerdict
    promotion_allowed: bool
    problems: tuple[str, ...] = ()
    idempotency_key: str = ""
    bound_journal_rev: int = 0
    created_at_utc: str = ""
    workload_digest: str = ""
    evidence_rev: int = 0
    comparison_digest: str = ""
    evidence_digests: tuple[tuple[str, str], ...] = ()
    comparison_id: str = ""
    comparison_manifest_digest: str = ""
    baseline_run_id: str = ""
    candidate_run_id: str = ""
    baseline_overlay_sha256: str = ""
    schema: Literal["mindie-serving-ab-rollback/1"] = SERVING_AB_ROLLBACK_SCHEMA

    def __post_init__(self) -> None:
        _require_nonempty(self.acceptance_id, "acceptance_id")
        _require_nonempty(self.campaign_id, "campaign_id")
        _require_nonempty(self.baseline_exp_id, "baseline_exp_id")
        _require_nonempty(self.candidate_exp_id, "candidate_exp_id")
        if self.experiment_class != "serving_ab_rollback":
            raise ValueError("ServingAbRollbackRecord requires experiment_class='serving_ab_rollback'")
        if self.build_purpose != "release":
            raise ValueError("ServingAbRollbackRecord requires build_purpose='release'")
        _require_hex64(self.launch_command_sha256, "launch_command_sha256")
        _require_hex64(self.overlay_sha256, "overlay_sha256")
        _require_hex64(self.weights_sha256, "weights_sha256")
        _require_nonempty(self.state_format, "state_format")
        _require_hex64(self.request_stream_sha256, "request_stream_sha256")
        if self.workload_digest:
            _require_hex64(self.workload_digest, "workload_digest")
        if type(self.evidence_rev) is not int or self.evidence_rev < 0:
            raise ValueError("evidence_rev must be a non-negative int")
        if self.comparison_digest:
            _require_hex64(self.comparison_digest, "comparison_digest")
        if self.comparison_manifest_digest:
            _require_hex64(self.comparison_manifest_digest, "comparison_manifest_digest")
        if self.baseline_overlay_sha256:
            _require_hex64(self.baseline_overlay_sha256, "baseline_overlay_sha256")
        if self.verdict not in VALID_SERVING_VERDICTS:
            raise ValueError(f"unsupported serving verdict: {self.verdict!r}")
        if self.promotion_allowed and (
            self.verdict != "accepted_for_serving"
            or self.serving_regressed
            or not self.host_gap_provenance_verified
            or not self.workload_aligned
            or not self.loaded_sha_attributed
            or bool(self.missing_ranks)
            or not self.workload_digest
            or not self.evidence_digests
            or not self.comparison_id
            or not self.comparison_manifest_digest
            or not self.baseline_run_id
            or not self.candidate_run_id
            or not self.baseline_overlay_sha256
            or self.rollback is None
            or not self.rollback.rollback_verified
            or not self.rollback.rollback_receipt_sha256
        ):
            raise ValueError("promotion_allowed=True contradicts serving acceptance invariants")


__all__ = (
    "CANONICAL_ABLATION_CORPUS_RELPATH",
    "CANONICAL_FACTOR_IDS",
    "CANONICAL_SINGLE_FACTORS",
    "EXPERIMENT_CLASSES",
    "FACTOR_ALIASES",
    "FACTOR_CONTRAST_SCHEMA",
    "HOST_GAP_PROVENANCE_SCHEMA",
    "NON_PROMOTABLE_PURPOSES",
    "SERVING_AB_ROLLBACK_SCHEMA",
    "SERVING_CLIENT_TRIALS_SCHEMA",
    "SERVING_COMPARISON_MANIFEST_SCHEMA",
    "SERVING_ROLLBACK_RECEIPT_SCHEMA",
    "SPECIALIZED_SOURCE_SET_SCHEMA",
    "VALID_BUILD_PURPOSE_TAGS",
    "VALID_OP_PIPE_STATES",
    "VALID_PERSISTED_BUILD_PURPOSE_TAGS",
    "VALID_SERVING_VERDICTS",
    "VALID_SPECIALIZED_SOURCE_ROLES",
    "VALID_WORKLOAD_ROLES",
    "BuildPurposeTag",
    "CanonicalFactorId",
    "CanonicalFactorSpec",
    "CompileInputsSpec",
    "CounterDelta",
    "CounterDirection",
    "ExperimentClass",
    "FactorAliasSpec",
    "FactorContrast",
    "FactorMechanismVerdict",
    "FactorialInteraction2x2",
    "HostGapProvenance",
    "OpPipeCounterSnapshot",
    "OpPipeEvidenceRef",
    "OpPipeMetricState",
    "PersistedBuildPurposeTag",
    "RollbackVerification",
    "ServingAbRollbackRecord",
    "ServingAcceptanceVerdict",
    "ServingComparisonManifest",
    "ServingMetricsSnapshot",
    "SpecializedSourceEntry",
    "SpecializedSourceRole",
    "SpecializedSourceSet",
    "StepWorkloadAlignmentResult",
    "StepWorkloadSignature",
    "WorkloadRole",
    "compute_serving_comparison_digest",
    "recompute_effective_source_digest",
    "resolve_canonical_factor",
    "validate_single_factor_isolation",
    "verify_specialized_source_distinctness",
    "verify_step_workload_alignment",
)
