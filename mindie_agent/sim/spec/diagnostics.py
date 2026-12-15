# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structured diagnostic exceptions with close-match and canonical-name guidance.

[Role] Emit actionable ``SimDiagnosticError`` failures for unknown fields,
  superseded historical spellings, invalid values, and admission violations.
[Invariants] Every error carries ``(code, field_path, offending_value, reason,
  suggested_fix)``. Legacy aliases are rejected with exact canonical targets
  rather than silently accepted as duplicate names.
[Timeouts & Locks] Pure stdlib lookup and ``difflib`` matching; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

import difflib
from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType
from typing import Final, Protocol, TypeVar

from mindie_agent.sim.ir.total_values import JsonObject

_CLOSE_MATCH_LIMIT: Final[int] = 3
_CLOSE_MATCH_CUTOFF: Final[float] = 0.55
_MAX_PREVIEW_KEYS: Final[int] = 6

#: Historical field spellings redirected to their single canonical ``SimulationSpec`` path.
LEGACY_FIELD_REDIRECTS: Final[Mapping[str, tuple[str, str]]] = MappingProxyType({
    "expansion_mode": (
        "env.hccl_op_expansion_mode",
        "Rename to canonical 'env.hccl_op_expansion_mode'.",
    ),
    "hccl_expansion_mode": (
        "env.hccl_op_expansion_mode",
        "Rename to canonical 'env.hccl_op_expansion_mode'.",
    ),
    "finegrained_tp_config": (
        "parallel.scoped_tp",
        "Rename to canonical 'parallel.scoped_tp'.",
    ),
    "finegrained_tp": (
        "parallel.scoped_tp",
        "Rename to canonical 'parallel.scoped_tp'.",
    ),
    "local_tp": (
        "parallel.scoped_tp",
        "Rename to canonical 'parallel.scoped_tp'.",
    ),
    "tpot_ms": (
        "workload.tpot_slo_ms",
        "Rename to canonical 'workload.tpot_slo_ms'.",
    ),
    "ttft_ms": (
        "workload.ttft_slo_ms",
        "Rename to canonical 'workload.ttft_slo_ms'.",
    ),
    "kv_block_size": (
        "workload.block_size",
        "Rename to canonical 'workload.block_size'.",
    ),
    "enable_prefix_caching": (
        "workload.prefix_cache",
        "Rename to canonical 'workload.prefix_cache'.",
    ),
    "enable_chunked_prefill": (
        "workload.chunked_prefill",
        "Rename to canonical 'workload.chunked_prefill'.",
    ),
    "enable_fused_mc2": (
        "opt.fused_mc2",
        "Rename to canonical 'opt.fused_mc2'.",
    ),
    "enable_mlapo": (
        "opt.mlapo",
        "Rename to canonical 'opt.mlapo'.",
    ),
    "enable_force_eplb": (
        "opt.force_eplb",
        "Rename to canonical 'opt.force_eplb'.",
    ),
    "enable_flashcomm1": (
        "opt.flashcomm1",
        "Rename to canonical 'opt.flashcomm1'.",
    ),
    "multistream_overlap_shared_expert": (
        "opt.multistream_shared_expert",
        "Rename to canonical 'opt.multistream_shared_expert'.",
    ),
    "enable_shared_expert_dp": (
        "parallel.shared_expert_dp",
        "Rename to canonical 'parallel.shared_expert_dp'.",
    ),
    "enable_pcp_o_proj_weight_sharding": (
        "parallel.pcp_o_proj_weight_sharding",
        "Rename to canonical 'parallel.pcp_o_proj_weight_sharding'.",
    ),
    "num_speculative_tokens": (
        "speculation.proposal_tokens",
        "Rename to canonical 'speculation.proposal_tokens'.",
    ),
    "speculative_method": (
        "speculation.method",
        "Rename to canonical 'speculation.method'.",
    ),
    "deployment_mode": (
        "workload.role",
        "Rename to canonical 'workload.role'.",
    ),
    "quantization": (
        "opt.quant",
        "Rename to canonical 'opt.quant'.",
    ),
    "cudagraph_mode": (
        "opt.graph_capture",
        "Rename to canonical 'opt.graph_capture'.",
    ),
    "enforce_eager": (
        "opt.graph_capture",
        "Set 'opt.graph_capture=\"eager\"' instead of 'enforce_eager'.",
    ),
    "cp": (
        "parallel.dcp",
        "Rename to canonical 'parallel.dcp' (decode context parallel).",
    ),
    "tensor_parallel_size": (
        "parallel.tp",
        "Rename to canonical 'parallel.tp'.",
    ),
    "data_parallel_size": (
        "parallel.dp",
        "Rename to canonical 'parallel.dp'.",
    ),
    "expert_parallel_size": (
        "parallel.ep",
        "Rename to canonical 'parallel.ep'.",
    ),
    "pipeline_parallel_size": (
        "parallel.pp",
        "Rename to canonical 'parallel.pp'.",
    ),
    "prefill_context_parallel_size": (
        "parallel.pcp",
        "Rename to canonical 'parallel.pcp'.",
    ),
    "decode_context_parallel_size": (
        "parallel.dcp",
        "Rename to canonical 'parallel.dcp'.",
    ),
})


_V = TypeVar("_V")


class DiagnosticValue(Protocol):
    """Any structured value renderable in diagnostic messages via ``repr()``."""

    def __repr__(self) -> str: ...


class SimDiagnosticError(ValueError):
    """Structured L0/L2 specification and resolution diagnostic exception."""

    code: str
    field_path: str
    offending_value: DiagnosticValue | None
    reason: str
    suggested_fix: str

    def __init__(
        self,
        *,
        code: str,
        field_path: str,
        offending_value: DiagnosticValue | None,
        reason: str,
        suggested_fix: str,
    ) -> None:
        self.code = code
        self.field_path = field_path
        self.offending_value = offending_value
        self.reason = reason
        self.suggested_fix = suggested_fix
        message = (
            f"[{code}] {field_path}={offending_value!r}: {reason}"
            + (f" Suggested fix: {suggested_fix}" if suggested_fix else "")
        )
        super().__init__(message)

    def to_dict(self) -> JsonObject:
        """Render a JSON-safe structured diagnostic payload."""
        return {
            "code": self.code,
            "field_path": self.field_path,
            "offending_value": repr(self.offending_value),
            "reason": self.reason,
            "suggested_fix": self.suggested_fix,
        }


def lookup_legacy_redirect(field_name: str) -> tuple[str, str] | None:
    """Return ``(canonical_path, hint)`` if ``field_name`` is a retired historical spelling."""
    raw = field_name.strip().lower()
    if raw in LEGACY_FIELD_REDIRECTS:
        return LEGACY_FIELD_REDIRECTS[raw]
    tail = raw.rsplit(".", 1)[-1]
    return LEGACY_FIELD_REDIRECTS.get(tail)


def suggest_field_fix(
    unknown_key: str,
    valid_keys: Sequence[str],
    *,
    section: str = "",
) -> str:
    """Build a human-actionable fix hint from historical redirects or closest valid keys."""
    redirect = lookup_legacy_redirect(unknown_key)
    if redirect is not None:
        canonical_path, hint = redirect
        return f"{hint} (canonical: {canonical_path})"
    normalized_key = unknown_key.strip()
    candidates = tuple(sorted(set(valid_keys)))
    matches = difflib.get_close_matches(
        normalized_key,
        candidates,
        n=_CLOSE_MATCH_LIMIT,
        cutoff=_CLOSE_MATCH_CUTOFF,
    )
    if not matches and "." in normalized_key:
        tail = normalized_key.rsplit(".", 1)[-1]
        matches = difflib.get_close_matches(
            tail,
            candidates,
            n=_CLOSE_MATCH_LIMIT,
            cutoff=_CLOSE_MATCH_CUTOFF,
        )
    prefix = f"{section}." if section else ""
    if matches:
        formatted = ", ".join(f"{prefix}{item}" if not item.startswith(prefix) else item for item in matches)
        return f"Did you mean {formatted}?"
    preview = ", ".join(candidates[:_MAX_PREVIEW_KEYS])
    suffix = ", ..." if len(candidates) > _MAX_PREVIEW_KEYS else ""
    return f"Use one of the canonical keys: {preview}{suffix}."


def unknown_field_error(
    field_name: str,
    valid_keys: Sequence[str],
    *,
    section: str = "",
    offending_value: DiagnosticValue | None = None,
) -> SimDiagnosticError:
    """Construct a structured ``SimDiagnosticError`` for an unrecognized or retired key."""
    field_path = f"{section}.{field_name}" if section and not field_name.startswith(f"{section}.") else field_name
    redirect = lookup_legacy_redirect(field_name)
    if redirect is not None:
        canonical_path, _hint = redirect
        return SimDiagnosticError(
            code="SIM_SPEC_RETIRED_FIELD_NAME",
            field_path=field_path,
            offending_value=offending_value if offending_value is not None else field_name,
            reason=f"Historical field name {field_name!r} has been replaced by canonical {canonical_path!r}.",
            suggested_fix=suggest_field_fix(field_name, valid_keys, section=section),
        )
    return SimDiagnosticError(
        code="SIM_SPEC_UNKNOWN_FIELD",
        field_path=field_path,
        offending_value=offending_value if offending_value is not None else field_name,
        reason=f"Unknown specification field {field_name!r}.",
        suggested_fix=suggest_field_fix(field_name, valid_keys, section=section),
    )


def invalid_value_error(
    field_path: str,
    offending_value: DiagnosticValue | None,
    *,
    reason: str,
    suggested_fix: str,
    code: str = "SIM_SPEC_INVALID_VALUE",
) -> SimDiagnosticError:
    """Construct a structured ``SimDiagnosticError`` for a domain validation failure."""
    return SimDiagnosticError(
        code=code,
        field_path=field_path,
        offending_value=offending_value,
        reason=reason,
        suggested_fix=suggested_fix,
    )


def admission_error(
    field_path: str,
    offending_value: DiagnosticValue | None,
    *,
    reason: str,
    suggested_fix: str,
    code: str = "SIM_SPEC_ADMISSION_REJECTED",
) -> SimDiagnosticError:
    """Construct a structured ``SimDiagnosticError`` for an admission boundary violation."""
    return SimDiagnosticError(
        code=code,
        field_path=field_path,
        offending_value=offending_value,
        reason=reason,
        suggested_fix=suggested_fix,
    )


def validate_allowed_keys(
    raw: Mapping[str, _V],
    valid_keys: Collection[str],
    *,
    section: str = "",
) -> None:
    """Reject any key outside ``valid_keys`` with redirect or close-match guidance."""
    allowed = frozenset(valid_keys)
    sorted_valid = tuple(sorted(allowed))
    for key in sorted(raw):
        if key not in allowed:
            raise unknown_field_error(
                key,
                sorted_valid,
                section=section,
                offending_value=raw[key],
            )


__all__ = [
    "LEGACY_FIELD_REDIRECTS",
    "DiagnosticValue",
    "SimDiagnosticError",
    "admission_error",
    "invalid_value_error",
    "lookup_legacy_redirect",
    "suggest_field_fix",
    "unknown_field_error",
    "validate_allowed_keys",
]
