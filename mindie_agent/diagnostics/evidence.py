# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure in-memory exception evidence collection, lexical source_root attribution, and IPC verification.

[Role] Projects bounded (<=64 causal layers, <=4096 tb nodes/exc, <=256 sliding window,
<=24 owned frames) ExceptionEvidence strictly from live frame/code objects with zero
linecache and zero disk I/O.
[Invariants]
- NEVER imports linecache, NEVER calls os.path.realpath / Path.resolve / open() on source files.
- source_root attribution is strictly lexical (normpath + commonpath, rejecting relative paths,
  parent traversal '..', and cross-drive mismatches).
- validate_evidence ALWAYS recomputes SHA-256 stack_fingerprint and scans all string metadata
  with core.redact.redact_local.
[Timeouts & Locks] Pure in-memory; zero locks, zero disk/network I/O.
[Side-Effect Policy] Zero side effects.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import deque
from collections.abc import Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Literal

from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import iter_causal_chain
from mindie_agent.core.redact import has_redaction_findings
from mindie_agent.diagnostics.api import ExceptionEvidence, StackFrameEvidence

__all__ = (
    "MAX_CAUSAL_LAYERS",
    "MAX_EXCEPTION_CHAIN",
    "MAX_OWNED_FRAMES",
    "MAX_TB_NODES_PER_EXC",
    "SLIDING_TB_WINDOW",
    "compute_stack_fingerprint",
    "evidence_from_dict",
    "evidence_to_dict",
    "exception_evidence",
    "merge_subprocess_evidence",
    "validate_evidence",
)

MAX_CAUSAL_LAYERS = 64
MAX_TB_NODES_PER_EXC = 4096
SLIDING_TB_WINDOW = 256
MAX_OWNED_FRAMES = 24
MAX_EXCEPTION_CHAIN = 8

_INT32_MIN = -(2**31)
_INT32_MAX = (2**31) - 1

_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_FUNC_RE = re.compile(r"^[A-Za-z_<][A-Za-z0-9_.<>-]{0,127}$")
_EXC_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_REASON_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SUBSTAGE_RE = re.compile(r"^[a-z][a-z0-9_.:-]{0,63}$")
_CONTRACT_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,119}$")
_SOC_GENERATIONS: frozenset[str] = frozenset({"a2", "a3", "a5"})


def _safe_int32(val: object) -> int | None:
    if type(val) is int and _INT32_MIN <= val <= _INT32_MAX:
        return val
    return None


def _lexical_subpath(child: str, root: str) -> str | None:
    """Lexical-only containment check (0 disk I/O). Returns relative path if inside root, else None."""
    if not child or not root:
        return None
    if not os.path.isabs(root) or not os.path.isabs(child):
        return None

    norm_root_raw = os.path.normpath(root)
    norm_child_raw = os.path.normpath(child)
    norm_root = os.path.normcase(norm_root_raw)
    norm_child = os.path.normcase(norm_child_raw)

    try:
        common = os.path.commonpath([norm_child, norm_root])
    except ValueError as exc:
        record_degraded("evidence_path_comparison_failed", type(exc).__name__)
        return None
    if common != norm_root:
        return None
    if norm_child == norm_root:
        return None

    rel = os.path.relpath(norm_child_raw, norm_root_raw)
    if rel == "." or rel == ".." or rel.startswith(".." + os.sep):
        return None
    return rel


def _module_from_rel_path(rel_path: str) -> tuple[str, bool] | None:
    posix_rel = rel_path.replace("\\", "/")
    if not posix_rel.endswith(".py"):
        return None
    parts = [p for p in posix_rel[:-3].split("/") if p]
    if not parts:
        return None
    if parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]
    is_init = parts[-1] == "__init__"
    if is_init:
        parts = parts[:-1]
    if not parts:
        return None
    module_name = ".".join(parts)
    if _MODULE_RE.fullmatch(module_name) is None:
        return None
    return module_name, is_init


def _project_owned_frame(
    co_filename: object,
    co_name: object,
    tb_lineno: object,
    mod_global: object,
    *,
    source_root: str | None,
    owned_prefixes: tuple[str, ...],
) -> StackFrameEvidence | None:
    if not isinstance(co_name, str) or _FUNC_RE.fullmatch(co_name) is None:
        return None
    if type(tb_lineno) is not int or tb_lineno < 0 or tb_lineno > _INT32_MAX:
        return None

    module_name: str | None = None
    is_init = False

    if source_root is not None:
        if not isinstance(co_filename, str):
            return None
        rel = _lexical_subpath(co_filename, source_root)
        if rel is None:
            return None
        derived = _module_from_rel_path(rel)
        if derived is None:
            return None
        module_name, is_init = derived
        if owned_prefixes and not any(
            module_name == pfx or module_name.startswith(pfx + ".") for pfx in owned_prefixes
        ):
            return None
    else:
        if not isinstance(mod_global, str) or _MODULE_RE.fullmatch(mod_global) is None:
            return None
        if not any(mod_global == pfx or mod_global.startswith(pfx + ".") for pfx in owned_prefixes):
            return None
        module_name = mod_global
        if isinstance(co_filename, str):
            base = os.path.basename(co_filename.replace("\\", "/"))
            is_init = base == "__init__.py"

    if module_name is None:
        return None
    return StackFrameEvidence(
        module=module_name,
        function=co_name,
        line=tb_lineno,
        init=is_init,
    )


def compute_stack_fingerprint(frames: Sequence[StackFrameEvidence]) -> str | None:
    """Compute canonical SHA-256 hex digest over validated stack frames."""
    if not frames:
        return None
    canonical = json.dumps(
        [[f.module, f.function, f.line, f.init] for f in frames],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _exception_type_label(exc: BaseException) -> str:
    cls = type(exc)
    mod = getattr(cls, "__module__", "")
    qual = getattr(cls, "__qualname__", cls.__name__)
    label = cls.__name__ if mod in ("", "builtins") else f"{mod}.{qual}"
    if _EXC_NAME_RE.fullmatch(label):
        return label[:128]
    return cls.__name__[:128]


def _extract_attr_str(chain: Sequence[BaseException], attr: str) -> str | None:
    for exc in chain:
        val = getattr(exc, attr, None)
        if isinstance(val, str) and val:
            return val
    return None


def _extract_attr_int32(
    chain: Sequence[BaseException],
    attr: str,
    *,
    skip_timeout_for_errno: bool = False,
) -> int | None:
    for exc in chain:
        if skip_timeout_for_errno and isinstance(exc, TimeoutError):
            continue
        val = _safe_int32(getattr(exc, attr, None))
        if val is not None:
            return val
    return None


def exception_evidence(
    component: str,
    exc: BaseException,
    *,
    source_root: Path | str | None = None,
    owned_packages: Sequence[str] = ("mindie_agent",),
    reason_code: str | None = None,
    substage: str | None = None,
    contract_name: str | None = None,
    soc_generation: Literal["a2", "a3", "a5"] | None = None,
) -> ExceptionEvidence:
    """Build pure in-memory, validated ExceptionEvidence with zero linecache or disk reads."""
    chain = list(islice(iter_causal_chain(exc), MAX_CAUSAL_LAYERS))
    exc_names_all = [_exception_type_label(item) for item in chain]
    if len(exc_names_all) > MAX_EXCEPTION_CHAIN:
        exc_names = (exc_names_all[0], *exc_names_all[-(MAX_EXCEPTION_CHAIN - 1) :])
    else:
        exc_names = tuple(exc_names_all)

    root_str: str | None = None
    if source_root is not None:
        candidate = str(source_root)
        root_str = candidate if os.path.isabs(candidate) else ""

    prefixes = tuple(p for p in owned_packages if isinstance(p, str) and p)
    if source_root is not None and not owned_packages:
        prefixes = ()

    stack_truncated = False
    stack_incomplete = False
    collected_frames: list[StackFrameEvidence] = []

    # Process from deepest cause to outermost wrapper so tail frames represent root failure site.
    for cur in reversed(chain):
        tb = cur.__traceback__
        window: deque[tuple[object, object, object, object]] = deque(maxlen=SLIDING_TB_WINDOW)
        node_count = 0
        while tb is not None and node_count < MAX_TB_NODES_PER_EXC:
            frame = tb.tb_frame
            code = frame.f_code
            mod_global = frame.f_globals.get("__name__") if isinstance(frame.f_globals, dict) else None
            window.append((code.co_filename, code.co_name, tb.tb_lineno, mod_global))
            node_count += 1
            tb = tb.tb_next
        if node_count > SLIDING_TB_WINDOW:
            stack_truncated = True
        if tb is not None:
            stack_incomplete = True

        for co_filename, co_name, tb_lineno, mod_global in window:
            projected = _project_owned_frame(
                co_filename,
                co_name,
                tb_lineno,
                mod_global,
                source_root=root_str,
                owned_prefixes=prefixes,
            )
            if projected is not None:
                collected_frames.append(projected)

    if len(collected_frames) > MAX_OWNED_FRAMES:
        stack_truncated = True
        collected_frames = collected_frames[-MAX_OWNED_FRAMES:]

    raw_evidence = ExceptionEvidence(
        component=component,
        stack_frames=tuple(collected_frames),
        stack_fingerprint=compute_stack_fingerprint(collected_frames),
        stack_truncated=stack_truncated,
        stack_incomplete=stack_incomplete,
        exception_chain=exc_names,
        errno=_extract_attr_int32(chain, "errno", skip_timeout_for_errno=True),
        exit_code=_extract_attr_int32(chain, "exit_code"),
        reason_code=reason_code or _extract_attr_str(chain, "reason_code"),
        substage=substage or _extract_attr_str(chain, "substage"),
        contract_name=contract_name or _extract_attr_str(chain, "contract_name"),
        soc_generation=soc_generation,
    )
    return validate_evidence(raw_evidence)


def validate_evidence(evidence: ExceptionEvidence) -> ExceptionEvidence:
    """Strictly validate ExceptionEvidence fields, scan via redact_local, and recompute fingerprint."""
    comp = (
        evidence.component
        if isinstance(evidence.component, str)
        and _COMPONENT_RE.fullmatch(evidence.component) is not None
        and not has_redaction_findings(evidence.component)
        else "unknown"
    )

    valid_frames: list[StackFrameEvidence] = []
    truncated = bool(evidence.stack_truncated)
    for frame in evidence.stack_frames:
        if not isinstance(frame, StackFrameEvidence):
            continue
        if (
            not isinstance(frame.module, str)
            or _MODULE_RE.fullmatch(frame.module) is None
            or has_redaction_findings(frame.module)
        ):
            continue
        if (
            not isinstance(frame.function, str)
            or _FUNC_RE.fullmatch(frame.function) is None
            or has_redaction_findings(frame.function)
        ):
            continue
        if type(frame.line) is not int or frame.line < 0 or frame.line > _INT32_MAX:
            continue
        valid_frames.append(
            StackFrameEvidence(
                module=frame.module,
                function=frame.function,
                line=frame.line,
                init=bool(frame.init),
            )
        )

    if len(valid_frames) > MAX_OWNED_FRAMES:
        truncated = True
        valid_frames = valid_frames[-MAX_OWNED_FRAMES:]

    valid_chain: list[str] = []
    for item in evidence.exception_chain:
        if (
            isinstance(item, str)
            and _EXC_NAME_RE.fullmatch(item) is not None
            and not has_redaction_findings(item)
        ):
            valid_chain.append(item[:128])
    if len(valid_chain) > MAX_EXCEPTION_CHAIN:
        valid_chain = [valid_chain[0], *valid_chain[-(MAX_EXCEPTION_CHAIN - 1) :]]

    errno_val = _safe_int32(evidence.errno)
    exit_code_val = _safe_int32(evidence.exit_code)

    reason_val: str | None = None
    if (
        isinstance(evidence.reason_code, str)
        and _REASON_CODE_RE.fullmatch(evidence.reason_code) is not None
        and not has_redaction_findings(evidence.reason_code)
    ):
        reason_val = evidence.reason_code

    substage_val: str | None = None
    if (
        isinstance(evidence.substage, str)
        and _SUBSTAGE_RE.fullmatch(evidence.substage) is not None
        and not has_redaction_findings(evidence.substage)
    ):
        substage_val = evidence.substage

    contract_val: str | None = None
    if (
        isinstance(evidence.contract_name, str)
        and _CONTRACT_NAME_RE.fullmatch(evidence.contract_name) is not None
        and not has_redaction_findings(evidence.contract_name)
    ):
        contract_val = evidence.contract_name

    soc_val: Literal["a2", "a3", "a5"] | None = None
    if isinstance(evidence.soc_generation, str) and evidence.soc_generation in _SOC_GENERATIONS:
        soc_val = evidence.soc_generation  # type: ignore[assignment]

    frames_tuple = tuple(valid_frames)
    recomputed_fp = compute_stack_fingerprint(frames_tuple)

    return ExceptionEvidence(
        component=comp,
        stack_frames=frames_tuple,
        stack_fingerprint=recomputed_fp,
        stack_truncated=truncated,
        stack_incomplete=bool(evidence.stack_incomplete),
        exception_chain=tuple(valid_chain),
        errno=errno_val,
        exit_code=exit_code_val,
        reason_code=reason_val,
        substage=substage_val,
        contract_name=contract_val,
        soc_generation=soc_val,
    )


def evidence_to_dict(evidence: ExceptionEvidence) -> dict[str, object]:
    """Serialize validated ExceptionEvidence into a plain JSON-compatible dict."""
    return {
        "component": evidence.component,
        "stack_frames": [
            {
                "module": f.module,
                "function": f.function,
                "line": f.line,
                "init": f.init,
            }
            for f in evidence.stack_frames
        ],
        "stack_fingerprint": evidence.stack_fingerprint,
        "stack_truncated": evidence.stack_truncated,
        "stack_incomplete": evidence.stack_incomplete,
        "exception_chain": list(evidence.exception_chain),
        "errno": evidence.errno,
        "exit_code": evidence.exit_code,
        "reason_code": evidence.reason_code,
        "substage": evidence.substage,
        "contract_name": evidence.contract_name,
        "soc_generation": evidence.soc_generation,
    }


def evidence_from_dict(raw: Mapping[str, object]) -> ExceptionEvidence | None:
    """Deserialize and strictly validate an ExceptionEvidence mapping (recomputing fingerprint)."""
    if not isinstance(raw, Mapping):
        return None
    comp = raw.get("component")
    if not isinstance(comp, str) or not comp:
        return None

    frames: list[StackFrameEvidence] = []
    raw_frames = raw.get("stack_frames")
    if isinstance(raw_frames, Sequence) and not isinstance(raw_frames, (str, bytes)):
        for item in raw_frames:
            if not isinstance(item, Mapping):
                continue
            mod = item.get("module")
            fn = item.get("function")
            line = item.get("line")
            init = item.get("init", False)
            if isinstance(mod, str) and isinstance(fn, str) and type(line) is int:
                frames.append(
                    StackFrameEvidence(module=mod, function=fn, line=line, init=bool(init))
                )

    raw_chain = raw.get("exception_chain")
    chain: list[str] = []
    if isinstance(raw_chain, Sequence) and not isinstance(raw_chain, (str, bytes)):
        chain = [x for x in raw_chain if isinstance(x, str)]

    soc = raw.get("soc_generation")
    soc_lit: Literal["a2", "a3", "a5"] | None = (
        soc if isinstance(soc, str) and soc in _SOC_GENERATIONS else None  # type: ignore[assignment]
    )

    candidate = ExceptionEvidence(
        component=comp,
        stack_frames=tuple(frames),
        stack_fingerprint=None,
        stack_truncated=bool(raw.get("stack_truncated", False)),
        stack_incomplete=bool(raw.get("stack_incomplete", False)),
        exception_chain=tuple(chain),
        errno=_safe_int32(raw.get("errno")),
        exit_code=_safe_int32(raw.get("exit_code")),
        reason_code=raw.get("reason_code") if isinstance(raw.get("reason_code"), str) else None,
        substage=raw.get("substage") if isinstance(raw.get("substage"), str) else None,
        contract_name=raw.get("contract_name") if isinstance(raw.get("contract_name"), str) else None,
        soc_generation=soc_lit,
    )
    return validate_evidence(candidate)


def merge_subprocess_evidence(
    parent: ExceptionEvidence,
    child_payload: Mapping[str, object] | ExceptionEvidence | None,
) -> ExceptionEvidence:
    """Override parent wrapper evidence with validated non-empty subprocess root-cause evidence."""
    valid_parent = validate_evidence(parent)
    if child_payload is None:
        return valid_parent
    if isinstance(child_payload, ExceptionEvidence):
        child = validate_evidence(child_payload)
    else:
        parsed = evidence_from_dict(child_payload)
        if parsed is None:
            return valid_parent
        child = parsed

    if not child.stack_frames and not child.exception_chain:
        return valid_parent

    merged = ExceptionEvidence(
        component=child.component if child.component != "unknown" else valid_parent.component,
        stack_frames=child.stack_frames if child.stack_frames else valid_parent.stack_frames,
        stack_fingerprint=None,
        stack_truncated=child.stack_truncated if child.stack_frames else valid_parent.stack_truncated,
        stack_incomplete=child.stack_incomplete if child.stack_frames else valid_parent.stack_incomplete,
        exception_chain=child.exception_chain if child.exception_chain else valid_parent.exception_chain,
        errno=child.errno if child.errno is not None else valid_parent.errno,
        exit_code=child.exit_code if child.exit_code is not None else valid_parent.exit_code,
        reason_code=child.reason_code or valid_parent.reason_code,
        substage=child.substage or valid_parent.substage,
        contract_name=child.contract_name or valid_parent.contract_name,
        soc_generation=child.soc_generation or valid_parent.soc_generation,
    )
    return validate_evidence(merged)
