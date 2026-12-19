# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline, strictly read-only AscendC / BiSheng compile-error log diagnosis.

[Role] Analyze bounded compiler/linker logs for `mindie kernel build --explain-log` and
inline compile failure enrichment without touching any SDK, cache directory, or subprocess.
[Invariants]
- Strictly read-only: zero SDK discovery, zero cache writes, zero compiler/tool subprocesses.
- Preserves failed stage, first primary error, exit code, variant, and raw log identity.
- Unknown error formats retain the original failure (`status="no_known_patterns"`);
  a clean or diagnosed explanation NEVER implies build success (`diagnostic_only=True`).
[Timeouts & Locks] Pure regex/text analysis over bounded bytes (default <= 16 MiB).
[Side-Effect Policy] Read-only bounded file reads in `diagnose_compile_log_file`; pure in-memory otherwise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mindie_agent.core.io import safe_read_bounded

__all__ = (
    "CompileDiagnosisReport",
    "CompileDiagnosisStatus",
    "CompileDiagnosticFinding",
    "CompileErrorCategory",
    "CompileFailedStage",
    "HintSeverity",
    "diagnose_compile_log",
    "diagnose_compile_log_file",
)

HintSeverity = Literal["high", "medium", "info"]
CompileDiagnosisStatus = Literal["diagnosed", "no_known_patterns", "clean"]
CompileFailedStage = Literal["preprocess", "compile", "backend_lowering", "link", "unknown"]
CompileErrorCategory = Literal[
    "missing_microapi_namespace",
    "address_space_cast_mismatch",
    "host_cmath_in_device_code",
    "regbase_outside_simd_vf",
    "microapi_host_pass_guard",
    "update_mask_lvalue_required",
]

_COMPILE_LOC_ERR_RE = re.compile(
    r"^(?P<path>.+?):(?P<line>\d+):(?P<col>\d+):\s*(?P<sev>fatal error|error):\s*(?P<msg>.+)$"
)
_COMPILE_BARE_ERR_RE = re.compile(r"^(?P<sev>fatal error|error):\s*(?P<msg>.+)$")
_COMPILE_TOOL_ERR_RE = re.compile(
    r"^(?P<tool>(?:[^\s:]+/)?[A-Za-z0-9][A-Za-z0-9_.+-]*):\s*(?P<sev>fatal error|error):\s*(?P<msg>.+)$"
)
_EXIT_CODE_RE = re.compile(
    r"\b(?:exit(?:ed)?\s+(?:with\s+)?(?:code|status)\s*[:=]?\s*|rc\s*=\s*)(?P<code>-?\d+)\b",
    re.IGNORECASE,
)
_REGBASE_SYMBOLS = (
    "CastTrait|RegTensor|MaskReg|AddrReg|MaskMergeMode|RoundMode|CompareMode|VecTile|"
    "UpdateMask|Mul|MulAddDst|MulDstAdd|MulDstSub|NegMulDstAdd|NegMulDstSub|"
    "FusedMulSubDst|FusedNegMulAddDst|FusedNegMulSubDst|MulsCast|ReciprocalCast|"
    "PackDataBlock|LocalMemBar"
)
_REGBASE_NS_RE = re.compile(
    rf"(?:unknown type name|no template named|use of undeclared identifier)\s+'(?P<sym>{_REGBASE_SYMBOLS})'|"
    rf"no member named '(?P<ns_sym>{_REGBASE_SYMBOLS})' in namespace 'AscendC'|"
    r"did you mean 'AscendC::(?:Reg|MicroAPI)::(?P<hint_sym>[A-Za-z_]\w*)'"
)
_ADDR_SPACE_RE = re.compile(
    r"(?:reinterpret_cast|static_cast|const_cast|C-style cast)\s+from\s+'[^']*\b(?P<space>__(?:gm|ubuf|cbuf|ca|cb|cc|fbuf)__)\b[^']*'"
    r"(?:\s*\([^)]*\))?\s+to\s+'[^']*'(?:\s*\([^)]*\))?\s+is not allowed|"
    r"cannot (?:initialize|convert|assign)[^']*'(?:[^']*)'[^']*with an (?:rvalue|lvalue) of type '[^']*\b(?P<init_space>__(?:gm|ubuf|cbuf|ca|cb|cc|fbuf)__)\b|"
    r"changes address space of pointer|"
    r"casting '[^']*\b(?P<cast_space>__(?:gm|ubuf|cbuf|ca|cb|cc|fbuf)__)\b[^']*' to incompatible type"
)
_HOST_CMATH_FUNCS = (
    "expf|exp2f|expm1f|logf|log2f|log10f|log1pf|sqrtf|rsqrtf|cbrtf|powf|fabsf|"
    "tanhf|sinhf|coshf|sinf|cosf|tanf|asinf|acosf|atanf|atan2f|erff|erfcf|"
    "floorf|ceilf|truncf|roundf|fmaxf|fminf|fmaf|copysignf|isnan|isinf|isfinite"
)
_STD_CMATH_FUNCS = (
    "exp|expf|exp2|log|logf|log2|log10|sqrt|sqrtf|pow|powf|fabs|fabsf|"
    "tanh|tanhf|sin|sinf|cos|cosf|erf|erff|floor|ceil|round|fmax|fmin|isnan|isinf|isfinite"
)
_HOST_CMATH_RE = re.compile(
    rf"use of undeclared identifier '(?P<fn>{_HOST_CMATH_FUNCS})'|"
    rf"no member named '(?P<std_fn>{_STD_CMATH_FUNCS})' in namespace 'std'|"
    r"'(?P<hdr>cmath)' file not found"
)
_BACKEND_SPLIT_RE = re.compile(
    r"error in backend:\s*Do not know how to split the result of this operator!|"
    r"(?:__simd_callee__|cce_simd_callee).*(?:cannot|must|only|not allowed)"
)
_EXPECTED_NS_RE = re.compile(r"expected namespace name")
_UPDATEMASK_CALL_RE = re.compile(r"no matching function for call to 'UpdateMask'")
_LINKER_STAGE_RE = re.compile(
    r"\b(?:ld\.lld|lld|ld)\b|undefined symbol|duplicate symbol|cannot open output file|linker command failed",
    re.IGNORECASE,
)
_PREPROCESS_STAGE_RE = re.compile(
    r"file not found|#error\b|unterminated conditional directive|macro name must be an identifier",
    re.IGNORECASE,
)
_BACKEND_STAGE_RE = re.compile(
    r"error in backend:|LLVM ERROR:|cannot select:|Instruction selection|register allocation",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CompileDiagnosticFinding:
    """One structured AscendC/bisheng compile-error diagnosis with remediation."""

    code: str
    category: CompileErrorCategory
    severity: HintSeverity
    matched_pattern: str
    summary: str
    remediation: str
    example_fix: str
    locations: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CompileDiagnosisReport:
    """Structured read-only diagnosis of a bounded `bisheng` / AscendC compiler log."""

    status: CompileDiagnosisStatus
    error_count: int
    findings: tuple[CompileDiagnosticFinding, ...]
    remediation_hints: tuple[str, ...]
    failed_stage: CompileFailedStage | None = None
    first_primary_error: str | None = None
    exit_code: int | None = None
    variant: str | None = None
    raw_log_path: str | None = None
    raw_log_sha256: str | None = None
    diagnostic_only: bool = True


def _infer_failed_stage(first_loc: str, first_msg: str, raw_lines: list[str]) -> CompileFailedStage:
    combined = f"{first_loc}: {first_msg}" if first_loc else first_msg
    if _BACKEND_STAGE_RE.search(combined) or any(_BACKEND_STAGE_RE.search(ln) for ln in raw_lines):
        return "backend_lowering"
    if _LINKER_STAGE_RE.search(combined):
        return "link"
    if _PREPROCESS_STAGE_RE.search(first_msg):
        return "preprocess"
    if first_loc and (":" in first_loc or first_loc.endswith((".asc", ".cpp", ".cc", ".h", ".hpp"))):
        return "compile"
    if first_loc.endswith(("bisheng", "clang", "clang++")):
        return "compile"
    return "unknown"


def _extract_exit_code(log_text: str) -> int | None:
    found: int | None = None
    for match in _EXIT_CODE_RE.finditer(log_text):
        found = int(match.group("code"))
    return found


def diagnose_compile_log(
    log_text: str,
    *,
    exit_code: int | None = None,
    variant: str | None = None,
    raw_log_path: str | None = None,
    raw_log_sha256: str | None = None,
) -> CompileDiagnosisReport:
    """Diagnose common Ascend A5 RegBase (`AscendC::MicroAPI`) and Direct-ELF `bisheng` compile errors."""
    lines = log_text.splitlines()
    unique_errors: dict[tuple[str, str], None] = {}
    first_loc = ""
    first_msg = ""

    ns_symbols: list[str] = []
    ns_locs: list[str] = []
    addr_spaces: list[str] = []
    addr_locs: list[str] = []
    cmath_syms: list[str] = []
    cmath_locs: list[str] = []
    vf_locs: list[str] = []
    vf_matched = False
    host_ns_locs: list[str] = []
    updatemask_locs: list[str] = []

    def _append_unique(items: list[str], value: str) -> None:
        if value and value not in items:
            items.append(value)

    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue

        loc = ""
        msg = ""
        is_error = False
        loc_match = _COMPILE_LOC_ERR_RE.match(stripped)
        if loc_match is not None:
            loc = f"{loc_match.group('path')}:{loc_match.group('line')}:{loc_match.group('col')}"
            msg = loc_match.group("msg")
            is_error = True
        else:
            bare_match = _COMPILE_BARE_ERR_RE.match(stripped)
            if bare_match is not None:
                msg = bare_match.group("msg")
                is_error = True
            else:
                tool_match = _COMPILE_TOOL_ERR_RE.match(stripped)
                if tool_match is not None:
                    loc = tool_match.group("tool")
                    msg = tool_match.group("msg")
                    is_error = True

        if not is_error:
            continue

        if not first_msg:
            first_loc = loc
            first_msg = msg
        unique_errors.setdefault((loc, msg), None)

        ns_match = _REGBASE_NS_RE.search(msg)
        if ns_match is not None:
            sym = ns_match.group("sym") or ns_match.group("ns_sym") or ns_match.group("hint_sym") or ""
            _append_unique(ns_symbols, sym)
            if loc:
                _append_unique(ns_locs, loc)

        addr_match = _ADDR_SPACE_RE.search(msg)
        if addr_match is not None:
            space = (
                addr_match.group("space")
                or addr_match.group("init_space")
                or addr_match.group("cast_space")
                or "__gm__"
            )
            _append_unique(addr_spaces, space)
            if loc:
                _append_unique(addr_locs, loc)

        cmath_match = _HOST_CMATH_RE.search(msg)
        if cmath_match is not None:
            fn = cmath_match.group("fn") or cmath_match.group("std_fn") or cmath_match.group("hdr") or ""
            _append_unique(cmath_syms, fn)
            if loc:
                _append_unique(cmath_locs, loc)

        if _BACKEND_SPLIT_RE.search(stripped):
            vf_matched = True
            if loc:
                _append_unique(vf_locs, loc)

        if _EXPECTED_NS_RE.search(msg):
            window = "\n".join(lines[idx : min(len(lines), idx + 3)])
            if "MicroAPI" in window:
                _append_unique(host_ns_locs, loc or f"line:{idx + 1}")

        if _UPDATEMASK_CALL_RE.search(msg):
            window = "\n".join(lines[idx : min(len(lines), idx + 8)])
            if "expects an lvalue" in window:
                _append_unique(updatemask_locs, loc or f"line:{idx + 1}")

    findings: list[CompileDiagnosticFinding] = []
    if ns_symbols:
        sym_list = ", ".join(ns_symbols)
        findings.append(
            CompileDiagnosticFinding(
                code="A5_REGBASE_MISSING_MICROAPI_NAMESPACE",
                category="missing_microapi_namespace",
                severity="high",
                matched_pattern=sym_list,
                summary=(
                    f"Missing `AscendC::MicroAPI` namespace or `kernel_operator.h` include for A5 RegBase symbol(s): "
                    f"{sym_list}."
                ),
                remediation=(
                    "Include `#include \"kernel_operator.h\"` alongside `#include <c_api/asc_simd.h>` and add "
                    "`using namespace AscendC;` plus `#if defined(__CCE_AICORE__) using namespace AscendC::MicroAPI; "
                    "#endif` (or qualify calls explicitly as `AscendC::MicroAPI::...`)."
                ),
                example_fix=(
                    '#include "kernel_operator.h"\n'
                    "#include <c_api/asc_simd.h>\n"
                    "using namespace AscendC;\n"
                    "#if defined(__CCE_AICORE__)\n"
                    "using namespace AscendC::MicroAPI;\n"
                    "#endif"
                ),
                locations=tuple(ns_locs),
            )
        )

    if addr_spaces:
        spaces_str = ", ".join(addr_spaces)
        findings.append(
            CompileDiagnosticFinding(
                code="A5_ADDRESS_SPACE_CAST_MISMATCH",
                category="address_space_cast_mismatch",
                severity="high",
                matched_pattern=spaces_str,
                summary=(
                    f"Pointer cast stripped or mismatched Ascend address-space qualifier ({spaces_str}) "
                    "under `bisheng --cce-aicore-only`."
                ),
                remediation=(
                    f"Preserve the `{addr_spaces[0]}` address-space qualifier on both the target pointer type and "
                    "inside `reinterpret_cast<...>` (e.g., `reinterpret_cast<const __gm__ uint16_t*>(gm_ptr)` "
                    "or `reinterpret_cast<__ubuf__ float*>(ub_ptr)`)."
                ),
                example_fix="const __gm__ uint16_t* p = reinterpret_cast<const __gm__ uint16_t*>(gm_ptr);",
                locations=tuple(addr_locs),
            )
        )

    if cmath_syms:
        fn_list = ", ".join(cmath_syms)
        findings.append(
            CompileDiagnosticFinding(
                code="A5_DEVICE_UNDECLARED_HOST_CMATH",
                category="host_cmath_in_device_code",
                severity="high",
                matched_pattern=fn_list,
                summary=(
                    f"Host `<cmath>` function/header ({fn_list}) is unavailable in AICore device compilation "
                    "(`bisheng --cce-aicore-only`)."
                ),
                remediation=(
                    "Replace host `<cmath>` scalar calls (`expf`, `logf`, `sqrtf`, `std::exp`, etc.) with "
                    "`AscendC::MicroAPI` vector intrinsics (`Exp`, `Ln`, `Sqrt`, `ReciprocalCast`) inside a "
                    "`__simd_vf__` function, or use device-native `sqrt(float)` / clean polynomial approximations for scalars."
                ),
                example_fix="Exp<float, MaskMergeMode::ZEROING>(vy, vx, mask);  // inside __simd_vf__",
                locations=tuple(cmath_locs),
            )
        )

    if vf_matched:
        findings.append(
            CompileDiagnosticFinding(
                code="A5_REGBASE_OUTSIDE_SIMD_VF",
                category="regbase_outside_simd_vf",
                severity="high",
                matched_pattern="Do not know how to split the result of this operator! / __simd_callee__",
                summary=(
                    "A5 RegBase (`AscendC::MicroAPI`) `RegTensor`/`MaskReg` operations were lowered outside a "
                    "`__simd_vf__` vector function."
                ),
                remediation=(
                    "Place `RegTensor` / `MaskReg` / `AscendC::MicroAPI` calls inside a `__simd_vf__` function "
                    "guarded by `#if defined(__DAV_C310_VEC__)` and invoke it from `__aicore__` via "
                    "`asc_vf_call<vf_func>(...)`."
                ),
                example_fix="__simd_vf__ void vf_step(__ubuf__ float* y, __ubuf__ float* x, uint32_t vl) { ... }\nasc_vf_call<vf_step>(ub_y, ub_x, 64U);",
                locations=tuple(vf_locs),
            )
        )

    if host_ns_locs:
        findings.append(
            CompileDiagnosticFinding(
                code="A5_MICROAPI_HOST_PASS_UNGUARDED",
                category="microapi_host_pass_guard",
                severity="medium",
                matched_pattern="expected namespace name (AscendC::MicroAPI)",
                summary=(
                    "Unguarded `using namespace AscendC::MicroAPI;` failed during the host pass of dual-side "
                    "`bisheng -fPIC -shared` compilation."
                ),
                remediation=(
                    "Guard `using namespace AscendC::MicroAPI;` with `#if defined(__CCE_AICORE__) ... #endif` "
                    "so the same `.asc` source compiles cleanly for both Direct-ELF (`--cce-aicore-only`) and `-fPIC -shared`."
                ),
                example_fix="#if defined(__CCE_AICORE__)\nusing namespace AscendC::MicroAPI;\n#endif",
                locations=tuple(host_ns_locs),
            )
        )

    if updatemask_locs:
        findings.append(
            CompileDiagnosticFinding(
                code="A5_REGBASE_UPDATEMASK_LVALUE",
                category="update_mask_lvalue_required",
                severity="medium",
                matched_pattern="UpdateMask expects an lvalue for 1st argument",
                summary="`AscendC::MicroAPI::UpdateMask<T>(uint32_t&)` was called with an rvalue/literal instead of a mutable lvalue.",
                remediation=(
                    "Bind the vector length to a local mutable `uint32_t` variable before calling `UpdateMask<T>(vl)`."
                ),
                example_fix="uint32_t vl = chunk;\nMaskReg mask = UpdateMask<float>(vl);",
                locations=tuple(updatemask_locs),
            )
        )

    error_count = len(unique_errors)
    if findings:
        status: CompileDiagnosisStatus = "diagnosed"
    elif error_count > 0:
        status = "no_known_patterns"
    else:
        status = "clean"

    failed_stage: CompileFailedStage | None = (
        _infer_failed_stage(first_loc, first_msg, lines) if error_count > 0 else None
    )
    first_primary_error: str | None = (
        (f"{first_loc}: {first_msg}" if first_loc else first_msg) if first_msg else None
    )
    resolved_rc = exit_code if exit_code is not None else _extract_exit_code(log_text)
    hints = tuple(f"[{item.code}] {item.remediation}" for item in findings)
    return CompileDiagnosisReport(
        status=status,
        error_count=error_count,
        findings=tuple(findings),
        remediation_hints=hints,
        failed_stage=failed_stage,
        first_primary_error=first_primary_error,
        exit_code=resolved_rc,
        variant=variant,
        raw_log_path=raw_log_path,
        raw_log_sha256=raw_log_sha256,
        diagnostic_only=True,
    )


def diagnose_compile_log_file(
    log_path: Path,
    *,
    max_bytes: int = 16 << 20,
    exit_code: int | None = None,
    variant: str | None = None,
) -> CompileDiagnosisReport:
    """Read a bounded compiler log strictly read-only and diagnose errors offline."""
    path = Path(log_path)
    if not path.is_file():
        raise FileNotFoundError(f"compile log not found: {path}")
    bounded = safe_read_bounded(
        path,
        root=path.absolute().parent,
        max_bytes=max_bytes,
        compute_sha256=True,
    )
    if bounded.truncated:
        raise ValueError(f"compile log exceeds maximum bounded size ({max_bytes} bytes): {path}")
    text = bounded.data.decode("utf-8", errors="replace")
    return diagnose_compile_log(
        text,
        exit_code=exit_code,
        variant=variant,
        raw_log_path=str(path),
        raw_log_sha256=bounded.sha256,
    )
