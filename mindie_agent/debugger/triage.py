# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single-pass O(1)-memory streaming Ascend plog fault triage (`debug triage`).

[Role] Stream multi-rank Ascend plog/stdout logs in O(1) memory (<16 MiB peak RSS) using
a bounded min-heap (Top-K <= 32), bounded cascading timeout list (<= 8), and bounded
rolling context window (<= 64 lines), covering all 14 Ascend fault rule classes plus
optional read-only `/proc/<pid>/{environ,maps}` audit and remote in-place execution.
[Invariants]
- Strictly zero `torch` / `torch_npu` imports and zero full-file string concatenation.
- Hard memory bounds: `MAX_TOP_EVENTS = 32`, `MAX_CASCADING_TIMEOUT_LINES = 8`,
  `ROLLING_CONTEXT_WINDOW = 64`, `MAX_FILE_READ_BYTES = 4 MiB` (`256 KiB` head + `3.75 MiB` tail).
- `remote_execution_guide` is `None` by default (zero default 2.5 KiB payload bloat).
- Zero legacy `numeric_nan_or_precision` dead branches; unified domain is
  `numerical_nan_inf_or_determinism_drift`.
- Directory traversal uses `os.scandir` without following directory symlinks.
- Always precedes `except OSError:` with `except TimeoutError: raise`.
[Timeouts & Locks] Single streaming pass per file; zero locks.
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import datetime as _dt
import heapq
import importlib
import os
import re
import stat
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal

from mindie_agent.contracts.ascend_env import is_truthy
from mindie_agent.core.ascend_env import decode_proc_environ
from mindie_agent.core.cli_kit import truncate_utf8
from mindie_agent.core.outcome import EffectState, ExitCode, MindieCoreError
from mindie_agent.core.redact import (
    PemStreamState,
    redact_env_assignment,
    redact_local,
    redact_optional_text,
    redact_text_local,
)
from mindie_agent.debugger.api import ProcAuditSummary, TriageFinding, TriageReport
from mindie_agent.debugger.error_codes import decode_cann_error_code, deduplicate_actions

__all__ = (
    "AICORE_SUBUNITS",
    "DEFAULT_LATEST_FILES",
    "DEFAULT_WINDOW_SEC",
    "HEAD_READ_BYTES",
    "MAX_CASCADING_TIMEOUT_LINES",
    "MAX_DISCOVERY_CANDIDATES",
    "MAX_DISCOVERY_DIRS",
    "MAX_FILE_READ_BYTES",
    "MAX_FILES_SCANNED_HARD_CAP",
    "MAX_PROC_ENVIRON_BYTES",
    "MAX_PROC_MAPS_BYTES",
    "MAX_STDIN_BYTES",
    "MAX_TOP_EVENTS",
    "MODEL_FAULT_CATEGORIES",
    "ROLLING_CONTEXT_WINDOW",
    "TAIL_READ_BYTES",
    "RemoteTriageRunner",
    "audit_proc_pid",
    "build_remote_triage_script",
    "decode_aicore_subunit",
    "redact_triage_report",
    "triage_ascend_plog",
    "triage_bounded_stream",
    "triage_stream",
    "verify_triage_payload_contract",
)

MAX_TOP_EVENTS: int = 32
MAX_CASCADING_TIMEOUT_LINES: int = 8
ROLLING_CONTEXT_WINDOW: int = 64
MAX_CONTEXT_EXCERPT_LINES: int = 5
MAX_LINE_BYTES: int = 512
MAX_CASCADING_LINE_BYTES: int = 256
MAX_FILE_READ_BYTES: int = 4 * 1024 * 1024
MAX_STDIN_BYTES: int = MAX_FILE_READ_BYTES
HEAD_READ_BYTES: int = 256 * 1024
TAIL_READ_BYTES: int = MAX_FILE_READ_BYTES - HEAD_READ_BYTES
DEFAULT_LATEST_FILES: int = 32
MAX_FILES_SCANNED_HARD_CAP: int = 128
MAX_DISCOVERY_DIRS: int = 4096
MAX_DISCOVERY_CANDIDATES: int = 16_384
DEFAULT_WINDOW_SEC: int = 600
MAX_PROC_ENVIRON_BYTES: int = 256 * 1024
MAX_PROC_MAPS_BYTES: int = 1024 * 1024

AICORE_SUBUNITS: tuple[str, ...] = (
    "IFU",
    "CCU",
    "BIU",
    "CUBE",
    "MTE1",
    "MTE2",
    "MTE3",
    "VEC",
    "FIXP",
)

MODEL_FAULT_CATEGORIES: tuple[str, ...] = (
    "aicore_exception",
    "hbm_oom",
    "hccl_collective_timeout",
    "hccl_transport_or_init_error",
    "aclgraph_capture_or_replay_fault",
    "custom_op_abi_or_kernel_mismatch",
    "multithread_context_conflict",
    "enginecore_shm_or_ipc_fault",
    "numerical_nan_inf_or_determinism_drift",
    "vllm_ascend_runtime_fault",
    "xllm_or_mindie_sd_fault",
    "msmodelslim_quantization_fault",
    "mooncake_kv_transfer_fault",
    "device_hardware_or_driver_fault",
)

_SEVERITY_PRIORITY: dict[str, int] = {"critical": 0, "error": 1, "warning": 2}
_NO_TS_ORD: float = 1e18

_KEY_ASCEND_ENV: tuple[str, ...] = (
    "ASCEND_RT_VISIBLE_DEVICES",
    "ASCEND_LAUNCH_BLOCKING",
    "ASCEND_CUSTOM_OPP_PATH",
    "ASCEND_PROCESS_LOG_PATH",
    "HCCL_SOCKET_IFNAME",
    "HCCL_EXEC_TIMEOUT",
    "PYTORCH_NPU_ALLOC_CONF",
)

_REMOTE_GUIDE_TEXT: str = (
    "Remote NPU triage guide:\n"
    "1. Run `mindie-agent debug triage <target>:<plog_dir>` to scan logs in-place on the NPU host.\n"
    "2. Or inspect locally via `--file <plog>`, `--root <ascend_log_dir>`, or `--stdin`.\n"
    "3. Pair with `mindie-agent debug decode-code <code>` and `mindie-agent check env <target>`."
)


@dataclass(frozen=True, slots=True)
class _FaultRule:
    category: str
    severity: Literal["critical", "error", "warning"]
    domain: str
    pattern: re.Pattern[str]
    is_timeout: bool
    next_actions: tuple[str, ...]


_HCCL_TRANSPORT_ACTIONS = (
    "Run `mindie-agent check env --multi-node --check-shm` to verify NIC alignment and stale /dev/shm/hccl*.",
    "Inspect `hccn_tool` link state, rank table configuration, and inter-node reachability.",
)

_FAULT_RULES: tuple[_FaultRule, ...] = (
    _FaultRule(
        category="aicore_exception",
        severity="critical",
        domain="aicore_compute_or_memory_fault",
        pattern=re.compile(
            r"(?:(?<![A-Za-z0-9])507015(?![A-Za-z0-9])|"
            r"\b(?:AICORE_ERROR|aicore\s+exception|aicore_error_code|"
            r"illegal\s+memory\s+access|UB\s+out\s+of\s+bounds|err_type\s*=\s*0x[0-9a-f]+)\b)",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Decode AICore subunit (MTE1-3/VEC/CUBE/BIU/CCU/IFU/FIXP) and pinpoint the failing op in eager mode.",
            "Verify tensor shapes, out-of-bounds indices, and 32B UB alignment with `mindie-agent check checkpoint`.",
        ),
    ),
    _FaultRule(
        category="hbm_oom",
        severity="critical",
        domain="memory_hbm_exhaustion",
        pattern=re.compile(
            r"\b(?:EA0000|107010|NPU\s+out\s+of\s+memory|rtMalloc\s+failed|"
            r"OutOfMemoryError|HBM\s+memory\s+exhausted|alloc\s+device\s+mem\s+failed)\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Run `mindie-agent check checkpoint <model_spec> --per-die-hbm-gb <GB>` to check per-Die weight fit and MoE fake-quant traps.",
            "Check PYTORCH_NPU_ALLOC_CONF via `mindie-agent check env` and lower batch/KV cache allocation.",
        ),
    ),
    _FaultRule(
        category="hccl_transport_or_init_error",
        severity="critical",
        domain="distributed_hccl_communication",
        pattern=re.compile(
            r"\b(?:EL0001|EL0002|EL0003|EL0005|EL0006|EI0002|"
            r"hccl\s+comm\s+init\s+failed|root\s+info\s+exchange\s+failed|"
            r"RoCE\s+link\s+down|QP\s+state\s+error)\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=_HCCL_TRANSPORT_ACTIONS,
    ),
    _FaultRule(
        category="hccl_transport_or_init_error",
        severity="error",
        domain="distributed_hccl_communication",
        pattern=re.compile(r"\b(?:EI0006|Communication_Error_Get_Socket)\b", re.IGNORECASE),
        is_timeout=True,
        next_actions=_HCCL_TRANSPORT_ACTIONS,
    ),
    _FaultRule(
        category="hccl_transport_or_init_error",
        severity="error",
        domain="distributed_hccl_communication",
        pattern=re.compile(
            r"\blink_ready\s*\[\s*1\s*\][,\s]+socket_ok\s*\[\s*0\s*\]",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=_HCCL_TRANSPORT_ACTIONS,
    ),
    _FaultRule(
        category="hccl_collective_timeout",
        severity="error",
        domain="distributed_hccl_communication",
        pattern=re.compile(
            r"\b(?:EL0004|EI0001|EI0004|561\d{3}|HCCL_EXEC_TIMEOUT|"
            r"notify\s+wait\s+timeout|hccl\s+.*timeout|collective\s+timeout)\b",
            re.IGNORECASE,
        ),
        is_timeout=True,
        next_actions=(
            "Compare earliest timestamps across all ranks to separate root failure from cascading peer timeouts.",
            "Verify collective ordering, rank stragglers, and HCCL_EXEC_TIMEOUT.",
        ),
    ),
    _FaultRule(
        category="aclgraph_capture_or_replay_fault",
        severity="error",
        domain="aclgraph_capture_and_replay",
        pattern=re.compile(
            r"\b(?:161001|graph\s+capture\s+failed|stream\s+capture\s+error|"
            r"capture_mode_forbidden|is_current_stream_capturing)\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Run `mindie-agent check env` to confirm ASCEND_LAUNCH_BLOCKING=0 in graph mode.",
            "Run ACLGraphCaptureGuard / ACLGraphAddressTracker to isolate forbidden host syncs or pointer rebinds.",
        ),
    ),
    _FaultRule(
        category="custom_op_abi_or_kernel_mismatch",
        severity="critical",
        domain="custom_operator_abi_or_compile",
        pattern=re.compile(
            r"\b(?:EZ3002|EZ3003|E80000|E80001|E80012|E30001|"
            r"undefined\s+symbol|ASCEND_CUSTOM_OPP_PATH|No\s+supported\s+op\s+kernel|"
            r"op_api/lib|tiling\s+failed)\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Run `mindie-agent check env --enable-custom-ops` to verify ASCEND_CUSTOM_OPP_PATH and LD_LIBRARY_PATH.",
            "Confirm CANN toolkit, custom AscendC operator ABI, and torch_npu versions match.",
        ),
    ),
    _FaultRule(
        category="multithread_context_conflict",
        severity="critical",
        domain="runtime_context_and_stream",
        pattern=re.compile(
            r"\b(?:107003|107002|context\s+not\s+created|cross-thread\s+.*context|"
            r"stream\s+belongs\s+to\s+another\s+thread|aclrtSetCurrentContext)\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Bind each worker thread explicitly via torch.npu.set_device / aclrtSetCurrentContext.",
            "Prevent concurrent multi-thread access to the same NPU stream or destroyed context.",
        ),
    ),
    _FaultRule(
        category="enginecore_shm_or_ipc_fault",
        severity="error",
        domain="enginecore_ipc_and_shm",
        pattern=re.compile(
            r"(?:/dev/shm/hccl|\b(?:EngineCore|shm_open|SIGBUS|shared\s+memory\s+bus\s+error|"
            r"zmq\s+ipc\s+error|EngineCoreProc\s+died)\b)",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Inspect `/dev/shm` usage and stale HCCL entries via `mindie-agent check env --check-shm`.",
            "Increase container `--shm-size` and check EngineCore worker exit traceback.",
        ),
    ),
    _FaultRule(
        category="numerical_nan_inf_or_determinism_drift",
        severity="error",
        domain="numerical_nan_inf_or_determinism_drift",
        pattern=re.compile(
            r"\b(?:loss\s+is\s+nan|logits\s+contain\s+nan|nan\s+or\s+inf\s+detected|"
            r"non-finite\s+tensor|determinism\s+drift|numerical\s+overflow|detected\s+NaN)\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Compare baseline and target layer traces with `mindie-agent debug compare-traces`.",
            "Isolate the first divergent module using LockstepDiffer / FP32 reference check.",
        ),
    ),
    _FaultRule(
        category="vllm_ascend_runtime_fault",
        severity="error",
        domain="vllm_ascend_serving",
        pattern=re.compile(
            r"\b(?:vllm[_-]ascend|NPUWorker|NPUModelRunner|torchair\s+error|"
            r"npugraph_ex|CaMem\s+sleep|vllm.*ascend.*failed)\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Run `mindie-agent check env --framework vllm-ascend` to verify runtime flags.",
            "Test with `--enforce-eager` to separate graph backend issues from model runner errors.",
        ),
    ),
    _FaultRule(
        category="xllm_or_mindie_sd_fault",
        severity="error",
        domain="inference_framework_fault",
        pattern=re.compile(
            r"\b(?:xllm\s+error|xLLM\s+.*failed|mindie[_-]sd|mindie[_-]llm|"
            r"ATB_SPEED|atb::[A-Za-z0-9_]+.*failed)\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Verify ATB / MindIE / xLLM package versions align with the installed CANN runtime.",
            "Check preceding operator/CANN error codes on the failing rank.",
        ),
    ),
    _FaultRule(
        category="msmodelslim_quantization_fault",
        severity="error",
        domain="quantization_and_calibration",
        pattern=re.compile(
            r"\b(?:msmodelslim|quant_model_description|anti_outlier|"
            r"calibrator\s+failed|deq_scale\s+mismatch|fake_quant.*oom|W8A8\s+.*error|W4A8\s+.*error)\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Run `mindie-agent check checkpoint` to verify quantized tensor dtypes and quant_model_description.json.",
            "Validate msmodelslim calibration config and deq_scale shapes match the inference backend.",
        ),
    ),
    _FaultRule(
        category="mooncake_kv_transfer_fault",
        severity="error",
        domain="kv_cache_disaggregation",
        pattern=re.compile(
            r"\b(?:mooncake|transfer_engine|kv_transfer\s+failed|"
            r"rdma_mr\s+register\s+failed|prefill_decode\s+transfer\s+error)\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Verify Mooncake transfer_engine metadata server, RDMA device bindings, and pinned memory limits.",
            "Check network connectivity and KV block layout alignment between prefill and decode nodes.",
        ),
    ),
    _FaultRule(
        category="device_hardware_or_driver_fault",
        severity="error",
        domain="hardware_driver_and_rts",
        pattern=re.compile(r"\b(?:507011|task\s+wait\s+timeout)\b", re.IGNORECASE),
        is_timeout=True,
        next_actions=(
            "Compare timestamps across ranks for a preceding device fault or stalled task.",
        ),
    ),
    _FaultRule(
        category="device_hardware_or_driver_fault",
        severity="critical",
        domain="hardware_driver_and_rts",
        pattern=re.compile(
            r"\b(?:207008|207000|207001|507018|507001|EE8888|EZ9999|"
            r"HBM\s+ECC|device\s+reset|AICPU\s+.*failed|rtMemcpy\s+failed|driver\s+error)\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Check `npu-smi info -t health` and host `dmesg` for hardware ECC, reset, or driver failures.",
            "Inspect the earliest failing rank and decode any embedded CANN/RTS code with `debug decode-code`.",
        ),
    ),
    _FaultRule(
        category="device_hardware_or_driver_fault",
        severity="warning",
        domain="pytorch_npu_application",
        pattern=re.compile(r"\bERR99999\b", re.IGNORECASE),
        is_timeout=False,
        next_actions=(),
    ),
)

_FAULT_RULE_BY_CATEGORY_SEVERITY = {(rule.category, rule.severity): rule for rule in _FAULT_RULES}

_CANN_OR_RTS_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(ERR99999|(?:EZ|EL|E8|EI|EE|EA|EH|E1|E3|E4|EC)(?=[0-9A-Za-z]*\d)[0-9A-Za-z]{4}"
    r"|(?:107|161|207|507|561)\d{3})"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_GENERIC_WRAPPER_CODES: frozenset[str] = frozenset(
    {"EZ9999", "EH9999", "EE8888", "EE9999", "E19999", "ERR99999"}
)
_TS_PLOG_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2})[- T](\d{2}:\d{2}:\d{2})(?:\.(\d{1,6}))?"
)
_INFO_LINE_RE = re.compile(
    rf"^\s*(?:\([^)\n]+\)\s*)?(?:{_TS_PLOG_RE.pattern}\s+)?(?:\[INFO\]|INFO\b)\s",
    re.IGNORECASE,
)
_RUNTIME_GUARD_RE = re.compile(r"\bruntime_guard\b", re.IGNORECASE)
_HCCL_TIMEOUT_INTERVAL_RE = re.compile(
    r"\btimeout interval of the HCCL operator is\s+\d+\s*s(?:econds)?\b",
    re.IGNORECASE,
)
_FLA_OPP_WARNING_RE = re.compile(
    r"^(?=.*\bfla_npu(?:\b|_))(?=.*\bASCEND_CUSTOM_OPP_PATH\b).*\bRuntimeWarning:",
    re.IGNORECASE,
)
_RANK_LINE_RE = re.compile(
    r"(?:\[rank_id:\s*(\d+)\]|rank[_ ]?(?:id)?\s*[=:]\s*(\d+)|device[_ ]?id\s*[=:]\s*(\d+))",
    re.IGNORECASE,
)
_RANK_FILE_RE = re.compile(r"(?:rank|device)[_-]?(\d+)", re.IGNORECASE)
_SUBUNIT_NAME_RE = re.compile(r"\b(MTE1|MTE2|MTE3|VEC|CUBE|BIU|CCU|IFU|FIXP)\b")
_SUBUNIT_HEX_RE = re.compile(
    r"(?:err_type|aicore_error_code|err_info)\s*[=:]\s*0x([0-9a-fA-F]+)",
    re.IGNORECASE,
)
_TIMEOUT_LINE_RE = re.compile(
    r"\b(?:EL0004|EI0001|EI0004|561\d{3}|507011|HCCL_EXEC_TIMEOUT|notify\s+wait\s+timeout|timeout)\b",
    re.IGNORECASE,
)
_ANY_FAULT_OR_TIMEOUT_RE = re.compile(
    "|".join(f"(?:{rule.pattern.pattern})" for rule in _FAULT_RULES)
    + f"|(?:{_TIMEOUT_LINE_RE.pattern})",
    re.IGNORECASE,
)
_ASCEND_SO_MARKERS: tuple[str, ...] = (
    "libascend",
    "libhccl",
    "libtorch_npu",
    "libge_",
    "libruntime",
    "libopapi",
    "libatb",
    "/ascend/",
    "/cann",
)
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")

RemoteTriageRunner = Callable[[str, str, dict[str, Any]], Mapping[str, Any]]


def _extract_error_code(line: str) -> str | None:
    """Extract canonical CANN/HCCL/RTS error code, preferring specific codes over generic wrappers."""
    first_match: str | None = None
    for match in _CANN_OR_RTS_CODE_RE.finditer(line):
        code = match.group(1).upper()
        if first_match is None:
            first_match = code
        if code not in _GENERIC_WRAPPER_CODES:
            return code
    return first_match


def _resolve_root_cause_code(top_events: Sequence[TriageFinding]) -> str | None:
    """Resolve canonical root-cause CANN/HCCL/RTS error code across ranked findings."""
    if not top_events:
        return None
    primary = top_events[0]
    if primary.error_code and primary.error_code not in _GENERIC_WRAPPER_CODES:
        return primary.error_code

    def _pick(
        *,
        same_rank: bool,
        specific_only: bool,
    ) -> str | None:
        for ev in top_events:
            if not ev.error_code:
                continue
            if (ev.category, ev.severity) != (primary.category, primary.severity):
                continue
            if same_rank and (primary.rank_id is None or ev.rank_id != primary.rank_id):
                continue
            if specific_only and ev.error_code in _GENERIC_WRAPPER_CODES:
                continue
            return ev.error_code
        return None

    for same_rank in (True, False):
        found = _pick(same_rank=same_rank, specific_only=True)
        if found is not None:
            return found

    if primary.error_code:
        return primary.error_code

    for same_rank in (True, False):
        found = _pick(same_rank=same_rank, specific_only=False)
        if found is not None:
            return found

    for ctx_line in reversed(primary.context_excerpt):
        if _infer_rank(ctx_line, primary.rank_id) != primary.rank_id:
            continue
        if any(
            (r.category, r.severity) != (primary.category, primary.severity)
            and r.pattern.search(ctx_line)
            for r in _FAULT_RULES
        ):
            continue
        found = _extract_error_code(ctx_line)
        if found is not None:
            return found
    return None


def _redact_excerpt(lines: Sequence[str]) -> tuple[str, ...]:
    if not lines:
        return ()
    state: PemStreamState | None = None
    out: list[str] = []
    for line in lines:
        res, state = redact_local(line, pem_state=state)
        out.append(res.redacted_text)
    return tuple(out)


def _redact_proc_audit(audit: ProcAuditSummary | None) -> ProcAuditSummary | None:
    if audit is None:
        return None
    return ProcAuditSummary(
        pid=audit.pid,
        ascend_env=tuple((key, redact_env_assignment(key, value)) for key, value in audit.ascend_env),
        env_drift_warnings=tuple(redact_text_local(w) for w in audit.env_drift_warnings),
        loaded_ascend_libs=tuple(redact_text_local(p) for p in audit.loaded_ascend_libs),
        environ_truncated=audit.environ_truncated,
        maps_truncated=audit.maps_truncated,
    )


def redact_triage_report(report: TriageReport) -> TriageReport:
    """Run `core.redact.redact_local` across all extracted lines, excerpts, paths, and metadata fields."""
    red_events = tuple(
        TriageFinding(
            rank_id=ev.rank_id,
            timestamp=redact_optional_text(ev.timestamp),
            category=ev.category,
            severity=ev.severity,
            error_code=redact_optional_text(ev.error_code),
            aicore_subunit=redact_optional_text(ev.aicore_subunit),
            source_file=redact_text_local(ev.source_file),
            line_number=ev.line_number,
            summary=redact_text_local(ev.summary),
            context_excerpt=_redact_excerpt(ev.context_excerpt),
        )
        for ev in report.top_events
    )
    return TriageReport(
        schema=report.schema,
        status=report.status,
        executed_remotely=report.executed_remotely,
        root_cause_category=report.root_cause_category,
        root_cause_code=redact_optional_text(report.root_cause_code),
        root_cause_rank=report.root_cause_rank,
        root_cause_timestamp=redact_optional_text(report.root_cause_timestamp),
        domain=report.domain,
        files_scanned=report.files_scanned,
        bytes_scanned=report.bytes_scanned,
        peak_rss_kib=report.peak_rss_kib,
        top_events=red_events,
        cascading_timeout_lines=tuple(redact_text_local(ln) for ln in report.cascading_timeout_lines),
        next_actions=tuple(redact_text_local(act) for act in report.next_actions),
        proc_audit=_redact_proc_audit(report.proc_audit),
        remote_execution_guide=redact_optional_text(report.remote_execution_guide),
    )


def _parse_target_and_path(spec: str) -> tuple[str | None, str]:
    raw = spec.strip()
    if (
        not raw
        or _WIN_DRIVE_RE.match(raw)
        or raw.startswith(("/", "./", "../", "~", "\\"))
        or ":" not in raw
    ):
        return None, raw
    target, remote_path = raw.split(":", 1)
    if not target or not remote_path:
        return None, raw
    return target, remote_path


def _decode_line_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp936", errors="replace")


def _parse_timestamp(line: str) -> tuple[str | None, float]:
    match = _TS_PLOG_RE.search(line)
    if match is None:
        return None, _NO_TS_ORD
    date_part, time_part, frac = match.groups()
    frac_str = f".{frac}" if frac else ""
    ts_str = f"{date_part}T{time_part}{frac_str}"
    try:
        dt = _dt.datetime.fromisoformat(ts_str).replace(tzinfo=_dt.UTC)
        return ts_str, dt.timestamp()
    except ValueError:
        return ts_str, _NO_TS_ORD


def _infer_rank(line: str, file_rank: int | None) -> int | None:
    match = _RANK_LINE_RE.search(line)
    if match is not None:
        for grp in match.groups():
            if grp is not None:
                return int(grp)
    return file_rank


def _infer_rank_from_path(source_name: str) -> int | None:
    match = _RANK_FILE_RE.search(source_name)
    return int(match.group(1)) if match is not None else None


def decode_aicore_subunit(line: str) -> str | None:
    """Extract or bitmask-decode Ascend AICore subunit (MTE1-3/VEC/CUBE/BIU/CCU/IFU/FIXP)."""
    name_match = _SUBUNIT_NAME_RE.search(line)
    if name_match is not None:
        return name_match.group(1)
    hex_match = _SUBUNIT_HEX_RE.search(line)
    if hex_match is not None:
        mask = int(hex_match.group(1), 16)
        hits = [unit for bit, unit in enumerate(AICORE_SUBUNITS) if mask & (1 << bit)]
        if hits:
            return "/".join(hits)
    return None


def _get_peak_rss_kib() -> int | None:
    if os.name != "posix":
        return None

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    raw = int(usage.ru_maxrss)
    if sys.platform == "darwin":
        return raw // 1024
    return raw


def audit_proc_pid(
    pid: int,
    *,
    proc_root: Path | str = "/proc",
    max_environ_bytes: int = MAX_PROC_ENVIRON_BYTES,
    max_maps_bytes: int = MAX_PROC_MAPS_BYTES,
) -> ProcAuditSummary:
    """Read-only `/proc/<pid>/{environ,maps}` bounded audit."""
    if isinstance(pid, bool) or pid <= 0:
        raise ValueError(f"pid must be a positive integer, got {pid!r}")

    proc_dir = Path(proc_root) / str(pid)
    env_path = proc_dir / "environ"
    try:
        with open(env_path, "rb") as fh:
            raw_env = fh.read(max_environ_bytes + 1)
    except TimeoutError:
        raise
    except (FileNotFoundError, ProcessLookupError) as exc:
        raise MindieCoreError(
            f"Process PID {pid} not found under {proc_dir} (process may have already exited).",
            error_code="PID_NOT_FOUND",
            remediation=(
                "Verify the target process is running (`ps -p <pid>`) "
                "or omit `--pid` to triage logs without `/proc` inspection."
            ),
            reportable=False,
            exit_code=ExitCode.RUNTIME_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        ) from exc
    except PermissionError as exc:
        raise MindieCoreError(
            f"Permission denied reading {env_path} for PID {pid}.",
            error_code="PID_PERMISSION_DENIED",
            remediation=(
                "Run as the owning user (or root) to inspect `/proc/<pid>/environ`, "
                "or omit `--pid` to triage logs alone."
            ),
            reportable=False,
            exit_code=ExitCode.PRECONDITION_DENIED,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
        ) from exc
    environ_truncated = len(raw_env) > max_environ_bytes
    env_map = decode_proc_environ(raw_env[:max_environ_bytes], truncated=environ_truncated)

    ascend_env = tuple((k, env_map[k]) for k in _KEY_ASCEND_ENV if k in env_map)
    drift_warnings: list[str] = []
    if is_truthy(env_map.get("ASCEND_LAUNCH_BLOCKING"), truthy=frozenset({"1", "true", "yes"})):
        drift_warnings.append("ASCEND_LAUNCH_BLOCKING is enabled (blocks ACLGraph / async streams).")
    if env_map.get("HCCL_SOCKET_IFNAME", "").strip().lower() in {"lo", "lo0", "localhost"}:
        drift_warnings.append("HCCL_SOCKET_IFNAME points to loopback interface.")

    maps_truncated = False
    loaded_libs: list[str] = []
    seen_libs: set[str] = set()
    maps_path = proc_dir / "maps"
    try:
        with maps_path.open("rb") as fh:
            raw_maps = fh.read(max_maps_bytes + 1)
    except TimeoutError:
        raise
    except OSError as exc:
        drift_warnings.append(
            f"Process maps unavailable ({type(exc).__name__}); loaded runtime libraries are unconfirmed."
        )
    else:
        maps_truncated = len(raw_maps) > max_maps_bytes
        raw_maps = raw_maps[:max_maps_bytes]
        if maps_truncated:
            drift_warnings.append("Process maps truncated; loaded runtime libraries are incomplete.")
            # Discard the final, potentially partial mapping.
            raw_maps = raw_maps[:raw_maps.rfind(b"\n") + 1]
        for raw_line in raw_maps.splitlines():
            line = _decode_line_bytes(raw_line)
            if ".so" not in line:
                continue
            parts = line.split(None, 5)
            if len(parts) < 6:
                continue
            lib_path = parts[5].strip()
            low = lib_path.lower()
            if lib_path not in seen_libs and any(marker in low for marker in _ASCEND_SO_MARKERS):
                seen_libs.add(lib_path)
                loaded_libs.append(lib_path)

    loaded_libs.sort()
    raw_audit = ProcAuditSummary(
        pid=pid,
        ascend_env=ascend_env,
        env_drift_warnings=tuple(drift_warnings),
        loaded_ascend_libs=tuple(loaded_libs),
        environ_truncated=environ_truncated,
        maps_truncated=maps_truncated,
    )
    redacted_audit = _redact_proc_audit(raw_audit)
    assert redacted_audit is not None
    return redacted_audit


def _iter_bounded_file_lines(fh: BinaryIO, file_size: int) -> Iterator[tuple[int, str, int]]:
    """Stream lines from a file with 4 MiB head+tail cap (256 KiB head + 3.75 MiB tail)."""
    if file_size <= MAX_FILE_READ_BYTES:
        for lineno, raw_line in enumerate(fh, start=1):
            yield lineno, _decode_line_bytes(raw_line), len(raw_line)
        return

    lineno = 0
    head_read = 0
    while head_read < HEAD_READ_BYTES:
        raw_line = fh.readline(MAX_LINE_BYTES * 8)
        if not raw_line:
            break
        head_read += len(raw_line)
        lineno += 1
        yield lineno, _decode_line_bytes(raw_line), len(raw_line)

    tail_offset = max(head_read, file_size - TAIL_READ_BYTES)
    fh.seek(tail_offset)
    if tail_offset > 0:
        fh.readline()
    while True:
        raw_line = fh.readline(MAX_LINE_BYTES * 8)
        if not raw_line:
            break
        lineno += 1
        yield lineno, _decode_line_bytes(raw_line), len(raw_line)


def _discover_log_files(
    root: Path,
    *,
    latest: int = DEFAULT_LATEST_FILES,
    window_sec: int = DEFAULT_WINDOW_SEC,
    max_dirs: int = MAX_DISCOVERY_DIRS,
    max_candidates: int = MAX_DISCOVERY_CANDIDATES,
) -> tuple[list[Path], list[str]]:
    """Return the bounded selection and any discovery failures."""
    eff_latest = max(1, min(int(latest), MAX_FILES_SCANNED_HARD_CAP))
    eff_max_dirs = max(1, min(int(max_dirs), MAX_DISCOVERY_DIRS))
    eff_max_cands = max(1, min(int(max_candidates), MAX_DISCOVERY_CANDIDATES))

    candidates: list[tuple[float, Path]] = []
    failures: list[str] = []
    stack: list[Path] = [root]
    dirs_visited = 0
    directory_limit_hit = False

    while stack:
        current = stack.pop()
        dirs_visited += 1
        try:
            with os.scandir(current) as scanner:
                for entry in scanner:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if dirs_visited + len(stack) < eff_max_dirs:
                                stack.append(Path(entry.path))
                            else:
                                directory_limit_hit = True
                            continue
                        low = entry.name.lower()
                        if not (low.endswith((".log", ".txt", ".out", ".err")) or "plog" in low):
                            continue
                        st = entry.stat(follow_symlinks=True)
                    except TimeoutError:
                        raise
                    except OSError as exc:
                        if not failures:
                            failures.append(f"Cannot inspect log candidate {entry.path}: {type(exc).__name__}")
                        continue
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    if len(candidates) == eff_max_cands:
                        failures.append("Log discovery stopped at the candidate limit.")
                        stack.clear()
                        break
                    candidates.append((st.st_mtime, Path(entry.path)))
        except TimeoutError:
            raise
        except OSError as exc:
            if not failures:
                failures.append(f"Cannot scan log directory {current}: {type(exc).__name__}")

    if directory_limit_hit:
        failures.append("Log discovery stopped at the directory limit.")
    if not candidates:
        return [], failures

    candidates.sort(key=lambda item: (-item[0], item[1]))
    cutoff = candidates[0][0] - float(max(0, window_sec))
    return [path for mtime, path in candidates if mtime >= cutoff][:eff_latest], failures


def _scan_log_files(
    files: Sequence[Path],
    root: Path | None,
    *,
    latest: int,
    window_sec: int,
    max_dirs: int = MAX_DISCOVERY_DIRS,
    max_candidates: int = MAX_DISCOVERY_CANDIDATES,
    executed_remotely: bool,
    proc_audit: ProcAuditSummary | None,
    remote_execution_guide: str | None,
) -> tuple[TriageReport, int, bool]:
    failures: list[str] = []
    if not files:
        if root is None:
            env_log_dir = os.environ.get("ASCEND_PROCESS_LOG_PATH", "").strip()
            root = Path(env_log_dir) if env_log_dir else Path.home() / "ascend" / "log"
        files, failures = _discover_log_files(
            root,
            latest=latest, window_sec=window_sec, max_dirs=max_dirs, max_candidates=max_candidates,
        )

    required = len(files)
    if required > MAX_FILES_SCANNED_HARD_CAP:
        failures.append(f"Requested {required} log files; the scan limit is {MAX_FILES_SCANNED_HARD_CAP}.")
    acc = _StreamingTriageAccumulator()
    for path in files[:MAX_FILES_SCANNED_HARD_CAP]:
        try:
            if not stat.S_ISREG(path.stat().st_mode):
                raise OSError("Expected a regular log file")
            with path.open("rb") as fh:
                size = os.fstat(fh.fileno()).st_size
                if size > MAX_FILE_READ_BYTES:
                    failures.append(f"Log {path} exceeds the scan byte limit; only head and tail were read.")
                acc.feed_source(path.name, _iter_bounded_file_lines(fh, size))
        except TimeoutError:
            raise
        except OSError as exc:
            failures.append(f"Cannot read log file {path}: {type(exc).__name__}")

    report = acc.build_report(
        executed_remotely=executed_remotely,
        proc_audit=proc_audit,
        remote_execution_guide=remote_execution_guide,
        scan_failures=failures,
    )
    return report, required, not failures and report.files_scanned == required > 0


class _StreamingTriageAccumulator:
    """Constant-memory streaming triage state (Top-K <= 32, cascading <= 8, ctx <= 64)."""

    __slots__ = (
        "_heap",
        "_timeout_buf",
        "_seq",
        "_earliest_non_timeout_ts",
        "_bytes_scanned",
        "_files_scanned",
    )

    def __init__(self) -> None:
        self._heap: list[tuple[int, float, int, TriageFinding]] = []
        self._timeout_buf: list[tuple[float, int, str]] = []
        self._seq: int = 0
        self._earliest_non_timeout_ts: float | None = None
        self._bytes_scanned: int = 0
        self._files_scanned: int = 0

    def _push_finding(self, finding: TriageFinding, ts_ord: float) -> None:
        sev_rank = _SEVERITY_PRIORITY.get(finding.severity, 2)
        self._seq += 1
        # Min-heap over inverted quality so heappop evicts the worst finding.
        entry = (-sev_rank, -ts_ord, -self._seq, finding)
        if len(self._heap) < MAX_TOP_EVENTS:
            heapq.heappush(self._heap, entry)
        elif entry > self._heap[0]:
            heapq.heapreplace(self._heap, entry)

    def feed_source(self, source_name: str, lines: Iterable[tuple[int, str, int]]) -> None:
        file_rank = _infer_rank_from_path(source_name)
        rolling_ctx: deque[str] = deque(maxlen=ROLLING_CONTEXT_WINDOW)
        pem_state = PemStreamState()

        for lineno, line, nbytes in lines:
            self._bytes_scanned += nbytes
            was_in_pem = pem_state.in_pem_block
            if was_in_pem or "-----" in line:
                redact_chunk = (
                    line
                    if (was_in_pem or line.endswith(("\n", "\r")))
                    else f"{line}\n"
                )
                red_res, pem_state = redact_local(redact_chunk, pem_state=pem_state)
                sanitized_line = red_res.redacted_text
                short_line = truncate_utf8(sanitized_line, MAX_LINE_BYTES, strip_newline=True)
                if not short_line and (was_in_pem or pem_state.in_pem_block):
                    continue
            else:
                sanitized_line = line
                short_line = truncate_utf8(line, MAX_LINE_BYTES, strip_newline=True)
            rolling_ctx.append(short_line)

            if _ANY_FAULT_OR_TIMEOUT_RE.search(sanitized_line) is None:
                continue

            if _FLA_OPP_WARNING_RE.search(sanitized_line):
                continue

            is_info = _INFO_LINE_RE.match(sanitized_line) is not None
            runtime_guard_info = is_info and _RUNTIME_GUARD_RE.search(sanitized_line) is not None
            if not (was_in_pem or "-----" in line):
                sanitized_line = redact_text_local(sanitized_line)
                short_line = truncate_utf8(sanitized_line, MAX_LINE_BYTES, strip_newline=True)
                rolling_ctx[-1] = short_line

            signal_line = _HCCL_TIMEOUT_INTERVAL_RE.sub("", sanitized_line) if is_info else sanitized_line
            matched_rule: _FaultRule | None = None
            for rule in _FAULT_RULES:
                if runtime_guard_info and rule.category == "vllm_ascend_runtime_fault":
                    continue
                if rule.pattern.search(signal_line) is not None:
                    matched_rule = rule
                    break

            is_timeout_line = (
                (matched_rule is not None and matched_rule.is_timeout)
                or _TIMEOUT_LINE_RE.search(signal_line) is not None
            )
            if matched_rule is None and not is_timeout_line:
                continue

            ts_str, ts_ord = _parse_timestamp(sanitized_line)
            rank_id = _infer_rank(sanitized_line, file_rank)

            if matched_rule is not None and not matched_rule.is_timeout:
                if matched_rule.severity != "warning" and (
                    self._earliest_non_timeout_ts is None or ts_ord < self._earliest_non_timeout_ts
                ):
                    self._earliest_non_timeout_ts = ts_ord
            elif is_timeout_line and len(self._timeout_buf) < MAX_CASCADING_TIMEOUT_LINES * 2:
                prefix = f"[rank_id: {rank_id}] " if rank_id is not None else ""
                formatted = truncate_utf8(
                    f"{prefix}{source_name}:{lineno}: {short_line}",
                    MAX_CASCADING_LINE_BYTES,
                    strip_newline=True,
                )
                self._timeout_buf.append((ts_ord, self._seq, formatted))

            if matched_rule is None:
                continue

            error_code = _extract_error_code(sanitized_line)
            subunit = (
                decode_aicore_subunit(sanitized_line)
                if matched_rule.category == "aicore_exception"
                else None
            )
            excerpt = tuple(list(rolling_ctx)[-MAX_CONTEXT_EXCERPT_LINES:])
            rank_tag = f"[rank_id: {rank_id}] " if rank_id is not None else ""
            summary = truncate_utf8(f"{rank_tag}{short_line}", 240, strip_newline=True)
            finding = TriageFinding(
                rank_id=rank_id,
                timestamp=ts_str,
                category=matched_rule.category,
                severity=matched_rule.severity,
                error_code=error_code,
                aicore_subunit=subunit,
                source_file=source_name,
                line_number=lineno,
                summary=summary,
                context_excerpt=excerpt,
            )
            self._push_finding(finding, ts_ord)

        self._files_scanned += 1

    def build_report(
        self,
        *,
        executed_remotely: bool = False,
        proc_audit: ProcAuditSummary | None = None,
        remote_execution_guide: str | None = None,
        scan_failures: Sequence[str] = (),
    ) -> TriageReport:
        ranked = sorted(
            self._heap,
            key=lambda item: (-item[0], -item[1], -item[2]),
        )
        top_events = tuple(item[3] for item in ranked)
        sorted_timeouts = sorted(self._timeout_buf, key=lambda item: (item[0], item[1]))
        if self._earliest_non_timeout_ts is not None:
            cascading = tuple(
                line
                for ts_ord, _, line in sorted_timeouts
                if ts_ord >= self._earliest_non_timeout_ts or ts_ord == _NO_TS_ORD
            )[:MAX_CASCADING_TIMEOUT_LINES]
        else:
            cascading = tuple(line for _, _, line in sorted_timeouts[1:])[
                :MAX_CASCADING_TIMEOUT_LINES
            ]
        peak_rss = _get_peak_rss_kib()

        coverage_action = (
            "Log coverage incomplete. "
            f"{scan_failures[0]} Verify log paths and read permissions, then retry."
            if scan_failures else None
        )
        if not top_events:
            return redact_triage_report(
                TriageReport(
                    schema="mindie-triage/2",
                    status="error" if coverage_action or not self._bytes_scanned else "no_fault_found",
                    executed_remotely=executed_remotely,
                    root_cause_category=None,
                    root_cause_code=None,
                    root_cause_rank=None,
                    root_cause_timestamp=None,
                    domain=None,
                    files_scanned=self._files_scanned,
                    bytes_scanned=self._bytes_scanned,
                    peak_rss_kib=peak_rss,
                    top_events=(),
                    cascading_timeout_lines=cascading,
                    next_actions=(
                        coverage_action or (
                            "No known Ascend fault signature found in scanned logs; widen --window-sec or inspect raw stderr."
                            if self._bytes_scanned else "No log bytes scanned. Provide a readable, nonempty Ascend log."
                        ),
                    ),
                    proc_audit=proc_audit,
                    remote_execution_guide=remote_execution_guide,
                )
            )

        primary = top_events[0]
        root_cause_code = _resolve_root_cause_code(top_events)
        primary_rule = _FAULT_RULE_BY_CATEGORY_SEVERITY[(primary.category, primary.severity)]
        actions: list[str] = [coverage_action] if coverage_action else []
        if root_cause_code:
            decoded = decode_cann_error_code(root_cause_code)
            actions.extend(decoded.next_actions)
        actions.extend(primary_rule.next_actions)

        return redact_triage_report(
            TriageReport(
                schema="mindie-triage/2",
                status="diagnosed",
                executed_remotely=executed_remotely,
                root_cause_category=primary.category,
                root_cause_code=root_cause_code,
                root_cause_rank=primary.rank_id,
                root_cause_timestamp=primary.timestamp,
                domain=primary_rule.domain,
                files_scanned=self._files_scanned,
                bytes_scanned=self._bytes_scanned,
                peak_rss_kib=peak_rss,
                top_events=top_events,
                cascading_timeout_lines=cascading,
                next_actions=deduplicate_actions(actions),
                proc_audit=proc_audit,
                remote_execution_guide=remote_execution_guide,
            )
        )


def triage_stream(
    lines: Iterable[str],
    *,
    source_name: str = "<stream>",
    include_guide: bool = False,
    proc_audit: ProcAuditSummary | None = None,
) -> TriageReport:
    """Stream-triage an iterable of text lines in O(1) memory."""
    acc = _StreamingTriageAccumulator()

    def _gen() -> Iterator[tuple[int, str, int]]:
        for idx, text in enumerate(lines, start=1):
            yield idx, text, len(text.encode("utf-8", errors="replace"))

    acc.feed_source(source_name, _gen())
    return acc.build_report(
        executed_remotely=False,
        proc_audit=proc_audit,
        remote_execution_guide=_REMOTE_GUIDE_TEXT if include_guide else None,
    )


def triage_bounded_stream(
    stream: Any,
    *,
    max_bytes: int = MAX_STDIN_BYTES,
    source_name: str = "<stdin>",
    include_guide: bool = False,
    proc_audit: ProcAuditSummary | None = None,
) -> TriageReport:
    """Stream-triage a text stream (e.g. `sys.stdin`) with a strict `max_bytes` (4 MiB) cap (`PERF-028`)."""
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be > 0, got {max_bytes}")

    acc = _StreamingTriageAccumulator()
    saw_non_empty = False
    line_chunk_limit = MAX_LINE_BYTES * 8

    def _bounded_gen() -> Iterator[tuple[int, str, int]]:
        nonlocal saw_non_empty
        total = 0
        lineno = 0
        while total < max_bytes:
            line = stream.readline(line_chunk_limit)
            if not line:
                break
            nbytes = len(line.encode("utf-8", errors="replace"))
            total += nbytes
            lineno += 1
            if not saw_non_empty and line.strip():
                saw_non_empty = True
            yield lineno, line, nbytes

    acc.feed_source(source_name, _bounded_gen())
    if not saw_non_empty:
        raise ValueError("Empty log text provided for triage.")
    return acc.build_report(
        executed_remotely=False,
        proc_audit=proc_audit,
        remote_execution_guide=_REMOTE_GUIDE_TEXT if include_guide else None,
    )


def _run_remote_triage(payload: Mapping[str, Any]) -> dict[str, Any]:
    requested = payload.get("files", ())
    if not isinstance(requested, (list, tuple)) or any(
        not isinstance(path, str) or not path.strip() for path in requested
    ):
        raise ValueError("Remote triage files must be a list of nonempty path strings.")
    files = [Path(path).expanduser() for path in requested]
    path = payload.get("path")
    if path is not None and (not isinstance(path, str) or not path.strip()):
        raise ValueError("Remote triage path must be a nonempty string.")
    root = Path(path).expanduser() if path is not None and not files else None
    if root is not None and root.is_file():
        files, root = [root], None

    proc_audit = None
    pid = payload.get("pid")
    if pid is not None:
        try:
            proc_audit = audit_proc_pid(pid, proc_root=payload.get("proc_root", "/proc"))
        except MindieCoreError as exc:
            # Keep affirmative log findings when the process exited before inspection.
            proc_audit = ProcAuditSummary(
                pid=pid, ascend_env=(), loaded_ascend_libs=(),
                env_drift_warnings=(f"Process audit unavailable ({exc.error_code}); process maps unavailable.",),
            )

    report, required, complete = _scan_log_files(
        files,
        root,
        latest=payload.get("latest", DEFAULT_LATEST_FILES),
        window_sec=payload.get("window_sec", DEFAULT_WINDOW_SEC),
        max_dirs=payload.get("max_dirs", MAX_DISCOVERY_DIRS),
        max_candidates=payload.get("max_candidates", MAX_DISCOVERY_CANDIDATES),
        executed_remotely=True,
        proc_audit=proc_audit,
        remote_execution_guide=None,
    )
    return {**asdict(report), "files_required": required, "scan_complete": complete}


def build_remote_triage_script() -> str:
    """Build a self-contained remote entrypoint using the canonical triage pipeline."""
    from mindie_agent.debugger import _build_remote_script

    return _build_remote_script(
        __name__,
        "_run_remote_triage",
        (
            "mindie_agent.contracts.ascend_env",
            "mindie_agent.contracts.ascend_topology",
            "mindie_agent.core.ascend_env",
            "mindie_agent.core.cli_kit",
            "mindie_agent.core.io",
            "mindie_agent.core.observability",
            "mindie_agent.core.outcome",
            "mindie_agent.core.platform",
            "mindie_agent.core.process",
            "mindie_agent.core.redact",
            "mindie_agent.core.result",
            "mindie_agent.debugger.api",
            "mindie_agent.debugger.error_codes",
        ),
    )


def _resolve_default_remote_runner() -> RemoteTriageRunner | None:
    try:
        remote_mod = importlib.import_module("mindie_agent.remote")
        runner = getattr(remote_mod, "run_remote_python_json", None)
    except ModuleNotFoundError as exc:
        if exc.name == "mindie_agent.remote":
            return None
        raise
    except ImportError as exc:
        raise MindieCoreError(
            f"Failed to load the remote triage transport: {exc}",
            error_code="REMOTE_TRIAGE_TRANSPORT_UNAVAILABLE",
            remediation="Run triage directly on the host or repair the MindIE-Agent installation.",
            reportable=True,
            exit_code=ExitCode.RUNTIME_ERROR,
            effect_state=EffectState.NOT_APPLIED,
        ) from exc
    return runner if callable(runner) else None


def _remote_field(
    obj: Mapping[str, Any], key: str, expected: type, *, nullable: bool = False
) -> Any:
    if key in obj:
        value = obj[key]
        if type(value) is expected or (nullable and value is None):
            return value
    raise ValueError(f"Invalid remote triage report field {key!r}; expected {expected.__name__}.")


def _remote_strings(obj: Mapping[str, Any], key: str, limit: int) -> tuple[str, ...]:
    values = obj.get(key)
    if (
        not isinstance(values, (list, tuple))
        or len(values) > limit
        or any(not isinstance(value, str) for value in values)
    ):
        raise ValueError(f"Invalid remote triage report string sequence {key!r}.")
    return tuple(values)


def _decode_remote_finding(item: Any) -> TriageFinding:
    if not isinstance(item, Mapping):
        raise ValueError("Invalid remote triage event; expected an object.")
    category = _remote_field(item, "category", str)
    severity = _remote_field(item, "severity", str)
    rank = _remote_field(item, "rank_id", int, nullable=True)
    line = _remote_field(item, "line_number", int)
    source = _remote_field(item, "source_file", str)
    summary = _remote_field(item, "summary", str)
    if (
        category not in MODEL_FAULT_CATEGORIES or severity not in _SEVERITY_PRIORITY
        or (rank is not None and rank < 0) or line < 1 or not source or not summary
    ):
        raise ValueError("Invalid remote triage event category, severity, rank, source or line.")
    return TriageFinding(
        category=category,
        severity=severity,
        rank_id=rank,
        timestamp=_remote_field(item, "timestamp", str, nullable=True),
        error_code=_remote_field(item, "error_code", str, nullable=True),
        aicore_subunit=_remote_field(item, "aicore_subunit", str, nullable=True),
        source_file=source,
        line_number=line,
        summary=summary,
        context_excerpt=_remote_strings(item, "context_excerpt", MAX_CONTEXT_EXCERPT_LINES),
    )


def _decode_remote_proc_audit(raw: Any, pid: int | None) -> ProcAuditSummary | None:
    if raw is None and pid is None:
        return None
    if not isinstance(raw, Mapping) or _remote_field(raw, "pid", int) != pid:
        raise ValueError("Invalid remote triage report process audit PID.")
    pairs = raw.get("ascend_env")
    if not isinstance(pairs, (list, tuple)) or any(
        not isinstance(pair, (list, tuple))
        or len(pair) != 2
        or not all(isinstance(value, str) for value in pair)
        or pair[0] not in _KEY_ASCEND_ENV
        for pair in pairs
    ):
        raise ValueError("Invalid remote triage report process environment evidence.")
    return ProcAuditSummary(
        pid=raw["pid"],
        ascend_env=tuple((key, value) for key, value in pairs),
        env_drift_warnings=_remote_strings(raw, "env_drift_warnings", MAX_PROC_ENVIRON_BYTES),
        loaded_ascend_libs=_remote_strings(raw, "loaded_ascend_libs", MAX_PROC_MAPS_BYTES),
        environ_truncated=_remote_field(raw, "environ_truncated", bool),
        maps_truncated=_remote_field(raw, "maps_truncated", bool),
    )


def _decode_remote_triage_report(
    data: Mapping[str, Any],
    *,
    include_guide: bool,
    explicit_paths: Sequence[str] = (),
    requested_files: int = 0,
    pid: int | None = None,
) -> TriageReport:
    if not isinstance(data, Mapping):
        raise ValueError("Invalid remote triage report; expected an object.")
    if data.get("schema") != "mindie-triage/2" or data.get("executed_remotely") is not True:
        raise ValueError("Invalid remote triage report schema or execution provenance.")

    status = _remote_field(data, "status", str)
    scanned = _remote_field(data, "files_scanned", int)
    required = _remote_field(data, "files_required", int)
    scanned_bytes = _remote_field(data, "bytes_scanned", int)
    complete = _remote_field(data, "scan_complete", bool)
    peak_rss = _remote_field(data, "peak_rss_kib", int, nullable=True)
    if (
        status not in {"diagnosed", "no_fault_found", "error"}
        or not 0 <= scanned <= min(required, MAX_FILES_SCANNED_HARD_CAP)
        or (requested_files and required != requested_files)
        or scanned_bytes < 0 or (peak_rss is not None and peak_rss < 0)
        or (complete and not scanned == required > 0)
        or (status == "no_fault_found" and (not complete or not scanned_bytes))
    ):
        raise ValueError("Invalid remote triage report verdict or scan coverage counts.")

    raw_events = data.get("top_events")
    if not isinstance(raw_events, (list, tuple)) or len(raw_events) > MAX_TOP_EVENTS:
        raise ValueError("Invalid remote triage report event sequence.")
    events = tuple(_decode_remote_finding(item) for item in raw_events)
    category = _remote_field(data, "root_cause_category", str, nullable=True)
    code = _remote_field(data, "root_cause_code", str, nullable=True)
    rank = _remote_field(data, "root_cause_rank", int, nullable=True)
    timestamp = _remote_field(data, "root_cause_timestamp", str, nullable=True)
    domain = _remote_field(data, "domain", str, nullable=True)
    if status == "diagnosed":
        if not events or not scanned_bytes:
            raise ValueError("Diagnosed remote triage report has no scan evidence or events.")
        primary = events[0]
        primary_rule = _FAULT_RULE_BY_CATEGORY_SEVERITY.get((primary.category, primary.severity))
        if primary_rule is None or (category, rank, timestamp, domain) != (
            primary.category, primary.rank_id, primary.timestamp, primary_rule.domain,
        ):
            raise ValueError("Remote triage root cause does not match the primary event.")
    elif events or any(value is not None for value in (category, code, rank, timestamp, domain)):
        raise ValueError("Remote triage verdict contradicts its root cause or events.")

    cascading = _remote_strings(data, "cascading_timeout_lines", MAX_CASCADING_TIMEOUT_LINES)
    actions = _remote_strings(data, "next_actions", 64)
    proc_audit = _decode_remote_proc_audit(data.get("proc_audit"), pid)

    if status == "error" and explicit_paths and scanned == 0 and scanned_bytes == 0:
        paths = ", ".join(repr(path) for path in explicit_paths)
        raise MindieCoreError(
            redact_text_local(f"No remote log files could be opened at {paths}."),
            error_code="NO_FILES_FOUND",
            remediation="Verify the remote path and read permissions, or pass --file with an existing log.",
            reportable=False,
            exit_code=ExitCode.USAGE_ERROR,
            effect_state=EffectState.NOT_APPLIED,
        )

    return redact_triage_report(
        TriageReport(
            schema="mindie-triage/2",
            status=status,
            executed_remotely=True,
            root_cause_category=category,
            root_cause_code=code,
            root_cause_rank=rank,
            root_cause_timestamp=timestamp,
            domain=domain,
            files_scanned=scanned,
            bytes_scanned=scanned_bytes,
            peak_rss_kib=peak_rss,
            top_events=events,
            cascading_timeout_lines=cascading,
            next_actions=actions,
            proc_audit=proc_audit,
            remote_execution_guide=_REMOTE_GUIDE_TEXT if include_guide else None,
        )
    )


def triage_ascend_plog(
    *,
    target_spec: str | None = None,
    files: Sequence[Path | str] = (),
    root: Path | str | None = None,
    text: str | None = None,
    pid: int | None = None,
    latest: int = DEFAULT_LATEST_FILES,
    window_sec: int = DEFAULT_WINDOW_SEC,
    include_guide: bool = False,
    proc_root: Path | str = "/proc",
    remote_runner: RemoteTriageRunner | None = None,
) -> TriageReport:
    """Run O(1)-memory streaming fault triage over remote target, files, root dir, or text."""
    if pid is not None and (isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0):
        raise ValueError(f"pid must be a positive integer, got {pid!r}")
    if target_spec is not None:
        raw_spec = target_spec.strip()
        if ":" in raw_spec:
            target, remote_path = _parse_target_and_path(raw_spec)
        elif (
            _WIN_DRIVE_RE.match(raw_spec)
            or raw_spec.startswith(("/", "./", "../", "~", "\\"))
            or Path(raw_spec).exists()
        ):
            target, remote_path = None, raw_spec
        else:
            target, remote_path = raw_spec, ""

        if target is not None:
            remote_root = str(root).strip() if root is not None else ""
            if root is not None and not remote_root:
                raise ValueError("--root must not be empty when used with a remote target.")
            remote_files = [str(f).strip() for f in files if str(f).strip()]
            if files and len(remote_files) != len(files):
                raise ValueError("--file must not be empty when used with a remote target.")
            if remote_path and (remote_root or remote_files):
                raise ValueError(
                    f"Cannot combine '{target}:{remote_path}' with --root or --file; "
                    "specify the remote log path once."
                )
            if remote_root and remote_files:
                raise ValueError(
                    f"Cannot combine both --root and --file with remote target {target!r}."
                )

            runner = remote_runner or _resolve_default_remote_runner()
            if runner is None:
                return redact_triage_report(
                    TriageReport(
                        schema="mindie-triage/2",
                        status="error",
                        executed_remotely=False,
                        root_cause_category=None,
                        root_cause_code=None,
                        root_cause_rank=None,
                        root_cause_timestamp=None,
                        domain=None,
                        files_scanned=0,
                        bytes_scanned=0,
                        peak_rss_kib=_get_peak_rss_kib(),
                        top_events=(),
                        cascading_timeout_lines=(),
                        next_actions=(
                            f"Remote execution transport unavailable for target {target!r}; run triage directly on the host.",
                        ),
                        proc_audit=None,
                        remote_execution_guide=_REMOTE_GUIDE_TEXT,
                    )
                )

            effective_remote_path: str | None = (
                remote_path
                or (remote_files[0] if remote_files else "")
                or remote_root
                or None
            )
            payload: dict[str, Any] = {
                "path": effective_remote_path,
                "latest": latest,
                "window_sec": window_sec,
            }
            if remote_files:
                payload["files"] = remote_files
            if pid is not None:
                payload["pid"] = int(pid)
                if str(proc_root) != "/proc":
                    payload["proc_root"] = str(proc_root)
            remote_data = runner(target, build_remote_triage_script(), payload)
            return _decode_remote_triage_report(
                remote_data,
                include_guide=include_guide,
                explicit_paths=remote_files or ([effective_remote_path] if effective_remote_path else ()),
                requested_files=len(remote_files),
                pid=pid,
            )
        # Local path passed via positional target_spec
        local_path = Path(remote_path)
        if local_path.is_dir():
            root = local_path
        else:
            files = (*files, local_path)

    proc_audit = audit_proc_pid(pid, proc_root=proc_root) if pid is not None else None

    if text is not None:
        if not text.strip():
            raise ValueError("Empty log text provided for triage.")
        return triage_stream(
            text.splitlines(),
            source_name="<text>",
            include_guide=include_guide,
            proc_audit=proc_audit,
        )

    report, _, _ = _scan_log_files(
        [Path(path) for path in files],
        Path(root) if root is not None else None,
        latest=latest,
        window_sec=window_sec,
        executed_remotely=False,
        proc_audit=proc_audit,
        remote_execution_guide=_REMOTE_GUIDE_TEXT if include_guide or (not files and root is None) else None,
    )
    if root is not None and not files and report.files_scanned == 0 and not Path(root).exists():
        raise FileNotFoundError(f"Log root directory not found: {root}")
    return report


def verify_triage_payload_contract(report: TriageReport) -> None:
    """Validate frozen `TriageReport` contract invariants (raises ValueError on violation)."""
    if report.schema != "mindie-triage/2":
        raise ValueError(f"Unexpected schema: {report.schema!r}")
    if len(report.top_events) > MAX_TOP_EVENTS:
        raise ValueError(
            f"top_events length {len(report.top_events)} exceeds cap {MAX_TOP_EVENTS}"
        )
    if len(report.cascading_timeout_lines) > MAX_CASCADING_TIMEOUT_LINES:
        raise ValueError(
            f"cascading_timeout_lines length {len(report.cascading_timeout_lines)} "
            f"exceeds cap {MAX_CASCADING_TIMEOUT_LINES}"
        )
    if report.domain == "numeric_nan_or_precision":
        raise ValueError("Forbidden legacy dead domain 'numeric_nan_or_precision' emitted")
    valid_categories = set(MODEL_FAULT_CATEGORIES)
    if report.root_cause_category is not None and report.root_cause_category not in valid_categories:
        raise ValueError(f"Unknown root_cause_category: {report.root_cause_category!r}")
    for event in report.top_events:
        if event.category not in valid_categories:
            raise ValueError(f"Unknown finding category: {event.category!r}")
        if len(event.context_excerpt) > ROLLING_CONTEXT_WINDOW:
            raise ValueError(
                f"context_excerpt length {len(event.context_excerpt)} exceeds "
                f"rolling window {ROLLING_CONTEXT_WINDOW}"
            )
