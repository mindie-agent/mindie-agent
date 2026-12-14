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
rolling context window (<= 64 lines), covering Ascend runtime faults plus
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
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO, Literal

from mindie_agent.contracts.ascend_env import is_truthy
from mindie_agent.core.ascend_env import decode_proc_environ
from mindie_agent.core.cli_kit import truncate_utf8
from mindie_agent.core.outcome import EffectState, ExitCode, MindieCoreError
from mindie_agent.core.redact import (
    PemStreamState,
    redact_absolute_paths,
    redact_env_assignment,
    redact_local,
    redact_text_local,
)
from mindie_agent.debugger.api import ProcAuditSummary, TriageFinding, TriageReport
from mindie_agent.debugger.error_codes import (
    CANN_CODE_PREFIX_PATTERN,
    CANN_CODES,
    RTS_CODES,
    decode_cann_error_code,
    deduplicate_actions,
)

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
    "host_oom",
    "hccl_collective_timeout",
    "hccl_ep_buffer_too_small",
    "compiled_kernel_unpack_mismatch",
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
    "memory_allocation_failure",
    "stream_resource_exhaustion",
    "aicpu_exception",
    "model_execution_failure",
    "operator_input_validation",
    "unclassified_error",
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

_EP_WINDOW = _FaultRule(
    "hccl_ep_buffer_too_small", "critical", "expert_parallel_communication_capacity",
    re.compile(r"\bHCCL_BUFFSIZE_EP\s+is\s+too\s+small\b", re.IGNORECASE), False,
    (
        "Compare the required and actual EP window in bytes on each rank. Check the effective "
        "HCCL_BUFFSIZE_EP in MiB and available device memory before resizing or reducing the dispatch batch.",
        "Recheck the largest routed batch and confirm the assertion and downstream vector errors clear.",
    ),
)
_EP_BYTES = re.compile(
    r"\bNEEDED_HCCL_BUFFSIZE\s*=\s*([0-9]{1,20})\s+bytes,\s*"
    r"actual\s+CCL_BUFFSIZE\s*=\s*([0-9]{1,20})\s+bytes\b", re.IGNORECASE,
)
_KERNEL_UNPACK = _FaultRule(
    "compiled_kernel_unpack_mismatch", "error", "compiled_kernel_interface",
    re.compile(r"\bValueError:\s+(?:not enough|too many) values to unpack\b", re.IGNORECASE), False,
    (
        "Compare the generated kernel signature with the runtime arguments. Check graph identities "
        "and cache directories for independently compiled modules.",
        "Preserve the failing artifacts. Compare an isolated cold build with the same inputs before "
        "attributing the mismatch to cache reuse.",
    ),
)
_GENERATED_KERNEL = re.compile(r"""File\s+["']<string>["'],\s+line\s+\d+,\s+in\s+kernel\b""")
_IMPORT_PROBE = re.compile(r"^Module ([\w.]+) was found but failed to import$")
_MISSING_MODULE = re.compile(r"""^ModuleNotFoundError: No module named ['"]([\w.]+)['"]$""")

_FAULT_RULES: tuple[_FaultRule, ...] = (
    _EP_WINDOW,
    _KERNEL_UNPACK,
    _FaultRule(
        category="aicore_exception",
        severity="critical",
        domain="aicore_compute_or_memory_fault",
        pattern=re.compile(
            r"\b(?:AICORE_ERROR|ai[ _-]?core[ _-]+(?:exception|fault|error)|aicore_error_code|"
            r"(?:vector[ _-]+core|aivector)[ _-]+(?:exception|fault|error)|"
            r"aicore\s+kernel\s+execute\s+failed|"
            r"illegal\s+memory\s+access|UB\s+out\s+of\s+bounds|err_type\s*=\s*0x[0-9a-f]+)\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Decode AICore subunit (MTE1-3/VEC/CUBE/BIU/CCU/IFU/FIXP) and pinpoint the failing op in eager mode.",
            "Verify tensor shapes, out-of-bounds indices, and 32B UB alignment with `mindie-agent check checkpoint`.",
        ),
    ),
    _FaultRule(
        category="host_oom",
        severity="critical",
        domain="host_memory_exhaustion",
        pattern=re.compile(
            r"\b(?:(?:memory cgroup )?out of memory:\s*killed process\s+\d+|"
            r"(?:cpu|host)[\s-]+(?:device[\s-]+)?"
            r"(?:memory\s+exhausted|out\s+of\s+memory|oom|OutOfMemoryError))\b",
            re.IGNORECASE,
        ),
        is_timeout=False,
        next_actions=(
            "Inspect kernel OOM logs, process RSS, and cgroup memory limits.",
            "Reduce host memory usage or increase the workload's host memory limit.",
        ),
    ),
    _FaultRule(
        category="hbm_oom",
        severity="critical",
        domain="memory_hbm_exhaustion",
        pattern=re.compile(
            r"\b(?:EA0000|out\s+of\s+memory|rtMalloc\w*.*\b(?:failed|207001)|device\s+oom|"
            r"OutOfMemoryError|(?:HBM|device)\s+memory\s+exhausted|alloc\s+device\s+mem(?:ory)?\s+failed)\b",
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
            r"\b(?:EL0001|EL0002|EL0003|EL0005|EL0006|EI0002|EJ0001|"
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
            r"\b(?:graph\s+capture\s+failed|stream\s+capture\s+error|"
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
        category="operator_input_validation",
        severity="error",
        domain="operator_parameters",
        pattern=re.compile(r"\bCheckMlaAttrs\b.*|\bMLA\s+only\s+support\b", re.IGNORECASE),
        is_timeout=False,
        next_actions=(
            "Check the MLA query-to-KV head ratio reported by the operator against the supported ratios.",
            "Inspect model head counts and tensor-parallel partitioning for the failing rank.",
        ),
    ),
    _FaultRule(
        category="custom_op_abi_or_kernel_mismatch",
        severity="critical",
        domain="custom_operator_abi_or_compile",
        pattern=re.compile(
            r"\b(?:EZ3002|EZ3003|E80000|E80001|E80012|E30001|"
            r"undefined\s+symbol|ASCEND_CUSTOM_OPP_PATH.*\b(?:failed|error)|No\s+supported\s+op\s+kernel|"
            r"op_api/lib.*\b(?:not\s+found|cannot\s+open|failed)|tiling\s+failed)\b",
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
            r"(?:/dev/shm/hccl|\b(?:EngineCore\b.*\b(?:failed|error|died|crash)|shm_open|SIGBUS|shared\s+memory\s+bus\s+error|"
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
            r"non-finite\s+tensor|determinism\s+drift|numerical\s+overflow|detected\s+NaN)\b"
            r"|\b(?:[a-z][a-z0-9_]*_)?(?:nan|inf)(?:_count)?\s*[:=]\s*0*[1-9]\d*\b",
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
            r"\b(?:torchair\s+error|(?:vllm[_-]ascend|NPUWorker|NPUModelRunner|"
            r"npugraph_ex|CaMem\s+sleep).*\b(?:failed|error|exception|crash(?:ed)?))\b",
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
            r"\b(?:(?:mooncake|transfer_engine)\b.*\b(?:failed|failure|error|unreachable|timeout|refused)|"
            r"kv_transfer\s+failed|"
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
        pattern=re.compile(r"\btask\s+wait\s+timeout\b", re.IGNORECASE),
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
            r"\b(?:507001|EE8888|EZ9999|HBM\s+ECC|device\s+reset|"
            r"rtMemcpy\s+failed|driver\s+error)\b",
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

_TS_PLOG_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2})[- T](\d{2}:\d{2}:\d{2})(?:\.(\d{3}\.\d{3}|\d{1,6}))?"
)
_LOG_PREFIX = (
    rf"^\s*(?:\([^)\n]+\)\s*)?(?:{_TS_PLOG_RE.pattern}\s+)?"
    r"(?:\[rank(?:_id:\s*)?\d+\]\s*:?\s*)?"
)
_ERROR_LEVEL_RE = re.compile(
    r"\[(?:ERROR|FATAL|CRITICAL)\]"
    rf"|{_LOG_PREFIX}(?:(?:ERROR|FATAL|CRITICAL)(?=[:\s]|$)|[\w.]+(?:Error|Exception):)",
    re.IGNORECASE,
)
_UNCLASSIFIED = _FaultRule(
    "unclassified_error", "error", "unknown", _ERROR_LEVEL_RE, False,
    ("Inspect the original traceback and earlier events on the same rank.",),
)
_ALLOCATION = _FaultRule(
    "memory_allocation_failure", "error", "runtime_memory_allocation",
    re.compile(r"\brtMalloc\b|\balloc(?:ation|ate)\b", re.IGNORECASE), False, (),
)
_STREAM_RESOURCE = _FaultRule(
    "stream_resource_exhaustion", "error", "runtime_stream_resources",
    re.compile(r"\b(?:insufficient[_ ]stream[_ ]resources|stream resources (?:are )?insufficient)\b", re.IGNORECASE),
    False, (),
)
_AICPU = _FaultRule(
    "aicpu_exception", "critical", "aicpu_execution",
    re.compile(r"\bai[ _-]?cpu.*\b(?:exception|failed|error)\b", re.IGNORECASE),
    False, ("Inspect the AI CPU task log and the input metadata of the failing operator.",),
)
_MODEL_EXECUTE = _FaultRule(
    "model_execution_failure", "error", "runtime_model_execution",
    re.compile(r"\bmodel execute failed\b", re.IGNORECASE), False, (),
)
_FAULT_RULES += (_UNCLASSIFIED, _ALLOCATION, _STREAM_RESOURCE, _AICPU, _MODEL_EXECUTE)
_FAULT_RULE_BY_CATEGORY_SEVERITY = {(rule.category, rule.severity): rule for rule in _FAULT_RULES}
_RULE_BY_SYMBOL = {
    "ACL_ERROR_RT_MEMORY_ALLOCATION": _ALLOCATION,
    "ACL_ERROR_RT_DEVICE_OOM": _FAULT_RULE_BY_CATEGORY_SEVERITY["hbm_oom", "critical"],
    "ACL_ERROR_RT_NO_STREAM_RESOURCE": _STREAM_RESOURCE,
    "Insufficient_Stream_Resources": _STREAM_RESOURCE,
    "ACL_ERROR_RT_AICORE_EXCEPTION": _FAULT_RULE_BY_CATEGORY_SEVERITY["aicore_exception", "critical"],
    "ACL_ERROR_RT_VECTOR_CORE_EXCEPTION": _FAULT_RULE_BY_CATEGORY_SEVERITY["aicore_exception", "critical"],
    "ACL_ERROR_RT_AICPU_EXCEPTION": _AICPU,
    "ACL_ERROR_RT_TASK_TYPE_NOT_SUPPORT": _FAULT_RULE_BY_CATEGORY_SEVERITY["aclgraph_capture_or_replay_fault", "error"],
    "ACL_ERROR_RT_STREAM_CAPTURE_INVALIDATED": _FAULT_RULE_BY_CATEGORY_SEVERITY["aclgraph_capture_or_replay_fault", "error"],
    "ACL_ERROR_RT_MODEL_EXECUTE": _MODEL_EXECUTE,
    "ACL_ERROR_RT_DRV_INTERNAL_ERROR": _FAULT_RULE_BY_CATEGORY_SEVERITY["device_hardware_or_driver_fault", "critical"],
    "ACLNN_ERR_PARAM_NULLPTR": _FAULT_RULE_BY_CATEGORY_SEVERITY["operator_input_validation", "error"],
}

_CANN_OR_RTS_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    rf"(ERR99999|(?:{CANN_CODE_PREFIX_PATTERN})(?=[0-9A-Za-z]*\d)[0-9A-Za-z]{{4}}"
    r"|(?:107|161|207|507|561)\d{3})"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_LOG_HEADER_PREFIX = (
    r"(?:\[(?:ERROR|FATAL|CRITICAL|WARNING|WARN|INFO|DEBUG|EVENT)\]\s+[\w-]+|(?-i:\b[A-Z][A-Z0-9_-]*))"
    r"\(\s*(\d+)\s*,"
)
_LOG_PROCESS_THREAD_ID_RE = re.compile(
    _LOG_HEADER_PREFIX + r"(?:\s*\d+\b)?"
    + r"|\b(?:out of memory:\s*killed process\s+)\d+\b"
    r"|\[[^\]\s]+:\d+\]\d+\b"
    r"""|\b(?:ppid|pid|tid|(?:process|thread)[_ -]?id)["']?\s*(?:[:=]\s*|\s+)["']?\d+\b""",
    re.IGNORECASE,
)
_HEADER_IDS_RE = re.compile(_LOG_HEADER_PREFIX + r"(?:\s*(\d+)\b)?", re.I)
_LINE_PID_RE = re.compile(
    r"""\b(?:pid|process[_ -]?id)["']?\s*(?:[:=]\s*|\s+)["']?(\d+)\b"""
    r"|\bout of memory:\s*killed process\s+(\d+)\b", re.I,
)
_LINE_TID_RE = re.compile(
    r"""\b(?:tid|thread[_ -]?id)["']?\s*(?:[:=]\s*|\s+)["']?(\d+)\b"""
    r"|\[[^\]\s]+:\d+\](\d+)\b",
    re.I,
)
_PLOG_PID_RE = re.compile(r"^plog-(\d+)(?=[._-]|$)", re.I)
_GENERIC_WRAPPER_CODES: frozenset[str] = frozenset(
    {"EZ9999", "EH9999", "EE8888", "EE9999", "E19999", "ERR99999", "507011", "507903"}
)
_INFO_LINE_RE = re.compile(rf"{_LOG_PREFIX}(?:\[INFO\]|INFO\b)\s", re.IGNORECASE)
_HCCL_TIMEOUT_INTERVAL_RE = re.compile(
    r"\btimeout interval of the HCCL operator is\s+\d+\s*s(?:econds)?\b",
    re.IGNORECASE,
)
_FLA_OPP_WARNING_RE = re.compile(
    r"^(?=.*\bfla_npu(?:\b|_))(?=.*\bASCEND_CUSTOM_OPP_PATH\b).*\bRuntimeWarning:",
    re.IGNORECASE,
)
_RANK_LINE_RE = re.compile(
    r"(?:\[rank(?:_id:\s*)?(\d+)\]|rank[_ ]?(?:id)?\s*[=:]\s*(\d+))",
    re.IGNORECASE,
)
_RANK_FILE_RE = re.compile(r"rank[_-]?(\d+)", re.IGNORECASE)
_SUBUNIT_NAME_RE = re.compile(r"\b(MTE[123]?|VEC|CUBE|BIU|CCU|IFU|FIXP|aivector|vector[ _-]+core)\b", re.IGNORECASE)
_SUBUNIT_HEX_RE = re.compile(
    r"(?:err_type|aicore_error_code|err_info)\s*[=:]\s*0x([0-9a-fA-F]+)",
    re.IGNORECASE,
)
_CORE_DETAIL_RE = re.compile(
    r"\b(?:PrintCoreInfo|CheckSmmuFault|PrintErrorInfoForDavinciTask|fault\s+kernel_name)\b", re.IGNORECASE,
)
_CORE_OPERATOR_RE = re.compile(r"\b(?:op(?:name)?|kernel[_ ]?name)\s*[:=]", re.IGNORECASE)
_TIMEOUT_LINE_RE = re.compile(
    r"\b(?:EL0004|EI0001|EI0004|561\d{3}|HCCL_EXEC_TIMEOUT|notify\s+wait\s+timeout|timeout)\b",
    re.IGNORECASE,
)
_ANY_FAULT_OR_TIMEOUT_RE = re.compile(
    "|".join(f"(?:{rule.pattern.pattern})" for rule in _FAULT_RULES)
    + f"|(?:{_TIMEOUT_LINE_RE.pattern})|(?:{_CANN_OR_RTS_CODE_RE.pattern})"
    + f"|(?:{_SUBUNIT_NAME_RE.pattern})|(?:{_CORE_DETAIL_RE.pattern})",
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
_WIN_PATH_IN_TEXT_RE = re.compile(r"[A-Za-z]:[/\\]|\\{2,}")

RemoteTriageRunner = Callable[[str, str, dict[str, Any]], Mapping[str, Any]]


_TASK_RE = re.compile(r"\btask(?:[ _]?id)\s*(?:[=:]|\[)\s*(\d+)", re.IGNORECASE)
_STREAM_RE = re.compile(r"\bstream(?:[ _]?id)\s*(?:[=:]|\[)\s*(\d+)", re.IGNORECASE)
_DEVICE_ID_RE = re.compile(r"\bdevice[_ ]?id\s*[=:]\s*(\d+)", re.IGNORECASE)
_CORE_CONTEXT_LINES = 4


def _code_rule(code: str) -> _FaultRule | None:
    if code == "EJ0001":
        return _FAULT_RULE_BY_CATEGORY_SEVERITY["hccl_transport_or_init_error", "critical"]
    spec = RTS_CODES.get(code) or CANN_CODES.get(code)
    return _RULE_BY_SYMBOL.get(spec.symbol) if spec and spec.symbol else None


def _code_priority(code: str) -> int:
    grounded = _code_rule(code) is not None
    if code in _GENERIC_WRAPPER_CODES:
        return 2 if grounded else 3
    return 0 if grounded else 1


def _generated_kernel_frame(frame: str, error: str) -> bool:
    """Join only adjacent records from the same worker in a merged traceback."""
    if not _GENERATED_KERNEL.search(frame):
        return False
    return (
        _LINE_PID_RE.findall(frame) == _LINE_PID_RE.findall(error)
        and _RANK_LINE_RE.findall(frame) == _RANK_LINE_RE.findall(error)
    )


def _optional_import_probe(context: deque[str]) -> bool:
    """A dependency discovery probe can report an absent optional module."""
    missing = _MISSING_MODULE.fullmatch(context[-1])
    if not missing:
        return False
    # Keep standalone failures and real application imports visible. Only
    # exclude the matched capability probe's own short lookup traceback.
    frames = list(context)[-9:-1]
    discovery = False
    while frames:
        line = frames.pop()
        if line == "Traceback (most recent call last):" and frames and discovery:
            probe = _IMPORT_PROBE.fullmatch(frames[-1])
            return bool(probe and (probe[1] == missing[1] or probe[1].startswith(missing[1] + ".")))
        if not line.startswith(" "):
            break
        if "in _has_module" in line or "importlib.util.find_spec(" in line:
            discovery = True
    return False


def _ep_evidence(line: str) -> str:
    """Preserve the diagnostic tail of an assertion with a long C++ signature."""
    match = _EP_BYTES.search(line)
    if not match:
        return "HCCL_BUFFSIZE_EP is too small"
    needed, actual = map(int, match.groups())
    mib = 1 << 20
    return (
        f"HCCL_BUFFSIZE_EP needs {needed} bytes (minimum {(needed + mib - 1) // mib} MiB), "
        f"actual {actual} bytes"
    )


def _select_rule(
    line: str, codes: tuple[str, ...], *, is_info: bool, generated_kernel: bool = False,
) -> _FaultRule | None:
    # Concrete text evidence takes precedence over a generic runtime wrapper.
    rule = next(
        (r for r in _FAULT_RULES
         if r not in (_UNCLASSIFIED, _ALLOCATION)
         and (r is not _KERNEL_UNPACK or generated_kernel) and r.pattern.search(line)),
        None,
    )
    code_rule = _code_rule(codes[0]) if codes and not is_info else None
    if rule is _EP_WINDOW or (rule is not None and rule.category == "host_oom"):
        return rule
    if code_rule is not None:
        if code_rule is _ALLOCATION and rule is not None and rule.category == "hbm_oom":
            return rule
        if codes[0] not in _GENERIC_WRAPPER_CODES or rule is None:
            return code_rule
    if rule is not None:
        return rule
    if _ERROR_LEVEL_RE.search(line) or (not is_info and any(code in RTS_CODES or code in CANN_CODES for code in codes)):
        return _UNCLASSIFIED
    return None


@dataclass(frozen=True, slots=True)
class _CoreEvent:
    finding: TriageFinding
    timestamp_order: float
    last_line: int
    task: str | None
    stream: str | None
    device: str | None

    def joins(
        self, line: int, timestamp_order: float, rank: int | None, task: str | None, stream: str | None,
        device: str | None,
    ) -> bool:
        return (
            line - self.last_line <= _CORE_CONTEXT_LINES
            and line - self.finding.line_number < ROLLING_CONTEXT_WINDOW
            and (
                _NO_TS_ORD in (timestamp_order, self.timestamp_order)
                or abs(timestamp_order - self.timestamp_order) <= 1
            )
            and (rank is None or self.finding.rank_id is None or rank == self.finding.rank_id)
            and (task is None or self.task is None or task == self.task)
            and (stream is None or self.stream is None or stream == self.stream)
            and (device is None or self.device is None or device == self.device)
        )


def _extend_core_excerpt(excerpt: tuple[str, ...], line: str) -> tuple[str, ...]:
    lines = (*excerpt, line)
    if len(lines) <= MAX_CONTEXT_EXCERPT_LINES:
        return lines

    def importance(index: int) -> tuple[int, int]:
        text = lines[index]
        for priority, pattern in enumerate((_CORE_OPERATOR_RE, _TASK_RE, _SUBUNIT_NAME_RE, _CANN_OR_RTS_CODE_RE)):
            if pattern.search(text):
                return priority, -index
        return 4, -index

    retained = sorted(sorted(range(len(lines)), key=importance)[:MAX_CONTEXT_EXCERPT_LINES])
    return tuple(lines[index] for index in retained)


def _redact_windows_paths(text: str, *, whole_value: bool = False) -> str:
    if _WIN_PATH_IN_TEXT_RE.search(text):
        return redact_absolute_paths(text, "[REDACTED:PATH]", whole_value=whole_value)
    return text


def _redact_triage_text(text: str) -> str:
    return redact_text_local(_redact_windows_paths(text))


def _redact_optional_triage_text(text: str | None) -> str | None:
    return _redact_triage_text(text) if text is not None else None


def _redact_excerpt(lines: Sequence[str]) -> tuple[str, ...]:
    if not lines:
        return ()
    state: PemStreamState | None = None
    out: list[str] = []
    for line in lines:
        res, state = redact_local(_redact_windows_paths(line), pem_state=state)
        out.append(res.redacted_text)
    return tuple(out)


def _redact_proc_audit(audit: ProcAuditSummary | None) -> ProcAuditSummary | None:
    if audit is None:
        return None
    return ProcAuditSummary(
        pid=audit.pid,
        ascend_env=tuple(
            (key, redact_env_assignment(key, _redact_windows_paths(value, whole_value=True)))
            for key, value in audit.ascend_env
        ),
        env_drift_warnings=tuple(_redact_triage_text(w) for w in audit.env_drift_warnings),
        loaded_ascend_libs=tuple(
            redact_text_local(_redact_windows_paths(p, whole_value=True)) for p in audit.loaded_ascend_libs
        ),
        environ_truncated=audit.environ_truncated,
        maps_truncated=audit.maps_truncated,
    )


def redact_triage_report(report: TriageReport) -> TriageReport:
    """Scrub Windows paths and run local redaction across all report text."""
    red_events = tuple(
        TriageFinding(
            rank_id=ev.rank_id,
            timestamp=_redact_optional_triage_text(ev.timestamp),
            category=ev.category,
            severity=ev.severity,
            error_code=_redact_optional_triage_text(ev.error_code),
            aicore_subunit=_redact_optional_triage_text(ev.aicore_subunit),
            source_file=redact_text_local(_redact_windows_paths(ev.source_file, whole_value=True)),
            line_number=ev.line_number,
            summary=_redact_triage_text(ev.summary),
            context_excerpt=_redact_excerpt(ev.context_excerpt),
        )
        for ev in report.top_events
    )
    return TriageReport(
        schema=report.schema,
        status=report.status,
        executed_remotely=report.executed_remotely,
        root_cause_category=report.root_cause_category,
        root_cause_code=_redact_optional_triage_text(report.root_cause_code),
        root_cause_rank=report.root_cause_rank,
        root_cause_timestamp=_redact_optional_triage_text(report.root_cause_timestamp),
        domain=report.domain,
        files_scanned=report.files_scanned,
        bytes_scanned=report.bytes_scanned,
        peak_rss_kib=report.peak_rss_kib,
        top_events=red_events,
        cascading_timeout_lines=tuple(_redact_triage_text(ln) for ln in report.cascading_timeout_lines),
        next_actions=tuple(_redact_triage_text(act) for act in report.next_actions),
        proc_audit=_redact_proc_audit(report.proc_audit),
        remote_execution_guide=_redact_optional_triage_text(report.remote_execution_guide),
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
    frac_str = "." + frac.replace(".", "") if frac else ""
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
    names = tuple(match[1].upper() for match in _SUBUNIT_NAME_RE.finditer(line))
    if names:
        return "/".join(dict.fromkeys(
            "VEC" if unit == "AIVECTOR" or unit.startswith("VECTOR") else unit for unit in names
        ))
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
    tid: int | None = None,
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
    acc = _StreamingTriageAccumulator(pid=proc_audit.pid if proc_audit else None, tid=tid)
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
        "_pid",
        "_tid",
        "_heap",
        "_timeout_buf",
        "_seq",
        "_earliest_non_timeout_ts",
        "_bytes_scanned",
        "_files_scanned",
    )

    def __init__(self, *, pid: int | None = None, tid: int | None = None) -> None:
        self._pid = _positive_log_id(pid, "pid")
        self._tid = _positive_log_id(tid, "tid")
        self._heap: list[tuple[int, int, float, int, TriageFinding]] = []
        self._timeout_buf: list[tuple[float, int, str]] = []
        self._seq: int = 0
        self._earliest_non_timeout_ts: float | None = None
        self._bytes_scanned: int = 0
        self._files_scanned: int = 0

    def _push_finding(self, finding: TriageFinding, ts_ord: float) -> None:
        severity = _SEVERITY_PRIORITY[finding.severity]
        rule = _FAULT_RULE_BY_CATEGORY_SEVERITY[finding.category, finding.severity]
        origin = 0
        wrapper_category = finding.category in {
            "device_hardware_or_driver_fault", "aclgraph_capture_or_replay_fault",
            "unclassified_error",
        }
        if (
            rule.is_timeout or finding.category == "model_execution_failure"
            or (wrapper_category and finding.error_code in _GENERIC_WRAPPER_CODES)
        ):
            origin = 2
        elif rule is _UNCLASSIFIED:
            origin = 1
        self._seq += 1
        entry = (-origin, -severity, -ts_ord, -self._seq, finding)
        if len(self._heap) < MAX_TOP_EVENTS:
            heapq.heappush(self._heap, entry)
        elif entry > self._heap[0]:
            heapq.heapreplace(self._heap, entry)

    def feed_source(self, source_name: str, lines: Iterable[tuple[int, str, int]]) -> None:
        file_rank = _infer_rank_from_path(source_name)
        file_pid = _PLOG_PID_RE.match(source_name) if self._pid is not None else None
        source_name = _redact_windows_paths(source_name, whole_value=True)
        rolling_ctx: deque[str] = deque(maxlen=ROLLING_CONTEXT_WINDOW)
        pem_state = PemStreamState()
        pending: _CoreEvent | None = None
        last_ep: tuple[int | None, str] | None = None

        for lineno, line, nbytes in lines:
            self._bytes_scanned += nbytes
            if (self._pid is not None or self._tid is not None) and not self._matches_scope(line, file_pid):
                continue
            was_in_pem = pem_state.in_pem_block
            if was_in_pem or "-----" in line:
                redact_chunk = (
                    line
                    if (was_in_pem or line.endswith(("\n", "\r")))
                    else f"{line}\n"
                )
                red_res, pem_state = redact_local(redact_chunk, pem_state=pem_state)
                sanitized_line = red_res.redacted_text
            else:
                sanitized_line = line
            # Mask paths before truncation can split a username or leave a partial filename.
            path_scrubbed_line = _redact_windows_paths(sanitized_line)
            short_line = truncate_utf8(path_scrubbed_line, MAX_LINE_BYTES, strip_newline=True)
            if not short_line and (was_in_pem or pem_state.in_pem_block):
                continue
            rolling_ctx.append(short_line)

            if _ANY_FAULT_OR_TIMEOUT_RE.search(sanitized_line) is None:
                continue

            if _FLA_OPP_WARNING_RE.search(sanitized_line):
                continue
            if short_line.startswith("ModuleNotFoundError:") and _optional_import_probe(rolling_ctx):
                continue

            is_info = _INFO_LINE_RE.match(sanitized_line) is not None
            if not (was_in_pem or "-----" in line):
                sanitized_line = redact_text_local(sanitized_line)
                report_line = redact_text_local(path_scrubbed_line) if path_scrubbed_line != line else sanitized_line
                short_line = truncate_utf8(report_line, MAX_LINE_BYTES, strip_newline=True)
                rolling_ctx[-1] = short_line

            signal_line = _HCCL_TIMEOUT_INTERVAL_RE.sub("", sanitized_line) if is_info else sanitized_line
            code_text = _LOG_PROCESS_THREAD_ID_RE.sub(" ", signal_line)
            codes = tuple(dict.fromkeys(match[1].upper() for match in _CANN_OR_RTS_CODE_RE.finditer(code_text)))
            codes = tuple(sorted(codes, key=_code_priority))
            generated = (
                len(rolling_ctx) > 1 and _KERNEL_UNPACK.pattern.search(signal_line) is not None
                and _generated_kernel_frame(rolling_ctx[-2], signal_line)
            )
            matched_rule = _select_rule(signal_line, codes, is_info=is_info, generated_kernel=generated)
            rank_id = _infer_rank(sanitized_line, file_rank)
            ts_str, ts_ord = _parse_timestamp(sanitized_line)
            task_match = _TASK_RE.search(signal_line)
            stream_match = _STREAM_RE.search(signal_line)
            task = task_match[1] if task_match else None
            stream = stream_match[1] if stream_match else None
            device_match = _DEVICE_ID_RE.search(signal_line)
            device = device_match[1] if device_match else None
            subunit = decode_aicore_subunit(signal_line)
            is_core = matched_rule is not None and matched_rule.category == "aicore_exception"
            if matched_rule is _EP_WINDOW:
                # Byte counts can resemble six-digit RTS codes. One kernel can
                # print the identical assertion on every vector block.
                short_line = _ep_evidence(signal_line)
                codes = ()
                rolling_ctx[-1] = short_line
                if last_ep == (rank_id, short_line):
                    continue
                last_ep = (rank_id, short_line)
            elif (is_core and last_ep is not None and last_ep[0] in (None, rank_id)
                  and (not codes or codes[0] == "507035" or codes[0] in _GENERIC_WRAPPER_CODES)):
                # Device assertions often have no clock. Keep a subsequent
                # vector wrapper from jumping ahead solely because it has one.
                ts_ord = _NO_TS_ORD

            if pending is not None:
                is_detail = matched_rule in (None, _UNCLASSIFIED) and (
                    subunit is not None or _CORE_DETAIL_RE.search(signal_line) is not None
                )
                if (is_core or is_detail) and pending.joins(lineno, ts_ord, rank_id, task, stream, device):
                    previous = pending.finding
                    units = tuple(dict.fromkeys(
                        unit for value in (previous.aicore_subunit, subunit) if value for unit in value.split("/")
                    ))
                    error_code = previous.error_code
                    if codes and (error_code is None or _code_priority(codes[0]) < _code_priority(error_code)):
                        error_code = codes[0]
                    merged = replace(
                        previous,
                        rank_id=previous.rank_id if previous.rank_id is not None else rank_id,
                        error_code=error_code,
                        aicore_subunit="/".join(units) if units else None,
                        context_excerpt=_extend_core_excerpt(previous.context_excerpt, short_line),
                    )
                    pending = _CoreEvent(
                        merged, pending.timestamp_order, lineno, pending.task or task, pending.stream or stream,
                        pending.device or device,
                    )
                    continue
                if matched_rule is not None or lineno - pending.last_line > _CORE_CONTEXT_LINES:
                    self._push_finding(pending.finding, pending.timestamp_order)
                    pending = None

            is_timeout = (
                (matched_rule is not None and matched_rule.is_timeout)
                or _TIMEOUT_LINE_RE.search(signal_line) is not None
            )
            if is_timeout and len(self._timeout_buf) < MAX_CASCADING_TIMEOUT_LINES * 2:
                prefix = f"[rank_id: {rank_id}] " if rank_id is not None else ""
                formatted = truncate_utf8(
                    f"{prefix}{source_name}:{lineno}: {short_line}",
                    MAX_CASCADING_LINE_BYTES,
                    strip_newline=True,
                )
                self._timeout_buf.append((ts_ord, self._seq, formatted))
            if matched_rule is None:
                continue
            if not is_timeout and matched_rule.severity != "warning" and (
                self._earliest_non_timeout_ts is None or ts_ord < self._earliest_non_timeout_ts
            ):
                self._earliest_non_timeout_ts = ts_ord

            excerpt = tuple(list(rolling_ctx)[-MAX_CONTEXT_EXCERPT_LINES:])
            rank_tag = f"[rank_id: {rank_id}] " if rank_id is not None else ""
            finding = TriageFinding(
                rank_id=rank_id,
                timestamp=ts_str,
                category=matched_rule.category,
                severity=matched_rule.severity,
                error_code=codes[0] if codes else None,
                aicore_subunit=subunit if is_core else None,
                source_file=source_name,
                line_number=lineno,
                summary=truncate_utf8(f"{rank_tag}{short_line}", 240, strip_newline=True),
                context_excerpt=excerpt,
            )
            if is_core:
                pending = _CoreEvent(finding, ts_ord, lineno, task, stream, device)
            else:
                self._push_finding(finding, ts_ord)

        if pending is not None:
            self._push_finding(pending.finding, pending.timestamp_order)
        self._files_scanned += 1

    def _matches_scope(self, line: str, file_pid: re.Match[str] | None) -> bool:
        header = _HEADER_IDS_RE.search(line)
        pids = {int(match[1] or match[2]) for match in _LINE_PID_RE.finditer(line)}
        tids = {int(match[1] or match[2]) for match in _LINE_TID_RE.finditer(line)}
        if header:
            pids.add(int(header[1]))
            if header[2]:
                tids.add(int(header[2]))
        if not pids and file_pid:
            pids.add(int(file_pid[1]))
        return (self._pid is None or pids == {self._pid}) and (self._tid is None or tids == {self._tid})

    def build_report(
        self,
        *,
        executed_remotely: bool = False,
        proc_audit: ProcAuditSummary | None = None,
        remote_execution_guide: str | None = None,
        scan_failures: Sequence[str] = (),
    ) -> TriageReport:
        ranked = sorted(self._heap, key=lambda item: item[:4], reverse=True)
        top_events = tuple(item[4] for item in ranked)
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
        root_cause_code = primary.error_code
        if root_cause_code is None and primary.category == "hccl_transport_or_init_error":
            # Link-ready/socket-failed is the originating observation; the adjacent
            # socket error can supply its diagnostic code without changing the origin.
            root_cause_code = next((
                event.error_code for event in top_events
                if event.category == primary.category and event.rank_id == primary.rank_id
                and event.source_file == primary.source_file and event.error_code == "EI0006"
                and 0 < event.line_number - primary.line_number <= _CORE_CONTEXT_LINES
            ), None)
        primary_rule = _FAULT_RULE_BY_CATEGORY_SEVERITY[(primary.category, primary.severity)]
        actions: list[str] = [coverage_action] if coverage_action else []
        if primary.category == "operator_input_validation" and root_cause_code != "161001":
            actions.extend(primary_rule.next_actions)
        if root_cause_code:
            decoded = decode_cann_error_code(root_cause_code)
            actions.extend(decoded.next_actions)
        if primary.category != "operator_input_validation":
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
    tid: int | None = None,
) -> TriageReport:
    """Stream-triage an iterable of text lines in O(1) memory."""
    acc = _StreamingTriageAccumulator(pid=proc_audit.pid if proc_audit else None, tid=tid)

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
    tid: int | None = None,
) -> TriageReport:
    """Stream-triage a text stream (e.g. `sys.stdin`) with a strict `max_bytes` (4 MiB) cap (`PERF-028`)."""
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be > 0, got {max_bytes}")

    acc = _StreamingTriageAccumulator(pid=proc_audit.pid if proc_audit else None, tid=tid)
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
        tid=payload.get("tid"),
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
            _redact_triage_text(f"No remote log files could be opened at {paths}."),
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


def _positive_log_id(value: int | None, name: str) -> int | None:
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def triage_ascend_plog(
    *,
    target_spec: str | None = None,
    files: Sequence[Path | str] = (),
    root: Path | str | None = None,
    text: str | None = None,
    pid: int | None = None,
    tid: int | None = None,
    latest: int = DEFAULT_LATEST_FILES,
    window_sec: int = DEFAULT_WINDOW_SEC,
    include_guide: bool = False,
    proc_root: Path | str = "/proc",
    remote_runner: RemoteTriageRunner | None = None,
) -> TriageReport:
    """Run O(1)-memory streaming fault triage over remote target, files, root dir, or text."""
    _positive_log_id(pid, "pid")
    _positive_log_id(tid, "tid")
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
            if tid is not None:
                payload["tid"] = tid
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
            tid=tid,
        )

    report, _, _ = _scan_log_files(
        [Path(path) for path in files],
        Path(root) if root is not None else None,
        latest=latest,
        window_sec=window_sec,
        executed_remotely=False,
        proc_audit=proc_audit,
        tid=tid,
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
