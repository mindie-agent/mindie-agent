# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ascend fault triage, precision localization, and ACLGraph debugging public exports.

[Role] Pure PEP 562 lazy public export facade for `mindie_agent.debugger` (`PERF-009`).
Exposes both control-plane and device/precision primitives strictly on attribute access so
`import mindie_agent.debugger` imports ZERO submodules and ZERO `torch`/`torch_npu`.
[Invariants]
- Strictly zero `torch` / `torch_npu` imports and zero eager submodule imports on bare import.
- Exports `resolve_healing_frontier` and `views_overlap` via lazy PEP 562 dispatch.
- Physically excludes dropped legacy symbols (zero `ACLGraphVllmInspector`).
[Timeouts & Locks] Remote source is bundled only when a remote debugger command requests it.
[Side-Effect Policy] Lazy submodule import only when an explicit exported attribute is accessed.
"""

from __future__ import annotations

import importlib
from typing import Any

# Complete PEP 562 lazy-load map (ZERO eager submodule imports on bare package import).
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # api.py
    "ACLGraphLayerDiff": ("mindie_agent.debugger.api", "ACLGraphLayerDiff"),
    "ACLGraphReport": ("mindie_agent.debugger.api", "ACLGraphReport"),
    "ACLGraphViolation": ("mindie_agent.debugger.api", "ACLGraphViolation"),
    "CapsuleBlobKind": ("mindie_agent.debugger.api", "CapsuleBlobKind"),
    "CapsuleBlobRef": ("mindie_agent.debugger.api", "CapsuleBlobRef"),
    "CapsuleCompression": ("mindie_agent.debugger.api", "CapsuleCompression"),
    "CapsuleTensorEntry": ("mindie_agent.debugger.api", "CapsuleTensorEntry"),
    "ErrorCodeDecodeResult": ("mindie_agent.debugger.api", "ErrorCodeDecodeResult"),
    "FaultAddressKind": ("mindie_agent.debugger.exception_dump", "FaultAddressKind"),
    "FaultDiagnosisReport": ("mindie_agent.debugger.exception_dump", "FaultDiagnosisReport"),
    "FaultDiagnosisStatus": ("mindie_agent.debugger.exception_dump", "FaultDiagnosisStatus"),
    "FaultPcRecord": ("mindie_agent.debugger.exception_dump", "FaultPcRecord"),
    "FindingSeverity": ("mindie_agent.contracts.sanitizer", "FindingSeverity"),
    "MemoryBoundaryClassification": ("mindie_agent.contracts.sanitizer", "MemoryBoundaryClassification"),
    "MemoryBoundaryTier": ("mindie_agent.contracts.sanitizer", "MemoryBoundaryTier"),
    "classify_memory_access_boundary": ("mindie_agent.contracts.sanitizer", "classify_memory_access_boundary"),
    "Fp32ReferenceReport": ("mindie_agent.debugger.api", "Fp32ReferenceReport"),
    "LockstepModuleDiff": ("mindie_agent.debugger.api", "LockstepModuleDiff"),
    "LockstepReport": ("mindie_agent.debugger.api", "LockstepReport"),
    "NumericIssueKind": ("mindie_agent.debugger.api", "NumericIssueKind"),
    "ProcAuditSummary": ("mindie_agent.debugger.api", "ProcAuditSummary"),
    "SANITIZER_REPORT_SCHEMA": ("mindie_agent.contracts.sanitizer", "SANITIZER_REPORT_SCHEMA"),
    "SafeCapsuleManifest": ("mindie_agent.debugger.api", "SafeCapsuleManifest"),
    "SanitizerBackend": ("mindie_agent.contracts.sanitizer", "SanitizerBackend"),
    "SanitizerCapabilityProbe": ("mindie_agent.contracts.sanitizer", "SanitizerCapabilityProbe"),
    "SanitizerExecutionMode": ("mindie_agent.contracts.sanitizer", "SanitizerExecutionMode"),
    "SanitizerFinding": ("mindie_agent.contracts.sanitizer", "SanitizerFinding"),
    "SanitizerImageIdentity": ("mindie_agent.contracts.sanitizer", "SanitizerImageIdentity"),
    "SanitizerRunReport": ("mindie_agent.contracts.sanitizer", "SanitizerRunReport"),
    "SanitizerTool": ("mindie_agent.contracts.sanitizer", "SanitizerTool"),
    "SymbolSourceKind": ("mindie_agent.debugger.exception_dump", "SymbolSourceKind"),
    "SymbolizeStatus": ("mindie_agent.debugger.exception_dump", "SymbolizeStatus"),
    "SymbolizedCandidate": ("mindie_agent.debugger.exception_dump", "SymbolizedCandidate"),
    "SymbolizedFault": ("mindie_agent.debugger.exception_dump", "SymbolizedFault"),
    "SymbolizedFrame": ("mindie_agent.debugger.exception_dump", "SymbolizedFrame"),
    "TriageFinding": ("mindie_agent.debugger.api", "TriageFinding"),
    "TriageReport": ("mindie_agent.debugger.api", "TriageReport"),
    "UnusedSlotStatus": ("mindie_agent.debugger.api", "UnusedSlotStatus"),
    "WatchpointDiff": ("mindie_agent.debugger.api", "WatchpointDiff"),
    # cli.py
    "ResolvedExceptionRequest": ("mindie_agent.debugger.cli", "ResolvedExceptionRequest"),
    "ResolvedSanitizeRequest": ("mindie_agent.debugger.cli", "ResolvedSanitizeRequest"),
    "cmd_compare_traces": ("mindie_agent.debugger.cli", "cmd_compare_traces"),
    "cmd_decode_code": ("mindie_agent.debugger.cli", "cmd_decode_code"),
    "cmd_exception": ("mindie_agent.debugger.cli", "cmd_exception"),
    "cmd_sanitize": ("mindie_agent.debugger.cli", "cmd_sanitize"),
    "cmd_slim_moe": ("mindie_agent.debugger.cli", "cmd_slim_moe"),
    "cmd_triage": ("mindie_agent.debugger.cli", "cmd_triage"),
    "cmd_watch": ("mindie_agent.debugger.cli", "cmd_watch"),
    "main": ("mindie_agent.debugger.cli", "main"),
    "resolve_exception_request": ("mindie_agent.debugger.cli", "resolve_exception_request"),
    "resolve_sanitize_request": ("mindie_agent.debugger.cli", "resolve_sanitize_request"),
    # exception_dump.py
    "PcSourceMapper": ("mindie_agent.debugger.exception_dump", "PcSourceMapper"),
    "RegisterArchitecture": ("mindie_agent.debugger.exception_dump", "RegisterArchitecture"),
    "RegisterDecodeResult": ("mindie_agent.debugger.exception_dump", "RegisterDecodeResult"),
    "decode_exception_registers": ("mindie_agent.debugger.exception_dump", "decode_exception_registers"),
    "diagnose_fault_log": ("mindie_agent.debugger.exception_dump", "diagnose_fault_log"),
    "diagnose_fault_log_file": ("mindie_agent.debugger.exception_dump", "diagnose_fault_log_file"),
    "extract_fault_pcs": ("mindie_agent.debugger.exception_dump", "extract_fault_pcs"),
    "find_text_base_offset": ("mindie_agent.debugger.exception_dump", "find_text_base_offset"),
    "parse_llvm_symbolizer_json": ("mindie_agent.debugger.exception_dump", "parse_llvm_symbolizer_json"),
    "symbolize_device_fault": ("mindie_agent.debugger.exception_dump", "symbolize_device_fault"),
    "symbolize_pcs": ("mindie_agent.debugger.exception_dump", "symbolize_pcs"),
    # sanitize.py
    "SanitizerRunConfig": ("mindie_agent.debugger.sanitize", "SanitizerRunConfig"),
    "load_and_reparse_sanitizer_report": ("mindie_agent.debugger.sanitize", "load_and_reparse_sanitizer_report"),
    "parse_direct_elf_sanitizer_log": ("mindie_agent.debugger.sanitize", "parse_direct_elf_sanitizer_log"),
    "parse_mssanitizer_output": ("mindie_agent.debugger.sanitize", "parse_mssanitizer_output"),
    "parse_npu_check_output": ("mindie_agent.debugger.sanitize", "parse_npu_check_output"),
    "probe_sanitizer_capability": ("mindie_agent.debugger.sanitize", "probe_sanitizer_capability"),
    "run_isolated_sanitizer": ("mindie_agent.debugger.sanitize", "run_isolated_sanitizer"),
    "symbolize_findings": ("mindie_agent.debugger.sanitize", "symbolize_findings"),
    # error_codes.py
    "CANN_CODES": ("mindie_agent.debugger.error_codes", "CANN_CODES"),
    "RTS_CODES": ("mindie_agent.debugger.error_codes", "RTS_CODES"),
    "ErrorCodeSpec": ("mindie_agent.debugger.error_codes", "ErrorCodeSpec"),
    "decode_cann_error_code": ("mindie_agent.debugger.error_codes", "decode_cann_error_code"),
    "deduplicate_actions": ("mindie_agent.debugger.error_codes", "deduplicate_actions"),
    # slim_moe.py
    "SlimMoeReport": ("mindie_agent.debugger.slim_moe", "SlimMoeReport"),
    "UnsupportedExpertLayoutError": ("mindie_agent.debugger.slim_moe", "UnsupportedExpertLayoutError"),
    "build_deterministic_stimulus": ("mindie_agent.debugger.slim_moe", "build_deterministic_stimulus"),
    "slim_moe_checkpoint": ("mindie_agent.debugger.slim_moe", "slim_moe_checkpoint"),
    # trace_compare.py
    "TraceCompareReport": ("mindie_agent.debugger.trace_compare", "TraceCompareReport"),
    "TraceEntryDiff": ("mindie_agent.debugger.trace_compare", "TraceEntryDiff"),
    "TraceSizeLimitExceededError": ("mindie_agent.debugger.trace_compare", "TraceSizeLimitExceededError"),
    "WatchSummaryReport": ("mindie_agent.debugger.trace_compare", "WatchSummaryReport"),
    "compare_traces_json": ("mindie_agent.debugger.trace_compare", "compare_traces_json"),
    "summarize_watch_json": ("mindie_agent.debugger.trace_compare", "summarize_watch_json"),
    # triage.py
    "audit_proc_pid": ("mindie_agent.debugger.triage", "audit_proc_pid"),
    "decode_aicore_subunit": ("mindie_agent.debugger.triage", "decode_aicore_subunit"),
    "triage_ascend_plog": ("mindie_agent.debugger.triage", "triage_ascend_plog"),
    "triage_bounded_stream": ("mindie_agent.debugger.triage", "triage_bounded_stream"),
    "triage_stream": ("mindie_agent.debugger.triage", "triage_stream"),
    "verify_triage_payload_contract": ("mindie_agent.debugger.triage", "verify_triage_payload_contract"),
    # storage_graph.py
    "DEFAULT_GAP_MERGE_BYTES": ("mindie_agent.debugger.storage_graph", "DEFAULT_GAP_MERGE_BYTES"),
    "DEFAULT_MAX_SNAPSHOT_BYTES": ("mindie_agent.debugger.storage_graph", "DEFAULT_MAX_SNAPSHOT_BYTES"),
    "SnapshotBudgetExceededError": ("mindie_agent.debugger.storage_graph", "SnapshotBudgetExceededError"),
    "StorageBlockRecord": ("mindie_agent.debugger.storage_graph", "StorageBlockRecord"),
    "StorageGraph": ("mindie_agent.debugger.storage_graph", "StorageGraph"),
    "StorageSnapshot": ("mindie_agent.debugger.storage_graph", "StorageSnapshot"),
    "TensorComparisonMetrics": ("mindie_agent.debugger.storage_graph", "TensorComparisonMetrics"),
    "TensorViewRecord": ("mindie_agent.debugger.storage_graph", "TensorViewRecord"),
    "TreeSpec": ("mindie_agent.debugger.storage_graph", "TreeSpec"),
    "UnsupportedTensorLayoutError": ("mindie_agent.debugger.storage_graph", "UnsupportedTensorLayoutError"),
    "compare_tensors": ("mindie_agent.debugger.storage_graph", "compare_tensors"),
    "flatten_tree_with_paths": ("mindie_agent.debugger.storage_graph", "flatten_tree_with_paths"),
    "map_tree": ("mindie_agent.debugger.storage_graph", "map_tree"),
    "merge_byte_runs": ("mindie_agent.debugger.storage_graph", "merge_byte_runs"),
    "selected_byte_runs": ("mindie_agent.debugger.storage_graph", "selected_byte_runs"),
    "storage_identity": ("mindie_agent.debugger.storage_graph", "storage_identity"),
    "unflatten_tree": ("mindie_agent.debugger.storage_graph", "unflatten_tree"),
    "views_overlap": ("mindie_agent.debugger.storage_graph", "views_overlap"),
    # watch_ring.py
    "WatchRecord": ("mindie_agent.debugger.watch_ring", "WatchRecord"),
    "WatchRingBuffer": ("mindie_agent.debugger.watch_ring", "WatchRingBuffer"),
    "WatchRingSnapshot": ("mindie_agent.debugger.watch_ring", "WatchRingSnapshot"),
    "WatchStreamViolationError": ("mindie_agent.debugger.watch_ring", "WatchStreamViolationError"),
    # watchpoint.py
    "DualChannelChecksum": ("mindie_agent.debugger.watchpoint", "DualChannelChecksum"),
    "MemoryWatchpoint": ("mindie_agent.debugger.watchpoint", "MemoryWatchpoint"),
    "compute_dual_channel_checksum": ("mindie_agent.debugger.watchpoint", "compute_dual_channel_checksum"),
    "update_sha256_zero_copy": ("mindie_agent.debugger.watchpoint", "update_sha256_zero_copy"),
    # lockstep.py
    "FakeQuantContract": ("mindie_agent.debugger.lockstep", "FakeQuantContract"),
    "FakeQuantResult": ("mindie_agent.debugger.lockstep", "FakeQuantResult"),
    "JitterAccumulator": ("mindie_agent.debugger.lockstep", "JitterAccumulator"),
    "JitterSummary": ("mindie_agent.debugger.lockstep", "JitterSummary"),
    "LockstepDiffer": ("mindie_agent.debugger.lockstep", "LockstepDiffer"),
    "apply_fake_quant_weight": ("mindie_agent.debugger.lockstep", "apply_fake_quant_weight"),
    "resolve_healing_frontier": ("mindie_agent.debugger.lockstep", "resolve_healing_frontier"),
    "run_with_fake_quant": ("mindie_agent.debugger.lockstep", "run_with_fake_quant"),
    # capsule.py
    "ALLOWED_TREE_NODE_TYPES": ("mindie_agent.debugger.capsule", "ALLOWED_TREE_NODE_TYPES"),
    "CAPSULE_SCHEMA_VERSION": ("mindie_agent.debugger.capsule", "CAPSULE_SCHEMA_VERSION"),
    "CapsuleError": ("mindie_agent.debugger.capsule", "CapsuleError"),
    "CapsuleIntegrityError": ("mindie_agent.debugger.capsule", "CapsuleIntegrityError"),
    "DistributedTraceScope": ("mindie_agent.debugger.capsule", "DistributedTraceScope"),
    "LoadedCapsule": ("mindie_agent.debugger.capsule", "LoadedCapsule"),
    "MissingCompressionBackendError": ("mindie_agent.debugger.capsule", "MissingCompressionBackendError"),
    "UnsupportedContainerTypeError": ("mindie_agent.debugger.capsule", "UnsupportedContainerTypeError"),
    "decode_safe_tree": ("mindie_agent.debugger.capsule", "decode_safe_tree"),
    "encode_safe_tree": ("mindie_agent.debugger.capsule", "encode_safe_tree"),
    "inspect_capsule": ("mindie_agent.debugger.capsule", "inspect_capsule"),
    "load_capsule": ("mindie_agent.debugger.capsule", "load_capsule"),
    "register_safe_dataclass": ("mindie_agent.debugger.capsule", "register_safe_dataclass"),
    "replay_capsule_call": ("mindie_agent.debugger.capsule", "replay_capsule_call"),
    "resolve_compression_backend": ("mindie_agent.debugger.capsule", "resolve_compression_backend"),
    "save_capsule": ("mindie_agent.debugger.capsule", "save_capsule"),
    "verify_capsule_checksums": ("mindie_agent.debugger.capsule", "verify_capsule_checksums"),
    # fp32_reference.py
    "Fp32MemoryBudgetExceededError": ("mindie_agent.debugger.fp32_reference", "Fp32MemoryBudgetExceededError"),
    "Fp32SandboxState": ("mindie_agent.debugger.fp32_reference", "Fp32SandboxState"),
    "MixedDtypeStorageAliasError": ("mindie_agent.debugger.fp32_reference", "MixedDtypeStorageAliasError"),
    "active_autocast_device_types": ("mindie_agent.debugger.fp32_reference", "active_autocast_device_types"),
    "check_fp32_memory_budget": ("mindie_agent.debugger.fp32_reference", "check_fp32_memory_budget"),
    "fp32_reference_context": ("mindie_agent.debugger.fp32_reference", "fp32_reference_context"),
    "run_fp32_reference": ("mindie_agent.debugger.fp32_reference", "run_fp32_reference"),
    # aclgraph.py
    "ACLGraphAddressTracker": ("mindie_agent.debugger.aclgraph", "ACLGraphAddressTracker"),
    "ACLGraphCaptureGuard": ("mindie_agent.debugger.aclgraph", "ACLGraphCaptureGuard"),
    "ACLGraphCaptureHazardError": ("mindie_agent.debugger.aclgraph", "ACLGraphCaptureHazardError"),
    "ACLGraphDumper": ("mindie_agent.debugger.aclgraph", "ACLGraphDumper"),
    "CaptureModeForbiddenError": ("mindie_agent.debugger.aclgraph", "CaptureModeForbiddenError"),
    "DumperHbmBudgetExceededError": ("mindie_agent.debugger.aclgraph", "DumperHbmBudgetExceededError"),
    "is_graph_capturing": ("mindie_agent.debugger.aclgraph", "is_graph_capturing"),
}

__all__: tuple[str, ...] = tuple(sorted(_LAZY_EXPORTS))


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    module = importlib.import_module(mod_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))


def _build_remote_script(module: str, entrypoint: str, dependencies: tuple[str, ...]) -> str:
    """Ship canonical stdlib-only modules to the isolated RPC Python interpreter."""
    import lzma
    from base64 import b85encode
    from io import BytesIO
    from pathlib import Path
    from zipfile import ZIP_STORED, ZipFile, ZipInfo

    root = Path(__file__).resolve().parents[2]
    archive = BytesIO()
    modules = (module, *dependencies)
    packages = {"mindie_agent", *(name.rpartition(".")[0] for name in modules)}
    with ZipFile(archive, "w", compression=ZIP_STORED) as bundle:
        for package in sorted(packages):
            # Import only the bundled leaves, without unrelated package initialization.
            bundle.writestr(ZipInfo(package.replace(".", "/") + "/__init__.py"), "")
        for name in modules:
            relative = name.replace(".", "/") + ".py"
            bundle.writestr(ZipInfo(relative), (root / relative).read_bytes())

    encoded = b85encode(lzma.compress(archive.getvalue(), preset=9)).decode("ascii")
    return f"""import base64
import importlib
import json
import lzma
import sys
import tempfile
from pathlib import Path

def run(payload):
    if sys.version_info < (3, 11):
        raise RuntimeError("Debugger remote execution requires Python 3.11 or newer.")
    with tempfile.TemporaryDirectory(prefix="mindie_debugger_") as directory:
        archive = str(Path(directory) / "source.zip")
        Path(archive).write_bytes(lzma.decompress(base64.b85decode({encoded!r})))
        sys.path.insert(0, archive)
        try:
            return getattr(importlib.import_module({module!r}), {entrypoint!r})(payload)
        finally:
            sys.path.remove(archive)

if globals().get("__name__") == "__main__":
    sys.stdout.write(json.dumps(run(json.load(sys.stdin))))
"""
