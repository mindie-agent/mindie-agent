# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tests for `mindie_agent.debugger` control plane (strictly 0 torch/torch_npu)."""

from __future__ import annotations

import ast
import dataclasses
import json
import os
import struct
import sys
import tracemalloc
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.safetensors_header import read_safetensors_header
from mindie_agent.debugger.cli import (
    cmd_compare_traces,
    cmd_decode_code,
    cmd_slim_moe,
    cmd_triage,
    cmd_watch,
)
from mindie_agent.debugger.cli import main as debug_cli_main
from mindie_agent.debugger.error_codes import CANN_CODES, RTS_CODES, decode_cann_error_code
from mindie_agent.debugger.slim_moe import (
    STREAM_CHUNK_BYTES,
    UnsupportedExpertLayoutError,
    build_deterministic_stimulus,
    slim_moe_checkpoint,
)
from mindie_agent.debugger.trace_compare import (
    MAX_TRACE_BYTES,
    TraceSizeLimitExceededError,
    compare_traces_json,
    summarize_watch_json,
)
from mindie_agent.debugger.triage import (
    MAX_CASCADING_TIMEOUT_LINES,
    MAX_FILE_READ_BYTES,
    MAX_TOP_EVENTS,
    MODEL_FAULT_CATEGORIES,
    ROLLING_CONTEXT_WINDOW,
    audit_proc_pid,
    build_remote_triage_script,
    decode_aicore_subunit,
    triage_ascend_plog,
    triage_stream,
    verify_triage_payload_contract,
)
from tests.gates.isolated_python import check_in_fresh_python

REPO_ROOT = Path(__file__).resolve().parents[2]
DBG_PKG_DIR = REPO_ROOT / "mindie_agent" / "debugger"
CONTROL_PLANE_FILES: tuple[str, ...] = (
    "api.py",
    "error_codes.py",
    "exception_dump.py",
    "sanitize.py",
    "triage.py",
    "slim_moe.py",
    "trace_compare.py",
    "cli.py",
)


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(payload)
        payload.extend(raw)
        end = len(payload)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))
    return path


@pytest.mark.tier0
def test_debugger_control_plane_zero_torch() -> None:
    forbidden = {"torch", "torch_npu"}
    for fname in CONTROL_PLANE_FILES:
        py_file = DBG_PKG_DIR / fname
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{fname}: imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{fname}: imports {node.module}"
    check_in_fresh_python(
        "import importlib.abc, sys\n"
        "class _Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith(('torch.', 'torch_npu')):\n"
        "            raise AssertionError(f'Forbidden torch import attempted: {fullname}')\n"
        "        return None\n"
        "blocker = _Blocker()\n"
        "sys.meta_path.insert(0, blocker)\n"
        "try:\n"
        "    from mindie_agent.debugger.error_codes import decode_cann_error_code\n"
        "    from mindie_agent.debugger.triage import triage_stream\n"
        "    assert decode_cann_error_code('507015').documented is True\n"
        "    assert triage_stream(['2026-11-29 10:00:00.000 ERROR 507015 AICORE_ERROR MTE2']).root_cause_category == 'aicore_exception'\n"
        "    assert 'torch' not in sys.modules\n"
        "    assert 'torch_npu' not in sys.modules\n"
        "finally:\n"
        "    sys.meta_path.remove(blocker)\n"
    )
    res = decode_cann_error_code("507015")
    assert res.documented is True
    rep = triage_stream(["2026-11-29 10:00:00.000 ERROR 507015 AICORE_ERROR MTE2"])
    assert rep.root_cause_category == "aicore_exception"
    assert "torch_npu" not in sys.modules


@pytest.mark.tier0
def test_decode_code_curated_cann_and_rts() -> None:
    for code in (*CANN_CODES, *RTS_CODES):
        res = decode_cann_error_code(code.lower())
        assert res.recognized is True
        assert res.documented is True
        assert res.normalized_code == code
        assert res.summary
        assert len(res.next_actions) >= 1
        assert len(res.next_actions) == len(set(res.next_actions))
        field_names = {f.name for f in dataclasses.fields(res)}
        assert "next_actions" in field_names
        assert "suggestions" not in field_names
        assert "recommendations" not in field_names

    # Unknown but valid CANN prefix
    unk_cann = decode_cann_error_code("EZ4321")
    assert unk_cann.recognized is True
    assert unk_cann.documented is False
    assert unk_cann.subsystem == "AscendCL/Runtime"

    # Unknown but valid 6-digit RTS range (561000..561999)
    unk_rts = decode_cann_error_code("561234")
    assert unk_rts.recognized is True
    assert unk_rts.documented is False
    assert unk_rts.subsystem == "RTS/HCCL"

    # Invalid format
    bad = decode_cann_error_code("NOT_A_CODE")
    assert bad.recognized is False
    assert bad.documented is False


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("code", "subsystem", "summary_fragment"),
    [
        ("ei0006", "HCCL/Transport", "communication socket"),
        ("err99999", "PyTorch/Ascend", "application exception wrapper"),
    ],
)
def test_decode_wave13_cann_codes(code: str, subsystem: str, summary_fragment: str) -> None:
    decoded = decode_cann_error_code(code)
    assert decoded.recognized and decoded.documented
    assert decoded.normalized_code == code.upper()
    assert decoded.subsystem == subsystem
    assert summary_fragment in decoded.summary


@pytest.mark.tier0
@pytest.mark.parametrize(
    "line",
    [
        "/opt/site-packages/fla_npu_opp_env.py:16: RuntimeWarning: [fla_npu] "
        "Normalized package-local ASCEND_CUSTOM_OPP_PATH",
        "(Worker_TP0 pid=231) INFO 11-29 10:00:00 [vllm_ascend/runtime_guard.py:128] "
        "runtime_guard enabled",
        "2026-11-29 10:00:00 [INFO] HCCL: The timeout interval of the HCCL operator is 1836s.",
        "[INFO] HCCL link_ready[1] socket_ok[1]",
        "[INFO] Worker started pid=207008",
        "[INFO] Batch complete processed_tokens=507015",
        "(Worker_TP0 pid=123) INFO Initializing Mooncake worker",
        "[INFO] Registered Mooncake KV caches with transfer_engine",
        "[2/2] c++ kernel.o -shared -L/opt/ascend/op_api/lib -o output.so",
        "[INFO] HCCL_BUFFSIZE_EP=512",
    ],
)
def test_triage_wave13_startup_records_are_context_only(line: str) -> None:
    report = triage_stream([line])
    assert report.status == "no_fault_found"
    assert report.top_events == ()
    assert report.cascading_timeout_lines == ()


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("line", "category", "code", "severity"),
    [
        ("[rank0]: RuntimeError: worker failed", "unclassified_error", None, "error"),
        ("2026-04-01-12:00:00.335.888 [rank0] ValueError: worker failed", "unclassified_error", None, "error"),
        ("(Worker_TP0 pid=123) RuntimeError: worker failed", "unclassified_error", None, "error"),
        ("[INFO] HCCL link_ready[1], socket_ok[0]", "hccl_transport_or_init_error", None, "error"),
        ("[ERROR] Communication_Error_Get_Socket(EI0006)", "hccl_transport_or_init_error", "EI0006", "error"),
        ("[ERROR] ERR99999 UNKNOWN application exception", "device_hardware_or_driver_fault", "ERR99999", "warning"),
        ("[ERROR] ERR99999 EA0000 HBM exhausted", "hbm_oom", "EA0000", "critical"),
        ("[ERROR] fla_npu ASCEND_CUSTOM_OPP_PATH tiling failed", "custom_op_abi_or_kernel_mismatch", None, "critical"),
        ("[ERROR] [vllm_ascend/runtime_guard.py:128] NPUModelRunner failed", "vllm_ascend_runtime_fault", None, "error"),
        ("[INFO] [vllm_ascend/runtime_guard.py:128] detected NaN", "numerical_nan_inf_or_determinism_drift", None, "error"),
    ],
)
def test_triage_wave13_fault_signatures(
    line: str, category: str, code: str | None, severity: str
) -> None:
    report = triage_stream([line])
    assert report.status == "diagnosed"
    assert report.root_cause_category == category
    assert report.root_cause_code == code
    assert report.top_events[0].severity == severity


@pytest.mark.tier0
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux /proc")
def test_triage_filters_faults_and_context_by_pid_and_tid(tmp_path: Path) -> None:
    pid = os.getpid()
    log = tmp_path / "mixed.log"
    log.write_text(
        f"[ERROR] HCCL({pid + 1},7002): [rank_id: 1] EJ0001 HCCP process failed to start\n"
        f"[ERROR] RUNTIME({pid},7001): [rank_id: 0] 507015 AI Core execution exception\n"
        f"[ERROR] HCCL({pid},7002): [rank_id: 0] EJ0001 HCCP process failed to start\n",
        encoding="utf-8",
    )
    report = triage_ascend_plog(files=[log], pid=pid, tid=7002)
    assert report.root_cause_rank == 0 and report.root_cause_code == "EJ0001"
    event, = report.top_events
    assert event.line_number == 3
    assert all("7001" not in line and "rank_id: 1" not in line for line in event.context_excerpt)


@pytest.mark.tier0
def test_triage_fault_rule_classes_and_aicore_subunit() -> None:
    samples: dict[str, str] = {
        "aicore_exception": "2026-11-29 10:00:01.000 [ERROR] rank_id=0 RTS 507015 AICORE_ERROR err_type=0x10",
        "host_oom": "kernel: Out of memory: Killed process 4242 (python) total-vm:123kB anon-rss:100kB",
        "hbm_oom": "2026-11-29 10:00:01.000 [ERROR] EA0000 NPU out of memory during rtMalloc failed",
        "hccl_collective_timeout": "2026-11-29 10:00:01.000 [ERROR] EL0004 HCCL_EXEC_TIMEOUT notify wait timeout",
        "hccl_transport_or_init_error": "2026-11-29 10:00:01.000 [ERROR] EL0003 hccl comm init failed RoCE link down",
        "hccl_ep_buffer_too_small": "[ASSERT] HCCL_BUFFSIZE_EP is too small",
        "compiled_kernel_unpack_mismatch": (
            'File "<string>", line 18, in kernel\nValueError: too many values to unpack (expected 5)'
        ),
        "aclgraph_capture_or_replay_fault": "2026-11-29 10:00:01.000 [ERROR] aclgraph stream capture error",
        "custom_op_abi_or_kernel_mismatch": "2026-11-29 10:00:01.000 [ERROR] EZ3003 No supported op kernel in ASCEND_CUSTOM_OPP_PATH",
        "multithread_context_conflict": "2026-11-29 10:00:01.000 [ERROR] 107003 stream belongs to another thread",
        "enginecore_shm_or_ipc_fault": "2026-11-29 10:00:01.000 [ERROR] EngineCoreProc died SIGBUS /dev/shm/hccl_0",
        "numerical_nan_inf_or_determinism_drift": "2026-11-29 10:00:01.000 [ERROR] logits contain nan determinism drift detected",
        "vllm_ascend_runtime_fault": "2026-11-29 10:00:01.000 [ERROR] vllm-ascend NPUModelRunner npugraph_ex crash",
        "xllm_or_mindie_sd_fault": "2026-11-29 10:00:01.000 [ERROR] ATB_SPEED atb::LinearOperation failed in mindie-sd",
        "msmodelslim_quantization_fault": "2026-11-29 10:00:01.000 [ERROR] msmodelslim quant_model_description deq_scale mismatch",
        "mooncake_kv_transfer_fault": "2026-11-29 10:00:01.000 [ERROR] mooncake transfer_engine kv_transfer failed",
        "device_hardware_or_driver_fault": "2026-11-29 10:00:01.000 [ERROR] 507899 driver error",
        "memory_allocation_failure": "[ERROR] 207001",
        "stream_resource_exhaustion": "[ERROR] 207008",
        "aicpu_exception": "[ERROR] 507018",
        "model_execution_failure": "[ERROR] 507011",
        "operator_input_validation": "[rank0] [ERROR] 161001 ACLNN_ERR_PARAM_NULLPTR",
        "unclassified_error": "[ERROR] Unexpected worker failure",
    }
    assert set(samples) == set(MODEL_FAULT_CATEGORIES)

    for expected_cat, line in samples.items():
        report = triage_stream(line.splitlines())
        verify_triage_payload_contract(report)
        assert report.status == "diagnosed"
        assert report.root_cause_category == expected_cat
        assert report.remote_execution_guide is None  # Zero default 2.5 KiB guide bloat
        if expected_cat == "numerical_nan_inf_or_determinism_drift":
            assert report.domain == "numerical_nan_inf_or_determinism_drift"

    assert decode_aicore_subunit("AICORE fault subunit VEC") == "VEC"
    assert decode_aicore_subunit("AICORE_ERROR err_type=0x10") == "MTE1"
    assert decode_aicore_subunit("aicore_error_code=0x88") == "CUBE/VEC"


@pytest.mark.tier0
def test_triage_dispatch_assertion_precedes_later_runtime_wrapper() -> None:
    assertion = (
        "[rank2] [ASSERT] " + ("Tensor, " * 150)
        + "HCCL_BUFFSIZE_EP is too SMALL, NEEDED_HCCL_BUFFSIZE=1048577 Bytes, actual CCL_BUFFSIZE=507015 Bytes"
    )
    report = triage_stream([
        *([assertion] * 100),
        "[rank2] ERROR 507035",
        "2026-01-01 02:03:04 [rank2] EE9999 rtEventQueryStatus failed, reason=vector core exception",
        "2026-01-01 02:03:05 [rank2] EZ9999 vector core exception",
    ])
    verify_triage_payload_contract(report)
    assert report.root_cause_category == "hccl_ep_buffer_too_small"
    assert report.root_cause_rank == 2 and report.root_cause_code is None
    first = report.top_events[0]
    assert first.line_number == 1 and first.timestamp is None
    assert "minimum 2 MiB" in first.summary and "actual 507015 bytes" in first.summary
    assert sum(ev.category == first.category for ev in report.top_events) == 1
    assert any(ev.category == "aicore_exception" for ev in report.top_events)
    assert any("HCCL_BUFFSIZE_EP" in action for action in report.next_actions)


@pytest.mark.tier0
def test_optional_module_discovery_does_not_hide_a_required_import_failure() -> None:
    probe = [
        "Module media.io was found but failed to import",
        "Traceback (most recent call last):",
        '  File "plugins.py", line 20, in _has_module',
        "    if importlib.util.find_spec(module_name) is not None:",
    ]
    missing = "ModuleNotFoundError: No module named 'media'"
    assert triage_stream([*probe, missing]).status == "no_fault_found"
    for lines in (
        [missing],
        [*probe, missing, missing],
        [*probe, missing.replace("media", "other")],
        [*probe[:2], "    import media", missing],
        [*probe, "Traceback (most recent call last):", missing],
    ):
        assert triage_stream(lines).root_cause_category == "unclassified_error"


@pytest.mark.tier0
def test_triage_generated_kernel_requires_adjacent_matching_traceback() -> None:
    frame = '(Worker pid=55) ERROR File "<string>", line 32, in kernel'
    error = "(Worker pid=55) ERROR ValueError: not enough values to unpack (expected 9, got 2)"
    report = triage_stream([frame, error, "(EngineCore_DP1 pid=42) ERROR EngineCore failed to start."])
    assert report.root_cause_category == "compiled_kernel_unpack_mismatch"
    for other in (frame.replace("55", "66"), frame.replace("kernel", "read_input"), "unrelated"):
        result = triage_stream([other, error])
        assert result.root_cause_category != "compiled_kernel_unpack_mismatch"


@pytest.mark.tier0
@pytest.mark.parametrize("line, expected", [
    ("[ERROR] Mooncake connection refused", "mooncake_kv_transfer_fault"),
    ("transfer_engine metadata failure", "mooncake_kv_transfer_fault"),
    ("ImportError: /opt/ascend/op_api/lib/a.so: cannot open shared object file", "custom_op_abi_or_kernel_mismatch"),
])
def test_triage_real_transport_and_link_failures(line: str, expected: str) -> None:
    assert triage_stream([line]).root_cause_category == expected


@pytest.mark.tier1
def test_triage_multimegabyte_streaming_bounds_and_causal_ordering(tmp_path: Path) -> None:
    log_dir = tmp_path / "plogs"
    log_dir.mkdir()

    # Create a >5 MiB log file with head fault, huge middle filler, and tail cascading timeouts
    big_log = log_dir / "plog-rank_0.log"
    filler_line = ("2026-11-29 10:00:00.100 [INFO] normal training step progress payload " + "x" * 180 + "\n").encode("utf-8")
    with open(big_log, "wb") as fh:
        fh.write(b"2026-11-29 10:00:01.000 [ERROR] rank_id=0 RTS 507015 AICORE_ERROR MTE2 illegal memory access\n")
        for _ in range(22000):  # ~5.5 MiB filler
            fh.write(filler_line)
        for i in range(120):
            fh.write(
                f"2026-11-29 10:00:{10 + (i % 45):02d}.{i:03d} [ERROR] rank_id=1 EL0004 HCCL_EXEC_TIMEOUT peer {i}\n".encode()
            )
            fh.write(
                f"2026-11-29 10:00:{10 + (i % 45):02d}.{i:03d} [ERROR] rank_id=2 aclgraph stream capture error #{i}\n".encode()
            )

    assert big_log.stat().st_size > 5 * 1024 * 1024

    # Also add a cyclic directory symlink to confirm os.scandir(follow_symlinks=False) never loops
    if os.name != "nt":
        (log_dir / "loop_link").symlink_to(log_dir)

    tracemalloc.start()
    try:
        report = triage_ascend_plog(root=log_dir)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    verify_triage_payload_contract(report)
    assert report.status == "diagnosed"
    assert report.root_cause_category == "aicore_exception"
    assert report.root_cause_code == "507015"
    assert report.root_cause_rank == 0
    assert report.bytes_scanned <= MAX_FILE_READ_BYTES + 8192
    assert len(report.top_events) <= MAX_TOP_EVENTS
    assert len(report.cascading_timeout_lines) <= MAX_CASCADING_TIMEOUT_LINES
    assert len(report.cascading_timeout_lines) == MAX_CASCADING_TIMEOUT_LINES
    assert all(len(ev.context_excerpt) <= ROLLING_CONTEXT_WINDOW for ev in report.top_events)
    assert report.remote_execution_guide is None
    # Strictly bounded heap allocations (<16 MiB)
    assert peak_bytes < 16 * 1024 * 1024

    # Explicit --guide populates remote_execution_guide
    guided = triage_ascend_plog(files=[big_log], include_guide=True)
    assert guided.remote_execution_guide is not None

    # Compact JSON size (<12 KiB even with 32 top events)
    compact_bytes = len(json.dumps(dataclasses.asdict(report)).encode("utf-8"))
    assert compact_bytes < 32 * 1024


@pytest.mark.tier0
def test_triage_proc_audit_and_remote_runner(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    pdir = proc_root / "9001"
    pdir.mkdir(parents=True)
    (pdir / "environ").write_bytes(
        b"ASCEND_LAUNCH_BLOCKING=1\x00HCCL_SOCKET_IFNAME=lo\x00ASCEND_RT_VISIBLE_DEVICES=0,1\x00"
    )
    (pdir / "maps").write_text(
        "7f0000-7f1000 r-xp 00000000 08:01 123 /usr/local/Ascend/ascend-toolkit/lib64/libascendcl.so\n"
        "7f2000-7f3000 r-xp 00000000 08:01 124 /usr/lib/x86_64-linux-gnu/libc.so.6\n",
        encoding="utf-8",
    )
    audit = audit_proc_pid(9001, proc_root=proc_root)
    assert audit.pid == 9001
    assert len(audit.env_drift_warnings) == 2
    assert any("libascendcl.so" in lib for lib in audit.loaded_ascend_libs)

    log_file = tmp_path / "remote.log"
    log_file.write_text("2026-11-29 10:00:01.000 [ERROR] EA0000 NPU out of memory\n", encoding="utf-8")

    def _exec_remote(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert target == "npu-a2"
        ns: dict[str, Any] = {}
        exec(compile(script, "<remote_triage>", "exec"), ns)
        return ns["run"](payload)

    assert build_remote_triage_script()
    remote_rep = triage_ascend_plog(
        target_spec=f"npu-a2:{log_file}",
        remote_runner=_exec_remote,
    )
    assert remote_rep.executed_remotely is True
    assert remote_rep.root_cause_category == "hbm_oom"
    assert remote_rep.root_cause_code == "EA0000"


@pytest.mark.tier0
def test_slim_moe_streaming_dim0_slice_and_non_dim0_rejection(tmp_path: Path) -> None:
    assert STREAM_CHUNK_BYTES == 1024 * 1024

    # Deterministic LCG stimulus
    s1 = build_deterministic_stimulus(vocab_size=32000, seq_len=16, seed=7)
    s2 = build_deterministic_stimulus(vocab_size=32000, seq_len=16, seed=7)
    assert s1 == s2 and len(s1) == 16 and all(0 <= tok < 32000 for tok in s1)

    src_dir = tmp_path / "moe_src"
    out_dir = tmp_path / "moe_out"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(
        json.dumps(
            {
                "num_routed_experts": 8,
                "num_experts_per_tok": 4,
                "n_group": 4,
                "topk_group": 2,
            }
        ),
        encoding="utf-8",
    )

    # Stacked dim-0 expert tensor [8, 4, 4] U8 (128 bytes total; each expert = 16 bytes with distinct byte pattern)
    stacked_raw = b"".join(bytes([i] * 16) for i in range(8))
    router_raw = b"".join(bytes([100 + i] * 8) for i in range(8))
    shared_raw = b"\xaa" * 32

    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.layers.0.mlp.shared_experts.w1.weight": ("U8", [4, 8], shared_raw),
        "model.layers.0.mlp.experts.w1_weight": ("U8", [8, 4, 4], stacked_raw),
        "model.layers.0.mlp.gate.weight": ("U8", [8, 8], router_raw),
    }
    for i in range(8):
        tensors[f"model.layers.1.mlp.experts.{i}.gate_proj.weight"] = ("U8", [4, 4], bytes([50 + i] * 16))

    _write_safetensors(src_dir / "model-00001-of-00001.safetensors", tensors, metadata={"format": "pt"})
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": sum(len(v[2]) for v in tensors.values())},
                "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors},
            }
        ),
        encoding="utf-8",
    )

    # Use small chunk_bytes=24 to thoroughly test multi-chunk streaming copy
    report = slim_moe_checkpoint(src_dir, out_dir, target_routed_experts=3, chunk_bytes=24)
    assert report.original_routed_experts == 8
    assert report.target_routed_experts == 3
    assert report.tensors_dropped == 5  # experts.3..7
    assert report.tensors_sliced == 2  # stacked + router
    assert report.tensors_kept == 6  # shared + stacked + router + experts.0..2

    # Verify byte-exact output safetensors header and payload
    out_shard = out_dir / "model-00001-of-00001.safetensors"
    hdr = read_safetensors_header(out_shard)
    by_name = {t.name: t for t in hdr.tensors}
    assert set(by_name) == {
        "model.layers.0.mlp.shared_experts.w1.weight",
        "model.layers.0.mlp.experts.w1_weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.1.mlp.experts.0.gate_proj.weight",
        "model.layers.1.mlp.experts.1.gate_proj.weight",
        "model.layers.1.mlp.experts.2.gate_proj.weight",
    }
    assert by_name["model.layers.0.mlp.experts.w1_weight"].shape == (3, 4, 4)
    assert by_name["model.layers.0.mlp.gate.weight"].shape == (3, 8)
    assert dict(hdr.metadata) == {"format": "pt"}

    data_start = 8 + hdr.header_bytes
    raw_out = out_shard.read_bytes()
    s0, e0 = by_name["model.layers.0.mlp.experts.w1_weight"].data_offsets
    assert raw_out[data_start + s0 : data_start + e0] == stacked_raw[: 3 * 16]
    sr, er = by_name["model.layers.0.mlp.gate.weight"].data_offsets
    assert raw_out[data_start + sr : data_start + er] == router_raw[: 3 * 8]

    new_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert new_cfg["num_routed_experts"] == 3
    assert new_cfg["num_experts_per_tok"] == 3
    assert 3 % new_cfg["n_group"] == 0
    assert new_cfg["topk_group"] <= new_cfg["n_group"]

    new_idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert set(new_idx["weight_map"]) == set(by_name)
    assert new_idx["metadata"]["total_size"] == report.output_weight_bytes

    # Non-dim-0 stacked expert layout MUST fail fast
    bad_src = tmp_path / "bad_moe_src"
    bad_out = tmp_path / "bad_moe_out"
    bad_src.mkdir()
    (bad_src / "config.json").write_text(json.dumps({"num_routed_experts": 8}), encoding="utf-8")
    _write_safetensors(
        bad_src / "model.safetensors",
        {"model.layers.0.mlp.experts.w1_weight": ("U8", [16, 8, 4], b"\x00" * (16 * 8 * 4))},
    )
    with pytest.raises(UnsupportedExpertLayoutError, match="dim-0"):
        slim_moe_checkpoint(bad_src, bad_out, target_routed_experts=2)
    assert not bad_out.exists()


@pytest.mark.tier0
def test_compare_traces_50mib_guard_and_divergence_priorities(tmp_path: Path) -> None:
    assert MAX_TRACE_BYTES == 50 * 1024 * 1024

    base_file = tmp_path / "base.json"
    tgt_file = tmp_path / "tgt.json"

    base_records = [
        {"name": "layer.0", "values": [1.0, 2.0, 3.0]},
        {"name": "layer.1", "values": [1.0, 2.0, 3.0]},
        {"name": "layer.2", "values": [1.0, 2.0, 3.0]},
        {"name": "layer.3", "values": [1.0, 2.0, 3.0]},
        {"name": "layer.4", "values": [1.0, 2.0, 3.0]},
        {"name": "layer.5", "values": [1.0, 2.0, 3.0]},
        {"name": "layer.6", "values": ["nan", 2.0, 3.0]},
    ]
    tgt_records = [
        {"name": "layer.0", "values": [1.0, 2.0, 3.0]},  # ok
        {"name": "layer.1", "values": [1.0, 2.5, 3.0]},  # value_diverged
        {"name": "layer.2", "values": [0.0, 0.0, 0.0]},  # target_zero_norm
        {"name": "layer.3", "values": [1.0, "inf", 3.0]},  # target_inf
        {"name": "layer.4", "values": [1.0, "nan", "inf"]},  # target_nan beats target_inf
        {"name": "layer.5", "values": [1.0, 2.0]},  # shape_or_dtype_mismatch
        {"name": "layer.6", "values": [1.0, 2.0, 3.0]},  # nonfinite_mismatch
    ]
    base_file.write_text(json.dumps(base_records), encoding="utf-8")
    tgt_file.write_text(json.dumps(tgt_records), encoding="utf-8")

    rep = compare_traces_json(base_file, tgt_file)
    assert rep.schema == "mindie-trace-compare/1"
    assert rep.status == "diverged"
    assert rep.first_divergent_name == "layer.1"
    assert rep.first_divergent_issue == "value_diverged"
    issues_by_name = {d.name: d.numeric_issue for d in rep.diffs}
    assert issues_by_name == {
        "layer.0": "none",
        "layer.1": "value_diverged",
        "layer.2": "target_zero_norm",
        "layer.3": "target_inf",
        "layer.4": "target_nan",
        "layer.5": "shape_or_dtype_mismatch",
        "layer.6": "nonfinite_mismatch",
    }

    # Summary-dict trace comparison
    sum_base = tmp_path / "sum_base.json"
    sum_tgt = tmp_path / "sum_tgt.json"
    sum_base.write_text(json.dumps({
        "blk.0": {"representation": "summary", "l2_norm": 10.0, "shape": None},
        "blk.1": {"representation": "summary", "l2_norm": 10.0, "shape": []},
    }), encoding="utf-8")
    sum_tgt.write_text(json.dumps({
        "blk.0": {"representation": "summary", "l2_norm": 0.0, "shape": [1]},
        "blk.1": {"representation": "summary", "l2_norm": 10.0, "shape": [1]},
    }), encoding="utf-8")
    sum_rep = compare_traces_json(sum_base, sum_tgt)
    assert sum_rep.first_divergent_issue == "target_zero_norm"
    assert sum_rep.diffs[0].baseline_shape is None
    assert (sum_rep.diffs[1].status, sum_rep.diffs[1].numeric_issue) == ("diverged", "shape_or_dtype_mismatch")

    # Bounded single-read cap enforcement
    with pytest.raises(TraceSizeLimitExceededError):
        compare_traces_json(base_file, tgt_file, max_bytes=32)

    # Watch summary + latch
    watch_file = tmp_path / "watch.json"
    watch_file.write_text(
        json.dumps(
            [
                {"name": "blk.0", "step": 0, "values": [1.0, 2.0]},
                {"name": "blk.1", "step": 1, "values": [1.0, "nan"]},
                {"name": "blk.2", "step": 2, "values": ["inf"]},
            ]
        ),
        encoding="utf-8",
    )
    w_latch = summarize_watch_json(watch_file, latch=True)
    assert w_latch.nonfinite_records == 1
    assert w_latch.first_bad_name == "blk.1"
    assert w_latch.first_bad_issue == "target_nan"
    assert w_latch.latched is True


@pytest.mark.tier0
def test_debugger_cli_control_plane_commands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cmd_decode_code(["507015", "--json"]) == 0
    dec_env = json.loads(capsys.readouterr().out)
    assert dec_env["schema"] == "mindie.result/1"
    dec = dec_env["payload"]
    assert dec["normalized_code"] == "507015"
    assert dec["documented"] is True
    assert cmd_decode_code(["   "]) == 2

    # triage via --text
    assert cmd_triage(["--text", "2026-11-29 10:00:01.000 ERROR 107003 cross-thread", "--json"]) == 0
    tri_env = json.loads(capsys.readouterr().out)
    assert tri_env["schema"] == "mindie.result/1"
    tri = tri_env["payload"]
    assert tri["root_cause_category"] == "multithread_context_conflict"
    assert tri["remote_execution_guide"] is None

    # slim-moe CLI
    src = tmp_path / "cli_moe"
    dst = tmp_path / "cli_moe_out"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"num_routed_experts": 4}), encoding="utf-8")
    _write_safetensors(
        src / "model.safetensors",
        {"model.layers.0.mlp.experts.w1": ("U8", [4, 8], b"\x01" * 32)},
    )
    assert cmd_slim_moe([str(src), str(dst), "--experts", "2", "--json"]) == 0
    slim_out = json.loads(capsys.readouterr().out)["payload"]
    assert slim_out["target_routed_experts"] == 2

    # compare-traces & watch CLI
    b_path = tmp_path / "b.json"
    t_path = tmp_path / "t.json"
    out_path = tmp_path / "cmp.json"
    b_path.write_text(json.dumps([{"name": "l0", "values": [1.0, 2.0]}]), encoding="utf-8")
    t_path.write_text(json.dumps([{"name": "l0", "values": [1.0, 2.0]}]), encoding="utf-8")
    assert cmd_compare_traces([str(b_path), str(t_path), "--output", str(out_path), "--json"]) == 0
    cmp_out = json.loads(capsys.readouterr().out)["payload"]
    assert cmp_out["status"] == "ok"
    assert out_path.is_file()

    assert cmd_watch([str(b_path), "--json"]) == 0
    assert debug_cli_main(["--help"]) == 0
    assert debug_cli_main(["nonexistent"]) == 2
    assert "torch_npu" not in sys.modules
    # Verify in a clean interpreter so prior CPU-torch tests sharing an xdist worker cannot mask or false-fail.
    check_in_fresh_python(
        "import sys\n"
        "from mindie_agent.debugger.cli import cmd_decode_code, cmd_triage, main\n"
        "assert cmd_decode_code(['507015', '--json']) == 0\n"
        "assert cmd_triage(['--text', '2026-11-29 10:00:01.000 ERROR 107003 cross-thread', '--json']) == 0\n"
        "assert main(['--help']) == 0\n"
        "assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules\n"
    )


@pytest.mark.tier0
def test_debugger_cli_triage_reads_piped_stdin() -> None:
    result = run_owned(ProcessSpec(
        argv=(sys.executable, "-B", "-m", "mindie_agent", "dbg", "triage", "--stdin", "--json"),
        cwd=REPO_ROOT,
        stdin_bytes=b"2026-11-29 10:00:01.000 ERROR EA0000 NPU out of memory\n",
        deadline=Deadline.from_timeout(10),
    ))
    assert result.exit_code == 0, result.stderr.decode(errors="replace")
    envelope = json.loads(result.stdout)
    assert envelope["schema"] == "mindie.result/1"
    assert envelope["payload"]["root_cause_category"] == "hbm_oom"


@pytest.mark.tier0
@pytest.mark.skipif(os.name != "posix", reason="Closes the child's stdin descriptor with a POSIX shell")
def test_debugger_cli_triage_reports_detached_stdin() -> None:
    result = run_owned(ProcessSpec(
        argv=(
            "/bin/sh", "-c", 'exec "$@" 0<&-', "sh", sys.executable, "-B",
            "-m", "mindie_agent", "dbg", "triage", "--stdin", "--json",
        ),
        cwd=REPO_ROOT,
        deadline=Deadline.from_timeout(10),
    ))
    assert result.exit_code == 1, result.stderr.decode(errors="replace")
    assert json.loads(result.stdout)["error_code"] == "STDIN_UNAVAILABLE"
