# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""E2E integration Suite 5: streaming triage, check preflight, Safe Capsule v2, and diagnostics."""

from __future__ import annotations

import collections
import ctypes
import dataclasses
import gc
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tarfile
import time
import tracemalloc
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.check import checkpoint, env_check
from mindie_agent.check.checkpoint import build_remote_checkpoint_script, check_checkpoint
from mindie_agent.check.env_check import build_remote_env_script, check_env
from mindie_agent.core.outcome import Deadline, OutcomeState
from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.core.safetensors_header import read_safetensors_header
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.debugger import capsule, slim_moe, triage
from mindie_agent.debugger.capsule import (
    CAPSULE_SCHEMA_VERSION,
    CapsuleIntegrityError,
    UnsupportedContainerTypeError,
    inspect_capsule,
    load_capsule,
    read_u8_safetensors_blocks,
    register_safe_dataclass,
    save_capsule,
)
from mindie_agent.debugger.triage import (
    HEAD_READ_BYTES,
    MAX_CASCADING_TIMEOUT_LINES,
    MAX_FILE_READ_BYTES,
    MAX_TOP_EVENTS,
    build_remote_triage_script,
    triage_ascend_plog,
    verify_triage_payload_contract,
)
from mindie_agent.diagnostics.bundle_doctor import (
    BUNDLE_MAX_OUTPUT_BYTES,
    BUNDLE_SCHEMA,
    build_bundle,
    create_bundle,
)
from mindie_agent.diagnostics.outbox import PENDING_TTL_SECONDS, Outbox
from mindie_agent.diagnostics.ring import (
    DIAG_EVENT_SCHEMA,
    ENTRY_MAX_BYTES,
    RING_LOCK_FILENAME,
    close_all_recorders,
    get_recorder,
    record_failure,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "F32": 4,
    "I64": 8,
    "F64": 8,
}


def _run_isolated_remote_script(
    script: str,
    payload: Mapping[str, Any],
    *,
    env_overrides: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    """Execute a pure-stdlib remote payload in an isolated `python3 -I` subprocess."""
    spec = ProcessSpec(
        argv=(sys.executable, "-I", "-c", script),
        deadline=Deadline.from_timeout(30.0),
        env_overrides=env_overrides,
        stdin_bytes=json.dumps(dict(payload)).encode("utf-8"),
    )
    outcome = run_owned(spec)
    assert outcome.outcome is OutcomeState.SUCCEEDED, (
        f"Remote script failed: outcome={outcome.outcome}, exit={outcome.exit_code}, "
        f"stderr={outcome.stderr.decode('utf-8', errors='replace')}"
    )
    assert outcome.exit_code == 0, outcome.stderr.decode("utf-8", errors="replace")
    parsed = json.loads(outcome.stdout.decode("utf-8"))
    assert isinstance(parsed, dict)
    return parsed


def _write_real_safetensors(
    path: Path,
    specs: Sequence[tuple[str, str, Sequence[int]]],
    *,
    truncate_bytes: int = 0,
    metadata: Mapping[str, str] | None = None,
) -> int:
    """Write a real 8-byte-header `.safetensors` file with exact (or truncated) payload bytes."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    offset = 0
    for name, dtype, shape in specs:
        nbytes = math.prod(shape) * _DTYPE_BYTES[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload = bytes(i % 251 for i in range(offset))
    if truncate_bytes > 0:
        payload = payload[: max(0, len(payload) - truncate_bytes)]
    raw = struct.pack("<Q", len(header_bytes)) + header_bytes + payload
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return offset


def _current_peak_rss_kib() -> int | None:
    """Return process peak RSS in KiB where resource is available."""
    if sys.platform == "win32":
        return None

    import resource

    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw // 1024 if sys.platform == "darwin" else raw


class _CpuBufferStorage:
    """Pure-stdlib ctypes-backed storage exposing real `data_ptr()` and `nbytes()` (0 torch)."""

    def __init__(self, initial: bytes) -> None:
        self._buf = (ctypes.c_uint8 * len(initial)).from_buffer_copy(initial)
        self._nbytes = len(initial)

    def data_ptr(self) -> int:
        return ctypes.addressof(self._buf) if self._nbytes > 0 else 0

    def nbytes(self) -> int:
        return self._nbytes


class _CpuStridedTensor:
    """Pure-stdlib strided CPU tensor compatible with `StorageGraph` (zero torch imports)."""

    def __init__(
        self,
        storage: _CpuBufferStorage,
        *,
        dtype: str,
        shape: tuple[int, ...],
        stride: tuple[int, ...],
        storage_offset: int = 0,
        element_size: int = 4,
        requires_grad: bool = False,
    ) -> None:
        self._storage = storage
        self.dtype = dtype
        self.shape = shape
        self._stride = stride
        self._offset = storage_offset
        self._elem_size = element_size
        self.device = "cpu"
        self.requires_grad = requires_grad

    def stride(self) -> tuple[int, ...]:
        return self._stride

    def storage_offset(self) -> int:
        return self._offset

    def untyped_storage(self) -> _CpuBufferStorage:
        return self._storage

    def element_size(self) -> int:
        return self._elem_size


_StepTag = collections.namedtuple("StepTag", ["step", "phase"])


@dataclasses.dataclass(frozen=True)
class _CapsuleLayerCfg:
    layer_id: int
    op_name: str
    scale: float


@dataclasses.dataclass(frozen=True)
class _UnregisteredCfg:
    secret_tag: str


@pytest.mark.tier1
@pytest.mark.case_timeout(90)
def test_triage_streaming_memory_root_cause_and_remote_script_e2e(tmp_path: Path) -> None:
    """Track 1: 18 MiB multi-rank streaming plog triage, <16 MiB memory, 4 MiB cap, and remote `python3 -I`."""
    plog_dir = tmp_path / "ascend_plog"
    plog_dir.mkdir()

    noise_line = (
        "2026-11-29 10:01:00.000000 [INFO] RUNTIME(4242,python3):[rank_id: 0] "
        "[stream_dispatch.cc:412] AscendCL steady-state kernel launch enqueue_ok "
        "stream_id=7 task_id=102488 op_name=FlashAttentionScoreV2_fp16_b16_s4096 "
        "workspace_bytes=16777216 padding=" + ("0123456789abcdef" * 10) + "\n"
    ).encode("utf-8")
    assert 350 <= len(noise_line) <= 460

    # Rank 0 (~11 MiB): head init -> skipped middle with sentinel fault -> tail earliest root cause.
    rank0_log = plog_dir / "plog-4242_rank0.log"
    with open(rank0_log, "wb") as fh:
        # Head (<256 KiB)
        fh.write(
            b"2026-11-29 10:00:00.100000 [INFO] [rank_id: 0] runtime init complete\n"
        )
        head_pad_lines = (HEAD_READ_BYTES // len(noise_line)) + 32
        fh.write(noise_line * head_pad_lines)

        # Middle (~6.5 MiB outside both 256 KiB head and 3.75 MiB tail): inject skipped sentinel.
        mid_half_lines = (3 * 1024 * 1024) // len(noise_line)
        fh.write(noise_line * mid_half_lines)
        fh.write(
            b"2026-11-29 10:00:01.000000 [ERROR] [rank_id: 0] "
            b"EZ3002 SKIPPED_MIDDLE_SENTINEL_UNSEEN undefined symbol in skipped zone\n"
        )
        fh.write(noise_line * mid_half_lines)

        # Tail (within final 3.75 MiB): earliest critical root cause (AICore 507015, bitmask 0x20 -> MTE2)
        tail_pad_lines = (2 * 1024 * 1024) // len(noise_line)
        fh.write(noise_line * tail_pad_lines)
        fh.write(
            b"2026-11-29 10:05:11.900000 [INFO] [rank_id: 0] launching fused_matmul kernel\n"
            b"2026-11-29 10:05:12.111000 [ERROR] [rank_id: 0] "
            b"AICORE_ERROR 507015 err_type=0x20 illegal memory access in fused_matmul\n"
        )
        # Emit 40 additional lower-severity events to verify MAX_TOP_EVENTS=32 cap.
        for idx in range(40):
            fh.write(
                f"2026-11-29 10:05:20.{idx:06d} [ERROR] [rank_id: 0] "
                f"vllm_ascend NPUWorker step={idx} detected NaN in logits contain nan\n".encode()
            )

    # Rank 1 (~4.5 MiB): later critical HBM OOM (10:05:15 > 10:05:12) + 5 post-fault cascading timeouts.
    rank1_log = plog_dir / "plog-4242_rank1.log"
    with open(rank1_log, "wb") as fh:
        pad_r1 = (4 * 1024 * 1024 + 512 * 1024) // len(noise_line)
        fh.write(noise_line * pad_r1)
        fh.write(
            b"2026-11-29 10:05:15.000000 [ERROR] [rank_id: 1] "
            b"EA0000 rtMalloc failed: NPU out of memory on rank 1\n"
        )
        for idx in range(5):
            fh.write(
                f"2026-11-29 10:05:42.{idx:06d} [ERROR] [rank_id: 1] "
                f"EL0004 HCCL_EXEC_TIMEOUT notify wait timeout peer_wait={idx}\n".encode()
            )

    # Rank 2 (~1.0 MiB): 2 pre-fault timeouts (must be excluded from cascading) + 5 post-fault timeouts.
    rank2_log = plog_dir / "plog-4242_rank2.log"
    with open(rank2_log, "wb") as fh:
        pad_r2 = (1024 * 1024) // len(noise_line)
        fh.write(noise_line * pad_r2)
        for idx in range(2):
            fh.write(
                f"2026-11-29 10:04:00.{idx:06d} [WARN] [rank_id: 2] "
                f"EL0004 pre-fault warmup notify wait timeout idx={idx}\n".encode()
            )
        for idx in range(5):
            fh.write(
                f"2026-11-29 10:05:45.{idx:06d} [ERROR] [rank_id: 2] "
                f"EI0001 HCCL_EXEC_TIMEOUT collective timeout peer_wait={idx}\n".encode()
            )

    # Give rank1 a newer mtime than rank0 so local triage proves timestamp ordering beats mtime order.
    now = time.time()
    os.utime(rank0_log, (now - 30.0, now - 30.0))
    os.utime(rank2_log, (now - 20.0, now - 20.0))
    os.utime(rank1_log, (now - 10.0, now - 10.0))

    total_dir_bytes = sum(p.stat().st_size for p in (rank0_log, rank1_log, rank2_log))
    assert 12 * 1024 * 1024 <= total_dir_bytes <= 20 * 1024 * 1024

    # Prepare synthetic read-only /proc/<pid>/{environ,maps} for proc_audit verification.
    fake_proc = tmp_path / "proc"
    pid_dir = fake_proc / "4242"
    pid_dir.mkdir(parents=True)
    (pid_dir / "environ").write_bytes(
        b"ASCEND_RT_VISIBLE_DEVICES=0,1\x00"
        b"ASCEND_LAUNCH_BLOCKING=1\x00"
        b"HCCL_SOCKET_IFNAME=lo\x00"
        b"UNRELATED_KEY=ok\x00"
    )
    (pid_dir / "maps").write_text(
        "7f000000-7f001000 r-xp 00000000 08:01 101 /usr/local/Ascend/cann/lib64/libascendcl.so\n"
        "7f002000-7f003000 r-xp 00000000 08:01 102 /usr/local/Ascend/cann/lib64/libhccl.so\n"
        "7f004000-7f005000 r-xp 00000000 08:01 103 /lib/x86_64-linux-gnu/libc.so.6\n",
        encoding="utf-8",
    )

    # Honest in-process tracemalloc peak + RSS delta measurement (<16 MiB).
    gc.collect()
    rss_before_kib = _current_peak_rss_kib()
    tracemalloc.start()
    try:
        report = triage_ascend_plog(root=plog_dir, pid=4242, proc_root=fake_proc)
        _, peak_traced_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    rss_after_kib = _current_peak_rss_kib()

    assert peak_traced_bytes < 16 * 1024 * 1024, (
        f"Streaming triage tracemalloc peak {peak_traced_bytes} exceeded 16 MiB"
    )
    if sys.platform != "win32":
        assert rss_before_kib is not None and rss_after_kib is not None
        assert (rss_after_kib - rss_before_kib) < 16 * 1024, (
            f"Streaming triage RSS delta {rss_after_kib - rss_before_kib} KiB exceeded 16 MiB"
        )
    else:
        assert rss_before_kib is None and rss_after_kib is None

    # Fresh-process RSS delta measurement (guards against pytest high-water-mark masking).
    mem_probe_code = (
        "import gc, json, sys, tracemalloc\n"
        "from mindie_agent.debugger.triage import triage_ascend_plog\n"
        "def rss_kib():\n"
        "    if sys.platform == 'win32':\n"
        "        return None\n"
        "    import resource\n"
        "    r = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)\n"
        "    return r // 1024 if sys.platform == 'darwin' else r\n"
        "gc.collect()\n"
        "r0 = rss_kib()\n"
        "tracemalloc.start()\n"
        "rep = triage_ascend_plog(root=sys.argv[1])\n"
        "_, peak = tracemalloc.get_traced_memory()\n"
        "tracemalloc.stop()\n"
        "r1 = rss_kib()\n"
        "rss_delta = r1 - r0 if r0 is not None and r1 is not None else None\n"
        "print(json.dumps({'peak_bytes': peak, 'rss_delta_kib': rss_delta, 'bytes_scanned': rep.bytes_scanned}))\n"
    )
    probe_out = run_owned(
        ProcessSpec(
            argv=(sys.executable, "-c", mem_probe_code, str(plog_dir)),
            deadline=Deadline.from_timeout(30.0),
            env_overrides=(("PYTHONPATH", str(REPO_ROOT)),),
        )
    )
    assert probe_out.outcome is OutcomeState.SUCCEEDED and probe_out.exit_code == 0, (
        probe_out.stderr.decode("utf-8", errors="replace")
    )
    probe_metrics = json.loads(probe_out.stdout.decode("utf-8"))
    assert probe_metrics["peak_bytes"] < 16 * 1024 * 1024
    if sys.platform != "win32":
        assert probe_metrics["rss_delta_kib"] < 16 * 1024

    # Validate frozen triage contract & root-cause selection.
    verify_triage_payload_contract(report)
    assert report.status == "diagnosed"
    assert report.executed_remotely is False
    assert report.remote_execution_guide is None
    assert report.files_scanned == 3
    assert report.bytes_scanned < total_dir_bytes
    assert report.root_cause_category == "aicore_exception"
    assert report.root_cause_code == "507015"
    assert report.root_cause_rank == 0
    assert report.root_cause_timestamp == "2026-11-29T10:05:12.111000"
    assert report.top_events[0].aicore_subunit == "MTE2"
    assert len(report.top_events) == MAX_TOP_EVENTS
    assert len(report.cascading_timeout_lines) == MAX_CASCADING_TIMEOUT_LINES
    assert all("pre-fault warmup" not in line for line in report.cascading_timeout_lines)
    assert all("SKIPPED_MIDDLE_SENTINEL_UNSEEN" not in ev.summary for ev in report.top_events)
    assert report.proc_audit and report.proc_audit.pid == 4242
    assert len(report.proc_audit.env_drift_warnings) == 2
    assert any("libascendcl.so" in lib for lib in report.proc_audit.loaded_ascend_libs)
    assert any("libhccl.so" in lib for lib in report.proc_audit.loaded_ascend_libs)
    assert all("libc.so.6" not in lib for lib in report.proc_audit.loaded_ascend_libs)

    # Prove 4 MiB head+tail cap on the single ~12 MiB rank0 file directly.
    single_report = triage_ascend_plog(files=[rank0_log])
    verify_triage_payload_contract(single_report)
    assert single_report.bytes_scanned <= MAX_FILE_READ_BYTES + 8192
    assert single_report.bytes_scanned < rank0_log.stat().st_size // 2
    assert all(
        "SKIPPED_MIDDLE_SENTINEL_UNSEEN" not in ev.summary for ev in single_report.top_events
    )

    # Real `python3 -I` execution of `build_remote_triage_script()` wired into `triage_ascend_plog`.
    expected_script = build_remote_triage_script()

    def _local_isolated_runner(
        target: str, script: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        assert target == "asc-node0"
        assert script == expected_script
        return _run_isolated_remote_script(script, payload)

    remote_single = triage_ascend_plog(
        target_spec=f"asc-node0:{rank0_log}",
        remote_runner=_local_isolated_runner,
    )
    verify_triage_payload_contract(remote_single)
    assert remote_single.executed_remotely is True
    assert remote_single.status == "diagnosed"
    assert remote_single.root_cause_category == "aicore_exception"
    assert remote_single.root_cause_code == "507015"
    assert remote_single.files_scanned == 1
    assert remote_single.bytes_scanned <= MAX_FILE_READ_BYTES + 8192
    assert all(
        "SKIPPED_MIDDLE_SENTINEL_UNSEEN" not in ev.summary for ev in remote_single.top_events
    )

    remote_dir = triage_ascend_plog(
        target_spec=f"asc-node0:{plog_dir}",
        remote_runner=_local_isolated_runner,
    )
    verify_triage_payload_contract(remote_dir)
    assert remote_dir.executed_remotely is True
    assert remote_dir.status == "diagnosed"
    assert remote_dir.files_scanned == 3
    assert remote_dir.bytes_scanned < total_dir_bytes
    assert len(remote_dir.cascading_timeout_lines) <= MAX_CASCADING_TIMEOUT_LINES
    assert len(remote_dir.top_events) == MAX_TOP_EVENTS


@pytest.mark.tier1
def test_remote_default_runner_resolution_contract() -> None:
    """Assert default remote runner resolution (#17) across check & debugger modules."""
    import mindie_agent.remote as remote_mod

    assert hasattr(remote_mod, "run_remote_python_json"), (
        "Bug #17: mindie_agent.remote must export run_remote_python_json for default remote triage/check"
    )
    default_runner = remote_mod.run_remote_python_json
    assert callable(default_runner)
    assert triage._resolve_default_remote_runner() is default_runner
    assert checkpoint._resolve_default_remote_runner() is default_runner
    assert env_check._resolve_default_remote_runner() is default_runner
    assert slim_moe._resolve_default_remote_runner() is default_runner


@pytest.mark.tier1
def test_checkpoint_and_env_preflight_local_and_remote_e2e(tmp_path: Path) -> None:
    """Exercise safetensors geometry, vllm-ascend env rules, read-only /proc and SHM, and isolated scripts."""
    # --- Part A1: Valid sharded W8A8 MoE checkpoint ---
    valid_dir = tmp_path / "ckpt_valid"
    valid_dir.mkdir()
    (valid_dir / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 64,
                "num_attention_heads": 2,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (valid_dir / "quant_model_description.json").write_text(
        json.dumps({"model_quant_type": "W8A8"}),
        encoding="utf-8",
    )
    shard1 = "model-00001-of-00002.safetensors"
    shard2 = "model-00002-of-00002.safetensors"
    _write_real_safetensors(
        valid_dir / shard1,
        [
            ("model.embed_tokens.weight", "BF16", [128, 64]),
            ("model.layers.0.self_attn.q_proj.weight", "I8", [64, 64]),
            ("model.layers.0.input_layernorm.weight", "BF16", [64]),
        ],
    )
    _write_real_safetensors(
        valid_dir / shard2,
        [
            ("model.layers.0.mlp.shared_expert.gate_proj.weight", "I8", [64, 64]),
            ("model.layers.0.mlp.experts.0.w1.weight", "I8", [128, 64]),
            ("model.layers.0.mlp.experts.0.w1.weight_scale", "F32", [128]),
        ],
    )
    (valid_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": shard1,
                    "model.layers.0.self_attn.q_proj.weight": shard1,
                    "model.layers.0.input_layernorm.weight": shard1,
                    "model.layers.0.mlp.shared_expert.gate_proj.weight": shard2,
                    "model.layers.0.mlp.experts.0.w1.weight": shard2,
                    "model.layers.0.mlp.experts.0.w1.weight_scale": shard2,
                }
            }
        ),
        encoding="utf-8",
    )

    valid_rep = check_checkpoint(valid_dir, tp_size=2, ep_size=4, per_die_hbm_gb=64.0)
    assert valid_rep.schema == "mindie-checkpoint-preflight/1"
    assert valid_rep.valid is True
    assert valid_rep.issues == ()
    assert valid_rep.shard_count == 2
    assert valid_rep.declared_quantization == "W8A8"
    assert valid_rep.head_dim == 32
    assert valid_rep.head_dim_elem_bytes == 2
    assert valid_rep.ub_32b_aligned is True
    by_role = {rb.role: rb for rb in valid_rep.role_breakdown}
    assert set(by_role) == {
        "routed_expert",
        "shared_expert",
        "attention",
        "lm_head_or_embed",
        "other",
    }
    # Verify per-Die divisor math: routed_expert / EP=4, attention / TP=2, other / 1.
    assert by_role["routed_expert"].per_die_bytes == (by_role["routed_expert"].total_bytes + 3) // 4
    assert by_role["attention"].per_die_bytes == (by_role["attention"].total_bytes + 1) // 2
    assert by_role["other"].per_die_bytes == by_role["other"].total_bytes

    # --- Part A2: MoE fake-quant OOM risk + Ascend 32B UB alignment fault ---
    bad_quant_ub_dir = tmp_path / "ckpt_fake_quant_ub"
    bad_quant_ub_dir.mkdir()
    (bad_quant_ub_dir / "config.json").write_text(
        json.dumps({"head_dim": 72, "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    (bad_quant_ub_dir / "quant_model_description.json").write_text(
        json.dumps({"model_quant_type": "W8A8"}),
        encoding="utf-8",
    )
    _write_real_safetensors(
        bad_quant_ub_dir / "model.safetensors",
        [
            ("model.layers.0.self_attn.q_proj.weight", "BF16", [72, 72]),
            ("model.layers.0.mlp.experts.0.gate_proj.weight", "BF16", [64, 64]),
        ],
    )
    bad_rep = check_checkpoint(bad_quant_ub_dir)
    assert bad_rep.valid is False
    assert bad_rep.ub_32b_aligned is False
    bad_codes = {iss.code for iss in bad_rep.issues}
    assert "moe_fake_quant_oom_risk" in bad_codes
    assert "ascend_ub_32b_unaligned" in bad_codes
    fq_issue = next(i for i in bad_rep.issues if i.code == "moe_fake_quant_oom_risk")
    assert fq_issue.affected_shards == ("model.safetensors",)

    # --- Part A3: Truncated shard + out-of-bounds offsets + path traversal ---
    corrupt_dir = tmp_path / "ckpt_corrupt"
    corrupt_dir.mkdir()
    # Create an outside file that traversal would read if unguarded.
    _write_real_safetensors(
        tmp_path / "escape.safetensors",
        [("model.embed_tokens.weight", "BF16", [16, 16])],
    )
    _write_real_safetensors(
        corrupt_dir / "oob.safetensors",
        [("model.layers.0.self_attn.q_proj.weight", "BF16", [32, 32])],
        truncate_bytes=64,
    )
    (corrupt_dir / "short_hdr.safetensors").write_bytes(b"\x01\x02\x03\x04")
    (corrupt_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "t_escape": "../escape.safetensors",
                    "t_missing": "missing.safetensors",
                    "t_oob": "oob.safetensors",
                    "t_short": "short_hdr.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    corrupt_rep = check_checkpoint(corrupt_dir)
    assert corrupt_rep.valid is False
    corrupt_codes = {iss.code for iss in corrupt_rep.issues}
    assert {
        "unsafe_shard_path",
        "missing_shard",
        "tensor_offset_out_of_bounds",
        "truncated_shard",
    }.issubset(corrupt_codes)
    assert "missing.safetensors" in corrupt_rep.missing_shards
    assert "oob.safetensors" in corrupt_rep.truncated_shards
    assert "short_hdr.safetensors" in corrupt_rep.truncated_shards

    # Real `python3 -I` execution of `build_remote_checkpoint_script()` on both bad & corrupt dirs.
    def _ckpt_isolated_runner(
        target: str, script: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        assert target == "asc-node1"
        return _run_isolated_remote_script(script, payload)

    remote_bad = check_checkpoint(
        f"asc-node1:{bad_quant_ub_dir}",
        remote_runner=_ckpt_isolated_runner,
    )
    assert remote_bad.executed_remotely is True
    assert remote_bad.valid is False
    assert remote_bad.ub_32b_aligned is False
    assert {"moe_fake_quant_oom_risk", "ascend_ub_32b_unaligned"}.issubset(
        {i.code for i in remote_bad.issues}
    )

    remote_corrupt = check_checkpoint(
        f"asc-node1:{corrupt_dir}",
        remote_runner=_ckpt_isolated_runner,
    )
    assert remote_corrupt.executed_remotely is True
    assert remote_corrupt.valid is False
    assert {
        "unsafe_shard_path",
        "missing_shard",
        "tensor_offset_out_of_bounds",
        "truncated_shard",
    }.issubset({i.code for i in remote_corrupt.issues})

    # Verify standalone script runs directly under `python3 -I` on valid checkpoint.
    raw_valid = _run_isolated_remote_script(
        build_remote_checkpoint_script(),
        {"model_dir": str(valid_dir), "tp_size": 2, "ep_size": 4, "per_die_hbm_gb": 64.0, "dtype": None},
    )
    assert raw_valid["valid"] is True
    assert raw_valid["ub_32b_aligned"] is True

    # --- Part B1: `check_env` all 4 vllm-ascend conflict rules + read-only `/proc/<pid>/environ` + SHM ---
    fake_proc = tmp_path / "env_proc"
    proc_pid_dir = fake_proc / "31337"
    proc_pid_dir.mkdir(parents=True)
    conflicting_env = {
        "ASCEND_TOOLKIT_HOME": "/usr/local/Ascend/ascend-toolkit/latest",
        "ASCEND_LAUNCH_BLOCKING": "1",
        "DUMP_GE_GRAPH": "2",
        "ASCEND_GLOBAL_LOG_LEVEL": "1",
        "ASCEND_CUSTOM_OPP_PATH": "/opt/ascend/vendors/custom_ops",
        "LD_LIBRARY_PATH": "/usr/local/lib",
        "HCCL_SOCKET_IFNAME": "eth0",
        "GLOO_SOCKET_IFNAME": "eth1",
        "TP_SOCKET_IFNAME": "lo",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:128",
    }
    (proc_pid_dir / "environ").write_bytes(
        b"".join(f"{k}={v}\x00".encode() for k, v in conflicting_env.items())
    )

    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    stale_shm = fake_shm / "hccl_rank0_stale"
    fresh_shm = fake_shm / "hccl_rank1_fresh"
    other_shm = fake_shm / "other_unrelated_seg"
    stale_shm.write_bytes(b"A" * 4096)
    fresh_shm.write_bytes(b"B" * 1024)
    other_shm.write_bytes(b"C" * 512)
    old_ts = time.time() - 3600.0
    os.utime(stale_shm, (old_ts, old_ts))

    env_rep = check_env(
        pid=31337,
        proc_root=fake_proc,
        check_shm=True,
        shm_dir=fake_shm,
        stale_after_sec=900,
        enable_custom_ops=True,
        multi_node=True,
        enable_sleep_mode=True,
    )
    assert env_rep.schema == "mindie-env-preflight/1"
    assert env_rep.valid is False
    assert env_rep.status == "invalid"
    assert env_rep.pid_inspected == 31337
    assert env_rep.deletion_authorized is False
    expected_env_conflicts = {
        "aclgraph_launch_blocking_conflict",
        "missing_custom_op_library_path",
        "multinode_socket_ifname_mismatch",
        "npu_allocator_fragmentation_hazard",
    }
    assert env_rep.host_probe is not None
    if not env_rep.host_probe.davinci_devices:
        expected_env_conflicts.add("davinci_devices_missing")
    assert {c.code for c in env_rep.conflicts} == expected_env_conflicts
    warning_codes = {w.code for w in env_rep.warnings}
    assert "stale_hccl_shm_detected" in warning_codes
    assert "aclgraph_launch_blocking_conflict" in warning_codes
    assert "npu_allocator_fragmentation_hazard" in warning_codes
    assert env_rep.shm_entries_scanned == 2
    assert len(env_rep.stale_hccl_shm) == 2
    assert all(item.deletion_authorized is False for item in env_rep.stale_hccl_shm)
    stale_entries = [e for e in env_rep.stale_hccl_shm if e.stale_candidate]
    fresh_entries = [e for e in env_rep.stale_hccl_shm if not e.stale_candidate]
    assert len(stale_entries) == 1
    assert stale_entries[0].path.endswith("hccl_rank0_stale")
    assert stale_entries[0].suggested_cleanup_cmd.startswith("rm -f -- ")
    assert len(fresh_entries) == 1
    # Strictly read-only: every file in fake_shm must remain untouched!
    assert stale_shm.exists() and stale_shm.stat().st_size == 4096
    assert fresh_shm.exists() and fresh_shm.stat().st_size == 1024
    assert other_shm.exists()

    # Dynamic-shape/MoE Rule 4 check (expandable_segments:False -> error) + clean compliant env.
    moe_bad = check_env(
        env={"PYTORCH_NPU_ALLOC_CONF": "expandable_segments:False"},
        dynamic_shape_or_moe=True,
    )
    assert moe_bad.valid is False
    assert {c.code for c in moe_bad.conflicts} == {"npu_allocator_fragmentation_hazard"}

    clean_env = check_env(
        env={
            "ASCEND_LAUNCH_BLOCKING": "0",
            "ASCEND_CUSTOM_OPP_PATH": "/opt/ascend/vendors/custom_ops",
            "LD_LIBRARY_PATH": "/opt/ascend/vendors/custom_ops/op_api/lib:/usr/local/lib",
            "HCCL_SOCKET_IFNAME": "eth0",
            "GLOO_SOCKET_IFNAME": "eth0",
            "TP_SOCKET_IFNAME": "eth0",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        },
        enable_custom_ops=True,
        multi_node=True,
        dynamic_shape_or_moe=True,
    )
    assert clean_env.valid is True
    assert clean_env.status == "ok"
    assert clean_env.conflicts == ()
    assert clean_env.warnings == ()

    # --- Part B2: Real `python3 -I` execution of `build_remote_env_script()` ---
    def _env_isolated_runner(
        target: str, script: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        assert target == "asc-node2"
        return _run_isolated_remote_script(
            script,
            payload,
            env_overrides=tuple(conflicting_env.items()),
        )

    remote_env = check_env(
        target="asc-node2",
        check_shm=True,
        shm_dir=fake_shm,
        stale_after_sec=900,
        enable_custom_ops=True,
        multi_node=True,
        enable_sleep_mode=True,
        remote_runner=_env_isolated_runner,
    )
    assert remote_env.executed_remotely is True
    assert remote_env.valid is False
    assert remote_env.deletion_authorized is False
    assert {c.code for c in remote_env.conflicts} == expected_env_conflicts
    assert any(e.stale_candidate and e.path.endswith("hccl_rank0_stale") for e in remote_env.stale_hccl_shm)
    assert all(e.deletion_authorized is False for e in remote_env.stale_hccl_shm)
    assert stale_shm.exists() and fresh_shm.exists()

    raw_env = _run_isolated_remote_script(
        build_remote_env_script(),
        {"check_shm": True, "shm_dir": str(fake_shm), "stale_after_sec": 900},
        env_overrides=(("ASCEND_LAUNCH_BLOCKING", "1"),),
    )
    assert raw_env["deletion_authorized"] is False
    assert raw_env["env"]["ASCEND_LAUNCH_BLOCKING"] == "1"
    assert raw_env["shm_entries_scanned"] == 2


@pytest.mark.tier1
def test_safe_capsule_v2_dir_and_tar_dedup_allowlist_and_tamper_e2e(tmp_path: Path) -> None:
    """Track 3: Safe Capsule v2 (dir + .mcap.tar) zero-pickle U8 safetensors, pre/post_delta dedup, allowlist & tamper checks."""
    cls_key = "e2e_suite5_layer_cfg"
    register_safe_dataclass(cls_key, _CapsuleLayerCfg)
    try:
        # Build real ctypes-backed CPU buffers (0 torch, 0 pickle).
        shared_bytes = struct.pack("<32f", *[float(i) * 0.5 for i in range(32)])  # 128 bytes
        unchanged_bytes = bytes((i * 7 + 3) % 256 for i in range(256))
        pre_mut_bytes = bytes((i * 11 + 1) % 256 for i in range(256))
        post_mut_bytes = bytes((i * 13 + 9) % 256 for i in range(256))

        shared_storage = _CpuBufferStorage(shared_bytes)
        unchanged_storage_pre = _CpuBufferStorage(unchanged_bytes)
        unchanged_storage_post = _CpuBufferStorage(unchanged_bytes)  # distinct storage, identical bytes!
        mut_storage_pre = _CpuBufferStorage(pre_mut_bytes)
        mut_storage_post = _CpuBufferStorage(post_mut_bytes)

        # Two views aliasing the same underlying storage prove intra-snapshot storage dedup.
        view_a = _CpuStridedTensor(
            shared_storage, dtype="float32", shape=(8,), stride=(1,), storage_offset=0, element_size=4
        )
        view_b = _CpuStridedTensor(
            shared_storage, dtype="float32", shape=(8,), stride=(1,), storage_offset=8, element_size=4
        )
        t_unchanged_pre = _CpuStridedTensor(
            unchanged_storage_pre, dtype="uint8", shape=(256,), stride=(1,), storage_offset=0, element_size=1
        )
        t_unchanged_post = _CpuStridedTensor(
            unchanged_storage_post, dtype="uint8", shape=(256,), stride=(1,), storage_offset=0, element_size=1
        )
        t_mut_pre = _CpuStridedTensor(
            mut_storage_pre, dtype="uint8", shape=(256,), stride=(1,), storage_offset=0, element_size=1
        )
        t_mut_post = _CpuStridedTensor(
            mut_storage_post, dtype="uint8", shape=(256,), stride=(1,), storage_offset=0, element_size=1
        )

        # Exercise all 12 allowed Safe Capsule v2 node types.
        pre_tree: dict[str | int, Any] = {
            "none_val": None,
            "flag": True,
            "count": 42,
            "floats": [1.25, float("nan"), float("inf"), float("-inf")],
            "label": "ascend-910b-prefill",
            "raw": b"\x00\x01\xfe\xff",
            "mut_raw": bytearray(b"mutable-bytes"),
            "pair": (view_a, view_b),
            "tag": _StepTag(step=7, phase="forward"),
            "cfg": _CapsuleLayerCfg(layer_id=3, op_name="rmsnorm", scale=0.125),
            "unchanged": t_unchanged_pre,
            "mutated": t_mut_pre,
            99: "int-key-allowed",
        }
        post_tree: dict[str, Any] = {
            "unchanged": t_unchanged_post,
            "mutated": t_mut_post,
            "status": "ok",
        }

        # 1) Directory save (zlib compression) -> inspect -> load round-trip.
        cap_dir = tmp_path / "capsule_dir"
        manifest = save_capsule(
            cap_dir,
            pre_tree,
            post_tree=post_tree,
            compression="zlib",
            allow_cli_zstd=False,
        )
        assert manifest.schema == CAPSULE_SCHEMA_VERSION
        assert manifest.compression == "zlib"
        assert (cap_dir / "SHA256SUMS").is_file()
        assert (cap_dir / "manifest.json").is_file()
        assert (cap_dir / "pre.safetensors.zlib").is_file()
        assert (cap_dir / "post_delta.safetensors.zlib").is_file()
        assert not list(cap_dir.glob("*.pkl")) and not list(cap_dir.glob("*.pt"))
        assert "torch" not in sys.modules and "torch_npu" not in sys.modules

        # Prove intra-pre dedup (4 views across 3 distinct storages) & pre/post_delta dedup.
        assert len(manifest.pre_storage_index) == 3
        assert len(manifest.post_storage_index) == 2
        dedup_entries = [e for e in manifest.post_storage_index if e.blob == "pre"]
        delta_entries = [e for e in manifest.post_storage_index if e.blob == "post_delta"]
        assert len(dedup_entries) == 1
        (original_block,) = [
            entry for entry in manifest.pre_storage_index
            if entry.sha256 == hashlib.sha256(unchanged_bytes).hexdigest()
        ]
        assert dedup_entries[0].dedup_ref_storage_key == original_block.storage_key
        assert dedup_entries[0].sha256 == hashlib.sha256(unchanged_bytes).hexdigest()
        assert len(delta_entries) == 1
        assert delta_entries[0].dedup_ref_storage_key is None
        assert delta_entries[0].sha256 == hashlib.sha256(post_mut_bytes).hexdigest()

        inspected = inspect_capsule(cap_dir)
        assert inspected == manifest

        def _pure_tensor_factory(
            view_node: Mapping[str, Any],
            _entry: Any,
            payload: bytes,
        ) -> dict[str, Any]:
            return {
                "dtype": view_node["dtype"],
                "shape": list(view_node["shape"]),
                "offset": view_node["offset"],
                "payload": payload,
            }

        loaded = load_capsule(cap_dir, reconstruct_tensors=False, tensor_factory=_pure_tensor_factory)
        assert loaded.manifest == manifest
        assert loaded.pre_tree["none_val"] is None
        assert loaded.pre_tree["flag"] is True
        assert loaded.pre_tree["count"] == 42
        assert loaded.pre_tree["floats"][0] == 1.25
        assert math.isnan(loaded.pre_tree["floats"][1])
        assert math.isinf(loaded.pre_tree["floats"][2]) and loaded.pre_tree["floats"][2] > 0
        assert math.isinf(loaded.pre_tree["floats"][3]) and loaded.pre_tree["floats"][3] < 0
        assert loaded.pre_tree["raw"] == b"\x00\x01\xfe\xff"
        assert isinstance(loaded.pre_tree["mut_raw"], bytearray)
        assert bytes(loaded.pre_tree["mut_raw"]) == b"mutable-bytes"
        assert loaded.pre_tree["tag"].step == 7 and loaded.pre_tree["tag"].phase == "forward"
        assert loaded.pre_tree["cfg"] == _CapsuleLayerCfg(layer_id=3, op_name="rmsnorm", scale=0.125)
        assert loaded.pre_tree[99] == "int-key-allowed"
        assert loaded.pre_tree["pair"][0]["payload"] == shared_bytes[:64]
        assert loaded.pre_tree["pair"][1]["payload"] == shared_bytes[:64]
        assert loaded.pre_tree["unchanged"]["payload"] == unchanged_bytes
        assert loaded.pre_tree["mutated"]["payload"] == pre_mut_bytes
        assert loaded.post_tree["unchanged"]["payload"] == unchanged_bytes
        assert loaded.post_tree["mutated"]["payload"] == post_mut_bytes

        # 2) `.mcap.tar` archive round-trip (compression="none" -> verify raw U8 safetensors header!).
        tar_path = tmp_path / "replay_run.mcap.tar"
        tar_manifest = save_capsule(
            tar_path,
            pre_tree,
            post_tree=post_tree,
            compression="none",
        )
        assert tar_path.is_file()
        with tarfile.open(tar_path, mode="r") as tf:
            names = sorted(tf.getnames())
            assert names == ["SHA256SUMS", "manifest.json", "post_delta.safetensors", "pre.safetensors"]
            pre_raw_path = tmp_path / "extracted_pre.safetensors"
            member = tf.getmember("pre.safetensors")
            assert member.isfile() and member.size == tar_manifest.pre_blob.raw_safetensors_bytes
            with tf.extractfile(member) as extracted_pre:
                raw_pre = extracted_pre.read()
            assert hashlib.sha256(raw_pre).hexdigest() == tar_manifest.pre_blob.sha256
            pre_raw_path.write_bytes(raw_pre)
            st_header = read_safetensors_header(pre_raw_path)
            assert all(t.dtype == "U8" for t in st_header.tensors)
            u8_blocks = read_u8_safetensors_blocks(pre_raw_path)
            assert len(u8_blocks) == 3

        assert inspect_capsule(tar_path) == tar_manifest
        loaded_tar = load_capsule(
            tar_path, reconstruct_tensors=False, tensor_factory=_pure_tensor_factory
        )
        assert loaded_tar.post_tree["unchanged"]["payload"] == unchanged_bytes
        assert loaded_tar.post_tree["mutated"]["payload"] == post_mut_bytes

        # 3) Strict 12-type allowlist rejection (`UnsupportedContainerTypeError`).
        class _DisallowedEvilObj:
            def __reduce__(self) -> tuple[Any, ...]:
                return (os.system, ("echo pwned",))

        cyclic_list: list[Any] = []
        cyclic_list.append(cyclic_list)
        bad_payloads: list[Any] = [
            {"evil": _DisallowedEvilObj()},
            {"bad_set": {1, 2, 3}},
            {"unregistered_dc": _UnregisteredCfg(secret_tag="x")},
            {(1, 2): "tuple_key_disallowed"},
            cyclic_list,
        ]
        for idx, bad_obj in enumerate(bad_payloads):
            rejected_dir = tmp_path / f"rejected_{idx}"
            with pytest.raises(UnsupportedContainerTypeError):
                save_capsule(rejected_dir, bad_obj, compression="none")
            assert not rejected_dir.exists()

        # 4) Verify-first tamper rejection (`CapsuleIntegrityError`): blob, manifest, SHA256SUMS, and tar.
        # 4a. Tampered compressed blob byte
        tamper_blob_dir = tmp_path / "tamper_blob"
        shutil.copytree(cap_dir, tamper_blob_dir)
        blob_path = tamper_blob_dir / "pre.safetensors.zlib"
        raw_blob = bytearray(blob_path.read_bytes())
        raw_blob[-1] ^= 0xFF
        blob_path.write_bytes(bytes(raw_blob))
        with pytest.raises(CapsuleIntegrityError):
            inspect_capsule(tamper_blob_dir)
        with pytest.raises(CapsuleIntegrityError):
            load_capsule(tamper_blob_dir)

        # 4b. Tampered manifest.json
        tamper_manifest_dir = tmp_path / "tamper_manifest"
        shutil.copytree(cap_dir, tamper_manifest_dir)
        manifest_file = tamper_manifest_dir / "manifest.json"
        manifest_file.write_text(
            manifest_file.read_text(encoding="utf-8") + " ",
            encoding="utf-8",
        )
        with pytest.raises(CapsuleIntegrityError):
            inspect_capsule(tamper_manifest_dir)
        with pytest.raises(CapsuleIntegrityError):
            load_capsule(tamper_manifest_dir)

        # 4c. Tampered SHA256SUMS (malformed line & path traversal entry)
        tamper_sums_dir = tmp_path / "tamper_sums"
        shutil.copytree(cap_dir, tamper_sums_dir)
        sums_file = tamper_sums_dir / "SHA256SUMS"
        sums_file.write_text(
            sums_file.read_text(encoding="utf-8") + f"{'0' * 64}  ../outside.bin\n",
            encoding="utf-8",
        )
        with pytest.raises(CapsuleIntegrityError):
            inspect_capsule(tamper_sums_dir)
        with pytest.raises(CapsuleIntegrityError):
            load_capsule(tamper_sums_dir)

        # 4d. Tampered SHA256SUMS hash mismatch even when manifest updated without matching blob hash
        tamper_cross_dir = tmp_path / "tamper_cross"
        shutil.copytree(cap_dir, tamper_cross_dir)
        m_obj = json.loads((tamper_cross_dir / "manifest.json").read_text(encoding="utf-8"))
        m_obj["pre_blob"]["sha256"] = "f" * 64
        new_m_bytes = (json.dumps(m_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
        (tamper_cross_dir / "manifest.json").write_bytes(new_m_bytes)
        # Re-sign SHA256SUMS for the tampered manifest so cross-check catches manifest vs SHA256SUMS mismatch.
        new_sums_lines: list[str] = []
        for fname in ("manifest.json", "post_delta.safetensors.zlib", "pre.safetensors.zlib"):
            digest = hashlib.sha256((tamper_cross_dir / fname).read_bytes()).hexdigest()
            new_sums_lines.append(f"{digest}  {fname}\n")
        (tamper_cross_dir / "SHA256SUMS").write_text("".join(new_sums_lines), encoding="utf-8")
        with pytest.raises(CapsuleIntegrityError):
            inspect_capsule(tamper_cross_dir)

        # 4e. Tampered `.mcap.tar` archive member
        tamper_tar = tmp_path / "tampered.mcap.tar"
        tamper_stage = tmp_path / "tamper_tar_stage"
        tamper_stage.mkdir()
        with tarfile.open(tar_path, mode="r") as tf:
            for member in tf.getmembers():
                assert member.isfile()
                with tf.extractfile(member) as src:
                    data = bytearray(src.read())
                assert len(data) == member.size
                if member.name == "pre.safetensors":
                    data[-1] ^= 0x55
                (tamper_stage / member.name).write_bytes(bytes(data))
        with tarfile.open(tamper_tar, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for name in ("SHA256SUMS", "manifest.json", "post_delta.safetensors", "pre.safetensors"):
                tf.add(tamper_stage / name, arcname=name, recursive=False)
        with pytest.raises(CapsuleIntegrityError):
            load_capsule(tamper_tar)
    finally:
        capsule._SAFE_DATACLASS_REGISTRY.pop(cls_key, None)


@pytest.mark.tier1
def test_diagnostics_ring_outbox_and_bundle_e2e(tmp_path: Path) -> None:
    """Track 4: 4-slot ring rotation & real flock contention drop, 2-table WITHOUT ROWID Outbox & 7d TTL, and <=1 MiB redacted bundle."""
    diag_root = tmp_path / "diag_e2e"
    try:
        # --- Part 1: `diagnostics.ring` 4-slot fixed rotation + sensitive attribute filtering ---
        comp = "ring_rot_e2e"
        comp_dir = diag_root / "logs" / comp
        recorded_ids: list[str] = []
        for idx in range(28):
            inc_id = record_failure(
                comp,
                f"op_step_{idx}",
                RuntimeError(f"synthetic_fault_{idx}"),
                attributes={
                    "step": idx,
                    "detail": f"pad_{idx:03d}_" + ("x" * 180),
                    "api_key": "must_be_dropped_by_hot_filter",
                    "password": "must_be_dropped_by_hot_filter",
                    "stdout": "must_be_dropped_by_hot_filter",
                },
                diagnostics_root=diag_root,
                slot_max_bytes=1400,
            )
            recorded_ids.append(inc_id)

        assert len(recorded_ids) == 28
        for slot_idx in range(4):
            assert (comp_dir / f"slot-{slot_idx}.jsonl").is_file()
        assert not (comp_dir / "slot-4.jsonl").exists()
        assert (comp_dir / RING_LOCK_FILENAME).is_file()
        assert not (diag_root / "reporter.sqlite3").exists()

        # Verify every line across all 4 slots is valid bounded JSON with sensitive keys stripped.
        seen_events = 0
        for slot_idx in range(4):
            for raw_line in (comp_dir / f"slot-{slot_idx}.jsonl").read_bytes().splitlines():
                assert len(raw_line) <= ENTRY_MAX_BYTES
                evt = json.loads(raw_line.decode("ascii"))
                assert evt["schema"] == DIAG_EVENT_SCHEMA
                attr_keys = {pair[0] for pair in evt["attributes"]}
                assert attr_keys.isdisjoint({"api_key", "password", "stdout"})
                assert "must_be_dropped_by_hot_filter" not in raw_line.decode("ascii")
                seen_events += 1
        assert seen_events > 0

        # Real cross-process POSIX `flock` contention -> immediate non-blocking drop (0ms stall).
        if sys.platform != "win32":
            lock_path = comp_dir / RING_LOCK_FILENAME
            locker_script = (
                "import fcntl, os, sys\n"
                "fd = os.open(sys.argv[1], os.O_RDWR)\n"
                "fcntl.flock(fd, fcntl.LOCK_EX)\n"
                "sys.stdout.write('LOCKED\\n')\n"
                "sys.stdout.flush()\n"
                "sys.stdin.readline()\n"
                "fcntl.flock(fd, fcntl.LOCK_UN)\n"
                "os.close(fd)\n"
            )
            holder = spawn_owned(
                SpawnSpec(
                    argv=(sys.executable, "-I", "-c", locker_script, str(lock_path)),
                )
            )
            try:
                ready = holder.stdout.readline().decode("utf-8", errors="replace").strip()
                assert ready == "LOCKED"

                rec = get_recorder(comp, diagnostics_root=diag_root, slot_max_bytes=1400)
                dropped_before = rec.dropped_records
                from mindie_agent.core.outcome import MindieCoreError
                t_start = time.monotonic()
                with pytest.raises(MindieCoreError) as exc_info:
                    record_failure(
                        comp,
                        "contended_op",
                        RuntimeError("contended_boom"),
                        diagnostics_root=diag_root,
                        slot_max_bytes=1400,
                    )
                elapsed_s = time.monotonic() - t_start
                assert exc_info.value.error_code == "DIAG_INCIDENT_RECORDING_FAILED"
                assert elapsed_s < 0.5, f"Contended ring write blocked for {elapsed_s:.3f}s"
                assert rec.dropped_records == dropped_before + 1
                assert rec.logging_failed is True
                slot0_text = (comp_dir / "slot-0.jsonl").read_text(encoding="utf-8")
                assert "contended_op" not in slot0_text
            finally:
                try:
                    holder.stdin.write(b"release\n")
                    holder.stdin.flush()
                    holder.stdin.close()
                except OSError:
                    pass
                holder.wait(timeout=5.0)
                holder.close()

            # Once lock is released, recording succeeds immediately.
            recovered_id = record_failure(
                comp,
                "post_contention_op",
                RuntimeError("recovered"),
                diagnostics_root=diag_root,
                slot_max_bytes=1400,
            )
            assert recovered_id in (comp_dir / "slot-0.jsonl").read_text(encoding="utf-8")

        # --- Part 2: `diagnostics.outbox.Outbox` 0-write absent DB, 2-table WITHOUT ROWID, begin_post & 7d TTL ---
        db_path = diag_root / "reporter.sqlite3"
        assert not db_path.exists()
        absent_summary = Outbox.read_summary(db_path)
        assert absent_summary.initialized is False
        assert absent_summary.corrupted is False
        assert absent_summary.counts == ()
        # Strictly zero disk writes on absent DB!
        assert not db_path.exists()
        assert not db_path.with_name(db_path.name + "-wal").exists()
        assert not db_path.with_name(db_path.name + ".init.lock").exists()

        base_t = 1_700_000_000.0
        after_7d = base_t + PENDING_TTL_SECONDS + 15.0

        def _enqueue_case(ob: Outbox, fp: str, inc: str, seen_at: float) -> None:
            ok = ob.enqueue(
                fingerprint=fp,
                build_fingerprint="0.2.0+abc123",
                fault_signature=f"sig:{fp}",
                incident_id=inc,
                component="debugger",
                operation="triage",
                repository="Ascend/MindIE-Agent",
                provider="github",
                consent_revision=1,
                consent_json='{"tier":"minimal"}',
                payload_json='{"title":"synthetic issue"}',
                seen_at=seen_at,
            )
            assert ok is True

        with Outbox.open_writable(db_path) as ob:
            # Verify 2-table WITHOUT ROWID schema directly in sqlite_master.
            inspection = SqlitePolicy(readonly=True, create=False)
            raw_conn = open_database(db_path, policy=SqlitePolicy(create=False))
            assert raw_conn is not None
            with closing(raw_conn):
                rows = raw_conn.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type='table'"
                ).fetchall()
                tables = {str(r[0]): str(r[1]) for r in rows}
                assert set(tables) == {"meta", "outbox"}
                assert "WITHOUT ROWID" in tables["meta"].upper()
                assert "WITHOUT ROWID" in tables["outbox"].upper()
                jmode = raw_conn.execute("PRAGMA journal_mode").fetchone()[0]
                assert str(jmode).lower() == "wal"

            _enqueue_case(ob, "fp_stale_pending", "1" * 32, base_t)
            _enqueue_case(ob, "fp_fresh_pending", "2" * 32, after_7d - 60.0)
            _enqueue_case(ob, "fp_uncertain", "3" * 32, base_t)
            _enqueue_case(ob, "fp_retry", "4" * 32, base_t)
            _enqueue_case(ob, "fp_published", "5" * 32, base_t)

            drain_lease = "lease-e2e-1"
            claimed = ob.claim_batch(
                10,
                lease_token=drain_lease,
                lease_ttl_s=300.0,
                now=base_t + 1.0,
            )
            claimed_fps = {e.fingerprint for e in claimed}
            assert {"fp_uncertain", "fp_retry", "fp_published"}.issubset(claimed_fps)

            # Write-before-POST iron rule: `begin_post` commits `uncertain` + `attempt_timestamp`.
            unc_entry = ob.begin_post("fp_uncertain", lease_token=drain_lease, now=base_t + 2.0)
            assert unc_entry.state == "uncertain"
            assert unc_entry.attempts == 1
            assert unc_entry.attempt_timestamp == base_t + 2.0
            # Verify persisted on disk via an independent read-only connection before any POST.
            ro_conn = open_database(db_path, policy=inspection)
            assert ro_conn is not None
            with closing(ro_conn):
                st_row = ro_conn.execute(
                    "SELECT state, attempts, attempt_timestamp FROM outbox WHERE fingerprint=?",
                    ("fp_uncertain",),
                ).fetchone()
                assert st_row == ("uncertain", 1, base_t + 2.0)

            ob.mark_retry(
                "fp_retry",
                next_attempt=base_t + 600.0,
                last_error="http_503",
                now=base_t + 3.0,
            )
            ob.begin_post("fp_published", lease_token=drain_lease, now=base_t + 4.0)
            ob.mark_published(
                "fp_published",
                issue_number=101,
                issue_url="https://github.com/Ascend/MindIE-Agent/issues/101",
                lease_token=drain_lease,
                now=base_t + 5.0,
            )
            ob.release_lease("fp_stale_pending", lease_token=drain_lease, now=base_t + 6.0)
            ob.release_lease("fp_fresh_pending", lease_token=drain_lease, now=base_t + 6.0)

            # 7d TTL MUST expire ONLY untouched `state='pending' AND attempts=0`.
            expired_count = ob.expire_stale_pending(now=after_7d)
            assert expired_count == 1

            e_stale = ob.get_entry("fp_stale_pending")
            e_fresh = ob.get_entry("fp_fresh_pending")
            e_unc = ob.get_entry("fp_uncertain")
            e_retry = ob.get_entry("fp_retry")
            e_pub = ob.get_entry("fp_published")
            assert e_stale is not None and e_stale.state == "expired"
            assert e_stale.last_error == "pending_ttl_7d_expired"
            assert e_fresh is not None and e_fresh.state == "pending"
            assert e_unc is not None and e_unc.state == "uncertain"
            assert e_retry is not None and e_retry.state == "retry"
            assert e_pub is not None and e_pub.state == "published" and e_pub.issue_number == 101

        summary = Outbox.read_summary(db_path)
        assert summary.initialized is True
        assert summary.corrupted is False
        counts = dict(summary.counts)
        assert counts == {
            "pending": 1,
            "retry": 1,
            "uncertain": 1,
            "published": 1,
            "expired": 1,
        }

        # Honest corruption reporting without recreating or wiping.
        corrupt_db = diag_root / "corrupt.sqlite3"
        corrupt_db.write_bytes(b"")
        corrupt_summary = Outbox.read_summary(corrupt_db)
        assert corrupt_summary.initialized is True
        assert corrupt_summary.corrupted is True
        assert corrupt_summary.error == "outbox_corrupted"
        assert corrupt_db.stat().st_size == 0

        # --- Part 3: `diagnostics.bundle_doctor` redaction drop + `<= 1 MiB` bound ---
        bundle_root = tmp_path / "diag_bundle_root"
        secret_pat = "ghp_" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456"
        secret_pem = "-----BEGIN " + "RSA PRIVATE KEY-----"
        secret_url = "https://" + "svcuser:supersecretpass99" + "@internal.example.com/api"

        # Check write-time redaction while all three events are still in the active slot.
        for idx, secret_val in enumerate((secret_pat, secret_pem, secret_url)):
            record_failure(
                "bundle_comp",
                f"redacted_op_{idx}",
                RuntimeError("leaky_runtime_err"),
                attributes={"note": f"context={secret_val}"},
                diagnostics_root=bundle_root,
            )
        slot0 = bundle_root / "logs" / "bundle_comp" / "slot-0.jsonl"
        redacted_lines = slot0.read_text(encoding="utf-8").splitlines()
        assert len(redacted_lines) == 3
        assert all(secret_pat not in line for line in redacted_lines)
        assert all(secret_pem not in line for line in redacted_lines)
        assert all("supersecretpass99" not in line for line in redacted_lines)

        # Record clean events whose total serialized size exceeds 1 MiB to prove the 1 MiB output cap.
        large_clean_attrs = {f"k{i}": ("v" * 450) for i in range(6)}  # ~2.8 KiB/event
        for idx in range(460):
            record_failure(
                "bundle_comp",
                f"clean_op_{idx}",
                RuntimeError("clean_runtime_err"),
                attributes={"seq": idx, **large_clean_attrs},
                diagnostics_root=bundle_root,
            )

        slot0_text = slot0.read_text(encoding="utf-8")
        # These path fragments survive projection and trigger the outbound leak verifier.
        residual_paths = (
            "%2525252FUsers%2525252Falice%2525252Fprivate%2525252Fcapture.log",
            "[REDACTED:DIAGNOSTIC] Private Fixtures/capture.log",
            r"[REDACTED:DIAGNOSTIC] Private Fixtures\capture.log",
        )
        template_rec = json.loads(redacted_lines[0])
        raw_leaky_lines = []
        for idx, residual in enumerate(residual_paths):
            rec = {**template_rec, "operation": f"leaky_op_{idx}", "attributes": [["note", residual]]}
            raw_leaky_lines.append(json.dumps(rec, ensure_ascii=False))
        slot0.write_text("\n".join(raw_leaky_lines) + "\n" + slot0_text, encoding="utf-8", newline="\n")
        # Bundle scans newest mtime first. Give the active slot a distinct lead over rotated slots.
        for slot in slot0.parent.glob("slot-*.jsonl"):
            mtime = base_t + 2.0 if slot == slot0 else base_t
            os.utime(slot, (mtime, mtime))

        public_out = tmp_path / "support_public.json"
        pub_receipt, pub_text = build_bundle(
            logs_root=bundle_root / "logs",
            mode="public",
            output_path=public_out,
        )
        assert pub_receipt.schema == BUNDLE_SCHEMA
        assert pub_receipt.mode == "public"
        assert pub_receipt.events_dropped_redaction == 3
        assert 0 < pub_receipt.events_included < 460
        assert pub_receipt.output_bytes <= BUNDLE_MAX_OUTPUT_BYTES
        assert pub_receipt.output_bytes > 512 * 1024
        assert pub_receipt.output_path == str(public_out)
        assert public_out.is_file()
        assert public_out.read_bytes() == pub_text.encode("utf-8")
        assert hashlib.sha256(pub_text.encode("utf-8")).hexdigest() == pub_receipt.content_sha256
        assert secret_pat not in pub_text
        assert secret_pem not in pub_text
        assert "supersecretpass99" not in pub_text

        issue_out = tmp_path / "support_issue.json"
        issue_receipt = create_bundle(
            logs_root=bundle_root / "logs",
            mode="issue",
            output_path=issue_out,
            max_output_bytes=8192,
        )
        assert issue_receipt.mode == "issue"
        assert issue_receipt.output_bytes <= 8192
        assert issue_receipt.events_dropped_redaction == 3
        assert issue_receipt.events_included >= 1
        issue_payload = json.loads(issue_out.read_text(encoding="utf-8"))
        assert issue_payload["events"]
        for evt in issue_payload["events"]:
            assert "timestamp_utc" not in evt
            assert "correlation" not in evt
            assert "pid" not in evt
    finally:
        close_all_recorders()
