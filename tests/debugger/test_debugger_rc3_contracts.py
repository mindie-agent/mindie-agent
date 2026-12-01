# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""RC3 contract & TRUE-RED guards for `mindie_agent.debugger` (PERF-006/009/024/028/029, RT-10, cli_kit)."""

from __future__ import annotations

import hashlib
import json
import os
import random
import stat
import struct
import sys
import time
import tracemalloc
import zlib
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.debugger import capsule as cap
from mindie_agent.debugger.cli import (
    cmd_compare_traces,
    cmd_decode_code,
    cmd_slim_moe,
    cmd_triage,
    cmd_watch,
)
from mindie_agent.debugger.cli import main as debug_cli_main
from mindie_agent.debugger.triage import (
    MAX_DISCOVERY_CANDIDATES,
    MAX_DISCOVERY_DIRS,
    MAX_FILE_READ_BYTES,
    _discover_log_files,
    build_remote_triage_script,
    triage_ascend_plog,
)
from tests.debugger import import_cpu_torch, run_remote_script

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_ENVELOPE_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "outcome",
        "op_id",
        "submission",
        "is_error",
        "exit_code",
        "payload",
        "spill",
        "error_code",
        "message",
        "remediation",
        "input_repair",
        "reportable",
        "receipt_unconfirmed",
        "receipt_warning",
    }
)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> Path:
    header: dict[str, Any] = {}
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + bytes(payload))
    return path


def _run_remote_triage_isolated(script: str, payload: dict[str, Any]) -> dict[str, Any]:
    proc = run_remote_script(script, payload)
    assert proc.outcome is OutcomeState.SUCCEEDED, proc.stderr.decode(errors="replace")
    return json.loads(proc.stdout)


@pytest.mark.tier1
@pytest.mark.parametrize("compression", ["zlib", "zstd"])
def test_capsule_decompression_rejects_oversize_frame_with_bounded_memory(
    tmp_path: Path, compression: str
) -> None:
    try:
        mode, backend = cap.resolve_compression_backend(compression)
    except cap.MissingCompressionBackendError as exc:
        if compression != "zstd":
            raise
        pytest.skip(str(exc))

    assert mode == compression
    raw = bytes(32 * 1024 * 1024)
    frame = tmp_path / "oversize.compressed"
    compressed_bytes, _ = cap._compress_stream_to_file(raw, frame, mode, backend)
    assert compressed_bytes < 64 * 1024
    limit = 64 * 1024
    dest = tmp_path / "oversize.out"

    tracemalloc.start()
    try:
        with pytest.raises(cap.CapsuleIntegrityError, match="exceeds limit"):
            cap._decompress_file_to_safetensors(frame, dest, mode, max_uncompressed_bytes=limit)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert dest.stat().st_size <= limit
    assert peak_bytes < 4 * 1024 * 1024


@pytest.mark.tier1
def test_capsule_streaming_compression_and_atomic_overwrite_memory_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Allocate 16 MiB incompressible blob BEFORE starting tracemalloc.
    blob_size = 16 * 1024 * 1024
    raw_blob = random.Random(2026).randbytes(blob_size)
    max_extra_heap = int(blob_size * 0.25)  # 4 MiB max extra heap (<= 1.25x total RAM; < 8 MiB target)

    # 1. zlib streaming compression must NOT buffer full compressed output in RAM.
    zlib_dest = tmp_path / "stream.safetensors.zlib"
    tracemalloc.start()
    try:
        comp_bytes, comp_sha = cap._compress_stream_to_file(raw_blob, zlib_dest, "zlib", "zlib")
        _, zlib_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert zlib_peak <= max_extra_heap, (
        f"PERF-024 RAM amplification: zlib compression allocated {zlib_peak} B extra heap "
        f"(limit {max_extra_heap} B on {blob_size} B input)"
    )
    disk_bytes = zlib_dest.read_bytes()
    assert comp_bytes == len(disk_bytes)
    assert comp_sha == hashlib.sha256(disk_bytes).hexdigest()
    assert zlib.decompress(disk_bytes) == raw_blob

    # An overwrite replaces the complete directory, including entries from earlier generations.
    cap_dir = tmp_path / "capture"
    first = cap.save_capsule(cap_dir, {"v": 1}, compression="zlib")
    stale_blob = cap_dir / first.pre_blob.file
    assert stale_blob.is_file()

    # Exercise real CPU torch.Tensor staging path with 10 MiB payload.
    torch = import_cpu_torch(monkeypatch)
    payload_10m = random.Random(77).randbytes(10 * 1024 * 1024)
    raw_tensor = torch.frombuffer(bytearray(payload_10m), dtype=torch.uint8).clone()

    tracemalloc.start()
    try:
        manifest = cap.save_capsule(cap_dir, {"blob": raw_tensor}, compression="none")
        _, overwrite_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert overwrite_peak < 16 * 1024 * 1024
    assert not stale_blob.exists()
    loaded = cap.load_capsule(cap_dir, reconstruct_tensors=False)
    assert loaded.manifest.pre_blob.sha256 == manifest.pre_blob.sha256
    assert loaded.pre_blocks[manifest.pre_storage_index[0].storage_key] == payload_10m


@pytest.mark.tier1
def test_triage_perf029_bounded_symmetric_discovery_and_multirank_parity(tmp_path: Path) -> None:
    """PERF-029: Remote & local triage share symmetric bounds, OSError resilience, .err, window_sec, & rank/ts parity."""
    log_dir = tmp_path / "multirank_plogs"
    log_dir.mkdir()

    # Rank 0 earliest root cause in `.err` file with AICore subunit MTE1 (0x10)
    rank0_err = log_dir / "plog-rank_0.err"
    rank0_err.write_text(
        "2026-11-29 10:00:01.000 [ERROR] rank_id=0 RTS 507015 AICORE_ERROR err_type=0x10\n",
        encoding="utf-8",
    )
    # Rank 1 later cascading HCCL timeout
    rank1_log = log_dir / "plog-rank_1.log"
    rank1_log.write_text(
        "2026-11-29 10:00:05.000 [ERROR] rank_id=1 EL0004 HCCL_EXEC_TIMEOUT notify wait timeout\n",
        encoding="utf-8",
    )
    # Stale historical log outside window_sec=300 containing an older HBM OOM
    stale_log = log_dir / "plog-stale-rank_7.log"
    stale_log.write_text(
        "2026-11-29 07:00:00.000 [ERROR] rank_id=7 EA0000 NPU out of memory\n",
        encoding="utf-8",
    )
    now = time.time()
    os.utime(rank0_err, (now - 10, now - 10))
    os.utime(rank1_log, (now - 5, now - 5))
    os.utime(stale_log, (now - 7200, now - 7200))

    unreadable_sub = log_dir / "restricted_dir"
    unreadable_sub.mkdir()
    chmod_applied = False
    if os.name == "posix" and getattr(os, "geteuid", lambda: 1)() != 0:
        unreadable_sub.chmod(0o000)
        chmod_applied = True

    try:
        local_rep = triage_ascend_plog(root=log_dir, window_sec=300)
        remote_rep = triage_ascend_plog(
            target_spec=f"npu-a3:{log_dir}",
            window_sec=300,
            remote_runner=lambda _t, script, payload: _run_remote_triage_isolated(script, payload),
        )
    finally:
        if chmod_applied:
            unreadable_sub.chmod(stat.S_IRWXU)

    # Multi-rank & metadata parity between local and remote 1-RTT script
    assert local_rep.files_scanned == 2
    assert remote_rep.files_scanned == 2, (
        f"Remote triage must scan .err and exclude stale >window_sec files, got {remote_rep.files_scanned}"
    )
    assert remote_rep.root_cause_category == local_rep.root_cause_category == "aicore_exception"
    assert remote_rep.root_cause_code == local_rep.root_cause_code == "507015"
    assert remote_rep.root_cause_rank == local_rep.root_cause_rank == 0
    assert remote_rep.root_cause_timestamp == local_rep.root_cause_timestamp == "2026-11-29T10:00:01.000"
    assert remote_rep.top_events[0].aicore_subunit == local_rep.top_events[0].aicore_subunit == "MTE1"
    assert remote_rep.domain == local_rep.domain == "aicore_compute_or_memory_fault"

    # Hard cap: latest=500 must be clamped <= 128 symmetrically on both local & remote.
    many_dir = tmp_path / "many_logs"
    many_dir.mkdir()
    for i in range(140):
        (many_dir / f"plog-{i:03d}.log").write_text("2026-11-29 10:00:00.000 [INFO] ok\n", encoding="utf-8")

    local_selected, failures = _discover_log_files(many_dir, latest=500, window_sec=3600)
    assert failures == []
    assert len(local_selected) <= 128, f"Local discovery exceeded 128 hard cap: {len(local_selected)}"

    remote_many = _run_remote_triage_isolated(
        build_remote_triage_script(),
        {"path": str(many_dir), "latest": 500, "window_sec": 3600},
    )
    assert remote_many["status"] == "no_fault_found"
    assert remote_many["scan_complete"] is True
    assert remote_many["files_scanned"] == remote_many["files_required"] == 128, (
        f"Remote triage exceeded 128 hard cap: {remote_many['files_scanned']}"
    )

    # Symmetric discovery candidate cap constants (16,384 candidates, 4,096 dirs).
    assert MAX_DISCOVERY_DIRS == 4096
    assert MAX_DISCOVERY_CANDIDATES == 16_384
    capped_local, failures = _discover_log_files(many_dir, latest=128, window_sec=3600, max_candidates=10)
    assert len(capped_local) == 10
    assert failures == ["Log discovery stopped at the candidate limit."]


@pytest.mark.tier1
def test_triage_cli_bounds_real_stdin(tmp_path: Path) -> None:
    head = b"2026-11-29 10:00:01 [ERROR] rank_id=0 RTS 507015 AICORE_ERROR MTE2\n"
    filler = b"2026-11-29 10:00:02 [INFO] " + b"x" * 200 + b"\n"
    tail = b"2026-11-29 10:00:03 [CRITICAL] rank_id=1 EA0000 HBM memory exhausted\n"
    raw = head + filler * (MAX_FILE_READ_BYTES // len(filler) + 2) + tail
    proc = run_owned(ProcessSpec(
        argv=(sys.executable, "-m", "mindie_agent", "dbg", "triage", "--stdin", "--json"),
        cwd=REPO_ROOT,
        env_overrides=(("MINDIE_DIAGNOSTICS_ROOT", str(tmp_path / "diagnostics")),),
        stdin_bytes=raw,
        deadline=Deadline.from_timeout(20),
    ))
    assert proc.outcome is OutcomeState.SUCCEEDED, proc.stderr.decode(errors="replace")
    doc = json.loads(proc.stdout)
    assert doc["schema"] == "mindie.result/1"
    report = doc["payload"]
    assert MAX_FILE_READ_BYTES <= report["bytes_scanned"] < len(raw) - len(tail)
    assert report["root_cause_code"] == "507015"
    assert report["root_cause_rank"] == 0
    assert {event["category"] for event in report["top_events"]} == {"aicore_exception"}


@pytest.mark.tier1
def test_remote_triage_executes_script_and_decodes_report(tmp_path: Path) -> None:
    log = tmp_path / "plog.log"
    log.write_text(
        "2026-11-29 10:00:01 [ERROR] rank_id=2 RTS 507015 AICORE_ERROR MTE2\n",
        encoding="utf-8",
    )

    def local_runner(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert target == "npu-a3"
        return _run_remote_triage_isolated(script, payload)

    report = triage_ascend_plog(target_spec="npu-a3", files=[log], remote_runner=local_runner)
    assert report.executed_remotely and report.files_scanned == 1
    assert report.status == "diagnosed" and report.root_cause_code == "507015"
    assert report.root_cause_rank == 2 and report.top_events[0].aicore_subunit == "MTE2"


@pytest.mark.tier1
def test_wave13_triage_matches_local_and_remote(tmp_path: Path) -> None:
    log = tmp_path / "plog-rank_2.log"
    log.write_text(
        "/opt/site-packages/fla_npu_opp_env.py:16: RuntimeWarning: [fla_npu] "
        "Normalized package-local ASCEND_CUSTOM_OPP_PATH\n"
        "2026-11-29 10:00:01 [INFO] [vllm_ascend/runtime_guard.py:128] runtime_guard enabled\n"
        "2026-11-29 10:00:02 [INFO] HCCL: The timeout interval of the HCCL operator is 1836s.\n"
        "2026-11-29 10:00:03 [ERROR] ERR99999 UNKNOWN application exception\n"
        "2026-11-29 10:00:04 [INFO] HCCL link_ready[1] socket_ok[0]\n"
        "2026-11-29 10:00:05 [ERROR] Communication_Error_Get_Socket(EI0006)\n",
        encoding="utf-8",
        newline="\n",
    )
    local_report = triage_ascend_plog(files=[log])
    remote_report = triage_ascend_plog(
        target_spec="npu-a5",
        files=[log],
        remote_runner=lambda _target, script, payload: _run_remote_triage_isolated(script, payload),
    )

    assert remote_report.executed_remotely
    assert remote_report.top_events == local_report.top_events
    assert remote_report.cascading_timeout_lines == local_report.cascading_timeout_lines
    for report in (local_report, remote_report):
        assert report.status == "diagnosed"
        assert report.root_cause_category == "hccl_transport_or_init_error"
        assert report.root_cause_code == "EI0006"
        assert report.root_cause_rank == 2
        assert report.root_cause_timestamp == "2026-11-29T10:00:04"
        assert [event.error_code for event in report.top_events] == [None, "EI0006", "ERR99999"]
        assert len(report.cascading_timeout_lines) == 1
        assert "EI0006" in report.cascading_timeout_lines[0]


@pytest.mark.tier0
def test_debugger_cli_migrated_to_cli_kit_envelope_schema_input_file_and_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """debugger/cli.py uses core/cli_kit.py: mindie.result/1, 0 stderr on --json, --schema, --input-file, exit codes."""
    # 1. Success envelope wraps domain payload inside mindie.result/1 with all 15+ keys.
    rc_dec = cmd_decode_code(["507015", "--json"])
    cap_dec = capsys.readouterr()
    assert rc_dec == 0
    assert cap_dec.err == ""
    dec_env = json.loads(cap_dec.out)
    assert REQUIRED_ENVELOPE_KEYS.issubset(dec_env)
    assert dec_env["schema"] == "mindie.result/1"
    assert dec_env["outcome"] == "succeeded"
    assert dec_env["payload"]["normalized_code"] == "507015"

    # 2. Leading --json before subcommand works cleanly.
    rc_lead = debug_cli_main(["--json", "decode-code", "EA0000"])
    cap_lead = capsys.readouterr()
    assert rc_lead == 0
    assert cap_lead.err == ""
    assert json.loads(cap_lead.out)["payload"]["normalized_code"] == "EA0000"

    # 3. Parse errors, empty code, conflicting flags & unknown subcommand emit mindie.result/1 with 0 stderr.
    rc_bad = cmd_triage(["--not-a-real-flag", "--json"])
    cap_bad = capsys.readouterr()
    assert rc_bad == 2
    assert cap_bad.err == "", f"Unexpected raw stderr under --json: {cap_bad.err!r}"
    bad_env = json.loads(cap_bad.out)
    assert bad_env["schema"] == "mindie.result/1"
    assert bad_env["error_code"] == "INVALID_ARGUMENTS"
    assert bad_env["input_repair"]

    rc_empty_code = cmd_decode_code(["   ", "--json"])
    cap_empty_code = capsys.readouterr()
    assert rc_empty_code == 2
    assert cap_empty_code.err == ""
    assert json.loads(cap_empty_code.out)["schema"] == "mindie.result/1"

    rc_conflict = cmd_triage(["ascend-a3:/tmp/a", "--root", "/tmp/b", "--json"])
    cap_conflict = capsys.readouterr()
    assert rc_conflict == 2, f"Conflicting triage flags must exit 2 (USAGE_ERROR), got {rc_conflict}"
    assert cap_conflict.err == ""
    assert json.loads(cap_conflict.out)["schema"] == "mindie.result/1"

    rc_unk = debug_cli_main(["--json", "nonexistent-subcmd"])
    cap_unk = capsys.readouterr()
    assert rc_unk == 2
    assert cap_unk.err == ""
    assert json.loads(cap_unk.out)["schema"] == "mindie.result/1"

    # 4. --schema emits zero-I/O mindie-cli-schema/1 manifest for root & all 5 subcommands.
    for argv in (
        ["--schema"],
        ["decode-code", "--schema"],
        ["triage", "--schema"],
        ["slim-moe", "--schema"],
        ["compare-traces", "--schema"],
        ["watch", "--schema"],
    ):
        rc_sch = debug_cli_main(argv)
        cap_sch = capsys.readouterr()
        assert rc_sch == 0, f"--schema failed for {argv}: {cap_sch.err}"
        assert cap_sch.err == ""
        sch = json.loads(cap_sch.out)
        assert sch["schema"] == "mindie-cli-schema/1"
        assert sch["exit_codes"] == [0, 1, 2, 3, 4, 10, 11, 130]

    # 5. --input-file (with UTF-8 BOM) works on cmd_triage & rejects unknown fields cleanly.
    inp_ok = tmp_path / "triage_in.json"
    inp_ok.write_bytes(
        b"\xef\xbb\xbf"
        + json.dumps({"text": "2026-11-29 10:00:01.000 [ERROR] EA0000 NPU out of memory"}).encode(
            "utf-8"
        )
    )
    assert cmd_triage(["--input-file", str(inp_ok), "--json"]) == ExitCode.OK
    cap_inp = capsys.readouterr()
    assert cap_inp.err == ""
    inp_env = json.loads(cap_inp.out)
    assert inp_env["schema"] == "mindie.result/1"
    assert inp_env["outcome"] == OutcomeState.SUCCEEDED.value
    assert inp_env["exit_code"] == ExitCode.OK
    assert inp_env["payload"]["root_cause_category"] == "hbm_oom"
    assert inp_env["payload"]["root_cause_code"] == "EA0000"

    assert cmd_triage([
        "--input-file", str(inp_ok), "--text", "[ERROR] Communication_Error_Get_Socket(EI0006)", "--json",
    ]) == ExitCode.OK
    override_env = json.loads(capsys.readouterr().out)
    assert override_env["payload"]["root_cause_code"] == "EI0006"

    inp_bad = tmp_path / "triage_bad.json"
    inp_bad.write_text(json.dumps({"bogus_key": 123}), encoding="utf-8", newline="\n")
    assert cmd_triage(["--input-file", str(inp_bad), "--json"]) == ExitCode.USAGE_ERROR
    cap_inp_bad = capsys.readouterr()
    assert cap_inp_bad.err == ""
    bad_input_env = json.loads(cap_inp_bad.out)
    assert bad_input_env["outcome"] == OutcomeState.FAILED.value
    assert bad_input_env["exit_code"] == ExitCode.USAGE_ERROR
    assert bad_input_env["error_code"] == "UNKNOWN_INPUT_FIELD"
    assert bad_input_env["input_repair"][0]["field"] == "bogus_key"

    # 6. Unified domain-gate exit 3 on UnsupportedExpertLayoutError & TraceSizeLimitExceededError.
    bad_moe = tmp_path / "bad_moe"
    bad_moe.mkdir()
    (bad_moe / "config.json").write_text(json.dumps({"num_routed_experts": 4}), encoding="utf-8")
    _write_safetensors(
        bad_moe / "model.safetensors",
        {"model.layers.0.mlp.experts.w1_weight": ("U8", [8, 4], b"\x00" * 32)},
    )
    rc_moe = cmd_slim_moe([str(bad_moe), str(tmp_path / "out_moe"), "--experts", "2", "--json"])
    cap_moe = capsys.readouterr()
    assert rc_moe == 3, f"UnsupportedExpertLayoutError must exit 3 (DOMAIN_GATE_3), got {rc_moe}"
    assert cap_moe.err == ""
    assert json.loads(cap_moe.out)["schema"] == "mindie.result/1"

    # Compare-traces / watch JSON envelope smoke
    tfile = tmp_path / "trace.json"
    tfile.write_text(json.dumps([{"name": "l0", "values": [1.0, 2.0]}]), encoding="utf-8")
    rc_cmp = cmd_compare_traces([str(tfile), str(tfile), "--json"])
    cap_cmp = capsys.readouterr()
    assert rc_cmp == 0 and cap_cmp.err == ""
    assert json.loads(cap_cmp.out)["payload"]["status"] == "ok"

    rc_watch = cmd_watch([str(tfile), "--json"])
    cap_watch = capsys.readouterr()
    assert rc_watch == 0 and cap_watch.err == ""
    assert json.loads(cap_watch.out)["payload"]["total_records"] == 1


@pytest.mark.tier0
def test_debugger_package_pep562_lazy_imports() -> None:
    """PERF-009: Bare `import mindie_agent.debugger` keeps ALL heavy submodules unimported via PEP 562."""
    probe = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import mindie_agent.debugger as dbg\n"
        "assert hasattr(dbg, '__getattr__')\n"
        "forbidden = (\n"
        "    'mindie_agent.debugger.api',\n"
        "    'mindie_agent.debugger.cli',\n"
        "    'mindie_agent.debugger.error_codes',\n"
        "    'mindie_agent.debugger.triage',\n"
        "    'mindie_agent.debugger.slim_moe',\n"
        "    'mindie_agent.debugger.trace_compare',\n"
        "    'mindie_agent.debugger.capsule',\n"
        "    'mindie_agent.debugger.aclgraph',\n"
        "    'mindie_agent.debugger.lockstep',\n"
        "    'mindie_agent.debugger.storage_graph',\n"
        "    'mindie_agent.debugger.fp32_reference',\n"
        "    'mindie_agent.debugger.watch_ring',\n"
        "    'mindie_agent.debugger.watchpoint',\n"
        "    'mindie_agent.core.cli_kit',\n"
        "    'torch',\n"
        "    'torch_npu',\n"
        ")\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported debugger submodules on bare import: {loaded}'\n"
        "res = dbg.decode_cann_error_code('507015')\n"
        "assert res.documented is True\n"
        "assert 'mindie_agent.debugger.error_codes' in sys.modules\n"
        "for still_unloaded in ('mindie_agent.debugger.triage', 'mindie_agent.debugger.capsule', 'mindie_agent.debugger.slim_moe'):\n"
        "    assert still_unloaded not in sys.modules, f'Unexpectedly imported {still_unloaded}'\n"
        "try:\n"
        "    getattr(dbg, '__definitely_missing_attr__')\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Expected AttributeError for unknown attribute')\n"
    )
    proc = run_owned(ProcessSpec(
        argv=(sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT)),
        cwd=REPO_ROOT,
        deadline=Deadline.from_timeout(20),
    ))
    assert proc.outcome is OutcomeState.SUCCEEDED, proc.stderr.decode(errors="replace")
