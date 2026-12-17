# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Unified `mindie-agent remote` CLI (`auth`, `probe`, `artifact`, `validate`, and 9 ops).

[Invariants]
- Zero direct subprocess.* calls and zero raw os.kill(pid, 0).
- Supports `--json`, `--input-file`, `--content-file`, and `--patch-file` across commands to
  eliminate Windows PowerShell 5.1 escaping and 32KB command-line ceilings.
- Unified exit code mapping: 0=OK, 1=runtime/transport, 2=usage/config, 10=policy/auth/path,
  11=uncertain external write, 130=cancelled.
- `remote validate` ALWAYS validates core contracts cleanly (zero `REMOTE_DEV_HARNESS_PROFILE`
  false-positive checks, zero fixed `sleep(2)`), and cleans up any temporary scratch directory.

[Timeouts & Locks]
- Explicit monotonic Deadline constructed from `--timeout-ms` where provided.

[Side-Effect Policy]
- Writes CLI output strictly to stdout/stderr; delegates mutations to `auth`, `artifact_stream`,
  and `ops_{files,patch,search,exec}`.
"""

from __future__ import annotations

import argparse
import getpass
import json
import struct
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from mindie_agent.core.api import (
    Deadline,
    ExitCode,
    ToolResult,
)
from mindie_agent.core.cli_kit import (
    SPILL_THRESHOLD_BYTES,
    InputPayloadError,
    emit_error_result,
    emit_raw_json,
    load_json_input_file,
    parse_with_exit_guard,
)
from mindie_agent.core.cli_kit import emit_tool_result as _cli_kit_emit_tool_result
from mindie_agent.core.observability import generate_op_id
from mindie_agent.remote.api import (
    EditHunk,
    GrepOutputMode,
    ImageRegion,
    JobAction,
    RemoteApplyPatchRequest,
    RemoteBashRequest,
    RemoteEditRequest,
    RemoteError,
    RemoteGlobRequest,
    RemoteGrepRequest,
    RemoteJobRequest,
    RemoteLsRequest,
    RemoteReadRequest,
    RemoteWriteRequest,
    RpcFrame,
    RpcStreamType,
    WriteMode,
)
from mindie_agent.remote.artifact_stream import (
    artifact_manifest,
    artifact_pull,
    artifact_push,
)
from mindie_agent.remote.auth import auth_status, forget_access, setup_access
from mindie_agent.remote.command_policy import evaluate_command
from mindie_agent.remote.media_image import (
    INLINE_IMAGE_MAX_BYTES,
    inspect_image_bytes,
    render_image,
)
from mindie_agent.remote.ops_exec import (
    diagnose_remote_connection,
    remote_bash,
    remote_job,
    remote_probe,
)
from mindie_agent.remote.ops_files import (
    ensure_rpc_pool,
    remote_edit,
    remote_ls,
    remote_read,
    remote_write,
    result_from_remote_error,
)
from mindie_agent.remote.ops_patch import apply_patch_local, remote_apply_patch
from mindie_agent.remote.ops_search import remote_glob, remote_grep
from mindie_agent.remote.ssh_pool import (
    RpcConnectionPool,
    decode_frame_from_stream,
    decode_frame_payload,
    encode_json_frame,
)
from mindie_agent.remote.target import apply_target_scope, resolve_target

__all__ = ("main", "run", "run_local_validation")


def _json_default(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    return str(obj)


def _render_tool_payload_text(payload: Any) -> str:
    if isinstance(payload, dict):
        if "content" in payload and isinstance(payload["content"], str):
            return payload["content"]
        if "stdout" in payload and isinstance(payload["stdout"], str):
            if payload.get("stderr"):
                sys.stderr.write(str(payload["stderr"]))
            out = payload["stdout"]
            if payload.get("timed_out") is True and payload.get("wait_command"):
                notice = (
                    f"[TIMEOUT] Remote job {payload.get('job_id', '?')} is still "
                    f"{payload.get('state', 'running')}; re-attach via: {payload['wait_command']}\n"
                )
                return f"{out}\n{notice}" if out else notice
            return out
    return json.dumps(payload, ensure_ascii=False, default=_json_default, indent=2)


def _emit_tool_result(res: ToolResult[dict[str, Any]], *, as_json: bool) -> int:
    payload = res.payload
    small_image = (
        payload is not None
        and payload.get("kind") == "image"
        and payload["transport"] == "rpc_bin"
        and payload["size_bytes"] <= INLINE_IMAGE_MAX_BYTES
    )
    if small_image and not as_json:
        emit_raw_json(payload, indent=2)
        return int(res.exit_code)
    return _cli_kit_emit_tool_result(
        res,
        as_json=as_json,
        text_renderer=_render_tool_payload_text,
        spill_threshold_bytes=(
            4 * ((INLINE_IMAGE_MAX_BYTES + 2) // 3) + SPILL_THRESHOLD_BYTES
            if small_image else SPILL_THRESHOLD_BYTES
        ),
    )


def _make_minimal_png(width: int, height: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"


def run_local_validation() -> dict[str, Any]:
    """Run deterministic zero-network core contract self-checks (no sleep(2), no profile false positive)."""
    started = time.monotonic()
    checks: list[dict[str, Any]] = []

    def _record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    # 1. MDRP v2 frame round-trip
    import io

    wire = encode_json_frame(RpcStreamType.RPC_REQ, 42, {"op": "stat", "params": {"path": "/tmp"}})
    decoded: RpcFrame = decode_frame_from_stream(io.BytesIO(wire))
    meta, raw = decode_frame_payload(decoded)
    _record(
        "mdrp_v2_roundtrip",
        decoded.req_id == 42 and meta.get("op") == "stat" and raw == b"",
        "20B header + JSON round-trip",
    )

    # 2. command_policy 4 destructive categories + safe whitelists
    v_npu = evaluate_command("npu-smi set -i 0 -t reset")
    v_shut = evaluate_command("shutdown -h now")
    v_reb = evaluate_command("sudo reboot")
    v_disk = evaluate_command("mkfs.ext4 /dev/sdb1")
    v_safe_dd = evaluate_command("dd if=/dev/zero of=/dev/null bs=1M count=1")
    v_safe_fdisk = evaluate_command("fdisk -l")
    _record(
        "command_policy_4cat",
        (not v_npu.allowed)
        and (not v_shut.allowed)
        and (not v_reb.allowed)
        and (not v_disk.allowed)
        and v_safe_dd.allowed
        and v_safe_fdisk.allowed,
        "npu_reset/shutdown/reboot/disk_format blocked + safe whitelist allowed",
    )

    # 3. Zero-git Freeform + Unified Diff transactional patch + rollback check
    with tempfile.TemporaryDirectory(prefix="mindie-rem-val-") as td:
        root = Path(td)
        lock_d = root / ".locks"
        f_a = root / "a.txt"
        f_a.write_text("alpha\nbeta\n", encoding="utf-8")
        freeform = (
            "*** Begin Patch\n"
            "*** Update File: a.txt\n"
            "@@\n"
            " alpha\n"
            "-beta\n"
            "+BETA\n"
            "*** Add File: b.txt\n"
            "+created\n"
            "*** End Patch\n"
        )
        res_ff = apply_patch_local(freeform, root=str(root), cwd=str(root), lock_dir=lock_d)
        udiff = (
            "--- a/a.txt\n"
            "+++ b/a.txt\n"
            "@@ -1,2 +1,2 @@\n"
            " alpha\n"
            "-BETA\n"
            "+GAMMA\n"
        )
        res_ud = apply_patch_local(udiff, root=str(root), cwd=str(root), lock_dir=lock_d)
        ok_patch = (
            res_ff["format"] == "codex_freeform"
            and res_ud["format"] == "unified_diff"
            and f_a.read_text(encoding="utf-8") == "alpha\nGAMMA\n"
            and (root / "b.txt").read_text(encoding="utf-8") == "created\n"
        )
        _record("patch_freeform_and_unified", ok_patch, "zero-git virtual{} both formats")

        # Verify atomic rollback on commit OSError
        before_a = f_a.read_text(encoding="utf-8")
        bad_patch = (
            "*** Begin Patch\n"
            "*** Update File: a.txt\n"
            "@@\n"
            " alpha\n"
            "-GAMMA\n"
            "+DELTA\n"
            "*** Add File: c.txt\n"
            "+will-fail\n"
            "*** End Patch\n"
        )
        calls = {"n": 0}

        def _failing_writer(path: str, data: bytes, mode: int) -> Any:
            calls["n"] += 1
            if calls["n"] >= 2:
                raise OSError("simulated disk full")
            p = Path(path)
            p.write_bytes(data)
            return p.stat()

        rolled_back = False
        try:
            apply_patch_local(
                bad_patch,
                root=str(root),
                cwd=str(root),
                lock_dir=lock_d,
                _write_hook=_failing_writer,
            )
        except RemoteError as exc:
            rolled_back = (
                exc.code == "patch_commit_failed_rolled_back"
                and f_a.read_text(encoding="utf-8") == before_a
                and not (root / "c.txt").exists()
            )
        _record("patch_atomic_rollback", rolled_back, "full restore on OSError")

    # 4. Media image sniffing & zero-subprocess passthrough
    png = _make_minimal_png(64, 32)
    meta_img = inspect_image_bytes(png)
    rendered = render_image(png, allow_sips=False, allow_pillow=False, allow_imagemagick=False)
    _record(
        "media_image_sniff_passthrough",
        meta_img.mime == "image/png"
        and meta_img.width == 64
        and meta_img.height == 32
        and rendered.backend == "passthrough",
        "PNG header + 0-subprocess passthrough",
    )

    all_ok = all(c["ok"] for c in checks)
    return {
        "ok": all_ok,
        "scope": "local",
        "passed": sum(1 for c in checks if c["ok"]),
        "total": len(checks),
        "elapsed_ms": round((time.monotonic() - started) * 1000.0, 2),
        "checks": checks,
    }


def _handle_auth(args: argparse.Namespace) -> int:
    if args.auth_cmd == "status":
        emit_raw_json(auth_status(args.target), indent=2, allow_nan=True)
        return int(ExitCode.OK)
    if args.auth_cmd == "forget":
        emit_raw_json(forget_access(args.target), indent=2, allow_nan=True)
        return int(ExitCode.OK)
    if args.auth_cmd == "setup":
        raw_target = args.target
        if args.user and "@" not in raw_target:
            raw_target = f"{args.user}@{raw_target}"
        if args.port is not None and ":" not in raw_target.split("@")[-1]:
            raw_target = f"{raw_target}:{args.port}"
        pw: str | None = None
        if args.password_stdin:
            pw = sys.stdin.readline().rstrip("\r\n")
        elif args.prompt:
            pw = getpass.getpass(f"SSH password for {raw_target}: ")
        res = setup_access(
            raw_target,
            password=pw,
            password_env=args.password_env,
            auto_repair=args.auto_repair,
            force_password=args.force_password,
            discover=args.discover,
            save_alias=args.save_alias,
            save_default=args.save_default,
        )
        emit_raw_json(asdict(res), indent=2, allow_nan=True)
        return int(ExitCode.OK)
    raise ValueError(f"Unknown auth subcommand: {args.auth_cmd!r}")


def _scoped_target(args: argparse.Namespace, fallback: object = None) -> str | None:
    if args.target is not None:
        raw: str | None = str(args.target)
    elif fallback is None:
        raw = None
    elif isinstance(fallback, str):
        raw = fallback
    else:
        raise InputPayloadError("target must be a string", error_code="INVALID_ARGUMENTS")
    return apply_target_scope(raw, host_only=bool(args.host_only), container=args.container)


def _handle_probe(args: argparse.Namespace, *, pool: RpcConnectionPool | None) -> int:
    timeout_s = max(1.0, float(args.timeout_ms) / 1000.0) if args.timeout_ms else 30.0
    target = _scoped_target(args)
    if args.diagnose_connection:
        report = diagnose_remote_connection(target, timeout_s=timeout_s)
        emit_raw_json(asdict(report), indent=2, allow_nan=True)
        return int(ExitCode.OK if (report.stage1_mux_ok or report.stage2_direct_ok) else ExitCode.RUNTIME_ERROR)
    res = remote_probe(
        target,
        python_candidates=tuple(args.python_candidates or ()),
        required_distributions=tuple(args.required_distributions or ()),
        pool=pool,
        deadline=Deadline.from_timeout(timeout_s),
    )
    emit_raw_json(asdict(res), indent=2, allow_nan=True)
    return int(ExitCode.OK if res.status != "unavailable" else ExitCode.RUNTIME_ERROR)


def _handle_artifact(args: argparse.Namespace, *, pool: RpcConnectionPool | None) -> int:
    timeout_s = max(5.0, float(args.timeout_ms) / 1000.0) if args.timeout_ms else 300.0
    deadline = Deadline.from_timeout(timeout_s)
    spec = resolve_target(_scoped_target(args))
    rpc_pool = ensure_rpc_pool(pool)
    if args.artifact_cmd == "manifest":
        man = artifact_manifest(spec, args.remote_path, pool=rpc_pool, deadline=deadline)
        emit_raw_json(asdict(man), indent=2, allow_nan=True)
        return int(ExitCode.OK)
    if args.artifact_cmd == "pull":
        res = artifact_pull(
            spec,
            args.remote_path,
            args.local_path,
            overwrite=bool(args.overwrite),
            pool=rpc_pool,
            deadline=deadline,
        )
        emit_raw_json(asdict(res), indent=2, allow_nan=True)
        return int(ExitCode.OK)
    if args.artifact_cmd == "push":
        res_list = artifact_push(
            spec,
            args.local_path,
            args.remote_path,
            overwrite=bool(args.overwrite),
            pool=rpc_pool,
            deadline=deadline,
        )
        emit_raw_json({"results": [asdict(r) for r in res_list]}, indent=2, allow_nan=True)
        return int(ExitCode.OK)
    raise ValueError(f"Unknown artifact subcommand: {args.artifact_cmd!r}")


def _handle_validate(args: argparse.Namespace, *, pool: RpcConnectionPool | None) -> int:
    report = run_local_validation()
    if args.target or args.host_only or args.container:
        # Live target smoke check with guaranteed cleanup
        target = _scoped_target(args)
        spec = resolve_target(target)
        rpc_pool = ensure_rpc_pool(pool)
        probe_res = remote_probe(spec, pool=rpc_pool, deadline=Deadline.from_timeout(30.0))
        remote_checks: list[dict[str, Any]] = [
            {
                "name": "remote_probe",
                "ok": probe_res.status != "unavailable",
                "detail": f"status={probe_res.status} python={probe_res.selected_python}",
            }
        ]
        # Round-trip file read/write/edit/ls in remote temp directory cleaned up on exit
        tmp_dir = f"/tmp/mindie-validate-{int(time.time_ns())}"
        try:
            w_res = remote_write(
                RemoteWriteRequest(path=f"{tmp_dir}/smoke.txt", content="hello\nworld\n", target=target),
                pool=rpc_pool,
            )
            r_res = remote_read(
                RemoteReadRequest(path=f"{tmp_dir}/smoke.txt", target=target),
                pool=rpc_pool,
            )
            ls_res = remote_ls(RemoteLsRequest(path=tmp_dir, target=target), pool=rpc_pool)
            remote_checks.append(
                {
                    "name": "remote_file_roundtrip",
                    "ok": (not w_res.is_error)
                    and (not r_res.is_error)
                    and (not ls_res.is_error)
                    and (r_res.payload or {}).get("content") == "hello\nworld\n",
                    "detail": "write + read + ls",
                }
            )
        finally:
            remote_bash(
                RemoteBashRequest(command=f"rm -rf {tmp_dir}", target=target, yield_ms=5000),
                pool=rpc_pool,
            )
        report["scope"] = "local+remote"
        report["remote_checks"] = remote_checks
        report["ok"] = bool(report["ok"] and all(c["ok"] for c in remote_checks))

    emit_raw_json(report, indent=2, allow_nan=True)
    return int(ExitCode.OK if report["ok"] else ExitCode.RUNTIME_ERROR)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mindie-agent remote", description="Remote SSH/MDRP v2 operations CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    # --- auth ---
    p_auth = sub.add_parser("auth", help="Manage shared SSH authentication profiles.")
    sub_auth = p_auth.add_subparsers(dest="auth_cmd", required=True)

    p_asetup = sub_auth.add_parser("setup", help="Configure SSH key authentication (<=2 handshakes).")
    p_asetup.add_argument("target")
    p_asetup.add_argument("--user", default=None)
    p_asetup.add_argument("--port", type=int, default=None)
    p_asetup.add_argument("--prompt", action="store_true")
    p_asetup.add_argument("--password-stdin", action="store_true")
    p_asetup.add_argument("--password-env", default=None)
    p_asetup.add_argument("--auto-repair", action="store_true")
    p_asetup.add_argument("--force-password", action="store_true")
    p_asetup.add_argument("--save-default", action="store_true")
    p_asetup.add_argument("--save-alias", default=None)
    p_asetup.add_argument("--discover", action="store_true")
    p_asetup.add_argument("--json", action="store_true")

    p_astatus = sub_auth.add_parser("status", help="Show redacted SSH auth profile status.")
    p_astatus.add_argument("target", nargs="?", default=None)
    p_astatus.add_argument("--json", action="store_true")

    p_aforget = sub_auth.add_parser("forget", help="Remove stored auth profile and clean auth_ref.")
    p_aforget.add_argument("target")
    p_aforget.add_argument("--json", action="store_true")

    # --- probe ---
    _target_help = "Target alias (append -host for bare host or /<container> for a container), or [user@]host:port[/container][:cwd]."

    def _add_target_scope(p: argparse.ArgumentParser, *, positional: bool = False) -> None:
        if positional:
            p.add_argument("target", nargs="?", default=None, help=_target_help)
        else:
            p.add_argument("--target", default=None, help=_target_help)
        scope_grp = p.add_mutually_exclusive_group()
        scope_grp.add_argument(
            "--host-only",
            action="store_true",
            help="Execute on the bare host, bypassing any default container pinned on the alias.",
        )
        scope_grp.add_argument(
            "--container",
            default=None,
            help="Execute inside the named container on the target host.",
        )

    p_probe = sub.add_parser("probe", help="4-way concurrent Python discovery or 2-stage SSH diagnostics.")
    _add_target_scope(p_probe, positional=True)
    p_probe.add_argument("--diagnose-connection", action="store_true")
    p_probe.add_argument("--python-candidates", nargs="*", default=[])
    p_probe.add_argument("--required-distributions", nargs="*", default=[])
    p_probe.add_argument("--timeout-ms", type=int, default=None)
    p_probe.add_argument("--json", action="store_true")

    # --- artifact ---
    p_art = sub.add_parser("artifact", help="Streaming remote artifact manifest/pull/push.")
    sub_art = p_art.add_subparsers(dest="artifact_cmd", required=True)

    p_aman = sub_art.add_parser("manifest", help="Compute streaming remote artifact manifest.")
    _add_target_scope(p_aman)
    p_aman.add_argument("--remote-path", required=True)
    p_aman.add_argument("--timeout-ms", type=int, default=None)
    p_aman.add_argument("--json", action="store_true")

    p_apull = sub_art.add_parser("pull", help="Pull remote artifact (default overwrite=False).")
    _add_target_scope(p_apull)
    p_apull.add_argument("--remote-path", required=True)
    p_apull.add_argument("--local-path", required=True)
    p_apull.add_argument("--overwrite", action="store_true")
    p_apull.add_argument("--timeout-ms", type=int, default=None)
    p_apull.add_argument("--json", action="store_true")

    p_apush = sub_art.add_parser("push", help="Push local artifact via triple-no-mux ArtifactStream.")
    _add_target_scope(p_apush)
    p_apush.add_argument("--local-path", required=True)
    p_apush.add_argument("--remote-path", required=True)
    p_apush.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=True)
    p_apush.add_argument("--timeout-ms", type=int, default=None)
    p_apush.add_argument("--json", action="store_true")

    # --- validate ---
    p_val = sub.add_parser("validate", help="Run core contract and optional live target validation.")
    _add_target_scope(p_val)
    p_val.add_argument("--concurrency", type=int, default=3)
    p_val.add_argument("--skip-perf", action="store_true")
    p_val.add_argument("--json", action="store_true")

    # --- 9 canonical ops ---
    p_read = sub.add_parser("read", help="Read remote text/image file.")
    _add_target_scope(p_read)
    p_read.add_argument("--path", default=None)
    p_read.add_argument("--offset", type=int, default=1)
    p_read.add_argument("--limit", type=int, default=200)
    p_read.add_argument("--max-chars", type=int, default=None)
    p_read.add_argument("--byte-offset", type=int, default=None)
    p_read.add_argument("--max-bytes", type=int, default=None)
    p_read.add_argument("--max-edge", type=int, default=1568)
    p_read.add_argument("--input-file", default=None)
    p_read.add_argument("--json", action="store_true")

    p_write = sub.add_parser("write", help="Write remote file atomically.")
    _add_target_scope(p_write)
    p_write.add_argument("--path", default=None)
    p_write.add_argument("--content", default=None)
    p_write.add_argument("--content-file", default=None)
    p_write.add_argument("--mode", choices=["overwrite", "create_only", "append"], default="overwrite")
    p_write.add_argument("--create-dirs", action=argparse.BooleanOptionalAction, default=True)
    p_write.add_argument("--require-prior-read", action="store_true")
    p_write.add_argument("--expected-sha256", default=None)
    p_write.add_argument("--input-file", default=None)
    p_write.add_argument("--json", action="store_true")

    p_edit = sub.add_parser("edit", help="Edit remote file atomically.")
    _add_target_scope(p_edit)
    p_edit.add_argument("--path", default=None)
    p_edit.add_argument("--old-string", default=None)
    p_edit.add_argument("--new-string", default=None)
    p_edit.add_argument("--replace-all", action="store_true")
    p_edit.add_argument("--start-line", type=int, default=None)
    p_edit.add_argument("--end-line", type=int, default=None)
    p_edit.add_argument("--normalize-crlf", action=argparse.BooleanOptionalAction, default=True)
    p_edit.add_argument("--require-prior-read", action="store_true")
    p_edit.add_argument("--expected-sha256", default=None)
    p_edit.add_argument("--input-file", default=None)
    p_edit.add_argument("--json", action="store_true")

    p_patch = sub.add_parser("apply-patch", help="Apply Freeform or Unified Diff patch atomically.")
    _add_target_scope(p_patch)
    p_patch.add_argument("--patch", default=None)
    p_patch.add_argument("--patch-file", default=None)
    p_patch.add_argument("--input-file", default=None)
    p_patch.add_argument("--json", action="store_true")

    p_glob = sub.add_parser("glob", help="Search remote files by glob pattern.")
    _add_target_scope(p_glob)
    p_glob.add_argument("--pattern", default=None)
    p_glob.add_argument("--path", default=None)
    p_glob.add_argument("--limit", type=int, default=100)
    p_glob.add_argument("--offset", type=int, default=0)
    p_glob.add_argument("--respect-gitignore", action=argparse.BooleanOptionalAction, default=True)
    p_glob.add_argument("--hidden", action="store_true")
    p_glob.add_argument("--include-sensitive", action="store_true")
    p_glob.add_argument("--input-file", default=None)
    p_glob.add_argument("--json", action="store_true")

    p_grep = sub.add_parser("grep", help="Search remote file contents.")
    _add_target_scope(p_grep)
    p_grep.add_argument("--pattern", default=None)
    p_grep.add_argument("--path", default=None)
    p_grep.add_argument("--glob", default=None)
    p_grep.add_argument("--output-mode", choices=["content", "files", "files_with_matches", "count"], default="content")
    p_grep.add_argument("-i", "--case-insensitive", action="store_true")
    p_grep.add_argument("-F", "--fixed-strings", action="store_true")
    p_grep.add_argument("--context-lines", type=int, default=0)
    p_grep.add_argument("--hidden", action="store_true")
    p_grep.add_argument("--include-sensitive", action="store_true")
    p_grep.add_argument("--sort-by-mtime", action="store_true")
    p_grep.add_argument("--limit", type=int, default=200)
    p_grep.add_argument("--offset", type=int, default=0)
    p_grep.add_argument("--input-file", default=None)
    p_grep.add_argument("--json", action="store_true")

    p_ls = sub.add_parser("ls", help="List remote directory entries.")
    _add_target_scope(p_ls)
    p_ls.add_argument("--path", default=None)
    p_ls.add_argument("--all", action="store_true")
    p_ls.add_argument("--max-depth", type=int, default=1)
    p_ls.add_argument("--limit", type=int, default=200)
    p_ls.add_argument("--input-file", default=None)
    p_ls.add_argument("--json", action="store_true")

    p_bash = sub.add_parser("bash", help="Execute remote shell command via subreaper FastLane.")
    _add_target_scope(p_bash)
    p_bash.add_argument("--command", dest="bash_command", default=None)
    p_bash.add_argument("--content-file", default=None)
    p_bash.add_argument("--cwd", default=None)
    p_bash.add_argument("--yield-ms", type=int, default=None, help="Optional FastLane yield ms before detaching (omit to wait until remote exit by default).")
    p_bash.add_argument("--background", action="store_true", help="Detach immediately and return job_id without waiting for exit.")
    p_bash.add_argument("--timeout", type=float, default=3600.0, help="Total wait timeout in seconds when waiting until remote exit (default 3600).")
    p_bash.add_argument("--timeout-ms", type=int, default=None)
    p_bash.add_argument("--tty", action="store_true")
    p_bash.add_argument("--interactive", action="store_true")
    p_bash.add_argument("--confirm", action="store_true")
    p_bash.add_argument("--description", default=None)
    p_bash.add_argument("--input-file", default=None)
    p_bash.add_argument("--json", action="store_true")

    p_job = sub.add_parser("job", help="Manage remote background jobs (status/output/wait/stdin/stop/list).")
    p_job.add_argument("action", choices=["status", "output", "wait", "stdin", "stop", "list"])
    _add_target_scope(p_job)
    p_job.add_argument("--job-id", default=None)
    p_job.add_argument("--wait-ms", type=int, default=0)
    p_job.add_argument("--timeout", type=float, default=None, help="Total wait timeout in seconds (action=wait, default 3600).")
    p_job.add_argument("--cursor", type=int, default=None)
    p_job.add_argument("--tail-lines", type=int, default=None)
    p_job.add_argument("--chars", default=None)
    p_job.add_argument("--eof", action="store_true")
    p_job.add_argument("--filter", default=None)
    p_job.add_argument("--full", action="store_true")
    p_job.add_argument("--confirm", action="store_true")
    p_job.add_argument("--grace-ms", type=int, default=None)
    p_job.add_argument("--active-only", action=argparse.BooleanOptionalAction, default=True)
    p_job.add_argument("--input-file", default=None)
    p_job.add_argument("--json", action="store_true")

    return parser


def run(argv: Sequence[str] | None = None, *, pool: RpcConnectionPool | None = None) -> int:
    """Main entry point for `mindie-agent remote <subcmd>`."""
    parser = _build_parser()
    args = parse_with_exit_guard(parser, list(sys.argv[1:] if argv is None else argv))
    if isinstance(args, int):
        return args

    as_json = bool(getattr(args, "json", False))
    try:
        cmd = args.command
        if cmd == "auth":
            return _handle_auth(args)
        if cmd == "probe":
            return _handle_probe(args, pool=pool)
        if cmd == "artifact":
            return _handle_artifact(args, pool=pool)
        if cmd == "validate":
            return _handle_validate(args, pool=pool)

        input_file = getattr(args, "input_file", None)
        data = load_json_input_file(input_file) if input_file else {}
        if not isinstance(data, dict):
            raise InputPayloadError(f"--input-file {input_file!r} must contain a JSON object", error_code="INVALID_JSON")

        if cmd == "read":
            region_raw = data.get("region")
            region = (
                ImageRegion(
                    x=int(region_raw["x"]),
                    y=int(region_raw["y"]),
                    width=int(region_raw["width"]),
                    height=int(region_raw["height"]),
                )
                if isinstance(region_raw, dict)
                else None
            )
            req = RemoteReadRequest(
                path=str(args.path or data["path"]),
                target=_scoped_target(args, data.get("target")),
                offset=int(data.get("offset", args.offset)),
                limit=int(data.get("limit", args.limit)),
                max_chars=args.max_chars if args.max_chars is not None else data.get("max_chars"),
                byte_offset=args.byte_offset if args.byte_offset is not None else data.get("byte_offset"),
                max_bytes=args.max_bytes if args.max_bytes is not None else data.get("max_bytes"),
                max_edge=int(data.get("max_edge", args.max_edge)),
                region=region,
            )
            return _emit_tool_result(remote_read(req, pool=pool), as_json=as_json)

        if cmd == "write":
            if args.content_file:
                try:
                    content = Path(args.content_file).read_bytes().decode("utf-8", errors="strict")
                except UnicodeDecodeError as exc:
                    raise InputPayloadError(
                        "--content-file must contain valid UTF-8", error_code="INVALID_ARGUMENTS",
                    ) from exc
            elif args.content is not None:
                content = args.content
            else:
                content = str(data["content"])
            req_w = RemoteWriteRequest(
                path=str(args.path or data["path"]),
                content=content,
                target=_scoped_target(args, data.get("target")),
                mode=WriteMode(str(data.get("mode", args.mode))),
                create_dirs=bool(data.get("create_dirs", args.create_dirs)),
                require_prior_read=bool(data.get("require_prior_read", args.require_prior_read)),
                expected_sha256=args.expected_sha256 or data.get("expected_sha256"),
            )
            return _emit_tool_result(remote_write(req_w, pool=pool), as_json=as_json)

        if cmd == "edit":
            edits_raw = data.get("edits") or ()
            edits = tuple(
                EditHunk(
                    old_string=str(h["old_string"]),
                    new_string=str(h["new_string"]),
                    replace_all=bool(h.get("replace_all", False)),
                    start_line=h.get("start_line"),
                    end_line=h.get("end_line"),
                )
                for h in edits_raw
            )
            req_e = RemoteEditRequest(
                path=str(args.path or data["path"]),
                target=_scoped_target(args, data.get("target")),
                old_string=args.old_string if args.old_string is not None else data.get("old_string"),
                new_string=args.new_string if args.new_string is not None else data.get("new_string"),
                replace_all=bool(data.get("replace_all", args.replace_all)),
                edits=edits,
                start_line=args.start_line if args.start_line is not None else data.get("start_line"),
                end_line=args.end_line if args.end_line is not None else data.get("end_line"),
                normalize_crlf=bool(data.get("normalize_crlf", args.normalize_crlf)),
                require_prior_read=bool(data.get("require_prior_read", args.require_prior_read)),
                expected_sha256=args.expected_sha256 or data.get("expected_sha256"),
            )
            return _emit_tool_result(remote_edit(req_e, pool=pool), as_json=as_json)

        if cmd == "apply-patch":
            if args.patch_file:
                patch_text = Path(args.patch_file).read_bytes().decode("utf-8-sig")
            elif args.patch is not None:
                patch_text = args.patch
            else:
                patch_text = str(data["patch"])
            req_p = RemoteApplyPatchRequest(
                patch=patch_text,
                target=_scoped_target(args, data.get("target")),
            )
            return _emit_tool_result(remote_apply_patch(req_p, pool=pool), as_json=as_json)

        if cmd == "glob":
            req_g = RemoteGlobRequest(
                pattern=str(args.pattern or data["pattern"]),
                target=_scoped_target(args, data.get("target")),
                path=args.path if args.path is not None else data.get("path"),
                limit=int(data.get("limit", args.limit)),
                offset=int(data.get("offset", args.offset)),
                respect_gitignore=bool(data.get("respect_gitignore", args.respect_gitignore)),
                excludes=tuple(str(x) for x in (data.get("excludes") or ())),
                max_depth=data.get("max_depth"),
                entry_type=data.get("entry_type", "any"),
                hidden=bool(data.get("hidden", args.hidden)),
                include_sensitive=bool(data.get("include_sensitive", args.include_sensitive)),
            )
            return _emit_tool_result(remote_glob(req_g, pool=pool), as_json=as_json)

        if cmd == "grep":
            output_mode = str(data.get("output_mode", args.output_mode))
            req_gr = RemoteGrepRequest(
                pattern=str(args.pattern or data["pattern"]),
                target=_scoped_target(args, data.get("target")),
                path=args.path if args.path is not None else data.get("path"),
                glob=args.glob if args.glob is not None else data.get("glob"),
                output_mode=GrepOutputMode("files" if output_mode == "files_with_matches" else output_mode),
                case_insensitive=bool(data.get("case_insensitive", args.case_insensitive)),
                fixed_strings=bool(data.get("fixed_strings", args.fixed_strings)),
                context_lines=int(data.get("context_lines", args.context_lines)),
                hidden=bool(data.get("hidden", args.hidden)),
                include_sensitive=bool(data.get("include_sensitive", args.include_sensitive)),
                sort_by_mtime=bool(data.get("sort_by_mtime", args.sort_by_mtime)),
                limit=int(data.get("limit", args.limit)),
                offset=int(data.get("offset", args.offset)),
            )
            return _emit_tool_result(remote_grep(req_gr, pool=pool), as_json=as_json)

        if cmd == "ls":
            req_ls = RemoteLsRequest(
                target=_scoped_target(args, data.get("target")),
                path=args.path if args.path is not None else data.get("path"),
                all=bool(data.get("all", args.all)),
                max_depth=int(data.get("max_depth", args.max_depth)),
                limit=int(data.get("limit", args.limit)),
                ignore_globs=tuple(str(x) for x in (data.get("ignore_globs") or ())),
            )
            return _emit_tool_result(remote_ls(req_ls, pool=pool), as_json=as_json)

        if cmd == "bash":
            if args.content_file:
                bash_cmd = Path(args.content_file).read_text(encoding="utf-8-sig")
            elif args.bash_command is not None:
                bash_cmd = args.bash_command
            else:
                bash_cmd = str(data["command"])
            explicit_bg = bool(data.get("background", args.background))
            explicit_yield = args.yield_ms is not None or "yield_ms" in data
            if explicit_bg:
                eff_yield_ms = 0
                auto_wait = False
            elif explicit_yield:
                eff_yield_ms = int(data.get("yield_ms", args.yield_ms))
                auto_wait = False
            else:
                eff_yield_ms = 30_000
                auto_wait = True
            eff_target = _scoped_target(args, data.get("target"))
            req_b = RemoteBashRequest(
                command=bash_cmd,
                target=eff_target,
                cwd=args.cwd if args.cwd is not None else data.get("cwd"),
                yield_ms=eff_yield_ms,
                timeout_ms=args.timeout_ms if args.timeout_ms is not None else data.get("timeout_ms"),
                tty=bool(data.get("tty", args.tty)),
                interactive=bool(data.get("interactive", args.interactive)),
                confirm=bool(data.get("confirm", args.confirm)),
                description=args.description if args.description is not None else data.get("description"),
            )
            res = remote_bash(req_b, pool=pool)
            if (
                auto_wait
                and not res.is_error
                and isinstance(res.payload, dict)
                and res.payload.get("mode") == "background"
                and res.payload.get("job_id")
            ):
                wait_to_s = float(data.get("timeout", args.timeout))
                wait_ms_total = max(1000, int(wait_to_s * 1000))
                res = remote_job(
                    RemoteJobRequest(
                        action=JobAction.WAIT,
                        target=eff_target,
                        job_id=str(res.payload["job_id"]),
                        wait_ms=wait_ms_total,
                        cursor=0,
                    ),
                    pool=pool,
                )
            rc = _emit_tool_result(res, as_json=as_json)
            if not as_json and rc == int(ExitCode.OK) and isinstance(res.payload, dict) and "exit_code" in res.payload:
                remote_rc = res.payload["exit_code"]
                if isinstance(remote_rc, int) and not isinstance(remote_rc, bool) and remote_rc != 0:
                    return int(ExitCode.RUNTIME_ERROR)
            return rc

        if cmd == "job":
            action_enum = JobAction(args.action)
            raw_wait_ms = int(data.get("wait_ms", args.wait_ms))
            raw_timeout = args.timeout if args.timeout is not None else data.get("timeout")
            if action_enum is JobAction.WAIT and raw_wait_ms <= 0:
                raw_wait_ms = int(float(raw_timeout) * 1000) if raw_timeout is not None else 3_600_000
            req_j = RemoteJobRequest(
                action=action_enum,
                target=_scoped_target(args, data.get("target")),
                job_id=args.job_id if args.job_id is not None else data.get("job_id"),
                wait_ms=raw_wait_ms,
                cursor=args.cursor if args.cursor is not None else data.get("cursor"),
                tail_lines=args.tail_lines if args.tail_lines is not None else data.get("tail_lines"),
                chars=args.chars if args.chars is not None else data.get("chars"),
                eof=bool(data.get("eof", args.eof)),
                filter=args.filter if args.filter is not None else data.get("filter"),
                full=bool(data.get("full", args.full)),
                confirm=bool(data.get("confirm", args.confirm)),
                grace_ms=args.grace_ms if args.grace_ms is not None else data.get("grace_ms"),
                active_only=bool(data.get("active_only", args.active_only)),
            )
            res_j = remote_job(req_j, pool=pool)
            rc_j = _emit_tool_result(res_j, as_json=as_json)
            if (
                action_enum is JobAction.WAIT
                and not as_json
                and rc_j == int(ExitCode.OK)
                and isinstance(res_j.payload, dict)
                and "exit_code" in res_j.payload
            ):
                remote_rc = res_j.payload["exit_code"]
                if type(remote_rc) is int and remote_rc != 0:
                    return int(ExitCode.RUNTIME_ERROR)
            return rc_j

        raise ValueError(f"Unsupported remote subcommand: {cmd!r}")
    except RemoteError as exc:
        return _emit_tool_result(result_from_remote_error(generate_op_id(), exc), as_json=as_json)
    except KeyError as exc:
        return emit_error_result(InputPayloadError(str(exc), error_code="INVALID_ARGUMENTS"), as_json=as_json)
    except (Exception, KeyboardInterrupt) as exc:
        return emit_error_result(exc, as_json=as_json)


main = run
