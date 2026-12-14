# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] High-performance SSH transport layer: MDRP v2 20-byte big-endian binary framing
(including RPC_BIN raw channel), 32-slot RpcConnection pool with zero-20Hz Event waiting,
hot-path zero pre-probe + 16-state not_sent lazy-repair state machine, 12s TTL container
64-char ID pinning cache, cross-platform SSH binary discovery cache, macOS single shared
<8 MiB guardian, triple-no-mux run_stream, and two-stage read-only SSH connection diagnostics.

[Invariants]
- Depends only on stdlib, mindie_agent.core, and lower mindie_agent.remote modules (api, target, auth).
- Zero direct subprocess.Popen/run calls; all local child spawning routes through core.api.spawn_owned()
  / core.api.run_owned() (Win32 CREATE_NO_WINDOW+Job Object, Linux PR_SET_PDEATHSIG+setsid).
- Pool key = (host, port, user, auth_identity_hash, container_id) explicitly EXCLUDES repair_allowed().
- Hot path performs ZERO pre-probe SSH calls; lazy repair triggers strictly on the single
  (rc==255 AND stdout==0 AND !ready_received AND 'Permission denied (publickey' in stderr) cell.
- Container 64-hex ID mismatch evicts cache/pool and raises ContainerPinnedError (zero silent retry).
- Always handles `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] Pool guarded by threading.Condition bounded by Deadline; single-frame write_lock;
container cache TTL=12.0s; idle pool eviction TTL=300.0s.
[Side-Effect Policy] Zero side effects on import; macOS guardian spawned lazily at most once and
cleaned up automatically at process exit.
"""

from __future__ import annotations

import atexit
import base64
import contextlib
import hashlib
import json
import os
import re
import shlex
import struct
import sys
import threading
import time
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO, Literal

from mindie_agent.core.api import (
    CancellationToken,
    Deadline,
    OutcomeState,
    OwnedProcess,
    PlatformKind,
    ProcessOutcome,
    ProcessSpec,
    SpawnSpec,
    SubmissionState,
    current_platform,
    record_degraded,
    redact_local,
    resolve_config_home,
    run_owned,
    spawn_owned,
)
from mindie_agent.core.process import BoundedPipeCapture, finalize_pipe_capture
from mindie_agent.remote.api import (
    CONTAINER_ID_CACHE_TTL_S,
    MAX_RUN_CAPTURE_BYTES,
    RPC_MAX_FRAME_PAYLOAD,
    RPC_POOL_IDLE_TTL_S,
    RPC_POOL_LIMIT,
    RPC_SOURCE_CACHE_LIMIT,
    RPC_WIRE_MAGIC,
    RPC_WIRE_VERSION,
    AuthError,
    AuthProfile,
    ContainerMode,
    ContainerPinnedError,
    RemoteError,
    RpcFrame,
    RpcFrameFlags,
    RpcPoolKey,
    RpcProtocolError,
    RpcResponse,
    RpcStreamType,
    SshDiagnoseReport,
    TargetSpec,
    UncertainSubmissionError,
)
from mindie_agent.remote.auth import (
    SshRunner,
    auth_dir,
    compute_auth_id,
    compute_identity_sha256,
    load_auth_profile_for_target,
    reinstall_key_with_fallback,
    resolve_fallback_secret,
    safe_auth_error_details,
)
from mindie_agent.remote.target import (
    TRIPLET_NO_MUX_OPTS,
    _validate_ssh_arg_token,
    build_ssh_argv,
    clear_ssh_discovery_cache,
    discover_ssh_binary,
    endpoint_key_for_target,
    is_valid_container_id_64,
    resolve_ssh_route,
    target_from_machine_entry,
    with_ssh_route,
)

__all__ = (
    "CONNECTION_PROBE_SCRIPT",
    "MDRP_HEADER_SIZE",
    "MDRP_HEADER_STRUCT",
    "TRIPLET_NO_MUX_OPTS",
    "render_shell_ssh_cmd",
    "run_machine_ssh_command",
    "ConnectFailureDecision",
    "ContainerIdCache",
    "MacOSProcessGuardian",
    "RpcConnection",
    "RpcConnectionPool",
    "StreamOutcome",
    "build_remote_worker_bootstrap",
    "build_ssh_argv",
    "classify_connect_failure",
    "clear_ssh_discovery_cache",
    "decode_frame_from_stream",
    "decode_frame_payload",
    "diagnose_connection",
    "discover_ssh_binary",
    "encode_binary_split_frame",
    "encode_frame",
    "encode_json_frame",
    "get_macos_guardian",
    "get_rpc_pool",
    "is_container_vanished_error",
    "read_only",
    "repair_allowed",
    "resolve_ssh_command_for_machine",
    "run_stream",
    "wrap_docker_exec_cmd",
)

MDRP_HEADER_STRUCT = struct.Struct("!4sBBHQI")
MDRP_HEADER_SIZE = MDRP_HEADER_STRUCT.size  # Strictly 20 bytes
_META_LEN_STRUCT = struct.Struct("!I")
_BAD_MAGIC_SAMPLE_CAP = 256
_BOOTSTRAP_CMDLINE_LIMIT = 4096

CONNECTION_PROBE_SCRIPT: str = (
    "printf '__MINDIE_PROBE_OK__ %s\\n' \"$(date +%s%3N 2>/dev/null || date +%s000)\""
)

_CONTAINER_VANISHED_NEEDLES: tuple[str, ...] = (
    "no such container",
    "is not running",
    "container destroyed",
    "container is paused",
    "cannot exec in a stopped",
    "is restarting",
)

_PUBKEY_DENIED_NEEDLE = "Permission denied (publickey"
SshPreconnectCause = Literal[
    "ssh_name_resolution_failed", "ssh_connect_refused", "tcp_unreachable", "ssh_host_key_verification_failed",
]
_PRECONNECT_FAILURES: tuple[tuple[SshPreconnectCause, tuple[str, ...]], ...] = (
    ("ssh_name_resolution_failed", ("could not resolve hostname", "name or service not known",
                                    "temporary failure in name resolution", "nodename nor servname provided")),
    ("ssh_connect_refused", ("connection refused",)),
    ("tcp_unreachable", ("no route to host", "network is unreachable", "connection timed out", "operation timed out")),
    ("ssh_host_key_verification_failed", ("host key verification failed",)),
)


_READ_ONLY_CTX: ContextVar[bool] = ContextVar("mindie_remote_read_only", default=False)

_MACOS_GUARDIAN_LOCK = threading.Lock()
_MACOS_GUARDIAN_SINGLETON: MacOSProcessGuardian | None = None

_GLOBAL_POOL_LOCK = threading.Lock()
_GLOBAL_POOL: RpcConnectionPool | None = None


def repair_allowed() -> bool:
    """Return True unless currently executing inside a read_only() context."""
    return not _READ_ONLY_CTX.get()


@contextmanager
def read_only() -> Iterator[None]:
    """Context manager disabling lazy auth repair without changing RpcConnection pool_key."""
    token = _READ_ONLY_CTX.set(True)
    try:
        yield
    finally:
        _READ_ONLY_CTX.reset(token)


# ---------------------------------------------------------------------------
# MDRP v2 fixed 20-byte big-endian binary framing protocol
# ---------------------------------------------------------------------------
def encode_frame(frame: RpcFrame) -> bytes:
    """Serialize RpcFrame to MDRP v2 wire bytes (20B big-endian header + payload)."""
    if frame.magic != RPC_WIRE_MAGIC:
        raise RpcProtocolError(
            "bad_magic",
            f"Invalid MDRP frame magic: {frame.magic!r}",
            submission_state=SubmissionState.NOT_SENT,
        )
    if frame.version != RPC_WIRE_VERSION:
        raise RpcProtocolError(
            "unsupported_version",
            f"Unsupported MDRP version: {frame.version}",
            submission_state=SubmissionState.NOT_SENT,
        )
    if frame.req_id < 0 or frame.req_id >= (1 << 64):
        raise RpcProtocolError(
            "invalid_req_id",
            f"req_id out of uint64 range: {frame.req_id}",
            submission_state=SubmissionState.NOT_SENT,
        )
    payload_len = len(frame.payload)
    if payload_len > RPC_MAX_FRAME_PAYLOAD:
        raise RpcProtocolError(
            "frame_too_large",
            f"Frame payload {payload_len} exceeds RPC_MAX_FRAME_PAYLOAD ({RPC_MAX_FRAME_PAYLOAD})",
            submission_state=SubmissionState.NOT_SENT,
            details={"payload_len": payload_len, "limit": RPC_MAX_FRAME_PAYLOAD},
        )
    header = MDRP_HEADER_STRUCT.pack(
        frame.magic,
        int(frame.version),
        int(frame.stream_type),
        int(frame.flags) & 0xFFFF,
        int(frame.req_id),
        payload_len,
    )
    return header + frame.payload


def encode_json_frame(
    stream_type: RpcStreamType,
    req_id: int,
    body: dict[str, Any],
    *,
    flags: int = RpcFrameFlags.NONE,
    compress: bool = False,
) -> bytes:
    """Encode a JSON control/request/response/event object as an MDRP v2 frame."""
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    out_flags = int(flags)
    if compress:
        raw = zlib.compress(raw, level=6)
        out_flags |= int(RpcFrameFlags.COMPRESSED_ZLIB)
    return encode_frame(
        RpcFrame(
            stream_type=stream_type,
            req_id=req_id,
            payload=raw,
            flags=out_flags,
        )
    )


def encode_binary_split_frame(
    req_id: int,
    meta: dict[str, Any],
    raw_bytes: bytes,
    *,
    stream_type: RpcStreamType = RpcStreamType.RPC_BIN,
    flags: int = RpcFrameFlags.NONE,
) -> bytes:
    """Encode a zero-Base64 RPC_BIN frame: [4B BE meta_len][meta_json][raw_bytes]."""
    meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    payload = _META_LEN_STRUCT.pack(len(meta_bytes)) + meta_bytes + raw_bytes
    return encode_frame(
        RpcFrame(
            stream_type=stream_type,
            req_id=req_id,
            payload=payload,
            flags=int(flags) | int(RpcFrameFlags.BINARY_SPLIT),
        )
    )


def _read_exact(stream: BinaryIO, count: int) -> bytes:
    if count == 0:
        return b""
    buf = bytearray()
    while len(buf) < count:
        chunk = stream.read(count - len(buf))
        if not chunk:
            if not buf:
                raise EOFError("Stream closed at frame boundary")
            raise EOFError(f"Truncated frame: expected {count} bytes, got {len(buf)}")
        buf.extend(chunk)
    return bytes(buf)


def decode_frame_from_stream(stream: BinaryIO) -> RpcFrame:
    """Read and validate one MDRP v2 frame from a binary stream (4B magic checked first)."""
    magic = _read_exact(stream, 4)
    if magic != RPC_WIRE_MAGIC:
        sample = magic
        try:
            extra = stream.read(_BAD_MAGIC_SAMPLE_CAP - 4)
            if extra:
                sample += extra
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("rpc_frame_fd_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        raise RpcProtocolError(
            "bad_magic",
            f"MDRP v2 bad magic {magic!r}; remote shell banner or non-protocol noise detected",
            submission_state=SubmissionState.UNCERTAIN,
            details={"sample": sample[:_BAD_MAGIC_SAMPLE_CAP].decode("utf-8", errors="replace")},
        )

    rest_hdr = _read_exact(stream, MDRP_HEADER_SIZE - 4)
    _, version, stream_type_raw, flags, req_id, payload_len = MDRP_HEADER_STRUCT.unpack(
        magic + rest_hdr
    )
    if version != RPC_WIRE_VERSION:
        raise RpcProtocolError(
            "unsupported_version",
            f"Unsupported MDRP wire version: {version} (expected {RPC_WIRE_VERSION})",
            submission_state=SubmissionState.UNCERTAIN,
            details={"version": version},
        )
    try:
        stream_type = RpcStreamType(stream_type_raw)
    except ValueError as exc:
        raise RpcProtocolError(
            "invalid_stream_type",
            f"Unknown MDRP stream_type byte: 0x{stream_type_raw:02x}",
            submission_state=SubmissionState.UNCERTAIN,
        ) from exc
    if payload_len > RPC_MAX_FRAME_PAYLOAD:
        raise RpcProtocolError(
            "frame_too_large",
            f"Incoming MDRP frame payload {payload_len} exceeds limit {RPC_MAX_FRAME_PAYLOAD}",
            submission_state=SubmissionState.UNCERTAIN,
            details={"payload_len": payload_len, "limit": RPC_MAX_FRAME_PAYLOAD},
        )
    payload = _read_exact(stream, payload_len)
    return RpcFrame(
        stream_type=stream_type,
        req_id=req_id,
        payload=payload,
        flags=flags,
        version=version,
        magic=magic,
    )


def decode_frame_payload(frame: RpcFrame) -> tuple[dict[str, Any], bytes]:
    """Decode frame payload into (meta_dict, raw_binary_bytes)."""
    data = frame.payload
    if frame.flags & int(RpcFrameFlags.COMPRESSED_ZLIB):
        decomp = zlib.decompressobj()
        data = decomp.decompress(data, RPC_MAX_FRAME_PAYLOAD + 1)
        if len(data) > RPC_MAX_FRAME_PAYLOAD or decomp.unconsumed_tail:
            raise RpcProtocolError(
                "decompressed_frame_too_large",
                "Decompressed MDRP payload exceeds RPC_MAX_FRAME_PAYLOAD",
                submission_state=SubmissionState.UNCERTAIN,
            )

    if frame.flags & int(RpcFrameFlags.BINARY_SPLIT):
        if len(data) < 4:
            raise RpcProtocolError(
                "truncated_binary_split",
                "BINARY_SPLIT payload shorter than 4-byte meta_len prefix",
                submission_state=SubmissionState.UNCERTAIN,
            )
        (meta_len,) = _META_LEN_STRUCT.unpack_from(data, 0)
        if 4 + meta_len > len(data):
            raise RpcProtocolError(
                "invalid_binary_split_meta_len",
                f"BINARY_SPLIT meta_len {meta_len} exceeds payload length {len(data) - 4}",
                submission_state=SubmissionState.UNCERTAIN,
            )
        meta_raw = data[4 : 4 + meta_len]
        raw_bytes = data[4 + meta_len :]
        meta = json.loads(meta_raw.decode("utf-8"))
        if not isinstance(meta, dict):
            raise RpcProtocolError(
                "invalid_json_meta",
                "MDRP BINARY_SPLIT metadata must be a JSON object",
                submission_state=SubmissionState.UNCERTAIN,
            )
        return (meta, raw_bytes)

    parsed = json.loads(data.decode("utf-8")) if data else {}
    if not isinstance(parsed, dict):
        raise RpcProtocolError(
            "invalid_json_payload",
            "MDRP JSON payload must be an object",
            submission_state=SubmissionState.UNCERTAIN,
        )
    return (parsed, b"")


def build_remote_worker_bootstrap(
    worker_source: str,
    *,
    python_bin: str = "python3",
) -> tuple[str, bytes | None]:
    """Build Win-8191B-safe remote `python3 -I -u -c ...` command and optional stdin code frame.

    If compressed inline command <= 4096B, returns (cmd, None).
    Otherwise returns a ~250B stub + length-prefixed zlib code blob to stream on stdin first.
    """
    compressed = zlib.compress(worker_source.encode("utf-8"), level=9)
    b64 = base64.b64encode(compressed).decode("ascii")
    inline_cmd = (
        f"{shlex.quote(python_bin)} -I -u -c "
        f"\"import base64,zlib;exec(zlib.decompress(base64.b64decode('{b64}')).decode('utf-8'))\""
    )
    if len(inline_cmd) <= _BOOTSTRAP_CMDLINE_LIMIT:
        return (inline_cmd, None)

    stub = (
        "import struct,sys,zlib;r=sys.stdin.buffer.read\n"
        "def rx(k):\n"
        " b=bytearray()\n"
        " while len(b)<k:\n"
        "  c=r(k-len(b))\n"
        "  if not c:raise EOFError\n"
        "  b+=c\n"
        " return bytes(b)\n"
        "n=struct.unpack('!I',rx(4))[0];"
        "src=zlib.decompress(rx(n)).decode('utf-8');"
        "exec(compile(src,'<rpc_worker>','exec'),{'__name__':'__main__'})"
    )
    cmd = f"{shlex.quote(python_bin)} -I -u -c {shlex.quote(stub)}"
    stdin_blob = _META_LEN_STRUCT.pack(len(compressed)) + compressed
    return (cmd, stdin_blob)




def _extract_machine_field(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def resolve_ssh_command_for_machine(
    record: Any,
    remote_cmd: str,
    *,
    connect_timeout_s: float = 10.0,
    extra_ssh_opts: tuple[str, ...] = (),
    use_mux: bool = False,
    ssh_bin: str | None = None,
    platform_override: PlatformKind | None = None,
    deadline: Deadline | None = None,
) -> tuple[str, ...]:
    """Single auth-aware SSH argv builder for MachineRecord or mapping across coord/doctor/remote."""
    raw_host = _extract_machine_field(record, "ssh_host")
    if not isinstance(raw_host, str) or not raw_host.strip():
        raise RemoteError(
            "invalid_ssh_argument",
            "Machine record missing non-empty 'ssh_host'",
            submission_state=SubmissionState.NOT_SENT,
        )
    ssh_host = _validate_ssh_arg_token(raw_host.strip(), "host", allow_spaces=False)
    alias = _extract_machine_field(record, "alias")
    raw_auth_ref = _extract_machine_field(record, "auth_ref")
    auth_ref = raw_auth_ref.strip() if isinstance(raw_auth_ref, str) else None
    raw_identity = _extract_machine_field(record, "identity_file")
    if isinstance(raw_identity, str) and raw_identity.strip():
        _validate_ssh_arg_token(raw_identity.strip(), "identity_file", allow_spaces=True)

    raw_proxy_jump = _extract_machine_field(record, "proxy_jump")
    if raw_proxy_jump is None:
        raw_proxy_jump = dict(_extract_machine_field(record, "extra_fields", ())).get("proxy_jump")
    spec = target_from_machine_entry(
        str(alias or ssh_host),
        {
            "ssh_host": ssh_host,
            "ssh_user": str(_extract_machine_field(record, "ssh_user") or "root").strip() or "root",
            "ssh_port": _extract_machine_field(record, "ssh_port") or 22,
            "identity_file": raw_identity,
            "auth_ref": auth_ref,
            "proxy_jump": raw_proxy_jump,
        },
        force_mode="host",
        default_user="root",
    )
    spec, config_supplies_identity_or_proxy = resolve_ssh_route(
        spec, extra_ssh_opts=extra_ssh_opts, ssh_bin=ssh_bin, deadline=deadline,
    )
    if spec.identity_file and (
        not Path(spec.identity_file).is_file() or not os.access(spec.identity_file, os.R_OK)
    ):
        raise RemoteError(
            "SSH_IDENTITY_UNREADABLE",
            f"Configured SSH identity_file is missing or unreadable: {spec.identity_file}",
            submission_state=SubmissionState.NOT_SENT,
            details={"identity_file": spec.identity_file, "retryable": False},
        )

    # Explicit key, stored profile, then the default key if SSH config does not supply routing/auth.
    resolved_identity = spec.identity_file
    id_hash: str | None = None
    using_fallback_key = False
    if resolved_identity is None:
        auth_target = replace(spec, auth_ref=None) if spec.auth_ref == "ssh-key:default" else spec
        profile = load_auth_profile_for_target(auth_target)
        if profile is not None and profile.identity_file:
            p_path = Path(profile.identity_file).expanduser()
            if p_path.is_file() and os.access(p_path, os.R_OK):
                resolved_identity = str(p_path)
                id_hash = profile.identity_sha256
    if resolved_identity is None and not config_supplies_identity_or_proxy:
        for fallback_key in (
            auth_dir() / "keys" / "id_ed25519",
            resolve_config_home() / "ssh" / "id_ed25519",
        ):
            if fallback_key.is_file() and os.access(fallback_key, os.R_OK):
                resolved_identity = str(fallback_key)
                using_fallback_key = True
                break
    if resolved_identity is not None and id_hash is None:
        id_hash = compute_identity_sha256(resolved_identity)

    plat = current_platform() if platform_override is None else platform_override
    effective_mux = bool(use_mux and plat is not PlatformKind.WIN32)
    return build_ssh_argv(
        spec,
        remote_cmd,
        ssh_bin=ssh_bin,
        identity_file=resolved_identity,
        identity_sha256=id_hash,
        identities_only=False if using_fallback_key else None,
        use_mux=effective_mux,
        disable_mux=not effective_mux,
        connect_timeout_s=connect_timeout_s,
        extra_ssh_opts=extra_ssh_opts,
        platform_override=plat,
    )


def run_machine_ssh_command(
    record: object,
    remote_cmd: str,
    *,
    deadline: Deadline,
    connect_timeout_s: float = 10.0,
    stdin_bytes: bytes | None = None,
    max_capture_bytes: int = MAX_RUN_CAPTURE_BYTES,
    cancel_token: CancellationToken | None = None,
    ssh_bin: str | None = None,
    extra_ssh_opts: tuple[str, ...] = (),
) -> ProcessOutcome:
    """Execute one auth-aware SSH command and return the bounded process outcome."""
    if deadline.is_expired() or (cancel_token is not None and cancel_token.is_cancelled):
        return run_owned(ProcessSpec(argv=(ssh_bin or "ssh",), deadline=deadline, cancel_token=cancel_token))
    argv = resolve_ssh_command_for_machine(
        record, remote_cmd, connect_timeout_s=connect_timeout_s, ssh_bin=ssh_bin,
        extra_ssh_opts=extra_ssh_opts, deadline=deadline,
    )
    return run_owned(ProcessSpec(
        argv=argv, deadline=deadline, stdin_bytes=stdin_bytes,
        max_capture_bytes=max_capture_bytes, cancel_token=cancel_token,
    ))


def render_shell_ssh_cmd(
    target: TargetSpec, remote_cmd: str, *, ssh_bin: str = "ssh",
    identity_file: str | None = None, container_name: str | None = None,
) -> str:
    """Render a shell-safe native SSH invocation for a POSIX shell."""
    if container_name is not None:
        _validate_ssh_arg_token(container_name, "container_name")
        remote_cmd = shlex.join(("docker", "exec", container_name, "sh", "-lc", remote_cmd))
    return shlex.join(build_ssh_argv(target, remote_cmd, ssh_bin=ssh_bin, identity_file=identity_file))


def wrap_docker_exec_cmd(container_id_64: str, inner_cmd: str) -> str:
    """Wrap remote command in `docker exec -i <64-hex-id> sh -c ...` after strict ID check."""
    if not is_valid_container_id_64(container_id_64):
        raise ContainerPinnedError(
            "invalid_container_id_64",
            f"Refusing docker exec with non-64-hex container ID: {container_id_64!r}",
            submission_state=SubmissionState.NOT_SENT,
        )
    return f"docker exec -i {container_id_64} sh -c {shlex.quote(inner_cmd)}"


# ---------------------------------------------------------------------------
# 16-state truth table for 3-tuple not_sent lazy-repair classifier
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ConnectFailureDecision:
    """Result of classifying an SSH worker launch/connect failure against the 16-state truth table."""

    submission_state: SubmissionState
    should_repair: bool
    is_auth_failure: bool
    reason: str
    error_code: SshPreconnectCause | None = None


def classify_connect_failure(
    *,
    exit_code: int | None,
    stdout_bytes: int,
    ready_received: bool,
    stderr_text: str,
    repair_allowed_flag: bool,
    has_fallback_cred: bool,
    repair_attempt: int = 0,
) -> ConnectFailureDecision:
    """Evaluate exact 16-state truth table for hot-path lazy key repair.

    Repair is permitted ONLY when ALL 4 conditions hold simultaneously:
      1. exit_code == 255
      2. stdout_bytes == 0
      3. ready_received is False
      4. 'Permission denied (publickey' in stderr_text
    AND repair_allowed_flag is True AND has_fallback_cred is True AND repair_attempt == 0.
    All other 15 truth-table combinations NEVER trigger repair (repair count == 0).
    """
    rc_is_255 = exit_code == 255
    zero_stdout = stdout_bytes == 0
    not_ready = not ready_received
    pubkey_denied = _PUBKEY_DENIED_NEEDLE in stderr_text

    if rc_is_255 and zero_stdout and not_ready and pubkey_denied:
        can_repair = bool(repair_allowed_flag and has_fallback_cred and repair_attempt == 0)
        return ConnectFailureDecision(
            submission_state=SubmissionState.NOT_SENT,
            should_repair=can_repair,
            is_auth_failure=True,
            reason="pubkey_denied_not_sent_repair" if can_repair else "pubkey_denied_not_sent_no_repair",
        )

    if ready_received or stdout_bytes > 0:
        return ConnectFailureDecision(
            submission_state=SubmissionState.UNCERTAIN,
            should_repair=False,
            is_auth_failure=False,
            reason="post_ready_or_output_uncertain",
        )

    if rc_is_255:
        lowered = stderr_text.lower()
        for code, needles in _PRECONNECT_FAILURES:
            if any(needle in lowered for needle in needles):
                return ConnectFailureDecision(
                    submission_state=SubmissionState.NOT_SENT,
                    should_repair=False,
                    is_auth_failure=False,
                    reason=f"{code}_not_sent",
                    error_code=code,
                )
        return ConnectFailureDecision(
            submission_state=SubmissionState.UNCERTAIN,
            should_repair=False,
            is_auth_failure=False,
            reason="ssh_255_non_pubkey_uncertain",
        )

    return ConnectFailureDecision(
        submission_state=SubmissionState.UNCERTAIN,
        should_repair=False,
        is_auth_failure=False,
        reason="non_255_connect_failure_no_repair",
    )


# ---------------------------------------------------------------------------
# Container 64-hex ID 12s TTL cache & pinned mismatch guard
# ---------------------------------------------------------------------------
def is_container_vanished_error(text: str) -> bool:
    """Return True if stderr/error indicates a pinned Docker container vanished or stopped."""
    lowered = text.lower()
    return any(needle in lowered for needle in _CONTAINER_VANISHED_NEEDLES)


class _InflightContainerResolve:
    __slots__ = ("event", "result", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: str | None = None
        self.error: BaseException | None = None


class ContainerIdCache:
    """12s TTL cache mapping (host, port, user, auth_hash, container_name) -> 64-hex ID with singleflight."""

    __slots__ = ("_ttl_s", "_lock", "_entries", "_inflight")

    def __init__(self, *, ttl_s: float = CONTAINER_ID_CACHE_TTL_S) -> None:
        if not (10.0 <= ttl_s <= 15.0):
            raise ValueError(f"Container ID cache TTL must be within [10.0, 15.0]s, got {ttl_s}")
        self._ttl_s = ttl_s
        self._lock = threading.Lock()
        self._entries: dict[RpcPoolKey, tuple[str, float]] = {}
        self._inflight: dict[RpcPoolKey, _InflightContainerResolve] = {}

    def _key(self, target: TargetSpec, auth_identity_hash: str) -> RpcPoolKey:
        assert target.container_name is not None
        return (
            target.host, target.port, target.user, auth_identity_hash, target.container_name,
            target.route_key, target.ssh_token, target.ssh_config_file,
        )

    def get(
        self,
        target: TargetSpec,
        auth_identity_hash: str,
        *,
        now_monotonic: float | None = None,
    ) -> str | None:
        if not target.container_name:
            return target.container_id
        now = time.monotonic() if now_monotonic is None else now_monotonic
        key = self._key(target, auth_identity_hash)
        with self._lock:
            hit = self._entries.get(key)
            if hit is None:
                return None
            cid, ts = hit
            if (now - ts) <= self._ttl_s:
                return cid
            self._entries.pop(key, None)
            return None

    def put(
        self,
        target: TargetSpec,
        auth_identity_hash: str,
        container_id_64: str,
        *,
        now_monotonic: float | None = None,
    ) -> None:
        if not is_valid_container_id_64(container_id_64):
            raise ContainerPinnedError(
                "invalid_container_id_64",
                f"Container ID must be 64 lowercase hex chars, got {container_id_64!r}",
                submission_state=SubmissionState.NOT_SENT,
            )
        if not target.container_name:
            return
        now = time.monotonic() if now_monotonic is None else now_monotonic
        with self._lock:
            self._entries[self._key(target, auth_identity_hash)] = (container_id_64, now)

    def evict(self, target: TargetSpec, auth_identity_hash: str) -> bool:
        if not target.container_name:
            return False
        with self._lock:
            return self._entries.pop(self._key(target, auth_identity_hash), None) is not None

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def resolve_pinned_id(
        self,
        target: TargetSpec,
        auth_identity_hash: str,
        inspector: Callable[[TargetSpec], tuple[str, bool]],
        *,
        now_monotonic: float | None = None,
    ) -> str:
        """Resolve and cache 64-hex container ID (12s TTL) via host docker inspect."""
        if target.container_id is not None:
            if not is_valid_container_id_64(target.container_id):
                raise ContainerPinnedError(
                    "invalid_container_id_64",
                    f"Pinned container_id is invalid: {target.container_id!r}",
                    submission_state=SubmissionState.NOT_SENT,
                )
            return target.container_id
        if not target.container_name:
            raise ContainerPinnedError(
                "missing_container_name",
                "DOCKER_EXEC target requires container_name or pinned container_id",
                submission_state=SubmissionState.NOT_SENT,
            )

        cached = self.get(target, auth_identity_hash, now_monotonic=now_monotonic)
        if cached is not None:
            return cached

        key = self._key(target, auth_identity_hash)
        is_leader = False
        with self._lock:
            now = time.monotonic() if now_monotonic is None else now_monotonic
            entry = self._entries.get(key)
            if entry is not None and entry[1] > now:
                return entry[0]
            flight = self._inflight.get(key)
            if flight is None:
                flight = _InflightContainerResolve()
                self._inflight[key] = flight
                is_leader = True

        if not is_leader:
            flight.event.wait()
            if flight.error is not None:
                raise flight.error
            assert flight.result is not None
            return flight.result

        try:
            cid, running = inspector(target)
            cid_clean = cid.strip().lower()
            if not running:
                raise ContainerPinnedError(
                    "container_not_running",
                    f"Container {target.container_name!r} is not running",
                    submission_state=SubmissionState.NOT_SENT,
                    details={"container_name": target.container_name, "container_id": cid_clean or None},
                )
            if not is_valid_container_id_64(cid_clean):
                raise ContainerPinnedError(
                    "invalid_container_id_64",
                    f"docker inspect returned invalid 64-hex ID for {target.container_name!r}: {cid!r}",
                    submission_state=SubmissionState.NOT_SENT,
                )
            self.put(target, auth_identity_hash, cid_clean, now_monotonic=now_monotonic)
            flight.result = cid_clean
            return cid_clean
        except BaseException as exc:
            flight.error = exc
            raise
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            flight.event.set()


# ---------------------------------------------------------------------------
# macOS single shared <8 MiB lightweight process-group guardian
# ---------------------------------------------------------------------------
_MACOS_GUARDIAN_SCRIPT: str = (
    "import errno,os,selectors,signal,sys,time\n"
    "ctrl_fd=int(sys.argv[1])\n"
    "os.set_blocking(ctrl_fd,False)\n"
    "pgids=set()\n"
    "buf=bytearray()\n"
    "sel=selectors.DefaultSelector()\n"
    "sel.register(ctrl_fd,selectors.EVENT_READ)\n"
    "eof=False\n"
    "while not eof:\n"
    "    for _,_ in sel.select():\n"
    "        while True:\n"
    "            try:\n"
    "                chunk=os.read(ctrl_fd,4096)\n"
    "            except BlockingIOError:\n"
    "                break\n"
    "            except OSError:\n"
    "                eof=True\n"
    "                break\n"
    "            if not chunk:\n"
    "                eof=True\n"
    "                break\n"
    "            buf.extend(chunk)\n"
    "        while b'\\n' in buf:\n"
    "            nl=buf.index(b'\\n')\n"
    "            line=bytes(buf[:nl]).decode('ascii','ignore').strip()\n"
    "            del buf[:nl+1]\n"
    "            parts=line.split()\n"
    "            if len(parts)==2 and parts[1].isdigit():\n"
    "                pg=int(parts[1])\n"
    "                if parts[0]=='REG': pgids.add(pg)\n"
    "                elif parts[0]=='UNREG': pgids.discard(pg)\n"
    "sel.close()\n"
    "try: os.close(ctrl_fd)\n"
    "except OSError: pass\n"
    "if pgids:\n"
    "    for pg in list(pgids):\n"
    "        try: os.killpg(pg,signal.SIGTERM)\n"
    "        except OSError as e:\n"
    "            if e.errno not in (errno.ESRCH,errno.EPERM): pass\n"
    "    time.sleep(0.3)\n"
    "    for pg in list(pgids):\n"
    "        try: os.killpg(pg,signal.SIGKILL)\n"
    "        except OSError as e:\n"
    "            if e.errno not in (errno.ESRCH,errno.EPERM): pass\n"
)


class MacOSProcessGuardian:
    """Single shared <8 MiB guardian process reaping registered SSH pgids on parent crash."""

    __slots__ = ("_lock", "_proc", "_ctrl_w", "_closed")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: OwnedProcess | None = None
        self._ctrl_w: int | None = None
        self._closed = False

    @property
    def pid(self) -> int | None:
        with self._lock:
            return self._proc.pid if self._proc is not None and self._proc.poll() is None else None

    def _ensure_started_locked(self) -> int | None:
        if self._closed or sys.platform == "win32":
            return None
        if self._proc is not None and self._proc.poll() is None and self._ctrl_w is not None:
            return self._ctrl_w
        self._shutdown_locked()
        ctrl_r, ctrl_w = os.pipe()
        try:
            os.set_inheritable(ctrl_r, True)
            os.set_inheritable(ctrl_w, False)
            proc = spawn_owned(
                SpawnSpec(
                    argv=(sys.executable, "-I", "-u", "-c", _MACOS_GUARDIAN_SCRIPT, str(ctrl_r)),
                    stdin_pipe=False,
                    stdout_pipe=False,
                    stderr_pipe=False,
                    start_new_session=True,
                    kill_tree=False,
                    pdeathsig=None,
                    pass_fds=(ctrl_r,),
                )
            )
        except BaseException:
            os.close(ctrl_r)
            os.close(ctrl_w)
            raise
        os.close(ctrl_r)
        self._proc = proc
        self._ctrl_w = ctrl_w
        return ctrl_w

    def register_pgid(self, pgid: int) -> bool:
        """Register an SSH process group ID with the single shared guardian (<0.05ms)."""
        if pgid <= 0 or sys.platform == "win32":
            return False
        with self._lock:
            fd = self._ensure_started_locked()
            if fd is None:
                return False
            try:
                os.write(fd, f"REG {int(pgid)}\n".encode("ascii"))
                return True
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("guardian_register_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                return False

    def unregister_pgid(self, pgid: int) -> bool:
        """Unregister a reaped SSH process group ID."""
        if pgid <= 0:
            return False
        with self._lock:
            if self._ctrl_w is None:
                return False
            try:
                os.write(self._ctrl_w, f"UNREG {int(pgid)}\n".encode("ascii"))
                return True
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("guardian_unregister_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                return False

    def _shutdown_locked(self) -> None:
        if self._ctrl_w is not None:
            try:
                os.close(self._ctrl_w)
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("guardian_quit_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            self._ctrl_w = None
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                proc.wait(timeout=2.0)
            except TimeoutError as exc:
                record_degraded("macos_guardian_wait_timeout", f"{exc}")
            except OSError as exc:
                record_degraded("guardian_wait_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.terminate_tree(grace_s=0.3)
            with contextlib.suppress(OSError):
                proc.close()

    def shutdown(self) -> None:
        """Close control pipe so guardian exits cleanly."""
        with self._lock:
            self._closed = True
            self._shutdown_locked()


def get_macos_guardian() -> MacOSProcessGuardian:
    """Return process-wide singleton macOS guardian (lazily started on first register_pgid)."""
    global _MACOS_GUARDIAN_SINGLETON
    with _MACOS_GUARDIAN_LOCK:
        if _MACOS_GUARDIAN_SINGLETON is None:
            _MACOS_GUARDIAN_SINGLETON = MacOSProcessGuardian()
            atexit.register(_MACOS_GUARDIAN_SINGLETON.shutdown)
        return _MACOS_GUARDIAN_SINGLETON


# ---------------------------------------------------------------------------
# Full-duplex MDRP v2 RpcConnection (zero 20Hz polling, Event-driven)
# ---------------------------------------------------------------------------
def _wait_event_cancellable(
    ev: threading.Event,
    deadline: Deadline,
    cancel_token: CancellationToken | None,
) -> bool:
    """Wait on `ev` until signaled, `deadline` expires, or `cancel_token` cancels (0 polling)."""
    if cancel_token is None:
        return ev.wait(timeout=deadline.remaining_s())
    if cancel_token.is_cancelled:
        return True
    reg = getattr(cancel_token, "_register_waiter", None)
    unreg = getattr(cancel_token, "_unregister_waiter", None)
    if callable(reg) and callable(unreg):
        reg(ev)
        try:
            if cancel_token.is_cancelled:
                return True
            return ev.wait(timeout=deadline.remaining_s())
        finally:
            unreg(ev)
    while not ev.is_set():
        if cancel_token.is_cancelled:
            return True
        rem = deadline.remaining_s()
        if rem <= 0.0:
            return ev.is_set()
        if ev.wait(timeout=min(rem, 0.05)):
            return True
    return True


class _PendingCall:
    __slots__ = ("req_id", "event", "response", "error", "dispatched", "started_mono")

    def __init__(self, req_id: int) -> None:
        self.req_id = req_id
        self.event = threading.Event()
        self.response: RpcResponse | None = None
        self.error: Exception | None = None
        self.dispatched = False
        self.started_mono = time.monotonic()


class RpcConnection:
    """Single persistent full-duplex MDRP v2 connection over SSH stdio (or injected streams)."""

    def __init__(
        self,
        *,
        pool_key: RpcPoolKey,
        stdin: BinaryIO,
        stdout: BinaryIO,
        stderr: BinaryIO | None = None,
        process: OwnedProcess | None = None,
        guardian: MacOSProcessGuardian | None = None,
        bootstrap_blob: bytes | None = None,
    ) -> None:
        self.pool_key = pool_key
        self._stdin = stdin
        self._stdout = stdout
        self._stderr = stderr
        self._process = process
        self._guardian = guardian

        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._next_req_id = 1
        self._pending: dict[int, _PendingCall] = {}
        self._sent_code_keys: OrderedDict[str, None] = OrderedDict()
        self._stderr_capture = BoundedPipeCapture()

        self._ready_event = threading.Event()
        self._ready_info: dict[str, Any] | None = None
        self._connect_error: Exception | None = None
        self._stdout_bytes_seen = 0
        self._closed = False
        self.last_used_mono = time.monotonic()
        self.use_order = 0

        self._stderr_thread: threading.Thread | None = None
        if self._stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr_loop,
                name="mindie-rpc-stderr",
                daemon=True,
            )
            self._stderr_thread.start()

        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="mindie-rpc-reader",
            daemon=True,
        )
        self._reader_thread.start()

        self._bootstrap_thread: threading.Thread | None = None
        if bootstrap_blob is not None:
            blob = bytes(bootstrap_blob)

            def _write_bootstrap() -> None:
                try:
                    with self._write_lock:
                        mv = memoryview(blob)
                        chunk_sz = 16 * 1024
                        for off in range(0, len(mv), chunk_sz):
                            with self._state_lock:
                                if self._closed:
                                    return
                            self._stdin.write(mv[off : off + chunk_sz])
                            self._stdin.flush()
                except TimeoutError:
                    raise
                except (OSError, ValueError) as exc:
                    record_degraded("rpc_bootstrap_write_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                    return

            self._bootstrap_thread = threading.Thread(
                target=_write_bootstrap,
                name="mindie-rpc-bootstrap",
                daemon=True,
            )
            self._bootstrap_thread.start()

    @property
    def is_alive(self) -> bool:
        with self._state_lock:
            if self._closed:
                return False
        return not (self._process is not None and self._process.poll() is not None)

    @property
    def in_flight_count(self) -> int:
        with self._state_lock:
            return len(self._pending)

    @property
    def ready_info(self) -> dict[str, Any] | None:
        return self._ready_info

    @property
    def ready_received(self) -> bool:
        return self._ready_info is not None

    @property
    def stdout_bytes_seen(self) -> int:
        return self._stdout_bytes_seen

    def stderr_text(self) -> str:
        return self._stderr_capture.finalize(None)[0].decode("utf-8", errors="replace")

    def exit_code(self) -> int | None:
        return self._process.poll() if self._process is not None else None

    def _drain_stderr_loop(self) -> None:
        try:
            # The chunk callback selects read1 for buffered pipes, making live stderr visible before EOF.
            self._stderr_capture.drain_stream(self._stderr, 65_536, consume_chunk=lambda _chunk: None)
        except TimeoutError as exc:
            record_degraded("rpc_stderr_drain_timeout", f"{exc}")

    def _reader_loop(self) -> None:
        failure: Exception | None = None
        try:
            while True:
                frame = decode_frame_from_stream(self._stdout)
                self._stdout_bytes_seen += MDRP_HEADER_SIZE + len(frame.payload)
                meta, raw_bin = decode_frame_payload(frame)

                if frame.stream_type is RpcStreamType.EVENT_WAKE and frame.req_id == 0:
                    if meta.get("event") == "ready":
                        self._ready_info = meta
                        self._ready_event.set()
                    continue

                if frame.stream_type in (RpcStreamType.RPC_RESP, RpcStreamType.RPC_BIN):
                    with self._state_lock:
                        pending = self._pending.pop(frame.req_id, None)
                    if pending is None:
                        continue
                    elapsed_ms = (time.monotonic() - pending.started_mono) * 1000.0
                    ok = bool(meta.get("ok", False))
                    err_code = meta.get("error_code")
                    err_msg = meta.get("error_message")
                    err_details = meta.get("error_details")
                    result_obj = meta.get("result")
                    pending.response = RpcResponse(
                        req_id=frame.req_id,
                        ok=ok,
                        result=result_obj if isinstance(result_obj, dict) else {},
                        binary_data=raw_bin,
                        error_code=str(err_code) if err_code is not None else None,
                        error_message=str(err_msg) if err_msg is not None else None,
                        error_details=err_details if isinstance(err_details, dict) else {},
                        submission_state=(
                            SubmissionState.COMMITTED
                            if ok
                            else SubmissionState(meta.get("submission_state", "committed"))
                        ),
                        duration_ms=elapsed_ms,
                    )
                    pending.event.set()
        except EOFError as exc:
            failure = exc
        except RpcProtocolError as exc:
            failure = exc
        except TimeoutError as exc:
            failure = exc
        except OSError as exc:
            failure = exc
        except Exception as exc:
            failure = RpcProtocolError(
                "rpc_reader_error",
                f"RPC reader failed: {type(exc).__name__}: {exc}",
                submission_state=SubmissionState.UNCERTAIN,
            )
        finally:
            self._fail_all_pending(failure)

    def _fail_all_pending(self, failure: Exception | None) -> None:
        with self._state_lock:
            self._closed = True
            if self._connect_error is None and failure is not None:
                self._connect_error = failure
            pending_list = list(self._pending.values())
            self._pending.clear()
        self._ready_event.set()
        for p in pending_list:
            if p.error is None and p.response is None:
                if isinstance(failure, RpcProtocolError):
                    p.error = failure
                else:
                    p.error = UncertainSubmissionError(
                        "rpc_pipe_broken",
                        f"RPC connection terminated while request {p.req_id} was in flight: {failure}",
                        details={"req_id": p.req_id, "stderr_tail": self.stderr_text()[-512:]},
                    )
            p.event.set()

    def wait_ready(self, deadline: Deadline) -> dict[str, Any]:
        """Wait for initial EVENT_WAKE(ready) frame using Event.wait (zero polling)."""
        rem = deadline.remaining_s()
        signaled = self._ready_event.wait(timeout=rem)
        if not signaled:
            raise TimeoutError("Timed out waiting for remote rpc_worker ready frame")
        if self._ready_info is not None:
            return self._ready_info
        if self._process is not None and self._process.poll() is None:
            try:
                self._process.wait(timeout=min(1.0, max(0.05, deadline.remaining_s())))
            except TimeoutError as exc:
                record_degraded("rpc_worker_exit_wait_timeout", f"{exc}")
            except OSError as exc:
                record_degraded("rpc_worker_exit_wait_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=0.5)
        if self._connect_error is not None:
            raise self._connect_error
        raise EOFError("Remote rpc_worker closed before emitting ready frame")

    def send_cancel(self, req_id: int) -> None:
        """Send CTRL_CANCEL on control lane (<2ms delivery)."""
        frame_bytes = encode_json_frame(
            RpcStreamType.CTRL_CANCEL,
            req_id,
            {"req_id": req_id},
            flags=RpcFrameFlags.LANE_CONTROL,
        )
        with self._write_lock:
            if not self._closed:
                try:
                    self._stdin.write(frame_bytes)
                    self._stdin.flush()
                except TimeoutError as exc:
                    record_degraded("rpc_send_cancel_timeout", f"req_id={req_id}: {exc}")
                except OSError as exc:
                    record_degraded("rpc_send_cancel_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")

    def call(
        self,
        op: str,
        params: dict[str, Any] | None = None,
        *,
        lane_control: bool = False,
        deadline: Deadline | None = None,
        cancel_token: CancellationToken | None = None,
        binary_payload: bytes | None = None,
    ) -> RpcResponse:
        """Dispatch one MDRP v2 request and block purely on threading.Event (zero 20Hz polling)."""
        budget = deadline if deadline is not None else Deadline.from_timeout(60.0)
        if cancel_token is not None and cancel_token.is_cancelled:
            raise RemoteError(
                "cancelled",
                f"RPC call '{op}' cancelled before dispatch",
                submission_state=SubmissionState.NOT_SENT,
            )

        with self._state_lock:
            if self._closed:
                raise RemoteError(
                    "connection_closed",
                    "Cannot dispatch request on closed RpcConnection",
                    submission_state=SubmissionState.NOT_SENT,
                )
            req_id = self._next_req_id
            self._next_req_id += 1
            pending = _PendingCall(req_id)
            self._pending[req_id] = pending

        flags = int(RpcFrameFlags.LANE_CONTROL) if lane_control else int(RpcFrameFlags.NONE)
        meta = {"op": op, "params": params or {}}
        if binary_payload is not None:
            wire = encode_binary_split_frame(
                req_id,
                meta,
                binary_payload,
                stream_type=RpcStreamType.RPC_REQ,
                flags=flags,
            )
        else:
            wire = encode_json_frame(RpcStreamType.RPC_REQ, req_id, meta, flags=flags)

        try:
            with self._write_lock:
                self._stdin.write(wire)
                self._stdin.flush()
            pending.dispatched = True
        except TimeoutError:
            with self._state_lock:
                self._pending.pop(req_id, None)
            raise
        except OSError as exc:
            with self._state_lock:
                self._pending.pop(req_id, None)
            raise UncertainSubmissionError(
                "rpc_write_failed",
                f"Failed writing MDRP request frame for op '{op}': {exc}",
                details={"req_id": req_id},
            ) from exc

        # Zero-polling Event wait bounded strictly by Deadline & cascading CancellationToken
        signaled = _wait_event_cancellable(pending.event, budget, cancel_token)
        self.last_used_mono = time.monotonic()

        if cancel_token is not None and cancel_token.is_cancelled and pending.response is None:
            with self._state_lock:
                self._pending.pop(req_id, None)
            self.send_cancel(req_id)
            raise UncertainSubmissionError(
                "rpc_cancelled_in_flight",
                f"RPC call '{op}' cancelled while in flight",
                details={"req_id": req_id, "op": op},
            )

        if not signaled:
            with self._state_lock:
                self._pending.pop(req_id, None)
            self.send_cancel(req_id)
            raise UncertainSubmissionError(
                "rpc_timeout",
                f"RPC call '{op}' timed out after dispatch; remote side effect is uncertain",
                details={"req_id": req_id, "op": op},
            )

        if pending.error is not None:
            raise pending.error
        assert pending.response is not None
        return pending.response

    def call_python(
        self,
        source: str,
        *,
        args: dict[str, Any] | None = None,
        deadline: Deadline | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> RpcResponse:
        """Invoke isolated `op='python'` with per-connection LRU-32 source deduplication."""
        code_key = hashlib.sha256(source.encode("utf-8")).hexdigest()
        with self._state_lock:
            cached = code_key in self._sent_code_keys
            if cached:
                self._sent_code_keys.move_to_end(code_key)

        params: dict[str, Any] = {"code_key": code_key, "args": args or {}}
        if not cached:
            params["source"] = source

        resp = self.call("python", params, deadline=deadline, cancel_token=cancel_token)
        if not resp.ok and resp.error_code == "ERR_UNKNOWN_CODE_KEY" and cached:
            # Remote evicted source before execution -> strictly not_sent -> resend source once
            params["source"] = source
            resp = self.call("python", params, deadline=deadline, cancel_token=cancel_token)

        if resp.ok or resp.error_code != "ERR_UNKNOWN_CODE_KEY":
            with self._state_lock:
                self._sent_code_keys[code_key] = None
                self._sent_code_keys.move_to_end(code_key)
                while len(self._sent_code_keys) > RPC_SOURCE_CACHE_LIMIT:
                    self._sent_code_keys.popitem(last=False)
        return resp

    def close(self) -> None:
        """Terminate owned SSH process tree first (unblocking any full-pipe writer), then close streams."""
        self._fail_all_pending(EOFError("Connection closed"))
        if self._process is not None:
            pid = self._process.pid
            with contextlib.suppress(OSError):
                self._process.terminate_tree(grace_s=0.3)
            with contextlib.suppress(OSError):
                self._process.close()
            if self._guardian is not None:
                self._guardian.unregister_pgid(pid)
        with contextlib.suppress(OSError, ValueError):
            self._stdin.close()
        with contextlib.suppress(OSError, ValueError):
            self._stdout.close()
        if self._stderr is not None:
            with contextlib.suppress(OSError, ValueError):
                self._stderr.close()


# ---------------------------------------------------------------------------
# 32-slot RpcConnectionPool (LRU use_order, hot-path 0 pre-probe, lazy repair)
# ---------------------------------------------------------------------------
ConnectorFn = Callable[[TargetSpec, AuthProfile | None, str, Deadline], RpcConnection]
RepairFn = Callable[[TargetSpec, AuthProfile, Deadline], bool]
ContainerInspectFn = Callable[[TargetSpec], tuple[str, bool]]


def _close_abandoned_connection(future: Future[RpcConnection]) -> None:
    if not future.cancelled() and future.exception() is None:
        future.result().close()


def _pool_closed_error() -> RemoteError:
    return RemoteError(
        "rpc_pool_closed", "RPC pool closed during connection setup",
        submission_state=SubmissionState.NOT_SENT,
    )


class RpcConnectionPool:
    """Shared 32-slot persistent RpcConnection pool with pure pool_key and container pinning."""

    def __init__(
        self,
        *,
        max_slots: int = RPC_POOL_LIMIT,
        idle_ttl_s: float = RPC_POOL_IDLE_TTL_S,
        connector: ConnectorFn | None = None,
        repair_fn: RepairFn | None = None,
        container_inspector: ContainerInspectFn | None = None,
        worker_source_provider: Callable[[], str] | None = None,
    ) -> None:
        self._max_slots = max(1, int(max_slots))
        self._idle_ttl_s = float(idle_ttl_s)
        self._connector = connector
        self._repair_fn = repair_fn
        self._container_inspector = container_inspector
        self._worker_source_provider = worker_source_provider
        self.container_cache = ContainerIdCache(ttl_s=CONTAINER_ID_CACHE_TTL_S)

        self._cond = threading.Condition(threading.Lock())
        self._conns: dict[RpcPoolKey, RpcConnection] = {}
        self._connecting_slots = 0
        self._use_seq = 0
        self._owners: ThreadPoolExecutor | None = None

    def _resolve_auth_and_hash(self, target: TargetSpec) -> tuple[AuthProfile | None, str]:
        profile = load_auth_profile_for_target(target)
        if profile is not None:
            return (profile, profile.identity_sha256)
        if target.identity_file:
            return (None, compute_identity_sha256(target.identity_file))
        return (None, "default")

    def _evict_expired_locked(self, now: float) -> list[RpcConnection]:
        expired_keys = [
            key
            for key, conn in self._conns.items()
            if (not conn.is_alive)
            or (conn.in_flight_count == 0 and (now - conn.last_used_mono) >= self._idle_ttl_s)
        ]
        evicted: list[RpcConnection] = []
        for key in expired_keys:
            conn = self._conns.pop(key, None)
            if conn is not None:
                evicted.append(conn)
        return evicted

    def _evict_one_lru_idle_locked(self) -> RpcConnection | None:
        idle_items = [
            (conn.use_order, key, conn)
            for key, conn in self._conns.items()
            if conn.in_flight_count == 0
        ]
        if not idle_items:
            return None
        idle_items.sort(key=lambda item: item[0])
        _, key, conn = idle_items[0]
        self._conns.pop(key, None)
        return conn

    def _default_container_inspect(
        self,
        target: TargetSpec,
        *,
        deadline: Deadline | None = None,
    ) -> tuple[str, bool]:
        assert target.container_name is not None
        host_target = replace(
            target,
            container_mode=ContainerMode.NONE,
            container_name=None,
            container_id=None,
        )
        cmd = (
            "docker inspect --format '{{.Id}} {{.State.Running}}' -- "
            f"{shlex.quote(target.container_name)}"
        )
        profile, id_hash = self._resolve_auth_and_hash(host_target)
        budget = deadline if deadline is not None else Deadline.from_timeout(15.0)
        repair_fn = self._repair_fn or (
            lambda t, p, d: reinstall_key_with_fallback(t, p, deadline=d)
        )
        for repair_attempt in range(2):
            inspect_timeout = min(15.0, budget.remaining_s())
            if inspect_timeout <= 0:
                raise ContainerPinnedError(
                    "container_inspect_failed",
                    f"Timed out inspecting container {target.container_name!r}",
                    submission_state=SubmissionState.NOT_SENT,
                )
            argv = build_ssh_argv(
                host_target,
                cmd,
                identity_file=profile.identity_file if profile else host_target.identity_file,
                identity_sha256=id_hash,
                disable_mux=True,
                connect_timeout_s=min(10.0, inspect_timeout),
            )
            out = run_owned(
                ProcessSpec(
                    argv=argv,
                    deadline=budget if inspect_timeout < 15.0 else Deadline.from_timeout(inspect_timeout),
                    max_capture_bytes=64 * 1024,
                )
            )
            if out.outcome is OutcomeState.SUCCEEDED:
                break
            stderr_s = out.stderr.decode("utf-8", errors="replace").strip()
            decision = classify_connect_failure(
                exit_code=out.exit_code,
                stdout_bytes=len(out.stdout),
                ready_received=False,
                stderr_text=stderr_s,
                repair_allowed_flag=(
                    repair_allowed() and not out.timed_out and not out.cancelled
                ),
                has_fallback_cred=resolve_fallback_secret(profile) is not None,
                repair_attempt=repair_attempt,
            )
            if decision.should_repair and profile is not None and repair_fn(host_target, profile, budget):
                continue
            raise ContainerPinnedError(
                "container_inspect_failed",
                f"Failed to inspect container {target.container_name!r}: {stderr_s}",
                submission_state=SubmissionState.NOT_SENT,
            )
        parts = out.stdout.decode("utf-8", errors="replace").strip().split()
        if len(parts) < 2:
            raise ContainerPinnedError(
                "container_inspect_malformed",
                f"Malformed docker inspect output for {target.container_name!r}",
                submission_state=SubmissionState.NOT_SENT,
            )
        return (parts[0], parts[1].lower() == "true")

    def _default_connect(
        self,
        target: TargetSpec,
        profile: AuthProfile | None,
        auth_identity_hash: str,
        deadline: Deadline,
    ) -> RpcConnection:
        if self._worker_source_provider is None:
            raise RemoteError(
                "worker_source_unconfigured",
                "No rpc_worker payload source configured on RpcConnectionPool",
                submission_state=SubmissionState.NOT_SENT,
            )
        worker_src = self._worker_source_provider()
        py_bin = target.default_python or "python3"
        remote_cmd, stdin_blob = build_remote_worker_bootstrap(worker_src, python_bin=py_bin)
        if target.container_mode is ContainerMode.DOCKER_EXEC:
            assert target.container_id is not None
            remote_cmd = wrap_docker_exec_cmd(target.container_id, remote_cmd)
        ct = min(10.0, max(1.0, deadline.remaining_s()))
        argv = build_ssh_argv(
            target,
            remote_cmd,
            identity_file=profile.identity_file if profile else target.identity_file,
            identity_sha256=auth_identity_hash,
            disable_mux=True,
            connect_timeout_s=ct,
        )
        proc = spawn_owned(
            SpawnSpec(
                argv=argv,
                stdin_pipe=True,
                stdout_pipe=True,
                stderr_pipe=True,
                start_new_session=True,
                kill_tree=True,
            )
        )
        guardian: MacOSProcessGuardian | None = None
        try:
            if current_platform() is PlatformKind.DARWIN:
                guardian = get_macos_guardian()
                guardian.register_pgid(proc.pid)

            assert proc.stdin is not None and proc.stdout is not None
            return RpcConnection(
                pool_key=target.pool_key(auth_identity_hash),
                stdin=proc.stdin,
                stdout=proc.stdout,
                stderr=proc.stderr,
                process=proc,
                guardian=guardian,
                bootstrap_blob=stdin_blob,
            )
        except BaseException:
            with contextlib.suppress(OSError):
                proc.terminate_tree(grace_s=0.3)
            with contextlib.suppress(OSError):
                proc.close()
            if guardian is not None:
                guardian.unregister_pgid(proc.pid)
            raise

    def _connect_with_lazy_repair(
        self,
        target: TargetSpec,
        profile: AuthProfile | None,
        auth_identity_hash: str,
        deadline: Deadline,
        owners: ThreadPoolExecutor | None,
    ) -> RpcConnection:
        """Hot-path direct connect (0 pre-probe) with 16-state 3-tuple not_sent lazy repair."""
        connector = self._connector or self._default_connect
        repair_fn = self._repair_fn or (
            lambda t, p, d: reinstall_key_with_fallback(t, p, deadline=d)
        )
        repair_attempt = 0

        while True:
            if owners is None:
                conn = connector(target, profile, auth_identity_hash, deadline)
            else:
                # Linux PR_SET_PDEATHSIG follows the spawning *thread*. A short-lived
                # MCP caller must not own an SSH child reused by other callers.
                with self._cond:
                    if owners is not self._owners:
                        raise _pool_closed_error()
                    future = owners.submit(
                        copy_context().run, connector, target, profile, auth_identity_hash, deadline,
                    )
                try:
                    conn = future.result(timeout=deadline.remaining_s())
                except CancelledError as exc:
                    if future.cancelled():
                        raise _pool_closed_error() from exc
                    raise
                except BaseException:
                    if not future.cancel():
                        future.add_done_callback(_close_abandoned_connection)
                    raise
                with self._cond:
                    retired = owners is not self._owners
                if retired:
                    conn.close()
                    raise _pool_closed_error()
            try:
                conn.wait_ready(deadline)
                return conn
            except Exception as exc:
                exit_code = conn.exit_code()
                stdout_bytes = conn.stdout_bytes_seen
                ready_received = conn.ready_received
                stderr_text = conn.stderr_text()
                conn.close()
                with self._cond:
                    if owners is not self._owners:
                        raise _pool_closed_error() from exc

                # Container vanished before ready -> evict cache & raise ContainerPinnedError (0 silent retry!)
                if target.container_mode is ContainerMode.DOCKER_EXEC and is_container_vanished_error(
                    stderr_text or str(exc)
                ):
                    self.container_cache.evict(target, auth_identity_hash)
                    raise ContainerPinnedError(
                        "container_pinned_mismatch",
                        f"Pinned container {target.container_id} vanished before ready; silent retry forbidden",
                        submission_state=(
                            SubmissionState.NOT_SENT
                            if (not ready_received and stdout_bytes == 0)
                            else SubmissionState.UNCERTAIN
                        ),
                        details={
                            "container_name": target.container_name,
                            "container_id": target.container_id,
                        },
                    ) from exc

                has_fallback = resolve_fallback_secret(profile) is not None
                decision = classify_connect_failure(
                    exit_code=exit_code,
                    stdout_bytes=stdout_bytes,
                    ready_received=ready_received,
                    stderr_text=stderr_text,
                    repair_allowed_flag=repair_allowed(),
                    has_fallback_cred=has_fallback,
                    repair_attempt=repair_attempt,
                )

                if decision.should_repair and profile is not None:
                    repair_attempt += 1
                    repaired = repair_fn(target, profile, deadline)
                    if repaired:
                        continue
                    raise AuthError(
                        "lazy_repair_failed",
                        "Automatic key repair did not restore SSH authentication",
                        submission_state=SubmissionState.NOT_SENT,
                        details=safe_auth_error_details(
                            auth_id=profile.auth_id,
                            host=target.host,
                            port=target.port,
                            user=target.user,
                            stage="lazy_repair",
                            reason_code="lazy_repair_failed",
                        ),
                    ) from exc

                if decision.is_auth_failure:
                    auth_id = (
                        profile.auth_id
                        if profile is not None
                        else compute_auth_id(target.host, target.port, target.user)
                    )
                    raise AuthError(
                        "pubkey_auth_failed",
                        "SSH public-key authentication failed (not_sent)",
                        submission_state=SubmissionState.NOT_SENT,
                        details=safe_auth_error_details(
                            auth_id=auth_id,
                            host=target.host,
                            port=target.port,
                            user=target.user,
                            stage="connect",
                            reason_code=decision.reason,
                        ),
                    ) from exc

                if isinstance(exc, RpcProtocolError):
                    raise
                if decision.error_code is not None:
                    raise RemoteError(
                        decision.error_code,
                        f"SSH worker connection failed before execution ({decision.reason}): {exc}",
                        submission_state=SubmissionState.NOT_SENT,
                        details={"exit_code": exit_code, "reason": decision.reason},
                    ) from exc
                raise UncertainSubmissionError(
                    "ssh_connect_uncertain",
                    f"SSH worker connect failed without not_sent proof ({decision.reason}): {exc}",
                    details={"exit_code": exit_code, "reason": decision.reason},
                ) from exc

    def _resolve_connection_target(
        self, target: TargetSpec, budget: Deadline,
    ) -> tuple[TargetSpec, AuthProfile | None, str]:
        if target.source != "ssh_config":
            target = with_ssh_route(target, deadline=budget)
        profile, auth_identity_hash = self._resolve_auth_and_hash(target)

        effective_target = target
        if target.container_mode is ContainerMode.DOCKER_EXEC:
            inspector = (
                self._container_inspector
                if self._container_inspector is not None
                else (lambda t: self._default_container_inspect(t, deadline=budget))
            )
            cid = self.container_cache.resolve_pinned_id(target, auth_identity_hash, inspector)
            effective_target = replace(target, container_id=cid)
        return effective_target, profile, auth_identity_hash

    def pin_stream_target(self, target: TargetSpec, *, deadline: Deadline) -> TargetSpec:
        """Use the same immutable container ID for the manifest, RPC reads and streaming transport."""
        if target.container_mode is not ContainerMode.DOCKER_EXEC or target.container_id is not None:
            return target
        effective, _, _ = self._resolve_connection_target(target, deadline)
        return effective

    def acquire(
        self,
        target: TargetSpec,
        *,
        deadline: Deadline | None = None,
    ) -> RpcConnection:
        """Acquire or open a pooled RpcConnection using pure pool_key (excluding repair_allowed)."""
        budget = deadline if deadline is not None else Deadline.from_timeout(30.0)
        effective_target, profile, auth_identity_hash = self._resolve_connection_target(target, budget)
        key = effective_target.pool_key(auth_identity_hash)
        to_close: list[RpcConnection] = []
        chosen_existing: RpcConnection | None = None
        reserved = False

        with self._cond:
            while True:
                now = time.monotonic()
                to_close.extend(self._evict_expired_locked(now))
                existing = self._conns.get(key)
                if existing is not None and existing.is_alive:
                    self._use_seq += 1
                    existing.use_order = self._use_seq
                    existing.last_used_mono = now
                    chosen_existing = existing
                    break
                if existing is not None:
                    self._conns.pop(key, None)
                    to_close.append(existing)

                if len(self._conns) + self._connecting_slots < self._max_slots:
                    reserved = True
                    break
                lru_evicted = self._evict_one_lru_idle_locked()
                if lru_evicted is not None:
                    to_close.append(lru_evicted)
                    reserved = True
                    break

                rem = budget.remaining_s()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=rem)
            if reserved:
                if sys.platform == "linux" and self._owners is None:
                    self._owners = ThreadPoolExecutor(max_workers=self._max_slots, thread_name_prefix="mindie-rpc-owner")
                self._connecting_slots += 1
            owners = self._owners

        try:
            for stale in to_close:
                stale.close()

            if chosen_existing is not None:
                return chosen_existing
            if not reserved or budget.remaining_s() <= 0.0:
                raise RemoteError(
                    "rpc_pool_exhausted",
                    f"All {self._max_slots} RpcConnection pool slots are busy",
                    submission_state=SubmissionState.NOT_SENT,
                )

            # Connect outside pool lock so parallel hosts don't serialize on handshakes
            conn = self._connect_with_lazy_repair(effective_target, profile, auth_identity_hash, budget, owners)
        except BaseException:
            with self._cond:
                if reserved and owners is self._owners:
                    self._connecting_slots -= 1
                    self._cond.notify_all()
            raise
        discard_conn: RpcConnection | None = None
        result_conn: RpcConnection | None
        with self._cond:
            if owners is self._owners:
                self._connecting_slots -= 1
            self._use_seq += 1
            conn.use_order = self._use_seq
            conn.last_used_mono = time.monotonic()
            old = self._conns.get(key)
            if owners is not self._owners:
                discard_conn = conn
                result_conn = None
            elif old is not None and old.is_alive:
                discard_conn = conn
                old.use_order = self._use_seq
                old.last_used_mono = time.monotonic()
                result_conn = old
            else:
                self._conns[key] = conn
                result_conn = conn
            self._cond.notify_all()
        if discard_conn is not None:
            discard_conn.close()
        if result_conn is None:
            raise _pool_closed_error()
        return result_conn

    def evict_target(self, target: TargetSpec, auth_identity_hash: str | None = None) -> None:
        """Evict pooled connection and container cache entry for target (closing outside lock)."""
        if target.source != "ssh_config":
            target = with_ssh_route(target)
        if auth_identity_hash is None:
            _, auth_identity_hash = self._resolve_auth_and_hash(target)
        self.container_cache.evict(target, auth_identity_hash)
        key = target.pool_key(auth_identity_hash)
        with self._cond:
            conn = self._conns.pop(key, None)
            self._cond.notify_all()
        if conn is not None:
            conn.close()

    def call_builtin(
        self,
        target: TargetSpec,
        op: str,
        params: dict[str, Any] | None = None,
        *,
        lane_control: bool = False,
        deadline: Deadline | None = None,
        cancel_token: CancellationToken | None = None,
        binary_payload: bytes | None = None,
    ) -> RpcResponse:
        """Acquire connection and invoke a built-in rpc_worker op; evict on pinned container loss."""
        budget = deadline if deadline is not None else Deadline.from_timeout(60.0)
        conn = self.acquire(target, deadline=budget)
        try:
            resp = conn.call(
                op,
                params,
                lane_control=lane_control,
                deadline=budget,
                cancel_token=cancel_token,
                binary_payload=binary_payload,
            )
            if (
                not resp.ok
                and target.container_mode is ContainerMode.DOCKER_EXEC
                and is_container_vanished_error(resp.error_message or "")
            ):
                self.evict_target(replace(target, container_id=conn.pool_key[4]))
                raise ContainerPinnedError(
                    "container_pinned_mismatch",
                    f"Pinned container {conn.pool_key[4]} vanished during op '{op}'; silent retry forbidden",
                    submission_state=SubmissionState.UNCERTAIN,
                    details={"container_id": conn.pool_key[4], "op": op},
                )
            return resp
        except UncertainSubmissionError:
            if not conn.is_alive:
                with self._cond:
                    if self._conns.get(conn.pool_key) is conn:
                        self._conns.pop(conn.pool_key, None)
                    self._cond.notify_all()
                if target.container_mode is ContainerMode.DOCKER_EXEC and is_container_vanished_error(
                    conn.stderr_text()
                ):
                    self.container_cache.evict(target, conn.pool_key[3])
                    raise ContainerPinnedError(
                        "container_pinned_mismatch",
                        f"Pinned container {conn.pool_key[4]} vanished; silent retry forbidden",
                        submission_state=SubmissionState.UNCERTAIN,
                        details={"container_id": conn.pool_key[4], "op": op},
                    ) from None
            raise

        finally:
            if not conn.is_alive:
                with self._cond:
                    if self._conns.get(conn.pool_key) is conn:
                        self._conns.pop(conn.pool_key, None)
                    self._cond.notify_all()
            elif conn.in_flight_count == 0:
                with self._cond:
                    self._cond.notify_all()

    def call_python(
        self,
        target: TargetSpec,
        source: str,
        *,
        args: dict[str, Any] | None = None,
        deadline: Deadline | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> RpcResponse:
        """Acquire connection and execute isolated external Python script with LRU-32 cache."""
        budget = deadline if deadline is not None else Deadline.from_timeout(60.0)
        conn = self.acquire(target, deadline=budget)
        try:
            return conn.call_python(source, args=args, deadline=budget, cancel_token=cancel_token)
        finally:
            if not conn.is_alive or conn.in_flight_count == 0:
                with self._cond:
                    if not conn.is_alive and self._conns.get(conn.pool_key) is conn:
                        self._conns.pop(conn.pool_key, None)
                    self._cond.notify_all()

    def pool_size(self) -> int:
        with self._cond:
            return len(self._conns)

    def close_all(self) -> None:
        with self._cond:
            conns = list(self._conns.values())
            self._conns.clear()
            owners, self._owners = self._owners, None
            if owners is not None:
                self._connecting_slots = 0
            self._cond.notify_all()
        try:
            for conn in conns:
                conn.close()
        finally:
            if owners is not None:
                owners.shutdown(wait=False, cancel_futures=True)


def get_rpc_pool() -> RpcConnectionPool:
    """Return process-wide shared 32-slot RpcConnectionPool singleton."""
    global _GLOBAL_POOL
    with _GLOBAL_POOL_LOCK:
        if _GLOBAL_POOL is None:
            _GLOBAL_POOL = RpcConnectionPool()
            atexit.register(_GLOBAL_POOL.close_all)
        return _GLOBAL_POOL


# ---------------------------------------------------------------------------
# Triple-no-mux streaming channel (run_stream) & two-stage diagnose_connection
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class StreamOutcome:
    """Bounded result of a triple-no-mux streaming remote command."""

    outcome: OutcomeState
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    stdout_truncated: bool
    stderr_truncated: bool
    timed_out: bool
    cancelled: bool
    elapsed_ms: float
    sentinel_recovered: bool = False


def run_stream(
    target: TargetSpec,
    command: str,
    *,
    deadline: Deadline,
    on_line: Callable[[str], None] | None = None,
    merge_stderr: bool = True,
    max_capture_bytes: int = MAX_RUN_CAPTURE_BYTES,
    cancel_token: CancellationToken | None = None,
    ssh_bin: str | None = None,
) -> StreamOutcome:
    """Execute a long streaming remote command over a dedicated triple-no-mux SSH channel."""
    started = time.monotonic()
    profile = load_auth_profile_for_target(target)
    id_file = profile.identity_file if profile else target.identity_file
    id_hash = profile.identity_sha256 if profile else "default"

    remote_cmd = command
    if target.container_mode is ContainerMode.DOCKER_EXEC:
        if not target.container_id:
            raise ContainerPinnedError(
                "unpinned_container_stream",
                "run_stream on DOCKER_EXEC target requires resolved 64-hex container_id",
                submission_state=SubmissionState.NOT_SENT,
            )
        remote_cmd = wrap_docker_exec_cmd(target.container_id, command)

    argv = build_ssh_argv(
        target,
        remote_cmd,
        ssh_bin=ssh_bin,
        identity_file=id_file,
        identity_sha256=id_hash,
        disable_mux=True,
    )
    proc = spawn_owned(
        SpawnSpec(
            argv=argv,
            stdin_pipe=False,
            stdout_pipe=True,
            stderr_pipe=True,
            start_new_session=True,
            kill_tree=True,
        )
    )
    guardian: MacOSProcessGuardian | None = None
    if current_platform() is PlatformKind.DARWIN:
        guardian = get_macos_guardian()
        guardian.register_pgid(proc.pid)

    out_capture = BoundedPipeCapture()
    err_capture = BoundedPipeCapture()
    sentinel_seen = False
    done_event = threading.Event()

    def _drain(stream: BinaryIO | None, is_stdout: bool) -> None:
        nonlocal sentinel_seen
        capture = out_capture if is_stdout else err_capture
        line_buf = bytearray()
        callback = on_line if is_stdout or merge_stderr else None

        def emit_line(raw: bytes) -> None:
            nonlocal sentinel_seen
            assert callback is not None
            line = raw.decode("utf-8", errors="replace")
            if line.startswith(("__MINDIE_JSON__=", "__MINDIE_PROGRESS__=")):
                sentinel_seen = True
            callback(line)

        def consume(chunk: bytes) -> None:
            line_buf.extend(chunk)
            while (nl := line_buf.find(b"\n")) >= 0:
                emit_line(bytes(line_buf[:nl]))
                del line_buf[: nl + 1]

        try:
            capture.drain_stream(stream, max_capture_bytes, consume_chunk=consume if callback is not None else None)
            if line_buf:
                emit_line(bytes(line_buf))
        except TimeoutError as exc:
            record_degraded("ssh_stream_drain_timeout", f"{exc}")
        except OSError as exc:
            record_degraded("ssh_stream_drain_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            return

    def _waiter() -> None:
        try:
            proc.wait()
        except TimeoutError as exc:
            record_degraded("ssh_stream_wait_timeout", f"{exc}")
        except OSError as exc:
            record_degraded("ssh_stream_wait_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        done_event.set()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, True), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, False), daemon=True)
    t_wait = threading.Thread(target=_waiter, daemon=True)
    t_out.start()
    t_err.start()
    t_wait.start()

    timed_out = False
    cancelled = False
    try:
        if cancel_token is not None and cancel_token.is_cancelled:
            cancelled = True
        else:
            finished = _wait_event_cancellable(done_event, deadline, cancel_token)
            if cancel_token is not None and cancel_token.is_cancelled and proc.poll() is None:
                cancelled = True
            elif not finished:
                timed_out = True
        if timed_out or cancelled:
            proc.terminate_tree(grace_s=min(1.0, deadline.cleanup_grace_s))
    finally:
        t_wait.join(timeout=2.0)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        rc = proc.poll()
        proc.close()
        if guardian is not None:
            guardian.unregister_pgid(proc.pid)

    stdout, out_trunc = finalize_pipe_capture(out_capture, t_out)
    stderr, err_trunc = finalize_pipe_capture(err_capture, t_err)
    elapsed_ms = (time.monotonic() - started) * 1000.0
    succeeded = (not timed_out and not cancelled and rc == 0) or (timed_out and sentinel_seen)
    return StreamOutcome(
        outcome=OutcomeState.SUCCEEDED if succeeded else OutcomeState.FAILED,
        exit_code=rc,
        stdout=stdout,
        stderr=stderr,
        stdout_truncated=out_trunc,
        stderr_truncated=err_trunc,
        timed_out=timed_out,
        cancelled=cancelled,
        elapsed_ms=elapsed_ms,
        sentinel_recovered=bool(timed_out and sentinel_seen),
    )


_PROBE_RE = re.compile(r"__MINDIE_PROBE_OK__\s+(\d+)")


def _analyze_ssh_verbose(stderr_text: str) -> tuple[bool, bool, tuple[str, ...]]:
    lowered = stderr_text.lower()
    tcp_connected = ("connection established" in lowered) or ("remote protocol version" in lowered)
    authenticated = (
        "authentication succeeded" in lowered
        or "authenticated to" in lowered
        or "sending command:" in lowered
    )
    lines = [redact_local(ln)[0].redacted_text for ln in stderr_text.splitlines()[-20:]]
    return (tcp_connected, authenticated, tuple(lines))


def _diagnose_preconnect_cause(outcome: ProcessOutcome, stderr: str) -> SshPreconnectCause | None:
    return classify_connect_failure(
        exit_code=outcome.exit_code, stdout_bytes=len(outcome.stdout), ready_received=False,
        stderr_text=stderr, repair_allowed_flag=False, has_fallback_cred=False,
    ).error_code


def diagnose_connection(
    target: TargetSpec,
    *,
    timeout_s: float = 15.0,
    ssh_runner: SshRunner = run_owned,
    ssh_bin: str | None = None,
) -> SshDiagnoseReport:
    """Two-stage read-only SSH connection latency & fault breakdown (zero business replay)."""
    t_total = time.monotonic()
    outer = Deadline.from_timeout(max(1.0, timeout_s), cleanup_grace_s=0.0)
    profile = load_auth_profile_for_target(target)
    id_file = profile.identity_file if profile else target.identity_file
    id_hash = profile.identity_sha256 if profile else "default"
    plat = current_platform()
    target_key = endpoint_key_for_target(target)

    # Stage 1 (55% budget): mux on POSIX, direct on Win32
    stage1_budget_s = min(outer.remaining_s(), max(0.5, timeout_s * 0.55))
    stage1_deadline = outer.sub_deadline(stage1_budget_s, cleanup_grace_s=0.0)
    use_mux_s1 = plat is not PlatformKind.WIN32
    argv_s1 = build_ssh_argv(
        target,
        CONNECTION_PROBE_SCRIPT,
        ssh_bin=ssh_bin,
        identity_file=id_file,
        identity_sha256=id_hash,
        use_mux=use_mux_s1,
        disable_mux=not use_mux_s1,
        connect_timeout_s=max(1.0, stage1_deadline.remaining_s()),
        verbose=True,
    )
    out1 = ssh_runner(
        ProcessSpec(
            argv=argv_s1,
            deadline=stage1_deadline,
            max_capture_bytes=256 * 1024,
        )
    )
    stdout1 = out1.stdout.decode("utf-8", errors="replace")
    stderr1 = out1.stderr.decode("utf-8", errors="replace")
    stage1_ok = out1.outcome is OutcomeState.SUCCEEDED and _PROBE_RE.search(stdout1) is not None
    tcp1, auth1, tail1 = _analyze_ssh_verbose(stderr1)

    if stage1_ok:
        total_ms = (time.monotonic() - t_total) * 1000.0
        return SshDiagnoseReport(
            target_key=target_key,
            stage1_mux_ok=True,
            stage2_direct_ok=None,
            tcp_connected=True,
            authenticated=True,
            total_ms=round(total_ms, 2),
            unattributed_ssh_ms=round(total_ms, 2),
            redacted_verbose_tail=tail1,
            diagnosis="stage1_ok",
            recommended_action=None,
        )

    # Stage 2 (strictly triple-no-mux direct, bounded by remaining outer Deadline)
    rem_s = max(0.5, outer.remaining_s())
    stage2_budget_s = min(rem_s, max(timeout_s * 0.40, 2.0)) if timeout_s >= 4.0 else rem_s
    stage2_deadline = outer.sub_deadline(stage2_budget_s, cleanup_grace_s=0.0)
    argv_s2 = build_ssh_argv(
        target,
        CONNECTION_PROBE_SCRIPT,
        ssh_bin=ssh_bin,
        identity_file=id_file,
        identity_sha256=id_hash,
        use_mux=False,
        disable_mux=True,
        connect_timeout_s=max(1.0, stage2_deadline.remaining_s()),
        verbose=True,
    )
    out2 = ssh_runner(
        ProcessSpec(
            argv=argv_s2,
            deadline=stage2_deadline,
            max_capture_bytes=256 * 1024,
        )
    )
    stdout2 = out2.stdout.decode("utf-8", errors="replace")
    stderr2 = out2.stderr.decode("utf-8", errors="replace")
    stage2_ok = out2.outcome is OutcomeState.SUCCEEDED and _PROBE_RE.search(stdout2) is not None
    tcp2, auth2, tail2 = _analyze_ssh_verbose(stderr2)
    total_ms = (time.monotonic() - t_total) * 1000.0

    cause = _diagnose_preconnect_cause(out2, stderr2)
    if cause is None and not tcp2:
        cause = _diagnose_preconnect_cause(out1, stderr1)
    if stage2_ok:
        diagnosis = "mux_stale_or_blocked_direct_ok"
        action = "Clean stale ~/.ssh/remote-dev-mux sockets or use direct triple-no-mux channel"
    elif cause == "ssh_name_resolution_failed":
        diagnosis = cause
        action = "Verify name resolution for the SSH destination and jump hosts"
    elif cause is not None:
        diagnosis = cause
        action = "Verify the SSH route and host key"
    elif not tcp2:
        diagnosis = "tcp_unreachable"
        action = "Verify the SSH route"
    elif not auth2:
        diagnosis = "ssh_auth_failed"
        action = f"Run `mindie-agent remote auth setup {target.user}@{target.host}:{target.port} --prompt`"
    else:
        diagnosis = "remote_shell_or_exec_failed"
        action = "Inspect remote login shell startup scripts (.bashrc/.profile) for errors"

    return SshDiagnoseReport(
        target_key=target_key,
        stage1_mux_ok=False,
        stage2_direct_ok=stage2_ok,
        tcp_connected=tcp2 or tcp1,
        authenticated=auth2 or auth1,
        total_ms=round(total_ms, 2),
        unattributed_ssh_ms=round(total_ms, 2),
        redacted_verbose_tail=() if diagnosis == "ssh_name_resolution_failed" else (tail2 or tail1),
        diagnosis=diagnosis,
        recommended_action=action,
    )
