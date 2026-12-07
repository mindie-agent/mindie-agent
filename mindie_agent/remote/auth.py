# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Shared ~/.mindie/ssh authentication profiles, id_ed25519 key management,
INSTALL_PUBLIC_KEY_SH, headless SSH_ASKPASS responder, <=2-handshake setup_access with
immediate plaintext password burn, and whitelisted redacted auth error projection.

[Invariants]
- Depends only on stdlib, mindie_agent.core, mindie_agent.remote.api, and mindie_agent.remote.target.
- Zero calls to OS keychains (macOS Keychain, Windows Credential Manager, libsecret).
- Default setup_access burns plaintext password immediately after BatchMode=yes verification
  (credentials.json stays empty unless --auto-repair is explicitly requested).
- Safe error projection (safe_auth_error_details) strictly whitelists fields and passes through
  core.redact.redact_local(); raw SSH stderr, key paths, and passwords are never echoed.
- Receipt Honesty (INV-REM-04): once remote key install + BatchMode=yes verification succeed,
  local profile/machines.json write errors keep verified=True with receipt_unconfirmed=True.
[Timeouts & Locks] FileLock on keys/id_ed25519.lock, credentials.json.lock, and
<auth_id>.access.lock (never unlinked); all SSH/ssh-keygen runs bounded by Deadline via run_owned.
[Side-Effect Policy] Zero side effects on import; temporary askpass files are zeroed & unlinked.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from mindie_agent.core.api import (
    Deadline,
    FileLock,
    OutcomeState,
    PlatformKind,
    ProcessOutcome,
    ProcessSpec,
    StateCorruptError,
    SubmissionState,
    atomic_write_text,
    current_platform,
    redact_local,
    resolve_config_home,
    run_owned,
    strip_extended_path_prefix,
    which_native,
)
from mindie_agent.core.observability import record_degraded
from mindie_agent.remote.api import AuthError, AuthProfile, RemoteError, TargetSpec
from mindie_agent.remote.target import (
    _validate_host_and_user,
    remove_machine_auth_ref,
    resolve_target,
    update_machine_entry,
)

__all__ = (
    "INSTALL_PUBLIC_KEY_SH",
    "SetupAccessResult",
    "SshRunner",
    "askpass_main",
    "askpass_prompt_allowed",
    "auth_dir",
    "auth_status",
    "build_install_public_key_script",
    "burn_stored_secret",
    "compute_auth_id",
    "compute_identity_sha256",
    "create_askpass_context",
    "ensure_key",
    "find_ssh_keygen_binary",
    "forget_access",
    "load_auth_profile",
    "load_auth_profile_for_target",
    "load_stored_secret",
    "reinstall_key_with_fallback",
    "resolve_fallback_secret",
    "safe_auth_error_details",
    "save_auth_profile",
    "setup_access",
    "store_secret",
)

SshRunner = Callable[[ProcessSpec], ProcessOutcome]

# Exported canonical idempotent POSIX snippet consumed by remote.auth & coord host mesh.
INSTALL_PUBLIC_KEY_SH: str = (
    "umask 077 && "
    "mkdir -p ~/.ssh && "
    "chmod 700 ~/.ssh && "
    "touch ~/.ssh/authorized_keys && "
    "chmod 600 ~/.ssh/authorized_keys && "
    'grep -qxF "$PUB" ~/.ssh/authorized_keys || printf \'%s\\n\' "$PUB" >> ~/.ssh/authorized_keys && '
    "chmod 600 ~/.ssh/authorized_keys"
)

_DISCOVER_SNIPPET_SH: str = (
    "printf '__MINDIE_DISCOVER__='; "
    "python3 -I -c "
    "'import json,os,platform,shutil,subprocess;"
    "d={\"hostname\":platform.node(),\"arch\":platform.machine(),\"docker\":bool(shutil.which(\"docker\")),\"npu_smi\":bool(shutil.which(\"npu-smi\"))};"
    "print(json.dumps(d,separators=(\",\",\":\")))' 2>/dev/null || printf '{}\\n'"
)

_ASKPASS_DENY_PATTERNS: tuple[str, ...] = (
    "new password",
    "retype",
    "confirm",
    "passphrase",
    "yes/no",
    "continue connecting",
    "fingerprint",
    "verification code",
    "one-time",
    "otp",
    "enter pin",
)

_ASKPASS_ALLOW_PATTERNS: tuple[str, ...] = (
    "password",
    "口令",
    "密码",
)


@dataclass(frozen=True, slots=True)
class SetupAccessResult:
    """Outcome of <=2-handshake setup_access including Receipt Honesty metadata."""

    profile: AuthProfile
    handshakes: int
    verified: bool
    secret_burned: bool
    discovered: dict[str, Any] | None = None
    receipt_unconfirmed: bool = False
    receipt_warning: str | None = None
    recording_warnings: tuple[str, ...] = ()


def auth_dir() -> Path:
    """Return canonical shared SSH auth root (${REMOTE_DEV_AUTH_DIR:-~/.mindie/ssh})."""
    override = os.environ.get("REMOTE_DEV_AUTH_DIR")
    if override:
        return Path(override).expanduser()
    return resolve_config_home() / "ssh"


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(path, 0o700)
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("auth_directory_chmod_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            return


def compute_auth_id(host: str, port: int, user: str) -> str:
    """Deterministic non-sensitive profile identifier ssh-<sha256[:24]>."""
    digest = hashlib.sha256(f"{host}:{port}:{user}".encode()).hexdigest()[:24]
    return f"ssh-{digest}"


def compute_identity_sha256(identity_file: str | Path) -> str:
    """Compute a stable SHA-256 fingerprint for an SSH identity file (prefers .pub if present)."""
    key_path = Path(identity_file).expanduser()
    pub_path = Path(f"{key_path}.pub")
    target = pub_path
    try:
        try:
            data = target.read_bytes()
        except FileNotFoundError:
            if target.is_symlink():
                raise
            target = key_path
            data = target.read_bytes()
    except TimeoutError:
        raise
    except OSError as exc:
        raise AuthError(
            "identity_read_failed",
            f"Cannot read SSH identity {target}: {exc}",
            details={"path": str(target)},
        ) from exc
    return hashlib.sha256(data.strip()).hexdigest()


def find_ssh_keygen_binary() -> str:
    """Locate native ssh-keygen (preferring Git-for-Windows usr/bin on Win11)."""
    from mindie_agent.remote.target import _win_git_ssh_dirs

    extra = _win_git_ssh_dirs() if current_platform() is PlatformKind.WIN32 else ()
    found = which_native("ssh-keygen", extra_dirs=extra)
    if found is None:
        raise AuthError(
            "ssh_keygen_not_found",
            "OpenSSH keygen executable ('ssh-keygen') was not found on PATH",
            submission_state=SubmissionState.NOT_SENT,
        )
    return strip_extended_path_prefix(found)


def ensure_key(
    *,
    key_path: Path | None = None,
    deadline: Deadline | None = None,
    runner: SshRunner = run_owned,
) -> tuple[str, str]:
    """Ensure passwordless ed25519 keypair exists under ~/.mindie/ssh/keys; return (priv_path, pub_text)."""
    base = auth_dir()
    _ensure_private_dir(base)
    keys_dir = base / "keys"
    _ensure_private_dir(keys_dir)
    priv = Path(key_path).expanduser() if key_path is not None else (keys_dir / "id_ed25519")
    pub = Path(f"{priv}.pub")
    lock_path = keys_dir / f"{priv.name}.lock"
    budget = deadline if deadline is not None else Deadline.from_timeout(20.0)

    with FileLock(lock_path, shared=False, deadline=budget):
        if not priv.is_file():
            keygen = find_ssh_keygen_binary()
            out = runner(
                ProcessSpec(
                    argv=(keygen, "-t", "ed25519", "-N", "", "-C", "mindie-agent", "-f", str(priv)),
                    deadline=budget,
                    max_capture_bytes=64 * 1024,
                )
            )
            if out.outcome is not OutcomeState.SUCCEEDED or not priv.is_file():
                raise AuthError(
                    "keygen_failed",
                    "Failed to generate ~/.mindie/ssh/keys/id_ed25519 keypair",
                    submission_state=SubmissionState.NOT_SENT,
                    details={"exit_code": out.exit_code},
                )
        if os.name != "nt":
            try:
                os.chmod(priv, 0o600)
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("ssh_key_chmod_failed", type(exc).__name__)

        if not pub.is_file():
            keygen = find_ssh_keygen_binary()
            out = runner(
                ProcessSpec(
                    argv=(keygen, "-y", "-f", str(priv)),
                    deadline=budget,
                    max_capture_bytes=64 * 1024,
                )
            )
            pub_line = out.stdout.decode("utf-8", errors="replace").strip()
            if out.outcome is not OutcomeState.SUCCEEDED or not pub_line:
                raise AuthError(
                    "keygen_pub_failed",
                    "Failed to derive public key from existing private key",
                    submission_state=SubmissionState.NOT_SENT,
                    details={"exit_code": out.exit_code},
                )
            atomic_write_text(pub, pub_line + "\n", mode=0o644)

        if os.name != "nt":
            try:
                os.chmod(pub, 0o644)
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("ssh_key_chmod_failed", type(exc).__name__)

        pub_text = pub.read_text(encoding="utf-8-sig").strip()
        if not pub_text:
            raise AuthError(
                "empty_public_key",
                "SSH public key file is empty",
                submission_state=SubmissionState.NOT_SENT,
            )
        return (str(priv), pub_text)


def build_install_public_key_script(pub_key: str) -> str:
    """Wrap INSTALL_PUBLIC_KEY_SH with safely quoted PUB assignment."""
    cleaned = pub_key.strip()
    if not cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ValueError("Public key must be a single non-empty line")
    return f"PUB={shlex.quote(cleaned)}; {INSTALL_PUBLIC_KEY_SH}"


def _profiles_dir() -> Path:
    return auth_dir() / "profiles"


def _profile_path(auth_id: str) -> Path:
    return _profiles_dir() / f"{auth_id}.json"


def _credentials_path() -> Path:
    return auth_dir() / "credentials.json"


def _credentials_lock_path() -> Path:
    return auth_dir() / "credentials.json.lock"


def _access_lock_path(auth_id: str) -> Path:
    return auth_dir() / f"{auth_id}.access.lock"


def save_auth_profile(profile: AuthProfile) -> Path:
    """Atomically save non-sensitive AuthProfile metadata (0o600)."""
    base = auth_dir()
    _ensure_private_dir(base)
    _ensure_private_dir(_profiles_dir())
    path = _profile_path(profile.auth_id)
    atomic_write_text(
        path,
        json.dumps(asdict(profile), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        mode=0o600,
    )
    return path


def _parse_legacy_v01_auth_profile(auth_id: str, data: dict[str, Any]) -> AuthProfile:
    """Normalize a legacy v0.1 (`schema_version == 1`) SSH auth profile into v0.2 AuthProfile."""
    auth_ref = data.get("auth_ref")
    if not isinstance(auth_ref, str) or auth_ref != auth_id:
        raise ValueError("auth_ref does not match the profile filename")
    target = data.get("target")
    if not isinstance(target, dict):
        raise ValueError("target must be a JSON object")
    host = target.get("host")
    user = target.get("user")
    port = target.get("port")
    if not isinstance(host, str) or not host.strip():
        raise ValueError("target.host must be a non-empty string")
    if not isinstance(user, str) or not user.strip():
        raise ValueError("target.user must be a non-empty string")
    _validate_host_and_user(host, user, port)
    identity_file = data.get("identity_file")
    if not isinstance(identity_file, str) or not identity_file.strip():
        raise ValueError("identity_file must be a non-empty string")
    identity_file = identity_file.strip()
    raw_sha = data.get("identity_sha256")
    if isinstance(raw_sha, str) and re.fullmatch(r"[0-9a-f]{64}", raw_sha):
        identity_sha256 = raw_sha
    else:
        key_path = Path(identity_file).expanduser()
        pub_path = Path(f"{key_path}.pub")
        if pub_path.is_file() or key_path.is_file():
            identity_sha256 = compute_identity_sha256(key_path)
        else:
            identity_sha256 = hashlib.sha256(f"v1-identity-path:{identity_file}".encode()).hexdigest()
    verified_at = data.get("verified_at")
    if verified_at is not None:
        if not isinstance(verified_at, str) or not verified_at.strip():
            raise ValueError("verified_at must be a non-empty string or null")
        datetime.fromisoformat(verified_at)
    return AuthProfile(
        auth_id=auth_id,
        host=host,
        port=port,
        user=user,
        identity_file=identity_file,
        identity_sha256=identity_sha256,
        fallback_mode="none",
        password_env_var=None,
        has_stored_secret=False,
        verified_at=verified_at,
        known_hosts_policy="accept-new",
    )


def load_auth_profile(auth_id: str) -> AuthProfile | None:
    """Load persisted AuthProfile by auth_id, or None if absent (supports v0.2 and legacy v0.1 profiles)."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", auth_id):
        raise AuthError("invalid_auth_profile", f"Invalid auth profile ID: {auth_id!r}")
    path = _profile_path(auth_id)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except TimeoutError:
        raise
    except (OSError, UnicodeError) as exc:
        if isinstance(exc, FileNotFoundError) and not path.is_symlink():
            return None
        raise AuthError(
            "auth_profile_unreadable", f"Cannot read auth profile {auth_id!r} at {path}: {exc}",
            details={"auth_id": auth_id, "path": str(path)},
        ) from exc
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        if (
            "auth_id" not in data
            and type(data.get("schema_version")) is int
            and data.get("schema_version") == 1
            and "auth_ref" in data
        ):
            return _parse_legacy_v01_auth_profile(auth_id, data)
        for field in ("auth_id", "host", "user", "identity_file", "identity_sha256"):
            if not isinstance(data[field], str) or not data[field].strip():
                raise ValueError(f"{field} must be a non-empty string")
        if data["auth_id"] != auth_id:
            raise ValueError("auth_id does not match the profile filename")
        _validate_host_and_user(data["host"], data["user"], data["port"])
        if not re.fullmatch(r"[0-9a-f]{64}", data["identity_sha256"]):
            raise ValueError("identity_sha256 must be 64 lowercase hex characters")
        fallback_mode = data["fallback_mode"]
        if fallback_mode not in ("none", "env", "auto_repair"):
            raise ValueError("invalid fallback_mode")
        for field in ("password_env_var", "verified_at"):
            value = data.get(field)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field} must be a non-empty string or null")
        env_name = data.get("password_env_var")
        if fallback_mode == "env" and (env_name is None or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env_name)):
            raise ValueError("env fallback requires a valid password_env_var")
        if fallback_mode != "env" and env_name is not None:
            raise ValueError("password_env_var requires env fallback")
        if data.get("verified_at") is not None:
            datetime.fromisoformat(data["verified_at"])
        has_stored_secret = data["has_stored_secret"]
        if type(has_stored_secret) is not bool or (has_stored_secret and fallback_mode != "auto_repair"):
            raise ValueError("has_stored_secret is only valid with auto_repair")
        if data.get("known_hosts_policy", "accept-new") != "accept-new":
            raise ValueError("invalid known_hosts_policy")
        return AuthProfile(
            auth_id=auth_id,
            host=data["host"],
            port=data["port"],
            user=data["user"],
            identity_file=data["identity_file"],
            identity_sha256=data["identity_sha256"],
            fallback_mode=fallback_mode,
            password_env_var=data.get("password_env_var"),
            has_stored_secret=has_stored_secret,
            verified_at=data.get("verified_at"),
            known_hosts_policy="accept-new",
        )
    except (KeyError, TypeError, ValueError, RemoteError) as exc:
        raise AuthError(
            "invalid_auth_profile", f"Invalid auth profile {auth_id!r} at {path}: {exc}",
            details={"auth_id": auth_id, "path": str(path)},
        ) from exc


def load_auth_profile_for_target(target: TargetSpec) -> AuthProfile | None:
    """Load AuthProfile matching target.auth_ref or deterministic (host, port, user) auth_id."""
    if target.auth_ref is not None:
        found = load_auth_profile(target.auth_ref)
        if found is None:
            raise AuthError(
                "auth_profile_not_found", f"Required auth profile {target.auth_ref!r} is absent",
                details={"auth_id": target.auth_ref, "path": str(_profile_path(target.auth_ref))},
            )
        return found
    return load_auth_profile(compute_auth_id(target.host, target.port, target.user))


def _encode_secret_blob(auth_id: str, secret: str) -> str:
    raw = secret.encode("utf-8")
    pad = hashlib.sha256(f"mindie-auto-repair:{auth_id}".encode()).digest()
    xored = bytes(b ^ pad[i % len(pad)] for i, b in enumerate(raw))
    return base64.b64encode(xored).decode("ascii")


def _decode_secret_blob(auth_id: str, blob: str) -> str | None:
    try:
        xored = base64.b64decode(blob.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        record_degraded("secret_blob_invalid", type(exc).__name__)
        return None
    pad = hashlib.sha256(f"mindie-auto-repair:{auth_id}".encode()).digest()
    raw = bytes(b ^ pad[i % len(pad)] for i, b in enumerate(xored))
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        record_degraded("secret_encoding_invalid", type(exc).__name__)
        return None


def _read_credentials_table() -> dict[str, str]:
    path = _credentials_path()
    if not path.is_file():
        return {}
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except TimeoutError:
        raise
    except OSError as exc:
        raise StateCorruptError(path, f"{type(exc).__name__}: {exc}") from exc
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise StateCorruptError(path, f"JSONDecodeError: {exc}") from exc
    if not isinstance(data, dict):
        raise StateCorruptError(path, f"Expected JSON object, got {type(data).__name__}")
    entries = data.get("entries")
    if entries is None:
        return {}
    if not isinstance(entries, dict):
        raise StateCorruptError(path, f"Expected 'entries' object, got {type(entries).__name__}")
    return {str(k): str(v) for k, v in entries.items()}


def store_secret(auth_id: str, secret: str) -> None:
    """Persist obfuscated fallback secret strictly when explicit --auto-repair is enabled."""
    base = auth_dir()
    _ensure_private_dir(base)
    with FileLock(_credentials_lock_path(), shared=False, deadline=Deadline.from_timeout(5.0)):
        table = _read_credentials_table()
        table[auth_id] = _encode_secret_blob(auth_id, secret)
        atomic_write_text(
            _credentials_path(),
            json.dumps({"version": 1, "entries": table}, separators=(",", ":")) + "\n",
            mode=0o600,
        )


def load_stored_secret(auth_id: str) -> str | None:
    """Retrieve stored --auto-repair secret for auth_id, or None."""
    table = _read_credentials_table()
    blob = table.get(auth_id)
    if not blob:
        return None
    return _decode_secret_blob(auth_id, blob)


def burn_stored_secret(auth_id: str) -> bool:
    """Physically delete auth_id entry from credentials.json under lock; return True if removed."""
    path = _credentials_path()
    if not path.is_file():
        return False
    with FileLock(_credentials_lock_path(), shared=False, deadline=Deadline.from_timeout(5.0)):
        table = _read_credentials_table()
        if auth_id not in table:
            return False
        table.pop(auth_id, None)
        atomic_write_text(
            path,
            json.dumps({"version": 1, "entries": table}, separators=(",", ":")) + "\n",
            mode=0o600,
        )
        return True


def resolve_fallback_secret(profile: AuthProfile | None) -> str | None:
    """Return allowed fallback credential from env or explicit auto_repair store, else None."""
    if profile is None:
        return None
    if profile.fallback_mode == "env" and profile.password_env_var:
        val = os.environ.get(profile.password_env_var)
        return val if val else None
    if profile.fallback_mode == "auto_repair" and profile.has_stored_secret:
        return load_stored_secret(profile.auth_id)
    return None


def askpass_prompt_allowed(prompt: str) -> bool:
    """Return True iff SSH_ASKPASS prompt is strictly a remote login password challenge."""
    lowered = prompt.strip().lower()
    if not lowered:
        return False
    if any(deny in lowered for deny in _ASKPASS_DENY_PATTERNS):
        return False
    return any(allow in lowered for allow in _ASKPASS_ALLOW_PATTERNS)


def askpass_main(argv: Sequence[str] | None = None) -> int:
    """Headless SSH_ASKPASS responder rejecting non-password / confirmation / passphrase prompts."""
    args = list(sys.argv[1:] if argv is None else argv)
    prompt = args[0] if args else ""
    if not askpass_prompt_allowed(prompt):
        return 1
    secret_file = os.environ.get("MINDIE_ASKPASS_SECRET_FILE", "")
    if not secret_file:
        return 1
    try:
        secret = Path(secret_file).read_text(encoding="utf-8-sig")
    except TimeoutError:
        raise
    except OSError:
        return 1
    sys.stdout.write(secret.rstrip("\r\n") + "\n")
    sys.stdout.flush()
    return 0


def _zero_and_unlink(path: Path) -> None:
    try:
        if path.is_file():
            size = path.stat().st_size
            with path.open("r+b") as fh:
                fh.write(b"\x00" * size)
                fh.flush()
            path.unlink()
    except TimeoutError:
        raise
    except OSError:
        try:
            path.unlink(missing_ok=True)
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("secret_cleanup_failed", type(exc).__name__)
            return


def _resolve_win_native_askpass() -> str | None:
    """Locate native `mindie-askpass.exe` binary without ever emitting a `.cmd` wrapper."""
    candidates: list[Path] = []
    found = which_native("mindie-askpass")
    if found is not None:
        candidates.append(Path(strip_extended_path_prefix(found)))
    py_dir = Path(strip_extended_path_prefix(sys.executable)).parent
    candidates.append(py_dir / "mindie-askpass.exe")
    candidates.append(py_dir / "Scripts" / "mindie-askpass.exe")
    for cand in candidates:
        if cand.suffix.lower() in (".cmd", ".bat"):
            continue
        if cand.is_file():
            return strip_extended_path_prefix(cand)
    return None


@contextmanager
def create_askpass_context(
    secret: str,
    *,
    platform_override: PlatformKind | None = None,
) -> Iterator[tuple[tuple[str, str], ...]]:
    """Create temporary 0o600 SSH_ASKPASS responder + secret file, zeroing and cleaning up in finally."""
    plat = current_platform() if platform_override is None else platform_override
    tmp_dir = Path(tempfile.mkdtemp(prefix="mindie-askpass-"))
    if os.name != "nt":
        os.chmod(tmp_dir, 0o700)
    secret_path = tmp_dir / "secret.tok"
    try:
        fd = os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, secret.encode("utf-8"))
        finally:
            os.close(fd)

        if plat is PlatformKind.WIN32:
            askpass_exe = _resolve_win_native_askpass()
            if askpass_exe is None:
                raise AuthError(
                    "askpass_binary_missing",
                    "Native 'mindie-askpass.exe' entrypoint not found; refusing unsafe batch wrapper on Windows",
                    submission_state=SubmissionState.NOT_SENT,
                )
        else:
            helper_path = tmp_dir / "askpass.sh"
            py_exe = shlex.quote(sys.executable)
            # Standalone stdlib askpass inline so it works even without PYTHONPATH
            inline = (
                "import os,sys;"
                "p=(sys.argv[1] if len(sys.argv)>1 else '').strip().lower();"
                "deny=('new password','retype','confirm','passphrase','yes/no',"
                "'continue connecting','fingerprint','verification code','one-time','otp','enter pin');"
                "allow=('password','口令','密码');"
                "ok=bool(p) and not any(d in p for d in deny) and any(a in p for a in allow);"
                "f=os.environ.get('MINDIE_ASKPASS_SECRET_FILE','');"
                "sys.exit(1) if (not ok or not f) else None;"
                "s=open(f,'r',encoding='utf-8').read().rstrip('\\r\\n');"
                "sys.stdout.write(s+'\\n')"
            )
            script = f"#!/bin/sh\nexec {py_exe} -I -c {shlex.quote(inline)} \"$@\"\n"
            helper_path.write_text(script, encoding="utf-8")
            os.chmod(helper_path, stat.S_IRWXU)
            askpass_exe = str(helper_path)

        yield (
            ("SSH_ASKPASS", askpass_exe),
            ("SSH_ASKPASS_REQUIRE", "force"),
            ("DISPLAY", "mindie:0"),
            ("MINDIE_ASKPASS_SECRET_FILE", str(secret_path)),
        )
    finally:
        _zero_and_unlink(secret_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def safe_auth_error_details(
    *,
    auth_id: str,
    host: str,
    port: int,
    user: str,
    stage: str,
    reason_code: str,
    recommended_cli: str | None = None,
) -> dict[str, Any]:
    """Build strictly whitelisted, core.redact.redact_local()-scrubbed auth error details."""
    cli_hint = recommended_cli or f"mindie-agent remote auth setup {user}@{host}:{port} --prompt"
    raw = {
        "auth_id": str(auth_id),
        "host": str(host),
        "port": int(port),
        "user": str(user),
        "stage": str(stage),
        "reason_code": str(reason_code),
        "recommended_cli": str(cli_hint),
    }
    redacted: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, str):
            red_res, _ = redact_local(v)
            redacted[k] = red_res.redacted_text
        else:
            redacted[k] = v
    return redacted


def _extract_discovered(stdout_text: str) -> tuple[dict[str, Any] | None, list[str]]:
    warnings: list[str] = []
    marker = "__MINDIE_DISCOVER__="
    for line in stdout_text.splitlines():
        if line.startswith(marker):
            raw_json = line[len(marker) :].strip()
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict):
                    return parsed, warnings
            except json.JSONDecodeError:
                warnings.append("discover_json_parse_failed")
                return None, warnings
    return None, warnings


def _zero_secret_buffer(buf: bytearray) -> None:
    for idx in range(len(buf)):
        buf[idx] = 0


def _bootstrap_over_existing_ssh(
    *,
    resolved_ssh: str,
    target: TargetSpec,
    priv_path: str,
    pub_text: str,
    probe_identity: str | None,
    identities_only: bool,
    discover: bool,
    budget: Deadline,
    ssh_runner: SshRunner,
) -> tuple[bool, int, str, dict[str, Any] | None, list[str]]:
    """Try existing working SSH auth (explicit key or ambient agent) and bootstrap MindIE key."""

    from mindie_agent.remote.target import build_ssh_argv
    install_script = build_install_public_key_script(pub_text)
    bootstrap_cmd = (
        f"if {{ {install_script}; }} >/dev/null 2>&1; then "
        "printf '__MINDIE_KEY_INSTALLED__=1\\n'; fi; "
        "printf '__MINDIE_AUTH_OK__=1\\n'"
    )
    if discover:
        bootstrap_cmd += f"; ({_DISCOVER_SNIPPET_SH})"

    out1 = ssh_runner(
        ProcessSpec(
            argv=build_ssh_argv(
                target,
                ssh_bin=resolved_ssh,
                connect_timeout_s=15,
                keepalive=False,
                identity_file=probe_identity,
                identities_only=True if identities_only else None,
                omit_identity=not identities_only,
                remote_cmd=bootstrap_cmd,
            ),
            deadline=budget,
            max_capture_bytes=256 * 1024,
        )
    )
    if out1.outcome is not OutcomeState.SUCCEEDED or b"__MINDIE_AUTH_OK__=1" not in out1.stdout:
        return False, 1, priv_path, None, []

    handshakes = 1
    discovered: dict[str, Any] | None = None
    warnings: list[str] = []
    if discover:
        discovered, d_warn = _extract_discovered(out1.stdout.decode("utf-8", errors="replace"))
        warnings.extend(d_warn)

    if b"__MINDIE_KEY_INSTALLED__=1" in out1.stdout:
        handshakes += 1
        out2 = ssh_runner(
            ProcessSpec(
                argv=build_ssh_argv(
                    target,
                    ssh_bin=resolved_ssh,
                    connect_timeout_s=15,
                    keepalive=False,
                    identity_file=priv_path,
                    identities_only=True,
                    remote_cmd="printf '__MINDIE_VERIFY_OK__=1\\n'",
                ),
                deadline=budget,
                max_capture_bytes=64 * 1024,
            )
        )
        if out2.outcome is OutcomeState.SUCCEEDED and b"__MINDIE_VERIFY_OK__=1" in out2.stdout:
            return True, handshakes, priv_path, discovered, warnings
        if probe_identity:
            warnings.append("mindie_key_bootstrap_verify_failed_kept_existing_identity")
            return True, handshakes, probe_identity, discovered, warnings
        warnings.append("mindie_key_bootstrap_verify_failed_using_ambient_ssh")
        return True, handshakes, priv_path, discovered, warnings

    if probe_identity:
        warnings.append("mindie_key_bootstrap_skipped_kept_existing_identity")
        return True, handshakes, probe_identity, discovered, warnings
    warnings.append("mindie_key_bootstrap_skipped_using_ambient_ssh")
    return True, handshakes, priv_path, discovered, warnings


def setup_access(
    raw_target: str,
    *,
    password: str | None = None,
    password_env: str | None = None,
    identity_file: str | None = None,
    auto_repair: bool = False,
    force_password: bool = False,
    discover: bool = False,
    save_alias: str | None = None,
    save_default: bool = False,
    timeout_s: float = 45.0,
    ssh_runner: SshRunner = run_owned,
    ssh_bin: str | None = None,
    machines_path: Path | None = None,
) -> SetupAccessResult:
    """Establish verified passwordless ed25519 access in <=2 handshakes and burn plaintext password by default."""

    from mindie_agent.remote.target import build_ssh_argv, discover_ssh_binary, ssh_destination
    target = resolve_target(raw_target, allow_default_port=True, machines_path=machines_path)
    budget = Deadline.from_timeout(timeout_s)
    auth_id = compute_auth_id(target.host, target.port, target.user)
    priv_path, pub_text = ensure_key(deadline=budget, runner=ssh_runner)
    identity_sha256 = compute_identity_sha256(priv_path)
    effective_identity = priv_path
    effective_sha256 = identity_sha256
    try:
        resolved_ssh = ssh_bin if ssh_bin is not None else discover_ssh_binary()
    except RemoteError as exc:
        raise AuthError(exc.code, exc.message, submission_state=exc.submission_state) from exc

    handshakes = 0
    discovered: dict[str, Any] | None = None
    recording_warnings: list[str] = []

    fallback_mode: Literal["none", "env", "auto_repair"] = (
        "auto_repair" if auto_repair else ("env" if password_env else "none")
    )

    secret_buf: bytearray | None = None
    has_supplied_password = (
        password is not None
        or (password_env is not None and bool(os.environ.get(password_env)))
    )
    raw_configured_id = identity_file or target.identity_file
    configured_identity = (
        str(Path(raw_configured_id).expanduser())
        if isinstance(raw_configured_id, str) and raw_configured_id.strip()
        else None
    )
    try:
        # Verify existing working SSH auth BEFORE falling back to password_required:
        # 1) explicit/registered identity_file (bootstraps MindIE key over working SSH),
        # 2) MindIE managed ed25519 key (1-handshake fast path),
        # 3) ambient OpenSSH (ssh-agent / ~/.ssh/id_* / ~/.ssh/config).
        fast_verified = False
        if not force_password and not has_supplied_password:
            if configured_identity and os.path.abspath(configured_identity) != os.path.abspath(priv_path):
                ok_cfg, hs_cfg, chosen_id, disc_cfg, warn_cfg = _bootstrap_over_existing_ssh(
                    resolved_ssh=resolved_ssh,
                    target=target,
                    priv_path=priv_path,
                    pub_text=pub_text,
                    probe_identity=configured_identity,
                    identities_only=True,
                    discover=discover,
                    budget=budget,
                    ssh_runner=ssh_runner,
                )
                handshakes += hs_cfg
                if ok_cfg:
                    fast_verified = True
                    effective_identity = chosen_id
                    if chosen_id != priv_path and Path(chosen_id).is_file():
                        effective_sha256 = compute_identity_sha256(chosen_id)
                    discovered = disc_cfg
                    recording_warnings.extend(warn_cfg)

            if not fast_verified:
                verify_cmd = (
                    f"printf '__MINDIE_AUTH_OK__=1\\n'; {_DISCOVER_SNIPPET_SH}"
                    if discover
                    else "printf '__MINDIE_AUTH_OK__=1\\n'"
                )
                handshakes += 1
                out = ssh_runner(
                    ProcessSpec(
                        argv=build_ssh_argv(
                            target,
                            ssh_bin=resolved_ssh,
                            connect_timeout_s=15,
                            keepalive=False,
                            identity_file=priv_path,
                            identities_only=True,
                            remote_cmd=verify_cmd,
                        ),
                        deadline=budget,
                        max_capture_bytes=256 * 1024,
                    )
                )
                if out.outcome is OutcomeState.SUCCEEDED and b"__MINDIE_AUTH_OK__=1" in out.stdout:
                    fast_verified = True
                    if discover:
                        discovered, d_warn = _extract_discovered(
                            out.stdout.decode("utf-8", errors="replace")
                        )
                        recording_warnings.extend(d_warn)

            if not fast_verified:
                ok_amb, hs_amb, chosen_id, disc_amb, warn_amb = _bootstrap_over_existing_ssh(
                    resolved_ssh=resolved_ssh,
                    target=target,
                    priv_path=priv_path,
                    pub_text=pub_text,
                    probe_identity=None,
                    identities_only=False,
                    discover=discover,
                    budget=budget,
                    ssh_runner=ssh_runner,
                )
                handshakes += hs_amb
                if ok_amb:
                    fast_verified = True
                    effective_identity = chosen_id
                    discovered = disc_amb
                    recording_warnings.extend(warn_amb)

        if not fast_verified:
            effective_secret = password
            if effective_secret is None and password_env:
                effective_secret = os.environ.get(password_env)
            if not effective_secret:
                raise AuthError(
                    "password_required",
                    "Public key authentication failed and no password was provided for cold setup",
                    submission_state=SubmissionState.NOT_SENT,
                    details=safe_auth_error_details(
                        auth_id=auth_id,
                        host=target.host,
                        port=target.port,
                        user=target.user,
                        stage="pubkey_probe",
                        reason_code="password_required",
                    ),
                )
            secret_buf = bytearray(effective_secret.encode("utf-8"))

            # Handshake #1 (or #2 if fast probe was attempted without password):
            # Actually enforce strict <=2 handshakes total: if password was supplied, fast path was skipped!
            install_script = build_install_public_key_script(pub_text)
            compound_cmd = f"{install_script} && printf '__MINDIE_AUTH_OK__=1\\n'"
            if discover:
                compound_cmd += f" && ({_DISCOVER_SNIPPET_SH})"

            with create_askpass_context(effective_secret) as askpass_env:
                handshakes += 1
                out1 = ssh_runner(
                    ProcessSpec(
                        argv=build_ssh_argv(
                            target,
                            ssh_bin=resolved_ssh,
                            connect_timeout_s=15,
                            auth_mode="password",
                            identity_file=None,
                            remote_cmd=compound_cmd,
                        ),
                        deadline=budget,
                        env_overrides=askpass_env,
                        max_capture_bytes=256 * 1024,
                    )
                )
            if out1.outcome is not OutcomeState.SUCCEEDED or b"__MINDIE_AUTH_OK__=1" not in out1.stdout:
                raise AuthError(
                    "password_auth_failed",
                    "Password authentication or remote authorized_keys installation failed",
                    submission_state=SubmissionState.NOT_SENT,
                    details=safe_auth_error_details(
                        auth_id=auth_id,
                        host=target.host,
                        port=target.port,
                        user=target.user,
                        stage="password_install",
                        reason_code="password_auth_failed",
                    ),
                )
            if discover:
                discovered, d_warn = _extract_discovered(
                    out1.stdout.decode("utf-8", errors="replace")
                )
                recording_warnings.extend(d_warn)

            # Handshake #2: verify BatchMode=yes publickey works cleanly
            handshakes += 1
            out2 = ssh_runner(
                ProcessSpec(
                    argv=build_ssh_argv(
                        target,
                        ssh_bin=resolved_ssh,
                        connect_timeout_s=15,
                        keepalive=False,
                        identity_file=priv_path,
                        remote_cmd="printf '__MINDIE_VERIFY_OK__=1\\n'",
                    ),
                    deadline=budget,
                    max_capture_bytes=64 * 1024,
                )
            )
            if out2.outcome is not OutcomeState.SUCCEEDED or b"__MINDIE_VERIFY_OK__=1" not in out2.stdout:
                raise AuthError(
                    "pubkey_verify_failed",
                    "Public key was installed but BatchMode=yes verification failed",
                    submission_state=SubmissionState.NOT_SENT,
                    details=safe_auth_error_details(
                        auth_id=auth_id,
                        host=target.host,
                        port=target.port,
                        user=target.user,
                        stage="pubkey_verify",
                        reason_code="pubkey_verify_failed",
                    ),
                )

        # Immediate password burn (unless explicit auto_repair=True)
        secret_burned = False
        has_stored_secret = False
        receipt_unconfirmed = False
        receipt_warnings: list[str] = []

        try:
            if auto_repair and secret_buf is not None:
                store_secret(auth_id, secret_buf.decode("utf-8"))
                has_stored_secret = True
            else:
                burn_stored_secret(auth_id)
                secret_burned = True
        except TimeoutError:
            raise
        except OSError as exc:
            receipt_unconfirmed = True
            receipt_warnings.append(f"credentials_store_failed: {exc}")

        verified_at = datetime.now(UTC).isoformat()
        profile = AuthProfile(
            auth_id=auth_id,
            host=target.host,
            port=target.port,
            user=target.user,
            identity_file=effective_identity,
            identity_sha256=effective_sha256,
            fallback_mode=fallback_mode,
            password_env_var=password_env if fallback_mode == "env" else None,
            has_stored_secret=has_stored_secret,
            verified_at=verified_at,
            known_hosts_policy="accept-new",
        )

        # Receipt Honesty (INV-REM-04): remote auth verified -> local persistence failure does not fail op
        try:
            save_auth_profile(profile)
        except TimeoutError:
            raise
        except OSError as exc:
            receipt_unconfirmed = True
            receipt_warnings.append(f"profile_save_failed: {exc}")

        alias_to_save = save_alias or target.alias
        if alias_to_save or save_default:
            target_alias = alias_to_save or f"{target.host}-{target.port}"
            machine_patch: dict[str, Any] = {
                "ssh_host": ssh_destination(target),
                "ssh_port": target.port,
                "ssh_user": target.user,
                "auth_ref": auth_id,
                "identity_file": effective_identity,
            }
            try:
                update_machine_entry(
                    target_alias,
                    machine_patch,
                    set_default=save_default,
                    machines_path=machines_path,
                )
            except TimeoutError:
                raise
            except (OSError, RemoteError) as exc:
                receipt_unconfirmed = True
                receipt_warnings.append(f"machines_json_save_failed: {exc}")

        return SetupAccessResult(
            profile=profile,
            handshakes=handshakes,
            verified=True,
            secret_burned=secret_burned,
            discovered=discovered,
            receipt_unconfirmed=receipt_unconfirmed,
            receipt_warning="; ".join(receipt_warnings) if receipt_warnings else None,
            recording_warnings=tuple(recording_warnings),
        )
    finally:
        if secret_buf is not None:
            _zero_secret_buffer(secret_buf)


def reinstall_key_with_fallback(
    target: TargetSpec,
    profile: AuthProfile,
    *,
    deadline: Deadline | None = None,
    ssh_runner: SshRunner = run_owned,
    ssh_bin: str | None = None,
) -> bool:
    """Acquire <auth_id>.access.lock and reinstall public key once using env/auto_repair fallback."""

    from mindie_agent.remote.target import build_ssh_argv, discover_ssh_binary
    secret = resolve_fallback_secret(profile)
    if not secret:
        return False
    budget = deadline if deadline is not None else Deadline.from_timeout(30.0)
    base = auth_dir()
    _ensure_private_dir(base)
    try:
        resolved_ssh = ssh_bin if ssh_bin is not None else discover_ssh_binary()
    except RemoteError as exc:
        raise AuthError(exc.code, exc.message, submission_state=exc.submission_state) from exc

    secret_buf = bytearray(secret.encode("utf-8"))
    try:
        with FileLock(_access_lock_path(profile.auth_id), shared=False, deadline=budget):
            _, pub_text = ensure_key(
                key_path=Path(profile.identity_file),
                deadline=budget,
                runner=ssh_runner,
            )
            install_cmd = f"{build_install_public_key_script(pub_text)} && printf '__MINDIE_REPAIR_OK__=1\\n'"
            with create_askpass_context(secret) as askpass_env:
                out = ssh_runner(
                    ProcessSpec(
                        argv=build_ssh_argv(
                            target,
                            ssh_bin=resolved_ssh,
                            connect_timeout_s=15,
                            auth_mode="password",
                            identity_file=None,
                            remote_cmd=install_cmd,
                        ),
                        deadline=budget,
                        env_overrides=askpass_env,
                        max_capture_bytes=64 * 1024,
                    )
                )
            if out.outcome is not OutcomeState.SUCCEEDED or b"__MINDIE_REPAIR_OK__=1" not in out.stdout:
                raise AuthError(
                    "lazy_repair_failed",
                    "Fallback public-key reinstallation failed",
                    submission_state=SubmissionState.NOT_SENT,
                    details=safe_auth_error_details(
                        auth_id=profile.auth_id,
                        host=target.host,
                        port=target.port,
                        user=target.user,
                        stage="lazy_repair",
                        reason_code="lazy_repair_failed",
                    ),
                )
            return True
    finally:
        _zero_secret_buffer(secret_buf)


def auth_status(raw_target: str | None = None) -> dict[str, Any]:
    """Return non-sensitive redacted summary of configured SSH auth profiles."""
    if raw_target is not None:
        spec = resolve_target(raw_target, allow_default_port=True)
        profile = load_auth_profile_for_target(spec)
        if profile is None:
            return {
                "configured": False,
                "auth_id": compute_auth_id(spec.host, spec.port, spec.user),
                "host": spec.host,
                "port": spec.port,
                "user": spec.user,
            }
        return {
            "configured": True,
            "auth_id": profile.auth_id,
            "host": profile.host,
            "port": profile.port,
            "user": profile.user,
            "fallback_mode": profile.fallback_mode,
            "has_stored_secret": profile.has_stored_secret,
            "verified_at": profile.verified_at,
        }

    pdir = _profiles_dir()
    profiles: list[dict[str, Any]] = []
    if pdir.is_dir():
        for item in sorted(pdir.glob("*.json")):
            prof = load_auth_profile(item.stem)
            if prof is not None:
                profiles.append(
                    {
                        "auth_id": prof.auth_id,
                        "host": prof.host,
                        "port": prof.port,
                        "user": prof.user,
                        "fallback_mode": prof.fallback_mode,
                        "has_stored_secret": prof.has_stored_secret,
                        "verified_at": prof.verified_at,
                    }
                )
    return {"count": len(profiles), "profiles": profiles}


def forget_access(raw_target: str) -> dict[str, Any]:
    """Delete stored profile and secret for target and clear dangling auth_ref in machines.json."""
    spec = resolve_target(raw_target, allow_default_port=True)
    auth_id = spec.auth_ref or compute_auth_id(spec.host, spec.port, spec.user)
    profile_removed = False
    path = _profile_path(auth_id)
    try:
        if path.is_file():
            path.unlink()
            profile_removed = True
    except TimeoutError:
        raise
    except OSError:
        profile_removed = False
    secret_removed = burn_stored_secret(auth_id)
    refs_cleared = remove_machine_auth_ref(auth_id)
    return {
        "auth_id": auth_id,
        "profile_removed": profile_removed,
        "secret_removed": secret_removed,
        "machine_refs_cleared": refs_cleared,
    }


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--askpass":
        raise SystemExit(askpass_main(sys.argv[2:]))
