# Privacy & Security Architecture

MindIE-Agent enforces **local-first, fail-closed security** across consent management, write-time & outbound secret/PII redaction, zero-pickle debug capsules, bounded diagnostics, SQLite storage, pre-SSH command guards, and zero-device-context control-plane operation.

## 1. Consent & Sharing Governance (`mindie-consent/1`)

`$MINDIE_CONFIG_HOME/privacy.json` is governed solely by `mindie_agent/core/consent.py` under `privacy.lock` with monotonic `choice_revision` tracking and managed via `mindie-agent sharing {status,set,allow-root,revoke-root,revoke}`:

- **Default Tier**: `local-only` (zero outbound diagnostic reports or knowledge PRs).
- **Explicit Opt-In Tiers**: `local-only`, `local-assist`, `diag-only`, `contribute-kb`, `contribute-all`.
- **Fail-Closed Corrupt State**: If `privacy.json` is unreadable or corrupt JSON, `read_consent()` returns `ConsentState.UNAVAILABLE` and **blocks all outbound sharing** without auto-mutating or wiping the file or queued outbox items.
- **Authorized Project Roots**: Outbound knowledge publishing and opt-in capture honor explicit `authorized_project_roots` managed via `sharing allow-root` / `sharing revoke-root`; `mindie-agent sharing revoke` immediately downgrades consent back to `local-only`.

## 2. Two-Layer Secret & PII Redaction (`mindie_agent/core/redact.py`)

All local sanitizing and outbound sharing pass through a single unified redaction engine:

| Layer | Function | Behavior & Guarantee |
| --- | --- | --- |
| **Layer 1: Local Scanner** | `redact_local` | Pure-stdlib in-memory scanner (`< 5 ms` on 16 KiB mixed payloads, 0 disk/network I/O) combining a cross-chunk multi-line `PemStreamState` private-key state machine, `R2` (21 generic secret/PII rules including JWT tokens `[REDACTED:JWT]`, URL credentials, SSH public keys, `sshpass`, and 4-octet SSH IPv4 hostnames), `r4` (27 Ascend/enterprise rules), cloud secrets, and CJK credential markers (`密码`, `口令`, `密钥`, `秘钥`). Exempts RFC 5737 documentation CIDRs (`192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`) and loopback (`127.0.0.0/8`, `::1`). |
| **Layer 2: Outbound Gate** | `redact_outbound` | **Strictly Fail-Closed** dual-layer gate running Layer 1 followed by `gitleaks >= 8.30.1` via `core.process.run_owned` with bounded `Deadline` and guaranteed temp staging cleanup. Missing `gitleaks`, version `< 8.30.1`, timeout, execution error, or any finding sets `blocked=True` with an explicit `block_reason` — never silently downgrading to Layer 1 alone. |

Operators can audit any source repository or corpus tree read-only via `mindie-agent kb redact --check --repo-root <path> --json` alongside `gitleaks detect --no-git`.

## 3. Safe Capsule v2 (`mindie-capsule/2`, Strictly Zero-Pickle)

`mindie_agent/debugger/capsule.py` captures, verifies, inspects, and replays call state without unsafe deserialization:

- **Strictly Zero Pickle**: Never imports or calls `pickle`, `dill`, `cloudpickle`, `torch.save`, or `torch.load`, and performs zero `sys.setprofile` or `torch.distributed` global monkey-patching.
- **Pure-Stdlib Binary Format**: Stores tensor storage blocks as U8 Safetensors with streaming `zstd`/`zlib` compression (`1 MiB` chunk size) and `pre`/`post_delta` block-level deduplication.
- **Strict 12-Type Allowlist Tree Codec**: Non-tensor Python structures are encoded/decoded exclusively through a 12-type JSON allowlist; any out-of-allowlist object raises `UnsupportedContainerTypeError` rather than falling back.
- **Verify-First Integrity (`SHA256SUMS`)**: `verify_capsule_checksums()` (`SHA256SUMS <= 64 KiB`) **always** verifies every file digest **before** parsing `manifest.json` or reading any tensor blob. Archive extraction uses `core.io.safe_extract_archive` (path-traversal and symlink guarded) with unconditional temporary directory cleanup.

## 4. Zero-Daemon Diagnostics: Write-Redacted Fault Ring, 2-Table Outbox & Redacted Bundle

### `4 × 1 MiB` Write-Time-Redacted Fault Ring (`mindie_agent/diagnostics/ring.py`)
- Writes `mindie.diag.event/2` JSONL records directly into per-component **`4 × 1 MiB`** fixed slots with **zero SQLite**, zero subprocesses, zero network, and `< 1 ms` latency.
- **Write-Time Redaction**: Sensitive attribute keys are filtered upfront, and every incident string attribute and captured `dbg triage` summary field passes through `core.redact.redact_local` / `redact_optional_text` **before** truncation and serialization so secrets, JWTs, or private IPv4 addresses are never written to local ring logs.
- **Orphan-FD & Symlink Safety**: Creates segments with `0600` + `O_EXCL | O_NOFOLLOW`, validates `O_NOFOLLOW` + `S_ISREG` on append, and closes every data-segment FD immediately after each write (fork-safe via `os.register_at_fork`, LRU-32 recorder cache).
- **Non-Blocking Isolation**: Lock contention on `.ring.lock` drops immediately (`0 ms`, warn-once) without raising into callers; self-diagnostics live under `diagnostics-self/` with `reportable=False`.

### Lazy 2-Table Outbox (`reporter.sqlite3`, `mindie-outbox/2`)
- Opened exclusively via `core.sqlite.open_database()` only when opt-in reporting is invoked; read-only inspection (`doctor`, `diag status`) performs **0 disk writes** when the database does not exist and reports `outbox_corrupted` honestly without recreating or wiping a corrupt file.
- **2-Table `WITHOUT ROWID` Schema**: Strictly `outbox` + `meta` tables (active capacity `1,000` rows, `<= 48 KiB` payload JSON, `<= 8 KiB` consent JSON, `<= 256` incident IDs).
- **Write-Before-POST Honesty**: `begin_post` commits `state='uncertain'` and `attempt_timestamp` to SQLite **before** any external HTTP POST.
- **Exact 7-Day Pending TTL**: `expire_stale_pending` expires **only** untouched pending rows (`state='pending' AND attempts=0`) older than `7 days` (`604,800 s`) — never expiring `uncertain`, `retry`, `published`, or `withdrawn` rows. Terminal states retain up to `30 days` (`<= 1,000` rows). Explicit `mindie-agent diag report` drains single-flight in batches of at most `8`.

### Redacted Offline Bundle (`diag bundle`) & Orphan-FD-Safe Cleanup (`diag prune`)
- `mindie-agent diag bundle` enforces hard bounds (`<= 128` files, `<= 8 MiB` input, `<= 1,000` events, `<= 1 MiB` output), drops any event triggering `core.redact.redact_local`, and fail-fast rejects the bundle if final assembly triggers redaction.
- `mindie-agent diag prune` enforces a 4-step POSIX orphan-FD safety gate before any unlink: (1) `300 s` mtime grace, (2) active `.ring.lock` slot protection, (3) PID liveness via `core.process.pid_is_alive()` (zero raw `os.kill(pid, 0)`), and (4) non-blocking POSIX `flock` probe.

## 5. SQLite WAL & WSL2 DrvFS Protection (`mindie_agent/core/sqlite.py`)

Every SQLite database (`reporter.sqlite3`, `exp-ledger.sqlite3`, workflow ledgers, knowledge state stores) opens exclusively through `mindie_agent.core.sqlite.open_database()`:
- **WSL2 DrvFS Block**: Writable opens call `is_wsl_drvfs()` first and raise `DrvFSUnsupportedError` (exit `10`) on DrvFS/9p mounts — **never** silently downgrading WAL to `DELETE` mode. See the WSL2 verification procedure in [Multi-Platform Verification Runbook](verification-4machines.md).
- **Single-Point WAL Configuration**: Configures `PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout=5000`, `PRAGMA synchronous`, and `PRAGMA foreign_keys` once on writable opens; read-only or `create=False` calls on absent DBs return `None` with zero file/directory creation.
- **Deadline Interruption**: Attaches a SQLite progress handler translating expired `Deadline` interruptions into `TimeoutError` and never auto-unlinks corrupt databases (`sqlite3.DatabaseError` propagates untouched).

## 6. Pre-SSH Safety Guard, Zero-Binding MCP Posture & Zero Control-Plane Device Context

- **Pre-SSH Destructive Command Policy (`mindie_agent/remote/command_policy.py`)**: Pure-memory (`< 0.2 ms`), single-pass `O(N)` lexical shell splitter (`MAX_SHELL_NESTING=4`, zero backtracking regexes, fail-closed opaque shell stdin) intercepts 4 destructive categories before any SSH command is sent:
  - `npu_reset` (e.g., `npu-smi set -t reset`),
  - `shutdown` and `reboot`,
  - `disk_format` — covering `mkfs*`, raw partition/wipe utilities, `/dev/*` write redirects, **and `rm` targeting `/` or protected filesystem roots** (`/bin`, `/boot`, `/dev`, `/etc`, `/home`, `/lib*`, `/opt`, `/proc`, `/root`, `/run`, `/sbin`, `/srv`, `/sys`, `/usr`, `/var`, including glob matches such as `rm -rf /etc/*` or `/[a-z]*`).
  - Safe read-only inspections and pseudo-device targets remain allowed; bypass requires explicit `confirm=True` or `REMOTE_DEV_CONFIRM_DANGEROUS=1`.
- **Zero-Binding MCP Posture & Input Hygiene**: Standard single-user MCP tools require zero pre-call session-binding tokens or hooks, while rejecting `password`, `ssh_password`, undeclared `_mindie_*` keys, and host sandbox-bypass parameters (`FORBIDDEN_HOST_CONTROLS`) in `< 0.1 ms` before dispatch. SSH credentials are managed strictly through `mindie-agent remote auth --prompt` or `--password-stdin` (with `~/.mindie/ssh/id_ed25519` key auth). Experiment ledgers (`mindie_agent/exp/ledger.py`) pass environment variables through `core.redact.redact_local` and verify real 64-hex `.so` SHA-256 digests.
- **Control-Plane Zero Device Context**: No control-plane module imports `torch` or `torch_npu` or initializes local NPU contexts. Checkpoint inspection (`check checkpoint`, `profiler memory weights`) uses pure-stdlib 8-byte `core.safetensors_header` reads without loading model weights, and CPU capsule capture/load never calls `torch_npu` or `get_rng_state_all()`.
