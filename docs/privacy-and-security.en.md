# Privacy & Security Architecture

[简体中文](./privacy-and-security.md) | **English** · [Docs Home](./README.en.md) · [Architecture](./architecture.en.md) · [Install & Update](./install-and-update.en.md) · [Enterprise & Air-Gap](./install/enterprise-network.en.md) · [Glossary](./glossary.en.md)

> [!TIP]
> **Local-First, Zero Silent Telemetry, Fail-Closed by Design**: MindIE-Agent defaults to `local-only` mode — requiring no account login, transmitting zero background telemetry or source snippets, and running zero background daemons. Even when you explicitly opt into community sharing, every outbound payload must pass **authorized project-root checks** plus **dual-layer redaction (`redact_local` + `gitleaks >= 8.30.1`)** before leaving your machine.

---

## Five-Tier Privacy & Sharing Consent (Local-Only by Default)

Outbound sharing is governed exclusively by `$MINDIE_CONFIG_HOME/privacy.json` (`mindie-consent/1`), updated atomically under `privacy.lock` with a monotonic `choice_revision` via `mindie sharing`:

| Consent Tier (`ConsentTier`) | Local Distillation<br/>(`kb distill`) | Opt-In Diagnostics<br/>(`diag report`) | Opt-In KB Publishing<br/>(`kb publish`) | Typical Environment |
| --- | --- | --- | --- | --- |
| **`local-only`** *(default)* | Allowed (private `local/` only) | **Blocked** | **Blocked** | Enterprise R&D, air-gapped labs, default zero-egress posture |
| `local-assist` | Allowed (local organization) | **Blocked** | **Blocked** | Local experience curation with strictly zero public uploads |
| `diag-only` | Allowed | **Allowed** (explicit CLI trigger) | **Blocked** | Share redacted tool fault reports without publishing KB units |
| `contribute-kb` | Allowed | **Blocked** | **Allowed** (explicit CLI trigger) | Contribute verified Ascend knowledge PRs without diagnostic exports |
| `contribute-all` | Allowed | **Allowed** (explicit CLI trigger) | **Allowed** (explicit CLI trigger) | Full open-source participation across KB PRs and issue reports |

### Fail-Closed Corrupt State & Project-Root Scoping

- **Fail-Closed on Corrupt State**: If `privacy.json` is unreadable or malformed JSON, `read_consent()` returns `unavailable` and **blocks all outbound sharing** without overwriting the file or wiping queued outbox items.
- **Authorized Project Roots (`project_roots`)**: Restrict outbound publishing to existing absolute directories using `--project-root` or `sharing allow-root`. Checks resolve the project path and compare it to the pinned root. Selecting an outbound tier with `sharing set` requires an existing explicitly selected scope, a project root, or `--clear-roots` for global scope.

```bash
# Inspect active consent state and evaluate permissions for the current directory (0 disk writes)
mindie sharing status --project "$PWD" --json

# Enable KB publishing strictly for one open-source repository checkout
mindie sharing set contribute-kb --allow-root ~/workspace/vllm-ascend

# Immediately downgrade back to local-only and clear authorized project roots
mindie sharing revoke
```

---

## Dual-Layer Secret & PII Redaction Pipeline

Every local diagnostic write and outbound export passes through the unified redaction engine in `mindie_agent/core/redact.py`:

| Layer | Entrypoint | Coverage & Security Guarantee |
| --- | --- | --- |
| **Layer 1: In-Memory Scanner** | `redact_local` | Pure-stdlib, zero-I/O scanner masking multi-line PEM private keys, JWT tokens (`[REDACTED:JWT]`), URL-embedded credentials, SSH keys, `sshpass` arguments, private 4-octet IPv4 addresses, cloud API tokens, and CJK credential markers (`密码`, `口令`, `密钥`, `秘钥`), while preserving RFC 5737 documentation CIDRs (`192.0.2.0/24`, etc.) and loopback addresses. |
| **Layer 2: Outbound Hard Gate** | `redact_outbound` | **Fail-Closed Execution (Zero Silent Fallback)**: Runs Layer 1 followed by `gitleaks >= 8.30.1` inside an isolated staging directory with a bounded deadline and guaranteed cleanup. Missing `gitleaks`, versions `< 8.30.1`, timeouts, or any finding immediately sets `blocked=True` — never downgrading to Layer 1 alone. |

Audit any repository or corpus tree read-only before committing:

```bash
mindie kb redact --check --repo-root . --json
```

---

## Pre-SSH Destructive Command Guard & Credential Isolation

Without a default target or a port for an unregistered host, remote tools return an error before sending the request. Confirm the authorized endpoint. Never infer a hostname or port from a chip model.

On Linux the connection pool owns the reusable workers and retains cleanup on parent exit. Losing a connection does not replay an operation that has already been dispatched.

### 1. Sub-Millisecond Pre-SSH Shell Policy Guard

Before any remote shell command is sent over SSH, `mindie_agent/remote/command_policy.py` runs a single-pass `O(N)` in-memory lexical shell analyzer (`< 0.2 ms`, bounded nesting depth, zero backtracking regexes, fail-closed on opaque shell `stdin`) that blocks four destructive command classes:

1. **NPU Hardware Resets** (`npu_reset`, such as `npu-smi set -t reset`);
2. **Host Power Operations** (`shutdown`, `reboot`);
3. **Disk Formatting & Raw Block Writes** (`mkfs*`, partition wipe utilities, write redirects into `/dev/*`);
4. **Protected System Root Deletions** (`rm` targeting `/` or `/bin`, `/boot`, `/dev`, `/etc`, `/home`, `/lib*`, `/opt`, `/proc`, `/root`, `/run`, `/sbin`, `/srv`, `/sys`, `/usr`, `/var`, including glob patterns such as `rm -rf /etc/*`).

Read-only inspections and normal workspace cleanup proceed unimpeded; overriding a blocked destructive command requires explicit operator confirmation (`confirm=True` or `REMOTE_DEV_CONFIRM_DANGEROUS=1`).

### 2. Zero Plaintext Passwords, Artifact Confinement & URL Hygiene

- **MCP Credential & Sandbox Gate**: All MCP tools reject `password`, `ssh_password`, and host sandbox-bypass keys (`dangerouslyDisableSandbox`, `sandbox_permissions`) in `< 0.1 ms`, keeping credentials out of LLM chat transcripts.
- **Dedicated Ed25519 SSH Keys**: Initial SSH bootstrap runs through hidden interactive prompts (`mindie remote auth setup <target> --prompt`) or `--password-stdin` to install `~/.mindie/ssh/id_ed25519` for passwordless subsequent access.
- **Container targets**. When the caller omits the target, CLI and MCP prefer the process's `MINDIE_TASK_TARGET`. Invalid bindings stop implicit requests. The variable selects a default destination. Hosts and containers enforce access controls. Commands and file transfers use resolved container IDs. Each transfer binds the manifest and the data stream to one ID. If the container is replaced, verify the target before retrying.
- **Zip-Slip, Symlink & Windows 11 NTFS Junction Confinement**: `remote/artifact_stream.py` (`artifact_pull` / `pull_files`) enforces pre-request and post-header wire validation rejecting NUL bytes, backslash traversal, Windows drive letters, leading slashes, `..` path segments, symlinks, and **Windows 11 NTFS junctions**, verifying resolved targets remain strictly inside `dest_base.resolve()`. `remote/ops_patch.py` similarly enforces strict `realpath` ancestor containment in the local patch sandbox.
- **Channel URL Credential Scrubbing & Scheme Allowlist**: `install/channel.py` strips embedded Basic Auth userinfo and redacts sensitive query parameters (such as `token` or `access_token`) from `--channel-url` before persisting `update-state.json` and when reading legacy files. `core/net.py` restricts both loopback and outbound openers strictly to `http`/`https`, blocking `file://`, `data:`, and `ftp://` vectors.

---

## Zero-Pickle Debug Capsule (Safe Capsule v2)

Standard Python and PyTorch crash dumps rely on `pickle` / `torch.save`, which execute arbitrary code when loading untrusted files. MindIE-Agent's debugger uses **Zero-Pickle Debug Capsule (`mindie-capsule/2`)**:

- **Strictly Zero Pickle**: Never imports or calls `pickle`, `dill`, `cloudpickle`, `torch.save`, or `torch.load`, and never monkey-patches global `sys.setprofile` or `torch.distributed`.
- **Verify-First `SHA256SUMS`**: Validates every archive file digest **before** parsing `manifest.json` or reading tensor payloads, paired with path-traversal and symlink-safe archive extraction.
- **Safetensors + 12-Type Allowlist Codec**: Stores tensors as streaming `zstd`/`zlib`-compressed `U8` `safetensors` with `pre`/`post_delta` block deduplication, and encodes non-tensor metadata exclusively through a strict 12-type JSON allowlist.

---

## Write-Redacted Fault Ring & Opt-In Issue Reporting

MindIE-Agent's diagnostics subsystem operates with **zero daemons, zero OS scheduled tasks, and zero background network traffic**:

- **`4 × 1 MiB` Write-Redacted Local Fault Ring**: Writes JSONL events into bounded per-component `4 × 1 MiB` ring segments (`0600` mode, `O_EXCL | O_NOFOLLOW` symlink defense, immediate FD close on every write). Every attribute and `dbg triage` summary is sanitized through `redact_local` **before** hitting disk.
- **Lazy SQLite Outbox (`reporter.sqlite3`)**: Opened only when opt-in reporting is invoked; `mindie doctor` and `mindie diag status` perform **0 disk writes** when absent.
- **Write-Before-POST Honesty & 7-Day Pending Expiry**: `mindie diag report` (single-flight locked, max batch `8`, supporting `--provider gitcode|github` and `--dry-run`) commits `state='uncertain'` to SQLite **before** issuing any HTTP POST so interrupted requests reconcile cleanly without duplicate issues; untouched `pending` rows expire automatically after `7` days.
- **Bounded Offline Bundles & Safe Pruning**: `mindie diag bundle` exports a `<= 1 MiB` double-checked redacted archive for offline escalation; `mindie diag prune` enforces a 4-step file-lock and PID liveness check before unlinking old segments.

---

## Storage Integrity & Zero Control-Plane Device Context

- **Unified SQLite WAL & WSL2 DrvFS Protection**: Every local SQLite database configures `WAL` mode and `busy_timeout=5000` through a single gatekeeper (skipping redundant WAL write-locks when already in WAL mode and retrying `SQLITE_BUSY`/`SQLITE_LOCKED`) that proactively blocks unsafe WSL2 9p/DrvFS mounts (`/mnt/c/...`) with `DRVFS_UNSUPPORTED` (exit `10`) instead of risking silent database corruption (see [Multi-Platform & Live Cluster Verification](./verification.en.md)).
- **Read-Only `profiler sql` Guard & Safe Symlink Anchoring**: `mindie profiler sql` enforces strict read-only SQLite access (`mode=ro` + `PRAGMA query_only=ON`) accepting only a single `SELECT` / `WITH` / `EXPLAIN` / `VALUES` statement (failing closed on limit overflow rather than silently truncating). `profiler/sources/atomic_io.py` performs unfollowed (`O_NOFOLLOW`), inode-checked reads/writes that safely anchor verified macOS system symlinks (`/var`, `/tmp`, `/etc` -> `/private/*`) while blocking user symlink escapes; CLI and config loaders tolerate UTF-8 BOM (`utf-8-sig`) and CRLF across platforms.
- **Zero Control-Plane Device Context & Corrupt-State Resilience**: Control-plane modules never import `torch` or `torch_npu` and never allocate local NPU contexts. Checkpoint preflight (`mindie check checkpoint`) inspects only 8-byte `safetensors` headers; even if `runtime/pointers.json` is corrupt, `mindie doctor` records structured failure entries and finishes all remaining health checks with strictly zero disk writes.
