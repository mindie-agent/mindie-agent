# `mindie_agent/remote` — SSH Transport, Sandbox & Managed Remote Jobs

Inherits [root `AGENTS.md`](../../AGENTS.md). Owns SSH connection pooling, MDRP v2 framing, remote file/patch streaming, pre-SSH command safety validation, and session-scoped remote execution helpers.

## Architectural Boundaries
- **Allowed Imports**: Import only `contracts/`, `core/`, and `remote/` (`scripts/ci/check_monorepo_isolation.py`).
- **Pre-SSH Command Guard**: Validate remote shell commands through `command_policy.py` (`< 0.2 ms` single-pass lexical check) so hardware reset, reboot/format, and protected root `rm` operations require explicit `confirm=True`.
- **Path & Archive Containment**: Enforce real-ancestor containment and reject Zip-Slip backslashes, drive letters, symlinks, and Windows NTFS junctions in `artifact_stream.py` and `ops_patch.py`.
- **Managed Remote Helpers**: Keep `rpc_worker.py` and `subreaper_daemon.py` session-scoped and pure Python stdlib so remote POSIX targets run cleanly without pre-installed agents; route local subprocesses via `core.process` (`scripts/ci/check_win_no_window.py`).
- **Tri-State Outcome Honesty**: Represent lost post-send transport responses as `OutcomeState.UNKNOWN` (`ExitCode = 11`, `retryable=False`) with a read-only `reconcile_command`, and place `except TimeoutError: raise` before `except OSError:`.

## Living Docs & Verification
- Sync CLI/MCP remote surface or security changes with [cli-and-mcp.md](../../docs/cli-and-mcp.md) and [privacy-and-security.md](../../docs/privacy-and-security.md) (plus `.en.md`).
```bash
python3 scripts/ci/pre_gate_check.py --base HEAD~1
python3 -m pytest -q tests/remote
```
