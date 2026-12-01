# MindIE-Agent — AI-Agent & Contributor Charter

Single-package Ascend NPU engineering platform (`mindie_agent/`, Python `>=3.11`, `MulanPSL-2.0`).
Runtime dependencies are strictly `PyYAML>=6.0,<7` and `packaging>=24.0` (`<= 12 MiB` wheel).

## Layering & Acyclic Dependency Rules (Hard)
- **Shared Foundation**: `contracts/` (strictly Python stdlib only) and `core/` (`contracts`, `core` only; zero upward imports).
- **L2 Services**: `remote`, `knowledge`, `coord` (`-> remote`), `diagnostics` (`-> remote`), `check` (`-> remote`), `debugger` (`-> remote`), `offload` (`-> remote, coord`).
- **Engines & Orchestration**: `profiler/` and `sim/` may import only `contracts/`, `core/`, and themselves; `integrations/` is the sole cross-engine layer and MUST import `sim`/`profiler` lazily inside call sites; `exp/` (`-> lower, integrations`) and `workflows/` (`-> lower, exp, integrations`) sit above services.
- **L3 Outer Surfaces**: `cli/` (`mindie-agent` / `mindie`), `mcp/` (11 default zero-binding tools + opt-in `--surface workflow`), and `install/` + `plugins/ssot.yaml` + `packages/mindie-host-js/` (8 hosts: 7 zero-hook + Codex 1 Interrupt).
- Control-plane packages MUST NEVER import `torch`/`torch_npu`. Zero local daemons, zero OS schedulers, and zero runtime mutation of immutable `_data/*.json` assets.

## Contracts & Coding Discipline
- Use `@dataclass(frozen=True, slots=True)` and `Literal`/`Enum` in `<pkg>/api.py` and `contracts/`; never smuggle state through bare `dict[str, Any]`.
- Delete superseded code/tests directly (subtraction-first); every production module must be reachable from declared production entrypoints (`check_monorepo_isolation.py`).
- Route subprocesses via `core.process`, SQLite via `core.sqlite.open_database` (WAL + `busy_timeout=5000`, rejects WSL2 DrvFS), network/TLS via `core.net`; ban raw `os.kill(pid, 0)` and Windows `os.execv`/`os.execve`; place `except TimeoutError: raise` before `except OSError:`.
- Keep commits LF-only with a signed Ascend CLA author email, explicit `git add <paths>`, zero `uv.lock`/untracked files, and `origin` push disabled.

## Fast Local Verification & Living Docs
- Isolate `HOME`/`USERPROFILE`/`APPDATA`/`LOCALAPPDATA`/`XDG_*`/`MINDIE_*`/`UV_CACHE_DIR`/`TMPDIR` in tests (`tests/conftest.py`).
- Run affected Tier 0/1 `pytest`, `ruff check mindie_agent scripts tests`, and core static CI gates before handoff:
  ```bash
  python3 scripts/ci/check_docs_and_agents.py && python3 scripts/ci/check_lf_eol.py
  python3 scripts/ci/check_monorepo_isolation.py && python3 scripts/ci/check_data_sha256.py
  python3 scripts/ci/check_no_raw_kill0.py && python3 scripts/ci/check_win_no_window.py
  python3 scripts/ci/check_timeout_before_oserror.py && python3 scripts/ci/check_cross_platform_safety.py
  python3 scripts/ci/check_dfx_no_silent_suppression.py && python3 scripts/ci/check_enterprise_net_invariants.py
  python3 scripts/ci/check_license_headers.py
  ```
- Docs: [Architecture](docs/architecture.md), [CLI & MCP](docs/cli-and-mcp.md), [Install & Update](docs/install-and-update.md), [Verification](docs/verification-4machines.md), [Privacy & Security](docs/privacy-and-security.md), [Release Process](docs/release-process.md), [Release Notes](docs/release-notes-v0.2.0-rc1.md).
