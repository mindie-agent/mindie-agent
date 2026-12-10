# MindIE-Agent — AI-Agent & Contributor Charter

Single-package Ascend NPU AI infrastructure platform (`mindie_agent/`, Python `>=3.11`, `MulanPSL-2.0`).
Runtime dependencies stay purely `PyYAML>=6.0,<7` and `packaging>=24.0` (`<= 12 MiB` compressed wheel).

## Single-Package Acyclic Architecture
- **Shared Foundation**: `contracts/` (Python stdlib only) and `core/` (`contracts`, `core` only).
- **Domain Services**: `remote`, `knowledge`, `coord` (`-> remote`), `diagnostics` (`-> remote`), `check` (`-> remote`), `debugger` (`-> remote`), `offload` (`-> remote, coord`).
- **Isolated Engines & Orchestration**: `profiler/` and `sim/` import only `contracts/`, `core/`, and themselves; `integrations/` bridges engines via lazy in-function imports; `exp/` (`-> lower, integrations`) and `workflows/` (`-> lower, exp, integrations`) orchestrate above services.
- **Client & Protocol Surfaces**: `cli/` (`mindie-agent` / `mindie`, 22 canonical subcommands), `mcp/` (`--surface all` 11 default tools; `--surface all,workflow` adds `mindie_workflow`), and `install/` + `plugins/ssot.yaml` + `packages/mindie-host-js/` (8 hosts: 7 zero-hook + Codex `Interrupt`).
- Keep control-plane modules pure Python (`torch`/`torch_npu` run only inside target NPU workloads), stateless on the local host (on-demand CLI/MCP execution), and backed by sealed `_data/*.json` inventories (`scripts/ci/l4_asset_deltas.json`).

## Contracts, Copyright & Bilingual Doc Discipline
- Define cross-package contracts with `@dataclass(frozen=True, slots=True)` and `Literal`/`Enum` in `contracts/` and `<pkg>/api.py` (`profiler/__init__.py` `_LAZY_EXPORTS` + C7 schema for `profiler/`).
- Apply subtraction-first hygiene so every production module stays reachable from declared entrypoints (`scripts/ci/check_monorepo_isolation.py`) and explicit errors/warnings surface cleanly (`scripts/ci/check_no_silent_fallback.py`).
- Route subprocesses via `core.process`, SQLite via `core.sqlite.open_database` (WAL + `busy_timeout=5000`), and HTTP/TLS via `core.net`; place `except TimeoutError: raise` before `except OSError:`.
- **Copyright & License (Hard)**: Stamp Mulan PSL v2 headers on source files, keep `THIRD_PARTY_NOTICES.md` synchronized, and MUST NEVER copy, vendor, or bundle restricted proprietary CANN SDK headers, closed-source binaries, or unattributed third-party code (`scripts/ci/check_cann_firewall.py`).
- Keep paired `.md` and `.en.md` living docs synchronized with 1:1 `##` H2 counts, `docs/glossary.md` terminology, and RFC 5737 / `.example` placeholders.
- Commit LF-only files with a signed Ascend CLA email and explicit `git add <paths>`, keeping remote push opt-in on user request.

## Scoped Subtree Charters, PR Criteria & Fast Verification
- Scoped charters: [contracts](mindie_agent/contracts/AGENTS.md), [remote](mindie_agent/remote/AGENTS.md), [coord](mindie_agent/coord/AGENTS.md), [profiler](mindie_agent/profiler/AGENTS.md), [sim](mindie_agent/sim/AGENTS.md) ([ir](mindie_agent/sim/ir/AGENTS.md), [prediction](mindie_agent/sim/prediction/AGENTS.md), [operators](mindie_agent/sim/prediction/operators/AGENTS.md), [runtime](mindie_agent/sim/prediction/runtime/AGENTS.md), [catalog](mindie_agent/sim/catalog/AGENTS.md), [stacks](mindie_agent/sim/stacks/AGENTS.md), [export](mindie_agent/sim/export/AGENTS.md)), [tests](tests/AGENTS.md), [corpora](corpora/AGENTS.md).
- **Mandatory NPU PR & Anti-Mock Criterion**: Any PR adding or modifying NPU-facing features (operators, quantization, parallelisms, stack pins, capture/calibration/closure tooling) MUST ship fast reproducible `@pytest.mark.live_npu` (`MINDIE_LIVE_NPU=1`, `<90s`) hardware tests alongside zero-mock (`ZH006`/`ZH009`) real-artifact unit tests — CPU-mock-only validation is insufficient.
- **Test Isolation & Execution**: Keep offline control-plane tests `torch_npu`-free (`tests/conftest.py`), run `MINDIE_LIVE_NPU=1 pytest -m live_npu` (or `scripts/ci/run_live_npu_pytest.py`) on real A3/A5 hardware before landing NPU PRs, and offload heavy suites to full-core cluster workers (`p2-pytest` / `-n auto`).
- Run diff-scoped gates before handoff:
  ```bash
  python3 scripts/ci/pre_gate_check.py --base HEAD~1
  python3 scripts/ci/select_tests.py --base HEAD~1
  python3 scripts/ci/sim/check_arch_governance.py --strict  # when mindie_agent/sim/ changes
  ```
- Docs: [Portal](docs/README.md), [Contributing](CONTRIBUTING.md), [Architecture](docs/architecture.md), [CLI & MCP](docs/cli-and-mcp.md), [Install & Update](docs/install-and-update.md), [Glossary](docs/glossary.md), [Doc Governance](docs/doc-governance.md), [Verification](docs/verification.md), [Privacy & Security](docs/privacy-and-security.md), [Release Process](docs/release-process.md).
