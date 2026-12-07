# `tests` — Isolated Multi-Tier Verification Suite

Inherits [root `AGENTS.md`](../AGENTS.md). Owns the 300K-line unit, integration, parity, property-based, and opt-in hardware patrol test suites mirroring `mindie_agent/` and `scripts/`.

## Isolation, Markers & Timeouts
- **Automatic Environment Isolation**: Rely on [`conftest.py`](conftest.py) autouse fixtures to sandbox `HOME`, `USERPROFILE`, `APPDATA`, `LOCALAPPDATA`, `XDG_*`, `MINDIE_*`, `REMOTE_DEV_*`, `UV_CACHE_DIR`, and `TMPDIR` per test case.
- **Pytest Tier Markers & Wall-Clock Budgets**:
  - `@pytest.mark.tier0`: Pure in-memory unit tests (`<= 15 s` case timeout).
  - `@pytest.mark.tier1` / default: Local process, temp filesystem, and SQLite WAL integration tests (`<= 30 s` default timeout; `45 s` under `tests/subgraph_guards/`; `60 s` under `tests/perf/test_l3_*` & `test_l4_*`).
  - `@pytest.mark.live_npu`, `@pytest.mark.live_host`, `@pytest.mark.archive_integration`: Opt-in hardware/host/archive suites (`90–120 s`). Use `@pytest.mark.case_timeout(seconds)` when a deterministic test legitimately needs a custom budget.

## Authoring & Execution Discipline
- **Real Contracts Over Synthetic Stubs**: Exercise real frozen contracts (`contracts/`, `<pkg>/api.py`), temporary SQLite WAL databases (`core.sqlite.open_database`), and real parser/validator code paths so tests catch genuine behavioral regressions.
- **Cross-Platform Process Hygiene**: Route test subprocesses and liveness checks via `mindie_agent.core.process` (`scripts/ci/check_no_raw_kill0.py` scans `tests/` alongside `mindie_agent/`).
- **Diff-Scoped Execution**: Use `select_tests.py` to select minimal affected suites before running heavy full-tree sweeps:
```bash
python3 scripts/ci/select_tests.py --base HEAD~1
python3 -m pytest -q -m "not live_npu and not live_host and not archive_integration" <selected_paths>
```
