# `tests` — Isolated Multi-Tier Verification Suite

Inherits [root `AGENTS.md`](../AGENTS.md). Owns the 300K-line unit, integration, parity, property-based, and opt-in hardware patrol test suites mirroring `mindie_agent/` and `scripts/`.

## Isolation, Markers & Timeouts
- **Automatic Environment Isolation**: Rely on [`conftest.py`](conftest.py) autouse fixtures to sandbox `HOME`, `USERPROFILE`, `APPDATA`, `LOCALAPPDATA`, `XDG_*`, `MINDIE_*`, `REMOTE_DEV_*`, `UV_CACHE_DIR`, and `TMPDIR` per test case.
- **Pytest Tier Markers & Wall-Clock Budgets**:
  - `@pytest.mark.tier0`: Pure in-memory unit tests (`<= 15 s` case timeout).
  - `@pytest.mark.tier1` / default: Local process, temp filesystem, and SQLite WAL integration tests (`<= 30 s` default timeout; `45 s` under `tests/subgraph_guards/`; `60 s` under `tests/perf/test_l3_*` & `test_l4_*`).
  - `@pytest.mark.live_npu`, `@pytest.mark.live_host`, `@pytest.mark.archive_integration`: Opt-in hardware/host/archive suites (`90–120 s`). Use `@pytest.mark.case_timeout(seconds)` when a deterministic test legitimately needs a custom budget.

## PR Test & Live-NPU Acceptance Criteria
- **Mandatory Live-NPU Hardware Coverage**: Any PR adding or modifying NPU-facing features (operators, quantization, parallelisms, stack pins, capture/calibration/closure CLIs) MUST include fast reproducible `@pytest.mark.live_npu` (`MINDIE_LIVE_NPU=1`, `<90 s`) tests runnable on real A3/A5 hardware; CPU-mock-only validation is explicitly insufficient.
- **Dynamic Die Assignment**: Never hardcode physical die IDs (`"5"`, `"5,6"`) or single-SKU assumptions in `@pytest.mark.live_npu` tests — read `ASCEND_RT_VISIBLE_DEVICES` dynamically (`tests/profiler/live_npu_bench_support.py`) so suites pass on any leased A3/A5 die via `scripts/ci/run_live_npu_pytest.py`.
- **Zero-Mock & Anti-Gutting Discipline (`ZH006`/`ZH009`)**: Exercise real frozen contracts (`contracts/`, `<pkg>/api.py`), temporary SQLite WAL databases (`core.sqlite.open_database`), and real parser/validator/CLI paths. Never introduce `unittest.mock`, `monkeypatch.setattr`, or `Fake*`/`_Fake*`/`Stub*`/`_Stub*`/`Dummy*` doubles, and never delete tests or assertions to game coverage gates.
- **Execution Placement**: Run all NPU-unrelated CI gates, C++/Python builds, and offline `pytest` suites on the allocated remote CPU worker/farm (never locally on the developer workstation); route Ascend A5 `@pytest.mark.live_npu` suites strictly to leased A5 silicon and Ascend A3 `@pytest.mark.live_npu` suites strictly to leased A3 silicon. Keep offline control-plane tests `torch_npu`-free (`conftest.py` `_guard_no_torch_npu`), route subprocesses via `mindie_agent.core.process` (`check_no_raw_kill0.py`), and never retry locally when a remote job fails.
- **Mandatory Parallel Shardability**: Every new or updated test MUST shard cleanly across `pytest-xdist` (`-n auto` / `-n 64`) and independent `<90 s` live-NPU batches with zero monolithic serial runs and zero shared mutable `/tmp`, SQLite, port, or process-global state across workers.
- **Commands for the remote checkout**. Run the hardware line on a leased target compatible with the test.
```bash
python3 scripts/ci/select_tests.py --base HEAD~1
python3 -m pytest -q -m "not live_npu and not live_host and not archive_integration" <selected_paths>
MINDIE_LIVE_NPU=1 python3 -m pytest -ra -m live_npu tests/workflows/test_calibrate_stack_live_npu.py tests/profiler tests/sim/test_stage_e_foundation_live_npu.py tests/scripts/test_stage_e_closure_clis_live_npu.py
```
