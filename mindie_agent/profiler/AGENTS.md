# `mindie_agent/profiler` — Ascend NPU Capture & In-Place Streaming Profiler

Inherits [root `AGENTS.md`](../../AGENTS.md). Isolated 131K-line Ascend profiling engine covering controlled `msprof`/MSPTI capture, remote in-place SQLite/CSV streaming analysis, operator ABI attribution, cross-rank straggler forensics, and standalone reproducer generation.

## Public Boundary & Layering
- **Engine Isolation**: Import only `contracts/`, `core/`, and `profiler/` (`scripts/ci/check_monorepo_isolation.py`). Cross-engine workflows bridge `profiler` and `sim` through lazy call-site imports inside `mindie_agent/integrations/`.
- **Public Package Surface**: Expose public callables, schemas, and errors via `_LAZY_EXPORTS` in [`__init__.py`](__init__.py) (emitting the C7 `mindie-profile-summary/1` report contract) and CLI routing in [`cli/main.py`](cli/main.py) (`profiler/` uses `__init__.py` rather than `api.py`).

## Domain & Engineering Contracts
- **Capture and diagnosis**. For steady decode, warm up and trigger a bounded trace after every stream is producing tokens. For a whole run, `inventory --phases` queries an existing DB in place. Keep workload type separate from load trend, scheduler annotations separate from inferred device evidence, and draft work with its primary. Use automatic discovery when timing metadata is absent. Refine a window only when it affects the next decision. A diagnostic capture cannot establish service throughput.
- **Remote reports**. Keep placement in the CLI and integration adapters. With `mindie-agent profiler ... --target HOST`, use absolute paths on that host. Keep full reports, SQL rows and stacks there. Return bounded receipts to the coordinator. Protect the separate event, PMU and memory budgets during discovery, measurement and serialization.
- **Read-Only In-Place Streaming**: Query `msprof` SQLite databases in read-only mode (`mode=ro`, `query_only=ON`, single read-only `SELECT`/`WITH`/`EXPLAIN`/`VALUES`) and bounded CSV streams so multi-GB traces are summarized in place without bulk raw transfers.
- **Named Domain Constants & Sealed Data**: Express numeric thresholds as semantic `UPPER_SNAKE_CASE` constants (`scripts/ci/profiler/check_no_magic_numbers.py`), and seal any `profiler/data/*.json` changes in `scripts/ci/l4_asset_deltas.json` (`scripts/ci/check_data_sha256.py`).
- **Copyright & License (Hard)**: Stamp Mulan PSL v2 headers on source files, and MUST NEVER copy, vendor, or bundle restricted proprietary CANN SDK headers, closed-source libraries, or unattributed third-party code (`scripts/ci/check_cann_firewall.py`).

## Verification
Run these checks in the matching checkout on the task server. Keep DB analysis on the host with the trace.

```bash
python3 scripts/ci/pre_gate_check.py --base HEAD~1
python3 scripts/ci/check_cann_firewall.py
python3 -m pytest -q -n auto -m "not live_npu and not live_host and not archive_integration" tests/profiler
```
