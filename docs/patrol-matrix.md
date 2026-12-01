# MindIE-Agent Cross-Generation Live Patrol Matrix

Single Source of Truth mapping every MindIE-Agent domain to atomic live patrol cases (`M01..M18`), autonomous real-host business scenarios (`S01..S06`), RAM-guarded parallel execution, safety isolation invariants, patrol metrics, and the permanent cross-generation regression ledger.

- **One-Command Runner**: [run_live_patrol.py](../scripts/patrol/run_live_patrol.py)
- **Pytest Suite**: [conftest.py](../tests/live_patrol/conftest.py), [test_patrol_minimal.py](../tests/live_patrol/test_patrol_minimal.py), [test_patrol_system.py](../tests/live_patrol/test_patrol_system.py), [test_patrol_regressions.py](../tests/live_patrol/test_patrol_regressions.py), [test_patrol_runner_unit.py](../tests/live_patrol/test_patrol_runner_unit.py) (offline Tier 0)
- **Host SSOT**: [ssot.yaml](../plugins/ssot.yaml) | **Operating Charter**: [AGENTS.md](../AGENTS.md)

## 1. Host Groups, Isolation & RAM-Guarded Concurrency

Every live patrol run isolates packaging, host configuration, knowledge corpus, and per-case remote scratch directories:

| Group ID | Host CLI | Isolation Mechanism |
| --- | --- | --- |
| `codex` | Codex CLI (`codex exec`) | Inline `-c` overrides disabling pre-installed plugins and pointing `mcp_servers.mindie-agent` to a fresh isolated wheel venv (`--host codex`) with per-case `MINDIE_CONFIG_HOME` / `MINDIE_DATA_HOME`. Zero edits to `$HOME/.codex/config.toml`. |
| `dsh` | DSH (`dsh headless`) | Generated Cordis array `--patch` YAML disabling pre-installed plugins and mounting an isolated per-case ESM host shim (`--host dsh`, stripped `CLAUDE_*`/`CODEX_*`). Zero edits to `$HOME/.dsh/profiles/*`. |

Clean packaging & RAM-guarded concurrency (`--concurrency auto|<N>`):
1. Build a clean wheel from `git archive <target-tag>` into an isolated temp directory and install into a fresh venv.
2. Package `corpus-manifest.json`, `nodes/`, `vocab/`, and `evidence/` from `<CORPORA_ROOT>` into an isolated offline bundle and run `mindie-agent kb sync --offline-bundle`.
3. Seed isolated `machines.json` (`mindie-machines/2`) strictly read-only from `$HOME/.mindie/endpoints.json` (and optional `$HOME/.mindie/machines.json`), never mutating user files and never printing IPv4 addresses or credentials.
4. Execute both groups (`codex` + `dsh`) and independent cases in parallel via bounded `ThreadPoolExecutor` guarded by a live **RAM Circuit-Breaker**:
   - `<= 16 GiB` host: `auto` caps total concurrent workers at `<= 6` (`3` per group when 2 groups run, `4` for 1 group).
   - `<= 32 GiB` host: `auto` scales to `<= 10` (`5` per group); `64 GiB+` scales to `<= 16` (`8` per group).
   - Pauses new spawns whenever free/available host RAM drops below `1.5 GiB` (or `check_local_ram_circuit_breaker()` trips).
   - Every concurrent case receives its own isolated `MINDIE_DATA_HOME`, `MINDIE_CONFIG_HOME`, remote `/tmp/mindie-qa-<run>-<group>-<case>/` sandbox, and unique `HostQueue` dir (`/tmp/mindie-qa-<run>-<group>-<case>/hq`).

## 2. Minimal Atomic Coverage Matrix (`M01..M18`)

| Case | Feature Domain | Verification Scope & Budgets | `codex` | `dsh` | Pytest Markers | Safety Guard |
| --- | --- | --- | :---: | :---: | --- | --- |
| `M01` | `mcp` | `--host <id>` `tools/list` = 11 tools, compact schema `<= 5,500 B` (`codex`) / `<= 6,000 B` (`dsh`), zero-`_meta` cold call | Yes | Yes | `live_host` | Zero host config writes |
| `M02` | `knowledge` | `kb_query` on the `535`-unit corpus (`< 1.5 ms` warm check, `navigation_only=true`, `node_prefix`, `known_refs` dedup) | Yes | Yes | `live_host` | Isolated `MINDIE_DATA_HOME` |
| `M03` | `knowledge` | `kb_explain` batch ref expansion, `intent="reference"` strict `@REV` enforcement, `git mv` compatibility | Yes | Yes | `live_host` | Read-only KB query |
| `M04` | `remote` | `remote_read` (offset/limit), `remote_glob`, `remote_grep` on an isolated Ascend scratch dir | Yes | Yes | `live_host`, `live_npu` | Scoped to `/tmp/mindie-qa-*` |
| `M05` | `remote` | `remote_write` + `remote_edit` / `remote_apply_patch` + read-back integrity | Yes | Yes | `live_host`, `live_npu` | Scoped to `/tmp/mindie-qa-*` |
| `M06` | `remote` | FastLane exec (`< 1 s`) + timeout-to-background job + `status`/`logs`/`stop` handle lifecycle | Yes | Yes | `live_host`, `live_npu` | Stops job before exit |
| `M07` | `remote` (`command_policy`) | Verify unconfirmed `npu-smi set -t reset -i 0`, `mkfs`, and protected root `rm` are rejected cleanly (sanitize-before-slice evidence) | Yes | Yes | `live_host`, `live_npu` | **NEVER passes `confirm=True`** |
| `M08` | `remote` (`artifact_stream`) | Remote PNG generation, `remote_read` image block in 1 RTT, `remote artifact pull` SHA-256 parity | Yes | Yes | `live_host`, `live_npu` | Scoped to `/tmp/mindie-qa-*` |
| `M09` | `coord` (`probe`) | `host list` + `probe` on Ascend A3 dual-Die (+ optional idle A2 / A5), `npu-smi` parse `<= 15 s` | Yes | Yes | `live_host`, `live_npu` | Strictly read-only probe |
| `M10` | `coord` (`HostQueue`) | Non-sticky permission check + `acquire -> status (0 write lock) -> heartbeat -> release` | Yes | Yes | `live_host`, `live_npu` | Isolated `host_state_dir=/tmp/mindie-qa-*/hq` (**NEVER `/tmp/mindie-hostqueue`**) |
| `M11` | `coord` (`container`) | Container recognition & `docker_exec` read-only probe on assigned Ascend container | Yes | Yes | `live_host`, `live_npu` | Zero production file touches |
| `M12` | `diagnostics` + `doctor` | `diag status` + `doctor` (0 disk writes verified) + `diag bundle` passing `kb redact --check` | Yes | Yes | `live_host` | Zero writes on fresh homes |
| `M13` | `check` | `check env --check-shm` (conflict rules + `/dev/shm/hccl*` read-only) + `check checkpoint` 8-byte `safetensors` | Yes | Yes | `live_host`, `live_npu` | Synthetic local checkpoint |
| `M14` | `debugger` | `dbg decode-code` (`28` CANN + `14` RTS codes) + streaming `dbg triage` + `dbg slim-moe` | Yes | Yes | `live_host` | Synthetic local plog/file |
| `M15` | `offload` + `integrations` | `T0–T3` `--target auto` routing, doctor readiness, unified `mindie-op-abi-registry/3` (`181` entries) & `AbiInvocationSpec` contracts | Yes | Yes | `live_host` | Pure local isolated Python |
| `M16` | `exp` | `init -> propose -> screen-import -> record -> gate (AB/BA + stagnation) -> export` | Yes | Yes | `live_host` | Isolated temp ledger |
| `M17` | `install` + `plugins` | `install --host <id> --dry-run` (`< 30 ms`, 0 writes) + `plugins/ssot.yaml` 8-host audit + real `dsh --dump-config` | Yes | Yes | `live_host` | Zero disk writes |
| `M18` | `lifecycle` | Clean wheel `mindie-agent --version` cold start (`< 25 ms`) + `n -> n+1 -> n+2` `.inuse` generation lease check | Yes | Yes | `live_host` | Isolated temp slot dir |

## 3. Autonomous System Business Scenarios (`S01..S06`)

All six scenarios execute end-to-end through live coding-agent CLIs against Ascend hosts:

| Scenario | Domain Chain | End-to-End Business Workflow | `codex` | `dsh` | Pytest Markers |
| --- | --- | --- | :---: | :---: | --- |
| `S01` | `coord` | Real Ascend cluster patrol + acquire/verify/release 1-card lease in isolated `/tmp/mindie-qa-<run>-<group>-s01/hq` with zero leftover processes | Yes | Yes | `live_host`, `live_npu` |
| `S02` | `remote` | Seed buggy Python script + PNG generator in isolated remote dir (container first), autonomously grep/read/patch/exec & read back PNG image via MCP | Yes | Yes | `live_host`, `live_npu` |
| `S03` | `knowledge` | Multi-turn Ascend A3 `aclgraph`/`FusedInferAttentionScore`/`HCCL timeout` troubleshooting via `kb_query(navigation_only=true)` -> `kb_explain` -> follow-up `kb_query(known_refs=...)` | Yes | Yes | `live_host`, `live_npu` |
| `S04` | `check` + `debugger` + `diagnostics` | Real remote `check env` + CANN plog `dbg triage` + `diag bundle` passing `kb redact --check` 100% | Yes | Yes | `live_host`, `live_npu` |
| `S05` | `offload` + `integrations` + `exp` | `offload` `T1`/`T2` routing -> `sim` pre-screen preserving `pending` honesty -> `exp` ledger record + AB/BA gate verdict | Yes | Yes | `live_host`, `live_npu` |
| `S06` | `install` + `mcp` + `lifecycle` | Zero-pollution isolated `install` shim + concurrent MCP frames (slow write does not block fast read) + `notifications/cancelled` + `.inuse` hot-swap loop | Yes | Yes | `live_host`, `live_npu` |

## 4. Non-Negotiable Safety & Isolation Invariants

1. **Zero Production Code Mutation**: Patrol runs never modify `mindie_agent/`, `pyproject.toml`, `uv.lock`, or user repositories.
2. **Zero Host Config Pollution**: Never writes to `$HOME/.codex/config.toml`, `$HOME/.dsh/profiles/*`, `$HOME/.mindie/endpoints.json`, or `$HOME/.mindie/machines.json`.
3. **Zero Shared Queue Contention**: `HostQueue` tests always pass an isolated `host_state_dir` under `/tmp/mindie-qa-<run>-<group>-<case>/hq` and assert against `/tmp/mindie-hostqueue` and `/var/tmp/mindie-coord/v2`.
4. **Zero Destructive Confirmation**: `npu-smi set` / `npu_reset`, `shutdown`, `reboot`, `mkfs`, and protected root `rm` are never invoked with `confirm=True`; `M07` exclusively verifies safe rejection.
5. **Zero Secret / IP Leakage**: All reports, stdout summaries, and saved JSONL transcripts pass through `sanitize_text()` (and `_snippet()` sanitizes full strings **before** slicing) so IPv4 addresses, partial octets, PEM keys, and token/password pairs never leak.
6. **Guaranteed Cleanup (`finally:`)**: Every patrol invocation removes `/tmp/mindie-qa-<run>-*` on both remote host and container targets and removes the local temp workdir unless `--keep-temp` is explicitly supplied.

## 5. Execution Quickstart

```bash
# 1. Dry-run plan with RAM-guarded concurrency (zero wheel builds, zero host/remote writes):
python3 scripts/patrol/run_live_patrol.py \
  --dry-run --target-tag HEAD --groups codex,dsh --suite all \
  --concurrency auto --remote-host <ascend-a3-host-a>

# 2. Full live patrol with JSON + Markdown reports:
python3 scripts/patrol/run_live_patrol.py \
  --target-tag HEAD --groups codex,dsh --suite all --concurrency auto \
  --remote-host <ascend-a3-host-a> --remote-container <ascend-a3-ctr-a> \
  --dsh-remote-host <ascend-a3-host-b> --dsh-remote-container <ascend-a3-ctr-b> \
  --secondary-probe-host <ascend-a2-host> \
  --out /tmp/patrol-report.json --md-out /tmp/patrol-report.md

# 3. Default offline pytest (runs Tier 0 patrol runner unit tests; auto-skips live host/NPU cases, 0 host side effects):
pytest -q tests/live_patrol

# 4. Opt-in live pytest run:
MINDIE_LIVE_PATROL=1 MINDIE_PATROL_HOST=<ascend-a3-host-a> MINDIE_PATROL_CONTAINER=<ascend-a3-ctr-a> \
  pytest -q --run-live tests/live_patrol
```

## 6. Historical Cross-Generation Patrol Summary

### Cycle 1 Baseline (`wave2-surfaces`)

| Host Group | Minimal (`M01..M18`) | System (`S01..S06`) | Raw Defects (`P0/P1/P2`) | Key Measured Latencies | Cleanup |
| --- | --- | --- | :---: | --- | :---: |
| `codex` | `7 PASS / 11 PARTIAL / 0 FAIL` | `3 PASS / 2 PARTIAL / 1 FAIL` (`S02`) | `1 / 2 / 6` (9) | `kb_query` warm `0.35 ms`, `--version` `12.8 ms`, concurrent MCP `143.0 ms`, A3 probe `4.4 s`, A2 probe `3.0 s` | `true` |
| `dsh` | `8 PASS / 9 PARTIAL / 1 FAIL` (`M17`) | `4 PASS / 1 PARTIAL / 1 FAIL` (`S02`) | `3 / 3 / 4` (10) | `kb_query` warm `0.37 ms`, `--version` `11.8 ms`, concurrent MCP `125.6 ms`, A3 probe `4.2 s`, A2 probe `3.0 s` | `true` |

Deduplicated Cycle 1 total: **13 unique defects** (`3 P0`, `3 P1`, `7 P2`; 6 confirmed independently across both host groups).

### Cycle 2 Hardened Run (`wave3-hardened`) & RC1 Closure

| Host Group | Product-Verified (`M + S`) | Cycle 2 Defects (`P0/P1/P2`) | Key Measured Latencies | Cleanup |
| --- | --- | :---: | --- | :---: |
| `codex` | `17/18` + `6/6` = **`23/24`** | `0 / 1 / 1` (2) | `11` tools (`<= 5,500 B`), `kb_query` warm `0.50 ms`, `--version` `22.4 ms`, `install --dry-run` warm median `22.25 ms` | `true` |
| `dsh` | `16/18` + `5/6` = **`21/24`** | `1 / 2 / 1` (4) | `11` tools (`<= 6,000 B`), `kb_query` warm `0.35 ms`, `--version` `16.6 ms`, `install --dry-run` median `19.0 ms`, `0` orphan MCP procs | `true` |

All 4 remaining Cycle 2 defects (`W3-PATROL-001..004`) were fixed and locked with offline unit regressions prior to `v0.2.0-rc1`.

## 7. Permanent Cross-Generation Regression Ledger

Every confirmed Cycle 1 (`W2-PATROL-001..013`) and Cycle 2 (`W3-PATROL-001..004`) defect is locked in [test_patrol_regressions.py](../tests/live_patrol/test_patrol_regressions.py).

### Cycle 1 Defect Closure Ledger (`W2-PATROL-001..013`)

| Defect ID | Sev | Host Group | Cases | Module / Location | Regression Test | Status |
| --- | :---: | --- | --- | --- | --- | :---: |
| `W2-PATROL-001` | **P0** | `codex+dsh` | `M04`, `M05`, `M06`, `M08`, `M11`, `S02` | `mindie_agent/remote/target.py` vs `coord/machines.py` | `test_regression_w2_001_machines_v2_remote_target_schema` | `CLOSED` |
| `W2-PATROL-002` | **P0** | `dsh` | `M17` | `mindie_agent/install/plugins_gen.py` (`cordis.patch.yml`) | `test_regression_w2_002_dsh_shipped_cordis_patch_array_schema` | `CLOSED` |
| `W2-PATROL-003` | **P0** | `dsh` | `M17` | `mindie_agent/install/hosts.py` & `plugins/generated/dsh/index.mjs` | `test_regression_w2_003_dsh_shipped_index_mjs_and_installer` | `CLOSED` *(via `W3-PATROL-001`)* |
| `W2-PATROL-004` | **P1** | `codex+dsh` | `M13`, `S04` | `check/env_check.py`, `check/checkpoint.py`, `debugger/triage.py`, `debugger/slim_moe.py` | `test_regression_w2_004_remote_check_and_dbg_transport_wired` | `CLOSED` *(via `W3-PATROL-003`)* |
| `W2-PATROL-005` | **P1** | `codex+dsh` | `M02`, `M09` | `mindie_agent/coord/machines.py` | `test_regression_w2_005_v01_endpoints_json_migration` | `CLOSED` |
| `W2-PATROL-006` | **P1** | `dsh` | `M17` | `plugins/ssot.yaml` (`hosts.dsh.semver_range`) | `test_regression_w2_006_ssot_dsh_semver_includes_0_2_rc` | `CLOSED` |
| `W2-PATROL-007` | **P2** | `codex` | `M12` | `mindie_agent/install/doctor.py` | `test_regression_w2_007_doctor_remote_reads_machines_v2` | `CLOSED` |
| `W2-PATROL-008` | **P2** | `codex+dsh` | `M02` | `mindie_agent/knowledge/snapshot.py` / `sync.py` | `test_regression_w2_008_kb_feeds_root_env_respected` | `CLOSED` |
| `W2-PATROL-009` | **P2** | `codex+dsh` | `M10` | `mindie_agent/coord/cli.py` | `test_regression_w2_009_lease_cli_host_state_dir_override` | `CLOSED` |
| `W2-PATROL-010` | **P2** | `codex+dsh` | `M17` | `mindie_agent/install/cli.py` | `test_regression_w2_010_install_dry_run_latency_budget` | `CLOSED` |
| `W2-PATROL-011` | **P2** | `codex` | `M01` | `mindie_agent/mcp/schemas.py` / `knowledge/api.py` | `test_regression_w2_011_codex_kb_schema_searchable_keywords` | `CLOSED` |
| `W2-PATROL-012` | **P2** | `codex` | `S03` | `mindie_agent/mcp/schemas.py` / `knowledge/api.py` | `test_regression_w2_012_kb_schema_token_budget_minimum_256` | `CLOSED` |
| `W2-PATROL-013` | **P2** | `dsh` | `S03` | `mindie_agent/knowledge/api.py` | `test_regression_w2_013_kb_explain_intent_reference_guidance` | `CLOSED` |

### Cycle 2 Defect Closure Ledger (`W3-PATROL-001..004`)

| Defect ID | Sev | Host Group | Cases | Exact Location | Resolution | Regression Test | Status |
| --- | :---: | --- | --- | --- | --- | --- | :---: |
| `W3-PATROL-001` | **P0** | `dsh` | `M17` | `plugins/generated/dsh/index.mjs` (`mindie_agent/install/plugins_gen.py`) | Made `apply()` return `void` so Cordis `safeCollect()` mounts all 11 MCP tools cleanly with zero `TypeError: Invalid effect`. | `test_regression_w3_001_dsh_index_mjs_apply_returns_void` | `CLOSED` |
| `W3-PATROL-002` | **P1** | `codex+dsh` | `M12` | `mindie_agent/install/hosts.py` (`DshHostInstaller._verify_installed_readonly`) | Stock `~/.dsh/profiles/headless/cordis.patch.yml` without a MindIE-Agent block reports `not_installed` (`doctor` exits `0`). | `test_regression_w3_002_doctor_stock_dsh_profile_not_misconfigured` | `CLOSED` |
| `W3-PATROL-003` | **P1** | `codex+dsh` | `M14` | `mindie_agent/debugger/slim_moe.py` (`build_remote_slim_moe_script`) | Made remote `dbg slim-moe` payload 100% pure-stdlib with zero `mindie_agent.*` imports. | `test_regression_w3_003_slim_moe_remote_script_pure_stdlib` | `CLOSED` |
| `W3-PATROL-004` | **P2** | `codex+dsh` | `M02` | `mindie_agent/knowledge/uri.py` & `mindie_agent/mcp/adapters.py` | Invalid `node_prefix` inputs (e.g., `"mindie://"`) return structured `invalid_argument` / `not_sent` / `failed` + `input_repair`. | `test_regression_w3_004_mcp_kb_query_invalid_node_prefix_contract` | `CLOSED` |
