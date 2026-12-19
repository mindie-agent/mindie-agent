# Multi-Platform & Live Cluster Verification

[简体中文](./verification.md) · **English** · [Back to Home](../README.en.md) · [Docs Portal](./README.en.md) · [Install & Update](./install-and-update.en.md) · [Release Process](./release-process.en.md) · [Glossary](./glossary.en.md)

MindIE-Agent runs simultaneously across developer workstations (macOS, WSL2, Windows 11), 9 native AI coding host clients, and production **Ascend 910B (A2) / 910C (A3 Dual-Die) / 950DT (A5)** clusters. Subtle cross-platform differences in path resolution, file locking, console encoding, or remote process cleanup can break real engineering workflows if left untested.

This guide documents MindIE-Agent's **Four-Tier Verification Pyramid**, **isolated 4-platform × 9-host surface verification**, and **end-to-end live cluster verification suite**—designed to prove production readiness with strictly zero pollution of user configurations or shared clusters.

```mermaid
flowchart TD
    T0["Tier 0: In-Memory Unit & Golden-Fixture Tests (tier0, < 5 s)<br/>Zero Disk · Zero Subprocesses · Contracts / Command Guard / Redaction / Conservation"]
    T1["Tier 1: Local Process, SQLite & Filesystem Integration (tier1, < 15 s)<br/>Sandboxed Env Vars · Dual-Slot Atomic Updates · Concurrent MCP Framing"]
    T2["Tier 2: Live Ascend NPU Integration (live_npu, < 25 s)<br/>SSH npu-smi Probing · Isolated HostQueue Leases · In-Place msprof Analysis"]
    T3["Tier 3: Multi-Platform Wheel Surface & 9-Host Live Suite (live_host, < 90 s)<br/>macOS / WSL2 / Win11 / Ascend · 18 Atomic Checks + 6 Autonomous Scenarios"]

    T0 --> T1 --> T2 --> T3
```

---

## 1. Four-Tier Verification Pyramid & Zero-Pollution Isolation

### Four-Tier Pytest Suite (`pyproject.toml`)

| Pytest Marker | Per-Case Budget | Default Policy | Verification Scope |
| --- | :---: | --- | --- |
| `tier0` | `< 5 s` | Always run locally & in CI | Pure in-memory unit tests, frozen contract validation, pre-SSH lexical command guards, local redaction scanners, and simulator conservation laws. |
| `tier1` | `< 15 s` | Always run locally & in CI | Sandboxed child processes, SQLite WAL concurrency, WSL2 DrvFS refusal, MCP stdio framing, and dual-slot atomic upgrade rollbacks. |
| `live_npu` | `< 25 s` | Opt-in against Ascend nodes | Live SSH `npu-smi` topology discovery across A2/A3/A5, container binding, isolated `HostQueue` leases, and read-only remote profiling. |
| `live_host` | `< 90 s` | Opt-in against host CLIs | Drives real AI coding agent CLIs against built wheels across atomic MCP tool checks and multi-turn autonomous engineering scenarios. |

### Six Non-Negotiable Isolation & Safety Rules

Every automated test (`tests/conftest.py`), host-surface verifier (`scripts/verify_host_surface.py`), and live cluster runner (`scripts/patrol/run_live_patrol.py`) enforces six strict invariants:

1. **Complete Host & Home Directory Sandboxing**: Redirects `HOME`, `USERPROFILE`, `APPDATA`, `LOCALAPPDATA`, `XDG_*`, `MINDIE_*`, `REMOTE_DEV_AUTH_DIR`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, and `TMPDIR` into disposable temp directories—never touching `$HOME/.codex/config.toml`, `$HOME/.dsh/profiles/*`, or `$HOME/.mindie/machines.json`.
2. **Isolated Cluster Lease State**: Every `HostQueue` verification run passes a dedicated `--host-state-dir` (such as `/tmp/mindie-verify-<run>/hq`) and explicitly refuses shared production paths (`/tmp/mindie-hostqueue` and `/var/tmp/mindie-coord/v2`).
3. **Destructive Commands Tested Strictly for Rejection**: Safety-guard tests for `npu-smi set -t reset`, `mkfs`, `shutdown`/`reboot`, and root `rm` verify pre-SSH rejection only and **never pass `confirm=True`**.
4. **Sanitize-Before-Slice Output Hygiene**: Verification transcripts and console summaries sanitize full strings through the redaction engine *before* truncation so partial IPv4 octets, keys, or tokens never leak.
5. **Local RAM Circuit-Breaker**: Parallel live verification scales worker counts to host memory (`<= 6` workers on `<= 16 GiB`, `<= 10` on `<= 32 GiB`, `<= 16` on `64 GiB+`) and pauses new spawns whenever free RAM drops below `1.5 GiB`.
6. **Unconditional `finally:` Cleanup**: Remote `/tmp/mindie-qa-<run>-*` directories, temporary leases, and local scratch roots are cleaned up automatically on exit unless `--keep-temp` is passed for debugging.

### Execution Placement & Mandatory Parallel Shardability

- **Strict Execution Placement**: Run all NPU-unrelated static CI gates, builds, and offline `pytest` suites on the allocated remote CPU worker/farm rather than falling back to a local workstation; route Ascend A5 (`Ascend950DT`) `live_npu` tests strictly to leased A5 silicon and Ascend A3 (`Ascend910C`) `live_npu` tests strictly to leased A3 silicon.
- **Mandatory Parallel Shardability**: Every new or updated test must shard cleanly under `pytest-xdist` (`-n auto` / `-n 64`) and decompose live hardware checks into independent `< 90 s` batches; monolithic serial runs and shared mutable `/tmp` paths, SQLite databases, fixed ports, or process-global state across workers are prohibited.

---

## 2. Isolated Multi-Platform & Nine-Host Surface Verification

[`scripts/verify_host_surface.py`](../scripts/verify_host_surface.py) is a zero-dependency Python 3.11+ stdlib verifier that validates a built `mindie-agent` wheel across all four target operating environments and all nine supported AI coding hosts:

| Profile (`--profile`) | Target Environment | Verified Hosts (`--host`) | Key Platform & Host Assertions |
| --- | --- | --- | --- |
| `mac` | **macOS Apple Silicon (ARM64)** | `codex`, `dsh`, `cc`, `agy`, `oc`, `kimi` | `< 25 ms` cold start, 11-tool MCP handshake (`<= 6,500 B`), macOS `.app` bundle detection (`Antigravity.app`, `WorkBuddy.app`), and DSH Cordis `apply()` `void` return check. |
| `wsl2` | **WSL2 Ubuntu Linux (x86_64)** | `codex`, `cc`, `oc`, `kimi`, `omp`, `dsh`, `agy` | `< 25 ms` cold start, OMP cross-platform compatibility checks (zero Windows-hostile calls, 660 s timeout, enterprise proxy/CA passthrough, zero legacy relics), and **upfront WSL2 DrvFS `/mnt/c` SQLite refusal** (exit `10`). |
| `win11` | **Windows 11 Native (PowerShell)** | `wb`, `codex`, `cc`, `omp`, `agy` | `< 50 ms` cold start, Windows Smart App Control (SAC) `< 50`-line stdlib shim (`signed python.exe -B -X utf8` + `LockFileEx`), nested Win32 Job Object + `CREATE_NO_WINDOW` zero-popup check, and WorkBuddy `>= 5.0.0` multi-account manifests. |
| `ascend` | **Ascend 910B (A2) / 910C (A3) / 950DT (A5) Cluster** | `codex`, `dsh`, `cc`, `oc` + Remote NPU Ops | SSH `npu-smi` multi-generation probing (incl. A3 Dual-Die & A5), 1-RTT container inspect/bind, isolated `HostQueue` lease lifecycle, pure-stdlib remote preflight/debug payloads (`check env`/`checkpoint`, `dbg triage`/`slim-moe`), and offline 542-unit KB retrieval. |

> [!WARNING]
> **WSL2 Filesystem Requirement**: Always keep `$MINDIE_DATA_HOME` and `$TMPDIR` on the native WSL2 Linux `ext4` filesystem (`~/.local/share/mindie-agent`, `/tmp/...`). Because SQLite WAL locking is unsafe over 9p/DrvFS mounts, pointing `MINDIE_DATA_HOME` at `/mnt/c/...` intentionally fails fast with `DrvFSUnsupportedError` (exit `10`) rather than risking silent database corruption.

---

## 3. End-to-End Live Cluster & Host Verification Suite

[`scripts/patrol/run_live_patrol.py`](../scripts/patrol/run_live_patrol.py) and [`tests/live_patrol/`](../tests/live_patrol/) install a clean wheel from Git archive into a fresh virtual environment and drive live coding-agent CLIs against Ascend clusters. Cross-component edge cases uncovered during live cluster runs are permanently locked as offline unit regressions in [`test_patrol_regressions.py`](../tests/live_patrol/test_patrol_regressions.py).

### 18 Atomic Domain Verification Cases (`M01..M18`)

| Case Range | Domain | Acceptance Criteria |
| --- | --- | --- |
| `M01` | **MCP Gateway** | Host-dialect `tools/list` exposes exactly 11 tools within byte budget; zero-`_meta` cold call succeeds immediately. |
| `M02–M03` | **Graded Knowledge** | `< 1.5 ms` warm retrieval over the 542-unit corpus, `known_refs` deduplication, batch `kb_explain`, and `@<revision>` reference pinning. |
| `M04–M08` | **Remote NPU Ops** | Remote read/write/patch round-trip & sandbox confinement, fast execution + background job lifecycle, pre-SSH destructive command rejection, Zip-Slip/backslash/symlink/Win11 NTFS junction blocking, and streaming artifact SHA-256 parity. |
| `M09–M11` | **Cluster & Leases** | Read-only `npu-smi` probing (`<= 15 s`) across A2/A3 Dual-Die/A5, 3-tier health admission (`OK > Warning > Alarm` admissible, `Critical/Fault/Error/Offline` rejected), isolated `HostQueue` lease lifecycle, and `cann:<version>` image recognition. |
| `M12–M14` | **Diagnostics, Preflight & Debugger** | Zero-write `doctor` and `diag status`, `diag bundle` passing dual-layer redaction, 8-byte `safetensors` checkpoint & SHM preflight, CANN/RTS error decoding, streaming `dbg triage`, and pure-stdlib remote `slim-moe`. |
| `M15–M16` | **Adaptive Offload & Experiment Ledger** | `T0–T3` workload routing, 181-entry `mindie-op-abi-registry/3` inspection, and `exp` scientific ledger proposal + AB/BA statistical gating. |
| `M17–M18` | **Installer & Dual-Slot Lifecycle** | `< 30 ms` zero-write `install --dry-run`, 9-host `plugins/ssot.yaml` verification, `< 25 ms` CLI cold start, and `n -> n+1 -> n+2` `.inuse` generation lease transitions. |

### 6 Autonomous End-to-End Engineering Scenarios (`S01..S06`)

| Scenario | Domain Chain | End-to-End Agent Workflow |
| --- | --- | --- |
| `S01` | Cluster Probe + Device Lease | Agent autonomously probes an Ascend node, acquires a 1-card lease in an isolated queue directory, verifies lease health, and releases cleanly with zero orphan processes. |
| `S02` | Remote Container Debug + Artifact Pull | Agent locates a faulty script inside an isolated Ascend container directory, patches and executes it, and reads back a generated PNG plot over MCP. |
| `S03` | Multi-Turn Knowledge Retrieval | Multi-turn Ascend A3 `ACLGraph` / `FusedInferAttentionScore` / `HCCL` troubleshooting using progressive `navigation_only` queries and `known_refs` deduplication. |
| `S04` | Preflight + Fault Triage + Redacted Bundle | Runs remote environment preflight, CANN `plog` root-cause triage, and support bundle generation passing 100% of redaction checks. |
| `S05` | Causal Sim Pre-Screen + Experiment Ledger | Routes candidate screening through adaptive offload (preserving honest `pending` states), records measurements in `exp`, and evaluates the AB/BA gate. |
| `S06` | Concurrent MCP + Live Slot Upgrade | Confirms slow mutating calls never block concurrent read queries, verifies request cancellation propagation, and exercises `.inuse`-guarded live slot switching. |

---

## 4. Causal Simulator Conservation & Operator ABI Verification

MindIE-Agent pairs unit tests with mathematical conservation and structural bijection gates for `mindie_agent/sim/` and `mindie_agent/profiler/abi/`:

- **Architecture-Doc Bijection Gate ([`scripts/ci/sim/check_arch_governance.py`](../scripts/ci/sim/check_arch_governance.py))**: Verifies 1:1 file partition, allowed cross-subsystem imports, and production-entrypoint reachability between `mindie_agent/sim/` and `docs/architecture/mindie-sim.{md,en.md}`.
- **Hardware Primitive Purity & Immutable Asset Locks ([`check_primitives_purity.py`](../scripts/ci/check_primitives_purity.py), [`check_data_sha256.py`](../scripts/ci/check_data_sha256.py))**: Verifies SHA-256 locks across `_data/` primitive tables and ABI matrices with zero foreign non-Ascend hardware profiles.
- **Physical Conservation Fuzzing & Silicon Reconciliation ([`fuzz_sim_conservation.py`](../scripts/ci/fuzz_sim_conservation.py), [`verify_law5_silicon_bands.py`](../scripts/sim/verify_law5_silicon_bands.py))**: Checks collective byte conservation, resident HBM accounting, and multi-topology step-time fidelity against captured Ascend hardware traces.
- **C11 Engine Sanitizer Parity ([`test_c11_sanitizers.py`](../scripts/ci/test_c11_sanitizers.py))**: Runs compiler-sanitized builds of the C11 discrete-event simulation kernel to verify memory safety and IEEE-754 binary64 parity with the Python reference engine.
- **Host Compute Safety & Cross-OS Deliverable Proof**: Verifies Pre-Flight ETA admission (`local_compute_insufficient` / `offload_recommended`, exit `3`), `BoundedMapPool` v2 `<= 2 s` zero-orphan child cleanup on `SIGINT`/`SIGTERM` across macOS (`kqueue`), Windows 11 (Win32 Job Objects), and Linux/WSL2 (`PR_SET_PDEATHSIG` + `pidfd`), zero `stdout` contamination from `stderr` `mindie-sim-heartbeat/1` frames, openable bilingual `*_en.xlsx` / `*_zh.xlsx` (zero formula errors), zero-CDN `.html`, 2-Tier `trace_view.json`, read-only `profiler sql`, and macOS `/var` verified symlink safe-anchoring across isolated wheel installs.

### Live Ascend Real-Silicon Accuracy & Multi-Topology Ranking Summary (`v0.2.0` Locked Baseline)

The table below locks the deterministic real-silicon verification results for the frozen `v0.2.0` release across captured Ascend **A2 / A3 / A5** hardware corpora (full release summary in **[`v0.2.0` Release Notes](./releases/v0.2.0.en.md)**):

| Verification Suite | Scope & Coverage | Locked Results & Invariants |
| --- | --- | --- |
| **Standalone Microbenchmarks & `L*` Lower Bounds** | `1,159 / 1,224` evaluated (`1,020 / 1,064` overlap) | **`0 / 1,159`** `L* > Obs` AND **`0 / 1,159`** `L* > dur` (`0.000 us` drift); Band A (`<= 2%`) Med **`10.01%`** / P90 **`33.14%`** (down from `184.2%`), Band B (`<= 6%`) Med **`10.76%`** (`All` `10.64%`) / P90 **`51.71%`** (`All` `41.95%`), Band C (`<= 12%`) Med **`8.51%`** / P90 **`43.17%`**; combined strict pass **`43.8%`** ok / **`42.0%`** total (`43.1%` / `41.4%` on decoupled IDs). |
| **End-to-End Silicon Coverage & Prefill Scaling** | Modeled `880`-capture corpus | **`91.6%` (`806 / 880`)** modeled scope; prefill scaling **`98.7%` (`77 / 78`)**; Ascend 950DT (A5) dedicated `c=1` prefill: `qwen3-32b` **`12.86%`**, `qwen3-8b` **`14.60%`**, `qwen3.6-27b` **`16.73%`** MedAPE. |
| **A5 8-Die Full-Model Decode & Topology Ranking** | `n = 161` full-model topology grid | **`20.97%` MedAPE** (`48.4% <= 20%`), multi-topology Kendall rank correlation **`τ_b = 0.867`** (exceeding `>= 0.80` target); headline captures: `qwen3-32b` W8A8 `dp2_tp2` **`1.5%`** (`12.06` vs `12.24 ms`), `kimi-k2.5` 16L **`2.0%`** (`3.84` vs `3.89 ms`), `deepseek-v3.2` 16L FP8 **`9.8%`** (`4.29` vs `4.79 ms`). |
| **Graph-Mode Monotonic Ordering** | `9 / 9` matched A5 triples | **`9 / 9` (`100%`)** strictly preserve `EAGER > PIECEWISE > FULL_DECODE_ONLY` (e.g., `deepseek-v3.2 b=1`: `8.70 > 4.30 > 4.27 ms` vs observed `52.54 > 21.05 > 4.33 ms`, **`1.3%` APE** on `FULL_DECODE_ONLY`). |
| **Four-Layer Reconciliation & Collectives** | 12 full-model holdouts + A5 8-rank + A3 bundles | **`0 / 12`** waterfall conservation breaches (`wf_res = 0`); **`74 / 74` (`100%`)** matched real-A5 8-rank collectives (`allgather` wire-bytes ratio `tp8 = 1.00042`, `dp2_tp4 = 1.00021`, `0` `L*` breaches); **`0 / 9,067`** `L*` mismatches across A3 full-model reconciliation bundles; **`0`** uncalibrated/disabled negative-boundary failures. |

> [!NOTE]
> **Scope boundaries and plans for `v0.2.1`.** The `tests/sim/reconciliation/fixtures/r3_blind_holdout_manifest.json` manifest stays unsealed in `v0.2.0` (`non_release_fixture: true`) and fails closed under `--require-sealed-r3`. The `v0.2.1` plan is to collect the Ascend 910C (A3) `26.2.rc1` companion `communication.json`/`trace_view.json` files and the Ascend 950DT (A5) 8-rank (`rank0..rank7`) paired balanced/2×-skew EPLB traces, seal the manifest, and refine EAGER/PIECEWISE Python host-dispatch timing.

---

## 5. Release Consumer Contract & Isolated Wheel Smoke Gates

Before any release tag is published, built distribution artifacts must pass two standalone release gates (detailed in [Release Process](./release-process.en.md)):

1. **Release Consumer Contract Gate ([`scripts/release/check_r3_consumer.py`](../scripts/release/check_r3_consumer.py))**: Exercises the real `mindie_agent.install.channel` parser against `< 30`-line `release-channel.json`, 9-host SemVer compatibility ranges, HTTPS-only URLs, and streaming `SHA256SUMS`—including active negative tests that confirm tampered digests, `http://` downgrades, and oversized archives are rejected.
2. **Isolated Wheel Smoke Gate ([`scripts/release/check_r7_wheel_smoke.py`](../scripts/release/check_r7_wheel_smoke.py))**: Installs the wheel (`<= 50 MiB` compressed / `<= 200 MiB` unpacked) into a clean sandboxed virtual environment and verifies zero stdout bytes on import, zero `torch`/`torch_npu` modules loaded, 10× cold-start latency budgets, live MCP stdio handshakes, and end-to-end `n -> n+1 -> n+2` dual-slot upgrades with `.inuse` garbage collection.

---

## 6. Copy-Paste Verification Commands & Sign-Off Criteria

### Standard Verification Commands

```bash
# 1. Fast daily offline suite: static CI gates + isolated Tier 0 / Tier 1 pytest (0 network, 0 NPU required)
python3 scripts/ci/pre_gate_check.py --full
pytest -q -m "not live_npu and not live_host"

# 2. Zero-write preview of a platform host-surface plan (mac | wsl2 | win11 | ascend)
python3 scripts/verify_host_surface.py \
  --profile mac \
  --wheel <release_dir>/mindie_agent-0.2.0-py3-none-any.whl \
  --dry-run --json

# 3. Run isolated local wheel & multi-host surface verification
TMPDIR=/tmp/mindie-verify-local python3 scripts/verify_host_surface.py \
  --profile mac \
  --wheel <release_dir>/mindie_agent-0.2.0-py3-none-any.whl \
  --wheelhouse-dir <release_dir>/wheelhouse \
  --json

# 4. Run isolated Ascend cluster verification (RFC 5737 example IP + isolated --host-state-dir)
mindie-agent host add <ascend-host> --host 192.0.2.10 --port 22 --user <ssh_user> --machine-type A3 --json
TMPDIR=/tmp/mindie-verify-ascend python3 scripts/verify_host_surface.py \
  --profile ascend \
  --wheel <release_dir>/mindie_agent-0.2.0-py3-none-any.whl \
  --corpora ./corpora \
  --remote-host <ascend-host> \
  --host-state-dir /tmp/mindie-verify-ascend/hq \
  --json

# 5. Preview or execute the end-to-end live cluster verification suite
python3 scripts/patrol/run_live_patrol.py \
  --dry-run --target-tag HEAD --groups codex,dsh --suite all \
  --concurrency auto --remote-host <ascend-host>
```

### Release Verification Sign-Off Checklist

1. `scripts/verify_host_surface.py --profile <p> --json` exits `0` across `mac`, `wsl2`, `win11`, and `ascend` with `"ok": true`, `"failed": 0`, and `"temp_cleaned": true`.
2. `mindie-agent doctor --json` exits `0`, reporting stock unconfigured host profiles cleanly as `not_installed` with zero SQLite files created on disk.
3. Remote Ascend nodes have `0` leftover test processes and `0` leftover `/tmp/mindie-verify-*` or `/tmp/mindie-qa-*` scratch directories.
4. All repository static gates (`check_docs_and_agents.py`, `pre_gate_check.py --full`, `check_arch_governance.py`, and `check_oss_release_redteam.py`) pass with `0` violations.
