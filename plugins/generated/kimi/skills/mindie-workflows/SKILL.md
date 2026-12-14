---
name: mindie-workflows
description: On-demand resumable Ascend NPU workflows (profile-capture, calibrate-stack, model-advisor, model-ceiling) with causal simulation alignment, auto-offload routing, zero-write observability, crash resumption, and opt-in MCP workflow surface.
---

# MindIE-Agent Resumable Workflows (On-Demand Skill)

Each agent binds `MINDIE_TASK_TARGET` on the coordinator to its task server or host/container. Invoke the installed CLI on the coordinator for stages with remote placement, including Profiler analysis. Verify the actual host. Keep companion CPU work, Sim, modeling and retries there. For stages without placement support run the command inside the task server's checkout. Unbound `auto` can choose local execution. Never retry heavy work on the workstation.

In a team, designate one operator to start or resume a workflow. Let the workflow acquire its own lease when supported. Avoid an outer lease for the same devices. Independent reviewers use existing artifacts and read-only status or inspect commands. Request any new run from the coordinator.

> Resident prompt cost: **0 tokens** (load this skill only when running or resuming multi-stage Ascend NPU capture, calibration, deployment sizing, or ceiling analysis workflows). All campaign state lives under `$MINDIE_DATA_HOME/campaigns/<campaign_id>/` (override via `--state-dir`); installed package `_data/` is strictly immutable.

## 1. Four Resumable Workflows (CLI-First: `mindie[-agent] workflow ... --json`)

1. **Profiling Capture (`profile-capture`)**
   - Offline `msprof`, `framework_torch_npu`, CANN 9.x `cann9_mspti_fast` / `cann9_aclprof_deep`, and `online_http` (`/start_profile`..`/stop_profile`) sweeps with monotone OOM-dominance pruning, campaign/attempt-isolated trace directories, and Zero-Raw-Pull post-capture anomaly analysis.
   - For a single decode wave, see `mindie-optimize` for the streaming trigger. An `online_http` sweep assumes the caller maintains traffic. On supported vLLM workers, use `capture.online_http.delay_iterations` and `max_iterations` for a bounded start. Check the resulting DB with `mindie profiler inventory --phases --root "$trace"` on its host.
   - Mode-specific inputs (`--command` for `msprof`/`framework_torch_npu`, `--endpoint` for `online_http`) are validated upfront, including under `--dry-run`.
   - Example:
     `mindie workflow profile-capture --mode msprof --target <alias> --command "<cmd>" --shapes "1x1024,4x2048" --max-failures 3 --json`
   - Declarative spec:
     `mindie workflow profile-capture --spec capture.yaml --dry-run --json`

2. **Silicon Stack Calibration (`calibrate-stack`)**
   - Full 5-stage resumable `Framework x CANN x SKU` pipeline: Stage 1 `env_abi` (Env/ABI fingerprint) -> Stage 2 `l0_curves` (L0 operator curves) -> Stage 3 `hccl_fabric` (HCCL collective fabric) -> Stage 4 optional 1-layer subgraph capture -> Stage 5 `sim_reconcile` (CPU-only `sim` baseline parity diff).
   - Remote `--host <alias>` dispatches Stages 1-3 cleanly to the remote Ascend host under an acquired NPU lease and publishes `phase_b_sim_aligned` user-space `calibration_bundle.v1.json` + `sim_overlay/resource_services.json` + `< 64 KiB` `diff_report.md` under `$MINDIE_DATA_HOME/calibrations/<stack_fp>/` (or `--out <dir>`, zero `_data/` writes).
   - Example:
     `mindie workflow calibrate-stack --framework vllm-ascend@0.11 --cann 9.1 --sku Ascend910_9392 --host <alias> --profile standard --out ./cal_bundle --json`
   - Resume Stage 5 parity diff without re-running Stages 1-3:
     `mindie workflow calibrate-stack --campaign-id <id> --resume --from-stage sim_reconcile --json`

3. **Zero-Tensor-I/O Model Advisor (`model-advisor`)**
   - Pure-CPU (zero device context, 0 NPU leases) 8-byte `.safetensors` header scanner (local or 1-RTT SSH `< 200 KiB` wire transfer even on 671B MoE checkpoints) producing `model_blueprint.v1.json`, exact per-rank HBM attribution (`<= 0.90` filter), causal `sim` ranking with automatic `$MINDIE_DATA_HOME/calibrations/` discovery (`--calibration-bundle`, `--no-auto-calibration`, `--allow-cross-sku-overlay`, `--deployment-mode`), and normalized version-annotated `vllm-ascend` / `MindIE-LLM` / `SGLang` launch sheets.
   - Supports smart CPU-only auto-offload (`--target auto|local|<alias>`, `--force-local`) and fast `--analytical-only` / `--analytical-preview` mode.
   - Example:
     `mindie workflow model-advisor --model <alias>:/models/qwen3 --sku Ascend910_9392 --num-cards 8 --max-model-len 32768 --deployment-mode colocated --stack vllm-ascend --out ./advisor --json`
   - Pass `--sku-memory-gb <GiB>` to override per-die HBM capacity for custom SKUs.

4. **Theoretical Ceiling & SLA/PD Pareto (`model-ceiling`)**
   - Pure-CPU (zero device context, 0 NPU leases) multi-SKU / multi-SLA / colocated & PD-disaggregation Pareto solver with 4D efficiency breakdown, automatic calibration bundle discovery (`--calibration-bundle <path>` or `--no-auto-calibration`), and smart CPU-only auto-offload (`--target auto|local|<alias>`, `--force-local`).
   - Harmonized flags across advisor & ceiling: `--num-devices`/`--num-cards`, `--kv-cache-dtype`/`--kv-dtype`, `--analytical-preview`/`--analytical-only`, `--out`/`--output`, `--campaign-id`/`--campaign`.
   - Example:
     `mindie workflow model-ceiling --model <model_dir|blueprint.json|catalog_id> --skus Ascend910B4,Ascend910_9392 --out ./ceiling --json`
   - Read the structured `tiered_optimization_ladder` from L1 through L5, `codesign_opportunities`, `kernel_actions` in `agent_brief.json`, and `ceiling_report.v1.json` when available. Synthesize a recommendation from the measured or modeled latency deltas, critical-path exposure, HBM traffic, launch count, SRAM proofs, and SLA and capacity limits. Explain which changes compose, which assumptions still need verification, and what measurement would resolve them.
   - Cross-SKU bundle mismatches fail closed with exit `2` (`CALIBRATION_SKU_MISMATCH`) unless `--allow-cross-sku-overlay` is passed (stamping `user-calibrated-bundle-cross-sku-warning`). Pass explicit `--analytical-preview` / `--analytical-only` for fast analytical roofline lower bounds without full causal simulation.

## 2. Surfaces: CLI-First Primary & Opt-In MCP (`--surface workflow`)

- **CLI-First (Recommended for Long Campaigns)**: Run `mindie[-agent] workflow ... --json` directly (`< 25 ms` cold start, zero local daemon, safe across multi-hour NPU sweeps without MCP request watchdog timeouts).
- **Opt-In MCP (`--surface workflow`)**: Launch `mindie-agent mcp serve --surface workflow` to expose 1 compact `mindie_workflow` tool (`<= 450 B`, zero `_meta`, async non-blocking handle). Default `--surface all` stays strictly at `+0 B` workflow overhead (`11` resident tools).

## 3. Zero-Write Observability & Resumable Lifecycle

`status`, `list`, `inspect`, `--dry-run`, `--schema`, and `--help` perform **0 disk writes** (never creating directories, SQLite files, or spill files).

| Subcommand | Write Class | Purpose |
| --- | --- | --- |
| `workflow list [--workflow-type ...] [--state ...] [--limit N] --json` | **Zero-Write** | List campaigns with progress counts and states |
| `workflow status <campaign_id> --json` | **Zero-Write** | Compact `< 64 KiB` summary, counts, and resume/reconcile commands |
| `workflow inspect <campaign_id> [--unit <id>] [--stage <id>] [--failed-only] --json` | **Zero-Write** | Inspect stages, work units, attempts, idempotency keys, and artifacts |
| `workflow resume <campaign_id> [--retry-failed] [--from-stage <stage>] [--max-failures N] --json` | Resumable | Resume by persisted `workflow_type`; cached `SUCCEEDED` units run **0** extra times |
| `workflow reconcile <campaign_id> --unit <id> --resolved <succeeded\|retryable\|terminal> --evidence "<text>" --json` | Audit Write | Resolve an `UNKNOWN_EXTERNAL` unit with verified external evidence |
| `workflow abort <campaign_id> [--reason "<text>"] --json` | Control Write | Cooperatively signal running campaigns to stop cleanly and mark `ABORTED` while preserving receipts |

## 4. Structured Exit Codes & External Honesty Rules

- **Standard Exit Codes**: `0` OK (or clean `--dry-run`), `1` internal runtime error, `2` usage/validation/`CALIBRATION_SKU_MISMATCH`/`CAMPAIGN_NOT_FOUND`/`HEAVY_LOCAL_WORKLOAD_GUARD`, `3` partial/retryable stopped (`--max-failures`), `4` terminal failure, `10` precondition/engine unavailable (`SIM_ENGINE_UNAVAILABLE`, `REMOTE_PYTHON_TOO_OLD`, DrvFS), `11` `LOCK_DEFERRED` lock busy OR `UNKNOWN_EXTERNAL` awaiting reconciliation, `130` `SIGINT`/`SIGTERM` clean checkpoint saved.
- **No Blind Retry on `UNKNOWN_EXTERNAL` (Exit `11`)**: Ambiguous post-dispatch remote/HTTP timeouts halt immediately (`outcome="unknown"`, `effect_state="unknown"`, `retryable=false`). Inspect remote job/server state first, run `workflow reconcile <id> --unit <u> --resolved <state> --evidence "..."`, then run `workflow resume <id> --retry-failed`.
- **Discoverability**: Run `mindie workflow --schema` or `mindie workflow <subcommand> --schema` for zero-I/O `mindie-cli-schema/1` option manifests. All `--json` errors emit a single `mindie.result/1` JSON line on stdout with empty stderr.
