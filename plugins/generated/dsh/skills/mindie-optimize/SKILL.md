---
name: mindie-optimize
description: On-demand Ascend NPU performance optimization workflow combining kb_query(reference), optional simulation screening receipts, NPU leases, paired AB/BA profiling, and the mindie-agent exp ledger.
---

# MindIE-Agent Optimization Workflow (On-Demand Skill)

> Resident prompt cost: **0 tokens** (load this skill only when executing an Ascend NPU performance optimization or tuning campaign). All experiment state lives in `mindie-agent exp` (`exp-ledger.sqlite3` + `PROGRESS.md`); zero resident MCP tools and zero hardcoded Python tuning state machines.

## 1. Closed-Loop Scientific Workflow

1. **Cross-Framework Reference Lookup**
   - Query prior Ascend/vLLM-Ascend/MindIE tuning knowledge first via `kb_query(query=..., intent="reference")` and pull full details on demand via `kb_explain(refs=[...])`.
   - Honor `ready_to_apply=false`: verify hardware SKU (A2 / A3 dual-Die / A5), CANN version, deployment mode (`colocated` / `pd_disaggregated` / `pd_prefill` / `pd_decode`), and real workload bottlenecks before copying any optimization knob.

2. **Initialize Campaign**
   - Initialize once:
     `mindie-agent exp init --campaign <id> --goal "<goal>" --direction maximize|minimize --min-speedup 1.05 --max-runs <N> --max-card-seconds <S> --json`
   - If a `sim-screen-result/1` receipt already exists, import it before proposing candidates. `exp screen-import` also accepts receipts wrapped in `mindie.result/1`.
     `mindie-agent exp screen-import --campaign <id> --screen-file sim-screen-result.json --json`
   - Proceed to `exp propose` and `exp gate` with or without a screening receipt.

3. **Pre-Submission Gate (Zero Wasted NPU Burn)**
   - Preview fingerprint and dedup status:
     `mindie-agent exp propose --campaign <id> --repo <path> --config-key <key> --hypothesis "<statement>" --json`
   - Enforce the hard pre-device gate before leasing NPUs:
     `mindie-agent exp gate --campaign <id> --repo <path> --config-key <key> --json`
   - Exit `0` (`submit`) proceeds; exit `3` (`duplicate`, `screened_out`, or `budget_exhausted`) stops before device burn.

4. **Physical NPU Lease & Zero-Raw-Pull Paired AB/BA Measurement**
   - Acquire an exclusive hardware lease (`--lease-file` natively unwraps `mindie.result/1` stdout directly):
     `mindie-agent lease acquire <alias> --count <N> --json > lease.json`
   - Run the paired measurement synchronously in the environment holding the leased devices. The command writes the result file before returning.
     - `mindie-agent profiler bench pr-ab --repo <path> --base <base-ref> --candidate <candidate-ref> --overlay-id <id> --lease-file lease.json --trial-cmd "<cmd>" --out /tmp/pr-ab-result.json`
     - Or run `mindie profiler capture --lease-file lease.json --target <alias> --cards <N> --exp <exp-id> -- <cmd>` followed by `mindie-agent profiler compare ... --json > compare.json` (`exp record --compare-file` also unwraps `mindie.result/1` directly).
   - Release the hardware lease promptly once measurement finishes:
     `mindie-agent lease release <lease_id> --json`

5. **Commit Verdict & Check Stagnation**
   - Commit paired evidence + verified `.so` SHA-256 proofs (`--pr-ab-file` and `--compare-file` accept both raw JSON and `mindie.result/1` envelopes):
     `mindie-agent exp record --campaign <id> --exp-id <exp-id> --evidence-file evidence.json --pr-ab-file /tmp/pr-ab-result.json --loaded-so <path>:<sha256> --json`
   - Check best supported candidate, remaining budget, and model-free stagnation verdict (`<5 ms`):
     `mindie-agent exp status --campaign <id> --json`
   - Export audit trails anytime:
     `mindie-agent exp export --campaign <id> --format jsonl --output ledger.jsonl`

- Read the structured `tiered_optimization_ladder` from L1 through L5, `codesign_opportunities`, `kernel_actions` in `agent_brief.json`, and `ceiling_report.v1.json` when available. Synthesize a recommendation from the measured or modeled latency deltas, critical-path exposure, HBM traffic, launch count, SRAM proofs, and SLA and capacity limits. Explain which changes compose, which assumptions still need verification, and what measurement would resolve them.

## 2. Non-Negotiable Scientific Guardrails

- **Fingerprint & Native Library Integrity**: Never fabricate all-zero `source_digest` or `loaded_so_sha256`; every native `.so` proof must be a real non-zero 64-hex SHA-256 and runtime env vars pass `core.redact.redact_local` allowlisting.
- **No Unmeasured Composite Speedup Multiplication**: Never multiply speedups of independent parent experiments (`estimated_by_product=True` or missing/reused `joint_measurement_digest` raises `UnmeasuredCompositeSpeedupError`). Always run a fresh joint AB/BA measurement on the combined patch.
- **4-Stage Funnel Discipline**:
  - Gate 1: Compilation (`compile_ok`) & correctness/generalization (`oracle_passed`, `hidden_input_summary.generalization_ok`).
  - Gate 2: Measurement validity (no thermal throttling, completed status, distinct `source_digest != baseline_source_digest`, balanced AB/BA order).
  - Gate 3: Ablation retention (`ablation_retained`), zero guard-workload regression, workspace hygiene.
  - Gate 4: Paired median speedup vs `noise_margin` and conservative lower bound `ci_lower_ratio >= 1.0`.
- **Screening Evidence**. Infrastructure errors in imported receipts leave candidates `pending` and `exp gate` shows a reminder. Mechanistic or HBM infeasibility (`infra_error_reason IS NULL`) sets `screened_out`.
- **Infra vs Algorithmic Fault Separation**: SSH errors, OOM collisions, thermal throttling, timeouts, and compile failures increment `infra_failure_count` (`repair_execution_conditions` -> `repair_environment`) and **never** increment algorithmic stagnation. Pivot optimization direction (`algorithmic_stagnation=True`) only after `>=3` consecutive **distinct** `source_digest` refutations without new observations or divergent-layer discoveries.

## 3. Vertical Algorithm Recipe Index (Knowledge-Driven)

Keep all vertical algorithm recipes in `mindie-corpora` rather than hardcoding state machines in Python. Fetch on demand before designing hypotheses:

| Optimization Family | On-Demand Knowledge Query (`kb_query(..., intent="reference")`) | Primary Verification Path |
| --- | --- | --- |
| **DFlash2 Speculative Decoding** | `"DFlash2 speculative decoding draft acceptance Ascend vllm-ascend"` | `exp gate` → `profiler bench pr-ab` → `exp record` |
| **ACLGraph / Superkernel / Launch Floor** | `"aclgraph sq-budget superkernel launch floor Ascend"` | `profiler aclgraph` -> `profiler bench pr-ab` -> `exp record` |
| **EP/TP/SP/PD Disaggregation & MoE** | `"DeepSeek MoE EP PD disaggregated Ascend A2 A3"` | `exp screen-import` if a receipt exists, then `exp gate` |
| **HBM / KV-Cache & Memory Attribution** | `"HBM KV cache memory attribution safetensors Ascend"` | `profiler memory attribute` → `exp gate` |
| **Precision & Divergent Layer Localization** | `"precision divergent layer localization Ascend NPU"` | `dbg compare-traces` -> record `divergent_layer_identified=true` |
