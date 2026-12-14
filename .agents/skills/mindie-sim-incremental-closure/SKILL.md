---
name: mindie-sim-incremental-closure
description: Plan, collect, and audit scoped MindIE Simulator Stage E evidence when an upstream revision, hardware SKU, or quantization recipe changes.
---

# Incremental simulator closure

Each agent runs all Sim commands and heavy checks in its task server's checkout. Verify the actual execution host and preserve the assignment across retries. If dispatch fails, use an authorized compatible server or report the blocker. Never fall back to the workstation. Use the assigned hardware for target-specific evidence.

1. Compare pin metadata with `python3 scripts/dev/detect_upstream_delta.py --manifest pin.json --json`. Supply `stack_pin`, `revision`, `cann_version`, `hardware_sku`, and `quant_class` from the upstream release and target environment.
2. Validate and copy lightweight Hugging Face snapshots with `python3 scripts/dev/sync_lightweight_configs.py --source ./checkpoint --dest ./snapshot --dry-run --json`. Remove `--dry-run` to publish validated files.
3. Inspect the locked identity and suggested probe with `python3 scripts/dev/solve_minimal_dummy_delta.py --model glm-5.3-flash --hardware Ascend910_9382 --quant bf16_glm --json`. Use `--gap-report` for an `OnboardingGapLedger`.
4. Collect scoped clean and out-of-distribution evidence on a leased A3 or A5 NPU. Include the exact workload scope, checkpoint fingerprint, stack and CANN pin, clean and OOD sample counts, APE maxima, clock basis, metric, receipt ID, and non-zero receipt signature digest. The maximum APE limits are 6% clean and 12% OOD.
5. Stage the updated ledger with `python3 scripts/dev/ingest_truth_pool.py --receipt receipt.json --out candidate-ledger.json`. Audit it with `python3 scripts/ci/sim/weekly_track_audit.py --ledger candidate-ledger.json --json` before publishing.
6. Run the Stage E `live_npu` tests with `MINDIE_LIVE_NPU=1` on the assigned dies via `scripts/ci/run_live_npu_pytest.py`. Keep each test under 90 seconds.

Plane 1 defaults to `CERTIFIED_SHIPPING` and requires a scoped match in the sealed ledger. Use `UNCERTIFIED_STRUCTURAL_PROBE` explicitly while gathering evidence. Plane 2 uses `ideal-target` and emits `THEORETICAL_UPPER_BOUND` provenance. Compare both paths with `mindie sim headroom` on the same workload. Plane 3 records onboarding gaps with `DIAGNOSTIC_UNSEALED` provenance. Execution and export reject those records.

## Developing mechanisms and checking a truth pool

Keep device calibration, structural alignment and accuracy review separate. Pin the actual SoC, stack revision, CANN release, dtype and measurement clock. For device-only experiments record raw sample counts, untrimmed dispersion and the exact transfer or computation scope. An asynchronous graph replay, an eager Python submission and a blocking host sync measure different things. Preserve unsupported or noisy cells as unmeasured. Use the per-SKU primitive sealer and check the resulting asset inventory with `python3 scripts/ci/check_data_sha256.py`.

An implementation worker may read source schedules, independent device microbenchmarks and structural differences. Keep business timing, raw oracle files and timing diagnostics with the reviewer. With a runner supporting `--blind`, enable it and write each run to a distinct path. Compare a subset with a reference generated with the same selectors. Never use the full reference to score a subset.

```bash
python3 scripts/dev/audit_sim_truth_pool.py "$candidate" --baseline "$reference"
```

The structural view distinguishes successful execution from exact ordered parity. Use the same profiler ingest and launch expansion as `scripts/dev/audit_stage_e_launch_parity.py`. Diagnose missing or extra rows, dtype and shape errors and stream changes before accepting timing for that scope. Independent mechanism work can continue while another scope is blocked.

For reviewer-only diagnostics use `--timing`. The timing population consists of successful TS entries, including structurally imperfect cases. Track the target interval and forward-only cases separately from step timing. Report coverage, signed error, median and p90 APE and non-cancelling operator work error. Exclude STR and NGP from timing denominators. Do not convert missing durations to zero. For the fixed 2,964-entry campaign use `--baseline "$reference" --timing --require-full` alongside the full structural regression diff. This review does not authorize a shipping-ledger entry. Shipping still requires the scoped clean and OOD evidence above.
