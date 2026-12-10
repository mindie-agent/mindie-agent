---
name: mindie-sim-incremental-closure
description: Plan, collect, and audit scoped MindIE Simulator Stage E evidence when an upstream revision, hardware SKU, or quantization recipe changes.
---

# Incremental simulator closure

1. Compare local pin metadata with `python3 scripts/dev/detect_upstream_delta.py --manifest pin.json --json`. Supply `stack_pin`, `revision`, `cann_version`, `hardware_sku`, and `quant_class` from the upstream release and target environment.
2. Validate and copy lightweight Hugging Face snapshots with `python3 scripts/dev/sync_lightweight_configs.py --source ./checkpoint --dest ./snapshot --dry-run --json`. Remove `--dry-run` to publish validated files.
3. Inspect the locked identity and suggested probe with `python3 scripts/dev/solve_minimal_dummy_delta.py --model glm-5.3-flash --hardware Ascend910_9382 --quant bf16_glm --json`. Use `--gap-report` for an `OnboardingGapLedger`.
4. Collect scoped clean and out-of-distribution evidence on a leased A3 or A5 NPU. Include the exact workload scope, checkpoint fingerprint, stack and CANN pin, clean and OOD sample counts, APE maxima, clock basis, metric, receipt ID, and non-zero receipt signature digest. The maximum APE limits are 6% clean and 12% OOD.
5. Stage the updated ledger with `python3 scripts/dev/ingest_truth_pool.py --receipt receipt.json --out candidate-ledger.json`. Audit it with `python3 scripts/ci/sim/weekly_track_audit.py --ledger candidate-ledger.json --json` before publishing.
6. Run the Stage E `live_npu` tests with `MINDIE_LIVE_NPU=1` on the assigned dies via `scripts/ci/run_live_npu_pytest.py`. Keep each test under 90 seconds.

Plane 1 defaults to `CERTIFIED_SHIPPING` and requires a scoped match in the sealed ledger. Use `UNCERTIFIED_STRUCTURAL_PROBE` explicitly while gathering evidence. Plane 2 uses `ideal-target` and emits `THEORETICAL_UPPER_BOUND` provenance. Compare both paths with `mindie sim headroom` on the same workload. Plane 3 records onboarding gaps with `DIAGNOSTIC_UNSEALED` provenance. Execution and export reject those records.
