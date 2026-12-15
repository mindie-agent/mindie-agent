# Full-Serving & Scale-Adaptive Verification Guide

Local microbench and proxy speedups prove mechanism, NOT end-to-end serving gain. Only matched full-model serving runs under the user's exact SLOs with held-out accuracy verification prove deployment speedup.

## 1. Scale-Adaptive Verification Tiers (`M_fit` vs `M_target`)
Choose the right verification strategy based on `M_fit` (minimum topology holding full weights) and `M_target` (target deployment scale):
- **Single-die `M_fit` (e.g., 1 die holds full weights) on multi-die hosts**:
  - Screen individual winners on 1 die, then **shard accuracy & blind holdout across all available replicas in parallel** (`available_dies / M_fit`× speedup — never run a 400-sample holdout serially on 1 die while 7 dies sit idle!).
- **Multi-die / Multi-node `M_fit` (e.g., 671B / 1T+ models requiring 1–4+ nodes to hold full weights)**:
  - **Batch-and-Gate**: do NOT acquire a full multi-node `lease gang` separately for every minor candidate. Filter candidates cheaply at Tier 0/1 first (`mindie-agent guide show replay`), merge compatible winners into a candidate batch, and verify them together inside one shared `mindie-agent lease gang` window!
  - **Two-Stage Accuracy Gate**: run a fast small-sample full-model probe first (e.g., 32–64 questions or paired logits/KL check) to fail fast on any accuracy regression before spending multi-node time on the full blind holdout.
- **Binary-Search `C_max` at the SLO Boundary (Tier 3 `M_target`)**:
  - When searching maximum SLO-passing concurrency `C_max`, if the gap between highest PASS and lowest FAIL exceeds 10% (e.g., `C=320` PASS with 5 ms margin vs `C=384` FAIL), test the midpoint (`C=352`) rather than leaving free throughput on the table!

## 2. Fair SLO-Constrained A/B Comparison Rules
- Hold **model weights, quantization/precision, tokenizer, workload geometry, SLO constraints, and hardware SKU** strictly fixed (unless explicitly authorized).
- Record **exact applied diff (`applied_diff.patch` + SHA-256)**, **custom OPP / library overlays**, **isolated compile cache keys**, and **exact launch argv + env**.
- Never measure serving performance with `--profile` enabled.
- Use **strictly disjoint request slices** between baseline and candidate waves (unique suffixes beyond the target shared prefix) and warmup/prime `>= 8` tokens.
- Report **all metrics together**:
  - **Primary throughput**: aggregate & per-die output `tok/s` (and total `tok/s`) at `C_max` passing **all** user SLOs with `0` errors and `0` preemptions.
  - **Latency distribution**: `TTFT` and `TPOT` (`mean`, `p50`, `p90`, `p95`, `p99`) against every SLO threshold.
  - **Physical work verification (from `/metrics`)**: actual prefix cache hit ratio matching workload spec, actual output tokens, KV utilization, preemption count (`== 0`), and speculative acceptance rate (if enabled).
  - **Accuracy**: dev validation during iteration + **independent blind holdout split (`acc_holdout`)** for final sign-off — zero unexplained regressions!

## 3. Confirm Real Execution, Zero Cheating & Combining Winners
- Verify from `server.log`, `/proc/$PID/maps` (for custom OPP/`.so` overlays), and startup metadata that every patch actually loaded and executed (no silent fallback, no unexpected eager fallback disabling graph capture).
- **Zero-cheat diff audit**: audit every line of the combined diff before sign-off (no prompt/dataset shortcuts, no skipped attention/MoE/norm work, no silent precision downgrade, no dev/holdout leakage).
- Never sum isolated speedups arithmetically: merge all winning non-conflicting changes into one reproducible bundle, run full `M_target` SLO + blind holdout verification, release all leases cleanly, and deliver a complete comparison table + SHA-256 checksums + launch scripts.

## 4. MindIE Lease, Compare & Experiment Ledger Commands
- **Scheduling (single-host, compile, multi-node/PD)**:
  - Compact queue view: `mindie-agent lease status "$host" --json` (add `--all` for history).
  - Acquire with buddy placement & conflict-free ports: `mindie-agent lease acquire "$host" --count "$slots" --service-port auto --wait 60 --json`.
  - Managed run: `mindie-agent lease run "$host" --devices "$devices" --count "$slots" --service-port auto --timeout "$seconds" --json -- bash "$launch" "$run_id"`.
  - 0-NPU build slot: `mindie-agent lease compile "$host" --slots 1 --wait 120 --json -- bash "$build"`.
  - Multi-node / PD gang: `mindie-agent lease gang --hosts "$hosts" --count "$slots" --topology multi_node_roce --json`.
  - Profile under lease: `mindie profiler capture --lease-file lease.json -- "$replay"`.
  - Release: `mindie-agent lease release "$lease_id" --json`.
- **Comparison**: `mindie-agent profiler compare --target "$data_host" "$log_a" "$log_b" --request-kind "$kind" --output "$comparison"` or `mindie-agent profiler compare --target "$data_host" "$before" "$after" --diff-mode strict --output "$comparison"`.
- **Experiment ledger (`mindie-bench-pr-ab/1` via `--pr-ab-file`)**: `mindie-agent exp init --campaign "$campaign" --goal "$goal" --metric-name "$metric" --unit "$unit" --direction maximize --min-speedup "$ratio" --json`, `mindie-agent exp propose --campaign "$campaign" --repo "$repo" --config-key "$key" --hypothesis "$hypothesis" --json`, `mindie-agent exp gate --campaign "$campaign" --exp-id "$exp_id" --slots "$slots" --duration-seconds "$seconds" --json`, `mindie-agent exp record --campaign "$campaign" --exp-id "$exp_id" --evidence-file "$evidence" --json`, `mindie-agent exp verify --campaign "$campaign" --exp-id "$exp_id" --json`, and `mindie-agent exp status --campaign "$campaign" --json`.
