# Gate-2 / Gate-3 Lean Serving Verification Guide

Local microbenches prove mechanism; fast serving probes filter losers in 2 minutes; full multi-wave sweeps and accuracy sign-off run ONLY for real winners. Keep verification fast, honest, and free of self-invented bureaucracy.

## 1. Hard Funnel: Gate-2 Fast Probe -> Gate-3 Winners-Only Sweep
- **Gate 2 — Fast End-State SLO-Boundary Serving Probe (MANDATORY before multi-round sweeps)**:
  - Before running any multi-concurrency or multi-wave sweep, run **ONE fast probe at `C = C_base` on the active target End-State config (`work/ENDSTATE.md`)** (short wave / fast step-time check, ~1–2 min) via automatic `lease run`, rather than evaluating end-state patches on a lower-ceiling fallback topology unless a verified blocker reopened topology.
  - **No real step-time, TPOT, or throughput gain at `C = C_base` -> STOP immediately; NEVER waste NPU time on multi-C / multi-wave sweeps!**
- **Batch-and-Gate for large `M_fit`**:
  - When `M_fit` spans many dies/nodes, filter kernel/code patches via Gate-1 Tier-0 microbenches first (`mindie-agent guide show replay`), merge compatible winners into one candidate bundle, and test them together inside one bounded `lease run` / `lease gang` window rather than rebooting the full model for every minor patch.
- **Gate 3 — Mid-Wave Lean Freeze vs Final Sign-Off (Winners & Final Bundle ONLY)**:
  - **Mid-campaign wave freeze**: run **one** concise 2-wave SLO sanity check (`N >= 2 * C`, disjoint slices, warmup `>= 8` tokens) + fast accuracy check, then **immediately re-profile the new wave winner** (`mindie-agent guide show profile`) and feed shifted bottlenecks into Wave $k+1$. Do NOT burn 60+ minutes running 15–20 redundant full-machine endurance sweeps mid-campaign while `achieved / ceiling` still has large headroom!
  - **Final sign-off**: run full multi-wave steady-state sweep (`N >= 2 * C`) + Binary-Search `C_max` (whenever highest PASS and lowest FAIL differ by >10%) + untouched `acc_holdout` **once** on the final winning bundle.

## 2. User-SLO-Only & Fast Practical Accuracy Rules
- Hold **weights, precision, tokenizer, workload geometry, and SKU** fixed (unless authorized). Record exact diff (`applied_diff.patch` + SHA-256), OPP/library overlays, isolated compile cache keys, and exact launch argv + env.
- Never measure serving throughput with `--profile` enabled.
- **Enforce ONLY the user's stated SLO constraints** (`0` errors, `0` preemptions, exact user latency/throughput thresholds, `/metrics` physical work proof matching target prefix hit and output tokens). **NEVER invent extra undocumented SLO gates** (for example, do NOT penalize MTP/speculative multi-token burst arrival intervals against a per-token TPOT threshold!).
- **Fast Practical Accuracy & Zero-Degeneration Check (NO 30–45 min `N=400 × 128k` mid-search rituals!)**:
  - **During iteration**: run a **fast short-context benchmark slice** (e.g., 64–128 questions, ~30–60s) to catch math/logic corruption + a **small target-length long-context sanity slice** (16–32 questions, ~1–2 min) to catch long-KV / prefix-cache / sparse-attention bugs.
  - **Final sign-off (`acc_holdout`)**: run one untouched final test split ONLY on the final combined winner (shard across replicas when `available_dies >= 2 * M_fit`).
  - **Statistical non-inferiority & zero degeneration**: accept normal small-sample floating-point/sampling variance (no uncalibrated "zero-question flip" rule on noisy reasoning sets), while hard-failing **repetition loops, garbled/corrupt text, or abnormal empty completions**.

## 3. Confirm Real Execution, Diff Audit & Combining Winners
- Confirm from `server.log` and `/proc/$PID/maps` (for custom OPP/`.so` overlays) that every patch loaded and executed without silent fallback.
- **Concise diff audit**: inspect the combined diff before sign-off (no answer caching, no skipped layers/attention/MoE work, no silent precision downgrade).
- Combine non-conflicting winners into one reproducible bundle, run Gate-3 final `M_target` sign-off, and report one clear comparison table.

## 4. Automatic Lease, Compare & Experiment Ledger Commands
- **Automatic task-scoped leases (`lease run` / `lease run --background` primary — remote subreaper auto-heartbeats every 30s for multi-hour jobs and auto-releases on exit/stop; crash-recovery heartbeat TTL capped at `<= 600s`)**:
  - Run managed NPU job (auto-acquire + auto-heartbeat + auto-release; add `--background` for servers/2h+ jobs; pass `--count "$slots"` OR `--devices "$devices"`): `mindie-agent lease run "$host" --count "$slots" --service-port auto --timeout "$seconds" --json -- bash "$launch" "$run_id"`.
  - 0-NPU build slot (waits until build exit by default; add `--background` only to detach): `mindie-agent lease compile "$host" --slots 1 --wait 120 --json -- bash "$build"`.
  - Multi-node / PD gang reservation (`<= 600s` TTL): `mindie-agent lease gang --hosts "$hosts" --count "$slots" --topology multi_node_roce --json`.
  - Read-only queue status: `mindie-agent lease status "$host" --json`.
  - For a manual capture (TTL up to 600 s), save the output of `mindie-agent lease acquire "$host" --count "$slots" --service-port auto --wait 60 --json` to `lease.json`. Run the executable replay with `mindie-agent profiler capture --lease-file lease.json -- bash "$replay"`. Release the lease with `mindie-agent lease release "$lease_id" --json` even if the capture fails.
- **Comparison**: `mindie-agent profiler compare --target "$data_host" "$log_a" "$log_b" --request-kind "$kind" --output "$comparison"` or `mindie-agent profiler compare --target "$data_host" "$before" "$after" --diff-mode strict --output "$comparison"`.
- **Multi-island search journal & Red-Team Critic (`exp journal`)**:
  - Track islands & falsifiable premises (`--layer` in `framework|kernel|lower_layer`; only empirically measured `supported`/`pruned` nodes count as explored): `mindie-agent exp journal add --campaign "$campaign" --node "$node" --island "$island" --layer framework --hypothesis "$hyp" --premise "$premise" --json` (update via `exp journal update`).
  - Auto-reopen pruned islands when empirical facts overturn an assumption: `mindie-agent exp journal invalidate --campaign "$campaign" --premise "$premise" --reason "$fact" --json`.
  - Check 3-layer empirical coverage, tunnel-vision alerts, ceiling-ratio progress & stopping blockers (`--ceiling-target-ratio 0.65` default): `mindie-agent exp journal frontier --campaign "$campaign" --json`.
  - Record independent Red-Team Critic sign-off with measured ceiling ratio and latest profile wave before concluding: `mindie-agent exp journal critic --campaign "$campaign" --verdict stop_converged --achieved-ceiling-ratio "$ratio" --profile-wave 2 --summary "$review" --json` (or `--verdict continue --gap "$gap" --summary "$review"` / `--verdict stop_budget --achieved-ceiling-ratio "$ratio" --gap "$backlog" --summary "$review"`).
- **Experiment ledger (`mindie-bench-pr-ab/1` via `--pr-ab-file`)**: `mindie-agent exp init --campaign "$campaign" --goal "$goal" --metric-name "$metric" --unit "$unit" --direction maximize --min-speedup "$ratio" --json`, `mindie-agent exp propose --campaign "$campaign" --repo "$repo" --config-key "$key" --hypothesis "$hypothesis" --json`, `mindie-agent exp gate --campaign "$campaign" --exp-id "$exp_id" --slots "$slots" --duration-seconds "$seconds" --json`, `mindie-agent exp record --campaign "$campaign" --exp-id "$exp_id" --evidence-file "$evidence" --json`, `mindie-agent exp verify --campaign "$campaign" --exp-id "$exp_id" --json`, and `mindie-agent exp status --campaign "$campaign" --json`.
