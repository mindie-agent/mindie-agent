# Profiler Guide — Extract Real Hotspots, Shapes & Call Sites

Run Profiler on the data host (never pull raw `.db` files to the workstation). Check `command -v mindie-agent` on the host; when running inside the target host itself, omit `--target`.

## 1. Fast Inventory (Start Here, ~5–15s)

```bash
# Inspect phases, top kernel variants (shapes/dtypes/layouts) and repeated small-op chains:
mindie-agent profiler inventory --root "$TRACE_DIR" --phases --decode-requests "$TIMINGS_DIR" --timeout-s 60 --json
```
- If `--decode-requests` fails timing validation, record the reason and re-run without `--decode-requests` to inspect `phase_preview` / `ranks[].intervals`.
- Read `top_variants` (groups calls by input geometry) **and** `repeated_sequences` (exposes repeated tiny-kernel chains hidden by total duration).
- **Capture BOTH prefill/mixed AND steady decode**: on long-context workloads (even at 90–95%+ prefix hit), uncached prefill chunks and sparse attention/indexers often dominate tail `TPOT` and total device time. Profile both windows rather than steady decode alone.

## 2. Kernel Breakdown & Attribution

```bash
# Matched steady-decode breakdown (use --skip-db-pmu for graph-replay DBs):
mindie-agent profiler analyze --root "$TRACE_DIR" --decode-requests "$TIMINGS_DIR" --skip-db-pmu --group-by kernel --top 50 --output "$OUT/analyze.json"

# Or explicit nanosecond window from inventory:
mindie-agent profiler analyze --root "$TRACE_DIR" --unit ns --window "$BEGIN_NS:$END_NS" --skip-db-pmu --group-by variant --top 50 --output "$OUT/analyze_var.json"
```
- **Graph replay caveat**: ACL/CUDA graph replay reuses `globalTaskId`. Never join windowed `TASK` rows to `TASK_PMU_INFO` on `globalTaskId` alone (it multiplies counts). Use `--skip-db-pmu` for timings.
- Keep `host-side gaps` (Python/CPU dispatch, metadata build, H2D/D2H syncs) separate from `device kernel time` and `collective waits`. Build a **full-step Amdahl waterfall** reconciling 100% of step time against physical floor (`T_obs`, `L*`, recoverable `T_obs - L*` ms) across **both prefill/mixed and decode** (including norm/residual/glue/implicit `.contiguous()` copies), feed `kernel_details.csv` / `op_summary.csv` directly into `mindie-agent kernel scaffold --model-config "$MODEL_DIR" --sku "$SKU" --out "$ORDERS" --trace "$KERNEL_CSV" --force --json` for ranked recoverable-µs hotspot discovery (`trace_hotspots.md` + DSL tiering), and immediately run a 3-way stride check (`mindie_agent.kernel.target_kit.stride_diagnostic`) on any major memory-bound op sitting `>= 3x` above floor before committing multi-hour kernel rewrites.
- Always separate **compulsory-byte latency/MBU** from **L2-reused effective MBU** and **physical HBM counter bandwidth**: judge progress by **compulsory-byte latency reduction** so byte-saving reuse is rewarded and redundant memory traffic can never game MBU.
- **Kernel-internal, fault-symbolization & persistent MegaKernel escalation** (when outer kernel duration is monolithic or a custom native kernel faults):
  1. `msprof op` / `npu-compute` for single-kernel pipe ratios: run active hardware collection strictly under a verified lease via `mindie-agent profiler op-pipe --collect npu-compute --lease-file lease.json --output-dir "$OUT/op_pipe_collect" --run-id "$RUN_ID" --expected-sku "$SKU" --json -- python3 "$BENCH"` (also accepts inline `--lease-json` and `--section` selectors), and analyze offline `.npu-rep` artifacts via `mindie-agent profiler op-pipe --npu-rep "$REP" --run-id "$RUN_ID" --expected-sku "$SKU" --json` (versioned provenance sidecar rejects stale/rebuilt-binary/cross-SKU reports fail-closed, preserves 4-state `value | measured_zero | unobserved | not_applicable` metrics, and enforces PMU join coherence via `--pmu-join-key` beyond `globalTaskId`; never trust `rc=0` alone).
  2. Real-silicon **BIU pipe trace** (`msprof --instr-profiling=on` / `msopprof PipeTimeline`): parse `biu_perf.db` directly via `mindie-agent profiler op-pipe --biu-db "$BIU_DB" --expected-lane 0:aic --expected-lane 0:aiv0 --window-ns 1000:2000 --json` (plus optional `--biu-timeline` and `--hwts-freq-mhz` when aligning tick windows) for sampled pipe-overlap clues — treat as **observed BIU subset only** (missing/partial expected lanes stay `unobserved` with `attribution_unknown`, never `0%` utilization; pair aligned JSON timestamps with DB tick durations).
  3. **5-PIPE hardware ablation & in-kernel cycle-ring**: build the 5-PIPE ablation matrix (`mte2`/`cube`/`fixpipe`/`vec`/`mte3`, for 5-pipe-ablatable Direct-ELF kernels only; scalar MIX kernels remain rejected) via `mindie-agent kernel build --kind elf --source "$SRC" --sku "$SKU" --entry "$ENTRY" --abi "$ABI" --output "$OUT" --ablate-all --json`, measure marginal per-pipe timings, and turn the results into signed `delta_drop = T_full - T_drop` pipe hints via `mindie-agent profiler op-pipe --ablation-json "$ABLATION" --json` (never sum marginal drops as overlap ratio); for 100%-core stage/wait/overlap timelines inside custom fused kernels, use the packaged compile-gated `GetSystemCycle()` header (`mindie_agent/kernel/native/cycle_timer.hpp`, compiled out for formal AB/BA timing) and decode via `mindie-agent profiler op-pipe --cycle-ring "$CYCLE_RING" --cycle-format timer_24b --cycle-meta "$CYCLE_META" --json`.
  4. **Device fault PC symbolization (`507015`/`507035`) & sanitized triage boundary**: compile with `--flag=-lineinfo` and decode read-only with versioned product/register dispatch (`Ascend950DT_9582` David V120 vs `910B` Stars; A3 SKUs never force-bound to 910B Stars; zero fake file:line on `symbolization_incomplete`) via `mindie-agent dbg exception --fault-log "$LOG" --binary "$BIN" --product "$SKU" --json`, or triage plogs via `mindie-agent dbg triage --file "$LOG" --json` (writes only a sanitized incident ID + redacted summary; `mindie diag` refuses raw business/device dumps).

## 3. Trace Hot Kernels Back to Python Callers & Open-Source Repos

```bash
mindie-agent profiler correlate --root "$TRACE_DIR" --unit ns --window "$BEGIN_NS:$END_NS" --kernel-name "$KERNEL" --output "$OUT/correlate.json"
mindie-agent profiler advisor --root "$TRACE_DIR" --unit ns --window "$BEGIN_NS:$END_NS" --skip-db-pmu --output "$OUT/advisor.json"
```
- Always share **exact shapes, dtypes, layouts, call counts per step, Python `file:line` callers, AND the owning open-source repository** (`mindie-agent guide show stack` — e.g., `cann/ops-transformer`, `cann/ops-nn`, `cann/hccl`, `Ascend/AscendNPU-IR`, `vllm-ascend/csrc`, `fla-npu`) on `work/BOTTLENECKS.md` so parallel workers can immediately build small-scale replays or lower-layer patches.

## 4. Continuous Re-Profiling Across Optimization Waves
Never optimize an entire multi-hour campaign off a single stale Stage-0 trace:
- After each Wave-$k$ freeze that delivers a meaningful step/throughput shift (e.g., `>= 5%` gain, new speculative depth, graph capture fix, or merged kernel/fusion bundle), capture a **fresh short profile** of the NEW Wave-$k$ winner (covering both prefill/mixed and steady decode).
- Run `profiler compare` against the prior wave and re-run `sim reconcile --trace` + `mindie-agent kernel scaffold --model-config "$MODEL_DIR" --sku "$SKU" --out "$ORDERS" --trace "$KERNEL_CSV" --force --json` so Wave-$(k+1)$ fast-win and deep-kernel/fusion workers target the **newly exposed residual bottlenecks**, not already-solved Stage-0 hotspots.
- **Zero-Host-Gap & Graph-Capture Integrity Check on Integration**: whenever a new wave integrates custom kernels or overlays, inspect `unaccounted` host-side dispatch gap and ACL/CUDA graph capture coverage in the 1-step captured profile immediately — if host gaps expanded past device savings or graph buckets dropped to eager, fix C++ `OpCommand::RunOpApiV2` / graph registration BEFORE running full multi-wave sweeps.
