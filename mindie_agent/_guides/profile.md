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
- Keep `host-side gaps` (Python/CPU dispatch, metadata build, H2D/D2H syncs) separate from `device kernel time` and `collective waits`.
- **Kernel-internal & persistent MegaKernel escalation** (when outer kernel duration is monolithic):
  1. `msprof op` / `npu-compute` for single-kernel pipe ratios (verify target kernel hit in raw `OpBasicInfo.csv`; never trust `rc=0` alone).
  2. Real-silicon **BIU pipe trace** (`msprof --instr-profiling=on` / `msopprof PipeTimeline`) for sampled pipe-overlap clues — treat as **observed BIU subset only** (missing/partial channels are `attribution_unknown`, never `0%` utilization; pair aligned JSON timestamps with DB tick durations).
  3. For 100%-core stage/wait/overlap timelines inside custom fused kernels, use a **compile-gated in-kernel `GetSystemCycle()` cycle-ring** (coarse scalar-buffered mode, compiled out for formal AB/BA timing) or **compile-time pipe ablation** (`disablepipes`) to measure marginal per-pipe latency before reaching for 1-shot CAModel/`cannsim`.

## 3. Trace Hot Kernels Back to Python Callers & Open-Source Repos

```bash
mindie-agent profiler correlate --root "$TRACE_DIR" --unit ns --window "$BEGIN_NS:$END_NS" --kernel-name "$KERNEL" --output "$OUT/correlate.json"
mindie-agent profiler advisor --root "$TRACE_DIR" --unit ns --window "$BEGIN_NS:$END_NS" --skip-db-pmu --output "$OUT/advisor.json"
```
- Always share **exact shapes, dtypes, layouts, call counts per step, Python `file:line` callers, AND the owning open-source repository** (`mindie-agent guide show stack` — e.g., `cann/ops-transformer`, `cann/ops-nn`, `cann/hccl`, `Ascend/AscendNPU-IR`, `vllm-ascend/csrc`, `fla-npu`) on `work/BOTTLENECKS.md` so parallel workers can immediately build small-scale replays or lower-layer patches.

## 4. Continuous Re-Profiling Across Optimization Waves
Never optimize an entire multi-hour campaign off a single stale Stage-0 trace:
- After each Wave-$k$ freeze that delivers a meaningful step/throughput shift (e.g., `>= 5%` gain, new speculative depth, graph capture fix, or merged kernel/fusion bundle), capture a **fresh short profile** of the NEW Wave-$k$ winner (covering both prefill/mixed and steady decode).
- Run `profiler compare` against the prior wave and re-run `sim reconcile --trace` so Wave-$(k+1)$ fast-win and deep-kernel/fusion workers target the **newly exposed residual bottlenecks**, not already-solved Stage-0 hotspots.
