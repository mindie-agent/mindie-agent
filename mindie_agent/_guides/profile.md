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

## 3. Trace Hot Kernels Back to Python Callers & Open-Source Repos

```bash
mindie-agent profiler correlate --root "$TRACE_DIR" --unit ns --window "$BEGIN_NS:$END_NS" --kernel-name "$KERNEL" --output "$OUT/correlate.json"
mindie-agent profiler advisor --root "$TRACE_DIR" --unit ns --window "$BEGIN_NS:$END_NS" --skip-db-pmu --output "$OUT/advisor.json"
```
- Always share **exact shapes, dtypes, layouts, call counts per step, Python `file:line` callers, AND the owning open-source repository** (`mindie-agent guide show stack` — e.g., `cann/ops-transformer`, `cann/ops-nn`, `cann/hccl`, `Ascend/AscendNPU-IR`, `vllm-ascend/csrc`, `fla-npu`) on `work/BOTTLENECKS.md` so parallel workers can immediately build small-scale replays or lower-layer patches.
