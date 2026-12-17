# Gate-1 Small-Scale Replay & Large-Model Proxy Guide

**Hard Funnel Gate**: no custom kernel, fusion, or lower-layer op/collective patch is allowed to consume a full-model (`M_fit`) serving run unless it FIRST proves a real local speedup and numerical match here!

## 1. Isolate Workspace, Cache & Automatic Task Lease (`lease run`)
- Keep all edits, patches, and benchmark scripts inside `work/<your_name>/`. Never edit shared stock sources in place.
- Run your microbench directly through an automatic task-scoped lease — **do NOT wait for a Coordinator to hoard an 8-die lease**:
  `lease run "$host" --count 1 --wait 60 --timeout 180 --json -- bash "$bench_script"` (auto-acquires 1 orphan/edge die via buddy placement, auto-heartbeats, and auto-releases the instant your 30–60s bench exits; use `lease compile` for 0-NPU C++/AscendC builds).
- Use a `(patch_hash, config_hash)`-isolated compile cache (`VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`).

## 2. Gate-1 Tier-0 Faithful Microbench / Single-Layer Replay (~10–60s, 1 Die or Min Comm Group)
Works for **any model size** (7B to 1T+ MoE):
- For MegaKernels, run `mindie-agent kernel scaffold --model-config "$MODEL_DIR" --sku "$SKU" --out "$ORDERS" --force --json` first (auto-loads sibling `quant_model_description.json`, accepts `--sku A5/A3` aliases) and run the **3-Way Stride Diagnostic** (`mindie_agent/kernel/target_kit/stride_diagnostic.py`: Real Framework Stride vs Contiguous vs `sim L*`). If `real_stride / contiguous >= 1.25x`, deliver a paired **`CoDesignOrder`** fixing BOTH the framework layout and kernel native stride indexing. Model >= 2 distinct schedules from the `4 Ops × 5 Schedule Bodies` templates (`mindie_agent/kernel/native/schedule_skeletons.hpp`) and record why each wins or loses. Before fusion, benchmark the standalone Cube (`MFU >= 0.80`) or HBM gather (`MBU >= 0.60`) on the same shape and precision.
- Match **real shapes, dtypes, layouts, strides, and `torch.inference_mode()`** from the trace/caller.
- For collective/EP kernels (`HCCL`, `DeepEP-Ascend`, `SHMEM`), replay on the smallest faithful comm group (`2`/`4`/`8` dies) preserving real routing distribution, and verify the actual physical link tier (`npu-smi info -t topo` / `profiler bench` fabric probe) rather than assuming topology from rank IDs.
- Exercise **real caller paths**: first-call + repeated reuse, padding, edge batch sizes (`B=1, 4, 8, 16, 32, ...`), and **non-contiguous / strided views**.
- **Low-precision & anti-false-pass checks**: compute golden references in FP32/FP64 with cloned inputs (never mutate inputs in place), check `NaN`/`Inf` explicitly before error reductions, and report `max_abs_err` + relative L2 / `sum_sq_diff_over_sum_sq` (for `FP8`/`MXFP8`/`MXFP4`/`UE8M0` and atomic reductions) alongside exact Top-K IDs, post-weight ordering, and state-slot preservation (including `>2^31 B` high-slot indices when applicable).
- **Hang-isolated subprocess execution**: run untrusted custom AscendC, TileLang, Triton, or collective kernels inside a timeout-bounded child process (with `HCCL_EXEC_TIMEOUT` / stream timeout and post-hang NPU health check) so a kernel deadlock never poisons the parent NPU context.

## 3. Tier-1 Proxy Engine Check (Only When `M_fit > 1 Die`)
Before claiming a full `M_fit` / multi-node lease to debug an untested engine/graph patch:
- **Few-layer real-weight slice** (2–4 real layers on 1–4 dies) OR **`mindie-agent dbg slim-moe "$MODEL_DIR" "$SLIM_DIR" --experts "$K"`** (streaming 1 MiB RAM, zero NPU) to verify real engine dispatch, graph capture coverage, zero NaN/deadlocks, and step latency delta.
- Tier-1 proxies verify mechanism & graph capture ONLY — never full-model accuracy.

## 4. Measure Honestly & Enforce Hard Promotion Gate
- **Interleaved AB/BA (ABBA) microbenchmarking**: alternate baseline and candidate arms inside the same session/window (never compare unaligned separate runs), exclude JIT/graph warmup and verify rated NPU clock (`mindie_agent.profiler.bench.timing`: `lock_clock`, `ColdRing >= 3x L2` or explicit `>2x L2` flush for HBM-bound ops, `torch.npu.synchronize()` / `aclrtEvent` device timing, and `StreamBlocker` batching for `<50 us` kernels), and report median + IQR + order-effect check across repeated blocks. Keep instrumented sanitizer/timer captures strictly separate from release timing runs.
- Confirm **your new branch actually executes** (counter/assert/log, plus loaded `.so` / device-ELF hash when running native code) and is not bypassed by graph mode, MTP, TP/EP, or quant flags.
- **Hard Gate**:
  - **No serial multi-barrier MegaKernels**: use zero global barriers between producer and consumer, require measured `overlap_ratio >= 0.35`, and pass the tiered DeepSeek-grade silicon bar in `mindie-agent kernel verify` (small streaming kernel `>= 100 MB`: raw `MBU >= 80%`; MegaKernel: compulsory `MFU >= 85%` or `MBU >= 60–70%` + `<= 1.25x sim Proj` + fusion dividend capture `>= 65%` vs strong unfused) plus **2D `(ctx × batch)` linearity** (`mindie_agent/kernel/target_kit/linearity_sweeper.py`, adjacent efficiency `>= 0.75`, zero certified fallback) even when AB/BA shows a speedup over stock.
  - **Promote to Gate-2 fast serving probe** ONLY when: (a) clean compile/load, (b) real caller hits the new path, (c) numerical accuracy passes normal + edge cases, AND (d) clear critical-path speedup is measured.
  - **No local speedup -> STOP promoting to full-model serving** (never schedule a full-model serving run for a patch with zero local gain!).
- **Use `sim` Operator Physics Before Pruning (`near_floor` vs `underutilized_pipe`)**:
  - Before closing a failed Gate-1 kernel/fusion/lower-layer branch on its first negative probe, check its diagnosis in `sim explain --opportunities` or `sim reconcile`:
    - **`[near_floor]`**: standalone op is already near silicon bandwidth/compute floor — **prune isolated micro-tweaks immediately** and pivot to byte reduction (quant/layout) or wider cross-kernel fusion (`FusionBoundaries`) eliminating intermediate GM bounce.
    - **`[underutilized_pipe]`**, **`[overhead_bound]`**, or **`FusionBoundaries` (`db_fits=True`)**: significant untapped silicon headroom exists — **do NOT blindly prune on try #1**! Inspect the dominant pipe (`vector_alu`, `mte1/2/3`, `fixpipe`, `service_latency`, `hbm_write`; for monolithic MegaKernels use in-kernel cycle timers or pipe ablation per `mindie-agent guide show profile`). Run Fast-Win (framework/scheduling), Mid-Win (local op/TileLang/TLA), and Deep-MegaKernel (AscendC/Direct-ELF) tracks in parallel; only inside an active Triton branch, try **TLA (Triton Language for Ascend)** first where supported before escalating that op to AscendC/C-API (`mindie-agent guide show stack`).
- **Diagnose high-leverage regressions before discarding**: if a theoretically high-leverage mechanism (e.g., speculative decoding, cache/state precision, parallelism, fused execution) speeds up its target phase yet hurts end-to-end latency in a coarse screen, decompose the step once to check for a fixable secondary bottleneck (redundant non-active-row work, mismatched cache/state dtype, eager metadata fallback, or unoptimized chunk boundary) before ruling the axis out.
- Record every empirical verdict (`supported` or `pruned`) in `exp journal` and return a compact receipt (≤ 15 lines).
