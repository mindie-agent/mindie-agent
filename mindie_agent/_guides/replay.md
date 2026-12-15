# Small-Scale Replay & Large-Model Proxy Guide

Verify every code/kernel hypothesis on the **cheapest faithful test first** before spending full-serving or multi-node budget.

## 1. Isolate Your Workspace, Cache & Device Lease
- Keep all edits, patches, and benchmark scripts inside your assigned directory (`work/<your_name>/`). Never edit shared stock sources in place.
- Lease ONLY the minimal NPU count you need via `mindie-agent lease acquire "$host" --count "$slots" --service-port auto --json` or `lease run` (and `lease compile` for 0-NPU builds) — buddy anti-fragmentation automatically assigns orphan/edge dies so large multi-die blocks stay intact for TP4/TP8/gang jobs.
- Use a `(patch_hash, config_hash)`-isolated compile cache (`VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`) so experimental overlays never corrupt shared caches.

## 2. Tier-0 Faithful Microbench / Single-Layer Replay (~10–30s, 0–1 Die or Min Comm Group)
Works for **any model size** (from 7B up to 1T+ MoE):
- Match **real shapes, dtypes, layouts, strides, and `torch.inference_mode()`** from the trace/caller (not random tiny shapes).
- For collective/EP kernels (`HCCL`, `DeepEP-Ascend`, `SHMEM`), replay on the smallest faithful comm group (`2`/`4`/`8` dies) preserving real source-to-destination routing distribution.
- Exercise **real caller paths**: first-call + repeated reuse, padding, edge batch sizes (`B=1, 4, 8, 16, 32, ...`), and **non-contiguous / strided views**.
- Check **downstream sensitivity**: tight BF16/FP32 agreement (`max_abs_err`, `cosine_sim`, plus Top-K expert ID & weight agreement if upstream of MoE routing).

## 3. Tier-1 Proxy Engine Verification (When Full Model `M_fit > 1 Die`, e.g., 671B / 1T+ Models)
When full weights cannot fit on 1 die (or 1 node), do NOT immediately claim multi-node capacity to debug an untested patch:
- **Few-layer real-weight slice**: load 2–4 real layers preserving exact hidden/head/expert/quant/attention geometry on 1–4 dies to verify real serving-engine integration, graph capture coverage, dispatch branch hits, zero NaN/deadlocks, and per-layer step latency delta.
- **MoE expert slimming**: for supported MoE checkpoints, use `mindie-agent dbg slim-moe "$MODEL_DIR" "$SLIM_DIR" --experts "$K"` (streaming 1 MiB RAM, zero NPU) to test full-engine execution locally.
- **Hard Guard**: Tier-1 proxies verify mechanism, graph capture, and stability ONLY — **never** treat a sliced/slimmed proxy as proof of full-model accuracy! Full-model accuracy requires Tier-2 `M_fit` verification (`mindie-agent guide show verify`).

## 4. Measure Honestly & Decide
- Warm up sufficiently (JIT/graph compile excluded), synchronize with `torch.npu.synchronize()`, and report median + IQR across repeated iterations (100+ iters).
- Confirm **your new branch actually executes** (counter/assert/log) and is not bypassed by graph mode, MTP, TP/EP, or quantization flags.
- **Promote** when: (a) clean compile/load, (b) real caller hits the new path, (c) numerical accuracy passes normal + edge cases, and (d) critical-path speedup is clear.
- **Reject early** only when both mechanism and matched measurement prove no benefit; return a compact receipt (≤ 15 lines) and record exact reason on `work/BOARD.md`.
