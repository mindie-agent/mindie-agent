# Autonomous Optimization Bootstrap Guide

Use this guide when starting from a minimal user request (**model + weights + target host/NPUs + workload & SLO/accuracy constraints**) without a pre-built benchmark harness, baseline measurement, or profiler trace.

## 1. Single-Owner Environment, Scheduling & Cache Setup (`env-stack`)
Run on the target task host (never the local workstation). `env-stack` is the **sole owner** of host discovery, model/config shims, and the shared read-only `work/repos/` cache so parallel workers never duplicate shims or clones:
- **Hardware, topology & model scale (`M_fit` vs `M_target`)**:
  - Inspect host fleet & topology (`mindie-agent probe "$host" --json`, `npu-smi info`, `lscpu`, `numactl --hardware`).
  - Run zero-NPU preflights:
    - `mindie-agent check checkpoint "$MODEL_DIR" --json` — verify shard integrity, quantization layout, and compute `M_fit` (minimum full-weight topology: e.g., `1 die` vs `1 node` vs multi-node) relative to target scale `M_target`.
    - `mindie-agent check env --json` — verify CANN env, `/dev/shm/hccl*`, visible devices, and custom OPP mappings.
- **First-class resource scheduling via `mindie-agent lease`** (never hand-roll `flock` or hardcoded port numbers!):
  - Check active/queued occupancy cleanly (compact active-only by default): `mindie-agent lease status "$host" --json` (pass `--all` only when inspecting history).
  - Acquire single-host dies + conflict-free service ports (buddy anti-fragmentation preserves intact TP2/TP4/TP8 blocks!): `mindie-agent lease acquire "$host" --count "$slots" --per-die-hbm-mb "$hbm" --service-port auto --wait 60 --json` (use `--service-port auto:8` when launching 8 independent replicas).
  - Run one-shot jobs with auto-heartbeat & cleanup: `mindie-agent lease run "$host" --count "$slots" --service-port auto --wait 60 --timeout "$seconds" --json -- bash "$launch" "$run_id"` (injects `ASCEND_RT_VISIBLE_DEVICES`, `MINDIE_SERVICE_PORT`, and `MINDIE_SERVICE_PORTS`).
  - Acquire 0-NPU host compile slots for C++/AscendC builds: `mindie-agent lease compile "$host" --slots 1 --wait 120 --json -- bash "$build"`.
  - Acquire atomic multi-node or PD-disaggregated leases when `M_fit` or `M_target` spans nodes: `mindie-agent lease gang --hosts "$hosts" --count "$slots" --topology multi_node_roce --json` (or `--topology disaggregated_pd_pair --prefill-count "$p" --decode-count "$d"`).
- **Hash-isolated compile caches (prevents concurrent cache corruption!)**:
  - Never point multiple experiments with different code overlays or launch configs at a shared mutable `/root/.cache/vllm` or `/root/.triton` directory — concurrent compiles can corrupt FX/Inductor caches.
  - Key cache directories by `(patch_hash, config_hash)` (e.g. `work/cache/<sig>/{vllm,triton,torchinductor}` via `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`), sharing a cache directory ONLY across identical code + config replicas.
- **Serving stack & open-source repos**: identify exact container image, editable source trees, installed packages, CANN version, and compilers (`bisheng`, `msopgen`, `cmake`, `ninja`). Follow `mindie-agent guide show stack` to maintain one read-only `work/repos/` cache.

## 2. Honest Workload, Sharded Accuracy & Blind Holdout Harness (`workload-harness`)
Build a fast, reproducible harness faithful to the user's workload and SLOs:
- **Exact token geometry**: construct prompts using the **target model's real tokenizer** so input length, output length, and shared-prefix length match the user's specification exactly.
- **Strict dataset separation**:
  - Performance pool: large pool of unique requests matching target length/prefix distribution.
  - Dev validation split (`acc_dev` or domain-appropriate quality metric): fast screening split during iteration.
  - Isolated blind holdout split (`acc_holdout`): reserved exclusively for final combined sign-off (never tune on holdout).
- **Disjoint request slices & safe warmup/prime**:
  - Give each request a unique suffix/salt beyond the intended shared prefix, and assign strictly disjoint request slices across waves so leftover cache entries never inflate prefix hit rate.
  - Generate at least `>= 8` tokens during warmup/prime probes (or validate completion via response `usage`) so single-token multi-byte UTF-8 empty text deltas never trigger false SSE failures.
- **Multi-replica sharded accuracy**: when `available_dies >= 2 * M_fit` (e.g., 8 dies for a 1-die model), shard accuracy/holdout datasets across all available replicas in parallel instead of idling 7 dies on a 1-die serial run.
- **Live `/metrics` + streaming telemetry**: record `TTFT` and `TPOT` (`mean`/`p50`/`p90`/`p95`/`p99`), output & total `tok/s`, errors, and live server `/metrics` deltas (prefix hit ratio, preemptions `== 0`, KV cache utilization, speculative acceptance if enabled).

## 3. Clean Baseline, Active Profiling & Bottleneck Ledger (`baseline-profile`)
- **Clean Stock baseline (profiling OFF)**:
  - Reuse a known working recipe for the model/SKU while preserving exact target weights and precision.
  - Sweep concurrency/topology under the user's exact SLOs (binary-search `C_max` when PASS/FAIL gap > 10%) with `0` errors and `0` preemptions, plus dev accuracy baseline. Publish exact launch argv, env, metrics, and accuracy into `work/BASELINE.md`.
- **Separate profiled capture**:
  - Run a short dedicated profiled capture covering **both** prefill/mixed chunks (when uncached prefill is material) **and** steady-state decode (`mindie-agent guide show profile`).
  - Reconcile against the Layer-1 ceiling (`mindie-agent guide show model`) and publish `work/BOTTLENECKS.md` ranked by `% gap to silicon ceiling`, listing exact shapes, dtypes, call counts, callers, and open-source repo attribution (`mindie-agent guide show stack`).
