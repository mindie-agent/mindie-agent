---
schema: mindie-graded-unit/1
id: unit-ascend-interleaved-abba-microbench-and-hang-isolated-harness-sop
revision: 1
tier: L2
category: sop
domain_path: validation/interleaved-ab-ba
evidence_strength: reproduced_empirical
title: 'Ascend operator interleaved AB/BA microbenchmarking, hang-isolated harness, and persistent MegaKernel bring-up SOP'
summary: Unifies same-process interleaved AB/BA (ABBA) double-benchmarking, rated-clock and ColdRing/EVENT RECORD hygiene, hang-isolated subprocess execution, and incremental bring-up for persistent Ascend MegaKernels.
conditions:
  hardware:
  - Ascend 910B (A2)
  - Ascend 910C (A3)
  - Ascend 950 (A5)
  os:
  - Linux
  software_stack:
  - CANN 8.5+
  - PyTorch (`torch_npu`)
  - MindIE-Agent
  workload:
  - Operator microbenchmarking, A/B gate evaluation, collective/custom kernel validation, and persistent MegaKernel bring-up
inherits_from:
- unit-ascend-operator-roofline-and-four-view-measurement
- unit-cann-bench-anti-reward-hacking-verifier-and-taskunit-retry-sop
provenance:
  source_type: measurement_contract
  source_locator: mindie_agent/exp/evaluator.py
  evidence_refs:
  - mindie_agent/exp/evaluator.py
  - mindie_agent/profiler/bench/timing.py
  supersedes: []
triggers:
  error_signatures:
  - sequential A-then-B timing drifts with NPU temperature or DVFS clock ramp
  - custom AscendC or collective kernel hang poisons parent Python NPU context
  - sub-50us kernel benchmark measures host Python dispatch instead of device execution
  - same-name device ELF swap shows identical host .so SHA-256
  keywords:
  - AB/BA
  - ABBA
  - interleaved benchmark
  - ColdRing
  - StreamBlocker
  - EVENT RECORD
  - rated clock
  - hang isolation
  - persistent MegaKernel
  - device ELF attribution
created_at: '2026-12-16'
updated_at: '2026-12-16'
status: active
estimate_tokens: 720
---
# Ascend Interleaved AB/BA Microbenchmarking, Hang-Isolated Harness, and Persistent MegaKernel Bring-Up SOP

## 1. Interleaved AB/BA (ABBA) Double-Benchmarking & Clock/Cache Hygiene

Sequential `all-A then all-B` runs on shared or thermally ramping Ascend hosts frequently confound `1-5%` clock/thermal drift with real kernel speedups.

1. **Separate Five Verification Modes Strictly**: Never mix (a) instrumented `mssanitizer` (`memcheck`/`synccheck`/`racecheck`), (b) async + `NPUGraph` replay correctness, (c) numerical/state verification, (d) release steady-state timing, and (e) optional L2-flush sensitivity or profiler/timer capture in the same run.
2. **Rated-Clock Warmup & Cache State Control**:
   - Warm up until the NPU reaches rated steady clock (e.g., `mindie_agent.profiler.bench.timing.lock_clock`) so cold 800 MHz DVFS ramps never skew the first arm.
   - For HBM-bound kernels, use `ColdRing` (`>= 3x L2` rotating cacheline-disjoint buffers) or explicit `> 2x L2` flush (`make_l2_flush_op` / documented `aclrtDeviceL2CacheFlush` labeled as `post-flush`, not claiming universal coldness), paired with a hot-control check.
   - For `< 50 us` kernels, insert a calibrated `StreamBlocker` batch before timing so `aclrtEvent` measures real device execution rather than host dispatch gaps.
   - When slicing multi-kernel device timelines via `torch_npu.profiler`, bracket iterations (with guard iterations on both sides) using `EVENT RECORD` flow edges (`torch_to_npu`, `Decimal` timestamps), exclude L2-flush `zero_` kernels **only** by flow attribution, and report `device_sum_us`, `device_span_us`, and separate unprofiled `caller_us`.
3. **Balanced Independent AB/BA Blocks (Matching `exp/evaluator.py`)**:
   - Alternate `AB` and `BA` blocks (`abs(len(AB) - len(BA)) <= 1`); for formal promotion use **`>= 5` independent blocks** (6 balanced blocks = 3 `AB` + 3 `BA` = 12 independent arms, never merging an `AB`+`BA` pair into one block) so the exact one-sided 95% binomial sign-test lower bound is valid (`1/64 <= 0.05`) and material order effects (`> 1 + 2 * noise_margin`) are rejected.
   - For multi-rank kernels, aggregate lockstep per-iteration `max_rank` duration (never average per-rank GB/s across ranks). For coarse candidate sweeps, confirm top finalists in forward + reverse (ABBA) order and score by worst-case across both orders.
   - Always seal **both** loaded host `.so` SHA-256 and loaded device ELF byte SHA-256 + graph generation (two identically named, equal-size device ELFs sharing one host bridge `.so` produce identical host fingerprints).

## 2. Hang-Isolated Subprocess Execution & Recovery

An AICore illegal address, FFTS sync deadlock, or collective wait hang poisons the active NPU context and can wedge the parent Python process.

1. Run every untrusted custom kernel, sanitizer check, and multi-rank collective probe in a dedicated **new-session child process** (`start_new_session=True`) with a hard wall-clock watchdog (`os.killpg(SIGTERM -> SIGKILL)` on timeout) and explicit stream/collective timeouts (`HCCL_EXEC_TIMEOUT`, device cycle watchdog).
2. After any timeout or trap, verify NPU device health (`npu-smi` idle check + minimal sanity launch) before reusing the die.
3. On multi-rank hangs, distinguish recovery tiers strictly: cancel interruptible host waits (`abort_host_wait`), run collective `reinitialize` only when all ranks are healthy, and perform unilateral local teardown + full job restart whenever any peer is dead (never enter a collective barrier after a peer dies).

## 3. Incremental Bring-Up Ladder for Persistent MegaKernels

Build and gate complex fused/persistent Ascend kernels in six verifiable steps instead of debugging a 96-engine kernel all at once:

1. **Locked Strong Baseline + Must-Fail Counterexamples**: Freeze real-shape inputs/weights/snapshots and write explicit must-fail tests (e.g., wrong quantization order, premature BF16 rounding, `> 2^31 B` high-slot overflow, stale graph generation).
2. **Correctness-First Bounded-GM Skeleton**: Verify full semantic math, routing/indexing bijections, state ownership, and exact write sets with inspectable intermediate buffers.
3. **Provable Co-Resident Progress & `NPUGraph` Replay**: Verify empty slices, `N=0`, skewed/hot distributions, `>= 10` alternating fixed-address `NPUGraph` replays, and `mssanitizer` raw hit checks.
4. **In-Kernel Cycle-Ring / Pipe Ablation**: Measure 100%-core stage overlap and per-pipe marginal latency to pick the highest-leverage data edge to eliminate (e.g., `ub2l1` weight dequant, `l0c2ub` epilogue, shared-expert overlap).
5. **Single-Edge Ablation & Interleaved AB/BA**: Toggle one physical mechanism at a time on identical semantics and verify net multi-stream envelope speedup against the strong baseline.
6. **Formal Build & Service Closure**: Re-verify after formal upstream CMake/aclnn packaging, then run 4-way same-prefix quality checks and independent 6-block AB/BA service sign-off.
