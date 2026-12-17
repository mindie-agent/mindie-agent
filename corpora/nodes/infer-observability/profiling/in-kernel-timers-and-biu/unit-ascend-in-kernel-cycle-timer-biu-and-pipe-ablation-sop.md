---
schema: mindie-graded-unit/1
id: unit-ascend-in-kernel-cycle-timer-biu-and-pipe-ablation-sop
revision: 1
tier: L2
category: sop
domain_path: profiling/in-kernel-timers-and-biu
evidence_strength: reproduced_empirical
title: 'Ascend persistent MegaKernel profiling SOP: in-kernel GetSystemCycle ring, BIU partial-coverage rules, and macro pipe ablation'
summary: Explains how to diagnose sub-kernel stage overlap and pipe bottlenecks inside monolithic Ascend 950 MIX MegaKernels where outer msprof duration hides internal stages and hardware BIU traces cover only a subset of channels.
conditions:
  hardware:
  - Ascend 950 (A5)
  - Ascend 910C (A3)
  os:
  - Linux
  software_stack:
  - CANN 9.2+
  - Ascend C / CANN C-API
  - msprof / msopprof
  workload:
  - Persistent MegaKernels, fused Cube-Vector (1C2V) pipelines, and communication-compute overlapped kernels
inherits_from:
- unit-ascend-msprof-aicore-pipe-and-host-wall-clock-axioms
provenance:
  source_type: architecture_and_runtime_guide
  source_locator: mindie_agent/profiler/analyze
  evidence_refs:
  - docs/evidence/cannbot-observability-provenance.json
  supersedes: []
triggers:
  error_signatures:
  - aic_cube_ratio=NA in msprof op PipeUtilization.csv
  - biu_perf.db missing or covers only a subset of AIC/AIV channels
  - msprof JSON duration is zero while biu_perf.db tick durations are positive
  - monolithic MegaKernel hides internal stage overlap and wait bubbles
  keywords:
  - GetSystemCycle
  - syscnt
  - biu_perf
  - BIU
  - PipeTimeline
  - pipe ablation
  - disablepipes
  - MIX_AIC_1_2
  - CrossCoreFlagWithReverse
created_at: '2026-12-16'
updated_at: '2026-12-16'
status: active
estimate_tokens: 680
---
# Ascend Persistent MegaKernel Profiling SOP: In-Kernel Cycle Ring, BIU Coverage Rules, and Pipe Ablation

## Core Problem

For a monolithic persistent MegaKernel (e.g., fused MoE, QSA, or GDN running across 32 AIC + 64 AIV in one MIX launch), outer `op_summary` / `kernel_details.csv` reports only one total duration. Meanwhile, hardware BIU traces (`msprof --instr-profiling=on` / `msopprof PipeTimeline`) on Ascend 950 often capture only a **subset of channels** (or empty BIU files on scalar/short kernels), and `PipeUtilization.csv` may emit `aic_cube_ratio=NA` on non-Cube or mixed runs. Treating missing BIU channels as `0%` utilization or assuming single-pipe ratios reveal overlap leads directly to wrong optimization choices.

## Standard Diagnostic Escalation

1. **Treat Hardware BIU Traces as `observed_biu_subset_only` (Never Full-Chip Truth)**:
   - Always inspect `OpBasicInfo.csv` / raw trace target hits before trusting `rc=0` from `msprof op` or `msprof --instr-profiling=on`.
   - When parsing `biu_perf.db` alongside aligned JSON exports, take aligned start timestamps from JSON and compute durations from **database ticks** converted with the recorded clock frequency (JSON duration entries can read `0` even when DB tick durations are positive).
   - Never treat missing `biu_perf.db` or partial channel coverage (e.g., 6 of 18 channels) as `0%` pipe utilization or as a hard admission failure; label coverage explicitly (`attribution_unknown` / partial channel set) and never sum concurrent pipe utilization percentages across overlapping pipes.
2. **Use a Compile-Gated In-Kernel `GetSystemCycle()` Cycle-Ring for 100%-Core Stage Attribution**:
   - Gate instrumentation behind a compile-time flag (`MINDIE_KERNEL_TIMER=0|1`) so formal AB/BA timing builds compile down to a zero-overhead no-op timer.
   - **Map `MIX_AIC_1_2` lanes explicitly**: assign `lane_id = group_id * 3 + role_offset` (`0` for AIC, `1` for AIV0, `2` for AIV1) to cover all 96 engines without relying on inconsistent `GetTaskRation()` values across AIC vs AIV.
   - **Prefer coarse scalar-buffered mode for low perturbation**: accumulate per-phase `(min_start, max_end)` in scalar registers and flush once to disjoint 128B-cacheline-aligned GM slots at kernel exit after final local sync. Reserve fine per-tile event rings for targeted debugging, avoid inserting extra `PIPE_ALL` barriers inside timer probes, and **fail hard on ring overflow** (`dropped > 0`) rather than reading truncated timelines.
   - **Decompose critical path on the final-finishing AIC** (rather than summing parallel core times), keep submit/wait/drain spans visually distinct, and **never subtract raw device cycle ticks across different ranks**.
3. **Run Compile-Time Macro Pipe Ablation (`disablepipes`) for Exact Marginal Pipe Cost**:
   - When overlapped pipes blur which hardware unit is truly on the critical path, guard each hardware issue family (`MTE2`, `MTE3`, `CUBE`, `FIXPIPE`, `VEC`) behind compile-time drop macros that elide the target issue while keeping loop control and valid synchronization intact.
   - Run a small release timing matrix dropping one pipe family at a time: the latency drop directly exposes which pipe governs critical-path execution on real silicon in seconds (remembering that ablated binaries are strictly diagnostic and must never be evaluated for accuracy).
4. **Watch High-Leverage Sync & Overlap Traps**:
   - **VEC vs MTE2 overlap `< 20%`** even when both pipes show high utilization usually indicates serialized double-buffering (missing stage pipelining or excessive barrier scope).
   - **FFTS Cross-Core Reverse-Sync Depth Limit**: on Ascend 950, a faster producer setting cross-core FFTS flags more than **15 rounds** ahead of its consumer without reverse acknowledgement can silently hang the hardware; enforce bounded reverse-sync backpressure (`MAX_REVERSE_DEPTH <= 15`) on all producer-consumer cross-core rings.
