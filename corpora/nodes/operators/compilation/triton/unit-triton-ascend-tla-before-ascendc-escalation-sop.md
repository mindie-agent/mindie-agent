---
schema: mindie-graded-unit/1
id: unit-triton-ascend-tla-before-ascendc-escalation-sop
revision: 1
tier: L2
category: sop
domain_path: compilation/triton
evidence_strength: software_contract
title: 'Triton-Ascend optimization escalation SOP: profile and try TLA before rewriting in Ascend C'
summary: 'Conditional escalation ladder when optimizing an existing Triton-Ascend kernel: profile bottlenecks on representative shapes first, try Triton Language for Ascend (TLA) hardware-affinity controls where supported, and escalate to Ascend C only with measured TLA limits; never gates parallel framework or MegaKernel tracks.'
conditions:
  hardware:
  - Ascend 910B (A2)
  - Ascend 910C (A3)
  - Ascend 950 (A5)
  os:
  - Linux
  software_stack:
  - CANN 8.5+
  - Triton-Ascend
  - PyTorch (`torch_npu`)
  workload:
  - Custom Triton operator optimization, DMA/buffer placement tuning, and Vector-Cube synchronization before Ascend C rewrite
inherits_from:
- unit-triton-ascend-hivm-lowering-grid-overflow-and-intrinsics-sop
provenance:
  source_type: public_software_contract_review
  source_locator: https://gitcode.com/Ascend/MindIE-Agent/issues/3
  evidence_refs:
  - https://gitcode.com/Ascend/MindIE-Agent/issues/3
  - https://triton-ascend.readthedocs.io/zh-cn/latest/programming_guide/tla.html
  supersedes: []
triggers:
  error_signatures:
  - first-draft Triton-Ascend kernel misses target latency or bandwidth floor
  - msprof shows MTE2/MTE3 DMA stalls or Vector-Cube synchronization wait inside a Triton kernel
  - agent proposes full Ascend C rewrite immediately after initial Triton benchmark
  keywords:
  - Triton-Ascend
  - TLA
  - Triton Language for Ascend
  - Ascend C escalation
  - on-chip buffer
  - Vector-Cube sync
  - DMA staging
created_at: '2026-12-16'
updated_at: '2026-12-16'
status: active
estimate_tokens: 550
---
# Triton-Ascend Optimization Escalation SOP: Try TLA Before Rewriting in Ascend C

## Core Rule

When optimizing an **existing Triton-Ascend kernel** that misses its latency or bandwidth target, do **not** jump blindly to an Ascend C rewrite. First locate the actual hardware bottleneck on representative shapes and dtypes, then test **TLA (Triton Language for Ascend)** inside the Triton ecosystem whenever the target hardware and software stack support it and TLA primitives cover the bottleneck.

> **Scope boundary (Three-Track Parallelism)**: Triton is **not** the default first priority for LLM forward-pass hotspots. Keep **Fast-Win (framework/scheduling/config)**, **Mid-Win (local op / TileLang / TLA)**, and **Deep MegaKernel (Ascend C / Direct-ELF / CATLASS)** tracks running in parallel. Apply this SOP strictly inside an active Triton branch — **never** use a Triton -> TLA detour to delay or block a Deep MegaKernel track whose target requires multi-stage Cube+Vector fusion, `ub2l1`/`l0c2ub` microscaling pipelines, or device-initiated collectives.
>
> **Terminology disambiguation**: In Triton-Ascend, **TLA** means **Triton Language for Ascend** (Ascend's hardware-affinity Triton programming interface for explicit on-chip buffers, DMA staging, and core synchronization). Do not confuse it with **CATLASS TLA** (**Template Layout Algebra**, CATLASS's `(Shape, Stride, OriginShape)` layout formalism).

## Standard Escalation Procedure

1. **Measure and Attribute the Existing Triton Kernel First**:
   - Benchmark the current Triton implementation on the target NPU using representative production shapes, dtypes, and strides (matched warmup, clock hygiene, and interleaved AB/BA measurement).
   - Profile the hotspot (`msprof op` / `profiler analyze`) to determine whether time is lost to:
     - UB overflow / register spills or suboptimal grid/block tiling;
     - DMA scheduling (`MTE2`/`MTE3`) or missing on-chip buffer double-buffering;
     - Vector-Cube synchronization bubbles or cross-core waiting;
     - Or a genuine architectural ceiling outside Triton's abstraction (e.g., persistent multi-stage 1C2V MegaKernels, direct `ub2l1`/`l0c2ub` microscaling pipelines, 32-mutex L0 aliasing, or device-initiated URMA/UBMEM collectives).
2. **Run a Minimal Matched-Condition TLA Verification Probe**:
   - Check whether the installed `triton-ascend` release and target SoC expose TLA support (`programming_guide/tla.html`) covering the observed bottleneck (explicit on-chip buffer placement, DMA copy control, or Vector-Cube synchronization).
   - Build the smallest targeted TLA change for the hotspot and compare **both numerical accuracy and paired device latency** under identical shapes, dtypes, cache state, and hardware conditions.
   - Keep the TLA solution if it meets the performance goal without incurring C++/AscendC build and maintenance overhead.
3. **Escalate to Ascend C / CANN C-API Only with Documented Evidence**:
   - Escalate to Ascend C, CANN C-API Direct-ELF, CATLASS, or TileLang-Ascend when either:
     - The target SoC or installed Triton-Ascend version does not support the required TLA primitives; or
     - The measured TLA probe still leaves a material gap against the hardware roofline / service SLO target.
   - Record the **exact TLA capability boundary or measured remaining latency gap** in the experiment journal so downstream workers do not re-run the same failed probe or abandon Triton prematurely on unrelated Vector-bound ops.
