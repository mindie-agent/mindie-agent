---
schema: mindie-graded-unit/1
id: unit-ascend-megakernel-schedule-archetypes-and-anti-serial-sop
revision: 1
status: active
tier: L2
category: sop
domain_path: operators/ascendc-patterns
evidence_strength: reproduced_empirical
title: "Ascend MegaKernel 4-Op x 5-Schedule archetypes, anti-serial physics bar and framework co-design SOP"
conditions:
  accelerator: ascend
  soc: [Ascend950DT, Ascend910_9382, Ascend910_9362]
  workload_phase: [decode, prefill]
inherits_from:
- unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms
- unit-ascend-operator-roofline-and-four-view-measurement
provenance:
  source_type: reproduced_empirical
  source_locator: "Ascend 950DT / 910C MegaKernel physics closure and feature-superposition architecture synthesis, 2026-12-16"
  supersedes: []
triggers:
  keywords: [MegaKernel, schedule archetype, anti-serial, grid_barrier, MFU, MBU, CoDesignOrder, stride diagnostic, 2D linearity, DCP, LocalTP, ReplaySSM]
  error_signatures:
  - "Fused kernel is slower than stock or below 40% MFU/MBU"
  - "reject_serial_megakernel"
  - "fail_below_silicon_bar"
  - "Non-contiguous paged KV causes huge hidden copy latency"
---

# Compact MegaKernel Schedule Archetypes, Physics Gates & Framework Co-Design SOP

Before writing any custom AscendC/TileLang kernel, run `mindie-agent kernel scaffold --model-config "$MODEL_DIR" --sku "$SKU" --out "$ORDERS" --force --json` (and `mindie-agent sim formula-score` for custom/unmodeled ops) so $L^*$, `sim Proj`, compulsory bytes, and pipe bounds are computed deterministically instead of guessed in context.

## 1. Run 3-Way Stride Diagnostic & CoDesignOrder First (Never Surrender to Framework Guards)

1. Measure **Real Framework Stride** vs **Contiguous Input** vs **`sim L*`** (`mindie_agent/kernel/target_kit/stride_diagnostic.py`).
   - If `real_stride / contiguous >= 1.25x`, the primary bottleneck is hidden `.contiguous()` materialization or interleaved allocator strides — fix **BOTH** the serving framework tensor/KV layout (preserving paged `block_table` & KV-transfer compatibility) **AND** support native outer/page strides in the kernel.
2. **Framework + Kernel Co-Design (`No-Guard-Surrender`)**: whenever `sim` proves a parallelism or feature combination (such as `DCP`, `HiSparse+DCP`, `LocalTP`, or compact `ReplaySSM`) yields substantial end-to-end gain yet the current serving framework rejects it, **do NOT prune the direction** — deliver a paired framework backend/allocator/metadata patch AND matching kernel epilogue together.

## 2. Four Core Ops x Five Schedule Bodies (Avoid 2^N Feature Explosion)

Partition kernels by **state ownership** and keep admission/HCCL/KV-offload/commit at graph or stream boundaries:

| Op Family | Schedule Archetype | Core Rules |
| --- | --- | --- |
| **Score / Select** | `ScoreSelectSchedule` | Decouple block scoring/Top-K from paged KV gather; consume native index page strides |
| **Paged Attention** | `PagedAttnSchedule<EmitPartialLSE>` | Double-buffered KV prefetch + online softmax; compile-time `final-only` (single-die/DP) vs `Partial(O, LSE)` epilogue switch (CP/DCP combine co-design) |
| **Recurrence (GDN/KDA)** | `RecurrenceSchedule` | Exclusive `(request, key_head -> value_heads)` writer, widened 64-bit slot offsets (`checked_byte_offset_u64`), single state commit; verify all `0..k` accept outcomes |
| **MoE (Decode Small)** | `MoESmallSchedule` | HBM-bound persistent/pipelined weight streaming; hide activation/quantization behind GMM weight loads |
| **MoE (Prefill Large)** | `MoELargeSchedule` | Cube-bound 1C2V double-buffered tile ping-pong via local flags (`PipeEventRing<2>`) |

## 3. Hard Anti-Serial & Tiered Physics Bar (`deepseek_strict`)

- **Zero producer-consumer global barriers**: never wrap multi-stage kernels with global `grid_barrier()` waits between stages (`overlap_ratio >= 0.35`, exposed non-dominant share `<= 15–25%`).
- **Standalone microkernel floor first**: prove standalone Cube `MFU >= 80%` or HBM gather `MBU >= 60%` at matching geometry before fusing.
- **Tiered silicon acceptance**:
  - **Small single-stage streaming kernel (`>= 100 MB`)**: raw directional HBM `MBU >= 80%`; `< 100 MB` or skewed gather: `T_meas <= 1.25 * sim_Proj` (`>= 60%` MBU floor when `>= 64 MB`).
  - **Multi-stage MegaKernel**: admit when `sim` recoverable fusion dividend `(T_best_unfused - T_proj_mega) / T_best_unfused >= 10%`; accept only when compulsory `MFU >= 85%` (compute) or compulsory `MBU >= 70%` (`>= 120 MB`, `60%` with comm / `< 120 MB`) **AND** `T_meas <= 1.25 * sim_Proj` **AND** fusion dividend capture efficiency `>= 65%` vs strong unfused kernels.
- **2D `(context x batch)` Linearity Gate**: sweep `(ctx x batch)` including tile/switch boundaries (`linearity_sweeper.py`); require zero certified-range fallback, zero baseline regression, and adjacent normalized efficiency ratio `>= 0.75`.
