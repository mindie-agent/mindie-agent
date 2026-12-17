---
schema: mindie-graded-unit/1
id: unit-gdn-state-ownership-mtp-64bit
revision: 3
status: active
tier: L1
category: measurement
domain_path: operators/ascendc-patterns
evidence_strength: reproduced_empirical
title: "A5 recurrent state ownership, speculative rejection and 64-bit cache addressing"
conditions:
  accelerator: ascend
  soc:
  - Ascend950DT
  cann: '==9.3.0'
  dtype:
  - bfloat16
  workload_phase:
  - decode
  execution_mode: aclgraph
inherits_from:
- unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms
- unit-ascend-operator-roofline-and-four-view-measurement
provenance:
  source_type: paired_hardware_measurement
  source_locator: "2026-12-16 UTC Ascend950DT_9582 stateful recurrence MTP and high-slot addressing invariant verification"
  supersedes: []
triggers:
  error_signatures:
  - "Recurrent state kernel matches on the first call and diverges after speculative rejection"
  - "Long-lived state stops changing when the cache allocator grows"
  - "A high slot passes the pointer check but a store is skipped"
  keywords:
  - GDN
  - KDA
  - recurrent gated delta rule
  - MTP
  - Conv history
  - SSM state
  - TileLang
  - NPUGraph
  - slot reuse
  - 64-bit byte offset
---

# Stateful recurrence ownership, speculative rollback, and 64-bit slot addressing on Ascend 950DT

For speculative decode on recurrent attention layers (GDN, KDA, SSM), always verify **both the next-step output and all candidate/committed state slots**. A broken state store can match the first step output exactly while corrupting Conv history or SSM state, surfacing only on the subsequent decode step. Small allocators miss high-slot overflow defects.

## 1. Exclusive write ownership

- Map each work item so every `(request, key_head)` or `(request, value_head, tile)` has **exactly one writer** for shared causal-convolution history and SSM state.
- When one key head spans multiple value heads, splitting work by value tile without separating shared Conv history ownership causes two writers to advance the same Conv window twice even when matrix destinations are disjoint.
- A published candidate checkpoint must carry the **rounded storage dtype** (for example BF16) that the next candidate step actually reads; keeping unrounded FP32 across steps breaks parity with reference replay.
- Under `ReplaySSM` vs `RecoverSSM` (snapshot ring): compact record + reverse-fold commit saves substantial HBM when speculative depth `k` and state precision are large (for example FP32 multi-draft), whereas a single-commit snapshot ring can have less overhead for small `k` and narrow BF16 state; never assume bit-equality between different accumulation orders.

## 2. Speculative acceptance and rollback invariants

- Resolve the source slot from the **previous** slot table before publishing any aliased target slot; the current step query length is independent of the previous acceptance selector.
- Reject padding rows (`effective_length == 0` or negative sentinel slot), null slots, duplicate target slots, or stale generation tickets before launching device work.
- Fork identical initial snapshots into reference and candidate arms, verify output, every mutated slot, **and every unselected foreign sentinel slot**, then fork the post-step state across **every** possible acceptance outcome (`0..k` accepted drafts) with the same next-step input.
- Include request permutation, dirty slot reuse, mixed active/padding lengths, and fixed-address ACLGraph replay with refreshed input buffers in Gate-1 verification (`mindie_agent/kernel/target_kit/stateful_verify.py`).

## 3. Two distinct 32-bit overflow limits

Compute slot addresses using widened 64-bit arithmetic (`base_offset + uint64(slot) * uint64(byte_pitch)`) and verify `start + payload <= allocation_bytes` before any narrowing (`mindie_agent/kernel/native/a5_tile_primitives.hpp:checked_byte_offset_u64`):

1. **Signed 32-bit byte-offset limit (`2^31` bytes)**: a 1 MiB slot pitch crosses `2^31` bytes at slot `2048`. Early signed-32 multiplication wraps negative or aliases a valid low slot in-bounds. Always test low slots alongside boundary slots straddling `2^31` bytes while checking foreign sentinels.
2. **Signed 32-bit element-index limit (`2^31` elements)**: even when byte offsets are widened to 64-bit, some DSL code generators (observed on TileLang 0.1.15 flat stores) narrow dynamic flat-store predicate bounds to 32-bit element counts, silently skipping high-slot stores while returning zero runtime errors. Expressing stores in structured multi-dimensional row/head views keeps generated store predicates wide; always re-verify emitted code and run high-slot parity tests across `> 2^31` elements whenever the compiler changes.

## 4. Paired measurement discipline

- Measure state kernels with identical restored snapshots outside the event window, alternating AB/BA pairs in uninstrumented asynchronous release graphs.
- Keep sanitizer (`memcheck`/`synccheck`/`racecheck`), in-kernel cycle timer captures, and blocking runs strictly separate from release timing envelopes.
- When evaluating a fused projection + state chain, compare against the full stream-union envelope of the baseline (including multi-stream projections) rather than an isolated single-stream reference.
