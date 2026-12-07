---
schema: mindie-graded-unit/1
id: unit-hccl-aicpu-executor-binding-and-selector-registration-workflow
title: HCCL AICPU Executor Subclass Binding, AlgConfig Selector Registration, and
  Dual-CMake Build Workflow
domain_path: hccl/aicpu-collectives/design-and-implementation
tier: L3
category: workflow
evidence_strength: software_contract
status: active
revision: 3
conditions:
  accelerator: ascend
  communication_stack: hccl
  subsystem: aicpu-collective-algorithm
inherits_from:
- unit-ascend-hccl-aicpu-template-dataflow-and-dual-cmake-sop
- unit-hccl-aicpu-dataflow-spec-and-five-stride-addressing-sop
supersedes: []
triggers:
  error_signatures:
  - HCCL_OP_EXPANSION_MODE=AI_CPU or AICPU_TS algorithm not selected
  - AlgConfig selector registration missing for collective
  - undefined symbol in libhccl_alg_template.so
  - AICPU executor Prepare or Run returned HCCL_E_PARA
  keywords:
  - hccl-aicpu-implement
  - HCCL_OP_EXPANSION_MODE
  - AlgConfig selector
  - AICPU Executor subclass
  - libhccl_alg_template.so
  - HcclAlgTemplateRegister
provenance:
  source_type: curated_repo
  source_locator: https://gitcode.com/cann/cannbot-skills/blob/f305e200aa4b1e1fed73cd21ff1f083b8df25a1e/communication/hccl-aicpu-implement/SKILL.md
  evidence_refs:
  - https://gitcode.com/cann/cannbot-skills/blob/f305e200aa4b1e1fed73cd21ff1f083b8df25a1e/communication/hccl-aicpu-implement/SKILL.md
  - https://gitcode.com/cann/cannbot-skills/blob/f305e200aa4b1e1fed73cd21ff1f083b8df25a1e/communication/hccl-env-config/SKILL.md
  - https://gitcode.com/cann/cannbot/blob/d0f8c40ebc208fa17323781c89e4ec6ea16e4c52/plugins-official/hccl-op-generator/doc/design.md
  source_digest: 2c8efbf1cc3e8bdb6d966de7be7ec43e71aff1f849854613127fa5c5d375f617
---

## HCCL AICPU Executor Subclass Binding & Selector Registration Workflow

### Stage 1: Implement the Algorithm Template & Executor Subclass

1. **Algorithm Executor & Resource Contract**:
   - Implement the collective executor matching the target collective's template interface (`CalcRes`, `CalcScratchMultiple`, `KernelRun`, and the applicable `CalcCostCoeff` cost estimator).
   - Validate `rankSize >= 2`, supported `HcclDataType`, and topology constraints (e.g., power-of-two `rankSize` for Recursive Halving-Doubling, or hierarchical `intra_rank_size` divisibility) and return `HCCL_E_NOT_SUPPORT` (never crash) when preconditions are not met so the selector falls back cleanly.
2. **Executor & Selector Registration**:
   - Register the executor using the template-count registration macro for the target collective (for example, `REGISTER_EXECUTOR_BY_FOUR_TEMPS` for four-template executors such as `ins_v2_all_reduce_sequence_executor_aicpu.cc`), and register the collective selector via `REGISTER_SELECTOR_BY_OPTYPE`.

### Stage 2: Register in the `AlgConfig` Selector & Cost Model Table

1. **Extend the Algorithm Enum & Name Mapping**:
   - Add the new algorithm identifier to the collective's algorithm enum and parser (`alg_parse.cc`) so product-specific `HCCL_ALGO` syntax can force-select the algorithm during testing.
2. **Wire Selector Dispatch (`selector_engine`)**:
   - In the collective's selector (`AllReduce`, `AllGather`, etc.):
     - Register the algorithm's cost-model estimator (`CalcCostCoeff`).
     - Ensure that when `HCCL_OP_EXPANSION_MODE=AI_CPU` (supported A2/A3 paths) or `HCCL_OP_EXPANSION_MODE=AICPU_TS` (Ascend 950) is active, the selector evaluates registered candidate executors and picks the minimum-cost eligible executor (or honors explicit `HCCL_ALGO` overrides), then verify from plog which executor actually ran.

### Stage 3: Dual-CMake Compilation (Host Sim vs Device Cross-Compile)

1. **Host Simulation Build (`x86_64` / `aarch64` Host Unit & HVM Checker)**:
   - Compile against the host simulation CMake target (`cmake -DBUILD_SIM=ON`) to produce the host-executable shared library for functional `Checker` verification and HVM trace generation.
2. **Device Cross-Compile Build (`aarch64-linux-gnu` AICPU Target)**:
   - Cross-compile the device AICPU plugin (`libhccl_alg_template.so`) using the CANN AICPU toolchain and deploy to `$ASCEND_OPP_PATH/aicpu/` (or `LD_LIBRARY_PATH` for runtime loading under `export HCCL_OP_EXPANSION_MODE=AI_CPU` on A2/A3 or `AICPU_TS` on Ascend 950).
