---
category: workflow
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
domain_path: xllm/workflows/bringup-and-verification
evidence_strength: software_contract
id: unit-xllm-workflow-custom-op-integration-and-aclnn-binding-workflow
inherits_from:
- unit-xllm-ops-custom-vendor-and-tilelang-pto-compiler-axioms
- unit-xllm-cpp-runtime-aclgraph-and-xtensor-vmm-axioms
provenance:
  repository: xLLM-AI/xllm-workflow
  revision: af230ee3182aec8e2214ee0e5501d9be6aea4238
  evidence_refs:
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:skills/xllm-npu-xllm-ops-integration/SKILL.md#L1-L120
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:skills/xllm-npu-xllm-ops-integration/references/xllm-ops-integration-runbook.md#L1-L120
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:skills/xllm-npu-xllm-ops-integration/scripts/xllm_ops_integration_harness.py#L1-L120
  - xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:skills/tilelang-pto-kernel-workflow/SKILL.md#L1-L118
  source_digest: c0a95dcfcc07c751d1b83fd75bdb88a5ad65674fd015a18bd4ed01b39084c04c
  source_locator: xLLM-AI/xllm-workflow@af230ee3182aec8e2214ee0e5501d9be6aea4238:skills/xllm-npu-xllm-ops-integration/SKILL.md
  source_type: ecosystem_repo
  supersedes: []
revision: 3
schema: mindie-graded-unit/1
tier: L3
title: xLLM custom operator (xllm_ops / TileLang-PTO) runtime integration and ACLNN
  binding workflow
triggers:
  error_signatures:
  - cannot find wrapper for
  - 'CMake lists wrapper source: FAIL'
  - 'API header declares wrapper: FAIL'
  - 'wrapper avoids obvious host sync: WARN'
  - integration validation blocked
  keywords:
  - xllm-npu-xllm-ops-integration
  - tilelang-pto-kernel-workflow
  - xllm_ops_integration_harness.py
  - xllm_ops_api.h
  - pytorch_npu_helper.hpp
  - EXEC_NPU_CMD
  - xllm::kernel::npu
  - select_unshared_kv.cpp
  - ASCEND_CUSTOM_OPP_PATH
  - validate_run.py
---
## Multi-Stage Custom Operator (`xllm_ops` / TileLang-PTO) Runtime Integration & ACLNN Binding Workflow

### Step 1: Gate Kernel Readiness (`tilelang-pto-kernel-workflow` vs `xllm-npu-xllm-ops-integration`)
1. **Multi-Round Kernel Optimization (`tilelang-pto-kernel-workflow`)**:
   - When developing or tuning a TileLang or generated PTO (`target="pto"`) fused kernel, execute the `W0–W8` outer loop (`W0 Contract -> W1 round0 msprof -> W2 Diagnosis -> W3 Arbitration -> W4 Implementation -> W5 Verification -> W6 Decision -> W7 Production -> W8 Backfill`) and the `R{N}.1–R{N}.5` inner loop (`SELECT -> IMPLEMENT -> VERIFY -> REVIEW -> DECIDE`, changing only one layer/mechanism per round) validated by `scripts/validate_run.py "$WORK_ROOT" --final`.
2. **Pre-Integration Contract (`third_party/xllm_ops`)**:
   - Before wiring an operator into `xllm/core/kernels/npu/xllm_ops`, verify that `third_party/xllm_ops/xllm_ops/<op_name>` is listed in `third_party/xllm_ops/xllm_ops/build_aclnn.sh`, its generated header is present under `build/autogen` or the installed custom OPP package, and single-operator accuracy evidence is archived.

### Step 2: Declare & Implement the `xllm::kernel::npu` C++ Wrapper
1. **Header Declaration (`xllm/core/kernels/npu/xllm_ops/xllm_ops_api.h`)**:
   - Declare the runtime C++ function inside `namespace xllm::kernel::npu` using `torch::Tensor` / `at::Tensor` and `std::optional<torch::Tensor>` / `c10::optional<at::Tensor>` conventions matching adjacent declarations. Do not leak temporary test-wrapper parameter names into the runtime API.
2. **Wrapper Implementation (`xllm/core/kernels/npu/xllm_ops/<op_name>.cpp`)**:
   - Include `core/kernels/npu/aclnn/pytorch_npu_helper.hpp` and `core/kernels/npu/xllm_ops/xllm_ops_api.h`.
   - Allocate output tensors using input tensor `options()`/device, validate inputs via `check_tensor()`, normalize optional/inplace semantics, and dispatch via `EXEC_NPU_CMD(aclnn<OpName>, ...)`.
   - If the operator requires manual `aclTensorList` construction or custom workspace management (such as `select_unshared_kv.cpp`), invoke the two-stage `GetWorkspaceSize` + execution APIs explicitly and document resource cleanup and stream semantics.
   - **Zero Host-Sync Rule**: Never leave `aclrtSynchronizeStream`, `.cpu()`, or `.item()` in the wrapper unless mathematically required and explicitly documented in the integration risk report.
3. **CMake Registration (`xllm/core/kernels/npu/xllm_ops/CMakeLists.txt`)**:
   - Add `<op_name>.cpp` once to the `xllm_ops` `cc_library` `SRCS` list, ensure `INCLUDES` resolves autogen headers and `DEPS` links `opapi`, and never commit `third_party/xllm_ops/build` artifacts into the source tree.

### Step 3: Wire Upper-Layer Runtime Callsites with Explicit Guards & Fallbacks
1. At the model/layer/attention/MoE/sampler/cache callsite, guard invocation by explicit model family, dtype, layout, prefill/decode phase, and shape constraints.
2. Preserve a clean fallback path to the existing ATB or `torch_npu` implementation when encountering unsupported shapes, missing optional tensors, or unsupported graph modes.
3. Ensure decode dynamic shapes and step-varying scalars are read from tensor metadata without host synchronization and are not frozen as stale constants during ACLGraph capture/replay.

### Step 4: Execute `xllm_ops_integration_harness.py` & the 6-Stage Verification Ladder
1. Run the static structural check script:
   ```bash
   python3 <xllm_workflow_root>/skills/xllm-npu-xllm-ops-integration/scripts/xllm_ops_integration_harness.py \
     --xllm-root <xllm_root> \
     --xllm-ops-root <xllm_root>/third_party/xllm_ops \
     --op-name <op_name> \
     --api-symbol <api_symbol> \
     --aclnn-name <aclnn_name> \
     --callsite-pattern <callsite_symbol>
   ```
   Verify `"status": "PASS"` across all required checks (`xllm_ops_api.h`, `CMakeLists.txt`, `namespace xllm::kernel::npu`, `EXEC_NPU_CMD` or `GetWorkspaceSize`, host-sync check, and runtime callsite match).
2. Complete the 6 verification stages in order (never report static/build completion as end-to-end runtime integration; if blocked by hardware or weights, report `integration validation blocked`):
   - `static` (`xllm_ops_integration_harness.py` PASS) $\to$ `build` (update `third_party/xllm_ops` submodule pointer and rebuild both the custom OPP package and `xLLM` under the same CANN environment) $\to$ `op_accuracy` (wrapper vs reference alignment) $\to$ `xllm_smoke` (deterministic prompt hitting the new callsite) $\to$ `e2e_accuracy` (dataset subset/task evaluation) $\to$ `performance` (warmed-up before/after throughput/latency without profiling overhead).
