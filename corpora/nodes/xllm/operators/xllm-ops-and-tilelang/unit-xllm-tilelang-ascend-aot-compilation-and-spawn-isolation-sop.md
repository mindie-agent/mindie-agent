---
category: sop
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
  repository: xLLM-AI/xllm
  revision: c77a313bfdd59c0f6e312558808c0de7d2a8d019
domain_path: xllm/operators/xllm-ops-and-tilelang
evidence_strength: software_contract
id: unit-xllm-tilelang-ascend-aot-compilation-and-spawn-isolation-sop
inherits_from:
- unit-xllm-ops-custom-vendor-and-tilelang-pto-compiler-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/compiler/tilelang/targets/ascend/kernel_family_builder.py#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/compiler/tilelang/targets/ascend/toolchain.py#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/compiler/tilelang_launcher.py#L1-L50
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:scripts/build_support/env.py#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/compiler/tilelang/tilelang_ascend_install.py#L1-L60
  source_digest: 6c1904fa17cfa1369dc36b79a005bf21bb3145c588c7034e63b7bf0f5310a869
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/compiler/tilelang/targets/ascend/kernel_family_builder.py
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L2
title: xLLM TileLang Ascend 18-kernel AOT compilation, bisheng dav-2201/dav-c310 flags,
  and ProcessPoolExecutor(spawn) isolation SOP
triggers:
  error_signatures:
  - Ascend variant build failed for variant
  - All variants in a TileLang kernel must share the same exported C ABI
  - Failed to parse exported entry ABI for symbol
  - Unsupported Ascend TileLang device
  - The binary version does not match [FUNC:PrintDavidCoreInfo]
  keywords:
  - tilelang_launcher.py
  - kernel_family_builder
  - split_qkv_rmsnorm_mrope
  - fused_gdn_gating
  - sfa_dcp_remap
  - ProcessPoolExecutor
  - dav-2201
  - dav-c310
  - variants.inc
  - registry.inc
  - TILELANG_ASCEND_WHEELS
  - GLIBC_2.38
---
## Standard Operating Procedure

1. **Prevent `torch_npu` Shared-Library Pollution in the Parent Build Process (`scripts/build_support/env.py`)**:
   - In `set_npu_envs()`, resolve `PYTORCH_NPU_INSTALL_PATH` strictly via `importlib.metadata.distribution("torch_npu")` and never execute `import torch_npu` inside the top-level build process.
   - Loading `torch_npu`'s `.so` into the build parent process pollutes `ProcessPoolExecutor(spawn)` worker state during TileLang/TVM IR lowering, causing TVM codegen to emit corrupted kernel C++ source for small `num_heads` specializations (`nh4`, `nh6`, `nh8` in `split_qkv_rmsnorm_mrope`).
   - Also ensure the top-level `include/torch_npu/torch_npu.h` symlink pointing to `include/torch_npu/csrc/libs/torch_npu.h` exists when building against pip `torch_npu` wheels.

2. **Bootstrap Clean Import Paths & Spawn-Isolated Worker Pools (`tilelang_launcher.py` & `kernel_family_builder.py`)**:
   - Launch AOT compilation via `xllm/compiler/tilelang_launcher.py compile-kernels`, which sets `sys.setrecursionlimit(10000)` and strips `xllm/compiler/` from `sys.path` so `xllm/compiler/triton` never shadows the external `triton` package.
   - In `build_kernel_family()`, always construct `ProcessPoolExecutor` with `multiprocessing.get_context("spawn")` and cap default worker concurrency via `default_tilelang_jobs()` ($\le 4\text{ CPUs}\to 1$, $\le 8\to 2$, $\le 16\to 4$, $\le 64\to 8$, $>64\to 16$ workers even on 640-core hosts). Linux's default `fork` inherits TVM lowering state and deadlocks after ~242 variants (`fused_gdn_gating` 240 + `rope` 2).

3. **Compile the 18 Registered Ascend TileLang AOT Kernel Families (`xllm/compiler/tilelang/targets/ascend/aot/`)**:
   - `kernel_registry.py` discovers all 18 `@register_kernel` `TilelangKernel` subclasses under `aot/`:
     - **Attention, RoPE & Remap (3)**: `rope`, `split_qkv_rmsnorm_mrope`, `sfa_dcp_remap`.
     - **Gated DeltaNet & Causal Conv1D (5)**: `causal_conv1d`, `causal_conv1d_decode`, `chunk_gated_delta_rule_fwd_h`, `fused_gdn_gating`, `fused_sigmoid_gating_delta_rule`.
     - **MTP, DSPark & Speculative Verification (9)**: `dspark_allocate_verify_prefixes`, `dspark_greedy_verify_commit`, `dspark_pack_verify_inputs`, `greedy_prefix_verify`, `mtp_greedy_commit`, `mtp_prepare_next_draft`, `mtp_sparse_metadata_update`, `spec_verify_attention_tiling_update`, `spec_verify_token_update`.
     - **Sampling (1)**: `apply_token_bitmask`.
   - Each variant worker (`_run_variant_worker`) calls `kernel_cls.generate_source(**specialization)`, rewrites the exported entry symbol to `{entry_name}__{variant_key}_call` and internal `__aicore__` / `_tiling` symbols with `__{variant_key}` suffixes (`abi_entry.py`), verifies identical `KernelAbi` across all variants of the family, and emits `variants.inc`, `registry.inc`, and `manifest.json`.

4. **Configure `bisheng` Architecture Flags for A2/A3 (`dav-2201`) vs A5 (`dav-c310`) (`toolchain.py`)**:
   - Map `--device a2` / `a3` to `--npu-arch=dav-2201 -O2 -std=c++17 -xasc -fPIC -DBACKEND_HYBM`.
   - Map `--device a5` to `--cce-aicore-arch=dav-c310 -DREGISTER_BASE -D__DAV_C310__ -O2 -std=gnu++17 -xcce --cce-auto-sync --cce-mask-opt -DL2_CACHE_HINT -DBACKEND_HYBM` with `0x8000` AI Core stack limits.
   - Always pass `-Dg_tilingKey=g_tilingKey__{kernel_name}_{variant_key}` per variant so linking multiple `.o` variants into `xllm` never collides on global tiling symbols.

5. **Handle Live Atlas A5 (`Ascend950DT_9582` / `dav-c310`) Wheel Selection & `GLIBC_2.38` Decoupling**:
   - **A5 Wheel Gap in `TILELANG_ASCEND_WHEELS`**: `xllm/compiler/tilelang/tilelang_ascend_install.py` maps `("a2", ...)` and `("a3", ...)` (`cann850` wheels) even though `get_ascend_platform()` returns `"a5"` when `acl.get_soc_name()` contains `ASCEND950`. On Atlas A5 with CANN 9.1+/9.2 and Python 3.12, install `tilelang-0.1.1.010+acendc_pto.cann910-cp312-cp312-linux_aarch64.whl` from `xLLM-AI/tilelang-ascend` release `v0.1.1.030-pre-release`.
   - **Host Compiler `GLIBC_2.38` vs Emitted `.o` Portability**: The `cann910` wheel's bundled host libraries (`libtvm.so`, `libtilelang.so`) require `GLIBC_2.38` (runnable in openEuler 24.03 A5 containers), whereas the 1,597 AOT `.o` objects emitted by `bisheng --cce-aicore-arch=dav-c310` across all 18 kernel families have zero `GLIBC_2.38` dependency (`GLIBC <= 2.34`) and can be linked and executed directly inside Ubuntu 22.04 (`GLIBC 2.35`) A5 containers.
   - **Avoid Unparameterized `@tilelang.jit` on A5**: Python `@tilelang.jit(target="ascendc")` defaults to `--cce-aicore-arch=dav-c220`, which fails on `Ascend950DT` at launch with `error code = 259 ... The binary version does not match [FUNC:PrintDavidCoreInfo]`; always compile A5 kernels via `tilelang_launcher.py compile-kernels --target ascend --device a5` (`dav-c310` / `-D__DAV_C310__`).
