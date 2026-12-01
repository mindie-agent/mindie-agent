---
category: axiom
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
domain_path: xllm/concepts/architecture
evidence_strength: software_contract
id: unit-xllm-ops-custom-vendor-and-tilelang-pto-compiler-axioms
inherits_from: []
provenance:
  repository: xLLM-AI/xllm
  revision: c77a313bfdd59c0f6e312558808c0de7d2a8d019
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:scripts/build_support/npu_ops.py#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/platform/npu/vendor_paths.h#L1-L81
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/core/kernels/npu/tilelang/CMakeLists.txt#L1-L120
  - xLLM-AI/xllm-ops@32717633770e523782460c52db79af7f195ce575:build.sh#L1-L120
  - xLLM-AI/xllm-ops@32717633770e523782460c52db79af7f195ce575:xllm_ops/CMakeLists.txt#L1-L120
  source_digest: 2ef577fd87e9a5f3ed09dbcb98e044112f1f318fa92e0564a11c4d8343252bb3
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:scripts/build_support/npu_ops.py
  source_type: ecosystem_repo
  supersedes: []
revision: 3
schema: mindie-graded-unit/1
tier: L1
title: xLLM custom operator vendor (custom_xllm_math), A2/A3/A5 SoC matrix, .xllm_ops_git_head,
  and TileLang-Ascend 18 AOT kernel axioms
triggers:
  error_signatures:
  - ASCEND_CUSTOM_OPP_PATH vendor custom_xllm_math missing
  - aclnn operator symbol lookup error libcust_opapi.so
  - TileLang PTO pass compilation failed
  keywords:
  - custom_xllm_math
  - xllm_ops
  - tilelang_ascend
  - build_aclnn
  - aclnnRecConstrainedTopK
  - mega_gdn_decode
---
## Core Invariants

1. **`custom_xllm_math` Vendor Packaging & `.xllm_ops_git_head` Revision Gate (`npu_ops.py` & `vendor_paths.h`)**:
   - `xllm-ops` compiles custom AscendC/Catlass operators into `cann-ops-xllm-custom*.run` and installs them under `${ASCEND_HOME_PATH}/opp/vendors/custom_xllm_math` (`build.sh` removes any stale `custom_xllm_math` tree before `.run` extraction and prepends `custom_xllm_math` to `vendors/config.ini` `load_priority`).
   - Both CMake (`CMakeLists.txt`) and `scripts/build_support/npu_ops.py` enforce a strict git-HEAD marker check against `vendors/custom_xllm_math/.xllm_ops_git_head`. During wheel staging, `_validate_vendor` verifies non-empty `.xllm_ops_git_head` matching `third_party/xllm_ops` `HEAD`, `op_api/lib/libcust_opapi.so`, `bin/set_env.bash`, `version.info`, and non-empty `op_proto/*.so*`, `op_impl/ai_core/tbe/{config/*.json,kernel/*.o,op_tiling/*.so*}`.
   - At runtime, `bundled_npu_vendor_paths` (`xllm/core/platform/npu/vendor_paths.h`) orders `ASCEND_CUSTOM_OPP_PATH` as `["custom_xllm_math", "custom_transformer", "glm_next_transformer"]` for native C++ execution and `["glm_next_transformer", "custom_transformer", "custom_xllm_math"]` for Python execution.

2. **A2 (`ascend910b`) / A3 (`ascend910_93`) / A5 (`ascend950`) SoC Mapping & Operator Matrix (`xllm-ops/build.sh` & `xllm_ops/CMakeLists.txt`)**:
   - `detect_soc_version()` in `xllm-ops/build.sh` maps `torch_npu._C._npu_get_soc_version()` as: `soc <= 250 -> ascend910b` (Atlas A2, `arch32`), `soc == 260 -> ascend950` (Atlas A5 / `Ascend950PR_9599`, `arch35` with `BUILD_WITH_3_8_PACKAGE=ON`), and `soc > 250 (!= 260) -> ascend910_93` (Atlas A3 / Ascend 910C, `arch32`).
   - Before compiling Catlass-based kernels, `patch_catlass_compat()` idempotently strips `AscendC::` prefixes from `DT_FLOAT16`, `DT_BF16`, and `DT_FLOAT` in `block_epilogue_dequant.hpp` to prevent CANN macro expansion errors (`AscendC::0`).
   - `xllm_ops` provides custom kernels across `attention/` (`compressor`, `inplace_partial_rotary_mul`, `kv_quant_sparse_flash_attention_va`, `lightning_indexer`, `quant_lightning_indexer`, `quant_lightning_indexer_metadata`, `laser_attention`, `sparse_attn_sharedkv`, `sparse_flash_attention_lse`, `reshape_and_cache_a5`), `moe/` (`moe_gating_top_k_hash`, `moe_grouped_matmul_swiglu_quant`, `moe_init_routing_v3`), `gmm/`, `ffn/`, and `beam_search_rec` / `rec_constrained_topk_fused`, plus `build_flash_linear_attention.sh` (`mega_gdn` kernels) and `build_ops_transformer.sh` (skipped on `ascend310p`).

3. **TileLang-Ascend 18 AOT Runtime Kernels (`xllm/core/kernels/npu/tilelang/CMakeLists.txt`)**:
   - `tilelang_import_kernel_manifest` validates `manifest.json` (`schema_version == 2`), `variants.inc`, `registry.inc`, and precompiled external kernel `.o` binaries under `${CMAKE_BINARY_DIR}/xllm/compiler/tilelang/targets/ascend/<name>/manifest.json`.
   - Exactly **18 TileLang-Ascend AOT kernels** are registered via `tilelang_register_runtime_kernel` into `tilelang_kernels`: `apply_token_bitmask`, `rope`, `greedy_prefix_verify`, `dspark_allocate_verify_prefixes`, `dspark_pack_verify_inputs`, `dspark_greedy_verify_commit`, `spec_verify_attention_tiling_update`, `mtp_prepare_next_draft`, `mtp_greedy_commit`, `mtp_sparse_metadata_update`, `spec_verify_token_update`, `fused_gdn_gating`, `split_qkv_rmsnorm_mrope`, `chunk_gated_delta_rule_fwd_h`, `causal_conv1d_decode`, `causal_conv1d`, `fused_sigmoid_gating_delta_rule`, and `sfa_dcp_remap`.
