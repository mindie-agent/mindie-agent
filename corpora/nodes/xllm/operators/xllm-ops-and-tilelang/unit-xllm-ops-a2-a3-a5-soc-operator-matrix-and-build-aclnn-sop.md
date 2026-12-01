---
category: sop
conditions:
  framework: xllm
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
domain_path: xllm/operators/xllm-ops-and-tilelang
evidence_strength: software_contract
id: unit-xllm-ops-a2-a3-a5-soc-operator-matrix-and-build-aclnn-sop
inherits_from:
- unit-xllm-ops-custom-vendor-and-tilelang-pto-compiler-axioms
provenance:
  repository: xLLM-AI/xllm-ops
  revision: 32717633770e523782460c52db79af7f195ce575
  evidence_refs:
  - xLLM-AI/xllm-ops@32717633770e523782460c52db79af7f195ce575:xllm_ops/build_aclnn.sh#L1-L120
  - xLLM-AI/xllm-ops@32717633770e523782460c52db79af7f195ce575:build.sh#L1-L120
  - xLLM-AI/xllm-ops@32717633770e523782460c52db79af7f195ce575:build_ops_transformer.sh#L1-L120
  - xLLM-AI/xllm-ops@32717633770e523782460c52db79af7f195ce575:cmake/func.cmake#L230-L255
  source_digest: c6fc2b284d2b7b325916cd44eb34fa1bd3a0a831a6bfaea55bc046fe8da2339c
  source_locator: xLLM-AI/xllm-ops@32717633770e523782460c52db79af7f195ce575:xllm_ops/build_aclnn.sh
  source_type: ecosystem_repo
  supersedes: []
revision: 3
schema: mindie-graded-unit/1
tier: L2
title: xLLM-Ops A2/A3/A5 SoC operator matrix, _npu_get_soc_version routing, CANN >=
  9.0 gating, and build_aclnn SOP
triggers:
  error_signatures:
  - expected unqualified-id before numeric constant
  - skip mega_chunk_gdn and kda cp ops for CANN version
  - 'ERROR: expected 1 installer, got'
  - ops-transformer submodule not initialized
  - Op[type=CausalConv1d] invalid input nums[8], which should be equal to input nums[12]
    in op store
  keywords:
  - _npu_get_soc_version
  - build_aclnn.sh
  - ascend910b
  - ascend910_93
  - ascend950
  - custom_xllm_math
  - reshape_and_cache_a5
  - mega_chunk_gdn
  - dispatch_ffn_combine
  - moe_mega
  - FLA_NPU_DISABLE_PTH
  - aic-ascend950-ops-info.json
---
## Standard Operating Procedure

1. **Resolve Target Ascend SoC via `_npu_get_soc_version()` (`build.sh`)**:
   - When neither `--compute-unit` (`-c`) nor `SOC_VERSION` is explicitly passed, `detect_soc_version()` in `build.sh` queries `torch_npu._C._npu_get_soc_version()` and maps numeric SoC IDs deterministically:
     - `soc <= 250` $\to$ `ascend910b` (Atlas A2 series)
     - `soc == 260` $\to$ `ascend950` (Atlas A5 series, compiled under real architecture `ascend910_95`)
     - `soc > 250` and `soc != 260` $\to$ `ascend910_93` (Atlas A3 / Ascend 910C dual-Die series)
   - Multi-target compilation is supported by passing semicolon-delimited targets (`-c "ascend910b;ascend310p"`), which `resolve_soc_version_list()` iterates over sequentially.

2. **Apply Idempotent Catlass Preprocessor Patch Before `build_aclnn.sh` (`patch_catlass_compat`)**:
   - CANN's `kernel_type.h` defines `DT_FLOAT`, `DT_FLOAT16`, and `DT_BF16` as C preprocessor integer macros (`#define DT_FLOAT 0`), which causes `AscendC::DT_FLOAT` in `third_party/catlass/include/catlass/epilogue/block/block_epilogue_dequant.hpp` to expand into invalid `AscendC::0` (`expected unqualified-id`).
   - Always let `prepare_build_env()` execute `patch_catlass_compat` (stripping `AscendC::` in longest-match order `DT_FLOAT16` $\to$ `DT_BF16` $\to$ `DT_FLOAT`) and export `CPATH=${ABSOLUTE_CATLASS_PATH}:${CPATH}` before compiling operators.

3. **Enforce Per-SoC Operator Matrix & CANN $\ge 9.0$ Version Gates (`xllm_ops/build_aclnn.sh`)**:
   - **Atlas 300I Duo (`ascend310p`, 2 ops)**: Compiles only `causal_conv1d_v310` and `recurrent_gated_delta_rule_v310`; skips `build_ops_transformer.sh` because `quant_lightning_indexer_v2` is not registered for 310P.
   - **Atlas A2 (`ascend910b`, 52 ops)**: Compiles 24 open/CANN-extended attention/MoE/HC kernels plus 28 in-house JD operators (including `moe_init_routing_v3`, `mega_chunk_gdn`, `xllm_chunk_kda_fwd_prepare`, `pre_process_fwd_kernel_merged`, `merge_fwd_bwd_kernel`).
   - **Atlas A3 (`ascend910_93`, up to 58 ops)**:
     - Base set of **54 operators**, adding A3-specific Virtual-Address (`_va`) and decode kernels (`smla_va`, `smla_va_metadata`, `hc_pre_va`, `dispatch_gmm_combine_decode`, `kv_quant_sparse_flash_attention_va`, `rms_norm_cast_va`, `mega_gdn_mtp_decode_varlen`, `dequant_situ_quant`).
     - **CANN $\ge 9.0$ Gate**: `get_cann_toolkit_version()` parses `Version=` from `${ASCEND_TOOLKIT_HOME}/toolkit/version.info` (or `${ASCEND_HOME_PATH}/version.info`). Only when major version $\ge 9$ does A3 append the **4 GDN/KDA CP operators** (`mega_chunk_gdn`, `xllm_chunk_kda_fwd_prepare`, `pre_process_fwd_kernel_merged`, `merge_fwd_bwd_kernel`) to reach **58 operators**.
   - **Atlas A5 (`ascend950`, 45 ops)**:
     - Adds `reshape_and_cache_a5` for A5 paged cache layout and includes `mega_chunk_gdn` and KDA CP operators unconditionally.
     - **A5 MoE Replacement**: Omits `dispatch_ffn_combine` (replaced on A5 by `mega_moe` / `moe_mega` from `ops-transformer`) and omits `x_attention_tl` (not adapted to A5). Keeps `dequant_swiglu_quant` in the custom bundle to prevent accuracy regressions against the built-in CANN header.

4. **Clean Stale Vendor Tree & Update `vendors/config.ini` After `.run` Installation**:
   - Remove any existing `${ASCEND_HOME_PATH}/opp/vendors/custom_xllm_math` directory before executing `./cann-ops-xllm-custom*.run --install-path="${ASCEND_HOME_PATH}/opp"` so new top-level `op_impl` subdirectories do not abort the generated installer under `set -e`.
   - Because `.run --install-path` only writes `bin/set_env.bash` and does not update `${ASCEND_HOME_PATH}/opp/vendors/config.ini`, run `update_vendor_config` to prepend `custom_xllm_math` (and `custom_transformer` after `build_ops_transformer.sh`) to `load_priority=` in `vendors/config.ini`.

5. **Enforce Verified Live Atlas A5 (`Ascend950DT_9582` / CANN `9.2.0` / `soc_version=260`) Build & Runtime Guards**:
   - **`FLA_NPU_DISABLE_PTH=1` Against `fla_npu_opp_env.pth` Shadowing**: `vllm-ascend` A5 containers ship `fla_npu_opp_env.pth` in Python `site-packages`, which prepends `fla_npu/opp/vendors/fla_npu_transformer` to `ASCEND_CUSTOM_OPP_PATH` at interpreter startup and shadows `xllm-ops`'s 8-input `CausalConv1d` with a 12-input schema (`EZ1001: Op[type=CausalConv1d] invalid input nums[8], which should be equal to input nums[12] in op store`). Always export `FLA_NPU_DISABLE_PTH=1` (or strip `fla_npu` entries from `ASCEND_CUSTOM_OPP_PATH`) before running `xllm-ops` or `xllm`.
   - **Incremental `aic-ascend950-ops-info.json` Dependency Hygiene (`cmake/func.cmake:244`)**: `add_custom_command(OUTPUT ${OPS_INFO_JSON} ...)` lacks `DEPENDS ${OPS_INFO_INI} ${OPS_INFO_INNER_INI} ${OPS_INFO_EXCLUDE_INI}`, so switching from a subset build (`-n <ops>`) to a full 45-op build reuses the stale 1-op `aic-ascend950-ops-info.json`. Always delete `build/autogen/aic-*-ops-info.json` before expanding the operator list (or add the three `.ini` files to `DEPENDS`).
   - **Container `SOC_VERSION` Normalization & Parallel Protobuf Build**: A5 containers often pre-export `SOC_VERSION=ascend950dt_9582`; explicitly pass `-c ascend950` (or `export SOC_VERSION=ascend950`) to `build.sh` so `build_aclnn.sh` matches the `"ascend950"` case, and export `CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)` so `ascend_protobuf_build_xllm` (`ExternalProject_Add`) compiles in parallel instead of single-threaded `cmake --build .`.
