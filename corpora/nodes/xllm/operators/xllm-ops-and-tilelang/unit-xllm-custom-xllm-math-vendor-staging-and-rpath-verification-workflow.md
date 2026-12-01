---
category: workflow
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
id: unit-xllm-custom-xllm-math-vendor-staging-and-rpath-verification-workflow
inherits_from:
- unit-xllm-ops-custom-vendor-and-tilelang-pto-compiler-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:scripts/build_support/npu_ops.py#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:cmake/npu_runtime.cmake#L1-L27
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:xllm/_npu_runtime.py#L1-L71
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:tests/scripts/test_npu_ops_staging.py#L1-L120
  source_digest: 2ef577fd87e9a5f3ed09dbcb98e044112f1f318fa92e0564a11c4d8343252bb3
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:scripts/build_support/npu_ops.py
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L3
title: xLLM custom_xllm_math vendor staging, .xllm_ops_git_head revision lock, DT_RPATH
  injection, and RTLD_GLOBAL preload workflow
triggers:
  error_signatures:
  - NPU operator revision mismatch at
  - NPU_HOME_PATH and ASCEND_OPP_PATH select different operator installations
  - 'Incomplete NPU operator vendor: missing or empty'
  - 'Incomplete bundled xllm_ops: required library is missing'
  keywords:
  - stage_npu_ops_vendor
  - custom_xllm_math
  - .xllm_ops_git_head
  - libcust_opapi.so
  - xllm_configure_npu_runtime
  - configure_npu_runtime
  - preload_npu_ops
  - --disable-new-dtags
  - DT_RPATH
  - ASCEND_CUSTOM_OPP_PATH
---
## Multi-Stage Custom Vendor Staging & Runtime RPATH Verification Workflow

### Step 1: Verify Build-Time Toolkit Consistency & Submodule Revision Lock (`scripts/build_support/npu_ops.py`)
1. Resolve the active OPP directory from `ASCEND_OPP_PATH` or `${ASCEND_HOME_PATH}/opp` in `_vendor_path(env)` and enforce `(Path(NPU_HOME_PATH) / "opp").resolve() == opp` so CMake never links `libcust_opapi.so` from one toolkit while reading the revision marker from another.
2. Select `vendors/custom_xllm_math` when `op_api/include/aclnnop` exists (falling back to legacy `vendors/xllm` only if `custom_xllm_math` headers are absent) and read the target Git commit of `third_party/xllm_ops` via `_source_git_head(base_dir)`.
3. Stamp `.xllm_ops_git_head` inside the installed vendor directory during build and validate via `_validate_vendor()` that:
   - `.xllm_ops_git_head` matches `git -C third_party/xllm_ops rev-parse HEAD` byte-for-byte;
   - `op_api/lib/libcust_opapi.so`, `bin/set_env.bash`, and `version.info` exist and are non-empty;
   - `op_proto/*.so*`, `op_impl/ai_core/tbe/config/*.json`, `op_impl/ai_core/tbe/kernel/*.o`, and `op_impl/ai_core/tbe/op_tiling/*.so*` all contain non-empty artifacts.

### Step 2: Materialize Symlinks & Normalize Wheel Vendor Layout (`stage_npu_ops_vendor`)
1. Remove any stale `Path(extdir) / "opp"` subtree first (including when building non-NPU backends in a reused `setuptools` build directory).
2. Copy the validated vendor into a temporary staging directory under `extdir` using `shutil.copytree(vendor, staged_vendor, symlinks=False)` to materialize all symbolic links so the packaged wheel never depends on build-machine CANN paths.
3. Re-run `_validate_vendor(staged_vendor, source_git_head)` and atomically rename the staged tree into `<extdir>/opp/vendors/custom_xllm_math`.

### Step 3: Inject `$ORIGIN` RPATH & Force `DT_RPATH` on Executables (`cmake/npu_runtime.cmake`)
1. Call `xllm_configure_npu_runtime(<target>)` on both the C++ `xllm` server executable and Python C++ extension targets to prepend:
   ```cmake
   $ORIGIN/opp/vendors/custom_xllm_math/op_api/lib
   ```
   to both `BUILD_RPATH` and `INSTALL_RPATH`.
2. For `EXECUTABLE` targets (`xllm`), pass `LINKER:--disable-new-dtags` so the ELF binary emits `DT_RPATH` rather than `DT_RUNPATH`. Because glibc evaluates `DT_RPATH` **before** `LD_LIBRARY_PATH` when resolving `DT_NEEDED` before `main()`, the bundled `libcust_opapi.so` always wins over any stale global vendor in the host container's startup `LD_LIBRARY_PATH`.

### Step 4: Preload Bundled `libcust_opapi.so` with `RTLD_GLOBAL` for Python Launches (`xllm/_npu_runtime.py`)
1. Because Python extension modules keep default dtags (`DT_RUNPATH`, evaluated after startup `LD_LIBRARY_PATH`) and mutating `os.environ["LD_LIBRARY_PATH"]` inside Python only affects child processes, invoke `configure_npu_runtime(binary_path)` before importing C++ extensions.
2. Verify that `<binary_dir>/opp/vendors/custom_xllm_math/op_api/lib/libcust_opapi.so` and non-empty `op_impl`/`op_proto` directories exist, prepend `library_dir` to `LD_LIBRARY_PATH` and `vendor_root` to `ASCEND_CUSTOM_OPP_PATH`, and call `preload_npu_ops(library_path)` (`ctypes.CDLL(str(library_path), mode=ctypes.RTLD_GLOBAL)`) so the bundled `libcust_opapi.so` is already resident in the process symbol table before extension `DT_NEEDED` resolution.
