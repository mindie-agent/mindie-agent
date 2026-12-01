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
domain_path: xllm/workflows/bringup-and-verification
evidence_strength: software_contract
id: unit-xllm-npu-vcpkg-cxx11-abi-and-container-build-sop
inherits_from:
- unit-xllm-ops-custom-vendor-and-tilelang-pto-compiler-axioms
- unit-xllm-cpp-runtime-aclgraph-and-xtensor-vmm-axioms
provenance:
  evidence_refs:
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:CMakeLists.txt#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:scripts/build_support/utils.py#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:scripts/build_support/install_dependencies.sh#L1-L120
  - xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:setup.py#L1-L120
  source_digest: ea1b663e6d4dcabe0789d09488d783c12d72062948d9b79b3b47838e428c8fb1
  source_locator: xLLM-AI/xllm@c77a313bfdd59c0f6e312558808c0de7d2a8d019:CMakeLists.txt
  source_type: ecosystem_repo
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
tier: L2
title: xLLM Ascend NPU build system, vcpkg dual-track CXX11 ABI, libruntime.so disambiguation,
  and Mooncake dependency SOP
triggers:
  error_signatures:
  - 'Failed to precompile xllm ops, error code:'
  - xllm_ops compilation requires CANN 8.5 or higher
  - Failed to find npu libruntime.so in
  - 'Submodule commit check failed. Repositories not correctly initialized:'
  - Go .* or newer is required by the enabled Mooncake HA backend
  keywords:
  - USE_CXX11_ABI
  - VCPKG_ROOT
  - NPU_RUNTIME_SO
  - libruntime.so
  - XLLM_OPS_GIT_HEAD_CACHED
  - .xllm_ops_git_head
  - yalantinglibs
  - CCACHE_MAXSIZE
  - XLLM_DEV_MODE
  - stage_mooncake_ha_runtime
---
## Standard Operating Procedure

1. **Align `USE_CXX11_ABI`, Dual-Track `vcpkg` Toolchain & `Protobuf` Include Precedence (`CMakeLists.txt`)**:
   - `xLLM` defaults to `option(USE_CXX11_ABI OFF)` (`USE_CXX11_ABI=0`, pre-C++11 ABI) and sets `CMAKE_TOOLCHAIN_FILE` before the first `project()` call.
   - When `$ENV{VCPKG_ROOT}` is unset, `FetchContent_Declare(vcpkg)` selects between two repositories based on `USE_CXX11_ABI`:
     - `USE_CXX11_ABI=0`: fetches custom `https://gitcode.com/xLLM-AI/vcpkg.git` at commit `ffc42e97c866ce9692f5c441394832b86548422c` (`disable cxx11_abi`).
     - `USE_CXX11_ABI=1`: fetches official `https://github.com/microsoft/vcpkg.git` (`2024.02.14`) and enables `Jemalloc::jemalloc` linking.
   - Always resolve vcpkg packages (`gflags`, `glog`, `folly`, `leveldb`, `OpenSSL`, `absl`, `Protobuf`, `gRPC`, `GTest`, `benchmark`, `nlohmann_json`, `OpenCV`, `FFMPEG`, `pybind11`) **before** `find_package(Torch REQUIRED)` to prevent linker symbol collisions, and inject `Protobuf_INCLUDE_DIRS` via `include_directories(BEFORE SYSTEM ...)` so vcpkg protobuf headers precede PyTorch's bundled older headers without overriding local `-I` paths.

2. **Synchronize `.xllm_ops_git_head` & Enforce CANN $\ge 8.5$ for NPU Precompile (`utils.py` & `CMakeLists.txt`)**:
   - Both `scripts/build_support/utils.py:_ensure_xllm_ops_rebuild_state("npu")` and `CMakeLists.txt` probe `$ASCEND_OPP_PATH/vendors/custom_xllm_math/op_api/include/aclnnop` (falling back to `vendors/xllm`) so marker reads and writes never diverge.
   - When the installed `.xllm_ops_git_head` differs from `third_party/xllm_ops` `HEAD`:
     - `utils.py` verifies `compiler/version.info` is CANN $\ge 8.5$ and atomically strips `XLLM_OPS_GIT_HEAD_CACHED:` from `build/cmake.<plat>-<impl>-<pyver>/CMakeCache.txt` via `os.replace()`.
     - During CMake configure, `CMakeLists.txt` executes `bash ${CMAKE_SOURCE_DIR}/third_party/xllm_ops/build.sh` and updates `.xllm_ops_git_head` and `XLLM_OPS_GIT_HEAD_CACHED` only after exit code `0`.
   - If switching branches or renaming/removing operators causes `opc` to fail with `xxx.json not generated` due to dangling targets in the incremental cache, run `rm -rf third_party/xllm_ops/build` (or `$XLLM_OPS_BUILD_DIR`) and re-run the build.

3. **Disambiguate `libruntime.so` from Internal `libruntime.a` & Configure ARM ELF RPATH**:
   - When `USE_NPU=ON`, `CMakeLists.txt` forces `USE_ASCEND_DIRECT=ON` (CANN 8.5+ ADXL engine for Mooncake), links `cust_opapi`, adds `-Wl,-rpath-link,$ENV{PYTORCH_INSTALL_PATH}/../torch.libs`, and resolves `NPU_RUNTIME_SO` explicitly via `find_library(NPU_RUNTIME_SO NAMES libruntime.so PATHS $ENV{ASCEND_TOOLKIT_HOME}/lib64 NO_DEFAULT_PATH)` so the linker never confuses CANN's `libruntime.so` with `xLLM`'s internal static `libruntime.a`.
   - On `DEVICE_ARCH="ARM"` (`aarch64`), `CMakeLists.txt` enables `-march=armv8.2-a+dotprod+crypto` (for Kunpeng 920 / Neoverse N1, falling back to `-march=native`) and explicitly sets `CMAKE_EXECUTABLE_FORMAT="ELF"` alongside `CMAKE_BUILD_RPATH` / `CMAKE_INSTALL_RPATH` `$ORIGIN` so Ninja's built-in RPATH editor succeeds on ARM toolchains.

4. **Install Mooncake System/Go Dependencies & Size `ccache` for Torch Translation Units (`install_dependencies.sh`)**:
   - Run `git submodule update --init --recursive` (checked by `_validate_submodules_or_exit`) and `bash scripts/build_support/install_dependencies.sh` to install `zstd`, `liburing`, `xxhash`, and `msgpack-cxx`, build `third_party/Mooncake/extern/yalantinglibs` with `-DYLT_ENABLE_IBV=ON` (patching `config.cmake` to `INTERFACE -libverbs`), and install the pinned `GOVER` Go toolchain into `${XDG_CACHE_HOME:-~/.cache}/xllm/go${GOVER}` for `stage_mooncake_ha_runtime` (`libetcd_wrapper.so`, `libk8s_lease_wrapper.so`).
   - Because single translation units including Torch headers emit tens of megabytes of object code and thrash the default 5 GB ccache limit, `configure_ccache()` sets `CCACHE_MAXSIZE="50G"` and `CCACHE_BASEDIR=get_base_dir()`. For local compile-only iteration, pass `-DXLLM_DEV_MODE=ON` (`-O1`), but never ship or benchmark binaries built with `XLLM_DEV_MODE=ON`.
