/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/* Clean-room engine-agnostic Direct-ELF launcher for Ascend ACL streams.
 *
 * [Role] Load linked device ET_EXEC binaries and dispatch kernels onto any
 *   caller-provided aclrtStream (compatible with vllm-ascend, sglang,
 *   vllm-omni, and native C++ xllm) without compile-time SDK headers or
 *   PyTorch/torch_npu linkage.
 * [Invariants] All AscendCL symbols are resolved lazily via POSIX dlopen/dlsym
 *   from libascendcl.so. Module and function handles carry monotonically
 *   increasing process-local generation IDs for dual-chain execution
 *   attribution.
 */

#include <atomic>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

using AclError = int32_t;
using AclRtBinHandle = void*;
using AclRtFuncHandle = void*;
using AclRtStream = void*;

struct AclLaunchArgsHandle;

using FnBinaryLoadFromFile = AclError (*)(const char*, void*, AclRtBinHandle*);
using FnBinaryUnload = AclError (*)(AclRtBinHandle);
using FnBinaryGetFunction = AclError (*)(AclRtBinHandle, const char*, AclRtFuncHandle*);
using FnLaunchKernel = AclError (*)(AclRtFuncHandle, uint32_t, void*, size_t, AclRtStream);

struct AclRuntimeTable {
    void* lib = nullptr;
    FnBinaryLoadFromFile load_from_file = nullptr;
    FnBinaryUnload unload = nullptr;
    FnBinaryGetFunction get_function = nullptr;
    FnLaunchKernel launch_kernel = nullptr;
    bool initialized = false;
    std::mutex mu;

    bool ensure_loaded() {
        std::lock_guard<std::mutex> lock(mu);
        if (initialized) {
            return lib != nullptr && load_from_file != nullptr && get_function != nullptr && launch_kernel != nullptr;
        }
        initialized = true;
        lib = dlopen("libascendcl.so", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) {
            return false;
        }
        load_from_file = reinterpret_cast<FnBinaryLoadFromFile>(dlsym(lib, "aclrtBinaryLoadFromFile"));
        unload = reinterpret_cast<FnBinaryUnload>(dlsym(lib, "aclrtBinaryUnload"));
        get_function = reinterpret_cast<FnBinaryGetFunction>(dlsym(lib, "aclrtBinaryGetFunction"));
        launch_kernel = reinterpret_cast<FnLaunchKernel>(dlsym(lib, "aclrtLaunchKernel"));
        return load_from_file != nullptr && get_function != nullptr && launch_kernel != nullptr;
    }
};

struct LoadedModule {
    AclRtBinHandle bin_handle = nullptr;
    uint64_t module_generation = 0;
    std::string abi_sha256;
    std::unordered_map<std::string, std::pair<AclRtFuncHandle, uint64_t>> functions;
};

AclRuntimeTable& runtime_table() {
    static AclRuntimeTable table;
    return table;
}

std::mutex& registry_mutex() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<uint64_t, LoadedModule>& module_registry() {
    static std::unordered_map<uint64_t, LoadedModule> registry;
    return registry;
}

std::atomic<uint64_t>& next_generation() {
    static std::atomic<uint64_t> counter{1};
    return counter;
}

}  // namespace

extern "C" {

struct MindieElfLoadReceipt {
    int32_t load_rc;
    int32_t lookup_rc;
    uint64_t module_generation;
    uint64_t function_generation;
    void* func_handle;
};

int32_t mindie_elf_runtime_available(void) {
    return runtime_table().ensure_loaded() ? 1 : 0;
}

int32_t mindie_elf_load_entry(
    const char* elf_path,
    const char* entry_name,
    const char* abi_sha256,
    MindieElfLoadReceipt* out_receipt
) {
    if (!elf_path || !entry_name || !abi_sha256 || !out_receipt) {
        return -1;
    }
    std::memset(out_receipt, 0, sizeof(*out_receipt));
    if (!runtime_table().ensure_loaded()) {
        out_receipt->load_rc = -2;
        return -2;
    }
    AclRtBinHandle bin = nullptr;
    AclError lrc = runtime_table().load_from_file(elf_path, nullptr, &bin);
    out_receipt->load_rc = lrc;
    if (lrc != 0 || !bin) {
        return lrc ? lrc : -3;
    }
    AclRtFuncHandle fn = nullptr;
    AclError frc = runtime_table().get_function(bin, entry_name, &fn);
    out_receipt->lookup_rc = frc;
    if (frc != 0 || !fn) {
        if (runtime_table().unload) {
            runtime_table().unload(bin);
        }
        return frc ? frc : -4;
    }
    const uint64_t mod_gen = next_generation().fetch_add(1, std::memory_order_relaxed);
    const uint64_t fn_gen = next_generation().fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(registry_mutex());
        LoadedModule mod;
        mod.bin_handle = bin;
        mod.module_generation = mod_gen;
        mod.abi_sha256 = abi_sha256;
        mod.functions.emplace(entry_name, std::make_pair(fn, fn_gen));
        module_registry().emplace(mod_gen, std::move(mod));
    }
    out_receipt->module_generation = mod_gen;
    out_receipt->function_generation = fn_gen;
    out_receipt->func_handle = fn;
    return 0;
}

int32_t mindie_elf_launch(
    void* func_handle,
    uint32_t block_dim,
    void* args_buf,
    size_t args_size,
    void* acl_stream
) {
    if (!func_handle || !args_buf || args_size == 0 || block_dim == 0) {
        return -1;
    }
    if (!runtime_table().ensure_loaded()) {
        return -2;
    }
    return runtime_table().launch_kernel(func_handle, block_dim, args_buf, args_size, acl_stream);
}

int32_t mindie_elf_unload(uint64_t module_generation) {
    AclRtBinHandle bin = nullptr;
    {
        std::lock_guard<std::mutex> lock(registry_mutex());
        auto it = module_registry().find(module_generation);
        if (it == module_registry().end()) {
            return -1;
        }
        bin = it->second.bin_handle;
        module_registry().erase(it);
    }
    if (bin && runtime_table().unload) {
        return runtime_table().unload(bin);
    }
    return 0;
}

}  // extern "C"
