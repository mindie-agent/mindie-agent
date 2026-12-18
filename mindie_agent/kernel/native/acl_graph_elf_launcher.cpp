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

/* Clean-room dual-mode Direct-ELF & shared-lib launcher for Ascend ACL streams.
 *
 * [Role] Load linked device ET_EXEC binaries and dispatch kernels onto:
 *   1. Any caller-provided aclrtStream via lazy POSIX dlopen/dlsym of
 *      libascendcl.so (default mode, zero PyTorch/torch_npu/SDK compile deps,
 *      compatible with vllm-ascend, sglang, vllm-omni, and native C++ xllm).
 *   2. PyTorch / torch_npu's async TaskQueue and ACLGraph (torch.npu.NPUGraph)
 *      capture pipeline via OpCommand::RunOpApiV2 and getCurrentNPUStream()
 *      when compiled with -DMINDIE_TORCH_NPU_QUEUE=1.
 * [Invariants] All AscendCL symbols are resolved lazily via dlopen/dlsym from
 *   libascendcl.so. Module and function handles carry monotonically increasing
 *   process-local generation IDs for dual-chain execution attribution. Under
 *   MINDIE_TORCH_NPU_QUEUE=1, all host argument buffers and optional callback
 *   contexts are copied by value into the enqueued OpCommand closure so async
 *   TaskQueue dispatch is lifetime-safe and NPUGraph-capturable.
 */

#include <atomic>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(MINDIE_TORCH_NPU_QUEUE) && MINDIE_TORCH_NPU_QUEUE
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#endif

namespace {

using AclError = int32_t;
using AclRtBinHandle = void*;
using AclRtFuncHandle = void*;
using AclRtStream = void*;
using AclMdlRI = void*;
using AclRtCallback = void (*)(void*);

using FnBinaryLoadFromFile = AclError (*)(const char*, void*, AclRtBinHandle*);
using FnBinaryLoadFromData = AclError (*)(const void*, size_t, const void*, AclRtBinHandle*);
using FnBinaryUnload = AclError (*)(AclRtBinHandle);
using FnBinaryGetFunction = AclError (*)(AclRtBinHandle, const char*, AclRtFuncHandle*);
using FnLaunchKernelWithHostArgs = AclError (*)(
    AclRtFuncHandle, uint32_t, AclRtStream, void*, void*, size_t, void*, size_t
);
using FnCaptureGetInfo = AclError (*)(AclRtStream, int32_t*, AclMdlRI*);
using FnDestroyRegisterCallback = AclError (*)(AclMdlRI, AclRtCallback, void*);

constexpr int32_t kErrInvalidArg = -1;
constexpr int32_t kErrRuntimeUnavailable = -2;
constexpr int32_t kErrLoadFailed = -3;
constexpr int32_t kErrLookupFailed = -4;
#if defined(MINDIE_TORCH_NPU_QUEUE) && MINDIE_TORCH_NPU_QUEUE
constexpr int32_t kErrQueueException = -5;
#endif
constexpr int32_t kErrStaleOrUnknownModule = -6;
constexpr int32_t kErrHostArgsUnsupported = -7;

constexpr int32_t kAclCaptureStatusActive = 1;

constexpr uint32_t kDefaultReplicatedShards = 8U;
constexpr size_t kDefaultReplicatedShardStride = 512U;
constexpr uint32_t kMaxReplicatedShards = 64U;
constexpr size_t kMinReplicatedShardStride = 64U;
constexpr size_t kMaxReplicatedTotalBytes = 65536U;

struct AclRuntimeTable {
    void* lib = nullptr;
    FnBinaryLoadFromFile load_from_file = nullptr;
    FnBinaryLoadFromData load_from_data = nullptr;
    FnBinaryUnload unload = nullptr;
    FnBinaryGetFunction get_function = nullptr;
    FnLaunchKernelWithHostArgs launch_kernel_with_host_args = nullptr;
    FnCaptureGetInfo capture_get_info = nullptr;
    FnDestroyRegisterCallback destroy_register_callback = nullptr;
    bool initialized = false;
    std::mutex mu;

    bool ensure_loaded() {
        std::lock_guard<std::mutex> lock(mu);
        if (initialized) {
            return lib != nullptr && load_from_file != nullptr && get_function != nullptr &&
                   launch_kernel_with_host_args != nullptr;
        }
        initialized = true;
        lib = dlopen("libascendcl.so", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) {
            return false;
        }
        load_from_file = reinterpret_cast<FnBinaryLoadFromFile>(dlsym(lib, "aclrtBinaryLoadFromFile"));
        load_from_data = reinterpret_cast<FnBinaryLoadFromData>(dlsym(lib, "aclrtBinaryLoadFromData"));
        unload = reinterpret_cast<FnBinaryUnload>(dlsym(lib, "aclrtBinaryUnLoad"));
        if (!unload) {
            unload = reinterpret_cast<FnBinaryUnload>(dlsym(lib, "aclrtBinaryUnload"));
        }
        get_function = reinterpret_cast<FnBinaryGetFunction>(dlsym(lib, "aclrtBinaryGetFunction"));
        launch_kernel_with_host_args =
            reinterpret_cast<FnLaunchKernelWithHostArgs>(dlsym(lib, "aclrtLaunchKernelWithHostArgs"));
        capture_get_info = reinterpret_cast<FnCaptureGetInfo>(dlsym(lib, "aclmdlRICaptureGetInfo"));
        destroy_register_callback =
            reinterpret_cast<FnDestroyRegisterCallback>(dlsym(lib, "aclmdlRIDestroyRegisterCallback"));
        return load_from_file != nullptr && get_function != nullptr &&
               launch_kernel_with_host_args != nullptr;
    }

    AclError dispatch_host_args(
        AclRtFuncHandle fn,
        uint32_t block_dim,
        const void* args_data,
        size_t args_size,
        AclRtStream stream
    ) const {
        if (launch_kernel_with_host_args == nullptr) {
            return kErrHostArgsUnsupported;
        }
        return launch_kernel_with_host_args(
            fn, block_dim, stream, nullptr, const_cast<void*>(args_data), args_size, nullptr, 0U
        );
    }
};

struct ModuleSlot {
    AclRtBinHandle bin_handle = nullptr;
    uint64_t module_generation = 0;
    std::string abi_sha256;
    std::unordered_map<AclRtFuncHandle, uint64_t> func_generations;
    std::atomic<uint32_t> refcount{1U};
    std::atomic<bool> unload_requested{false};
    std::mutex graph_mu;
    std::unordered_set<AclMdlRI> bound_graphs;
};

AclRuntimeTable& runtime_table() {
    static AclRuntimeTable table;
    return table;
}

std::mutex& registry_mutex() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<uint64_t, ModuleSlot*>& module_registry() {
    static std::unordered_map<uint64_t, ModuleSlot*> registry;
    return registry;
}

std::unordered_map<AclRtFuncHandle, ModuleSlot*>& func_registry() {
    static std::unordered_map<AclRtFuncHandle, ModuleSlot*> registry;
    return registry;
}

std::unordered_map<uint64_t, ModuleSlot*>& live_slots() {
    static std::unordered_map<uint64_t, ModuleSlot*> slots;
    return slots;
}

std::atomic<uint64_t>& next_generation() {
    static std::atomic<uint64_t> counter{1};
    return counter;
}

ModuleSlot* acquire_module(AclRtFuncHandle handle, uint64_t expected_gen) {
    if (!handle) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto it = func_registry().find(handle);
    if (it == func_registry().end()) {
        return nullptr;
    }
    ModuleSlot* slot = it->second;
    if (!slot || slot->unload_requested.load(std::memory_order_acquire)) {
        return nullptr;
    }
    if (slot->func_generations.find(handle) == slot->func_generations.end()) {
        return nullptr;
    }
    if (expected_gen != 0ULL && slot->module_generation != expected_gen) {
        return nullptr;
    }
    slot->refcount.fetch_add(1U, std::memory_order_acq_rel);
    return slot;
}

AclError release_module(ModuleSlot* slot) {
    if (!slot) {
        return 0;
    }
    const uint32_t prev = slot->refcount.fetch_sub(1U, std::memory_order_acq_rel);
    if (prev != 1U) {
        return 0;
    }
    {
        std::lock_guard<std::mutex> lock(registry_mutex());
        live_slots().erase(slot->module_generation);
    }
    AclRtBinHandle bin = slot->bin_handle;
    delete slot;
    if (bin && runtime_table().unload) {
        return runtime_table().unload(bin);
    }
    return 0;
}

struct ModuleRef {
    ModuleSlot* slot = nullptr;

    ModuleRef() = default;
    explicit ModuleRef(ModuleSlot* acquired) : slot(acquired) {}

    ModuleRef(const ModuleRef& other) : slot(other.slot) {
        if (slot) {
            slot->refcount.fetch_add(1U, std::memory_order_acq_rel);
        }
    }

    ModuleRef(ModuleRef&& other) noexcept : slot(other.slot) {
        other.slot = nullptr;
    }

    ModuleRef& operator=(const ModuleRef& other) {
        if (this != &other) {
            ModuleSlot* next = other.slot;
            if (next) {
                next->refcount.fetch_add(1U, std::memory_order_acq_rel);
            }
            release_module(slot);
            slot = next;
        }
        return *this;
    }

    ModuleRef& operator=(ModuleRef&& other) noexcept {
        if (this != &other) {
            release_module(slot);
            slot = other.slot;
            other.slot = nullptr;
        }
        return *this;
    }

    ~ModuleRef() {
        release_module(slot);
    }

    ModuleSlot* get() const {
        return slot;
    }
};

struct GraphPinContext {
    ModuleSlot* slot;
    AclMdlRI model_ri;
};

void graph_destroy_release_cb(void* user_data) {
    auto* ctx = static_cast<GraphPinContext*>(user_data);
    if (!ctx) {
        return;
    }
    ModuleSlot* slot = ctx->slot;
    AclMdlRI model_ri = ctx->model_ri;
    delete ctx;
    if (!slot) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(slot->graph_mu);
        slot->bound_graphs.erase(model_ri);
    }
    release_module(slot);
}

void pin_module_to_capturing_stream(ModuleSlot* slot, AclRtStream stream) {
    auto& rt = runtime_table();
    if (!slot || !stream || !rt.capture_get_info) {
        return;
    }
    int32_t capture_status = 0;
    AclMdlRI model_ri = nullptr;
    const AclError irc = rt.capture_get_info(stream, &capture_status, &model_ri);
    if (irc != 0 || capture_status != kAclCaptureStatusActive || !model_ri) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(slot->graph_mu);
        if (slot->bound_graphs.find(model_ri) != slot->bound_graphs.end()) {
            return;
        }
        slot->bound_graphs.insert(model_ri);
    }
    // Retain module across captured ACLGraph lifetime until aclmdlRIDestroy fires.
    slot->refcount.fetch_add(1U, std::memory_order_acq_rel);
    if (!rt.destroy_register_callback) {
        return;
    }
    auto* ctx = new GraphPinContext{slot, model_ri};
    const AclError crc = rt.destroy_register_callback(model_ri, &graph_destroy_release_cb, ctx);
    if (crc != 0) {
        delete ctx;
    }
}

AclError dispatch_with_slot(
    ModuleSlot* slot,
    AclRtFuncHandle fn,
    uint32_t block_dim,
    const void* args_data,
    size_t args_size,
    AclRtStream stream
) {
    pin_module_to_capturing_stream(slot, stream);
    return runtime_table().dispatch_host_args(fn, block_dim, args_data, args_size, stream);
}

bool build_replicated_args_buffer(
    const void* args_buf,
    size_t args_size,
    uint32_t num_shards,
    size_t shard_stride,
    std::vector<uint8_t>* out_buf
) {
    if (!args_buf || args_size == 0 || !out_buf) {
        return false;
    }
    const uint32_t shards = num_shards == 0U ? kDefaultReplicatedShards : num_shards;
    const size_t stride = shard_stride == 0U ? kDefaultReplicatedShardStride : shard_stride;
    if (shards > kMaxReplicatedShards || stride < kMinReplicatedShardStride || (stride & (stride - 1U)) != 0U) {
        return false;
    }
    if (args_size > stride) {
        return false;
    }
    const size_t total = static_cast<size_t>(shards) * stride;
    if (total == 0U || total > kMaxReplicatedTotalBytes) {
        return false;
    }
    out_buf->assign(total, 0U);
    for (uint32_t s = 0U; s < shards; ++s) {
        std::memcpy(out_buf->data() + static_cast<size_t>(s) * stride, args_buf, args_size);
    }
    return true;
}

int32_t register_loaded_module(
    AclRtBinHandle bin,
    const char* entry_name,
    const char* abi_sha256,
    int32_t* out_lookup_rc,
    uint64_t* out_mod_gen,
    uint64_t* out_fn_gen,
    void** out_func_handle
) {
    AclRtFuncHandle fn = nullptr;
    const AclError frc = runtime_table().get_function(bin, entry_name, &fn);
    *out_lookup_rc = frc;
    if (frc != 0 || !fn) {
        if (runtime_table().unload) {
            runtime_table().unload(bin);
        }
        return frc ? frc : kErrLookupFailed;
    }
    const uint64_t mod_gen = next_generation().fetch_add(1, std::memory_order_relaxed);
    const uint64_t fn_gen = next_generation().fetch_add(1, std::memory_order_relaxed);
    auto* slot = new ModuleSlot();
    slot->bin_handle = bin;
    slot->module_generation = mod_gen;
    slot->abi_sha256 = abi_sha256;
    slot->func_generations.emplace(fn, fn_gen);
    {
        std::lock_guard<std::mutex> lock(registry_mutex());
        module_registry().emplace(mod_gen, slot);
        live_slots().emplace(mod_gen, slot);
        func_registry().emplace(fn, slot);
    }
    *out_mod_gen = mod_gen;
    *out_fn_gen = fn_gen;
    *out_func_handle = fn;
    return 0;
}

int32_t launch_direct_impl(
    void* func_handle,
    uint64_t expected_gen,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    void* acl_stream
) {
    if (!func_handle || !args_buf || args_size == 0 || block_dim == 0) {
        return kErrInvalidArg;
    }
    if (!runtime_table().ensure_loaded()) {
        return kErrRuntimeUnavailable;
    }
    ModuleSlot* slot = acquire_module(func_handle, expected_gen);
    if (!slot) {
        return kErrStaleOrUnknownModule;
    }
    const AclError rc = dispatch_with_slot(slot, func_handle, block_dim, args_buf, args_size, acl_stream);
    release_module(slot);
    return rc;
}

int32_t launch_replicated_impl(
    void* func_handle,
    uint64_t expected_gen,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    uint32_t num_shards,
    size_t shard_stride,
    void* acl_stream
) {
    if (!func_handle || block_dim == 0) {
        return kErrInvalidArg;
    }
    std::vector<uint8_t> replicated;
    if (!build_replicated_args_buffer(args_buf, args_size, num_shards, shard_stride, &replicated)) {
        return kErrInvalidArg;
    }
    if (!runtime_table().ensure_loaded()) {
        return kErrRuntimeUnavailable;
    }
    ModuleSlot* slot = acquire_module(func_handle, expected_gen);
    if (!slot) {
        return kErrStaleOrUnknownModule;
    }
    const AclError rc = dispatch_with_slot(
        slot, func_handle, block_dim, replicated.data(), replicated.size(), acl_stream
    );
    release_module(slot);
    return rc;
}

#if defined(MINDIE_TORCH_NPU_QUEUE) && MINDIE_TORCH_NPU_QUEUE

int32_t launch_torch_npu_impl(
    void* func_handle,
    uint64_t expected_gen,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    const char* op_name
) {
    if (!func_handle || block_dim == 0 || ((args_buf == nullptr) != (args_size == 0U))) {
        return kErrInvalidArg;
    }
    if (!runtime_table().ensure_loaded()) {
        return kErrRuntimeUnavailable;
    }
    ModuleSlot* slot = acquire_module(func_handle, expected_gen);
    if (!slot) {
        return kErrStaleOrUnknownModule;
    }
    ModuleRef mod_ref(slot);
    try {
        std::vector<uint8_t> args_copy;
        if (args_size > 0) {
            args_copy.resize(args_size);
            std::memcpy(args_copy.data(), args_buf, args_size);
        }
        const std::string name =
            (op_name && op_name[0] != '\0') ? std::string(op_name) : std::string("MindieDirectElf");
        aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
        at_npu::native::OpCommand::RunOpApiV2(
            name,
            [mod_ref = std::move(mod_ref), func_handle, block_dim, args_copy = std::move(args_copy), stream]() -> int {
                const void* payload = args_copy.empty() ? nullptr : static_cast<const void*>(args_copy.data());
                return static_cast<int>(dispatch_with_slot(
                    mod_ref.get(), func_handle, block_dim, payload, args_copy.size(), static_cast<AclRtStream>(stream)
                ));
            },
            false
        );
        return 0;
    } catch (...) {
        return kErrQueueException;
    }
}

int32_t launch_replicated_torch_npu_impl(
    void* func_handle,
    uint64_t expected_gen,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    uint32_t num_shards,
    size_t shard_stride,
    const char* op_name
) {
    if (!func_handle || block_dim == 0) {
        return kErrInvalidArg;
    }
    std::vector<uint8_t> replicated;
    if (!build_replicated_args_buffer(args_buf, args_size, num_shards, shard_stride, &replicated)) {
        return kErrInvalidArg;
    }
    if (!runtime_table().ensure_loaded()) {
        return kErrRuntimeUnavailable;
    }
    ModuleSlot* slot = acquire_module(func_handle, expected_gen);
    if (!slot) {
        return kErrStaleOrUnknownModule;
    }
    ModuleRef mod_ref(slot);
    try {
        const std::string name =
            (op_name && op_name[0] != '\0') ? std::string(op_name) : std::string("MindieDirectElfReplicated");
        aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
        at_npu::native::OpCommand::RunOpApiV2(
            name,
            [mod_ref = std::move(mod_ref), func_handle, block_dim, replicated = std::move(replicated), stream]() -> int {
                return static_cast<int>(dispatch_with_slot(
                    mod_ref.get(),
                    func_handle,
                    block_dim,
                    static_cast<const void*>(replicated.data()),
                    replicated.size(),
                    static_cast<AclRtStream>(stream)
                ));
            },
            false
        );
        return 0;
    } catch (...) {
        return kErrQueueException;
    }
}

#endif  // MINDIE_TORCH_NPU_QUEUE

}  // namespace

extern "C" {

struct MindieElfLoadReceipt {
    int32_t load_rc;
    int32_t lookup_rc;
    uint64_t module_generation;
    uint64_t function_generation;
    void* func_handle;
};

using MindieSoLaunchFn = int32_t (*)(void* acl_stream, void* user_ctx);

int32_t mindie_elf_runtime_available(void) {
    return runtime_table().ensure_loaded() ? 1 : 0;
}

int32_t mindie_elf_torch_npu_queue_available(void) {
#if defined(MINDIE_TORCH_NPU_QUEUE) && MINDIE_TORCH_NPU_QUEUE
    return 1;
#else
    return 0;
#endif
}

int32_t mindie_elf_load_entry(
    const char* elf_path,
    const char* entry_name,
    const char* abi_sha256,
    MindieElfLoadReceipt* out_receipt
) {
    if (!elf_path || !entry_name || !abi_sha256 || !out_receipt) {
        return kErrInvalidArg;
    }
    std::memset(out_receipt, 0, sizeof(*out_receipt));
    if (!runtime_table().ensure_loaded()) {
        out_receipt->load_rc = kErrRuntimeUnavailable;
        return kErrRuntimeUnavailable;
    }
    AclRtBinHandle bin = nullptr;
    const AclError lrc = runtime_table().load_from_file(elf_path, nullptr, &bin);
    out_receipt->load_rc = lrc;
    if (lrc != 0 || !bin) {
        return lrc ? lrc : kErrLoadFailed;
    }
    return register_loaded_module(
        bin,
        entry_name,
        abi_sha256,
        &out_receipt->lookup_rc,
        &out_receipt->module_generation,
        &out_receipt->function_generation,
        &out_receipt->func_handle
    );
}

int32_t mindie_elf_load_from_data(
    const void* elf_data,
    size_t elf_size,
    const char* entry_name,
    const char* abi_sha256,
    MindieElfLoadReceipt* out_receipt
) {
    if (!elf_data || elf_size == 0 || !entry_name || !abi_sha256 || !out_receipt) {
        return kErrInvalidArg;
    }
    std::memset(out_receipt, 0, sizeof(*out_receipt));
    if (!runtime_table().ensure_loaded() || !runtime_table().load_from_data) {
        out_receipt->load_rc = kErrRuntimeUnavailable;
        return kErrRuntimeUnavailable;
    }
    AclRtBinHandle bin = nullptr;
    const AclError lrc = runtime_table().load_from_data(elf_data, elf_size, nullptr, &bin);
    out_receipt->load_rc = lrc;
    if (lrc != 0 || !bin) {
        return lrc ? lrc : kErrLoadFailed;
    }
    return register_loaded_module(
        bin,
        entry_name,
        abi_sha256,
        &out_receipt->lookup_rc,
        &out_receipt->module_generation,
        &out_receipt->function_generation,
        &out_receipt->func_handle
    );
}

int32_t mindie_elf_launch(
    void* func_handle,
    uint32_t block_dim,
    void* args_buf,
    size_t args_size,
    void* acl_stream
) {
    return launch_direct_impl(func_handle, 0ULL, block_dim, args_buf, args_size, acl_stream);
}

int32_t mindie_elf_launch_checked(
    void* func_handle,
    uint64_t expected_module_generation,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    void* acl_stream
) {
    if (expected_module_generation == 0ULL) {
        return kErrInvalidArg;
    }
    return launch_direct_impl(func_handle, expected_module_generation, block_dim, args_buf, args_size, acl_stream);
}

int32_t mindie_elf_launch_replicated(
    void* func_handle,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    uint32_t num_shards,
    size_t shard_stride,
    void* acl_stream
) {
    return launch_replicated_impl(
        func_handle, 0ULL, block_dim, args_buf, args_size, num_shards, shard_stride, acl_stream
    );
}

int32_t mindie_elf_launch_replicated_checked(
    void* func_handle,
    uint64_t expected_module_generation,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    uint32_t num_shards,
    size_t shard_stride,
    void* acl_stream
) {
    if (expected_module_generation == 0ULL) {
        return kErrInvalidArg;
    }
    return launch_replicated_impl(
        func_handle, expected_module_generation, block_dim, args_buf, args_size, num_shards, shard_stride, acl_stream
    );
}

int32_t mindie_elf_module_refcount(uint64_t module_generation) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto it = live_slots().find(module_generation);
    if (it == live_slots().end() || !it->second) {
        return 0;
    }
    return static_cast<int32_t>(it->second->refcount.load(std::memory_order_acquire));
}

int32_t mindie_elf_pin_module(uint64_t module_generation) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto it = module_registry().find(module_generation);
    if (it == module_registry().end() || !it->second ||
        it->second->unload_requested.load(std::memory_order_acquire)) {
        return kErrStaleOrUnknownModule;
    }
    it->second->refcount.fetch_add(1U, std::memory_order_acq_rel);
    return 0;
}

int32_t mindie_elf_unpin_module(uint64_t module_generation) {
    ModuleSlot* slot = nullptr;
    {
        std::lock_guard<std::mutex> lock(registry_mutex());
        auto it = live_slots().find(module_generation);
        if (it == live_slots().end() || !it->second) {
            return kErrStaleOrUnknownModule;
        }
        slot = it->second;
        const bool unloaded = slot->unload_requested.load(std::memory_order_acquire);
        if (!unloaded && slot->refcount.load(std::memory_order_acquire) <= 1U) {
            return kErrInvalidArg;
        }
    }
    return release_module(slot);
}

int32_t mindie_elf_unload(uint64_t module_generation) {
    ModuleSlot* slot = nullptr;
    {
        std::lock_guard<std::mutex> lock(registry_mutex());
        auto it = module_registry().find(module_generation);
        if (it == module_registry().end()) {
            return kErrInvalidArg;
        }
        slot = it->second;
        slot->unload_requested.store(true, std::memory_order_release);
        for (const auto& kv : slot->func_generations) {
            func_registry().erase(kv.first);
        }
        module_registry().erase(it);
    }
    return release_module(slot);
}

#if defined(MINDIE_TORCH_NPU_QUEUE) && MINDIE_TORCH_NPU_QUEUE

void* mindie_elf_get_current_npu_stream(int32_t need_empty) {
    try {
        return static_cast<void*>(c10_npu::getCurrentNPUStream().stream(need_empty != 0));
    } catch (...) {
        return nullptr;
    }
}

int32_t mindie_elf_launch_torch_npu(
    void* func_handle,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    const char* op_name
) {
    return launch_torch_npu_impl(func_handle, 0ULL, block_dim, args_buf, args_size, op_name);
}

int32_t mindie_elf_launch_torch_npu_checked(
    void* func_handle,
    uint64_t expected_module_generation,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    const char* op_name
) {
    if (expected_module_generation == 0ULL) {
        return kErrInvalidArg;
    }
    return launch_torch_npu_impl(func_handle, expected_module_generation, block_dim, args_buf, args_size, op_name);
}

int32_t mindie_elf_launch_replicated_torch_npu(
    void* func_handle,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    uint32_t num_shards,
    size_t shard_stride,
    const char* op_name
) {
    return launch_replicated_torch_npu_impl(
        func_handle, 0ULL, block_dim, args_buf, args_size, num_shards, shard_stride, op_name
    );
}

int32_t mindie_elf_launch_replicated_torch_npu_checked(
    void* func_handle,
    uint64_t expected_module_generation,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    uint32_t num_shards,
    size_t shard_stride,
    const char* op_name
) {
    if (expected_module_generation == 0ULL) {
        return kErrInvalidArg;
    }
    return launch_replicated_torch_npu_impl(
        func_handle, expected_module_generation, block_dim, args_buf, args_size, num_shards, shard_stride, op_name
    );
}

int32_t mindie_so_enqueue_torch_npu(
    MindieSoLaunchFn launch_fn,
    const void* user_ctx,
    size_t ctx_size,
    const char* op_name
) {
    // Require owned callback context: reject non-null borrowed pointers with ctx_size == 0.
    if (!launch_fn || ((user_ctx == nullptr) != (ctx_size == 0U))) {
        return kErrInvalidArg;
    }
    try {
        std::vector<uint8_t> ctx_copy;
        if (ctx_size > 0U) {
            ctx_copy.resize(ctx_size);
            std::memcpy(ctx_copy.data(), user_ctx, ctx_size);
        }
        const std::string name =
            (op_name && op_name[0] != '\0') ? std::string(op_name) : std::string("MindieSharedLibKernel");
        aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
        at_npu::native::OpCommand::RunOpApiV2(
            name,
            [launch_fn, ctx_copy = std::move(ctx_copy), stream]() mutable -> int {
                void* ctx_ptr = ctx_copy.empty() ? nullptr : static_cast<void*>(ctx_copy.data());
                return static_cast<int>(launch_fn(static_cast<void*>(stream), ctx_ptr));
            },
            false
        );
        return 0;
    } catch (...) {
        return kErrQueueException;
    }
}

#endif  // MINDIE_TORCH_NPU_QUEUE

}  // extern "C"
