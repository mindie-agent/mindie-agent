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
 *   process-local generation IDs for dual-chain execution attribution.
 *   ACLGraph pinning explicitly distinguishes not_capturing / pinned / pin_failed,
 *   rolls back bound_graphs and balances refcounts immediately if destroy-callback
 *   registration fails (blocking dispatch and publication), serializes concurrent
 *   registration attempts per graph, and defers all destroy-callback reclamation
 *   onto a lock-minimal queue so uncertain-duration runtime unload APIs never run
 *   inside the callback or while holding any mutex.
 */

#include "acl_graph_elf_launcher.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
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
using FnGetLastTaskAndStreamId = AclError (*)(uint32_t*, uint32_t*);

constexpr int32_t kErrInvalidArg = MINDIE_ELF_ERR_INVALID_ARG;
constexpr int32_t kErrRuntimeUnavailable = MINDIE_ELF_ERR_RUNTIME_UNAVAILABLE;
constexpr int32_t kErrLoadFailed = MINDIE_ELF_ERR_LOAD_FAILED;
constexpr int32_t kErrLookupFailed = MINDIE_ELF_ERR_LOOKUP_FAILED;
#if defined(MINDIE_TORCH_NPU_QUEUE) && MINDIE_TORCH_NPU_QUEUE
constexpr int32_t kErrQueueException = MINDIE_ELF_ERR_QUEUE_EXCEPTION;
#endif
constexpr int32_t kErrStaleOrUnknownModule = MINDIE_ELF_ERR_STALE_OR_UNKNOWN_MODULE;
constexpr int32_t kErrHostArgsUnsupported = MINDIE_ELF_ERR_HOST_ARGS_UNSUPPORTED;
constexpr int32_t kErrGraphPinFailed = MINDIE_ELF_ERR_GRAPH_PIN_FAILED;
constexpr int32_t kErrGraphCapabilityUnavailable = MINDIE_ELF_ERR_GRAPH_CAPABILITY_UNAVAILABLE;

constexpr int32_t kAclCaptureStatusNone = 0;
constexpr int32_t kAclCaptureStatusActive = 1;

constexpr uint32_t kDefaultReplicatedShards = 8U;
constexpr size_t kDefaultReplicatedShardStride = 512U;
constexpr uint32_t kMaxReplicatedShards = 64U;
constexpr size_t kMinReplicatedShardStride = 64U;
constexpr size_t kMaxReplicatedTotalBytes = 65536U;
constexpr size_t kMaxRetainedUnloadTimestamps = 4096U;

struct AclRuntimeSnapshot {
    FnBinaryLoadFromFile load_from_file = nullptr;
    FnBinaryLoadFromData load_from_data = nullptr;
    FnBinaryUnload unload = nullptr;
    FnBinaryGetFunction get_function = nullptr;
    FnLaunchKernelWithHostArgs launch_kernel_with_host_args = nullptr;
    FnCaptureGetInfo capture_get_info = nullptr;
    FnDestroyRegisterCallback destroy_register_callback = nullptr;
    FnGetLastTaskAndStreamId get_last_task_and_stream_id = nullptr;
    bool core_ready = false;
};

struct AclRuntimeTable {
    void* lib = nullptr;
    FnBinaryLoadFromFile load_from_file = nullptr;
    FnBinaryLoadFromData load_from_data = nullptr;
    FnBinaryUnload unload = nullptr;
    FnBinaryGetFunction get_function = nullptr;
    FnLaunchKernelWithHostArgs launch_kernel_with_host_args = nullptr;
    FnCaptureGetInfo capture_get_info = nullptr;
    FnDestroyRegisterCallback destroy_register_callback = nullptr;
    FnGetLastTaskAndStreamId get_last_task_and_stream_id = nullptr;
#if defined(MINDIE_ELF_LAUNCHER_UNIT_TEST) && MINDIE_ELF_LAUNCHER_UNIT_TEST
    void (*on_release_before_final_lock)(uint64_t) = nullptr;
    void (*on_drain_after_queue_swap)(void) = nullptr;
#endif
    bool initialized = false;
    bool test_override = false;
    std::mutex mu;

    AclRuntimeSnapshot ensure_snapshot() {
        std::lock_guard<std::mutex> lock(mu);
        if (!initialized && !test_override) {
            initialized = true;
            lib = dlopen("libascendcl.so", RTLD_LAZY | RTLD_LOCAL);
            if (lib) {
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
                get_last_task_and_stream_id = reinterpret_cast<FnGetLastTaskAndStreamId>(
                    dlsym(lib, "aclrtGetThreadLastTaskIdAndStreamId")
                );
            }
        }
        AclRuntimeSnapshot snap;
        snap.load_from_file = load_from_file;
        snap.load_from_data = load_from_data;
        snap.unload = unload;
        snap.get_function = get_function;
        snap.launch_kernel_with_host_args = launch_kernel_with_host_args;
        snap.capture_get_info = capture_get_info;
        snap.destroy_register_callback = destroy_register_callback;
        snap.get_last_task_and_stream_id = get_last_task_and_stream_id;
        snap.core_ready = (load_from_file != nullptr && get_function != nullptr &&
                           launch_kernel_with_host_args != nullptr);
        return snap;
    }

    bool ensure_loaded() {
        return ensure_snapshot().core_ready;
    }

    FnBinaryUnload current_unload_fn() {
        std::lock_guard<std::mutex> lock(mu);
        return unload;
    }

#if defined(MINDIE_ELF_LAUNCHER_UNIT_TEST) && MINDIE_ELF_LAUNCHER_UNIT_TEST
    void (*current_release_hook())(uint64_t) {
        std::lock_guard<std::mutex> lock(mu);
        return on_release_before_final_lock;
    }

    void (*current_drain_hook())(void) {
        std::lock_guard<std::mutex> lock(mu);
        return on_drain_after_queue_swap;
    }
#endif

    AclError dispatch_host_args(
        AclRtFuncHandle fn,
        uint32_t block_dim,
        const void* args_data,
        size_t args_size,
        AclRtStream stream
    ) {
        const AclRuntimeSnapshot snap = ensure_snapshot();
        if (snap.launch_kernel_with_host_args == nullptr) {
            return kErrHostArgsUnsupported;
        }
        return snap.launch_kernel_with_host_args(
            fn, block_dim, stream, nullptr, const_cast<void*>(args_data), args_size, nullptr, 0U
        );
    }
};

enum class GraphPinEntryState : uint8_t {
    kRegistering = 1,
    kPinned = 2,
};

struct GraphPinToken {
    uint64_t incarnation = 0ULL;
    std::atomic<bool> destroyed{false};
};

struct BoundGraphEntry {
    GraphPinEntryState state = GraphPinEntryState::kRegistering;
    std::shared_ptr<GraphPinToken> token;
};

struct ModuleSlot {
    AclRtBinHandle bin_handle = nullptr;
    uint64_t module_generation = 0;
    std::string abi_sha256;
    std::unordered_map<AclRtFuncHandle, uint64_t> func_generations;
    std::atomic<uint32_t> refcount{1U};
    std::atomic<uint32_t> explicit_pins{0U};
    std::atomic<bool> unload_requested{false};
    std::mutex graph_mu;
    std::condition_variable graph_cv;
    std::unordered_map<AclMdlRI, BoundGraphEntry> bound_graphs;
    std::mutex launch_id_mu;
    uint32_t last_stream_id = 0U;
    uint32_t last_task_id = 0U;
    bool has_last_launch_ids = false;
};

struct ReclaimItem {
    ModuleSlot* slot = nullptr;
    AclMdlRI model_ri = nullptr;
    uint64_t incarnation = 0ULL;
};

struct ReclaimQueue {
    std::mutex mu;
    std::vector<ReclaimItem> items;
};

struct UnloadRecordStore {
    std::mutex mu;
    std::unordered_map<uint64_t, MindieElfUnloadStatus> by_gen;
    std::deque<uint64_t> order;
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

std::atomic<uint64_t>& next_graph_incarnation() {
    static std::atomic<uint64_t> counter{1};
    return counter;
}

std::mutex& reclaim_drain_mutex() {
    static std::mutex mu;
    return mu;
}

ReclaimQueue& reclaim_queue() {
    static ReclaimQueue queue;
    return queue;
}

UnloadRecordStore& unload_records() {
    static UnloadRecordStore store;
    return store;
}

int64_t monotonic_now_ns() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

int64_t realtime_now_ns() {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

void upsert_unload_record_locked(UnloadRecordStore& store, const MindieElfUnloadStatus& entry) {
    if (store.by_gen.find(entry.module_generation) == store.by_gen.end()) {
        store.order.push_back(entry.module_generation);
    }
    store.by_gen[entry.module_generation] = entry;
    while (store.order.size() > kMaxRetainedUnloadTimestamps) {
        const uint64_t oldest = store.order.front();
        store.order.pop_front();
        store.by_gen.erase(oldest);
    }
}

void mark_unload_pending(uint64_t module_generation) {
    auto& store = unload_records();
    std::lock_guard<std::mutex> lock(store.mu);
    upsert_unload_record_locked(
        store,
        MindieElfUnloadStatus{
            module_generation,
            static_cast<int32_t>(MINDIE_UNLOAD_PENDING),
            0,
            -1,
            -1,
        }
    );
}

void mark_unload_succeeded(uint64_t module_generation, int64_t mono_ns, int64_t real_ns) {
    auto& store = unload_records();
    std::lock_guard<std::mutex> lock(store.mu);
    upsert_unload_record_locked(
        store,
        MindieElfUnloadStatus{
            module_generation,
            static_cast<int32_t>(MINDIE_UNLOAD_SUCCEEDED),
            0,
            mono_ns,
            real_ns,
        }
    );
}

void mark_unload_failed(uint64_t module_generation, int32_t unload_rc) {
    auto& store = unload_records();
    std::lock_guard<std::mutex> lock(store.mu);
    upsert_unload_record_locked(
        store,
        MindieElfUnloadStatus{
            module_generation,
            static_cast<int32_t>(MINDIE_UNLOAD_FAILED),
            unload_rc,
            -1,
            -1,
        }
    );
}

bool try_retain_slot(ModuleSlot* slot) {
    if (!slot) {
        return false;
    }
    uint32_t cur = slot->refcount.load(std::memory_order_acquire);
    while (cur > 0U) {
        if (slot->refcount.compare_exchange_weak(
                cur, cur + 1U, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return true;
        }
    }
    return false;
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
    if (!try_retain_slot(slot)) {
        return nullptr;
    }
    return slot;
}

ModuleSlot* acquire_live_slot_by_generation(uint64_t module_generation) {
    if (module_generation == 0ULL) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto it = module_registry().find(module_generation);
    if (it == module_registry().end() || !it->second ||
        it->second->unload_requested.load(std::memory_order_acquire)) {
        return nullptr;
    }
    if (!try_retain_slot(it->second)) {
        return nullptr;
    }
    return it->second;
}

AclError release_module(ModuleSlot* slot) {
    if (!slot) {
        return 0;
    }
    uint32_t cur = slot->refcount.load(std::memory_order_acquire);
    while (cur > 1U) {
        if (slot->refcount.compare_exchange_weak(
                cur, cur - 1U, std::memory_order_acq_rel, std::memory_order_acquire)) {
            return 0;
        }
    }
#if defined(MINDIE_ELF_LAUNCHER_UNIT_TEST) && MINDIE_ELF_LAUNCHER_UNIT_TEST
    {
        auto hook = runtime_table().current_release_hook();
        if (hook) {
            hook(slot->module_generation);
        }
    }
#endif
    uint64_t mod_gen = 0ULL;
    AclRtBinHandle bin = nullptr;
    {
        // Serialize final 1 -> 0 reference transition with registry removal so no
        // concurrent lookup can resurrect a slot after its last reference drops.
        std::lock_guard<std::mutex> lock(registry_mutex());
        const uint32_t prev = slot->refcount.fetch_sub(1U, std::memory_order_acq_rel);
        if (prev != 1U) {
            return 0;
        }
        mod_gen = slot->module_generation;
        bin = slot->bin_handle;
        mark_unload_pending(mod_gen);
        for (const auto& kv : slot->func_generations) {
            auto fit = func_registry().find(kv.first);
            if (fit != func_registry().end() && fit->second == slot) {
                func_registry().erase(fit);
            }
        }
        module_registry().erase(mod_gen);
        live_slots().erase(mod_gen);
    }
    delete slot;
    // Invoke uncertain-duration runtime unload strictly OUTSIDE all mutexes.
    AclError rc = 0;
    FnBinaryUnload unload_fn = runtime_table().current_unload_fn();
    if (!bin || !unload_fn) {
        rc = kErrRuntimeUnavailable;
    } else {
        rc = unload_fn(bin);
    }
    if (rc == 0) {
        mark_unload_succeeded(mod_gen, monotonic_now_ns(), realtime_now_ns());
    } else {
        mark_unload_failed(mod_gen, rc);
    }
    return rc;
}

AclError drain_reclaim_queue_impl(uint32_t* out_reclaimed) {
    std::vector<ModuleSlot*> slots_to_release;
    uint32_t popped_count = 0U;
    {
        // Serialize ONLY the fast in-memory queue-swap + incarnation-matched bound_graphs
        // erasure so no concurrent pin lookup can observe an empty queue alongside a stale
        // kPinned entry (eliminating the concurrent drain ABA race). Runtime unload runs
        // strictly in Phase 2 after reclaim_drain_mutex() is released.
        std::lock_guard<std::mutex> dlock(reclaim_drain_mutex());
        std::vector<ReclaimItem> batch;
        {
            std::lock_guard<std::mutex> qlock(reclaim_queue().mu);
            batch.swap(reclaim_queue().items);
        }
#if defined(MINDIE_ELF_LAUNCHER_UNIT_TEST) && MINDIE_ELF_LAUNCHER_UNIT_TEST
        if (!batch.empty()) {
            auto hook = runtime_table().current_drain_hook();
            if (hook) {
                hook();
            }
        }
#endif
        popped_count = static_cast<uint32_t>(batch.size());
        slots_to_release.reserve(batch.size());
        for (const ReclaimItem& item : batch) {
            if (!item.slot) {
                continue;
            }
            bool erased = false;
            {
                std::lock_guard<std::mutex> glock(item.slot->graph_mu);
                auto it = item.slot->bound_graphs.find(item.model_ri);
                if (it != item.slot->bound_graphs.end() && it->second.token &&
                    it->second.token->incarnation == item.incarnation) {
                    item.slot->bound_graphs.erase(it);
                    erased = true;
                }
            }
            item.slot->graph_cv.notify_all();
            if (erased) {
                slots_to_release.push_back(item.slot);
            }
        }
    }
    if (out_reclaimed) {
        *out_reclaimed = popped_count;
    }
    AclError last_err = 0;
    for (ModuleSlot* slot : slots_to_release) {
        const AclError rc = release_module(slot);
        if (rc != 0) {
            last_err = rc;
        }
    }
    return last_err;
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
    std::shared_ptr<GraphPinToken> token;
};

void graph_destroy_release_cb(void* user_data) {
    auto* ctx = static_cast<GraphPinContext*>(user_data);
    if (!ctx) {
        return;
    }
    uint64_t incarnation = 0ULL;
    if (ctx->token) {
        incarnation = ctx->token->incarnation;
        // Mark this graph incarnation destroyed lock-free BEFORE enqueuing onto reclaim_queue.
        ctx->token->destroyed.store(true, std::memory_order_release);
    }
    ReclaimItem item{ctx->slot, ctx->model_ri, incarnation};
    delete ctx;
    if (!item.slot) {
        return;
    }
    // Deferred reclaim enqueue ONLY: never acquire registry/graph locks or invoke runtime APIs here.
    std::lock_guard<std::mutex> lock(reclaim_queue().mu);
    reclaim_queue().items.push_back(item);
}

MindieGraphPinStatus pin_module_to_capturing_stream(
    ModuleSlot* slot,
    AclRtStream stream,
    int32_t* out_acl_rc
) {
    if (out_acl_rc) {
        *out_acl_rc = 0;
    }
    if (!slot) {
        if (out_acl_rc) {
            *out_acl_rc = kErrStaleOrUnknownModule;
        }
        return MINDIE_GRAPH_PIN_FAILED;
    }
    if (!stream) {
        return MINDIE_GRAPH_PIN_NOT_CAPTURING;
    }
    const AclRuntimeSnapshot snap = runtime_table().ensure_snapshot();
    if (!snap.capture_get_info) {
        if (out_acl_rc) {
            *out_acl_rc = kErrGraphCapabilityUnavailable;
        }
        return MINDIE_GRAPH_PIN_FAILED;
    }

    int32_t capture_status = kAclCaptureStatusNone;
    AclMdlRI model_ri = nullptr;
    const AclError irc = snap.capture_get_info(stream, &capture_status, &model_ri);
    if (irc != 0) {
        if (out_acl_rc) {
            *out_acl_rc = irc;
        }
        return MINDIE_GRAPH_PIN_FAILED;
    }
    if (capture_status == kAclCaptureStatusNone) {
        return MINDIE_GRAPH_PIN_NOT_CAPTURING;
    }
    if (capture_status != kAclCaptureStatusActive || !model_ri) {
        if (out_acl_rc) {
            *out_acl_rc = kErrGraphPinFailed;
        }
        return MINDIE_GRAPH_PIN_FAILED;
    }

    // Drain any queued or in-flight graph destroy callbacks off-lock BEFORE checking
    // bound_graphs so an ABA AclMdlRI pointer reuse cannot alias a stale kPinned entry.
    drain_reclaim_queue_impl(nullptr);

    std::shared_ptr<GraphPinToken> pin_token;
    {
        std::unique_lock<std::mutex> lock(slot->graph_mu);
        for (;;) {
            auto it = slot->bound_graphs.find(model_ri);
            if (it == slot->bound_graphs.end()) {
                break;
            }
            if (it->second.state == GraphPinEntryState::kPinned) {
                if (it->second.token && !it->second.token->destroyed.load(std::memory_order_acquire)) {
                    return MINDIE_GRAPH_PIN_PINNED;
                }
                // Prior incarnation with this AclMdlRI address was destroyed; wait/drain until cleared.
                lock.unlock();
                std::this_thread::yield();
                drain_reclaim_queue_impl(nullptr);
                lock.lock();
                continue;
            }
            slot->graph_cv.wait(lock);
        }
        if (!snap.destroy_register_callback) {
            if (out_acl_rc) {
                *out_acl_rc = kErrGraphCapabilityUnavailable;
            }
            return MINDIE_GRAPH_PIN_FAILED;
        }
        pin_token = std::make_shared<GraphPinToken>();
        pin_token->incarnation = next_graph_incarnation().fetch_add(1ULL, std::memory_order_relaxed);
        slot->bound_graphs.emplace(model_ri, BoundGraphEntry{GraphPinEntryState::kRegistering, pin_token});
        // Retain module while registration is in flight and across captured ACLGraph lifetime.
        slot->refcount.fetch_add(1U, std::memory_order_acq_rel);
    }

    auto* ctx = new (std::nothrow) GraphPinContext{slot, model_ri, pin_token};
    const AclError crc =
        ctx ? snap.destroy_register_callback(model_ri, &graph_destroy_release_cb, ctx) : kErrGraphPinFailed;
    if (crc == 0) {
        {
            std::lock_guard<std::mutex> lock(slot->graph_mu);
            auto it = slot->bound_graphs.find(model_ri);
            if (it != slot->bound_graphs.end() && it->second.token &&
                it->second.token->incarnation == pin_token->incarnation) {
                it->second.state = GraphPinEntryState::kPinned;
            }
        }
        slot->graph_cv.notify_all();
        return MINDIE_GRAPH_PIN_PINNED;
    }

    // Immediate fail-closed rollback: remove temporary bound_graphs entry and balance refcount.
    delete ctx;
    {
        std::lock_guard<std::mutex> lock(slot->graph_mu);
        auto it = slot->bound_graphs.find(model_ri);
        if (it != slot->bound_graphs.end() && it->second.token &&
            it->second.token->incarnation == pin_token->incarnation) {
            slot->bound_graphs.erase(it);
        }
    }
    slot->graph_cv.notify_all();
    release_module(slot);
    if (out_acl_rc) {
        *out_acl_rc = crc;
    }
    return MINDIE_GRAPH_PIN_FAILED;
}

AclError dispatch_with_slot(
    ModuleSlot* slot,
    AclRtFuncHandle fn,
    uint32_t block_dim,
    const void* args_data,
    size_t args_size,
    AclRtStream stream,
    int32_t* out_pin_status
) {
    if (slot) {
        std::lock_guard<std::mutex> id_lock(slot->launch_id_mu);
        slot->last_stream_id = 0U;
        slot->last_task_id = 0U;
        slot->has_last_launch_ids = false;
    }
    int32_t pin_acl_rc = 0;
    const MindieGraphPinStatus pin_status = pin_module_to_capturing_stream(slot, stream, &pin_acl_rc);
    if (out_pin_status) {
        *out_pin_status = static_cast<int32_t>(pin_status);
    }
    if (pin_status == MINDIE_GRAPH_PIN_FAILED) {
        if (pin_acl_rc == kErrGraphCapabilityUnavailable) {
            return kErrGraphCapabilityUnavailable;
        }
        return kErrGraphPinFailed;
    }
    const AclError rc = runtime_table().dispatch_host_args(fn, block_dim, args_data, args_size, stream);
    if (rc == 0 && slot) {
        const AclRuntimeSnapshot snap = runtime_table().ensure_snapshot();
        if (snap.get_last_task_and_stream_id != nullptr) {
            uint32_t tid = 0U;
            uint32_t sid = 0U;
            if (snap.get_last_task_and_stream_id(&tid, &sid) == 0) {
                std::lock_guard<std::mutex> id_lock(slot->launch_id_mu);
                slot->last_stream_id = sid;
                slot->last_task_id = tid;
                slot->has_last_launch_ids = true;
            }
        }
    }
    return rc;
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
    const AclRuntimeSnapshot& snap,
    AclRtBinHandle bin,
    const char* entry_name,
    const char* abi_sha256,
    int32_t* out_lookup_rc,
    uint64_t* out_mod_gen,
    uint64_t* out_fn_gen,
    void** out_func_handle
) {
    AclRtFuncHandle fn = nullptr;
    const AclError frc = snap.get_function(bin, entry_name, &fn);
    *out_lookup_rc = frc;
    if (frc != 0 || !fn) {
        if (snap.unload) {
            snap.unload(bin);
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
    void* acl_stream,
    int32_t* out_pin_status
) {
    if (out_pin_status) {
        *out_pin_status = static_cast<int32_t>(MINDIE_GRAPH_PIN_NOT_CAPTURING);
    }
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
    const AclError rc = dispatch_with_slot(
        slot, func_handle, block_dim, args_buf, args_size, acl_stream, out_pin_status
    );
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
    void* acl_stream,
    int32_t* out_pin_status
) {
    if (out_pin_status) {
        *out_pin_status = static_cast<int32_t>(MINDIE_GRAPH_PIN_NOT_CAPTURING);
    }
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
        slot, func_handle, block_dim, replicated.data(), replicated.size(), acl_stream, out_pin_status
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
                    mod_ref.get(),
                    func_handle,
                    block_dim,
                    payload,
                    args_copy.size(),
                    static_cast<AclRtStream>(stream),
                    nullptr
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
                    static_cast<AclRtStream>(stream),
                    nullptr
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

int32_t mindie_elf_probe_capabilities(MindieElfCapabilities* out_caps) {
    if (!out_caps) {
        return kErrInvalidArg;
    }
    std::memset(out_caps, 0, sizeof(*out_caps));
    const AclRuntimeSnapshot snap = runtime_table().ensure_snapshot();
    out_caps->runtime_available = snap.core_ready ? 1 : 0;
    out_caps->load_from_data_available = (snap.core_ready && snap.load_from_data != nullptr) ? 1 : 0;
    out_caps->capture_get_info_available = (snap.capture_get_info != nullptr) ? 1 : 0;
    out_caps->destroy_register_callback_available = (snap.destroy_register_callback != nullptr) ? 1 : 0;
    out_caps->torch_npu_queue_available = mindie_elf_torch_npu_queue_available();
    out_caps->graph_hot_swap_supported =
        (out_caps->runtime_available && out_caps->capture_get_info_available &&
         out_caps->destroy_register_callback_available)
            ? 1
            : 0;
    out_caps->launcher_abi_version = static_cast<uint32_t>(MINDIE_ELF_LAUNCHER_ABI_VERSION);
    return 0;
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
    drain_reclaim_queue_impl(nullptr);
    std::memset(out_receipt, 0, sizeof(*out_receipt));
    const AclRuntimeSnapshot snap = runtime_table().ensure_snapshot();
    if (!snap.core_ready) {
        out_receipt->load_rc = kErrRuntimeUnavailable;
        return kErrRuntimeUnavailable;
    }
    AclRtBinHandle bin = nullptr;
    const AclError lrc = snap.load_from_file(elf_path, nullptr, &bin);
    out_receipt->load_rc = lrc;
    if (lrc != 0 || !bin) {
        return lrc ? lrc : kErrLoadFailed;
    }
    return register_loaded_module(
        snap,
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
    drain_reclaim_queue_impl(nullptr);
    std::memset(out_receipt, 0, sizeof(*out_receipt));
    const AclRuntimeSnapshot snap = runtime_table().ensure_snapshot();
    if (!snap.core_ready || !snap.load_from_data) {
        out_receipt->load_rc = kErrRuntimeUnavailable;
        return kErrRuntimeUnavailable;
    }
    AclRtBinHandle bin = nullptr;
    const AclError lrc = snap.load_from_data(elf_data, elf_size, nullptr, &bin);
    out_receipt->load_rc = lrc;
    if (lrc != 0 || !bin) {
        return lrc ? lrc : kErrLoadFailed;
    }
    return register_loaded_module(
        snap,
        bin,
        entry_name,
        abi_sha256,
        &out_receipt->lookup_rc,
        &out_receipt->module_generation,
        &out_receipt->function_generation,
        &out_receipt->func_handle
    );
}

int32_t mindie_elf_pin_capturing_stream(
    uint64_t module_generation,
    void* acl_stream,
    int32_t* out_pin_status,
    int32_t* out_acl_rc
) {
    if (!out_pin_status) {
        return kErrInvalidArg;
    }
    *out_pin_status = static_cast<int32_t>(MINDIE_GRAPH_PIN_FAILED);
    if (out_acl_rc) {
        *out_acl_rc = 0;
    }
    if (!runtime_table().ensure_loaded()) {
        if (out_acl_rc) {
            *out_acl_rc = kErrRuntimeUnavailable;
        }
        return kErrRuntimeUnavailable;
    }
    ModuleSlot* slot = acquire_live_slot_by_generation(module_generation);
    if (!slot) {
        if (out_acl_rc) {
            *out_acl_rc = kErrStaleOrUnknownModule;
        }
        return kErrStaleOrUnknownModule;
    }
    int32_t acl_rc = 0;
    const MindieGraphPinStatus status = pin_module_to_capturing_stream(slot, acl_stream, &acl_rc);
    release_module(slot);
    *out_pin_status = static_cast<int32_t>(status);
    if (out_acl_rc) {
        *out_acl_rc = acl_rc;
    }
    if (status == MINDIE_GRAPH_PIN_FAILED) {
        return (acl_rc == kErrGraphCapabilityUnavailable) ? kErrGraphCapabilityUnavailable : kErrGraphPinFailed;
    }
    return 0;
}

int32_t mindie_elf_launch(
    void* func_handle,
    uint32_t block_dim,
    void* args_buf,
    size_t args_size,
    void* acl_stream
) {
    return launch_direct_impl(func_handle, 0ULL, block_dim, args_buf, args_size, acl_stream, nullptr);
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
    return launch_direct_impl(
        func_handle, expected_module_generation, block_dim, args_buf, args_size, acl_stream, nullptr
    );
}

int32_t mindie_elf_launch_checked_ex(
    void* func_handle,
    uint64_t expected_module_generation,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    void* acl_stream,
    int32_t* out_pin_status
) {
    if (expected_module_generation == 0ULL) {
        if (out_pin_status) {
            *out_pin_status = static_cast<int32_t>(MINDIE_GRAPH_PIN_FAILED);
        }
        return kErrInvalidArg;
    }
    return launch_direct_impl(
        func_handle, expected_module_generation, block_dim, args_buf, args_size, acl_stream, out_pin_status
    );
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
        func_handle, 0ULL, block_dim, args_buf, args_size, num_shards, shard_stride, acl_stream, nullptr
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
        func_handle, expected_module_generation, block_dim, args_buf, args_size, num_shards, shard_stride, acl_stream,
        nullptr
    );
}

int32_t mindie_elf_launch_replicated_checked_ex(
    void* func_handle,
    uint64_t expected_module_generation,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    uint32_t num_shards,
    size_t shard_stride,
    void* acl_stream,
    int32_t* out_pin_status
) {
    if (expected_module_generation == 0ULL) {
        if (out_pin_status) {
            *out_pin_status = static_cast<int32_t>(MINDIE_GRAPH_PIN_FAILED);
        }
        return kErrInvalidArg;
    }
    return launch_replicated_impl(
        func_handle, expected_module_generation, block_dim, args_buf, args_size, num_shards, shard_stride, acl_stream,
        out_pin_status
    );
}

int32_t mindie_elf_module_refcount(uint64_t module_generation) {
    drain_reclaim_queue_impl(nullptr);
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto it = live_slots().find(module_generation);
    if (it == live_slots().end() || !it->second) {
        return 0;
    }
    return static_cast<int32_t>(it->second->refcount.load(std::memory_order_acquire));
}

int32_t mindie_elf_bound_graph_count(uint64_t module_generation) {
    drain_reclaim_queue_impl(nullptr);
    ModuleSlot* slot = nullptr;
    {
        std::lock_guard<std::mutex> lock(registry_mutex());
        auto it = live_slots().find(module_generation);
        if (it == live_slots().end() || !it->second) {
            return 0;
        }
        slot = it->second;
        if (!try_retain_slot(slot)) {
            return 0;
        }
    }
    int32_t count = 0;
    {
        std::lock_guard<std::mutex> glock(slot->graph_mu);
        for (const auto& kv : slot->bound_graphs) {
            if (!kv.second.token || !kv.second.token->destroyed.load(std::memory_order_acquire)) {
                ++count;
            }
        }
    }
    release_module(slot);
    return count;
}

int32_t mindie_elf_pin_module(uint64_t module_generation) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto it = module_registry().find(module_generation);
    if (it == module_registry().end() || !it->second ||
        it->second->unload_requested.load(std::memory_order_acquire)) {
        return kErrStaleOrUnknownModule;
    }
    if (!try_retain_slot(it->second)) {
        return kErrStaleOrUnknownModule;
    }
    it->second->explicit_pins.fetch_add(1U, std::memory_order_acq_rel);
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
        const uint32_t explicit_count = slot->explicit_pins.load(std::memory_order_acquire);
        if (explicit_count == 0U) {
            return kErrInvalidArg;
        }
        const bool unloaded = slot->unload_requested.load(std::memory_order_acquire);
        if (!unloaded && slot->refcount.load(std::memory_order_acquire) <= 1U) {
            return kErrInvalidArg;
        }
        slot->explicit_pins.fetch_sub(1U, std::memory_order_acq_rel);
    }
    return release_module(slot);
}

int32_t mindie_elf_unload(uint64_t module_generation) {
    drain_reclaim_queue_impl(nullptr);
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

int32_t mindie_elf_pending_reclaim_count(void) {
    std::lock_guard<std::mutex> lock(reclaim_queue().mu);
    return static_cast<int32_t>(reclaim_queue().items.size());
}

int32_t mindie_elf_drain_reclaim_queue(uint32_t* out_reclaimed) {
    return drain_reclaim_queue_impl(out_reclaimed);
}

int64_t mindie_elf_get_physical_unload_ns(uint64_t module_generation) {
    auto& store = unload_records();
    std::lock_guard<std::mutex> lock(store.mu);
    auto it = store.by_gen.find(module_generation);
    if (it == store.by_gen.end() || it->second.state != static_cast<int32_t>(MINDIE_UNLOAD_SUCCEEDED)) {
        return -1;
    }
    return it->second.monotonic_ns;
}

int64_t mindie_elf_get_physical_unload_realtime_ns(uint64_t module_generation) {
    auto& store = unload_records();
    std::lock_guard<std::mutex> lock(store.mu);
    auto it = store.by_gen.find(module_generation);
    if (it == store.by_gen.end() || it->second.state != static_cast<int32_t>(MINDIE_UNLOAD_SUCCEEDED)) {
        return -1;
    }
    return it->second.realtime_ns;
}

int32_t mindie_elf_get_unload_status(
    uint64_t module_generation,
    MindieElfUnloadStatus* out_status
) {
    if (module_generation == 0ULL || !out_status) {
        return kErrInvalidArg;
    }
    out_status->module_generation = module_generation;
    out_status->state = static_cast<int32_t>(MINDIE_UNLOAD_UNKNOWN);
    out_status->unload_rc = 0;
    out_status->monotonic_ns = -1;
    out_status->realtime_ns = -1;
    auto& store = unload_records();
    std::lock_guard<std::mutex> lock(store.mu);
    auto it = store.by_gen.find(module_generation);
    if (it != store.by_gen.end()) {
        *out_status = it->second;
    }
    return 0;
}

int32_t mindie_elf_get_last_launch_ids(
    uint64_t module_generation,
    uint32_t* out_stream_id,
    uint32_t* out_task_id
) {
    if (module_generation == 0ULL || !out_stream_id || !out_task_id) {
        return kErrInvalidArg;
    }
    *out_stream_id = 0U;
    *out_task_id = 0U;
    ModuleSlot* slot = nullptr;
    {
        std::lock_guard<std::mutex> lock(registry_mutex());
        auto it = live_slots().find(module_generation);
        if (it == live_slots().end() || !it->second) {
            return kErrStaleOrUnknownModule;
        }
        slot = it->second;
        if (!try_retain_slot(slot)) {
            return kErrStaleOrUnknownModule;
        }
    }
    int32_t has_ids = 0;
    {
        std::lock_guard<std::mutex> id_lock(slot->launch_id_mu);
        if (slot->has_last_launch_ids) {
            *out_stream_id = slot->last_stream_id;
            *out_task_id = slot->last_task_id;
            has_ids = 1;
        }
    }
    release_module(slot);
    return has_ids;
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

#if defined(MINDIE_ELF_LAUNCHER_UNIT_TEST) && MINDIE_ELF_LAUNCHER_UNIT_TEST

void mindie_elf_install_test_runtime(const MindieElfTestRuntimeHooks* hooks) {
    auto& rt = runtime_table();
    std::lock_guard<std::mutex> lock(rt.mu);
    rt.test_override = (hooks != nullptr);
    rt.initialized = (hooks != nullptr);
    if (hooks) {
        rt.load_from_file = hooks->load_from_file;
        rt.load_from_data = hooks->load_from_data;
        rt.unload = hooks->unload;
        rt.get_function = hooks->get_function;
        rt.launch_kernel_with_host_args = hooks->launch_kernel_with_host_args;
        rt.capture_get_info = hooks->capture_get_info;
        rt.destroy_register_callback = hooks->destroy_register_callback;
        rt.get_last_task_and_stream_id = hooks->get_last_task_and_stream_id;
        rt.on_release_before_final_lock = hooks->on_release_before_final_lock;
        rt.on_drain_after_queue_swap = hooks->on_drain_after_queue_swap;
    } else {
        rt.load_from_file = nullptr;
        rt.load_from_data = nullptr;
        rt.unload = nullptr;
        rt.get_function = nullptr;
        rt.launch_kernel_with_host_args = nullptr;
        rt.capture_get_info = nullptr;
        rt.destroy_register_callback = nullptr;
        rt.get_last_task_and_stream_id = nullptr;
        rt.on_release_before_final_lock = nullptr;
        rt.on_drain_after_queue_swap = nullptr;
    }
}

void mindie_elf_reset_test_state(void) {
    drain_reclaim_queue_impl(nullptr);
    std::vector<ModuleSlot*> leaked;
    {
        std::lock_guard<std::mutex> lock(registry_mutex());
        for (const auto& kv : live_slots()) {
            leaked.push_back(kv.second);
        }
        module_registry().clear();
        func_registry().clear();
        live_slots().clear();
    }
    for (ModuleSlot* slot : leaked) {
        delete slot;
    }
    {
        std::lock_guard<std::mutex> qlock(reclaim_queue().mu);
        reclaim_queue().items.clear();
    }
    {
        auto& store = unload_records();
        std::lock_guard<std::mutex> slock(store.mu);
        store.by_gen.clear();
        store.order.clear();
    }
}

#endif  // MINDIE_ELF_LAUNCHER_UNIT_TEST

}  // extern "C"
