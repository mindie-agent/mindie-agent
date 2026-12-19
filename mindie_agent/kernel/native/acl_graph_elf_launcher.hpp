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

/* Clean-room C ABI header for MindIE Direct-ELF & ACLGraph hot-swap launcher.
 *
 * [Role] Declares explicit graph-pin status codes, target-SDK capability probes,
 *   deferred destroy-callback reclaim queue controls, and generation-checked
 *   Direct-ELF launch entrypoints without including any proprietary CANN headers.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

enum MindieElfLauncherConstants : int32_t {
    MINDIE_ELF_LAUNCHER_ABI_VERSION = 2,
    MINDIE_ELF_OK = 0,
    MINDIE_ELF_ERR_INVALID_ARG = -1,
    MINDIE_ELF_ERR_RUNTIME_UNAVAILABLE = -2,
    MINDIE_ELF_ERR_LOAD_FAILED = -3,
    MINDIE_ELF_ERR_LOOKUP_FAILED = -4,
    MINDIE_ELF_ERR_QUEUE_EXCEPTION = -5,
    MINDIE_ELF_ERR_STALE_OR_UNKNOWN_MODULE = -6,
    MINDIE_ELF_ERR_HOST_ARGS_UNSUPPORTED = -7,
    MINDIE_ELF_ERR_GRAPH_PIN_FAILED = -8,
    MINDIE_ELF_ERR_GRAPH_CAPABILITY_UNAVAILABLE = -9,
};

enum MindieGraphPinStatus : int32_t {
    MINDIE_GRAPH_PIN_NOT_CAPTURING = 0,
    MINDIE_GRAPH_PIN_PINNED = 1,
    MINDIE_GRAPH_PIN_FAILED = 2,
};

enum MindieUnloadState : int32_t {
    MINDIE_UNLOAD_UNKNOWN = 0,
    MINDIE_UNLOAD_PENDING = 1,
    MINDIE_UNLOAD_SUCCEEDED = 2,
    MINDIE_UNLOAD_FAILED = 3,
};

struct MindieElfUnloadStatus {
    uint64_t module_generation;
    int32_t state;
    int32_t unload_rc;
    int64_t monotonic_ns;
    int64_t realtime_ns;
};

struct MindieElfLoadReceipt {
    int32_t load_rc;
    int32_t lookup_rc;
    uint64_t module_generation;
    uint64_t function_generation;
    void* func_handle;
};

struct MindieElfCapabilities {
    int32_t runtime_available;
    int32_t load_from_data_available;
    int32_t capture_get_info_available;
    int32_t destroy_register_callback_available;
    int32_t torch_npu_queue_available;
    int32_t graph_hot_swap_supported;
    uint32_t launcher_abi_version;
};

using MindieSoLaunchFn = int32_t (*)(void* acl_stream, void* user_ctx);

int32_t mindie_elf_runtime_available(void);
int32_t mindie_elf_torch_npu_queue_available(void);
int32_t mindie_elf_probe_capabilities(MindieElfCapabilities* out_caps);

int32_t mindie_elf_load_entry(
    const char* elf_path,
    const char* entry_name,
    const char* abi_sha256,
    MindieElfLoadReceipt* out_receipt
);

int32_t mindie_elf_load_from_data(
    const void* elf_data,
    size_t elf_size,
    const char* entry_name,
    const char* abi_sha256,
    MindieElfLoadReceipt* out_receipt
);

int32_t mindie_elf_pin_capturing_stream(
    uint64_t module_generation,
    void* acl_stream,
    int32_t* out_pin_status,
    int32_t* out_acl_rc
);

int32_t mindie_elf_launch(
    void* func_handle,
    uint32_t block_dim,
    void* args_buf,
    size_t args_size,
    void* acl_stream
);

int32_t mindie_elf_launch_checked(
    void* func_handle,
    uint64_t expected_module_generation,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    void* acl_stream
);

int32_t mindie_elf_launch_checked_ex(
    void* func_handle,
    uint64_t expected_module_generation,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    void* acl_stream,
    int32_t* out_pin_status
);

int32_t mindie_elf_launch_replicated(
    void* func_handle,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    uint32_t num_shards,
    size_t shard_stride,
    void* acl_stream
);

int32_t mindie_elf_launch_replicated_checked(
    void* func_handle,
    uint64_t expected_module_generation,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    uint32_t num_shards,
    size_t shard_stride,
    void* acl_stream
);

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
);

int32_t mindie_elf_module_refcount(uint64_t module_generation);
int32_t mindie_elf_bound_graph_count(uint64_t module_generation);
int32_t mindie_elf_pin_module(uint64_t module_generation);
int32_t mindie_elf_unpin_module(uint64_t module_generation);
int32_t mindie_elf_unload(uint64_t module_generation);

int32_t mindie_elf_pending_reclaim_count(void);
int32_t mindie_elf_drain_reclaim_queue(uint32_t* out_reclaimed);
int64_t mindie_elf_get_physical_unload_ns(uint64_t module_generation);
int64_t mindie_elf_get_physical_unload_realtime_ns(uint64_t module_generation);
int32_t mindie_elf_get_unload_status(
    uint64_t module_generation,
    MindieElfUnloadStatus* out_status
);
int32_t mindie_elf_get_last_launch_ids(
    uint64_t module_generation,
    uint32_t* out_stream_id,
    uint32_t* out_task_id
);

#if defined(MINDIE_TORCH_NPU_QUEUE) && MINDIE_TORCH_NPU_QUEUE

void* mindie_elf_get_current_npu_stream(int32_t need_empty);

int32_t mindie_elf_launch_torch_npu(
    void* func_handle,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    const char* op_name
);

int32_t mindie_elf_launch_torch_npu_checked(
    void* func_handle,
    uint64_t expected_module_generation,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    const char* op_name
);

int32_t mindie_elf_launch_replicated_torch_npu(
    void* func_handle,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    uint32_t num_shards,
    size_t shard_stride,
    const char* op_name
);

int32_t mindie_elf_launch_replicated_torch_npu_checked(
    void* func_handle,
    uint64_t expected_module_generation,
    uint32_t block_dim,
    const void* args_buf,
    size_t args_size,
    uint32_t num_shards,
    size_t shard_stride,
    const char* op_name
);

int32_t mindie_so_enqueue_torch_npu(
    MindieSoLaunchFn launch_fn,
    const void* user_ctx,
    size_t ctx_size,
    const char* op_name
);

#endif  // MINDIE_TORCH_NPU_QUEUE

#if defined(MINDIE_ELF_LAUNCHER_UNIT_TEST) && MINDIE_ELF_LAUNCHER_UNIT_TEST

using MindieTestAclCallback = void (*)(void*);

struct MindieElfTestRuntimeHooks {
    int32_t (*load_from_file)(const char*, void*, void**);
    int32_t (*load_from_data)(const void*, size_t, const void*, void**);
    int32_t (*unload)(void*);
    int32_t (*get_function)(void*, const char*, void**);
    int32_t (*launch_kernel_with_host_args)(void*, uint32_t, void*, void*, void*, size_t, void*, size_t);
    int32_t (*capture_get_info)(void*, int32_t*, void**);
    int32_t (*destroy_register_callback)(void*, MindieTestAclCallback, void*);
    int32_t (*get_last_task_and_stream_id)(uint32_t*, uint32_t*);
    void (*on_release_before_final_lock)(uint64_t);
    void (*on_drain_after_queue_swap)(void);
};

void mindie_elf_install_test_runtime(const MindieElfTestRuntimeHooks* hooks);
void mindie_elf_reset_test_state(void);

#endif  // MINDIE_ELF_LAUNCHER_UNIT_TEST

#ifdef __cplusplus
}  // extern "C"
#endif
