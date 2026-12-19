# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Host C++17 compiled harness veto tests for acl_graph_elf_launcher pin rollback & deferred reclaim."""

from __future__ import annotations

import ctypes
import shutil
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.kernel.target_kit.direct_elf_harness import native_source_dir


def _require_cxx() -> str:
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("host C++ compiler (g++ or clang++) required")
    return compiler


def _compile_and_run_cpp_harness(tmp_path: Path, test_name: str, harness_body: str) -> str:
    cc = _require_cxx()
    native_dir = native_source_dir()
    launcher_cpp = native_dir / "acl_graph_elf_launcher.cpp"
    harness_cpp = tmp_path / f"{test_name}.cpp"
    exe = tmp_path / test_name
    harness_cpp.write_text(harness_body, encoding="utf-8", newline="\n")
    comp = run_owned(
        ProcessSpec(
            (
                cc,
                "-O2",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pthread",
                "-DMINDIE_ELF_LAUNCHER_UNIT_TEST=1",
                "-I",
                str(native_dir),
                str(launcher_cpp),
                str(harness_cpp),
                "-ldl",
                "-o",
                str(exe),
            ),
            Deadline.from_timeout(30),
            cwd=tmp_path,
        )
    )
    assert comp.exit_code == 0, comp.stderr.decode("utf-8", errors="replace")
    run_res = run_owned(ProcessSpec((str(exe),), Deadline.from_timeout(20), cwd=tmp_path))
    stdout = run_res.stdout.decode("utf-8", errors="replace")
    stderr = run_res.stderr.decode("utf-8", errors="replace")
    assert run_res.exit_code == 0, f"harness {test_name} failed rc={run_res.exit_code}\nstdout={stdout}\nstderr={stderr}"
    return stdout


@pytest.mark.tier0
def test_cpp_launcher_production_so_exports_clean_c_abi_without_test_hooks(tmp_path: Path) -> None:
    """Production shared build compiles with -Wall -Wextra -Werror, exposes Slice 05 ABI, hides test hooks."""
    cc = _require_cxx()
    native_dir = native_source_dir()
    src = native_dir / "acl_graph_elf_launcher.cpp"
    out_so = tmp_path / "libmindie_launcher_prod.so"
    comp = run_owned(
        ProcessSpec(
            (
                cc,
                "-O2",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                str(src),
                "-ldl",
                "-o",
                str(out_so),
            ),
            Deadline.from_timeout(30),
            cwd=tmp_path,
        )
    )
    assert comp.exit_code == 0, comp.stderr.decode("utf-8", errors="replace")
    lib = ctypes.CDLL(str(out_so))
    for sym in (
        "mindie_elf_runtime_available",
        "mindie_elf_probe_capabilities",
        "mindie_elf_pin_capturing_stream",
        "mindie_elf_launch_checked_ex",
        "mindie_elf_launch_replicated_checked_ex",
        "mindie_elf_module_refcount",
        "mindie_elf_bound_graph_count",
        "mindie_elf_pin_module",
        "mindie_elf_unpin_module",
        "mindie_elf_unload",
        "mindie_elf_pending_reclaim_count",
        "mindie_elf_drain_reclaim_queue",
        "mindie_elf_get_physical_unload_ns",
        "mindie_elf_get_physical_unload_realtime_ns",
        "mindie_elf_get_unload_status",
        "mindie_elf_get_last_launch_ids",
    ):
        assert hasattr(lib, sym), f"missing exported C ABI symbol: {sym}"
    assert not hasattr(lib, "mindie_elf_install_test_runtime")
    assert not hasattr(lib, "mindie_elf_reset_test_state")

    class _Caps(ctypes.Structure):
        _fields_ = (
            ("runtime_available", ctypes.c_int32),
            ("load_from_data_available", ctypes.c_int32),
            ("capture_get_info_available", ctypes.c_int32),
            ("destroy_register_callback_available", ctypes.c_int32),
            ("torch_npu_queue_available", ctypes.c_int32),
            ("graph_hot_swap_supported", ctypes.c_int32),
            ("launcher_abi_version", ctypes.c_uint32),
        )

    lib.mindie_elf_probe_capabilities.argtypes = (ctypes.POINTER(_Caps),)
    lib.mindie_elf_probe_capabilities.restype = ctypes.c_int32
    caps = _Caps()
    assert lib.mindie_elf_probe_capabilities(ctypes.byref(caps)) == 0
    assert caps.launcher_abi_version == 2
    expected_hot_swap = (
        1
        if (
            caps.runtime_available == 1
            and caps.capture_get_info_available == 1
            and caps.destroy_register_callback_available == 1
        )
        else 0
    )
    assert caps.graph_hot_swap_supported == expected_hot_swap


@pytest.mark.tier0
def test_cpp_launcher_pin_status_and_capability_probe_fail_closed(tmp_path: Path) -> None:
    """Explicit not_capturing / pinned / pin_failed states and fail-closed probe when destroy callback is absent."""
    code = r'''
#include "acl_graph_elf_launcher.hpp"
#include <atomic>
#include <cstdio>
#include <cstring>

namespace {
std::atomic<int> g_launch_calls{0};
std::atomic<int> g_unload_calls{0};
int32_t g_capture_rc = 0;
int32_t g_capture_status = 0;
void* g_capture_ri = nullptr;

int32_t rt_load_file(const char*, void*, void** out_bin) {
    static int tag = 1;
    *out_bin = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000 + (++tag) * 16));
    return 0;
}
int32_t rt_load_data(const void*, size_t, const void*, void** out_bin) {
    return rt_load_file(nullptr, nullptr, out_bin);
}
int32_t rt_unload(void*) {
    g_unload_calls.fetch_add(1);
    return 0;
}
int32_t rt_get_fn(void* bin, const char*, void** out_fn) {
    *out_fn = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(bin) + 0x100);
    return 0;
}
int32_t rt_launch(void*, uint32_t, void*, void*, void*, size_t, void*, size_t) {
    g_launch_calls.fetch_add(1);
    return 0;
}
int32_t rt_capture_info(void*, int32_t* status, void** ri) {
    *status = g_capture_status;
    *ri = g_capture_ri;
    return g_capture_rc;
}
}  // namespace

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "CHECK FAILED line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    // 1. Missing destroy_register_callback -> probe reports unsupported; capturing launch fails closed.
    MindieElfTestRuntimeHooks hooks{};
    hooks.load_from_file = &rt_load_file;
    hooks.load_from_data = &rt_load_data;
    hooks.unload = &rt_unload;
    hooks.get_function = &rt_get_fn;
    hooks.launch_kernel_with_host_args = &rt_launch;
    hooks.capture_get_info = &rt_capture_info;
    hooks.destroy_register_callback = nullptr;
    mindie_elf_install_test_runtime(&hooks);

    MindieElfCapabilities caps{};
    CHECK(mindie_elf_probe_capabilities(&caps) == 0);
    CHECK(caps.runtime_available == 1);
    CHECK(caps.capture_get_info_available == 1);
    CHECK(caps.destroy_register_callback_available == 0);
    CHECK(caps.graph_hot_swap_supported == 0);
    CHECK(caps.launcher_abi_version == MINDIE_ELF_LAUNCHER_ABI_VERSION);

    MindieElfLoadReceipt rec{};
    uint8_t elf_bytes[16] = {1};
    CHECK(mindie_elf_load_from_data(elf_bytes, sizeof(elf_bytes), "entry_v_0000000000000001", "abi", &rec) == 0);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 1);

    uint64_t args = 42;
    void* stream = reinterpret_cast<void*>(0x2000);
    int32_t pin_status = -1;

    // 1a. Confirmed not capturing (status=0) -> NOT_CAPTURING, launch succeeds.
    g_capture_rc = 0;
    g_capture_status = 0;
    g_capture_ri = nullptr;
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), stream, &pin_status) == 0);
    CHECK(pin_status == MINDIE_GRAPH_PIN_NOT_CAPTURING);
    CHECK(g_launch_calls.load() == 1);
    CHECK(mindie_elf_bound_graph_count(rec.module_generation) == 0);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 1);

    // 1b. Query failure (capture_get_info rc != 0) -> PIN_FAILED, launch blocked, refcount balanced.
    g_capture_rc = 507001;
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), stream, &pin_status) == MINDIE_ELF_ERR_GRAPH_PIN_FAILED);
    CHECK(pin_status == MINDIE_GRAPH_PIN_FAILED);
    CHECK(g_launch_calls.load() == 1);
    CHECK(mindie_elf_bound_graph_count(rec.module_generation) == 0);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 1);

    // 1c. Active capture with missing destroy_register_callback -> PIN_FAILED + capability error, launch blocked, zero leak!
    g_capture_rc = 0;
    g_capture_status = 1;
    g_capture_ri = reinterpret_cast<void*>(0x3000);
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), stream, &pin_status) == MINDIE_ELF_ERR_GRAPH_CAPABILITY_UNAVAILABLE);
    CHECK(pin_status == MINDIE_GRAPH_PIN_FAILED);
    CHECK(g_launch_calls.load() == 1);
    CHECK(mindie_elf_bound_graph_count(rec.module_generation) == 0);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 1);

    // 2. Missing capture_get_info -> fails closed on non-null stream.
    hooks.capture_get_info = nullptr;
    mindie_elf_install_test_runtime(&hooks);
    CHECK(mindie_elf_probe_capabilities(&caps) == 0);
    CHECK(caps.capture_get_info_available == 0);
    CHECK(caps.graph_hot_swap_supported == 0);
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), stream, &pin_status) == MINDIE_ELF_ERR_GRAPH_CAPABILITY_UNAVAILABLE);
    CHECK(pin_status == MINDIE_GRAPH_PIN_FAILED);
    CHECK(g_launch_calls.load() == 1);

    CHECK(mindie_elf_unload(rec.module_generation) == 0);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 0);
    CHECK(g_unload_calls.load() == 1);
    mindie_elf_reset_test_state();
    std::printf("OK_PIN_STATUS_AND_CAPABILITIES\n");
    return 0;
}
'''
    out = _compile_and_run_cpp_harness(tmp_path, "test_pin_caps", code)
    assert "OK_PIN_STATUS_AND_CAPABILITIES" in out


@pytest.mark.tier0
def test_cpp_launcher_destroy_callback_failure_rolls_back_and_preserves_old_graph(tmp_path: Path) -> None:
    """Veto test: failed destroy-callback rolls back bound_graphs+refcount, preserves A, and defers reclaim off-callback."""
    code = r'''
#include "acl_graph_elf_launcher.hpp"
#include <atomic>
#include <cstdio>
#include <unordered_map>
#include <utility>

namespace {
std::atomic<int> g_launch_calls{0};
std::unordered_map<void*, int> g_unloads_by_bin;
void* g_active_ri = nullptr;
void* g_fail_ri = nullptr;
std::unordered_map<void*, std::pair<MindieTestAclCallback, void*>> g_callbacks;
uint64_t g_other_gen_for_deadlock_probe = 0;

int32_t rt_load_data(const void* data, size_t, const void*, void** out_bin) {
    const uint8_t tag = *static_cast<const uint8_t*>(data);
    *out_bin = reinterpret_cast<void*>(static_cast<uintptr_t>(0xA000 + tag * 0x100));
    return 0;
}
int32_t rt_load_file(const char*, void*, void** out_bin) {
    uint8_t tag = 1;
    return rt_load_data(&tag, 1, nullptr, out_bin);
}
int32_t rt_unload(void* bin) {
    g_unloads_by_bin[bin] += 1;
    // Prove NO launcher mutex is held while aclrtBinaryUnLoad runs (reentrant queries must not deadlock!).
    const int32_t pending = mindie_elf_pending_reclaim_count();
    const int32_t other_rc = mindie_elf_module_refcount(g_other_gen_for_deadlock_probe);
    if (pending < 0 || other_rc < 0) {
        return -99;
    }
    return 0;
}
int32_t rt_get_fn(void* bin, const char*, void** out_fn) {
    *out_fn = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(bin) + 0x20);
    return 0;
}
int32_t rt_launch(void*, uint32_t, void*, void*, void*, size_t, void*, size_t) {
    g_launch_calls.fetch_add(1);
    return 0;
}
int32_t rt_capture_info(void*, int32_t* status, void** ri) {
    *status = 1;
    *ri = g_active_ri;
    return 0;
}
int32_t rt_destroy_reg(void* ri, MindieTestAclCallback cb, void* user_data) {
    if (ri == g_fail_ri) {
        return 500001;  // Inject destroy-callback registration failure for candidate B!
    }
    g_callbacks[ri] = std::make_pair(cb, user_data);
    return 0;
}
}  // namespace

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "CHECK FAILED line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    MindieElfTestRuntimeHooks hooks{};
    hooks.load_from_file = &rt_load_file;
    hooks.load_from_data = &rt_load_data;
    hooks.unload = &rt_unload;
    hooks.get_function = &rt_get_fn;
    hooks.launch_kernel_with_host_args = &rt_launch;
    hooks.capture_get_info = &rt_capture_info;
    hooks.destroy_register_callback = &rt_destroy_reg;
    mindie_elf_install_test_runtime(&hooks);

    MindieElfCapabilities caps{};
    CHECK(mindie_elf_probe_capabilities(&caps) == 0);
    CHECK(caps.graph_hot_swap_supported == 1);

    // Load baseline A and pin to graph G_A.
    uint8_t elf_a = 1;
    uint8_t elf_b = 2;
    MindieElfLoadReceipt rec_a{};
    MindieElfLoadReceipt rec_b{};
    CHECK(mindie_elf_load_from_data(&elf_a, 1, "kernel_v_aaaaaaaaaaaaaaaa", "abi", &rec_a) == 0);
    CHECK(mindie_elf_load_from_data(&elf_b, 1, "kernel_v_bbbbbbbbbbbbbbbb", "abi", &rec_b) == 0);
    g_other_gen_for_deadlock_probe = rec_b.module_generation;

    void* bin_a = reinterpret_cast<void*>(static_cast<uintptr_t>(0xA100));
    void* bin_b = reinterpret_cast<void*>(static_cast<uintptr_t>(0xA200));
    void* graph_a = reinterpret_cast<void*>(0x4001);
    void* graph_b = reinterpret_cast<void*>(0x4002);
    void* stream = reinterpret_cast<void*>(0x5000);
    uint64_t args = 7;
    int32_t pin_status = -1;

    g_active_ri = graph_a;
    g_fail_ri = graph_b;
    CHECK(mindie_elf_launch_checked_ex(rec_a.func_handle, rec_a.module_generation, 1, &args, sizeof(args), stream, &pin_status) == 0);
    CHECK(pin_status == MINDIE_GRAPH_PIN_PINNED);
    CHECK(mindie_elf_bound_graph_count(rec_a.module_generation) == 1);
    CHECK(mindie_elf_module_refcount(rec_a.module_generation) == 2);
    CHECK(g_launch_calls.load() == 1);

    // Attempt capture for candidate B onto graph G_B where destroy callback FAILS -> immediate rollback!
    g_active_ri = graph_b;
    CHECK(mindie_elf_launch_checked_ex(rec_b.func_handle, rec_b.module_generation, 1, &args, sizeof(args), stream, &pin_status) == MINDIE_ELF_ERR_GRAPH_PIN_FAILED);
    CHECK(pin_status == MINDIE_GRAPH_PIN_FAILED);
    CHECK(mindie_elf_bound_graph_count(rec_b.module_generation) == 0);
    CHECK(mindie_elf_module_refcount(rec_b.module_generation) == 1);
    CHECK(g_launch_calls.load() == 1);  // B launch was blocked!

    // Retiring failed B immediately unloads B with zero leak.
    CHECK(mindie_elf_unload(rec_b.module_generation) == 0);
    CHECK(mindie_elf_module_refcount(rec_b.module_generation) == 0);
    CHECK(g_unloads_by_bin[bin_b] == 1);
    CHECK(mindie_elf_get_physical_unload_ns(rec_b.module_generation) > 0);

    // Old graph G_A and baseline A survived B's failure completely intact!
    CHECK(mindie_elf_bound_graph_count(rec_a.module_generation) == 1);
    CHECK(mindie_elf_module_refcount(rec_a.module_generation) == 2);

    // Unload A while G_A is still alive -> A stays resident (refcount 2 -> 1, physical unload NOT called yet).
    CHECK(mindie_elf_unload(rec_a.module_generation) == 0);
    CHECK(mindie_elf_module_refcount(rec_a.module_generation) == 1);
    CHECK(g_unloads_by_bin[bin_a] == 0);
    CHECK(mindie_elf_get_physical_unload_ns(rec_a.module_generation) == -1);

    // Fire G_A destroy callback -> MUST only enqueue onto deferred reclaim queue, NEVER unload inline!
    auto cb_pair = g_callbacks[graph_a];
    cb_pair.first(cb_pair.second);
    CHECK(g_unloads_by_bin[bin_a] == 0);
    CHECK(mindie_elf_pending_reclaim_count() == 1);
    CHECK(mindie_elf_get_physical_unload_ns(rec_a.module_generation) == -1);

    // Drain reclaim queue -> releases graph pin, unloads A OUTSIDE all mutexes, records true unload timestamp!
    uint32_t drained = 0;
    CHECK(mindie_elf_drain_reclaim_queue(&drained) == 0);
    CHECK(drained == 1);
    CHECK(mindie_elf_pending_reclaim_count() == 0);
    CHECK(g_unloads_by_bin[bin_a] == 1);
    CHECK(mindie_elf_module_refcount(rec_a.module_generation) == 0);
    CHECK(mindie_elf_get_physical_unload_ns(rec_a.module_generation) > 0);

    // Stale generation A rejected after retire.
    CHECK(mindie_elf_launch_checked_ex(rec_a.func_handle, rec_a.module_generation, 1, &args, sizeof(args), stream, &pin_status) == MINDIE_ELF_ERR_STALE_OR_UNKNOWN_MODULE);

    mindie_elf_reset_test_state();
    std::printf("OK_PIN_ROLLBACK_AND_DEFERRED_RECLAIM\n");
    return 0;
}
'''
    out = _compile_and_run_cpp_harness(tmp_path, "test_pin_rollback", code)
    assert "OK_PIN_ROLLBACK_AND_DEFERRED_RECLAIM" in out


@pytest.mark.tier0
def test_cpp_launcher_concurrent_registration_waits_and_double_unpin_rejected(tmp_path: Path) -> None:
    """Concurrent pin attempts serialize on graph_cv; explicit unpin cannot steal graph-callback refcount."""
    code = r'''
#include "acl_graph_elf_launcher.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>

namespace {
std::atomic<int> g_reg_calls{0};
std::atomic<int> g_unload_calls{0};
std::mutex g_gate_mu;
std::condition_variable g_gate_cv;
bool g_entered_reg = false;
bool g_release_reg = false;
int32_t g_reg_rc = 0;
MindieTestAclCallback g_saved_cb = nullptr;
void* g_saved_user = nullptr;
void* g_ri = reinterpret_cast<void*>(0x6001);

int32_t rt_load_data(const void*, size_t, const void*, void** out_bin) {
    static int id = 1;
    *out_bin = reinterpret_cast<void*>(static_cast<uintptr_t>(0xB000 + (++id) * 16));
    return 0;
}
int32_t rt_load_file(const char*, void*, void** out_bin) { return rt_load_data(nullptr, 0, nullptr, out_bin); }
int32_t rt_unload(void*) { g_unload_calls.fetch_add(1); return 0; }
int32_t rt_get_fn(void* bin, const char*, void** out_fn) {
    *out_fn = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(bin) + 0x10);
    return 0;
}
int32_t rt_launch(void*, uint32_t, void*, void*, void*, size_t, void*, size_t) { return 0; }
int32_t rt_capture_info(void*, int32_t* status, void** ri) {
    *status = 1;
    *ri = g_ri;
    return 0;
}
int32_t rt_destroy_reg(void*, MindieTestAclCallback cb, void* user_data) {
    g_reg_calls.fetch_add(1);
    {
        std::unique_lock<std::mutex> lock(g_gate_mu);
        g_entered_reg = true;
        g_gate_cv.notify_all();
        g_gate_cv.wait(lock, [] { return g_release_reg; });
    }
    if (g_reg_rc == 0) {
        g_saved_cb = cb;
        g_saved_user = user_data;
    }
    return g_reg_rc;
}
}  // namespace

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "CHECK FAILED line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    MindieElfTestRuntimeHooks hooks{};
    hooks.load_from_file = &rt_load_file;
    hooks.load_from_data = &rt_load_data;
    hooks.unload = &rt_unload;
    hooks.get_function = &rt_get_fn;
    hooks.launch_kernel_with_host_args = &rt_launch;
    hooks.capture_get_info = &rt_capture_info;
    hooks.destroy_register_callback = &rt_destroy_reg;
    mindie_elf_install_test_runtime(&hooks);

    uint8_t elf = 1;
    MindieElfLoadReceipt rec{};
    CHECK(mindie_elf_load_from_data(&elf, 1, "kernel_v_1111111111111111", "abi", &rec) == 0);

    void* stream = reinterpret_cast<void*>(0x7000);
    int32_t pin1 = -1;
    int32_t pin2 = -1;
    int32_t rc1 = -99;
    int32_t rc2 = -99;
    std::atomic<bool> t2_done{false};

    // Thread 1 begins registration and pauses inside destroy_register_callback.
    std::thread t1([&] {
        rc1 = mindie_elf_pin_capturing_stream(rec.module_generation, stream, &pin1, nullptr);
    });
    {
        std::unique_lock<std::mutex> lock(g_gate_mu);
        g_gate_cv.wait(lock, [] { return g_entered_reg; });
    }
    // Thread 2 attempts to pin the SAME graph -> must WAIT until Thread 1 finishes!
    std::thread t2([&] {
        rc2 = mindie_elf_pin_capturing_stream(rec.module_generation, stream, &pin2, nullptr);
        t2_done.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(!t2_done.load());  // Thread 2 is blocked waiting on registration result!

    {
        std::lock_guard<std::mutex> lock(g_gate_mu);
        g_release_reg = true;
    }
    g_gate_cv.notify_all();
    t1.join();
    t2.join();

    CHECK(rc1 == 0 && rc2 == 0);
    CHECK(pin1 == MINDIE_GRAPH_PIN_PINNED && pin2 == MINDIE_GRAPH_PIN_PINNED);
    CHECK(g_reg_calls.load() == 1);  // Registered ONCE!
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 2);  // Owner + single graph pin!

    // Explicit unpin MUST fail when no explicit pin was acquired (cannot steal graph-callback pin!).
    CHECK(mindie_elf_unpin_module(rec.module_generation) == MINDIE_ELF_ERR_INVALID_ARG);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 2);

    // Explicit pin + unpin pairs cleanly without interfering with graph pin.
    CHECK(mindie_elf_pin_module(rec.module_generation) == 0);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 3);
    CHECK(mindie_elf_unpin_module(rec.module_generation) == 0);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 2);
    CHECK(mindie_elf_unpin_module(rec.module_generation) == MINDIE_ELF_ERR_INVALID_ARG);

    // Unload + fire destroy callback + drain -> clean zero refcount!
    CHECK(mindie_elf_unload(rec.module_generation) == 0);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 1);
    g_saved_cb(g_saved_user);
    uint32_t drained = 0;
    CHECK(mindie_elf_drain_reclaim_queue(&drained) == 0);
    CHECK(drained == 1);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 0);
    CHECK(g_unload_calls.load() == 1);

    mindie_elf_reset_test_state();
    std::printf("OK_CONCURRENT_AND_DOUBLE_UNPIN\n");
    return 0;
}
'''
    out = _compile_and_run_cpp_harness(tmp_path, "test_concurrent_pin", code)
    assert "OK_CONCURRENT_AND_DOUBLE_UNPIN" in out


@pytest.mark.tier0
def test_cpp_launcher_aba_model_ri_pointer_reuse_before_drain(tmp_path: Path) -> None:
    """Reusing an AclMdlRI address after destroy-callback enqueue (before manual drain) must re-pin cleanly."""
    code = r'''
#include "acl_graph_elf_launcher.hpp"
#include <atomic>
#include <cstdio>
#include <utility>
#include <vector>

namespace {
std::atomic<int> g_reg_calls{0};
std::atomic<int> g_unload_calls{0};
std::vector<std::pair<MindieTestAclCallback, void*>> g_callbacks;
void* g_reused_ri = reinterpret_cast<void*>(0x4001);

int32_t rt_load_data(const void*, size_t, const void*, void** out_bin) {
    *out_bin = reinterpret_cast<void*>(0xC001);
    return 0;
}
int32_t rt_load_file(const char*, void*, void** out_bin) {
    return rt_load_data(nullptr, 0, nullptr, out_bin);
}
int32_t rt_unload(void*) {
    g_unload_calls.fetch_add(1);
    return 0;
}
int32_t rt_get_fn(void*, const char*, void** out_fn) {
    *out_fn = reinterpret_cast<void*>(0xC101);
    return 0;
}
int32_t rt_launch(void*, uint32_t, void*, void*, void*, size_t, void*, size_t) { return 0; }
int32_t rt_capture_info(void*, int32_t* status, void** ri) {
    *status = 1;
    *ri = g_reused_ri;
    return 0;
}
int32_t rt_destroy_reg(void*, MindieTestAclCallback cb, void* user) {
    g_reg_calls.fetch_add(1);
    g_callbacks.emplace_back(cb, user);
    return 0;
}
}  // namespace

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    MindieElfTestRuntimeHooks hooks{};
    hooks.load_from_file = &rt_load_file;
    hooks.load_from_data = &rt_load_data;
    hooks.unload = &rt_unload;
    hooks.get_function = &rt_get_fn;
    hooks.launch_kernel_with_host_args = &rt_launch;
    hooks.capture_get_info = &rt_capture_info;
    hooks.destroy_register_callback = &rt_destroy_reg;
    mindie_elf_install_test_runtime(&hooks);

    uint8_t elf = 1;
    MindieElfLoadReceipt rec{};
    CHECK(mindie_elf_load_from_data(&elf, 1, "aba_kernel_v_1111111111111111", "abi", &rec) == 0);
    void* stream = reinterpret_cast<void*>(0x5000);
    uint64_t args = 1;
    int32_t pin_status = -1;

    // Graph #1 captures with model_ri = 0x4001 -> callback #1 registered, refcount = 2.
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), stream, &pin_status) == 0);
    CHECK(pin_status == MINDIE_GRAPH_PIN_PINNED);
    CHECK(g_reg_calls.load() == 1);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 2);

    // Graph #1 is destroyed: callback #1 fires and enqueues reclaim item, WITHOUT calling drain_reclaim_queue!
    CHECK(g_callbacks.size() == 1);
    g_callbacks[0].first(g_callbacks[0].second);
    CHECK(mindie_elf_pending_reclaim_count() == 1);
    CHECK(g_unload_calls.load() == 0);

    // Graph #2 is immediately created by CANN reusing the EXACT SAME pointer 0x4001!
    // pin_module_to_capturing_stream MUST drain the stale reclaim item first and register callback #2!
    pin_status = -1;
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), stream, &pin_status) == 0);
    CHECK(pin_status == MINDIE_GRAPH_PIN_PINNED);
    CHECK(g_reg_calls.load() == 2);
    CHECK(g_callbacks.size() == 2);
    CHECK(mindie_elf_pending_reclaim_count() == 0);
    CHECK(mindie_elf_bound_graph_count(rec.module_generation) == 1);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 2);

    // Unload owner ref while Graph #2 is still alive -> module MUST remain resident (refcount == 1, 0 unloads)!
    CHECK(mindie_elf_unload(rec.module_generation) == 0);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 1);
    CHECK(g_unload_calls.load() == 0);

    // Now destroy Graph #2 and drain -> refcount drops to 0 and module unloads exactly once!
    g_callbacks[1].first(g_callbacks[1].second);
    CHECK(mindie_elf_pending_reclaim_count() == 1);
    uint32_t drained = 0;
    CHECK(mindie_elf_drain_reclaim_queue(&drained) == 0);
    CHECK(drained == 1);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 0);
    CHECK(g_unload_calls.load() == 1);

    mindie_elf_reset_test_state();
    std::printf("OK_ABA_MODEL_RI_REUSE\n");
    return 0;
}
'''
    out = _compile_and_run_cpp_harness(tmp_path, "test_aba_model_ri_reuse", code)
    assert "OK_ABA_MODEL_RI_REUSE" in out


@pytest.mark.tier0
def test_cpp_launcher_records_last_launch_ids_and_realtime_unload_timestamp(tmp_path: Path) -> None:
    """Launcher captures hardware (stream_id, task_id) via get_last_task_and_stream_id and realtime unload ns."""
    code = r'''
#include "acl_graph_elf_launcher.hpp"
#include <atomic>
#include <cstdio>
#include <cstdint>

namespace {
std::atomic<uint32_t> g_task_seq{70};
std::atomic<int32_t> g_launch_rc{0};
std::atomic<int32_t> g_id_query_rc{0};
int32_t rt_load_data(const void*, size_t, const void*, void** out_bin) {
    *out_bin = reinterpret_cast<void*>(0xE001);
    return 0;
}
int32_t rt_load_file(const char*, void*, void** out_bin) {
    return rt_load_data(nullptr, 0, nullptr, out_bin);
}
int32_t rt_unload(void*) { return 0; }
int32_t rt_get_fn(void*, const char*, void** out_fn) {
    *out_fn = reinterpret_cast<void*>(0xE101);
    return 0;
}
int32_t rt_launch(void*, uint32_t, void*, void*, void*, size_t, void*, size_t) {
    if (g_launch_rc.load() != 0) {
        return g_launch_rc.load();
    }
    g_task_seq.fetch_add(1);
    return 0;
}
int32_t rt_get_last_ids(uint32_t* out_task_id, uint32_t* out_stream_id) {
    if (g_id_query_rc.load() != 0) {
        return g_id_query_rc.load();
    }
    *out_task_id = g_task_seq.load();
    *out_stream_id = 27U;
    return 0;
}
}  // namespace

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    MindieElfTestRuntimeHooks hooks{};
    hooks.load_from_file = &rt_load_file;
    hooks.load_from_data = &rt_load_data;
    hooks.unload = &rt_unload;
    hooks.get_function = &rt_get_fn;
    hooks.launch_kernel_with_host_args = &rt_launch;
    hooks.get_last_task_and_stream_id = &rt_get_last_ids;
    mindie_elf_install_test_runtime(&hooks);

    uint8_t elf = 1;
    MindieElfLoadReceipt rec{};
    CHECK(mindie_elf_load_from_data(&elf, 1, "id_kernel_v_1234567890abcdef", "abi", &rec) == 0);

    uint32_t sid = 999U;
    uint32_t tid = 999U;
    CHECK(mindie_elf_get_last_launch_ids(rec.module_generation, &sid, &tid) == 0);
    CHECK(mindie_elf_get_physical_unload_realtime_ns(rec.module_generation) == -1);

    uint64_t args = 1;
    int32_t pin_status = -1;
    // Launch 1 succeeds and records (27, 71).
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), nullptr, &pin_status) == 0);
    CHECK(pin_status == MINDIE_GRAPH_PIN_NOT_CAPTURING);
    CHECK(mindie_elf_get_last_launch_ids(rec.module_generation, &sid, &tid) == 1);
    CHECK(sid == 27U);
    CHECK(tid == 71U);

    // Launch 2 succeeds in launch, but get_last_task_and_stream_id fails -> MUST return 0 (never stale Launch 1 IDs!).
    g_id_query_rc.store(-42);
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), nullptr, &pin_status) == 0);
    sid = 999U;
    tid = 999U;
    CHECK(mindie_elf_get_last_launch_ids(rec.module_generation, &sid, &tid) == 0);
    CHECK(sid == 0U && tid == 0U);

    // Launch 3 recovers -> records (27, 73).
    g_id_query_rc.store(0);
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), nullptr, &pin_status) == 0);
    CHECK(mindie_elf_get_last_launch_ids(rec.module_generation, &sid, &tid) == 1);
    CHECK(sid == 27U && tid == 73U);

    // Launch 4 fails in rt_launch -> MUST clear previous IDs and return 0!
    g_launch_rc.store(-99);
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), nullptr, &pin_status) == -99);
    CHECK(mindie_elf_get_last_launch_ids(rec.module_generation, &sid, &tid) == 0);
    g_launch_rc.store(0);

    // Launch 5 with missing hook (nullptr) after a fresh valid launch -> MUST return 0 (never stale)!
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), nullptr, &pin_status) == 0);
    CHECK(mindie_elf_get_last_launch_ids(rec.module_generation, &sid, &tid) == 1);
    hooks.get_last_task_and_stream_id = nullptr;
    mindie_elf_install_test_runtime(&hooks);
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), nullptr, &pin_status) == 0);
    CHECK(mindie_elf_get_last_launch_ids(rec.module_generation, &sid, &tid) == 0);

    CHECK(mindie_elf_unload(rec.module_generation) == 0);
    CHECK(mindie_elf_get_physical_unload_ns(rec.module_generation) > 0);
    CHECK(mindie_elf_get_physical_unload_realtime_ns(rec.module_generation) > 1000000000000000000LL);
    CHECK(mindie_elf_get_last_launch_ids(rec.module_generation, &sid, &tid) == MINDIE_ELF_ERR_STALE_OR_UNKNOWN_MODULE);

    mindie_elf_reset_test_state();
    std::printf("OK_LAUNCH_IDS_AND_REALTIME_UNLOAD\n");
    return 0;
}
'''
    out = _compile_and_run_cpp_harness(tmp_path, "test_launch_ids_and_realtime_unload", code)
    assert "OK_LAUNCH_IDS_AND_REALTIME_UNLOAD" in out


@pytest.mark.tier0
def test_cpp_launcher_r01_no_resurrection_after_final_release_concurrent(tmp_path: Path) -> None:
    """R01 regression: final 1->0 ref release is serialized with registry removal; concurrent readers cannot resurrect."""
    code = r'''
#include "acl_graph_elf_launcher.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace {
std::mutex g_unload_mu;
std::unordered_map<void*, int> g_unload_counts;
std::mutex g_hook_mu;
std::condition_variable g_hook_cv;
uint64_t g_target_gen = 0ULL;
bool g_hit_release_hook = false;
bool g_allow_release_continue = false;
std::atomic<bool> g_hook_armed{false};

int32_t rt_load_data(const void*, size_t, const void*, void** out_bin) {
    static std::atomic<uintptr_t> seq{1};
    *out_bin = reinterpret_cast<void*>(0x100000ULL + seq.fetch_add(1) * 0x100ULL);
    return 0;
}
int32_t rt_load_file(const char*, void*, void** out_bin) {
    return rt_load_data(nullptr, 0, nullptr, out_bin);
}
int32_t rt_unload(void* bin) {
    std::lock_guard<std::mutex> lock(g_unload_mu);
    g_unload_counts[bin] += 1;
    return 0;
}
int32_t rt_get_fn(void* bin, const char*, void** out_fn) {
    *out_fn = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(bin) + 0x20ULL);
    return 0;
}
int32_t rt_launch(void*, uint32_t, void*, void*, void*, size_t, void*, size_t) { return 0; }
int32_t rt_get_last_ids(uint32_t* out_tid, uint32_t* out_sid) {
    *out_tid = 91U;
    *out_sid = 17U;
    return 0;
}

void hook_release_before_final_lock(uint64_t mod_gen) {
    if (!g_hook_armed.load(std::memory_order_acquire) || mod_gen != g_target_gen) {
        return;
    }
    if (!g_hook_armed.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    std::unique_lock<std::mutex> lock(g_hook_mu);
    g_hit_release_hook = true;
    g_hook_cv.notify_all();
    g_hook_cv.wait(lock, [] { return g_allow_release_continue; });
}
}  // namespace

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "R01 FAIL line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    MindieElfTestRuntimeHooks hooks{};
    hooks.load_from_file = &rt_load_file;
    hooks.load_from_data = &rt_load_data;
    hooks.unload = &rt_unload;
    hooks.get_function = &rt_get_fn;
    hooks.launch_kernel_with_host_args = &rt_launch;
    hooks.get_last_task_and_stream_id = &rt_get_last_ids;
    hooks.on_release_before_final_lock = &hook_release_before_final_lock;
    mindie_elf_install_test_runtime(&hooks);

    // Part 1: Deterministic 2-thread interleaving at the exact final-release window.
    uint8_t elf = 1;
    MindieElfLoadReceipt rec{};
    CHECK(mindie_elf_load_from_data(&elf, 1, "r01_kernel_v_1111111111111111", "abi", &rec) == 0);
    uint64_t args = 1;
    int32_t pin_status = -1;
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), nullptr, &pin_status) == 0);

    g_target_gen = rec.module_generation;
    g_hit_release_hook = false;
    g_allow_release_continue = false;
    g_hook_armed.store(true, std::memory_order_release);

    std::atomic<int32_t> unload_rc{-99};
    std::thread t_unloader([&] {
        unload_rc.store(mindie_elf_unload(rec.module_generation));
    });
    {
        std::unique_lock<std::mutex> lock(g_hook_mu);
        g_hook_cv.wait(lock, [] { return g_hit_release_hook; });
    }

    // While unloader is paused right before acquiring registry_mutex() to drop 1 -> 0,
    // reader thread queries bound_graph_count and last_launch_ids safely!
    uint32_t sid = 0U, tid = 0U;
    CHECK(mindie_elf_bound_graph_count(rec.module_generation) == 0);
    const int32_t id_rc = mindie_elf_get_last_launch_ids(rec.module_generation, &sid, &tid);
    CHECK(id_rc == 1 && sid == 17U && tid == 91U);

    // Resume unloader -> completes final 1 -> 0 under registry_mutex and unloads once.
    {
        std::lock_guard<std::mutex> lock(g_hook_mu);
        g_allow_release_continue = true;
    }
    g_hook_cv.notify_all();
    t_unloader.join();
    CHECK(unload_rc.load() == 0);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 0);
    CHECK(mindie_elf_bound_graph_count(rec.module_generation) == 0);
    CHECK(mindie_elf_get_last_launch_ids(rec.module_generation, &sid, &tid) == MINDIE_ELF_ERR_STALE_OR_UNKNOWN_MODULE);

    // Part 2: Tight 2-thread contention loop hammering final unload vs concurrent readers.
    hooks.on_release_before_final_lock = nullptr;
    mindie_elf_install_test_runtime(&hooks);
    std::atomic<bool> race_failed{false};
    for (int iter = 0; iter < 300; ++iter) {
        MindieElfLoadReceipt r{};
        CHECK(mindie_elf_load_from_data(&elf, 1, "r01_race_v_2222222222222222", "abi", &r) == 0);
        CHECK(mindie_elf_launch_checked_ex(r.func_handle, r.module_generation, 1, &args, sizeof(args), nullptr, &pin_status) == 0);
        std::atomic<bool> start{false};
        std::thread reader([&] {
            while (!start.load(std::memory_order_acquire)) {
            }
            for (int k = 0; k < 20; ++k) {
                const int32_t bg = mindie_elf_bound_graph_count(r.module_generation);
                if (bg != 0) {
                    race_failed.store(true, std::memory_order_release);
                    return;
                }
                uint32_t ls = 0U, lt = 0U;
                const int32_t lrc = mindie_elf_get_last_launch_ids(r.module_generation, &ls, &lt);
                if (lrc != 1 && lrc != MINDIE_ELF_ERR_STALE_OR_UNKNOWN_MODULE) {
                    race_failed.store(true, std::memory_order_release);
                    return;
                }
            }
        });
        std::thread unloader([&] {
            while (!start.load(std::memory_order_acquire)) {
            }
            if (mindie_elf_unload(r.module_generation) != 0) {
                race_failed.store(true, std::memory_order_release);
            }
        });
        start.store(true, std::memory_order_release);
        reader.join();
        unloader.join();
        CHECK(!race_failed.load(std::memory_order_acquire));
        CHECK(mindie_elf_module_refcount(r.module_generation) == 0);
        CHECK(mindie_elf_get_physical_unload_ns(r.module_generation) > 0);
    }

    {
        std::lock_guard<std::mutex> lock(g_unload_mu);
        for (const auto& kv : g_unload_counts) {
            CHECK(kv.second == 1);  // Every module unloaded EXACTLY once, zero double-unload!
        }
    }

    mindie_elf_reset_test_state();
    std::printf("OK_R01_NO_RESURRECTION\n");
    return 0;
}
'''
    out = _compile_and_run_cpp_harness(tmp_path, "test_r01_no_resurrection", code)
    assert "OK_R01_NO_RESURRECTION" in out


@pytest.mark.tier0
def test_cpp_launcher_r02_concurrent_drain_aba_model_ri_interleaving(tmp_path: Path) -> None:
    """R02 regression: concurrent drain mid-flight cannot let ABA AclMdlRI reuse skip pinning Graph #2."""
    code = r'''
#include "acl_graph_elf_launcher.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace {
std::atomic<int> g_reg_calls{0};
std::atomic<int> g_unload_calls{0};
std::mutex g_cb_mu;
std::vector<std::pair<MindieTestAclCallback, void*>> g_callbacks;
void* g_reused_ri = reinterpret_cast<void*>(0x4001);

std::mutex g_drain_mu;
std::condition_variable g_drain_cv;
bool g_drain_paused = false;
bool g_drain_release = false;
std::atomic<bool> g_drain_hook_armed{false};

int32_t rt_load_data(const void*, size_t, const void*, void** out_bin) {
    *out_bin = reinterpret_cast<void*>(0xD001);
    return 0;
}
int32_t rt_load_file(const char*, void*, void** out_bin) { return rt_load_data(nullptr, 0, nullptr, out_bin); }
int32_t rt_unload(void*) { g_unload_calls.fetch_add(1); return 0; }
int32_t rt_get_fn(void*, const char*, void** out_fn) {
    *out_fn = reinterpret_cast<void*>(0xD101);
    return 0;
}
int32_t rt_launch(void*, uint32_t, void*, void*, void*, size_t, void*, size_t) { return 0; }
int32_t rt_capture_info(void*, int32_t* status, void** ri) {
    *status = 1;
    *ri = g_reused_ri;
    return 0;
}
int32_t rt_destroy_reg(void*, MindieTestAclCallback cb, void* user) {
    g_reg_calls.fetch_add(1);
    std::lock_guard<std::mutex> lock(g_cb_mu);
    g_callbacks.emplace_back(cb, user);
    return 0;
}

void hook_drain_after_swap() {
    if (!g_drain_hook_armed.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    std::unique_lock<std::mutex> lock(g_drain_mu);
    g_drain_paused = true;
    g_drain_cv.notify_all();
    g_drain_cv.wait(lock, [] { return g_drain_release; });
}
}  // namespace

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "R02 FAIL line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    MindieElfTestRuntimeHooks hooks{};
    hooks.load_from_file = &rt_load_file;
    hooks.load_from_data = &rt_load_data;
    hooks.unload = &rt_unload;
    hooks.get_function = &rt_get_fn;
    hooks.launch_kernel_with_host_args = &rt_launch;
    hooks.capture_get_info = &rt_capture_info;
    hooks.destroy_register_callback = &rt_destroy_reg;
    hooks.on_drain_after_queue_swap = &hook_drain_after_swap;
    mindie_elf_install_test_runtime(&hooks);

    uint8_t elf = 1;
    MindieElfLoadReceipt rec{};
    CHECK(mindie_elf_load_from_data(&elf, 1, "r02_aba_v_3333333333333333", "abi", &rec) == 0);
    void* stream = reinterpret_cast<void*>(0x5000);
    uint64_t args = 1;
    int32_t pin_status = -1;

    // 1. Capture Graph #1 with model_ri = 0x4001 -> callback #1 registered, refcount = 2.
    CHECK(mindie_elf_launch_checked_ex(rec.func_handle, rec.module_generation, 1, &args, sizeof(args), stream, &pin_status) == 0);
    CHECK(pin_status == MINDIE_GRAPH_PIN_PINNED);
    CHECK(g_reg_calls.load() == 1);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 2);

    // 2. Destroy Graph #1 -> callback #1 fires and enqueues reclaim item.
    {
        std::lock_guard<std::mutex> lock(g_cb_mu);
        CHECK(g_callbacks.size() == 1);
        g_callbacks[0].first(g_callbacks[0].second);
    }
    CHECK(mindie_elf_pending_reclaim_count() == 1);

    // 3. Thread A starts drain and pauses RIGHT AFTER swapping reclaim_queue (queue is empty,
    //    old bound_graphs entry NOT yet erased!).
    g_drain_paused = false;
    g_drain_release = false;
    g_drain_hook_armed.store(true, std::memory_order_release);
    uint32_t drained = 0;
    int32_t drain_rc = -99;
    std::thread t_drainer([&] {
        drain_rc = mindie_elf_drain_reclaim_queue(&drained);
    });
    {
        std::unique_lock<std::mutex> lock(g_drain_mu);
        g_drain_cv.wait(lock, [] { return g_drain_paused; });
    }
    CHECK(mindie_elf_pending_reclaim_count() == 0);

    // 4. Thread B concurrently captures Graph #2 reusing EXACT SAME model_ri = 0x4001!
    //    Thread B MUST NOT observe stale kPinned and return early!
    std::atomic<bool> t_capture_done{false};
    int32_t cap2_rc = -99;
    int32_t cap2_pin = -1;
    std::thread t_capturer([&] {
        cap2_rc = mindie_elf_launch_checked_ex(
            rec.func_handle, rec.module_generation, 1, &args, sizeof(args), stream, &cap2_pin
        );
        t_capture_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    CHECK(!t_capture_done.load(std::memory_order_acquire));

    // 5. Release Thread A drainer -> erases incarnation #1 -> Thread B unblocks and registers callback #2!
    {
        std::lock_guard<std::mutex> lock(g_drain_mu);
        g_drain_release = true;
    }
    g_drain_cv.notify_all();
    t_drainer.join();
    t_capturer.join();

    CHECK(drain_rc == 0 && drained == 1);
    CHECK(cap2_rc == 0 && cap2_pin == MINDIE_GRAPH_PIN_PINNED);
    CHECK(g_reg_calls.load() == 2);  // Graph #2 got its OWN destroy callback!
    CHECK(mindie_elf_bound_graph_count(rec.module_generation) == 1);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 2);

    // 6. Unload owner while Graph #2 is still alive -> module stays resident (refcount == 1, 0 unloads)!
    CHECK(mindie_elf_unload(rec.module_generation) == 0);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 1);
    CHECK(g_unload_calls.load() == 0);

    // 7. Destroy Graph #2 and drain -> refcount drops to 0 and unloads once!
    {
        std::lock_guard<std::mutex> lock(g_cb_mu);
        CHECK(g_callbacks.size() == 2);
        g_callbacks[1].first(g_callbacks[1].second);
    }
    drained = 0;
    CHECK(mindie_elf_drain_reclaim_queue(&drained) == 0);
    CHECK(drained == 1);
    CHECK(mindie_elf_module_refcount(rec.module_generation) == 0);
    CHECK(g_unload_calls.load() == 1);

    mindie_elf_reset_test_state();
    std::printf("OK_R02_CONCURRENT_DRAIN_ABA\n");
    return 0;
}
'''
    out = _compile_and_run_cpp_harness(tmp_path, "test_r02_concurrent_drain_aba", code)
    assert "OK_R02_CONCURRENT_DRAIN_ABA" in out


@pytest.mark.tier0
def test_cpp_launcher_r05_unload_pending_failed_and_unavailable_never_fabricates_timestamp(tmp_path: Path) -> None:
    """R05 regression: pending/failed/unavailable unload never publishes physical unload timestamp."""
    code = r'''
#include "acl_graph_elf_launcher.hpp"
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <mutex>
#include <thread>

namespace {
std::atomic<int32_t> g_unload_rc{0};
std::mutex g_ul_mu;
std::condition_variable g_ul_cv;
bool g_block_unload = false;
bool g_in_unload = false;
bool g_resume_unload = false;
MindieTestAclCallback g_saved_cb = nullptr;
void* g_saved_user = nullptr;

int32_t rt_load_data(const void*, size_t, const void*, void** out_bin) {
    static std::atomic<uintptr_t> id{1};
    *out_bin = reinterpret_cast<void*>(0xF000ULL + id.fetch_add(1) * 0x100ULL);
    return 0;
}
int32_t rt_load_file(const char*, void*, void** out_bin) { return rt_load_data(nullptr, 0, nullptr, out_bin); }
int32_t rt_unload(void*) {
    if (g_block_unload) {
        std::unique_lock<std::mutex> lock(g_ul_mu);
        g_in_unload = true;
        g_ul_cv.notify_all();
        g_ul_cv.wait(lock, [] { return g_resume_unload; });
    }
    return g_unload_rc.load();
}
int32_t rt_get_fn(void* bin, const char*, void** out_fn) {
    *out_fn = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(bin) + 0x10ULL);
    return 0;
}
int32_t rt_launch(void*, uint32_t, void*, void*, void*, size_t, void*, size_t) { return 0; }
int32_t rt_capture_info(void*, int32_t* status, void** ri) {
    *status = 1;
    *ri = reinterpret_cast<void*>(0x8888);
    return 0;
}
int32_t rt_destroy_reg(void*, MindieTestAclCallback cb, void* user) {
    g_saved_cb = cb;
    g_saved_user = user;
    return 0;
}
}  // namespace

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "R05 FAIL line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    MindieElfTestRuntimeHooks hooks{};
    hooks.load_from_file = &rt_load_file;
    hooks.load_from_data = &rt_load_data;
    hooks.unload = &rt_unload;
    hooks.get_function = &rt_get_fn;
    hooks.launch_kernel_with_host_args = &rt_launch;
    hooks.capture_get_info = &rt_capture_info;
    hooks.destroy_register_callback = &rt_destroy_reg;
    mindie_elf_install_test_runtime(&hooks);

    uint8_t elf = 1;

    // 1. In-flight pending unload: absent from live_slots, yet state == PENDING and timestamps == -1!
    MindieElfLoadReceipt r1{};
    CHECK(mindie_elf_load_from_data(&elf, 1, "r05_pending_v_1111111111111111", "abi", &r1) == 0);
    g_block_unload = true;
    g_in_unload = false;
    g_resume_unload = false;
    g_unload_rc.store(0);
    int32_t rc1 = -99;
    std::thread t1([&] { rc1 = mindie_elf_unload(r1.module_generation); });
    {
        std::unique_lock<std::mutex> lock(g_ul_mu);
        g_ul_cv.wait(lock, [] { return g_in_unload; });
    }
    MindieElfUnloadStatus st{};
    CHECK(mindie_elf_get_unload_status(r1.module_generation, &st) == 0);
    CHECK(st.module_generation == r1.module_generation);
    CHECK(st.state == MINDIE_UNLOAD_PENDING);
    CHECK(st.monotonic_ns == -1 && st.realtime_ns == -1);
    CHECK(mindie_elf_get_physical_unload_ns(r1.module_generation) == -1);
    CHECK(mindie_elf_get_physical_unload_realtime_ns(r1.module_generation) == -1);

    // Let unload succeed -> state becomes SUCCEEDED with valid timestamps.
    {
        std::lock_guard<std::mutex> lock(g_ul_mu);
        g_resume_unload = true;
    }
    g_ul_cv.notify_all();
    t1.join();
    g_block_unload = false;
    CHECK(rc1 == 0);
    CHECK(mindie_elf_get_unload_status(r1.module_generation, &st) == 0);
    CHECK(st.state == MINDIE_UNLOAD_SUCCEEDED && st.unload_rc == 0);
    CHECK(st.monotonic_ns > 0 && st.realtime_ns > 0);
    CHECK(mindie_elf_get_physical_unload_ns(r1.module_generation) == st.monotonic_ns);
    CHECK(mindie_elf_get_physical_unload_realtime_ns(r1.module_generation) == st.realtime_ns);

    // 2. Direct unload returns error -> state == FAILED, rc preserved, timestamps remain -1!
    MindieElfLoadReceipt r2{};
    CHECK(mindie_elf_load_from_data(&elf, 1, "r05_failed_v_2222222222222222", "abi", &r2) == 0);
    g_unload_rc.store(-507099);
    CHECK(mindie_elf_unload(r2.module_generation) == -507099);
    CHECK(mindie_elf_get_unload_status(r2.module_generation, &st) == 0);
    CHECK(st.state == MINDIE_UNLOAD_FAILED && st.unload_rc == -507099);
    CHECK(st.monotonic_ns == -1 && st.realtime_ns == -1);
    CHECK(mindie_elf_get_physical_unload_ns(r2.module_generation) == -1);
    CHECK(mindie_elf_get_physical_unload_realtime_ns(r2.module_generation) == -1);

    // 3. Deferred drain unload failure -> state == FAILED, rc preserved, timestamps remain -1!
    MindieElfLoadReceipt r3{};
    CHECK(mindie_elf_load_from_data(&elf, 1, "r05_drain_fail_v_3333333333333333", "abi", &r3) == 0);
    void* stream = reinterpret_cast<void*>(0x5000);
    uint64_t args = 1;
    int32_t pin = -1;
    CHECK(mindie_elf_launch_checked_ex(r3.func_handle, r3.module_generation, 1, &args, sizeof(args), stream, &pin) == 0);
    CHECK(pin == MINDIE_GRAPH_PIN_PINNED);
    g_unload_rc.store(-507088);
    CHECK(mindie_elf_unload(r3.module_generation) == 0);  // Graph still holds ref
    g_saved_cb(g_saved_user);
    uint32_t drained = 0;
    CHECK(mindie_elf_drain_reclaim_queue(&drained) == -507088);
    CHECK(drained == 1);
    CHECK(mindie_elf_get_unload_status(r3.module_generation, &st) == 0);
    CHECK(st.state == MINDIE_UNLOAD_FAILED && st.unload_rc == -507088);
    CHECK(mindie_elf_get_physical_unload_ns(r3.module_generation) == -1);
    CHECK(mindie_elf_get_physical_unload_realtime_ns(r3.module_generation) == -1);

    // 4. Missing unload_fn (nullptr) -> FAILED with MINDIE_ELF_ERR_RUNTIME_UNAVAILABLE, timestamps == -1!
    MindieElfLoadReceipt r4{};
    g_unload_rc.store(0);
    CHECK(mindie_elf_load_from_data(&elf, 1, "r05_nounload_v_4444444444444444", "abi", &r4) == 0);
    hooks.unload = nullptr;
    mindie_elf_install_test_runtime(&hooks);
    CHECK(mindie_elf_unload(r4.module_generation) == MINDIE_ELF_ERR_RUNTIME_UNAVAILABLE);
    CHECK(mindie_elf_get_unload_status(r4.module_generation, &st) == 0);
    CHECK(st.state == MINDIE_UNLOAD_FAILED && st.unload_rc == MINDIE_ELF_ERR_RUNTIME_UNAVAILABLE);
    CHECK(mindie_elf_get_physical_unload_ns(r4.module_generation) == -1);
    CHECK(mindie_elf_get_physical_unload_realtime_ns(r4.module_generation) == -1);

    mindie_elf_reset_test_state();
    std::printf("OK_R05_UNLOAD_STATUS_HONESTY\n");
    return 0;
}
'''
    out = _compile_and_run_cpp_harness(tmp_path, "test_r05_unload_status", code)
    assert "OK_R05_UNLOAD_STATUS_HONESTY" in out
