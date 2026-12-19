# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Host C++17 compiled veto tests for clean-room mindie_agent/kernel/native/a5_comm_fusion.hpp."""

from __future__ import annotations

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


def _compile_and_run(tmp_path: Path, name: str, body: str) -> str:
    cc = _require_cxx()
    native_dir = native_source_dir()
    src = tmp_path / f"{name}.cpp"
    exe = tmp_path / name
    src.write_text(body, encoding="utf-8", newline="\n")
    comp = run_owned(
        ProcessSpec(
            (
                cc,
                "-O2",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(native_dir),
                str(src),
                "-o",
                str(exe),
            ),
            Deadline.from_timeout(30.0),
            cwd=tmp_path,
        )
    )
    assert comp.exit_code == 0, comp.stderr.decode("utf-8", errors="replace")
    run_res = run_owned(ProcessSpec((str(exe),), Deadline.from_timeout(20.0), cwd=tmp_path))
    stdout = run_res.stdout.decode("utf-8", errors="replace")
    stderr = run_res.stderr.decode("utf-8", errors="replace")
    assert run_res.exit_code == 0, f"{name} failed rc={run_res.exit_code}\nstdout={stdout}\nstderr={stderr}"
    return stdout


@pytest.mark.tier0
def test_cpp_a5_comm_fusion_header_invariants_and_fsm_lifecycle(tmp_path: Path) -> None:
    """Compile and verify a5_comm_fusion.hpp DeepEP math, transpose check, slot FSM, stale ACK, & reserved control."""
    header_path = native_source_dir() / "a5_comm_fusion.hpp"
    header_text = header_path.read_text(encoding="utf-8")
    assert "Mulan PSL v2" in header_text
    for forbidden in ("acl.h", "acl_rt.h", "hccl.h", "kernel_operator.h"):
        assert forbidden not in header_text

    harness = r"""
#include <cassert>
#include <cstdio>
#include "a5_comm_fusion.hpp"

using namespace mindie_kernel::comm_fusion;

int main() {
    // 1. DeepEP witness record sizes at H=7168, k=6.
    static_assert(deepep_cold_dispatch_record_bytes(7168, 1, 6, 112) == 7488ULL);
    static_assert(deepep_cold_dispatch_record_bytes(7168, 2, 6, 0) == 14432ULL);
    static_assert(deepep_cached_dispatch_record_bytes(7168, 1, 6, 112) == 7424ULL);
    static_assert(deepep_cached_dispatch_record_bytes(7168, 2, 6, 0) == 14368ULL);
    static_assert(deepep_combine_record_bytes(7168, 6) == 14368ULL);
    static_assert(deepep_sqe_count(0) == 0U && deepep_sqe_count(1) == 1U && deepep_sqe_count(7) == 2U);

    // 2. Pre-launch mutual transpose validation (accepts valid asymmetric; rejects mismatch & diagonal).
    const uint32_t send_asym[4] = {0, 5, 0, 0};
    const uint32_t recv_asym[4] = {0, 0, 5, 0};
    assert(validate_transpose_counts(2, send_asym, recv_asym));

    const uint32_t recv_bad[4] = {0, 0, 4, 0};
    assert(!validate_transpose_counts(2, send_asym, recv_bad));

    const uint32_t send_diag[4] = {1, 5, 0, 0};
    assert(!validate_transpose_counts(2, send_diag, recv_asym));

    // 2b. Invalid init() arguments fail closed and leave channel uninitialized.
    PeerChannelFsm<2U, 2U> uninit_ch{};
    const MessageKey k_uninit{11ULL, 0U, 1U, static_cast<uint32_t>(TransferDirection::kUnidirectional), 0U, 0ULL};
    assert(!uninit_ch.init(0ULL, 0U, 1U, TransferDirection::kUnidirectional, 4096U, 1ULL));
    assert(!uninit_ch.init(11ULL, 1U, 1U, TransferDirection::kUnidirectional, 4096U, 1ULL));
    assert(!uninit_ch.init(11ULL, 0U, 1U, TransferDirection::kUnidirectional, 0U, 1ULL));
    assert(!uninit_ch.initialized && !uninit_ch.drained_clean());
    assert(uninit_ch.acquire_credit(k_uninit, 64U) == ProtocolStatus::kErrNotInitialized);

    // 3. Slot/credit FSM with Depth=2, ControlDepth=2 over 5 packets (wrap-around + saturation).
    PeerChannelFsm<2U, 2U> ch{};
    assert(ch.init(11ULL, 0U, 1U, TransferDirection::kUnidirectional, 4096U, 5ULL));
    assert(ch.invariant_holds());
    assert(ch.counts().free == 2U);

    const MessageKey k0{11ULL, 0U, 1U, static_cast<uint32_t>(TransferDirection::kUnidirectional), 0U, 0ULL};
    const MessageKey k1{11ULL, 0U, 1U, static_cast<uint32_t>(TransferDirection::kUnidirectional), 0U, 1ULL};
    const MessageKey k2{11ULL, 0U, 1U, static_cast<uint32_t>(TransferDirection::kUnidirectional), 0U, 2ULL};

    assert(ch.acquire_credit(k0, 1024U) == ProtocolStatus::kOk && ch.invariant_holds());
    assert(ch.post_send(k0) == ProtocolStatus::kOk && ch.invariant_holds());
    assert(ch.mark_source_reusable(k0) == ProtocolStatus::kOk && ch.invariant_holds());
    assert(ch.deliver_arrival(k0) == ProtocolStatus::kOk && ch.invariant_holds());
    assert(ch.begin_consume(k0) == ProtocolStatus::kOk && ch.invariant_holds());

    assert(ch.acquire_credit(k1, 1024U) == ProtocolStatus::kOk && ch.invariant_holds());
    assert(ch.post_send(k1) == ProtocolStatus::kOk && ch.invariant_holds());
    assert(ch.available_credits == 0U);
    assert(ch.counts().free == 0U && ch.counts().in_flight == 1U && ch.counts().consuming == 1U);

    // Full saturation blocks new data credit.
    assert(ch.acquire_credit(k2, 1024U) == ProtocolStatus::kErrNoCredit);

    // Cross-epoch arrival and ACK rejected fail-closed.
    const MessageKey wrong_epoch{10ULL, 0U, 1U, static_cast<uint32_t>(TransferDirection::kUnidirectional), 0U, 1ULL};
    assert(ch.deliver_arrival(wrong_epoch) == ProtocolStatus::kErrCrossEpoch);
    assert(ch.complete_and_return_credit(wrong_epoch) == ProtocolStatus::kErrCrossEpoch);

    // Premature ACK for in-flight k1 rejected as stale/invalid ACK.
    assert(ch.complete_and_return_credit(k1) == ProtocolStatus::kErrStaleAck);

    // Reserved control ring succeeds even with 0 free data slots, returning credit for k0 without dropping FIFO.
    assert(ch.complete_and_return_credit(k0) == ProtocolStatus::kOk && ch.invariant_holds());
    assert(ch.available_credits == 1U);
    assert(ch.pending_control_messages() == 1U);
    ControlMessage popped{};
    assert(ch.pop_control(&popped) &&
           popped.op == static_cast<uint32_t>(ControlOp::kCreditReturn) &&
           popped.sequence == 0ULL);
    assert(ch.pending_control_messages() == 0U);

    // Duplicate stale ACK for retired k0 rejected!
    assert(ch.complete_and_return_credit(k0) == ProtocolStatus::kErrStaleAck);

    // Drain remaining packets 1..4 cleanly.
    assert(ch.deliver_arrival(k1) == ProtocolStatus::kOk);
    assert(ch.begin_consume(k1) == ProtocolStatus::kOk);
    assert(ch.complete_and_return_credit(k1) == ProtocolStatus::kOk);
    assert(ch.drain_control() == 1U);

    for (uint64_t seq = 2ULL; seq < 5ULL; ++seq) {
        const MessageKey k{11ULL, 0U, 1U, static_cast<uint32_t>(TransferDirection::kUnidirectional), 0U, seq};
        assert(ch.acquire_credit(k, 2048U) == ProtocolStatus::kOk && ch.invariant_holds());
        assert(ch.post_send(k) == ProtocolStatus::kOk && ch.invariant_holds());
        assert(ch.deliver_arrival(k) == ProtocolStatus::kOk && ch.invariant_holds());
        assert(ch.begin_consume(k) == ProtocolStatus::kOk && ch.invariant_holds());
        assert(ch.complete_and_return_credit(k) == ProtocolStatus::kOk && ch.invariant_holds());
        if (seq < 4ULL) {
            assert(ch.drain_control() == 1U);
        }
    }
    // Undrained final CREDIT_RETURN keeps drained_clean() false until explicitly drained!
    assert(ch.pending_control_messages() == 1U && !ch.drained_clean());
    assert(ch.drain_control() == 1U);
    assert(ch.drained_clean() && ch.memory_safe_to_deregister());
    assert(ch.rejected_cross_epoch == 2U && ch.rejected_stale_acks == 2U);

    // 4. Empty-peer completion protocol (0 packets).
    PeerChannelFsm<2U, 2U> empty_ch{};
    assert(empty_ch.init(11ULL, 1U, 0U, TransferDirection::kUnidirectional, 4096U, 0ULL));
    assert(!empty_ch.drained_clean());
    assert(empty_ch.complete_empty_peer(10ULL) == ProtocolStatus::kErrCrossEpoch);
    assert(empty_ch.complete_empty_peer(11ULL) == ProtocolStatus::kOk);
    assert(empty_ch.complete_empty_peer(11ULL) == ProtocolStatus::kErrStaleAck);
    assert(!empty_ch.drained_clean() && empty_ch.pending_control_messages() == 1U);
    assert(empty_ch.drain_control() == 1U);
    assert(empty_ch.drained_clean() && empty_ch.memory_safe_to_deregister());

    // 5. Control FIFO preservation under data saturation + guaranteed EPOCH_ABORT even when control ring is full.
    PeerChannelFsm<2U, 2U> abort_ch{};
    assert(abort_ch.init(12ULL, 0U, 1U, TransferDirection::kUnidirectional, 4096U, 4ULL));
    const MessageKey ka0{12ULL, 0U, 1U, static_cast<uint32_t>(TransferDirection::kUnidirectional), 0U, 0ULL};
    const MessageKey ka1{12ULL, 0U, 1U, static_cast<uint32_t>(TransferDirection::kUnidirectional), 0U, 1ULL};
    assert(abort_ch.acquire_credit(ka0, 512U) == ProtocolStatus::kOk);
    assert(abort_ch.post_send(ka0) == ProtocolStatus::kOk);
    assert(abort_ch.deliver_arrival(ka0) == ProtocolStatus::kOk);
    assert(abort_ch.begin_consume(ka0) == ProtocolStatus::kOk);
    assert(abort_ch.acquire_credit(ka1, 512U) == ProtocolStatus::kOk);
    assert(abort_ch.post_send(ka1) == ProtocolStatus::kOk);
    assert(abort_ch.available_credits == 0U);

    const ControlMessage pre_drain{
        12ULL,
        0U,
        1U,
        static_cast<uint32_t>(TransferDirection::kUnidirectional),
        static_cast<uint32_t>(ControlOp::kDrainAck),
        99ULL,
    };
    assert(abort_ch.enqueue_control(pre_drain) == ProtocolStatus::kOk);
    // Credit return preserves pre_drain at FIFO head and fills control ring (2/2).
    assert(abort_ch.complete_and_return_credit(ka0) == ProtocolStatus::kOk);
    assert(abort_ch.pending_control_messages() == 2U);
    // Ring is 100% full; abort_epoch MUST still record kEpochAbort in emergency slot!
    abort_ch.abort_epoch();
    assert(abort_ch.pending_control_messages() == 3U);
    assert(!abort_ch.memory_safe_to_deregister());
    assert(!abort_ch.drained_clean());

    ControlMessage m0{}, m1{}, m2{}, m3{};
    assert(abort_ch.pop_control(&m0) &&
           m0.op == static_cast<uint32_t>(ControlOp::kDrainAck) &&
           m0.sequence == 99ULL);
    assert(abort_ch.pop_control(&m1) &&
           m1.op == static_cast<uint32_t>(ControlOp::kCreditReturn) &&
           m1.sequence == 0ULL);
    assert(abort_ch.pop_control(&m2) &&
           m2.op == static_cast<uint32_t>(ControlOp::kEpochAbort));
    assert(!abort_ch.pop_control(&m3));
    assert(!abort_ch.memory_safe_to_deregister());

    std::printf("CPP_COMM_FUSION_OK\n");
    return 0;
}
"""
    out = _compile_and_run(tmp_path, "test_a5_comm_fusion", harness)
    assert out.strip() == "CPP_COMM_FUSION_OK"


@pytest.mark.tier0
def test_cpp_a5_comm_fusion_rejects_zero_control_channel_at_compile_time(tmp_path: Path) -> None:
    """Negative veto: instantiating PeerChannelFsm with ControlDepth==0 fails C++ static_assert."""
    cc = _require_cxx()
    native_dir = native_source_dir()
    bad_cpp = tmp_path / "bad_zero_control.cpp"
    bad_cpp.write_text(
        '#include "a5_comm_fusion.hpp"\n'
        "int main() { mindie_kernel::comm_fusion::PeerChannelFsm<2U, 0U> ch{}; return static_cast<int>(ch.epoch); }\n",
        encoding="utf-8",
        newline="\n",
    )
    comp = run_owned(
        ProcessSpec(
            (cc, "-std=c++17", "-fsyntax-only", "-I", str(native_dir), str(bad_cpp)),
            Deadline.from_timeout(20.0),
            cwd=tmp_path,
        )
    )
    assert comp.exit_code != 0
    err = comp.stderr.decode("utf-8", errors="replace")
    assert "ControlDepth must be >= 1" in err
