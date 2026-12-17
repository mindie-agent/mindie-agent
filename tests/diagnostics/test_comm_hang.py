# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Log classification and recovery invariants for distributed communication hangs."""

from __future__ import annotations

import pytest
from mindie_agent.diagnostics import CommHangDiagnosis, CommHangFinding, classify_comm_hang


@pytest.mark.parametrize(
    ("text", "cause"),
    [
        ("[DEEPEP_UDMA_TIMEOUT] rank=1 cycles=100000", "device_cycle_timeout"),
        ("device cycle-counter COMM_TIMEOUT trap", "device_cycle_timeout"),
        ("GetSystemCycle watchdog timed out in communication", "device_cycle_timeout"),
        ("host count-poll timed out", "host_count_poll_timeout"),
        ("[HOST_COUNT_POLL_TIMEOUT] count=42", "host_count_poll_timeout"),
        ("polling for counts: timeout", "host_count_poll_timeout"),
        ("UDMA SQ credits exhausted", "sq_credit_starvation"),
        ("cq_credit_starvation on peer 5", "cq_credit_starvation"),
        ("CQ: no available credits", "cq_credit_starvation"),
        ("SHMEM peer-mapping mismatch for rank 4", "peer_mapping_mismatch"),
        ("HCOMM peer map failed", "peer_mapping_mismatch"),
        ("[HCOMM] address span mismatch 0x100..0x140", "address_span_mismatch"),
        ("SHMEM peer addr_span out of range", "address_span_mismatch"),
        ("[BOOT_ID_MISMATCH] mesh_pcie", "boot_id_mismatch"),
    ],
)
def test_categories_and_private_evidence(text: str, cause: str) -> None:
    result = classify_comm_hang("", "start\n" + text + "\n" + text)
    assert isinstance(result, CommHangDiagnosis)
    assert result.cause == cause
    assert result.findings == (CommHangFinding(result.cause, "device", 2),)
    assert text not in repr(result)
    assert result.peer_health == "unknown" and not result.collective_allowed


def test_auto_recovery_requires_positive_health_and_a_symptom() -> None:
    text = "CQ credit exhausted\nDevice comm trap: timeout after 1000 cycles"
    unknown = classify_comm_hang(text)
    assert unknown.recovery == "inspect" and not unknown.collective_allowed
    healthy = classify_comm_hang(text, peer_health="all_healthy")
    assert healthy.recovery == "reinitialize" and healthy.collective_allowed
    assert not healthy.full_job_restart
    assert healthy.cause == "cq_credit_starvation"
    assert {f.cause for f in healthy.findings} == {"cq_credit_starvation", "device_cycle_timeout"}
    assert classify_comm_hang("file read timeout", peer_health="all_healthy").recovery == "inspect"


def test_interruptible_host_poll_can_be_cancelled_before_health_is_known() -> None:
    text = "Host count poll timeout reached"
    assert classify_comm_hang(text).recovery == "inspect"
    for health in ("unknown", "all_healthy"):
        result = classify_comm_hang(text, peer_health=health, host_wait_interruptible=True)
        assert result.recovery == "abort_host_wait"
        assert not result.collective_allowed and not result.full_job_restart


@pytest.mark.parametrize(
    "death",
    [
        "lost peer rank=2",
        "dead peer",
        "peer 3 died",
        "rank 42 was killed: peer disconnected",
        "peer rank 7 unreachable",
        "Connection reset by peer",
    ],
)
def test_dead_rank_dominates_stale_healthy_and_interruptible_poll(death: str) -> None:
    result = classify_comm_hang(
        "Host count-poll timeout\nSQ/CQ credit starvation",
        "Device comm trap: timeout after 150 cycles\n" + death,
        peer_health="all_healthy",
        host_wait_interruptible=True,
    )
    assert result.peer_health == result.cause == "dead_peer"
    assert result.recovery == "abort_local" and result.full_job_restart
    assert not result.collective_allowed
    assert all(
        term not in result.guidance.casefold() for term in ("barrier", "reinitialize", "collective")
    )
    assert {f.cause for f in result.findings} == {
        "dead_peer",
        "device_cycle_timeout",
        "host_count_poll_timeout",
        "sq_credit_starvation",
        "cq_credit_starvation",
    }


def test_external_health_and_persistent_mapping_failures_do_not_retry_collectively() -> None:
    dead = classify_comm_hang("", peer_health="dead_peer")
    assert dead.recovery == "abort_local" and dead.full_job_restart and not dead.findings
    result = classify_comm_hang(
        "boot_id mismatch between peers\nhost count poll timeout",
        "SHMEM peer mapping mismatch",
        peer_health="all_healthy",
        host_wait_interruptible=True,
    )
    assert result.cause == "boot_id_mismatch"
    assert result.recovery == "abort_local" and result.full_job_restart
    assert not result.collective_allowed


def test_unrelated_lines_never_combine_into_synthetic_timeouts() -> None:
    result = classify_comm_hang(
        "host count poll completed\nRPC timeout\nSQ credit=22\nboot_id valid",
        "timeout\nGetSystemCycle()\nSHMEM peer mapping established",
    )
    assert result.cause == "unknown" and result.recovery == "inspect"
    assert not result.findings and not result.full_job_restart


@pytest.mark.parametrize(
    "message",
    [
        "rank 3 was killed",
        "rank=2 exited with code 137",
        "peer 2 has been killed",
        "connection closed by peer",
        "peer rank 3 went down",
        "peer_dead=false, peer 7 crashed",
        "peer rank 0 process is dead",
        "rank=2 exitcode=-9",
        "peer death detected",
        "rank 1 exited with non-zero exit code",
        "peer process terminated",
        "rank 5 SIGSEGV",
    ],
)
def test_peer_loss_evidence_supersedes_healthy_control_plane(message: str) -> None:
    diagnosis = classify_comm_hang("CQ credits exhausted", message, peer_health="all_healthy")
    assert diagnosis.cause == "dead_peer"
    assert diagnosis.recovery == "abort_local" and diagnosis.full_job_restart
    assert not diagnosis.collective_allowed


def test_negative_liveness_telemetry_does_not_trigger_a_restart() -> None:
    diagnosis = classify_comm_hang(
        "peer_dead=false dead_peer=0\nrank 5 exited with code 0\nrank 1 exitcode=0\n"
        "HCOMM peer_mapping_mismatch=0 boot_id_mismatch=false\n"
        "comm_timeout=0 host_count_poll_timeout=false sq_credit_starvation=0",
        peer_health="all_healthy",
    )
    assert diagnosis.cause == "unknown" and not diagnosis.full_job_restart
    assert diagnosis.recovery == "inspect" and not diagnosis.collective_allowed
