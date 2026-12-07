# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Replay the standby_glmflash eager worker clocks through the capture controller."""

import json
import os
import sys
import time
from concurrent.futures import Future
from pathlib import Path
from threading import Event, Thread

import pytest
from mindie_agent.profiler.capture import cann_abi, native_capture
from mindie_agent.profiler.capture.native_capture_shm import (
    GEAR_FAST_MSPTI,
    PHASE_ARMED,
    PHASE_STANDBY,
    PHASE_START_NOW,
    PHASE_STOP_NOW,
    WORKER_CAPTURING,
    WORKER_DONE,
    WORKER_GATE_READY,
    WORKER_WARMUP,
    CaptureShmSession,
    resolve_shm_backing_path,
)
from test_cann9_native_capture import _cpu_capture_lease, _create_cpu_cann_tree

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Native CANN capture requires Linux")

DRIVER_SLOT = 1
STEP_NS = 60_000_000
STEADY_STEPS = 5
CAPTURE_STEPS = 10
WARMUP_TOTALS = (375, 580, 391, 404, 418, 432, 454, 471)
FROZEN_LAST_STEP_NS = 26_500_000_000


def _run_standby_trace(tmp_path, monkeypatch, *, jitter_clocks=(), invalid_peer=None):
    session_id = "standby_glmflash"
    shm_path = resolve_shm_backing_path(session_id, shm_dir=tmp_path)
    phases = []
    cann_root = _create_cpu_cann_tree(tmp_path)
    lease = _cpu_capture_lease(tmp_path, monkeypatch, workers=len(WARMUP_TOTALS))
    cache_root = tmp_path / "shim-cache"
    cann_abi.ensure_capture_shim_binary(cann_abi.discover_cann9(cann_root), cache_root=cache_root)
    stop = Event()
    finished = Future()

    def finish_worker(session, slot_index, worker, steps, now_ns):
        out_dir = Path(session.view.header.output_dir.decode())
        artifact = out_dir / f"worker_{slot_index}.json"
        artifact.write_text(json.dumps({
            "interval_count": 1,
            "device_busy_union_ns": 900,
            "observed_event_span_ns": 900,
            "exposed_comm_ns": 0,
            "device_uncovered_ns": 0,
            "operators": [{"name": "MatMul", "count": 1, "total_ns": 900}],
        }), encoding="utf-8")
        worker.artifact_path = str(artifact).encode()
        worker.captured_steps = steps
        worker.window_capture_sum_step_ns = steps * STEP_NS
        worker.window_capture_sum_sq_us = steps * (STEP_NS // 1_000) ** 2
        worker.capture_end_mono_ns = now_ns
        worker.summary_written = 1
        if slot_index == 0 and invalid_peer is not None:
            if invalid_peer == "artifact_path":
                artifact.write_text("invalid JSON", encoding="utf-8")
            elif invalid_peer == "summary_written":
                worker.summary_written = 0
            elif invalid_peer == "last_error_code":
                worker.last_error_code = 1
            elif invalid_peer == "graph_captures_in_window":
                worker.graph_captures_in_window = 1
            elif invalid_peer == "allocs_in_window":
                worker.allocs_in_window = 1
            elif invalid_peer == "mspti_records_dropped":
                worker.mspti_records_dropped = 1
            elif invalid_peer == "total_steps":
                worker.total_steps += 1
        worker.worker_state = WORKER_DONE

    def replay_worker_clocks():
        with CaptureShmSession(shm_path, create=False, unlink_on_close=False) as session:
            previous = PHASE_STANDBY
            capture_start_ns = None
            while not stop.is_set():
                now_ns = time.monotonic_ns()
                phase = session.view.header.desired_phase
                if phase != previous and phase != PHASE_ARMED:
                    workers = session.snapshot_workers(generation=session.view.header.generation)
                    elapsed_ns = now_ns - session.view.header.controller_arm_mono_ns
                    phases.append((phase, elapsed_ns, workers))
                previous = phase
                if phase in (PHASE_ARMED, PHASE_START_NOW, PHASE_STOP_NOW):
                    advance_workers(session, phase, now_ns, capture_start_ns)
                    if phase == PHASE_START_NOW and capture_start_ns is None:
                        capture_start_ns = now_ns
                stop.wait(0.002)
            phase = session.view.header.desired_phase
            if phase != previous:
                workers = session.snapshot_workers(generation=session.view.header.generation)
                elapsed_ns = time.monotonic_ns() - session.view.header.controller_arm_mono_ns
                phases.append((phase, elapsed_ns, workers))

    def advance_workers(session, phase, now_ns, capture_start_ns):
        driver = session.view.slots[DRIVER_SLOT]
        if phase == PHASE_ARMED:
            step = (now_ns - session.view.header.controller_arm_mono_ns) // STEP_NS
            driver.total_steps = WARMUP_TOTALS[DRIVER_SLOT] + step
            driver.last_step_ns = FROZEN_LAST_STEP_NS + step * STEP_NS
            peer = session.view.slots[0]
            if "total_steps" in jitter_clocks:
                peer.total_steps = WARMUP_TOTALS[0] + step
            if "last_step_ns" in jitter_clocks:
                peer.last_step_ns = FROZEN_LAST_STEP_NS + step * STEP_NS
        elif phase == PHASE_START_NOW:
            if capture_start_ns is None:
                capture_start_ns = now_ns
                for worker in session.view.slots[:len(WARMUP_TOTALS)]:
                    worker.worker_state = WORKER_CAPTURING
                    worker.capture_start_step = worker.total_steps
                    worker.capture_start_mono_ns = now_ns
                    worker.last_step_ns = now_ns
            steps = min(CAPTURE_STEPS, (now_ns - capture_start_ns) // STEP_NS)
            driver.total_steps = driver.capture_start_step + steps
            driver.last_step_ns = capture_start_ns + steps * STEP_NS
            if steps == CAPTURE_STEPS and driver.worker_state == WORKER_CAPTURING:
                finish_worker(session, DRIVER_SLOT, driver, steps, now_ns)
        elif capture_start_ns is not None:
            for slot_index, worker in enumerate(session.view.slots[:len(WARMUP_TOTALS)]):
                if slot_index != DRIVER_SLOT and worker.worker_state == WORKER_CAPTURING:
                    finish_worker(session, slot_index, worker, 0, now_ns)

    def run_worker():
        try:
            replay_worker_clocks()
        except Exception as exc:
            finished.set_exception(exc)
        else:
            finished.set_result(None)

    with CaptureShmSession(shm_path, create=True, unlink_on_close=True) as standby:
        standby.view.header.gear = GEAR_FAST_MSPTI
        standby.view.header.active_worker_slots = len(WARMUP_TOTALS)
        for slot_index, total_steps in enumerate(WARMUP_TOTALS):
            worker = standby.view.slots[slot_index]
            is_driver = slot_index == DRIVER_SLOT
            worker.claimed = 2
            worker.pid = os.getpid()
            worker.acked_generation = 1
            worker.logical_device_id = worker.physical_device_id = (1, 0, 2, 3, 4, 5, 6, 7)[slot_index]
            worker.worker_state = WORKER_GATE_READY if is_driver else WORKER_WARMUP
            worker.total_steps = total_steps
            worker.last_step_ns = FROZEN_LAST_STEP_NS
            worker.last_step_duration_ns = STEP_NS if is_driver else FROZEN_LAST_STEP_NS
            worker.window_mean_ns = STEP_NS if is_driver else 0
            worker.window_cv_ppm = 19_823 if is_driver else 1_813_163
        del worker

        thread = Thread(target=run_worker, daemon=True)
        thread.start()
        try:
            report = native_capture.capture_profile(
                attach_session_id=session_id, shm_dir=tmp_path, output_dir=tmp_path,
                cann_root=cann_root, lease_overlay=lease, cache_root=cache_root,
                expected_workers=8, min_warmup_steps=5, steady_window_steps=STEADY_STEPS,
                target_capture_steps=CAPTURE_STEPS, max_cv_pct=15.0, warmup_timeout_s=0.65,
                capture_timeout_s=0.9, cleanup_grace_s=0.2, outer_timeout_s=3.0,
            )
        finally:
            stop.set()
            thread.join(timeout=2.0)
            finished.result(timeout=0)
    return report, phases


def test_driver_steps_arm_seven_sync_silent_peers_and_stop_the_window(tmp_path, monkeypatch):
    report, phases = _run_standby_trace(tmp_path, monkeypatch)

    assert [phase for phase, _, _ in phases] == [PHASE_START_NOW, PHASE_STOP_NOW, PHASE_STANDBY], report["notes"]
    _, arm_ns, armed = phases[0]
    assert STEADY_STEPS * STEP_NS <= arm_ns < (STEADY_STEPS + 1) * STEP_NS
    assert armed[DRIVER_SLOT]["total_steps"] == 585
    assert [worker["worker_state_code"] for worker in armed] == [
        WORKER_WARMUP, WORKER_GATE_READY, *[WORKER_WARMUP] * 6,
    ]
    assert all(w["last_step_ns"] == FROZEN_LAST_STEP_NS for w in armed if w["slot_index"] != DRIVER_SLOT)
    at_stop = phases[1][2]
    assert at_stop[DRIVER_SLOT]["worker_state_code"] == WORKER_DONE
    assert at_stop[DRIVER_SLOT]["summary_written"]
    assert at_stop[DRIVER_SLOT]["captured_steps"] == CAPTURE_STEPS
    assert all(w["worker_state_code"] == WORKER_CAPTURING for w in at_stop if w["slot_index"] != DRIVER_SLOT)
    assert report["status"] == "completed"
    assert report["attach_stop_ack"] == "confirmed"
    assert report["transient_contaminated"] is False
    driver_audit = report["workers"][DRIVER_SLOT]["steady_audit"]
    assert driver_audit["steady_state_verified"] is True, (driver_audit, report["notes"])
    for worker in report["workers"]:
        if worker["slot_index"] != DRIVER_SLOT:
            assert worker["total_steps"] == WARMUP_TOTALS[worker["slot_index"]]
            assert worker["captured_steps"] == 0
            assert worker["steady_audit"]["steady_state_verified"] is True
            assert worker["steady_audit"]["complete_window"] is False
            assert worker["steady_audit"]["audit_flags"] == ["driver_synced_async_worker"]


@pytest.mark.parametrize("jitter_clocks", [
    ("total_steps", "last_step_ns"), ("last_step_ns",), ("total_steps",),
])
def test_jittering_peer_blocks_start_despite_driver_steady_steps(tmp_path, monkeypatch, jitter_clocks):
    report, phases = _run_standby_trace(tmp_path, monkeypatch, jitter_clocks=jitter_clocks)

    assert PHASE_START_NOW not in [phase for phase, _, _ in phases]
    assert report["status"] == "failed"
    assert report["failure_class"] == "timeout"
    assert report["workers"][DRIVER_SLOT]["total_steps"] >= 585
    assert any(note.startswith("warmup_timeout_exceeded") for note in report["notes"])


@pytest.mark.parametrize("invalid_peer", [
    "summary_written", "artifact_path", "last_error_code", "graph_captures_in_window",
    "allocs_in_window", "mspti_records_dropped", "total_steps",
])
def test_async_peer_requires_its_own_clean_capture_artifact(tmp_path, monkeypatch, invalid_peer):
    report, phases = _run_standby_trace(tmp_path, monkeypatch, invalid_peer=invalid_peer)

    assert [phase for phase, _, _ in phases][:2] == [PHASE_START_NOW, PHASE_STOP_NOW]
    assert report["status"] == "failed"
    driver_audit = report["workers"][DRIVER_SLOT]["steady_audit"]
    assert driver_audit["steady_state_verified"] is True, (driver_audit, report["notes"])
    peer = report["workers"][0]
    assert peer["captured_steps"] == 0
    assert peer["steady_audit"]["steady_state_verified"] is False
    assert "driver_synced_async_worker" not in peer["steady_audit"]["audit_flags"]
