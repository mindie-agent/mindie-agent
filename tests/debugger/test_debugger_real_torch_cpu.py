# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Verify debugger tensor and module behavior with real CPU PyTorch.

[Invariants] Tiny deterministic inputs exercise native operators without accelerators.
[Timeouts & Locks] No blocking I/O or explicit locks.
[Side-Effect Policy] In-memory only. Restore scoped modes and remove installed hooks.
"""

from __future__ import annotations

import hashlib
import struct
from copy import deepcopy
from typing import Any

import pytest
from mindie_agent.debugger.aclgraph import ACLGraphCaptureGuard, ACLGraphDumper
from mindie_agent.debugger.fp32_reference import run_fp32_reference
from mindie_agent.debugger.lockstep import FakeQuantContract, LockstepDiffer, run_with_fake_quant
from mindie_agent.debugger.watch_ring import WatchRingBuffer
from mindie_agent.debugger.watchpoint import compute_dual_channel_checksum
from tests.debugger import import_cpu_torch

pytestmark = pytest.mark.tier0


def test_watch_ring_masks_padding_and_keeps_first_bounded_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = import_cpu_torch(monkeypatch)
    ring = WatchRingBuffer(capacity=2, max_snapshot_numel=2, torch_mod=torch)
    inputs = torch.tensor([-3.0, 4.0, float("nan"), float("inf")], dtype=torch.float16, device="cpu")
    mask = torch.tensor([True, True, False, True], device="cpu")
    pre = torch.tensor([-2.0, 3.0, 6.0, 9.0], dtype=torch.float16, device="cpu")

    assert ring.watch(inputs, name="masked", step=10, valid_mask=mask, valid_length=3) == 0
    clean = ring.readout()
    (record,) = clean.records
    assert not clean.latch_triggered
    assert (record.dtype, record.numel, record.nan_count, record.inf_count) == ("torch.float16", 4, 0, 0)
    assert (record.min_val, record.max_val, record.abs_max, record.argmax) == (-3.0, 4.0, 4.0, 1)
    assert (record.l2_norm, record.l2_reduction) == (5.0, "linalg.vector_norm")

    assert ring.watch(inputs, name="first_bad", step=11, pre_tensor=pre) == 1
    inputs.fill_(float("inf"))
    pre.zero_()
    assert ring.watch(inputs, name="later_bad", step=12, pre_tensor=pre) == 0

    snapshot = ring.readout()
    assert [(item.step, item.name, item.nan_count, item.inf_count) for item in snapshot.records] == [
        (11, "first_bad", 1, 1),
        (12, "later_bad", 0, 4),
    ]
    assert snapshot.total_writes == 3
    assert snapshot.latch_triggered and snapshot.snapshot_complete
    assert (snapshot.latched_step, snapshot.latched_name) == (11, "first_bad")
    assert snapshot.latched_pre_values == (-2.0, 3.0)
    assert snapshot.latched_post_values == (-3.0, 4.0)


@pytest.mark.parametrize("chunk_bytes", [1, 3])
def test_dual_channel_checksum_across_storage_runs(
    monkeypatch: pytest.MonkeyPatch, chunk_bytes: int
) -> None:
    torch = import_cpu_torch(monkeypatch)
    storage = torch.tensor([99, 4, 8, 77, 15, 16, 55], dtype=torch.uint8, device="cpu")
    runs = ((1, 3), (4, 6))
    expected_lanes = (139, 63099)
    signature = compute_dual_channel_checksum(storage, runs, chunk_bytes=chunk_bytes, torch_mod=torch)

    assert signature.total_bytes == 4
    assert signature.device_tensor.dtype == torch.int64
    assert signature.device_tensor.device.type == "cpu"
    assert signature.as_ints() == expected_lanes
    assert signature.hex_digest() == hashlib.sha256(struct.pack("<qq", *expected_lanes)).hexdigest()

    storage[3] = 0
    assert compute_dual_channel_checksum(storage, runs, torch_mod=torch).as_ints() == expected_lanes
    storage[4] = 14
    assert compute_dual_channel_checksum(storage, runs, torch_mod=torch).as_ints() == (136, 62834)
    assert compute_dual_channel_checksum(storage[1:3], torch_mod=torch).as_ints() == (23, 11270)


@pytest.mark.parametrize("heal", [False, True])
def test_lockstep_localizes_functional_call_drift_and_restores_parameter(
    monkeypatch: pytest.MonkeyPatch, heal: bool
) -> None:
    torch = import_cpu_torch(monkeypatch)
    projection = torch.nn.Linear(2, 1, bias=False, device="cpu")
    weight_values = torch.tensor([[0.375, 1.5]], device="cpu")
    with torch.no_grad():
        projection.weight.copy_(weight_values)
    reference = torch.nn.Sequential(projection, torch.nn.ReLU())
    target = deepcopy(reference)
    live_weight = target[0].weight
    inputs = torch.tensor([[2.0, 1.0]], device="cpu")
    contract = FakeQuantContract(module_path="0", weight_bits=4, quant_scheme="per_tensor", scale=0.5)
    target_outputs: list[Any] = []

    def run_quantized(model: Any) -> None:
        result = run_with_fake_quant(model[0], (inputs,), contract=contract, torch_mod=torch)
        assert result.status == "ok" and result.used_functional_call
        target_outputs.append(model[1](result.output))

    with torch.no_grad():
        report = LockstepDiffer(heal=heal, bisect_mode="leaf", atol=0, rtol=0, torch_mod=torch).compare(
            reference, target, lambda model: model(inputs), tgt_run_fn=run_quantized
        )

    assert report.status == "diverged"
    assert report.first_divergent_path == "0"
    projection_diff, activation_diff = report.module_diffs
    assert (projection_diff.canonical_path, projection_diff.invocation_ordinal) == ("0", 0)
    assert (projection_diff.numeric_issue, projection_diff.max_abs_err) == ("value_diverged", 0.25)
    assert projection_diff.healed is heal
    assert activation_diff.canonical_path == "1"
    assert activation_diff.status == ("ok" if heal else "diverged")
    (output,) = target_outputs
    assert output.tolist() == [[2.25 if heal else 2.5]]
    assert target[0].weight is live_weight
    torch.testing.assert_close(live_weight, weight_values, atol=0, rtol=0)
    with torch.no_grad():
        assert target(inputs).tolist() == [[2.25]]


def test_fp32_reference_prevents_half_rounding_and_restores_casts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = import_cpu_torch(monkeypatch)
    inputs = torch.tensor([2048.0], dtype=torch.float16, device="cpu")
    observed: list[tuple[Any, list[float]]] = []

    def add_and_cast(values: Any) -> Any:
        result = (values + 1.0).half()
        observed.append((result.dtype, result.tolist()))
        return result

    report = run_fp32_reference(add_and_cast, (inputs,), atol=0, rtol=0, torch_mod=torch)

    assert (report.status, report.numeric_issue, report.max_abs_err) == ("diverged", "value_diverged", 1.0)
    assert observed == [(torch.float16, [2048.0]), (torch.float32, [2049.0])]
    assert report.estimated_extra_fp32_bytes == 4
    assert inputs.tolist() == [2048.0]
    assert inputs.float().half().dtype == torch.float16


@pytest.mark.parametrize("strict", [False, True])
def test_aclgraph_guard_intercepts_tensor_item_and_unwinds(
    monkeypatch: pytest.MonkeyPatch, strict: bool
) -> None:
    torch = import_cpu_torch(monkeypatch)
    value = torch.tensor(3.0, device="cpu")
    guard = ACLGraphCaptureGuard(strict=strict, torch_mod=torch)
    observed: list[float] = []

    def scalar_read() -> float:
        scalar = value.add(2).item()
        observed.append(scalar)
        return scalar

    result, report = guard.run_callable(scalar_read)

    assert report.status == "capture_hazard"
    assert report.violation_count == 1
    (violation,) = report.violations
    assert violation.kind == "item"
    assert "scalar_read" in (violation.call_site or "")
    assert result == (None if strict else 5.0)
    assert observed == ([] if strict else [5.0])
    assert scalar_read() == 5.0
    assert guard.report().violation_count == 1


def test_aclgraph_dumper_rotates_static_slots_and_compares_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = import_cpu_torch(monkeypatch)
    model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.ReLU())
    dumper = ACLGraphDumper(
        include=("1",), max_steps=2, max_snapshot_numel=2, max_hbm_bytes=24, torch_mod=torch
    )
    try:
        assert dumper.attach(model) == ("1",)
        assert dumper.allocated_hbm_bytes == 24
        slots = dumper.get_slot_buffer("1")
        model(torch.tensor([-3.0, 4.0, 99.0], dtype=torch.float16, device="cpu"))
        dumper.advance_step()
        model(torch.tensor([5.0], dtype=torch.float16, device="cpu"))
        torch.testing.assert_close(slots, torch.tensor([[0.0, 4.0], [5.0, 0.0]], device="cpu"))

        dumper.advance_step()
        model(torch.tensor([7.0, 8.0], dtype=torch.float16, device="cpu"))
        assert dumper.index_copy_writes == 3
        assert dumper.get_slot_buffer("1") is slots
        eager = torch.tensor([[7.0, 8.0], [5.0, 0.0]], device="cpu")
        torch.testing.assert_close(slots, eager)
        assert dumper.compare_with_eager({"1": eager}, atol=0, rtol=0).status == "ok"

        eager[1, 0] = 9.0
        report = dumper.compare_with_eager({"1": eager}, atol=0, rtol=0)
        assert (report.status, report.first_divergent_layer) == ("diverged", "1")
        (diff,) = report.layer_diffs
        assert (diff.module_path, diff.mismatch_count, diff.max_abs_err) == ("1", 1, 4.0)
    finally:
        dumper.close()

    model(torch.tensor([10.0], device="cpu"))
    assert dumper.index_copy_writes == 3
