# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Retained structural inference controls for DSpark captures and window invariants.

[Role]
  Check the measured target and draft layers in a native DSpark capture.
[Invariants]
  Duration survives a timestamp shift. Layer counts remain stable under input
  reordering and stay scoped to one rank and device.
[Timeouts & Locks]
  Local fixture reads and in-memory inference only.
[Side-Effect Policy]
  Read-only over the capture fixture and inference report.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from mindie_agent.profiler.sources.normalized import kernel_rows

pytestmark = pytest.mark.archive_integration
if not (Path(__file__).resolve().parents[2] / "examples" / "structure").exists():
    pytest.skip("stripped Tier-3 archive fixture: examples/structure", allow_module_level=True)

from examples.structure.structural_inference import (  # noqa: E402
    infer_trace_structure,
)


def test_native_dspark_fixture_keeps_40_target_layers() -> None:
    rows = list(kernel_rows(Path(__file__).parent / "fixtures/decode_forward/a3_v41_dspark7_two_forwards.csv"))
    report = infer_trace_structure(rows, explicit_steps=2, model_hint="dspark7")
    topo = report.body_topology
    assert topo.inferred_steps == 2
    assert topo.total_body_layers == 40
    assert topo.full_attention_layers == 40
    assert topo.moe_ffn_layers == 40
    assert topo.confidence == "high"
    spec = report.speculative_module
    assert spec.has_speculative_decoding is True
    assert spec.speculative_kind == "dspark"
    assert spec.inferred_draft_layers == 3
    envelope = report.framework_envelope.step_boundary_operators
    assert "allgatherAicpuKernel" not in envelope
    assert "reduce_scatterAicpuKernel" not in envelope


def test_timestamp_duration_is_translation_invariant() -> None:
    base = 1793479803855734000
    shifted = [{"name": "FlashAttention", "op_type": "FlashAttention", "core": "AI_CORE", "start_ns": base, "end_ns": base + 1000}]
    origin = [{"name": "FlashAttention", "op_type": "FlashAttention", "core": "AI_CORE", "start_ns": 0, "end_ns": 1000}]
    assert infer_trace_structure(shifted, explicit_steps=1).total_duration_us == pytest.approx(1.0)
    assert infer_trace_structure(origin, explicit_steps=1).total_duration_us == pytest.approx(1.0)


def test_rank_device_scope_and_timestamp_order_are_stable() -> None:
    def native(rank: str, device: str, count: int, start: int = 0) -> list[object]:
        rows = []
        for index in range(count):
            stamp = start + index * 1000
            rows.append(type("E", (), {
                "name": "FlashAttention", "op_type": "FlashAttention", "core": "AI_CORE", "dur_us": 1.0,
                "rank_id": rank, "device_id": device, "start_ns": stamp, "end_ns": stamp + 500,
            })())
        return rows
    dual = native("0", "0", 32) + native("1", "1", 32)
    assert infer_trace_structure(dual, explicit_steps=1).body_topology.full_attention_layers == 32
    flash = [
        {"name": "FlashAttention", "op_type": "FlashAttention", "core": "AI_CORE", "dur_us": 1.0, "start_ns": i * 1000, "end_ns": i * 1000 + 100}
        for i in range(16)
    ]
    paged = [
        {"name": "PagedAttention", "op_type": "PagedAttention", "core": "AI_CORE", "dur_us": 1.0, "start_ns": 100_000 + i * 1000, "end_ns": 100_000 + i * 1000 + 100}
        for i in range(16)
    ]
    interleaved: list[dict[str, object]] = []
    for left, right in zip(flash, paged, strict=False):
        interleaved.extend((left, right))
    grouped = flash + paged
    left_layers = infer_trace_structure(interleaved, explicit_steps=1).body_topology.full_attention_layers
    right_layers = infer_trace_structure(grouped, explicit_steps=1).body_topology.full_attention_layers
    assert left_layers == right_layers == 32
