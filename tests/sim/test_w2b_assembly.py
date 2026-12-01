# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Assembly tests for lazy exports, blind wires and physical operand evidence."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
from mindie_agent.contracts.ir import DispatchProof
from mindie_agent.contracts.wire import read_sim_case
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.bench.operators_common import (
    capture_untimed_dispatch_receipt,
    extract_realized_tensor_descriptors,
)
from mindie_agent.profiler.bench.qualify import LaunchScope
from mindie_agent.profiler.sim_export import export_blind_case


def test_sim_package_import_defers_prediction():
    code = '''
import sys
import mindie_agent.sim as sim
assert 'Case' in dir(sim) and 'predict' in sim.__all__
assert 'mindie_agent.sim.prediction' not in sys.modules
assert sim.Case is sim.Case
assert 'mindie_agent.sim.prediction' not in sys.modules
assert callable(sim.predict)
assert callable(sim.study)
'''
    result = run_owned(ProcessSpec((sys.executable, "-c", code), Deadline.from_timeout(20)))
    assert result.exit_code == 0, result.stderr.decode()


def test_blind_case_wire_is_canonical():
    wire = json.dumps({
        "hardware": {"sku": "Ascend910_9392"}, "model": {"name": "inline"},
        "parallelism": {"tp": 1}, "workload": {"batch_size": 1},
        "runtime": {"metadata": {"profiler_provenance": {"source_kind": "capture"}}},
    }).encode()
    case = read_sim_case(wire)
    assert read_sim_case(export_blind_case(case)) == case


@pytest.mark.parametrize(("device", "format_code"), [("cpu", 2), ("npu:1", 29)])
def test_extracts_realized_view_and_allocation(monkeypatch, device, format_code):
    storage = SimpleNamespace(nbytes=lambda: 8192, data_ptr=lambda: 0x1000)
    tensor = SimpleNamespace(
        device=SimpleNamespace(type=device.split(":")[0]),
        dtype="torch.bfloat16", shape=(2, 3), stride=lambda: (1, 8), layout="torch.strided",
        untyped_storage=lambda: storage, storage_offset=lambda: 4, data_ptr=lambda: 0x1008,
    )
    seen = []

    def get_npu_format(value):
        seen.append(value)
        return format_code

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(get_npu_format=get_npu_format))
    first, alias = extract_realized_tensor_descriptors({"input": tensor, "alias": tensor})
    assert first.name == "input" and first.dtype == "bfloat16"
    assert (first.shape, first.strides) == ((2, 3), (1, 8))
    assert (first.storage_format, first.storage_bytes, first.alignment_bytes) == (format_code, 8192, 8)
    assert first.storage_offset == 4 and first.storage_id == alias.storage_id
    assert seen == ([tensor, tensor] if device.startswith("npu") else [])


def test_dispatch_scope_owns_untimed_launch():
    events = []
    proof = DispatchProof(
        trace_id="trace", loaded_binary_sha256="a" * 64, provider_build="build",
        symbols_in_order=("kernel",), numerics_passed=True, preallocated_outputs=True,
        allocations_inside_boundary=0,
    )

    def trace(launch):
        events.append("trace")
        launch()
        events.append("synchronize")
        return proof

    result = capture_untimed_dispatch_receipt(events.append, ("launch",), scope=LaunchScope(trace))
    assert result is proof
    assert events == ["trace", "launch", "synchronize"]
