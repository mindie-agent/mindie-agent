# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fail-closed regression coverage for recurrent benchmark bindings and state dtypes."""

from inspect import getclosurevars

import pytest
from mindie_agent.profiler.bench import operators_recurrent_mhc as mhc
from mindie_agent.profiler.bench import operators_recurrent_state as state
from mindie_agent.profiler.bench.operators_common import BenchUnmodeledOperatorError
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import require_live_npu

_OUTPUT_CASES = (
    ("vector_add", "add", 4, "bfloat16"),
    ("vector_mul_gate", "mul", 4, "bfloat16"),
    ("gated_mul_add", "mul", 4, "bfloat16"),
    ("ple_lookup", "index_select", 8, "uint8"),
    ("strided_gather", "index_select", 4, "bfloat16"),
)


@pytest.fixture
def npu(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "triton"))
    torch, torch_npu = require_live_npu()
    return torch, {"torch_npu": torch_npu, "device": {"ordinal": 0}, "_actual_shape": {}}


def _case(builder, **extra):
    return {
        "builder": builder, "dtype": "bf16", "shape": {"tokens": 2, "width": 4, "rows": 8},
        "cold_ring": True, "cold_ring_bytes": 128, **extra,
    }


@pytest.mark.live_npu
@pytest.mark.parametrize("builder,op_name,width,dtype", _OUTPUT_CASES)
def test_preallocated_operator_is_bound_and_rotates_outputs(npu, builder, op_name, width, dtype):
    torch, context = npu
    enqueue = mhc.RECURRENT_MHC_BUILDERS[builder](torch, _case(builder), context)
    first, second, wrapped = enqueue(), enqueue(), enqueue()
    torch.npu.synchronize()
    assert first is wrapped
    assert second is not first
    assert first.data_ptr() != second.data_ptr()
    assert first.device.type == second.device.type == "npu"
    assert first.shape == second.shape == (2, width)
    assert first.dtype == second.dtype == getattr(torch, dtype)
    assert torch.equal(first.cpu(), second.cpu())
    # The builders bind a native out operator before returning their ring step.
    step = getclosurevars(enqueue).nonlocals["step_fn"]
    bound = getclosurevars(step).nonlocals
    assert bound["op"] is getattr(torch, op_name)
    assert list(bound["outputs"]) == [first, second]


@pytest.mark.parametrize("failure,reason", [
    ("unsupported", "out_operator_failed"),
    ("wrong_result", "out_operator_returned_different_tensor"),
])
def test_preallocated_operator_rejected_before_timing(monkeypatch, failure, reason):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    x = torch.arange(4, dtype=torch.float32)
    if failure == "unsupported":
        op, out = torch.clone, torch.empty_like(x)
    else:
        # sort accepts a real pair of out tensors and returns a different tuple.
        op, out = torch.sort, (torch.empty_like(x), torch.empty(4, dtype=torch.int64))
    with pytest.raises(BenchUnmodeledOperatorError, match=reason) as exc:
        mhc._preallocated_step(
            _case("vector_add"), {}, builder="vector_add", upstream_abi="aclnnAdd",
            op=op, slots=1, operands=lambda _: (x,), outputs=[out],
        )
    assert exc.value.payload["builder"] == "vector_add"
    assert exc.value.payload["reason"].startswith(reason)


def test_elementwise_checks_result_on_later_slots(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    x = torch.tensor([1.5, 2.5])
    first = torch.empty_like(x)
    second = torch.empty(2, dtype=torch.int32)
    enqueue = mhc._preallocated_step(
        _case("vector_add"), {}, builder="vector_add", upstream_abi="aclnnAdd",
        op=torch.add, slots=2, operands=lambda _: (x, x), outputs=[first, second],
    )
    assert enqueue() is first
    assert first.tolist() == [3.0, 5.0]
    with pytest.raises(BenchUnmodeledOperatorError, match="out_operator_failed.*cast"):
        enqueue()
    assert enqueue() is first


@pytest.mark.live_npu
@pytest.mark.parametrize("path", ["uva", "uva_gather"])
def test_uva_stays_on_pinned_host_path(npu, path):
    torch, context = npu
    enqueue = mhc.build_ple_lookup(torch, _case("ple_lookup", path=path, reuse="rotating"), context)
    step = getclosurevars(enqueue).nonlocals["step_fn"]
    bound = getclosurevars(step).nonlocals
    table, index = bound["operands"](0)
    second_table, second_index = bound["operands"](1)
    assert table is second_table
    assert table.device.type == "cpu"
    assert table.is_pinned()
    assert table.shape == (8, 8)
    assert index.device.type == second_index.device.type == "npu"
    assert index.cpu().tolist() == [0, 1]
    assert second_index.cpu().tolist() == [1, 0]

    table.copy_(torch.arange(64, dtype=torch.uint8).view(8, 8))
    first, second = enqueue(), enqueue()
    torch.npu.synchronize()
    assert first is bound["outputs"][0]
    assert second is bound["outputs"][1]
    assert first.device == second.device == index.device
    assert torch.equal(first.cpu(), table[:2])
    assert torch.equal(second.cpu(), table[:2].flip(0))


def test_uva_failure_never_switches_memory_paths(monkeypatch):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    # CPU torch is a real runtime with no NPU operator namespace. Its explicit
    # smoke mode lets the builder reach its UVA capability check on CPU.
    context = {"allow_cpu_smoke": True, "device": {"ordinal": 0}, "_actual_shape": {}}
    assert mhc.resolve_op(torch, "npu_uva_gather", context=context, allow_torch_attr=False) is None
    with pytest.raises(BenchUnmodeledOperatorError, match="out_operator_missing") as exc:
        mhc._preallocated_step(
            _case("ple_lookup", path="uva_gather"), context,
            builder="ple_lookup", upstream_abi="npu_uva_gather", op=None, slots=1,
            operands=tuple, outputs=(),
        )
    assert exc.value.payload["reason"] == "out_operator_missing"
    assert exc.value.payload["upstream_abi"] == "npu_uva_gather"


@pytest.mark.parametrize(
    "case,shape,context,field",
    [
        ({}, {"state_dtype": "garbage"}, {}, "shape.state_dtype"),
        ({"state_dtype": None}, {}, {}, "case.state_dtype"),
        ({"dtypes": {"state": ""}}, {}, {}, "case.dtypes.state"),
        ({"canonical_key": {"dtypes": {"state": "int8"}}}, {}, {}, "canonical_key.dtypes.state"),
        ({"canonical_key": {"canonical_shapes": {"state_dtype": "bad"}}}, {}, {},
         "canonical_key.canonical_shapes.state_dtype"),
        ({"canonical_key": {"op_attrs": {"state_dtype": "bad"}}}, {}, {},
         "canonical_key.op_attrs.state_dtype"),
        ({}, {}, {"_case_meta": {"dtypes": {"state": False}}}, "case_meta.dtypes.state"),
        ({}, {}, {"_case_meta": {"state_dtype": "bad"}}, "case_meta.state_dtype"),
    ],
)
def test_invalid_state_dtype_at_each_declaration_site(case, shape, context, field):
    with pytest.raises(ProfilerUsageError, match="bench_state_dtype_invalid") as error:
        state._resolve_state_dtype_spec(case, shape, context)
    assert field in str(error.value)


def test_state_dtype_default_aliases_and_conflicts():
    assert state._resolve_state_dtype_spec({}, {}) == ("fp32", "float32", 4)
    case = {"dtypes": {"state": " BFLOAT16 "}}
    shape = {"state_dtype": "bf16"}
    context = {"_case_meta": {"state_dtype": "torch.bfloat16"}}
    assert state._resolve_state_dtype_spec(case, shape, context) == ("bf16", "bfloat16", 2)
    context["_case_meta"]["state_dtype"] = "fp32"
    with pytest.raises(ProfilerUsageError, match="bench_state_dtype_conflict"):
        state._resolve_state_dtype_spec(case, shape, context)
    context["_case_meta"]["state_dtype"] = "unknown"
    with pytest.raises(ProfilerUsageError, match="bench_state_dtype_invalid"):
        state._resolve_state_dtype_spec(case, shape, context)


@pytest.mark.parametrize(
    "label,attribute,width", [("fp32", "float32", 4), ("fp16", "float16", 2), ("bf16", "bfloat16", 2)],
)
def test_state_dtype_requires_matching_runtime_dtype(monkeypatch, label, attribute, width):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    case = _case("ssm_state_gather", state_dtype=label)

    def resolve(runtime):
        return state._resolve_state_dtype(
            runtime, case, case["shape"], {}, builder="ssm_state_gather",
            upstream_abi="gather_ssm_states",
        )

    assert resolve(torch) == (label, getattr(torch, attribute), width)
    with pytest.raises(BenchUnmodeledOperatorError, match="state_runtime_dtype_unavailable") as exc:
        resolve(None)
    assert attribute in exc.value.payload["reason"]


@pytest.mark.parametrize("dtype,actual", [("int8", "int8"), ("bfloat16", "bf16"), (None, "")])
def test_ssm_rejects_wrong_realized_state_dtype(monkeypatch, dtype, actual):
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    tensor = None if dtype is None else torch.empty(2, 2, 4, dtype=getattr(torch, dtype))
    assert state._tensor_dtype_name(tensor) == actual
    with pytest.raises(ProfilerUsageError, match=f"bench_state_dtype_mismatch: expected fp32, got '{actual}'"):
        state._verified_state_dtype(tensor, "fp32")


@pytest.mark.live_npu
@pytest.mark.parametrize("requested,expected", [({}, "fp32"), ({"dtypes": {"state": "float16"}}, "fp16")])
def test_ssm_publishes_realized_state_dtype(npu, requested, expected):
    torch, context = npu
    case = _case("ssm_state_gather", shape={"tokens": 2, "heads": 2, "head_dim": 16}, **requested)
    enqueue = mhc.RECURRENT_MHC_BUILDERS["ssm_state_gather"](torch, case, context)
    actual = context["_actual_shape"]
    assert actual["state_shape"] == actual["pool_shape"] == [2, 2, 16, 16]
    assert actual["state_dtype"] == expected
    output = enqueue()
    torch.npu.synchronize()
    assert state._tensor_dtype_name(output) == expected
    assert tuple(output.shape) == (2, 2, 16, 16)


@pytest.mark.live_npu
def test_pinned_h2d_staging_rotates_real_host_and_device_buffers(npu):
    torch, context = npu
    enqueue = mhc.build_ple_lookup(
        torch, _case("ple_lookup", path="pinned_h2d", reuse="rotating"), context,
    )
    step = getclosurevars(enqueue).nonlocals["step_fn"]
    bound = getclosurevars(step).nonlocals
    table = bound["host_table"]
    staged = bound["staged_ring"]
    assert table.device.type == "cpu"
    assert staged[0].is_pinned()
    assert staged[1].is_pinned()
    assert staged[0].data_ptr() != staged[1].data_ptr()
    table.copy_(torch.arange(64, dtype=torch.uint8).view(8, 8))
    result = [enqueue(), enqueue(), enqueue()]
    torch.npu.synchronize()
    assert result[0] is result[2]
    assert result[0].data_ptr() != result[1].data_ptr()
    assert result[0].device.type == result[1].device.type == "npu"
    assert torch.equal(result[0].cpu(), table[:2])
    assert torch.equal(result[1].cpu(), table[:2].flip(0))
