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

from types import SimpleNamespace

import pytest

from mindie_agent.profiler.bench import operators_recurrent_mhc as mhc
from mindie_agent.profiler.bench import operators_recurrent_state as state
from mindie_agent.profiler.bench.operators_common import BenchUnmodeledOperatorError
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.test_bench_builder_silicon_fixes import _StubTensor, _StubTorch

_OUTPUT_CASES = [
    ("vector_add", "add", {}),
    ("vector_mul_gate", "mul", {}),
    ("gated_mul_add", "mul", {}),
    ("ple_lookup", "index_select", {"path": "hbm"}),
    ("strided_gather", "index_select", {}),
]


@pytest.fixture
def backend(monkeypatch):
    stub = _StubTorch()
    torch = SimpleNamespace(
        zeros=stub.zeros, tensor=stub.tensor, int32=stub.int32, int64=stub.int64,
        uint8=stub.uint8, bfloat16=stub.bfloat16, float16=stub.float16, float32=stub.float32,
    )
    monkeypatch.setattr(mhc, "cold_ring_slot_count", lambda *_: 2)
    monkeypatch.setattr(_StubTensor, "index_select", _unexpected_fallback)
    return torch, {"allow_cpu_smoke": True, "device": {"ordinal": 0}, "_actual_shape": {}}


def _unexpected_fallback(*_args, **_kwargs):
    pytest.fail("benchmark invoked an allocating fallback")


def _case(builder, **extra):
    return {
        "builder": builder, "dtype": "bf16", "shape": {"tokens": 2, "width": 4, "rows": 8},
        **extra,
    }


@pytest.mark.parametrize("builder,op_name,extra", _OUTPUT_CASES)
def test_preallocated_operator_is_bound_and_rotates_outputs(backend, builder, op_name, extra):
    torch, context = backend
    targets = []

    def op(*_args, out):
        targets.append(out)
        return out

    setattr(torch, op_name, op)
    enqueue = mhc.RECURRENT_MHC_BUILDERS[builder](torch, _case(builder, **extra), context)
    assert len(targets) == 1
    setattr(torch, op_name, _unexpected_fallback)
    first, second, wrapped = enqueue(), enqueue(), enqueue()
    assert first is targets[0] is targets[1] is wrapped
    assert second is targets[2] and second is not first


@pytest.mark.parametrize("builder,op_name,extra", _OUTPUT_CASES)
@pytest.mark.parametrize("failure", ["unsupported", "wrong_result"])
def test_preallocated_operator_rejected_before_timing(backend, builder, op_name, extra, failure):
    torch, context = backend
    calls = []

    def op(*_args, **kwargs):
        calls.append(kwargs)
        if "out" not in kwargs:
            _unexpected_fallback()
        if failure == "unsupported":
            raise TypeError("unsupported keyword out")
        return SimpleNamespace()

    setattr(torch, op_name, op)
    with pytest.raises(BenchUnmodeledOperatorError, match="out_operator_"):
        mhc.RECURRENT_MHC_BUILDERS[builder](torch, _case(builder, **extra), context)
    assert len(calls) == 1 and set(calls[0]) == {"out"}


def test_elementwise_checks_result_on_later_slots(backend):
    torch, context = backend
    targets = []

    def add(*_args, out):
        targets.append(out)
        return out if out is targets[0] else SimpleNamespace()

    torch.add = add
    enqueue = mhc.RECURRENT_MHC_BUILDERS["vector_add"](torch, _case("vector_add"), context)
    assert enqueue() is targets[0]
    with pytest.raises(BenchUnmodeledOperatorError, match="out_operator_returned_different_tensor"):
        enqueue()


@pytest.mark.parametrize("path", ["uva", "uva_gather"])
def test_uva_stays_on_pinned_host_path(backend, monkeypatch, path):
    torch, context = backend
    allocated = []
    zeros = torch.zeros

    def track_zeros(*args, **kwargs):
        tensor = zeros(*args, **kwargs)
        allocated.append(tensor)
        return tensor

    def pin_memory(tensor):
        tensor.pinned = True
        return tensor

    def gather(table, index, *, out):
        calls.append((table, index, out))
        assert table.device == "cpu" and table.is_pinned()
        assert index.device == out.device == "npu:0"
        return out

    calls = []
    torch.zeros = track_zeros
    torch.index_select = _unexpected_fallback
    monkeypatch.setattr(_StubTensor, "pin_memory", pin_memory)
    monkeypatch.setattr(_StubTensor, "is_pinned", lambda tensor: tensor.pinned, raising=False)
    context["op_overrides"] = {"npu_uva_gather": gather}
    enqueue = mhc.build_ple_lookup(torch, _case("ple_lookup", path=path, reuse="rotating"), context)
    assert [t.device for t in allocated if t.shape == (8, 8)] == ["cpu"]
    assert enqueue() is calls[0][2]
    assert enqueue() is calls[2][2]
    assert calls[0][0] is calls[2][0]
    assert calls[0][1].values != calls[2][1].values


@pytest.mark.parametrize("failure", ["missing", "unpinned", "pin_error", "dispatch_error"])
def test_uva_failure_never_switches_memory_paths(backend, monkeypatch, failure):
    torch, context = backend
    torch.index_select = _unexpected_fallback
    torch.npu_uva_gather = _unexpected_fallback
    monkeypatch.setattr(_StubTensor, "is_pinned", lambda _: failure != "unpinned", raising=False)
    if failure == "pin_error":
        def pin_memory(_):
            raise RuntimeError("pin failed")

        monkeypatch.setattr(_StubTensor, "pin_memory", pin_memory)

    def gather(*_args, out):
        assert failure == "dispatch_error"
        raise RuntimeError("gather failed")

    if failure != "missing":
        context["op_overrides"] = {"npu_uva_gather": gather}
    reason = {
        "missing": "uva_operator_missing",
        "unpinned": "uva_source_requires_pinned_cpu_memory",
        "pin_error": "uva_host_pin_failed",
        "dispatch_error": "out_operator_failed",
    }[failure]
    with pytest.raises(BenchUnmodeledOperatorError, match=reason):
        mhc.build_ple_lookup(torch, _case("ple_lookup", path="uva_gather"), context)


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
def test_state_dtype_requires_matching_runtime_dtype(backend, label, attribute, width):
    torch, context = backend
    case = _case("ssm_state_gather", state_dtype=label)

    def resolve():
        return state._resolve_state_dtype(
            torch, case, case["shape"], context, builder="ssm_state_gather",
            upstream_abi="gather_ssm_states",
        )

    assert resolve() == (label, getattr(torch, attribute), width)
    setattr(torch, attribute, "torch.int8")
    with pytest.raises(BenchUnmodeledOperatorError, match="state_runtime_dtype_unavailable"):
        resolve()
    delattr(torch, attribute)
    with pytest.raises(BenchUnmodeledOperatorError, match="state_runtime_dtype_unavailable"):
        resolve()


@pytest.mark.parametrize("dtype,actual", [("torch.int8", "int8"), ("torch.bfloat16", "bf16"), (None, "none")])
def test_ssm_rejects_wrong_realized_state_dtype(backend, monkeypatch, dtype, actual):
    torch, context = backend
    monkeypatch.setattr(
        state, "slice_ring_tensors", lambda *_args, **_kwargs: [SimpleNamespace(dtype=dtype)],
    )
    context["op_overrides"] = {"gather_ssm_states": _unexpected_fallback}
    build = state.ssm_state_builder(
        builder="ssm_state_gather", upstream_abi="gather_ssm_states",
        candidates=("gather_ssm_states",),
    )
    assert state._tensor_dtype_name(SimpleNamespace(dtype=dtype)) == actual
    case = _case("ssm_state_gather", shape={"tokens": 2, "heads": 2, "head_dim": 4})
    with pytest.raises(ProfilerUsageError, match=f"bench_state_dtype_mismatch: expected fp32, got '{actual}'"):
        build(torch, case, context)


@pytest.mark.parametrize("requested,expected", [({}, "fp32"), ({"dtypes": {"state": "float16"}}, "fp16")])
def test_ssm_publishes_realized_state_dtype(backend, requested, expected):
    torch, context = backend
    context["op_overrides"] = {"gather_ssm_states": lambda pool, _indices, _has_init: pool}
    case = _case("ssm_state_gather", shape={"tokens": 2, "heads": 2, "head_dim": 4}, **requested)
    pool = mhc.RECURRENT_MHC_BUILDERS["ssm_state_gather"](torch, case, context)()
    assert state._tensor_dtype_name(pool) == context["_actual_shape"]["state_dtype"] == expected
