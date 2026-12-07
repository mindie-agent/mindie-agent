# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Recurrent shape and state contracts against real A5 operators."""

from inspect import getclosurevars
from math import prod

import pytest
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench import operators_recurrent_state as state
from mindie_agent.profiler.bench.operators_common import shape_evidence_problem
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.live_npu_bench_support import require_live_npu

_infer_recurrent_dims = state._infer_recurrent_dims


def test_infer_recurrent_dims_explicit_aliases_and_3d_4d_strides() -> None:
    """Recover explicit head aliases and 3D/4D strides across 1..256 heads without clamping."""
    for key in ("heads", "num_heads", "v_heads", "value_heads", "k_heads", "key_heads"):
        case = {"shape": {"tokens": 8, key: 48, "head_dim": 128}}
        dims = _infer_recurrent_dims(case, case["shape"], is_gdn_recurrent=True)
        assert dims == (8, 48, 128, 8, 48, 128), key

    # Case-level / canonical_key explicit heads
    ck_case = {
        "canonical_key": {"op_attrs": {"v_heads": 64}},
        "shape": {"tokens": 4, "width": 128},
    }
    assert _infer_recurrent_dims(ck_case, ck_case["shape"], is_gdn_recurrent=True) == (4, 64, 128, 4, 64, 128)

    # 3D strides [H*D, D, 1] across 1..256 (including > 128, e.g. 192 and 256)
    for heads in (1, 16, 24, 32, 48, 64, 128, 192, 256):
        c3 = {
            "shape": {"tokens": 16, "width": heads * 128},
            "strides": {"input": [heads * 128, 128, 1]},
        }
        dims = _infer_recurrent_dims(c3, c3["shape"], is_gdn_recurrent=True)
        assert dims[3:] == (16, heads, 128), (heads, dims)

    # 4D state strides [H*D*D, D*D, D, 1] across 16..256
    for heads in (16, 24, 32, 48, 64, 192, 256):
        c4_state = {
            "shape": {"tokens": 1, "width": 128},
            "strides": {"input": [heads * 128 * 128, 128 * 128, 128, 1]},
        }
        dims = _infer_recurrent_dims(c4_state, c4_state["shape"], is_gdn_recurrent=True)
        assert dims[3:] == (1, heads, 128), (heads, dims)

    # 4D BSND strides [T*H*D, H*D, D, 1] for both tokens=1 and tokens=T
    for tokens, heads in ((16, 32), (512, 32), (128, 48)):
        s_bsnd = [tokens * heads * 128, heads * 128, 128, 1]
        for req_t in (1, tokens):
            for is_rec in (True, False):
                c_bsnd = {"shape": {"tokens": req_t, "width": 128}, "strides": {"input": s_bsnd}}
                dims = _infer_recurrent_dims(c_bsnd, c_bsnd["shape"], is_gdn_recurrent=is_rec)
                assert dims[3:] == (tokens, heads, 128), (tokens, heads, req_t, is_rec, dims)

    # 4D BNSD strides [H*T*D, T*D, D, 1]
    c_bnsd = {
        "shape": {"tokens": 1, "width": 128},
        "strides": {"input": [32 * 2048 * 128, 2048 * 128, 128, 1]},
    }
    assert _infer_recurrent_dims(c_bnsd, c_bnsd["shape"], is_gdn_recurrent=False)[3:] == (2048, 32, 128)


def test_infer_recurrent_dims_fail_closed_on_unresolved_v2_or_invalid_strides() -> None:
    """Fail closed on invalid 3D/4D strides or v2 canonical_key missing heads; smoke call still works."""
    # Invalid 3D strides (non-divisible, > 256 heads, non-unit last stride)
    for bad_stride in ([1000, 128, 1], [512 * 128, 128, 1], [4096, 128, 2], [1000, 128, 128, 1], [512 * 512 * 128, 512 * 128, 128, 1]):
        bad_case = {"shape": {"tokens": 8, "width": 128}, "strides": {"input": bad_stride}}
        with pytest.raises(ProfilerUsageError, match="bench_recurrent_heads_unresolved"):
            _infer_recurrent_dims(bad_case, bad_case["shape"], is_gdn_recurrent=True)

    # Malformed strides["input"]
    malformed = {"shape": {"tokens": 8, "width": 128}, "strides": {"input": "bad"}}
    with pytest.raises(ProfilerUsageError, match="bench_recurrent_heads_unresolved"):
        _infer_recurrent_dims(malformed, malformed["shape"], is_gdn_recurrent=True)

    # Non-positive explicit heads
    zero_h = {"shape": {"tokens": 8, "v_heads": 0, "head_dim": 128}}
    with pytest.raises(ProfilerUsageError, match="bench_recurrent_heads_invalid"):
        _infer_recurrent_dims(zero_h, zero_h["shape"], is_gdn_recurrent=True)

    # v2 canonical_key without explicit heads and without valid 3D/4D strides -> fail closed (never 8!)
    v2_missing = {
        "canonical_key": {"kind": "operator", "bench_builder": "recurrent_gated_delta_rule"},
        "shape": {"tokens": 16, "width": 128},
    }
    with pytest.raises(ProfilerUsageError, match="bench_recurrent_heads_unresolved"):
        _infer_recurrent_dims(v2_missing, v2_missing["shape"], is_gdn_recurrent=True)

    # Minimal non-v2 smoke case (e.g. test_bug_b) without canonical_key or strides remains allowed
    smoke = {"shape": {"tokens": 128, "width": 128}}
    assert _infer_recurrent_dims(smoke, smoke["shape"], is_gdn_recurrent=True)[3:] == (128, 8, 128)


@pytest.fixture
def silicon(monkeypatch, tmp_path_factory):
    cache_root = tmp_path_factory.getbasetemp()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_root / "triton"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(cache_root / "torchinductor"))
    torch, torch_npu = require_live_npu()
    return torch, {
        "torch_npu": torch_npu, "soc_arch": "A5", "device": {"ordinal": 0},
        "_actual_shape": {}, "_byte_ledger": {"peak_bytes": 0, "persistent_bytes": 0},
    }


def _build(silicon, case):
    torch, context = silicon
    step = ops.build_operator_enqueue(torch, case, context)
    bound = getclosurevars(getclosurevars(step).nonlocals["step_fn"]).nonlocals
    return step, bound, context["_actual_shape"]


@pytest.mark.live_npu
@pytest.mark.parametrize("provider,label,torch_label,heads,tokens,seq_lengths", [
    ("torch_npu", "fp32", "float32", 32, 4, [1] * 4),
    ("torch_npu", "bf16", "bfloat16", 32, 4, [1] * 4),
    ("fla_npu", "fp16", "float16", 48, 2, [0, 1, 1]),
])
def test_recurrent_gdn_executes_real_heads_and_fp32_state_across_backends(
    silicon, provider, label, torch_label, heads, tokens, seq_lengths,
):
    torch, context = silicon
    shape = {"tokens": tokens, "head_dim": 128}
    case = {"builder": "recurrent_gated_delta_rule", "dtype": "bf16", "shape": shape, "cold_ring": True}
    if provider == "torch_npu":
        case["strides"] = {"input": [heads * 128 * 128, 128 * 128, 128, 1]}
        context["op_overrides"] = {"npu_recurrent_gated_delta_rule": context["torch_npu"].npu_recurrent_gated_delta_rule}
        if label == "bf16":
            case["canonical_key"] = {"dtypes": {"state": label}}
    else:
        pytest.importorskip("fla_npu.ops.ascendc")
        shape["v_heads"] = heads
        context["_case_meta"] = {"dtypes": {"state": label}}
    case["cold_ring_bytes"] = 2 * tokens * heads * (128 * 2 * 3 + 128 * 128 * 4)
    step, bound, actual = _build(silicon, case)
    q, pool = bound["q_ring"][0], bound["state"]
    if provider == "torch_npu":
        assert bound["op"] is context["torch_npu"].npu_recurrent_gated_delta_rule
    else:
        assert bound["op"].__module__.startswith("fla_npu")
    assert q.shape == (tokens, heads, 128)
    assert q.dtype == torch.bfloat16
    assert pool.shape == (tokens, heads, 128, 128)
    assert pool.dtype == getattr(torch, torch_label)
    assert pool.device == q.device
    assert bound["rec_lens"].cpu().tolist() == seq_lengths
    assert bound["state_idx"].cpu().tolist() == list(range(tokens))
    assert actual["heads"] == heads
    assert actual["state_dtype"] == label
    assert actual["state_shape"] == list(pool.shape)
    assert actual["actual_executed_shape"] == list(q.shape)
    assert shape_evidence_problem(shape, actual) is None
    assert context["_byte_ledger"]["persistent_bytes"] >= pool.nbytes
    touched = context["_cold_coverage"]["touched_bytes"]
    assert touched % (3 * q.nbytes + pool.nbytes) == 0
    assert touched >= context["_cold_coverage"]["required_bytes"]
    if provider == "fla_npu":
        assert actual["v_heads"] == heads
    else:
        assert actual["eff_heads"] == heads
    step()
    torch.npu.synchronize()


@pytest.mark.live_npu
@pytest.mark.parametrize("builder,strides,shape,executed", [
    ("chunk_gated_delta_rule", [4096, 128, 1], {"tokens": 64, "width": 4096}, (64, 32, 128)),
    ("chunk_kda_fwd", [64 * 4096, 4096, 128, 1], {"tokens": 1, "width": 128}, (1, 64, 32, 128)),
    ("kda_triangular_solve", [64 * 2048, 2048, 64, 1], {"tokens": 1, "width": 64}, (1, 64, 32, 64)),
    ("fused_gdn_gating", [48, 1], {"tokens": 64, "width": 1}, (64, 48)),
])
def test_chunk_gdn_chunk_kda_and_subops_honor_real_heads_and_fp32_state(silicon, builder, strides, shape, executed):
    torch, _ = silicon
    case = {"builder": builder, "dtype": "bf16", "shape": shape, "strides": {"input": strides}}
    step, bound, actual = _build(silicon, case)
    assert actual["actual_executed_shape"] == list(executed)
    assert actual["heads"] == executed[-2 if builder != "fused_gdn_gating" else -1]
    if builder in {"chunk_gated_delta_rule", "chunk_kda_fwd"}:
        assert actual["state_dtype"] == "fp32"
        assert bound["state"].dtype == torch.float32
        assert bound["state"].shape == (1, 32, 128, 128)
        assert bound["state"].nbytes == 32 * 128 * 128 * 4
        assert bound["state"].device.type == "npu"
    if builder == "chunk_kda_fwd":
        operands = {row.name: row for row in step.describe_operands()}
        assert operands["q"].shape == executed
        assert operands["q"].dtype == "bfloat16"
        assert operands["initial_state"].shape == (1, 32, 128, 128)
        assert operands["initial_state"].dtype == "float32"
    step()
    torch.npu.synchronize()


def test_chunk_kda_state_dtype_changes_the_working_set():
    case = {"builder": "chunk_kda_fwd", "dtype": "bf16", "shape": {"tokens": 1, "width": 128},
            "strides": {"input": [256 * 4096, 4096, 128, 1]}}
    assert state._infer_recurrent_dims(case, case["shape"], is_gdn_recurrent=False)[3:] == (256, 32, 128)
    fp32 = state.chunk_kda_working_set_bytes(case)
    bf16 = state.chunk_kda_working_set_bytes(case | {"canonical_key": {"dtypes": {"state": "bf16"}}})
    assert fp32 - bf16 == 32 * 128 * 128 * 2
    assert bf16 > 256 * 32 * 128 * 2 * 3
    assert state._resolve_state_dtype_spec(case, case["shape"]) == ("fp32", "float32", 4)


@pytest.mark.live_npu
@pytest.mark.parametrize("builder,label,shape,strides,pool_shape,state_shape", [
    ("ssm_state_scatter", "fp32", {"tokens": 4, "width": 128}, [32 * 128**2, 128**2, 128, 1],
     (4, 32, 128, 128), (4, 32, 128, 128)),
    ("ssm_state_scatter", "bf16", {"tokens": 4, "width": 128}, [32 * 128**2, 128**2, 128, 1],
     (4, 32, 128, 128), (4, 32, 128, 128)),
    ("ssm_state_gather", "fp32", {"tokens": 4, "v_heads": 48, "head_dim": 128, "state_len": 8}, None,
     (8, 48, 128, 128), (4, 48, 128, 128)),
    ("ssm_state_gather", "fp32", {"tokens": 4, "width": 128}, [32 * 128, 128, 1],
     (4, 32, 128), (4, 32, 128)),
])
def test_ssm_state_scatter_and_gather_preserve_4d_3d_shapes_and_fp32_state(
    silicon, builder, label, shape, strides, pool_shape, state_shape,
):
    torch, context = silicon
    case = {"builder": builder, "dtype": "bf16", "shape": shape, "cold_ring": True, "cold_ring_bytes": 128}
    if strides is not None:
        case["strides"] = {"input": strides}
    if label == "bf16":
        case["dtypes"] = {"state": label}
    enqueue, bound, actual = _build(silicon, case)
    pool = bound["pool_ring"][0]
    assert bound["idx"].dtype == torch.int32
    assert bound["idx"].cpu().tolist() == list(range(state_shape[0]))
    assert pool.shape == pool_shape
    assert state._tensor_dtype_name(pool) == label
    assert pool.device.type == "npu"
    assert actual["heads"] == pool_shape[1]
    assert actual["head_dim"] == 128
    assert actual["state_dtype"] == label
    assert actual["pool_shape"] == list(pool_shape)
    assert actual["state_shape"] == list(state_shape)
    assert actual["actual_executed_shape"] == list(state_shape)
    assert shape_evidence_problem(shape, actual) is None
    per_slot = (prod(pool_shape) + prod(state_shape)) * pool.element_size()
    assert context["_cold_coverage"]["touched_bytes"] == 2 * per_slot
    assert context["_cold_coverage"]["cold_coverage_verified"] is True
    if builder == "ssm_state_scatter":
        source = bound["state_ring"][0]
        assert source.shape == state_shape
        assert source.dtype == pool.dtype
        assert source.data_ptr() != pool.data_ptr()
        source.fill_(2)
        assert torch.count_nonzero(source.cpu() != 2).item() == 0
    else:
        assert bound["has_init"].cpu().tolist() == [True] * state_shape[0]
        pool.fill_(2)
        assert torch.count_nonzero(pool.cpu() != 2).item() == 0
    out = enqueue()
    torch.npu.synchronize()
    assert out.shape == state_shape
    assert out.dtype == pool.dtype
    assert out.device == pool.device
    assert torch.count_nonzero(out.cpu() != 2).item() == 0


@pytest.mark.parametrize("extra", [
    {"canonical_key": {"bench_builder": "ssm_state_scatter"}},
    {"strides": {"input": [1000, 128, 128, 1]}},
])
def test_ssm_geometry_rejects_missing_or_invalid_strides(extra):
    shape = {"tokens": 16, "width": 128}
    with pytest.raises(ProfilerUsageError, match="bench_recurrent_heads_unresolved"):
        state._resolve_ssm_state_dims({"shape": shape, **extra}, shape)


@pytest.mark.live_npu
@pytest.mark.parametrize("builder,alias,heads,label,expected", [
    ("recurrent_gated_delta_rule", "v_heads", 48, "fp32", (8, 48, 128)),
    ("fused_recurrent_kda", "num_heads", 32, "bf16", (1, 8, 32, 128)),
])
def test_indexed_recurrent_and_fla_npu_chunk_subops_real_heads_and_state_dtype(
    silicon, builder, alias, heads, label, expected,
):
    torch, _ = silicon
    shape = {"tokens": 8, "sequences": 2, "q_len": 4, "state_len": 16, alias: heads, "head_dim": 128}
    case = {"builder": builder, "dtype": "bf16", "shape": shape, "dtypes": {"state": label}}
    enqueue, bound, actual = _build(silicon, case)
    assert bound["q"][0].shape == expected
    assert bound["q"][0].dtype == torch.bfloat16
    assert bound["state"].shape == (16, heads, 128, 128)
    assert state._tensor_dtype_name(bound["state"]) == label
    assert bound["state"].device.type == "npu"
    assert actual["heads"] == heads
    assert actual["state_dtype"] == label
    assert actual["actual_executed_shape"] == list(expected)
    assert actual["state_shape"] == [16, heads, 128, 128]
    assert shape_evidence_problem(shape, actual) is None
    enqueue()
    torch.npu.synchronize()


@pytest.mark.live_npu
@pytest.mark.parametrize("builder,heads_first,input_name", [
    ("chunk_gdn_fwd_prepare", False, "q_ring"), ("chunk_gdn_fwd_h", True, "a_ring"),
    ("chunk_gdn_fwd_o", True, "a_ring"), ("kda_chunk_products", False, "q_ring"),
    ("kda_chunk_output", True, "qg"), ("kda_wy_transform", False, "k_ring"),
])
def test_fla_npu_chunk_subops_keep_bsnd_heads(silicon, builder, heads_first, input_name):
    torch, _ = silicon
    case = {"builder": builder, "dtype": "bf16", "shape": {"tokens": 1, "width": 128},
            "strides": {"input": [64 * 48 * 128, 48 * 128, 128, 1]}}
    enqueue, bound, actual = _build(silicon, case)
    expected = (1, 48, 64, 128) if heads_first else (1, 64, 48, 128)
    assert actual["heads"] == 48
    assert actual["actual_executed_shape"] == list(expected)
    assert bound["op"].__module__.startswith("fla_npu")
    operand = bound[input_name][0]
    assert operand.shape == expected
    assert operand.dtype == torch.bfloat16
    assert operand.device.type == "npu"
    assert actual["eff_tokens"] == 64
    assert actual["eff_heads"] == 48
    assert operand.nbytes == 64 * 48 * 128 * 2
    enqueue()
    torch.npu.synchronize()
