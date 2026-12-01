# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C R3 W1 unit tests for Recurrent / GDN / KDA / SSM 3D/4D & FP32 state contracts.

[Role]
  Verify real head-count recovery (explicit aliases + 3D/4D strides across 1..256),
  fail-closed rejection of unresolved v2/stride cases, real run_heads execution and
  actual_executed_shape reporting, FP32-default state allocation with byte accounting,
  and 3D/4D state preservation for ssm_state_scatter, ssm_state_gather, fused_gdn_gating,
  kda_triangular_solve, chunk_gated_delta_rule, chunk_kda_fwd, and chunk sub-ops.

[Invariants]
  * Pure CPU in-memory execution with lightweight doubles; zero live NPU contexts.
  * Zero host filesystem or environment mutations.

[Timeouts & Locks]
  Runs in < 2 s; no sleeps, locks, or subprocesses.

[Side-Effect Policy]
  Pure in-memory assertions only.
"""

from __future__ import annotations

import types
from typing import Any

import pytest

from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench.operators_common import shape_evidence_problem
from mindie_agent.profiler.bench.operators_recurrent_state import (
    _infer_recurrent_dims,
    chunk_kda_working_set_bytes,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError
from tests.profiler.test_bench_builder_silicon_fixes import (
    _DT_BF16,
    _DT_FP16,
    _DT_FP32,
    _StubTorch,
    _make_context,
)
from tests.profiler.test_prof_ops_attn_rec_s5c import _live_like_torch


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


def test_recurrent_gdn_executes_real_heads_and_fp32_state_across_backends() -> None:
    """Both torch_npu and fla_npu execute real eff_heads, record actual shapes, and default to FP32 state."""
    # 1. torch_npu path with 4D state strides (H=32) and bf16 QKV -> executes H=32 and FP32 state!
    stub_torch = _StubTorch()
    ctx = _make_context(stub_torch, arch="A5")
    ctx["_actual_shape"] = {}
    ctx["_byte_ledger"] = {"peak_bytes": 0, "persistent_bytes": 0}
    ctx["_ring_arena"] = {}
    case_fp32 = {
        "builder": "recurrent_gated_delta_rule",
        "dtype": "bf16",
        "cold_ring": True,
        "shape": {"tokens": 4, "width": 128},
        "strides": {"input": [32 * 128 * 128, 128 * 128, 128, 1]},
    }
    ops.build_operator_enqueue(stub_torch, case_fp32, ctx)()
    _n, args, _kw = [c for c in stub_torch.calls if c[0] == "npu_recurrent_gated_delta_rule"][-1]
    assert args[0].shape == (4, 32, 128) and args[0].dtype == _DT_BF16
    assert args[3].shape == (4, 32, 128, 128) and args[3].dtype == _DT_FP32
    actual = ctx["_actual_shape"]
    assert actual["heads"] == 32 and actual["eff_heads"] == 32
    assert actual["state_dtype"] == "fp32"
    assert actual["state_shape"] == [4, 32, 128, 128]
    assert actual["actual_executed_shape"] == [4, 32, 128]
    assert shape_evidence_problem(case_fp32["shape"], actual) is None
    fp32_state_bytes = 4 * 32 * 128 * 128 * 4
    fp32_qkv_bytes = 4 * 32 * 128 * 2 * 3
    fp32_touched = fp32_qkv_bytes + fp32_state_bytes
    assert ctx["_byte_ledger"]["persistent_bytes"] >= fp32_state_bytes
    assert ctx["_cold_coverage"]["touched_bytes"] % fp32_touched == 0
    assert ctx["_cold_coverage"]["touched_bytes"] >= ctx["_cold_coverage"]["required_bytes"]

    # 2. Explicit dtypes["state"]="bf16" override allocates BF16 state and halves state byte charges.
    stub_bf16 = _StubTorch()
    ctx_bf16 = _make_context(stub_bf16, arch="A5")
    ctx_bf16["_actual_shape"] = {}
    ctx_bf16["_byte_ledger"] = {"peak_bytes": 0, "persistent_bytes": 0}
    case_bf16 = {
        **case_fp32,
        "canonical_key": {"dtypes": {"input": "bf16", "state": "bf16"}},
    }
    ops.build_operator_enqueue(stub_bf16, case_bf16, ctx_bf16)()
    _n, args_bf16, _kw = [c for c in stub_bf16.calls if c[0] == "npu_recurrent_gated_delta_rule"][-1]
    assert args_bf16[3].shape == (4, 32, 128, 128) and args_bf16[3].dtype == _DT_BF16
    assert ctx_bf16["_actual_shape"]["state_dtype"] == "bf16"
    assert ctx_bf16["_actual_shape"]["heads"] == 32
    bf16_state_bytes = 4 * 32 * 128 * 128 * 2
    bf16_touched = fp32_qkv_bytes + bf16_state_bytes
    assert ctx_bf16["_byte_ledger"]["persistent_bytes"] < ctx["_byte_ledger"]["persistent_bytes"]
    assert ctx_bf16["_cold_coverage"]["touched_bytes"] % bf16_touched == 0
    assert (ctx_bf16["_cold_coverage"]["touched_bytes"] // bf16_touched) > (
        ctx["_cold_coverage"]["touched_bytes"] // fp32_touched
    )

    # 3. context["_case_meta"]["dtypes"]["state"]="fp16" override on fla_npu path with H=48
    fla_calls: list[tuple[Any, ...]] = []

    def _fla_rgdr(*a: Any, **kw: Any) -> Any:
        fla_calls.append((a, kw))
        return a[0]

    _fla_rgdr.__module__ = "fla_npu.ops.ascendc"
    live_torch = _live_like_torch()
    ctx_fla = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {
            "cann_ops_transformer": None,
            "fla_npu.ops.ascendc": types.SimpleNamespace(npu_recurrent_gated_delta_rule=_fla_rgdr),
        },
        "_case_meta": {"dtypes": {"state": "fp16"}},
        "_actual_shape": {},
    }
    ops.build_operator_enqueue(
        live_torch,
        {
            "builder": "recurrent_gated_delta_rule",
            "dtype": "bf16",
            "shape": {"tokens": 2, "v_heads": 48, "head_dim": 128},
        },
        ctx_fla,
    )()
    f_args, f_kw = fla_calls[0]
    assert f_args[0].shape == (2, 48, 128)
    assert f_args[3].shape == (2, 48, 128, 128) and f_args[3].dtype == _DT_FP16
    assert f_kw["actual_seq_lengths"].values == [0, 1, 1]
    assert ctx_fla["_actual_shape"]["heads"] == 48
    assert ctx_fla["_actual_shape"]["v_heads"] == 48
    assert ctx_fla["_actual_shape"]["state_dtype"] == "fp16"


def test_chunk_gdn_chunk_kda_and_subops_honor_real_heads_and_fp32_state() -> None:
    """chunk_gated_delta_rule, chunk_kda_fwd, fused_recurrent_kda, and sub-ops preserve real heads & FP32 state."""
    # 1. chunk_gated_delta_rule defaults to FP32 state and real heads from 3D strides (H=32)
    stub_torch = _StubTorch()
    ctx = _make_context(stub_torch, arch="A5")
    ctx["_actual_shape"] = {}
    ops.build_operator_enqueue(
        stub_torch,
        {
            "builder": "chunk_gated_delta_rule",
            "dtype": "bf16",
            "shape": {"tokens": 64, "width": 4096},
            "strides": {"input": [4096, 128, 1]},
        },
        ctx,
    )()
    _n, c_args, c_kw = [c for c in stub_torch.calls if c[0] == "npu_chunk_gated_delta_rule"][-1]
    assert c_args[0].shape == (64, 32, 128)
    assert c_kw["initial_state"].shape == (1, 32, 128, 128)
    assert c_kw["initial_state"].dtype == _DT_FP32
    assert ctx["_actual_shape"]["heads"] == 32
    assert ctx["_actual_shape"]["state_dtype"] == "fp32"
    assert ctx["_actual_shape"]["actual_executed_shape"] == [64, 32, 128]

    # 2. chunk_kda_fwd defaults to FP32 state and updates working_set_bytes with dtypes["state"]
    kda_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _chunk_kda(*a: Any, **kw: Any) -> Any:
        kda_calls.append((a, kw))
        return a[0]

    _chunk_kda.__module__ = "fla_npu.ops.ascendc"
    live_torch = _live_like_torch()
    kda_case = {
        "builder": "chunk_kda_fwd",
        "dtype": "bf16",
        "shape": {"tokens": 1, "width": 128},
        "strides": {"input": [256 * 32 * 128, 32 * 128, 128, 1]},
    }
    kda_ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {
            "cann_ops_transformer": None,
            "fla_npu.ops.ascendc": types.SimpleNamespace(npu_chunk_kda_fwd=_chunk_kda),
        },
        "_actual_shape": {},
    }
    ops.build_operator_enqueue(live_torch, kda_case, kda_ctx)()
    ka, kkw = kda_calls[0]
    assert ka[0].shape == (1, 256, 32, 128)
    assert kkw["initial_state"].shape == (1, 32, 128, 128)
    assert kkw["initial_state"].dtype == _DT_FP32
    assert kda_ctx["_actual_shape"]["heads"] == 32
    assert kda_ctx["_actual_shape"]["state_dtype"] == "fp32"
    ws_fp32 = chunk_kda_working_set_bytes(kda_case)
    ws_bf16 = chunk_kda_working_set_bytes({**kda_case, "canonical_key": {"dtypes": {"state": "bf16"}}})
    assert ws_fp32 - ws_bf16 == 32 * 128 * 128 * 2

    # 3. kda_triangular_solve recovers 4D BSND (T=512, H=32) and 3D (H=48) without collapsing to 8
    tri_calls: list[tuple[Any, dict[str, Any]]] = []
    fla_mod = types.SimpleNamespace(
        npu_solve_tri=lambda mat, **kw: (tri_calls.append((mat.shape, kw)), mat)[1],
    )
    tri_ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {
            "cann_ops_transformer": None,
            "fla_npu.ops.ascendc": fla_mod,
        },
        "_actual_shape": {},
    }
    ops.build_operator_enqueue(
        live_torch,
        {
            "builder": "kda_triangular_solve",
            "dtype": "bf16",
            "shape": {"tokens": 1, "width": 64},
            "strides": {"input": [512 * 32 * 64, 32 * 64, 64, 1]},
        },
        tri_ctx,
    )()
    assert tri_calls[-1][0] == (1, 512, 32, 64)
    assert tri_ctx["_actual_shape"]["heads"] == 32
    assert tri_ctx["_actual_shape"]["actual_executed_shape"] == [1, 512, 32, 64]

    # 4. fused_gdn_gating recovers 3D [T*H, H, 1] and 2D [H, 1] strides and fails closed on v2 missing heads
    gating_calls: list[tuple[Any, ...]] = []
    gating_mod = types.SimpleNamespace(
        fused_gdn_gating_patch=lambda alog, a, b, dtb: (
            gating_calls.append((alog.shape, a.shape, b.shape, dtb.shape)),
            (a, b),
        )[1]
    )
    triton_noop = types.SimpleNamespace(init_device_properties_triton=lambda: None)
    g_ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {
            "cann_ops_transformer": None,
            "vllm_ascend.ops.triton.fused_gdn_gating": gating_mod,
            "vllm_ascend.ops.triton.triton_utils": triton_noop,
        },
        "_actual_shape": {},
    }
    ops.build_operator_enqueue(
        live_torch,
        {
            "builder": "fused_gdn_gating",
            "dtype": "bf16",
            "shape": {"tokens": 64, "width": 1},
            "strides": {"input": [48, 1]},
        },
        g_ctx,
    )()
    assert gating_calls[-1] == ((48,), (64, 48), (64, 48), (48,))
    assert g_ctx["_actual_shape"]["heads"] == 48
    assert g_ctx["_actual_shape"]["actual_executed_shape"] == [64, 48]

    with pytest.raises(ProfilerUsageError, match="bench_recurrent_heads_unresolved"):
        ops.build_operator_enqueue(
            live_torch,
            {
                "builder": "fused_gdn_gating",
                "dtype": "bf16",
                "canonical_key": {"bench_builder": "fused_gdn_gating"},
                "shape": {"tokens": 64},
            },
            g_ctx,
        )


def test_ssm_state_scatter_and_gather_preserve_4d_3d_shapes_and_fp32_state() -> None:
    """Fix 134x collapse: ssm_state_scatter & ssm_state_gather allocate 4D/3D FP32 state and fail closed on v2."""
    gather_calls: list[tuple[Any, ...]] = []
    scatter_calls: list[tuple[Any, ...]] = []

    def _gather(pool: Any, idx: Any, has_init: Any) -> Any:
        gather_calls.append((pool.shape, pool.dtype, idx.shape, has_init.shape))
        return pool

    def _scatter(pool: Any, idx: Any, src: Any) -> None:
        scatter_calls.append((pool.shape, pool.dtype, idx.shape, src.shape, src.dtype))
        return None  # Real scatter_ssm_states_ mutates pool in-place and returns None

    state_mod = types.SimpleNamespace(
        gather_ssm_states=_gather,
        scatter_ssm_states_=_scatter,
    )
    torch = _live_like_torch()

    # 1. ssm_state_scatter with 4D state strides [32*128*128, 128*128, 128, 1] -> 4D FP32 state!
    triton_noop = types.SimpleNamespace(init_device_properties_triton=lambda: None)
    ctx_sc = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {
            "cann_ops_transformer": None,
            "vllm_ascend.ops.triton.mamba.state_index": state_mod,
            "vllm_ascend.ops.triton.triton_utils": triton_noop,
        },
        "_actual_shape": {},
        "_ring_arena": {},
    }
    sc_case = {
        "builder": "ssm_state_scatter",
        "dtype": "bf16",
        "cold_ring": True,
        "shape": {"tokens": 16, "width": 128},
        "strides": {"input": [32 * 128 * 128, 128 * 128, 128, 1]},
    }
    out_sc = ops.build_operator_enqueue(torch, sc_case, ctx_sc)()
    assert out_sc is not None and out_sc.shape == (16, 32, 128, 128)
    assert scatter_calls[-1] == ((16, 32, 128, 128), _DT_FP32, (16,), (16, 32, 128, 128), _DT_FP32)
    act_sc = ctx_sc["_actual_shape"]
    assert act_sc["heads"] == 32 and act_sc["eff_heads"] == 32 and act_sc["head_dim"] == 128
    assert act_sc["state_dtype"] == "fp32"
    assert act_sc["actual_executed_shape"] == [16, 32, 128, 128]
    assert shape_evidence_problem(sc_case["shape"], act_sc) is None
    sc_fp32_touched = (16 + 16) * 32 * 128 * 128 * 4
    assert ctx_sc["_cold_coverage"]["touched_bytes"] % sc_fp32_touched == 0
    assert ctx_sc["_cold_coverage"]["touched_bytes"] >= ctx_sc["_cold_coverage"]["required_bytes"]

    # 2. Explicit dtypes["state"]="bf16" override on ssm_state_scatter halves per-call ring bytes.
    ctx_sc_bf16 = {**ctx_sc, "_actual_shape": {}}
    ops.build_operator_enqueue(
        torch,
        {**sc_case, "dtypes": {"state": "bf16"}},
        ctx_sc_bf16,
    )()
    assert scatter_calls[-1] == ((16, 32, 128, 128), _DT_BF16, (16,), (16, 32, 128, 128), _DT_BF16)
    assert ctx_sc_bf16["_actual_shape"]["state_dtype"] == "bf16"
    sc_bf16_touched = (16 + 16) * 32 * 128 * 128 * 2
    assert ctx_sc_bf16["_cold_coverage"]["touched_bytes"] % sc_bf16_touched == 0
    assert (ctx_sc_bf16["_cold_coverage"]["touched_bytes"] // sc_bf16_touched) > (
        ctx_sc["_cold_coverage"]["touched_bytes"] // sc_fp32_touched
    )

    # 3. ssm_state_gather with explicit v_heads=48, head_dim=128, state_len=64 -> 4D pool (64, 48, 128, 128)
    ctx_ga = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {
            "cann_ops_transformer": None,
            "vllm_ascend.ops.triton.mamba.state_index": state_mod,
            "vllm_ascend.ops.triton.triton_utils": triton_noop,
        },
        "_actual_shape": {},
    }
    ga_case = {
        "builder": "ssm_state_gather",
        "dtype": "bf16",
        "shape": {"tokens": 8, "v_heads": 48, "head_dim": 128, "state_len": 64},
    }
    ops.build_operator_enqueue(torch, ga_case, ctx_ga)()
    assert gather_calls[-1] == ((64, 48, 128, 128), _DT_FP32, (8,), (8,))
    assert ctx_ga["_actual_shape"]["heads"] == 48
    assert ctx_ga["_actual_shape"]["v_heads"] == 48
    assert ctx_ga["_actual_shape"]["state_dtype"] == "fp32"
    assert ctx_ga["_actual_shape"]["pool_shape"] == [64, 48, 128, 128]
    assert ctx_ga["_actual_shape"]["actual_executed_shape"] == [8, 48, 128, 128]
    assert shape_evidence_problem(ga_case["shape"], ctx_ga["_actual_shape"]) is None

    # 4. 3D state strides [32*128, 128, 1] -> 3D (rows, 32, 128) FP32 state
    ctx_3d = {**ctx_ga, "_actual_shape": {}}
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "ssm_state_gather",
            "dtype": "bf16",
            "shape": {"tokens": 8, "width": 128},
            "strides": {"input": [32 * 128, 128, 1]},
        },
        ctx_3d,
    )()
    assert gather_calls[-1] == ((8, 32, 128), _DT_FP32, (8,), (8,))
    assert ctx_3d["_actual_shape"]["actual_executed_shape"] == [8, 32, 128]

    # 5. Fail closed on v2 canonical_key missing heads/strides or invalid 4D strides
    for bad_case in (
        {
            "builder": "ssm_state_scatter",
            "dtype": "bf16",
            "canonical_key": {"bench_builder": "ssm_state_scatter"},
            "shape": {"tokens": 16, "width": 128},
        },
        {
            "builder": "ssm_state_gather",
            "dtype": "bf16",
            "shape": {"tokens": 16, "width": 128},
            "strides": {"input": [1000, 128, 128, 1]},
        },
    ):
        with pytest.raises(ProfilerUsageError, match="bench_recurrent_heads_unresolved"):
            ops.build_operator_enqueue(torch, bad_case, {**ctx_ga, "_actual_shape": {}})


def test_indexed_recurrent_and_fla_npu_chunk_subops_real_heads_and_state_dtype() -> None:
    """Indexed recurrent GDN/KDA and all fla_npu chunk sub-ops execute real eff_heads & FP32 state contract."""
    calls: dict[str, list[tuple[tuple[Any, ...], dict[str, Any]]]] = {}

    def _rec(name: str, mod_name: str = "fla_npu.ops.ascendc") -> Any:
        def _fn(*args: Any, **kwargs: Any) -> Any:
            calls.setdefault(name, []).append((args, kwargs))
            return args[0] if args else None

        _fn.__name__ = name
        _fn.__module__ = mod_name
        return _fn

    fla_mod = types.SimpleNamespace(
        npu_recurrent_gated_delta_rule=_rec("npu_recurrent_gated_delta_rule"),
        npu_chunk_gated_delta_rule_fwd_prepare=_rec("npu_chunk_gated_delta_rule_fwd_prepare"),
        npu_chunk_fwd_h=_rec("npu_chunk_fwd_h"),
        npu_chunk_fwd_o=_rec("npu_chunk_fwd_o"),
        npu_chunk_kda_fwd_prepare=_rec("npu_chunk_kda_fwd_prepare"),
        npu_chunk_kda_fwd_finalize=_rec("npu_chunk_kda_fwd_finalize"),
        npu_recompute_w_u_fwd=_rec("npu_recompute_w_u_fwd"),
    )
    kda_mod = types.SimpleNamespace(
        fused_recurrent_kda=_rec("fused_recurrent_kda", "vllm_ascend.ops.triton.kda"),
    )
    triton_noop = types.SimpleNamespace(init_device_properties_triton=lambda: None)
    torch = _live_like_torch()
    base_ctx = {
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "extra_modules": {
            "cann_ops_transformer": None,
            "fla_npu.ops.ascendc": fla_mod,
            "vllm_ascend.ops.triton.kda": kda_mod,
            "vllm_ascend.ops.triton.triton_utils": triton_noop,
        },
        "_actual_shape": {},
    }

    # 1. Indexed recurrent_gated_delta_rule with v_heads=48 -> FP32 state by default
    ctx_idx = {**base_ctx, "_actual_shape": {}}
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "recurrent_gated_delta_rule",
            "dtype": "bf16",
            "shape": {"tokens": 8, "sequences": 2, "q_len": 4, "state_len": 16, "v_heads": 48, "head_dim": 128},
        },
        ctx_idx,
    )()
    idx_args, _idx_kw = calls["npu_recurrent_gated_delta_rule"][-1]
    assert idx_args[0].shape == (8, 48, 128)
    assert idx_args[3].shape == (16, 48, 128, 128) and idx_args[3].dtype == _DT_FP32
    assert ctx_idx["_actual_shape"]["heads"] == 48
    assert ctx_idx["_actual_shape"]["state_dtype"] == "fp32"
    assert ctx_idx["_actual_shape"]["actual_executed_shape"] == [8, 48, 128]

    # 2. Indexed fused_recurrent_kda with dtypes["state"]="bf16" override
    ctx_kda = {**base_ctx, "_actual_shape": {}}
    ops.build_operator_enqueue(
        torch,
        {
            "builder": "fused_recurrent_kda",
            "dtype": "bf16",
            "dtypes": {"state": "bf16"},
            "shape": {"tokens": 8, "sequences": 2, "q_len": 4, "state_len": 16, "num_heads": 32, "head_dim": 128},
        },
        ctx_kda,
    )()
    kda_args, kda_kw = calls["fused_recurrent_kda"][-1]
    assert kda_args[0].shape == (1, 8, 32, 128)
    assert kda_kw["initial_state"].shape == (16, 32, 128, 128) and kda_kw["initial_state"].dtype == _DT_BF16
    assert ctx_kda["_actual_shape"]["heads"] == 32
    assert ctx_kda["_actual_shape"]["state_dtype"] == "bf16"

    # 3. All 6 fla_npu chunk sub-ops with 4D BSND strides [256*48*128, 48*128, 128, 1] -> eff_tokens=256, eff_heads=48
    s_bsnd = {"input": [256 * 48 * 128, 48 * 128, 128, 1]}
    for builder, fn_name, expected_shape in (
        ("chunk_gdn_fwd_prepare", "npu_chunk_gated_delta_rule_fwd_prepare", (1, 256, 48, 128)),
        ("chunk_gdn_fwd_h", "npu_chunk_fwd_h", (1, 48, 256, 128)),
        ("chunk_gdn_fwd_o", "npu_chunk_fwd_o", (1, 48, 256, 128)),
        ("kda_chunk_products", "npu_chunk_kda_fwd_prepare", (1, 256, 48, 128)),
        ("kda_chunk_output", "npu_chunk_kda_fwd_finalize", (1, 48, 256, 128)),
        ("kda_wy_transform", "npu_recompute_w_u_fwd", (1, 256, 48, 128)),
    ):
        sub_ctx = {**base_ctx, "_actual_shape": {}}
        ops.build_operator_enqueue(
            torch,
            {"builder": builder, "dtype": "bf16", "shape": {"tokens": 1, "width": 128}, "strides": s_bsnd},
            sub_ctx,
        )()
        sub_args, _ = calls[fn_name][-1]
        assert sub_args[0].shape == expected_shape, (builder, sub_args[0].shape)
        assert sub_ctx["_actual_shape"]["heads"] == 48
        assert sub_ctx["_actual_shape"]["actual_executed_shape"] == list(expected_shape)
