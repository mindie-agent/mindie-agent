# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C unit tests for Norm/Quant/MoE/Comm bench operator builder fixes.

[Role]
  Verify all Stage 5C Phase 2A root-cause fixes across ``operators_norm_quant.py``,
  ``operators_moe_comm.py`` and ``operators_common.py`` against real A3/A5 CANN 9.3.0
  contracts: P1 (A3 rms_norm_quant), P3 (W4A8/W4A16 grouped_matmul), P4 (e>128 3D
  grouped_matmul), P5 (all_to_all_single dim0 alignment), P7 (moe_gating_topk_hash),
  P8 (MC2 bs<=512 factoring), P11 (A3 layer_norm aclnn), P15 (swiglu_dynamic_quant),
  P17 (QuantMatmulV5 act_scale/weight_scale), MC2 v3 A5 alias, MC2 byte-only
  alignment, fp4_e2m1 A5 transport, l2_norm FLA/Triton discovery, and situ_activation
  A3/A5 kernel dispatch.

[Invariants]
  * Pure CPU in-memory execution with deterministic fakes; zero live NPU access.
  * Every builder honors ``shape_evidence_problem(requested, actual) is None``.

[Timeouts & Locks]
  Runs in < 2 s with no sleeps, locks, threads, or network calls.

[Side-Effect Policy]
  Allocates lightweight in-memory Python objects only; writes no files.
"""

from __future__ import annotations

import ast
import math
import types
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.profiler.bench import BenchUnmodeledOperatorError
from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench.operators_common import (
    element_bytes,
    shape_evidence_problem,
    shape_of,
    validate_dtype_for_arch,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError

REPO_ROOT = Path(__file__).resolve().parents[2]


class _Dtype:
    def __init__(self, name: str, nbytes: int, *, is_floating_point: bool = True) -> None:
        self.name = name
        self.nbytes = nbytes
        self.is_floating_point = is_floating_point

    def __str__(self) -> str:
        return f"torch.{self.name}"

    def __repr__(self) -> str:
        return f"torch.{self.name}"


_DT_BF16 = _Dtype("bfloat16", 2, is_floating_point=True)
_DT_FP16 = _Dtype("float16", 2, is_floating_point=True)
_DT_FP32 = _Dtype("float32", 4, is_floating_point=True)
_DT_INT8 = _Dtype("int8", 1, is_floating_point=False)
_DT_UINT8 = _Dtype("uint8", 1, is_floating_point=False)
_DT_INT32 = _Dtype("int32", 4, is_floating_point=False)
_DT_INT64 = _Dtype("int64", 8, is_floating_point=False)
_DT_BOOL = _Dtype("bool", 1, is_floating_point=False)


class _Tensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: Any,
        device: str = "npu:0",
        offset: int = 0,
        contiguous: bool = True,
        values: Any = None,
    ) -> None:
        self.shape = tuple(int(x) for x in shape)
        self.dtype = dtype
        self.device = str(device)
        self._offset = int(offset)
        self._contiguous = bool(contiguous)
        self.values = values

    def numel(self) -> int:
        return max(1, math.prod(self.shape)) if self.shape else 1

    def size(self, dim: int | None = None) -> Any:
        return self.shape if dim is None else self.shape[dim]

    def dim(self) -> int:
        return len(self.shape)

    def storage_offset(self) -> int:
        return self._offset

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self) -> _Tensor:
        return _Tensor(self.shape, dtype=self.dtype, device=self.device, offset=0, contiguous=True)

    def clone(self) -> _Tensor:
        return _Tensor(self.shape, dtype=self.dtype, device=self.device, offset=0, contiguous=True)

    def view(self, *dims: Any) -> _Tensor:
        target = dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims
        return _Tensor(tuple(int(d) for d in target), dtype=self.dtype, device=self.device)

    def unsqueeze(self, dim: int = 0) -> _Tensor:
        dims = list(self.shape)
        dims.insert(len(dims) if dim == -1 else dim, 1)
        return _Tensor(tuple(dims), dtype=self.dtype, device=self.device)

    def expand(self, *dims: int) -> _Tensor:
        return _Tensor(tuple(int(d) for d in dims), dtype=self.dtype, device=self.device, contiguous=False)

    def t(self) -> _Tensor:
        return _Tensor((self.shape[1], self.shape[0]), dtype=self.dtype, device=self.device, contiguous=False)


class _RecOps:
    def __init__(self, calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]]) -> None:
        self._calls = calls

    def __getattr__(self, name: str) -> Any:
        def _fn(*args: Any, **kwargs: Any) -> Any:
            self._calls.append((name, args, kwargs))
            if "format_cast" in name:
                w = args[0]
                return _Tensor(w.shape, dtype=w.dtype, device=w.device)
            if "int4pack" in name:
                w = args[0]
                return _Tensor((*w.shape[:-1], max(1, w.shape[-1] // 8)), dtype=_DT_INT32, device=w.device)
            if "dispatch" in name:
                tok = kwargs["x"].shape[0]
                hid = kwargs["x"].shape[-1]
                top_k = kwargs["expert_ids"].shape[-1]
                t = _Tensor((tok * top_k, hid), dtype=_DT_BF16)
                ai = _Tensor((tok * top_k,), dtype=_DT_INT32, values="assist")
                ec = _Tensor((kwargs["moe_expert_num"],), dtype=_DT_INT32, values="ep_cnt")
                sc = _Tensor((tok * top_k,), dtype=_DT_FP32, values="scales")
                return (t, sc, ai, ec, ec, ec, sc)
            return _Tensor((4, 8), dtype=_DT_BF16)

        _fn.__name__ = name
        return _fn


class _FakeTorch:
    bfloat16 = _DT_BF16
    float16 = _DT_FP16
    float32 = _DT_FP32
    int8 = _DT_INT8
    uint8 = _DT_UINT8
    int32 = _DT_INT32
    int64 = _DT_INT64
    bool = _DT_BOOL

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        rec = _RecOps(self.calls)
        self.npu = rec
        self.nn = types.SimpleNamespace(functional=rec)
        self.ops = types.SimpleNamespace(npu=rec, _C_ascend=types.SimpleNamespace())
        self.distributed = types.SimpleNamespace(
            is_initialized=lambda: True,
            get_rank=lambda group=None: getattr(group, "rank", 0),
            get_world_size=lambda group=None: getattr(group, "world_size", 8),
            all_to_all_single=lambda *a, **k: self.calls.append(("all_to_all_single", a, k)),
        )

    def device(self, spec: str) -> str:
        return str(spec)

    def _alloc(self, *dims: Any, dtype: Any = _DT_BF16, device: str = "npu:0") -> _Tensor:
        shape = dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims
        return _Tensor(tuple(int(d) for d in shape), dtype=dtype, device=device)

    zeros = _alloc
    ones = _alloc
    empty = _alloc

    def tensor(self, data: Any, *, dtype: Any = _DT_INT64, device: str = "npu:0") -> _Tensor:
        if isinstance(data, list) and data and isinstance(data[0], list):
            shape = (len(data), len(data[0]))
        elif isinstance(data, list):
            shape = (len(data),)
        else:
            shape = (1,)
        return _Tensor(shape, dtype=dtype, device=device, values=data)

    def arange(self, n: int, *, dtype: Any = _DT_INT32, device: str = "npu:0") -> _Tensor:
        return _Tensor((int(n),), dtype=dtype, device=device)


class _FakeGroup:
    def __init__(self, world_size: int = 8, rank: int = 0) -> None:
        self.world_size = world_size
        self.rank = rank

    def _get_backend(self, _dev: Any = None) -> Any:
        return types.SimpleNamespace(get_hccl_comm_name=lambda r: f"hccl_ep_{r}")


def _ctx(torch: _FakeTorch, *, arch: str = "A3", group_size: int = 8) -> dict[str, Any]:
    grp = _FakeGroup(world_size=group_size, rank=0)
    ranks = list(range(group_size))
    sig = ",".join(str(r) for r in ranks)
    return {
        "torch_npu": torch.npu,
        "device": {"ordinal": 0},
        "soc_arch": arch,
        "group": grp,
        "groups": {
            "ep": grp,
            f"ep:{group_size}": grp,
            f"ep@{sig}": grp,
            "tp": grp,
            f"tp:{group_size}": grp,
            f"tp@{sig}": grp,
            f"group@{sig}": grp,
        },
        "dist": torch.distributed,
        "_actual_shape": {},
    }


def test_p1_a3_rms_norm_quant_scale_dtype_and_dynamic_dispatch() -> None:
    # A3 static npu_rms_norm_quant must match scale.dtype == x.dtype (bf16/fp16) and offset == int8
    for dt_name, exp_scale_dt in (("bf16", _DT_BF16), ("fp16", _DT_FP16)):
        calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        a3_npu = types.SimpleNamespace(
            npu_rms_norm_quant=lambda *a, _c=calls, **k: (_c.append(("npu_rms_norm_quant", a, k)), a[0])[1]
        )
        a3_npu.npu_rms_norm_quant.__name__ = "npu_rms_norm_quant"
        t = _FakeTorch()
        t.npu = a3_npu
        t.ops = types.SimpleNamespace(npu=a3_npu, _C_ascend=types.SimpleNamespace())
        ctx = {"torch_npu": a3_npu, "device": {"ordinal": 0}, "soc_arch": "A3", "_actual_shape": {}}
        ops.build_operator_enqueue(
            t, {"builder": "rms_norm_quant", "dtype": dt_name, "shape": {"tokens": 8, "width": 512}}, ctx
        )()
        _name, args, _kw = calls[-1]
        assert args[3].shape == (1,) and args[3].dtype == exp_scale_dt
        assert args[4].shape == (1,) and args[4].dtype == _DT_INT8

    # A5 static npu_rms_norm_quant retains fp32 scale + int32 offset
    t5 = _FakeTorch()
    c5 = _ctx(t5, arch="A5")
    ops.build_operator_enqueue(
        t5, {"builder": "rms_norm_quant", "dtype": "bf16", "shape": {"tokens": 8, "width": 512}}, c5
    )()
    _n, a5_args, _kw = [c for c in t5.calls if c[0] == "npu_rms_norm_quant"][-1]
    assert a5_args[3].dtype == _DT_FP32 and a5_args[4].dtype == _DT_INT32

    # A3 dynamic _C_ascend.npu_rms_norm_dynamic_quant takes (x, gamma, epsilon=eps) without invalid dst_type
    dyn_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _dyn_op(x: Any, gamma: Any, *, epsilon: float = 1e-6) -> Any:
        dyn_calls.append(((x, gamma), {"epsilon": epsilon}))
        return (x, gamma)

    _dyn_op.__name__ = "npu_rms_norm_dynamic_quant"
    t3 = _FakeTorch()
    t3.ops = types.SimpleNamespace(
        npu=types.SimpleNamespace(npu_rms_norm_quant=lambda *a, **k: a[0]),
        _C_ascend=types.SimpleNamespace(npu_rms_norm_dynamic_quant=_dyn_op),
    )
    t3.npu = t3.ops.npu
    c3 = {"torch_npu": t3.npu, "device": {"ordinal": 0}, "soc_arch": "A3", "_actual_shape": {}}
    ops.build_operator_enqueue(
        t3, {"builder": "rms_norm_quant", "dtype": "bf16", "shape": {"tokens": 88, "width": 3584}}, c3
    )()
    assert len(dyn_calls) == 1
    assert dyn_calls[0][0][0].shape == (88, 3584)
    assert set(dyn_calls[0][1]) == {"epsilon"}


def test_p3_w4a16_and_w4a8_grouped_matmul_on_a3_and_a5() -> None:
    # W4A16 on A3 and A5: 3D ND int32 [E, K, N//8], bf16 x, antiquant_scale/offset, zero NZ cast
    for arch in ("A3", "A5"):
        t = _FakeTorch()
        ctx = _ctx(t, arch=arch)
        case = {
            "builder": "grouped_matmul",
            "dtype": "bf16",
            "dtypes": {"input": "bf16", "output": "bf16", "weight": "int4", "weight_scale": "bf16"},
            "weight_dtype": "int4",
            "layout": "int4_group32_packed",
            "quant_meta": {"weight_block": [1, 32]},
            "shape": {"m": 24, "n": 4096, "k": 2048, "e": 12},
        }
        ops.build_operator_enqueue(t, case, ctx)()
        assert not [c for c in t.calls if c[0] == "npu_format_cast"]
        _n, args, kw = [c for c in t.calls if c[0] == "npu_grouped_matmul"][-1]
        assert args[0][0].dtype == _DT_BF16 and args[0][0].shape == (24, 2048)
        assert len(args[1]) == 1 and args[1][0].dtype == _DT_INT32 and args[1][0].shape == (12, 2048, 512)
        assert kw["antiquant_scale"][0].shape == (12, 64, 4096) and kw["antiquant_scale"][0].dtype == _DT_BF16
        assert kw["antiquant_offset"][0].shape == (12, 64, 4096) and kw["antiquant_offset"][0].dtype == _DT_BF16
        assert "scale" not in kw
        assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None

    # W4A8 on A3: 2D int4pack -> 3D [E, K, N//8], int64 scale [E, 1, N], bias=None
    t_a3 = _FakeTorch()
    c_a3 = _ctx(t_a3, arch="A3")
    w4a8_case = {
        "builder": "grouped_matmul",
        "dtype": "int8",
        "dtypes": {"act_scale": "fp32", "input": "int8", "output": "bf16", "weight": "int4", "weight_scale": "fp32"},
        "weight_dtype": "int4",
        "layout": "int4_packed_per_channel",
        "quant_meta": {"weight_block": [1, 1]},
        "shape": {"m": 16, "n": 2048, "k": 2048, "e": 24},
    }
    ops.build_operator_enqueue(t_a3, w4a8_case, c_a3)()
    pack_calls = [c for c in t_a3.calls if c[0] == "npu_convert_weight_to_int4pack"]
    assert pack_calls and pack_calls[-1][1][0].shape == (2048, 2048)
    _n, a3_args, a3_kw = [c for c in t_a3.calls if c[0] == "npu_grouped_matmul"][-1]
    assert a3_args[0][0].dtype == _DT_INT8 and a3_args[1][0].shape == (24, 2048, 256)
    assert a3_kw["scale"][0].shape == (24, 1, 2048) and a3_kw["scale"][0].dtype == _DT_INT64
    assert a3_kw["per_token_scale"][0].shape == (16,) and a3_kw["bias"] is None

    # W4A8 on A5: S8S4 requires groupSize=256 (scale [E, K//256, N]) and non-null fp32 bias [E, N]
    t_a5 = _FakeTorch()
    c_a5 = _ctx(t_a5, arch="A5")
    ops.build_operator_enqueue(t_a5, w4a8_case, c_a5)()
    _n, a5_args, a5_kw = [c for c in t_a5.calls if c[0] == "npu_grouped_matmul"][-1]
    assert a5_args[1][0].shape == (24, 2048, 256)
    assert a5_kw["scale"][0].shape == (24, 8, 2048) and a5_kw["scale"][0].dtype == _DT_INT64
    assert a5_kw["bias"] is not None and a5_kw["bias"][0].shape == (24, 2048) and a5_kw["bias"][0].dtype == _DT_FP32


def test_p4_grouped_matmul_experts_gt_128_uses_3d_stacked_tensor() -> None:
    for dt_name in ("int8", "bf16"):
        t = _FakeTorch()
        ctx = _ctx(t, arch="A3")
        case = {"builder": "grouped_matmul", "dtype": dt_name, "shape": {"m": 256, "n": 128, "k": 64, "e": 256}}
        ops.build_operator_enqueue(t, case, ctx)()
        _n, args, kw = [c for c in t.calls if c[0] == "npu_grouped_matmul"][-1]
        assert len(args[1]) == 1 and args[1][0].shape == (256, 64, 128)
        if dt_name == "int8":
            assert len(kw["scale"]) == 1 and kw["scale"][0].shape == (256, 128)
        assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None

    # grouped_matmul_swiglu_quant v2 path with e=256 also avoids >128 list
    t2 = _FakeTorch()
    c2 = _ctx(t2, arch="A3")
    sw_case = {"builder": "grouped_matmul_swiglu_quant", "dtype": "int8", "shape": {"m": 256, "n": 128, "k": 64, "e": 256}}
    ops.build_operator_enqueue(t2, sw_case, c2)()
    _n, sw_args, _sw_kw = [c for c in t2.calls if "swiglu_quant" in c[0]][-1]
    assert len(sw_args[1]) == 1 and sw_args[1][0].shape == (256, 64, 128)


def test_p5_all_to_all_single_requires_exact_peer_splits_and_records_actual_shape() -> None:
    t = _FakeTorch()
    ctx = _ctx(t, arch="A3", group_size=8)
    case = {
        "builder": "all_to_all", "dtype": "bf16", "group": "ep",
        "group_ranks": list(range(8)),
        "shape": {"bytes": 2056, "group_size": 8},
    }
    with pytest.raises(ProfilerUsageError, match="bench_all_to_all_bytes_indivisible"):
        ops.build_operator_enqueue(t, case, ctx)
    assert not t.calls

    case["shape"]["bytes"] = 2064
    ops.build_operator_enqueue(t, case, ctx)()
    _n, args, _kw = [c for c in t.calls if c[0] == "all_to_all_single"][-1]
    assert args[0].shape == (1032,) and args[1].shape == (1032,)
    assert args[0].shape[0] % 8 == 0
    assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None
    assert ctx["_actual_shape"]["bytes"] == 2064
    assert ctx["_actual_shape"]["actual_bytes"] == 2064
    assert ctx["_actual_shape"]["actual_executed_shape"] == [1032]


def test_p7_moe_gating_topk_hash_passes_upstream_c_ascend_abi() -> None:
    hash_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _hash_op(*args: Any, **kwargs: Any) -> Any:
        hash_calls.append((args, kwargs))
        return args[0]

    _hash_op.__name__ = "moe_gating_top_k_hash"
    t = _FakeTorch()
    bare_npu = types.SimpleNamespace()
    t.npu = bare_npu
    t.ops = types.SimpleNamespace(
        npu=bare_npu,
        _C_ascend=types.SimpleNamespace(moe_gating_top_k_hash=_hash_op),
    )
    for width in (3, 6):
        hash_calls.clear()
        ctx = {"torch_npu": bare_npu, "device": {"ordinal": 0}, "soc_arch": "A3", "_actual_shape": {}}
        case = {"builder": "moe_gating_topk_hash", "dtype": "fp32", "shape": {"tokens": 32, "width": width}}
        ops.build_operator_enqueue(t, case, ctx)()
        assert len(hash_calls) == 1
        args, kw = hash_calls[0]
        assert args[0].shape == (32, width) and args[0].dtype == _DT_FP32
        assert args[1] == width
        assert args[2].shape == (width,) and args[3].shape == (32,) and args[3].dtype == _DT_INT32
        assert kw["norm_type"] == 2 and kw["k_group"] == 1 and kw["group_count"] == 1
        assert kw["bias_vl"] is args[2]
        assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None


def test_p8_mc2_factors_large_rows_within_512_per_rank_limit() -> None:
    # A3 P8 mc2_combine: 5505024 B bf16 / (2*4096) = 672 rows > 512 -> bs=336, top_k=2
    t = _FakeTorch()
    ctx = _ctx(t, arch="A3", group_size=8)
    case = {
        "builder": "mc2_combine", "dtype": "bf16", "group": "ep",
        "group_ranks": list(range(8)),
        "strides": {"input": [4096, 1]},
        "shape": {"bytes": 5505024, "group_size": 8},
    }
    ops.build_operator_enqueue(t, case, ctx)()
    disp_kw = [c[2] for c in t.calls if c[0] == "npu_moe_distribute_dispatch_v2"][-1]
    comb_kw = [c[2] for c in t.calls if c[0] == "npu_moe_distribute_combine_v2"][-1]
    assert disp_kw["x"].shape == (336, 4096) and disp_kw["x"].shape[0] <= 512
    assert disp_kw["expert_ids"].shape == (336, 2)
    assert comb_kw["expert_ids"].shape == (336, 2)
    assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None
    assert ctx["_actual_shape"]["bytes"] == 5505024
    assert ctx["_actual_shape"]["actual_bytes"] == 5505024
    assert ctx["_actual_shape"]["actual_executed_shape"] == [336, 4096]
    assert ctx["_actual_shape"]["actual_top_k"] == 2

    # A3 P8 mc2_dispatch: 3684352 B int8 = 514 * 7168 -> bs=257 <= 512, top_k=2
    t2 = _FakeTorch()
    ctx2 = _ctx(t2, arch="A3", group_size=8)
    case2 = {
        "builder": "mc2_dispatch", "dtype": "int8", "group": "ep",
        "group_ranks": list(range(8)),
        "shape": {"bytes": 3684352, "group_size": 8},
    }
    ops.build_operator_enqueue(t2, case2, ctx2)()
    d2_kw = [c[2] for c in t2.calls if c[0] == "npu_moe_distribute_dispatch_v2"][-1]
    assert d2_kw["x"].shape == (257, 7168) and d2_kw["expert_ids"].shape == (257, 2)
    assert shape_evidence_problem(shape_of(case2), ctx2["_actual_shape"]) is None


def test_p11_a3_layer_norm_prefers_aclnn_over_aclop_layer_norm_eval() -> None:
    calls: list[str] = []
    t = _FakeTorch()
    t.layer_norm = lambda *a, **k: (calls.append("torch.layer_norm"), a[0])[1]
    t.npu = types.SimpleNamespace(
        npu_layer_norm_eval=lambda *a, **k: (calls.append("npu_layer_norm_eval"), a[0])[1]
    )
    t.ops = types.SimpleNamespace(npu=t.npu)
    for arch in ("A3", "A5"):
        calls.clear()
        ctx = {"torch_npu": t.npu, "device": {"ordinal": 0}, "soc_arch": arch, "_actual_shape": {}}
        ops.build_operator_enqueue(
            t, {"builder": "layer_norm", "dtype": "bf16", "shape": {"tokens": 16, "width": 256}}, ctx
        )()
        assert calls == ["torch.layer_norm"]


def test_p15_swiglu_dynamic_quant_passes_smooth_scales_and_quant_mode() -> None:
    t = _FakeTorch()
    ctx = _ctx(t, arch="A3")
    case = {"builder": "swiglu_dynamic_quant", "dtype": "bf16", "shape": {"tokens": 32, "width": 640}}
    ops.build_operator_enqueue(t, case, ctx)()
    _n, args, kw = [c for c in t.calls if c[0] == "npu_swiglu_quant"][-1]
    assert args[0].shape == (32, 1280) and args[0].dtype == _DT_BF16
    assert kw["smooth_scales"].shape == (640,) and kw["smooth_scales"].dtype == _DT_FP32
    assert kw["quant_mode"] == 1 and kw["dst_type"] == _DT_INT8
    assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None


def test_p17_quant_matmul_honors_dtypes_act_scale_and_bf16_weight_scale() -> None:
    t = _FakeTorch()
    ctx = _ctx(t, arch="A3")
    case = {
        "builder": "quant_matmul",
        "dtype": "int8",
        "dtypes": {
            "act_scale": "fp32", "input": "int8", "output": "bf16",
            "weight": "int8", "weight_scale": "bf16",
        },
        "layout": "int8_per_channel",
        "shape": {"m": 12, "k": 1536, "n": 65536},
    }
    ops.build_operator_enqueue(t, case, ctx)()
    _n, args, kw = [c for c in t.calls if c[0] == "npu_quant_matmul"][-1]
    assert args[0].shape == (12, 1536) and args[2].shape == (65536,) and args[2].dtype == _DT_BF16
    assert kw["pertoken_scale"].shape == (12,) and kw["pertoken_scale"].dtype == _DT_FP32
    assert kw["output_dtype"] == _DT_BF16
    assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None


def test_mc2_v3_aliases_v2_on_a5_only() -> None:
    calls: list[str] = []
    v2_npu = types.SimpleNamespace(
        npu_moe_distribute_dispatch_v2=lambda **k: (calls.append("dispatch_v2"), k["x"])[1],
        npu_moe_distribute_combine_v2=lambda **k: (calls.append("combine_v2"), k["expand_x"])[1],
    )
    v2_npu.npu_moe_distribute_dispatch_v2.__name__ = "npu_moe_distribute_dispatch_v2"
    v2_npu.npu_moe_distribute_combine_v2.__name__ = "npu_moe_distribute_combine_v2"
    t = _FakeTorch()
    t.npu = v2_npu
    t.ops = types.SimpleNamespace(npu=v2_npu, _C_ascend=types.SimpleNamespace())

    for builder, expected in (("mc2_dispatch_v3", "dispatch_v2"), ("mc2_combine_v3", "combine_v2")):
        calls.clear()
        ctx_a5 = _ctx(t, arch="A5", group_size=8)
        ctx_a5["torch_npu"] = v2_npu
        ops.build_operator_enqueue(
            t, {"builder": builder, "dtype": "bf16", "shape": {"tokens": 8, "width": 4096, "group_size": 8}}, ctx_a5
        )()
        assert expected in calls

        ctx_a3 = _ctx(t, arch="A3", group_size=8)
        ctx_a3["torch_npu"] = v2_npu
        with pytest.raises(BenchUnmodeledOperatorError):
            ops.build_operator_enqueue(
                t, {"builder": builder, "dtype": "bf16", "shape": {"tokens": 8, "width": 4096, "group_size": 8}}, ctx_a3
            )


@pytest.mark.parametrize("case", (
    {"builder": "mc2_dispatch", "dtype": "int8", "strides": {"input": [6144, 1]}, "shape": {"bytes": 14438, "group_size": 16}},
    {"builder": "mc2_dispatch", "dtype": "bf16", "strides": {"input": [4096, 1]}, "shape": {"bytes": 2048, "group_size": 2}},
    {"builder": "mc2_dispatch", "dtype": "int8", "shape": {"bytes": 230272, "group_size": 8}},
))
def test_mc2_exact_byte_only_cases_resolve_cleanly(case) -> None:
    t = _FakeTorch()
    ctx = _ctx(t, arch="A3", group_size=case["shape"]["group_size"])
    ops.build_operator_enqueue(t, case, ctx)()
    d_kw = [c[2] for c in t.calls if c[0] == "npu_moe_distribute_dispatch_v2"][-1]
    bs, width = d_kw["x"].shape
    assert 1 <= bs <= 512 and 1024 <= width <= 8192
    assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None
    assert ctx["_actual_shape"]["bytes"] == case["shape"]["bytes"]
    assert ctx["_actual_shape"]["actual_bytes"] == case["shape"]["bytes"]


@pytest.mark.parametrize("case", (
    {"builder": "mc2_dispatch", "dtype": "int8", "shape": {"bytes": 448, "group_size": 8}},
    {"builder": "mc2_dispatch", "dtype": "int8", "shape": {"bytes": 1008, "group_size": 8}},
    {"builder": "mc2_dispatch", "dtype": "bf16", "shape": {"bytes": 3, "group_size": 2}},
))
def test_mc2_byte_only_requests_that_need_padding_are_denied(case) -> None:
    t = _FakeTorch()
    ctx = _ctx(t, arch="A3", group_size=case["shape"]["group_size"])
    with pytest.raises(ProfilerUsageError, match="bench_mc2_bytes_unrepresentable"):
        ops.build_operator_enqueue(t, case, ctx)
    assert not t.calls


def test_fp4_e2m1_collective_transport_on_a5_and_gating_on_a3() -> None:
    assert element_bytes("fp4_e2m1") == 1
    t = _FakeTorch()
    ctx_a5 = _ctx(t, arch="A5", group_size=4)
    case = {
        "builder": "all_to_all", "dtype": "fp4_e2m1", "group": "ep",
        "group_ranks": [0, 1, 2, 3], "shape": {"bytes": 73531392, "group_size": 4},
    }
    ops.build_operator_enqueue(t, case, ctx_a5)()
    _n, args, _kw = [c for c in t.calls if c[0] == "all_to_all_single"][-1]
    assert args[0].dtype == _DT_UINT8 and args[0].shape == (73531392,)
    assert shape_evidence_problem(shape_of(case), ctx_a5["_actual_shape"]) is None

    validate_dtype_for_arch("fp4_e2m1", "A5")
    with pytest.raises(ProfilerUsageError, match="bench_native_fp8_unsupported_on_a3"):
        validate_dtype_for_arch("fp4_e2m1", "A3")


def test_l2_norm_and_situ_activation_a3_a5_kernel_bindings() -> None:
    # l2_norm resolves from vllm.third_party.flash_linear_attention.ops.l2norm and inits Triton props
    triton_inited: list[bool] = []
    l2_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _l2_fwd(x: Any, *, eps: float = 1e-6) -> Any:
        l2_calls.append(((x,), {"eps": eps}))
        return x

    _l2_fwd.__name__ = "l2norm_fwd"
    _l2_fwd.__module__ = "vllm.third_party.flash_linear_attention.ops.l2norm"
    t = _FakeTorch()
    bare_npu = types.SimpleNamespace()
    t.npu = bare_npu
    t.ops = types.SimpleNamespace(npu=bare_npu, _C_ascend=types.SimpleNamespace())
    l2_ctx = {
        "torch_npu": bare_npu,
        "device": {"ordinal": 0},
        "soc_arch": "A3",
        "_actual_shape": {},
        "extra_modules": {
            "vllm.third_party.flash_linear_attention.ops.l2norm": types.SimpleNamespace(l2norm_fwd=_l2_fwd),
            "vllm_ascend.ops.triton.triton_utils": types.SimpleNamespace(
                init_device_properties_triton=lambda: triton_inited.append(True)
            ),
        },
    }
    ops.build_operator_enqueue(t, {"builder": "l2_norm", "dtype": "bf16", "shape": {"tokens": 64, "width": 128}}, l2_ctx)()
    assert len(l2_calls) == 1 and l2_calls[0][0][0].shape == (64, 128)
    assert triton_inited == [True]

    # situ_activation: A3 -> _C_ascend.dequant_situ_quant(activate_left=True, quant_mode="dynamic")
    #                  A5 -> _C_ascend.situ_mx_quant(activate_left=True)
    situ_calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def _rec(tag: str):
        def _f(*a: Any, **k: Any) -> Any:
            situ_calls.append((tag, a, k))
            return a[0]
        _f.__name__ = tag
        return _f

    t_s = _FakeTorch()
    t_s.npu = bare_npu
    t_s.ops = types.SimpleNamespace(
        npu=bare_npu,
        _C_ascend=types.SimpleNamespace(
            dequant_situ_quant=_rec("dequant_situ_quant"),
            situ_mx_quant=_rec("situ_mx_quant"),
        ),
    )
    for arch, exp_tag, exp_kw in (
        ("A3", "dequant_situ_quant", {"activate_left": True, "quant_mode": "dynamic"}),
        ("A5", "situ_mx_quant", {"activate_left": True}),
    ):
        situ_calls.clear()
        s_ctx = {"torch_npu": bare_npu, "device": {"ordinal": 0}, "soc_arch": arch, "_actual_shape": {}}
        s_case = {"builder": "situ_activation", "dtype": "bf16", "shape": {"tokens": 16, "width": 1536}}
        ops.build_operator_enqueue(t_s, s_case, s_ctx)()
        assert len(situ_calls) == 1
        tag, args, kw = situ_calls[0]
        assert tag == exp_tag and args[0].shape == (16, 3072) and kw == exp_kw
        assert shape_evidence_problem(shape_of(s_case), s_ctx["_actual_shape"]) is None


def test_owned_modules_honor_zero_inspect_signature_and_nesting_depth_le_6() -> None:
    def _max_depth(node: ast.AST, depth: int = 0) -> int:
        best = depth
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            inc = 1 if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)) else 0
            best = max(best, _max_depth(child, depth + inc))
        return best

    for rel in (
        'mindie_agent/profiler/bench/operators_common.py',
        'mindie_agent/profiler/bench/operators_norm_quant.py',
        'mindie_agent/profiler/bench/operators_moe_comm.py',
    ):
        path = REPO_ROOT / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "signature":
                raise AssertionError(f"inspect.signature found in {rel}:{node.lineno}")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                d = _max_depth(node)
                assert d <= 6, f"{rel}:{node.name} nesting depth {d} > 6"
