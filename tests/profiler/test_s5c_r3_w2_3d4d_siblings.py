# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 5C R3 W2 regression tests for 3D/4D sibling operators and Slice ABI.

[Role]
  Verify that 3D/4D tensor shapes (explicit ``heads``/``head_dim``/``batch``
  or 3D/4D ``strides['input']`` / ``local_shape``) are preserved without
  collapsing to 2D across norm/activation/quant, RoPE/DCP/attention/indexer,
  and MoE/elementwise/collective builders, and verify authentic ``Slice``
  (``tensor_slice`` / ``aclnnSliceV2``) routing and execution for
  ``situ_*_slice`` and ``Slice`` without routing to ``aclnnClamp``.

[Invariants]
  * Pure CPU in-memory execution with deterministic stubs; zero live NPU use.
  * Every tested builder satisfies ``shape_evidence_problem(requested, actual) is None``
    and records exact ``actual_executed_shape``.

[Timeouts & Locks]
  Runs in < 2 s with no sleeps, locks, threads, or network calls.

[Side-Effect Policy]
  Allocates lightweight in-memory Python stubs only; writes no files.
"""

from __future__ import annotations

import math
import types
from typing import Any

import pytest

from mindie_agent.profiler.bench import operators as ops
from mindie_agent.profiler.bench.operators_common import (
    resolve_head_count,
    resolve_nd_shape,
    resolve_stride_dims,
    shape_evidence_problem,
    shape_of,
)
from tests.profiler.test_bench_builder_silicon_fixes import (
    _DT_BF16,
    _DT_FP32,
    _StubTensor,
    _StubTorch,
    _make_context,
)


def _fresh_ctx(torch: _StubTorch, *, arch: str = "A3", **extra: Any) -> dict[str, Any]:
    ctx = _make_context(torch, arch=arch)
    ctx["_actual_shape"] = {}
    ctx.update(extra)
    return ctx


def test_resolve_nd_shape_recovers_3d_and_4d_from_explicit_or_strides() -> None:
    # 3D explicit heads + head_dim (e.g., QK-Norm [256, 64, 128])
    c1 = {"shape": {"tokens": 256, "heads": 64, "head_dim": 128}}
    dims1, meta1 = resolve_nd_shape(c1)
    assert dims1 == (256, 64, 128)
    assert meta1["tokens"] == 256 and meta1["heads"] == 64 and meta1["head_dim"] == 128
    assert meta1["width"] == 128 and meta1["actual_executed_shape"] == [256, 64, 128]
    assert shape_evidence_problem(shape_of(c1), meta1) is None

    # 3D strides-only (legacy Sim export: tokens=256, width=128, strides=[8192, 128, 1])
    c2 = {"shape": {"tokens": 256, "width": 128}, "strides": {"input": [8192, 128, 1]}}
    dims2, meta2 = resolve_nd_shape(c2)
    assert dims2 == (256, 64, 128)
    assert meta2["heads"] == 64 and meta2["head_dim"] == 128
    assert meta2["actual_executed_shape"] == [256, 64, 128]
    assert shape_evidence_problem(shape_of(c2), meta2) is None

    # 4D strides-only (e.g., GDN L2-norm [1, 64, 16, 128])
    c3 = {
        "shape": {"tokens": 1, "width": 128},
        "canonical_key": {"strides": {"input": [131072, 2048, 128, 1]}},
    }
    assert resolve_stride_dims(c3) == (64, 16, 128)
    dims3, meta3 = resolve_nd_shape(c3)
    assert dims3 == (1, 64, 16, 128)
    assert meta3["heads"] == 16 and meta3["head_dim"] == 128
    assert meta3["actual_executed_shape"] == [1, 64, 16, 128]
    assert shape_evidence_problem(shape_of(c3), meta3) is None

    # 4D explicit batch + tokens + heads + head_dim
    c4 = {"shape": {"batch": 2, "tokens": 32, "heads": 16, "head_dim": 128}}
    dims4, meta4 = resolve_nd_shape(c4)
    assert dims4 == (2, 32, 16, 128)
    assert meta4["actual_executed_shape"] == [2, 32, 16, 128]
    assert resolve_head_count(c2, shape_of(c2)) == 64
    assert resolve_head_count(c3, shape_of(c3)) == 16


@pytest.mark.parametrize(
    ("builder", "kernel"),
    [
        ("rms_norm", "npu_rms_norm"),
        ("gemma_rms_norm", "npu_gemma_rms_norm"),
        ("add_rms_norm", "npu_add_rms_norm"),
        ("rms_norm_quant", "npu_rms_norm_dynamic_quant"),
        ("add_rms_norm_quant", "npu_add_rms_norm_dynamic_quant"),
        ("rms_norm_gated", "npu_rms_norm_gated"),
        ("l2_norm", "npu_l2_norm"),
    ],
)
def test_3d_norm_builders_preserve_full_heads_and_byte_footprint(builder: str, kernel: str) -> None:
    torch = _StubTorch()
    ctx = _fresh_ctx(torch, arch="A3")
    # Reproduces 85.8x rms_norm collapse: [256, 64, 128] must NOT collapse to [256, 128]
    case = {
        "builder": builder,
        "dtype": "bf16",
        "shape": {"tokens": 256, "heads": 64, "head_dim": 128},
        "strides": {"input": [8192, 128, 1]},
    }
    ops.build_operator_enqueue(torch, case, ctx)()
    match = [c for c in torch.calls if c[0] == kernel]
    assert match, (builder, [c[0] for c in torch.calls])
    _name, args, _kw = match[-1]
    assert args[0].shape == (256, 64, 128)
    if builder != "l2_norm":
        gamma = args[2] if builder in {"add_rms_norm", "add_rms_norm_quant"} else args[1]
        assert gamma.shape == (128,)
    actual = ctx["_actual_shape"]
    assert actual["tokens"] == 256 and actual["heads"] == 64 and actual["head_dim"] == 128
    assert actual["width"] == 128 and actual["actual_executed_shape"] == [256, 64, 128]
    assert shape_evidence_problem(shape_of(case), actual) is None


def test_3d_rms_norm_strides_only_and_4d_l2_norm_and_vllm_rms_norm_gated() -> None:
    # 1. Strides-only 3D rms_norm (tokens=128, width=128, strides=[8192, 128, 1] -> [128, 64, 128])
    t1 = _StubTorch()
    c1 = _fresh_ctx(t1, arch="A3")
    case1 = {
        "builder": "rms_norm",
        "dtype": "bf16",
        "shape": {"tokens": 128, "width": 128},
        "strides": {"input": [8192, 128, 1]},
    }
    ops.build_operator_enqueue(t1, case1, c1)()
    _n, args1, _ = [c for c in t1.calls if c[0] == "npu_rms_norm"][-1]
    assert args1[0].shape == (128, 64, 128)
    assert args1[1].shape == (128,)
    assert c1["_actual_shape"]["actual_executed_shape"] == [128, 64, 128]
    assert shape_evidence_problem(shape_of(case1), c1["_actual_shape"]) is None

    # 2. 4D l2_norm from GDN prefill [1, 64, 16, 128] via canonical_key strides
    t2 = _StubTorch()
    c2 = _fresh_ctx(t2, arch="A3")
    case2 = {
        "builder": "l2_norm",
        "dtype": "bf16",
        "shape": {"tokens": 1, "width": 128},
        "canonical_key": {"strides": {"input": [131072, 2048, 128, 1]}},
    }
    ops.build_operator_enqueue(t2, case2, c2)()
    _n, args2, _ = [c for c in t2.calls if c[0] == "npu_l2_norm"][-1]
    assert args2[0].shape == (1, 64, 16, 128)
    assert c2["_actual_shape"]["actual_executed_shape"] == [1, 64, 16, 128]
    assert shape_evidence_problem(shape_of(case2), c2["_actual_shape"]) is None

    # 3. vllm_ascend Triton rms_norm_gated must keep 3D [T, H, D] instead of forcing view(T, 1, D)
    gated_calls: list[tuple[Any, ...]] = []

    def _triton_gated(*a: Any, **k: Any) -> Any:
        gated_calls.append(a)
        return a[0]

    _triton_gated.__name__ = "rms_norm_gated"
    _triton_gated.__module__ = "vllm_ascend.ops.triton.kda.kda"
    t3 = _StubTorch()
    t3.npu = types.SimpleNamespace(synchronize=lambda: None)
    t3.ops = types.SimpleNamespace(npu=t3.npu, _C_ascend=types.SimpleNamespace())
    c3 = {
        "torch_npu": t3.npu,
        "device": {"ordinal": 0},
        "soc_arch": "A5",
        "_actual_shape": {},
        "extra_modules": {
            "vllm_ascend.ops.triton.kda.kda": types.SimpleNamespace(rms_norm_gated=_triton_gated)
        },
    }
    case3 = {"builder": "rms_norm_gated", "dtype": "bf16", "shape": {"tokens": 16, "heads": 16, "head_dim": 128}}
    ops.build_operator_enqueue(t3, case3, c3)()
    assert gated_calls[-1][0].shape == (16, 16, 128)
    assert gated_calls[-1][1].shape == (16, 16, 128)
    assert gated_calls[-1][2].shape == (128,)
    assert c3["_actual_shape"]["actual_executed_shape"] == [16, 16, 128]


@pytest.mark.parametrize(
    ("builder", "kernel", "expected_last_mult"),
    [
        ("layer_norm", "layer_norm", 1),
        ("swiglu", "npu_swiglu", 2),
        ("geglu", "npu_geglu", 2),
        ("situ_activation", "npu_situ", 2),
        ("silu_mul", "npu_swiglu", 1),
        ("gelu", "npu_gelu", 1),
        ("sigmoid", "npu_sigmoid", 1),
        ("softmax", "npu_softmax", 1),
        ("dynamic_quant", "npu_dynamic_quant", 1),
        ("swiglu_dynamic_quant", "npu_swiglu_quant", 2),
        ("dequant_swiglu_quant", "npu_dequant_swiglu_quant", 2),
        ("dequant_situ_quant", "npu_dequant_situ_quant", 2),
    ],
)
def test_3d_activation_and_quant_builders_preserve_3d_shape(
    builder: str, kernel: str, expected_last_mult: int
) -> None:
    torch = _StubTorch()
    ctx = _fresh_ctx(torch, arch="A3")
    case = {
        "builder": builder,
        "dtype": "bf16",
        "shape": {"tokens": 32, "heads": 8, "head_dim": 128},
    }
    ops.build_operator_enqueue(torch, case, ctx)()
    match = [c for c in torch.calls if c[0] == kernel]
    assert match, (builder, [c[0] for c in torch.calls])
    expected_shape = (32, 8, 128 * expected_last_mult)
    assert match[-1][1][0].shape == expected_shape
    assert ctx["_actual_shape"]["actual_executed_shape"] == list(expected_shape)
    assert ctx["_actual_shape"]["heads"] == 8
    assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None


def test_rotary_embedding_and_dcp_siblings_recover_3d_heads_and_bytes() -> None:
    # 1. rotary_embedding with strides-only 3D [T, H+KV_H=72, 64] must NOT default heads=1
    t1 = _StubTorch()
    c1 = _fresh_ctx(t1, arch="A3")
    rope_case = {
        "builder": "rotary_embedding",
        "dtype": "bf16",
        "shape": {"tokens": 64, "width": 64},
        "strides": {"input": [4608, 64, 1]},
    }
    ops.build_operator_enqueue(t1, rope_case, c1)()
    _n, r_args, _ = [c for c in t1.calls if c[0] == "npu_rotary_mul"][-1]
    assert r_args[0].shape == (1, 64, 72, 64)
    assert c1["_actual_shape"]["heads"] == 72
    assert c1["_actual_shape"]["actual_executed_shape"] == [1, 64, 72, 64]
    assert shape_evidence_problem(shape_of(rope_case), c1["_actual_shape"]) is None

    # 2. rotary_embedding with explicit num_heads + kv_heads + rope_dim (partial RoPE)
    t2 = _StubTorch()
    c2 = _fresh_ctx(t2, arch="A3")
    rope_partial = {
        "builder": "rotary_embedding",
        "op": "npu_apply_rotary_pos_emb",
        "dtype": "bf16",
        "shape": {"tokens": 32, "num_heads": 32, "kv_heads": 8, "head_dim": 128, "rope_dim": 64},
    }
    ops.build_operator_enqueue(t2, rope_partial, c2)()
    _n, rp_args, _ = [c for c in t2.calls if c[0] == "npu_apply_rotary_pos_emb"][-1]
    assert rp_args[0].shape == (1, 32, 32, 64)
    assert rp_args[1].shape == (1, 32, 8, 64)
    assert c2["_actual_shape"]["heads"] == 32
    assert c2["_actual_shape"]["actual_executed_shape"] == [1, 32, 32, 64]
    assert shape_evidence_problem(shape_of(rope_partial), c2["_actual_shape"]) is None

    # 3. dcp_output_pack with strides-only 3D [64, 32, 514] must recover heads=32 (not 1!)
    t3 = _StubTorch()
    c3 = _fresh_ctx(t3, arch="A3")
    dcp_out = {
        "builder": "dcp_output_pack",
        "dtype": "bf16",
        "shape": {"tokens": 64, "width": 514},
        "canonical_key": {"strides": {"input": [16448, 514, 1]}},
    }
    ops.build_operator_enqueue(t3, dcp_out, c3)()
    _n, do_args, _ = [c for c in t3.calls if c[0] == "npu_dcp_output_pack"][-1]
    assert do_args[0].shape == (64, 32, 514)
    assert do_args[1].shape == (64, 32, 1)
    assert c3["_actual_shape"]["heads"] == 32
    assert c3["_actual_shape"]["actual_executed_shape"] == [64, 32, 514]
    assert shape_evidence_problem(shape_of(dcp_out), c3["_actual_shape"]) is None

    # 4. dcp_lse_attention_merge with strides-only 3D [64, 32, 512] must recover heads=32 and match width=512
    t4 = _StubTorch()
    c4 = _fresh_ctx(t4, arch="A3")
    dcp_merge = {
        "builder": "dcp_lse_attention_merge",
        "dtype": "bf16",
        "shape": {"tokens": 64, "width": 512},
        "canonical_key": {"strides": {"input": [16384, 512, 1]}},
    }
    ops.build_operator_enqueue(t4, dcp_merge, c4)()
    _n, dm_args, _ = [c for c in t4.calls if c[0] == "npu_ring_attention_update"][-1]
    assert dm_args[0].shape == (64, 32, 512)
    assert c4["_actual_shape"]["heads"] == 32 and c4["_actual_shape"]["width"] == 512
    assert c4["_actual_shape"]["actual_executed_shape"] == [64, 32, 512]
    assert shape_evidence_problem(shape_of(dcp_merge), c4["_actual_shape"]) is None

    # 5. dcp_query_pack via _case_meta strides recovers heads=16
    t5 = _StubTorch()
    c5 = _fresh_ctx(t5, arch="A3", _case_meta={"strides": {"input": [9216, 576, 1]}})
    dcp_q = {"builder": "dcp_query_pack", "dtype": "bf16", "shape": {"tokens": 16, "width": 576}}
    ops.build_operator_enqueue(t5, dcp_q, c5)()
    _n, dq_args, _ = [c for c in t5.calls if c[0] == "npu_dcp_query_pack"][-1]
    assert dq_args[0].shape == (16, 16, 576)
    assert c5["_actual_shape"]["heads"] == 16
    assert c5["_actual_shape"]["actual_executed_shape"] == [16, 16, 576]
    assert shape_evidence_problem(shape_of(dcp_q), c5["_actual_shape"]) is None


def test_indexer_topk_scatter_index_cache_split_qkv_and_moe_muls_add_3d() -> None:
    # 1. indexer_topk with 3D router_group_topk [64, 8, 4] via strides
    t1 = _StubTorch()
    c1 = _fresh_ctx(t1, arch="A3")
    topk_case = {
        "builder": "indexer_topk",
        "dtype": "fp32",
        "shape": {"tokens": 64, "width": 4, "top_k": 2},
        "strides": {"input": [32, 4, 1]},
    }
    ops.build_operator_enqueue(t1, topk_case, c1)()
    _n, tk_args, _ = [c for c in t1.calls if c[0] == "npu_topk_v2"][-1]
    assert tk_args[0].shape == (64, 8, 4)
    assert c1["_actual_shape"]["actual_executed_shape"] == [64, 8, 4]
    assert shape_evidence_problem(shape_of(topk_case), c1["_actual_shape"]) is None

    # 2. scatter_index_cache with 3D [16, 4, 128]
    t2 = _StubTorch()
    c2 = _fresh_ctx(t2, arch="A3")
    sc_case = {
        "builder": "scatter_index_cache",
        "dtype": "bf16",
        "shape": {"tokens": 16, "heads": 4, "head_dim": 128, "kv_len": 128},
    }
    ops.build_operator_enqueue(t2, sc_case, c2)()
    _n, sc_args, _ = [c for c in t2.calls if c[0] == "npu_scatter_nd_update"][-1]
    assert sc_args[0].shape == (128, 4, 128) and sc_args[2].shape == (16, 4, 128)
    assert c2["_actual_shape"]["actual_executed_shape"] == [16, 4, 128]
    assert shape_evidence_problem(shape_of(sc_case), c2["_actual_shape"]) is None

    # 3. muls_add with 3D [32, 16, 128]
    t3 = _StubTorch()
    c3 = _fresh_ctx(t3, arch="A3")
    ma_case = {
        "builder": "muls_add",
        "dtype": "bf16",
        "shape": {"tokens": 32, "heads": 16, "head_dim": 128},
    }
    ops.build_operator_enqueue(t3, ma_case, c3)()
    _n, ma_args, _ = [c for c in t3.calls if c[0] in {"muls_add", "npu_muls_add"}][-1]
    assert ma_args[0].shape == (32, 16, 128) and ma_args[1].shape == (32, 16, 128)
    assert c3["_actual_shape"]["actual_executed_shape"] == [32, 16, 128]
    assert shape_evidence_problem(shape_of(ma_case), c3["_actual_shape"]) is None

    # 4. moe_gating_topk with 3D strides [16, 4, 64] -> [64, 64]
    t4 = _StubTorch()
    c4 = _fresh_ctx(t4, arch="A3")
    mg_case = {
        "builder": "moe_gating_topk",
        "dtype": "fp32",
        "shape": {"tokens": 16, "e": 64, "top_k": 8},
        "strides": {"input": [256, 64, 1]},
    }
    ops.build_operator_enqueue(t4, mg_case, c4)()
    _n, mg_args, _ = [c for c in t4.calls if c[0] == "npu_moe_gating_top_k_softmax"][-1]
    assert mg_args[0].shape == (64, 64)
    assert c4["_actual_shape"]["actual_executed_shape"] == [64, 64]
    assert shape_evidence_problem(shape_of(mg_case), c4["_actual_shape"]) is None

    # 5. split_qkv_rmsnorm_rope with 3D [16, 12, 128] does NOT collapse to [16, 128]
    t5 = _StubTorch()
    c5 = _fresh_ctx(t5, arch="A3")
    sq_case = {
        "builder": "split_qkv_rmsnorm_rope",
        "dtype": "bf16",
        "shape": {"tokens": 16, "heads": 12, "head_dim": 128},
    }
    ops.build_operator_enqueue(t5, sq_case, c5)()
    _n, sq_args, _ = [
        c for c in t5.calls if c[0] in {"split_qkv_rmsnorm_rope", "npu_split_qkv_rmsnorm_rope"}
    ][-1]
    assert sq_args[0].shape == (16, 1536)
    assert c5["_actual_shape"]["actual_executed_shape"] == [16, 1536]
    assert shape_evidence_problem(shape_of(sq_case), c5["_actual_shape"]) is None


def test_situ_slice_and_tensor_slice_routing_and_real_slice_execution() -> None:
    # Strict routing: situ_*_slice and Slice MUST route to ("tensor_slice", "aclnnSliceV2"), NEVER aclnnClamp
    for fam, rec, imp in (
        ("tensor_copy", "situ_gate_slice", "Slice"),
        ("tensor_copy", "situ_sig_slice", "Slice"),
        ("tensor_copy", "situ_up_slice", "Slice"),
        ("tensor_copy", "situ_gate_slice", "aclnnSliceV2"),
        ("slice", "tensor_slice", "aclnnSliceV2"),
        ("tensor_slice", "situ_up_slice", ""),
    ):
        builder, abi = ops.resolve_builder_strict(fam, rec, imp, ["fp32"])
        assert builder == "tensor_slice"
        assert abi == "aclnnSliceV2"
        assert "clamp" not in builder.lower() and "clamp" not in abi.lower()

    # Non-slice tensor_copy still routes to tensor_copy
    assert ops.resolve_builder_strict("tensor_copy", "qsa_fia_output_copy", "") == (
        "tensor_copy", "aclnnInplaceCopy"
    )

    # 1. Execution via torch_npu.npu_slice (2D situ_up_slice FP32: offset=width, size=[T, W])
    t1 = _StubTorch()
    c1 = _fresh_ctx(t1, arch="A3")
    up_case = {
        "family": "tensor_copy",
        "recipe": "situ_up_slice",
        "implementation": "Slice",
        "dtype": "fp32",
        "shape": {"tokens": 64, "width": 2048},
    }
    ops.build_operator_enqueue(t1, up_case, c1)()
    _n, s_args, _ = [c for c in t1.calls if c[0] == "npu_slice"][-1]
    assert s_args[0].shape == (64, 4096) and s_args[0].dtype == _DT_FP32
    assert s_args[1] == [0, 2048] and s_args[2] == [64, 2048]
    assert c1["_actual_shape"]["actual_executed_shape"] == [64, 2048]
    assert c1["_actual_shape"]["source_shape"] == [64, 4096]
    assert c1["_actual_shape"]["slice_offset"] == 2048
    assert shape_evidence_problem(shape_of(up_case), c1["_actual_shape"]) is None

    # 2. Execution via torch.slice_copy when npu_slice absent, with 3D shape [16, 8, 128]
    slice_calls: list[tuple[Any, ...]] = []
    bare_npu = types.SimpleNamespace(synchronize=lambda: None)
    t2 = _StubTorch()
    t2.npu = bare_npu
    t2.ops = types.SimpleNamespace(npu=bare_npu, _C_ascend=types.SimpleNamespace())
    t2.slice_copy = lambda x, dim, start, end: (
        slice_calls.append((x.shape, dim, start, end)),
        _StubTensor((*x.shape[:-1], end - start), dtype=x.dtype),
    )[1]
    c2 = {"torch_npu": bare_npu, "device": {"ordinal": 0}, "soc_arch": "A5", "_actual_shape": {}}
    s3d_case = {
        "builder": "tensor_slice",
        "recipe": "situ_gate_slice",
        "dtype": "bf16",
        "shape": {"tokens": 16, "heads": 8, "head_dim": 128},
    }
    ops.build_operator_enqueue(t2, s3d_case, c2)()
    assert slice_calls[-1] == ((16, 8, 256), 2, 0, 128)
    assert c2["_actual_shape"]["actual_executed_shape"] == [16, 8, 128]
    assert shape_evidence_problem(shape_of(s3d_case), c2["_actual_shape"]) is None
    assert "tensor_slice" in ops.BUILDER_SPECS
    assert ops.BUILDER_SPECS["tensor_slice"].upstream_abi == "aclnnSliceV2"
