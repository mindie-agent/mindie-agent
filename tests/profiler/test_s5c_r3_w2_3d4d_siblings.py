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
  (``tensor_slice`` / ``aclnnSliceV2``) routing and real execution for
  ``situ_*_slice`` and ``Slice`` without routing to ``aclnnClamp``.

[Invariants]
  * Pure-Python shape/routing contracts execute on CPU with zero mocks.
  * Hardware operator builder tests execute against real ``torch`` +
    ``torch_npu`` under ``@pytest.mark.live_npu`` covering every sibling
    operator builder without dropping cases.
  * Every tested builder satisfies ``shape_evidence_problem(requested, actual) is None``
    and records exact ``actual_executed_shape``.

[Timeouts & Locks]
  CPU tests run in < 1 s; live NPU tests execute directly on one visible die.

[Side-Effect Policy]
  Allocates tensors only on the assigned local NPU ordinal under ``live_npu``.
"""

from __future__ import annotations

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
from tests.profiler.live_npu_bench_support import admit_live_npu_context


def _live_ctx(**extra: Any) -> tuple[Any, dict[str, Any]]:
    torch, _torch_npu, ctx = admit_live_npu_context(l2_bytes=None)
    ctx["_actual_shape"] = {}
    ctx.update(extra)
    return torch, ctx


def _closure_vars(fn: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    queue = [fn]
    seen: set[int] = set()
    while queue:
        cur = queue.pop()
        if not callable(cur) or id(cur) in seen or not getattr(cur, "__code__", None):
            continue
        seen.add(id(cur))
        for name, cell in zip(cur.__code__.co_freevars, cur.__closure__ or (), strict=False):
            val = cell.cell_contents
            out.setdefault(name, val)
            if callable(val):
                queue.append(val)
    return out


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


def test_situ_slice_and_tensor_slice_routing_contracts() -> None:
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
    assert "tensor_slice" in ops.BUILDER_SPECS
    assert ops.BUILDER_SPECS["tensor_slice"].upstream_abi == "aclnnSliceV2"


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "builder",
    [
        "rms_norm",
        "gemma_rms_norm",
        "add_rms_norm",
        "rms_norm_quant",
        "add_rms_norm_quant",
        "rms_norm_gated",
        "l2_norm",
    ],
)
def test_3d_norm_builders_preserve_full_heads_and_byte_footprint(builder: str) -> None:
    torch, ctx = _live_ctx()
    # Reproduces 85.8x rms_norm collapse: [256, 64, 128] must NOT collapse to [256, 128]
    case = {
        "builder": builder,
        "dtype": "bf16",
        "shape": {"tokens": 256, "heads": 64, "head_dim": 128},
        "strides": {"input": [8192, 128, 1]},
    }
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    captured = _closure_vars(enqueue)
    assert tuple(captured["x_ring"][0].shape) == (256, 64, 128)
    if builder != "l2_norm":
        assert tuple(captured["w_ring"][0].shape) == (128,)
    if builder in {"add_rms_norm", "add_rms_norm_quant", "rms_norm_gated"}:
        assert tuple(captured["aux_ring"][0].shape) == (256, 64, 128)
    out = enqueue()
    torch.npu.synchronize()
    assert out is not None
    actual = ctx["_actual_shape"]
    assert actual["tokens"] == 256 and actual["heads"] == 64 and actual["head_dim"] == 128
    assert actual["width"] == 128 and actual["actual_executed_shape"] == [256, 64, 128]
    assert shape_evidence_problem(shape_of(case), actual) is None


@pytest.mark.live_npu
def test_3d_rms_norm_strides_only_and_4d_l2_norm_and_vllm_rms_norm_gated() -> None:
    # 1. Strides-only 3D rms_norm (tokens=128, width=128, strides=[8192, 128, 1] -> [128, 64, 128])
    torch, c1 = _live_ctx()
    case1 = {
        "builder": "rms_norm",
        "dtype": "bf16",
        "shape": {"tokens": 128, "width": 128},
        "strides": {"input": [8192, 128, 1]},
    }
    fn1 = ops.build_operator_enqueue(torch, case1, c1)
    cap1 = _closure_vars(fn1)
    assert tuple(cap1["x_ring"][0].shape) == (128, 64, 128)
    assert tuple(cap1["w_ring"][0].shape) == (128,)
    out1 = fn1()
    torch.npu.synchronize()
    assert out1 is not None
    assert c1["_actual_shape"]["actual_executed_shape"] == [128, 64, 128]
    assert shape_evidence_problem(shape_of(case1), c1["_actual_shape"]) is None

    # 2. 4D l2_norm from GDN prefill [1, 64, 16, 128] via canonical_key strides
    torch, c2 = _live_ctx()
    case2 = {
        "builder": "l2_norm",
        "dtype": "bf16",
        "shape": {"tokens": 1, "width": 128},
        "canonical_key": {"strides": {"input": [131072, 2048, 128, 1]}},
    }
    fn2 = ops.build_operator_enqueue(torch, case2, c2)
    cap2 = _closure_vars(fn2)
    assert tuple(cap2["x_ring"][0].shape) == (1, 64, 16, 128)
    out2 = fn2()
    torch.npu.synchronize()
    assert out2 is not None
    assert c2["_actual_shape"]["actual_executed_shape"] == [1, 64, 16, 128]
    assert shape_evidence_problem(shape_of(case2), c2["_actual_shape"]) is None

    # 3. Real rms_norm_gated keeps 3D [T, H, D] instead of collapsing heads
    torch, c3 = _live_ctx()
    case3 = {
        "builder": "rms_norm_gated",
        "dtype": "bf16",
        "shape": {"tokens": 16, "heads": 16, "head_dim": 128},
    }
    fn3 = ops.build_operator_enqueue(torch, case3, c3)
    cap3 = _closure_vars(fn3)
    assert tuple(cap3["x_ring"][0].shape) == (16, 16, 128)
    assert tuple(cap3["aux_ring"][0].shape) == (16, 16, 128)
    assert tuple(cap3["w_ring"][0].shape) == (128,)
    out3 = fn3()
    torch.npu.synchronize()
    assert out3 is not None
    assert c3["_actual_shape"]["actual_executed_shape"] == [16, 16, 128]
    assert shape_evidence_problem(shape_of(case3), c3["_actual_shape"]) is None


@pytest.mark.live_npu
@pytest.mark.parametrize(
    ("builder", "expected_last_mult"),
    [
        ("layer_norm", 1),
        ("swiglu", 2),
        ("geglu", 2),
        ("situ_activation", 2),
        ("silu_mul", 1),
        ("gelu", 1),
        ("sigmoid", 1),
        ("softmax", 1),
        ("dynamic_quant", 1),
        ("swiglu_dynamic_quant", 2),
        ("dequant_swiglu_quant", 2),
        ("dequant_situ_quant", 2),
    ],
)
def test_3d_activation_and_quant_builders_preserve_3d_shape(
    builder: str, expected_last_mult: int
) -> None:
    torch, ctx = _live_ctx()
    case = {
        "builder": builder,
        "dtype": "bf16",
        "shape": {"tokens": 32, "heads": 8, "head_dim": 128},
    }
    enqueue = ops.build_operator_enqueue(torch, case, ctx)
    expected_tuple = (32, 8, 128 * expected_last_mult)
    captured = _closure_vars(enqueue)
    assert tuple(captured["x_ring"][0].shape) == expected_tuple
    out = enqueue()
    torch.npu.synchronize()
    assert out is not None
    assert ctx["_actual_shape"]["actual_executed_shape"] == list(expected_tuple)
    assert ctx["_actual_shape"]["heads"] == 8
    assert shape_evidence_problem(shape_of(case), ctx["_actual_shape"]) is None


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "case_id",
    [
        "rotary_embedding_strides",
        "rotary_embedding_partial",
        "dcp_output_pack",
        "dcp_lse_attention_merge",
        "dcp_query_pack",
    ],
)
def test_rotary_embedding_and_dcp_siblings_recover_3d_heads_and_bytes(case_id: str) -> None:
    if case_id == "rotary_embedding_strides":
        # 1. rotary_embedding with strides-only 3D [T, H+KV_H=72, 64] must NOT default heads=1
        torch, c1 = _live_ctx()
        rope_case = {
            "builder": "rotary_embedding",
            "dtype": "bf16",
            "shape": {"tokens": 64, "width": 64},
            "strides": {"input": [4608, 64, 1]},
        }
        fn1 = ops.build_operator_enqueue(torch, rope_case, c1)
        cap1 = _closure_vars(fn1)
        assert tuple(cap1["q_ring"][0].shape) == (1, 64, 72, 64)
        out1 = fn1()
        torch.npu.synchronize()
        assert out1 is not None
        assert c1["_actual_shape"]["heads"] == 72
        assert c1["_actual_shape"]["actual_executed_shape"] == [1, 64, 72, 64]
        assert shape_evidence_problem(shape_of(rope_case), c1["_actual_shape"]) is None
    elif case_id == "rotary_embedding_partial":
        # 2. rotary_embedding with explicit num_heads + kv_heads + rope_dim (partial RoPE)
        torch, c2 = _live_ctx()
        rope_partial = {
            "builder": "rotary_embedding",
            "op": "npu_apply_rotary_pos_emb",
            "dtype": "bf16",
            "shape": {"tokens": 32, "num_heads": 32, "kv_heads": 8, "head_dim": 128, "rope_dim": 64},
        }
        fn2 = ops.build_operator_enqueue(torch, rope_partial, c2)
        cap2 = _closure_vars(fn2)
        assert tuple(cap2["q_ring"][0].shape) == (1, 32, 32, 64)
        assert tuple(cap2["k_ring"][0].shape) == (1, 32, 8, 64)
        out2 = fn2()
        torch.npu.synchronize()
        assert out2 is not None
        assert c2["_actual_shape"]["heads"] == 32
        assert c2["_actual_shape"]["actual_executed_shape"] == [1, 32, 32, 64]
        assert shape_evidence_problem(shape_of(rope_partial), c2["_actual_shape"]) is None
    elif case_id == "dcp_output_pack":
        # 3. dcp_output_pack with strides-only 3D [64, 32, 514] must recover heads=32 (not 1!)
        torch, c3 = _live_ctx()
        dcp_out = {
            "builder": "dcp_output_pack",
            "dtype": "bf16",
            "shape": {"tokens": 64, "width": 514},
            "canonical_key": {"strides": {"input": [16448, 514, 1]}},
        }
        fn3 = ops.build_operator_enqueue(torch, dcp_out, c3)
        cap3 = _closure_vars(fn3)
        assert tuple(cap3["out_ring"][0].shape) == (64, 32, 514)
        assert tuple(cap3["lse_ring"][0].shape) == (64, 32, 1)
        out3 = fn3()
        torch.npu.synchronize()
        assert out3 is not None
        assert c3["_actual_shape"]["heads"] == 32
        assert c3["_actual_shape"]["actual_executed_shape"] == [64, 32, 514]
        assert shape_evidence_problem(shape_of(dcp_out), c3["_actual_shape"]) is None
    elif case_id == "dcp_lse_attention_merge":
        # 4. dcp_lse_attention_merge with strides-only 3D [64, 32, 512] recovers heads=32 and width=512
        torch, c4 = _live_ctx()
        dcp_merge = {
            "builder": "dcp_lse_attention_merge",
            "dtype": "bf16",
            "shape": {"tokens": 64, "width": 512},
            "canonical_key": {"strides": {"input": [16384, 512, 1]}},
        }
        fn4 = ops.build_operator_enqueue(torch, dcp_merge, c4)
        cap4 = _closure_vars(fn4)
        assert tuple(cap4["outs"][0][0].shape) == (64, 32, 512)
        out4 = fn4()
        torch.npu.synchronize()
        assert out4 is not None
        assert c4["_actual_shape"]["heads"] == 32 and c4["_actual_shape"]["width"] == 512
        assert c4["_actual_shape"]["actual_executed_shape"] == [64, 32, 512]
        assert shape_evidence_problem(shape_of(dcp_merge), c4["_actual_shape"]) is None
    else:
        # 5. dcp_query_pack via _case_meta strides recovers heads=16
        torch, c5 = _live_ctx(_case_meta={"strides": {"input": [9216, 576, 1]}})
        dcp_q = {"builder": "dcp_query_pack", "dtype": "bf16", "shape": {"tokens": 16, "width": 576}}
        fn5 = ops.build_operator_enqueue(torch, dcp_q, c5)
        cap5 = _closure_vars(fn5)
        q_nope_shape = tuple(cap5["q_nope_ring"][0].shape)
        q_rope_shape = tuple(cap5["q_rope_ring"][0].shape)
        assert q_nope_shape[:2] == (16, 16)
        assert q_rope_shape[:2] == (16, 16)
        assert q_nope_shape[2] in {576, 576 - q_rope_shape[2]}
        out5 = fn5()
        torch.npu.synchronize()
        assert out5 is not None
        assert c5["_actual_shape"]["heads"] == 16
        assert c5["_actual_shape"]["actual_executed_shape"] == list(q_nope_shape)
        assert shape_evidence_problem(shape_of(dcp_q), c5["_actual_shape"]) is None


@pytest.mark.live_npu
@pytest.mark.parametrize(
    "case_id",
    [
        "indexer_topk",
        "scatter_index_cache",
        "muls_add",
        "moe_gating_topk",
        "split_qkv_rmsnorm_rope",
    ],
)
def test_indexer_topk_scatter_index_cache_split_qkv_and_moe_muls_add_3d(case_id: str) -> None:
    if case_id == "indexer_topk":
        # 1. indexer_topk with 3D router_group_topk [64, 8, 4] via strides
        torch, c1 = _live_ctx()
        topk_case = {
            "builder": "indexer_topk",
            "dtype": "fp32",
            "shape": {"tokens": 64, "width": 4, "top_k": 2},
            "strides": {"input": [32, 4, 1]},
        }
        fn1 = ops.build_operator_enqueue(torch, topk_case, c1)
        cap1 = _closure_vars(fn1)
        assert tuple(cap1["scores"][0].shape) == (64, 8, 4)
        out1 = fn1()
        torch.npu.synchronize()
        assert out1 is not None
        assert c1["_actual_shape"]["actual_executed_shape"] == [64, 8, 4]
        assert shape_evidence_problem(shape_of(topk_case), c1["_actual_shape"]) is None
    elif case_id == "scatter_index_cache":
        # 2. scatter_index_cache with 3D [16, 4, 128]
        torch, c2 = _live_ctx()
        sc_case = {
            "builder": "scatter_index_cache",
            "dtype": "bf16",
            "shape": {"tokens": 16, "heads": 4, "head_dim": 128, "kv_len": 128},
        }
        fn2 = ops.build_operator_enqueue(torch, sc_case, c2)
        cap2 = _closure_vars(fn2)
        assert tuple(cap2["cache_ring"][0].shape) == (128, 4, 128)
        assert tuple(cap2["updates_ring"][0].shape) == (16, 4, 128)
        out2 = fn2()
        torch.npu.synchronize()
        assert out2 is not None
        assert c2["_actual_shape"]["actual_executed_shape"] == [16, 4, 128]
        assert shape_evidence_problem(shape_of(sc_case), c2["_actual_shape"]) is None
    elif case_id == "muls_add":
        # 3. muls_add with 3D [32, 16, 128]
        torch, c3 = _live_ctx()
        ma_case = {
            "builder": "muls_add",
            "dtype": "bf16",
            "shape": {"tokens": 32, "heads": 16, "head_dim": 128},
        }
        fn3 = ops.build_operator_enqueue(torch, ma_case, c3)
        cap3 = _closure_vars(fn3)
        assert tuple(cap3["a_ring"][0].shape) == (32, 16, 128)
        assert tuple(cap3["b_ring"][0].shape) == (32, 16, 128)
        out3 = fn3()
        torch.npu.synchronize()
        assert out3 is not None
        assert c3["_actual_shape"]["actual_executed_shape"] == [32, 16, 128]
        assert shape_evidence_problem(shape_of(ma_case), c3["_actual_shape"]) is None
    elif case_id == "moe_gating_topk":
        # 4. moe_gating_topk with 3D strides [16, 4, 64] -> [64, 64]
        torch, c4 = _live_ctx()
        mg_case = {
            "builder": "moe_gating_topk",
            "dtype": "fp32",
            "shape": {"tokens": 16, "e": 64, "top_k": 8},
            "strides": {"input": [256, 64, 1]},
        }
        fn4 = ops.build_operator_enqueue(torch, mg_case, c4)
        cap4 = _closure_vars(fn4)
        assert tuple(cap4["logits"][0].shape) == (64, 64)
        out4 = fn4()
        torch.npu.synchronize()
        assert out4 is not None
        assert c4["_actual_shape"]["actual_executed_shape"] == [64, 64]
        assert shape_evidence_problem(shape_of(mg_case), c4["_actual_shape"]) is None
    else:
        # 5. split_qkv_rmsnorm_rope with 3D [16, 12, 128] does NOT collapse to [16, 128]
        torch, c5 = _live_ctx()
        sq_case = {
            "builder": "split_qkv_rmsnorm_rope",
            "dtype": "bf16",
            "shape": {"tokens": 16, "heads": 12, "head_dim": 128},
        }
        fn5 = ops.build_operator_enqueue(torch, sq_case, c5)
        cap5 = _closure_vars(fn5)
        qkv_tensor = cap5["qkv_ring"][0] if "qkv_ring" in cap5 else cap5["qkv"]
        assert tuple(qkv_tensor.shape) == (16, 1536)
        out5 = fn5()
        torch.npu.synchronize()
        assert out5 is not None
        assert c5["_actual_shape"]["actual_executed_shape"] == [16, 1536]
        assert shape_evidence_problem(shape_of(sq_case), c5["_actual_shape"]) is None


@pytest.mark.live_npu
@pytest.mark.parametrize("case_id", ["situ_up_slice_2d", "situ_gate_slice_3d"])
def test_situ_slice_and_tensor_slice_routing_and_real_slice_execution(case_id: str) -> None:
    if case_id == "situ_up_slice_2d":
        # 1. 2D situ_up_slice FP32: offset=width, size=[T, W]
        torch, c1 = _live_ctx()
        up_case = {
            "family": "tensor_copy",
            "recipe": "situ_up_slice",
            "implementation": "Slice",
            "dtype": "fp32",
            "shape": {"tokens": 64, "width": 2048},
        }
        fn1 = ops.build_operator_enqueue(torch, up_case, c1)
        cap1 = _closure_vars(fn1)
        assert tuple(cap1["src_ring"][0].shape) == (64, 4096)
        assert cap1["src_ring"][0].dtype == torch.float32
        out1 = fn1()
        torch.npu.synchronize()
        assert tuple(out1.shape) == (64, 2048)
        assert out1.dtype == torch.float32
        assert c1["_actual_shape"]["actual_executed_shape"] == [64, 2048]
        assert c1["_actual_shape"]["source_shape"] == [64, 4096]
        assert c1["_actual_shape"]["slice_offset"] == 2048
        assert shape_evidence_problem(shape_of(up_case), c1["_actual_shape"]) is None
    else:
        # 2. 3D situ_gate_slice BF16: [16, 8, 128]
        torch, c2 = _live_ctx()
        s3d_case = {
            "builder": "tensor_slice",
            "recipe": "situ_gate_slice",
            "dtype": "bf16",
            "shape": {"tokens": 16, "heads": 8, "head_dim": 128},
        }
        fn2 = ops.build_operator_enqueue(torch, s3d_case, c2)
        cap2 = _closure_vars(fn2)
        assert tuple(cap2["src_ring"][0].shape) == (16, 8, 256)
        out2 = fn2()
        torch.npu.synchronize()
        assert tuple(out2.shape) == (16, 8, 128)
        assert out2.dtype == torch.bfloat16
        assert c2["_actual_shape"]["actual_executed_shape"] == [16, 8, 128]
        assert shape_evidence_problem(shape_of(s3d_case), c2["_actual_shape"]) is None
        assert "tensor_slice" in ops.BUILDER_SPECS
        assert ops.BUILDER_SPECS["tensor_slice"].upstream_abi == "aclnnSliceV2"
