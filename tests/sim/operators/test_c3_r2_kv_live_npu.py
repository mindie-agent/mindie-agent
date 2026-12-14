# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fast live-NPU contract checks for non-contiguous INT8 KV slice and MXFP8 quant scale shapes."""
from __future__ import annotations

import os

import pytest
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import mxfp8_scale_geometry
from mindie_agent.sim.prediction.frontend.gqa_request_geometry import (
    KvApiStrideCapability,
    KvViewDescriptor,
    contiguous_strides,
    decide_kv_view_materialization,
    is_contiguous_view,
)
from tests.profiler.live_npu_bench_support import require_live_npu
from tests.sim.live_npu_arch import require_live_arch

_NUM_BLOCKS = 8
_BLOCK_SLOTS = 64
_SLICE_SLOTS = 32
_KV_HEADS = 4
_HEAD_DIM = 128
_Q_TOKENS = 4
_Q_HEADS = 8
_MX_SHORT_TAIL_DIM = 96
_MX_FULL_DIM = 256
_V_INV_SCALE = 0.5


@pytest.mark.live_npu
@pytest.mark.case_timeout(25)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires assigned Ascend NPU")
def test_live_npu_non_contiguous_int8_kv_slice_materialization():
    torch, _ = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    raw_pool = torch.arange(
        _NUM_BLOCKS * _BLOCK_SLOTS * _KV_HEADS * _HEAD_DIM,
        dtype=torch.int32,
        device=device,
    ).remainder(127).to(torch.int8).reshape(_NUM_BLOCKS, _BLOCK_SLOTS, _KV_HEADS, _HEAD_DIM)

    sliced_view = raw_pool[:, :_SLICE_SLOTS, :, :]
    assert not sliced_view.is_contiguous()
    assert not is_contiguous_view(tuple(sliced_view.shape), tuple(sliced_view.stride()))

    desc = KvViewDescriptor(
        role="key",
        producer_op_id="live.cache",
        producer_port="key_cache",
        storage_shape=tuple(raw_pool.shape),
        view_shape=tuple(sliced_view.shape),
        strides=tuple(sliced_view.stride()),
        dtype=DTypeCode.INT8,
        declared_cache_dtype=DTypeCode.INT8,
        container="paged_block_pool",
        layout="BNSD",
    )
    decision = decide_kv_view_materialization(
        desc,
        KvApiStrideCapability(api_name="aclnnFusedInferAttentionScoreV2", supports_tensor_v2=False),
    )
    assert decision.requires_materialization
    assert decision.bridge_kind == "slice"

    materialized = sliced_view.contiguous()
    assert materialized.is_contiguous()
    assert tuple(materialized.stride()) == contiguous_strides(tuple(sliced_view.shape))
    assert materialized.numel() * materialized.element_size() == decision.materialized_write_bytes
    assert torch.equal(materialized.cpu(), raw_pool.cpu()[:, :_SLICE_SLOTS, :, :].contiguous())


@pytest.mark.live_npu
@pytest.mark.case_timeout(25)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires assigned Ascend 950 NPU")
def test_live_a5_mxfp8_dynamic_quant_scale_shape_and_v_inv_scale():
    torch, torch_npu = require_live_npu()
    require_live_arch(torch.npu.get_device_name(torch.npu.current_device()), "A5")
    device = torch.device("npu", torch.npu.current_device())

    for dim in (_MX_FULL_DIM, _MX_SHORT_TAIL_DIM):
        q_bf16 = torch.randn((_Q_TOKENS, _Q_HEADS, dim), dtype=torch.bfloat16, device=device)
        q_fp8, q_scale = torch_npu.npu_dynamic_mx_quant(
            q_bf16, axis=-1, dst_type=torch_npu.float8_e4m3fn,
        )
        expected = mxfp8_scale_geometry(tuple(q_bf16.shape), axis=-1)
        assert tuple(q_fp8.shape) == tuple(q_bf16.shape)
        assert tuple(q_scale.shape) == expected.scale_shape

    v_bf16 = torch.randn((_Q_TOKENS, _KV_HEADS, _MX_FULL_DIM), dtype=torch.bfloat16, device=device)
    inv_scale = torch.tensor([_V_INV_SCALE], dtype=torch.bfloat16, device=device)
    v_fp8 = torch_npu.npu_dtype_cast(v_bf16 * inv_scale, torch_npu.float8_e4m3fn)
    assert tuple(v_fp8.shape) == tuple(v_bf16.shape)
    assert v_fp8.element_size() == 1
