# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fast (<30s) live NPU synthetic checks for RecurrentGatedDeltaRule packed views & ConstantPadNd."""

from __future__ import annotations

import importlib
import math
import os
from pathlib import Path

import pytest
from mindie_agent.profiler.reconcile.ingest import read_kernel_details
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids

pytestmark = [
    pytest.mark.live_npu,
    pytest.mark.case_timeout(28),
    pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU"),
]


def _parse_shapes(raw: str) -> tuple[tuple[int, ...], ...]:
    cleaned = raw.strip().strip('"')
    if not cleaned or cleaned == "N/A":
        return ()
    return tuple(
        tuple(int(dim) for dim in part.split(","))
        for part in cleaned.split(";")
        if part.strip()
    )


def test_live_gdn_packed_storage_views_and_inplace_state_ref(tmp_path: Path) -> None:
    """Verify packed Q/K/V storage views vs independent buffers and in-place state Ref mutation."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    device = torch.device("npu", ordinal)
    gdn_op = importlib.import_module("fla_npu.ops.ascendc").recurrent_gated_delta_rule

    rows, hk, hv, dk = 4, 4, 8, 128
    key_width, val_width = hk * dk, hv * dk
    packed_qkv = torch.zeros((rows, 2 * key_width + val_width), dtype=torch.bfloat16, device=device)
    q_packed, k_packed, v_packed = torch.split(packed_qkv, [key_width, key_width, val_width], dim=-1)
    q_view = q_packed.view(rows, hk, dk)
    k_view = k_packed.view(rows, hk, dk)
    v_view = v_packed.view(rows, hv, dk)
    q_view[..., 0] = 1.0
    k_view[..., 0] = 1.0
    v_view.fill_(1.0)

    # Packed views keep 3D logical shapes while sharing one backing storage of size 4 * 2048 = 8192.
    elem_bytes = packed_qkv.element_size()
    storage_numel = packed_qkv.untyped_storage().nbytes() // elem_bytes
    assert storage_numel == rows * (2 * key_width + val_width)
    assert (
        storage_numel - q_view.storage_offset(),
        storage_numel - k_view.storage_offset(),
        storage_numel - v_view.storage_offset(),
    ) == (8192, 7680, 7168)

    state_packed = torch.zeros((rows + 1, hv, dk, dk), dtype=torch.float32, device=device)
    state_ptr = state_packed.data_ptr()
    common_opts = {
        "beta": torch.zeros((rows, hv), dtype=torch.bfloat16, device=device),
        "g": torch.zeros((rows, hv), dtype=torch.bfloat16, device=device),
        "A_log": torch.zeros(hv, dtype=torch.float32, device=device),
        "dt_bias": torch.zeros(hv, dtype=torch.float32, device=device),
        "scale": 1.0,
        "use_gate_in_kernel": True,
        "use_qk_l2norm_in_kernel": True,
        "use_beta_sigmoid_in_kernel": True,
        "actual_seq_lengths": torch.tensor([0] + [1] * rows, dtype=torch.int32, device=device),
        "ssm_state_indices": torch.arange(1, rows + 1, dtype=torch.int32, device=device),
    }

    q_indep, k_indep, v_indep = q_view.contiguous().clone(), k_view.contiguous().clone(), v_view.contiguous().clone()
    state_indep = torch.zeros_like(state_packed)

    # Warmup before capture.
    gdn_op(q_indep, k_indep, v_indep, state_indep.clone(), **common_opts)
    torch.npu.synchronize()

    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(tmp_path)),
    ) as capture:
        out_packed = gdn_op(q_view, k_view, v_view, state_packed, **common_opts)
        out_indep = gdn_op(q_indep, k_indep, v_indep, state_indep, **common_opts)
        torch.npu.synchronize()
        capture.step()

    assert state_packed.data_ptr() == state_ptr
    torch.testing.assert_close(out_packed.cpu().float(), out_indep.cpu().float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(state_packed.cpu(), state_indep.cpu(), rtol=1e-4, atol=1e-4)

    (details,) = tmp_path.rglob("kernel_details.csv")
    kernels = [k for k in read_kernel_details(details) if k.kernel_type.startswith("RecurrentGatedDeltaRule")]
    assert len(kernels) == 2
    assert kernels[0].input_shapes is not None and kernels[0].input_shapes[:3] == ((8192,), (7680,), (7168,))
    indep_3d = ((rows, hk, dk), (rows, hk, dk), (rows, hv, dk))
    indep_1d = ((rows * hk * dk,), (rows * hk * dk,), (rows * hv * dk,))
    assert kernels[1].input_shapes is not None
    indep_qkv = kernels[1].input_shapes[:3]
    assert tuple(math.prod(shape) for shape in indep_qkv) == (rows * hk * dk, rows * hk * dk, rows * hv * dk)
    assert indep_qkv in (indep_3d, indep_1d)
    expected_out_counts = (rows * hv * dk, (rows + 1) * hv * dk * dk)
    for kernel in kernels:
        out_shapes = _parse_shapes(kernel.output_shapes)
        assert out_shapes
        assert tuple(math.prod(shape) for shape in out_shapes) == expected_out_counts[:len(out_shapes)]


@pytest.mark.parametrize(("dtype", "width"), (("bfloat16", 6144), ("float32", 128)))
def test_live_constant_pad_nd_and_real_scalar_fill(tmp_path: Path, dtype: str, width: int) -> None:
    """Capture right padding of a hidden row or FP32 logits and the two scalar fills."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    device = torch.device("npu", ordinal)

    element_type = torch.float32 if dtype == "float32" else torch.bfloat16
    x = torch.ones((1, width), dtype=element_type, device=device)
    bool_buf = torch.empty((4,), dtype=torch.bool, device=device)
    int_buf = torch.empty((1, 2048), dtype=torch.int32, device=device)

    zeros = torch.zeros((4, width), dtype=element_type, device=device)
    torch.cat((x, zeros[:3]), dim=0)
    torch.nn.functional.pad(x, (0, 0, 0, 3), mode="constant", value=0.0)
    bool_buf.fill_(True)
    int_buf.fill_(7)
    torch.npu.synchronize()

    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(tmp_path)),
    ) as capture:
        padded = torch.nn.functional.pad(x, (0, 0, 0, 3), mode="constant", value=0.0)
        concatenated = torch.cat((x, zeros[:3]), dim=0)
        bool_buf.fill_(True)
        int_buf.fill_(7)
        torch.npu.synchronize()
        capture.step()

    assert tuple(padded.shape) == (4, width) and padded.dtype == x.dtype
    assert concatenated.dtype == x.dtype and torch.equal(concatenated.cpu(), padded.cpu())
    assert float(padded[0].float().mean().item()) == pytest.approx(1.0, rel=1e-3)
    assert float(padded[1:].float().abs().max().item()) == 0.0
    assert bool(bool_buf.cpu().all().item())
    assert int(int_buf.cpu().min().item()) == 7 and int(int_buf.cpu().max().item()) == 7

    (details,) = tmp_path.rglob("kernel_details.csv")
    kernels = read_kernel_details(details)
    pad_types = [k.kernel_type for k in kernels if "ConstantPadNd" in k.name]
    cat, = (k for k in kernels if k.kernel_type == "ConcatD")
    assert (1, width) in cat.input_shapes and (3, width) in cat.input_shapes
    assert (4, width) in _parse_shapes(cat.output_shapes)
    assert "PadV3" in pad_types
    if dtype == "float32":
        assert "Cast" not in pad_types
        assert any(
            k.kernel_type == "PadV3" and (1, width) in k.input_shapes and (4, width) in _parse_shapes(k.output_shapes)
            for k in kernels
        )
    assert "Fill" not in pad_types
    fill_kernels = [k for k in kernels if k.kernel_type == "Fill"]
    fill_shapes = [
        _parse_shapes(k.output_shapes) + (k.input_shapes or ())
        for k in fill_kernels
    ]
    assert any((4,) in shapes for shapes in fill_shapes)
    assert any((1, 2048) in shapes for shapes in fill_shapes)
