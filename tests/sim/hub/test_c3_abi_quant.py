# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validate weight-only and MX operands through the actual hardware-facing ABI."""

from __future__ import annotations

import os
import sys
from tempfile import TemporaryDirectory

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.schema.step import StepRequest
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim.hub._fixtures import compose_hub_case as compose_case
from tests.sim.live_npu_arch import require_live_arch

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3, _A5 = "Ascend910_9382", "Ascend950DT_9582"


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned NPU")
def test_live_w8a16_per_channel_offset() -> None:
    """Select three exact rows and verify both per-output-channel parameters."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    rows, k, n = 3, 512, 1024
    x = torch.eye(rows, k, dtype=torch.bfloat16)
    weight = (torch.arange(n * k).reshape(n, k) % 7 - 3).to(torch.int8).T.contiguous()
    scale = ((torch.arange(n) % 3 + 1) / 4).to(torch.bfloat16)
    offset = (torch.arange(n) % 5 - 2).to(torch.bfloat16)
    actual = torch_npu.npu_weight_quant_batchmatmul(
        x=x.to(device), weight=weight.to(device), antiquant_scale=scale.to(device), antiquant_offset=offset.to(device),
    )
    expected = (weight[:rows].to(torch.bfloat16) + offset) * scale
    assert actual.dtype == torch.bfloat16
    # The smallest nonzero reference is 1/4. Allow half a BF16 ULP at
    # that value for cancellation near zero, keeping nonzero lanes exact.
    half_ulp = torch.finfo(torch.bfloat16).eps * scale.min().item() / 2
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=half_ulp)


@pytest.mark.tier0
@pytest.mark.parametrize(("sku", "tp"), [(_A3, 1), (_A5, 2)])
def test_w8a16_materializes_distinct_scale_and_offset_vectors(sku: str, tp: int) -> None:
    case = compose_case("qwen3-0.6b", sku, options={
        "admission_mode": _PROBE, "layers": 1, "tp": tp, "quant": "w8a16",
        "stack_version": StackReleasePin.ASCEND_V0340RC1.value, "graph_capture_mode": "none",
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", sequences=3, context=32, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        matmuls = [op for op in kernels if op.abi_binding.aclnn_symbol == symbols.WeightQuantBatchMatmulV2]
        assert {"s0.l0.qkv", "s0.l0.output", "s0.l0.gate_up", "s0.l0.down"} <= {op.occurrence_key[-1] for op in matmuls}
        for op in matmuls:
            spec = op.spec
            assert isinstance(spec, MatrixKernelSpec)
            assert op.abi_binding.implementation_id == symbols.WeightQuantBatchMatmulV2
            assert not spec.transpose_b
            x, weight, scale, offset = op.input_ports
            assert x.physical_shape == (3, spec.k)
            assert weight.logical_shape == (spec.k, spec.n)
            assert weight.dtype == DTypeCode.INT8
            assert (scale.port_name, offset.port_name) == ("antiquant_scale", "antiquant_offset")
            assert scale.logical_shape == offset.logical_shape == (spec.n,)
            assert scale.dtype == offset.dtype == x.dtype == DTypeCode.BF16
            assert op.implicit_weight_scale_bytes == weight.scale_bytes == 0
            work = spine.lower_kernel(op, plan.hardware_env).source.total_work
            assert work.total_aiv_ops > 0
            assert work.hbm_read_bytes >= sum(p.payload_bytes for p in op.input_ports)


@pytest.mark.tier0
@pytest.mark.parametrize(("tp", "rows"), [(2, 1), (8, 3)])
def test_dsa_output_scale_axes_survive_projection_and_dispatch(tp: int, rows: int) -> None:
    case = compose_case("deepseek-v4-flash-0731", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": tp, "ep": tp, "quant": "mxfp8_mxfp4",
        "kv_cache_dtype": "bf16", "stack_version": StackReleasePin.ASCEND_V0340RC1.value, "graph_capture_mode": "none",
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", sequences=rows, context=16, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    groups = 8 // tp
    for _, kernels in plan.kernels_by_rank:
        by_id = {k.occurrence_key[-1]: k for k in kernels}
        quant = by_id["s0.l0.grouped_output_a.quantize"]
        op = by_id["s0.l0.grouped_output_a"]
        assert quant.abi_binding.aclnn_symbol == symbols.DynamicMxQuant
        assert op.abi_binding.aclnn_symbol == symbols.TransposeQuantBatchMatMul
        assert op.abi_binding.implementation_id == "torch_npu.npu_transpose_quant_batchmatmul"
        assert isinstance(op.spec, MatrixKernelSpec)
        assert (op.spec.batch_groups, op.spec.m, op.spec.k, op.spec.n) == (groups, rows, 4096, 1024)
        x, sx, weight, sw = op.input_ports
        assert x.producer_op_id == sx.producer_op_id == quant.occurrence_key[-1]
        assert x.logical_shape == (rows, groups, 4096)
        assert sx.logical_shape == (rows, groups, 64, 2) == x.scale_shape
        assert weight.logical_shape == (groups, 4096, 1024)
        assert sw.logical_shape == (groups, 64, 1024, 2)
        assert sw.dtype == sx.dtype == DTypeCode.FP8_E8M0
        assert op.implicit_weight_scale_bytes == 0
        assert op.output_ports[0].logical_shape == (rows, groups, 1024)
        program = spine.lower_kernel(op, plan.hardware_env).source
        assert sum(v for _, v in program.useful_flops.value) == 2 * rows * groups * 4096 * 1024


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned NPU")
def test_live_mx_transpose_batchmatmul_paired_scales() -> None:
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    require_live_arch(torch.npu.get_device_name(ordinal), "A5")
    device = torch.device("npu", ordinal)
    rows, groups, k, n = 3, 2, 512, 128
    x = torch.tensor([[1, -2], [-1, 2], [2, 1]], dtype=torch.bfloat16).unsqueeze(-1).expand(rows, groups, k)
    weight = torch.tensor([1, 2], dtype=torch.bfloat16).view(groups, 1, 1).expand(groups, n, k)
    xq, sx = torch_npu.npu_dynamic_mx_quant(x.contiguous().to(device), dst_type=torch.float8_e4m3fn)
    wq, sw = torch_npu.npu_dynamic_mx_quant(weight.contiguous().to(device), dst_type=torch.float8_e4m3fn)
    assert sx.shape == (rows, groups, k // 64, 2) and sw.shape == (groups, n, k // 64, 2)
    result = torch_npu.npu_transpose_quant_batchmatmul(
        xq, wq.transpose(1, 2).contiguous(), dtype=torch.bfloat16, bias=None,
        group_sizes=(0, 0, 32), x1_scale=sx.view(torch.float8_e8m0fnu),
        x2_scale=sw.transpose(1, 2).contiguous().view(torch.float8_e8m0fnu),
        perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2),
    )
    expected = torch.einsum("tgk,gnk->tgn", x.float(), weight.float()).to(torch.bfloat16)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned NPU")
def test_live_mlapo_static_w8a8_five_returns() -> None:
    """Exercise SFA's two NZ operands, scalar quantizers and nonadjacent cache slots."""
    visible_live_phy_ids()
    torch, _ = require_live_npu()
    require_live_arch(torch.npu.get_device_name(torch.npu.current_device()), "A3")
    # vLLM imports TBE multiprocessing workers. Keep their sockets and the
    # internal-format switch private to the process executing this kernel.
    with TemporaryDirectory(prefix="mla-") as scratch:
        result = run_owned(ProcessSpec(
            (sys.executable, "-B", "-m", "tests.sim.hub.test_c3_abi_quant"),
            Deadline.from_timeout(70, cleanup_grace_s=3), env_overrides=(("TMPDIR", scratch),),
        ))
    assert result.exit_code == 0, (result.stderr + result.stdout).decode(errors="replace")


def _run_mlapo() -> None:
    torch, torch_npu = require_live_npu()
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op()
    device = torch.device("npu", torch.npu.current_device())
    rows, heads = 2, 8
    width = heads * 192
    scale = torch.ones(1, device=device, dtype=torch.bfloat16)
    offset = torch.zeros(1, device=device, dtype=torch.int8)
    q = torch.full((rows, heads, 512), float("nan"), device=device, dtype=torch.bfloat16)
    qr = torch.full((rows, heads, 64), float("nan"), device=device, dtype=torch.bfloat16)
    inner = torch.full((rows, 1536), float("nan"), device=device, dtype=torch.bfloat16)
    kv = torch.full((2, 128, 512), -1, device=device, dtype=torch.bfloat16)
    kr = torch.full((2, 128, 64), -1, device=device, dtype=torch.bfloat16)
    torch_npu.npu.config.allow_internal_format = True
    wdqkv = torch_npu.npu_format_cast(torch.zeros((1, 224, 2112, 32), device=device, dtype=torch.int8), 29)
    wuq = torch_npu.npu_format_cast(torch.zeros((1, 48, width, 32), device=device, dtype=torch.int8), 29)
    assert int(torch_npu.get_npu_format(wdqkv)) == int(torch_npu.get_npu_format(wuq)) == 29
    # csrc/torch_binding.cpp declares the same five mutable arguments for
    # both revisions. Nightly returns void, v0.34 also returns their aliases.
    operator = torch.ops._C_ascend.mla_preprocess.default
    schema = operator._schema
    names = ("q_out0", "kv_cache_out0", "q_out1", "kv_cache_out1", "inner_out")
    assert len(schema.arguments) == 30
    assert tuple(arg.name for arg in schema.arguments[-5:]) == names
    assert all(arg.alias_info is not None and arg.alias_info.is_write for arg in schema.arguments[-5:])
    assert tuple(ret.name for ret in schema.returns) in ((), names)
    result = operator(
        torch.ones((rows, 7168), device=device, dtype=torch.bfloat16), wdqkv,
        torch.ones(2112, device=device, dtype=torch.float32), torch.ones(1536, device=device, dtype=torch.bfloat16),
        torch.zeros(1536, device=device, dtype=torch.bfloat16), wuq, torch.ones(width, device=device, dtype=torch.float32),
        torch.ones(512, device=device, dtype=torch.bfloat16), torch.ones((rows, 64), device=device, dtype=torch.bfloat16),
        torch.zeros((rows, 64), device=device, dtype=torch.bfloat16), torch.ones((heads, 128, 512), device=device, dtype=torch.bfloat16),
        kv, kr, torch.tensor([1, 130], device=device, dtype=torch.int32),
        quant_scale0=scale, quant_offset0=offset, bias0=torch.zeros(2112, device=device, dtype=torch.int32),
        quant_scale1=scale, quant_offset1=offset, bias1=torch.zeros(width, device=device, dtype=torch.int32),
        ctkv_scale=scale, q_nope_scale=scale, cache_mode="krope_ctkv", quant_mode="per_tensor_quant_asymm",
        enable_inner_out=True, q_out0=q, kv_cache_out0=kv, q_out1=qr, kv_cache_out1=kr, inner_out=inner,
    )
    if schema.returns:
        assert isinstance(result, tuple)
        assert tuple(t.data_ptr() for t in result) == tuple(t.data_ptr() for t in (q, kv, qr, kr, inner))
    else:
        assert result is None
    for returned in (q, qr, inner):
        assert torch.count_nonzero(returned.cpu()).item() == 0
    for cache in (kv, kr):
        actual = cache.cpu()
        expected = torch.full_like(actual, -1)
        expected[0, 1] = expected[1, 2] = 0
        assert torch.equal(actual, expected)


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned NPU")
def test_live_moe_routing_permuted_scales() -> None:
    """Local experts 4..7 receive rows 2,0,3,1 with their actual quantization scales."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    device = torch.device("npu", ordinal)
    rows, width = 4, 256
    x = torch.arange(1, width + 1).roll(13).repeat(rows, 1)
    x = x * torch.tensor([1, -2, 4, -8]).reshape(rows, 1)
    x = x.to(device=device, dtype=torch.bfloat16)
    ids = torch.tensor([[5, 1], [0, 7], [1, 4], [6, 0]], device=device, dtype=torch.int32)
    if resolve_hardware_env(torch.npu.get_device_name(ordinal)).soc_arch == "A5":
        payload, scales = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
        assert scales.shape == (rows, width // 64, 2)
    else:
        payload, scales = torch_npu.npu_dynamic_quant(x)
        assert scales.shape == (rows,)
    out, inverse, counts, expanded = torch_npu.npu_moe_init_routing_v2(
        payload, ids, scale=scales, active_num=rows * 2, expert_num=8, active_expert_range=[4, 8],
        expert_tokens_num_type=1, expert_tokens_num_flag=True, quant_mode=-1, row_idx_type=0,
    )
    assert out.shape == (rows * 2, width)
    assert expanded.shape == (rows * 2, *scales.shape[1:])
    assert counts.dtype == torch.int64 and counts.cpu().tolist() == [1, 1, 1, 1]
    assert inverse.cpu().tolist() == [1, -1, -1, 3, -1, 0, 2, -1]
    for source, routed in ((payload, out), (scales, expanded)):
        before = source.view(torch.uint8).cpu().reshape(rows, -1)
        after = routed.view(torch.uint8).cpu().reshape(rows * 2, -1)
        assert torch.equal(after[:rows], before[[2, 0, 3, 1]])


if __name__ == "__main__":
    _run_mlapo()
