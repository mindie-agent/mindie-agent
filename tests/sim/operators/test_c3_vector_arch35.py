# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""A5 dynamic MX tail-axis launch, paired E8M0 planes and AddRmsNorm queues."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest
from _support.clean_step import compile_clean_step as compile_origin_step
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.profiler.reconcile.ingest import read_kernel_details
from mindie_agent.sim.ir.leaf_specs import VectorNormKernelSpec
from mindie_agent.sim.ir.op_domain_contracts import LogicalAbiDeclaration
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.vector.leaf import VECTOR_DESCRIPTOR, _mx_grid
from mindie_agent.sim.schema.common import align_up
from mindie_agent.sim.schema.step import StepRequest
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim.live_npu_arch import require_live_arch

_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


@pytest.mark.tier0
@pytest.mark.parametrize(("rows", "width", "active", "span"), [
    (1, 2048, 8, 256), (1, 7168, 28, 256), (1, 8192, 32, 256),
    (12, 2048, 48, 512), (16, 2048, 64, 512), (16, 4096, 64, 1024),
])
def test_mx_tail_axis_partitions_both_dimensions(rows: int, width: int, active: int, span: int) -> None:
    grid = _mx_grid(rows, width, 64)
    assert grid.active == active and grid.owner_columns == span
    assert grid.owner_rows * grid.owner_columns * grid.active == rows * width


@pytest.mark.tier0
@pytest.mark.parametrize("rows", [1, 16])
def test_qwen_mx_tail_axis_actual_vector_queues(rows: int) -> None:
    case = compose_case("qwen3.6-35b-a3b", _A5, options={
        "admission_mode": _PROBE, "quant": "w8a8_mxfp8", "layers": 1, "tp": 1, "dp": 2, "ep": 2,
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value, "graph_capture_mode": "full",
        "concurrency": rows * 2, "prompt_tokens": 4096, "output_tokens": 8, "enable_fused_mc2": 0,
        "installed_providers": ["cann_ops_transformer"], "moe_comm_mode": "dynamic",
    })
    step = StepRequest("decode", 1, 4096, rows, scope="body", admission_mode=_PROBE)
    _, env, _, plan = compile_origin_step(case, step)
    hw = env.hardware
    arch = hw.microarch.value
    ops = {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}
    for name, width in (("gdn_qkvz_quant", 2048), ("gdn_o_quant", 4096)):
        op = ops[f"s0.l0.{name}"]
        assert isinstance(op.spec, VectorNormKernelSpec)
        assert op.abi_binding.aclnn_symbol == symbols.DynamicMxQuant
        assert op.input_ports[0].physical_shape == (rows, width)
        y, scales = op.output_ports
        assert y.logical_shape == (rows, width) and scales.logical_shape == (rows, width // 64, 2)
        program = VECTOR_DESCRIPTOR.kernel.build_program(op, hw)
        assert 0 < program.memory_delta.ub_peak_bytes <= arch.ub_bytes
        assert program.total_work.hbm_read_bytes == rows * width * 2
        assert program.total_work.hbm_write_bytes == y.physical_bytes + align_up(scales.physical_bytes, arch.hbm_burst_granule_bytes)
        active = min(arch.aiv_count, width // 256) if rows == 1 else arch.aiv_count
        (read,) = (stage for stage in program.stages if stage.stage_id == "read")
        assert read.caps[0].max_rate == arch.chip_pipe_rate("mte2_aiv", active_units=Slot.of(active)) / 1000
        base_abi = op.logical_attrs.abi.value if op.logical_attrs.abi.present else LogicalAbiDeclaration()
        ceil_op = replace(op, logical_attrs=replace(op.logical_attrs, abi=Slot.of(replace(
            base_abi, mx_scale_alg=Slot.of("ceil"),
        ))))
        extra = VECTOR_DESCRIPTOR.kernel.build_program(ceil_op, hw)
        assert extra.total_work.total_aiv_ops > program.total_work.total_aiv_ops
        assert extra.total_work.hbm_read_bytes == program.total_work.hbm_read_bytes
    norm = VECTOR_DESCRIPTOR.kernel.build_program(ops["s0.l0.norm2"], hw)
    assert 0 < norm.memory_delta.ub_peak_bytes <= arch.ub_bytes
    assert norm.total_work.hbm_read_bytes == (2 * rows + 1) * 2048 * 2
    assert norm.total_work.hbm_write_bytes == 2 * rows * 2048 * 2


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned A5")
def test_live_a5_mx_tail_axis_grid_and_exponents(tmp_path: Path) -> None:
    """Use exact powers of two, checking every payload, group scale and hardware grid."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    hw = require_live_arch(torch.npu.get_device_name(ordinal), "A5")
    device = torch.device("npu", ordinal)
    dims = ((1, 2048), (1, 7168), (1, 8192), (16, 2048), (16, 4096))
    inputs = []
    for rows, width in dims:
        exponent = (torch.arange(rows * width // 32) % 9 - 4).reshape(rows, -1)
        x = (2.0 ** exponent).repeat_interleave(32, dim=1).bfloat16()
        inputs.append(x.to(device))
    for x in inputs:
        torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    torch.npu.synchronize()
    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(tmp_path)),
    ) as capture:
        outputs = [torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn) for x in inputs]
        torch.npu.synchronize()
        capture.step()
    for x, (payload, scale) in zip(inputs, outputs, strict=True):
        rows, width = x.shape
        assert payload.shape == x.shape and payload.dtype == torch.float8_e4m3fn
        assert tuple(scale.shape) == (rows, width // 64, 2)
        exponent = scale.view(torch.uint8).cpu().float().reshape(rows, -1) - 127
        restored = payload.cpu().float() * (2.0 ** exponent).repeat_interleave(32, dim=1)
        torch.testing.assert_close(restored, x.cpu().float(), rtol=0, atol=0)
    (details,) = tmp_path.rglob("kernel_details.csv")
    kernels = read_kernel_details(details)
    assert len(kernels) == len(dims)
    for row, (rows, width) in zip(kernels, dims, strict=True):
        assert row.kernel_type.startswith("DynamicMxQuant") and row.pmu is not None
        assert row.pmu.blocks == _mx_grid(rows, width, hw.microarch.value.aiv_count).active
