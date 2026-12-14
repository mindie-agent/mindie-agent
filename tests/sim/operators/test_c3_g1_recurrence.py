# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check recurrent GDN owner assignment, state causality and physical stores."""

from __future__ import annotations

import importlib
import os
from importlib.metadata import version
from math import ceil
from pathlib import Path

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.profiler.reconcile.ingest import read_kernel_details
from mindie_agent.sim.hub.evaluator import leaf_occurrence
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.ir.leaf_specs import RecurrentKernelSpec
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.step import StepRequest
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids

_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


@pytest.mark.tier0
@pytest.mark.parametrize("rows", [1, 2, 16])
def test_decode_assigns_each_head_once_and_keeps_the_whole_state_in_ub(rows: int) -> None:
    case = compose_case("qwen3.6-35b-a3b", _A5, options={
        "admission_mode": _PROBE, "quant": "w8a8_mxfp8", "layers": 1, "tp": 1, "dp": 2, "ep": 2,
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value, "graph_capture_mode": "full",
        "concurrency": rows * 2, "prompt_tokens": 4096, "output_tokens": 8, "enable_fused_mc2": 0,
        "installed_providers": ["cann_ops_transformer"], "moe_comm_mode": "dynamic",
    })
    step = StepRequest("decode", 1, 4096, (rows, rows), scope="body", admission_mode=_PROBE)
    _, env, _, plan = compile_origin_step(case, step)
    hw = env.hardware
    (op,) = (k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l0.decode_recurrent_scan")
    assert isinstance(op.spec, RecurrentKernelSpec)
    spec = op.spec
    gdn = spec.gdn.value
    assert (gdn.hv, gdn.dk, gdn.dv) == (32, 128, 128)
    registry = DefaultLeafFamilyRegistry()
    target = leaf_occurrence(op, registry)
    program = registry.lookup(target).kernel.build_program(target, hw)
    assert program.total_work.total_aiv_ops == spec.gdn_decode_work()
    assert op.abi_binding.aclnn_symbol == "aclnnRecurrentGatedDeltaRuleV2"
    assert program.memory_delta.ub_peak_bytes == 205312
    runs = tuple(program.stage_runs())
    assert all(s.stage_id != "decode_issue" for s, _ in runs)
    owners = [len(s.placement[0].units) for s, count in runs if s.stage_id == "load_head_inputs" for _ in range(count)]
    assert sum(owners) == rows * 32
    assert owners[0] == ceil(rows * 32 / ceil(rows * 32 / hw.microarch.value.aiv_count))
    tiles = [(s, n) for s, n in runs if s.stage_id == "load_state_tile"]
    assert sum(len(s.placement[0].units) * n for s, n in tiles) == rows * 32
    state_bytes = rows * 32 * 128 * 128 * 4
    assert sum(s.work.hbm_read_bytes * n for s, n in tiles) == state_bytes
    assert sum(s.work.hbm_write_bytes * n for s, n in runs if s.stage_id == "0.checkpoint") == state_bytes
    assert sum(s.work.hbm_write_bytes * n for s, n in runs if s.stage_id == "0.output") == rows * 32 * 128 * 2
    assert all(s.caps for s, _ in runs if s.stage_id in {"0.update", "0.query_dot", "load_state_tile", "0.output"})


@pytest.mark.tier0
@pytest.mark.parametrize(("rows", "blocks"), [(1, 8), (8, 32), (16, 32), (32, 37)])
def test_fla_decode_uses_grouped_heads_and_request_slots(rows: int, blocks: int) -> None:
    case = compose_case("qwen3.6-35b-a3b", "Ascend910_9362", options={
        "admission_mode": _PROBE, "quant": "w8a8", "layers": 1, "tp": 4, "ep": 4,
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value, "graph_capture_mode": "decode_only_graph_capture",
        "concurrency": rows, "prompt_tokens": 4096, "output_tokens": 8, "enable_flashcomm1": False, "sp": False,
    })
    _, env, _, plan = compile_origin_step(case, StepRequest("decode", 1, 4096, rows, scope="body", admission_mode=_PROBE))
    plan.validate_executable_abis()
    (op,) = (k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l0.decode_recurrent_scan")
    assert isinstance(op.spec, RecurrentKernelSpec)
    assert op.abi_binding.aclnn_symbol == "aclnnRecurrentGatedDeltaRuleV2"
    assert op.abi_binding.launch_path == "fla_npu"
    assert op.spec.gdn_launch_lengths == (1,) * rows
    ports = {port.port_name: port for port in op.input_ports}
    assert tuple(ports) == (
        "query", "key", "value", "beta", "state", "actual_seq_lengths", "ssm_state_indices", "g", "A_log", "dt_bias",
    )
    assert ports["query"].logical_shape == ports["key"].logical_shape == (rows, 4, 128)
    assert ports["value"].logical_shape == (rows, 8, 128)
    assert all(ports[role].producer_op_id == "s0.l0.short_convolution" for role in ("query", "key", "value"))
    assert ports["state"].logical_shape == (rows, 8, 128, 128) and ports["state"].dtype.value == "fp32"
    assert ports["actual_seq_lengths"].logical_shape == (rows + 1,)
    assert ports["ssm_state_indices"].logical_shape == (rows,)
    assert ports["g"].logical_shape == ports["beta"].logical_shape == (rows, 8)
    if rows > 1:
        assert (ports["g"].producer_port_name, ports["beta"].producer_port_name) == ("alpha", "beta")
    registry = DefaultLeafFamilyRegistry()
    target = leaf_occurrence(op, registry)
    program = registry.lookup(target).kernel.build_program(target, env.hardware)
    loads = [(s, n) for s, n in program.stage_runs() if s.stage_id == "load_state_tile"]
    assert program.memory_delta.ub_peak_bytes == 162240
    assert len(loads[0][0].placement[0].units) == blocks
    assert sum(len(s.placement[0].units) * n for s, n in loads) == rows * 8
    assert program.total_work.total_aiv_ops == op.spec.gdn_decode_work()


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_recurrent_head_owners_and_state_checkpoint(tmp_path: Path) -> None:
    """Use the wheel's V2 binding with raw gates, FP32 state and an untouched slot."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    hw = resolve_hardware_env(torch.npu.get_device_name(ordinal))
    wheel = f"flash-linear-attention-npu-{hw.soc_arch.lower()}"
    assert version(wheel) == "26.11.0.dev20261126+7b0b1b7"
    op = importlib.import_module("fla_npu.ops.ascendc").recurrent_gated_delta_rule
    device = torch.device("npu", ordinal)
    inputs = []
    batches = (1, 8, 16, 32)
    heads = 8
    for batch in batches:
        q = torch.zeros((batch, heads // 2, 128), dtype=torch.bfloat16, device=device)
        q[..., 0] = 1
        v = torch.ones((batch, heads, 128), dtype=q.dtype, device=device)
        state = torch.zeros((batch + 1, heads, 128, 128), dtype=torch.float32, device=device)
        opts = {
            "beta": torch.zeros((batch, heads), dtype=q.dtype, device=device), "scale": 1.0,
            "g": torch.zeros((batch, heads), dtype=q.dtype, device=device),
            "A_log": torch.zeros(heads, dtype=torch.float32, device=device),
            "dt_bias": torch.zeros(heads, dtype=torch.float32, device=device),
            "use_gate_in_kernel": True, "use_qk_l2norm_in_kernel": True, "use_beta_sigmoid_in_kernel": True,
            # FLA 7b0b1b7, arch22::Process and arch35::UpdateSeq consume
            # an initial offset followed by B individual lengths.
            "actual_seq_lengths": torch.tensor([0] + [1] * batch, dtype=torch.int32, device=device),
            "ssm_state_indices": torch.arange(1, batch + 1, dtype=torch.int32, device=device),
        }
        k = q.clone()
        op(q, k, v, state.clone(), **opts)
        inputs.append((q, k, v, state, opts))
    torch.npu.synchronize()
    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(tmp_path)),
    ) as capture:
        outputs = [op(q, k, v, state, **opts) for q, k, v, state, opts in inputs]
        torch.npu.synchronize()
        capture.step()
    for out, (_, _, v, state, _) in zip(outputs, inputs, strict=True):
        # sigmoid(0) = 1/2. With unit K=Q, a zero initial state and
        # unit V, only state[..., 0] receives the scaled update.
        expected = v.cpu().float() * 0.5
        torch.testing.assert_close(out.cpu().float(), expected, rtol=0.005, atol=0)
        live = state.cpu()
        assert not live[0].any() and not live[..., 1:].any()
        torch.testing.assert_close(live[1:, ..., 0], expected, rtol=0.0001, atol=0)
    (details,) = tmp_path.rglob("kernel_details.csv")
    kernels = [k for k in read_kernel_details(details) if k.kernel_type.startswith("RecurrentGatedDeltaRule")]
    assert len(kernels) == len(batches)
    cores = hw.microarch.value.aiv_count
    for kernel, batch in zip(kernels, batches, strict=True):
        assert "RecurrentGatedDeltaRuleV2" in kernel.name
        tasks = batch * heads
        assert kernel.pmu is not None and kernel.pmu.blocks == ceil(tasks / ceil(tasks / cores))
        assert kernel.input_shapes and kernel.input_shapes[5:7] == ((batch + 1,), (batch,))
