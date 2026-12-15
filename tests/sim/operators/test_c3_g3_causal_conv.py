# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check the Arch35 convolution ring capacity, history lifetime and launch shape."""

from __future__ import annotations

import importlib
import os
from dataclasses import replace
from pathlib import Path

import pytest
from _support.clean_step import compile_clean_step as compile_origin_step
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.profiler.reconcile.ingest import read_kernel_details
from mindie_agent.sim.ir.leaf_specs import CausalConvParams, RecurrentKernelSpec
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.causal_conv.leaf import (
    CAUSAL_CONV_DESCRIPTOR,
    _arch35_grid,
    update_geometry,
)
from mindie_agent.sim.schema.step import StepRequest
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim.live_npu_arch import require_live_arch

_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


@pytest.mark.tier0
@pytest.mark.parametrize(("batch", "dim", "cores"), [(1, 8192, 1), (16, 8192, 16), (65, 8192, 33), (1, 8256, 33), (1, 16384, 64)])
def test_arch35_split_only_after_ub_capacity(batch: int, dim: int, cores: int) -> None:
    grid = _arch35_grid(
        CausalConvParams(dim, 4, has_bias=False), batch, batch, cores=64,
        item=2, ub_bytes=248 * 1024, line_bytes=128, indexed=True,
    )
    assert grid.block_dim == cores and sum(grid.tiles) == dim
    assert grid.ub_bytes <= 248 * 1024
    if dim <= 8192:
        assert grid.tiles == (dim,)
    else:
        assert len(grid.tiles) > 1
    # The older API has no Arch35 register template.
    assert update_geometry(1, 8192, 40)[2] == 16


@pytest.mark.tier0
@pytest.mark.parametrize("rows", [1, 16])
def test_update_preserves_ring_and_fn_snapshots_before_reading(rows: int) -> None:
    case = compose_case("qwen3.6-35b-a3b", _A5, options={
        "admission_mode": _PROBE, "quant": "w8a8_mxfp8", "layers": 1, "tp": 1, "dp": 2, "ep": 2,
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value, "graph_capture_mode": "full",
        "concurrency": rows * 2, "prompt_tokens": 4096, "output_tokens": 8, "enable_fused_mc2": 0,
        "installed_providers": ["cann_ops_transformer"], "moe_comm_mode": "dynamic",
    })
    step = StepRequest("decode", 1, 4096, rows, scope="body", admission_mode=_PROBE)
    _, env, _, plan = compile_origin_step(case, step)
    hw = env.hardware
    (op,) = (k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l0.short_convolution")
    assert isinstance(op.spec, RecurrentKernelSpec)
    params = op.spec.causal_conv.value
    assert (params.channels, params.kernel_width, params.has_bias) == (8192, 4, False)
    descriptor = CAUSAL_CONV_DESCRIPTOR.kernel
    program = descriptor.build_program(op, hw)
    stages = {s.stage_id: s for s, _ in program.stage_runs()}
    assert len(stages["convolution"].placement[0].units) == rows
    assert not {"update_issue", "state_reload", "snapshot_sync"} & stages.keys()
    assert program.memory_delta.ub_peak_bytes == 8192 * ((5 + 2) * 2 + 4 * 4)
    row_bytes = params.channels * 2
    assert program.total_work.hbm_read_bytes == (4 + 4 * rows) * row_bytes
    assert program.total_work.hbm_write_bytes == rows * 4 * row_bytes
    assert program.total_work.l2_bytes == (rows - 1) * 4 * row_bytes
    assert sum(a.logical_bytes for a in stages["state_writeback"].hbm_accesses) == rows * 3 * row_bytes
    fn = replace(op.spec, variant="causal_conv_prefill", lengths=(2, 2), cache_indices=(Slot.of(0), Slot.of(1)),
                 has_initial_state=(True, False), causal_conv=Slot.of(replace(
                     params, mode="varlen", seq_lengths=(2, 2), state_rows=2, rolling_update=False,
                 )))
    snapshot = descriptor.build_program(replace(op, spec=fn), hw)
    assert snapshot.memory_delta.workspace_peak_bytes == 2 * 3 * row_bytes
    assert [s.stage_id for s in snapshot.stages[:4]] == [
        "snapshot_read", "snapshot_write", "snapshot_sync", "weights_and_history",
    ]
    for stage in snapshot.stages[:2]:
        assert sum(a.logical_bytes for a in stage.hbm_accesses) == 3 * row_bytes
        assert len(stage.placement[0].units) == 1


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires a live A5 with fla_npu")
def test_live_a5_update_uses_one_owner_per_sequence(tmp_path: Path) -> None:
    """Invoke the same AscendC update wrapper used by nightly GDN."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    require_live_arch(torch.npu.get_device_name(ordinal), "A5")
    update = importlib.import_module("fla_npu.ops.ascendc").causal_conv1d_update
    device = torch.device("npu", ordinal)
    inputs = []
    width = 8192
    for batch in (1, 16):
        x = torch.ones((batch, width), dtype=torch.bfloat16, device=device)
        state = torch.zeros((batch + 1, 3, width), dtype=x.dtype, device=device)
        state[1:, -1] = 2
        weight = torch.ones((4, width), dtype=x.dtype, device=device)
        opts = {
            "conv_state_indices": torch.arange(1, batch + 1, dtype=torch.int32, device=device),
            "activation": "silu", "null_block_id": 0, "max_query_len": 1,
            "query_start_loc": torch.arange(batch + 1, dtype=torch.int32, device=device),
        }
        update(x, state.clone(), weight, out=torch.empty_like(x), **opts)
        inputs.append((x, state, weight, opts))
    torch.npu.synchronize()
    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(tmp_path)),
    ) as capture:
        outputs = [update(x, state, weight, out=torch.empty_like(x), **opts) for x, state, weight, opts in inputs]
        torch.npu.synchronize()
        capture.step()
    for result, (x, state, _, _) in zip(outputs, inputs, strict=True):
        expected = torch.nn.functional.silu(torch.full(x.shape, 3.0))
        torch.testing.assert_close(result.cpu().float(), expected, rtol=0.01, atol=0.01)
        transferred = state.cpu()
        assert not transferred[0].any()
        assert not transferred[1:, 0].any()
        assert (transferred[1:, 1] == 2).all() and (transferred[1:, 2] == 1).all()
    (details,) = tmp_path.rglob("kernel_details.csv")
    kernels = [k for k in read_kernel_details(details) if k.kernel_type.startswith("CausalConv1")]
    assert [k.pmu.blocks for k in kernels if k.pmu is not None] == [1, 16]
