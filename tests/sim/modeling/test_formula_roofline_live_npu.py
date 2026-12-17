# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""On-device cross-check of a cold weight ring, streaming reduction and a real fused SiLU pair."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from statistics import median
from typing import Literal

import pytest
from mindie_agent.sim.modeling import (
    ContractionStage,
    FormulaKernelSpec,
    FormulaTensorSpec,
    RooflineScorecard,
    VectorStage,
    evaluate_formula_kernel,
    score_measured_kernel,
)

pytestmark = [
    pytest.mark.live_npu,
    pytest.mark.case_timeout(89),
    pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an exclusive Ascend die"),
]
_SAMPLES = 24
_WARMUPS = 5
_RING = 8
_DIM = 4096
_ROWS, _WIDTH = 8192, 16384
Tensor = FormulaTensorSpec


def _matmul(rows: int) -> FormulaKernelSpec:
    return FormulaKernelSpec.from_math(
        f"BF16 MM M={rows}",
        inputs=(Tensor("x", (rows, _DIM), "bf16"),),
        weights=(Tensor("w", (_DIM, _DIM), "bf16"),),
        outputs=(Tensor("y", (rows, _DIM), "bf16"),),
        stages=(ContractionStage(("x", "w"), "y", "mk,nk->mn", tile_m=128, tile_n=128),),
    )


def _reduction(output_dtype: Literal["bf16", "fp32"]) -> FormulaKernelSpec:
    return FormulaKernelSpec.from_math(
        f"BF16 row sum to {output_dtype}", inputs=(Tensor("x", (_ROWS, _WIDTH), "bf16"),),
        outputs=(Tensor("y", (_ROWS,), output_dtype),),
        stages=(VectorStage("reduce_sum", ("x",), "y"),),
    )


def _cast_then_sum() -> FormulaKernelSpec:
    # The separate graph explicitly converts the full input before reducing.
    # It provides a control for sum(dtype=float32) without assuming its implementation.
    shape = (_ROWS, _WIDTH)
    return FormulaKernelSpec.from_math(
        "explicit BF16 to FP32 cast then row sum", inputs=(Tensor("x", shape, "bf16"),),
        intermediates=(Tensor("converted", shape, "fp32"),), outputs=(Tensor("y", (_ROWS,), "fp32"),),
        stages=(VectorStage("elementwise", ("x",), "converted"), VectorStage("reduce_sum", ("converted",), "y")),
        die_sram_capacity_bytes=0,
    )


def _gated_pair(fused: bool) -> FormulaKernelSpec:
    shape = (_ROWS, _WIDTH)
    return FormulaKernelSpec.from_math(
        "fused SwiGLU" if fused else "separate SiLU and multiply",
        inputs=(Tensor("gate", shape, "bf16"), Tensor("up", shape, "bf16")),
        outputs=(Tensor("y", shape, "bf16"),), intermediates=(Tensor("silu", shape, "bf16"),),
        stages=(
            VectorStage("elementwise", ("gate",), "silu", ops_per_element=4),
            VectorStage("elementwise", ("silu", "up"), "y"),
        ),
        # A standalone SiLU must materialize every row before the next launch.
        # The fused operator keeps each tile in UB.
        sram_verified=fused,
    )


def _assert_measurement(card: RooflineScorecard, samples: list[float]) -> None:
    assert len(samples) >= 20 and all(math.isfinite(us) and us > 0 for us in samples)
    assert card.measured_us.value == median(samples)
    assert card.l_star_us <= card.measured_us.value * 1.02, card.diagnosis
    assert card.physics_consistent.value
    assert math.isfinite(card.mbu.value) and card.mbu.value > 0
    assert math.isfinite(card.achieved_tflops.value) and card.achieved_tflops.value > 0
    if card.cube_flops:
        assert math.isfinite(card.mfu.value) and card.mfu.value > 0
    else:
        assert card.mfu.value == 0 and card.theoretical_max_mfu == 0


def test_formula_roofline_on_one_leased_die() -> None:
    """Capture once per workload. Only event-delimited device graph replay is timed."""
    mask = os.environ["ASCEND_RT_VISIBLE_DEVICES"].strip()
    assert mask.isdecimal(), "A single explicit physical device must be leased before importing torch_npu"
    import torch
    import torch_npu

    npu = torch_npu.npu
    assert npu.device_count() == 1
    npu.set_device(0)  # Local ordinal inside the single-device mask.
    torch.manual_seed(0)
    sku = npu.get_device_name(0)
    device = torch.device("npu", 0)
    stream = npu.Stream()
    print("S5_DEVICE", json.dumps({
        "sku": sku, "visible_physical_id": mask, "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__), "clock": "NPU event graph replay, microseconds per call",
        "warmups": _WARMUPS, "samples": _SAMPLES,
    }))

    def measure(spec: FormulaKernelSpec, run: Callable[[int], torch.Tensor],
                blocks: int = 1) -> tuple[RooflineScorecard, torch.Tensor]:
        graph = npu.NPUGraph()
        with npu.stream(stream):
            for i in range(_WARMUPS):
                run(i % blocks)
            stream.synchronize()
            with npu.graph(graph, stream=stream):
                # Keep results alive until after replay and correctness checks.
                outputs = [run(i) for i in range(blocks)]
            for _ in range(_WARMUPS):
                graph.replay()
            stream.synchronize()
            start, stop = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
            samples: list[float] = []
            for _ in range(_SAMPLES):
                start.record(stream)
                graph.replay()
                stop.record(stream)
                stream.synchronize()
                samples.append(float(start.elapsed_time(stop)) * 1000 / blocks)
        card = score_measured_kernel(evaluate_formula_kernel(spec, sku), median(samples))
        print("S5_LIVE", json.dumps({"scorecard": card.to_dict(), "samples_us": samples,
                                     "blocks_per_graph": blocks}, allow_nan=False, sort_keys=True), flush=True)
        _assert_measurement(card, samples)
        return card, outputs[-1]

    # Eight distinct 32 MiB matrices exceed the die's L2. A repeated resident
    # 32 MiB weight would not be a measurement of the compulsory-read ledger.
    weights = [torch.full((_DIM, _DIM), (i + 1) / _RING, device=device, dtype=torch.bfloat16)
               for i in range(_RING)]
    for m in (_DIM, 32):
        x = torch.full((m, _DIM), 0.25, device=device, dtype=torch.bfloat16)
        npu.synchronize()

        def multiply(index: int, activation: torch.Tensor = x) -> torch.Tensor:
            return torch.mm(activation, weights[index].t())

        card, result = measure(_matmul(m), multiply, _RING)
        torch.testing.assert_close(result, torch.full_like(result, _DIM / 4), rtol=0, atol=0)
        if m == _DIM:
            assert card.regime == "compute_bound" and card.dominant_pipe == "cube"
        else:
            assert card.regime in ("launch_bound", "hbm_bound")
    data = torch.full((_ROWS, _WIDTH), 0.5, device=device, dtype=torch.bfloat16)
    npu.synchronize()
    direct, bf16_sums = measure(_reduction("bf16"), lambda _: data.sum(dim=-1))
    reduction, sums = measure(_reduction("fp32"), lambda _: data.sum(dim=-1, dtype=torch.float32))
    two_stage, cast_sums = measure(_cast_then_sum(), lambda _: data.float().sum(dim=-1))
    for row in (direct, reduction, two_stage):
        assert row.regime == "hbm_bound" and row.dominant_pipe == "hbm"
    assert two_stage.compulsory_hbm_bytes - reduction.compulsory_hbm_bytes == 2 * _ROWS * _WIDTH * 4
    torch.testing.assert_close(sums, torch.full_like(sums, _WIDTH / 2), rtol=0, atol=0)
    torch.testing.assert_close(bf16_sums.float(), sums, rtol=0, atol=0)
    torch.testing.assert_close(cast_sums, sums, rtol=0, atol=0)

    packed = torch.randn((_ROWS, 2 * _WIDTH), device=device, dtype=torch.bfloat16)
    gate, up = (half.contiguous() for half in packed.chunk(2, dim=-1))
    npu.synchronize()
    separate, pair = measure(_gated_pair(False), lambda _: torch.nn.functional.silu(gate) * up)
    fused, combined = measure(_gated_pair(True), lambda _: torch_npu.npu_swiglu(packed, dim=-1))
    torch.testing.assert_close(combined.float(), pair.float(), rtol=0.02, atol=0.02)
    assert separate.regime == fused.regime == "hbm_bound"
    assert fused.spill_bytes == 0 and separate.spill_bytes == gate.numel() * gate.element_size()
    assert separate.compulsory_hbm_bytes - fused.compulsory_hbm_bytes == 2 * separate.spill_bytes
    assert fused.l_star_us < separate.l_star_us
