# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Direct, paired NPU evidence for local Decode changes, without a speedup assertion."""

from __future__ import annotations

import json
import math
import os
from statistics import median

import pytest
from tests.profiler.live_npu_bench_support import require_live_npu


@pytest.mark.live_npu
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
@pytest.mark.parametrize("batch", [1, 16])
def test_decode_residual_norm_pairs(batch: int) -> None:
    """Time replayed graphs with identical inputs, outputs and alternating order."""
    torch, torch_npu = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    width, eps = 2048, 1e-6
    rng = torch.Generator().manual_seed(870 + batch)
    x, residual = (torch.randn((batch, width), generator=rng).to(torch.bfloat16).to(device) for _ in range(2))
    gamma = (torch.randn((width,), generator=rng) * 0.1).to(torch.bfloat16).to(device)
    shifted = 1.0 + gamma
    stream = torch.npu.Stream()
    # This sum must remain available as a residual, even for the fused variant.
    reference = x.float() + residual.float()
    expected = reference * torch.rsqrt(reference.square().mean(-1, keepdim=True) + eps) * shifted.float()
    torch.npu.synchronize()
    variants = ("separate", "add_rms_norm", "prepared_gamma")
    with torch.npu.stream(stream):
        def evaluate(variant: str):
            if variant == "separate":
                summed = x + residual
                return torch_npu.npu_rms_norm(summed, 1.0 + gamma, epsilon=eps)[0], summed
            weight = shifted if variant == "prepared_gamma" else 1.0 + gamma
            norm, _, summed = torch_npu.npu_add_rms_norm(x, residual, weight, eps)
            return norm, summed

        graphs = {key: torch.npu.NPUGraph() for key in variants}
        # Amortize the Python replay call over a graph of identical blocks.
        # Keep one output of each kind live and check it after replay.
        blocks = 32
        outputs = {}
        for key in variants:
            for _ in range(3):
                evaluate(key)
            stream.synchronize()
            with torch.npu.graph(graphs[key], stream=stream):
                for _ in range(blocks):
                    outputs[key] = evaluate(key)
            graphs[key].replay()
        stream.synchronize()
        for norm, summed in outputs.values():
            torch.testing.assert_close(summed, reference.to(torch.bfloat16), rtol=0, atol=0)
            torch.testing.assert_close(norm.float(), expected, rtol=0.02, atol=0.02)
        torch.testing.assert_close(outputs["add_rms_norm"][0], outputs["prepared_gamma"][0], rtol=0, atol=0)
        repetitions = 32
        timings: dict[str, list[float]] = {key: [] for key in variants}
        start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for sample in range(24):
            rotated = variants[sample % 3:] + variants[:sample % 3]
            for key in (rotated if sample % 2 == 0 else rotated[::-1]):
                start.record(stream)
                for _ in range(repetitions):
                    graphs[key].replay()
                stop.record(stream)
                stream.synchronize()
                us = start.elapsed_time(stop) * 1000 / (repetitions * blocks)
                assert math.isfinite(us) and us > 0
                timings[key].append(us)
    print("DECODE_AB", json.dumps({
        "sku": torch.npu.get_device_name(device.index), "batch": batch, "width": width, "dtype": "bf16",
        "runtime": torch_npu.__version__, "clock": "npu_event_graph_replay_us",
        "replays_per_sample": repetitions, "blocks_per_graph": blocks,
        "samples": timings, "median": {k: median(v) for k, v in timings.items()},
    }, allow_nan=False))
