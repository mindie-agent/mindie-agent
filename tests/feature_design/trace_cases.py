# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit projections of real profiler fixtures. Deployment arguments are hypotheses."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from mindie_agent.feature_design.api import read_graph
from mindie_agent.integrations.api import TraceWindow

from .cases import A3, A3B, A5, FIXTURES, Record

CASES = (
    "deepseek",
    "fused_moe",
    "fused_unsealed",
    "glm",
    "kimi",
    "kimi_expand",
    "qwen",
    "collectives",
    "layer",
)


def capture(name: str) -> tuple[Path, Record, TraceWindow]:
    folder = FIXTURES / "attention_cache_contracts"
    batch, tokens, pp = 1, 4096, 1
    tp, ep, dp = 8, 8, 1
    phase: Literal["prefill", "decode"] = "decode"
    scope: Literal["excerpt", "layers"] = "excerpt"
    start, stop, layer = 0, 2, 0
    features: Record = {}
    if name == "deepseek":
        model, sku = "deepseek-v4-flash-0731", A3
        source = folder / "a3_deepseek_v4f.csv"
        phase = "prefill"
        precision: Record = dict(checkpoint="Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp")
    elif name in ("fused_moe", "fused_unsealed"):
        model, sku = "deepseek-v4.1-flash", A3B if name == "fused_moe" else A3
        # Observed 64 local rows, 24 local experts. This equivalent token count
        # represents the kernel geometry, not 1024 concurrent client requests.
        tp, ep, dp, batch, stop, layer = 1, 16, 16, 16 * 64, 1, 3
        source = FIXTURES / "native_body_contracts" / "v41_a3_dispatch_ffn_combine.csv"
        precision = dict(quant_recipes=["W8A8_DYNAMIC"])
        features = dict(lookup=["host"])
    elif name == "glm":
        model, sku = "glm-5.3", A3
        source = folder / "a3_glm53_decode.csv"
        features = dict(mla=["decode"])
        pp = 2
        precision = dict(checkpoint="Eco-Tech/GLM-5.3-w8a8")
    elif name in ("kimi", "kimi_expand"):
        model, sku = "kimi-k3", A5
        source = folder / "a5_kimi_mla31.csv"
        start, stop, layer, tokens, pp = 1, 2, 3, 16384, 3
        features = dict(mla=["decode" if name == "kimi" else "expand"])
        precision = dict(checkpoint="Eco-Tech/Kimi-K3-w4a8")
    elif name == "qwen":
        model, sku = "qwen3.8-27b", A5
        source = folder / "a5_qwen38.csv"
        layer, tokens, tp, ep = 3, 16384, 1, 1
        phase = "prefill"
        precision = dict(checkpoint="Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8")
    elif name == "layer":
        model, sku = "qwen3.6-27b", A5
        source = FIXTURES / "hccl" / "qwen36_tp2_c12_layer0.csv"
        # The layer has 48 matrix rows at concurrency 12.
        tp, ep, stop, batch = 2, 1, 32, 48
        scope = "layers"
        precision = dict(checkpoint="Eco-Tech/Qwen3.6-27B-w8a8")
    elif name == "collectives":
        model, sku = "glm-5.3-flash", A5
        source = FIXTURES / "hccl" / "glm_flash_tp8_c16_hccl.csv"
        batch, stop = 16, 5
        precision = dict(checkpoint="Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8")
    else:
        raise ValueError(name)
    mesh = dict(tp=[tp], pp=[pp], dp=[dp], pcp=[1], dcp=[1], ep=[ep], etp=[1])
    request: Record = dict(
        model=model,
        hardware=dict(devices=tp * dp * pp, sku=sku),
        workload=dict(batch=batch, input_tokens=tokens, output_tokens=2),
        features=features,
        slo=dict(ttft_ns=1200000000000, tpot_ns=5000000000),
        search=dict(mesh=mesh),
        assume=list(read_graph(model).assumptions),
    )
    if name in ("fused_unsealed", "layer"):
        request["envelope"] = dict(calibration_overlay="base")
    return (
        source,
        request | precision,
        TraceWindow(phase, "rows", start, stop, scope, layer, layer + 1),
    )
