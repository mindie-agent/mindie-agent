# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit, disjoint source windows. No timing value participates in model selection."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from mindie_agent.feature_design.api import read_graph
from mindie_agent.integrations.api import TraceWindow

from .cases import A3, A5, FIXTURES, Record

Phase = Literal["prefill", "decode"]
Basis = Literal["capture", "shape", "structure", "control"]
STEP_SUMMARY = "trace_structure/cann/ASCEND_PROFILER_OUTPUT/step_trace_time.csv"


@dataclass(frozen=True, slots=True)
class Projection:
    family: str
    model: str | Record
    sku: str
    precision: str
    tp: int = 1
    pp: int = 1
    dp: int = 1
    ep: int = 1
    batch: int = 1
    tokens: int = 4096
    layer: int = 0
    depth: int = 1
    basis: Basis = "capture"
    mla: bool = False
    host_lookup: bool = False

    def request(self) -> Record:
        mesh = dict(
            tp=[self.tp], pp=[self.pp], dp=[self.dp], ep=[self.ep], pcp=[1], dcp=[1], etp=[1]
        )
        features: Record = {}
        if self.mla:
            features["mla"] = ["decode"]
        if self.host_lookup:
            features["lookup"] = ["host"]
        r: Record = dict(
            model=self.model,
            hardware=dict(devices=self.tp * self.pp * self.dp, sku=self.sku),
            workload=dict(batch=self.batch, input_tokens=self.tokens, output_tokens=2),
            features=features,
            search=dict(mesh=mesh),
            assume=list(read_graph(self.model).assumptions),
            slo=dict(ttft_ns=1200000000000, tpot_ns=5000000000),
        )
        if self.precision.startswith("Eco-Tech/"):
            r["checkpoint"] = self.precision
        elif self.precision == "MXFP8":
            r["precision"] = dict(linear="MXFP8")
        else:
            r["quant_recipes"] = [self.precision]
        return r


@dataclass(frozen=True, slots=True)
class Case:
    relative: str
    projection: Projection
    window: TraceWindow

    @property
    def path(self) -> Path:
        return FIXTURES / self.relative

    @property
    def key(self) -> str:
        return f"{self.relative.removesuffix('.csv').replace('/', '-')}-{self.window.start}-{self.window.stop}"


def _linear(n: int, k: int, count: int = 1) -> Record:
    return dict(
        hidden=k,
        layers=[dict(matrices=[dict(role="linear", rows=n, cols=k)]) for _ in range(count)],
    )


def _gqa(hidden: int, heads: int, kv: int, d: int) -> Record:
    return dict(
        hidden=hidden,
        layers=[dict(edges=[dict(kind="kv", owner=0, width=2 * kv * d, mac=2 * heads * d)])],
    )


def _gated_delta() -> Record:
    # 18 recurrent state updates and six GQA rows per forward. Q/K/V
    # shapes supply head dimensions. State traffic assumes one read/write.
    layers: list[Record] = []
    for i in range(24):
        edge = (
            dict(kind="kv", owner=i, width=512, mac=2048)
            if i % 4 == 3
            else dict(kind="state", owner=i, width=8 * 128 * 128, mac=2 * 8 * 128 * 128)
        )
        layers.append(dict(edges=[edge]))
    return dict(hidden=1024, layers=layers)


def matrix() -> tuple[Case, ...]:
    cases: list[Case] = []

    def add(
        path: str,
        p: Projection,
        start: int,
        stop: int,
        phase: Phase = "decode",
        *,
        full_layer: bool = False,
    ) -> None:
        cases.append(
            Case(
                path,
                p,
                TraceWindow(
                    phase,
                    "rows",
                    start,
                    stop,
                    "layers" if full_layer else "excerpt",
                    p.layer,
                    p.layer + p.depth,
                ),
            )
        )

    def body(
        path: str,
        p: Projection,
        lo: int,
        hi: int,
        vocab: int,
        hidden: int,
        indices: int,
        logits: int,
    ) -> None:
        # The layer ledger intentionally excludes embedding and vocabulary
        # endpoints. Give each its own ABI-derived projection, including
        # padding of index rows and a last-token-only head when present.
        lookup = dict(
            hidden=hidden,
            layers=[dict(edges=[dict(kind="lookup", owner=0, width=hidden, rows=vocab, limit=1)])],
        )
        if indices:
            add(
                path,
                Projection(p.family, lookup, p.sku, "BF16", batch=indices, basis="shape"),
                lo,
                lo + 1,
            )
        add(path, p, lo + int(bool(indices)), hi - int(bool(logits)))
        if logits:
            add(
                path,
                Projection(
                    p.family, _linear(vocab, hidden), p.sku, "BF16", batch=logits, basis="shape"
                ),
                hi - 1,
                hi,
            )

    a = "attention_cache_contracts/"
    d = Projection(
        "DeepSeek V4 Flash",
        "deepseek-v4-flash-0731",
        A3,
        "Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp",
        tp=8,
        ep=8,
    )
    g = Projection("GLM-5.3", "glm-5.3", A3, "Eco-Tech/GLM-5.3-w8a8", tp=8, pp=2, ep=8, mla=True)
    k = Projection(
        "Kimi K3 MLA",
        "kimi-k3",
        A5,
        "Eco-Tech/Kimi-K3-w4a8",
        tp=8,
        ep=8,
        pp=3,
        layer=3,
        mla=True,
        tokens=16384,
    )
    q35 = Projection(
        "Qwen3.5",
        "qwen3.5-35b-a3b",
        A3,
        "Eco-Tech/Qwen3.5-35B-A3B-w8a8-mtp",
        tp=4,
        ep=4,
        tokens=8192,
        layer=3,
    )
    q36 = Projection(
        "Qwen3.6", "qwen3.6-27b", A3, "Eco-Tech/Qwen3.6-27B-w8a8", tp=4, tokens=8192, layer=3
    )
    q38 = Projection(
        "Qwen3.8", "qwen3.8-27b", A5, "Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8", tokens=16384, layer=3
    )
    flash = Projection(
        "GLM-5.3 Flash",
        "glm-5.3-flash",
        A5,
        "Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8",
        tp=8,
        ep=8,
        batch=16,
    )
    add(a + "a3_deepseek_v4f.csv", d, 0, 2, "prefill")
    for i, layer in enumerate((2, 3)):
        add(a + "a3_deepseek_v4f_compressed.csv", replace(d, layer=layer), i, i + 1, "prefill")
    add(a + "a3_glm53.csv", g, 0, 3, "prefill")
    add(a + "a3_glm53_prolog_no_index.csv", g, 0, 1, "prefill")
    add(a + "a3_glm53_decode.csv", g, 0, 2)
    add(a + "a3_glm53_decode.csv", replace(g, layer=1), 2, 3)
    for i, batch in enumerate((1, 64)):
        add(a + "a3_kimi_four_layer_mla.csv", replace(k, sku=A3, batch=batch), i, i + 1)
    for i, (batch, tokens) in enumerate(((1, 4096), (1, 16384), (32, 16384))):
        add(a + "a5_kimi_mla31.csv", replace(k, batch=batch, tokens=tokens), i, i + 1)
    add(a + "a3_qwen35.csv", q35, 0, 2, "prefill")
    add(a + "a3_qwen35.csv", q35, 2, 3, "prefill")
    add(a + "a3_qwen36.csv", q36, 0, 2, "prefill")
    add(a + "a5_qwen38.csv", q38, 0, 2, "prefill")
    add(a + "a5_qwen38.csv", q38, 2, 3, "prefill")
    add(a + "a5_qwen38.csv", q38, 3, 4)
    add(
        a + "a5_fia_paged_probe.csv",
        Projection("FIA paged", _gqa(5120, 24, 4, 256), A5, "BF16", batch=4, basis="shape"),
        0,
        1,
    )
    add(
        a + "qwen3_8b_s1.csv",
        Projection("Qwen3 8B", _gqa(4096, 32, 8, 128), A3, "BF16", tokens=2048, basis="shape"),
        0,
        2,
        "prefill",
    )
    d2 = Projection("DeepSeek V2 Lite", "deepseek-v2-lite", A3, "BF16", tokens=2048)
    add(a + "dsv2lite_s1.csv", d2, 0, 2, "prefill")
    add(a + "dsv2lite_s1.csv", replace(d2, batch=4), 2, 3, "prefill")
    b = "body_attention/kimi_a5_full_model.csv"
    kb = replace(k, precision="Eco-Tech/Kimi-K3-w4a8-mxfp", tokens=8192)
    add(b, replace(kb, layer=0), 0, 2, "prefill")
    add(b, kb, 2, 6, "prefill")
    add(b, replace(kb, layer=0), 6, 7)
    add(b, kb, 7, 8)
    for file, spec, cut in (("a3_qwen35", q35, 4), ("a3_qwen36", q36, 4), ("a5_qwen38", q38, 2)):
        url = f"body_fused/{file}.csv"
        add(url, replace(spec, layer=0), 0, cut, "prefill")
        add(url, replace(spec, layer=0, tokens=16384), cut, cut + 2)
    add("body_fused/kimi_a5_norm_gate.csv", replace(kb, layer=0), 0, 1, "prefill")
    add("body_fused/kimi_a5_norm_gate.csv", replace(kb, layer=0), 1, 2)
    service = replace(q36, sku=A5, tp=2, batch=4, tokens=4096, layer=0)
    add("graph_execution/op_summary.csv", service, 0, 9)
    add("graph_execution/task_time.csv", replace(service, basis="control"), 0, 8)
    add("hccl/glm_flash_tp8_c16_hccl.csv", flash, 0, 5)
    add("hccl/qwen36_tp2_c12_layer0.csv", replace(service, batch=48), 0, 32, full_layer=True)
    add(
        "kernel_inventory/a3_kernel_details.csv",
        Projection(
            "A3 inventory",
            dict(
                hidden=3584,
                layers=[
                    dict(edges=[dict(kind="lookup", owner=i, width=width, rows=n, limit=1)])
                    for i, (n, width) in enumerate(((131072, 128), (131072, 128), (38016, 3584)))
                ],
            ),
            A3,
            "BF16",
            tokens=8192,
            depth=3,
            basis="shape",
        ),
        0,
        32,
        "prefill",
    )
    add("kernel_inventory/a5_op_summary.csv", replace(kb, layer=0), 0, 32, "prefill")
    add("kernel_inventory/a5_task_time.csv", replace(q38, layer=0, pp=4, basis="control"), 0, 32)
    for i in range(6):
        # Three capture identities, two distinct native ABIs per identity.
        add(
            "native_body_contracts/glm78_packed_prolog.csv",
            replace(
                g,
                family="GLM-5.3 78L Prolog",
                tp=16,
                ep=16,
                precision="W4A8_DYNAMIC",
                pp=1,
                batch=12 if i < 4 else 48,
                layer=i % 2,
            ),
            i,
            i + 1,
        )
    add(
        "native_body_contracts/v41_a3_dispatch_ffn_combine.csv",
        Projection(
            "DeepSeek V4.1 Flash",
            "deepseek-v4.1-flash",
            A3,
            "W8A8_DYNAMIC",
            dp=16,
            ep=16,
            batch=1024,
            layer=3,
            host_lookup=True,
        ),
        0,
        1,
    )
    qbmm = Projection("R64 QBMM", _linear(6144, 16384), A5, "MXFP8", tokens=1024, basis="shape")
    add("r64_qbmm_dual_load/kernel_details.csv", qbmm, 0, 1)
    add("r64_qbmm_dual_load/kernel_details.csv", qbmm, 1, 2, "prefill")
    # The packed 656 B cache row and 64*(576+512) pair MACs come from
    # the actual SFA signatures. The width is in two-byte storage units.
    sfa = Projection(
        "R64 SFA Service",
        dict(
            hidden=6144,
            layers=[
                dict(edges=[dict(kind="kv", owner=0, width=328, limit=2048, mac=64 * (576 + 512))])
            ],
        ),
        A5,
        "BF16",
        tokens=1024,
        basis="shape",
    )
    sfa_path = "r64_sfa_service/kernel_details.csv"
    add(sfa_path, replace(sfa, tokens=1056), 0, 1)
    for i in range(1, 4):
        add(sfa_path, sfa, i, i + 1, "prefill")
    add("structure_contracts/a5_tensor_contracts.csv", replace(q38, layer=0), 0, 3, "prefill")
    add("structure_contracts/a5_tensor_contracts.csv", replace(q38, layer=0), 3, 4)

    # Sanitized structural fixtures have silicon clocks, but no authoritative
    # SKU suffix or deployment. These are explicit structural hypotheses.
    t = "trace_structure/"
    cann = replace(k, layer=0, depth=4, batch=32, basis="structure")
    body(t + "cann/ASCEND_PROFILER_OUTPUT/kernel_details.csv", cann, 0, 195, 40960, 7168, 17, 17)
    body(t + "cann/ASCEND_PROFILER_OUTPUT/kernel_details.csv", cann, 195, 212, 40960, 7168, 17, 17)
    dense = Projection(
        "Dense GQA", "qwen3-32b", A3, "W8A8_DYNAMIC", tp=2, batch=4, basis="structure"
    )
    for fwd in (1, 2):
        body(
            t + f"dense_gqa/kernel_details_64_{fwd}_1.csv",
            replace(dense, depth=53),
            0,
            160,
            75968,
            5120,
            4,
            0,
        )
        body(
            t + f"dense_gqa/kernel_details_64_{fwd}_2.csv",
            replace(dense, layer=53, depth=11),
            0,
            34,
            75968,
            5120,
            0,
            4,
        )
        local = 1 if fwd == 1 else 4
        body(
            t + f"kda/kernel_details_45_{fwd}_1.csv",
            replace(flash, tp=1, dp=8, batch=8 * local, depth=45, basis="structure"),
            0,
            95,
            154880,
            4096,
            local,
            local,
        )
    for i, batch in enumerate((1, 5)):
        body(
            t + "gated_delta/kernel_details.csv",
            Projection(
                "Gated Delta", _gated_delta(), A3, "BF16", batch=batch, depth=24, basis="structure"
            ),
            i * 50,
            (i + 1) * 50,
            124160,
            1024,
            1 if not i else 8,
            batch,
        )
    mla = Projection(
        "MLA",
        "deepseek-v3.2",
        A3,
        "W8A8_DYNAMIC",
        tp=2,
        ep=2,
        pp=8,
        depth=3,
        basis="structure",
        mla=True,
    )
    for lo, hi, batch in ((0, 85, 58), (85, 161, 1)):
        body(t + "mla/kernel_details.csv", replace(mla, batch=batch), lo, hi, 64640, 7168, batch, 1)
    for i, batch in enumerate((16, 8)):
        body(
            t + "pipeline/kernel_details.csv",
            replace(mla, family="Pipeline MLA", batch=batch, tp=4, ep=4, pp=4, depth=2),
            i * 65,
            i * 65 + 65,
            32320,
            7168,
            batch,
            0,
        )
        body(
            t + "routed_experts/kernel_details.csv",
            Projection(
                "Routed experts",
                "glm-5.1",
                A5,
                "Eco-Tech/GLM-5.1-w4a4c8-mxfp4",
                tp=8,
                ep=8,
                depth=16,
                basis="structure",
                mla=True,
            ),
            i * 34,
            i * 34 + 34,
            19360,
            6144,
            1,
            1,
        )
    add(
        t + "single_operator/kernel_details.csv",
        Projection(
            "Dense MatMul", _linear(5120, 25600, 6), A3, "BF16", batch=16, depth=6, basis="shape"
        ),
        0,
        6,
    )
    for lo, hi in ((0, 4), (4, 8), (8, 16), (16, 24)):
        body(
            t + "speculative/kernel_details.csv",
            replace(
                mla,
                family="Speculative MLA",
                model="deepseek-v3.2",
                batch=10,
                tp=4,
                ep=4,
                pp=4,
                layer=0 if lo >= 8 else 3,
                depth=3 if lo >= 8 else 1,
            ),
            lo,
            hi,
            32320,
            7168,
            10,
            10 if lo >= 8 else 5,
        )
    add(
        t + "unresolved_mixer/kernel_details.csv",
        Projection(
            "Unresolved mixer",
            "qwen3-next-80b-a3b",
            A3,
            "W8A8_DYNAMIC",
            tp=8,
            ep=8,
            tokens=478,
            depth=2,
            basis="structure",
        ),
        0,
        80,
        "prefill",
    )
    return tuple(cases)
