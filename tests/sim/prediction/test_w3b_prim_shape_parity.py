# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave I-3 physical launch shape parity tests (MC2, mHC, AttnRes, GDN/KDA, MLA)."""

from __future__ import annotations

from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
)

_A3, _A5 = "Ascend910_9362", "Ascend950DT_9582"


def _compile(
    model: str, sku: str, options: dict[str, object], *, batch: int = 4, kv_pool_num_blocks: int | None = None,
):
    tp = int(options.get("tp", 1))
    dp = int(options.get("dp", 1))
    ep = int(options.get("ep", 1))
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp * dp, ep, 1)),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep),
        opt=OptimizationSpec(
            quant=str(options["quant"]) if "quant" in options else UNSET,
            moe_comm_mode=str(options["moe_comm_mode"]) if "moe_comm_mode" in options else UNSET,
        ),
        expert=ExpertOverrides(layers=int(options["layers"]) if "layers" in options else UNSET),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    plan = admit_and_compile_step(
        resolve_step(scenario, DecodeRequest(bs=batch, ctx=512)), evaluate=False, kv_pool_num_blocks=kv_pool_num_blocks,
    ).physical_plan
    assert plan.verify_work_conservation().value.is_clean
    return plan.kernels_by_rank[0][1]


def _shapes_by_abi(kernels):
    out: dict[str, list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]] = {}
    for k in kernels:
        abi = str(k.abi_binding.abi_id or k.spec.kind)
        inp = tuple(k.input_ports[0].physical_shape) if k.input_ports else ()
        p_out = tuple(k.output_ports[0].physical_shape) if k.output_ports else ()
        l_out = tuple(k.output_ports[0].logical_shape) if k.output_ports else ()
        out.setdefault(abi, []).append((inp, p_out, l_out))
    return out


def test_mc2_v2_v3_gdn_fia_and_swiglu_quant_shapes() -> None:
    """Verify MC2 V2/V3 capacity storage_shape propagation, GDN/Conv1d/FIA/Mul views, and logical conservation."""
    ops = _compile("qwen3.6-35b-a3b", _A5, {"layers": 4, "tp": 4, "ep": 4, "quant": "bf16"})
    q36 = _shapes_by_abi(ops)
    assert any(i == (1, 2048) and o == (32, 2048) and lo[0] < 32 for i, o, lo in q36["aclnnMoeDistributeDispatchV2"])
    assert any(i == (32, 2048) and o == (1, 2048) for i, o, _ in q36["aclnnMoeDistributeCombineV2"])
    assert any(i == (32, 2048) and o == (32, 1024) for i, o, _ in q36["aclnnGroupedMatmul"])
    assert any(i == (4, 2048) and o == (4, 2048) for i, o, _ in q36["aclnnCausalConv1d"])
    # Four Q/K and eight V heads per TP rank, with 128 channels per head.
    gdns = [k for k in ops if k.abi_binding.abi_id == symbols.RecurrentGatedDeltaRuleV2]
    assert gdns
    for gdn in gdns:
        assert [(p.port_name, p.physical_shape) for p in gdn.input_ports[:3]] == [
            ("query", (4, 4, 128)), ("key", (4, 4, 128)), ("value", (4, 8, 128)),
        ]
        assert gdn.output_ports[0].physical_shape == (4, 8, 128)
    assert any(i == (4, 4, 256) and o == (4, 4, 256) for i, o, _ in q36["aclnnFusedInferAttentionScore"])
    assert any(i in {(4, 1), (4,)} and o == (4, 2048) for i, o, _ in q36["aclnnMul"])

    glm = _shapes_by_abi(_compile(
        "glm-5.3-flash", _A5, {"layers": 4, "dp": 4, "tp": 1, "ep": 4, "quant": "w8a8_mxfp8", "moe_comm_mode": "mc2"},
    ))
    assert any(len(i) == 2 and o[0] == 128 and lo[0] < 128 for i, o, lo in glm["aclnnMoeDistributeDispatchV2"])
    assert any(i[0] == 128 and o[0] == 128 and lo[0] < 128 for i, o, lo in glm["aclnnGroupedMatmulSwigluQuantV2"])
    assert any(i[0] == 128 for i, _, _ in glm["aclnnMoeDistributeCombineV2"])


def test_attnres_kda_mla_mhc_cast_and_gbsa_shapes() -> None:
    """Verify AttnRes, KDA operands, Cast slices, MLAPO cache views, dynamic mHC, and GBSA queries."""
    k31 = {k.occurrence_key[-1]: k for k in _compile("kimi-k3.1", _A5, {"layers": 4, "tp": 2, "ep": 2, "quant": "bf16"})}
    assert k31["s0.l1.ffn.attn_res_fwd"].input_ports[0].physical_shape == (14336,)
    assert k31["s0.l1.ffn.attn_res_fwd"].output_ports[0].physical_shape == (14336,)
    kda = k31["s0.l0.recurrent_scan0"]
    assert [(p.port_name, p.physical_shape) for p in kda.input_ports[:3]] == [
        ("q", (4, 48, 128)), ("k", (4, 48, 128)), ("v", (4, 48, 128)),
    ]
    assert kda.output_ports[0].logical_shape == (4, 48, 128)
    assert kda.output_ports[0].physical_shape == (24576,)
    assert k31["s0.l1.shared.swiglu.gate"].input_ports[0].physical_shape == (4, 3072)

    dsv32 = {k.occurrence_key[-1]: k for k in _compile(
        "deepseek-v3.2", _A3, {"layers": 4, "tp": 8, "ep": 8, "quant": "w8a8"}, kv_pool_num_blocks=1024,
    )}
    # MLAPO returns both paged KV destinations by alias, while queries and
    # normalized Q use the four live token rows.
    assert [(port.port_name, port.physical_shape) for port in dsv32["s0.l0.mla_prolog.native"].output_ports] == [
        ("q_out", (4, 16, 512)), ("kv_cache_out", (1024, 128, 1, 512)), ("q_rope_out", (4, 16, 64)),
        ("kr_cache_out", (1024, 128, 1, 64)), ("norm", (4, 1536)),
    ]
    assert dsv32["s0.l0.indexer"].output_ports[0].physical_shape == (4, 1, 2048)
    assert dsv32["s0.l0.v_expand"].input_ports[0].physical_shape == (4, 16, 512)
    assert dsv32["s0.l0.v_expand"].output_ports[0].physical_shape == (4, 16, 128)

    dsv41 = _shapes_by_abi(_compile("deepseek-v4.1-flash", _A5, {"layers": 4, "dp": 4, "tp": 1, "ep": 4, "quant": "w8a8"}, batch=8))
    assert any(len(i) == 3 and i[0] == 1 and len(o) == 4 and o[0] == 1 for abi, ps in dsv41.items() if "post" in abi.lower() for i, o, _ in ps)
    assert any(len(i) == 3 and len(o) == 2 for abi, ps in dsv41.items() if "pre" in abi.lower() for i, o, _ in ps)

    gbsa = next(k for k in _compile("minimax-m3.1-flash", _A3, {"layers": 4, "tp": 4, "ep": 4, "quant": "bf16"})
                if k.family in {"attention", "gqa"} and "GenericBlockSparseAttention" in str(k.abi_binding.abi_id))
    assert gbsa.input_ports[0].physical_shape == gbsa.output_ports[0].physical_shape == (4, 16, 128)
