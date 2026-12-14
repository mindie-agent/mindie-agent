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

from dataclasses import replace

from mindie_agent.sim.api import compose_case
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, StepRequest
from mindie_agent.sim.ir.bindings import SimulationAdmissionMode
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
)
from mindie_agent.sim.ir.op_execution_contracts import EMPTY_OP_EXECUTION_CONTRACT
from mindie_agent.sim.prediction.frontend.mc2_fullmesh_calls import lower_fullmesh_logical
from mindie_agent.sim.prediction.frontend.moe_payloads import plain_dispatch_logical
from mindie_agent.sim.prediction.values.typed import produced_values_logical

_PROBE, _A3, _A5 = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE, "Ascend910_9362", "Ascend950DT_9582"


def _compile(model: str, sku: str, options: dict[str, object], *, batch: int = 4):
    case = compose_case(model, sku, options={"admission_mode": _PROBE, **options})
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 1, 512, batch, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(inv.program, inv)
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
    q36 = _shapes_by_abi(_compile("qwen3.6-35b-a3b", _A5, {"layers": 4, "tp": 4, "ep": 4, "quant": "bf16"}))
    assert any(i == (1, 2048) and o == (32, 2048) and lo[0] < 32 for i, o, lo in q36["aclnnMoeDistributeDispatchV2"])
    assert any(i == (32, 2048) and o == (1, 2048) for i, o, _ in q36["aclnnMoeDistributeCombineV2"])
    assert any(i == (32, 2048) and o == (32, 1024) for i, o, _ in q36["aclnnGroupedMatmul"])
    assert any(i == (4, 2048) and o == (4, 2048) for i, o, _ in q36["aclnnCausalConv1d"])
    assert any(i == (8192,) and o == (4, 8, 128) for i, o, _ in q36["aclnnRecurrentGatedDeltaRule"])
    assert any(i == (4, 4, 256) and o == (4, 4, 256) for i, o, _ in q36["aclnnFusedInferAttentionScore"])
    assert any(i in {(4, 1), (4,)} and o == (4, 2048) for i, o, _ in q36["aclnnMul"])

    glm = _shapes_by_abi(_compile(
        "glm-5.3-flash", _A5, {"layers": 4, "dp": 4, "tp": 1, "ep": 4, "quant": "w8a8_mxfp8", "moe_comm_mode": "mc2"},
    ))
    assert any(len(i) == 2 and o[0] == 128 and lo[0] < 128 for i, o, lo in glm["aclnnMoeDistributeDispatchV2"])
    assert any(i[0] == 128 and o[0] == 128 and lo[0] < 128 for i, o, lo in glm["aclnnGroupedMatmulSwigluQuantV2"])
    assert any(i[0] == 128 for i, _, _ in glm["aclnnMoeDistributeCombineV2"])

    case = compose_case("glm-5.3-flash", _A5, options={"layers": 4, "tp": 4, "ep": 4, "quant": "bf16", "admission_mode": _PROBE})
    layer = next(plan for plan in case.model.layer_plans if plan.num_experts)
    p = f"s0.l{layer.index}"
    (raw_d,), *_ = plain_dispatch_logical(
        prefix=p, plan=layer, stage=0, requests=(), deps=(p + ".pack",), mode="decode", tokens=4, latent=64, ep=4,
        collective_meta=(), dispatch_row_bytes=128, dispatch_exchange_bytes=384, dispatch_quant_meta=(), mask_meta=(),
        source_traffic=None, exchange_options={"ep_alltoall": False, "overlap": 0.0, "eplb": 1.0, "ranks_per_node": 4},
        exchange_factor=1.0, receive_rows=6, gate_row_cut=None, received_dtype="bf16", received_row_bytes=128,
        needs_reorder=False, phys_local_experts=layer.num_experts // 4,
    )
    stub = replace(raw_d, op_id=p + ".pack", data_deps=(), control_deps=(),
                   logical_outputs=raw_d.logical_outputs[:1], ports=EMPTY_OP_PORT_CONTRACT,
                   quant=EMPTY_OP_QUANT_CONTRACT, sharding=EMPTY_OP_SHARDING_CONTRACT, execution=EMPTY_OP_EXECUTION_CONTRACT)
    fm = lower_fullmesh_logical(
        (stub, raw_d, replace(stub, op_id=p + ".combine", data_deps=(p + ".expert_down",)), replace(stub, op_id=p + ".unpack", data_deps=(p + ".combine",))),
        selected={"dispatch_quant": "none"}, runtime=replace(case.runtime, moe_recipe="alltoall", kernels={}),
        prefix=p, tokens=4, top_k=layer.top_k, width=64, experts=layer.num_experts, ep=4, source_partitions=1,
        received_assignments=6.0, dtype="bf16", valid_tokens=2.0,
    )
    val = produced_values_logical(next(node for node in fm if node.op_id == p + ".dispatch"))[0]
    assert tuple(val["logical_shape"]) == (6, 64) and tuple(val["storage_shape"]) == (16 * min(layer.num_experts // 4, layer.top_k), 64)


def test_attnres_kda_mla_mhc_cast_and_gbsa_shapes() -> None:
    """Verify AttnRes/KDA 1D, Cast slice, MlaPreprocess/LightningIndexer/TransposeBMM, dynamic mHC, and GBSA query."""
    k31 = {k.occurrence_key[-1]: k for k in _compile("kimi-k3.1", _A5, {"layers": 4, "tp": 2, "ep": 2, "quant": "bf16"})}
    assert k31["s0.l1.ffn.attn_res_fwd"].input_ports[0].physical_shape == (14336,)
    assert k31["s0.l1.ffn.attn_res_fwd"].output_ports[0].physical_shape == (14336,)
    assert k31["s0.l0.recurrent_scan0"].input_ports[0].physical_shape == (73728,)
    assert k31["s0.l0.recurrent_scan0"].output_ports[0].physical_shape == (24576,)
    assert k31["s0.l1.shared.situ.gate"].input_ports[0].physical_shape == (4, 3072)

    dsv32 = {k.occurrence_key[-1]: k for k in _compile("deepseek-v3.2", _A3, {"layers": 4, "tp": 8, "ep": 8, "quant": "w8a8"})}
    # MLAPO exposes five distinct destinations. The indexer consumes the normalized Q projection.
    assert [(port.port_name, port.physical_shape) for port in dsv32["s0.l0.mla_prolog.native"].output_ports] == [
        ("q_out", (4, 16, 512)), ("kv_cache_out", (4, 1, 512)), ("q_rope_out", (4, 16, 64)),
        ("kr_cache_out", (4, 1, 64)), ("norm", (4, 1536)),
    ]
    assert dsv32["s0.l0.index_lightning"].output_ports[0].physical_shape == (4, 1, 2048)
    assert dsv32["s0.l0.v_expand"].input_ports[0].physical_shape == (4, 16, 512)
    assert dsv32["s0.l0.v_expand"].output_ports[0].physical_shape == (4, 16, 128)

    dsv41 = _shapes_by_abi(_compile("deepseek-v4.1-flash", _A5, {"layers": 4, "dp": 4, "tp": 1, "ep": 4, "quant": "w8a8"}, batch=8))
    assert any(len(i) == 3 and i[0] == 1 and len(o) == 4 and o[0] == 1 for abi, ps in dsv41.items() if "post" in abi.lower() for i, o, _ in ps)
    assert any(len(i) == 3 and len(o) == 2 for abi, ps in dsv41.items() if "pre" in abi.lower() for i, o, _ in ps)

    gbsa = next(k for k in _compile("minimax-m3.1-flash", _A3, {"layers": 4, "tp": 4, "ep": 4, "quant": "bf16"})
                if k.family == "attention" and "GenericBlockSparseAttention" in str(k.abi_binding.abi_id))
    assert gbsa.input_ports[0].physical_shape == gbsa.output_ports[0].physical_shape == (4, 16, 128)
