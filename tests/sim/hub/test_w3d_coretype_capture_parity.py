# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Zero-mock parity tests for declarative ABI tuple_core_types and capture boundaries."""
from __future__ import annotations

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.step import StepRequest
from tests.sim.hub._fixtures import compose_hub_case as compose_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _eval0(raw: dict[str, object]) -> dict[str, tuple[str, str]]:
    spine, req = CanonicalOriginSpine(parse_case(raw)), StepRequest("decode", tokens=1, context=128, sequences=1, scope="model", admission_mode=_PROBE)
    plan = spine.compile_physical_plan((inv := spine.resolve_invocation(req, environment=spine.resolve_environment(req))).program, inv)
    kmap = {k.occurrence_key: k for k in plan.kernels_by_rank[0][1]}
    return {k.occurrence_key[-1]: (r.core_type, r.capture_lineage.value.capture.effective_capture_mode if r.capture_lineage.present else k.capture_mode) for r in spine.evaluate(plan).kernels if (k := kmap.get(r.occurrence_key)) is not None}


def test_w3d_declarative_core_type_and_capture_parity() -> None:
    reg = default_abi_registry()
    assert all(("scores:int32:ND",) in next(e for e in reg.get_snapshot(a).entries if e.abi_id == "MsaIndexScore").allowed_output_tuples for a in ("A3", "A5"))
    assert ("x:int32:ND:dense::none",) in next(e for e in reg.get_snapshot("A3").entries if e.entry_id == "a3_cann_dequant_situ_quant").dtype_tuple
    assert next(e for e in reg.get_snapshot("A5").entries if e.entry_id == "a5_cann_matmul").tuple_core_types == ("", "", "", "MIX", "MIX", "MIX", "MIX")
    w8 = _eval0(compose_case("deepseek-v4.1-flash", "Ascend950DT_9582", tp=1, dp=4, ep=4, layers=2, quant="w8a8_dynamic", graph_capture_mode="full", admission_mode=_PROBE))
    assert (w8["s0.l0.q_a"][0], w8["s0.l1.shared.gate_up"][0], w8["s0.l1.expert_down"][0], w8["s0.l0.router"][0], w8["lm_head"][0], w8["embedding"][1], w8["lm_head"][1], w8["final_norm"][1], w8["s0.l1.engram_host_t0"][1]) == ("MIX", "AIC", "MIX", "MIX", "AIC", "eager", "eager", "aclgraph_full", "aclgraph_full")
    a3 = _eval0(compose_case("deepseek-v4.1-flash", "Ascend910_9362", tp=2, dp=2, ep=4, layers=2, quant="w8a8", graph_capture_mode="full", admission_mode=_PROBE))
    assert (a3["s0.l1.engram_host_t0"][1], a3["s0.l1.engram_apply"][1]) == ("eager", "aclgraph_full")
    k31 = _eval0(compose_case("kimi-k3.1", "Ascend950DT_9582", tp=2, ep=2, layers=2, quant="mxfp8_mxfp4", graph_capture_mode="full", admission_mode=_PROBE))
    assert (k31["s0.l1.expert_down"][0], k31["s0.l1.router"][0], k31["s0.l0.linear_qkvbfg_a"][0]) == ("MIX", "MIX", "AIC")
    assert all(k31[oid][1] == "eager" for oid in ("embedding", "embedding.mask", "embedding_allreduce", "final_norm", "lm_head", "logits_gather"))
    d32 = _eval0(compose_case("deepseek-v3.2", "Ascend910_9362", tp=4, ep=4, layers=4, quant="w8a8", graph_capture_mode="full", mtp_proposal_tokens=1, mtp_acceptance_length=1.0, admission_mode=_PROBE))
    assert (d32["s0.l3.expert_down"][0], d32["s0.l3.router"][0], d32["embedding"][1], d32["lm_head"][1], d32["accept"][1]) == ("MIX", "AIC", "aclgraph_full", "eager", "eager")
    # The indexed MTP draft emits a decomposed prolog. All of its launches
    # must remain captured, just like the fused target prolog.
    assert all(d32[f"s0.l{layer}.mla_prolog.native"] == ("MIX", "aclgraph_full") for layer in range(4))
    for name, core in (
        ("qkv_a_proj_act_quant", "AIV"), ("qkv_a_proj", "MIX"), ("q_norm", "AIV"),
        ("q_b_act_quant", "AIV"), ("q_b", "MIX"), ("kv_norm", "AIV"),
        ("rope", "AIV"), ("kv_cache_store", "AIV"), ("indexer", "MIX"),
        ("q_absorb", "AIC"), ("attn", "MIX"),
    ):
        assert d32[f"draft0.s0.l0.{name}"] == (core, "aclgraph_full")
