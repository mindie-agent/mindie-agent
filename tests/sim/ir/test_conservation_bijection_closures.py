# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock regression tests for MXFP8 MLA prolog scale conservation, QLI v2 spans, and Step-5 CSA bijection."""

from __future__ import annotations

from dataclasses import replace

import pytest
from _support.clean_step import compile_clean_compiled_step, compile_clean_step
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.conservation import admit_logical_graph, logical_state_planes
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, SparseIndexerKernelSpec
from mindie_agent.sim.ir.physical_plan import kernel_work_totals
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def test_mxfp8_mla_prolog_onchip_query_norm_scale_conservation() -> None:
    """MXFP8 MLA prolog with emit_query_norm_out=False declares on-chip E8M0 query_norm_out scales."""
    case = compose_case("glm-5.3", _A5, options={
        "admission_mode": _PROBE,
        "stack_version": "nightly-main@a28bbccfd",
        "quant": "w8a8_mxfp8",
        "kv_cache_dtype": "bf16",
        "layers": 4,
        "tp": 4,
        "dp": 1,
        "ep": 4,
        "n_routed_experts": 64,
        "num_experts_per_tok": 8,
        "prompt_tokens": 768,
        "output_tokens": 32,
        "concurrency": 2,
        "graph_capture_mode": "decode_only_graph_capture",
    })
    views = tuple(RequestView.create(f"req_{idx}", 2, 784, True, "decode") for idx in range(2))
    step = StepRequest("decode", 2, 784, (2,), requests=views, scope="model", admission_mode=_PROBE)
    _, _, _, plan = compile_clean_step(case, step)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean

    rank0, kernels = plan.kernels_by_rank[0]
    prolog = next(kernel for kernel in kernels if kernel.occurrence_key[-1] == "s0.l3.mla_prolog.native")
    assert isinstance(prolog.spec, AttentionKernelSpec) and prolog.spec.prolog.present
    assert not prolog.spec.prolog.value.emit_query_norm_out
    onchip = next(port for port in prolog.input_ports if port.port_name == "query_norm_out")
    assert onchip.onchip_ub_resident
    assert onchip.dtype == DTypeCode.FP8_E4M3
    assert onchip.scales.kind == "e8m0_block1x32"
    assert onchip.scales.dtype == DTypeCode.FP8_E8M0
    assert onchip.scales.group_size == 32
    assert onchip.scales.byte_count == 256

    stripped = replace(prolog, input_ports=tuple(p for p in prolog.input_ports if p is not onchip))
    mutated = replace(
        plan,
        kernels_by_rank=((rank0, tuple(stripped if k is prolog else k for k in kernels)), *plan.kernels_by_rank[1:]),
    )
    index = prolog.input_ports.index(onchip)
    with pytest.raises(ModelingError, match=rf"scale_bytes_deficit:.*s0\.l3\.mla_prolog\.native:input:{index}:query_norm_out"):
        mutated.validate_executable_abis()


def test_quant_lightning_indexer_v2_mtp_request_spans_conservation() -> None:
    """QuantLightningIndexerV2 request_spans include the owned query end so MTP causal pairs conserve work."""
    case = compose_case("deepseek-v4-flash-0731", _A3, options={
        "admission_mode": _PROBE,
        "stack_version": "nightly-main@a28bbccfd",
        "quant": "w8a8_dynamic",
        "kv_cache_dtype": "bf16",
        "layers": 4,
        "tp": 4,
        "dp": 1,
        "ep": 4,
        "n_routed_experts": 256,
        "num_experts_per_tok": 6,
        "prompt_tokens": 512,
        "output_tokens": 32,
        "concurrency": 4,
        "graph_capture_mode": "decode_only_graph_capture",
        "spec_method": "mtp",
        "mtp_proposal_tokens": 3,
        "mtp_acceptance_length": 2.5,
    })
    step = StepRequest("decode", 4, 528, (4,), scope="model", admission_mode=_PROBE)
    _, _, _, plan = compile_clean_step(case, step)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean

    rank0, kernels = plan.kernels_by_rank[0]
    indexer = next(kernel for kernel in kernels if kernel.occurrence_key[-1] == "s0.l2.indexer")
    assert isinstance(indexer.spec, SparseIndexerKernelSpec)
    assert indexer.spec.request_spans == ((4, 532), (4, 532), (4, 532), (4, 532))
    assert indexer.spec.visible_pairs() == 2116

    under_spanned = replace(indexer, spec=replace(indexer.spec, request_spans=((4, 528),) * 4))
    mutated = replace(
        plan,
        kernels_by_rank=((rank0, tuple(under_spanned if k is indexer else k for k in kernels)), *plan.kernels_by_rank[1:]),
    )
    with pytest.raises(ModelingError, match=r"semantic_work_deficit:.*s0\.l2\.indexer"):
        mutated.verify_work_conservation()


def test_step5_region_csa_state_and_ssmax_obligation_bijection() -> None:
    """Step-5 Region CSA binds conv+dsa_index on index_store, ssmax_s on index_scores, and 1-op cast on weights."""
    case = compose_case("step-5-preview", _A5, options={
        "admission_mode": _PROBE,
        "quant": "bf16",
        "layers": 4,
        "tp": 4,
        "dp": 1,
        "ep": 4,
        "prompt_tokens": 512,
        "output_tokens": 32,
        "concurrency": 1,
        "graph_capture_mode": "decode_only_graph_capture",
    })
    step = StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE)
    compiled = compile_clean_compiled_step(case, step, evaluate=False)
    plan = compiled.physical_plan
    graph = compiled.verified_program.graph
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean

    rank0, nodes = graph.nodes_by_rank[0]
    by_id = {node.op_id: node for node in nodes}
    index_store = by_id.get("s0.l3.index_store") or by_id["s0.l3.index_cache_store"]
    assert logical_state_planes(index_store) == ("dsa_index", "conv")
    scores = by_id["s0.l3.index_scores"]
    assert any(row.binding.consumer_role == "ssmax_s" for row in scores.source_bindings)

    weights_cast = next(
        kernel for _, ks in plan.kernels_by_rank for kernel in ks
        if kernel.occurrence_key[-1] == "s0.l3.index_weights_fp32"
    )
    assert weights_cast.abi_binding.aclnn_symbol == "aclnnCast"
    assert kernel_work_totals(weights_cast)[1] == 16

    stripped = replace(
        scores,
        source_bindings=tuple(row for row in scores.source_bindings if row.binding.consumer_role != "ssmax_s"),
    )
    mutated_graph = replace(
        graph,
        nodes_by_rank=((rank0, tuple(stripped if n is scores else n for n in nodes)), *graph.nodes_by_rank[1:]),
    )
    with pytest.raises(ModelingError, match=r"^logical_obligation_bijection_mismatch:input_bindings$"):
        admit_logical_graph(mutated_graph, compiled.source_ledger, materialized_boundary=True)
