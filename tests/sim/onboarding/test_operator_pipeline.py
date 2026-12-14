# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Executable registry probes and independent checks of resource/path certificates."""

from dataclasses import asdict
from pathlib import Path

import pytest
from mindie_agent.sim.hub.evaluator import leaf_occurrence, submit_iteration_plan
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.modeling import (
    build_device_problem,
    capture_execution,
    solve_checked_critical_path,
)
from mindie_agent.sim.onboarding import (
    check_lean_non_inversion,
    scaffold_operator,
    validate_operator_contract,
)
from mindie_agent.sim.onboarding.operator_pipeline import _verify_leaf_probe, _verify_sim_owner
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import SOURCE_REF
from mindie_agent.sim.schema.common import ModelingError

pytestmark = pytest.mark.tier0


def test_scaffold_cannot_register_or_certify_an_unimplemented_operator(tmp_path: Path) -> None:
    result = scaffold_operator(
        family="prolog_probe", upstream_abi_arch22="aclnnMlaPrologV2", upstream_abi_arch35="aclnnMlaPrologV3",
        source_refs=(SOURCE_REF.to_dict(),), target_root=tmp_path,
    )
    package = tmp_path / str(result["package_rel"])
    assert (package / "leaf.py").is_file()
    assert result["status"] == "requires_implementation"
    assert (tmp_path / "tests/sim/operators/test_prolog_probe.py").is_file()
    (tmp_path / "tests/sim/TAXONOMY.toml").write_text(str(result["taxonomy_snippet"]), encoding="utf-8")
    checked = validate_operator_contract(
        target_path=package, repo_root=tmp_path, require_profiler_builder=False, require_mounted_refs=False,
    )
    assert not checked["ok"]
    assert checked["status"] == "requires_implementation"
    assert checked["taxonomy"]["registered"]
    assert "missing_leaf_descriptor:prolog_probe" in checked["violations"]
    ok, detail, violations = _verify_sim_owner("prolog_probe", None, {})
    assert not ok and not detail["matched"] and violations == ["sim_registry_unmatched:prolog_probe"]


def test_dual_and_path_must_bind_to_the_same_device_problem() -> None:
    # 5 and 8 units of mutually exclusive work have exact dual value 40 / 13.
    # A separate task dependency contributes 1 + 2 + 1 = 4 ns.
    program = {"num_resources": 2, "global_work": [0, 0], "site_modes": [[[5, 0], [0, 8]]]}
    dag = {"node_quantum_ns": [1, 1, 0], "edges": [{"src": 0, "dst": 1, "wire_ns": 2}]}
    dual = {"scale_d": 13, "lambda_num": [8, 5], "mu_num": [40], "lower_bound_ns": 3}
    cert = {"farkas": dual, "path_edges": [0], "sink_node_id": 1, "l_star_lean_ns": 4}
    row = {"case_id": "tiny", "program": program, "dag": dag, "certificate": cert,
           "l_star_lean_ns": 4, "t_sim_ns": 5, "t_silicon_p99_ns": 6}
    valid, checked, errors = check_lean_non_inversion([row])
    assert valid and checked[0].certificate_valid and not errors
    for bad in (
        {"certificate": {**cert, "farkas": {**dual, "mu_num": [41]}}},
        {"certificate": {**cert, "farkas": {**dual, "scale_d": True}}},
        {"certificate": {**cert, "path_edges": [3]}},
        {"certificate": {**cert, "l_star_lean_ns": 3}},
        {"certificate": {**cert, "l_global_ns": 5}},
        {"dag": {**dag, "edges": [*dag["edges"], {"src": 2, "dst": 2, "wire_ns": 0}]}},
        {"dag": {**dag, "edges": [*dag["edges"], {"src": 2, "dst": 0, "wire_ns": -1}]}},
        {"program": {**program, "site_modes": "[]" }},
        {"program": {**program, "global_work": [1]}},
    ):
        valid, checked, errors = check_lean_non_inversion([{**row, **bad}])
        assert not valid and not checked[0].certificate_valid and errors


def test_whitebox_runner_pure_ssa_and_witness_dag_sha_equivalence() -> None:
    """Lock pure ``LogicalOpNode`` / ``PhysicalKernelOp`` paths and ``program_dag_sha256`` equivalence."""
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MatrixKernelSpec
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
    from mindie_agent.sim.onboarding import contracts as ob_contracts
    from mindie_agent.sim.onboarding import whitebox_runner as wr
    from mindie_agent.sim.public.sdk import compose_case
    from mindie_agent.sim.schema.step import StepRequest

    case = compose_case("deepseek-v3.2", "Ascend950DT_9582", options={
        "admission_mode": SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
        "layers": 1, "tp": 1, "ep": 1, "quant": "bf16",
    })
    req = StepRequest("decode", tokens=1, context=128, sequences=1, scope="body", admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE)
    spine, compiled = wr.compile_onboarding_plan(case, req)
    logical_nodes = spine.resolve_invocation(req).logical_graph.nodes_by_rank[0][1]
    rank0_kernels = dict(compiled.physical_plan.kernels_by_rank)[0]

    l3_nodes = wr._select_level_ops(logical_nodes, level="L3", payload={}, cid="ssa-l3")
    assert len(l3_nodes) == len(logical_nodes)
    first_two = (logical_nodes[0].op_id, logical_nodes[1].op_id)
    l2_nodes = wr._select_level_ops(logical_nodes, level="L2", payload={"target_op_ids": list(first_two)}, cid="ssa-l2")
    assert tuple(n.op_id for n in l2_nodes) == first_two
    l1_nodes = wr._select_level_ops(logical_nodes, level="L1", payload={"target_op_id": logical_nodes[0].op_id}, cid="ssa-l1")
    assert len(l1_nodes) == 1 and l1_nodes[0].data_deps == ()

    region, selected = wr.select_physical_region(rank0_kernels, l2_nodes, region_id="ssa-r0", hook_id="L2")
    assert region.op_ids == first_two and len(selected) == len(first_two)

    table = spine._replay_primitive_table(compiled.physical_plan)
    submitted = submit_iteration_plan(
        compiled.physical_plan, rank0_kernels, spine.lower_kernel,
        primitive_table=table, runner_step=False, record_execution=True,
    )
    engine = submitted.engine
    try:
        engine.advance(until=tuple(submitted.completion.values()), first=False)
        execution = capture_execution(engine, primitive_table=table.value)
    finally:
        engine.close()
    lp, ld = wr._build_executed_witness_program_dag(execution, device_ranks=(0,))
    program, dag = build_device_problem(execution, device_ranks=(0,))
    assert ob_contracts.program_dag_sha256(lp, ld) == ob_contracts.program_dag_sha256(asdict(program), asdict(dag))
    assert dag.edges and max(program.global_work) > 0
    assert max(program.global_work) <= execution.trace.span_ns
    assert solve_checked_critical_path(dag)[2] <= execution.trace.span_ns
    with pytest.raises(ModelingError, match="device_work_missing"):
        wr._build_executed_witness_program_dag(execution, device_ranks=(99,))

    kernels_by_id = {str(k.occurrence_key[-1]): k for k in rank0_kernels}
    gemm_kernel: PhysicalKernelOp = next(k for k in rank0_kernels if isinstance(k.spec, MatrixKernelSpec))
    gemm_node = next(n for n in logical_nodes if n.op_id == gemm_kernel.occurrence_key[-1])
    registry = DefaultLeafFamilyRegistry()
    hw = compiled.physical_plan.hardware_env
    family = leaf_occurrence(gemm_kernel, registry).family
    proof = _verify_leaf_probe(gemm_kernel, hw, registry, family, gemm_kernel.abi_binding.aclnn_symbol)
    assert proof["resolved_implementation"] == gemm_kernel.abi_binding.implementation_id
    assert proof["stage_count"] > 0
    with pytest.raises(ModelingError, match="abi_undeclared"):
        _verify_leaf_probe(gemm_kernel, hw, registry, family, "aclnnCast")
    with pytest.raises(ModelingError, match="owner_mismatch"):
        _verify_leaf_probe(gemm_kernel, hw, registry, "vector", gemm_kernel.abi_binding.aclnn_symbol)
    mspec = gemm_kernel.spec
    assert isinstance(mspec, MatrixKernelSpec)
    gemm_groups = gemm_node.execution.lowering.matrix_weight_bank_groups.value_or(0) or gemm_node.execution.lowering.matrix_groups.value_or(1)
    wr._verify_measured_binding(
        (gemm_node,), kernels_by_id, compiled.case,
        {"actual_shape": {
            "matrix_groups": gemm_groups, "m": mspec.m, "n": mspec.n, "k": mspec.k,
            "dtype": mspec.dtype_a.value, "weight_dtype": mspec.dtype_b.value,
            "output_dtype": mspec.output_dtype.value, "quant_mode": "dense",
        }},
        local_kv=1, expected_level="L1", cid="ssa-gemm", step_tokens=1, step_seqs=1,
    )
    attn_kernel: PhysicalKernelOp = next(k for k in rank0_kernels if isinstance(k.spec, AttentionKernelSpec))
    attn_node = next(n for n in logical_nodes if n.op_id == attn_kernel.occurrence_key[-1])
    assert isinstance(attn_kernel.spec, AttentionKernelSpec)
    kv_len = attn_kernel.spec.sequences[0][1]
    assert kv_len == 129
    wr._verify_attention_binding(
        attn_node, attn_kernel, compiled.case,
        {"recipe": attn_node.execution.lowering.implementation.text_or("") or attn_kernel.spec.variant},
        {
            "sequences": 1, "q_len": 1, "kv_len": kv_len,
            "page_count": wr._attention_page_count(attn_node) or (attn_kernel.spec.paged.value.page_counts[0] if attn_kernel.spec.paged.present and attn_kernel.spec.paged.value.page_counts else 1),
            "kv_heads": 1, "heads": int(compiled.case.model.num_heads or 1),
            **({"query_layout": lay} if (lay := wr._attention_query_layout(attn_node)) else {}),
        },
        local_kv=1, cid="ssa-attn", step_tokens=1, step_seqs=1,
    )
