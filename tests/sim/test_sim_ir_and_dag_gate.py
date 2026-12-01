# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lock the immutable Sim IR and the AST gate against architectural regressions."""

import sys
from dataclasses import FrozenInstanceError, replace
from enum import Enum
from fractions import Fraction
from hashlib import sha256
from inspect import Parameter, signature
from pathlib import Path
from types import MappingProxyType

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.sim.ir import (
    CacheStateABI,
    EvaluatedOriginReceipt,
    LogicalModelGraph,
    LogicalOpNode,
    MemoryCapacityReceipt,
    ParallelTopology,
    PhysicalKernelPlan,
    PrimitiveTableBinding,
    ResolvedCheckpointQuant,
    ResolvedHardwareEnv,
    SpeculativeContract,
    StepSummaryMetrics,
    TensorSpec,
    canonical_sha256,
)
from scripts.ci.check_sim_hub_dag import SIM, Edge, audit, forbidden_rules, within

pytestmark = pytest.mark.tier0
ROOT = Path(__file__).resolve().parents[2]


class _DType(Enum):
    BF16 = "bf16"


def _logical_graph() -> LogicalModelGraph:
    tensor = TensorSpec("hidden", (1, 4096), "bf16", 8192)
    node = LogicalOpNode("decode.1", "attention_gqa", 0, "decode", (), (tensor,), (), ("decode.0",), "qkv")
    cache = CacheStateABI("bf16", None, None, "fp32", "bf16", False, "ND", "none")
    quant = ResolvedCheckpointQuant("model", None, (), cache)
    return LogicalModelGraph(
        "model", quant, ParallelTopology(4, 2, 1, 3, False, pcp=2, dcp=2),
        "decode", "colocated", 1, 64, 128, SpeculativeContract("mtp", 3, Fraction(2)),
        ((0, (node,)),),
    )


def _hardware(sku: str) -> ResolvedHardwareEnv:
    primitives = PrimitiveTableBinding("disabled", sku, "", (), ())
    return ResolvedHardwareEnv(sku, "A5", 16, 144 << 30, 0.9, (), (), 4000.0, (), primitives)


def test_canonical_sha256_sorts_mappings_and_frozensets():
    encoded = (
        '{"dtype":{"$enum":"_DType.BF16","value":"bf16"},'
        '"flags":["a","b",1],"values":[0.1,1.0000000000000002]}'
    )
    expected = sha256(encoded.encode()).hexdigest()
    first = {"values": (0.1, 1.0000000000000002), "flags": frozenset({"b", 1, "a"}), "dtype": _DType.BF16}
    second = MappingProxyType(dict(reversed(tuple(first.items()))))
    assert canonical_sha256(first) == canonical_sha256(second) == expected
    assert canonical_sha256(Fraction(2, 3)) == canonical_sha256(Fraction(4, 6))
    assert canonical_sha256(Fraction(2, 3)) != canonical_sha256(2 / 3)
    assert canonical_sha256(1.0) != canonical_sha256(1.0000000000000002)


def test_logical_digest_is_sku_independent_and_binds_control_dependencies():
    graph = _logical_graph()
    assert graph.schema_version == "sim.logical_graph/1"
    assert graph.logical_graph_sha256 == canonical_sha256(graph) == _logical_graph().logical_graph_sha256
    node = graph.nodes_by_rank[0][1][0]
    assert replace(graph, nodes_by_rank=((0, (replace(node, control_deps=()),)),)).logical_graph_sha256 != (
        graph.logical_graph_sha256
    )
    first = PhysicalKernelPlan(graph.logical_graph_sha256, _hardware("9581"), "raw-eager", "", (), (), ())
    second = replace(first, hardware_env=_hardware("9582"))
    assert first.schema_version == "sim.physical_plan/1"
    assert first.logical_graph_sha256 == second.logical_graph_sha256 == graph.logical_graph_sha256
    assert first.physical_plan_sha256 != second.physical_plan_sha256
    assert first.physical_plan_sha256 == canonical_sha256(first)


def test_origin_receipt_freezes_explicit_scope_and_digest():
    memory = MemoryCapacityReceipt(100, 90, 20, 10, 0, 0, 30, 60, True)
    summary = StepSummaryMetrics(12.0, 10.0, 1.0, 0.2, 0.5, 0.0, 2.0, 0.006, None, 0.0, 20.0)
    receipt = EvaluatedOriginReceipt("plan-digest", _hardware("9581"), "model", (), memory, summary, None)
    assert signature(EvaluatedOriginReceipt).parameters["scope"].default is Parameter.empty
    assert receipt.schema_version == "sim.origin_receipt/1"
    assert receipt.receipt_sha256 == canonical_sha256(receipt) == replace(receipt).receipt_sha256
    assert replace(receipt, scope="body").receipt_sha256 != receipt.receipt_sha256
    assert "__dict__" not in dir(receipt)
    with pytest.raises(FrozenInstanceError):
        receipt.scope = "body"
    with pytest.raises(FrozenInstanceError):
        receipt.hardware_env.primitive_binding.mode = "bundled"
    with pytest.raises(FrozenInstanceError):
        _logical_graph().nodes_by_rank[0][1][0].logical_outputs[0].logical_bytes = 0


def test_world_size_excludes_nested_rank_partitions():
    topology = ParallelTopology(tp=4, dp=3, ep=2, pp=2, sp=True, pcp=3, dcp=2)
    explicit = replace(topology, dcp=4, ep=4, expert_tp=2, kvpp_group_size=3)
    assert topology.world_size == explicit.world_size == 72
    assert topology.effective_expert_tp == 4
    assert explicit.effective_expert_tp == 2


@pytest.mark.parametrize(("draft_width", "accepted", "verify_width"), [(0, 0, 1), (3, 2, 4), (7, 4, 8)])
def test_speculative_width_and_acceptance_precision(draft_width, accepted, verify_width):
    floats = SpeculativeContract("mtp", draft_width, float(accepted))
    fractions = SpeculativeContract("mtp", draft_width, Fraction(accepted))
    assert floats.verify_width == fractions.verify_width == verify_width
    assert floats.accepted_tokens_expected == fractions.accepted_tokens_expected == accepted
    assert canonical_sha256(floats) == canonical_sha256(fractions)
    assert SpeculativeContract("mtp", draft_width, Fraction(2, 3)).accepted_tokens_expected == Fraction(2, 3)


def test_dag_cli_self_test():
    result = run_owned(ProcessSpec(
        (sys.executable, str(ROOT / "scripts/ci/check_sim_hub_dag.py"), "--self-test"),
        deadline=Deadline.from_timeout(10), cwd=ROOT,
    ))
    assert result.exit_code == 0, result.stderr.decode()
    assert b"SIM_HUB_DAG_SELF_TEST=PASS" in result.stdout


def test_sim_tree_has_complete_classification_and_clean_ir():
    report = audit(ROOT, "hub")
    assert report["unclassified_files"] == report["scan_errors"] == []
    ir = f"{SIM}.ir"
    ir_layers = {layer for module, layer in report["layers"].items() if within(module, ir)}
    assert ir_layers == {"L0"}
    assert report["layers"][f"{SIM}.prediction"] == "L3"
    owned = (ir, f"{SIM}.hub", f"{SIM}.prediction.runtime.leaf_lowering")
    assert not [edge for edge in report["forbidden_edges"] if any(within(edge["src"], pkg) for pkg in owned)]
    assert report["d7_violations"] == []
    assert report["deferred_d7_probes"]
    assert {finding["rule"] for finding in report["deferred_d7_probes"]} == {"D7"}
    assert not [group for group in report["hub_sccs"] if any(within(module, ir) for module in group)]


def test_ir_allows_shared_contracts_and_rejects_schema_imports():
    source = f"{SIM}.ir.bindings"
    shared = Edge(source, 1, "mindie_agent.contracts.cann_abi", "static", False)
    schema = Edge(source, 1, f"{SIM}.schema.abi", "static", False)
    lookalike = Edge(source, 1, "mindie_agent.contracts_extra", "static", False)
    layers = {source: 0, schema.dst: 0}
    assert forbidden_rules(shared, layers) == []
    assert forbidden_rules(schema, layers) == ["D1"]
    assert forbidden_rules(lookalike, layers) == ["D1"]
