# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import sys
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.moe_transport.leaf import project_native_dispatch_ports
from mindie_agent.sim.prediction.runtime import accel_cache
from mindie_agent.sim.schema.abi import validate_soc_arch
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.scenario_contracts import resolve_layer_geometry
from scripts.ci.check_sim_total_typing import scan_tree

ROOT = Path(__file__).resolve().parents[3]
DENSE_LEAF = "mindie_agent/sim/prediction/operators/matrix/dense_leaf.py"


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("platform_name", "os_name", "extension"),
    [("darwin", "posix", ".dylib"), ("linux", "posix", ".so"), ("win32", "nt", ".dll")],
)
def test_accel_cache_library_extension(platform_name: str, os_name: str, extension: str) -> None:
    assert accel_cache._library_extension_for(platform_name, os_name) == extension


@pytest.mark.tier0
def test_dispatch_ports_use_the_schema_arch_validator() -> None:
    model = load_model("kimi-k3.1")
    layer = next(layer for layer in model.layer_plans if layer.ffn == "moe")
    geom = resolve_layer_geometry(model, ParallelSpec(), layer.index)
    shape = (2, geom.hidden_size)
    node = LogicalOpNode(
        op_id="dispatch", semantic_kind="moe_dispatch", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", shape, DTypeCode.BF16, 2 * geom.hidden_size * 2),),
        logical_outputs=(TensorSpec("output", shape, DTypeCode.BF16, 2 * geom.hidden_size * 2),),
        data_deps=(), control_deps=(), quant_role="moe_dispatch",
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.BF16), Slot.of(shape)),),
        ),
    )
    baseline = project_native_dispatch_ports(node, geom=geom, world_size=2, soc_arch="A5")
    assert baseline[0][0].shape == shape
    assert project_native_dispatch_ports(replace(node, logical_inputs=()), geom=geom, world_size=2, soc_arch="A5") == baseline
    assert project_native_dispatch_ports(node, geom=geom, world_size=2, soc_arch="example-arch") == baseline
    code = "dispatch_ports_soc_arch_invalid"
    with pytest.raises(ModelingError, match=f"^{code}:") as schema_error:
        validate_soc_arch("invalid arch", code)
    with pytest.raises(ModelingError, match=f"^{code}:") as dispatch_error:
        project_native_dispatch_ports(node, geom=geom, world_size=2, soc_arch="invalid arch")
    assert str(dispatch_error.value) == str(schema_error.value)
    assert isinstance(dispatch_error.value.__cause__, ModelingError)
    assert str(dispatch_error.value.__cause__) == str(schema_error.value.__cause__)

    # An expanded payload can be quantized by Dispatch itself. Its dtype
    # cannot establish the dtype of an absent source operand.
    unbound = replace(node, logical_inputs=(), ports=OpPortContract())
    with pytest.raises(ModelingError, match="moe_transport_dispatch_input_dtype_required"):
        project_native_dispatch_ports(unbound, geom=geom, world_size=2, soc_arch="A5")


# The cross-module type index scans the whole Sim tree, including the codec base.
@pytest.mark.case_timeout(300)
def test_dense_leaf_has_no_ast_typing_debt() -> None:
    scan = scan_tree(ROOT)
    assert DENSE_LEAF in scan.files
    assert [finding for finding in scan.findings if finding.path == DENSE_LEAF] == []


def test_core_consumers_import_in_a_fresh_interpreter() -> None:
    modules = (
        "mindie_agent.contracts.vocabulary",
        "mindie_agent.core.cli_kit",
        "mindie_agent.core.platform",
        "mindie_agent.core.process",
        "mindie_agent.sim.cli",
        "mindie_agent.sim.spec",
        "mindie_agent.sim.prediction.network.unmodeled_gate",
        "mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch",
        "mindie_agent.sim.sweep.mapreduce",
    )
    script = "from importlib import import_module\n" + "\n".join(
        f"import_module({module!r})" for module in modules
    )
    result = run_owned(ProcessSpec(
        (sys.executable, "-c", script), Deadline.from_timeout(15), cwd=ROOT,
        env_overrides=(("PYTHONDONTWRITEBYTECODE", "1"),),
    ))
    assert result.exit_code == 0, result.stderr.decode()


# ---------------------------------------------------------------------------
# Wave II-B4 Step 4a-2 (b4-pred-bind): Pure-SSA core & AST ratchet locks
# ---------------------------------------------------------------------------

def _make_b4_logical_matmul(op_id: str = "s0.l0.mm", *, draft: bool = False) -> LogicalOpNode:
    from mindie_agent.sim.ir.domain_types import SymbolName
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.logical_graph import TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpQuantContract
    from mindie_agent.sim.ir.op_domain_contracts import (
        LogicalMatrixGeometry,
        LogicalOpAttributes,
        NativeSelection,
    )
    from mindie_agent.sim.ir.op_enums import parse_numeric_format
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract

    work = ResourceWorkTerms(
        aic_flops=(("bf16", 2048.0),), aiv_ops=64.0,
        hbm_read_bytes=512.0, hbm_write_bytes=256.0,
        mte2_aic_bytes=512.0, mte3_bytes=256.0,
    )
    return LogicalOpNode(
        op_id=op_id, semantic_kind="gemm", layer_idx=0, role="draft" if draft else "decode",
        logical_inputs=(TensorSpec("x", (4, 16), DTypeCode.BF16, 128),),
        logical_outputs=(TensorSpec("y", (4, 8), DTypeCode.BF16, 64),),
        data_deps=(), control_deps=(), quant_role="gemm",
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(4, 8, 16))),
        quant=OpQuantContract(
            input_format=Slot.of(parse_numeric_format("bf16")),
            output_format=Slot.of(parse_numeric_format("bf16")),
            compute_format=Slot.of(parse_numeric_format("bf16")),
        ),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            api=Slot.of("Matmul"), aclnn_symbol=Slot.of(SymbolName("Matmul")),
            implementation=Slot.of("cann_matmul"), program_kind=Slot.of("matmul"),
            resource_work=Slot.of(work),
            selection=Slot.of(NativeSelection(
                implementation="cann_matmul", selector_label="matrix", pass_id="sel_mm", reason="declared",
            )),
        )),
    )


@pytest.mark.tier0
def test_b4_pred_bind_physical_recipe_and_evaluation_logical() -> None:
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT
    from mindie_agent.sim.prediction import evaluation, physical_recipe_base, structure_types
    from mindie_agent.sim.prediction.program.binding import RecipeContext

    node = _make_b4_logical_matmul()
    work = physical_recipe_base.work_from_op(node)
    assert work.matrix["bf16"] == 2048.0
    assert work.resources["vector"] == 64.0
    assert work.resources["hbm"] == 768.0
    assert work.resources["mte2_aic"] == 512.0
    assert work.resources["mte3"] == 256.0
    rctx = RecipeContext(node, {"hbm": 768.0}, {"hbm": "hbm"}, {"hbm": 1.0}, 20)
    assert physical_recipe_base.io_weight(rctx, "hbm") == 1.0
    assert physical_recipe_base.io_weight(rctx, "hbm_write") == pytest.approx(256.0 / 768.0)
    assert physical_recipe_base.io_weight(rctx, "hbm_read") == pytest.approx(512.0 / 768.0)

    from tests.sim.hub._fixtures import compose_hub_case

    case = compose_hub_case("deepseek-v3.2", "Ascend910_9362", options={"layers": 2, "tp": 1, "dp": 1, "ep": 1})
    ops_seq = structure_types._LogicalOperators((node,), kernels={}, selection={})
    assert len(ops_seq) == 1 and ops_seq[0] is node and ops_seq[:1] == (node,)
    graph_set = structure_types._LogicalGraphSet({0: (node,)}, kernels={}, selection={})
    assert structure_types.consume_target_declaration(case, graph_set).runtime.kernels == case.runtime.kernels
    assert structure_types.consume_target_declaration(case, (node,)).runtime.kernels == case.runtime.kernels

    ctx = evaluation.EvaluationContext.create(case)
    ctx.prepared_nodes = {(0, node.op_id): node}
    assert ctx.prepared_nodes[(0, node.op_id)] is node
    assert node.capture == EMPTY_SLOT


@pytest.mark.tier0
def test_b4_pred_bind_native_binding_and_implementation_selection_logical() -> None:
    from mindie_agent.sim.prediction import implementation_selection as impl_sel
    from mindie_agent.sim.prediction import native_binding
    from mindie_agent.sim.schema.runtime_contracts import Software

    # Verify @rev-b4e Checkpoint 2 cross-slice private symbols stay intact.
    assert native_binding._POSITIVE_EVIDENCE
    assert callable(native_binding._bound_state)
    assert callable(native_binding._positive_callable)
    assert "_NativeValue" in vars(native_binding)

    node = _make_b4_logical_matmul("s0.l0.draft_mm", draft=True)
    declared = native_binding.declare_native_call(
        node, api={"namespace": "aclnn", "entry": "Matmul", "aclnn_symbol": "Matmul", "version": "1"},
        typed={"dtype": "bf16", "layout": "contiguous", "shapes": {"local": [4, 8, 16]}, "attrs": {}},
    )
    structural = native_binding.structural_native_call(declared)
    binding = native_binding.project_native_call(structural)
    assert binding is not None and binding.symbol == "Matmul"

    outputs, execs = native_binding.selection_occurrences((declared,))
    assert len(execs) == 1 and execs[0]["producer"] == "s0.l0.draft_mm"
    assert isinstance(outputs, tuple)
    delivery_for_op = native_binding.selection_delivery_for_op(declared)
    assert delivery_for_op is not None and delivery_for_op["selector"] == "sel_mm"

    records = impl_sel.graph_selections((declared,))
    assert len(records) == 1 and records[0]["model_scope"] == "draft"
    delivered = impl_sel.selection_delivery((declared,), records, public_outputs=("s0.l0.draft_mm",))
    assert len(delivered) == 1
    region = impl_sel._LogicalLoweringRegion((declared,), Software(), "bf16", 4)
    lowered, out_records = impl_sel._lower_regions_logical(
        (region,), replay_scope="full", runtime=Software(), resource_fusion=False,
    )
    assert len(lowered) == 1 and impl_sel.op_capture_segment(lowered[0]) is not None
    assert out_records == ()


@pytest.mark.tier0
def test_b4_pred_bind_cache_representation_and_call_builders_logical() -> None:
    from dataclasses import dataclass, field

    from mindie_agent.contracts.abi_registry import symbols as cann_symbols
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.prediction import cache_representation, call_builders
    from mindie_agent.sim.prediction.cache_path import CacheGeometry
    from mindie_agent.sim.schema.model import ModelSpec

    @dataclass
    class _PureLogicalCacheBuilder:
        model: ModelSpec
        common: dict[str, int | str | tuple[str, ...]]
        prefix: str = "s0.l0"
        logical_nodes: list[LogicalOpNode] = field(default_factory=list)

        def add_logical(self, node: LogicalOpNode) -> str:
            self.logical_nodes.append(node)
            return node.op_id

    model = load_model("deepseek-v3.2")
    builder = _PureLogicalCacheBuilder(
        model=model, common={"phase": "decode", "stage": 0, "layer": 0, "requests": ("r0",)},
    )
    geom = CacheGeometry(capacity_bytes=4096, line_bytes=64, transfer_bytes=64)
    store_id = cache_representation.store(builder, "kv_cache", (), rows=4, width=64, region="mla_kv", geometry=geom)
    load_id = cache_representation.load(builder, "kv_load", (store_id,), rows=4, width=64, region="mla_kv", geometry=geom)
    assert len(builder.logical_nodes) == 2
    assert builder.logical_nodes[0].op_id == store_id
    assert builder.logical_nodes[1].op_id == load_id
    store_work = builder.logical_nodes[0].execution.lowering.resource_work.value_or(ResourceWorkTerms())
    assert store_work.total_hbm_bytes > 0.0

    mm_call = call_builders.build_native_call({"api": cann_symbols.Matmul, "shape": (4, 8, 16)})
    assert len(mm_call.nodes) == 1 and len(mm_call.ops) == 1
    assert mm_call.nodes[0].execution.lowering.resource_work.value.total_aic_flops == 1024.0
    assert mm_call.ops[0] == mm_call.nodes[0]
    assert mm_call.ops[0].execution.lowering.resource_work.value.total_aic_flops == 1024.0

    attn_call = call_builders.build_native_call({
        "api": cann_symbols.FlashAttentionScore,
        "attrs": {"input_layout": "BNSD_NBSD"},
        "tensors": {"query": {"shape": [2, 4, 8, 64]}, "key": {"shape": [2, 4, 8, 64]}, "value": {"shape": [2, 4, 8, 64]}},
    })
    assert len(attn_call.nodes) == 1 and len(attn_call.nodes[0].logical_outputs) == 3
    assert attn_call.ops[0] == attn_call.nodes[0]
    assert attn_call.ops[0].execution.lowering.resource_work.present

    act_call = call_builders.build_activation_call(call_builders.ActivationCallSpec("swiglu_separate", 8, 32))
    assert len(act_call.nodes) == 2
    repeated = call_builders._repeat_logical_nodes(act_call.nodes, 2, 16)
    assert len(repeated) == 4
    assert repeated[1].input_producers == ((0, "call0/activation_api0", "y"),)
    assert repeated[2].data_deps == ("call0/activation_api1",)


@pytest.mark.tier0
def test_b4_pred_bind_ast_purity_and_loc_ratchet() -> None:
    import ast

    files = (
        "mindie_agent/sim/prediction/structure_types.py",
        "mindie_agent/sim/prediction/cache_representation.py",
        "mindie_agent/sim/prediction/call_builders.py",
        "mindie_agent/sim/prediction/evaluation.py",
        "mindie_agent/sim/prediction/implementation_selection.py",
        "mindie_agent/sim/prediction/native_binding.py",
        "mindie_agent/sim/prediction/physical_recipe_base.py",
    )
    cache_lines = len((ROOT / "mindie_agent/sim/prediction/cache_representation.py").read_text().splitlines())
    assert cache_lines <= 885, f"cache_representation.py raw LOC {cache_lines} > 885"
    violations: list[str] = []
    for rel in files:
        tree = ast.parse((ROOT / rel).read_text())
        for ast_node in ast.walk(tree):
            if not isinstance(ast_node, ast.Call):
                continue
            if isinstance(ast_node.func, ast.Attribute) and ast_node.func.attr == "semantic_projection":
                violations.append(f"{rel}:semantic_projection")
            elif isinstance(ast_node.func, ast.Name) and ast_node.func.id in {"getattr", "hasattr"}:
                violations.append(f"{rel}:{ast_node.func.id}")
    assert violations == []
