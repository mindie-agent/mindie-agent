# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Total-value, JSON, OOXML, and canonical IR contract coverage."""

import pytest
from mindie_agent.sim.export.ooxml import _cell_to_xml, _CellRecord, _SharedStringTable
from mindie_agent.sim.ir import (
    CommIntent,
    DirectedCell,
    DTypeCode,
    FabricPortKey,
    FabricPortWork,
    LookupResult,
    Metric,
    NullToken,
    ParallelTopology,
    PhysicalRouteKey,
    ResourceWorkTerms,
    RoutedBytes,
    ScalePlane,
    Slot,
    TensorPortContract,
    int_present,
    scalar_present,
    text_present,
)
from mindie_agent.sim.schema import Override
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    decode_json_object,
    decode_metric_v1,
    encode_json,
    encode_metric_status,
    encode_metric_v1,
    normalize_json,
    parse_json,
)

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(
    ("metric", "wire", "status_wire", "cell"),
    [
        (scalar_present(0.0), 0.0, '{"status":"present","value":0.0}', '<c r="A1"><v>0.0</v></c>'),
        (Metric.unobserved(), JsonNull.NULL, '{"status":"unobserved"}', '<c r="A1"/>'),
        (Metric.not_applicable(), JsonNull.NULL, '{"status":"not_applicable"}', '<c r="A1"/>'),
    ],
)
def test_metric_v1_status_and_ooxml(metric, wire, status_wire, cell):
    assert encode_metric_v1(metric) == wire
    assert encode_json(encode_metric_status(metric)) == status_wire
    assert decode_metric_v1(parse_json(encode_json(wire)), missing_status="not_applicable" if
                            metric.status == "not_applicable" else "unobserved") == metric
    assert _cell_to_xml(1, 1, _CellRecord(metric.value if metric.status == "present" else None), _SharedStringTable()) == cell
    if metric.status == "present":
        assert type(metric.value) is float and metric.value == 0
    else:
        with pytest.raises(ValueError, match=f"metric_value_unavailable:{metric.status}"):
            _ = metric.value


@pytest.mark.parametrize(("status", "samples"), [("present", ()), ("present", (1, 2)), ("unobserved", (0,)),
                                                  ("not_applicable", (0,)), ("invalid", ())])
def test_metric_rejects_invalid_status_or_cardinality(status, samples):
    with pytest.raises(ValueError, match="metric_(status|cardinality)_invalid"):
        Metric(status, samples)


def test_measurement_helpers_preserve_units_and_validate_numeric_values():
    assert int_present(0).value == 0 and type(int_present(0).value) is int
    assert scalar_present(-0.25, nonnegative=False).value == -0.25
    assert int_present(-2, nonnegative=False).value == -2
    assert text_present("").value == ""
    for value in (float("inf"), float("-inf"), float("nan"), -0.25, False):
        with pytest.raises(ValueError, match="scalar_metric_value_invalid"):
            scalar_present(value)
    for value in (1.0, -1, True):
        with pytest.raises(ValueError, match="int_metric_value_invalid"):
            int_present(value)


def test_slot_rejects_none_entry():
    with pytest.raises(ValueError, match="^slot_none_entry$"):
        Slot.of(None)


def test_checked_cardinalities_and_falsey_overrides():
    assert Slot.of(()).present and Slot.of(()).value == ()
    assert not Slot.empty().present
    with pytest.raises(ValueError, match="slot_empty"):
        _ = Slot.empty().value
    with pytest.raises(ValueError, match="multiple_slot_entries"):
        Slot((0, 1))
    assert LookupResult.hit(0).found and LookupResult.hit(0).value == 0
    assert not LookupResult.miss().found
    with pytest.raises(KeyError, match="lookup_miss"):
        _ = LookupResult.miss().value
    with pytest.raises(ValueError, match="non_unique_lookup"):
        LookupResult((0, 1))
    for value in (False, 0, ()):
        explicit = Override.of(value)
        assert explicit.specified and explicit.value is value
        assert explicit != Override.unspecified()
    assert not Override.unspecified().specified
    with pytest.raises(ValueError, match="unspecified_override"):
        _ = Override.unspecified().value
    with pytest.raises(ValueError, match="multiple_override_values"):
        Override((False, True))


def test_json_wire_round_trip_preserves_null_and_numeric_types():
    raw = {"z": (None, 0, False, 0.0), "a": "昇腾"}
    value = normalize_json(raw)
    wire = '{"a":"昇腾","z":[null,0,false,0.0]}'
    assert encode_json(value) == wire
    assert encode_json(value, compact=False, sort_keys=False) == '{"z": [null, 0, false, 0.0], "a": "昇腾"}'
    decoded = decode_json_object(wire)
    assert decoded == value
    assert decoded["z"][0] is JsonNull.NULL is NullToken.NULL
    assert [type(item) for item in decoded["z"][1:]] == [int, bool, float]
    assert decode_metric_v1(JsonNull.NULL).status == "unobserved"
    with pytest.raises(ValueError, match="expected a JSON object"):
        decode_json_object("[]")


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_nonfinite_json_is_rejected(token):
    with pytest.raises(ValueError, match="JSON number"):
        parse_json(f'{{"value":{token}}}')
    with pytest.raises(ValueError):
        encode_json(float(token))


def test_duplicate_json_keys_and_invalid_tree_paths():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        parse_json('{"outer":{"id":1,"id":2}}')
    with pytest.raises(ValueError, match=r'\$\["nested"\]\[0\].*unsupported'):
        normalize_json({"nested": [object()]})
    with pytest.raises(ValueError, match=r'\$\["nested"\].*key must be a string'):
        normalize_json({"nested": {7: "bad"}})
    with pytest.raises(ValueError, match=r'\$\["nested"\].*non-finite'):
        normalize_json({"nested": float("nan")})


def test_fabric_port_work_conserves_bytes_and_explicit_service_rate():
    route = PhysicalRouteKey(0, 1, "d2d_intra_node", "rail0")
    reverse = PhysicalRouteKey(1, 0, "d2d_intra_node", "rail0", "rx")
    port = FabricPortKey("hccs_port", 0, "rail0", "tx")
    term = FabricPortWork(port, "hccl_tx", 9, (RoutedBytes(route, 4), RoutedBytes(reverse, 5)), (25.0,))
    assert ResourceWorkTerms(fabric_work=(term,)).fabric_work == (term,)
    assert FabricPortWork(port, "hccl_tx", 9).routes == ()
    with pytest.raises(ValueError, match="route_byte_count_mismatch"):
        FabricPortWork(port, "hccl_tx", 9, (RoutedBytes(route, 4),))
    with pytest.raises(ValueError, match="positive_integer"):
        RoutedBytes(route, 0)
    for rates in ((25.0, 50.0), (0.0,), (float("inf"),)):
        with pytest.raises(ValueError, match="invalid_fabric_port_rate"):
            FabricPortWork(port, "hccl_tx", 9, explicit_bytes_per_ms=rates)


def test_parallel_and_directional_contracts():
    topology = ParallelTopology(4, 2, 2, 2, False, pcp=2, dcp=2, external_dp=3, pp_layer_partition=(7, 0))
    assert (topology.world_size, topology.expert_tp, topology.expert_dp) == (96, 2, 2)
    assert topology.cp_plan == "pcp_dcp"
    assert topology.pp_layer_partition == (7, 0)
    with pytest.raises(ValueError, match="rank_table_invalid"):
        ParallelTopology(4, 2, 2, 1, False, rank_table=((0, 0),))
    plane = ScalePlane("per_group_fp16", DTypeCode.FP16, "ND", (2, 3), 12, 128)
    port = TensorPortContract("weights", "ND", DTypeCode.INT4, (2, 256), (2, 256), 256, 256, scales=plane)
    assert port.scales is plane
    assert (port.scale_shape, port.scale_bytes, port.scale_group_size) == ((2, 3), 12, 128)
    cell = DirectedCell(2, 5, "dispatch", 128, 192, 3)
    intent = CommIntent("all_to_all", "ep", "ep", (2, 5), 0, DTypeCode.INT8, (cell,))
    assert intent.directed_cells == (cell,)
    with pytest.raises(ValueError, match="cell_outside_group"):
        CommIntent("all_to_all", "ep", "ep", (2, 4), 0, DTypeCode.INT8, (cell,))


def test_b4_schema_misc_ssa_slots_wire_isolation_and_ast_locks() -> None:
    import ast
    from pathlib import Path

    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.schema.json_wire import project_json
    from mindie_agent.sim.schema.report import OperatorExportRow
    from mindie_agent.sim.schema.step import (
        LoweringRequest,
        OperatorSequenceRow,
        OpOccurrence,
        StepRequest,
    )

    tensor = TensorSpec("x", (1, 16), DTypeCode.BF16, 32)
    node = LogicalOpNode(
        op_id="l0.q_proj",
        semantic_kind="matmul",
        layer_idx=0,
        role="decode",
        logical_inputs=(tensor,),
        logical_outputs=(tensor,),
        data_deps=(),
        control_deps=(),
        quant_role="none",
    )
    occ = OpOccurrence(0, 0, Slot.of(0), node.op_id)
    seq_row = OperatorSequenceRow(
        occurrence=occ,
        ordinal=0,
        family="matmul",
        implementation="aclnnMatmul",
        predecessors=(),
        stream="main",
        shape=(1, 16),
        dtype="bf16",
        work=(),
        ready_ms=Metric.present(0.0),
        start_ms=Metric.present(0.0),
        end_ms=Metric.present(1.0),
        logical_op=Slot.of(node),
    )
    assert seq_row.logical_op == Slot.of(node)
    seq_wire = project_json(seq_row)
    assert isinstance(seq_wire, dict)
    assert "logical_op" not in seq_wire
    assert "op_spec" not in seq_wire

    req = LoweringRequest(declared_logical_ops=((0, (node,)),))
    assert req.declared_logical_ops == ((0, (node,)),)
    with pytest.raises(ModelingError, match="lowering_request_requires_exactly_one_input:0"):
        LoweringRequest()
    with pytest.raises(ModelingError, match="lowering_request_requires_exactly_one_input:2"):
        LoweringRequest(step=Slot.of(StepRequest("decode")), declared_logical_ops=((0, (node,)),))

    export_row = OperatorExportRow(
        ordinal=0,
        occurrence=occ,
        op_id=node.op_id,
        layer=Slot.of(0),
        layer_label="0",
        submodule="attention",
        family="matmul",
        recipe="",
        implementation="aclnnMatmul",
        stream="compute",
        stream_index=0,
        task_type="kernel",
        shape=(1, 16),
        dtype="bf16",
        predecessors=(),
        start_us=0.0,
        end_us=1.0,
        dur_us=1.0,
        flops=1024.0,
        vector_ops=0.0,
        hbm_read_bytes=64.0,
        hbm_write_bytes=32.0,
        hbm_total_bytes=96.0,
        mte2_bytes=64.0,
        mte3_bytes=32.0,
        fixpipe_bytes=32.0,
        link_bytes=0.0,
        l2_hit_pct=0.0,
        dominant_bound="cube",
        l_star_lean_us=1.0,
        gap_us=0.0,
        gap_ratio=Metric.unobserved(),
        gap_radar_rank=0,
        roofline_efficiency=Metric.unobserved(),
        absorbed_source_ops=(),
        logical_op=Slot.of(node),
    )
    assert export_row.logical_op == Slot.of(node)
    assert not export_row.physical_kernel.present
    export_wire = project_json(export_row)
    assert isinstance(export_wire, dict)
    assert "op_spec" not in export_wire
    assert "logical_op" not in export_wire
    assert "physical_kernel" not in export_wire

    root = Path(__file__).resolve().parents[3]
    for rel in ("mindie_agent/sim/schema/abi.py", "mindie_agent/sim/schema/subgraphs.py", "mindie_agent/sim/sweep/pd.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert "schema.operators" not in src, f"stale legacy operators import found in {rel}"
    report_tree = ast.parse((root / "mindie_agent/sim/schema/report.py").read_text(encoding="utf-8"))
    export_cls = next(
        n for n in report_tree.body if isinstance(n, ast.ClassDef) and n.name == "OperatorExportRow"
    )
    wire_fn = next(
        n for n in export_cls.body if isinstance(n, ast.FunctionDef) and n.name == "wire_fields"
    )
    wire_keys = {
        k.value for d in ast.walk(wire_fn) if isinstance(d, ast.Dict)
        for k in d.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)
    }
    assert "op_spec" not in wire_keys
