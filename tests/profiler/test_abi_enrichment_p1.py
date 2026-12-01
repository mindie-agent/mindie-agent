# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Captured ABI enrichment checks for event, trace row, and database adapters."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_derivation import CaptureContext
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.profiler.abi import abi_enrichment
from mindie_agent.profiler.abi.abi_enrichment import (
    capture_context_from_mapping,
    derive_row_abi_invocation,
    enrich_events_abi,
    enrich_trace_row_for_repro,
    summarize_abi_invocations,
)
from mindie_agent.profiler.sources.events import Event, QueryStats, Window
from mindie_agent.profiler.sources.sources_db_comm import read_communication_events
from mindie_agent.profiler.sources.sources_db_schema import _columns, _text


def _square_matmul() -> Event:
    return Event(
        rank_id="rank0",
        rank_index=0,
        name="aclnnMatmul",
        op_type="MatMul",
        task_type="AI_CORE",
        core="AI_CORE",
        stream_id="1",
        task_id="2",
        device_id="0",
        start_ns=10,
        end_ns=20,
        source_kind="kernel_details_csv",
        table="kernel_details.csv",
        input_shapes="2,8;8,8",
        input_dtypes="FLOAT16;FLOAT16",
        input_formats="ND;ND",
        output_shapes="2,8",
        output_dtypes="FLOAT16",
        output_formats="ND",
    )


@pytest.mark.tier0
def test_enrich_events_deduplicates_exact_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    event = _square_matmul()
    assert event.abi_invocation is None
    later = replace(event, start_ns=30, end_ns=40, task_id="3")
    alias = replace(event, input_dtypes="DT_FLOAT16;DT_FLOAT16")
    db_event = replace(event, source_kind="ascend_pytorch_profiler_db", table="COMPUTE_TASK_INFO")
    existing_spec = derive_row_abi_invocation({"op_type": "MatMul", "attrs": {"transpose_b": True}})
    prior = replace(event, abi_invocation=existing_spec)

    calls = []
    derive = abi_enrichment.derive_captured_abi_invocation

    def tracked_derivation(**kwargs):
        calls.append(kwargs)
        return derive(**kwargs)

    monkeypatch.setattr(abi_enrichment, "derive_captured_abi_invocation", tracked_derivation)
    source = (prior, event, later, alias, db_event)
    enriched = enrich_events_abi(source)
    assert all(result is original for result, original in zip(enriched, source, strict=True))
    assert prior.abi_invocation is existing_spec
    spec = event.abi_invocation
    assert spec is not None
    assert later.abi_invocation is spec
    assert alias.abi_invocation is not spec
    assert alias.abi_invocation.signature_digest() == spec.signature_digest()
    assert db_event.abi_invocation.source_origin == "captured_db"
    assert spec.source_origin == "captured_csv"
    assert spec.abi_id == "aclnnMatmul"
    assert spec.attr_map()["transpose_b"].provenance == "unobserved"
    assert spec.attr_map()["transpose_b"].value is None
    assert spec.missing_required_attrs == ("transpose_b",)
    assert len(calls) == 3

    enrich_events_abi(enriched)
    assert len(calls) == 3
    override = replace(event, abi_invocation=None)
    enrich_events_abi([override], source_origin="captured_json")
    assert override.abi_invocation.source_origin == "captured_json"


@pytest.mark.tier0
@pytest.mark.parametrize(
    "fields",
    [
        ("op_type", "input_shapes", "input_dtypes", "input_formats",
         "output_shapes", "output_dtypes", "output_formats"),
        ("opType", "inputShapes", "inputDtypes", "inputFormats",
         "outputShapes", "outputDtypes", "outputFormats"),
        ("opType", "inputShapes", "inputDataTypes", "inputFormats",
         "outputShapes", "outputDataTypes", "outputFormats"),
        ("OP Type", "Input Shapes", "Input Data Types", "Input Formats",
         "Output Shapes", "Output Data Types", "Output Formats"),
    ],
)
def test_derive_row_reads_tensor_field_aliases(fields: tuple[str, ...]) -> None:
    values = ("MatMul", [[2, 8], [8, 8]], "FP16;FP16", "ND;ND", "2,8", "FP16", "ND")
    row = dict(zip(fields, values, strict=True))
    spec = derive_row_abi_invocation(row)
    assert spec.abi_id == "aclnnMatmul"
    x1, x2 = spec.inputs
    assert (x1.shape, x1.dtype, x1.storage_format) == ((2, 8), "fp16", "ND")
    assert x2.shape == (8, 8)
    out, = spec.outputs
    assert (out.shape, out.dtype, out.storage_format) == ((2, 8), "fp16", "ND")


@pytest.mark.tier0
def test_derive_row_preserves_malformed_values_and_explicit_attributes() -> None:
    spec = derive_row_abi_invocation(
        {
            "op_type": "MatMul",
            "input_shapes": [False, [8, 8]],
            "inputShapes": "2,8;8,8",
            "input_dtypes": "FP16;FP16",
            "attrs": {"transpose_b": True, "cube_math_type": 0},
            "explicit_attrs": {"transpose_b": None, "transpose_a": True},
        },
        explicit_attrs={"transpose_a": False},
    )
    assert spec.inputs[0].state == "invalid"
    assert "input[0]_unrecognized_shape_token" in spec.notes
    attrs = spec.attr_map()
    assert attrs["transpose_b"].value is True
    assert attrs["transpose_a"].value is False
    assert attrs["transpose_a"].provenance == "observed"
    assert attrs["cube_math_type"].value == 0

    with pytest.raises(TypeError, match="attrs must be a mapping"):
        derive_row_abi_invocation({"attrs": []})


@pytest.mark.tier0
def test_derive_row_binds_tensor_list_lengths() -> None:
    spec = derive_row_abi_invocation(
        {
            "op_type": "GroupedMatmul",
            "input_shapes": "2,8;4,8;8,12",
            "input_tensor_list_lengths": {"x": 2},
        }
    )
    inputs = spec.input_map()
    assert [item.shape for item in inputs["x"].list_items] == [(2, 8), (4, 8)]
    assert [item.shape for item in inputs["weight"].list_items] == [(8, 12)]


@pytest.mark.tier0
def test_enrich_4d_fia_uses_capture_context() -> None:
    event = replace(
        _square_matmul(),
        name="aclnnFusedInferAttentionScoreV3",
        op_type="FusedInferAttentionScore",
        input_shapes="4,1,16,128;4,1,4,128;4,1,4,128",
        input_dtypes="BFP16;BFP16;BFP16",
        input_formats="ND;ND;ND",
        output_shapes="4,1,16,128;",
        output_dtypes="BFP16;FLOAT",
        output_formats="ND;ND",
    )
    with_context = replace(event)
    context = capture_context_from_mapping(
        model_config={"num_attention_heads": 16, "num_key_value_heads": 4, "hidden_size": 2048},
        metadata={"softmax_scale": 0.125, "block_size": 128, "cann_version": "8.3", "world_size": 2},
        parallel={"tp": 8, "data_parallel_size": 2, "ep_size": 4},
        world_size=16,
        framework="vllm-ascend",
    )
    assert context == CaptureContext(
        num_attention_heads=16, num_key_value_heads=4, head_dim=128,
        softmax_scale=0.125, block_size=128, tp_size=8, dp_size=2, ep_size=4,
        world_size=16, cann_version="8.3", framework="vllm-ascend",
    )

    enrich_events_abi([event])
    enrich_events_abi([with_context], context=context)
    ambiguous = event.abi_invocation
    resolved = with_context.abi_invocation
    assert ambiguous.attr_map()["input_layout"].provenance == "unobserved"
    assert "input_layout" in ambiguous.missing_required_attrs
    layout = resolved.attr_map()["input_layout"]
    assert (layout.value, layout.provenance) == ("BSND", "derived_from_context")
    assert resolved.attr_map()["num_heads"].value == 16
    assert resolved.missing_required_attrs == ("sparse_mode",)


@pytest.mark.tier0
def test_summarize_counts_occurrences_and_bounds_missing_attrs() -> None:
    event = _square_matmul()
    duplicate = replace(event, task_id="3")
    reduce = replace(
        event, op_type="AllReduce", name="hcom_allReduce_1", task_type="COMMUNICATION",
        input_shapes="1024", input_dtypes="FP16", input_formats="ND",
        output_shapes="", output_dtypes="", output_formats="",
    )
    enriched = enrich_events_abi([event, duplicate, reduce])
    summary = summarize_abi_invocations(enriched, top_k_missing=1)
    assert summary == {
        "schema_version": "mindie.abi_invocation_summary/1",
        "total_events": 3,
        "unique_signatures": 2,
        "status_counts": {"partial_missing_attrs": 3},
        "ecosystem_counts": {"cann_aclnn": 2, "hccl": 1},
        "top_missing_required_attrs": [{"attr": "transpose_b", "count": 2}],
    }
    assert summarize_abi_invocations(
        [entry.abi_invocation for entry in reversed(enriched)], top_k_missing=1
    ) == summary
    with_empty = summarize_abi_invocations([reduce.abi_invocation, _square_matmul(), event])
    assert with_empty["total_events"] == 3
    assert with_empty["top_missing_required_attrs"] == [
        {"attr": "transpose_b", "count": 1}, {"attr": "world_size", "count": 1},
    ]
    assert summarize_abi_invocations(enriched, top_k_missing=0)["top_missing_required_attrs"] == []


@pytest.mark.tier0
def test_enrich_trace_row_for_repro_keeps_observed_attributes() -> None:
    row = {
        "op_type": "MatMul",
        "input_shapes": "2,8;8,8",
        "output_shapes": "2,8",
        "attrs": {"cube_math_type": 0, "exporter_tag": "original"},
        "explicit_attrs": {"transpose_a": False},
    }
    spec, enriched = enrich_trace_row_for_repro(row, source_origin="captured_csv")
    assert spec.source_origin == "captured_csv"
    assert enriched["attrs"] == {
        "cube_math_type": 0, "exporter_tag": "original", "transpose_a": False, "m": 2, "n": 8, "k": 8,
    }
    assert "transpose_b" not in enriched["attrs"]
    assert enriched["abi_invocation"] == spec.to_compact_dict()
    assert enriched["missing_required_attrs"] == ["transpose_b"]
    assert row["attrs"] == {"cube_math_type": 0, "exporter_tag": "original"}
    assert "abi_invocation" not in row


@pytest.mark.tier1
def test_read_communication_events_derives_abi_from_sqlite(tmp_path: Path) -> None:
    path = tmp_path / "analysis.db"
    writer = open_database(path)
    assert writer is not None
    with closing(writer) as con:
        con.executescript(
            """
            CREATE TABLE COMMUNICATION_OP(
                opName INTEGER, opType INTEGER, startNs INTEGER, endNs INTEGER,
                deviceId INTEGER, dataType INTEGER, count NUMERIC, rankSize INTEGER
            );
            CREATE TABLE ENUM_HCCL_DATA_TYPE(id INTEGER PRIMARY KEY, name TEXT);
            INSERT INTO ENUM_HCCL_DATA_TYPE VALUES (11, 'BFP16'), (12, 'FP32');
            INSERT INTO COMMUNICATION_OP VALUES
                (1, 3, 10, 20, 0, 11, 1024, 8),
                (2, 4, 30, 40, 0, 12, 256, 4),
                (2, 4, 50, 60, 0, 13, 128, NULL);
            """
        )
    reader = open_database(path, policy=SqlitePolicy(create=False, readonly=True))
    assert reader is not None
    with closing(reader) as con:
        events = read_communication_events(
            con,
            schema_path=str(path),
            source_kind="ascend_pytorch_profiler_db",
            tables=("COMMUNICATION_OP", "ENUM_HCCL_DATA_TYPE"),
            comm_table="COMMUNICATION_OP",
            task_table="TASK",
            task_columns=set(),
            columns_fn=_columns,
            text_fn=_text,
            strings={1: "hcom_allGather_1", 2: "hcom_allReduce_1", 3: "AllGather", 4: "AllReduce", 13: "FP16"},
            unresolved=[],
            window=Window(0, 70),
            max_rows=3,
            stats=QueryStats("rank0", "window"),
        )

    gather, reduce, unknown = [event.abi_invocation for event in events]
    assert gather.abi_id == "HcclAllGather"
    assert gather.source_origin == "captured_db"
    assert gather.inputs[0].shape == (1024,)
    assert gather.inputs[0].dtype == "bf16"
    assert gather.attr_map()["payload_bytes"].value == 2048
    assert gather.attr_map()["world_size"].value == 8
    assert gather.attr_map()["world_size"].provenance == "observed"
    assert gather.missing_required_inputs == ("output",)

    assert reduce.abi_id == "HcclAllReduce"
    assert reduce.source_origin == "captured_db"
    assert reduce.inputs[0].dtype == "fp32"
    assert reduce.attr_map()["payload_bytes"].value == 1024
    assert reduce.attr_map()["world_size"].value == 4
    assert reduce.attr_map()["world_size"].provenance == "observed"
    assert reduce.status == "complete"

    assert unknown.abi_id == "HcclAllReduce"
    assert unknown.inputs[0].shape == (128,)
    assert unknown.inputs[0].dtype is None
    assert unknown.attr_map()["payload_bytes"].provenance == "unobserved"
    assert unknown.attr_map()["world_size"].provenance == "unobserved"
    assert unknown.missing_required_attrs == ("world_size",)
