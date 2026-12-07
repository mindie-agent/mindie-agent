# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""End-to-end ABI enrichment and hotspot reporting regressions with real Event & abi_enrichment."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from mindie_agent.profiler.analyze import analyze_windows
from mindie_agent.profiler.analyze.accounting import account_window
from mindie_agent.profiler.analyze.enrichment import enrich_report
from mindie_agent.profiler.analyze.report import build_report
from mindie_agent.profiler.analyze.report_sections import _hotspots
from mindie_agent.profiler.sources.events import Event, Observation, QueryStats, SourceRef, Window

pytestmark = pytest.mark.tier0
_ABI_HOTSPOT_FIELDS = {
    "call_signature", "abi_status", "abi_signature_digest", "abi_missing_required_attrs",
}


def _abi_report_payload_bytes(report: dict) -> int:
    """Measure serialized bytes added by ABI summary + per-hotspot ABI fields."""
    hotspot_abi = [
        {k: row[k] for k in _ABI_HOTSPOT_FIELDS if k in row}
        for row in report.get("top_hotspot_kernels", [])
    ]
    payload = {
        "abi_invocations": report.get("abi_invocations"),
        "enrichment_abi_invocations": report.get("enrichment", {}).get("abi_invocations"),
        "hotspot_abi": hotspot_abi,
    }
    return len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))


def _fia_event(index: int, dtype: str, *, name: str = "aclnnFusedInferAttentionScoreV2") -> Event:
    return Event(
        rank_id="rank_0",
        rank_index=0,
        name=name,
        op_type="FusedInferAttentionScoreV2",
        task_type="AI_CORE",
        core="AI_CORE",
        stream_id="1",
        task_id=str(index),
        device_id="0",
        start_ns=index * 10_000,
        end_ns=(index + 1) * 10_000,
        source_kind="kernel_details_csv",
        table="kernel_details.csv",
        block="Attention",
        input_shapes="128,16,128;4096,128,1,128;4096,128,1,128;128,32",
        input_dtypes=f"{dtype};INT8;INT8;INT32",
        input_formats="TND;PA_BSND;PA_BSND;ND",
        output_shapes="128,16,128;128,16,1",
        output_dtypes=f"{dtype};FLOAT",
        output_formats="TND;ND",
        locator={"row_index": index},
    )


def _unknown_long_event(index: int) -> Event:
    long_name = "custom_unknown_" + ("x" * 600)
    return Event(
        rank_id="rank_0",
        rank_index=0,
        name=long_name,
        op_type="",
        task_type="AI_VECTOR_CORE",
        core="AI_VECTOR_CORE",
        stream_id="1",
        task_id=str(index),
        device_id="0",
        start_ns=index * 10_000,
        end_ns=(index + 1) * 10_000,
        source_kind="kernel_details_csv",
        table="kernel_details.csv",
        block="Unclassified",
        input_shapes="8,16",
        input_dtypes="BFLOAT16",
        input_formats="ND",
        output_shapes="8,16",
        output_dtypes="BFLOAT16",
        output_formats="ND",
        locator={"row_index": index},
    )


def test_missing_window_error_uses_mindie_profiler_command_in_both_branches(
    tmp_path: Path,
) -> None:
    fallback_msg = analyze_windows.format_missing_window_error(tmp_path)
    assert "mindie-profiler analyze" not in fallback_msg
    assert "mindie profiler analyze" in fallback_msg
    assert fallback_msg.count("mindie profiler analyze") == 2

    rank = tmp_path / "rank_0"
    rank.mkdir()
    db = rank / "ascend_pytorch_profiler_0.db"
    with closing(sqlite3.connect(db)) as connection:
        connection.executescript("""
            CREATE TABLE STEP_TIME(id INTEGER, startNs INTEGER, endNs INTEGER);
            INSERT INTO STEP_TIME VALUES (1, 100, 200), (2, 300, 400);
        """)
    discovered_msg = analyze_windows.format_missing_window_error(tmp_path)
    assert "mindie-profiler analyze" not in discovered_msg
    assert discovered_msg.count("mindie profiler analyze") == 3
    assert "Discovered 2 native steps (1..2;" in discovered_msg
    assert "--step-window 2=300:400 --unit ns" in discovered_msg


@pytest.mark.parametrize(
    ("group_by", "dtypes"),
    [
        ("variant", ("BFLOAT16", "BFLOAT16")),
        ("variant", ("FLOAT16", "BFLOAT16")),
        ("kernel", ("FLOAT16", "BFLOAT16")),
    ],
)
def test_real_abi_enrichment_summary_truncation_budget_and_multivariant(
    group_by: str, dtypes: tuple[str, ...],
) -> None:
    events = [_fia_event(index, dtype) for index, dtype in enumerate(dtypes)]
    source = SourceRef(
        "rank_0", 0, "csv", "kernel_details.csv", "kernel_details.csv", None, 0, "test/1", "test",
    )
    window = Window(0, events[-1].end_ns, label="w")
    observation = Observation(
        source.rank_id,
        source.rank_index,
        window,
        account_window(events, window),
        events,
        source,
        QueryStats(source.rank_id, "w"),
    )

    report = build_report(
        sources=[source],
        observations=[observation],
        requested_steps=[],
        scene={},
        scene_provided=False,
        limitations=[],
        query_timings=[],
        elapsed_ms=0,
        schema_rows=[],
        output_path=None,
        top_n=8,
        group_by=group_by,
    )
    assert all(_ABI_HOTSPOT_FIELDS.isdisjoint(row) for row in report["top_hotspot_kernels"])
    enrich_report(report, observations=[observation], requested_steps=[])

    summary = report["abi_invocations"]
    assert summary == report["enrichment"]["abi_invocations"]
    assert summary["schema_version"] == "mindie.abi_invocation_summary/1"
    assert summary["total_events"] == len(events)
    assert summary["unique_signatures"] == len(set(dtypes))
    assert summary["status_counts"] == {"partial_missing_attrs": len(events)}
    assert summary["ecosystem_counts"] == {"cann_aclnn": len(events)}
    top_missing = summary["top_missing_required_attrs"]
    assert [entry["attr"] for entry in top_missing] == ["scale_value", "sparse_mode"]
    assert all(entry["count"] == len(events) for entry in top_missing)
    assert len(json.dumps(summary, separators=(",", ":")).encode("utf-8")) <= 4 * 1024
    assert _abi_report_payload_bytes(report) <= 30 * 1024

    assembled = _hotspots([observation], {source.rank_id: source}, top_n=8, group_by=group_by)
    enriched = report["top_hotspot_kernels"]
    if group_by == "kernel":
        assert len(enriched) == len(assembled) == 1
        assert enriched[0]["variant_count"] == assembled[0]["variant_count"] == 2
        assert all(_ABI_HOTSPOT_FIELDS.isdisjoint(row) for row in [*enriched, *assembled])
        return

    assert len(enriched) == len(assembled) == len(set(dtypes))
    for enriched_row, assembled_row in zip(enriched, assembled, strict=True):
        assert len(enriched_row["call_signature"]) <= 512
        assert enriched_row["abi_status"] == "partial_missing_attrs"
        assert enriched_row["abi_missing_required_attrs"] == ["scale_value", "sparse_mode"]
        assert enriched_row["abi_signature_digest"]
        assert assembled_row["call_signature"] == enriched_row["call_signature"]
        assert assembled_row["abi_status"] == "partial_missing_attrs"
        assert assembled_row["abi_missing_required_attrs"] == ["scale_value", "sparse_mode"]


def test_long_call_signature_truncates_to_512_chars_with_real_enrichment() -> None:
    events = [_unknown_long_event(0)]
    source = SourceRef(
        "rank_0", 0, "csv", "kernel_details.csv", "kernel_details.csv", None, 0, "test/1", "test",
    )
    window = Window(0, events[-1].end_ns, label="w")
    observation = Observation(
        source.rank_id,
        source.rank_index,
        window,
        account_window(events, window),
        events,
        source,
        QueryStats(source.rank_id, "w"),
    )
    report = build_report(
        sources=[source],
        observations=[observation],
        requested_steps=[],
        scene={},
        scene_provided=False,
        limitations=[],
        query_timings=[],
        elapsed_ms=0,
        schema_rows=[],
        output_path=None,
        top_n=8,
        group_by="variant",
    )
    enrich_report(report, observations=[observation], requested_steps=[])
    row = report["top_hotspot_kernels"][0]
    assert len(row["call_signature"]) == 512
    assert row["call_signature"].endswith("...")
    assert row["abi_status"] == "unknown_abi"
    assert len(json.dumps(report["abi_invocations"], separators=(",", ":")).encode("utf-8")) <= 4 * 1024
    assert _abi_report_payload_bytes(report) <= 30 * 1024
