# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for the RB-1 profiler readers."""

import sys
from contextlib import closing
from types import SimpleNamespace

import pytest

from mindie_agent.core.sqlite import open_database
from mindie_agent.profiler.sources import _dfx_trace
from mindie_agent.profiler.sources.events import ProfilerQueryError, ProfilerSchemaError, Window
from mindie_agent.profiler.sources.sources_csv import CsvSource, probe_csv
from mindie_agent.profiler.sources.sources_db import DbSource
from mindie_agent.profiler.sources.sources_db_schema import probe_db
from mindie_agent.profiler.sources.sources_trace_stream import iter_trace_events


@pytest.mark.parametrize("root", ["{}", '{{"traceEvents":{}}}'])
def test_trace_reports_corruption_after_yielding_a_prefix(tmp_path, monkeypatch, root):
    def unexpected_reader(*args, **kwargs):
        pytest.fail("Trace reader consulted ambient ijson")

    monkeypatch.setitem(sys.modules, "ijson", SimpleNamespace(items=unexpected_reader))
    integrity = []
    monkeypatch.setattr(_dfx_trace, "record_integrity", lambda **values: integrity.append(values))
    path = tmp_path / "trace.json"
    path.write_text(root.format('[{"name":"prefix"},]'), encoding="utf-8")
    events = iter_trace_events(path, chunk_bytes=4096)
    assert next(events) == {"name": "prefix"}
    with pytest.raises(ProfilerSchemaError, match="invalid JSON trace"):
        next(events)
    assert integrity == [{"skipped_corrupt_lines": 1}]


@pytest.mark.parametrize("root", ["{}", '{{"traceEvents":{}}}'])
def test_trace_counts_non_objects_and_handles_split_exponents(tmp_path, monkeypatch, root):
    integrity = []
    monkeypatch.setattr(_dfx_trace, "record_integrity", lambda **values: integrity.append(values))
    monkeypatch.setattr(_dfx_trace, "record_degraded", lambda *args: None)
    path = tmp_path / "trace.json"
    prefix = root.split("{}")[0].replace("{{", "{") + "["
    padding = " " * (4096 - len(prefix) - len("1e"))
    path.write_text(root.format(f'[{padding}1e-4,null,{{"name":"object"}}]'), encoding="utf-8")
    assert list(iter_trace_events(path, chunk_bytes=4096)) == [{"name": "object"}]
    assert [record["dropped_reasons"] for record in integrity] == [
        ["non_object_trace_event:Decimal"],
        ["non_object_trace_event:NoneType"],
    ]
    assert sum(record["dropped_records"] for record in integrity) == 2


@pytest.mark.parametrize("root", ["{}", '{{"traceEvents":{}}}'])
@pytest.mark.parametrize("item", ['{"x":"éé"}', '"ééééé"'])
def test_trace_enforces_utf8_byte_bound_even_with_buffered_items(tmp_path, monkeypatch, root, item):
    path = tmp_path / "trace.json"
    path.write_text(root.format(f"[{item}]"), encoding="utf-8")
    integrity = []
    monkeypatch.setattr(_dfx_trace, "record_integrity", lambda **values: integrity.append(values))
    monkeypatch.setattr(_dfx_trace, "record_degraded", lambda *args: None)
    size = len(item.encode("utf-8"))
    assert list(iter_trace_events(path, max_value_bytes=size)) == (
        [{"x": "éé"}] if item.startswith("{") else []
    )
    integrity.clear()
    with pytest.raises(ProfilerQueryError, match="byte bound"):
        list(iter_trace_events(path, max_value_bytes=size - 1))
    assert integrity == [{"dropped_records": 1, "dropped_reasons": ["trace_value_too_large"]}]


@pytest.mark.parametrize(
    ("document", "error"),
    [
        ('[{"name":"a"}] trailing', "trailing data"),
        ("[{},\x00" + "x" * 8192, "expected JSON value"),
        ('{"ignored":[1,],"traceEvents":[]}', "invalid JSON trace"),
        ('{"traceEvents":[{}],"traceEvents":[]}', "duplicate traceEvents"),
        ('{"traceEvents":{}}', "traceEvents must be an array"),
    ],
)
def test_trace_rejects_invalid_documents(tmp_path, monkeypatch, document, error):
    path = tmp_path / "trace.json"
    path.write_text(document, encoding="utf-8")
    monkeypatch.setattr(_dfx_trace, "record_integrity", lambda **values: None)
    with pytest.raises(ProfilerSchemaError, match=error):
        list(iter_trace_events(path))


@pytest.mark.parametrize("bad_duration", [" malformed ", "NaN", "-1", "0.0001", "1e999999", "1e_2"])
def test_csv_rejects_bad_duration_in_strict_and_window_reads(tmp_path, bad_duration):
    path = tmp_path / "kernel_details.csv"
    path.write_text(
        "Name,Start Time(us),Duration(us),End Time(us),Accelerator Core\n"
        f"broken,1,{bad_duration},2,AI_CORE\n"
        "recovered,2,,3,AI_CORE\n"
        "measured,3,0.0015,4,AI_CORE\n",
        encoding="utf-8",
    )
    source = CsvSource(probe_csv(path), rank_id="0", rank_index=0)
    with pytest.raises(ProfilerSchemaError, match="CSV line 2") as exc:
        list(source.iter_events(strict=True))
    assert f"duration={bad_duration!r}" in str(exc.value)

    events, stats = source.read_windows([Window(0, 5000)])[0]
    assert stats.bad_rows == 1
    assert stats.rows_read == 3
    assert [(event.name, event.start_ns, event.end_ns) for event in events] == [
        ("recovered", 2000, 3000),
        ("measured", 3000, 3002),
    ]
    assert events[0].clock_duration_tick is None
    assert events[1].clock_duration_tick == "0.0015"


@pytest.mark.parametrize(
    ("columns", "values", "expected_type"),
    [
        ("Accelerator Core", "AI_CORE", ""),
        ("Task Type", "AI_CORE", ""),
        ("Accelerator Core,Task Type", "AI_CORE,AI_CORE", ""),
        ("Accelerator Core,OP Type", "AI_CORE,", ""),
        ("Accelerator Core,OP Type", "AI_CORE,MatMul", "MatMul"),
    ],
)
def test_csv_keeps_engine_and_captured_operator_type_distinct(tmp_path, columns, values, expected_type):
    path = tmp_path / "kernel_details.csv"
    path.write_text(f"Name,Start,End,{columns}\noperation,1,2,{values}\n", encoding="utf-8")
    source = CsvSource(probe_csv(path), rank_id="0", rank_index=0)
    (event,) = source.iter_events(strict=True)
    assert event.op_type == expected_type
    assert event.field_presence["op_type"] is bool(expected_type)
    assert event.core == event.task_type == "AI_CORE"
    assert (event.start_ns, event.end_ns) == (1000, 2000)


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "capture.db"
    connection = open_database(path)
    assert connection is not None
    with closing(connection), connection:
        connection.executescript(
            """
            CREATE TABLE STRING_IDS(id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO STRING_IDS VALUES (1, 'original'), (2, 'conflicting'), (7, 'string collision');
            CREATE TABLE TASK(globalTaskId INTEGER, startNs INTEGER, endNs INTEGER, deviceId INTEGER,
                              streamId INTEGER, taskId INTEGER, modelId INTEGER, contextId INTEGER, taskType TEXT);
            INSERT INTO TASK VALUES (10, 100, 200, 0, 1, 2, 3, 4, 'AI_CORE');
            CREATE TABLE COMPUTE_TASK_INFO(globalTaskId INTEGER, name INTEGER, opType TEXT, taskType TEXT);
            INSERT INTO COMPUTE_TASK_INFO VALUES (10, 1, 'MatMul', 'AI_CORE');
            CREATE TABLE COMMUNICATION_SCHEDULE_TASK_INFO(
                globalTaskId INTEGER, name INTEGER, opType TEXT, taskType TEXT
            );
            INSERT INTO COMMUNICATION_SCHEDULE_TASK_INFO VALUES (10, 1, 'AllReduce', 'HCCL');
            CREATE TABLE COMMUNICATION_OP(
                opName INTEGER, opType TEXT, startNs INTEGER, endNs INTEGER, deviceId INTEGER, algType INTEGER
            );
            INSERT INTO COMMUNICATION_OP VALUES (1, 'AllReduce', 100, 200, 0, 7);
            """
        )
        connection.commit()
        yield path, connection


@pytest.mark.parametrize("table", ["COMPUTE_TASK_INFO", "COMMUNICATION_SCHEDULE_TASK_INFO"])
def test_db_rejects_descriptor_conflicts_with_only_one_task(database, table):
    path, connection = database
    connection.execute(f"INSERT INTO {table} VALUES (10, 2, 'Other', 'AI_CORE')")
    connection.commit()
    with pytest.raises(ProfilerSchemaError, match=rf"{table} globalTaskId 10.*rowids 1 and 2"):
        DbSource(probe_db(path)).iter_window(Window(0, 300))


def test_db_unique_descriptors_allow_multiple_physical_tasks(database):
    path, connection = database
    connection.execute("INSERT INTO TASK VALUES (10, 210, 250, 0, 1, 5, 3, 4, 'AI_CORE')")
    connection.commit()
    events, stats = DbSource(probe_db(path)).iter_window(Window(0, 300))
    assert stats.compute_rows == stats.comm_sched_rows == 2
    assert {event.task_id for event in events if event.table == "COMPUTE_TASK_INFO"} == {"2", "5"}


@pytest.mark.parametrize(
    ("enum_ddl", "algorithm"),
    [
        ("", "<unresolved:7>"),
        ("CREATE TABLE ENUM_HCCL_ALGO_TYPE(id INTEGER, name TEXT);", "<unresolved:7>"),
        (
            "CREATE TABLE ENUM_HCCL_ALGO_TYPE(id INTEGER, name TEXT);"
            "INSERT INTO ENUM_HCCL_ALGO_TYPE VALUES (7, 'AlgType::NHR');",
            "AlgType::NHR",
        ),
        (
            "CREATE TABLE ENUM_HCCL_ALGO_TYPE(id INTEGER, name TEXT);"
            "INSERT INTO ENUM_HCCL_ALGO_TYPE VALUES (8, 'AlgType::NHR');",
            "<unresolved:7>",
        ),
    ],
)
def test_db_algorithm_ids_only_resolve_in_enum_namespace(database, enum_ddl, algorithm):
    path, connection = database
    connection.executescript(enum_ddl)
    events, _ = DbSource(probe_db(path)).iter_window(Window(0, 300))
    (comm,) = (event for event in events if event.table == "COMMUNICATION_OP")
    assert comm.locator["algorithm"] == algorithm


@pytest.mark.parametrize(
    ("ddl", "message"),
    [
        ("CREATE TABLE ENUM_HCCL_ALGO_TYPE(value TEXT);", "expected id and name"),
        (
            "CREATE TABLE ENUM_HCCL_ALGO_TYPE(id INTEGER, name TEXT);"
            "INSERT INTO ENUM_HCCL_ALGO_TYPE VALUES (7, NULL);",
            "invalid enum entry",
        ),
        (
            "CREATE TABLE ENUM_HCCL_ALGO_TYPE(id INTEGER, name TEXT);"
            "INSERT INTO ENUM_HCCL_ALGO_TYPE VALUES (7, 'Ring'), (7, 'NHR');",
            "duplicate enum id 7",
        ),
    ],
)
def test_db_rejects_present_malformed_algorithm_enum(database, ddl, message):
    path, connection = database
    connection.executescript(ddl)
    with pytest.raises(ProfilerSchemaError, match=rf"ENUM_HCCL_ALGO_TYPE: {message}"):
        DbSource(probe_db(path)).iter_window(Window(0, 300))
