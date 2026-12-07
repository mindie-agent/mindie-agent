# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind C7 observed context to the existing collective engine.

[Role]
  Validate C7 rank coverage/typed calls and start an existing collective plan
  with the *pipeline's actual* per-rank ready events.  An optional T06 startup
  service becomes an Engine gate on those same events.  C7 entry/completion
  and same-stream order are observed context, never a ready threshold.
[Invariants]
  * Readiness comes from the ordinary engine op/resource pipeline.
  * A rank-local or cross-rank observed timestamp never creates a delay.
  * Missing causal predecessor/clock evidence stays unknown.
  * A missing startup service records an unknown and submits no invented delay.
  * No extra service demand is added; waits and hardware work stay separate.
[Timeouts & Locks]
  Pure record validation and event submission on the caller's Engine.
[Side-Effect Policy]
  Submits the caller's plan events; reads only the supplied C7 report.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict, TypeGuard, runtime_checkable

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.engine_types import TaskSubmissionFields
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonValue, PlainJsonValue


@runtime_checkable
class _StartupSource(Protocol):
    @property
    def source(self) -> JsonValue | PlainJsonValue: ...


if TYPE_CHECKING:
    from ..engine import Engine, Event

    _Field = JsonValue | PlainJsonValue
    _Record = Mapping[str, _Field]
    _Report = _Field | _Record

    class _StartupService(Protocol):
        @property
        def startup_us(self) -> float | str | None: ...

    class _ParticipantPlan(Protocol):
        def start_participants(
            self, engine: Engine, name: str, ready_by_rank: Mapping[int, Event], *, owner: str = "",
        ) -> dict[int, Event]: ...

    class _StartupReceipt(TypedDict):
        status: str
        startup_us: float | None
        source: JsonValue | PlainJsonValue | Mapping[str, JsonValue | PlainJsonValue]
        boundary: str

    class _RankReadiness(TypedDict):
        event: Event
        call_id: JsonValue | PlainJsonValue
        operation: dict[str, JsonValue | PlainJsonValue]
        entry_ns: JsonValue | PlainJsonValue
        completion_ns: JsonValue | PlainJsonValue
        observed_context: dict[str, JsonValue | PlainJsonValue]
        clock: dict[str, JsonValue | PlainJsonValue]
        dependencies: tuple[JsonValue | PlainJsonValue, ...]
        waits: tuple[JsonValue | PlainJsonValue, ...]
        unknowns: tuple[JsonValue | PlainJsonValue, ...]
        readiness_basis: str
        protocol_startup: NotRequired[_StartupReceipt]

    class _ReadinessSkew(TypedDict):
        status: str
        ready_ms: dict[int, float]
        skew_ms: float | None
        observed_ranks: int
        basis: NotRequired[str]

SCHEMA = "mindie-profiler/collective-readiness/1"


def _is_record(value: _Report) -> TypeGuard[_Record]:
    return isinstance(value, Mapping)


def _record(value: _Field) -> _Record:
    if not value:
        return {}
    if _is_record(value):
        return value
    raise ModelingError("collective_readiness_expected_record")


def _array(value: _Field) -> Sequence[_Field]:
    if not value:
        return ()
    if isinstance(value, (list, tuple)):
        return value
    raise ModelingError("collective_readiness_expected_array")


def _numeric(value: _Field) -> int | float | str:
    if isinstance(value, (int, float, str)):
        return value
    raise ModelingError(f"collective_readiness_expected_number:{value!r}")


def _rank_index(call: Mapping[str, JsonValue | PlainJsonValue]) -> int:
    value = call.get("rank_index")
    if isinstance(value, int):
        return value
    rank = str(call.get("rank_id") or "")
    suffix = rank.rsplit("_", 1)[-1]
    if suffix.isdigit():
        return int(suffix)
    raise ModelingError(f"collective_readiness_rank_index_missing:{rank}")


def _normalise_dtype(value: JsonValue | PlainJsonValue) -> str:
    text = str(value or "").lower()
    return {"bfp16": "bf16", "bfloat16": "bf16", "fp32": "fp32",
            "float32": "fp32", "fp16": "fp16", "float16": "fp16"}.get(text, text)


def _select_calls(
    report: _Report,
    call_id: str | None,
    connection_id: str | None = None,
    ordinal: int | None = None,
    communicator: str | None = None,
) -> dict[int, Mapping[str, JsonValue | PlainJsonValue]]:
    if not _is_record(report):
        raise ModelingError("collective_readiness_schema_unknown")
    doc = report.get("collective_readiness", report)
    if not _is_record(doc) or doc.get("schema") != SCHEMA:
        raise ModelingError("collective_readiness_schema_unknown")
    calls = [item for item in _array(doc.get("calls")) if _is_record(item)]
    if call_id is not None:
        calls = [item for item in calls if item.get("call_id") == call_id
                 or _record(item.get("operation")).get("op_name") == call_id]
    if communicator is not None:
        calls = [item for item in calls
                 if str(_record(item.get("operation")).get("communicator")
                        or _record(item.get("operation")).get("group_name"))
                 == str(communicator)]
    if connection_id is not None:
        calls = [item for item in calls
                 if str(item.get("connection_id")) == str(connection_id)]
    if ordinal is not None:
        calls = [item for item in calls
                 if int(_numeric(item.get("call_ordinal", -1))) == int(ordinal)]
    if not calls:
        raise ModelingError("collective_readiness_no_matching_call")
    by_rank = {}
    for call in calls:
        rank = _rank_index(call)
        if rank in by_rank:
            raise ModelingError(f"collective_readiness_duplicate_rank:{rank}")
        by_rank[rank] = call
    return by_rank


def _validate(
    calls: Mapping[int, Mapping[str, JsonValue | PlainJsonValue]],
    ready_by_rank: Mapping[int, Event],
    require_typed: bool,
    expected_collective: str | None = None,
    expected_bytes: float | None = None,
    expected_dtype: str | None = None,
    expected_group_size: int | None = None,
) -> dict[int, _RankReadiness]:
    if set(calls) != set(ready_by_rank):
        raise ModelingError(
            "collective_readiness_ready_coverage_mismatch:"
            f"calls={sorted(calls)}:ready={sorted(ready_by_rank)}")
    observed: dict[int, _RankReadiness] = {}
    for rank, call in calls.items():
        operation = dict(_record(call.get("operation")))
        if expected_collective is not None and operation.get(
                "collective") != expected_collective:
            raise ModelingError(
                f"collective_readiness_collective_mismatch:{rank}:"
                f"{operation.get('collective')}!={expected_collective}")
        if (expected_dtype is not None
                and _normalise_dtype(operation.get("dtype"))
                != _normalise_dtype(expected_dtype)):
            raise ModelingError(
                f"collective_readiness_dtype_mismatch:{rank}:"
                f"{operation.get('dtype')}!={expected_dtype}")
        if expected_bytes is not None and operation.get("typed_bytes") != expected_bytes:
            raise ModelingError(
                f"collective_readiness_bytes_mismatch:{rank}:"
                f"{operation.get('typed_bytes')}!={expected_bytes}")
        rank_size = operation.get("rank_size")
        if (expected_group_size is not None and rank_size not in (None, 0)
                and int(_numeric(rank_size)) != int(expected_group_size)):
            raise ModelingError(
                f"collective_readiness_group_mismatch:{rank}:"
                f"{rank_size}!={expected_group_size}")
        typed_bytes = operation.get("typed_bytes")
        if require_typed and (not operation.get("dtype")
                or not isinstance(typed_bytes, (int, float)) or typed_bytes <= 0):
            raise ModelingError(f"collective_readiness_typed_admission_missing:{rank}")
        observed[rank] = {
            "event": ready_by_rank[rank],
            "call_id": call.get("call_id"),
            "operation": operation,
            "entry_ns": _record(call.get("entry")).get("start_ns"),
            "completion_ns": _record(call.get("completion")).get("end_ns"),
            "observed_context": dict(_record(call.get("observed_context"))),
            "clock": dict(_record(call.get("clock"))),
            "dependencies": tuple(_array(call.get("dependencies"))),
            "waits": tuple(_array(call.get("waits"))),
            "unknowns": tuple(_array(call.get("unknowns"))),
            "readiness_basis": "pipeline_engine_event",
        }
    return observed


def bind_pipeline_ready(
    report: _Report, ready_by_rank: Mapping[int, Event], *,
    call_id: str | None = None, require_typed: bool = True,
    expected_collective: str | None = None, expected_bytes: float | None = None,
    expected_dtype: str | None = None, expected_group_size: int | None = None,
    connection_id: str | None = None, ordinal: int | None = None,
    communicator: str | None = None,
) -> dict[int, _RankReadiness]:
    """Validate C7 against actual pipeline ready events; return context only."""
    calls = _select_calls(report, call_id, connection_id=connection_id,
                          ordinal=ordinal, communicator=communicator)
    return _validate(calls, ready_by_rank, require_typed,
                     expected_collective=expected_collective,
                     expected_bytes=expected_bytes, expected_dtype=expected_dtype,
                     expected_group_size=expected_group_size)


def _startup_value(
    service: _StartupService | Mapping[str, JsonValue | PlainJsonValue] | None,
) -> float | None:
    if service is None:
        return None
    value = (service.get("startup_us") if isinstance(service, Mapping)
             else service.startup_us)
    if value is None:
        return None
    number = float(_numeric(value))
    if not math.isfinite(number) or number < 0:
        raise ModelingError(f"collective_readiness_startup_invalid:{value}")
    return number


def protocol_startup_gate(
    engine: Engine,
    ready_by_rank: Mapping[int, Event],
    service: _StartupService | Mapping[str, JsonValue | PlainJsonValue] | None,
    *,
    name: str = "protocol_startup",
    owner: str = "collective_readiness",
) -> tuple[dict[int, Event], _StartupReceipt]:
    """Submit one explicit protocol-startup gate per participant rank.

    ``service`` is an already-normalized T06 resource/phase record (mapping or
    object with ``startup_us``).  Its fixed term is an Engine event in the same
    program as the collective, not an additive estimate outside it.  Missing
    service data stays an explicit unknown and submits no invented delay.
    """
    startup_us = _startup_value(service)
    source = (dict(service) if isinstance(service, Mapping)
              else service.source if isinstance(service, _StartupSource) else None)
    if startup_us is None:
        return dict(ready_by_rank), {
            "status": "unknown_not_submitted",
            "startup_us": None,
            "source": source,
            "boundary": "protocol_startup_gate_not_submitted",
        }
    gates = {}
    for rank in sorted(ready_by_rank):
        gates[rank] = engine.submit(
            f"{name}:rank{rank}", after=(ready_by_rank[rank],),
            latency=startup_us / 1000.0, owner=owner,
            metadata=TaskSubmissionFields({"service_boundary": "protocol_startup",
                      "startup_us": startup_us,
                      "rank": rank}))
    return gates, {
        "status": "submitted",
        "startup_us": startup_us,
        "source": source,
        "boundary": "protocol_startup_gate_once_per_rank",
    }


def rank_ready_span(times: Sequence[float]) -> float:
    """Return the last-minus-first arrival in the common input time unit."""
    if not times or any(not math.isfinite(time) or time < 0 for time in times):
        raise ModelingError("collective_ready_times_require_finite_nonnegative_values")
    return max(times) - min(times)


def synchronous_collective_timing(
    ready_by_rank: Mapping[int, Event], complete: Event,
) -> Slot[tuple[float, float]]:
    """Return (intrinsic duration, arrival skew) in ms from settled pipeline events."""
    if not ready_by_rank or complete.time is None:
        return EMPTY_SLOT
    times = tuple(event.time for event in ready_by_rank.values())
    ready = tuple(time for time in times if time is not None)
    if len(ready) != len(times):
        return EMPTY_SLOT
    intrinsic = complete.time - max(ready)
    if intrinsic < 0:
        raise ModelingError("collective_completion_precedes_rank_readiness")
    return Slot.of((intrinsic, rank_ready_span(ready)))


def readiness_skew(context: Mapping[int, _RankReadiness]) -> _ReadinessSkew:
    """Report actual per-rank ready times; never invent skew from C7 stamps."""
    times = {}
    for rank, item in context.items():
        if (time := item["event"].time) is not None:
            times[rank] = time
    if not times:
        return {"status": "unknown", "ready_ms": {}, "skew_ms": None,
                "observed_ranks": 0}
    return {
        "status": "pipeline_events",
        "ready_ms": times,
        "skew_ms": rank_ready_span(tuple(times.values())),
        "observed_ranks": len(times),
        "basis": "actual_engine_event_times_not_C7_clock",
    }


def start_with_pipeline(
    report: _Report,
    engine: Engine,
    plan: _ParticipantPlan,
    ready_by_rank: Mapping[int, Event],
    *,
    call_id: str | None = None,
    require_typed: bool = True,
    expected_collective: str | None = None,
    expected_bytes: float | None = None,
    expected_dtype: str | None = None,
    expected_group_size: int | None = None,
    connection_id: str | None = None,
    ordinal: int | None = None,
    communicator: str | None = None,
    startup_service: _StartupService | Mapping[str, JsonValue | PlainJsonValue] | None = None,
    name: str = "collective_readiness",
) -> tuple[dict[int, Event], dict[int, _RankReadiness]]:
    """Start an existing plan with actual pipeline readiness plus C7 context.

    An explicit T06 startup service becomes a gate in the same Engine before
    the plan entry.  The gate's completion is the rank's new ready event, so a
    slow rank delays the plan through a real dependency rather than a fitted
    collective-wide offset.
    """
    context = bind_pipeline_ready(
        report, ready_by_rank, call_id=call_id, require_typed=require_typed,
        expected_collective=expected_collective, expected_bytes=expected_bytes,
        expected_dtype=expected_dtype, expected_group_size=expected_group_size,
        connection_id=connection_id, ordinal=ordinal,
        communicator=communicator)
    gates, startup = protocol_startup_gate(
        engine, ready_by_rank, startup_service,
        name=f"{name}:startup", owner="collective_readiness")
    for item in context.values():
        item["protocol_startup"] = startup
    completions = plan.start_participants(
        engine, f"{name}:plan", gates, owner="collective_readiness")
    return completions, context
