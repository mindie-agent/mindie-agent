# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Child DFX telemetry for the profiler (Seam S1, <= 2,048 B)."""
from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Iterator
from typing import Any

from mindie_agent.core.dfx_trace import (
    CHILD_ERROR_SCHEMA,
    DFX_TRACE_SENTINEL,
    build_dfx_trace_sentinel,
    format_degraded_reason_token,
    write_child_error,
    write_dfx_trace_sentinel,
)
from mindie_agent.core.redact import redact_text_local

SENTINEL = DFX_TRACE_SENTINEL
ERROR_SCHEMA = CHILD_ERROR_SCHEMA
SCHEMA, COMPONENT, MAX_SENTINEL_BYTES, MISSING_RANKS_PREVIEW_MAX = (
    "mindie-dfx-child/1", "mindie_profiler", 2048, 32,
)
PHASE_KEYS = ("discover", "schema_probe", "window_read", "accounting", "enrichment", "collective_readiness", "report_write")
_TLS = threading.local()

def is_active() -> bool:
    s = getattr(_TLS, "state", None)
    if isinstance(s, dict) and s.get("active") is not None:
        return bool(s["active"])
    return os.environ.get("MINDIE_DFX_TRACE") == "1" or os.environ.get("MINDIE_DFX_TRACE_PROTOCOL") == "1"
def reset(*, op_id: str | None = None, active: bool | None = None) -> dict[str, Any]:
    _TLS.state = {
        "active": active, "op_id": os.environ.get("MINDIE_DFX_OP_ID", "") if op_id is None else str(op_id),
        "phase_timings_ms": {k: 0.0 for k in PHASE_KEYS}, "lock_wait_ms": 0.0, "lock_key": "",
        "degraded": False, "degraded_reasons": [], "profiler_integrity": {
            "dropped_records": 0, "dropped_reasons": [], "skipped_corrupt_lines": 0, "missing_ranks": [],
            "missing_ranks_total": 0, "incomplete_window": False, "trace_files_found": 0,
            "kernels_parsed": 0, "alignment_confidence": None, "index_rebuilt": False,
        },
    }
    return _TLS.state
def get_state() -> dict[str, Any]:
    return s if isinstance(s := getattr(_TLS, "state", None), dict) else reset()
def record_phase(phase: str, elapsed_ms: float) -> None:
    if phase in (timings := get_state()["phase_timings_ms"]):
        timings[phase] = round(float(timings[phase]) + max(0.0, float(elapsed_ms)), 3)

@contextlib.contextmanager
def phase_timer(phase: str) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        record_phase(phase, (time.perf_counter() - started) * 1000.0)
def record_lock_wait(lock_key: str, elapsed_ms: float) -> None:
    s = get_state()
    s["lock_wait_ms"] = round(float(s["lock_wait_ms"]) + max(0.0, float(elapsed_ms)), 3)
    base, parent = os.path.basename(t := lock_key.rstrip("/\\")), os.path.basename(os.path.dirname(t))
    s["lock_key"] = redact_text_local(f"{parent}/{base}" if parent and base else (base or lock_key))[:64]
def record_degraded(code: str, detail: str = "") -> None:
    s = get_state()
    s["degraded"] = True
    tok = format_degraded_reason_token((redact_text_local(str(code)), str(detail)))
    if tok not in s["degraded_reasons"] and len(s["degraded_reasons"]) < 32:
        s["degraded_reasons"].append(tok)
def record_integrity(**kwargs: Any) -> None:
    integ = get_state()["profiler_integrity"]
    for key in ("dropped_records", "skipped_corrupt_lines", "trace_files_found", "kernels_parsed"):
        if kwargs.get(key) is not None:
            integ[key] = int(integ[key]) + int(kwargs[key])
    for item in kwargs.get("dropped_reasons") or ():
        if (tok := redact_text_local(str(item))[:120]) and tok not in integ["dropped_reasons"] and len(integ["dropped_reasons"]) < 32:
            integ["dropped_reasons"].append(tok)
    for r in kwargs.get("missing_ranks") or ():
        if isinstance(r, int) and not isinstance(r, bool) and r not in integ["missing_ranks"]:
            integ["missing_ranks"].append(r)
    for flag in ("incomplete_window", "index_rebuilt"):
        if kwargs.get(flag):
            integ[flag] = True
    if kwargs.get("alignment_confidence") is not None:
        integ["alignment_confidence"] = kwargs["alignment_confidence"]

def emit_sentinel(stream: Any = None, *, command: str = "", exit_code: int = 0) -> str | None:
    if not is_active():
        return None
    s = get_state()
    all_missing = sorted(s["profiler_integrity"]["missing_ranks"])
    integ = {**s["profiler_integrity"], "dropped_reasons": list(s["profiler_integrity"]["dropped_reasons"]),
             "missing_ranks": all_missing[:MISSING_RANKS_PREVIEW_MAX],
             "missing_ranks_total": max(len(all_missing), int(s["profiler_integrity"].get("missing_ranks_total", 0)))}
    p: dict[str, Any] = {
        "schema": SCHEMA, "component": COMPONENT, "op_id": redact_text_local(s["op_id"] or os.environ.get("MINDIE_DFX_OP_ID", ""))[:64],
        "command": redact_text_local(str(command))[:64], "exit_code": int(exit_code), "degraded": bool(s["degraded"]),
        "degraded_reasons": list(s["degraded_reasons"]), "phase_timings_ms": dict(s["phase_timings_ms"]),
        "lock_wait_ms": float(s["lock_wait_ms"]), "lock_key": str(s["lock_key"]), "profiler_integrity": integ,
    }
    def oversized() -> bool:
        return len(build_dfx_trace_sentinel(p)) > MAX_SENTINEL_BYTES
    if oversized():
        integ["dropped_reasons"], p["degraded_reasons"] = [str(x)[:48] for x in integ["dropped_reasons"][:4]], [str(x)[:48] for x in p["degraded_reasons"][:8]]
        while p["degraded_reasons"] and oversized():
            p["degraded_reasons"].pop()
        while integ["missing_ranks"] and oversized():
            integ["missing_ranks"] = integ["missing_ranks"][: len(integ["missing_ranks"]) // 2]
        if oversized():
            integ["dropped_reasons"], integ["missing_ranks"], p["degraded_reasons"] = [], [], (["trimmed"] if p["degraded"] else [])
            p["lock_key"], p["op_id"] = str(p.get("lock_key", ""))[:48], str(p.get("op_id", ""))[:64]
    return write_dfx_trace_sentinel(p, stream=stream)

def emit_child_error(exc: BaseException, *, exit_code: int = 1, stream: Any = None, message: str | None = None) -> str:
    s = get_state()
    return write_child_error(
        exc, component=COMPONENT, op_id=s["op_id"] or os.environ.get("MINDIE_DFX_OP_ID", ""),
        exit_code=exit_code, message=None if message is None else str(message), stream=stream, ensure_ascii=False,
    )
