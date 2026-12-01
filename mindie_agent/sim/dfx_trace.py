# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure-stdlib child DFX telemetry for mindie_sim (Seam S1, <= 2,048 B)."""
from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from typing import Any

from mindie_agent.core.dfx_progress import ProgressTracker
from mindie_agent.core.redact import redact_local

SENTINEL, SCHEMA, ERROR_SCHEMA, COMPONENT = "__MINDIE_DFX_TRACE__", "mindie-dfx-child/1", "mindie-child-error/1", "mindie_sim"
MAX_SENTINEL_BYTES, MAX_REASONS, MAX_FALLBACK_OPS = 2048, 32, 20
MAX_DETAIL_CHARS, MAX_TRIMMED_CHARS, MAX_TAG_CHARS, MAX_ERROR_CHARS = 120, 48, 64, 1024
TRIMMED_ITEMS_LIMIT, MS_PER_SECOND, ROUND_DIGITS = 8, 1000.0, 3
PHASE_KEYS, _TLS = ("ingress", "compose", "lower", "schedule", "export", "cli_total"), threading.local()


def redact_dfx_text(text: str) -> str:
    """Apply the same local redaction as the control-plane DFX trace."""
    return redact_local(text)[0].redacted_text


def is_active() -> bool:
    s = getattr(_TLS, "state", None)
    if isinstance(s, dict) and s.get("active") is not None:
        return bool(s["active"])
    return os.environ.get("MINDIE_DFX_TRACE") == "1" or os.environ.get("MINDIE_DFX_TRACE_PROTOCOL") == "1"
def reset(*, op_id: str | None = None, active: bool | None = None) -> dict[str, Any]:
    _TLS.state = {"active": active, "op_id": os.environ.get("MINDIE_DFX_OP_ID", "") if op_id is None else str(op_id), "phase_timings_ms": {k: 0.0 for k in PHASE_KEYS}, "degraded": False, "degraded_reasons": [], "sim_provenance": {"calibration_source": "unspecified", "calibrated_ops_ratio": None, "fallback_ops": [], "fallback_ops_total": 0, "backend_used": "unspecified"}}
    return _TLS.state
def get_state() -> dict[str, Any]:
    return s if isinstance(s := getattr(_TLS, "state", None), dict) else reset()
def record_phase(phase: str, elapsed_ms: float) -> None:
    if phase in (timings := get_state()["phase_timings_ms"]):
        timings[phase] = round(float(timings[phase]) + max(0.0, float(elapsed_ms)), ROUND_DIGITS)
def record_degraded(code: str, detail: str = "") -> None:
    s, clean_code = get_state(), redact_dfx_text(str(code))
    clean = redact_dfx_text(str(detail).replace("\r", " ").replace("\n", " ").strip())[:MAX_DETAIL_CHARS]
    s["degraded"], tok = True, (f"{clean_code}:{clean}" if clean else clean_code)
    if tok not in s["degraded_reasons"] and len(s["degraded_reasons"]) < MAX_REASONS:
        s["degraded_reasons"].append(tok)

def record_provenance(*, calibration_source: str | None = None, calibrated_ops_ratio: float | None = None, fallback_ops: Sequence[str] | None = None, fallback_ops_total: int | None = None, backend_used: str | None = None) -> None:
    prov = get_state()["sim_provenance"]
    if calibration_source is not None:
        prov["calibration_source"] = redact_dfx_text(str(calibration_source))[:MAX_TAG_CHARS]
    if calibrated_ops_ratio is not None:
        prov["calibrated_ops_ratio"] = round(float(calibrated_ops_ratio), ROUND_DIGITS)
    if fallback_ops is not None:
        ops = [redact_dfx_text(str(op))[:MAX_TRIMMED_CHARS] for op in fallback_ops]
        prov["fallback_ops"], prov["fallback_ops_total"] = ops[:MAX_FALLBACK_OPS], max(len(ops), int(fallback_ops_total or 0))
    elif fallback_ops_total is not None:
        prov["fallback_ops_total"] = int(fallback_ops_total)
    if backend_used is not None:
        prov["backend_used"] = redact_dfx_text(str(backend_used))[:MAX_TAG_CHARS]

def _write(stream: Any, line: str) -> str:
    target = sys.stderr if stream is None else stream
    target.write(line)
    target.flush()
    return line

def emit_sentinel(stream: Any = None, *, command: str = "", exit_code: int = 0) -> str | None:
    if not is_active():
        return None
    s = get_state()
    rp = s["sim_provenance"]
    prov = {**rp, "calibration_source": redact_dfx_text(str(rp.get("calibration_source", "unspecified")))[:MAX_TAG_CHARS], "backend_used": redact_dfx_text(str(rp.get("backend_used", "unspecified")))[:MAX_TAG_CHARS], "fallback_ops": [redact_dfx_text(str(op))[:MAX_TRIMMED_CHARS] for op in rp.get("fallback_ops", ())]}
    p: dict[str, Any] = {"schema": SCHEMA, "component": COMPONENT, "exit_code": int(exit_code), "degraded": bool(s["degraded"]), "op_id": redact_dfx_text(str(s["op_id"] or os.environ.get("MINDIE_DFX_OP_ID", "")))[:MAX_TAG_CHARS], "command": redact_dfx_text(str(command))[:MAX_TAG_CHARS], "phase_timings_ms": dict(s["phase_timings_ms"]), "degraded_reasons": [redact_dfx_text(str(item)) for item in s["degraded_reasons"]], "sim_provenance": prov}
    def enc() -> str:
        return f"{SENTINEL} " + json.dumps(p, ensure_ascii=True, separators=(",", ":")) + "\n"
    if len((line := enc()).encode("ascii")) > MAX_SENTINEL_BYTES:
        p["degraded_reasons"] = [str(x)[:MAX_TRIMMED_CHARS] for x in p["degraded_reasons"][:TRIMMED_ITEMS_LIMIT]]
        prov["fallback_ops"] = [str(x)[:MAX_TRIMMED_CHARS] for x in prov["fallback_ops"][:TRIMMED_ITEMS_LIMIT]]
        for bucket in (p["degraded_reasons"], prov["fallback_ops"]):
            while bucket and len((line := enc()).encode("ascii")) > MAX_SENTINEL_BYTES:
                bucket.pop()
        if len((line := enc()).encode("ascii")) > MAX_SENTINEL_BYTES:
            p["degraded_reasons"], prov["fallback_ops"] = (["trimmed"] if p["degraded"] else []), []
            line = enc()
    return _write(stream, line)

def emit_child_error(exc: BaseException, *, exit_code: int = 1, stream: Any = None, message: str | None = None) -> str:
    s = get_state()
    p = {"schema": ERROR_SCHEMA, "component": COMPONENT, "exit_code": int(exit_code), "op_id": redact_dfx_text(str(s["op_id"] or os.environ.get("MINDIE_DFX_OP_ID", "")))[:MAX_TAG_CHARS], "error_type": redact_dfx_text(type(exc).__name__), "message": redact_dfx_text(str(exc if message is None else message))[:MAX_ERROR_CHARS]}
    return _write(stream, json.dumps(p, ensure_ascii=True, separators=(",", ":")) + "\n")

@contextlib.contextmanager
def dfx_cli_scope(
    *, command: str = "", stream: Any = None, tracker: ProgressTracker | None = None,
    active: bool | None = None,
) -> Iterator[dict[str, Any]]:
    reset(active=active)
    started, box = time.perf_counter(), {"exit_code": 0}
    try:
        yield box
    finally:
        if tracker is not None:
            get_state()["phase_timings_ms"].update(tracker.stage_timings_ms())
        record_phase("cli_total", (time.perf_counter() - started) * MS_PER_SECOND)
        emit_sentinel(stream=stream, command=command, exit_code=int(box["exit_code"] or (sys.exc_info()[0] is not None)))
