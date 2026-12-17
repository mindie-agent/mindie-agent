# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Line-local communication symptoms and conservative job recovery guidance.

Peer liveness is supplied by the caller's supervisor, never inferred from silence
or a successful local poll. A peer death in either log overrides older health
evidence. This module does not initiate a collective or retain raw log text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

from mindie_agent.diagnostics.api import (
    CommHangCause,
    CommHangDiagnosis,
    CommHangFinding,
    CommRecovery,
    PeerHealth,
)

# Earlier causes take precedence over downstream symptoms of the same failure.
_PRIORITY: tuple[CommHangCause, ...] = (
    "dead_peer",
    "boot_id_mismatch",
    "address_span_mismatch",
    "peer_mapping_mismatch",
    "sq_credit_starvation",
    "cq_credit_starvation",
    "device_cycle_timeout",
    "host_count_poll_timeout",
)
_INVALID_LAYOUT = frozenset(("boot_id_mismatch", "address_span_mismatch", "peer_mapping_mismatch"))
_NEGATIVE_STATUS = re.compile(
    r"\b(?:dead_peer|peer_dead|rank_dead|peer_lost|lost_peer|boot_id_mismatch"
    r"|(?:peer_mapping|addr(?:ess)?_span)_mismatch|(?:sq|cq)_credit_starvation"
    r"|(?:host_count_poll|comm|udma|device_cycle)_timeout)\s*[:=]\s*(?:false|0)\b",
    re.IGNORECASE,
)
_DEAD = re.compile(
    r"\b(?:dead|lost|unreachable|disconnected|killed) (?:peer|rank)\b"
    r"|\b(?:peer|rank)(?: (?:rank |id )?\d+)? (?:process )?(?:is |was |has |has been |went )?"
    r"(?:died|dead|death|lost|unreachable|disconnected|killed|crashed|down|gone|aborted"
    r"|terminated|sigkill|sigsegv|signal (?:9|11)|exitcode [1-9]\d*"
    r"|exited (?:unexpectedly|with (?:non ?zero|(?:exit )?code [1-9]\d*|signal \d+)))\b"
    r"|\bconnection (?:reset|closed) by peer\b"
)
_MISMATCH = re.compile(
    r"\b(?:mismatch(?:ed)?|invalid|inconsistent|different|failed|failure|out of range)\b"
)
_TIMEOUT = re.compile(r"\b(?:timeout|timed out|time out)\b")
_CREDIT = re.compile(
    r"\b(?:credits? (?:starved|starvation|exhausted|exhaustion|depleted|unavailable|0)"
    r"|no (?:available )?credits?|out of credits?|credit underflow)\b"
)
_HOST_COUNT = re.compile(r"\b(?:counts? poll(?:ing)?|(?:poll|wait)(?:ing)? (?:for )?counts?)\b")
_DEVICE_CYCLE = re.compile(r"\b(?:getsystemcycle|cycle counter|cycles?|watchdog)\b")


def _symptoms(line: str) -> Iterable[CommHangCause]:
    # Negative status fields are common in watchdog telemetry. Strip just the
    # field, preserving any affirmative death report later on the same line.
    line = _NEGATIVE_STATUS.sub("", line)
    text = re.sub(r"[^a-z0-9]+", " ", line.casefold()).strip()
    words = set(text.split())
    if _DEAD.search(text):
        yield "dead_peer"
    if _MISMATCH.search(text):
        if "boot id" in text:
            yield "boot_id_mismatch"
        if words & {"shmem", "hcomm", "aclshmem"}:
            if "span" in words and words & {"addr", "address", "peer", "memory"}:
                yield "address_span_mismatch"
            if "peer" in words and words & {"map", "mapped", "mapping", "mappings"}:
                yield "peer_mapping_mismatch"
    if _CREDIT.search(text):
        if "sq" in words:
            yield "sq_credit_starvation"
        if "cq" in words:
            yield "cq_credit_starvation"
    if _TIMEOUT.search(text):
        if _HOST_COUNT.search(text):
            yield "host_count_poll_timeout"
        if (
            "udma timeout" in text
            or "getsystemcycle" in words
            or (
                _DEVICE_CYCLE.search(text)
                and words & {"device", "comm", "communication", "udma", "hcomm", "trap"}
            )
        ):
            yield "device_cycle_timeout"


def _findings(log: str, source: Literal["stderr", "device"]) -> Iterable[CommHangFinding]:
    seen: set[CommHangCause] = set()
    for number, line in enumerate(log.splitlines(), 1):
        for cause in _symptoms(line):
            if cause not in seen:
                seen.add(cause)
                yield CommHangFinding(cause, source, number)


def classify_comm_hang(
    stderr: str,
    device_log: str = "",
    *,
    peer_health: PeerHealth = "unknown",
    host_wait_interruptible: bool = False,
) -> CommHangDiagnosis:
    """Choose one safe next step, preserving the first occurrence of every symptom per log."""
    if (
        peer_health not in ("unknown", "all_healthy", "dead_peer")
        or type(host_wait_interruptible) is not bool
    ):
        raise ValueError("invalid health or wait-interruptibility evidence")
    findings = (*_findings(stderr, "stderr"), *_findings(device_log, "device"))
    causes = {finding.cause for finding in findings}
    if peer_health == "dead_peer" or "dead_peer" in causes:
        peer_health = "dead_peer"
        causes.add("dead_peer")
    primary: CommHangCause = next((cause for cause in _PRIORITY if cause in causes), "unknown")
    recovery: CommRecovery
    if peer_health == "dead_peer":
        recovery = "abort_local"
        guidance = "Stop submissions, abort locally on surviving ranks and restart the entire job."
    elif primary in _INVALID_LAYOUT:
        recovery = "abort_local"
        guidance = (
            "Abort locally. Correct host placement and peer mappings, then restart the entire job."
        )
    elif host_wait_interruptible and "host_count_poll_timeout" in causes:
        recovery = "abort_host_wait"
        guidance = (
            "Cancel the interruptible host poll. Check every rank before resuming submissions."
        )
    elif peer_health == "all_healthy" and causes:
        recovery = "reinitialize"
        guidance = (
            "Quiesce submissions on all healthy ranks and collectively reinitialize communication."
        )
    else:
        recovery = "inspect"
        guidance = "Check peer liveness and device logs before attempting recovery."
    return CommHangDiagnosis(
        primary,
        findings,
        peer_health,
        recovery,
        full_job_restart=recovery == "abort_local",
        collective_allowed=recovery == "reinitialize",
        guidance=guidance,
    )
