# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise import-sensitive checks in an independent Python interpreter."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned


@contextmanager
def _warmed_core_pair() -> Iterator[None]:
    """Keep cold-start samples on two warmed cores so Linux `ondemand` cpufreq stays at peak frequency."""
    if not sys.platform.startswith("linux"):
        yield
        return
    orig_affinity = os.sched_getaffinity(0)
    if len(orig_affinity) < 2:
        yield
        return
    ordered = sorted(orig_affinity)
    start = (os.getpid() * 2) % len(ordered)
    c1, c2 = ordered[start], ordered[(start + 1) % len(ordered)]

    def _ramp(cpu: int) -> None:
        os.sched_setaffinity(0, {cpu})
        until = time.perf_counter() + 0.08
        while time.perf_counter() < until:
            pass

    try:
        helper = threading.Thread(target=_ramp, args=(c2,))
        helper.start()
        _ramp(c1)
        helper.join()
        os.sched_setaffinity(0, {c1, c2})
        yield
    finally:
        os.sched_setaffinity(0, orig_affinity)


def check_in_fresh_python(source: str) -> None:
    result = run_owned(ProcessSpec(
        (sys.executable, "-c", source),
        deadline=Deadline.from_timeout(20),
        env_overrides=(("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"),),
    ))
    assert result.exit_code == 0, (result.stdout, result.stderr)


@dataclass(frozen=True, slots=True)
class ColdCommandResult:
    start_ns: int
    end_ns: int
    exit_code: int
    stdout: str
    stderr: str

    @property
    def elapsed_ms(self) -> float:
        return (self.end_ns - self.start_ns) / 1_000_000


def cold_commands(
    commands: tuple[tuple[str, ...], ...], *, timeout_s: float, unset_pythonpath: bool = False,
    cwd: Path | None = None,
) -> tuple[ColdCommandResult, ...]:
    """Time real launches from a small fixed-size driver independent of worker RSS.

    Linux run_owned uses fork followed by exec to set the parent-death signal.
    Forking a worker that collected the entire test suite measures its page tables.
    The driver includes the owned-process spawn in every sample.
    """
    root = Path(__file__).resolve().parents[2]
    result = run_owned(ProcessSpec(
        (sys.executable, "-B", "-S", "-m", "tests.gates.isolated_python"),
        deadline=Deadline.from_timeout(5 + timeout_s * len(commands)), cwd=root,
        stdin_bytes=json.dumps((commands, timeout_s, unset_pythonpath, str(cwd or root))).encode(),
        env_overrides=(("PYTHONPATH", str(root)),),
    ))
    assert result.exit_code == 0 and not result.timed_out, result.stderr
    assert not result.stdout_truncated and not result.stderr_truncated
    rows = json.loads(result.stdout)
    assert len(rows) == len(commands)
    return tuple(ColdCommandResult(*row) for row in rows)


def _run_cold_commands() -> None:
    commands, timeout_s, unset_pythonpath, cwd = json.load(sys.stdin)
    rows = []
    with _warmed_core_pair():
        for argv in commands:
            spec = ProcessSpec(
                tuple(argv), Deadline.from_timeout(timeout_s), cwd=Path(cwd),
                env_unset=("PYTHONPATH",) if unset_pythonpath else (),
            )
            started = time.perf_counter_ns()
            proc = run_owned(spec)
            ended = time.perf_counter_ns()
            assert proc.exit_code is not None and not proc.timed_out and not proc.cancelled, (proc.exit_code, proc.stderr)
            assert not proc.stdout_truncated and not proc.stderr_truncated
            rows.append((started, ended, proc.exit_code, proc.stdout.decode(), proc.stderr.decode()))
    print(json.dumps(rows))


if __name__ == "__main__":
    _run_cold_commands()
