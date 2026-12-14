# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Control a short vLLM trace from token arrivals in an existing streaming client."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..sources.errors import ProfilerError, ProfilerUsageError
from ..sources.request_timings import ChunkRecorder, read_request_overlap, record_decode_requests
from .collect import (
    DEFAULT_TIMEOUT_SECONDS,
    ProfileController,
    ProfileWindowInjection,
    profile_iteration_options,
)


@contextmanager
def capture_decode_requests(
    directory: str | Path, *, endpoint: str, profile_dir: str | Path, expected_requests: int,
    max_iterations: int, delay_iterations: int = 0, timeout_s: float = DEFAULT_TIMEOUT_SECONDS,
) -> Iterator[ChunkRecorder]:
    """Notify the callback on each token-bearing chunk and join all clients before leaving.

    Pass token_count on every call only when the client knows exact new tokens per chunk.
    The caller owns a dedicated, warmed-up vLLM service with profiling enabled.
    The client and trace must use the same host clock. The worker iteration cap
    is requested once. Inspect the exported DB to check what was actually recorded.
    """
    limits = profile_iteration_options("start_profile", delay_iterations, max_iterations)
    if "max_iterations" not in limits:
        raise ProfilerUsageError("capture_decode_requests requires a positive max_iterations")
    root = Path(directory).expanduser()
    receipt = root / "control.json"
    injection = ProfileWindowInjection(
        enabled=True, framework="vllm", profiler="torch", endpoint=endpoint, profile_dir=str(profile_dir),
        execution_id=f"decode-{uuid.uuid4().hex}", source="streaming_client",
    )
    ready = threading.Event()
    lock = threading.Lock()
    start: Future[dict[str, Any]] | None = None
    with record_decode_requests(root, expected_requests=expected_requests, ready=ready) as record:
        controller = ProfileController(injection, timeout=timeout_s, receipt_path=receipt)
        if not controller.ready:
            raise ProfilerUsageError(f"Invalid serving profile window. Check {receipt}")
        with ThreadPoolExecutor(max_workers=1) as control:

            def on_chunk(response_id: str, token_count: int | None = None) -> None:
                nonlocal start
                record(response_id, token_count)
                if ready.is_set():
                    with lock:
                        if start is None:
                            start = control.submit(controller.start, **limits)

            try:
                yield on_chunk
            finally:
                if start is not None:
                    if start.cancel():
                        raise ProfilerError("Wave ended before the profile request could be sent")
                    opened = start.result()
                    if opened["status"] != "ok":
                        raise ProfilerError(f"start_profile {opened['status']}. Inspect {receipt} before retrying.")
                    stopped = controller.stop()
                    if stopped["status"] != "ok":
                        raise ProfilerError(f"stop_profile {stopped['status']}. Inspect {receipt} before retrying.")
    read_request_overlap(root)
