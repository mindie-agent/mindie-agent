# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime parity for the Wave 5D2-C4 core typing changes."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import struct
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, get_type_hints

import mindie_agent.core as core
import pytest
from mindie_agent.core import ascend_env, locks, observability, outcome, result, safetensors_header
from mindie_agent.core import io as core_io
from mindie_agent.core.platform import PlatformKind


def test_core_package_resolves_lazy_ascend_env() -> None:
    assert core.__getattr__("ascend_env") is ascend_env
    with pytest.raises(AttributeError, match=r"mindie_agent\.core.*missing_core_export"):
        core.__getattr__("missing_core_export")


def test_ascend_toolkit_candidate_order(tmp_path: Path) -> None:
    base = tmp_path / "Ascend"
    root = base / "cann-9"
    arch_dir = root / "x86_64-linux"
    arch_dir.mkdir(parents=True)
    env = {"MINDIE_CANN_ROOT": str(root), "ASCEND_HOME_PATH": str(root)}

    assert ascend_env.candidate_cann_roots(environ=env, ascend_base=base) == (
        root, base / "cann", base / "ascend-toolkit" / "latest",
    )
    assert ascend_env.discover_cann_root(environ=env, ascend_base=base) == root
    assert ascend_env.discover_cann_root(base / "missing", environ=env, ascend_base=base) is None
    assert ascend_env.preferred_cann_arch_dirs("AMD64") == ("x86_64-linux", "aarch64-linux")
    assert ascend_env.discover_cann_arch_dir(root, host_machine="aarch64") == arch_dir


def test_generation_lease_contention_and_close_preserve_equality(tmp_path: Path) -> None:
    with locks.acquire_generation_lease(tmp_path) as lease:
        same_descriptor = locks.GenerationLease(lease.slot_dir, lease.inuse_path, lease.fd)
        original_hash = hash(lease)
        assert lease == same_descriptor
        assert locks.is_generation_in_use(tmp_path)
        assert locks.try_acquire_generation_retirement_lease(tmp_path) is None

    lease.close()
    assert lease == same_descriptor
    assert hash(lease) == hash(same_descriptor) == original_hash
    with pytest.raises(OSError) as closed:
        os.fstat(lease.fd)
    assert closed.value.errno == errno.EBADF
    assert lease.inuse_path.is_file()
    assert locks.is_generation_in_use(tmp_path) is False


def test_trace_keeps_opaque_telemetry_and_classifies_dynamic_error() -> None:
    class TransportError(RuntimeError):
        effect_state = outcome.EffectState.UNKNOWN
        error_code = "TRANSPORT_DOWN"

    snapshots: list[observability.OpTraceSnapshot] = []
    telemetry = object()
    op_id = observability.generate_op_id()
    degradation = result.DegradedReason("STALE", "transport", "cached", "offline")

    previous_sink = observability._TRACE_SINK
    observability.register_trace_sink(snapshots.append)
    try:
        with pytest.raises(TransportError, match="offline"), observability.trace_operation(
            "publish", op_id=op_id,
        ):
            observability.attach_domain_telemetry("transport", telemetry)
            observability.record_degraded(degradation)
            observability.record_phase_ms("send", 100)
            raise TransportError("offline")
    finally:
        observability.register_trace_sink(previous_sink)

    (snapshot,) = snapshots
    assert snapshot.op_id == op_id
    assert snapshot.outcome is outcome.OutcomeState.UNKNOWN
    assert snapshot.effect_state is outcome.EffectState.UNKNOWN
    assert snapshot.error_code == "TRANSPORT_DOWN"
    assert snapshot.bottleneck_phase == "send"
    assert snapshot.degraded_reasons == (("STALE", "cached:offline"),)
    assert dict(snapshot.domain_telemetry)["transport"] is telemetry
    assert get_type_hints(observability.OpTraceSnapshot)["domain_telemetry"] == tuple[tuple[str, object], ...]


def test_safetensors_header_preserves_metadata_and_offsets(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    header = b'{"__metadata__":{"format":"pt","parts":2},"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)
    info = safetensors_header.read_safetensors_header(path)
    assert info.header_bytes == len(header)
    assert info.metadata == (("format", "pt"), ("parts", "2"))
    assert info.tensors == (safetensors_header.TensorMeta("weight", "F32", (1,), (0, 4)),)
    assert info.total_tensor_bytes == 4


@pytest.mark.parametrize(
    ("shape", "offsets", "message"),
    [
        ([True], [0, 4], r"Expected integer for weight\.shape, got bool"),
        ([1], [0], "data_offsets must be a 2-element list"),
        ([1], [0, 5], "out of bounds"),
    ],
)
def test_safetensors_header_rejects_invalid_tensor_fields(
    tmp_path: Path, shape: list[int], offsets: list[int], message: str,
) -> None:
    path = tmp_path / "invalid.safetensors"
    header = json.dumps({"weight": {"dtype": "F32", "shape": shape, "data_offsets": offsets}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)
    with pytest.raises(ValueError, match=message):
        safetensors_header.read_safetensors_header(path)


def test_atomic_text_io_and_staged_publish(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "result.txt"
    data = "Ascend 昇腾\n"
    core_io.atomic_write_bytes(path, data.encode("utf-8-sig"))
    assert core_io.read_text_utf8_sig(path) == data
    core_io.atomic_write_text(path, data)
    payload = data.encode("utf-8")
    assert path.read_bytes() == payload

    def writer(output: BinaryIO) -> None:
        assert Path(output.name).parent == path.parent
        output.write(payload)

    expected = hashlib.sha256(payload).hexdigest(), len(payload)
    assert core_io.staged_atomic_publish(path, writer, expected_size=len(payload)) == expected
    assert core_io.staged_atomic_publish(path, BytesIO(payload), expected_sha256=expected[0]) == expected
    with pytest.raises(ValueError, match="Staged SHA-256 mismatch"):
        core_io.staged_atomic_publish(path, BytesIO(b"wrong"), expected_sha256=expected[0])
    assert path.read_bytes() == payload
    assert list(path.parent.iterdir()) == [path]


def test_causal_chain_and_deadline_keep_existing_semantics() -> None:
    cause = ValueError("cause")
    member = RuntimeError("member")
    group = ExceptionGroup("group", [member, cause])
    group.__cause__ = cause
    member.__context__ = group
    assert list(outcome.iter_causal_chain(group)) == [group, cause, member]
    assert str(outcome.OutcomeState.UNKNOWN) == "unknown"
    assert outcome.normalize_exit_code(99) == int(outcome.ExitCode.RUNTIME_ERROR)

    deadline = outcome.Deadline.from_monotonic(12.0)
    assert deadline.remaining_s(now=11.0) == 1.0
    assert deadline.cleanup_grace_s == 0.0
    assert outcome.Deadline.from_monotonic(deadline) is deadline


def test_result_preserves_repair_hints_and_receipt_outcome() -> None:
    class RepairableInputError(outcome.PreconditionError):
        input_repair: Iterable[result.InputRepairHint]

    hint = result.InputRepairHint("path", "missing", "existing file", "choose a file")
    error = RepairableInputError("MISSING", "Missing input", "Choose a file")
    error.input_repair = iter([hint])
    failure = result.build_error_result(error, op_id="op_fail")
    assert failure.input_repair == (hint,)
    assert failure.exit_code is outcome.ExitCode.PRECONDITION_DENIED
    assert failure.effect_state is outcome.EffectState.NOT_APPLIED
    assert failure.submission is outcome.SubmissionState.NOT_SENT
    assert result.attach_receipt_warning(failure, "receipt delayed") is failure

    success = result.ToolResult(outcome.OutcomeState.SUCCEEDED, "op_ok", payload="published")
    reason = result.DegradedReason("RECEIPT", "publish", "queued", "receipt delayed")
    updated = result.attach_receipt_warning(result.attach_degraded_reason(success, reason), "receipt delayed")
    assert (updated.outcome, updated.exit_code) == (outcome.OutcomeState.SUCCEEDED, outcome.ExitCode.OK)
    assert updated.receipt_unconfirmed and updated.degraded and not updated.is_error
    assert updated.degraded_reasons == (reason,)
    assert updated.payload == "published"


def test_startup_error_preserves_single_line_json() -> None:
    error = result.StartupErrorEnvelope(
        "RUNTIME_MISSING", "运行时\n缺失", "Install runtime", None, PlatformKind.LINUX,
    )
    assert error.to_json_line() == (
        '{"schema":"mindie-startup-error/1","error_code":"RUNTIME_MISSING","message":"运行时\\n缺失",'
        '"remediation":"Install runtime","active_generation":null,"platform":"linux","reportable":false}'
    )
