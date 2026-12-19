# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock CLI, build-purpose guard, and bounded buffer inspector tests for `--debug-trace`."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from mindie_agent.cli.kernel import parser as kernel_parser
from mindie_agent.cli.kernel_requests import resolve_build_request
from mindie_agent.contracts.kernel import (
    Acceptance,
    Access,
    Bucket,
    BuildArtifact,
    BuildMode,
    BuildPurpose,
    Capability,
    Capacity,
    FieldKind,
    GraphBinding,
    IOView,
    Memory,
    Parameter,
    ParameterABI,
    Port,
    RegionSpec,
    Role,
    Selector,
    StepBinding,
    VariantSpec,
    Verdict,
)
from mindie_agent.contracts.reconciliation import (
    ExpectedRegionSpec,
    RaggedRowGeometryWitness,
)
from mindie_agent.core.cli_validators import validate_kernel_build_args
from mindie_agent.kernel.api import eligibility
from mindie_agent.kernel.build import (
    BuildRequest,
    SharedLibRequest,
    debug_trace_build_request,
    debug_trace_shared_lib_request,
)
from mindie_agent.kernel.debug_trace import (
    DEBUG_TRACE_SCHEMA,
    DebugTraceRecord,
    audit_debug_trace_source,
    encode_debug_trace_binary,
    inspect_debug_trace_artifact,
    parse_debug_trace_binary,
    parse_debug_trace_text,
)


def _sample_abi() -> ParameterABI:
    return ParameterABI(
        fields=(Parameter("x", FieldKind.POINTER, 0, 8, 8),),
        size=8,
        alignment=8,
    )


@pytest.mark.tier0
def test_debug_trace_cli_request_resolution_and_conflict_matrix() -> None:
    """`mindie kernel build --debug-trace` resolves to DEBUG_TRACE + MINDIE_DEBUG_TRACE=1 and vetoes conflicts."""
    p = kernel_parser()

    ns = p.parse_args(
        [
            "build",
            "--source",
            "kernel.asc",
            "--entry",
            "vec_add",
            "--abi",
            "abi.json",
            "--output",
            "out_cache",
            "--sku",
            "Ascend950DT_9582",
            "--debug-trace",
        ]
    )
    validate_kernel_build_args(ns)
    req = resolve_build_request(ns)
    assert req.debug_trace is True
    assert req.purpose is BuildPurpose.DEBUG_TRACE
    assert "MINDIE_DEBUG_TRACE=1" in req.defines

    # Explicit MINDIE_DEBUG_TRACE=1 alongside --debug-trace does not duplicate the macro.
    ns_dup = p.parse_args(
        [
            "build",
            "--source",
            "kernel.asc",
            "--kind",
            "shared",
            "--output",
            "out_cache",
            "--sku",
            "Ascend950DT_9582",
            "--debug-trace",
            "--define",
            "MINDIE_DEBUG_TRACE=1",
        ]
    )
    validate_kernel_build_args(ns_dup)
    req_dup = resolve_build_request(ns_dup)
    assert req_dup.defines.count("MINDIE_DEBUG_TRACE=1") == 1
    assert req_dup.purpose is BuildPurpose.DEBUG_TRACE

    # Conflicting flag matrices MUST raise ValueError in BOTH pure validators!
    bad_argvs = [
        ["build", "--source", "k.asc", "--entry", "e", "--abi", "a.json", "--output", "o", "--debug-trace", "--purpose", "release"],
        ["build", "--source", "k.asc", "--entry", "e", "--abi", "a.json", "--output", "o", "--debug-trace", "--purpose", "pipe_drop"],
        ["build", "--source", "k.asc", "--entry", "e", "--abi", "a.json", "--output", "o", "--debug-trace", "--ablate", "mte2"],
        ["build", "--source", "k.asc", "--entry", "e", "--abi", "a.json", "--output", "o", "--debug-trace", "--ablate-all"],
        ["build", "--source", "k.asc", "--entry", "e", "--abi", "a.json", "--output", "o", "--debug-trace", "--mode", "sanitizer"],
        ["build", "--source", "k.asc", "--entry", "e", "--abi", "a.json", "--output", "o", "--debug-trace", "--define", "MINDIE_DEBUG_TRACE=0"],
        ["build", "--explain-log", "c.log", "--debug-trace"],
    ]
    for argv in bad_argvs:
        bad_ns = p.parse_args(argv)
        with pytest.raises(ValueError):
            validate_kernel_build_args(bad_ns)
        with pytest.raises(ValueError):
            resolve_build_request(bad_ns)

    # Cycle-timer macro conflict is also caught by resolve_build_request.
    bad_cyc = p.parse_args(
        [
            "build",
            "--source",
            "k.asc",
            "--entry",
            "e",
            "--abi",
            "a.json",
            "--output",
            "o",
            "--debug-trace",
            "--define",
            "MINDIE_CYCLE_TIMER_ENABLE=1",
        ]
    )
    with pytest.raises(ValueError, match="conflicting diagnostic build switches"):
        resolve_build_request(bad_cyc)


@pytest.mark.tier0
def test_debug_trace_build_requests_and_release_selector_veto(tmp_path: Path) -> None:
    """`BuildPurpose.DEBUG_TRACE` injects `-DMINDIE_DEBUG_TRACE=1` and is strictly blocked from serving selection."""
    src = tmp_path / "k.asc"
    src.write_text("extern \"C\" __global__ __aicore__ void k() {}\n", encoding="utf-8")

    elf_req = debug_trace_build_request(
        BuildRequest(
            source=src,
            entries=("k",),
            abi=_sample_abi(),
            mode=BuildMode.RELEASE,
            sdk="cann-9.3.0",
            sku="Ascend950DT_9582",
        )
    )
    assert elf_req.effective_purpose is BuildPurpose.DEBUG_TRACE
    assert "-DMINDIE_DEBUG_TRACE=1" in elf_req.compile_flags

    so_req = debug_trace_shared_lib_request(
        SharedLibRequest(
            source=src,
            sdk="cann-9.3.0",
            sku="Ascend950DT_9582",
        )
    )
    assert so_req.effective_purpose is BuildPurpose.DEBUG_TRACE
    assert "-DMINDIE_DEBUG_TRACE=1" in so_req.compile_flags

    # Release eligibility & serving selector MUST block BuildPurpose.DEBUG_TRACE artifacts!
    abi = _sample_abi()
    debug_artifact = BuildArtifact(
        build_key="a" * 64,
        artifact_sha256="b" * 64,
        entries=("k",),
        abi=abi,
        mode=BuildMode.RELEASE,
        purpose=BuildPurpose.DEBUG_TRACE,
        sku="Ascend950DT_9582",
        purpose_flags=("-DMINDIE_DEBUG_TRACE=1",),
    )
    assert debug_artifact.is_release_eligible is False

    region = RegionSpec(
        expected=ExpectedRegionSpec(region_id="r0", kind="attn", stage=0, layer=0, op_ids=("op0",)),
        role=Role.MAIN,
        phase="decode",
        ports=(
            Port("x", Access.READ, "tensor", "fp16", "ND"),
            Port("y", Access.WRITE, "tensor", "fp16", "ND"),
        ),
        precision="fp16",
        rounding_points=("out",),
        effects=(),
        launch_budget=1,
    )
    variant = VariantSpec(
        name="cand_v1",
        split=(("op0",),),
        entries=("k",),
        capability=Capability.SUPPORTED,
        abi=abi,
        transforms=(),
        buffers=(),
        sync=(),
    )
    geometry = RaggedRowGeometryWitness(
        live_request_ids=("req0",),
        live_batch=1,
        padded_batch=1,
        capture_key="decode_b1",
        row_owners=("req0",),
        offsets=(0, 1),
        contexts=(128,),
        valid_mask=(True,),
        live_widths=(1,),
        padding=0,
    )
    step = StepBinding(
        geometry=geometry,
        views=(
            IOView("x", 1, 1024, 0, (1, 32), (64, 2), 2, Access.READ, "fp16", "ND"),
            IOView("y", 1, 1024, 0, (1, 32), (64, 2), 2, Access.WRITE, "fp16", "ND"),
        ),
        state=(),
        acceptance=Acceptance.NONE,
        accepted=(),
        producer="prefill",
        ready_event="ev0",
    )
    graph = GraphBinding(
        artifact_sha256=debug_artifact.artifact_sha256,
        role=Role.MAIN,
        phase="decode",
        bucket=1,
        weight_layout="ND",
        concurrent_slot=0,
        address_generations=(("x", 1), ("y", 1)),
        graph_generation=1,
        selector=Selector((Bucket(1, 16, "cand_v1"),), "base_v0", "ND"),
    )
    capacities = tuple(Capacity(mem, 1 << 20, 0, 0, 0, 0, 32) for mem in Memory)
    elig = eligibility(
        region,
        variant,
        debug_artifact,
        step,
        graph,
        capacities,
        ("ND",),
        active_graph_generation=1,
        concurrent_slot=0,
    )
    assert elig.supported is False
    assert elig.implementation == "base_v0"
    assert "debug_trace" in elig.reason


@pytest.mark.tier0
def test_debug_trace_buffer_inspector_and_source_bounds_audit(tmp_path: Path) -> None:
    """Bounded MDBG binary/JSON/text inspector verifies emitted markers, overflow, and bounds independence."""
    f_bits = struct.unpack("<I", struct.pack("<f", 3.5))[0]
    recs = (
        DebugTraceRecord(tick=100, block_id=0, marker_id=1, kind="marker", core_type="AIV", value_bits=1),
        DebugTraceRecord(tick=220, block_id=0, marker_id=2, kind="scalar_f32", core_type="AIV", value_bits=f_bits),
    )
    raw_bin = encode_debug_trace_binary(recs, capacity=16, dropped_count=0, buffer_budget_bytes=4096)
    bin_path = tmp_path / "trace.mdbg"
    bin_path.write_bytes(raw_bin)

    rep_bin = inspect_debug_trace_artifact(bin_path, max_budget_bytes=4096, sample_limit=16)
    assert rep_bin.schema == DEBUG_TRACE_SCHEMA
    assert rep_bin.verdict is Verdict.PASS
    assert rep_bin.markers_emitted is True
    assert rep_bin.overflow_detected is False
    assert rep_bin.records_parsed == 2
    assert rep_bin.records[1].value_float == pytest.approx(3.5)

    # Overflow fails closed.
    raw_ovf = encode_debug_trace_binary(recs, capacity=16, dropped_count=3, buffer_budget_bytes=4096)
    rep_ovf = parse_debug_trace_binary(raw_ovf, max_budget_bytes=4096)
    assert rep_ovf.verdict is Verdict.FAIL
    assert rep_ovf.overflow_detected is True and rep_ovf.dropped_count == 3

    # Zero emitted markers fails closed.
    raw_empty = encode_debug_trace_binary((), capacity=16, dropped_count=0, buffer_budget_bytes=4096)
    rep_empty = parse_debug_trace_binary(raw_empty, max_budget_bytes=4096)
    assert rep_empty.verdict is Verdict.FAIL and rep_empty.status == "no_markers_emitted"

    # Oversized artifact exceeding budget fails closed.
    rep_oversize = inspect_debug_trace_artifact(bin_path, max_budget_bytes=32)
    assert rep_oversize.verdict is Verdict.FAIL and rep_oversize.status == "buffer_budget_exceeded"

    # JSON & structured [MDBG] text decoding + sample_limit truncation.
    json_path = tmp_path / "trace.json"
    json_path.write_text(
        json.dumps(
            {
                "capacity": 8,
                "total_written": 2,
                "dropped_count": 0,
                "records": [
                    {"tick": 10, "block_id": 0, "marker_id": 1, "kind": "marker", "core_type": "AIC", "value_bits": 7},
                    {"tick": 20, "block_id": 1, "marker_id": 2, "kind": "scalar_f32", "core_type": "AIV", "value_bits": f_bits},
                ],
            }
        ),
        encoding="utf-8",
    )
    rep_json = inspect_debug_trace_artifact(json_path, sample_limit=1)
    assert rep_json.verdict is Verdict.PASS
    assert rep_json.records_parsed == 1 and rep_json.truncated_by_sample_limit is True

    rep_txt = parse_debug_trace_text(
        "[MDBG_META] capacity=4 written=2 dropped=0\n"
        "[MDBG] tick=10 block=0 core=AIV marker=1 kind=marker val=0x1 label=enter\n"
        "[MDBG] tick=20 block=0 core=AIV marker=2 kind=scalar_f32 val=2.25 label=sum\n"
    )
    assert rep_txt.verdict is Verdict.PASS and rep_txt.records_parsed == 2
    assert rep_txt.records[1].value_float == pytest.approx(2.25)

    # Static source audit: production bounds check outside MINDIE_DEBUG_TRACE passes; inside fails.
    good_src = """\
if (idx >= total_len) { return; }
#ifdef MINDIE_DEBUG_TRACE
emit_debug_marker(buf, idx);
#endif
"""
    bad_src = """\
#ifdef MINDIE_DEBUG_TRACE
if (idx >= total_len) { return; }
#endif
assert(idx < total_len);
"""
    good_audit = audit_debug_trace_source(good_src)
    assert good_audit.passed is True and good_audit.uses_debug_trace_macro is True
    bad_audit = audit_debug_trace_source(bad_src)
    assert bad_audit.passed is False
    assert bad_audit.production_bounds_independent is False
    assert len(bad_audit.guarded_bounds_violations) == 1
    assert len(bad_audit.assert_bounds_violations) == 1


@pytest.mark.tier0
def test_r45_debug_trace_artifact_sha256_binding_and_vetoes(tmp_path: Path) -> None:
    """R45: inspect_debug_trace_artifact binds MDBG/JSON/text streams to exact measured artifact SHA-256."""
    import hashlib

    built_so = tmp_path / "cli_built_debug_trace.so"
    built_so.write_bytes(b"\x7fELF-fake-shared-debug-trace-payload")
    built_sha = hashlib.sha256(built_so.read_bytes()).hexdigest()
    other_so = tmp_path / "other_cli_built.so"
    other_so.write_bytes(b"\x7fELF-different-shared-payload")
    other_sha = hashlib.sha256(other_so.read_bytes()).hexdigest()
    wrong_sha = hashlib.sha256(b"other-unrelated-artifact").hexdigest()

    recs = (
        DebugTraceRecord(tick=100, block_id=0, marker_id=1, kind="marker", core_type="AIV", value_bits=64),
    )
    trace_ok = tmp_path / "bound_ok.mdbg"
    trace_ok.write_bytes(
        encode_debug_trace_binary(
            recs,
            capacity=8,
            dropped_count=0,
            buffer_budget_bytes=4096,
            artifact_sha256=built_sha,
        )
    )

    # 1. Exact CLI-built artifact SHA match (embedded in MDBG trailer + on-disk SHA) passes and verifies binding.
    rep_ok = inspect_debug_trace_artifact(
        trace_ok,
        max_budget_bytes=4096,
        artifact_path=built_so,
        expected_artifact_sha256=built_sha,
    )
    assert rep_ok.verdict is Verdict.PASS
    assert rep_ok.artifact_sha_verified is True
    assert rep_ok.artifact_sha256 == built_sha
    assert rep_ok.artifact_path == str(built_so)

    # 2. Cross-binary `.mdbg` swap (trace_from_A inspected with artifact_path=B and expected_sha=sha(B)) MUST FAIL!
    rep_swapped = inspect_debug_trace_artifact(
        trace_ok,
        max_budget_bytes=4096,
        artifact_path=other_so,
        expected_artifact_sha256=other_sha,
    )
    assert rep_swapped.verdict is Verdict.FAIL
    assert rep_swapped.status == "artifact_sha256_mismatch"
    assert rep_swapped.artifact_sha_verified is False

    # 3. Mismatched expected SHA fails closed!
    rep_mismatch = inspect_debug_trace_artifact(
        trace_ok,
        max_budget_bytes=4096,
        artifact_path=built_so,
        expected_artifact_sha256=wrong_sha,
    )
    assert rep_mismatch.verdict is Verdict.FAIL
    assert rep_mismatch.status == "artifact_sha256_mismatch"
    assert rep_mismatch.artifact_sha_verified is False

    # 4. Missing artifact on disk fails closed!
    rep_missing = inspect_debug_trace_artifact(
        trace_ok,
        max_budget_bytes=4096,
        artifact_path=tmp_path / "does_not_exist.so",
        expected_artifact_sha256=built_sha,
    )
    assert rep_missing.verdict is Verdict.FAIL
    assert rep_missing.status == "missing_bound_artifact"
    assert rep_missing.artifact_sha_verified is False

    # 5. Legacy v1 MDBG WITHOUT embedded SHA fails closed when expected_artifact_sha256 is asserted,
    #    while remaining v1-compatible when expected_artifact_sha256 is omitted!
    trace_v1_no_sha = tmp_path / "v1_no_sha.mdbg"
    trace_v1_no_sha.write_bytes(encode_debug_trace_binary(recs, capacity=8, dropped_count=0, buffer_budget_bytes=4096))
    rep_v1_asserted = inspect_debug_trace_artifact(
        trace_v1_no_sha,
        max_budget_bytes=4096,
        artifact_path=built_so,
        expected_artifact_sha256=built_sha,
    )
    assert rep_v1_asserted.verdict is Verdict.FAIL
    assert rep_v1_asserted.status == "missing_embedded_artifact_sha256"
    assert rep_v1_asserted.artifact_sha_verified is False

    rep_v1_compat = inspect_debug_trace_artifact(trace_v1_no_sha, max_budget_bytes=4096)
    assert rep_v1_compat.verdict is Verdict.PASS
    assert rep_v1_compat.artifact_sha256 is None

    # 6. Missing-marker and overflow still fail closed while preserving verified embedded artifact SHA binding.
    trace_empty = tmp_path / "bound_empty.mdbg"
    trace_empty.write_bytes(
        encode_debug_trace_binary(
            (),
            capacity=8,
            dropped_count=0,
            buffer_budget_bytes=4096,
            artifact_sha256=built_sha,
        )
    )
    rep_empty = inspect_debug_trace_artifact(
        trace_empty, artifact_path=built_so, expected_artifact_sha256=built_sha
    )
    assert rep_empty.verdict is Verdict.FAIL and rep_empty.status == "no_markers_emitted"
    assert rep_empty.artifact_sha_verified is True

    trace_ovf = tmp_path / "bound_ovf.mdbg"
    trace_ovf.write_bytes(
        encode_debug_trace_binary(
            recs,
            capacity=1,
            dropped_count=3,
            buffer_budget_bytes=4096,
            artifact_sha256=built_sha,
        )
    )
    rep_ovf = inspect_debug_trace_artifact(
        trace_ovf, artifact_path=built_so, expected_artifact_sha256=built_sha
    )
    assert rep_ovf.verdict is Verdict.FAIL and rep_ovf.status == "buffer_overflow"
    assert rep_ovf.dropped_count == 3 and rep_ovf.artifact_sha_verified is True

    # 6. JSON trace carrying contradictory embedded artifact_sha256 fails closed!
    json_conflict = tmp_path / "conflict.json"
    json_conflict.write_text(
        json.dumps(
            {
                "artifact_sha256": wrong_sha,
                "capacity": 4,
                "total_written": 1,
                "dropped_count": 0,
                "records": [
                    {"tick": 1, "block_id": 0, "marker_id": 1, "kind": "marker", "core_type": "AIV", "value_bits": 1}
                ],
            }
        ),
        encoding="utf-8",
    )
    rep_conflict = inspect_debug_trace_artifact(
        json_conflict, artifact_path=built_so, expected_artifact_sha256=built_sha
    )
    assert rep_conflict.verdict is Verdict.FAIL
    assert rep_conflict.status == "artifact_sha256_mismatch"
    assert rep_conflict.artifact_sha_verified is False


@pytest.mark.tier0
def test_r30_fault_isolation_prerequisite_and_exact_die_health_checks(tmp_path: Path) -> None:
    """R30: verify fault-isolation gate rejects ordinary MINDIE_LIVE_NPU=1 and npu-smi checks exact leased die."""
    from tests.kernel.test_s08a_hw_tools_live_npu import (
        _assert_leased_dies_healthy_and_idle,
        _validate_fault_isolation_env_and_lease,
    )

    lease_file = tmp_path / "fault_lease.json"
    lease_file.write_text(
        json.dumps(
            {
                "schema_version": "mindie-lease-receipt/1",
                "lease_id": "lease-fault-iso-01",
                "host": "a5-dev",
                "mode": "exclusive",
                "fault_isolated": True,
                "state": "active",
                "resources_released": False,
                "allowed_phy_ids": [1],
                "ascend_rt_visible_devices": "1",
                "fence_token": 11,
                "coordination_epoch": 2,
                "expires_at": "2099-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    # 1. Ordinary MINDIE_LIVE_NPU=1 without MINDIE_LIVE_NPU_FAULT_ISOLATED=1 MUST be rejected!
    with pytest.raises(PermissionError, match="MINDIE_LIVE_NPU_FAULT_ISOLATED=1"):
        _validate_fault_isolation_env_and_lease(
            {"MINDIE_LIVE_NPU": "1", "MINDIE_FAULT_ISOLATION_LEASE_FILE": str(lease_file)}
        )

    # 2. MINDIE_LIVE_NPU_FAULT_ISOLATED=1 without lease receipt MUST be rejected!
    with pytest.raises(PermissionError, match="lease receipt"):
        _validate_fault_isolation_env_and_lease(
            {"MINDIE_LIVE_NPU": "1", "MINDIE_LIVE_NPU_FAULT_ISOLATED": "1"}
        )

    # 3. Shared (non-exclusive), missing fault_isolated, or ordinary MINDIE_ACTIVE_LEASE_JSON MUST be rejected!
    shared_lease = tmp_path / "shared_lease.json"
    shared_lease.write_text(
        json.dumps(
            {
                "schema_version": "mindie-lease-receipt/1",
                "lease_id": "lease-shared",
                "fault_isolated": True,
                "mode": "shared",
                "allowed_phy_ids": [1],
                "ascend_rt_visible_devices": "1",
                "fence_token": 12,
                "coordination_epoch": 2,
                "expires_at": "2099-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PermissionError, match="exclusive"):
        _validate_fault_isolation_env_and_lease(
            {
                "MINDIE_LIVE_NPU": "1",
                "MINDIE_LIVE_NPU_FAULT_ISOLATED": "1",
                "MINDIE_FAULT_ISOLATION_LEASE_FILE": str(shared_lease),
            }
        )

    ordinary_receipt_json = json.dumps(
        {
            "schema_version": "mindie-lease-receipt/1",
            "lease_id": "lease-ordinary-no-isolation",
            "allowed_phy_ids": [1],
            "ascend_rt_visible_devices": "1",
            "fence_token": 13,
            "coordination_epoch": 2,
            "expires_at": "2099-01-01T00:00:00Z",
        }
    )
    with pytest.raises(PermissionError, match="fault_isolated=true"):
        _validate_fault_isolation_env_and_lease(
            {
                "MINDIE_LIVE_NPU": "1",
                "MINDIE_LIVE_NPU_FAULT_ISOLATED": "1",
                "MINDIE_ACTIVE_LEASE_JSON": ordinary_receipt_json,
            }
        )

    # 4. Valid fault-isolation env + verified lease receipt passes and returns leased die [1]!
    ov = _validate_fault_isolation_env_and_lease(
        {
            "MINDIE_LIVE_NPU": "1",
            "MINDIE_LIVE_NPU_FAULT_ISOLATED": "1",
            "MINDIE_FAULT_ISOLATION_LEASE_FILE": str(lease_file),
            "ASCEND_RT_VISIBLE_DEVICES": "1",
        }
    )
    assert ov["lease_id"] == "lease-fault-iso-01"
    assert ov["allowed_phy_ids"] == [1]

    # 5. Exact per-die npu-smi health check: die 0 has Alarm + process, die 1 is Health=OK + idle!
    smi_table = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.0.0                   Version: 25.0.0                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     Ascend950DT_9582    | Alarm         | 95.0        55                0    / 0             |
| 0     0                   | 0000:01:00.0  | 0           0    / 0          1200 / 65536         |
+===========================+===============+====================================================+
| 1     Ascend950DT_9582    | OK            | 72.0        42                0    / 0             |
| 0     1                   | 0000:02:00.0  | 0           0    / 0          0    / 65536         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| 0       0                 | 12345         | python3                  | 1200                    |
+===========================+===============+====================================================+
"""
    # Leased die 1 is OK with 0 processes -> PASSES!
    info = _assert_leased_dies_healthy_and_idle(smi_table, (1,))
    assert len(info.devices) == 2

    # Leased die 0 has Health=Alarm -> REJECTED!
    with pytest.raises(AssertionError, match="NOT healthy"):
        _assert_leased_dies_healthy_and_idle(smi_table, (0,))

    # Leased die 1 with a stale process -> REJECTED!
    smi_stale_on_1 = smi_table.replace("| 0       0                 | 12345", "| 1       0                 | 54321")
    with pytest.raises(AssertionError, match="stale/running processes"):
        _assert_leased_dies_healthy_and_idle(smi_stale_on_1, (1,))

    # Missing leased die 7 -> REJECTED!
    with pytest.raises(AssertionError, match="leased phy_id=7"):
        _assert_leased_dies_healthy_and_idle(smi_table, (7,))
