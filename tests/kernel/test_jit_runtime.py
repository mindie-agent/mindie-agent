# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock real-artifact veto tests for Slice 05 JIT runtime, physical symbols, and 10s/15s harness."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.factor_contrast import (
    SpecializedSourceEntry,
    SpecializedSourceSet,
)
from mindie_agent.contracts.jit import (
    JIT_CODEC,
    ActiveSelectionKey,
    GraphPinStatus,
    JitCandidateSpec,
    JitGenerationState,
    JitLatencyBreakdown,
    JitSampleKind,
    JitSessionPlan,
    JitSessionReport,
    JitSwapResult,
    LauncherCapabilityProbe,
    MultiRankCommitProposal,
    PairedAbBaMeasurement,
    PhysicalSymbolMapping,
    ShadowValidationCaseResult,
    ShadowValidationReport,
    derive_physical_symbol,
    derive_variant_digest,
    parse_physical_symbol,
)
from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    BuildArtifact,
    BuildManifest,
    BuildMode,
    BuildPurpose,
    CapturedTask,
    DevicePlan,
    Dispatch,
    DispatchLog,
    ExpectedInvocation,
    FieldKind,
    InvocationKey,
    Memory,
    Parameter,
    ParameterABI,
    Role,
    TraceSource,
    Worker,
)
from mindie_agent.core.artifacts import RunArtifactRef, VerifiedRunArtifact
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.kernel.attribution import (
    ActiveLoadBuffer,
    reverse_attribute_tasks,
    validate_physical_symbol_elf,
    verify_jit_run,
    verify_run,
)
from mindie_agent.kernel.build import (
    BUILD_RESOURCES_FILENAME,
    BuildResult,
    parse_compiler_resource_usage,
    publish,
    read_artifact,
    read_verified_build_resources,
    validate_device_elf,
    validate_entries,
    write_build_resources,
)
from mindie_agent.kernel.jit_session import (
    CompiledCandidateArtifact,
    build_jit_specialized_source_set,
    dry_run_jit_session_plan,
    resolve_candidate_build_request,
    run_jit_session,
    summarize_jit_latencies,
)
from mindie_agent.kernel.target_kit.jit_runtime import (
    CapturedGraphHandle,
    ControlledElfBackend,
    DirectElfNativeBackend,
    JitRuntime,
    LoadedNativeHandle,
    MultiRankSwapCoordinator,
    ServingWorkerJitAdapter,
    ShadowValidationCase,
    StepExecutionLease,
    StreamCompletionEvent,
    build_native_shadow_abi_values,
    compute_jit_build_key,
    get_worker_jit_runtime,
    parse_native_shadow_abi,
    parse_stride_pattern,
    register_worker_jit_runtime,
    resolve_serving_worker_runtime,
    select_profiler_op_summary_csv,
    serving_worker_jit_runtime,
    unregister_worker_jit_runtime,
)
from mindie_agent.kernel.tile_solve import load_tile_problem, solve_tile_problem

from .records import ABI, SOURCE, digest, elf

_CASES: tuple[ShadowValidationCase, ...] = (
    ShadowValidationCase(
        case_id="alt_contig",
        inputs=(1.0, 2.0, 3.0, 4.0),
        expected_outputs=(3.0, 5.0, 7.0, 9.0),
        stride_pattern="contiguous",
    ),
    ShadowValidationCase(
        case_id="alt_strided",
        inputs=(5.0, -1.0, 2.5, 0.5),
        expected_outputs=(11.0, -1.0, 6.0, 2.0),
        stride_pattern="strided_2x",
    ),
)

_PLAN_HBM_COSTS: dict[str, int] = {
    "baseline_hbm_used_bytes": 64 * 1024,
    "graph_pool_bytes_per_gen": 64 * 1024,
    "shadow_state_bytes": 32 * 1024,
    "capture_temp_bytes": 32 * 1024,
}
_PREP_HBM_COSTS: dict[str, int] = {
    "current_used_hbm_bytes": 64 * 1024,
    "graph_pool_bytes": 64 * 1024,
    "shadow_state_bytes": 32 * 1024,
    "capture_temp_bytes": 32 * 1024,
}


class _DeterministicRealElfCompiler:
    """Real ELF64 generator + canonical `build.py:build_key` compiler for deterministic offline tests."""

    def __init__(self, tmp_path: Path, tag_by_candidate: Mapping[str, int]) -> None:
        self._root = tmp_path
        self._tags = dict(tag_by_candidate)
        self._compiled_keys: dict[str, bytes] = {}
        self.compile_calls: list[str] = []

    def compile_candidate(
        self,
        candidate: JitCandidateSpec,
        *,
        sdk: str,
        cache_root: Path,
        timeout_s: float,
    ) -> CompiledCandidateArtifact:
        del timeout_s
        mapping = candidate.symbol_mapping
        src = Path(candidate.source_path)
        hdr = src.parent / "tile_params.hpp"
        abi_path = Path(candidate.abi_path)
        abi = KERNEL_CODEC.loads(abi_path.read_bytes(), expect=ParameterABI)
        assert isinstance(abi, ParameterABI)

        mode = BuildMode.SANITIZER if candidate.purpose == "sanitizer" else BuildMode.RELEASE
        key = compute_jit_build_key(
            source=src,
            preprocessed=(src.read_bytes() + hdr.read_bytes() + mapping.physical_entry.encode("utf-8")),
            dependencies=(src, hdr),
            compiler_id="bisheng-15.0.5-test",
            linker_id="lld-15.0.5-test",
            sdk=sdk,
            abi=abi,
            mode=mode,
            compile_flags=("--npu-arch=dav-3510", "-O2", *candidate.flags),
            physical_entry=mapping.physical_entry,
            sku=candidate.sku,
            template_version="1",
            constexpr_digest=candidate.constexpr_digest,
            purpose=candidate.purpose,
            backend=candidate.backend.value,
            lowering_version="direct_elf/1",
        )
        cache_elf = cache_root / key / "kernel.elf"
        if key in self._compiled_keys and cache_elf.is_file():
            cached_bytes = cache_elf.read_bytes()
            return CompiledCandidateArtifact(
                build_key=key,
                artifact_sha256=hashlib.sha256(cached_bytes).hexdigest(),
                elf_bytes=cached_bytes,
                abi=abi,
                cache_hit=True,
                dep_check_ms=0.5,
                compile_link_ms=0.0,
                dependency_paths=(src, hdr),
            )

        self.compile_calls.append(candidate.candidate_id)
        tag = self._tags[candidate.candidate_id]
        raw_elf = elf(tag, metadata=mapping.metadata_section_names)
        self._compiled_keys[key] = raw_elf
        return CompiledCandidateArtifact(
            build_key=key,
            artifact_sha256=hashlib.sha256(raw_elf).hexdigest(),
            elf_bytes=raw_elf,
            abi=abi,
            cache_hit=False,
            dep_check_ms=1.2,
            compile_link_ms=12.5,
            dependency_paths=(src, hdr),
        )


def _write_source_and_abi(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "kernel.asc"
    hdr = tmp_path / "tile_params.hpp"
    abi_file = tmp_path / "abi.json"
    src.write_text('#include "tile_params.hpp"\n// clean-room asc stub\n', encoding="utf-8", newline="\n")
    hdr.write_text("constexpr int kTile = 64;\n", encoding="utf-8", newline="\n")
    abi_file.write_bytes(KERNEL_CODEC.dumps(ABI))
    return src, abi_file


def _make_candidate(
    cid: str,
    src: Path,
    abi_file: Path,
    *,
    bm: int,
    bn: int,
    bk: int,
    is_mix: bool = True,
    purpose: str = "release",
    estimated_hbm_bytes: int = 1024 * 1024,
    expect_validation_failure: bool = False,
) -> JitCandidateSpec:
    return JitCandidateSpec(
        candidate_id=cid,
        logical_entry="mix_epilogue",
        template_id="gemm_epilogue_v1",
        specialization_params=(("BK", str(bk)), ("BM", str(bm)), ("BN", str(bn))),
        source_path=str(src),
        abi_path=str(abi_file),
        sku="Ascend950DT_9582",
        purpose=purpose,  # type: ignore[arg-type]
        is_mix=is_mix,
        block_dim=4,
        estimated_hbm_bytes=estimated_hbm_bytes,
        workspace_bytes=4096,
        expect_validation_failure=expect_validation_failure,
    )


def _good_kernel(inputs: Sequence[float], out: list[float], _ro: list[float], _stride: str) -> int:
    for i, val in enumerate(inputs):
        out[i] = float(val) * 2.0 + 1.0
    return 0


@pytest.mark.tier0
def test_physical_symbol_derivation_deterministic_and_mix_safe() -> None:
    """Unique `<entry>_v_<digest>` derives from pre-compile params, preserves MIX pairs, and passes validate_entries."""
    d1 = derive_variant_digest("gemm_v1", {"BM": 128, "BN": 64, "BK": 64})
    d2 = derive_variant_digest("gemm_v1", (("BK", "64"), ("BM", "128"), ("BN", "64")))
    d3 = derive_variant_digest("gemm_v1", {"BM": 128, "BN": 128, "BK": 64})
    assert d1 == d2
    assert d1 != d3

    map_a = derive_physical_symbol("mix_epilogue", "gemm_v1", {"BM": 128, "BN": 64}, is_mix=True)
    map_b = derive_physical_symbol("mix_epilogue", "gemm_v1", {"BM": 128, "BN": 128}, is_mix=True)
    assert map_a.physical_entry == f"mix_epilogue_v_{map_a.variant_digest}"
    assert map_a.physical_entry != map_b.physical_entry
    assert map_a.mix_aic_entry == f"{map_a.physical_entry}_mix_aic"
    assert map_a.mix_aiv_entry == f"{map_a.physical_entry}_mix_aiv"
    assert parse_physical_symbol(map_a.physical_entry) == ("mix_epilogue", map_a.variant_digest)

    # Real ELF64 validation through build.py:validate_device_elf & validate_entries
    elf_a = elf(11, metadata=map_a.metadata_section_names)
    info = validate_device_elf(elf_a, (map_a.physical_entry,), ABI)
    assert validate_entries(info.metadata, (map_a.physical_entry,)) == (map_a.physical_entry,)
    validate_physical_symbol_elf(elf_a, map_a, ABI)

    # MIX suffix on logical entry rejected; mismatched is_mix rejected
    with pytest.raises(ValueError, match="MIX suffixes"):
        derive_physical_symbol("bad_mix_aic", "gemm_v1", {"BM": 64})
    non_mix_map = PhysicalSymbolMapping(
        logical_entry=map_a.logical_entry,
        physical_entry=map_a.physical_entry,
        variant_digest=map_a.variant_digest,
        template_id=map_a.template_id,
        specialization_params=map_a.specialization_params,
        is_mix=False,
    )
    with pytest.raises(ValueError, match="MIX pairing mismatch"):
        validate_physical_symbol_elf(elf_a, non_mix_map, ABI)

    # Codec round-trip of PhysicalSymbolMapping
    encoded = JIT_CODEC.dumps(map_a)
    assert JIT_CODEC.loads(encoded, expect=PhysicalSymbolMapping) == map_a


@pytest.mark.tier0
def test_coexisting_generations_without_check_loads_collision_and_reverse_attribution() -> None:
    """Veto #1: A1 & B2 coexist with overlapping intervals without _check_loads collision; reverse attribution exact."""
    worker = Worker("jit-aba", "replica-a", "worker-1", 0, "ctx-0", 0)
    map_a = derive_physical_symbol("probe", "gemm_v1", {"BM": 64}, is_mix=True)
    map_b = derive_physical_symbol("probe", "gemm_v1", {"BM": 128}, is_mix=True)
    elf_a = elf(11, metadata=map_a.metadata_section_names)
    elf_b = elf(18, metadata=map_b.metadata_section_names)
    art_a = BuildArtifact(digest(b"bk-a"), digest(elf_a), (map_a.physical_entry,), ABI, BuildMode.RELEASE, purpose=BuildPurpose.RELEASE)
    art_b = BuildArtifact(digest(b"bk-b"), digest(elf_b), (map_b.physical_entry,), ABI, BuildMode.RELEASE, purpose=BuildPurpose.RELEASE)

    buf = ActiveLoadBuffer()
    # A1 loads at 10_000; B2 loads at 20_000 WHILE A1 is still resident!
    buf.record_load(
        worker,
        logical_entry=map_a.logical_entry,
        physical_entry=map_a.physical_entry,
        device_sha256=art_a.artifact_sha256,
        abi_sha256=ABI.digest,
        module_generation=1,
        function_generation=1,
        load_rc=0,
        lookup_rc=0,
        loaded_ns=10_000,
    )
    buf.record_load(
        worker,
        logical_entry=map_b.logical_entry,
        physical_entry=map_b.physical_entry,
        device_sha256=art_b.artifact_sha256,
        abi_sha256=ABI.digest,
        module_generation=2,
        function_generation=2,
        load_rc=0,
        lookup_rc=0,
        loaded_ns=20_000,
    )
    assert len(buf.open_loads()) == 2

    # Same-physical-symbol overlap is STILL strictly forbidden!
    with pytest.raises(ValueError, match="overlapping active loads"):
        buf.record_load(
            worker,
            logical_entry=map_a.logical_entry,
            physical_entry=map_a.physical_entry,
            device_sha256=art_a.artifact_sha256,
            abi_sha256=ABI.digest,
            module_generation=99,
            function_generation=99,
            load_rc=0,
            lookup_rc=0,
            loaded_ns=25_000,
        )

    # Cannot finalize LoadLog while active loads remain unclosed; windowed snapshot works cleanly!
    with pytest.raises(ValueError, match="remain unclosed"):
        buf.finalize_load_log()
    snap = buf.snapshot_window(25_000)
    assert len(snap.open_loads) == 2 and len(snap.closed_loads) == 0

    # A1 drains & physically unloads at 35_000 (AFTER B2 loaded at 20_000 -> genuine overlap!).
    load_a1 = buf.record_unload(worker, 1, 35_000)
    assert load_a1.loaded_ns == 10_000 and load_a1.unloaded_ns == 35_000

    # A3 reloads at 40_000 WHILE B2 is still resident until 55_000 (another coexistence overlap!).
    buf.record_load(
        worker,
        logical_entry=map_a.logical_entry,
        physical_entry=map_a.physical_entry,
        device_sha256=art_a.artifact_sha256,
        abi_sha256=ABI.digest,
        module_generation=3,
        function_generation=3,
        load_rc=0,
        lookup_rc=0,
        loaded_ns=40_000,
    )
    buf.record_unload(worker, 2, 55_000)
    buf.record_unload(worker, 3, 70_000)
    load_log = buf.finalize_load_log()
    assert len(load_log.loads) == 3

    # Build full DevicePlan, DispatchLog, and raw op_summary.csv with interleaved A1, B2, A3 tasks.
    k1 = InvocationKey(worker, Role.MAIN, "decode", 96, 1, 0, "probe", 1, 0)
    k2 = InvocationKey(worker, Role.MAIN, "decode", 96, 2, 0, "probe", 2, 0)
    k3 = InvocationKey(worker, Role.MAIN, "decode", 96, 3, 0, "probe", 1, 0)  # A1 finishes AFTER B2 starts!
    k4 = InvocationKey(worker, Role.MAIN, "decode", 96, 4, 0, "probe", 3, 0)
    expected = (
        ExpectedInvocation(k1, art_a.build_key, map_a.physical_entry),
        ExpectedInvocation(k2, art_b.build_key, map_b.physical_entry),
        ExpectedInvocation(k3, art_a.build_key, map_a.physical_entry),
        ExpectedInvocation(k4, art_a.build_key, map_a.physical_entry),
    )
    captures = (
        CapturedTask(worker, 1, 21, 0, 1, 1, 3, 7),
        CapturedTask(worker, 2, 22, 0, 2, 2, 3, 7),
        CapturedTask(worker, 3, 23, 0, 3, 3, 3, 7),
    )
    windows = (
        Dispatch(k1, 1, 1, 3, 7, 12_000, 14_000),
        Dispatch(k2, 2, 2, 3, 7, 22_000, 24_000),
        Dispatch(k3, 1, 1, 3, 7, 28_000, 30_000),
        Dispatch(k4, 3, 3, 3, 7, 45_000, 47_000),
    )
    csv_bytes = (
        "Device_id,Task ID,Stream ID,Op Name,Task Type,Task Start Time(us),Task Duration(us),Model ID\n"
        f"0,7,3,{map_a.physical_entry},MIX_AIC,12.023,1.125,21\n"
        f"0,7,3,{map_b.physical_entry},MIX_AIC,22.023,1.125,22\n"
        f"0,7,3,{map_a.physical_entry},MIX_AIC,28.023,1.125,21\n"
        f"0,7,3,{map_a.physical_entry},MIX_AIC,45.023,1.125,23\n"
    ).encode()

    def _ref(kind: str, rel: str, raw: bytes) -> VerifiedRunArtifact:
        return VerifiedRunArtifact(
            RunArtifactRef(
                kind=kind,
                schema=f"mindie-{kind}/1",
                path=rel,
                sha256=digest(raw),
                created_at="2026-12-19T00:00:00Z",
                run_id="jit-aba",
            ),
            raw,
        )

    spec_set = SpecializedSourceSet.from_entries(
        base_repo_source_sha256=SOURCE,
        generator_id="test-coexisting",
        template_version="1",
        compile_inputs_sha256=digest(b"probe-compile-inputs"),
        entries=(
            SpecializedSourceEntry(
                logical_path="probe.asc",
                role="primary_source",
                content_sha256=digest(b"probe-asc-src"),
                size_bytes=64,
            ),
        ),
    )
    eff_source = spec_set.effective_source_digest
    refs = (
        _ref("device_plan", "plan.json", KERNEL_CODEC.dumps(DevicePlan(eff_source, expected, specialized_source_set=spec_set))),
        _ref("device_build_manifest", "build.json", KERNEL_CODEC.dumps(BuildManifest(eff_source, (art_a, art_b), specialized_source_set=spec_set))),
        _ref("device_loads", "loads.json", KERNEL_CODEC.dumps(load_log)),
        _ref("device_dispatch", "dispatch.json", KERNEL_CODEC.dumps(DispatchLog(captures, windows, (TraceSource(worker, digest(csv_bytes)),)))),
        _ref("device_trace", "op_summary.csv", csv_bytes),
        _ref("device_elf", "a.elf", elf_a),
        _ref("device_elf", "b.elf", elf_b),
    )
    verification, attributions = verify_jit_run(refs, "jit-aba", eff_source, symbol_mappings=(map_a, map_b))
    assert verification.verified
    assert verification.problems == ()
    assert len(attributions) == 4
    assert [a.device_sha256 for a in attributions] == [
        art_a.artifact_sha256,
        art_b.artifact_sha256,
        art_a.artifact_sha256,
        art_a.artifact_sha256,
    ]
    assert [a.module_generation for a in attributions] == [1, 2, 1, 3]
    assert [a.logical_entry for a in attributions] == ["probe", "probe", "probe", "probe"]
    assert [a.variant_digest for a in attributions] == [
        map_a.variant_digest,
        map_b.variant_digest,
        map_a.variant_digest,
        map_a.variant_digest,
    ]
    assert reverse_attribute_tasks(verify_run(refs, "jit-aba", eff_source)) == attributions


@pytest.mark.tier0
def test_jit_runtime_aba_full_lifecycle_async_drain_and_stale_rejection(tmp_path: Path) -> None:
    """4-tier cache, CAS epoch, async drain blocking retire while in-flight, committed-step guard, and overlay hook."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)
    map_a, map_b = cand_a.symbol_mapping, cand_b.symbol_mapping
    elf_a = elf(11, metadata=map_a.metadata_section_names)
    elf_b = elf(18, metadata=map_b.metadata_section_names)
    compiler = _DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18})
    comp_a = compiler.compile_candidate(cand_a, sdk="cann-9.3.0", cache_root=tmp_path / "cache", timeout_s=10.0)
    comp_b = compiler.compile_candidate(cand_b, sdk="cann-9.3.0", cache_root=tmp_path / "cache", timeout_s=10.0)

    # Editing an included header invalidates Tier-1 build_key (using kernel/build.py:build_key).
    hdr = src.parent / "tile_params.hpp"
    hdr.write_text("constexpr int kTile = 128;\n", encoding="utf-8", newline="\n")
    comp_a_changed = compiler.compile_candidate(cand_a, sdk="cann-9.3.0", cache_root=tmp_path / "cache", timeout_s=10.0)
    assert comp_a_changed.build_key != comp_a.build_key

    worker = Worker("sess-1", "r0", "w0", 0, "ctx0", 0)
    sel_key = ActiveSelectionKey("w0", "gemm", Role.MAIN, "decode", 96, 0)
    backend = ControlledElfBackend(
        kernel_fns={map_a.physical_entry: _good_kernel, map_b.physical_entry: _good_kernel}
    )
    rt = JitRuntime(
        worker=worker,
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=backend,
        default_selection_key=sel_key,
    )

    # Worker overlay registry returns the exact same runtime instance.
    reg_token = register_worker_jit_runtime("w0", rt)
    assert get_worker_jit_runtime("w0") is rt

    try:
        # Prepare -> Validate -> Activate A1
        h_a1 = rt.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=comp_a.build_key, **_PREP_HBM_COSTS)
        assert h_a1.state is JitGenerationState.CAPTURE
        assert h_a1.graph_handle is not None and h_a1.graph_handle.pin_status is GraphPinStatus.PINNED
        assert h_a1.graph_handle.binding.matches_live_inputs(
            port_address_generations={"input": 1, "output": 1},
            fixed_scalars={"count": "16"},
            block_dim=4,
            status_address_generation=1,
        )
        # Cannot activate before validation!
        with pytest.raises(ValueError, match="only READY generations"):
            rt.activate(h_a1, expected_epoch=0)

        rep_a = rt.validate(h_a1, _CASES)
        assert rep_a.passed and h_a1.state is JitGenerationState.READY

        # CAS mismatch rejected
        with pytest.raises(ValueError, match="CAS epoch mismatch"):
            rt.activate(h_a1, expected_epoch=99)

        sel_a = rt.activate(h_a1, expected_epoch=0, effective_step=1)
        assert sel_a.epoch == 1 and h_a1.state is JitGenerationState.ACTIVE

        # Acquire in-flight step 1 on A1 BEFORE loading B2
        lease_a = rt.acquire(1)
        h_b2 = rt.prepare(cand_b, elf_bytes=elf_b, abi=ABI, build_key=comp_b.build_key, **_PREP_HBM_COSTS)
        assert rt.validate(h_b2, _CASES).passed
        sel_b = rt.activate(h_b2, expected_epoch=1, effective_step=2)
        assert sel_b.epoch == 2 and h_a1.state is JitGenerationState.DRAINING

        # Retiring A1 while in-flight request is still active MUST fail closed!
        with pytest.raises(RuntimeError, match="in-flight request"):
            rt.retire(h_a1)

        # Complete in-flight step 1 on A1 and step 2 on B2
        lease_b = rt.acquire(2)
        out_b, _ = rt.execute_leased_step(lease_b, inputs=_CASES[0].inputs)
        assert out_b == list(_CASES[0].expected_outputs)
        rt.release_step(lease_b)
        out_a, _ = rt.execute_leased_step(lease_a, inputs=_CASES[1].inputs)
        assert out_a == list(_CASES[1].expected_outputs)

        # Committed step 1 MUST NEVER be re-committed (while still open) or re-acquired!
        with pytest.raises(RuntimeError, match="NEVER be re-committed"):
            rt.commit_step(lease_a)
        rt.release_step(lease_a)
        with pytest.raises(RuntimeError, match="already committed"):
            rt.acquire(1)
        with pytest.raises(ValueError, match="released or unknown"):
            rt.commit_step(lease_a)

        # Now A1 drains cleanly and physically unloads -> refcount == 0
        closed_a1 = rt.retire(h_a1)
        assert h_a1.state is JitGenerationState.RETIRED
        assert closed_a1.unloaded_ns > closed_a1.loaded_ns
        assert backend.module_refcount(h_a1.native_handle.module_generation) == 0

        # Old A1 handle is rejected by backend after retire
        with pytest.raises(RuntimeError, match="retired"):
            backend.execute_step(h_a1.native_handle, h_a1.graph_handle, stream_id=3, inputs=(1.0, 2.0))

        # Rollback on committed step without checkpoint freezes group rather than re-committing!
        with pytest.raises(RuntimeError, match="already committed irreversible state"):
            rt.rollback("post-commit error", failed_step=2, uncommitted_shadow=False)
        assert rt.group_frozen is True
        with pytest.raises(RuntimeError, match="group is frozen"):
            rt.acquire(3)

        # Close cleanly after verifying frozen rollback guard
        rt.close_all()
        assert all(rc == 0 for _, rc in rt.live_refcounts())
    finally:
        unregister_worker_jit_runtime("w0", token=reg_token)
        assert get_worker_jit_runtime("w0") is None


@pytest.mark.tier0
def test_shadow_validation_veto_cases_preserve_active_baseline(tmp_path: Path) -> None:
    """Poison retention, stale finite output, input aliasing, status errors & eager fallback reject B while A survives."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    map_a = cand_a.symbol_mapping
    elf_a = elf(11, metadata=map_a.metadata_section_names)

    def _poison_noop(_inputs: Sequence[float], _out: list[float], _ro: list[float], _stride: str) -> int:
        return 0  # Leaves poisoned NaN buffer untouched!

    stale_calls = {"n": 0}

    def _stale_finite_bug(inputs: Sequence[float], out: list[float], _ro: list[float], _stride: str) -> int:
        # Computes every poisoned call cleanly, then FAILS to overwrite the reused finite buffer on the 2nd case!
        stale_calls["n"] += 1
        if all(val == val for val in out) and inputs == _CASES[1].inputs:
            return 0  # Leaves case-1 finite output stale in out!
        for i, val in enumerate(inputs):
            out[i] = float(val) * 2.0 + 1.0
        return 0

    def _aliasing_bug(inputs: Sequence[float], out: list[float], ro: list[float], _stride: str) -> int:
        ro[0] = -999.0  # Corrupts read-only input!
        return _good_kernel(inputs, out, ro, _stride)

    def _status_err_bug(inputs: Sequence[float], out: list[float], ro: list[float], _stride: str) -> int:
        _good_kernel(inputs, out, ro, _stride)
        return 0x4  # Non-zero device status error bit!

    cands_bad = [
        (_make_candidate("B_poison", src, abi_file, bm=64, bn=128, bk=64), _poison_noop, 12),
        (_make_candidate("B_stale", src, abi_file, bm=64, bn=192, bk=64), _stale_finite_bug, 13),
        (_make_candidate("B_alias", src, abi_file, bm=64, bn=256, bk=64), _aliasing_bug, 14),
        (_make_candidate("B_status", src, abi_file, bm=128, bn=128, bk=64), _status_err_bug, 15),
        (_make_candidate("B_eager_fb", src, abi_file, bm=128, bn=192, bk=64), _good_kernel, 16),
        (_make_candidate("B_bad_sgen", src, abi_file, bm=128, bn=256, bk=64), _good_kernel, 17),
    ]
    kernel_fns = {map_a.physical_entry: _good_kernel}
    for cand, fn, _tag in cands_bad:
        kernel_fns[cand.symbol_mapping.physical_entry] = fn

    eager_fb_entry = cands_bad[4][0].symbol_mapping.physical_entry
    bad_sgen_entry = cands_bad[5][0].symbol_mapping.physical_entry
    backend = ControlledElfBackend(
        kernel_fns=kernel_fns,
        eager_fallback_entries=frozenset({eager_fb_entry}),
        status_gen_override_by_entry={bad_sgen_entry: 999},
    )
    worker = Worker("val-veto", "r0", "w0", 0, "ctx0", 0)
    sel_key = ActiveSelectionKey("w0", "gemm", Role.MAIN, "decode", 96, 0)
    rt = JitRuntime(
        worker=worker,
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=backend,
        default_selection_key=sel_key,
    )

    # Activate good baseline A
    h_a = rt.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=digest(b"bk-a"), **_PREP_HBM_COSTS)
    assert rt.validate(h_a, _CASES).passed
    sel_a = rt.activate(h_a, expected_epoch=0, effective_step=1)
    assert sel_a.epoch == 1

    # Every bad variant MUST fail validation, NEVER publish, NEVER corrupt A, and drain to 0 refcount!
    for idx, (cand, _fn, tag) in enumerate(cands_bad, start=1):
        raw_b = elf(tag, metadata=cand.symbol_mapping.metadata_section_names)
        h_b = rt.prepare(cand, elf_bytes=raw_b, abi=ABI, build_key=digest(f"bk-bad-{idx}".encode()), **_PREP_HBM_COSTS)
        report = rt.validate(h_b, _CASES)
        assert not report.passed, f"{cand.candidate_id} unexpectedly passed validation"
        assert h_b.state is JitGenerationState.FAILED
        if cand.candidate_id == "B_poison":
            assert not report.poison_cleared
        elif cand.candidate_id == "B_stale":
            assert report.stale_output_detected
        elif cand.candidate_id == "B_alias":
            assert report.aliasing_violation
        elif cand.candidate_id == "B_status":
            assert report.status_error_bits == 0x4
        elif cand.candidate_id == "B_eager_fb":
            assert report.eager_fallback_detected
        elif cand.candidate_id == "B_bad_sgen":
            assert not report.status_buffer_generation_matched

        with pytest.raises(ValueError, match="only READY generations"):
            rt.activate(h_b, expected_epoch=1)
        rt.retire(h_b)
        assert backend.module_refcount(h_b.native_handle.module_generation) == 0

        # Active A and its captured graph stay 100% intact!
        assert rt.current_selection() == sel_a
        lease = rt.acquire(10 + idx)
        out_a, _ = rt.execute_leased_step(lease, inputs=_CASES[0].inputs)
        rt.release_step(lease)
        assert out_a == list(_CASES[0].expected_outputs)

    rt.close_all()
    assert all(rc == 0 for _, rc in rt.live_refcounts())


@pytest.mark.tier0
def test_dual_residency_hbm_peak_and_pin_failure_preserve_baseline(tmp_path: Path) -> None:
    """Dual-residency HBM overflow and ACLGraph pin failure both block B and keep active A intact."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64, estimated_hbm_bytes=4 * 1024 * 1024)
    cand_b_big = _make_candidate("B_big", src, abi_file, bm=128, bn=64, bk=64, estimated_hbm_bytes=8 * 1024 * 1024)
    cand_b_pin = _make_candidate("B_pin", src, abi_file, bm=128, bn=128, bk=64, estimated_hbm_bytes=2 * 1024 * 1024)

    backend = ControlledElfBackend(
        kernel_fns={
            cand_a.symbol_mapping.physical_entry: _good_kernel,
            cand_b_pin.symbol_mapping.physical_entry: _good_kernel,
        },
        fail_pin_entries=frozenset({cand_b_pin.symbol_mapping.physical_entry}),
    )
    worker = Worker("hbm-pin", "r0", "w0", 0, "ctx0", 0)
    sel_key = ActiveSelectionKey("w0", "gemm", Role.MAIN, "decode", 96, 0)
    rt = JitRuntime(
        worker=worker,
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache",
        hbm_budget_bytes=10 * 1024 * 1024,
        backend=backend,
        default_selection_key=sel_key,
    )

    h_a = rt.prepare(cand_a, elf_bytes=elf(11, metadata=cand_a.symbol_mapping.metadata_section_names), abi=ABI, build_key=digest(b"a"), **_PREP_HBM_COSTS)
    assert rt.validate(h_a, _CASES).passed
    sel_a = rt.activate(h_a, expected_epoch=0, effective_step=1)

    # 1. Dual-residency HBM overflow (4 MiB + 8 MiB > 10 MiB) rejects B_big without touching A!
    with pytest.raises(MemoryError, match="dual-residency HBM peak"):
        rt.prepare(cand_b_big, elf_bytes=elf(12, metadata=cand_b_big.symbol_mapping.metadata_section_names), abi=ABI, build_key=digest(b"b-big"), **_PREP_HBM_COSTS)
    assert rt.current_selection() == sel_a

    # 2. Pin failure on B_pin blocks publish, transitions to FAILED, retires cleanly, and preserves A!
    h_pin = rt.prepare(cand_b_pin, elf_bytes=elf(13, metadata=cand_b_pin.symbol_mapping.metadata_section_names), abi=ABI, build_key=digest(b"b-pin"), **_PREP_HBM_COSTS)
    assert h_pin.state is JitGenerationState.FAILED
    assert h_pin.graph_handle is not None and h_pin.graph_handle.pin_status is GraphPinStatus.PIN_FAILED
    assert h_pin.error_code == "GRAPH_PIN_FAILED"
    with pytest.raises(ValueError, match="only READY generations"):
        rt.activate(h_pin, expected_epoch=1)
    rt.retire(h_pin)
    assert backend.module_refcount(h_pin.native_handle.module_generation) == 0
    assert rt.current_selection() == sel_a

    # 3. Missing destroy_register_callback capability also fails closed in prepare!
    no_cb_caps = LauncherCapabilityProbe(
        runtime_available=True,
        load_from_data_available=True,
        capture_get_info_available=True,
        destroy_register_callback_available=False,
        torch_npu_queue_available=True,
        launcher_abi_version=2,
        graph_hot_swap_supported=False,
        reason="aclmdlRIDestroyRegisterCallback missing",
    )
    rt_no_cb = JitRuntime(
        worker=Worker("nocb", "r0", "w1", 0, "ctx1", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache2",
        hbm_budget_bytes=10 * 1024 * 1024,
        backend=ControlledElfBackend(capabilities=no_cb_caps),
        default_selection_key=ActiveSelectionKey("w1", "gemm", Role.MAIN, "decode", 96, 0),
        require_graph_pin_support=True,
    )
    h_nocb = rt_no_cb.prepare(cand_a, elf_bytes=elf(11, metadata=cand_a.symbol_mapping.metadata_section_names), abi=ABI, build_key=digest(b"a-nocb"), **_PREP_HBM_COSTS)
    assert h_nocb.state is JitGenerationState.FAILED
    assert h_nocb.error_code == "GRAPH_PIN_CAPABILITY_UNAVAILABLE"
    rt_no_cb.close_all()

    rt.close_all()
    assert all(rc == 0 for _, rc in rt.live_refcounts())


@pytest.mark.tier0
def test_multi_rank_coordinator_abort_and_uncertain_freeze() -> None:
    """Multi-rank publish requires unanimous shard agreement; uncertain rank freezes group without partial fallback."""
    coord = MultiRankSwapCoordinator()
    plan_sha = digest(b"plan-v1")
    shards = {0: "tp0", 1: "tp1"}

    # Unanimous agreement commits at proposed effective_step
    ok = coord.evaluate_proposals(
        expected_ranks=(0, 1),
        expected_plan_sha256=plan_sha,
        expected_logical_variant="B",
        expected_shards_by_rank=shards,
        proposals=(
            MultiRankCommitProposal(0, True, plan_sha, "B", "tp0", 2, group_epoch=1, effective_step=42),
            MultiRankCommitProposal(1, True, plan_sha, "B", "tp1", 5, group_epoch=1, effective_step=42),
        ),
        proposed_effective_step=42,
        epoch=1,
    )
    assert ok.committed and not ok.group_frozen and ok.effective_step == 42 and ok.epoch == 2

    # Missing rank aborts before publish
    missing = coord.evaluate_proposals(
        expected_ranks=(0, 1),
        expected_plan_sha256=plan_sha,
        expected_logical_variant="B",
        expected_shards_by_rank=shards,
        proposals=(MultiRankCommitProposal(0, True, plan_sha, "B", "tp0", 2, group_epoch=2, effective_step=43),),
        proposed_effective_step=43,
        epoch=2,
    )
    assert not missing.committed and not missing.group_frozen and missing.missing_ranks == (1,)

    # Mismatched shard aborts before publish
    mismatch = coord.evaluate_proposals(
        expected_ranks=(0, 1),
        expected_plan_sha256=plan_sha,
        expected_logical_variant="B",
        expected_shards_by_rank=shards,
        proposals=(
            MultiRankCommitProposal(0, True, plan_sha, "B", "tp0", 2, group_epoch=2, effective_step=43),
            MultiRankCommitProposal(1, True, plan_sha, "B", "wrong-shard", 5, group_epoch=2, effective_step=43),
        ),
        proposed_effective_step=43,
        epoch=2,
    )
    assert not mismatch.committed and mismatch.mismatched_ranks == (1,)

    # Uncertain rank freezes group to prevent partial-rank fallback
    uncertain = coord.evaluate_proposals(
        expected_ranks=(0, 1),
        expected_plan_sha256=plan_sha,
        expected_logical_variant="B",
        expected_shards_by_rank=shards,
        proposals=(
            MultiRankCommitProposal(0, True, plan_sha, "B", "tp0", 2, group_epoch=2, effective_step=43),
            MultiRankCommitProposal(1, False, plan_sha, "B", "tp1", 5, group_epoch=2, effective_step=43, uncertain=True),
        ),
        proposed_effective_step=43,
        epoch=2,
    )
    assert not uncertain.committed and uncertain.group_frozen and uncertain.uncertain_ranks == (1,)


@pytest.mark.tier0
def test_first_e2e_milestone_aba_with_deliberately_failing_variant_and_timing_separation(tmp_path: Path) -> None:
    """First E2E Milestone: A -> B_bad -> B_good -> A proves attribution, isolation, zero leaks & timing separation."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_bad = _make_candidate("B_bad", src, abi_file, bm=96, bn=64, bk=64, expect_validation_failure=True)
    cand_b = _make_candidate("B_good", src, abi_file, bm=128, bn=64, bk=64)

    def _wrong_math(inputs: Sequence[float], out: list[float], _ro: list[float], _stride: str) -> int:
        for i, val in enumerate(inputs):
            out[i] = float(val) * 3.0 - 9.0  # Deliberately wrong numerical output!
        return 0

    plan = JitSessionPlan(
        session_id="milestone-s05",
        sku="Ascend950DT_9582",
        worker_id="worker-0",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "jit_cache"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_bad, cand_b),
        sequence=("A", "B_bad", "B_good", "A"),
        reuse_resident_baseline=False,
        **_PLAN_HBM_COSTS,
    )
    backend = ControlledElfBackend(
        kernel_fns={
            cand_a.symbol_mapping.physical_entry: _good_kernel,
            cand_bad.symbol_mapping.physical_entry: _wrong_math,
            cand_b.symbol_mapping.physical_entry: _good_kernel,
        }
    )
    compiler = _DeterministicRealElfCompiler(tmp_path, {"A": 11, "B_bad": 14, "B_good": 18})

    report = run_jit_session(plan, backend=backend, compiler=compiler, validation_cases=_CASES, capture_graph=True)
    assert report.passed
    assert report.attribution_verified and report.attribution_problems == ()
    assert all(rc == 0 for _, rc in report.live_refcounts_at_exit)
    assert report.unique_artifact_count == 3  # A, B_bad, B_good distinct artifacts
    assert report.total_load_count == 4  # A1, B_bad(failed & retired), B_good, A3(cache reload)

    # Deliberately failing B_bad did NOT publish, did NOT enter benefit ledger, and kept baseline A intact!
    swaps_by_pos = list(report.swaps)
    assert [s.candidate_id for s in swaps_by_pos] == ["A", "B_bad", "B_good", "A"]
    assert swaps_by_pos[0].published and swaps_by_pos[0].admitted_to_benefit_ledger
    assert not swaps_by_pos[1].published and not swaps_by_pos[1].admitted_to_benefit_ledger and swaps_by_pos[1].baseline_intact
    assert swaps_by_pos[2].published and swaps_by_pos[2].admitted_to_benefit_ledger
    assert swaps_by_pos[3].published and swaps_by_pos[3].admitted_to_benefit_ledger

    # Reverse attribution proves every device task traced back to exact physical image across A -> B -> A!
    attr_phys = [a.physical_entry for a in report.attributions]
    assert cand_a.symbol_mapping.physical_entry in attr_phys
    assert cand_b.symbol_mapping.physical_entry in attr_phys
    assert cand_bad.symbol_mapping.physical_entry not in attr_phys
    assert len({a.module_generation for a in report.attributions}) == 3  # A1, B_good, A3!

    # Strictly separated timing buckets: cold_start (A1), new_tile_compile (B_good), warm_cache_hit (A3)!
    assert swaps_by_pos[0].latency is not None
    assert swaps_by_pos[0].latency.sample_kind is JitSampleKind.COLD_START
    assert swaps_by_pos[0].latency.cold_start_ms is not None
    assert swaps_by_pos[0].latency.warm_cache_hit_ms is None
    assert swaps_by_pos[0].latency.new_tile_compile_ms is None

    assert swaps_by_pos[2].latency is not None
    assert swaps_by_pos[2].latency.sample_kind is JitSampleKind.NEW_TILE_COMPILE
    assert swaps_by_pos[2].latency.new_tile_compile_ms is not None
    assert swaps_by_pos[2].latency.compile_link_ms > 0.0
    assert swaps_by_pos[2].latency.cold_start_ms is None
    assert swaps_by_pos[2].latency.warm_cache_hit_ms is None

    assert swaps_by_pos[3].latency is not None
    assert swaps_by_pos[3].latency.sample_kind is JitSampleKind.WARM_CACHE_HIT
    assert swaps_by_pos[3].latency.warm_cache_hit_ms is not None
    assert swaps_by_pos[3].latency.compile_link_ms == 0.0
    assert swaps_by_pos[3].latency.new_tile_compile_ms is None

    by_kind = {s.sample_kind: s for s in report.latency_summaries}
    assert by_kind[JitSampleKind.COLD_START].meets_15s_p95_threshold is None
    assert by_kind[JitSampleKind.WARM_CACHE_HIT].meets_15s_p95_threshold is None
    assert by_kind[JitSampleKind.WARM_CACHE_HIT].cache_hit_rate == 1.0
    # B_bad failed during NEW_TILE_COMPILE -> failure is preserved honestly in failed_count (never disappears)!
    assert by_kind[JitSampleKind.NEW_TILE_COMPILE].failed_count == 1
    assert by_kind[JitSampleKind.NEW_TILE_COMPILE].valid_count == 1
    assert by_kind[JitSampleKind.NEW_TILE_COMPILE].sample_count == 2
    assert by_kind[JitSampleKind.NEW_TILE_COMPILE].meets_15s_p95_threshold is False

    # Contract veto: a warm cache hit (compile_link_ms == 0.0) CANNOT masquerade as NEW_TILE_COMPILE!
    with pytest.raises(ValueError, match="compile_link_ms > 0.0"):
        JitLatencyBreakdown(
            sample_kind=JitSampleKind.NEW_TILE_COMPILE,
            dep_check_ms=0.5,
            compile_link_ms=0.0,
            load_ms=1.0,
            warm_ms=0.5,
            recapture_ms=1.0,
            validate_ms=1.0,
            first_abba_ms=1.0,
            total_wall_ms=5.0,
            new_tile_compile_ms=5.0,
        )

    # Pure clean new-tile benchmark summary passes 10s target and 15s p95 threshold when all samples succeed.
    clean_new_tile = JitLatencyBreakdown(
        sample_kind=JitSampleKind.NEW_TILE_COMPILE,
        dep_check_ms=10.0,
        compile_link_ms=4200.0,
        load_ms=150.0,
        warm_ms=80.0,
        recapture_ms=320.0,
        validate_ms=240.0,
        first_abba_ms=120.0,
        total_wall_ms=5120.0,
        new_tile_compile_ms=5120.0,
    )
    clean_summaries = summarize_jit_latencies((clean_new_tile,))
    assert len(clean_summaries) == 1
    assert clean_summaries[0].meets_10s_target is True
    assert clean_summaries[0].meets_15s_p95_threshold is True


@pytest.mark.tier0
def test_diagnostic_purpose_and_corrupt_cache_quarantine(tmp_path: Path) -> None:
    """Diagnostic-purpose builds never enter benefit ledger; corrupt cache entries quarantine instead of loading."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_diag = _make_candidate("B_diag", src, abi_file, bm=64, bn=64, bk=64, purpose="debug_trace")
    mapping = cand_diag.symbol_mapping

    # Contract forbids admitted_to_benefit_ledger=True for purpose != "release"
    passed_val = ShadowValidationReport(
        passed=True,
        eager_fallback_detected=False,
        poison_cleared=True,
        stale_output_detected=False,
        aliasing_violation=False,
        status_buffer_generation_matched=True,
        status_error_bits=0,
        max_abs_error=0.0,
        cases=(
            ShadowValidationCaseResult(
                case_id="c1",
                passed=True,
                stride_pattern="contiguous",
                poison_cleared=True,
                stale_output_detected=False,
                eager_vs_ref_max_abs_err=0.0,
                graph_vs_ref_max_abs_err=0.0,
                status_error_bits=0,
                reason="ok",
            ),
        ),
    )
    with pytest.raises(ValueError, match="release-purpose"):
        JitSwapResult(
            candidate_id="B_diag",
            logical_entry=cand_diag.logical_entry,
            physical_entry=mapping.physical_entry,
            variant_digest=mapping.variant_digest,
            build_key=digest(b"bk-diag"),
            artifact_sha256=digest(b"art-diag"),
            purpose="debug_trace",
            module_generation=1,
            function_generation=1,
            graph_generation=1,
            pin_status=GraphPinStatus.PINNED,
            final_state=JitGenerationState.ACTIVE,
            state_history=(JitGenerationState.PREPARE, JitGenerationState.ACTIVE),
            published=True,
            rolled_back=False,
            baseline_intact=True,
            admitted_to_benefit_ledger=True,
            validation=passed_val,
        )

    # Corrupt cache quarantine + active-ref eviction protection
    worker = Worker("q-run", "r0", "w0", 0, "ctx0", 0)
    sel_key = ActiveSelectionKey("w0", "gemm", Role.MAIN, "decode", 96, 0)
    backend = ControlledElfBackend(kernel_fns={mapping.physical_entry: _good_kernel})
    rt = JitRuntime(
        worker=worker,
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=backend,
        default_selection_key=sel_key,
    )
    raw_elf = elf(11, metadata=mapping.metadata_section_names)
    bk = digest(b"bk-cache-test")
    h = rt.prepare(cand_diag, elf_bytes=raw_elf, abi=ABI, build_key=bk, **_PREP_HBM_COSTS)
    assert h.build_identity.is_release_eligible is False

    # Diagnostic builds can be validated for inspection, but MUST NEVER publish via activate()!
    rep_diag = rt.validate(h, _CASES)
    assert rep_diag.passed
    with pytest.raises(ValueError, match="cannot publish non-release JIT generation"):
        rt.activate(h, expected_epoch=0, effective_step=1)

    # Cannot evict disk cache while active in-process ref exists
    with pytest.raises(RuntimeError, match="refusing to evict"):
        rt.build_cache.evict_unused(bk)

    # Corrupt cached ELF -> read_verified quarantines corrupt entry instead of returning bad bytes!
    cached_elf_path = rt.build_cache.root / bk / "kernel.elf"
    cached_elf_path.write_bytes(b"corrupted-not-an-elf")
    assert rt.build_cache.read_verified(bk, hashlib.sha256(raw_elf).hexdigest(), ABI, mapping) is None
    assert (rt.build_cache.root / ".quarantine").is_dir()

    rt.close_all()
    assert all(rc == 0 for _, rc in rt.live_refcounts())


@pytest.mark.tier0
def test_aba_two_artifacts_three_loads_vs_resident_reuse_two_loads(tmp_path: Path) -> None:
    """Supplement §5.3 mandatory sequence: A1->B2->A3 gives 2 artifacts & 3 loads; resident reuse gives 2 loads."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)

    # 1. Reload from Tier-1 cache (reuse_resident_baseline=False) -> 2 artifacts, 3 real loads!
    plan_reload = JitSessionPlan(
        session_id="aba-3loads",
        sku="Ascend950DT_9582",
        worker_id="worker-aba-3",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_reload"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b),
        sequence=("A", "B", "A"),
        reuse_resident_baseline=False,
        **_PLAN_HBM_COSTS,
    )
    rep_reload = run_jit_session(
        plan_reload,
        backend=ControlledElfBackend(
            kernel_fns={
                cand_a.symbol_mapping.physical_entry: _good_kernel,
                cand_b.symbol_mapping.physical_entry: _good_kernel,
            }
        ),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
    )
    assert rep_reload.passed and rep_reload.attribution_verified
    assert rep_reload.unique_artifact_count == 2
    assert rep_reload.total_load_count == 3
    assert all(rc == 0 for _, rc in rep_reload.live_refcounts_at_exit)
    assert len({a.module_generation for a in rep_reload.attributions}) == 3

    # 2. Reuse resident baseline A (reuse_resident_baseline=True) -> 2 artifacts, 2 real loads!
    plan_reuse = JitSessionPlan(
        session_id="aba-2loads",
        sku="Ascend950DT_9582",
        worker_id="worker-aba-2",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_reuse"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b),
        sequence=("A", "B", "A"),
        reuse_resident_baseline=True,
        **_PLAN_HBM_COSTS,
    )
    rep_reuse = run_jit_session(
        plan_reuse,
        backend=ControlledElfBackend(
            kernel_fns={
                cand_a.symbol_mapping.physical_entry: _good_kernel,
                cand_b.symbol_mapping.physical_entry: _good_kernel,
            }
        ),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
    )
    assert rep_reuse.passed and rep_reuse.attribution_verified
    assert rep_reuse.unique_artifact_count == 2
    assert rep_reuse.total_load_count == 2
    assert all(rc == 0 for _, rc in rep_reuse.live_refcounts_at_exit)
    assert len({a.module_generation for a in rep_reuse.attributions}) == 2


@pytest.mark.tier0
def test_hardening_vetoes_zero_compile_new_tile_rogue_rank_and_eager_partial_stale(tmp_path: Path) -> None:
    """Fail closed on zero-compile new-tile, empty/rogue multi-rank proposals, and eager partial stale tails."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)

    # 1. A compiler claiming cache_hit=False with compile_link_ms=0.0 on NEW_TILE_COMPILE must fail closed.
    class _ZeroCompileNewTileCompiler(_DeterministicRealElfCompiler):
        def compile_candidate(
            self,
            candidate: JitCandidateSpec,
            *,
            sdk: str,
            cache_root: Path,
            timeout_s: float,
        ) -> CompiledCandidateArtifact:
            base = super().compile_candidate(candidate, sdk=sdk, cache_root=cache_root, timeout_s=timeout_s)
            if candidate.candidate_id == "B":
                return CompiledCandidateArtifact(
                    build_key=base.build_key,
                    artifact_sha256=base.artifact_sha256,
                    elf_bytes=base.elf_bytes,
                    abi=base.abi,
                    cache_hit=False,
                    dep_check_ms=base.dep_check_ms,
                    compile_link_ms=0.0,
                    dependency_paths=base.dependency_paths,
                )
            return base

    plan_zero = JitSessionPlan(
        session_id="veto-zero-compile",
        sku="Ascend950DT_9582",
        worker_id="worker-zero",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_zero"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b),
        sequence=("A", "B"),
        **_PLAN_HBM_COSTS,
    )
    with pytest.raises(ValueError, match="new_tile_compile sample requires compile_link_ms > 0"):
        run_jit_session(
            plan_zero,
            backend=ControlledElfBackend(
                kernel_fns={
                    cand_a.symbol_mapping.physical_entry: _good_kernel,
                    cand_b.symbol_mapping.physical_entry: _good_kernel,
                }
            ),
            compiler=_ZeroCompileNewTileCompiler(tmp_path, {"A": 11, "B": 18}),
            validation_cases=_CASES,
        )

    # 2. MultiRankSwapCoordinator rejects empty rank group, shard-map mismatch, and unexpected rogue ranks.
    coord = MultiRankSwapCoordinator()
    plan_sha = digest(b"multi-rank-hardening")
    with pytest.raises(ValueError, match="expected_ranks must be non-empty"):
        coord.evaluate_proposals(
            expected_ranks=(),
            expected_plan_sha256=plan_sha,
            expected_logical_variant="v1",
            expected_shards_by_rank={},
            proposals=(),
            proposed_effective_step=1,
            epoch=0,
        )
    with pytest.raises(ValueError, match="expected_shards_by_rank keys"):
        coord.evaluate_proposals(
            expected_ranks=(0, 1),
            expected_plan_sha256=plan_sha,
            expected_logical_variant="v1",
            expected_shards_by_rank={0: "tp0"},
            proposals=(),
            proposed_effective_step=1,
            epoch=0,
        )
    rogue_prop = MultiRankCommitProposal(
        rank=99,
        plan_sha256=plan_sha,
        logical_variant="v1",
        expected_shard_id="rogue",
        local_module_generation=1,
        group_epoch=0,
        effective_step=1,
        ready=True,
    )
    with pytest.raises(ValueError, match="non-member rank 99"):
        coord.evaluate_proposals(
            expected_ranks=(0, 1),
            expected_plan_sha256=plan_sha,
            expected_logical_variant="v1",
            expected_shards_by_rank={0: "tp0", 1: "tp1"},
            proposals=(rogue_prop,),
            proposed_effective_step=1,
            epoch=0,
        )

    # 3. Eager-only shadow validation detects partial stale tail (elem 0 overwritten, elems 1..3 stale finite).
    def _partial_stale_on_finite(inputs: Sequence[float], out: list[float], _ro: list[float], _stride: str) -> int:
        if any(v != v for v in out):
            return _good_kernel(inputs, out, _ro, _stride)
        out[0] = float(inputs[0]) * 2.0 + 1.0
        return 0

    worker = Worker("eager-stale", "r0", "w0", 0, "ctx0", 0)
    sel_key = ActiveSelectionKey("w0", "gemm", Role.MAIN, "decode", 96, 0)
    rt = JitRuntime(
        worker=worker,
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache_eager_stale",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=ControlledElfBackend(kernel_fns={cand_a.symbol_mapping.physical_entry: _partial_stale_on_finite}),
        default_selection_key=sel_key,
    )
    try:
        h = rt.prepare(
            cand_a,
            elf_bytes=elf(11, metadata=cand_a.symbol_mapping.metadata_section_names),
            abi=ABI,
            build_key=digest(b"eager-partial-stale"),
            capture_graph=False,
            **_PREP_HBM_COSTS,
        )
        rep = rt.validate(h, _CASES)
        assert not rep.passed
        assert rep.stale_output_detected
        assert h.state is JitGenerationState.FAILED
    finally:
        rt.close_all()


@pytest.mark.tier0
def test_attribution_rejects_rogue_backend_wrong_symbol_dropped_task_and_missing_external_trace(
    tmp_path: Path,
) -> None:
    """Device attribution must come from independent trace evidence: wrong symbol, dropped task, or missing trace fails."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)
    phys_a = cand_a.symbol_mapping.physical_entry
    phys_b = cand_b.symbol_mapping.physical_entry

    def _plan(sid: str, cache_name: str) -> JitSessionPlan:
        return JitSessionPlan(
            session_id=sid,
            sku="Ascend950DT_9582",
            worker_id=f"w-{sid}",
            device_id=0,
            role=Role.MAIN,
            phase="decode",
            region="gemm_epilogue",
            bucket=96,
            hbm_budget_bytes=64 * 1024 * 1024,
            cache_root=str(tmp_path / cache_name),
            sdk="cann-9.3.0",
            candidates=(cand_a, cand_b),
            sequence=("A", "B", "A"),
            **_PLAN_HBM_COSTS,
        )

    # (a) Rogue backend secretly executes A's physical symbol when B was scheduled -> attribution FAILS!
    rep_wrong = run_jit_session(
        _plan("rogue-wrong-sym", "cache_wrong"),
        backend=ControlledElfBackend(
            kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel},
            override_executed_entry_by_physical={phys_b: phys_a},
        ),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
    )
    assert not rep_wrong.attribution_verified
    assert not rep_wrong.passed
    assert any("ambiguous:" in p for p in rep_wrong.attribution_problems)

    # (b) Rogue backend drops B's device tasks from trace -> attribution FAILS!
    rep_drop = run_jit_session(
        _plan("rogue-drop-task", "cache_drop"),
        backend=ControlledElfBackend(
            kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel},
            drop_trace_entries=frozenset({phys_b}),
        ),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
    )
    assert not rep_drop.attribution_verified
    assert not rep_drop.passed
    assert any("missing:" in p for p in rep_drop.attribution_problems)

    # (c) Backend emitting no internal trace (like DirectElfNativeBackend) without external CSV fails closed!
    rep_missing = run_jit_session(
        _plan("no-external-trace", "cache_missing"),
        backend=ControlledElfBackend(
            kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel},
            emit_device_trace=False,
        ),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
    )
    assert not rep_missing.attribution_verified
    assert not rep_missing.passed
    assert rep_missing.attribution_problems == ("missing_external_device_trace",)
    assert rep_missing.attributions == ()

    # (d) Same no-internal-trace backend succeeds ONLY when an explicit external trace CSV matches!
    recorder = ControlledElfBackend(
        kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel},
        emit_device_trace=True,
    )
    rep_ref = run_jit_session(
        _plan("ref-trace", "cache_ref"),
        backend=recorder,
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
    )
    assert rep_ref.passed
    captured_csv = recorder.collect_device_trace_csv()
    assert captured_csv is not None
    rep_ext = run_jit_session(
        _plan("ref-trace", "cache_ext"),
        backend=ControlledElfBackend(
            kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel},
            emit_device_trace=False,
        ),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
        external_trace_csv=captured_csv,
    )
    assert rep_ext.attribution_verified and rep_ext.passed


@pytest.mark.tier0
def test_measured_latency_stages_not_fabricated_and_zero_recapture_when_eager(tmp_path: Path) -> None:
    """load_ms, warm_ms, recapture_ms are real per-stage wall-clock measurements (recapture_ms == 0 when eager)."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)
    phys_a, phys_b = cand_a.symbol_mapping.physical_entry, cand_b.symbol_mapping.physical_entry

    # 1. capture_graph=False -> recapture_ms MUST be strictly 0.0 (never fabricated 0.4 * prep!).
    plan_eager = JitSessionPlan(
        session_id="eager-timing",
        sku="Ascend950DT_9582",
        worker_id="w-eager-timing",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_eager"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b),
        sequence=("A", "B"),
        **_PLAN_HBM_COSTS,
    )
    rep_eager = run_jit_session(
        plan_eager,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
        capture_graph=False,
    )
    assert rep_eager.passed
    for sw in rep_eager.swaps:
        assert sw.latency is not None
        assert sw.latency.recapture_ms == 0.0
        assert sw.latency.load_ms >= 0.0
        assert sw.latency.warm_ms >= 0.0

    # 2. Slow capture_graph (~15ms) vs fast load_image (<2ms) proves real per-stage measurements, not 0.4/0.4!
    class _SlowCaptureBackend(ControlledElfBackend):
        def capture_graph(self, handle: LoadedNativeHandle, **kwargs: object) -> CapturedGraphHandle:
            time.sleep(0.015)
            return super().capture_graph(handle, **kwargs)  # type: ignore[arg-type]

    plan_cap = JitSessionPlan(
        session_id="slow-cap-timing",
        sku="Ascend950DT_9582",
        worker_id="w-slow-cap",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_cap"),
        sdk="cann-9.3.0",
        candidates=(cand_a,),
        sequence=("A",),
        **_PLAN_HBM_COSTS,
    )
    rep_cap = run_jit_session(
        plan_cap,
        backend=_SlowCaptureBackend(kernel_fns={phys_a: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11}),
        validation_cases=_CASES,
        capture_graph=True,
    )
    assert rep_cap.passed
    lat = rep_cap.swaps[0].latency
    assert lat is not None
    assert lat.recapture_ms >= 10.0
    assert lat.recapture_ms > lat.load_ms * 3.0


@pytest.mark.tier0
def test_prepare_error_rollback_no_leak_double_release_lease_and_hbm_pin_status(tmp_path: Path) -> None:
    """prepare() rolls back cache/module on error; double-release & post-release lease fail closed; HBM uses NOT_CAPTURING."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    phys_a = cand_a.symbol_mapping.physical_entry
    elf_a = elf(11, metadata=cand_a.symbol_mapping.metadata_section_names)

    # (a) load_image failure rolls back Tier-1 cache ref so evict_unused succeeds!
    class _FailingLoadBackend(ControlledElfBackend):
        def load_image(self, **kwargs: object) -> LoadedNativeHandle:
            raise RuntimeError("injected native load failure")

    worker = Worker("leak-check", "r0", "w0", 0, "ctx0", 0)
    sel_key = ActiveSelectionKey("w0", "gemm", Role.MAIN, "decode", 96, 0)
    bk_fail = digest(b"bk-load-fail")
    rt_fail = JitRuntime(
        worker=worker,
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache_load_fail",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=_FailingLoadBackend(),
        default_selection_key=sel_key,
    )
    with pytest.raises(RuntimeError, match="injected native load failure"):
        rt_fail.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=bk_fail, **_PREP_HBM_COSTS)
    assert rt_fail.build_cache.evict_unused(bk_fail) is True

    # (b) record_load failure (duplicate active physical entry) unloads native module AND releases cache ref!
    backend_dup = ControlledElfBackend(kernel_fns={phys_a: _good_kernel})
    rt_dup = JitRuntime(
        worker=worker,
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache_dup",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=backend_dup,
        default_selection_key=sel_key,
    )
    bk_1 = digest(b"bk-dup-1")
    bk_2 = digest(b"bk-dup-2")
    try:
        h1 = rt_dup.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=bk_1, **_PREP_HBM_COSTS)
        with pytest.raises(ValueError, match="overlapping active loads"):
            rt_dup.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=bk_2, **_PREP_HBM_COSTS)
        # Second load's native module (mod_gen=2) was immediately unloaded and its cache ref released!
        assert backend_dup.module_refcount(2) == 0
        assert rt_dup.build_cache.evict_unused(bk_2) is True

        # (c) Concurrent leases: double release_step & post-release execute/commit fail closed without touching lease 2!
        rt_dup.validate(h1, _CASES)
        rt_dup.activate(h1, expected_epoch=0, effective_step=1)
        l1 = rt_dup.acquire(1)
        l2 = rt_dup.acquire(2)
        assert h1.in_flight_requests == 2
        rt_dup.execute_leased_step(l1, inputs=_CASES[0].inputs)
        rt_dup.release_step(l1)
        assert h1.in_flight_requests == 1
        with pytest.raises(ValueError, match="already released"):
            rt_dup.release_step(l1)
        assert h1.in_flight_requests == 1
        with pytest.raises(ValueError, match="released or unknown"):
            rt_dup.execute_leased_step(l1, inputs=_CASES[0].inputs)
        with pytest.raises(ValueError, match="released or unknown"):
            rt_dup.commit_step(l1)
        rt_dup.execute_leased_step(l2, inputs=_CASES[1].inputs)
        rt_dup.release_step(l2)
        assert h1.in_flight_requests == 0
    finally:
        rt_dup.close_all()

    # (d) HBM overflow during prepare() reports GraphPinStatus.NOT_CAPTURING (not PIN_FAILED)!
    cand_a_big = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64, estimated_hbm_bytes=800)
    cand_b_big = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64, estimated_hbm_bytes=800)
    plan_hbm = JitSessionPlan(
        session_id="hbm-pin-status",
        sku="Ascend950DT_9582",
        worker_id="w-hbm-pin",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=1200,
        cache_root=str(tmp_path / "cache_hbm_pin"),
        sdk="cann-9.3.0",
        candidates=(cand_a_big, cand_b_big),
        sequence=("A", "B"),
        baseline_hbm_used_bytes=16,
        graph_pool_bytes_per_gen=16,
        shadow_state_bytes=16,
        capture_temp_bytes=16,
    )
    rep_hbm = run_jit_session(
        plan_hbm,
        backend=ControlledElfBackend(
            kernel_fns={
                cand_a_big.symbol_mapping.physical_entry: _good_kernel,
                cand_b_big.symbol_mapping.physical_entry: _good_kernel,
            }
        ),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
    )
    assert rep_hbm.swaps[1].error_code == "PREPARE_FAILED"
    assert rep_hbm.swaps[1].pin_status is GraphPinStatus.NOT_CAPTURING


@pytest.mark.tier0
def test_reuse_resident_baseline_survives_failed_candidate_and_multi_variant_abca(tmp_path: Path) -> None:
    """reuse_resident_baseline keeps A resident across A->B_bad->B_good->A and restores exact A on A->B->C->A."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_bad = _make_candidate("B_bad", src, abi_file, bm=96, bn=64, bk=64, expect_validation_failure=True)
    cand_b = _make_candidate("B_good", src, abi_file, bm=128, bn=64, bk=64)
    cand_c = _make_candidate("C", src, abi_file, bm=256, bn=64, bk=64)

    # 1. A -> B_bad -> B_good -> A with reuse_resident_baseline=True: A stays resident, ZERO reload of A!
    plan_bad = JitSessionPlan(
        session_id="reuse-after-bad",
        sku="Ascend950DT_9582",
        worker_id="w-reuse-bad",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_reuse_bad"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_bad, cand_b),
        sequence=("A", "B_bad", "B_good", "A"),
        reuse_resident_baseline=True,
        **_PLAN_HBM_COSTS,
    )
    def _wrong_math(inputs: Sequence[float], out: list[float], _ro: list[float], _stride: str) -> int:
        for i, val in enumerate(inputs):
            out[i] = float(val) * 3.0 + 9.0
        return 0

    rep_bad = run_jit_session(
        plan_bad,
        backend=ControlledElfBackend(
            kernel_fns={
                cand_a.symbol_mapping.physical_entry: _good_kernel,
                cand_bad.symbol_mapping.physical_entry: _wrong_math,
                cand_b.symbol_mapping.physical_entry: _good_kernel,
            }
        ),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B_bad": 14, "B_good": 18}),
        validation_cases=_CASES,
    )
    assert rep_bad.passed and rep_bad.attribution_verified
    assert rep_bad.total_load_count == 3  # A, B_bad, B_good — A was NOT reloaded!
    assert rep_bad.swaps[3].module_generation == rep_bad.swaps[0].module_generation
    assert all(rc == 0 for _, rc in rep_bad.live_refcounts_at_exit)

    # 2. A -> B -> C -> A with reuse_resident_baseline=True: restores EXACT A (NOT B!), retires B cleanly!
    plan_abca = JitSessionPlan(
        session_id="reuse-abca",
        sku="Ascend950DT_9582",
        worker_id="w-reuse-abca",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_reuse_abca"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b, cand_c),
        sequence=("A", "B_good", "C", "A"),
        reuse_resident_baseline=True,
        **_PLAN_HBM_COSTS,
    )
    rep_abca = run_jit_session(
        plan_abca,
        backend=ControlledElfBackend(
            kernel_fns={
                cand_a.symbol_mapping.physical_entry: _good_kernel,
                cand_b.symbol_mapping.physical_entry: _good_kernel,
                cand_c.symbol_mapping.physical_entry: _good_kernel,
            }
        ),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B_good": 18, "C": 23}),
        validation_cases=_CASES,
    )
    assert rep_abca.passed and rep_abca.attribution_verified
    assert rep_abca.unique_artifact_count == 3
    assert rep_abca.total_load_count == 3  # A, B_good, C — exact A reused at end!
    assert rep_abca.swaps[3].candidate_id == "A"
    assert rep_abca.swaps[3].module_generation == rep_abca.swaps[0].module_generation
    assert rep_abca.swaps[3].module_generation != rep_abca.swaps[1].module_generation
    assert all(rc == 0 for _, rc in rep_abca.live_refcounts_at_exit)


@pytest.mark.tier0
def test_candidate_build_request_explicit_a3_a5_arch_and_conflict_rejection(tmp_path: Path) -> None:
    """DirectElfCandidateCompiler injects explicit A3/A5 --npu-arch & SKU macros and rejects conflicting flags."""
    src, abi_file = _write_source_and_abi(tmp_path)

    def _cand(sku: str, *, flags: tuple[str, ...] = (), defines: tuple[str, ...] = ()) -> JitCandidateSpec:
        return JitCandidateSpec(
            candidate_id=f"c-{sku}",
            logical_entry="gemm",
            template_id="tpl",
            specialization_params=(("BM", "64"),),
            source_path=str(src),
            abi_path=str(abi_file),
            sku=sku,
            defines=defines,
            flags=flags,
        )

    req_9362 = resolve_candidate_build_request(_cand("Ascend910_9362"), sdk="cann-8.5", abi=ABI)
    assert req_9362.sku == "Ascend910_9362"
    assert req_9362.effective_purpose is BuildPurpose.RELEASE
    assert "--npu-arch=dav-c220" in req_9362.compile_flags
    assert "-DMINDIE_TARGET_ARCH_A3_9362=1" in req_9362.compile_flags

    req_9382 = resolve_candidate_build_request(_cand("Ascend910_9382"), sdk="cann-8.5", abi=ABI)
    assert req_9382.sku == "Ascend910_9382"
    assert "--npu-arch=dav-c220" in req_9382.compile_flags
    assert "-DMINDIE_TARGET_ARCH_A3_9382=1" in req_9382.compile_flags

    req_9582 = resolve_candidate_build_request(_cand("Ascend950DT_9582"), sdk="cann-9.3.0", abi=ABI)
    assert req_9582.sku == "Ascend950DT_9582"
    assert "--npu-arch=dav-3510" in req_9582.compile_flags
    assert "-DMINDIE_TARGET_ARCH_A5_9582=1" in req_9582.compile_flags

    # Conflicting --npu-arch or MINDIE_TARGET_ARCH_* must fail closed via S04 canonical SKU validator!
    with pytest.raises(ValueError, match="dav-c220|conflicts"):
        resolve_candidate_build_request(
            _cand("Ascend910_9362", flags=("--npu-arch=dav-3510",)), sdk="cann-8.5", abi=ABI
        )
    with pytest.raises(ValueError, match="MINDIE_TARGET_ARCH_A5|conflicts"):
        resolve_candidate_build_request(
            _cand("Ascend910_9362", defines=("MINDIE_TARGET_ARCH_A5=1",)), sdk="cann-8.5", abi=ABI
        )
    with pytest.raises(ValueError, match="MINDIE_TARGET_ARCH_A3_9362|conflicts"):
        resolve_candidate_build_request(
            _cand("Ascend910_9362", defines=("MINDIE_TARGET_ARCH_A3_9362=0",)), sdk="cann-8.5", abi=ABI
        )
    with pytest.raises(ValueError, match="MINDIE_TARGET_ARCH_A3|conflicts"):
        resolve_candidate_build_request(
            _cand("Ascend950DT_9582", defines=("MINDIE_TARGET_ARCH_A3=1",)), sdk="cann-9.3.0", abi=ABI
        )

    # DirectElfNativeBackend validates capture_buffer_elems >= 1 upfront (zero silent truncation).
    with pytest.raises(ValueError, match="capture_buffer_elems"):
        DirectElfNativeBackend(capture_buffer_elems=0)


@pytest.mark.tier0
def test_r03_atomic_step_reservation_single_use_lease_and_no_rollback_bypass(tmp_path: Path) -> None:
    """R03: duplicate step reservation/dispatch fails BEFORE backend; rollback cannot bypass committed state."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)
    phys_a, phys_b = cand_a.symbol_mapping.physical_entry, cand_b.symbol_mapping.physical_entry
    elf_a = elf(11, metadata=cand_a.symbol_mapping.metadata_section_names)
    elf_b = elf(18, metadata=cand_b.symbol_mapping.metadata_section_names)

    class _CountingBackend(ControlledElfBackend):
        def __init__(self) -> None:
            super().__init__(kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel})
            self.step_calls = 0

        def execute_step(self, handle, graph, *, stream_id: int, inputs: Sequence[float]):  # type: ignore[no-untyped-def]
            self.step_calls += 1
            return super().execute_step(handle, graph, stream_id=stream_id, inputs=inputs)

    backend = _CountingBackend()
    rt = JitRuntime(
        worker=Worker("r03", "r0", "w-r03", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=backend,
        default_selection_key=ActiveSelectionKey("w-r03", "gemm", Role.MAIN, "decode", 96, 0),
    )
    try:
        h_a = rt.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=digest(b"r03-a"), **_PREP_HBM_COSTS)
        assert rt.validate(h_a, _CASES).passed
        rt.activate(h_a, expected_epoch=0, effective_step=1)

        lease1 = rt.acquire(1)
        # Duplicate concurrent reservation for same (selection, step) rejected BEFORE backend dispatch!
        with pytest.raises(RuntimeError, match="already reserved"):
            rt.acquire(1)
        assert backend.step_calls == 0

        rt.execute_leased_step(lease1, inputs=_CASES[0].inputs)
        assert backend.step_calls == 1

        # Single-use lease rejects second dispatch BEFORE touching backend!
        with pytest.raises(RuntimeError, match="cannot dispatch more than once"):
            rt.execute_leased_step(lease1, inputs=_CASES[0].inputs)
        assert backend.step_calls == 1
        rt.release_step(lease1)

        # Even if caller passes uncommitted_shadow=True on committed step 1, runtime freezes and rejects!
        h_b = rt.prepare(cand_b, elf_bytes=elf_b, abi=ABI, build_key=digest(b"r03-b"), **_PREP_HBM_COSTS)
        assert rt.validate(h_b, _CASES).passed
        rt.activate(h_b, expected_epoch=1, effective_step=2)
        with pytest.raises(RuntimeError, match="already committed"):
            rt.rollback("attempted_bypass", failed_step=1, uncommitted_shadow=True)
        assert rt.group_frozen is True
    finally:
        rt.close_all()


@pytest.mark.tier0
def test_r04_release_step_event_handoff_executing_retire_block_and_failed_wait_retry(tmp_path: Path) -> None:
    """R04: retire blocked during EXECUTING and RELEASING; failed wait_stream_events preserves obligations."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)
    phys_a, phys_b = cand_a.symbol_mapping.physical_entry, cand_b.symbol_mapping.physical_entry
    elf_a = elf(11, metadata=cand_a.symbol_mapping.metadata_section_names)
    elf_b = elf(18, metadata=cand_b.symbol_mapping.metadata_section_names)

    exec_entered = threading.Event()
    exec_continue = threading.Event()
    rec_entered = threading.Event()
    rec_continue = threading.Event()

    class _CoordinatedBackend(ControlledElfBackend):
        def __init__(self) -> None:
            super().__init__(kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel})
            self.block_next_exec = False
            self.block_next_record = False
            self.fail_first_wait = True
            self.waited_event_batches: list[tuple[int, ...]] = []

        def execute_step(self, handle, graph, *, stream_id: int, inputs: Sequence[float]):  # type: ignore[no-untyped-def]
            if self.block_next_exec:
                self.block_next_exec = False
                exec_entered.set()
                assert exec_continue.wait(timeout=5.0)
            return super().execute_step(handle, graph, stream_id=stream_id, inputs=inputs)

        def record_stream_event(self, stream_id: int) -> StreamCompletionEvent:
            if self.block_next_record:
                self.block_next_record = False
                rec_entered.set()
                assert rec_continue.wait(timeout=5.0)
            return super().record_stream_event(stream_id)

        def wait_stream_events(self, events: Sequence[StreamCompletionEvent]) -> None:
            if events:
                self.waited_event_batches.append(tuple(e.event_id for e in events))
                if self.fail_first_wait:
                    self.fail_first_wait = False
                    raise RuntimeError("transient stream wait failure")
            super().wait_stream_events(events)

    backend = _CoordinatedBackend()
    rt = JitRuntime(
        worker=Worker("r04", "r0", "w-r04", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=backend,
        default_selection_key=ActiveSelectionKey("w-r04", "gemm", Role.MAIN, "decode", 96, 0),
    )
    try:
        h_a = rt.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=digest(b"r04-a"), **_PREP_HBM_COSTS)
        assert rt.validate(h_a, _CASES).passed
        rt.activate(h_a, expected_epoch=0, effective_step=1)
        lease_a = rt.acquire(1)

        h_b = rt.prepare(cand_b, elf_bytes=elf_b, abi=ABI, build_key=digest(b"r04-b"), **_PREP_HBM_COSTS)
        assert rt.validate(h_b, _CASES).passed
        rt.activate(h_b, expected_epoch=1, effective_step=2)

        # (a) Retire blocked while lease is EXECUTING!
        backend.block_next_exec = True
        t_exec = threading.Thread(target=lambda: rt.execute_leased_step(lease_a, inputs=_CASES[0].inputs))
        t_exec.start()
        assert exec_entered.wait(timeout=5.0)
        with pytest.raises(RuntimeError, match="executing"):
            rt.retire(h_a)
        exec_continue.set()
        t_exec.join(timeout=5.0)
        assert not t_exec.is_alive()

        # (b) Retire blocked while release_step is inside record_stream_event (RELEASING)!
        backend.block_next_record = True
        recorded_ev: list[StreamCompletionEvent] = []
        t_rel = threading.Thread(target=lambda: recorded_ev.append(rt.release_step(lease_a)))
        t_rel.start()
        assert rec_entered.wait(timeout=5.0)
        with pytest.raises(RuntimeError, match="releasing"):
            rt.retire(h_a)
        rec_continue.set()
        t_rel.join(timeout=5.0)
        assert not t_rel.is_alive()
        assert len(recorded_ev) == 1
        assert [ev.event_id for ev in h_a.pending_stream_events] == [recorded_ev[0].event_id]

        # (c) Failed wait_stream_events preserves pending_stream_events for retry!
        with pytest.raises(RuntimeError, match="transient stream wait failure"):
            rt.retire(h_a)
        assert [ev.event_id for ev in h_a.pending_stream_events] == [recorded_ev[0].event_id]
        closed = rt.retire(h_a)
        assert closed.unloaded_ns > closed.loaded_ns
        assert h_a.pending_stream_events == []
        assert backend.waited_event_batches == [(recorded_ev[0].event_id,), (recorded_ev[0].event_id,)]
    finally:
        rt.close_all()


@pytest.mark.tier0
def test_r05_failed_or_missing_unload_timestamp_never_fabricates_and_leaves_load_log_unclosed(
    tmp_path: Path,
) -> None:
    """R05: failed or missing physical unload never fabricates time.time_ns() and leaves LoadLog unclosed."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    phys_a = cand_a.symbol_mapping.physical_entry
    elf_a = elf(11, metadata=cand_a.symbol_mapping.metadata_section_names)

    # (a) Unload failure leaves LoadLog unclosed
    rt_fail = JitRuntime(
        worker=Worker("r05-fail", "r0", "w-r05-fail", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache_fail",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel}, fail_unload_entries=frozenset({phys_a})),
        default_selection_key=ActiveSelectionKey("w-r05-fail", "gemm", Role.MAIN, "decode", 96, 0),
    )
    h_fail = rt_fail.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=digest(b"r05-a"), **_PREP_HBM_COSTS)
    assert rt_fail.validate(h_fail, _CASES).passed
    with pytest.raises(RuntimeError, match="injected physical unload failure"):
        rt_fail.retire(h_fail)
    assert h_fail.closed_load is None
    with pytest.raises(ValueError, match="remain unclosed"):
        rt_fail.load_buffer.finalize_load_log()

    # (b) Missing confirmed physical unload timestamp refuses to fabricate fallback timestamp
    rt_missing = JitRuntime(
        worker=Worker("r05-miss", "r0", "w-r05-miss", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache_miss",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=ControlledElfBackend(
            kernel_fns={phys_a: _good_kernel},
            omit_unload_timestamp_entries=frozenset({phys_a}),
        ),
        default_selection_key=ActiveSelectionKey("w-r05-miss", "gemm", Role.MAIN, "decode", 96, 0),
    )
    h_miss = rt_missing.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=digest(b"r05-b"), **_PREP_HBM_COSTS)
    assert rt_missing.validate(h_miss, _CASES).passed
    with pytest.raises(RuntimeError, match="refusing to fabricate unload timestamp"):
        rt_missing.retire(h_miss)
    assert h_miss.closed_load is None
    with pytest.raises(ValueError, match="remain unclosed"):
        rt_missing.load_buffer.finalize_load_log()


@pytest.mark.tier0
def test_r06_multi_rank_epoch_step_agreement_pending_activation_and_stale_step_rejection(tmp_path: Path) -> None:
    """R06: multi-rank requires unanimous group_epoch & effective_step; future activations wait for boundary."""
    coord = MultiRankSwapCoordinator()
    plan_sha = digest(b"r06-plan")
    shards = {0: "tp0", 1: "tp1"}

    bad_epoch = coord.evaluate_proposals(
        expected_ranks=(0, 1),
        expected_plan_sha256=plan_sha,
        expected_logical_variant="B",
        expected_shards_by_rank=shards,
        proposals=(
            MultiRankCommitProposal(0, True, plan_sha, "B", "tp0", 1, group_epoch=1, effective_step=15),
            MultiRankCommitProposal(1, True, plan_sha, "B", "tp1", 2, group_epoch=0, effective_step=15),
        ),
        proposed_effective_step=15,
        epoch=1,
    )
    assert not bad_epoch.committed and bad_epoch.mismatched_ranks == (1,)

    bad_step = coord.evaluate_proposals(
        expected_ranks=(0, 1),
        expected_plan_sha256=plan_sha,
        expected_logical_variant="B",
        expected_shards_by_rank=shards,
        proposals=(
            MultiRankCommitProposal(0, True, plan_sha, "B", "tp0", 1, group_epoch=1, effective_step=15),
            MultiRankCommitProposal(1, True, plan_sha, "B", "tp1", 2, group_epoch=1, effective_step=16),
        ),
        proposed_effective_step=15,
        epoch=1,
    )
    assert not bad_step.committed and bad_step.mismatched_ranks == (1,)

    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)
    phys_a, phys_b = cand_a.symbol_mapping.physical_entry, cand_b.symbol_mapping.physical_entry
    rt = JitRuntime(
        worker=Worker("r06", "r0", "w-r06", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel}),
        default_selection_key=ActiveSelectionKey("w-r06", "gemm", Role.MAIN, "decode", 96, 0),
    )
    try:
        h_a = rt.prepare(cand_a, elf_bytes=elf(11, metadata=cand_a.symbol_mapping.metadata_section_names), abi=ABI, build_key=digest(b"r06-a"), **_PREP_HBM_COSTS)
        assert rt.validate(h_a, _CASES).passed
        rt.activate(h_a, expected_epoch=0, effective_step=10)

        with pytest.raises(RuntimeError, match="stale or out-of-window"):
            rt.acquire(9)
        with rt.step_lease(10) as lease10:
            assert lease10.selection.candidate_id == "A"
            rt.execute_leased_step(lease10, inputs=_CASES[0].inputs)

        # Schedule B for future effective_step=15 -> stays pending while A serves steps 11..14!
        h_b = rt.prepare(cand_b, elf_bytes=elf(18, metadata=cand_b.symbol_mapping.metadata_section_names), abi=ABI, build_key=digest(b"r06-b"), **_PREP_HBM_COSTS)
        assert rt.validate(h_b, _CASES).passed
        sel_b = rt.activate(
            h_b,
            expected_epoch=1,
            effective_step=15,
            multi_rank_proposals=(
                MultiRankCommitProposal(0, True, plan_sha, "B", "tp0", h_b.native_handle.module_generation, group_epoch=1, effective_step=15),
                MultiRankCommitProposal(1, True, plan_sha, "B", "tp1", 2, group_epoch=1, effective_step=15),
            ),
            expected_ranks=(0, 1),
            expected_shards_by_rank=shards,
            plan_sha256=plan_sha,
        )
        assert sel_b.effective_step == 15
        assert rt.pending_selection() == sel_b
        assert rt.current_selection() is not None and rt.current_selection().candidate_id == "A"  # type: ignore[union-attr]
        assert h_a.state is JitGenerationState.ACTIVE and h_b.state is JitGenerationState.READY
        with pytest.raises(ValueError, match="scheduled for pending activation"):
            rt.retire(h_b)

        with rt.step_lease(12) as lease12:
            assert lease12.selection.candidate_id == "A"
            rt.execute_leased_step(lease12, inputs=_CASES[0].inputs)

        # Step 15 atomically promotes pending B!
        with rt.step_lease(15) as lease15:
            assert lease15.selection.candidate_id == "B"
            assert rt.pending_selection() is None
            assert h_a.state is JitGenerationState.DRAINING and h_b.state is JitGenerationState.ACTIVE
            rt.execute_leased_step(lease15, inputs=_CASES[0].inputs)

        # Late/stale step 14 after B promoted at effective_step=15 is rejected deterministically!
        with pytest.raises(RuntimeError, match="stale or out-of-window"):
            rt.acquire(14)
    finally:
        rt.close_all()


@pytest.mark.tier0
def test_r07_native_shadow_abi_validation_and_stride_enforcement() -> None:
    """R07: native shadow ABI strictly requires status_out, rejects unknown shapes, and enforces stride."""
    honest_abi = ParameterABI(
        (
            Parameter("input", FieldKind.POINTER, 0, 8, 8),
            Parameter("output", FieldKind.POINTER, 8, 8, 8),
            Parameter("count", FieldKind.UNSIGNED, 16, 8, 8),
            Parameter("stride", FieldKind.POINTER, 24, 8, 8),
            Parameter("status_out", FieldKind.POINTER, 32, 8, 8),
        ),
        40,
        8,
    )
    layout = parse_native_shadow_abi(honest_abi)
    assert layout.stride_field == "stride" and layout.stride_is_pointer is True
    vals = build_native_shadow_abi_values(
        layout,
        input_buf="in_ptr",
        output_buf="out_ptr",
        count=4,
        status_buf="status_ptr",
        stride_val=2,
        stride_buf="stride_ptr",
    )
    assert vals == {
        "input": "in_ptr",
        "output": "out_ptr",
        "count": 4,
        "stride": "stride_ptr",
        "status_out": "status_ptr",
    }

    # Stride pattern parsing
    assert parse_stride_pattern("contiguous") == 1
    assert parse_stride_pattern("strided_2x") == 2
    with pytest.raises(ValueError, match="unsupported native shadow stride_pattern"):
        parse_stride_pattern("strided_4x")

    # Missing status_out rejected
    no_status_abi = ParameterABI(
        (
            Parameter("input", FieldKind.POINTER, 0, 8, 8),
            Parameter("output", FieldKind.POINTER, 8, 8, 8),
            Parameter("count", FieldKind.UNSIGNED, 16, 8, 8),
        ),
        24,
        8,
    )
    with pytest.raises(ValueError, match="missing required pointer parameter 'status_out'"):
        parse_native_shadow_abi(no_status_abi)

    # Wrong FieldKind on status_out rejected
    bad_status_kind = ParameterABI(
        (
            Parameter("input", FieldKind.POINTER, 0, 8, 8),
            Parameter("output", FieldKind.POINTER, 8, 8, 8),
            Parameter("count", FieldKind.UNSIGNED, 16, 8, 8),
            Parameter("status_out", FieldKind.UNSIGNED, 24, 8, 8),
        ),
        32,
        8,
    )
    with pytest.raises(ValueError, match="must be FieldKind.POINTER"):
        parse_native_shadow_abi(bad_status_kind)

    # Extra unknown parameter rejected
    extra_abi = ParameterABI(
        (
            Parameter("input", FieldKind.POINTER, 0, 8, 8),
            Parameter("output", FieldKind.POINTER, 8, 8, 8),
            Parameter("count", FieldKind.UNSIGNED, 16, 8, 8),
            Parameter("status_out", FieldKind.POINTER, 24, 8, 8),
            Parameter("bias", FieldKind.FLOAT, 32, 4, 4),
        ),
        40,
        8,
    )
    with pytest.raises(ValueError, match="unrecognized parameter"):
        parse_native_shadow_abi(extra_abi)

    # ABI without stride field accepts stride=1 but rejects stride=2
    contig_only_abi = ParameterABI(
        (
            Parameter("input", FieldKind.POINTER, 0, 8, 8),
            Parameter("output", FieldKind.POINTER, 8, 8, 8),
            Parameter("count", FieldKind.UNSIGNED, 16, 8, 8),
            Parameter("status_out", FieldKind.POINTER, 24, 8, 8),
        ),
        32,
        8,
    )
    c_layout = parse_native_shadow_abi(contig_only_abi)
    assert c_layout.stride_field is None
    assert build_native_shadow_abi_values(
        c_layout, input_buf="in", output_buf="out", count=4, status_buf="st", stride_val=1
    )["count"] == 4
    with pytest.raises(ValueError, match="ABI lacks 'stride' field"):
        build_native_shadow_abi_values(
            c_layout, input_buf="in", output_buf="out", count=4, status_buf="st", stride_val=2
        )


@pytest.mark.tier0
def test_r08_select_profiler_op_summary_csv_verification_and_disambiguation(tmp_path: Path) -> None:
    """R08: built-in profiler trace selector validates schema, device_id, symlinks, and rejects ambiguity."""
    csv_dev0 = (
        b"Device_id,Task ID,Stream ID,Op Name,Task Type,Task Start Time(us),Task Duration(us),Model ID\n"
        b"0,7,3,jit_op_v_0123456789abcdef,AI_VECTOR_CORE,10.0,1.5,4294967295\n"
    )
    csv_dev0_alt = (
        b"Device_id,Task ID,Stream ID,Op Name,Task Type,Task Start Time(us),Task Duration(us),Model ID\n"
        b"0,8,3,jit_op_v_fedcba9876543210,AI_VECTOR_CORE,20.0,2.5,4294967295\n"
    )

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert select_profiler_op_summary_csv(empty_dir, expected_device_id=0) is None

    # Canonical ASCEND_PROFILER_OUTPUT preferred over mirror; wrong device_id returns None; symlink ignored.
    single_dir = tmp_path / "single"
    canon = single_dir / "worker" / "ASCEND_PROFILER_OUTPUT"
    mirror = single_dir / "mirror"
    canon.mkdir(parents=True)
    mirror.mkdir(parents=True)
    (canon / "op_summary.csv").write_bytes(csv_dev0)
    (mirror / "op_summary_copy.csv").write_bytes(csv_dev0_alt)
    (canon / "op_summary_link.csv").symlink_to(mirror / "op_summary_copy.csv")
    assert select_profiler_op_summary_csv(single_dir, expected_device_id=0) == csv_dev0
    assert select_profiler_op_summary_csv(single_dir, expected_device_id=1) is None

    # Ambiguous distinct CSVs inside canonical output directory raise ValueError!
    (canon / "op_summary_second.csv").write_bytes(csv_dev0_alt)
    with pytest.raises(ValueError, match="ambiguous profiler op_summary"):
        select_profiler_op_summary_csv(single_dir, expected_device_id=0)


@pytest.mark.tier0
def test_r09_authoritative_artifact_sha256_enforced_across_build_cache_prepare_and_session(tmp_path: Path) -> None:
    """R09: authoritative artifact_sha256 verified against ELF bytes in BuildResult, prepare, and session."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    phys_a = cand_a.symbol_mapping.physical_entry
    elf_a = elf(11, metadata=cand_a.symbol_mapping.metadata_section_names)
    sha_a = hashlib.sha256(elf_a).hexdigest()

    # (a) BuildResult.read_verified_elf_bytes detects post-build file tampering
    build_dir = tmp_path / "build_r09"
    build_dir.mkdir(mode=0o700)
    elf_file = build_dir / "kernel.elf"
    elf_file.write_bytes(elf_a)
    elf_file.chmod(0o600)
    art = BuildArtifact(digest(b"r09-bk"), sha_a, (phys_a,), ABI, BuildMode.RELEASE, purpose=BuildPurpose.RELEASE)
    br = BuildResult(artifact=art, directory=build_dir, cache_hit=False)
    assert br.read_verified_elf_bytes() == elf_a
    elf_file.write_bytes(elf(99, metadata=cand_a.symbol_mapping.metadata_section_names))
    with pytest.raises(ValueError, match="disagrees with authoritative"):
        br.read_verified_elf_bytes()

    # (b) JitRuntime.prepare rejects ELF bytes disagreeing with expected_artifact_sha256
    rt = JitRuntime(
        worker=Worker("r09", "r0", "w-r09", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel}),
        default_selection_key=ActiveSelectionKey("w-r09", "gemm", Role.MAIN, "decode", 96, 0),
    )
    try:
        with pytest.raises(ValueError, match="disagrees with authoritative"):
            rt.prepare(
                cand_a,
                elf_bytes=elf_a,
                abi=ABI,
                build_key=digest(b"r09-bk2"),
                expected_artifact_sha256=digest(b"wrong-sha"),
                **_PREP_HBM_COSTS,
            )
    finally:
        rt.close_all()

    # (c) run_jit_session rejects compiler artifact whose bytes disagree with artifact_sha256
    class _TamperedCompiler(_DeterministicRealElfCompiler):
        def compile_candidate(self, candidate: JitCandidateSpec, *, sdk: str, cache_root: Path, timeout_s: float) -> CompiledCandidateArtifact:
            base = super().compile_candidate(candidate, sdk=sdk, cache_root=cache_root, timeout_s=timeout_s)
            return CompiledCandidateArtifact(
                build_key=base.build_key,
                artifact_sha256=digest(b"authoritative-different"),
                elf_bytes=base.elf_bytes,
                abi=base.abi,
                cache_hit=base.cache_hit,
                dep_check_ms=base.dep_check_ms,
                compile_link_ms=base.compile_link_ms,
                dependency_paths=base.dependency_paths,
            )

    plan = JitSessionPlan(
        session_id="r09-tamper",
        sku="Ascend950DT_9582",
        worker_id="w-r09-sess",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_sess"),
        sdk="cann-9.3.0",
        candidates=(cand_a,),
        sequence=("A",),
        **_PLAN_HBM_COSTS,
    )
    rep = run_jit_session(
        plan,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel}),
        compiler=_TamperedCompiler(tmp_path, {"A": 11}),
        validation_cases=_CASES,
    )
    assert not rep.passed
    assert rep.swaps[0].error_code == "ARTIFACT_DIGEST_MISMATCH"
    assert not rep.swaps[0].published
    assert all(rc == 0 for _, rc in rep.live_refcounts_at_exit)


@pytest.mark.tier0
def test_r23_real_specialized_source_set_populated_with_transitive_headers_and_required_in_verify(
    tmp_path: Path,
) -> None:
    """R23: run_jit_session builds real SpecializedSourceSet incl. transitive headers; verify_jit_run requires it."""
    src, abi_file = _write_source_and_abi(tmp_path)
    inner_hdr = tmp_path / "inner_tile.hpp"
    inner_hdr.write_text("constexpr int kInner = 16;\n", encoding="utf-8", newline="\n")
    (tmp_path / "tile_params.hpp").write_text(
        '#include "inner_tile.hpp"\nconstexpr int kTile = kInner * 4;\n',
        encoding="utf-8",
        newline="\n",
    )
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    phys_a = cand_a.symbol_mapping.physical_entry
    plan = JitSessionPlan(
        session_id="r23-srcset",
        sku="Ascend950DT_9582",
        worker_id="w-r23",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_r23_1"),
        sdk="cann-9.3.0",
        candidates=(cand_a,),
        sequence=("A",),
        **_PLAN_HBM_COSTS,
    )
    rep1 = run_jit_session(
        plan,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11}),
        validation_cases=_CASES,
    )
    assert rep1.passed and rep1.specialized_source_set is not None
    assert rep1.specialized_source_set.effective_source_digest != plan.plan_sha256
    entry_names = {Path(e.logical_path).name: e.content_sha256 for e in rep1.specialized_source_set.entries}
    assert {"kernel.asc", "tile_params.hpp", "inner_tile.hpp"}.issubset(entry_names)
    assert entry_names["inner_tile.hpp"] == hashlib.sha256(inner_hdr.read_bytes()).hexdigest()

    # Editing transitive header changes SpecializedSourceSet.effective_source_digest!
    inner_hdr.write_text("constexpr int kInner = 32;\n", encoding="utf-8", newline="\n")
    plan2 = JitSessionPlan(
        session_id="r23-srcset-2",
        sku="Ascend950DT_9582",
        worker_id="w-r23-2",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_r23_2"),
        sdk="cann-9.3.0",
        candidates=(cand_a,),
        sequence=("A",),
        **_PLAN_HBM_COSTS,
    )
    rep2 = run_jit_session(
        plan2,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11}),
        validation_cases=_CASES,
    )
    assert rep2.passed and rep2.specialized_source_set is not None
    assert rep2.specialized_source_set.effective_source_digest != rep1.specialized_source_set.effective_source_digest

    # verify_jit_run fails closed when DevicePlan/BuildManifest omits specialized_source_set!
    worker = Worker("r23-miss", "r0", "w0", 0, "ctx0", 0)
    raw_elf = elf(11, metadata=cand_a.symbol_mapping.metadata_section_names)
    art = BuildArtifact(digest(b"r23-bk"), digest(raw_elf), (phys_a,), ABI, BuildMode.RELEASE, purpose=BuildPurpose.RELEASE)
    k1 = InvocationKey(worker, Role.MAIN, "decode", 96, 1, 0, "gemm", None, 0)
    buf = ActiveLoadBuffer()
    buf.record_load(worker, logical_entry="mix_epilogue", physical_entry=phys_a, device_sha256=art.artifact_sha256, abi_sha256=ABI.digest, module_generation=1, function_generation=1, load_rc=0, lookup_rc=0, loaded_ns=1_000)
    buf.record_unload(worker, 1, 10_000)
    csv_b = (
        "Device_id,Task ID,Stream ID,Op Name,Task Type,Task Start Time(us),Task Duration(us),Model ID\n"
        f"0,7,3,{phys_a},MIX_AIC,2.023,1.125,4294967295\n"
    ).encode()

    def _mk(kind: str, rel: str, raw: bytes) -> VerifiedRunArtifact:
        return VerifiedRunArtifact(
            RunArtifactRef(
                kind=kind,
                schema=f"mindie-{kind}/1",
                path=rel,
                sha256=digest(raw),
                created_at="2026-12-19T00:00:00Z",
                run_id="r23-miss",
            ),
            raw,
        )

    refs_no_ss = (
        _mk("device_plan", "plan.json", KERNEL_CODEC.dumps(DevicePlan(SOURCE, (ExpectedInvocation(k1, art.build_key, phys_a),)))),
        _mk("device_build_manifest", "build.json", KERNEL_CODEC.dumps(BuildManifest(SOURCE, (art,)))),
        _mk("device_loads", "loads.json", KERNEL_CODEC.dumps(buf.finalize_load_log())),
        _mk("device_dispatch", "dispatch.json", KERNEL_CODEC.dumps(DispatchLog((), (Dispatch(k1, 1, 1, 3, 7, 2_000, 4_000),), (TraceSource(worker, digest(csv_b)),)))),
        _mk("device_trace", "op_summary.csv", csv_b),
        _mk("device_elf", "a.elf", raw_elf),
    )
    ver_missing, atts_missing = verify_jit_run(refs_no_ss, "r23-miss", SOURCE)
    assert not ver_missing.verified
    assert atts_missing == ()
    assert any("missing_specialized_source_set" in p for p in ver_missing.problems)


@pytest.mark.tier0
def test_r34_paired_abba_balanced_order_separate_arms_and_invalid_pair_rejection(tmp_path: Path) -> None:
    """R34: paired AB/BA runs A(c0)->B(c0)->B(c0)->A(c0) on identical inputs and rejects corrupted arm."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)
    phys_a, phys_b = cand_a.symbol_mapping.physical_entry, cand_b.symbol_mapping.physical_entry

    step_trace: list[tuple[str, tuple[float, ...]]] = []

    class _TracingBackend(ControlledElfBackend):
        def execute_step(self, handle, graph, *, stream_id: int, inputs: Sequence[float]):  # type: ignore[no-untyped-def]
            step_trace.append((handle.physical_entry, tuple(float(x) for x in inputs)))
            return super().execute_step(handle, graph, stream_id=stream_id, inputs=inputs)

    plan = JitSessionPlan(
        session_id="r34-abba",
        sku="Ascend950DT_9582",
        worker_id="w-r34",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_r34"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b),
        sequence=("A", "B"),
        **_PLAN_HBM_COSTS,
    )
    rep = run_jit_session(
        plan,
        backend=_TracingBackend(kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
    )
    assert rep.passed
    # First 2 steps are cold-start A(c0), A(c1); next 4 steps MUST be balanced A(c0), B(c0), B(c0), A(c0)!
    assert step_trace[2:] == [
        (phys_a, _CASES[0].inputs),
        (phys_b, _CASES[0].inputs),
        (phys_b, _CASES[0].inputs),
        (phys_a, _CASES[0].inputs),
    ]
    sw_b = rep.swaps[1]
    assert isinstance(sw_b.paired_abba, PairedAbBaMeasurement)
    assert sw_b.paired_abba.pair_valid is True
    assert sw_b.paired_abba.case_id == _CASES[0].case_id
    assert sw_b.paired_abba.baseline_handle_generation != sw_b.paired_abba.candidate_handle_generation
    assert sw_b.paired_abba.order_ab_baseline_ms >= 0.0
    assert sw_b.paired_abba.order_ab_candidate_ms >= 0.0
    assert sw_b.paired_abba.order_ba_candidate_ms >= 0.0
    assert sw_b.paired_abba.order_ba_baseline_ms >= 0.0

    # Corrupt B on its 2nd live step (BA arm) -> pair_valid=False, excluded from NEW_TILE_COMPILE valid latency!
    b_step_count = {"n": 0}

    class _CorruptSecondBStepBackend(ControlledElfBackend):
        def execute_step(self, handle, graph, *, stream_id: int, inputs: Sequence[float]):  # type: ignore[no-untyped-def]
            out, outcome = super().execute_step(handle, graph, stream_id=stream_id, inputs=inputs)
            if handle.physical_entry == phys_b:
                b_step_count["n"] += 1
                if b_step_count["n"] == 2:
                    out[0] = -9999.0
            return out, outcome

    plan_bad = JitSessionPlan(
        session_id="r34-bad-pair",
        sku="Ascend950DT_9582",
        worker_id="w-r34-bad",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_r34_bad"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b),
        sequence=("A", "B"),
        **_PLAN_HBM_COSTS,
    )
    rep_bad = run_jit_session(
        plan_bad,
        backend=_CorruptSecondBStepBackend(kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
    )
    assert not rep_bad.passed
    sw_b_bad = rep_bad.swaps[1]
    assert sw_b_bad.paired_abba is not None and not sw_b_bad.paired_abba.pair_valid
    assert sw_b_bad.error_code == "PAIRED_ABBA_INVALID"
    assert sw_b_bad.latency is None
    assert not sw_b_bad.admitted_to_benefit_ledger
    by_kind = {s.sample_kind: s for s in rep_bad.latency_summaries}
    assert by_kind[JitSampleKind.NEW_TILE_COMPILE].valid_count == 0
    assert by_kind[JitSampleKind.NEW_TILE_COMPILE].failed_count == 1


@pytest.mark.tier0
def test_r35_benefit_ledger_admission_post_verification_persistence_and_exact_validation_failure_check(
    tmp_path: Path,
) -> None:
    """R35: admission requires verification + ledger persistence; expect_validation_failure enforces exact stage/reason."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_bad = _make_candidate("B_bad", src, abi_file, bm=96, bn=64, bk=64, expect_validation_failure=True)
    cand_b = _make_candidate("B_good", src, abi_file, bm=128, bn=64, bk=64)
    phys_a = cand_a.symbol_mapping.physical_entry
    phys_bad = cand_bad.symbol_mapping.physical_entry
    phys_b = cand_b.symbol_mapping.physical_entry

    def _wrong_math(inputs: Sequence[float], out: list[float], _ro: list[float], _stride: str) -> int:
        for i, v in enumerate(inputs):
            out[i] = float(v) * 4.0 + 9.0
        return 0

    def _aliasing_bug(inputs: Sequence[float], out: list[float], ro: list[float], _stride: str) -> int:
        ro[0] = -123.0
        return _good_kernel(inputs, out, ro, _stride)

    # (a) Attribution failure -> admitted_to_benefit_ledger MUST stay False on ALL swaps!
    plan_no_trace = JitSessionPlan(
        session_id="r35-no-trace",
        sku="Ascend950DT_9582",
        worker_id="w-r35-nt",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_nt"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b),
        sequence=("A", "B_good"),
        **_PLAN_HBM_COSTS,
    )
    rep_nt = run_jit_session(
        plan_no_trace,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel}, emit_device_trace=False),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B_good": 18}),
        validation_cases=_CASES,
    )
    assert not rep_nt.attribution_verified
    assert all(not sw.admitted_to_benefit_ledger for sw in rep_nt.swaps)

    # Contract invariant directly rejects admitted_to_benefit_ledger=True when attribution_verified=False!
    with pytest.raises(ValueError, match="when attribution_verified is False"):
        JitSessionReport(
            session_id="bad-rep",
            plan_sha256=plan_no_trace.plan_sha256,
            sku="Ascend950DT_9582",
            worker_id="w",
            launcher_capability=rep_nt.launcher_capability,
            swaps=(
                JitSwapResult(
                    candidate_id="A",
                    logical_entry="mix_epilogue",
                    physical_entry=phys_a,
                    variant_digest=cand_a.symbol_mapping.variant_digest,
                    build_key=digest(b"bk"),
                    artifact_sha256=digest(b"art"),
                    purpose="release",
                    module_generation=1,
                    function_generation=1,
                    graph_generation=1,
                    pin_status=GraphPinStatus.PINNED,
                    final_state=JitGenerationState.ACTIVE,
                    state_history=(JitGenerationState.PREPARE, JitGenerationState.ACTIVE),
                    published=True,
                    rolled_back=False,
                    baseline_intact=True,
                    admitted_to_benefit_ledger=True,
                    validation=rep_nt.swaps[0].validation,
                ),
            ),
            unique_artifact_count=1,
            total_load_count=1,
            live_refcounts_at_exit=((1, 0),),
            attribution_verified=False,
            attribution_problems=("missing_external_device_trace",),
            attributions=(),
            latency_summaries=(),
            passed=False,
            specialized_source_set=rep_nt.specialized_source_set,
        )

    # (b) Failed persistence sink keeps admitted_to_benefit_ledger False
    plan_sink = JitSessionPlan(
        session_id="r35-sink",
        sku="Ascend950DT_9582",
        worker_id="w-r35-sink",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_sink"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b),
        sequence=("A", "B_good"),
        **_PLAN_HBM_COSTS,
    )
    rep_sink = run_jit_session(
        plan_sink,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B_good": 18}),
        validation_cases=_CASES,
        benefit_ledger_sink=lambda _sw, _ss, _atts: False,
    )
    assert rep_sink.passed
    assert all(not sw.admitted_to_benefit_ledger for sw in rep_sink.swaps)

    # (c) Default SQLite ledger persists ONLY verified release swaps and excludes B_bad!
    cache_sql = tmp_path / "cache_sql"
    plan_sql = JitSessionPlan(
        session_id="r35-sql",
        sku="Ascend950DT_9582",
        worker_id="w-r35-sql",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(cache_sql),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_bad, cand_b),
        sequence=("A", "B_bad", "B_good"),
        **_PLAN_HBM_COSTS,
    )
    rep_sql = run_jit_session(
        plan_sql,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel, phys_bad: _wrong_math, phys_b: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B_bad": 14, "B_good": 18}),
        validation_cases=_CASES,
    )
    assert rep_sql.passed
    assert rep_sql.swaps[0].admitted_to_benefit_ledger is True
    assert rep_sql.swaps[1].admitted_to_benefit_ledger is False
    assert rep_sql.swaps[2].admitted_to_benefit_ledger is True
    ledger_db = cache_sql / "jit-benefit-ledger.sqlite3"
    assert ledger_db.is_file()
    conn = open_database(ledger_db, policy=SqlitePolicy(readonly=True))
    assert conn is not None
    try:
        rows = conn.execute(
            "SELECT candidate_id, artifact_sha256 FROM jit_benefit_admissions ORDER BY swap_index"
        ).fetchall()
    finally:
        conn.close()
    assert [r[0] for r in rows] == ["A", "B_good"]
    assert all(r[0] != "B_bad" for r in rows)

    # (d) expect_validation_failure=True MUST FAIL report.passed if failure happened at COMPILE_TIMEOUT!
    class _TimeoutOnBadCompiler(_DeterministicRealElfCompiler):
        def compile_candidate(self, candidate: JitCandidateSpec, *, sdk: str, cache_root: Path, timeout_s: float) -> CompiledCandidateArtifact:
            if candidate.candidate_id == "B_bad":
                raise TimeoutError("simulated compiler timeout")
            return super().compile_candidate(candidate, sdk=sdk, cache_root=cache_root, timeout_s=timeout_s)

    plan_to = JitSessionPlan(
        session_id="r35-timeout",
        sku="Ascend950DT_9582",
        worker_id="w-r35-to",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_to"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_bad),
        sequence=("A", "B_bad"),
        **_PLAN_HBM_COSTS,
    )
    rep_to = run_jit_session(
        plan_to,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel, phys_bad: _wrong_math}),
        compiler=_TimeoutOnBadCompiler(tmp_path, {"A": 11, "B_bad": 14}),
        validation_cases=_CASES,
    )
    assert rep_to.swaps[1].error_code == "COMPILE_TIMEOUT"
    assert not rep_to.passed

    # (e) expected_failure_reason enforces exact failure reason match!
    cand_alias_expect = JitCandidateSpec(
        candidate_id="B_alias",
        logical_entry="mix_epilogue",
        template_id="gemm_epilogue_v1",
        specialization_params=(("BK", "64"), ("BM", "96"), ("BN", "128")),
        source_path=str(src),
        abi_path=str(abi_file),
        sku="Ascend950DT_9582",
        is_mix=True,
        estimated_hbm_bytes=1024 * 1024,
        expect_validation_failure=True,
        expected_failure_reason="aliasing violation",
    )
    phys_al = cand_alias_expect.symbol_mapping.physical_entry
    plan_wrong_reason = JitSessionPlan(
        session_id="r35-wrong-reason",
        sku="Ascend950DT_9582",
        worker_id="w-r35-wr",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_wr"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_alias_expect),
        sequence=("A", "B_alias"),
        **_PLAN_HBM_COSTS,
    )
    rep_wr = run_jit_session(
        plan_wrong_reason,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel, phys_al: _wrong_math}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B_alias": 16}),
        validation_cases=_CASES,
    )
    assert not rep_wr.passed
    rep_ok_reason = run_jit_session(
        plan_wrong_reason,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel, phys_al: _aliasing_bug}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B_alias": 16}),
        validation_cases=_CASES,
    )
    assert rep_ok_reason.passed


@pytest.mark.tier0
def test_r36_exception_safe_session_capture_validate_and_close_all_preserves_drain_errors(tmp_path: Path) -> None:
    """R36: exceptions in trace_scope/capture/validate always clean up; close_all preserves drain failures."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)
    phys_a, phys_b = cand_a.symbol_mapping.physical_entry, cand_b.symbol_mapping.physical_entry
    elf_a = elf(11, metadata=cand_a.symbol_mapping.metadata_section_names)
    elf_b = elf(18, metadata=cand_b.symbol_mapping.metadata_section_names)

    # (a) trace_scope raises after body -> runtime.close_all() retires all refs to 0 and unregisters worker!
    backend_scope = ControlledElfBackend(kernel_fns={phys_a: _good_kernel})
    plan = JitSessionPlan(
        session_id="r36-scope",
        sku="Ascend950DT_9582",
        worker_id="w-r36-scope",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_scope"),
        sdk="cann-9.3.0",
        candidates=(cand_a,),
        sequence=("A",),
        **_PLAN_HBM_COSTS,
    )

    def _crashing_scope(run_body: object) -> bytes | None:
        assert callable(run_body)
        run_body()
        raise RuntimeError("injected profiler teardown crash")

    with pytest.raises(RuntimeError, match="injected profiler teardown crash"):
        run_jit_session(
            plan,
            backend=backend_scope,
            compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11}),
            validation_cases=_CASES,
            trace_scope=_crashing_scope,
        )
    assert backend_scope.module_refcount(1) == 0
    assert get_worker_jit_runtime("w-r36-scope") is None

    # (b) Exception inside capture_graph() retires gen_handle to refcount 0 and releases Tier-1 cache ref!
    class _ExplodingCaptureBackend(ControlledElfBackend):
        def capture_graph(self, handle: LoadedNativeHandle, **kwargs: object) -> CapturedGraphHandle:
            raise RuntimeError("injected capture exception")

    backend_cap = _ExplodingCaptureBackend(kernel_fns={phys_a: _good_kernel})
    rt_cap = JitRuntime(
        worker=Worker("r36-cap", "r0", "w-r36-cap", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache_cap",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=backend_cap,
        default_selection_key=ActiveSelectionKey("w-r36-cap", "gemm", Role.MAIN, "decode", 96, 0),
    )
    bk_cap = digest(b"r36-cap-bk")
    with pytest.raises(RuntimeError, match="injected capture exception"):
        rt_cap.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=bk_cap, capture_graph=True, **_PREP_HBM_COSTS)
    assert backend_cap.module_refcount(1) == 0
    assert rt_cap.build_cache.evict_unused(bk_cap) is True

    # (c) close_all() retires healthy handle even when another handle fails unload, and raises drain error!
    backend_mixed = ControlledElfBackend(
        kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel},
        fail_unload_entries=frozenset({phys_a}),
    )
    rt_mixed = JitRuntime(
        worker=Worker("r36-mix", "r0", "w-r36-mix", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache_mix",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=backend_mixed,
        default_selection_key=ActiveSelectionKey("w-r36-mix", "gemm", Role.MAIN, "decode", 96, 0),
    )
    h1 = rt_mixed.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=digest(b"r36-m1"), **_PREP_HBM_COSTS)
    h2 = rt_mixed.prepare(cand_b, elf_bytes=elf_b, abi=ABI, build_key=digest(b"r36-m2"), **_PREP_HBM_COSTS)
    with pytest.raises(RuntimeError, match="unresolved drain failure"):
        rt_mixed.close_all()
    assert h1.state is not JitGenerationState.RETIRED
    assert h2.state is JitGenerationState.RETIRED
    assert backend_mixed.module_refcount(h2.native_handle.module_generation) == 0


@pytest.mark.tier0
def test_r37_hbm_admission_sums_retained_generations_and_matches_dry_run_and_execution(tmp_path: Path) -> None:
    """R37: A/B/C/A with reuse_resident_baseline=True (A=B=C=4MiB, budget=10MiB) rejected identically in dry-run & run."""
    src, abi_file = _write_source_and_abi(tmp_path)
    four_mib = 4 * 1024 * 1024
    ten_mib = 10 * 1024 * 1024

    def _cand_zero_ws(cid: str, bm: int) -> JitCandidateSpec:
        return JitCandidateSpec(
            candidate_id=cid,
            logical_entry="mix_epilogue",
            template_id="gemm_epilogue_v1",
            specialization_params=(("BK", "64"), ("BM", str(bm)), ("BN", "64")),
            source_path=str(src),
            abi_path=str(abi_file),
            sku="Ascend950DT_9582",
            is_mix=True,
            block_dim=4,
            estimated_hbm_bytes=four_mib,
            workspace_bytes=0,
        )

    cand_a = _cand_zero_ws("A", 64)
    cand_b = _cand_zero_ws("B", 128)
    cand_c = _cand_zero_ws("C", 256)
    kfns = {
        cand_a.symbol_mapping.physical_entry: _good_kernel,
        cand_b.symbol_mapping.physical_entry: _good_kernel,
        cand_c.symbol_mapping.physical_entry: _good_kernel,
    }

    # With reuse_resident_baseline=True: at C, A (retained) + B (active) + C + overheads > 10MiB!
    base_used = 256 * 1024
    gpool = 128 * 1024
    shadow = 64 * 1024
    cap_tmp = 32 * 1024
    plan_reuse = JitSessionPlan(
        session_id="r37-reuse-overflow",
        sku="Ascend950DT_9582",
        worker_id="w-r37-reuse",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=ten_mib,
        cache_root=str(tmp_path / "cache_r37_reuse"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b, cand_c),
        sequence=("A", "B", "C", "A"),
        reuse_resident_baseline=True,
        baseline_hbm_used_bytes=base_used,
        graph_pool_bytes_per_gen=gpool,
        shadow_state_bytes=shadow,
        capture_temp_bytes=cap_tmp,
    )
    dry_reuse = dry_run_jit_session_plan(plan_reuse)
    assert dry_reuse["passed"] is False
    c_check = dry_reuse["hbm_checks"][2]
    expected_c_peak = base_used + 3 * (four_mib + gpool) + shadow + cap_tmp
    assert c_check["candidate_id"] == "C"
    assert c_check["fits"] is False
    assert c_check["retained_resident_bytes"] == four_mib + gpool
    assert c_check["peak_bytes"] == expected_c_peak

    rep_reuse = run_jit_session(
        plan_reuse,
        backend=ControlledElfBackend(kernel_fns=kfns),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18, "C": 23}),
        validation_cases=_CASES,
    )
    assert not rep_reuse.passed
    assert rep_reuse.swaps[2].candidate_id == "C"
    assert rep_reuse.swaps[2].error_code == "PREPARE_FAILED"
    assert f"{expected_c_peak} B exceeds budget {ten_mib} B" in (rep_reuse.swaps[2].error_message or "")

    # With reuse_resident_baseline=False: A is retired before C -> peak is 8MiB <= 10MiB in BOTH dry-run & run!
    plan_noreuse = JitSessionPlan(
        session_id="r37-noreuse-ok",
        sku="Ascend950DT_9582",
        worker_id="w-r37-noreuse",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=ten_mib,
        cache_root=str(tmp_path / "cache_r37_noreuse"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b, cand_c),
        sequence=("A", "B", "C", "A"),
        reuse_resident_baseline=False,
        baseline_hbm_used_bytes=256 * 1024,
        graph_pool_bytes_per_gen=128 * 1024,
        shadow_state_bytes=64 * 1024,
        capture_temp_bytes=32 * 1024,
    )
    dry_ok = dry_run_jit_session_plan(plan_noreuse)
    assert dry_ok["passed"] is True
    rep_ok = run_jit_session(
        plan_noreuse,
        backend=ControlledElfBackend(kernel_fns=kfns),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18, "C": 23}),
        validation_cases=_CASES,
    )
    assert rep_ok.passed
    for dry_item, sw in zip(dry_ok["hbm_checks"], rep_ok.swaps, strict=True):
        assert sw.hbm_check is not None
        assert sw.hbm_check.peak_bytes == dry_item["peak_bytes"]


@pytest.mark.tier0
def test_r53_generation_qualified_worker_registry_and_serving_lookup(tmp_path: Path) -> None:
    """R53: worker registry rejects duplicates, enforces owning-token unregister, and verifies serving lookup."""
    sel_key = ActiveSelectionKey("w-r53", "gemm", Role.MAIN, "decode", 96, 0)
    rt1 = JitRuntime(
        worker=Worker("r53-1", "r0", "w-r53", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "c1",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=ControlledElfBackend(),
        default_selection_key=sel_key,
    )
    rt2 = JitRuntime(
        worker=Worker("r53-2", "r0", "w-r53", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "c2",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=ControlledElfBackend(),
        default_selection_key=sel_key,
    )

    tok1 = register_worker_jit_runtime("w-r53", rt1)
    try:
        with pytest.raises(RuntimeError, match="duplicate active JitRuntime registration"):
            register_worker_jit_runtime("w-r53", rt2)
        with pytest.raises(ValueError, match="requires owning token or runtime"):
            unregister_worker_jit_runtime("w-r53")

        # Wrong runtime cannot unregister rt1!
        assert unregister_worker_jit_runtime("w-r53", runtime=rt2) is False
        assert get_worker_jit_runtime("w-r53", process_generation=rt1.process_generation) is rt1
        assert get_worker_jit_runtime("w-r53", process_generation="wrong-gen") is None

        reg, resolved = resolve_serving_worker_runtime("w-r53", expected_process_generation=rt1.process_generation)
        assert reg == tok1 and resolved is rt1
        with pytest.raises(RuntimeError, match="generation mismatch"):
            resolve_serving_worker_runtime("w-r53", expected_process_generation="wrong-gen")
        with pytest.raises(LookupError, match="no active selection"):
            resolve_serving_worker_runtime("w-r53", expected_selection_key=sel_key)
    finally:
        assert unregister_worker_jit_runtime("w-r53", token=tok1) is True
        assert get_worker_jit_runtime("w-r53") is None

    # Context manager cleans up automatically on exception and issues strictly increasing registration_generation
    with pytest.raises(RuntimeError, match="boom"), serving_worker_jit_runtime("w-r53", rt2) as (tok2, active_rt):
        assert tok2.registration_generation > tok1.registration_generation
        assert active_rt is rt2
        raise RuntimeError("boom")
    assert get_worker_jit_runtime("w-r53") is None


# ==============================================================================
# Codex Round-2 Regressions (R2-01, R2-02, R2-10, R2-17, R2-21, R2-22, R2-23, R2-24, R2-33, R2-35, R2-36)
# ==============================================================================


@pytest.mark.tier0
def test_r2_01_foreign_replaced_lease_rejected_and_indeterminate_submission_preserved(tmp_path: Path) -> None:
    """R2-01: foreign/replaced leases fail closed before backend; backend error enters INDETERMINATE preserving reservation."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)
    phys_a = cand_a.symbol_mapping.physical_entry
    phys_b = cand_b.symbol_mapping.physical_entry
    elf_a = elf(11, metadata=cand_a.symbol_mapping.metadata_section_names)
    elf_b = elf(18, metadata=cand_b.symbol_mapping.metadata_section_names)

    class _FaultInjectBackend(ControlledElfBackend):
        def __init__(self) -> None:
            super().__init__(kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel})
            self.step_calls = 0
            self.fail_next = False

        def execute_step(self, handle, graph, *, stream_id: int, inputs: Sequence[float]):  # type: ignore[no-untyped-def]
            self.step_calls += 1
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("post-submission device transport fault")
            return super().execute_step(handle, graph, stream_id=stream_id, inputs=inputs)

    b1 = _FaultInjectBackend()
    b2 = _FaultInjectBackend()
    rt1 = JitRuntime(
        worker=Worker("r201-1", "r0", "w-r201-1", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "c1",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=b1,
        default_selection_key=ActiveSelectionKey("w-r201-1", "gemm", Role.MAIN, "decode", 96, 0),
    )
    rt2 = JitRuntime(
        worker=Worker("r201-2", "r0", "w-r201-2", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "c2",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=b2,
        default_selection_key=ActiveSelectionKey("w-r201-2", "gemm", Role.MAIN, "decode", 96, 0),
    )
    assert rt1.runtime_id != rt2.runtime_id
    try:
        h1 = rt1.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=digest(b"r201-a"), **_PREP_HBM_COSTS)
        assert rt1.validate(h1, _CASES).passed
        rt1.activate(h1, expected_epoch=0, effective_step=1)

        h2 = rt2.prepare(cand_b, elf_bytes=elf_b, abi=ABI, build_key=digest(b"r201-b"), **_PREP_HBM_COSTS)
        assert rt2.validate(h2, _CASES).passed
        rt2.activate(h2, expected_epoch=0, effective_step=1)

        lease1 = rt1.acquire(1)
        lease2 = rt2.acquire(1)
        assert lease1.lease_id == lease2.lease_id == 1

        # Foreign runtime lease with colliding lease_id=1 MUST be rejected BEFORE touching b2!
        with pytest.raises(ValueError, match="foreign step lease_id"):
            rt2.execute_leased_step(lease1, inputs=_CASES[0].inputs)
        with pytest.raises(ValueError, match="foreign step lease_id"):
            rt2.commit_step(lease1)
        with pytest.raises(ValueError, match="foreign step lease_id"):
            rt2.release_step(lease1)
        assert b2.step_calls == 0

        # Forged/replaced lease copying runtime_id & lease_id but altering step MUST fail exact identity check!
        forged = StepExecutionLease(
            step=999,
            selection=lease1.selection,
            handle=lease1.handle,
            lease_id=lease1.lease_id,
            runtime_id=lease1.runtime_id,
        )
        with pytest.raises(ValueError, match="replaced/forged"):
            rt1.execute_leased_step(forged, inputs=_CASES[0].inputs)
        with pytest.raises(ValueError, match="replaced/forged"):
            rt1.commit_step(forged)
        with pytest.raises(ValueError, match="replaced/forged"):
            rt1.release_step(forged)
        assert b1.step_calls == 0

        # Backend failure after submission transitions lease to INDETERMINATE and preserves step reservation!
        b1.fail_next = True
        with pytest.raises(RuntimeError, match="post-submission device transport fault"):
            rt1.execute_leased_step(lease1, inputs=_CASES[0].inputs)
        assert rt1.is_step_indeterminate(1) is True
        # Releasing the failed lease MUST NOT delete the indeterminate step reservation!
        rt1.release_step(lease1)
        with pytest.raises(RuntimeError, match="indeterminate"):
            rt1.acquire(1)
        with pytest.raises(RuntimeError, match="indeterminate"):
            rt1.rollback("attempt_retry_indeterminate", failed_step=1)
        assert rt1.group_frozen is True

        # Explicit recovery resolution clears indeterminate marker (marking committed=True keeps step committed!)
        rt1.resolve_indeterminate_step(1, committed=True)
        assert rt1.is_step_indeterminate(1) is False
        rt2.execute_leased_step(lease2, inputs=_CASES[0].inputs)
        rt2.release_step(lease2)
    finally:
        rt1.close_all()
        rt2.close_all()


@pytest.mark.tier0
def test_r2_02_shared_validator_catches_stale_status_aliasing_sgen_and_block_dim_mismatch(tmp_path: Path) -> None:
    """R2-02: ONE shared validator catches status bits, aliasing, sgen mismatch on stale replays AND eager block_dim mismatch."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_stale_status = _make_candidate("B_stale_status", src, abi_file, bm=64, bn=64, bk=64)
    cand_stale_alias = _make_candidate("B_stale_alias", src, abi_file, bm=64, bn=128, bk=64)
    cand_stale_sgen = _make_candidate("B_stale_sgen", src, abi_file, bm=64, bn=192, bk=64)
    cand_bad_bdim = _make_candidate("B_bad_bdim", src, abi_file, bm=64, bn=256, bk=64)

    def _status_only_on_stale_finite(inputs: Sequence[float], out: list[float], ro: list[float], stride: str) -> int:
        is_stale_finite = all(v == v for v in out)
        _good_kernel(inputs, out, ro, stride)
        return 0x8 if is_stale_finite else 0

    def _alias_only_on_stale_finite(inputs: Sequence[float], out: list[float], ro: list[float], stride: str) -> int:
        is_stale_finite = all(v == v for v in out)
        _good_kernel(inputs, out, ro, stride)
        if is_stale_finite:
            ro[0] = -777.0
        return 0

    phys_status = cand_stale_status.symbol_mapping.physical_entry
    phys_alias = cand_stale_alias.symbol_mapping.physical_entry
    phys_sgen = cand_stale_sgen.symbol_mapping.physical_entry
    phys_bdim = cand_bad_bdim.symbol_mapping.physical_entry

    backend = ControlledElfBackend(
        kernel_fns={
            phys_status: _status_only_on_stale_finite,
            phys_alias: _alias_only_on_stale_finite,
            phys_sgen: _good_kernel,
            phys_bdim: _good_kernel,
        },
        stale_status_gen_override_by_entry={phys_sgen: 42},
        eager_block_dim_override_by_entry={phys_bdim: 1},  # candidate has block_dim=4!
    )
    rt = JitRuntime(
        worker=Worker("r202", "r0", "w-r202", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache_r202",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=backend,
        default_selection_key=ActiveSelectionKey("w-r202", "gemm", Role.MAIN, "decode", 96, 0),
    )
    try:
        # 1. Status error ONLY during stale-finite-buffer replay caught!
        h_st = rt.prepare(
            cand_stale_status,
            elf_bytes=elf(21, metadata=cand_stale_status.symbol_mapping.metadata_section_names),
            abi=ABI,
            build_key=digest(b"r202-st"),
            **_PREP_HBM_COSTS,
        )
        rep_st = rt.validate(h_st, _CASES)
        assert not rep_st.passed
        assert rep_st.status_error_bits == 0x8
        rt.retire(h_st)

        # 2. Read-only input aliasing ONLY during stale-finite-buffer replay caught!
        h_al = rt.prepare(
            cand_stale_alias,
            elf_bytes=elf(22, metadata=cand_stale_alias.symbol_mapping.metadata_section_names),
            abi=ABI,
            build_key=digest(b"r202-al"),
            **_PREP_HBM_COSTS,
        )
        rep_al = rt.validate(h_al, _CASES)
        assert not rep_al.passed
        assert rep_al.aliasing_violation is True
        rt.retire(h_al)

        # 3. Status allocation generation mismatch ONLY during stale-finite-buffer replay caught!
        h_sg = rt.prepare(
            cand_stale_sgen,
            elf_bytes=elf(23, metadata=cand_stale_sgen.symbol_mapping.metadata_section_names),
            abi=ABI,
            build_key=digest(b"r202-sg"),
            **_PREP_HBM_COSTS,
        )
        rep_sg = rt.validate(h_sg, _CASES)
        assert not rep_sg.passed
        assert rep_sg.status_buffer_generation_matched is False
        rt.retire(h_sg)

        # 4. Eager launch block_dim mismatch (eager=1 vs candidate block_dim=4) caught!
        h_bd = rt.prepare(
            cand_bad_bdim,
            elf_bytes=elf(24, metadata=cand_bad_bdim.symbol_mapping.metadata_section_names),
            abi=ABI,
            build_key=digest(b"r202-bd"),
            **_PREP_HBM_COSTS,
        )
        rep_bd = rt.validate(h_bd, _CASES)
        assert not rep_bd.passed
        assert rep_bd.launch_geometry_matched is False
        rt.retire(h_bd)
    finally:
        rt.close_all()


@pytest.mark.tier0
def test_r2_10_candidate_rename_invariant_flag_order_sensitive_and_post_compile_edit_ignored(tmp_path: Path) -> None:
    """R2-10: renaming candidate_id keeps identical digest; flag order changes digest; post-compile edits are ignored."""
    src, abi_file = _write_source_and_abi(tmp_path)
    orig_src_bytes = src.read_bytes()
    orig_src_sha = hashlib.sha256(orig_src_bytes).hexdigest()

    cand_a = JitCandidateSpec(
        candidate_id="A",
        logical_entry="mix_epilogue",
        template_id="gemm_epilogue_v1",
        specialization_params=(("BK", "64"), ("BM", "64"), ("BN", "64")),
        source_path=str(src),
        abi_path=str(abi_file),
        sku="Ascend950DT_9582",
        is_mix=True,
        estimated_hbm_bytes=1024 * 1024,
        defines=("MINDIE_SCALE=2", "MINDIE_BIAS=1"),
        flags=("-O2", "-ffast-math"),
    )
    cand_a_renamed = JitCandidateSpec(
        candidate_id="A_renamed_label",
        logical_entry="mix_epilogue",
        template_id="gemm_epilogue_v1",
        specialization_params=(("BK", "64"), ("BM", "64"), ("BN", "64")),
        source_path=str(src),
        abi_path=str(abi_file),
        sku="Ascend950DT_9582",
        is_mix=True,
        estimated_hbm_bytes=1024 * 1024,
        defines=("MINDIE_SCALE=2", "MINDIE_BIAS=1"),
        flags=("-O2", "-ffast-math"),
    )
    cand_a_swapped_flags = JitCandidateSpec(
        candidate_id="A",
        logical_entry="mix_epilogue",
        template_id="gemm_epilogue_v1",
        specialization_params=(("BK", "64"), ("BM", "64"), ("BN", "64")),
        source_path=str(src),
        abi_path=str(abi_file),
        sku="Ascend950DT_9582",
        is_mix=True,
        estimated_hbm_bytes=1024 * 1024,
        defines=("MINDIE_SCALE=2", "MINDIE_BIAS=1"),
        flags=("-ffast-math", "-O2"),
    )

    comp = _DeterministicRealElfCompiler(tmp_path, {"A": 11, "A_renamed_label": 11})
    art_a = comp.compile_candidate(cand_a, sdk="cann-9.3.0", cache_root=tmp_path / "c1", timeout_s=10.0)
    art_r = comp.compile_candidate(cand_a_renamed, sdk="cann-9.3.0", cache_root=tmp_path / "c2", timeout_s=10.0)
    art_f = comp.compile_candidate(cand_a_swapped_flags, sdk="cann-9.3.0", cache_root=tmp_path / "c3", timeout_s=10.0)

    def _mk_plan(sid: str, cand: JitCandidateSpec) -> JitSessionPlan:
        return JitSessionPlan(
            session_id=sid,
            sku="Ascend950DT_9582",
            worker_id=f"w-{sid}",
            device_id=0,
            role=Role.MAIN,
            phase="decode",
            region="gemm_epilogue",
            bucket=96,
            hbm_budget_bytes=64 * 1024 * 1024,
            cache_root=str(tmp_path / f"cache_{sid}"),
            sdk="cann-9.3.0",
            candidates=(cand,),
            sequence=(cand.candidate_id,),
            **_PLAN_HBM_COSTS,
        )

    ss_a = build_jit_specialized_source_set(_mk_plan("r210-a", cand_a), [(cand_a, art_a)])
    ss_r = build_jit_specialized_source_set(_mk_plan("r210-r", cand_a_renamed), [(cand_a_renamed, art_r)])
    ss_f = build_jit_specialized_source_set(_mk_plan("r210-f", cand_a_swapped_flags), [(cand_a_swapped_flags, art_f)])

    # 1. Renaming candidate_id MUST NOT change compile_inputs_sha256 or effective_source_digest!
    assert ss_a.compile_inputs_sha256 == ss_r.compile_inputs_sha256
    assert ss_a.effective_source_digest == ss_r.effective_source_digest

    # 2. Reordering compiler flags MUST change compile_inputs_sha256 and effective_source_digest!
    assert ss_a.compile_inputs_sha256 != ss_f.compile_inputs_sha256
    assert ss_a.effective_source_digest != ss_f.effective_source_digest

    # 3. Post-compile disk mutation MUST NOT alter the compile-time source snapshot in run_jit_session!
    class _MutateAfterCompileBackend(ControlledElfBackend):
        def load_image(self, **kwargs: object) -> LoadedNativeHandle:
            # Mutate the source file on disk AFTER compilation completed!
            src.write_text('#include "tile_params.hpp"\n// MUTATED POST-COMPILE\n', encoding="utf-8", newline="\n")
            return super().load_image(**kwargs)  # type: ignore[arg-type]

    phys_a = cand_a.symbol_mapping.physical_entry
    rep = run_jit_session(
        _mk_plan("r210-mut", cand_a),
        backend=_MutateAfterCompileBackend(kernel_fns={phys_a: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11}),
        validation_cases=_CASES,
    )
    assert rep.passed and rep.specialized_source_set is not None
    by_name = {Path(e.logical_path).name: e.content_sha256 for e in rep.specialized_source_set.entries}
    assert by_name["kernel.asc"] == orig_src_sha
    assert by_name["kernel.asc"] != hashlib.sha256(src.read_bytes()).hexdigest()


@pytest.mark.tier0
def test_r2_17_concurrent_two_thread_graph_slot_serialization_no_buffer_corruption(tmp_path: Path) -> None:
    """R2-17: concurrent 2-thread leases on the SAME captured graph serialize populate->replay->read with zero corruption."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    phys_a = cand_a.symbol_mapping.physical_entry
    elf_a = elf(11, metadata=cand_a.symbol_mapping.metadata_section_names)

    def _slow_kernel(inputs: Sequence[float], out: list[float], _ro: list[float], _stride: str) -> int:
        # Hold shared slot buffers briefly so unlocked concurrent threads would interleave and corrupt output!
        time.sleep(0.015)
        for idx, val in enumerate(inputs):
            out[idx] = float(val) * 2.0 + 1.0
        return 0

    backend = ControlledElfBackend(kernel_fns={phys_a: _slow_kernel})
    rt = JitRuntime(
        worker=Worker("r217", "r0", "w-r217", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache_r217",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=backend,
        default_selection_key=ActiveSelectionKey("w-r217", "gemm", Role.MAIN, "decode", 96, 0),
    )
    try:
        h_a = rt.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=digest(b"r217-a"), capture_graph=True, **_PREP_HBM_COSTS)
        assert rt.validate(h_a, _CASES).passed
        rt.activate(h_a, expected_epoch=0, effective_step=1)
        assert h_a.graph_handle is not None
        graph_gen = h_a.graph_handle.graph_generation

        lease1 = rt.acquire(1)
        lease2 = rt.acquire(2)
        in1 = (1.0, 2.0, 3.0, 4.0)
        in2 = (10.0, 20.0, 30.0, 40.0)
        start_barrier = threading.Barrier(2)
        results: dict[int, list[float]] = {}
        errors: list[BaseException] = []

        def _worker(idx: int, lease: StepExecutionLease, vals: tuple[float, ...]) -> None:
            try:
                start_barrier.wait(timeout=5.0)
                out_vals, _ = rt.execute_leased_step(lease, inputs=vals)
                results[idx] = out_vals
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_worker, args=(1, lease1, in1))
        t2 = threading.Thread(target=_worker, args=(2, lease2, in2))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        rt.release_step(lease1)
        rt.release_step(lease2)

        assert not errors, f"unexpected concurrent errors: {errors}"
        assert results[1] == [3.0, 5.0, 7.0, 9.0]
        assert results[2] == [21.0, 41.0, 61.0, 81.0]
        assert backend.graph_slot_max_concurrency(graph_gen) == 1
    finally:
        rt.close_all()


@pytest.mark.tier0
def test_r2_21_abba_symmetric_timing_boundaries_no_release_sync_and_device_vs_host_separation(tmp_path: Path) -> None:
    """R2-21: release_step() sync is excluded from ALL 4 AB/BA arms; device & host latencies reported independently."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)
    phys_a, phys_b = cand_a.symbol_mapping.physical_entry, cand_b.symbol_mapping.physical_entry

    class _SlowReleaseBackend(ControlledElfBackend):
        def record_stream_event(self, stream_id: int) -> StreamCompletionEvent:
            # 35ms release synchronization delay MUST NOT contaminate baseline OR candidate arm timings!
            time.sleep(0.035)
            return super().record_stream_event(stream_id)

    plan = JitSessionPlan(
        session_id="r221-abba-sym",
        sku="Ascend950DT_9582",
        worker_id="w-r221",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_r221"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b),
        sequence=("A", "B"),
        **_PLAN_HBM_COSTS,
    )
    rep = run_jit_session(
        plan,
        backend=_SlowReleaseBackend(kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
    )
    assert rep.passed
    abba = rep.swaps[1].paired_abba
    assert abba is not None and abba.pair_valid is True
    assert abba.profiler_instrumented is False
    # None of the 4 arms may include the 35ms release_step() sync!
    assert abba.order_ab_baseline_ms < 25.0
    assert abba.order_ab_candidate_ms < 25.0
    assert abba.order_ba_candidate_ms < 25.0
    assert abba.order_ba_baseline_ms < 25.0
    # Device execution latency and host orchestration latency are reported independently on every arm!
    for dev_ms, host_ms in (
        (abba.order_ab_baseline_device_ms, abba.order_ab_baseline_host_ms),
        (abba.order_ab_candidate_device_ms, abba.order_ab_candidate_host_ms),
        (abba.order_ba_candidate_device_ms, abba.order_ba_candidate_host_ms),
        (abba.order_ba_baseline_device_ms, abba.order_ba_baseline_host_ms),
    ):
        assert dev_ms is not None and dev_ms > 0.0
        assert host_ms is not None and host_ms >= 0.0


@pytest.mark.tier0
def test_r2_22_unexpected_negative_pass_blocked_before_activation_and_immutable_append_only_ledger(
    tmp_path: Path,
) -> None:
    """R2-22: expect_validation_failure=True passing unexpectedly never activates; benefit ledger is append-only immutable."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_neg_pass = _make_candidate("B_neg_pass", src, abi_file, bm=96, bn=64, bk=64, expect_validation_failure=True)
    phys_a = cand_a.symbol_mapping.physical_entry
    phys_neg = cand_neg_pass.symbol_mapping.physical_entry

    executed_steps: list[str] = []

    class _SpyBackend(ControlledElfBackend):
        def execute_step(self, handle, graph, *, stream_id: int, inputs: Sequence[float]):  # type: ignore[no-untyped-def]
            executed_steps.append(handle.physical_entry)
            return super().execute_step(handle, graph, stream_id=stream_id, inputs=inputs)

    plan_neg = JitSessionPlan(
        session_id="r222-neg-pass",
        sku="Ascend950DT_9582",
        worker_id="w-r222-neg",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_neg"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_neg_pass),
        sequence=("A", "B_neg_pass"),
        **_PLAN_HBM_COSTS,
    )
    rep_neg = run_jit_session(
        plan_neg,
        backend=_SpyBackend(kernel_fns={phys_a: _good_kernel, phys_neg: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B_neg_pass": 14}),
        validation_cases=_CASES,
    )
    assert not rep_neg.passed
    sw_neg = rep_neg.swaps[1]
    assert sw_neg.published is False
    assert sw_neg.admitted_to_benefit_ledger is False
    assert sw_neg.baseline_intact is True
    assert sw_neg.error_code == "EXPECTED_VALIDATION_FAILURE_UNEXPECTEDLY_PASSED"
    # B_neg_pass MUST NEVER execute any live step (blocked BEFORE activation)!
    assert phys_neg not in executed_steps

    # Part 2: Reusing exact same session_id on same cache_root appends immutable rows without overwriting!
    shared_cache = tmp_path / "shared_ledger_cache"
    plan_dup = JitSessionPlan(
        session_id="r222-reused-session-id",
        sku="Ascend950DT_9582",
        worker_id="w-r222-dup",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(shared_cache),
        sdk="cann-9.3.0",
        candidates=(cand_a,),
        sequence=("A",),
        **_PLAN_HBM_COSTS,
    )
    rep1 = run_jit_session(
        plan_dup,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11}),
        validation_cases=_CASES,
    )
    rep2 = run_jit_session(
        plan_dup,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11}),
        validation_cases=_CASES,
    )
    assert rep1.passed and rep2.passed
    db_path = shared_cache / "jit-benefit-ledger.sqlite3"
    conn = open_database(db_path, policy=SqlitePolicy(readonly=False))
    assert conn is not None
    try:
        rows = conn.execute(
            "SELECT admission_id, invocation_id, session_id, candidate_id FROM jit_benefit_admissions"
        ).fetchall()
        assert len(rows) == 2
        assert len({r[0] for r in rows}) == 2
        assert len({r[1] for r in rows}) == 2
        # SQLite immutability triggers forbid UPDATE and DELETE!
        with pytest.raises(sqlite3.IntegrityError, match="append-only immutable"):
            conn.execute("UPDATE jit_benefit_admissions SET candidate_id = 'TAMPERED'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only immutable"):
            conn.execute("DELETE FROM jit_benefit_admissions")
    finally:
        conn.close()


@pytest.mark.tier0
def test_r2_23_preflight_invocation_key_and_exception_safe_post_dispatch_no_stranded_executing_lease(
    tmp_path: Path,
) -> None:
    """R2-23: invalid InvocationKey fields fail BEFORE backend; post-dispatch Dispatch error never strands EXECUTING lease."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    phys_a = cand_a.symbol_mapping.physical_entry
    elf_a = elf(11, metadata=cand_a.symbol_mapping.metadata_section_names)

    class _BadDispatchOutcomeBackend(ControlledElfBackend):
        def __init__(self) -> None:
            super().__init__(kernel_fns={phys_a: _good_kernel})
            self.step_calls = 0
            self.corrupt_next_stream_id = False

        def execute_step(self, handle, graph, *, stream_id: int, inputs: Sequence[float]):  # type: ignore[no-untyped-def]
            self.step_calls += 1
            out, outcome = super().execute_step(handle, graph, stream_id=stream_id, inputs=inputs)
            if self.corrupt_next_stream_id:
                self.corrupt_next_stream_id = False
                outcome = replace(outcome, stream_id=-1)
            return out, outcome

    backend = _BadDispatchOutcomeBackend()
    rt = JitRuntime(
        worker=Worker("r223", "r0", "w-r223", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache_r223",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=backend,
        default_selection_key=ActiveSelectionKey("w-r223", "gemm", Role.MAIN, "decode", 96, 0),
    )
    try:
        h_a = rt.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=digest(b"r223-a"), **_PREP_HBM_COSTS)
        assert rt.validate(h_a, _CASES).passed
        rt.activate(h_a, expected_epoch=0, effective_step=1)

        # 1. Invalid layer=-1 fails BEFORE calling backend; lease stays releasable!
        lease1 = rt.acquire(1)
        with pytest.raises(ValueError):
            rt.execute_leased_step(lease1, inputs=_CASES[0].inputs, layer=-1)
        assert backend.step_calls == 0
        rt.release_step(lease1)

        # 2. Post-submission Dispatch construction error (stream_id=-1) MUST NOT strand lease in EXECUTING!
        lease2 = rt.acquire(2)
        backend.corrupt_next_stream_id = True
        with pytest.raises(ValueError):
            rt.execute_leased_step(lease2, inputs=_CASES[0].inputs, commit=True)
        assert backend.step_calls == 1
        # Lease transitions cleanly (NOT stuck in EXECUTING), release_step succeeds, and step 2 stays committed!
        rt.release_step(lease2)
        assert rt.lease_state(lease2.lease_id) is None
        with pytest.raises(RuntimeError, match="already committed"):
            rt.acquire(2)
    finally:
        rt.close_all()
        assert all(rc == 0 for _, rc in rt.live_refcounts())


@pytest.mark.tier0
def test_r2_24_concurrent_transient_hbm_reservation_and_zero_unset_cost_rejection(tmp_path: Path) -> None:
    """R2-24: concurrent prepare() reserves transient shadow+capture bytes; zero/unset production costs fail closed."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = JitCandidateSpec(
        candidate_id="A",
        logical_entry="mix_epilogue",
        template_id="gemm_epilogue_v1",
        specialization_params=(("BK", "64"), ("BM", "64"), ("BN", "64")),
        source_path=str(src),
        abi_path=str(abi_file),
        sku="Ascend950DT_9582",
        is_mix=True,
        block_dim=4,
        estimated_hbm_bytes=4096,
        workspace_bytes=0,
    )
    cand_b = JitCandidateSpec(
        candidate_id="B",
        logical_entry="mix_epilogue",
        template_id="gemm_epilogue_v1",
        specialization_params=(("BK", "64"), ("BM", "128"), ("BN", "64")),
        source_path=str(src),
        abi_path=str(abi_file),
        sku="Ascend950DT_9582",
        is_mix=True,
        block_dim=4,
        estimated_hbm_bytes=4096,
        workspace_bytes=0,
    )
    phys_a, phys_b = cand_a.symbol_mapping.physical_entry, cand_b.symbol_mapping.physical_entry
    elf_a = elf(11, metadata=cand_a.symbol_mapping.metadata_section_names)
    elf_b = elf(18, metadata=cand_b.symbol_mapping.metadata_section_names)

    load_entered = threading.Event()
    load_continue = threading.Event()

    class _PausingLoadBackend(ControlledElfBackend):
        def load_image(self, **kwargs: object) -> LoadedNativeHandle:
            if kwargs.get("physical_entry") == phys_a:
                load_entered.set()
                assert load_continue.wait(timeout=5.0)
            return super().load_image(**kwargs)  # type: ignore[arg-type]

    # Sharp boundary proof (budget = 12 KiB = 12288 B, baseline = 1024 B):
    # Each candidate needs resident (4096 + 0 ws + 512 graph_pool = 4608 B) + transient (1024 shadow + 1024 cap_tmp = 2048 B) = 6656 B.
    # - Single A: 1024 + 6656 = 7680 <= 12288 (fits).
    # - Concurrent A + B WITHOUT transient reservation would see 1024 + 4608 + 6656 = 12288 <= 12288 (false pass!).
    # - Concurrent A + B WITH transient reservation sees 1024 + 6656 + 6656 = 14336 > 12288 (rejected!).
    # - After A finishes capture & validation (transient released to 0), B sees 1024 + 4608 + 6656 = 12288 <= 12288 (fits!).
    rt = JitRuntime(
        worker=Worker("r224", "r0", "w-r224", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "cache_r224",
        hbm_budget_bytes=12 * 1024,
        backend=_PausingLoadBackend(kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel}),
        default_selection_key=ActiveSelectionKey("w-r224", "gemm", Role.MAIN, "decode", 96, 0),
    )
    try:
        # 1. Zero or unset production cost fields MUST fail closed on admission!
        with pytest.raises(ValueError, match="production HBM admission"):
            rt.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=digest(b"r224-unset"))
        with pytest.raises(ValueError, match="rejects zero or non-positive"):
            rt.prepare(
                cand_a,
                elf_bytes=elf_a,
                abi=ABI,
                build_key=digest(b"r224-zero"),
                current_used_hbm_bytes=0,
                graph_pool_bytes=512,
                shadow_state_bytes=1024,
                capture_temp_bytes=1024,
            )

        # 2. Concurrent preparation accounts for full transient shadow + capture_temp bytes!
        t1_res: list[object] = []

        def _prep_a() -> None:
            h = rt.prepare(
                cand_a,
                elf_bytes=elf_a,
                abi=ABI,
                build_key=digest(b"r224-a"),
                current_used_hbm_bytes=1024,
                graph_pool_bytes=512,
                shadow_state_bytes=1024,
                capture_temp_bytes=1024,
                capture_graph=True,
            )
            t1_res.append(h)

        t1 = threading.Thread(target=_prep_a)
        t1.start()
        assert load_entered.wait(timeout=5.0)
        try:
            with pytest.raises(MemoryError, match="dual-residency HBM peak"):
                rt.prepare(
                    cand_b,
                    elf_bytes=elf_b,
                    abi=ABI,
                    build_key=digest(b"r224-b"),
                    current_used_hbm_bytes=1024,
                    graph_pool_bytes=512,
                    shadow_state_bytes=1024,
                    capture_temp_bytes=1024,
                    capture_graph=True,
                )
        finally:
            load_continue.set()
            t1.join(timeout=5.0)
        assert len(t1_res) == 1
        h_a = t1_res[0]
        # While A still holds pending_shadow_state_bytes (1024 B) before validate(), B STILL exceeds 12 KiB (13312 > 12288)!
        assert h_a.pending_capture_temp_bytes == 0  # type: ignore[attr-defined]
        assert h_a.pending_shadow_state_bytes == 1024  # type: ignore[attr-defined]
        with pytest.raises(MemoryError, match="dual-residency HBM peak"):
            rt.prepare(
                cand_b,
                elf_bytes=elf_b,
                abi=ABI,
                build_key=digest(b"r224-b-preval"),
                current_used_hbm_bytes=1024,
                graph_pool_bytes=512,
                shadow_state_bytes=1024,
                capture_temp_bytes=1024,
                capture_graph=True,
            )
        # Once A finishes validate(), its transient shadow bytes drop to 0 and B now fits cleanly (12288 <= 12288)!
        assert rt.validate(h_a, _CASES).passed  # type: ignore[arg-type]
        assert h_a.pending_shadow_state_bytes == 0  # type: ignore[attr-defined]
        h_b = rt.prepare(
            cand_b,
            elf_bytes=elf_b,
            abi=ABI,
            build_key=digest(b"r224-b-postval"),
            current_used_hbm_bytes=1024,
            graph_pool_bytes=512,
            shadow_state_bytes=1024,
            capture_temp_bytes=1024,
            capture_graph=True,
        )
        assert rt.validate(h_b, _CASES).passed
    finally:
        rt.close_all()


@pytest.mark.tier0
def test_r2_33_jit_session_post_compile_resource_gate_rejects_incomplete_or_ub_overflow(tmp_path: Path) -> None:
    """R2-33: production run_jit_session blocks missing/partial/overflow compiler resources before publication."""
    src, abi_file = _write_source_and_abi(tmp_path)
    prob_path = tmp_path / "problem_r233.json"
    prob_path.write_text(
        json.dumps(
            {
                "schema": "mindie-tile-problem/1",
                "sku": "Ascend950DT_9582",
                "available_aic": 32,
                "available_aiv": 64,
                "role": "main",
                "phase": "decode",
                "region": "mlp_up_proj",
                "shape_bucket": 96,
                "m": 96,
                "n": 256,
                "k": 512,
                "max_m": 96,
                "max_n": 256,
                "max_k": 512,
                "dtype_a": "bf16",
                "dtype_b": "bf16",
                "dtype_out": "bf16",
                "epilogue": "silu",
            }
        ),
        encoding="utf-8",
    )
    solved = solve_tile_problem(load_tile_problem(prob_path), top_k=1)
    tc = solved.candidates[0]
    tile_map = {tc.candidate_id: tc}

    # Verify real compiler resource log parser extracts all 5 arenas accurately.
    parsed = parse_compiler_resource_usage(
        "note: L1 usage = 65536 bytes, L0A usage = 16384 bytes, L0B usage = 16384 bytes, "
        "L0C usage = 32768 bytes, UB usage = 24576 bytes\n"
    )
    assert dict(parsed) == {
        "L0A": 16384,
        "L0B": 16384,
        "L0C": 32768,
        "L1": 65536,
        "UB": 24576,
    }

    cand = JitCandidateSpec(
        candidate_id="A_tiled",
        logical_entry="mix_epilogue",
        template_id="gemm_epilogue_v1",
        specialization_params=(("BK", str(tc.bk)), ("BM", str(tc.bm)), ("BN", str(tc.bn))),
        source_path=str(src),
        abi_path=str(abi_file),
        sku="Ascend950DT_9582",
        is_mix=True,
        estimated_hbm_bytes=1024 * 1024,
        tile_candidate_id=tc.candidate_id,
    )
    phys = cand.symbol_mapping.physical_entry

    class _ResourceCompiler(_DeterministicRealElfCompiler):
        def __init__(self, res_bytes: tuple[tuple[str, int], ...]) -> None:
            super().__init__(tmp_path, {"A_tiled": 11})
            self._res_bytes = res_bytes

        def compile_candidate(self, candidate: JitCandidateSpec, *, sdk: str, cache_root: Path, timeout_s: float) -> CompiledCandidateArtifact:
            base = super().compile_candidate(candidate, sdk=sdk, cache_root=cache_root, timeout_s=timeout_s)
            return replace(
                base,
                compiler_resources_bytes=self._res_bytes,
                tile_candidate_id=candidate.tile_candidate_id or "",
            )

    def _run_with_res(tag: str, res_bytes: tuple[tuple[str, int], ...]) -> JitSessionReport:
        plan = JitSessionPlan(
            session_id=f"r233-{tag}",
            sku="Ascend950DT_9582",
            worker_id=f"w-r233-{tag}",
            device_id=0,
            role=Role.MAIN,
            phase="decode",
            region="mlp_up_proj",
            bucket=96,
            hbm_budget_bytes=64 * 1024 * 1024,
            cache_root=str(tmp_path / f"cache_{tag}"),
            sdk="cann-9.3.0",
            candidates=(cand,),
            sequence=("A_tiled",),
            **_PLAN_HBM_COSTS,
        )
        return run_jit_session(
            plan,
            backend=ControlledElfBackend(kernel_fns={phys: _good_kernel}),
            compiler=_ResourceCompiler(res_bytes),
            validation_cases=_CASES,
            tile_candidates_by_id=tile_map,
        )

    # (a) Missing compiler measurements -> blocked before publication!
    rep_none = _run_with_res("none", ())
    assert not rep_none.passed
    assert rep_none.swaps[0].published is False
    assert rep_none.swaps[0].error_code == "POST_COMPILE_RESOURCE_CHECK_FAILED"

    # (b) Incomplete single-arena measurement -> blocked before publication!
    rep_partial = _run_with_res("partial", (("L0A", 16384),))
    assert not rep_partial.passed
    assert rep_partial.swaps[0].published is False
    assert rep_partial.swaps[0].error_code == "POST_COMPILE_RESOURCE_CHECK_FAILED"

    # (c) Complete 5-arena measurement with UB overflow -> blocked before publication!
    ub_overflow = tuple(
        (p.memory.value, 512 * 1024 if p.memory is Memory.UB else int(p.required_bytes))
        for p in sorted(tc.peaks, key=lambda x: x.memory.value)
    )
    rep_ub = _run_with_res("ub_overflow", ub_overflow)
    assert not rep_ub.passed
    assert rep_ub.swaps[0].published is False
    assert rep_ub.swaps[0].error_code == "POST_COMPILE_RESOURCE_CHECK_FAILED"
    assert rep_ub.swaps[0].resource_check is not None and rep_ub.swaps[0].resource_check.verified is False

    # (d) Complete 5-arena measurement within capacity -> published & post_compile_verified!
    valid_5 = tuple((p.memory.value, int(p.required_bytes)) for p in sorted(tc.peaks, key=lambda x: x.memory.value))
    rep_ok = _run_with_res("ok", valid_5)
    assert rep_ok.passed
    assert rep_ok.swaps[0].published is True
    assert rep_ok.swaps[0].resource_check is not None
    assert rep_ok.swaps[0].resource_check.mode == "post_compile_verified"
    assert rep_ok.swaps[0].resource_check.verified is True

    # (e) Serialized ResourcePlan path on candidate (no tile_candidates_by_id dict) also enforces 5-arena gate!
    rplan_file = tmp_path / "cand_r233.resource_plan.json"
    rplan_file.write_bytes(KERNEL_CODEC.dumps(tc.resource_plan))
    cand_rplan = replace(cand, resource_plan_path=str(rplan_file))
    plan_rplan = JitSessionPlan(
        session_id="r233-rplan",
        sku="Ascend950DT_9582",
        worker_id="w-r233-rplan",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="mlp_up_proj",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_rplan"),
        sdk="cann-9.3.0",
        candidates=(cand_rplan,),
        sequence=("A_tiled",),
        **_PLAN_HBM_COSTS,
    )
    rep_rplan_bad = run_jit_session(
        plan_rplan,
        backend=ControlledElfBackend(kernel_fns={phys: _good_kernel}),
        compiler=_ResourceCompiler(ub_overflow),
        validation_cases=_CASES,
    )
    assert not rep_rplan_bad.passed
    assert rep_rplan_bad.swaps[0].error_code == "POST_COMPILE_RESOURCE_CHECK_FAILED"
    rep_rplan_ok = run_jit_session(
        plan_rplan,
        backend=ControlledElfBackend(kernel_fns={phys: _good_kernel}),
        compiler=_ResourceCompiler(valid_5),
        validation_cases=_CASES,
    )
    assert rep_rplan_ok.passed and rep_rplan_ok.swaps[0].resource_check is not None
    assert rep_rplan_ok.swaps[0].resource_check.verified is True

    # (f) CLI path (`tile_candidates_by_id=None`) with `tile_candidate_id` set and no `resource_plan_path` MUST fail closed!
    plan_cli_unpaired = JitSessionPlan(
        session_id="r233-cli-unpaired",
        sku="Ascend950DT_9582",
        worker_id="w-r233-cli-unpaired",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="mlp_up_proj",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_cli_unpaired"),
        sdk="cann-9.3.0",
        candidates=(cand,),
        sequence=("A_tiled",),
        **_PLAN_HBM_COSTS,
    )
    rep_cli_unpaired = run_jit_session(
        plan_cli_unpaired,
        backend=ControlledElfBackend(kernel_fns={phys: _good_kernel}),
        compiler=_ResourceCompiler(valid_5),
        validation_cases=_CASES,
        tile_candidates_by_id=None,
    )
    assert not rep_cli_unpaired.passed
    assert rep_cli_unpaired.swaps[0].published is False
    assert rep_cli_unpaired.swaps[0].error_code == "POST_COMPILE_RESOURCE_CHECK_FAILED"

    # (g) Empty `compiled.tile_candidate_id=""` when candidate declares `tile_candidate_id` MUST fail closed!
    class _EmptyReceiptIdCompiler(_ResourceCompiler):
        def compile_candidate(self, candidate: JitCandidateSpec, *, sdk: str, cache_root: Path, timeout_s: float) -> CompiledCandidateArtifact:
            base = super().compile_candidate(candidate, sdk=sdk, cache_root=cache_root, timeout_s=timeout_s)
            return replace(base, tile_candidate_id="")

    plan_empty_cid = JitSessionPlan(
        session_id="r233-empty-receipt-cid",
        sku="Ascend950DT_9582",
        worker_id="w-r233-empty-cid",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="mlp_up_proj",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_empty_cid"),
        sdk="cann-9.3.0",
        candidates=(cand,),
        sequence=("A_tiled",),
        **_PLAN_HBM_COSTS,
    )
    rep_empty_cid = run_jit_session(
        plan_empty_cid,
        backend=ControlledElfBackend(kernel_fns={phys: _good_kernel}),
        compiler=_EmptyReceiptIdCompiler(valid_5),
        validation_cases=_CASES,
        tile_candidates_by_id=tile_map,
    )
    assert not rep_empty_cid.passed
    assert rep_empty_cid.swaps[0].published is False
    assert rep_empty_cid.swaps[0].error_code == "POST_COMPILE_RESOURCE_CHECK_FAILED"

    # (h) Tier-1 build cache persists artifact-bound `resources.json` across cache hits and rejects tampering/drift!
    cache_dir = tmp_path / "build_cache_r233"
    cache_dir.mkdir(mode=0o700)
    raw_elf = elf(11, metadata=cand.symbol_mapping.metadata_section_names)
    art_key = digest(b"r233-cache-key")
    art_obj = BuildArtifact(
        build_key=art_key,
        artifact_sha256=hashlib.sha256(raw_elf).hexdigest(),
        entries=(phys,),
        abi=ABI,
        mode=BuildMode.RELEASE,
        purpose=BuildPurpose.RELEASE,
        sku="Ascend950DT_9582",
    )
    stage1 = cache_dir / ".stage-r233-1"
    stage1.mkdir(mode=0o700)
    (stage1 / "kernel.elf").write_bytes(raw_elf)
    (stage1 / "manifest.json").write_bytes(KERNEL_CODEC.dumps(art_obj))
    write_build_resources(stage1, art_obj, valid_5, tile_candidate_id=tc.candidate_id)
    pub1 = publish(stage1, cache_dir, art_obj, tile_candidate_id=tc.candidate_id, compiler_resources_bytes=valid_5)
    assert not pub1.cache_hit
    assert pub1.compiler_resources_bytes == valid_5
    assert read_artifact(pub1.directory, art_key) == art_obj
    assert read_verified_build_resources(pub1.directory, art_obj) == valid_5

    # Warm publication race restores exact verified resources on cache hit
    stage2 = cache_dir / ".stage-r233-2"
    stage2.mkdir(mode=0o700)
    (stage2 / "kernel.elf").write_bytes(raw_elf)
    (stage2 / "manifest.json").write_bytes(KERNEL_CODEC.dumps(art_obj))
    write_build_resources(stage2, art_obj, valid_5, tile_candidate_id=tc.candidate_id)
    pub2 = publish(stage2, cache_dir, art_obj, tile_candidate_id=tc.candidate_id, compiler_resources_bytes=valid_5)
    assert pub2.cache_hit is True
    assert pub2.compiler_resources_bytes == valid_5

    # Conflicting resources during race fails closed as non-deterministic
    stage3 = cache_dir / ".stage-r233-3"
    stage3.mkdir(mode=0o700)
    (stage3 / "kernel.elf").write_bytes(raw_elf)
    (stage3 / "manifest.json").write_bytes(KERNEL_CODEC.dumps(art_obj))
    write_build_resources(stage3, art_obj, ub_overflow, tile_candidate_id=tc.candidate_id)
    with pytest.raises(ValueError, match="non-deterministic build resources"):
        publish(stage3, cache_dir, art_obj, tile_candidate_id=tc.candidate_id, compiler_resources_bytes=ub_overflow)

    # Tampering artifact_sha256 inside cached `resources.json` fails closed in read_artifact!
    res_file = pub1.directory / BUILD_RESOURCES_FILENAME
    tampered = json.loads(res_file.read_text(encoding="utf-8"))
    tampered["artifact_sha256"] = digest(b"tampered-sha")
    res_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact_sha256 mismatch"):
        read_artifact(pub1.directory, art_key)


@pytest.mark.tier0
def test_r2_35_monotonic_deadline_propagated_across_all_stages_and_cleanup_separated(tmp_path: Path) -> None:
    """R2-35: one monotonic deadline bounds capture/validate/paired stages; timeout fails session while cleanup completes."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_b = _make_candidate("B", src, abi_file, bm=128, bn=64, bk=64)
    phys_a, phys_b = cand_a.symbol_mapping.physical_entry, cand_b.symbol_mapping.physical_entry

    class _SlowValidateBackend(ControlledElfBackend):
        def capture_graph(self, handle: LoadedNativeHandle, **kwargs: object) -> CapturedGraphHandle:
            if handle.physical_entry == phys_b:
                time.sleep(0.12)
            return super().capture_graph(handle, **kwargs)  # type: ignore[arg-type]

    plan = JitSessionPlan(
        session_id="r235-deadline",
        sku="Ascend950DT_9582",
        worker_id="w-r235",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "cache_r235"),
        sdk="cann-9.3.0",
        candidates=(cand_a, cand_b),
        sequence=("A", "B"),
        max_session_seconds=0.06,
        **_PLAN_HBM_COSTS,
    )
    rep = run_jit_session(
        plan,
        backend=_SlowValidateBackend(kernel_fns={phys_a: _good_kernel, phys_b: _good_kernel}),
        compiler=_DeterministicRealElfCompiler(tmp_path, {"A": 11, "B": 18}),
        validation_cases=_CASES,
    )
    assert not rep.passed
    assert any(sw.error_code in ("STAGE_TIMEOUT", "SESSION_TIMEOUT", "COMPILE_TIMEOUT") for sw in rep.swaps)
    assert sum(s.timeout_count for s in rep.latency_summaries) >= 1
    # Cleanup duration is measured independently of measured_work_ms and drains all refcounts to 0!
    assert rep.measured_work_ms is not None and rep.measured_work_ms >= 0.0
    assert rep.cleanup_duration_ms is not None and rep.cleanup_duration_ms >= 0.0
    assert all(rc == 0 for _, rc in rep.live_refcounts_at_exit)


@pytest.mark.tier0
def test_r2_36_serving_worker_jit_adapter_startup_duplicate_dispatch_and_shutdown(tmp_path: Path) -> None:
    """R2-36: ServingWorkerJitAdapter enforces startup, duplicate rejection, validated activation, dispatch & owning shutdown."""
    src, abi_file = _write_source_and_abi(tmp_path)
    cand_a = _make_candidate("A", src, abi_file, bm=64, bn=64, bk=64)
    cand_diag = _make_candidate("B_diag", src, abi_file, bm=96, bn=64, bk=64, purpose="debug_trace")
    phys_a = cand_a.symbol_mapping.physical_entry
    phys_diag = cand_diag.symbol_mapping.physical_entry
    elf_a = elf(11, metadata=cand_a.symbol_mapping.metadata_section_names)
    elf_diag = elf(14, metadata=cand_diag.symbol_mapping.metadata_section_names)

    sel_key = ActiveSelectionKey("w-r236-adapter", "gemm", Role.MAIN, "decode", 96, 0)
    rt1 = JitRuntime(
        worker=Worker("r236-1", "r0", "w-r236-adapter", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "c1",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel, phys_diag: _good_kernel}),
        default_selection_key=sel_key,
    )
    rt2 = JitRuntime(
        worker=Worker("r236-2", "r0", "w-r236-adapter", 0, "ctx0", 0),
        sku="Ascend950DT_9582",
        cache_root=tmp_path / "c2",
        hbm_budget_bytes=64 * 1024 * 1024,
        backend=ControlledElfBackend(kernel_fns={phys_a: _good_kernel}),
        default_selection_key=sel_key,
    )
    adapter1 = ServingWorkerJitAdapter("w-r236-adapter", rt1, default_selection_key=sel_key)
    adapter2 = ServingWorkerJitAdapter("w-r236-adapter", rt2, default_selection_key=sel_key)

    tok1 = adapter1.startup()
    try:
        assert adapter1.is_started and adapter1.registration == tok1
        # Duplicate startup on same adapter or overlapping adapter for same worker_id MUST fail closed!
        with pytest.raises(RuntimeError, match="already started"):
            adapter1.startup()
        with pytest.raises(RuntimeError, match="duplicate active JitRuntime registration"):
            adapter2.startup()

        # Non-release or unvalidated handles rejected by activate_validated!
        h_diag = rt1.prepare(cand_diag, elf_bytes=elf_diag, abi=ABI, build_key=digest(b"r236-diag"), **_PREP_HBM_COSTS)
        assert rt1.validate(h_diag, _CASES).passed
        with pytest.raises(ValueError, match="release"):
            adapter1.activate_validated(h_diag, effective_step=1)
        rt1.retire(h_diag)

        # Validated release handle activates and dispatches steps through the serving adapter!
        h_a = rt1.prepare(cand_a, elf_bytes=elf_a, abi=ABI, build_key=digest(b"r236-a"), **_PREP_HBM_COSTS)
        assert rt1.validate(h_a, _CASES).passed
        sel = adapter1.activate_validated(h_a, effective_step=1)
        assert sel.candidate_id == "A"

        out1, _outcome1 = adapter1.dispatch_step(1, inputs=_CASES[0].inputs)
        assert out1 == list(_CASES[0].expected_outputs)
        with adapter1.step_lease(2) as lease2:
            out2, _ = rt1.execute_leased_step(lease2, inputs=_CASES[1].inputs)
            assert out2 == list(_CASES[1].expected_outputs)
        lease3 = adapter1.acquire_step(3)
        try:
            out3, _ = rt1.execute_leased_step(lease3, inputs=_CASES[0].inputs)
            assert out3 == list(_CASES[0].expected_outputs)
        finally:
            rt1.release_step(lease3)

        # Unstarted foreign adapter cannot unregister adapter1!
        unreg2, log2 = adapter2.shutdown(close_runtime=False)
        assert unreg2 is False and log2 is None
        assert get_worker_jit_runtime("w-r236-adapter") is rt1
    finally:
        unreg1, log1 = adapter1.shutdown(close_runtime=True)
        assert unreg1 is True and log1 is not None
        assert not adapter1.is_started
        assert get_worker_jit_runtime("w-r236-adapter") is None
        assert all(rc == 0 for _, rc in rt1.live_refcounts())
        rt2.close_all()


def test_resolve_physical_device_id_and_nonzero_visible_device_trace_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Logical device 0 under ASCEND_RT_VISIBLE_DEVICES=3 must match CANN physical Device_id=3 traces."""
    from mindie_agent.kernel.target_kit.jit_runtime import (
        resolve_physical_device_id,
        select_profiler_op_summary_csv,
    )

    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    assert resolve_physical_device_id(0) == 0
    assert resolve_physical_device_id(2) == 2

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3")
    assert resolve_physical_device_id(0) == 3

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5")
    assert resolve_physical_device_id(0) == 4
    assert resolve_physical_device_id(1) == 5

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3")
    prof_dir = tmp_path / "prof_dev3" / "ASCEND_PROFILER_OUTPUT"
    prof_dir.mkdir(parents=True, exist_ok=True)
    header = (
        "Model Name,Model ID,Task ID,Stream ID,Infer ID,Op Name,OP Type,Task Type,"
        "Task Start Time(us),Task Duration(us),Task Wait Time(us),Block Dim,Device_id\n"
    )
    row_dev3 = "N/A,4294967295,11,7,0,jit_linear_v_aaa,AI_VECTOR_CORE,AI_VECTOR_CORE,1000.0,12.5,0.0,1,3\n"
    (prof_dir / "op_summary_20261219.csv").write_text(header + row_dev3, encoding="utf-8", newline="\n")

    # Logical expected_device_id=0 rejects physical Device_id=3; resolved physical ID 3 accepts it.
    assert select_profiler_op_summary_csv(tmp_path / "prof_dev3", expected_device_id=0) is None
    picked = select_profiler_op_summary_csv(
        tmp_path / "prof_dev3",
        expected_device_id=resolve_physical_device_id(0),
    )
    assert picked is not None and b"jit_linear_v_aaa" in picked
