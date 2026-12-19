# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Slice 04 veto tests: SKU SSOT, C++ constexpr sync, explicit SKU builds, purpose, tile-solve & TileLang."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.kernel import (
    CANONICAL_SKU_PROFILES,
    CANONICAL_SKUS,
    KERNEL_CODEC,
    Acceptance,
    Access,
    BenchMode,
    Bucket,
    Buffer,
    BuildArtifact,
    BuildMode,
    BuildPurpose,
    Capability,
    GraphBinding,
    IOView,
    KernelBackend,
    Memory,
    Port,
    PromotionVerdict,
    QuantSpec,
    RegionSpec,
    ResourcePlan,
    Role,
    Selector,
    SoftwareAvailabilityReport,
    SolveStatus,
    StepBinding,
    SyncKind,
    SyncUse,
    TargetEnvironmentCapability,
    TileProblem,
    TileSearchConstraints,
    TimingPair,
    TimingRun,
    ToolAvailability,
    ToolProbeStatus,
    VariantSpec,
    require_canonical_sku,
    resolve_exact_sku_profile,
)
from mindie_agent.contracts.reconciliation import ExpectedRegionSpec, RaggedRowGeometryWitness
from mindie_agent.core.outcome import Deadline, ExitCode
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.integrations.kernel_bridge import (
    BuildPaths,
    build_shared_or_ablation_kernel,
    finish_stage,
    verify_kernel,
)
from mindie_agent.kernel.api import eligibility
from mindie_agent.kernel.build import (
    BuildInputs,
    BuildRequest,
    PipeAblationKind,
    SharedLibArtifact,
    SharedLibRequest,
    ablation_request,
    build_key,
    parse_npu_smi_info_output,
    probe_software_availability,
    resolve_build_purpose,
    resolve_executable_sku,
    syntax_precheck,
    validate_sku_build_flags,
)
from mindie_agent.kernel.evaluate import evaluate_universal_bench
from mindie_agent.kernel.model_config import inspect_model
from mindie_agent.kernel.motif_generator import (
    _ARCH_REGISTRY,
    MOTIF_BACKEND_SKU_CAPABILITIES,
    MotifKind,
    generate_motif_project,
    lookup_motif_capability,
)
from mindie_agent.kernel.region_math import Workload
from mindie_agent.kernel.scaffold import build_plan, dropin_manifest_v2
from mindie_agent.kernel.target_kit import (
    NATIVE_SOURCE_NAMES,
    SKU_HARDWARE_CEILINGS,
    native_source_dir,
)
from mindie_agent.kernel.tile_solve import (
    checked_byte_offset_u64,
    cross_check_compiled_resources,
    evaluate_dense_gemm_candidate,
    packed_matrix_bytes,
    packed_row_bytes,
    quant_scale_bytes,
    solve_tile_problem,
    validate_constexpr_params,
    verify_sync_lifecycle,
)

from .records import ABI, SOURCE, artifact, digest, elf, run

REPO_ROOT = Path(__file__).resolve().parents[2]
SKU_SYNC_SCRIPT = REPO_ROOT / "scripts" / "ci" / "check_native_sku_constants.py"


def _load_sku_sync_module():
    spec = importlib.util.spec_from_file_location("check_native_sku_constants_under_test", SKU_SYNC_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.tier0
def test_canonical_sku_ssot_and_projections_have_zero_duplication() -> None:
    """All Python SKU tables project strictly from contracts/kernel.py without double-deducting UB reserve."""
    assert set(CANONICAL_SKU_PROFILES.keys()) == set(CANONICAL_SKUS)
    assert set(_ARCH_REGISTRY.keys()) == set(CANONICAL_SKUS)
    assert set(SKU_HARDWARE_CEILINGS.keys()) == set(CANONICAL_SKUS)
    assert "sku_constants.hpp" in NATIVE_SOURCE_NAMES

    for sku, prof in CANONICAL_SKU_PROFILES.items():
        assert prof.ub_bytes + prof.ub_system_reserve_bytes == prof.ub_physical_bytes
        caps = prof.default_capacities(compiler_reserve_ub=4096)
        ub_cap = next(c for c in caps if c.memory is Memory.UB)
        assert ub_cap.size == prof.ub_bytes
        assert ub_cap.compiler_reserve == 4096  # System reserve is NOT double-counted in compiler_reserve.

        arch = _ARCH_REGISTRY[sku]
        assert (arch.aic_count, arch.aiv_count, arch.ub_bytes, arch.l1_bytes, arch.l0a_bytes, arch.l0b_bytes, arch.l0c_bytes) == (
            prof.aic_count, prof.aiv_count, prof.ub_bytes, prof.l1_bytes, prof.l0a_bytes, prof.l0b_bytes, prof.l0c_bytes
        )
        ceil = SKU_HARDWARE_CEILINGS[sku]
        assert (ceil.aic_count, ceil.aiv_count, ceil.ub_bytes, ceil.l1_bytes, ceil.l0a_bytes, ceil.l0b_bytes, ceil.l0c_bytes) == (
            prof.aic_count, prof.aiv_count, prof.ub_bytes, prof.l1_bytes, prof.l0a_bytes, prof.l0b_bytes, prof.l0c_bytes
        )

    proc = run_owned(
        ProcessSpec(
            (sys.executable, str(SKU_SYNC_SCRIPT), "--root", str(REPO_ROOT), "--check"),
            Deadline.from_timeout(15),
            cwd=REPO_ROOT,
        )
    )
    assert proc.exit_code == 0, (proc.stdout.decode(), proc.stderr.decode())
    assert "NATIVE_SKU_CONSTANTS_VERDICT=PASS" in proc.stdout.decode()

    assert CANONICAL_SKU_PROFILES["Ascend910_9362"].aic_count == 20
    assert CANONICAL_SKU_PROFILES["Ascend910_9382"].aic_count == 24
    assert CANONICAL_SKU_PROFILES["Ascend950DT_9582"].aic_count == 32
    assert CANONICAL_SKU_PROFILES["Ascend910_9362"].sku_macro == "MINDIE_TARGET_ARCH_A3_9362"
    assert CANONICAL_SKU_PROFILES["Ascend910_9382"].sku_macro == "MINDIE_TARGET_ARCH_A3_9382"
    assert CANONICAL_SKU_PROFILES["Ascend950DT_9582"].sku_macro == "MINDIE_TARGET_ARCH_A5_9582"

    for alias in ("A3", "A5", "9582", "dav-3510", ""):
        with pytest.raises(ValueError, match="exact canonical SKU"):
            require_canonical_sku(alias)


@pytest.mark.tier0
def test_veto_cpp_constexpr_sync_and_drift_caught_by_ci(tmp_path: Path) -> None:
    """Veto: C++ sku_constants.hpp sync passes cleanly and catches planted constexpr drift."""
    proc = run_owned(
        ProcessSpec(
            (sys.executable, str(SKU_SYNC_SCRIPT), "--root", str(REPO_ROOT), "--self-test"),
            Deadline.from_timeout(15),
            cwd=REPO_ROOT,
        )
    )
    assert proc.exit_code == 0, (proc.stdout.decode(), proc.stderr.decode())
    assert "NATIVE_SKU_CONSTANTS_VERDICT=PASS" in proc.stdout.decode()

    mod = _load_sku_sync_module()
    fake_root = tmp_path / "drifted_repo"
    (fake_root / "mindie_agent" / "kernel" / "native").mkdir(parents=True)
    rendered = mod.render_sku_constants_hpp()
    # Drift A3 9362 AIC count 20U -> 24U (pretending 9362 is 9382).
    drifted = rendered.replace("20U,  // aic", "24U,  // aic", 1)
    assert drifted != rendered
    (fake_root / "mindie_agent" / "kernel" / "native" / "sku_constants.hpp").write_text(drifted, encoding="utf-8")
    (fake_root / "mindie_agent" / "kernel" / "native" / "a5_tile_primitives.hpp").write_text(
        (REPO_ROOT / "mindie_agent" / "kernel" / "native" / "a5_tile_primitives.hpp").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    violations = mod.check_sync(fake_root)
    assert any("drifted" in v for v in violations), violations


@pytest.mark.skipif(
    shutil.which("c++") is None and shutil.which("clang++") is None,
    reason="host C++ compiler required to verify sku_constants.hpp constexpr macros",
)
@pytest.mark.tier0
def test_cpp_sku_constants_distinct_macros_and_conflict_guards(tmp_path: Path) -> None:
    """Compile sku_constants.hpp for 9362/9382/9582 and prove conflicting SKU macros fail compilation."""
    cc = shutil.which("clang++") or shutil.which("c++")
    assert cc is not None
    inc = native_source_dir()

    for sku, macro, exp_aic, exp_l2_mib, exp_l0c_kib in (
        ("Ascend910_9362", "MINDIE_TARGET_ARCH_A3_9362", 20, 168, 128),
        ("Ascend910_9382", "MINDIE_TARGET_ARCH_A3_9382", 24, 192, 128),
        ("Ascend950DT_9582", "MINDIE_TARGET_ARCH_A5_9582", 32, 128, 256),
    ):
        probe = tmp_path / f"check_{sku}.cpp"
        probe.write_text(
            '#include "sku_constants.hpp"\n'
            "using namespace mindie_kernel::a5;\n"
            f"static_assert(kActiveArch.aic == {exp_aic}U);\n"
            f"static_assert(kActiveArch.l2_bytes == {exp_l2_mib}ULL * 1024ULL * 1024ULL);\n"
            f"static_assert(kActiveArch.l0c_bytes == {exp_l0c_kib}ULL * 1024ULL);\n"
            "static_assert(kActiveArch.l0a_bytes == 64ULL * 1024ULL);\n"
            "static_assert(kActiveArch.l0b_bytes == 64ULL * 1024ULL);\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        diag = syntax_precheck(probe, includes=(inc,), macros=(f"{macro}=1",), compiler=cc, sku=sku)
        assert not [f for f in diag.findings if f.severity in ("error", "fatal error")], (sku, diag)

    # Conflicting macros MUST trigger compile-time #error.
    conflict_src = tmp_path / "conflict.cpp"
    conflict_src.write_text('#include "sku_constants.hpp"\nint main() { return 0; }\n', encoding="utf-8")
    for bad_macros in (
        ("-DMINDIE_TARGET_ARCH_A3_9362=1", "-DMINDIE_TARGET_ARCH_A5_9582=1"),
        ("-DMINDIE_TARGET_ARCH_A3_9362=1", "-DMINDIE_TARGET_ARCH_A3_9382=1"),
        ("-DMINDIE_TARGET_ARCH_A3_9362=1", "-D__DAV_C310__=1"),
        ("-DMINDIE_TARGET_ARCH_A5_9582=1", "-D__DAV_C220__=1"),
    ):
        comp = run_owned(
            ProcessSpec(
                (cc, "-std=c++20", "-fsyntax-only", f"-I{inc}", *bad_macros, str(conflict_src)),
                Deadline.from_timeout(15),
                cwd=tmp_path,
            )
        )
        assert comp.exit_code != 0, f"expected compile error for {bad_macros}"
        assert "Conflicting MindIE target SKU" in comp.stderr.decode("utf-8", errors="replace")


@pytest.mark.tier0
def test_veto_a3_selection_compiled_as_a5_rejected(tmp_path: Path) -> None:
    """Veto: executable builds MUST carry explicit canonical SKU; A3 selection compiled as A5 is rejected."""
    src = tmp_path / "unit.asc"
    src.write_text("// minimal\n", encoding="utf-8")

    # Missing or alias SKU rejected on both BuildRequest and SharedLibRequest.
    for bad_sku in ("", "A3", "A5", "Ascend999"):
        with pytest.raises(ValueError, match="exact canonical SKU"):
            BuildRequest(src, ("probe",), ABI, BuildMode.RELEASE, "cann-9.3.0", sku=bad_sku)
        with pytest.raises(ValueError, match="exact canonical SKU"):
            SharedLibRequest(src, "cann-9.3.0", sku=bad_sku)

    # Conflicting arch flags or macros rejected.
    with pytest.raises(ValueError, match="conflicts with canonical SKU"):
        BuildRequest(
            src, ("probe",), ABI, BuildMode.RELEASE, "cann-9.3.0",
            sku="Ascend910_9362", flags=("--npu-arch=dav-3510",),
        )
    with pytest.raises(ValueError, match="conflicting target architecture flags"):
        validate_sku_build_flags("Ascend950DT_9582", ("--npu-arch=dav-3510", "--cce-aicore-arch=dav-c220"))
    with pytest.raises(ValueError, match="conflicts with canonical SKU"):
        BuildRequest(
            src, ("probe",), ABI, BuildMode.RELEASE, "cann-9.3.0",
            sku="Ascend910_9362", macros=("MINDIE_TARGET_ARCH_A5_9582=1",),
        )
    with pytest.raises(ValueError, match="conflicts with canonical SKU"):
        BuildRequest(
            src, ("probe",), ABI, BuildMode.RELEASE, "cann-9.3.0",
            sku="Ascend910_9362", macros=("MINDIE_TARGET_ARCH_A3_9382=1",),
        )
    with pytest.raises(ValueError, match="duplicate or conflicting"):
        BuildRequest(
            src, ("probe",), ABI, BuildMode.RELEASE, "cann-9.3.0",
            sku="Ascend950DT_9582", macros=("TILE_BM=128",), constexpr_defines=("TILE_BM=64",),
        )

    # Distinct compile flags for 9362 vs 9382 vs 9582.
    req_9362 = BuildRequest(src, ("probe",), ABI, BuildMode.RELEASE, "cann-9.3.0", sku="Ascend910_9362")
    req_9382 = BuildRequest(src, ("probe",), ABI, BuildMode.RELEASE, "cann-9.3.0", sku="Ascend910_9382")
    req_9582 = BuildRequest(src, ("probe",), ABI, BuildMode.RELEASE, "cann-9.3.0", sku="Ascend950DT_9582")
    assert "--npu-arch=dav-c220" in req_9362.compile_flags and "-DMINDIE_TARGET_ARCH_A3_9362=1" in req_9362.compile_flags
    assert "--npu-arch=dav-c220" in req_9382.compile_flags and "-DMINDIE_TARGET_ARCH_A3_9382=1" in req_9382.compile_flags
    assert "--npu-arch=dav-3510" in req_9582.compile_flags and "-DMINDIE_TARGET_ARCH_A5_9582=1" in req_9582.compile_flags

    # Starter manifest cross-check: generating A3 9362 starter and building as A5 9582 is REJECTED!
    a3_dir = tmp_path / "a3_starter"
    gen = generate_motif_project(MotifKind.MIX_1C2V_GEMM_EPILOGUE, a3_dir, sku="Ascend910_9362")
    assert resolve_executable_sku(gen.kernel_source, None) == "Ascend910_9362"
    with pytest.raises(ValueError, match="refusing SKU mismatch"):
        resolve_executable_sku(gen.kernel_source, "Ascend950DT_9582")
    # Standalone source without manifest and without --sku is REJECTED (never silently compiles as A5!).
    with pytest.raises(ValueError, match="explicit canonical --sku"):
        resolve_executable_sku(src, None)


@pytest.mark.tier0
def test_veto_editing_transitive_included_header_invalidates_build_key(tmp_path: Path) -> None:
    """Veto: editing ANY direct or transitive included header invalidates build_key."""
    inc_dir = tmp_path / "inc"
    inc_dir.mkdir()
    leaf_hdr = inc_dir / "leaf_constants.hpp"
    mid_hdr = inc_dir / "mid_layout.hpp"
    src = tmp_path / "kernel.asc"

    leaf_hdr.write_text("#define LEAF_TILE_K 64\n", encoding="utf-8")
    mid_hdr.write_text('#include "leaf_constants.hpp"\n#define MID_VAL LEAF_TILE_K\n', encoding="utf-8")
    src.write_text('#include "mid_layout.hpp"\nint k = MID_VAL;\n', encoding="utf-8")

    base_inputs = BuildInputs(
        source=src,
        preprocessed=b"int k = 64;\n",
        # Deliberately omit leaf_hdr from initial dependencies to verify transitive closure discovery!
        dependencies=(src, mid_hdr),
        compiler="bisheng-15.0.5",
        linker="ld.lld-15.0.5",
        sdk="cann-9.3.0.P253",
        abi_sha256=ABI.digest,
        mode=BuildMode.RELEASE,
        compile_flags=(f"-I{inc_dir}", "--npu-arch=dav-3510"),
        link_flags=("-m", "aicorelinux"),
        environment=(("ASCEND_HOME_PATH", "/usr/local/Ascend/cann"),),
        entries=("probe",),
        sku="Ascend950DT_9582",
        purpose=BuildPurpose.RELEASE,
        template_version="mix_1c2v/1",
        constexpr_defines=("TILE_BM=128",),
        backend=KernelBackend.DIRECT_ELF,
        lowering="bisheng_direct_elf",
    )
    k0 = build_key(base_inputs)
    assert build_key(base_inputs) == k0

    # Mutating the transitive leaf header MUST invalidate build_key even with comment-only edit.
    leaf_hdr.write_text("#define LEAF_TILE_K 64\n// edited transitive header\n", encoding="utf-8")
    k1 = build_key(base_inputs)
    assert k1 != k0

    # Changing sku, purpose, template_version, constexpr_defines, backend, or lowering each invalidates build_key.
    for variant in (
        replace(base_inputs, sku="Ascend910_9362"),
        replace(base_inputs, purpose=BuildPurpose.CYCLE_TRACE),
        replace(base_inputs, template_version="mix_1c2v/2"),
        replace(base_inputs, constexpr_defines=("TILE_BM=64",)),
        replace(base_inputs, backend=KernelBackend.TILELANG),
        replace(base_inputs, lowering="tilelang_ascend_pto"),
    ):
        assert build_key(variant) != k1


@pytest.mark.tier0
def test_veto_diagnostic_purpose_rejected_from_selector_timing_and_promotion(tmp_path: Path) -> None:
    """Veto: purpose != release builds NEVER count toward release speedup or enter serving selector/promotion."""
    src = tmp_path / "unit.asc"
    src.write_text("// ok\n", encoding="utf-8")

    # 1. BuildRequest / ablation_request / resolve_build_purpose strict checks.
    base_req = BuildRequest(src, ("probe",), ABI, BuildMode.RELEASE, "cann-9.3.0", sku="Ascend950DT_9582")
    assert base_req.effective_purpose is BuildPurpose.RELEASE
    abl_req = ablation_request(base_req, PipeAblationKind.DROP_VEC)
    assert abl_req.effective_purpose is BuildPurpose.PIPE_DROP
    cyc_req = BuildRequest(
        src, ("probe",), ABI, BuildMode.RELEASE, "cann-9.3.0",
        sku="Ascend950DT_9582", macros=("MINDIE_CYCLE_TIMER_ENABLE=1",),
    )
    assert cyc_req.effective_purpose is BuildPurpose.CYCLE_TRACE
    with pytest.raises(ValueError, match="purpose='release' conflicts"):
        resolve_build_purpose(BuildMode.RELEASE, BuildPurpose.RELEASE, macros=("MINDIE_CYCLE_TIMER_ENABLE=1",))
    with pytest.raises(ValueError, match="purpose='release' conflicts"):
        resolve_build_purpose(BuildMode.RELEASE, BuildPurpose.RELEASE, macros=("MINDIE_DROP_PIPE_VEC=1",))
    with pytest.raises(ValueError, match="purpose='sanitizer' requires mode='sanitizer'"):
        resolve_build_purpose(BuildMode.RELEASE, BuildPurpose.SANITIZER)

    # SharedLibArtifact enforces purpose serialization and forbids sanitizer/release mismatch.
    so_art = SharedLibArtifact(
        digest(b"so-key"), digest(b"so-bytes"), BuildMode.RELEASE, "cann-9.3.0",
        purpose=BuildPurpose.DEBUG_TRACE, sku="Ascend950DT_9582",
    )
    assert not so_art.is_release_eligible
    assert SharedLibArtifact.from_bytes(so_art.to_bytes()) == so_art

    # 2. Serving selector (`eligibility`) rejects ALL diagnostic purposes.
    region = RegionSpec(
        ExpectedRegionSpec("probe", "gemm", 0, 0, ("op",)),
        Role.MAIN,
        "decode",
        (Port("in", Access.READ, "x", "bf16", "ND"), Port("out", Access.WRITE, "y", "bf16", "ND")),
        "bf16",
        ("out_bf16",),
        (),
        1,
    )
    var = VariantSpec("v1", (("op",),), ("probe",), Capability.SUPPORTED, ABI, (), (Buffer("b", Memory.UB, 64, 32, 1, 0, 1),), ())
    caps = resolve_exact_sku_profile("Ascend950DT_9582").default_capacities()
    geom = RaggedRowGeometryWitness(("r0",), 1, 1, "bucket-1", ("r0",), (0, 1), (1,), (True,), (1,), 0)
    step = StepBinding(
        geom,
        (
            IOView("in", 1, 1024, 0, (1, 16), (32, 2), 2, Access.READ, "bf16", "ND"),
            IOView("out", 1, 1024, 0, (1, 16), (32, 2), 2, Access.WRITE, "bf16", "ND"),
        ),
        (),
        Acceptance.NONE,
        (),
        "p",
        "ev",
    )
    sel = Selector((Bucket(1, 1, "v1"),), "base", "ND")

    for diag_purpose in (BuildPurpose.DEBUG_TRACE, BuildPurpose.PIPE_DROP, BuildPurpose.CYCLE_TRACE):
        diag_art = BuildArtifact(
            digest(f"bk-{diag_purpose.value}".encode()),
            digest(elf(11)),
            ("probe",),
            ABI,
            BuildMode.RELEASE,
            purpose=diag_purpose,
            sku="Ascend950DT_9582",
        )
        assert not diag_art.is_release_eligible
        graph = GraphBinding(diag_art.artifact_sha256, Role.MAIN, "decode", 1, "ND", 0, (("in", 1), ("out", 1)), 1, sel)
        elig = eligibility(region, var, diag_art, step, graph, caps, ("ND",), active_graph_generation=1, concurrent_slot=0)
        assert elig.supported is False
        assert elig.implementation == "base"
        assert diag_purpose.value in elig.reason

    # 3. Direct-ELF `verify_kernel` rejects diagnostic-purpose artifacts for release steady timings.
    case = run()
    diag_manifest = replace(
        case.manifest,
        artifacts=tuple(replace(a, purpose=BuildPurpose.CYCLE_TRACE) for a in case.manifest.artifacts),
    )
    folder = replace(case, manifest=diag_manifest).write(tmp_path / "diag_bundle", include_physics=True)
    ab = TimingPair("AB", 10.0, 8.0, SOURCE, SOURCE)
    timing = TimingRun(BenchMode.STEADY, (ab, replace(ab, order="BA")), digest(b"base"), SOURCE, 1.1, False, False)
    timings_path = tmp_path / "timings.json"
    timings_path.write_bytes(KERNEL_CODEC.dumps(timing))
    with pytest.raises(ValueError, match="diagnostic build purpose"):
        verify_kernel(folder, BenchMode.STEADY, timings=timings_path)

    # 4. Universal bench rejects diagnostic `build_purpose` or unknown purpose from promotion.
    base_receipt: dict[str, object] = {
        "schema": "mindie-universal-bench/1",
        "kernel_name": "tilelang_gemm",
        "backend": "tilelang",
        "artifact_sha256": digest(b"cand"),
        "timing": {
            "baseline_us": 100.0,
            "candidate_us": 50.0,
            "order_effect_pct": 0.5,
            "cold_l2": True,
            "achieved_cold_l2": True,
            "blocks": [
                {"order": "AB", "baseline_us": 100.0, "candidate_us": 50.0},
                {"order": "BA", "baseline_us": 102.0, "candidate_us": 51.0},
                {"order": "AB", "baseline_us": 99.0, "candidate_us": 49.5},
                {"order": "BA", "baseline_us": 101.0, "candidate_us": 50.5},
            ],
        },
        "parity": {
            "passed": True,
            "relative_l2": 0.001,
            "cosine": 0.9999,
            "max_abs": 0.002,
            "nonfinite": 0,
            "baseline_nonfinite": 0,
            "checked_outputs": 1,
        },
        "graph_replay": {
            "passed": True,
            "deterministic": True,
            "replays": 4,
            "nonfinite": 0,
            "eager_vs_graph_max_abs": 0.0,
            "eager_vs_graph_rel_l2": 0.0,
            "eager_vs_graph_cosine": 1.0,
        },
    }
    ok_v = evaluate_universal_bench({**base_receipt, "build_purpose": "release"})
    assert ok_v.promotion_verdict is PromotionVerdict.PASS
    for bad_purpose in ("debug_trace", "pipe_drop", "sanitizer", "cycle_trace", "unknown"):
        bad_v = evaluate_universal_bench({**base_receipt, "build_purpose": bad_purpose})
        assert bad_v.promotion_verdict is PromotionVerdict.FAIL, bad_purpose
        assert any("purpose" in r for r in bad_v.promotion_reasons), bad_v.promotion_reasons

    # 5. Drop-in v2 manifest rejects non-release purpose.
    cfg_doc = {
        "model_type": "llama",
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "vocab_size": 32000,
    }
    from mindie_agent.integrations.kernel_bridge import silicon_peaks

    plan = build_plan("llama", inspect_model(cfg_doc, {}), silicon_peaks("Ascend950DT_9582"), Workload("decode", 16, 1024), {})
    v2 = dropin_manifest_v2(plan, backend=KernelBackend.TILELANG, purpose=BuildPurpose.RELEASE)
    assert v2["properties"]["schema"]["const"] == "mindie-kernel-dropin/2"  # type: ignore[index]
    with pytest.raises(ValueError, match="non-release build purpose"):
        dropin_manifest_v2(plan, backend=KernelBackend.TILELANG, purpose=BuildPurpose.PIPE_DROP)


@pytest.mark.tier0
def test_hardware_capability_and_software_availability_separation() -> None:
    """Static hardware capability and software probe report hardware_unsupported vs software_missing distinctly."""
    a5_hw = resolve_exact_sku_profile("Ascend950DT_9582").hardware_capabilities()
    a3_hw = resolve_exact_sku_profile("Ascend910_9362").hardware_capabilities()
    assert a5_hw.supports_tilelang is True and a5_hw.has_l0c2ub is True and a5_hw.has_buf_mutex is True
    assert a3_hw.supports_tilelang is False and a3_hw.has_l0c2ub is False and a3_hw.has_buf_mutex is False

    missing = ToolAvailability("tilelang", ToolProbeStatus.MISSING, detail="not installed")
    avail = ToolAvailability("torch_npu", ToolProbeStatus.AVAILABLE, version="2.13.0")
    sw_a5_no_tl = SoftwareAvailabilityReport(
        detected_sku="Ascend950DT_9582",
        cann_version="cann-9.3.0",
        driver_version="26.3.0",
        compiler=ToolAvailability("bisheng", ToolProbeStatus.AVAILABLE, version="15.0.5"),
        linker=ToolAvailability("ld.lld", ToolProbeStatus.AVAILABLE, version="15.0.5"),
        torch_npu=avail,
        tilelang=missing,
        triton=missing,
        mssanitizer=missing,
        npu_check=missing,
        npu_compute=missing,
        msprof=missing,
        can_compile=True,
        can_load=True,
        can_capture=True,
        can_read_counters=False,
        can_cross_die_transfer=True,
    )
    a5_env = TargetEnvironmentCapability(a5_hw, sw_a5_no_tl)
    ready_tl, reason_tl = a5_env.check_backend_ready(KernelBackend.TILELANG)
    assert not ready_tl and reason_tl == "software_missing:tilelang:missing"

    a3_env = TargetEnvironmentCapability(a3_hw, replace(sw_a5_no_tl, detected_sku="Ascend910_9362"))
    ready_a3_tl, reason_a3_tl = a3_env.check_backend_ready(KernelBackend.TILELANG)
    assert not ready_a3_tl and reason_a3_tl == "hardware_unsupported:tilelang:Ascend910_9362"

    # SKU mismatch between requested hardware and detected target device is explicitly caught.
    mismatch_env = TargetEnvironmentCapability(a3_hw, sw_a5_no_tl)
    assert not mismatch_env.sku_matches_hardware
    ready_mm, reason_mm = mismatch_env.check_backend_ready(KernelBackend.DIRECT_ELF)
    assert not ready_mm and "sku_mismatch" in reason_mm

    # Live local probe executes cleanly and NEVER imports torch/tilelang/triton into control plane.
    report = probe_software_availability(expected_sku="Ascend950DT_9582", timeout_s=5.0)
    assert report.schema == "mindie-software-probe/1"
    assert "tilelang" not in sys.modules


@pytest.mark.tier0
def test_veto_tile_solve_bf16_l0_128kib_overflow_and_subtile_distinct_schedule() -> None:
    """Hand-computable regression: BF16 128x128x64 fits, 128x128x256 full-BK L0=128KiB>64KiB MUST reject!"""
    prob = TileProblem(
        sku="Ascend950DT_9582",
        available_aic=32,
        available_aiv=64,
        role=Role.MAIN,
        phase="decode",
        region="dense_gemm",
        shape_bucket=256,
        m=256,
        n=256,
        k=512,
        max_m=256,
        max_n=256,
        max_k=512,
        dtype_a="bf16",
        dtype_b="bf16",
        dtype_out="bf16",
        dtype_acc="fp32",
    )

    # 1. Exact hand-computable FIT: BM=BN=128, BK=64, l0_bk=64, double-buffered L1 & L0.
    ok_cand, ok_rej = evaluate_dense_gemm_candidate(
        prob,
        bm=128, bn=128, bk=64, l0_bk=64, l1_stages=2, l0_stages=2, split_k=1,
        dataflow="output_stationary", core_mapping="swizzle_8x", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert ok_rej is None and ok_cand is not None
    peaks_by_mem = {p.memory: p for p in ok_cand.peaks}
    assert peaks_by_mem[Memory.L1].required_bytes == 64 * 1024  # 2 * (16 KiB + 16 KiB)
    assert peaks_by_mem[Memory.L0A].required_bytes == 32 * 1024  # 2 * 16 KiB <= 64 KiB
    assert peaks_by_mem[Memory.L0B].required_bytes == 32 * 1024  # 2 * 16 KiB <= 64 KiB
    assert peaks_by_mem[Memory.L0C].required_bytes == 64 * 1024  # 128 * 128 * 4 B
    assert all(p.fits for p in ok_cand.peaks)

    # 2. Exact hand-computable VETO REJECT: BM=BN=128, BK=256, l0_bk=256, l0_stages=2 -> L0A/B = 128 KiB > 64 KiB!
    bad_cand, bad_rej = evaluate_dense_gemm_candidate(
        prob,
        bm=128, bn=128, bk=256, l0_bk=256, l1_stages=2, l0_stages=2, split_k=1,
        dataflow="output_stationary", core_mapping="swizzle_8x", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert bad_cand is None and bad_rej is not None
    assert bad_rej[0] == "l0a_overflow"
    assert "131072" in bad_rej[1] and "65536" in bad_rej[1]

    # Single-buffered (l0_stages=1) fits at exactly 64 KiB, while +1 copy (l0_stages=2) overflows!
    exact_fit, exact_rej = evaluate_dense_gemm_candidate(
        prob,
        bm=128, bn=128, bk=256, l0_bk=256, l1_stages=2, l0_stages=1, split_k=1,
        dataflow="output_stationary", core_mapping="swizzle_8x", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert exact_rej is None and exact_fit is not None
    assert next(p for p in exact_fit.peaks if p.memory is Memory.L0A).required_bytes == 65536

    # 3. Sub-tiled L0 micro-K (BK=256, l0_bk=64, l0_stages=2) produces a DIFFERENT liveness plan!
    sub_cand, sub_rej = evaluate_dense_gemm_candidate(
        prob,
        bm=128, bn=128, bk=256, l0_bk=64, l1_stages=2, l0_stages=2, split_k=1,
        dataflow="output_stationary", core_mapping="swizzle_8x", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert sub_rej is None and sub_cand is not None
    assert sub_cand.l0_bk == 64
    assert next(p for p in sub_cand.peaks if p.memory is Memory.L0A).required_bytes == 32 * 1024
    # Distinct liveness interval (sub_steps=4 -> release=6 vs sub_steps=1 -> release=3) and more MTE1->CUBE sync uses!
    assert next(p for p in sub_cand.peaks if p.memory is Memory.L0A).live_interval == (1, 6)
    assert next(p for p in ok_cand.peaks if p.memory is Memory.L0A).live_interval == (1, 3)
    assert len(sub_cand.variant.sync) > len(ok_cand.variant.sync)


@pytest.mark.tier0
def test_veto_tile_solve_packed_lowbit_64bit_sync_and_split_k_budgets() -> None:
    """Verify packed low-bit per-row rounding, 64-bit byte_range, sync separation, and Split-K budgets."""
    # 1. Packed low-bit row rounding: 3x5 int4 packed along K -> 3 * ceil(5*4/8) = 9 B, NOT (3*5)//2 = 7 B!
    assert packed_row_bytes(5, 4) == 3
    assert packed_matrix_bytes(3, 5, 4) == 9
    assert packed_matrix_bytes(3, 5, 4, row_alignment=32) == 96

    # 2. 64-bit byte_range > 2 GiB succeeds; last byte outside allocation rejects.
    start, end = checked_byte_offset_u64(0, 2048, 1_048_576, 1_048_576, 4_294_967_296)
    assert start == 2_147_483_648 and end == 2_148_532_224
    with pytest.raises(ValueError, match="outside allocation"):
        checked_byte_offset_u64(0, 2048, 1_048_576, 1_048_576, 2_148_532_223)

    # Undersized allocation on TileProblem is rejected via address_overflow.
    bad_alloc_prob = TileProblem(
        sku="Ascend950DT_9582", available_aic=32, available_aiv=64, role=Role.MAIN, phase="decode",
        region="gemm", shape_bucket=64, m=64, n=64, k=64, max_m=64, max_n=64, max_k=64,
        dtype_a="bf16", dtype_b="bf16", dtype_out="bf16", alloc_a_bytes=1024,
    )
    bad_alloc_res = solve_tile_problem(bad_alloc_prob)
    assert bad_alloc_res.status is SolveStatus.EXHAUSTED_INFEASIBLE
    assert any(r.category == "address_overflow" for r in bad_alloc_res.rejections)

    # 3. Sync lifecycle veto tests: cross-core vs intra-core separation, pool availability, closed loops, drain.
    a3_prof = resolve_exact_sku_profile("Ascend910_9362")
    a5_prof = resolve_exact_sku_profile("Ascend950DT_9582")

    # BUFFER_MUTEX unavailable on A3 9362.
    res_bm_a3 = verify_sync_lifecycle(
        (SyncUse(SyncKind.BUFFER_MUTEX, 0, "FIXPIPE", ("aiv0", "aiv1"), 2, 4),), a3_prof
    )
    assert not res_bm_a3.valid and "sync_pool_unavailable" in res_bm_a3.reason

    # Cross-core handoff borrowing intra-core PIPE_EVENT rejected!
    res_sep = verify_sync_lifecycle(
        (SyncUse(SyncKind.PIPE_EVENT, 0, "FIXPIPE", ("aiv0", "aiv1"), 2, 4),), a5_prof
    )
    assert not res_sep.valid and "sync_pool_separation_violation" in res_sep.reason

    # Unclosed 1C2V consumer set (missing aiv1) rejected!
    res_unclosed = verify_sync_lifecycle(
        (
            SyncUse(SyncKind.CROSS_CORE_FLAG, 0, "FIXPIPE", ("aiv0",), 2, 3),
            SyncUse(SyncKind.CROSS_CORE_FLAG, 1, "aiv0", ("FIXPIPE",), 3, 4),
        ),
        a5_prof,
        require_mix_consumers=True,
    )
    assert not res_unclosed.valid and "sync_unclosed_mix_consumers" in res_unclosed.reason

    # Missing reverse credit flag rejected!
    res_no_rev = verify_sync_lifecycle(
        (SyncUse(SyncKind.CROSS_CORE_FLAG, 0, "FIXPIPE", ("aiv0", "aiv1"), 2, 3),),
        a5_prof,
        require_mix_consumers=True,
    )
    assert not res_no_rev.valid and "sync_unclosed_reverse_credit" in res_no_rev.reason

    # Tail drain overrun rejected!
    res_drain = verify_sync_lifecycle(
        (SyncUse(SyncKind.PIPE_EVENT, 0, "MTE2", ("MTE1",), 0, 10),),
        a5_prof,
        loop_steps=5,
    )
    assert not res_drain.valid and not res_drain.head_tail_drain_safe

    # 4. Attention Split-KV NEVER conflated with GEMM Split-K!
    attn_prob = TileProblem(
        sku="Ascend950DT_9582", available_aic=32, available_aiv=64, role=Role.MAIN, phase="decode",
        region="attn", shape_bucket=16, m=16, n=128, k=4096, max_m=16, max_n=128, max_k=4096,
        dtype_a="bf16", dtype_b="bf16", dtype_out="bf16", op_kind="attention_split_kv",
    )
    attn_res = solve_tile_problem(attn_prob)
    assert attn_res.status is SolveStatus.UNSUPPORTED and not attn_res.candidates

    # 5. Split-K budget: large-M/small-K violates SplitKReductionSpec.within_budget (>5%), small-M/large-K passes!
    bad_sk_prob = TileProblem(
        sku="Ascend950DT_9582", available_aic=32, available_aiv=64, role=Role.MAIN, phase="prefill",
        region="gemm_large_m", shape_bucket=1024, m=1024, n=1024, k=512, max_m=1024, max_n=1024, max_k=512,
        dtype_a="bf16", dtype_b="bf16", dtype_out="bf16",
    )
    cand_bad_sk, rej_bad_sk = evaluate_dense_gemm_candidate(
        bad_sk_prob,
        bm=128, bn=128, bk=64, l0_bk=64, l1_stages=2, l0_stages=2, split_k=4,
        dataflow="split_k_reduce", core_mapping="split_k_group", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert cand_bad_sk is None and rej_bad_sk is not None and rej_bad_sk[0] == "split_k_budget_exceeded"

    good_sk_prob = TileProblem(
        sku="Ascend950DT_9582", available_aic=32, available_aiv=64, role=Role.MAIN, phase="decode",
        region="gemm_small_m", shape_bucket=16, m=16, n=128, k=16384, max_m=16, max_n=128, max_k=16384,
        dtype_a="bf16", dtype_b="bf16", dtype_out="bf16", max_launches=2, max_workspace_bytes=16 * 1024 * 1024,
    )
    cand_good_sk, rej_good_sk = evaluate_dense_gemm_candidate(
        good_sk_prob,
        bm=32, bn=64, bk=64, l0_bk=64, l1_stages=2, l0_stages=2, split_k=4,
        dataflow="split_k_reduce", core_mapping="split_k_group", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert rej_good_sk is None and cand_good_sk is not None
    assert cand_good_sk.split_k_spec is not None and cand_good_sk.split_k_spec.within_budget
    assert cand_good_sk.launch_count == 2

    # Same Split-K candidate rejected when max_launches == 1 or max_workspace_bytes == 0.
    _, rej_launch = evaluate_dense_gemm_candidate(
        replace(good_sk_prob, max_launches=1),
        bm=32, bn=64, bk=64, l0_bk=64, l1_stages=2, l0_stages=2, split_k=4,
        dataflow="split_k_reduce", core_mapping="split_k_group", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert rej_launch is not None and rej_launch[0] == "launch_budget_exceeded"

    # Quant group misalignment rejected cleanly.
    q_prob = TileProblem(
        sku="Ascend950DT_9582", available_aic=32, available_aiv=64, role=Role.MAIN, phase="decode",
        region="gemm_mxfp4", shape_bucket=64, m=64, n=128, k=256, max_m=64, max_n=128, max_k=256,
        dtype_a="fp4_e2m1", dtype_b="fp4_e2m1", dtype_out="bf16",
        quant=QuantSpec(a_bits=4, b_bits=4, pack_axis="k", group_size=128, scale_axis="k", scale_dtype="fp8_e8m0", scale_layout="contiguous"),
    )
    _, rej_q = evaluate_dense_gemm_candidate(
        q_prob,
        bm=64, bn=64, bk=64, l0_bk=64, l1_stages=1, l0_stages=1, split_k=1,
        dataflow="output_stationary", core_mapping="swizzle_8x", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert rej_q is not None and rej_q[0] == "quant_group_misaligned"

    # Constexpr validation rejects unknown keys, booleans masquerading as ints, and raw compiler text.
    with pytest.raises(ValueError, match="unregistered"):
        validate_constexpr_params((("BOGUS_KEY", 1),))
    with pytest.raises(ValueError, match="boolean"):
        validate_constexpr_params((("TILE_BM", True),))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid enum token"):
        validate_constexpr_params((("DATAFLOW_KIND", "-O3 --evil"),))


@pytest.mark.tier0
def test_tile_solve_cli_diverse_topk_resource_plan_and_post_compile_crosscheck(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """CLI tile-solve emits deterministic diverse Top-K, valid ResourcePlans for kernel check, and post-compile hook."""
    prob_doc = {
        "schema": "mindie-tile-problem/1",
        "sku": "Ascend950DT_9582",
        "available_aic": 32,
        "available_aiv": 64,
        "role": "main",
        "phase": "decode",
        "region": "mlp_up_proj",
        "shape_bucket": 16,
        "m": 16,
        "n": 256,
        "k": 8192,
        "max_m": 16,
        "max_n": 256,
        "max_k": 8192,
        "dtype_a": "bf16",
        "dtype_b": "bf16",
        "dtype_out": "bf16",
        "epilogue": "silu",
        "max_launches": 2,
        "max_workspace_bytes": 16 * 1024 * 1024,
    }
    prob_path = tmp_path / "problem.json"
    prob_path.write_text(json.dumps(prob_doc, indent=2), encoding="utf-8")
    plans_dir = tmp_path / "plans"

    rc1 = main(["kernel", "tile-solve", "--problem", str(prob_path), "--top-k", "4", "--emit-resource-plan", str(plans_dir), "--json"])
    assert rc1 == ExitCode.OK
    out1 = json.loads(capsys.readouterr().out)
    payload1 = out1["payload"]
    assert payload1["status"] == "solved"
    cands = payload1["candidates"]
    assert len(cands) == 4
    # Diverse dataflow preservation: Top-4 MUST NOT collapse into a single dataflow family!
    assert len({c["dataflow"] for c in cands}) >= 3

    # Identical input produces identical deterministic output.
    rc2 = main(["kernel", "tile-solve", "--problem", str(prob_path), "--top-k", "4", "--json"])
    assert rc2 == ExitCode.OK
    out2 = json.loads(capsys.readouterr().out)
    assert [c["candidate_id"] for c in out2["payload"]["candidates"]] == [c["candidate_id"] for c in cands]

    # Every emitted ResourcePlan passes `mindie kernel check --resources`!
    emitted_files = sorted(plans_dir.glob("*.resource_plan.json"))
    assert len(emitted_files) == 4
    rc_chk = main(["kernel", "check", "--resources", str(emitted_files[0]), "--json"])
    assert rc_chk == ExitCode.OK
    chk_payload = json.loads(capsys.readouterr().out)["payload"]
    assert len(chk_payload["peaks"]) == 5 and all(p["fits"] for p in chk_payload["peaks"])

    # Post-compile cross-check hook (R2-33): static-only fails closed (`verified=False`), empty/partial arenas
    # rejected (`ValueError`), complete 5-arena measurements verify fit & catch overflow.
    from mindie_agent.kernel.tile_solve import cross_check_resource_plan, load_tile_problem

    solved = solve_tile_problem(load_tile_problem(prob_path), top_k=2)
    first = solved.candidates[0]
    static_chk = cross_check_compiled_resources(first, None)
    assert static_chk.mode == "static_estimate_only" and static_chk.verified is False
    with pytest.raises(ValueError, match="missing required memory arena"):
        cross_check_compiled_resources(first, {})
    with pytest.raises(ValueError, match="missing required memory arena"):
        cross_check_compiled_resources(first, {Memory.L0A: 16 * 1024})
    full_fit_map = {
        Memory.L1: 64 * 1024,
        Memory.L0A: 16 * 1024,
        Memory.L0B: 16 * 1024,
        Memory.L0C: 32 * 1024,
        Memory.UB: 32 * 1024,
    }
    fit_chk = cross_check_compiled_resources(first, full_fit_map)
    assert fit_chk.mode == "post_compile_verified" and fit_chk.verified is True and not fit_chk.violations
    overflow_map = {**full_fit_map, Memory.L0A: 96 * 1024}
    overflow_chk = cross_check_compiled_resources(first, overflow_map)
    assert overflow_chk.mode == "post_compile_verified" and overflow_chk.verified is False
    assert any("L0A" in v for v in overflow_chk.violations)
    # Also verify UB overflow and serialized resource_plan cross-check.
    ub_overflow_map = {**full_fit_map, Memory.UB: 512 * 1024}
    ub_overflow_chk = cross_check_compiled_resources(first, ub_overflow_map)
    assert ub_overflow_chk.mode == "post_compile_verified" and ub_overflow_chk.verified is False
    assert any("UB" in v for v in ub_overflow_chk.violations)
    rplan_obj = KERNEL_CODEC.loads(emitted_files[0].read_bytes(), expect=ResourcePlan)
    assert isinstance(rplan_obj, ResourcePlan)
    assert cross_check_resource_plan(rplan_obj, full_fit_map).verified is True
    assert cross_check_resource_plan(rplan_obj, ub_overflow_map).verified is False
    with pytest.raises(ValueError, match="UB"):
        cross_check_resource_plan(
            rplan_obj,
            {Memory.L1: 1024, Memory.L0A: 1024, Memory.L0B: 1024, Memory.L0C: 1024},
        )


@pytest.mark.tier0
def test_tile_solve_cli_rejects_invalid_problem_and_empty_workload(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Negative tile-solve CLI tests: alias SKU rejected as usage error; infeasible/unsupported returns DOMAIN_GATE_3."""
    alias_path = tmp_path / "alias_sku.json"
    alias_path.write_text(
        json.dumps({"sku": "A3", "m": 64, "n": 64, "k": 64}),
        encoding="utf-8",
    )
    assert main(["kernel", "tile-solve", "--problem", str(alias_path), "--json"]) == ExitCode.USAGE_ERROR
    err = json.loads(capsys.readouterr().out)
    assert err["error_code"] == "KERNEL_INVALID_INPUT"

    infeasible_path = tmp_path / "infeasible.json"
    infeasible_path.write_text(
        json.dumps(
            {
                "sku": "Ascend950DT_9582",
                "m": 256,
                "n": 256,
                "k": 512,
                "constraints": {
                    "bm_choices": [128],
                    "bn_choices": [128],
                    "bk_choices": [256],
                    "l0_bk_choices": [256],
                    "l1_stage_choices": [2],
                    "l0_stage_choices": [2],
                    "allow_split_k": False,
                    "allow_l0_subtile": False,
                },
            }
        ),
        encoding="utf-8",
    )
    assert main(["kernel", "tile-solve", "--problem", str(infeasible_path), "--json"]) == ExitCode.DOMAIN_GATE_3
    inf_payload = json.loads(capsys.readouterr().out)["payload"]
    assert inf_payload["status"] == "exhausted_infeasible"
    assert any(r["category"] == "l0a_overflow" for r in inf_payload["rejections"])


@pytest.mark.tier0
def test_tilelang_gemm_template_positive_generation_and_reference(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Minimal TileLang GEMM template registers in capability table, runs verify_ref offline, and keeps zero control-plane dep."""
    cap_a5 = lookup_motif_capability(MotifKind.MIX_1C2V_GEMM_EPILOGUE, KernelBackend.TILELANG, "Ascend950DT_9582")
    assert cap_a5.supported is True and cap_a5.artifact_format == "tilelang_py"
    assert len(MOTIF_BACKEND_SKU_CAPABILITIES) == 9 * 5 * 3

    out_dir = tmp_path / "tl_gemm"
    rc = main([
        "kernel", "init",
        "--motif", "mix_1c2v_gemm_epilogue",
        "--backend", "tilelang",
        "--sku", "Ascend950DT_9582",
        "--out", str(out_dir),
        "--json",
    ])
    assert rc == ExitCode.OK
    payload = json.loads(capsys.readouterr().out)["payload"]
    assert payload["backend"] == "tilelang"
    assert (out_dir / "kernel.py").is_file()
    assert (out_dir / "verify_ref.py").is_file()
    assert (out_dir / "bench.py").is_file()
    assert "tilelang" not in sys.modules

    # Run generated verify_ref.py offline in a real Python subprocess!
    ref_proc = run_owned(
        ProcessSpec((sys.executable, str(out_dir / "verify_ref.py")), Deadline.from_timeout(15), cwd=out_dir)
    )
    assert ref_proc.exit_code == 0, ref_proc.stderr.decode()
    assert "[verify_ref] PASS" in ref_proc.stdout.decode()


@pytest.mark.tier0
def test_tilelang_gemm_template_negative_rejects_a3_and_bisheng(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Negative TileLang checks: A3 SKU rejected with zero files; bisheng rejects TileLang .py source."""
    cap_a3 = lookup_motif_capability(MotifKind.MIX_1C2V_GEMM_EPILOGUE, KernelBackend.TILELANG, "Ascend910_9362")
    assert cap_a3.supported is False

    out_dir = tmp_path / "tl_gemm_neg"
    assert main([
        "kernel", "init",
        "--motif", "mix_1c2v_gemm_epilogue",
        "--backend", "tilelang",
        "--sku", "Ascend950DT_9582",
        "--out", str(out_dir),
        "--json",
    ]) == ExitCode.OK
    _ = capsys.readouterr()

    # Passing generated Python source to `mindie kernel build` (bisheng) is strictly rejected!
    assert main([
        "kernel", "build", "--source", str(out_dir / "kernel.py"),
        "--sku", "Ascend950DT_9582", "--syntax-only", "--json",
    ]) == ExitCode.USAGE_ERROR
    assert "Python DSL" in json.loads(capsys.readouterr().out)["message"]

    # Requesting unsupported TileLang on A3 9362 is rejected with zero files created!
    a3_out = tmp_path / "tl_a3_bad"
    assert main([
        "kernel", "init",
        "--motif", "mix_1c2v_gemm_epilogue",
        "--backend", "tilelang",
        "--sku", "Ascend910_9362",
        "--out", str(a3_out),
        "--json",
    ]) == ExitCode.USAGE_ERROR
    _ = capsys.readouterr()
    assert not a3_out.exists()


@pytest.mark.tier0
def test_veto_ablation_purpose_and_cli_validator_parity(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Veto: --ablate + --purpose pipe_drop succeeds, conflicting purpose rejected, CLI validator matches build.py 1:1."""
    from mindie_agent.cli.kernel import parser as kernel_parser
    from mindie_agent.cli.kernel_requests import resolve_build_request

    src = tmp_path / "unit.asc"
    src.write_text("// minimal\n", encoding="utf-8")
    abi_path = tmp_path / "abi.json"
    abi_path.write_bytes(KERNEL_CODEC.dumps(ABI))

    # 1. ablation_request refuses to silently overwrite explicit diagnostic purpose on base request.
    for diag_purpose in (BuildPurpose.DEBUG_TRACE, BuildPurpose.CYCLE_TRACE):
        diag_req = BuildRequest(
            src, ("probe",), ABI, BuildMode.RELEASE, "cann-9.3.0",
            sku="Ascend950DT_9582", purpose=diag_purpose,
        )
        with pytest.raises(ValueError, match="explicit diagnostic"):
            ablation_request(diag_req, PipeAblationKind.DROP_VEC)

    # 2. All 6 forbidden CLI combinations rejected purely in resolve_build_request (zero I/O) AND via CLI.
    base_cli = [
        "build", "--kind", "elf", "--source", str(src), "--entry", "probe",
        "--abi", str(abi_path), "--output", str(tmp_path / "out"), "--sku", "Ascend950DT_9582",
    ]
    forbidden_cases: tuple[tuple[list[str], str], ...] = (
        (["--purpose", "release", "--define", "MINDIE_DEBUG_TRACE=1"], "purpose='release' conflicts"),
        (["--purpose", "release", "--define", "MINDIE_DEBUG_DUMP=1"], "purpose='release' conflicts"),
        (["--purpose", "pipe_drop"], "purpose='pipe_drop' requires"),
        (["--purpose", "cycle_trace", "--define", "MINDIE_CYCLE_TIMER_ENABLE=0"], "MINDIE_CYCLE_TIMER_ENABLE=0"),
        (["--purpose", "debug_trace", "--define", "MINDIE_DEBUG_TRACE=0"], "MINDIE_DEBUG_TRACE=0"),
        (
            ["--define", "MINDIE_DROP_PIPE_VEC=1", "--define", "MINDIE_CYCLE_TIMER_ENABLE=1"],
            "conflicting diagnostic build switches",
        ),
        (["--ablate", "mte2", "--define", "MINDIE_CYCLE_TIMER_ENABLE=1"], "conflicting diagnostic build switches"),
        (["--define", "MINDIE_TARGET_ARCH_A3=1"], "MINDIE_TARGET_ARCH_A3=1 conflicts"),
        (["--define", "MINDIE_TARGET_ARCH_A5_9582=0"], "disables active canonical SKU"),
        (["--ablate", "mte2", "--purpose", "debug_trace"], "cannot be combined with purpose='debug_trace'"),
        (["--ablate", "mte2", "--purpose", "cycle_trace"], "cannot be combined with purpose='cycle_trace'"),
        (["--ablate-all", "--purpose", "sanitizer"], "cannot be combined with purpose='sanitizer'"),
        (["--ablate-all", "--purpose", "debug_trace"], "cannot be combined with purpose='debug_trace'"),
    )
    kp = kernel_parser()
    for extra_args, match_pat in forbidden_cases:
        parsed = kp.parse_args([*base_cli, *extra_args])
        with pytest.raises(ValueError, match=match_pat):
            resolve_build_request(parsed)
        assert main(["kernel", *base_cli, *extra_args, "--json"]) == ExitCode.USAGE_ERROR
        _ = capsys.readouterr()

    # Positive CLI validation: --ablate mte2 --purpose pipe_drop and --ablate-all --purpose pipe_drop are valid!
    for valid_extra in (["--ablate", "mte2", "--purpose", "pipe_drop"], ["--ablate-all", "--purpose", "pipe_drop"]):
        resolved = resolve_build_request(kp.parse_args([*base_cli, *valid_extra]))
        assert resolved.purpose is BuildPurpose.PIPE_DROP

    # 3. End-to-end build_shared_or_ablation_kernel with --ablate / --ablate-all + --purpose pipe_drop!
    fake_bin = tmp_path / "fake_toolchain"
    fake_bin.mkdir()
    obj_hex = elf(11, typ=1, metadata=()).hex()
    elf_hex = elf(11).hex()
    bisheng_exe = fake_bin / "bisheng"
    bisheng_exe.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('bisheng 15.0.5')\n"
        "    sys.exit(0)\n"
        "mf = Path(args[args.index('-MF') + 1])\n"
        f"src_p = {str(src)!r}\n"
        "mf.write_text(f'kernel: {src_p}\\n', encoding='utf-8')\n"
        "if '-E' in args:\n"
        "    defines = [a for a in args if a.startswith('-D')]\n"
        "    print('// ' + ' '.join(defines))\n"
        "    sys.exit(0)\n"
        "out = Path(args[args.index('-o') + 1])\n"
        f"out.write_bytes(bytes.fromhex({obj_hex!r}))\n",
        encoding="utf-8",
    )
    os.chmod(bisheng_exe, 0o755)
    lld_exe = fake_bin / "ld.lld"
    lld_exe.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('lld 15.0.5')\n"
        "    sys.exit(0)\n"
        "out = Path(args[args.index('-o') + 1])\n"
        f"out.write_bytes(bytes.fromhex({elf_hex!r}))\n",
        encoding="utf-8",
    )
    os.chmod(lld_exe, 0o755)
    monkeypatch.setenv("PATH", str(fake_bin) + os.pathsep + os.environ.get("PATH", ""))

    # Rejects explicit conflicting purpose on ablation.
    for bad_p in (BuildPurpose.RELEASE, BuildPurpose.DEBUG_TRACE, BuildPurpose.CYCLE_TRACE):
        with pytest.raises(ValueError, match="cannot be combined"):
            build_shared_or_ablation_kernel(
                source=src, sdk="cann-9.3.0", output=tmp_path / "c_bad", mode=BuildMode.RELEASE,
                kind="elf", entries=("probe",), abi=abi_path, includes=(), defines=(), flags=(),
                ablate=("mte2",), ablate_all=False, syntax_only=False,
                sku="Ascend950DT_9582", purpose=bad_p,
            )

    # Single ablation with --purpose pipe_drop succeeds (does NOT crash in BuildRequest.__post_init__)!
    ok_one, pay_one = build_shared_or_ablation_kernel(
        source=src, sdk="cann-9.3.0", output=tmp_path / "c_one", mode=BuildMode.RELEASE,
        kind="elf", entries=("probe",), abi=abi_path, includes=(), defines=(), flags=(),
        ablate=("mte2",), ablate_all=False, syntax_only=False,
        sku="Ascend950DT_9582", purpose=BuildPurpose.PIPE_DROP,
    )
    assert ok_one is True and pay_one["purpose"] == "pipe_drop" and pay_one["is_release_eligible"] is False

    # --ablate-all with --purpose pipe_drop succeeds: baseline stays release, all 5 drops are pipe_drop!
    ok_all, pay_all = build_shared_or_ablation_kernel(
        source=src, sdk="cann-9.3.0", output=tmp_path / "c_all", mode=BuildMode.RELEASE,
        kind="elf", entries=("probe",), abi=abi_path, includes=(), defines=(), flags=(),
        ablate=(), ablate_all=True, syntax_only=False,
        sku="Ascend950DT_9582", purpose=BuildPurpose.PIPE_DROP,
    )
    assert ok_all is True
    variants = pay_all["variants"]
    assert isinstance(variants, list) and len(variants) == 6
    by_ablation = {v["ablation"]: v for v in variants if isinstance(v, dict)}
    assert by_ablation["none"]["purpose"] == "release" and by_ablation["none"]["is_release_eligible"] is True
    for drop_name in ("drop_mte2", "drop_cube", "drop_fixpipe", "drop_vec", "drop_mte3"):
        assert by_ablation[drop_name]["purpose"] == "pipe_drop"
        assert by_ablation[drop_name]["is_release_eligible"] is False


@pytest.mark.tier0
def test_veto_tile_solve_explicit_constraints_asymmetric_quant_and_pack_scale_axes() -> None:
    """Veto: explicit l0_bk_choices never falls back silently; W4A16 charges scales only on quantized B; trans/pack_axis/scale_axis respected."""
    # 1. Incompatible explicit l0_bk_choices MUST NOT silently fabricate l0_bk=bk!
    for bk_choice, l0_choice in ((128, 256), (192, 128)):
        bad_cons_prob = TileProblem(
            sku="Ascend950DT_9582", available_aic=32, available_aiv=64, role=Role.MAIN, phase="decode",
            region="gemm", shape_bucket=256, m=256, n=256, k=384, max_m=256, max_n=256, max_k=384,
            dtype_a="bf16", dtype_b="bf16", dtype_out="bf16",
            constraints=TileSearchConstraints(
                bm_choices=(64,), bn_choices=(64,), bk_choices=(bk_choice,), l0_bk_choices=(l0_choice,),
                l1_stage_choices=(1,), l0_stage_choices=(1,), allow_split_k=False,
            ),
        )
        res = solve_tile_problem(bad_cons_prob)
        assert res.status is SolveStatus.EXHAUSTED_INFEASIBLE, (bk_choice, l0_choice, res)
        assert not res.candidates
        assert any(r.category == "alignment_violation" for r in res.rejections)

    # 2. Asymmetric W4A16 (`a_bits=16, b_bits=4, group_size=32, scale_axis='k'`): A gets 0 scale bytes, B gets aligned scale bytes!
    prof = resolve_exact_sku_profile("Ascend950DT_9582")
    w4a16_q = QuantSpec(
        a_bits=16, b_bits=4, pack_axis="k", group_size=32, scale_axis="k",
        scale_dtype="fp8_e8m0", scale_layout="contiguous",
    )
    w4a16_prob = TileProblem(
        sku="Ascend950DT_9582", available_aic=32, available_aiv=64, role=Role.MAIN, phase="decode",
        region="gemm_w4a16", shape_bucket=64, m=64, n=128, k=256, max_m=64, max_n=128, max_k=256,
        dtype_a="bf16", dtype_b="int4", dtype_out="bf16", quant=w4a16_q,
    )
    w4a16_cand, w4a16_rej = evaluate_dense_gemm_candidate(
        w4a16_prob, bm=64, bn=64, bk=64, l0_bk=64, l1_stages=1, l0_stages=1, split_k=1,
        dataflow="output_stationary", core_mapping="swizzle_8x", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert w4a16_rej is None and w4a16_cand is not None
    bufs = {b.name: b for b in w4a16_cand.variant.buffers}
    # A is unquantized BF16 (64 * 64 * 2 = 8192 B), ZERO scale overhead!
    assert bufs["l1_a_panel"].size == 64 * 64 * 2
    expected_b_bytes = packed_matrix_bytes(64, 64, 4) + quant_scale_bytes(
        64, 64, w4a16_q, alignment=prof.dma_alignment_bytes, operand_bits=4
    )
    assert bufs["l1_b_panel"].size == expected_b_bytes

    # 3. Physical pack_axis='n' with trans_b=False and odd N=7, K=64, b_bits=4: physical bytes = 64 * ceil(7*4/8) = 256 B (NOT 7*32=224 B)!
    pack_n_q = QuantSpec(
        a_bits=16, b_bits=4, pack_axis="n", group_size=0, scale_axis="none",
        scale_dtype="fp16", scale_layout="contiguous",
    )
    pack_n_under = TileProblem(
        sku="Ascend950DT_9582", available_aic=32, available_aiv=64, role=Role.MAIN, phase="decode",
        region="gemm_pack_n", shape_bucket=16, m=16, n=7, k=64, max_m=16, max_n=7, max_k=64,
        dtype_a="bf16", dtype_b="int4", dtype_out="bf16", trans_b=False, quant=pack_n_q,
        alloc_b_bytes=224,  # Undercounted 7*32 MUST be rejected as address_overflow!
    )
    res_under = solve_tile_problem(pack_n_under)
    assert res_under.status is SolveStatus.EXHAUSTED_INFEASIBLE
    assert any(r.category == "address_overflow" for r in res_under.rejections)

    pack_n_exact = replace(pack_n_under, alloc_b_bytes=256)
    res_exact = solve_tile_problem(pack_n_exact, top_k=1)
    assert res_exact.status is SolveStatus.SOLVED and len(res_exact.candidates) == 1

    # 4. scale_axis='n' checks BN divisibility (not BK), and scale_axis='m' checks BM divisibility!
    scale_n_q = QuantSpec(
        a_bits=16, b_bits=4, pack_axis="n", group_size=128, scale_axis="n",
        scale_dtype="fp8_e8m0", scale_layout="contiguous",
    )
    scale_n_prob = TileProblem(
        sku="Ascend950DT_9582", available_aic=32, available_aiv=64, role=Role.MAIN, phase="decode",
        region="gemm_scale_n", shape_bucket=64, m=64, n=256, k=128, max_m=64, max_n=256, max_k=128,
        dtype_a="bf16", dtype_b="int4", dtype_out="bf16", trans_b=False, quant=scale_n_q,
    )
    _, rej_bn = evaluate_dense_gemm_candidate(
        scale_n_prob, bm=64, bn=64, bk=128, l0_bk=128, l1_stages=1, l0_stages=1, split_k=1,
        dataflow="output_stationary", core_mapping="swizzle_8x", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert rej_bn is not None and rej_bn[0] == "quant_group_misaligned"
    ok_bn, ok_bn_rej = evaluate_dense_gemm_candidate(
        scale_n_prob, bm=64, bn=128, bk=64, l0_bk=64, l1_stages=1, l0_stages=1, split_k=1,
        dataflow="output_stationary", core_mapping="swizzle_8x", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert ok_bn_rej is None and ok_bn is not None
    bn_bufs = {b.name: b for b in ok_bn.variant.buffers}
    assert bn_bufs["l1_a_panel"].size == 64 * 64 * 2
    assert bn_bufs["l1_b_panel"].size == packed_matrix_bytes(64, 128, 4) + quant_scale_bytes(
        64, 128, scale_n_q, alignment=prof.dma_alignment_bytes, operand_bits=4
    )

    scale_m_q = QuantSpec(
        a_bits=8, b_bits=16, pack_axis="k", group_size=128, scale_axis="m",
        scale_dtype="fp8_e8m0", scale_layout="contiguous",
    )
    scale_m_prob = TileProblem(
        sku="Ascend950DT_9582", available_aic=32, available_aiv=64, role=Role.MAIN, phase="decode",
        region="gemm_scale_m", shape_bucket=128, m=256, n=64, k=128, max_m=256, max_n=64, max_k=128,
        dtype_a="fp8_e4m3", dtype_b="bf16", dtype_out="bf16", quant=scale_m_q,
    )
    _, rej_bm = evaluate_dense_gemm_candidate(
        scale_m_prob, bm=64, bn=64, bk=128, l0_bk=128, l1_stages=1, l0_stages=1, split_k=1,
        dataflow="output_stationary", core_mapping="swizzle_8x", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert rej_bm is not None and rej_bm[0] == "quant_group_misaligned"
    ok_bm, ok_bm_rej = evaluate_dense_gemm_candidate(
        scale_m_prob, bm=128, bn=64, bk=64, l0_bk=64, l1_stages=1, l0_stages=1, split_k=1,
        dataflow="output_stationary", core_mapping="swizzle_8x", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_gm_direct",
    )
    assert ok_bm_rej is None and ok_bm is not None
    bm_bufs = {b.name: b for b in ok_bm.variant.buffers}
    assert bm_bufs["l1_b_panel"].size == 64 * 64 * 2
    assert bm_bufs["l1_a_panel"].size == packed_matrix_bytes(128, 64, 8) + quant_scale_bytes(
        64, 128, scale_m_q, alignment=prof.dma_alignment_bytes, operand_bits=8
    )


@pytest.mark.tier0
def test_veto_finish_stage_empty_sku_syntax_precheck_mismatch_and_npu_smi_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Veto: finish_stage rejects empty artifact.sku when job.sku set; syntax_precheck checks sibling SKU; npu-smi matches 910_9362/950DT_9582."""
    # 1. finish_stage rejects artifact.sku == "" when job.sku is explicitly set.
    abi_path = tmp_path / "abi.json"
    abi_path.write_bytes(KERNEL_CODEC.dumps(ABI))
    cache = tmp_path / "release"
    cache.mkdir(mode=0o700)
    stage = cache / (".stage-" + "a" * 32)
    stage.mkdir(mode=0o700)
    img_empty_sku = replace(artifact(), sku="")
    (stage / "manifest.json").write_bytes(KERNEL_CODEC.dumps(img_empty_sku))
    (stage / "kernel.elf").write_bytes(elf())
    job_with_sku = BuildPaths(
        "probe.asc", ("probe",), str(abi_path), "cann-9.3.0", str(tmp_path),
        BuildMode.RELEASE, sku="Ascend950DT_9582",
    )
    with pytest.raises(ValueError, match="staged build SKU differs"):
        finish_stage(job_with_sku, stage.name, img_empty_sku, False)

    # 2. syntax_precheck rejects A3 starter with explicit --sku Ascend950DT_9582; reports inferred SKU when sku=None.
    a3_dir = tmp_path / "a3_starter_precheck"
    gen = generate_motif_project(MotifKind.MIX_1C2V_GEMM_EPILOGUE, a3_dir, sku="Ascend910_9362")
    with pytest.raises(ValueError, match="refusing SKU mismatch"):
        syntax_precheck(gen.kernel_source, sku="Ascend950DT_9582")

    fake_bin = tmp_path / "fake_bisheng_bin"
    fake_bin.mkdir()
    fake_bs = fake_bin / "bisheng"
    fake_bs.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(0)\n", encoding="utf-8")
    os.chmod(fake_bs, 0o755)
    monkeypatch.setenv("PATH", str(fake_bin) + os.pathsep + os.environ.get("PATH", ""))
    ok_syn, pay_syn = build_shared_or_ablation_kernel(
        source=gen.kernel_source, sdk=None, output=None, mode=BuildMode.RELEASE,
        kind="elf", entries=(), abi=None, includes=(), defines=(), flags=(),
        ablate=(), ablate_all=False, syntax_only=True, sku=None,
    )
    assert ok_syn is True and pay_syn["sku"] == "Ascend910_9362"

    # 3. npu-smi info parser matches truncated chip tokens (910_9362, 910_9382, 950DT_9582) without false positives.
    for sample, expected_sku, expected_drv in (
        ("| npu-smi 25.0.rc1   Version: 25.0.rc1 |\n| 0   910_9362        | OK |", "Ascend910_9362", "25.0.rc1"),
        ("| npu-smi 25.2.0     Version: 25.2.0   |\n| 0   910_9382        | OK |", "Ascend910_9382", "25.2.0"),
        ("| npu-smi 26.3.0     Version: 26.3.0   |\n| 0   950DT_9582      | OK |", "Ascend950DT_9582", "26.3.0"),
        ("| Version: 26.3.0 |\n| 0   Ascend950DT_9582 | OK |", "Ascend950DT_9582", "26.3.0"),
        ("| Version: 25.0.0 |\n| 0   910_93620        | OK |", None, "25.0.0"),
        ("| Version: 25.0.0 |\n| 0   foo9362bar       | OK |", None, "25.0.0"),
    ):
        parsed_sku, parsed_drv = parse_npu_smi_info_output(sample)
        assert parsed_sku == expected_sku, (sample, parsed_sku)
        assert parsed_drv == expected_drv, (sample, parsed_drv)


@pytest.mark.tier0
def test_r22_scaffold_emits_dropin_v2_manifest_with_backend_and_purpose(tmp_path: Path) -> None:
    """R22: scaffold() emits mindie-kernel-dropin/2 carrying explicit backend and release purpose."""
    from mindie_agent.integrations.kernel_bridge import silicon_peaks
    from mindie_agent.kernel.scaffold import scaffold

    ds_cfg = REPO_ROOT / "mindie_agent" / "sim" / "_data" / "model_configs" / "deepseek-v3.json"
    out_dir = tmp_path / "ws_dropin_v2"
    res = scaffold(ds_cfg, silicon_peaks("Ascend950DT_9582"), out_dir, phase="decode")
    manifest_raw = Path(res.manifest_schema).read_text(encoding="utf-8")
    assert "mindie-kernel-dropin/1" not in manifest_raw
    doc = json.loads(manifest_raw)
    assert doc["properties"]["schema"]["const"] == "mindie-kernel-dropin/2"
    assert doc["properties"]["backend"]["const"] == "direct_elf"
    assert doc["properties"]["purpose"]["const"] == "release"
    assert "backend" in doc["required"] and "purpose" in doc["required"]


@pytest.mark.tier0
def test_r39_tile_solve_enforces_available_aiv_feasibility() -> None:
    """R39: Derive feasible AIC/AIV groups from BOTH available_aic & available_aiv; veto 1C2V epilogue when available_aiv=1."""
    # 1. available_aiv=1 with fused epilogue ('silu') MUST reject all 1C2V candidates (needs 2 AIV consumers!).
    prob_aiv1_silu = TileProblem(
        sku="Ascend950DT_9582",
        available_aic=4,
        available_aiv=1,
        role=Role.MAIN,
        phase="decode",
        region="mlp_up",
        shape_bucket=64,
        m=64,
        n=128,
        k=256,
        max_m=64,
        max_n=128,
        max_k=256,
        dtype_a="bf16",
        dtype_b="bf16",
        dtype_out="bf16",
        epilogue="silu",
    )
    assert prob_aiv1_silu.feasible_core_groups(needs_aiv=True) == 0
    assert prob_aiv1_silu.feasible_core_groups(needs_aiv=False) == 4
    res_infeas = solve_tile_problem(prob_aiv1_silu)
    assert res_infeas.status is SolveStatus.EXHAUSTED_INFEASIBLE
    assert not res_infeas.candidates
    assert any(r.category == "insufficient_aiv_allocation" for r in res_infeas.rejections)

    # 2. Pure Cube GEMM (epilogue='none') with available_aiv=1 still solves cleanly via direct L0C->GM!
    prob_aiv1_pure = replace(prob_aiv1_silu, epilogue="none")
    res_pure = solve_tile_problem(prob_aiv1_pure, top_k=2)
    assert res_pure.status is SolveStatus.SOLVED and len(res_pure.candidates) >= 1

    # 3. Partial AIV allocation (16 AIC, 4 AIV -> only 2 1C2V groups!) throttles eff_tflops vs full (16 AIC, 32 AIV).
    prob_throttled = replace(prob_aiv1_silu, available_aic=16, available_aiv=4, m=512, n=512, max_m=512, max_n=512)
    prob_full = replace(prob_throttled, available_aiv=32)
    assert prob_throttled.feasible_core_groups(needs_aiv=True) == 2
    assert prob_full.feasible_core_groups(needs_aiv=True) == 16
    c_throt, r_throt = evaluate_dense_gemm_candidate(
        prob_throttled,
        bm=64, bn=64, bk=64, l0_bk=64, l1_stages=2, l0_stages=2, split_k=1,
        dataflow="output_stationary", core_mapping="swizzle_8x", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_ub_direct",
    )
    c_full, r_full = evaluate_dense_gemm_candidate(
        prob_full,
        bm=64, bn=64, bk=64, l0_bk=64, l1_stages=2, l0_stages=2, split_k=1,
        dataflow="output_stationary", core_mapping="swizzle_8x", panel_order="swizzle_m_n",
        epilogue_path="l0c_to_ub_direct",
    )
    assert r_throt is None and c_throt is not None and r_full is None and c_full is not None
    assert c_throt.estimated_critical_path_us > c_full.estimated_critical_path_us

    # 4. verify_sync_lifecycle directly rejects available_aiv=1 for 1C2V MIX consumers!
    a5_prof = resolve_exact_sku_profile("Ascend950DT_9582")
    sync_bad = verify_sync_lifecycle(
        (
            SyncUse(SyncKind.CROSS_CORE_FLAG, 0, "FIXPIPE", ("aiv0", "aiv1"), 2, 3),
            SyncUse(SyncKind.CROSS_CORE_FLAG, 1, "aiv0", ("FIXPIPE",), 3, 4),
            SyncUse(SyncKind.CROSS_CORE_FLAG, 2, "aiv1", ("FIXPIPE",), 3, 4),
        ),
        a5_prof,
        require_mix_consumers=True,
        available_aiv=1,
    )
    assert sync_bad.valid is False and "sync_insufficient_aiv_allocation" in sync_bad.reason


@pytest.mark.tier0
def test_r51_native_asset_manifest_ssot_and_isolated_launcher_compile(tmp_path: Path) -> None:
    """R51: Single canonical NATIVE_ASSET_MANIFEST includes acl_graph_elf_launcher.hpp and compiles standalone."""
    from mindie_agent.contracts.kernel import NATIVE_ASSET_FILENAMES, NATIVE_ASSET_MANIFEST
    from mindie_agent.kernel.scaffold import _assets

    nat_dir = native_source_dir()
    actual_files = {p.name for p in nat_dir.iterdir() if p.is_file() and p.suffix in {".h", ".hpp", ".cpp"}}
    assert "acl_graph_elf_launcher.hpp" in NATIVE_ASSET_FILENAMES
    assert set(NATIVE_ASSET_FILENAMES) == actual_files

    # Both motif capability table and scaffold asset list include acl_graph_elf_launcher.hpp.
    from mindie_agent.kernel.model_config import RegionKind

    cap_a5 = lookup_motif_capability(MotifKind.PAGED_GATHER_ATTN, KernelBackend.DIRECT_ELF, "Ascend950DT_9582")
    assert any(p.endswith("acl_graph_elf_launcher.hpp") for p in cap_a5.native_assets)
    assert any(p.endswith("acl_graph_elf_launcher.hpp") for p in _assets(RegionKind.MLA, "Ascend950DT_9582"))

    # Copy ONLY the files enumerated in NATIVE_ASSET_MANIFEST into an isolated temp dir and compile launcher!
    cc = shutil.which("clang++") or shutil.which("g++")
    if cc is not None:
        iso_dir = tmp_path / "isolated_native_manifest_only"
        iso_dir.mkdir()
        for entry in NATIVE_ASSET_MANIFEST:
            src_file = nat_dir / entry.filename
            assert src_file.is_file(), f"manifest entry missing on disk: {src_file}"
            shutil.copy2(src_file, iso_dir / entry.filename)
        obj_out = tmp_path / "acl_graph_elf_launcher.o"
        comp = run_owned(
            ProcessSpec(
                (
                    cc,
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fPIC",
                    "-I",
                    str(iso_dir),
                    "-c",
                    str(iso_dir / "acl_graph_elf_launcher.cpp"),
                    "-o",
                    str(obj_out),
                ),
                Deadline.from_timeout(30),
                cwd=iso_dir,
            )
        )
        assert comp.exit_code == 0, f"isolated manifest-only launcher compile failed:\n{comp.stderr.decode()}"
        assert obj_out.is_file() and obj_out.stat().st_size > 0
