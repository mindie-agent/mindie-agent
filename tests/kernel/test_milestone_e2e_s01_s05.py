# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic offline orchestration milestone (Slices 01-05): scaffold -> tile-solve -> build -> A/B/A -> attribution -> rollback.

NOTE: This tier-0 test validates the deterministic offline orchestration, real ELF64 contracts,
attribution, SQLite benefit-ledger persistence, and rollback state machine without NPU hardware.
The corresponding live Ascend hardware S01-S05 milestone (real `mindie kernel jit --plan` CLI,
real `bisheng` compilation, built-in `torch_npu.profiler` capture, real `ExperimentLedger`, and
real native NPU rollback) lives in `tests/kernel/test_jit_live_npu.py`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.factor_contrast import (
    SpecializedSourceEntry,
    SpecializedSourceSet,
)
from mindie_agent.contracts.jit import (
    GraphPinStatus,
    JitCandidateSpec,
    JitSampleKind,
    JitSessionPlan,
)
from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    BuildArtifact,
    BuildManifest,
    BuildMode,
    BuildPurpose,
    DeviceLoad,
    DevicePlan,
    Dispatch,
    DispatchLog,
    ExpectedInvocation,
    InvocationKey,
    LoadLog,
    ParameterABI,
    PromotionVerdict,
    Role,
    TraceSource,
    Worker,
)
from mindie_agent.core.artifacts import RunArtifactRef, VerifiedRunArtifact
from mindie_agent.core.outcome import ExitCode
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.exp.api import ExperimentFingerprint, TrialMeasurement
from mindie_agent.exp.ledger import ExperimentLedger
from mindie_agent.kernel.attribution import verify_jit_run
from mindie_agent.kernel.evaluate import evaluate_universal_bench
from mindie_agent.kernel.jit_session import (
    CompiledCandidateArtifact,
    resolve_candidate_build_request,
    run_jit_session,
)
from mindie_agent.kernel.target_kit.jit_runtime import (
    ControlledElfBackend,
    ShadowValidationCase,
    compute_jit_build_key,
)
from mindie_agent.kernel.tile_solve import load_tile_problem, solve_tile_problem

from .records import ABI, digest, elf

_MODEL_CONFIGS = Path(__file__).resolve().parents[2] / "mindie_agent" / "sim" / "_data" / "model_configs"
_A5_SKU = "Ascend950DT_9582"
_VALIDATION_CASES: tuple[ShadowValidationCase, ...] = (
    ShadowValidationCase("milestone_alt_0", (1.0, 2.0, 3.0, 4.0), (3.0, 5.0, 7.0, 9.0), "contiguous"),
    ShadowValidationCase("milestone_alt_1", (5.0, -1.0, 2.5, 0.5), (11.0, -1.0, 6.0, 2.0), "strided_2x"),
)


def _make_tiled_gemm_kernel(
    *,
    bm: int,
    bn: int,
    bk: int,
    problem_n: int,
    problem_k: int,
    weight_even: float = 1.0,
    weight_odd: float = 3.0,
    bias: float = 1.0,
    trace_log: list[tuple[int, int, int]] | None = None,
):
    """Genuine tiled (BM, BN, BK) GEMM-reduction kernel consuming solved tile parameters."""
    n_span = min(problem_n, 256)
    k_span = min(problem_k, 512)

    def _eval(inputs: Sequence[float], out: list[float], _ro: list[float], _stride: str) -> int:
        count = len(inputs)
        k_tiles_total = 0
        n_tiles_total = 0
        for m0 in range(0, count, bm):
            m_end = min(m0 + bm, count)
            for m in range(m0, m_end):
                x = float(inputs[m])
                total_acc = 0.0
                covered_n = 0
                for n0 in range(0, n_span, bn):
                    bn_len = min(bn, n_span - n0)
                    n_tiles_total += 1
                    col_acc = 0.0
                    covered_k = 0
                    for k0 in range(0, k_span, bk):
                        bk_len = min(bk, k_span - k0)
                        k_tiles_total += 1
                        k_tile_acc = 0.0
                        for kk in range(bk_len):
                            w = weight_odd if ((k0 + kk) & 1) else weight_even
                            k_tile_acc += x * w
                        col_acc += k_tile_acc
                        covered_k += bk_len
                    if covered_k != k_span:
                        return 1
                    total_acc += (col_acc / float(covered_k)) * float(bn_len)
                    covered_n += bn_len
                if covered_n != n_span:
                    return 2
                out[m] = (total_acc / float(covered_n)) + bias
        if trace_log is not None:
            trace_log.append((bm, n_tiles_total, k_tiles_total))
        return 0

    return _eval


class _MilestoneElfCompiler:
    """Real-ELF64 compiler chaining S04 BuildRequest/build_key + compiler resource receipts with S05 physical ELF."""

    def __init__(
        self,
        tmp_path: Path,
        elf_tags: dict[str, int],
        resources_by_candidate: dict[str, tuple[tuple[str, int], ...]] | None = None,
    ) -> None:
        self._tmp = tmp_path
        self._elf_tags = elf_tags
        self._resources_by_candidate = resources_by_candidate or {}
        self._compiled: dict[str, bytes] = {}
        self.requests: dict[str, object] = {}

    def compile_candidate(
        self,
        candidate: JitCandidateSpec,
        *,
        sdk: str,
        cache_root: Path,
        timeout_s: float,
    ) -> CompiledCandidateArtifact:
        del cache_root, timeout_s
        abi = KERNEL_CODEC.loads(Path(candidate.abi_path).read_bytes(), expect=ParameterABI)
        assert isinstance(abi, ParameterABI)
        src = Path(candidate.source_path)
        req = resolve_candidate_build_request(candidate, sdk=sdk, abi=abi, source_path=src)
        self.requests[candidate.candidate_id] = req

        mapping = candidate.symbol_mapping
        key = compute_jit_build_key(
            source=src,
            preprocessed=src.read_bytes() + mapping.physical_entry.encode("utf-8"),
            dependencies=(src.parent / "tile_schedule.hpp",),
            compiler_id="bisheng-15.0.5",
            linker_id="ld.lld-15.0.5",
            sdk=sdk,
            abi=abi,
            mode=req.mode,
            compile_flags=req.compile_flags,
            physical_entry=mapping.physical_entry,
            sku=req.sku,
            template_version=req.template_version,
            constexpr_digest=candidate.constexpr_digest,
            purpose=req.effective_purpose.value,
            backend=req.backend.value,
            lowering_version=req.lowering,
        )
        hdr = src.parent / "tile_schedule.hpp"
        res_tuple = self._resources_by_candidate.get(candidate.candidate_id, ())
        if key in self._compiled:
            cached = self._compiled[key]
            return CompiledCandidateArtifact(
                build_key=key,
                artifact_sha256=hashlib.sha256(cached).hexdigest(),
                elf_bytes=cached,
                abi=abi,
                cache_hit=True,
                dep_check_ms=0.5,
                compile_link_ms=0.0,
                dependency_paths=(src, hdr),
                compiler_resources_bytes=res_tuple,
                tile_candidate_id=candidate.tile_candidate_id or "",
            )
        raw_elf = elf(self._elf_tags[candidate.candidate_id], metadata=mapping.metadata_section_names)
        self._compiled[key] = raw_elf
        return CompiledCandidateArtifact(
            build_key=key,
            artifact_sha256=hashlib.sha256(raw_elf).hexdigest(),
            elf_bytes=raw_elf,
            abi=abi,
            cache_hit=False,
            dep_check_ms=1.1,
            compile_link_ms=14.2,
            dependency_paths=(src, hdr),
            compiler_resources_bytes=res_tuple,
            tile_candidate_id=candidate.tile_candidate_id or "",
        )


@pytest.mark.tier0
def test_milestone_e2e_s01_to_s05_scaffold_tilesolve_build_aba_attribution_and_rollback(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Deterministic offline orchestration milestone: scaffold -> tile-solve -> build -> A/B/A -> attribution -> rollback."""
    # ------------------------------------------------------------------
    # Stage 1: S01/S04 `mindie kernel scaffold` on real qwen3-32b config
    # ------------------------------------------------------------------
    model_cfg = _MODEL_CONFIGS / "qwen3-32b.json"
    assert model_cfg.is_file()
    orders_dir = tmp_path / "scaffold_orders"
    rc_scaf = main(
        [
            "kernel",
            "scaffold",
            "--model-config",
            str(model_cfg),
            "--sku",
            _A5_SKU,
            "--phase",
            "decode",
            "--tokens",
            "96",
            "--context",
            "4096",
            "--out",
            str(orders_dir),
            "--force",
            "--json",
        ]
    )
    assert rc_scaf == ExitCode.OK
    scaf_payload = json.loads(capsys.readouterr().out)["payload"]
    assert scaf_payload["sku"] == _A5_SKU
    scaf_plan_path = orders_dir / "scaffold_plan.json"
    assert scaf_plan_path.is_file()

    # ------------------------------------------------------------------
    # Stage 2: Consume REAL scaffold_plan.json track -> S04 `mindie kernel tile-solve`
    # ------------------------------------------------------------------
    scaf_plan = json.loads(scaf_plan_path.read_text(encoding="utf-8"))
    ffn_track = next(t for t in scaf_plan["tracks"] if isinstance(t.get("geometry"), dict) and "width" in t["geometry"])
    scaffold_region = str(ffn_track["region"])
    scaffold_m = int(scaf_plan["workload"]["tokens"])
    scaffold_n = int(ffn_track["geometry"]["width"])
    scaffold_k = int(scaf_plan["hidden_size"])
    scaffold_aic = int(scaf_plan["peaks"]["aic_count"])
    scaffold_epilogue = "silu" if ffn_track["geometry"].get("gated") else "none"

    problem_doc = {
        "schema": "mindie-tile-problem/1",
        "sku": str(scaf_plan["sku"]),
        "available_aic": scaffold_aic,
        "available_aiv": scaffold_aic * 2,
        "role": "main",
        "phase": str(scaf_plan["workload"]["phase"]),
        "region": scaffold_region,
        "shape_bucket": scaffold_m,
        "m": scaffold_m,
        "n": scaffold_n,
        "k": scaffold_k,
        "max_m": scaffold_m,
        "max_n": scaffold_n,
        "max_k": scaffold_k,
        "dtype_a": "bf16",
        "dtype_b": "bf16",
        "dtype_out": "bf16",
        "epilogue": scaffold_epilogue,
        "max_launches": 2,
        "max_workspace_bytes": 16 * 1024 * 1024,
    }
    problem_path = tmp_path / "tile_problem.json"
    problem_path.write_text(json.dumps(problem_doc, indent=2), encoding="utf-8", newline="\n")
    rplan_dir = tmp_path / "resource_plans"

    rc_solve = main(
        [
            "kernel",
            "tile-solve",
            "--problem",
            str(problem_path),
            "--top-k",
            "4",
            "--emit-resource-plan",
            str(rplan_dir),
            "--json",
        ]
    )
    assert rc_solve == ExitCode.OK
    solve_payload = json.loads(capsys.readouterr().out)["payload"]
    assert solve_payload["status"] == "solved"
    solved_cands = solve_payload["candidates"]
    assert len(solved_cands) >= 2
    tile_a = solved_cands[0]
    tile_b = next(
        c
        for c in solved_cands[1:]
        if (c["bm"], c["bn"], c["bk"]) != (tile_a["bm"], tile_a["bn"], tile_a["bk"])
        or c["dataflow"] != tile_a["dataflow"]
    )
    solved_obj = solve_tile_problem(load_tile_problem(problem_path), top_k=4)
    tile_objs_by_id = {tc.candidate_id: tc for tc in solved_obj.candidates}

    emitted_rplans = sorted(rplan_dir.glob("*.resource_plan.json"))
    assert len(emitted_rplans) >= 2
    rc_chk_res = main(["kernel", "check", "--resources", str(emitted_rplans[0]), "--json"])
    assert rc_chk_res == ExitCode.OK
    chk_res_payload = json.loads(capsys.readouterr().out)["payload"]
    assert len(chk_res_payload["peaks"]) == 5 and all(p["fits"] for p in chk_res_payload["peaks"])

    # Map each solved TileCandidate's exact 5-arena resource plan for R2-33 post-compile verification.
    def _five_arena_usage(tile_id: str) -> tuple[tuple[str, int], ...]:
        tc = tile_objs_by_id[tile_id]
        return tuple((p.memory.value, int(p.required_bytes)) for p in sorted(tc.peaks, key=lambda x: x.memory.value))

    # ------------------------------------------------------------------
    # Stage 3: S04+S05 unified SKU, post-compile resource binding & physical ELF check
    # ------------------------------------------------------------------
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "tile_schedule.hpp").write_text(
        f"constexpr int kScaffoldN = {scaffold_n};\nconstexpr int kScaffoldK = {scaffold_k};\n",
        encoding="utf-8",
        newline="\n",
    )
    asc_path = src_dir / "mlp_epilogue.asc"
    asc_path.write_text('#include "tile_schedule.hpp"\n// clean-room tiled milestone source\n', encoding="utf-8", newline="\n")
    abi_path = src_dir / "abi.json"
    abi_path.write_bytes(KERNEL_CODEC.dumps(ABI))

    cand_a = JitCandidateSpec(
        candidate_id="A",
        logical_entry="mlp_epilogue",
        template_id="mix_1c2v_gemm_v1",
        specialization_params=(
            ("BK", str(tile_a["bk"])),
            ("BM", str(tile_a["bm"])),
            ("BN", str(tile_a["bn"])),
            ("DATAFLOW", str(tile_a["dataflow"])),
        ),
        source_path=str(asc_path),
        abi_path=str(abi_path),
        sku=_A5_SKU,
        purpose="release",
        is_mix=True,
        block_dim=4,
        estimated_hbm_bytes=1024 * 1024,
        workspace_bytes=4096,
        tile_candidate_id=str(tile_a["candidate_id"]),
    )
    cand_diag = JitCandidateSpec(
        candidate_id="B_diag",
        logical_entry="mlp_epilogue",
        template_id="mix_1c2v_gemm_v1",
        specialization_params=(
            ("BK", str(tile_b["bk"])),
            ("BM", str(tile_b["bm"])),
            ("BN", str(tile_b["bn"])),
            ("DATAFLOW", f"{tile_b['dataflow']}_diag"),
        ),
        source_path=str(asc_path),
        abi_path=str(abi_path),
        sku=_A5_SKU,
        purpose="debug_trace",
        is_mix=True,
        block_dim=4,
        estimated_hbm_bytes=1024 * 1024,
        workspace_bytes=4096,
        expect_validation_failure=False,
        tile_candidate_id=str(tile_b["candidate_id"]),
    )
    cand_bad = JitCandidateSpec(
        candidate_id="B_bad",
        logical_entry="mlp_epilogue",
        template_id="mix_1c2v_gemm_v1",
        specialization_params=(
            ("BK", str(tile_b["bk"])),
            ("BM", str(tile_b["bm"])),
            ("BN", str(tile_b["bn"])),
            ("DATAFLOW", f"{tile_b['dataflow']}_bad"),
        ),
        source_path=str(asc_path),
        abi_path=str(abi_path),
        sku=_A5_SKU,
        purpose="release",
        is_mix=True,
        block_dim=4,
        estimated_hbm_bytes=1024 * 1024,
        workspace_bytes=4096,
        expect_validation_failure=True,
        tile_candidate_id=str(tile_b["candidate_id"]),
    )
    cand_good = JitCandidateSpec(
        candidate_id="B_good",
        logical_entry="mlp_epilogue",
        template_id="mix_1c2v_gemm_v1",
        specialization_params=(
            ("BK", str(tile_b["bk"])),
            ("BM", str(tile_b["bm"])),
            ("BN", str(tile_b["bn"])),
            ("DATAFLOW", str(tile_b["dataflow"])),
        ),
        source_path=str(asc_path),
        abi_path=str(abi_path),
        sku=_A5_SKU,
        purpose="release",
        is_mix=True,
        block_dim=4,
        estimated_hbm_bytes=1024 * 1024,
        workspace_bytes=4096,
        tile_candidate_id=str(tile_b["candidate_id"]),
    )

    res_by_cid = {
        "A": _five_arena_usage(str(tile_a["candidate_id"])),
        "B_diag": _five_arena_usage(str(tile_b["candidate_id"])),
        "B_bad": _five_arena_usage(str(tile_b["candidate_id"])),
        "B_good": _five_arena_usage(str(tile_b["candidate_id"])),
    }
    compiler = _MilestoneElfCompiler(tmp_path, {"A": 11, "B_diag": 13, "B_bad": 15, "B_good": 19}, res_by_cid)
    # Verify real ELF64 passes `mindie kernel check --elf ... --entry <physical_entry> --abi ...`
    comp_a_preview = compiler.compile_candidate(cand_a, sdk="cann-9.3.0.P253", cache_root=tmp_path / "pre", timeout_s=10.0)
    elf_preview_path = tmp_path / "a_preview.elf"
    elf_preview_path.write_bytes(comp_a_preview.elf_bytes)
    rc_chk_elf = main(
        [
            "kernel",
            "check",
            "--elf",
            str(elf_preview_path),
            "--abi",
            str(abi_path),
            "--entry",
            cand_a.symbol_mapping.physical_entry,
            "--json",
        ]
    )
    assert rc_chk_elf == ExitCode.OK
    chk_elf_payload = json.loads(capsys.readouterr().out)["payload"]
    assert chk_elf_payload["abi_checked"] is True
    assert chk_elf_payload["mix"] == [cand_a.symbol_mapping.physical_entry]

    # ------------------------------------------------------------------
    # Stage 4: ONE continuous JitRuntime lifecycle:
    # A -> B_diag (blocked) -> B_bad (rejected, graph A intact) -> B_good -> in-same-runtime rollback to resident A!
    # ------------------------------------------------------------------
    session_compiler = _MilestoneElfCompiler(
        tmp_path, {"A": 11, "B_diag": 13, "B_bad": 15, "B_good": 19}, res_by_cid
    )
    plan = JitSessionPlan(
        session_id="milestone-s01-s05",
        sku=_A5_SKU,
        worker_id="milestone-worker-0",
        device_id=0,
        role=Role.MAIN,
        phase=str(scaf_plan["workload"]["phase"]),
        region=scaffold_region,
        bucket=scaffold_m,
        hbm_budget_bytes=64 * 1024 * 1024,
        cache_root=str(tmp_path / "jit_cache"),
        sdk="cann-9.3.0.P253",
        candidates=(cand_a, cand_diag, cand_bad, cand_good),
        sequence=("A", "B_diag", "B_bad", "B_good"),
        baseline_hbm_used_bytes=256 * 1024,
        graph_pool_bytes_per_gen=128 * 1024,
        shadow_state_bytes=64 * 1024,
        capture_temp_bytes=64 * 1024,
        reuse_resident_baseline=True,
        verify_rollback=True,
    )
    trace_a: list[tuple[int, int, int]] = []
    trace_b: list[tuple[int, int, int]] = []
    backend = ControlledElfBackend(
        kernel_fns={
            cand_a.symbol_mapping.physical_entry: _make_tiled_gemm_kernel(
                bm=int(tile_a["bm"]),
                bn=int(tile_a["bn"]),
                bk=int(tile_a["bk"]),
                problem_n=scaffold_n,
                problem_k=scaffold_k,
                trace_log=trace_a,
            ),
            cand_diag.symbol_mapping.physical_entry: _make_tiled_gemm_kernel(
                bm=int(tile_b["bm"]),
                bn=int(tile_b["bn"]),
                bk=int(tile_b["bk"]),
                problem_n=scaffold_n,
                problem_k=scaffold_k,
            ),
            cand_bad.symbol_mapping.physical_entry: _make_tiled_gemm_kernel(
                bm=int(tile_b["bm"]),
                bn=int(tile_b["bn"]),
                bk=int(tile_b["bk"]),
                problem_n=scaffold_n,
                problem_k=scaffold_k,
                weight_even=2.0,
                weight_odd=4.0,
                bias=9.0,
            ),
            cand_good.symbol_mapping.physical_entry: _make_tiled_gemm_kernel(
                bm=int(tile_b["bm"]),
                bn=int(tile_b["bn"]),
                bk=int(tile_b["bk"]),
                problem_n=scaffold_n,
                problem_k=scaffold_k,
                trace_log=trace_b,
            ),
        }
    )
    report = run_jit_session(
        plan,
        backend=backend,
        compiler=session_compiler,
        validation_cases=_VALIDATION_CASES,
        capture_graph=True,
        tile_candidates_by_id=tile_objs_by_id,
    )
    assert report.passed
    assert report.rollback_verified is True
    assert report.attribution_verified
    assert report.attribution_problems == ()
    assert report.measured_work_ms is not None and report.measured_work_ms >= 0.0
    assert report.cleanup_duration_ms is not None and report.cleanup_duration_ms >= 0.0
    assert all(rc == 0 for _, rc in report.live_refcounts_at_exit)
    assert report.specialized_source_set is not None
    assert report.specialized_source_set.effective_source_digest != plan.plan_sha256
    ss_names = {Path(e.logical_path).name for e in report.specialized_source_set.entries}
    assert {"mlp_epilogue.asc", "tile_schedule.hpp"}.issubset(ss_names)
    # Confirm BOTH solved tile kernels genuinely executed their tiled (BM, BN, BK) schedules!
    assert len(trace_a) >= 2 and len(trace_b) >= 2

    sw_a1, sw_diag, sw_bad, sw_good, sw_rollback = report.swaps
    assert sw_a1.published and sw_a1.admitted_to_benefit_ledger
    assert sw_a1.pin_status is GraphPinStatus.PINNED
    assert sw_a1.resource_check is not None and sw_a1.resource_check.verified is True

    # B_diag (debug_trace): blocked from publish & benefit ledger, baseline A intact!
    assert not sw_diag.published
    assert not sw_diag.admitted_to_benefit_ledger
    assert sw_diag.error_code == "NON_RELEASE_PUBLISH_BLOCKED"
    assert sw_diag.baseline_intact

    # B_bad (deliberately failing math): fails shadow validation, never publishes, never pollutes A!
    assert not sw_bad.published
    assert not sw_bad.admitted_to_benefit_ledger
    assert sw_bad.validation is not None and not sw_bad.validation.passed
    assert sw_bad.error_code == "SHADOW_VALIDATION_FAILED"
    assert sw_bad.baseline_intact

    # B_good: published, balanced paired AB/BA with independent device & host timing, post-compile verified!
    assert sw_good.published and sw_good.admitted_to_benefit_ledger
    assert sw_good.resource_check is not None and sw_good.resource_check.verified is True
    assert sw_good.paired_abba is not None and sw_good.paired_abba.pair_valid
    assert sw_good.paired_abba.order_ab_baseline_device_ms is not None
    assert sw_good.paired_abba.order_ab_candidate_device_ms is not None
    assert sw_good.paired_abba.order_ab_baseline_host_ms is not None
    assert sw_good.paired_abba.profiler_instrumented is False
    assert sw_good.build_key != sw_a1.build_key
    assert sw_good.physical_entry != sw_a1.physical_entry

    # In-same-runtime rollback restored EXACT resident baseline A (same module_generation & graph_generation)!
    assert sw_rollback.rolled_back is True and sw_rollback.published is True
    assert sw_rollback.candidate_id == "A"
    assert sw_rollback.module_generation == sw_a1.module_generation
    assert sw_rollback.graph_generation == sw_a1.graph_generation
    assert sw_rollback.pin_status is GraphPinStatus.PINNED

    # Append-only SQLite benefit ledger contains ONLY verified release swaps (excludes B_diag, B_bad & rollback)!
    benefit_db = tmp_path / "jit_cache" / "jit-benefit-ledger.sqlite3"
    assert benefit_db.is_file()
    conn = open_database(benefit_db, policy=SqlitePolicy(readonly=True))
    assert conn is not None
    try:
        admitted_cids = [
            row[0]
            for row in conn.execute("SELECT candidate_id FROM jit_benefit_admissions ORDER BY swap_index").fetchall()
        ]
    finally:
        conn.close()
    assert admitted_cids == ["A", "B_good"]

    # Persist DISTINCT per-arm measurement evidence into ExperimentLedger (never reusing bare artifact_sha256!).
    exp_ledger = ExperimentLedger(tmp_path / "exp_ledger" / "exp-ledger.sqlite3")
    exp_ledger.init_campaign(
        "offline-milestone-s01-s05",
        goal="Verify offline S01-S05 continuous lifecycle with distinct per-arm evidence",
        metric_name="step_latency_ms",
        unit="ms",
        direction="minimize",
        min_speedup_ratio=1.0,
    )
    ab_evidence_path = tmp_path / "arm_ab_evidence.json"
    ba_evidence_path = tmp_path / "arm_ba_evidence.json"
    ab_payload = {
        "schema": "mindie-jit-arm-evidence/1",
        "arm": "AB",
        "session_id": plan.session_id,
        "plan_sha256": plan.plan_sha256,
        "candidate_artifact_sha256": sw_good.artifact_sha256,
        "baseline_ms": sw_good.paired_abba.order_ab_baseline_ms,
        "candidate_ms": sw_good.paired_abba.order_ab_candidate_ms,
        "baseline_device_ms": sw_good.paired_abba.order_ab_baseline_device_ms,
        "candidate_device_ms": sw_good.paired_abba.order_ab_candidate_device_ms,
    }
    ba_payload = {
        "schema": "mindie-jit-arm-evidence/1",
        "arm": "BA",
        "session_id": plan.session_id,
        "plan_sha256": plan.plan_sha256,
        "candidate_artifact_sha256": sw_good.artifact_sha256,
        "baseline_ms": sw_good.paired_abba.order_ba_baseline_ms,
        "candidate_ms": sw_good.paired_abba.order_ba_candidate_ms,
        "baseline_device_ms": sw_good.paired_abba.order_ba_baseline_device_ms,
        "candidate_device_ms": sw_good.paired_abba.order_ba_candidate_device_ms,
    }
    ab_bytes = json.dumps(ab_payload, sort_keys=True).encode("utf-8")
    ba_bytes = json.dumps(ba_payload, sort_keys=True).encode("utf-8")
    ab_evidence_path.write_bytes(ab_bytes)
    ba_evidence_path.write_bytes(ba_bytes)
    ab_ev_sha = hashlib.sha256(ab_bytes).hexdigest()
    ba_ev_sha = hashlib.sha256(ba_bytes).hexdigest()
    assert ab_ev_sha != ba_ev_sha
    assert ab_ev_sha != sw_good.artifact_sha256 and ba_ev_sha != sw_good.artifact_sha256
    exp_ledger.record_experiment(
        "offline-milestone-s01-s05",
        exp_id="jit-b-good",
        hypothesis="Admit verified tiled B_good swap with independent AB/BA evidence",
        fingerprint=ExperimentFingerprint(
            source_digest=f"sha256:{report.specialized_source_set.effective_source_digest}",
            git_head="0" * 40,
            dirty=False,
            config_key=f"jit:{sw_good.build_key[:16]}",
            specialized_source_set=report.specialized_source_set,
        ),
        trials=(
            TrialMeasurement(
                round_index=1,
                order="AB",
                baseline_metric=max(1e-6, sw_good.paired_abba.order_ab_baseline_ms),
                candidate_metric=max(1e-6, sw_good.paired_abba.order_ab_candidate_ms),
                evidence_sha256=ab_ev_sha,
            ),
            TrialMeasurement(
                round_index=2,
                order="BA",
                baseline_metric=max(1e-6, sw_good.paired_abba.order_ba_baseline_ms),
                candidate_metric=max(1e-6, sw_good.paired_abba.order_ba_candidate_ms),
                evidence_sha256=ba_ev_sha,
            ),
        ),
        compile_ok=True,
        oracle_passed=True,
        build_purpose="release",
    )
    assert [r.exp_id for r in exp_ledger.list_experiments("offline-milestone-s01-s05")] == ["jit-b-good"]

    # Latency summaries strictly separate cold start and uncompiled new-tile compile (with failed variants preserved).
    summary_by_kind = {s.sample_kind: s for s in report.latency_summaries}
    assert JitSampleKind.COLD_START in summary_by_kind
    assert JitSampleKind.NEW_TILE_COMPILE in summary_by_kind
    new_tile_sum = summary_by_kind[JitSampleKind.NEW_TILE_COMPILE]
    assert new_tile_sum.valid_count == 1 and new_tile_sum.failed_count == 2
    assert new_tile_sum.p95_ms is not None and new_tile_sum.p95_ms < 15_000.0
    assert new_tile_sum.meets_15s_p95_threshold is False  # Failed variants are never dropped!

    # Reverse attribution maps every observed device task back to exact physical ELF SHA across A -> B_good -> rollback A.
    attributed_shas = {att.device_sha256 for att in report.attributions}
    assert attributed_shas == {sw_a1.artifact_sha256, sw_good.artifact_sha256}
    assert sw_bad.artifact_sha256 not in attributed_shas
    assert sw_diag.artifact_sha256 not in attributed_shas

    # Paired AB/BA universal bench gate rejects non-release build_purpose and accepts verified release speedup.
    base_receipt: dict[str, object] = {
        "schema": "mindie-universal-bench/1",
        "kernel_name": "mlp_epilogue",
        "backend": "direct_elf",
        "artifact_sha256": sw_good.artifact_sha256,
        "build_purpose": "release",
        "timing": {
            "baseline_us": 120.0,
            "candidate_us": 85.0,
            "order_effect_pct": 0.4,
            "cold_l2": True,
            "achieved_cold_l2": True,
            "blocks": [
                {"order": "AB", "baseline_us": 120.0, "candidate_us": 85.0},
                {"order": "BA", "baseline_us": 121.0, "candidate_us": 84.5},
                {"order": "AB", "baseline_us": 119.5, "candidate_us": 85.2},
                {"order": "BA", "baseline_us": 120.5, "candidate_us": 84.8},
            ],
        },
        "parity": {
            "passed": True,
            "relative_l2": 1e-6,
            "cosine": 1.0,
            "max_abs": 1e-6,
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
    assert evaluate_universal_bench(base_receipt, min_speedup=1.15).promotion_verdict is PromotionVerdict.PASS
    diag_receipt = dict(base_receipt, build_purpose="debug_trace")
    assert evaluate_universal_bench(diag_receipt, min_speedup=1.15).promotion_verdict is PromotionVerdict.FAIL

    # Attribution gate (`verify_jit_run`) rejects an otherwise-valid run whose BuildArtifact has non-release purpose!
    worker_nr = Worker("nr-run", "r0", "w0", 0, "ctx0", 0)
    phys_nr = cand_a.symbol_mapping.physical_entry
    non_rel_art = BuildArtifact(
        build_key=sw_a1.build_key,
        artifact_sha256=sw_a1.artifact_sha256,
        entries=(phys_nr,),
        abi=ABI,
        mode=BuildMode.RELEASE,
        sku=_A5_SKU,
        purpose=BuildPurpose.DEBUG_TRACE,
    )
    nr_spec_set = SpecializedSourceSet.from_entries(
        base_repo_source_sha256=digest(b"milestone-nr-check"),
        generator_id="milestone-nr-test",
        template_version="1",
        compile_inputs_sha256=digest(b"milestone-nr-compile"),
        entries=(
            SpecializedSourceEntry(
                logical_path="mlp_epilogue.asc",
                role="primary_source",
                content_sha256=hashlib.sha256(asc_path.read_bytes()).hexdigest(),
                size_bytes=len(asc_path.read_bytes()),
            ),
        ),
    )
    source_sha = nr_spec_set.effective_source_digest
    raw_elf_a = session_compiler.compile_candidate(cand_a, sdk="cann-9.3.0.P253", cache_root=tmp_path / "nr", timeout_s=10.0).elf_bytes
    inv_nr = InvocationKey(worker_nr, Role.MAIN, "decode", 96, 1, 0, "mlp_up_proj", None, 0)
    load_nr = DeviceLoad(
        worker=worker_nr,
        entry=phys_nr,
        device_sha256=sw_a1.artifact_sha256,
        abi_sha256=ABI.digest,
        module_generation=1,
        function_generation=1,
        load_rc=0,
        lookup_rc=0,
        loaded_ns=1_000,
        unloaded_ns=10_000,
    )
    disp_nr = Dispatch(inv_nr, 1, 1, 3, 7, 2_000, 4_000)
    csv_nr = (
        "Device_id,Task ID,Stream ID,Op Name,Task Type,Task Start Time(us),Task Duration(us),Model ID\n"
        f"0,7,3,{phys_nr},MIX_AIC,2.023,1.125,4294967295\n"
    ).encode()

    def _pack(kind: str, rel: str, content: bytes) -> VerifiedRunArtifact:
        return VerifiedRunArtifact(
            RunArtifactRef(
                kind=kind,
                schema=f"mindie-{kind}/1",
                path=rel,
                sha256=hashlib.sha256(content).hexdigest(),
                created_at="2026-12-19T00:00:00Z",
                run_id="nr-run",
            ),
            content,
        )

    nr_refs = (
        _pack("device_plan", "plan.json", KERNEL_CODEC.dumps(DevicePlan(source_sha, (ExpectedInvocation(inv_nr, sw_a1.build_key, phys_nr),), specialized_source_set=nr_spec_set))),
        _pack("device_build_manifest", "build.json", KERNEL_CODEC.dumps(BuildManifest(source_sha, (non_rel_art,), specialized_source_set=nr_spec_set))),
        _pack("device_loads", "loads.json", KERNEL_CODEC.dumps(LoadLog((load_nr,)))),
        _pack("device_dispatch", "dispatch.json", KERNEL_CODEC.dumps(DispatchLog((), (disp_nr,), (TraceSource(worker_nr, digest(csv_nr)),)))),
        _pack("device_trace", "op_summary.csv", csv_nr),
        _pack("device_elf", "a.elf", raw_elf_a),
    )
    nr_ver, nr_atts = verify_jit_run(nr_refs, "nr-run", source_sha)
    assert not nr_ver.verified
    assert nr_atts == ()
    assert any("non_release_artifact:" in p for p in nr_ver.problems)
