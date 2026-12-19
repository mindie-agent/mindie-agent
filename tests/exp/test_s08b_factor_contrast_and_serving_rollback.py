# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock real-artifact Slice 08B veto suite.

Covers every W3 Slice 08B invariant using real Git repositories, real SQLite WAL
databases (including concurrent threads), real ELF byte files, the real
`l4-deepgemm-ascend` corpus JSON, real CSV traces, and real CLI invocations:
1. Same-source JIT tuning honest specialized-source digest vs tag/digest forgery.
2. Pipe-drop diagnostic blocked from FactorContrast, AB gate, and promotion.
3. Canonical corpus factor registry, alias polarity, single-factor isolation,
   op-pipe mechanism check (no zero fabrication), and 2x2 interaction.
4. Hand-filled / synthesized host-gap rejection vs measured trace provenance.
5. End-to-end real loaded-SHA & submission evidence propagation (Direct-ELF +
   Overlay + Attribution + Evaluate) — regex discovery-only & CLI SHA non-substitution.
6. Missing rank fail-closed across multi-rank traces, hit receipts, workload alignment,
   and Direct-ELF attribution.
7. Complete 8-dimension step workload alignment + both-missing rejection.
8. Serving AB/BA regression -> promotion rejection + mandatory verified rollback.
9. Atomic FactorContrast + SearchJournal binding inside SQLite BEGIN IMMEDIATE with
   strict monotonic journal_rev, stale revision conflict, idempotent retry, and
   real multi-thread SQLite WAL contention.
10. Real `mindie exp factor-contrast` CLI invocations.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from mindie_agent.contracts.factor_contrast import (
    CANONICAL_FACTOR_IDS,
    SERVING_CLIENT_TRIALS_SCHEMA,
    SERVING_ROLLBACK_RECEIPT_SCHEMA,
    CompileInputsSpec,
    HostGapProvenance,
    OpPipeCounterSnapshot,
    OpPipeEvidenceRef,
    ServingComparisonManifest,
    ServingMetricsSnapshot,
    SpecializedSourceSet,
    StepWorkloadSignature,
    WorkloadRole,
    resolve_canonical_factor,
    validate_single_factor_isolation,
    verify_specialized_source_distinctness,
    verify_step_workload_alignment,
)
from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    BuildManifest,
    DeviceLoad,
    DevicePlan,
    LoadLog,
    PromotionVerdict,
    Worker,
)
from mindie_agent.core.artifacts import RunArtifactRef
from mindie_agent.core.outcome import ExitCode, PreconditionError
from mindie_agent.exp.api import LoadedNativeLib, MetricDirection, TrialMeasurement
from mindie_agent.exp.cli import run_cli as run_exp_cli
from mindie_agent.exp.evaluator import evaluate_ab_gate
from mindie_agent.exp.factor_contrast import (
    FactorContrastStore,
    compute_factorial_interaction_2x2,
    evaluate_op_pipe_mechanism,
    evaluate_rollback_verification,
    evaluate_serving_ab_rollback,
    load_canonical_factor_corpus,
    parse_serving_acceptance_spec_payload,
)
from mindie_agent.exp.journal import SearchJournal
from mindie_agent.exp.ledger import (
    EvidenceIntent,
    ExperimentLedger,
    build_experiment_fingerprint,
    build_specialized_source_set_from_files,
)
from mindie_agent.integrations.kernel_bridge import read_bundle
from mindie_agent.kernel.attribution import verify_hit_receipt_against_device_loads, verify_run
from mindie_agent.kernel.evaluate import (
    UNIVERSAL_BENCH_SCHEMA,
    evaluate_universal_bench,
    extract_multi_rank_service_trace_delta,
    extract_service_trace_delta,
)
from mindie_agent.kernel.target_kit.direct_elf_harness import (
    ElfLoadEvidence,
    ElfSubmissionEvent,
    load_direct_elf_kernel,
    measure_elf_bytes_sha256,
)
from mindie_agent.kernel.target_kit.overlay_stacker import (
    KernelHitTracker,
    OverlayLayerSpec,
    build_symlink_overlay,
    verify_hit_receipt,
)

from kernel.records import ABI, elf
from kernel.records import run as make_device_run

_TEST_RUN_ID = "s08b-run-001"
_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64
_SHA_D = "d" * 64
_SHA_E = "e" * 64


def _init_git_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test User"], check=True)
    (repo / "kernel.asc").write_text("// base kernel template\nint main() { return 0; }\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "kernel.asc"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
    return repo


def _paired_trials(
    *,
    base_digest: str,
    cand_digest: str,
    cand_id: str,
    config_key: str,
    workload_id: str = "wl-decode-128",
    metric_name: str = "latency_us",
    direction: MetricDirection = "minimize",
    unit: str = "us",
    base_val: float = 100.0,
    cand_val: float = 80.0,
    blocks: int = 6,
) -> tuple[TrialMeasurement, ...]:
    rows: list[TrialMeasurement] = []
    for idx in range(1, blocks + 1):
        order: Literal["AB", "BA"] = "AB" if idx % 2 == 1 else "BA"
        b_hash = hashlib.sha256(f"base-{cand_id}-{idx}".encode()).hexdigest()
        c_hash = hashlib.sha256(f"cand-{cand_id}-{idx}".encode()).hexdigest()
        rows.append(
            TrialMeasurement(
                round_index=idx,
                order=order,
                baseline_metric=base_val + (idx % 2) * 0.2,
                candidate_metric=cand_val + (idx % 2) * 0.1,
                baseline_status="completed",
                candidate_status="completed",
                evidence_sha256=hashlib.sha256(f"pair-{cand_id}-{idx}".encode()).hexdigest(),
                block_id=f"blk-{idx}",
                baseline_evidence_sha256=b_hash,
                candidate_evidence_sha256=c_hash,
                baseline_source_digest=base_digest,
                candidate_source_digest=cand_digest,
                candidate_id=cand_id,
                config_key=config_key,
                workload_id=workload_id,
                metric_name=metric_name,
                direction=direction,
                unit=unit,
                baseline_run_id=f"run-b-{cand_id}-{idx}",
                candidate_run_id=f"run-c-{cand_id}-{idx}",
                card_seconds=1.5,
            )
        )
    return tuple(rows)


def _evidence_intent_for_trials(
    ledger: ExperimentLedger,
    exp_id: str,
    trials: tuple[TrialMeasurement, ...],
) -> EvidenceIntent:
    payload = {
        "schema": "mindie-exp-record/1",
        "trials": [
            {
                "round_index": t.round_index,
                "order": t.order,
                "baseline_metric": t.baseline_metric,
                "candidate_metric": t.candidate_metric,
                "baseline_status": t.baseline_status,
                "candidate_status": t.candidate_status,
                "evidence_sha256": t.evidence_sha256,
                "thermal_throttled": t.thermal_throttled,
                "card_seconds": t.card_seconds,
                "block_id": t.block_id,
                "baseline_evidence_sha256": t.baseline_evidence_sha256,
                "candidate_evidence_sha256": t.candidate_evidence_sha256,
                "baseline_source_digest": t.baseline_source_digest,
                "candidate_source_digest": t.candidate_source_digest,
                "candidate_id": t.candidate_id,
                "config_key": t.config_key,
                "workload_id": t.workload_id,
                "metric_name": t.metric_name,
                "direction": t.direction,
                "unit": t.unit,
                "baseline_run_id": t.baseline_run_id,
                "candidate_run_id": t.candidate_run_id,
            }
            for t in trials
        ],
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    path = ledger.evidence_path(digest)
    ref = RunArtifactRef(
        kind="exp_evidence",
        schema="mindie-exp-record/1",
        path=str(path),
        sha256=digest,
        created_at="",
        exp_id=exp_id,
    )
    return EvidenceIntent(ref, raw)


def _make_step_sig(
    step_id: str = "1",
    rank: int = 0,
    *,
    role: WorkloadRole = "decode",
    ctx_lengths: tuple[int, ...] = (1024, 2048),
    effective_rows: int = 64,
    concurrency: int = 16,
    graph_bucket: int | None = 64,
    quant_recipe: str = "w8a8",
    kv_layout: str = "paged_nz_b128",
    kv_usage_blocks: int = 512,
    mtp_accepted_tokens: int = 2,
) -> StepWorkloadSignature:
    return StepWorkloadSignature(
        step_id=step_id,
        rank=rank,
        role=role,
        ctx_lengths=ctx_lengths,
        effective_rows=effective_rows,
        concurrency=concurrency,
        graph_bucket=graph_bucket,
        quant_recipe=quant_recipe,
        kv_layout=kv_layout,
        kv_usage_blocks=kv_usage_blocks,
        mtp_accepted_tokens=mtp_accepted_tokens,
    )


def _write_full_workload_csv(
    path: Path,
    rows: list[dict[str, object]],
) -> Path:
    cols = [
        "Step ID",
        "Rank",
        "Role",
        "Context Lengths",
        "Effective Rows",
        "Concurrency",
        "Graph Bucket",
        "Quant Recipe",
        "KV Layout",
        "KV Usage Blocks",
        "MTP Accepted Tokens",
        "Name",
        "Type",
        "Start Time(us)",
        "Duration(us)",
    ]
    if rows:
        for extra_col in ("Run ID", "Comparison ID"):
            if extra_col in rows[0]:
                cols.append(extra_col)
    lines = [",".join(cols)]
    for row in rows:
        lines.append(",".join(str(row[c]) for c in cols))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _serving_metrics(
    *,
    ttft_p50_ms: float = 20.0,
    ttft_p95_ms: float = 28.0,
    tpot_p50_ms: float = 12.0,
    tpot_p95_ms: float = 15.0,
    throughput_tok_s: float = 1200.0,
    error_rate: float = 0.0,
    peak_hbm_bytes: int = 40 * 1024**3,
    task_quality_score: float = 0.995,
) -> ServingMetricsSnapshot:
    return ServingMetricsSnapshot(
        ttft_p50_ms=ttft_p50_ms,
        ttft_p95_ms=ttft_p95_ms,
        tpot_p50_ms=tpot_p50_ms,
        tpot_p95_ms=tpot_p95_ms,
        throughput_tok_s=throughput_tok_s,
        error_rate=error_rate,
        peak_hbm_bytes=peak_hbm_bytes,
        task_quality_score=task_quality_score,
    )


def _write_client_trials_json(
    path: Path,
    *,
    tag: str,
    run_id: str | None = None,
    comparison_id: str | None = None,
    request_stream_sha256: str = _SHA_D,
    arm: Literal["baseline", "candidate", "rollback"] = "baseline",
    request_prefix: str | None = None,
    ttft_ms: float = 20.0,
    tpot_ms: float = 12.0,
    throughput_tok_s: float = 1200.0,
    error_count: int = 0,
    peak_hbm_bytes: int = 40_000_000_000,
    task_quality_score: float = 0.995,
    n_ok: int = 10,
    base_start_s: float = 1000.0,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    trials: list[dict[str, object]] = []
    tokens_per_req = 120
    per_req_dur = float(tokens_per_req) / throughput_tok_s
    req_pfx = request_prefix or comparison_id or tag
    eff_run_id = run_id or f"{tag}-run"
    for idx in range(n_ok):
        pair_order = "AB" if idx % 2 == 0 else "BA"
        if arm == "baseline":
            start_s = base_start_s + idx * 20.0 + (0.0 if pair_order == "AB" else 10.0)
        elif arm == "candidate":
            start_s = base_start_s + idx * 20.0 + (10.0 if pair_order == "AB" else 0.0)
        else:
            start_s = base_start_s + 10_000.0 + idx * 20.0
        end_s = start_s + per_req_dur
        row: dict[str, object] = {
            "request_id": f"{req_pfx}-ok-{idx}",
            "status": "ok",
            "start_ts_s": start_s,
            "end_ts_s": end_s,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "output_tokens": tokens_per_req,
            "duration_s": per_req_dur,
            "peak_hbm_bytes": peak_hbm_bytes,
            "task_quality_score": task_quality_score,
        }
        if arm != "rollback":
            row["pair_order"] = pair_order
        trials.append(row)
    for idx in range(error_count):
        pair_order = "AB" if (n_ok + idx) % 2 == 0 else "BA"
        slot = n_ok + idx
        if arm == "baseline":
            start_s = base_start_s + slot * 20.0 + (0.0 if pair_order == "AB" else 10.0)
        elif arm == "candidate":
            start_s = base_start_s + slot * 20.0 + (10.0 if pair_order == "AB" else 0.0)
        else:
            start_s = base_start_s + 10_000.0 + slot * 20.0
        row = {
            "request_id": f"{req_pfx}-err-{idx}",
            "status": "error",
            "start_ts_s": start_s,
            "end_ts_s": start_s + 0.1,
            "peak_hbm_bytes": peak_hbm_bytes,
        }
        if arm != "rollback":
            row["pair_order"] = pair_order
        trials.append(row)
    payload: dict[str, object] = {
        "schema": SERVING_CLIENT_TRIALS_SCHEMA,
        "run_id": eff_run_id,
        "arm": arm,
        "request_stream_sha256": request_stream_sha256,
        "trials": trials,
    }
    if comparison_id is not None:
        payload["comparison_id"] = comparison_id
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _write_serving_trace_csv(
    path: Path,
    *,
    rank: int = 0,
    kernel_name: str,
    span_us: float,
    kernel_union_us: float,
    run_id: str = "srv-trace-run",
    comparison_id: str | None = None,
    step_id: str = "1",
    role: str = "decode",
    ctx_lengths: str = "1024;2048",
    effective_rows: int = 64,
    concurrency: int = 16,
    graph_bucket: int = 64,
    quant_recipe: str = "w8a8",
    kv_layout: str = "paged_nz_b128",
    kv_usage_blocks: int = 512,
    mtp_accepted_tokens: int = 2,
    start_offset_us: float = 1000.0,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    half = kernel_union_us / 2.0
    gap = span_us - kernel_union_us
    extra: dict[str, object] = {"Run ID": run_id}
    if comparison_id is not None:
        extra["Comparison ID"] = comparison_id
    rows = [
        {
            "Step ID": step_id,
            "Rank": rank,
            "Role": role,
            "Context Lengths": ctx_lengths,
            "Effective Rows": effective_rows,
            "Concurrency": concurrency,
            "Graph Bucket": graph_bucket,
            "Quant Recipe": quant_recipe,
            "KV Layout": kv_layout,
            "KV Usage Blocks": kv_usage_blocks,
            "MTP Accepted Tokens": mtp_accepted_tokens,
            "Name": f"{kernel_name}_0",
            "Type": "CustomOp",
            "Start Time(us)": f"{start_offset_us:.3f}",
            "Duration(us)": f"{half:.3f}",
            **extra,
        },
        {
            "Step ID": step_id,
            "Rank": rank,
            "Role": role,
            "Context Lengths": ctx_lengths,
            "Effective Rows": effective_rows,
            "Concurrency": concurrency,
            "Graph Bucket": graph_bucket,
            "Quant Recipe": quant_recipe,
            "KV Layout": kv_layout,
            "KV Usage Blocks": kv_usage_blocks,
            "MTP Accepted Tokens": mtp_accepted_tokens,
            "Name": f"{kernel_name}_1",
            "Type": "CustomOp",
            "Start Time(us)": f"{start_offset_us + half + gap:.3f}",
            "Duration(us)": f"{half:.3f}",
            **extra,
        },
    ]
    return _write_full_workload_csv(path, rows)


def _write_rank_hit_receipt(
    path: Path,
    *,
    run_id: str,
    rank: int,
    kernel_id: str | None,
    loaded_sha256: str | None,
    hits: int = 8,
    overlay_sha256: str | None = None,
    extra_kernels: tuple[tuple[str, str | None, int], ...] = (),
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tracker = KernelHitTracker(
        register_atexit=False,
        run_id=run_id,
        overlay_sha256=overlay_sha256,
        worker_rank=rank,
        worker_incarnation=f"worker-r{rank}-inc1",
    )
    if kernel_id is not None:
        for _ in range(hits):
            tracker.record(
                kernel_id,
                shape=(64, 128),
                backend="direct_elf",
                phase="runtime_exec",
                loaded_artifact_sha256=loaded_sha256,
                entry=kernel_id,
                bucket=64,
            )
    for extra_kid, extra_sha, extra_hits in extra_kernels:
        for _ in range(extra_hits):
            tracker.record(
                extra_kid,
                shape=(64, 128),
                backend="direct_elf",
                phase="runtime_exec",
                loaded_artifact_sha256=extra_sha,
                entry=extra_kid,
                bucket=64,
            )
    return tracker.write_receipt(path)


def _write_rollback_bundle(
    root: Path,
    *,
    run_id: str = "rb-ok",
    comparison_id: str | None = None,
    request_prefix: str | None = None,
    baseline_kernel_id: str = "base_op",
    candidate_kernel_id: str = "cand_op",
    baseline_expected_sha256: str = _SHA_A,
    rollback_loaded_sha256: str | None = _SHA_A,
    baseline_rehits: int = 12,
    cand_dispatches_after_rb: int = 0,
    cand_sha256: str = _SHA_E,
    restored_overlay_sha256: str = _SHA_A,
    rollback_tpot_ms: float = 12.1,
    rollback_throughput: float = 1195.0,
    rollback_quality: float = 0.995,
    ranks: tuple[int, ...] = (0,),
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    hit_paths: dict[str, str] = {}
    for r in ranks:
        extra: tuple[tuple[str, str | None, int], ...] = (
            ((candidate_kernel_id, cand_sha256, cand_dispatches_after_rb),)
            if cand_dispatches_after_rb > 0
            else ()
        )
        hp = _write_rank_hit_receipt(
            root / f"rb_hits_r{r}.json",
            run_id=run_id,
            rank=r,
            kernel_id=baseline_kernel_id if baseline_rehits > 0 else None,
            loaded_sha256=rollback_loaded_sha256,
            hits=baseline_rehits,
            overlay_sha256=restored_overlay_sha256,
            extra_kernels=extra,
        )
        hit_paths[str(r)] = hp.name
    rb_trials = _write_client_trials_json(
        root / "rb_trials.json",
        tag=f"{run_id}-trials",
        run_id=run_id,
        comparison_id=comparison_id,
        arm="rollback",
        request_prefix=request_prefix or comparison_id or f"{run_id}-trials",
        tpot_ms=rollback_tpot_ms,
        throughput_tok_s=rollback_throughput,
        task_quality_score=rollback_quality,
    )
    manifest = root / "restored_overlay_manifest.json"
    manifest.write_text(
        json.dumps({"schema": "mindie-overlay-manifest/1", "overlay_sha256": restored_overlay_sha256}),
        encoding="utf-8",
    )
    rb_receipt = root / "rollback_receipt.json"
    rb_doc: dict[str, object] = {
        "schema": SERVING_ROLLBACK_RECEIPT_SCHEMA,
        "rollback_run_id": run_id,
        "baseline_kernel_id": baseline_kernel_id,
        "candidate_kernel_id": candidate_kernel_id,
        "baseline_expected_sha256": baseline_expected_sha256,
        "hit_receipt_paths": hit_paths,
        "rollback_trials_path": rb_trials.name,
        "restored_overlay_manifest_path": manifest.name,
        "expected_restored_overlay_sha256": restored_overlay_sha256,
    }
    if comparison_id is not None:
        rb_doc["comparison_id"] = comparison_id
    rb_receipt.write_text(json.dumps(rb_doc, indent=2), encoding="utf-8")
    return rb_receipt


# ---------------------------------------------------------------------------
# Veto Test 1: Same-source JIT tuning honest specialized-source digest vs forgery
# ---------------------------------------------------------------------------


def test_veto_01_same_source_jit_specialized_header_honest_vs_forged(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "repo")
    base_fp_raw = build_experiment_fingerprint(repo, config_key="jit_base")
    base_repo_sha = base_fp_raw.source_digest.removeprefix("sha256:")

    hdr_a = tmp_path / "gen_a.h"
    hdr_a.write_text("#define RESIDENT_PANEL 0\n#define TILE_BM 64\n", encoding="utf-8")
    hdr_b = tmp_path / "gen_b.h"
    hdr_b.write_text("#define RESIDENT_PANEL 1\n#define TILE_BM 64\n", encoding="utf-8")

    compile_inputs = CompileInputsSpec(
        sku="Ascend950DT_9582",
        abi_sha256=ABI.digest,
        defines=(("ARCH", "dav-3510"),),
        flags=("-O2",),
        entries=("probe",),
    )

    sss_a = build_specialized_source_set_from_files(
        base_repo_sha,
        [
            ("kernel.asc", "primary_source", repo / "kernel.asc"),
            ("generated/spec.h", "generated_header", hdr_a),
        ],
        generator_id="tile_codegen_v1",
        template_version="1.0.0",
        compile_inputs=compile_inputs,
    )
    sss_b = build_specialized_source_set_from_files(
        base_repo_sha,
        [
            ("kernel.asc", "primary_source", repo / "kernel.asc"),
            ("generated/spec.h", "generated_header", hdr_b),
        ],
        generator_id="tile_codegen_v1",
        template_version="1.0.0",
        compile_inputs=compile_inputs,
    )
    assert sss_a.base_repo_source_sha256 == sss_b.base_repo_source_sha256 == base_repo_sha
    assert sss_a.effective_source_digest != sss_b.effective_source_digest

    fp_a = build_experiment_fingerprint(repo, config_key="jit_resident_off", specialized_source_set=sss_a)
    fp_b = build_experiment_fingerprint(repo, config_key="jit_resident_on", specialized_source_set=sss_b)
    assert fp_a.base_repo_source_digest == fp_b.base_repo_source_digest == base_fp_raw.source_digest
    assert fp_a.source_digest != fp_b.source_digest

    # 1a. Honest distinct generated headers on the SAME Git repo pass evaluate_ab_gate & ledger!
    ledger = ExperimentLedger(tmp_path / "exp-ledger.sqlite3", data_home=tmp_path / "home")
    ledger.init_campaign("jit-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "jit-camp",
        exp_id="exp-base",
        hypothesis="F-i baseline without resident panel",
        fingerprint=fp_a,
        compile_ok=True,
        oracle_passed=True,
        generalization_ok=True,
        require_paired_order=False,
        build_purpose="release",
    )
    trials_honest = _paired_trials(
        base_digest=fp_a.source_digest,
        cand_digest=fp_b.source_digest,
        cand_id="exp-cand",
        config_key=fp_b.config_key,
    )
    rec_honest = ledger.record_experiment(
        "jit-camp",
        exp_id="exp-cand",
        hypothesis="F with resident panel generated header",
        fingerprint=fp_b,
        trials=trials_honest,
        baseline_exp_id="exp-base",
        workload_id="wl-decode-128",
        compile_ok=True,
        oracle_passed=True,
        generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-cand", trials_honest),),
    )
    assert rec_honest.record.gate_verdict.verdict == "supported"
    assert rec_honest.record.gate_verdict.joint_measurement_verified is True
    assert rec_honest.record.fingerprint.specialized_source_set == sss_b

    # 1b. Tag-only mutation (mutating generator_id / template_version / config_key with IDENTICAL compiled bytes)
    # produces the EXACT SAME effective_source_digest and is REJECTED by evaluate_ab_gate!
    sss_tag_mutated = build_specialized_source_set_from_files(
        base_repo_sha,
        [
            ("kernel.asc", "primary_source", repo / "kernel.asc"),
            ("generated/spec.h", "generated_header", hdr_a),
        ],
        generator_id="forged_generator_tag_v99",
        template_version="9.9.9-forged",
        compile_inputs=compile_inputs,
    )
    assert sss_tag_mutated.effective_source_digest == sss_a.effective_source_digest
    forged_trials = _paired_trials(
        base_digest=fp_a.source_digest,
        cand_digest=sss_tag_mutated.prefixed_effective_digest,
        cand_id="exp-forged-tag",
        config_key="forged_config_key",
    )
    forged_verdict = evaluate_ab_gate(
        forged_trials,
        direction="minimize",
        source_digest=sss_tag_mutated.prefixed_effective_digest,
        baseline_source_digest=fp_a.source_digest,
        candidate_id="exp-forged-tag",
        config_key="forged_config_key",
        workload_id="wl-decode-128",
        metric_name="latency_us",
        unit="us",
        specialized_source_set=sss_tag_mutated,
        baseline_specialized_source_set=sss_a,
    )
    assert forged_verdict.verdict == "inconclusive"
    assert forged_verdict.outcome == "measurement_invalid"
    assert forged_verdict.joint_measurement_verified is False
    assert "specialized_source_set_identical_to_baseline" in forged_verdict.problems

    # 1c. Hand-forged effective_source_digest is rejected immediately at contract validation!
    with pytest.raises(ValueError, match="forged or stale effective_source_digest"):
        SpecializedSourceSet(
            base_repo_source_sha256=base_repo_sha,
            generator_id="tile_codegen_v1",
            template_version="1.0.0",
            compile_inputs_sha256=compile_inputs.digest(),
            entries=sss_a.entries,
            effective_source_digest="f" * 64,
        )

    # 1d. DevicePlan & BuildManifest thread SpecializedSourceSet cleanly and fail closed on mismatch!
    case = make_device_run(_TEST_RUN_ID, source=sss_b.effective_source_digest)
    plan = replace(case.plan, specialized_source_set=sss_b)
    manifest = replace(case.manifest, specialized_source_set=sss_b)
    decoded_plan = KERNEL_CODEC.loads(KERNEL_CODEC.dumps(plan), expect=DevicePlan)
    decoded_manifest = KERNEL_CODEC.loads(KERNEL_CODEC.dumps(manifest), expect=BuildManifest)
    assert decoded_plan == plan and decoded_manifest == manifest

    bundle_ok_dir = replace(case, plan=plan, manifest=manifest).write(tmp_path / "bundle_ok")
    arts_ok = read_bundle(bundle_ok_dir)
    ver_ok = verify_run(arts_ok, _TEST_RUN_ID, sss_b.effective_source_digest, expected_ranks=frozenset({0}))
    assert ver_ok.verified is True

    # Missing rank in expected_ranks fails closed in verify_run!
    with pytest.raises(ValueError, match="missing expected rank"):
        verify_run(
            arts_ok, _TEST_RUN_ID, sss_b.effective_source_digest, expected_ranks=frozenset({0, 1})
        )

    # Mismatched specialized_source_set between DevicePlan and BuildManifest fails closed!
    bad_manifest = replace(case.manifest, specialized_source_set=None)
    bundle_bad_dir = replace(case, plan=plan, manifest=bad_manifest).write(tmp_path / "bundle_bad")
    with pytest.raises(ValueError, match="disagree on specialized_source_set"):
        verify_run(
            read_bundle(bundle_bad_dir),
            _TEST_RUN_ID,
            sss_b.effective_source_digest,
            expected_ranks=frozenset({0}),
        )

    # 1e. Asymmetric SpecializedSourceSet on the SAME Git repo (plain repo baseline vs
    # candidate wrapping unchanged primary_source on the same base_repo_sha) MUST fail closed!
    sss_unchanged_wrap = build_specialized_source_set_from_files(
        base_repo_sha,
        [("kernel.asc", "primary_source", repo / "kernel.asc")],
        generator_id="wrap_only_v1",
        template_version="1.0.0",
        compile_inputs=compile_inputs,
    )
    fp_asym_cand = build_experiment_fingerprint(
        repo, config_key="jit_asym_cand", specialized_source_set=sss_unchanged_wrap
    )
    assert fp_asym_cand.source_digest != base_fp_raw.source_digest
    asym_trials = _paired_trials(
        base_digest=base_fp_raw.source_digest,
        cand_digest=fp_asym_cand.source_digest,
        cand_id="exp-asym-cand",
        config_key=fp_asym_cand.config_key,
    )
    asym_verdict = evaluate_ab_gate(
        asym_trials,
        direction="minimize",
        source_digest=fp_asym_cand.source_digest,
        baseline_source_digest=base_fp_raw.source_digest,
        candidate_id="exp-asym-cand",
        config_key=fp_asym_cand.config_key,
        workload_id="wl-decode-128",
        metric_name="latency_us",
        unit="us",
        specialized_source_set=sss_unchanged_wrap,
        baseline_specialized_source_set=None,
    )
    assert asym_verdict.verdict == "inconclusive"
    assert asym_verdict.outcome == "measurement_invalid"
    assert asym_verdict.joint_measurement_verified is False
    assert "asymmetric_specialized_source_set_on_same_repo" in asym_verdict.problems

    # Also rejected in FactorContrastStore when baseline has plain repo digest and candidate wraps same repo!
    ledger.record_experiment(
        "jit-camp",
        exp_id="exp-plain-base",
        hypothesis="plain repo baseline",
        fingerprint=base_fp_raw,
        compile_ok=True,
        oracle_passed=True,
        generalization_ok=True,
        require_paired_order=False,
        build_purpose="release",
    )
    ledger.record_experiment(
        "jit-camp",
        exp_id="exp-asym-cand",
        hypothesis="wrapped unchanged repo candidate",
        fingerprint=fp_asym_cand,
        trials=asym_trials,
        baseline_exp_id="exp-plain-base",
        workload_id="wl-decode-128",
        compile_ok=True,
        oracle_passed=True,
        generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-asym-cand", asym_trials),),
    )
    fc_store = FactorContrastStore(ledger, "jit-camp")
    with pytest.raises(ValueError, match="asymmetric_specialized_source_set_on_same_repo"):
        fc_store.record_and_bind_contrast(
            factor_id="resident_panel",
            baseline_exp_id="exp-plain-base",
            candidate_exp_id="exp-asym-cand",
            changed_parameters={"resident_panel": ("false", "true")},
            idempotency_key="idem-asym-reject",
            expected_journal_rev=0,
        )


# ---------------------------------------------------------------------------
# Veto Test 2: Pipe-drop diagnostic blocked from FactorContrast & promotion
# ---------------------------------------------------------------------------


def test_veto_02_pipe_drop_diagnostic_blocked_from_contrast_and_promotion(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "repo")
    base_fp = build_experiment_fingerprint(repo, config_key="base_rel")
    (repo / "kernel.asc").write_text("// DROP_MTE2 pipe-drop diagnostic\nint main() { return 1; }\n", encoding="utf-8")
    diag_fp = build_experiment_fingerprint(repo, config_key="pipe_drop_mte2")

    ledger = ExperimentLedger(tmp_path / "exp-ledger.sqlite3", data_home=tmp_path / "home")
    ledger.init_campaign("diag-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "diag-camp",
        exp_id="exp-base",
        hypothesis="release baseline",
        fingerprint=base_fp,
        compile_ok=True,
        oracle_passed=True,
        generalization_ok=True,
        require_paired_order=False,
        build_purpose="release",
    )
    # Even with an artificial 2.5x apparent speedup (dropping MTE2 makes kernel trivially fast!),
    # pipe_drop diagnostic MUST NEVER become supported or promotable.
    trials = _paired_trials(
        base_digest=base_fp.source_digest,
        cand_digest=diag_fp.source_digest,
        cand_id="exp-drop-mte2",
        config_key=diag_fp.config_key,
        base_val=100.0,
        cand_val=40.0,
    )
    rec_diag = ledger.record_experiment(
        "diag-camp",
        exp_id="exp-drop-mte2",
        hypothesis="5-PIPE DROP_MTE2 diagnostic",
        fingerprint=diag_fp,
        trials=trials,
        baseline_exp_id="exp-base",
        compile_ok=True,
        oracle_passed=True,
        generalization_ok=True,
        build_purpose="pipe_drop",
        experiment_class="pipe_drop_diagnostic",
        evidence=(_evidence_intent_for_trials(ledger, "exp-drop-mte2", trials),),
    )
    assert rec_diag.record.build_purpose == "pipe_drop"
    assert rec_diag.record.experiment_class == "pipe_drop_diagnostic"
    assert rec_diag.record.gate_verdict.verdict == "inconclusive"
    assert rec_diag.record.gate_verdict.outcome == "diagnostic_only_not_promotable"
    assert rec_diag.record.gate_verdict.distill_ready is False
    assert rec_diag.record.gate_verdict.joint_measurement_verified is False
    assert "diagnostic_purpose_not_promotable:pipe_drop" in rec_diag.record.gate_verdict.problems

    # Promotion strictly rejected
    with pytest.raises(ValueError, match="Cannot promote diagnostic experiment"):
        ledger.select_experiment("diag-camp", "exp-drop-mte2")

    # FactorContrast strictly rejects both explicit pipe_drop AND persisted pipe_drop experiment!
    store = FactorContrastStore(ledger, "diag-camp")
    with pytest.raises(ValueError, match="strictly blocked from FactorContrast"):
        store.record_and_bind_contrast(
            factor_id="resident_panel",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-drop-mte2",
            changed_parameters={"resident_panel": ("false", "true")},
            idempotency_key="idem-pipe-drop-1",
            expected_journal_rev=0,
            build_purpose="pipe_drop",
        )
    with pytest.raises(ValueError, match="strictly blocked from FactorContrast"):
        store.record_and_bind_contrast(
            factor_id="resident_panel",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-drop-mte2",
            changed_parameters={"resident_panel": ("false", "true")},
            idempotency_key="idem-pipe-drop-2",
            expected_journal_rev=0,
            build_purpose="release",
        )


# ---------------------------------------------------------------------------
# Veto Test 3: Canonical corpus registry, aliases, single-factor isolation, op-pipe & 2x2
# ---------------------------------------------------------------------------


def test_veto_03_canonical_corpus_registry_isolation_op_pipe_and_2x2() -> None:
    specs = load_canonical_factor_corpus()
    assert tuple(s.factor_id for s in specs) == CANONICAL_FACTOR_IDS

    # Alias polarity
    epi_spec, inverted = resolve_canonical_factor("epilogue_handoff")
    assert epi_spec.factor_id == "epilogue_materialization" and inverted is True
    peer_spec, peer_inv = resolve_canonical_factor("peer_overlap")
    assert peer_spec.factor_id == "megamoe_peer_overlap" and peer_inv is False
    with pytest.raises(ValueError, match="unknown single-factor ID"):
        resolve_canonical_factor("invented_ad_hoc_factor")

    # Single-factor isolation rejects fixed invariant drift or unrelated params
    with pytest.raises(ValueError, match="fixed invariant"):
        validate_single_factor_isolation(
            "resident_panel",
            {"resident_panel": ("false", "true"), "tile_shape": ("64x64", "128x64")},
        )
    with pytest.raises(ValueError, match="unrelated parameter"):
        validate_single_factor_isolation(
            "resident_panel",
            {"resident_panel": ("false", "true"), "unrelated_knob": ("1", "2")},
        )

    # Op-pipe mechanism check: missing counters never fabricate zeros; confirmed vs falsified vs incomparable
    res_spec, _ = resolve_canonical_factor("resident_panel")
    verdict_miss, deltas_miss, _ = evaluate_op_pipe_mechanism(res_spec, None, None)
    assert verdict_miss == "unverified_missing_counters"
    assert all(d.baseline_value is None and d.candidate_value is None for d in deltas_miss)

    base_ref = OpPipeEvidenceRef(
        report_sha256=_SHA_A,
        report_path="/trace/op_pipe_base.json",
        tool_version="op-pipe/1.2",
        sampling_scope="kernel_window",
        window_start_ns=1000,
        window_end_ns=5000,
        counters=(
            OpPipeCounterSnapshot("l1_refill_bytes", "value", 65536.0, "op-pipe/1.2", "bytes", "kernel_window", 1000, 5000),
            OpPipeCounterSnapshot("p05_bytes", "value", 32768.0, "op-pipe/1.2", "bytes", "kernel_window", 1000, 5000),
        ),
    )
    cand_ok = OpPipeEvidenceRef(
        report_sha256=_SHA_B,
        report_path="/trace/op_pipe_cand.json",
        tool_version="op-pipe/1.2",
        sampling_scope="kernel_window",
        window_start_ns=2000,
        window_end_ns=6000,
        counters=(
            OpPipeCounterSnapshot("l1_refill_bytes", "value", 16384.0, "op-pipe/1.2", "bytes", "kernel_window", 2000, 6000),
            OpPipeCounterSnapshot("p05_bytes", "value", 8192.0, "op-pipe/1.2", "bytes", "kernel_window", 2000, 6000),
        ),
    )
    verdict_ok, deltas_ok, _ = evaluate_op_pipe_mechanism(res_spec, base_ref, cand_ok)
    assert verdict_ok == "confirmed" and all(d.direction_matched is True for d in deltas_ok)

    cand_falsified = OpPipeEvidenceRef(
        report_sha256=_SHA_C,
        report_path="/trace/op_pipe_bad.json",
        tool_version="op-pipe/1.2",
        sampling_scope="kernel_window",
        window_start_ns=2000,
        window_end_ns=6000,
        counters=(
            OpPipeCounterSnapshot("l1_refill_bytes", "value", 65536.0, "op-pipe/1.2", "bytes", "kernel_window", 2000, 6000),
            OpPipeCounterSnapshot("p05_bytes", "value", 40000.0, "op-pipe/1.2", "bytes", "kernel_window", 2000, 6000),
        ),
    )
    verdict_bad, _, _ = evaluate_op_pipe_mechanism(res_spec, base_ref, cand_falsified)
    assert verdict_bad == "falsified"

    # 2x2 factorial interaction: T11 - T10 - T01 + T00
    inter = compute_factorial_interaction_2x2(
        "resident_panel",
        "epilogue_handoff",
        t00_us=100.0,
        t10_us=85.0,
        t01_us=90.0,
        t11_us=68.0,
        u00_us=0.5,
        u10_us=0.5,
        u01_us=0.5,
        u11_us=0.5,
    )
    assert inter.factor_a == "resident_panel" and inter.factor_b == "epilogue_materialization"
    assert inter.interaction_us == pytest.approx(-7.0)
    assert inter.synergistic is True


# ---------------------------------------------------------------------------
# Veto Test 4: Hand-filled / synthesized host gap rejected
# ---------------------------------------------------------------------------


def test_veto_04_hand_filled_host_gap_rejected(tmp_path: Path) -> None:
    base_receipt = {
        "schema": UNIVERSAL_BENCH_SCHEMA,
        "kernel_name": "gemm_epi",
        "region": "gemm",
        "backend": "shared_lib",
        "build_purpose": "release",
        "source_sha256": _SHA_A,
        "timing": {
            "cold_l2": True,
            "achieved_cold_l2": True,
            "launch_count_before": 2,
            "launch_count_after": 1,
            "blocks": [
                {"order": "AB", "baseline_us": 100.0, "candidate_us": 70.0},
                {"order": "BA", "baseline_us": 100.0, "candidate_us": 70.0},
                {"order": "AB", "baseline_us": 100.0, "candidate_us": 70.0},
                {"order": "BA", "baseline_us": 100.0, "candidate_us": 70.0},
            ],
        },
        "parity": {
            "passed": True,
            "relative_l2": 1e-4,
            "cosine": 0.99999,
            "max_abs": 1e-3,
            "nonfinite": 0,
            "baseline_nonfinite": 0,
            "checked_outputs": 1,
        },
        "poison_check_passed": True,
    }
    base_replay = {
        "passed": True,
        "deterministic": True,
        "replays": 10,
        "nonfinite": 0,
        "eager_vs_graph_max_abs": 0.0,
        "eager_vs_graph_rel_l2": 0.0,
        "eager_vs_graph_cosine": 1.0,
    }

    # 4a. Bare host gaps without provenance -> FAIL
    v_bare = evaluate_universal_bench({
        **base_receipt,
        "graph_replay": {**base_replay, "baseline_host_gap_us": 10.0, "candidate_host_gap_us": 10.0, "device_savings_us": 20.0},
    })
    assert v_bare.promotion_verdict is PromotionVerdict.FAIL
    assert any("hand_filled_host_gap_rejected" in r for r in v_bare.promotion_reasons)

    # 4b. Explicit manual override key -> FAIL
    v_manual = evaluate_universal_bench({
        **base_receipt,
        "graph_replay": {**base_replay, "manual_host_gap_us": 5.0},
    })
    assert v_manual.promotion_verdict is PromotionVerdict.FAIL
    assert any("hand_filled_host_gap_rejected" in r for r in v_manual.promotion_reasons)

    # 4c. Manual provenance source -> rejected by HostGapProvenance & serving gate
    with pytest.raises(ValueError, match="hand_filled_host_gap_rejected"):
        HostGapProvenance.from_mapping({
            "source": "manual_estimate",
            "baseline_trace_sha256": _SHA_A,
            "candidate_trace_sha256": _SHA_B,
            "baseline_span_us": 120.0,
            "baseline_kernel_union_us": 100.0,
            "candidate_span_us": 95.0,
            "candidate_kernel_union_us": 80.0,
        })

    # 4d. Serving acceptance rejects self-certified host_gap_provenance & identical trace files
    with pytest.raises(ValueError, match="self_certified_serving_input_rejected"):
        parse_serving_acceptance_spec_payload({
            "host_gap_provenance": {
                "source": "measured_trace_timestamps",
                "baseline_trace_sha256": _SHA_A,
                "candidate_trace_sha256": _SHA_B,
                "baseline_span_us": 120.0,
                "baseline_kernel_union_us": 100.0,
                "candidate_span_us": 95.0,
                "candidate_kernel_union_us": 80.0,
            },
        })
    b_trials_4d = _write_client_trials_json(
        tmp_path / "b4d.json", tag="b4d", run_id="r4d-base", comparison_id="cmp-4d", arm="baseline"
    )
    c_trials_4d = _write_client_trials_json(
        tmp_path / "c4d.json",
        tag="c4d",
        run_id="r4d-cand",
        comparison_id="cmp-4d",
        arm="candidate",
        tpot_ms=11.0,
        throughput_tok_s=1300.0,
    )
    same_trace_4d = _write_serving_trace_csv(
        tmp_path / "same_4d.csv",
        rank=0,
        kernel_name="cand_op",
        span_us=120.0,
        kernel_union_us=100.0,
        run_id="r4d-base",
        comparison_id="cmp-4d",
    )
    hit_4d = _write_rank_hit_receipt(
        tmp_path / "hit_4d.json", run_id="r4d-cand", rank=0, kernel_id="cand_op", loaded_sha256=_SHA_E, overlay_sha256=_SHA_B
    )
    with pytest.raises(ValueError, match="hand_filled_host_gap_rejected"):
        evaluate_serving_ab_rollback(
            campaign_id="c1",
            baseline_exp_id="e0",
            candidate_exp_id="e1",
            launch_command_sha256=_SHA_A,
            overlay_sha256=_SHA_B,
            weights_sha256=_SHA_C,
            state_format="bf16_paged",
            request_stream_sha256=_SHA_D,
            baseline_trials_path=b_trials_4d,
            candidate_trials_path=c_trials_4d,
            baseline_trace_paths={0: same_trace_4d},
            candidate_trace_paths={0: same_trace_4d},
            candidate_hit_receipt_paths={0: hit_4d},
            candidate_kernel_id="cand_op",
            candidate_expected_sha256=_SHA_E,
            baseline_expected_sha256=_SHA_A,
            comparison_id="cmp-4d",
            baseline_run_id="r4d-base",
            candidate_run_id="r4d-cand",
            baseline_overlay_sha256=_SHA_A,
            expected_ranks=(0,),
            build_purpose="release",
        )


# ---------------------------------------------------------------------------
# Veto Test 5: Real loaded-SHA & submission evidence end-to-end (regex discovery-only)
# ---------------------------------------------------------------------------


def test_veto_05_real_loaded_sha_propagation_and_regex_wrong_sha_rejected(tmp_path: Path) -> None:
    elf_good = tmp_path / "cand_good.elf"
    elf_good.write_bytes(elf(11))
    elf_wrong = tmp_path / "cand_wrong.elf"
    elf_wrong.write_bytes(elf(18))

    good_sha, good_size = measure_elf_bytes_sha256(elf_good)
    wrong_sha, _ = measure_elf_bytes_sha256(elf_wrong)
    assert good_sha != wrong_sha and good_size > 0

    load_ev = ElfLoadEvidence(
        elf_path=str(elf_good),
        entry="mega_gemm_v1",
        loaded_elf_sha256=good_sha,
        elf_size_bytes=good_size,
        abi_sha256=ABI.digest,
        module_generation=1,
        function_generation=1,
        load_rc=0,
        lookup_rc=0,
        loaded_ns=10_000,
        unloaded_ns=20_000,
    )
    sub_ev = ElfSubmissionEvent(
        entry="mega_gemm_v1",
        loaded_elf_sha256=good_sha,
        abi_sha256=ABI.digest,
        module_generation=1,
        function_generation=1,
        block_dim=16,
        start_ns=12_000,
        end_ns=13_000,
        in_graph_capture=False,
        stream_id=0,
        task_id=1,
    )

    tracker = KernelHitTracker(register_atexit=False, run_id="real-sha-run", worker_rank=0)
    tracker.record(
        "mega_gemm_v1",
        shape=(64, 128),
        backend="direct_elf",
        phase="runtime_exec",
        loaded_artifact_sha256=good_sha,
        entry="mega_gemm_v1",
        abi_sha256=ABI.digest,
        module_generation=1,
        function_generation=1,
        bucket=64,
        fallback=False,
        submission_event=sub_ev.to_receipt_dict(),
    )
    hit_path = tmp_path / "hits_good.json"
    tracker.write_receipt(hit_path)

    # 5a. Overlay receipt verification checks real loaded SHA + cross-check vs LoadLog
    chk_ok = verify_hit_receipt(
        hit_path,
        ("mega_gemm_v1",),
        expected_run_id="real-sha-run",
        expected_ranks=(0,),
        expected_loaded_sha256=good_sha,
        require_loaded_sha256=True,
    )
    assert chk_ok.passed is True
    assert chk_ok.observed_loaded_sha256s == (good_sha,)

    worker = Worker("real-sha-run", "replica-0", "wk-0", 0, "ctx-0", 0)
    load_log = LoadLog((load_ev.to_device_load(worker),))
    cross_ok = verify_hit_receipt_against_device_loads(
        hit_path,
        ("mega_gemm_v1",),
        load_log,
        expected_loaded_sha256=good_sha,
        expected_run_id="real-sha-run",
        expected_ranks=(0,),
    )
    assert cross_ok.passed is True

    # Cross-check FAILS when LoadLog loaded a different image SHA!
    wrong_load_log = LoadLog(
        (DeviceLoad(worker, "mega_gemm_v1", wrong_sha, ABI.digest, 1, 1, 0, 0, 10_000, 15_000),)
    )
    cross_bad = verify_hit_receipt_against_device_loads(
        hit_path,
        ("mega_gemm_v1",),
        wrong_load_log,
        expected_loaded_sha256=good_sha,
        expected_run_id="real-sha-run",
        expected_ranks=(0,),
    )
    assert cross_bad.passed is False
    assert any("receipt_loaded_sha_mismatch" in p for p in cross_bad.problems)

    # 5b. Regex matching a trace whose loaded image SHA is WRONG MUST FAIL CLOSED!
    base_csv = _write_full_workload_csv(
        tmp_path / "base.csv",
        [
            {
                "Step ID": 1, "Rank": 0, "Role": "decode", "Context Lengths": "1024;2048",
                "Effective Rows": 64, "Concurrency": 16, "Graph Bucket": 64, "Quant Recipe": "w8a8",
                "KV Layout": "paged_nz_b128", "KV Usage Blocks": 512, "MTP Accepted Tokens": 2,
                "Name": "stock_gemm_0", "Type": "MatMul", "Start Time(us)": 1000.0, "Duration(us)": 100.0,
            },
        ],
    )
    cand_csv = _write_full_workload_csv(
        tmp_path / "cand.csv",
        [
            {
                "Step ID": 1, "Rank": 0, "Role": "decode", "Context Lengths": "1024;2048",
                "Effective Rows": 64, "Concurrency": 16, "Graph Bucket": 64, "Quant Recipe": "w8a8",
                "KV Layout": "paged_nz_b128", "KV Usage Blocks": 512, "MTP Accepted Tokens": 2,
                "Name": "mega_gemm_v1_0", "Type": "MegaGemm", "Start Time(us)": 2000.0, "Duration(us)": 70.0,
            },
        ],
    )
    wrong_tracker = KernelHitTracker(register_atexit=False, run_id="real-sha-run", worker_rank=0)
    wrong_tracker.record(
        "mega_gemm_v1",
        shape=(64, 128),
        backend="direct_elf",
        phase="runtime_exec",
        loaded_artifact_sha256=wrong_sha,
    )
    wrong_hit_path = tmp_path / "hits_wrong.json"
    wrong_tracker.write_receipt(wrong_hit_path)

    delta_wrong = extract_service_trace_delta(
        base_csv,
        cand_csv,
        target_op_pattern="mega_gemm_v1",
        candidate_hit_receipt=wrong_hit_path,
        candidate_kernel_id="mega_gemm_v1",
        candidate_artifact_sha256=good_sha,
        expected_run_id="real-sha-run",
        require_full_workload_alignment=True,
    )
    assert delta_wrong.target_branch_hits == 1
    assert delta_wrong.service_execution_attributed is False
    assert delta_wrong.candidate_artifact_sha256 == wrong_sha

    # 5c. CLI expected SHA NEVER substitutes when receipt lacks measured loaded SHA!
    no_sha_tracker = KernelHitTracker(register_atexit=False, run_id="real-sha-run", worker_rank=0)
    no_sha_tracker.record("mega_gemm_v1", shape=(64, 128), backend="direct_elf", phase="runtime_exec")
    no_sha_hit_path = tmp_path / "hits_no_sha.json"
    no_sha_tracker.write_receipt(no_sha_hit_path)
    delta_nosha = extract_service_trace_delta(
        base_csv,
        cand_csv,
        target_op_pattern="mega_gemm_v1",
        candidate_hit_receipt=no_sha_hit_path,
        candidate_kernel_id="mega_gemm_v1",
        candidate_artifact_sha256=good_sha,
        expected_run_id="real-sha-run",
        require_full_workload_alignment=True,
    )
    assert delta_nosha.service_execution_attributed is False
    assert delta_nosha.candidate_artifact_sha256 is None

    # 5d. Matching real loaded SHA passes cleanly with all 9 workload dimensions verified!
    delta_ok = extract_service_trace_delta(
        base_csv,
        cand_csv,
        target_op_pattern="mega_gemm_v1",
        candidate_hit_receipt=hit_path,
        candidate_kernel_id="mega_gemm_v1",
        candidate_artifact_sha256=good_sha,
        expected_run_id="real-sha-run",
        require_full_workload_alignment=True,
    )
    assert delta_ok.window_matched is True
    assert delta_ok.window_mismatch_reason is None
    assert delta_ok.service_execution_attributed is True
    assert delta_ok.attribution_mode == "verified_loaded_sha_receipt"
    assert delta_ok.candidate_artifact_sha256 == good_sha
    assert len(delta_ok.workload_dimensions_verified) == 9
    assert "kv_usage" in delta_ok.workload_dimensions_verified
    prov = delta_ok.to_host_gap_provenance()
    assert prov.source == "measured_trace_timestamps"

    # 5e. Fallback hits must NOT pollute candidate fields and must fail closed in verify_hit_receipt!
    fb_tracker = KernelHitTracker(register_atexit=False, run_id="fb-run", worker_rank=0)
    fb_tracker.record(
        "mega_gemm_v1",
        shape=(64, 128),
        backend="direct_elf",
        phase="runtime_exec",
        loaded_artifact_sha256=good_sha,
        entry="mega_gemm_v1",
        abi_sha256=ABI.digest,
        module_generation=1,
        function_generation=1,
        bucket=64,
        fallback=False,
    )
    fb_tracker.record(
        "mega_gemm_v1",
        shape=(128, 128),
        backend="stock_fallback",
        phase="runtime_exec",
        loaded_artifact_sha256=wrong_sha,
        entry="stock_fallback_entry",
        abi_sha256=_SHA_C,
        module_generation=99,
        function_generation=99,
        bucket=128,
        fallback=True,
        submission_event={"entry": "stock_fallback_entry"},
    )
    fb_rec = fb_tracker.get_record("mega_gemm_v1")
    assert fb_rec is not None
    assert fb_rec.hits == 1
    assert fb_rec.fallback_hits == 1
    assert fb_rec.loaded_artifact_sha256s == (good_sha,)
    assert fb_rec.entries == ("mega_gemm_v1",)
    assert fb_rec.abi_sha256s == (ABI.digest,)
    assert fb_rec.module_generations == (1,)
    assert fb_rec.function_generations == (1,)
    assert fb_rec.buckets == (64,)
    assert fb_rec.fallback_buckets == (128,)
    fb_path = tmp_path / "hits_with_fallback.json"
    fb_tracker.write_receipt(fb_path)

    chk_fb_fail = verify_hit_receipt(
        fb_path,
        ("mega_gemm_v1",),
        expected_run_id="fb-run",
        expected_ranks=(0,),
        expected_loaded_sha256=good_sha,
        require_loaded_sha256=True,
    )
    assert chk_fb_fail.passed is False
    assert chk_fb_fail.error is not None and "fallback_hits_detected" in chk_fb_fail.error
    assert chk_fb_fail.observed_loaded_sha256s == (good_sha,)

    chk_fb_allow = verify_hit_receipt(
        fb_path,
        ("mega_gemm_v1",),
        expected_run_id="fb-run",
        expected_ranks=(0,),
        expected_loaded_sha256=good_sha,
        require_loaded_sha256=True,
        allow_fallback=True,
    )
    assert chk_fb_allow.passed is True
    assert chk_fb_allow.observed_loaded_sha256s == (good_sha,)

    # Also verify generated sitecustomize.record_kernel_hit separates fallback hits identically!
    base_pkg = tmp_path / "fake_pkg"
    base_pkg.mkdir()
    (base_pkg / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    patch_src = tmp_path / "patched_init.py"
    patch_src.write_text("VALUE = 2\n", encoding="utf-8")
    overlay_dir = tmp_path / "overlay_out"
    build_symlink_overlay(
        base_pkg,
        (OverlayLayerSpec("l0", "fake_pkg", tmp_path, {"__init__.py": patch_src}),),
        overlay_dir,
    )
    sc_receipt = tmp_path / "sc_fb_receipt.json"
    sc_env = dict(os.environ)
    sc_env["PYTHONPATH"] = str(overlay_dir)
    sc_env["MINDIE_KERNEL_RECEIPT_PATH"] = str(sc_receipt)
    sc_env["MINDIE_KERNEL_RUN_ID"] = "sc-fb-run"
    sc_code = (
        "import sitecustomize; "
        f"sitecustomize.record_kernel_hit('mega_gemm_v1', loaded_artifact_sha256={good_sha!r}, "
        "entry='mega_gemm_v1', bucket=64, fallback=False); "
        f"sitecustomize.record_kernel_hit('mega_gemm_v1', loaded_artifact_sha256={wrong_sha!r}, "
        "entry='fb_entry', bucket=256, fallback=True); "
        "sitecustomize.flush_kernel_hits()"
    )
    subprocess.run([sys.executable, "-c", sc_code], env=sc_env, check=True)
    sc_doc = json.loads(sc_receipt.read_text(encoding="utf-8"))
    sc_k = sc_doc["kernels"]["mega_gemm_v1"]
    assert sc_k["hits"] == 1 and sc_k["fallback_hits"] == 1
    assert sc_k["loaded_artifact_sha256s"] == [good_sha]
    assert sc_k["entries"] == ["mega_gemm_v1"]
    assert sc_k["buckets"] == [64]
    assert sc_k["fallback_buckets"] == [256]
    assert verify_hit_receipt(sc_receipt, ("mega_gemm_v1",), expected_loaded_sha256=good_sha).passed is False
    assert (
        verify_hit_receipt(sc_receipt, ("mega_gemm_v1",), expected_loaded_sha256=good_sha, allow_fallback=True).passed
        is True
    )


# ---------------------------------------------------------------------------
# Veto Test 6: Missing rank fails closed (never silently average present ranks)
# ---------------------------------------------------------------------------


def test_veto_06_missing_rank_fails_closed(tmp_path: Path) -> None:
    def _rank_csv(name: str, rank: int, op: str, dur: float) -> Path:
        return _write_full_workload_csv(
            tmp_path / name,
            [
                {
                    "Step ID": 1, "Rank": rank, "Role": "decode", "Context Lengths": "1024",
                    "Effective Rows": 64, "Concurrency": 16, "Graph Bucket": 64, "Quant Recipe": "w8a8",
                    "KV Layout": "paged_nz_b128", "KV Usage Blocks": 256, "MTP Accepted Tokens": 1,
                    "Name": op, "Type": "Op", "Start Time(us)": 1000.0, "Duration(us)": dur,
                },
            ],
        )

    b0 = _rank_csv("b0.csv", 0, "stock_op", 100.0)
    b1 = _rank_csv("b1.csv", 1, "stock_op", 100.0)
    c0 = _rank_csv("c0.csv", 0, "cand_op", 70.0)

    # Candidate missing rank 1 -> multi-rank delta MUST fail closed!
    mr_missing = extract_multi_rank_service_trace_delta(
        {0: b0, 1: b1},
        {0: c0},
        expected_ranks=(0, 1),
        target_op_pattern="cand_op",
        require_full_workload_alignment=True,
    )
    assert mr_missing.all_ranks_present is False
    assert mr_missing.missing_ranks == (1,)
    assert mr_missing.all_ranks_matched is False
    assert mr_missing.all_ranks_attributed is False
    assert mr_missing.passed is False
    assert any("missing_rank" in p for p in mr_missing.problems)

    # Multi-rank workload alignment missing rank 1 -> fail closed
    align = verify_step_workload_alignment(
        (_make_step_sig("1", rank=0), _make_step_sig("1", rank=1)),
        (_make_step_sig("1", rank=0),),
        expected_ranks=(0, 1),
    )
    assert align.aligned is False and align.missing_ranks == (1,)

    # Serving AB/BA missing rank 1 -> rejected_evidence_invalid & promotion_allowed=False (real raw evidence files)
    mr_ev_dir = tmp_path / "veto6_srv_ev"
    b_trials_6 = _write_client_trials_json(
        mr_ev_dir / "b_trials.json", tag="v6-base", run_id="v6-base", comparison_id="cmp-v6", arm="baseline"
    )
    c_trials_6 = _write_client_trials_json(
        mr_ev_dir / "c_trials.json",
        tag="v6-cand",
        run_id="v6-cand",
        comparison_id="cmp-v6",
        arm="candidate",
        tpot_ms=10.5,
        throughput_tok_s=1350.0,
    )
    bt0 = _write_serving_trace_csv(
        mr_ev_dir / "bt0.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="v6-base", comparison_id="cmp-v6",
    )
    bt1 = _write_serving_trace_csv(
        mr_ev_dir / "bt1.csv", rank=1, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="v6-base", comparison_id="cmp-v6",
    )
    ct0 = _write_serving_trace_csv(
        mr_ev_dir / "ct0.csv", rank=0, kernel_name="cand_op", span_us=95.0, kernel_union_us=80.0,
        run_id="v6-cand", comparison_id="cmp-v6",
    )
    ch0 = _write_rank_hit_receipt(
        mr_ev_dir / "ch0.json", run_id="v6-cand", rank=0, kernel_id="cand_op", loaded_sha256=_SHA_E, overlay_sha256=_SHA_B
    )
    rb6_path = _write_rollback_bundle(
        mr_ev_dir / "rb6",
        run_id="rb-v6",
        comparison_id="cmp-v6",
        baseline_kernel_id="base_op",
        candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A,
        rollback_loaded_sha256=_SHA_A,
        baseline_rehits=6,
        restored_overlay_sha256=_SHA_A,
        rollback_tpot_ms=12.05,
        ranks=(0, 1),
    )
    srv = evaluate_serving_ab_rollback(
        campaign_id="c1",
        baseline_exp_id="e0",
        candidate_exp_id="e1",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials_6,
        candidate_trials_path=c_trials_6,
        baseline_trace_paths={0: bt0, 1: bt1},
        candidate_trace_paths={0: ct0},
        candidate_hit_receipt_paths={0: ch0},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-v6",
        baseline_run_id="v6-base",
        candidate_run_id="v6-cand",
        rollback_run_id="rb-v6",
        baseline_overlay_sha256=_SHA_A,
        rollback_receipt_path=rb6_path,
        expected_ranks=(0, 1),
        build_purpose="release",
    )
    assert srv.promotion_allowed is False
    assert srv.verdict == "rejected_evidence_invalid"
    assert srv.missing_ranks == (1,)

    # 6b. Multi-rank HAPPY PATH: 2 ranks CSV + per-rank schedule records + multi-rank hit receipts -> passed=True!
    c1 = _rank_csv("c1.csv", 1, "cand_op", 72.0)
    elf_mr = tmp_path / "mr_cand.elf"
    elf_mr.write_bytes(elf(23))
    mr_sha, _ = measure_elf_bytes_sha256(elf_mr)
    mr_rcpt_dir = tmp_path / "mr_receipts"
    mr_rcpt_dir.mkdir()
    for r in (0, 1):
        tr = KernelHitTracker(register_atexit=False, run_id="mr-ok-run", worker_rank=r)
        tr.record(
            "cand_op",
            shape=(64, 128),
            backend="direct_elf",
            phase="runtime_exec",
            loaded_artifact_sha256=mr_sha,
            entry="cand_op",
            bucket=64,
        )
        tr.write_receipt(mr_rcpt_dir)

    base_sched = (_make_step_sig("1", rank=0, kv_usage_blocks=256), _make_step_sig("1", rank=1, kv_usage_blocks=256))
    cand_sched = (_make_step_sig("1", rank=0, kv_usage_blocks=256), _make_step_sig("1", rank=1, kv_usage_blocks=256))
    mr_ok = extract_multi_rank_service_trace_delta(
        {0: b0, 1: b1},
        {0: c0, 1: c1},
        expected_ranks=(0, 1),
        target_op_pattern="cand_op",
        candidate_hit_receipt=mr_rcpt_dir,
        candidate_kernel_id="cand_op",
        candidate_artifact_sha256=mr_sha,
        expected_run_id="mr-ok-run",
        baseline_schedule_records=base_sched,
        candidate_schedule_records=cand_sched,
        require_full_workload_alignment=True,
    )
    assert mr_ok.all_ranks_present is True
    assert mr_ok.missing_ranks == ()
    assert mr_ok.all_ranks_matched is True
    assert mr_ok.all_ranks_attributed is True
    assert mr_ok.problems == ()
    assert mr_ok.passed is True
    assert len(mr_ok.per_rank_deltas) == 2
    assert mr_ok.worst_rank_baseline_span_us == pytest.approx(100.0)
    assert mr_ok.worst_rank_candidate_span_us == pytest.approx(72.0)

    # 6c. Missing rank in rank-0 schedule must NOT cause loop to skip evaluating rank 1!
    c1_regressed = _rank_csv("c1_reg.csv", 1, "cand_op", 130.0)
    mr_noskip = extract_multi_rank_service_trace_delta(
        {0: b0, 1: b1},
        {0: c0, 1: c1_regressed},
        expected_ranks=(0, 1),
        target_op_pattern="cand_op",
        candidate_hit_receipt=mr_rcpt_dir,
        candidate_kernel_id="cand_op",
        candidate_artifact_sha256=mr_sha,
        expected_run_id="mr-ok-run",
        baseline_schedule_records=(_make_step_sig("1", rank=1, kv_usage_blocks=256),),
        candidate_schedule_records=cand_sched,
        require_full_workload_alignment=True,
    )
    assert mr_noskip.passed is False
    assert mr_noskip.missing_ranks == (0,)
    assert [r for r, _ in mr_noskip.per_rank_deltas] == [0, 1]
    assert any("rank1:net_wall_regressed" in p for p in mr_noskip.problems)


# ---------------------------------------------------------------------------
# Veto Test 7: Every one of the 8 step-workload dimensions fails closed on mismatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim_field", "mutated_value"),
    [
        ("role", "prefill"),
        ("ctx_lengths", (1024, 4096)),
        ("effective_rows", 128),
        ("concurrency", 32),
        ("graph_bucket", 128),
        ("quant_recipe", "bf16"),
        ("kv_layout", "contiguous_nd"),
        ("kv_usage_blocks", 768),
        ("mtp_accepted_tokens", 4),
    ],
)
def test_veto_07_unaligned_step_workload_each_dimension_rejected(
    tmp_path: Path, dim_field: str, mutated_value: object
) -> None:
    base_sig = _make_step_sig("1", rank=0)
    cand_sig = replace(base_sig, **{dim_field: mutated_value})
    align = verify_step_workload_alignment((base_sig,), (cand_sig,), expected_ranks=(0,))
    assert align.aligned is False
    assert any(dim_field in m for m in align.mismatches)

    # Also verify CSV trace parser rejects the exact mismatch AND rejects both-missing under strict mode!
    def _row_from_sig(sig: StepWorkloadSignature, op: str, dur: float) -> dict[str, object]:
        return {
            "Step ID": sig.step_id,
            "Rank": sig.rank,
            "Role": sig.role,
            "Context Lengths": ";".join(str(x) for x in sig.ctx_lengths),
            "Effective Rows": sig.effective_rows,
            "Concurrency": sig.concurrency,
            "Graph Bucket": sig.graph_bucket if sig.graph_bucket is not None else "",
            "Quant Recipe": sig.quant_recipe,
            "KV Layout": sig.kv_layout,
            "KV Usage Blocks": sig.kv_usage_blocks,
            "MTP Accepted Tokens": sig.mtp_accepted_tokens,
            "Name": op,
            "Type": "Op",
            "Start Time(us)": 1000.0,
            "Duration(us)": dur,
        }

    b_csv = _write_full_workload_csv(tmp_path / f"b_{dim_field}.csv", [_row_from_sig(base_sig, "base_op", 100.0)])
    c_csv = _write_full_workload_csv(tmp_path / f"c_{dim_field}.csv", [_row_from_sig(cand_sig, "cand_op", 80.0)])
    delta = extract_service_trace_delta(
        b_csv,
        c_csv,
        target_op_pattern="cand_op",
        require_full_workload_alignment=True,
    )
    assert delta.window_matched is False
    assert delta.window_mismatch_reason is not None
    expected_trace_dim = "kv_usage" if dim_field == "kv_usage_blocks" else dim_field
    assert len(delta.workload_dimensions_verified) == 9
    assert f"step_workload_{expected_trace_dim}_mismatch" in delta.window_mismatch_reason
    assert "missing_workload_alignment_dimensions" not in delta.window_mismatch_reason

    # Both-missing columns under require_full_workload_alignment=True MUST fail closed (never equal!)
    minimal_b = tmp_path / f"min_b_{dim_field}.csv"
    minimal_c = tmp_path / f"min_c_{dim_field}.csv"
    minimal_b.write_text("Step ID,Name,Type,Start Time(us),Duration(us)\n1,base_op,Op,1000.0,100.0\n", encoding="utf-8")
    minimal_c.write_text("Step ID,Name,Type,Start Time(us),Duration(us)\n1,cand_op,Op,2000.0,80.0\n", encoding="utf-8")
    delta_missing_dims = extract_service_trace_delta(
        minimal_b, minimal_c, target_op_pattern="cand_op", require_full_workload_alignment=True,
    )
    assert delta_missing_dims.window_matched is False
    assert delta_missing_dims.workload_dimensions_verified == ()
    assert delta_missing_dims.window_mismatch_reason is not None
    assert "missing_workload_alignment_dimensions" in delta_missing_dims.window_mismatch_reason


# ---------------------------------------------------------------------------
# Veto Test 8: Serving regression triggers rejection + mandatory verified rollback
# ---------------------------------------------------------------------------


def test_veto_08_serving_regression_rejection_and_rollback_verification(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "repo")
    fp_base = build_experiment_fingerprint(
        repo,
        config_key="srv_base",
        loaded_native_libs=(LoadedNativeLib("/opt/libbase.so", _SHA_A),),
    )
    (repo / "kernel.asc").write_text("// fast local kernel with extra 25us prep\nint main() { return 2; }\n", encoding="utf-8")
    fp_cand = build_experiment_fingerprint(
        repo,
        config_key="srv_cand_regressed",
        loaded_native_libs=(LoadedNativeLib("/opt/libcand.so", _SHA_E),),
    )

    ledger = ExperimentLedger(tmp_path / "exp-ledger.sqlite3", data_home=tmp_path / "home")
    ledger.init_campaign("srv-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "srv-camp", exp_id="exp-base", hypothesis="baseline", fingerprint=fp_base,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )
    trials = _paired_trials(
        base_digest=fp_base.source_digest,
        cand_digest=fp_cand.source_digest,
        cand_id="exp-cand",
        config_key=fp_cand.config_key,
        base_val=100.0,
        cand_val=80.0,
    )
    rec = ledger.record_experiment(
        "srv-camp",
        exp_id="exp-cand",
        hypothesis="1.25x local kernel speedup",
        fingerprint=fp_cand,
        trials=trials,
        baseline_exp_id="exp-base",
        workload_id="wl-decode-128",
        compile_ok=True,
        oracle_passed=True,
        generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-cand", trials),),
    )
    assert rec.record.gate_verdict.verdict == "supported"

    # §10.2 canonical example from REAL raw client trials, REAL trace CSVs, REAL hit receipts, & REAL rollback receipt:
    # local kernel 100 us -> 80 us (1.25x, +20 us device savings),
    # but +25 us non-overlapped prep/host gap -> net wall +5 us regression!
    ev_dir = tmp_path / "srv_ev"
    b_trials = _write_client_trials_json(
        ev_dir / "base_trials.json",
        tag="srv-base",
        run_id="srv-base-run",
        comparison_id="cmp-v8-reg",
        arm="baseline",
        tpot_ms=12.0,
        throughput_tok_s=1200.0,
    )
    c_trials_reg = _write_client_trials_json(
        ev_dir / "cand_reg_trials.json",
        tag="srv-cand-reg",
        run_id="srv-cand-run",
        comparison_id="cmp-v8-reg",
        arm="candidate",
        tpot_ms=12.5,
        throughput_tok_s=1160.0,
    )
    b_trials_ok = _write_client_trials_json(
        ev_dir / "base_ok_trials.json",
        tag="srv-base-ok",
        run_id="srv-base-ok-run",
        comparison_id="cmp-v8-ok",
        arm="baseline",
        tpot_ms=12.0,
        throughput_tok_s=1200.0,
    )
    c_trials_ok = _write_client_trials_json(
        ev_dir / "cand_ok_trials.json",
        tag="srv-cand-ok",
        run_id="srv-cand-ok-run",
        comparison_id="cmp-v8-ok",
        arm="candidate",
        tpot_ms=10.2,
        throughput_tok_s=1380.0,
    )
    b_trace = _write_serving_trace_csv(
        ev_dir / "base_r0.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="srv-base-run", comparison_id="cmp-v8-reg",
    )
    c_trace_reg = _write_serving_trace_csv(
        ev_dir / "cand_reg_r0.csv", rank=0, kernel_name="cand_op", span_us=125.0, kernel_union_us=80.0,
        run_id="srv-cand-run", comparison_id="cmp-v8-reg",
    )
    b_trace_ok = _write_serving_trace_csv(
        ev_dir / "base_ok_r0.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="srv-base-ok-run", comparison_id="cmp-v8-ok",
    )
    c_trace_ok = _write_serving_trace_csv(
        ev_dir / "cand_ok_r0.csv", rank=0, kernel_name="cand_op", span_us=100.0, kernel_union_us=80.0,
        run_id="srv-cand-ok-run", comparison_id="cmp-v8-ok",
    )
    cand_hit = _write_rank_hit_receipt(
        ev_dir / "cand_hit_r0.json",
        run_id="srv-cand-run",
        rank=0,
        kernel_id="cand_op",
        loaded_sha256=_SHA_E,
        hits=8,
        overlay_sha256=_SHA_B,
    )
    cand_hit_ok = _write_rank_hit_receipt(
        ev_dir / "cand_hit_ok_r0.json",
        run_id="srv-cand-ok-run",
        rank=0,
        kernel_id="cand_op",
        loaded_sha256=_SHA_E,
        hits=8,
        overlay_sha256=_SHA_B,
    )

    # 8a. Overlay-file-only rollback without runtime baseline re-hit MUST FAIL rollback verification!
    rb_bad_path = _write_rollback_bundle(
        ev_dir / "rb_bad",
        run_id="rb-bad",
        comparison_id="cmp-v8-reg",
        baseline_kernel_id="base_op",
        candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A,
        rollback_loaded_sha256=None,
        baseline_rehits=0,
        restored_overlay_sha256=_SHA_A,
        rollback_tpot_ms=12.0,
    )
    rb_overlay_only = evaluate_rollback_verification(
        rollback_receipt_path=rb_bad_path,
        baseline_expected_sha256=_SHA_A,
        baseline_metrics=_serving_metrics(tpot_p50_ms=12.0),
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        candidate_overlay_sha256=_SHA_B,
        expected_comparison_id="cmp-v8-reg",
    )
    assert rb_overlay_only.rollback_verified is False
    assert "overlay_restore_only_without_runtime_baseline_rehit" in rb_overlay_only.problems

    # 8b. Verified rollback re-test proves baseline A re-hit, candidate B stopped, metric restored within tolerance!
    rb_ok_path = _write_rollback_bundle(
        ev_dir / "rb_ok",
        run_id="rb-ok",
        comparison_id="cmp-v8-reg",
        baseline_kernel_id="base_op",
        candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A,
        rollback_loaded_sha256=_SHA_A,
        baseline_rehits=12,
        cand_dispatches_after_rb=0,
        restored_overlay_sha256=_SHA_A,
        rollback_tpot_ms=12.1,
    )
    rb_verified = evaluate_rollback_verification(
        rollback_receipt_path=rb_ok_path,
        baseline_expected_sha256=_SHA_A,
        baseline_metrics=_serving_metrics(tpot_p50_ms=12.0),
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        candidate_overlay_sha256=_SHA_B,
        expected_comparison_id="cmp-v8-reg",
        rollback_tolerance_pct=0.03,
    )
    assert rb_verified.rollback_verified is True
    assert len(rb_verified.rollback_receipt_sha256) == 64

    store = FactorContrastStore(ledger, "srv-camp")
    receipt_reg = store.record_and_bind_serving_acceptance(
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials_reg,
        baseline_trace_paths={0: b_trace},
        candidate_trace_paths={0: c_trace_reg},
        candidate_hit_receipt_paths={0: cand_hit},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-v8-reg",
        baseline_run_id="srv-base-run",
        candidate_run_id="srv-cand-run",
        rollback_run_id="rb-ok",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=rb_ok_path,
        local_speedup_x=1.25,
        build_purpose="release",
        idempotency_key="srv-reg-1",
        expected_journal_rev=0,
    )
    acc = receipt_reg.acceptance
    assert acc.local_speedup_x == pytest.approx(1.25)
    assert acc.device_savings_us == pytest.approx(20.0)
    assert acc.host_gap_delta_us == pytest.approx(25.0)
    assert acc.net_wall_delta_us == pytest.approx(5.0)
    assert acc.serving_regressed is True
    assert acc.promotion_allowed is False
    assert acc.verdict == "rejected_regressed_rollback_verified"
    assert acc.rollback is not None and acc.rollback.rollback_verified is True

    # Because serving AB/BA rejected exp-cand, exp promote MUST FAIL CLOSED!
    with pytest.raises(ValueError, match="promotion_allowed=False"):
        ledger.select_experiment("srv-camp", "exp-cand")

    # 8c. Clean serving win + verified rollback -> accepted_for_serving -> exp promote succeeds!
    rb_ok_win_path = _write_rollback_bundle(
        ev_dir / "rb_ok_win",
        run_id="rb-ok-win",
        comparison_id="cmp-v8-ok",
        baseline_kernel_id="base_op",
        candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A,
        rollback_loaded_sha256=_SHA_A,
        baseline_rehits=12,
        cand_dispatches_after_rb=0,
        restored_overlay_sha256=_SHA_A,
        rollback_tpot_ms=12.1,
    )
    receipt_ok = store.record_and_bind_serving_acceptance(
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials_ok,
        candidate_trials_path=c_trials_ok,
        baseline_trace_paths={0: b_trace_ok},
        candidate_trace_paths={0: c_trace_ok},
        candidate_hit_receipt_paths={0: cand_hit_ok},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-v8-ok",
        baseline_run_id="srv-base-ok-run",
        candidate_run_id="srv-cand-ok-run",
        rollback_run_id="rb-ok-win",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=rb_ok_win_path,
        local_speedup_x=1.25,
        build_purpose="release",
        idempotency_key="srv-ok-2",
        expected_journal_rev=receipt_reg.journal_rev,
    )
    assert receipt_ok.acceptance.verdict == "accepted_for_serving"
    assert receipt_ok.acceptance.promotion_allowed is True
    sel = ledger.select_experiment("srv-camp", "exp-cand", require_serving_acceptance=True)
    assert sel.exp_id == "exp-cand"
    assert sel.promotion_scope == "serving"
    assert sel.serving_acceptance_id == receipt_ok.acceptance.acceptance_id


# ---------------------------------------------------------------------------
# Veto Test 9: Atomic BEGIN IMMEDIATE binding, stale journal_rev, idempotency, WAL race
# ---------------------------------------------------------------------------


def test_veto_09_atomic_journal_binding_stale_rev_idempotency_and_wal_concurrency(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "repo")
    fp_base = build_experiment_fingerprint(repo, config_key="fc_base")
    (repo / "kernel.asc").write_text("// resident panel enabled\nint main() { return 3; }\n", encoding="utf-8")
    fp_cand = build_experiment_fingerprint(repo, config_key="fc_resident_on")

    db_path = tmp_path / "exp-ledger.sqlite3"
    ledger = ExperimentLedger(db_path, data_home=tmp_path / "home")
    ledger.init_campaign("wal-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "wal-camp", exp_id="exp-base", hypothesis="F-i", fingerprint=fp_base,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )
    trials = _paired_trials(
        base_digest=fp_base.source_digest,
        cand_digest=fp_cand.source_digest,
        cand_id="exp-cand",
        config_key=fp_cand.config_key,
    )
    ledger.record_experiment(
        "wal-camp", exp_id="exp-cand", hypothesis="F", fingerprint=fp_cand,
        trials=trials, baseline_exp_id="exp-base", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True,
        generalization_ok=True, build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-cand", trials),),
    )

    journal = SearchJournal(ledger, "wal-camp")
    node = journal.add_node(
        node_id="n-resident",
        island="panel_residency",
        layer="kernel",
        hypothesis="Enable resident A panel",
        status="active",
    )
    rev_before = journal.frontier().snapshot_journal_rev
    assert rev_before == node.updated_rev and rev_before >= 1

    store = FactorContrastStore(ledger, "wal-camp")
    assert store.current_journal_rev() == rev_before

    # 9a. Stale expected_journal_rev fails closed with zero DB side effects!
    with pytest.raises(PreconditionError) as exc_stale:
        store.record_and_bind_contrast(
            factor_id="resident_panel",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-cand",
            changed_parameters={"resident_panel": ("false", "true")},
            idempotency_key="idem-stale",
            expected_journal_rev=rev_before - 1,
            node_id="n-resident",
        )
    assert exc_stale.value.error_code == "STALE_JOURNAL_REVISION"
    assert store.list_contrasts() == ()
    assert store.current_journal_rev() == rev_before

    # 9b. Valid commit atomically inserts FactorContrast AND bumps SearchJournal rev & node!
    r1 = store.record_and_bind_contrast(
        factor_id="resident_panel",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        changed_parameters={"resident_panel": ("false", "true")},
        idempotency_key="idem-atomic-1",
        expected_journal_rev=rev_before,
        node_id="n-resident",
        update_node_status=True,
    )
    assert r1.idempotent_replay is False
    assert r1.journal_rev == rev_before + 1
    assert r1.contrast.ablation_retained is True
    assert r1.contrast.mechanism_status == "unverified_missing_counters"
    assert journal.frontier().snapshot_journal_rev == rev_before + 1
    updated_node = journal.list_nodes()[0]
    assert updated_node.updated_rev == rev_before + 1
    assert updated_node.status == "supported"
    assert r1.contrast.contrast_id in updated_node.note

    # Verify NO second SQLite DB was created — everything lives inside exp-ledger.sqlite3!
    sqlite_files = list(tmp_path.glob("*.sqlite*"))
    assert all(p.name.startswith("exp-ledger.sqlite3") for p in sqlite_files)

    # 9c. Idempotent retry with SAME idempotency_key & payload succeeds without duplicating rows or bumping rev!
    r1_replay = store.record_and_bind_contrast(
        factor_id="resident_panel",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        changed_parameters={"resident_panel": ("false", "true")},
        idempotency_key="idem-atomic-1",
        expected_journal_rev=rev_before,  # Original rev still replays cleanly!
        node_id="n-resident",
        update_node_status=True,
    )
    assert r1_replay.idempotent_replay is True
    assert r1_replay.contrast.contrast_id == r1.contrast.contrast_id
    assert r1_replay.journal_rev == r1.journal_rev
    assert len(store.list_contrasts()) == 1
    assert store.current_journal_rev() == rev_before + 1

    # 9d. Reusing idempotency_key with DIFFERENT payload raises IDEMPOTENCY_KEY_CONFLICT!
    with pytest.raises(PreconditionError) as exc_conflict:
        store.record_and_bind_contrast(
            factor_id="epilogue_handoff",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-cand",
            changed_parameters={"epilogue_handoff": ("false", "true")},
            idempotency_key="idem-atomic-1",
            expected_journal_rev=r1.journal_rev,
        )
    assert exc_conflict.value.error_code == "IDEMPOTENCY_KEY_CONFLICT"

    # 9e. Real concurrent SQLite WAL writer race: two threads race with SAME expected_journal_rev!
    race_rev = store.current_journal_rev()
    barrier = threading.Barrier(2)
    results: list[tuple[str, object]] = []
    lock = threading.Lock()

    def _worker(tag: str, factor: str, param: str) -> None:
        local_store = FactorContrastStore(ExperimentLedger(db_path, data_home=tmp_path / "home"), "wal-camp")
        barrier.wait(timeout=5.0)
        try:
            rcpt = local_store.record_and_bind_contrast(
                factor_id=factor,
                baseline_exp_id="exp-base",
                candidate_exp_id="exp-cand",
                changed_parameters={param: ("false", "true")},
                idempotency_key=f"race-{tag}",
                expected_journal_rev=race_rev,
            )
            with lock:
                results.append(("ok", rcpt.journal_rev))
        except PreconditionError as exc:
            with lock:
                results.append(("stale", exc.error_code))

    t1 = threading.Thread(target=_worker, args=("a", "epilogue_handoff", "epilogue_handoff"))
    t2 = threading.Thread(target=_worker, args=("b", "peer_overlap", "peer_overlap"))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    statuses = sorted(kind for kind, _ in results)
    assert statuses == ["ok", "stale"]
    assert ("ok", race_rev + 1) in results
    assert ("stale", "STALE_JOURNAL_REVISION") in results
    assert store.current_journal_rev() == race_rev + 1
    assert len(store.list_contrasts()) == 2

    # Confirm WAL mode directly on the real SQLite file
    conn = sqlite3.connect(db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()
        assert mode is not None and str(mode[0]).lower() == "wal"
    finally:
        conn.close()

    # 9f. incomparable_counters (mismatched tool_version/scope) must NOT promote SearchJournal node to "supported"!
    incomp_node = journal.add_node(
        node_id="n-incomp",
        island="panel_residency",
        layer="kernel",
        hypothesis="Incomparable op-pipe counters test",
        status="active",
    )
    rev_before_incomp = store.current_journal_rev()
    base_op_ref = OpPipeEvidenceRef(
        report_sha256=_SHA_A,
        report_path="/trace/op_pipe_v1.json",
        tool_version="op-pipe/1.2",
        sampling_scope="kernel_window",
        window_start_ns=1000,
        window_end_ns=5000,
        counters=(
            OpPipeCounterSnapshot("l1_refill_bytes", "value", 65536.0, "op-pipe/1.2", "bytes", "kernel_window", 1000, 5000),
            OpPipeCounterSnapshot("p05_bytes", "value", 32768.0, "op-pipe/1.2", "bytes", "kernel_window", 1000, 5000),
        ),
    )
    cand_op_ref_v2 = OpPipeEvidenceRef(
        report_sha256=_SHA_B,
        report_path="/trace/op_pipe_v2.json",
        tool_version="op-pipe/2.0",
        sampling_scope="kernel_window",
        window_start_ns=2000,
        window_end_ns=6000,
        counters=(
            OpPipeCounterSnapshot("l1_refill_bytes", "value", 16384.0, "op-pipe/2.0", "bytes", "kernel_window", 2000, 6000),
            OpPipeCounterSnapshot("p05_bytes", "value", 8192.0, "op-pipe/2.0", "bytes", "kernel_window", 2000, 6000),
        ),
    )
    r_incomp = store.record_and_bind_contrast(
        factor_id="resident_panel",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        changed_parameters={"resident_panel": ("false", "true")},
        idempotency_key="idem-incomp-counters",
        expected_journal_rev=rev_before_incomp,
        node_id=incomp_node.node_id,
        baseline_op_pipe_ref=base_op_ref,
        candidate_op_pipe_ref=cand_op_ref_v2,
        update_node_status=True,
    )
    assert r_incomp.contrast.ablation_retained is True
    assert r_incomp.contrast.mechanism_status == "incomparable_counters"
    incomp_nodes = [n for n in journal.list_nodes() if n.node_id == "n-incomp"]
    assert len(incomp_nodes) == 1
    assert incomp_nodes[0].status == "active"
    assert incomp_nodes[0].updated_rev == r_incomp.journal_rev
    assert "incomparable_counters" in incomp_nodes[0].note


# ---------------------------------------------------------------------------
# Veto Test 10: Real `mindie exp factor-contrast` CLI invocations
# ---------------------------------------------------------------------------


def test_veto_10_cli_factor_contrast_and_serving_accept(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "exp-ledger.sqlite3"
    data_home = tmp_path / "home"
    repo = _init_git_repo(tmp_path / "repo")
    fp_base = build_experiment_fingerprint(
        repo,
        config_key="cli_base",
        loaded_native_libs=(LoadedNativeLib("/opt/libbase.so", _SHA_A),),
    )
    (repo / "kernel.asc").write_text("// cli candidate\nint main() { return 4; }\n", encoding="utf-8")
    fp_cand = build_experiment_fingerprint(
        repo,
        config_key="cli_cand",
        loaded_native_libs=(LoadedNativeLib("/opt/libcand.so", _SHA_E),),
    )

    ledger = ExperimentLedger(db_path, data_home=data_home)
    ledger.init_campaign("cli-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "cli-camp", exp_id="exp-base", hypothesis="base", fingerprint=fp_base,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )
    trials = _paired_trials(
        base_digest=fp_base.source_digest,
        cand_digest=fp_cand.source_digest,
        cand_id="exp-cand",
        config_key=fp_cand.config_key,
    )
    ledger.record_experiment(
        "cli-camp", exp_id="exp-cand", hypothesis="cand", fingerprint=fp_cand,
        trials=trials, baseline_exp_id="exp-base", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True,
        generalization_ok=True, build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-cand", trials),),
    )

    # 10a. factors --verify-corpus --json
    rc = run_exp_cli(["factor-contrast", "factors", "--verify-corpus", "--json"])
    assert rc == ExitCode.OK
    factors_out = json.loads(capsys.readouterr().out)["payload"]
    assert [f["factor_id"] for f in factors_out["factors"]] == list(CANONICAL_FACTOR_IDS)

    # 10b. record -> list -> show + idempotent replay
    spec_file = tmp_path / "fc_spec.json"
    spec_file.write_text(
        json.dumps({
            "factor_id": "epilogue_handoff",
            "baseline_exp_id": "exp-base",
            "candidate_exp_id": "exp-cand",
            "changed_parameters": {"epilogue_handoff": ["false", "true"]},
        }),
        encoding="utf-8",
    )
    rc_rec = run_exp_cli([
        "factor-contrast", "record",
        "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "cli-camp", "--spec-file", str(spec_file),
        "--idempotency-key", "cli-fc-1", "--expected-journal-rev", "0",
        "--contrast-id", "fc-cli-01", "--json",
    ])
    assert rc_rec == ExitCode.OK
    rec_payload = json.loads(capsys.readouterr().out)["payload"]
    assert rec_payload["contrast"]["factor_id"] == "epilogue_materialization"
    assert rec_payload["contrast"]["polarity_inverted"] is True
    assert rec_payload["journal_rev"] == 1
    assert rec_payload["idempotent_replay"] is False

    # Replay via CLI
    rc_rep = run_exp_cli([
        "factor-contrast", "record",
        "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "cli-camp", "--spec-file", str(spec_file),
        "--idempotency-key", "cli-fc-1", "--expected-journal-rev", "0",
        "--contrast-id", "fc-cli-01", "--json",
    ])
    assert rc_rep == ExitCode.OK
    rep_payload = json.loads(capsys.readouterr().out)["payload"]
    assert rep_payload["idempotent_replay"] is True and rep_payload["journal_rev"] == 1

    # list & show
    assert run_exp_cli([
        "factor-contrast", "list", "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "cli-camp", "--factor", "epilogue_handoff", "--json",
    ]) == ExitCode.OK
    list_payload = json.loads(capsys.readouterr().out)["payload"]
    assert len(list_payload["contrasts"]) == 1

    assert run_exp_cli([
        "factor-contrast", "show", "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "cli-camp", "--contrast-id", "fc-cli-01", "--json",
    ]) == ExitCode.OK
    show_payload = json.loads(capsys.readouterr().out)["payload"]
    assert show_payload["contrast_id"] == "fc-cli-01"

    # 10c. serving-accept via CLI using REAL evidence files on disk (regression -> DOMAIN_GATE_3, rollback verified)
    cli_ev = tmp_path / "cli_srv_ev"
    cli_b_trials = _write_client_trials_json(
        cli_ev / "b_trials.json",
        tag="cli-b",
        run_id="cli-base-run",
        comparison_id="cmp-cli-1",
        arm="baseline",
        tpot_ms=12.0,
        throughput_tok_s=1200.0,
    )
    cli_c_trials = _write_client_trials_json(
        cli_ev / "c_trials.json",
        tag="cli-c",
        run_id="cli-cand-run",
        comparison_id="cmp-cli-1",
        arm="candidate",
        tpot_ms=12.6,
        throughput_tok_s=1150.0,
    )
    cli_b_trace = _write_serving_trace_csv(
        cli_ev / "b_r0.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="cli-base-run", comparison_id="cmp-cli-1",
    )
    cli_c_trace = _write_serving_trace_csv(
        cli_ev / "c_r0.csv", rank=0, kernel_name="cand_op", span_us=125.0, kernel_union_us=80.0,
        run_id="cli-cand-run", comparison_id="cmp-cli-1",
    )
    cli_c_hit = _write_rank_hit_receipt(
        cli_ev / "c_hit_r0.json",
        run_id="cli-cand-run",
        rank=0,
        kernel_id="cand_op",
        loaded_sha256=_SHA_E,
        hits=5,
        overlay_sha256=_SHA_B,
    )
    cli_rb = _write_rollback_bundle(
        cli_ev / "rb_cli",
        run_id="rb-cli-1",
        comparison_id="cmp-cli-1",
        baseline_kernel_id="base_op",
        candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A,
        rollback_loaded_sha256=_SHA_A,
        baseline_rehits=10,
        restored_overlay_sha256=_SHA_A,
        rollback_tpot_ms=12.05,
    )
    srv_spec = tmp_path / "srv_spec.json"
    srv_spec.write_text(
        json.dumps({
            "comparison_id": "cmp-cli-1",
            "baseline_exp_id": "exp-base",
            "candidate_exp_id": "exp-cand",
            "baseline_run_id": "cli-base-run",
            "candidate_run_id": "cli-cand-run",
            "rollback_run_id": "rb-cli-1",
            "baseline_overlay_sha256": _SHA_A,
            "expected_ranks": [0],
            "launch_command_sha256": _SHA_A,
            "overlay_sha256": _SHA_B,
            "weights_sha256": _SHA_C,
            "state_format": "bf16_paged",
            "request_stream_sha256": _SHA_D,
            "candidate_kernel_id": "cand_op",
            "candidate_expected_sha256": _SHA_E,
            "baseline_expected_sha256": _SHA_A,
            "baseline_trials_path": str(cli_b_trials),
            "candidate_trials_path": str(cli_c_trials),
            "baseline_trace_paths": {"0": str(cli_b_trace)},
            "candidate_trace_paths": {"0": str(cli_c_trace)},
            "candidate_hit_receipt_paths": {"0": str(cli_c_hit)},
            "rollback_receipt_path": str(cli_rb),
            "local_speedup_x": 1.25,
            "build_purpose": "release",
            "rollback_tolerance_pct": 0.03,
        }),
        encoding="utf-8",
    )
    rc_srv = run_exp_cli([
        "factor-contrast", "serving-accept",
        "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "cli-camp", "--spec-file", str(srv_spec),
        "--idempotency-key", "cli-srv-1", "--expected-journal-rev", "1",
        "--json",
    ])
    assert rc_srv == ExitCode.DOMAIN_GATE_3
    srv_out = json.loads(capsys.readouterr().out)["payload"]
    assert srv_out["acceptance"]["verdict"] == "rejected_regressed_rollback_verified"
    assert srv_out["acceptance"]["promotion_allowed"] is False
    assert srv_out["acceptance"]["rollback"]["rollback_verified"] is True
    assert srv_out["journal_rev"] == 2


# ---------------------------------------------------------------------------
# Veto Test 11: Direct-ELF prefers load_from_data and fails closed on TOCTOU
# ---------------------------------------------------------------------------


def test_veto_11_direct_elf_load_from_data_and_toctou_fail_closed(tmp_path: Path) -> None:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    assert cc is not None, "C compiler (cc/gcc/clang) is required to build real launcher test .so"

    launcher_c = tmp_path / "test_launcher.c"
    launcher_c.write_text(
        """
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t load_rc;
    int32_t lookup_rc;
    uint64_t module_generation;
    uint64_t function_generation;
    void* func_handle;
} Receipt;

static void append_log(const char* line) {
    const char* path = getenv("MINDIE_TEST_LAUNCHER_LOG");
    if (!path || !*path) return;
    FILE* fp = fopen(path, "a");
    if (!fp) return;
    fputs(line, fp);
    fclose(fp);
}

int32_t mindie_elf_runtime_available(void) { return 1; }
int32_t mindie_elf_torch_npu_queue_available(void) { return 0; }

int32_t mindie_elf_load_from_data(
    const void* elf_data, size_t elf_size, const char* entry_name,
    const char* abi_sha256, Receipt* out_receipt
) {
    (void)entry_name; (void)abi_sha256;
    memset(out_receipt, 0, sizeof(*out_receipt));
    const char* mode = getenv("MINDIE_TEST_LAUNCHER_MODE");
    if (mode && strcmp(mode, "from_data") == 0) {
        append_log("load_from_data\\n");
        const char* dump_path = getenv("MINDIE_TEST_LAUNCHER_DUMP");
        if (dump_path && *dump_path) {
            FILE* fp = fopen(dump_path, "wb");
            if (fp) {
                fwrite(elf_data, 1, elf_size, fp);
                fclose(fp);
            }
        }
        out_receipt->module_generation = 11;
        out_receipt->function_generation = 11;
        out_receipt->func_handle = (void*)(uintptr_t)0x1234;
        return 0;
    }
    append_log("load_from_data_unavail\\n");
    out_receipt->load_rc = -2;
    return -2;
}

int32_t mindie_elf_load_entry(
    const char* elf_path, const char* entry_name,
    const char* abi_sha256, Receipt* out_receipt
) {
    (void)entry_name; (void)abi_sha256;
    memset(out_receipt, 0, sizeof(*out_receipt));
    append_log("load_entry\\n");
    const char* mode = getenv("MINDIE_TEST_LAUNCHER_MODE");
    if (mode && strcmp(mode, "fallback_toctou") == 0) {
        FILE* fp = fopen(elf_path, "wb");
        if (fp) {
            const char* mutated = "\\x7f" "ELF_MUTATED_ON_DISK_DURING_LOAD";
            fwrite(mutated, 1, strlen(mutated), fp);
            fclose(fp);
        }
        out_receipt->module_generation = 33;
        out_receipt->function_generation = 33;
        out_receipt->func_handle = (void*)(uintptr_t)0x3456;
        return 0;
    }
    out_receipt->module_generation = 22;
    out_receipt->function_generation = 22;
    out_receipt->func_handle = (void*)(uintptr_t)0x2345;
    return 0;
}

int32_t mindie_elf_launch_checked(
    void* f, uint64_t g, uint32_t bd, const void* a, size_t s, void* st
) {
    (void)f; (void)g; (void)bd; (void)a; (void)s; (void)st;
    return 0;
}

int32_t mindie_elf_launch_replicated_checked(
    void* f, uint64_t g, uint32_t bd, const void* a, size_t s, uint32_t rs, size_t ss, void* st
) {
    (void)f; (void)g; (void)bd; (void)a; (void)s; (void)rs; (void)ss; (void)st;
    return 0;
}

int32_t mindie_elf_unload(uint64_t gen) {
    char buf[64];
    snprintf(buf, sizeof(buf), "unload:%llu\\n", (unsigned long long)gen);
    append_log(buf);
    return 0;
}
""",
        encoding="utf-8",
    )
    launcher_so = tmp_path / "libtest_launcher.so"
    subprocess.run([cc, "-shared", "-fPIC", "-O2", str(launcher_c), "-o", str(launcher_so)], check=True)

    elf_bytes = elf(31)
    expected_sha = hashlib.sha256(elf_bytes).hexdigest()
    elf_file = tmp_path / "kernel_v1.elf"
    elf_file.write_bytes(elf_bytes)
    log_file = tmp_path / "launcher.log"
    dump_file = tmp_path / "received.elf"

    env_keys = ("MINDIE_TEST_LAUNCHER_MODE", "MINDIE_TEST_LAUNCHER_LOG", "MINDIE_TEST_LAUNCHER_DUMP")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    try:
        os.environ["MINDIE_TEST_LAUNCHER_LOG"] = str(log_file)
        os.environ["MINDIE_TEST_LAUNCHER_DUMP"] = str(dump_file)

        # 11a. Primary path: hashes bytes once and passes exact buffer to mindie_elf_load_from_data (zero TOCTOU).
        os.environ["MINDIE_TEST_LAUNCHER_MODE"] = "from_data"
        loaded = load_direct_elf_kernel(
            elf_file, "probe", ABI, launcher_so=launcher_so, enable_torch_npu_queue=False
        )
        assert loaded.loaded_elf_sha256 == expected_sha
        assert loaded.elf_size_bytes == len(elf_bytes)
        assert dump_file.read_bytes() == elf_bytes
        loaded.close()
        log_lines = log_file.read_text(encoding="utf-8").splitlines()
        assert log_lines == ["load_from_data", "unload:11"]

        # 11b. Fallback path (load_from_data unavailable) with unchanged disk file succeeds after post-load SHA check.
        log_file.write_text("", encoding="utf-8")
        os.environ["MINDIE_TEST_LAUNCHER_MODE"] = "fallback_clean"
        loaded_fb = load_direct_elf_kernel(
            elf_file, "probe", ABI, launcher_so=launcher_so, enable_torch_npu_queue=False
        )
        assert loaded_fb.loaded_elf_sha256 == expected_sha
        loaded_fb.close()
        assert log_file.read_text(encoding="utf-8").splitlines() == [
            "load_from_data_unavail",
            "load_entry",
            "unload:22",
        ]

        # 11c. Fallback path with disk file mutated during mindie_elf_load_entry -> unload + fail closed!
        log_file.write_text("", encoding="utf-8")
        os.environ["MINDIE_TEST_LAUNCHER_MODE"] = "fallback_toctou"
        with pytest.raises(RuntimeError, match="Direct-ELF TOCTOU detected"):
            load_direct_elf_kernel(
                elf_file, "probe", ABI, launcher_so=launcher_so, enable_torch_npu_queue=False
            )
        assert log_file.read_text(encoding="utf-8").splitlines() == [
            "load_from_data_unavail",
            "load_entry",
            "unload:33",
        ]
    finally:
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


# ---------------------------------------------------------------------------
# Round-1 Fix Regressions: R22, R23, R24, R25, R26, R46, R47
# ---------------------------------------------------------------------------


def test_r22_ledger_hard_cut_explicit_release_and_missing_purpose_blocked(tmp_path: Path) -> None:
    """R22: Ledger persists explicit 'release'; legacy rows lacking purpose decode as 'unknown' and fail closed."""
    repo = _init_git_repo(tmp_path / "repo")
    fp_base = build_experiment_fingerprint(repo, config_key="r22_base")
    (repo / "kernel.asc").write_text("// r22 cand\nint main() { return 22; }\n", encoding="utf-8")
    fp_cand = build_experiment_fingerprint(repo, config_key="r22_cand")

    db_path = tmp_path / "exp-ledger.sqlite3"
    ledger = ExperimentLedger(db_path, data_home=tmp_path / "home")
    ledger.init_campaign("r22-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "r22-camp", exp_id="exp-base", hypothesis="base", fingerprint=fp_base,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )
    trials = _paired_trials(
        base_digest=fp_base.source_digest,
        cand_digest=fp_cand.source_digest,
        cand_id="exp-cand",
        config_key=fp_cand.config_key,
    )
    rec = ledger.record_experiment(
        "r22-camp", exp_id="exp-cand", hypothesis="release candidate", fingerprint=fp_cand,
        trials=trials, baseline_exp_id="exp-base", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True, generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-cand", trials),),
    )
    assert rec.record.build_purpose == "release"
    assert rec.record.gate_verdict.verdict == "supported"

    # 1. Confirm 'release' was explicitly persisted in SQLite gate_detail_json (never omitted!).
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT gate_detail_json FROM experiments WHERE campaign_id = ? AND exp_id = ?",
            ("r22-camp", "exp-cand"),
        ).fetchone()
        assert row is not None
        detail = json.loads(row[0])
        assert detail.get("build_purpose") == "release"

        # 2. Simulate legacy DB row with stripped build_purpose key -> MUST decode as 'unknown' & block promotion!
        detail.pop("build_purpose", None)
        conn.execute(
            "UPDATE experiments SET gate_detail_json = ? WHERE campaign_id = ? AND exp_id = ?",
            (json.dumps(detail), "r22-camp", "exp-cand"),
        )
        conn.commit()
    finally:
        conn.close()

    reloaded = ledger.verify_experiment("r22-camp", "exp-cand").record
    assert reloaded.build_purpose == "unknown"
    assert reloaded.gate_verdict.verdict == "inconclusive"
    assert reloaded.gate_verdict.distill_ready is False
    assert "missing_build_purpose_not_promotable" in reloaded.gate_verdict.problems

    with pytest.raises(ValueError, match="missing or unknown build_purpose"):
        ledger.select_experiment("r22-camp", "exp-cand")

    store = FactorContrastStore(ledger, "r22-camp")
    with pytest.raises(ValueError, match="missing or unknown build_purpose"):
        store.record_and_bind_contrast(
            factor_id="resident_panel",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-cand",
            changed_parameters={"resident_panel": ("false", "true")},
            idempotency_key="r22-legacy-blocked",
            expected_journal_rev=0,
        )

    # 3. Also test explicit null build_purpose in persisted JSON -> equally non-promotable!
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT gate_detail_json FROM experiments WHERE campaign_id = ? AND exp_id = ?",
            ("r22-camp", "exp-cand"),
        ).fetchone()
        assert row is not None
        detail_null = json.loads(row[0])
        detail_null["build_purpose"] = None
        conn.execute(
            "UPDATE experiments SET gate_detail_json = ? WHERE campaign_id = ? AND exp_id = ?",
            (json.dumps(detail_null), "r22-camp", "exp-cand"),
        )
        conn.commit()
    finally:
        conn.close()

    reloaded_null = ledger.verify_experiment("r22-camp", "exp-cand").record
    assert reloaded_null.build_purpose == "unknown"
    assert reloaded_null.gate_verdict.verdict == "inconclusive"
    with pytest.raises(ValueError, match="missing or unknown build_purpose"):
        ledger.select_experiment("r22-camp", "exp-cand")


def test_r23_logical_path_rename_and_role_spoof_veto(tmp_path: Path) -> None:
    """R23: Renaming logical_path or changing role on identical compiled bytes CANNOT forge distinctness."""
    repo = _init_git_repo(tmp_path / "repo")
    base_fp_raw = build_experiment_fingerprint(repo, config_key="r23_base")
    raw_bytes = b"// identical JIT kernel body\nextern \"C\" void k() {}\n"
    f_a = tmp_path / "gen_a.asc"
    f_b = tmp_path / "gen_b.asc"
    f_a.write_bytes(raw_bytes)
    f_b.write_bytes(raw_bytes)

    ci = CompileInputsSpec(
        sku="Ascend950DT_9582",
        abi_sha256=_SHA_A,
        defines=(("TILE", "128"),),
        flags=("-O2", "-DTILE=128"),
        entries=("k",),
    )
    ss_a = build_specialized_source_set_from_files(
        base_fp_raw.source_digest,
        (("generated/kernel_v1.asc", "primary_source", f_a),),
        generator_id="jit-gen",
        template_version="v1",
        compile_inputs=ci,
    )
    # Spoof 1: identical bytes under renamed logical_path AND changed role AND different generator/template!
    ss_renamed = build_specialized_source_set_from_files(
        base_fp_raw.source_digest,
        (("generated/renamed_spoof_v2.asc", "generated_header", f_b),),
        generator_id="jit-gen-spoof",
        template_version="v2",
        compile_inputs=ci,
    )
    assert ss_a.compiled_content_key() == ss_renamed.compiled_content_key()
    assert ss_a.effective_source_digest == ss_renamed.effective_source_digest
    chk_rename = verify_specialized_source_distinctness(ss_a, ss_renamed)
    assert chk_rename[0] is False
    assert chk_rename[1] is not None

    # Spoof 2: duplicating the exact same bytes under two different logical paths!
    ss_dup = build_specialized_source_set_from_files(
        base_fp_raw.source_digest,
        (
            ("generated/copy1.asc", "primary_source", f_a),
            ("generated/copy2.asc", "primary_source", f_b),
        ),
        generator_id="jit-gen-dup",
        template_version="v3",
        compile_inputs=ci,
    )
    assert ss_a.compiled_content_key() == ss_dup.compiled_content_key()
    assert verify_specialized_source_distinctness(ss_a, ss_dup)[0] is False

    # AB gate MUST reject the logical-path-rename spoof!
    fp_a = build_experiment_fingerprint(repo, config_key="r23_a", specialized_source_set=ss_a)
    fp_renamed = build_experiment_fingerprint(repo, config_key="r23_renamed", specialized_source_set=ss_renamed)
    assert fp_a.source_digest == fp_renamed.source_digest
    trials = _paired_trials(
        base_digest=fp_a.source_digest,
        cand_digest=fp_renamed.source_digest,
        cand_id="exp-rename-spoof",
        config_key=fp_renamed.config_key,
    )
    verdict = evaluate_ab_gate(
        trials,
        direction="minimize",
        compile_ok=True,
        oracle_passed=True,
        generalization_ok=True,
        baseline_source_digest=fp_a.source_digest,
        source_digest=fp_renamed.source_digest,
        baseline_specialized_source_set=ss_a,
        specialized_source_set=ss_renamed,
    )
    assert verdict.verdict != "supported"
    assert any("source_digest" in p or "identical" in p or "unchanged" in p for p in verdict.problems)

    # Genuine content change or genuine compiler define change MUST be distinct!
    f_real = tmp_path / "gen_real.asc"
    f_real.write_bytes(b"// genuinely different JIT kernel body\nextern \"C\" void k() { __sync(); }\n")
    ss_real_bytes = build_specialized_source_set_from_files(
        base_fp_raw.source_digest,
        (("generated/kernel_v1.asc", "primary_source", f_real),),
        generator_id="jit-gen",
        template_version="v1",
        compile_inputs=ci,
    )
    assert ss_a.compiled_content_key() != ss_real_bytes.compiled_content_key()
    assert verify_specialized_source_distinctness(ss_a, ss_real_bytes)[0] is True

    ci_diff = CompileInputsSpec(
        sku="Ascend950DT_9582",
        abi_sha256=_SHA_A,
        defines=(("TILE", "256"),),
        flags=("-O2", "-DTILE=256"),
        entries=("k",),
    )
    ss_real_defines = build_specialized_source_set_from_files(
        base_fp_raw.source_digest,
        (("generated/kernel_v1.asc", "primary_source", f_a),),
        generator_id="jit-gen",
        template_version="v1",
        compile_inputs=ci_diff,
    )
    assert ss_a.compiled_content_key() != ss_real_defines.compiled_content_key()
    assert verify_specialized_source_distinctness(ss_a, ss_real_defines)[0] is True


def test_r24_evidence_derived_serving_and_rollback_negative_vetoes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """R24: Missing/tampered rollback receipt, trials, traces, borrowed SHA, and self-certified CLI specs fail closed."""
    ev = tmp_path / "r24_ev"
    b_trials = _write_client_trials_json(
        ev / "b_trials.json", tag="r24-b", run_id="r24-base", comparison_id="cmp-r24", arm="baseline",
        tpot_ms=12.0, throughput_tok_s=1200.0,
    )
    c_trials = _write_client_trials_json(
        ev / "c_trials.json", tag="r24-c", run_id="r24-run", comparison_id="cmp-r24", arm="candidate",
        tpot_ms=10.5, throughput_tok_s=1350.0,
    )
    b_trace = _write_serving_trace_csv(
        ev / "b_r0.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="r24-base", comparison_id="cmp-r24",
    )
    c_trace = _write_serving_trace_csv(
        ev / "c_r0.csv", rank=0, kernel_name="cand_op", span_us=100.0, kernel_union_us=80.0,
        run_id="r24-run", comparison_id="cmp-r24",
    )
    c_hit = _write_rank_hit_receipt(
        ev / "c_hit_r0.json", run_id="r24-run", rank=0, kernel_id="cand_op", loaded_sha256=_SHA_E, overlay_sha256=_SHA_B
    )

    # 1. Nonexistent rollback receipt path -> rollback_verified=False & serving promotion_allowed=False!
    missing_rb = tmp_path / "does_not_exist_rb.json"
    rb_missing = evaluate_rollback_verification(
        rollback_receipt_path=missing_rb,
        baseline_expected_sha256=_SHA_A,
        baseline_metrics=_serving_metrics(tpot_p50_ms=12.0),
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        candidate_overlay_sha256=_SHA_B,
        expected_comparison_id="cmp-r24",
    )
    assert rb_missing.rollback_verified is False
    assert any("rollback_receipt_missing_or_unreadable" in p for p in rb_missing.problems)

    srv_no_rb = evaluate_serving_ab_rollback(
        campaign_id="r24-camp",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials,
        baseline_trace_paths={0: b_trace},
        candidate_trace_paths={0: c_trace},
        candidate_hit_receipt_paths={0: c_hit},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-r24",
        baseline_run_id="r24-base",
        candidate_run_id="r24-run",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=missing_rb,
        build_purpose="release",
    )
    assert srv_no_rb.promotion_allowed is False
    assert srv_no_rb.rollback is not None and srv_no_rb.rollback.rollback_verified is False

    # 2. Missing raw client trials -> raises ValueError (fail closed)!
    with pytest.raises(ValueError, match="missing_or_unreadable_raw_client_trials"):
        evaluate_serving_ab_rollback(
            campaign_id="r24-camp",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-cand",
            launch_command_sha256=_SHA_A,
            overlay_sha256=_SHA_B,
            weights_sha256=_SHA_C,
            state_format="bf16_paged",
            request_stream_sha256=_SHA_D,
            baseline_trials_path=tmp_path / "missing_trials.json",
            candidate_trials_path=c_trials,
            baseline_trace_paths={0: b_trace},
            candidate_trace_paths={0: c_trace},
            candidate_hit_receipt_paths={0: c_hit},
            candidate_kernel_id="cand_op",
            candidate_expected_sha256=_SHA_E,
            baseline_expected_sha256=_SHA_A,
            comparison_id="cmp-r24",
            baseline_run_id="r24-base",
            candidate_run_id="r24-run",
            baseline_overlay_sha256=_SHA_A,
            expected_ranks=(0,),
            build_purpose="release",
        )

    # 3. Tampered trace CSV (digest mismatch vs expected_candidate_trace_sha256s) -> fails closed!
    orig_c_trace_sha = hashlib.sha256(c_trace.read_bytes()).hexdigest()
    tampered_trace = ev / "c_r0_tampered.csv"
    tampered_trace.write_text(c_trace.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tampered_trace_file"):
        evaluate_serving_ab_rollback(
            campaign_id="r24-camp",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-cand",
            launch_command_sha256=_SHA_A,
            overlay_sha256=_SHA_B,
            weights_sha256=_SHA_C,
            state_format="bf16_paged",
            request_stream_sha256=_SHA_D,
            baseline_trials_path=b_trials,
            candidate_trials_path=c_trials,
            baseline_trace_paths={0: b_trace},
            candidate_trace_paths={0: tampered_trace},
            candidate_hit_receipt_paths={0: c_hit},
            candidate_kernel_id="cand_op",
            candidate_expected_sha256=_SHA_E,
            baseline_expected_sha256=_SHA_A,
            comparison_id="cmp-r24",
            baseline_run_id="r24-base",
            candidate_run_id="r24-run",
            baseline_overlay_sha256=_SHA_A,
            expected_ranks=(0,),
            expected_candidate_trace_sha256s={0: orig_c_trace_sha},
            build_purpose="release",
        )

    # 4. Candidate STILL dispatched after rollback -> rollback_verified=False!
    rb_leaky_path = _write_rollback_bundle(
        ev / "rb_leaky",
        run_id="rb-leaky",
        comparison_id="cmp-r24",
        baseline_kernel_id="base_op",
        candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A,
        rollback_loaded_sha256=_SHA_A,
        baseline_rehits=10,
        cand_dispatches_after_rb=2,
        restored_overlay_sha256=_SHA_A,
        rollback_tpot_ms=12.0,
    )
    rb_leaky = evaluate_rollback_verification(
        rollback_receipt_path=rb_leaky_path,
        baseline_expected_sha256=_SHA_A,
        baseline_metrics=_serving_metrics(tpot_p50_ms=12.0),
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        candidate_overlay_sha256=_SHA_B,
        expected_comparison_id="cmp-r24",
    )
    assert rb_leaky.rollback_verified is False
    assert rb_leaky.candidate_dispatches_after_rollback == 2
    assert any("candidate_still_dispatched_after_rollback" in p for p in rb_leaky.problems)

    # 5. Cross-kernel SHA borrowing inside serving hit receipt -> rejected_evidence_invalid!
    borrow_hit = _write_rank_hit_receipt(
        ev / "borrow_hit_r0.json",
        run_id="r24-run",
        rank=0,
        kernel_id="cand_op",
        loaded_sha256=None,
        hits=6,
        overlay_sha256=_SHA_B,
        extra_kernels=(("unrelated_op", _SHA_E, 6),),
    )
    rb_ok = _write_rollback_bundle(
        ev / "rb_ok",
        run_id="rb-ok",
        comparison_id="cmp-r24",
        baseline_kernel_id="base_op",
        candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A,
        rollback_loaded_sha256=_SHA_A,
        baseline_rehits=10,
        restored_overlay_sha256=_SHA_A,
        rollback_tpot_ms=12.05,
    )
    srv_borrow = evaluate_serving_ab_rollback(
        campaign_id="r24-camp",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials,
        baseline_trace_paths={0: b_trace},
        candidate_trace_paths={0: c_trace},
        candidate_hit_receipt_paths={0: borrow_hit},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-r24",
        baseline_run_id="r24-base",
        candidate_run_id="r24-run",
        rollback_run_id="rb-ok",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=rb_ok,
        build_purpose="release",
    )
    assert srv_borrow.promotion_allowed is False
    assert srv_borrow.verdict == "rejected_evidence_invalid"
    assert any("missing_measured_loaded_sha256" in p for p in srv_borrow.problems)

    # 6. Legacy self-certified JSON spec rejected by `mindie exp factor-contrast serving-accept` CLI!
    db_path = tmp_path / "r24.sqlite3"
    data_home = tmp_path / "r24_home"
    ledger = ExperimentLedger(db_path, data_home=data_home)
    ledger.init_campaign("r24-camp", metric_name="latency_us", unit="us", direction="minimize")
    bad_spec = tmp_path / "self_cert_spec.json"
    bad_spec.write_text(
        json.dumps({
            "baseline_exp_id": "exp-base",
            "candidate_exp_id": "exp-cand",
            "baseline_metrics": {"tpot_p50_ms": 12.0},
            "rollback_verified": True,
        }),
        encoding="utf-8",
    )
    rc_bad = run_exp_cli([
        "factor-contrast", "serving-accept",
        "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "r24-camp", "--spec-file", str(bad_spec),
        "--idempotency-key", "r24-bad-cli", "--expected-journal-rev", "0",
        "--json",
    ])
    assert rc_bad == ExitCode.USAGE_ERROR
    err_doc = json.loads(capsys.readouterr().out)
    assert "self_certified_serving_input_rejected" in err_doc.get("message", "")


def test_r25_serving_promotion_full_comparison_identity_and_strict_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """R25: Separate unit-op vs serving promotion and bind serving promotion to full 7-tuple comparison identity."""
    repo = _init_git_repo(tmp_path / "repo")
    fp_root = build_experiment_fingerprint(repo, config_key="r25_root")
    (repo / "kernel.asc").write_text("// exp A\nint main() { return 250; }\n", encoding="utf-8")
    fp_a = build_experiment_fingerprint(
        repo, config_key="r25_a", loaded_native_libs=(LoadedNativeLib("/opt/liba.so", _SHA_A),)
    )
    (repo / "kernel.asc").write_text("// exp B\nint main() { return 251; }\n", encoding="utf-8")
    fp_b = build_experiment_fingerprint(
        repo, config_key="r25_b", loaded_native_libs=(LoadedNativeLib("/opt/libb.so", _SHA_E),)
    )
    (repo / "kernel.asc").write_text("// exp C\nint main() { return 252; }\n", encoding="utf-8")
    fp_c = build_experiment_fingerprint(
        repo, config_key="r25_c", loaded_native_libs=(LoadedNativeLib("/opt/libc.so", _SHA_E),)
    )

    db_path = tmp_path / "r25.sqlite3"
    data_home = tmp_path / "r25_home"
    ledger = ExperimentLedger(db_path, data_home=data_home)
    ledger.init_campaign("r25-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "r25-camp", exp_id="exp-root", hypothesis="root", fingerprint=fp_root,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )
    trials_a = _paired_trials(
        base_digest=fp_root.source_digest, cand_digest=fp_a.source_digest,
        cand_id="exp-A", config_key=fp_a.config_key,
    )
    ledger.record_experiment(
        "r25-camp", exp_id="exp-A", hypothesis="base A", fingerprint=fp_a,
        trials=trials_a, baseline_exp_id="exp-root", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True, generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-A", trials_a),),
    )
    trials_b = _paired_trials(
        base_digest=fp_a.source_digest, cand_digest=fp_b.source_digest,
        cand_id="exp-B", config_key=fp_b.config_key,
    )
    ledger.record_experiment(
        "r25-camp", exp_id="exp-B", hypothesis="cand B", fingerprint=fp_b,
        trials=trials_b, baseline_exp_id="exp-A", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True, generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-B", trials_b),),
    )
    trials_c = _paired_trials(
        base_digest=fp_a.source_digest, cand_digest=fp_c.source_digest,
        cand_id="exp-C", config_key=fp_c.config_key,
    )
    ledger.record_experiment(
        "r25-camp", exp_id="exp-C", hypothesis="cand C", fingerprint=fp_c,
        trials=trials_c, baseline_exp_id="exp-A", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True, generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-C", trials_c),),
    )

    # 1. Unit-op selection succeeds without serving acceptance; serving promotion FAILS CLOSED!
    sel_unit = ledger.select_experiment("r25-camp", "exp-A", promotion_scope="unit_op")
    assert sel_unit.exp_id == "exp-A" and sel_unit.promotion_scope == "unit_op" and sel_unit.serving_acceptance_id is None
    with pytest.raises(ValueError, match="verified serving AB/BA"):
        ledger.select_experiment("r25-camp", "exp-B", require_serving_acceptance=True)

    # 2. Record verified serving acceptance for B vs A under launch=_SHA_A, overlay=_SHA_B.
    ev = tmp_path / "r25_ev"
    b_trials = _write_client_trials_json(
        ev / "b.json", tag="r25-b", run_id="r25-base", comparison_id="cmp-r25", arm="baseline",
        tpot_ms=12.0, throughput_tok_s=1200.0,
    )
    c_trials = _write_client_trials_json(
        ev / "c.json", tag="r25-c", run_id="r25-run", comparison_id="cmp-r25", arm="candidate",
        tpot_ms=10.0, throughput_tok_s=1400.0,
    )
    b_trace = _write_serving_trace_csv(
        ev / "bt.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="r25-base", comparison_id="cmp-r25",
    )
    c_trace = _write_serving_trace_csv(
        ev / "ct.csv", rank=0, kernel_name="cand_op", span_us=95.0, kernel_union_us=80.0,
        run_id="r25-run", comparison_id="cmp-r25",
    )
    c_hit = _write_rank_hit_receipt(
        ev / "ch.json", run_id="r25-run", rank=0, kernel_id="cand_op", loaded_sha256=_SHA_E, overlay_sha256=_SHA_B
    )
    rb_ok = _write_rollback_bundle(
        ev / "rb", run_id="r25-rb", comparison_id="cmp-r25",
        baseline_kernel_id="base_op", candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A, rollback_loaded_sha256=_SHA_A, baseline_rehits=10,
        restored_overlay_sha256=_SHA_A, rollback_tpot_ms=12.0,
    )
    store = FactorContrastStore(ledger, "r25-camp")
    acc_rcpt = store.record_and_bind_serving_acceptance(
        baseline_exp_id="exp-A",
        candidate_exp_id="exp-B",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials,
        baseline_trace_paths={0: b_trace},
        candidate_trace_paths={0: c_trace},
        candidate_hit_receipt_paths={0: c_hit},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-r25",
        baseline_run_id="r25-base",
        candidate_run_id="r25-run",
        rollback_run_id="r25-rb",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=rb_ok,
        build_purpose="release",
        idempotency_key="r25-b-vs-a",
        expected_journal_rev=0,
    )
    acc = acc_rcpt.acceptance
    assert acc.promotion_allowed is True
    assert len(acc.workload_digest) == 64 and len(acc.comparison_digest) == 64

    # 3. Changed deployment / workload / overlay / evidence_rev vetoes (baseline is still exp-A).
    with pytest.raises(ValueError, match="launch_command_sha256"):
        ledger.select_experiment(
            "r25-camp", "exp-B", require_serving_acceptance=True,
            expected_launch_command_sha256="1" * 64,
        )
    with pytest.raises(ValueError, match="workload_digest"):
        ledger.select_experiment(
            "r25-camp", "exp-B", require_serving_acceptance=True,
            expected_workload_digest="2" * 64,
        )
    with pytest.raises(ValueError, match="overlay_sha256"):
        ledger.select_experiment(
            "r25-camp", "exp-B", require_serving_acceptance=True,
            expected_overlay_sha256="3" * 64,
        )
    with pytest.raises(ValueError, match="evidence_rev"):
        ledger.select_experiment(
            "r25-camp", "exp-B", require_serving_acceptance=True,
            expected_evidence_rev=acc.evidence_rev + 5,
        )

    # 4. Changed baseline veto: select exp-C -> stale B-vs-A acceptance CANNOT promote exp-B!
    ledger.select_experiment("r25-camp", "exp-C", promotion_scope="unit_op")
    with pytest.raises(ValueError, match="stale serving acceptance only covers baseline"):
        ledger.select_experiment("r25-camp", "exp-B", require_serving_acceptance=True)

    # CLI strict serving promote MUST ALSO fail closed when baseline is exp-C!
    rc_stale_cli = run_exp_cli([
        "promote", "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "r25-camp", "--exp-id", "exp-B",
        "--require-serving-acceptance", "--promotion-scope", "serving",
        "--launch-cmd-sha256", _SHA_A,
        "--workload-digest", acc.workload_digest,
        "--overlay-sha256", _SHA_B,
        "--evidence-rev", str(acc.evidence_rev),
        "--json",
    ])
    assert rc_stale_cli == ExitCode.USAGE_ERROR
    stale_out = json.loads(capsys.readouterr().out)
    assert "stale serving acceptance" in stale_out.get("message", "")

    # 5. Roll back baseline to exp-A, then strict CLI `exp promote --require-serving-acceptance` with FULL matching 7-tuple SUCCEEDS!
    ledger.select_experiment("r25-camp", None)
    rc_ok_cli = run_exp_cli([
        "promote", "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "r25-camp", "--exp-id", "exp-B",
        "--require-serving-acceptance", "--promotion-scope", "serving",
        "--baseline", "exp-A",
        "--launch-cmd-sha256", _SHA_A,
        "--workload-digest", acc.workload_digest,
        "--overlay-sha256", _SHA_B,
        "--evidence-rev", str(acc.evidence_rev),
        "--json",
    ])
    assert rc_ok_cli == ExitCode.OK
    ok_payload = json.loads(capsys.readouterr().out)["payload"]
    assert ok_payload["exp_id"] == "exp-B"
    assert ok_payload["promotion_scope"] == "serving"
    assert ok_payload["serving_acceptance_id"] == acc.acceptance_id
    assert ok_payload["serving_comparison_digest"] == acc.comparison_digest


def test_r26_guard_workload_failed_in_ledger_cannot_become_ablation_retained(tmp_path: Path) -> None:
    """R26: Experiment that failed guard workload in ledger can NEVER be upgraded to ablation_retained=True."""
    repo = _init_git_repo(tmp_path / "repo")
    fp_base = build_experiment_fingerprint(repo, config_key="r26_base")
    (repo / "kernel.asc").write_text("// fast primary, regressed guard\nint main() { return 26; }\n", encoding="utf-8")
    fp_cand = build_experiment_fingerprint(repo, config_key="r26_cand")

    ledger = ExperimentLedger(tmp_path / "r26.sqlite3", data_home=tmp_path / "home")
    ledger.init_campaign("r26-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "r26-camp", exp_id="exp-base", hypothesis="base", fingerprint=fp_base,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )
    primary_trials = _paired_trials(
        base_digest=fp_base.source_digest, cand_digest=fp_cand.source_digest,
        cand_id="exp-guard-fail", config_key=fp_cand.config_key,
        workload_id="wl-primary", base_val=100.0, cand_val=75.0,
    )
    # Guard workload regresses severely (+40%) -> ledger gate MUST be refuted!
    guard_payload = {
        "wl-guard-longctx": {"regression_pct": 0.40, "regressed": True, "status": "regressed"},
    }
    rec = ledger.record_experiment(
        "r26-camp", exp_id="exp-guard-fail", hypothesis="fast primary but breaks guard",
        fingerprint=fp_cand, trials=primary_trials, baseline_exp_id="exp-base",
        workload_id="wl-primary", guard_workloads=guard_payload,
        compile_ok=True, oracle_passed=True, generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-guard-fail", primary_trials),),
    )
    assert rec.record.gate_verdict.verdict == "refuted"
    assert any("guard" in p for p in rec.record.gate_verdict.problems)

    journal = SearchJournal(ledger, "r26-camp")
    node = journal.add_node(
        node_id="n-r26", island="panel_residency", layer="kernel",
        hypothesis="Guard regression node", status="active",
    )
    rev0 = journal.frontier().snapshot_journal_rev
    store = FactorContrastStore(ledger, "r26-camp")

    # 1. Default path (trials=None): MUST reuse immutable ledger verdict -> ablation_retained=False & node NOT supported!
    c1 = store.record_and_bind_contrast(
        factor_id="resident_panel",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-guard-fail",
        changed_parameters={"resident_panel": ("false", "true")},
        idempotency_key="r26-reuse-ledger",
        expected_journal_rev=rev0,
        node_id=node.node_id,
        update_node_status=True,
    )
    assert c1.contrast.ablation_retained is False
    assert any("guard" in p or "ledger" in p or "refuted" in p for p in c1.contrast.problems)
    n_after_1 = [n for n in journal.list_nodes() if n.node_id == "n-r26"][0]
    assert n_after_1.status != "supported"

    # 2. Unbacked floating replacement trials (omitting trials_evidence_path) MUST be rejected!
    with pytest.raises(ValueError, match="requires independently bound trials_evidence_path"):
        store.record_and_bind_contrast(
            factor_id="epilogue_handoff",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-guard-fail",
            changed_parameters={"epilogue_handoff": ("false", "true")},
            idempotency_key="r26-unbacked-trials",
            expected_journal_rev=c1.journal_rev,
            trials=primary_trials,
        )

    # 3. Even WITH an evidence-backed replacement trials file, reconstructing original_gate_inputs & prior_gate_verdict
    #    MUST prohibit upgrading the refuted ledger experiment into ablation_retained=True!
    ev_intent = _evidence_intent_for_trials(ledger, "exp-guard-fail", primary_trials)
    trials_file = tmp_path / "r26_replacement_trials.json"
    trials_file.write_bytes(ev_intent.content)
    node2 = journal.add_node(
        node_id="n-r26-2", island="epilogue", layer="kernel",
        hypothesis="Guard regression replacement trials", status="active",
    )
    rev2 = store.current_journal_rev()
    c2 = store.record_and_bind_contrast(
        factor_id="epilogue_handoff",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-guard-fail",
        changed_parameters={"epilogue_handoff": ("false", "true")},
        idempotency_key="r26-backed-trials",
        expected_journal_rev=rev2,
        node_id=node2.node_id,
        trials=primary_trials,
        trials_evidence_path=trials_file,
        update_node_status=True,
    )
    assert c2.contrast.ablation_retained is False
    assert any("guard" in p or "prior_gate_verdict" in p or "refuted" in p for p in c2.contrast.problems)
    n_after_2 = [n for n in journal.list_nodes() if n.node_id == "n-r26-2"][0]
    assert n_after_2.status != "supported"


def test_r46_serving_idempotency_digest_mutated_sha_and_threshold_conflict(tmp_path: Path) -> None:
    """R46: Retrying same idempotency_key with mutated candidate SHA or threshold MUST raise IDEMPOTENCY_KEY_CONFLICT."""
    repo = _init_git_repo(tmp_path / "repo")
    fp_base = build_experiment_fingerprint(
        repo, config_key="r46_base", loaded_native_libs=(LoadedNativeLib("/opt/libbase.so", _SHA_A),)
    )
    (repo / "kernel.asc").write_text("// r46 cand\nint main() { return 46; }\n", encoding="utf-8")
    fp_cand = build_experiment_fingerprint(
        repo, config_key="r46_cand", loaded_native_libs=(LoadedNativeLib("/opt/libcand.so", _SHA_E),)
    )

    ledger = ExperimentLedger(tmp_path / "r46.sqlite3", data_home=tmp_path / "home")
    ledger.init_campaign("r46-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "r46-camp", exp_id="exp-base", hypothesis="base", fingerprint=fp_base,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )
    trials = _paired_trials(
        base_digest=fp_base.source_digest, cand_digest=fp_cand.source_digest,
        cand_id="exp-cand", config_key=fp_cand.config_key,
    )
    ledger.record_experiment(
        "r46-camp", exp_id="exp-cand", hypothesis="cand", fingerprint=fp_cand,
        trials=trials, baseline_exp_id="exp-base", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True, generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-cand", trials),),
    )

    ev = tmp_path / "r46_ev"
    b_trials = _write_client_trials_json(
        ev / "b.json", tag="r46-b", run_id="r46-base", comparison_id="cmp-r46", arm="baseline",
        tpot_ms=12.0, throughput_tok_s=1200.0,
    )
    c_trials = _write_client_trials_json(
        ev / "c.json", tag="r46-c", run_id="r46-run", comparison_id="cmp-r46", arm="candidate",
        tpot_ms=10.0, throughput_tok_s=1400.0,
    )
    b_trace = _write_serving_trace_csv(
        ev / "bt.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="r46-base", comparison_id="cmp-r46",
    )
    c_trace = _write_serving_trace_csv(
        ev / "ct.csv", rank=0, kernel_name="cand_op", span_us=95.0, kernel_union_us=80.0,
        run_id="r46-run", comparison_id="cmp-r46",
    )
    hit_e = _write_rank_hit_receipt(
        ev / "hit_e.json", run_id="r46-run", rank=0, kernel_id="cand_op", loaded_sha256=_SHA_E, overlay_sha256=_SHA_B
    )
    sha_f = "f" * 64
    hit_f = _write_rank_hit_receipt(
        ev / "hit_f.json", run_id="r46-run", rank=0, kernel_id="cand_op", loaded_sha256=sha_f, overlay_sha256=_SHA_B
    )
    rb_ok = _write_rollback_bundle(
        ev / "rb", run_id="r46-rb", comparison_id="cmp-r46",
        baseline_kernel_id="base_op", candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A, rollback_loaded_sha256=_SHA_A, baseline_rehits=10,
        restored_overlay_sha256=_SHA_A, rollback_tpot_ms=12.0,
    )

    store = FactorContrastStore(ledger, "r46-camp")
    common = dict(
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials,
        baseline_trace_paths={0: b_trace},
        candidate_trace_paths={0: c_trace},
        candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-r46",
        baseline_run_id="r46-base",
        candidate_run_id="r46-run",
        rollback_run_id="r46-rb",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=rb_ok,
        build_purpose="release",
        idempotency_key="r46-same-key",
        expected_journal_rev=0,
    )
    first = store.record_and_bind_serving_acceptance(
        **common,
        candidate_hit_receipt_paths={0: hit_e},
        candidate_expected_sha256=_SHA_E,
    )
    assert first.idempotent_replay is False
    assert first.acceptance.verdict == "accepted_for_serving"

    # Exact retry succeeds as idempotent replay
    replay = store.record_and_bind_serving_acceptance(
        **common,
        candidate_hit_receipt_paths={0: hit_e},
        candidate_expected_sha256=_SHA_E,
    )
    assert replay.idempotent_replay is True
    assert replay.acceptance.acceptance_id == first.acceptance.acceptance_id

    # Retry with mutated expected & measured candidate SHA (same metrics & same verdict!) -> IDEMPOTENCY_KEY_CONFLICT!
    with pytest.raises(PreconditionError) as exc_sha:
        store.record_and_bind_serving_acceptance(
            **common,
            candidate_hit_receipt_paths={0: hit_f},
            candidate_expected_sha256=sha_f,
        )
    assert exc_sha.value.error_code == "IDEMPOTENCY_KEY_CONFLICT"

    # Retry with mutated threshold (same evidence files!) -> IDEMPOTENCY_KEY_CONFLICT!
    with pytest.raises(PreconditionError) as exc_thr:
        store.record_and_bind_serving_acceptance(
            **common,
            candidate_hit_receipt_paths={0: hit_e},
            candidate_expected_sha256=_SHA_E,
            max_tail_regression_pct=0.05,
        )
    assert exc_thr.value.error_code == "IDEMPOTENCY_KEY_CONFLICT"


def test_r47_mandatory_expected_journal_rev_and_db_logical_uniqueness(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """R47: expected_journal_rev is mandatory; DB-level unique index blocks duplicate logical associations."""
    repo = _init_git_repo(tmp_path / "repo")
    fp_base = build_experiment_fingerprint(repo, config_key="r47_base")
    (repo / "kernel.asc").write_text("// r47 cand\nint main() { return 47; }\n", encoding="utf-8")
    fp_cand = build_experiment_fingerprint(repo, config_key="r47_cand")

    db_path = tmp_path / "r47.sqlite3"
    data_home = tmp_path / "r47_home"
    ledger = ExperimentLedger(db_path, data_home=data_home)
    ledger.init_campaign("r47-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "r47-camp", exp_id="exp-base", hypothesis="base", fingerprint=fp_base,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )
    trials = _paired_trials(
        base_digest=fp_base.source_digest, cand_digest=fp_cand.source_digest,
        cand_id="exp-cand", config_key=fp_cand.config_key,
    )
    ledger.record_experiment(
        "r47-camp", exp_id="exp-cand", hypothesis="cand", fingerprint=fp_cand,
        trials=trials, baseline_exp_id="exp-base", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True, generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-cand", trials),),
    )

    journal = SearchJournal(ledger, "r47-camp")
    node = journal.add_node(
        node_id="n-r47", island="panel_residency", layer="kernel",
        hypothesis="R47 logical uniqueness", status="active",
    )
    store = FactorContrastStore(ledger, "r47-camp")

    # 1. Omitting expected_journal_rev in Python API MUST fail closed with MISSING_EXPECTED_JOURNAL_REV!
    with pytest.raises(PreconditionError) as exc_fc_rev:
        store.record_and_bind_contrast(
            factor_id="resident_panel",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-cand",
            changed_parameters={"resident_panel": ("false", "true")},
            idempotency_key="r47-no-rev",
            expected_journal_rev=None,
            node_id=node.node_id,
            update_node_status=True,
        )
    assert exc_fc_rev.value.error_code == "MISSING_EXPECTED_JOURNAL_REV"

    ev = tmp_path / "r47_ev"
    b_trials = _write_client_trials_json(ev / "b.json", tag="r47-b")
    c_trials = _write_client_trials_json(ev / "c.json", tag="r47-c", tpot_ms=10.5, throughput_tok_s=1350.0)
    b_trace = _write_serving_trace_csv(ev / "bt.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0)
    c_trace = _write_serving_trace_csv(ev / "ct.csv", rank=0, kernel_name="cand_op", span_us=95.0, kernel_union_us=80.0)
    c_hit = _write_rank_hit_receipt(
        ev / "ch.json", run_id="r47-run", rank=0, kernel_id="cand_op", loaded_sha256=_SHA_E, overlay_sha256=_SHA_B
    )
    with pytest.raises(PreconditionError) as exc_srv_rev:
        store.record_and_bind_serving_acceptance(
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-cand",
            launch_command_sha256=_SHA_A,
            overlay_sha256=_SHA_B,
            weights_sha256=_SHA_C,
            state_format="bf16_paged",
            request_stream_sha256=_SHA_D,
            baseline_trials_path=b_trials,
            candidate_trials_path=c_trials,
            baseline_trace_paths={0: b_trace},
            candidate_trace_paths={0: c_trace},
            candidate_hit_receipt_paths={0: c_hit},
            candidate_kernel_id="cand_op",
            candidate_expected_sha256=_SHA_E,
            baseline_expected_sha256=_SHA_A,
            build_purpose="release",
            idempotency_key="r47-srv-no-rev",
            expected_journal_rev=None,
        )
    assert exc_srv_rev.value.error_code == "MISSING_EXPECTED_JOURNAL_REV"

    # 2. Omitting --expected-journal-rev in CLI MUST fail closed!
    fc_spec = tmp_path / "r47_fc_spec.json"
    fc_spec.write_text(
        json.dumps({
            "factor_id": "resident_panel",
            "baseline_exp_id": "exp-base",
            "candidate_exp_id": "exp-cand",
            "changed_parameters": {"resident_panel": ["false", "true"]},
        }),
        encoding="utf-8",
    )
    rc_cli_no_rev = run_exp_cli([
        "factor-contrast", "record",
        "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "r47-camp", "--spec-file", str(fc_spec),
        "--idempotency-key", "r47-cli-no-rev",
        "--json",
    ])
    assert rc_cli_no_rev == ExitCode.USAGE_ERROR
    cli_err = json.loads(capsys.readouterr().out)
    assert cli_err.get("error_code") == "MISSING_EXPECTED_JOURNAL_REV"

    # 3. Record logical association for (r47-camp, n-r47, exp-base, exp-cand, resident_panel),
    #    then attempt duplicate under a DIFFERENT idempotency_key -> LOGICAL_ASSOCIATION_ALREADY_EXISTS!
    rev = store.current_journal_rev()
    rec_node = store.record_and_bind_contrast(
        factor_id="resident_panel",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        changed_parameters={"resident_panel": ("false", "true")},
        idempotency_key="r47-key-1",
        expected_journal_rev=rev,
        node_id=node.node_id,
    )
    with pytest.raises(PreconditionError) as exc_dup_node:
        store.record_and_bind_contrast(
            factor_id="resident_panel",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-cand",
            changed_parameters={"resident_panel": ("false", "true")},
            idempotency_key="r47-key-2-different",
            expected_journal_rev=rec_node.journal_rev,
            node_id=node.node_id,
        )
    assert exc_dup_node.value.error_code == "LOGICAL_ASSOCIATION_ALREADY_EXISTS"

    # Exact-payload replay under original idempotency_key STILL succeeds!
    rep_node = store.record_and_bind_contrast(
        factor_id="resident_panel",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        changed_parameters={"resident_panel": ("false", "true")},
        idempotency_key="r47-key-1",
        expected_journal_rev=rev,
        node_id=node.node_id,
    )
    assert rep_node.idempotent_replay is True and rep_node.contrast.contrast_id == rec_node.contrast.contrast_id

    # 4. Also verify DB-level uniqueness when node_id=None (COALESCE(node_id, '') closes SQLite NULL != NULL)!
    rec_null = store.record_and_bind_contrast(
        factor_id="resident_panel",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        changed_parameters={"resident_panel": ("false", "true")},
        idempotency_key="r47-null-key-1",
        expected_journal_rev=store.current_journal_rev(),
        node_id=None,
    )
    with pytest.raises(PreconditionError) as exc_dup_null:
        store.record_and_bind_contrast(
            factor_id="resident_panel",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-cand",
            changed_parameters={"resident_panel": ("false", "true")},
            idempotency_key="r47-null-key-2",
            expected_journal_rev=rec_null.journal_rev,
            node_id=None,
        )
    assert exc_dup_null.value.error_code == "LOGICAL_ASSOCIATION_ALREADY_EXISTS"

    # 5. Confirm real SQLite UNIQUE INDEX exists and blocks direct duplicate INSERT with IntegrityError!
    conn = sqlite3.connect(db_path)
    try:
        idx_names = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'factor_contrasts'"
            ).fetchall()
        }
        assert "uq_factor_contrasts_logical" in idx_names
        existing_row = conn.execute(
            "SELECT * FROM factor_contrasts WHERE idempotency_key = ?", ("r47-null-key-1",)
        ).fetchone()
        assert existing_row is not None
        dup_vals = list(existing_row)
        dup_vals[1] = "fc-sql-dup-bypass"   # different contrast_id
        dup_vals[10] = "sql-dup-idem-key"   # different idempotency_key
        placeholders = ",".join("?" for _ in dup_vals)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(f"INSERT INTO factor_contrasts VALUES ({placeholders})", dup_vals)
    finally:
        conn.close()


def test_r24_rollback_decoy_candidate_kernel_and_missing_overlay_veto(tmp_path: Path) -> None:
    """R24 adversarial veto: decoy rollback candidate_kernel_id, candidate SHA leak, and missing overlay_sha256 fail closed."""
    ev = tmp_path / "r24_decoy_ev"
    b_trials = _write_client_trials_json(
        ev / "b.json", tag="r24d-b", run_id="r24d-base", comparison_id="cmp-r24d", arm="baseline",
        tpot_ms=12.0, throughput_tok_s=1200.0,
    )
    c_trials_reg = _write_client_trials_json(
        ev / "c_reg.json", tag="r24d-c", run_id="r24d-cand", comparison_id="cmp-r24d", arm="candidate",
        tpot_ms=12.6, throughput_tok_s=1140.0,
    )
    b_trace = _write_serving_trace_csv(
        ev / "bt.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="r24d-base", comparison_id="cmp-r24d",
    )
    c_trace_reg = _write_serving_trace_csv(
        ev / "ct.csv", rank=0, kernel_name="cand_op", span_us=125.0, kernel_union_us=80.0,
        run_id="r24d-cand", comparison_id="cmp-r24d",
    )
    c_hit = _write_rank_hit_receipt(
        ev / "ch.json", run_id="r24d-cand", rank=0, kernel_id="cand_op", loaded_sha256=_SHA_E, overlay_sha256=_SHA_B
    )

    # 1. Exact decoy reproducer: rollback receipt names decoy candidate_kernel_id, omits manifest/expected overlay,
    #    and post-rollback hit receipt omits overlay_sha256 while STILL dispatching cand_op 99 times!
    rb_decoy_dir = ev / "rb_decoy"
    rb_decoy_hit = _write_rank_hit_receipt(
        rb_decoy_dir / "rb_hits_r0.json",
        run_id="rb-decoy-1",
        rank=0,
        kernel_id="base_op",
        loaded_sha256=_SHA_A,
        hits=10,
        overlay_sha256=None,
        extra_kernels=(("cand_op", _SHA_E, 99),),
    )
    rb_decoy_trials = _write_client_trials_json(
        rb_decoy_dir / "rb_trials.json",
        tag="rb-decoy-t",
        run_id="rb-decoy-1",
        comparison_id="cmp-r24d",
        arm="rollback",
        tpot_ms=12.0,
        throughput_tok_s=1200.0,
    )
    rb_decoy_receipt = rb_decoy_dir / "rollback_receipt.json"
    rb_decoy_receipt.write_text(
        json.dumps(
            {
                "schema": SERVING_ROLLBACK_RECEIPT_SCHEMA,
                "comparison_id": "cmp-r24d",
                "rollback_run_id": "rb-decoy-1",
                "baseline_kernel_id": "base_op",
                "candidate_kernel_id": "unrelated_decoy_kernel",
                "baseline_expected_sha256": _SHA_A,
                "hit_receipt_paths": {"0": rb_decoy_hit.name},
                "rollback_trials_path": rb_decoy_trials.name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    srv_decoy = evaluate_serving_ab_rollback(
        campaign_id="r24d-camp",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials_reg,
        baseline_trace_paths={0: b_trace},
        candidate_trace_paths={0: c_trace_reg},
        candidate_hit_receipt_paths={0: c_hit},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-r24d",
        baseline_run_id="r24d-base",
        candidate_run_id="r24d-cand",
        rollback_run_id="rb-decoy-1",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=rb_decoy_receipt,
        build_purpose="release",
    )
    assert srv_decoy.promotion_allowed is False
    assert srv_decoy.verdict == "rejected_regressed_rollback_failed"
    assert srv_decoy.rollback is not None
    assert srv_decoy.rollback.rollback_verified is False
    assert srv_decoy.rollback.overlay_files_restored is False
    assert srv_decoy.rollback.candidate_dispatches_after_rollback == 99
    assert any("rollback_receipt_candidate_kernel_mismatch" in p for p in srv_decoy.rollback.problems)
    assert any("candidate_still_dispatched_after_rollback:99" in p for p in srv_decoy.rollback.problems)
    assert any("missing_restored_overlay_sha256_in_hit_receipt" in p for p in srv_decoy.rollback.problems)

    # 2. Aliased kernel still dispatching candidate SHA post-rollback MUST fail closed even if cand_op has 0 hits!
    rb_sha_dir = ev / "rb_sha_leak"
    rb_sha_hit = _write_rank_hit_receipt(
        rb_sha_dir / "rb_hits_r0.json",
        run_id="rb-sha-leak",
        rank=0,
        kernel_id="base_op",
        loaded_sha256=_SHA_A,
        hits=10,
        overlay_sha256=_SHA_A,
        extra_kernels=(("aliased_cand_entry", _SHA_E, 5),),
    )
    rb_sha_trials = _write_client_trials_json(
        rb_sha_dir / "rb_trials.json",
        tag="rb-sha-t",
        run_id="rb-sha-leak",
        comparison_id="cmp-r24d",
        arm="rollback",
        tpot_ms=12.0,
        throughput_tok_s=1200.0,
    )
    rb_sha_receipt = rb_sha_dir / "rollback_receipt.json"
    rb_sha_receipt.write_text(
        json.dumps(
            {
                "schema": SERVING_ROLLBACK_RECEIPT_SCHEMA,
                "comparison_id": "cmp-r24d",
                "rollback_run_id": "rb-sha-leak",
                "baseline_kernel_id": "base_op",
                "candidate_kernel_id": "cand_op",
                "baseline_expected_sha256": _SHA_A,
                "hit_receipt_paths": {"0": rb_sha_hit.name},
                "rollback_trials_path": rb_sha_trials.name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    rb_sha_res = evaluate_rollback_verification(
        rollback_receipt_path=rb_sha_receipt,
        baseline_expected_sha256=_SHA_A,
        baseline_metrics=_serving_metrics(tpot_p50_ms=12.0),
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        candidate_overlay_sha256=_SHA_B,
        expected_candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        expected_comparison_id="cmp-r24d",
    )
    assert rb_sha_res.rollback_verified is False
    assert rb_sha_res.candidate_dispatches_after_rollback == 5
    assert any("candidate_sha_still_dispatched_after_rollback" in p for p in rb_sha_res.problems)

    # 3. Supplied restored_overlay_manifest_path missing overlay_sha256 MUST fail closed!
    rb_bad_m_dir = ev / "rb_bad_manifest"
    rb_bad_m = _write_rollback_bundle(
        rb_bad_m_dir,
        run_id="rb-bad-m",
        comparison_id="cmp-r24d",
        baseline_kernel_id="base_op",
        candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A,
        rollback_loaded_sha256=_SHA_A,
        baseline_rehits=10,
        restored_overlay_sha256=_SHA_A,
        rollback_tpot_ms=12.0,
    )
    (rb_bad_m_dir / "restored_overlay_manifest.json").write_text(
        json.dumps({"schema": "mindie-overlay-manifest/1"}), encoding="utf-8"
    )
    rb_bad_m_res = evaluate_rollback_verification(
        rollback_receipt_path=rb_bad_m,
        baseline_expected_sha256=_SHA_A,
        baseline_metrics=_serving_metrics(tpot_p50_ms=12.0),
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        candidate_overlay_sha256=_SHA_B,
        expected_candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        expected_comparison_id="cmp-r24d",
    )
    assert rb_bad_m_res.rollback_verified is False
    assert rb_bad_m_res.overlay_files_restored is False
    assert any("restored_overlay_manifest_missing_overlay_sha256" in p for p in rb_bad_m_res.problems)


def test_r24_stepless_trace_csv_caller_steps_and_contradicting_step_rows_veto(tmp_path: Path) -> None:
    """R24 adversarial veto: step-less trace CSVs cannot trust caller steps, and contradicting step rows fail closed."""
    ev = tmp_path / "r24_stepless"
    b_trials = _write_client_trials_json(
        ev / "b.json", tag="r24s-b", run_id="r24s-base", comparison_id="cmp-r24s", arm="baseline",
        tpot_ms=12.0, throughput_tok_s=1200.0,
    )
    c_trials = _write_client_trials_json(
        ev / "c.json", tag="r24s-c", run_id="r24s-run", comparison_id="cmp-r24s", arm="candidate",
        tpot_ms=10.0, throughput_tok_s=1400.0,
    )
    c_hit = _write_rank_hit_receipt(
        ev / "ch.json", run_id="r24s-run", rank=0, kernel_id="cand_op", loaded_sha256=_SHA_E, overlay_sha256=_SHA_B
    )
    rb_ok = _write_rollback_bundle(
        ev / "rb",
        run_id="r24s-rb",
        comparison_id="cmp-r24s",
        baseline_kernel_id="base_op",
        candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A,
        rollback_loaded_sha256=_SHA_A,
        baseline_rehits=10,
        restored_overlay_sha256=_SHA_A,
        rollback_tpot_ms=12.0,
    )

    # 1. Minimal step-less trace CSVs + caller-supplied baseline_steps/candidate_steps MUST fail closed!
    b_stepless = ev / "b_stepless.csv"
    b_stepless.write_text(
        "Run ID,Name,Start Time(us),Duration(us)\nr24s-base,base_0,1000.0,50.0\nr24s-base,base_1,1070.0,50.0\n",
        encoding="utf-8",
    )
    c_stepless = ev / "c_stepless.csv"
    c_stepless.write_text(
        "Run ID,Name,Start Time(us),Duration(us)\nr24s-run,cand_0,1000.0,40.0\nr24s-run,cand_1,1055.0,40.0\n",
        encoding="utf-8",
    )
    srv_stepless = evaluate_serving_ab_rollback(
        campaign_id="r24s-camp",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials,
        baseline_trace_paths={0: b_stepless},
        candidate_trace_paths={0: c_stepless},
        candidate_hit_receipt_paths={0: c_hit},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-r24s",
        baseline_run_id="r24s-base",
        candidate_run_id="r24s-run",
        rollback_run_id="r24s-rb",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=rb_ok,
        baseline_steps=(_make_step_sig("1", rank=0),),
        candidate_steps=(_make_step_sig("1", rank=0),),
        build_purpose="release",
    )
    assert srv_stepless.promotion_allowed is False
    assert srv_stepless.verdict == "rejected_evidence_invalid"
    assert any("missing_trace_step_workload_metadata:baseline:rank0" in p for p in srv_stepless.problems)
    assert any("missing_trace_step_workload_metadata:candidate:rank0" in p for p in srv_stepless.problems)
    assert any("caller_baseline_steps_unverified_missing_trace_step_metadata" in p for p in srv_stepless.problems)

    # 2. Contradicting metadata across multiple rows sharing the same Step ID MUST raise ValueError!
    b_valid = _write_serving_trace_csv(
        ev / "b_valid.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="r24s-base", comparison_id="cmp-r24s",
    )
    c_contradict = _write_full_workload_csv(
        ev / "c_contradict.csv",
        [
            {
                "Step ID": "1",
                "Rank": 0,
                "Role": "decode",
                "Context Lengths": "1024;2048",
                "Effective Rows": 64,
                "Concurrency": 16,
                "Graph Bucket": 64,
                "Quant Recipe": "w8a8",
                "KV Layout": "paged_nz_b128",
                "KV Usage Blocks": 512,
                "MTP Accepted Tokens": 2,
                "Name": "cand_op_0",
                "Type": "CustomOp",
                "Start Time(us)": "1000.0",
                "Duration(us)": "40.0",
                "Run ID": "r24s-run",
                "Comparison ID": "cmp-r24s",
            },
            {
                "Step ID": "1",
                "Rank": 0,
                "Role": "decode",
                "Context Lengths": "1024;2048",
                "Effective Rows": 128,  # Contradicts row 1 for Step ID=1!
                "Concurrency": 16,
                "Graph Bucket": 64,
                "Quant Recipe": "w8a8",
                "KV Layout": "paged_nz_b128",
                "KV Usage Blocks": 512,
                "MTP Accepted Tokens": 2,
                "Name": "cand_op_1",
                "Type": "CustomOp",
                "Start Time(us)": "1050.0",
                "Duration(us)": "40.0",
                "Run ID": "r24s-run",
                "Comparison ID": "cmp-r24s",
            },
        ],
    )
    with pytest.raises(ValueError, match="contradicting_step_metadata"):
        evaluate_serving_ab_rollback(
            campaign_id="r24s-camp",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-cand",
            launch_command_sha256=_SHA_A,
            overlay_sha256=_SHA_B,
            weights_sha256=_SHA_C,
            state_format="bf16_paged",
            request_stream_sha256=_SHA_D,
            baseline_trials_path=b_trials,
            candidate_trials_path=c_trials,
            baseline_trace_paths={0: b_valid},
            candidate_trace_paths={0: c_contradict},
            candidate_hit_receipt_paths={0: c_hit},
            candidate_kernel_id="cand_op",
            candidate_expected_sha256=_SHA_E,
            baseline_expected_sha256=_SHA_A,
            comparison_id="cmp-r24s",
            baseline_run_id="r24s-base",
            candidate_run_id="r24s-run",
            rollback_run_id="r24s-rb",
            baseline_overlay_sha256=_SHA_A,
            expected_ranks=(0,),
            rollback_receipt_path=rb_ok,
            build_purpose="release",
        )


def test_r25_stale_serving_promotion_bypass_via_unit_op_selection_veto(tmp_path: Path) -> None:
    """R25 adversarial veto: unit_op selection of exp-B CANNOT bypass active serving_selections exp-C."""
    repo = _init_git_repo(tmp_path / "repo")
    fp_root = build_experiment_fingerprint(repo, config_key="r25u_root")
    (repo / "kernel.asc").write_text("// exp A\nint main() { return 2550; }\n", encoding="utf-8")
    fp_a = build_experiment_fingerprint(
        repo, config_key="r25u_a", loaded_native_libs=(LoadedNativeLib("/opt/liba.so", _SHA_A),)
    )
    (repo / "kernel.asc").write_text("// exp B\nint main() { return 2551; }\n", encoding="utf-8")
    fp_b = build_experiment_fingerprint(
        repo, config_key="r25u_b", loaded_native_libs=(LoadedNativeLib("/opt/libb.so", _SHA_E),)
    )
    (repo / "kernel.asc").write_text("// exp C\nint main() { return 2552; }\n", encoding="utf-8")
    fp_c = build_experiment_fingerprint(
        repo, config_key="r25u_c", loaded_native_libs=(LoadedNativeLib("/opt/libc.so", _SHA_E),)
    )

    db_path = tmp_path / "r25u.sqlite3"
    ledger = ExperimentLedger(db_path, data_home=tmp_path / "home")
    ledger.init_campaign("r25u-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "r25u-camp", exp_id="exp-root", hypothesis="root", fingerprint=fp_root,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )
    for eid, fp, base_eid, base_fp in (
        ("exp-A", fp_a, "exp-root", fp_root),
        ("exp-B", fp_b, "exp-A", fp_a),
        ("exp-C", fp_c, "exp-A", fp_a),
    ):
        tr = _paired_trials(
            base_digest=base_fp.source_digest, cand_digest=fp.source_digest,
            cand_id=eid, config_key=fp.config_key,
        )
        ledger.record_experiment(
            "r25u-camp", exp_id=eid, hypothesis=eid, fingerprint=fp,
            trials=tr, baseline_exp_id=base_eid, workload_id="wl-decode-128",
            compile_ok=True, oracle_passed=True, generalization_ok=True,
            build_purpose="release",
            evidence=(_evidence_intent_for_trials(ledger, eid, tr),),
        )

    ev = tmp_path / "r25u_ev"
    b_trials = _write_client_trials_json(
        ev / "b.json", tag="r25u-b", run_id="r25u-base", comparison_id="cmp-r25u", arm="baseline",
        tpot_ms=12.0, throughput_tok_s=1200.0,
    )
    c_trials = _write_client_trials_json(
        ev / "c.json", tag="r25u-c", run_id="r25u-run", comparison_id="cmp-r25u", arm="candidate",
        tpot_ms=10.0, throughput_tok_s=1400.0,
    )
    b_trace = _write_serving_trace_csv(
        ev / "bt.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="r25u-base", comparison_id="cmp-r25u",
    )
    c_trace = _write_serving_trace_csv(
        ev / "ct.csv", rank=0, kernel_name="cand_op", span_us=95.0, kernel_union_us=80.0,
        run_id="r25u-run", comparison_id="cmp-r25u",
    )
    c_hit = _write_rank_hit_receipt(
        ev / "ch.json", run_id="r25u-run", rank=0, kernel_id="cand_op", loaded_sha256=_SHA_E, overlay_sha256=_SHA_B
    )
    rb_ok = _write_rollback_bundle(
        ev / "rb", run_id="r25u-rb", comparison_id="cmp-r25u",
        baseline_kernel_id="base_op", candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A, rollback_loaded_sha256=_SHA_A, baseline_rehits=10,
        restored_overlay_sha256=_SHA_A, rollback_tpot_ms=12.0,
    )

    store = FactorContrastStore(ledger, "r25u-camp")
    # 1. Record verified serving acceptance for exp-C vs exp-A and promote exp-C to serving!
    acc_c = store.record_and_bind_serving_acceptance(
        baseline_exp_id="exp-A",
        candidate_exp_id="exp-C",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials,
        baseline_trace_paths={0: b_trace},
        candidate_trace_paths={0: c_trace},
        candidate_hit_receipt_paths={0: c_hit},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-r25u",
        baseline_run_id="r25u-base",
        candidate_run_id="r25u-run",
        rollback_run_id="r25u-rb",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=rb_ok,
        build_purpose="release",
        idempotency_key="r25u-c-vs-a",
        expected_journal_rev=0,
    )
    assert acc_c.acceptance.promotion_allowed is True
    sel_c = ledger.select_experiment("r25u-camp", "exp-C", promotion_scope="serving")
    assert sel_c.exp_id == "exp-C" and sel_c.promotion_scope == "serving"

    # 2. Record serving acceptance for exp-B against STALE baseline exp-A.
    acc_b = store.record_and_bind_serving_acceptance(
        baseline_exp_id="exp-A",
        candidate_exp_id="exp-B",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials,
        baseline_trace_paths={0: b_trace},
        candidate_trace_paths={0: c_trace},
        candidate_hit_receipt_paths={0: c_hit},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-r25u",
        baseline_run_id="r25u-base",
        candidate_run_id="r25u-run",
        rollback_run_id="r25u-rb",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=rb_ok,
        build_purpose="release",
        idempotency_key="r25u-b-vs-a",
        expected_journal_rev=acc_c.journal_rev,
    )
    assert acc_b.acceptance.promotion_allowed is True

    # 3. Direct serving promotion of exp-B fails (active serving is exp-C).
    with pytest.raises(ValueError, match="not current baseline 'exp-C'"):
        ledger.select_experiment("r25u-camp", "exp-B", promotion_scope="serving")

    # 4. Two-step bypass attempt: first select exp-B as unit_op (sets selections.exp_id='exp-B'),
    #    then attempt serving promotion of exp-B -> MUST STILL FAIL CLOSED against active serving 'exp-C'!
    sel_b_unit = ledger.select_experiment("r25u-camp", "exp-B", promotion_scope="unit_op")
    assert sel_b_unit.exp_id == "exp-B" and sel_b_unit.promotion_scope == "unit_op"

    with pytest.raises(ValueError, match="not current baseline 'exp-C'"):
        ledger.select_experiment("r25u-camp", "exp-B", promotion_scope="serving")
    with pytest.raises(ValueError, match="conflicts with active serving selection 'exp-C'"):
        ledger.select_experiment(
            "r25u-camp", "exp-B", promotion_scope="serving", expected_baseline_exp_id="exp-A"
        )

    # Confirm serving_selections still points cleanly to exp-C!
    conn = sqlite3.connect(db_path)
    try:
        srv_row = conn.execute(
            "SELECT exp_id, acceptance_id FROM serving_selections WHERE campaign_id = ?",
            ("r25u-camp",),
        ).fetchone()
        assert srv_row == ("exp-C", acc_c.acceptance.acceptance_id)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Round-2 Fix Regressions: R2-08, R2-09, R2-11, R2-12, R2-15, R2-16
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_r2_08_serving_hit_receipt_exact_reconciliation_and_per_rank_entry_veto(tmp_path: Path) -> None:
    """R2-08: Serving acceptance enforces exact runtime_exec_hits == attributed + unattributed & per-rank entry."""
    from mindie_agent.kernel.target_kit.overlay_stacker import HIT_RECEIPT_SCHEMA

    ev = tmp_path / "r2_08_ev"
    b_trials = _write_client_trials_json(
        ev / "b.json", tag="r208-b", run_id="r208-base", comparison_id="cmp-r208", arm="baseline",
        tpot_ms=12.0, throughput_tok_s=1200.0,
    )
    c_trials = _write_client_trials_json(
        ev / "c.json", tag="r208-c", run_id="r208-cand", comparison_id="cmp-r208", arm="candidate",
        tpot_ms=10.0, throughput_tok_s=1400.0,
    )
    b_trace0 = _write_serving_trace_csv(
        ev / "bt0.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="r208-base", comparison_id="cmp-r208",
    )
    c_trace0 = _write_serving_trace_csv(
        ev / "ct0.csv", rank=0, kernel_name="cand_op", span_us=95.0, kernel_union_us=80.0,
        run_id="r208-cand", comparison_id="cmp-r208",
    )
    rb_ok = _write_rollback_bundle(
        ev / "rb", run_id="r208-rb", comparison_id="cmp-r208",
        baseline_kernel_id="base_op", candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A, rollback_loaded_sha256=_SHA_A, baseline_rehits=10,
        restored_overlay_sha256=_SHA_A, rollback_tpot_ms=12.0,
    )

    # 1. Exact Codex repro: 10 runtime_exec_hits with ONLY 1 attributed dispatch_slice and 0 unattributed -> FAIL CLOSED!
    forged_partial_hit = ev / "forged_partial_r0.json"
    forged_partial_hit.write_text(
        json.dumps(
            {
                "schema": HIT_RECEIPT_SCHEMA,
                "run_id": "r208-cand",
                "overlay_sha256": _SHA_B,
                "worker_rank": 0,
                "worker_incarnation": "wk-r0-inc1",
                "pid": 3001,
                "kernels": {
                    "cand_op": {
                        "hits": 10,
                        "runtime_exec_hits": 10,
                        "graph_capture_hits": 0,
                        "unattributed_runtime_exec_hits": 0,
                        "loaded_artifact_sha256s": [_SHA_E],
                        "entries": ["cand_op"],
                        "dispatch_slices": [
                            {
                                "entry": "cand_op",
                                "bucket": 64,
                                "loaded_artifact_sha256": _SHA_E,
                                "hits": 1,
                                "runtime_exec_hits": 1,
                                "attributed_runtime_exec_hits": 1,
                                "unattributed_runtime_exec_hits": 0,
                                "graph_capture_hits": 0,
                            },
                        ],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    srv_partial = evaluate_serving_ab_rollback(
        campaign_id="r208-camp",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials,
        baseline_trace_paths={0: b_trace0},
        candidate_trace_paths={0: c_trace0},
        candidate_hit_receipt_paths={0: forged_partial_hit},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-r208",
        baseline_run_id="r208-base",
        candidate_run_id="r208-cand",
        rollback_run_id="r208-rb",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=rb_ok,
        build_purpose="release",
    )
    assert srv_partial.promotion_allowed is False
    assert srv_partial.verdict == "rejected_evidence_invalid"
    assert any("incomplete_dispatch_slices_reconciliation" in p for p in srv_partial.problems)
    assert any("unattributed_runtime_dispatches" in p for p in srv_partial.problems)

    # 2. Missing dispatch_slices with aggregate loaded_artifact_sha256s -> FAIL CLOSED!
    forged_noslice_hit = ev / "forged_noslice_r0.json"
    forged_noslice_hit.write_text(
        json.dumps(
            {
                "schema": HIT_RECEIPT_SCHEMA,
                "run_id": "r208-cand",
                "overlay_sha256": _SHA_B,
                "worker_rank": 0,
                "worker_incarnation": "wk-r0-inc1",
                "pid": 3002,
                "kernels": {
                    "cand_op": {
                        "hits": 8,
                        "runtime_exec_hits": 8,
                        "graph_capture_hits": 0,
                        "unattributed_runtime_exec_hits": 0,
                        "loaded_artifact_sha256s": [_SHA_E],
                        "entries": ["cand_op"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    srv_noslice = evaluate_serving_ab_rollback(
        campaign_id="r208-camp",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials,
        baseline_trace_paths={0: b_trace0},
        candidate_trace_paths={0: c_trace0},
        candidate_hit_receipt_paths={0: forged_noslice_hit},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-r208",
        baseline_run_id="r208-base",
        candidate_run_id="r208-cand",
        rollback_run_id="r208-rb",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=rb_ok,
        build_purpose="release",
    )
    assert srv_noslice.promotion_allowed is False
    assert srv_noslice.verdict == "rejected_evidence_invalid"
    assert any("missing_dispatch_slices" in p for p in srv_noslice.problems)


@pytest.mark.tier1
def test_r2_09_omitted_build_purpose_stays_unknown_and_config_only_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """R2-09: Omitting build_purpose in ledger or CLI persists 'unknown' (ineligible); config_only enforces no artifacts."""
    repo = _init_git_repo(tmp_path / "repo")
    fp_base = build_experiment_fingerprint(repo, config_key="r209_base")
    (repo / "kernel.asc").write_text("// r209 cand\nint main() { return 209; }\n", encoding="utf-8")
    fp_cand = build_experiment_fingerprint(repo, config_key="r209_cand")
    fp_cand_so = build_experiment_fingerprint(
        repo,
        config_key="r209_cand_so",
        loaded_native_libs=(LoadedNativeLib("/opt/libcand.so", _SHA_E),),
    )

    db_path = tmp_path / "r209.sqlite3"
    data_home = tmp_path / "r209_home"
    ledger = ExperimentLedger(db_path, data_home=data_home)
    ledger.init_campaign("r209-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "r209-camp", exp_id="exp-base", hypothesis="base", fingerprint=fp_base,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )

    # 1. Python API omitting build_purpose -> persists 'unknown', verdict 'inconclusive', blocked from promote & contrast!
    trials_omit = _paired_trials(
        base_digest=fp_base.source_digest, cand_digest=fp_cand.source_digest,
        cand_id="exp-omit", config_key=fp_cand.config_key,
    )
    rec_omit = ledger.record_experiment(
        "r209-camp", exp_id="exp-omit", hypothesis="omitted purpose", fingerprint=fp_cand,
        trials=trials_omit, baseline_exp_id="exp-base", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True, generalization_ok=True,
        evidence=(_evidence_intent_for_trials(ledger, "exp-omit", trials_omit),),
    )
    assert rec_omit.record.build_purpose == "unknown"
    assert rec_omit.record.gate_verdict.verdict == "inconclusive"
    assert rec_omit.record.gate_verdict.outcome == "missing_build_purpose_not_promotable"
    assert rec_omit.record.gate_verdict.distill_ready is False
    assert rec_omit.record.gate_verdict.joint_measurement_verified is False
    with pytest.raises(ValueError, match="missing or unknown build_purpose"):
        ledger.select_experiment("r209-camp", "exp-omit")

    store = FactorContrastStore(ledger, "r209-camp")
    with pytest.raises(ValueError, match="missing or unknown build_purpose"):
        store.record_and_bind_contrast(
            factor_id="resident_panel",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-omit",
            changed_parameters={"resident_panel": ("false", "true")},
            idempotency_key="r209-omit-fc",
            expected_journal_rev=0,
        )

    # 2. CLI `exp record` omitting `--build-purpose` AND omitting `build_purpose` in evidence JSON stays 'unknown'!
    trials_cli = _paired_trials(
        base_digest=fp_base.source_digest, cand_digest=fp_cand.source_digest,
        cand_id="exp-cli-omit", config_key="r209_cli_omit",
    )
    ev_json = tmp_path / "r209_cli_ev.json"
    ev_json.write_text(
        json.dumps(
            {
                "schema": "mindie-exp-record/1",
                "hypothesis": "cli omitted purpose",
                "run_status": "completed",
                "compile_ok": True,
                "oracle_passed": True,
                "generalization_ok": True,
                "baseline_exp_id": "exp-base",
                "baseline_source_digest": fp_base.source_digest,
                "workload_id": "wl-decode-128",
                "config_key": "r209_cli_omit",
                "run_ids": [t.candidate_run_id for t in trials_cli],
                "trials": [
                    {
                        "round_index": t.round_index,
                        "order": t.order,
                        "baseline_metric": t.baseline_metric,
                        "candidate_metric": t.candidate_metric,
                        "baseline_status": t.baseline_status,
                        "candidate_status": t.candidate_status,
                        "evidence_sha256": t.evidence_sha256,
                        "block_id": t.block_id,
                        "baseline_evidence_sha256": t.baseline_evidence_sha256,
                        "candidate_evidence_sha256": t.candidate_evidence_sha256,
                        "baseline_source_digest": t.baseline_source_digest,
                        "candidate_source_digest": t.candidate_source_digest,
                        "candidate_id": t.candidate_id,
                        "config_key": t.config_key,
                        "workload_id": t.workload_id,
                        "metric_name": t.metric_name,
                        "direction": t.direction,
                        "unit": t.unit,
                        "baseline_run_id": t.baseline_run_id,
                        "candidate_run_id": t.candidate_run_id,
                    }
                    for t in trials_cli
                ],
            }
        ),
        encoding="utf-8",
    )
    rc_rec = run_exp_cli([
        "record", "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "r209-camp", "--exp-id", "exp-cli-omit",
        "--repo", str(repo),
        "--evidence-file", str(ev_json), "--json",
    ])
    assert rc_rec == ExitCode.OK
    rec_out = json.loads(capsys.readouterr().out)["payload"]["record"]
    assert rec_out["build_purpose"] == "unknown"
    assert rec_out["gate_verdict"]["verdict"] == "inconclusive"
    assert rec_out["gate_verdict"]["outcome"] == "missing_build_purpose_not_promotable"

    rc_prom = run_exp_cli([
        "promote", "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "r209-camp", "--exp-id", "exp-cli-omit", "--json",
    ])
    assert rc_prom == ExitCode.USAGE_ERROR
    assert "missing or unknown build_purpose" in json.loads(capsys.readouterr().out)["message"]

    # 3. Explicit non-artifact `experiment_class="config_only"` succeeds for unit_op without artifacts,
    #    forbids attaching executable artifacts, and stays blocked from serving promotion & FactorContrast!
    trials_cfg = _paired_trials(
        base_digest=fp_base.source_digest, cand_digest=fp_cand.source_digest,
        cand_id="exp-cfg-only", config_key="r209_cfg_only",
    )
    fp_cfg = build_experiment_fingerprint(repo, config_key="r209_cfg_only")
    rec_cfg = ledger.record_experiment(
        "r209-camp", exp_id="exp-cfg-only", hypothesis="pure runtime flag tuning",
        fingerprint=fp_cfg, trials=trials_cfg, baseline_exp_id="exp-base",
        workload_id="wl-decode-128", compile_ok=True, oracle_passed=True, generalization_ok=True,
        experiment_class="config_only",
        evidence=(_evidence_intent_for_trials(ledger, "exp-cfg-only", trials_cfg),),
    )
    assert rec_cfg.record.experiment_class == "config_only"
    assert rec_cfg.record.build_purpose == "unknown"
    assert rec_cfg.record.gate_verdict.verdict == "supported"
    sel_cfg = ledger.select_experiment("r209-camp", "exp-cfg-only", promotion_scope="unit_op")
    assert sel_cfg.exp_id == "exp-cfg-only" and sel_cfg.promotion_scope == "unit_op"

    with pytest.raises(ValueError, match="missing or unknown build_purpose"):
        ledger.select_experiment("r209-camp", "exp-cfg-only", promotion_scope="serving")

    # Attaching loaded_so_sha256 to config_only MUST fail closed!
    with pytest.raises(ValueError, match="config_only"):
        ledger.record_experiment(
            "r209-camp", exp_id="exp-cfg-bad-so", hypothesis="illegal executable in config_only",
            fingerprint=fp_cand_so, trials=trials_cfg, baseline_exp_id="exp-base",
            workload_id="wl-decode-128", compile_ok=True, oracle_passed=True, generalization_ok=True,
            experiment_class="config_only",
        )

    # 4. Omitting build_purpose in serving acceptance Python API, spec JSON parser, CLI, and ExperimentRecord
    #    MUST NEVER default to 'release' — all fail closed!
    from mindie_agent.exp.api import ExperimentRecord

    rec_default = ExperimentRecord(
        campaign_id="r209-camp",
        exp_id="exp-default-dc",
        hypothesis="default purpose dataclass",
        fingerprint=fp_cand,
        direction="minimize",
        run_status="completed",
        run_ids=(),
        conditions={},
        trials=(),
        gate_verdict=rec_omit.record.gate_verdict,
    )
    assert rec_default.build_purpose == "unknown"

    ev_srv = tmp_path / "r209_srv_ev"
    b_tr = _write_client_trials_json(
        ev_srv / "b.json", tag="r209-b", run_id="r209-base", comparison_id="cmp-r209", arm="baseline"
    )
    c_tr = _write_client_trials_json(
        ev_srv / "c.json", tag="r209-c", run_id="r209-cand", comparison_id="cmp-r209", arm="candidate",
        tpot_ms=10.0, throughput_tok_s=1400.0,
    )
    b_csv = _write_serving_trace_csv(
        ev_srv / "bt.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="r209-base", comparison_id="cmp-r209",
    )
    c_csv = _write_serving_trace_csv(
        ev_srv / "ct.csv", rank=0, kernel_name="cand_op", span_us=95.0, kernel_union_us=80.0,
        run_id="r209-cand", comparison_id="cmp-r209",
    )
    c_ht = _write_rank_hit_receipt(
        ev_srv / "ch.json", run_id="r209-cand", rank=0, kernel_id="cand_op", loaded_sha256=_SHA_E, overlay_sha256=_SHA_B
    )
    with pytest.raises(ValueError, match="missing_or_unknown_build_purpose"):
        evaluate_serving_ab_rollback(
            campaign_id="r209-camp",
            baseline_exp_id="exp-base",
            candidate_exp_id="exp-omit",
            launch_command_sha256=_SHA_A,
            overlay_sha256=_SHA_B,
            weights_sha256=_SHA_C,
            state_format="bf16_paged",
            request_stream_sha256=_SHA_D,
            baseline_trials_path=b_tr,
            candidate_trials_path=c_tr,
            baseline_trace_paths={0: b_csv},
            candidate_trace_paths={0: c_csv},
            candidate_hit_receipt_paths={0: c_ht},
            candidate_kernel_id="cand_op",
            candidate_expected_sha256=_SHA_E,
            baseline_expected_sha256=_SHA_A,
            comparison_id="cmp-r209",
            baseline_run_id="r209-base",
            candidate_run_id="r209-cand",
            baseline_overlay_sha256=_SHA_A,
            expected_ranks=(0,),
        )
    srv_spec_no_purpose = {
        "comparison_id": "cmp-r209",
        "baseline_exp_id": "exp-base",
        "candidate_exp_id": "exp-omit",
        "baseline_run_id": "r209-base",
        "candidate_run_id": "r209-cand",
        "baseline_overlay_sha256": _SHA_A,
        "expected_ranks": [0],
        "launch_command_sha256": _SHA_A,
        "overlay_sha256": _SHA_B,
        "weights_sha256": _SHA_C,
        "state_format": "bf16_paged",
        "request_stream_sha256": _SHA_D,
        "candidate_kernel_id": "cand_op",
        "candidate_expected_sha256": _SHA_E,
        "baseline_expected_sha256": _SHA_A,
        "baseline_trials_path": str(b_tr),
        "candidate_trials_path": str(c_tr),
        "baseline_trace_paths": {"0": str(b_csv)},
        "candidate_trace_paths": {"0": str(c_csv)},
        "candidate_hit_receipt_paths": {"0": str(c_ht)},
    }
    parsed_no_purpose = parse_serving_acceptance_spec_payload(srv_spec_no_purpose)
    assert parsed_no_purpose["build_purpose"] is None
    srv_spec_file = tmp_path / "r209_no_purpose_srv_spec.json"
    srv_spec_file.write_text(json.dumps(srv_spec_no_purpose), encoding="utf-8")
    rc_srv_omit = run_exp_cli([
        "factor-contrast", "serving-accept",
        "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "r209-camp", "--spec-file", str(srv_spec_file),
        "--idempotency-key", "r209-srv-omit", "--expected-journal-rev", "0",
        "--json",
    ])
    assert rc_srv_omit == ExitCode.USAGE_ERROR
    assert "missing_or_unknown_build_purpose" in json.loads(capsys.readouterr().out)["message"]


@pytest.mark.tier1
def test_r2_11_serving_comparison_manifest_and_cross_run_composition_veto(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """R2-11: Frozen ServingComparisonManifest catches cross-run composition, window override, AB/BA drift & unbound SHAs."""
    repo = _init_git_repo(tmp_path / "repo")
    fp_base = build_experiment_fingerprint(
        repo, config_key="r211_base", loaded_native_libs=(LoadedNativeLib("/opt/libbase.so", _SHA_A),)
    )
    (repo / "kernel.asc").write_text("// r211 cand\nint main() { return 211; }\n", encoding="utf-8")
    fp_cand = build_experiment_fingerprint(
        repo, config_key="r211_cand", loaded_native_libs=(LoadedNativeLib("/opt/libcand.so", _SHA_E),)
    )
    fp_cand_no_art = build_experiment_fingerprint(repo, config_key="r211_no_art")

    db_path = tmp_path / "r211.sqlite3"
    data_home = tmp_path / "r211_home"
    ledger = ExperimentLedger(db_path, data_home=data_home)
    ledger.init_campaign("r211-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "r211-camp", exp_id="exp-base", hypothesis="base", fingerprint=fp_base,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )
    trials = _paired_trials(
        base_digest=fp_base.source_digest, cand_digest=fp_cand.source_digest,
        cand_id="exp-cand", config_key=fp_cand.config_key,
    )
    ledger.record_experiment(
        "r211-camp", exp_id="exp-cand", hypothesis="cand", fingerprint=fp_cand,
        trials=trials, baseline_exp_id="exp-base", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True, generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-cand", trials),),
    )
    trials_no_art = _paired_trials(
        base_digest=fp_base.source_digest, cand_digest=fp_cand_no_art.source_digest,
        cand_id="exp-no-art", config_key=fp_cand_no_art.config_key,
    )
    ledger.record_experiment(
        "r211-camp", exp_id="exp-no-art", hypothesis="cand without persisted artifact", fingerprint=fp_cand_no_art,
        trials=trials_no_art, baseline_exp_id="exp-base", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True, generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-no-art", trials_no_art),),
    )

    ev = tmp_path / "r211_ev"
    manifest = ServingComparisonManifest(
        comparison_id="cmp-r211-main",
        campaign_id="r211-camp",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        baseline_run_id="run-A-base",
        candidate_run_id="run-A-cand",
        rollback_run_id="run-A-rb",
        launch_command_sha256=_SHA_A,
        baseline_overlay_sha256=_SHA_A,
        candidate_overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        expected_ranks=(0,),
        candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A,
        candidate_expected_sha256=_SHA_E,
    )

    b_trials = _write_client_trials_json(
        ev / "b_ok.json", tag="b", run_id="run-A-base", comparison_id="cmp-r211-main", arm="baseline",
        tpot_ms=12.0, throughput_tok_s=1200.0,
    )
    c_trials = _write_client_trials_json(
        ev / "c_ok.json", tag="c", run_id="run-A-cand", comparison_id="cmp-r211-main", arm="candidate",
        tpot_ms=10.0, throughput_tok_s=1400.0,
    )
    b_trace = _write_serving_trace_csv(
        ev / "bt_ok.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="run-A-base", comparison_id="cmp-r211-main",
    )
    c_trace = _write_serving_trace_csv(
        ev / "ct_ok.csv", rank=0, kernel_name="cand_op", span_us=95.0, kernel_union_us=80.0,
        run_id="run-A-cand", comparison_id="cmp-r211-main",
    )
    c_hit = _write_rank_hit_receipt(
        ev / "ch_ok.json", run_id="run-A-cand", rank=0, kernel_id="cand_op",
        loaded_sha256=_SHA_E, overlay_sha256=_SHA_B,
    )
    rb_ok = _write_rollback_bundle(
        ev / "rb_ok", run_id="run-A-rb", comparison_id="cmp-r211-main",
        baseline_kernel_id="base_op", candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A, rollback_loaded_sha256=_SHA_A, baseline_rehits=10,
        restored_overlay_sha256=_SHA_A, rollback_tpot_ms=12.0,
    )

    base_kwargs = dict(
        campaign_id="r211-camp",
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials,
        baseline_trace_paths={0: b_trace},
        candidate_trace_paths={0: c_trace},
        candidate_hit_receipt_paths={0: c_hit},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_manifest=manifest,
        rollback_receipt_path=rb_ok,
        build_purpose="release",
    )

    # 1. Cross-run trace composition (run A trials + run B trace) -> fails closed!
    c_trace_run_b = _write_serving_trace_csv(
        ev / "ct_run_b.csv", rank=0, kernel_name="cand_op", span_us=95.0, kernel_union_us=80.0,
        run_id="run-B-cand-other", comparison_id="cmp-r211-main",
    )
    with pytest.raises(ValueError, match="trace_run_id_mismatch"):
        evaluate_serving_ab_rollback(**(base_kwargs | {"candidate_trace_paths": {0: c_trace_run_b}}))

    # 2. Cross-run hit receipt composition (run A trials/trace + run C hit receipt) -> fails closed!
    c_hit_run_c = _write_rank_hit_receipt(
        ev / "ch_run_c.json", run_id="run-C-cand-other", rank=0, kernel_id="cand_op",
        loaded_sha256=_SHA_E, overlay_sha256=_SHA_B,
    )
    srv_run_c = evaluate_serving_ab_rollback(**(base_kwargs | {"candidate_hit_receipt_paths": {0: c_hit_run_c}}))
    assert srv_run_c.promotion_allowed is False
    assert srv_run_c.verdict == "rejected_evidence_invalid"
    assert any("run_id_mismatch" in p for p in srv_run_c.problems)

    # 3. Unrelated previously successful rollback bundle (wrong comparison_id) -> fails closed!
    rb_unrelated = _write_rollback_bundle(
        ev / "rb_unrelated", run_id="run-A-rb", comparison_id="cmp-unrelated-old",
        request_prefix="cmp-r211-main",
        baseline_kernel_id="base_op", candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A, rollback_loaded_sha256=_SHA_A, baseline_rehits=10,
        restored_overlay_sha256=_SHA_A, rollback_tpot_ms=12.0,
    )
    srv_unrel_rb = evaluate_serving_ab_rollback(**(base_kwargs | {"rollback_receipt_path": rb_unrelated}))
    assert srv_unrel_rb.promotion_allowed is False
    assert srv_unrel_rb.rollback is not None and srv_unrel_rb.rollback.rollback_verified is False
    assert any("rollback_receipt_comparison_id_mismatch" in p for p in srv_unrel_rb.rollback.problems)

    # 4. Caller `window_duration_s` override trying to inflate throughput -> fails closed!
    c_inflated = ev / "c_inflated.json"
    c_doc = json.loads(c_trials.read_text(encoding="utf-8"))
    c_doc["window_duration_s"] = 0.001
    c_inflated.write_text(json.dumps(c_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="caller_window_duration_s_override_rejected"):
        evaluate_serving_ab_rollback(**(base_kwargs | {"candidate_trials_path": c_inflated}))

    # 4b. Omitting `request_stream_sha256` from client trials or rollback trials MUST fail closed (never skip check)!
    b_no_stream = ev / "b_no_stream.json"
    b_ns_doc = json.loads(b_trials.read_text(encoding="utf-8"))
    b_ns_doc.pop("request_stream_sha256", None)
    b_no_stream.write_text(json.dumps(b_ns_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="client_trials_missing_request_stream_sha256"):
        evaluate_serving_ab_rollback(**(base_kwargs | {"baseline_trials_path": b_no_stream}))

    c_no_stream = ev / "c_no_stream.json"
    c_ns_doc = json.loads(c_trials.read_text(encoding="utf-8"))
    c_ns_doc.pop("request_stream_sha256", None)
    c_no_stream.write_text(json.dumps(c_ns_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="client_trials_missing_request_stream_sha256"):
        evaluate_serving_ab_rollback(**(base_kwargs | {"candidate_trials_path": c_no_stream}))

    rb_no_stream_dir = ev / "rb_no_stream"
    rb_no_stream = _write_rollback_bundle(
        rb_no_stream_dir, run_id="run-A-rb", comparison_id="cmp-r211-main",
        baseline_kernel_id="base_op", candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A, rollback_loaded_sha256=_SHA_A, baseline_rehits=10,
        restored_overlay_sha256=_SHA_A, rollback_tpot_ms=12.0,
    )
    rb_ns_trials = rb_no_stream_dir / "rb_trials.json"
    rb_ns_doc = json.loads(rb_ns_trials.read_text(encoding="utf-8"))
    rb_ns_doc.pop("request_stream_sha256", None)
    rb_ns_trials.write_text(json.dumps(rb_ns_doc), encoding="utf-8")
    srv_rb_ns = evaluate_serving_ab_rollback(**(base_kwargs | {"rollback_receipt_path": rb_no_stream}))
    assert srv_rb_ns.promotion_allowed is False
    assert srv_rb_ns.rollback is not None and srv_rb_ns.rollback.rollback_verified is False
    assert any("client_trials_missing_request_stream_sha256" in p for p in srv_rb_ns.rollback.problems)

    # 5. Mismatched client request_id sets -> fails closed!
    c_diff_reqs = _write_client_trials_json(
        ev / "c_diff_reqs.json", tag="c-diff", run_id="run-A-cand", comparison_id="cmp-r211-main",
        arm="candidate", request_prefix="completely-different-req", tpot_ms=10.0, throughput_tok_s=1400.0,
    )
    srv_diff_reqs = evaluate_serving_ab_rollback(**(base_kwargs | {"candidate_trials_path": c_diff_reqs}))
    assert srv_diff_reqs.promotion_allowed is False
    assert any("client_trial_request_id_set_mismatch" in p for p in srv_diff_reqs.problems)

    # 6. Violated temporal AB/BA ordering (AB round where candidate ran BEFORE baseline finished) -> fails closed!
    c_bad_order = ev / "c_bad_order.json"
    c_ord_doc = json.loads(c_trials.read_text(encoding="utf-8"))
    # Trial 0 has pair_order="AB", where baseline is [1000.0, 1000.1]; put candidate at [999.0, 999.0857]
    dur0 = c_ord_doc["trials"][0]["duration_s"]
    c_ord_doc["trials"][0]["start_ts_s"] = 999.0
    c_ord_doc["trials"][0]["end_ts_s"] = 999.0 + dur0
    c_bad_order.write_text(json.dumps(c_ord_doc), encoding="utf-8")
    srv_bad_ord = evaluate_serving_ab_rollback(**(base_kwargs | {"candidate_trials_path": c_bad_order}))
    assert srv_bad_ord.promotion_allowed is False
    assert any("client_trial_ab_temporal_order_violated" in p for p in srv_bad_ord.problems)

    # 7. Omitting expected_ranks (trying to infer from evaluated evidence) -> raises ValueError!
    with pytest.raises(ValueError, match="explicit_expected_ranks_required"):
        evaluate_serving_ab_rollback(
            **{
                k: v for k, v in base_kwargs.items() if k != "comparison_manifest"
            },
            comparison_id="cmp-r211-main",
            baseline_run_id="run-A-base",
            candidate_run_id="run-A-cand",
            baseline_overlay_sha256=_SHA_A,
            expected_ranks=None,
        )

    # 8. Rollback restored overlay matching an unrelated 3rd SHA (_SHA_C != _SHA_B, != frozen baseline _SHA_A) -> FAIL!
    rb_third_overlay = _write_rollback_bundle(
        ev / "rb_third_ov", run_id="run-A-rb", comparison_id="cmp-r211-main",
        baseline_kernel_id="base_op", candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A, rollback_loaded_sha256=_SHA_A, baseline_rehits=10,
        restored_overlay_sha256=_SHA_C, rollback_tpot_ms=12.0,
    )
    srv_third_ov = evaluate_serving_ab_rollback(**(base_kwargs | {"rollback_receipt_path": rb_third_overlay}))
    assert srv_third_ov.promotion_allowed is False
    assert srv_third_ov.rollback is not None and srv_third_ov.rollback.rollback_verified is False
    assert srv_third_ov.rollback.overlay_files_restored is False
    assert any("restored_overlay_manifest_sha_mismatch_with_frozen_baseline" in p for p in srv_third_ov.rollback.problems)

    # 9. Unbound candidate/baseline expected SHA against persisted ledger build records -> fails closed!
    store = FactorContrastStore(ledger, "r211-camp")
    wrong_sha = "9" * 64
    c_hit_wrong_sha = _write_rank_hit_receipt(
        ev / "ch_wrong_sha.json", run_id="run-A-cand", rank=0, kernel_id="cand_op",
        loaded_sha256=wrong_sha, overlay_sha256=_SHA_B,
    )
    manifest_wrong_cand_sha = replace(manifest, candidate_expected_sha256=wrong_sha)
    with pytest.raises(ValueError, match="candidate_expected_sha256_not_bound_to_ledger_build_record"):
        store.record_and_bind_serving_acceptance(
            **{
                k: v for k, v in base_kwargs.items()
                if k not in ("campaign_id", "comparison_manifest", "candidate_expected_sha256", "candidate_hit_receipt_paths")
            },
            comparison_manifest=manifest_wrong_cand_sha,
            candidate_expected_sha256=wrong_sha,
            candidate_hit_receipt_paths={0: c_hit_wrong_sha},
            idempotency_key="r211-wrong-cand-sha",
            expected_journal_rev=0,
        )

    manifest_no_art = replace(manifest, candidate_exp_id="exp-no-art")
    with pytest.raises(ValueError, match="candidate_build_record_missing_artifact_sha256"):
        store.record_and_bind_serving_acceptance(
            **{
                k: v for k, v in base_kwargs.items()
                if k not in ("campaign_id", "comparison_manifest", "candidate_exp_id")
            },
            candidate_exp_id="exp-no-art",
            comparison_manifest=manifest_no_art,
            idempotency_key="r211-no-art-sha",
            expected_journal_rev=0,
        )

    # 10. End-to-end happy path via CLI `mindie exp factor-contrast serving-accept` -> ExitCode.OK & promotion_allowed=True!
    cli_spec = tmp_path / "r211_happy_spec.json"
    cli_spec.write_text(
        json.dumps(
            {
                "comparison_manifest": manifest.to_dict(),
                "baseline_exp_id": "exp-base",
                "candidate_exp_id": "exp-cand",
                "launch_command_sha256": _SHA_A,
                "overlay_sha256": _SHA_B,
                "weights_sha256": _SHA_C,
                "state_format": "bf16_paged",
                "request_stream_sha256": _SHA_D,
                "candidate_kernel_id": "cand_op",
                "candidate_expected_sha256": _SHA_E,
                "baseline_expected_sha256": _SHA_A,
                "baseline_trials_path": str(b_trials),
                "candidate_trials_path": str(c_trials),
                "baseline_trace_paths": {"0": str(b_trace)},
                "candidate_trace_paths": {"0": str(c_trace)},
                "candidate_hit_receipt_paths": {"0": str(c_hit)},
                "rollback_receipt_path": str(rb_ok),
                "build_purpose": "release",
            }
        ),
        encoding="utf-8",
    )
    rc_happy = run_exp_cli([
        "factor-contrast", "serving-accept",
        "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "r211-camp", "--spec-file", str(cli_spec),
        "--idempotency-key", "r211-cli-happy", "--expected-journal-rev", "0",
        "--json",
    ])
    assert rc_happy == ExitCode.OK
    happy_payload = json.loads(capsys.readouterr().out)["payload"]
    assert happy_payload["acceptance"]["promotion_allowed"] is True
    assert happy_payload["acceptance"]["verdict"] == "accepted_for_serving"
    assert happy_payload["acceptance"]["comparison_id"] == "cmp-r211-main"
    assert happy_payload["acceptance"]["comparison_manifest_digest"] == manifest.manifest_digest()


@pytest.mark.tier1
def test_r2_12_authoritative_latest_serving_verdict_and_same_exp_freshness_veto(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """R2-12: Newer rev-5 rejection CANNOT be bypassed by expected_evidence_rev=4; freshness applies when active == requested."""
    repo = _init_git_repo(tmp_path / "repo")
    fp_root = build_experiment_fingerprint(repo, config_key="r212_root")
    (repo / "kernel.asc").write_text("// exp A\nint main() { return 2120; }\n", encoding="utf-8")
    fp_a = build_experiment_fingerprint(
        repo, config_key="r212_a", loaded_native_libs=(LoadedNativeLib("/opt/liba.so", _SHA_A),)
    )
    (repo / "kernel.asc").write_text("// exp B\nint main() { return 2121; }\n", encoding="utf-8")
    fp_b = build_experiment_fingerprint(
        repo, config_key="r212_b", loaded_native_libs=(LoadedNativeLib("/opt/libb.so", _SHA_E),)
    )

    db_path = tmp_path / "r212.sqlite3"
    data_home = tmp_path / "r212_home"
    ledger = ExperimentLedger(db_path, data_home=data_home)
    ledger.init_campaign("r212-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "r212-camp", exp_id="exp-root", hypothesis="root", fingerprint=fp_root,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )
    for eid, fp, base_eid, base_fp in (
        ("exp-A", fp_a, "exp-root", fp_root),
        ("exp-B", fp_b, "exp-A", fp_a),
    ):
        tr = _paired_trials(
            base_digest=base_fp.source_digest, cand_digest=fp.source_digest,
            cand_id=eid, config_key=fp.config_key,
        )
        ledger.record_experiment(
            "r212-camp", exp_id=eid, hypothesis=eid, fingerprint=fp,
            trials=tr, baseline_exp_id=base_eid, workload_id="wl-decode-128",
            compile_ok=True, oracle_passed=True, generalization_ok=True,
            build_purpose="release",
            evidence=(_evidence_intent_for_trials(ledger, eid, tr),),
        )

    ledger.select_experiment("r212-camp", "exp-A", promotion_scope="unit_op")
    journal = SearchJournal(ledger, "r212-camp")
    # Bump journal to rev 3 so our first serving acceptance binds at evidence_rev=4 and rejection at evidence_rev=5!
    for i in range(3):
        journal.add_node(
            node_id=f"n-pad-{i}", island="panel_residency", layer="kernel",
            hypothesis=f"pad rev {i}", status="active",
        )
    store = FactorContrastStore(ledger, "r212-camp")
    assert store.current_journal_rev() == 3

    ev = tmp_path / "r212_ev"

    def _record_srv(
        *,
        tag: str,
        comp_id: str,
        cand_tpot: float,
        cand_tp: float,
        cand_span: float,
        launch_sha: str,
        expected_rev: int,
    ):
        bt = _write_client_trials_json(
            ev / f"{tag}_b.json", tag=f"{tag}-b", run_id=f"{tag}-base", comparison_id=comp_id, arm="baseline",
            tpot_ms=12.0, throughput_tok_s=1200.0,
        )
        ct = _write_client_trials_json(
            ev / f"{tag}_c.json", tag=f"{tag}-c", run_id=f"{tag}-cand", comparison_id=comp_id, arm="candidate",
            tpot_ms=cand_tpot, throughput_tok_s=cand_tp,
        )
        btr = _write_serving_trace_csv(
            ev / f"{tag}_bt.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
            run_id=f"{tag}-base", comparison_id=comp_id,
        )
        ctr = _write_serving_trace_csv(
            ev / f"{tag}_ct.csv", rank=0, kernel_name="cand_op", span_us=cand_span, kernel_union_us=80.0,
            run_id=f"{tag}-cand", comparison_id=comp_id,
        )
        ch = _write_rank_hit_receipt(
            ev / f"{tag}_ch.json", run_id=f"{tag}-cand", rank=0, kernel_id="cand_op",
            loaded_sha256=_SHA_E, overlay_sha256=_SHA_B,
        )
        rb = _write_rollback_bundle(
            ev / f"{tag}_rb", run_id=f"{tag}-rb", comparison_id=comp_id,
            baseline_kernel_id="base_op", candidate_kernel_id="cand_op",
            baseline_expected_sha256=_SHA_A, rollback_loaded_sha256=_SHA_A, baseline_rehits=10,
            restored_overlay_sha256=_SHA_A, rollback_tpot_ms=12.0,
        )
        return store.record_and_bind_serving_acceptance(
            baseline_exp_id="exp-A",
            candidate_exp_id="exp-B",
            launch_command_sha256=launch_sha,
            overlay_sha256=_SHA_B,
            weights_sha256=_SHA_C,
            state_format="bf16_paged",
            request_stream_sha256=_SHA_D,
            baseline_trials_path=bt,
            candidate_trials_path=ct,
            baseline_trace_paths={0: btr},
            candidate_trace_paths={0: ctr},
            candidate_hit_receipt_paths={0: ch},
            candidate_kernel_id="cand_op",
            candidate_expected_sha256=_SHA_E,
            baseline_expected_sha256=_SHA_A,
            comparison_id=comp_id,
            baseline_run_id=f"{tag}-base",
            candidate_run_id=f"{tag}-cand",
            rollback_run_id=f"{tag}-rb",
            baseline_overlay_sha256=_SHA_A,
            expected_ranks=(0,),
            rollback_receipt_path=rb,
            build_purpose="release",
            idempotency_key=f"r212-{tag}",
            expected_journal_rev=expected_rev,
        )

    # Rev 4: accepts exp-B vs exp-A under launch=_SHA_A
    acc_rev4 = _record_srv(
        tag="rev4", comp_id="cmp-r212-rev4", cand_tpot=10.0, cand_tp=1400.0, cand_span=95.0,
        launch_sha=_SHA_A, expected_rev=3,
    )
    assert acc_rev4.acceptance.evidence_rev == 4
    assert acc_rev4.acceptance.promotion_allowed is True

    # Rev 5: REJECTS exp-B vs exp-A under the SAME comparison deployment identity (launch=_SHA_A)!
    acc_rev5 = _record_srv(
        tag="rev5", comp_id="cmp-r212-rev5", cand_tpot=13.5, cand_tp=1050.0, cand_span=130.0,
        launch_sha=_SHA_A, expected_rev=4,
    )
    assert acc_rev5.acceptance.evidence_rev == 5
    assert acc_rev5.acceptance.promotion_allowed is False
    assert acc_rev5.acceptance.workload_digest == acc_rev4.acceptance.workload_digest

    # Passing expected_evidence_rev=4 MUST FAIL CLOSED (cannot skip rev 5 rejection to promote historical rev 4)!
    with pytest.raises(ValueError, match="superseded by newer authoritative serving acceptance evidence_rev=5"):
        ledger.select_experiment(
            "r212-camp",
            "exp-B",
            promotion_scope="serving",
            expected_launch_command_sha256=_SHA_A,
            expected_workload_digest=acc_rev4.acceptance.workload_digest,
            expected_overlay_sha256=_SHA_B,
            expected_evidence_rev=4,
        )

    # CLI promote --evidence-rev 4 MUST ALSO FAIL CLOSED!
    rc_cli_rev4 = run_exp_cli([
        "promote", "--ledger", str(db_path), "--data-home", str(data_home),
        "--campaign", "r212-camp", "--exp-id", "exp-B",
        "--promotion-scope", "serving", "--require-serving-acceptance",
        "--launch-cmd-sha256", _SHA_A,
        "--workload-digest", acc_rev4.acceptance.workload_digest,
        "--overlay-sha256", _SHA_B,
        "--evidence-rev", "4",
        "--json",
    ])
    assert rc_cli_rev4 == ExitCode.USAGE_ERROR
    assert "superseded by newer authoritative" in json.loads(capsys.readouterr().out)["message"]

    # Omitting expected_evidence_rev ALSO fails closed on rev 5 rejection!
    with pytest.raises(ValueError, match="promotion_allowed=False"):
        ledger.select_experiment("r212-camp", "exp-B", promotion_scope="serving")

    # Rev 6: New accepted serving evaluation under launch_v2 -> promote exp-B to active serving at rev 6!
    launch_v2 = "7" * 64
    acc_rev6 = _record_srv(
        tag="rev6", comp_id="cmp-r212-rev6", cand_tpot=9.8, cand_tp=1450.0, cand_span=92.0,
        launch_sha=launch_v2, expected_rev=5,
    )
    assert acc_rev6.acceptance.evidence_rev == 6 and acc_rev6.acceptance.promotion_allowed is True
    sel_rev6 = ledger.select_experiment(
        "r212-camp",
        "exp-B",
        promotion_scope="serving",
        expected_launch_command_sha256=launch_v2,
        expected_workload_digest=acc_rev6.acceptance.workload_digest,
        expected_overlay_sha256=_SHA_B,
        expected_evidence_rev=6,
    )
    assert sel_rev6.exp_id == "exp-B" and sel_rev6.promotion_scope == "serving"

    # Freshness enforcement when active_serving_exp == requested_exp:
    # Even if an earlier rev-3 acceptance exists under an older launch_v0, re-selecting exp-B at stale rev MUST FAIL!
    launch_v0 = "8" * 64
    acc_rev7_old = _record_srv(
        tag="rev7", comp_id="cmp-r212-rev7", cand_tpot=9.9, cand_tp=1420.0, cand_span=94.0,
        launch_sha=launch_v0, expected_rev=6,
    )
    assert acc_rev7_old.acceptance.evidence_rev == 7
    # Advance active serving to rev 7, then try re-selecting exp-B using older rev 6 (launch_v2) -> MUST FAIL CLOSED!
    ledger.select_experiment(
        "r212-camp",
        "exp-B",
        promotion_scope="serving",
        expected_launch_command_sha256=launch_v0,
        expected_workload_digest=acc_rev7_old.acceptance.workload_digest,
        expected_overlay_sha256=_SHA_B,
        expected_evidence_rev=7,
    )
    with pytest.raises(ValueError, match="stale_evidence_rev\\(6<7\\)"):
        ledger.select_experiment(
            "r212-camp",
            "exp-B",
            promotion_scope="serving",
            expected_launch_command_sha256=launch_v2,
            expected_workload_digest=acc_rev6.acceptance.workload_digest,
            expected_overlay_sha256=_SHA_B,
            expected_evidence_rev=6,
        )


@pytest.mark.tier1
def test_r2_15_serving_idempotency_transitive_rollback_inventory_conflict_veto(tmp_path: Path) -> None:
    """R2-15: Mutating nested rollback trials, rollback hit receipts, or restored overlay manifest raises conflict."""
    repo = _init_git_repo(tmp_path / "repo")
    fp_base = build_experiment_fingerprint(
        repo, config_key="r215_base", loaded_native_libs=(LoadedNativeLib("/opt/libbase.so", _SHA_A),)
    )
    (repo / "kernel.asc").write_text("// r215 cand\nint main() { return 215; }\n", encoding="utf-8")
    fp_cand = build_experiment_fingerprint(
        repo, config_key="r215_cand", loaded_native_libs=(LoadedNativeLib("/opt/libcand.so", _SHA_E),)
    )

    ledger = ExperimentLedger(tmp_path / "r215.sqlite3", data_home=tmp_path / "home")
    ledger.init_campaign("r215-camp", metric_name="latency_us", unit="us", direction="minimize")
    ledger.record_experiment(
        "r215-camp", exp_id="exp-base", hypothesis="base", fingerprint=fp_base,
        compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
        build_purpose="release",
    )
    trials = _paired_trials(
        base_digest=fp_base.source_digest, cand_digest=fp_cand.source_digest,
        cand_id="exp-cand", config_key=fp_cand.config_key,
    )
    ledger.record_experiment(
        "r215-camp", exp_id="exp-cand", hypothesis="cand", fingerprint=fp_cand,
        trials=trials, baseline_exp_id="exp-base", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True, generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-cand", trials),),
    )

    ev = tmp_path / "r215_ev"
    b_trials = _write_client_trials_json(
        ev / "b.json", tag="r215-b", run_id="r215-base", comparison_id="cmp-r215", arm="baseline",
        tpot_ms=12.0, throughput_tok_s=1200.0,
    )
    c_trials = _write_client_trials_json(
        ev / "c.json", tag="r215-c", run_id="r215-cand", comparison_id="cmp-r215", arm="candidate",
        tpot_ms=10.0, throughput_tok_s=1400.0,
    )
    b_trace = _write_serving_trace_csv(
        ev / "bt.csv", rank=0, kernel_name="base_op", span_us=120.0, kernel_union_us=100.0,
        run_id="r215-base", comparison_id="cmp-r215",
    )
    c_trace = _write_serving_trace_csv(
        ev / "ct.csv", rank=0, kernel_name="cand_op", span_us=95.0, kernel_union_us=80.0,
        run_id="r215-cand", comparison_id="cmp-r215",
    )
    c_hit = _write_rank_hit_receipt(
        ev / "ch.json", run_id="r215-cand", rank=0, kernel_id="cand_op", loaded_sha256=_SHA_E, overlay_sha256=_SHA_B
    )
    rb_dir = ev / "rb"
    rb_receipt = _write_rollback_bundle(
        rb_dir, run_id="r215-rb", comparison_id="cmp-r215",
        baseline_kernel_id="base_op", candidate_kernel_id="cand_op",
        baseline_expected_sha256=_SHA_A, rollback_loaded_sha256=_SHA_A, baseline_rehits=10,
        restored_overlay_sha256=_SHA_A, rollback_tpot_ms=12.0, rollback_quality=0.995,
    )
    # Confirm outer rollback_receipt.json does NOT pin rollback_trials_sha256 (exact Codex R2-15 reproducer!)
    assert "rollback_trials_sha256" not in json.loads(rb_receipt.read_text(encoding="utf-8"))

    store = FactorContrastStore(ledger, "r215-camp")
    call_kwargs = dict(
        baseline_exp_id="exp-base",
        candidate_exp_id="exp-cand",
        launch_command_sha256=_SHA_A,
        overlay_sha256=_SHA_B,
        weights_sha256=_SHA_C,
        state_format="bf16_paged",
        request_stream_sha256=_SHA_D,
        baseline_trials_path=b_trials,
        candidate_trials_path=c_trials,
        baseline_trace_paths={0: b_trace},
        candidate_trace_paths={0: c_trace},
        candidate_hit_receipt_paths={0: c_hit},
        candidate_kernel_id="cand_op",
        candidate_expected_sha256=_SHA_E,
        baseline_expected_sha256=_SHA_A,
        comparison_id="cmp-r215",
        baseline_run_id="r215-base",
        candidate_run_id="r215-cand",
        rollback_run_id="r215-rb",
        baseline_overlay_sha256=_SHA_A,
        expected_ranks=(0,),
        rollback_receipt_path=rb_receipt,
        build_purpose="release",
        idempotency_key="r215-idem",
        expected_journal_rev=0,
    )
    first = store.record_and_bind_serving_acceptance(**call_kwargs)
    assert first.acceptance.promotion_allowed is True
    assert first.idempotent_replay is False

    # Unchanged retry replays cleanly.
    replay = store.record_and_bind_serving_acceptance(**call_kwargs)
    assert replay.idempotent_replay is True

    # 1. Exact Codex repro: mutate nested rollback trial task_quality_score while preserving TPOT median -> CONFLICT!
    rb_trials_path = rb_dir / "rb_trials.json"
    orig_rb_trials = rb_trials_path.read_text(encoding="utf-8")
    mutated_trials_doc = json.loads(orig_rb_trials)
    for item in mutated_trials_doc["trials"]:
        if item["status"] == "ok":
            item["task_quality_score"] = 0.850  # Degraded quality while tpot_ms stays 12.0!
    rb_trials_path.write_text(json.dumps(mutated_trials_doc, indent=2), encoding="utf-8")
    with pytest.raises(PreconditionError) as exc_qual:
        store.record_and_bind_serving_acceptance(**call_kwargs)
    assert exc_qual.value.error_code == "IDEMPOTENCY_KEY_CONFLICT"
    rb_trials_path.write_text(orig_rb_trials, encoding="utf-8")

    # 2. Mutate nested post-rollback hit receipt while preserving outer rollback_receipt.json -> CONFLICT!
    rb_doc_loaded = json.loads(rb_receipt.read_text(encoding="utf-8"))
    rb_hit_path = rb_dir / rb_doc_loaded["hit_receipt_paths"]["0"]
    orig_rb_hit = rb_hit_path.read_text(encoding="utf-8")
    mutated_hit_doc = json.loads(orig_rb_hit)
    base_entry = mutated_hit_doc["kernels"]["base_op"]
    base_entry["hits"] = 12
    base_entry["runtime_exec_hits"] = 12
    base_entry["attributed_runtime_exec_hits"] = 12
    for sl in base_entry["dispatch_slices"]:
        sl["hits"] = 12
        sl["runtime_exec_hits"] = 12
        sl["attributed_runtime_exec_hits"] = 12
    rb_hit_path.write_text(json.dumps(mutated_hit_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(PreconditionError) as exc_hit:
        store.record_and_bind_serving_acceptance(**call_kwargs)
    assert exc_hit.value.error_code == "IDEMPOTENCY_KEY_CONFLICT"
    rb_hit_path.write_text(orig_rb_hit, encoding="utf-8")

    # 3. Mutate nested restored_overlay_manifest.json while preserving overlay_sha256 -> CONFLICT!
    rb_manifest_path = rb_dir / "restored_overlay_manifest.json"
    orig_rb_manifest = rb_manifest_path.read_text(encoding="utf-8")
    rb_manifest_path.write_text(
        json.dumps({"schema": "mindie-overlay-manifest/1", "overlay_sha256": _SHA_A, "extra": "mutated"}),
        encoding="utf-8",
    )
    with pytest.raises(PreconditionError) as exc_ov:
        store.record_and_bind_serving_acceptance(**call_kwargs)
    assert exc_ov.value.error_code == "IDEMPOTENCY_KEY_CONFLICT"
    rb_manifest_path.write_text(orig_rb_manifest, encoding="utf-8")


@pytest.mark.tier1
def test_r2_16_factor_contrast_baseline_provenance_and_4col_logical_uniqueness_veto(tmp_path: Path) -> None:
    """R2-16: Verify candidate baseline provenance before gate reuse & enforce 4-col Supplement logical key."""
    repo = _init_git_repo(tmp_path / "repo")
    fp_a = build_experiment_fingerprint(repo, config_key="r216_base_a")
    (repo / "kernel.asc").write_text("// baseline C\nint main() { return 2161; }\n", encoding="utf-8")
    fp_c = build_experiment_fingerprint(repo, config_key="r216_base_c")
    (repo / "kernel.asc").write_text("// candidate B\nint main() { return 2162; }\n", encoding="utf-8")
    fp_b = build_experiment_fingerprint(repo, config_key="r216_cand_b")

    db_path = tmp_path / "r216.sqlite3"
    ledger = ExperimentLedger(db_path, data_home=tmp_path / "home")
    ledger.init_campaign("r216-camp", metric_name="latency_us", unit="us", direction="minimize")
    for eid, fp in (("exp-A", fp_a), ("exp-C", fp_c)):
        ledger.record_experiment(
            "r216-camp", exp_id=eid, hypothesis=eid, fingerprint=fp,
            compile_ok=True, oracle_passed=True, generalization_ok=True, require_paired_order=False,
            build_purpose="release",
        )
    # Candidate B is measured and supported strictly against baseline A!
    trials_b_vs_a = _paired_trials(
        base_digest=fp_a.source_digest, cand_digest=fp_b.source_digest,
        cand_id="exp-B", config_key=fp_b.config_key,
    )
    rec_b = ledger.record_experiment(
        "r216-camp", exp_id="exp-B", hypothesis="cand B vs A", fingerprint=fp_b,
        trials=trials_b_vs_a, baseline_exp_id="exp-A", workload_id="wl-decode-128",
        compile_ok=True, oracle_passed=True, generalization_ok=True,
        build_purpose="release",
        evidence=(_evidence_intent_for_trials(ledger, "exp-B", trials_b_vs_a),),
    )
    assert rec_b.record.gate_verdict.verdict == "supported"

    journal = SearchJournal(ledger, "r216-camp")
    node = journal.add_node(
        node_id="n-r216", island="panel_residency", layer="kernel",
        hypothesis="R2-16 provenance & 4-col key", status="active",
    )
    store = FactorContrastStore(ledger, "r216-camp")

    # 1. Reusing exp-B's immutable A-vs-B gate under alternate baseline exp-C MUST FAIL CLOSED!
    with pytest.raises(ValueError, match="candidate_baseline_mismatch"):
        store.record_and_bind_contrast(
            factor_id="resident_panel",
            baseline_exp_id="exp-C",
            candidate_exp_id="exp-B",
            changed_parameters={"resident_panel": ("false", "true")},
            idempotency_key="r216-alt-base-reuse",
            expected_journal_rev=store.current_journal_rev(),
            node_id=node.node_id,
        )

    # 2. Recording against true baseline exp-A succeeds!
    ok_rcpt = store.record_and_bind_contrast(
        factor_id="resident_panel",
        baseline_exp_id="exp-A",
        candidate_exp_id="exp-B",
        changed_parameters={"resident_panel": ("false", "true")},
        idempotency_key="r216-true-base-a",
        expected_journal_rev=store.current_journal_rev(),
        node_id=node.node_id,
    )
    assert ok_rcpt.contrast.ablation_retained is True

    # 3. Attempting a second contrast for SAME (campaign, node, exp-B, resident_panel) against alternate baseline exp-C
    #    even WITH fresh evidence-backed trials MUST FAIL CLOSED via 4-column Supplement logical key!
    trials_b_vs_c = _paired_trials(
        base_digest=fp_c.source_digest, cand_digest=fp_b.source_digest,
        cand_id="exp-B", config_key=fp_b.config_key,
    )
    ev_c = _evidence_intent_for_trials(ledger, "exp-B", trials_b_vs_c)
    ev_c_file = tmp_path / "r216_b_vs_c.json"
    ev_c_file.write_bytes(ev_c.content)
    with pytest.raises(PreconditionError) as exc_dup_4col:
        store.record_and_bind_contrast(
            factor_id="resident_panel",
            baseline_exp_id="exp-C",
            candidate_exp_id="exp-B",
            changed_parameters={"resident_panel": ("false", "true")},
            idempotency_key="r216-second-alt-base-c",
            expected_journal_rev=store.current_journal_rev(),
            node_id=node.node_id,
            trials=trials_b_vs_c,
            trials_evidence_path=ev_c_file,
        )
    assert exc_dup_4col.value.error_code == "LOGICAL_ASSOCIATION_ALREADY_EXISTS"

    # 4. Inspect SQLite unique index directly: baseline_exp_id MUST NOT be in uq_factor_contrasts_logical,
    #    AND automatic migration upgrades a legacy 5-column index cleanly!
    conn = sqlite3.connect(db_path)
    try:
        idx_cols = [str(r[2]) for r in conn.execute("PRAGMA index_info(uq_factor_contrasts_logical)").fetchall()]
        assert "baseline_exp_id" not in idx_cols
        assert len(idx_cols) == 4

        # Simulate legacy 5-column index, re-open FactorContrastStore, and verify migration restores 4-col enforcement!
        conn.execute("DROP INDEX uq_factor_contrasts_logical")
        conn.execute(
            """
            CREATE UNIQUE INDEX uq_factor_contrasts_logical
            ON factor_contrasts(
                campaign_id, COALESCE(node_id, ''), baseline_exp_id, candidate_exp_id, factor_id
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    store_reopened = FactorContrastStore(ExperimentLedger(db_path, data_home=tmp_path / "home"), "r216-camp")
    mig_rcpt = store_reopened.record_and_bind_contrast(
        factor_id="epilogue_handoff",
        baseline_exp_id="exp-A",
        candidate_exp_id="exp-B",
        changed_parameters={"epilogue_handoff": ("false", "true")},
        idempotency_key="r216-post-migration-write",
        expected_journal_rev=store_reopened.current_journal_rev(),
        node_id=node.node_id,
    )
    assert mig_rcpt.contrast.ablation_retained is True
    assert len(store_reopened.list_contrasts()) == 2

    conn2 = sqlite3.connect(db_path)
    try:
        migrated_cols = [str(r[2]) for r in conn2.execute("PRAGMA index_info(uq_factor_contrasts_logical)").fetchall()]
        assert "baseline_exp_id" not in migrated_cols
        assert len(migrated_cols) == 4
        existing_row = conn2.execute(
            "SELECT * FROM factor_contrasts WHERE idempotency_key = ?", ("r216-true-base-a",)
        ).fetchone()
        assert existing_row is not None
        dup_alt_base = list(existing_row)
        dup_alt_base[1] = "fc-alt-base-bypass"
        dup_alt_base[3] = "exp-C"  # Different baseline_exp_id, SAME (campaign, node, candidate, factor)!
        dup_alt_base[10] = "r216-sql-alt-base-idem"
        placeholders = ",".join("?" for _ in dup_alt_base)
        with pytest.raises(sqlite3.IntegrityError):
            conn2.execute(f"INSERT INTO factor_contrasts VALUES ({placeholders})", dup_alt_base)
    finally:
        conn2.close()
