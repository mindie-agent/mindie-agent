# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Plan, initialize, check, build, overlay and verify Ascend kernels."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path, PurePosixPath

from mindie_agent.cli.kernel_comm import add_comm_fusion_subparser, execute_comm_fusion_command
from mindie_agent.cli.kernel_jit import add_jit_subparser, execute_jit_command
from mindie_agent.cli.kernel_requests import (
    resolve_build_request,
    resolve_check_request,
    resolve_comm_fusion_request,
    resolve_init_request,
    resolve_jit_request,
    resolve_overlay_request,
    resolve_scaffold_request,
    resolve_tile_solve_request,
    resolve_verify_request,
)
from mindie_agent.core.cli_kit import (
    AgentArgumentParser,
    InputPayloadError,
    emit_error_result,
    emit_tool_result,
    scan_cli_modes,
)
from mindie_agent.core.observability import generate_op_id
from mindie_agent.core.outcome import ExitCode, OutcomeState
from mindie_agent.core.result import ToolResult


def parser() -> AgentArgumentParser:
    root = AgentArgumentParser(prog="mindie-agent kernel", description=__doc__, allow_abbrev=False)
    commands = root.add_subparsers(dest="action", required=True)

    scaffold = commands.add_parser("scaffold", help="Generate model- and trace-driven MegaKernel work orders")
    scaffold.add_argument("--model-config", type=Path, action="append", required=True,
                          help="Checkpoint directory or Hugging Face config.json, repeat for multiple checkpoints")
    scaffold.add_argument("--quant-desc", type=Path, action="append", default=[],
                          help="ModelSlim quant_model_description.json (auto-loaded from sibling file when omitted)")
    scaffold.add_argument("--no-quant-desc", action="store_true",
                          help="Disable auto-loading sibling quant_model_description.json")
    scaffold.add_argument("--sku", required=True,
                          help="Calibrated per-die SKU or alias (e.g. A5, Ascend950DT, Ascend950DT_9582, A3, Ascend910_9382)")
    scaffold.add_argument("--out", type=Path, required=True, help="Work order output directory")
    scaffold.add_argument("--force", "--overwrite", dest="force", action="store_true",
                          help="Atomically replace an existing non-empty --out directory")
    scaffold.add_argument("--role", choices=("main", "draft"), default=None,
                          help="Model execution role (default: main, or resolved from --runtime-spec)")
    scaffold.add_argument("--phase", choices=("decode", "prefill"), default=None,
                          help="Workload phase (default: decode, or resolved from --runtime-spec)")
    scaffold.add_argument("--tokens", type=int, help="Decode batch (96) or prefill length (12288)")
    scaffold.add_argument("--context", type=int, help="Prior KV length per sequence (4096 decode, 0 prefill)")
    scaffold.add_argument("--sequences", type=int, default=None,
                          help="Active sequences decoupled from --tokens (e.g. 32 seqs for 128 speculative rows)")
    scaffold.add_argument("--state-dtype", default=None,
                          help="Runtime recurrent state dtype override (e.g. BF16, FP16, FP32)")
    scaffold.add_argument("--state-writes-per-step", type=int, default=None,
                          help="Recurrent state writes per step (default: 1; e.g. k+1 for speculative verify)")
    scaffold.add_argument("--runtime-spec", type=Path, default=None,
                          help="Path to mindie-runtime-spec/1 JSON file supplying runtime geometry/overrides")
    scaffold.add_argument("--trace", type=Path, default=None,
                          help="Real Ascend profiler kernel_details.csv or op_summary.csv for trace-driven hotspot discovery")

    init = commands.add_parser("init", help="Generate a clean-room compilable Ascend kernel starter motif")
    init.add_argument("--motif", required=True,
                      choices=(
                          "mix_1c2v_gemm_epilogue",
                          "paged_gather_attn",
                          "stateful_recurrence",
                          "triton_vector_fusion",
                          "a5_regbase_vector",
                          "fused_transform",
                          "multi_stream_residual",
                          "moe_route_permute",
                          "streaming_topk",
                      ),
                      help="Universal kernel motif template")
    init.add_argument("--sku", default="Ascend950DT_9582",
                      help="Target SKU or alias (e.g. A5, Ascend950DT_9582, A3, Ascend910_9392)")
    init.add_argument("--backend", choices=("direct_elf", "shared_lib", "triton", "tilelang", "aclnn"),
                      default=None, help="Target implementation backend (defaults to motif canonical backend)")
    init.add_argument("--out", type=Path, required=True, help="Output directory for starter project")
    init.add_argument("--force", "--overwrite", dest="force", action="store_true",
                      help="Overwrite existing files in --out")

    tile_solve = commands.add_parser(
        "tile-solve",
        help="Solve and verify SRAM, synchronization, and Split-K tile schedules purely offline",
    )
    tile_solve.add_argument("--problem", type=Path, required=True,
                            help="Path to mindie-tile-problem/1 JSON specification")
    tile_solve.add_argument("--top-k", type=int, default=5,
                            help="Maximum diverse Top-K feasible tile candidates to return (1..64)")
    tile_solve.add_argument("--emit-resource-plan", type=Path, default=None,
                            help="Optional output directory for ResourcePlan JSON files consumable by kernel check")

    check = commands.add_parser("check", help="Check parameter ABI, static resources or a linked device ELF")
    check.add_argument("--elf", type=Path, help="Linked device ET_EXEC image")
    check.add_argument("--entry", action="append", default=[], help="Logical entry, repeat for every entry")
    check.add_argument("--abi", type=Path, help="ParameterABI wire file")
    check.add_argument("--resources", type=Path, help="ResourcePlan wire file with all five capacities")

    build = commands.add_parser(
        "build",
        help="Compile device ELFs, shared .so libs, 5-PIPE ablations, syntax precheck, or explain a compile log offline",
    )
    build.add_argument("--source", default=None, help="Target-local .asc translation unit")
    build.add_argument("--explain-log", type=Path, default=None,
                       help="Strictly offline read-only compile-log diagnosis (mutually exclusive with --source)")
    build.add_argument("--kind", choices=("elf", "shared"), default="elf",
                       help="Artifact kind: Direct-ELF ET_EXEC ('elf') or bisheng -fPIC -shared ('shared')")
    build.add_argument("--entry", action="append", default=[], help="Logical entry (required for Direct-ELF builds)")
    build.add_argument("--abi", help="Target-local ParameterABI wire file (required for Direct-ELF builds)")
    build.add_argument("--sdk", help="Versioned target SDK identity (auto-detected from CANN install when omitted)")
    build.add_argument("--output", help="Target-local cache root (required unless --syntax-only or --explain-log)")
    build.add_argument("--mode", choices=("release", "sanitizer"), default="release", help="Build instrumentation")
    build.add_argument("--sku", default=None,
                       help="Explicit canonical SKU (Ascend950DT_9582, Ascend910_9362, Ascend910_9382)")
    build.add_argument("--purpose", choices=("release", "debug_trace", "pipe_drop", "sanitizer", "cycle_trace"),
                       default=None, help="Explicit artifact build purpose (non-release cannot enter serving promotion)")
    build.add_argument("--debug-trace", action="store_true",
                       help="Build bounded debug-trace variant (purpose=debug_trace, injects -DMINDIE_DEBUG_TRACE=1; blocked from release)")
    build.add_argument("--define", action="append", default=[], help="Compiler macro NAME[=VALUE], in order")
    build.add_argument("--include", action="append", default=[], help="Include directory, in search order")
    build.add_argument("--flag", action="append", default=[], help="Additional supported flag, for example --flag=-lineinfo")
    build.add_argument("--ablate", action="append", choices=("mte2", "cube", "fixpipe", "vec", "mte3"), default=[],
                       help="Build single-pipe hardware ablation variant(s) via MINDIE_DROP_PIPE_*")
    build.add_argument("--ablate-all", action="store_true",
                       help="Build full baseline + 5-PIPE ablation matrix into content-addressed cache")
    build.add_argument("--syntax-only", action="store_true",
                       help="Run fast <2s bisheng -fsyntax-only / clangd-ascend precheck without linking")
    build.add_argument("--lease-host", help="Registered alias, alias/container or auto for the task target")
    build.add_argument("--checkout", help="Absolute target checkout path when using --lease-host")

    verify = commands.add_parser("verify", help="Verify Direct-ELF bundles OR format-agnostic universal bench receipts")
    verify.add_argument("--bundle", type=Path, help="Direct-ELF run evidence directory on the trace host")
    verify.add_argument("--universal-bench", type=Path,
                        help="Format-agnostic mindie-universal-bench/1 JSON receipt (Triton/TileLang/.so/aclnn/ELF)")
    verify.add_argument("--min-speedup", type=float, default=1.15,
                        help="Minimum candidate speedup ratio for --universal-bench promotion")
    verify.add_argument("--baseline-trace", type=Path, default=None,
                        help="Baseline Ascend service kernel_details.csv or op_summary.csv for --universal-bench")
    verify.add_argument("--candidate-trace", type=Path, default=None,
                        help="Candidate Ascend service kernel_details.csv or op_summary.csv for --universal-bench")
    verify.add_argument("--target-op-pattern", default=None,
                        help="Regex matching custom kernel/op in --candidate-trace (verifies target_branch_hits > 0)")
    verify.add_argument("--baseline-steps", type=int, default=None,
                        help="Diagnostic step count in --baseline-trace when CSV lacks Step ID (never certifies service_trace_verified)")
    verify.add_argument("--candidate-steps", type=int, default=None,
                        help="Diagnostic step count in --candidate-trace when CSV lacks Step ID (never certifies service_trace_verified)")
    verify.add_argument("--candidate-hit-receipt", type=Path, default=None,
                        help="KernelHitTracker mindie.kernel-hit-receipt/1 JSON file or dir binding candidate execution to --candidate-trace")
    verify.add_argument("--artifact-sha256", default=None,
                        help="Loaded candidate binary SHA-256 bound to --candidate-trace for Gate-2 attribution")
    verify.add_argument("--service-run-id", default=None,
                        help="Expected run_id for --candidate-hit-receipt validation")
    verify.add_argument("--service-overlay-sha256", default=None,
                        help="Expected overlay_sha256 for --candidate-hit-receipt validation")
    verify.add_argument("--require-service-trace", action="store_true",
                        help="Require --baseline-trace and --candidate-trace for --universal-bench promotion")
    verify.add_argument("--bench-mode", choices=("profile", "steady", "flush"), default=None,
                        help="Profile checks structure. Steady and post-flush consume independent timing runs")
    verify.add_argument("--timings", type=Path, help="TimingRun or MultiRegionTimingRun for steady or flush")
    verify.add_argument("--physics", type=Path, help="Measured mindie-kernel-physics/1 evidence, defaults to bundle/physics.json")
    verify.add_argument("--tier", choices=("deepseek_strict", "standard"), default="deepseek_strict",
                        help="Silicon efficiency thresholds")
    verify.add_argument("--min-overlap", type=float, default=0.35, help="Minimum fused-stage overlap fraction")
    verify.add_argument("--quality", type=Path, help="QualityRun wire file with same-prefix teacher-forced logits")
    verify.add_argument("--capture-operations", type=Path, help="Archived capture operations for the debugger guard")
    verify.add_argument("--sanitizer-report", type=Path, action="append", default=[],
                        help="Canonical mindie.sanitizer-run-report/2 JSON produced by 'mindie dbg sanitize' (repeatable)")
    verify.add_argument("--require-sanitizer", action="store_true",
                        help="Require verified sanitizer evidence across all frozen required checks")
    verify.add_argument("--require-sanitizer-check", action="append", default=[],
                        metavar="VARIANT:ENTRY:BACKEND:TOOL:CASE",
                        help="Freeze a required sanitizer check tuple (repeatable)")

    overlay = commands.add_parser("overlay", help="Compose zero-invasion multi-layer overlays or verify hit receipts")
    overlay.add_argument("--base-package", type=Path, help="Base site-packages package directory (read-only)")
    overlay.add_argument("--layer", action="append", default=[],
                         help="Overlay patch entry LAYER_ID:REL_PATH=SOURCE_FILE (repeatable)")
    overlay.add_argument("--out", type=Path, help="Output directory for symlink-shadow overlay")
    overlay.add_argument("--force", "--overwrite", dest="force", action="store_true",
                         help="Overwrite existing --out overlay directory")
    overlay.add_argument("--verify-receipt", type=Path, help="Verify a KernelHitTracker JSON receipt against required kernels")
    overlay.add_argument("--require-kernel", action="append", default=[],
                         help="Kernel ID required to have fired in --verify-receipt (repeatable)")
    overlay.add_argument("--min-hits", type=int, default=1, help="Minimum hits per required kernel")
    overlay.add_argument("--run-id", help="Expected run_id for --verify-receipt anti-stale validation")
    overlay.add_argument("--overlay-sha256", help="Expected overlay_sha256 for --verify-receipt validation")
    overlay.add_argument("--expect-rank", type=int, action="append", default=[],
                         help="Expected worker rank required to appear in --verify-receipt (repeatable)")

    jit = add_jit_subparser(commands)
    comm_fusion = add_comm_fusion_subparser(commands)

    for command in (root, scaffold, init, tile_solve, check, build, jit, comm_fusion, verify, overlay):
        command.add_argument("--json", action="store_true", help="Emit a mindie.result/1 JSON result")
        command.add_argument("--schema", action="store_true", help="Emit mindie-cli-schema/1 JSON and exit")
    return root


def _execute(args: Namespace) -> tuple[bool, Mapping[str, object]]:
    from mindie_agent.integrations.kernel_bridge import (
        BuildPaths,
        build_kernel,
        build_leased,
        build_shared_or_ablation_kernel,
        check_kernel,
        explain_build_log,
        init_kernel_motif,
        load_runtime_spec,
        run_overlay_cli,
        silicon_peaks,
        solve_tile_problem_file,
        verify_kernel,
        verify_universal_bench_file,
    )

    if args.action == "scaffold":
        from mindie_agent.contracts.kernel import resolve_scaffold_sku
        from mindie_agent.kernel.scaffold import scaffold_batch

        req = resolve_scaffold_request(args)
        resolved_sku = resolve_scaffold_sku(req.sku)
        loaded_spec = load_runtime_spec(req.runtime_spec) if req.runtime_spec is not None else None
        result = scaffold_batch(
            req.model_config,
            silicon_peaks(resolved_sku),
            req.out,
            descriptions=req.quant_desc,
            phase=req.phase,
            tokens=req.tokens,
            context=req.context,
            auto_quant_desc=not req.no_quant_desc,
            force=req.force,
            trace_path=req.trace,
            sequences=req.sequences,
            state_dtype=req.state_dtype,
            state_writes_per_step=req.state_writes_per_step,
            role=req.role,
            runtime_spec=loaded_spec,
            runtime_spec_path=req.runtime_spec,
        )
        return True, asdict(result)

    if args.action == "init":
        init_req = resolve_init_request(args)
        return True, init_kernel_motif(
            init_req.motif,
            init_req.out,
            sku=init_req.sku,
            backend=init_req.backend.value if init_req.backend is not None else None,
            force=init_req.force,
        )

    if args.action == "tile-solve":
        solve_req = resolve_tile_solve_request(args)
        return solve_tile_problem_file(
            solve_req.problem,
            top_k=solve_req.top_k,
            emit_resource_plan=solve_req.emit_resource_plan,
        )

    if args.action == "check":
        check_req = resolve_check_request(args)
        check = check_kernel(
            elf=check_req.elf,
            entries=check_req.entries,
            abi=check_req.abi,
            resources=check_req.resources,
        )
        payload: dict[str, object] = {"entries": check.entries, "abi_sha256": check.abi_sha256}
        if check.image:
            payload.update(asdict(check.image))
        if check.capability is not None:
            payload["capability"] = check.capability
            payload["peaks"] = [{**asdict(p), "fits": p.fits} for p in check.peaks]
        return check.passed, payload

    if args.action == "build":
        build_req = resolve_build_request(args)
        if build_req.build_action == "explain_log":
            assert build_req.explain_log is not None
            return explain_build_log(build_req.explain_log)
        assert build_req.source is not None
        if build_req.build_action == "leased_elf":
            assert build_req.abi is not None and build_req.sdk is not None and build_req.output is not None
            assert build_req.lease_host is not None and build_req.checkout is not None
            job = BuildPaths(
                build_req.source,
                build_req.entries,
                build_req.abi,
                build_req.sdk,
                build_req.output,
                build_req.mode,
                build_req.includes,
                build_req.defines,
                build_req.flags,
                sku=build_req.sku or "",
                purpose=build_req.purpose,
            )
            artifact, hit = build_leased(job, build_req.lease_host, build_req.checkout)
            path = PurePosixPath(job.output) / artifact.mode.value / artifact.build_key
            return True, {
                "build_key": artifact.build_key,
                "artifact_sha256": artifact.artifact_sha256,
                "abi_sha256": artifact.abi.digest,
                "entries": artifact.entries,
                "mode": artifact.mode,
                "sku": artifact.sku,
                "purpose": artifact.purpose.value,
                "is_release_eligible": artifact.is_release_eligible,
                "elf": str(path / "kernel.elf"),
                "manifest": str(path / "manifest.json"),
                "cache_hit": hit,
            }
        if build_req.build_action == "direct_elf" and build_req.sdk:
            assert build_req.abi is not None and build_req.output is not None
            job = BuildPaths(
                build_req.source,
                build_req.entries,
                build_req.abi,
                build_req.sdk,
                build_req.output,
                build_req.mode,
                build_req.includes,
                build_req.defines,
                build_req.flags,
                sku=build_req.sku or "",
                purpose=build_req.purpose,
            )
            artifact, hit = build_kernel(job)
            path = PurePosixPath(job.output) / artifact.mode.value / artifact.build_key
            return True, {
                "build_key": artifact.build_key,
                "artifact_sha256": artifact.artifact_sha256,
                "abi_sha256": artifact.abi.digest,
                "entries": artifact.entries,
                "mode": artifact.mode,
                "sku": artifact.sku,
                "purpose": artifact.purpose.value,
                "is_release_eligible": artifact.is_release_eligible,
                "elf": str(path / "kernel.elf"),
                "manifest": str(path / "manifest.json"),
                "cache_hit": hit,
            }
        return build_shared_or_ablation_kernel(
            source=Path(build_req.source),
            sdk=build_req.sdk,
            output=Path(build_req.output) if build_req.output else None,
            mode=build_req.mode,
            kind=build_req.kind,
            entries=build_req.entries,
            abi=Path(build_req.abi) if build_req.abi else None,
            includes=tuple(Path(p) for p in build_req.includes),
            defines=build_req.defines,
            flags=build_req.flags,
            ablate=build_req.ablate,
            ablate_all=build_req.ablate_all,
            syntax_only=build_req.syntax_only,
            sku=build_req.sku,
            purpose=build_req.purpose,
        )

    if args.action == "jit":
        jit_req = resolve_jit_request(args)
        return execute_jit_command(jit_req)

    if args.action == "comm-fusion":
        cf_req = resolve_comm_fusion_request(args)
        return execute_comm_fusion_command(cf_req)

    if args.action == "overlay":
        ov_req = resolve_overlay_request(args)
        return run_overlay_cli(
            base_package=ov_req.base_package,
            layer_specs=ov_req.layer_specs,
            out=ov_req.out,
            force=ov_req.force,
            verify_receipt=ov_req.verify_receipt,
            require_kernels=ov_req.require_kernels,
            min_hits=ov_req.min_hits,
            expected_run_id=ov_req.run_id,
            expected_overlay_sha256=ov_req.overlay_sha256,
            expected_ranks=ov_req.expect_ranks,
        )

    verify_req = resolve_verify_request(args)
    if verify_req.target_kind == "universal_bench":
        assert verify_req.universal_bench is not None
        return verify_universal_bench_file(
            verify_req.universal_bench,
            tier=verify_req.tier,
            min_overlap=verify_req.min_overlap,
            min_speedup=verify_req.min_speedup,
            physics_path=verify_req.physics,
            quality_path=verify_req.quality,
            capture_operations=verify_req.capture_operations,
            sanitizer_reports=verify_req.sanitizer_reports,
            require_sanitizer=verify_req.require_sanitizer,
            required_sanitizer_checks=verify_req.required_sanitizer_checks,
            baseline_trace=verify_req.baseline_trace,
            candidate_trace=verify_req.candidate_trace,
            target_op_pattern=verify_req.target_op_pattern,
            baseline_steps=verify_req.baseline_steps,
            candidate_steps=verify_req.candidate_steps,
            require_service_trace=verify_req.require_service_trace,
            candidate_hit_receipt=verify_req.candidate_hit_receipt,
            candidate_artifact_sha256=verify_req.artifact_sha256,
            service_run_id=verify_req.service_run_id,
            service_overlay_sha256=verify_req.service_overlay_sha256,
        )

    assert verify_req.bundle is not None and verify_req.bench_mode is not None
    report = verify_kernel(
        verify_req.bundle,
        verify_req.bench_mode,
        timings=verify_req.timings,
        quality=verify_req.quality,
        sanitizer_reports=verify_req.sanitizer_reports,
        require_sanitizer=verify_req.require_sanitizer,
        required_sanitizer_checks=verify_req.required_sanitizer_checks,
        physics=verify_req.physics,
        tier=verify_req.tier,
        min_overlap=verify_req.min_overlap,
        capture_operations=verify_req.capture_operations,
    )
    return report.passed, asdict(report)


def run(argv: list[str]) -> int:
    as_json = scan_cli_modes(argv)[0]
    args = parser().parse_args(argv)
    read_only = (
        args.action in ("check", "verify")
        or (args.action == "tile-solve" and args.emit_resource_plan is None)
        or (args.action == "build" and (args.explain_log is not None or bool(args.syntax_only)))
        or (args.action == "jit" and (bool(args.probe_capabilities) or bool(args.dry_run)))
        or (
            args.action == "comm-fusion"
            and args.out is None
            and (bool(args.probe_capabilities) or bool(args.dry_run) or args.verify_overlap is not None)
        )
        or (args.action == "overlay" and args.verify_receipt is not None)
    )
    try:
        passed, payload = _execute(args)
    except TimeoutError:
        raise
    except (ValueError, OSError, OverflowError) as exc:
        return emit_error_result(
            InputPayloadError(
                str(exc),
                error_code="KERNEL_INVALID_INPUT",
                remediation=f"Check the inputs with 'mindie-agent kernel {args.action} --schema'.",
            ),
            as_json=as_json,
            read_only=read_only,
        )
    message = f"Kernel {args.action} failed. Inspect --json for the individual verdicts."
    if args.action == "verify" and payload.get("physics_failures"):
        message = f'MegaKernel rejected: {payload["physics_failures"]}. Supply complete physics evidence.'
    result = ToolResult(
        outcome=OutcomeState.SUCCEEDED if passed else OutcomeState.FAILED,
        op_id=generate_op_id(),
        payload=payload,
        exit_code=ExitCode.OK if passed else ExitCode.DOMAIN_GATE_3,
        is_error=not passed,
        error_code=None if passed else "KERNEL_GATE_FAILED",
        message=None if passed else message,
    )
    return emit_tool_result(result, as_json=as_json, read_only=read_only)
