# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Plan, initialize, build, diagnose, sanitize, overlay and verify Ascend kernels."""

from __future__ import annotations

from argparse import REMAINDER, Namespace
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path, PurePosixPath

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
    scaffold.add_argument("--phase", choices=("decode", "prefill"), default="decode", help="Workload phase")
    scaffold.add_argument("--tokens", type=int, help="Decode batch (96) or prefill length (12288)")
    scaffold.add_argument("--context", type=int, help="Prior KV length per sequence (4096 decode, 0 prefill)")
    scaffold.add_argument("--trace", type=Path, default=None,
                          help="Real Ascend profiler kernel_details.csv or op_summary.csv for trace-driven hotspot discovery")

    init = commands.add_parser("init", help="Generate a clean-room compilable Ascend kernel starter motif")
    init.add_argument("--motif", required=True,
                      choices=("mix_1c2v_gemm_epilogue", "paged_gather_attn", "stateful_recurrence", "triton_vector_fusion"),
                      help="Universal kernel motif template")
    init.add_argument("--sku", default="Ascend950DT_9582",
                      help="Target SKU or alias (e.g. A5, Ascend950DT_9582, A3, Ascend910_9392)")
    init.add_argument("--out", type=Path, required=True, help="Output directory for starter project")
    init.add_argument("--force", "--overwrite", dest="force", action="store_true",
                      help="Overwrite existing files in --out")

    check = commands.add_parser("check", help="Check parameter ABI, static resources or a linked device ELF")
    check.add_argument("--elf", type=Path, help="Linked device ET_EXEC image")
    check.add_argument("--entry", action="append", default=[], help="Logical entry, repeat for every entry")
    check.add_argument("--abi", type=Path, help="ParameterABI wire file")
    check.add_argument("--resources", type=Path, help="ResourcePlan wire file with all five capacities")

    build = commands.add_parser("build", help="Compile device ELFs, shared .so libs, 5-PIPE ablations, or syntax precheck")
    build.add_argument("--source", required=True, help="Target-local .asc translation unit")
    build.add_argument("--kind", choices=("elf", "shared"), default="elf",
                       help="Artifact kind: Direct-ELF ET_EXEC ('elf') or bisheng -fPIC -shared ('shared')")
    build.add_argument("--entry", action="append", default=[], help="Logical entry (required for Direct-ELF builds)")
    build.add_argument("--abi", help="Target-local ParameterABI wire file (required for Direct-ELF builds)")
    build.add_argument("--sdk", help="Versioned target SDK identity (auto-detected from CANN install when omitted)")
    build.add_argument("--output", help="Target-local cache root (required unless --syntax-only)")
    build.add_argument("--mode", choices=("release", "sanitizer"), default="release", help="Build instrumentation")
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

    diagnose = commands.add_parser("diagnose", help="Symbolize 507015/507035 faults, analyze 5-PIPE ablations, or parse biu_perf.db")
    diagnose.add_argument("--fault-log", type=Path, help="Crash/plog/sanitizer log containing 507015/507035 or PC offsets")
    diagnose.add_argument("--binary", type=Path, help="Compiled Direct-ELF or fat .so with -lineinfo for PcSourceMapper")
    diagnose.add_argument("--ablation-json", type=Path, help="JSON file with 5-PIPE ablation samples for OptimizationHints")
    diagnose.add_argument("--biu-db", type=Path, help="msprof --instr-profiling=on biu_perf.db SQLite file")

    sanitize = commands.add_parser("sanitize", help="Run timeout-isolated mssanitizer with anti-false-pass hit verification")
    sanitize.add_argument("--tool", choices=("memcheck", "synccheck", "racecheck"), default="memcheck",
                          help="mssanitizer checking mode")
    sanitize.add_argument("--target-kernel", help="Expected kernel name substring (verifies non-zero hits)")
    sanitize.add_argument("--min-hits", type=int, default=1, help="Minimum verified kernel hits required to pass")
    sanitize.add_argument("--timeout", type=float, default=120.0, help="Hard wall-clock deadline in seconds")
    sanitize.add_argument("--binary", type=Path, help="Optional ELF/.so for automatic PC-to-source symbolization")
    sanitize.add_argument("--log-dir", type=Path, help="Optional directory to persist full raw mssanitizer logs")
    sanitize.add_argument("command", nargs=REMAINDER, help="Target command to run after '--'")

    verify = commands.add_parser("verify", help="Verify Direct-ELF bundles OR format-agnostic universal bench receipts")
    verify.add_argument("--bundle", type=Path, help="Direct-ELF run evidence directory on the trace host")
    verify.add_argument("--universal-bench", type=Path,
                        help="Format-agnostic mindie-universal-bench/1 JSON receipt (Triton/TileLang/.so/aclnn/ELF)")
    verify.add_argument("--min-speedup", type=float, default=1.15,
                        help="Minimum candidate speedup ratio for --universal-bench promotion")
    verify.add_argument("--bench-mode", choices=("profile", "steady", "flush"), default=None,
                        help="Profile checks structure. Steady and post-flush consume independent timing runs")
    verify.add_argument("--timings", type=Path, help="TimingRun or MultiRegionTimingRun for steady or flush")
    verify.add_argument("--physics", type=Path, help="Measured mindie-kernel-physics/1 evidence, defaults to bundle/physics.json")
    verify.add_argument("--tier", choices=("deepseek_strict", "standard"), default="deepseek_strict",
                        help="Silicon efficiency thresholds")
    verify.add_argument("--min-overlap", type=float, default=0.35, help="Minimum fused-stage overlap fraction")
    verify.add_argument("--quality", type=Path, help="QualityRun wire file with same-prefix teacher-forced logits")
    verify.add_argument("--capture-operations", type=Path, help="Archived capture operations for the debugger guard")
    verify.add_argument("--sanitizer-log", type=Path, help="Independent raw mssanitizer log")
    verify.add_argument("--sanitizer-tool", choices=("memcheck", "synccheck", "racecheck"), help="Sanitizer used")
    verify.add_argument("--sanitizer-target", help="Expected kernel name")
    verify.add_argument("--sanitizer-calls", type=int, help="Expected number of kernel calls")
    verify.add_argument("--sanitizer-rc", type=int, help="Actual mssanitizer process exit status")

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

    for command in (root, scaffold, init, check, build, diagnose, sanitize, verify, overlay):
        command.add_argument("--json", action="store_true", help="Emit a mindie.result/1 JSON result")
        command.add_argument("--schema", action="store_true", help="Emit mindie-cli-schema/1 JSON and exit")
    return root


def _execute(args: Namespace) -> tuple[bool, Mapping[str, object]]:
    from mindie_agent.contracts.kernel import BenchMode, BuildMode, SiliconTier
    from mindie_agent.integrations.kernel_bridge import (
        BuildPaths,
        SanitizerInput,
        build_kernel,
        build_leased,
        build_shared_or_ablation_kernel,
        check_kernel,
        diagnose_kernel_artifacts,
        init_kernel_motif,
        run_overlay_cli,
        run_sanitizer_cli,
        silicon_peaks,
        verify_kernel,
        verify_universal_bench_file,
    )

    if args.action == "scaffold":
        from mindie_agent.contracts.kernel import resolve_scaffold_sku
        from mindie_agent.kernel.scaffold import scaffold_batch

        if args.no_quant_desc and args.quant_desc:
            raise ValueError("--no-quant-desc cannot be combined with explicit --quant-desc")
        resolved_sku = resolve_scaffold_sku(args.sku)
        result = scaffold_batch(
            args.model_config, silicon_peaks(resolved_sku), args.out,
            descriptions=args.quant_desc, phase=args.phase, tokens=args.tokens, context=args.context,
            auto_quant_desc=not args.no_quant_desc, force=args.force, trace_path=args.trace,
        )
        return True, asdict(result)

    if args.action == "init":
        return True, init_kernel_motif(args.motif, args.out, sku=args.sku, force=args.force)

    if args.action == "check":
        check = check_kernel(elf=args.elf, entries=tuple(args.entry), abi=args.abi, resources=args.resources)
        payload: dict[str, object] = {"entries": check.entries, "abi_sha256": check.abi_sha256}
        if check.image:
            payload.update(asdict(check.image))
        if check.capability is not None:
            payload["capability"] = check.capability
            payload["peaks"] = [{**asdict(p), "fits": p.fits} for p in check.peaks]
        return check.passed, payload

    if args.action == "build":
        if bool(args.lease_host) != bool(args.checkout):
            raise ValueError("--lease-host and --checkout must be used together")
        if args.lease_host:
            if args.syntax_only or args.kind != "elf" or args.ablate or args.ablate_all:
                raise ValueError("--lease-host currently supports standard Direct-ELF builds only")
            if not args.entry or not args.abi or not args.sdk or not args.output:
                raise ValueError("leased Direct-ELF build requires --entry, --abi, --sdk, and --output")
            job = BuildPaths(args.source, tuple(args.entry), args.abi, args.sdk, args.output, BuildMode(args.mode),
                             tuple(args.include), tuple(args.define), tuple(args.flag))
            artifact, hit = build_leased(job, args.lease_host, args.checkout)
            path = PurePosixPath(job.output) / artifact.mode.value / artifact.build_key
            return True, {
                "build_key": artifact.build_key, "artifact_sha256": artifact.artifact_sha256,
                "abi_sha256": artifact.abi.digest, "entries": artifact.entries, "mode": artifact.mode,
                "elf": str(path / "kernel.elf"), "manifest": str(path / "manifest.json"), "cache_hit": hit,
            }
        if not args.syntax_only and args.kind == "elf" and not args.ablate and not args.ablate_all and args.sdk:
            if not args.entry or not args.abi or not args.output:
                raise ValueError("Direct-ELF build requires --entry, --abi, and --output")
            job = BuildPaths(args.source, tuple(args.entry), args.abi, args.sdk, args.output, BuildMode(args.mode),
                             tuple(args.include), tuple(args.define), tuple(args.flag))
            artifact, hit = build_kernel(job)
            path = PurePosixPath(job.output) / artifact.mode.value / artifact.build_key
            return True, {
                "build_key": artifact.build_key, "artifact_sha256": artifact.artifact_sha256,
                "abi_sha256": artifact.abi.digest, "entries": artifact.entries, "mode": artifact.mode,
                "elf": str(path / "kernel.elf"), "manifest": str(path / "manifest.json"), "cache_hit": hit,
            }
        return build_shared_or_ablation_kernel(
            source=Path(args.source),
            sdk=args.sdk,
            output=Path(args.output) if args.output else None,
            mode=BuildMode(args.mode),
            kind=args.kind,
            entries=tuple(args.entry),
            abi=Path(args.abi) if args.abi else None,
            includes=tuple(Path(p) for p in args.include),
            defines=tuple(args.define),
            flags=tuple(args.flag),
            ablate=tuple(args.ablate),
            ablate_all=bool(args.ablate_all),
            syntax_only=bool(args.syntax_only),
        )

    if args.action == "diagnose":
        return diagnose_kernel_artifacts(
            fault_log=args.fault_log,
            binary=args.binary,
            ablation_json=args.ablation_json,
            biu_db=args.biu_db,
        )

    if args.action == "sanitize":
        return run_sanitizer_cli(
            tool=args.tool,
            command=tuple(args.command),
            target_kernel=args.target_kernel,
            min_hits=args.min_hits,
            timeout_s=args.timeout,
            binary=args.binary,
            log_dir=args.log_dir,
        )

    if args.action == "overlay":
        return run_overlay_cli(
            base_package=args.base_package,
            layer_specs=tuple(args.layer),
            out=args.out,
            force=args.force,
            verify_receipt=args.verify_receipt,
            require_kernels=tuple(args.require_kernel),
            min_hits=args.min_hits,
            expected_run_id=args.run_id,
            expected_overlay_sha256=args.overlay_sha256,
            expected_ranks=tuple(args.expect_rank) if args.expect_rank else None,
        )

    if args.universal_bench is not None:
        if args.bundle is not None:
            raise ValueError("specify either --bundle or --universal-bench, not both")
        incompatible: list[str] = []
        if args.bench_mode is not None:
            incompatible.append("--bench-mode")
        if args.timings is not None:
            incompatible.append("--timings")
        if any(
            v is not None
            for v in (
                args.sanitizer_log,
                args.sanitizer_tool,
                args.sanitizer_target,
                args.sanitizer_calls,
                args.sanitizer_rc,
            )
        ):
            incompatible.append("--sanitizer-*")
        if incompatible:
            raise ValueError(
                f"flags {', '.join(incompatible)} apply to Direct-ELF --bundle verification only, "
                "not --universal-bench"
            )
        return verify_universal_bench_file(
            args.universal_bench,
            tier=SiliconTier(args.tier),
            min_overlap=args.min_overlap,
            min_speedup=args.min_speedup,
            physics_path=args.physics,
            quality_path=args.quality,
            capture_operations=args.capture_operations,
        )

    if args.bundle is None:
        raise ValueError("verify requires --bundle (Direct-ELF) or --universal-bench (format-agnostic receipt)")

    fields = (args.sanitizer_log, args.sanitizer_tool, args.sanitizer_target, args.sanitizer_calls, args.sanitizer_rc)
    sanitizer = None
    if any(v is not None for v in fields):
        if None in fields:
            raise ValueError("sanitizer verification requires log, tool, target, calls and rc")
        sanitizer = SanitizerInput(*fields)
    bench_mode = BenchMode(args.bench_mode or "profile")
    report = verify_kernel(args.bundle, bench_mode, timings=args.timings, quality=args.quality,
                           sanitizer=sanitizer, physics=args.physics, tier=SiliconTier(args.tier),
                           min_overlap=args.min_overlap,
                           capture_operations=args.capture_operations)
    return report.passed, asdict(report)


def run(argv: list[str]) -> int:
    as_json = scan_cli_modes(argv)[0]
    args = parser().parse_args(argv)
    read_only = args.action in ("check", "verify", "diagnose") or (
        args.action == "overlay" and args.verify_receipt is not None
    )
    try:
        passed, payload = _execute(args)
    except TimeoutError:
        raise
    except (ValueError, OSError, OverflowError) as exc:
        return emit_error_result(
            InputPayloadError(str(exc), error_code="KERNEL_INVALID_INPUT",
                              remediation=f"Check the inputs with 'mindie-agent kernel {args.action} --schema'."),
            as_json=as_json, read_only=read_only,
        )
    message = f"Kernel {args.action} failed. Inspect --json for the individual verdicts."
    if args.action == "verify" and payload.get("physics_failures"):
        message = f'MegaKernel rejected: {payload["physics_failures"]}. Supply complete physics evidence.'
    result = ToolResult(
        outcome=OutcomeState.SUCCEEDED if passed else OutcomeState.FAILED, op_id=generate_op_id(), payload=payload,
        exit_code=ExitCode.OK if passed else ExitCode.DOMAIN_GATE_3, is_error=not passed,
        error_code=None if passed else "KERNEL_GATE_FAILED",
        message=None if passed else message,
    )
    return emit_tool_result(result, as_json=as_json, read_only=read_only)
