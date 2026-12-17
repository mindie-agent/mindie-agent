# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Plan, check, compile and verify Direct-ELF kernels."""

from __future__ import annotations

from argparse import Namespace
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
    scaffold = commands.add_parser("scaffold", help="Generate model-specific MegaKernel work orders offline")
    scaffold.add_argument("--model-config", type=Path, action="append", required=True,
                          help="Checkpoint directory or Hugging Face config.json, repeat for multiple checkpoints")
    scaffold.add_argument("--quant-desc", type=Path, action="append", default=[],
                          help="ModelSlim quant_model_description.json (auto-loaded from sibling file when omitted)")
    scaffold.add_argument("--no-quant-desc", action="store_true",
                          help="Disable auto-loading sibling quant_model_description.json")
    scaffold.add_argument("--sku", required=True,
                          help="Calibrated per-die SKU or alias (e.g. A5, Ascend950DT, Ascend950DT_9582, A3, Ascend910_9382, Ascend910_9362)")
    scaffold.add_argument("--out", type=Path, required=True, help="Work order output directory")
    scaffold.add_argument("--force", "--overwrite", dest="force", action="store_true",
                          help="Atomically replace an existing non-empty --out directory")
    scaffold.add_argument("--phase", choices=("decode", "prefill"), default="decode", help="Workload phase")
    scaffold.add_argument("--tokens", type=int, help="Decode batch (96) or prefill length (12288)")
    scaffold.add_argument("--context", type=int, help="Prior KV length per sequence (4096 decode, 0 prefill)")
    check = commands.add_parser("check", help="Check parameter ABI, static resources or a linked device ELF")
    check.add_argument("--elf", type=Path, help="Linked device ET_EXEC image")
    check.add_argument("--entry", action="append", default=[], help="Logical entry, repeat for every entry")
    check.add_argument("--abi", type=Path, help="ParameterABI wire file")
    check.add_argument("--resources", type=Path, help="ResourcePlan wire file with all five capacities")

    build = commands.add_parser("build", help="Build and atomically publish a device ELF on the target")
    build.add_argument("--source", required=True, help="Target-local .asc translation unit")
    build.add_argument("--entry", required=True, action="append", help="Logical entry, repeat for every entry")
    build.add_argument("--abi", required=True, help="Target-local ParameterABI wire file")
    build.add_argument("--sdk", required=True, help="Versioned target SDK identity")
    build.add_argument("--output", required=True, help="Target-local cache root")
    build.add_argument("--mode", choices=("release", "sanitizer"), default="release", help="Build instrumentation")
    build.add_argument("--define", action="append", default=[], help="Compiler macro NAME[=VALUE], in order")
    build.add_argument("--include", action="append", default=[], help="Include directory, in search order")
    build.add_argument("--flag", action="append", default=[], help="Additional supported flag, for example --flag=-O3")
    build.add_argument("--lease-host", help="Registered alias, alias/container or auto for the task target")
    build.add_argument("--checkout", help="Absolute target checkout path when using --lease-host")

    verify = commands.add_parser("verify", help="Join an execution plan to loaded bytes and raw device tasks")
    verify.add_argument("--bundle", type=Path, required=True, help="Run evidence directory on the trace host")
    verify.add_argument("--bench-mode", choices=("profile", "steady", "flush"), default="profile",
                        help="Profile checks structure. Steady and post-flush consume independent timing runs")
    verify.add_argument("--timings", type=Path, help="TimingRun or MultiRegionTimingRun for steady or flush")
    verify.add_argument("--physics", type=Path, help="Measured mindie-kernel-physics/1 evidence, defaults to bundle/physics.json. Required for steady and flush")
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
    for command in (root, check, build, verify, scaffold):
        command.add_argument("--json", action="store_true", help="Emit a mindie.result/1 JSON result")
        command.add_argument("--schema", action="store_true", help="Emit mindie-cli-schema/1 JSON and exit")
    return root


def _execute(args: Namespace) -> tuple[bool, dict[str, object]]:
    from mindie_agent.contracts.kernel import BenchMode, BuildMode, SiliconTier
    from mindie_agent.integrations.kernel_bridge import (
        BuildPaths,
        SanitizerInput,
        build_kernel,
        build_leased,
        check_kernel,
        silicon_peaks,
        verify_kernel,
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
            auto_quant_desc=not args.no_quant_desc, force=args.force,
        )
        return True, asdict(result)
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
        job = BuildPaths(args.source, tuple(args.entry), args.abi, args.sdk, args.output, BuildMode(args.mode),
                         tuple(args.include), tuple(args.define), tuple(args.flag))
        if bool(args.lease_host) != bool(args.checkout):
            raise ValueError("--lease-host and --checkout must be used together")
        artifact, hit = build_leased(job, args.lease_host, args.checkout) if args.lease_host else build_kernel(job)
        path = PurePosixPath(job.output) / artifact.mode.value / artifact.build_key
        return True, {
            "build_key": artifact.build_key, "artifact_sha256": artifact.artifact_sha256,
            "abi_sha256": artifact.abi.digest, "entries": artifact.entries, "mode": artifact.mode,
            "elf": str(path / "kernel.elf"), "manifest": str(path / "manifest.json"), "cache_hit": hit,
        }
    fields = (args.sanitizer_log, args.sanitizer_tool, args.sanitizer_target, args.sanitizer_calls, args.sanitizer_rc)
    sanitizer = None
    if any(v is not None for v in fields):
        if None in fields:
            raise ValueError("sanitizer verification requires log, tool, target, calls and rc")
        sanitizer = SanitizerInput(*fields)
    report = verify_kernel(args.bundle, BenchMode(args.bench_mode), timings=args.timings, quality=args.quality,
                           sanitizer=sanitizer, physics=args.physics, tier=SiliconTier(args.tier),
                           min_overlap=args.min_overlap,
                           capture_operations=args.capture_operations)
    return report.passed, asdict(report)


def run(argv: list[str]) -> int:
    as_json = scan_cli_modes(argv)[0]
    args = parser().parse_args(argv)
    read_only = args.action in ("check", "verify")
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
    if args.action == "verify" and payload["physics_failures"]:
        message = f'MegaKernel rejected: {payload["physics_failures"]}. Supply complete physics evidence.'
    result = ToolResult(
        outcome=OutcomeState.SUCCEEDED if passed else OutcomeState.FAILED, op_id=generate_op_id(), payload=payload,
        exit_code=ExitCode.OK if passed else ExitCode.DOMAIN_GATE_3, is_error=not passed,
        error_code=None if passed else "KERNEL_GATE_FAILED",
        message=None if passed else message,
    )
    return emit_tool_result(result, as_json=as_json, read_only=read_only)
