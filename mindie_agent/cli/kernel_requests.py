# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure zero-side-effect argument-combination validators for `mindie kernel`.

[Role] Single source of truth validating CLI flag combinations for `mindie kernel`
subcommands (`scaffold`, `init`, `check`, `build`, `verify`, `overlay`). Consumed by
both `mindie_agent.cli.kernel` at runtime and `scripts/ci/check_surface_alignment.py`
at static-gate time so documentation examples and CLI behavior cannot drift.
[Invariants]
- Pure Python stdlib + `mindie_agent.contracts.*` imports only; ZERO filesystem I/O,
  ZERO subprocess/SDK probes, ZERO engine or service imports.
- Every invalid option combination raises `ValueError` with an actionable message.
[Timeouts & Locks] Deterministic in-memory validation only.
[Side-Effect Policy] None.
"""

from __future__ import annotations

import math
from argparse import Namespace
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from mindie_agent.contracts.comm_fusion import FabricBackend
from mindie_agent.contracts.kernel import (
    BenchMode,
    BuildMode,
    BuildPurpose,
    KernelBackend,
    SiliconTier,
    build_macro_is_enabled,
    parse_unique_build_defines,
    require_canonical_sku,
    require_sha256,
    validate_build_purpose_and_defines,
    validate_sku_arch_and_defines,
)
from mindie_agent.contracts.sanitizer import SanitizerRequiredCheck

__all__ = (
    "KERNEL_COMBO_VALIDATORS",
    "VALID_ABLATE_PIPES",
    "ResolvedBuildRequest",
    "ResolvedCheckRequest",
    "ResolvedCommFusionRequest",
    "ResolvedInitRequest",
    "ResolvedJitRequest",
    "ResolvedOverlayRequest",
    "ResolvedScaffoldRequest",
    "ResolvedTileSolveRequest",
    "ResolvedVerifyRequest",
    "resolve_build_request",
    "resolve_check_request",
    "resolve_comm_fusion_request",
    "resolve_init_request",
    "resolve_jit_request",
    "resolve_kernel_request",
    "resolve_overlay_request",
    "resolve_scaffold_request",
    "resolve_tile_solve_request",
    "resolve_verify_request",
)

VALID_ABLATE_PIPES: frozenset[str] = frozenset({"mte2", "cube", "fixpipe", "vec", "mte3"})
_VALID_MOTIFS: frozenset[str] = frozenset(
    {
        "mix_1c2v_gemm_epilogue",
        "paged_gather_attn",
        "stateful_recurrence",
        "triton_vector_fusion",
        "a5_regbase_vector",
        "fused_transform",
        "multi_stream_residual",
        "moe_route_permute",
        "streaming_topk",
    }
)


def _as_optional_path(value: object) -> Path | None:
    if value is None:
        return None
    if isinstance(value, Path):
        return value
    if isinstance(value, str) and value.strip():
        return Path(value)
    raise ValueError(f"expected path string or Path, got {value!r}")


def _as_path_tuple(values: object) -> tuple[Path, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes, Path)) or not isinstance(values, Sequence):
        raise ValueError("expected sequence of paths")
    paths: list[Path] = []
    for item in values:
        if isinstance(item, Path):
            paths.append(item)
        elif isinstance(item, str) and item.strip():
            paths.append(Path(item))
        else:
            raise ValueError(f"expected path entry, got {item!r}")
    return tuple(paths)


def _as_str_tuple(values: object) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError("expected sequence of strings")
    result: list[str] = []
    for item in values:
        if not isinstance(item, str):
            raise ValueError(f"expected string value, got {item!r}")
        result.append(item)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class ResolvedScaffoldRequest:
    """Validated zero-I/O request for `mindie kernel scaffold`."""

    model_config: tuple[Path, ...]
    quant_desc: tuple[Path, ...]
    no_quant_desc: bool
    sku: str
    out: Path
    force: bool
    role: Literal["main", "draft"] | None
    phase: Literal["decode", "prefill"] | None
    tokens: int | None
    context: int | None
    sequences: int | None
    state_dtype: str | None
    state_writes_per_step: int | None
    runtime_spec: Path | None
    trace: Path | None


@dataclass(frozen=True, slots=True)
class ResolvedInitRequest:
    """Validated zero-I/O request for `mindie kernel init`."""

    motif: str
    sku: str
    out: Path
    force: bool
    backend: KernelBackend | None = None


@dataclass(frozen=True, slots=True)
class ResolvedTileSolveRequest:
    """Validated zero-I/O request for `mindie kernel tile-solve`."""

    problem: Path
    top_k: int
    emit_resource_plan: Path | None = None


@dataclass(frozen=True, slots=True)
class ResolvedCheckRequest:
    """Validated zero-I/O request for `mindie kernel check`."""

    elf: Path | None
    entries: tuple[str, ...]
    abi: Path | None
    resources: Path | None


@dataclass(frozen=True, slots=True)
class ResolvedBuildRequest:
    """Validated zero-I/O request for `mindie kernel build`."""

    build_action: Literal["explain_log", "leased_elf", "direct_elf", "shared", "syntax_only", "ablation"]
    read_only: bool
    explain_log: Path | None = None
    source: str | None = None
    kind: Literal["elf", "shared"] = "elf"
    entries: tuple[str, ...] = ()
    abi: str | None = None
    sdk: str | None = None
    output: str | None = None
    mode: BuildMode = BuildMode.RELEASE
    defines: tuple[str, ...] = ()
    includes: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    ablate: tuple[str, ...] = ()
    ablate_all: bool = False
    syntax_only: bool = False
    lease_host: str | None = None
    checkout: str | None = None
    sku: str | None = None
    purpose: BuildPurpose | None = None
    debug_trace: bool = False


@dataclass(frozen=True, slots=True)
class ResolvedVerifyRequest:
    """Validated zero-I/O request for `mindie kernel verify`."""

    target_kind: Literal["bundle", "universal_bench"]
    bundle: Path | None
    universal_bench: Path | None
    bench_mode: BenchMode | None
    timings: Path | None
    physics: Path | None
    tier: SiliconTier
    min_overlap: float
    min_speedup: float
    quality: Path | None
    capture_operations: Path | None
    sanitizer_reports: tuple[Path, ...]
    require_sanitizer: bool
    required_sanitizer_checks: tuple[SanitizerRequiredCheck, ...]
    baseline_trace: Path | None = None
    candidate_trace: Path | None = None
    target_op_pattern: str | None = None
    baseline_steps: int | None = None
    candidate_steps: int | None = None
    require_service_trace: bool = False
    candidate_hit_receipt: Path | None = None
    artifact_sha256: str | None = None
    service_run_id: str | None = None
    service_overlay_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class ResolvedJitRequest:
    """Validated zero-I/O request for `mindie kernel jit`."""

    mode: Literal["run_plan", "dry_run", "probe_capabilities"]
    read_only: bool
    plan: Path | None = None
    out: Path | None = None
    launcher_so: Path | None = None
    benchmark_samples: int = 1
    no_graph_capture: bool = False
    timeout_s: float | None = None


@dataclass(frozen=True, slots=True)
class ResolvedCommFusionRequest:
    """Validated zero-I/O request for `mindie kernel comm-fusion`."""

    mode: Literal["probe_capabilities", "dry_run", "verify_overlap", "bench_2die"]
    read_only: bool
    sku: str | None = None
    offline: bool = False
    plan: Path | None = None
    verify_overlap: Path | None = None
    backend: FabricBackend = FabricBackend.HCOMM
    low_bit_dtype: str | None = "int8"
    num_chunks: int = 8
    chunk_rows: int = 128
    hidden_dim: int = 2048
    ffn_dim: int = 1024
    credit_depth: int = 2
    warmup: int = 2
    iters: int = 7
    timeout_s: int = 75
    out: Path | None = None


@dataclass(frozen=True, slots=True)
class ResolvedOverlayRequest:
    """Validated zero-I/O request for `mindie kernel overlay`."""

    mode: Literal["compose", "verify_receipt"]
    read_only: bool
    base_package: Path | None = None
    layer_specs: tuple[str, ...] = ()
    out: Path | None = None
    force: bool = False
    verify_receipt: Path | None = None
    require_kernels: tuple[str, ...] = ()
    min_hits: int = 1
    run_id: str | None = None
    overlay_sha256: str | None = None
    expect_ranks: tuple[int, ...] | None = None


def resolve_scaffold_request(ns: Namespace) -> ResolvedScaffoldRequest:
    """Validate `mindie kernel scaffold` option combinations without I/O."""
    model_configs = _as_path_tuple(ns.model_config)
    if not model_configs:
        raise ValueError("scaffold requires at least one --model-config")
    quant_desc = _as_path_tuple(ns.quant_desc)
    no_quant_desc = bool(ns.no_quant_desc)
    if no_quant_desc and quant_desc:
        raise ValueError("--no-quant-desc cannot be combined with explicit --quant-desc")
    sku = ns.sku
    if not isinstance(sku, str) or not sku.strip():
        raise ValueError("scaffold requires a non-empty --sku")
    out = _as_optional_path(ns.out)
    if out is None:
        raise ValueError("scaffold requires --out")
    role_raw = ns.role
    role: Literal["main", "draft"] | None
    if role_raw is None:
        role = None
    elif role_raw == "main":
        role = "main"
    elif role_raw == "draft":
        role = "draft"
    else:
        raise ValueError(f"unsupported --role {role_raw!r}")
    phase_raw = ns.phase
    phase: Literal["decode", "prefill"] | None
    if phase_raw is None:
        phase = None
    elif phase_raw == "decode":
        phase = "decode"
    elif phase_raw == "prefill":
        phase = "prefill"
    else:
        raise ValueError(f"unsupported --phase {phase_raw!r}")
    tokens = ns.tokens
    if tokens is not None and (type(tokens) is not int or tokens <= 0):
        raise ValueError("--tokens must be a positive integer")
    context = ns.context
    if context is not None and (type(context) is not int or context < 0):
        raise ValueError("--context must be a non-negative integer")
    sequences = ns.sequences
    if sequences is not None and (type(sequences) is not int or sequences <= 0):
        raise ValueError("--sequences must be a positive integer")
    writes = ns.state_writes_per_step
    if writes is not None and (type(writes) is not int or writes <= 0):
        raise ValueError("--state-writes-per-step must be a positive integer")
    return ResolvedScaffoldRequest(
        model_config=model_configs,
        quant_desc=quant_desc,
        no_quant_desc=no_quant_desc,
        sku=sku.strip(),
        out=out,
        force=bool(ns.force),
        role=role,
        phase=phase,
        tokens=tokens,
        context=context,
        sequences=sequences,
        state_dtype=ns.state_dtype,
        state_writes_per_step=writes,
        runtime_spec=_as_optional_path(ns.runtime_spec),
        trace=_as_optional_path(ns.trace),
    )


def resolve_init_request(ns: Namespace) -> ResolvedInitRequest:
    """Validate `mindie kernel init` option combinations without I/O."""
    motif = ns.motif
    if not isinstance(motif, str) or motif not in _VALID_MOTIFS:
        raise ValueError(f"unsupported --motif {motif!r}")
    sku = ns.sku
    if not isinstance(sku, str) or not sku.strip():
        raise ValueError("init requires a non-empty --sku")
    out = _as_optional_path(ns.out)
    if out is None:
        raise ValueError("init requires --out")
    raw_backend = ns.backend
    backend: KernelBackend | None = None
    if raw_backend is not None:
        backend = KernelBackend(str(raw_backend))
    return ResolvedInitRequest(
        motif=motif,
        sku=sku.strip(),
        out=out,
        force=bool(ns.force),
        backend=backend,
    )


def resolve_tile_solve_request(ns: Namespace) -> ResolvedTileSolveRequest:
    """Validate `mindie kernel tile-solve` option combinations without I/O."""
    problem = _as_optional_path(ns.problem)
    if problem is None:
        raise ValueError("tile-solve requires --problem")
    top_k = ns.top_k
    if type(top_k) is not int or not (1 <= top_k <= 64):
        raise ValueError("--top-k must be an integer in [1, 64]")
    return ResolvedTileSolveRequest(
        problem=problem,
        top_k=top_k,
        emit_resource_plan=_as_optional_path(ns.emit_resource_plan),
    )


def resolve_check_request(ns: Namespace) -> ResolvedCheckRequest:
    """Validate `mindie kernel check` option combinations without I/O."""
    elf = _as_optional_path(ns.elf)
    entries = _as_str_tuple(ns.entry)
    abi = _as_optional_path(ns.abi)
    resources = _as_optional_path(ns.resources)
    if not (elf or resources or abi):
        raise ValueError("supply --resources, --abi or --elf")
    return ResolvedCheckRequest(elf=elf, entries=entries, abi=abi, resources=resources)


def resolve_build_request(ns: Namespace) -> ResolvedBuildRequest:
    """Validate `mindie kernel build` option combinations without I/O or SDK probes."""
    explain_log = _as_optional_path(ns.explain_log)
    source = str(ns.source) if ns.source is not None else None
    if source is not None and not source.strip():
        raise ValueError("--source must not be empty")

    raw_kind = ns.kind
    if raw_kind == "elf":
        kind: Literal["elf", "shared"] = "elf"
    elif raw_kind == "shared":
        kind = "shared"
    else:
        raise ValueError(f"unsupported --kind {raw_kind!r}; expected 'elf' or 'shared'")

    entries = _as_str_tuple(ns.entry)
    abi = str(ns.abi) if ns.abi is not None else None
    sdk = str(ns.sdk) if ns.sdk is not None else None
    output = str(ns.output) if ns.output is not None else None
    mode = BuildMode(ns.mode)
    defines = _as_str_tuple(ns.define)
    includes = _as_str_tuple(ns.include)
    flags = _as_str_tuple(ns.flag)
    ablate = _as_str_tuple(ns.ablate)
    ablate_all = bool(ns.ablate_all)
    syntax_only = bool(ns.syntax_only)
    lease_host = str(ns.lease_host) if ns.lease_host is not None else None
    checkout = str(ns.checkout) if ns.checkout is not None else None
    raw_sku = ns.sku
    sku: str | None = None
    if raw_sku is not None:
        sku = require_canonical_sku(str(raw_sku).strip())
    raw_purpose = ns.purpose
    purpose: BuildPurpose | None = BuildPurpose(str(raw_purpose)) if raw_purpose is not None else None
    debug_trace = bool(vars(ns).get("debug_trace", False))

    for pipe in ablate:
        if pipe not in VALID_ABLATE_PIPES:
            raise ValueError(f"unsupported --ablate pipe {pipe!r}; expected one of {sorted(VALID_ABLATE_PIPES)}")

    if explain_log is not None:
        if source is not None:
            raise ValueError("--explain-log cannot be combined with --source")
        forbidden: list[str] = []
        if kind != "elf":
            forbidden.append("--kind shared")
        if entries:
            forbidden.append("--entry")
        if abi is not None:
            forbidden.append("--abi")
        if sdk is not None:
            forbidden.append("--sdk")
        if output is not None:
            forbidden.append("--output")
        if mode is not BuildMode.RELEASE:
            forbidden.append(f"--mode {mode.value}")
        if defines:
            forbidden.append("--define")
        if includes:
            forbidden.append("--include")
        if flags:
            forbidden.append("--flag")
        if ablate:
            forbidden.append("--ablate")
        if ablate_all:
            forbidden.append("--ablate-all")
        if syntax_only:
            forbidden.append("--syntax-only")
        if lease_host is not None:
            forbidden.append("--lease-host")
        if checkout is not None:
            forbidden.append("--checkout")
        if sku is not None:
            forbidden.append("--sku")
        if purpose is not None:
            forbidden.append("--purpose")
        if debug_trace:
            forbidden.append("--debug-trace")
        if forbidden:
            raise ValueError(
                f"--explain-log is a strict offline read-only compile-log analyzer and cannot be combined with "
                f"{', '.join(forbidden)}"
            )
        return ResolvedBuildRequest(
            build_action="explain_log",
            read_only=True,
            explain_log=explain_log,
        )

    if source is None:
        raise ValueError("build requires either --source (compile) or --explain-log (offline compile-log diagnosis)")
    if source.endswith(".py"):
        raise ValueError(
            "Python DSL source (.py) cannot be passed to `mindie kernel build` (bisheng); "
            "use TileLang/Triton target lowering"
        )

    if debug_trace:
        if mode is BuildMode.SANITIZER:
            raise ValueError("--debug-trace cannot be combined with --mode sanitizer")
        if ablate or ablate_all:
            raise ValueError("--debug-trace cannot be combined with --ablate or --ablate-all")
        if purpose is not None and purpose is not BuildPurpose.DEBUG_TRACE:
            raise ValueError(
                f"--debug-trace cannot be combined with --purpose {purpose.value}; "
                "omit --purpose or pass --purpose debug_trace"
            )
        parsed_defs = parse_unique_build_defines(defines)
        if "MINDIE_DEBUG_TRACE" in parsed_defs:
            if not build_macro_is_enabled(parsed_defs["MINDIE_DEBUG_TRACE"]):
                raise ValueError("--debug-trace conflicts with --define MINDIE_DEBUG_TRACE=0")
        else:
            defines = (*defines, "MINDIE_DEBUG_TRACE=1")
        purpose = BuildPurpose.DEBUG_TRACE

    # Validate arch flag consistency, SKU macros, and BuildPurpose/define rules 1:1 with kernel/build.py (zero I/O).
    validate_sku_arch_and_defines(sku, flags, defines)
    validate_build_purpose_and_defines(
        mode,
        purpose,
        defines,
        flags,
        has_cli_ablation=bool(ablate or ablate_all),
    )

    if bool(lease_host) != bool(checkout):
        raise ValueError("--lease-host and --checkout must be used together")

    if lease_host is not None:
        assert checkout is not None
        if syntax_only or kind != "elf" or ablate or ablate_all:
            raise ValueError("--lease-host currently supports standard Direct-ELF builds only")
        if not entries or abi is None or sdk is None or output is None:
            raise ValueError("leased Direct-ELF build requires --entry, --abi, --sdk, and --output")
        for candidate_path in (source, output, abi, checkout, *includes):
            posix = PurePosixPath(candidate_path)
            if not posix.is_absolute() or ".." in posix.parts:
                raise ValueError("leased build paths must be absolute target paths without '..'")
        return ResolvedBuildRequest(
            build_action="leased_elf",
            read_only=False,
            source=source,
            kind=kind,
            entries=entries,
            abi=abi,
            sdk=sdk,
            output=output,
            mode=mode,
            defines=defines,
            includes=includes,
            flags=flags,
            lease_host=lease_host,
            checkout=checkout,
            sku=sku,
            purpose=purpose,
            debug_trace=debug_trace,
        )

    if syntax_only:
        if kind != "elf" or ablate or ablate_all:
            raise ValueError("--syntax-only cannot be combined with --kind shared, --ablate, or --ablate-all")
        if mode is not BuildMode.RELEASE:
            raise ValueError("--syntax-only cannot be combined with --mode sanitizer")
        return ResolvedBuildRequest(
            build_action="syntax_only",
            read_only=True,
            source=source,
            kind=kind,
            entries=entries,
            abi=abi,
            sdk=sdk,
            output=output,
            mode=mode,
            defines=defines,
            includes=includes,
            flags=flags,
            syntax_only=True,
            sku=sku,
            purpose=purpose,
            debug_trace=debug_trace,
        )

    if output is None:
        raise ValueError("--output is required unless --syntax-only or --explain-log is set")

    if kind == "shared":
        if ablate or ablate_all:
            raise ValueError("--kind shared cannot be combined with --ablate or --ablate-all")
        if entries or abi is not None:
            raise ValueError("--kind shared does not take Direct-ELF --entry or --abi flags")
        return ResolvedBuildRequest(
            build_action="shared",
            read_only=False,
            source=source,
            kind="shared",
            sdk=sdk,
            output=output,
            mode=mode,
            defines=defines,
            includes=includes,
            flags=flags,
            sku=sku,
            purpose=purpose,
            debug_trace=debug_trace,
        )

    if not entries or abi is None:
        raise ValueError("Direct-ELF build requires --entry and --abi (or use --kind shared / --syntax-only)")

    action: Literal["direct_elf", "ablation"] = "ablation" if (ablate or ablate_all) else "direct_elf"
    return ResolvedBuildRequest(
        build_action=action,
        read_only=False,
        source=source,
        kind="elf",
        entries=entries,
        abi=abi,
        sdk=sdk,
        output=output,
        mode=mode,
        defines=defines,
        includes=includes,
        flags=flags,
        ablate=ablate,
        ablate_all=ablate_all,
        sku=sku,
        purpose=purpose,
        debug_trace=debug_trace,
    )


def resolve_verify_request(ns: Namespace) -> ResolvedVerifyRequest:
    """Validate `mindie kernel verify` option combinations without I/O."""
    bundle = _as_optional_path(ns.bundle)
    universal_bench = _as_optional_path(ns.universal_bench)
    if bundle is not None and universal_bench is not None:
        raise ValueError("specify either --bundle or --universal-bench, not both")
    if bundle is None and universal_bench is None:
        raise ValueError("verify requires --bundle (Direct-ELF) or --universal-bench (format-agnostic receipt)")

    tier = SiliconTier(ns.tier)
    min_overlap = float(ns.min_overlap)
    if not math.isfinite(min_overlap) or not (0.0 < min_overlap <= 1.0):
        raise ValueError("--min-overlap must be finite and lie in (0, 1]")
    min_speedup = float(ns.min_speedup)
    if not math.isfinite(min_speedup) or min_speedup <= 0.0:
        raise ValueError("--min-speedup must be finite and positive")

    sanitizer_reports = _as_path_tuple(ns.sanitizer_report)
    raw_req_specs = _as_str_tuple(ns.require_sanitizer_check)
    parsed_checks: list[SanitizerRequiredCheck] = []
    seen_keys: set[tuple[str, str, str, str, str]] = set()
    for spec in raw_req_specs:
        parsed = SanitizerRequiredCheck.parse_spec(spec)
        if parsed.key in seen_keys:
            raise ValueError(f"duplicate --require-sanitizer-check entry: {spec!r}")
        seen_keys.add(parsed.key)
        parsed_checks.append(parsed)
    require_sanitizer = bool(ns.require_sanitizer) or bool(parsed_checks)

    bench_mode_raw = ns.bench_mode
    timings = _as_optional_path(ns.timings)
    physics = _as_optional_path(ns.physics)
    quality = _as_optional_path(ns.quality)
    capture_operations = _as_optional_path(ns.capture_operations)

    baseline_trace = _as_optional_path(ns.baseline_trace)
    candidate_trace = _as_optional_path(ns.candidate_trace)
    target_op_pattern = ns.target_op_pattern
    baseline_steps = ns.baseline_steps
    candidate_steps = ns.candidate_steps
    require_service_trace = bool(ns.require_service_trace)
    candidate_hit_receipt = _as_optional_path(ns.candidate_hit_receipt)
    artifact_sha256 = ns.artifact_sha256
    service_run_id = ns.service_run_id
    service_overlay_sha256 = ns.service_overlay_sha256

    if universal_bench is not None:
        incompatible: list[str] = []
        if bench_mode_raw is not None:
            incompatible.append("--bench-mode")
        if timings is not None:
            incompatible.append("--timings")
        if incompatible:
            raise ValueError(
                f"flags {', '.join(incompatible)} apply to Direct-ELF --bundle verification only, "
                "not --universal-bench"
            )
        if (baseline_trace is None) != (candidate_trace is None):
            raise ValueError("--baseline-trace and --candidate-trace must be supplied together")
        if target_op_pattern is not None and baseline_trace is None:
            raise ValueError("--target-op-pattern requires --baseline-trace and --candidate-trace")
        if (baseline_steps is not None or candidate_steps is not None) and baseline_trace is None:
            raise ValueError("--baseline-steps and --candidate-steps require --baseline-trace and --candidate-trace")
        if baseline_steps is not None and (type(baseline_steps) is not int or baseline_steps <= 0):
            raise ValueError("--baseline-steps must be a positive integer")
        if candidate_steps is not None and (type(candidate_steps) is not int or candidate_steps <= 0):
            raise ValueError("--candidate-steps must be a positive integer")
        if (
            candidate_hit_receipt is not None
            or artifact_sha256 is not None
            or service_run_id is not None
            or service_overlay_sha256 is not None
        ) and baseline_trace is None:
            raise ValueError(
                "--candidate-hit-receipt, --artifact-sha256, --service-run-id, and --service-overlay-sha256 "
                "require --baseline-trace and --candidate-trace"
            )
        if (service_run_id is not None or service_overlay_sha256 is not None) and candidate_hit_receipt is None:
            raise ValueError("--service-run-id and --service-overlay-sha256 require --candidate-hit-receipt")
        if artifact_sha256 is not None:
            require_sha256(str(artifact_sha256))
        if service_overlay_sha256 is not None:
            require_sha256(str(service_overlay_sha256))
        return ResolvedVerifyRequest(
            target_kind="universal_bench",
            bundle=None,
            universal_bench=universal_bench,
            bench_mode=None,
            timings=None,
            physics=physics,
            tier=tier,
            min_overlap=min_overlap,
            min_speedup=min_speedup,
            quality=quality,
            capture_operations=capture_operations,
            sanitizer_reports=sanitizer_reports,
            require_sanitizer=require_sanitizer,
            required_sanitizer_checks=tuple(parsed_checks),
            baseline_trace=baseline_trace,
            candidate_trace=candidate_trace,
            target_op_pattern=target_op_pattern,
            baseline_steps=baseline_steps,
            candidate_steps=candidate_steps,
            require_service_trace=require_service_trace,
            candidate_hit_receipt=candidate_hit_receipt,
            artifact_sha256=artifact_sha256,
            service_run_id=service_run_id,
            service_overlay_sha256=service_overlay_sha256,
        )

    assert bundle is not None
    if (
        baseline_trace is not None
        or candidate_trace is not None
        or target_op_pattern is not None
        or baseline_steps is not None
        or candidate_steps is not None
        or require_service_trace
        or candidate_hit_receipt is not None
        or artifact_sha256 is not None
        or service_run_id is not None
        or service_overlay_sha256 is not None
    ):
        raise ValueError(
            "--baseline-trace, --candidate-trace, --target-op-pattern, --baseline-steps, --candidate-steps, "
            "--candidate-hit-receipt, --artifact-sha256, --service-run-id, --service-overlay-sha256, "
            "and --require-service-trace apply to --universal-bench verification only, not Direct-ELF --bundle"
        )
    bench_mode = BenchMode(bench_mode_raw or "profile")
    if (bench_mode is BenchMode.PROFILE) != (timings is None):
        raise ValueError("steady and flush require separate --timings. Profile accepts no timings")
    return ResolvedVerifyRequest(
        target_kind="bundle",
        bundle=bundle,
        universal_bench=None,
        bench_mode=bench_mode,
        timings=timings,
        physics=physics,
        tier=tier,
        min_overlap=min_overlap,
        min_speedup=min_speedup,
        quality=quality,
        capture_operations=capture_operations,
        sanitizer_reports=sanitizer_reports,
        require_sanitizer=require_sanitizer,
        required_sanitizer_checks=tuple(parsed_checks),
    )


def resolve_overlay_request(ns: Namespace) -> ResolvedOverlayRequest:
    """Validate `mindie kernel overlay` option combinations without I/O."""
    base_package = _as_optional_path(ns.base_package)
    layer_specs = _as_str_tuple(ns.layer)
    out = _as_optional_path(ns.out)
    force = bool(ns.force)
    verify_receipt = _as_optional_path(ns.verify_receipt)
    require_kernels = _as_str_tuple(ns.require_kernel)
    min_hits = int(ns.min_hits)
    if min_hits < 1:
        raise ValueError("--min-hits must be a positive integer (>= 1)")
    run_id = ns.run_id
    overlay_sha256 = ns.overlay_sha256
    if overlay_sha256 is not None:
        require_sha256(str(overlay_sha256))
    raw_ranks = ns.expect_rank or ()
    expect_ranks = tuple(int(r) for r in raw_ranks) if raw_ranks else None

    if verify_receipt is not None:
        if base_package is not None or layer_specs or out is not None or force:
            raise ValueError(
                "--verify-receipt cannot be combined with --base-package, --layer, --out, or --force"
            )
        if not require_kernels:
            raise ValueError("--verify-receipt requires at least one --require-kernel")
        return ResolvedOverlayRequest(
            mode="verify_receipt",
            read_only=True,
            verify_receipt=verify_receipt,
            require_kernels=require_kernels,
            min_hits=min_hits,
            run_id=run_id,
            overlay_sha256=overlay_sha256,
            expect_ranks=expect_ranks,
        )

    if require_kernels or run_id is not None or overlay_sha256 is not None or expect_ranks is not None:
        raise ValueError(
            "--require-kernel, --run-id, --overlay-sha256, and --expect-rank require --verify-receipt"
        )
    if base_package is None or out is None or not layer_specs:
        raise ValueError("overlay composition requires --base-package, --out, and at least one --layer ID:REL=SRC")
    for raw in layer_specs:
        layer_id, sep1, rest = raw.partition(":")
        rel_path, sep2, src_str = rest.partition("=")
        if not sep1 or not sep2 or not layer_id.strip() or not rel_path.strip() or not src_str.strip():
            raise ValueError(f"invalid --layer format {raw!r}; expected LAYER_ID:REL_PATH=SOURCE_FILE")
    return ResolvedOverlayRequest(
        mode="compose",
        read_only=False,
        base_package=base_package,
        layer_specs=layer_specs,
        out=out,
        force=force,
    )


def resolve_jit_request(ns: Namespace) -> ResolvedJitRequest:
    """Validate `mindie kernel jit` option combinations without I/O or SDK probes."""
    plan = _as_optional_path(ns.plan)
    probe = bool(ns.probe_capabilities)
    out = _as_optional_path(ns.out)
    launcher_so = _as_optional_path(ns.launcher_so)
    dry_run = bool(ns.dry_run)
    no_graph_capture = bool(ns.no_graph_capture)
    samples_raw = ns.benchmark_samples
    timeout_raw = ns.timeout

    if probe and plan is not None:
        raise ValueError("--probe-capabilities cannot be combined with --plan")
    if not probe and plan is None:
        raise ValueError("jit requires either --plan PATH or --probe-capabilities")

    if probe:
        forbidden: list[str] = []
        if dry_run:
            forbidden.append("--dry-run")
        if no_graph_capture:
            forbidden.append("--no-graph-capture")
        if samples_raw is not None:
            forbidden.append("--benchmark-samples")
        if timeout_raw is not None:
            forbidden.append("--timeout")
        if forbidden:
            raise ValueError(
                f"--probe-capabilities is a strict read-only target capability probe and cannot be combined with "
                f"{', '.join(forbidden)}"
            )
        return ResolvedJitRequest(
            mode="probe_capabilities",
            read_only=True,
            plan=None,
            out=out,
            launcher_so=launcher_so,
            benchmark_samples=1,
            no_graph_capture=False,
            timeout_s=None,
        )

    assert plan is not None
    samples = 1
    if samples_raw is not None:
        if type(samples_raw) is not int or samples_raw < 1:
            raise ValueError("--benchmark-samples must be a positive integer (>= 1)")
        samples = samples_raw

    timeout_s: float | None = None
    if timeout_raw is not None:
        if isinstance(timeout_raw, bool) or not isinstance(timeout_raw, (int, float)):
            raise ValueError("--timeout must be a finite number in (0, 600]")
        timeout_val = float(timeout_raw)
        if not math.isfinite(timeout_val) or not (0.0 < timeout_val <= 600.0):
            raise ValueError("--timeout must be finite and lie in (0, 600]")
        timeout_s = timeout_val

    if dry_run:
        if samples_raw is not None:
            raise ValueError("--dry-run cannot be combined with --benchmark-samples")
        if no_graph_capture:
            raise ValueError("--dry-run cannot be combined with --no-graph-capture")
        if launcher_so is not None:
            raise ValueError("--dry-run cannot be combined with --launcher-so")
        return ResolvedJitRequest(
            mode="dry_run",
            read_only=True,
            plan=plan,
            out=out,
            launcher_so=None,
            benchmark_samples=1,
            no_graph_capture=False,
            timeout_s=timeout_s,
        )

    return ResolvedJitRequest(
        mode="run_plan",
        read_only=False,
        plan=plan,
        out=out,
        launcher_so=launcher_so,
        benchmark_samples=samples,
        no_graph_capture=no_graph_capture,
        timeout_s=timeout_s,
    )


def resolve_comm_fusion_request(ns: Namespace) -> ResolvedCommFusionRequest:
    """Validate `mindie kernel comm-fusion` option combinations without I/O or NPU probes."""
    probe = bool(ns.probe_capabilities)
    offline = bool(ns.offline)
    plan = _as_optional_path(ns.plan)
    dry_run = bool(ns.dry_run)
    verify_overlap = _as_optional_path(ns.verify_overlap)
    bench_2die = bool(ns.bench_2die)
    sku_raw = ns.sku
    sku: str | None = None
    if sku_raw is not None:
        sku = require_canonical_sku(str(sku_raw))
    backend = FabricBackend(str(ns.backend))
    low_bit_raw = str(ns.low_bit_dtype)
    low_bit_dtype: str | None = None if low_bit_raw == "none" else low_bit_raw
    out = _as_optional_path(ns.out)

    selected_modes = sum((int(probe), int(plan is not None), int(verify_overlap is not None), int(bench_2die)))
    if selected_modes != 1:
        raise ValueError(
            "comm-fusion requires exactly one mode: --probe-capabilities, --plan PATH --dry-run, "
            "--verify-overlap PATH, or --bench-2die"
        )

    if offline and not probe:
        raise ValueError("--offline is only valid together with --probe-capabilities")
    if dry_run and plan is None:
        raise ValueError("--dry-run requires --plan PATH")

    if probe:
        if offline and sku is None:
            raise ValueError("--probe-capabilities --offline requires an explicit canonical --sku")
        return ResolvedCommFusionRequest(
            mode="probe_capabilities",
            read_only=(out is None),
            sku=sku,
            offline=offline,
            out=out,
        )

    if plan is not None:
        if not dry_run:
            raise ValueError("--plan currently requires --dry-run (use --bench-2die for live 2-die execution)")
        return ResolvedCommFusionRequest(
            mode="dry_run",
            read_only=(out is None),
            sku=sku,
            plan=plan,
            out=out,
        )

    if verify_overlap is not None:
        if sku is not None:
            raise ValueError("--sku cannot be combined with --verify-overlap")
        return ResolvedCommFusionRequest(
            mode="verify_overlap",
            read_only=(out is None),
            verify_overlap=verify_overlap,
            out=out,
        )

    # bench_2die mode
    for flag, val, min_v in (
        ("--num-chunks", ns.num_chunks, 2),
        ("--chunk-rows", ns.chunk_rows, 1),
        ("--hidden-dim", ns.hidden_dim, 16),
        ("--ffn-dim", ns.ffn_dim, 16),
        ("--credit-depth", ns.credit_depth, 2),
        ("--warmup", ns.warmup, 0),
        ("--iters", ns.iters, 1),
        ("--timeout", ns.timeout, 10),
    ):
        if type(val) is not int or val < min_v:
            raise ValueError(f"{flag} must be an integer >= {min_v}, got {val!r}")
    if ns.timeout > 600:
        raise ValueError(f"--timeout must be <= 600, got {ns.timeout!r}")

    return ResolvedCommFusionRequest(
        mode="bench_2die",
        read_only=False,
        sku=sku,
        backend=backend,
        low_bit_dtype=low_bit_dtype,
        num_chunks=int(ns.num_chunks),
        chunk_rows=int(ns.chunk_rows),
        hidden_dim=int(ns.hidden_dim),
        ffn_dim=int(ns.ffn_dim),
        credit_depth=int(ns.credit_depth),
        warmup=int(ns.warmup),
        iters=int(ns.iters),
        timeout_s=int(ns.timeout),
        out=out,
    )


KERNEL_COMBO_VALIDATORS: dict[tuple[str, ...], Callable[[Namespace], object]] = {
    ("kernel", "scaffold"): resolve_scaffold_request,
    ("kernel", "init"): resolve_init_request,
    ("kernel", "tile-solve"): resolve_tile_solve_request,
    ("kernel", "check"): resolve_check_request,
    ("kernel", "build"): resolve_build_request,
    ("kernel", "jit"): resolve_jit_request,
    ("kernel", "comm-fusion"): resolve_comm_fusion_request,
    ("kernel", "verify"): resolve_verify_request,
    ("kernel", "overlay"): resolve_overlay_request,
}


def resolve_kernel_request(ns: Namespace) -> object:
    """Dispatch any parsed `mindie kernel <action>` Namespace to its pure validator."""
    action = ns.action
    if not isinstance(action, str) or ("kernel", action) not in KERNEL_COMBO_VALIDATORS:
        raise ValueError(f"unsupported kernel action: {action!r}")
    return KERNEL_COMBO_VALIDATORS[("kernel", action)](ns)
