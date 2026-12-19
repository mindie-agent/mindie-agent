#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""4D Mechanical Surface Alignment Gate: Code <-> Interface <-> Docs <-> Skills/Guides/9 Plugins.

[Role]
  Mechanically verify alignment across four surfaces with zero side effects:
  1. Real root & leaf argparse parser factories (zero SDK probe, zero mkdir,
     zero ledger open, zero device access) + public schema & export parity.
  2. Bilingual CLI docs (``docs/cli-and-mcp.md`` & ``docs/cli-and-mcp.en.md``):
     exact 1:1 H2 parity, internal anchors, canonical subcommand tables, and
     executable + reference command validation.
  3. Skills (``skills/**/SKILL.md``) and all 6 guides (``mindie_agent/_guides/*.md``):
     line continuations, quotes, repeated flags, ``--flag=-lineinfo``, ``--``
     tail args, shared pure arg-combo validators (e.g. rejecting ``--kind shared
     --ablate-all``), zero silent skips, and anti-hardcoding guard.
  4. All 9 host plugins via ``compile_all_plugins(..., check_only=True)`` while
     preserving host-specific assertions (never demanding cross-host identity).

[Timeouts & Locks] Pure read-only static & in-process parser inspection (< 3s).
[Side-Effect Policy] Strictly read-only (parser discovery runs in isolated temp env
  and asserts zero disk mutations).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import os
import re
import shlex
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from string import Template
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

_FENCE_RE = re.compile(r"(^|\n)```([a-zA-Z0-9_-]*)\n(.*?)\n```(?=\n|$)", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_H2_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
_ANCHOR_LINK_RE = re.compile(r"(?<!\!)\[[^\]]+\]\(#([^)]+)\)")
_CMD_PREFIX_RE = re.compile(r"^(?:mindie-agent|mindie)(?:\s+|$)")
_BRACE_CHOICE_RE = re.compile(r"^\{([A-Za-z0-9_.,-]+)\}$")
_PLACEHOLDER_TOKEN_RE = re.compile(r"^(?:<[^>\s]+>|\[[^\]]+\]|\.\.\.|\{[^}]+\})$")
_SHELL_REDIR_RE = re.compile(r"\s+(?:[0-9]*>>?)\s+(?:\"[^\"]*\"|'[^']*'|\S+)\s*$")
_TABLE_SUBCMD_TOKEN_RE = re.compile(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)*\b")

# Typed placeholder substitutions so argparse type=int / type=float / Path parse cleanly without shell execution.
_TYPED_PLACEHOLDERS: dict[str, str] = {
    "TRACE_DIR": "/trace",
    "trace": "/trace",
    "TIMINGS_DIR": "/timings",
    "timings": "/timings",
    "OUT": "/out",
    "out": "/out",
    "ORDERS": "/orders",
    "orders": "/orders",
    "SRC": "/work/kernel.asc",
    "LOG": "/work/fault.log",
    "plog": "/work/fault.log",
    "BIN": "/work/kernel.so",
    "bin": "/work/kernel.so",
    "ABLATION": "/work/ablation.json",
    "BIU_DB": "/work/biu_perf.db",
    "db": "/work/trace.db",
    "BENCH": "/work/bench.py",
    "bench": "/work/bench.py",
    "BENCH_JSON": "/work/universal_bench.json",
    "bench_json": "/work/universal_bench.json",
    "CAPTURE_OPS": "/work/capture_ops.json",
    "ELF": "/work/kernel.elf",
    "ENTRY": "kernel_main",
    "entry": "kernel_main",
    "ABI": "/work/abi.json",
    "abi": "/work/abi.json",
    "BUNDLE": "/work/bundle",
    "bundle": "/work/bundle",
    "TIMINGS": "/work/timings.json",
    "PHYSICS": "/work/physics.json",
    "BASE_PKG": "/work/base_pkg",
    "base_pkg": "/work/base_pkg",
    "LAYER_SPEC": "moe:ops/moe.py=/work/patch.py",
    "patch": "/work/patch.py",
    "overlay_dir": "/work/overlay",
    "RECEIPT": "/work/hits.json",
    "receipt": "/work/receipt.json",
    "report": "/work/report.json",
    "KERNEL_ID": "mega_moe",
    "kernel_id": "mega_moe",
    "RUN_ID": "run_001",
    "run_id": "run_001",
    "SHA": "a" * 64,
    "source_digest": "sha256:" + "a" * 64,
    "BEGIN_NS": "5000",
    "begin_ns": "5000",
    "END_NS": "8000",
    "end_ns": "8000",
    "KERNEL": "MatMulV2",
    "kernel": "MatMulV2",
    "KERNEL_CSV": "/trace/kernel_details.csv",
    "kernel_csv": "/trace/kernel_details.csv",
    "BASE_CSV": "/trace/base_kernel_details.csv",
    "CAND_CSV": "/trace/cand_kernel_details.csv",
    "OP_REGEX": "mega_moe",
    "MODEL_DIR": "/model",
    "model": "/model",
    "SLIM_DIR": "/slim_model",
    "MODEL": "qwen3-8b",
    "SKU": "Ascend910_9362",
    "SKU_HINT": "a3",
    "MODEL_HINT": "qwen",
    "RUNTIME_SPEC": "/work/runtime_spec.json",
    "CARDS": "8",
    "PROMPT_TOK": "1024",
    "OUT_TOK": "128",
    "TPOT_SLO": "50.0",
    "TP": "2",
    "DP": "4",
    "EP": "8",
    "PP": "1",
    "QUANT": "w8a8",
    "BATCH": "16",
    "CTX": "1024",
    "K": "4",
    "PID": "12345",
    "CODE": "EZ9999",
    "slots": "2",
    "devices": "2,3",
    "seconds": "600",
    "ratio": "1.02",
    "hbm": "40960",
    "p": "4",
    "d": "4",
    "host": "a3-dev",
    "hosts": "a3-dev,a3-dev-2",
    "data_host": "a3-dev",
    "cpu_host": "cpu-host",
    "cname": "task-box",
    "WORK_DIR": "/work",
    "starter": "/work/starter",
    "launch": "/work/launch.sh",
    "build": "/work/build.sh",
    "replay": "/work/replay.sh",
    "lease_id": "lease_001",
    "log_a": "/work/a.jsonl",
    "log_b": "/work/b.jsonl",
    "before": "/work/before.json",
    "after": "/work/after.json",
    "qa_before": "/work/qa_before.jsonl",
    "qa_after": "/work/qa_after.jsonl",
    "labels": "/work/labels.jsonl",
    "comparison": "/work/comparison.json",
    "kind": "decode",
    "requests": "/work/requests.jsonl",
    "raw": "/work/raw_capture",
    "url": "http://127.0.0.1:8000",
    "control": "/work/control.json",
    "plan": "plan_001",
    "plan_file": "/work/plan.json",
    "store": "/work/store",
    "calls": "/work/calls.json",
    "rows": "/work/rows.json",
    "query": "SELECT 1",
    "catalog": "/work/catalog",
    "manifest": "/work/manifest.json",
    "key": "cfg_baseline",
    "campaign": "decode",
    "goal": "optimize decode",
    "metric": "tokens_per_s",
    "unit": "tok/s",
    "repo": "/work/repo",
    "hypothesis": "fuse epilogue",
    "exp_id": "exp_001",
    "evidence": "/work/evidence.json",
    "node": "n1",
    "island": "kernel",
    "hyp": "fuse epilogue",
    "premise": "hbm_bound",
    "mname": "tokens_per_s",
    "munit": "tok/s",
    "wtag": "decode_bs16",
    "fact": "measured compute bound",
    "review": "converged",
    "CYCLE_RING": "/work/cycle_ring.bin",
    "CYCLE_META": "/work/cycle_meta.json",
    "NPU_REP": "/work/op.npu-rep",
    "REP": "/work/op.npu-rep",
    "rep": "/work/op.npu-rep",
    "problem": "/work/tile_problem.json",
    "PROBLEM": "/work/tile_problem.json",
    "PLAN": "/work/plan.json",
    "TRACE": "/work/overlap_trace.json",
    "LAUNCHER_SO": "/work/libmindie_acl_elf.so",
    "WORKER_ID": "worker-0",
    "elf_starter": "/work/elf_starter",
    "tilelang_starter": "/work/tilelang_starter",
    "five_pipe_src": "/work/five_pipe_kernel.asc",
    "compile_log": "/work/compile.log",
    "spec": "/work/spec.json",
    "idem": "idem-001",
    "contrast_id": "fc-001",
    "baseline_exp_id": "exp_000",
    "launch_sha": "a" * 64,
    "workload_digest": "b" * 64,
    "overlay_sha": "c" * 64,
    "artifact_sha": "a" * 64,
    "ARTIFACT_SHA": "a" * 64,
    "release_artifact_sha": "a" * 64,
    "RELEASE_ARTIFACT_SHA": "a" * 64,
    "source_sha": "b" * 64,
    "SOURCE_SHA": "b" * 64,
    "headers_sha": "c" * 64,
    "HEADERS_SHA": "c" * 64,
    "gen_params_sha": "d" * 64,
    "GEN_PARAMS_SHA": "d" * 64,
    "abi_sha": "e" * 64,
    "ABI_SHA": "e" * 64,
    "toolchain": "cann-9.3.0-bisheng",
    "TOOLCHAIN": "cann-9.3.0-bisheng",
    "layout_policy": "fp16_nd_strict",
    "LAYOUT_POLICY": "fp16_nd_strict",
    "variant": "candidate",
    "VARIANT": "candidate",
    "case_id": "default",
    "CASE_ID": "default",
}

SURFACE_INVENTORY_SCHEMA = "mindie-surface-inventory/1"

# Nested subcommand groups whose every leaf MUST be individually documented in both bilingual CLI docs.
_REQUIRED_DOC_NESTED_FAMILIES: tuple[tuple[str, ...], ...] = (
    ("exp", "factor-contrast"),
    ("exp", "journal"),
    ("exp", "task"),
    ("remote", "auth"),
    ("remote", "artifact"),
)

# Nested subcommand groups whose every leaf MUST ALSO appear in operational guides, canonical SKILL.md, and all 9 hosts.
_REQUIRED_OPERATIONAL_NESTED_FAMILIES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("exp", "factor-contrast"), "verify.md"),
)

# Canonical operational / evidence-contract flags anchored to their real command path and owning guide.
_REQUIRED_OPERATIONAL_FLAGS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("kernel", "build"), "--debug-trace", "stack.md"),
    (("kernel", "comm-fusion"), "--bench-2die", "stack.md"),
    (("kernel", "comm-fusion"), "--verify-overlap", "stack.md"),
    (("kernel", "comm-fusion"), "--low-bit-dtype", "stack.md"),
    (("kernel", "comm-fusion"), "--credit-depth", "stack.md"),
    (("kernel", "jit"), "--launcher-so", "stack.md"),
    (("kernel", "jit"), "--no-graph-capture", "stack.md"),
    (("kernel", "verify"), "--sanitizer-report", "replay.md"),
    (("kernel", "verify"), "--require-sanitizer-check", "replay.md"),
    (("dbg", "sanitize"), "--expected-calls", "replay.md"),
    (("dbg", "sanitize"), "--worker-id", "replay.md"),
    (("profiler", "op-pipe"), "--collect", "profile.md"),
    (("profiler", "op-pipe"), "--cycle-meta", "profile.md"),
    (("exp", "record"), "--build-purpose", "verify.md"),
    (("exp", "record"), "--experiment-class", "verify.md"),
    (("exp", "factor-contrast", "record"), "--expected-journal-rev", "verify.md"),
    (("exp", "promote"), "--require-serving-acceptance", "verify.md"),
    (("exp", "promote"), "--promotion-scope", "verify.md"),
    (("exp", "promote"), "--baseline", "verify.md"),
    (("exp", "promote"), "--baseline-exp-id", "verify.md"),
    (("exp", "promote"), "--launch-cmd-sha256", "verify.md"),
    (("exp", "promote"), "--workload-digest", "verify.md"),
    (("exp", "promote"), "--overlay-sha256", "verify.md"),
    (("exp", "promote"), "--evidence-rev", "verify.md"),
)

# Global parser options excluded from per-command flag coverage tables (documented globally on every command).
_GLOBAL_IGNORED_FLAGS: frozenset[str] = frozenset({"--json", "--schema", "--help"})

# Mandatory identity fields enforced by kernel_bridge._validate_sanitizer_identity for strict verification.
_MANDATORY_SANITIZER_PRODUCER_FLAGS: tuple[str, ...] = (
    "--variant",
    "--entry",
    "--target-kernel",
    "--case-id",
    "--worker-id",
    "--run-id",
    "--sku",
    "--binary",
    "--execution-mode",
    "--artifact-sha256",
    "--source-sha256",
    "--headers-sha256",
    "--gen-params-sha256",
    "--abi-sha256",
    "--toolchain",
    "--numeric-layout-policy",
)

# Command paths whose complete argparse flag sets MUST be documented command-scoped in BOTH bilingual CLI references.
_EXPLICIT_COMMAND_SCOPED_DOC_TARGETS: frozenset[tuple[str, ...]] = frozenset(
    {
        ("dbg", "exception"),
        ("dbg", "sanitize"),
        ("profiler", "op-pipe"),
        ("exp", "record"),
        ("exp", "promote"),
    }
)


def get_command_scoped_doc_targets(
    discovered: Mapping[tuple[str, ...], DiscoveredCommand],
) -> tuple[tuple[str, ...], ...]:
    """Automatically derive all leaf commands across the audited parser modules (kernel, comm, jit, dbg, exp, op-pipe)."""
    targets: list[tuple[str, ...]] = []
    for path in sorted(discovered):
        node = discovered[path]
        if node.subcommands:
            continue
        if (
            (len(path) >= 2 and path[0] == "kernel")
            or (len(path) >= 3 and path[:2] == ("exp", "factor-contrast"))
            or path in _EXPLICIT_COMMAND_SCOPED_DOC_TARGETS
        ):
            targets.append(path)
    return tuple(targets)


_FLAG_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])--[a-z][a-z0-9-]*(?![A-Za-z0-9_-])")
_CMD_TABLE_KEY_RE = re.compile(r"`(?:mindie-agent|mindie)\s+([a-z0-9-]+(?:\s+[a-z0-9-]+)+)`")


def _extract_command_scoped_doc_flags(
    doc_text: str,
    discovered: Mapping[tuple[str, ...], DiscoveredCommand],
    alias_map: Mapping[str, str],
) -> tuple[dict[tuple[str, ...], set[str]], dict[tuple[str, ...], set[str]]]:
    """Extract flags documented within spans explicitly scoped to each exact command path.

    Returns ``(all_scoped_flags_by_cmd, table_row_flags_by_cmd)`` where:
    - ``all_scoped_flags_by_cmd`` unions flags from command-scoped Markdown reference table rows AND
      from extracted CLI snippets whose resolved command path equals ``cmd_path``.
    - ``table_row_flags_by_cmd`` contains only flags explicitly listed in command-scoped table rows so
      stale/non-existent flags in reference tables can also be vetoed bidirectionally.
    """
    scoped: dict[tuple[str, ...], set[str]] = {}
    table_only: dict[tuple[str, ...], set[str]] = {}

    # 1. Command-scoped Markdown reference table rows: `| `mindie <cmd path>` | `--flag1`, `--flag2` | ... |`
    for line in doc_text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip().replace(r"\|", "|") for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if len(cells) < 2:
            continue
        m = _CMD_TABLE_KEY_RE.search(cells[0])
        if m is None:
            continue
        raw_tokens = m.group(1).split()
        norm_argv = _normalize_aliases(["mindie", *raw_tokens], alias_map)[1:]
        node_path, rem = _resolve_command_node(norm_argv, discovered)
        if node_path is None or rem:
            continue
        row_flags: set[str] = set()
        for cell in cells[1:]:
            for code_span in _INLINE_CODE_RE.findall(cell):
                row_flags.update(_FLAG_TOKEN_RE.findall(code_span))
        if row_flags:
            scoped.setdefault(node_path, set()).update(row_flags)
            table_only.setdefault(node_path, set()).update(row_flags)

    # 2. Extracted CLI snippets (fenced + inline) resolved to their exact leaf command path.
    for _lineno, raw_cmd, _from_fence in _extract_markdown_commands(doc_text):
        cleaned = _strip_shell_redirection(raw_cmd)
        try:
            tokens = shlex.split(cleaned)
        except ValueError:
            continue
        if len(tokens) < 2 or tokens[0] not in {"mindie", "mindie-agent"}:
            continue
        norm_tokens = _normalize_aliases(tokens, alias_map)[1:]
        node_path, remaining = _resolve_command_node(norm_tokens, discovered)
        if node_path is None:
            continue
        sep = remaining.index("--") if "--" in remaining else len(remaining)
        snippet_flags: set[str] = set()
        for tok in remaining[:sep]:
            stripped = tok.strip("[]")
            if stripped.startswith("--"):
                flag_name = stripped.split("=", 1)[0]
                if _FLAG_TOKEN_RE.fullmatch(flag_name):
                    snippet_flags.add(flag_name)
        if snippet_flags:
            scoped.setdefault(node_path, set()).update(snippet_flags)

    return scoped, table_only


def check_command_scoped_doc_flag_coverage(
    root: Path,
    discovered: Mapping[tuple[str, ...], DiscoveredCommand],
    alias_map: Mapping[str, str],
) -> list[str]:
    """R2-30: Mechanically verify complete command-scoped per-parser flag coverage in BOTH bilingual CLI docs."""
    violations: list[str] = []
    targets = get_command_scoped_doc_targets(discovered)
    for rel_doc in ("docs/cli-and-mcp.md", "docs/cli-and-mcp.en.md"):
        doc_path = root / rel_doc
        if not doc_path.is_file():
            violations.append(f"{rel_doc}: missing bilingual CLI reference for command-scoped flag coverage")
            continue
        doc_text = doc_path.read_text(encoding="utf-8")
        scoped_by_cmd, table_by_cmd = _extract_command_scoped_doc_flags(doc_text, discovered, alias_map)
        for cmd_path in targets:
            node = discovered[cmd_path]
            cmd_key = " ".join(cmd_path)
            expected_long = {f for f in node.flags if f.startswith("--") and f not in _GLOBAL_IGNORED_FLAGS}
            documented = scoped_by_cmd.get(cmd_path, set())
            missing = sorted(expected_long - documented)
            if missing:
                violations.append(
                    f"{rel_doc}: command `{cmd_key}` missing parser flag(s) in command-scoped documentation: {missing}"
                )
            table_flags = table_by_cmd.get(cmd_path, set())
            stale = sorted(table_flags - set(node.flags) - _GLOBAL_IGNORED_FLAGS)
            if stale:
                violations.append(
                    f"{rel_doc}: command `{cmd_key}` lists stale/non-existent flag(s) in flag table: {stale}"
                )
    return violations


def _parse_snippet_namespace(
    raw_cmd: str,
    discovered: Mapping[tuple[str, ...], DiscoveredCommand],
    alias_map: Mapping[str, str],
) -> tuple[tuple[str, ...] | None, argparse.Namespace | None, set[str]]:
    """Parse an extracted CLI snippet with typed placeholder substitution and return `(path, ns, explicit_flags)`."""
    cleaned = _strip_shell_redirection(raw_cmd)
    substituted = Template(cleaned).safe_substitute(_TYPED_PLACEHOLDERS)
    try:
        sub_argv = shlex.split(substituted)
    except ValueError:
        return None, None, set()
    if len(sub_argv) < 2 or sub_argv[0] not in {"mindie", "mindie-agent"}:
        return None, None, set()
    norm_argv = _normalize_aliases(sub_argv, alias_map)[1:]
    node_path, remaining = _resolve_command_node(norm_argv, discovered)
    if not node_path or node_path not in discovered:
        return None, None, set()
    sep = remaining.index("--") if "--" in remaining else len(remaining)
    explicit_flags = {
        tok.strip("[]").split("=", 1)[0]
        for tok in remaining[:sep]
        if tok.strip("[]").startswith("--")
    }
    if any(tok.startswith(("<", "[")) or tok in {"...", "|"} for tok in remaining[:sep]):
        return node_path, None, explicit_flags
    node = discovered[node_path]
    err_buf = io.StringIO()
    out_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            ns = node.parser.parse_args(remaining)
    except (SystemExit, Exception):
        return node_path, None, explicit_flags
    return node_path, ns, explicit_flags


def check_example_contracts(
    root: Path,
    discovered: Mapping[tuple[str, ...], DiscoveredCommand],
    alias_map: Mapping[str, str],
) -> list[str]:
    """R2-30: Validate conditional execution requirements and producer/consumer identity contracts in doc & guide examples."""
    from mindie_agent.contracts.sanitizer import SanitizerRequiredCheck

    violations: list[str] = []
    candidate_files: list[Path] = []
    for rel in ("docs/cli-and-mcp.md", "docs/cli-and-mcp.en.md"):
        p = root / rel
        if p.is_file():
            candidate_files.append(p)
    guides_dir = root / "mindie_agent" / "_guides"
    if guides_dir.is_dir():
        candidate_files.extend(sorted(guides_dir.glob("*.md")))

    for fp in candidate_files:
        rel = fp.relative_to(root).as_posix()
        text = fp.read_text(encoding="utf-8")
        sanitize_producers: list[tuple[int, argparse.Namespace, set[str]]] = []
        verify_consumers: list[tuple[int, argparse.Namespace, set[str]]] = []

        for lineno, raw_cmd, _from_fence in _extract_markdown_commands(text):
            node_path, ns, explicit_flags = _parse_snippet_namespace(raw_cmd, discovered, alias_map)
            if node_path is None:
                continue

            # Contract 1: Every standalone `kernel build ... --ablate-all` example MUST explicitly pass `--sku`
            # so it runs cleanly even without a sibling motif manifest.
            if node_path == ("kernel", "build") and "--ablate-all" in explicit_flags and "--sku" not in explicit_flags:
                violations.append(
                    f"{rel}:{lineno}: `kernel build ... --ablate-all` example omits explicit `--sku` "
                    f"(fails standalone SKU resolution without sibling motif manifest)"
                )

            if node_path == ("dbg", "sanitize") and ns is not None and getattr(ns, "report_out", None) is not None:
                sanitize_producers.append((lineno, ns, explicit_flags))
            if (
                node_path == ("kernel", "verify")
                and ns is not None
                and getattr(ns, "sanitizer_report", None)
                and getattr(ns, "require_sanitizer_check", None)
            ):
                verify_consumers.append((lineno, ns, explicit_flags))

        # Contract 2: Any document pairing `dbg sanitize --report-out` with `kernel verify --sanitizer-report
        # --require-sanitizer-check` MUST align all mandatory identity fields and exact 5-tuple check specs.
        if sanitize_producers and verify_consumers:
            for c_line, c_ns, _c_flags in verify_consumers:
                c_reports = {str(p) for p in (getattr(c_ns, "sanitizer_report", None) or ())}
                c_specs = list(getattr(c_ns, "require_sanitizer_check", None) or ())
                matched_producers = [
                    item
                    for item in sanitize_producers
                    if str(getattr(item[1], "report_out", "")) in c_reports
                ]
                if not matched_producers:
                    violations.append(
                        f"{rel}:{c_line}: `kernel verify --sanitizer-report {sorted(c_reports)}` has no matching "
                        f"`dbg sanitize --report-out` producer in the same document"
                    )
                    continue
                for spec_str in c_specs:
                    try:
                        req = SanitizerRequiredCheck.parse_spec(str(spec_str))
                    except ValueError as exc:
                        violations.append(f"{rel}:{c_line}: invalid --require-sanitizer-check spec {spec_str!r}: {exc}")
                        continue
                    tuple_matched = False
                    for p_line, p_ns, p_flags in matched_producers:
                        missing_id_flags = [f for f in _MANDATORY_SANITIZER_PRODUCER_FLAGS if f not in p_flags]
                        if missing_id_flags:
                            violations.append(
                                f"{rel}:{p_line}: `dbg sanitize` producer feeding strict `kernel verify` at line "
                                f"{c_line} is missing mandatory identity flag(s): {missing_id_flags}"
                            )
                        if getattr(p_ns, "instrumentation_flag", None) and "--release-artifact-sha256" not in p_flags:
                            violations.append(
                                f"{rel}:{p_line}: instrumented `dbg sanitize` producer must supply "
                                f"`--release-artifact-sha256`"
                            )
                        p_variant = getattr(p_ns, "variant", None)
                        p_entry = getattr(p_ns, "entry", None) or getattr(p_ns, "target_kernel", None)
                        p_target = getattr(p_ns, "target_kernel", None)
                        p_backend = getattr(p_ns, "backend", None)
                        p_tool = getattr(p_ns, "tool", None)
                        p_case = getattr(p_ns, "case_id", None)
                        if p_target is not None and getattr(p_ns, "entry", None) is not None and p_target != getattr(p_ns, "entry", None):
                            violations.append(
                                f"{rel}:{p_line}: `dbg sanitize` producer --target-kernel ({p_target!r}) != "
                                f"--entry ({getattr(p_ns, 'entry', None)!r})"
                            )
                        if (p_variant, p_entry, p_backend, p_tool, p_case) == req.key:
                            tuple_matched = True
                    if not tuple_matched:
                        violations.append(
                            f"{rel}:{c_line}: `kernel verify --require-sanitizer-check {spec_str!r}` tuple "
                            f"{req.key} does not match any `dbg sanitize --report-out` producer identity in {rel}"
                        )

    return violations

# Anti-hardcoding guard: forbid dogmatic parallelism/model/workload bias in generic guidance.
# Explicitly preserves ABI alignment constants (32B/64B/dav-3510), open-source repo tables, and examples.
_ANTI_HARDCODING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "hardcoded_parallelism_dogma",
        re.compile(
            r"\b(?:always\s+use|must\s+always\s+use|hardcode|always\s+default\s+to)\s+"
            r"(?:TP|DP|EP|PP)\s*=\s*\d+",
            re.IGNORECASE,
        ),
    ),
    (
        "prior_parallelism_ban",
        re.compile(
            r"\b(?:strictly\s+ban|permanently\s+ban|always\s+forbid|never\s+allow)\s+"
            r"(?:TP|DP|EP|PP|tensor\s+parallel|data\s+parallel|expert\s+parallel|disaggregated\s+PD)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hardcoded_model_default_bias",
        re.compile(
            r"\b(?:assume\s+every\s+model\s+is|default\s+all\s+workloads\s+to|hardcode\s+model\s+as)\s+"
            r"(?:deepseek|qwen|llama|glm|kimi|minimax)\b",
            re.IGNORECASE,
        ),
    ),
)

_EXPECTED_HOST_RUNTIME_TOKENS: Mapping[str, str] = {
    "codex": "close_agent",
    "agy": "manage_subagents",
    "cc": "Bash(run_in_background=True)",
    "zcode": "Bash(run_in_background=True)",
    "wb": "Bash(run_in_background=True)",
    "dsh": 'action="wait"',
    "kimi": "Bash(run_in_background=True)",
    "oc": "Bash(run_in_background=True)",
    "omp": "close/retire",
}
_DISABLE_MODEL_INVOCATION_HOSTS: frozenset[str] = frozenset({"agy", "cc", "wb", "dsh", "zcode", "omp"})

# Families whose subcommand cell in docs/cli-and-mcp*.md is checked bidirectionally against real parsers.
_DOC_TABLE_FAMILIES: tuple[str, ...] = (
    "update",
    "sharing",
    "remote",
    "host",
    "container",
    "lease",
    "kb",
    "check",
    "dbg",
    "diag",
    "dfx",
    "sim",
    "kernel",
    "profiler",
    "exp",
    "workflow",
)


@dataclass(frozen=True, slots=True)
class DiscoveredCommand:
    """One discovered canonical command node from a real argparse factory."""

    path: tuple[str, ...]
    parser: argparse.ArgumentParser
    subcommands: tuple[str, ...]
    flags: frozenset[str]
    repeatable_flags: frozenset[str]
    choices_by_flag: Mapping[str, tuple[str, ...]]
    required_flags: frozenset[str]


@dataclass(frozen=True, slots=True)
class AlignmentReport:
    ok: bool
    discovered_commands: int
    checked_doc_commands: int
    checked_guide_commands: int
    checked_skill_commands: int
    checked_hosts: int
    violations: tuple[str, ...]
    inventory_leaves: int = 0


def _ensure_repo_on_path(root: Path) -> None:
    root_str = str(root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _extract_parser_metadata(
    path: tuple[str, ...],
    parser: argparse.ArgumentParser,
    subcommands: Sequence[str] = (),
) -> DiscoveredCommand:
    flags: set[str] = set()
    repeatable: set[str] = set()
    choices_by_flag: dict[str, tuple[str, ...]] = {}
    required_flags: set[str] = set()
    discovered_subs: set[str] = set(subcommands)

    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        if isinstance(action, argparse._SubParsersAction):
            if isinstance(action.choices, Mapping):
                discovered_subs.update(str(k) for k in action.choices)
            continue
        if action.option_strings:
            is_rep = isinstance(
                action,
                (argparse._AppendAction, argparse._AppendConstAction, argparse._ExtendAction, argparse._CountAction),
            )
            action_choices = (
                tuple(str(c) for c in action.choices) if action.choices is not None else None
            )
            for opt in action.option_strings:
                flags.add(opt)
                if is_rep:
                    repeatable.add(opt)
                if action.required:
                    required_flags.add(opt)
                if action_choices is not None:
                    choices_by_flag[opt] = action_choices

    return DiscoveredCommand(
        path=path,
        parser=parser,
        subcommands=tuple(sorted(discovered_subs)),
        flags=frozenset(flags),
        repeatable_flags=frozenset(repeatable),
        choices_by_flag=choices_by_flag,
        required_flags=frozenset(required_flags),
    )


def _walk_argparse_tree(
    prefix: tuple[str, ...],
    parser: argparse.ArgumentParser,
    out: dict[tuple[str, ...], DiscoveredCommand],
) -> None:
    sub_action = next((a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None)
    sub_map: Mapping[str, argparse.ArgumentParser] = (
        sub_action.choices if sub_action is not None and isinstance(sub_action.choices, Mapping) else {}
    )
    out[prefix] = _extract_parser_metadata(prefix, parser, sorted(sub_map.keys()))
    for name, child in sorted(sub_map.items()):
        if isinstance(child, argparse.ArgumentParser):
            _walk_argparse_tree((*prefix, str(name)), child, out)


def _discover_debugger_parsers(out: dict[tuple[str, ...], DiscoveredCommand]) -> None:
    from mindie_agent.debugger import cli as dbg_cli

    root = dbg_cli._build_root_parser()
    sub_action = next((a for a in root._actions if isinstance(a, argparse._SubParsersAction)), None)
    sub_names = sorted(sub_action.choices.keys()) if sub_action and isinstance(sub_action.choices, Mapping) else []
    out[("dbg",)] = _extract_parser_metadata(("dbg",), root, sub_names)

    known_builders: dict[str, Any] = {
        "decode-code": getattr(dbg_cli, "_build_decode_parser", None),
        "triage": getattr(dbg_cli, "_build_triage_parser", None),
        "slim-moe": getattr(dbg_cli, "_build_slim_moe_parser", None),
        "compare-traces": (
            (lambda: dbg_cli._build_compare_traces_parser(precision=False))
            if hasattr(dbg_cli, "_build_compare_traces_parser")
            else None
        ),
        "precision": (
            (lambda: dbg_cli._build_compare_traces_parser(precision=True))
            if hasattr(dbg_cli, "_build_compare_traces_parser")
            else None
        ),
        "watch": getattr(dbg_cli, "_build_watch_parser", None),
    }
    evidence_builder = getattr(dbg_cli, "_build_evidence_parser", None)

    for sub in sub_names:
        leaf: argparse.ArgumentParser | None = None
        if sub in {"aclgraph", "capsule", "memory", "watchpoint"} and callable(evidence_builder):
            leaf = evidence_builder(sub)
        elif callable(known_builders.get(sub)):
            leaf = known_builders[sub]()
        else:
            # Dynamically discover newly added debugger leaves (e.g. Slice 01's exception / sanitize).
            slug = sub.replace("-", "_")
            for candidate_name in (f"_build_{slug}_parser", f"build_{slug}_parser"):
                fn = getattr(dbg_cli, candidate_name, None)
                if callable(fn):
                    leaf = fn()
                    break
            if leaf is None and sub_action is not None and isinstance(sub_action.choices, Mapping):
                maybe = sub_action.choices.get(sub)
                if isinstance(maybe, argparse.ArgumentParser):
                    leaf = maybe
        if leaf is not None:
            _walk_argparse_tree(("dbg", sub), leaf, out)


def _discover_check_parsers(out: dict[tuple[str, ...], DiscoveredCommand]) -> None:
    from mindie_agent.check import cli as check_cli

    root = check_cli._build_root_parser()
    _walk_argparse_tree(("check",), root, out)
    # Ensure leaf builders match even if attached via separate helpers.
    for sub, fn_name in (
        ("checkpoint", "_build_checkpoint_parser"),
        ("env", "_build_env_parser"),
        ("comm", "_build_comm_parser"),
        ("fabric", "_build_fabric_parser"),
        ("preflight", "_build_preflight_parser"),
    ):
        fn = getattr(check_cli, fn_name, None)
        if callable(fn) and ("check", sub) not in out:
            _walk_argparse_tree(("check", sub), fn(), out)


def _discover_diag_parsers(out: dict[tuple[str, ...], DiscoveredCommand]) -> None:
    from mindie_agent.diagnostics import cli as diag_cli

    root = argparse.ArgumentParser(prog="mindie-agent diag")
    root.add_argument("--json", action="store_true")
    root.add_argument("--schema", action="store_true")
    sub_names = sorted(diag_cli._DIAG_SUBCOMMANDS.keys())
    out[("diag",)] = _extract_parser_metadata(("diag",), root, sub_names)
    for sub in sub_names:
        leaf = diag_cli._build_leaf_diag_parser(sub)
        _walk_argparse_tree(("diag", sub), leaf, out)


def _discover_profiler_parsers(out: dict[tuple[str, ...], DiscoveredCommand]) -> None:
    from mindie_agent.profiler.cli import main as prof_cli

    root = prof_cli._root_parser()
    subs = tuple(sorted(prof_cli.SUBCOMMANDS))
    out[("profiler",)] = _extract_parser_metadata(("profiler",), root, subs)

    direct_builders: dict[str, Any] = {
        "analyze": lambda: prof_cli._analyze_parser(command="analyze"),
        "advisor": lambda: prof_cli._analyze_parser(command="advisor"),
        "inventory": prof_cli._inventory_parser,
        "correlate": prof_cli._correlate_parser,
        "sql": prof_cli._sql_parser,
        "fabric-probe": prof_cli._fabric_probe_parser,
        "export-raw": prof_cli._export_raw_parser,
        "build-shim": prof_cli._build_shim_parser,
        "op-pipe": prof_cli._op_pipe_parser,
    }

    def _walk_profiler_sub(cmd: str, rest: tuple[str, ...]) -> None:
        if cmd in direct_builders and not rest:
            leaf = direct_builders[cmd]()
            _walk_argparse_tree(("profiler", cmd), leaf, out)
            return
        leaf, nested_choices = prof_cli._subcommand_schema_parser(cmd, rest)
        node_path = ("profiler", cmd, *rest)
        if nested_choices:
            out[node_path] = _extract_parser_metadata(node_path, leaf, nested_choices)
            for child in nested_choices:
                if child not in rest:
                    _walk_profiler_sub(cmd, (*rest, child))
        else:
            _walk_argparse_tree(node_path, leaf, out)

    for cmd in subs:
        _walk_profiler_sub(cmd, ())


def _discover_workflow_parsers(out: dict[tuple[str, ...], DiscoveredCommand]) -> None:
    from mindie_agent.workflows import cli as wf_cli

    root = wf_cli.build_root_parser()
    sub_names = sorted(wf_cli.SUBCOMMANDS)
    out[("workflow",)] = _extract_parser_metadata(("workflow",), root, sub_names)
    builders: dict[str, Any] = {
        "calibrate-stack": wf_cli._build_calibrate_stack_parser,
        "status": wf_cli._build_status_parser,
        "list": wf_cli._build_list_parser,
        "inspect": wf_cli._build_inspect_parser,
        "resume": wf_cli._build_resume_parser,
        "reconcile": wf_cli._build_reconcile_parser,
        "abort": wf_cli._build_abort_parser,
    }
    for sub in sub_names:
        builder = builders.get(sub)
        if builder is None:
            slug = sub.replace("-", "_")
            builder = getattr(wf_cli, f"_build_{slug}_parser", None)
        if callable(builder):
            _walk_argparse_tree(("workflow", sub), builder(), out)


def _discover_builtin_parsers(out: dict[tuple[str, ...], DiscoveredCommand]) -> None:
    v_parser = argparse.ArgumentParser(prog="mindie-agent version", allow_abbrev=False)
    v_parser.add_argument("--json", action="store_true")
    v_parser.add_argument("--schema", action="store_true")
    v_parser.add_argument("-V", "--version", action="store_true")
    out[("version",)] = _extract_parser_metadata(("version",), v_parser)

    h_parser = argparse.ArgumentParser(prog="mindie-agent help", allow_abbrev=False)
    h_parser.add_argument("command", nargs="?", default=None)
    h_parser.add_argument("--json", action="store_true")
    h_parser.add_argument("--schema", action="store_true")
    out[("help",)] = _extract_parser_metadata(("help",), h_parser)


def discover_all_command_parsers(root: Path) -> tuple[dict[tuple[str, ...], DiscoveredCommand], list[str]]:
    """Discover every CLI command family from its real parser factory with zero side effects."""
    _ensure_repo_on_path(root)
    violations: list[str] = []
    discovered: dict[tuple[str, ...], DiscoveredCommand] = {}

    with tempfile.TemporaryDirectory(prefix="mindie-surface-iso-") as iso_tmp:
        iso_path = Path(iso_tmp)
        env_keys = (
            "HOME",
            "MINDIE_CONFIG_HOME",
            "MINDIE_DATA_HOME",
            "MINDIE_DIAGNOSTICS_ROOT",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
        )
        saved_env = {k: os.environ.get(k) for k in env_keys}
        try:
            for k in env_keys:
                os.environ[k] = str(iso_path / k.lower())

            from mindie_agent.cli import dfx_cmd, guide, kernel
            cli_main = importlib.import_module("mindie_agent.cli.main")
            from mindie_agent.coord import cli as coord_cli
            from mindie_agent.core.cli_kit import (
                AgentArgumentParser,
                build_parser_schema,
                resolve_subparser,
            )
            from mindie_agent.exp import cli as exp_cli
            from mindie_agent.install import cli as install_cli
            from mindie_agent.install import doctor as install_doctor
            from mindie_agent.knowledge import cli as kb_cli
            from mindie_agent.mcp import __main__ as mcp_main
            from mindie_agent.remote import cli as remote_cli
            from mindie_agent.sim.cli import parser as sim_parser

            canonical_top = sorted(cli_main.SUBCOMMAND_ROUTES.keys() - cli_main._CANONICAL_ALIAS_MAP.keys())
            root_schema = json.loads(cli_main._ROOT_SCHEMA_JSON)
            if sorted(root_schema.get("subcommands", [])) != canonical_top:
                violations.append(
                    f"cli/main.py _ROOT_SCHEMA_JSON subcommands {sorted(root_schema.get('subcommands', []))} != "
                    f"canonical SUBCOMMAND_ROUTES {canonical_top}"
                )

            _walk_argparse_tree(("install",), install_cli._build_install_parser(), discovered)
            _walk_argparse_tree(("uninstall",), install_cli._build_uninstall_parser(), discovered)
            _walk_argparse_tree(("update",), install_cli._build_update_parser(), discovered)
            _walk_argparse_tree(("sharing",), install_cli._build_sharing_parser(), discovered)
            _walk_argparse_tree(("doctor",), install_doctor.build_doctor_parser(), discovered)
            _walk_argparse_tree(("guide",), guide._build_guide_parser(AgentArgumentParser), discovered)
            _walk_argparse_tree(("mcp",), mcp_main.build_parser(), discovered)
            _walk_argparse_tree(("remote",), remote_cli._build_parser(), discovered)
            _walk_argparse_tree(("kb",), kb_cli.build_parser(), discovered)
            _walk_argparse_tree(("dfx",), dfx_cmd._parser(AgentArgumentParser), discovered)
            _walk_argparse_tree(("sim",), sim_parser(), discovered)
            _walk_argparse_tree(("kernel",), kernel.parser(), discovered)
            _walk_argparse_tree(("exp",), exp_cli.build_parser(), discovered)
            _discover_workflow_parsers(discovered)

            coord_root = coord_cli.build_coord_parser()
            for coord_sub in ("host", "container", "lease"):
                sub_p = resolve_subparser(coord_root, (coord_sub,))
                _walk_argparse_tree((coord_sub,), sub_p, discovered)
            probe_root = resolve_subparser(coord_root, ("probe",))
            _walk_argparse_tree(("probe",), probe_root, discovered)
            # `mindie probe [alias] [--all] [--refresh]` uses _build_probe_scan_parser unless subcommand is `capacity`.
            probe_scan = coord_cli._build_probe_scan_parser()
            discovered[("probe",)] = _extract_parser_metadata(
                ("probe",), probe_scan, discovered[("probe",)].subcommands
            )

            _discover_check_parsers(discovered)
            _discover_debugger_parsers(discovered)
            _discover_diag_parsers(discovered)
            _discover_profiler_parsers(discovered)
            _discover_builtin_parsers(discovered)

            # Verify every canonical top-level command was discovered.
            for top in canonical_top:
                if (top,) not in discovered:
                    violations.append(f"top-level canonical command {top!r} missing from parser discovery")

            # Verify build_parser_schema compact projection matches real parser actions.
            for cmd_path, info in sorted(discovered.items()):
                schema = build_parser_schema(info.parser)
                schema_flags = {f for opt in schema["options"] for f in opt["flags"]}  # type: ignore[index]
                if schema_flags != set(info.flags):
                    violations.append(
                        f"schema projection mismatch on {' '.join(cmd_path)}: "
                        f"schema={sorted(schema_flags)} vs parser={sorted(info.flags)}"
                    )
        finally:
            for k, old in saved_env.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old

        leaked = [p.relative_to(iso_path).as_posix() for p in sorted(iso_path.rglob("*"))]
        if leaked:
            violations.append(f"parser discovery violated zero-side-effect invariant, created: {leaked[:10]}")

    return discovered, violations


def discover_extra_combo_validators() -> dict[tuple[str, ...], Any]:
    """Load pure zero-I/O combo validators from kernel_requests and debugger.cli."""
    extra: dict[tuple[str, ...], Any] = {}
    mapping_sources = (
        ("mindie_agent.cli.kernel_requests", "KERNEL_COMBO_VALIDATORS"),
        ("mindie_agent.debugger.cli", "DEBUGGER_COMBO_VALIDATORS"),
    )
    for mod_name, map_attr in mapping_sources:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        mapping = getattr(mod, map_attr, None)
        if isinstance(mapping, Mapping):
            for cmd_path, fn in mapping.items():
                if isinstance(cmd_path, tuple) and callable(fn):
                    extra[cmd_path] = fn
    candidates = (
        (("kernel", "build"), "mindie_agent.cli.kernel", "resolve_build_request"),
        (("kernel", "verify"), "mindie_agent.cli.kernel", "resolve_verify_request"),
        (("dbg", "exception"), "mindie_agent.debugger.cli", "resolve_exception_request"),
        (("dbg", "sanitize"), "mindie_agent.debugger.cli", "resolve_sanitize_request"),
    )
    for cmd_path, mod_name, attr in candidates:
        if cmd_path in extra:
            continue
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, attr, None)
        if callable(fn):
            extra[cmd_path] = fn
    return extra


def build_surface_inventory(
    root: Path,
    discovered: Mapping[tuple[str, ...], DiscoveredCommand],
    extra_validators: Mapping[tuple[str, ...], Any] | None = None,
) -> dict[str, Any]:
    """Generate a machine-readable leaf-level inventory keyed by full command path, flags, combos, schema & capability."""
    _ensure_repo_on_path(root)
    from mindie_agent.contracts.kernel import CANONICAL_SKU_PROFILES, KernelBackend
    from mindie_agent.core.cli_validators import DEFAULT_COMMAND_COMBO_VALIDATORS
    from mindie_agent.kernel.motif_generator import MOTIF_BACKEND_SKU_CAPABILITIES, SUPPORTED_MOTIFS

    commands_inv: dict[str, dict[str, Any]] = {}
    leaf_count = 0
    for cmd_path in sorted(discovered):
        node = discovered[cmd_path]
        key = " ".join(cmd_path)
        is_leaf = not node.subcommands
        if is_leaf:
            leaf_count += 1
        flags_map: dict[str, dict[str, Any]] = {}
        for flag in sorted(node.flags):
            choices = node.choices_by_flag.get(flag)
            flags_map[flag] = {
                "required": flag in node.required_flags,
                "repeatable": flag in node.repeatable_flags,
                "choices": list(choices) if choices is not None else None,
            }
        validators: list[str] = []
        if cmd_path in DEFAULT_COMMAND_COMBO_VALIDATORS:
            validators.append(DEFAULT_COMMAND_COMBO_VALIDATORS[cmd_path].__name__)
        if extra_validators and cmd_path in extra_validators:
            fn_name = getattr(extra_validators[cmd_path], "__name__", str(extra_validators[cmd_path]))
            if fn_name not in validators:
                validators.append(fn_name)
        supports_json = "--json" in node.flags
        supports_schema = "--schema" in node.flags
        commands_inv[key] = {
            "path": list(cmd_path),
            "is_leaf": is_leaf,
            "subcommands": list(node.subcommands),
            "flags": flags_map,
            "combo_validators": sorted(validators),
            "output_contract": {
                "supports_json": supports_json,
                "supports_schema": supports_schema,
                "envelope_schema": "mindie.result/1" if supports_json else None,
            },
        }

    supported_triples = sorted(
        f"{m}/{b}/{sku}"
        for (m, b, sku), cap in MOTIF_BACKEND_SKU_CAPABILITIES.items()
        if getattr(cap, "supported", False)
    )
    return {
        "schema": SURFACE_INVENTORY_SCHEMA,
        "total_commands": len(commands_inv),
        "leaf_commands": leaf_count,
        "commands": commands_inv,
        "capabilities": {
            "canonical_skus": sorted(CANONICAL_SKU_PROFILES.keys()),
            "motifs": sorted(m.value for m in SUPPORTED_MOTIFS),
            "backends": sorted(b.value for b in KernelBackend),
            "motif_backend_sku_supported": supported_triples,
        },
    }


def _nested_leaf_documented(text: str, parent_path: tuple[str, ...], leaf: str) -> bool:
    """Return True if a nested leaf command (e.g. `exp factor-contrast show`) is explicitly documented."""
    parent_tail = parent_path[-1]
    full_cmd = " ".join((*parent_path, leaf))
    full_re = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(full_cmd)}(?![A-Za-z0-9_-])")
    if full_re.search(text):
        return True
    tail_cmd_re = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(parent_tail)}\s+{re.escape(leaf)}(?![A-Za-z0-9_-])")
    if tail_cmd_re.search(text):
        return True
    # Accept explicit code/group syntax like `factor-contrast (factors|record|list|show|serving-accept)`
    # or `factor-contrast` (`factors`/`record`/`list`/`show`/`serving-accept`) on the same line,
    # while rejecting bare English prose such as "factor-contrast experiments show gains".
    parent_re = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(parent_tail)}(?![A-Za-z0-9_-])")
    delimited_leaf_re = re.compile(
        rf"(?:[`(|/]|\\\|){re.escape(leaf)}(?=[`)|/]|\\\|)"
    )
    return any(parent_re.search(line) and delimited_leaf_re.search(line) for line in text.splitlines())


def check_inventory_coverage(
    root: Path,
    inventory: Mapping[str, Any],
) -> list[str]:
    """Compare bilingual CLI docs, operational guides, source SKILL.md, and all 9 hosts against the live inventory."""
    from mindie_agent.install.api import ALL_HOST_IDS

    violations: list[str] = []
    commands_inv = inventory.get("commands")
    if not isinstance(commands_inv, Mapping):
        return ["surface inventory missing 'commands' mapping"]

    zh_path = root / "docs" / "cli-and-mcp.md"
    en_path = root / "docs" / "cli-and-mcp.en.md"
    if not zh_path.is_file() or not en_path.is_file():
        return ["missing docs/cli-and-mcp.md or docs/cli-and-mcp.en.md for inventory coverage"]
    zh_text = zh_path.read_text(encoding="utf-8")
    en_text = en_path.read_text(encoding="utf-8")

    skill_path = root / "skills" / "mindie-swarm" / "SKILL.md"
    skill_text = skill_path.read_text(encoding="utf-8") if skill_path.is_file() else ""

    guides_dir = root / "mindie_agent" / "_guides"
    guide_cache: dict[str, str] = {}
    if guides_dir.is_dir():
        for fp in guides_dir.glob("*.md"):
            guide_cache[fp.name] = fp.read_text(encoding="utf-8")

    generated_dir = root / "plugins" / "generated"
    host_skill_texts: dict[str, str] = {}
    for hid in ALL_HOST_IDS:
        matches = list((generated_dir / hid).rglob("mindie-swarm/SKILL.md")) if (generated_dir / hid).is_dir() else []
        if len(matches) == 1:
            host_skill_texts[hid] = matches[0].read_text(encoding="utf-8")

    # 1. Verify every nested leaf in required families is documented in BOTH bilingual CLI docs.
    for parent_path in _REQUIRED_DOC_NESTED_FAMILIES:
        parent_key = " ".join(parent_path)
        parent_entry = commands_inv.get(parent_key)
        if not isinstance(parent_entry, Mapping):
            violations.append(f"inventory missing required nested command family {parent_key!r}")
            continue
        for leaf in parent_entry.get("subcommands", ()):
            leaf_s = str(leaf)
            leaf_key = f"{parent_key} {leaf_s}"
            if leaf_key not in commands_inv:
                violations.append(f"inventory missing leaf entry {leaf_key!r}")
                continue
            if not _nested_leaf_documented(zh_text, parent_path, leaf_s):
                violations.append(f"docs/cli-and-mcp.md: undocumented nested leaf `{leaf_key}`")
            if not _nested_leaf_documented(en_text, parent_path, leaf_s):
                violations.append(f"docs/cli-and-mcp.en.md: undocumented nested leaf `{leaf_key}`")

    # 2. Verify operational nested leaves (all 5 `exp factor-contrast` leaves) across guide, source Skill, and 9 hosts.
    for parent_path, owning_guide in _REQUIRED_OPERATIONAL_NESTED_FAMILIES:
        parent_key = " ".join(parent_path)
        parent_entry = commands_inv.get(parent_key)
        if not isinstance(parent_entry, Mapping):
            continue
        guide_text = guide_cache.get(owning_guide, "")
        for leaf in parent_entry.get("subcommands", ()):
            leaf_s = str(leaf)
            leaf_key = f"{parent_key} {leaf_s}"
            if not _nested_leaf_documented(guide_text, parent_path, leaf_s):
                violations.append(f"mindie_agent/_guides/{owning_guide}: undocumented nested leaf `{leaf_key}`")
            if not _nested_leaf_documented(skill_text, parent_path, leaf_s):
                violations.append(f"skills/mindie-swarm/SKILL.md: undocumented nested leaf `{leaf_key}`")
            for hid in ALL_HOST_IDS:
                h_text = host_skill_texts.get(hid, "")
                if not _nested_leaf_documented(h_text, parent_path, leaf_s):
                    violations.append(f"plugins/generated/{hid}: undocumented nested leaf `{leaf_key}` in mindie-swarm/SKILL.md")

    # 3. Verify all canonical operational flags against the live parser inventory across all 4 surfaces.
    for cmd_path, flag, owning_guide in _REQUIRED_OPERATIONAL_FLAGS:
        cmd_key = " ".join(cmd_path)
        entry = commands_inv.get(cmd_key)
        if not isinstance(entry, Mapping):
            violations.append(f"inventory missing command {cmd_key!r} for operational flag {flag!r}")
            continue
        flags_map = entry.get("flags", {})
        if not isinstance(flags_map, Mapping) or flag not in flags_map:
            violations.append(f"inventory command {cmd_key!r} missing expected parser flag {flag!r}")
            continue
        flag_re = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(flag)}(?![A-Za-z0-9_-])")
        if not flag_re.search(zh_text):
            violations.append(f"docs/cli-and-mcp.md: missing operational flag `{flag}` for `{cmd_key}`")
        if not flag_re.search(en_text):
            violations.append(f"docs/cli-and-mcp.en.md: missing operational flag `{flag}` for `{cmd_key}`")
        guide_text = guide_cache.get(owning_guide, "")
        if not flag_re.search(guide_text):
            violations.append(f"mindie_agent/_guides/{owning_guide}: missing operational flag `{flag}` for `{cmd_key}`")
        if not flag_re.search(skill_text):
            violations.append(f"skills/mindie-swarm/SKILL.md: missing operational flag `{flag}` for `{cmd_key}`")
        for hid in ALL_HOST_IDS:
            h_text = host_skill_texts.get(hid, "")
            if not flag_re.search(h_text):
                violations.append(
                    f"plugins/generated/{hid}: missing operational flag `{flag}` for `{cmd_key}` in mindie-swarm/SKILL.md"
                )

    return violations


def _strip_fences(text: str) -> str:
    return _FENCE_RE.sub("\n", text)


def _count_h2(text: str) -> int:
    return len(_H2_RE.findall(_strip_fences(text)))


def _github_slug(heading: str) -> str:
    cleaned = re.sub(r"`([^`]*)`", r"\1", heading.strip().lower())
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\s-]", "", cleaned)
    return re.sub(r"\s+", "-", cleaned).strip("-")


def _extract_heading_slugs(text: str) -> set[str]:
    stripped = _strip_fences(text)
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    for m in _HEADING_RE.finditer(stripped):
        base = _github_slug(m.group(2))
        if not base:
            continue
        idx = counts.get(base, 0)
        counts[base] = idx + 1
        slugs.add(base if idx == 0 else f"{base}-{idx}")
    return slugs


def _extract_markdown_commands(text: str) -> list[tuple[int, str, bool]]:
    """Extract ``(lineno, command_text, from_fence)`` across fenced bash blocks and inline backticks."""
    results: list[tuple[int, str, bool]] = []
    lines = text.splitlines()
    in_fence = False
    fence_lang = ""
    buf = ""
    buf_start_line = 0

    for idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            if not in_fence:
                in_fence = True
                fence_lang = stripped[3:].strip().lower()
                buf = ""
                buf_start_line = 0
            else:
                if buf and _CMD_PREFIX_RE.match(buf):
                    results.append((buf_start_line, buf.strip(), True))
                in_fence = False
                fence_lang = ""
                buf = ""
                buf_start_line = 0
            continue

        if in_fence:
            if fence_lang not in ("", "bash", "sh", "shell"):
                continue
            if not stripped or stripped.startswith("#"):
                if buf and _CMD_PREFIX_RE.match(buf):
                    results.append((buf_start_line, buf.strip(), True))
                buf = ""
                buf_start_line = 0
                continue
            if not buf:
                buf_start_line = idx
            if stripped.endswith("\\"):
                buf += stripped[:-1].rstrip() + " "
            else:
                buf += stripped
                if _CMD_PREFIX_RE.match(buf):
                    results.append((buf_start_line, buf.strip(), True))
                buf = ""
                buf_start_line = 0
        else:
            for match in _INLINE_CODE_RE.finditer(raw_line):
                snippet = match.group(1).strip()
                if _CMD_PREFIX_RE.match(snippet):
                    results.append((idx, snippet, False))

    if buf and _CMD_PREFIX_RE.match(buf):
        results.append((buf_start_line, buf.strip(), True))
    return results


def _normalize_aliases(argv: list[str], alias_map: Mapping[str, str]) -> list[str]:
    if len(argv) >= 2 and argv[1] in alias_map:
        return [argv[0], alias_map[argv[1]], *argv[2:]]
    return argv


def _strip_shell_redirection(command: str) -> str:
    cleaned = command.strip()
    while True:
        updated = _SHELL_REDIR_RE.sub("", cleaned).strip()
        if updated == cleaned:
            return cleaned
        cleaned = updated


def _resolve_command_node(
    tokens: Sequence[str],
    discovered: Mapping[tuple[str, ...], DiscoveredCommand],
) -> tuple[tuple[str, ...] | None, list[str]]:
    """Walk discovered command tree greedily from command tokens before ``--``."""
    if not tokens:
        return None, []
    sep = tokens.index("--") if "--" in tokens else len(tokens)
    head = list(tokens[:sep])
    tail = list(tokens[sep:])
    if not head:
        return None, []

    if head[0].startswith("-"):
        return (), [*head, *tail]

    path: list[str] = []
    idx = 0
    while idx < len(head):
        tok = head[idx]
        if tok.startswith("-"):
            break
        candidate = (*path, tok)
        if candidate in discovered:
            path.append(tok)
            idx += 1
            if not discovered[candidate].subcommands:
                break
            continue
        break

    if not path:
        return None, [*head, *tail]
    return tuple(path), [*head[idx:], *tail]


def _is_reference_fragment(raw_tokens: Sequence[str], remaining: Sequence[str], node: DiscoveredCommand) -> bool:
    """Explicitly classify grammar/reference fragments (never silently skipped; still validated!)."""
    if not remaining:
        return True
    if any(
        tok in {"...", "|"}
        or tok.startswith(("<", "[", "{"))
        or tok.endswith((">", "]", "}"))
        or ("<" in tok and ">" in tok and not tok.startswith("-"))
        or (tok.startswith("--") and "<" in tok and ">" in tok)
        for tok in raw_tokens
    ):
        return True
    # Bare flag reference like `mindie check env --pid` where a value-taking flag has no argument.
    sep = remaining.index("--") if "--" in remaining else len(remaining)
    pre = remaining[:sep]
    if len(pre) == 1 and pre[0].startswith("-"):
        flag = pre[0].split("=", 1)[0]
        action = node.parser._option_string_actions.get(flag)
        if action is not None and action.nargs != 0 and "=" not in pre[0]:
            return True
    # Inline partial flag mention on a command that has required options not listed in the short prose mention.
    return bool(
        node.required_flags
        and not any(tok.split("=", 1)[0] in node.required_flags for tok in pre if tok.startswith("-"))
        and len(pre) <= 2
    )


def _synthesize_reference_argv(node: DiscoveredCommand, remaining: Sequence[str]) -> list[str] | None:
    """Convert non-optional tokens in a reference fragment into concrete parseable argv for combo checks."""
    sep = remaining.index("--") if "--" in remaining else len(remaining)
    pre = list(remaining[:sep])
    tail = list(remaining[sep:])
    if "|" in pre:
        return None

    # Strip optional `[...]` bracket spans so mutually exclusive optional synopses are not forced together,
    # while preserving all required non-bracketed flags and placeholders (e.g. `--source <src> --kind shared --ablate-all`).
    required_pre: list[str] = []
    bracket_depth = 0
    for tok in pre:
        opens = tok.count("[")
        closes = tok.count("]")
        if bracket_depth > 0:
            bracket_depth = max(0, bracket_depth + opens - closes)
            continue
        if opens > 0:
            bracket_depth = max(0, opens - closes)
            continue
        if tok == "...":
            continue
        required_pre.append(tok)

    if not required_pre:
        return None

    def _fill_placeholder(tok: str, flag_name: str | None) -> str:
        brace_m = _BRACE_CHOICE_RE.match(tok)
        if brace_m:
            first = brace_m.group(1).split(",", 1)[0].strip()
            return first or "placeholder"
        if "<" in tok and ">" in tok:
            if flag_name is not None and flag_name in node.choices_by_flag and node.choices_by_flag[flag_name]:
                return node.choices_by_flag[flag_name][0]
            action = node.parser._option_string_actions.get(flag_name) if flag_name is not None else None
            if action is not None and action.type in {int, float}:
                return "1"
            return re.sub(r"<[^>]+>", "placeholder", tok)
        return tok

    synth: list[str] = []
    idx = 0
    while idx < len(required_pre):
        tok = required_pre[idx]
        if tok.startswith("-"):
            flag, has_eq, val = tok.partition("=")
            if has_eq:
                synth.append(f"{flag}={_fill_placeholder(val, flag)}")
            else:
                synth.append(flag)
                action = node.parser._option_string_actions.get(flag)
                if action is not None and action.nargs != 0 and idx + 1 < len(required_pre) and not required_pre[idx + 1].startswith("-"):
                    idx += 1
                    synth.append(_fill_placeholder(required_pre[idx], flag))
            idx += 1
            continue
        synth.append(_fill_placeholder(tok, None))
        idx += 1

    if tail:
        synth.append("--")
        for tok in tail[1:]:
            if tok == "...":
                continue
            synth.append(re.sub(r"<[^>]+>", "placeholder", tok))
    return synth


def _validate_reference_fragment(
    rel_file: str,
    lineno: int,
    raw_cmd: str,
    node: DiscoveredCommand,
    remaining: Sequence[str],
    extra_validators: Mapping[tuple[str, ...], Any] | None = None,
) -> list[str]:
    """Strictly validate command path, every named flag, choices, and pure flag combos in a reference fragment."""
    from mindie_agent.core.cli_validators import validate_command_combo

    errors: list[str] = []
    sep = remaining.index("--") if "--" in remaining else len(remaining)
    pre = list(remaining[:sep])

    # Unwrap optional bracket groups like `[--host <...>]` into individual tokens for flag verification.
    unwrapped: list[str] = []
    for tok in pre:
        stripped = tok.strip("[]")
        if stripped:
            unwrapped.append(stripped)

    idx = 0
    while idx < len(unwrapped):
        tok = unwrapped[idx]
        if tok in {"...", "|"} or tok.startswith("<") and tok.endswith(">"):
            idx += 1
            continue
        if tok.startswith("-"):
            flag, has_eq, val = tok.partition("=")
            if flag not in node.flags and flag not in {"-h", "--help", "--schema", "--json"}:
                errors.append(
                    f"{rel_file}:{lineno}: unknown flag {flag!r} on {' '.join(node.path)!r} in reference snippet `{raw_cmd}`"
                )
            elif flag in node.choices_by_flag:
                allowed = set(node.choices_by_flag[flag])
                val_tok = val if has_eq else (unwrapped[idx + 1] if idx + 1 < len(unwrapped) else "")
                brace_m = _BRACE_CHOICE_RE.match(val_tok)
                if brace_m:
                    for item in brace_m.group(1).split(","):
                        if item and item not in allowed:
                            errors.append(
                                f"{rel_file}:{lineno}: invalid choice {item!r} for {flag} on {' '.join(node.path)!r} "
                                f"(allowed: {sorted(allowed)})"
                            )
                elif (
                    val_tok
                    and not _PLACEHOLDER_TOKEN_RE.match(val_tok)
                    and not val_tok.startswith(("-", "$"))
                    and val_tok not in allowed
                ):
                    errors.append(
                        f"{rel_file}:{lineno}: invalid choice {val_tok!r} for {flag} on {' '.join(node.path)!r} "
                        f"(allowed: {sorted(allowed)})"
                    )
            idx += 1
            continue
        # Positional subcommand check when node still expects a subcommand.
        if (
            node.subcommands
            and not tok.startswith("$")
            and not _PLACEHOLDER_TOKEN_RE.match(tok)
            and tok not in node.subcommands
        ):
            errors.append(
                f"{rel_file}:{lineno}: unknown subcommand {tok!r} under {' '.join(node.path)!r} in `{raw_cmd}` "
                f"(valid: {list(node.subcommands)})"
            )
        idx += 1

    if errors:
        return errors

    # Also enforce pure arg-combo validators on non-optional reference flags (closing `<placeholder>` bypasses).
    from mindie_agent.core.cli_validators import DEFAULT_COMMAND_COMBO_VALIDATORS
    from mindie_agent.core.outcome import MindieCoreError

    has_combo_validator = node.path in DEFAULT_COMMAND_COMBO_VALIDATORS or bool(
        extra_validators and node.path in extra_validators
    )
    synth_argv = _synthesize_reference_argv(node, remaining)
    if synth_argv and has_combo_validator:
        # Only run combo validation when the fragment mentions at least 2 concrete flags (avoids false positives on
        # single-flag prose mentions like `mindie profiler op-pipe --window-ns <start:end>`).
        synth_pre = synth_argv[: (synth_argv.index("--") if "--" in synth_argv else len(synth_argv))]
        flag_count = sum(1 for tok in synth_pre if tok.startswith("-"))
        if flag_count >= 2:
            err_buf = io.StringIO()
            out_buf = io.StringIO()
            ns: argparse.Namespace | None = None
            try:
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    ns = node.parser.parse_args(synth_argv)
            except (SystemExit, argparse.ArgumentError, MindieCoreError, ValueError) as exc:
                msg_text = f"{err_buf.getvalue()} {out_buf.getvalue()} {exc}"
                if "not allowed with argument" in msg_text:
                    errors.append(
                        f"{rel_file}:{lineno}: mutually exclusive flags in reference snippet `{raw_cmd}` "
                        f"on {' '.join(node.path)!r}: {msg_text.strip()}"
                    )
                ns = None
            if ns is not None:
                try:
                    validate_command_combo(node.path, ns, extra_validators=extra_validators)
                except ValueError as exc:
                    errors.append(
                        f"{rel_file}:{lineno}: invalid flag combination in reference snippet `{raw_cmd}` "
                        f"on {' '.join(node.path)!r}: {exc}"
                    )
    return errors


def validate_command_snippet(
    rel_file: str,
    lineno: int,
    raw_cmd: str,
    *,
    from_fence: bool,
    discovered: Mapping[tuple[str, ...], DiscoveredCommand],
    alias_map: Mapping[str, str],
    extra_validators: Mapping[tuple[str, ...], Any],
) -> list[str]:
    """Parse and combo-validate one extracted CLI snippet with zero silent skips."""
    from mindie_agent.core.cli_validators import validate_command_combo

    cleaned = _strip_shell_redirection(raw_cmd)
    substituted = Template(cleaned).safe_substitute(_TYPED_PLACEHOLDERS)
    try:
        raw_argv = shlex.split(cleaned)
        sub_argv = shlex.split(substituted)
    except ValueError as exc:
        return [f"{rel_file}:{lineno}: unparseable shell syntax in `{raw_cmd}`: {exc}"]

    if not sub_argv or sub_argv[0] not in {"mindie", "mindie-agent"}:
        return [f"{rel_file}:{lineno}: unexpected CLI binary in `{raw_cmd}`"]

    raw_argv = _normalize_aliases(raw_argv, alias_map)
    sub_argv = _normalize_aliases(sub_argv, alias_map)
    cmd_tokens = sub_argv[1:]
    raw_cmd_tokens = raw_argv[1:]
    if not cmd_tokens:
        return []

    # Top-level flags like `mindie --schema`, `mindie --version --json`, `mindie --help`
    if cmd_tokens[0].startswith("-"):
        allowed_top = {"-h", "--help", "-V", "--version", "--schema", "--json"}
        bad = [tok for tok in cmd_tokens if tok not in allowed_top]
        if bad:
            return [f"{rel_file}:{lineno}: unknown top-level flag(s) {bad} in `{raw_cmd}`"]
        return []

    node_path, remaining = _resolve_command_node(cmd_tokens, discovered)
    if node_path is None:
        return [f"{rel_file}:{lineno}: unknown command {cmd_tokens[0]!r} in `{raw_cmd}`"]
    node = discovered[node_path]

    # Handle `<cmd> --schema` / `--help` directly (valid on every command node).
    sep = remaining.index("--") if "--" in remaining else len(remaining)
    pre_rem = remaining[:sep]
    if any(tok in {"--schema", "--help", "-h"} for tok in pre_rem):
        return []

    # Reference fragment check (never skipped on parse error — strictly validated).
    raw_node_path, raw_remaining = _resolve_command_node(raw_cmd_tokens, discovered)
    if _is_reference_fragment(raw_cmd_tokens, raw_remaining if raw_node_path is not None else remaining, node):
        if from_fence and not any(tok.startswith(("<", "[")) or tok == "..." for tok in raw_cmd_tokens):
            # In fenced blocks, bare complete examples with no metasyntax MUST still pass full parse_args
            # unless they are genuinely argumentless commands (like `mindie workflow list --json`).
            pass
        else:
            return _validate_reference_fragment(
                rel_file, lineno, raw_cmd, node, raw_remaining, extra_validators=extra_validators
            )

    # Full executable parse against the REAL leaf parser!
    # Handle `lease run` / `lease compile` trailing `-- <cmd>` the same way coord.cli executes it.
    parse_argv = list(remaining)
    trailing_cmd: list[str] = []
    if node_path in {("lease", "run"), ("lease", "compile")} and "--" in parse_argv:
        dash_idx = parse_argv.index("--")
        trailing_cmd = parse_argv[dash_idx + 1 :]
        parse_argv = parse_argv[:dash_idx]

    # Handle profiler `capture` where `--` precedes positional command tokens.
    err_buf = io.StringIO()
    out_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            ns = node.parser.parse_args(parse_argv)
    except SystemExit as exc:
        if exc.code == 0:
            return []
        detail = (err_buf.getvalue() or out_buf.getvalue()).strip().splitlines()
        msg = detail[-1] if detail else f"argparse exited {exc.code}"
        return [f"{rel_file}:{lineno}: argparse rejected `{raw_cmd}` on {' '.join(node_path)!r}: {msg}"]
    except Exception as exc:
        return [f"{rel_file}:{lineno}: parser rejected `{raw_cmd}` on {' '.join(node_path)!r}: {exc}"]

    if trailing_cmd:
        ns.command = list(getattr(ns, "command", []) or []) + trailing_cmd

    # Guide topic validation when `guide show <topic>` is executable.
    if node_path == ("guide",):
        from mindie_agent.cli.guide import GUIDE_TOPICS

        valid_topics = {topic for topic, _ in GUIDE_TOPICS}
        action = str(getattr(ns, "action", "list"))
        topic = getattr(ns, "topic", None)
        if action == "show" and topic not in valid_topics:
            return [f"{rel_file}:{lineno}: unknown guide topic {topic!r} in `{raw_cmd}` (valid: {sorted(valid_topics)})"]
        if action not in {"list", "show"} and action not in valid_topics:
            return [f"{rel_file}:{lineno}: unknown guide action/topic {action!r} in `{raw_cmd}`"]

    # Shared pure arg-combo validation (catches `--kind shared --ablate-all`, etc.!).
    try:
        validate_command_combo(node_path, ns, extra_validators=extra_validators)
    except ValueError as exc:
        return [f"{rel_file}:{lineno}: invalid argument combination in `{raw_cmd}` ({' '.join(node_path)}): {exc}"]

    return []


def _extract_doc_table_subcommands(doc_text: str) -> dict[str, set[str]]:
    """Extract documented subcommand names per family from the CLI reference tables in docs/cli-and-mcp*.md."""
    found: dict[str, set[str]] = {}
    for line in doc_text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip().replace(r"\|", "|") for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if len(cells) < 3:
            continue
        cmd_cell = cells[0]
        sub_cell = cells[1]
        if len(cells) >= 4 and ("`mindie " in cells[1] or "`mindie-agent " in cells[1]):
            cmd_cell = cells[1]
            sub_cell = cells[2]
        m = re.search(r"`mindie(?:-agent)?\s+([a-z-]+)`", cmd_cell)
        if m is None:
            continue
        family = m.group(1)
        if family not in _DOC_TABLE_FAMILIES:
            continue
        # Remove parenthetical flag notes like `（支持 `--json`）` or `(`--json`)` before scanning subcommand tokens.
        cleaned_cell = re.sub(r"（[^）]*）", "", sub_cell)
        cleaned_cell = re.sub(r"\[[^\]]*\]", "", cleaned_cell)
        cleaned_cell = re.sub(r"\([^)]*--[^)]*\)", "", cleaned_cell)
        cleaned_cell = re.sub(r"--[a-z0-9-]+", "", cleaned_cell)
        # Extract tokens inside backticks only so English prose words like "and" are excluded.
        tokens: set[str] = set()
        for code_span in _INLINE_CODE_RE.findall(cleaned_cell):
            span_clean = re.sub(r"\[[^\]]*\]", "", code_span)
            span_clean = re.sub(r"<[^>]*>", "", span_clean)
            span_clean = re.sub(r"--[a-z0-9-]+(?:\s+[A-Za-z0-9_<>:|.-]+)?", "", span_clean)
            for part in re.split(r"[|,\s/()]+", span_clean):
                tok = part.strip()
                if tok and _TABLE_SUBCMD_TOKEN_RE.fullmatch(tok):
                    tokens.add(tok)
        if tokens:
            found[family] = tokens
    return found


def check_bilingual_cli_docs(
    root: Path,
    discovered: Mapping[tuple[str, ...], DiscoveredCommand],
    alias_map: Mapping[str, str],
    extra_validators: Mapping[tuple[str, ...], Any],
) -> tuple[int, list[str]]:
    """Validate docs/cli-and-mcp.md and docs/cli-and-mcp.en.md against the real parser tree."""
    violations: list[str] = []
    zh_path = root / "docs" / "cli-and-mcp.md"
    en_path = root / "docs" / "cli-and-mcp.en.md"
    if not zh_path.is_file() or not en_path.is_file():
        return 0, ["missing docs/cli-and-mcp.md or docs/cli-and-mcp.en.md"]

    zh_text = zh_path.read_text(encoding="utf-8")
    en_text = en_path.read_text(encoding="utf-8")
    zh_h2 = _count_h2(zh_text)
    en_h2 = _count_h2(en_text)
    if zh_h2 != en_h2:
        violations.append(f"docs/cli-and-mcp.md ({zh_h2} H2) != docs/cli-and-mcp.en.md ({en_h2} H2)")

    checked_cmds = 0
    for doc_path, doc_text in ((zh_path, zh_text), (en_path, en_text)):
        rel = doc_path.relative_to(root).as_posix()

        # Check internal #anchor links resolve to existing headings.
        slugs = _extract_heading_slugs(doc_text)
        for match in _ANCHOR_LINK_RE.finditer(_strip_fences(doc_text)):
            anchor = match.group(1).strip().lower()
            if anchor and anchor not in slugs:
                violations.append(f"{rel}: broken internal anchor link #{anchor}")

        # Check canonical subcommand tables bidirectionally against real parsers.
        doc_tables = _extract_doc_table_subcommands(doc_text)
        for family in _DOC_TABLE_FAMILIES:
            node = discovered.get((family,))
            if node is None or not node.subcommands:
                continue
            real_subs = set(node.subcommands)
            # For `remote`, table also lists nested leaf words (`setup`, `forget`, `manifest`, `pull`, `push`)
            # inside `auth (setup|status|forget)` and `artifact (manifest|pull|push)`.
            nested_subs: set[str] = set()
            for sub in real_subs:
                sub_node = discovered.get((family, sub))
                if sub_node is not None:
                    nested_subs.update(sub_node.subcommands)

            documented = doc_tables.get(family)
            if documented is None:
                violations.append(f"{rel}: missing CLI reference table row for `mindie {family}`")
                continue

            stale = sorted(documented - real_subs - nested_subs)
            missing = sorted(real_subs - documented)
            if stale:
                violations.append(
                    f"{rel}: stale/non-existent subcommand(s) in `mindie {family}` table: {stale}"
                )
            if missing:
                violations.append(
                    f"{rel}: undocumented canonical subcommand(s) in `mindie {family}` table: {missing}"
                )

        # Validate every extracted command snippet in the doc.
        for lineno, cmd, from_fence in _extract_markdown_commands(doc_text):
            checked_cmds += 1
            violations.extend(
                validate_command_snippet(
                    rel,
                    lineno,
                    cmd,
                    from_fence=from_fence,
                    discovered=discovered,
                    alias_map=alias_map,
                    extra_validators=extra_validators,
                )
            )

    return checked_cmds, violations


def check_anti_hardcoding(rel_file: str, text: str) -> list[str]:
    """Reject hardcoded model/workload/parallelism dogma in generic decision guidance."""
    violations: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        # Skip URL repo catalog rows and fenced code examples.
        stripped = line.strip()
        if "https://" in stripped or "http://" in stripped:
            continue
        for rule_name, pattern in _ANTI_HARDCODING_PATTERNS:
            match = pattern.search(line)
            if match is not None:
                violations.append(
                    f"{rel_file}:{lineno}: anti-hardcoding guard [{rule_name}] matched {match.group(0)!r}"
                )
    return violations


def check_guides_and_skills(
    root: Path,
    discovered: Mapping[tuple[str, ...], DiscoveredCommand],
    alias_map: Mapping[str, str],
    extra_validators: Mapping[tuple[str, ...], Any],
) -> tuple[int, int, list[str]]:
    """Validate all 6 guides in mindie_agent/_guides/ and all skills/**/SKILL.md."""
    from mindie_agent.cli.guide import GUIDE_TOPICS

    violations: list[str] = []
    guides_dir = root / "mindie_agent" / "_guides"
    expected_guides = {f"{topic}.md" for topic, _ in GUIDE_TOPICS}
    actual_guides = {p.name for p in guides_dir.glob("*.md")} if guides_dir.is_dir() else set()
    if actual_guides != expected_guides:
        violations.append(
            f"mindie_agent/_guides mismatch: expected {sorted(expected_guides)}, found {sorted(actual_guides)}"
        )

    guide_cmds = 0
    for name in sorted(actual_guides):
        fp = guides_dir / name
        rel = fp.relative_to(root).as_posix()
        text = fp.read_text(encoding="utf-8")
        violations.extend(check_anti_hardcoding(rel, text))
        for lineno, cmd, from_fence in _extract_markdown_commands(text):
            guide_cmds += 1
            violations.extend(
                validate_command_snippet(
                    rel,
                    lineno,
                    cmd,
                    from_fence=from_fence,
                    discovered=discovered,
                    alias_map=alias_map,
                    extra_validators=extra_validators,
                )
            )

    skill_cmds = 0
    skills_root = root / "skills"
    skill_files = sorted(skills_root.rglob("SKILL.md")) if skills_root.is_dir() else []
    if not skill_files:
        violations.append("no skills/**/SKILL.md found")
    for fp in skill_files:
        rel = fp.relative_to(root).as_posix()
        text = fp.read_text(encoding="utf-8")
        violations.extend(check_anti_hardcoding(rel, text))
        for lineno, cmd, from_fence in _extract_markdown_commands(text):
            skill_cmds += 1
            violations.extend(
                validate_command_snippet(
                    rel,
                    lineno,
                    cmd,
                    from_fence=from_fence,
                    discovered=discovered,
                    alias_map=alias_map,
                    extra_validators=extra_validators,
                )
            )

    return guide_cmds, skill_cmds, violations


def check_plugins_and_exports(root: Path) -> tuple[int, list[str]]:
    """Verify all 9 host plugins via compile_all_plugins(..., check_only=True) + host-specific assertions + exports."""
    import mindie_agent.profiler as profiler_pkg
    from mindie_agent.install import plugins_gen
    from mindie_agent.install.api import ALL_HOST_IDS

    violations: list[str] = []

    # Public profiler lazy-export parity check.
    lazy_keys = set(profiler_pkg._LAZY_EXPORTS.keys())
    all_keys = set(profiler_pkg.__all__)
    eager_allowed = {"ProfilerError", "ProfilerQueryError", "ProfilerSchemaError", "ProfilerUsageError", "__version__"}
    missing_from_all = sorted(lazy_keys - all_keys)
    unbacked_in_all = sorted(all_keys - lazy_keys - eager_allowed)
    if missing_from_all:
        violations.append(f"mindie_agent/profiler/__init__.py _LAZY_EXPORTS missing from __all__: {missing_from_all}")
    if unbacked_in_all:
        violations.append(f"mindie_agent/profiler/__init__.py __all__ entries missing from _LAZY_EXPORTS: {unbacked_in_all}")

    ssot_path = root / "plugins" / "ssot.yaml"
    generated_dir = root / "plugins" / "generated"
    if not ssot_path.is_file():
        return 0, [*violations, "missing plugins/ssot.yaml"]

    ssot_cfg = plugins_gen.load_ssot(ssot_path)
    ssot_hosts = tuple(ssot_cfg.hosts.keys())
    if set(ssot_hosts) != set(ALL_HOST_IDS):
        violations.append(
            f"plugins/ssot.yaml hosts {sorted(ssot_hosts)} != ALL_HOST_IDS {sorted(ALL_HOST_IDS)}"
        )

    report = plugins_gen.compile_all_plugins(
        output_dir=generated_dir,
        ssot_path=ssot_path,
        check_only=True,
    )
    if not report.ok:
        for drifted in report.files_drifted[:20]:
            violations.append(f"plugins/generated drift (re-run plugins_gen): {drifted}")
        for extra in report.files_extra[:20]:
            violations.append(f"plugins/generated extra unowned file: {extra}")

    # Preserve host-specific assertions (never require cross-host identity!).
    src_swarm_path = root / "skills" / "mindie-swarm" / "SKILL.md"
    src_swarm = src_swarm_path.read_text(encoding="utf-8") if src_swarm_path.is_file() else ""
    for hid in ALL_HOST_IDS:
        matches = list((generated_dir / hid).rglob("mindie-swarm/SKILL.md"))
        if len(matches) != 1:
            violations.append(f"plugins/generated/{hid}: expected 1 mindie-swarm/SKILL.md, found {len(matches)}")
            continue
        rendered = matches[0].read_text(encoding="utf-8")
        if f"**Host runtime ({hid})**:" not in rendered:
            violations.append(f"plugins/generated/{hid}: missing host-specific runtime marker '**Host runtime ({hid})**:'")
        expected_tok = _EXPECTED_HOST_RUNTIME_TOKENS.get(hid)
        if expected_tok and expected_tok not in rendered:
            violations.append(f"plugins/generated/{hid}: missing expected host token {expected_tok!r}")
        if hid in _DISABLE_MODEL_INVOCATION_HOSTS:
            if "disable-model-invocation: true\n" not in rendered:
                violations.append(f"plugins/generated/{hid}: missing 'disable-model-invocation: true'")
        else:
            if "disable-model-invocation:" in rendered:
                violations.append(f"plugins/generated/{hid}: unexpected 'disable-model-invocation:' frontmatter")
        if hid == "codex":
            openai_yaml = generated_dir / "codex" / "plugins" / "mindie-agent" / "skills" / "mindie-swarm" / "agents" / "openai.yaml"
            if not openai_yaml.is_file() or "allow_implicit_invocation: false" not in openai_yaml.read_text(encoding="utf-8"):
                violations.append("plugins/generated/codex: missing openai.yaml allow_implicit_invocation: false")
        if src_swarm:
            expected_bytes = plugins_gen._render_on_demand_skill_for_host(hid, "mindie-swarm", src_swarm).encode("utf-8")
            if matches[0].read_bytes() != expected_bytes:
                violations.append(f"plugins/generated/{hid}: mindie-swarm/SKILL.md out of sync with skills/mindie-swarm/SKILL.md")
        core_matches = list((generated_dir / hid).rglob("mindie-agent/SKILL.md"))
        if core_matches:
            from mindie_agent.cli.main import SUBCOMMAND_ROUTES

            core_text = core_matches[0].read_text(encoding="utf-8")
            for brace_group in re.findall(r"mindie-agent\s+\{([^}]+)\}", core_text):
                for cmd_name in brace_group.split(","):
                    tok = cmd_name.strip()
                    if tok and tok not in SUBCOMMAND_ROUTES:
                        violations.append(f"plugins/generated/{hid}: unknown command {tok!r} in mindie-agent/SKILL.md")

    return len(ALL_HOST_IDS), violations


def check_repo(root: Path) -> AlignmentReport:
    """Run all 4 surface alignment checks against ``root``."""
    resolved = root.resolve()
    _ensure_repo_on_path(resolved)
    from mindie_agent.cli.main import _CANONICAL_ALIAS_MAP

    discovered, violations = discover_all_command_parsers(resolved)
    extra_validators = discover_extra_combo_validators()
    inventory = build_surface_inventory(resolved, discovered, extra_validators)

    doc_cmds, doc_v = check_bilingual_cli_docs(resolved, discovered, _CANONICAL_ALIAS_MAP, extra_validators)
    violations.extend(doc_v)

    guide_cmds, skill_cmds, gs_v = check_guides_and_skills(
        resolved, discovered, _CANONICAL_ALIAS_MAP, extra_validators
    )
    violations.extend(gs_v)

    host_count, plug_v = check_plugins_and_exports(resolved)
    violations.extend(plug_v)

    violations.extend(check_inventory_coverage(resolved, inventory))
    violations.extend(check_command_scoped_doc_flag_coverage(resolved, discovered, _CANONICAL_ALIAS_MAP))
    violations.extend(check_example_contracts(resolved, discovered, _CANONICAL_ALIAS_MAP))

    return AlignmentReport(
        ok=not violations,
        discovered_commands=len(discovered),
        checked_doc_commands=doc_cmds,
        checked_guide_commands=guide_cmds,
        checked_skill_commands=skill_cmds,
        checked_hosts=host_count,
        violations=tuple(violations),
        inventory_leaves=int(inventory["leaf_commands"]),
    )


def run_self_test(root: Path) -> int:
    """Verify the gate catches every negative veto case and accepts valid snippets."""
    _ensure_repo_on_path(root)
    from mindie_agent.cli.main import _CANONICAL_ALIAS_MAP

    discovered, disc_v = discover_all_command_parsers(root)
    assert not disc_v, f"self-test parser discovery failed: {disc_v}"
    extra = discover_extra_combo_validators()

    # Veto 1: old stack.md:61 `--kind shared --ablate-all` MUST be caught!
    bad_ablate = validate_command_snippet(
        "stack.md",
        61,
        'mindie-agent kernel build --source "$SRC" --kind shared --output "$OUT" --ablate-all --json',
        from_fence=False,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )
    assert bad_ablate and any("--kind shared" in msg for msg in bad_ablate), f"failed to catch --kind shared --ablate-all: {bad_ablate}"

    # Positive 1: fixed `--kind elf ... --sku ... --ablate-all` MUST pass!
    good_ablate = validate_command_snippet(
        "stack.md",
        61,
        'mindie-agent kernel build --kind elf --source "$SRC" --sku Ascend950DT_9582 --entry "$ENTRY" --abi "$ABI" --output "$OUT" --ablate-all --json',
        from_fence=False,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )
    assert not good_ablate, f"fixed --kind elf --ablate-all failed: {good_ablate}"

    # Veto 2: profiler op-pipe mixing --collect and --biu-db MUST be caught!
    bad_op_pipe = validate_command_snippet(
        "profile.md",
        30,
        'mindie-agent profiler op-pipe --biu-db "$BIU_DB" --collect npu-compute -- python3 "$BENCH"',
        from_fence=False,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )
    assert bad_op_pipe, "failed to catch mixed --biu-db + --collect"

    # Positive 2: valid profiler op-pipe read-only & --flag=-lineinfo & -- tail args MUST pass!
    good_op_pipe = validate_command_snippet(
        "profile.md",
        30,
        'mindie-agent profiler op-pipe --ablation-json "$ABLATION" --json',
        from_fence=False,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )
    assert not good_op_pipe, f"valid op-pipe failed: {good_op_pipe}"

    good_lineinfo = validate_command_snippet(
        "stack.md",
        58,
        'mindie-agent kernel build --source "$SRC" --kind shared --output "$OUT" --flag=-lineinfo --json',
        from_fence=False,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )
    assert not good_lineinfo, f"valid --flag=-lineinfo failed: {good_lineinfo}"

    # Veto 3: unknown flag & unknown choice in reference fragment MUST be caught (zero silent skips)!
    bad_ref_flag = validate_command_snippet(
        "guide.md",
        10,
        "mindie-agent profiler op-pipe --nonexistent-flag <path>",
        from_fence=False,
        discovered=discovered,
        alias_map=_CANONICAL_ALIAS_MAP,
        extra_validators=extra,
    )
    assert bad_ref_flag, "failed to catch unknown flag in reference fragment"

    # Veto 4: anti-hardcoding catches dogma while allowing ABI alignment constants.
    dogma_hits = check_anti_hardcoding("test.md", "Always use TP=8 on every model.\n")
    assert dogma_hits, "failed to catch hardcoded parallelism dogma"
    abi_ok = check_anti_hardcoding("test.md", "Align buffers to 32B boundaries on Ascend 950 dav-3510.\n")
    assert not abi_ok, f"false positive on ABI alignment: {abi_ok}"

    # Veto 5 (R49/R2-30): leaf-level surface inventory + command-scoped doc flag coverage + producer/consumer contracts.
    inventory = build_surface_inventory(root, discovered, extra)
    assert inventory["schema"] == SURFACE_INVENTORY_SCHEMA
    for leaf in ("factors", "record", "list", "show", "serving-accept"):
        assert f"exp factor-contrast {leaf}" in inventory["commands"]
    assert not check_inventory_coverage(root, inventory), "clean repo failed inventory coverage"
    assert not check_command_scoped_doc_flag_coverage(root, discovered, _CANONICAL_ALIAS_MAP), (
        "clean repo failed command-scoped per-parser flag coverage"
    )
    assert not check_example_contracts(root, discovered, _CANONICAL_ALIAS_MAP), (
        "clean repo failed producer/consumer example contracts"
    )

    print("check_surface_alignment self-test: PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="4D Mechanical Surface Alignment Gate.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root.")
    parser.add_argument("--json", action="store_true", help="Emit JSON report.")
    parser.add_argument("--emit-inventory", action="store_true", help="Emit machine-readable mindie-surface-inventory/1 JSON.")
    parser.add_argument("--inventory-out", type=Path, default=None, help="Write machine-readable surface inventory JSON to path.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in positive/negative self-tests.")
    args = parser.parse_args(argv)

    resolved_root = args.root.resolve()
    if args.self_test:
        return run_self_test(resolved_root)

    if args.emit_inventory or args.inventory_out is not None:
        discovered, disc_v = discover_all_command_parsers(resolved_root)
        if disc_v:
            for item in disc_v:
                sys.stderr.write(f"  - {item}\n")
            return 1
        inventory = build_surface_inventory(resolved_root, discovered, discover_extra_combo_validators())
        inv_text = json.dumps(inventory, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        if args.inventory_out is not None:
            args.inventory_out.parent.mkdir(parents=True, exist_ok=True)
            args.inventory_out.write_text(inv_text, encoding="utf-8", newline="\n")
        if args.emit_inventory:
            sys.stdout.write(inv_text)
            return 0

    report = check_repo(resolved_root)
    if args.json:
        sys.stdout.write(json.dumps(asdict(report), indent=2, ensure_ascii=False) + "\n")
    elif report.ok:
        sys.stdout.write(
            f"SURFACE_ALIGNMENT_VERDICT=PASS commands={report.discovered_commands} "
            f"docs={report.checked_doc_commands} guides={report.checked_guide_commands} "
            f"skills={report.checked_skill_commands} hosts={report.checked_hosts}\n"
        )
    else:
        sys.stderr.write(f"SURFACE_ALIGNMENT_VERDICT=FAIL violations={len(report.violations)}\n")
        for item in report.violations:
            sys.stderr.write(f"  - {item}\n")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
