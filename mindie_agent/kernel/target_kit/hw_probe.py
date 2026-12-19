# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pulled-forward minimal NPU hardware counter reader, capability probe & path verifier.

[Role]
  Provide standalone target-side hardware observation helpers inside
  ``mindie_agent.kernel.target_kit`` so Wave 2 real Cube / Fixpipe / L1-resident /
  5-PIPE kernels can be falsifiably verified against actual hardware counters
  (``npu-compute``, ``msprof``, ``npu-smi``) and static ELF disassembly WITHOUT
  importing ``mindie_agent.profiler``.

[Invariants]
  * Strictly isolated from ``mindie_agent.profiler`` (imports only stdlib,
    ``mindie_agent.contracts``, ``mindie_agent.core``, and ``mindie_agent.kernel``).
  * Distinguishes ``value`` vs ``measured_zero`` vs ``unobserved`` vs
    ``not_applicable`` on every parsed metric; never treats ``NA`` or missing
    counters as zero or verified.
  * Uninstrumented timing checks fail closed if ``shares_raw_run=True``.
  * All subprocesses route through ``mindie_agent.core.process.run_owned`` with
    bounded deadlines and explicit ``TimeoutError`` propagation.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import re
import shlex
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from mindie_agent.contracts.ascend_smi import parse_npu_smi_info
from mindie_agent.contracts.hw_probe import (
    ElfDisassemblyDiff,
    HardwarePathVerification,
    HwCounterCaptureReport,
    HwObservationCapabilities,
    HwPathVerdict,
    HwToolProbeResult,
    IndependentTimingCheck,
    NpuSmiUsageSnapshot,
    PipeAblationVerification,
)
from mindie_agent.contracts.kernel import ABLATION_PIPES, resolve_scaffold_sku
from mindie_agent.contracts.op_pipe import (
    MetricValue,
    metric_from_number,
    metric_unobserved,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned

_MISSING_TOKENS: frozenset[str] = frozenset({"", "na", "n/a", "nan", "none", "-", "--", "null", "unsupported"})
_PERCENT_RE = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*%\s*$")
_FLOAT_RE = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$")
_SMI_KV_RE = re.compile(r"^\s*([^:]+?)\s*:\s*(.+?)\s*$")
_DISASM_LINE_RE = re.compile(r"^\s*[0-9a-fA-F]+:\s+")

# Canonical op_summary.csv / kernel_details.csv pipe counter columns emitted by msprof / torch_npu.profiler
_MSPROF_PIPE_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("aic_mac_ratio", "ratio", "ratio"),
    ("aic_mac_time(us)", "us", "us"),
    ("aic_mte1_ratio", "ratio", "ratio"),
    ("aic_mte2_ratio", "ratio", "ratio"),
    ("aic_mte2_time(us)", "us", "us"),
    ("aic_fixpipe_ratio", "ratio", "ratio"),
    ("aic_fixpipe_time(us)", "us", "us"),
    ("aic_scalar_ratio", "ratio", "ratio"),
    ("aiv_vec_ratio", "ratio", "ratio"),
    ("aiv_vec_time(us)", "us", "us"),
    ("aiv_mte2_ratio", "ratio", "ratio"),
    ("aiv_mte2_time(us)", "us", "us"),
    ("aiv_mte3_ratio", "ratio", "ratio"),
    ("aiv_mte3_time(us)", "us", "us"),
    ("aiv_scalar_ratio", "ratio", "ratio"),
    ("mac_ratio", "ratio", "ratio"),
    ("mac_time(us)", "us", "us"),
    ("mte1_ratio", "ratio", "ratio"),
    ("mte2_ratio", "ratio", "ratio"),
    ("mte2_time(us)", "us", "us"),
    ("mte3_ratio", "ratio", "ratio"),
    ("mte3_time(us)", "us", "us"),
    ("fixpipe_ratio", "ratio", "ratio"),
    ("fixpipe_time(us)", "us", "us"),
    ("vec_ratio", "ratio", "ratio"),
    ("vec_time(us)", "us", "us"),
    ("scalar_ratio", "ratio", "ratio"),
    ("Task Duration(us)", "us", "us"),
    ("Duration(us)", "us", "us"),
)

# Mapping from 5-PIPE ablation names to expected observed counter tokens (substring match, lowercase).
PIPE_TO_COUNTER_HINTS: Mapping[str, tuple[str, ...]] = {
    "mte2": ("mte2", "gm2l1", "gm2ub", "hbm_read"),
    "cube": ("mac", "cube", "mma", "aic_mac"),
    "fixpipe": ("fixpipe", "l0c", "fix_pipe"),
    "vec": ("vec", "vector", "aiv_vec", "simd"),
    "mte3": ("mte3", "ub2gm", "hbm_write"),
}


def _resolve_tool_path(tool_name: str) -> str | None:
    found = shutil.which(tool_name)
    if found:
        return str(Path(found).absolute())
    cann_roots = [
        os.environ.get("ASCEND_HOME_PATH", ""),
        os.environ.get("ASCEND_TOOLKIT_HOME", ""),
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/cann",
    ]
    for root in cann_roots:
        if not root:
            continue
        base = Path(root)
        for rel in (
            f"bin/{tool_name}",
            f"tools/profiler/bin/{tool_name}",
            f"tools/npu_compute/bin/{tool_name}",
            f"toolkit/tools/profiler/bin/{tool_name}",
            f"compiler/ccec_compiler/bin/{tool_name}",
        ):
            cand = base / rel
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand.absolute())
    return None


def _probe_binary(
    tool_name: str,
    *,
    version_args: tuple[str, ...] = ("--version",),
    section_args: tuple[str, ...] | None = None,
    timeout_s: float = 8.0,
) -> HwToolProbeResult:
    path = _resolve_tool_path(tool_name)
    if path is None:
        return HwToolProbeResult(
            tool_name=tool_name,
            available=False,
            detail=f"{tool_name} not found in PATH or CANN installation roots",
        )
    done = run_owned(
        ProcessSpec(
            (path, *version_args),
            Deadline.from_timeout(timeout_s),
            cwd=Path(path).parent,
            max_capture_bytes=128 * 1024,
        )
    )
    if done.timed_out:
        return HwToolProbeResult(
            tool_name=tool_name,
            available=False,
            path=path,
            detail=f"{tool_name} version probe timed out after {timeout_s:.1f}s",
        )
    out = done.stdout.decode("utf-8", errors="replace").strip()
    err = done.stderr.decode("utf-8", errors="replace").strip()
    combined = out or err
    version_line = combined.splitlines()[0].strip() if combined else ""
    if done.exit_code != 0 and not version_line:
        return HwToolProbeResult(
            tool_name=tool_name,
            available=False,
            path=path,
            detail=f"{tool_name} exited with rc={done.exit_code}",
        )
    sections: list[str] = []
    if section_args is not None:
        sec_done = run_owned(
            ProcessSpec(
                (path, *section_args),
                Deadline.from_timeout(timeout_s),
                cwd=Path(path).parent,
                max_capture_bytes=256 * 1024,
            )
        )
        if not sec_done.timed_out and sec_done.exit_code == 0:
            sec_text = sec_done.stdout.decode("utf-8", errors="replace")
            for line in sec_text.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith(("-", "=", "#")):
                    continue
                token = stripped.split()[0].rstrip(":")
                if (
                    token
                    and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{1,63}", token)
                    and token.lower() not in {"section", "sections", "name", "description", "available"}
                ):
                    sections.append(token)
    return HwToolProbeResult(
        tool_name=tool_name,
        available=True,
        path=path,
        version=version_line or "unknown",
        supported_sections=tuple(dict.fromkeys(sections)),
        detail="available",
    )


def _detect_sku_via_smi(smi_path: str | None, timeout_s: float = 8.0) -> tuple[str | None, str]:
    if not smi_path:
        return None, "npu-smi path unavailable"
    done = run_owned(
        ProcessSpec(
            (smi_path, "info"),
            Deadline.from_timeout(timeout_s),
            cwd=Path(smi_path).parent,
            max_capture_bytes=256 * 1024,
        )
    )
    if done.timed_out or done.exit_code != 0:
        return None, f"npu-smi info failed (rc={done.exit_code}, timed_out={done.timed_out})"
    text = done.stdout.decode("utf-8", errors="replace")
    try:
        parsed = parse_npu_smi_info(text)
    except ValueError as exc:
        return None, f"npu-smi info parse failed: {exc}"
    for dev in parsed.devices:
        if dev.soc_name:
            try:
                return resolve_scaffold_sku(dev.soc_name), ""
            except ValueError:
                return dev.soc_name, f"unmapped soc_name={dev.soc_name}"
    return None, "no soc_name present in npu-smi info output"


def probe_hw_observation_capabilities(
    *,
    timeout_s: float = 8.0,
) -> HwObservationCapabilities:
    """Probe available hardware counter, usage, and disassembly tools on the target host."""
    npu_compute = _probe_binary(
        "npu-compute",
        version_args=("--version",),
        section_args=("--list-sections",),
        timeout_s=timeout_s,
    )
    msprof = _probe_binary("msprof", version_args=("--version",), timeout_s=timeout_s)
    npu_smi = _probe_binary("npu-smi", version_args=("info", "-t", "board", "-i", "0"), timeout_s=timeout_s)
    if not npu_smi.available and npu_smi.path is not None:
        # Fallback to `npu-smi info` in environments where `-t board` requires elevated privileges.
        npu_smi = _probe_binary("npu-smi", version_args=("info",), timeout_s=timeout_s)

    objdump = _probe_binary("llvm-objdump", version_args=("--version",), timeout_s=timeout_s)
    if not objdump.available:
        objdump = _probe_binary("objdump", version_args=("--version",), timeout_s=timeout_s)

    detected_sku: str | None = None
    if npu_smi.available:
        detected_sku, sku_note = _detect_sku_via_smi(npu_smi.path, timeout_s=timeout_s)
        if sku_note and npu_smi.detail == "available":
            npu_smi = HwToolProbeResult(
                tool_name=npu_smi.tool_name,
                available=npu_smi.available,
                path=npu_smi.path,
                version=npu_smi.version,
                supported_sections=npu_smi.supported_sections,
                detail=f"available ({sku_note})",
            )
    return HwObservationCapabilities(
        detected_sku=detected_sku,
        npu_compute=npu_compute,
        msprof=msprof,
        npu_smi=npu_smi,
        objdump=objdump,
        can_capture_pipe_counters=npu_compute.available or msprof.available,
        can_capture_smi_usage=npu_smi.available,
        can_disassemble=objdump.available,
    )


def _parse_numeric_cell(raw: str) -> tuple[float | None, str]:
    """Return (parsed_value, detected_unit) or (None, '') for NA/missing tokens."""
    cleaned = raw.strip()
    if cleaned.lower() in _MISSING_TOKENS:
        return None, ""
    pct_match = _PERCENT_RE.match(cleaned)
    if pct_match:
        val = float(pct_match.group(1))
        return (val if math.isfinite(val) else None), "%"
    flt_match = _FLOAT_RE.match(cleaned)
    if flt_match:
        val = float(flt_match.group(1))
        return (val if math.isfinite(val) else None), ""
    return None, ""


def parse_npu_smi_usage_snapshot(
    text: str,
    *,
    device_id: int = 0,
    timestamp_ns: int | None = None,
) -> NpuSmiUsageSnapshot:
    """Parse ``npu-smi info -t usages -i <device_id>`` output into a typed usage snapshot."""
    if not isinstance(text, str):
        raise ValueError("npu-smi usage text must be a string")
    kv: dict[str, float] = {}
    for line in text.splitlines():
        match = _SMI_KV_RE.match(line)
        if not match:
            continue
        raw_key = " ".join(match.group(1).strip().lower().replace("_", " ").split())
        raw_val = match.group(2).strip()
        num, _unit = _parse_numeric_cell(raw_val.split()[0] if raw_val.split() else "")
        if num is None:
            continue
        kv[raw_key] = num

    def _pick(*aliases: str) -> float | None:
        for alias in aliases:
            for key, val in kv.items():
                if alias in key:
                    return val
        return None

    return NpuSmiUsageSnapshot(
        device_id=device_id,
        aicore_pct=_pick("aicore usage rate"),
        aivector_pct=_pick("aivector usage rate", "vectorcore usage rate"),
        aicube_pct=_pick("aicube usage rate", "cube usage rate"),
        hbm_usage_pct=_pick("hbm usage rate"),
        hbm_bandwidth_pct=_pick("hbm bandwidth usage rate"),
        aicpu_pct=_pick("aicpu usage rate"),
        ctrlcpu_pct=_pick("ctrlcpu usage rate"),
        timestamp_ns=time.time_ns() if timestamp_ns is None else int(timestamp_ns),
    )


def capture_npu_smi_usage_snapshot(
    *,
    device_id: int = 0,
    timeout_s: float = 10.0,
) -> NpuSmiUsageSnapshot:
    """Capture one live ``npu-smi info -t usages -i <device_id>`` snapshot."""
    if type(device_id) is not int or device_id < 0:
        raise ValueError(f"device_id must be a non-negative integer, got {device_id!r}")
    smi_path = _resolve_tool_path("npu-smi")
    if smi_path is None:
        raise FileNotFoundError("npu-smi executable not found in PATH")
    done = run_owned(
        ProcessSpec(
            (smi_path, "info", "-t", "usages", "-i", str(device_id)),
            Deadline.from_timeout(timeout_s),
            cwd=Path(smi_path).parent,
            max_capture_bytes=128 * 1024,
        )
    )
    if done.timed_out:
        raise TimeoutError(f"npu-smi info -t usages -i {device_id} timed out")
    if done.exit_code != 0:
        err = done.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"npu-smi usages query failed (rc={done.exit_code}): {err}")
    return parse_npu_smi_usage_snapshot(
        done.stdout.decode("utf-8", errors="replace"),
        device_id=device_id,
    )


def parse_npu_compute_csv_metrics(
    csv_text: str,
    *,
    tool_version: str = "unknown",
    section: str = "PipeUtilization",
    kernel_filter: str = "",
    sampling_scope: str = "npu-compute-csv",
) -> tuple[MetricValue, ...]:
    """Parse ``npu-compute`` exported CSV rows preserving measured_zero vs unobserved."""
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        return ()
    headers = [h.strip() for h in reader.fieldnames if h is not None]
    header_map = {h.lower(): h for h in headers}
    name_col = (
        header_map.get("metric name")
        or header_map.get("metric")
        or header_map.get("name")
    )
    val_col = (
        header_map.get("metric value")
        or header_map.get("value")
        or header_map.get("avg")
    )
    unit_col = header_map.get("metric unit") or header_map.get("unit")
    kernel_col = (
        header_map.get("kernel name")
        or header_map.get("op name")
        or header_map.get("kernel")
    )
    section_col = header_map.get("section name") or header_map.get("section")

    metrics: list[MetricValue] = []
    if name_col and val_col:
        # Tall metric format: Metric Name, Metric Unit, Metric Value
        for row in reader:
            if kernel_filter and kernel_col:
                kname = (row.get(kernel_col) or "").strip()
                if kernel_filter not in kname:
                    continue
            mname = (row.get(name_col) or "").strip()
            if not mname:
                continue
            sec_val = (row.get(section_col) or section).strip() if section_col else section
            raw_unit = (row.get(unit_col) or "").strip() if unit_col else ""
            raw_val = (row.get(val_col) or "").strip()
            parsed, detected_unit = _parse_numeric_cell(raw_val)
            eff_raw_unit = raw_unit or detected_unit or "raw"
            if parsed is None:
                metrics.append(
                    metric_unobserved(
                        mname,
                        source=f"npu-compute:{sec_val}",
                        tool_version=tool_version,
                        raw_unit=eff_raw_unit,
                        normalized_unit="ratio" if eff_raw_unit == "%" else eff_raw_unit,
                        sampling_scope=sampling_scope,
                        missing_reason=f"raw value unavailable ({raw_val!r})",
                    )
                )
            else:
                norm_val = parsed / 100.0 if eff_raw_unit == "%" else parsed
                norm_unit = "ratio" if eff_raw_unit == "%" else eff_raw_unit
                metrics.append(
                    metric_from_number(
                        mname,
                        norm_val,
                        source=f"npu-compute:{sec_val}",
                        tool_version=tool_version,
                        raw_unit=eff_raw_unit,
                        normalized_unit=norm_unit,
                        sampling_scope=sampling_scope,
                    )
                )
        return tuple(metrics)

    # Wide table format: one row per kernel invocation, numeric columns are counters.
    rows = list(reader)
    filtered_rows = []
    for row in rows:
        if kernel_filter and kernel_col:
            kname = (row.get(kernel_col) or "").strip()
            if kernel_filter not in kname:
                continue
        filtered_rows.append(row)
    if not filtered_rows:
        return ()
    meta_cols = {
        c
        for c in (kernel_col, section_col, header_map.get("id"), header_map.get("device id"),
                  header_map.get("block dim"), header_map.get("task type"))
        if c
    }
    for col in headers:
        if col in meta_cols:
            continue
        vals: list[float] = []
        raw_unit = "%" if "(%)" in col else ("us" if "(us)" in col else "ratio")
        for row in filtered_rows:
            parsed, det_unit = _parse_numeric_cell(row.get(col) or "")
            if det_unit == "%":
                raw_unit = "%"
            if parsed is not None:
                vals.append(parsed)
        if not vals:
            metrics.append(
                metric_unobserved(
                    col,
                    source=f"npu-compute:{section}",
                    tool_version=tool_version,
                    raw_unit=raw_unit,
                    normalized_unit="ratio" if raw_unit == "%" else raw_unit,
                    sampling_scope=sampling_scope,
                    missing_reason="no numeric samples observed in matching rows",
                )
            )
            continue
        mean_val = sum(vals) / float(len(vals))
        norm_val = mean_val / 100.0 if raw_unit == "%" else mean_val
        norm_unit = "ratio" if raw_unit == "%" else raw_unit
        metrics.append(
            metric_from_number(
                col,
                norm_val,
                source=f"npu-compute:{section}",
                tool_version=tool_version,
                raw_unit=raw_unit,
                normalized_unit=norm_unit,
                sampling_scope=f"{sampling_scope}(n={len(vals)})",
                numerator=sum(vals),
                denominator=len(vals),
            )
        )
    return tuple(metrics)


def parse_msprof_op_summary_counters(
    csv_text: str,
    *,
    tool_version: str = "msprof",
    kernel_filter: str = "",
    sampling_scope: str = "msprof-op_summary",
) -> tuple[MetricValue, ...]:
    """Parse ``msprof`` / ``torch_npu.profiler`` ``op_summary*.csv`` pipe counters directly."""
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        return ()
    headers = {h.strip(): h for h in reader.fieldnames if h is not None}
    op_name_col = headers.get("Op Name") or headers.get("Kernel Name") or headers.get("Name")
    rows = list(reader)
    matched = []
    for row in rows:
        if kernel_filter and op_name_col:
            op_name = (row.get(op_name_col) or "").strip()
            if kernel_filter not in op_name:
                continue
        matched.append(row)
    if not matched:
        return ()

    metrics: list[MetricValue] = []
    for col_name, raw_unit, norm_unit in _MSPROF_PIPE_COLUMNS:
        actual_col = headers.get(col_name)
        if actual_col is None:
            continue
        samples: list[float] = []
        for row in matched:
            parsed, det_unit = _parse_numeric_cell(row.get(actual_col) or "")
            if parsed is not None:
                samples.append(parsed / 100.0 if det_unit == "%" else parsed)
        if not samples:
            metrics.append(
                metric_unobserved(
                    col_name,
                    source="msprof:op_summary",
                    tool_version=tool_version,
                    raw_unit=raw_unit,
                    normalized_unit=norm_unit,
                    sampling_scope=f"{sampling_scope}(matched_rows={len(matched)})",
                    missing_reason="column present but all matched rows reported NA/empty",
                )
            )
        else:
            mean_val = sum(samples) / float(len(samples))
            metrics.append(
                metric_from_number(
                    col_name,
                    mean_val,
                    source="msprof:op_summary",
                    tool_version=tool_version,
                    raw_unit=raw_unit,
                    normalized_unit=norm_unit,
                    sampling_scope=f"{sampling_scope}(matched_rows={len(samples)})",
                    numerator=sum(samples),
                    denominator=len(samples),
                )
            )
    return tuple(metrics)


def run_npu_compute_capture(
    command: Sequence[str],
    *,
    sections: Sequence[str] = ("PipeUtilization",),
    replay_mode: str = "kernel",
    kernel_filter: str = "",
    out_dir: Path | None = None,
    device_id: int | None = None,
    timeout_s: float = 60.0,
) -> HwCounterCaptureReport:
    """Run ``npu-compute`` on a target command and parse exported pipe counter CSVs."""
    if not command:
        raise ValueError("command must be non-empty")
    if replay_mode not in {"kernel", "application"}:
        raise ValueError(f"unsupported replay_mode {replay_mode!r}; expected 'kernel' or 'application'")
    probe = _probe_binary("npu-compute", version_args=("--version",), timeout_s=min(timeout_s, 10.0))
    req_sections = tuple(sections)
    if not probe.available or probe.path is None:
        return HwCounterCaptureReport(
            source="npu-compute",
            tool_version="unavailable",
            command=tuple(command),
            exit_code=-1,
            device_id=device_id,
            kernel_filter=kernel_filter,
            sections_requested=req_sections,
            sections_observed=(),
            metrics=(),
            raw_artifact_paths=(),
            elapsed_wall_ms=0.0,
            passed=False,
            failure_reason=f"TOOL_UNAVAILABLE: {probe.detail}",
        )
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="mindie-npu-compute-") as tmp_str:
        work_dir = out_dir if out_dir is not None else Path(tmp_str)
        work_dir.mkdir(parents=True, exist_ok=True)
        argv: list[str] = [
            probe.path,
            "--replay-mode",
            replay_mode,
            "--no-pack",
            "--output",
            str(work_dir),
        ]
        for sec in req_sections:
            argv.extend(["--section", sec])
        if kernel_filter:
            argv.extend(["--kernel-name", kernel_filter])
        argv.append("--")
        argv.extend(command)
        done = run_owned(
            ProcessSpec(
                tuple(argv),
                Deadline.from_timeout(timeout_s),
                cwd=work_dir,
                max_capture_bytes=4 * 1024 * 1024,
            )
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if done.timed_out:
            raise TimeoutError(f"npu-compute capture timed out after {timeout_s:.1f}s")
        csv_paths = sorted(work_dir.rglob("*.csv"))
        metrics: list[MetricValue] = []
        observed_sections: list[str] = []
        for csv_path in csv_paths:
            text = csv_path.read_text(encoding="utf-8", errors="replace")
            parsed = parse_npu_compute_csv_metrics(
                text,
                tool_version=probe.version or "npu-compute",
                section=csv_path.stem,
                kernel_filter=kernel_filter,
                sampling_scope=f"npu-compute:{csv_path.name}",
            )
            if parsed:
                observed_sections.append(csv_path.stem)
                metrics.extend(parsed)
        rc = -1 if done.exit_code is None else int(done.exit_code)
        passed = rc == 0 and bool(metrics)
        reason = ""
        if rc != 0:
            err = done.stderr.decode("utf-8", errors="replace").strip()[-512:]
            reason = f"npu-compute exited with rc={rc}: {err}"
        elif not metrics:
            reason = "npu-compute exited rc=0 but produced zero parseable CSV counter metrics"
        return HwCounterCaptureReport(
            source="npu-compute",
            tool_version=probe.version or "npu-compute",
            command=tuple(argv),
            exit_code=rc,
            device_id=device_id,
            kernel_filter=kernel_filter,
            sections_requested=req_sections,
            sections_observed=tuple(dict.fromkeys(observed_sections)),
            metrics=tuple(metrics),
            raw_artifact_paths=tuple(str(p) for p in csv_paths),
            elapsed_wall_ms=elapsed_ms,
            passed=passed,
            failure_reason=reason,
        )


def run_msprof_counter_capture(
    command: Sequence[str],
    *,
    out_dir: Path,
    aic_metrics: str = "PipeUtilization",
    kernel_filter: str = "",
    device_id: int | None = None,
    timeout_s: float = 60.0,
) -> HwCounterCaptureReport:
    """Run ``msprof --application=... --aic-metrics=...`` and parse ``op_summary*.csv``."""
    if not command:
        raise ValueError("command must be non-empty")
    probe = _probe_binary("msprof", version_args=("--version",), timeout_s=min(timeout_s, 10.0))
    if not probe.available or probe.path is None:
        return HwCounterCaptureReport(
            source="msprof",
            tool_version="unavailable",
            command=tuple(command),
            exit_code=-1,
            device_id=device_id,
            kernel_filter=kernel_filter,
            sections_requested=(aic_metrics,),
            sections_observed=(),
            metrics=(),
            raw_artifact_paths=(),
            elapsed_wall_ms=0.0,
            passed=False,
            failure_reason=f"TOOL_UNAVAILABLE: {probe.detail}",
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    app_cmd = shlex.join(command)
    argv = (
        probe.path,
        f"--output={out_dir}",
        f"--aic-metrics={aic_metrics}",
        f"--application={app_cmd}",
    )
    t0 = time.perf_counter()
    done = run_owned(
        ProcessSpec(
            argv,
            Deadline.from_timeout(timeout_s),
            cwd=out_dir,
            max_capture_bytes=4 * 1024 * 1024,
        )
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if done.timed_out:
        raise TimeoutError(f"msprof capture timed out after {timeout_s:.1f}s")
    csv_paths = sorted(out_dir.rglob("op_summary*.csv"))
    metrics: list[MetricValue] = []
    for csv_path in csv_paths:
        text = csv_path.read_text(encoding="utf-8", errors="replace")
        metrics.extend(
            parse_msprof_op_summary_counters(
                text,
                tool_version=probe.version or "msprof",
                kernel_filter=kernel_filter,
                sampling_scope=f"msprof:{csv_path.name}",
            )
        )
    rc = -1 if done.exit_code is None else int(done.exit_code)
    passed = rc == 0 and bool(metrics)
    reason = ""
    if rc != 0:
        err = done.stderr.decode("utf-8", errors="replace").strip()[-512:]
        reason = f"msprof exited with rc={rc}: {err}"
    elif not metrics:
        reason = "msprof exited rc=0 but produced no matching op_summary*.csv pipe counters"
    return HwCounterCaptureReport(
        source="msprof",
        tool_version=probe.version or "msprof",
        command=argv,
        exit_code=rc,
        device_id=device_id,
        kernel_filter=kernel_filter,
        sections_requested=(aic_metrics,),
        sections_observed=(aic_metrics,) if metrics else (),
        metrics=tuple(metrics),
        raw_artifact_paths=tuple(str(p) for p in csv_paths),
        elapsed_wall_ms=elapsed_ms,
        passed=passed,
        failure_reason=reason,
    )


def _disassemble_instructions(elf_path: Path, objdump_bin: str | None, timeout_s: float) -> tuple[bool, list[str]]:
    tool = objdump_bin or _resolve_tool_path("llvm-objdump") or _resolve_tool_path("objdump")
    if not tool:
        return False, []
    done = run_owned(
        ProcessSpec(
            (tool, "-d", str(elf_path)),
            Deadline.from_timeout(timeout_s),
            cwd=elf_path.parent,
            max_capture_bytes=8 * 1024 * 1024,
        )
    )
    if done.timed_out or done.exit_code != 0:
        return False, []
    lines = [
        line.strip()
        for line in done.stdout.decode("utf-8", errors="replace").splitlines()
        if _DISASM_LINE_RE.match(line)
    ]
    return True, lines


def inspect_and_diff_elf_binaries(
    baseline_elf: Path,
    candidate_elf: Path,
    *,
    objdump_bin: str | None = None,
    timeout_s: float = 15.0,
) -> ElfDisassemblyDiff:
    """Compare two compiled binaries by SHA-256 and static disassembly instruction lines."""
    if not baseline_elf.is_file():
        raise FileNotFoundError(f"missing baseline ELF: {baseline_elf}")
    if not candidate_elf.is_file():
        raise FileNotFoundError(f"missing candidate ELF: {candidate_elf}")
    base_bytes = baseline_elf.read_bytes()
    cand_bytes = candidate_elf.read_bytes()
    base_sha = hashlib.sha256(base_bytes).hexdigest()
    cand_sha = hashlib.sha256(cand_bytes).hexdigest()
    distinct = base_sha != cand_sha

    ok_b, lines_b = _disassemble_instructions(baseline_elf, objdump_bin, timeout_s)
    ok_c, lines_c = _disassemble_instructions(candidate_elf, objdump_bin, timeout_s)
    disasm_ok = ok_b and ok_c
    changed = 0
    if disasm_ok:
        max_len = max(len(lines_b), len(lines_c))
        for i in range(max_len):
            lb = lines_b[i] if i < len(lines_b) else ""
            lc = lines_c[i] if i < len(lines_c) else ""
            if lb != lc:
                changed += 1
        detail = (
            f"disassembled {len(lines_b)} vs {len(lines_c)} instructions ({changed} lines changed)"
        )
    else:
        detail = (
            "objdump unavailable or binary architecture unsupported for disassembly; "
            f"SHA-256 distinct={distinct}"
        )
    return ElfDisassemblyDiff(
        baseline_sha256=base_sha,
        candidate_sha256=cand_sha,
        binaries_distinct=distinct,
        disassembly_available=disasm_ok,
        baseline_instruction_count=len(lines_b),
        candidate_instruction_count=len(lines_c),
        changed_line_count=changed,
        detail=detail,
    )


def check_independent_timing(
    *,
    uninstrumented_samples_us: Sequence[float],
    counter_run_us: float | None = None,
    shares_raw_run: bool = False,
    clock_domain: str = "device_event",
    min_samples: int = 1,
) -> IndependentTimingCheck:
    """Enforce that counter capture and uninstrumented timing never share one raw run."""
    if type(min_samples) is not int or min_samples <= 0:
        raise ValueError(f"min_samples must be positive int, got {min_samples!r}")
    samples = [float(s) for s in uninstrumented_samples_us]
    if not samples:
        return IndependentTimingCheck(
            uninstrumented_p50_us=0.0,
            uninstrumented_p95_us=0.0,
            counter_run_us=counter_run_us,
            shares_raw_run=shares_raw_run,
            sample_count=0,
            min_samples=min_samples,
            clock_domain=clock_domain,
            timing_valid=False,
            reason="no uninstrumented timing samples collected",
        )
    if any(not math.isfinite(s) or s <= 0.0 for s in samples):
        return IndependentTimingCheck(
            uninstrumented_p50_us=0.0,
            uninstrumented_p95_us=0.0,
            counter_run_us=counter_run_us,
            shares_raw_run=shares_raw_run,
            sample_count=len(samples),
            min_samples=min_samples,
            clock_domain=clock_domain,
            timing_valid=False,
            reason="non-finite or non-positive timing sample detected",
        )
    ordered = sorted(samples)
    p50_idx = (len(ordered) - 1) // 2
    p95_idx = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    p50 = ordered[p50_idx]
    p95 = ordered[p95_idx]
    if shares_raw_run:
        return IndependentTimingCheck(
            uninstrumented_p50_us=p50,
            uninstrumented_p95_us=p95,
            counter_run_us=counter_run_us,
            shares_raw_run=True,
            sample_count=len(ordered),
            min_samples=min_samples,
            clock_domain=clock_domain,
            timing_valid=False,
            reason="counter capture and uninstrumented timing MUST NOT share the same raw run",
        )
    if len(ordered) < min_samples:
        return IndependentTimingCheck(
            uninstrumented_p50_us=p50,
            uninstrumented_p95_us=p95,
            counter_run_us=counter_run_us,
            shares_raw_run=False,
            sample_count=len(ordered),
            min_samples=min_samples,
            clock_domain=clock_domain,
            timing_valid=False,
            reason=f"insufficient independent timing samples: {len(ordered)} < {min_samples}",
        )
    return IndependentTimingCheck(
        uninstrumented_p50_us=p50,
        uninstrumented_p95_us=p95,
        counter_run_us=counter_run_us,
        shares_raw_run=False,
        sample_count=len(ordered),
        min_samples=min_samples,
        clock_domain=clock_domain,
        timing_valid=True,
        reason="independent uninstrumented timing verified",
    )


def _match_pipe_metrics(metrics: Sequence[MetricValue], pipe: str) -> tuple[MetricValue, ...]:
    hints = PIPE_TO_COUNTER_HINTS.get(pipe, (pipe,))
    return tuple(m for m in metrics if any(h in m.name.lower() for h in hints))


@dataclass(frozen=True, slots=True)
class VariantPipeAblationCapability:
    """Immutable capability contract defining droppable and non-applicable pipes for 5-PIPE ablation (R2-28)."""

    variant_name: str
    droppable_pipes: tuple[str, ...]
    non_applicable_pipes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.variant_name, str) or not self.variant_name.strip():
            raise ValueError("variant_name must be a non-empty string")
        if not self.droppable_pipes:
            raise ValueError("droppable_pipes must be non-empty")
        norm_drop = tuple(p.strip().lower() for p in self.droppable_pipes)
        norm_na = tuple(p.strip().lower() for p in self.non_applicable_pipes)
        if any(p not in ABLATION_PIPES for p in (*norm_drop, *norm_na)):
            raise ValueError(
                f"capability pipes must be drawn from {ABLATION_PIPES}, got droppable={norm_drop!r}, non_applicable={norm_na!r}"
            )
        if len(set(norm_drop)) != len(norm_drop) or len(set(norm_na)) != len(norm_na):
            raise ValueError("capability pipe tuples must not contain duplicates")
        if set(norm_drop) & set(norm_na):
            raise ValueError("droppable_pipes and non_applicable_pipes must be disjoint")

    def required_preserved_pipes(self, dropped_pipe: str) -> tuple[str, ...]:
        dp = dropped_pipe.strip().lower()
        return tuple(p for p in self.droppable_pipes if p != dp)


_AIV_ONLY_DROPPABLE: tuple[str, ...] = ("mte2", "vec", "mte3")
_AIV_ONLY_NON_APPLICABLE: tuple[str, ...] = ("cube", "fixpipe")
_MIX_FULL_DROPPABLE: tuple[str, ...] = ("mte2", "cube", "fixpipe", "vec", "mte3")

DROPPABLE_PIPE_CAPABILITIES: Mapping[str, VariantPipeAblationCapability] = MappingProxyType(
    {
        "a5_regbase_vector": VariantPipeAblationCapability(
            variant_name="a5_regbase_vector",
            droppable_pipes=_AIV_ONLY_DROPPABLE,
            non_applicable_pipes=_AIV_ONLY_NON_APPLICABLE,
        ),
        "paged_gather_attn": VariantPipeAblationCapability(
            variant_name="paged_gather_attn",
            droppable_pipes=_AIV_ONLY_DROPPABLE,
            non_applicable_pipes=_AIV_ONLY_NON_APPLICABLE,
        ),
        "stateful_recurrence": VariantPipeAblationCapability(
            variant_name="stateful_recurrence",
            droppable_pipes=_AIV_ONLY_DROPPABLE,
            non_applicable_pipes=_AIV_ONLY_NON_APPLICABLE,
        ),
        "fused_transform": VariantPipeAblationCapability(
            variant_name="fused_transform",
            droppable_pipes=_AIV_ONLY_DROPPABLE,
            non_applicable_pipes=_AIV_ONLY_NON_APPLICABLE,
        ),
        "multi_stream_residual": VariantPipeAblationCapability(
            variant_name="multi_stream_residual",
            droppable_pipes=_AIV_ONLY_DROPPABLE,
            non_applicable_pipes=_AIV_ONLY_NON_APPLICABLE,
        ),
        "moe_route_permute": VariantPipeAblationCapability(
            variant_name="moe_route_permute",
            droppable_pipes=_AIV_ONLY_DROPPABLE,
            non_applicable_pipes=_AIV_ONLY_NON_APPLICABLE,
        ),
        "streaming_topk": VariantPipeAblationCapability(
            variant_name="streaming_topk",
            droppable_pipes=_AIV_ONLY_DROPPABLE,
            non_applicable_pipes=_AIV_ONLY_NON_APPLICABLE,
        ),
        "a5_tilelang_cube_fixpipe": VariantPipeAblationCapability(
            variant_name="a5_tilelang_cube_fixpipe",
            droppable_pipes=("mte2", "cube", "fixpipe"),
            non_applicable_pipes=("vec", "mte3"),
        ),
        "mix_1c2v_gemm_epilogue": VariantPipeAblationCapability(
            variant_name="mix_1c2v_gemm_epilogue",
            droppable_pipes=_MIX_FULL_DROPPABLE,
            non_applicable_pipes=(),
        ),
        "a5_mix_cube_epilogue": VariantPipeAblationCapability(
            variant_name="a5_mix_cube_epilogue",
            droppable_pipes=_MIX_FULL_DROPPABLE,
            non_applicable_pipes=(),
        ),
    }
)


def _recompute_poisoned_sample_stats(
    samples: Sequence[float | int],
    *,
    poison_sentinel: float,
    require_exact_value: float | None,
    expect_unwritten_sentinel: bool,
    atol: float,
) -> tuple[int, int, int, bool, str]:
    total = len(samples)
    sentinel_f = float(poison_sentinel)
    if total == 0:
        msg = (
            "observed output buffer is empty (cannot verify terminal-store ablation)"
            if expect_unwritten_sentinel
            else "observed output buffer is empty (cannot verify downstream buffer initialization)"
        )
        return 0, 0, 0, False, msg
    if expect_unwritten_sentinel:
        sentinel_is_nan = math.isnan(sentinel_f)
        sentinel_is_finite = math.isfinite(sentinel_f)
        nonfinite = 0
        unchanged_poison = 0
        overwritten = 0
        for raw in samples:
            val = float(raw)
            if not math.isfinite(val):
                nonfinite += 1
            if sentinel_is_nan:
                if math.isnan(val):
                    unchanged_poison += 1
                else:
                    overwritten += 1
            elif sentinel_is_finite:
                if math.isfinite(val) and math.isclose(val, sentinel_f, rel_tol=0.0, abs_tol=atol):
                    unchanged_poison += 1
                else:
                    overwritten += 1
            else:
                if val == sentinel_f:
                    unchanged_poison += 1
                else:
                    overwritten += 1
        passed = overwritten == 0
        reason = (
            f"terminal-store ablation preserved poison sentinel ({sentinel_f}) across all {total} elements (zero GM writes)"
            if passed
            else (
                f"terminal-store ablation leaked writes: {overwritten}/{total} elements altered "
                f"from poison sentinel {sentinel_f}"
            )
        )
        return nonfinite, unchanged_poison, overwritten, passed, reason

    sentinel_is_finite = math.isfinite(sentinel_f)
    nonfinite = 0
    unchanged_poison = 0
    mismatched = 0
    for raw in samples:
        val = float(raw)
        if not math.isfinite(val):
            nonfinite += 1
            continue
        if sentinel_is_finite and math.isclose(val, sentinel_f, rel_tol=0.0, abs_tol=atol):
            unchanged_poison += 1
        if require_exact_value is not None and not math.isclose(
            val, float(require_exact_value), rel_tol=0.0, abs_tol=atol
        ):
            mismatched += 1
    reasons: list[str] = []
    if nonfinite > 0:
        reasons.append(f"{nonfinite}/{total} non-finite elements (uninitialized/NaN poison leaked)")
    if unchanged_poison > 0:
        reasons.append(f"{unchanged_poison}/{total} elements retained poison sentinel {sentinel_f}")
    if mismatched > 0:
        reasons.append(f"{mismatched}/{total} elements deviated from expected baseline {require_exact_value}")
    passed = not reasons
    reason = "all poisoned buffer elements cleanly initialized" if passed else "; ".join(reasons)
    return nonfinite, unchanged_poison, mismatched, passed, reason


def _samples_equal(a: Sequence[float | int], b: Sequence[float | int]) -> bool:
    if len(a) != len(b):
        return False
    for xa, xb in zip(a, b, strict=True):
        fa, fb = float(xa), float(xb)
        if math.isnan(fa) and math.isnan(fb):
            continue
        if fa != fb:
            return False
    return True


@dataclass(frozen=True, slots=True)
class PoisonedBufferInitCheck:
    """Executable poisoned-buffer verification receipt anchored to raw observed samples (R2-28)."""

    poison_sentinel: float
    total_elements: int
    nonfinite_count: int
    unchanged_poison_count: int
    mismatched_expected_count: int
    passed: bool
    reason: str
    observed_samples: tuple[float, ...] = ()
    expect_unwritten_sentinel: bool = False
    require_exact_value: float | None = None
    atol: float = 1e-6

    def __post_init__(self) -> None:
        if not isinstance(self.observed_samples, tuple):
            raise ValueError("observed_samples must be an immutable tuple of floats")
        if type(self.passed) is not bool or type(self.expect_unwritten_sentinel) is not bool:
            raise ValueError("passed and expect_unwritten_sentinel must be booleans")
        if len(self.observed_samples) == 0:
            if self.passed or self.total_elements != 0:
                raise ValueError(
                    "PoisonedBufferInitCheck cannot claim passed=True or total_elements>0 without raw observed_samples"
                )
            return
        if self.total_elements != len(self.observed_samples):
            raise ValueError(
                f"total_elements ({self.total_elements}) != len(observed_samples) ({len(self.observed_samples)})"
            )
        exp_nonfin, exp_unchanged, exp_mismatch, exp_passed, _ = _recompute_poisoned_sample_stats(
            self.observed_samples,
            poison_sentinel=self.poison_sentinel,
            require_exact_value=self.require_exact_value,
            expect_unwritten_sentinel=self.expect_unwritten_sentinel,
            atol=self.atol,
        )
        if (
            self.nonfinite_count != exp_nonfin
            or self.unchanged_poison_count != exp_unchanged
            or self.mismatched_expected_count != exp_mismatch
            or self.passed != exp_passed
        ):
            raise ValueError(
                "PoisonedBufferInitCheck fields disagree with recomputed raw observed_samples: "
                f"declared=(nonfinite={self.nonfinite_count}, unchanged={self.unchanged_poison_count}, "
                f"mismatched={self.mismatched_expected_count}, passed={self.passed}), "
                f"recomputed=(nonfinite={exp_nonfin}, unchanged={exp_unchanged}, "
                f"mismatched={exp_mismatch}, passed={exp_passed})"
            )


def verify_poisoned_buffer_initialization(
    observed_values: Sequence[float | int],
    *,
    poison_sentinel: float = float("nan"),
    require_exact_value: float | None = None,
    atol: float = 1e-6,
) -> PoisonedBufferInitCheck:
    """Verify an ablated output buffer pre-filled with a poison sentinel was cleanly overwritten with finite values."""
    samples = tuple(float(v) for v in observed_values)
    sentinel_f = float(poison_sentinel)
    nonfinite, unchanged_poison, mismatched, passed, reason = _recompute_poisoned_sample_stats(
        samples,
        poison_sentinel=sentinel_f,
        require_exact_value=require_exact_value,
        expect_unwritten_sentinel=False,
        atol=atol,
    )
    return PoisonedBufferInitCheck(
        poison_sentinel=sentinel_f,
        total_elements=len(samples),
        nonfinite_count=nonfinite,
        unchanged_poison_count=unchanged_poison,
        mismatched_expected_count=mismatched,
        passed=passed,
        reason=reason,
        observed_samples=samples,
        expect_unwritten_sentinel=False,
        require_exact_value=require_exact_value,
        atol=atol,
    )


def verify_terminal_store_ablation_buffer(
    observed_values: Sequence[float | int],
    *,
    poison_sentinel: float = float("nan"),
    atol: float = 1e-6,
) -> PoisonedBufferInitCheck:
    """Verify terminal-store (`mte3`) ablation left EVERY element at its pre-filled poison sentinel (zero GM writes)."""
    samples = tuple(float(v) for v in observed_values)
    sentinel_f = float(poison_sentinel)
    nonfinite, unchanged_poison, overwritten, passed, reason = _recompute_poisoned_sample_stats(
        samples,
        poison_sentinel=sentinel_f,
        require_exact_value=None,
        expect_unwritten_sentinel=True,
        atol=atol,
    )
    return PoisonedBufferInitCheck(
        poison_sentinel=sentinel_f,
        total_elements=len(samples),
        nonfinite_count=nonfinite,
        unchanged_poison_count=unchanged_poison,
        mismatched_expected_count=overwritten,
        passed=passed,
        reason=reason,
        observed_samples=samples,
        expect_unwritten_sentinel=True,
        require_exact_value=None,
        atol=atol,
    )


def verify_pipe_ablation_pair(
    *,
    variant_name: str,
    dropped_pipe: str,
    declared_droppable_pipes: Sequence[str],
    baseline_elf: Path,
    ablated_elf: Path,
    baseline_metrics: Sequence[MetricValue],
    ablated_metrics: Sequence[MetricValue],
    downstream_init_check: PoisonedBufferInitCheck | None = None,
    ablated_output_samples: Sequence[float | int] | None = None,
    poison_sentinel: float = float("nan"),
    require_ablated_baseline_value: float | None = None,
    expect_unwritten_sentinel: bool = False,
    capability: VariantPipeAblationCapability | None = None,
    objdump_bin: str | None = None,
) -> PipeAblationVerification:
    """Falsifiably verify a 5-PIPE ablation pair (binary diff + target counter delta + immutable capability downstream preservation + raw-sample buffer init)."""
    pipe = dropped_pipe.strip().lower()
    if pipe not in ABLATION_PIPES:
        raise ValueError(f"unsupported pipe {dropped_pipe!r}; expected one of {ABLATION_PIPES}")
    declared = tuple(p.strip().lower() for p in declared_droppable_pipes)

    failures: list[str] = []
    registered = DROPPABLE_PIPE_CAPABILITIES.get(variant_name)
    if registered is not None:
        if capability is not None and capability != registered:
            failures.append(
                f"custom capability contract {capability!r} cannot override registered immutable "
                f"capability contract for {variant_name!r} ({registered!r})"
            )
        resolved_cap: VariantPipeAblationCapability | None = registered
    else:
        resolved_cap = capability

    if resolved_cap is not None:
        if resolved_cap.variant_name != variant_name:
            failures.append(
                f"capability contract variant_name {resolved_cap.variant_name!r} != variant_name {variant_name!r}"
            )
        if set(declared) != set(resolved_cap.droppable_pipes):
            failures.append(
                f"declared_droppable_pipes {declared} disagrees with immutable capability contract "
                f"for {variant_name!r} ({resolved_cap.droppable_pipes})"
            )
        effective_droppable = resolved_cap.droppable_pipes
        non_applicable_pipes = frozenset(resolved_cap.non_applicable_pipes)
    else:
        effective_droppable = declared
        non_applicable_pipes = frozenset()

    pipe_declared = pipe in effective_droppable and pipe in declared
    elf_diff = inspect_and_diff_elf_binaries(baseline_elf, ablated_elf, objdump_bin=objdump_bin)

    base_target = _match_pipe_metrics(baseline_metrics, pipe)
    abl_target = _match_pipe_metrics(ablated_metrics, pipe)

    if not pipe_declared:
        failures.append(f"pipe {pipe!r} is not in variant {variant_name!r} declared droppable set {effective_droppable}")
    if not elf_diff.binaries_distinct:
        failures.append("baseline and ablated binaries are byte-identical (ablation macro had no effect)")
    if elf_diff.disassembly_available and elf_diff.changed_line_count == 0:
        failures.append("disassembly shows zero instruction changes between baseline and ablated ELF")

    # R2-28: Always recompute poisoned-buffer initialization directly from raw sample arrays
    # (NEVER trust a caller-constructed PoisonedBufferInitCheck.passed boolean!).
    if expect_unwritten_sentinel and pipe != "mte3":
        downstream_initialized_verified = False
        failures.append(
            f"expect_unwritten_sentinel=True is only valid for terminal-store 'mte3' ablation, got pipe={pipe!r}"
        )
    else:
        raw_samples: tuple[float, ...] | None = None
        if ablated_output_samples is not None:
            raw_samples = tuple(float(v) for v in ablated_output_samples)
        if downstream_init_check is not None:
            if not isinstance(downstream_init_check, PoisonedBufferInitCheck):
                downstream_initialized_verified = False
                failures.append(
                    f"downstream_init_check must be PoisonedBufferInitCheck, got {type(downstream_init_check).__name__}"
                )
            elif not downstream_init_check.observed_samples:
                downstream_initialized_verified = False
                failures.append(
                    "downstream_init_check is missing raw observed_samples (refusing unverified caller boolean)"
                )
            else:
                if raw_samples is not None and not _samples_equal(raw_samples, downstream_init_check.observed_samples):
                    downstream_initialized_verified = False
                    failures.append(
                        "downstream_init_check.observed_samples disagrees with ablated_output_samples"
                    )
                    raw_samples = None
                elif raw_samples is None:
                    raw_samples = downstream_init_check.observed_samples

        if raw_samples is None or len(raw_samples) == 0:
            downstream_initialized_verified = False
            if not any("disagrees with ablated_output_samples" in f or "missing raw observed_samples" in f for f in failures):
                failures.append(
                    "downstream buffer initialization verification missing raw ablated_output_samples"
                )
        else:
            recomputed = (
                verify_terminal_store_ablation_buffer(
                    raw_samples,
                    poison_sentinel=poison_sentinel,
                )
                if expect_unwritten_sentinel
                else verify_poisoned_buffer_initialization(
                    raw_samples,
                    poison_sentinel=poison_sentinel,
                    require_exact_value=require_ablated_baseline_value,
                )
            )
            consistency_ok = True
            if downstream_init_check is not None and (
                downstream_init_check.expect_unwritten_sentinel != expect_unwritten_sentinel
                or downstream_init_check.passed != recomputed.passed
                or downstream_init_check.total_elements != recomputed.total_elements
                or downstream_init_check.nonfinite_count != recomputed.nonfinite_count
                or downstream_init_check.unchanged_poison_count != recomputed.unchanged_poison_count
                or downstream_init_check.mismatched_expected_count != recomputed.mismatched_expected_count
            ):
                consistency_ok = False
                failures.append(
                    "caller-supplied PoisonedBufferInitCheck disagrees with raw-sample recomputation "
                    f"under current ablation mode (expect_unwritten_sentinel={expect_unwritten_sentinel})"
                )
            if not recomputed.passed:
                downstream_initialized_verified = False
                failures.append(
                    f"downstream buffer initialization under dropped producer failed: {recomputed.reason}"
                )
            elif not consistency_ok:
                downstream_initialized_verified = False
            else:
                downstream_initialized_verified = True

    # Require at least one target-pipe metric observed with positive baseline (>0) AND
    # strict decrease (ablated < baseline - 1e-6) — never pass on zero baseline or increased load!
    base_by_name = {m.name: m for m in base_target}
    abl_by_name = {m.name: m for m in abl_target}
    common_names = sorted(set(base_by_name) & set(abl_by_name))
    target_changed = False
    if not common_names:
        failures.append(f"no observed target-pipe counters for {pipe!r} (cannot claim bottleneck removed without counters)")
    else:
        any_measured = False
        any_positive_baseline = False
        for name in common_names:
            mb = base_by_name[name]
            ma = abl_by_name[name]
            if mb.state in ("unobserved", "not_applicable") or ma.state in ("unobserved", "not_applicable"):
                continue
            any_measured = True
            assert mb.value is not None and ma.value is not None
            base_v = float(mb.value)
            abl_v = float(ma.value)
            if mb.state == "value" and base_v > 0.0:
                any_positive_baseline = True
                if abl_v < base_v - 1e-6:
                    target_changed = True
        if not any_measured:
            failures.append(f"all target-pipe counters for {pipe!r} are unobserved/not_applicable")
        elif not any_positive_baseline:
            failures.append(
                f"baseline target-pipe counters for {pipe!r} are all zero (cannot claim active pipe was ablated)"
            )
        elif not target_changed:
            failures.append(
                f"target-pipe counters for {pipe!r} did not strictly decrease between baseline and ablated runs"
            )

    # Verify ALL previously active non-dropped pipe counters remain present & observable (> 0).
    # R2-28: Zero arbitrary string waivers AND zero non_applicable_pipes waivers on actually active baseline pipes!
    downstream_preserved = True
    for other_pipe in ABLATION_PIPES:
        if other_pipe == pipe:
            continue
        other_base = {m.name: m for m in _match_pipe_metrics(baseline_metrics, other_pipe)}
        if other_pipe in non_applicable_pipes:
            for name in sorted(other_base):
                mb_other = other_base[name]
                if mb_other.state == "value" and mb_other.value is not None and float(mb_other.value) > 0.0:
                    downstream_preserved = False
                    failures.append(
                        f"pipe {other_pipe!r} declared non-applicable for {variant_name!r} was active in baseline "
                        f"({name}={mb_other.value}); refusing to waive active downstream pipe"
                    )
            continue
        other_abl = {m.name: m for m in _match_pipe_metrics(ablated_metrics, other_pipe)}
        for name in sorted(other_base):
            mb_other = other_base[name]
            if mb_other.state != "value" or mb_other.value is None or float(mb_other.value) <= 0.0:
                continue
            ma_opt = other_abl.get(name)
            if ma_opt is None:
                downstream_preserved = False
                failures.append(
                    f"incomplete qualification: dropping {pipe!r} left previously active non-dropped pipe {other_pipe!r} "
                    f"counter {name!r} (baseline={mb_other.value}) missing in ablated metrics"
                )
                continue
            if ma_opt.state == "measured_zero" or (
                ma_opt.state == "value" and (ma_opt.value is None or float(ma_opt.value) <= 0.0)
            ):
                downstream_preserved = False
                failures.append(
                    f"dropping {pipe!r} unexpectedly collapsed non-dropped pipe {other_pipe!r} "
                    f"counter {name!r} from {mb_other.value} to 0"
                )
            elif ma_opt.state != "value":
                downstream_preserved = False
                failures.append(
                    f"incomplete qualification: dropping {pipe!r} lost observability of non-dropped pipe {other_pipe!r} "
                    f"counter {name!r} (baseline={mb_other.value}, ablated state={ma_opt.state!r})"
                )

    return PipeAblationVerification(
        variant_name=variant_name,
        dropped_pipe=pipe,
        declared_droppable_pipes=effective_droppable,
        pipe_declared_droppable=pipe_declared,
        elf_diff=elf_diff,
        target_counter_changed=target_changed,
        downstream_preserved=downstream_preserved,
        downstream_initialized_verified=downstream_initialized_verified,
        target_metrics_baseline=base_target,
        target_metrics_ablated=abl_target,
        passed=not failures,
        failure_reasons=tuple(failures),
    )


def verify_hardware_path_execution(
    *,
    target_path: str,
    required_counter_names: Sequence[str],
    runtime_metrics: Sequence[MetricValue],
    math_parity_ok: bool,
    static_evidence_ok: bool,
    static_findings: Sequence[str] = (),
    timing_check: IndependentTimingCheck | None = None,
) -> HardwarePathVerification:
    """Falsifiably distinguish math correctness from verified hardware-path execution."""
    req_names = tuple(required_counter_names)
    if not req_names:
        raise ValueError("required_counter_names must be non-empty to verify a hardware path")
    by_name = {m.name: m for m in runtime_metrics}
    missing_or_zero: list[str] = []
    for req in req_names:
        metric = by_name.get(req)
        if metric is None:
            missing_or_zero.append(f"{req}:missing")
        elif metric.state != "value" or metric.value is None or float(metric.value) <= 0.0:
            missing_or_zero.append(f"{req}:{metric.state}({metric.value})")

    runtime_ok = not missing_or_zero
    cleaned_findings = tuple(str(f).strip() for f in static_findings if str(f).strip())
    effective_static_ok = static_evidence_ok and bool(cleaned_findings)
    end_to_end_measured = timing_check is not None and timing_check.timing_valid

    verdict: HwPathVerdict
    if not math_parity_ok:
        verdict = "failed"
        reason = "numerical/mathematical parity failed"
    elif timing_check is not None and not timing_check.timing_valid:
        verdict = "failed"
        reason = f"independent timing check failed: {timing_check.reason}"
    elif static_evidence_ok and not cleaned_findings:
        verdict = "math_only_unverified_hw"
        reason = "static_evidence_ok=True requires non-empty static_findings (refusing unsupported claim)"
    elif effective_static_ok and runtime_ok:
        verdict = "verified"
        reason = f"verified math parity, static evidence, and positive hardware counters for {target_path}"
    elif effective_static_ok and not runtime_ok:
        verdict = "static_only_unverified_runtime"
        reason = f"static evidence present but runtime counters unverified: {', '.join(missing_or_zero)}"
    else:
        verdict = "math_only_unverified_hw"
        reason = f"math parity ok but hardware path unverified ({', '.join(missing_or_zero) or 'missing static evidence'})"

    return HardwarePathVerification(
        target_path=target_path,
        math_parity_ok=math_parity_ok,
        static_evidence_ok=effective_static_ok,
        runtime_counter_ok=runtime_ok,
        end_to_end_measured=end_to_end_measured,
        verdict=verdict,
        required_counters=req_names,
        observed_metrics=tuple(runtime_metrics),
        static_findings=cleaned_findings,
        timing_check=timing_check,
        reason=reason,
    )


__all__ = (
    "DROPPABLE_PIPE_CAPABILITIES",
    "PIPE_TO_COUNTER_HINTS",
    "PoisonedBufferInitCheck",
    "VariantPipeAblationCapability",
    "capture_npu_smi_usage_snapshot",
    "check_independent_timing",
    "inspect_and_diff_elf_binaries",
    "parse_msprof_op_summary_counters",
    "parse_npu_compute_csv_metrics",
    "parse_npu_smi_usage_snapshot",
    "probe_hw_observation_capabilities",
    "run_msprof_counter_capture",
    "run_npu_compute_capture",
    "verify_hardware_path_execution",
    "verify_pipe_ablation_pair",
    "verify_poisoned_buffer_initialization",
    "verify_terminal_store_ablation_buffer",
)
