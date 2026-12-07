# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Version-agnostic Ascend environment fingerprinting for incremental campaigns.

[Role]
  Probe the live hardware/software execution stack into a portable
  ``mindie-bench-env/1`` receipt and deterministic ``env_fingerprint_id``
  bucket identifier covering CANN (<9.0, 9.x, >=9.4), CANN OPP subpackages,
  wheel-safe 5-tier ``va_commit``, driver, torch/torch_npu/triton, custom-op
  libraries, timing protocol, and cache partition.

[Invariants]
  * Pure CPU at import time (``DEV-ZERO-CTX``): never imports ``torch``,
    ``torch_npu``, or ``mindie_sim``.
  * ``env_fingerprint_id`` hashes ONLY static stack identity fields; it
    strictly excludes ``ordinal``, ``physical_id``, hostname/IP, ``$HOME``,
    ``/dev/davinci*``, ``@sha256:``, timestamps, and live clock jitter.
  * CANN ``ascend_toolkit_install.info`` parsing is version-agnostic and never
    hard-fails on CANN ``<9.0`` or ``>=9.4``.
  * Every emitted receipt passes ``abi_portable.portable_receipt()``.

[Timeouts & Locks]
  All subprocess probes (``git``, ``npu-smi``) enforce a bounded finite timeout
  and re-raise ``TimeoutError`` before ``OSError``; acquires no locks.

[Side-Effect Policy]
  Strictly read-only probes against local filesystem/metadata/device handles.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from mindie_agent.contracts.ascend_identity import detect_chip_family, resolve_ascend_sku
from mindie_agent.contracts.ascend_smi import (
    SmiCommonObservation,
    parse_npu_smi_common,
    parse_npu_smi_mapping,
    parse_npu_smi_usages,
)
from mindie_agent.contracts.cann_abi import parse_cann_install_info
from mindie_agent.contracts.digest import canonical_bytes, canonical_sha256
from mindie_agent.core.ascend_env import candidate_cann_roots, preferred_cann_arch_dirs
from mindie_agent.core.io import sha256_file
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned

from ..capture.cann_abi import discover_cann9
from ..sources import _dfx_trace
from ..sources._host_exec import normalize_git_repo_arg
from ..sources.assets import PROFILER_VERSION
from ..sources.events import ProfilerUsageError
from .abi_portable import portable_receipt
from .profiles import profile_section

ENV_SCHEMA = "mindie-bench-env/1"
CANN_MSPTI_MIN_MAJOR_VERSION = 9
DEFAULT_TIMING_PROTOCOL_ID = "certified_5w_3t_20r_3xl2_2p5ms_rendezvous"
CPU_SMOKE_PROTOCOL_ID = "cpu_smoke"
CACHE_PARTITIONS = ("shared", "train", "heldout")
NON_LIVE_CLOCK_SOURCES = frozenset(
    {"", "unavailable", "device_properties_nominal_mhz", "configured_freq_fallback"}
)


def is_live_clock_source(clock_source: str | None) -> bool:
    """Return True iff ``clock_source`` represents a live measured clock (not nominal fallback)."""
    return str(clock_source or "").strip() not in NON_LIVE_CLOCK_SOURCES

_CAMPAIGN_CFG = profile_section("campaign")
_TIMING_CFG = profile_section("timing")
_UNITS_CFG = profile_section("units")

_DIGEST_CHARS = int(_CAMPAIGN_CFG["digest_chars"])
_DIRTY_CHARS = int(_CAMPAIGN_CFG["dirty_hash_chars"])
_SUBPROCESS_TIMEOUT_S = float(_CAMPAIGN_CFG["subprocess_timeout_s"])
_CLOCK_DRIFT_PCT = float(_CAMPAIGN_CFG["clock_drift_pct"])
_CLOCK_MIN_RATIO = float(_CAMPAIGN_CFG["clock_throttle_min_ratio"])
_CLOCK_MAX_RATIO = float(_CAMPAIGN_CFG["clock_max_ratio"])
_HZ_PER_MHZ = int(_UNITS_CFG["hz_per_mhz"])
_MAX_CLOCK_HZ = float(_TIMING_CFG["max_clock_hz"])

STATIC_BUCKET_KEYS: tuple[str, ...] = (
    "sku",
    "soc_arch",
    "hw_geometry",
    "driver_version",
    "cann_version",
    "cann_innerversion",
    "cann_packages",
    "torch_version",
    "torch_npu_version",
    "va_commit",
    "triton_version",
    "custom_op_libs",
    "profiler_version",
    "timing_protocol_id",
    "cache_partition",
)
OPTIONAL_FRAMEWORK_BUCKET_KEYS: tuple[str, ...] = (
    "framework_name",
    "framework_version",
    "framework_commit",
)
SUPPORTED_FRAMEWORKS: tuple[str, ...] = ("vllm-ascend", "mindie-llm", "sglang")
_FRAMEWORK_ALIASES: dict[str, str] = {
    "vllm-ascend": "vllm-ascend",
    "vllm_ascend": "vllm-ascend",
    "mindie-llm": "mindie-llm",
    "mindie_llm": "mindie-llm",
    "sglang": "sglang",
}
_FRAMEWORK_DISTS: dict[str, tuple[str, ...]] = {
    "vllm-ascend": ("vllm-ascend", "vllm_ascend"),
    "mindie-llm": ("mindie-llm", "mindie_llm", "mindie_llm_modeling"),
    "sglang": ("sglang",),
}
_FRAMEWORK_MOD_KEYS: dict[str, str] = {
    "vllm-ascend": "vllm_ascend",
    "mindie-llm": "mindie_llm",
    "sglang": "sglang",
}
_CANN_PACKAGE_KEYS = ("ops_transformer", "ops_nn", "hccl", "atb")
_CUSTOM_OP_LIBS = (
    "catlass",
    "fla",
    "fla_npu",
    "flash_attn_npu",
    "tilelang",
    "vllm_ascend_csrc",
    "xllm_ops",
)
_SLUG_RE = re.compile(r"[^a-z0-9_]+")
_VER_SLUG_RE = re.compile(r"[^a-z0-9._-]+")
_DRIVER_RE = re.compile(r"^\s*(?:software|driver)?\s*version\s*[:=]\s*([^\s]+)", re.I | re.M)


def canonical_env_json(payload: Mapping[str, Any]) -> bytes:
    """Serialize a mapping deterministically for hashing."""
    return canonical_bytes(payload)


def infer_soc_arch(sku: str | None) -> str:
    """Normalize an Ascend SKU string to a benchmark hardware family."""
    text = str(sku or "").strip()
    resolved = resolve_ascend_sku(text)
    family = detect_chip_family(resolved[0] if resolved else text)
    # Older campaign inputs also used this architecture label as an A2 alias.
    if family == "unknown" and "DAV_2201" in text.upper():
        return "A2"
    return family if family in {"A2", "A3", "A5"} else "unknown"


def _bounded_run(cmd: Sequence[str], *, cwd: Path | None = None) -> str | None:
    argv = tuple(cmd)
    if cwd is not None and argv[0] == "git":
        argv = ("git", "-C", normalize_git_repo_arg(cwd), *argv[1:])
        cwd = None
    try:
        proc = run_owned(ProcessSpec(argv=argv, cwd=cwd, deadline=Deadline.from_timeout(_SUBPROCESS_TIMEOUT_S)))
    except TimeoutError:
        raise
    except OSError as exc:
        _dfx_trace.record_degraded("fingerprint_command_failed", str(exc))
        return None
    if proc.timed_out:
        raise TimeoutError(f"probe command timed out after {_SUBPROCESS_TIMEOUT_S}s: {cmd[0]}")
    if proc.exit_code != 0 or proc.stdout_truncated:
        return None
    return proc.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


def _read_install_info(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        return parse_cann_install_info(path.read_text(encoding="utf-8", errors="replace"))
    except TimeoutError:
        raise
    except OSError as exc:
        _dfx_trace.record_degraded("cann_install_info_read_failed", str(exc))
        return {}


def probe_cann_version(
    *,
    cann_root: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
    ascend_base: str | os.PathLike[str] = "/usr/local/Ascend",
    host_machine: str | None = None,
) -> dict[str, Any]:
    """Version-agnostic CANN ``ascend_toolkit_install.info`` and subpackage probe."""
    env = os.environ if environ is None else environ
    arch_dirs = preferred_cann_arch_dirs(host_machine)
    found_root: Path | None = None
    info: dict[str, str] = {}
    for candidate in candidate_cann_roots(cann_root, environ=env, ascend_base=ascend_base):
        for arch_dir in arch_dirs:
            info_path = candidate / arch_dir / "ascend_toolkit_install.info"
            if info_path.is_file():
                info = _read_install_info(info_path)
                found_root = candidate
                break
        if info:
            break
        direct_info = candidate / "ascend_toolkit_install.info"
        if direct_info.is_file():
            info = _read_install_info(direct_info)
            found_root = candidate
            break
    version = str(info.get("version") or info.get("Version") or "").strip() or "unknown"
    inner = str(info.get("innerversion") or info.get("InnerVersion") or "").strip() or "unknown"
    packages = probe_cann_packages(cann_root=found_root, environ=env)
    return {
        "cann_version": version,
        "cann_innerversion": inner,
        "cann_packages": packages,
    }


def _extract_version_from_info(path: Path) -> str | None:
    parsed = _read_install_info(path)
    for key in ("Version", "version", "version_dir"):
        val = str(parsed.get(key) or "").strip()
        if val:
            return val
    return None


def probe_cann_packages(
    *,
    cann_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Discover granular CANN subpackage versions (``ops_transformer/ops_nn/hccl/atb``)."""
    env = os.environ if environ is None else environ
    packages = {name: "absent" for name in _CANN_PACKAGE_KEYS}
    roots: list[Path] = []
    opp_env = str(env.get("ASCEND_OPP_PATH") or "").strip()
    if opp_env:
        roots.append(Path(opp_env).expanduser())
    if cann_root is not None:
        roots.extend([cann_root / "opp", cann_root])
    rel_map = {
        "ops_transformer": ("built-in/op_impl/ai_core/tbe/ops_transformer/version.info", "vendors/ops_transformer/version.info", "ops_transformer/version.info"),
        "ops_nn": ("built-in/op_impl/ai_core/tbe/ops_nn/version.info", "vendors/ops_nn/version.info", "ops_nn/version.info"),
        "hccl": ("hccl/version.info", "../hccl/version.info"),
        "atb": ("atb/version.info", "../atb/version.info"),
    }
    for pkg, rels in rel_map.items():
        for root in roots:
            for rel in rels:
                candidate = root / rel
                if candidate.is_file():
                    ver = _extract_version_from_info(candidate)
                    if ver:
                        packages[pkg] = ver
                        break
            if packages[pkg] != "absent":
                break
    if packages["ops_transformer"] == "absent":
        for dist_name in ("cann_ops_transformer", "cann-ops-transformer"):
            ver = _safe_dist_version(dist_name)
            if ver:
                packages["ops_transformer"] = ver
                break
    return packages


def _safe_dist_version(dist_name: str) -> str | None:
    try:
        dist = next(iter(importlib_metadata.distributions(name=dist_name)), None)
        return dist.version if dist is not None else None
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        _dfx_trace.record_degraded("package_version_probe_failed", f"{dist_name}: {exc}")
        return None


def _pep610_vcs_commit(dist_name: str) -> str | None:
    try:
        dist = next(iter(importlib_metadata.distributions(name=dist_name)), None)
        if dist is None:
            return None
        raw = dist.read_text("direct_url.json")
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        _dfx_trace.record_degraded("package_source_probe_failed", f"{dist_name}: {exc}")
        return None
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        _dfx_trace.record_degraded("package_source_metadata_invalid", f"{dist_name}: {exc}")
        return None
    vcs = parsed.get("vcs_info") if isinstance(parsed, Mapping) else None
    if not isinstance(vcs, Mapping):
        return None
    commit = str(vcs.get("commit_id") or vcs.get("requested_revision") or "").strip()
    return commit or None


def _git_checkout_commit(pkg_root: Path | None) -> str | None:
    if pkg_root is None or not pkg_root.exists():
        return None
    head = _bounded_run(("git", "rev-parse", "HEAD"), cwd=pkg_root)
    if not head:
        return None
    commit = head.strip()
    if not commit:
        return None
    porcelain = _bounded_run(("git", "status", "--porcelain"), cwd=pkg_root)
    if porcelain and porcelain.strip():
        dirty_digest = hashlib.sha256(porcelain.encode("utf-8")).hexdigest()[:_DIRTY_CHARS]
        return f"{commit}+dirty-{dirty_digest}"
    return commit


def probe_va_commit(
    *,
    explicit_va_commit: str | None = None,
    va_module: Any = None,
    va_repo_root: str | os.PathLike[str] | None = None,
) -> str:
    """5-tier wheel-safe ``va_commit`` resolver (never assumes ``.git`` exists)."""
    if explicit_va_commit is not None and str(explicit_va_commit).strip():
        return str(explicit_va_commit).strip()
    for dist_name in ("vllm-ascend", "vllm_ascend"):
        commit = _pep610_vcs_commit(dist_name)
        if commit:
            return commit
    repo_root: Path | None = Path(va_repo_root).expanduser() if va_repo_root is not None else None
    if repo_root is None and va_module is not None:
        mod_file = getattr(va_module, "__file__", None)
        if mod_file:
            repo_root = Path(mod_file).resolve().parent
    git_rev = _git_checkout_commit(repo_root)
    if git_rev:
        return git_rev
    for dist_name in ("vllm-ascend", "vllm_ascend"):
        ver = _safe_dist_version(dist_name)
        if ver:
            return f"wheel:{ver}"
    mod_ver = getattr(va_module, "__version__", None) if va_module is not None else None
    if mod_ver:
        return f"wheel:{mod_ver}"
    return "absent"


def probe_driver_version(
    *,
    driver_info_path: str | os.PathLike[str] = "/usr/local/Ascend/driver/version.info",
    allow_npu_smi: bool = False,
) -> str:
    """Read Ascend driver version from ``version.info`` or bounded ``npu-smi``."""
    path = Path(driver_info_path)
    if path.is_file():
        ver = _extract_version_from_info(path)
        if ver:
            return ver
    if allow_npu_smi:
        out = _bounded_run(("npu-smi", "info", "-t", "board"))
        if out:
            match = _DRIVER_RE.search(out)
            if match:
                return match.group(1).strip()
    return "unknown"


def _file_sha256_prefix(path: Path) -> str | None:
    try:
        return f"so:{sha256_file(path)[:_DIGEST_CHARS]}"
    except TimeoutError:
        raise
    except OSError as exc:
        _dfx_trace.record_degraded("fingerprint_file_hash_failed", str(exc))
        return None


def probe_custom_op_libs(
    *,
    modules: Mapping[str, Any] | None = None,
    so_paths: Mapping[str, str | os.PathLike[str]] | None = None,
) -> dict[str, str]:
    """Collect sorted versions/digests for non-CANN custom operator libraries."""
    mod_map = modules or {}
    path_map = so_paths or {}
    result: dict[str, str] = {}
    for name in _CUSTOM_OP_LIBS:
        if name in path_map and path_map[name]:
            so_hash = _file_sha256_prefix(Path(path_map[name]))
            if so_hash:
                result[name] = so_hash
                continue
        mod = mod_map.get(name)
        mod_file = getattr(mod, "__file__", None) if mod is not None else None
        if isinstance(mod_file, str) and mod_file.endswith(".so") and Path(mod_file).is_file():
            so_hash = _file_sha256_prefix(Path(mod_file))
            if so_hash:
                result[name] = so_hash
                continue
        vcs = _pep610_vcs_commit(name) or _pep610_vcs_commit(name.replace("_", "-"))
        if vcs:
            result[name] = vcs
            continue
        ver = (
            getattr(mod, "__version__", None)
            or _safe_dist_version(name)
            or _safe_dist_version(name.replace("_", "-"))
        )
        result[name] = str(ver).strip() if ver else "absent"
    return result


def _resolve_npu_smi_card_chip(physical_id: int) -> tuple[int, int | None]:
    """Map ``Chip Phy-ID`` to ``(NPU ID, Chip ID)`` via ``npu-smi info -m`` for dual-die A3."""
    mapping_out = _bounded_run(("npu-smi", "info", "-m")) or ""
    for row in parse_npu_smi_mapping(mapping_out):
        if row.phy_id == physical_id:
            return row.npu_id, row.chip_id
    return physical_id, None


def _clock_observation(text: str, chip_id: int | None) -> SmiCommonObservation | None:
    rows = parse_npu_smi_common(text)
    if not rows:
        return None
    # The usage parser retains chip sections even when they have no clock readings.
    scoped = [row.chip_id for row in parse_npu_smi_usages(text) if row.chip_id is not None]
    if chip_id is not None and scoped:
        return next((row for row in rows if row.chip_id == chip_id), None)
    if len(scoped) > 1:
        return None
    if scoped:
        return next((row for row in rows if row.chip_id == scoped[0]), None)
    return rows[0]


def _select_chip_section(common_out: str, chip_id: int | None) -> str:
    """Slice the matching ``Chip ID : <chip_id>`` block from dual-die ``npu-smi info -t common``."""
    headers = re.findall(r"^\s*Chip\s+ID\s*:\s*(\d+)\b", common_out, flags=re.I | re.M)
    cur_freq_hits = re.findall(r"AI\s*Core\s+Current\s+Freq\s*\(MHz\)", common_out, flags=re.I)
    if chip_id is None:
        return "" if (len(headers) > 1 or len(cur_freq_hits) > 1) else common_out
    if not headers:
        return "" if len(cur_freq_hits) > 1 else common_out
    blocks = re.split(r"(?=^\s*Chip\s+ID\s*:\s*\d+\b)", common_out, flags=re.I | re.M)
    pattern = re.compile(rf"^\s*Chip\s+ID\s*:\s*{int(chip_id)}\b", re.I | re.M)
    for block in blocks:
        if pattern.search(block):
            return block
    return ""


def classify_npu_smi_clock_sample(scoped: str) -> dict[str, Any]:
    """Classify one chip-scoped ``npu-smi info -t common`` snippet for live vs idle-DVFS clock evidence."""
    return _classify_clock_observation(_clock_observation(scoped, None))


def _classify_clock_observation(row: SmiCommonObservation | None) -> dict[str, Any]:
    cur_freq = row.current_freq_mhz if row and (row.current_freq_mhz or 0) > 0 else None
    cfg_freq = row.configured_freq_mhz if row and (row.configured_freq_mhz or 0) > 0 else None
    usage_pct = row.aicore_usage_pct if row and row.aicore_usage_pct is not None and row.aicore_usage_pct >= 0 else None

    idle_dvfs = usage_pct is not None and usage_pct <= 0.0
    effective_freq = cur_freq
    source_tag = "npu-smi_cur_freq_mhz" if cur_freq is not None else "unavailable"
    if cur_freq is not None and idle_dvfs and cfg_freq is not None and cfg_freq > cur_freq:
        effective_freq = cfg_freq
        source_tag = "configured_freq_fallback"
    elif cur_freq is not None and idle_dvfs:
        source_tag = "idle_dvfs_unqualified"

    load_qualified = cur_freq is not None and not idle_dvfs
    return {
        "cur_freq_mhz": cur_freq,
        "configured_freq_mhz": cfg_freq,
        "aicore_usage_pct": usage_pct,
        "idle_dvfs": idle_dvfs,
        "load_qualified": load_qualified,
        "effective_clock_mhz": effective_freq,
        "clock_source": source_tag,
    }


def probe_observed_clock(
    *,
    torch_npu: Any = None,
    device_properties: Mapping[str, Any] | None = None,
    physical_id: int | None = None,
    allow_npu_smi: bool = False,
) -> tuple[float | None, str]:
    """Read live NPU AIC clock in MHz without contaminating the static bucket key."""
    if torch_npu is not None:
        for attr in ("npu_get_clock_rate", "get_clock_rate"):
            getter = getattr(torch_npu, attr, None)
            if not callable(getter):
                continue
            try:
                value = float(getter())
            except TimeoutError:
                raise
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
                _dfx_trace.record_degraded("fingerprint_clock_probe_failed", str(exc))
                continue
            if math.isfinite(value) and value > 0:
                mhz = value / _HZ_PER_MHZ if value > _MAX_CLOCK_HZ else value
                return mhz, "torch_npu_clock_rate"
    if allow_npu_smi:
        chip_id: int | None = None
        cmd = ["npu-smi", "info", "-t", "common"]
        if physical_id is not None:
            card_id, chip_id = _resolve_npu_smi_card_chip(int(physical_id))
            cmd.extend(["-i", str(card_id)])
        out = _bounded_run(cmd)
        if not out and physical_id is not None and chip_id is not None and card_id != int(physical_id):
            out = _bounded_run(["npu-smi", "info", "-t", "common", "-i", str(int(physical_id))])
        if out:
            classified = _classify_clock_observation(_clock_observation(out, chip_id))
            eff = classified["effective_clock_mhz"]
            if eff is not None:
                return float(eff), str(classified["clock_source"])
    props = device_properties if isinstance(device_properties, Mapping) else {}
    nominal = props.get("clock_mhz")
    if isinstance(nominal, (int, float)) and not isinstance(nominal, bool) and math.isfinite(float(nominal)) and float(nominal) > 0:
        return float(nominal), "device_properties_nominal_mhz"
    return None, "unavailable"


def validate_clock_band(
    observed_clock_mhz: float | None,
    *,
    nominal_clock_mhz: float | None = None,
    baseline_clock_mhz: float | None = None,
    require_live_clock: bool = False,
) -> tuple[bool, str | None]:
    """Reject thermally throttled, out-of-band, or drifted clock readings from qualified hits."""
    if observed_clock_mhz is None:
        if require_live_clock:
            return False, "observed_clock_missing"
        return True, None
    obs = float(observed_clock_mhz)
    if not math.isfinite(obs) or obs <= 0:
        return False, "observed_clock_invalid"
    if nominal_clock_mhz is not None and math.isfinite(float(nominal_clock_mhz)) and float(nominal_clock_mhz) > 0:
        ratio = obs / float(nominal_clock_mhz)
        if ratio < _CLOCK_MIN_RATIO:
            return False, f"clock_thermally_throttled:{obs:.1f}<{_CLOCK_MIN_RATIO * float(nominal_clock_mhz):.1f}"
        if ratio > _CLOCK_MAX_RATIO:
            return False, f"clock_out_of_band:{obs:.1f}>{_CLOCK_MAX_RATIO * float(nominal_clock_mhz):.1f}"
    if baseline_clock_mhz is not None and math.isfinite(float(baseline_clock_mhz)) and float(baseline_clock_mhz) > 0:
        drift_pct = abs(obs - float(baseline_clock_mhz)) / float(baseline_clock_mhz) * 100.0
        if drift_pct > _CLOCK_DRIFT_PCT:
            return False, f"clock_drift_exceeded:{drift_pct:.2f}pct>{_CLOCK_DRIFT_PCT:.1f}pct"
    return True, None


def static_bucket_key(fingerprint: Mapping[str, Any]) -> dict[str, Any]:
    """Project strictly static stack-identity fields (zero host/ordinal/clock jitter)."""
    hw = fingerprint.get("hw_geometry")
    hw_clean = {str(k): v for k, v in sorted(hw.items())} if isinstance(hw, Mapping) else {}
    cann_pkgs = fingerprint.get("cann_packages")
    pkgs_clean = (
        {str(k): str(v) for k, v in sorted(cann_pkgs.items())}
        if isinstance(cann_pkgs, Mapping)
        else {}
    )
    custom = fingerprint.get("custom_op_libs")
    custom_clean = (
        {str(k): str(v) for k, v in sorted(custom.items())}
        if isinstance(custom, Mapping)
        else {}
    )
    bucket: dict[str, Any] = {
        "sku": str(fingerprint.get("sku") or "unknown"),
        "soc_arch": str(fingerprint.get("soc_arch") or infer_soc_arch(str(fingerprint.get("sku") or ""))),
        "hw_geometry": hw_clean,
        "driver_version": str(fingerprint.get("driver_version") or "unknown"),
        "cann_version": str(fingerprint.get("cann_version") or "unknown"),
        "cann_innerversion": str(fingerprint.get("cann_innerversion") or "unknown"),
        "cann_packages": pkgs_clean,
        "torch_version": str(fingerprint.get("torch_version") or "absent"),
        "torch_npu_version": str(fingerprint.get("torch_npu_version") or "absent"),
        "va_commit": str(fingerprint.get("va_commit") or "absent"),
        "triton_version": str(fingerprint.get("triton_version") or "absent"),
        "custom_op_libs": custom_clean,
        "profiler_version": str(fingerprint.get("profiler_version") or PROFILER_VERSION),
        "timing_protocol_id": str(fingerprint.get("timing_protocol_id") or DEFAULT_TIMING_PROTOCOL_ID),
        "cache_partition": str(fingerprint.get("cache_partition") or "shared"),
    }
    fw_name = str(fingerprint.get("framework_name") or "").strip()
    fw_ver = str(fingerprint.get("framework_version") or "").strip()
    fw_commit = str(fingerprint.get("framework_commit") or "").strip()
    if (
        (fw_name and fw_name != "absent")
        or (fw_ver and fw_ver != "absent")
        or (fw_commit and fw_commit != "absent")
    ):
        bucket["framework_name"] = fw_name or "absent"
        bucket["framework_version"] = fw_ver or "absent"
        bucket["framework_commit"] = fw_commit or "absent"
    return bucket


def compute_env_fingerprint_id(fingerprint: Mapping[str, Any]) -> str:
    """Compute ``env-<sku_slug>-cann<cann_short>-<sha256[:16]>`` from static fields only."""
    static = static_bucket_key(fingerprint)
    sku_slug = _SLUG_RE.sub("_", static["sku"].lower()).strip("_") or "unknown"
    cann_short = _VER_SLUG_RE.sub("_", static["cann_version"].lower()).strip("_") or "unknown"
    digest = canonical_sha256(static)[:_DIGEST_CHARS]
    return f"env-{sku_slug}-cann{cann_short}-{digest}"


def probe_env_fingerprint(
    *,
    sku: str | None = None,
    soc_arch: str | None = None,
    device_properties: Mapping[str, Any] | None = None,
    torch: Any = None,
    torch_npu: Any = None,
    modules: Mapping[str, Any] | None = None,
    so_paths: Mapping[str, str | os.PathLike[str]] | None = None,
    cann_root: str | os.PathLike[str] | None = None,
    driver_info_path: str | os.PathLike[str] = "/usr/local/Ascend/driver/version.info",
    explicit_va_commit: str | None = None,
    va_repo_root: str | os.PathLike[str] | None = None,
    framework_name: str | None = None,
    framework_version: str | None = None,
    framework_commit: str | None = None,
    timing_protocol_id: str = DEFAULT_TIMING_PROTOCOL_ID,
    cache_partition: str = "shared",
    observed_clock_mhz: float | None = None,
    clock_source: str | None = None,
    nominal_clock_mhz: float | None = None,
    physical_id: int | None = None,
    allow_npu_smi: bool = False,
    environ: Mapping[str, str] | None = None,
    home: str | None = None,
) -> dict[str, Any]:
    """Assemble and portable-scrub a complete ``mindie-bench-env/1`` fingerprint receipt."""
    props = device_properties if isinstance(device_properties, Mapping) else {}
    resolved_sku = str(sku or props.get("name") or "unknown").strip() or "unknown"
    resolved_arch = str(soc_arch or infer_soc_arch(resolved_sku)).strip() or "unknown"
    hw_geometry = {
        "aic_count": props.get("aic_count"),
        "aiv_count": props.get("vector_count") if props.get("aiv_count") is None else props.get("aiv_count"),
        "l2_bytes": props.get("l2_bytes"),
        "hbm_bytes": props.get("hbm_bytes"),
    }
    cann_info = probe_cann_version(cann_root=cann_root, environ=environ)
    driver_ver = probe_driver_version(driver_info_path=driver_info_path, allow_npu_smi=allow_npu_smi)
    mod_map = dict(modules or {})
    va_commit = probe_va_commit(
        explicit_va_commit=explicit_va_commit,
        va_module=mod_map.get("vllm_ascend"),
        va_repo_root=va_repo_root,
    )
    torch_ver = str(getattr(torch, "__version__", None) or _safe_dist_version("torch") or "absent")
    torch_npu_ver = str(getattr(torch_npu, "__version__", None) or _safe_dist_version("torch_npu") or "absent")
    triton_mod = mod_map.get("triton")
    triton_ver = str(
        getattr(triton_mod, "__version__", None)
        or _safe_dist_version("triton")
        or _safe_dist_version("triton-ascend")
        or "absent"
    )
    custom_libs = probe_custom_op_libs(modules=mod_map, so_paths=so_paths)
    if observed_clock_mhz is None:
        obs_mhz, obs_source = probe_observed_clock(
            torch_npu=torch_npu,
            device_properties=props,
            physical_id=physical_id,
            allow_npu_smi=allow_npu_smi,
        )
    else:
        obs_mhz = float(observed_clock_mhz)
        obs_source = str(clock_source or "explicit")
    payload: dict[str, Any] = {
        "schema": ENV_SCHEMA,
        "sku": resolved_sku,
        "soc_arch": resolved_arch,
        "hw_geometry": hw_geometry,
        "driver_version": driver_ver,
        "cann_version": cann_info["cann_version"],
        "cann_innerversion": cann_info["cann_innerversion"],
        "cann_packages": cann_info["cann_packages"],
        "torch_version": torch_ver,
        "torch_npu_version": torch_npu_ver,
        "va_commit": va_commit,
        "triton_version": triton_ver,
        "custom_op_libs": custom_libs,
        "profiler_version": PROFILER_VERSION,
        "timing_protocol_id": str(timing_protocol_id or DEFAULT_TIMING_PROTOCOL_ID),
        "cache_partition": str(cache_partition or "shared"),
        "observed_clock_mhz": obs_mhz,
        "clock_source": obs_source,
    }
    fw_n = str(framework_name or "").strip()
    fw_v = str(framework_version or "").strip()
    fw_c = str(framework_commit or "").strip()
    if (fw_n and fw_n != "absent") or (fw_v and fw_v != "absent") or (fw_c and fw_c != "absent"):
        payload["framework_name"] = fw_n or "absent"
        payload["framework_version"] = fw_v or "absent"
        payload["framework_commit"] = fw_c or "absent"
    resolved_home = os.environ.get("HOME") if home is None else home
    scrubbed = portable_receipt(payload, home=resolved_home)
    scrubbed["env_fingerprint_id"] = compute_env_fingerprint_id(scrubbed)
    return scrubbed


def parse_framework_spec(framework: str | None) -> tuple[str, str | None]:
    """Parse ``<framework>[@<version>]`` into canonical ``(name, version_or_none)``."""
    raw = str(framework or "").strip()
    if not raw or raw.lower() == "absent":
        return "absent", None
    if "@" in raw:
        name_part, ver_part = raw.split("@", 1)
        ver = ver_part.strip() or None
    else:
        name_part, ver = raw, None
    key = name_part.strip().lower().replace("_", "-")
    canonical = _FRAMEWORK_ALIASES.get(key, name_part.strip())
    return canonical or "absent", ver


def probe_framework_identity(
    *,
    framework: str | None = None,
    framework_version: str | None = None,
    framework_commit: str | None = None,
    modules: Mapping[str, Any] | None = None,
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, str]:
    """Resolve canonical multi-framework ``(name, version, commit)`` across vLLM-Ascend/MindIE-LLM/SGLang."""
    parsed_name, parsed_ver = parse_framework_spec(framework)
    mod_map = modules or {}
    if parsed_name == "absent":
        for candidate in SUPPORTED_FRAMEWORKS:
            dists = _FRAMEWORK_DISTS[candidate]
            if any(_safe_dist_version(d) for d in dists) or mod_map.get(_FRAMEWORK_MOD_KEYS[candidate]) is not None:
                parsed_name = candidate
                break

    version = str(framework_version or parsed_ver or "").strip()
    commit = str(framework_commit or "").strip()
    dists = _FRAMEWORK_DISTS.get(parsed_name, (parsed_name,) if parsed_name != "absent" else ())
    mod = mod_map.get(_FRAMEWORK_MOD_KEYS.get(parsed_name, parsed_name.replace("-", "_")))

    if not version and parsed_name != "absent":
        for dist_name in dists:
            found_ver = _safe_dist_version(dist_name)
            if found_ver:
                version = found_ver
                break
        if not version and mod is not None:
            mod_ver = getattr(mod, "__version__", None)
            if mod_ver:
                version = str(mod_ver).strip()

    if not commit and parsed_name != "absent":
        for dist_name in dists:
            vcs = _pep610_vcs_commit(dist_name)
            if vcs:
                commit = vcs
                break
        if not commit:
            resolved_root = Path(repo_root).expanduser() if repo_root is not None else None
            if resolved_root is None and mod is not None:
                mod_file = getattr(mod, "__file__", None)
                if mod_file:
                    resolved_root = Path(mod_file).resolve().parent
            git_rev = _git_checkout_commit(resolved_root)
            if git_rev:
                commit = git_rev
        if not commit and version:
            commit = f"wheel:{version}"

    return {
        "framework_name": parsed_name or "absent",
        "framework_version": version or "absent",
        "framework_commit": commit or "absent",
    }


def compute_stack_fingerprint(fingerprint: Mapping[str, Any]) -> str:
    """Compute portable ``cal-<sku_slug>-<fw_slug>-cann<cann_short>-<sha256[:16]>`` from static fields."""
    static = static_bucket_key(fingerprint)
    dies = fingerprint.get("dies_per_package")
    if isinstance(dies, int) and not isinstance(dies, bool) and dies > 0:
        static = {**static, "dies_per_package": dies}
    sku_slug = _SLUG_RE.sub("_", static["sku"].lower()).strip("_") or "unknown"
    fw_name = str(static.get("framework_name") or "generic")
    fw_ver = str(static.get("framework_version") or "")
    fw_raw = f"{fw_name}_{fw_ver}" if fw_ver and fw_ver != "absent" else fw_name
    fw_slug = _SLUG_RE.sub("_", fw_raw.lower()).strip("_") or "generic"
    cann_short = _SLUG_RE.sub("_", static["cann_version"].lower()).strip("_") or "unknown"
    digest = canonical_sha256(static)[:_DIGEST_CHARS]
    return f"cal-{sku_slug}-{fw_slug}-cann{cann_short}-{digest}"


def collect_stack_fingerprint(
    *,
    framework: str | None = None,
    cann: str | None = None,
    sku: str | None = None,
    soc_arch: str | None = None,
    dies_per_package: int | None = None,
    device_properties: Mapping[str, Any] | None = None,
    torch: Any = None,
    torch_npu: Any = None,
    modules: Mapping[str, Any] | None = None,
    so_paths: Mapping[str, str | os.PathLike[str]] | None = None,
    cann_root: str | os.PathLike[str] | None = None,
    driver_info_path: str | os.PathLike[str] = "/usr/local/Ascend/driver/version.info",
    explicit_va_commit: str | None = None,
    va_repo_root: str | os.PathLike[str] | None = None,
    framework_version: str | None = None,
    framework_commit: str | None = None,
    timing_protocol_id: str = DEFAULT_TIMING_PROTOCOL_ID,
    cache_partition: str = "shared",
    observed_clock_mhz: float | None = None,
    clock_source: str | None = None,
    nominal_clock_mhz: float | None = None,
    physical_id: int | None = None,
    allow_npu_smi: bool = False,
    check_cann9_mspti: bool = True,
    environ: Mapping[str, str] | None = None,
    home: str | None = None,
) -> dict[str, Any]:
    """Collect a portable Stage-1 stack fingerprint with multi-framework + CANN 9.x MSPTI status."""
    fw_info = probe_framework_identity(
        framework=framework,
        framework_version=framework_version,
        framework_commit=framework_commit,
        modules=modules,
        repo_root=va_repo_root,
    )
    receipt = probe_env_fingerprint(
        sku=sku,
        soc_arch=soc_arch,
        device_properties=device_properties,
        torch=torch,
        torch_npu=torch_npu,
        modules=modules,
        so_paths=so_paths,
        cann_root=cann_root,
        driver_info_path=driver_info_path,
        explicit_va_commit=explicit_va_commit,
        va_repo_root=va_repo_root,
        framework_name=fw_info["framework_name"],
        framework_version=fw_info["framework_version"],
        framework_commit=fw_info["framework_commit"],
        timing_protocol_id=timing_protocol_id,
        cache_partition=cache_partition,
        observed_clock_mhz=observed_clock_mhz,
        clock_source=clock_source,
        nominal_clock_mhz=nominal_clock_mhz,
        physical_id=physical_id,
        allow_npu_smi=allow_npu_smi,
        environ=environ,
        home=home,
    )
    if (
        cann is not None
        and str(cann).strip()
        and str(cann).strip().lower() != "auto"
        and receipt.get("cann_version") == "unknown"
    ):
        receipt["cann_version"] = str(cann).strip()

    mspti_available = False
    mspti_reason: str | None = None
    if check_cann9_mspti:
        try:
            install = discover_cann9(cann_root=cann_root, env=environ)
            mspti_available = bool(install.major_version >= CANN_MSPTI_MIN_MAJOR_VERSION)
        except TimeoutError:
            raise
        except ProfilerUsageError as exc:
            mspti_available = False
            mspti_reason = str(exc)

    resolved_dies = (
        int(dies_per_package)
        if isinstance(dies_per_package, int) and not isinstance(dies_per_package, bool) and dies_per_package > 0
        else (2 if receipt.get("soc_arch") in {"A3", "A5"} else 1)
    )
    receipt["dies_per_package"] = resolved_dies
    receipt["mspti_available"] = mspti_available
    if mspti_reason is not None:
        receipt["mspti_reason"] = mspti_reason
    if nominal_clock_mhz is not None and math.isfinite(float(nominal_clock_mhz)) and float(nominal_clock_mhz) > 0:
        receipt["nominal_clock_mhz"] = float(nominal_clock_mhz)
    elif isinstance(device_properties, Mapping) and device_properties.get("clock_mhz") is not None:
        receipt["nominal_clock_mhz"] = float(device_properties["clock_mhz"])
    else:
        receipt["nominal_clock_mhz"] = None

    resolved_home = os.environ.get("HOME") if home is None else home
    scrubbed = portable_receipt(receipt, home=resolved_home)
    scrubbed["env_fingerprint_id"] = compute_env_fingerprint_id(scrubbed)
    scrubbed["stack_fingerprint"] = compute_stack_fingerprint(scrubbed)
    return scrubbed


__all__ = [
    "CACHE_PARTITIONS",
    "CPU_SMOKE_PROTOCOL_ID",
    "DEFAULT_TIMING_PROTOCOL_ID",
    "ENV_SCHEMA",
    "NON_LIVE_CLOCK_SOURCES",
    "OPTIONAL_FRAMEWORK_BUCKET_KEYS",
    "STATIC_BUCKET_KEYS",
    "SUPPORTED_FRAMEWORKS",
    "canonical_env_json",
    "classify_npu_smi_clock_sample",
    "collect_stack_fingerprint",
    "compute_env_fingerprint_id",
    "compute_stack_fingerprint",
    "infer_soc_arch",
    "is_live_clock_source",
    "parse_framework_spec",
    "probe_cann_packages",
    "probe_cann_version",
    "probe_custom_op_libs",
    "probe_driver_version",
    "probe_env_fingerprint",
    "probe_framework_identity",
    "probe_observed_clock",
    "probe_va_commit",
    "static_bucket_key",
    "validate_clock_band",
]
