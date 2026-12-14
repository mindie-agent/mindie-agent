# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Probe, calibrate, validate, and certify Ascend SKUs through live or offline evidence."""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from mindie_agent.sim.backends import ascend_profiles, scale_explicit_placement_device
from mindie_agent.sim.backends.ascend import apply_observed_aicore_clock
from mindie_agent.sim.calibration.primitive_fitter import (
    FIT_CAPTURE_SCHEMA,
    decode_fit_capture,
    fit_primitives,
)
from mindie_agent.sim.feature_mechanisms import default_stack_registry
from mindie_agent.sim.ir.abi_derivation import derive_modeled_abi_invocation
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.observations.acquisition import (
    _LeaseValue,
    acquire_coordinator_host_queue_lease,
    validate_host_queue_grant,
)
from mindie_agent.sim.observations.multilevel import FrozenFitManifest
from mindie_agent.sim.primitives import sealer as _canonical_sealer
from mindie_agent.sim.primitives.loader import default_primitives_dir
from mindie_agent.sim.primitives.schema import PrimitiveTable, parse_primitive_table
from mindie_agent.sim.schema import json_wire
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping

from . import contracts, whitebox_runner
from .contracts import GateCheckOutcome, SiliconProfileConflict, SocProbeRecord, TimeoutBudget
from .operator_pipeline import _document, _document_rows, _is_document, _read_document
from .profiler_normalizer import (
    acquire_stage3_observations,
    assign_plan_point_level,
)
from .scoped_profiles import ResolvedSkuProfile, resolve_sku_profile, temporary_scaffold_profile

if TYPE_CHECKING:
    from mindie_agent.sim.calibration.primitive_fitter import PrimitiveFit
    from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
    from mindie_agent.sim.observations.multilevel import EvaluationRunner

    from .profiler_normalizer import _Document, _DocumentDict, _ProfilerJson

MAX_IDLE_AICORE_UTIL_PCT, MAX_IDLE_HBM_UTIL_PCT = 2, 10
_DEFAULT_SSH_PORT = 22
_FABRIC_BW_MIN_RATIO, _FABRIC_BW_MAX_RATIO = 0.5, 1.25
_ABSENT_CANN_TOKENS = frozenset({"", "unmeasured", "unknown"})
_SCAFFOLD_PROBE_MODEL, _SCAFFOLD_PROBE_FAMILY = "qwen3-32b", "qkv_projection"
_KNOWN_ARCH_PRESETS = frozenset({contracts.ARCH_PRESET_22, contracts.ARCH_PRESET_35})
_ISA_TOKEN_TO_PRESET = {"npu_arch_2201": contracts.ARCH_PRESET_22, "arch22": contracts.ARCH_PRESET_22, "dav-c220": contracts.ARCH_PRESET_22,
    "npu_arch_3510": contracts.ARCH_PRESET_35, "arch35": contracts.ARCH_PRESET_35, "dav-c310": contracts.ARCH_PRESET_35,}
_NPU_ARCH_CODE_TO_PRESET = {"2201": contracts.ARCH_PRESET_22, "3510": contracts.ARCH_PRESET_35}
_PROBE_INT_FIELDS: tuple[str, ...] = ("aic_count", "aiv_count", "hbm_bytes", "l2_bytes", "ub_bytes", "dies_per_package", "ranks_per_node", "aicore_freq_mhz", "l1_bytes", "l0a_bytes", "l0b_bytes", "l0c_bytes")
_LIVE_PREFERRED_FIELDS = frozenset({"aic_count", "hbm_bytes", "aicore_freq_mhz", "dies_per_package", "ranks_per_node"})
_INI_ARCH_SPECS: tuple[tuple[str | None, str], ...] = (("version", "npuarch"), ("version", "arch_preset"), ("version", "ccec_aic_version"), ("version", "ccec_cube_version"), ("socinfo", "compute_arch"), (None, "npuarch"), (None, "arch_preset"), (None, "compute_arch"), (None, "isa_version"), (None, "cube_arch"), (None, "ai_core_arch"))
_INI_INT_SPECS: Mapping[str, tuple[tuple[str | None, str], ...]] = {
    "aic_count": (("socinfo", "ai_core_cnt"), ("socinfo", "cube_core_cnt"), (None, "ai_core_cnt"), (None, "aic_count"), (None, "cube_core_cnt")),
    "aiv_count": (("socinfo", "vector_core_cnt"), ("socinfo", "ai_vector_core_cnt"), (None, "vector_core_cnt"), (None, "aiv_count"), (None, "ai_vector_core_cnt")),
    "aicore_freq_mhz": (("aicorespec", "cube_freq"), ("socinfo", "aic_freq"), (None, "aic_freq"), (None, "aicore_freq"), (None, "cube_freq"), (None, "ai_core_freq")),}
_INI_SIZE_SPECS: Mapping[str, tuple[tuple[str | None, str], ...]] = {"l2_bytes": (("socinfo", "l2_size"), (None, "l2_size"), (None, "l2_cache_size")),
    "ub_bytes": (("aicorespec", "ub_size"), ("vectorcorespec", "ub_size"), ("socinfo", "ub_size"), (None, "ub_size"), (None, "unified_buffer_size")),
    "l1_bytes": (("aicorespec", "l1_size"), (None, "l1_size"), (None, "l1_buffer_size")),
    "l0a_bytes": (("aicorespec", "l0_a_size"), ("aicorespec", "l0a_size"), (None, "l0_a_size"), (None, "l0a_size"), (None, "l0a_buffer_size")),
    "l0b_bytes": (("aicorespec", "l0_b_size"), ("aicorespec", "l0b_size"), (None, "l0_b_size"), (None, "l0b_size"), (None, "l0b_buffer_size")),
    "l0c_bytes": (("aicorespec", "l0_c_size"), ("aicorespec", "l0c_size"), (None, "l0_c_size"), (None, "l0c_size"), (None, "l0c_buffer_size")),
    "hbm_bytes": (("socinfo", "memory_size"), ("socinfo", "hbm_size"), (None, "hbm_size"), (None, "memory_size")),}
_SAFE_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SIZE_UNIT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmg]?i?b)?\s*$", re.IGNORECASE)
_TOPO_ROW_RE = re.compile(r"(?m)^\s*((?:NPU|Phy-ID)\d+)\s+(?:X|SYS|PHB|PIX|PXB|HCCS(?:_SW)?|SIO|NA)\b")
_UNIT_MULTIPLIERS = {"": 1, "b": 1, "kb": 1024, "kib": 1024, "mb": contracts.MIB_BYTES, "mib": contracts.MIB_BYTES, "gb": contracts.GIB_BYTES, "gib": contracts.GIB_BYTES}
_SAFE_CONTAINER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

class _L0Sealer(Protocol):
    def build_primitive_table_with_diagnostics(self, *, sku: str, cann_version: str, endpoint_alias: str, campaign_id: str,
        raw_measurements: Mapping[str, JsonValue], profile: Slot[ResolvedSkuProfile] = EMPTY_SLOT,) -> tuple[JsonObject, list[JsonObject], list[JsonObject]]: ...

def load_canonical_l0_sealer(repo_root: str | Path | None = None) -> _L0Sealer:
    'Return the single canonical installed L0 primitive sealer ``mindie_agent.sim.primitives.sealer``.'
    del repo_root
    return _canonical_sealer
def _resolve_arch_preset_token(raw: str) -> str:
    low = str(raw or "").strip().lower()
    if not low:
        return ""
    return _NPU_ARCH_CODE_TO_PRESET.get(low) or _ISA_TOKEN_TO_PRESET.get(low) or next((p for tok, p in _ISA_TOKEN_TO_PRESET.items() if tok in low), "")
def _parse_size_bytes(raw: _ProfilerJson, *, default_unit: str = "b") -> int:
    if raw is None or raw == "":
        return 0
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return int(round(float(raw) * _UNIT_MULTIPLIERS[default_unit]))
    m = _SIZE_UNIT_RE.match(str(raw))
    if m is None:
        return 0
    magnitude: str = m.group(1)
    unit: str | None = m.group(2)
    return int(round(float(magnitude) * _UNIT_MULTIPLIERS.get((unit or default_unit).lower(), 1)))

def parse_platform_config_ini(ini_text: str) -> _DocumentDict:
    """Parse section-qualified CANN ``platform_config/<SocName>.ini`` hardware facts."""
    sections: dict[str, dict[str, str]] = {}
    flat: dict[str, str] = {}
    cur_sec = ""
    for line in ini_text.splitlines():
        clean = line.split("#", 1)[0].split(";", 1)[0].strip()
        if not clean:
            continue
        if clean.startswith("[") and clean.endswith("]"):
            cur_sec = clean[1:-1].strip().lower()
            sections.setdefault(cur_sec, {})
        elif "=" in clean:
            k, v = clean.split("=", 1)
            kl, vs = k.strip().lower(), v.strip()
            sections.setdefault(cur_sec, {})[kl] = vs
            flat.setdefault(kl, vs)

    def _lookup(*specs: tuple[str | None, str]) -> str | None:
        return next((src[k] for s, k in specs if (src := flat if s is None else sections.get(s, {})) and k in src and src[k] != ""), None)
    preset = next((res for spec in _INI_ARCH_SPECS if (raw := _lookup(spec)) is not None and (res := _resolve_arch_preset_token(raw))), "")
    parsed: _DocumentDict = {"soc_version": _lookup(("version", "soc_version"), ("socinfo", "soc_version"), (None, "soc_version"), (None, "soc_name")) or "",
        "arch_preset": preset,
        "architecture": _lookup(("version", "architecture"), ("socinfo", "architecture"), (None, "architecture"), (None, "soc_family"), (None, "product_family")) or "",
        "ini_sha256": contracts.sha256_bytes(ini_text.encode("utf-8")) if ini_text.strip() else "",
        **{k: (int(m.group(1)) if (raw := _lookup(*sp)) is not None and (m := re.match(r"(\d+)", raw)) else None) for k, sp in _INI_INT_SPECS.items()},
        **{k: (_parse_size_bytes(raw) if (raw := _lookup(*sp)) is not None and _SIZE_UNIT_RE.match(raw) else None) for k, sp in _INI_SIZE_SPECS.items()},}
    parsed["present_fields"] = sorted(k for k in ("arch_preset", "architecture", *_PROBE_INT_FIELDS) if parsed.get(k) not in (None, ""))
    return parsed

def parse_npu_smi_topology(common_text: str, topo_text: str = "") -> _DocumentDict:
    """Extract AIC count, frequency, HBM bytes, and topology hints from ``npu-smi`` text."""
    def _opt_re(pattern: str) -> int | None:
        match = re.search(rf"{pattern}\s*:\s*(\d+)", common_text, re.IGNORECASE)
        return int(match.group(1)) if match else None
    hbm_mb = _opt_re(r"HBM[- ]Capacity\(MB\)")
    chip_matches: list[str] = re.findall(r"(?mi)^\s*Chip ID\s*:\s*(\d+)", common_text)
    chip_ids = set(chip_matches)
    dies = len(chip_ids) if chip_ids else None
    topo_matches: list[str] = _TOPO_ROW_RE.findall(topo_text)
    topo_rows = set(topo_matches)
    return {"aic_count": _opt_re(r"Aicore Count"), "aicore_freq_mhz": _opt_re(r"Aicore Freq\(MHZ\)"),
        "hbm_bytes": (hbm_mb * contracts.MIB_BYTES) if hbm_mb is not None else None,
        "dies_per_package": dies, "ranks_per_node": max(dies or 1, len(topo_rows)) if topo_rows else None,
        "fabric_hints": {k: 1.0 for tok, k in (("SIO", "d2d_intra_package"), ("HCCS", "d2d_intra_node")) if tok in topo_text},}

def verify_idle_die_telemetry(info_text: str, common_text: str, *, npu_id: int = 0) -> _DocumentDict:
    """Fail closed unless target NPU die has zero running processes and idle AICore/HBM."""
    contracts._require(bool(re.search(rf"No running processes found in NPU {npu_id}(?!\d)", info_text)), f"onboarding_npu_not_idle:npu={npu_id}")

    def _opt_int(label: str) -> int | None:
        m = re.search(rf"{re.escape(label)}\s*:\s*(\d+)", common_text)
        return int(m.group(1)) if m else None
    aic_u, hbm_u = _opt_int("Aicore Usage Rate(%)"), _opt_int("HBM Usage Rate(%)")
    if aic_u is None or hbm_u is None:
        raise ModelingError("onboarding_npu_telemetry_missing")
    contracts._require(not (aic_u > MAX_IDLE_AICORE_UTIL_PCT), f"onboarding_npu_busy:aicore_util={aic_u}")
    contracts._require(not (hbm_u > MAX_IDLE_HBM_UTIL_PCT), f"onboarding_npu_busy:hbm_util={hbm_u}")
    return {"npu_id": npu_id, "aicore_util_pct": aic_u, "hbm_util_pct": hbm_u, "observed_aic_count": _opt_int("Aicore Count") or 0, "observed_aicore_freq_mhz": _opt_int("Aicore Freq(MHZ)") or 0}
def _ssh_exec(endpoint_alias: str, remote_cmd: str, *, timeout_s: int, endpoints_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    raw: _ProfilerJson = contracts.read_bounded_json(endpoints_path or (Path.home() / ".mindie" / "endpoints.json"))
    eps = _document(raw.get("endpoints", raw)) if _is_document(raw) else {}
    if endpoint_alias not in eps:
        raise ModelingError(f"onboarding_endpoint_unknown:{contracts.sanitize_public_alias(endpoint_alias, 'ep')}")
    ep = dict(_document(eps[endpoint_alias]))
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={contracts.DEFAULT_SSH_CONNECT_TIMEOUT_S}", "-o", "StrictHostKeyChecking=yes", "-o", "LogLevel=ERROR", "-p", str(_probe_integer(ep.get("port", _DEFAULT_SSH_PORT)))]
    if ep.get("identity_file"):
        cmd.extend(["-i", str(ep["identity_file"])])
    cmd.extend(["-l", str(ep.get("user", "root")), "--", str(ep["host"]), remote_cmd])
    try:
        window_options = contracts.subprocess_window_kwargs()
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False, creationflags=window_options.get("creationflags", 0))
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"onboarding_ssh_timeout:timeout_s={timeout_s}") from exc
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"onboarding_ssh_failed:{exc}") from exc
def _probe_integer(value: _ProfilerJson) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"invalid_probe_integer:{value!r}")
def _probe_number(value: _ProfilerJson) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"invalid_probe_number:{value!r}")
def _profile_reference_clock_mhz(entry: Mapping[str, JsonValue]) -> float | None:
    dev = entry.get("device")
    raw = dev.get("aicore_freq_mhz", JsonNull.NULL) if isinstance(dev, dict) else JsonNull.NULL
    if json_wire.is_wire_null(raw):
        src = entry.get("source")
        decl = src.get("declaration") if isinstance(src, dict) else None
        raw = decl.get("configured_clock_mhz", JsonNull.NULL) if isinstance(decl, dict) else JsonNull.NULL
    return None if json_wire.is_wire_null(raw) else json_wire.wire_number(raw, "configured_clock_mhz")
def _validate_profile_against_probe(probe: SocProbeRecord, profile: ResolvedSkuProfile, *, observed_fields: frozenset[str],
) -> tuple[list[SiliconProfileConflict], _DocumentDict]:
    entry = profile.declaration
    hw = whitebox_runner.materialize_sku_hardware(probe.soc_name, profile_override=profile)
    die = hw.dies[0]
    dp = datapath_for_die(die)
    bufs = dict(die.buffers)
    conflicts: list[SiliconProfileConflict] = []

    def _cmp(field: str, obs: _ProfilerJson, decl: _ProfilerJson) -> None:
        if field in observed_fields and obs != decl:
            conflicts.append(SiliconProfileConflict(field, obs, decl, f"silicon_profile_conflict:{field}:observed={obs}:declared={decl}"))
    _cmp("arch_preset", probe.arch_preset, str(dp.arch_id))
    _cmp("architecture", probe.architecture.lower(), hw.arch_family.lower())
    _cmp("aic_count", probe.aic_count, int(dp.aic_count))
    _cmp("aiv_count", probe.aiv_count, int(dp.aiv_count))
    _cmp("dies_per_package", probe.dies_per_package, json_wire.wire_integer(entry["dies_per_package"], "dies_per_package"))
    if not json_wire.is_wire_null(entry.get("ranks_per_node", JsonNull.NULL)):
        _cmp("ranks_per_node", probe.ranks_per_node, json_wire.wire_integer(entry["ranks_per_node"], "ranks_per_node"))
    _cmp("hbm_bytes", probe.hbm_bytes, int(die.memory_bytes))
    decl_mhz = _profile_reference_clock_mhz(entry)
    if decl_mhz is not None and probe.aicore_freq_mhz > 0:
        _cmp("aicore_freq_mhz", int(probe.aicore_freq_mhz), int(round(decl_mhz)))
    for fname, val, bk in (("l2_bytes", probe.l2_bytes, "l2"), ("ub_bytes", probe.ub_bytes, "ub"), ("l1_bytes", probe.l1_bytes, "l1"), ("l0a_bytes", probe.l0a_bytes, "l0a"), ("l0b_bytes", probe.l0b_bytes, "l0b"), ("l0c_bytes", probe.l0c_bytes, "l0c")):
        _cmp(fname, val, int(bufs.get(bk, 0)))
    buffer_units = dict(die.buffer_units)
    if int(buffer_units.get("l2", 1)) != 1:
        conflicts.append(SiliconProfileConflict("buffer_units.l2", 1, buffer_units.get("l2"), "silicon_profile_conflict:buffer_units.l2_must_be_1"))
    chans = _profile_section(entry.get("transfer_channels", JsonNull.NULL), "transfer_channels")
    for cname, bw in probe.fabric_channels:
        if cname not in chans:
            conflicts.append(SiliconProfileConflict(f"fabric_channels.{cname}", bw, None, f"silicon_profile_conflict:fabric_channel_missing:{cname}"))
        elif bw > 0.0:
            channel = json_wire.wire_mapping(chans[cname], cname)
            decl_bw = json_wire.wire_number(channel.get("uni_peak_bw_gbps") or 0.0, "uni_peak_bw_gbps")
            if decl_bw > 0.0 and not (_FABRIC_BW_MIN_RATIO * decl_bw <= bw <= _FABRIC_BW_MAX_RATIO * decl_bw):
                conflicts.append(SiliconProfileConflict(f"fabric_channels.{cname}", bw, decl_bw, f"silicon_profile_conflict:fabric_bw_drift:{cname}"))
    summary: _DocumentDict = {"arch_id": str(dp.arch_id), "aic_count": int(dp.aic_count), "aiv_count": int(dp.aiv_count), "l2_bytes": int(bufs.get("l2", 0)), "hbm_bytes": int(die.memory_bytes), "fabric_channels": sorted(chans)}
    if decl_mhz is not None:
        summary["aicore_freq_mhz"] = decl_mhz
    return conflicts, summary
def _profile_section(value: JsonValue, label: str) -> JsonObject:
    return {} if json_wire.is_wire_null(value) or not value else json_wire.wire_mapping(value, label)
def _scaffold_sku_profile(probe: SocProbeRecord, all_profiles: Mapping[str, JsonObject], *, base_template_sku: str) -> ResolvedSkuProfile:
    contracts._require(base_template_sku in all_profiles, f"silicon_template_sku_unknown:{base_template_sku}")
    tmpl_prof = all_profiles[base_template_sku]
    base = deepcopy(tmpl_prof)
    dev = json_wire.wire_mapping(base["device"], "device")
    compute_arch = _profile_section(dev.get("compute_arch", JsonNull.NULL), "compute_arch")
    base_preset = str(compute_arch.get("preset") or "")
    if (base_preset, base["architecture"]) != (probe.arch_preset, probe.architecture):
        raise ModelingError(f"silicon_template_arch_mismatch:template={base_template_sku}:"
                            f"template_arch={base['architecture']}:{base_preset}:" f"probe_arch={probe.architecture}:{probe.arch_preset}")
    resource_units = json_wire.wire_mapping(dev["resource_units"], "resource_units")
    base_aic = json_wire.wire_integer(dev["compute_units"], "compute_units")
    base_aiv = json_wire.wire_integer(resource_units.get("vector", base_aic * 2), "vector")
    dev["compute_units"], resource_units["vector"] = probe.aic_count, probe.aiv_count
    scale_explicit_placement_device(dev, {"compute_units": probe.aic_count, "resource_units": {"vector": probe.aiv_count}}, probe.aic_count, base_aic, base_aiv)
    template_source = _profile_section(tmpl_prof.get("source", JsonNull.NULL), "source")
    tmpl_decl = dict(_profile_section(template_source.get("declaration", JsonNull.NULL), "declaration"))
    if probe.aicore_freq_mhz > 0:
        ref_mhz = _profile_reference_clock_mhz(tmpl_prof)
        if ref_mhz is not None:
            dev = apply_observed_aicore_clock({**dev, "observed_aicore_freq_mhz": float(probe.aicore_freq_mhz)}, tmpl_prof, reference_mhz=Slot.of(ref_mhz))
            dev.pop("observed_aicore_freq_mhz", None)
            base["device"] = dev
        else:
            dev["aicore_freq_mhz"] = float(probe.aicore_freq_mhz)
        tmpl_decl["configured_clock_mhz"] = float(probe.aicore_freq_mhz)
    dev["memory_bytes"] = probe.hbm_bytes
    for pool, val in (("l2", probe.l2_bytes), ("ub", probe.ub_bytes), ("l1", probe.l1_bytes), ("l0a", probe.l0a_bytes), ("l0b", probe.l0b_bytes), ("l0c", probe.l0c_bytes)):
        if val > 0:
            json_wire.wire_mapping(dev["buffers"], "buffers")[pool] = val
    mechanisms = dev.get("physical_mechanisms")
    if probe.l2_bytes > 0 and isinstance(mechanisms, dict):
        mem_h = mechanisms.get("memory_hierarchy")
        if isinstance(mem_h, dict):
            mem_h["l2_capacity_bytes"] = probe.l2_bytes
            provenance = mem_h.get("provenance")
            if isinstance(provenance, dict):
                provenance["l2_capacity_bytes"] = probe.l2_bytes
    json_wire.wire_mapping(dev["buffer_units"], "buffer_units")["l2"] = 1
    base["architecture"], base["dies_per_package"] = probe.architecture, probe.dies_per_package
    base["ranks_per_node"] = base["physical_ranks_per_node"] = probe.ranks_per_node
    channels = _profile_section(base.get("transfer_channels", JsonNull.NULL), "transfer_channels")
    for cname, bw in probe.fabric_channels:
        if cname in channels and bw > 0.0:
            json_wire.wire_mapping(channels[cname], cname)["uni_peak_bw_gbps"] = float(bw)
    src: JsonObject = {**json_wire.wire_mapping(base["source"], "source"), "calibration": {"calibrated": False, "rate_provenance": "declared_nominal",
                        "source_sku": probe.soc_name, "anchor_sku": base_template_sku, "capture_uri": probe.capture_uri},
        "soc_probe": json_wire.normalize_json_object(probe.to_dict()),}
    if tmpl_decl:
        src["declaration"] = tmpl_decl
    base["source"] = src
    return ResolvedSkuProfile.from_declaration(probe.soc_name, base, abi_template_sku=base_template_sku)
def _verify_scaffold_origin(sku: str, profile: ResolvedSkuProfile) -> _DocumentDict:
    """Compile a single QKV projection ABI witness against the candidate profile."""
    from mindie_agent.sim.prediction.structure import parse_case
    from mindie_agent.sim.schema.step import StepRequest
    case_document: _DocumentDict = whitebox_runner.compose_onboarding_case(_SCAFFOLD_PROBE_MODEL, sku, profile_override=profile, tp=1, layers=1,)
    case = parse_case(case_document)
    _, compiled = whitebox_runner.compile_onboarding_plan(case, StepRequest("decode", scope="body"), profile_override=profile)
    plan = compiled.physical_plan
    ops = tuple(op for _, rank_ops in compiled.logical_nodes for op in rank_ops if op.semantic_kind == _SCAFFOLD_PROBE_FAMILY)
    kernels = tuple(kernel for _, rank_kernels in plan.kernels_by_rank for kernel in rank_kernels)
    region, selected = whitebox_runner.select_physical_region(kernels, ops, region_id=f"{sku}:scaffold", hook_id="probe-soc")
    if len(selected) != 1:
        raise ModelingError(f"silicon_scaffold_projection_count:{sku}:{len(selected)}")
    kernel, = selected
    abi = derive_modeled_abi_invocation(kernel).invocation
    contracts._require(abi.status == "complete", f"silicon_scaffold_abi_incomplete:{sku}:{abi.status}")
    return {"abi_template_sku": profile.abi_template_sku, "physical_plan_sha256": plan.physical_plan_sha256,
        "subgraph_region": contracts._dataclass_document(region), "abi_invocation": contracts._compact_invocation(abi),}
def _collect_probe_evidence(raw_doc: _Document, ini_f: _Document, smi_f: _Document) -> tuple[_DocumentDict, frozenset[str], list[SiliconProfileConflict]]:
    decl_src: _DocumentDict = {k: _probe_integer(raw_doc[k]) for k in _PROBE_INT_FIELDS if raw_doc.get(k) is not None and not isinstance(raw_doc.get(k), bool)}
    if (norm_ap := _resolve_arch_preset_token(str(raw_doc.get("arch_preset") or ""))):
        decl_src["arch_preset"] = norm_ap
    if (raw_arch := str(raw_doc.get("architecture") or "").strip()):
        decl_src["architecture"] = raw_arch
    smi_src = {k: _probe_integer(smi_f[k]) for k in _LIVE_PREFERRED_FIELDS if smi_f.get(k) is not None}
    ini_src: _DocumentDict = {k: _probe_integer(ini_f[k]) for k in _PROBE_INT_FIELDS if ini_f.get(k) is not None}
    ini_src.update({sk: str(ini_f[sk]).strip() for sk in ("arch_preset", "architecture") if str(ini_f.get(sk) or "").strip()})
    conflicts: list[SiliconProfileConflict] = []
    resolved: _DocumentDict = {}
    observed: set[str] = set()
    for field in ("arch_preset", "architecture", *_PROBE_INT_FIELDS):
        ordered = (("npu_smi", smi_src), ("platform_config_ini", ini_src), ("declared", decl_src)) if field in _LIVE_PREFERRED_FIELDS else (("platform_config_ini", ini_src), ("npu_smi", smi_src), ("declared", decl_src))
        if not (present := [(name, src[field]) for name, src in ordered if field in src]):
            continue
        observed.add(field)
        p_name, p_val = present[0]
        resolved[field] = p_val
        conflicts.extend(SiliconProfileConflict(field, p_val, ov, f"silicon_profile_conflict:{field}:{p_name}={p_val}:{on}={ov}") for on, ov in present[1:] if ov != p_val)
    return resolved, frozenset(observed), conflicts
@dataclass(frozen=True, slots=True)
class _SkuProbeOutcome:
    receipt: _DocumentDict
    profile: ResolvedSkuProfile | None
@runtime_checkable
class _ProbeReturnCode(Protocol):
    @property
    def returncode(self) -> int | str: ...
@runtime_checkable
class _ProbeStdout(Protocol):
    @property
    def stdout(self) -> str | bytes | None: ...

_ProbeCommandResult = _ProbeReturnCode | _ProbeStdout

def probe_soc(*, endpoint_alias: str = "", probe_json: str | Path | None = None, profiles_path: str | Path | None = None,
    scaffold_out: str | Path | None = None, allow_scaffold: bool = False, base_template_sku: str = "",
    container: str = "", npu_id: int = 0, campaign_id: str = "camp-probe-soc",
    timeout_s: int = contracts.DEFAULT_PROBE_TIMEOUT_S, ssh_runner: Callable[[str, str, int], _ProbeCommandResult] | None = None,) -> _DocumentDict:
    """Probe SoC evidence and validate or scaffold a resolved SKU profile."""
    return _probe_soc(endpoint_alias=endpoint_alias, probe_json=probe_json, profiles_path=profiles_path,
        scaffold_out=scaffold_out, allow_scaffold=allow_scaffold, base_template_sku=base_template_sku,
        container=container, npu_id=npu_id, campaign_id=campaign_id, timeout_s=timeout_s, ssh_runner=ssh_runner,).receipt
def _probe_soc(*, endpoint_alias: str = "", probe_json: str | Path | None = None, profiles_path: str | Path | None = None,
    scaffold_out: str | Path | None = None, allow_scaffold: bool = False, base_template_sku: str = "",
    container: str = "", npu_id: int = 0, campaign_id: str = "camp-probe-soc",
    timeout_s: int = contracts.DEFAULT_PROBE_TIMEOUT_S, ssh_runner: Callable[[str, str, int], _ProbeCommandResult] | None = None,) -> _SkuProbeOutcome:
    if probe_json is not None:
        raw_doc: _ProfilerJson = contracts.read_bounded_json(probe_json)
        contracts._require(bool(_is_document(raw_doc)), "soc_probe_json_not_mapping")
    elif endpoint_alias.strip():
        contracts._require(not (container and not _SAFE_CONTAINER_RE.fullmatch(container)), f"soc_probe_container_invalid:{container}")
        py_cmd = ("python3 -c \"import ctypes,json,os,subprocess; " "soc=os.environ.get('ASCEND_SOC_NAME',''); "
            f"print(json.dumps({{'aclrt_soc_name':soc,'npu_smi_common':subprocess.run(['npu-smi','info','-t','common','-i','{int(npu_id)}'],capture_output=True,text=True).stdout}}))\""
        )
        remote = f"docker exec {shlex.quote(container)} sh -lc {shlex.quote(py_cmd)}" if container else py_cmd
        done = ssh_runner(endpoint_alias, remote, int(timeout_s)) if ssh_runner else _ssh_exec(endpoint_alias, remote, timeout_s=int(timeout_s))
        returncode = done.returncode if isinstance(done, _ProbeReturnCode) else 1
        contracts._require(int(returncode) == 0, f"soc_probe_ssh_failed:rc={returncode}")
        stdout = done.stdout if isinstance(done, _ProbeStdout) else ""
        live_doc: _ProfilerJson = json.loads(stdout or "{}")
        raw_doc = live_doc
    else:
        raise ModelingError("soc_probe_requires_probe_json_or_endpoint_alias")
    document = _document(raw_doc)
    ini_f = parse_platform_config_ini(str(document.get("platform_config_ini") or ""))
    smi_f = parse_npu_smi_topology(str(document.get("npu_smi_common") or ""), str(document.get("npu_smi_topo") or ""))
    acl_soc, decl_soc, ini_soc = str(document.get("aclrt_soc_name") or "").strip(), str(document.get("soc_name") or "").strip(), str(ini_f["soc_version"] or "").strip()
    soc_pairs = [(n, v) for n, v in (("aclrt_soc_name", acl_soc), ("soc_name", decl_soc), ("platform_config_ini.soc_version", ini_soc)) if v]
    contracts._require(bool(soc_pairs), "soc_probe_missing_soc_name")
    soc_name = soc_pairs[0][1]
    early_conflicts: list[SiliconProfileConflict] = [
        SiliconProfileConflict(on, soc_name, ov, f"silicon_profile_conflict:soc_name:{soc_pairs[0][0]}={soc_name}:{on}={ov}")
        for on, ov in soc_pairs[1:] if ov != soc_name]
    raw_fab = document.get("fabric_channels")
    fab_pairs = tuple(sorted((str(k), _probe_number(v)) for k, v in raw_fab.items())) if _is_document(raw_fab) else ()
    ev_vals, observed_fields, source_conflicts = _collect_probe_evidence(document, ini_f, smi_f)
    early_conflicts.extend(source_conflicts)
    probe_payload: _DocumentDict = dict(document)
    probe = SocProbeRecord(soc_name=soc_name, arch_preset=str(ev_vals.get("arch_preset") or ""), architecture=str(ev_vals.get("architecture") or "").upper(),
        aic_count=_probe_integer(ev_vals.get("aic_count", 0)), aiv_count=_probe_integer(ev_vals.get("aiv_count", 0)),
        hbm_bytes=_probe_integer(ev_vals.get("hbm_bytes", 0)), l2_bytes=_probe_integer(ev_vals.get("l2_bytes", 0)), ub_bytes=_probe_integer(ev_vals.get("ub_bytes", 0)),
        dies_per_package=_probe_integer(ev_vals.get("dies_per_package", 1)), ranks_per_node=_probe_integer(ev_vals.get("ranks_per_node", 1)),
        aicore_freq_mhz=_probe_integer(ev_vals.get("aicore_freq_mhz", 0)), l1_bytes=_probe_integer(ev_vals.get("l1_bytes", 0)),
        l0a_bytes=_probe_integer(ev_vals.get("l0a_bytes", 0)), l0b_bytes=_probe_integer(ev_vals.get("l0b_bytes", 0)), l0c_bytes=_probe_integer(ev_vals.get("l0c_bytes", 0)),
        endpoint_alias=contracts.sanitize_public_alias(endpoint_alias or str(document.get("endpoint_alias") or ""), "local"),
        cann_version=str(document.get("cann_version") or "unmeasured").strip(), platform_ini_sha256=str(ini_f["ini_sha256"]),
        capture_uri=contracts.build_capture_uri(f"soc-probe/{contracts.sanitize_public_campaign_id(campaign_id)}", json.dumps(probe_payload, sort_keys=True).encode("utf-8")),
        fabric_channels=fab_pairs,)
    checked = set(observed_fields) | {"soc_name"}
    if probe.cann_version.lower() not in _ABSENT_CANN_TOKENS:
        checked.add("cann_version")
    if probe.platform_ini_sha256:
        checked.add("platform_ini_sha256")
    required = {"arch_preset", "architecture", "aic_count", "aiv_count", "hbm_bytes", "l2_bytes", "ub_bytes", "dies_per_package", "ranks_per_node"}
    missing = required - observed_fields
    if probe.arch_preset not in _KNOWN_ARCH_PRESETS:
        missing.add("arch_preset")
    if not probe.platform_ini_sha256 and {"arch_preset", "architecture"} & missing:
        missing.add("platform_ini_sha256")
    required_counts = {"aic_count": probe.aic_count, "aiv_count": probe.aiv_count, "hbm_bytes": probe.hbm_bytes,
        "l2_bytes": probe.l2_bytes, "ub_bytes": probe.ub_bytes, "dies_per_package": probe.dies_per_package, "ranks_per_node": probe.ranks_per_node,}
    missing.update(field for field, value in required_counts.items() if value <= 0)
    if allow_scaffold and not base_template_sku:
        missing.add("base_template_sku")
    selected = resolve_sku_profile(soc_name, profiles_path=profiles_path)
    action = "validated_existing"
    scaffold_profile: _DocumentDict | None = None
    datapath_summary: _DocumentDict = {}
    conflicts = list(early_conflicts)
    scaffold_origin = None
    if selected is None and allow_scaffold and not missing and not early_conflicts:
        selected = _scaffold_sku_profile(probe, ascend_profiles(), base_template_sku=base_template_sku)
        action, scaffold_profile = "scaffolded_new", {soc_name: json_wire.plain_json_value(selected.to_dict())}
    if selected is not None:
        c2, datapath_summary = _validate_profile_against_probe(probe, selected, observed_fields=observed_fields)
        conflicts.extend(c2)
        if scaffold_profile is not None and not conflicts:
            scaffold_origin = _verify_scaffold_origin(soc_name, selected)
            if scaffold_out is not None:
                contracts.write_atomic_json(scaffold_out, scaffold_profile)
    elif early_conflicts:
        action = "conflict_detected"
    elif missing:
        action = "evidence_incomplete"
    else:
        raise ModelingError(f"silicon_profile_unknown:{soc_name}")
    status = "fail" if conflicts else "partial" if missing else "pass"
    slug = _SAFE_SLUG_RE.sub("_", soc_name.lower()).strip("_")
    arch_tag = "arch35" if (probe.arch_preset or datapath_summary.get("arch_id")) == contracts.ARCH_PRESET_35 else "arch22"
    conflict_receipts = [conflict.to_dict() for conflict in conflicts]
    result: _DocumentDict = {"stage": "probe-soc", "ok": status == "pass", "status": status, "checked_fields": sorted(checked), "missing_fields": sorted(missing),
        "action": action, "sku": soc_name, "probe": probe.to_dict(), "datapath": datapath_summary, "conflicts": conflict_receipts,
        "canonical_bindings": {"compose_sku": soc_name, "primitive_table_relpath": f"data/primitives/{arch_tag}_{slug}.json", "registered_stacks": sorted(default_stack_registry().list_stacks())},
        **({"error": "silicon_profile_conflict"} if conflicts else {}), **({"error_code": "SIM_SOC_PROBE_EVIDENCE_INCOMPLETE"} if status == "partial" else {}),
        **({"scaffold_profile": scaffold_profile} if scaffold_profile is not None else {}),
        **({"scaffold_origin": scaffold_origin} if scaffold_origin is not None else {}),}
    contracts.assert_sanitized_payload(result, field_name="probe_soc_result")
    return _SkuProbeOutcome(result, selected)

def _run_live_l0_bench(sku: str, endpoint_alias: str, campaign_id: str, cann_version: str, repo_root: Path, timeout_s: int, visible_devices: Sequence[int], dies_per_pkg: int, profile_override: ResolvedSkuProfile | None) -> _DocumentDict:
    contracts._require(bool(endpoint_alias.strip()), "live_l0_bench_requires_endpoint_alias")
    script = repo_root / "tools" / "bench_l0_primitives.py"
    contracts._require(bool(script.is_file()), f"bench_l0_primitives_not_found:{script}")
    eff_npu, eff_chip = divmod(int(visible_devices[0]), max(1, dies_per_pkg)) if visible_devices else (0, 0)
    with tempfile.TemporaryDirectory(prefix="msim-l0-") as tmp_dir:
        tmp = Path(tmp_dir)
        out_t, out_m = tmp / "l0.json", tmp / "manifest.json"
        args = ["--endpoint-alias", endpoint_alias, "--sku", sku, "--campaign-id", campaign_id, "--cann-version", cann_version, "--npu-id", str(eff_npu), "--chip-id", str(eff_chip), "--out", str(out_t), "--manifest", str(out_m)]
        if profile_override is not None:
            profile_doc: _DocumentDict = {sku: json_wire.plain_json_value(profile_override.declaration)}
            args.extend(["--profile-json", str(contracts.write_atomic_json(tmp / "profile.json", profile_doc))])
        if visible_devices:
            args.extend(["--visible-devices", ",".join(str(int(d)) for d in visible_devices)])
        done = contracts.run_python_script(script, args, cwd=repo_root, timeout_s=timeout_s)
        contracts._require(done.returncode == 0, f"bench_l0_primitives_failed:rc={done.returncode}")
        cap: _ProfilerJson = contracts.read_bounded_json(tmp / "captures" / f"{out_t.stem}.capture.json")
        payload = cap.get("payload") if _is_document(cap) else None
        if not _is_document(payload):
            raise ModelingError("bench_l0_primitives_missing_capture_dict")
        return dict(payload)

def _manifest_cann_by_digest(repo_root: str | Path | None, manifest_path: str | Path | None) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for p in (*( [Path(manifest_path)] if manifest_path else [] ), contracts.resolve_repo_root(repo_root) / "data/primitives/manifest.json", default_primitives_dir() / "manifest.json"):
        if not p.is_file():
            continue
        try:
            doc: _ProfilerJson = json.loads(p.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            raise ModelingError(f"onboarding_primitive_manifest_read_failed:{p}") from exc
        tables = _document(doc.get("tables") or {}) if _is_document(doc) else {}
        for entry in tables.values():
            if _is_document(entry):
                cann = str(entry.get("cann_version") or "").strip()
                if cann.lower() in _ABSENT_CANN_TOKENS:
                    continue
                if entry.get("capture_uri") and "/" in str(entry["capture_uri"]):
                    mapping.setdefault(str(entry["capture_uri"]).rsplit("/", 1)[-1].lower(), set()).add(cann)
                if entry.get("envelope_sha256"):
                    mapping.setdefault(str(entry["envelope_sha256"]).lower(), set()).add(cann)
    return mapping
def _fit_offline_capture(raw_l0: _Document | None, raw_fab: _Document | None, sku: str, requested_cann: str, campaign: str,) -> PrimitiveFit | None:
    if not raw_l0 or raw_l0.get("schema_version") != FIT_CAPTURE_SCHEMA:
        return None
    captures = tuple(decode_fit_capture(json_wire.normalize_json_object(doc)) for doc in (raw_l0, raw_fab) if doc is not None)
    env = captures[0].environment
    contracts._require(env.sku == sku, f"bench_sample_sku_mismatch:expected={sku}:got={env.sku}")
    if requested_cann.lower() not in _ABSENT_CANN_TOKENS and requested_cann != env.cann_version:
        raise ModelingError(f"cann_version_provenance_conflict:requested={requested_cann}:observed={env.cann_version}")
    return fit_primitives(captures, campaign_id=campaign)

_FABRIC_PRIMITIVES = frozenset({"P18_hccl_collective_band", "P19_direct_peer_window", "P20_host_dma_sync"})

def _measurement_coverage(table: PrimitiveTable) -> dict[str, bool]:
    calibrated = {name for name, cell in table.primitives.items() if cell.status == "calibrated"}
    return {"l0": bool(calibrated - _FABRIC_PRIMITIVES), "fabric": bool(calibrated & _FABRIC_PRIMITIVES)}

def calibrate_l0_and_fabric(*, sku: str, endpoint_alias: str = "", raw_l0_json: str | Path | None = None, raw_fabric_json: str | Path | None = None,
    out_primitives: str | Path | None = None, manifest_path: str | Path | None = None, train_manifest_out: str | Path | None = None,
    campaign_id: str = "camp-onboard-l0", cann_version: str = "unmeasured", l0_budget_s: int = contracts.DEFAULT_L0_BUDGET_S,
    fabric_budget_s: int = contracts.DEFAULT_FABRIC_BUDGET_S, cleanup_grace_s: int = contracts.DEFAULT_CLEANUP_GRACE_S,
    outer_timeout_s: int | None = None, live_bench: bool = False, repo_root: str | Path | None = None, profiler_root: str | Path | None = None,
    coordinator_bin: str = "", profile_override: ResolvedSkuProfile | None = None, profiles_path: str | Path | None = None,
    lease_acquirer: Callable[[str, int], AbstractContextManager[Mapping[str, _LeaseValue]]] | None = None,
    l0_runner: Callable[[str, int], _Document] | None = None, fabric_runner: Callable[[str, int], _Document] | None = None, ) -> _DocumentDict:
    'Stage 2: Calibrate P01..P20 L0 + fabric via single canonical ``mindie_agent.sim.primitives.sealer``.'
    del profiler_root
    eff_outer = outer_timeout_s if outer_timeout_s is not None else int(l0_budget_s) + int(fabric_budget_s) + int(cleanup_grace_s)
    budget = TimeoutBudget((("l0_primitives", int(l0_budget_s)), ("fabric_dma", int(fabric_budget_s))), cleanup_grace_s=int(cleanup_grace_s), outer_timeout_s=int(eff_outer))
    profile = resolve_sku_profile(sku, profile_override, profiles_path=profiles_path)
    if profile is None:
        raise ModelingError(f"unknown_sku_profile:{sku}")
    hw = whitebox_runner.materialize_sku_hardware(sku, profile_override=profile)
    die = hw.dies[0]
    clean_camp = contracts.sanitize_public_campaign_id(campaign_id, "camp-onboard-l0")
    sealer = load_canonical_l0_sealer(repo_root)
    require_grant = bool(live_bench or lease_acquirer is not None)
    lease_ctx: AbstractContextManager[Mapping[str, _LeaseValue]] = (lease_acquirer(sku, budget.outer_timeout_s) if lease_acquirer is not None
        else (acquire_coordinator_host_queue_lease(endpoint_alias, npu_count=1, ttl_seconds=budget.outer_timeout_s, min_subprocess_timeout_s=budget.total_inner_s, cleanup_grace_s=budget.cleanup_grace_s, coordinator_bin=coordinator_bin) if live_bench
              else nullcontext({"lease_mode": "offline_replay" if (raw_l0_json or l0_runner) else "uncalibrated_dry_run"})))
    cap_digests: list[str] = []
    with lease_ctx as raw_lease:
        if require_grant:
            _, _, granted_devs, _ = validate_host_queue_grant(raw_lease, required_devices=1, min_ttl_seconds=budget.total_inner_s + budget.cleanup_grace_s)
        else:
            granted_devs = []
        raw_l0: _DocumentDict | None = None
        if raw_l0_json is not None:
            p_l0 = Path(raw_l0_json)
            cap_digests.append(contracts.sha256_bytes(p_l0.read_bytes()))
            parsed = _read_document(p_l0)
            payload = parsed.get("payload")
            raw_l0 = dict(payload) if parsed.keys() == {"tag", "payload"} and _is_document(payload) else dict(parsed)
        elif l0_runner is not None:
            raw_l0 = dict(l0_runner(sku, int(l0_budget_s)))
        elif live_bench:
            raw_l0 = _run_live_l0_bench(sku, endpoint_alias, clean_camp, cann_version, contracts.resolve_repo_root(repo_root), int(l0_budget_s), granted_devs, hw.dies_per_package, profile)
        raw_fab: _DocumentDict | None = None
        if raw_fabric_json is not None:
            p_f = Path(raw_fabric_json)
            cap_digests.append(contracts.sha256_bytes(p_f.read_bytes()))
            parsed_f = _read_document(p_f)
            raw_fab = dict(_document(parsed_f["payload"])) if parsed_f.keys() == {"tag", "payload"} else dict(parsed_f)
        elif fabric_runner is not None:
            raw_fab = dict(fabric_runner(sku, int(fabric_budget_s)))
    for label, src in (("raw_l0", raw_l0), ("raw_fabric", raw_fab)):
        if src is not None and src.get("device_name") and str(src["device_name"]).strip() != sku:
            raise ModelingError(f"bench_sample_sku_mismatch:{label}:expected={sku}:got={src['device_name']}")
    merged = dict(raw_l0 or {}) if (raw_l0 is not None or raw_fab is not None) else None
    if merged is not None and raw_fab:
        for k, v in raw_fab.items():
            prior = merged.get(k)
            merged[k] = {**prior, **v} if _is_document(prior) and _is_document(v) else v

    # Cross-check CANN provenance across L0 capture, fabric capture, manifest, and request
    cann_map = _manifest_cann_by_digest(repo_root, manifest_path)
    ev_canns = {c for c in (*(str((src or {}).get(k) or "").strip() for src in (raw_l0, raw_fab) for k in ("cann_version", "runtime_cann_version")),
            *(c for d in cap_digests for c in cann_map.get(d, ())),) if c.lower() not in _ABSENT_CANN_TOKENS}
    if len(ev_canns) > 1:
        raise ModelingError(f"cann_version_provenance_conflict:observed={sorted(ev_canns)}")
    req_cann = str(cann_version or "").strip()
    if req_cann.lower() not in _ABSENT_CANN_TOKENS and ev_canns and req_cann not in ev_canns:
        raise ModelingError(f"cann_version_provenance_conflict:requested={req_cann}:observed={sorted(ev_canns)}")
    eff_cann = next(iter(sorted(ev_canns)), req_cann if req_cann.lower() not in _ABSENT_CANN_TOKENS else ("unmeasured" if merged is None else "unknown"))
    clean_ep = contracts.sanitize_public_alias(endpoint_alias or sku, "local")
    with temporary_scaffold_profile(sku, profile):
        fit = _fit_offline_capture(raw_l0, raw_fab, sku, eff_cann, clean_camp)
    conflicts: list[_Document] = []
    cov_matrix: list[_Document]
    if fit is None:
        envelope, sealed_conflicts, sealed_coverage = sealer.build_primitive_table_with_diagnostics( sku=sku, cann_version=eff_cann,
            endpoint_alias=clean_ep, campaign_id=clean_camp, raw_measurements=json_wire.normalize_json_object(merged or {}), profile=Slot.of(profile),)
        parsed_tbl = parse_primitive_table(envelope, verify_envelope=True)
        conflicts = [_document(json_wire.plain_json_value(item)) for item in sealed_conflicts]
        cov_matrix = [_document(json_wire.plain_json_value(item)) for item in sealed_coverage]
    else:
        parsed_tbl = fit.table
        envelope = parsed_tbl.to_envelope_dict()
        eff_cann = fit.environment.cann_version
        for pid, cell in parsed_tbl.primitives.items():
            metric_diagnostics = cell.parameters.get("metric_diagnostics")
            if metric_diagnostics is None:
                continue
            if not isinstance(metric_diagnostics, FrozenJsonMapping):
                raise TypeError("metric_diagnostics_requires_mapping")
            for metric, diagnostic in metric_diagnostics.items():
                if not isinstance(diagnostic, FrozenJsonMapping):
                    raise TypeError("metric_diagnostic_requires_mapping")
                reason = diagnostic["conflict_reason"]
                if not isinstance(reason, str):
                    raise TypeError("metric_conflict_reason_requires_text")
                conflicts.append({"sku": sku, "cann_version": eff_cann, "primitive": pid, "metric": metric, "reason": reason})
        cov_matrix = [{"primitive": pid, "status": cell.status} for pid, cell in parsed_tbl.primitives.items()]
    table_payload = _document(json_wire.plain_json_value(envelope))
    cap_uri = str(_document(table_payload["provenance"])["capture_uri"])
    primitives = _document(table_payload["primitives"])
    cal_cnt = sum(1 for cell_payload in primitives.values() if _document(cell_payload).get("status") == "calibrated")
    if out_primitives is not None:
        contracts.write_atomic_json(out_primitives, table_payload)
    train_root = f"{clean_camp}-{contracts.sha256_bytes(f'l0-train:{sku}:{parsed_tbl.envelope_sha256}'.encode())[:contracts.SHORT_DIGEST_LEN]}"
    buffers = dict(die.buffers)
    train_manifest: _DocumentDict = {"schema": contracts.TRAIN_OBSERVATION_MANIFEST_SCHEMA, "sku": sku, "campaign_id": clean_camp, "cann_version": eff_cann, "train_lineage_root": train_root, "primitives_envelope_sha256": parsed_tbl.envelope_sha256, "capture_uri": cap_uri, "calibrated_count": cal_cnt, "cold_ring_l2_multiplier": contracts.COLD_RING_L2_MULTIPLIER, "l2_bytes": int(buffers.get("l2", 0))}
    if train_manifest_out is not None:
        contracts.write_atomic_json(train_manifest_out, train_manifest)
    lease_pub: _DocumentDict = contracts.sanitize_lease_for_receipt(raw_lease)
    rec_u, rec_w = contracts.collect_receipt_warnings(lease_pub)
    measurements = _measurement_coverage(parsed_tbl)
    ok = all(measurements.values())
    out: _DocumentDict = {"stage": "calibrate-l0-and-fabric", "ok": ok, "status": "calibrated" if ok else "partial" if cal_cnt else "uncalibrated",
        "measurements": measurements, "sku": sku, "cann_version": eff_cann, "calibrated_count": cal_cnt, "budget": budget.to_dict(),
        "hardware": {"architecture": hw.arch_family, "abi_template_sku": profile.abi_template_sku, "hbm_bytes": die.memory_bytes}, "lease": lease_pub,
        "primitives_envelope_sha256": parsed_tbl.envelope_sha256, "primitives_payload": table_payload, "train_manifest": train_manifest,
        "metric_conflicts": conflicts, "coverage_matrix": cov_matrix, "ready": False,
        "readiness": "heldout_evidence_required" if ok else "measurements_required",}
    if rec_u or rec_w:
        out["receipt_unconfirmed"], out["receipt_warning"] = rec_u, rec_w
    contracts.assert_sanitized_payload(out, field_name="calibrate_l0_result")
    return out

def validate_512_400k(*, sku: str, observations_json: str | Path | Sequence[_Document] | None = None,
    train_manifest_json: str | Path | _Document | None = None, primitives_json: str | Path | _Document | None = None,
    fits_json: str | Path | _Document | FrozenFitManifest | None = None, lineage_edges: Sequence[_ProfilerJson] = (),
    plan_out: str | Path | None = None, report_out: str | Path | None = None, threshold_pct: float = contracts.DEFAULT_HELDOUT_APE_THRESHOLD_PCT,
    atol_ns: int = contracts.DEFAULT_PHYSICAL_ATOL_NS, campaign_id: str = "camp-onboard-512-400k", live_profiler: bool = False,
    endpoint_alias: str = "", profiler_root: str | Path | None = None, coordinator_bin: str = "", capture_root: str | Path | None = None,
    require_capture_files: bool = False, profile_override: ResolvedSkuProfile | None = None, runner: EvaluationRunner | None = None,
    profiler_runner: Callable[[_Document], Sequence[_Document]] | None = None, abi_rejection_results: Sequence[_Document] | None = None,
    lease_acquirer: Callable[[str, int], AbstractContextManager[Mapping[str, _LeaseValue]]] | None = None, ) -> _DocumentDict:
    """Stage 3: Score disjoint 512..400K Anchor + Off-Grid Cliff + 2D + L1/L2/L3 benchmark suite."""
    cap_pct, eff_atol = contracts.validate_strict_threshold_pct(threshold_pct), contracts.validate_strict_atol_ns(atol_ns)
    hw = whitebox_runner.materialize_sku_hardware(sku, profile_override=profile_override)
    die = hw.dies[0]
    buffers, resource_units = dict(die.buffers), dict(die.resource_units)
    plan_doc: _DocumentDict = contracts.synthesize_sku_512_400k_plan(sku=sku, core_count=int(die.compute_units), l2_bytes=int(buffers.get("l2", 0)), campaign_id=campaign_id, profile_override=profile_override, vector_core_count=int(resource_units.get("vector", 0)) or None).to_dict()
    if plan_out is not None:
        contracts.write_atomic_json(plan_out, plan_doc)
    prim_tbl = parse_primitive_table(json_wire.normalize_json_object(_read_document(primitives_json))) if primitives_json is not None else None
    ext_train: list[str] = [str(plan_doc["train_lineage_root"])]
    if train_manifest_json is not None:
        tm = _read_document(train_manifest_json)
        if _is_document(tm) and tm.get("train_lineage_root"):
            ext_train.append(str(tm["train_lineage_root"]))
    rows, abi_obs, lease_pub, req_npus = acquire_stage3_observations(plan_doc, sku=sku, raw_source=observations_json, custom_runner=profiler_runner, live_profiler=live_profiler, endpoint_alias=endpoint_alias, profiler_root=profiler_root, coordinator_bin=coordinator_bin, capture_root=capture_root, profile_override=profile_override, abi_rejection_results=abi_rejection_results, lease_acquirer=lease_acquirer)
    train_points = _document_rows(plan_doc["train_points"])
    heldout_points = _document_rows(plan_doc["heldout_points"])
    exp_levels = {str(p["point_id"]): assign_plan_point_level(plan_doc, p) for p in (*train_points, *heldout_points)}
    scored: _DocumentDict = whitebox_runner.score_sealed_gate_cases(rows, sku=sku, runner=runner, threshold_pct=cap_pct, atol_ns=eff_atol, primitive_table=prim_tbl, profile_override=profile_override, external_train_roots=ext_train, manifest_lineage_edges=lineage_edges, fits_manifest=fits_json, expected_points=heldout_points, expected_train_points=train_points, expected_levels=exp_levels, capture_root=capture_root, require_capture_files=require_capture_files)
    abi_chk: _DocumentDict = contracts.evaluate_abi_rejections(_document_rows(plan_doc.get("abi_rejection_points") or ()), abi_obs)
    ok = bool(scored["ok"]) and bool(abi_chk["ok"])
    status = "insufficient_evidence" if scored["status"] == "insufficient_evidence" else ("pass" if ok else "fail")
    report: _DocumentDict = {"stage": "validate-512-400k", "ok": ok, "status": status, "sku": sku, "threshold_pct": cap_pct, "atol_ns": eff_atol,
        "plan_sha256": plan_doc["plan_sha256"], "required_ranks": req_npus, "acquisition_mode": "live_silicon" if live_profiler else "offline_reverify",
        "capture_files_verified": bool(scored["capture_files_verified"]), "lease": lease_pub, "primitives_envelope_sha256": prim_tbl.envelope_sha256 if prim_tbl else "",
        "fits_sha256": str(scored.get("fits_sha256") or ""), "missing_heldout_points": scored["missing_plan_points"], "missing_train_points": scored["missing_train_points"],
        "over_budget_points": scored["over_budget_points"], "failing_cases": scored["failing_cases"], "abi_rejection_check": abi_chk, "lineage": scored["lineage"],
        "heldout_summary": scored["heldout_summary"], "train_summary": scored["train_summary"], "residuals": scored["residuals"],}
    return contracts._finish_report(report, lease_pub, "validate_512_400k_report", report_out)

def verify_sku_gates(*, sku: str, validation_report_json: str | Path | _Document | None = None,
    multilevel_manifest_json: str | Path | _Document | None = None, fits_json: str | Path | _Document | FrozenFitManifest | None = None,
    lean_bounds_json: str | Path | Sequence[_Document] | None = None, primitives_json: str | Path | _Document | None = None,
    expected_cann_version: str = "", capture_root: str | Path | None = None, require_capture_files: bool = False, repo_root: str | Path | None = None,
    threshold_pct: float = contracts.DEFAULT_HELDOUT_APE_THRESHOLD_PCT, atol_ns: int = contracts.DEFAULT_PHYSICAL_ATOL_NS, run_repo_gates: bool = True,
    orthogonality_base: str | None = None, profile_override: ResolvedSkuProfile | None = None, runner: EvaluationRunner | None = None,
    out_receipt: str | Path | None = None, diagnosis_out: str | Path | None = None, stage2_lease: _Document | None = None, ) -> _DocumentDict:
    """Stage 4: Enforce multilevel <10% / max(10%, 2us), certified lower-bound non-inversion, governance & orthogonality gates."""
    cap_pct, eff_atol = contracts.validate_strict_threshold_pct(threshold_pct), contracts.validate_strict_atol_ns(atol_ns)
    if validation_report_json is None and multilevel_manifest_json is None:
        raise ModelingError("verify_sku_gates_requires_validation_report_or_manifest")
    prim_tbl: PrimitiveTable | None = None
    if primitives_json is not None:
        prim_tbl = parse_primitive_table(json_wire.normalize_json_object(_read_document(primitives_json)))
        contracts._require(prim_tbl.sku == sku, f"primitives_sku_mismatch:expected={sku}:got={prim_tbl.sku}")
        if expected_cann_version.strip() and str(prim_tbl.cann_version or "").strip() != expected_cann_version.strip():
            raise ModelingError(f"primitives_cann_version_mismatch:expected={expected_cann_version}:got={prim_tbl.cann_version}")
    fits_obj, fits_sha = (contracts.load_frozen_fit_manifest(fits_json, default_fit_id=f"onboarding-fits-{contracts.sanitize_public_alias(sku, 'sku')}") if fits_json is not None else (None, ""))
    if validation_report_json is not None:
        val_doc = dict(_read_document(validation_report_json))
        report_fits_sha = str(val_doc.get("fits_sha256") or "").strip().lower()
        if fits_obj is not None:
            if report_fits_sha and report_fits_sha != fits_sha.lower():
                raise ModelingError(f"fits_manifest_digest_mismatch:report={report_fits_sha}:supplied={fits_sha}")
            contracts.verify_fits_disjoint_from_residuals(fits_obj, val_doc)
    else:
        assert multilevel_manifest_json is not None
        mf = _read_document(multilevel_manifest_json)
        assert _is_document(mf)
        val_doc = validate_512_400k(sku=sku, observations_json=_document_rows(mf.get("cases") or ()), abi_rejection_results=_document_rows(mf.get("abi_rejection_results") or ()), primitives_json=primitives_json, fits_json=fits_obj, lineage_edges=contracts.parse_lineage_edges(mf.get("lineage_edges") or ()), capture_root=capture_root, require_capture_files=require_capture_files, profile_override=profile_override, runner=runner, threshold_pct=cap_pct, atol_ns=eff_atol)
    artifacts = {"primitives_envelope_sha256": prim_tbl.envelope_sha256 if prim_tbl else str(val_doc.get("primitives_envelope_sha256") or ""), "plan_sha256": str(val_doc.get("plan_sha256") or "")}
    if (eff_fits_sha := fits_sha or str(val_doc.get("fits_sha256") or "")):
        artifacts["fits_sha256"] = eff_fits_sha
    measurements = _measurement_coverage(prim_tbl) if prim_tbl is not None else {"l0": False, "fabric": False}
    agrees = prim_tbl is not None and val_doc.get("primitives_envelope_sha256") == prim_tbl.envelope_sha256
    calibration_ok = all(measurements.values()) and agrees
    calibration_metrics: tuple[tuple[str, bool], ...] = (*measurements.items(), ("primitives_digest_matches", agrees))
    calibration_gate = GateCheckOutcome("measured_calibration", calibration_ok, "pass" if calibration_ok else "fail", "heldout replay bound to measured L0 and fabric"
        if calibration_ok else "requires measured L0 and fabric and the matching heldout replay", calibration_metrics,)
    extra_warning: _DocumentDict = contracts.sanitize_lease_for_receipt(stage2_lease)
    all_ok, status, receipt, diagnosis = contracts.finalize_stage4_certification(schema=contracts.SKU_ONBOARDING_RECEIPT_SCHEMA, target_kind="sku", target_id=f"sku:{sku}", sku=sku, score_doc=val_doc, lean_bounds_json=lean_bounds_json, cap_pct=cap_pct, eff_atol=eff_atol, pre_gates=(calibration_gate,), ape_gate_name="multilevel_512_400k", artifacts=artifacts, extra_warning_records=(extra_warning,), capture_root=capture_root, require_capture_files=require_capture_files, repo_root=repo_root, run_repo_gates=run_repo_gates, orthogonality_base=orthogonality_base, out_receipt=out_receipt, diagnosis_out=diagnosis_out)
    return {"stage": "verify-gates", "ok": all_ok, "status": status, "sku": sku, "receipt": receipt, **({"diagnosis": diagnosis} if diagnosis is not None else {})}

def run_sku_onboarding(*, sku: str | None = None, endpoint_alias: str = "", probe_json: str | Path | None = None, raw_l0_json: str | Path | None = None,
    raw_fabric_json: str | Path | None = None, observations_json: str | Path | Sequence[_Document] | None = None,
    lean_bounds_json: str | Path | Sequence[_Document] | None = None, out_dir: str | Path | None = None, repo_root: str | Path | None = None,
    allow_scaffold: bool = False, base_template_sku: str = "", run_repo_gates: bool = True, profiles_path: str | Path | None = None,
    orthogonality_base: str | None = None, threshold_pct: float = contracts.DEFAULT_HELDOUT_APE_THRESHOLD_PCT, cann_version: str = "unmeasured",
    live_bench: bool = False, live_profiler: bool = False, profiler_root: str | Path | None = None, coordinator_bin: str = "",
    capture_root: str | Path | None = None, require_capture_files: bool = False, runner: EvaluationRunner | None = None,
    profiler_runner: Callable[[_Document], Sequence[_Document]] | None = None, abi_rejection_results: Sequence[_Document] | None = None,
    ) -> _DocumentDict:
    """Execute all 4 New-SKU onboarding stages end-to-end."""
    base_out = Path(out_dir) if out_dir is not None else None
    probe = _probe_soc(endpoint_alias=endpoint_alias, probe_json=probe_json, profiles_path=profiles_path,
        allow_scaffold=allow_scaffold, base_template_sku=base_template_sku, scaffold_out=(base_out / "scaffold_profile.json") if base_out else None,)
    s1, prof_ov = probe.receipt, probe.profile
    eff_sku = sku or str(s1["sku"])
    if eff_sku != s1["sku"]:
        raise ModelingError(f"resolved_sku_profile_sku_mismatch:{eff_sku}:{s1['sku']}")
    if not s1["ok"]:
        return {"stage": "run-all", "ok": False, "status": s1["status"], "sku": eff_sku, "stages": {"probe-soc": s1}}
    s2 = calibrate_l0_and_fabric(sku=eff_sku, endpoint_alias=endpoint_alias, raw_l0_json=raw_l0_json, raw_fabric_json=raw_fabric_json, out_primitives=(base_out / "primitives.json") if base_out else None, train_manifest_out=(base_out / "train_manifest.json") if base_out else None, cann_version=cann_version, live_bench=live_bench, repo_root=repo_root, profiler_root=profiler_root, coordinator_bin=coordinator_bin, profile_override=prof_ov)
    train_manifest = _document(s2["train_manifest"])
    primitives_payload = _document(s2["primitives_payload"])
    raw_lease = s2.get("lease")
    stage2_lease = _document(raw_lease) if raw_lease is not None else None
    s3 = validate_512_400k(sku=eff_sku, observations_json=observations_json, train_manifest_json=train_manifest, primitives_json=primitives_payload, plan_out=(base_out / "cliff_plan.json") if base_out else None, report_out=(base_out / "validation_report.json") if base_out else None, threshold_pct=threshold_pct, live_profiler=live_profiler, endpoint_alias=endpoint_alias, profiler_root=profiler_root, coordinator_bin=coordinator_bin, capture_root=capture_root, require_capture_files=require_capture_files, profile_override=prof_ov, runner=runner, profiler_runner=profiler_runner, abi_rejection_results=abi_rejection_results)
    s4 = verify_sku_gates(sku=eff_sku, validation_report_json=s3, lean_bounds_json=lean_bounds_json, primitives_json=primitives_payload, capture_root=capture_root, require_capture_files=require_capture_files, repo_root=repo_root, threshold_pct=threshold_pct, run_repo_gates=run_repo_gates, orthogonality_base=orthogonality_base, profile_override=prof_ov, runner=runner, out_receipt=(base_out / "sku_onboarding_receipt.json") if base_out else None, diagnosis_out=(base_out / "tail_diagnosis.json") if base_out else None, stage2_lease=stage2_lease)
    ok = bool(s1["ok"] and s2["ok"] and s3["ok"] and s4["ok"])
    return {"stage": "run-all", "ok": ok, "status": s4["status"] if ok else "failed", "sku": eff_sku, "stages": {"probe-soc": s1, "calibrate-l0-and-fabric": s2, "validate-512-400k": s3, "verify-gates": s4}}
