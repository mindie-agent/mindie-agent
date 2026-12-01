# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fit isolated hardware probes against the canonical P01–P20 declarations."""

import json
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import linear_regression, median
from tempfile import TemporaryDirectory
from typing import Literal

from mindie_agent.contracts.calibration_custody import (
    CalibrationBundleCustody,
    assert_no_blackbox_luts,
    canonical_bundle_sha256,
    check_driver_quarantine,
    verify_calibration_bundle,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import FabricTier, PrimitiveId
from mindie_agent.sim.primitives import sealer
from mindie_agent.sim.primitives.schema import (
    PrimitiveTable,
    compute_envelope_sha256,
    parse_primitive_table,
)

_P01 = "P01_datacopy"
_P05 = "P05_l2_residency_reuse"
_P15 = "P15_rts_stars"
_P18 = "P18_hccl_collective_band"
_CAPTURE = re.compile(r"capture://[a-z0-9][a-z0-9_.-]*/[a-z0-9][a-z0-9_.-]*/[0-9a-f]{64}")
_LAUNCH_METRIC = {"eager_single": "host_submit_ns", "eager_burst": "host_submit_burst_ns",
                  "aclgraph_replay": "npugraph_issue_ns"}


@dataclass(frozen=True, slots=True)
class FitEnvironment:
    sku: str
    cann_version: str
    driver_version: str
    env_fingerprint_id: str
    calibration_clock_mhz: int


@dataclass(frozen=True, slots=True)
class PrimitiveSample:
    primitive: PrimitiveId
    metric: str
    value: float
    mode: str | None = None
    l2_cached: bool | None = None
    working_set_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class LaunchSample:
    mode: Literal["eager_single", "eager_burst", "aclgraph_replay"]
    elapsed_ns: float
    submissions: int = 1


@dataclass(frozen=True, slots=True)
class FabricSample:
    tier: FabricTier
    collective: str
    wire_bytes: int
    duration_us: float
    qualified: bool = True
    timing_mode: str = "device_event"


@dataclass(frozen=True, slots=True)
class FitCapture:
    environment: FitEnvironment
    uri: str
    primitives: tuple[PrimitiveSample, ...] = ()
    launch: tuple[LaunchSample, ...] = ()
    fabric: tuple[FabricSample, ...] = ()


@dataclass(frozen=True, slots=True)
class FabricFit:
    tier: FabricTier
    collective: str
    startup_ns: float
    beta_ns_per_byte: float
    sample_count: int


@dataclass(frozen=True, slots=True)
class PrimitiveFit:
    environment: FitEnvironment
    soc_arch: Literal["A2", "A3", "A5"]
    table: PrimitiveTable
    fit_capture_uris: tuple[str, ...]
    fabric: tuple[FabricFit, ...]


FIT_CAPTURE_SCHEMA = "mindie-sim.primitive-fit-capture/1"


def decode_fit_capture(doc: Mapping) -> FitCapture:
    """Decode an offline hardware probe envelope at the file boundary."""
    if doc.get("schema_version") != FIT_CAPTURE_SCHEMA:
        raise ValueError("primitive_fit_capture_schema_invalid")
    return FitCapture(
        FitEnvironment(**doc["environment"]), doc["capture_uri"],
        tuple(PrimitiveSample(**row) for row in doc.get("primitives", ())),
        tuple(LaunchSample(**row) for row in doc.get("launch", ())),
        tuple(FabricSample(**row) for row in doc.get("fabric", ())),
    )


def _diagnostic(cell: dict, metric: str, reason: str) -> None:
    cell["parameters"].setdefault("metric_diagnostics", {})[metric] = {
        "status": "conflict", "conflict_reason": reason,
    }


def _admit(cell: dict, metric: str, values: list[float], declaration: dict, uri: str,
           *, mode: str | None = None, boost: float = 1.0) -> dict | None:
    if not values or any(not isfinite(value) or value < 0 for value in values):
        raise ValueError(f"primitive_fit_invalid_samples:{metric}")
    kind = declaration["bound_kind"]
    bound = declaration["certified_upper_capacity"] * (boost if kind == "rate_upper" else 1)
    if kind == "rate_upper" and max(values) > bound:
        _diagnostic(cell, f"{mode}.{metric}" if mode else metric, f"sample_exceeds_hardware_ceiling:{max(values)}>{bound}")
        return None
    band, reason = sealer.summarize_samples_with_reason(values, certified_bound=bound, bound_kind=kind)
    if reason != "calibrated":
        _diagnostic(cell, f"{mode}.{metric}" if mode else metric, reason)
        return None
    cell.update(status="calibrated", evidence_id=uri)
    return band


def _samples(captures: tuple[FitCapture, ...], l2_bytes: int) -> dict:
    groups = defaultdict(list)
    for capture in captures:
        for sample in capture.primitives:
            if sample.primitive == _P01 and (sample.metric.startswith("hbm_") and sample.metric != "hbm_rw_alpha"
                    or sample.metric.endswith("_rw_bps")):
                if type(sample.l2_cached) is not bool:
                    raise ValueError("cold_hbm_requires_explicit_l2_cached")
                if sample.l2_cached or sample.working_set_bytes is None or sample.working_set_bytes < 2 * l2_bytes:
                    raise ValueError("cold_hbm_working_set_not_cold")
            groups[sample.primitive, sample.metric, sample.mode].append(sample.value)
        for launch in capture.launch:
            if launch.submissions <= 0 or (launch.mode == "eager_single" and launch.submissions != 1):
                raise ValueError("primitive_fit_launch_submissions_invalid")
            groups[_P15, _LAUNCH_METRIC[launch.mode], None].append(launch.elapsed_ns / launch.submissions)
    return groups


def _fit_sample(cells, pid, metric, mode, values, uri, boost):
    cell = cells[pid]
    if cell["status"] == "unsupported":
        raise ValueError(f"primitive_fit_unsupported:{pid}")
    if pid == _P18:
        raise ValueError("primitive_fit_requires_fabric_payload_sweep")
    if pid == _P05 and metric == "ws_sweep_bytes_per_s":
        if mode is None or not mode.isdecimal() or int(mode) <= 0:
            raise ValueError("primitive_fit_working_set_size_invalid")
        band = _admit(cell, metric, values, cell["metrics"]["l2_die_bytes_per_s"], uri, mode=mode, boost=boost)
        if band is not None:
            cell["parameters"]["ws_sweep_bytes_per_s"][mode] = band["p50"]
            if not any("p50" in value for value in cell["metrics"].values()):
                cell.update(status="unmeasured", evidence_id="")
        return
    if pid == _P01 and metric in {"random_scatter_rw_bps", "sequential_rw_bps"}:
        if mode is None or not mode.isdecimal() or int(mode) <= 0:
            raise ValueError("primitive_fit_gather_row_bytes_invalid")
        band = _admit(cell, metric, values, cell["metrics"]["hbm_read_bytes_per_s"], uri, mode=mode, boost=boost)
        if band is not None:
            points = cell["parameters"].setdefault("gather_v2_cold_surface", {})
            points.setdefault(mode, {"row_bytes": int(mode)})[metric] = band["p50"]
            if not any("p50" in value for value in cell["metrics"].values()):
                cell.update(status="unmeasured", evidence_id="")
        return
    target = cell["metrics"] if mode is None else cell["modes"][mode]
    declared = target.get(metric)
    if declared is None and pid == _P15 and metric in _LAUNCH_METRIC.values():
        declared = {"certified_upper_capacity": 0.0, "bound_kind": "latency_lower"}
    if declared is None:
        raise ValueError(f"primitive_fit_unknown_metric:{pid}:{mode}:{metric}")
    band = _admit(cell, metric, values, declared, uri, mode=mode, boost=boost)
    if band is not None:
        target[metric] = band
        if mode is not None:
            target.update(status="calibrated", evidence_id=uri)


def _fit_fabric(captures, cell, hardware, uri) -> tuple[FabricFit, ...]:
    groups = defaultdict(lambda: defaultdict(list))
    for capture in captures:
        for row in capture.fabric:
            if not row.qualified or row.timing_mode in {"", "host_fallback"}:
                raise ValueError("primitive_fit_fabric_unqualified")
            if row.wire_bytes <= 0 or not isfinite(row.duration_us) or row.duration_us <= 0:
                raise ValueError("primitive_fit_fabric_sample_invalid")
            groups[row.tier, row.collective][row.wire_bytes].append(row.duration_us * 1000)
    accepted = []
    for (tier, collective), points in sorted(groups.items()):
        link = next((link for link in hardware.links if link.fabric_tier == tier), None)
        label = f"{tier}.{collective}"
        if link is None or len(points) < 2:
            _diagnostic(cell, label, "undeclared_fabric_tier" if link is None else "requires_two_payload_sizes")
            continue
        sizes = sorted(points)
        beta, alpha = linear_regression(sizes, [median(points[size]) for size in sizes])
        peak = link.physical_peak_gbps or link.bw_gbps
        if beta <= 0 or alpha < 0 or 1 / beta > peak:
            _diagnostic(cell, label, f"fabric_fit_physics_conflict:startup_ns={alpha}:beta={beta}:peak_gbps={peak}")
            continue
        accepted.append(FabricFit(tier, collective, alpha, beta, sum(map(len, points.values()))))
    for tier in sorted({row.tier for row in accepted}):
        rows = [row for row in accepted if row.tier == tier]
        peak = next(link.physical_peak_gbps or link.bw_gbps for link in hardware.links if link.fabric_tier == tier)
        rates = sealer.summarize_samples([median(1e9 / row.beta_ns_per_byte for row in rows)], certified_bound=peak * 1e9)
        latency = sealer.summarize_samples([median(row.startup_ns for row in rows)], certified_bound=0, bound_kind="latency_lower")
        cell["modes"][tier] = dict(status="calibrated", evidence_id=uri, link_bytes_per_s=rates, startup_ns=latency)
        cell.update(status="calibrated", evidence_id=uri)
    return tuple(accepted)


def fit_primitives(captures: tuple[FitCapture, ...], *, campaign_id: str = "offline") -> PrimitiveFit:
    if not captures:
        raise ValueError("primitive_fit_requires_captures")
    env = captures[0].environment
    if any(capture.environment != env for capture in captures):
        raise ValueError("CALIBRATION_ENVIRONMENT_CHANGED")
    uris = tuple(sorted({capture.uri for capture in captures}))
    if len(uris) != len(captures) or any(_CAPTURE.fullmatch(uri) is None for uri in uris):
        raise ValueError("primitive_fit_capture_lineage_invalid")
    if not all((env.cann_version, env.driver_version, env.env_fingerprint_id)):
        raise ValueError("primitive_fit_environment_lineage_required")
    if type(env.calibration_clock_mhz) is not int or env.calibration_clock_mhz <= 0:
        raise ValueError("primitive_fit_clock_mhz_invalid")
    hardware = resolve_hardware_env(env.sku, mode="disabled")
    check_driver_quarantine(hardware.soc_arch, env.driver_version)
    if env.sku != hardware.canonical_sku:
        raise ValueError("primitive_fit_requires_canonical_sku")
    spec = sealer.load_sku_hardware_spec(env.sku)
    boost = min(1.05, max(1.0, env.calibration_clock_mhz / spec["nominal_clock_mhz"]))
    payload = sealer.build_primitive_table_payload(
        sku=env.sku, cann_version=env.cann_version, endpoint_alias="offline", campaign_id=campaign_id,
        raw_measurements={"observed_silicon": {"observed_aicore_freq_mhz": env.calibration_clock_mhz}},
    )
    cells = payload["primitives"]
    for (pid, metric, mode), values in _samples(captures, spec["l2_bytes"]).items():
        _fit_sample(cells, pid, metric, mode, values, uris[0], boost)
    fabric = _fit_fabric(captures, cells[_P18], hardware, uris[0])
    payload["provenance"].update(capture_uri=uris[0], calibrated=any(c["status"] == "calibrated" for c in cells.values()),
                                 driver_version=env.driver_version, env_fingerprint_id=env.env_fingerprint_id,
                                 fit_capture_uris=list(uris))
    payload["envelope_sha256"] = compute_envelope_sha256(payload)
    assert_no_blackbox_luts(payload)
    return PrimitiveFit(env, hardware.soc_arch, parse_primitive_table(payload), uris, fabric)


def _write_json(root: Path, relative: str, data: Mapping) -> dict[str, str]:
    contents = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    (root / relative).write_bytes(contents)
    return {"path": relative, "sha256": sha256(contents).hexdigest()}


def seal_calibration_bundle(fit: PrimitiveFit, output_dir: Path) -> CalibrationBundleCustody:
    """Publish a custody-verified bundle into a new output directory."""
    if output_dir.exists():
        raise FileExistsError(output_dir)
    env = fit.environment
    with TemporaryDirectory(dir=output_dir.parent) as work:
        root = Path(work) / "bundle"
        (root / "primitives").mkdir(parents=True)
        table = fit.table.to_envelope_dict()
        member = "primitives/table.json"
        artifacts = [_write_json(root, member, table)]
        manifest_path = root / "primitives/manifest.json"
        sealer.update_manifest(manifest_path, root / member, table)
        manifest = json.loads(manifest_path.read_bytes())
        lineage = {"driver_version": env.driver_version, "env_fingerprint_id": env.env_fingerprint_id,
                   "fit_capture_uris": fit.fit_capture_uris}
        manifest["tables"][env.sku].update(lineage)
        artifacts.append(_write_json(root, "primitives/manifest.json", manifest))
        refs = {"primitives_overlay_dir": "primitives"}
        if fit.fabric:
            tiers = defaultdict(lambda: {"operations": {}})
            for row in fit.fabric:
                tiers[row.tier]["operations"][row.collective] = {
                    "alpha_us": row.startup_ns / 1000, "beta_ns_per_byte": row.beta_ns_per_byte,
                    "qualified": True, "timing_mode": "device_event", "sample_count": row.sample_count,
                }
            refs["fabric_profile"] = "fabric_profile.json"
            artifacts.append(_write_json(root, "fabric_profile.json", {
                "schema_version": "mindie-calibrated-fabric-profile/3", **lineage,
                "status": "calibrated", "usable_for_link_override": True, "tiers": tiers,
            }))
        bundle = {
            "schema_version": "mindie-calibration-bundle/2", **lineage,
            "target_stack": {"sku": env.sku, "soc_arch": fit.soc_arch, "cann_version": env.cann_version, **lineage},
            "artifacts": artifacts, "sim_alignment": {"overlay_refs": refs},
        }
        bundle["bundle_sha256"] = canonical_bundle_sha256(bundle)
        assert_no_blackbox_luts(bundle)
        name = "calibration_bundle.v2.json"
        _write_json(root, name, bundle)
        verify_calibration_bundle(root / name)
        root.rename(output_dir)
    return verify_calibration_bundle(output_dir / name)
