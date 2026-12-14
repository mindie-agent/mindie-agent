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
from typing import Literal, TypeVar

from mindie_agent.contracts.calibration_custody import (
    CalibrationBundleCustody,
    assert_no_blackbox_luts,
    canonical_bundle_sha256,
    verify_calibration_bundle,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import FabricTier, PrimitiveId
from mindie_agent.sim.ir.bindings import ResolvedHardwareEnv
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.primitives import sealer
from mindie_agent.sim.primitives.loader import PrimitiveSkuLookupError, load_primitives
from mindie_agent.sim.primitives.schema import (
    PRIMITIVE_IDS,
    PrimitiveTable,
    compute_envelope_sha256,
    parse_primitive_table,
)
from mindie_agent.sim.schema.json_wire import (
    decode_json_object,
    is_wire_null,
    plain_json_object,
    wire_array,
    wire_mapping,
)

_P01: Literal["P01_datacopy"] = "P01_datacopy"
_P05: Literal["P05_l2_residency_reuse"] = "P05_l2_residency_reuse"
_P15: Literal["P15_rts_stars"] = "P15_rts_stars"
_P18: Literal["P18_hccl_collective_band"] = "P18_hccl_collective_band"
_CAPTURE = re.compile(r"capture://[a-z0-9][a-z0-9_.-]*/[a-z0-9][a-z0-9_.-]*/[0-9a-f]{64}")
LaunchMode = Literal["eager_single", "eager_burst", "aclgraph_replay"]
ByteBasis = Literal["physical_link", "collective_bus"]
_LAUNCH_METRIC: dict[LaunchMode, str] = {"eager_single": "host_submit_ns", "eager_burst": "host_submit_burst_ns",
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
    mode: Slot[str] = EMPTY_SLOT
    l2_cached: Slot[bool] = EMPTY_SLOT
    working_set_bytes: Slot[int] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class LaunchSample:
    mode: LaunchMode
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
    world_size: int = 2
    transport: str = ""
    dtype: str = ""
    algorithm: str = ""
    byte_basis: ByteBasis = "physical_link"
    physical_link_wire_bytes: Slot[int] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class FitCapture:
    environment: FitEnvironment
    uri: str
    primitives: tuple[PrimitiveSample, ...] = ()
    launch: tuple[LaunchSample, ...] = ()
    fabric: tuple[FabricSample, ...] = ()
    source_sha256: Slot[str] = EMPTY_SLOT  # Underlying measurement source declared by the capture.
    archive_sha256: Slot[str] = EMPTY_SLOT  # Fit envelope bytes verified by the workflow.


@dataclass(frozen=True, slots=True)
class FabricFit:
    tier: FabricTier
    collective: str
    startup_ns: float
    beta_ns_per_byte: float
    sample_count: int
    world_size: int
    transport: str
    dtype: str
    algorithm: str


@dataclass(frozen=True, slots=True)
class PrimitiveFit:
    environment: FitEnvironment
    soc_arch: str
    table: PrimitiveTable
    fit_capture_uris: tuple[str, ...]
    fabric: tuple[FabricFit, ...]
    fit_capture_hashes: tuple[str, ...] = ()
    fit_measurement_source_hashes: tuple[str, ...] = ()


FIT_CAPTURE_SCHEMA = "mindie-sim.primitive-fit-capture/1"


_Label = TypeVar("_Label", bound=str)
_PRIMITIVES: tuple[PrimitiveId, ...] = PRIMITIVE_IDS
_FABRIC_TIERS: tuple[FabricTier, ...] = (
    "d2d_intra_package", "d2d_intra_4p", "d2d_intra_8p", "d2d_intra_node",
    "d2d_superpod", "d2d_inter_node", "d2d_inter_pod", "host_h2d", "host_d2h",
)
_LAUNCH_MODES = tuple(_LAUNCH_METRIC)
_BYTE_BASES: tuple[ByteBasis, ...] = ("physical_link", "collective_bus")


def _label(value: JsonValue, allowed: tuple[_Label, ...], key: str) -> _Label:
    for label in allowed:
        if label == value:
            return label
    raise ValueError(f"primitive_fit_invalid_field:{key}:{value!r}")


def _text(value: JsonValue, key: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"primitive_fit_invalid_field:{key}:{value!r}")
    return value


def _integer(value: JsonValue, key: str) -> int:
    if type(value) is not int:
        raise ValueError(f"primitive_fit_invalid_field:{key}:{value!r}")
    return value


def _boolean(value: JsonValue, key: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"primitive_fit_invalid_field:{key}:{value!r}")
    return value


def _number(value: JsonValue, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"primitive_fit_invalid_field:{key}:{value!r}")
    return value


def _section(row: Mapping[str, JsonValue], name: str) -> JsonObject:
    return wire_mapping(row[name], f"primitive_fit_invalid_field:{name}")


def _optional_text(row: Mapping[str, JsonValue], key: str) -> Slot[str]:
    value = row.get(key, JsonNull.NULL)
    return EMPTY_SLOT if is_wire_null(value) else Slot.of(_text(value, key))


def _optional_int(row: Mapping[str, JsonValue], key: str) -> Slot[int]:
    value = row.get(key, JsonNull.NULL)
    return EMPTY_SLOT if is_wire_null(value) else Slot.of(_integer(value, key))


def _primitive_sample(row: JsonObject) -> PrimitiveSample:
    cached = row.get("l2_cached", JsonNull.NULL)
    return PrimitiveSample(
        _label(row["primitive"], _PRIMITIVES, "primitive"),
        _text(row["metric"], "metric"),
        _number(row["value"], "value"),
        _optional_text(row, "mode"),
        EMPTY_SLOT if is_wire_null(cached) else Slot.of(_boolean(cached, "l2_cached")),
        _optional_int(row, "working_set_bytes"),
    )


def _launch_sample(row: JsonObject) -> LaunchSample:
    return LaunchSample(
        _label(row["mode"], _LAUNCH_MODES, "mode"),
        _number(row["elapsed_ns"], "elapsed_ns"),
        _integer(row.get("submissions", 1), "submissions"),
    )


def _fabric_sample(row: JsonObject) -> FabricSample:
    return FabricSample(
        _label(row["tier"], _FABRIC_TIERS, "tier"),
        _text(row["collective"], "collective"),
        _integer(row["wire_bytes"], "wire_bytes"),
        _number(row["duration_us"], "duration_us"),
        _boolean(row.get("qualified", False), "qualified"),
        _text(row.get("timing_mode", "device_event"), "timing_mode"),
        _integer(row.get("world_size", 2), "world_size"),
        _text(row.get("transport", ""), "transport"),
        _text(row.get("dtype", ""), "dtype"),
        _text(row.get("algorithm", ""), "algorithm"),
        _label(row.get("byte_basis", "physical_link"), _BYTE_BASES, "byte_basis"),
        _optional_int(row, "physical_link_wire_bytes"),
    )


def _rows(doc: Mapping[str, JsonValue], name: str) -> tuple[JsonObject, ...]:
    reason = f"primitive_fit_invalid_field:{name}"
    return tuple(wire_mapping(row, reason) for row in wire_array(doc.get(name, []), reason))


def decode_fit_capture(doc: Mapping[str, JsonValue]) -> FitCapture:
    """Decode an offline hardware probe envelope at the file boundary."""
    if doc.get("schema_version") != FIT_CAPTURE_SCHEMA:
        raise ValueError("primitive_fit_capture_schema_invalid")
    environment = _section(doc, "environment")
    return FitCapture(
        FitEnvironment(
            _text(environment["sku"], "sku"),
            _text(environment["cann_version"], "cann_version"),
            _text(environment["driver_version"], "driver_version"),
            _text(environment["env_fingerprint_id"], "env_fingerprint_id"),
            _integer(environment["calibration_clock_mhz"], "calibration_clock_mhz"),
        ),
        _text(doc.get("capture_uri", ""), "capture_uri"),
        tuple(_primitive_sample(row) for row in _rows(doc, "primitives")),
        tuple(_launch_sample(row) for row in _rows(doc, "launch")),
        tuple(_fabric_sample(row) for row in _rows(doc, "fabric")),
        _optional_text(doc, "source_sha256"),
        _optional_text(doc, "archive_sha256"),
    )


def _diagnostic(cell: JsonObject, metric: str, reason: str) -> None:
    parameters = _section(cell, "parameters")
    diagnostics = wire_mapping(parameters.setdefault("metric_diagnostics", {}), "primitive_fit_diagnostics_invalid")
    diagnostics[metric] = {
        "status": "conflict", "conflict_reason": reason,
    }


def _admit(cell: JsonObject, metric: str, values: list[float], declaration: JsonObject, uri: str,
           *, mode: Slot[str] = EMPTY_SLOT, boost: float = 1.0) -> Slot[JsonObject]:
    if not values or any(not isfinite(value) or value < 0 for value in values):
        raise ValueError(f"primitive_fit_invalid_samples:{metric}")
    kind = _text(declaration["bound_kind"], "bound_kind")
    bound = _number(declaration["certified_upper_capacity"], "certified_upper_capacity") * (boost if kind == "rate_upper" else 1)
    if kind == "rate_upper" and max(values) > bound:
        _diagnostic(cell, f"{mode.value}.{metric}" if mode.present and mode.value else metric, f"sample_exceeds_hardware_ceiling:{max(values)}>{bound}")
        return EMPTY_SLOT
    band, reason = sealer.summarize_samples_with_reason(values, certified_bound=bound, bound_kind=kind)
    if reason != "calibrated":
        _diagnostic(cell, f"{mode.value}.{metric}" if mode.present and mode.value else metric, reason)
        return EMPTY_SLOT
    cell.update(status="calibrated", evidence_id=uri)
    return Slot.of(band)


def _samples(captures: tuple[FitCapture, ...], l2_bytes: int) -> dict[tuple[PrimitiveId, str, Slot[str]], list[float]]:
    groups: defaultdict[tuple[PrimitiveId, str, Slot[str]], list[float]] = defaultdict(list)
    for capture in captures:
        for sample in capture.primitives:
            if sample.primitive == _P01 and (sample.metric.startswith("hbm_") and sample.metric != "hbm_rw_alpha"
                    or sample.metric.endswith("_rw_bps")):
                if not sample.l2_cached.present:
                    raise ValueError("cold_hbm_requires_explicit_l2_cached")
                if sample.l2_cached.value or not sample.working_set_bytes.present or sample.working_set_bytes.value < 2 * l2_bytes:
                    raise ValueError("cold_hbm_working_set_not_cold")
            groups[sample.primitive, sample.metric, sample.mode].append(sample.value)
        for launch in capture.launch:
            if launch.submissions <= 0 or (launch.mode == "eager_single" and launch.submissions != 1):
                raise ValueError("primitive_fit_launch_submissions_invalid")
            groups[_P15, _LAUNCH_METRIC[launch.mode], EMPTY_SLOT].append(launch.elapsed_ns / launch.submissions)
    return groups


def _fit_sample(
    cells: dict[str, JsonObject], pid: PrimitiveId, metric: str, mode: Slot[str],
    values: list[float], uri: str, boost: float,
) -> None:
    cell = cells[pid]
    if cell["status"] == "unsupported":
        raise ValueError(f"primitive_fit_unsupported:{pid}")
    if pid == _P18:
        raise ValueError("primitive_fit_requires_fabric_payload_sweep")
    metrics = _section(cell, "metrics")
    parameters = _section(cell, "parameters")
    if pid == _P05 and metric == "ws_sweep_bytes_per_s":
        if not mode.present or not mode.value.isdecimal() or int(mode.value) <= 0:
            raise ValueError("primitive_fit_working_set_size_invalid")
        band = _admit(cell, metric, values, _section(metrics, "l2_die_bytes_per_s"), uri, mode=mode, boost=boost)
        if band.present:
            _section(parameters, "ws_sweep_bytes_per_s")[mode.value] = band.value["p50"]
            if not any(isinstance(value, dict) and "p50" in value for value in metrics.values()):
                cell.update(status="unmeasured", evidence_id="")
        return
    if pid == _P01 and metric in {"random_scatter_rw_bps", "sequential_rw_bps"}:
        if not mode.present or not mode.value.isdecimal() or int(mode.value) <= 0:
            raise ValueError("primitive_fit_gather_row_bytes_invalid")
        band = _admit(cell, metric, values, _section(metrics, "hbm_read_bytes_per_s"), uri, mode=mode, boost=boost)
        if band.present:
            points = wire_mapping(parameters.setdefault("gather_v2_cold_surface", {}), "primitive_fit_gather_surface_invalid")
            point = wire_mapping(points.setdefault(mode.value, {"row_bytes": int(mode.value)}), "primitive_fit_gather_point_invalid")
            point[metric] = band.value["p50"]
            if not any(isinstance(value, dict) and "p50" in value for value in metrics.values()):
                cell.update(status="unmeasured", evidence_id="")
        return
    target = _section(_section(cell, "modes"), mode.value) if mode.present else metrics
    declared = target.get(metric, JsonNull.NULL)
    if is_wire_null(declared) and pid == _P15 and metric in _LAUNCH_METRIC.values():
        declared = {"certified_upper_capacity": 0.0, "bound_kind": "latency_lower"}
    if not isinstance(declared, dict):
        raise ValueError(f"primitive_fit_unknown_metric:{pid}:{(mode.value if mode.present else None)}:{metric}")
    band = _admit(cell, metric, values, declared, uri, mode=mode, boost=boost)
    if band.present:
        target[metric] = band.value
        if mode.present:
            target.update(status="calibrated", evidence_id=uri)


def _fit_fabric(
    captures: tuple[FitCapture, ...], cell: JsonObject, hardware: ResolvedHardwareEnv, uri: str,
) -> tuple[FabricFit, ...]:
    groups: defaultdict[tuple[FabricTier, str, int, str, str, str], defaultdict[int, list[float]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    for capture in captures:
        for row in capture.fabric:
            if row.qualified is not True or row.timing_mode not in {"device_event", "device_completion"}:
                raise ValueError("primitive_fit_fabric_unqualified")
            if row.byte_basis == "collective_bus":
                if not row.physical_link_wire_bytes.present:
                    _diagnostic(cell, f"{row.tier}.{row.collective}", "collective_bus_bytes_without_physical_link_mapping")
                    continue
                wire_bytes = row.physical_link_wire_bytes.value
            else:
                wire_bytes = row.wire_bytes
            if (
                type(wire_bytes) is not int or wire_bytes <= 0 or type(row.world_size) is not int
                or row.world_size < 2 or not isfinite(row.duration_us) or row.duration_us <= 0
            ):
                raise ValueError("primitive_fit_fabric_sample_invalid")
            cohort = (row.tier, row.collective, row.world_size, row.transport, row.dtype, row.algorithm)
            groups[cohort][wire_bytes].append(row.duration_us * 1000)
    accepted: list[FabricFit] = []
    for (tier, collective, world, transport, dtype, algorithm), points in sorted(groups.items()):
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
        accepted.append(FabricFit(
            tier, collective, alpha, beta, sum(map(len, points.values())), world, transport, dtype, algorithm,
        ))
    modes = _section(cell, "modes")
    for tier in sorted({row.tier for row in accepted}):
        rows = [row for row in accepted if row.tier == tier and row.world_size == 2]
        if not rows:
            _diagnostic(cell, tier, "no_two_rank_physical_link_cohort")
            continue
        peak = next(link.physical_peak_gbps or link.bw_gbps for link in hardware.links if link.fabric_tier == tier)
        rates = sealer.summarize_samples([median(1e9 / row.beta_ns_per_byte for row in rows)], certified_bound=peak * 1e9)
        latency = sealer.summarize_samples([median(row.startup_ns for row in rows)], certified_bound=0, bound_kind="latency_lower")
        modes[tier] = {"status": "calibrated", "evidence_id": uri, "link_bytes_per_s": rates, "startup_ns": latency}
        cell.update(status="calibrated", evidence_id=uri)
    return tuple(row for row in accepted if row.world_size == 2)


def _merge_packaged_prior(cells: Mapping[str, JsonObject], baseline: PrimitiveTable) -> list[str]:
    prior_bands: list[str] = []
    baseline_cells = _section(baseline.to_envelope_dict(), "primitives")
    for key, current in cells.items():
        original = _section(baseline_cells, key)
        parameters = _section(current, "parameters")
        diagnostics = wire_mapping(parameters.get("metric_diagnostics", {}), "primitive_fit_diagnostics_invalid")
        prior_parameters = {
            name: value for name, value in _section(original, "parameters").items() if name != "metric_diagnostics"
        }
        if key == _P01 and any(label.endswith((".random_scatter_rw_bps", ".sequential_rw_bps")) for label in diagnostics):
            prior_parameters.pop("gather_v2_cold_surface", None)
        current["parameters"] = {**prior_parameters, **parameters}

        used_prior = False
        current_metrics = _section(current, "metrics")
        for metric, prior_band in _section(original, "metrics").items():
            current_band = current_metrics.get(metric, {})
            if (metric not in diagnostics and isinstance(prior_band, dict) and "p50" in prior_band
                    and isinstance(current_band, dict) and "p50" not in current_band):
                current_metrics[metric] = prior_band
                prior_bands.append(f"{key}.{metric}")
                used_prior = True

        current_modes = _section(current, "modes")
        conflicted_modes = {label.partition(".")[0] for label in diagnostics}
        prior_cell = baseline.cell(key)
        for mode, prior_mode in _section(original, "modes").items():
            current_mode = current_modes.get(mode, {})
            if prior_cell.execution_metrics and isinstance(prior_mode, dict):
                # Execution bands inherit the source cell's status and evidence.
                # A donor launch sample must not relabel a packaged point observation.
                bands = _section(prior_mode, "metrics")
                status = prior_cell.mode_status(Slot.of(mode))
                if (not bands or status == "unsupported" or mode in conflicted_modes or current_mode
                        or diagnostics.keys() & bands.keys()):
                    continue
                if status != "calibrated" and not all(
                    isinstance(band, dict) and "observation_id" in band for band in bands.values()
                ):
                    continue
                # Resolve the source cell's inherited attributes before transplanting the mode.
                current_modes[mode] = {"evidence_id": prior_cell.evidence_id, **prior_mode, "status": status}
                prior_bands.extend(f"{key}.{mode}.{metric}" for metric in bands)
                used_prior = True
                continue
            if (
                mode not in conflicted_modes and isinstance(prior_mode, dict)
                and not diagnostics.keys() & prior_mode.keys() and prior_mode.get("status") == "calibrated"
                and isinstance(current_mode, dict) and current_mode.get("status") != "calibrated"
            ):
                current_modes[mode] = prior_mode
                prior_bands.append(f"{key}.{mode}")
                used_prior = True
        if current["status"] == "unmeasured" and not diagnostics and used_prior and original["status"] == "calibrated":
            current.update(status=original["status"], evidence_id=original["evidence_id"])
    return prior_bands


def fit_primitives(captures: tuple[FitCapture, ...], *, campaign_id: str = "offline") -> PrimitiveFit:
    if not captures:
        raise ValueError("primitive_fit_requires_captures")
    env = captures[0].environment
    if any(capture.environment != env for capture in captures):
        raise ValueError("CALIBRATION_ENVIRONMENT_CHANGED")
    captured_uris = {capture.uri for capture in captures}
    if len(captured_uris) != len(captures) or any(
        not isinstance(uri, str) or _CAPTURE.fullmatch(uri) is None for uri in captured_uris
    ):
        raise ValueError("primitive_fit_capture_lineage_invalid")
    uris = tuple(sorted(captured_uris))
    if not all((env.cann_version, env.driver_version, env.env_fingerprint_id)):
        raise ValueError("primitive_fit_environment_lineage_required")
    if type(env.calibration_clock_mhz) is not int or env.calibration_clock_mhz <= 0:
        raise ValueError("primitive_fit_clock_mhz_invalid")
    hardware = resolve_hardware_env(env.sku, mode="disabled")
    if env.sku != hardware.canonical_sku:
        raise ValueError("primitive_fit_requires_canonical_sku")
    spec = sealer.load_sku_hardware_spec(env.sku)
    boost = min(1.05, max(1.0, env.calibration_clock_mhz / spec["nominal_clock_mhz"]))
    payload: JsonObject = sealer.build_primitive_table_payload(
        sku=env.sku, cann_version=env.cann_version, endpoint_alias="offline", campaign_id=campaign_id,
        raw_measurements={"observed_silicon": {"observed_aicore_freq_mhz": env.calibration_clock_mhz}},
    )
    raw_cells = _section(payload, "primitives")
    cells = {key: _section(raw_cells, key) for key in raw_cells}
    for (pid, metric, mode), values in _samples(captures, spec["l2_bytes"]).items():
        _fit_sample(cells, pid, metric, mode, values, uris[0], boost)
    fabric = _fit_fabric(captures, cells[_P18], hardware, uris[0])
    calibrated = any(cell["status"] == "calibrated" for cell in cells.values())
    if not calibrated:
        raise ValueError("CALIBRATION_NO_MEASURED_PRIMITIVES")
    # Keep uncovered primitive costs on the packaged prior and record which cells
    # the donor actually measured before adding any prior bands.
    provenance = _section(payload, "provenance")
    provenance.update(
        fitted_cells=[key for key in sorted(cells) if cells[key]["status"] == "calibrated"],
        fitted_metrics=[item for item in sorted([
            f"{pid}.{metric}" for pid, cell in cells.items()
            for metric, band in _section(cell, "metrics").items() if isinstance(band, dict) and "p50" in band
        ] + [
            f"{pid}.{mode}.{metric}" for pid, cell in cells.items() for mode, bands in _section(cell, "modes").items()
            if isinstance(bands, dict) for metric, band in bands.items() if isinstance(band, dict) and "p50" in band
        ])],
        packaged_prior_bands=[],
    )
    try:
        baseline = load_primitives(env.sku)
    except PrimitiveSkuLookupError as exc:
        provenance["packaged_prior_unavailable_reason"] = str(exc)
    else:
        provenance.update(packaged_prior_bands=[band for band in _merge_packaged_prior(cells, baseline)],
                          packaged_prior_envelope_sha256=baseline.envelope_sha256)
    capture_hashes = tuple(sorted(
        capture.archive_sha256.value_or("") or capture.source_sha256.value_or("") or capture.uri.rsplit("/", 1)[1] for capture in captures
    ))
    source_hashes = {uri.rsplit("/", 1)[1] for uri in uris}
    source_hashes.update(capture.source_sha256.value for capture in captures if capture.source_sha256.present)
    if any(re.fullmatch(r"[0-9a-f]{64}", digest) is None for digest in (*capture_hashes, *source_hashes)):
        raise ValueError("primitive_fit_capture_source_sha256_invalid")
    provenance.update(capture_uri=uris[0], calibrated=calibrated,
                      driver_version=env.driver_version, env_fingerprint_id=env.env_fingerprint_id,
                      fit_capture_uris=list(uris))
    payload["envelope_sha256"] = compute_envelope_sha256(payload)
    assert_no_blackbox_luts(payload)
    return PrimitiveFit(env, hardware.soc_arch, parse_primitive_table(payload), uris, fabric,
                        capture_hashes, tuple(sorted(source_hashes)))


def _write_json(root: Path, relative: str, data: JsonObject) -> JsonObject:
    contents = (json.dumps(plain_json_object(data), sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    (root / relative).write_bytes(contents)
    return {"path": relative, "sha256": sha256(contents).hexdigest()}


def seal_calibration_bundle(fit: PrimitiveFit, output_dir: Path) -> CalibrationBundleCustody:
    """Publish a verified fit."""
    if output_dir.exists():
        raise FileExistsError(output_dir)
    env = fit.environment
    with TemporaryDirectory(dir=output_dir.parent) as work:
        root = Path(work) / "bundle"
        (root / "primitives").mkdir(parents=True)
        table: JsonObject = fit.table.to_envelope_dict()
        member = "primitives/table.json"
        artifacts: list[JsonValue] = [_write_json(root, member, table)]
        manifest_path = root / "primitives/manifest.json"
        sealer.update_manifest(manifest_path, root / member, table)
        manifest = decode_json_object(manifest_path.read_bytes().decode("utf-8"))
        lineage: JsonObject = {"driver_version": env.driver_version, "env_fingerprint_id": env.env_fingerprint_id,
                               "fit_capture_uris": list(fit.fit_capture_uris)}
        _section(_section(manifest, "tables"), env.sku).update(lineage)
        artifacts.append(_write_json(root, "primitives/manifest.json", manifest))
        refs: JsonObject = {"primitives_overlay_dir": "primitives"}
        if fit.fabric:
            tiers: JsonObject = {}
            def priority(row: FabricFit) -> int:
                return -row.sample_count

            for row in sorted(fit.fabric, key=priority):
                tier = wire_mapping(tiers.setdefault(row.tier, {"operations": {}}), "primitive_fit_tier_invalid")
                operation = wire_mapping(_section(tier, "operations").setdefault(row.collective, {
                    "alpha_us": row.startup_ns / 1000, "beta_ns_per_byte": row.beta_ns_per_byte,
                    "qualified": True, "timing_mode": "device_event", "sample_count": row.sample_count,
                    "cohorts": [],
                }), "primitive_fit_operation_invalid")
                cohorts = operation["cohorts"]
                if not isinstance(cohorts, list):
                    raise ValueError("primitive_fit_cohorts_invalid")
                cohorts.append({
                    "world_size": row.world_size, "transport": row.transport, "dtype": row.dtype,
                    "algorithm": row.algorithm, "sample_count": row.sample_count,
                    "startup_ns": row.startup_ns, "slope_ns_per_byte": row.beta_ns_per_byte,
                })
            refs["fabric_profile"] = "fabric_profile.json"
            artifacts.append(_write_json(root, "fabric_profile.json", {
                "schema_version": "mindie-calibrated-fabric-profile/3", **lineage,
                "status": "calibrated", "usable_for_link_override": True, "tiers": tiers,
            }))
        bundle: JsonObject = {
            "schema_version": "mindie-calibration-bundle/2", **lineage,
            "privacy_verified": True, "fit_capture_hashes": list(fit.fit_capture_hashes),
            "fit_measurement_source_hashes": list(fit.fit_measurement_source_hashes),
            "holdout_capture_hashes": [],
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
