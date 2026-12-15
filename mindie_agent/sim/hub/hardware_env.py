# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve physical Ascend hardware and admit calibrated overlays once."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from math import isfinite
from pathlib import Path
from statistics import median
from types import MappingProxyType
from typing import Literal, get_args

from mindie_agent.contracts.calibration_custody import (
    CalibrationBundleCustody,
    CalibrationReceipt,
    assert_no_blackbox_luts,
    verify_calibration_bundle,
)
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.sim.backends.abi_registry import registered_soc_archs
from mindie_agent.sim.backends.ascend import (
    DERIVED_ASCEND_SKUS,
    ascend_ranks_per_node,
    resolve_ascend_sku,
)
from mindie_agent.sim.backends.ascend import (
    profile_spec as ascend_profile_spec,
)
from mindie_agent.sim.backends.ascend_channels import canonical_fabric_tier, is_ub_direct_protocol
from mindie_agent.sim.custom_hardware import parse_hardware
from mindie_agent.sim.hardware_derivation import (
    derive_hardware_sku,
    derived_l2_read_ratio,
    physical_hbm_peak_bytes_per_s,
)
from mindie_agent.sim.ir import (
    AllocatorConfSemantics,
    CommFabricTopology,
    DieMicroarchSpec,
    FabricTier,
    FabricTierSpec,
    HcclOpExpansionMode,
    LinkCalibrationOverlay,
    LinkSemantics,
    ObservedClockSpec,
    PrimitiveTableBinding,
    ResolvedHardwareEnv,
    RuntimeEnvSemantics,
)
from mindie_agent.sim.ir.bindings import (
    BandStat,
    ComputePeakAliasEntry,
    DTypePeakEntry,
    HcclAlgoOverride,
    InvocationFloorEntry,
    PhysicalRateOverlay,
    PipeRateContract,
    PipeRateEntry,
    PipeRateScopeEntry,
    PrimitiveBandEntry,
    RateUnitScope,
    ResourceKey,
    ServiceModeRateEntry,
    ServiceModeRoleEntry,
    TileLangCalibrationBinding,
    parse_dtype_code,
    parse_soc_arch,
)
from mindie_agent.sim.ir.leaf_program import ComputePrecision
from mindie_agent.sim.ir.op_contracts import CaptureMode
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonObject,
    JsonValue,
    Metric,
    ScalarMetric,
    Slot,
    scalar_present,
)
from mindie_agent.sim.primitives.loader import (
    ANALYTICAL_TRANSFER_SOURCES,
    DispatchCost,
    PrimitiveMode,
    VerifiedCalibrationBundle,
    bind_loaded_primitive_table,
    bind_primitive_table,
    load_primitives,
    resolve_sim_rate_overlay,
)
from mindie_agent.sim.primitives.schema import MAX_CALIBRATED_CV_PCT, PrimitiveTable
from mindie_agent.sim.primitives.tilelang import TILELANG_DEFAULT_ARCH_PRESET, _project_tilelang
from mindie_agent.sim.schema.common import ModelingError, _positive_float
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.device_input import (
    AIC_RATE_KEYS,
    AIV_RATE_KEYS,
    DEFAULT_HBM_BURST_GRANULE_BYTES,
    DEFAULT_L2_SECTOR_BYTES,
)
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.hardware_links import GBPS_TO_BYTES_PER_MS, Link
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    is_wire_null,
    literal_names,
    wire_integer,
    wire_mapping,
    wire_number,
)
from mindie_agent.sim.schema.runtime_contracts import Software

_FLOPS_PER_TFLOP = 1e12
_BYTES_PER_GB = 1e9
_US_PER_MS = 1000.0
_PRECISIONS: frozenset[str] = frozenset(literal_names(ComputePrecision))
_OBSERVATION_SCHEMAS = frozenset({"mindie-bench-observation/1", "mindie-bench-observation/2"})
_TIER_SCOPES: Mapping[FabricTier, Literal["package", "node", "cross_node", "host"]] = MappingProxyType({
    "d2d_intra_package": "package", "d2d_intra_4p": "node", "d2d_intra_8p": "node",
    "d2d_intra_node": "node", "d2d_superpod": "cross_node", "d2d_inter_node": "cross_node",
    "d2d_inter_pod": "cross_node", "host_h2d": "host", "host_d2h": "host",
})
_CLOCK_BOUND_PIPES = frozenset({"cube", "vector", "simt", "mte1", "mte2_aic", "mte2_aiv", "mte3", "fixpipe"})
_AIC_PIPES = AIC_RATE_KEYS | {"cube"}
_AIV_PIPES = AIV_RATE_KEYS | {"simt", "simt_ops"}
_MHZ_TO_HZ = 1e6


def _positive_duration(value: JsonValue, *, scale: float = 1.0) -> ScalarMetric:
    if not isinstance(value, (float, int)) or isinstance(value, bool):
        return Metric.unobserved()
    if isinstance(value, int) and value.bit_length() > 1024:
        return Metric.unobserved()
    converted = value * scale
    return scalar_present(converted) if isfinite(converted) and converted > 0 else Metric.unobserved()


def normalize_l0_duration_us(
    row: Mapping[str, JsonValue], *, boundary: str = "device_kernel", timing_mode: Slot[str] = EMPTY_SLOT,
) -> ScalarMetric:
    """Read a qualified device observation at the requested timing boundary in µs."""
    schema = row.get("schema")
    if not isinstance(schema, str) or schema not in _OBSERVATION_SCHEMAS:
        return Metric.unobserved()
    mode = row.get("timing_mode")
    if (row.get("qualified") is not True or ("validated" in row and row["validated"] is not True)
            or row.get("record_type", "observation") != "observation"
            or row.get("status", "ok") != "ok" or row.get("boundary") != boundary
            or not isinstance(mode, str) or not mode or mode == "host_fallback"
            or (timing_mode.present and mode != timing_mode.value)):
        return Metric.unobserved()
    duration_us = row.get("duration_us", JsonNull.NULL)
    if not is_wire_null(duration_us):
        return _positive_duration(duration_us)
    return _positive_duration(row.get("duration_ms", JsonNull.NULL), scale=_US_PER_MS)


_EMPTY_PROFILE = FrozenJsonMapping()


def _registered_profile(sku: str) -> FrozenJsonMapping:
    return ascend_profile_spec(sku).value_or(_EMPTY_PROFILE)


def _profile_record(record: FrozenJsonMapping, key: str) -> FrozenJsonMapping:
    value = record.get(key, JsonNull.NULL)
    if isinstance(value, FrozenJsonMapping):
        return value
    if value is JsonNull.NULL:
        return _EMPTY_PROFILE
    raise ModelingError(f"hardware_profile_record_expected:{key}")


def _profile_text(record: FrozenJsonMapping, key: str) -> str:
    value = record.get(key, JsonNull.NULL)
    if isinstance(value, str):
        return value
    if value is JsonNull.NULL:
        return ""
    raise ModelingError(f"hardware_profile_text_expected:{key}")


def _profile_integer(record: FrozenJsonMapping, key: str) -> int:
    value = record.get(key, JsonNull.NULL)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if value is JsonNull.NULL:
        return 0
    raise ModelingError(f"hardware_profile_integer_expected:{key}")


def _profile_number(record: FrozenJsonMapping, key: str, default: float = 0.0) -> float:
    value = record.get(key, JsonNull.NULL)
    if isinstance(value, (int, float)):
        return value
    if value is JsonNull.NULL:
        return default
    raise ModelingError(f"hardware_profile_number_expected:{key}")


def _base_sku(sku: str) -> str:
    derived = DERIVED_ASCEND_SKUS.get(sku)
    return derived["base"] if derived is not None else sku


def _ascend_hardware(sku_or_alias: str, topology_preset: str) -> Hardware:
    sku, alias_preset = resolve_ascend_sku(sku_or_alias)
    preset = Slot.of(topology_preset) if topology_preset else alias_preset
    derivation = DERIVED_ASCEND_SKUS.get(sku)
    base = derivation["base"] if derivation is not None else sku
    declaration: JsonObject = {
        "backend": "ascend", "sku": base,
        "num_devices": ascend_ranks_per_node(base, preset),
        "topology_preset": preset.value_or(""),
    }
    hardware = parse_hardware(declaration)
    if derivation is not None:
        return derive_hardware_sku(
            hardware, sku=sku, aic_count=derivation["aic_count"], memory_bytes=derivation["memory_bytes"],
        )
    return hardware


def primitive_calibration_target(machine: Hardware) -> tuple[str, Slot[tuple[int, int]]]:
    """Resolve the compatible parent and its calibration core counts for a derived SKU."""
    assumptions = dict(machine.assumptions)
    parent = assumptions.get("derivation.base")
    analytical = machine.arch_family == "A5" and machine.sku in ANALYTICAL_TRANSFER_SOURCES
    if analytical:
        parent = ANALYTICAL_TRANSFER_SOURCES[machine.sku]
    elif assumptions.get("derivation.sku") != machine.sku:
        return machine.sku, Slot()
    if not parent:
        return machine.sku, Slot()
    parent = _base_sku(parent)
    profile = _registered_profile(parent)
    if not profile:
        raise ModelingError(f"hardware_derivation_base_unregistered:{parent}")
    device = _profile_record(profile, "device")
    preset = _profile_text(_profile_record(device, "compute_arch"), "preset")
    if _profile_text(profile, "architecture") != machine.arch_family or any(
        die.arch_family != machine.arch_family or die.compute_arch.preset != preset
        for die in machine.dies
    ):
        raise ModelingError(f"hardware_derivation_base_arch_mismatch:{parent}:{machine.arch_family}")
    calibration = machine.source.get("calibration")
    parent_calibration = _profile_record(_profile_record(profile, "source"), "calibration")
    # A2/A3 derivations may inherit nominal profile provenance alongside bundled measurements.
    if not analytical and isinstance(calibration, dict) and calibration.get("calibrated") is False and (
        calibration.get("source_sku") != parent or parent_calibration.get("calibrated") is True
    ):
        return machine.sku, Slot()
    if any(
        dict(die.buffers) != _profile_record(device, "buffers")
        or die.simt_ub_carveout_bytes != _profile_integer(device, "simt_ub_carveout_bytes")
        for die in machine.dies
    ):
        return machine.sku, Slot()
    return parent, Slot.of((_profile_integer(device, "compute_units"), _profile_integer(_profile_record(device, "resource_units"), "vector")))


def _base_fabric(hardware: Hardware) -> CommFabricTopology:
    width = hardware.physical_ranks_per_node
    options = dict(hardware.topology_options)
    channels = {canonical_fabric_tier(name): dict(entries) for name, entries in hardware.transfer_channels
                if name not in {"rh2d", "rd2h"}}
    declared_pod = channels.get("d2d_superpod", {})
    superpod = options.get("superpod_size", declared_pod.get("domain_max_ranks"))
    if superpod is not None and not isinstance(superpod, int):
        raise ModelingError("fabric_superpod_size_invalid")
    domains = {"d2d_intra_package": hardware.dies_per_package, "d2d_intra_4p": 4,
               "d2d_intra_8p": 8, "d2d_superpod": superpod or width}
    links: defaultdict[str, list[Link]] = defaultdict(list)
    for declared_link in hardware.links:
        if declared_link.channel not in {"rh2d", "rd2h"}:
            links[canonical_fabric_tier(declared_link.channel)].append(declared_link)
    if superpod and (inter_node := channels.get("d2d_inter_node")) and inter_node.get("transport_mode") in {
        "optical_hccs", "ub_optical",
    }:
        channels["d2d_superpod"] = channels.pop("d2d_inter_node")
        links["d2d_superpod"].extend(links.pop("d2d_inter_node", ()))
    if options.get("inter_pod_bw_gbps") is not None:
        channels.setdefault("d2d_inter_pod", {
            "uni_peak_bw_gbps": options["inter_pod_bw_gbps"],
            "alpha_us": options.get("inter_pod_latency_us", channels.get("d2d_inter_node", {}).get("latency_us", JsonNull.NULL)),
            "protocol": "RoCE",
        })
    elif declared_pod and "d2d_inter_node" in channels:
        channels.setdefault("d2d_inter_pod", channels["d2d_inter_node"])
    registered = _registered_profile(_base_sku(hardware.sku))
    tiers: list[FabricTierSpec] = []
    for name, scope in _TIER_SCOPES.items():
        channel = channels.get(name, {})
        candidates = links[name]
        link = candidates[0] if candidates else None
        host_direction = name.removeprefix("host_")
        if scope == "host" and "effective_uni_bw_gbps" in channel and is_wire_null(channel["effective_uni_bw_gbps"]):
            continue
        solo = hardware.host_solo_bw_gbps(host_direction) if scope == "host" else Slot()
        if link is None and solo.present:
            service = solo.value
            raw_peak = channel.get("uni_peak_bw_gbps", JsonNull.NULL)
            peak = service if is_wire_null(raw_peak) else _positive_float(raw_peak, f"fabric_peak_invalid:{name}")
            latency = _positive_float(
                channel.get("latency_us", channel.get("alpha_us", JsonNull.NULL)), f"transfer_channel_latency_required:{name}",
                allow_zero=True,
            )
        elif link is None:
            declared_peak = channel.get("uni_peak_bw_gbps") or channel.get("effective_uni_bw_gbps")
            if declared_peak is None or is_wire_null(declared_peak):
                continue
            service = _positive_float(
                channel.get("effective_uni_bw_gbps") or declared_peak, f"fabric_service_invalid:{name}",
            )
            peak = _positive_float(declared_peak, f"fabric_peak_invalid:{name}")
            latency = _positive_float(
                channel.get("latency_us", channel.get("alpha_us", JsonNull.NULL)), f"transfer_channel_latency_required:{name}",
                allow_zero=True,
            )
        else:
            peak = link.effective_peak_capacity_bytes_per_ms / GBPS_TO_BYTES_PER_MS
            service = link.capacity_bytes_per_ms / GBPS_TO_BYTES_PER_MS
            if solo.present:
                service = min(service, solo.value)
            latency = link.latency_us
        capacity = (link.switch_capacity_bytes_per_ms.value if link.switch_capacity_bytes_per_ms.present else None) if link else channel.get("switch_capacity_bytes_per_ms")
        rails = len({item.rail_id for item in candidates if item.members == link.members}) if link else 1
        if registered and name in {"d2d_inter_node", "d2d_inter_pod"}:
            rails = max(rails, _profile_integer(registered, "num_nics"))
        node_rc = hardware.host_root_complex_ceiling_gbps(host_direction) if scope == "host" else Slot()
        protocol = (link.protocol if link else "") or channel.get("protocol", "")
        if not isinstance(protocol, str):
            raise ModelingError(f"invalid_fabric_protocol:{name}")
        declared_semantics = link.semantics if link else channel.get("semantics", "per_port")
        semantics = next((item for item in _LINK_OPERATIONS if item == declared_semantics), None)
        if semantics is None:
            raise ModelingError(f"invalid_fabric_semantics:{name}")
        hop_latency = channel.get("switch_hop_latency_us")
        tiers.append(FabricTierSpec(
            tier=name, scope=scope, protocol=protocol, semantics=semantics,
            physical_peak_gbps=peak, service_bw_gbps=service, latency_us=latency,
            switch_hops=link.switch_hops if link else wire_integer(channel.get("switch_hops", 0), "switch_hops"),
            switch_hop_latency_us=link.switch_hop_latency_us.value_or(0.0) if link
            else wire_number(hop_latency, "switch_hop_latency_us") if hop_latency is not None else 0.0,
            switch_capacity_gbps=Slot.of(wire_number(capacity, "switch_capacity") / GBPS_TO_BYTES_PER_MS)
            if capacity is not None else Slot(),
            rails=rails, domain_max_ranks=domains.get(name, width),
            node_rc_ceiling_gbps=node_rc,
            usable_for_override=False,
        ))
    pod_size = Slot.of(superpod) if superpod is not None else EMPTY_SLOT
    def tier_name(item: FabricTierSpec) -> FabricTier:
        return item.tier

    tiers.sort(key=tier_name)
    return CommFabricTopology(hardware.dies_per_package, width, pod_size, tuple(tiers))


def _fabric_tier(name: str) -> FabricTier:
    canonical = canonical_fabric_tier(name)
    for tier in _TIER_SCOPES:
        if canonical == tier:
            return tier
    raise ModelingError(f"unknown_fabric_tier:{name}")


def _fit_link_rates(profile: Mapping[str, JsonValue]) -> tuple[LinkCalibrationOverlay, ...]:
    if profile.get("usable_for_link_override") is not True or profile.get("status") != "calibrated":
        raise ModelingError("fabric_fit_unqualified")
    try:
        assert_no_blackbox_luts(profile, path="fabric_profile")
    except ValueError as exc:
        raise ModelingError(str(exc)) from exc
    samples: defaultdict[FabricTier, list[tuple[float, float]]] = defaultdict(list)
    for name, tier_value in wire_mapping(profile["tiers"], "fabric_fit_tiers").items():
        tier_fields = wire_mapping(tier_value, "fabric_fit_tier")
        for row_value in wire_mapping(tier_fields["operations"], "fabric_fit_operations").values():
            row = wire_mapping(row_value, "fabric_fit_operation")
            if row.get("qualified") is not True or row.get("timing_mode") in (None, "", "host_fallback"):
                raise ModelingError(f"fabric_fit_unqualified:{name}")
            beta = _positive_float(row["beta_ns_per_byte"], f"fabric_fit_beta_invalid:{name}")
            alpha = _positive_float(row["alpha_us"], f"fabric_fit_alpha_invalid:{name}", allow_zero=True)
            samples[_fabric_tier(name)].append((1.0 / beta, alpha))
    if not samples:
        raise ModelingError("fabric_fit_unqualified")
    overlays = []
    for tier, rows in samples.items():
        bandwidth = median(rate for rate, _ in rows)
        latency = median(delay for _, delay in rows)
        overlays.append(LinkCalibrationOverlay(tier, bandwidth, latency, True, "live_hccl_fit"))
    return tuple(overlays)


def _resolve_fabric(
    hardware: Hardware, overlays: Iterable[LinkCalibrationOverlay], profile: Slot[Mapping[str, JsonValue]],
    runtime: RuntimeEnvSemantics,
) -> CommFabricTopology:
    fabric = _base_fabric(hardware)
    tiers = {spec.tier: spec for spec in fabric.tiers}
    for fit in (*overlays, *(_fit_link_rates(profile.value) if profile.present else ())):
        tier = _fabric_tier(fit.fabric_tier)
        if fit.usable_for_link_override is not True or fit.provenance != "live_hccl_fit":
            raise ModelingError(f"fabric_fit_unqualified:{tier}")
        if tier not in tiers or tiers[tier].bw_provenance == "live_hccl_fit":
            raise ModelingError(f"fabric_fit_tier_unknown_or_duplicate:{tier}")
        tiers[tier] = replace(
            tiers[tier], service_bw_gbps=_positive_float(fit.bw_gbps, f"fabric_fit_bandwidth_invalid:{tier}"),
            latency_us=_positive_float(
                fit.latency_us, f"fabric_fit_latency_invalid:{tier}", allow_zero=True,
            ), bw_provenance="live_hccl_fit", usable_for_override=True,
        )
    if hardware.arch_family != "A5" and runtime.hccl_intra_roce_enable:
        source: FabricTier = "d2d_inter_node" if "d2d_inter_node" in tiers else "d2d_inter_pod"
        if source not in tiers:
            raise ModelingError(f"hccl_intra_override_missing_channel:{source}")
        node = replace(tiers[source], scope="node", domain_max_ranks=fabric.ranks_per_node,
                       node_rc_ceiling_gbps=Slot(), bw_provenance="caller_override", usable_for_override=True)
        for tier in ("d2d_intra_4p", "d2d_intra_8p", "d2d_intra_node"):
            if tier in tiers or tier == "d2d_intra_node":
                tiers[tier] = replace(node, tier=tier)
    return replace(fabric, tiers=tuple(tiers[tier] for tier in sorted(tiers)))


def _pipe_is_clock_bound(name: str) -> bool:
    return name in _CLOCK_BOUND_PIPES or name.startswith(("ub_", "reg_", "pipe_"))


def _pipe_rate_scope(name: str) -> RateUnitScope:
    if name in _AIC_PIPES or name.startswith(("mte1_", "mte2_aic_", "fixpipe_")):
        return "per_aic"
    if name in _AIV_PIPES or name.startswith(("ub_", "reg_", "pipe_", "mte2_aiv_", "mte3_", "vector_", "vector:")):
        return "per_aiv"
    return "chip_total"


def sku_capacity_contracts(hw: ResolvedHardwareEnv) -> tuple[PipeRateContract, ...]:
    """Return independent die-wide ceilings for the exact installed SKU.

    Read nominal declarations separately from the resolved replay table.
    Calibration can invalidate a bound but never supplies its upper rate.
    A mixed-mode row uses the fastest supported path, including a vector
    fused multiply-add if a term counts FLOPs rather than lane instructions.
    """
    if not hw.microarch.present:
        return ()
    arch = hw.microarch.value
    sku = hw.canonical_sku
    profile = _registered_profile(sku)
    device = _profile_record(profile, "device")
    source = _profile_record(profile, "source")
    declaration = _profile_record(source, "declaration")
    if (not _profile_text(source, "revision") or _profile_text(profile, "architecture") != hw.soc_arch
            or _profile_integer(declaration, "aic_count_per_die") != arch.aic_count
            or _profile_integer(declaration, "aiv_count_per_die") != arch.aiv_count):
        return ()
    clock = _profile_number(declaration, "configured_clock_mhz") * _MHZ_TO_HZ
    clock_valid = (0 < arch.clock_hz <= clock and arch.nominal_clock_hz == clock
                   and (not hw.observed_clock.present or hw.observed_clock.value.ratio_vs_nominal <= 1))
    rates = _profile_record(device, "rates")
    fastest: dict[str, float] = {}
    modes = _profile_record(device, "service_modes")
    for name in modes:
        mode = _profile_record(modes, name)
        pipe = _profile_text(mode, "resource")
        rate = _profile_number(mode, "rate")
        if rate > 0 and (pipe not in fastest or rate > fastest[pipe]):
            fastest[pipe] = rate
    # Generic vector work can mix FP16/BF16 and FP32 instructions. A lower
    # throughput denominator could incorrectly rule out a faster precision.
    vector_peak = max(
        (_profile_number(declaration, key) * _FLOPS_PER_TFLOP for key in declaration
         if key.startswith("vector_") and key.endswith("_fma_tflops_per_die")), default=0.0,
    )
    if vector_peak > 0 and ("vector" not in fastest or vector_peak > fastest["vector"]):
        fastest["vector"] = vector_peak
    contracts: list[PipeRateContract] = []
    for sealed in arch.pipe_rate_contracts:
        pipe = sealed.pipe.value
        if _pipe_is_clock_bound(pipe) and not clock_valid:
            continue
        nominal = _profile_number(rates, pipe)
        if nominal <= 0 or sealed.upper_evidence_ref != f"sku:{sku}:{pipe}":
            continue
        selected = hw.pipe_rate_contract(pipe)
        if (not selected.present or selected.value.upper_evidence_ref != sealed.upper_evidence_ref
                or selected.value.physical_upper_rate != nominal
                or arch.resolve_chip_rate(sealed.physical_upper_rate, sealed.scope) != nominal):
            continue
        upper = max(nominal, fastest[pipe]) if pipe in fastest else nominal
        if pipe == "vector" and (not vector_peak or any(
            peak * _FLOPS_PER_TFLOP > upper for _, peak in hw.vector_peaks_tflops
        )):
            continue
        if pipe == "hbm" and (upper < hw.hbm_peak_gbps * _BYTES_PER_GB
                              or nominal != _profile_number(declaration, "hbm_peak_bw_gbps") * _BYTES_PER_GB):
            continue
        evidence = sealed.upper_evidence_ref if upper == nominal else f"sku:{sku}:{pipe}:fastest_mode"
        contracts.append(PipeRateContract(sealed.pipe, selected.value.replay_rate, upper, evidence))
    if clock_valid:
        peaks = _profile_record(device, "compute_peaks")
        for dtype, tflops in hw.cube_peaks_tflops:
            peak = _profile_number(peaks, dtype)
            if 0 < tflops <= peak / _FLOPS_PER_TFLOP:
                key = ResourceKey(f"cube.{dtype}")
                contracts.append(PipeRateContract(
                    key, min(tflops * _FLOPS_PER_TFLOP, peak), peak, f"sku:{sku}:compute_peaks:{dtype}",
                ))
    return tuple(contracts)


def _band_at_clock(key: str, rate: float, ratio: float) -> float:
    primitive, metric = key.split(".", 1)
    if primitive.startswith(("P12_", "P13_", "P14_")) and "_ns." in metric:
        return rate / ratio
    if (primitive.startswith(("P02_", "P03_", "P06_", "P07_", "P08_", "P09_", "P10_", "P11_"))
            or (primitive.startswith("P04_") and "atomic" not in metric)
            or (primitive.startswith("P01_") and "_hit_" in metric)):
        if "_ns." in metric:
            return rate / ratio
        if "_per_s" in metric or "_bps" in metric or ".cube_only_rate." in f".{metric}":
            return rate * ratio
    return rate


def _resolve_dispatch(
    binding: PrimitiveTableBinding, clock: Slot[ObservedClockSpec],
) -> PrimitiveTableBinding:
    ratio = clock.value.ratio_vs_calibration if clock.present else 1.0
    envelope = binding.dispatch_envelope.value if binding.dispatch_envelope.present else None
    if envelope is not None:
        envelope = replace(
            envelope,
            aiv_barrier_ms=envelope.aiv_barrier_ms / ratio, aic_barrier_ms=envelope.aic_barrier_ms / ratio,
            paired_sync_ms=envelope.paired_sync_ms / ratio,
            clock_period_ms=1000.0 / (clock.value.observed_clock_mhz * _MHZ_TO_HZ) if clock.present else envelope.clock_period_ms,
        )
    bands = binding.band_entries if ratio == 1.0 else tuple(
        replace(entry, value=_band_at_clock(entry.band.value, entry.value, ratio)) for entry in binding.band_entries
    )
    return replace(binding, band_entries=bands, dispatch_envelope=Slot.of(envelope) if envelope is not None else Slot())


def _admit_bundle(path: str | Path) -> CalibrationBundleCustody:
    try:
        return verify_calibration_bundle(path)
    except ValueError as exc:
        raise ModelingError(str(exc)) from exc
    except (KeyError, TypeError) as exc:
        raise ModelingError(f"calibration_bundle_manifest_invalid:{exc}") from exc
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"calibration_bundle_member_read_failed:{exc}") from exc


def _microarch(
    die: Device, datapath: DatapathCapabilitySpec, clock: Slot[ObservedClockSpec], ratio: float,
) -> DieMicroarchSpec:
    buffers = dict(datapath.buffers)
    hierarchy = die.physical_mechanisms.memory_hierarchy
    access = datapath.memory_access.value if datapath.memory_access.present else None
    scopes = tuple(sorted((name, _pipe_rate_scope(name)) for name, _ in die.rates))
    owners = {"per_aic": datapath.aic_count, "per_aiv": datapath.aiv_count, "chip_total": 1}
    raw_rates = dict(die.rates)
    contracts = []
    for name, scope in scopes:
        replay_rate = raw_rates[name] * (ratio if _pipe_is_clock_bound(name) else 1.0) / owners[scope]
        raw_per_unit = raw_rates[name] / owners[scope]
        contracts.append(PipeRateContract(
            ResourceKey(name), replay_rate, max(raw_per_unit, replay_rate), f"sku:{die.sku}:{name}", scope,
        ))
    return DieMicroarchSpec(
        aic_count=datapath.aic_count,
        aiv_count=datapath.aiv_count,
        clock_hz=clock.value.observed_clock_mhz * _MHZ_TO_HZ if clock.present else datapath.clock_hz.value_or(0.0),
        l1_bytes=buffers.get("l1", 0),
        l0a_bytes=buffers.get("l0a", 0),
        l0b_bytes=buffers.get("l0b", 0),
        l0c_bytes=buffers.get("l0c", 0),
        ub_bytes=buffers.get("ub", 0),
        l2_bytes=hierarchy.l2_capacity_bytes,
        l2_effective_fraction=hierarchy.l2_effective_fraction,
        write_allocate=hierarchy.write_allocate,
        l2_line_bytes=access.l2_line_bytes if access is not None else hierarchy.cache_line_bytes,
        l2_sector_bytes=access.l2_sector_bytes if access is not None else DEFAULT_L2_SECTOR_BYTES,
        hbm_read_gbps=datapath.require_hbm_read_bytes_per_s() / _BYTES_PER_GB,
        hbm_write_gbps=datapath.require_hbm_write_bytes_per_s() / _BYTES_PER_GB,
        hbm_rw_alpha=datapath.hbm_rw_alpha,
        has_l0c_to_ub=datapath.has_l0c_to_ub,
        has_ub_to_l1=datapath.has_ub_to_l1,
        simt_supported=datapath.simt_ub_carveout_bytes > 0,
        pipe_rate_entries=tuple(PipeRateEntry(contract.pipe, contract.replay_rate) for contract in contracts),
        pipe_rate_scope_entries=tuple(PipeRateScopeEntry(contract.pipe, contract.scope) for contract in contracts),
        pipe_rate_contracts=tuple(contracts),
        service_mode_rate_entries=tuple(
            ServiceModeRateEntry(ResourceKey(name), rate * ratio if _pipe_is_clock_bound(pipe) and not name.endswith("_dram") else rate)
            for name, (pipe, rate) in sorted(die.service_modes)
        ),
        service_mode_role_entries=tuple(ServiceModeRoleEntry(ResourceKey(name), ResourceKey(pipe))
                                        for name, (pipe, _) in sorted(die.service_modes)),
        invocation_floor_entries=tuple(InvocationFloorEntry(ResourceKey(name), timing.minimum_ms)
                                        for name, timing in sorted(die.kernel_invocations)),
        nominal_clock_hz=clock.value.nominal_clock_mhz * _MHZ_TO_HZ if clock.present else datapath.clock_hz.value_or(0.0),
        hbm_burst_granule_bytes=access.hbm_burst_granule_bytes if access else DEFAULT_HBM_BURST_GRANULE_BYTES,
        simt_ub_carveout_bytes=datapath.simt_ub_carveout_bytes,
        native_matrix_dtypes=tuple(sorted({parse_dtype_code(dtype) for mode in die.compute_arch.native_modes
                                           if mode.kind == "matrix" for dtype in mode.operands})),
        compute_peak_alias_entries=tuple(ComputePeakAliasEntry(ResourceKey(alias), ResourceKey(dtype))
                                         for alias, dtype in datapath.compute_peak_aliases),
    )


def _vector_peaks(
    die: Device, sku: str, ratio: float, table: Slot[PrimitiveTable],
) -> tuple[tuple[str, float], ...]:
    peaks = {"vector": die.total_rate("vector")}
    profile = _registered_profile(_base_sku(sku))
    declaration = _profile_record(_profile_record(profile, "source"), "declaration")
    nominal = _profile_number(declaration, "vector_fp32_lane_ops_per_s_per_die")
    if nominal:
        for dtype in _PRECISIONS:
            rate = _profile_number(declaration, f"vector_{dtype}_lane_ops_per_s_per_die")
            if rate:
                peaks[dtype] = rate * peaks["vector"] / nominal
    if table.present and "fp32" in peaks:
        geometry = table.value.cell("P07_vec_alu").parameters
        bf16_lanes = geometry.get("bf16_lanes")
        fp32_lanes = geometry.get("fp32_lanes")
        if isinstance(bf16_lanes, int) and isinstance(fp32_lanes, int) and bf16_lanes > 0 and fp32_lanes > 0:
            peaks.setdefault("bf16", peaks["fp32"] * bf16_lanes / fp32_lanes)
    for resource, rate in die.rates:
        prefix, _, suffix = resource.replace(":", "_", 1).partition("_")
        if prefix == "vector" and suffix:
            dtype = canonical_format(suffix)
            if dtype in _PRECISIONS:
                peaks[dtype] = rate
    # Native BF16 uses the same vector lane count as FP16 on these families,
    # including SKUs without a sealed primitive table.
    if die.arch_family in {"A2", "A3", "A5"} and "fp16" in peaks:
        peaks.setdefault("bf16", peaks["fp16"])
    if die.arch_family in {"A2", "A3", "A5"} and "vector" in peaks:
        peaks.setdefault("int8", peaks["vector"])
    return tuple(sorted((dtype, peak * ratio / _FLOPS_PER_TFLOP) for dtype, peak in peaks.items()))


def _template_calibration(
    table: Slot[PrimitiveTable], datapath: DatapathCapabilitySpec, binding: PrimitiveTableBinding,
    clock: Slot[ObservedClockSpec], *, hbm_rate_ratio: float, l2_rate_ratio: float,
) -> tuple[Slot[PhysicalRateOverlay], Slot[TileLangCalibrationBinding]]:
    if not table.present or binding.mode == "disabled":
        return Slot(), Slot()
    source = table.value
    tilelang: Slot[TileLangCalibrationBinding] = EMPTY_SLOT
    if source.arch_preset == TILELANG_DEFAULT_ARCH_PRESET and source.sku == "Ascend950DT_9582":
        tilelang = Slot.of(_project_tilelang(source).to_binding())
    overlay = resolve_sim_rate_overlay(
        source, datapath, clock_ratio=clock.value.ratio_vs_calibration if clock.present else 1.0,
        hbm_rate_ratio=hbm_rate_ratio, l2_rate_ratio=l2_rate_ratio,
    )
    return Slot.of(overlay), tilelang


def _derived_hbm_datapath(
    machine: Hardware, parent_sku: str, datapath: DatapathCapabilitySpec,
) -> tuple[DatapathCapabilitySpec, float]:
    analytical = ANALYTICAL_TRANSFER_SOURCES.get(machine.sku) == parent_sku
    if not analytical and "derivation.hbm_rate_bytes_per_s" not in dict(machine.assumptions):
        return datapath, 1.0
    die = machine.dies[0]
    profile = _registered_profile(parent_sku)
    peak = _profile_number(_profile_record(_profile_record(profile, "device"), "rates"), "hbm")
    if peak <= 0:
        raise ModelingError(f"hardware_parent_hbm_rate_missing:{parent_sku}")
    ratio = die.total_rate("hbm") / peak
    if analytical:
        # The target SKU already declares its own directional port ceilings.
        return datapath, ratio
    # Derivation scales the aggregate HBM supply. Directional caps in the
    # serialized case still reflect the parent declaration.
    return replace(
        datapath,
        hbm_read_bytes_per_s=Slot.of(datapath.require_hbm_read_bytes_per_s() * ratio) if die.hbm_read_bytes_per_s.present
        else datapath.hbm_read_bytes_per_s,
        hbm_write_bytes_per_s=Slot.of(datapath.require_hbm_write_bytes_per_s() * ratio) if die.hbm_write_bytes_per_s.present
        else datapath.hbm_write_bytes_per_s,
    ), ratio


def _scale_die_bands(
    binding: PrimitiveTableBinding, datapath: DatapathCapabilitySpec, ratio: float, l2_ratio: float,
) -> PrimitiveTableBinding:
    limits = {
        "P01_datacopy.hbm_read_bytes_per_s": datapath.require_hbm_read_bytes_per_s(),
        "P01_datacopy.hbm_write_bytes_per_s": datapath.require_hbm_write_bytes_per_s(),
    }
    bandwidth_stats = literal_names(BandStat)
    bands = []
    for entry in binding.band_entries:
        value = entry.value
        metric, stat = entry.band.value.rsplit(".", 1)
        if stat in bandwidth_stats:
            if metric in limits:
                value = min(value * ratio, limits[metric])
            elif metric in {"P01_datacopy.hbm_rw11_bytes_per_s", "P01_datacopy.hbm_rw21_bytes_per_s",
                            "P04_mte3_store.atomic_rmw_bytes_per_s"}:
                value *= ratio
            elif metric in {"P05_l2_residency_reuse.l2_die_bytes_per_s",
                            "P05_l2_residency_reuse.l2_contiguous_bytes_per_s"}:
                value *= l2_ratio
        bands.append(replace(entry, value=value))
    return replace(binding, band_entries=tuple(bands))


_EXPANSION_MODES: tuple[HcclOpExpansionMode, ...] = get_args(HcclOpExpansionMode)
_LINK_OPERATIONS: tuple[LinkSemantics, ...] = get_args(LinkSemantics)
_HCCL_DEFAULT_MODE: Mapping[str, HcclOpExpansionMode] = MappingProxyType({"A2": "HOST", "A3": "AI_CPU", "A5": "CCU_SCHED"})
_HCCL_ALLOWED_MODES = MappingProxyType({
    "A2": frozenset({"HOST", "HOST_TS", "AI_CPU", "AIV", "SDMA"}),
    "A3": frozenset({"AI_CPU", "HOST", "AIV", "SDMA"}),
    "A5": frozenset({"CCU_MS", "CCU_SCHED", "AI_CPU", "HOST", "AIV", "SDMA"}),
})
_HCCL_ALGORITHMS = MappingProxyType({
    "na": "na", "ring": "ring", "h-d_r": "halving_doubling",
    "hd": "halving_doubling", "halving_doubling": "halving_doubling",
    "tree": "tree", "hierarchical_2d": "hierarchical_2d",
    "direct": "direct", "direct_mesh": "direct", "mesh": "direct",
    "full_mesh": "fullmesh", "fullmesh": "fullmesh",
    "nhr": "nhr", "double_ring": "double_ring",
})


_HCCL_COMM_CONFIG_ENUM_MAP = MappingProxyType({
    1: ("HOST", False),
    2: ("AI_CPU", False),
    3: ("AIV", False),
    4: ("AIV", True),
    5: ("CCU_MS", False),
    6: ("CCU_SCHED", False),
    7: ("AI_CPU", False),
})
_HCCL_STRING_MODE_MAP = MappingProxyType({
    "AIV": ("AIV", False),
    "AIV_ONLY": ("AIV", True),
    "AI_CPU": ("AI_CPU", False),
    "AICPU": ("AI_CPU", False),
    "AICPU_TS": ("AI_CPU", False),
    "HOST": ("HOST", False),
    "HOST_TS": ("HOST_TS", False),
    "SDMA": ("SDMA", False),
    "CCU": ("CCU_SCHED", False),
    "CCU_SCHED": ("CCU_SCHED", False),
    "CCU_SCHED_ONLY": ("CCU_SCHED", True),
    "CCU_MS": ("CCU_MS", False),
    "CCU_MS_ONLY": ("CCU_MS", True),
})


def _validate_hccl_expansion(mode: str, arch: str) -> HcclOpExpansionMode:
    if mode in _HCCL_ALLOWED_MODES.get(arch, _EXPANSION_MODES):
        for valid in _EXPANSION_MODES:
            if mode == valid:
                return valid
    raise ModelingError(f"hccl_op_expansion_mode_invalid:{arch}:{mode}")


def decode_hccl_expansion_mode(raw: str | int, arch: str) -> tuple[HcclOpExpansionMode, bool]:
    """Decode explicit HCCL_OP_EXPANSION_MODE or HcclCommConfig.hcclOpExpansionMode enum.

    Enum 4 is forced AIV (AIV_ONLY); enum 6 is CCU_SCHED (never forced AIV); enum 0 is default.
    """
    norm_arch = parse_soc_arch(arch)
    if isinstance(raw, bool):
        raise ModelingError(f"hccl_op_expansion_mode_invalid:{norm_arch}:{raw}")
    if isinstance(raw, int):
        enum_val: int | None = raw
        token = str(raw)
    else:
        token = raw.strip().upper()
        enum_val = int(token) if token.isascii() and token.isdecimal() else None
    if enum_val is not None:
        if enum_val == 0:
            default_mode = _HCCL_DEFAULT_MODE.get(norm_arch)
            return ("HOST" if default_mode is None else default_mode), False
        mapped = _HCCL_COMM_CONFIG_ENUM_MAP.get(enum_val)
        if mapped is None:
            raise ModelingError(f"hccl_op_expansion_mode_invalid:{norm_arch}:{raw}")
        mode_name, forced = mapped
        if enum_val == 1 and norm_arch == "A2":
            mode_name = "HOST_TS"
        return _validate_hccl_expansion(mode_name, norm_arch), forced
    mapped = _HCCL_STRING_MODE_MAP.get(token)
    if mapped is None:
        raise ModelingError(f"hccl_op_expansion_mode_invalid:{norm_arch}:{token}")
    return _validate_hccl_expansion(mapped[0], norm_arch), mapped[1]


def _parse_hccl_algo(raw: str) -> tuple[tuple[str, str], ...]:
    overrides: dict[str, str] = {}

    def bind(key: str, algorithm: str) -> None:
        token = algorithm.strip().lower()
        if not key or key in overrides or token not in _HCCL_ALGORITHMS:
            raise ModelingError("hccl_algo_binding_invalid")
        overrides[key] = _HCCL_ALGORITHMS[token]

    if not raw.strip():
        return ()
    for entry in raw.lower().split(","):
        op, equals, levels = entry.partition("=")
        if not equals:
            for binding in entry.split(";"):
                key, colon, algorithm = binding.partition(":")
                if not colon:
                    raise ModelingError("hccl_algo_binding_invalid")
                bind(key.strip(), algorithm)
            continue
        collective = op.strip()
        if not collective:
            raise ModelingError("hccl_algo_collective_required")
        for binding in levels.split(";"):
            level, colon, algorithm = binding.partition(":")
            level = level.strip()
            if not colon or not level.startswith("level") or not level[5:].isdecimal():
                raise ModelingError("hccl_algo_level_invalid")
            bind(f"{collective}.{level}", algorithm)
    return tuple(sorted(overrides.items()))


def resolve_runtime_env_semantics(
    runtime: Software, arch: str,
) -> RuntimeEnvSemantics:
    """Bind the launch declaration and the stack's recommended environment."""
    declared = runtime.environment_declaration
    expansion = declared.expansion_mode.strip()
    arch = parse_soc_arch(arch)
    origin: Literal["env_explicit", "stack_policy", "arch_default"]
    if expansion and expansion.upper() not in {"UNSPECIFIED", "0"}:
        mode, _forced = decode_hccl_expansion_mode(expansion, arch)
        origin = "env_explicit"
    elif declared.stack_expansion_mode.strip().upper() not in {"", "UNSPECIFIED", "0"}:
        stack_raw = declared.stack_expansion_mode.strip().upper()
        origin = "stack_policy"
        # A staged A5 policy may still declare a retired launch mode.
        if arch == "A5" and stack_raw in _EXPANSION_MODES and stack_raw not in _HCCL_ALLOWED_MODES[arch]:
            mode = _HCCL_DEFAULT_MODE[arch]
        else:
            mode, _forced = decode_hccl_expansion_mode(stack_raw, arch)
    else:
        mode = _HCCL_DEFAULT_MODE.get(arch, "HOST")
        origin = "arch_default"
    queue = declared.task_queue_level
    match queue:
        case 0:
            queue_level: Literal[0, 1, 2] = 0
        case 1:
            queue_level = 1
        case 2:
            queue_level = 2
        case _:
            raise ModelingError(f"task_queue_level_invalid:{queue}")
    algorithms = declared.hccl_algorithms
    overrides = _parse_hccl_algo(algorithms.value) if algorithms.present else declared.hccl_algo_overrides
    allocator = dict(entry.split(":", 1) for entry in declared.allocator_settings.split(",") if ":" in entry)
    split = allocator.get("max_split_size_mb")
    threshold = allocator.get("garbage_collection_threshold")
    return RuntimeEnvSemantics(
        parse_cann_version(declared.cann_version),
        installed_providers=declared.installed_providers,
        hccl_op_expansion_mode=mode, hccl_op_expansion_origin=origin,
        hccl_buffsize_mib=declared.hccl_buffsize_mib,
        hccl_buffsize_ep_mib=declared.hccl_buffsize_ep_mib,
        hccl_intra_roce_enable=declared.hccl_intra_roce_enable,
        hccl_intra_pcie_enable=declared.hccl_intra_pcie_enable,
        hccl_algo_entries=tuple(HcclAlgoOverride(ResourceKey(key), ResourceKey(value)) for key, value in overrides),
        task_queue_level=queue_level,
        allocator_conf=AllocatorConfSemantics(
            allocator.get("expandable_segments", "True").strip().lower() in {"1", "true"},
            Slot.of(int(split)) if split is not None else Slot(),
            Slot.of(float(threshold)) if threshold is not None else Slot(),
        ),
        pp_layer_partition=runtime.pp_layer_partition,
    )


_AIV_GRID_OPS = frozenset({"allreduce", "allgather", "reduce_scatter"})
_AIV_GRID_CAPTURE_MODES = frozenset({"aclgraph_full", "aclgraph_env", "queued_device", "eager"})
_AIV_GRID_SCHEMA_VERSION = "p18-aiv-grid/2"


def hccl_aiv_expansion_grid(table: PrimitiveTable) -> FrozenJsonMapping | None:
    """Return the validated sealed P18 AIV expansion grid mapping, or None when absent/unvalidated."""
    cell = table.cell("P18_hccl_collective_band")
    if cell.status != "calibrated":
        return None
    grid = _profile_record(cell.parameters, "aiv_expansion_grid")
    if grid.get("schema_version") != _AIV_GRID_SCHEMA_VERSION:
        return None
    tiers = _profile_record(grid, "tiers")
    return grid if tiers else None


def p19_status_sync_ns(table: PrimitiveTable) -> float | None:
    """Return sealed P19 direct-peer status_sync_ns p50 RTT latency, or None when unmeasured."""
    cell = table.cell("P19_direct_peer_window")
    if cell.status != "calibrated":
        return None
    band = cell.metrics.get("status_sync_ns")
    if band is None or not band.p50.present:
        return None
    value = band.p50.value
    return value if isfinite(value) and value > 0.0 else None


def _aiv_expansion_grid_bands(table: PrimitiveTable) -> tuple[PrimitiveBandEntry, ...]:
    grid = hccl_aiv_expansion_grid(table)
    if grid is None:
        return ()
    tiers = _profile_record(grid, "tiers")
    entries: dict[str, float] = {}
    for tier_key in tiers:
        tier_rec = _profile_record(tiers, tier_key)
        world_size = _profile_integer(tier_rec, "world_size")
        ops = _profile_record(tier_rec, "ops")
        if world_size < 2 or not ops:
            continue
        for op_name in ops:
            if op_name not in _AIV_GRID_OPS:
                continue
            op_rec = _profile_record(ops, op_name)
            for cap_mode in op_rec:
                if cap_mode not in _AIV_GRID_CAPTURE_MODES:
                    continue
                cell_rec = _profile_record(op_rec, cap_mode)
                cell_n = _profile_integer(cell_rec, "n_samples")
                cell_cv = _profile_number(cell_rec, "max_cv_pct", -1.0)
                if cell_n < 1 or not (0.0 <= cell_cv <= MAX_CALIBRATED_CV_PCT):
                    continue
                prefix = f"P18_hccl_collective_band.d2d_intra_node.aiv_grid.{world_size}.{op_name}.{cap_mode}"
                startup = _profile_number(cell_rec, "startup_4kb_ns")
                startup_cv = _profile_number(cell_rec, "startup_4kb_cv_pct", -1.0)
                if isfinite(startup) and startup > 0.0 and 0.0 <= startup_cv <= MAX_CALIBRATED_CV_PCT:
                    entries[f"{prefix}.startup_4kb_ns.p50"] = float(startup)
                points = _profile_record(cell_rec, "points")
                for byte_key in points:
                    if not byte_key.isdecimal():
                        continue
                    size = int(byte_key)
                    pt = _profile_record(points, byte_key)
                    n_pt = _profile_integer(pt, "n")
                    t_cv = _profile_number(pt, "time_cv_pct", -1.0)
                    b_cv = _profile_number(pt, "bus_cv_pct", -1.0)
                    lat_ns = _profile_number(pt, "p50_ns")
                    bus_bps = _profile_number(pt, "bus_p50_Bps")
                    if (
                        size <= 0 or n_pt < 1
                        or not (0.0 <= t_cv <= MAX_CALIBRATED_CV_PCT)
                        or not (0.0 <= b_cv <= MAX_CALIBRATED_CV_PCT)
                    ):
                        continue
                    if isfinite(lat_ns) and lat_ns > 0.0:
                        entries[f"{prefix}.lat_ns.{size}.p50"] = float(lat_ns)
                    if isfinite(bus_bps) and bus_bps > 0.0:
                        entries[f"{prefix}.busbw_gbps.{size}.p50"] = float(bus_bps) / _BYTES_PER_GB
    return tuple(PrimitiveBandEntry(ResourceKey(name), val) for name, val in sorted(entries.items()))


def _datacopy_payload_ramp(table: PrimitiveTable) -> FrozenJsonMapping:
    return _profile_record(table.cell("P01_datacopy").parameters, "payload_ramp_bytes_per_s")


def _cold_verified(row: FrozenJsonMapping) -> bool:
    value = row.get("cold_verified", JsonNull.NULL)
    return value is not JsonNull.NULL and bool(value)


def cold_datacopy_read_rate(table: PrimitiveTable, bucket: str) -> float:
    """Return the sealed cold HBM read rate for a datacopy payload bucket."""
    row = _profile_record(_datacopy_payload_ramp(table), bucket)
    return _profile_number(row, "read_bps") if _cold_verified(row) else 0.0


def _routing_dma_ramps(table: PrimitiveTable) -> tuple[
    tuple[tuple[int, float], ...], tuple[tuple[int, float], ...],
]:
    ramp = _datacopy_payload_ramp(table)

    def service_points(direction: Literal["read", "write"]) -> tuple[tuple[int, float], ...]:
        points: list[tuple[int, float]] = []
        for bucket in ramp:
            row = _profile_record(ramp, bucket)
            rate = _profile_number(row, f"{direction}_bps")
            if bucket.endswith("KB") and _cold_verified(row) and rate > 0:
                size = int(bucket.removesuffix("KB")) * 1024
                points.append((size, size * 1000 / rate))
        # Interpolate a monotone service-time curve for dependent copies.
        envelope: list[tuple[int, float]] = []
        previous = 0.0
        for size, duration in sorted(points):
            previous = max(previous, duration)
            envelope.append((size, previous))
        return tuple(envelope)

    return service_points("read"), service_points("write")


def resolve_hardware_env(
    hardware: str | Hardware, *, topology_preset: str = "", usable_hbm_ratio: float = 1.0,
    mode: PrimitiveMode | Literal["auto"] = "auto", primitives_overlay_dir: Slot[str | Path] = EMPTY_SLOT,
    primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
    calibration_bundle: Slot[str | Path] = EMPTY_SLOT,
    link_overlays: Iterable[LinkCalibrationOverlay] = (),
    fabric_profile: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT,
    runtime_env: Slot[RuntimeEnvSemantics] = EMPTY_SLOT,
    capture_mode: CaptureMode = "eager",
    required_dispatch_costs: tuple[DispatchCost, ...] = (),
    observed_aicore_freq_mhz: Slot[float] = EMPTY_SLOT,
    driver_version: str = "",
) -> ResolvedHardwareEnv:
    """Build an immutable environment from a SKU alias or homogeneous Ascend hardware.

    A staged directory selects sealed primitives unless the caller explicitly
    disables them.
    """
    machine = _ascend_hardware(hardware, topology_preset) if isinstance(hardware, str) else hardware
    sku = machine.sku
    arch = parse_soc_arch(machine.arch_family)
    if arch not in registered_soc_archs() or not sku or not machine.dies or not machine.homogeneous:
        raise ModelingError(f"hardware_env_requires_homogeneous_ascend:{sku}:{arch}")
    hbm_ratio = _positive_float(usable_hbm_ratio, "hardware_env_hbm_ratio_invalid")
    if hbm_ratio > 1.0:
        raise ModelingError("hardware_env_hbm_ratio_invalid")
    runtime = runtime_env.value if runtime_env.present else RuntimeEnvSemantics(
        parse_cann_version("9.3"), hccl_op_expansion_mode=_HCCL_DEFAULT_MODE.get(arch, "HOST"),
    )
    _validate_hccl_expansion(runtime.hccl_op_expansion_mode, arch)
    custody: Slot[CalibrationBundleCustody] = Slot()
    bundle: Slot[VerifiedCalibrationBundle] = Slot()
    if calibration_bundle.present:
        record = _admit_bundle(calibration_bundle.value)
        custody = Slot.of(record)
        if record.sku_id != sku:
            raise ModelingError(f"calibration_bundle_sku_mismatch:{record.sku_id}:{sku}")
        if record.soc_arch != arch:
            raise ModelingError(f"calibration_bundle_soc_arch_mismatch:{sku}:{record.soc_arch}")
        if driver_version and record.driver_version and driver_version != record.driver_version:
            raise ModelingError("CALIBRATION_ENVIRONMENT_CHANGED:driver_version")
        driver_version = record.driver_version or driver_version
        bundle = Slot.of(VerifiedCalibrationBundle(
            Path(calibration_bundle.value).resolve().parent, record.sku_id, record.bundle_sha256,
            tuple((member.relative_path, member.sha256) for member in record.verified_members),
            Slot.of(record.primitives_overlay_dir) if record.primitives_overlay_dir is not None else Slot(),
            Slot.of(record.fabric_profile_path) if record.fabric_profile_path is not None else Slot(),
        ))
        if not primitives_overlay_dir.present and record.primitives_overlay_dir is not None:
            primitives_overlay_dir = Slot.of(record.primitives_overlay_dir)
        if not fabric_profile.present:
            fabric_profile = bundle.value.read_fabric_profile()
    if fabric_profile.present and "driver_version" in fabric_profile.value:
        observed_driver = fabric_profile.value["driver_version"]
        if not isinstance(observed_driver, str) or not observed_driver.strip():
            raise ModelingError("CALIBRATION_ENVIRONMENT_UNAVAILABLE:driver_version")
        if driver_version and driver_version != observed_driver:
            raise ModelingError("CALIBRATION_ENVIRONMENT_CHANGED:driver_version")
        driver_version = observed_driver
    if mode == "auto":
        mode = "sealed_overlay" if primitives_overlay_dir.present else "bundled"
    link_overlays = tuple(link_overlays)
    die = machine.dies[0]
    datapath = datapath_for_die(die)
    parent_sku, parent_cores = primitive_calibration_target(machine)
    exact_table = primitive_table.present and sku != parent_sku and primitive_table.value.sku == sku
    use_parent_table = mode == "bundled" and not exact_table
    primitive_sku = parent_sku if use_parent_table else sku
    calibration_cores = parent_cores if use_parent_table else Slot()
    hbm_rate_ratio = 1.0
    if parent_cores.present:
        datapath, hbm_rate_ratio = _derived_hbm_datapath(machine, parent_sku, datapath)
    if not primitive_table.present or mode == "disabled":
        overlay_dir = Slot.of(Path(primitives_overlay_dir.value)) if primitives_overlay_dir.present else Slot()
        binding = bind_primitive_table(
            primitive_sku, mode=mode, primitives_overlay_dir=overlay_dir,
            bundle=bundle if mode == "sealed_overlay" else Slot(), datapath=Slot.of(datapath),
            required_dispatch_costs=required_dispatch_costs,
            calibration_core_counts=calibration_cores,
            capture_mode=capture_mode, task_queue_level=runtime.task_queue_level,
        )
        if binding.mode != "disabled":
            directory = overlay_dir if binding.mode == "sealed_overlay" else Slot()
            loaded = load_primitives(primitive_sku, primitives_dir=directory)
            primitive_table = Slot.of(loaded)
            member_hashes = dict(binding.verified_member_hashes)
            if not loaded.source.present:
                raise ModelingError(f"primitive_source_required:{primitive_sku}")
            for name, digest in loaded.source.value.member_hashes:
                member = ((directory.value / name).resolve().relative_to(bundle.value.root).as_posix()
                          if bundle.present and directory.present else name)
                if member_hashes.get(member) != digest:
                    raise ModelingError(f"primitive_member_sha256_mismatch:{name}")
    else:
        binding = bind_loaded_primitive_table(
            primitive_sku, primitive_table.value, datapath, required_dispatch_costs=required_dispatch_costs,
            calibration_core_counts=calibration_cores,
            capture_mode=capture_mode, task_queue_level=runtime.task_queue_level,
        )
    analytical = use_parent_table and ANALYTICAL_TRANSFER_SOURCES.get(sku) == parent_sku
    l2_rate_ratio = derived_l2_read_ratio(
        binding, aic_count=datapath.aic_count, aiv_count=datapath.aiv_count,
    ) if analytical else 1.0
    if use_parent_table and (hbm_rate_ratio != 1.0 or l2_rate_ratio != 1.0):
        binding = _scale_die_bands(binding, datapath, hbm_rate_ratio, l2_rate_ratio)
    nominal = (datapath.clock_hz.value_or(0.0)) / _MHZ_TO_HZ
    if die.observed_aicore_freq_mhz.present:
        registered = _registered_profile(parent_sku)
        if registered:
            declaration = _profile_record(_profile_record(registered, "source"), "declaration")
            nominal = _profile_number(declaration, "configured_clock_mhz", nominal)
    materialized = die.observed_aicore_freq_mhz.value_or(nominal)
    requested_clock = observed_aicore_freq_mhz.value_or(materialized)
    clock: Slot[ObservedClockSpec] = Slot()
    if nominal or observed_aicore_freq_mhz.present:
        calibrated = primitive_table.value.provenance.silicon_fingerprint.calibration_clock_mhz if (
            primitive_table.present and binding.mode != "disabled"
        ) else Slot()
        clock = Slot.of(ObservedClockSpec(
            nominal, calibrated.value_or(round(nominal)), requested_clock,
            "caller_override" if observed_aicore_freq_mhz.present else
            "measured_probe" if die.observed_aicore_freq_mhz.present else "nominal",
        ))
    ratio = clock.value.observed_clock_mhz / materialized if clock.present else 1.0
    binding = _resolve_dispatch(binding, clock)
    if binding.mode != "disabled" and primitive_table.present:
        grid_entries = _aiv_expansion_grid_bands(primitive_table.value)
        if grid_entries:
            merged = {entry.band.value: entry.value for entry in binding.band_entries}
            merged.update((entry.band.value, entry.value) for entry in grid_entries)
            binding = replace(
                binding,
                band_entries=tuple(PrimitiveBandEntry(ResourceKey(name), val) for name, val in sorted(merged.items())),
            )
    fabric = _resolve_fabric(machine, link_overlays, fabric_profile, runtime)
    node = tier_result.value if (tier_result := fabric.tier("d2d_intra_node")).found else None
    if arch == "A5" and (node is None or not is_ub_direct_protocol(node.protocol)):
        binding = replace(binding, band_entries=tuple(
            entry for entry in binding.band_entries
            if not entry.band.value.startswith("P18_hccl_collective_band.d2d_intra_node.")
        ))
    elif (
        arch == "A5"
        and binding.mode != "disabled"
        and primitive_table.present
        and node is not None
        and is_ub_direct_protocol(node.protocol)
    ):
        sync_ns = p19_status_sync_ns(primitive_table.value)
        if sync_ns is not None:
            merged_p19 = {entry.band.value: entry.value for entry in binding.band_entries}
            merged_p19["P19_direct_peer_window.d2d_intra_node.status_sync_ns.p50"] = sync_ns
            binding = replace(
                binding,
                band_entries=tuple(
                    PrimitiveBandEntry(ResourceKey(name), val) for name, val in sorted(merged_p19.items())
                ),
            )
    links = tuple(LinkCalibrationOverlay.from_fabric_tier(tier) for tier in fabric.tiers)
    warnings = custody.value.warnings if custody.present else ()
    if analytical:
        warnings += (f"analytical_primitive_transfer:{parent_sku}:{sku}",)
    if arch == "A5" and (runtime.hccl_intra_roce_enable or runtime.hccl_intra_pcie_enable):
        warnings += ("legacy_hccl_intra_override_ignored_on_a5",)
    elif runtime.hccl_intra_pcie_enable and not runtime.hccl_intra_roce_enable:
        warnings += ("hccl_intra_pcie_uses_declared_node_fabric",)
    sealed = binding.mode == "sealed_overlay"
    receipt = CalibrationReceipt(
        custody.present, custody.value.bundle_sha256 if custody.present else None, sealed,
        primitive_table.value.envelope_sha256 if sealed else None,
        tuple(link.fabric_tier for link in links if link.provenance == "live_hccl_fit"),
        driver_version or None, warnings,
    )
    active_table = primitive_table if binding.mode != "disabled" else Slot()
    rate_overlay, tilelang = _template_calibration(
        active_table, datapath, binding, clock,
        hbm_rate_ratio=hbm_rate_ratio if use_parent_table else 1.0, l2_rate_ratio=l2_rate_ratio,
    )
    aicpu_count = _profile_number(_profile_record(_registered_profile(parent_sku), "device"), "aicpu_count")
    ramps = _routing_dma_ramps(active_table.value) if binding.mode == "bundled" and active_table.present else ((), ())
    return ResolvedHardwareEnv(
        canonical_sku=sku if sku in ANALYTICAL_TRANSFER_SOURCES else parent_sku,
        arch_preset=str(datapath.arch_id), aicpu_count=aicpu_count, routing_dma_ramps=ramps,
        soc_arch=arch,
        die_count_per_node=machine.physical_ranks_per_node,
        installed_hbm_bytes=die.memory_bytes,
        usable_hbm_ratio=hbm_ratio,
        cube_peak_entries=tuple(DTypePeakEntry(ResourceKey(dtype), peak * ratio / _FLOPS_PER_TFLOP)
                                for dtype, peak in sorted(machine.compute_peaks)),
        vector_peak_entries=tuple(DTypePeakEntry(ResourceKey(dtype), peak)
                                  for dtype, peak in _vector_peaks(die, parent_sku, ratio, active_table)),
        hbm_peak_gbps=physical_hbm_peak_bytes_per_s(machine) / _BYTES_PER_GB,
        links=links,
        primitive_binding=binding,
        microarch=Slot.of(_microarch(die, datapath, clock, ratio)),
        fabric=Slot.of(fabric), runtime_env=Slot.of(runtime), calibration_receipt=Slot.of(receipt), observed_clock=clock,
        rate_overlay=rate_overlay, tilelang_calibration=tilelang,
    )
