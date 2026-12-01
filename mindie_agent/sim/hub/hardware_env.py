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
from typing import Literal, cast, get_args

from mindie_agent.contracts.calibration_custody import (
    CalibrationBundleCustody,
    CalibrationReceipt,
    assert_no_blackbox_luts,
    check_driver_quarantine,
    verify_calibration_bundle,
)
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.sim.backends.ascend import (
    DERIVED_ASCEND_SKUS,
    ascend_ranks_per_node,
    resolve_ascend_sku,
)
from mindie_agent.sim.backends.ascend import (
    profiles as ascend_profiles,
)
from mindie_agent.sim.custom_hardware import parse_hardware
from mindie_agent.sim.hardware_derivation import derive_hardware_sku, physical_hbm_peak_bytes_per_s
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
from mindie_agent.sim.ir.leaf_program import ComputePrecision
from mindie_agent.sim.primitives.loader import (
    PrimitiveMode,
    VerifiedCalibrationBundle,
    bind_loaded_primitive_table,
    bind_primitive_table,
    load_primitives,
    resolve_sim_rate_overlay,
)
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.primitives.tilelang import TILELANG_DEFAULT_ARCH_PRESET, _project_tilelang
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, _positive_float
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.device_input import (
    DEFAULT_HBM_BURST_GRANULE_BYTES,
    DEFAULT_L2_SECTOR_BYTES,
)
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.hardware_links import GBPS_TO_BYTES_PER_MS

_FLOPS_PER_TFLOP = 1e12
_BYTES_PER_GB = 1e9
_US_PER_MS = 1000.0
_PRECISIONS = frozenset(get_args(ComputePrecision))
_OBSERVATION_SCHEMAS = frozenset({"mindie-bench-observation/1", "mindie-bench-observation/2"})
_TIER_SCOPES = {
    "d2d_intra_package": "package", "d2d_intra_4p": "node", "d2d_intra_8p": "node",
    "d2d_intra_node": "node", "d2d_superpod": "cross_node", "d2d_inter_node": "cross_node",
    "d2d_inter_pod": "cross_node", "host_h2d": "host", "host_d2h": "host",
}
_CLOCK_BOUND_PIPES = frozenset({"cube", "vector", "simt", "mte1", "mte2_aic", "mte2_aiv", "mte3", "fixpipe"})
_MHZ_TO_HZ = 1e6


def _positive_duration(value: object, *, scale: float = 1.0) -> float | None:
    if not isinstance(value, (float, int)) or isinstance(value, bool):
        return None
    try:
        converted = value * scale
    except OverflowError:
        return None
    return converted if isfinite(converted) and converted > 0 else None


def normalize_l0_duration_us(
    row: Mapping[str, object], *, boundary: str = "device_kernel", timing_mode: str | None = None,
) -> float | None:
    """Read a qualified device observation at the requested timing boundary in µs."""
    if row.get("schema") not in _OBSERVATION_SCHEMAS:
        return None
    mode = row.get("timing_mode")
    if (row.get("qualified") is not True or row.get("validated", True) is not True
            or row.get("record_type", "observation") != "observation"
            or row.get("status", "ok") != "ok" or row.get("boundary") != boundary
            or not isinstance(mode, str) or not mode or mode == "host_fallback"
            or (timing_mode is not None and mode != timing_mode)):
        return None
    duration_us = row.get("duration_us")
    if duration_us is not None:
        return _positive_duration(duration_us)
    return _positive_duration(row.get("duration_ms"), scale=_US_PER_MS)


def _ascend_hardware(sku_or_alias: str, topology_preset: str | None) -> Hardware:
    sku, alias_preset = resolve_ascend_sku(sku_or_alias)
    preset = topology_preset or alias_preset
    derivation = DERIVED_ASCEND_SKUS.get(sku)
    base = derivation["base"] if derivation else sku
    declaration = {
        "backend": "ascend", "sku": base,
        "num_devices": ascend_ranks_per_node(base, preset),
        "topology_preset": preset,
    }
    hardware = parse_hardware(declaration)
    if derivation:
        return derive_hardware_sku(
            hardware, sku=sku, aic_count=derivation["aic_count"], memory_bytes=derivation["memory_bytes"],
        )
    return hardware


def _canonical_fabric_tier(name: str) -> str:
    label = name.lower().replace("-", "_")
    if label in _TIER_SCOPES:
        return label
    if label in ("h2d", "d2h", "pcie_h2d", "pcie_d2h"):
        return f"host_{label.removeprefix('pcie_')}"
    if label == "hccs" or label.startswith("a2_hccs_"):
        return "d2d_intra_node"
    if label == "roce":
        return "d2d_inter_node"
    label = f"d2d_{label.removeprefix('d2d_')}"
    for tier in _TIER_SCOPES:
        if label == tier or label.startswith((f"{tier}_", f"{tier}.")):
            return tier
    return name


def _base_fabric(hardware: Hardware) -> CommFabricTopology:
    width = hardware.physical_ranks_per_node
    options = dict(hardware.topology_options)
    superpod = options.get("superpod_size")
    domains = {"d2d_intra_package": hardware.dies_per_package, "d2d_intra_4p": 4,
               "d2d_intra_8p": 8, "d2d_superpod": superpod or width}
    channels = {_canonical_fabric_tier(name): dict(entries) for name, entries in hardware.transfer_channels}
    links = defaultdict(list)
    for link in hardware.links:
        links[_canonical_fabric_tier(link.channel)].append(link)
    if superpod and (inter_node := channels.get("d2d_inter_node")) and inter_node.get("transport_mode") in {
        "optical_hccs", "ub_optical",
    }:
        channels["d2d_superpod"] = channels.pop("d2d_inter_node")
        links["d2d_superpod"].extend(links.pop("d2d_inter_node", ()))
    if options.get("inter_pod_bw_gbps") is not None:
        channels.setdefault("d2d_inter_pod", {
            "uni_peak_bw_gbps": options["inter_pod_bw_gbps"],
            "alpha_us": options.get("inter_pod_latency_us", 0.0), "protocol": "RoCE",
        })
    tiers = []
    for name, scope in _TIER_SCOPES.items():
        channel = channels.get(name, {})
        candidates = links[name]
        link = candidates[0] if candidates else None
        if link is None:
            peak = channel.get("uni_peak_bw_gbps") or channel.get("effective_uni_bw_gbps")
            if peak is None:
                continue
            service = channel.get("effective_uni_bw_gbps") or peak
            latency = channel.get("latency_us", channel.get("alpha_us", 0.0))
        else:
            peak = link.effective_peak_capacity_bytes_per_ms / GBPS_TO_BYTES_PER_MS
            service = link.capacity_bytes_per_ms / GBPS_TO_BYTES_PER_MS
            latency = link.latency_us
        capacity = link.switch_capacity_bytes_per_ms if link else channel.get("switch_capacity_bytes_per_ms")
        rails = max(1, len({item.rail_id for item in candidates if item.members == link.members})) if link else 1
        tiers.append(FabricTierSpec(
            tier=cast(FabricTier, name), scope=cast(Literal["package", "node", "cross_node", "host"], scope),
            protocol=(link.protocol if link else "") or channel.get("protocol", ""),
            semantics=cast(LinkSemantics, link.semantics if link else channel.get("semantics", "per_port")),
            physical_peak_gbps=peak, service_bw_gbps=service, latency_us=latency,
            switch_hops=link.switch_hops if link else channel.get("switch_hops", 0),
            switch_hop_latency_us=link.switch_hop_latency_us if link else channel.get("switch_hop_latency_us", 0.0),
            switch_capacity_gbps=capacity / GBPS_TO_BYTES_PER_MS if capacity is not None else None,
            rails=rails, domain_max_ranks=domains.get(name, width),
            node_rc_ceiling_gbps=channel.get("node_peak_bw_gbps"), usable_for_override=False,
        ))
    return CommFabricTopology(hardware.dies_per_package, width, superpod, tuple(sorted(tiers, key=lambda tier: tier.tier)))


def _fit_link_rates(profile: Mapping[str, object]) -> tuple[LinkCalibrationOverlay, ...]:
    if profile.get("usable_for_link_override") is not True or profile.get("status") != "calibrated":
        raise ModelingError("fabric_fit_unqualified")
    try:
        assert_no_blackbox_luts(profile, path="fabric_profile")
    except ValueError as exc:
        raise ModelingError(str(exc)) from exc
    samples = defaultdict(list)
    for name, tier in profile["tiers"].items():
        for row in tier["operations"].values():
            if row.get("qualified") is not True or row.get("timing_mode") in (None, "", "host_fallback"):
                raise ModelingError(f"fabric_fit_unqualified:{name}")
            beta = _positive_float(row["beta_ns_per_byte"], f"fabric_fit_beta_invalid:{name}")
            alpha = _positive_float(row["alpha_us"], f"fabric_fit_alpha_invalid:{name}", allow_zero=True)
            samples[_canonical_fabric_tier(name)].append((1.0 / beta, alpha))
    if not samples:
        raise ModelingError("fabric_fit_unqualified")
    overlays = []
    for tier, rows in samples.items():
        bandwidths, latencies = zip(*rows, strict=True)
        overlays.append(LinkCalibrationOverlay(tier, median(bandwidths), median(latencies), True, "live_hccl_fit"))
    return tuple(overlays)


def _resolve_fabric(
    hardware: Hardware, overlays: Iterable[LinkCalibrationOverlay], profile: Mapping[str, object] | None,
    runtime: RuntimeEnvSemantics,
) -> CommFabricTopology:
    fabric = _base_fabric(hardware)
    tiers = {spec.tier: spec for spec in fabric.tiers}
    for fit in (*overlays, *(_fit_link_rates(profile) if profile is not None else ())):
        tier = cast(FabricTier, _canonical_fabric_tier(fit.fabric_tier))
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
        source = "d2d_inter_node" if "d2d_inter_node" in tiers else "d2d_inter_pod"
        if source not in tiers:
            raise ModelingError(f"hccl_intra_override_missing_channel:{source}")
        node = replace(tiers[source], scope="node", domain_max_ranks=fabric.ranks_per_node,
                       node_rc_ceiling_gbps=None, bw_provenance="caller_override", usable_for_override=True)
        for tier in ("d2d_intra_4p", "d2d_intra_8p", "d2d_intra_node"):
            if tier in tiers or tier == "d2d_intra_node":
                tiers[tier] = replace(node, tier=tier)
    return replace(fabric, tiers=tuple(tiers[tier] for tier in sorted(tiers)))


def _pipe_is_clock_bound(name: str) -> bool:
    return name in _CLOCK_BOUND_PIPES or name.startswith(("ub_", "reg_", "pipe_"))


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
    binding: PrimitiveTableBinding, clock: ObservedClockSpec | None, runtime: RuntimeEnvSemantics,
) -> PrimitiveTableBinding:
    ratio = clock.ratio_vs_calibration if clock is not None else 1.0
    envelope = binding.dispatch_envelope
    if envelope is not None:
        interval = envelope.issue_interval_ms
        if runtime.task_queue_level == 1:
            interval = max(interval, envelope.host_submit_burst_ms)
        elif runtime.task_queue_level == 0:
            interval = max(interval, envelope.host_submit_ms) + envelope.aicpu_launch_floor_ms
        envelope = replace(
            envelope, task_queue_level=runtime.task_queue_level, issue_interval_ms=interval,
            aiv_min_block_floor_ms=interval,
            aiv_full_die_floor_ms=max(envelope.aiv_first_issue_ms, interval) + interval,
            aiv_barrier_ms=envelope.aiv_barrier_ms / ratio, aic_barrier_ms=envelope.aic_barrier_ms / ratio,
            paired_sync_ms=envelope.paired_sync_ms / ratio,
            clock_period_ms=1000.0 / (clock.observed_clock_mhz * _MHZ_TO_HZ) if clock else envelope.clock_period_ms,
        )
    bands = binding.bands if ratio == 1.0 else tuple(
        (key, _band_at_clock(key, value, ratio)) for key, value in binding.bands
    )
    return replace(binding, bands=bands, dispatch_envelope=envelope)


def _admit_bundle(path: str | Path) -> CalibrationBundleCustody:
    try:
        return verify_calibration_bundle(path)
    except ValueError as exc:
        raise ModelingError(str(exc)) from exc
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"calibration_bundle_member_read_failed:{exc.filename}") from exc


def _microarch(
    die: Device, datapath: DatapathCapabilitySpec, clock: ObservedClockSpec | None, ratio: float,
) -> DieMicroarchSpec:
    buffers = dict(datapath.buffers)
    hierarchy = die.physical_mechanisms.memory_hierarchy
    access = datapath.memory_access
    return DieMicroarchSpec(
        aic_count=datapath.aic_count,
        aiv_count=datapath.aiv_count,
        clock_hz=clock.observed_clock_mhz * _MHZ_TO_HZ if clock else datapath.clock_hz or 0.0,
        l1_bytes=buffers.get("l1", 0),
        l0a_bytes=buffers.get("l0a", 0),
        l0b_bytes=buffers.get("l0b", 0),
        l0c_bytes=buffers.get("l0c", 0),
        ub_bytes=buffers.get("ub", 0),
        l2_bytes=hierarchy.l2_capacity_bytes,
        l2_effective_fraction=hierarchy.l2_effective_fraction,
        l2_line_bytes=access.l2_line_bytes if access is not None else hierarchy.cache_line_bytes,
        l2_sector_bytes=access.l2_sector_bytes if access is not None else DEFAULT_L2_SECTOR_BYTES,
        hbm_read_gbps=datapath.hbm_read_bytes_per_s / _BYTES_PER_GB,
        hbm_write_gbps=datapath.hbm_write_bytes_per_s / _BYTES_PER_GB,
        hbm_rw_alpha=datapath.hbm_rw_alpha,
        has_l0c_to_ub=datapath.has_l0c_to_ub,
        has_ub_to_l1=datapath.has_ub_to_l1,
        simt_supported=datapath.simt_ub_carveout_bytes > 0,
        pipe_rates_per_s=tuple(sorted((name, rate * ratio if _pipe_is_clock_bound(name) else rate)
                                      for name, rate in die.rates)),
        service_mode_rates_per_s=tuple(sorted(
            (name, rate * ratio if _pipe_is_clock_bound(pipe) and not name.endswith("_dram") else rate)
            for name, (pipe, rate) in die.service_modes
        )),
        invocation_floors_ms=tuple(sorted((name, timing.minimum_ms) for name, timing in die.kernel_invocations)),
        nominal_clock_hz=clock.nominal_clock_mhz * _MHZ_TO_HZ if clock else datapath.clock_hz or 0.0,
        hbm_burst_granule_bytes=access.hbm_burst_granule_bytes if access else DEFAULT_HBM_BURST_GRANULE_BYTES,
        simt_ub_carveout_bytes=datapath.simt_ub_carveout_bytes,
        native_matrix_dtypes=frozenset(dtype for mode in die.compute_arch.native_modes
                                       if mode.kind == "matrix" for dtype in mode.operands),
        compute_peak_aliases=datapath.compute_peak_aliases,
    )


def _vector_peaks(die: Device, sku: str, ratio: float) -> tuple[tuple[str, float], ...]:
    peaks = {"vector": die.total_rate("vector")}
    base_sku = DERIVED_ASCEND_SKUS.get(sku, {}).get("base", sku)
    profile = ascend_profiles().get(base_sku)
    declaration = profile["source"].get("declaration", {}) if profile else {}
    nominal = declaration.get("vector_fp32_lane_ops_per_s_per_die")
    if nominal:
        for dtype in _PRECISIONS:
            rate = declaration.get(f"vector_{dtype}_lane_ops_per_s_per_die")
            if rate:
                peaks[dtype] = rate * peaks["vector"] / nominal
    for resource, rate in die.rates:
        prefix, _, suffix = resource.replace(":", "_", 1).partition("_")
        if prefix == "vector" and suffix:
            dtype = canonical_format(suffix)
            if dtype in _PRECISIONS:
                peaks[dtype] = rate
    return tuple(sorted((dtype, peak * ratio / _FLOPS_PER_TFLOP) for dtype, peak in peaks.items()))


def _template_calibration(table, datapath, binding):
    if table is None or binding.mode == "disabled":
        return None, None
    tilelang = (_project_tilelang(table) if table.arch_preset == TILELANG_DEFAULT_ARCH_PRESET
                and table.sku == "Ascend950DT_9582" else None)
    return resolve_sim_rate_overlay(table, datapath), tilelang


def resolve_runtime_env_semantics(runtime: Software, arch: str) -> RuntimeEnvSemantics:
    """Bind the launch declaration and the stack's recommended environment."""
    metadata = dict(runtime.metadata)
    stack_env = dict(metadata.get("va_env") or {})
    declared = {**metadata, **dict(metadata.get("env_vars") or {}), **dict(metadata.get("runtime_env") or {})}
    env = {**stack_env, **declared}

    def value(name, field, default=None):
        return declared.get(name, declared.get(field, stack_env.get(name, default)))

    expansion = str(value("HCCL_OP_EXPANSION_MODE", "hccl_op_expansion_mode",
                          "CCU_SCHED" if arch == "A5" else "AIV")).strip().upper()
    if expansion not in get_args(HcclOpExpansionMode):
        raise ModelingError(f"hccl_op_expansion_mode_invalid:{expansion}")
    origin = "arch_default"
    if "HCCL_OP_EXPANSION_MODE" in declared or "hccl_op_expansion_mode" in declared:
        origin = "env_explicit"
    elif "HCCL_OP_EXPANSION_MODE" in stack_env:
        origin = "stack_policy"
    queue = int(value("TASK_QUEUE_ENABLE", "task_queue_level", 2))
    if queue not in (0, 1, 2):
        raise ModelingError(f"task_queue_level_invalid:{queue}")
    ep = value("HCCL_BUFFSIZE_EP", "hccl_buffsize_ep_mib")
    algorithms = str(env.get("HCCL_ALGO") or "").replace(",", ";")
    overrides = tuple(sorted((name.strip().lower(), algo.strip().lower())
                             for entry in algorithms.split(";") if ":" in entry
                             for name, algo in (entry.split(":", 1),)))
    allocator = dict(entry.split(":", 1) for entry in str(env.get("PYTORCH_NPU_ALLOC_CONF") or "").split(",")
                     if ":" in entry)
    split = allocator.get("max_split_size_mb")
    threshold = allocator.get("garbage_collection_threshold")
    return RuntimeEnvSemantics(
        parse_cann_version(str(env.get("cann_version") or "9.3")),
        hccl_op_expansion_mode=expansion, hccl_op_expansion_origin=origin,
        hccl_buffsize_mib=int(value("HCCL_BUFFSIZE", "hccl_buffsize_mib", 512)),
        hccl_buffsize_ep_mib=int(ep) if ep is not None else None,
        hccl_intra_roce_enable=str(value("HCCL_INTRA_ROCE_ENABLE", "hccl_intra_roce_enable", False)).lower()
        in {"1", "true"},
        hccl_intra_pcie_enable=str(value("HCCL_INTRA_PCIE_ENABLE", "hccl_intra_pcie_enable", False)).lower()
        in {"1", "true"},
        hccl_algo_overrides=overrides or tuple(sorted(dict(env.get("hccl_algo_overrides") or ()).items())),
        task_queue_level=queue,
        allocator_conf=AllocatorConfSemantics(
            allocator.get("expandable_segments", "True").strip().lower() in {"1", "true"},
            int(split) if split is not None else None,
            float(threshold) if threshold is not None else None,
        ),
        pp_layer_partition=runtime.pp_layer_partition or None,
    )


def resolve_hardware_env(
    hardware: str | Hardware, *, topology_preset: str | None = None, usable_hbm_ratio: float = 1.0,
    mode: PrimitiveMode | None = None, primitives_overlay_dir: str | Path | None = None,
    primitive_table: PrimitiveTable | None = None,
    calibration_bundle: str | Path | None = None,
    link_overlays: Iterable[LinkCalibrationOverlay] = (),
    fabric_profile: Mapping[str, object] | None = None,
    runtime_env: RuntimeEnvSemantics | None = None,
    observed_aicore_freq_mhz: float | None = None,
    driver_version: str | None = None,
) -> ResolvedHardwareEnv:
    """Build an immutable environment from a SKU alias or homogeneous Ascend hardware.

    A staged directory selects sealed primitives unless the caller explicitly
    disables them.
    """
    machine = _ascend_hardware(hardware, topology_preset) if isinstance(hardware, str) else hardware
    sku = machine.sku
    arch = machine.arch_family
    if arch not in ("A2", "A3", "A5") or not sku or not machine.dies or not machine.homogeneous:
        raise ModelingError(f"hardware_env_requires_homogeneous_ascend:{sku}:{arch}")
    hbm_ratio = _positive_float(usable_hbm_ratio, "hardware_env_hbm_ratio_invalid")
    if hbm_ratio > 1.0:
        raise ModelingError("hardware_env_hbm_ratio_invalid")
    runtime = runtime_env or RuntimeEnvSemantics(
        parse_cann_version("9.3"), hccl_op_expansion_mode="CCU_SCHED" if arch == "A5" else "AIV",
    )
    custody = _admit_bundle(calibration_bundle) if calibration_bundle is not None else None
    bundle = None
    if custody is not None:
        if custody.sku_id != sku:
            raise ModelingError(f"calibration_bundle_sku_mismatch:{custody.sku_id}:{sku}")
        if custody.soc_arch != arch:
            raise ModelingError(f"calibration_bundle_soc_arch_mismatch:{sku}:{custody.soc_arch}")
        bundle = VerifiedCalibrationBundle(
            Path(calibration_bundle).resolve().parent, custody.sku_id, custody.bundle_sha256,
            tuple((member.relative_path, member.sha256) for member in custody.verified_members),
            custody.primitives_overlay_dir, custody.fabric_profile_path,
        )
        if primitives_overlay_dir is None:
            primitives_overlay_dir = custody.primitives_overlay_dir
        if fabric_profile is None:
            fabric_profile = bundle.read_fabric_profile()
    if mode is None:
        mode = "sealed_overlay" if primitives_overlay_dir is not None else "bundled"
    link_overlays = tuple(link_overlays)
    if mode == "sealed_overlay" or primitive_table is not None or fabric_profile is not None or link_overlays:
        try:
            check_driver_quarantine(arch, driver_version)
        except ValueError as exc:
            raise ModelingError(str(exc)) from exc
    die = machine.dies[0]
    datapath = datapath_for_die(die)
    if primitive_table is None or mode == "disabled":
        binding = bind_primitive_table(
            sku, mode=mode, primitives_overlay_dir=primitives_overlay_dir,
            bundle=bundle if mode == "sealed_overlay" else None, datapath=datapath,
        )
        if binding.mode != "disabled":
            directory = Path(primitives_overlay_dir) if binding.mode == "sealed_overlay" else None
            primitive_table = load_primitives(sku, primitives_dir=directory)
            member_hashes = dict(binding.verified_member_hashes)
            for name, digest in primitive_table.source.member_hashes:
                member = (directory / name).resolve().relative_to(bundle.root).as_posix() if bundle and directory else name
                if member_hashes.get(member) != digest:
                    raise ModelingError(f"primitive_member_sha256_mismatch:{name}")
    else:
        binding = bind_loaded_primitive_table(sku, primitive_table, datapath)
    nominal = (datapath.clock_hz or 0.0) / _MHZ_TO_HZ
    if die.observed_aicore_freq_mhz is not None:
        registered = ascend_profiles().get(DERIVED_ASCEND_SKUS.get(sku, {}).get("base", sku))
        if registered is not None:
            nominal = registered["source"]["declaration"]["configured_clock_mhz"]
    materialized = die.observed_aicore_freq_mhz or nominal
    requested_clock = observed_aicore_freq_mhz if observed_aicore_freq_mhz is not None else materialized
    clock = None
    if nominal or observed_aicore_freq_mhz is not None:
        calibrated = primitive_table.provenance.silicon_fingerprint.calibration_clock_mhz if (
            primitive_table is not None and binding.mode != "disabled"
        ) else None
        clock = ObservedClockSpec(
            nominal, calibrated or round(nominal), requested_clock,
            "caller_override" if observed_aicore_freq_mhz is not None else
            "measured_probe" if die.observed_aicore_freq_mhz is not None else "nominal",
        )
    ratio = clock.observed_clock_mhz / materialized if clock is not None else 1.0
    binding = _resolve_dispatch(binding, clock, runtime)
    fabric = _resolve_fabric(machine, link_overlays, fabric_profile, runtime)
    links = tuple(LinkCalibrationOverlay.from_fabric_tier(tier) for tier in fabric.tiers)
    warnings = custody.warnings if custody else ()
    if arch == "A5" and (runtime.hccl_intra_roce_enable or runtime.hccl_intra_pcie_enable):
        warnings += ("legacy_hccl_intra_override_ignored_on_a5",)
    elif runtime.hccl_intra_pcie_enable and not runtime.hccl_intra_roce_enable:
        warnings += ("hccl_intra_pcie_uses_declared_node_fabric",)
    sealed = binding.mode == "sealed_overlay"
    receipt = CalibrationReceipt(
        custody is not None, custody.bundle_sha256 if custody else None, sealed,
        primitive_table.envelope_sha256 if sealed else None,
        tuple(link.fabric_tier for link in links if link.provenance == "live_hccl_fit"),
        (custody.driver_version or driver_version) if custody else driver_version, warnings,
    )
    rate_overlay, tilelang = _template_calibration(primitive_table, datapath, binding)
    return ResolvedHardwareEnv(
        canonical_sku=sku,
        soc_arch=arch,
        die_count_per_node=machine.physical_ranks_per_node,
        installed_hbm_bytes=die.memory_bytes,
        usable_hbm_ratio=hbm_ratio,
        cube_peaks_tflops=tuple(sorted((dtype, peak * ratio / _FLOPS_PER_TFLOP) for dtype, peak in machine.compute_peaks)),
        vector_peaks_tflops=_vector_peaks(die, sku, ratio),
        hbm_peak_gbps=physical_hbm_peak_bytes_per_s(machine) / _BYTES_PER_GB,
        links=links,
        primitive_binding=binding,
        microarch=_microarch(die, datapath, clock, ratio),
        fabric=fabric, runtime_env=runtime, calibration_receipt=receipt, observed_clock=clock,
        rate_overlay=rate_overlay, tilelang_calibration=tilelang,
    )
