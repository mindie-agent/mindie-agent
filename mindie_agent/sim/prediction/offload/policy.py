# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Policy validation, SKU host-DMA rate binding, and offload resources.

[Role] Validate offload policies without guessed external SSD or flat host-DDR
  defaults, bind per-SKU calibrated L0 ``P20`` / hardware PCIe & DDR rates,
  and submit shared FIFO transfer work on the causal engine.
[Invariants] The scheduler's Memory owns placement when available. External SSD
  offload fails closed with ``missing_required_scenario_fields:ssd_bw_gbps`` if
  the caller omits ``ssd_bw_gbps``. Host DDR/PCIe rates derive strictly from
  explicit declarations, calibrated L0 ``P20_host_dma_sync``, or registered SKU
  ``transfer_channels`` (zero flat ``32 GB/s`` or ``200 GB/s`` fallbacks).
[Timeouts & Locks] In-memory policy/primitive lookup and event submission. No
  network, device context, waits, or locks.
[Side-Effect Policy] Caches read-only L0 primitive lookups and execution Memory;
  submits transfer events on the caller's Engine.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol, TypeAlias, runtime_checkable

from mindie_agent.sim.catalog.hardware_family import (
    resolve_sku_host_dma_rates as resolve_sku_host_dma_rates,
)
from mindie_agent.sim.ir.bindings import HBM, HOST_DRAM, SSD_NVME, StoragePoolId
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.ir.window_lag import (
    BounceBufferLease,
    LinkEngineKind,
    MemoryPoolTier,
    OneHopDirectDma,
    PcieRootComplexPort,
    PhysicalTransferRefinement,
    TwoHopHostStaged,
)
from mindie_agent.sim.prediction.capacity import Memory, MemoryPolicy
from mindie_agent.sim.prediction.collectives.ports import (
    VALID_HOST_DIRECTIONS,
    host_dma_resources_for_dies,
    host_transfer_demand,
)
from mindie_agent.sim.prediction.runtime.contracts import Event
from mindie_agent.sim.prediction.runtime.engine_types import (
    Allocation,
    Resource,
    TaskSubmissionFields,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.json_wire import JsonValue, PlainJsonValue
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.runtime_contracts import RuntimeOffloadSpec
from mindie_agent.sim.schema.scenario_contracts import missing_scenario_error

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.runtime.engine import Engine

_BOUNCE_ALIGNMENT = 4096
_DEFAULT_BOUNCE_SLOT_BYTES = 2 ** 21
_DEFAULT_BOUNCE_LEASE = BounceBufferLease(
    MemoryPoolTier.HOST_DRAM, 1, _DEFAULT_BOUNCE_SLOT_BYTES, Slot.of(HOST_DRAM),
)


class _OffloadExecution(Protocol):
    @property
    def case(self) -> CaseSpec: ...
    @property
    def namespace(self) -> str: ...
    @property
    def engine(self) -> Engine: ...
    @property
    def offload_policy(self) -> OffloadPolicy | None: ...
    @property
    def stage_dies(self) -> Mapping[tuple[int, int], tuple[Device, ...]]: ...
    @property
    def stage_names(self) -> Mapping[tuple[int, int], Mapping[str, str]]: ...


_DEFAULT_DDR_BANDWIDTH_UTILIZATION = 0.70
_DEFAULT_DDR_LATENCY_US = 5.0
_DEFAULT_SSD_BANDWIDTH_UTILIZATION = 0.70
_DEFAULT_SSD_LATENCY_US = 80.0
_PREFETCH_VERSIONS = ("v1", "v2", "v3", "v4")
BYTES_PER_MS_PER_GBPS = 1_000_000.0
NS_PER_US = 1000.0
_SWAP_BLOCKS_BATCH_ABI = "_C_ascend.swap_blocks_batch"
_NO_TRANSFER_METADATA = TaskSubmissionFields({})


@dataclass(frozen=True, slots=True)
class OffloadPolicy:
    """Validated host-DDR/SSD offload and prefetch policy (zero guessed SSD/DDR BW)."""

    expert_offload_enabled: bool = False
    force_expert_offload: bool = False
    expert_ddr_ratio: float = 0.0
    ddr_bw_gbps: float | None = None
    ddr_bw_util: float = _DEFAULT_DDR_BANDWIDTH_UTILIZATION
    ddr_latency_us: float = _DEFAULT_DDR_LATENCY_US
    ssd_bw_gbps: float | None = None
    ssd_bw_util: float = _DEFAULT_SSD_BANDWIDTH_UTILIZATION
    ssd_latency_us: float = _DEFAULT_SSD_LATENCY_US
    kvc_ddr_ratio: float = 0.0
    kvc_ssd_ratio: float = 0.0
    kvc_prefetch_version: str = "v3"
    mtp_ffn_hit_rate: float = 0.0
    mtp_kvc_hit_rate: float = 0.0
    ddr_h2d_bw_gbps: float | None = None
    ddr_d2h_bw_gbps: float | None = None
    ddr_h2d_bw_util: float | None = None
    ddr_d2h_bw_util: float | None = None
    ddr_h2d_latency_us: float | None = None
    ddr_d2h_latency_us: float | None = None

    bounce_buffer_leases: tuple[BounceBufferLease, ...] = ()
    kv_block_size: int = 1

    def __post_init__(self) -> None:
        for name, flag in (
            ("expert_offload_enabled", self.expert_offload_enabled),
            ("force_expert_offload", self.force_expert_offload),
        ):
            _boolean(name, flag)
        for name, ratio in (
            ("expert_ddr_ratio", self.expert_ddr_ratio),
            ("kvc_ddr_ratio", self.kvc_ddr_ratio),
            ("kvc_ssd_ratio", self.kvc_ssd_ratio),
            ("mtp_ffn_hit_rate", self.mtp_ffn_hit_rate),
            ("mtp_kvc_hit_rate", self.mtp_kvc_hit_rate),
        ):
            _ratio(name, ratio)
        for name, utilization in (
            ("ddr_bw_util", self.ddr_bw_util),
            ("ssd_bw_util", self.ssd_bw_util),
        ):
            _utilization(name, utilization)
        for name, direction_utilization in (
            ("ddr_h2d_bw_util", self.ddr_h2d_bw_util),
            ("ddr_d2h_bw_util", self.ddr_d2h_bw_util),
        ):
            if direction_utilization is not None:
                _utilization(name, direction_utilization)
        for name, bandwidth in (
            ("ddr_bw_gbps", self.ddr_bw_gbps),
            ("ssd_bw_gbps", self.ssd_bw_gbps),
            ("ddr_h2d_bw_gbps", self.ddr_h2d_bw_gbps),
            ("ddr_d2h_bw_gbps", self.ddr_d2h_bw_gbps),
        ):
            if bandwidth is not None:
                _positive(name, bandwidth)
        for name, latency in (
            ("ddr_latency_us", self.ddr_latency_us),
            ("ssd_latency_us", self.ssd_latency_us),
        ):
            _nonnegative(name, latency)
        for name, direction_latency in (
            ("ddr_h2d_latency_us", self.ddr_h2d_latency_us),
            ("ddr_d2h_latency_us", self.ddr_d2h_latency_us),
        ):
            if direction_latency is not None:
                _nonnegative(name, direction_latency)
        if self.kv_block_size < 1:
            raise ValueError("offload_policy_kv_block_size_invalid")
        if self.kvc_prefetch_version not in _PREFETCH_VERSIONS:
            raise ValueError(f"offload_policy_invalid_prefetch_version:{self.kvc_prefetch_version}")
        if self.kvc_ddr_ratio + self.kvc_ssd_ratio > 1.0 + 1e-12:
            raise ValueError("offload_policy_kvc_ratios_exceed_unity")
        if self.kvc_ssd_ratio > 0.0 and self.ssd_bw_gbps is None:
            raise missing_scenario_error(("ssd_bw_gbps",))

    def ddr_bandwidth_gbps(self, direction: str) -> float | None:
        """Resolved DDR bandwidth (GB/s) for one host DMA direction."""
        if direction not in VALID_HOST_DIRECTIONS:
            raise ModelingError(f"host_transfer_direction_invalid:{direction}")
        specific = self.ddr_h2d_bw_gbps if direction == "h2d" else self.ddr_d2h_bw_gbps
        return self.ddr_bw_gbps if specific is None else specific

    def ddr_effective_rate_bytes_per_ms(self, direction: str) -> float | None:
        """Resolved effective DDR transfer rate (bytes/ms) for one direction."""
        bw = self.ddr_bandwidth_gbps(direction)
        if bw is None:
            return None
        specific_util = self.ddr_h2d_bw_util if direction == "h2d" else self.ddr_d2h_bw_util
        util = self.ddr_bw_util if specific_util is None else specific_util
        return float(bw) * float(util) * BYTES_PER_MS_PER_GBPS

    def ddr_startup_latency_us(self, direction: str) -> float:
        """Resolved DDR startup latency (us) for one host DMA direction."""
        if direction not in VALID_HOST_DIRECTIONS:
            raise ModelingError(f"host_transfer_direction_invalid:{direction}")
        specific = self.ddr_h2d_latency_us if direction == "h2d" else self.ddr_d2h_latency_us
        return float(self.ddr_latency_us if specific is None else specific)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, PlainJsonValue] | OffloadPolicy | None = None) -> OffloadPolicy:
        """Decode the existing wire policy fields before selecting physical resources."""
        if mapping is None:
            return cls()
        if isinstance(mapping, OffloadPolicy):
            return mapping
        defaults = cls()
        unknown = mapping.keys() - _WIRE_POLICY_FIELDS
        if unknown:
            raise ValueError("offload_policy_unknown_fields:" + ",".join(sorted(unknown)))

        def number(name: str) -> float | None:
            value = mapping.get(name)
            return None if value is None else _numeric(name, value)

        return cls(
            expert_offload_enabled=_boolean("expert_offload_enabled", mapping.get("expert_offload_enabled", defaults.expert_offload_enabled)),
            force_expert_offload=_boolean("force_expert_offload", mapping.get("force_expert_offload", defaults.force_expert_offload)),
            expert_ddr_ratio=_ratio("expert_ddr_ratio", mapping.get("expert_ddr_ratio", defaults.expert_ddr_ratio)),
            ddr_bw_gbps=number("ddr_bw_gbps"),
            ddr_bw_util=_utilization("ddr_bw_util", mapping.get("ddr_bw_util", defaults.ddr_bw_util)),
            ddr_latency_us=_nonnegative("ddr_latency_us", mapping.get("ddr_latency_us", defaults.ddr_latency_us)),
            ssd_bw_gbps=number("ssd_bw_gbps"),
            ssd_bw_util=_utilization("ssd_bw_util", mapping.get("ssd_bw_util", defaults.ssd_bw_util)),
            ssd_latency_us=_nonnegative("ssd_latency_us", mapping.get("ssd_latency_us", defaults.ssd_latency_us)),
            kvc_ddr_ratio=_ratio("kvc_ddr_ratio", mapping.get("kvc_ddr_ratio", defaults.kvc_ddr_ratio)),
            kvc_ssd_ratio=_ratio("kvc_ssd_ratio", mapping.get("kvc_ssd_ratio", defaults.kvc_ssd_ratio)),
            kvc_prefetch_version=_text("kvc_prefetch_version", mapping.get("kvc_prefetch_version", defaults.kvc_prefetch_version)),
            mtp_ffn_hit_rate=_ratio("mtp_ffn_hit_rate", mapping.get("mtp_ffn_hit_rate", defaults.mtp_ffn_hit_rate)),
            mtp_kvc_hit_rate=_ratio("mtp_kvc_hit_rate", mapping.get("mtp_kvc_hit_rate", defaults.mtp_kvc_hit_rate)),
            ddr_h2d_bw_gbps=number("ddr_h2d_bw_gbps"),
            ddr_d2h_bw_gbps=number("ddr_d2h_bw_gbps"),
            ddr_h2d_bw_util=number("ddr_h2d_bw_util"),
            ddr_d2h_bw_util=number("ddr_d2h_bw_util"),
            ddr_h2d_latency_us=number("ddr_h2d_latency_us"),
            ddr_d2h_latency_us=number("ddr_d2h_latency_us"),
        )


def _boolean(name: str, value: PlainJsonValue) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"offload_policy_boolean_required:{name}")
    return value


def _text(name: str, value: PlainJsonValue) -> str:
    if not isinstance(value, str):
        raise ValueError(f"offload_policy_text_required:{name}")
    return value


def _numeric(name: str, value: PlainJsonValue) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"offload_policy_invalid_number:{name}:{value}")
    return float(value)


_WIRE_POLICY_FIELDS = frozenset({
    "expert_offload_enabled", "force_expert_offload", "expert_ddr_ratio",
    "ddr_bw_gbps", "ddr_bw_util", "ddr_latency_us",
    "ssd_bw_gbps", "ssd_bw_util", "ssd_latency_us",
    "kvc_ddr_ratio", "kvc_ssd_ratio", "kvc_prefetch_version",
    "mtp_ffn_hit_rate", "mtp_kvc_hit_rate", "ddr_h2d_bw_gbps",
    "ddr_d2h_bw_gbps", "ddr_h2d_bw_util", "ddr_d2h_bw_util",
    "ddr_h2d_latency_us", "ddr_d2h_latency_us",
})


def _ratio(name: str, value: PlainJsonValue) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"offload_policy_invalid_ratio:{name}:{value}")
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"offload_policy_invalid_ratio:{name}:{value}")
    return result


def _positive(name: str, value: PlainJsonValue) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or float(value) <= 0.0:
        raise ValueError(f"offload_policy_must_be_positive:{name}:{value}")
    return float(value)


def _utilization(name: str, value: PlainJsonValue) -> float:
    result = _positive(name, value)
    if result > 1.0:
        raise ValueError(f"offload_policy_invalid_utilization:{name}:{value}")
    return result


def _nonnegative(name: str, value: PlainJsonValue) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or float(value) < 0.0:
        raise ValueError(f"offload_policy_must_be_nonnegative:{name}:{value}")
    return float(value)


def _resolve_policy(policy: OffloadPolicy | Mapping[str, PlainJsonValue] | None) -> OffloadPolicy:
    if policy is None:
        return OffloadPolicy()
    if isinstance(policy, OffloadPolicy):
        return policy
    return OffloadPolicy.from_mapping(policy)


def _hardware_number(rows: Mapping[str, JsonValue], name: str) -> float | None:
    value = rows.get(name)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _offload_spec_fields(spec: RuntimeOffloadSpec) -> dict[str, PlainJsonValue]:
    fields: dict[str, PlainJsonValue] = {
        "expert_offload_enabled": spec.expert_offload_enabled,
        "force_expert_offload": spec.force_expert_offload,
        "expert_ddr_ratio": spec.expert_ddr_ratio,
        "kvc_ddr_ratio": spec.kvc_ddr_ratio,
        "kvc_ssd_ratio": spec.kvc_ssd_ratio,
        "mtp_ffn_hit_rate": spec.mtp_ffn_hit_rate,
        "mtp_kvc_hit_rate": spec.mtp_kvc_hit_rate,
    }
    if spec.kvc_prefetch_version:
        fields["kvc_prefetch_version"] = spec.kvc_prefetch_version
    for name, slot in (
        ("ddr_bw_gbps", spec.ddr_bw_gbps),
        ("ddr_bw_util", spec.ddr_bw_util),
        ("ddr_latency_us", spec.ddr_latency_us),
        ("ssd_bw_gbps", spec.ssd_bw_gbps),
        ("ssd_bw_util", spec.ssd_bw_util),
        ("ssd_latency_us", spec.ssd_latency_us),
        ("ddr_h2d_bw_gbps", spec.ddr_h2d_bw_gbps),
        ("ddr_d2h_bw_gbps", spec.ddr_d2h_bw_gbps),
        ("ddr_h2d_bw_util", spec.ddr_h2d_bw_util),
        ("ddr_d2h_bw_util", spec.ddr_d2h_bw_util),
        ("ddr_h2d_latency_us", spec.ddr_h2d_latency_us),
        ("ddr_d2h_latency_us", spec.ddr_d2h_latency_us),
    ):
        if slot.present:
            fields[name] = slot.value
    return fields


def resolve_case_offload_policy(case: CaseSpec, memory_policy: MemoryPolicy | None = None) -> OffloadPolicy | None:
    """Resolve active offload policy bound to the SKU's calibrated PCIe/DDR rates."""
    offload_slot = case.runtime.execution_overrides.offload
    merged: dict[str, PlainJsonValue] = (
        _offload_spec_fields(offload_slot.value) if offload_slot.present else {}
    )
    overrides = (
        ("expert_ddr_ratio", memory_policy.expert_ddr_ratio if memory_policy is not None else None),
        ("kvc_ddr_ratio", memory_policy.kvc_ddr_ratio if memory_policy is not None else None),
        ("kvc_ssd_ratio", memory_policy.kvc_ssd_ratio if memory_policy is not None else None),
    )
    for key, override in overrides:
        value = case.runtime.memory.get(key)
        if isinstance(value, (int, float)) and value:
            merged[key] = value
        if override:
            merged[key] = override
    policy = OffloadPolicy.from_mapping(merged)
    kv_offloaded = policy.kvc_ddr_ratio > 0 or policy.kvc_ssd_ratio > 0
    if not (kv_offloaded or policy.expert_ddr_ratio > 0 or policy.force_expert_offload):
        return None
    needs_h2d = policy.ddr_bandwidth_gbps("h2d") is None
    needs_d2h = kv_offloaded and policy.ddr_bandwidth_gbps("d2h") is None
    if needs_h2d or needs_d2h:
        raw_rates = resolve_sku_host_dma_rates(case.machine)
        h2d = _hardware_number(raw_rates, "ddr_effective_bw_gbps")
        d2h = _hardware_number(raw_rates, "ddr_d2h_effective_bw_gbps")
        h2d_effective = raw_rates.get("h2d_is_effective") is True
        d2h_effective = raw_rates.get("d2h_is_effective") is True
        for direction, needed, rate, other, effective in (
            ("h2d", needs_h2d, h2d, d2h, h2d_effective),
            ("d2h", needs_d2h, d2h, h2d, d2h_effective),
        ):
            if not needed:
                continue
            if rate is None or rate <= 0:
                name = f"ddr_{direction}_bw_gbps" if other is not None and other > 0 else "ddr_bw_gbps"
                raise ModelingError(f"missing_required_hardware_host_dma_rate:{name}")
            merged[f"ddr_{direction}_bw_gbps"] = rate
            if "ddr_bw_util" not in merged:
                merged.setdefault(f"ddr_{direction}_bw_util", 1.0 if effective else _DEFAULT_DDR_BANDWIDTH_UTILIZATION)
            latency = _hardware_number(raw_rates, f"{direction}_latency_us")
            if "ddr_latency_us" not in merged and latency is not None:
                merged.setdefault(f"ddr_{direction}_latency_us", latency)
        if needs_h2d and policy.ddr_h2d_bw_gbps is None and policy.ddr_d2h_bw_gbps is None:
            merged["ddr_bw_gbps"] = h2d
            if h2d_effective and (not needs_d2h or d2h_effective):
                merged.setdefault("ddr_bw_util", 1.0)
            h2d_latency = _hardware_number(raw_rates, "h2d_latency_us")
            if h2d_latency is not None:
                merged.setdefault("ddr_latency_us", h2d_latency)
        policy = OffloadPolicy.from_mapping(merged)
    return replace(
        policy, kv_block_size=case.runtime.kv_block_size,
        bounce_buffer_leases=memory_policy.bounce_buffer_leases if memory_policy is not None else (),
    )


def offload_resources(policy: OffloadPolicy | None, namespace: str, dp: int, pp: int) -> list[Resource]:
    """Build full-duplex host DDR (H2D/D2H) and SSD transfer resources for Execution."""
    if policy is None:
        return []
    h2d_needed = (
        policy.expert_ddr_ratio > 0.0
        or policy.kvc_ddr_ratio > 0.0
        or policy.force_expert_offload
    )
    d2h_needed = policy.kvc_ddr_ratio > 0.0
    h2d_rate = policy.ddr_effective_rate_bytes_per_ms("h2d")
    d2h_rate = policy.ddr_effective_rate_bytes_per_ms("d2h")
    if h2d_needed and h2d_rate is None:
        field = "ddr_h2d_bw_gbps" if d2h_rate is not None else "ddr_bw_gbps"
        raise ModelingError(f"missing_required_hardware_host_dma_rate:{field}")
    if d2h_needed and d2h_rate is None:
        field = "ddr_d2h_bw_gbps" if h2d_rate is not None else "ddr_bw_gbps"
        raise ModelingError(f"missing_required_hardware_host_dma_rate:{field}")
    if policy.kvc_ssd_ratio > 0.0 and policy.ssd_bw_gbps is None:
        raise missing_scenario_error(("ssd_bw_gbps",))
    ssd_rate = (policy.ssd_bw_gbps * policy.ssd_bw_util * BYTES_PER_MS_PER_GBPS
                if policy.ssd_bw_gbps is not None else None)
    resources: list[Resource] = []
    if ssd_rate is not None and policy.kvc_ssd_ratio > 0:
        # An explicitly configured SSD channel bounds the topology-free RC
        # and DMA rows. Production resolves endpoint DDR rates from the SKU.
        h2d_rate = h2d_rate or ssd_rate
        d2h_rate = d2h_rate or ssd_rate
    for direction, rate in (("h2d", h2d_rate), ("d2h", d2h_rate)):
        if rate is not None:
            resources.extend((
                Resource(f"{namespace}pcie_rc:{direction}", rate, "bytes"),
                Resource(f"{namespace}offload_dma:{direction}", rate, "bytes", "fifo"),
            ))
    if h2d_rate is not None or d2h_rate is not None:
        resources.append(Resource(
            f"{namespace}offload_ddr_controller", max(h2d_rate or 0, d2h_rate or 0), "bytes",
        ))
    for replica in range(max(1, dp)):
        for stage in range(max(1, pp)):
            if h2d_rate is not None:
                resources.append(Resource(
                    f"{namespace}offload_ddr_h2d@r{replica}:s{stage}",
                    h2d_rate, "bytes", "fifo"))
            if d2h_rate is not None:
                resources.append(Resource(
                    f"{namespace}offload_ddr_d2h@r{replica}:s{stage}",
                    d2h_rate, "bytes", "fifo"))
            if ssd_rate is not None:
                resources.append(Resource(f"{namespace}offload_ssd@r{replica}:s{stage}",
                                          ssd_rate, "bytes", "fifo"))
    return resources


def _ensure_host_dma_resources(execution: _OffloadExecution, machine: Hardware, dies: Sequence[Device]) -> None:
    """Register physical directional host solo and RC Engine rows if missing."""
    if not dies:
        return
    host_res = host_dma_resources_for_dies(
        machine, dies, namespace=execution.namespace
    )
    missing = [res for res in host_res if res.name not in execution.engine.resources]
    if missing:
        execution.engine.extend(missing)


def _die_ddr_resource_name(execution: _OffloadExecution, replica: int, stage: int, direction: str, rank_id: int) -> str:
    return f"{execution.namespace}offload_ddr_{direction}@r{replica}:s{stage}:d{rank_id}"


def _ensure_die_ddr_resources(
    execution: _OffloadExecution, replica: int, stage: int, direction: str, dies: Sequence[Device],
) -> None:
    """Register per-die directional FIFO DDR ports so distinct dies never serialize."""
    if not dies:
        return
    stage_res_name = f"{execution.namespace}offload_ddr_{direction}@r{replica}:s{stage}"
    stage_res = execution.engine.resources.get(stage_res_name)
    rate = float(stage_res.rate) if stage_res is not None else None
    if rate is None:
        policy = execution.offload_policy
        rate = policy.ddr_effective_rate_bytes_per_ms(direction) if policy is not None else None
    if rate is None or rate <= 0.0:
        return
    missing = []
    seen: set[str] = set()
    for die in dies:
        rank_id = die.rank
        name = _die_ddr_resource_name(execution, replica, stage, direction, rank_id)
        if name not in execution.engine.resources and name not in seen:
            seen.add(name)
            missing.append(Resource(name, rate, "bytes", "fifo"))
    if missing:
        execution.engine.extend(missing)


def _host_ddr_work(
    execution: _OffloadExecution,
    replica: int,
    stage: int,
    direction: str,
    ddr_bytes: float,
    *,
    rank_ddr_bytes: Mapping[int | None, float] | None = None,
) -> dict[str, float]:
    """Build coupled directional offload DDR + physical host_solo + RC + HBM work.

    For uniform per-rank payloads across ``stage_dies``, charges ``1x`` payload
    per die's directional DDR port and ``host_solo:{direction}:d{rank}``, ``1x``
    onto HBM, and sums per-die payloads onto each die's
    ``RootComplexKey(node, root_complex_id, direction)``. On multi-die stages,
    each die owns an independent directional FIFO DDR port so distinct dies
    transfer concurrently up to their shared Root Complex ceiling.
    """
    if direction not in VALID_HOST_DIRECTIONS:
        raise ModelingError(f"host_transfer_direction_invalid:{direction}")
    ddr_res = f"{execution.namespace}offload_ddr_{direction}@r{replica}:s{stage}"
    hbm_res = execution.stage_names[replica, stage]["hbm"]
    machine = execution.case.machine
    stage_dies = execution.stage_dies.get((replica, stage), ())
    if not stage_dies:
        return {
            ddr_res: ddr_bytes, hbm_res: ddr_bytes,
            **_host_path_work(execution, None, direction, ddr_bytes),
        }
    multi_die = len(stage_dies) > 1

    if not rank_ddr_bytes or (len(rank_ddr_bytes) == 1 and None in rank_ddr_bytes):
        _ensure_host_dma_resources(execution, machine, stage_dies)
        uniform_demand = host_transfer_demand(
            machine, stage_dies[0], direction, float(ddr_bytes),
            namespace=execution.namespace, dies=stage_dies,
        )
        if multi_die:
            _ensure_die_ddr_resources(execution, replica, stage, direction, stage_dies)
            for die in stage_dies:
                rank_id = die.rank
                uniform_demand[_die_ddr_resource_name(execution, replica, stage, direction, rank_id)] = float(ddr_bytes)
        else:
            uniform_demand[ddr_res] = float(ddr_bytes)
        for die in stage_dies:
            for row, amount in _host_path_work(execution, die, direction, ddr_bytes).items():
                uniform_demand[row] = uniform_demand.get(row, 0.0) + amount
        uniform_demand[hbm_res] = ddr_bytes
        return uniform_demand

    unranked = float(rank_ddr_bytes.get(None, 0.0))
    die_by_rank = {die.rank: die for die in stage_dies}
    all_dies_by_rank = {die.rank: die for die in machine.dies}
    per_die: dict[int, tuple[Device, float]] = {}
    if unranked > 0.0:
        for die in stage_dies:
            rank_id = die.rank
            per_die[rank_id] = (die, unranked)
    for rank, amount in rank_ddr_bytes.items():
        if rank is None or float(amount) <= 0.0:
            continue
        rank_int = int(rank)
        matched = die_by_rank.get(rank_int)
        if matched is None and 0 <= rank_int < len(stage_dies):
            matched = stage_dies[rank_int]
        if matched is None:
            matched = all_dies_by_rank.get(rank_int, stage_dies[0])
        rank_id = matched.rank
        prev_die, prev_amt = per_die.get(rank_id, (matched, 0.0))
        per_die[rank_id] = (prev_die, prev_amt + float(amount))

    participants = tuple(die for die, _ in per_die.values())
    _ensure_host_dma_resources(execution, machine, participants)
    if multi_die:
        _ensure_die_ddr_resources(execution, replica, stage, direction, participants)
    demand: dict[str, float] = {}
    for rank_id, (die, amount) in per_die.items():
        part = host_transfer_demand(
            machine, die, direction, amount, namespace=execution.namespace,
        )
        part.update(_host_path_work(execution, die, direction, amount))
        for key, val in part.items():
            demand[key] = demand.get(key, 0.0) + val
        if multi_die:
            die_res = _die_ddr_resource_name(execution, replica, stage, direction, rank_id)
            demand[die_res] = demand.get(die_res, 0.0) + amount
    solo_bytes = max((amt for _, amt in per_die.values()), default=float(ddr_bytes))
    if not multi_die:
        demand[ddr_res] = solo_bytes
    demand[hbm_res] = solo_bytes
    return demand


def _submit_offload_transfer(
    engine: Engine, name: str, work: Mapping[str, float], *,
    after: tuple[Event, ...], latency_us: float, owner: str,
    coupled: bool = False, acquire: tuple[Allocation, ...] = (),
    metadata: TaskSubmissionFields = _NO_TRANSFER_METADATA,
) -> Event:
    """Submit coupled PCIe RC, DMA and endpoint work after any bounce grant."""
    startup_ms = float(latency_us) / NS_PER_US
    if startup_ms > 0.0:
        start = engine.submit(f"{name}:startup", after=after, latency=startup_ms, owner=owner, acquire=acquire)
        return engine.submit(name, work, after=(start,), owner=owner, coupled=coupled, metadata=metadata)
    return engine.submit(name, work, after=after, owner=owner, coupled=coupled, acquire=acquire, metadata=metadata)


def _host_path_work(
    execution: _OffloadExecution, die: Device | None, direction: str, amount: float,
) -> dict[str, float]:
    """Add shared controller and fallback DMA/RC arbitration to host copies."""
    namespace = execution.namespace
    engine = execution.engine
    path = {
        f"{namespace}pcie_rc:{direction}": amount,
        f"{namespace}offload_dma:{direction}": amount,
        f"{namespace}offload_ddr_controller": amount,
    }
    if die is not None:
        machine = execution.case.machine
        if machine.host_root_complex_ceiling_gbps(direction).present:
            del path[f"{namespace}pcie_rc:{direction}"]
        if machine.host_solo_bw_gbps(direction).present:
            del path[f"{namespace}offload_dma:{direction}"]
        shared = f"{namespace}offload_ddr_controller"
        if (row := engine.resources.get(shared)) is not None:
            controller = f"{shared}:n{die.node}"
            if controller not in engine.resources:
                engine.extend((replace(row, name=controller),))
            del path[shared]
            path[controller] = amount
    return {name: value for name, value in path.items() if name in engine.resources}


# The route owns interval and delivery identity. Physical attempt evidence
# belongs to the existing IR refinement, including both observed endpoints.
_DeliveryKey: TypeAlias = tuple[str, int]


@dataclass(frozen=True, slots=True)
class _IntervalAttempt:
    delivery: _DeliveryKey
    lo: int
    hi: int
    start: float
    finish: float
    evidence: OneHopDirectDma


@dataclass(frozen=True, slots=True)
class _RouteHop:
    src: StoragePoolId
    dst: StoragePoolId
    attempts: tuple[_IntervalAttempt, ...]


def _attempt_start(attempt: _IntervalAttempt) -> int:
    return attempt.lo


def _validate_offload_route(
    key: _DeliveryKey, payload: int, write_tier: StoragePoolId, route: tuple[_RouteHop, ...],
) -> tuple[str, ...]:
    """INV-KHOP-OFFLOAD-CONSERVATION: certify the single terminal publication."""
    if payload == 0 and not route:
        return ()
    if payload <= 0 or not route or route[-1].dst != write_tier:
        raise ModelingError("offload_route_destination_or_size_mismatch")
    ids: set[str] = set()
    upstream: tuple[_IntervalAttempt, ...] = ()
    coverage: tuple[_IntervalAttempt, ...] = ()
    ends: tuple[int, ...] = ()
    for index, hop in enumerate(route):
        if hop.src == hop.dst or (index and route[index - 1].dst != hop.src):
            raise ModelingError("offload_route_disconnected")
        for attempt in hop.attempts:
            evidence = attempt.evidence
            width = attempt.hi - attempt.lo
            if (attempt.delivery != key or not 0 <= attempt.lo < attempt.hi <= payload
                    or evidence.payload_bytes != width
                    or not 0 <= attempt.start <= attempt.finish < math.inf):
                raise ModelingError("offload_attempt_interval_or_key_mismatch")
            if (not evidence.attempt_id.present or evidence.attempt_id.value in ids):
                raise ModelingError("offload_attempt_id_missing_or_duplicate")
            ids.add(evidence.attempt_id.value)
            endpoint = Slot.of(width)
            if evidence.endpoint_read_bytes != endpoint or evidence.endpoint_write_bytes != endpoint:
                raise ModelingError("offload_attempt_endpoint_bytes_mismatch")
            if index:
                covered = attempt.lo
                for producer_index in range(bisect_right(ends, covered), len(coverage)):
                    source = coverage[producer_index]
                    if source.lo > covered or source.finish > attempt.start:
                        break
                    covered = min(attempt.hi, source.hi)
                    if covered == attempt.hi:
                        break
                if covered != attempt.hi:
                    raise ModelingError("offload_attempt_missing_causal_byte_coverage")
        upstream = tuple(attempt for attempt in hop.attempts if attempt.evidence.committed)
        coverage = tuple(sorted(upstream, key=_attempt_start))
        ends = tuple(attempt.hi for attempt in coverage)
        cursor = 0
        for attempt in coverage:
            if attempt.lo != cursor:
                raise ModelingError("offload_hop_successful_intervals_do_not_tile")
            cursor = attempt.hi
        if cursor != payload:
            raise ModelingError("offload_hop_successful_intervals_do_not_tile")
    return tuple(attempt.evidence.attempt_id.value for attempt in upstream)


def _port(die: Device | None, direction: str) -> PcieRootComplexPort:
    root = f"n{die.node}.{die.root_complex_id}" if die is not None else "rc0"
    return PcieRootComplexPort(root, direction)


def _endpoint_evidence(
    name: str, payload: int, port: PcieRootComplexPort, work: Mapping[str, float],
    read_row: str, write_row: str,
) -> OneHopDirectDma:
    return OneHopDirectDma(
        engine_kind=LinkEngineKind.PCIE_HOST_DMA, src_link=read_row, dst_port=write_row,
        payload_bytes=payload, attempt_id=Slot.of(name),
        endpoint_read_bytes=Slot.of(int(work[read_row])) if read_row in work else Slot.empty(),
        endpoint_write_bytes=Slot.of(int(work[write_row])) if write_row in work else Slot.empty(),
        root_complex_port=Slot.of(port),
    )


def _bounce_slots(
    execution: _OffloadExecution, node: int, leases: tuple[BounceBufferLease, ...],
) -> tuple[tuple[str, BounceBufferLease], ...]:
    """Materialize disjoint aligned slot classes from the declared host pools."""
    by_class: dict[tuple[str, int], BounceBufferLease] = {}
    for lease in leases or (_DEFAULT_BOUNCE_LEASE,):
        if lease.pool is not MemoryPoolTier.HOST_DRAM or lease.slot_bytes % _BOUNCE_ALIGNMENT:
            raise ModelingError("offload_bounce_lease_requires_aligned_host_dram")
        pool_id = lease.storage_pool_id.value_or(HOST_DRAM)
        key = pool_id.value, lease.slot_bytes
        prior = by_class.get(key)
        by_class[key] = replace(lease, slot_count=prior.slot_count + lease.slot_count) if prior else lease
    engine = execution.engine
    result = []
    for (pool_id_text, size), lease in sorted(by_class.items()):
        pool = f"{execution.namespace}offload_bounce:{pool_id_text}:n{node}"
        if len(by_class) > 1:
            pool += f":slot{size}"
        capacity = size * lease.slot_count
        if pool not in engine.pools:
            engine.extend(pools={pool: capacity})
        elif engine.pools[pool] != capacity:
            raise ModelingError("offload_bounce_pool_conflict")
        result.append((pool, lease))
    return tuple(result)


def _submit_tier_transfer(
    execution: _OffloadExecution, name: str, replica: int, stage: int, rank: int | None,
    payload: int, source_tier: StoragePoolId, direction: str, after: tuple[Event, ...], *, version: int = 0,
    batch_blocks: tuple[int, ...] = (),
) -> Event:
    """Expand a representative per-die payload and publish after all copies complete."""
    if batch_blocks and (source_tier != HOST_DRAM or sum(batch_blocks) != payload):
        raise ModelingError("swap_blocks_batch_payload_mismatch")
    dies = execution.stage_dies.get((replica, stage), ())
    multi_die = len(dies) > 1
    expand = rank is None and multi_die
    participants: tuple[Device | None, ...]
    if expand:
        participants = dies
    elif dies:
        default_die = dies[rank] if rank is not None and 0 <= rank < len(dies) else dies[0]
        participants = (next((item for item in dies if item.rank == rank), default_die),)
    else:
        participants = (None,)

    tails: list[Event] = []
    for die in participants:
        die_name = f"{name}:rank{die.rank}" if expand and die is not None else name
        tails.extend(_submit_die_tier_transfer(
            execution, die_name, replica, stage, die, payload, source_tier, direction, after,
            version=version, multi_die=multi_die, batch_blocks=batch_blocks,
        ))
    if source_tier == HOST_DRAM and not expand:
        done, = tails
        return done
    return execution.engine.submit(f"{name}:publish", after=tuple(tails), owner=f"replica:{replica}")


def _submit_die_tier_transfer(
    execution: _OffloadExecution, name: str, replica: int, stage: int, die: Device | None,
    payload: int, source_tier: StoragePoolId, direction: str, after: tuple[Event, ...], *,
    version: int, multi_die: bool, batch_blocks: tuple[int, ...] = (),
) -> tuple[Event, ...]:
    """Submit each physical hop and return the terminal events for publication."""
    policy = execution.offload_policy
    if policy is None:
        raise ModelingError("offload_policy_missing")
    engine = execution.engine
    owner = f"replica:{replica}"
    rank = die.rank if die is not None else None
    device_port = _port(die, direction)
    reading = direction == "h2d"
    src, dst = (source_tier, HBM) if reading else (HBM, source_tier)
    key = name, version
    device_latency = policy.ddr_startup_latency_us(direction)
    if payload <= 0:
        raise ModelingError("offload_transfer_requires_positive_payload")
    stage_suffix = f"@r{replica}:s{stage}"
    device_ddr = f"{execution.namespace}offload_ddr_{direction}{stage_suffix}"
    if multi_die and rank is not None:
        device_ddr = _die_ddr_resource_name(execution, replica, stage, direction, rank)
    hbm = execution.stage_names[replica, stage]["hbm"]
    device_endpoints = (device_ddr, hbm) if reading else (hbm, device_ddr)
    if source_tier == HOST_DRAM:
        device_work = _host_ddr_work(execution, replica, stage, direction, payload, rank_ddr_bytes={rank: payload})
        direct = _endpoint_evidence(f"{name}:direct", payload, device_port, device_work, *device_endpoints)
        attempt = _IntervalAttempt(key, 0, payload, 0, 1, direct)
        _validate_offload_route(key, payload, dst, (_RouteHop(src, dst, (attempt,)),))
        return _submit_offload_transfer(
            engine, name, device_work, after=after, latency_us=device_latency,
            owner=owner, coupled=len(device_work) > 1,
            metadata=(TaskSubmissionFields({"abi": _SWAP_BLOCKS_BATCH_ABI, "copy_blocks": len(batch_blocks),
                                           "direction": direction}) if batch_blocks else _NO_TRANSFER_METADATA),
        ),

    if source_tier != SSD_NVME:
        raise ModelingError("offload_source_tier_invalid")
    node = die.node if die is not None else 0
    slots = _bounce_slots(execution, node, policy.bounce_buffer_leases)
    ssd_direction = "d2h" if reading else "h2d"
    ssd_port = _port(die, ssd_direction)
    ssd_row = f"{execution.namespace}offload_ssd{stage_suffix}"
    ssd_ddr = f"{execution.namespace}offload_ddr_{ssd_direction}{stage_suffix}"
    ssd_endpoints = (ssd_row, ssd_ddr) if reading else (ssd_ddr, ssd_row)
    ports = (ssd_port, device_port) if reading else (device_port, ssd_port)
    endpoints = (ssd_endpoints, device_endpoints) if reading else (device_endpoints, ssd_endpoints)
    latencies = (policy.ssd_latency_us, device_latency) if reading else (device_latency, policy.ssd_latency_us)
    hops: tuple[list[_IntervalAttempt], list[_IntervalAttempt]] = ([], [])
    demands: list[tuple[Allocation, dict[str, float], dict[str, float]]] = []
    machine = execution.case.machine
    if die is not None:
        _ensure_host_dma_resources(execution, machine, (die,))
    lo = 0
    while lo < payload:
        pool, lease = slots[len(demands) % len(slots)]
        hi = min(payload, lo + lease.slot_bytes)
        refinement: PhysicalTransferRefinement = TwoHopHostStaged(
            bounce_lease=lease, payload_bytes=hi - lo, attempt_id=Slot.of(f"{name}:b{lo}"),
            endpoint_read_bytes=Slot.of(hi - lo), endpoint_write_bytes=Slot.of(hi - lo),
            stage1_root_complex_port=Slot.of(ports[0]), stage2_root_complex_port=Slot.of(ports[1]),
        )
        amount = refinement.payload_bytes
        ssd_work = {ssd_row: float(amount), ssd_ddr: float(amount)}
        ssd_work.update(_host_path_work(execution, die, ssd_direction, amount))
        if die is not None:
            ssd_work.update(host_transfer_demand(machine, die, ssd_direction, amount, namespace=execution.namespace))
        device_work = _host_ddr_work(execution, replica, stage, direction, amount, rank_ddr_bytes={rank: amount})
        work = (ssd_work, device_work) if reading else (device_work, ssd_work)
        for index, (port, demand, (read_row, write_row)) in enumerate(zip(ports, work, endpoints, strict=True)):
            evidence = _endpoint_evidence(f"{refinement.attempt_id.value}:hop{index}", amount, port,
                                          demand, read_row, write_row)
            # These frontiers are enforced below by actual completion dependencies.
            hops[index].append(_IntervalAttempt(key, lo, hi, index, index + 1, evidence))
        backing = Allocation(refinement.attempt_id.value, pool, lease.slot_bytes)
        demands.append((backing, *work))
        lo = hi
    last_ids = _validate_offload_route(
        key, payload, dst, (_RouteHop(src, HOST_DRAM, tuple(hops[0])), _RouteHop(HOST_DRAM, dst, tuple(hops[1]))),
    )
    tails: dict[str, Event] = {}
    first_latency, second_latency = latencies
    for incoming, outgoing, (backing, first, second) in zip(hops[0], hops[1], demands, strict=True):
        landed = _submit_offload_transfer(
            engine, incoming.evidence.attempt_id.value, first,
            after=after, latency_us=first_latency, owner=owner, coupled=True, acquire=(backing,),
        )
        left = _submit_offload_transfer(
            engine, outgoing.evidence.attempt_id.value, second,
            after=(landed,), latency_us=second_latency, owner=owner, coupled=True,
        )
        tails[outgoing.evidence.attempt_id.value] = engine.submit(
            f"{left.name}:release", after=(left,), owner=owner, free=(backing,),
        )
    return tuple(tails[key] for key in last_ids)


@runtime_checkable
class _OffloadMemoryOwner(Protocol):
    memory: Memory | None
    _offload_memory: Memory | None


def _offload_memory_for(execution: _OffloadExecution) -> Memory:
    """The one Memory shared with the service Scheduler when available."""
    if not isinstance(execution, _OffloadMemoryOwner):
        return Memory(execution.case)
    memory = execution.memory if execution.memory is not None else execution._offload_memory
    if memory is None:
        memory = Memory(execution.case)
        execution._offload_memory = memory
    return memory
