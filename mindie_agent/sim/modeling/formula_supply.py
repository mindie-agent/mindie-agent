# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve a formula's installed supply and independently calibrated service curves."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal, TypeAlias

from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.ascend import profile_spec, resolve_ascend_sku
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import (
    DispatchEnvelopeSpec,
    PhysicalRateOverlay,
    PipeRateEntry,
    PrimitiveTableBinding,
    ResolvedHardwareEnv,
    ResourceKey,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.primitives.loader import resolve_dispatch_envelope, resolve_sim_rate_overlay
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec, datapath_for_die
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.runtime_contracts import Case

from .formula_math import FormulaLinkTier

FormulaHardware: TypeAlias = str | Case | Hardware | Device | DatapathCapabilitySpec
FormulaServicePipe: TypeAlias = Literal["vector", "fixpipe", "mte2_aic", "mte2_aiv", "mte3", "l2", "link"]
_ServiceCurve: TypeAlias = tuple[tuple[int, float], ...]
_US_PER_S = 1_000_000
_US_PER_MS = 1_000
_BYTES_PER_GB = 1_000_000_000
_RW21_BLOCK_BYTES = 2 + 1
_SMALL_PAYLOAD_BYTES = 64 * 1024 * 1024


def service_us(work: float, rate: float, resource: str) -> float:
    if work == 0:
        return 0.0
    if not isfinite(rate) or rate <= 0:
        raise ModelingError(f"formula_rate_required:{resource}")
    return work * _US_PER_S / rate


def _homogeneous_die(machine: Hardware) -> Device:
    if not machine.dies or not machine.homogeneous:
        raise ModelingError("formula_homogeneous_die_required")
    return machine.dies[0]


def _declaration(hardware: FormulaHardware) -> tuple[DatapathCapabilitySpec, tuple[PipeRateEntry, ...]]:
    match hardware:
        case DatapathCapabilitySpec():
            return hardware, ()
        case str():
            sku, _ = resolve_ascend_sku(hardware)
            die = _homogeneous_die(parse_hardware({"backend": "ascend", "sku": sku}))
        case Case():
            placement = hardware.machine.validate_placement(hardware.runtime.parallel)
            ranks = placement.stage_ranks(0, 0)
            if not ranks:
                raise ModelingError("formula_placement_required")
            die = placement.die_for_rank(ranks[0])
        case Hardware():
            die = _homogeneous_die(hardware)
        case Device():
            die = hardware
    return datapath_for_die(die), tuple(PipeRateEntry(ResourceKey(pipe), rate) for pipe, rate in die.rates)


@dataclass(frozen=True, slots=True)
class DirectionalBus:
    read_rate: float
    write_rate: float
    alpha: float
    rw11: float = 0.0
    rw21: float = 0.0

    def times(self, read: int, write: int) -> tuple[float, float, float]:
        r = service_us(read, self.read_rate, "hbm_read")
        w = service_us(write, self.write_rate, "hbm_write")
        if not read or not write or not self.rw11 or not self.rw21:
            return r, w, hbm_service_time(r, w, self.alpha)
        # Piecewise-linear service time between the four P01 read/write
        # mixes. E.g. (5R, 2W) is two (2R, 1W) blocks and one pure read.
        if read <= write:
            mixed = service_us(2 * read, self.rw11, "rw11") + service_us(write - read, self.write_rate, "write")
        elif read <= 2 * write:
            mixed = (service_us(2 * (2 * write - read), self.rw11, "rw11")
                     + service_us(_RW21_BLOCK_BYTES * (read - write), self.rw21, "rw21"))
        else:
            mixed = service_us(_RW21_BLOCK_BYTES * write, self.rw21, "rw21") + service_us(read - 2 * write, self.read_rate, "read")
        return r, w, max(r, w, mixed)


def _cold_time(size: int, samples: _ServiceCurve) -> float:
    """Interpolate monotone, cold-verified elapsed times. The samples include startup."""
    if not size or not samples:
        return 0.0
    first, first_ms = samples[0]
    if size <= first:
        return first_ms * _US_PER_MS
    for (a, t_a), (b, t_b) in zip(samples, samples[1:], strict=False):
        if size <= b:
            return (t_a + (size - a) * (t_b - t_a) / (b - a)) * _US_PER_MS
    # A longer cold stream sustains the last measured bandwidth.
    last, last_ms = samples[-1]
    return last_ms * size / last * _US_PER_MS


@dataclass(frozen=True, slots=True)
class FormulaSupply:
    datapath: DatapathCapabilitySpec
    installed: tuple[PipeRateEntry, ...]
    env: Slot[ResolvedHardwareEnv]
    overlay: Slot[PhysicalRateOverlay]
    binding: Slot[PrimitiveTableBinding]
    dispatch: Slot[DispatchEnvelopeSpec]
    declared_bus: DirectionalBus
    calibrated_bus: DirectionalBus
    pinned: bool
    ramps: tuple[_ServiceCurve, _ServiceCurve]

    @property
    def floor_bus(self) -> DirectionalBus:
        return self.declared_bus if self.pinned else self.calibrated_bus

    @property
    def calibration(self) -> str:
        return self.overlay.value.envelope_sha256 if self.overlay.present else ""

    @property
    def launch_us(self) -> float:
        if not self.dispatch.present:
            return 0.0
        envelope = self.dispatch.value
        return max(envelope.issue_interval_ms, envelope.min_kernel_floor_ms) * _US_PER_MS

    def barriers_us(self, count: int) -> float:
        if not count:
            return 0.0
        if not self.dispatch.present or not self.dispatch.value.aiv_barrier_ms:
            raise ModelingError("formula_cross_core_barrier_unmeasured")
        return count * self.dispatch.value.aiv_barrier_ms * _US_PER_MS

    def pipe_rates(self, pipe: FormulaServicePipe) -> tuple[float, float]:
        nominal = next((item.rate_per_s for item in self.installed if item.pipe.value == pipe), 0.0)
        if self.env.present and not nominal:
            contract = self.env.value.pipe_rate_contract(pipe)
            if contract.present:
                nominal = contract.value.physical_upper_rate
        if not self.overlay.present:
            return nominal, nominal
        calibrated = next((rate for key, rate in self.overlay.value.rates if key == pipe), nominal)
        if pipe == "l2" and self.env.present and self.overlay == self.env.value.rate_overlay:
            calibrated = self.env.value.l2_service_bytes_per_s or calibrated
        # An explicitly constructed Device can deliberately model a reduced supply.
        physical = nominal if self.pinned and nominal else max(nominal, calibrated)
        return physical, calibrated

    def link_rates(self, tier: FormulaLinkTier) -> tuple[float, float]:
        if self.env.present:
            for link in self.env.value.links:
                if link.fabric_tier == tier:
                    return (link.physical_peak_gbps * _BYTES_PER_GB, link.bw_gbps * _BYTES_PER_GB)
        return self.pipe_rates("link")

    def projected_hbm_us(self, read: int, write: int, readers: int) -> float:
        _, _, bus = self.calibrated_bus.times(read, write)
        cold_read, cold_write = self.ramps
        # The first cold transfers include startup in P01. Cap that part of
        # each direction at the ramp endpoint, never discard it at a size
        # boundary. The sustained stream can overlap the opposite direction.
        startup = hbm_service_time(
            _cold_time(min(read, _SMALL_PAYLOAD_BYTES), cold_read),
            _cold_time(min(write, _SMALL_PAYLOAD_BYTES), cold_write),
            self.calibrated_bus.alpha,
        )
        bus = max(bus, startup, _cold_time(read, cold_read), _cold_time(write, cold_write))
        if readers and self.binding.present:
            cold = self.binding.value.aic_read_bw(readers, warm=False)
            if cold.found:
                bus = max(bus, service_us(read, cold.value, "mte2_aic_cold"))
        return bus


def resolve_formula_supply(
    hardware: FormulaHardware, primitive: Slot[PrimitiveTable | PrimitiveTableBinding],
) -> FormulaSupply:
    """A bare Device pins its declared floor. A SKU resolves the same P01–P15 inputs as the hub."""
    datapath, installed = _declaration(hardware)
    sku = datapath.sku
    env: Slot[ResolvedHardwareEnv] = EMPTY_SLOT
    overlay: Slot[PhysicalRateOverlay] = EMPTY_SLOT
    dispatch: Slot[DispatchEnvelopeSpec] = EMPTY_SLOT
    binding: Slot[PrimitiveTableBinding] = EMPTY_SLOT
    ramps: tuple[_ServiceCurve, _ServiceCurve] = ((), ())
    source: Slot[PrimitiveTable] = EMPTY_SLOT
    if primitive.present and isinstance(primitive.value, PrimitiveTable):
        source = Slot.of(primitive.value)
    if sku and profile_spec(sku).present:
        resolved = resolve_hardware_env(sku, primitive_table=source)
        env = Slot.of(resolved)
        binding = Slot.of(resolved.primitive_binding)
        overlay = resolved.rate_overlay
        ramps = resolved.routing_dma_ramps
    if primitive.present:
        # Explicit inputs retain the supplied envelope, including bindings
        # with a different member set from the SKU's bundled calibration.
        overlay = Slot.of(resolve_sim_rate_overlay(primitive.value, datapath, sku=sku))
        if isinstance(primitive.value, PrimitiveTableBinding):
            binding = Slot.of(primitive.value)
            if not env.present or env.value.primitive_binding.verified_member_hashes != primitive.value.verified_member_hashes:
                ramps = ((), ())
        elif not binding.present:
            dispatch = resolve_dispatch_envelope(primitive.value, datapath)
    if binding.present:
        dispatch = binding.value.dispatch_envelope
    declared = DirectionalBus(
        datapath.hbm_read_bytes_per_s.value_or(0.0), datapath.hbm_write_bytes_per_s.value_or(0.0),
        datapath.hbm_rw_alpha,
    )
    calibrated = declared
    if overlay.present:
        rates = overlay.value
        calibrated = DirectionalBus(
            rates.hbm_read_bytes_per_s.value_or(declared.read_rate),
            rates.hbm_write_bytes_per_s.value_or(declared.write_rate),
            rates.hbm_rw_alpha.value_or(declared.alpha),
            rates.hbm_rw11_bytes_per_s.value_or(0.0), rates.hbm_rw21_bytes_per_s.value_or(0.0),
        )
    return FormulaSupply(
        datapath, installed, env, overlay, binding, dispatch, declared, calibrated,
        isinstance(hardware, Device) and not primitive.present, ramps,
    )
