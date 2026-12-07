# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Transfer refinements and constructive positive-lag ring scheduling."""

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Literal, TypeAlias

from .bindings import CanonicalValueEncoder, ModelingError, StoragePoolId, ValidatedDomainId
from .total_values import EMPTY_SLOT, JsonObject, Slot


class MemoryPoolTier(StrEnum):
    HBM = "hbm"
    HOST_DRAM = "host_dram"
    CXL_MEM = "cxl_mem"
    UB_MEM_POOL = "ub_mem_pool"
    LOCAL_NVME = "local_nvme"
    REMOTE_RDMA_POOL = "remote_rdma_pool"


class LinkEngineKind(StrEnum):
    PCIE_P2P_DMA = "pcie_p2p_dma"
    PCIE_HOST_DMA = "pcie_host_dma"
    UB_DIRECT = "ub_direct"
    RDMA_DIRECT = "rdma_direct"
    HCCS_SDMA = "hccs_sdma"
    HBM_MTE = "hbm_mte"


class TransferPlaneKind(StrEnum):
    KV_CACHE = "kv_cache"
    WEIGHT = "weight"
    ACTIVATION = "activation"
    RECURRENT_STATE = "recurrent_state"
    OPTIMIZER = "optimizer"
    WORKSPACE = "workspace"


class TerminalLagMode(StrEnum):
    READER_EPILOGUE_DRAIN = "reader_epilogue_drain"
    LIVE_OUT_CARRY = "live_out_carry"


def _require_int(value: int, minimum: int, name: str) -> None:
    if type(value) is not int or value < minimum:
        raise ModelingError(f"invalid_{name}:{value!r}")


CommitDisposition: TypeAlias = Literal["activeCommit", "retireTree"]


@dataclass(frozen=True, slots=True)
class PcieRootComplexPort:
    """A physical port on a shared PCIe root complex."""

    root_complex_id: str
    port_id: str

    def __post_init__(self) -> None:
        ValidatedDomainId(self.root_complex_id)
        ValidatedDomainId(self.port_id)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"root_complex_id": encode(self.root_complex_id), "port_id": encode(self.port_id)}


@dataclass(frozen=True, slots=True)
class LogicalRegionTransfer:
    plane_kind: TransferPlaneKind
    src_tier: MemoryPoolTier | StoragePoolId
    dst_tier: MemoryPoolTier | StoragePoolId
    payload_bytes: int
    src_version: int
    dst_version: int

    def __post_init__(self) -> None:
        _require_int(self.payload_bytes, 1, "transfer_payload_bytes")
        _require_int(self.src_version, 0, "transfer_src_version")
        _require_int(self.dst_version, 0, "transfer_dst_version")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "plane_kind": encode(self.plane_kind),
            "src_tier": encode(self.src_tier),
            "dst_tier": encode(self.dst_tier),
            "payload_bytes": encode(self.payload_bytes),
            "src_version": encode(self.src_version),
            "dst_version": encode(self.dst_version),
        }


@dataclass(frozen=True, slots=True)
class BounceBufferLease:
    pool: MemoryPoolTier
    slot_count: int
    slot_bytes: int
    storage_pool_id: Slot[StoragePoolId] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _require_int(self.slot_count, 1, "bounce_slot_count")
        _require_int(self.slot_bytes, 1, "bounce_slot_bytes")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "pool": encode(self.pool),
            "slot_count": encode(self.slot_count),
            "slot_bytes": encode(self.slot_bytes),
            "storage_pool_id": encode(self.storage_pool_id),
        }


def _validate_attempt(payload_bytes: int, attempt_id: Slot[str], committed: bool, failed_bytes: int,
                      endpoint_read_bytes: Slot[int], endpoint_write_bytes: Slot[int]) -> None:
    _require_int(payload_bytes, 1, "transfer_payload_bytes")
    if attempt_id.present:
        ValidatedDomainId(attempt_id.value)
    _require_int(failed_bytes, 0, "transfer_failed_bytes")
    if type(committed) is not bool or failed_bytes != (0 if committed else payload_bytes):
        raise ModelingError("transfer_attempt_failed_bytes_mismatch")
    for observed in (endpoint_read_bytes, endpoint_write_bytes):
        if observed.present:
            _require_int(observed.value, 0, "transfer_endpoint_bytes")


@dataclass(frozen=True, slots=True)
class OneHopDirectDma:
    refinement_kind: Literal["one_hop_direct_dma"] = "one_hop_direct_dma"
    engine_kind: LinkEngineKind = LinkEngineKind.PCIE_P2P_DMA
    src_link: str = "pcie_p2p"
    dst_port: str = "hbm_sdma"
    payload_bytes: int = 1
    attempt_id: Slot[str] = EMPTY_SLOT
    committed: bool = True
    failed_bytes: int = 0
    endpoint_read_bytes: Slot[int] = EMPTY_SLOT
    endpoint_write_bytes: Slot[int] = EMPTY_SLOT
    root_complex_port: Slot[PcieRootComplexPort] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _validate_attempt(
            self.payload_bytes, self.attempt_id, self.committed, self.failed_bytes,
            self.endpoint_read_bytes, self.endpoint_write_bytes,
        )
        if not self.src_link.strip() or not self.dst_port.strip():
            raise ModelingError("direct_dma_requires_link_and_port")

    @property
    def host_ddr_read_bytes(self) -> int:
        return 0

    @property
    def host_ddr_write_bytes(self) -> int:
        return 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "refinement_kind": encode(self.refinement_kind),
            "engine_kind": encode(self.engine_kind),
            "src_link": encode(self.src_link),
            "dst_port": encode(self.dst_port),
            "payload_bytes": encode(self.payload_bytes),
            "attempt_id": encode(self.attempt_id),
            "committed": encode(self.committed),
            "failed_bytes": encode(self.failed_bytes),
            "endpoint_read_bytes": encode(self.endpoint_read_bytes),
            "endpoint_write_bytes": encode(self.endpoint_write_bytes),
            "root_complex_port": encode(self.root_complex_port),
        }


@dataclass(frozen=True, slots=True)
class TwoHopHostStaged:
    refinement_kind: Literal["two_hop_host_staged"] = "two_hop_host_staged"
    stage1_engine: LinkEngineKind = LinkEngineKind.PCIE_HOST_DMA
    stage2_engine: LinkEngineKind = LinkEngineKind.PCIE_HOST_DMA
    bounce_lease: BounceBufferLease = BounceBufferLease(MemoryPoolTier.HOST_DRAM, 1, 1)
    payload_bytes: int = 1
    attempt_id: Slot[str] = EMPTY_SLOT
    committed: bool = True
    failed_bytes: int = 0
    endpoint_read_bytes: Slot[int] = EMPTY_SLOT
    endpoint_write_bytes: Slot[int] = EMPTY_SLOT
    stage1_root_complex_port: Slot[PcieRootComplexPort] = EMPTY_SLOT
    stage2_root_complex_port: Slot[PcieRootComplexPort] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _validate_attempt(
            self.payload_bytes, self.attempt_id, self.committed, self.failed_bytes,
            self.endpoint_read_bytes, self.endpoint_write_bytes,
        )
        if self.bounce_lease.pool is not MemoryPoolTier.HOST_DRAM:
            raise ModelingError("host_staged_transfer_requires_host_dram_lease")
        if self.payload_bytes > self.bounce_lease.slot_bytes:
            raise ModelingError("host_staged_transfer_exceeds_bounce_slot")

    @property
    def host_ddr_read_bytes(self) -> int:
        return self.payload_bytes

    @property
    def host_ddr_write_bytes(self) -> int:
        return self.payload_bytes

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "refinement_kind": encode(self.refinement_kind),
            "stage1_engine": encode(self.stage1_engine),
            "stage2_engine": encode(self.stage2_engine),
            "bounce_lease": encode(self.bounce_lease),
            "payload_bytes": encode(self.payload_bytes),
            "attempt_id": encode(self.attempt_id),
            "committed": encode(self.committed),
            "failed_bytes": encode(self.failed_bytes),
            "endpoint_read_bytes": encode(self.endpoint_read_bytes),
            "endpoint_write_bytes": encode(self.endpoint_write_bytes),
            "stage1_root_complex_port": encode(self.stage1_root_complex_port),
            "stage2_root_complex_port": encode(self.stage2_root_complex_port),
        }


PhysicalTransferRefinement: TypeAlias = OneHopDirectDma | TwoHopHostStaged


@dataclass(frozen=True, slots=True)
class LagReaderEdge:
    reader_id: str
    lag: int

    def __post_init__(self) -> None:
        if not self.reader_id.strip():
            raise ModelingError("positive_lag_reader_id_required")
        _require_int(self.lag, 1, "positive_lag_reader_lag")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"reader_id": encode(self.reader_id), "lag": encode(self.lag)}


@dataclass(frozen=True, slots=True)
class CarryOutEntry:
    relative_offset: int
    physical_slot: int
    pending_readers: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.relative_offset) is not int or self.relative_offset >= 0:
            raise ModelingError("invalid_carry_out_offset")
        _require_int(self.physical_slot, 0, "carry_out_slot")
        if (not self.pending_readers or any(not reader.strip() for reader in self.pending_readers)
                or len(set(self.pending_readers)) != len(self.pending_readers)):
            raise ModelingError("invalid_carry_out_readers")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "relative_offset": encode(self.relative_offset),
            "physical_slot": encode(self.physical_slot),
            "pending_readers": encode(self.pending_readers),
        }


@dataclass(frozen=True, slots=True)
class CarryOutManifest:
    window_steps: int
    ring_slots: int
    max_lag: int
    next_slot_phase: int
    live_entries: tuple[CarryOutEntry, ...]

    def __post_init__(self) -> None:
        _require_int(self.window_steps, 1, "window_steps")
        _require_int(self.max_lag, 1, "max_lag")
        _require_int(self.ring_slots, self.max_lag, "ring_slots")
        _require_int(self.next_slot_phase, 0, "next_slot_phase")
        if (self.next_slot_phase >= self.ring_slots
                or tuple(entry.relative_offset for entry in self.live_entries) != tuple(range(-self.max_lag, 0))
                or any(entry.physical_slot != (self.next_slot_phase + entry.relative_offset) % self.ring_slots
                       for entry in self.live_entries)):
            raise ModelingError("invalid_carry_out_manifest")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "window_steps": encode(self.window_steps),
            "ring_slots": encode(self.ring_slots),
            "max_lag": encode(self.max_lag),
            "next_slot_phase": encode(self.next_slot_phase),
            "live_entries": encode(self.live_entries),
        }


@dataclass(frozen=True, slots=True)
class PositiveLagWindowSpec:
    """Finite window with ordered readers governed by INV-POSITIVE-LAG-CREDIT-CUT."""

    writer_id: str
    ring_slots: int
    window_steps: int
    readers: tuple[LagReaderEdge, ...]
    terminal_mode: TerminalLagMode = TerminalLagMode.READER_EPILOGUE_DRAIN
    initial_slot_phase: int = 0

    def __post_init__(self) -> None:
        if not self.writer_id.strip():
            raise ModelingError("positive_lag_writer_id_required")
        if not self.readers or len({reader.reader_id for reader in self.readers}) != len(self.readers):
            raise ModelingError("positive_lag_requires_unique_readers")
        _require_int(self.window_steps, 1, "window_steps")
        max_lag = max(reader.lag for reader in self.readers)
        if type(self.ring_slots) is not int or self.ring_slots < max_lag:
            raise ModelingError(f"InsufficientRingBufferSlots:ring_slots={self.ring_slots}:max_lag={max_lag}")
        _require_int(self.initial_slot_phase, 0, "initial_slot_phase")
        if self.initial_slot_phase >= self.ring_slots:
            raise ModelingError("positive_lag_initial_slot_phase_out_of_range")
        if not isinstance(self.terminal_mode, TerminalLagMode):
            raise ModelingError("invalid_terminal_lag_mode")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "writer_id": encode(self.writer_id),
            "ring_slots": encode(self.ring_slots),
            "window_steps": encode(self.window_steps),
            "readers": encode(self.readers),
            "terminal_mode": encode(self.terminal_mode),
            "initial_slot_phase": encode(self.initial_slot_phase),
        }


@dataclass(frozen=True, slots=True)
class ReaderCreditBinding:
    reader_id: str
    lag: int
    entry_seed_versions: tuple[int, ...]
    credit_return_lag: int
    initial_credits: int

    def __post_init__(self) -> None:
        if not self.reader_id.strip():
            raise ModelingError("positive_lag_reader_id_required")
        _require_int(self.lag, 1, "positive_lag_reader_lag")
        _require_int(self.initial_credits, 0, "initial_credits")
        _require_int(self.credit_return_lag, 0, "credit_return_lag")
        if self.entry_seed_versions != tuple(range(-self.lag, 0)):
            raise ModelingError("invalid_positive_lag_entry_seeds")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "reader_id": encode(self.reader_id),
            "lag": encode(self.lag),
            "entry_seed_versions": encode(self.entry_seed_versions),
            "credit_return_lag": encode(self.credit_return_lag),
            "initial_credits": encode(self.initial_credits),
        }


@dataclass(frozen=True, slots=True)
class PositiveLagWindowAudit:
    max_lag: int
    ring_slots: int
    window_steps: int
    reader_bindings: tuple[ReaderCreditBinding, ...]
    epilogue_steps: int
    carry_out: Slot[CarryOutManifest]
    zero_overwrite_verified: bool

    def __post_init__(self) -> None:
        _require_int(self.window_steps, 1, "window_steps")
        _require_int(self.max_lag, 1, "max_lag")
        _require_int(self.ring_slots, self.max_lag, "ring_slots")
        if (max((binding.lag for binding in self.reader_bindings), default=0) != self.max_lag
                or self.epilogue_steps != (0 if self.carry_out.present else self.max_lag)
                or not self.zero_overwrite_verified):
            raise ModelingError("invalid_positive_lag_audit")
        if self.carry_out.present:
            carry = self.carry_out.value
            if (carry.window_steps, carry.ring_slots, carry.max_lag) != (
                self.window_steps, self.ring_slots, self.max_lag,
            ):
                raise ModelingError("positive_lag_audit_carry_geometry_mismatch")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "max_lag": encode(self.max_lag),
            "ring_slots": encode(self.ring_slots),
            "window_steps": encode(self.window_steps),
            "reader_bindings": encode(self.reader_bindings),
            "epilogue_steps": encode(self.epilogue_steps),
            "carry_out": encode(self.carry_out),
            "zero_overwrite_verified": encode(self.zero_overwrite_verified),
        }


def _credit_bindings(spec: PositiveLagWindowSpec, override: Slot[int] = EMPTY_SLOT) -> tuple[ReaderCreditBinding, ...]:
    return tuple(
        ReaderCreditBinding(
            reader.reader_id, reader.lag, tuple(range(-reader.lag, 0)),
            override.value_or(spec.ring_slots - reader.lag), spec.ring_slots - reader.lag,
        )
        for reader in spec.readers
    )


# Each occupied slot records its absolute version and its unretired readers.
_LiveSlots: TypeAlias = dict[int, tuple[int, set[str]]]
_Read: TypeAlias = tuple[int, str, int, int]


def _run_window(
    spec: PositiveLagWindowSpec, bindings: tuple[ReaderCreditBinding, ...],
    *, start: int = 0, incoming: Slot[CarryOutManifest] = EMPTY_SLOT,
    trace: Slot[list[_Read]] = EMPTY_SLOT,
) -> tuple[int, Slot[CarryOutManifest]]:
    slots: _LiveSlots = {}
    if incoming.present:
        for entry in incoming.value.live_entries:
            slots[entry.physical_slot] = (start + entry.relative_offset, set(entry.pending_readers))
    else:
        for binding in bindings:
            for version in binding.entry_seed_versions:
                slot = (spec.initial_slot_phase + version) % spec.ring_slots
                slots.setdefault(slot, (start + version, set()))[1].add(binding.reader_id)

    max_lag = max(binding.lag for binding in bindings)
    drain = max_lag if spec.terminal_mode is TerminalLagMode.READER_EPILOGUE_DRAIN else 0
    for step in range(spec.window_steps + drain):
        # All positive-lag reads depend on earlier versions. Retire the reads
        # at this step before publishing its write, including lag == ring_slots.
        for binding in bindings:
            version = step - binding.lag
            if version >= spec.window_steps:
                continue
            slot = (spec.initial_slot_phase + version) % spec.ring_slots
            resident = slots.get(slot)
            if resident is None or resident[0] != start + version or binding.reader_id not in resident[1]:
                raise ModelingError("positive_lag_credit_overwrite_violation")
            resident[1].remove(binding.reader_id)
            if not resident[1]:
                del slots[slot]
            if trace.present:
                trace.value.append((start + step, binding.reader_id, start + version, slot))

        if step < spec.window_steps:
            slot = (spec.initial_slot_phase + step) % spec.ring_slots
            previous = step - spec.ring_slots
            # Prove the credit edge itself guarantees retirement, including
            # schedules in which the writer runs ahead of a lagging reader.
            if slot in slots or any(
                previous >= -binding.lag
                and previous + binding.lag > step - binding.credit_return_lag
                for binding in bindings
            ):
                raise ModelingError("positive_lag_credit_overwrite_violation")
            slots[slot] = (start + step, {binding.reader_id for binding in bindings})

    if drain:
        if slots:
            raise ModelingError("positive_lag_epilogue_did_not_drain")
        return drain, EMPTY_SLOT
    phase = (spec.initial_slot_phase + spec.window_steps) % spec.ring_slots
    entries = tuple(
        CarryOutEntry(
            version - spec.window_steps, (spec.initial_slot_phase + version) % spec.ring_slots,
            tuple(reader.reader_id for reader in spec.readers if version + reader.lag >= spec.window_steps),
        )
        for version in range(spec.window_steps - max_lag, spec.window_steps)
    )
    boundary = start + spec.window_steps
    if slots != {entry.physical_slot: (boundary + entry.relative_offset, set(entry.pending_readers))
                 for entry in entries}:
        raise ModelingError("positive_lag_carry_out_mismatch")
    return 0, Slot.of(CarryOutManifest(spec.window_steps, spec.ring_slots, max_lag, phase, entries))


def validate_positive_lag_window(
    spec: PositiveLagWindowSpec, *, override_credit_lag: Slot[int] = EMPTY_SLOT,
    clamp_carry_out_to_zero: bool = False,
) -> PositiveLagWindowAudit:
    """Construct the schedule and boundary cut for INV-POSITIVE-LAG-CREDIT-CUT."""
    bindings = _credit_bindings(spec, override_credit_lag)
    max_lag = max(binding.lag for binding in bindings)
    if (clamp_carry_out_to_zero and spec.terminal_mode is TerminalLagMode.LIVE_OUT_CARRY
            and spec.window_steps < max_lag):
        raise ModelingError("positive_lag_carry_out_clamped_live_seed")
    drain, carry = _run_window(spec, bindings)
    return PositiveLagWindowAudit(max_lag, spec.ring_slots, spec.window_steps, bindings, drain, carry, True)


def export_carry_out_manifest(spec: PositiveLagWindowSpec) -> CarryOutManifest:
    """Export the live boundary cut established by INV-POSITIVE-LAG-CREDIT-CUT."""
    if spec.terminal_mode is not TerminalLagMode.LIVE_OUT_CARRY:
        raise ModelingError("positive_lag_live_out_mode_required")
    return validate_positive_lag_window(spec).carry_out.value


def verify_two_window_splice(first: PositiveLagWindowSpec, second: PositiveLagWindowSpec) -> bool:
    """Check that splicing preserves the schedule under INV-POSITIVE-LAG-CREDIT-CUT."""
    if (first.terminal_mode is not TerminalLagMode.LIVE_OUT_CARRY or first.writer_id != second.writer_id
            or first.ring_slots != second.ring_slots or first.readers != second.readers):
        raise ModelingError("positive_lag_splice_contract_mismatch")
    spliced: list[_Read] = []
    _, cut = _run_window(first, _credit_bindings(first), trace=Slot.of(spliced))
    if second.initial_slot_phase != cut.value.next_slot_phase:
        raise ModelingError("positive_lag_splice_phase_mismatch")
    drain, terminal = _run_window(
        second, _credit_bindings(second), start=first.window_steps, incoming=cut, trace=Slot.of(spliced),
    )
    joined = replace(first, window_steps=first.window_steps + second.window_steps,
                     terminal_mode=second.terminal_mode)
    continuous: list[_Read] = []
    joined_drain, joined_terminal = _run_window(joined, _credit_bindings(joined), trace=Slot.of(continuous))
    if terminal.present:
        terminal = Slot.of(replace(terminal.value, window_steps=joined.window_steps))
    if spliced != continuous or drain != joined_drain or terminal != joined_terminal:
        raise ModelingError("positive_lag_splice_trace_mismatch")
    return True


@dataclass(frozen=True, slots=True)
class TransferOffloadSemantics:
    family_tag: Literal["transfer_offload"] = "transfer_offload"
    logical_transfer: LogicalRegionTransfer = LogicalRegionTransfer(
        TransferPlaneKind.KV_CACHE, MemoryPoolTier.HBM, MemoryPoolTier.HOST_DRAM, 1, 0, 0,
    )
    physical_refinement: Slot[PhysicalTransferRefinement] = EMPTY_SLOT
    lag_window: Slot[PositiveLagWindowSpec] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if (self.physical_refinement.present
                and self.physical_refinement.value.payload_bytes != self.logical_transfer.payload_bytes):
            raise ModelingError("transfer_refinement_payload_mismatch")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "family_tag": encode(self.family_tag),
            "logical_transfer": encode(self.logical_transfer),
            "physical_refinement": encode(self.physical_refinement),
            "lag_window": encode(self.lag_window),
        }
