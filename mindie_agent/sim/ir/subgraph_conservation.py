# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent subgraph demand and declared conservation evidence."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import product
from math import gcd, prod
from typing import Literal

from mindie_agent.contracts.stage_e_admission import FiveTupleKey, ProvenanceTier

from .bindings import (
    CanonicalBytesEncoder,
    CanonicalValueEncoder,
    DTypeCode,
    ModelingError,
    OccurrenceKey,
    PortName,
    _require_dtype_code,
    _require_optional_dtype_code,
    canonical_sha256,
)
from .op_extended_contracts import RegionAddressRun
from .total_values import EMPTY_SLOT, JsonObject, Slot

MatrixEngine = Literal["cube", "aiv_simd", "aiv_simt"]
SemanticWorkKind = Literal[
    "matrix_mac", "attention_qk", "attention_pv", "matrix_epilogue",
    "vector_alu", "vector_sfu", "vector_reduce", "sort_topk",
]
MATRIX_WORK_KINDS = frozenset({"matrix_mac", "attention_qk", "attention_pv"})
CUBE_WORK_KINDS = MATRIX_WORK_KINDS | {"matrix_epilogue"}
_WORK_KINDS = CUBE_WORK_KINDS | {"vector_alu", "vector_sfu", "vector_reduce", "sort_topk"}
ConservationEnforcementMode = Literal["strict_fail_closed", "probe_record_only"]
_SourceKey = tuple[int, int, int, str]
_BITS_PER_BYTE = 8


def projection_scale_bytes(
    experts: int, rows: int, cols: int, block_rows: int, block_cols: int, bits: int, pack: int,
) -> tuple[int, int]:
    scale_rows = (rows + block_rows - 1) // block_rows
    scale_cols = (cols + block_cols - 1) // block_cols
    packed_cols = ((scale_cols + pack - 1) // pack) * pack
    row_bits = experts * scale_rows * bits
    return (
        (row_bits * scale_cols + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE,
        (row_bits * packed_cols + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE,
    )


def tensor_address_runs(
    bits: int, payload: int, box: tuple[tuple[int, int], ...], full_shape: tuple[int, ...],
) -> tuple[RegionAddressRun, ...]:
    if not payload:
        return ()
    if not box:
        return (RegionAddressRun(0, payload, 1, payload),)
    width = len(box) - 1
    while width > 0 and box[width] == (0, full_shape[width]):
        width -= 1
    stride = prod(full_shape[width + 1:])
    lo, hi = box[width]
    start_bit = lo * stride * bits
    row_bits = (hi - lo) * stride * bits
    if width == 0:
        byte_width = (start_bit % _BITS_PER_BYTE + row_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE
        return (RegionAddressRun(start_bit // _BITS_PER_BYTE, byte_width, 1, byte_width),)
    outer_strides = tuple(prod(full_shape[index + 1:]) * bits for index in range(width))
    row_lo, row_hi = box[width - 1]
    row_stride = outer_strides[-1]
    rows_per_alignment = _BITS_PER_BYTE // gcd(_BITS_PER_BYTE, row_stride)
    runs = []
    for indices in product(*(range(start, end) for start, end in box[:width - 1])):
        outer = sum(index * step for index, step in zip(indices, outer_strides[:-1], strict=True))
        for row in range(row_lo, min(row_hi, row_lo + rows_per_alignment)):
            base_bit = outer + row * row_stride + start_bit
            byte_width = (base_bit % _BITS_PER_BYTE + row_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE
            rows = (row_hi - row + rows_per_alignment - 1) // rows_per_alignment
            runs.append(RegionAddressRun(
                base_bit // _BITS_PER_BYTE, row_stride * rows_per_alignment // _BITS_PER_BYTE, rows, byte_width,
            ))
    return tuple(runs)


@dataclass(frozen=True, slots=True)
class SemanticWorkItem:
    work_id: str
    kind: SemanticWorkKind
    dtype: DTypeCode
    logical_ops: int
    admitted_engines: tuple[MatrixEngine, ...] = ("cube",)
    admissible_schedulers: tuple[str, ...] = ("dataparallel",)
    inline_epilogue_absorbable: bool = False
    die: int = 0
    replica: int = 0
    pp_stage: int = 0

    @property
    def eligible_engines(self) -> tuple[str, ...]:
        return self.admitted_engines

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "semantic_work_item_dtype")
        if (
            not self.work_id or type(self.logical_ops) is not int or self.logical_ops < 0
            or not self.admitted_engines or not set(self.admitted_engines) <= {"cube", "aiv_simd", "aiv_simt"}
            or not self.admissible_schedulers
            or type(self.inline_epilogue_absorbable) is not bool
            or any(type(index) is not int or index < 0 for index in (self.die, self.replica, self.pp_stage))
            or self.kind not in _WORK_KINDS
        ):
            raise ModelingError(f"template_semantic_work_invalid:{self.work_id}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "work_id": encode(self.work_id),
            "kind": encode(self.kind),
            "dtype": encode(self.dtype),
            "logical_ops": encode(self.logical_ops),
            "admitted_engines": encode(self.admitted_engines),
            "admissible_schedulers": encode(self.admissible_schedulers),
            "inline_epilogue_absorbable": encode(self.inline_epilogue_absorbable),
            "die": encode(self.die),
            "replica": encode(self.replica),
            "pp_stage": encode(self.pp_stage),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.work_id), wire(self.kind), wire(self.dtype), wire(self.logical_ops),
            wire(self.admitted_engines), wire(self.admissible_schedulers), wire(self.inline_epilogue_absorbable),
            wire(self.die), wire(self.replica), wire(self.pp_stage),
        )


def _require_nonnegative_ints(values: tuple[int, ...], reason: str) -> None:
    for value in values:
        if type(value) is not int or value < 0:
            raise ModelingError(reason)


@dataclass(frozen=True, slots=True)
class SubgraphOwnerKey:
    replica: int
    pp_stage: int
    die: int

    def __post_init__(self) -> None:
        _require_nonnegative_ints((self.replica, self.pp_stage, self.die), "subgraph_owner_invalid")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "replica": encode(self.replica),
            "pp_stage": encode(self.pp_stage),
            "die": encode(self.die),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.replica), wire(self.pp_stage), wire(self.die))


@dataclass(frozen=True, slots=True)
class SubgraphScaleDemand:
    role: str
    format_id: str
    scale_domain: str
    required_logical_scale_bytes: int
    required_physical_scale_bytes: int
    group_size: int = 32
    pack_multiple: int = 1
    binding: Slot[PortName] = EMPTY_SLOT
    address_runs: tuple[RegionAddressRun, ...] = ()

    def __post_init__(self) -> None:
        _require_nonnegative_ints(
            (self.required_logical_scale_bytes, self.required_physical_scale_bytes,
             self.group_size, self.pack_multiple),
            f"subgraph_scale_demand_invalid:{self.role}",
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "role": encode(self.role),
            "format_id": encode(self.format_id),
            "binding": encode(self.binding),
            "address_runs": encode(self.address_runs),
            "scale_domain": encode(self.scale_domain),
            "required_logical_scale_bytes": encode(self.required_logical_scale_bytes),
            "required_physical_scale_bytes": encode(self.required_physical_scale_bytes),
            "group_size": encode(self.group_size),
            "pack_multiple": encode(self.pack_multiple),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.role), wire(self.format_id), wire(self.binding), wire(self.address_runs),
            wire(self.scale_domain), wire(self.required_logical_scale_bytes), wire(self.required_physical_scale_bytes),
            wire(self.group_size), wire(self.pack_multiple),
        )


def active_group_scale_runs(rows: tuple[int, ...], scale_bytes: int) -> tuple[RegionAddressRun, ...]:
    active = tuple(index for index, count in enumerate(rows) if count > 0)
    if not active or not scale_bytes:
        return ()
    width, remainder = divmod(scale_bytes, len(active))
    if remainder:
        return ()
    return tuple(RegionAddressRun(index * width, width, 1, width) for index in active)


@dataclass(frozen=True, slots=True)
class PrecisionTransition:
    src_dtype: DTypeCode
    dst_dtype: DTypeCode

    def __post_init__(self) -> None:
        _require_dtype_code(self.src_dtype, "precision_transition_src_dtype")
        _require_dtype_code(self.dst_dtype, "precision_transition_dst_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"src_dtype": encode(self.src_dtype), "dst_dtype": encode(self.dst_dtype)}

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.src_dtype), wire(self.dst_dtype))


@dataclass(frozen=True, slots=True)
class SubgraphDemandEntry:
    """Demand for one semantic role of one source on one owner."""

    replica: int
    pp_stage: int
    die: int
    source_id: str
    semantic_role: str
    required_aic_flops: int = 0
    required_aiv_ops: int = 0
    required_payload_bytes: int = 0
    required_scale_bytes: int = 0
    scale_demands: tuple[SubgraphScaleDemand, ...] = ()
    address_runs: tuple[RegionAddressRun, ...] = ()
    precision_transitions: tuple[PrecisionTransition, ...] = ()
    semantic_work: tuple[SemanticWorkItem, ...] = ()
    payload_dtype: DTypeCode | Literal[""] = ""
    payload_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    bound_output_port: str = ""
    payload_prefix_view: bool = False

    def __post_init__(self) -> None:
        _require_optional_dtype_code(self.payload_dtype, "subgraph_demand_entry_payload_dtype")
        _require_nonnegative_ints(
            (self.replica, self.pp_stage, self.die, self.required_aic_flops, self.required_aiv_ops,
             self.required_payload_bytes, self.required_scale_bytes),
            f"subgraph_demand_invalid:{self.source_id}:{self.semantic_role}",
        )

    @property
    def has_positive_work_demand(self) -> bool:
        return self.required_aic_flops > 0 or self.required_aiv_ops > 0

    @property
    def has_positive_scale_demand(self) -> bool:
        return self.required_scale_bytes > 0

    @property
    def requires_work_coverage(self) -> bool:
        return bool(
            self.has_positive_work_demand or self.has_positive_scale_demand or self.precision_transitions
            or self.required_payload_bytes or self.address_runs or any(item.logical_ops for item in self.semantic_work)
        )

    @property
    def owner_key(self) -> SubgraphOwnerKey:
        return SubgraphOwnerKey(self.replica, self.pp_stage, self.die)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "replica": encode(self.replica),
            "pp_stage": encode(self.pp_stage),
            "die": encode(self.die),
            "source_id": encode(self.source_id),
            "semantic_role": encode(self.semantic_role),
            "required_aic_flops": encode(self.required_aic_flops),
            "required_aiv_ops": encode(self.required_aiv_ops),
            "required_payload_bytes": encode(self.required_payload_bytes),
            "required_scale_bytes": encode(self.required_scale_bytes),
            "scale_demands": encode(self.scale_demands),
            "address_runs": encode(self.address_runs),
            "precision_transitions": encode(self.precision_transitions),
            "semantic_work": encode(self.semantic_work),
            "payload_dtype": encode(self.payload_dtype),
            "payload_shape": encode(self.payload_shape),
            "bound_output_port": encode(self.bound_output_port),
            "payload_prefix_view": encode(self.payload_prefix_view),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.replica), wire(self.pp_stage), wire(self.die), wire(self.source_id), wire(self.semantic_role),
            wire(self.required_aic_flops), wire(self.required_aiv_ops), wire(self.required_payload_bytes),
            wire(self.required_scale_bytes), wire(self.scale_demands), wire(self.address_runs),
            wire(self.precision_transitions), wire(self.semantic_work), wire(self.payload_dtype),
            wire(self.payload_shape), wire(self.bound_output_port), wire(self.payload_prefix_view),
        )


_CONSTRUCTING_DEMAND: ContextVar[
    tuple[tuple[SubgraphDemandEntry, ...], tuple[tuple[OccurrenceKey, OccurrenceKey], ...], str] | None
] = ContextVar("constructing_subgraph_demand", default=None)


def _demand_digest(
    entries: tuple[SubgraphDemandEntry, ...], lineage: tuple[tuple[OccurrenceKey, OccurrenceKey], ...],
) -> str:
    constructing = _CONSTRUCTING_DEMAND.get()
    if constructing is not None and entries is constructing[0] and lineage is constructing[1]:
        return constructing[2]
    return canonical_sha256((entries, lineage)) if lineage else canonical_sha256(entries)


@dataclass(frozen=True, slots=True)
class SubgraphDemandLedger:
    entries: tuple[SubgraphDemandEntry, ...]
    ledger_sha256: str
    lineage: tuple[tuple[OccurrenceKey, OccurrenceKey], ...] = ()

    @classmethod
    def from_entries(
        cls, entries: tuple[SubgraphDemandEntry, ...], *,
        lineage: tuple[tuple[OccurrenceKey, OccurrenceKey], ...] = (),
    ) -> SubgraphDemandLedger:
        digest = _demand_digest(entries, lineage)
        token = _CONSTRUCTING_DEMAND.set((entries, lineage, digest))
        try:
            return cls(entries, digest, lineage)
        finally:
            _CONSTRUCTING_DEMAND.reset(token)

    def __post_init__(self) -> None:
        keys = {(entry.owner_key, entry.source_id, entry.semantic_role) for entry in self.entries}
        if len(keys) != len(self.entries):
            raise ModelingError("subgraph_demand_entry_duplicate")
        if self.ledger_sha256 != _demand_digest(self.entries, self.lineage):
            raise ModelingError("subgraph_demand_ledger_sha256_mismatch")

    def entries_for_owner(self, replica: int, pp_stage: int, die: int) -> tuple[SubgraphDemandEntry, ...]:
        owner = SubgraphOwnerKey(replica, pp_stage, die)
        return tuple(entry for entry in self.entries if entry.owner_key == owner)

    def demand_for(
        self, replica: int, pp_stage: int, die: int, source_id: str,
    ) -> tuple[SubgraphDemandEntry, ...]:
        """Return all semantic roles for this source on the given owner."""
        return tuple(
            entry for entry in self.entries_for_owner(replica, pp_stage, die)
            if entry.source_id == source_id
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "entries": encode(self.entries),
            "ledger_sha256": encode(self.ledger_sha256),
            "lineage": encode(self.lineage),
        }


@dataclass(frozen=True, slots=True)
class SubgraphConservationViolation:
    code: str
    replica: int
    pp_stage: int
    die: int
    source_id: str
    semantic_role: str
    required_value: int
    supplied_value: int
    detail: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "code": encode(self.code),
            "replica": encode(self.replica),
            "pp_stage": encode(self.pp_stage),
            "die": encode(self.die),
            "source_id": encode(self.source_id),
            "semantic_role": encode(self.semantic_role),
            "required_value": encode(self.required_value),
            "supplied_value": encode(self.supplied_value),
            "detail": encode(self.detail),
        }


@dataclass(frozen=True, slots=True)
class SubgraphConservationReceipt:
    provenance_tier: ProvenanceTier
    enforcement_mode: ConservationEnforcementMode
    demand_ledger_sha256: str
    five_tuple: Slot[FiveTupleKey] = EMPTY_SLOT
    checked_entries: int = 0
    violations: tuple[SubgraphConservationViolation, ...] = ()
    receipt_sha256: str = field(kw_only=True)

    @classmethod
    def from_violations(
        cls, provenance_tier: ProvenanceTier, enforcement_mode: ConservationEnforcementMode,
        demand_ledger_sha256: str, five_tuple: Slot[FiveTupleKey], checked_entries: int,
        violations: tuple[SubgraphConservationViolation, ...],
    ) -> SubgraphConservationReceipt:
        digest = canonical_sha256((
            provenance_tier.value, enforcement_mode, demand_ledger_sha256, five_tuple, checked_entries, violations,
        ))
        return cls(provenance_tier, enforcement_mode, demand_ledger_sha256, five_tuple,
                   checked_entries, violations, receipt_sha256=digest)

    def __post_init__(self) -> None:
        if not isinstance(self.provenance_tier, ProvenanceTier):
            raise ModelingError("subgraph_conservation_provenance_invalid")
        if self.enforcement_mode not in ("strict_fail_closed", "probe_record_only"):
            raise ModelingError(f"subgraph_conservation_mode_invalid:{self.enforcement_mode}")
        _require_nonnegative_ints((self.checked_entries,), "subgraph_conservation_checked_entries_invalid")
        digest = canonical_sha256((
            self.provenance_tier.value, self.enforcement_mode, self.demand_ledger_sha256,
            self.five_tuple, self.checked_entries, self.violations,
        ))
        if self.receipt_sha256 != digest:
            raise ModelingError("subgraph_conservation_receipt_sha256_mismatch")

    @property
    def is_clean(self) -> bool:
        return len(self.violations) == 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "provenance_tier": encode(self.provenance_tier.value),
            "enforcement_mode": encode(self.enforcement_mode),
            "demand_ledger_sha256": encode(self.demand_ledger_sha256),
            "five_tuple": encode(self.five_tuple),
            "checked_entries": encode(self.checked_entries),
            "violations": encode(self.violations),
            "receipt_sha256": encode(self.receipt_sha256),
        }


def verify_declared_work_and_scale_conservation(
    ledger: SubgraphDemandLedger,
    supplied_aic_flops_by_key: Mapping[_SourceKey, int],
    supplied_aiv_ops_by_key: Mapping[_SourceKey, int],
    supplied_scale_bytes_by_key: Mapping[_SourceKey, int],
    *,
    provenance_tier: ProvenanceTier = ProvenanceTier.SEALED_SIMULATION,
    five_tuple: Slot[FiveTupleKey] = EMPTY_SLOT,
    enforcement_mode: ConservationEnforcementMode = "strict_fail_closed",
) -> SubgraphConservationReceipt:
    """Credit source-level supply once across its positive-demand roles in ledger order."""
    remaining_aic = dict(supplied_aic_flops_by_key)
    remaining_aiv = dict(supplied_aiv_ops_by_key)
    remaining_scale = dict(supplied_scale_bytes_by_key)
    violations: list[SubgraphConservationViolation] = []
    for entry in ledger.entries:
        if not (entry.has_positive_work_demand or entry.has_positive_scale_demand):
            continue
        key = (entry.replica, entry.pp_stage, entry.die, entry.source_id)
        for code, required, remaining in (
            ("aic_flops_deficit", entry.required_aic_flops, remaining_aic),
            ("aiv_ops_deficit", entry.required_aiv_ops, remaining_aiv),
            ("scale_bytes_deficit", entry.required_scale_bytes, remaining_scale),
        ):
            if required == 0:
                continue
            if key not in remaining:
                remaining[key] = 0
            supplied = remaining[key]
            _require_nonnegative_ints((supplied,), f"subgraph_supply_invalid:{key}:{code}")
            if supplied < required:
                violations.append(SubgraphConservationViolation(
                    code, *key, entry.semantic_role, required, supplied,
                ))
            remaining[key] = max(0, supplied - required)
    return _conservation_receipt(
        ledger, violations, provenance_tier, five_tuple, enforcement_mode, "subgraph_conservation_violation",
    )


@dataclass(frozen=True, slots=True)
class SemanticWorkCapacity:
    kind: SemanticWorkKind
    dtype: DTypeCode
    logical_ops: int

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "semantic_work_capacity_dtype")
        if self.kind not in _WORK_KINDS:
            raise ModelingError(f"subgraph_work_capacity_invalid:{self.kind}:{self.dtype}")
        _require_nonnegative_ints((self.logical_ops,), f"subgraph_work_capacity_invalid:{self.kind}")


@dataclass(frozen=True, slots=True)
class SubgraphDemandCoverage:
    source_id: str
    semantic_role: str
    scale_bytes: int = 0
    payload_bytes: int = 0
    address_runs: tuple[RegionAddressRun, ...] = ()
    payload_dtype: DTypeCode | Literal[""] = ""
    payload_shape: Slot[tuple[int, ...]] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _require_optional_dtype_code(self.payload_dtype, "subgraph_demand_coverage_payload_dtype")


@dataclass(frozen=True, slots=True)
class SubgraphKernelSupply:
    """One kernel's ABI-backed budget and the source roles it claims on its owner."""

    occurrence_key: OccurrenceKey
    abi_id: str
    spec_kind: str
    source_logical_ids: tuple[str, ...]
    covered_demands: tuple[SubgraphDemandCoverage, ...]
    work: tuple[SemanticWorkCapacity, ...] = ()
    precision_transitions: tuple[PrecisionTransition, ...] = ()
    is_transport_only: bool = False
    is_generic_vector: bool = False

    def __post_init__(self) -> None:
        replica, stage, die, op_id = self.occurrence_key
        _require_nonnegative_ints((replica, stage, die), "subgraph_kernel_supply_invalid")
        if not (op_id and self.abi_id and self.spec_kind):
            raise ModelingError(f"subgraph_kernel_supply_invalid:{self.occurrence_key}")


def _verify_covered_entry(
    entry: SubgraphDemandEntry, supply: SubgraphKernelSupply,
    work: dict[tuple[SemanticWorkKind, DTypeCode], int], claim: SubgraphDemandCoverage,
    transitions: set[PrecisionTransition],
) -> Iterable[SubgraphConservationViolation]:
    owner: tuple[int, int, int] = entry.replica, entry.pp_stage, entry.die
    key = (*owner, entry.source_id, entry.semantic_role)
    matrix_ops = vector_ops = 0
    for item in entry.semantic_work:
        if not item.logical_ops:
            continue
        if (item.replica, item.pp_stage, item.die) != owner:
            yield SubgraphConservationViolation(
                "semantic_work_owner_mismatch", *key, item.logical_ops, 0, item.work_id,
            )
            continue
        if item.kind in MATRIX_WORK_KINDS:
            matrix_ops += item.logical_ops
        elif item.kind != "matrix_epilogue":
            vector_ops += item.logical_ops
        work_key = item.kind, item.dtype
        prohibited = supply.is_transport_only or (item.kind in CUBE_WORK_KINDS and (
            supply.is_generic_vector or supply.spec_kind in {"collective", "vector_norm"}
        ))
        available = work[work_key] if not prohibited and work_key in work else 0
        credited = min(available, item.logical_ops)
        if credited:
            work[work_key] = available - credited
        if credited < item.logical_ops:
            yield SubgraphConservationViolation(
                "ineligible_compute_supply" if prohibited else "semantic_work_deficit",
                *key, item.logical_ops, credited, f"{item.kind}:{item.dtype}:{supply.abi_id}",
            )
    if matrix_ops != entry.required_aic_flops or vector_ops != entry.required_aiv_ops:
        yield SubgraphConservationViolation(
            "untyped_work_demand", *key, entry.required_aic_flops + entry.required_aiv_ops,
            matrix_ops + vector_ops,
        )
    if claim.scale_bytes < entry.required_scale_bytes:
        yield SubgraphConservationViolation("scale_bytes_deficit", *key, entry.required_scale_bytes, claim.scale_bytes)
    if claim.payload_bytes < entry.required_payload_bytes:
        yield SubgraphConservationViolation("payload_bytes_deficit", *key, entry.required_payload_bytes, claim.payload_bytes)
    if entry.payload_dtype and (entry.payload_dtype, entry.payload_shape) != (claim.payload_dtype, claim.payload_shape):
        yield SubgraphConservationViolation("payload_geometry_mismatch", *key, 1, 0)
    if entry.address_runs and entry.address_runs != claim.address_runs:
        yield SubgraphConservationViolation(
            "address_runs_mismatch", *key, len(entry.address_runs), len(claim.address_runs),
        )
    for transition in entry.precision_transitions:
        if transition not in transitions:
            yield SubgraphConservationViolation(
                "precision_transition_missing", *key, 1, 0, f"{transition.src_dtype}:{transition.dst_dtype}",
            )


def verify_post_lowering_work_conservation(
    ledger: SubgraphDemandLedger, supplies: Iterable[SubgraphKernelSupply], *,
    provenance_tier: ProvenanceTier = ProvenanceTier.SEALED_SIMULATION,
    five_tuple: Slot[FiveTupleKey] = EMPTY_SLOT,
    enforcement_mode: ConservationEnforcementMode = "strict_fail_closed",
) -> SubgraphConservationReceipt:
    """Allocate each positive source role once and debit the claiming kernel's shared budget."""
    required = {
        (entry.replica, entry.pp_stage, entry.die, entry.source_id, entry.semantic_role): entry
        for entry in ledger.entries
        if entry.requires_work_coverage
    }
    seen: set[OccurrenceKey] = set()
    covered: set[tuple[int, int, int, str, str]] = set()
    violations: list[SubgraphConservationViolation] = []
    for supply in supplies:
        replica, stage, die, op_id = supply.occurrence_key
        if supply.occurrence_key in seen:
            violations.append(SubgraphConservationViolation(
                "duplicate_kernel_supply", replica, stage, die, op_id, "supply", 1, 2, supply.abi_id,
            ))
            continue
        seen.add(supply.occurrence_key)
        source_ids = set(supply.source_logical_ids)
        work: dict[tuple[SemanticWorkKind, DTypeCode], int] = {}
        for capacity in supply.work:
            work_key = capacity.kind, capacity.dtype
            work[work_key] = work.get(work_key, 0) + capacity.logical_ops
        transitions = set(supply.precision_transitions)
        for claim in supply.covered_demands:
            key = replica, stage, die, claim.source_id, claim.semantic_role
            entry = required.get(key)
            if entry is None or claim.source_id not in source_ids:
                violations.append(SubgraphConservationViolation("invalid_demand_coverage", *key, 0, 1, op_id))
                continue
            if key in covered:
                violations.append(SubgraphConservationViolation("duplicate_demand_coverage", *key, 1, 2, op_id))
                continue
            covered.add(key)
            violations.extend(_verify_covered_entry(entry, supply, work, claim, transitions))
    for key, entry in required.items():
        if key not in covered:
            violations.append(SubgraphConservationViolation(
                "missing_demand_coverage", *key,
                entry.required_aic_flops + entry.required_aiv_ops + entry.required_scale_bytes + entry.required_payload_bytes
                or sum(item.logical_ops for item in entry.semantic_work)
                or len(entry.precision_transitions), 0,
            ))
    return _conservation_receipt(
        ledger, violations, provenance_tier, five_tuple, enforcement_mode, "post_lowering_work_conservation_violation",
    )


def _conservation_receipt(
    ledger: SubgraphDemandLedger, violations: list[SubgraphConservationViolation],
    provenance_tier: ProvenanceTier, five_tuple: Slot[FiveTupleKey],
    enforcement_mode: ConservationEnforcementMode, error_prefix: str,
) -> SubgraphConservationReceipt:
    receipt = SubgraphConservationReceipt.from_violations(
        provenance_tier, enforcement_mode, ledger.ledger_sha256, five_tuple,
        len(ledger.entries), tuple(violations),
    )
    if enforcement_mode == "strict_fail_closed" and not receipt.is_clean:
        violation = receipt.violations[0]
        raise ModelingError(
            f"{error_prefix}:{violation.code}:"
            f"replica={violation.replica}:stage={violation.pp_stage}:die={violation.die}:"
            f"source={violation.source_id}:role={violation.semantic_role}:"
            f"required={violation.required_value}:supplied={violation.supplied_value}"
        )
    return receipt
