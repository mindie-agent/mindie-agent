# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed physical mechanism declarations shared by planning and execution.

[Role] Carry the memory hierarchy, matrix policy, attention/indexer/vector and
  collective declarations that turn tensor work into finite physical stages.
[Invariants] A mechanism record is immutable and serializable. It never carries
  measured latency, model labels or a fallback rate. Device identity includes
  the complete signature, so program and mapping caches cannot alias two
  physical declarations. Output policies are capability-validated against the
  declared ``ComputeArchSpec`` (``l0c_to_ub`` requires a declared ``l0c->ub``
  route), and shared L2 enforces ``buffer_units.l2 == 1``.
[Timeouts & Locks] Pure parsing of bounded mappings; no I/O, locks or devices.
[Side-Effect Policy] Returns new immutable records; caller mappings are copied.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Literal

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.json_wire import WireEncoder

from .common import ModelingError
from .compute_arch import ComputeArchSpec
from .overrides import Override

PAIR_LEN = 2
TRIPLE_LEN = 3
DEFAULT_CACHE_LINE_BYTES = 128
DEFAULT_L2_EFFECTIVE_FRACTION = 0.75
DAV_2201_PRESET = "npu_arch_2201"
DAV_3510_PRESET = "npu_arch_3510"
DAV_3510_BODY_CANDIDATES = (
    (256, 256, 64),
    (128, 256, 128),
    (256, 128, 128),
    (128, 256, 64),
    (128, 128, 128),
    (128, 128, 64),
    (64, 256, 128),
    (64, 128, 128),
    (32, 128, 256),
    (32, 128, 128),
    (32, 64, 256),
    (32, 32, 256),
    (16, 128, 256),
    (16, 64, 256),
)
DEFAULT_BASE_TILES = ((128, 128), (128, 256), (256, 128), (256, 256))
DAV_2201_BASE_TILES = ((128, 128), (128, 256), (256, 128))
DEFAULT_REFILL_K_TILES = (64, 128, 256)
DAV_2201_REFILL_K_TILES = (64, 128, 256)
DEFAULT_MAPPED_REFILL_K_TILES = (64, 128)
DAV_2201_MAPPED_REFILL_K_TILES = (64, 128)
DEFAULT_SPLIT_K_CANDIDATES = (1, 2, 4, 8, 16, 32)
DAV_2201_SPLIT_K_CANDIDATES = (1, 2, 4, 8, 16, 24)
DEFAULT_MIN_K_PER_SPLIT = 64
DEFAULT_INPUT_SLOTS = 2
DEFAULT_COMPUTE_SLOTS = 2
DEFAULT_SWIZZLE_WINDOWS = ((1, 1), (2, 8), (4, 8))
DAV_2201_SWIZZLE_WINDOWS = ((1, 1), (2, 8), (4, 6))
DEFAULT_OUTPUT_PATHS = ("gm", "onchip_reduce")
DAV_3510_OUTPUT_PATHS = ("gm", "l0c_to_ub", "onchip_reduce")
DAV_2201_OUTPUT_PATHS = ("gm", "onchip_reduce")
DEFAULT_MICRO_TILES = {
    "bf16": ((128, 128, 128), (64, 64, 128), (16, 16, 16)),
    "fp16": ((128, 128, 128), (64, 64, 128), (16, 16, 16)),
    "fp32": ((128, 128, 64), (64, 64, 64), (16, 16, 16)),
    "int8": ((128, 128, 128), (64, 64, 128), (16, 16, 32)),
    "fp8": ((128, 128, 128), (64, 64, 128), (16, 16, 32)),
}
DAV_2201_MICRO_TILES = {
    key: value for key, value in DEFAULT_MICRO_TILES.items() if key != "fp8"
}
MECHANISM_SECTIONS = (
    "memory_hierarchy", "matrix", "attention", "indexer", "vector", "collective",
)
OUTPUT_PATH_ROUTES = {
    "gm": ("l0c", "gm"),
    "l0c_to_ub": ("l0c", "ub"),
}
ONCHIP_REDUCE_OUTPUT_PATH = "onchip_reduce"
LOCAL_ACCUMULATION_OUTPUT_PATHS = frozenset({ONCHIP_REDUCE_OUTPUT_PATH})
SHARED_L2_BUFFER_UNITS = 1


_EMPTY_BUFFER_UNITS: Mapping[str, int] = MappingProxyType({})
MicroTiles = Mapping[str, tuple[tuple[int, int, int], ...]]
ProvenanceSignature = tuple[tuple[str, str], ...]
MemoryHierarchySignature = tuple[int, float, int, bool, ProvenanceSignature]
MatrixPolicySignature = tuple[
    tuple[tuple[int, int], ...], tuple[int, ...], tuple[tuple[str, tuple[tuple[int, int, int], ...]], ...],
    int, int, tuple[int, ...], int, tuple[tuple[int, int], ...], tuple[str, ...],
    tuple[int, ...], tuple[tuple[int, int, int], ...],
]


def _document(value: JsonValue, reason: str = "physical_mechanism_mapping_required") -> JsonObject:
    if not isinstance(value, dict):
        raise ModelingError(reason)
    return value


def _items(value: JsonValue, name: str) -> Sequence[JsonValue]:
    if not isinstance(value, list):
        raise ModelingError(f"physical_mechanism_sequence_required:{name}")
    return value


def _integer(value: JsonValue, name: str) -> int:
    if not isinstance(value, (int, float, str)):
        raise ModelingError(f"physical_mechanism_integer_required:{name}")
    return int(value)


def _positive_int(value: JsonValue, name: str) -> int:
    if isinstance(value, bool) or (parsed := _integer(value, name)) < 1:
        raise ModelingError(f"physical_mechanism_positive_integer_required:{name}")
    return parsed


def _fraction(value: JsonValue, name: str) -> float:
    if not isinstance(value, (int, float, str)):
        raise ModelingError(f"physical_mechanism_fraction_invalid:{name}")
    parsed = float(value)
    if not isfinite(parsed) or parsed <= 0 or parsed > 1:
        raise ModelingError(f"physical_mechanism_fraction_invalid:{name}")
    return parsed


def _pairs(value: JsonValue, name: str) -> tuple[tuple[int, int], ...]:
    result = []
    for item in _items(value, name):
        elements = _items(item, name)
        if len(elements) != PAIR_LEN:
            raise ModelingError(f"physical_mechanism_pair_required:{name}")
        result.append((_positive_int(elements[0], name), _positive_int(elements[1], name)))
    if not result:
        raise ModelingError(f"physical_mechanism_pair_list_empty:{name}")
    return tuple(result)


def _triples(value: JsonValue, name: str) -> tuple[tuple[int, int, int], ...]:
    result = []
    for item in _items(value, name):
        elements = _items(item, name)
        if len(elements) != TRIPLE_LEN:
            raise ModelingError(f"physical_mechanism_triple_required:{name}")
        result.append((_positive_int(elements[0], name), _positive_int(elements[1], name),
                       _positive_int(elements[2], name)))
    if not result:
        raise ModelingError(f"physical_mechanism_triple_list_empty:{name}")
    return tuple(result)


@dataclass(frozen=True)
class MemoryHierarchySpec:
    l2_capacity_bytes: int
    l2_effective_fraction: float
    cache_line_bytes: int
    write_allocate: bool
    provenance: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.l2_capacity_bytes < 0:
            raise ModelingError("physical_mechanism_l2_capacity_negative")
        _positive_int(self.cache_line_bytes, "cache_line_bytes")
        _fraction(self.l2_effective_fraction, "l2_effective_fraction")

    @property
    def effective_l2_bytes(self) -> float:
        return float(self.l2_capacity_bytes) * self.l2_effective_fraction

    def to_dict(self) -> JsonObject:
        return {
            "l2_capacity_bytes": self.l2_capacity_bytes,
            "l2_effective_fraction": self.l2_effective_fraction,
            "cache_line_bytes": self.cache_line_bytes,
            "write_allocate": self.write_allocate,
            "provenance": dict(self.provenance),
        }

    @property
    def signature(self) -> MemoryHierarchySignature:
        return (self.l2_capacity_bytes, self.l2_effective_fraction,
                self.cache_line_bytes, self.write_allocate,
                tuple(sorted((str(k), repr(v)) for k, v in self.provenance.items())))

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cache_line_bytes": encode(self.cache_line_bytes),
            "l2_capacity_bytes": encode(self.l2_capacity_bytes),
            "l2_effective_fraction": encode(self.l2_effective_fraction),
            "provenance": encode(self.provenance),
            "write_allocate": encode(self.write_allocate),
        }


@dataclass(frozen=True)
class MatrixPolicySpec:
    base_tiles: tuple[tuple[int, int], ...]
    refill_k_tiles: tuple[int, ...]
    micro_tiles_by_dtype: Mapping[str, tuple[tuple[int, int, int], ...]]
    input_slots: int
    compute_slots: int
    split_k_candidates: tuple[int, ...]
    min_k_per_split: int
    swizzle_windows: tuple[tuple[int, int], ...]
    supported_output_paths: tuple[str, ...]
    mapped_refill_k_tiles: tuple[int, ...] = DEFAULT_MAPPED_REFILL_K_TILES
    body_candidates: tuple[tuple[int, int, int], ...] = ()

    def __post_init__(self) -> None:
        if not self.base_tiles or not self.swizzle_windows:
            raise ModelingError("physical_mechanism_matrix_geometry_empty")
        if not self.micro_tiles_by_dtype or any(not tiles for tiles in self.micro_tiles_by_dtype.values()):
            raise ModelingError("physical_mechanism_micro_tiles_empty")
        for name, values in (
            ("base_tiles", tuple(value for tile in self.base_tiles for value in tile)),
            ("swizzle_windows", tuple(value for pair in self.swizzle_windows for value in pair)),
            ("micro_tiles", tuple(value for tiles in self.micro_tiles_by_dtype.values()
                                  for tile in tiles for value in tile)),
            ("body_candidates", tuple(value for tile in self.body_candidates for value in tile)),
            ("refill_k_tiles", self.refill_k_tiles), ("split_k_candidates", self.split_k_candidates),
            ("mapped_refill_k_tiles", self.mapped_refill_k_tiles),
        ):
            for value in values:
                _positive_int(value, name)
        _positive_int(self.input_slots, "input_slots")
        _positive_int(self.compute_slots, "compute_slots")
        _positive_int(self.min_k_per_split, "min_k_per_split")
        if not self.supported_output_paths:
            raise ModelingError("physical_mechanism_output_paths_empty")
        if not self.mapped_refill_k_tiles:
            raise ModelingError("physical_mechanism_mapped_refill_tiles_empty")
        missing = sorted(set(self.mapped_refill_k_tiles) - set(self.refill_k_tiles))
        if missing:
            raise ModelingError(f"physical_mechanism_mapped_refill_not_declared:{missing[0]}")
        if 1 not in self.split_k_candidates:
            raise ModelingError("physical_mechanism_split_k_requires_unity")

    def validate_capabilities(
        self, compute_arch: Slot[ComputeArchSpec] = EMPTY_SLOT,
        *, buffer_units: Mapping[str, int] = _EMPTY_BUFFER_UNITS,
    ) -> None:
        """Reject matrix schedules the declared compute architecture cannot host."""
        if compute_arch.present:
            arch = compute_arch.value
            if arch.has_native_modes():
                for dtype in sorted(self.micro_tiles_by_dtype):
                    if not arch.supports_native("matrix", dtype):
                        raise ModelingError(f"matrix_policy_dtype_not_native:{dtype}")
            for path in self.supported_output_paths:
                route = OUTPUT_PATH_ROUTES.get(path)
                if route is None:
                    if path not in LOCAL_ACCUMULATION_OUTPUT_PATHS:
                        raise ModelingError(f"matrix_policy_output_path_unknown:{path}")
                    continue
                if not arch.path(route[0], route[1]).found:
                    raise ModelingError(f"matrix_policy_output_path_unsupported:{path}:{route[0]}->{route[1]}")
        if "l2" in buffer_units and int(buffer_units["l2"]) != SHARED_L2_BUFFER_UNITS:
            raise ModelingError("shared_l2_buffer_requires_one_die_owner")

    @property
    def signature(self) -> MatrixPolicySignature:
        return (
            tuple(self.base_tiles), tuple(self.refill_k_tiles),
            tuple((key, tuple(value)) for key, value in
                  sorted(self.micro_tiles_by_dtype.items())),
            self.input_slots, self.compute_slots,
            tuple(self.split_k_candidates), self.min_k_per_split,
            tuple(self.swizzle_windows), tuple(self.supported_output_paths),
            tuple(self.mapped_refill_k_tiles), tuple(self.body_candidates),
        )

    def to_dict(self) -> JsonObject:
        result: JsonObject = {
            "base_tiles": [list(value) for value in self.base_tiles],
            "refill_k_tiles": list(self.refill_k_tiles),
            "micro_tiles_by_dtype": {key: [list(value) for value in values]
                                     for key, values in self.micro_tiles_by_dtype.items()},
            "input_slots": self.input_slots,
            "compute_slots": self.compute_slots,
            "split_k_candidates": list(self.split_k_candidates),
            "min_k_per_split": self.min_k_per_split,
            "swizzle_windows": [list(value) for value in self.swizzle_windows],
            "supported_output_paths": list(self.supported_output_paths),
        }
        if self.mapped_refill_k_tiles != DEFAULT_MAPPED_REFILL_K_TILES:
            result["mapped_refill_k_tiles"] = list(self.mapped_refill_k_tiles)
        if self.body_candidates:
            result["body_candidates"] = [list(value) for value in self.body_candidates]
        return result

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "base_tiles": encode(self.base_tiles),
            "body_candidates": encode(self.body_candidates),
            "compute_slots": encode(self.compute_slots),
            "input_slots": encode(self.input_slots),
            "mapped_refill_k_tiles": encode(self.mapped_refill_k_tiles),
            "micro_tiles_by_dtype": encode(self.micro_tiles_by_dtype),
            "min_k_per_split": encode(self.min_k_per_split),
            "refill_k_tiles": encode(self.refill_k_tiles),
            "split_k_candidates": encode(self.split_k_candidates),
            "supported_output_paths": encode(self.supported_output_paths),
            "swizzle_windows": encode(self.swizzle_windows),
        }


@dataclass(frozen=True)
class PhysicalMechanismSpec:
    memory_hierarchy: MemoryHierarchySpec
    matrix: MatrixPolicySpec
    attention: Mapping[str, JsonValue] = field(default_factory=dict)
    indexer: Mapping[str, JsonValue] = field(default_factory=dict)
    vector: Mapping[str, JsonValue] = field(default_factory=dict)
    collective: Mapping[str, JsonValue] = field(default_factory=dict)

    @property
    def signature(self) -> tuple[
        MemoryHierarchySignature, MatrixPolicySignature, tuple[tuple[str, ProvenanceSignature], ...],
    ]:
        sections = (
            ("attention", self.attention), ("indexer", self.indexer),
            ("vector", self.vector), ("collective", self.collective),
        )
        return (
            self.memory_hierarchy.signature, self.matrix.signature,
            tuple((name, tuple(sorted((str(key), repr(value)) for key, value in section.items())))
                  for name, section in sections),
        )

    def to_dict(self) -> JsonObject:
        return {
            "memory_hierarchy": self.memory_hierarchy.to_dict(),
            "matrix": self.matrix.to_dict(),
            "attention": dict(self.attention),
            "indexer": dict(self.indexer),
            "vector": dict(self.vector),
            "collective": dict(self.collective),
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "attention": encode(self.attention),
            "collective": encode(self.collective),
            "indexer": encode(self.indexer),
            "matrix": encode(self.matrix),
            "memory_hierarchy": encode(self.memory_hierarchy),
            "vector": encode(self.vector),
        }


_UNSPECIFIED_MICRO_TILES: Override[MicroTiles] = Override.unspecified()


def default_physical_mechanisms(
    *, l2_capacity_bytes: int = 0, compute_arch: Slot[ComputeArchSpec] = EMPTY_SLOT,
    declared_micro_tiles: Override[MicroTiles] = _UNSPECIFIED_MICRO_TILES,
) -> PhysicalMechanismSpec:
    """Conservative declaration resolved against the declared architecture."""
    preset = compute_arch.value.preset if compute_arch.present else ""
    dav_2201 = preset == DAV_2201_PRESET
    has_l0c_ub = (
        compute_arch.present
        and bool(compute_arch.value.paths)
        and compute_arch.value.path("l0c", "ub").found
    )
    base_tiles = DAV_2201_BASE_TILES if dav_2201 else DEFAULT_BASE_TILES
    refills = DAV_2201_REFILL_K_TILES if dav_2201 else DEFAULT_REFILL_K_TILES
    mapped = DAV_2201_MAPPED_REFILL_K_TILES if dav_2201 else DEFAULT_MAPPED_REFILL_K_TILES
    splits = DAV_2201_SPLIT_K_CANDIDATES if dav_2201 else DEFAULT_SPLIT_K_CANDIDATES
    swizzle = DAV_2201_SWIZZLE_WINDOWS if dav_2201 else DEFAULT_SWIZZLE_WINDOWS
    paths: tuple[str, ...] = (
        DAV_2201_OUTPUT_PATHS if dav_2201
        else (DAV_3510_OUTPUT_PATHS if has_l0c_ub else DEFAULT_OUTPUT_PATHS)
    )
    micros = (
        declared_micro_tiles.value if declared_micro_tiles.specified
        else (DAV_2201_MICRO_TILES if dav_2201 else DEFAULT_MICRO_TILES)
    )
    if (not declared_micro_tiles.specified and compute_arch.present
            and compute_arch.value.has_native_modes()):
        micros = {
            dtype: tiles for dtype, tiles in micros.items()
            if compute_arch.value.supports_native("matrix", dtype)
        }
        if not micros:
            raise ModelingError("matrix_policy_no_native_matrix_dtypes")
    if compute_arch.present:
        supported = []
        for path in paths:
            if path in LOCAL_ACCUMULATION_OUTPUT_PATHS:
                supported.append(path)
                continue
            route = OUTPUT_PATH_ROUTES.get(path)
            if route is not None and compute_arch.value.path(route[0], route[1]).found:
                supported.append(path)
        paths = tuple(supported) or (ONCHIP_REDUCE_OUTPUT_PATH,)
    body_candidates = DAV_3510_BODY_CANDIDATES if preset == DAV_3510_PRESET else ()
    return PhysicalMechanismSpec(
        MemoryHierarchySpec(
            l2_capacity_bytes=max(0, int(l2_capacity_bytes)),
            l2_effective_fraction=DEFAULT_L2_EFFECTIVE_FRACTION,
            cache_line_bytes=DEFAULT_CACHE_LINE_BYTES,
            write_allocate=True,
            provenance={"basis": "legacy_profile_default", "calibrated": False},
        ),
        MatrixPolicySpec(
            base_tiles=base_tiles,
            refill_k_tiles=refills,
            micro_tiles_by_dtype=micros,
            input_slots=DEFAULT_INPUT_SLOTS,
            compute_slots=DEFAULT_COMPUTE_SLOTS,
            split_k_candidates=splits,
            min_k_per_split=DEFAULT_MIN_K_PER_SPLIT,
            swizzle_windows=swizzle,
            supported_output_paths=paths,
            mapped_refill_k_tiles=mapped,
            body_candidates=body_candidates,
        ),
    )


def _declared(section: JsonObject, name: str, default: JsonValue) -> JsonValue:
    value = section.get(name, default)
    if value is JsonNull.NULL:
        raise ModelingError(f"physical_mechanism_field_requires_value:{name}")
    return value


def parse_physical_mechanisms(
    value: JsonValue, *, fallback_l2_bytes: int = 0, compute_arch: Slot[ComputeArchSpec] = EMPTY_SLOT,
    buffer_units: Mapping[str, int] = _EMPTY_BUFFER_UNITS,
) -> PhysicalMechanismSpec:
    """Parse one device declaration, retaining strict typed validation."""
    if value is JsonNull.NULL:
        defaults = default_physical_mechanisms(l2_capacity_bytes=fallback_l2_bytes, compute_arch=compute_arch)
        defaults.matrix.validate_capabilities(compute_arch, buffer_units=buffer_units)
        return defaults
    document = _document(value, "device_physical_mechanisms_requires_mapping")
    section_error = "device_physical_mechanisms_sections_require_mapping"
    if any(document.get(section) is JsonNull.NULL for section in MECHANISM_SECTIONS):
        raise ModelingError(section_error)
    memory = _document(document.get("memory_hierarchy", {}), section_error)
    matrix = _document(document.get("matrix", {}), section_error)
    tiles: Override[MicroTiles] = Override()
    if "micro_tiles_by_dtype" in matrix:
        declared = _declared(matrix, "micro_tiles_by_dtype", {})
        tiles = Override.of({
            key: _triples(entries, f"micro_tiles:{key}") for key, entries in _document(declared).items()
        })
    defaults = default_physical_mechanisms(
        l2_capacity_bytes=fallback_l2_bytes, compute_arch=compute_arch, declared_micro_tiles=tiles,
    )
    hierarchy_default = defaults.memory_hierarchy
    provenance = memory.get("provenance", dict(hierarchy_default.provenance))
    hierarchy = MemoryHierarchySpec(
        l2_capacity_bytes=max(0, _integer(memory.get("l2_capacity_bytes", hierarchy_default.l2_capacity_bytes),
                                          "l2_capacity_bytes")),
        l2_effective_fraction=_fraction(
            memory.get("l2_effective_fraction", hierarchy_default.l2_effective_fraction), "l2_effective_fraction"),
        cache_line_bytes=_integer(memory.get("cache_line_bytes", hierarchy_default.cache_line_bytes), "cache_line_bytes"),
        write_allocate=bool(memory.get("write_allocate", hierarchy_default.write_allocate)),
        provenance={} if provenance is JsonNull.NULL else _document(provenance),
    )
    default = defaults.matrix
    base_tiles = _pairs(matrix["base_tiles"], "base_tiles") if "base_tiles" in matrix else default.base_tiles
    swizzle = (_pairs(matrix["swizzle_windows"], "swizzle_windows")
               if "swizzle_windows" in matrix else default.swizzle_windows)
    refills = tuple(_positive_int(item, "refill_k_tiles") for item in _items(
        _declared(matrix, "refill_k_tiles", list(default.refill_k_tiles)), "refill_k_tiles"))
    splits = tuple(sorted({_positive_int(item, "split_k_candidates") for item in _items(
        _declared(matrix, "split_k_candidates", list(default.split_k_candidates)), "split_k_candidates")}))
    mapped = tuple(sorted({_positive_int(item, "mapped_refill_k_tiles") for item in _items(
        _declared(matrix, "mapped_refill_k_tiles", list(default.mapped_refill_k_tiles)), "mapped_refill_k_tiles")}))
    paths = tuple(str(item) for item in _items(
        _declared(matrix, "supported_output_paths", list(default.supported_output_paths)), "supported_output_paths"))
    body = default.body_candidates
    if "body_candidates" in matrix:
        candidates = matrix["body_candidates"]
        body = _triples(candidates, "body_candidates") if candidates and candidates is not JsonNull.NULL else ()
    policy = MatrixPolicySpec(
        base_tiles=base_tiles, refill_k_tiles=refills, micro_tiles_by_dtype=default.micro_tiles_by_dtype,
        input_slots=_integer(_declared(matrix, "input_slots", default.input_slots), "input_slots"),
        compute_slots=_integer(_declared(matrix, "compute_slots", default.compute_slots), "compute_slots"),
        split_k_candidates=splits,
        min_k_per_split=_integer(_declared(matrix, "min_k_per_split", default.min_k_per_split), "min_k_per_split"),
        swizzle_windows=swizzle, supported_output_paths=paths, mapped_refill_k_tiles=mapped, body_candidates=body,
    )
    policy.validate_capabilities(compute_arch, buffer_units=buffer_units)
    return PhysicalMechanismSpec(
        hierarchy, policy,
        attention=_document(document.get("attention", {})),
        indexer=_document(document.get("indexer", {})),
        vector=_document(document.get("vector", {})),
        collective=_document(document.get("collective", {})),
    )


StreamId = str
StreamIsolation = Literal["disjoint", "shared_cap"]
MAIN_STREAM: StreamId = "main"



def validate_stream_id(value: str, field_name: str = "stream_id") -> StreamId:
    """Validate a non-empty ASCII stream identifier without whitespace."""
    if type(value) is not str or not value or not value.isascii() or any(ch.isspace() for ch in value):
        raise ModelingError(f"stream_id_invalid:{field_name}:{value!r}")
    return value


@dataclass(frozen=True, slots=True)
class StreamCoreBudget:
    """Per-stream AIC/AIV core-count budget and isolation mode (``控核``)."""

    aic: Slot[int] = EMPTY_SLOT
    aiv: Slot[int] = EMPTY_SLOT
    isolation: StreamIsolation = "disjoint"

    def __post_init__(self) -> None:
        for name, budget in (("aic", self.aic), ("aiv", self.aiv)):
            if budget.present and (type(budget.value) is not int or budget.value < 0):
                raise ModelingError(f"stream_core_budget_invalid:{name}:{budget.value!r}")
        if self.isolation not in {"disjoint", "shared_cap"}:
            raise ModelingError(f"stream_isolation_invalid:{self.isolation!r}")

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "aic": encode(self.aic),
            "aiv": encode(self.aiv),
            "isolation": encode(self.isolation),
        }


@dataclass(frozen=True, slots=True)
class StreamLane:
    """One named execution lane inside a rank ``StreamPlan``."""

    stream_id: StreamId
    budget: StreamCoreBudget = StreamCoreBudget()
    priority: int = 0

    def __post_init__(self) -> None:
        validate_stream_id(self.stream_id, "stream_id")
        if type(self.priority) is not int or self.priority < 0:
            raise ModelingError(
                f"stream_priority_invalid:{self.stream_id}:{self.priority!r}"
            )

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "stream_id": encode(self.stream_id),
            "budget": encode(self.budget),
            "priority": encode(self.priority),
        }


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """Explicit cross-stream synchronization event: record on producer, wait on consumer."""

    event_id: str
    record_stream: StreamId
    record_after: str
    wait_stream: StreamId
    wait_before: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ModelingError("stream_event_id_required")
        validate_stream_id(self.record_stream, "record_stream")
        validate_stream_id(self.wait_stream, "wait_stream")
        if not self.record_after:
            raise ModelingError(f"stream_event_record_after_required:{self.event_id}")
        if not self.wait_before:
            raise ModelingError(f"stream_event_wait_before_required:{self.event_id}")

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "event_id": encode(self.event_id),
            "record_stream": encode(self.record_stream),
            "record_after": encode(self.record_after),
            "wait_stream": encode(self.wait_stream),
            "wait_before": encode(self.wait_before),
        }


@dataclass(frozen=True, slots=True)
class StreamPlan:
    """Rank-local assignment of operators to N >= 1 streams, core budgets, and events."""

    rank: int
    lanes: tuple[StreamLane, ...]
    assignments: tuple[tuple[str, StreamId], ...] = ()
    events: tuple[StreamEvent, ...] = ()

    def __post_init__(self) -> None:
        if not self.lanes:
            raise ModelingError("stream_plan_lanes_required")
        seen: set[str] = set()
        for lane in self.lanes:
            if lane.stream_id in seen:
                raise ModelingError(f"stream_plan_duplicate_lane:{lane.stream_id}")
            seen.add(lane.stream_id)
        if MAIN_STREAM not in seen:
            raise ModelingError("stream_plan_main_lane_required")

    def lane_ids(self) -> tuple[StreamId, ...]:
        """Return declared stream identifiers in declaration order."""
        return tuple(lane.stream_id for lane in self.lanes)

    def lane(self, stream_id: StreamId) -> StreamLane:
        """Look up one declared lane by stream identifier."""
        for item in self.lanes:
            if item.stream_id == stream_id:
                return item
        raise ModelingError(f"stream_plan_unknown_lane:{stream_id}")
