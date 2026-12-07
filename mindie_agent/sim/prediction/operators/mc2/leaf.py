# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Typed MC2 dispatch, expert compute, and return transport.

[Role] Build MC2 leaf stages and prove hardware feasibility for MegaMoE.
[Invariants] Bound row geometry, transfer bytes, and work to the declared rank domain.
[Timeouts & Locks] Bounded in-memory calculations with no locks.
[Side-Effect Policy] Return immutable scheduling and feasibility records.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import pairwise
from math import ceil
from types import MappingProxyType
from typing import Literal, TypeAlias

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.hccl_mc2 import (
    DISPATCH_FFN_COMBINE,
    DISPATCH_FFN_COMBINE_BF16,
    DISPATCH_FFN_COMBINE_BF16_KERNEL,
    DISPATCH_FFN_COMBINE_W4A8,
)
from mindie_agent.sim.ir import FabricPortKey, ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    FabricPipeWork,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    LeafKernelSpec,
    MatrixKernelSpec,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
    SpecializedVectorAbi,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.vector.leaf import (
    CLAMPED_SWIGLU_KIND,
    STEP5_SWIGLU_KIND,
)
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import ArchId, DatapathCapabilitySpec, SourceRef
from mindie_agent.sim.schema.scenario import PhysicalFeasibilityVerdict
from mindie_agent.sim.templates.contracts import MegaKernelFeasibilityProof

FRAME_PAYLOAD_BYTES = 480
FRAME_WIRE_BYTES = 512
UB_ALIGN_BYTES = 32
MX_GROUP_SIZE = 32
MX_ALIGN_BYTES = 256
GROUP_QUANT_SIZE = 128
CUBE_FRACTAL_ROWS = 16
MAX_MC2_INTERNAL_CHUNKS = 1024
FLOAT_ROWS = frozenset({"bf16", "fp16"})
FP8_ROWS = frozenset({"fp8_e4m3", "fp8_e5m2"})
FP4_ROWS = frozenset({"fp4_e2m1", "fp4"})


def column_shard_elements(rows: int, columns: int, world: int, owner_index: int) -> int:
    width, remainder = divmod(columns, world)
    return rows * (width + (owner_index < remainder))


def tp_auto_tiling(local_rows: int, aic_count: int) -> tuple[int, int]:
    rows_per_wave = CUBE_FRACTAL_ROWS * max(1, aic_count)
    waves = (local_rows + rows_per_wave - 1) // rows_per_wave
    return max(1, min(MAX_MC2_INTERNAL_CHUNKS, waves)), rows_per_wave


def _integer(value: int, field_name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ModelingError(f"mc2_invalid_{field_name}:{value!r}")
    return value


@dataclass(frozen=True, slots=True)
class Mc2RowLayout:
    width: int
    input_dtype: str
    payload_dtype: str
    quant_mode: str
    input_bytes: int
    payload_bytes: int
    input_scale_bytes: int
    scale_bytes: int
    expert_scale_bytes: int
    scale_offset_bytes: int
    triple_offset_bytes: int
    blocks: int
    materialized_bytes: int

    @property
    def packet_bytes(self) -> int:
        return self.blocks * FRAME_WIRE_BYTES

    @property
    def data_region_bytes(self) -> int:
        return self.blocks * FRAME_PAYLOAD_BYTES

    @property
    def flag_bytes(self) -> int:
        return self.packet_bytes - self.data_region_bytes

    @property
    def protocol_padding_bytes(self) -> int:
        return self.data_region_bytes - self.materialized_bytes


def dispatch_row_layout(
    width: int, *, input_dtype: str, payload_dtype: str, quant_mode: str,
    input_scale_bytes: int = 0, has_expert_scales: bool = False,
) -> Mc2RowLayout:
    """Place scale data and the dispatch triple before framing a token."""
    _integer(width, "width", 1)
    _integer(input_scale_bytes, "input_scale_bytes")
    if (
        input_dtype not in FLOAT_ROWS | FP8_ROWS | {"int8"}
        or payload_dtype not in FLOAT_ROWS | FP8_ROWS | FP4_ROWS | {"int8"}
    ):
        raise ModelingError("mc2_dispatch_dtype_unsupported")
    if type(has_expert_scales) is not bool:
        raise ModelingError("mc2_invalid_has_expert_scales")
    incoming = math.ceil(width * dtype_bytes(input_dtype))
    payload = math.ceil(width * dtype_bytes(payload_dtype))
    offset = align_up(payload, UB_ALIGN_BYTES)
    if quant_mode == "none" and input_dtype == payload_dtype:
        scales = input_scale_bytes
    elif input_dtype not in FLOAT_ROWS or input_scale_bytes:
        raise ModelingError("mc2_quantized_input_requires_unscaled_float_row")
    elif quant_mode == "per_token" and payload_dtype in FP8_ROWS | {"int8"}:
        scales = FP32_SCALE_BYTES
    elif quant_mode == "mx" and payload_dtype in FP8_ROWS | FP4_ROWS:
        scales = align_up(align_up(width, MX_GROUP_SIZE) // MX_GROUP_SIZE, 2)
        offset = align_up(payload, MX_ALIGN_BYTES)
    elif quant_mode == "per_group" and payload_dtype in FP8_ROWS:
        scales = align_up(width, GROUP_QUANT_SIZE) // GROUP_QUANT_SIZE * FP32_SCALE_BYTES
        offset = align_up(payload, GROUP_QUANT_SIZE)
    else:
        raise ModelingError("mc2_dispatch_quantization_unsupported")
    triple = align_up(offset + scales, UB_ALIGN_BYTES)
    blocks = align_up(triple + UB_ALIGN_BYTES, FRAME_PAYLOAD_BYTES) // FRAME_PAYLOAD_BYTES
    expert_scale = FP32_SCALE_BYTES if has_expert_scales else 0
    return Mc2RowLayout(
        width, input_dtype, payload_dtype, quant_mode, incoming, payload, input_scale_bytes,
        scales, expert_scale, offset, triple, blocks, payload + scales + TRIPLE_META_BYTES + expert_scale,
    )


def combine_row_layout(width: int, *, dtype: str = "bf16") -> Mc2RowLayout:
    """Frame returned expert data. Combine reads assist metadata separately."""
    _integer(width, "width", 1)
    if dtype not in FLOAT_ROWS:
        raise ModelingError("mc2_combine_requires_float_row")
    payload = math.ceil(width * dtype_bytes(dtype))
    blocks = align_up(payload, FRAME_PAYLOAD_BYTES) // FRAME_PAYLOAD_BYTES
    return Mc2RowLayout(width, dtype, dtype, "none", payload, payload, 0, 0, 0, 0, 0, blocks, payload)


FP32_SCALE_BYTES = 4
INT32_BYTES = 4
INT64_BYTES = 8
TRIPLE_META_BYTES = 12
INT8_QUANT_OPS = 7
FP8_QUANT_OPS = 5
_BF16_REGISTER_LANES = 128
MX32_TILE_ELEMS = 2 * _BF16_REGISTER_LANES
_EXPONENT_REDUCE_GROUP_LANES = 16
_EXPONENT_REDUCE_OPS_PER_TILE = (
    _BF16_REGISTER_LANES - _BF16_REGISTER_LANES // _EXPONENT_REDUCE_GROUP_LANES
)
_SCALE_REGISTER_CONSTANTS = 7
_SCALE_OPS_PER_GROUP = 13
_RESCALE_CAST_OPS_PER_ELEMENT = 5


def mx32_work(width: int, input_dtype: str = "bf16", payload_dtype: str = "fp8_e4m3") -> dict[str, int]:
    """Non-Clip BF16→E4M3, full 256-value iterations with group-32 E8M0.

    ComputeMaxExp ANDs two 128-lane registers, pairwise-maxes them, then
    reduces each 16-lane block (128 - 8 comparisons). ComputeScale has seven
    full-register constants and 13 masked element operations per scale.
    ComputeFp8Data performs one multiply, two rearrangements and two casts
    per input element. This is typed work, not exact instruction issue time.
    """
    if (input_dtype != "bf16" or payload_dtype not in {"fp8_e4m3", "fp4_e2m1", "fp4"}
            or width < MX32_TILE_ELEMS or width % MX32_TILE_ELEMS):
        raise ModelingError("mc2_mx32_requires_bf16_e4m3_or_fp4_and_width_multiple_256")
    # The retained source names the E4M3/F8 quantize path only.  FP4 shares
    # its max-exponent/group-scale construction; until the FP4 cast source is
    # retained, keep the same element rescale work as an explicit upper-bound
    # ledger rather than inventing a cheaper FP4 instruction count.
    iterations, scales = width // MX32_TILE_ELEMS, width // MX_GROUP_SIZE
    return {
        # The FP16-only invalid exponent constant has no BF16 consumer.
        "max_exponent": _BF16_REGISTER_LANES + iterations * (
            MX32_TILE_ELEMS + _BF16_REGISTER_LANES + _EXPONENT_REDUCE_OPS_PER_TILE
        ),
        "scale_construction": _SCALE_REGISTER_CONSTANTS * _BF16_REGISTER_LANES + _SCALE_OPS_PER_GROUP * scales,
        "rescale_cast": _RESCALE_CAST_OPS_PER_ELEMENT * width,
    }


_PhaseDetail = bool | int | float | str | None | tuple["_PhaseDetail", ...] | Mapping[str, "_PhaseDetail"]

MX_SOURCE: Mapping[str, _PhaseDetail] = MappingProxyType({
    "repository": "cann/ops-transformer",
    "revision": "a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
    "path": "mc2/common/op_kernel/quantize_functions.h",
    "sha256": "cecceda01dc86aeeb28728316c41749fcaa5c7a9b3a56826fdea2ab8dd0acc78",
    "symbols": ("ComputeMaxExp", "ComputeScale", "ComputeFp8Data"),
    "lines": ((80, 154), (198, 269), (362, 455)),
})
SOURCE = MappingProxyType({
    "repository": "cann/ops-transformer",
    "revision": "a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
    "branch": "arch35_mte_fullmesh; shared_expert_ranks=0; no_elastic_mask",
    "dispatch_sha256": "76db25293e4d3b34784012ace8fd824a977e4055fa974a9e3370c99975467c1e",
    "combine_sha256": "133aef717fce163e06f942c82ffb162e5cc0fe8d8e9c56fcbaaccd13afd63429",
    "quant_header_sha256": "46fec97abaec206c9b41bd1b3ab690d7c0ff7fe7a09961599b8c56f304543ed5",
    "binary_match": "not_established_by_source_reference",
})


def _align(value: int | float, multiple: int) -> int:
    return math.ceil(value / multiple) * multiple


EXPERT_STATUS_RECORD_BYTES = UB_ALIGN_BYTES
_FRAME_FLAG_BYTES = FRAME_WIRE_BYTES - FRAME_PAYLOAD_BYTES
_COUNT_SYNC_RECORD_BYTES = UB_ALIGN_BYTES
_COUNT_SYNC_RECORD_ELEMS = _COUNT_SYNC_RECORD_BYTES // INT32_BYTES
_EXPERTS_PER_COUNT_CORE_TARGET = 16
_MAX_COUNT_CORES = 8
_ALL_TO_ALL_MAX_CORE_NUM = 40
_PERGROUP_SMOOTH_MAX_CORE_NUM = 48
_GROUP_SEND_RANK_NUM = 4
_GROUP_SEND_MIN_GROUPS = 2
_COMBINE_MAX_RECV_AIV = 32
_EXPERT_PER_HISTO_GROUP = 254
_SERIAL_MODE_MAX_BS_PER_RANK = 32
_SERIAL_MODE_MAX_EP_WORLD_SIZE = 16
_COUNT_STATUS_INIT_OPS_PER_EXPERT = 9
_COUNT_PIPE_V_OPS_PER_EXPERT = 4
_COUNT_VECTOR_OPS_PER_ID = _COUNT_PIPE_V_OPS_PER_EXPERT + 1  # Includes software ReduceSum.
_ROUTING_ID_INIT_ALIGNMENT_BYTES = 256
_ROUTER_WEIGHT_BYTES = 4
EXPAND_IDX_VALUES_PER_ROW = TRIPLE_META_BYTES // INT32_BYTES
COMBINE_FLAG_ELEMS_PER_BLOCK = _FRAME_FLAG_BYTES // INT32_BYTES
COMBINE_FLAG_MASK_LANES = 64


@dataclass(frozen=True)
class RowLayout:
    width: int
    input_dtype: str
    payload_dtype: str
    quant_mode: str
    input_bytes: int
    payload_bytes: int
    input_scale_bytes: int
    scale_bytes: int
    expert_scale_bytes: int
    scale_offset_bytes: int
    triple_offset_bytes: int
    blocks: int
    packet_bytes: int
    materialized_bytes: int

    @property
    def data_region_bytes(self) -> int:
        return self.blocks * FRAME_PAYLOAD_BYTES

    @property
    def flag_bytes(self) -> int:
        return self.blocks * _FRAME_FLAG_BYTES


def dispatch_layout(
    width: int,
    *,
    input_dtype: str = "bf16",
    payload_dtype: str = "bf16",
    quant_mode: str = "none",
    input_scale_bytes: int = 0,
    has_expert_scales: bool = False,
) -> RowLayout:
    """Full token layout from QuantInit + FillTriple + 480/512 packaging."""
    if not isinstance(width, int) or width < 1:
        raise ModelingError("mc2_width_requires_positive_integer")
    if input_dtype not in {"bf16", "fp16", "fp8_e4m3", "fp8_e5m2"}:
        raise ModelingError("mc2_input_dtype_unsupported")
    if payload_dtype not in {"bf16", "fp16", "int8", "fp8_e4m3", "fp8_e5m2",
                             "fp4_e2m1", "fp4"}:
        raise ModelingError("mc2_payload_dtype_unsupported")
    if not isinstance(input_scale_bytes, int) or input_scale_bytes < 0:
        raise ModelingError("mc2_input_scales_require_nonnegative_byte_count")
    incoming = int(width * dtype_bytes(input_dtype))
    outgoing = int(width * dtype_bytes(payload_dtype))
    if quant_mode == "none":
        if input_dtype != payload_dtype:
            raise ModelingError("mc2_unquantized_requires_identical_representation")
        scale, offset = input_scale_bytes, _align(outgoing, UB_ALIGN_BYTES)
    else:
        if input_dtype not in {"bf16", "fp16"} or input_scale_bytes:
            raise ModelingError("mc2_quantized_input_requires_unscaled_float_row")
        if quant_mode == "per_token" and payload_dtype in {"int8", "fp8_e4m3", "fp8_e5m2"}:
            scale, offset = FP32_SCALE_BYTES, _align(outgoing, UB_ALIGN_BYTES)
        elif (quant_mode == "mx" and payload_dtype in {
                "fp8_e4m3", "fp8_e5m2", "fp4_e2m1", "fp4"}):
            scale, offset = _align(math.ceil(width / MX_GROUP_SIZE), 2), _align(outgoing, MX_ALIGN_BYTES)
        elif quant_mode == "per_group" and payload_dtype in {"fp8_e4m3", "fp8_e5m2"}:
            scale = math.ceil(width / GROUP_QUANT_SIZE) * FP32_SCALE_BYTES
            offset = _align(outgoing, GROUP_QUANT_SIZE)
        else:
            raise ModelingError("mc2_quantization_branch_unsupported")
    triple = _align(offset + scale, UB_ALIGN_BYTES)
    # Full-mesh replaces the basic 12B triple tail with one reserved 32B block.
    blocks = math.ceil((triple + _FRAME_FLAG_BYTES) / FRAME_PAYLOAD_BYTES)
    expert_scale = FP32_SCALE_BYTES if has_expert_scales else 0
    return RowLayout(width, input_dtype, payload_dtype, quant_mode, incoming,
                     outgoing, input_scale_bytes, scale, expert_scale, offset, triple,
                     blocks, blocks * FRAME_WIRE_BYTES, outgoing + scale + TRIPLE_META_BYTES + expert_scale)


def combine_layout(width: int, *, dtype: str = "bf16") -> RowLayout:
    """Unquantized BF16/FP16 expert return; metadata is a separate input."""
    if dtype not in {"bf16", "fp16"} or not isinstance(width, int) or width < 1:
        raise ModelingError("mc2_combine_requires_positive_float_row")
    payload = int(width * dtype_bytes(dtype))
    blocks = math.ceil(payload / FRAME_PAYLOAD_BYTES)
    return RowLayout(width, dtype, dtype, "none", payload, payload, 0, 0, 0,
                     0, 0, blocks, blocks * FRAME_WIRE_BYTES, payload)


_PhaseWork = tuple[tuple[str, float], ...]
_PhaseSteps = tuple[tuple[str, _PhaseWork], ...]


@dataclass(frozen=True, slots=True)
class _PhaseWorkEntry:
    resource: str
    amount: float


@dataclass(frozen=True, slots=True)
class _PhaseStep:
    name: str
    work: tuple[_PhaseWorkEntry, ...]


_PhaseValue: TypeAlias = "bool | int | float | str | None | tuple[_PhaseValue, ...] | _PhaseObject"


@dataclass(frozen=True, slots=True)
class _PhaseField:
    name: str
    value: _PhaseValue


@dataclass(frozen=True, slots=True)
class _PhaseObject:
    fields: tuple[_PhaseField, ...]


def _phase_value(value: _PhaseDetail) -> _PhaseValue:
    if isinstance(value, Mapping):
        return _PhaseObject(tuple(_PhaseField(key, _phase_value(item)) for key, item in value.items()))
    if isinstance(value, tuple):
        return tuple(map(_phase_value, value))
    return value


def _phase_detail(value: _PhaseValue) -> _PhaseDetail:
    if isinstance(value, _PhaseObject):
        return {field.name: _phase_detail(field.value) for field in value.fields}
    if isinstance(value, tuple):
        return tuple(map(_phase_detail, value))
    return value


@dataclass(frozen=True, slots=True)
class _ProtocolPhaseFields:
    name: str
    after: tuple[str, ...]
    owner_domain: tuple[int, ...]
    ownership: str
    work_entries: tuple[_PhaseWorkEntry, ...]
    detail_entries: tuple[_PhaseField, ...]
    owner_basis: str
    step_entries: tuple[_PhaseStep, ...]


class ProtocolPhase(_ProtocolPhaseFields):
    __slots__ = ()

    def __init__(
        self, name: str, after: tuple[str, ...], owner_domain: tuple[int, ...], ownership: str,
        work: _PhaseWork = (), details: tuple[tuple[str, _PhaseDetail], ...] = (),
        owner_basis: str = "assignment_rows", steps: _PhaseSteps = (),
    ) -> None:
        super().__init__(
            name, after, owner_domain, ownership, tuple(_PhaseWorkEntry(*entry) for entry in work),
            tuple(_PhaseField(key, _phase_value(value)) for key, value in details), owner_basis,
            tuple(_PhaseStep(key, tuple(_PhaseWorkEntry(*entry) for entry in values)) for key, values in steps),
        )

    @property
    def work(self) -> _PhaseWork:
        return tuple((entry.resource, entry.amount) for entry in self.work_entries)

    @property
    def details(self) -> tuple[tuple[str, _PhaseDetail], ...]:
        return tuple((entry.name, _phase_detail(entry.value)) for entry in self.detail_entries)

    @property
    def steps(self) -> _PhaseSteps:
        return tuple((step.name, tuple((entry.resource, entry.amount) for entry in step.work))
                     for step in self.step_entries)

    def to_dict(self) -> dict[str, _PhaseDetail]:
        return {
            "name": self.name, "after": self.after, "owner_domain": self.owner_domain,
            "ownership": self.ownership, "work": self.work, "details": self.details,
            "owner_basis": self.owner_basis, "steps": self.steps,
        }


def _staged(
    name: str, after: tuple[str, ...], owners: tuple[int, ...], ownership: str, steps: _PhaseSteps, *,
    owner_basis: str = "domain", details: tuple[tuple[str, _PhaseDetail], ...] = (),
) -> ProtocolPhase:
    """Source-ordered physical services; each byte belongs to exactly one step."""
    work: dict[str, float] = {}
    for _, values in steps:
        for role, amount in values:
            work[role] = work.get(role, 0) + amount
    return ProtocolPhase(name, after, owners, ownership, tuple(work.items()),
                         details, owner_basis, tuple(steps))


def _read(amount: float) -> _PhaseWork:
    return (("hbm", amount), ("mte2_aiv", amount))


def _write(amount: float) -> _PhaseWork:
    return (("hbm", amount), ("mte3", amount))


@dataclass(frozen=True)
class ProtocolPlan:
    kind: str
    layout: RowLayout
    phases: tuple[ProtocolPhase, ...]
    replaceable_generic_work: tuple[str, ...]
    retained_generic_work: tuple[str, ...]
    unmodeled_features: tuple[str, ...]
    count_basis: str

    def to_dict(self) -> dict[str, _PhaseDetail]:
        layout: dict[str, _PhaseDetail] = asdict(self.layout)
        return {
            "kind": self.kind, "layout": layout,
            "phases": tuple(phase.to_dict() for phase in self.phases),
            "replaceable_generic_work": self.replaceable_generic_work,
            "retained_generic_work": self.retained_generic_work,
            "unmodeled_features": self.unmodeled_features, "count_basis": self.count_basis,
            "source": dict(SOURCE), "boundary": "physical_phase_ledger; not_a_second_execution_engine",
        }


def _geometry(
    source_assignments: float,
    received_assignments: float,
    experts: int,
    ep: int,
    aiv_count: int,
    *,
    quant_mode: str = "none",
    has_smooth_scale: bool = False,
    enable_group_send: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    if (ep < 1 or experts < 1 or experts % ep or aiv_count < 2
            or not math.isfinite(source_assignments) or source_assignments < 0
            or not math.isfinite(received_assignments) or received_assignments < 0):
        raise ModelingError("mc2_fullmesh_geometry_outside_supported_domain")
    cumsum_cores = min(max(experts // _EXPERTS_PER_COUNT_CORE_TARGET, 1),
                       aiv_count // 2, _MAX_COUNT_CORES, experts)
    per_group_send = bool(has_smooth_scale) and quant_mode == "per_group"
    vector_heavy_send = bool(has_smooth_scale) and quant_mode == "per_token"
    max_send_cores = (
        _PERGROUP_SMOOTH_MAX_CORE_NUM if per_group_send
        else (aiv_count if vector_heavy_send else _ALL_TO_ALL_MAX_CORE_NUM)
    )
    group_send_active = (
        bool(enable_group_send)
        and ep > _GROUP_SEND_MIN_GROUPS * _GROUP_SEND_RANK_NUM
        and ep % _GROUP_SEND_RANK_NUM == 0
    )
    if group_send_active or aiv_count - cumsum_cores < max_send_cores:
        payload_cores = aiv_count - cumsum_cores
    else:
        payload_cores = max_send_cores
    return (
        tuple(range(payload_cores)),
        tuple(range(payload_cores, aiv_count)),
        tuple(range(payload_cores, payload_cores + cumsum_cores)),
    )


def assignment_prefix_work(
    source_tokens: float,
    top_k: int,
    source_assignments: float,
    owners: Sequence[int],
) -> tuple[tuple[int, int], ...] | None:
    """SendToMoeExpert calls CalTokenSendExpertCnt(index), independently of E counts.

    Full valid index grids give an exact per-owner arithmetic-series sum. A
    filtered/expected assignment count does not identify retained index positions.
    """
    ids = source_tokens * top_k
    if float(source_tokens) % 1 or float(ids) % 1 or source_assignments != ids:
        return None
    ids, stride = int(ids), len(owners)
    result = []
    for owner in owners:
        first = top_k + (owner - top_k) % stride
        count = max(0, (ids - 1 - first) // stride + 1)
        index_sum = count * (2 * first + (count - 1) * stride) // 2
        # Duplicate, Sub, Abs, Mins and ReduceSum on the preceding index IDs.
        result.append((owner, _COUNT_VECTOR_OPS_PER_ID * index_sum - count))
    return tuple(result)


def _dispatch_quant_details(
    layout: RowLayout, source_tokens: float, top_k: int, rows: float, ids: float, send: tuple[int, ...],
    unknown: list[str],
) -> tuple[int, _PhaseSteps, tuple[tuple[str, _PhaseDetail], ...]]:
    quant_ops = 0
    if layout.quant_mode == "per_token":
        ops_per_element = INT8_QUANT_OPS if layout.payload_dtype == "int8" else FP8_QUANT_OPS
        quant_ops = ops_per_element * layout.width - 1
        unknown.append("per-token scalar reciprocal and scale store instruction service")
    elif (layout.quant_mode == "mx" and layout.input_dtype == "bf16"
          and layout.payload_dtype in {"fp8_e4m3", "fp4_e2m1", "fp4"}
          and layout.width % MX32_TILE_ELEMS == 0):
        quant_ops = sum(mx32_work(layout.width, payload_dtype=layout.payload_dtype).values())
        unknown.append("MX register load/store throughput and scalar control instruction service")
    elif layout.quant_mode in {"mx", "per_group"}:
        unknown.append("fused quantization vector instruction work: keep explicit caller quant program")
    elif layout.quant_mode != "none":
        raise ModelingError("mc2_dispatch_row_layout_kind_invalid")
    prefix_work = assignment_prefix_work(source_tokens, top_k, rows, send)
    if prefix_work is None:
        unknown.append("sender prefix scan requires retained valid assignment indices; total count alone is insufficient")
    prefix_total = sum(amount for _, amount in (prefix_work or ()))
    quant_steps: _PhaseSteps = (
        ("quantize", (("vector", rows * quant_ops),)),
    )
    quant_details: tuple[tuple[str, _PhaseDetail], ...] = (("quant_mode", layout.quant_mode),
        ("assignment_prefix_scan", {
            "source": "SendToMoeExpert:652-663 -> CalTokenSendExpertCnt:778-804",
            "scope": "full_integer_valid_ID_grid" if prefix_work is not None else "unresolved_retained_indices",
            "owner_vector_work": prefix_work,
            "vector_work": prefix_total,
            "owner_mapping": "expanded_assignment_index_mod_payload_AIV",
            "count_core_expert_scan": "separate_existing_E_times_full_ID_scan",
            "scalar_result_reads_unpriced": max(0, ids - top_k) if prefix_work is not None else None,
            "scalar_source_id_reads_unpriced": rows,
            "scalar_triple_stores_unpriced": EXPAND_IDX_VALUES_PER_ROW * rows,
            "cal_token_send_expert_cnt": {
                "source": "CalTokenSendExpertCnt:778-804",
                "tensor_dtype": "int32",
                "short_vector": int(top_k),
                "ops_per_expert": ("Duplicate", "Sub", "Abs", "Mins", "software ReduceSum"),
                "pipe_v_per_expert": _COUNT_PIPE_V_OPS_PER_EXPERT,
                "v_s_dependency": True,
                "int32_ub_read_bytes": rows * INT32_BYTES,
                "int32_ub_write_bytes": prefix_total * INT32_BYTES,
            },
        }))
    if layout.quant_mode == "mx" and quant_ops:
        per_row = mx32_work(layout.width, payload_dtype=layout.payload_dtype)
        quant_steps = tuple((name, (("vector", rows * amount),)) for name, amount in per_row.items())
        quant_details += (("quantization_source", dict(MX_SOURCE)),
                          ("quantization_repetitions", rows),
                          ("quantization_per_row", per_row))
    return prefix_total, quant_steps, quant_details


def _is_serial_mode(
    source_tokens: float, ep: int, *, global_bs: int | float = 0,
    is_scaling_down: bool = False, shared_expert_ranks: int = 0,
) -> bool:
    """Native A5 fullmesh serial-mode tiling guard (``moe_distribute_dispatch_v2_a5_full_mesh.h:441,453``)."""
    del shared_expert_ranks
    axis_max_bs = float(global_bs) / float(ep) if global_bs and int(ep) > 0 else float(source_tokens)
    return (
        not is_scaling_down
        and int(ep) < _SERIAL_MODE_MAX_EP_WORLD_SIZE
        and axis_max_bs <= _SERIAL_MODE_MAX_BS_PER_RANK
    )


def directed_cell_payload(
    source: int,
    destination: int,
    *,
    peer_count: int,
    packet_bytes: int = 0,
    route_matrix: Sequence[Sequence[int]] | None = None,
    route_reverse: bool = False,
    route_matrix_bytes: Sequence[Sequence[float]] | None = None,
    uniform_payload_bytes: float = 0.0,
) -> tuple[float, int]:
    """Return ``(useful_bytes, frame_count)`` for one directed ``source -> destination`` cell."""
    source, destination = int(source), int(destination)
    if source == destination:
        return 0.0, 0
    if route_matrix:
        frames = int(
            route_matrix[destination][source]
            if route_reverse
            else route_matrix[source][destination]
        )
        return float(frames) * float(packet_bytes), frames
    if route_matrix_bytes:
        return float(route_matrix_bytes[source][destination]), 0
    ep = max(1, int(peer_count))
    return (float(uniform_payload_bytes) / ep if ep > 1 else 0.0), 0


def directed_transport_cells(
    *,
    group: tuple[int, ...],
    sources: tuple[int, ...],
    experts: int = 0,
    packet_bytes: int = 0,
    route_matrix: Sequence[Sequence[int]] | None = None,
    route_reverse: bool = False,
    route_matrix_bytes: Sequence[Sequence[float]] | None = None,
    uniform_payload_bytes: float = 0.0,
    count: bool = False,
) -> tuple[tuple[int, int, int, int, float, int], ...]:
    """Canonical directed payload or count cells owned by ``sources`` over ``group``."""
    group_size = len(group)
    if group_size <= 1:
        return ()
    cells = []
    for source in sources:
        if not 0 <= source < group_size:
            continue
        if count:
            experts_per_peer = max(0, int(experts) // group_size)
            payload = float(experts_per_peer * EXPERT_STATUS_RECORD_BYTES)
            if payload > 0.0:
                for destination in range(group_size):
                    if destination == source:
                        continue
                    cells.append((
                        source, destination, group[source], group[destination], payload, 0,
                    ))
            continue
        for destination in range(group_size):
            if destination == source:
                continue
            payload, frames = directed_cell_payload(
                source,
                destination,
                peer_count=group_size,
                packet_bytes=packet_bytes,
                route_matrix=route_matrix,
                route_reverse=route_reverse,
                route_matrix_bytes=route_matrix_bytes,
                uniform_payload_bytes=uniform_payload_bytes,
            )
            if payload <= 0.0:
                continue
            cells.append((
                source, destination, group[source], group[destination], payload, frames,
            ))
    return tuple(cells)


def _validate_global_bs(global_bs: int, *, source_tokens: float | None, ep: int) -> int:
    if type(global_bs) is not int or global_bs < 0:
        raise ModelingError("arch35_fullmesh_global_bs_requires_nonnegative_integer")
    if global_bs > 0:
        min_global = (math.ceil(source_tokens) * int(ep)) if source_tokens is not None else 0
        if global_bs % int(ep) != 0 or global_bs < min_global:
            raise ModelingError("arch35_fullmesh_global_bs_invalid_for_batch_and_ep")
    return global_bs


def dispatch_plan(
    layout: RowLayout,
    *,
    source_tokens: float,
    top_k: int,
    source_assignments: float,
    received_assignments: float,
    experts: int,
    ep: int,
    aiv_count: int,
    global_bs: int = 0,
    is_scaling_down: bool = False,
    shared_expert_ranks: int = 0,
    enable_group_send: bool = False,
    has_smooth_scale: bool = False,
) -> ProtocolPlan:
    """Source rows include local destinations; peer routing removes diagonals.

    Fractional counts are expected work. Their eligible owner domain must not
    be interpreted as all cores being active; integer routes identify owners.
    """
    send, count, cumsum = _geometry(
        source_assignments, received_assignments, experts, ep, aiv_count,
        quant_mode=layout.quant_mode, has_smooth_scale=has_smooth_scale,
        enable_group_send=enable_group_send,
    )
    all_cores = tuple(range(aiv_count))
    if source_tokens < 0 or top_k < 1 or source_assignments > source_tokens * top_k:
        raise ModelingError("mc2_assignment_count_exceeds_source_ids")
    validated_global_bs = _validate_global_bs(global_bs, source_tokens=source_tokens, ep=ep)
    serial = _is_serial_mode(
        source_tokens, ep, global_bs=validated_global_bs,
        is_scaling_down=is_scaling_down, shared_expert_ranks=shared_expert_ranks,
    )
    if serial:
        send = all_cores
        count = tuple(range(min(aiv_count, experts)))
        cumsum = count
    send_after = ("count_status_exchange",) if serial else ("routing_metadata",)
    rows, recv = source_assignments, received_assignments
    ids = source_tokens * top_k
    unknown = ["scalar GetValue/SetValue, scalar prefix arithmetic and extra flag polling iteration service",
               "payload flag-predicate/reduction and active-mask instruction service",
               "control/metadata cache transaction amplification",
               "native UB-derived token window and actual nonuniform destination ownership"]
    mask_count = (max(1, int(source_assignments))
                  if source_assignments > 0 else 0)
    count_core_num = aiv_count if serial else len(count)
    nonempty_count_owners = min(len(count), experts)
    expert_num_per_core = math.ceil(experts / count_core_num)
    status_cnt_align = _align(expert_num_per_core, _COUNT_SYNC_RECORD_ELEMS)
    count_vector = nonempty_count_owners * _COUNT_STATUS_INIT_OPS_PER_EXPERT * status_cnt_align
    c, a = len(cumsum), aiv_count
    prefix_owners = tuple(range(min(a, experts)))
    prefix_total, quant_steps, quant_details = _dispatch_quant_details(
        layout, source_tokens, top_k, rows, ids, send, unknown)
    id_init_work = (a * _align(ids * INT32_BYTES, _ROUTING_ID_INIT_ALIGNMENT_BYTES) / INT32_BYTES
                    if ids else 0)
    phases = (
        _staged("routing_metadata", (), all_cores, "each_AIV_reads_the_complete_ID_array", (
            ("initialize", (("vector", id_init_work),)),
            ("read", _read(a * ids * INT32_BYTES)),
        ), details=(("replicated_id_arrays", a),)),
        ProtocolPhase("count_compute", ("routing_metadata",), count, "contiguous_expert_intervals", (
            ("vector", count_vector),), (
                ("includes_zero_count_experts", True),
                ("scalar_count_stores", experts),
                ("serial_mode", serial),
                ("cal_expert_cnt", {
                    "source": "CalExpertCntByHistogram:1810-1883",
                    "tensor_dtype": "int32 indices; uint8 histogram bins -> uint16 frequencies",
                    "mask_count": mask_count,
                    "mask_basis": ("source_assignments; activeMaskBsCnt unknown"
                                   if mask_count else "unresolved"),
                    "short_vector": mask_count,
                    "ops_per_group": ("Subs", "Mins", "Maxs", "Cast", "GetExpertFreq"),
                    "experts_per_histo_group": _EXPERT_PER_HISTO_GROUP,
                    "owner_domain": "contiguous_expert_intervals",
                    "v_s_dependency": True,
                    "int32_ub_read_bytes_per_group": INT32_BYTES * mask_count,
                })), "domain"),
        ProtocolPhase("count_status_exchange", ("count_compute",), count,
                      "contiguous_expert_intervals_to_destination_ranks", (
            ("mte3", experts * EXPERT_STATUS_RECORD_BYTES), ("hbm", experts * EXPERT_STATUS_RECORD_BYTES)), (
            ("bytes_per_expert_record", EXPERT_STATUS_RECORD_BYTES), ("records_per_source", experts),
            ("bytes_per_source_including_local", experts * EXPERT_STATUS_RECORD_BYTES),
            ("remote_bytes_per_source", experts * EXPERT_STATUS_RECORD_BYTES * (ep - 1) / ep)), "domain"),
        _staged("send_read_quantize", send_after, send,
                "assignment_index_mod_payload_AIV", (
                    ("assignment_prefix_scan", (("vector", prefix_total),)),
                    ("read", _read(rows * (layout.input_bytes + layout.input_scale_bytes))),
                    *quant_steps,
                ), owner_basis="assignment_rows", details=quant_details),
        ProtocolPhase("frame_payload", ("send_read_quantize",), send,
                      "same_assignment_owner", (("vector", rows * layout.data_region_bytes / INT32_BYTES),),
                      (("per_row_packet_bytes", layout.packet_bytes),
                       ("reserved_flags_initialization", "UB buffers once per active owner; separately unresolved"))),
        ProtocolPhase("payload_exchange", ("frame_payload",), send,
                      "declared_peer_assignment_cells", (
            ("mte3", rows * layout.packet_bytes),
            ("hbm", recv * layout.packet_bytes)), (
            ("packet_bytes_per_assignment", layout.packet_bytes),
            ("source_assignments_including_local", rows),
            ("received_assignments_including_local", recv),
            ("remote_count_basis", "caller peer matrix; no implicit uniform split"))),
        _staged("receive_counts", ("count_status_exchange",), cumsum,
                "contiguous_source_expert_status_intervals", (
                    ("read_status", _read(experts * EXPERT_STATUS_RECORD_BYTES)),
                    ("check_status", (("vector", experts - c),)),
                    ("zero_status", (("vector", experts),)),
                    ("clear_status", _write(experts * EXPERT_STATUS_RECORD_BYTES)),
                    ("sum_counts", (("vector", 2 * experts - c + (0 if serial else 2 * c * c)),)),
                    ("publish_sums", _write((c if serial else c * c) * _COUNT_SYNC_RECORD_BYTES)),
                ), details=(("polls_counted", 1), ("additional_spin_polls", "unmodeled"))),
        _staged("prefix_counts", ("receive_counts",), cumsum,
                "count_core_prefix_exchange_and_replicated_offsets", (
                    ("read_sums", _read((c if serial else c * c) * _COUNT_SYNC_RECORD_BYTES)),
                    ("check_and_prefix", (("vector", c * (c - 1) if serial else c * (2 * c - 1) + (c - 1) ** 2),)),
                    ("zero_sums", (("vector", c * _COUNT_SYNC_RECORD_ELEMS if serial else c * _align(c, _COUNT_SYNC_RECORD_ELEMS) * _COUNT_SYNC_RECORD_ELEMS),)),
                    ("clear_sums", _write((c if serial else c * c) * _COUNT_SYNC_RECORD_BYTES)),
                    ("publish_offsets", _write((a + 1) * experts * INT32_BYTES)),
                    ("initialize_ready", (("vector", 0 if serial else c * _align(a, _COUNT_SYNC_RECORD_ELEMS) * _COUNT_SYNC_RECORD_ELEMS),)),
                    ("publish_ready", _write((0 if serial else c * a) * _COUNT_SYNC_RECORD_BYTES)),
                ), details=(("prefix_output_copies", a + 1),
                            ("scalar_prefix_additions", experts))),
        _staged("prefix_ready", ("prefix_counts",), all_cores,
                "every_AIV_checks_and_clears_its_count_core_ready_flags", (
                    ("read_ready", _read((0 if serial else a * c) * _COUNT_SYNC_RECORD_BYTES)),
                    ("check_ready", (("vector", 0 if serial else a * (c * _COUNT_SYNC_RECORD_ELEMS - 1)),)),
                    ("zero_ready", (("vector", 0 if serial else a * c * _COUNT_SYNC_RECORD_ELEMS),)),
                    ("clear_ready", _write((0 if serial else a * c) * _COUNT_SYNC_RECORD_BYTES)),
                ), details=(("polls_counted", 1),)),
        _staged("receive_metadata", ("prefix_ready",), prefix_owners,
                "each_nonempty_source_expert_interval_reads_all_prefix_offsets", (
                    ("read_prefix", _read(len(prefix_owners) * experts * INT32_BYTES)),
                )),
        _staged("expert_counts", ("receive_metadata",), (0,),
                "AIV_zero_publishes_local_INT64_expert_counts", (
                    ("write_counts", _write(experts // ep * INT64_BYTES)),
                )),
        ProtocolPhase("receive_flags", ("payload_exchange", "receive_metadata"), all_cores,
                      "same_receive_owner", (("hbm", recv * layout.flag_bytes),
                                             ("mte2_aiv", recv * layout.flag_bytes)),
                      (("polls_counted", "unknown_causal"),
                       ("poll_iteration_source", "WaitDispatch:1087-1112"),
                       ("poll_termination", "matching_peer_send_event"),
                       ("per_iteration_work", "MTE2 flag read + Compare/Sum + SFF issue"),
                       ("additional_spin_polls", "unknown; no universal count"))),
        _staged("receive_local_copy", ("receive_flags",), all_cores,
                "source_expert_intervals; active owners require route cells", (
                    ("read", _read(recv * (layout.data_region_bytes + layout.expert_scale_bytes))),
                    ("write", _write(recv * layout.materialized_bytes)),
                ), owner_basis="assignment_rows",
                details=(("source_buffer_slots", 2), ("triple_output_bytes_per_row", TRIPLE_META_BYTES),
                         ("execution", "whole_phase_read_then_write; token_window_overlap_unresolved"))),
        ProtocolPhase("clear_data_flags", ("receive_local_copy", "expert_counts"), all_cores,
                      "same_receive_owner", (("hbm", recv * layout.flag_bytes),
                                             ("mte3", recv * layout.flag_bytes)),
                      (("flag_bytes_per_block", _FRAME_FLAG_BYTES),)),
    )
    return ProtocolPlan("dispatch", layout, phases,
                        ("route_pack payload read/write", "separate expert-input quantization when physically fused"),
                        ("router IDs and weights", "non-transport upstream projections"), tuple(unknown),
                        "expected_assignments" if any(float(n) % 1 for n in (rows, recv)) else "declared_integer_counts")


def combine_plan(
    layout: RowLayout,
    *,
    source_assignments: float,
    received_assignments: float,
    experts: int,
    ep: int,
    aiv_count: int,
    source_tokens: float | None = None,
    top_k: int | None = None,
    global_bs: int = 0,
    enable_group_send: bool = False,
) -> ProtocolPlan:
    """Return framing/slots and optional token-owned weighted output publication."""
    del enable_group_send
    _geometry(source_assignments, received_assignments, experts, ep, aiv_count)
    validated_global_bs = _validate_global_bs(global_bs, source_tokens=source_tokens, ep=ep)
    if validated_global_bs > 0:
        max_bs = validated_global_bs // int(ep)
    elif source_tokens is not None:
        max_bs = math.ceil(source_tokens)
    else:
        max_bs = 0
    recv_aiv = max(1, min(max_bs, min(_COMBINE_MAX_RECV_AIV, aiv_count // 2)))
    send_aiv = aiv_count - recv_aiv
    send_cores = tuple(range(send_aiv))
    recv_cores = tuple(range(send_aiv, aiv_count))
    rows, recv = source_assignments, received_assignments
    phases: tuple[ProtocolPhase, ...] = (
        _staged("return_read_frame", (), send_cores, "contiguous_actual_return_rows", (
            ("read", _read(rows * (layout.input_bytes + TRIPLE_META_BYTES))),
            ("frame", (("vector", rows * (layout.packet_bytes + layout.data_region_bytes) / INT32_BYTES),)),
        ), owner_basis="assignment_rows", details=(("expand_idx_bytes_per_row", TRIPLE_META_BYTES),)),
        ProtocolPhase("payload_exchange", ("return_read_frame",), send_cores,
                      "transpose_of_dispatch_assignment_cells", (
            ("mte3", rows * layout.packet_bytes),
            ("hbm", recv * layout.packet_bytes)), (
            ("packet_bytes_per_assignment", layout.packet_bytes),
            ("source_assignments_including_local", rows),
            ("received_assignments_including_local", recv))),
        ProtocolPhase("receive_flags", ("payload_exchange",), recv_cores,
                      "contiguous_output_tokens", (("hbm", recv * layout.flag_bytes),
                                                    ("mte2_aiv", recv * layout.flag_bytes)),
                      (("polls_counted", "unknown_causal"),
                       ("poll_iteration_source", "combine:958-985/1570"),
                       ("poll_termination", "matching_peer_send_event"),
                       ("per_iteration_work", "MTE2 flag read + Compare/Sum + SFF issue"),
                       ("additional_spin_polls", "unknown; no universal count")), "output_tokens"),
        ProtocolPhase("receive_slots", ("receive_flags",), recv_cores,
                      "contiguous_output_tokens; wait only required topk slots", (
            ("hbm", recv * layout.data_region_bytes),
            ("mte2_aiv", recv * layout.data_region_bytes)),
                      (("downstream", "weighted combine arithmetic and final output store"),), "output_tokens"),
        ProtocolPhase("clear_data_flags", ("receive_slots",), recv_cores, "same_receive_owner", (
            ("hbm", recv * layout.flag_bytes), ("mte3", recv * layout.flag_bytes)), (), "output_tokens"),
    )
    retained: tuple[str, ...] = ("route weights", "weighted sum arithmetic", "final output write")
    replaced = ("route_unpack input payload read",)
    if source_tokens is not None:
        if top_k is None or top_k < 1 or source_tokens < 0 or recv != source_tokens * top_k:
            raise ModelingError("mc2_combine_output_tokens_must_match_return_slots")
        # BF16/FP16 -> FP32 per slot, multiply by FP32 router weight, add into
        # an explicitly zeroed FP32 accumulator, then cast once to output.
        # ProcessExpert completes FP32 accumulation before releasing the
        # incoming flags. The final output cast/store follows that release.
        clear = phases[-1]
        # CheckPackedTokenArriveBatch reads every data-as-flag block, then
        # CompareScalar examines a 64-element-aligned FP32 flag array. Scalar
        # GetValue/SFF work is counted separately, never priced as vector FLOPs.
        flags = top_k * layout.blocks * COMBINE_FLAG_ELEMS_PER_BLOCK
        compared = _align(flags, COMBINE_FLAG_MASK_LANES)
        mask_words = compared // COMBINE_FLAG_MASK_LANES
        successful_flags = _staged("receive_flags", ("payload_exchange",), recv_cores,
            "contiguous_output_tokens; one_successful_batch_flag_check", (
                ("initialize_flags", (("vector", source_tokens * compared),)),
                ("read_flags", _read(recv * layout.flag_bytes)),
                ("compare_flags", (("vector", source_tokens * compared),)),
            ), owner_basis="output_tokens", details=(
                ("polls_counted", "unknown_causal"),
                ("poll_iteration_source", "combine:958-985/1570"),
                ("poll_termination", "matching_peer_send_event"),
                ("per_iteration_work", "MTE2 flag read + Compare/Sum + SFF issue"),
                ("additional_spin_polls", "unknown; no universal count"),
                ("scalar_instruction_counts", {
                    "ub_uint64_mask_reads": source_tokens * mask_words,
                    "scalar_sff_calls": source_tokens * mask_words,
                    "successful_mask_branch_tests": source_tokens * mask_words,
                }),
                ("scalar_timing", "unpriced; no_scalar_instruction_service_declaration"),
                ("source_domain", "no_2D_expert_mask_or_special_experts"),
            ))
        # Payload is consumed once, inside each top-k read/reduction chain.
        # Keep the named boundary for caller graph compatibility, not a second
        # payload read. Native queue depth is unknown; this is an explicit
        # conservative serial-slot schedule, not recovered issue timing.
        ready_slots = ProtocolPhase("receive_slots", ("receive_flags",), recv_cores,
            "payload_read_owned_by_weighted_reduce", owner_basis="output_tokens")
        steps = [("weights", _read(recv * _ROUTER_WEIGHT_BYTES)),
                 ("initialize_accumulator", (("vector", source_tokens * layout.width),))]
        for slot in range(top_k):
            steps.extend((
                (f"slot{slot}_read", _read(source_tokens * layout.data_region_bytes)),
                (f"slot{slot}_cast", (("vector", source_tokens * layout.width),)),
                (f"slot{slot}_multiply", (("vector", source_tokens * layout.width),)),
                (f"slot{slot}_accumulate", (("vector", source_tokens * layout.width),)),
            ))
        phases = phases[:2] + (successful_flags, ready_slots,
            _staged("weighted_reduce", ("receive_slots",), recv_cores,
            "contiguous_output_tokens_with_serial_topk_reduction", tuple(steps),
            owner_basis="output_tokens", details=(
                ("token_repeat_schedule", "serial_per_token; fractional_expected_tail_retained"),
                ("slot_schedule", "conservative_serial; native_bufferNum_unidentified"),
                ("scalar_instruction_counts", {"ub_fp32_router_weight_reads": recv,
                                                "topk_loop_iterations": recv}),
                ("scalar_timing", "unpriced; no_scalar_instruction_service_declaration"),
            )),
            ProtocolPhase(clear.name, ("weighted_reduce",), clear.owner_domain,
                          clear.ownership, clear.work, clear.details, clear.owner_basis),
            _staged("publish_output", ("clear_data_flags",), recv_cores,
                    "contiguous_output_tokens_after_FP32_accumulation_and_flag_release", (
                ("cast", (("vector", source_tokens * layout.width),)),
                ("write_output", _write(source_tokens * layout.payload_bytes)),
            ), owner_basis="output_tokens"),)
        retained, replaced = ("router weight producer",), ("route_unpack payload, weights, reduction and output",)
    return ProtocolPlan("combine", layout, phases, replaced, retained,
                        ("additional flag polling iterations and scalar instruction timing",
                         "unlisted scalar address/control instructions and optional expert metadata",
                         "native UB queue count and active owner mapping require actual routed slots"),
                        "expected_assignments" if any(float(n) % 1 for n in (rows, recv)) else "declared_integer_counts")


#: The native plan frames rows over at least two AIV owners (``max(2, units)``).
MIN_PROTOCOL_AIV_OWNERS = 2


@dataclass(frozen=True, slots=True)
class Mc2ProtocolDeclaration:
    """Rank-local MC2 work and directed peer geometry for the native protocol."""

    kind: Literal["dispatch", "combine"]
    width: int
    dtype: str
    source_assignments: float
    received_assignments: float
    experts: int
    ep: int
    source_tokens: Slot[float] = EMPTY_SLOT
    top_k: Slot[int] = EMPTY_SLOT
    global_bs: int = 0
    enable_group_send: bool = False
    payload_dtype: Slot[str] = EMPTY_SLOT
    dispatch_quant: str = "none"
    is_scaling_down: bool = False
    shared_expert_ranks: int = 0
    has_smooth_scale: bool = False
    uniform_payload_bytes: Slot[float] = EMPTY_SLOT
    route_matrix: tuple[tuple[int, ...], ...] = ()
    route_matrix_bytes: tuple[tuple[float, ...], ...] = ()
    route_reverse: bool = False


def contract(declaration: Mc2ProtocolDeclaration, aiv_count: int) -> ProtocolPlan:
    if declaration.kind == "dispatch":
        layout = dispatch_layout(
            declaration.width, input_dtype=declaration.dtype,
            payload_dtype=declaration.payload_dtype.value_or(declaration.dtype),
            quant_mode=declaration.dispatch_quant,
        )
        if not declaration.source_tokens.present or not declaration.top_k.present:
            raise ModelingError("mc2_dispatch_requires_source_tokens_and_top_k")
        return dispatch_plan(
            layout, source_assignments=declaration.source_assignments,
            received_assignments=declaration.received_assignments,
            experts=declaration.experts, ep=declaration.ep, aiv_count=aiv_count,
            source_tokens=declaration.source_tokens.value, top_k=declaration.top_k.value,
            global_bs=declaration.global_bs, enable_group_send=declaration.enable_group_send,
            is_scaling_down=declaration.is_scaling_down, shared_expert_ranks=declaration.shared_expert_ranks,
            has_smooth_scale=declaration.has_smooth_scale,
        )
    return combine_plan(
        combine_layout(declaration.width, dtype=declaration.dtype),
        source_assignments=declaration.source_assignments, received_assignments=declaration.received_assignments,
        experts=declaration.experts, ep=declaration.ep, aiv_count=aiv_count,
        source_tokens=declaration.source_tokens.value if declaration.source_tokens.present else None,
        top_k=declaration.top_k.value if declaration.top_k.present else None,
        global_bs=declaration.global_bs, enable_group_send=declaration.enable_group_send,
    )


def _transport_cells(
    declaration: Mc2ProtocolDeclaration,
    layout: RowLayout,
    group: tuple[int, ...],
    sources: tuple[int, ...],
) -> tuple[tuple[int, int, int, int, float, int], ...]:
    uniform_bytes = declaration.uniform_payload_bytes.value_or(declaration.source_assignments * layout.packet_bytes)
    payload = directed_transport_cells(
        group=group, sources=sources, packet_bytes=layout.packet_bytes,
        route_matrix=declaration.route_matrix, route_reverse=declaration.route_reverse,
        route_matrix_bytes=declaration.route_matrix_bytes, uniform_payload_bytes=uniform_bytes,
        count=False,
    )
    counts = directed_transport_cells(
        group=group, sources=sources, experts=declaration.experts, count=True,
    ) if declaration.kind == "dispatch" else ()
    return (*payload, *counts)


def native_peer_bytes(declaration: Mc2ProtocolDeclaration) -> tuple[tuple[float, ...], ...]:
    """Project framed dispatch/combine traffic, including count exchanges."""
    group = tuple(range(declaration.ep))
    layout = contract(declaration, MIN_PROTOCOL_AIV_OWNERS).layout
    matrix = [[0.0 for _ in group] for _ in group]
    for _, _, src, dst, amount, _ in _transport_cells(declaration, layout, group, group):
        matrix[src][dst] += amount
    return tuple(tuple(row) for row in matrix)


# Caller citations used when projecting source evidence.
_CALLER_OPS_FUSED_MOE = SourceRef('', '', 'vllm-ascend/vllm_ascend/ops/fused_moe', '')

_COMM_QUANT_MODE_MX = 4
_FUSED_MC2_QUANTIZED_MODE = 3
_COMM_QUANT_OPS_PER_ELEMENT = 3
_DISPATCH_FFN_BF16_SYMBOLS = frozenset({DISPATCH_FFN_COMBINE_BF16, DISPATCH_FFN_COMBINE_BF16_KERNEL})
_DISPATCH_FFN_QUANT_SYMBOLS = frozenset({
    "dispatch_ffn_combine", "_C_ascend.dispatch_ffn_combine",
    DISPATCH_FFN_COMBINE, DISPATCH_FFN_COMBINE_W4A8,
})
_BF16_SWIGLU_OPS_PER_ELEMENT = 8  # Five arithmetic operations and three casts.
_HCCL_STARTUP_PHASES = 3  # Host submission, device launch, and peer rendezvous.
_PEER_RENDEZVOUS_ROUNDS = 3  # Publish windows, signal readiness, and acknowledge.

_GATHER = frozenset({"moe_allgather_dp_pcp", "moe_allgather_ep_sp"})
_SCATTER = frozenset({"moe_reduce_scatter_dp_pcp", "moe_reduce_scatter_ep_sp"})
_TP_GATHER = frozenset({"mc2_all_gather_matmul", cann_symbols.AllGatherMatmulV2})
_TP_ALL_REDUCE = frozenset({
    "mc2_matmul_all_reduce", "matmul_all_reduce_arch35",
})
_TP = _TP_GATHER | _TP_ALL_REDUCE | frozenset({
    "mc2_matmul_reduce_scatter", cann_symbols.MatmulReduceScatterV2,
})
_FUSED = frozenset({"cann_megamoe_fusion", "dispatch_ffn_combine"}) | _DISPATCH_FFN_BF16_SYMBOLS
_IMPLEMENTATIONS = (
    _GATHER
    | _SCATTER
    | _TP
    | _FUSED
    | frozenset(
        {
            "mc2_dispatch_arch22",
            "mc2_combine_arch22",
            "mc2_dispatch_arch35",
            "mc2_combine_arch35",
        }
    )
)


def _row_format(dtype: str) -> str:
    normalized = canonical_format(dtype.strip().lower().replace("-", "_"))
    aliases = {
        "w8a8": "int8",
        "fp8": "fp8_e4m3",
        "fp4": "fp4_e2m1",
        "mx_fp4": "mxfp4",
        "mxfp4_e2m1": "mxfp4",
        "float4_e2m1fn_x2": "fp4_e2m1",
        "mx_fp8": "mxfp8",
        "mxfp8_e4m3": "mxfp8",
    }
    return aliases.get(normalized, normalized)


def _precision(dtype: str) -> ComputePrecision:
    match _row_format(dtype):
        case ("bf16" | "fp16" | "fp32" | "hf32" | "int8" | "int4" | "fp8_e4m3"
              | "fp8_e5m2" | "hifloat8" | "mxfp8" | "mxfp4" | "fp4_e2m1") as precision:
            return precision
    raise ModelingError(f"mc2_compute_dtype_unsupported:{dtype}")


def _row_bytes(width: int, dtype: str) -> int:
    precision = _row_format(dtype)
    if precision in {"mxfp4", "mxfp8"}:
        payload = ceil(width / 2) if precision == "mxfp4" else width
        return payload + align_up(ceil(width / MX_GROUP_SIZE), 2)
    return ceil(width * dtype_bytes(precision))


@dataclass(frozen=True, slots=True)
class _Traffic:
    send: float = 0
    receive: float = 0
    busiest_peer: float = 0

    @property
    def directional_bytes(self) -> float:
        return max(self.send, self.receive)


def _routing_traffic(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, row: int, *,
    combine: bool, gather: bool, status_per_peer: int = 0,
) -> _Traffic:
    group = op.hccl_group.value if op.hccl_group.present else None
    if group is None or len(group.ranks) < 2:
        if op.declared_work.hccl_bytes:
            raise ValueError("mc2_communication_requires_group")
        return _Traffic()
    if gather:
        total = row * spec.tokens * (len(group.ranks) - 1)
        return _Traffic(total, total, row * spec.tokens)
    local = group.ranks.index(op.occurrence_key[2])
    matrix = spec.native_combine_peer_bytes if combine and spec.stage == "fused_dispatch_ffn_combine" else spec.native_peer_bytes
    if matrix:
        if len(matrix) != len(group.ranks) or any(len(peers) != len(matrix) for peers in matrix):
            raise ValueError("mc2_native_traffic_group_size_mismatch")
        row_sends = matrix[local]
        row_receives = tuple(peers[local] for peers in matrix)
        return _Traffic(ceil(sum(row_sends)), ceil(sum(row_receives)), ceil(max((*row_sends, *row_receives))))
    routing = spec.routing.value if spec.routing.present else None
    if (spec.variant == "megamoe_fused" and routing is not None
            and not routing.ordered_routes and not routing.uniform_source_assignments
            and routing.routing_policy == "balanced"):
        declared = spec.combine_link_bytes if combine else spec.dispatch_link_bytes
        if declared > 0:
            return _Traffic(ceil(declared), ceil(declared), ceil(declared / (len(group.ranks) - 1)))
    if routing is None:
        if spec.tokens or op.declared_work.hccl_bytes:
            raise ValueError("mc2_communication_requires_ordered_routes")
        return _Traffic()
    if (not routing.ordered_routes and not routing.uniform_source_assignments
            and (spec.tokens or op.declared_work.hccl_bytes or routing.global_routed_tokens)):
        raise ValueError("mc2_communication_requires_ordered_routes")
    if routing.ep_world_size != len(group.ranks):
        raise ValueError("mc2_routing_group_size_mismatch")
    sends: Counter[int] = Counter()
    receives: Counter[int] = Counter()
    if not routing.ordered_routes and routing.uniform_source_assignments:
        outgoing, incoming, _ = routing.uniform_rank_traffic(local)
        sends_by_peer, receives_by_peer = (incoming, outgoing) if combine else (outgoing, incoming)
        sends.update({peer: count * row for peer, count in enumerate(sends_by_peer) if peer != local and count})
        receives.update({peer: count * row for peer, count in enumerate(receives_by_peer) if peer != local and count})
    else:
        for route in routing.ordered_routes:
            src, dst = route.source_rank, route.destination_rank
            if combine:
                src, dst = dst, src
            if src == dst:
                continue
            if src == local:
                sends[dst] += row
            if dst == local:
                receives[src] += row
    if status_per_peer:
        for peer in range(len(group.ranks)):
            if peer != local:
                sends[peer] += status_per_peer
                receives[peer] += status_per_peer
    status = spec.status_bytes if not status_per_peer else 0
    return _Traffic(
        sum(sends.values()) + status * len(sends),
        sum(receives.values()) + status * len(receives),
        max((*sends.values(), *receives.values()), default=0)
        + (status if sends or receives else 0),
    )


def _ports_bytes(ports: tuple[TensorPortContract, ...], layouts: tuple[PhysicalTensorLayout, ...]) -> int:
    if ports:
        return sum(port.physical_bytes for port in ports if not port.onchip_ub_resident)
    return sum(layout.physical_bytes for layout in layouts)


def _window_bytes(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, fallback: float) -> float:
    axis = op.hccl_group.value.group_id.partition(":")[0] if op.hccl_group.present else ""
    return hw.runtime_env.value.effective_buffsize_bytes(axis) if hw.runtime_env.present and axis else fallback


def _startup_us(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, tier: str, hop_us: float, barrier_ns: float) -> float:
    eager_ns = hw.primitive_band("P18_hccl_collective_band", "startup_ns", mode=tier).value_or(0.0)
    eager_ns = eager_ns or hw.primitive_band("P18_hccl_collective_band", "startup_ns").value_or(0.0)
    device_ns = hw.primitive_band("P19_direct_peer_window", "status_sync_ns", mode=tier).value_or(0.0)
    device_ns = device_ns or hw.primitive_band(
        "P18_hccl_collective_band", "startup_blocked_ns", mode=tier,
    ).value_or(0.0)
    if not device_ns:
        # With no blocked measurement, estimate the device phase from eager
        # startup and retain the round trips and local barriers it must cover.
        event_ns = hw.primitive_band("P16_multistream_core_control", "stream_event_ns").value_or(0.0)
        rendezvous_ns = _PEER_RENDEZVOUS_ROUNDS * (2 * hop_us * 1000 + barrier_ns + event_ns)
        device_ns = max(eager_ns / _HCCL_STARTUP_PHASES, rendezvous_ns)
    return (device_ns if op.capture_mode == "aclgraph_full" else max(device_ns, eager_ns)) / 1000


def _transfer(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec, traffic: _Traffic,
    stage_id: str, *, off_chip: bool = True, collective_startup: bool = True, routed_chunks: int = 1,
) -> tuple[LeafStageSpec, float]:
    amount = traffic.directional_bytes
    if not amount:
        return LeafStageSpec(stage_id, keep_empty=True), 0.0
    if not op.hccl_group.present or op.hccl_group.value.fabric_tier == "infer":
        raise ValueError("mc2_communication_requires_fabric_tier")
    group = op.hccl_group.value
    fabric_tier = hw.fabric.value.tier(group.fabric_tier) if hw.fabric.present else None
    fabric = fabric_tier.value if fabric_tier is not None and fabric_tier.found else None
    overlay = next((entry for entry in hw.links if entry.fabric_tier == group.fabric_tier), None)
    peak = group.effective_rank_peak_gbps or ((overlay.physical_peak_gbps or overlay.bw_gbps) if overlay else 0.0)
    if fabric is not None:
        base_service, latency_us, rails = fabric.service_bw_gbps, fabric.latency_us, fabric.rails
        if overlay is None and not peak:
            peak = fabric.aggregate_physical_peak_gbps(len(group.ranks))
    elif overlay is not None:
        base_service, latency_us, rails = overlay.bw_gbps, overlay.latency_us, overlay.rails
    else:
        raise ValueError(f"mc2_unknown_fabric_tier:{group.fabric_tier}")
    port_rate = base_service * rails
    peers = len(group.ranks) - 1
    fanout = peers if group.link_semantics == "per_pair" else 1
    if group.link_semantics == "shared":
        base_service /= len(group.ranks)
    primitive = hw.primitive_band(
        "P18_hccl_collective_band", "link_bytes_per_s", mode=group.fabric_tier,
    )
    if primitive.found:
        base_service = min(base_service, primitive.value / 1e9)
    service = min(peak, base_service * fanout * rails)
    if fanout > 1 and traffic.busiest_peer:
        service = min(service, base_service * rails * amount / traffic.busiest_peer)
    window = _window_bytes(op, hw, amount)
    rounds = max(routed_chunks, ceil(amount / window))
    # The routed hierarchy has separate local aggregation and remote exchange barriers.
    hierarchy = op.abi_binding.mc2_comm_alg == "hierarchy" or spec.mc2_comm_alg == "hierarchy"
    hops = 2 if hierarchy else 1
    sync_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0)
    startup_us = _startup_us(op, hw, group.fabric_tier, latency_us, sync_ns) if collective_startup else 0.0
    read, write = (traffic.send, traffic.receive) if off_chip else (0, 0)
    kind: Literal["nic_port", "sio_link", "hccs_port"]
    if group.transport == "RoCE":
        kind = "nic_port"
    elif group.fabric_tier == "d2d_intra_package":
        kind = "sio_link"
    else:
        kind = "hccs_port"
    port = FabricPortKey(kind, op.occurrence_key[2], group.fabric_tier, "bidir")
    # This port represents endpoint fanout. The stage cap limits the active
    # peers and traffic mix, while the port capacity is shared across calls.
    if fabric and fabric.semantics == "per_pair":
        port_rate *= max(1, fabric.domain_max_ranks - 1)
    work = ResourceWorkTerms(
        hbm_read_bytes=read,
        hbm_write_bytes=write,
        mte2_aiv_bytes=read,
        mte3_bytes=write,
        extended=(FabricPipeWork("hccl_tx", amount, "bytes", port, port_rate * 1e6),),
    )
    latency_ms = (
        (startup_us + rounds * (hops * latency_us + (hops - 1) * sync_ns / 1000)) / 1000
    )
    floor_us = amount / (peak * 1000)
    if fanout > 1 and traffic.busiest_peer and fabric:
        floor_us = max(floor_us, traffic.busiest_peer / (fabric.physical_peak_gbps * rails * 1000))
    return LeafStageSpec(
        stage_id, work, latency_ms=latency_ms,
        caps=(PipeCapTerm("hccl", service * 1e6, rate_scope="chip_total"),),
    ), floor_us


def _sum_work(stages: Sequence[LeafStageSpec]) -> ResourceWorkTerms:
    work = tuple(stage.work for stage in stages)
    cube: defaultdict[ComputePrecision, float] = defaultdict(int)
    vector: defaultdict[ComputePrecision, float] = defaultdict(int)
    for terms in work:
        for dtype, flops in terms.aic_flops:
            cube[dtype] += flops
        for dtype, ops in terms.aiv_ops_by_dtype:
            vector[dtype] += ops
    return ResourceWorkTerms(
        aic_flops=tuple(cube.items()),
        aiv_ops=sum(vector.values()),
        aiv_ops_by_dtype=tuple(vector.items()),
        mte1_bytes=sum(w.mte1_bytes for w in work),
        mte2_aic_bytes=sum(w.mte2_aic_bytes for w in work),
        mte2_aiv_bytes=sum(w.mte2_aiv_bytes for w in work),
        mte3_bytes=sum(w.mte3_bytes for w in work),
        fixpipe_bytes=sum(w.fixpipe_bytes for w in work),
        hbm_read_bytes=sum(w.hbm_read_bytes for w in work),
        hbm_write_bytes=sum(w.hbm_write_bytes for w in work),
        l2_bytes=sum(w.l2_bytes for w in work),
        hccl_bytes=sum(w.hccl_bytes + sum(
            term.amount for term in w.extended if isinstance(term, FabricPipeWork)
        ) for w in work),
    )


def _expert_stages(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, hw: ResolvedHardwareEnv,
) -> tuple[LeafStageSpec, LeafStageSpec, LeafStageSpec]:
    routing = spec.routing.value if spec.routing.present else None
    if routing is None or spec.intermediate_size <= 0:
        raise ValueError("mc2_fused_requires_expert_geometry")
    mode = op.abi_binding.fused_mc2_mode
    ep = routing.ep_world_size
    if op.abi_binding.implementation_id == "dispatch_ffn_combine":
        eligible = mode == 1 and hw.soc_arch == "A3" and 1 < ep <= 32
    else:
        runtime = hw.runtime_env.value if hw.runtime_env.present else None
        if runtime is None or "cann_ops_transformer" not in runtime.installed_providers:
            raise ValueError("cann_megamoe_fusion:optional_package_unavailable")
        eligible = (
            mode in {2, 3}
            and hw.soc_arch in {"A3", "A5"}
            and 1 < ep <= 64
            and 1 <= routing.top_k <= 16
            and 1024 <= spec.hidden_size <= 8192
            and not spec.hidden_size % 512
            and 256 <= spec.intermediate_size <= 4096
            and not spec.intermediate_size % 128
            and op.abi_binding.mc2_comm_alg != "hierarchy"
            and spec.mc2_comm_alg != "hierarchy"
        )
        if mode == _FUSED_MC2_QUANTIZED_MODE:
            eligible &= (hw.soc_arch == "A3" and _row_format(spec.dispatch_dtype) == "int8") or (
                hw.soc_arch == "A5" and _row_format(spec.dispatch_dtype) in {"mxfp4", "mxfp8"}
            )
    if not eligible or spec.has_lora or spec.has_shared_expert_overlap:
        raise ValueError("mc2_fused_ineligible_abi")
    rows, width, inter = routing.local_received_tokens, spec.hidden_size, spec.intermediate_size
    routed = _precision(spec.dispatch_dtype)
    weights = tuple(layout for layout in op.inputs if len(layout.logical_shape) >= 3)
    routed_weights = tuple(layout for layout in weights if not layout.name.startswith("shared"))
    shared_weights = tuple(layout for layout in weights if layout.name.startswith("shared"))
    weight_bytes = (
        sum(layout.physical_bytes for layout in routed_weights)
        if routed_weights
        else (
            3 * routing.active_experts_per_rank * width * _row_bytes(inter, spec.dtype)
            + spec.weight_scale_bytes
        )
    )
    shared_rows = spec.tokens if mode == _FUSED_MC2_QUANTIZED_MODE and shared_weights else 0
    shared = _precision(shared_weights[0].dtype) if shared_rows else routed
    weight_bytes += sum(layout.physical_bytes for layout in shared_weights) if shared_rows else 0
    dispatched = rows * _row_bytes(width, spec.dispatch_dtype) + shared_rows * _row_bytes(
        width, shared
    )
    intermediate = (rows + shared_rows) * _row_bytes(inter, spec.dispatch_dtype)
    gate_fixpipe = (rows + shared_rows) * inter * 2 * 4
    down_fixpipe = (rows + shared_rows) * width * 4
    gate = ResourceWorkTerms(
        aic_flops=tuple(
            (dtype, count * 4 * width * inter)
            for dtype, count in ((routed, rows), (shared, shared_rows))
            if count
        ),
        mte2_aic_bytes=weight_bytes,
        mte1_bytes=weight_bytes + dispatched,
        hbm_read_bytes=weight_bytes,
        fixpipe_bytes=gate_fixpipe,
    )
    # SwiGLU uses a negation, exp, addition, division and multiply per element.
    swiglu = (rows + shared_rows) * inter * 5
    activation = ResourceWorkTerms(
        aiv_ops=swiglu, aiv_ops_by_dtype=(("fp32", swiglu),), mte3_bytes=intermediate
    )
    down = ResourceWorkTerms(
        aic_flops=tuple(
            (dtype, count * 2 * width * inter)
            for dtype, count in ((routed, rows), (shared, shared_rows))
            if count
        ),
        mte1_bytes=intermediate,
        fixpipe_bytes=down_fixpipe,
    )
    return (
        LeafStageSpec("gate_up", gate),
        LeafStageSpec("swiglu", activation),
        LeafStageSpec("down", down),
    )


def _dispatch_ffn_bf16(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float]:
    """Build the A3 HCCS window, two Cube passes and BF16 AIV epilogues."""
    abi = op.abi_binding
    group = op.hccl_group.value if op.hccl_group.present else None
    routing = spec.routing.value if spec.routing.present else None
    if (
        hw.soc_arch != "A3" or group is None or group.transport != "HCCS" or routing is None
        or spec.stage != "fused_dispatch_ffn_combine" or spec.intermediate_size <= 0
        or spec.hidden_size <= 0 or spec.has_lora or spec.has_shared_expert_overlap
        or abi.fused_mc2_mode not in {0, 1} or spec.fused_mc2_mode not in {0, 1}
        or abi.comm_quant_mode.value_or(0) or spec.comm_quant_mode
        or "hierarchy" in {abi.mc2_comm_alg, spec.mc2_comm_alg}
        or any(_row_format(dtype) != "bf16" for dtype in (
            spec.dtype, spec.dispatch_dtype, spec.combine_dtype,
        ))
    ):
        raise ValueError("mc2_dispatch_ffn_bf16_ineligible_abi")
    # The BF16 implementation stages rows in HCCL windows, then copies
    # received rows into the local GM operand before releasing GMM1.
    width, inter, rows = spec.hidden_size, spec.intermediate_size, routing.local_received_tokens
    row = _row_bytes(width, "bf16")
    dispatch, dispatch_floor = _transfer(
        op, hw, spec, _routing_traffic(op, spec, row, combine=False, gather=False),
        "dispatch_hccs", off_chip=False, collective_startup=False,
    )
    combine, combine_floor = _transfer(
        op, hw, spec, _routing_traffic(op, spec, row, combine=True, gather=False),
        "combine_hccs", off_chip=False, collective_startup=False,
    )
    local = group.ranks.index(op.occurrence_key[2])
    route_count = (
        sum(route.source_rank == local for route in routing.ordered_routes)
        if routing.ordered_routes else routing.uniform_source_assignments[local]
        if routing.uniform_source_assignments else routing.local_input_tokens * routing.top_k
    )
    idx_bytes = int(dtype_bytes("int32"))
    score_bytes = int(dtype_bytes("fp32"))
    scatter_read = spec.tokens * row + route_count * idx_bytes
    expert_count = len(routing.per_expert_token_counts)
    sync_ms = (hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0)) / 1e6
    returned = rows * row
    # Unpermute multiplies the returned choices by their routing probabilities
    # and sums each token's choices. The first choice initializes the sum.
    reduction = (route_count + max(0, route_count - routing.local_input_tokens)) * width
    unpermute_read = route_count * (idx_bytes + score_bytes)
    output_write = spec.tokens * row
    entry = (
        LeafStageSpec("route_pack", ResourceWorkTerms(
            hbm_read_bytes=scatter_read, mte2_aiv_bytes=scatter_read, mte3_bytes=route_count * row,
        ), latency_ms=sync_ms),
        dispatch,
        LeafStageSpec("dispatch_local_gm", ResourceWorkTerms(
            mte2_aiv_bytes=returned, mte3_bytes=returned + expert_count * idx_bytes,
            hbm_write_bytes=expert_count * idx_bytes,
        ), latency_ms=sync_ms),
    )
    # The native epilogue separates the last two experts from the leading
    # bank, releasing SwiGLU for the leading bank while Cube finishes GMM1.
    counts = routing.per_expert_token_counts
    banks = tuple(bank for bank in (counts[:-2], counts[-2:]) if any(bank))
    gate, activation, down = [], [], []
    for index, bank in enumerate(banks):
        suffix = f"_{index}" if len(banks) > 1 else ""
        local_rows = sum(bank)
        active_experts = sum(count > 0 for count in bank)
        gate_weights = active_experts * 2 * inter * row
        down_weights = active_experts * inter * row
        gate_bytes = gate_weights + local_rows * row
        activated = local_rows * _row_bytes(inter, "bf16")
        gate_result = 2 * activated
        down_bytes = down_weights + activated
        swiglu = local_rows * inter * _BF16_SWIGLU_OPS_PER_ELEMENT
        gate.append(LeafStageSpec("gate_up" + suffix, ResourceWorkTerms(
            aic_flops=(("bf16", 2 * local_rows * width * (2 * inter)),),
            hbm_read_bytes=gate_weights, mte2_aic_bytes=gate_bytes,
            mte1_bytes=gate_bytes, fixpipe_bytes=gate_result,
        )))
        activation.append(LeafStageSpec("swiglu" + suffix, ResourceWorkTerms(
            aiv_ops_by_dtype=(("fp32", swiglu),),
            mte2_aiv_bytes=gate_result, mte3_bytes=activated,
        ), latency_ms=sync_ms))
        down.append(LeafStageSpec("down" + suffix, ResourceWorkTerms(
            aic_flops=(("bf16", 2 * local_rows * inter * width),),
            hbm_read_bytes=down_weights, mte2_aic_bytes=down_bytes,
            mte1_bytes=down_bytes, fixpipe_bytes=local_rows * row,
        )))
    exit_stages = (
        LeafStageSpec("combine_peer_window", ResourceWorkTerms(
            mte2_aiv_bytes=returned, mte3_bytes=returned,
        )),
        combine,
        LeafStageSpec("unpermute", ResourceWorkTerms(
            aiv_ops_by_dtype=(("fp32", reduction),) if reduction else (),
            hbm_read_bytes=unpermute_read, hbm_write_bytes=output_write,
            mte2_aiv_bytes=unpermute_read + route_count * row, mte3_bytes=output_write,
        ), latency_ms=sync_ms),
    )
    edges = [
        SyncEdge(a.stage_id, b.stage_id)
        for a, b in pairwise((*entry, *gate, *down, *exit_stages))
    ]
    edges.extend(SyncEdge(gmm1.stage_id, swiglu.stage_id) for gmm1, swiglu in zip(gate, activation, strict=True))
    edges.extend(SyncEdge(swiglu.stage_id, gmm2.stage_id) for swiglu, gmm2 in zip(activation, down, strict=True))
    edges.extend(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(activation))
    return (*entry, *gate, *activation, *down, *exit_stages), tuple(edges), dispatch_floor + combine_floor


def _lineage(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, total: ResourceWorkTerms, link_us: float, floor_ms: float,
) -> CaptureAndCalibrationLineage:
    abi = op.abi_binding
    arch = hw.microarch.value if hw.microarch.present else None
    peaks = dict(hw.vector_peaks_tflops)
    cube_us = sum(
        amount / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, amount in total.aic_flops
    )
    vector_us = total.vector_time_us(peaks)
    compute = max(cube_us, vector_us)
    for pipe, amount in (("mte1", total.mte1_bytes), ("fixpipe", total.fixpipe_bytes)):
        if amount:
            if arch is None:
                raise ValueError(f"mc2_pipe_requires_microarch:{pipe}")
            compute = max(compute, amount * 1e6 / arch.chip_pipe_rate(pipe))
    read = total.hbm_read_bytes / ((arch.hbm_read_gbps if arch else hw.hbm_peak_gbps) * 1000)
    write = total.hbm_write_bytes / ((arch.hbm_write_gbps if arch else hw.hbm_peak_gbps) * 1000)
    alpha = arch.hbm_rw_alpha if arch else 1.0
    hbm = max(read + alpha * write, write + alpha * read)
    launch = floor_ms * 1000
    bound = TheoreticalLowerBound(
        compute, hbm, link_us, launch, l_star_us=max(compute, hbm, link_us, launch)
    )
    return CaptureAndCalibrationLineage(
        op.occurrence_key,
        op.source_logical_ids,
        op.family,
        abi.implementation_id,
        abi.aclnn_symbol,
        "MIX" if total.aic_flops else "AIV",
        op.capture_eligibility.value_or(CaptureEligibility(True, op.capture_mode, "device_kernel")),
        bound,
        hw.primitive_binding.manifest_sha256,
        abi.upstream_source_ref,
    )


def _wire_row_bytes(
    spec: MoeDispatchKernelSpec,
    hw: ResolvedHardwareEnv,
    mode: int,
    *,
    combine: bool,
    framed: bool,
) -> int:
    row_dtype = _row_format(spec.combine_dtype if combine else spec.dispatch_dtype)
    input_dtype = _row_format(spec.dtype)
    if framed and (mode == 0 or (combine and mode == 2)):
        if combine:
            layout = combine_row_layout(spec.hidden_size, dtype=row_dtype)
        else:
            scale_bytes = ceil(spec.activation_scale_bytes / spec.tokens) if spec.tokens else 0
            layout = dispatch_row_layout(
                spec.hidden_size, input_dtype=input_dtype, payload_dtype=row_dtype,
                quant_mode="none", input_scale_bytes=scale_bytes,
            )
        return layout.packet_bytes if hw.soc_arch == "A5" else (
            layout.payload_bytes + layout.scale_bytes + (0 if combine else TRIPLE_META_BYTES)
        )
    if framed and not combine and mode == 2:
        if row_dtype not in FLOAT_ROWS | {"int8"}:
            raise ValueError("mc2_int8_dispatch_requires_int8_payload")
        layout = dispatch_row_layout(
            spec.hidden_size, input_dtype=input_dtype, payload_dtype="int8", quant_mode="per_token",
        )
        return layout.packet_bytes if hw.soc_arch == "A5" else layout.materialized_bytes
    if mode == _COMM_QUANT_MODE_MX:
        if hw.soc_arch != "A5":
            raise ValueError("mc2_mx_communication_requires_a5")
        row_dtype = (
            "mxfp4" if not combine and row_dtype in {"mxfp4", "fp4_e2m1"} else "mxfp8"
        )
        if framed and not combine:
            layout = dispatch_row_layout(
                spec.hidden_size, input_dtype=input_dtype,
                payload_dtype="fp4_e2m1" if row_dtype == "mxfp4" else "fp8_e4m3", quant_mode="mx",
            )
            return layout.packet_bytes
    elif mode == 2 and not combine and row_dtype in FLOAT_ROWS:
        row_dtype = "int8"
    row_bytes = _row_bytes(spec.hidden_size, row_dtype)
    scale = FP32_SCALE_BYTES if mode == 2 and not combine else 0
    if not combine and mode != _COMM_QUANT_MODE_MX and spec.activation_scale_bytes and spec.tokens:
        scale = max(scale, ceil(spec.activation_scale_bytes / spec.tokens))
    wire = row_bytes + scale
    if framed:
        # The A5 fullmesh row carries a 3 x int32 dispatch record, with status in each frame.
        wire = (
            align_up(wire, UB_ALIGN_BYTES) + (UB_ALIGN_BYTES if not combine else 0)
            if hw.soc_arch == "A5"
            else wire + (TRIPLE_META_BYTES if not combine else 0)
        )
        if hw.soc_arch == "A5":
            wire = ceil(wire / FRAME_PAYLOAD_BYTES) * FRAME_WIRE_BYTES
    return wire


class Mc2PhysicsKernel:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        impl = abi.implementation_id
        if op.spec.kind != "moe_dispatch" or impl not in _IMPLEMENTATIONS:
            raise ValueError(f"mc2_unsupported_binding:{impl}:{op.spec.kind}")
        spec = op.spec
        if impl in _DISPATCH_FFN_BF16_SYMBOLS or impl == "dispatch_ffn_combine":
            if abi.aclnn_symbol in _DISPATCH_FFN_BF16_SYMBOLS:
                bf16_stages, edges, link_us = _dispatch_ffn_bf16(op, hw, spec)
                return self._program(op, hw, spec, impl, bf16_stages, edges, link_us)
            if impl != "dispatch_ffn_combine" or abi.aclnn_symbol not in _DISPATCH_FFN_QUANT_SYMBOLS:
                raise ValueError(f"mc2_unsupported_dispatch_ffn_combine_symbol:{abi.aclnn_symbol}")
        fused = impl in _FUSED
        combine = spec.stage == "combine" or impl in _SCATTER or impl.startswith("mc2_combine_")
        gather = (
            impl in _GATHER
            or impl in _SCATTER
            or spec.variant
            in {
                "moe_allgather_dispatch",
                "moe_reducescatter_combine",
            }
        )
        tp = impl in _TP
        if tp:
            stages, edges, link_us = _tp_pipeline(op, hw, spec, impl)
            return self._program(op, hw, spec, impl, stages, edges, link_us)
        fp_row = _row_bytes(spec.hidden_size, spec.dtype)
        ingress: float = _ports_bytes(op.input_ports, op.inputs)
        if fused:
            ingress = _ports_bytes(op.input_ports[:1], op.inputs[:1])
        ingress = ingress if op.input_ports or op.inputs else spec.tokens * fp_row
        mode = abi.comm_quant_mode.value if abi.comm_quant_mode.present else spec.comm_quant_mode
        if fused and mode == 0 and _row_format(spec.dispatch_dtype) in {"mxfp4", "mxfp8"}:
            mode = _COMM_QUANT_MODE_MX
        int8_dispatch = not (combine or gather or fused) and mode == 2
        output_row = (
            spec.hidden_size + FP32_SCALE_BYTES if int8_dispatch
            else _row_bytes(spec.hidden_size, spec.combine_dtype if combine or fused else spec.dispatch_dtype)
        )
        egress = (
            _ports_bytes(op.output_ports, op.outputs)
            if op.output_ports or op.outputs
            else (
                spec.tokens
                if combine or fused or not spec.routing.present
                else spec.routing.value.local_received_tokens
            )
            * output_row
        )
        wire = _wire_row_bytes(spec, hw, mode, combine=combine, framed=not gather)
        routing = spec.routing.value if spec.routing.present else None
        # A3 FullMesh CalAndSendCntByExp writes a complete aligned count
        # and status record for each destination expert, including empty ones.
        a3_fullmesh_dispatch = (hw.soc_arch == "A3" and not (combine or gather or fused)
                                and (abi.mc2_comm_alg or spec.mc2_comm_alg) == "fullmesh"
                                and routing is not None)
        status_per_peer = (spec.status_bytes or UB_ALIGN_BYTES * len(routing.per_expert_token_counts)
                           if a3_fullmesh_dispatch and routing is not None else 0)
        traffic = _routing_traffic(op, spec, wire, combine=combine, gather=gather,
                                   status_per_peer=status_per_peer)
        transfer, link_us = _transfer(
            op, hw, spec, traffic, "peer_transfer", off_chip=not fused, routed_chunks=spec.internal_chunks,
        )
        top_k = routing.top_k if routing else spec.top_k
        reduction = spec.hidden_size * spec.tokens * (2 * top_k - 1) if combine or fused else 0
        # Scale generation and requantization are skipped for an already materialized port.
        materialized = bool(op.input_ports and op.input_ports[0].quant_already_materialized)
        quantizes = mode == _COMM_QUANT_MODE_MX or (mode == 2 and not combine)
        quantize = (
            _COMM_QUANT_OPS_PER_ELEMENT * spec.tokens * spec.hidden_size
            if quantizes and not materialized else 0
        )
        if int8_dispatch and not materialized:
            quantize = spec.tokens * (INT8_QUANT_OPS * spec.hidden_size - 1)
        if combine and mode == _COMM_QUANT_MODE_MX:
            quantize += (
                routing.local_received_tokens if routing else spec.tokens
            ) * spec.hidden_size
        stages = [
            LeafStageSpec(
                "issue_done",
                ResourceWorkTerms(
                    hbm_read_bytes=ingress,
                    mte2_aiv_bytes=ingress,
                    aiv_ops=quantize,
                    aiv_ops_by_dtype=(("fp32", quantize),) if quantize else (),
                ),
            )
        ]
        compute = _expert_stages(op, spec, hw) if fused else ()
        stages.append(transfer)
        stages.append(LeafStageSpec("peer_arrival", keep_empty=True))
        stages.extend(compute)
        if fused:
            returned = _routing_traffic(
                op,
                spec,
                _row_bytes(spec.hidden_size, spec.combine_dtype),
                combine=True,
                gather=False,
            )
            return_stage, return_us = _transfer(
                op, hw, spec, returned, "return_transfer", off_chip=False,
                collective_startup=not traffic.directional_bytes, routed_chunks=spec.internal_chunks,
            )
            stages.append(return_stage)
            link_us += return_us
        stages.append(
            LeafStageSpec(
                "drain_done",
                ResourceWorkTerms(
                    aiv_ops=reduction,
                    aiv_ops_by_dtype=(("fp32", reduction),) if reduction else (),
                    hbm_write_bytes=egress,
                    mte3_bytes=egress,
                ),
            )
        )
        stages.append(LeafStageSpec("consumer_ready", keep_empty=True))
        edges = tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages))
        return self._program(op, hw, spec, impl, stages, edges, link_us)

    @staticmethod
    def _program(
        op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec, impl: str,
        stages: Sequence[LeafStageSpec], edges: tuple[SyncEdge, ...], link_us: float,
    ) -> LeafExecutionProgram:
        total = _sum_work(stages)
        envelope = hw.dispatch_envelope.value if hw.dispatch_envelope.present else None
        floor_ms = envelope.min_kernel_floor_ms if envelope else 0.0
        lineage = _lineage(op, hw, total, link_us, floor_ms)
        overlap = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "comm_hccl_ep_mc2"))
        return LeafExecutionProgram(
            op.occurrence_key,
            op.family,
            impl,
            "dag",
            total,
            lineage,
            overlap,
            op.output_ports,
            stages=tuple(stages),
            sync_edges=edges,
            floor=LowerBoundFloor(minimum_ms=floor_ms, provenance="p15_dispatch_envelope"),
            memory_delta=MemoryFootprintDelta(
                workspace_peak_bytes=op.workspace_bytes,
                l2_miss_bytes=round(total.total_hbm_bytes),
                hbm_read_bytes=round(total.hbm_read_bytes),
                hbm_write_bytes=round(total.hbm_write_bytes),
                persistent_delta_bytes=spec.symmetric_recv_buffer_bytes,
                persistent_pool="megamoe_symbuf" if spec.symmetric_recv_buffer_bytes else "none",
            ),
        )


def _row_portion(total: float, start: int, stop: int, tokens: int) -> float:
    if total % 1:
        return total * (stop - start) / tokens
    return int(total) * stop // tokens - int(total) * start // tokens


def _tp_pipeline(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec, impl: str,
) -> tuple[list[LeafStageSpec], tuple[SyncEdge, ...], float]:
    work = op.declared_work
    if not work.aic_flops:
        raise ValueError("mc2_tp_matmul_requires_tagged_cube_work")
    group = op.hccl_group.value if op.hccl_group.present else None
    if work.hccl_bytes and (group is None or len(group.ranks) < 2):
        raise ValueError("mc2_communication_requires_group")
    tokens = int(spec.tokens)
    if tokens != spec.tokens or tokens < 1 or spec.hidden_size < 1 or spec.internal_chunks < 0:
        raise ValueError("mc2_tp_invalid_tiling")
    gather = impl in _TP_GATHER
    all_reduce = impl in _TP_ALL_REDUCE
    wire_bytes = round(work.hccl_bytes)
    chunks = min(tokens, max(1, spec.internal_chunks), MAX_MC2_INTERNAL_CHUNKS)
    rows_per_wave = tokens
    if spec.internal_chunks == 0 and group and len(group.ranks) > 1:
        chunks, rows_per_wave = tp_auto_tiling(tokens, hw.microarch.value.aic_count if hw.microarch.present else 1)
    tiler_partition = (chunks - 1) * rows_per_wave < tokens <= chunks * rows_per_wave
    slot_depth = 2 if spec.independent_buffers or all_reduce or spec.internal_chunks == 0 else 1
    rows, remainder = divmod(tokens, chunks)
    stages = []
    edges = []
    link_us = 0.0
    ingress = (
        _ports_bytes(op.input_ports, op.inputs)
        if op.input_ports or op.inputs else tokens * _row_bytes(spec.hidden_size, spec.dtype)
    )
    egress = (
        _ports_bytes(op.output_ports, op.outputs)
        if op.output_ports or op.outputs else tokens * _row_bytes(spec.hidden_size, spec.combine_dtype)
    )
    start = 0
    # Charge launch startup on the first nonempty collective stage.
    collective_startup = True
    for index in range(chunks):
        stop = min(tokens, start + rows_per_wave) if tiler_partition else start + rows + (index < remainder)

        portion = partial(_row_portion, start=start, stop=stop, tokens=tokens)
        issue = f"issue_{index}"
        cube = f"matmul_{index}"
        transfer = f"peer_transfer_{index}"
        done = f"drain_{index}"
        read, write = portion(ingress), portion(egress)
        stages.append(LeafStageSpec(issue, ResourceWorkTerms(hbm_read_bytes=read, mte2_aic_bytes=read)))
        if index >= slot_depth:
            edges.append(SyncEdge(f"drain_{index - slot_depth}", issue, "control"))
        stages.append(LeafStageSpec(cube, ResourceWorkTerms(
            aic_flops=tuple((dtype, portion(amount)) for dtype, amount in work.aic_flops),
            mte1_bytes=portion(work.mte1_bytes),
            fixpipe_bytes=portion(work.fixpipe_bytes),
        )))
        if index:
            edges.append(SyncEdge(f"matmul_{index - 1}", cube, "control"))
        if all_reduce and group and len(group.ranks) > 1:
            rank = group.ranks.index(op.occurrence_key[2])
            world = len(group.ranks)
            rows_in_chunk = stop - start
            owned = column_shard_elements(rows_in_chunk, spec.hidden_size, world, rank)
            elements = rows_in_chunk * spec.hidden_size
            element_bytes = dtype_bytes(spec.combine_dtype)
            sent = int((elements - owned) * element_bytes)
            received = int((world - 1) * owned * element_bytes)
            reduced = f"reduce_{index}"
            returned = f"all_gather_{index}"
            rs, rs_us = _transfer(
                op, hw, spec, _Traffic(sent, received), transfer, collective_startup=collective_startup,
            )
            ag, ag_us = _transfer(
                op, hw, spec, _Traffic(received, sent), returned, collective_startup=False,
            )
            collective_startup = False
            additions = (world - 1) * owned
            stages.extend((rs, LeafStageSpec(reduced, ResourceWorkTerms(
                aiv_ops=additions, aiv_ops_by_dtype=((_precision(spec.combine_dtype), additions),),
            )), ag))
            edges.extend((SyncEdge(issue, cube), SyncEdge(cube, transfer),
                          SyncEdge(transfer, reduced), SyncEdge(reduced, returned),
                          SyncEdge(returned, done)))
            if index:
                edges.append(SyncEdge(f"all_gather_{index - 1}", transfer, "control"))
            link_us += rs_us + ag_us
        else:
            amount = round(portion(wire_bytes))
            stage, service_us = _transfer(
                op, hw, spec, _Traffic(amount, amount), transfer, collective_startup=collective_startup,
            )
            if amount:
                collective_startup = False
            stages.append(stage)
            first, second = (transfer, cube) if gather else (cube, transfer)
            edges.extend((SyncEdge(issue, first), SyncEdge(first, second), SyncEdge(second, done)))
            if index:
                edges.append(SyncEdge(f"peer_transfer_{index - 1}", transfer, "control"))
            link_us += service_us
        stages.append(LeafStageSpec(done, ResourceWorkTerms(hbm_write_bytes=write, mte3_bytes=write)))
        edges.append(SyncEdge(done, "consumer_ready"))
        start = stop
    stages.append(LeafStageSpec("consumer_ready", keep_empty=True))
    return stages, tuple(edges), link_us


MEGAMOE_BUFFERS = MappingProxyType({
    "ub": 128 * 1024,
    "l1": 256 * 1024,
    "l0a": 32 * 1024,
    "l0b": 32 * 1024,
    "l0c": 64 * 1024,
})
_MEGAMOE_ARCH22_ID = ArchId("npu_arch_2201")
_MEGAMOE_ARCH35_ID = ArchId("npu_arch_3510")
_MEGAMOE_MIN_EP_WORLD_SIZE = 2
_MEGAMOE_SUPPORTED_ARCH_FAMILIES = frozenset({"A3", "A5"})

#: Pure mathematical activation families owned by ``vector/gated_activation.py``
#: (Interface A physics ONLY; CANN shipping/extension ABI gating stays in ``abi_registry.py``).
_MATHEMATICAL_ACTIVATION_FAMILIES: Mapping[str, str] = MappingProxyType({
    "silu": "swiglu",
    "swiglu": "swiglu",
    "swigluoai": "swiglu",
    STEP5_SWIGLU_KIND: "swiglu",
    CLAMPED_SWIGLU_KIND: "swiglu",
    "gelu": "geglu",
    "geglu": "geglu",
    "gelu_tanh": "geglu",
    "gelu_pytorch_tanh": "geglu",
    "situ": "situ",
    "situglu": "situ",
})


def canonical_megamoe_activation(activation: str) -> str | None:
    """Normalize an activation spelling to its canonical mathematical family (``gated_activation.py``)."""
    return _MATHEMATICAL_ACTIVATION_FAMILIES.get(str(activation or "").strip().lower())


def _validate_nonneg_sram_int(value: int, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"{code}:{value!r}")
    return value


def check_megamoe_physical_feasibility(
    *,
    arch_family: str,
    datapath: DatapathCapabilitySpec,
    num_experts: int,
    ep_world_size: int,
    hidden_dim: int,
    activation: str,
    required_sram_bytes: int,
    available_sram_bytes: int,
) -> PhysicalFeasibilityVerdict:
    """Check pure hardware-physics feasibility for MegaMoE.

    Enforces hardware architecture capability, datapath routes, un-clamped
    SRAM/buffer capacity fit, mathematical EP topology, and valid mathematical
    activations. CANN software ABI alignment/version rules stay strictly out
    of this function in ``mindie_sim.backends.abi_registry``.
    """
    raw_req = _validate_nonneg_sram_int(required_sram_bytes, "megamoe_required_sram_invalid")
    avail_sram = _validate_nonneg_sram_int(available_sram_bytes, "megamoe_available_sram_invalid")
    req_sram = raw_req if raw_req > 0 else int(MEGAMOE_BUFFERS["ub"])

    def _reject(
        reason: str,
        detail: str,
        *,
        req: int = req_sram,
        avail: int = avail_sram,
    ) -> PhysicalFeasibilityVerdict:
        return PhysicalFeasibilityVerdict(
            feasible=False,
            reason_code=reason,
            detail=detail,
            required_sram_bytes=req,
            available_sram_bytes=avail,
        )

    arch_norm = str(arch_family or "").strip().upper()
    if arch_norm == "A2":
        return _reject("megamoe_unsupported_on_a2", "arch_family=A2")
    if not arch_norm:
        if datapath.arch_id == _MEGAMOE_ARCH35_ID:
            arch_norm = "A5"
        elif datapath.arch_id == _MEGAMOE_ARCH22_ID:
            arch_norm = "A3"
    if arch_norm not in _MEGAMOE_SUPPORTED_ARCH_FAMILIES:
        return _reject("megamoe_unsupported_arch", f"arch={arch_norm or datapath.arch_id}")

    if datapath.aic_count < 1:
        return _reject("megamoe_requires_aic_owners", f"aic_count={datapath.aic_count}")
    if datapath.aiv_count < 1:
        return _reject("megamoe_requires_aiv_owners", f"aiv_count={datapath.aiv_count}")
    if not datapath.has_path("l0c", "gm"):
        return _reject("megamoe_requires_l0c_to_gm", f"arch={arch_norm}")

    is_arch35 = arch_norm == "A5" or datapath.arch_id == _MEGAMOE_ARCH35_ID
    if is_arch35 and not datapath.has_l0c_to_ub:
        return _reject("megamoe_arch35_requires_l0c_to_ub", f"arch={arch_norm}")

    declared_pools = dict(datapath.buffers)
    for pool_name, pool_required in MEGAMOE_BUFFERS.items():
        if pool_name not in declared_pools:
            continue
        pool_avail = int(datapath.usable_bytes(pool_name))
        if pool_required > pool_avail:
            reason = "ub_capacity_overflow" if pool_name == "ub" else "sram_capacity_overflow"
            return _reject(
                reason,
                f"pool={pool_name}:required={pool_required}>available={pool_avail}",
                req=pool_required,
                avail=pool_avail,
            )

    if req_sram > avail_sram:
        return _reject(
            "sram_capacity_overflow",
            f"required_sram_bytes={req_sram}>available_sram_bytes={avail_sram}",
        )

    if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0:
        return _reject("megamoe_hidden_dim_invalid", f"hidden_dim={hidden_dim}")
    if (
        isinstance(ep_world_size, bool)
        or not isinstance(ep_world_size, int)
        or ep_world_size < _MEGAMOE_MIN_EP_WORLD_SIZE
    ):
        return _reject("megamoe_ep_world_size_too_small", f"ep_world_size={ep_world_size}")
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts <= 0:
        return _reject("megamoe_num_experts_invalid", f"num_experts={num_experts}")
    if num_experts < ep_world_size:
        return _reject("megamoe_num_experts_lt_ep", f"num_experts={num_experts}<ep={ep_world_size}")
    if num_experts % ep_world_size != 0:
        return _reject(
            "megamoe_num_experts_not_divisible_by_ep",
            f"num_experts={num_experts}:ep={ep_world_size}",
        )

    canonical_act = canonical_megamoe_activation(activation)
    if canonical_act is None:
        return _reject("megamoe_activation_unknown", f"activation={str(activation or '').strip().lower()}")

    return PhysicalFeasibilityVerdict(
        feasible=True,
        reason_code=f"megamoe_{arch_norm.lower()}_physically_feasible",
        detail=(
            f"arch={arch_norm}:E={num_experts}:ep={ep_world_size}:H={hidden_dim}"
            f":act={canonical_act}:sram={req_sram}/{avail_sram}"
        ),
        required_sram_bytes=req_sram,
        available_sram_bytes=avail_sram,
    )


def prove_megamoe_kernel(
    datapath: DatapathCapabilitySpec, *, ep: int, tp: int, sp: bool,
    expert_rows: tuple[int, ...], routed_assignments: int,
    peer_progress_verified: bool = False, whole_region_verified: bool = False,
) -> MegaKernelFeasibilityProof:
    """Check inner pool limits and the whole-region routing obligations."""
    pools = tuple((pool, peak, next((size for key, size in reversed(datapath.buffers) if key == pool), 0))
                  for pool, peak in MEGAMOE_BUFFERS.items())
    budgets = {pool: (peak, budget) for pool, peak, budget in pools}
    fits = all(0 < required <= available for _, required, available in pools)
    varlen = (
        bool(expert_rows) and all(type(rows) is int and rows >= 0 for rows in expert_rows)
        and sum(expert_rows) == routed_assignments
    )
    partitioned = ep > 0 and tp > 0 and len(expert_rows) % ep == 0
    direct = datapath.has_path("l0c", "ub") and datapath.has_path("ub", "l1")
    boundaries = tuple(
        boundary for needed, boundary in ((ep > 1, "ep_dispatch"), (ep > 1, "ep_combine"),
                                          (tp > 1, "tp_reduce"), (sp, "sp_reshard"))
        if needed
    )
    parallel_safe = partitioned and (not boundaries or (direct and peer_progress_verified))
    reasons = tuple(reason for failed, reason in (
        (not fits, "megamoe_sram_budget"),
        (not varlen, "megamoe_expert_row_ledger_missing_or_invalid"),
        (not partitioned, "megamoe_invalid_expert_placement"),
        (bool(boundaries) and not direct, "megamoe_direct_cv_route_missing"),
        (bool(boundaries) and not peer_progress_verified, "megamoe_peer_progress_unverified"),
        (not whole_region_verified, "megamoe_whole_region_schedule_unverified"),
    ) if failed)
    return MegaKernelFeasibilityProof(
        fits, *budgets["l1"], *budgets["ub"], False, parallel_safe,
        f"EP{ep}/TP{tp}/SP{int(sp)}", boundaries if parallel_safe else (), varlen,
        ("ragged_expert_rows",) if varlen else (), 0, reasons, pools,
    )


_EXPERT_PROJECTION_COUNT = 2


def prove_local_megamoe_schedule(
    datapath: DatapathCapabilitySpec,
    specs: Sequence[LeafKernelSpec],
    *, ep: int, tp: int, boundaries: tuple[str, ...],
) -> MegaKernelFeasibilityProof:
    """Check route/compute/combine coverage and bound every local ragged expert length."""
    experts = tuple((spec, spec.grouped.value) for spec in specs
                    if isinstance(spec, MatrixKernelSpec) and spec.grouped.present)
    routing = tuple(spec for spec in specs if isinstance(spec, MoeRoutingKernelSpec))
    selection = next((item for item in routing
                      if item.variant in {"moe_gating_topk", SpecializedVectorAbi.ROUTER_SOFTMAX.value}), None)
    selected = selection.tokens * selection.top_k if selection is not None else 0
    route = next((group.routing.value for _, group in experts if group.routing.present), None)
    rows = route.per_expert_token_counts if route is not None else ()
    ragged = selected > 0 and all(
        expert.m == selected and group.allocated_rows >= selected
        and (route is None or group.routing.present and group.routing.value == route and group.group_rows == rows)
        for expert, group in experts
    )
    # For a local rank, each expert's count is in [0, selected]. The
    # aggregate GEMM retains its original routing workload and capacity.
    local = (
        ep == 1 and not boundaries and ragged and len(experts) >= _EXPERT_PROJECTION_COUNT
        and any(item.variant == "moe_unpermute_finalize" for item in routing)
    )
    proof = prove_megamoe_kernel(
        datapath, ep=ep, tp=1 if local else tp, sp=False, expert_rows=rows,
        routed_assignments=route.local_received_tokens if route is not None else 0, whole_region_verified=local,
    )
    if local and route is None:
        return replace(
            proof, varlen_seqlen_safe=True, supported_layouts=("ragged_expert_rows",),
            blocking_reasons=tuple(reason for reason in proof.blocking_reasons
                                   if reason != "megamoe_expert_row_ledger_missing_or_invalid"),
        )
    if boundaries:
        return replace(proof, blocking_reasons=(*proof.blocking_reasons, "megamoe_collective_progress_unverified"),
                       respected_collective_boundaries=boundaries)
    return proof


MC2_LEAF_DESCRIPTOR = LeafKernelDescriptor(
    "mc2",
    frozenset({"moe_dispatch"}),
    _IMPLEMENTATIONS,
    Mc2PhysicsKernel(),
    frozenset(
        {"cann_megamoe_fusion", "dynamic_mc2_dispatch", "enable_prefill_mc2", "tp_mc2_overlap"}
    ),
    upstream_sources=("cann/ops-transformer/mc2", _CALLER_OPS_FUSED_MOE.relative_path),
)
