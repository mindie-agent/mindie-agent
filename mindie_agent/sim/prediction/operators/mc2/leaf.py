# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed MC2 dispatch, expert compute, TP overlap, and native protocol ledger.

[Role] Dispatch MC2 leaf execution onto ``ep_dispatch_combine``, ``megamoe``, and
  ``tp_mc2`` while preserving the live ``contract()`` / ``native_peer_bytes()`` ->
  ``dispatch_plan()`` / ``combine_plan()`` chain and public exports.
[Invariants] Bound row geometry, directional wire exchanges, and work conservation
  to the declared rank domain; zero pre-baked cost-scalar reads.
[Timeouts & Locks] Bounded in-memory calculations with no locks.
[Side-Effect Policy] Return immutable scheduling, protocol, and feasibility records.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Final, Literal, TypeAlias

from mindie_agent.contracts.abi_registry.hccl_mc2 import (
    DISPATCH_FFN_COMBINE,
    DISPATCH_FFN_COMBINE_BF16,
    DISPATCH_FFN_COMBINE_BF16_KERNEL,
    DISPATCH_FFN_COMBINE_W4A8,
)
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef

from .ep_dispatch_combine import (
    ALL_TO_ALL_MAX_CORE_NUM,
    COMBINE_MAX_RECV_AIV,
    EXPERT_STATUS_RECORD_BYTES,
    EXPERTS_PER_COUNT_CORE_TARGET,
    FP8_QUANT_OPS,
    FRAME_FLAG_BYTES,
    FRAME_PAYLOAD_BYTES,
    FRAME_WIRE_BYTES,
    GROUP_SEND_MIN_GROUPS,
    GROUP_SEND_RANK_NUM,
    INT8_QUANT_OPS,
    INT32_BYTES,
    INT64_BYTES,
    MAX_COUNT_CORES,
    MX32_TILE_ELEMS,
    MX_SOURCE,
    PERGROUP_SMOOTH_MAX_CORE_NUM,
    SERIAL_MODE_MAX_BS_PER_RANK,
    SERIAL_MODE_MAX_EP_WORLD_SIZE,
    SOURCE,
    TRIPLE_META_BYTES,
    UB_ALIGN_BYTES,
    RowLayout,
    _routing_traffic,
    build_ep_dispatch_combine_program,
    combine_layout,
    dispatch_layout,
    mx32_work,
    native_mc2_quant_mode,
)
from .megamoe import (
    MEGAMOE_BUFFERS,
    build_dispatch_ffn_bf16_program,
    build_megamoe_program,
    canonical_megamoe_activation,
    check_megamoe_physical_feasibility,
    prove_local_megamoe_schedule,
    prove_megamoe_kernel,
)
from .tp_mc2 import TP_MC2_IMPLS, build_tp_mc2_pipeline, column_shard_elements, tp_auto_tiling

TARGET_BACKEND: Final[str] = "ascend"
SOURCE_REFS: Final[tuple[SourceRef, ...]] = (
    SourceRef(
        "cann/ops-transformer",
        "db1f92d4c8e678068b6ab546a7179606caafcabf",
        "mc2/moe_distribute_dispatch_v3/op_kernel/arch35/moe_distribute_dispatch_v3_apt.cpp",
        "9495bd4fa3ea1ab35541d2cebe6b79e5d49566e06873a1b21e5e6e9418007c36",
    ),
)

_COUNT_SYNC_RECORD_BYTES: Final[int] = UB_ALIGN_BYTES
_COUNT_SYNC_RECORD_ELEMS: Final[int] = _COUNT_SYNC_RECORD_BYTES // INT32_BYTES
_EXPERT_PER_HISTO_GROUP: Final[int] = 254
_COUNT_STATUS_INIT_OPS_PER_EXPERT: Final[int] = 9
_COUNT_PIPE_V_OPS_PER_EXPERT: Final[int] = 4
_COUNT_VECTOR_OPS_PER_ID: Final[int] = _COUNT_PIPE_V_OPS_PER_EXPERT + 1
_ROUTING_ID_INIT_ALIGNMENT_BYTES: Final[int] = 256
_ROUTER_WEIGHT_BYTES: Final[int] = 4
EXPAND_IDX_VALUES_PER_ROW: Final[int] = TRIPLE_META_BYTES // INT32_BYTES
COMBINE_FLAG_ELEMS_PER_BLOCK: Final[int] = FRAME_FLAG_BYTES // INT32_BYTES
COMBINE_FLAG_MASK_LANES: Final[int] = 64
MIN_PROTOCOL_AIV_OWNERS: Final[int] = 2
_CALLER_MOE_COMM_METHOD: Final[SourceRef] = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/ops/fused_moe/moe_comm_method.py",
    "59ae754976a0c54b353ca8fcfd7a366490bb637fdcebe04e8d24c8f8f94588f3",
)

_DISPATCH_FFN_BF16_SYMBOLS: Final[frozenset[str]] = frozenset({DISPATCH_FFN_COMBINE_BF16, DISPATCH_FFN_COMBINE_BF16_KERNEL})
_DISPATCH_FFN_QUANT_SYMBOLS: Final[frozenset[str]] = frozenset({
    "dispatch_ffn_combine", "_C_ascend.dispatch_ffn_combine", DISPATCH_FFN_COMBINE, DISPATCH_FFN_COMBINE_W4A8,
})
_GATHER: Final[frozenset[str]] = frozenset({"moe_allgather_dp_pcp", "moe_allgather_ep_sp"})
_SCATTER: Final[frozenset[str]] = frozenset({"moe_reduce_scatter_dp_pcp", "moe_reduce_scatter_ep_sp"})
_FUSED: Final[frozenset[str]] = frozenset({"cann_megamoe_fusion", "dispatch_ffn_combine"}) | _DISPATCH_FFN_BF16_SYMBOLS
_IMPLEMENTATIONS: Final[frozenset[str]] = (
    _GATHER | _SCATTER | TP_MC2_IMPLS | _FUSED
    | frozenset({"mc2_dispatch_arch22", "mc2_combine_arch22", "mc2_dispatch_arch35", "mc2_combine_arch35"})
)

_PhaseDetail = bool | int | float | str | None | tuple["_PhaseDetail", ...] | Mapping[str, "_PhaseDetail"]
_PhaseWork = tuple[tuple[str, float], ...]
_PhaseSteps = tuple[tuple[str, _PhaseWork], ...]
_PhaseValue: TypeAlias = "bool | int | float | str | None | tuple[_PhaseValue, ...] | _PhaseObject"


@dataclass(frozen=True, slots=True)
class _PhaseWorkEntry:
    resource: str
    amount: float


@dataclass(frozen=True, slots=True)
class _PhaseStep:
    name: str
    work: tuple[_PhaseWorkEntry, ...]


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
    return tuple(map(_phase_value, value)) if isinstance(value, tuple) else value


def _phase_detail(value: _PhaseValue) -> _PhaseDetail:
    if isinstance(value, _PhaseObject):
        return {fld.name: _phase_detail(fld.value) for fld in value.fields}
    return tuple(map(_phase_detail, value)) if isinstance(value, tuple) else value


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
            name, after, owner_domain, ownership, tuple(_PhaseWorkEntry(*e) for e in work),
            tuple(_PhaseField(k, _phase_value(v)) for k, v in details), owner_basis,
            tuple(_PhaseStep(k, tuple(_PhaseWorkEntry(*e) for e in vals)) for k, vals in steps),
        )

    @property
    def work(self) -> _PhaseWork:
        return tuple((e.resource, e.amount) for e in self.work_entries)

    @property
    def details(self) -> tuple[tuple[str, _PhaseDetail], ...]:
        return tuple((e.name, _phase_detail(e.value)) for e in self.detail_entries)

    @property
    def steps(self) -> _PhaseSteps:
        return tuple((s.name, tuple((e.resource, e.amount) for e in s.work)) for s in self.step_entries)

    def to_dict(self) -> dict[str, _PhaseDetail]:
        return {
            "name": self.name, "after": self.after, "owner_domain": self.owner_domain,
            "ownership": self.ownership, "work": self.work, "details": self.details,
            "owner_basis": self.owner_basis, "steps": self.steps,
        }


def _align(value: int | float, multiple: int) -> int:
    return math.ceil(value / multiple) * multiple


def _staged(
    name: str, after: tuple[str, ...], owners: tuple[int, ...], ownership: str, steps: _PhaseSteps, *,
    owner_basis: str = "domain", details: tuple[tuple[str, _PhaseDetail], ...] = (),
) -> ProtocolPhase:
    work: dict[str, float] = {}
    for _, values in steps:
        for role, amount in values:
            work[role] = (work[role] + amount) if role in work else amount
    return ProtocolPhase(name, after, owners, ownership, tuple(work.items()), details, owner_basis, tuple(steps))


def _read(amount: float) -> _PhaseWork:
    return (("hbm", amount), ("mte2_aiv", amount))


def _write(amount: float) -> _PhaseWork:
    return (("hbm", amount), ("mte3", amount))


@dataclass(frozen=True, slots=True)
class ProtocolPlan:
    kind: str
    layout: RowLayout
    phases: tuple[ProtocolPhase, ...]
    replaceable_generic_work: tuple[str, ...]
    retained_generic_work: tuple[str, ...]
    unmodeled_features: tuple[str, ...]
    count_basis: str

    def to_dict(self) -> dict[str, _PhaseDetail]:
        layout_dict: dict[str, _PhaseDetail] = asdict(self.layout)
        return {
            "kind": self.kind, "layout": layout_dict, "phases": tuple(p.to_dict() for p in self.phases),
            "replaceable_generic_work": self.replaceable_generic_work, "retained_generic_work": self.retained_generic_work,
            "unmodeled_features": self.unmodeled_features, "count_basis": self.count_basis,
            "source": dict(SOURCE), "boundary": "physical_phase_ledger; not_a_second_execution_engine",
        }


def _geometry(
    source_assignments: float, received_assignments: float, experts: int, ep: int, aiv_count: int, *,
    quant_mode: str = "none", has_smooth_scale: bool = False, enable_group_send: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    if (
        ep < 1 or experts < 1 or experts % ep or aiv_count < 2
        or not math.isfinite(source_assignments) or source_assignments < 0
        or not math.isfinite(received_assignments) or received_assignments < 0
    ):
        raise ModelingError("mc2_fullmesh_geometry_outside_supported_domain")
    cumsum_cores = min(max(experts // EXPERTS_PER_COUNT_CORE_TARGET, 1), aiv_count // 2, MAX_COUNT_CORES, experts)
    max_send = (
        PERGROUP_SMOOTH_MAX_CORE_NUM if (bool(has_smooth_scale) and quant_mode == "per_group")
        else (aiv_count if (bool(has_smooth_scale) and quant_mode == "per_token") else ALL_TO_ALL_MAX_CORE_NUM)
    )
    group_send = bool(enable_group_send) and ep > GROUP_SEND_MIN_GROUPS * GROUP_SEND_RANK_NUM and ep % GROUP_SEND_RANK_NUM == 0
    payload = aiv_count - cumsum_cores if (group_send or aiv_count - cumsum_cores < max_send) else max_send
    return tuple(range(payload)), tuple(range(payload, aiv_count)), tuple(range(payload, payload + cumsum_cores))


def assignment_prefix_work(
    source_tokens: float, top_k: int, source_assignments: float, owners: Sequence[int],
) -> tuple[tuple[int, int], ...] | None:
    ids = source_tokens * top_k
    if float(source_tokens) % 1 or float(ids) % 1 or source_assignments != ids:
        return None
    ids_i, stride = int(ids), len(owners)
    result = []
    for owner in owners:
        first = top_k + (owner - top_k) % stride
        count = max(0, (ids_i - 1 - first) // stride + 1)
        index_sum = count * (2 * first + (count - 1) * stride) // 2
        result.append((owner, _COUNT_VECTOR_OPS_PER_ID * index_sum - count))
    return tuple(result)


def _dispatch_quant_details(
    layout: RowLayout, source_tokens: float, top_k: int, rows: float, ids: float,
    send: tuple[int, ...], unknown: list[str],
) -> tuple[int, _PhaseSteps, tuple[tuple[str, _PhaseDetail], ...]]:
    quant_ops = 0
    if layout.quant_mode == "per_token":
        quant_ops = (INT8_QUANT_OPS if layout.payload_dtype == "int8" else FP8_QUANT_OPS) * layout.width - 1
        unknown.append("per-token scalar reciprocal and scale store instruction service")
    elif layout.quant_mode == "mx" and layout.input_dtype == "bf16" and layout.payload_dtype in {"fp8_e4m3", "fp4_e2m1", "fp4"} and layout.width % MX32_TILE_ELEMS == 0:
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
    quant_steps: _PhaseSteps = (("quantize", (("vector", rows * quant_ops),)),)
    quant_details: tuple[tuple[str, _PhaseDetail], ...] = (
        ("quant_mode", layout.quant_mode),
        ("assignment_prefix_scan", {
            "source": "SendToMoeExpert:652-663 -> CalTokenSendExpertCnt:778-804",
            "scope": "full_integer_valid_ID_grid" if prefix_work is not None else "unresolved_retained_indices",
            "owner_vector_work": prefix_work, "vector_work": prefix_total,
            "owner_mapping": "expanded_assignment_index_mod_payload_AIV",
            "count_core_expert_scan": "separate_existing_E_times_full_ID_scan",
            "scalar_result_reads_unpriced": max(0, ids - top_k) if prefix_work is not None else None,
            "scalar_source_id_reads_unpriced": rows, "scalar_triple_stores_unpriced": EXPAND_IDX_VALUES_PER_ROW * rows,
            "cal_token_send_expert_cnt": {
                "source": "CalTokenSendExpertCnt:778-804", "tensor_dtype": "int32", "short_vector": int(top_k),
                "ops_per_expert": ("Duplicate", "Sub", "Abs", "Mins", "software ReduceSum"),
                "pipe_v_per_expert": _COUNT_PIPE_V_OPS_PER_EXPERT, "v_s_dependency": True,
                "int32_ub_read_bytes": rows * INT32_BYTES, "int32_ub_write_bytes": prefix_total * INT32_BYTES,
            },
        }),
    )
    if layout.quant_mode == "mx" and quant_ops:
        per_row = mx32_work(layout.width, payload_dtype=layout.payload_dtype)
        quant_steps = tuple((name, (("vector", rows * amount),)) for name, amount in per_row.items())
        quant_details += (("quantization_source", dict(MX_SOURCE)), ("quantization_repetitions", rows), ("quantization_per_row", per_row))
    return prefix_total, quant_steps, quant_details


def _is_serial_mode(
    source_tokens: float, ep: int, *, global_bs: int | float = 0,
    is_scaling_down: bool = False, shared_expert_ranks: int = 0,
) -> bool:
    del shared_expert_ranks
    axis_max_bs = float(global_bs) / float(ep) if global_bs and int(ep) > 0 else float(source_tokens)
    return not is_scaling_down and int(ep) < SERIAL_MODE_MAX_EP_WORLD_SIZE and axis_max_bs <= SERIAL_MODE_MAX_BS_PER_RANK


def directed_cell_payload(
    source: int, destination: int, *, peer_count: int, packet_bytes: int = 0,
    route_matrix: Sequence[Sequence[int]] | None = None, route_reverse: bool = False,
    route_matrix_bytes: Sequence[Sequence[float]] | None = None, uniform_payload_bytes: float = 0.0,
) -> tuple[float, int]:
    source, destination = int(source), int(destination)
    if source == destination:
        return 0.0, 0
    if route_matrix:
        frames = int(route_matrix[destination][source] if route_reverse else route_matrix[source][destination])
        return float(frames) * float(packet_bytes), frames
    if route_matrix_bytes:
        return float(route_matrix_bytes[source][destination]), 0
    ep = max(1, int(peer_count))
    return (float(uniform_payload_bytes) / ep if ep > 1 else 0.0), 0


def directed_transport_cells(
    *, group: tuple[int, ...], sources: tuple[int, ...], experts: int = 0, packet_bytes: int = 0,
    route_matrix: Sequence[Sequence[int]] | None = None, route_reverse: bool = False,
    route_matrix_bytes: Sequence[Sequence[float]] | None = None, uniform_payload_bytes: float = 0.0,
    count: bool = False,
) -> tuple[tuple[int, int, int, int, float, int], ...]:
    group_size = len(group)
    if group_size <= 1:
        return ()
    cells: list[tuple[int, int, int, int, float, int]] = []
    for source in sources:
        if not 0 <= source < group_size:
            continue
        if count:
            if (payload := float(max(0, int(experts) // group_size) * EXPERT_STATUS_RECORD_BYTES)) > 0.0:
                cells.extend((source, dst, group[source], group[dst], payload, 0) for dst in range(group_size) if dst != source)
            continue
        for dst in range(group_size):
            if dst != source:
                payload, frames = directed_cell_payload(
                    source, dst, peer_count=group_size, packet_bytes=packet_bytes,
                    route_matrix=route_matrix, route_reverse=route_reverse,
                    route_matrix_bytes=route_matrix_bytes, uniform_payload_bytes=uniform_payload_bytes,
                )
                if payload > 0.0:
                    cells.append((source, dst, group[source], group[dst], payload, frames))
    return tuple(cells)


def _validate_global_bs(global_bs: int, *, source_tokens: float | None, ep: int) -> int:
    if type(global_bs) is not int or global_bs < 0:
        raise ModelingError("arch35_fullmesh_global_bs_requires_nonnegative_integer")
    if global_bs > 0:
        min_global = (math.ceil(source_tokens) * int(ep)) if source_tokens is not None else 0
        if global_bs % int(ep) != 0 or global_bs < min_global:
            raise ModelingError("arch35_fullmesh_global_bs_invalid_for_batch_and_ep")
    return global_bs


def _dispatch_receive_phases(
    layout: RowLayout, recv: float, experts: int, ep: int,
    cumsum: tuple[int, ...], all_cores: tuple[int, ...], *, serial: bool,
) -> tuple[ProtocolPhase, ...]:
    c, a = len(cumsum), len(all_cores)
    prefix_owners = tuple(range(min(a, experts)))
    return (
        _staged("receive_counts", ("count_status_exchange",), cumsum, "contiguous_source_expert_status_intervals", (
            ("read_status", _read(experts * EXPERT_STATUS_RECORD_BYTES)), ("check_status", (("vector", experts - c),)),
            ("zero_status", (("vector", experts),)), ("clear_status", _write(experts * EXPERT_STATUS_RECORD_BYTES)),
            ("sum_counts", (("vector", 2 * experts - c + (0 if serial else 2 * c * c)),)),
            ("publish_sums", _write((c if serial else c * c) * _COUNT_SYNC_RECORD_BYTES)),
        ), details=(("polls_counted", 1), ("additional_spin_polls", "unmodeled"))),
        _staged("prefix_counts", ("receive_counts",), cumsum, "count_core_prefix_exchange_and_replicated_offsets", (
            ("read_sums", _read((c if serial else c * c) * _COUNT_SYNC_RECORD_BYTES)),
            ("check_and_prefix", (("vector", c * (c - 1) if serial else c * (2 * c - 1) + (c - 1) ** 2),)),
            ("zero_sums", (("vector", c * _COUNT_SYNC_RECORD_ELEMS if serial else c * _align(c, _COUNT_SYNC_RECORD_ELEMS) * _COUNT_SYNC_RECORD_ELEMS),)),
            ("clear_sums", _write((c if serial else c * c) * _COUNT_SYNC_RECORD_BYTES)),
            ("publish_offsets", _write((a + 1) * experts * INT32_BYTES)),
            ("initialize_ready", (("vector", 0 if serial else c * _align(a, _COUNT_SYNC_RECORD_ELEMS) * _COUNT_SYNC_RECORD_ELEMS),)),
            ("publish_ready", _write((0 if serial else c * a) * _COUNT_SYNC_RECORD_BYTES)),
        ), details=(("prefix_output_copies", a + 1), ("scalar_prefix_additions", experts))),
        _staged("prefix_ready", ("prefix_counts",), all_cores, "every_AIV_checks_and_clears_its_count_core_ready_flags", (
            ("read_ready", _read((0 if serial else a * c) * _COUNT_SYNC_RECORD_BYTES)),
            ("check_ready", (("vector", 0 if serial else a * (c * _COUNT_SYNC_RECORD_ELEMS - 1)),)),
            ("zero_ready", (("vector", 0 if serial else a * c * _COUNT_SYNC_RECORD_ELEMS),)),
            ("clear_ready", _write((0 if serial else a * c) * _COUNT_SYNC_RECORD_BYTES)),
        ), details=(("polls_counted", 1),)),
        _staged("receive_metadata", ("prefix_ready",), prefix_owners, "each_nonempty_source_expert_interval_reads_all_prefix_offsets", (
            ("read_prefix", _read(len(prefix_owners) * experts * INT32_BYTES)),
        )),
        _staged("expert_counts", ("receive_metadata",), (0,), "AIV_zero_publishes_local_INT64_expert_counts", (
            ("write_counts", _write(experts // ep * INT64_BYTES)),
        )),
        ProtocolPhase("receive_flags", ("payload_exchange", "receive_metadata"), all_cores, "same_receive_owner", (
            ("hbm", recv * layout.flag_bytes), ("mte2_aiv", recv * layout.flag_bytes),
        ), (("polls_counted", "unknown_causal"), ("poll_iteration_source", "WaitDispatch:1087-1112"),
            ("poll_termination", "matching_peer_send_event"), ("per_iteration_work", "MTE2 flag read + Compare/Sum + SFF issue"),
            ("additional_spin_polls", "unknown; no universal count"))),
        _staged("receive_local_copy", ("receive_flags",), all_cores, "source_expert_intervals; active owners require route cells", (
            ("read", _read(recv * (layout.data_region_bytes + layout.expert_scale_bytes))),
            ("write", _write(recv * layout.materialized_bytes)),
        ), owner_basis="assignment_rows", details=(
            ("source_buffer_slots", 2), ("triple_output_bytes_per_row", TRIPLE_META_BYTES),
            ("execution", "whole_phase_read_then_write; token_window_overlap_unresolved"),
        )),
        ProtocolPhase("clear_data_flags", ("receive_local_copy", "expert_counts"), all_cores, "same_receive_owner", (
            ("hbm", recv * layout.flag_bytes), ("mte3", recv * layout.flag_bytes),
        ), (("flag_bytes_per_block", FRAME_FLAG_BYTES),)),
    )


def dispatch_plan(
    layout: RowLayout, *, source_tokens: float, top_k: int, source_assignments: float,
    received_assignments: float, experts: int, ep: int, aiv_count: int, global_bs: int = 0,
    is_scaling_down: bool = False, shared_expert_ranks: int = 0,
    enable_group_send: bool = False, has_smooth_scale: bool = False,
) -> ProtocolPlan:
    """Source rows include local destinations; peer routing removes diagonals."""
    send, count, cumsum = _geometry(
        source_assignments, received_assignments, experts, ep, aiv_count,
        quant_mode=layout.quant_mode, has_smooth_scale=has_smooth_scale, enable_group_send=enable_group_send,
    )
    all_cores = tuple(range(aiv_count))
    if source_tokens < 0 or top_k < 1 or source_assignments > source_tokens * top_k:
        raise ModelingError("mc2_assignment_count_exceeds_source_ids")
    serial = _is_serial_mode(
        source_tokens, ep, global_bs=_validate_global_bs(global_bs, source_tokens=source_tokens, ep=ep),
        is_scaling_down=is_scaling_down, shared_expert_ranks=shared_expert_ranks,
    )
    if serial:
        send, count = all_cores, tuple(range(min(aiv_count, experts)))
        cumsum = count
    send_after = ("count_status_exchange",) if serial else ("routing_metadata",)
    rows, recv, ids = source_assignments, received_assignments, source_tokens * top_k
    unknown = [
        "scalar GetValue/SetValue, scalar prefix arithmetic and extra flag polling iteration service",
        "payload flag-predicate/reduction and active-mask instruction service",
        "control/metadata cache transaction amplification",
        "native UB-derived token window and actual nonuniform destination ownership",
    ]
    mask_count = max(1, int(source_assignments)) if source_assignments > 0 else 0
    status_cnt_align = _align(math.ceil(experts / (aiv_count if serial else len(count))), _COUNT_SYNC_RECORD_ELEMS)
    count_vector = min(len(count), experts) * _COUNT_STATUS_INIT_OPS_PER_EXPERT * status_cnt_align
    prefix_total, quant_steps, quant_details = _dispatch_quant_details(layout, source_tokens, top_k, rows, ids, send, unknown)
    id_init_work = aiv_count * _align(ids * INT32_BYTES, _ROUTING_ID_INIT_ALIGNMENT_BYTES) / INT32_BYTES if ids else 0
    send_phases = (
        _staged("routing_metadata", (), all_cores, "each_AIV_reads_the_complete_ID_array", (
            ("initialize", (("vector", id_init_work),)), ("read", _read(aiv_count * ids * INT32_BYTES)),
        ), details=(("replicated_id_arrays", aiv_count),)),
        ProtocolPhase("count_compute", ("routing_metadata",), count, "contiguous_expert_intervals", (("vector", count_vector),), (
            ("includes_zero_count_experts", True), ("scalar_count_stores", experts), ("serial_mode", serial),
            ("cal_expert_cnt", {
                "source": "CalExpertCntByHistogram:1810-1883", "tensor_dtype": "int32 indices; uint8 histogram bins -> uint16 frequencies",
                "mask_count": mask_count, "mask_basis": ("source_assignments; activeMaskBsCnt unknown" if mask_count else "unresolved"),
                "short_vector": mask_count, "ops_per_group": ("Subs", "Mins", "Maxs", "Cast", "GetExpertFreq"),
                "experts_per_histo_group": _EXPERT_PER_HISTO_GROUP, "owner_domain": "contiguous_expert_intervals",
                "v_s_dependency": True, "int32_ub_read_bytes_per_group": INT32_BYTES * mask_count,
            })), "domain"),
        ProtocolPhase("count_status_exchange", ("count_compute",), count, "contiguous_expert_intervals_to_destination_ranks", (
            ("mte3", experts * EXPERT_STATUS_RECORD_BYTES), ("hbm", experts * EXPERT_STATUS_RECORD_BYTES),
        ), (("bytes_per_expert_record", EXPERT_STATUS_RECORD_BYTES), ("records_per_source", experts),
            ("bytes_per_source_including_local", experts * EXPERT_STATUS_RECORD_BYTES),
            ("remote_bytes_per_source", experts * EXPERT_STATUS_RECORD_BYTES * (ep - 1) / ep)), "domain"),
        _staged("send_read_quantize", send_after, send, "assignment_index_mod_payload_AIV", (
            ("assignment_prefix_scan", (("vector", prefix_total),)),
            ("read", _read(rows * (layout.input_bytes + layout.input_scale_bytes))), *quant_steps,
        ), owner_basis="assignment_rows", details=quant_details),
        ProtocolPhase("frame_payload", ("send_read_quantize",), send, "same_assignment_owner", (
            ("vector", rows * layout.data_region_bytes / INT32_BYTES),
        ), (("per_row_packet_bytes", layout.packet_bytes), ("reserved_flags_initialization", "UB buffers once per active owner; separately unresolved"))),
        ProtocolPhase("payload_exchange", ("frame_payload",), send, "declared_peer_assignment_cells", (
            ("mte3", rows * layout.packet_bytes), ("hbm", recv * layout.packet_bytes),
        ), (("packet_bytes_per_assignment", layout.packet_bytes), ("source_assignments_including_local", rows),
            ("received_assignments_including_local", recv), ("remote_count_basis", "caller peer matrix; no implicit uniform split"))),
    )
    return ProtocolPlan(
        "dispatch", layout, (*send_phases, *_dispatch_receive_phases(layout, recv, experts, ep, cumsum, all_cores, serial=serial)),
        ("route_pack payload read/write", "separate expert-input quantization when physically fused"),
        ("router IDs and weights", "non-transport upstream projections"), tuple(unknown),
        "expected_assignments" if any(float(n) % 1 for n in (rows, recv)) else "declared_integer_counts",
    )


def _combine_weighted_tail(
    layout: RowLayout, clear: ProtocolPhase, recv_cores: tuple[int, ...],
    source_tokens: float, top_k: int, recv: float,
) -> tuple[ProtocolPhase, ...]:
    compared = _align(top_k * layout.blocks * COMBINE_FLAG_ELEMS_PER_BLOCK, COMBINE_FLAG_MASK_LANES)
    mask_words = compared // COMBINE_FLAG_MASK_LANES
    successful_flags = _staged("receive_flags", ("payload_exchange",), recv_cores, "contiguous_output_tokens; one_successful_batch_flag_check", (
        ("initialize_flags", (("vector", source_tokens * compared),)),
        ("read_flags", _read(recv * layout.flag_bytes)),
        ("compare_flags", (("vector", source_tokens * compared),)),
    ), owner_basis="output_tokens", details=(
        ("polls_counted", "unknown_causal"), ("poll_iteration_source", "combine:958-985/1570"),
        ("poll_termination", "matching_peer_send_event"), ("per_iteration_work", "MTE2 flag read + Compare/Sum + SFF issue"),
        ("additional_spin_polls", "unknown; no universal count"),
        ("scalar_instruction_counts", {"ub_uint64_mask_reads": source_tokens * mask_words, "scalar_sff_calls": source_tokens * mask_words, "successful_mask_branch_tests": source_tokens * mask_words}),
        ("scalar_timing", "unpriced; no_scalar_instruction_service_declaration"), ("source_domain", "no_2D_expert_mask_or_special_experts"),
    ))
    ready_slots = ProtocolPhase("receive_slots", ("receive_flags",), recv_cores, "payload_read_owned_by_weighted_reduce", owner_basis="output_tokens")
    steps: list[tuple[str, _PhaseWork]] = [("weights", _read(recv * _ROUTER_WEIGHT_BYTES)), ("initialize_accumulator", (("vector", source_tokens * layout.width),))]
    for slot in range(top_k):
        steps.extend((
            (f"slot{slot}_read", _read(source_tokens * layout.data_region_bytes)),
            (f"slot{slot}_cast", (("vector", source_tokens * layout.width),)),
            (f"slot{slot}_multiply", (("vector", source_tokens * layout.width),)),
            (f"slot{slot}_accumulate", (("vector", source_tokens * layout.width),)),
        ))
    return (
        successful_flags, ready_slots,
        _staged("weighted_reduce", ("receive_slots",), recv_cores, "contiguous_output_tokens_with_serial_topk_reduction", tuple(steps), owner_basis="output_tokens", details=(
            ("token_repeat_schedule", "serial_per_token; fractional_expected_tail_retained"),
            ("slot_schedule", "conservative_serial; native_bufferNum_unidentified"),
            ("scalar_instruction_counts", {"ub_fp32_router_weight_reads": recv, "topk_loop_iterations": recv}),
            ("scalar_timing", "unpriced; no_scalar_instruction_service_declaration"),
        )),
        ProtocolPhase(clear.name, ("weighted_reduce",), clear.owner_domain, clear.ownership, clear.work, clear.details, clear.owner_basis),
        _staged("publish_output", ("clear_data_flags",), recv_cores, "contiguous_output_tokens_after_FP32_accumulation_and_flag_release", (
            ("cast", (("vector", source_tokens * layout.width),)), ("write_output", _write(source_tokens * layout.materialized_bytes)),
        ), owner_basis="output_tokens"),
    )


def combine_plan(
    layout: RowLayout, *, source_assignments: float, received_assignments: float,
    experts: int, ep: int, aiv_count: int, source_tokens: float | None = None,
    top_k: int | None = None, global_bs: int = 0, enable_group_send: bool = False,
) -> ProtocolPlan:
    """Return framing/slots and optional token-owned weighted output publication."""
    del enable_group_send
    _geometry(source_assignments, received_assignments, experts, ep, aiv_count)
    v_gbs = _validate_global_bs(global_bs, source_tokens=source_tokens, ep=ep)
    max_bs = v_gbs // int(ep) if v_gbs > 0 else (math.ceil(source_tokens) if source_tokens is not None else 0)
    recv_aiv = max(1, min(max_bs, min(COMBINE_MAX_RECV_AIV, aiv_count // 2)))
    send_cores, recv_cores = tuple(range(aiv_count - recv_aiv)), tuple(range(aiv_count - recv_aiv, aiv_count))
    rows, recv = source_assignments, received_assignments
    phases: tuple[ProtocolPhase, ...] = (
        _staged("return_read_frame", (), send_cores, "contiguous_actual_return_rows", (
            ("read", _read(rows * (layout.input_bytes + TRIPLE_META_BYTES))),
            ("frame", (("vector", rows * (layout.packet_bytes + layout.data_region_bytes) / INT32_BYTES),)),
        ), owner_basis="assignment_rows", details=(("expand_idx_bytes_per_row", TRIPLE_META_BYTES),)),
        ProtocolPhase("payload_exchange", ("return_read_frame",), send_cores, "transpose_of_dispatch_assignment_cells", (
            ("mte3", rows * layout.packet_bytes), ("hbm", recv * layout.packet_bytes),
        ), (("packet_bytes_per_assignment", layout.packet_bytes), ("source_assignments_including_local", rows), ("received_assignments_including_local", recv))),
        ProtocolPhase("receive_flags", ("payload_exchange",), recv_cores, "contiguous_output_tokens", (
            ("hbm", recv * layout.flag_bytes), ("mte2_aiv", recv * layout.flag_bytes),
        ), (("polls_counted", "unknown_causal"), ("poll_iteration_source", "combine:958-985/1570"), ("poll_termination", "matching_peer_send_event"),
            ("per_iteration_work", "MTE2 flag read + Compare/Sum + SFF issue"), ("additional_spin_polls", "unknown; no universal count")), "output_tokens"),
        ProtocolPhase("receive_slots", ("receive_flags",), recv_cores, "contiguous_output_tokens; wait only required topk slots", (
            ("hbm", recv * layout.data_region_bytes), ("mte2_aiv", recv * layout.data_region_bytes),
        ), (("downstream", "weighted combine arithmetic and final output store"),), "output_tokens"),
        ProtocolPhase("clear_data_flags", ("receive_slots",), recv_cores, "same_receive_owner", (
            ("hbm", recv * layout.flag_bytes), ("mte3", recv * layout.flag_bytes),
        ), (), "output_tokens"),
    )
    retained: tuple[str, ...] = ("route weights", "weighted sum arithmetic", "final output write")
    replaced = ("route_unpack input payload read",)
    if source_tokens is not None:
        if top_k is None or top_k < 1 or source_tokens < 0 or recv != source_tokens * top_k:
            raise ModelingError("mc2_combine_output_tokens_must_match_return_slots")
        phases = (*phases[:2], *_combine_weighted_tail(layout, phases[-1], recv_cores, source_tokens, top_k, recv))
        retained, replaced = ("router weight producer",), ("route_unpack payload, weights, reduction and output",)
    return ProtocolPlan(
        "combine", layout, phases, replaced, retained,
        ("additional flag polling iterations and scalar instruction timing",
         "unlisted scalar address/control instructions and optional expert metadata",
         "native UB queue count and active owner mapping require actual routed slots"),
        "expected_assignments" if any(float(n) % 1 for n in (rows, recv)) else "declared_integer_counts",
    )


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
    comm_quant_mode: int = 0


def contract(declaration: Mc2ProtocolDeclaration, aiv_count: int) -> ProtocolPlan:
    if declaration.kind == "dispatch":
        layout = dispatch_layout(
            declaration.width, input_dtype=declaration.dtype,
            payload_dtype=declaration.payload_dtype.value_or(declaration.dtype), quant_mode=declaration.dispatch_quant,
        )
        if not declaration.source_tokens.present or not declaration.top_k.present:
            raise ModelingError("mc2_dispatch_requires_source_tokens_and_top_k")
        return dispatch_plan(
            layout, source_assignments=declaration.source_assignments, received_assignments=declaration.received_assignments,
            experts=declaration.experts, ep=declaration.ep, aiv_count=aiv_count,
            source_tokens=declaration.source_tokens.value, top_k=declaration.top_k.value,
            global_bs=declaration.global_bs, enable_group_send=declaration.enable_group_send,
            is_scaling_down=declaration.is_scaling_down, shared_expert_ranks=declaration.shared_expert_ranks,
            has_smooth_scale=declaration.has_smooth_scale,
        )
    return combine_plan(
        combine_layout(declaration.width, dtype=declaration.dtype, comm_quant_mode=declaration.comm_quant_mode),
        source_assignments=declaration.source_assignments, received_assignments=declaration.received_assignments,
        experts=declaration.experts, ep=declaration.ep, aiv_count=aiv_count,
        source_tokens=declaration.source_tokens.value if declaration.source_tokens.present else None,
        top_k=declaration.top_k.value if declaration.top_k.present else None,
        global_bs=declaration.global_bs, enable_group_send=declaration.enable_group_send,
    )


def _transport_cells(
    declaration: Mc2ProtocolDeclaration, layout: RowLayout, group: tuple[int, ...], sources: tuple[int, ...],
) -> tuple[tuple[int, int, int, int, float, int], ...]:
    uniform_b = declaration.uniform_payload_bytes.value_or(declaration.source_assignments * layout.packet_bytes)
    payload = directed_transport_cells(
        group=group, sources=sources, packet_bytes=layout.packet_bytes, route_matrix=declaration.route_matrix,
        route_reverse=declaration.route_reverse, route_matrix_bytes=declaration.route_matrix_bytes, uniform_payload_bytes=uniform_b,
    )
    counts = directed_transport_cells(group=group, sources=sources, experts=declaration.experts, count=True) if declaration.kind == "dispatch" else ()
    return (*payload, *counts)


def native_peer_bytes(declaration: Mc2ProtocolDeclaration) -> tuple[tuple[float, ...], ...]:
    """Project framed dispatch/combine traffic, including count exchanges."""
    group = tuple(range(declaration.ep))
    layout = contract(declaration, MIN_PROTOCOL_AIV_OWNERS).layout
    matrix = [[0.0 for _ in group] for _ in group]
    for _, _, src, dst, amount, _ in _transport_cells(declaration, layout, group, group):
        matrix[src][dst] += amount
    return tuple(tuple(row) for row in matrix)


def _sum_work(stages: Sequence[LeafStageSpec]) -> ResourceWorkTerms:
    work = tuple(stage.work for stage in stages)
    cube: defaultdict[ComputePrecision, float] = defaultdict(float)
    vector: defaultdict[ComputePrecision, float] = defaultdict(float)
    for terms in work:
        for dtype, flops in terms.aic_flops:
            cube[dtype] += flops
        for dtype, ops in terms.aiv_ops_by_dtype:
            vector[dtype] += ops
    return ResourceWorkTerms(
        aic_flops=tuple(cube.items()), aiv_ops=sum(vector.values()), aiv_ops_by_dtype=tuple(vector.items()),
        mte1_bytes=sum(w.mte1_bytes for w in work), mte2_aic_bytes=sum(w.mte2_aic_bytes for w in work),
        mte2_aiv_bytes=sum(w.mte2_aiv_bytes for w in work), mte3_bytes=sum(w.mte3_bytes for w in work),
        fixpipe_bytes=sum(w.fixpipe_bytes for w in work), hbm_read_bytes=sum(w.hbm_read_bytes for w in work),
        hbm_write_bytes=sum(w.hbm_write_bytes for w in work),
        l2_bytes=sum(w.l2_bytes for w in work) + sum(a.hit_bytes for stage in stages for a in stage.hbm_accesses),
        hccl_bytes=sum(
            w.hccl_bytes + max(
                sum(t.amount for t in w.extended if t.fabric.present and t.pipe == "hccl_tx"),
                sum(t.amount for t in w.extended if t.fabric.present and t.pipe == "hccl_rx"),
            )
            for w in work
        ),
        aicpu_ms=sum(w.aicpu_ms for w in work),
        extended=tuple(t for w in work for t in w.extended if not t.fabric.present),
    )


def _lineage(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, total: ResourceWorkTerms, link_us: float, floor_ms: float,
) -> CaptureAndCalibrationLineage:
    abi = op.abi_binding
    arch = hw.microarch.value if hw.microarch.present else None
    cube_us = sum(amount / (hw.native_cube_peak_tflops(dtype) * 1_000_000.0) for dtype, amount in total.aic_flops)
    compute = max(cube_us, total.vector_time_us(dict(hw.vector_peaks_tflops)))
    for pipe, amount in (("mte1", total.mte1_bytes), ("fixpipe", total.fixpipe_bytes)):
        if amount:
            if arch is None:
                raise ValueError(f"mc2_pipe_requires_microarch:{pipe}")
            compute = max(compute, amount * 1_000_000.0 / arch.chip_pipe_rate(pipe))
    read = total.hbm_read_bytes / ((arch.hbm_read_gbps if arch else hw.hbm_peak_gbps) * 1_000.0)
    write = total.hbm_write_bytes / ((arch.hbm_write_gbps if arch else hw.hbm_peak_gbps) * 1_000.0)
    alpha = arch.hbm_rw_alpha if arch else 1.0
    hbm, launch = hbm_service_time(read, write, alpha), floor_ms * 1_000.0
    bound = TheoreticalLowerBound(compute, hbm, link_us, launch, l_star_us=max(compute, hbm, link_us, launch))
    return CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
        "MIX" if total.aic_flops else "AIV",
        op.capture_eligibility.value_or(CaptureEligibility(True, op.capture_mode, "device_kernel")),
        bound, hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )


class Mc2PhysicsKernel:
    """Thin dispatcher routing MC2 kernels onto TP, MegaMoe, and EP submodules."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        impl = abi.implementation_id
        if op.spec.kind != "moe_dispatch" or impl not in _IMPLEMENTATIONS:
            raise ValueError(f"mc2_unsupported_binding:{impl}:{op.spec.kind}")
        spec = op.spec
        if impl in _DISPATCH_FFN_BF16_SYMBOLS or impl == "dispatch_ffn_combine":
            if abi.aclnn_symbol in _DISPATCH_FFN_BF16_SYMBOLS:
                stages, edges, link_us = build_dispatch_ffn_bf16_program(op, hw, spec)
                return self._program(op, hw, spec, impl, stages, edges, link_us)
            if impl != "dispatch_ffn_combine" or abi.aclnn_symbol not in _DISPATCH_FFN_QUANT_SYMBOLS:
                raise ValueError(f"mc2_unsupported_dispatch_ffn_combine_symbol:{abi.aclnn_symbol}")
        if impl in TP_MC2_IMPLS:
            stages, edges, link_us = build_tp_mc2_pipeline(op, hw, spec, impl)
            return self._program(op, hw, spec, impl, stages, edges, link_us)
        if impl in _FUSED:
            stages, edges, link_us = build_megamoe_program(op, hw, spec)
            return self._program(op, hw, spec, impl, stages, edges, link_us)
        combine = spec.stage == "combine" or impl in _SCATTER or impl.startswith("mc2_combine_")
        gather = impl in _GATHER or impl in _SCATTER or spec.variant in {"moe_allgather_dispatch", "moe_reducescatter_combine"}
        stages, edges, link_us = build_ep_dispatch_combine_program(op, hw, spec, combine=combine, gather=gather)
        return self._program(op, hw, spec, impl, stages, edges, link_us)

    @staticmethod
    def _program(
        op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec, impl: str,
        stages: Sequence[LeafStageSpec], edges: tuple[SyncEdge, ...], link_us: float,
    ) -> LeafExecutionProgram:
        total = _sum_work(stages)
        useful: defaultdict[ComputePrecision, float] = defaultdict(float)
        for stage in stages:
            for counter in stage.deliveries:
                if counter.counter_id == "mc2_useful_mac_flops":
                    ((dtype, _),) = stage.work.aic_flops
                    useful[dtype] += counter.amount
        floor_ms = hw.dispatch_envelope.value.min_kernel_floor_ms if hw.dispatch_envelope.present else 0.0
        floor_provenance: Literal["p15_dispatch_envelope", "hardware_invocation"] = "p15_dispatch_envelope"
        if floor_ms <= 0.0 and hw.microarch.present and stages:
            floor_role = "mix" if total.aic_flops else "vector"
            floor_ms = next(
                (ms for role, ms in reversed(hw.microarch.value.invocation_floors_ms) if role == floor_role),
                0.0,
            )
            if floor_ms > 0.0:
                floor_provenance = "hardware_invocation"
        overlap = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "comm_hccl_ep_mc2"))
        return LeafExecutionProgram(
            op.occurrence_key, op.family, impl, "dag", total, _lineage(op, hw, total, link_us, floor_ms),
            overlap, op.output_ports, stages=tuple(stages), sync_edges=edges,
            useful_flops=Metric.present(tuple(useful.items())) if useful else Metric.unobserved(),
            floor=LowerBoundFloor(minimum_ms=floor_ms, provenance=floor_provenance),
            memory_delta=MemoryFootprintDelta(
                workspace_peak_bytes=op.workspace_bytes, l2_miss_bytes=round(total.total_hbm_bytes),
                l2_hit_bytes=round(total.l2_bytes),
                hbm_read_bytes=round(total.hbm_read_bytes), hbm_write_bytes=round(total.hbm_write_bytes),
                persistent_delta_bytes=spec.symmetric_recv_buffer_bytes,
                persistent_pool="megamoe_symbuf" if spec.symmetric_recv_buffer_bytes else "none",
            ),
        )


MC2_LEAF_DESCRIPTOR = LeafKernelDescriptor(
    "mc2", frozenset({"moe_dispatch"}), _IMPLEMENTATIONS, Mc2PhysicsKernel(),
    frozenset({"cann_megamoe_fusion", "dynamic_mc2_dispatch", "enable_prefill_mc2", "tp_mc2_overlap"}),
    upstream_sources=("cann/ops-transformer/mc2", _CALLER_MOE_COMM_METHOD.relative_path),
)

__all__ = [
    "FRAME_PAYLOAD_BYTES", "FRAME_WIRE_BYTES", "MC2_LEAF_DESCRIPTOR", "MEGAMOE_BUFFERS",
    "MIN_PROTOCOL_AIV_OWNERS", "MX_SOURCE", "SOURCE", "Mc2PhysicsKernel", "Mc2ProtocolDeclaration",
    "ProtocolPhase", "ProtocolPlan", "RowLayout", "_routing_traffic",
    "assignment_prefix_work", "canonical_megamoe_activation", "check_megamoe_physical_feasibility",
    "column_shard_elements", "combine_layout", "combine_plan", "contract",
    "directed_cell_payload", "directed_transport_cells", "dispatch_layout", "dispatch_plan",
    "mx32_work", "native_mc2_quant_mode", "native_peer_bytes",
    "prove_local_megamoe_schedule", "prove_megamoe_kernel", "tp_auto_tiling",
]
