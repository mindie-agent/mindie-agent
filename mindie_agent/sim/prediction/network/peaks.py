# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Hardware peak rates and operator work bounds.

[Role] Resolve stage and link supply and derive nominal per-pipe service bounds
  from operator reports.
[Invariants] Rates retain their declared hardware and rank boundaries. Work
  and modeled invocation costs retain their original units and provenance.
[Timeouts & Locks] In-memory lookups and arithmetic with no device locks.
[Side-Effect Policy] Input cases and reports are read-only.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, TypeAlias, TypedDict, TypeGuard, overload

from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.catalog.speculative_state import resolve_speculative_proposals
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId
from mindie_agent.sim.ir.leaf_program import ComputePrecision, ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contract_fields import CollectiveKind
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_LOWERING_CONTRACT,
    EMPTY_OP_MOE_CONTRACT,
    OpExecutionContract,
    OpLoweringContract,
    OpMoeContract,
)
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.prediction.scheduler.progress import DraftPolicy
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.hardware import Device, Link
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, FrozenJsonObject
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    is_wire_null,
    project_json,
    wire_array,
    wire_mapping,
)
from mindie_agent.sim.schema.model import RequestSpec
from mindie_agent.sim.schema.parallel import ReshardAction
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.step import StepEvaluation

from ..collectives.topology import Topology
from ..fusion_regions import _SAFE_KERNEL_FAMILIES
from ..native_binding import project_native_call
from ..structure import parse_case
from .cost import _node_family_name, _node_wire_bytes, _physical_link_bytes

if TYPE_CHECKING:
    from mindie_agent.sim.schema.step import OperatorSequenceRow, OpOccurrence

    from ..collectives.directed_obligations import DirectedTransportProjection
    from ..results import _TransportValue


DEFAULT_TOKENS = 1
DEFAULT_CONTEXT = 4096
DEFAULT_SEQUENCES = 1
DEFAULT_OUTPUT_BUDGET = 1024
DEFAULT_STAGE = 0
DEFAULT_REPLICA = 0

_MS_PER_S = 1000.0
_GBPS_TO_BYTES_PER_MS = 1_000_000.0
_CACHELINE_128B_BYTES = 128.0
_VECTOR_FP16_FMA_FLOPS_PER_ISSUE = 4.0
_DENSE_FFN_MATRIX_COUNT = 3
_LAUNCH_DIAGNOSTIC_MIN_THRESHOLD_MS = 0.002
_LAUNCH_DIAGNOSTIC_SHORT_DURATION_MS = 0.006
_LAUNCH_DIAGNOSTIC_DURATION_FACTOR = 2.5
_LAUNCH_DIAGNOSTIC_MAX_WORK_SHARE = 0.25

_HBM_ROLES = frozenset({"hbm", "memory", "gm_hbm_cacheline_128b"})
_CUBE_ROLES = frozenset({"cube", "aic"})
_VEC_ROLES = frozenset({"vector", "vbitsort32", "scalar_store_issue", "ub_copy", "aiv", "reg_issue_slots", "reg_alu_lanes", "reg_special_lanes", "reg_reduce_lanes", "reg_shuffle_lanes", "reg_data_writes", "reg_ub_accesses", "reg_ub_stores"})
_FP8_VARIANTS = frozenset({"fp8_e4m3", "fp8_e5m2"})
_LINK_RESOURCE_PREFIXES = ("link:", "port:", "switch:", "sdma_flow:")
_NON_OTHER_SERVICED_PREFIXES = (
    "memory@", "gm_hbm", "matrix@", "vector@", "scheduler@",
    "native_call_service", "ub_inj:",
)
_BOUNDS = ("memory_bound", "cube_bound", "vector_bound", "link_bound", "launch_bound")
_KINDS = ("cube", "vector", "cv_fused", "communication", "memory_only")
_SCALE_KEYS = ("hbm_bw_scale", "cube_flops_scale", "vector_ops_scale", "link_bw_scale", "hbm_capacity_scale")
_TRANSFER_CHANNEL_BW_KEYS = (
    "uni_peak_bw_gbps", "bi_peak_bw_gbps", "calibrated_uni_bw_gbps", "calibrated_bi_bw_gbps",
    "derived_uni_bw_gbps", "derived_bi_bw_gbps", "effective_uni_bw_gbps", "effective_bi_bw_gbps",
    "pageable_uni_bw_gbps", "node_peak_bw_gbps", "solo_uni_bw_gbps", "solo_effective_uni_bw_gbps",
    "single_peer_flow_cap_gbps", "single_peer_flow_cap_bytes_per_ms", "capacity_gbps", "gbps",
    "capacity_bytes_per_ms", "peak_capacity_bytes_per_ms", "switch_capacity_bytes_per_ms",
)
_TOPOLOGY_OPTION_BW_KEYS = ("intra_bw_4p_gbps", "intra_bw_8p_gbps", "superpod_bw_gbps", "inter_pod_bw_gbps")
_HOST_CHANNEL_NAMES = frozenset({"h2d", "d2h"})


_WireRecord: TypeAlias = Mapping[str, JsonTree]
_ReceiptValue: TypeAlias = "JsonTree | _TransportValue"
_ReceiptRecord: TypeAlias = "Mapping[str, _ReceiptValue] | Mapping[Hashable, _TransportValue]"
_TransportService: TypeAlias = tuple[float, float, str | None, dict[str, float]]
_InvocationKey: TypeAlias = str | tuple[str, int, str, str, tuple[tuple[int, ...], ...]]


def _is_array(value: JsonTree) -> TypeGuard[Sequence[JsonTree]]:
    return isinstance(value, (list, tuple))


def _array(value: JsonTree) -> Sequence[JsonTree]:
    if not value or value is JsonNull.NULL:
        return ()
    if _is_array(value):
        return value
    raise TypeError(f"operator_report_array_required:{value!r}")


def _record(value: JsonTree) -> _WireRecord:
    if not value or value is JsonNull.NULL:
        return {}
    if isinstance(value, Mapping):
        return value
    raise TypeError(f"operator_report_mapping_required:{value!r}")


def _pairs(value: JsonTree) -> tuple[tuple[str, JsonTree], ...]:
    if isinstance(value, Mapping):
        return tuple(value.items())
    pairs: list[tuple[str, JsonTree]] = []
    for pair in _array(value):
        key, item = _array(pair)
        if not isinstance(key, str):
            raise TypeError(f"operator_report_field_name_required:{key!r}")
        pairs.append((key, item))
    return tuple(pairs)


def _number(value: _ReceiptValue) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"operator_report_number_required:{value!r}")


def _integer(value: JsonTree) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"operator_report_integer_required:{value!r}")


def _scale_number(value: JsonValue, scale: float) -> float:
    if isinstance(value, (int, float, str)):
        return float(value) * scale
    raise ModelingError(f"hardware_scale_invalid_rate:{value!r}")


def _scale_rate_fields(record: JsonObject, keys: Iterable[str], scale: float) -> None:
    for key in keys:
        value = record.get(key, JsonNull.NULL)
        if not is_wire_null(value):
            record[key] = _scale_number(value, scale)


def _scale_endpoint_rates(raw: JsonValue, scale: float) -> JsonValue:
    if isinstance(raw, dict):
        return {key: _scale_number(value, scale) for key, value in raw.items()}
    if isinstance(raw, list):
        return [
            [key, _scale_number(value, scale)]
            for key, value in (wire_array(row, "endpoint_rates") for row in raw)
        ]
    return raw


def _scale_machine_links(machine: JsonObject, scale: float) -> None:
    if scale == 1.0:
        return
    links = machine.get("links", [])
    if not isinstance(links, list):
        raise ModelingError("hardware_scale_links_invalid")
    channels = wire_mapping(machine.get("transfer_channels", {}), "transfer_channels")
    link_rates = ("capacity_bytes_per_ms", "switch_capacity_bytes_per_ms", "peak_capacity_bytes_per_ms")
    entries = (
        *((wire_mapping(link, "link"), link_rates) for link in links),
        *((channel, _TRANSFER_CHANNEL_BW_KEYS) for name, channel in channels.items()
          if isinstance(channel, dict) and name.strip().lower() not in _HOST_CHANNEL_NAMES),
    )
    for entry, fields in entries:
        if str(entry.get("scope", "")).strip().lower() == "host":
            continue
        if str(entry.get("channel", "")).strip().lower() in _HOST_CHANNEL_NAMES:
            continue
        _scale_rate_fields(entry, fields, scale)
        if "endpoint_rates" in entry:
            entry["endpoint_rates"] = _scale_endpoint_rates(entry["endpoint_rates"], scale)
    _scale_rate_fields(machine, _TOPOLOGY_OPTION_BW_KEYS, scale)


def scale_case_hardware(
    case: CaseSpec | Mapping[str, JsonTree], *, hbm_bw_scale: float = 1.0,
    cube_flops_scale: float = 1.0, vector_ops_scale: float = 1.0, link_bw_scale: float = 1.0,
    hbm_capacity_scale: float = 1.0, baseline_analysis: Mapping[str, JsonTree] | None = None,
) -> CaseSpec:
    """Scale hardware peaks, explicit/derived rates, service modes, links, and capacity."""
    scales = (hbm_bw_scale, cube_flops_scale, vector_ops_scale, link_bw_scale, hbm_capacity_scale)
    for name, value in zip(_SCALE_KEYS, scales, strict=True):
        _check_pos_float(f"hardware_scale_{name}", value)
    parsed = parse_case(case)
    if all(scale == 1.0 for scale in scales):
        return parsed
    kw = dict(hbm_bw_scale=hbm_bw_scale, cube_flops_scale=cube_flops_scale,
              vector_ops_scale=vector_ops_scale, link_bw_scale=link_bw_scale)
    mode_roles = {name: role for die in parsed.machine.dies for name, (role, _) in die.service_modes}
    # Includes machine-wide device defaults and per-die overrides.
    machine = deepcopy(parsed.machine.to_dict())
    devices = machine["devices"]
    if not isinstance(devices, list):
        raise ModelingError("hardware_scale_devices_invalid")
    for die, raw in zip(parsed.machine.dies, devices, strict=True):
        device = wire_mapping(raw, "device")
        arch = wire_mapping(device.get("compute_arch", {}), "compute_arch")
        services = {
            name: wire_mapping(value, "instruction_service")
            for name, value in wire_mapping(arch.get("instruction_services", {}), "instruction_services").items()
        }
        roles = {
            name: (str(link["resource"]) if isinstance(link := spec.get("scale_with"), dict)
                   else str(spec.get("resource") or spec.get("owner_axis") or name))
            for name, spec in services.items()
        }
        device["memory_bytes"] = max(1, round(die.memory_bytes * hbm_capacity_scale))
        peaks = wire_mapping(device.get("compute_peaks", {}), "compute_peaks")
        device["compute_peaks"] = {name: _scale_number(value, cube_flops_scale) for name, value in peaks.items()}
        rates = wire_mapping(device.get("rates", {}), "rates")
        device["rates"] = {
            name: _scale_number(value, _role_scale_factor(roles.get(name, name), **kw))
            for name, value in rates.items()
        }
        _scale_rate_fields(device, ("hbm_read_bytes_per_s", "hbm_write_bytes_per_s"), hbm_bw_scale)
        for name, raw_mode in wire_mapping(device.get("service_modes", {}), "service_modes").items():
            mode = wire_mapping(raw_mode, "service_mode")
            role = ("hbm" if name in {"mte2_aic_dram", "mte2_aiv_dram"} else
                    str(mode.get("resource") or roles.get(name) or mode_roles.get(name, name)))
            _scale_rate_fields(mode, ("rate",), _role_scale_factor(role, **kw))
        for name, spec in services.items():
            if not spec.get("scale_with"):
                factor = _role_scale_factor(roles[name], **kw)
                for key, multiplier in (("clock_hz", factor), ("per_owner_rate", factor), ("issue_ns", 1 / factor)):
                    if not is_wire_null(spec.get(key, JsonNull.NULL)):
                        _scale_rate_fields(spec, (key,), multiplier)
                        break
    _scale_machine_links(machine, link_bw_scale)
    kernels = deepcopy(parsed.runtime.kernels)
    legacy_rules = kernels.get("service_regimes")
    stack_context = parsed.runtime.stack_context
    if isinstance(legacy_rules, list) and legacy_rules:
        stack_context = replace(stack_context, legacy_service_regime_diagnostics=True)
    return replace(
        parsed,
        machine=parse_hardware(machine),
        runtime=replace(parsed.runtime, kernels=kernels, stack_context=stack_context),
    )


@dataclass(frozen=True, slots=True)
class DecodeSlaWorkFloor:
    weight_bytes: float
    private_kv_bytes_per_sequence: float
    on_chip_bytes: float
    dense_flops_per_sequence: int
    hbm_bytes_per_ms: float
    cube_flops_per_ms: float

    def step_ms(self, batch: int) -> float:
        cold_bytes = max(0.0, self.weight_bytes + batch * self.private_kv_bytes_per_sequence - self.on_chip_bytes)
        hbm_ms = cold_bytes / self.hbm_bytes_per_ms
        cube_ms = batch * self.dense_flops_per_sequence / self.cube_flops_per_ms
        return math.nextafter(max(hbm_ms, cube_ms), 0.0)


def decode_sla_work_floor(
    case: CaseSpec, *, context: int, primitive_table: PrimitiveTable | None,
) -> DecodeSlaWorkFloor | None:
    """Build optimistic decode work rays for the single-die target body.

    Count only the standard dense FFN's non-routed matrices and unshared
    full-attention cache rows. Use the smallest supported packed payload, give
    all on-chip buffers to those reads, and allow full memory/compute overlap.
    Geometry with alternate placement or calibrated rates needs its own proof.
    """
    runtime, parallel, model = case.runtime, case.runtime.parallel, case.model
    if (primitive_table is not None or len(case.machine.dies) != 1 or runtime.memory
            or max(parallel.tp, parallel.pp, parallel.cp, parallel.pcp, parallel.dcp, *parallel.linear_sharding.widths()) != 1):
        return None

    die = case.machine.dies[0]
    rates = dict(die.rates)
    hbm_peak = max(rates.get("hbm", 0.0), die.hbm_read_bytes_per_s.value_or(0.0), *(
        rate for mode, (role, rate) in die.service_modes if role == "hbm" or mode.endswith("_dram")
    ))
    cube_peak = max((rate for _, rate in die.compute_peaks), default=0.0)
    if hbm_peak <= 0.0 or cube_peak <= 0.0:
        return None

    # Each verified sequence executes at least one target token through every
    # dense FFN. Gate, up and down each use one hidden-by-intermediate matrix.
    body_layers = tuple(
        layer for layer in model.layer_plans if not layer.mtp and layer.scope == "body" and not layer.k_eq_v
    )
    dense_elements = sum(
        _DENSE_FFN_MATRIX_COUNT * model.hidden_size * layer.intermediate_size
        for layer in body_layers
        if layer.ffn == "dense" and layer.ffn_activation in {
            "silu", "swigluoai", "gelu", "geglu", "gelu_tanh", "gelu_pytorch_tanh", "situ",
        }
    )
    min_context = min((request.prompt_tokens for request in case.workload.requests), default=context)
    private_context = min(context, min_context)
    kv_elements = 0
    if (runtime.prefix_cache_mode == "private" and not runtime.attention_policy
            and not runtime.execution_overrides.sparse_kv_offload
            and all(not req.prefix_tokens for req in case.workload.requests)):
        kv_elements = private_context * sum(
            layer.num_kv_heads * (layer.head_dim + (layer.v_head_dim or layer.head_dim))
            for layer in body_layers
            if (layer.attention == "gqa" and layer.cache_kind == "dense" and not layer.window
                and not layer.indexer and not layer.candidate_filter and not layer.compress_ratio
                and layer.kv_owner_layer_id in (-1, layer.index))
        )
    payload_bytes = dtype_bytes("fp4_e2m1")
    return DecodeSlaWorkFloor(
        weight_bytes=dense_elements * payload_bytes,
        private_kv_bytes_per_sequence=kv_elements * payload_bytes,
        on_chip_bytes=sum(size * die.pool_units(name) for name, size in die.buffers),
        dense_flops_per_sequence=2 * dense_elements,
        hbm_bytes_per_ms=hbm_peak / _MS_PER_S,
        cube_flops_per_ms=cube_peak / _MS_PER_S,
    )


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _check_pos_float(name: str, val: JsonTree) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or float(val) <= 0.0:
        raise ValueError(f"{name}_must_be_positive:{val}")
    return float(val)


def _validate_geometry(
    phase: str, tokens: int, context: int, sequences: int, scope: str, *, allow_denoise: bool = False,
) -> None:
    phases = {"prefill", "decode", "denoise_step"} if allow_denoise else {"prefill", "decode"}
    if phase not in phases or scope not in {"body", "model"}:
        raise ValueError(f"efficiency_invalid_phase_or_scope:{phase}:{scope}")
    for name, val, minimum in (("tokens", tokens, 1), ("sequences", sequences, 1), ("context", context, 0)):
        if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
            raise ValueError(f"efficiency_invalid_{name}:{val}")


def resolve_efficiency_scope(case: CaseSpec | _WireRecord, scope: str | None) -> str:
    """Resolve the accounted program scope; ``None`` follows the declared stack.

    An explicit ``"body"``/``"model"`` is honoured.  An omitted scope selects the
    full ``"model"`` assembly (embedding, LM head and Draft/MTP/DSpark proposal
    programs) whenever the case declares speculative decoding, so callers that
    forget the argument never silently drop the draft stage from a step.
    """
    if scope is not None:
        return scope

    parsed = parse_case(case)
    query_tokens, _ = _resolve_speculative_tokens(
        parsed, output_budget=None, tokens_per_seq=None, emitted_tokens_per_seq=None)
    return "model" if query_tokens > 1 else "body"


def _role_scale_factor(role: str, *, hbm_bw_scale: float, cube_flops_scale: float, vector_ops_scale: float, link_bw_scale: float) -> float:
    """Scale only the named physical supply; MTE/L2/copy stay independent unless explicitly coupled."""
    r = str(role or "").strip()
    if r in _HBM_ROLES or r.startswith(("hbm", "gm_hbm")):
        return hbm_bw_scale
    if r in _CUBE_ROLES or r.startswith("cube"):
        return cube_flops_scale
    if r in _VEC_ROLES or r.startswith(("vector", "vreg_", "sreg_", "reg_", "ub_", "aiv")):
        return vector_ops_scale
    return link_bw_scale if (r == "link" or r.startswith("link")) else 1.0


_HardwarePeakValue: TypeAlias = Device | tuple[Device, ...] | Mapping[str, float] | float | str
_HardwarePeakRecord: TypeAlias = Mapping[str, _HardwarePeakValue]


def _hardware_dies(hw: _HardwarePeakRecord) -> tuple[Device, ...]:
    dies = hw.get("dies")
    if isinstance(dies, tuple) and dies:
        return dies
    die = hw.get("die")
    return (die,) if isinstance(die, Device) else ()


def _peak_rate(hw: _HardwarePeakRecord, name: str) -> float:
    value = hw[name]
    if isinstance(value, (int, float)):
        return value
    raise TypeError(f"hardware_peak_number_required:{name}")

def _resolve_cube_peak(hw: _HardwarePeakRecord, dtype: str) -> float:
    raw = dtype.strip()
    lower = raw.lower()
    canonical = canonical_format(lower)
    dies = _hardware_dies(hw)
    if dies:
        return min(float(die.peak(canonical)) for die in dies)
    peaks = hw.get("compute_peaks")
    if not isinstance(peaks, Mapping):
        peaks = {}
    for key in (raw, canonical, lower):
        if key in peaks:
            return float(peaks[key])
    if canonical in _FP8_VARIANTS and "fp8" in peaks:
        return float(peaks["fp8"])
    raise ModelingError(f"compute_precision_rate_required:{raw}")


def _link_effective_bps(lnk: Link, active_width: int) -> float:
    """Effective per-die link bandwidth (B/s) aligned with causal_tail link supply."""
    raw_bps = float(lnk.capacity_bytes_per_ms or 0.0) * 1000.0
    if raw_bps <= 0.0:
        return 0.0
    sem = str(lnk.semantics or "").strip().lower()
    members = lnk.members or ()
    width = max(1, int(active_width))
    span = min(width, len(members)) if members else width
    if sem == "per_pair":
        eff = raw_bps * float(max(1, span - 1))
        ep_rates = [
            float(r) * 1000.0
            for _, r in (lnk.endpoint_rates or ())
            if float(r) > 0.0
        ]
        if ep_rates:
            eff = min(eff, max(ep_rates))
    elif sem == "shared":
        eff = raw_bps / float(max(1, span))
    else:
        eff = raw_bps
    sw_cap = lnk.switch_capacity_bytes_per_ms.value_or(0.0)
    if sw_cap > 0.0:
        eff = min(eff, float(sw_cap) * 1000.0)
    return eff


def extract_hardware_peaks(case: CaseSpec | _WireRecord, *, stage: int = DEFAULT_STAGE, replica: int = DEFAULT_REPLICA) -> dict[str, _HardwarePeakValue]:
    """Extract conservative stage-level Cube, Vector, HBM, MTE, and Link peak rates in SI units (/s)."""
    parsed = parse_case(case)
    p = parsed.runtime.parallel
    width, start = p.tp * p.pcp, (replica * p.pp + stage) * (p.tp * p.pcp)
    dies = tuple(parsed.machine.dies[start:start + width]) or (parsed.machine.dies[0],)
    common_dtypes = set(dict(dies[0].compute_peaks))
    for d in dies[1:]:
        common_dtypes &= set(dict(d.compute_peaks))
    compute_peaks, rates_list = {dt: min(float(d.peak(dt)) for d in dies) for dt in sorted(common_dtypes)}, [dict(d.rates) for d in dies]
    vec_peak, hbm_peak = min(float(r["vector"]) for r in rates_list), min(float(r["hbm"]) for r in rates_list)
    mte1_peak, fixpipe_peak = min(float(r.get("mte1", 0.0)) for r in rates_list), min(float(r.get("fixpipe", 0.0)) for r in rates_list)
    mte2_peak, mte3_peak = min(float(r.get("mte2_aic", r.get("mte2", r["hbm"]))) for r in rates_list), min(float(r.get("mte3", r["hbm"])) for r in rates_list)
    links = parsed.machine.links
    active_width = max(p.tp, p.ep, p.pcp, p.cp, p.dcp, p.etp, *p.linear_sharding.widths(), 1)
    die_ranks = {int(d.rank) for d in dies}
    stage_links = [
        lnk for lnk in links
        if not lnk.members or any(int(r) in die_ranks for r in lnk.members)
    ] or list(links)
    rep_rank = int(dies[0].rank)
    rep_links = [
        lnk for lnk in stage_links
        if not lnk.members or rep_rank in lnk.members
    ] or stage_links
    node_cap = max(parsed.machine.dies_per_package, parsed.machine.ranks_per_node)
    intra_links = [
        lnk for lnk in rep_links
        if "intra_package" in lnk.channel
        or "intra_node" in lnk.channel
        or (lnk.members and len(lnk.members) <= node_cap)
    ]
    inter_links = [lnk for lnk in rep_links if lnk not in intra_links]
    intra_bw = max((_link_effective_bps(lnk, active_width) for lnk in intra_links), default=0.0)
    inter_bw = (
        min((bw for lnk in inter_links if (bw := _link_effective_bps(lnk, active_width)) > 0.0),
            default=0.0)
        or intra_bw
    )
    rail_caps: dict[tuple[str, int | str], float] = {}
    for lnk in rep_links:
        bw = _link_effective_bps(lnk, active_width)
        if bw <= 0.0:
            continue
        r_scope = str((lnk.scope.value if lnk.scope.present else None) or ("intra" if lnk in intra_links else "inter"))
        r_key = (r_scope, lnk.rail_id)
        rail_caps[r_key] = max(rail_caps.get(r_key, 0.0), bw)
    link_peak = math.fsum(rail_caps.values()) if rail_caps else 0.0
    vector_issue = next(
        (value for key, value in reversed(parsed.machine.assumptions) if key == "vector_issue"),
        "",
    )
    is_lane_issue = "lane operation per cycle" in vector_issue
    default_dtype = parsed.model.compute_dtype
    if not default_dtype.strip():
        raise ModelingError("efficiency_model_compute_dtype_required")
    return {
        "die": dies[0], "dies": dies, "compute_peaks": compute_peaks, "default_dtype": default_dtype,
        "vector_peak_ops_per_s": vec_peak, "vector_fp32_fma_flops_per_s": (2.0 if is_lane_issue else 1.0) * vec_peak, "vector_fp16_fma_flops_per_s": (_VECTOR_FP16_FMA_FLOPS_PER_ISSUE if is_lane_issue else 1.0) * vec_peak,
        "hbm_peak_bytes_per_s": hbm_peak, "mte1_peak_bytes_per_s": mte1_peak, "mte2_peak_bytes_per_s": mte2_peak,
        "mte3_peak_bytes_per_s": mte3_peak, "fixpipe_peak_bytes_per_s": fixpipe_peak, "link_peak_bytes_per_s": float(link_peak),
        "intra_package_link_bytes_per_s": float(intra_bw or link_peak), "inter_package_link_bytes_per_s": float(inter_bw or link_peak), "dies_per_package": parsed.machine.dies_per_package,
    }


@dataclass(frozen=True, slots=True)
class _InvocationDeclaration:
    execution_class: str
    kernel: JsonTree
    implementation: JsonTree
    replay_scope: JsonTree

    @classmethod
    def from_operator(cls, op: _WireRecord) -> _InvocationDeclaration:
        fields = dict(_pairs(op.get("metadata")))
        program = _record(fields.get("program_execution"))
        execution_class = fields.get("invocation_class") or program.get("execution_class")
        return cls(
            execution_class=str(execution_class) if execution_class else "",
            kernel=fields.get("kernel", fields.get("kernel_name", op.get("recipe", ""))),
            implementation=fields.get("implementation"),
            replay_scope=fields.get("graph_replay_scope", "none"),
        )


def _operator_invocation_bounds(op: _WireRecord, row: _WireRecord, parsed: CaseSpec, dies: Sequence[Device], duration_ms: float, flops: float, vector_ops: float, link_bytes: float) -> tuple[float, float]:
    """Return (fixed_startup_ms, inclusive_minimum_ms) without host launch_us."""
    basis, startup_ms, minimum_ms = _record(row.get("basis")), 0.0, 0.0
    inv_models = tuple(map(_record, _array(basis.get("invocation_models"))))
    if inv_models:
        startup_ms = max(_number(model.get("startup_ms") or 0.0) for model in inv_models)
        minimum_ms = max(_number(model.get("minimum_ms") or 0.0) for model in inv_models)
    else:
        invocation = _InvocationDeclaration.from_operator(op)
        inv_rules = tuple(map(_record, _array(parsed.runtime.kernels.get("invocations"))))
        matched_rule = False
        if inv_rules:
            ident: dict[str, JsonTree] = {
                "hardware": parsed.machine.hardware_key or parsed.machine.sku,
                "runtime": parsed.runtime.stack_impl, "revision": parsed.runtime.stack_version,
                "format": parsed.runtime.kernel_format, "kernel": invocation.kernel,
                "implementation": invocation.implementation, "replay_scope": invocation.replay_scope,
                "dtype": op.get("dtype") or parsed.model.compute_dtype,
                "layout": op.get("layout", ""), "recipe": op.get("recipe", ""),
                "family": op.get("family", ""), "phase": op.get("phase", ""),
            }
            cands = [(len(_record(r.get("match", {}))), r) for r in inv_rules if all(ident.get(k) == v for k, v in _record(r.get("match")).items())]
            if cands:
                top = [c[1] for c in cands if c[0] == max(x[0] for x in cands)]
                if len(top) == 1:
                    startup_ms, minimum_ms, matched_rule = _number(top[0].get("startup_ms", 0.0) or 0.0), _number(top[0].get("minimum_ms", 0.0) or 0.0), True
        explicit_cls = invocation.execution_class
        if not matched_rule and not (link_bytes > 0 and not explicit_cls):
            classes = (str(explicit_cls),) if explicit_cls else tuple(r for r, amt in (("cube", flops), ("vector", vector_ops)) if amt > 0)
            for d in dies:
                inv_map = dict(d.kernel_invocations)
                for cls_name in (c for c in classes if c in inv_map):
                    startup_ms, minimum_ms = max(startup_ms, float(inv_map[cls_name].startup_ms)), max(minimum_ms, float(inv_map[cls_name].minimum_ms))
    return min(startup_ms, duration_ms), min(minimum_ms, duration_ms)


def legacy_service_regime_diagnostics(case: CaseSpec | _WireRecord) -> dict[str, JsonTree] | None:
    """Expose archived service-regime rules as diagnostic-only, never as production price."""
    parsed = parse_case(case)
    rules = list(_array(parsed.runtime.kernels.get("service_regimes")))
    if not rules:
        return None
    return {"production_prediction": False, "scaled": False,
            "source": "runtime.kernels.service_regimes",
            "rules": deepcopy(rules)}


def _operator_comm_groups(
    topology: Topology,
    op: _WireRecord,
    replica: int,
) -> tuple[tuple[int, ...], ...]:
    from ..sharding.ports_projection import resolve_transport_rank_groups_logical

    node = _logical_node_from_input(op)
    if node is None:
        raise ModelingError("transport_operator_identity_missing")
    return tuple(group for group in resolve_transport_rank_groups_logical(topology, node, replica)
                 if len(group) > 1)


def _link_peak_for_group(
    link: Link,
    group: tuple[int, ...],
    width: int,
    *,
    active_senders: int | None = None,
) -> float:
    raw_bps = link.capacity_bytes_per_ms * _MS_PER_S
    group_set = set(group)
    ep_rates = [
        float(rate) * _MS_PER_S
        for rank, rate in (link.endpoint_rates or ())
        if float(rate) > 0.0 and (not group_set or int(rank) in group_set)
    ]
    if link.semantics == "per_pair":
        peak = raw_bps * max(1, width - 1)
        if ep_rates:
            peak = min(peak, min(ep_rates))
    elif link.semantics == "shared":
        senders = max(1, width if active_senders is None else int(active_senders))
        peak = raw_bps / senders
    else:
        peak = min(ep_rates) if ep_rates else raw_bps
    sw_cap = link.switch_capacity_bytes_per_ms.value_or(0.0)
    if sw_cap > 0.0:
        peak = min(peak, float(sw_cap) * _MS_PER_S)
    return peak


def _routed_group_links(
    topology: Topology,
    group: tuple[int, ...],
    group_scope: str,
    *,
    is_pp: bool,
) -> list[Link]:
    pairs = ((group[0], group[1]),) if is_pp else tuple(
        (src, dst) for idx, src in enumerate(group) for dst in group[idx + 1:]
    )
    scoped_routed: list[Link] = []
    all_routed: list[Link] = []
    seen_scoped: set[str] = set()
    seen_all: set[str] = set()
    for src, dst in pairs:
        hops = topology._try_route(src, dst)
        if hops is None:
            raise ModelingError(f"efficiency_transport_route_required:{src}->{dst}")
        pair_scope = topology.scope_for_group((src, dst))
        for link_name, _, _ in hops:
            lnk = topology.links.get(link_name)
            if lnk is None:
                continue
            if link_name not in seen_all:
                seen_all.add(link_name)
                all_routed.append(lnk)
            if (pair_scope == group_scope and topology.link_scope(link_name) == group_scope
                    and link_name not in seen_scoped):
                seen_scoped.add(link_name)
                scoped_routed.append(lnk)
    return scoped_routed or all_routed


def _resolve_operator_link_peak(
    parsed: CaseSpec,
    op: _WireRecord,
    hw: _HardwarePeakRecord,
    *,
    replica: int = DEFAULT_REPLICA,
) -> float:
    """Physical per-rank link peak for this operator's declared group axis."""
    links = parsed.machine.links
    if not links:
        return _peak_rate(hw, "link_peak_bytes_per_s") if hw.get("link_peak_bytes_per_s") else 0.0
    fields = dict(_pairs(op.get("metadata")))
    axis = str(fields.get("group_axis") or "tp")
    family = str(fields.get("collective") or op.get("family") or "").strip().lower()
    is_pp = family == "pp_p2p" or axis == "pp"
    topology = Topology(parsed.machine, parsed.runtime.parallel)
    groups = _operator_comm_groups(topology, op, replica)
    if groups:
        group_peaks: list[float] = []
        for group in groups:
            width = len(group)
            group_scope = topology.scope_for_group(group)
            selected = _routed_group_links(topology, group, group_scope, is_pp=is_pp)
            if not selected:
                group_set = set(group)
                selected = [
                    lnk for lnk in links
                    if group_set <= set(lnk.members) and topology.link_scope(lnk.name) == group_scope
                ] or list(links)
            if is_pp:
                peaks_for_group = [
                    (lnk, _link_peak_for_group(
                        lnk, group, width,
                        active_senders=max(1, len({src for src, _ in groups if src in lnk.members})),
                    ))
                    for lnk in selected
                ]
            else:
                peaks_for_group = [(lnk, _link_peak_for_group(lnk, group, width)) for lnk in selected]
            rail_peaks: dict[tuple[str, int | str], float] = {}
            for lnk, peak_val in peaks_for_group:
                if peak_val <= 0.0:
                    continue
                r_scope = topology.link_scope(lnk.name)
                r_key = (r_scope, lnk.rail_id)
                rail_peaks[r_key] = max(rail_peaks.get(r_key, 0.0), peak_val)
            if rail_peaks:
                group_peaks.append(math.fsum(rail_peaks.values()))
        if group_peaks:
            return min(group_peaks)
    parallel = parsed.runtime.parallel
    widths = {
        "dp": parallel.dp, "tp": parallel.tp, "ep": parallel.ep, "pp": parallel.pp,
        "cp": parallel.cp, "dcp": parallel.dcp, "pcp": parallel.pcp, "etp": parallel.etp,
        "dcp_tp_gather": parallel.dcp_tp_gather, "dcp_pcp_factor": parallel.dcp_pcp_factor,
        "dcp_dp_width": parallel.dcp_dp_width, "external_dp": parallel.external_dp,
        "ep_dp_width": parallel.ep_dp_width, "world_size": parallel.world_size,
        "active_replicas": parallel.active_replicas, "active_pcp_lanes": parallel.active_pcp_lanes,
        "parked_pcp_lanes": parallel.parked_pcp_lanes, "ep_domain": parallel.ep_domain,
        "lane_plane": parallel.lane_plane, "redundant_experts_per_rank": parallel.redundant_experts_per_rank,
    }
    width = max(1, widths.get(axis, 1))
    candidates = [lnk for lnk in links if lnk.members and len(lnk.members) >= width] or list(links)
    within_node = width <= max(1, parsed.machine.ranks_per_node)
    selected = [
        lnk for lnk in candidates
        if (topology.link_scope(lnk.name) in {"package", "node"}) == within_node
    ] or candidates
    return max(_link_peak_for_group(lnk, (), width) for lnk in selected)


def _split_link_namespace(name: str) -> tuple[str, str] | None:
    text = str(name or "")
    for prefix in _LINK_RESOURCE_PREFIXES:
        if text.startswith(prefix):
            return "", text
        marker = f":{prefix}"
        pos = text.find(marker)
        if pos > 0:
            return text[:pos + 1], text[pos + 1:]
    if text.endswith(":switch_plane"):
        return "", text
    return None


def _physical_link_service_with_owner(
    comm_info: _WireRecord,
) -> tuple[float, float, str, dict[str, float]] | None:
    resources = _record(comm_info.get("resources"))
    wire: dict[str, float] = {}
    capacity: dict[str, float] = {}
    for name, item in resources.items():
        if not isinstance(item, Mapping):
            continue
        amount = _number(item.get("wire_bytes", 0.0) or 0.0)
        peak = _number(item.get("peak_bytes_per_ms", 0.0) or 0.0)
        if amount > 0.0:
            wire[str(name)] = amount
        if peak > 0.0:
            capacity[str(name)] = peak
    if not wire or not set(wire) <= set(capacity):
        return None
    best_name = ""
    best_ms = -1.0
    service_by_res: dict[str, float] = {}
    for name in sorted(wire):
        service_ms = wire[name] / capacity[name]
        service_by_res[name] = service_ms
        if service_ms > best_ms:
            best_ms = service_ms
            best_name = name
    return best_ms, math.fsum(wire.values()), best_name, service_by_res


_SINGLE_WIRE_CUT_PREFERENCE = (
    "tx_port", "pair", "switch", "rx_port", "link", "die_injection", "sdma_flow",
)


@overload
def _unwrap_transport_receipt(obligations: _WireRecord | None) -> _WireRecord | None: ...


@overload
def _unwrap_transport_receipt(obligations: _ReceiptRecord | None) -> _ReceiptRecord | None: ...


def _unwrap_transport_receipt(obligations: _ReceiptRecord | None) -> _ReceiptRecord | None:
    """Resolve the canonical evaluated receipt or raw obligations dict one-way."""
    if not isinstance(obligations, Mapping):
        return None
    receipt = obligations.get("receipt")
    if isinstance(receipt, Mapping):
        return receipt
    inner = obligations.get("obligations")
    if isinstance(inner, Mapping):
        return inner
    return obligations


def _infer_transport_resource_kind(res_name: str, item: _ReceiptRecord) -> str:
    raw = str(item.get("kind") or "").strip()
    if raw and raw != "port":
        return raw
    text = str(res_name or "")
    if ":tx:" in text:
        return "tx_port"
    if ":rx:" in text:
        return "rx_port"
    if ":switch:" in text or text.endswith(":switch_plane") or text.startswith("switch:"):
        return "switch"
    if ":pair:" in text:
        return "pair"
    if "die_inj:" in text:
        return "die_injection"
    if "sdma_flow:" in text:
        return "sdma_flow"
    return "link"


def _single_cut_wire_bytes(resources: _ReceiptRecord) -> float:
    """Fallback wire volume for legacy dicts without ``total_wire_bytes`` (single cut only)."""
    by_kind: dict[str, list[float]] = {}
    for res_name, item in resources.items():
        if not isinstance(item, Mapping):
            continue
        wire_b = _number(item.get("wire_bytes", item.get("bytes", 0.0)) or 0.0)
        if wire_b <= 0.0:
            continue
        kind = _infer_transport_resource_kind(str(res_name), item)
        by_kind.setdefault(kind, []).append(wire_b)
    for kind in _SINGLE_WIRE_CUT_PREFERENCE:
        vals = by_kind.get(kind)
        if vals:
            return math.fsum(vals)
    return 0.0


def _has_occurrence(
    records: Mapping[OpOccurrence | str, JsonTree] | Mapping[str, JsonTree], occ: OpOccurrence,
) -> TypeGuard[Mapping[OpOccurrence | str, JsonTree]]:
    return occ in records


@overload
def lookup_step_transport_obligation(
    step_obs: FrozenJsonObject, occ: OpOccurrence,
) -> FrozenJsonMapping | None: ...


@overload
def lookup_step_transport_obligation(
    step_obs: Mapping[OpOccurrence | str, JsonTree] | _WireRecord | None, occ: OpOccurrence,
) -> _WireRecord | None: ...


def lookup_step_transport_obligation(
    step_obs: Mapping[OpOccurrence | str, JsonTree] | _WireRecord | None, occ: OpOccurrence,
) -> _WireRecord | None:
    """Look up a per-occurrence evaluated transport receipt using full ``OpOccurrence`` coordinates."""
    if not isinstance(step_obs, Mapping) or not step_obs:
        return None
    if _has_occurrence(step_obs, occ):
        direct = step_obs[occ]
        if isinstance(direct, Mapping):
            return direct
    rep = int(occ.replica)
    stg = int(occ.stage)
    rk = occ.rank.value if occ.rank.present else None
    oid = str(occ.op_id)
    keys = (
        (f"r{rep}:s{stg}:d{rk}:{oid}", f"r{rep}:s{stg}:{oid}", f"r{rep}:{oid}")
        if rk is not None
        else (f"r{rep}:s{stg}:{oid}", f"r{rep}:{oid}")
    )
    for cand in keys:
        found = step_obs.get(cand)
        if isinstance(found, Mapping):
            return found
    return None


def _extract_sorted_groups(
    obs: _WireRecord,
    reshard_action: ReshardAction | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Extract ordered communicator rank groups from a receipt, obligations dict, or ReshardAction."""
    raw_groups = obs.get("groups")
    groups_set: list[tuple[int, ...]] = []
    if _is_array(raw_groups) and raw_groups:
        for grp in raw_groups:
            if _is_array(grp) and grp:
                norm = tuple({_integer(r): None for r in grp})
                if norm not in groups_set:
                    groups_set.append(norm)
    if not groups_set:
        raw_single = obs.get("group") or obs.get("participants") or obs.get("ranks")
        if _is_array(raw_single) and raw_single:
            groups_set.append(tuple({_integer(r): None for r in raw_single}))
    if not groups_set and reshard_action is not None:
        raw_act_ranks = reshard_action.group_ranks or ()
        if raw_act_ranks:
            groups_set.append(tuple({int(r): None for r in raw_act_ranks}))
    def group_order(group: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
        return min(group), group
    groups_set.sort(key=group_order)
    return tuple(groups_set)


def _transport_invocation_key(
    raw_ob: _WireRecord | None,
    occ: OpOccurrence,
    reshard_action: ReshardAction | None = None,
) -> _InvocationKey:
    """Build physical invocation identity for deduping replica views while summing distinct communicators."""
    obs = _unwrap_transport_receipt(raw_ob) or {}
    inv_id = str(
        obs.get("invocation_id")
        or (raw_ob.get("invocation_id") if isinstance(raw_ob, Mapping) else "")
        or ""
    ).strip()
    if inv_id:
        if str(obs.get("op_id") or "").strip():
            return inv_id
        return f"{occ.op_id}|{inv_id}"
    groups = _extract_sorted_groups(obs, reshard_action)
    comm_id = str(obs.get("communicator_id") or "")
    coset_id = str(obs.get("coset_id") or "")
    return (str(occ.op_id), int(occ.stage), comm_id, coset_id, groups)


def _is_transport_resource_map(value: _ReceiptValue) -> TypeGuard[Mapping[str, _ReceiptValue]]:
    # Receipt resource maps are keyed by resource name, even when other maps
    # in the same publisher payload have tuple or rank keys.
    return isinstance(value, Mapping)


def _resource_capacity_bytes_per_ms(item: _ReceiptRecord) -> float:
    raw_phys_bps = _number(item["physical_rate_bps"]) if item.get("physical_rate_bps") else 0.0
    raw_rate_bps = _number(item["rate_bps"]) if item.get("rate_bps") else 0.0
    for candidate in (
        item.get("physical_capacity_bytes_per_ms"),
        raw_phys_bps / _MS_PER_S if raw_phys_bps > 0.0 else 0.0,
        item.get("peak_bytes_per_ms"),
        item.get("capacity_bytes_per_ms"),
        raw_rate_bps / _MS_PER_S if raw_rate_bps > 0.0 else 0.0,
    ):
        if candidate:
            val = _number(candidate)
            if val > 0.0:
                return val
    return 0.0


def _obs_declared_wire(obs: _ReceiptRecord) -> float | None:
    for key in ("total_wire_bytes", "wire_bytes"):
        if key in obs and obs.get(key) is not None:
            return _number(obs[key]) if obs[key] else 0.0
    return None


def _directed_obligations_resource_service(
    obligations: _ReceiptRecord | None, *, resource_rates: Mapping[str, float] | None = None,
) -> tuple[float, float, str | None, dict[str, float]] | None:
    """Exact max over directed pair/port/die/switch resource service times (ms)."""
    del resource_rates
    obs = _unwrap_transport_receipt(obligations)
    if obs is None:
        return None
    resources = obs.get("resources")
    declared_wire = _obs_declared_wire(obs)
    if not _is_transport_resource_map(resources):
        if "bound_ms" in obs or "max_resource_service_ms" in obs:
            svc = _number(obs["bound_ms"]) if obs.get("bound_ms") else (_number(obs["max_resource_service_ms"]) if obs.get("max_resource_service_ms") else 0.0)
            dom = obs.get("dominant_resource")
            return svc, (declared_wire if declared_wire is not None else 0.0), (str(dom) if dom else None), {}
        return None
    if not resources:
        return 0.0, (declared_wire if declared_wire is not None else 0.0), None, {}
    best_ms, best_name, service_by_res = 0.0, None, {}
    for res_name in sorted(resources):
        item = resources[res_name]
        if not isinstance(item, Mapping):
            continue
        raw_wire = item["wire_bytes"] if "wire_bytes" in item else item.get("bytes")
        wire_b = _number(raw_wire) if raw_wire else 0.0
        cap = _resource_capacity_bytes_per_ms(item) if wire_b > 0.0 else 0.0
        if wire_b <= 0.0 or cap <= 0.0 or not math.isfinite(cap):
            continue
        svc_ms = wire_b / cap
        if not math.isfinite(svc_ms):
            raise ModelingError(f"transport_resource_service_nonfinite:{res_name}")
        service_by_res[str(res_name)] = svc_ms
        if svc_ms > best_ms or best_name is None:
            best_ms, best_name = svc_ms, str(res_name)
    return best_ms, (declared_wire if declared_wire is not None else _single_cut_wire_bytes(resources)), best_name, service_by_res


def _logical_from_physical(op: PhysicalKernelOp) -> LogicalOpNode:
    _, stage, _, op_id = op.occurrence_key
    group_ranks = op.hccl_group.value.ranks if op.hccl_group.present else ()
    wire_b = _physical_link_bytes(op)
    comm_axis: Slot[AxisName] = EMPTY_SLOT
    coll_kind: Slot[CollectiveKind] = EMPTY_SLOT
    if isinstance(op.spec, CollectiveKernelSpec):
        comm_axis, coll_kind = Slot.of(AxisName(op.spec.comm_axis)), Slot.of(op.spec.collective)
    elif op.semantics.present and isinstance(sem := op.semantics.value, CollectiveSemantics):
        comm_axis, coll_kind = Slot.of(AxisName(sem.comm_domain)), Slot.of(sem.collective_kind)
        if not group_ranks:
            group_ranks = sem.ordered_group_ranks
    outs = tuple(TensorSpec(t.name, t.logical_shape, t.dtype, t.payload_bytes) for t in op.outputs)
    moe = OpMoeContract(megamoe_geometry=op.fused_expert_geometry) if op.fused_expert_geometry.present else EMPTY_OP_MOE_CONTRACT
    return LogicalOpNode(
        op_id=op_id, semantic_kind=op.family, layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=outs, data_deps=op.data_deps, control_deps=op.control_deps,
        quant_role="collective", semantics=op.semantics,
        sharding=OpShardingContract(
            group_axis=comm_axis, comm_axis=comm_axis, collective=coll_kind, group_ranks=group_ranks,
            comm_group_size=Slot.of(len(group_ranks)) if group_ranks else EMPTY_SLOT,
            wire_bytes=Slot.of(wire_b) if wire_b > 0.0 else EMPTY_SLOT,
        ),
        execution=OpExecutionContract(moe=moe), stage=stage,
    )


_PurePeakOp: TypeAlias = LogicalOpNode | PhysicalKernelOp
_COMPUTE_PRECISIONS: frozenset[ComputePrecision] = frozenset({
    "bf16", "fp16", "fp32", "int8", "int4", "fp8_e4m3", "fp8_e5m2", "hifloat8", "mxfp8", "mxfp4", "fp4_e2m1",
})


def _parse_compute_precision(raw: str) -> ComputePrecision:
    match raw:
        case "bf16" | "fp16" | "fp32" | "int8" | "int4" | "fp8_e4m3" | "fp8_e5m2" | "hifloat8" | "mxfp8" | "mxfp4" | "fp4_e2m1":
            return raw
        case _:
            return "bf16"


def _logical_node_from_input(op: _WireRecord | _PurePeakOp | None) -> LogicalOpNode | None:
    """Resolve pure SSA ``LogicalOpNode`` for transport projection."""
    match op:
        case None:
            return None
        case LogicalOpNode():
            return op
        case PhysicalKernelOp():
            return _logical_from_physical(op)
        case Mapping():
            raw_fam = op.get("family")
            fam = str(raw_fam).strip() if raw_fam else ""
            if not fam:
                return None
            legacy_fields, sharding_map = dict(_pairs(op.get("metadata"))), _record(op.get("sharding"))

            def field(name: str, legacy: str | None = None) -> JsonTree:
                val = sharding_map[name] if name in sharding_map else legacy_fields.get(legacy if legacy is not None else name)
                return None if val is JsonNull.NULL else val

            def int_slot(name: str, legacy: str | None = None) -> Slot[int]:
                val = field(name, legacy)
                return EMPTY_SLOT if val is None else Slot.of(_integer(val))

            raw_shape_val, raw_dtype = op.get("local_shape"), op.get("dtype")
            shape = tuple(map(_integer, _array(raw_shape_val if raw_shape_val is not None else op.get("shape"))))
            dtype_text = str(raw_dtype).strip() if raw_dtype else ""
            outs = (
                (TensorSpec("output", shape, dt := parse_dtype_code(dtype_text), round(math.prod(shape) * dtype_bytes(dt.value))),)
                if dtype_text and shape else ()
            )
            raw_reqs = op.get("requests")
            requests = (raw_reqs,) if isinstance(raw_reqs, str) else tuple(map(str, _array(raw_reqs)))
            mapped_fam = "causal_conv" if fam == "causal_conv1d" else fam
            if mapped_fam in _SAFE_KERNEL_FAMILIES:
                sem_kind, lowering = op_enums.parse_kernel_family(mapped_fam), EMPTY_OP_LOWERING_CONTRACT
            else:
                sem_kind, lowering = "custom", OpLoweringContract(semantic_family=Slot.of(OpFamilyId(fam)))
            raw_phase = op.get("phase")
            phase_text = str(raw_phase).strip().lower() if raw_phase else "decode"
            role: LogicalRole = "prefill" if phase_text == "prefill" else ("draft" if phase_text == "draft" else "decode")
            raw_link, raw_op_id, raw_stage, raw_layer = op.get("link_bytes"), op.get("op_id"), op.get("stage"), op.get("layer")
            group_axis, comm_axis_val = field("group_axis"), field("comm_axis")
            return LogicalOpNode(
                op_id=str(raw_op_id) if raw_op_id else fam, semantic_kind=sem_kind,
                layer_idx=_integer(raw_layer) if raw_layer else 0, role=role,
                logical_inputs=(), logical_outputs=outs, data_deps=(), control_deps=(), quant_role="collective",
                sharding=OpShardingContract(
                    group_axis=Slot.of(AxisName(str(group_axis))) if group_axis else EMPTY_SLOT,
                    comm_axis=Slot.of(AxisName(str(comm_axis_val))) if comm_axis_val else EMPTY_SLOT,
                    group_ranks=tuple(map(_integer, _array(field("group_ranks")))),
                    comm_group_size=int_slot("comm_group_size"), source_stage=int_slot("source_stage"),
                    destination_stage=int_slot("destination_stage"), ep_rank=int_slot("ep_rank"),
                    tp=int_slot("tp", "dcp_tp_gather"), pcp=int_slot("pcp", "dcp_pcp_factor"),
                    dp=int_slot("dp", "dcp_dp_width"), local_tp_width=int_slot("local_tp_width"),
                    local_tp_stride=int_slot("local_tp_stride"),
                    wire_bytes=Slot.of(_number(raw_link)) if raw_link is not None and raw_link is not JsonNull.NULL else EMPTY_SLOT,
                ),
                execution=OpExecutionContract(lowering=lowering),
                stage=_integer(raw_stage) if raw_stage else 0, requests=requests,
            )


def _transport_target(op: _WireRecord | _PurePeakOp | None) -> LogicalOpNode | None:
    return _logical_node_from_input(op)


def occurrence_transport_bound_ms(
    obligations: _ReceiptRecord | None = None,
    *,
    parsed: CaseSpec | None = None,
    op: _WireRecord | _PurePeakOp | None = None,
    replica: int = DEFAULT_REPLICA,
    resource_rates: Mapping[str, float] | None = None,
) -> tuple[float, float, str | None, dict[str, float]] | None:
    """Resolve exact per-occurrence directed transport service lower bound (ms)."""
    target = _transport_target(op)
    topology = Topology(parsed.machine, parsed.runtime.parallel) if parsed and target else None
    _, service = _resolve_occurrence_transport(target, obligations, topology, replica, resource_rates)
    return service


def _projection_receipt(projection: DirectedTransportProjection | None) -> _WireRecord | None:
    if projection is None:
        return None
    receipt = projection["receipt"]
    if receipt is None:
        return None
    service_fields = (
        "resources", "source_resource_demands", "total_wire_bytes", "wire_bytes",
        "bound_ms", "max_resource_service_ms", "dominant_resource", "invocation_id",
        "op_id", "groups", "group", "participants", "ranks", "communicator_id", "coset_id",
    )
    return {
        key: project_json(value) if value is not None else None
        for key in service_fields if key in receipt
        for value in (receipt[key],)
    }


def _logical_missing_transport(node: LogicalOpNode, replica: int) -> None:
    if _node_wire_bytes(node) > 0.0 and _node_family_name(node) != "barrier":
        raise ModelingError(f"transport_obligation_missing:r{replica}:{node.op_id}")


@overload
def _resolve_occurrence_transport(
    target: LogicalOpNode | None, obligations: _WireRecord | None, topology: Topology | None,
    replica: int, resource_rates: Mapping[str, float] | None,
) -> tuple[_WireRecord | None, _TransportService | None]: ...


@overload
def _resolve_occurrence_transport(
    target: LogicalOpNode | None, obligations: _ReceiptRecord | None, topology: Topology | None,
    replica: int, resource_rates: Mapping[str, float] | None,
) -> tuple[_ReceiptRecord | None, _TransportService | None]: ...


def _resolve_occurrence_transport(
    target: LogicalOpNode | None, obligations: _ReceiptRecord | None, topology: Topology | None,
    replica: int, resource_rates: Mapping[str, float] | None,
) -> tuple[_ReceiptRecord | None, _TransportService | None]:
    from ..collectives.directed_obligations import resolve_directed_transport_obligation_logical

    resolved = _directed_obligations_resource_service(obligations, resource_rates=resource_rates)
    if resolved is None and target is not None and topology is not None:
        projection = resolve_directed_transport_obligation_logical(target, topology=topology, replica=replica)
        obligations = _projection_receipt(projection)
        resolved = _directed_obligations_resource_service(obligations, resource_rates=resource_rates)
    if resolved is None and target is not None:
        _logical_missing_transport(target, replica)
    return obligations, resolved


class DirectedTransportService:
    """Project directed service for one step, reusing its physical EP plans."""

    def __init__(self, topology: Slot[Topology]) -> None:
        self.topology = topology
        self._ep_projections: dict[tuple[Hashable, ...], DirectedTransportProjection] = {}

    def bound_ms(self, op: _PurePeakOp, replica: int) -> Slot[float]:
        from ..collectives.directed_obligations import resolve_directed_transport_obligation_logical

        node = _logical_node_from_input(op)
        if node is None:
            return EMPTY_SLOT
        family = _node_family_name(node)
        if self.topology.present:
            collective = node if node.execution.moe.megamoe_geometry.present else replace(node, op_id=family)
            obligation = resolve_directed_transport_obligation_logical(
                collective, topology=self.topology.value, replica=replica, ep_projections=self._ep_projections,
            )
            bound = occurrence_transport_bound_ms(obligations=None if obligation is None else obligation["receipt"])
        else:
            bound = occurrence_transport_bound_ms(op=node, replica=replica)
        if bound is None:
            _logical_missing_transport(node, replica)
        return Slot.of(bound[0]) if bound is not None else EMPTY_SLOT


def _resolve_dep_occurrence(
    pred: OpOccurrence,
    occ_bound_ms: Mapping[OpOccurrence, float],
    unique_by_rep_stage_op: Mapping[tuple[int, int, str], OpOccurrence | None],
) -> OpOccurrence | None:
    if pred in occ_bound_ms:
        return pred
    if not pred.rank.present:
        return unique_by_rep_stage_op.get((int(pred.replica), int(pred.stage), str(pred.op_id)))
    return None


def _compute_occurrence_dep_path_ms(
    order: Sequence[OpOccurrence],
    occ_bound_ms: Mapping[OpOccurrence, float],
    preds_by_occ: Mapping[OpOccurrence, tuple[OpOccurrence, ...]],
) -> float:
    """Longest weighted dependency path (ms) keyed strictly by full ``OpOccurrence``."""
    unique_by_rep_stage_op: dict[tuple[int, int, str], OpOccurrence | None] = {}
    for occ in order:
        rso = (int(occ.replica), int(occ.stage), str(occ.op_id))
        if rso in unique_by_rep_stage_op and unique_by_rep_stage_op[rso] != occ:
            unique_by_rep_stage_op[rso] = None
        else:
            unique_by_rep_stage_op[rso] = occ

    cp_cache: dict[OpOccurrence, float] = {}
    visiting: set[OpOccurrence] = set()
    for node in order:
        if node in cp_cache:
            continue
        stack: list[tuple[OpOccurrence, bool]] = [(node, False)]
        while stack:
            cur, expanded = stack.pop()
            if cur in cp_cache:
                continue
            if expanded:
                visiting.discard(cur)
                resolved_preds = (
                    _resolve_dep_occurrence(p, occ_bound_ms, unique_by_rep_stage_op)
                    for p in preds_by_occ.get(cur, ())
                )
                best_pred = max((cp_cache[rp] for rp in resolved_preds if rp is not None and rp in cp_cache), default=0.0)
                cp_cache[cur] = occ_bound_ms.get(cur, 0.0) + best_pred
                continue
            if cur in visiting:
                cp_cache[cur] = occ_bound_ms.get(cur, 0.0)
                continue
            visiting.add(cur)
            stack.append((cur, True))
            for pred in preds_by_occ.get(cur, ()):
                rp = _resolve_dep_occurrence(pred, occ_bound_ms, unique_by_rep_stage_op)
                if rp is not None and rp not in cp_cache:
                    stack.append((rp, False))
    return max(cp_cache.values(), default=0.0)


def _accumulate_step_resource_totals(
    per_inv_src_res: Mapping[tuple[_InvocationKey, int, str], tuple[float, float, float]],
    legacy_inv_res_max: Mapping[tuple[_InvocationKey, str], float],
    invs_with_source_demands: set[_InvocationKey],
) -> dict[str, float]:
    """Sum distinct ``(invocation, source_rank)`` bytes per resource before dividing by capacity."""
    res_cap_wires: dict[str, dict[float, list[float]]] = {}
    res_uncapped_ms: dict[str, list[float]] = {}
    for (_, _, res_name), (wire_b, cap, raw_svc_ms) in per_inv_src_res.items():
        if cap > 0.0:
            res_cap_wires.setdefault(res_name, {}).setdefault(cap, []).append(wire_b)
        elif raw_svc_ms > 0.0 and math.isfinite(raw_svc_ms):
            res_uncapped_ms.setdefault(res_name, []).append(raw_svc_ms)
    for (inv_key, res_name), svc_ms in legacy_inv_res_max.items():
        if inv_key not in invs_with_source_demands:
            res_uncapped_ms.setdefault(res_name, []).append(svc_ms)
    totals: dict[str, float] = {}
    for res_name in sorted(res_cap_wires.keys() | res_uncapped_ms.keys()):
        terms = [
            math.fsum(wires) / cap
            for cap, wires in sorted(res_cap_wires.get(res_name, {}).items())
        ]
        terms.extend(res_uncapped_ms.get(res_name, ()))
        totals[res_name] = math.fsum(terms)
    return totals


def _merge_source_resource_demands(
    per_inv_src_res: dict[tuple[_InvocationKey, int, str], tuple[float, float, float]],
    inv_key: _InvocationKey, raw_demands: Sequence[JsonTree], *, resource_rates: Mapping[str, float] | None = None,
) -> None:
    """Union repeated ``(invocation, source_rank, resource)`` entries across full or partial views."""
    del resource_rates
    for entry in raw_demands:
        if not isinstance(entry, Mapping):
            continue
        raw_src, raw_res = entry.get("source_rank"), entry.get("resource")
        if raw_src is None or isinstance(raw_src, bool) or not raw_res:
            continue
        raw_wire = entry["wire_bytes"] if "wire_bytes" in entry else entry.get("bytes")
        wire_b = _number(raw_wire) if raw_wire else 0.0
        cap = _resource_capacity_bytes_per_ms(entry)
        if not math.isfinite(wire_b) or wire_b <= 0.0 or cap <= 0.0 or not math.isfinite(cap):
            continue
        src_key = (inv_key, _integer(raw_src), str(raw_res))
        prev = per_inv_src_res.get(src_key)
        per_inv_src_res[src_key] = (wire_b, cap, 0.0) if prev is None else (max(prev[0], wire_b), prev[1] if prev[1] > 0.0 else cap, 0.0)


class StepTransportBounds(TypedDict):
    bound_ms: float
    additive_resource_ms: float
    dep_path_ms: float
    dominant_resource: str | None
    resource_service_ms: dict[str, float]
    occurrence_bounds_ms: dict[OpOccurrence, float]


def step_transport_bound_ms(
    step_or_rows: StepEvaluation | Iterable[OperatorSequenceRow],
    *, parsed: CaseSpec | None = None, resource_rates: Mapping[str, float] | None = None,
) -> StepTransportBounds:
    """Compute step-level directed transport lower bound across resources and dep path."""
    eff_case = parsed
    if isinstance(step_or_rows, StepEvaluation):
        rows = step_or_rows.operators
        if eff_case is None and step_or_rows.effective_case.present:
            eff_case = step_or_rows.effective_case.value
        step_obs_map: _WireRecord = step_or_rows.transport_obligations
    else:
        rows, step_obs_map = tuple(step_or_rows), {}
    occ_bound_ms: dict[OpOccurrence, float] = {}
    per_inv_src_res: dict[tuple[_InvocationKey, int, str], tuple[float, float, float]] = {}
    invs_with_source_demands: set[_InvocationKey] = set()
    legacy_inv_res_max: dict[tuple[_InvocationKey, str], float] = {}
    preds_by_occ: dict[OpOccurrence, tuple[OpOccurrence, ...]] = {}
    order: list[OpOccurrence] = []
    topo: Topology | None = None
    for row in rows:
        occ = row.occurrence
        order.append(occ)
        preds_by_occ[occ] = tuple(row.predecessors)
        raw_ob: _WireRecord | None = row.transport_obligations.value if row.transport_obligations.present else lookup_step_transport_obligation(step_obs_map, occ)
        raw_op = row.logical_op.value if row.logical_op.present else None
        target = _transport_target(raw_op) if raw_ob is None and raw_op is not None else None
        if raw_ob is None and target is not None and eff_case is not None and topo is None:
            topo = Topology(eff_case.machine, eff_case.runtime.parallel)
        raw_ob, resolved = _resolve_occurrence_transport(target, raw_ob, topo, int(occ.replica), resource_rates)
        if resolved is None:
            occ_bound_ms[occ] = row.transport_bound_ms.value if row.transport_bound_ms.status == "present" else 0.0
            continue
        bound_ms, _, _, svc_by_res = resolved
        occ_bound_ms[occ] = float(bound_ms)
        inv_key = _transport_invocation_key(raw_ob, occ, row.reshard_action.value if row.reshard_action.present else None)
        obs = _unwrap_transport_receipt(raw_ob)
        raw_src_demands = obs.get("source_resource_demands") if isinstance(obs, Mapping) and "source_resource_demands" in obs else None
        if _is_array(raw_src_demands):
            invs_with_source_demands.add(inv_key)
            _merge_source_resource_demands(per_inv_src_res, inv_key, raw_src_demands, resource_rates=resource_rates)
            continue
        for res_name, svc_ms in svc_by_res.items():
            inv_res_key = (inv_key, res_name)
            if svc_ms > legacy_inv_res_max.get(inv_res_key, 0.0):
                legacy_inv_res_max[inv_res_key] = svc_ms
    resource_totals = _accumulate_step_resource_totals(per_inv_src_res, legacy_inv_res_max, invs_with_source_demands)
    dominant_resource: str | None = None
    additive_ms = 0.0
    for res_name in sorted(resource_totals):
        val = resource_totals[res_name]
        if val > additive_ms or dominant_resource is None:
            additive_ms, dominant_resource = val, res_name
    dep_path_ms = _compute_occurrence_dep_path_ms(order, occ_bound_ms, preds_by_occ)
    return {
        "bound_ms": max(additive_ms, dep_path_ms), "additive_resource_ms": additive_ms,
        "dep_path_ms": dep_path_ms, "dominant_resource": dominant_resource,
        "resource_service_ms": resource_totals, "occurrence_bounds_ms": occ_bound_ms,
    }


def _serviced_link_service(
    serviced: _WireRecord,
    comm_info: _WireRecord,
    parsed: CaseSpec,
    *,
    resource_rates: Mapping[str, float] | None = None,
) -> tuple[float, float, str, dict[str, float]] | None:
    """Exact physical link service from executed Engine ``serviced`` entries."""
    entries: dict[str, tuple[float, str, str, bool]] = {}
    for raw_name, raw_val in serviced.items():
        amount = _number(raw_val or 0.0)
        if amount <= 0.0:
            continue
        name = str(raw_name)
        split = _split_link_namespace(name)
        if split is not None:
            entries[name] = (amount, split[0], split[1], False)
        elif name.startswith("ub_inj:") or ":ub_inj:" in name:
            entries[name] = (amount, "", name, True)
    if not entries:
        return None
    comm_res = _record(comm_info.get("resources"))
    pair_rates: dict[str, float] = {}
    for res_name, item in comm_res.items():
        if not isinstance(item, Mapping):
            continue
        peak = _number(item.get("peak_bytes_per_ms", 0.0) or 0.0)
        if peak > 0.0 and ":pair" in str(res_name):
            pair_rates.setdefault(str(res_name).split(":pair", 1)[0], peak)
    topology_by_namespace: dict[str, Topology] = {}
    best_ms, best_name, wire_total = -1.0, "", 0.0
    service_by_res: dict[str, float] = {}
    for name in sorted(entries):
        amount, ns, bare, is_ub_inj = entries[name]
        if bare.startswith("sdma_flow:"):
            service_ms = amount
        else:
            cap = float((resource_rates or {}).get(name, 0.0) or 0.0)
            if cap <= 0.0:
                item = comm_res.get(name)
                cap = _number(item.get("peak_bytes_per_ms", 0.0) or 0.0) if isinstance(item, Mapping) else 0.0
            if cap <= 0.0 and not is_ub_inj and ":pair" in name:
                cap = pair_rates.get(name.split(":pair", 1)[0], 0.0)
            if cap <= 0.0 and not is_ub_inj:
                topo = topology_by_namespace.get(ns)
                if topo is None:
                    topo = Topology(parsed.machine, parsed.runtime.parallel, namespace=ns)
                    topology_by_namespace[ns] = topo
                capacity = topo.resource_capacity_bytes_per_ms(name)
                if capacity is not None:
                    cap = capacity
            if cap <= 0.0:
                if is_ub_inj:
                    continue
                return None
            service_ms = amount / cap
            if not is_ub_inj:
                wire_total += amount
        service_by_res[name] = service_ms
        if service_ms > best_ms:
            best_ms = service_ms
            best_name = name
    if not service_by_res:
        return None
    return best_ms, wire_total, best_name, service_by_res


def _serviced_other_non_hbm_ms(
    serviced: _WireRecord,
    dies: Sequence[Device],
    parsed: CaseSpec,
    *,
    resource_rates: Mapping[str, float] | None = None,
) -> float:
    """Max executed service (ms) over non-HBM, non-cube, non-vector, non-link device resources."""
    rates_list = [dict(d.rates) for d in dies]
    best = 0.0
    for raw_name, raw_val in serviced.items():
        amount = _number(raw_val or 0.0)
        if amount <= 0.0:
            continue
        name = str(raw_name)
        if name.startswith(_NON_OTHER_SERVICED_PREFIXES) or _split_link_namespace(name) is not None:
            continue
        if name.startswith("ub_inj:") or ":ub_inj:" in name:
            continue
        rate_per_ms = float((resource_rates or {}).get(name, 0.0) or 0.0)
        if rate_per_ms <= 0.0:
            if name.startswith("host@") or ":host@" in name:
                rate_per_ms = 1.0
            elif name.startswith("host_solo:"):
                parts = name.split(":")
                if len(parts) >= 2:
                    gbps = parsed.machine.host_solo_bw_gbps(parts[1]).value_or(0.0)
                    if gbps > 0.0:
                        rate_per_ms = float(gbps) * _GBPS_TO_BYTES_PER_MS
            elif name.startswith("host_rc:"):
                parts = name.split(":")
                if parts:
                    gbps = parsed.machine.host_root_complex_ceiling_gbps(parts[-1]).value_or(0.0)
                    if gbps > 0.0:
                        rate_per_ms = float(gbps) * _GBPS_TO_BYTES_PER_MS
            elif "@" in name:
                role = name.split("@", 1)[0]
                matching = [float(r[role]) for r in rates_list if role in r and float(r[role]) > 0.0]
                if matching:
                    rate_per_ms = min(matching) / _MS_PER_S
        if rate_per_ms > 0.0:
            best = max(best, amount / rate_per_ms)
    return best


def _serviced_hbm_exec_ms(
    serviced: _WireRecord,
    dies: Sequence[Device],
    hbm_peak_bytes_per_s: float,
    *,
    resource_rates: Mapping[str, float] | None = None,
) -> float:
    rates_list = [dict(d.rates) for d in dies]
    best = 0.0
    for raw_name, raw_val in serviced.items():
        amount = _number(raw_val or 0.0)
        if amount <= 0.0:
            continue
        name = str(raw_name)
        if not name.startswith(("memory@", "gm_hbm")):
            continue
        rate_per_ms = float((resource_rates or {}).get(name, 0.0) or 0.0)
        if rate_per_ms <= 0.0:
            role = name.split("@", 1)[0] if "@" in name else name
            if role == "gm_hbm_cacheline_128b":
                matching = [float(r[role]) for r in rates_list if role in r and float(r[role]) > 0.0]
                if matching:
                    rate_per_ms = min(matching) / _MS_PER_S
                elif hbm_peak_bytes_per_s > 0.0:
                    rate_per_ms = (hbm_peak_bytes_per_s / _CACHELINE_128B_BYTES) / _MS_PER_S
            elif hbm_peak_bytes_per_s > 0.0:
                rate_per_ms = hbm_peak_bytes_per_s / _MS_PER_S
        if rate_per_ms > 0.0:
            best = max(best, amount / rate_per_ms)
    return best


def _op_native_call_id(op: _WireRecord) -> str:
    node = _logical_node_from_input(op)
    if node is None:
        return ""
    mflops = tuple(
        (_parse_compute_precision(str(key)), _number(value))
        for key, value in _pairs(op.get("matrix_flops")) if value
    )
    low = node.execution.lowering
    raw_recipe = op.get("recipe")
    recipe = raw_recipe.strip() if isinstance(raw_recipe, str) and raw_recipe.strip() else ""
    if recipe or mflops:
        low = replace(
            low,
            implementation=Slot.of(recipe) if recipe else low.implementation,
            resource_work=Slot.of(ResourceWorkTerms(aic_flops=mflops)) if mflops else low.resource_work,
        )
    raw_layout = op.get("layout")
    is_strided = isinstance(raw_layout, str) and raw_layout.strip().lower() == "strided"
    raw_boundary = op.get("source_boundary")
    boundary: Literal["", "call", "kernel"]
    match raw_boundary:
        case "call" | "kernel":
            boundary = raw_boundary
        case _:
            boundary = ""
    node = replace(
        node,
        execution=replace(node.execution, lowering=low),
        logical_attrs=LogicalOpAttributes(view=Slot.of(True)) if is_strided else node.logical_attrs,
        source_boundary=boundary,
    )
    binding = project_native_call(node)
    return str(binding.call_id) if binding is not None else ""


def _is_cohort_priced_collective(
    row: _WireRecord,
    comm_info: _WireRecord,
    parsed: CaseSpec,
) -> bool:
    """True when this operator row's link service already pools >= 2 replicas' traffic."""
    p = parsed.runtime.parallel
    if p.dp <= 1:
        return False
    if row.get("isolation_boundary") == "complete_collective_cohort":
        return True
    useful_ranks = comm_info.get("useful_bytes_by_rank") or {}
    if not isinstance(useful_ranks, Mapping) or len(useful_ranks) <= 1:
        return False
    topology = Topology(parsed.machine, p)
    rank_to_replica = {
        int(rank): rep
        for rep in range(p.dp)
        for st in range(p.pp)
        for rank in topology.ranks(rep, st)
    }
    reps = {rank_to_replica[int(rank)] for rank in useful_ranks if int(rank) in rank_to_replica}
    return len(reps) > 1


def _cv_overlap(
    pmu_data: JsonTree, t_cube_ideal_ms: float, t_vec_ideal_ms: float,
    duration_ms: float, fixed_ms: float, denom_comp: float,
) -> float | None:
    if isinstance(pmu_data, Mapping) and ("aic_mac_time_us" in pmu_data or "aiv_vec_time_us" in pmu_data or "compute_span_us" in pmu_data):
        t_c = _number(pmu_data.get("aic_mac_time_us", t_cube_ideal_ms * _MS_PER_S)) / _MS_PER_S
        t_v = _number(pmu_data.get("aiv_vec_time_us", t_vec_ideal_ms * _MS_PER_S)) / _MS_PER_S
        if "compute_span_us" in pmu_data:
            t_span = _number(pmu_data["compute_span_us"]) / _MS_PER_S
        elif "aic_wait_time_us" in pmu_data or "aiv_wait_time_us" in pmu_data:
            cube_end, vector_end = t_c, t_v
            if "aic_wait_time_us" in pmu_data:
                cube_end += _number(pmu_data["aic_wait_time_us"]) / _MS_PER_S
            if "aiv_wait_time_us" in pmu_data:
                vector_end += _number(pmu_data["aiv_wait_time_us"]) / _MS_PER_S
            t_span = max(cube_end, vector_end)
        else:
            t_span = max(duration_ms - fixed_ms, t_c, t_v)
        return _clamp((t_c + t_v - t_span) / min(t_c, t_v), 0.0, 1.0) if min(t_c, t_v) > 0 else 0.0
    elif denom_comp > max(duration_ms - fixed_ms, 0.0) and min(t_cube_ideal_ms, t_vec_ideal_ms) > 0:
        return _clamp((denom_comp - max(duration_ms - fixed_ms, max(t_cube_ideal_ms, t_vec_ideal_ms))) / min(t_cube_ideal_ms, t_vec_ideal_ms), 0.0, 1.0)
    return None


def _serviced_link_bytes(
    comm_info: _WireRecord,
    serviced: _WireRecord,
    die_count: int,
    has_joint_native_service: bool,
) -> float:
    """Resolve serviced link bytes on a per-rank basis when the receipt supports it."""
    comm_wire = _record(comm_info.get("wire_by_resource"))
    comm_res = _record(comm_info.get("resources"))
    if has_joint_native_service:
        return 0.0
    if comm_wire:
        pair_sources = {
            str(key).split(":pair", 1)[0] for key in comm_wire if ":pair" in str(key)
        }
        rank_div = max(1, len(_record(comm_info.get("useful_bytes_by_rank"))) or len(pair_sources))
        return sum(_number(value) for value in comm_wire.values()) / rank_div
    if comm_info.get("wire_bytes") is not None:
        is_per_port = any(":tx:port" in key or ":rx:port" in key for key in comm_res)
        rank_div = (
            max(1, len(_record(comm_info.get("useful_bytes_by_rank"))) or die_count)
            if is_per_port else 1
        )
        return _number(comm_info["wire_bytes"]) / rank_div

    non_link_prefixes = (
        "memory@", "vector@", "matrix@", "mte", "fixpipe@", "l2@", "ub", "reg_",
        "sreg_", "vreg_", "scalar_", "vbitsort", "host", "scheduler@",
        "native_call_service", "sdma_flow:",
    )
    link_items = {
        key: _number(value) for key, value in serviced.items()
        if not key.startswith(non_link_prefixes)
        and not key.endswith(":switch_plane")
        and ":sdma_flow:" not in key
    }
    tx_items = [value for key, value in link_items.items() if ":tx:port" in key]
    return sum(tx_items) / max(1, die_count) if tx_items else sum(link_items.values())


def analyze_operator_row(
    row: _WireRecord,
    case: CaseSpec | _WireRecord,
    *,
    peaks: _HardwarePeakRecord | None = None,
    observed_duration_ms: float | None = None,
    pmu: Mapping[str, float] | None = None,
    resource_rates: Mapping[str, float] | None = None,
    transport_obligations: _WireRecord | None = None,
) -> dict[str, JsonTree]:
    """Compute 4D efficiency (Cube_MFU, Vec_MFU, MBU, Link_Util) & CV-overlap for one operator."""
    parsed, op, count = parse_case(case), _record(row["operator"]), _integer(row.get("occurrences", 1))
    if isinstance(row.get("occurrences", 1), bool) or count < 1:
        raise ValueError(f"operator_occurrences_must_be_positive:{row.get('occurrences')}")
    raw_dur = observed_duration_ms if observed_duration_ms is not None else row["duration_ms"]
    if isinstance(raw_dur, bool) or not isinstance(raw_dur, (int, float)) or not math.isfinite(raw_dur) or float(raw_dur) < 0.0:
        raise ValueError(f"operator_duration_must_be_nonnegative_finite:{raw_dur}")
    duration_ms, stage, replica = float(raw_dur), _integer(op.get("stage", 0)), _integer(row.get("replica", 0))
    hw = peaks if peaks is not None else extract_hardware_peaks(parsed, stage=stage, replica=replica)
    dies, ref_work, has_jn = _hardware_dies(hw), _record(row.get("analytical_reference_work")), bool(row.get("joint_native_service"))
    raw_meta = op.get("metadata") or ()
    operator_fields = dict(_pairs(raw_meta))
    res_work, serviced = _record(operator_fields.get("resource_work")), _record(row.get("serviced"))

    serv_hbm, serv_vec = (sum(_number(v) for k, v in serviced.items() if k.startswith("memory@")) if not has_jn else 0.0), (sum(_number(v) for k, v in serviced.items() if k.startswith("vector@")) if not has_jn else 0.0)
    serv_mte1, serv_mte2, serv_mte3 = (sum(_number(v) for k, v in serviced.items() if k.startswith("mte1@")) if not has_jn else 0.0), (sum(_number(v) for k, v in serviced.items() if k.startswith("mte2")) if not has_jn else 0.0), (sum(_number(v) for k, v in serviced.items() if k.startswith("mte3@")) if not has_jn else 0.0)
    comm_info = _record(row.get("communication"))
    serv_link = _serviced_link_bytes(comm_info, serviced, len(dies), has_jn)

    m_raw = op.get("matrix_flops") or ()
    matrix_flops = {str(k): _number(v) for k, v in _pairs(m_raw) if v}
    flops = max(
        _number(op.get("flops", 0.0) or 0.0) + _number(res_work.get("cube", 0.0) or 0.0),
        sum(matrix_flops.values()),
        _number(ref_work.get("cube", 0.0) or 0.0),
    )
    dtype = str(op.get("dtype") or hw.get("default_dtype") or parsed.model.compute_dtype).strip()
    if not dtype:
        raise ModelingError("efficiency_operator_compute_dtype_required")
    if matrix_flops:
        if dies:
            t_cube_ideal_ms = max(
                sum((fl / die.peak(canonical_format(dt.strip().lower()))) * _MS_PER_S
                    for dt, fl in matrix_flops.items())
                for die in dies
            )
        else:
            t_cube_ideal_ms = sum((fl / _resolve_cube_peak(hw, dt)) * _MS_PER_S for dt, fl in matrix_flops.items())
    else:
        t_cube_ideal_ms = (flops / _resolve_cube_peak(hw, dtype)) * _MS_PER_S if flops > 0 else 0.0
    vector_ops = max(_number(op.get("vector_ops", 0.0) or 0.0) + _number(res_work.get("vector", 0.0) or 0.0), serv_vec, _number(ref_work.get("vector", 0.0) or 0.0))
    t_vec_ideal_ms = (vector_ops / _peak_rate(hw, "vector_peak_ops_per_s")) * _MS_PER_S if vector_ops > 0 else 0.0
    hbm_bytes = max(_number(op.get("hbm_bytes", 0.0) or 0.0) + _number(res_work.get("hbm", 0.0) or 0.0), serv_hbm, _number(ref_work.get("hbm", 0.0) or 0.0))
    mte1_bytes = max(_number(operator_fields.get("mte1_bytes", 0.0) or 0.0) + _number(res_work.get("mte1", 0.0) or 0.0), serv_mte1, _number(ref_work.get("mte1", 0.0) or 0.0))
    mte2_bytes = max(_number(op.get("mte2_bytes", 0.0) or 0.0) + _number(res_work.get("mte2", 0.0) or 0.0), serv_mte2, _number(ref_work.get("mte2", 0.0) or 0.0))
    mte3_bytes = max(_number(op.get("mte3_bytes", 0.0) or 0.0) + _number(res_work.get("mte3", 0.0) or 0.0), serv_mte3, _number(ref_work.get("mte3", 0.0) or 0.0))
    t_hbm_ideal_ms = (hbm_bytes / _peak_rate(hw, "hbm_peak_bytes_per_s")) * _MS_PER_S if hbm_bytes > 0 else 0.0
    logical_link_bytes = max(_number(op.get("link_bytes", 0.0) or 0.0) + _number(res_work.get("link", 0.0) or 0.0), _number(ref_work.get("link", 0.0) or 0.0))
    serviced_link = _serviced_link_service(serviced, comm_info, parsed, resource_rates=resource_rates) if not has_jn else None
    physical_link = _physical_link_service_with_owner(comm_info)
    row_obligations = transport_obligations if transport_obligations is not None else _record(row.get("transport_obligations"))
    directed_link = (
        None if (serviced_link is not None or physical_link is not None)
        else occurrence_transport_bound_ms(
            row_obligations,
            parsed=parsed,
            op=op,
            replica=replica,
            resource_rates=resource_rates,
        )
    )
    link_bytes = max(logical_link_bytes, serv_link)
    dominant_link_resource: str | None = None
    link_service_by_resource: dict[str, float] = {}
    if serviced_link is not None:
        t_link_ideal_ms, _wire_b, dominant_link_resource, link_service_by_resource = serviced_link
    elif physical_link is not None:
        t_link_ideal_ms, _wire_b, dominant_link_resource, link_service_by_resource = physical_link
    elif directed_link is not None:
        t_link_ideal_ms, _wire_b, dominant_link_resource, link_service_by_resource = directed_link
    elif link_bytes > 0.0:
        op_link_peak = _resolve_operator_link_peak(parsed, op, hw, replica=replica)
        t_link_ideal_ms = (link_bytes / op_link_peak) * _MS_PER_S if op_link_peak > 0.0 else 0.0
    else:
        t_link_ideal_ms = 0.0

    has_device_serviced = bool(serviced) and not has_jn
    t_other_non_hbm_ms = _serviced_other_non_hbm_ms(serviced, dies, parsed, resource_rates=resource_rates) if has_device_serviced else 0.0
    t_hbm_exec_ms = (
        _serviced_hbm_exec_ms(serviced, dies, _peak_rate(hw, "hbm_peak_bytes_per_s"), resource_rates=resource_rates)
        if has_device_serviced else None
    )
    matrix_vals = [_number(v) for k, v in serviced.items() if k.startswith("matrix@") and _number(v) > 0.0] if has_device_serviced else []
    t_cube_exec_ms = max(matrix_vals) if matrix_vals else None
    vec_vals = [_number(v) for k, v in serviced.items() if k.startswith("vector@") and _number(v) > 0.0] if has_device_serviced else []
    t_vec_exec_ms = (max(vec_vals) / (_peak_rate(hw, "vector_peak_ops_per_s") / _MS_PER_S)) if (vec_vals and _peak_rate(hw, "vector_peak_ops_per_s") > 0.0) else None
    t_link_exec_ms = serviced_link[0] if serviced_link is not None else None

    total_ms, safe_t = duration_ms * count, max(duration_ms, 1e-12)
    operator_kind: Literal["cv_fused", "cube", "vector", "communication", "memory_only"] = "cv_fused" if (flops > 0 and vector_ops > 0) else "cube" if flops > 0 else "vector" if vector_ops > 0 else "communication" if link_bytes > 0 else "memory_only"
    fixed_ms, minimum_ms = _operator_invocation_bounds(op, row, parsed, dies, duration_ms, flops, vector_ops, link_bytes)
    roofline_ideal_ms, launch_thresh = max(t_hbm_ideal_ms, t_cube_ideal_ms, t_vec_ideal_ms, t_link_ideal_ms), max(fixed_ms, minimum_ms, _LAUNCH_DIAGNOSTIC_MIN_THRESHOLD_MS)
    pipe_ideals = {"memory_bound": t_hbm_ideal_ms, "cube_bound": t_cube_ideal_ms, "vector_bound": t_vec_ideal_ms, "link_bound": t_link_ideal_ms}
    dominant_bound = "launch_bound" if (roofline_ideal_ms == 0.0 or (roofline_ideal_ms < launch_thresh and duration_ms <= max(_LAUNCH_DIAGNOSTIC_SHORT_DURATION_MS, _LAUNCH_DIAGNOSTIC_DURATION_FACTOR * launch_thresh) and roofline_ideal_ms / safe_t < _LAUNCH_DIAGNOSTIC_MAX_WORK_SHARE)) else max(pipe_ideals, key=pipe_ideals.__getitem__)
    cv_dominant_bound = cv_roofline_efficiency = cv_compute_share_ratio = cv_overlap_ratio = None
    roofline_efficiency = roofline_ideal_ms / max(duration_ms - fixed_ms, 1e-9) if roofline_ideal_ms > 0 else 0.0
    if operator_kind == "cv_fused":
        cv_dominant_bound, cv_roofline_efficiency, denom_comp = f"cv_{dominant_bound}", roofline_efficiency, t_cube_ideal_ms + t_vec_ideal_ms
        cv_compute_share_ratio = (t_vec_ideal_ms / denom_comp) if denom_comp > 0 else 0.5
        pmu_data = pmu or row.get("pmu")
        cv_overlap_ratio = _cv_overlap(
            pmu_data, t_cube_ideal_ms, t_vec_ideal_ms, duration_ms, fixed_ms, denom_comp,
        )
    try:
        physical_id = row["physical_id"]
    except KeyError:
        physical_id = ""
    try:
        op_id = op["op_id"]
    except KeyError:
        op_id = ""
    return {
        "physical_id": physical_id, "op_id": op_id,
        "family": op.get("family", ""), "recipe": op.get("recipe", ""),
        "replica": replica, "native_call_id": _op_native_call_id(op),
        "dominant_link_resource": dominant_link_resource,
        "link_service_by_resource": link_service_by_resource,
        "is_cross_replica_collective": _is_cohort_priced_collective(row, comm_info, parsed),
        "structure_block": str(operator_fields.get("structure_block", "")),
        "program": row.get("program", ""), "phase": op.get("phase", ""), "stage": stage, "layer": _integer(op.get("layer", 0)), "dtype": dtype,
        "local_shape": tuple(_array(op.get("local_shape"))), "occurrences": count, "duration_ms": duration_ms, "total_ms": total_ms,
        "fixed_ms": fixed_ms, "minimum_ms": minimum_ms, "work_basis": "analytical_reference" if has_jn else "executed_service",
        "analytical_reference_work": ref_work, "flops": flops, "matrix_flops": matrix_flops, "vector_ops": vector_ops, "hbm_bytes": hbm_bytes,
        "mte1_bytes": mte1_bytes, "mte2_bytes": mte2_bytes, "mte3_bytes": mte3_bytes, "link_bytes": link_bytes, "logical_link_bytes": logical_link_bytes,
        "t_cube_ideal_ms": t_cube_ideal_ms, "t_vec_ideal_ms": t_vec_ideal_ms, "t_hbm_ideal_ms": t_hbm_ideal_ms, "t_link_ideal_ms": t_link_ideal_ms,
        "t_other_non_hbm_ms": t_other_non_hbm_ms, "t_cube_exec_ms": t_cube_exec_ms, "t_vec_exec_ms": t_vec_exec_ms, "t_hbm_exec_ms": t_hbm_exec_ms, "t_link_exec_ms": t_link_exec_ms,
        "roofline_ideal_ms": roofline_ideal_ms, "cube_mfu": (t_cube_ideal_ms / safe_t) if flops > 0 else None, "vec_mfu": (t_vec_ideal_ms / safe_t) if vector_ops > 0 else None,
        "mbu": (t_hbm_ideal_ms / safe_t) if hbm_bytes > 0 else None, "link_util": (t_link_ideal_ms / safe_t) if link_bytes > 0 else None,
        "roofline_efficiency": roofline_efficiency, "operator_kind": operator_kind, "dominant_bound": dominant_bound,
        "cv_dominant_bound": cv_dominant_bound, "cv_roofline_efficiency": cv_roofline_efficiency, "cv_compute_share_ratio": cv_compute_share_ratio, "cv_overlap_ratio": cv_overlap_ratio,
    }


def _resolve_speculative_tokens(
    case: CaseSpec, *, output_budget: int | None = None, tokens_per_seq: int | None,
    emitted_tokens_per_seq: float | None, phase: str = "decode",
    request_id: str | None = None, require_acceptance: bool = False,
) -> tuple[int, float | None]:
    """Resolve verify width and expected committed tokens for the declared policy."""
    if phase == "denoise_step":
        tokens = 1 if tokens_per_seq is None else tokens_per_seq
        if type(tokens) is not int or tokens < 1:
            raise ValueError(f"tokens_per_seq_must_be_positive_int:{tokens_per_seq}")
        return tokens, 1.0
    reqs = case.workload.requests
    if phase == "prefill":
        if tokens_per_seq is None:
            resolved_q = max(1, int(reqs[0].prompt_tokens if reqs[0].prompt_tokens else 1) - int(reqs[0].prefix_tokens if reqs[0].prefix_tokens else 0)) if reqs and reqs[0].request_id != "__structure_probe__" else 1
        else:
            resolved_q = int(tokens_per_seq)
        if isinstance(tokens_per_seq, bool) or resolved_q < 1:
            raise ValueError(f"tokens_per_seq_must_be_positive_int:{tokens_per_seq}")
        return resolved_q, float(resolved_q)
    if isinstance(output_budget, bool):
        raise ValueError(f"output_budget_must_be_int_or_none:{output_budget}")
    bounded_output = int(output_budget) if output_budget is not None and int(output_budget) >= 1 else None
    matched_req = next((r for r in reqs if r.request_id == request_id), None) if request_id is not None else None
    if matched_req is not None:
        req_out = bounded_output if bounded_output is not None else max(1, int(matched_req.output_tokens if matched_req.output_tokens else 1))
        req = replace(matched_req, output_tokens=req_out)
    else:
        default_out = max(1, int(reqs[0].output_tokens if reqs[0].output_tokens else 1)) if reqs and reqs[0].request_id != "__structure_probe__" else 1
        req = RequestSpec(request_id=request_id if request_id else "sla", prompt_tokens=1, output_tokens=bounded_output if bounded_output is not None else default_out, arrival_ms=0.0)
    dp_pol = DraftPolicy.for_request(case, req)
    policy_proposal, policy_mean = (dp_pol.proposal, dp_pol.mean) if dp_pol.proposal > 0 else (0, 1.0)
    if policy_proposal == 0 and (contract_prop := resolve_speculative_proposals(case.runtime, phase="decode")) > 0:
        policy_proposal = contract_prop
        acceptance = case.runtime.mtp_acceptance_for_output(req.output_tokens)
        policy_mean = min(float(policy_proposal + 1), max(1.0, float(acceptance.value))) if acceptance.present else None
    max_prop = min(policy_proposal, max(0, bounded_output - 1)) if bounded_output is not None else policy_proposal
    max_prop = min(max_prop, max(0, max(1, int(case.runtime.max_num_batched_tokens)) - 1))
    resolved_q = int(tokens_per_seq) if tokens_per_seq is not None else (1 + max_prop if max_prop > 0 else 1)
    if isinstance(tokens_per_seq, bool) or resolved_q < 1:
        raise ValueError(f"tokens_per_seq_must_be_positive_int:{tokens_per_seq}")
    if emitted_tokens_per_seq is not None:
        return resolved_q, _check_pos_float("emitted_tokens_per_seq", emitted_tokens_per_seq)
    if policy_proposal > 0:
        eff_prop = max(0, min(resolved_q - 1, max_prop))
        if eff_prop == 0:
            return resolved_q, 1.0
        if dp_pol.distribution:
            expected = sum((1.0 + float(min(eff_prop, acc))) * float(prob) for acc, prob in enumerate(dp_pol.distribution))
        elif dp_pol.trace:
            expected = sum(1.0 + float(min(eff_prop, acc)) for acc in dp_pol.trace) / float(len(dp_pol.trace))
        elif policy_mean is None:
            if require_acceptance:
                raise ModelingError(f"speculative_acceptance_length_required:{req.request_id}")
            return resolved_q, None
        else:
            clamped_gain = max(0.0, min(float(policy_proposal), policy_mean - 1.0))
            expected = 1.0 + (clamped_gain if eff_prop == policy_proposal else (clamped_gain * float(eff_prop)) / float(policy_proposal))
        return resolved_q, min(float(resolved_q), expected)
    return resolved_q, float(resolved_q)


def required_speculative_tokens(
    case: CaseSpec, *, output_budget: int | None = None, tokens_per_seq: int | None,
    emitted_tokens_per_seq: float | None, phase: str = "decode",
    request_id: str | None = None, require_acceptance: bool = True,
) -> tuple[int, float | None]:
    """Resolve an emitted-token report with an acceptance requirement by default."""
    return _resolve_speculative_tokens(
        case, output_budget=output_budget, tokens_per_seq=tokens_per_seq,
        emitted_tokens_per_seq=emitted_tokens_per_seq, phase=phase,
        request_id=request_id, require_acceptance=require_acceptance,
    )
