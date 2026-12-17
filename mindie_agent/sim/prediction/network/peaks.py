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
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonObject,
    JsonValue,
    LookupResult,
    Slot,
)
from mindie_agent.sim.prediction.scheduler.progress import DraftPolicy
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_arch import InstructionService
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format, matrix_peak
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
from .cost import _node_family_name, _node_wire_bytes, _physical_link_bytes, _service_regimes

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
    if value is None or value is JsonNull.NULL:
        return ()
    if _is_array(value):
        return value
    raise TypeError(f"operator_report_array_required:{value!r}")


def _record(value: JsonTree) -> _WireRecord:
    if value is None or value is JsonNull.NULL:
        return {}
    return wire_mapping(project_json(value), "operator_report_mapping_required")


def _pairs(value: JsonTree) -> tuple[tuple[str, JsonTree], ...]:
    if not _is_array(value):
        return tuple(_record(value).items())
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


def _scale_endpoint_rates(raw: JsonValue, scale: float) -> JsonValue:
    if is_wire_null(raw):
        return raw
    if isinstance(raw, list):
        return [
            [key, _scale_number(value, scale)]
            for key, value in (wire_array(row, "endpoint_rates") for row in raw)
        ]
    return {key: _scale_number(value, scale) for key, value in wire_mapping(raw, "endpoint_rates").items()}


def _scaled_slot(value: Slot[float], scale: float) -> Slot[float]:
    return Slot.of(value.value * scale) if value.present else EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class _HardwareScale:
    hbm: float
    cube: float
    vector: float
    link: float
    capacity: float

    def factor(self, role: str) -> float:
        """MTE, L2 and copy stay independent unless supply is explicitly linked."""
        r = role.strip()
        if r in _HBM_ROLES or r.startswith(("hbm", "gm_hbm")):
            return self.hbm
        if r in _CUBE_ROLES or r.startswith("cube"):
            return self.cube
        if r in _VEC_ROLES or r.startswith(("vector", "vreg_", "sreg_", "reg_", "ub_", "aiv")):
            return self.vector
        return self.link if r.startswith("link") else 1.0

    def device(self, die: Device) -> Device:
        roles: dict[str, str] = {}
        services: list[InstructionService] = []
        for spec in die.compute_arch.instruction_services:
            if spec.scale_with.present:
                roles[spec.name] = spec.scale_with.value[0]
                services.append(spec)
                continue
            role = spec.resource.value_or(spec.owner_axis)
            roles[spec.name] = role
            factor = self.factor(role)
            services.append(replace(
                spec, clock_hz=_scaled_slot(spec.clock_hz, factor), per_owner_rate=spec.per_owner_rate * factor,
            ))
        return replace(
            die, memory_bytes=max(1, round(die.memory_bytes * self.capacity)),
            compute_peaks=tuple((name, value * self.cube) for name, value in die.compute_peaks),
            rates=tuple((name, value * self.factor(LookupResult.find(roles, name).value_or(name))) for name, value in die.rates),
            service_modes=tuple(
                (name, (role, rate * self.factor("hbm" if name in {"mte2_aic_dram", "mte2_aiv_dram"} else role)))
                for name, (role, rate) in die.service_modes
            ),
            compute_arch=replace(die.compute_arch, instruction_services=tuple(services)),
            hbm_read_bytes_per_s=_scaled_slot(die.hbm_read_bytes_per_s, self.hbm),
            hbm_write_bytes_per_s=_scaled_slot(die.hbm_write_bytes_per_s, self.hbm),
        )

    def fabric(self, link: Link) -> Link:
        if (self.link == 1.0 or link.scope.value_or("").strip().lower() == "host"
                or link.channel.strip().lower() in _HOST_CHANNEL_NAMES):
            return link
        return replace(
            link, capacity_bytes_per_ms=link.capacity_bytes_per_ms * self.link,
            switch_capacity_bytes_per_ms=_scaled_slot(link.switch_capacity_bytes_per_ms, self.link),
            peak_capacity_bytes_per_ms=_scaled_slot(link.peak_capacity_bytes_per_ms, self.link),
            endpoint_rates=tuple((rank, rate * self.link) for rank, rate in link.endpoint_rates),
        )

    def channel(self, name: str, entries: tuple[tuple[str, JsonValue], ...]) -> JsonObject:
        """Scale the open transfer-channel ABI, keeping host channels and auxiliary options intact."""
        if name.strip().lower() in _HOST_CHANNEL_NAMES or any(
            (key == "scope" and str(value).strip().lower() == "host")
            or (key == "channel" and str(value).strip().lower() in _HOST_CHANNEL_NAMES)
            for key, value in entries
        ):
            return dict(entries)
        return {
            key: _scale_endpoint_rates(value, self.link) if key == "endpoint_rates" else
            _scale_number(value, self.link) if key in _TRANSFER_CHANNEL_BW_KEYS and not is_wire_null(value) else value
            for key, value in entries
        }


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
    scale = _HardwareScale(*scales)
    hardware = parsed.machine
    # Re-bind linked rates from the modified declarations in the hardware parser.
    machine = replace(
        hardware, dies=tuple(scale.device(die) for die in hardware.dies),
        links=tuple(scale.fabric(link) for link in hardware.links),
    ).to_dict()
    if scale.link != 1.0:
        if hardware.transfer_channels:
            machine["transfer_channels"] = {name: scale.channel(name, entries) for name, entries in hardware.transfer_channels}
        machine.update({
            key: _scale_number(value, scale.link) for key, value in hardware.topology_options
            if key in _TOPOLOGY_OPTION_BW_KEYS and not is_wire_null(value)
        })
    stack_context = parsed.runtime.stack_context
    if _service_regimes(parsed):
        stack_context = replace(stack_context, legacy_service_regime_diagnostics=True)
    return replace(
        parsed,
        machine=parse_hardware(machine),
        runtime=replace(parsed.runtime, kernels=deepcopy(parsed.runtime.kernels), stack_context=stack_context),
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
    hbm_peak = max(*(rate for name, rate in die.rates if name == "hbm"), 0.0, die.hbm_read_bytes_per_s.value_or(0.0), *(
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


class _HardwarePeakRecord(TypedDict, total=False):
    die: Device
    dies: tuple[Device, ...]
    compute_peaks: Mapping[str, float]
    default_dtype: str
    vector_peak_ops_per_s: float
    vector_fp32_fma_flops_per_s: float
    vector_fp16_fma_flops_per_s: float
    hbm_peak_bytes_per_s: float
    mte1_peak_bytes_per_s: float
    mte2_peak_bytes_per_s: float
    mte3_peak_bytes_per_s: float
    fixpipe_peak_bytes_per_s: float
    link_peak_bytes_per_s: float
    intra_package_link_bytes_per_s: float
    inter_package_link_bytes_per_s: float
    dies_per_package: int


@dataclass(frozen=True, slots=True)
class _DieRates:
    vector: float
    hbm: float
    mte1: float
    mte2: float
    mte3: float
    fixpipe: float

    @classmethod
    def from_rates(
        cls, /, *, vector: float, hbm: float, mte1: float = 0.0, mte2_aic: float | None = None,
        mte2: float | None = None, mte3: float | None = None, fixpipe: float = 0.0, **_other: float,
    ) -> _DieRates:
        # In the absence of a dedicated DMA pipe the report uses the device
        # HBM roof. Explicit zero rates are retained.
        read = mte2_aic if mte2_aic is not None else mte2
        return cls(vector, hbm, mte1, hbm if read is None else read, hbm if mte3 is None else mte3, fixpipe)


@dataclass(frozen=True, slots=True)
class _StagePeaks:
    dies: tuple[Device, ...]
    compute_peaks: Mapping[str, float]
    default_dtype: str
    vector_peak_ops_per_s: float
    hbm_peak_bytes_per_s: float
    link_peak_bytes_per_s: float
    vector_fp32_fma_flops_per_s: float = 0.0
    vector_fp16_fma_flops_per_s: float = 0.0
    mte1_peak_bytes_per_s: float = 0.0
    mte2_peak_bytes_per_s: float = 0.0
    mte3_peak_bytes_per_s: float = 0.0
    fixpipe_peak_bytes_per_s: float = 0.0
    intra_package_link_bytes_per_s: float = 0.0
    inter_package_link_bytes_per_s: float = 0.0
    dies_per_package: int = 1

    @classmethod
    def from_wire(
        cls, /, *, dies: tuple[Device, ...] = (), die: Device | None = None,
        compute_peaks: Mapping[str, float] | None = None, default_dtype: str = "",
        vector_peak_ops_per_s: float = 0.0, hbm_peak_bytes_per_s: float = 0.0,
        link_peak_bytes_per_s: float = 0.0, **_extra: float,
    ) -> _StagePeaks:
        return cls(
            dies if dies or die is None else (die,), compute_peaks if compute_peaks is not None else {},
            default_dtype, vector_peak_ops_per_s, hbm_peak_bytes_per_s, link_peak_bytes_per_s,
        )

    def to_wire(self) -> _HardwarePeakRecord:
        return {
            "die": self.dies[0], "dies": self.dies, "compute_peaks": self.compute_peaks,
            "default_dtype": self.default_dtype, "vector_peak_ops_per_s": self.vector_peak_ops_per_s,
            "vector_fp32_fma_flops_per_s": self.vector_fp32_fma_flops_per_s,
            "vector_fp16_fma_flops_per_s": self.vector_fp16_fma_flops_per_s,
            "hbm_peak_bytes_per_s": self.hbm_peak_bytes_per_s, "mte1_peak_bytes_per_s": self.mte1_peak_bytes_per_s,
            "mte2_peak_bytes_per_s": self.mte2_peak_bytes_per_s, "mte3_peak_bytes_per_s": self.mte3_peak_bytes_per_s,
            "fixpipe_peak_bytes_per_s": self.fixpipe_peak_bytes_per_s, "link_peak_bytes_per_s": self.link_peak_bytes_per_s,
            "intra_package_link_bytes_per_s": self.intra_package_link_bytes_per_s,
            "inter_package_link_bytes_per_s": self.inter_package_link_bytes_per_s, "dies_per_package": self.dies_per_package,
        }

    def cube_peak(self, dtype: str) -> float:
        canonical = canonical_format(dtype.strip().lower())
        if self.dies:
            return min(float(die.peak(canonical)) for die in self.dies)
        # Reports without physical dies carry only declared rates. Share the
        # schema resolver's spelling, precision and FP8 alias checks.
        return matrix_peak(canonical, self.compute_peaks, (), EMPTY_SLOT)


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


def extract_hardware_peaks(
    case: CaseSpec | _WireRecord, *, stage: int = DEFAULT_STAGE, replica: int = DEFAULT_REPLICA,
) -> _HardwarePeakRecord:
    """Extract conservative stage-level peak rates in SI units (/s)."""
    return _stage_peaks(parse_case(case), stage, replica).to_wire()


def _stage_peaks(parsed: CaseSpec, stage: int, replica: int) -> _StagePeaks:
    p = parsed.runtime.parallel
    width, start = p.tp * p.pcp, (replica * p.pp + stage) * (p.tp * p.pcp)
    dies = parsed.machine.dies[start:start + width]
    if replica < 0 or stage < 0 or stage >= p.pp or not dies:
        raise ModelingError(f"efficiency_stage_placement_missing:{replica}:{stage}")
    common_dtypes = set(dict(dies[0].compute_peaks))
    for d in dies[1:]:
        common_dtypes &= set(dict(d.compute_peaks))
    compute_peaks = {dt: min(float(d.peak(dt)) for d in dies) for dt in sorted(common_dtypes)}
    rates = tuple(_DieRates.from_rates(**dict(die.rates)) for die in dies)
    vec_peak = min(rate.vector for rate in rates)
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
    return _StagePeaks(
        dies, compute_peaks, default_dtype, vec_peak, min(rate.hbm for rate in rates), link_peak,
        (2.0 if is_lane_issue else 1.0) * vec_peak,
        (_VECTOR_FP16_FMA_FLOPS_PER_ISSUE if is_lane_issue else 1.0) * vec_peak,
        min(rate.mte1 for rate in rates), min(rate.mte2 for rate in rates), min(rate.mte3 for rate in rates),
        min(rate.fixpipe for rate in rates), intra_bw or link_peak, inter_bw or link_peak,
        parsed.machine.dies_per_package,
    )


@dataclass(frozen=True, slots=True)
class _Work:
    cube: float = 0.0
    vector: float = 0.0
    hbm: float = 0.0
    link: float = 0.0
    mte1: float = 0.0
    mte2: float = 0.0
    mte3: float = 0.0

    @classmethod
    def from_wire(
        cls, /, *, cube: JsonTree = None, vector: JsonTree = None, hbm: JsonTree = None,
        link: JsonTree = None, mte1: JsonTree = None, mte2: JsonTree = None, mte3: JsonTree = None,
        **_other: JsonTree,
    ) -> _Work:
        return cls(
            _wire_float(cube), _wire_float(vector), _wire_float(hbm), _wire_float(link),
            _wire_float(mte1), _wire_float(mte2), _wire_float(mte3),
        )


def _optional_integer(raw: JsonTree) -> Slot[int]:
    return EMPTY_SLOT if raw is None or raw is JsonNull.NULL else Slot.of(_integer(raw))


def _optional_number(raw: JsonTree) -> Slot[float]:
    return EMPTY_SLOT if raw is None or raw is JsonNull.NULL else Slot.of(_number(raw))


def _program_execution_class(*, execution_class: JsonTree = None, **_extra: JsonTree) -> str:
    return _wire_text(execution_class)


@dataclass(frozen=True, slots=True)
class _InvocationDeclaration:
    execution_class: str
    kernel: str
    implementation: str | None
    replay_scope: str


@dataclass(frozen=True, slots=True)
class _OperatorFields:
    invocation: _InvocationDeclaration
    sharding: OpShardingContract
    collective: str
    structure_block: str
    work: _Work
    mte1_bytes: float

    @classmethod
    def from_wire(
        cls, kernel_recipe: str, sharding: _WireRecord, link: Slot[float], /, *,
        invocation_class: JsonTree = None, kernel: JsonTree = None, kernel_name: JsonTree = None,
        implementation: JsonTree = None, graph_replay_scope: JsonTree = None, program_execution: JsonTree = None,
        resource_work: JsonTree = None, structure_block: JsonTree = None, mte1_bytes: JsonTree = None,
        collective: JsonTree = None, group_axis: JsonTree = None, comm_axis: JsonTree = None,
        group_ranks: JsonTree = None, comm_group_size: JsonTree = None,
        source_stage: JsonTree = None, destination_stage: JsonTree = None, ep_rank: JsonTree = None,
        dcp_tp_gather: JsonTree = None, dcp_pcp_factor: JsonTree = None, dcp_dp_width: JsonTree = None,
        local_tp_width: JsonTree = None, local_tp_stride: JsonTree = None, **_extra: JsonTree,
    ) -> _OperatorFields:
        # The nested sharding declaration overrides the flat report ABI.
        def placement(
            *, group_axis: JsonTree = group_axis, comm_axis: JsonTree = comm_axis, group_ranks: JsonTree = group_ranks,
            comm_group_size: JsonTree = comm_group_size, source_stage: JsonTree = source_stage,
            destination_stage: JsonTree = destination_stage, ep_rank: JsonTree = ep_rank,
            tp: JsonTree = dcp_tp_gather, pcp: JsonTree = dcp_pcp_factor, dp: JsonTree = dcp_dp_width,
            local_tp_width: JsonTree = local_tp_width, local_tp_stride: JsonTree = local_tp_stride,
            **_other: JsonTree,
        ) -> OpShardingContract:
            group, comm = _wire_text(group_axis), _wire_text(comm_axis)
            return OpShardingContract(
                group_axis=Slot.of(AxisName(group)) if group else EMPTY_SLOT,
                comm_axis=Slot.of(AxisName(comm)) if comm else EMPTY_SLOT,
                group_ranks=tuple(map(_integer, _array(group_ranks))),
                comm_group_size=_optional_integer(comm_group_size), source_stage=_optional_integer(source_stage),
                destination_stage=_optional_integer(destination_stage), ep_rank=_optional_integer(ep_rank),
                tp=_optional_integer(tp), pcp=_optional_integer(pcp), dp=_optional_integer(dp),
                local_tp_width=_optional_integer(local_tp_width), local_tp_stride=_optional_integer(local_tp_stride),
                wire_bytes=link,
            )

        execution_class = _wire_text(invocation_class)
        if not execution_class:
            execution_class = _program_execution_class(**_record(program_execution))
        invocation = _InvocationDeclaration(
            execution_class, _wire_text(kernel, _wire_text(kernel_name, kernel_recipe)),
            None if implementation is None or implementation is JsonNull.NULL else str(implementation),
            _wire_text(graph_replay_scope, "none"),
        )
        return cls(
            invocation, placement(**sharding), _wire_text(collective), _wire_text(structure_block),
            _Work.from_wire(**_record(resource_work)), _wire_float(mte1_bytes),
        )


@dataclass(frozen=True, slots=True)
class _ReportedOp:
    op_id: str
    family: str
    recipe: str
    stage: int
    layer: int
    phase: str
    dtype: str
    layout: str
    source_boundary: Literal["", "call", "kernel"]
    local_shape: tuple[int, ...]
    requests: tuple[str, ...]
    matrix_flops: Mapping[str, float]
    fields: _OperatorFields
    work: _Work

    @classmethod
    def from_wire(
        cls, /, *, op_id: JsonTree = "", family: JsonTree = "", recipe: JsonTree = "",
        stage: JsonTree = 0, layer: JsonTree = 0, phase: JsonTree = "", dtype: JsonTree = "",
        layout: JsonTree = "", source_boundary: JsonTree = "", local_shape: JsonTree = None,
        shape: JsonTree = None, requests: JsonTree = None, matrix_flops: JsonTree = None,
        metadata: JsonTree = None, sharding: JsonTree = None, flops: JsonTree = None,
        vector_ops: JsonTree = None, hbm_bytes: JsonTree = None, link_bytes: JsonTree = None,
        mte2_bytes: JsonTree = None, mte3_bytes: JsonTree = None, **_extra: JsonTree,
    ) -> _ReportedOp:
        fields = _OperatorFields.from_wire(
            _wire_text(recipe), _record(sharding), _optional_number(link_bytes), **dict(_pairs(metadata)),
        )
        work = _Work(
            _wire_float(flops), _wire_float(vector_ops), _wire_float(hbm_bytes), _wire_float(link_bytes),
            fields.mte1_bytes, _wire_float(mte2_bytes), _wire_float(mte3_bytes),
        )
        boundary: Literal["", "call", "kernel"]
        match source_boundary:
            case "call" | "kernel":
                boundary = source_boundary
            case _:
                boundary = ""
        return cls(
            _wire_text(op_id), _wire_text(family), _wire_text(recipe),
            _optional_integer(stage).value_or(0), _optional_integer(layer).value_or(0),
            _wire_text(phase), _wire_text(dtype), _wire_text(layout), boundary,
            tuple(map(_integer, _array(shape if local_shape is None or local_shape is JsonNull.NULL else local_shape))),
            (requests,) if isinstance(requests, str) else tuple(map(str, _array(requests))),
            {key: _number(value) for key, value in _pairs(matrix_flops) if _wire_float(value) != 0},
            fields, work,
        )

    def logical(self) -> LogicalOpNode | None:
        family = self.family.strip()
        if not family:
            return None
        shape, dtype = self.local_shape, self.dtype.strip()
        outputs: tuple[TensorSpec, ...] = ()
        if dtype and shape:
            dt = parse_dtype_code(dtype)
            outputs = (TensorSpec("output", shape, dt, round(math.prod(shape) * dtype_bytes(dt.value))),)
        canonical = "causal_conv" if family == "causal_conv1d" else family
        if canonical in _SAFE_KERNEL_FAMILIES:
            kind, lowering = op_enums.parse_kernel_family(canonical), EMPTY_OP_LOWERING_CONTRACT
        else:
            kind, lowering = "custom", OpLoweringContract(semantic_family=Slot.of(OpFamilyId(family)))
        role: LogicalRole
        match self.phase.strip().lower():
            case "prefill" | "draft" | "decode" | "verify" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" as declared:
                role = declared
            case "" | "physical":
                role = "decode"
            case _:
                raise ModelingError(f"efficiency_operator_phase_invalid:{self.phase}")
        return LogicalOpNode(
            op_id=self.op_id or family, semantic_kind=kind, layer_idx=self.layer, role=role,
            logical_inputs=(), logical_outputs=outputs, data_deps=(), control_deps=(), quant_role="collective",
            sharding=self.fields.sharding, execution=OpExecutionContract(lowering=lowering),
            stage=self.stage, requests=self.requests,
        )


@dataclass(frozen=True, slots=True)
class _InvocationBounds:
    startup_ms: float
    minimum_ms: float

    @classmethod
    def from_wire(
        cls, /, *, startup_ms: JsonTree = None, minimum_ms: JsonTree = None, **_other: JsonTree,
    ) -> _InvocationBounds:
        return cls(_wire_float(startup_ms), _wire_float(minimum_ms))


def _invocation_bounds(*, invocation_models: JsonTree = None, **_other: JsonTree) -> Slot[_InvocationBounds]:
    models = tuple(_InvocationBounds.from_wire(**_record(model)) for model in _array(invocation_models))
    if not models:
        return EMPTY_SLOT
    return Slot.of(_InvocationBounds(max(row.startup_ms for row in models), max(row.minimum_ms for row in models)))


def _operator_invocation_bounds(
    op: _ReportedOp, bounds: Slot[_InvocationBounds], parsed: CaseSpec, dies: Sequence[Device],
    duration_ms: float, flops: float, vector_ops: float, link_bytes: float,
) -> tuple[float, float]:
    """Return startup and inclusive minimum duration, excluding host launch."""
    invocation = op.fields.invocation
    kernels = parsed.runtime.kernels
    if not bounds.present and "invocations" in kernels:
        identity: dict[str, str | None] = {
            "hardware": parsed.machine.hardware_key or parsed.machine.sku,
            "runtime": parsed.runtime.stack_impl, "revision": parsed.runtime.stack_version,
            "format": parsed.runtime.kernel_format, "kernel": invocation.kernel,
            "implementation": invocation.implementation, "replay_scope": invocation.replay_scope,
            "dtype": op.dtype or parsed.model.compute_dtype, "layout": op.layout,
            "recipe": op.recipe, "family": op.family, "phase": op.phase,
        }
        matches: list[tuple[int, _InvocationBounds]] = []
        for raw in wire_array(kernels["invocations"], "invocation_rules_invalid"):
            rule = wire_mapping(raw, "invocation_rule_invalid")
            selectors = wire_mapping(rule["match"], "invocation_match_invalid") if "match" in rule else {}
            if all(k in identity and identity[k] == (None if is_wire_null(v) else v) for k, v in selectors.items()):
                matches.append((len(selectors), _InvocationBounds.from_wire(**rule)))
        if matches:
            specificity = max(length for length, _ in matches)
            top = [model for length, model in matches if length == specificity]
            if len(top) != 1:
                raise ModelingError(f"invocation_rule_ambiguous:{op.op_id}")
            bounds = Slot.of(top[0])
    if bounds.present:
        startup_ms, minimum_ms = bounds.value.startup_ms, bounds.value.minimum_ms
    else:
        startup_ms = minimum_ms = 0.0
        label = invocation.execution_class
        classes = (label,) if label else tuple(
            name for name, work in (("cube", flops), ("vector", vector_ops)) if work > 0 and link_bytes <= 0
        )
        for die in dies:
            for name, timing in die.kernel_invocations:
                if name in classes:
                    startup_ms = max(startup_ms, timing.startup_ms)
                    minimum_ms = max(minimum_ms, timing.minimum_ms)
    return min(startup_ms, duration_ms), min(minimum_ms, duration_ms)


@dataclass(frozen=True, slots=True)
class _Communication:
    resources: Mapping[str, _TransportResource]
    wire_by_resource: Mapping[str, float]
    useful_ranks: tuple[int, ...]
    wire_bytes: Slot[float]

    @classmethod
    def from_wire(
        cls, /, *, resources: JsonTree = None, wire_by_resource: JsonTree = None,
        useful_bytes_by_rank: JsonTree = None, wire_bytes: JsonTree = None, **_other: JsonTree,
    ) -> _Communication:
        return cls(
            {} if resources is None or resources is JsonNull.NULL else _transport_resources(project_json(resources)),
            {k: _number(v) for k, v in _record(wire_by_resource).items()},
            tuple(int(rank) for rank in _record(useful_bytes_by_rank)), _optional_number(wire_bytes),
        )


@dataclass(frozen=True, slots=True)
class _OperatorRow:
    op: _ReportedOp
    duration_ms: Slot[float]
    occurrences: int
    replica: int
    physical_id: str
    program: str
    serviced: Mapping[str, float]
    communication: _Communication
    reference: _Work
    reference_fields: Mapping[str, float]
    joint: bool
    cohort: bool
    bounds: Slot[_InvocationBounds]
    pmu: Mapping[str, JsonTree]
    transport: _TransportReceipt | None

    @classmethod
    def from_wire(
        cls, /, *, operator: JsonTree, duration_ms: JsonTree = None, occurrences: JsonTree = 1,
        replica: JsonTree = 0, physical_id: JsonTree = "", program: JsonTree = "",
        serviced: JsonTree = None, communication: JsonTree = None, analytical_reference_work: JsonTree = None,
        joint_native_service: JsonTree = None, isolation_boundary: JsonTree = None, basis: JsonTree = None,
        pmu: JsonTree = None, transport_obligations: JsonTree = None, **_extra: JsonTree,
    ) -> _OperatorRow:
        count = _integer(occurrences)
        if isinstance(occurrences, bool) or count < 1:
            raise ValueError(f"operator_occurrences_must_be_positive:{occurrences}")
        if duration_ms is not None and (
            isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float))
            or not math.isfinite(duration_ms) or duration_ms < 0.0
        ):
            raise ValueError(f"operator_duration_must_be_nonnegative_finite:{duration_ms}")
        if operator is None or operator is JsonNull.NULL:
            raise ModelingError("efficiency_operator_must_be_mapping")
        reference = _record(analytical_reference_work)
        return cls(
            _ReportedOp.from_wire(**_record(operator)), _optional_number(duration_ms), count, _integer(replica),
            _wire_text(physical_id), _wire_text(program), {k: _number(v) for k, v in _record(serviced).items()},
            _Communication.from_wire(**_record(communication)), _Work.from_wire(**reference),
            {k: _number(v) for k, v in reference.items()},
            joint_native_service is not JsonNull.NULL and bool(joint_native_service),
            isolation_boundary == "complete_collective_cohort", _invocation_bounds(**_record(basis)),
            _record(pmu), _decode_transport(_record(transport_obligations)) if transport_obligations is not None else None,
        )


def legacy_service_regime_diagnostics(case: CaseSpec | _WireRecord) -> dict[str, JsonTree] | None:
    """Expose archived service-regime rules as diagnostic-only, never as production price."""
    parsed = parse_case(case)
    rules = list(_service_regimes(parsed))
    if not rules:
        return None
    return {"production_prediction": False, "scaled": False,
            "source": "runtime.kernels.service_regimes",
            "rules": deepcopy(rules)}


def _operator_comm_groups(
    topology: Topology,
    op: _ReportedOp,
    replica: int,
) -> tuple[tuple[int, ...], ...]:
    from ..sharding.ports_projection import resolve_transport_rank_groups_logical

    node = op.logical()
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
    op: _ReportedOp,
    hw: _StagePeaks,
    *,
    replica: int = DEFAULT_REPLICA,
) -> float:
    """Physical per-rank link peak for this operator's declared group axis."""
    links = parsed.machine.links
    if not links:
        return hw.link_peak_bytes_per_s
    axis = op.fields.sharding.group_axis.value.value if op.fields.sharding.group_axis.present else "tp"
    family = (op.fields.collective or op.family).strip().lower()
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
    comm_info: _Communication,
) -> tuple[float, float, str, dict[str, float]] | None:
    wire = {name: item.wire_bytes for name, item in comm_info.resources.items() if item.wire_bytes > 0.0}
    capacity = {name: item.peak for name, item in comm_info.resources.items() if item.peak > 0.0}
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


def _infer_transport_resource_kind(res_name: str, raw: str) -> str:
    raw = raw.strip()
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


def _wire_float(value: JsonTree, default: float = 0.0) -> float:
    if value is None or value is JsonNull.NULL:
        return default
    return _number(value)


def _wire_text(value: JsonTree, default: str = "") -> str:
    return default if value is None or value is JsonNull.NULL else str(value)


@dataclass(frozen=True, slots=True)
class _TransportResource:
    name: str
    kind: str
    wire_bytes: float
    capacity: float
    peak: float
    service_ms: Slot[float]
    source: Slot[int]

    @classmethod
    def from_wire(
        cls, name: str, /, *, kind: JsonTree = "", wire_bytes: JsonTree = None, bytes: JsonTree = 0.0,
        physical_capacity_bytes_per_ms: JsonTree = None, physical_rate_bps: JsonTree = None,
        peak_bytes_per_ms: JsonTree = None, capacity_bytes_per_ms: JsonTree = None, rate_bps: JsonTree = None,
        service_ms: JsonTree = None, resource: JsonTree = None, source_rank: JsonTree = None, **_other: JsonTree,
    ) -> _TransportResource:
        # Physical service is independent of the replay's calibrated rate. The
        # archived bps and current bytes/ms encodings have different units.
        peak = _wire_float(peak_bytes_per_ms)
        rates = (
            _wire_float(physical_capacity_bytes_per_ms), _wire_float(physical_rate_bps) / _MS_PER_S,
            peak, _wire_float(capacity_bytes_per_ms), _wire_float(rate_bps) / _MS_PER_S,
        )
        capacity = next((rate for rate in rates if rate > 0.0), 0.0)
        if isinstance(source_rank, bool):
            raise ModelingError("transport_source_rank_invalid")
        source = EMPTY_SLOT if source_rank is None or source_rank is JsonNull.NULL else Slot.of(_integer(source_rank))
        label = name if name else _wire_text(resource)
        amount = _wire_float(bytes if wire_bytes is None or wire_bytes is JsonNull.NULL else wire_bytes)
        service = EMPTY_SLOT if service_ms is None or service_ms is JsonNull.NULL else Slot.of(_number(service_ms))
        if amount < 0.0 or (service.present and service.value < 0.0):
            raise ModelingError(f"transport_resource_negative:{label}")
        return cls(label, _infer_transport_resource_kind(label, _wire_text(kind)), amount, capacity, peak, service, source)

    def duration(self) -> float:
        if self.wire_bytes == 0.0:
            return 0.0
        if self.capacity > 0.0:
            result = self.wire_bytes / self.capacity
        elif self.service_ms.present:
            result = self.service_ms.value
        else:
            raise ModelingError(f"transport_resource_capacity_required:{self.name}")
        if not math.isfinite(result):
            raise ModelingError(f"transport_resource_service_nonfinite:{self.name}")
        return result


def _transport_resources(raw: JsonValue) -> dict[str, _TransportResource]:
    return {
        name: _TransportResource.from_wire(name, **wire_mapping(item, "transport_resource_invalid"))
        for name, item in wire_mapping(raw, "transport_resources_invalid").items()
    }


def _single_cut_wire_bytes(resources: Mapping[str, _TransportResource]) -> float:
    """Use one physical cut when the receipt predates total_wire_bytes."""
    by_kind: dict[str, list[float]] = {}
    for item in resources.values():
        if item.wire_bytes > 0.0:
            by_kind.setdefault(item.kind, []).append(item.wire_bytes)
    return next((math.fsum(by_kind[kind]) for kind in _SINGLE_WIRE_CUT_PREFERENCE if kind in by_kind), 0.0)


def _ordered_groups(
    groups: JsonTree, group: JsonTree, participants: JsonTree, ranks: JsonTree,
) -> tuple[tuple[int, ...], ...]:
    """Preserve rank order within each communicator while deduplicating group views."""
    normalized: set[tuple[int, ...]] = {tuple({_integer(rank): None for rank in _array(raw)}) for raw in _array(groups)}
    normalized.discard(())
    if not normalized:
        for declared in (group, participants, ranks):
            members = _array(declared)
            if members:
                return (tuple({_integer(member): None for member in members}),)

    def order(group_ranks: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
        return min(group_ranks), group_ranks

    return tuple(sorted(normalized, key=order))


@dataclass(frozen=True, slots=True)
class _TransportReceipt:
    resources: Slot[Mapping[str, _TransportResource]]
    demands: Slot[tuple[_TransportResource, ...]]
    wire_bytes: Slot[float]
    bound_ms: Slot[float]
    dominant: Slot[str]
    invocation_id: str
    op_id: str
    communicator_id: str
    coset_id: str
    groups: tuple[tuple[int, ...], ...]

    @classmethod
    def from_wire(
        cls, outer_id: str, /, *, resources: JsonValue = JsonNull.NULL, source_resource_demands: JsonValue = JsonNull.NULL,
        total_wire_bytes: JsonTree = None, wire_bytes: JsonTree = None, bound_ms: JsonTree = None,
        max_resource_service_ms: JsonTree = None, dominant_resource: JsonTree = None,
        invocation_id: JsonTree = None, op_id: JsonTree = None, communicator_id: JsonTree = None,
        coset_id: JsonTree = None, groups: JsonTree = None, group: JsonTree = None,
        participants: JsonTree = None, ranks: JsonTree = None, **_other: JsonTree,
    ) -> _TransportReceipt:
        raw_wire = wire_bytes if total_wire_bytes is None or total_wire_bytes is JsonNull.NULL else total_wire_bytes
        raw_bound = max_resource_service_ms if bound_ms is None or bound_ms is JsonNull.NULL else bound_ms
        demands: Slot[tuple[_TransportResource, ...]] = EMPTY_SLOT
        if not is_wire_null(source_resource_demands):
            demands = Slot.of(tuple(
                _TransportResource.from_wire("", **wire_mapping(entry, "transport_demand_invalid"))
                for entry in wire_array(source_resource_demands, "transport_demands_invalid")
            ))
        return cls(
            EMPTY_SLOT if is_wire_null(resources) else Slot.of(_transport_resources(resources)),
            demands,
            EMPTY_SLOT if raw_wire is None or raw_wire is JsonNull.NULL else Slot.of(_number(raw_wire)),
            EMPTY_SLOT if raw_bound is None or raw_bound is JsonNull.NULL else Slot.of(_number(raw_bound)),
            EMPTY_SLOT if dominant_resource is None or dominant_resource is JsonNull.NULL else Slot.of(str(dominant_resource)),
            _wire_text(invocation_id, outer_id).strip(), _wire_text(op_id).strip(),
            _wire_text(communicator_id), _wire_text(coset_id), _ordered_groups(groups, group, participants, ranks),
        )

    def invocation_key(self, occ: OpOccurrence, reshard: ReshardAction | None) -> _InvocationKey:
        if self.invocation_id:
            return self.invocation_id if self.op_id else f"{occ.op_id}|{self.invocation_id}"
        groups = self.groups
        if not groups and reshard is not None and reshard.group_ranks:
            groups = (tuple({int(rank): None for rank in reshard.group_ranks}),)
        return (str(occ.op_id), int(occ.stage), self.communicator_id, self.coset_id, groups)

    def service(self) -> _TransportService | None:
        if not self.resources.present:
            if not self.bound_ms.present:
                return None
            return (self.bound_ms.value, self.wire_bytes.value_or(0.0),
                    self.dominant.value if self.dominant.present else None, {})
        resources = self.resources.value
        wire = self.wire_bytes.value if self.wire_bytes.present else _single_cut_wire_bytes(resources)
        times = {name: resources[name].duration() for name in sorted(resources) if resources[name].wire_bytes > 0.0}
        if not times:
            return 0.0, wire, None, {}
        best = max(times, key=times.__getitem__)
        return times[best], wire, best, times


_BOUND_FIELDS = (
    "resources", "total_wire_bytes", "wire_bytes", "bound_ms", "max_resource_service_ms", "dominant_resource",
)
_RECEIPT_FIELDS = (
    *_BOUND_FIELDS, "source_resource_demands", "invocation_id",
    "op_id", "groups", "group", "participants", "ranks", "communicator_id", "coset_id",
)


def _decode_transport(
    obligations: _ReceiptRecord | None, *, step: bool = False,
) -> _TransportReceipt | None:
    """Decode the published receipt, an obligations envelope, or a bare receipt at the ABI."""
    if obligations is None:
        return None
    # The occurrence bound depends only on the physical cut. Source views
    # and invocation identity are needed when merging a complete step.
    fields = _RECEIPT_FIELDS if step else _BOUND_FIELDS
    for field in ("receipt", "obligations"):
        if field in obligations and obligations[field] is not None and obligations[field] is not JsonNull.NULL:
            inner = wire_mapping(project_json(obligations[field]), "transport_receipt_invalid")
            outer_id = _wire_text(project_json(obligations["invocation_id"])) if "invocation_id" in obligations else ""
            return _TransportReceipt.from_wire(outer_id, **{k: inner[k] for k in fields if k in inner})
    return _TransportReceipt.from_wire("", **{
        key: project_json(obligations[key]) for key in fields if key in obligations
    })


def _step_receipt(value: JsonTree) -> _WireRecord:
    if isinstance(value, FrozenJsonMapping):
        return value
    return wire_mapping(project_json(value), "transport_obligation_invalid")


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
    if not step_obs:
        return None
    if _has_occurrence(step_obs, occ):
        return _step_receipt(step_obs[occ])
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
        if cand in step_obs:
            return _step_receipt(step_obs[cand])
    return None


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


def _parse_compute_precision(raw: str) -> ComputePrecision:
    match raw:
        case "bf16" | "fp16" | "fp32" | "hf32" | "int8" | "int4" | "fp8_e4m3" | "fp8_e5m2" | "hifloat8" | "mxfp8" | "mxfp4" | "fp4_e2m1":
            return raw
        case _:
            raise ModelingError(f"efficiency_matrix_precision_unsupported:{raw}")


def _logical_node_from_input(op: _WireRecord | _PurePeakOp | None) -> LogicalOpNode | None:
    """Resolve pure SSA ``LogicalOpNode`` for transport projection."""
    if op is None or isinstance(op, LogicalOpNode):
        return op
    if isinstance(op, PhysicalKernelOp):
        return _logical_from_physical(op)
    return _ReportedOp.from_wire(**op).logical()


def occurrence_transport_bound_ms(
    obligations: _ReceiptRecord | None = None,
    *,
    parsed: CaseSpec | None = None,
    op: _WireRecord | _PurePeakOp | None = None,
    replica: int = DEFAULT_REPLICA,
    resource_rates: Mapping[str, float] | None = None,
) -> tuple[float, float, str | None, dict[str, float]] | None:
    """Resolve exact per-occurrence directed transport service lower bound (ms)."""
    target = _logical_node_from_input(op)
    topology = Topology(parsed.machine, parsed.runtime.parallel) if parsed and target else None
    _, service = _resolve_occurrence_transport(target, _decode_transport(obligations), topology, replica)
    return service


def _logical_missing_transport(node: LogicalOpNode, replica: int) -> None:
    if _node_wire_bytes(node) > 0.0 and _node_family_name(node) != "barrier":
        raise ModelingError(f"transport_obligation_missing:r{replica}:{node.op_id}")


def _resolve_occurrence_transport(
    target: LogicalOpNode | None, receipt: _TransportReceipt | None, topology: Topology | None, replica: int,
    *, step: bool = False,
) -> tuple[_TransportReceipt | None, _TransportService | None]:
    from ..collectives.directed_obligations import resolve_directed_transport_obligation_logical

    resolved = receipt.service() if receipt is not None else None
    if resolved is None and target is not None and topology is not None:
        projection = resolve_directed_transport_obligation_logical(target, topology=topology, replica=replica)
        receipt = _decode_transport(projection["receipt"], step=step) if projection is not None else None
        resolved = receipt.service() if receipt is not None else None
    if resolved is None and target is not None:
        _logical_missing_transport(target, replica)
    return receipt, resolved


class DirectedTransportService:
    """Project directed service for one step, reusing its physical EP plans."""

    def __init__(self, topology: Slot[Topology]) -> None:
        self.topology = topology
        self._ep_projections: dict[tuple[Hashable, ...], DirectedTransportProjection] = {}

    def bound_ms(self, op: _PurePeakOp, replica: int) -> Slot[float]:
        from ..collectives.directed_obligations import (
            resolve_directed_transport_obligation_logical,
            single_ep_cut_ms,
        )

        node = _logical_node_from_input(op)
        if node is None:
            return EMPTY_SLOT
        family = _node_family_name(node)
        if self.topology.present:
            cut = single_ep_cut_ms(node, self.topology.value, replica)
            if cut.present:
                return cut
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
    per_inv_src_res: Mapping[tuple[_InvocationKey, int, str], _TransportResource],
    legacy_inv_res_max: Mapping[tuple[_InvocationKey, str], float],
    invs_with_source_demands: set[_InvocationKey],
) -> dict[str, float]:
    """Sum distinct ``(invocation, source_rank)`` bytes per resource before dividing by capacity."""
    res_cap_wires: dict[str, dict[float, list[float]]] = {}
    res_uncapped_ms: dict[str, list[float]] = {}
    for (_, _, res_name), entry in per_inv_src_res.items():
        if entry.capacity > 0.0:
            res_cap_wires.setdefault(res_name, {}).setdefault(entry.capacity, []).append(entry.wire_bytes)
        else:
            res_uncapped_ms.setdefault(res_name, []).append(entry.duration())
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
    per_inv_src_res: dict[tuple[_InvocationKey, int, str], _TransportResource],
    inv_key: _InvocationKey, demands: Sequence[_TransportResource],
) -> None:
    """Union repeated source views without summing the same transmission twice."""
    for entry in demands:
        if not entry.source.present or not entry.name:
            raise ModelingError("transport_source_resource_identity_required")
        if entry.wire_bytes <= 0.0:
            continue
        src_key = (inv_key, entry.source.value, entry.name)
        previous = per_inv_src_res.get(src_key)
        if previous is not None and previous.capacity != entry.capacity:
            raise ModelingError(f"transport_source_capacity_mismatch:{entry.name}:{entry.source.value}")
        if previous is None or previous.wire_bytes < entry.wire_bytes:
            per_inv_src_res[src_key] = entry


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
    per_inv_src_res: dict[tuple[_InvocationKey, int, str], _TransportResource] = {}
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
        target = _logical_node_from_input(raw_op) if raw_ob is None and raw_op is not None else None
        if raw_ob is None and target is not None and eff_case is not None and topo is None:
            topo = Topology(eff_case.machine, eff_case.runtime.parallel)
        receipt, resolved = _resolve_occurrence_transport(
            target, _decode_transport(raw_ob, step=True), topo, int(occ.replica), step=True,
        )
        if resolved is None:
            occ_bound_ms[occ] = row.transport_bound_ms.value if row.transport_bound_ms.status == "present" else 0.0
            continue
        bound_ms, _, _, svc_by_res = resolved
        occ_bound_ms[occ] = float(bound_ms)
        if receipt is None:
            raise ModelingError("transport_service_without_receipt")
        inv_key = receipt.invocation_key(occ, row.reshard_action.value if row.reshard_action.present else None)
        if receipt.demands.present:
            invs_with_source_demands.add(inv_key)
            _merge_source_resource_demands(per_inv_src_res, inv_key, receipt.demands.value)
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
    serviced: Mapping[str, float],
    comm_info: _Communication,
    parsed: CaseSpec,
    *,
    resource_rates: Mapping[str, float] | None = None,
) -> tuple[float, float, str, dict[str, float]] | None:
    """Exact physical link service from executed Engine ``serviced`` entries."""
    entries: dict[str, tuple[float, str, str, bool]] = {}
    for raw_name, raw_val in serviced.items():
        amount = raw_val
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
    comm_res = comm_info.resources
    pair_rates: dict[str, float] = {}
    for res_name, entry in comm_res.items():
        if entry.peak > 0.0 and ":pair" in res_name:
            pair_rates.setdefault(res_name.split(":pair", 1)[0], entry.peak)
    topology_by_namespace: dict[str, Topology] = {}
    best_ms, best_name, wire_total = -1.0, "", 0.0
    service_by_res: dict[str, float] = {}
    for name in sorted(entries):
        amount, ns, bare, is_ub_inj = entries[name]
        if bare.startswith("sdma_flow:"):
            service_ms = amount
        else:
            cap = LookupResult.find(resource_rates, name).value_or(0.0) if resource_rates is not None else 0.0
            if cap <= 0.0 and name in comm_res:
                cap = comm_res[name].peak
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
    serviced: Mapping[str, float],
    dies: Sequence[Device],
    parsed: CaseSpec,
    *,
    resource_rates: Mapping[str, float] | None = None,
) -> float:
    """Max executed service (ms) over non-HBM, non-cube, non-vector, non-link device resources."""
    rates_list = [dict(d.rates) for d in dies]
    best = 0.0
    for raw_name, raw_val in serviced.items():
        amount = raw_val
        if amount <= 0.0:
            continue
        name = str(raw_name)
        if name.startswith(_NON_OTHER_SERVICED_PREFIXES) or _split_link_namespace(name) is not None:
            continue
        if name.startswith("ub_inj:") or ":ub_inj:" in name:
            continue
        rate_per_ms = LookupResult.find(resource_rates, name).value_or(0.0) if resource_rates is not None else 0.0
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
    serviced: Mapping[str, float],
    dies: Sequence[Device],
    hbm_peak_bytes_per_s: float,
    *,
    resource_rates: Mapping[str, float] | None = None,
) -> float:
    rates_list = [dict(d.rates) for d in dies]
    best = 0.0
    for raw_name, raw_val in serviced.items():
        amount = raw_val
        if amount <= 0.0:
            continue
        name = str(raw_name)
        if not name.startswith(("memory@", "gm_hbm")):
            continue
        rate_per_ms = LookupResult.find(resource_rates, name).value_or(0.0) if resource_rates is not None else 0.0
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


def _op_native_call_id(op: _ReportedOp) -> str:
    node = op.logical()
    if node is None:
        return ""
    mflops = tuple((_parse_compute_precision(key), value) for key, value in op.matrix_flops.items())
    low = node.execution.lowering
    recipe = op.recipe.strip()
    if recipe or mflops:
        low = replace(
            low,
            implementation=Slot.of(recipe) if recipe else low.implementation,
            resource_work=Slot.of(ResourceWorkTerms(aic_flops=mflops)) if mflops else low.resource_work,
        )
    is_strided = op.layout.strip().lower() == "strided"
    node = replace(
        node,
        execution=replace(node.execution, lowering=low),
        logical_attrs=LogicalOpAttributes(view=Slot.of(True)) if is_strided else node.logical_attrs,
        source_boundary=op.source_boundary,
    )
    binding = project_native_call(node)
    return str(binding.call_id) if binding is not None else ""


def _is_cohort_priced_collective(
    row: _OperatorRow, parsed: CaseSpec,
) -> bool:
    """True when this operator row already pools two or more replicas."""
    p = parsed.runtime.parallel
    if p.dp <= 1:
        return False
    if row.cohort:
        return True
    useful_ranks = row.communication.useful_ranks
    if len(useful_ranks) <= 1:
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
    pmu_data: Mapping[str, JsonTree], t_cube_ideal_ms: float, t_vec_ideal_ms: float,
    duration_ms: float, fixed_ms: float, denom_comp: float,
) -> float | None:
    if any(k in pmu_data for k in ("aic_mac_time_us", "aiv_vec_time_us", "compute_span_us")):
        t_c, t_v = t_cube_ideal_ms, t_vec_ideal_ms
        if "aic_mac_time_us" in pmu_data:
            t_c = _number(pmu_data["aic_mac_time_us"]) / _MS_PER_S
        if "aiv_vec_time_us" in pmu_data:
            t_v = _number(pmu_data["aiv_vec_time_us"]) / _MS_PER_S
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
    comm_info: _Communication,
    serviced: Mapping[str, float],
    die_count: int,
    has_joint_native_service: bool,
) -> float:
    """Resolve serviced link bytes on a per-rank basis when the receipt supports it."""
    comm_wire = comm_info.wire_by_resource
    comm_res = comm_info.resources
    if has_joint_native_service:
        return 0.0
    if comm_wire:
        pair_sources = {
            str(key).split(":pair", 1)[0] for key in comm_wire if ":pair" in str(key)
        }
        rank_div = max(1, len(comm_info.useful_ranks) or len(pair_sources))
        return sum(comm_wire.values()) / rank_div
    if comm_info.wire_bytes.present:
        is_per_port = any(":tx:port" in key or ":rx:port" in key for key in comm_res)
        rank_div = (
            max(1, len(comm_info.useful_ranks) or die_count)
            if is_per_port else 1
        )
        return comm_info.wire_bytes.value / rank_div

    non_link_prefixes = (
        "memory@", "vector@", "matrix@", "mte", "fixpipe@", "l2@", "ub", "reg_",
        "sreg_", "vreg_", "scalar_", "vbitsort", "host", "scheduler@",
        "native_call_service", "sdma_flow:",
    )
    link_items = {
        key: value for key, value in serviced.items()
        if not key.startswith(non_link_prefixes)
        and not key.endswith(":switch_plane")
        and ":sdma_flow:" not in key
    }
    tx_items = [value for key, value in link_items.items() if ":tx:port" in key]
    return sum(tx_items) / max(1, die_count) if tx_items else sum(link_items.values())


@dataclass(frozen=True, slots=True)
class _PricedExecution:
    native_call_id: str
    dominant_link_resource: str | None
    link_service_by_resource: Mapping[str, float]
    is_cross_replica_collective: bool
    structure_block: str
    analytical_reference_work: Mapping[str, float]
    logical_link_bytes: float
    t_other_non_hbm_ms: float
    t_cube_exec_ms: float | None
    t_vec_exec_ms: float | None
    t_hbm_exec_ms: float | None
    t_link_exec_ms: float | None

    def to_wire(self) -> dict[str, JsonTree]:
        return {
            "native_call_id": self.native_call_id, "dominant_link_resource": self.dominant_link_resource,
            "link_service_by_resource": self.link_service_by_resource,
            "is_cross_replica_collective": self.is_cross_replica_collective,
            "structure_block": self.structure_block,
            "analytical_reference_work": self.analytical_reference_work,
            "logical_link_bytes": self.logical_link_bytes, "t_other_non_hbm_ms": self.t_other_non_hbm_ms,
            "t_cube_exec_ms": self.t_cube_exec_ms, "t_vec_exec_ms": self.t_vec_exec_ms,
            "t_hbm_exec_ms": self.t_hbm_exec_ms, "t_link_exec_ms": self.t_link_exec_ms,
        }


@dataclass(frozen=True, slots=True)
class _OriginExecution:
    rank: int
    start_ms: float
    exposed_ms: float
    hbm_read_bytes: int
    hbm_write_bytes: int
    l2_hit_bytes: int
    bound_type: str

    def to_wire(self) -> dict[str, JsonTree]:
        return {
            "rank": self.rank, "start_ms": self.start_ms, "exposed_ms": self.exposed_ms,
            "hbm_read_bytes": self.hbm_read_bytes, "hbm_write_bytes": self.hbm_write_bytes,
            "l2_hit_bytes": self.l2_hit_bytes, "bound_type": self.bound_type,
        }


@dataclass(frozen=True, slots=True)
class _OperatorMetrics:
    """One operator measurement shared by receipt and declared-service analyses."""

    physical_id: str
    op_id: str
    family: str
    recipe: str
    replica: int
    program: str
    phase: str
    stage: int
    layer: int
    dtype: str
    local_shape: tuple[int, ...]
    occurrences: int
    duration_ms: float
    total_ms: float
    fixed_ms: float
    minimum_ms: float
    work_basis: str
    flops: float
    matrix_flops: Mapping[str, float]
    vector_ops: float
    hbm_bytes: float
    mte1_bytes: float
    mte2_bytes: float
    mte3_bytes: float
    link_bytes: float
    t_cube_ideal_ms: float
    t_vec_ideal_ms: float
    t_hbm_ideal_ms: float
    t_link_ideal_ms: float
    roofline_ideal_ms: float
    cube_mfu: float | None
    vec_mfu: float | None
    mbu: float | None
    link_util: float | None
    roofline_efficiency: float
    operator_kind: str
    dominant_bound: str
    cv_dominant_bound: str | None
    cv_roofline_efficiency: float | None
    cv_compute_share_ratio: float | None
    cv_overlap_ratio: float | None
    details: _PricedExecution | _OriginExecution

    def to_wire(self) -> dict[str, JsonTree]:
        return {
            "physical_id": self.physical_id, "op_id": self.op_id, "family": self.family, "recipe": self.recipe,
            "replica": self.replica, "program": self.program, "phase": self.phase, "stage": self.stage,
            "layer": self.layer, "dtype": self.dtype, "local_shape": self.local_shape,
            "occurrences": self.occurrences, "duration_ms": self.duration_ms, "total_ms": self.total_ms,
            "fixed_ms": self.fixed_ms, "minimum_ms": self.minimum_ms, "work_basis": self.work_basis,
            "flops": self.flops, "matrix_flops": self.matrix_flops, "vector_ops": self.vector_ops,
            "hbm_bytes": self.hbm_bytes, "mte1_bytes": self.mte1_bytes, "mte2_bytes": self.mte2_bytes,
            "mte3_bytes": self.mte3_bytes, "link_bytes": self.link_bytes,
            "t_cube_ideal_ms": self.t_cube_ideal_ms, "t_vec_ideal_ms": self.t_vec_ideal_ms,
            "t_hbm_ideal_ms": self.t_hbm_ideal_ms, "t_link_ideal_ms": self.t_link_ideal_ms,
            "roofline_ideal_ms": self.roofline_ideal_ms, "cube_mfu": self.cube_mfu, "vec_mfu": self.vec_mfu,
            "mbu": self.mbu, "link_util": self.link_util, "roofline_efficiency": self.roofline_efficiency,
            "operator_kind": self.operator_kind, "dominant_bound": self.dominant_bound,
            "cv_dominant_bound": self.cv_dominant_bound, "cv_roofline_efficiency": self.cv_roofline_efficiency,
            "cv_compute_share_ratio": self.cv_compute_share_ratio, "cv_overlap_ratio": self.cv_overlap_ratio,
            **self.details.to_wire(),
        }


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
    parsed = parse_case(case)
    decoded = _OperatorRow.from_wire(**row)
    hw = _StagePeaks.from_wire(**peaks) if peaks is not None else _stage_peaks(parsed, decoded.op.stage, decoded.replica)
    if transport_obligations is not None:
        decoded = replace(decoded, transport=_decode_transport(transport_obligations))
    return _analyze_operator(decoded, parsed, hw, observed_duration_ms, pmu, resource_rates).to_wire()


def _analyze_operator(
    row: _OperatorRow, parsed: CaseSpec, hw: _StagePeaks, observed_duration_ms: float | None,
    pmu: Mapping[str, float] | None, resource_rates: Mapping[str, float] | None,
) -> _OperatorMetrics:
    op, count = row.op, row.occurrences
    raw_dur = observed_duration_ms if observed_duration_ms is not None else row.duration_ms.value
    if isinstance(raw_dur, bool) or not math.isfinite(raw_dur) or raw_dur < 0.0:
        raise ValueError(f"operator_duration_must_be_nonnegative_finite:{raw_dur}")
    duration_ms, stage, replica = float(raw_dur), op.stage, row.replica
    dies, ref_work, has_jn = hw.dies, row.reference, row.joint
    res_work, serviced, comm_info = op.fields.work, row.serviced, row.communication

    def service(prefix: str) -> float:
        return 0.0 if has_jn else sum(amount for key, amount in serviced.items() if key.startswith(prefix))

    serv_link = _serviced_link_bytes(comm_info, serviced, len(dies), has_jn)
    matrix_flops = op.matrix_flops
    flops = max(op.work.cube + res_work.cube, sum(matrix_flops.values()), ref_work.cube)
    dtype = (op.dtype or hw.default_dtype or parsed.model.compute_dtype).strip()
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
            t_cube_ideal_ms = sum((fl / hw.cube_peak(dt)) * _MS_PER_S for dt, fl in matrix_flops.items())
    else:
        t_cube_ideal_ms = (flops / hw.cube_peak(dtype)) * _MS_PER_S if flops > 0 else 0.0
    vector_ops = max(op.work.vector + res_work.vector, service("vector@"), ref_work.vector)
    hbm_bytes = max(op.work.hbm + res_work.hbm, service("memory@"), ref_work.hbm)
    mte1_bytes = max(op.work.mte1 + res_work.mte1, service("mte1@"), ref_work.mte1)
    mte2_bytes = max(op.work.mte2 + res_work.mte2, service("mte2"), ref_work.mte2)
    mte3_bytes = max(op.work.mte3 + res_work.mte3, service("mte3@"), ref_work.mte3)
    if vector_ops > 0 and hw.vector_peak_ops_per_s <= 0:
        raise ModelingError("efficiency_vector_peak_required")
    if hbm_bytes > 0 and hw.hbm_peak_bytes_per_s <= 0:
        raise ModelingError("efficiency_hbm_peak_required")
    t_vec_ideal_ms = (vector_ops / hw.vector_peak_ops_per_s) * _MS_PER_S if vector_ops > 0 else 0.0
    t_hbm_ideal_ms = (hbm_bytes / hw.hbm_peak_bytes_per_s) * _MS_PER_S if hbm_bytes > 0 else 0.0
    logical_link_bytes = max(op.work.link + res_work.link, ref_work.link)
    serviced_link = _serviced_link_service(serviced, comm_info, parsed, resource_rates=resource_rates) if not has_jn else None
    physical_link = _physical_link_service_with_owner(comm_info)
    directed_link: _TransportService | None = None
    if serviced_link is None and physical_link is None:
        target = op.logical()
        topology = Topology(parsed.machine, parsed.runtime.parallel) if target is not None else None
        _, directed_link = _resolve_occurrence_transport(target, row.transport, topology, replica)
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
        _serviced_hbm_exec_ms(serviced, dies, hw.hbm_peak_bytes_per_s, resource_rates=resource_rates)
        if has_device_serviced else None
    )
    matrix_vals = [v for k, v in serviced.items() if k.startswith("matrix@") and v > 0.0] if has_device_serviced else []
    t_cube_exec_ms = max(matrix_vals) if matrix_vals else None
    vec_vals = [v for k, v in serviced.items() if k.startswith("vector@") and v > 0.0] if has_device_serviced else []
    t_vec_exec_ms = (max(vec_vals) / (hw.vector_peak_ops_per_s / _MS_PER_S)) if (vec_vals and hw.vector_peak_ops_per_s > 0.0) else None
    t_link_exec_ms = serviced_link[0] if serviced_link is not None else None

    total_ms, safe_t = duration_ms * count, max(duration_ms, 1e-12)
    operator_kind: Literal["cv_fused", "cube", "vector", "communication", "memory_only"] = "cv_fused" if (flops > 0 and vector_ops > 0) else "cube" if flops > 0 else "vector" if vector_ops > 0 else "communication" if link_bytes > 0 else "memory_only"
    fixed_ms, minimum_ms = _operator_invocation_bounds(op, row.bounds, parsed, dies, duration_ms, flops, vector_ops, link_bytes)
    roofline_ideal_ms, launch_thresh = max(t_hbm_ideal_ms, t_cube_ideal_ms, t_vec_ideal_ms, t_link_ideal_ms), max(fixed_ms, minimum_ms, _LAUNCH_DIAGNOSTIC_MIN_THRESHOLD_MS)
    pipe_ideals = {"memory_bound": t_hbm_ideal_ms, "cube_bound": t_cube_ideal_ms, "vector_bound": t_vec_ideal_ms, "link_bound": t_link_ideal_ms}
    dominant_bound = "launch_bound" if (roofline_ideal_ms == 0.0 or (roofline_ideal_ms < launch_thresh and duration_ms <= max(_LAUNCH_DIAGNOSTIC_SHORT_DURATION_MS, _LAUNCH_DIAGNOSTIC_DURATION_FACTOR * launch_thresh) and roofline_ideal_ms / safe_t < _LAUNCH_DIAGNOSTIC_MAX_WORK_SHARE)) else max(pipe_ideals, key=pipe_ideals.__getitem__)
    cv_dominant_bound = cv_roofline_efficiency = cv_compute_share_ratio = cv_overlap_ratio = None
    roofline_efficiency = roofline_ideal_ms / max(duration_ms - fixed_ms, 1e-9) if roofline_ideal_ms > 0 else 0.0
    if operator_kind == "cv_fused":
        cv_dominant_bound, cv_roofline_efficiency, denom_comp = f"cv_{dominant_bound}", roofline_efficiency, t_cube_ideal_ms + t_vec_ideal_ms
        cv_compute_share_ratio = (t_vec_ideal_ms / denom_comp) if denom_comp > 0 else 0.5
        pmu_data = pmu if pmu is not None else row.pmu
        cv_overlap_ratio = _cv_overlap(
            pmu_data, t_cube_ideal_ms, t_vec_ideal_ms, duration_ms, fixed_ms, denom_comp,
        )
    return _OperatorMetrics(
        row.physical_id, op.op_id, op.family, op.recipe, replica=replica, program=row.program, phase=op.phase,
        stage=stage, layer=op.layer, dtype=dtype, local_shape=op.local_shape, occurrences=count,
        duration_ms=duration_ms, total_ms=total_ms, fixed_ms=fixed_ms, minimum_ms=minimum_ms,
        work_basis="analytical_reference" if has_jn else "executed_service", flops=flops,
        matrix_flops=matrix_flops, vector_ops=vector_ops, hbm_bytes=hbm_bytes, mte1_bytes=mte1_bytes,
        mte2_bytes=mte2_bytes, mte3_bytes=mte3_bytes, link_bytes=link_bytes, t_cube_ideal_ms=t_cube_ideal_ms,
        t_vec_ideal_ms=t_vec_ideal_ms, t_hbm_ideal_ms=t_hbm_ideal_ms, t_link_ideal_ms=t_link_ideal_ms,
        roofline_ideal_ms=roofline_ideal_ms, cube_mfu=(t_cube_ideal_ms / safe_t) if flops > 0 else None,
        vec_mfu=(t_vec_ideal_ms / safe_t) if vector_ops > 0 else None,
        mbu=(t_hbm_ideal_ms / safe_t) if hbm_bytes > 0 else None,
        link_util=(t_link_ideal_ms / safe_t) if link_bytes > 0 else None,
        roofline_efficiency=roofline_efficiency, operator_kind=operator_kind, dominant_bound=dominant_bound,
        cv_dominant_bound=cv_dominant_bound, cv_roofline_efficiency=cv_roofline_efficiency,
        cv_compute_share_ratio=cv_compute_share_ratio, cv_overlap_ratio=cv_overlap_ratio,
        details=_PricedExecution(
            native_call_id=_op_native_call_id(op), dominant_link_resource=dominant_link_resource,
            link_service_by_resource=link_service_by_resource,
            is_cross_replica_collective=_is_cohort_priced_collective(row, parsed),
            structure_block=op.fields.structure_block, analytical_reference_work=row.reference_fields,
            logical_link_bytes=logical_link_bytes, t_other_non_hbm_ms=t_other_non_hbm_ms,
            t_cube_exec_ms=t_cube_exec_ms, t_vec_exec_ms=t_vec_exec_ms, t_hbm_exec_ms=t_hbm_exec_ms,
            t_link_exec_ms=t_link_exec_ms,
        ),
    )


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
