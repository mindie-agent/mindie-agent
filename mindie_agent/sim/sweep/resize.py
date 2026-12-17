# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Hardware resize and candidate enumeration for topology sweeps.

[Role] Project an existing hardware declaration onto a different die count
  while preserving declared link semantics, rates and user topology overrides,
  and enumerate structurally valid parallel shardings.
[Invariants] No generated channel is copied from an old materialization.
  Derived SKUs keep their base profile and restore their own identity. Raw
  user declarations are sanitized against the same link semantics that the
  backend materializer validates. The generated machine has exactly the
  requested die count.
[Timeouts & Locks]
  Pure in-memory arithmetic; no I/O, devices, locks or background work.
[Side-Effect Policy]
  Inputs are never mutated; every returned hardware record is newly built.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from enum import StrEnum
from typing import TypedDict

from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.ascend import (
    materialize as ascend_materialize,
)
from mindie_agent.sim.backends.ascend import (
    profiles as ascend_profiles,
)
from mindie_agent.sim.catalog.serialization import parse_model_spec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.resolve import modes
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware, transfer_channel_records
from mindie_agent.sim.schema.hardware_links import Link
from mindie_agent.sim.schema.json_wire import (
    JsonNull,
    JsonObject,
    JsonTree,
    JsonValue,
    is_wire_null,
    normalize_json_object,
    wire_integer,
    wire_mapping,
    wire_number_field,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.sweep.wire import SweepFields

GENERATED_CHANNELS = frozenset({"d2d_intra_4p", "d2d_intra_8p", "d2d_inter_pod"})
ACTIVE_GRAPH_CHANNELS = frozenset({
    "d2d_intra_package", "d2d_intra_node", "d2d_inter_node",
})
USER_CHANNEL_KEYS = frozenset({
    "effective_uni_bw_gbps", "calibrated_uni_bw_gbps", "derived_uni_bw_gbps",
    "uni_peak_bw_gbps", "peak_capacity_bytes_per_ms",
    "bw_utilization", "bw_ratio", "utilization",
    "latency_us", "alpha_us", "semantics",
    "transaction_bytes", "alignment_bytes", "protocol_overhead_bytes",
    "switch_hops", "switch_hop_latency_us", "switch_capacity_bytes_per_ms",
})
LINK_FRAMING_KEYS = (
    "transaction_bytes", "alignment_bytes", "protocol_overhead_bytes",
    "switch_hops", "switch_hop_latency_us", "switch_capacity_bytes_per_ms",
)
PRESERVED_TOPOLOGY_OVERRIDE_KEYS = (
    "intra_bw_4p_gbps", "intra_bw_8p_gbps", "superpod_size", "max_dies",
    "superpod_bw_gbps", "inter_pod_bw_gbps", "superpod_latency_us",
    "inter_pod_latency_us", "topology_preset",
)
TRANSFER_OVERRIDE_KEYS = (
    "transfer_channels", "inter_node_bw_gbps", "intra_node_bw_gbps",
    "inter_node_bw_bytes_per_s", "intra_node_bw_bytes_per_s",
    "intra_package_bw_gbps", "intra_package_bw_bytes_per_s",
    "inter_node_bw_util", "intra_node_bw_util", "intra_package_bw_util",
    "inter_node_latency_us", "intra_node_latency_us",
    "intra_package_latency_us",
)
BYTES_PER_MS_PER_GBPS = 1_000_000.0
DEFAULT_RANKS_PER_NODE = 8
A3_RANKS_PER_NODE = 16


class _LinkSemantics(StrEnum):
    SHARED = "shared"
    PER_PORT = "per_port"
    PER_PAIR = "per_pair"
    DIRECT = "direct"
    FULLY_CONNECTED = "fully_connected"
    MESH = "mesh"
    SWITCHED = "switched"
    NONE = "none"
    UNKNOWN = "unknown"
    EMPTY = ""

    @property
    def placeholder(self) -> bool:
        return self in {self.NONE, self.UNKNOWN, self.EMPTY}


class _PcpAttention(StrEnum):
    GQA = "gqa"
    MLA = "mla"
    KDA = "kda"
    GDN = "gdn"
    DSA = "dsa"
    SFA = "sfa"
    PAIRED_SFA = "paired_sfa"
    PROJECTION_ONLY = "projection_only"


PCP_ATTENTION_TYPES = frozenset(_PcpAttention)


def check_pos_int(name: str, value: JsonTree, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name}_must_be_int_ge_{minimum}:{value}")
    return int(value)


def check_pos_float(name: str, value: JsonTree) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or float(value) <= 0.0):
        raise ValueError(f"{name}_must_be_positive_float:{value}")
    return float(value)


def _divisors(value: int) -> list[int]:
    return [item for item in range(1, value + 1) if value % item == 0]


def attention_types(model: ModelSpec) -> set[str]:
    plans = model.layer_plans
    if plans:
        kinds = {
            str(plan.attention).strip().lower()
            for plan in plans if str(plan.attention).strip()
        }
        if kinds:
            return kinds
    facts = SweepFields(normalize_json_object(dict(model.catalog_facts)), "catalog_facts")
    declared = facts.section("attention_types")
    kinds = {kind.strip().lower() for kind, count in declared.items() if count}
    return kinds or {str(model.attention or _PcpAttention.GQA).strip().lower()}


def ep_layout_valid(spec: ParallelSpec) -> bool:
    if spec.ep > spec.ep_domain or spec.ep_domain % spec.ep != 0:
        return False
    if not spec.ep_spans_pcp:
        return not (spec.ep > 1 and spec.ep <= spec.tp
                    and spec.tp % spec.ep != 0)
    local_domain = spec.tp * spec.pcp
    if spec.ep <= local_domain and local_domain % spec.ep != 0:
        return False
    return not (spec.ep > local_domain and spec.ep % local_domain != 0)


class _ModelGeometry(TypedDict):
    num_heads: int
    num_kv_heads: int
    gqa_kv_heads: tuple[int, ...]
    has_mla: bool
    replicated_cache_dcp_disallowed: bool
    num_experts: int
    attention: str
    attention_types: set[str] | tuple[str, ...]
    layers: int
    mla_replicate: bool


def extract_model_geometry(
    case_or_model: CaseSpec | ModelSpec | Mapping[str, JsonTree | ModelSpec] | str,
) -> _ModelGeometry:
    if isinstance(case_or_model, str):
        from mindie_agent.sim.model_catalog import load_model
        return extract_model_geometry(load_model(case_or_model))
    if isinstance(case_or_model, CaseSpec):
        return extract_model_geometry(case_or_model.model)
    if isinstance(case_or_model, ModelSpec):
        plans = case_or_model.layer_plans
        gqa_kv_heads = tuple(sorted({
            int(p.num_kv_heads) for p in plans
            if str(p.attention).strip().lower() == _PcpAttention.GQA and int(p.num_kv_heads) > 0
        }))
        has_mla = any(str(p.attention).strip().lower() == _PcpAttention.MLA for p in plans)
        from mindie_agent.sim.catalog.context_parallel import is_v41_replicated_cache_model
        return {
            "num_heads": int(case_or_model.num_heads),
            "num_kv_heads": int(case_or_model.num_kv_heads
                               or case_or_model.num_heads),
            "gqa_kv_heads": gqa_kv_heads,
            "has_mla": has_mla,
            "replicated_cache_dcp_disallowed": is_v41_replicated_cache_model(case_or_model),
            "num_experts": int(case_or_model.num_experts),
            "attention": str(case_or_model.attention).strip().lower(),
            "attention_types": attention_types(case_or_model),
            "layers": int(case_or_model.layers),
            "mla_replicate": bool(case_or_model.cache_policy.mla_replicate),
        }
    if "model" in case_or_model:
        inner = case_or_model["model"]
        if isinstance(inner, (ModelSpec, str)):
            return extract_model_geometry(inner)
        raw_model = normalize_json_object(inner, path="model")
    else:
        raw_model = normalize_json_object(case_or_model, path="model")
    fields = SweepFields(raw_model, "model")
    meta = SweepFields(fields.section("metadata"), "model.metadata")
    mla_replicate = fields.flag("mla_replicate") or meta.flag("mla_replicate")
    minimal_keys = frozenset({
        "num_attention_heads", "num_heads", "num_key_value_heads", "num_kv_heads",
        "n_routed_experts", "num_experts", "num_hidden_layers", "layers",
        "mla_replicate", "replicated_cache_dcp_disallowed",
    })
    if raw_model and raw_model.keys() <= minimal_keys:
        def size(key: str, alias: str, error: str, default: JsonValue, *, minimum: int = 1) -> int:
            value = fields.declared(key if key in raw_model else alias).value_or(default)
            return _geometry_size(value, error, minimum=minimum)

        heads = size("num_heads", "num_attention_heads", "model.num_heads_required", JsonNull.NULL)
        kv_heads = size("num_kv_heads", "num_key_value_heads", "model.num_kv_heads_invalid", heads)
        return {
            "num_heads": heads, "num_kv_heads": kv_heads, "gqa_kv_heads": (kv_heads,),
            "has_mla": False, "replicated_cache_dcp_disallowed": fields.flag("replicated_cache_dcp_disallowed"),
            "num_experts": size("num_experts", "n_routed_experts", "model.num_experts_invalid", 0, minimum=0),
            "attention": _PcpAttention.GQA, "attention_types": (_PcpAttention.GQA,),
            "layers": size("layers", "num_hidden_layers", "model.layers_invalid", 1),
            "mla_replicate": mla_replicate,
        }
    info = extract_model_geometry(parse_model_spec(raw_model))
    info["mla_replicate"] = info["mla_replicate"] or mla_replicate
    return info


def _geometry_size(value: JsonValue, error: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool):
        raise ModelingError(error)
    size = wire_integer(value, error)
    if size < minimum:
        raise ModelingError(error)
    return size


def _valid_dcp_options(
    *, dp: int, tp: int, pcp: int, has_mla: bool, gqa_kv_heads: Sequence[int],
    allowed_dcps: set[int] | None,
    replicated_cache_dcp_disallowed: bool = False,
) -> list[int]:
    """Enumerate valid 3-axis DCP degrees for one ``(dp, tp, pcp)`` tuple."""
    from mindie_agent.sim.schema.parallel import factor_dcp_axes

    if replicated_cache_dcp_disallowed:
        return [1] if (allowed_dcps is None or 1 in allowed_dcps) else []
    kv_reps = tuple(
        (tp // kv if (tp >= kv and tp % kv == 0) else 1)
        for kv in gqa_kv_heads
    )
    domain = dp * tp * pcp
    options: list[int] = []
    for dcp in _divisors(domain):
        if allowed_dcps is not None and dcp not in allowed_dcps:
            continue
        if dcp == 1:
            options.append(1)
            continue
        pcp_f, tp_g, dp_w = factor_dcp_axes(dcp, pcp=pcp, tp=tp, dp=dp)
        if (pcp % pcp_f != 0 or tp % tp_g != 0 or dp % dp_w != 0
                or pcp_f * tp_g * dp_w != dcp):
            continue
        if not has_mla:
            if not kv_reps:
                continue
            valid_gqa = True
            max_layer_tp = 1
            for kv_rep in kv_reps:
                if tp_g <= 1:
                    ltp = 1
                elif kv_rep > 1 and tp_g <= kv_rep and kv_rep % tp_g == 0:
                    ltp = tp_g
                elif kv_rep == 1:
                    ltp = 1
                else:
                    valid_gqa = False
                    break
                if ltp > max_layer_tp:
                    max_layer_tp = ltp
            if not valid_gqa or pcp_f * max_layer_tp * dp_w < dcp:
                continue
        options.append(dcp)
    return options


def topology_context_eligible(case: CaseSpec, parallel: ParallelSpec) -> bool:
    """Filter context-parallel candidates that cannot enter the resolved graph."""
    from mindie_agent.sim.catalog.context_parallel import validate_dcp_codomain

    model = case.model
    has_gdn = any(plan.attention == _PcpAttention.GDN for plan in model.layer_plans)
    if parallel.pcp > 1 and has_gdn:
        return False
    if parallel.cp <= 1:
        return True
    if not validate_dcp_codomain(model, parallel, runtime=Slot.of(case.runtime))[0]:
        return False
    if parallel.cp > parallel.tp or model.engram.present:
        return False
    kinds = {plan.attention for plan in model.layer_plans}
    if _PcpAttention.GQA in kinds:
        return any(plan.attention == _PcpAttention.GQA and plan.num_kv_heads > 0
                   and parallel.tp % plan.num_kv_heads == 0
                   and parallel.cp <= parallel.tp // plan.num_kv_heads
                   for plan in model.layer_plans)
    return _PcpAttention.MLA in kinds


def enumerate_parallel_candidates(
    case_or_model: CaseSpec | ModelSpec | Mapping[str, JsonTree | ModelSpec] | str, *,
    num_devices: int,
    allow_dp: bool = True, allow_ep: bool = True,
    allow_pp: bool = False, allow_pcp: bool = False,
    allow_dcp: bool = False,
    candidate_tps: Sequence[int] | None = None,
    ep_candidates: Sequence[int] | None = None,
    pp_candidates: Sequence[int] | None = None,
    pcp_candidates: Sequence[int] | None = None,
    dcp_candidates: Sequence[int] | None = None,
) -> list[dict[str, int]]:
    """Deterministically generate valid parallel shardings."""
    devices = check_pos_int("num_devices", num_devices, minimum=1)
    geometry = extract_model_geometry(case_or_model)
    num_heads, kv_heads = geometry["num_heads"], geometry["num_kv_heads"]
    gqa_kv_heads = geometry["gqa_kv_heads"]
    has_mla = bool(geometry["has_mla"] or geometry["attention"] == _PcpAttention.MLA)
    experts = geometry["num_experts"]
    kinds = set(geometry["attention_types"])
    layers, mla_replicate = geometry["layers"], geometry["mla_replicate"]
    include_dcp = bool(allow_dcp or dcp_candidates is not None)
    all_divs = _divisors(devices)
    allowed_tps = ({check_pos_int("candidate_tp", item, minimum=1)
                    for item in candidate_tps}
                   if candidate_tps is not None else None)
    tps = ([item for item in all_divs if item in allowed_tps]
           if allowed_tps is not None else all_divs)
    allowed_eps = ({check_pos_int("ep_candidate", item, minimum=1)
                    for item in ep_candidates}
                   if ep_candidates is not None else None)
    allowed_pps = ({check_pos_int("pp_candidate", item, minimum=1)
                    for item in pp_candidates}
                   if pp_candidates is not None else None)
    allowed_pcps = ({check_pos_int("pcp_candidate", item, minimum=1)
                     for item in pcp_candidates}
                    if pcp_candidates is not None else None)
    allowed_dcps = ({check_pos_int("dcp_candidate", item, minimum=1)
                     for item in dcp_candidates}
                    if dcp_candidates is not None else None)
    candidates: list[dict[str, int]] = []
    for tp in tps:
        if num_heads > 0 and not mla_replicate:
            if num_heads % tp != 0:
                continue
            kv_list = gqa_kv_heads or (() if has_mla else ((kv_heads,) if kv_heads > 0 else ()))
            if any(kv % tp != 0 and tp % kv != 0 for kv in kv_list):
                continue
        remainder_tp = devices // tp
        pps = ([item for item in _divisors(remainder_tp)
                if item in allowed_pps and (layers <= 0 or item <= layers)]
               if allowed_pps is not None
               else [item for item in _divisors(remainder_tp)
                     if item <= max(1, layers)] if allow_pp else [1])
        for pp in pps:
            remainder_pp = remainder_tp // pp
            pcps = ([item for item in _divisors(remainder_pp)
                     if item in allowed_pcps]
                    if allowed_pcps is not None
                    else _divisors(remainder_pp) if allow_pcp else [1])
            for pcp in pcps:
                if pcp > 1 and not kinds <= PCP_ATTENTION_TYPES:
                    continue
                dp = remainder_pp // pcp
                if not allow_dp and dp != 1:
                    continue
                ep_options = ([item for item in _divisors(dp * tp * pcp)
                               if ep_layout_valid(ParallelSpec(
                                   dp=dp, tp=tp, pp=pp, ep=item, cp=Slot.of(1),
                                   dcp=Slot.of(1), pcp=pcp))]
                              if (experts > 0 and allow_ep) else [1])
                if allowed_eps is not None:
                    ep_options = [item for item in ep_options
                                  if item in allowed_eps]
                dcp_options = (
                    _valid_dcp_options(
                        dp=dp, tp=tp, pcp=pcp, has_mla=has_mla,
                        gqa_kv_heads=gqa_kv_heads or ((kv_heads,) if (kv_heads > 0 and not has_mla) else ()),
                        allowed_dcps=allowed_dcps,
                        replicated_cache_dcp_disallowed=geometry["replicated_cache_dcp_disallowed"],
                    )
                    if include_dcp else [1]
                )
                for ep in sorted(ep_options):
                    for dcp in dcp_options:
                        row = {"dp": dp, "tp": tp, "ep": ep, "pp": pp, "pcp": pcp}
                        if include_dcp:
                            row["dcp"] = dcp
                        candidates.append(row)
    candidates.sort(key=lambda item: (item["tp"], item["dp"], item["ep"],
                                      item["pp"], item["pcp"], item["dcp"] if include_dcp else 1))
    return candidates


def _sku_native_ranks_per_node(parsed: CaseSpec) -> int:
    from mindie_agent.sim.backends.ascend import ASCEND_TOPOLOGY_PRESETS
    topology = SweepFields(normalize_json_object(dict(parsed.machine.topology_options)), "topology")
    physical = topology.optional("physical_ranks_per_node", wire_integer)
    if physical.present and physical.value >= 1:
        return physical.value
    preset = topology.text("topology_preset")
    if preset in ASCEND_TOPOLOGY_PRESETS:
        fields = SweepFields(normalize_json_object(ASCEND_TOPOLOGY_PRESETS[preset]), "topology_preset")
        preset_ranks = fields.integer("ranks_per_node")
    else:
        preset_ranks = 0
    if preset_ranks >= 1:
        return preset_ranks
    return (A3_RANKS_PER_NODE if (
        parsed.machine.arch_family == modes.AscendFamily.A3
        or parsed.machine.dies_per_package >= 2) else DEFAULT_RANKS_PER_NODE)


def resolve_ranks_per_node(
    parsed: CaseSpec, num_devices: int,
    raw_case: CaseSpec | Mapping[str, JsonTree] | None = None,
) -> int:
    native = _sku_native_ranks_per_node(parsed)
    raw_machine = _machine_declaration(raw_case)
    if raw_machine is not None:
        fields = SweepFields(raw_machine, "machine")
        if not fields.flag("ranks_per_node_explicit", True):
            return min(num_devices, native)
        raw_rpn = fields.optional("ranks_per_node", wire_integer)
        if raw_rpn.present:
            return min(num_devices, max(1, raw_rpn.value))
        return min(num_devices, native)
    topology = SweepFields(normalize_json_object(dict(parsed.machine.topology_options)), "topology")
    explicit = topology.declared("ranks_per_node_explicit").value_or(JsonNull.NULL)
    original = int(parsed.machine.ranks_per_node)
    if explicit is True:
        return min(num_devices, original) if original >= 1 else min(num_devices, native)
    if explicit is False:
        return min(num_devices, native)
    if original >= 1 and not (
            original == len(parsed.machine.dies) and original < native):
        return min(num_devices, original)
    return min(num_devices, native)


def _machine_declaration(raw_case: CaseSpec | Mapping[str, JsonTree] | None) -> JsonObject | None:
    if raw_case is None or isinstance(raw_case, CaseSpec) or "machine" not in raw_case:
        return None
    declaration = raw_case["machine"]
    if isinstance(declaration, str) or declaration is None or declaration is JsonNull.NULL:
        return None
    return normalize_json_object(declaration, path="machine")


def project_transfer_channel_input(
    raw_channel: Mapping[str, JsonValue], link: Link | None = None, *,
    materialized: bool = True,
) -> JsonObject | None:
    """Project one declaration channel onto the backend's validated input ABI."""
    record: JsonObject = {
        str(key): deepcopy(value) for key, value in dict(raw_channel).items()
        if key in USER_CHANNEL_KEYS
    }
    fields = SweepFields(dict(raw_channel), "transfer_channel")
    name = fields.text("semantics").strip()
    if link is None and not name:
        name = fields.text("channel_semantics").strip()
    record.pop("semantics", None)
    try:
        semantics = _LinkSemantics(name)
    except ValueError:
        # Unrecognized caller declarations must reach the backend validator.
        if link is None and not materialized:
            record["channel_semantics"] = name
        elif link is not None:
            record["semantics"] = link.semantics
    else:
        if not semantics.placeholder:
            record["semantics"] = semantics
        elif link is not None:
            record["semantics"] = link.semantics
    if link is not None:
        utilization = link.bw_utilization
        record["latency_us"] = float(link.latency_us)
        framing = link.to_dict()
        for key in LINK_FRAMING_KEYS:
            if key in framing:
                record[key] = framing[key]
        if not math.isclose(utilization, 1.0):
            for key in ("effective_uni_bw_gbps", "calibrated_uni_bw_gbps",
                        "derived_uni_bw_gbps"):
                record.pop(key, None)
            peak_bytes_ms = float(link.effective_peak_capacity_bytes_per_ms)
            record["uni_peak_bw_gbps"] = peak_bytes_ms / BYTES_PER_MS_PER_GBPS
            record["peak_capacity_bytes_per_ms"] = peak_bytes_ms
            record["bw_utilization"] = utilization
        else:
            for key in ("bw_utilization", "bw_ratio", "utilization",
                        "peak_capacity_bytes_per_ms", "calibrated_uni_bw_gbps",
                        "derived_uni_bw_gbps"):
                record.pop(key, None)
            record["effective_uni_bw_gbps"] = (
                float(link.capacity_bytes_per_ms) / BYTES_PER_MS_PER_GBPS)
    elif materialized:
        peak_capacity = wire_number_field(record, "peak_capacity_bytes_per_ms")
        if peak_capacity.present:
            peak_bytes_ms = peak_capacity.value
            for key in ("effective_uni_bw_gbps", "calibrated_uni_bw_gbps",
                        "derived_uni_bw_gbps"):
                record.pop(key, None)
            record["uni_peak_bw_gbps"] = peak_bytes_ms / BYTES_PER_MS_PER_GBPS
        if all(key not in record or is_wire_null(record[key]) for key in (
                "effective_uni_bw_gbps", "uni_peak_bw_gbps",
                "calibrated_uni_bw_gbps", "derived_uni_bw_gbps",
                "peak_capacity_bytes_per_ms")):
            return None
    return record or None


def _first_link_by_channel(machine: Hardware) -> dict[str, Link]:
    result: dict[str, Link] = {}
    for link in machine.links:
        if link.channel in ACTIVE_GRAPH_CHANNELS and link.channel not in result:
            result[link.channel] = link
    return result


def materialize_machine_for_devices(
    parsed: CaseSpec, raw_case: CaseSpec | Mapping[str, JsonTree], num_devices: int, *,
    fleet_ranks_per_node: Slot[int] = EMPTY_SLOT,
) -> Hardware:
    """Materialize a Hardware descriptor for exactly ``num_devices`` dies."""
    original_count = len(parsed.machine.dies)
    if fleet_ranks_per_node.present:
        if not isinstance(raw_case, CaseSpec):
            raise ModelingError("conflicting_fleet_and_raw_machine_declarations")
        ranks_per_node = min(num_devices, check_pos_int("ranks_per_node", fleet_ranks_per_node.value))
    else:
        ranks_per_node = resolve_ranks_per_node(parsed, num_devices, raw_case=raw_case)
    if original_count == num_devices and (
        not parsed.machine.homogeneous
        or int(parsed.machine.ranks_per_node) == int(ranks_per_node)
    ):
        return parsed.machine
    if not parsed.machine.homogeneous:
        if num_devices > original_count:
            raise ModelingError(
                f"resize_heterogeneous_expansion_undeclared:{original_count}->{num_devices}")
        from mindie_agent.sim.schema.parallel import GlobalRank

        selected_dies = tuple(parsed.machine.dies[:num_devices])
        selected_ranks = frozenset(GlobalRank(int(die.rank)) for die in selected_dies)
        induced_links = parsed.machine.induced_links_for(selected_ranks)
        return replace(
            parsed.machine, dies=selected_dies, links=induced_links,
            ranks_per_node=min(num_devices, ranks_per_node))
    base_device = deepcopy(parsed.machine.dies[0].to_dict())
    for key in ("rank", "node", "package"):
        base_device.pop(key, None)
    sku = parsed.machine.sku
    assumptions = SweepFields(normalize_json_object(dict(parsed.machine.assumptions)), "assumptions")
    profiles = ascend_profiles()
    derived = sku not in profiles
    base_sku = assumptions.text("derivation.base") if derived else sku
    if base_sku not in profiles:
        raise ModelingError(f"resize_base_sku_unregistered:{sku}")
    raw_machine: JsonObject = {
        "backend": "ascend",
        "name": parsed.machine.name,
        "hardware_key": parsed.machine.hardware_key,
        "sku": base_sku,
        "num_devices": num_devices,
        "ranks_per_node": ranks_per_node,
        "dies_per_package": parsed.machine.dies_per_package,
        "device": base_device,
    }
    raw_machine.update({key: deepcopy(value) for key, value in
                        parsed.machine.topology_options})
    source_machine = _machine_declaration(raw_case)
    if fleet_ranks_per_node.present:
        raw_machine["ranks_per_node_explicit"] = True
    elif source_machine is not None:
        source = SweepFields(source_machine, "machine")
        raw_machine["ranks_per_node_explicit"] = source.flag(
            "ranks_per_node_explicit", source.optional("ranks_per_node", wire_integer).present,
        )
    elif "ranks_per_node_explicit" not in raw_machine:
        original = int(parsed.machine.ranks_per_node)
        native = _sku_native_ranks_per_node(parsed)
        raw_machine["ranks_per_node_explicit"] = bool(
            original >= 1 and not (original == len(parsed.machine.dies) and original < native)
        )
    links = _first_link_by_channel(parsed.machine)
    channels: dict[str, JsonValue] = {}
    for name, channel in transfer_channel_records(parsed.machine.transfer_channels).items():
        if name in GENERATED_CHANNELS:
            continue
        projected = project_transfer_channel_input(channel, links.get(name), materialized=True)
        if projected is not None:
            channels[name] = projected
    for name, link in links.items():
        if name in channels:
            continue
        projected = project_transfer_channel_input({}, link,
                                                   materialized=True)
        if projected is not None:
            channels[name] = projected
    if channels:
        raw_machine["transfer_channels"] = channels
    if parsed.machine.collective_protocols:
        raw_machine["collective_protocols"] = dict(
            parsed.machine.collective_protocols)
    if source_machine is not None:
        for key in PRESERVED_TOPOLOGY_OVERRIDE_KEYS:
            if key in source_machine and not is_wire_null(source_machine[key]):
                raw_machine[key] = deepcopy(source_machine[key])
        if "links" not in source_machine:
            for key in TRANSFER_OVERRIDE_KEYS:
                if key in source_machine and not is_wire_null(source_machine[key]):
                    raw_machine[key] = deepcopy(source_machine[key])
            source_channels = SweepFields(source_machine, "machine").section("transfer_channels")
            for name, value in source_channels.items():
                if name in GENERATED_CHANNELS:
                    continue
                projected = project_transfer_channel_input(
                    wire_mapping(value, f"invalid_transfer_channel:{name}"), links.get(name), materialized=False)
                if projected is not None:
                    channels[name] = projected
            if channels:
                raw_machine["transfer_channels"] = channels
    materialized = dict(ascend_materialize(raw_machine))
    if derived:
        materialized.update({
            "name": parsed.machine.name,
            "sku": sku,
            "hardware_key": parsed.machine.hardware_key,
            "assumptions": assumptions.data,
        })
    return parse_hardware(materialized)
