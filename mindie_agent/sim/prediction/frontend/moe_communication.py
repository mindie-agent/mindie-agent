# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Select MoE communication from declared runtime policy and capacity."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

from mindie_agent.sim.ir.stack_protocol import stack_wire_codec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.prediction.runtime.contracts import JsonField
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.stack import StackPairs, StackValue

if TYPE_CHECKING:
    from mindie_agent.sim.ir.feature_plan import ResolvedMoeComm
    from mindie_agent.sim.schema.json_codec import FrozenJsonValue


@dataclass(frozen=True, slots=True)
class MoeSelectionFeatures:
    declarations: tuple[JsonField, ...]
    graph_buckets: Sequence[int]
    tp: int
    resolved_moe_comm: Slot[ResolvedMoeComm] = EMPTY_SLOT


ALLGATHER = "allgather"
MC2 = "mc2"
ALLTOALL = "alltoall"
FUSED_MC2 = "fused_mc2"

CAPACITY_AND_EXPERT_DENSITY = "capacity_and_expert_density"
FUSED_OR_CAPACITY = "fused_or_capacity"
CAPACITY_AND_WORLD_SIZE = "capacity_and_world_size"

_MEGA_MOE_TOKENS_PER_RANK_LIMIT = 16384
_DISPATCH_FFN_COMBINE_TOKENS_PER_RANK_LIMIT = 512
_MC2_TOKENS_PER_RANK_LIMIT = 512
_DENSITY_MC2_MAX_EXPERTS_PER_DEVICE = 24
_DENSITY_MC2_MIN_WORLD_SIZE = 16
_FUSED_OR_CAPACITY_MAX_FUSED_WORLD_SIZE = 32
_FUSED_OR_CAPACITY_MAX_MEGAMOE_WORLD_SIZE = 64
_FUSED_MC2_MODE_MEGAMOE_ROUTED = 2
_DEFAULT_DYNAMIC_MAX_NUM_SEQS = 256
NO_DRAFT_TOKENS = 0
BASE_DECODE_QUERY_LEN = 1

def _arch_policy(arch: str) -> str:
    match arch:
        case "A2":
            return CAPACITY_AND_EXPERT_DENSITY
        case "A3":
            return FUSED_OR_CAPACITY
        case "A5":
            return CAPACITY_AND_WORLD_SIZE
        case _:
            return ""

# The declaration strings are stable input identities, not paths or labels.
DYNAMIC = "dynamic"
ALWAYS_MC2 = "always_mc2"


def _additional(fields: Mapping[str, StackValue]) -> Mapping[str, StackValue]:
    raw = fields.get("stack_extra_config")
    return raw if isinstance(raw, Mapping) else {}


def _fused_level(deployment: Mapping[str, StackValue]) -> StackValue | None:
    for key in ("fused_mc2_level", "enable_fused_mc2"):
        if key in deployment:
            return deployment[key]
    route = deployment.get("moe_route")
    return route.get("effective_enable_fused_mc2") if isinstance(route, Mapping) else None


def ascend_moe_arch(declarations: StackPairs) -> str:
    """Resolve the normalized SoC family used at the MoE caller boundary."""
    entries = dict(declarations)
    profile = entries.get("va_profile")
    for key in ("soc_arch", "arch_family", "soc_version", "hardware_sku"):
        if key not in entries:
            continue
        raw_val = entries[key]
        if raw_val is None or raw_val is JsonNull.NULL:
            continue
        arch = str(raw_val or "").upper()
        if arch in {"A2", "A3", "A5"}:
            return arch
        if arch.startswith("ASCEND910B"):
            return "A2"
        if arch.startswith("ASCEND910_93"):
            return "A3"
        if arch.startswith("ASCEND950"):
            return "A5"
    if isinstance(profile, Mapping):
        return str(profile["hardware_arch"] or "").upper() if "hardware_arch" in profile else ""
    return ""


def _has_dynamic_stack_default(deployment: Mapping[str, StackValue]) -> bool:
    enabled = deployment.get("moe_dynamic_comm_enabled")
    if enabled is False:
        return False
    if (enabled and enabled is not JsonNull.NULL) or isinstance(deployment.get("va_profile"), Mapping):
        return True
    raw_stack_id = deployment.get("stack_id")
    return (isinstance(raw_stack_id, str)
            and ascend_moe_arch(tuple(deployment.items())) in {"A3", "A5"}
            and stack_wire_codec().supports_dynamic_moe_comm(raw_stack_id))


def has_runtime_moe_comm(deployment: Mapping[str, StackValue]) -> bool:
    additional = _additional(deployment)
    return bool(
        _fused_level(deployment) is not None
        or deployment.get("moe_mega_moe_supported")
        or deployment.get("moe_comm_mode")
        or _has_dynamic_stack_default(deployment)
        or {"enable_fused_mc2", "enable_mega_moe", "enable_prefill_mc2"} & additional.keys()
        or {"enable_mega_moe", "enable_prefill_mc2"} & deployment.keys()
    )


def _positive_int(value: StackValue | None, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return int(default)
    return int(value)


def _comm_int(value: StackValue | None) -> int:
    if value is None or value is JsonNull.NULL:
        return 0
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError(f"moe_comm_integer_expected:{value!r}")


def _is_decode_only_node(deployment: Mapping[str, StackValue]) -> bool:
    declared = deployment.get("is_decode_only_node")
    if declared is not None:
        return bool(declared)
    transfer = deployment.get("kv_transfer_config")
    scheduler = deployment.get("scheduler_config", _additional(deployment).get("scheduler_config"))
    if not isinstance(transfer, Mapping) or not isinstance(scheduler, Mapping):
        return False
    role = transfer.get("kv_role")
    consumer = role == "kv_consumer" if role is not None else (
        transfer.get("is_kv_consumer", False) and not transfer.get("is_kv_producer", False)
    )
    decode_bench = transfer.get("kv_connector") == "DecodeBenchConnector"
    return bool((consumer or decode_bench) and scheduler.get("recompute_scheduler_enable", False))


def source_mc2_tokens_capacity(*, max_num_reqs: int, uniform_decode_query_len: int,
                               capture_sizes: tuple[int, ...], tp: int,
                               enable_prefill_mc2: bool,
                               max_num_batched_tokens: int,
                               enable_fused_mc2: bool,
                               mega_moe_supported: bool,
                               is_decode_only_node: bool = False) -> int:
    """Exact source ``set_mc2_tokens_capacity`` reduction.

    This is the capacity of the shared MC2/MegaMoe reservation, not a generic
    hardware default.  It is used by the selector and remains inspectable even
    when the selected method is AllToAll.
    """
    if tp < 1:
        raise ModelingError("mc2_tokens_capacity_tp_invalid")
    if max_num_reqs < 0 or uniform_decode_query_len < 0:
        raise ModelingError("mc2_tokens_capacity_request_invalid")
    if enable_prefill_mc2 or (mega_moe_supported and not is_decode_only_node):
        if max_num_batched_tokens < 1:
            raise ModelingError("mc2_tokens_capacity_prefill_budget_missing")
        max_tokens = int(max_num_batched_tokens)
    elif capture_sizes:
        max_tokens = max(capture_sizes)
    else:
        max_tokens = max_num_reqs * uniform_decode_query_len
    per_rank = (max_tokens + tp - 1) // tp
    if enable_fused_mc2:
        per_rank = min(per_rank, _MEGA_MOE_TOKENS_PER_RANK_LIMIT
                       if mega_moe_supported else
                       _DISPATCH_FFN_COMBINE_TOKENS_PER_RANK_LIMIT)
    else:
        per_rank = min(per_rank, _MC2_TOKENS_PER_RANK_LIMIT)
    return per_rank * tp


@dataclass(frozen=True, slots=True)
class MoeCommConfig:
    """One immutable source-selection input for the ordinary MoE families."""

    mode: str
    policy: str
    capacity: int
    world_size: int
    tp: int
    top_k: int
    experts_per_device: int
    enable_fused_mc2: bool = False
    fused_mc2_level: int = 0
    arch_family: str = ""
    mega_moe_supported: bool = False
    enable_prefill_mc2: bool = False
    max_num_batched_tokens: int = 0
    max_num_reqs: int = 0
    uniform_decode_query_len: int = 1
    capture_sizes: tuple[int, ...] = ()
    lora: bool = False
    is_draft_model: bool = False
    draft_quant_supported: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {DYNAMIC, ALWAYS_MC2}:
            raise ModelingError(f"moe_comm_mode_invalid:{self.mode}")
        allowed = {CAPACITY_AND_EXPERT_DENSITY, FUSED_OR_CAPACITY,
                   CAPACITY_AND_WORLD_SIZE, ""}
        if self.policy not in allowed:
            raise ModelingError(f"moe_comm_policy_invalid:{self.policy}")
        for name, value in (
            ("capacity", self.capacity), ("world_size", self.world_size), ("tp", self.tp),
            ("top_k", self.top_k), ("experts_per_device", self.experts_per_device),
            ("max_num_batched_tokens", self.max_num_batched_tokens), ("max_num_reqs", self.max_num_reqs),
            ("uniform_decode_query_len", self.uniform_decode_query_len),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ModelingError(f"moe_comm_value_invalid:{name}")
        if self.tp < 1 or self.world_size < 1 or self.top_k < 1:
            raise ModelingError("moe_comm_positive_axes_required")
        if isinstance(self.fused_mc2_level, bool) or not isinstance(self.fused_mc2_level, int) or self.fused_mc2_level < 0:
            raise ModelingError("moe_comm_value_invalid:fused_mc2_level")
        if not isinstance(self.capture_sizes, tuple):
            raise ModelingError("moe_comm_capture_sizes_invalid")

    def select(self, num_tokens: int, *, phase: str = "") -> str:
        """Selected source method for one forward's TP-global DP-group token count."""
        if isinstance(num_tokens, bool) or not isinstance(num_tokens, int) or num_tokens < 0:
            raise ModelingError("moe_comm_num_tokens_invalid")
        if self.mode == ALWAYS_MC2:
            return MC2
        if self.world_size <= 1:
            return ALLGATHER
        if self.lora:
            return ALLTOALL
        del phase  # Upstream enable_prefill_mc2 sizes capacity; selectors do not gate on phase.
        if self.policy == CAPACITY_AND_EXPERT_DENSITY:
            if (self.experts_per_device <= _DENSITY_MC2_MAX_EXPERTS_PER_DEVICE
                    and self.world_size >= _DENSITY_MC2_MIN_WORLD_SIZE
                    and num_tokens <= self.capacity):
                return MC2
            return ALLGATHER
        if self.policy == FUSED_OR_CAPACITY:
            if (self.enable_fused_mc2
                    and self.mega_moe_supported
                    and self.world_size <= _FUSED_OR_CAPACITY_MAX_MEGAMOE_WORLD_SIZE):
                return FUSED_MC2
            if (self.enable_fused_mc2 and self.fused_mc2_level < _FUSED_MC2_MODE_MEGAMOE_ROUTED
                    and self.world_size <= _FUSED_OR_CAPACITY_MAX_FUSED_WORLD_SIZE):
                return FUSED_MC2
            if num_tokens <= self.capacity:
                return MC2
            return ALLTOALL
        if self.policy == CAPACITY_AND_WORLD_SIZE:
            if (self.enable_fused_mc2 and self.mega_moe_supported
                    and self.world_size <= _FUSED_OR_CAPACITY_MAX_MEGAMOE_WORLD_SIZE
                    and not (self.is_draft_model and not self.draft_quant_supported)):
                return FUSED_MC2
            if num_tokens <= self.capacity:
                return MC2
            if self.world_size <= self.top_k:
                return ALLGATHER
            return ALLTOALL
        # No source policy declared: the caller's static recipe remains in
        # force.  ``capacity`` is still published for diagnostics.
        return ALLTOALL

    def to_items(self) -> tuple[tuple[str, FrozenJsonValue], ...]:
        return (
            ("mode", self.mode), ("policy", self.policy),
            ("capacity", self.capacity), ("world_size", self.world_size),
            ("tp", self.tp), ("top_k", self.top_k),
            ("experts_per_device", self.experts_per_device),
            ("enable_fused_mc2", int(self.enable_fused_mc2)),
            ("fused_mc2_level", int(self.fused_mc2_level)),
            ("arch_family", str(self.arch_family)),
            ("mega_moe_supported", int(self.mega_moe_supported)),
            ("enable_prefill_mc2", int(self.enable_prefill_mc2)),
            ("max_num_batched_tokens", self.max_num_batched_tokens),
            ("max_num_reqs", self.max_num_reqs),
            ("uniform_decode_query_len", self.uniform_decode_query_len),
            ("capture_sizes", self.capture_sizes),
            ("lora", int(self.lora)),
            ("is_draft_model", int(self.is_draft_model)),
            ("draft_quant_supported", int(self.draft_quant_supported)),
        )

    @classmethod
    def from_items(cls, raw: StackValue | StackPairs | None) -> MoeCommConfig | None:
        if raw is None or raw is JsonNull.NULL:
            return None
        try:
            values: Mapping[str, StackValue]
            if isinstance(raw, Mapping):
                values = raw
            elif isinstance(raw, (tuple, list)):
                decoded: list[tuple[str, StackValue]] = []
                for pair in raw:
                    if not isinstance(pair, (tuple, list)) or len(pair) != 2 or not isinstance(pair[0], str):
                        raise ModelingError("moe_comm_requires_named_field_pairs")
                    decoded.append((pair[0], pair[1]))
                values = dict(decoded)
            else:
                raise ModelingError("moe_comm_requires_named_fields")
            capture_sizes = values.get("capture_sizes", ())
            if capture_sizes is JsonNull.NULL:
                capture_sizes = ()
            if not isinstance(capture_sizes, (tuple, list)):
                raise ModelingError("moe_comm_capture_sizes_invalid")
            enable_fused = bool(_comm_int(values.get("enable_fused_mc2")))
            return cls(
                mode=str(values["mode"]), policy=str(values.get("policy", "")),
                capacity=_comm_int(values["capacity"]), world_size=_comm_int(values["world_size"]),
                tp=_comm_int(values["tp"]), top_k=_comm_int(values["top_k"]),
                experts_per_device=_comm_int(values["experts_per_device"]),
                enable_fused_mc2=enable_fused,
                fused_mc2_level=_comm_int(values.get("fused_mc2_level", int(enable_fused))),
                arch_family=str(values.get("arch_family", "") or ""),
                mega_moe_supported=bool(_comm_int(values.get("mega_moe_supported"))),
                enable_prefill_mc2=bool(_comm_int(values.get("enable_prefill_mc2"))),
                max_num_batched_tokens=_comm_int(values.get("max_num_batched_tokens")),
                max_num_reqs=_comm_int(values.get("max_num_reqs")),
                uniform_decode_query_len=_comm_int(values.get("uniform_decode_query_len", 1)),
                capture_sizes=tuple(map(_comm_int, capture_sizes)),
                lora=bool(_comm_int(values.get("lora"))),
                is_draft_model=bool(_comm_int(values.get("is_draft_model"))),
                draft_quant_supported=bool(_comm_int(values.get("draft_quant_supported", 1))),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ModelingError(f"moe_comm_config_invalid:{error}") from None

    @classmethod
    def from_features(
        cls, features: MoeSelectionFeatures, *, ep: int, top_k: int,
        experts: int, mode: str = "", raw_declarations: StackPairs | None = None,
    ) -> MoeCommConfig | None:
        """Build the selector input from normalized deployment features."""
        declarations = (
            raw_declarations
            if raw_declarations is not None
            else tuple((field.name, field.to_wire()) for field in features.declarations)
        )
        deployment = dict(declarations)
        additional = _additional(deployment)
        resolved = features.resolved_moe_comm
        raw_fused: int
        if resolved.present:
            raw_fused = resolved.value.enable_fused_mc2
        else:
            raw_level = _fused_level(deployment)
            if raw_level is None:
                raw_level = additional.get("enable_fused_mc2")
            raw_fused = _comm_int(raw_level or 0)
        enable_fused = bool(raw_fused)
        declared_mode = str(deployment.get("moe_comm_mode", "") or "").strip().lower()
        if not mode and declared_mode in {ALLTOALL, ALLGATHER, "alltoallv", "ep_alltoall"}:
            return None
        arch = ascend_moe_arch(declarations)
        explicit_mega = deployment.get("moe_mega_moe_supported")
        if resolved.present:
            mega = raw_fused >= _FUSED_MC2_MODE_MEGAMOE_ROUTED and resolved.value.mega_moe_supported
        elif explicit_mega is not None and not bool(_comm_int(explicit_mega or 0)):
            mega = False
        else:
            mega = bool(_comm_int(
                deployment.get("enable_mega_moe", additional.get("enable_mega_moe", 0))
                or (explicit_mega or 0)
            ))
        if not mode and declared_mode in {DYNAMIC, ALWAYS_MC2}:
            mode = declared_mode
        if not mode and (arch in {"A2", "A3", "A5"} and int(ep) > 1
                and (raw_fused or has_runtime_moe_comm(deployment))):
            mode = DYNAMIC
        if not mode:
            return None
        policy = str(deployment.get("moe_comm_policy", "") or "").strip().lower()
        if not policy:
            policy = _arch_policy(arch)
        capture_sizes = tuple(size for size in features.graph_buckets if size > 0)
        raw_max_seqs = deployment.get("max_num_seqs")
        default_max_seqs = 0
        if raw_max_seqs is None and not capture_sizes:
            default_max_seqs = _positive_int(
                deployment.get("moe_dynamic_default_max_seqs"),
                _DEFAULT_DYNAMIC_MAX_NUM_SEQS if _has_dynamic_stack_default(deployment) else 0,
            )
        max_num_reqs = _positive_int(raw_max_seqs, default_max_seqs)
        draft = _positive_int(deployment.get("draft_proposal_tokens"), NO_DRAFT_TOKENS)
        uniform = _positive_int(
            deployment.get("uniform_decode_query_len"),
            BASE_DECODE_QUERY_LEN + draft) or BASE_DECODE_QUERY_LEN
        max_batched = _positive_int(deployment.get("max_num_batched_tokens"), 0)
        enable_prefill = bool(_comm_int(
            deployment.get("enable_prefill_mc2", additional.get("enable_prefill_mc2", 0)) or 0
        ))
        tp = max(1, int(features.tp or 1))
        world = max(1, int(ep))
        lora = bool(_comm_int(deployment.get("lora")))
        decode_only = _is_decode_only_node(deployment)
        use_mega_capacity = (
            enable_fused
            and mega
            and not lora
            and 1 < world <= _FUSED_OR_CAPACITY_MAX_MEGAMOE_WORLD_SIZE
        )
        if use_mega_capacity and not decode_only and not enable_prefill and max_batched < 1:
            max_batched = (
                max(capture_sizes) if capture_sizes
                else max(1, max_num_reqs * uniform)
            )
        capacity = source_mc2_tokens_capacity(
            max_num_reqs=max_num_reqs, uniform_decode_query_len=uniform,
            capture_sizes=capture_sizes, tp=tp,
            enable_prefill_mc2=enable_prefill,
            max_num_batched_tokens=max_batched,
            enable_fused_mc2=enable_fused or mode == ALWAYS_MC2,
            mega_moe_supported=use_mega_capacity,
            is_decode_only_node=decode_only)
        raw_draft_quant = deployment.get("draft_quant_supported")
        draft_quant_ok = True if raw_draft_quant is None else bool(_comm_int(raw_draft_quant))
        return cls(
            mode=mode, policy=policy, capacity=capacity, world_size=world,
            tp=tp, top_k=max(1, int(top_k)), experts_per_device=max(1, int(experts) // world),
            enable_fused_mc2=enable_fused,
            fused_mc2_level=raw_fused,
            arch_family=arch,
            mega_moe_supported=mega,
            enable_prefill_mc2=enable_prefill,
            max_num_batched_tokens=max_batched, max_num_reqs=max_num_reqs,
            uniform_decode_query_len=uniform, capture_sizes=capture_sizes,
            lora=lora,
            is_draft_model=bool(_comm_int(deployment.get("is_draft_model"))),
            draft_quant_supported=draft_quant_ok,
        )

    def for_static_mc2(self) -> MoeCommConfig:
        return replace(self, mode=ALWAYS_MC2)


ARCH22_PROTOCOL = "arch22_v2_caller"
ARCH35_PROTOCOL = "arch35_fullmesh"
_NATIVE_PROTOCOL_FIELDS = frozenset({
    "kind", "max_inflight_per_rank", "dispatch_quant", "global_bs", "enable_group_send",
    "chunk_bytes", "hop_startup_us", "receive_capacity_bytes_per_peer",
})


class NativeMoeProtocol(TypedDict):
    """Named transport selection at the runtime recipe boundary."""

    kind: Literal["arch22_v2_caller", "arch35_fullmesh"]
    max_inflight_per_rank: NotRequired[int | None]
    dispatch_quant: NotRequired[Literal["none", "per_token_int8", "mx"]]
    global_bs: NotRequired[int | None]
    enable_group_send: NotRequired[bool | None]
    chunk_bytes: NotRequired[int | None]
    hop_startup_us: NotRequired[float | None]
    receive_capacity_bytes_per_peer: NotRequired[int | None]
    selection: NotRequired[Literal["moe_comm_config"]]
    selected_method: NotRequired[str]
    fused_mc2_level: NotRequired[int]
    moe_comm: NotRequired[StackPairs]
    arch_family: NotRequired[str]


def select_native_protocol(kernels: Mapping[str, StackValue]) -> NativeMoeProtocol | None:
    """Validate the caller's declared protocol and its input geometry."""
    raw = kernels.get("native_moe_protocol")
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or set(raw) - _NATIVE_PROTOCOL_FIELDS:
        raise ModelingError("native_moe_protocol_requires_supported_caller")
    kind = raw.get("kind")
    match kind:
        case "arch22_v2_caller":
            protocol: NativeMoeProtocol = {"kind": "arch22_v2_caller"}
        case "arch35_fullmesh":
            protocol = {"kind": "arch35_fullmesh"}
        case _:
            raise ModelingError("native_moe_protocol_requires_supported_caller")
    quant = raw.get("dispatch_quant", "none")
    if kind == ARCH22_PROTOCOL and quant not in ("none", "per_token_int8"):
        raise ModelingError("arch22_v2_caller_dispatch_quant_unsupported")
    match quant:
        case "none" | "per_token_int8" | "mx" as dispatch_quant:
            if "dispatch_quant" in raw:
                protocol["dispatch_quant"] = dispatch_quant
        case _:
            raise ModelingError(f"mc2_native_dispatch_quant_invalid:{quant}")
    for name in ("global_bs", "max_inflight_per_rank", "chunk_bytes", "receive_capacity_bytes_per_peer"):
        if name not in raw:
            continue
        value = raw[name]
        if value is not None and (type(value) is not int or value < 0 or (not value and name != "global_bs")):
            raise ModelingError(f"{kind}_invalid_{name}")
        match name:
            case "global_bs":
                protocol["global_bs"] = value
            case "max_inflight_per_rank":
                protocol["max_inflight_per_rank"] = value
            case "chunk_bytes":
                protocol["chunk_bytes"] = value
            case "receive_capacity_bytes_per_peer":
                protocol["receive_capacity_bytes_per_peer"] = value
    group_send = raw.get("enable_group_send")
    if group_send is not None and type(group_send) is not bool:
        raise ModelingError("arch35_fullmesh_enable_group_send_requires_bool")
    if "enable_group_send" in raw:
        protocol["enable_group_send"] = group_send
    hop = raw.get("hop_startup_us")
    if hop is not None and ((type(hop) is not int and type(hop) is not float) or not math.isfinite(hop) or hop < 0):
        raise ModelingError(f"{kind}_invalid_hop_startup_us")
    if "hop_startup_us" in raw:
        protocol["hop_startup_us"] = hop
    if kind == ARCH22_PROTOCOL and any(raw.get(field) is not None for field in (
        "chunk_bytes", "hop_startup_us", "receive_capacity_bytes_per_peer",
    )):
        raise ModelingError("arch22_v2_caller_does_not_accept_chunked_direct_peer_options")
    return protocol


def common_native_protocol(chosen: str, fused_level: int, config: MoeCommConfig) -> NativeMoeProtocol:
    """Describe a protocol chosen by the runtime communication policy."""
    arch = config.arch_family.strip().upper()
    if not arch:
        arch = "A3" if config.policy in {FUSED_OR_CAPACITY, CAPACITY_AND_EXPERT_DENSITY} else "A5"
    protocol: NativeMoeProtocol = {
        "kind": "arch35_fullmesh", "max_inflight_per_rank": None, "selection": "moe_comm_config",
        "selected_method": chosen, "fused_mc2_level": fused_level, "moe_comm": config.to_items(),
    }
    if arch in {"A2", "A3"}:
        protocol["kind"] = "arch22_v2_caller"
        protocol["arch_family"] = "A3"
        protocol["dispatch_quant"] = "per_token_int8"
    else:
        protocol["chunk_bytes"] = None
        protocol["hop_startup_us"] = 0.0
        protocol["receive_capacity_bytes_per_peer"] = None
    return protocol
