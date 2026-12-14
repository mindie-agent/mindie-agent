# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve declared expert transport formats and scale geometry."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, NotRequired, TypedDict

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import NodeId, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_PORT_CONTRACT, OpQuantContract
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.total_values import JsonValue, Slot
from mindie_agent.sim.prediction.fusion_regions import node_primary_dtype
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Case, Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan


_ExchangeConfigPairs = tuple[tuple[str, str | int | float | dict[str, int]], ...]


class _DispatchSpec(TypedDict):
    dispatch_dtype: str
    payload_dtype: str
    combine_dtype: str
    quantized: bool
    scale_dtype: str
    scale_group: int
    scale_pack: NotRequired[int]
    payload_bytes_per_row: float
    scale_bytes_per_row: float
    dispatch_row_bytes: float
    combine_row_bytes: float
    element_bytes: float


class _TransportFormat(TypedDict):
    kind: str
    dispatch_dtype: str
    payload_dtype: str
    op_dtype: str
    quantized: bool
    payload_bytes: float
    scale_dtype: str
    scale_group: int
    scale_pack: int
    scale_bytes: float
    row_bytes: float
    element_bytes: float
    combine_dtype: str
    eplb_peak_to_avg: float
    ep_transport_mode: bool
    ep_overlap_ratio: float
    width: int
    layer_index: int | None


def transport_source_rows(tokens: float, top_k: int, partitions: int) -> float:
    """Logical assignment rows owned by one physical source rank."""
    if tokens < 0 or top_k < 1 or partitions < 1:
        raise ModelingError("moe_transport_source_rows_invalid")
    return tokens * top_k / partitions


_UPSTREAM_SOURCE_REV = "175ef4d49c2072f9233619636f0309f4f88b4e2c"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-ascend",
        revision=_UPSTREAM_SOURCE_REV,
        relative_path="vllm_ascend/ops/fused_moe/token_dispatcher.py",
        source_sha256="6126304014959e8c52d87284ccac078f7622a6d72c7a7fc8be25929dfe644cfb",
    ),
    SourceRef(
        repository="vllm-ascend",
        revision=_UPSTREAM_SOURCE_REV,
        relative_path="vllm_ascend/ops/fused_moe/prepare_finalize.py",
        source_sha256="88560c839172f5b433753c796d17a5d41278204f33b2e9ca9d4b2af9ccbe16d8",
    ),
    SourceRef(
        repository="vllm-ascend",
        revision=_UPSTREAM_SOURCE_REV,
        relative_path="vllm_ascend/ops/fused_moe/moe_comm_method.py",
        source_sha256="b785ade12a81349d01d4806c95ab17d37537db9548b3aae492135c8f4318fe39",
    ),
)

_SELECTOR = "moe_transport"
_KIND = "separate_quantized_payload"
_MX_SCALE_GROUP_SIZE = 32
_MX_SCALE_PACK = 2
_PER_TOKEN_SCALE_DTYPE = "fp32"
_NO_EP_OVERLAP = 0.0
_CEIL_EPS = 1e-12


def ceil_rows(rows: float) -> int:
    return math.ceil(rows - _CEIL_EPS)


def scale_tensor_geometry(
    rows: int, width: int, *, group: int, pack: int = 1,
) -> tuple[tuple[int, ...], int]:
    """Canonical scale tensor shape and per-row element count (handles MX pack=2)."""
    groups = max(1, math.ceil(width / max(1, int(group))))
    pack_width = max(1, int(pack))
    if pack_width > 1:
        packed_pairs = math.ceil(groups / pack_width)
        return (int(rows), packed_pairs, pack_width), packed_pairs * pack_width
    if groups > 1:
        return (int(rows), groups), groups
    return (int(rows),), 1
_MXFP8 = frozenset({"mxfp8", "mx_fp8", "mxfp8_e4m3"})
_FP8 = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2"})
# Packed FP4 payloads.  ``dtype_bytes('mxfp4')`` already folds the one E8M0
# block byte per 32 elements into the row width; a typed exchange must keep
# the 0.5 B payload and the separate scale byte as distinct ledgers.
_FP4 = frozenset({"fp4", "fp4_e2m1", "mxfp4", "mx_fp4", "mxfp4_e2m1"})
_DISPATCH_DTYPES = frozenset({"bf16", "fp16", "int8"}) | _FP8 | _MXFP8
_OPTION_KEYS = frozenset({
    "layer_scopes", "mode", "ep_overlap_ratio", "eplb_peak_to_avg",
    "ep_ratio", "ranks_per_node",
})
_CONFIG = MappingProxyType({
    "kind": _KIND,
    "payload_dtype": "int8",
    "scale_dtype": "fp32",
    "scale_granularity": "row",
    "histogram_dtype": "int64",
})


_FLOAT_DTYPE_ALIASES = MappingProxyType({
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
})


def _canonical_dtype(value: JsonValue) -> str:
    text = str(value).strip().lower().replace("-", "_")
    return _FLOAT_DTYPE_ALIASES.get(text, text)


def _normalized_dtype(value: JsonValue, reason: str) -> str:
    text = _canonical_dtype(value)
    if text not in _DISPATCH_DTYPES:
        raise ModelingError(f"{reason}:{value!r}")
    return text


def _payload_dtype(dispatch_dtype: str) -> str:
    if dispatch_dtype in _FP4:
        return "fp4_e2m1"
    return "fp8_e4m3" if dispatch_dtype in _MXFP8 or dispatch_dtype == "fp8" else dispatch_dtype


def _eplb_ratio(raw: Mapping[str, JsonValue], fields: Mapping[str, JsonValue]) -> float:
    value = raw.get("eplb_peak_to_avg", raw.get("ep_ratio",
                  fields.get("eplb_peak_to_avg", 1.0)))
    try:
        if not isinstance(value, (str, int, float)):
            raise TypeError(f"cannot convert {type(value).__name__} to float")
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelingError("moe_transport_eplb_peak_to_avg_invalid") from exc
    if not math.isfinite(result) or result < 1.0:
        raise ModelingError("moe_transport_eplb_peak_to_avg_must_be_at_least_one")
    return result


def _overlap_ratio(raw: Mapping[str, JsonValue], fields: Mapping[str, JsonValue]) -> float:
    value = raw.get("ep_overlap_ratio", fields.get("ep_overlap_ratio", _NO_EP_OVERLAP))
    try:
        if not isinstance(value, (str, int, float)):
            raise TypeError(f"cannot convert {type(value).__name__} to float")
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelingError("ep_overlap_ratio_invalid") from exc
    if not math.isfinite(result) or not 0.0 <= result < 1.0:
        raise ModelingError("ep_overlap_ratio_must_be_in_0_1")
    return result


def _scopes(raw: Mapping[str, JsonValue], layer_scope: str) -> bool:
    scopes = raw.get("layer_scopes")
    if scopes is None:
        return True
    if (not isinstance(scopes, (list, tuple)) or not scopes
            or any(scope not in {"body", "draft"} for scope in scopes)):
        raise ModelingError("moe_transport_layer_scopes_require_declared_model_scopes")
    return layer_scope in scopes


def _mode(raw: Mapping[str, JsonValue]) -> str:
    mode = raw.get("mode", "alltoall")
    if not isinstance(mode, str) or mode not in {"alltoall", "ep_alltoall"}:
        raise ModelingError(f"moe_transport_mode_unsupported:{mode!r}")
    return mode


def _transport_sharding_overrides(runtime: Software | None) -> dict[str, JsonValue]:
    """Project typed MoE transport overrides from ``Software.sharding_overrides``."""
    if runtime is None:
        return {}
    sharding = runtime.sharding_overrides
    overrides: dict[str, JsonValue] = {}
    if sharding.eplb_peak_to_avg.present:
        overrides["eplb_peak_to_avg"] = sharding.eplb_peak_to_avg.value
    if sharding.ep_overlap_ratio.present:
        overrides["ep_overlap_ratio"] = sharding.ep_overlap_ratio.value
    if sharding.moe_dispatch_quantization:
        overrides["moe_dispatch_quantization"] = sharding.moe_dispatch_quantization
    return overrides


def _ranks_per_node(raw: Mapping[str, JsonValue], runtime_ranks_per_node: int) -> int:
    if "ranks_per_node" not in raw:
        if runtime_ranks_per_node < 0:
            raise ModelingError("moe_transport_ranks_per_node_invalid")
        return runtime_ranks_per_node
    value = raw["ranks_per_node"]
    if value in (None, 0, "0"):
        return 0
    try:
        if not isinstance(value, (str, int, float)):
            raise TypeError(f"cannot convert {type(value).__name__} to int")
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ModelingError("moe_transport_ranks_per_node_invalid") from exc
    if result < 1:
        raise ModelingError("moe_transport_ranks_per_node_invalid")
    return result


@dataclass(frozen=True)
class Transport:
    """Validated orthogonal representation choices for one physical transport."""

    kind: str
    payload_dtype: str
    scale_dtype: str
    scale_granularity: str
    histogram_dtype: str
    dispatch_dtype: str = "int8"
    scale_group: int = 0
    eplb_peak_to_avg: float = 1.0
    ep_transport_mode: bool = False
    ep_overlap_ratio: float = 0.0
    ranks_per_node: int = 0
    scale_pack: int = 1

    @property
    def payload_bytes(self) -> float:
        return dtype_bytes(self.payload_dtype)

    @property
    def return_bytes(self) -> float:
        return dtype_bytes("bf16")

    @property
    def quantized(self) -> bool:
        return self.dispatch_dtype not in {"bf16", "fp16"}

    @property
    def mxfp8(self) -> bool:
        return self.dispatch_dtype in _MXFP8

    @property
    def fp8(self) -> bool:
        return self.dispatch_dtype in _FP8

    @property
    def inline_scales(self) -> bool:
        """ALLTOALL sends scales in a separate collective from payload."""
        return False

    def scale_bytes(self, width: int) -> float:
        if not self.quantized:
            return 0.0
        if self.scale_group:
            _, count = scale_tensor_geometry(
                1, width, group=self.scale_group, pack=self.scale_pack)
            return float(count) * dtype_bytes(self.scale_dtype)
        return float(dtype_bytes(self.scale_dtype))

    def row_bytes(self, width: int) -> float:
        """Wire bytes for one payload row (inline scales added only if inline)."""
        return width * self.payload_bytes + (
            self.scale_bytes(width) if self.inline_scales else 0.0)

    def element_bytes(self, width: int) -> float:
        return self.row_bytes(width) / float(width) if width else 0.0

    def format(self, width: int, *, layer_index: int | None = None) -> _TransportFormat:
        """Width-specific declaration used by ``_transport_format``."""
        payload = width * self.payload_bytes
        scales = self.scale_bytes(width)
        return {
            "kind": self.kind,
            "dispatch_dtype": self.dispatch_dtype,
            "payload_dtype": self.payload_dtype,
            "op_dtype": self.payload_dtype,
            "quantized": self.quantized,
            "payload_bytes": float(payload),
            "scale_dtype": self.scale_dtype,
            "scale_group": int(self.scale_group),
            "scale_pack": int(self.scale_pack),
            "scale_bytes": float(scales),
            "row_bytes": float(payload + scales),
            "element_bytes": float((payload + scales) / width) if width else 0.0,
            "combine_dtype": "bf16",
            "eplb_peak_to_avg": self.eplb_peak_to_avg,
            "ep_transport_mode": self.ep_transport_mode,
            "ep_overlap_ratio": self.ep_overlap_ratio,
            "width": int(width),
            "layer_index": (None if layer_index is None else int(layer_index)),
        }


def _parse(
    raw: JsonValue, fields: Mapping[str, JsonValue], layer_scope: str, *, runtime_ranks_per_node: int = 0,
) -> Transport | None:
    """Return a validated transport or ``None`` for options-only declarations."""
    if not isinstance(raw, Mapping):
        raise ModelingError("moe_transport_requires_mapping")
    unknown = set(raw) - set(_CONFIG) - set(_OPTION_KEYS) - {"dispatch_dtype", "scale_group",
                                                             "scale_Group"}
    if unknown:
        raise ModelingError("moe_transport_unknown_fields:" + ",".join(sorted(unknown)))
    if not _scopes(raw, layer_scope):
        return None
    _mode(raw)
    _overlap_ratio(raw, fields)
    _ranks_per_node(raw, runtime_ranks_per_node)
    _eplb_ratio(raw, fields)
    representation = set(raw) & (set(_CONFIG) | {"dispatch_dtype", "scale_group", "scale_Group"})
    if not representation:
        # DeepEP/EPLB execution options can be declared without selecting a
        # quantized payload transport. Graph lowering consumes the options.
        return None
    kind = raw.get("kind", _KIND)
    if not isinstance(kind, str) or kind != _KIND:
        raise ModelingError(f"moe_transport_unsupported:kind={kind!r};expected={_KIND!r}")
    histogram = raw.get("histogram_dtype", "int64")
    if not isinstance(histogram, str) or histogram not in {"int32", "int64"}:
        raise ModelingError(
            f"moe_transport_unsupported:histogram_dtype={histogram!r};expected='int64'")
    declared = raw.get("dispatch_dtype")
    payload = raw.get("payload_dtype")
    if declared is not None:
        dispatch = _normalized_dtype(declared, "moe_transport_unsupported:dispatch_dtype")
        if payload is not None:
            wire = _normalized_dtype(payload, "moe_transport_unsupported:payload_dtype")
            expected = _payload_dtype(dispatch)
            if _payload_dtype(wire) != expected:
                raise ModelingError(
                    "moe_transport_dispatch_payload_conflict:"
                    f"{dispatch}!={payload}")
    else:
        if payload is None:
            dispatch = "int8"
        else:
            normalized = str(payload).strip().lower().replace("-", "_")
            if normalized not in ({"int8"} | _FP8 | _MXFP8):
                raise ModelingError(
                    "moe_transport_unsupported:payload_dtype="
                    f"{payload!r};expected='int8'")
            dispatch = normalized
    quantized = dispatch not in {"bf16", "fp16"}
    wire_dtype = _payload_dtype(dispatch)
    group_raw = raw.get("scale_Group", raw.get("scale_group"))
    if group_raw is not None:
        try:
            if not isinstance(group_raw, (str, int, float)):
                raise TypeError(f"cannot convert {type(group_raw).__name__} to int")
            group = int(group_raw)
        except (TypeError, ValueError) as exc:
            raise ModelingError("moe_transport_scale_group_invalid") from exc
        if group < 1:
            raise ModelingError("moe_transport_scale_group_invalid")
    elif dispatch in _MXFP8:
        group = _MX_SCALE_GROUP_SIZE
    else:
        group = 0
    scale_pack = 1
    if not quantized:
        if group:
            raise ModelingError("moe_transport_unquantized_payload_has_no_scales")
        scale_dtype, granularity = "", "none"
    elif dispatch in _MXFP8:
        if group != _MX_SCALE_GROUP_SIZE:
            raise ModelingError(
                f"moe_transport_mxfp8_requires_block32_scale_group:{group}")
        scale_dtype = str(raw.get("scale_dtype", "fp8_e8m0")).strip().lower()
        granularity = str(raw.get("scale_granularity", "block")).strip().lower()
        if scale_dtype not in {"fp8_e8m0", "e8m0"}:
            raise ModelingError(
                f"moe_transport_unsupported:scale_dtype={scale_dtype!r};"
                "expected='fp8_e8m0'")
        if granularity not in {"block", "block32", "group"}:
            raise ModelingError("moe_transport_mxfp8_requires_block_scale_granularity")
        scale_pack = _MX_SCALE_PACK
    else:
        scale_dtype = str(raw.get("scale_dtype", _PER_TOKEN_SCALE_DTYPE)).strip().lower()
        granularity = str(raw.get("scale_granularity", "row")).strip().lower()
        if scale_dtype not in {"fp32", "float32"}:
            raise ModelingError(
                f"moe_transport_unsupported:scale_dtype={scale_dtype!r};"
                "expected='fp32'")
        if granularity not in {"row", "per_row"}:
            raise ModelingError("moe_transport_int8_requires_row_scale_granularity")
    return Transport(
        kind=kind, payload_dtype=wire_dtype, scale_dtype=scale_dtype,
        scale_granularity=granularity, histogram_dtype=histogram,
        dispatch_dtype=dispatch, scale_group=group, scale_pack=scale_pack,
        eplb_peak_to_avg=_eplb_ratio(raw, fields),
        ep_transport_mode=_mode(raw) == "ep_alltoall",
        ep_overlap_ratio=_overlap_ratio(raw, fields),
        ranks_per_node=_ranks_per_node(raw, runtime_ranks_per_node),
    )


def default_dispatch_spec(
    model: ModelSpec, plan: LayerPlan | None = None, width: int | None = None,
) -> _DispatchSpec:
    """Resolve the vllm-ascend dispatch wire format from the routed-expert quant spec."""
    from mindie_agent.sim.catalog.ops import activation_scales, compute_dtype_for

    scope = plan.scope if plan is not None else "body"
    latent = int(
        width
        or (plan.expert_latent_size if plan is not None else 0)
        or model.hidden_size
    )
    combine_dtype = model.activation_dtype
    combine_row_bytes = float(latent * dtype_bytes(combine_dtype))
    if scope in model.quant.value.exclusions:
        return {
            "dispatch_dtype": combine_dtype,
            "payload_dtype": combine_dtype,
            "combine_dtype": combine_dtype,
            "quantized": False,
            "scale_dtype": "",
            "scale_group": 0,
            "payload_bytes_per_row": combine_row_bytes,
            "scale_bytes_per_row": 0.0,
            "dispatch_row_bytes": combine_row_bytes,
            "combine_row_bytes": combine_row_bytes,
            "element_bytes": float(dtype_bytes(combine_dtype)),
        }
    from mindie_agent.sim.catalog.quant import projection_quant
    layer_quant = projection_quant(model.quant.value, plan) if plan is not None else model.quant.value
    quant = layer_quant.for_category("routed_expert")
    _, act = compute_dtype_for(quant, "routed_expert")
    if act in _FP4:
        # MXFP4 is a 0.5 B E2M1 payload plus one E8M0 byte per 32-element
        # block.  dtype_bytes('mxfp4') already includes that scale byte, so
        # the typed exchange must split it back out instead of publishing one
        # mixed payload row with no separate scale ledger.
        group = int(quant.activation_group_size
                    or quant.expert_block or _MX_SCALE_GROUP_SIZE)
        scale_format = str(quant.activation_scale_format
                           or quant.scale_format)
        pack = int(quant.activation_scale_pack or 1)
        _, packed_count = scale_tensor_geometry(1, latent, group=group, pack=pack)
        scale_bytes_per_row = (
            float(packed_count * dtype_bytes(scale_format))
            if scale_format else 0.0)
        payload_bytes_per_row = float(latent * dtype_bytes("fp4_e2m1"))
    elif act in _MXFP8:
        # MXFP8 is a 1 B E4M3 payload plus one E8M0 byte per 32-element block;
        # strip the scale already folded into dtype_bytes('mxfp8').
        group, scale_format, _, scale_bytes_per_row = activation_scales(
            quant, act, 1, latent)
        pack = int(quant.activation_scale_pack or 1)
        payload_bytes_per_row = float(latent * dtype_bytes("fp8_e4m3"))
    else:
        group, scale_format, _, scale_bytes_per_row = activation_scales(
            quant, act, 1, latent)
        pack = int(quant.activation_scale_pack or 1)
        payload_bytes_per_row = float(latent * dtype_bytes(act))
    quantized = act not in {"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"}
    is_mxfp8_block = (
        act in (_MXFP8 | {"fp8", "fp8_e4m3"})
        and group == _MX_SCALE_GROUP_SIZE
        and scale_format in {"fp8_e8m0", "e8m0"}
    )
    if is_mxfp8_block:
        dispatch_dtype = "mxfp8"
        if pack < _MX_SCALE_PACK:
            pack = _MX_SCALE_PACK
            _, packed_count = scale_tensor_geometry(
                1, latent, group=group, pack=pack,
            )
            scale_bytes_per_row = float(packed_count * dtype_bytes(scale_format))
    else:
        dispatch_dtype = act
    dispatch_row_bytes = payload_bytes_per_row + (float(scale_bytes_per_row) if quantized else 0.0)
    return {
        "dispatch_dtype": dispatch_dtype,
        "payload_dtype": _payload_dtype(act),
        "combine_dtype": combine_dtype,
        "quantized": quantized,
        "scale_dtype": scale_format if quantized else "",
        "scale_group": int(group) if quantized else 0,
        "scale_pack": int(pack) if quantized else 1,
        "payload_bytes_per_row": payload_bytes_per_row,
        "scale_bytes_per_row": float(scale_bytes_per_row) if quantized else 0.0,
        "dispatch_row_bytes": dispatch_row_bytes,
        "combine_row_bytes": combine_row_bytes,
        "element_bytes": dispatch_row_bytes / float(latent) if latent > 0 else float(dtype_bytes(act)),
    }


@dataclass(frozen=True, slots=True)
class AllGatherQuantization:
    payload_dtype: str
    scale_dtype: str
    group: int
    pack: int


def allgather_input_quantization(model: ModelSpec, plan: LayerPlan) -> AllGatherQuantization | None:
    """EP-SP gathers a separately quantized activation and row scales."""
    if not model.quant.present:
        return None
    dispatch = default_dispatch_spec(model, plan=plan, width=model.hidden_size)
    if not dispatch["quantized"] or not dispatch["scale_dtype"] or not dispatch["scale_group"]:
        return None
    # ModelSlim FP8 block quantization belongs to apply_gmm1 after routing.
    # EP prepare gathers quantized FP8 only with MX (group-32 E8M0) scales.
    if dispatch["dispatch_dtype"] in _FP8:
        return None
    return AllGatherQuantization(
        dispatch["payload_dtype"], dispatch["scale_dtype"], dispatch["scale_group"], dispatch.get("scale_pack", 1),
    )


def _ssa_role(phase: str) -> LogicalRole:
    match phase:
        case (
            "prefill" | "decode" | "mixed" | "denoise"
            | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify"
        ):
            return phase
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def default_exchange_contract_logical(
    model: ModelSpec, runtime: Software | None, plan: LayerPlan, transport: Transport | None,
    latent: int, *, ep: int = 1, prefix: str = "", stage: int = 0,
    requests: tuple[str, ...] = (), pack: LogicalOpNode | None = None, tokens: float = 0,
    partitions: int = 1, mode: str = "decode",
) -> tuple[float, float, _ExchangeConfigPairs, _ExchangeConfigPairs, LogicalOpNode | None]:
    """Resolve row widths, format declarations, and pure SSA pack-quantize node."""
    default_row = float(latent * dtype_bytes(model.activation_dtype))
    follow = (
        transport is None and ep > 1 and runtime is not None
        and runtime.sharding_overrides.moe_dispatch_quantization == "routed_expert"
    )
    if not follow:
        return default_row, default_row, (), (), None
    spec = default_dispatch_spec(model, plan=plan, width=latent)
    d_row, c_row = float(spec["dispatch_row_bytes"]), float(spec["combine_row_bytes"])
    if not spec["quantized"]:
        return d_row, c_row, (), (), None
    row_fmt: _ExchangeConfigPairs = (("peer_traffic_row_format", {"forward_bytes": int(round(d_row)), "reverse_bytes": int(round(c_row))}),)
    raw_scale_pack = spec.get("scale_pack")
    raw_pack = 1 if raw_scale_pack is None else raw_scale_pack
    d_meta: _ExchangeConfigPairs = (
        ("dispatch_dtype", spec["dispatch_dtype"]), ("payload_dtype", spec["payload_dtype"]),
        ("scale_dtype", spec["scale_dtype"]), ("scale_group", spec["scale_group"]),
        ("scale_pack", raw_pack),
        ("row_bytes", d_row),
    ) + row_fmt
    c_meta: _ExchangeConfigPairs = (
        ("dispatch_dtype", spec["dispatch_dtype"]), ("combine_dtype", spec["combine_dtype"]),
        ("payload_dtype", spec["combine_dtype"]), ("row_bytes", c_row),
    ) + row_fmt
    pack_quant: LogicalOpNode | None = None
    if pack is not None and tokens > 0:
        rows = transport_source_rows(tokens, plan.top_k, partitions)
        rows_int = ceil_rows(rows)
        group = spec["scale_group"] or latent
        scale_pack = int(raw_pack or 1)
        scale_bytes = rows * spec["scale_bytes_per_row"]
        scale_shape, _ = scale_tensor_geometry(rows_int, latent, group=group, pack=scale_pack)
        pack_dt = node_primary_dtype(pack)
        payload_dt = parse_dtype_code(spec["payload_dtype"])
        scale_dt = parse_dtype_code(spec["scale_dtype"])
        builder = LogicalGraphBuilder(
            layer_idx=plan.index, role=_ssa_role(mode), stage=stage, requests=requests,
        )
        src = builder.input("x", (rows_int, latent), pack_dt, producer=NodeId(pack.op_id))
        if scale_pack > 1 or spec["scale_dtype"] in {"fp8_e8m0", "e8m0"}:
            builder.dynamic_mx_quant(
                src, dtype=payload_dt, scale_dtype=scale_dt, group=group, pack=scale_pack,
                name=prefix + ".pack.quantize",
            )
        else:
            builder.dynamic_quant(
                src, dtype=payload_dt, scale_dtype=scale_dt, group=group, pack=scale_pack,
                name=prefix + ".pack.quantize",
            )
        (emitted,) = builder.emit_logical_nodes(stage=stage, requests=requests)
        pack_quant = replace(
            emitted,
            ports=EMPTY_OP_PORT_CONTRACT,
            quant=OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(pack_dt.value)),
                output_format=Slot.of(op_enums.parse_numeric_format(spec["payload_dtype"])),
                activation_group_size=Slot.of(group),
                activation_scale_format=Slot.of(op_enums.parse_scale_format(spec["scale_dtype"])),
                activation_scale_shape=Slot.of(scale_shape),
                activation_scale_bytes=Slot.of(scale_bytes),
                quantization_scope=Slot.of("moe_dispatch_expert_input"),
            ),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("quantize"))),
                token_work=OpTokenWorkContract(source_rows=Slot.of(rows)),
            ),
        )
    return d_row, c_row, d_meta, c_meta, pack_quant


def select(runtime: Software | None, *, layer_scope: str = "body") -> Transport | None:
    """Return the explicit transport declaration or ``None`` when absent."""
    kernels = runtime.kernels if runtime is not None else {}
    raw = kernels.get(_SELECTOR)
    if raw is None:
        return None
    fields = _transport_sharding_overrides(runtime)
    rpn = runtime.sharding_overrides.ep_ranks_per_node if runtime is not None else 0
    return _parse(raw, fields, layer_scope, runtime_ranks_per_node=rpn)


def _transport_format(case: Case | Mapping[str, JsonValue], layer: LayerPlan, width: int) -> _TransportFormat:
    """Resolve the declared dispatch format for one layer and hidden width.

    Delegates directly to :func:`select` and :func:`default_dispatch_spec` so
    format queries and lowered graphs never diverge.
    """
    if isinstance(case, Mapping):
        from mindie_agent.sim.prediction.structure import parse_case
        parsed = parse_case(case)
    else:
        parsed = case
    runtime = parsed.runtime
    layer_scope = layer.scope
    selected = select(runtime, layer_scope=layer_scope)
    if selected is not None:
        return selected.format(width, layer_index=layer.index)
    raw_config = runtime.kernels.get(_SELECTOR) if runtime is not None else None
    raw = raw_config if isinstance(raw_config, Mapping) else {}
    fields = _transport_sharding_overrides(runtime)
    in_scope = _scopes(raw, layer_scope) if raw else True
    ep_alltoall = runtime.sharding_overrides.enable_ep_alltoall if runtime is not None else False
    rpn = runtime.sharding_overrides.ep_ranks_per_node if runtime is not None else 0
    ep_transport_mode = (_mode(raw) == "ep_alltoall" or ep_alltoall) if in_scope else False
    eplb = _eplb_ratio(raw, fields) if in_scope else 1.0
    overlap = _overlap_ratio(raw, fields) if in_scope else 0.0
    ranks = _ranks_per_node(raw, rpn) if in_scope else 0
    ep = runtime.parallel.ep if runtime is not None else 1
    if fields.get("moe_dispatch_quantization") == "routed_expert" and ep > 1:
        spec = default_dispatch_spec(parsed.model, plan=layer, width=width)
        return {
            "kind": _KIND,
            "dispatch_dtype": spec["dispatch_dtype"],
            "payload_dtype": spec["payload_dtype"],
            "op_dtype": spec["payload_dtype"],
            "quantized": bool(spec["quantized"]),
            "payload_bytes": float(spec["payload_bytes_per_row"]),
            "scale_dtype": spec["scale_dtype"],
            "scale_group": int(spec["scale_group"]),
            "scale_pack": int(spec.get("scale_pack", 1) or 1),
            "scale_bytes": float(spec["scale_bytes_per_row"]),
            "row_bytes": float(spec["dispatch_row_bytes"]),
            "element_bytes": float(spec["element_bytes"]),
            "combine_dtype": spec["combine_dtype"],
            "eplb_peak_to_avg": eplb,
            "ep_transport_mode": ep_transport_mode,
            "ep_overlap_ratio": overlap,
            "width": int(width),
            "layer_index": (None if layer.index is None else int(layer.index)),
        }
    act_dtype = _canonical_dtype(parsed.model.activation_dtype)
    fallback = Transport(
        kind=_KIND, payload_dtype=act_dtype, scale_dtype="",
        scale_granularity="none",
        histogram_dtype=str(raw.get("histogram_dtype", "int64")),
        dispatch_dtype=act_dtype, scale_group=0,
        eplb_peak_to_avg=eplb,
        ep_transport_mode=ep_transport_mode,
        ep_overlap_ratio=overlap,
        ranks_per_node=ranks,
        scale_pack=1,
    )
    return fallback.format(width, layer_index=layer.index)


def validate_contract(model: ModelSpec, plan: LayerPlan, transport: Transport | None = None) -> None:
    """Reject expert representations this selected transport cannot honor."""
    from mindie_agent.sim.catalog.quant import projection_quant
    layer_quant = projection_quant(model.quant.value, plan) if plan is not None else model.quant.value
    quant = layer_quant.for_category("routed_expert")
    weight_format = quant.format_for("routed_expert")
    width = plan.expert_latent_size or model.hidden_size
    if transport is not None and transport.mxfp8:
        if weight_format not in {"fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8",
                                 "mx_fp8", "mxfp8_e4m3", "mxfp4"}:
            raise ModelingError(
                "moe_transport_mxfp8_requires_fp8_expert_weights:"
                f"{weight_format}")
        group = quant.activation_group_size or transport.scale_group
        scale_format = quant.activation_scale_format or "fp8_e8m0"
        scale_pack = int(quant.activation_scale_pack or 1)
        if group not in (0, transport.scale_group):
            raise ModelingError(
                "moe_transport_mxfp8_requires_block32_activation:"
                f"group={group}")
        if scale_format not in {"fp8_e8m0", "e8m0"}:
            raise ModelingError(
                "moe_transport_mxfp8_requires_e8m0_scales:"
                f"{scale_format}")
        if scale_pack != transport.scale_pack:
            raise ModelingError(
                "moe_transport_mxfp8_requires_packed_e8m0_scales:"
                f"pack={scale_pack}!={transport.scale_pack}")
        return
    if transport is not None and transport.fp8:
        if weight_format not in {"fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8",
                                 "mx_fp8", "mxfp8_e4m3", "mxfp4"}:
            raise ModelingError(
                "moe_transport_fp8_requires_fp8_expert_weights:"
                f"{weight_format}")
        return
    if transport is not None and not transport.quantized:
        return
    if model.activation_dtype != "bf16":
        raise ModelingError("moe_transport_initial_branch_requires_bf16_activations")
    # W8A8 and W4A8 both expose INT8 dynamic activations; the packed weight
    # differs but the communicated expert input does not.
    if weight_format not in {"int8", "w8a8", "int4", "w4a8"}:
        raise ModelingError(
            "moe_transport_requires_int8_activations:"
            f"{weight_format}")
    quant_group = quant.activation_group_size or width
    transport_group = (transport.scale_group if transport is not None else 0) or width
    group = min(quant_group, transport_group)
    if group < width:
        raise ModelingError(
            "moe_transport_requires_row_scale_width:"
            f"group={group}<row={width}")
    if quant.activation_scale_format not in {"fp32", "float32"}:
        raise ModelingError(
            "moe_transport_requires_fp32_row_scales:"
            f"{quant.activation_scale_format}")
