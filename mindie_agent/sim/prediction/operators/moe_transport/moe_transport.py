# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicitly selected MoE dispatch/combine transport formats and EPLB scaling.

[Role] Build the local expert histogram, dynamic producer, split/block scale and
  payload exchanges and the transposed BF16 return for the selected ALLTOALL
  transport branch. Also expose the declared INT8/FP8/MXFP8 row format and the
  optional EPLB peak-to-average load ratio.
[Invariants] The selector is an explicit physical branch, never a model name.
  Tokens are counted once per local assignment; an explicit TP caller already
  owns its local rows, otherwise ``min(tp, ep)`` partitions them once.
  Histogram entry bytes are never TP-shrunk. The return ledger transposes source
  row counts and then applies BF16 row width. MXFP8 is 32 E4M3 payload elements
  plus one E8M0 block-32 scale byte (33/32 B per element, including its scale).
  Unsupported selectors or expert representations raise; no fallback is used.
[Timeouts & Locks] Bounded O(experts + source partitions) construction, no I/O.
[Side-Effect Policy] Returns immutable operators and metadata; no device work.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
from typing import Literal

from mindie_agent.sim.catalog.ops import comm_op, vector_op
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from .moe_transport_exchange import (
    _EXPERT_ROW_FORMAT,
    _PeerRouteId,
    _ceil_rows,
    _peer_metadata,
    _peer_payload,
    _routing_peer_counts,
    _token_route_from_op,
    combine,
    combine_unorder,
    dispatch,
    plain_combine,
    plain_dispatch,
    receive_reorder,
)

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
_VLLM_ASCEND_REVISION = "175ef4d49c2072f9233619636f0309f4f88b4e2c"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-ascend",
        revision=_VLLM_ASCEND_REVISION,
        relative_path="vllm_ascend/ops/fused_moe/token_dispatcher.py",
        source_sha256="6126304014959e8c52d87284ccac078f7622a6d72c7a7fc8be25929dfe644cfb",
    ),
    SourceRef(
        repository="vllm-ascend",
        revision=_VLLM_ASCEND_REVISION,
        relative_path="vllm_ascend/ops/fused_moe/prepare_finalize.py",
        source_sha256="88560c839172f5b433753c796d17a5d41278204f33b2e9ca9d4b2af9ccbe16d8",
    ),
    SourceRef(
        repository="vllm-ascend",
        revision=_VLLM_ASCEND_REVISION,
        relative_path="vllm_ascend/ops/fused_moe/moe_comm_method.py",
        source_sha256="b785ade12a81349d01d4806c95ab17d37537db9548b3aae492135c8f4318fe39",
    ),
)

_SELECTOR = "moe_transport"
_KIND = "separate_quantized_payload"
_MX_SCALE_GROUP_SIZE = 32
_MX_SCALE_PACK = 2
_QUANT_OPS_PER_ELEMENT = 4
_QUANT_SCALE_OPS_PER_GROUP = 3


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
_EXPERT_ID_DTYPE = "int32"
_EXPERT_ID_BYTES = dtype_bytes(_EXPERT_ID_DTYPE)
_MXFP8 = frozenset({"mxfp8", "mx_fp8", "mxfp8_e4m3"})
_FP8 = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2"})
# Packed FP4 payloads.  ``dtype_bytes('mxfp4')`` already folds the one E8M0
# block byte per 32 elements into the row width; a typed exchange must keep
# the 0.5 B payload and the separate scale byte as distinct ledgers.
_FP4 = frozenset({"fp4", "fp4_e2m1", "mxfp4", "mx_fp4", "mxfp4_e2m1"})
_DISPATCH_DTYPES = frozenset({"bf16", "fp16", "int8"}) | _FP8 | _MXFP8
_OPTION_KEYS = frozenset({
    "layer_scopes", "mode", "deepep_overlap_ratio", "eplb_peak_to_avg",
    "ep_ratio", "ranks_per_node",
})
_CONFIG = {
    "kind": _KIND,
    "payload_dtype": "int8",
    "scale_dtype": "fp32",
    "scale_granularity": "row",
    "histogram_dtype": "int64",
}


_FLOAT_DTYPE_ALIASES = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
}


def _canonical_dtype(value: str) -> str:
    text = str(value).strip().lower().replace("-", "_")
    return _FLOAT_DTYPE_ALIASES.get(text, text)


def _normalized_dtype(value, reason):
    text = _canonical_dtype(value)
    if text not in _DISPATCH_DTYPES:
        raise ModelingError(f"{reason}:{value!r}")
    return text


def _payload_dtype(dispatch_dtype):
    return "fp8_e4m3" if (dispatch_dtype in _MXFP8 or dispatch_dtype == "fp8") else dispatch_dtype


def _eplb_ratio(raw, metadata):
    value = raw.get("eplb_peak_to_avg", raw.get("ep_ratio",
                  metadata.get("eplb_peak_to_avg", 1.0)))
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelingError("moe_transport_eplb_peak_to_avg_invalid") from exc
    if not math.isfinite(result) or result < 1.0:
        raise ModelingError("moe_transport_eplb_peak_to_avg_must_be_at_least_one")
    return result


def _overlap_ratio(raw, metadata):
    value = raw.get("deepep_overlap_ratio", metadata.get("deepep_overlap_ratio", 0.0))
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelingError("deepep_overlap_ratio_invalid") from exc
    if not math.isfinite(result) or not 0.0 <= result < 1.0:
        raise ModelingError("deepep_overlap_ratio_must_be_in_0_1")
    return result


def _scopes(raw, layer_scope):
    scopes = raw.get("layer_scopes")
    if scopes is None:
        return True
    if (not isinstance(scopes, (list, tuple)) or not scopes
            or any(scope not in {"body", "draft"} for scope in scopes)):
        raise ModelingError("moe_transport_layer_scopes_require_declared_model_scopes")
    return layer_scope in scopes


def _mode(raw):
    mode = raw.get("mode", "alltoall")
    if mode not in {"alltoall", "deepep"}:
        raise ModelingError(f"moe_transport_mode_unsupported:{mode!r}")
    return mode


def _ranks_per_node(raw, metadata):
    value = raw.get("ranks_per_node", metadata.get("deepep_ranks_per_node", 0))
    if value in (None, 0, "0"):
        return 0
    try:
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
    deepep_mode: bool = False
    deepep_overlap_ratio: float = 0.0
    ranks_per_node: int = 0
    scale_pack: int = 1

    @property
    def payload_bytes(self):
        return dtype_bytes(self.payload_dtype)

    @property
    def return_bytes(self):
        return dtype_bytes("bf16")

    @property
    def quantized(self):
        return self.dispatch_dtype not in {"bf16", "fp16"}

    @property
    def mxfp8(self):
        return self.dispatch_dtype in _MXFP8

    @property
    def fp8(self):
        return self.dispatch_dtype in _FP8

    @property
    def inline_scales(self):
        """ALLTOALL sends scales in a separate collective from payload."""
        return False

    def scale_bytes(self, width):
        if not self.quantized:
            return 0.0
        if self.scale_group:
            _, count = scale_tensor_geometry(
                1, width, group=self.scale_group, pack=self.scale_pack)
            return float(count) * dtype_bytes(self.scale_dtype)
        return float(dtype_bytes(self.scale_dtype))

    def row_bytes(self, width):
        """Wire bytes for one payload row (inline scales added only if inline)."""
        return width * self.payload_bytes + (
            self.scale_bytes(width) if self.inline_scales else 0.0)

    def element_bytes(self, width):
        return self.row_bytes(width) / float(width) if width else 0.0

    def format(self, width, *, layer_index=None):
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
            "deepep_mode": self.deepep_mode,
            "deepep_overlap_ratio": self.deepep_overlap_ratio,
            "width": int(width),
            "layer_index": (None if layer_index is None else int(layer_index)),
        }


def _parse(raw, metadata, layer_scope):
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
    _overlap_ratio(raw, metadata)
    _ranks_per_node(raw, metadata)
    _eplb_ratio(raw, metadata)
    representation = set(raw) & (set(_CONFIG) | {"dispatch_dtype", "scale_group", "scale_Group"})
    if not representation:
        # DeepEP/EPLB execution options can be declared without selecting a
        # quantized payload transport. Graph lowering consumes the options.
        return None
    kind = raw.get("kind", _KIND)
    if kind != _KIND:
        raise ModelingError(f"moe_transport_unsupported:kind={kind!r};expected={_KIND!r}")
    histogram = raw.get("histogram_dtype", "int64")
    if histogram not in {"int32", "int64"}:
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
        scale_dtype = str(raw.get("scale_dtype", "fp32")).strip().lower()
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
        eplb_peak_to_avg=_eplb_ratio(raw, metadata),
        deepep_mode=_mode(raw) == "deepep",
        deepep_overlap_ratio=_overlap_ratio(raw, metadata),
        ranks_per_node=_ranks_per_node(raw, metadata),
    )


def default_dispatch_spec(model, plan=None, width=None):
    """Resolve the vllm-ascend dispatch wire format from the routed-expert quant spec."""
    from mindie_agent.sim.catalog.ops import activation_scales, compute_dtype_for

    scope = getattr(plan, "scope", "body") if plan is not None else "body"
    latent = int(
        width
        or (getattr(plan, "expert_latent_size", 0) if plan is not None else 0)
        or model.hidden_size
    )
    combine_dtype = model.activation_dtype
    combine_row_bytes = float(latent * dtype_bytes(combine_dtype))
    if scope in model.quant.exclusions:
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
    layer_quant = projection_quant(model.quant, plan) if plan is not None else model.quant
    quant = layer_quant.for_category("routed_expert")
    _, act = compute_dtype_for(quant, "routed_expert")
    if act in _FP4:
        # MXFP4 is a 0.5 B E2M1 payload plus one E8M0 byte per 32-element
        # block.  dtype_bytes('mxfp4') already includes that scale byte, so
        # the typed exchange must split it back out instead of publishing one
        # mixed payload row with no separate scale ledger.
        group = int(getattr(quant, "activation_group_size", 0)
                    or getattr(quant, "expert_block", 0) or _MX_SCALE_GROUP_SIZE)
        scale_format = str(getattr(quant, "activation_scale_format", "")
                           or getattr(quant, "scale_format", ""))
        pack = int(getattr(quant, "activation_scale_pack", 0) or 1)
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
        pack = int(getattr(quant, "activation_scale_pack", 0) or 1)
        payload_bytes_per_row = float(latent * dtype_bytes("fp8_e4m3"))
    else:
        group, scale_format, _, scale_bytes_per_row = activation_scales(
            quant, act, 1, latent)
        pack = int(getattr(quant, "activation_scale_pack", 0) or 1)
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
        "payload_dtype": _payload_dtype(act) if act in _MXFP8 else act,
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


def default_exchange_contract(model, runtime, plan, transport, latent, *,
                              ep=1, prefix="", stage=0, requests=(), pack=None,
                              tokens=0, partitions=1, mode="decode"):
    """Return (dispatch_row_bytes, combine_row_bytes, dispatch_meta, combine_meta, pack_quant_op)."""
    default_row = float(latent * dtype_bytes(model.activation_dtype))
    follow = (
        transport is None and ep > 1
        and dict(getattr(runtime, "metadata", ()) or ()).get("moe_dispatch_quantization")
        == "routed_expert"
    )
    if not follow:
        return default_row, default_row, (), (), None
    spec = default_dispatch_spec(model, plan=plan, width=latent)
    d_row, c_row = float(spec["dispatch_row_bytes"]), float(spec["combine_row_bytes"])
    if not spec["quantized"]:
        return d_row, c_row, (), (), None
    row_fmt = (("peer_traffic_row_format", {"forward_bytes": int(round(d_row)), "reverse_bytes": int(round(c_row))}),)
    d_meta = (
        ("dispatch_dtype", spec["dispatch_dtype"]), ("payload_dtype", spec["payload_dtype"]),
        ("scale_dtype", spec["scale_dtype"]), ("scale_group", spec["scale_group"]),
        ("row_bytes", d_row),
    ) + row_fmt
    c_meta = (
        ("dispatch_dtype", spec["dispatch_dtype"]), ("combine_dtype", spec["combine_dtype"]),
        ("payload_dtype", spec["combine_dtype"]), ("row_bytes", c_row),
    ) + row_fmt
    pack_quant = None
    if pack is not None and tokens > 0:
        rows = source_rows(tokens, plan.top_k, partitions)
        rows_int = _ceil_rows(rows)
        group = spec["scale_group"] or latent
        groups = max(1, math.ceil(latent / group))
        scale_pack = int(spec.get("scale_pack", 1) or 1)
        scale_bytes = rows * spec["scale_bytes_per_row"]
        scale_shape, _ = scale_tensor_geometry(
            rows_int, latent, group=group, pack=scale_pack)
        pack_quant = vector_op(
            op_id=prefix + ".pack.quantize", deps=(pack.op_id,), stage=stage,
            layer=plan.index, requests=requests, elements=rows_int * latent,
            ops_per_element=0,
            vector_ops_override=_QUANT_OPS_PER_ELEMENT * rows * latent + 2 * rows * groups,
            dtype=pack.dtype, family="quantize", phase=mode, recipe="dynamic_quantize",
            shape=(rows_int, latent),
            read_bytes_override=rows * latent * dtype_bytes(pack.dtype),
            write_bytes_override=rows * d_row, returns=("activation_scales",),
            metadata=(
                ("input_format", pack.dtype), ("output_format", spec["payload_dtype"]),
                ("activation_group_size", group), ("activation_scale_format", spec["scale_dtype"]),
                ("activation_scale_shape", scale_shape), ("activation_scale_bytes", scale_bytes),
                ("source_rows", rows), ("quantization_scope", "moe_dispatch_expert_input"),
            ),
        )
    return d_row, c_row, d_meta, c_meta, pack_quant


def select(runtime, *, layer_scope="body"):
    """Return the explicit transport declaration or ``None`` when absent."""
    kernels = getattr(runtime, "kernels", None) or {}
    raw = kernels.get(_SELECTOR)
    if raw is None:
        return None
    metadata = dict(getattr(runtime, "metadata", ()) or ())
    return _parse(raw, metadata, layer_scope)


def _transport_format(case, layer, width):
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
    layer_scope = getattr(layer, "scope", "body")
    selected = select(runtime, layer_scope=layer_scope)
    if selected is not None:
        return selected.format(width, layer_index=getattr(layer, "index", None))
    raw = dict((getattr(runtime, "kernels", None) or {}).get(_SELECTOR) or {})
    metadata = dict(getattr(runtime, "metadata", ()) or ())
    in_scope = _scopes(raw, layer_scope) if raw else True
    deepep_mode = (
        (_mode(raw) == "deepep" or bool(metadata.get("enable_deepep", False)))
        if in_scope else False
    )
    eplb = _eplb_ratio(raw, metadata) if in_scope else 1.0
    overlap = _overlap_ratio(raw, metadata) if in_scope else 0.0
    ranks = _ranks_per_node(raw, metadata) if in_scope else 0
    ep = int(getattr(getattr(runtime, "parallel", None), "ep", 1) or 1)
    if metadata.get("moe_dispatch_quantization") == "routed_expert" and ep > 1:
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
            "deepep_mode": deepep_mode,
            "deepep_overlap_ratio": overlap,
            "width": int(width),
            "layer_index": (None if getattr(layer, "index", None) is None else int(layer.index)),
        }
    act_dtype = _canonical_dtype(getattr(parsed.model, "activation_dtype", "bf16"))
    fallback = Transport(
        kind=_KIND, payload_dtype=act_dtype, scale_dtype="",
        scale_granularity="none",
        histogram_dtype=str(raw.get("histogram_dtype", "int64")),
        dispatch_dtype=act_dtype, scale_group=0,
        eplb_peak_to_avg=eplb,
        deepep_mode=deepep_mode,
        deepep_overlap_ratio=overlap,
        ranks_per_node=ranks,
        scale_pack=1,
    )
    return fallback.format(width, layer_index=getattr(layer, "index", None))


def validate_contract(model, plan, transport=None):
    """Reject expert representations this selected transport cannot honor."""
    from mindie_agent.sim.catalog.quant import projection_quant
    layer_quant = projection_quant(model.quant, plan) if plan is not None else model.quant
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
        scale_pack = int(getattr(quant, "activation_scale_pack", 0) or 1)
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
    scale_format = quant.activation_scale_format or "fp32"
    if group < width:
        raise ModelingError(
            "moe_transport_requires_row_scale_width:"
            f"group={group}<row={width}")
    if scale_format not in {"fp32", "float32"}:
        raise ModelingError(
            "moe_transport_requires_fp32_row_scales:"
            f"{scale_format}")


def source_partitions(parallel):
    """One outgoing assignment partition, independent of ETP expert copies."""
    return min(parallel.tp, parallel.ep)


def source_rows(tokens, top_k, partitions):
    """Logical assignment rows owned by one physical source rank."""
    if tokens < 0 or top_k < 1 or partitions < 1:
        raise ModelingError("moe_transport_source_rows_invalid")
    return tokens * top_k / partitions


def _count_basis(realization):
    if realization is None:
        return "probability_moments"
    return getattr(realization, "basis", "declared_integer_counts")


def histogram(*, prefix, plan, stage, requests, rows, ep, deps,
              ids_producer, realization, mode, transport):
    """Typed local expert histogram, then one count allgather per source."""
    basis = _count_basis(realization)
    count_dtype = transport.histogram_dtype
    count_bytes = dtype_bytes(count_dtype)
    # Global expert totals do not identify any source's histogram. In the
    # supported EP1 explicit realization the source owns the complete count
    # vector; balanced cross-rank destination counts are separate provenance.
    counts = (tuple(realization.expert_rows)
              if basis in {"declared_integer_counts",
                           "explicit_token_routing_integer"} and ep == 1 else None)
    if counts is not None:
        if len(counts) != plan.num_experts or sum(counts) != rows:
            raise ModelingError(
                "moe_transport_explicit_counts_disagree_with_source_rows:"
                f"{sum(counts)}!={rows}")
    count_rows = sum(counts) if counts is not None else rows
    op = vector_op(
        op_id=prefix + ".moe_histogram", deps=(ids_producer,) if ids_producer else (deps,),
        stage=stage, layer=plan.index, requests=requests,
        elements=_ceil_rows(count_rows), ops_per_element=0,
        vector_ops_override=count_rows, dtype=count_dtype, family="histogram",
        phase=mode, recipe="moe_expert_count_histogram", shape=(plan.num_experts,),
        read_bytes_override=count_rows * _EXPERT_ID_BYTES,
        write_bytes_override=plan.num_experts * count_bytes,
        returns=("expert_counts",),
        metadata=(("histogram_dtype", count_dtype), ("topk_ids_producer", ids_producer),
                  ("input_format", _EXPERT_ID_DTYPE), ("output_format", count_dtype),
                  ("source_assignments", count_rows), ("num_experts", plan.num_experts),
                  ("routing_basis", basis), ("counts", counts),
                  ("count_values", "declared_source" if counts is not None
                   else "not_declared"),
                  ("global_expert_counts", tuple(realization.expert_rows)
                   if basis in {"forced_balanced_integer_counts",
                                "explicit_token_routing_integer"} else None),
                  ("count_work", "one_increment_per_source_assignment"),
                  ("includes_zero_count_experts", True)),
    )
    ops = [op]
    gather = None
    if ep > 1:
        gather = replace(comm_op(
            op_id=prefix + ".moe_histogram_gather", deps=(op.op_id,), stage=stage,
            layer=plan.index, requests=requests, family="allgather", phase=mode,
            recipe="ring_allgather", link_bytes=(ep - 1) * plan.num_experts * count_bytes,
            shape=(ep, plan.num_experts),
            metadata=(("group_axis", "ep"), ("steps", ep - 1),
                      ("collective_id", prefix + ".moe_histogram_gather"),
                      ("histogram_dtype", count_dtype),
                      ("traffic_model", "local_expert_count_allgather"),
                      ("histogram_tp_partitioned", False)),
        ), dtype=count_dtype)
        ops.append(gather)
    return ops, gather.op_id if gather else None


def quantize(*, prefix, plan, stage, requests, pack, transport, rows, width,
             partitions, mode):
    """One dynamic payload producer after pack, or None for matching unquantized dtype."""
    if (not transport.quantized
            and _canonical_dtype(pack.dtype) == _canonical_dtype(transport.payload_dtype)):
        return None
    rows_int = _ceil_rows(rows)
    if transport.quantized:
        group = transport.scale_group or width
        groups = max(1, math.ceil(width / group))
        groups_total = rows * groups
        vector = (_QUANT_OPS_PER_ELEMENT * rows * width - groups_total
                  + _QUANT_SCALE_OPS_PER_GROUP * groups_total)
        scale_bytes = rows * transport.scale_bytes(width)
        scale_shape, _ = scale_tensor_geometry(
            rows_int, width, group=group, pack=transport.scale_pack)
        scale_format = transport.scale_dtype
        group_size = group
        write = rows * width * transport.payload_bytes + scale_bytes
    else:
        vector = rows * width
        scale_bytes = 0.0
        scale_shape = ()
        scale_format = ""
        group_size = width
        groups = 0
        write = rows * width * transport.payload_bytes
    routing = _routing_peer_counts(pack)
    token_route = _token_route_from_op(pack)
    routing_metadata = (() if routing is None else (
        ("moe_peer_counts", routing[0]),
        ("moe_peer_rank", routing[1]),
        ("moe_peer_basis", routing[2]),
    )) + ((("moe_token_route", token_route),) if token_route is not None else ())
    op = vector_op(
        op_id=prefix + ".moe_transport_quantize", deps=(pack.op_id,), stage=stage,
        layer=plan.index, requests=requests, elements=rows_int * width,
        ops_per_element=0, vector_ops_override=vector, dtype=pack.dtype,
        family="quantize", phase=mode, recipe="dynamic_quantize",
        shape=(rows_int, width),
        read_bytes_override=rows * width * dtype_bytes(pack.dtype),
        write_bytes_override=write,
        returns=("activation_scales",),
        metadata=(("input_format", pack.dtype), ("output_format", transport.payload_dtype),
                  ("activation_group_size", group_size),
                  ("activation_scale_format", scale_format),
                  ("activation_scale_shape", scale_shape),
                  ("activation_scale_bytes", scale_bytes),
                  ("payload_dtype", transport.payload_dtype),
                  ("dispatch_dtype", transport.dispatch_dtype),
                  ("scale_dtype", transport.scale_dtype),
                  ("scale_granularity", transport.scale_granularity),
                  ("scale_group", group_size if transport.quantized else 0),
                  ("source_rows", rows), ("source_assignments", rows),
                  ("source_assignment_partitions", partitions),
                  ("expected_rows", rows),
                  ("payload_producer", pack.op_id),
                  ("quantization_scope", "moe_transport_expert_input"),
                  ("quantizer_count", 1),
                  ("eplb_peak_to_avg", transport.eplb_peak_to_avg),
                  *routing_metadata,
                  ("formula", ("dynamic_block32_e4m3_e8m0"
                               if transport.mxfp8
                               else "dynamic_per_row_symmetric_int8_fp32"))),
    )
    return op


__all__ = [
    "Transport", "default_dispatch_spec", "select", "_transport_format", "validate_contract",
    "source_partitions", "source_rows", "histogram", "quantize", "dispatch",
    "combine_unorder", "combine", "scale_tensor_geometry",
]
