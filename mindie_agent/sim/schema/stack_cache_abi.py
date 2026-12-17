# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Checkpoint cache-state ABI resolution and index-cache page geometry helpers.

[Role] Resolve per-layer KV, MLA, index, and recurrent ``CacheStateABI`` records
  and validate index-cache manager/kernel block alignment.
[Invariants] Strictly typed cache planes with explicit storage/alignment rules.
[Timeouts & Locks] Pure deterministic geometry calculations; no I/O or locks.
[Side-Effect Policy] Strictly immutable records.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.cache_abi import CachePlacementRule, CachePlaneABI, CacheStateABI
from mindie_agent.sim.ir.op_enums import parse_deployment_role, parse_execution_phase
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from .checkpoint import CacheQuantRule, CheckpointQuantMap
from .common import ModelingError, _text, dtype_bytes
from .model import LayerPlan
from .parallel import ParallelSpec, local_kv_heads
from .stack_admission import (
    INDEX_KERNEL_BLOCK_ALIGN,
    INDEX_KERNEL_BLOCK_MAX,
    AllocationFrequency,
    CacheComponentRole,
    CachePlaneKind,
    CacheScope,
)
from .stack_admission import (
    nonneg_int as _nonneg_int,
)
from .stack_admission import (
    pos_int as _pos_int,
)

_DEFAULT_KV_BLOCK_SIZE = 128
_MX_BLOCK_ELEMENTS = 32
_MX_KV_SCALE_VALUES_PER_GROUP = 2
_MX_KV_NZ_DIM_FRAG = 32
_MX_K_SCALE_NZ_TOKEN_FRAG = 16
_MX_V_SCALE_NZ_DIM_FRAG = 16
_MLA_SCALE_GROUP_SIZE = 128
_FP32_SCALE_BYTES = 4
_E8M0_SCALE_BYTES = 1
_DEFAULT_CONV_KERNEL_SIZE = 4
_DEFAULT_LINEAR_HEAD_DIM = 128
_MIN_CONV_KERNEL_SIZE = 2
_LINEAR_ATTENTION_KINDS = frozenset({
    "kda", "gdn", "mamba", "gla", "deltanet", "lightning", "retnet",
})

_FLOAT_CACHE_DTYPES = {
    "BF16": "bf16", "BFLOAT16": "bf16",
    "FP16": "fp16", "FLOAT16": "fp16",
    "FP32": "fp32", "FLOAT32": "fp32",
}
_STATIC_INT8_CACHE = {"C8", "KV_C8", "INT8", "INT8_SYM", "FAQUANT", "FAKQUANT"}
_DYNAMIC_INT8_CACHE = frozenset({
    "INT8_DYNAMIC",
    "QK_INT8_DYNAMIC",
    "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
})
_FP8_CACHE = {"FP8", "FP8_DYNAMIC", "FP8_E4M3", "FP8_E5M2"}
_MX_CACHE = {"MXFP8", "MXFP8_DYNAMIC", "W8A8_MXFP8"}
_MX_GQA_PACKET_TAGS = frozenset({
    "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL",
    "MXFP8_KV",
    "MXFP8_PER_CHANNEL",
})


def _cache_dtype(tag: str, native_dtype: str) -> str:
    if tag in {"", "AUTO", "NONE", "FLOAT"}:
        return native_dtype
    if tag in _FLOAT_CACHE_DTYPES:
        return _FLOAT_CACHE_DTYPES[tag]
    if tag in _STATIC_INT8_CACHE or tag in _DYNAMIC_INT8_CACHE:
        return "int8"
    if tag in _FP8_CACHE or tag in _MX_CACHE or tag in _MX_GQA_PACKET_TAGS:
        return "fp8_e5m2" if tag == "FP8_E5M2" else "fp8_e4m3"
    raise ModelingError(f"unknown_checkpoint_cache_tag:{tag}")


def validate_checkpoint_cache_tags(checkpoint: CheckpointQuantMap, native_dtype: str) -> None:
    for tag in checkpoint.cache_rule.declared_tags:
        _cache_dtype(tag.strip().upper(), native_dtype)


def _plane(name: str, kind: CachePlaneKind, axes: tuple[str, ...], shape: tuple[int, ...],
           dtype: str | DTypeCode, frequency: AllocationFrequency, *, group_axes: tuple[int, ...] = (),
           group_extents: tuple[int, ...] = ()) -> CachePlaneABI:
    return CachePlaneABI(name, kind, axes, shape, shape, parse_dtype_code(dtype), allocation_frequency=frequency,
                         write_trigger="load" if frequency in {"checkpoint", "layer"} else "append",
                         group_axes=group_axes, group_extents=group_extents)


def _mxfp8_page(heads: int, block: int, kd: int, vd: int) -> tuple[CachePlaneABI, ...]:
    group = _MX_BLOCK_ELEMENTS
    pair = _MX_KV_SCALE_VALUES_PER_GROUP
    for value, alignment, axis in ((block, group * pair, "block"), (kd, group * pair, "k_dim"),
                                   (vd, _MX_KV_NZ_DIM_FRAG, "v_dim")):
        if value <= 0 or value % alignment:
            raise ModelingError(f"mxfp8_kv_{axis}_not_aligned:{value}%{alignment}")
    frag = _MX_KV_NZ_DIM_FRAG
    kt = _MX_K_SCALE_NZ_TOKEN_FRAG
    vc = _MX_V_SCALE_NZ_DIM_FRAG
    planes = (
        CachePlaneABI("k_payload", "payload", ("head", "token", "dim"), (heads, block, kd),
                      (heads, kd // frag, block, frag), DTypeCode.FP8_E4M3, layout="PA_NZ", alignment=frag),
        CachePlaneABI("k_scale", "scale", ("head", "token", "group"), (heads, block, kd // group),
                      (heads, block // kt, kd // (group * pair), kt, pair), DTypeCode.FP8_E8M0, layout="PA_NZ",
                      group_axes=(2,), group_extents=(group,), scale_dtype=DTypeCode.FP8_E8M0, alignment=kt),
        CachePlaneABI("v_payload", "payload", ("head", "token", "dim"), (heads, block, vd),
                      (heads, vd // frag, block, frag), DTypeCode.FP8_E4M3, layout="PA_NZ", alignment=frag),
        CachePlaneABI("v_scale", "scale", ("head", "dim", "block_group"), (heads, vd, block // group),
                      (heads, vd // vc, block // (group * pair), vc, pair), DTypeCode.FP8_E8M0, layout="PA_NZ",
                      group_axes=(2,), group_extents=(group,), scale_dtype=DTypeCode.FP8_E8M0, alignment=vc,
                      write_trigger="page_reassign"),
    )
    offset = 0
    pitch = sum(p.exact_bytes() for p in planes)
    packet = []
    for plane in planes:
        packet.append(replace(plane, offset_in_page=offset, page_pitch=pitch))
        offset += plane.exact_bytes()
    return tuple(packet)


def _cache_scale_family(tag: str) -> str:
    upper = tag.strip().upper()
    if upper in _MX_CACHE or upper in _MX_GQA_PACKET_TAGS:
        return "mx"
    if upper in _FP8_CACHE:
        return "fp8"
    if upper in _STATIC_INT8_CACHE or upper == "INT8_DYNAMIC":
        return "int8"
    return "float"


def _effective_cache_scale_dtype(
    tag: str,
    global_tag: str,
    declared_scale: str,
    default_scale: str,
) -> str:
    if tag in _MX_CACHE:
        return "e8m0"
    if declared_scale and (
        not global_tag.strip()
        or _cache_scale_family(tag) == _cache_scale_family(global_tag)
    ):
        return declared_scale
    return default_scale


def _resolve_gqa_kv_planes(plan: LayerPlan, tag: str, rule: CacheQuantRule, native_dtype: str,
                           heads: int, tp: int, block: int) -> tuple[CachePlaneABI, ...]:
    kd, vd = plan.head_dim, plan.v_head_dim or plan.head_dim
    if tag in _MX_GQA_PACKET_TAGS:
        return _mxfp8_page(heads, block, kd, vd)
    dtype = _cache_dtype(tag, native_dtype)
    sides = (("k", kd), ("v", vd))
    if (tag in {"", "AUTO", "NONE", "FLOAT"} or tag in _FLOAT_CACHE_DTYPES) and kd == vd:
        return (_plane("kv_payload", "payload", ("kv", "head", "token", "dim"),
                       (2, heads, block, kd), dtype, "page"),)
    planes = [_plane(f"{side}_payload", "payload", ("head", "token", "dim"),
                     (heads, block, width), dtype, "page") for side, width in sides]
    if tag in _STATIC_INT8_CACHE:
        scale = _effective_cache_scale_dtype(tag, rule.kv_tag, rule.kv_scale_dtype, "fp32")
        offset = _effective_cache_scale_dtype(tag, rule.kv_tag, rule.kv_offset_dtype, "int8")
        aux_kinds: tuple[tuple[CachePlaneKind, str], ...] = (("scale", scale), ("offset", offset))
        for kind, dt in aux_kinds:
            if dt != "none":
                planes.extend(_plane(f"{side}_{kind}", kind, ("head", "dim"), (heads, width),
                                     dt, "checkpoint") for side, width in sides)
        if tag == "FAQUANT":
            q_heads = max(1, plan.num_heads // tp)
            planes.append(_plane("q_scale", "scale", ("head", "dim"), (q_heads, kd), scale, "layer"))
    elif tag in _FP8_CACHE:
        scale = _effective_cache_scale_dtype(tag, rule.kv_tag, rule.kv_scale_dtype, "fp32")
        planes.extend(_plane(f"{side}_scale", "scale", ("tensor",), (1,), scale,
                             "checkpoint") for side, _ in sides)
    elif tag in _MX_CACHE or tag == "INT8_DYNAMIC":
        scale = _effective_cache_scale_dtype(
            tag, rule.kv_tag, rule.kv_scale_dtype, "e8m0" if tag in _MX_CACHE else "fp32",
        )
        for side, width in sides:
            group = _MX_BLOCK_ELEMENTS if tag in _MX_CACHE else width
            groups = (width + group - 1) // group
            planes.append(_plane(f"{side}_scale", "scale", ("head", "group"), (heads, groups),
                                 scale, "token", group_axes=(1,), group_extents=(group,)))
    return tuple(planes)


def _resolve_mla_cache_planes(plan: LayerPlan, tag: str, rule: CacheQuantRule,
                              native_dtype: str) -> tuple[CachePlaneABI, ...]:
    width = plan.cache_row_elements
    rope = plan.qk_rope_head_dim
    latent = width - rope
    if latent < 0:
        raise ModelingError(f"cache_suffix_exceeds_row_width:{rope}>{width}")
    dtype = _cache_dtype(tag, native_dtype)
    planes = [_plane("mla_latent", "payload", ("dim",), (latent,), dtype, "token")]
    if tag in _STATIC_INT8_CACHE:
        scale = _effective_cache_scale_dtype(tag, rule.kv_tag, rule.kv_scale_dtype, "fp32")
        planes.append(_plane("mla_latent_scale", "scale", ("kv_head",), (1,),
                             scale, "checkpoint"))
        if rule.kv_offset_dtype and rule.kv_offset_dtype != "none":
            planes.append(_plane("mla_latent_offset", "offset", ("kv_head",), (1,),
                                 rule.kv_offset_dtype, "checkpoint"))
    elif tag in _MX_CACHE or tag in _FP8_CACHE or tag == "INT8_DYNAMIC":
        group = _MX_BLOCK_ELEMENTS if tag in _MX_CACHE else _MLA_SCALE_GROUP_SIZE
        groups = (latent + group - 1) // group
        scale = _effective_cache_scale_dtype(
            tag, rule.kv_tag, rule.kv_scale_dtype, "e8m0" if tag in _MX_CACHE else "fp32",
        )
        planes.append(_plane("mla_latent_scale", "scale", ("group",), (groups,), scale, "token",
                             group_axes=(0,), group_extents=(group,)))
    if rope:
        rope_dtype = dtype if tag in _FLOAT_CACHE_DTYPES else native_dtype
        planes.append(_plane("mla_rotary", "suffix", ("dim",), (rope,), rope_dtype, "token"))
    return tuple(planes)


def _resolve_index_cache_planes(tag: str, native_dtype: str, width: int,
                                scale_dtype: str, global_tag: str = "") -> tuple[CachePlaneABI, ...]:
    dtype = _cache_dtype(tag, native_dtype)
    payload = _plane("index_k", "payload", ("dim",), (width,), dtype, "token")
    if tag in {"", "AUTO", "NONE", "FLOAT"} or tag in _FLOAT_CACHE_DTYPES:
        return (payload,)
    scale = _effective_cache_scale_dtype(
        tag, global_tag, scale_dtype, "e8m0" if tag in _MX_CACHE else "fp32",
    )
    groups = (width + _MX_BLOCK_ELEMENTS - 1) // _MX_BLOCK_ELEMENTS if tag in _MX_CACHE else 1
    return payload, _plane("index_k_scale", "scale", ("group",), (groups,), scale, "token")


def _resolve_recurrent_cache_abi(
    plan: LayerPlan,
    parallel: ParallelSpec,
    *,
    native_id: int,
    role: str,
    phase: str,
    ckpt_digest: str,
    scope: CacheScope,
    kda_parallel_axis: str,
    stage: int,
) -> CacheStateABI:
    """Resolve sharded recurrent state + convolution history planes for GDN/KDA layers."""
    attn = str(plan.attention or "").lower()
    use_pcp = attn == "kda" and parallel.pcp > 1 and kda_parallel_axis == "tp_x_pcp"
    shard_div = parallel.tp * (parallel.pcp if use_pcp else 1)
    shard_axis = "tp_x_pcp" if use_pcp else "tp"
    v_heads = max(1, int(plan.linear_value_heads or plan.linear_heads or 1))
    local_heads = max(1, v_heads // shard_div)
    v_dim = max(1, int(plan.linear_head_dim or _DEFAULT_LINEAR_HEAD_DIM))
    k_dim = max(1, int(plan.linear_key_head_dim or v_dim))
    rec_dtype = _text(plan.recurrent_state_dtype, "recurrent_state_dtype_required").lower()
    rec_bytes = int(math.ceil(local_heads * k_dim * v_dim * dtype_bytes(rec_dtype)))

    raw_conv_k = int(plan.conv_kernel) if plan.conv_kernel is not None else _DEFAULT_CONV_KERNEL_SIZE
    has_conv = raw_conv_k >= _MIN_CONV_KERNEL_SIZE and not (
        plan.conv_state_elements is not None and int(plan.conv_state_elements) == 0 and raw_conv_k <= 1
    )
    history_slots = max(0, raw_conv_k - 1) if has_conv else 0
    rec_plane = CachePlaneABI(
        plane_id="recurrent_state",
        plane_kind="payload",
        logical_axes=("head", "k_dim", "v_dim"),
        logical_shape=(local_heads, k_dim, v_dim),
        physical_shape=(local_heads, k_dim, v_dim),
        dtype=parse_dtype_code(rec_dtype),
        layout="ND",
        allocation_frequency="request_slot",
        write_trigger="accepted_commit",
        bytes_per_unit=rec_bytes,
    )
    if has_conv:
        conv_w = int(plan.conv_width or (plan.conv_state_elements // max(1, history_slots)) or 0)
        local_conv_w = max(1, conv_w // shard_div) if conv_w > 0 else max(1, local_heads * v_dim)
        conv_dtype = _text(plan.conv_state_dtype, "conv_state_dtype_required").lower()
        conv_bytes = int(math.ceil(local_conv_w * history_slots * dtype_bytes(conv_dtype)))
        planes: tuple[CachePlaneABI, ...] = (
            rec_plane,
            CachePlaneABI(
                plane_id="conv_history",
                plane_kind="payload",
                logical_axes=("channel", "history_slot"),
                logical_shape=(local_conv_w, history_slots),
                physical_shape=(local_conv_w, history_slots),
                dtype=parse_dtype_code(conv_dtype),
                layout="ND",
                offset_in_page=rec_bytes,
                allocation_frequency="request_slot",
                write_trigger="append",
                bytes_per_unit=conv_bytes,
            ),
        )
    else:
        planes = (rec_plane,)

    return CacheStateABI(
        scope=scope,
        native_layer=native_id,
        component_role="recurrent_state",
        producer_key=f"{scope}.l{native_id}.recurrent_state",
        planes=planes,
        phase=parse_execution_phase(phase),
        deployment_role=parse_deployment_role(role),
        checkpoint_digest=ckpt_digest,
        recipe_abi_id=f"{attn}_recurrent_state",
        history_slots=history_slots,
        placement=CachePlacementRule(
            pp_stage=stage, token_ownership_axis="none",
            replication_factor=1,
            state_shard_axis=shard_axis,
        ),
    )


def _cache_scope(plan: LayerPlan) -> CacheScope:
    if plan.scope in {"target", "body"}:
        return "target"
    if plan.scope in {"draft", "mtp", "dspark", "standalone_draft"}:
        return "draft"
    raise ModelingError(f"cache_state_scope_invalid:{plan.scope}")


def _cache_placement(plan: LayerPlan, parallel: ParallelSpec, stage: int) -> CachePlacementRule:
    gqa = plan.attention in {"gqa", "projection_only"}
    heads = plan.num_kv_heads or plan.num_heads or 1
    replication = max(1, parallel.tp // heads) if gqa else 1
    gather = parallel.dcp_tp_gather
    if gqa:
        if replication == 1:
            gather = 1
        elif replication % gather:
            raise ModelingError(f"cp_exceeds_gqa_decode_domain:tp={parallel.tp},kv_heads={heads}")
    striped = parallel.dcp_pcp_factor * gather * parallel.dcp_dp_width > 1
    return CachePlacementRule(
        pp_stage=stage, token_ownership_axis="cp_striped" if striped else "replicated",
        replication_factor=replication, head_range=Slot.of((0, local_kv_heads(heads, parallel.tp))) if gqa else Slot(),
        state_shard_axis="tp" if gqa else "",
    )


def _pp_stage_map_for_layers(
    layers: tuple[LayerPlan, ...],
    parallel: ParallelSpec,
    *,
    pp_layer_partition: Slot[Sequence[int]] = EMPTY_SLOT,
    total_layers: Slot[int] = EMPTY_SLOT,
) -> tuple[Slot[tuple[int, ...]], int, int]:
    """Build per-layer PP stage map matching ``layer_stage_map`` without catalog imports."""
    pp = max(1, int(parallel.pp))
    target_count = (
        max(1, total_layers.value)
        if total_layers.present
        else max(1, sum(1 for plan in layers if _cache_scope(plan) == "target"))
    )
    if (partition := pp_layer_partition.value_or(())):
        part = tuple(int(v) for v in partition)
        if len(part) != pp or sum(part) != target_count or any(v < 0 for v in part):
            raise ModelingError(f"pp_partition_layers:{sum(part)}!={target_count}")
        stage_map = tuple(s for s, count in enumerate(part) for _ in range(count))
        return Slot.of(stage_map), pp, target_count
    return EMPTY_SLOT, pp, target_count


def validate_index_cache_page_geometry(
    manager_block_size: int,
    kernel_block_size: int,
    *,
    require_v1_bounds: bool = True,
) -> int:
    """Validate manager-block vs index-kernel-page geometry and return pages per manager block."""
    mgr = _pos_int(manager_block_size, "index_manager_block_size_invalid")
    kern = _pos_int(kernel_block_size, "index_kernel_block_size_invalid")
    if require_v1_bounds and (
        kern % INDEX_KERNEL_BLOCK_ALIGN != 0
        or kern < INDEX_KERNEL_BLOCK_ALIGN
        or kern > INDEX_KERNEL_BLOCK_MAX
    ):
        raise ModelingError(f"index_kernel_block_size_unsupported:{kern}")
    if mgr % kern != 0:
        raise ModelingError(f"index_manager_block_not_divisible_by_kernel_block:{mgr}%{kern}")
    return mgr // kern


def align_manager_block_size(
    minimum_rows: int,
    kernel_block_size: int,
    *,
    base_block_size: int = 0,
) -> int:
    """Smallest multiple of ``kernel_block_size`` covering both ``minimum_rows`` and ``base_block_size``."""
    kern = _pos_int(kernel_block_size, "index_kernel_block_size_invalid")
    min_rows = _nonneg_int(minimum_rows, "index_manager_min_rows_invalid")
    base = _nonneg_int(base_block_size, "index_manager_base_block_invalid")
    target = max(min_rows, base, kern)
    return ((target + kern - 1) // kern) * kern


def expand_manager_block_ids(
    manager_block_ids: Sequence[int],
    *,
    manager_block_size: int,
    kernel_block_size: int,
) -> tuple[int, ...]:
    """Expand allocator manager block IDs into contiguous physical kernel-page IDs."""
    pages = validate_index_cache_page_geometry(
        manager_block_size, kernel_block_size, require_v1_bounds=False,
    )
    out: list[int] = []
    for raw_id in manager_block_ids:
        block_id = _nonneg_int(raw_id, "index_manager_block_id_invalid")
        base_page = block_id * pages
        out.extend(range(base_page, base_page + pages))
    return tuple(out)


def expand_manager_block_table(
    block_table: Sequence[Sequence[int]],
    *,
    manager_block_size: int,
    kernel_block_size: int,
) -> tuple[tuple[int, ...], ...]:
    """Expand a 2D ``[requests, manager_blocks]`` block table to physical kernel-page IDs."""
    return tuple(
        expand_manager_block_ids(
            row,
            manager_block_size=manager_block_size,
            kernel_block_size=kernel_block_size,
        )
        for row in block_table
    )


def resolve_checkpoint_cache_abis(
    layers: tuple[LayerPlan, ...],
    checkpoint: CheckpointQuantMap,
    parallel: ParallelSpec,
    native_dtype: str,
    *,
    role: str,
    phase: str,
    kv_block_size: int = _DEFAULT_KV_BLOCK_SIZE,
    index_kernel_block_size: Slot[int] = EMPTY_SLOT,
    cp_interleave_size: Slot[int] = EMPTY_SLOT,
    kda_parallel_axis: Literal["tp", "tp_x_pcp"] = "tp_x_pcp",
    stage: Slot[int] = EMPTY_SLOT,
    pp_layer_partition: Slot[Sequence[int]] = EMPTY_SLOT,
    total_layers: Slot[int] = EMPTY_SLOT,
    default_kv_tag: str = "",
    default_index_tag: str = "",
    kv_tag_override_explicit: bool = False,
    index_tag_override_explicit: bool = False,
) -> tuple[tuple[CacheStateABI, ...], tuple[CacheStateABI, ...], tuple[CacheStateABI, ...]]:
    """Instantiate storage at the native producer and attach same-scope consumers."""
    block = _pos_int(kv_block_size, "cache_state_kv_block_invalid")
    idx_kernel_block = (
        block if not index_kernel_block_size.present
        else _pos_int(index_kernel_block_size.value, "cache_state_kernel_block_invalid")
    )
    if index_kernel_block_size.present:
        validate_index_cache_page_geometry(block, idx_kernel_block, require_v1_bounds=False)
    interleave = block if not cp_interleave_size.present else _pos_int(cp_interleave_size.value, "cache_state_cp_interleave_invalid")
    if kda_parallel_axis not in {"tp", "tp_x_pcp"}:
        raise ModelingError(f"kda_parallel_axis_invalid:{kda_parallel_axis}")
    digest = checkpoint.digest()
    rule = checkpoint.cache_rule
    fallback_kv = str(default_kv_tag or "").strip().upper()
    fallback_idx = str(default_index_tag or "").strip().upper()
    explicit_kv = bool(kv_tag_override_explicit and fallback_kv and fallback_kv not in {"AUTO", "NONE"})
    explicit_idx = bool(index_tag_override_explicit and fallback_idx and fallback_idx not in {"AUTO", "NONE"})
    stage_map, pp, target_count = _pp_stage_map_for_layers(
        layers, parallel, pp_layer_partition=pp_layer_partition, total_layers=total_layers,
    )
    last_stage = pp - 1

    def stage_for(plan: LayerPlan, scope: CacheScope) -> int:
        if stage.present:
            return stage.value
        if scope == "draft":
            return last_stage
        if pp <= 1:
            return 0
        idx = max(0, int(plan.index))
        if stage_map.present:
            return stage_map.value[idx] if idx < len(stage_map.value) else last_stage
        return min(last_stage, idx * pp // target_count)

    native_ids = {(_cache_scope(p), p.index): p.native_layer_id if p.native_layer_id >= 0 else p.index
                  for p in layers}

    def owner_id(scope: CacheScope, owner: int, native: int) -> int:
        if owner < 0:
            return native
        resolved = native_ids.get((scope, owner))
        return resolved if resolved is not None else owner

    consumers: dict[tuple[CacheScope, int, str], list[str]] = {}
    for plan in layers:
        scope = _cache_scope(plan)
        native = native_ids[scope, plan.index]
        for component, owner in (("kv", plan.kv_owner_layer_id), ("index_k", plan.index_k_owner_layer_id)):
            if component == "index_k" and not plan.indexer:
                continue
            producer = owner_id(scope, owner, native)
            if producer != native:
                consumers.setdefault((scope, producer, component), []).append(f"{scope}.l{native}.{component}_consumer")

    kv_abis = []
    idx_abis = []
    rec_abis = []
    resolved_phase = parse_execution_phase(phase)
    resolved_role = parse_deployment_role(role)
    for plan in layers:
        scope = _cache_scope(plan)
        native = native_ids[scope, plan.index]
        layer_stage = stage_for(plan, scope)
        if plan.attention in _LINEAR_ATTENTION_KINDS:
            rec_abis.append(_resolve_recurrent_cache_abi(
                plan, parallel, native_id=native, role=role, phase=phase, ckpt_digest=digest,
                scope=scope, kda_parallel_axis=kda_parallel_axis, stage=layer_stage,
            ))
            continue
        if plan.cache_kind == "none":
            continue
        placement = _cache_placement(plan, parallel, layer_stage)
        ratio = max(1, plan.compress_ratio)
        owns_kv = owner_id(scope, plan.kv_owner_layer_id, native) == native
        windowed_mla = plan.attention == "mla" and plan.cache_kind == "window_compressed"
        if owns_kv or windowed_mla:
            tag = (
                fallback_kv
                if explicit_kv
                else (rule.kv_tag_for_layer(Slot.of(native), scope=scope).strip() or fallback_kv).upper()
            )
            components: list[CacheComponentRole]
            if plan.attention == "mla":
                planes = _resolve_mla_cache_planes(plan, tag, rule, native_dtype)
                components = ["window_kv"] if windowed_mla else ["mla_latent"]
                if windowed_mla and owns_kv and plan.owns_long_kv:
                    components.append("compressed_kv")
            else:
                heads = local_kv_heads(plan.num_kv_heads or plan.num_heads or 1, parallel.tp)
                planes = _resolve_gqa_kv_planes(plan, tag, rule, native_dtype, heads, parallel.tp, block)
                components = ["kv_combined"]
            for component in components:
                kv_key = (scope, native, "kv")
                shared = () if component == "window_kv" or kv_key not in consumers else tuple(consumers[kv_key])
                kv_abis.append(CacheStateABI(
                    scope=scope, native_layer=native, phase=resolved_phase, deployment_role=resolved_role,
                    checkpoint_digest=digest, kv_block_size=block, kernel_block_size=block,
                    cp_interleave_size=interleave, placement=placement,
                    component_role=component, producer_key=f"{scope}.l{native}.{component}",
                    planes=planes, window=Slot.of(plan.window) if plan.window and component != "compressed_kv" else Slot(),
                    compression_ratio=1 if component == "window_kv" else ratio, consumer_keys=shared,
                ))
        if (plan.indexer or plan.owns_index_k) and owner_id(scope, plan.index_k_owner_layer_id, native) == native:
            pool = max(1, plan.index_kpool)
            idx_tag = (
                fallback_idx
                if explicit_idx
                else (rule.index_tag_for_layer(Slot.of(native), scope=scope).strip() or fallback_idx).upper()
            )
            idx_abis.append(CacheStateABI(
                scope=scope, native_layer=native, phase=resolved_phase, deployment_role=resolved_role,
                checkpoint_digest=digest, kv_block_size=block, kernel_block_size=idx_kernel_block,
                cp_interleave_size=interleave, placement=placement,
                component_role="index_k", producer_key=f"{scope}.l{native}.index_k",
                planes=_resolve_index_cache_planes(
                    idx_tag, native_dtype, plan.index_dim, rule.index_scale_dtype, rule.index_tag,
                ),
                compression_ratio=ratio, pooling_ratio=pool, tail_slots=2 * pool if pool > 1 else 0,
                consumer_keys=(
                    tuple(consumers[(scope, native, "index_k")])
                    if (scope, native, "index_k") in consumers
                    else ()
                ),
            ))
    return tuple(kv_abis), tuple(idx_abis), tuple(rec_abis)
