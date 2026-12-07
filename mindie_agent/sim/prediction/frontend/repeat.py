# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Homogeneous layer template lowering and reuse.

[Role] Lower representative layers and reuse compatible operator and metadata templates.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypeGuard

from mindie_agent.sim.ir.total_values import JsonValue, Slot
from mindie_agent.sim.prediction.frontend import attnres_builders
from mindie_agent.sim.prediction.frontend.attention_builders import supports_gbsa_metadata_reuse
from mindie_agent.sim.prediction.frontend.body import (
    _build_representative_body,
    _representative_attention,
)
from mindie_agent.sim.prediction.frontend.iteration import (
    _append_service_tail,
    _finalize_repeated_selections,
    _selection_json,
    _SelectionCache,
    _Selections,
    _without_service_fragments,
)
from mindie_agent.sim.prediction.frontend.sparse_builders import is_block_msa_indexer
from mindie_agent.sim.prediction.fusion_regions import (
    retarget_layer_bindings,
    retarget_layer_operator,
)
from mindie_agent.sim.prediction.graph import annotate_geometry
from mindie_agent.sim.prediction.implementation_selection import LoweringRegion, lower_regions
from mindie_agent.sim.prediction.sharding import sequence_parallel
from mindie_agent.sim.prediction.sharding.routing import RoutingRealization, select_realization
from mindie_agent.sim.prediction.structure import stage_map
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import IterationWork, OpSpec

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.body import (
        _AttentionState,
        _FrontendBody,
        _GbsaCache,
        _RoutingRealization,
    )
    from mindie_agent.sim.prediction.frontend.features import FeatureConfig
    from mindie_agent.sim.prediction.frontend.iteration import _AnnotateGeometry
    from mindie_agent.sim.prediction.graph import GraphPolicy
    from mindie_agent.sim.prediction.sharding.sequence_parallel import SequenceParallelPlan
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import IterationPlan, RequestView

_LAYER_QUANT_INDEX_RE = re.compile(r"(?:^|[.:/_-])layers?[.:/_-]?(\d+)(?:$|[.:/_-])", re.IGNORECASE)


def _layer_quant_signature(model: ModelSpec, layer_index: int, *, native_layer_id: int = -1) -> tuple[str, ...]:
    """Capture any per-layer quant exclusions/overrides targeting ``layer_index``."""
    quant = model.quant.value if model.quant.present else None
    matched: list[str] = []
    if quant is not None:
        for entry in quant.exclusions or ():
            text = str(entry)
            for m in _LAYER_QUANT_INDEX_RE.finditer(text):
                if int(m.group(1)) == layer_index:
                    matched.append(f"excl:{text}")
                    break
        overrides = quant.category_overrides or ()
        items = overrides.items() if isinstance(overrides, Mapping) else overrides
        for key, val in items:
            text = str(key)
            for m in _LAYER_QUANT_INDEX_RE.finditer(text):
                if int(m.group(1)) == layer_index:
                    matched.append(f"ovr:{text}={val!r}")
                    break
        lq_overrides: dict[str | int, JsonValue] = dict(quant.layer_quant_overrides_dict().items())
    else:
        lq_overrides = {}
    meta_dict = {name: value for name, value in model.metadata}
    meta_lq = meta_dict.get("layer_quant_overrides")
    if isinstance(meta_lq, Mapping) and meta_lq:
        lq_overrides.update(meta_lq.items())
    if lq_overrides:
        str_idx = str(layer_index)
        nested_layers = lq_overrides.get("layers")
        layers_map: Mapping[str | int, JsonValue] = (
            dict(nested_layers.items()) if isinstance(nested_layers, Mapping) else lq_overrides
        )
        if str_idx in layers_map and layers_map[str_idx] is not None:
            matched.append(f"lqo:layer={layers_map[str_idx]!r}")
        elif layer_index in layers_map and layers_map[layer_index] is not None:
            matched.append(f"lqo:layer={layers_map[layer_index]!r}")
        native = lq_overrides.get("native_layers")
        nat_id = int(native_layer_id) if int(native_layer_id) >= 0 else int(layer_index)
        str_nat = str(nat_id)
        if isinstance(native, Mapping):
            native_layers: dict[str | int, JsonValue] = dict(native.items())
            if str_nat in native_layers and native_layers[str_nat] is not None:
                matched.append(f"lqo:native={native_layers[str_nat]!r}")
            elif nat_id in native_layers and native_layers[nat_id] is not None:
                matched.append(f"lqo:native={native_layers[nat_id]!r}")
        elif isinstance(native, (list, tuple, set, frozenset)) and (
            nat_id in native or str_nat in native
        ):
            matched.append(f"lqo:native:{str_nat}")
    return tuple(sorted(matched))


def _gbsa_reuse_roles(
    layers: Sequence[LayerPlan], *, mode: str, local_views: _Views,
    runtime: Software, machine: Hardware | None,
) -> tuple[str, ...]:
    """Tag first producer vs reusing consumers when A3/A5 uniform decode reuses GBSA metadata."""
    from mindie_agent.sim.catalog.cache import local_kv_heads
    non_pad = tuple(v for v in local_views if not v.padding)
    reuse_active = (
        mode == "decode"
        and bool(non_pad)
        and len({int(v.q_len) for v in non_pad}) <= 1
        and all(v.phase == "decode" for v in non_pad)
        and supports_gbsa_metadata_reuse(runtime, machine)
    )
    if not reuse_active:
        return ("",) * len(layers)
    seen: set[tuple[int, int, int, int]] = set()
    roles: list[str] = []
    tp = runtime.parallel.tp
    for lyr in layers:
        if lyr.attention == "gqa" and is_block_msa_indexer(lyr):
            cand_topk = int(lyr.candidate_topk_blocks or 0)
            eff_topk = int(lyr.index_topk or 0)
            idx_ratio = max(
                1,
                int(lyr.compress_ratio or 1),
                int(lyr.index_kpool or 1),
            )
            sel_topk = (
                cand_topk if cand_topk > 0
                else (max(1, eff_topk // idx_ratio) if idx_ratio > 1 else eff_topk)
            )
            key = (
                lyr.num_heads // tp,
                local_kv_heads(lyr.num_kv_heads, tp),
                lyr.head_dim,
                sel_topk,
            )
            if key not in seen:
                seen.add(key)
                roles.append("producer")
            else:
                roles.append("consumer")
        else:
            roles.append("")
    return tuple(roles)


_Views: TypeAlias = "tuple[RequestView, ...]"
_LayerArchetype: TypeAlias = "tuple[LayerPlan, _RoutingRealization | None, tuple[str, ...], str]"
_LayerTemplate: TypeAlias = tuple[int, str, str, str, tuple[OpSpec, ...]]
_DecodeSignature: TypeAlias = tuple[
    tuple[tuple[str, int, int, bool, int, bool], ...],
    tuple[tuple[str, int, int, bool], ...],
    bool, str, _Selections,
]
_AttentionSplits: TypeAlias = tuple[
    tuple[OpSpec, ...], tuple[int, ...],
    dict[_LayerArchetype, tuple[OpSpec, str, tuple[OpSpec, ...]]],
    tuple[OpSpec, ...],
]
_RepeatState: TypeAlias = tuple[
    tuple[_LayerArchetype, ...], str, dict[_LayerArchetype, _LayerTemplate],
    tuple[tuple[OpSpec, ...], ...], tuple[OpSpec, ...], tuple[OpSpec, ...],
    _SelectionCache | None, _DecodeSignature | None, _AttentionSplits | Literal[False] | None,
]

_Archetypes: TypeAlias = "tuple[tuple[_LayerArchetype, ...], dict[_LayerArchetype, int], tuple[_RoutingRealization | None, ...]]"
_EnvironmentKey: TypeAlias = tuple[
    str, int, int, int | None, int | None, int, int | None, int | None,
    "tuple[RequestView, ...] | tuple[tuple[int, int, bool], ...]", str,
]
_Environment: TypeAlias = "tuple[ModelSpec, Software, _EnvironmentKey, bool, _Archetypes | None]"
_Templates: TypeAlias = dict[_LayerArchetype, _LayerTemplate]
_RawAttention: TypeAlias = dict[_LayerArchetype, tuple[str, list[OpSpec], str]]
if TYPE_CHECKING:
    class _SequenceParallelSelector(Protocol):
        def __call__(
            self, runtime: Software, model: ModelSpec, views: _Views, /, *,
            tokens: int, global_tokens: int | None,
        ) -> SequenceParallelPlan | None: ...

    class _AttentionResidualSelector(Protocol):
        def __call__(
            self, runtime: Software, /, *, model: ModelSpec, phase: str, machine: Hardware | None,
        ) -> Mapping[str, JsonValue] | None: ...


class _FrontendRepeat:
    if TYPE_CHECKING:
        graph: GraphPolicy

    _prev_work_ops: tuple[OpSpec, ...] | None
    _prev_arch_state: _RepeatState | None
    _prev_homo_env: _Environment | None

    def _resolve_homogeneous_archetypes(
        self, layers: Sequence[LayerPlan], *, model: ModelSpec, runtime: Software, mode: str,
        local_views: _Views, local_tokens: int, body_global_tokens: int | None,
        routing_global_tokens: int | None, routing_views: _Views, replica: int,
        physical_rank: int | None, query_position: int | None, machine: Hardware | None = None,
    ) -> _Archetypes | None:
        routing_tokens = (
            routing_global_tokens if routing_global_tokens is not None
            else body_global_tokens
        )
        valid_local = sum(v.logical_q_len for v in local_views)
        t_shards = 1
        has_explicit_real = "realizations" in runtime.routing
        env_views = (
            routing_views if has_explicit_real
            else tuple((v.q_len, v.logical_q_len, bool(v.padding))
                       for v in local_views)
        )
        static_env_key = (
            mode, local_tokens, valid_local, body_global_tokens,
            routing_tokens, replica, physical_rank,
            query_position if has_explicit_real else None,
            env_views,
            str((machine.arch_family if machine is not None else "") or ""),
        )
        prev_env = self._prev_homo_env
        if (prev_env is not None and prev_env[0] is model
                and (prev_env[1] is runtime or prev_env[1] == runtime)
                and prev_env[2] == static_env_key):
            return prev_env[4] if prev_env[3] else None
        else:
            from mindie_agent.sim.prediction.frontend.body import _has_sandwich_norm
            for lyr in layers:
                if (lyr.engram or lyr.hyper_connections or lyr.residual_block_size
                        or lyr.hc_lowrank > 0
                        or _has_sandwich_norm(lyr, model)
                        or lyr.kv_owner_layer_id not in (-1, lyr.index)
                        or lyr.index_k_owner_layer_id not in (-1, lyr.index)
                        or lyr.topk_owner_layer_id not in (-1, lyr.index)
                        or lyr.candidate_source_layer_id not in (-1, lyr.index)
                        or lyr.index_source_layer_id not in (-1, lyr.index)
                        or lyr.native_layer_id not in (-1, lyr.index)):
                    self._prev_homo_env = (model, runtime, static_env_key, False, None)
                    return None
            select_sp: _SequenceParallelSelector = sequence_parallel.select
            if select_sp(
                    runtime, model, local_views, tokens=local_tokens,
                    global_tokens=body_global_tokens) is not None:
                self._prev_homo_env = (model, runtime, static_env_key, False, None)
                return None
            select_attnres: _AttentionResidualSelector = attnres_builders.selection
            if (mode not in {"draft", "draft_prefill"}
                    and select_attnres(
                        runtime, model=model, phase=mode, machine=machine) is not None):
                self._prev_homo_env = (model, runtime, static_env_key, False, None)
                return None
            stages = stage_map(model, runtime)
            if any(s != 0 for s in stages):
                self._prev_homo_env = (model, runtime, static_env_key, False, None)
                return None

            gbsa_roles = _gbsa_reuse_roles(
                layers, mode=mode, local_views=local_views, runtime=runtime, machine=machine,
            )
            arch_for_layer_list = []
            unique_archs = {}
            realizations_list = []
            for idx, lyr in enumerate(layers):
                real = (
                    select_realization(
                        runtime, lyr, phase=mode, tokens=local_tokens,
                        valid_tokens=valid_local, global_tokens=routing_tokens,
                        token_shards=t_shards, valid_source_tokens=None,
                        replica=replica, views=routing_views,
                        physical_rank=physical_rank, query_position=query_position,
                    )
                    if lyr.ffn == "moe" else None
                )
                realizations_list.append(real)
                norm_real = (
                    replace(real, layer=0)
                    if isinstance(real, RoutingRealization) else real
                )
                norm_lyr = replace(
                    lyr,
                    index=0,
                    kv_owner_layer_id=(-1 if lyr.kv_owner_layer_id == -1 else 0),
                    index_k_owner_layer_id=(-1 if lyr.index_k_owner_layer_id == -1 else 0),
                    topk_owner_layer_id=(-1 if lyr.topk_owner_layer_id == -1 else 0),
                    candidate_source_layer_id=(-1 if lyr.candidate_source_layer_id == -1 else 0),
                    index_source_layer_id=(-1 if lyr.index_source_layer_id == -1 else 0),
                    native_layer_id=(-1 if lyr.native_layer_id == -1 else 0),
                )
                akey = (
                    norm_lyr,
                    norm_real,
                    _layer_quant_signature(
                        model, lyr.index, native_layer_id=int(lyr.native_layer_id),
                    ),
                    gbsa_roles[idx],
                )
                arch_for_layer_list.append(akey)
                if akey not in unique_archs:
                    unique_archs[akey] = idx

            if len(unique_archs) >= len(layers):
                self._prev_homo_env = (model, runtime, static_env_key, False, None)
                return None
            arch_for_layer = tuple(arch_for_layer_list)
            realizations = tuple(realizations_list)
            self._prev_homo_env = (
                model, runtime, static_env_key, True,
                (arch_for_layer, unique_archs, realizations),
            )
        return arch_for_layer, unique_archs, realizations

    def _splice_repeated_attention(
        self, *, prev_state: _RepeatState, prev_tmpls_fast: _Templates,
        reused_archs: _Templates, unique_archs: Mapping[_LayerArchetype, int],
        arch_for_layer: tuple[_LayerArchetype, ...], pre_ops: tuple[OpSpec, ...],
        body_ready: str, layers: Sequence[LayerPlan], local_views: _Views, local_tokens: int,
        model: ModelSpec, runtime: Software, p: ParallelSpec, mode: str,
        features: FeatureConfig | None, source_rows_by_replica: Sequence[int] | None,
        machine: Hardware | None, valid: int, padded: int, assembly: str, scope: str,
        resource_fusion: bool, plan: IterationPlan, bucket: int | None,
        decode_sig: _DecodeSignature,
    ) -> IterationWork | None:
        splits = prev_state[8]
        assert splits
        prev_raw_pre, layer_offsets, prev_attn_splits, prev_final_ops = splits
        active_fast = [
            rep_idx for akey, rep_idx in unique_archs.items()
            if akey not in reused_archs
        ]
        cached_ops = self._prev_work_ops
        if not (cached_ops is not None and cached_ops is prev_final_ops and pre_ops == prev_raw_pre
                and all(arch_for_layer[r] in prev_attn_splits for r in active_fast)):
            return None
        local_requests = tuple(v.request_id for v in local_views)
        body = self
        if TYPE_CHECKING:
            assert _has_body_mixin(body)
        residual = body.residuals["plain"]
        attention_state: _AttentionState = ({}, {}, {}, {})
        gbsa_metadata_cache: _GbsaCache = {}
        new_arch_templates = dict(prev_tmpls_fast)
        new_attn_splits = dict(prev_attn_splits)
        changed_by_arch = {}
        for rep_idx in active_fast:
            lyr = layers[rep_idx]
            akey = arch_for_layer[rep_idx]
            in_op, expected_done_id, prev_tmpl_attn = prev_attn_splits[akey]
            in_id = in_op.op_id
            attn_raw, done_id, _ = _representative_attention(
                body, residual, layer=lyr, rep_idx=rep_idx, local_views=local_views,
                local_requests=local_requests, local_tokens=local_tokens, mode=mode,
                model=model, runtime=runtime, parallel=p, features=features,
                source_rows_by_replica=source_rows_by_replica, machine=machine,
                ready=in_id, attention_state=attention_state,
                gbsa_metadata_cache=gbsa_metadata_cache,
            )
            if (done_id != expected_done_id
                    or any(_pre_forward_metadata(op)
                           for op in attn_raw)):
                return None
            solo_attn = _lower_representative_attention(
                self, attn_raw, in_op=in_op, model=model, runtime=runtime,
                valid=valid, padded=padded, local_tokens=local_tokens,
                assembly=assembly, scope=scope, resource_fusion=resource_fusion,
            )
            if (len(solo_attn) != len(prev_tmpl_attn)
                    or not solo_attn
                    or solo_attn[-1].op_id != expected_done_id
                    or any(op.layer != rep_idx for op in solo_attn)):
                return None
            changed_pos = tuple(
                pos for pos in range(len(solo_attn))
                if solo_attn[pos] != prev_tmpl_attn[pos]
            )
            (p_rep_idx, p_pfx, p_src_prev,
             p_out_sfx, p_tmpl_ops) = prev_tmpls_fast[akey]
            if changed_pos:
                merged_attn = tuple(
                    prev_tmpl_attn[pos] if solo_attn[pos] == prev_tmpl_attn[pos] else solo_attn[pos]
                    for pos in range(len(solo_attn))
                )
                new_tmpl_ops = merged_attn + p_tmpl_ops[len(solo_attn):]
                new_arch_templates[akey] = (
                    p_rep_idx, p_pfx, p_src_prev, p_out_sfx, new_tmpl_ops,
                )
                new_attn_splits[akey] = (in_op, expected_done_id, merged_attn)
                changed_by_arch[akey] = (
                    p_rep_idx, p_pfx, p_src_prev, p_out_sfx,
                    merged_attn, changed_pos,
                )
        if not changed_by_arch:
            return IterationWork(
                ops=cached_ops,
                plan=plan, stage_count=runtime.parallel.pp,
                valid_tokens=valid, padded_tokens=padded, graph_bucket=Slot.of(bucket) if bucket is not None else Slot(), mode=mode,
                recipe="structural", replay_scope=scope,
                implementation_selections=(),
            )
        out_ops = list(cached_ops)
        new_layers_ops = list(prev_state[3])
        cur_prev = body_ready
        for idx in range(len(layers)):
            akey = arch_for_layer[idx]
            ch = changed_by_arch.get(akey)
            if ch is None:
                cur_prev = f"s0.l{idx}." + new_arch_templates[akey][3]
                continue
            (rep_idx, src_pfx, src_prev, out_sfx,
             solo_attn, changed_pos) = ch
            dst_pfx = f"s0.l{idx}."
            base_off = layer_offsets[idx]
            lyr_list = list(new_layers_ops[idx])
            for pos in changed_pos:
                tmpl_op = solo_attn[pos]
                if idx == rep_idx and cur_prev == src_prev:
                    retargeted = tmpl_op
                else:
                    retargeted = retarget_layer_operator(
                        tmpl_op,
                        src_pfx=src_pfx, src_layer=rep_idx, src_prev=src_prev,
                        dst_pfx=dst_pfx, dst_layer=idx, dst_prev=cur_prev,
                    )
                out_ops[base_off + pos] = retargeted
                lyr_list[pos] = retargeted
            new_layers_ops[idx] = tuple(lyr_list)
            cur_prev = dst_pfx + out_sfx
        final_ops = tuple(out_ops)
        self._prev_work_ops = final_ops
        self._prev_arch_state = (
            arch_for_layer, body_ready, new_arch_templates,
            tuple(new_layers_ops), prev_state[4], prev_state[5],
            None, decode_sig,
            (prev_raw_pre, layer_offsets, new_attn_splits, final_ops),
        )
        return IterationWork(
            ops=final_ops,
            plan=plan, stage_count=runtime.parallel.pp,
            valid_tokens=valid, padded_tokens=padded, graph_bucket=Slot.of(bucket) if bucket is not None else Slot(), mode=mode,
            recipe="structural", replay_scope=scope,
            implementation_selections=(),
        )

    def _lower_representative_templates(
        self, *, pre_ops: tuple[OpSpec, ...], reused_archs: _Templates,
        unique_archs: Mapping[_LayerArchetype, int], arch_for_layer: tuple[_LayerArchetype, ...],
        layers: Sequence[LayerPlan], body_ready: str, runtime: Software, local_views: _Views,
        local_tokens: int, model: ModelSpec, mode: str, features: FeatureConfig | None,
        realizations: Sequence[_RoutingRealization | None], source_rows_by_replica: Sequence[int] | None,
        body_global_tokens: int | None, physical_rank: int | None, machine: Hardware | None,
        p: ParallelSpec, views: _Views, padded: int, plan: IterationPlan, requests: tuple[str, ...],
        valid: int, assembly: str, scope: str, entry: OpSpec, resource_fusion: bool,
    ) -> tuple[Sequence[OpSpec], tuple[OpSpec, ...], _RawAttention, list[OpSpec],
               list[OpSpec], _Templates, str] | None:
        red_ops = list(pre_ops)
        active_rep_indices = [
            rep_idx for akey, rep_idx in unique_archs.items()
            if akey not in reused_archs
        ]
        body = self
        if TYPE_CHECKING:
            assert _has_body_mixin(body)
        cur_prev, arch_input_id, arch_output_id, raw_attn_by_arch = _build_representative_body(
            body, red_ops, active_rep_indices=active_rep_indices, layers=layers,
            arch_for_layer=arch_for_layer, body_ready=body_ready, runtime=runtime,
            local_views=local_views, local_tokens=local_tokens, model=model, mode=mode,
            features=features, realizations=realizations, source_rows_by_replica=source_rows_by_replica,
            body_global_tokens=body_global_tokens, physical_rank=physical_rank, machine=machine,
            parallel=p,
        )

        if any(_pre_forward_metadata(op) for op in red_ops):
            return None

        red_body_last = cur_prev
        heads, post_prev = body.logits(
            model, runtime, views, red_body_last, mode=mode,
            input_tokens=padded, normalized=False,
        )
        red_ops.extend(heads)
        _append_service_tail(red_ops, plan, views, post_prev, stage=0, mode=mode, requests=requests)

        geometry: _AnnotateGeometry = annotate_geometry
        annotated = geometry(red_ops, active_rows=valid, physical_rows=padded)
        regions: tuple[LoweringRegion, ...] = (LoweringRegion(tuple(annotated), runtime, model.activation_dtype,
                                  local_tokens, ()),)
        if assembly == "model":
            regions = _without_service_fragments(regions)
        lowered_red, _ = lower_regions(
            regions, graph=self.graph, replay_scope=scope, runtime=runtime,
            prefix=(entry,), resource_fusion=resource_fusion,
        )

        lowered_pre = []
        lowered_post = []
        lowered_by_rep: dict[int, list[OpSpec]] = {r: [] for r in active_rep_indices}
        seen_body = False
        for op in lowered_red:
            if op.layer >= 0:
                seen_body = True
                if op.layer not in lowered_by_rep:
                    return None
                lowered_by_rep[op.layer].append(op)
            elif not seen_body:
                lowered_pre.append(op)
            else:
                lowered_post.append(op)

        arch_templates = dict(reused_archs)
        for akey, rep_idx in unique_archs.items():
            if akey in reused_archs:
                continue
            tmpl_ops = tuple(lowered_by_rep[rep_idx])
            if not tmpl_ops:
                return None
            rep_pfx = f"s0.l{rep_idx}."
            src_prev_id = arch_input_id[akey]
            # A repeated body can rebind its incoming activation. A fused
            # cross-layer caller can also read another output of the previous
            # layer, which this single-input template cannot rebind.
            if any(dep.startswith("s0.l") and not dep.startswith(rep_pfx) and dep != src_prev_id
                   for op in tmpl_ops for dep in op.deps):
                return None
            out_id = arch_output_id[akey]
            tmpl_ids = {op.op_id for op in tmpl_ops}
            if out_id not in tmpl_ids:
                out_id = tmpl_ops[-1].op_id
            if not out_id.startswith(rep_pfx):
                return None
            arch_templates[akey] = (
                rep_idx, rep_pfx, src_prev_id,
                out_id[len(rep_pfx):], tmpl_ops,
            )

        if active_rep_indices:
            last_rep_akey = arch_for_layer[active_rep_indices[-1]]
            _, last_rep_pfx, _, last_out_sfx, _ = arch_templates[last_rep_akey]
            red_last_lowered_id = last_rep_pfx + last_out_sfx
        else:
            red_last_lowered_id = body_ready
        return (annotated, lowered_red, raw_attn_by_arch, lowered_pre, lowered_post,
                arch_templates, red_last_lowered_id)

    @staticmethod
    def _expand_layer_templates(
        *, can_reuse_prev: bool, prev_state: _RepeatState | None, arch_templates: _Templates,
        reused_archs: _Templates, lowered_pre: list[OpSpec], lowered_post: list[OpSpec],
        layers: Sequence[LayerPlan], arch_for_layer: tuple[_LayerArchetype, ...], body_ready: str,
        red_last_lowered_id: str,
    ) -> tuple[tuple[OpSpec, ...], list[tuple[OpSpec, ...]], list[OpSpec], list[OpSpec],
               list[int], bool, _SelectionCache | None]:
        unchanged_by_arch = {}
        prev_layers_ops: tuple[tuple[OpSpec, ...], ...] = ()
        prev_pre_ops: tuple[OpSpec, ...] = ()
        prev_post_ops: tuple[OpSpec, ...] = ()
        prev_sel_cache = None
        if can_reuse_prev:
            assert prev_state is not None
            (_, _, prev_tmpls, prev_layers_ops,
             prev_pre_ops, prev_post_ops, prev_sel_cache, _, _) = prev_state
            for akey, (_, _, _, out_sfx, tmpl_ops) in arch_templates.items():
                if akey in reused_archs:
                    unchanged_by_arch[akey] = (True,) * len(tmpl_ops)
                    continue
                p_entry = prev_tmpls.get(akey)
                if p_entry is None or p_entry[3] != out_sfx or len(p_entry[4]) != len(tmpl_ops):
                    can_reuse_prev = False
                    prev_sel_cache = None
                    break
                unchanged_by_arch[akey] = tuple(
                    a == b for a, b in zip(tmpl_ops, p_entry[4], strict=True)
                )

        if can_reuse_prev and len(lowered_pre) == len(prev_pre_ops):
            lowered_pre = [
                p_op if p_op == n_op else n_op
                for p_op, n_op in zip(prev_pre_ops, lowered_pre, strict=True)
            ]

        expanded = list(lowered_pre)
        cur_layers_ops = []
        layer_offsets_list = []
        cur_prev = body_ready
        for idx in range(len(layers)):
            layer_offsets_list.append(len(expanded))
            akey = arch_for_layer[idx]
            rep_idx, src_pfx, src_prev, out_sfx, tmpl_ops = arch_templates[akey]
            dst_pfx = f"s0.l{idx}."
            unchanged = unchanged_by_arch.get(akey) if can_reuse_prev else None
            if unchanged is not None and all(unchanged):
                lyr_ops = prev_layers_ops[idx]
                expanded.extend(lyr_ops)
                cur_layers_ops.append(lyr_ops)
            elif idx == rep_idx and cur_prev == src_prev and unchanged is None:
                expanded.extend(tmpl_ops)
                cur_layers_ops.append(tmpl_ops)
            else:
                prev_lyr = prev_layers_ops[idx] if unchanged is not None else ()
                built_lyr = []
                for pos, tmpl_op in enumerate(tmpl_ops):
                    if unchanged is not None and unchanged[pos]:
                        built_lyr.append(prev_lyr[pos])
                        continue
                    if idx == rep_idx and cur_prev == src_prev:
                        built_lyr.append(tmpl_op)
                        continue
                    built_lyr.append(retarget_layer_operator(
                        tmpl_op,
                        src_pfx=src_pfx, src_layer=rep_idx, src_prev=src_prev,
                        dst_pfx=dst_pfx, dst_layer=idx, dst_prev=cur_prev,
                    ))
                lyr_tup = tuple(built_lyr)
                expanded.extend(lyr_tup)
                cur_layers_ops.append(lyr_tup)
            cur_prev = dst_pfx + out_sfx

        built_post = []
        if cur_prev == red_last_lowered_id:
            built_post = list(lowered_post)
        else:
            dst_layer = len(layers) - 1
            _, src_pfx, _, _, _ = arch_templates[arch_for_layer[dst_layer]]
            dst_pfx = f"s0.l{dst_layer}."
            for post_op in lowered_post:
                new_deps = tuple(
                    cur_prev if d == red_last_lowered_id else d.replace(src_pfx, dst_pfx)
                    for d in post_op.deps
                )
                retargeted = retarget_layer_bindings(post_op, src_pfx, dst_pfx, red_last_lowered_id, cur_prev)
                if new_deps != post_op.deps:
                    retargeted = replace(retargeted, deps=new_deps)
                built_post.append(retargeted)
        if can_reuse_prev and len(built_post) == len(prev_post_ops):
            built_post = [
                p_op if p_op == n_op else n_op
                for p_op, n_op in zip(prev_post_ops, built_post, strict=True)
            ]
        expanded.extend(built_post)

        raw_final_ops = tuple(expanded)
        return (raw_final_ops, cur_layers_ops, lowered_pre, built_post,
                layer_offsets_list, can_reuse_prev, prev_sel_cache)

    def _verify_attention_splits(
        self, *, prev_state: _RepeatState | None, reused_archs: _Templates,
        entry: OpSpec, red_ops: Sequence[OpSpec], lowered_red: tuple[OpSpec, ...],
        raw_attn_by_arch: _RawAttention, arch_templates: _Templates, model: ModelSpec,
        runtime: Software, valid: int, padded: int, local_tokens: int, assembly: str, scope: str,
        resource_fusion: bool, pre_ops: tuple[OpSpec, ...], layer_offsets_list: list[int],
        final_ops: tuple[OpSpec, ...],
    ) -> _AttentionSplits | Literal[False]:
        attn_split_info = {}
        prev_splits_old = (
            prev_state[8][2]
            if (prev_state is not None and prev_state[8])
            else {}
        )
        for akey in reused_archs:
            if akey in prev_splits_old:
                attn_split_info[akey] = prev_splits_old[akey]
        op_by_id_ann = {entry.op_id: entry}
        for rop in red_ops:
            op_by_id_ann[rop.op_id] = rop
        for lop in lowered_red:
            op_by_id_ann[lop.op_id] = lop
        for akey, (in_id, attn_sub_raw, attn_done_id) in raw_attn_by_arch.items():
            in_op = op_by_id_ann.get(in_id)
            if in_op is None:
                return False
            tmpl_ops = arch_templates[akey][4]
            split_k = -1
            for k_idx, top in enumerate(tmpl_ops):
                if top.op_id == attn_done_id:
                    split_k = k_idx
                    break
            if split_k < 0:
                return False
            tmpl_attn = tmpl_ops[:split_k + 1]
            tmpl_ffn = tmpl_ops[split_k + 1:]
            internal_attn_ids = {top.op_id for top in tmpl_attn} - {attn_done_id}
            cross_dep = any(
                (d in internal_attn_ids) for fop in tmpl_ffn for d in fop.deps
            )
            if not cross_dep:
                cross_dep = any(
                    retarget_layer_bindings(fop, source, attn_done_id, source, attn_done_id) != fop
                    for fop in tmpl_ffn for source in internal_attn_ids
                )
            if cross_dep:
                return False
            solo_attn = _lower_representative_attention(
                self, attn_sub_raw, in_op=in_op, model=model, runtime=runtime,
                valid=valid, padded=padded, local_tokens=local_tokens,
                assembly=assembly, scope=scope, resource_fusion=resource_fusion,
            )
            if solo_attn == tmpl_attn:
                attn_split_info[akey] = (in_op, attn_done_id, tmpl_attn)
            else:
                return False
        return pre_ops, tuple(layer_offsets_list), attn_split_info, final_ops

    def _try_lower_homogeneous(
        self, *, entry: OpSpec, pre_ops: tuple[OpSpec, ...], body_ready: str,
        plan: IterationPlan, model: ModelSpec, runtime: Software, views: _Views, local_views: _Views,
        valid: int, padded: int, local_tokens: int, bucket: int | None, scope: str,
        mode: str, requests: tuple[str, ...], selections: _Selections,
        resource_fusion: bool, assembly: str, replica: int, features: FeatureConfig | None,
        body_global_tokens: int | None, source_rows_by_replica: Sequence[int] | None,
        routing_global_tokens: int | None, routing_views: _Views, physical_rank: int | None,
        query_position: int | None, before: Sequence[LoweringRegion], has_after_draft: bool,
        pcp_prefill: bool, dispatch_fast_step: bool = False, machine: Hardware | None = None,
    ) -> IterationWork | None:
        layers = model.layer_plans
        p = runtime.parallel
        if (len(layers) <= 2 or local_tokens <= 0 or scope != "none"
                or before or has_after_draft or pcp_prefill
                or p.pp != 1 or p.cp_spans_dp or p.rank_table.present):
            return None
        fusions_cfg = runtime.kernels.get("fusions") or ()
        if not isinstance(fusions_cfg, (list, tuple, dict, str)):
            raise TypeError(f"argument of type '{type(fusions_cfg).__name__}' is not iterable")
        if "residual_norm" in fusions_cfg or runtime.kernels.get("force_eplb_source"):
            return None
        if declared_field(runtime.metadata, "sparse_mla_metadata_groups").present:
            return None
        archetypes = self._resolve_homogeneous_archetypes(
            layers, model=model, runtime=runtime, mode=mode, local_views=local_views,
            local_tokens=local_tokens, body_global_tokens=body_global_tokens,
            routing_global_tokens=routing_global_tokens, routing_views=routing_views,
            replica=replica, physical_rank=physical_rank, query_position=query_position,
            machine=machine,
        )
        if archetypes is None:
            return None
        arch_for_layer, unique_archs, realizations = archetypes

        decode_sig = (
            (
                tuple((v.request_id, v.q_len, v.logical_q_len, v.samples,
                       v.draft_proposal_tokens, bool(v.padding))
                      for v in views),
                tuple((v.request_id, v.q_len, v.logical_q_len,
                       bool(v.padding))
                      for v in local_views),
                resource_fusion,
                assembly,
                selections,
            )
            if (mode == "decode" and local_views
                and all(v.phase == "decode" and v.context > 0 for v in local_views))
            else None
        )
        prev_state = self._prev_arch_state
        can_reuse_prev = (
            prev_state is not None
            and prev_state[0] == arch_for_layer
            and prev_state[1] == body_ready
        )
        reused_archs: dict[_LayerArchetype, _LayerTemplate] = {}
        if (dispatch_fast_step and can_reuse_prev and prev_state is not None and decode_sig is not None
                and prev_state[7] == decode_sig):
            prev_tmpls_fast = prev_state[2]
            for akey in unique_archs:
                if akey[0].attention in {"gdn", "kda", "projection_only", "unmodeled"}:
                    p_entry = prev_tmpls_fast.get(akey)
                    if p_entry is not None and not any(
                            op.execution.memory.memory_accesses or op.execution.memory.workspace.present for op in p_entry[4]):
                        reused_archs[akey] = p_entry
            if len(reused_archs) == len(unique_archs) and self._prev_work_ops is not None:
                prev_sel_c = prev_state[6]
                return IterationWork(
                    ops=self._prev_work_ops,
                    plan=plan, stage_count=runtime.parallel.pp,
                    valid_tokens=valid, padded_tokens=padded, graph_bucket=Slot.of(bucket) if bucket is not None else Slot(), mode=mode,
                    recipe="structural", replay_scope=scope,
                    implementation_selections=(_selection_json(prev_sel_c[2]) if prev_sel_c is not None else ()),
                )
            if not selections and prev_state[8]:
                spliced = self._splice_repeated_attention(
                    prev_state=prev_state, prev_tmpls_fast=prev_tmpls_fast,
                    reused_archs=reused_archs, unique_archs=unique_archs,
                    arch_for_layer=arch_for_layer, pre_ops=pre_ops, body_ready=body_ready,
                    layers=layers, local_views=local_views, local_tokens=local_tokens,
                    model=model, runtime=runtime, p=p, mode=mode, features=features,
                    source_rows_by_replica=source_rows_by_replica, machine=machine,
                    valid=valid, padded=padded, assembly=assembly, scope=scope,
                    resource_fusion=resource_fusion, plan=plan, bucket=bucket, decode_sig=decode_sig,
                )
                if spliced is not None:
                    return spliced

        templates = self._lower_representative_templates(
            pre_ops=pre_ops, reused_archs=reused_archs, unique_archs=unique_archs,
            arch_for_layer=arch_for_layer, layers=layers, body_ready=body_ready,
            runtime=runtime, local_views=local_views, local_tokens=local_tokens,
            model=model, mode=mode, features=features, realizations=realizations,
            source_rows_by_replica=source_rows_by_replica, body_global_tokens=body_global_tokens,
            physical_rank=physical_rank, machine=machine, p=p, views=views, padded=padded,
            plan=plan, requests=requests, valid=valid, assembly=assembly, scope=scope,
            entry=entry, resource_fusion=resource_fusion,
        )
        if templates is None:
            return None
        (red_ops, lowered_red, raw_attn_by_arch, lowered_pre, lowered_post,
         arch_templates, red_last_lowered_id) = templates

        (raw_final_ops, cur_layers_ops, lowered_pre, built_post,
         layer_offsets_list, can_reuse_prev, prev_sel_cache) = self._expand_layer_templates(
            can_reuse_prev=can_reuse_prev, prev_state=prev_state, arch_templates=arch_templates,
            reused_archs=reused_archs, lowered_pre=lowered_pre, lowered_post=lowered_post,
            layers=layers, arch_for_layer=arch_for_layer, body_ready=body_ready,
            red_last_lowered_id=red_last_lowered_id,
        )
        split_pack = None
        if selections:
            body = self
            if TYPE_CHECKING:
                assert _has_body_mixin(body)
            final_ops, final_selections, sel_cache = _finalize_repeated_selections(
                body, raw_final_ops, selections, prev_sel_cache if can_reuse_prev else None)
        else:
            final_selections = ()
            final_ops = raw_final_ops
            self._prev_work_ops = final_ops
            sel_cache = None
            if (decode_sig is not None
                    and not (prev_state is not None
                             and prev_state[7] == decode_sig
                             and prev_state[8] is False)):
                split_pack = self._verify_attention_splits(
                    prev_state=prev_state, reused_archs=reused_archs, entry=entry,
                    red_ops=red_ops, lowered_red=lowered_red, raw_attn_by_arch=raw_attn_by_arch,
                    arch_templates=arch_templates, model=model, runtime=runtime, valid=valid,
                    padded=padded, local_tokens=local_tokens, assembly=assembly, scope=scope,
                    resource_fusion=resource_fusion, pre_ops=pre_ops,
                    layer_offsets_list=layer_offsets_list, final_ops=final_ops,
                )
            elif decode_sig is not None:
                split_pack = False
        self._prev_arch_state = (
            arch_for_layer, body_ready, arch_templates,
            tuple(cur_layers_ops), tuple(lowered_pre), tuple(built_post),
            sel_cache, decode_sig, split_pack,
        )
        return IterationWork(
            ops=final_ops,
            plan=plan, stage_count=runtime.parallel.pp,
            valid_tokens=valid, padded_tokens=padded, graph_bucket=Slot.of(bucket) if bucket is not None else Slot(), mode=mode,
            recipe="structural", replay_scope=scope,
            implementation_selections=_selection_json(final_selections),
        )


if TYPE_CHECKING:
    def _has_body_mixin(frontend: _FrontendRepeat) -> TypeGuard[_FrontendBody]:
        # Check the nominal body mixin without a runtime inheritance edge.
        return isinstance(frontend, _FrontendBody)


def _lower_representative_attention(
    frontend: _FrontendRepeat, ops: Sequence[OpSpec], *, in_op: OpSpec, model: ModelSpec,
    runtime: Software, valid: int, padded: int, local_tokens: int, assembly: str,
    scope: str, resource_fusion: bool,
) -> tuple[OpSpec, ...]:
    geometry: _AnnotateGeometry = annotate_geometry
    annotated = geometry(ops, active_rows=valid, physical_rows=padded)
    regions: tuple[LoweringRegion, ...] = (LoweringRegion(tuple(annotated), runtime, model.activation_dtype, local_tokens, ()),)
    if assembly == "model":
        regions = _without_service_fragments(regions)
    lowered, _ = lower_regions(
        regions, graph=frontend.graph, replay_scope=scope, runtime=runtime,
        prefix=(in_op,), resource_fusion=resource_fusion,
    )
    return lowered[1:] if lowered and lowered[0].op_id == in_op.op_id else lowered


def _pre_forward_metadata(op: OpSpec) -> bool:
    return op.execution.lowering.metadata_schedule == Slot.of("pre_forward")
