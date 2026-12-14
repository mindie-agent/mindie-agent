# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lower one scheduling iteration into native SSA ``LogicalOpNode`` work.

[Role] Assemble request views, draft work, target body, and service events in pure SSA.
[Invariants] Direct and homogeneous lowering preserve scheduled rows, readiness, and
  native SSA lowering across all lowering cores.
[Timeouts & Locks] Bounded by active views and graph size. No locks or I/O.
[Side-Effect Policy] Updates the frontend's most recent lowering cache.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypedDict, Unpack

from mindie_agent.sim.catalog import implementation_evidence as evidence
from mindie_agent.sim.catalog.context_parallel import pcp_rank_chunk_ranges, split_pcp_pairs
from mindie_agent.sim.catalog.media import _lower_media_logical
from mindie_agent.sim.catalog.parameter_obligations import native_layer_id
from mindie_agent.sim.ir import leaf_specs as ls
from mindie_agent.sim.ir import op_contracts as oc
from mindie_agent.sim.ir import op_domain_contracts as odc
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir import op_execution_contracts as oec
from mindie_agent.sim.ir import op_extended_contracts as oxc
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    PortName,
    domain_id_text,
    parse_dtype_code,
    state_input_node_id,
)
from mindie_agent.sim.ir.cache_abi import CacheStateABI
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_linkage import SpeculativeRole
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.model_catalog import normalize_model
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction import implementation_selection as impl_sel
from mindie_agent.sim.prediction.frontend import body as _body
from mindie_agent.sim.prediction.frontend import collective_builders as _coll
from mindie_agent.sim.prediction.frontend import draft_builders as _draft_b
from mindie_agent.sim.prediction.frontend import draft_gqa_builders as _draft_gqa
from mindie_agent.sim.prediction.frontend import dspark_draft_builders as _dspark
from mindie_agent.sim.prediction.frontend import features as _feat
from mindie_agent.sim.prediction.frontend import mla_cache_builders as _mla_cache
from mindie_agent.sim.prediction.frontend import ports as _ports
from mindie_agent.sim.prediction.frontend import recurrent_builders as recurrent
from mindie_agent.sim.prediction.frontend.context_parallel_builders import pcp_uniform_peer_rows
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_pcp_hidden_gather_restore_logical,
)
from mindie_agent.sim.prediction.operators.recurrent.leaf import (
    ASYNC_COMMIT_STREAM,
    is_recover_ssm_intent,
    is_recover_ssm_verify_view,
)
from mindie_agent.sim.prediction.projections import bind_gdn_projection_quant
from mindie_agent.sim.prediction.sharding.local_tp import resolve_vocab_parallel_plan
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import KernelBinding
from mindie_agent.sim.schema.parallel import right_padded_sequence_parallel
from mindie_agent.sim.schema.workload import (
    IterationPlan,
    RequestView,
    commit_tokens_for_view,
    selected_mode,
)

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.execution.rank_ledger import RankLedger
    from mindie_agent.sim.prediction.frontend.speculation import LogicalDraftRegion
    from mindie_agent.sim.prediction.graph import GraphPolicy
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.stack import RuntimeQuantPlan
    from mindie_agent.sim.schema.subgraphs import PortSet, SemanticRegion


_NGRAM_DEFAULT_MIN_N = 2
_NGRAM_DEFAULT_MAX_N = 4
_RANK_4D = 4

KDA_VERIFY_KERNEL_NAME = "_kda_recoverssm_verify_kernel"
KDA_COMMIT_PLAN_KERNEL_NAME = "_prepare_commit_plan_kernel"
KDA_CONV_COMPACT_KERNEL_NAME = "_compact_conv_state_kernel"
KDA_PLAN_INPUT_ARRAYS_BASE = 3
KDA_PLAN_INPUT_ARRAYS_ALIGN = 5
KDA_PLAN_OUTPUT_ARRAYS = 6
KDA_CONV_DEFAULT_HISTORY_LEN = 3
_KDA_REPLAY_GATE_DTYPE = "bf16"
KDA_CONV_ELEMENT_BYTES = 2
KDA_CONV_CHANNELS_PER_HEAD_FACTOR = 3

ACCEPTANCE_BOUNDARY = "sampling_acceptance"
_DRAFT_LAYER_SCOPES = frozenset({"draft", "mtp", "dspark"})
_NON_NEURAL_SPEC_METHODS = frozenset({"none", "ngram", "ngram_gpu"})
_NGRAM_SPEC_METHODS = frozenset({"ngram", "ngram_gpu"})

_Views = tuple[RequestView, ...]
_CohortViews = Mapping[int, Sequence[RequestView]]
_Selections = tuple[impl_sel.SelectionRecord, ...]
_DraftProducer = tuple[Sequence[RequestView], bool, tuple[int, str]]
_CommitRequests = tuple[tuple[str, int], ...]
_CommitGroupKey = tuple[int, str, str, int, int, int, str, str, int, int, bool | None, int, _CommitRequests]
_LogicalLoweringRegion = impl_sel.LogicalLoweringRegion


@dataclass(frozen=True, slots=True)
class LogicalIterationWork:
    """Pure SSA iteration lowering result with typed nodes and zero dynamic JSON bags."""

    nodes: tuple[LogicalOpNode, ...]
    plan: IterationPlan
    stage_count: int
    valid_tokens: int
    padded_tokens: int
    graph_bucket: Slot[int]
    mode: str
    replay_scope: str
    selections: tuple[odc.NativeSelection, ...] = ()


@dataclass(frozen=True, slots=True)
class LogicalModelProgram:
    """Pure SSA model program carrying typed ports, triggers, and semantic regions."""

    work: LogicalIterationWork
    ports: PortSet
    triggers: tuple[tuple[str, int, str], ...]
    assembly: str
    layer_scope: str
    semantic_regions: tuple[SemanticRegion, ...] = ()


@dataclass(frozen=True, slots=True)
class _CommitIntent:
    family: str
    scope: str
    heads: int
    dk: int
    dv: int
    state_dtype: str
    gate_dtype: str
    conv_dim: int
    conv_history: int
    align_mode: bool | None
    mamba_block_size: int
    record_bytes: float | None
    state_bytes: float | None
    v_tile_width: int | None


@dataclass(frozen=True, slots=True)
class _LayerPublicationLogical:
    intent: LogicalOpNode
    owner: str
    lengths: tuple[int, ...]
    selected: tuple[odc.RequestTokenCount, ...]
    state_inputs: tuple[odc.TensorGeometry, ...]
    state_outputs: tuple[odc.TensorGeometry, ...]


@dataclass(frozen=True, slots=True)
class _NgramPlan:
    min_n: int
    max_n: int
    batch: int
    hist_lens: tuple[int, ...]
    k_max: int
    use_gpu: bool


@dataclass(frozen=True, slots=True)
class _PreparedCommitGroup:
    arch_family: str
    align_mode: bool
    phys_aivs: int | None
    available_aivs: int | None
    commit_stream: str
    ord_sel: tuple[odc.RequestTokenCount, ...]
    bnd_sel: tuple[odc.RequestTokenCount, ...]
    bnd_ops: int
    bnd_write: float
    bnd_count: int
    valid_ids: frozenset[str]


def _sel_pairs(items: Sequence[odc.RequestTokenCount]) -> tuple[tuple[str, int], ...]:
    return tuple((item.request_id, item.tokens) for item in items)


_CommitMemberLogical = tuple[LogicalOpNode, _CommitIntent, str, str, list[tuple[str, int]]]
_LogicalIterationInputs = tuple[
    LogicalOpNode, list[_LogicalLoweringRegion], list[LogicalOpNode], str, _Views, int, bool,
]
_LogicalDraftRegions: TypeAlias = (
    "tuple[Sequence[_LogicalLoweringRegion | LogicalDraftRegion], str | Sequence[str], tuple[int, str] | None]"
)


class _DispatchBinding(Protocol):
    @property
    def replica(self) -> int: ...
    @property
    def microbatch(self) -> int: ...
    @property
    def microbatches(self) -> int: ...
    def slot_of(self, request_id: str) -> int | None: ...
    def version_of(self, request_id: str) -> int | None: ...


class _IterationOptions(TypedDict, total=False):
    global_tokens: int | None
    global_views: _Views | None
    resource_fusion: bool | None
    replica: int
    source_rows_by_replica: Sequence[int] | None
    routing_global_tokens: int | None
    routing_views: _Views | None
    cohort_views_by_replica: _CohortViews | None
    physical_rank: int | None
    explicit_physical_rank: bool | None
    query_position: int | None
    dispatch_binding: _DispatchBinding | None
    dispatch_fast_step: bool


class _ProgramOptions(_IterationOptions, total=False):
    quant_plan: RuntimeQuantPlan | None
    stack_id: str | None


class _DraftOptions(TypedDict, total=False):
    global_views: Sequence[RequestView] | None
    prefill: bool
    replica: int
    replay_scope: str
    machine: Hardware | None
    assembly: str
    next_proposal_widths: Mapping[str, int] | None
    physical_rank: int | None


# ---------------------------------------------------------------------------
# Typed Runtime, Speculative, and Version Policy Helpers
# ---------------------------------------------------------------------------

def _recover_ssm_active(runtime: Software | None) -> bool:
    return runtime is not None and (
        runtime.recover_ssm
        or (runtime.engine_feature_essence.present and runtime.engine_feature_essence.value.speculative.recover_recurrent_state_enabled)
    )


def _async_recover_ssm_commit(runtime: Software | None) -> bool:
    if runtime is None:
        return False
    if runtime.engine_feature_essence.present and runtime.engine_feature_essence.value.speculative.cube_speculative_verify:
        return True
    spec = runtime.speculative_input
    return bool(spec.async_recover_ssm_commit or spec.wy_cube_speculative_verify)


def _ordered_unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values, False))


def _spec_method(runtime: Software | None) -> str:
    if runtime is None:
        return ""
    if runtime.engine_feature_essence.present:
        sp = runtime.engine_feature_essence.value.speculative
        if sp.method != "none":
            return sp.method
        if sp.draft_mode:
            return sp.draft_mode
    spec = runtime.speculative_input
    return (spec.spec_method or spec.draft_mode).strip().lower()


def _is_non_neural_spec(runtime: Software | None) -> bool:
    return _spec_method(runtime) in _NON_NEURAL_SPEC_METHODS


def _resolve_semantic_context(
    model: ModelSpec, runtime: Software | None, *,
    quant_plan: RuntimeQuantPlan | None = None, stack_id: str = "",
) -> tuple[str, Literal["diffusion", "target"]]:
    spine = runtime.spine_contract.value if (runtime is not None and runtime.spine_contract.present) else None
    eff_stack = (
        stack_id
        or (quant_plan.stack_id.strip() if quant_plan is not None else "")
        or (runtime.stack_context.stack_id.strip() if runtime is not None else "")
        or (spine.stack_id.strip() if spine is not None else "")
    )
    domain = spine.workload_domain.strip().lower() if spine is not None else ""
    is_dit = (
        eff_stack == "diffusion-native" or domain == "diffusion"
        or (runtime is not None and runtime.engine_feature_essence.present and runtime.engine_feature_essence.value.diffusion.enabled)
        or model.domain == "diffusion"
        or model.lowering_hints.dit_config.present
        or model.source_model_type.strip().lower().startswith("dit")
    )
    if is_dit:
        return eff_stack or "diffusion-native", "diffusion"
    return eff_stack, "target"


def _is_view_eos(view: RequestView, output_tokens_by_req: dict[str, int]) -> bool:
    if view.padding or (target_out := output_tokens_by_req.get(str(view.request_id))) is None or int(target_out) <= 0:
        return False
    phase = str(view.phase)
    if phase == "prefill":
        return bool(view.samples) and int(target_out) <= 1
    if phase != "decode" or int(view.prompt_tokens or 0) <= 0:
        return False
    return (max(0, int(view.context or 0) - int(view.prompt_tokens or 0)) + 1 + max(1, int(view.draft_advanced_tokens or 0))) >= int(target_out)


def _configured_spec_k(runtime: Software | None) -> int:
    from mindie_agent.sim.catalog.draft_spec import validate_fia_speculative_tokens

    if runtime is None:
        return 0
    if runtime.engine_feature_essence.present:
        sp = runtime.engine_feature_essence.value.speculative
        if sp.method == "none" or sp.draft_mode == "none":
            return 0
        if sp.num_speculative_tokens > 0:
            return validate_fia_speculative_tokens(sp.num_speculative_tokens)
    spec = runtime.speculative_input
    explicit_method = spec.spec_method.strip().lower()
    raw_mode = spec.draft_mode.strip().lower()
    if explicit_method == "none" or raw_mode == "none":
        return 0
    if explicit_method == "medusa":
        raise ModelingError("unsupported_speculative_method_on_ascend_v2:medusa")
    resolved_k = (
        spec.declared_proposal_tokens.value
        if spec.declared_proposal_tokens.present
        else (spec.speculative_spec.value.draft_len if spec.speculative_spec.present else 0)
    )
    return validate_fia_speculative_tokens(resolved_k) if resolved_k != 0 else 0


def _next_proposal_width_for_view(view: RequestView, *, runtime: Software | None, output_tokens_by_req: dict[str, int]) -> int:
    if view.padding or _spec_method(runtime) == "none" or _is_view_eos(view, output_tokens_by_req):
        return 0
    if view.next_draft_proposal_tokens.present:
        from mindie_agent.sim.catalog.draft_spec import validate_fia_speculative_tokens
        return validate_fia_speculative_tokens(view.next_draft_proposal_tokens.value)
    cfg_k, phase, target_out = _configured_spec_k(runtime), str(view.phase), output_tokens_by_req.get(str(view.request_id))
    if phase == "prefill":
        if not bool(view.samples):
            return 0
        return max(0, min(cfg_k, max(0, int(target_out) - 2)) if (target_out is not None and int(target_out) > 0) else cfg_k)
    if phase == "decode":
        base_k = cfg_k if cfg_k > 0 else max(0, int(view.draft_proposal_tokens or 0))
        if base_k <= 0:
            return 0
        from mindie_agent.sim.catalog.draft_spec import validate_fia_speculative_tokens
        base_k, prompt = validate_fia_speculative_tokens(base_k), int(view.prompt_tokens or 0)
        if prompt > 0 and target_out is not None and int(target_out) > 0:
            rem_after = max(0, int(target_out) - (max(0, int(view.context or 0) - prompt) + 1 + max(1, int(view.draft_advanced_tokens or 0))))
            return min(base_k, max(0, rem_after - 1))
        return base_k
    return 0


def _media_counts(runtime: Software) -> dict[str, int]:
    return {entry.request_id: entry.tokens for entry in runtime.media_engram.request_media_tokens}


def _iteration_ssa_role(phase: str) -> LogicalRole:
    if phase == "draft_prefill":
        return "draft"
    if phase == "denoise_step":
        return "denoise"
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def _selection_json(records: _Selections) -> tuple[JsonObject, ...]:
    return tuple({key: project_json(value) for key, value in record.items()} for record in records)


def _native_selections(records: _Selections) -> tuple[odc.NativeSelection, ...]:
    out: list[odc.NativeSelection] = []
    for record in records:
        selected = record.get("selected")
        if isinstance(selected, Mapping) and isinstance((impl := selected.get("implementation")), str) and impl:
            kind, sel, reason = selected.get("kind"), record.get("selector"), selected.get("reason")
            out.append(odc.NativeSelection(
                implementation=impl, selector_label=kind if isinstance(kind, str) else "",
                pass_id=sel if isinstance(sel, str) else "", reason=reason if isinstance(reason, str) else "",
            ))
    return tuple(out)


def _ngram_plan(
    *, spec_method: str, declared_runtime: Software,
    ngram_propose_views: Sequence[RequestView], next_proposal_widths: Mapping[str, int],
) -> _NgramPlan:
    if declared_runtime.engine_feature_essence.present:
        typed_min_n, typed_max_n = declared_runtime.engine_feature_essence.value.speculative.prompt_lookup_min_max
    elif declared_runtime.speculative_input.speculative_policy.present:
        typed_min_n, typed_max_n = declared_runtime.speculative_input.speculative_policy.value.prompt_lookup_min_max
    else:
        typed_min_n, typed_max_n = (0, 0)
    min_n = max(1, typed_min_n if typed_min_n > 0 else _NGRAM_DEFAULT_MIN_N)
    max_n = max(min_n, typed_max_n if typed_max_n > 0 else _NGRAM_DEFAULT_MAX_N)
    hist_lens = tuple(
        max(1, int(v.context or 0) + (
            int(v.global_q_len or v.q_len or 0) + 1 if str(v.phase) == "prefill" else max(1, int(v.draft_advanced_tokens or 0))
        ))
        for v in ngram_propose_views
    )
    next_pairs = tuple((v.request_id, int(next_proposal_widths.get(v.request_id) or 0)) for v in ngram_propose_views)
    use_gpu = spec_method == "ngram_gpu" or declared_runtime.stack_context.model_runner_v2.value_or(True)
    k_max = max(1, _configured_spec_k(declared_runtime), max((k for _, k in next_pairs), default=0))
    return _NgramPlan(
        min_n=min_n, max_n=max_n, batch=len(ngram_propose_views),
        hist_lens=hist_lens, k_max=k_max, use_gpu=use_gpu,
    )


def _parse_version_number(raw: str) -> tuple[int | None, str]:
    text = str(raw or "").strip()
    if not text:
        return 0, "empty"
    if text.startswith("v") and text[1:].isdigit():
        return int(text[1:]), "v_prefix"
    if text.isdigit():
        return int(text), "int"
    if ":v" in text and (tail := text.rsplit(":v", 1)[-1]).isdigit():
        return int(tail), "owner_v"
    return None, "opaque"


def _format_next_version(base: str, owner: str, base_num: int, style: str) -> str:
    nxt = base_num + 1
    if style == "v_prefix":
        return f"v{nxt}"
    if style == "int":
        return str(nxt)
    return f"{base.rsplit(':v', 1)[0]}:v{nxt}" if style == "owner_v" else f"{owner}:v{nxt}"


def _advance_published_version(
    input_version: str, owner: str, total_tokens: int, explicit: int | str | None = None,
    *, per_request_versions: Sequence[tuple[str, int]] = (), selected: Sequence[tuple[str, int]] = (),
) -> str:
    base = str(input_version or "").strip()
    if total_tokens <= 0:
        if explicit is not None and str(explicit).strip() and str(explicit).strip() != base:
            raise ModelingError(f"recover_ssm_non_monotonic_state_version:{owner}:zero_active:base={base or 'v0'}:published={str(explicit).strip()}")
        return base
    if per_request_versions and len({v for _, v in per_request_versions}) > 1:
        adv_by_req = {str(r): int(c) for r, c in selected}
        expected_het = f"{owner}:per_request[" + ",".join(f"{req}:v{ver + int(fr.lookup_or(adv_by_req, str(req), 0) > 0)}" for req, ver in per_request_versions) + "]"
        if explicit is not None and str(explicit).strip() and str(explicit).strip() != expected_het:
            raise ModelingError(f"recover_ssm_non_monotonic_state_version:{owner}:heterogeneous:published={str(explicit).strip()}:expected={expected_het}")
        return expected_het
    base_num, style = _parse_version_number(base)
    base_num = 0 if base_num is None else base_num
    expected = _format_next_version(base, owner, base_num, style)
    if explicit is not None and (exp_text := str(explicit).strip()):
        exp_num, _ = _parse_version_number(exp_text)
        if exp_num is None or exp_num != base_num + 1:
            raise ModelingError(f"recover_ssm_non_monotonic_state_version:{owner}:base={base or 'v0'}:published={exp_text}:expected={expected}")
        return exp_text
    return expected


def _resolve_v_tiles(intent: _CommitIntent, *, arch_family: str, align_mode: bool) -> tuple[int, int, int]:
    width, tiles, groups = recurrent.resolve_commit_tile_geometry(
        family_kind=intent.family, dk=intent.dk, dv=intent.dv, heads=intent.heads,
        arch_family=arch_family, state_dtype=intent.state_dtype, align_mode=align_mode,
    )
    if intent.v_tile_width is not None:
        width, tiles = intent.v_tile_width, max(1, math.ceil(max(1, intent.dv) / intent.v_tile_width))
    return width, tiles, groups


def _kda_split_work(
    *, ordinary_selected: Sequence[tuple[str, int]], boundary_selected: Sequence[tuple[str, int]],
    heads: int, dk: int, dv: int, state_dtype: str, kg_dtype: str, v_tiles_ord: int, v_tiles_bnd: int,
    boundary_ops: int, boundary_write: float, record_override: float | None, state_override: float | None,
) -> tuple[dict[str, int | float], dict[str, int | float]]:
    ord_work = recurrent.compute_recover_ssm_commit_work(
        family_kind="kda", heads=heads, dk=dk, dv=dv, state_dtype=state_dtype, kg_dtype=kg_dtype,
        accepted_per_request=tuple(c for _, c in ordinary_selected), v_tiles=v_tiles_ord,
        boundary_ops=0, boundary_write_bytes=0.0,
        record_bytes_override=record_override, state_bytes_override=state_override,
    )
    bnd_work = recurrent.compute_recover_ssm_commit_work(
        family_kind="kda", heads=heads, dk=dk, dv=dv, state_dtype=state_dtype, kg_dtype=kg_dtype,
        accepted_per_request=tuple(c for _, c in boundary_selected), v_tiles=v_tiles_bnd,
        boundary_ops=boundary_ops, boundary_write_bytes=boundary_write,
        record_bytes_override=record_override, state_bytes_override=state_override,
    )
    return ord_work, bnd_work


def _compute_single_layer_commit_work(
    intent: _CommitIntent, *, ord_sel: Sequence[tuple[str, int]], bnd_sel: Sequence[tuple[str, int]],
    arch_family: str, align_mode: bool, boundary_ops: int, boundary_write: float,
) -> tuple[int, int, int, int, float, float, float, float]:
    if intent.family == "kda":
        bv_ord, vt_ord, head_groups = _resolve_v_tiles(intent, arch_family=arch_family, align_mode=False)
        bv_bnd, vt_bnd, _ = _resolve_v_tiles(intent, arch_family=arch_family, align_mode=True)
        ord_w, bnd_w = _kda_split_work(
            ordinary_selected=ord_sel, boundary_selected=bnd_sel, heads=intent.heads, dk=intent.dk, dv=intent.dv,
            state_dtype=intent.state_dtype, kg_dtype=intent.gate_dtype, v_tiles_ord=vt_ord, v_tiles_bnd=vt_bnd,
            boundary_ops=boundary_ops, boundary_write=boundary_write, record_override=intent.record_bytes, state_override=intent.state_bytes,
        )
        v_tile_width, v_tiles = (bv_bnd, vt_bnd) if bnd_sel and not ord_sel else (bv_ord, vt_ord)
        return (
            v_tile_width, v_tiles, head_groups, int(ord_w["active_sequences"] + bnd_w["active_sequences"]),
            float(ord_w["record_bytes_per_token"]),
            sum(float(w["state_read_bytes"] + w["physical_tiled_record_read_bytes"]) for w in (ord_w, bnd_w)),
            float(ord_w["state_write_bytes"] + bnd_w["state_write_bytes"]),
            float(ord_w["vector_ops"] + bnd_w["vector_ops"]),
        )
    v_tile_width, v_tiles, head_groups = _resolve_v_tiles(intent, arch_family=arch_family, align_mode=align_mode)
    work = recurrent.compute_recover_ssm_commit_work(
        family_kind=intent.family, accepted_per_request=tuple(c for _, c in (*ord_sel, *bnd_sel)),
        heads=intent.heads, dk=intent.dk, dv=intent.dv, state_dtype=intent.state_dtype, kg_dtype=intent.gate_dtype,
        v_tiles=v_tiles, boundary_ops=boundary_ops, boundary_write_bytes=boundary_write,
        record_bytes_override=intent.record_bytes, state_bytes_override=intent.state_bytes,
    )
    return (
        v_tile_width, v_tiles, head_groups, int(work["active_sequences"]), float(work["record_bytes_per_token"]),
        float(work["state_read_bytes"] + work["physical_tiled_record_read_bytes"]),
        float(work["state_write_bytes"]), float(work["vector_ops"]),
    )


# ---------------------------------------------------------------------------
# Pure SSA ``*_logical`` Core Functions (native LogicalOpNode only)
# ---------------------------------------------------------------------------

def _barrier_node_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    phase: str, shape: tuple[int, ...], family: op_enums.KernelFamily = "barrier",
    dtype: DTypeCode = DTypeCode.INT32, stream: str = "", ports: oc.OpPortContract = oc.EMPTY_OP_PORT_CONTRACT,
    execution: oec.OpExecutionContract = oec.EMPTY_OP_EXECUTION_CONTRACT,
    speculative_role: Slot[SpeculativeRole] = EMPTY_SLOT,
    control_deps: tuple[str, ...] = (), is_component_exit: bool = False,
) -> LogicalOpNode:
    return LogicalOpNode(
        op_id=op_id, semantic_kind=family, layer_idx=layer, role=_iteration_ssa_role(phase),
        logical_inputs=(), logical_outputs=(TensorSpec("output", shape, dtype, 0),),
        data_deps=deps, control_deps=control_deps, quant_role="barrier", is_component_exit=is_component_exit,
        ports=ports, execution=execution, stage=stage, requests=requests, stream=stream, speculative_role=speculative_role,
    )


def _vec_node_logical(
    *, op_id: str, port_name: str, shape: tuple[int, ...], dtype: DTypeCode, deps: tuple[str, ...],
    stage: int, layer: int, requests: tuple[str, ...], phase: str, family: op_enums.KernelFamily = "elementwise",
    stream: str = "", ports: oc.OpPortContract = oc.EMPTY_OP_PORT_CONTRACT,
    quant: oc.OpQuantContract | None = None, execution: oec.OpExecutionContract = oec.EMPTY_OP_EXECUTION_CONTRACT,
    control_deps: tuple[str, ...] = (), published_port: Slot[str] = EMPTY_SLOT,
    speculative_role: Slot[SpeculativeRole] = EMPTY_SLOT, preserve_builder_ports: bool = False,
) -> LogicalOpNode:
    builder = LogicalGraphBuilder(layer_idx=layer, role=_iteration_ssa_role(phase), stage=stage, requests=requests)
    builder.native_vector(
        ((PortName(port_name), builder.input(port_name, shape, dtype)),), family=OpFamilyId(family),
        output_dtype=Slot.of(dtype), extra_deps=tuple(NodeId(d) for d in deps), name=op_id, stream=stream,
    )
    (raw,) = builder.emit_logical_nodes()
    fmt = Slot.of(op_enums.parse_numeric_format(dtype.value))
    return replace(
        raw, data_deps=deps, control_deps=control_deps, ports=raw.ports if preserve_builder_ports else ports,
        quant=oc.OpQuantContract(input_format=fmt, output_format=fmt) if quant is None else quant,
        execution=execution, published_call_output_port=published_port, speculative_role=speculative_role,
    )


def _rec_node_logical(
    *, op_id: str, port_name: str, shape: tuple[int, ...], dtype: DTypeCode,
    kind: Literal["causal_conv", "recover_ssm_commit"], deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, stream: str = "", source_boundary: Literal["", "kernel"] = "",
    execution: oec.OpExecutionContract | None = None,
) -> LogicalOpNode:
    builder = LogicalGraphBuilder(layer_idx=layer, role=_iteration_ssa_role(phase), stage=stage, requests=requests)
    builder.recurrent(
        builder.input(port_name, shape, dtype), kind=kind, family=Slot.of(OpFamilyId("elementwise")),
        output_dtype=Slot.of(dtype), name=op_id, stream=stream,
    )
    (raw,) = builder.emit_logical_nodes()
    return replace(raw, data_deps=deps, source_boundary=source_boundary, execution=raw.execution if execution is None else execution)


def _lower_media_nodes_logical(
    *, index: int, entry_id: str, model: ModelSpec, runtime: Software, mode: str,
    view: RequestView, media_tokens: int,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    _, _, _, raw_nodes, media_last, _ = _lower_media_logical(
        model=model, runtime=runtime, parallel=runtime.parallel, quant=model.quant.value,
        mode=mode, views=(view,), media_tokens_override=Slot.of(media_tokens),
    )
    if not raw_nodes:
        return (), ""
    rename = {n.op_id: f"media{index}:{n.op_id}" for n in raw_nodes}
    renamed = tuple(
        replace(
            n,
            op_id=rename[n.op_id],
            data_deps=tuple(rename[d] for d in n.data_deps) or (entry_id,),
            control_deps=tuple(rename[d] for d in n.control_deps),
            input_producers=tuple(
                (i, fr.lookup_or(rename, pid, pid), pt) for i, pid, pt in n.input_producers
            ),
        )
        for n in raw_nodes
    )
    return renamed, rename[media_last]


def _restore_target_pcp_hidden_logical(
    frontend: _FrontendIteration, nodes: list[LogicalOpNode], previous: str, *,
    views: Sequence[RequestView], model: ModelSpec, runtime: Software, mode: str,
    local_tokens: int, padded: int, requests: tuple[str, ...],
) -> tuple[str, int]:
    final_stage = runtime.parallel.pp + _feat.FINAL_LAYER
    if runtime.final_norm_scope == "all":
        finals, previous = frontend.final_mixer_logical(model, previous, prefix="", mode=mode, stage=final_stage, tokens=local_tokens, requests=requests)
        nodes.extend(finals)
    pcp = int(runtime.parallel.pcp)
    per_peer_rows, global_rows = pcp_uniform_peer_rows(views, pcp, local_rows=local_tokens)
    restored_rows, extra = max(global_rows, int(padded)), max(0, int(padded) - sum(int(v.q_len) for v in views))
    if extra > 0:
        dec_rows = sum(int(v.q_len) for v in views if v.phase != "prefill")
        pf_views = tuple(v for v in views if v.phase == "prefill")
        per_peer_rows = max(per_peer_rows, max((
            dec_rows + sum(sum(hi - lo for lo, hi in pcp_rank_chunk_ranges(int(v.global_q_len or v.q_len), pcp, r)) for v in pf_views)
            + sum(hi - lo for lo, hi in pcp_rank_chunk_ranges(extra, pcp, r)) for r in range(pcp)
        ), default=0))
    per_peer_rows = max(per_peer_rows, (restored_rows + pcp - 1) // pcp)
    hc_mult, collapse_mode = _body._resolve_hc_final_collapse(model)
    gather_hidden = (
        hc_mult * model.hidden_size
        if runtime.final_norm_scope != "all" and hc_mult > 1 and (any(lp.hc_lowrank > 0 for lp in model.layer_plans) or collapse_mode != "none")
        else model.hidden_size
    )
    pcp_nodes, previous = emit_pcp_hidden_gather_restore_logical(
        prefix="", gather_name="pcp_hidden_gather", restore_name="pcp_hidden_restore",
        stage=final_stage, layer=_feat.FINAL_LAYER, requests=requests, mode=mode, dep=previous,
        local_rows=local_tokens, global_rows=restored_rows, hidden=gather_hidden, pcp=pcp,
        act_dtype=model.activation_dtype, runtime=runtime,
        source=evidence.SOURCE_ATTENTION_CONTEXT_PARALLEL_PCP_MANAGER.reference, per_peer_rows=per_peer_rows,
    )
    if rename := {n.op_id: n.op_id.lstrip(".") for n in pcp_nodes if n.op_id.startswith(".")}:
        pcp_nodes = tuple(
            replace(
                n, op_id=fr.lookup_or(rename, n.op_id, n.op_id),
                data_deps=tuple(fr.lookup_or(rename, d, d) for d in n.data_deps),
                control_deps=tuple(fr.lookup_or(rename, d, d) for d in n.control_deps),
                input_producers=tuple((i, fr.lookup_or(rename, pid, pid), pt) for i, pid, pt in n.input_producers),
            ) for n in pcp_nodes
        )
        previous = fr.lookup_or(rename, previous, previous)
    nodes.extend(pcp_nodes)
    return previous, restored_rows


def _without_service_fragments_logical(regions: Sequence[_LogicalLoweringRegion]) -> tuple[_LogicalLoweringRegion, ...]:
    aliases: dict[str, tuple[str, ...]] = {}
    publications: dict[str, str] = {}
    result: list[_LogicalLoweringRegion] = []
    for region in regions:
        kept: list[LogicalOpNode] = []
        for node in region.nodes:
            deps = _ordered_unique(p for d in node.data_deps for p in fr.lookup_or(aliases, d, (d,))) if aliases else _ordered_unique(node.data_deps)
            if node.semantic_kind in _feat.SERVICE_FAMILIES and node.semantic_kind != "acceptance":
                aliases[node.op_id] = deps
                pub = node.ports.published_call_output.value.value if node.ports.published_call_output.present else node.published_call_output_port.value_or("")
                if pub:
                    publications.update((dep, pub) for dep in deps)
                continue
            ctrl = tuple(e.predecessor.value for e in node.ports.control_edges.value_or(()))
            exp_ctrl = _ordered_unique(p for d in ctrl for p in fr.lookup_or(aliases, d, (d,))) if aliases else _ordered_unique(ctrl)
            exp_cd = _ordered_unique(p for d in node.control_deps for p in fr.lookup_or(aliases, d, (d,))) if aliases else _ordered_unique(node.control_deps)
            ports = replace(node.ports, control_edges=Slot.of(tuple(oc.ControlEdgeRecord(NodeId(d)) for d in exp_ctrl))) if ctrl != exp_ctrl else node.ports
            kept.append(replace(node, data_deps=deps, control_deps=exp_cd, ports=ports) if deps != node.data_deps or exp_cd != node.control_deps or ports is not node.ports else node)
        result.append(replace(region, nodes=tuple(kept)))
    if not publications:
        return tuple(result)
    return tuple(
        replace(r, nodes=tuple(
            replace(n, published_call_output_port=Slot.of(publications[n.op_id]),
                    ports=replace(n.ports, published_call_output=Slot.of(PortName(publications[n.op_id]))))
            if n.op_id in publications else n for n in r.nodes
        )) for r in result
    )


def _publish_draft_result_logical(regions: list[_LogicalLoweringRegion], ready: str | Sequence[str], port: str) -> None:
    owners = {ready} if isinstance(ready, str) else set(ready)
    for idx, reg in enumerate(regions):
        if any(n.op_id in owners for n in reg.nodes):
            regions[idx] = replace(reg, nodes=tuple(
                replace(n, published_call_output_port=Slot.of(port), ports=replace(n.ports, published_call_output=Slot.of(PortName(port))))
                if n.op_id in owners else n for n in reg.nodes
            ))


def bind_iteration_cache_pool_logical(
    nodes: Sequence[LogicalOpNode], model: ModelSpec, abis: tuple[CacheStateABI, ...], *, arch: str, flat_slab: bool,
) -> tuple[LogicalOpNode, ...]:
    """Bind target MLA KV-cache pool operands onto SSA ``LogicalOpNode`` records."""
    pools = {a.native_layer: a for a in abis if a.scope == "target" and a.component_role == "mla_latent" and a.pool_region.present}
    if not pools:
        return tuple(nodes)
    layers, bound, versions = {lp.index: native_layer_id(lp) for lp in model.layer_plans}, list[LogicalOpNode](), Counter[str]()
    for node in nodes:
        abi = pools.get(layers[node.layer_idx]) if node.layer_idx in layers else None
        if abi is not None and node.role != "draft":
            backing = abi.pool_region.value.backing_id
            operands = _mla_cache.paired_mla_pool_operands_logical(node, abi, arch=arch, flat_slab=flat_slab, version=versions[backing])
            bound.extend(operands)
            if len(operands) > 1 and _mla_cache.paired_mla_pool_writer_logical(node):
                versions[backing] += 1
        else:
            bound.append(node)
    return tuple(bound)


def _append_non_neural_ngram_propose_logical(
    nodes: Sequence[LogicalOpNode], *, spec_method: str, declared_runtime: Software, runtime: Software,
    committed: LogicalOpNode, ngram_propose_views: Sequence[RequestView], next_proposal_widths: Mapping[str, int], mode: str,
) -> tuple[LogicalOpNode, ...]:
    plan = _ngram_plan(spec_method=spec_method, declared_runtime=declared_runtime, ngram_propose_views=ngram_propose_views, next_proposal_widths=next_proposal_widths)
    if plan.use_gpu:
        stage, reqs = runtime.parallel.pp - 1, tuple(v.request_id for v in ngram_propose_views)
        gpu_exec = oec.OpExecutionContract(
            lowering=oec.OpLoweringContract(semantic_family=Slot.of(OpFamilyId("elementwise"))),
            speculation=oec.OpSpeculationContract(
                ngram_speculator=Slot.of("NgramGPUSpeculator"),
                prompt_lookup_min=Slot.of(plan.min_n), prompt_lookup_max=Slot.of(plan.max_n),
            ),
        )
        scan = _vec_node_logical(op_id="ngram_gpu_scan", port_name="history", shape=(plan.batch, max(plan.hist_lens, default=1)), dtype=DTypeCode.INT32, deps=(committed.op_id,), stage=stage, layer=-1, requests=reqs, phase=mode, execution=gpu_exec)
        prop = _vec_node_logical(op_id="ngram_gpu_propose", port_name="matches", shape=(plan.batch, plan.k_max), dtype=DTypeCode.INT32, deps=(scan.op_id,), stage=stage, layer=-1, requests=reqs, phase=mode, execution=gpu_exec)
        return (*nodes, scan, prop)
    return tuple(
        replace(n, execution=replace(n.execution, speculation=replace(
            n.execution.speculation, ngram_speculator=Slot.of("NgramHostSpeculator"),
            prompt_lookup_min=Slot.of(plan.min_n), prompt_lookup_max=Slot.of(plan.max_n),
        ))) if n.op_id == committed.op_id else n for n in nodes
    )


def _lower_rejection_logical(
    views: Sequence[RequestView], model: ModelSpec, previous: str, *,
    stage: int, mode: str, requests: tuple[str, ...],
) -> LogicalOpNode:
    rows = sum(v.q_len if v.phase == "decode" else 1 for v in views if v.samples and not v.padding)
    return _vec_node_logical(
        op_id="accept", port_name="logits", shape=(rows, 1), dtype=DTypeCode.FP32, deps=(previous,),
        stage=stage, layer=-1, requests=requests, phase=mode, family="acceptance",
        ports=oc.OpPortContract(published_call_output=Slot.of(PortName("acceptance"))),
        execution=oec.OpExecutionContract(
            lowering=oec.OpLoweringContract(semantic_family=Slot.of(OpFamilyId("acceptance"))),
            token_work=oec.OpTokenWorkContract(vocab_size=Slot.of(model.vocab_size)),
            speculation=oec.OpSpeculationContract(consumes_rng=Slot.of(False)),
        ),
        published_port=Slot.of("acceptance"), speculative_role=Slot.of("rejection_sample"),
    )


def _append_service_tail_logical(
    nodes: list[LogicalOpNode], plan: IterationPlan, views: Sequence[RequestView], previous: str, *,
    stage: int, mode: str, requests: tuple[str, ...],
) -> tuple[int, LogicalOpNode]:
    proposal_count = sum(v.draft_proposal_tokens for v in plan.requests if not v.padding)
    committed = _barrier_node_logical(
        op_id="token_commit", deps=(previous,), stage=stage, layer=-1,
        requests=tuple(v.request_id for v in views if v.samples), phase=mode, shape=(len(requests),),
        family="token_commit", speculative_role=Slot.of("cache_commit") if proposal_count else EMPTY_SLOT,
    )
    nodes.append(committed)
    return proposal_count, committed


def _annotate_geometry_logical(nodes: Sequence[LogicalOpNode], *, active_rows: int, physical_rows: int) -> tuple[LogicalOpNode, ...]:
    active, physical = Slot.of(active_rows), Slot.of(physical_rows)
    return tuple(
        replace(n, capture=Slot.of(replace(
            (cap := fr.node_capture(n)),
            bucket=cap.bucket if cap.bucket.present or not physical_rows else physical,
            graph_active_query_rows=active, graph_physical_query_rows=physical,
        ))) for n in nodes
    )


def _append_draft_proposal_transfer_logical(
    regions: list[_LogicalLoweringRegion], *, producers: Sequence[_DraftProducer],
    runtime: Software, previous: str, widths: Mapping[str, int] | None = None,
) -> str:
    if runtime.parallel.pp <= 1:
        return previous
    from .speculation import build_draft_proposal_transfer_logical

    wmap = dict(widths or {})

    def gen_k(v: RequestView) -> int:
        key = str(v.request_id)
        return max(0, int(wmap[key] or 0)) if key in wmap else max(0, int(v.draft_proposal_tokens or 0))
    deps, prop_views, target_idx = list[str](), list[RequestView](), None
    for views, is_pre, last_act in producers:
        if local := [v for v in views if not v.padding and (not is_pre or bool(v.samples)) and gen_k(v) > 0]:
            target_idx, dep = last_act
            deps.append(dep)
            prop_views.extend(local)
    if target_idx is None or not prop_views:
        return previous
    (xfer,) = build_draft_proposal_transfer_logical(
        deps=_ordered_unique(deps), total_proposals=sum(gen_k(v) for v in prop_views), pp=runtime.parallel.pp,
        requests=tuple(v.request_id for v in prop_views), rows_by_request={v.request_id: gen_k(v) for v in prop_views},
    )
    regions[target_idx] = replace(regions[target_idx], nodes=(*regions[target_idx].nodes, xfer))
    return xfer.op_id


# ---------------------------------------------------------------------------
# Pure SSA RecoverSSM Commit Core (native LogicalGraphBuilder.emit_logical_nodes)
# ---------------------------------------------------------------------------

def _recover_state_owner_logical(node: LogicalOpNode) -> str:
    rewrite = node.execution.rewrite
    return domain_id_text(rewrite.value.owner_id, f"layer{node.layer_idx}") if rewrite.present else f"layer{node.layer_idx}"


def _is_pending_commit_logical(node: LogicalOpNode) -> bool:
    return is_recover_ssm_intent(node)


def _has_following_speculative_draft_logical(
    nodes: Sequence[LogicalOpNode], views: Sequence[RequestView], runtime: Software | None,
) -> bool:
    if any(fr.node_capture(n).producer_scope in _DRAFT_LAYER_SCOPES or n.op_id.startswith("draft") for n in nodes):
        return True
    return bool(nodes and all(_is_pending_commit_logical(n) for n in nodes)
                and _spec_method(runtime) not in _NON_NEURAL_SPEC_METHODS
                and any(int(v.draft_proposal_tokens or 0) > 0 for v in views))


def _commit_intent_logical(node: LogicalOpNode, plan: LayerPlan | None) -> _CommitIntent:
    rec, kernels = node.execution.recurrent, node.execution.kernels
    kernel = kernels.value.recurrent if kernels.present else EMPTY_SLOT
    params, conv = (kernel.value.recover_ssm, kernel.value.causal_conv) if kernel.present else (EMPTY_SLOT, EMPTY_SLOT)
    shape = fr.node_primary_shape(node)
    if len(shape) != _RANK_4D:
        raise ModelingError(f"recover_ssm_commit_intent_geometry_required:{node.op_id}")
    _, heads, dk, dv = shape
    dk, dv = rec.dk.value_or(dk), rec.dv.value_or(dv)
    if kernel.present and kernel.value.gdn.present:
        heads = kernel.value.gdn.value.hv
    elif kernel.present and kernel.value.kda.present:
        heads = kernel.value.kda.value.heads
    family = rec.recurrent_attention_kind.text_or(plan.attention if plan is not None else "kda")
    state_dtype = (
        node.quant.state_dtype.value.value if node.quant.state_dtype.present
        else kernel.value.state_dtype if kernel.present
        else plan.recurrent_state_dtype if plan is not None else "fp32"
    )
    gate_dtype = params.value.kg_dtype if params.present else ("fp32" if family == "gdn" else fr.node_primary_dtype(node).value or _KDA_REPLAY_GATE_DTYPE)
    history = rec.kernel_width.value_or(plan.conv_kernel if plan is not None else 0)
    state_port = next((p for p in node.ports.tensor_inputs if p.port.value == "state"), None)
    align_mode = params.value.align_mode == "mrv2_aligned" if params.present else None
    align_mode = None if (family == "gdn" and align_mode is False) else align_mode
    return _CommitIntent(
        family=family, scope=plan.scope if plan is not None else "", heads=heads, dk=dk, dv=dv,
        state_dtype=state_dtype, gate_dtype=gate_dtype,
        conv_dim=conv.value.channels if conv.present else heads * (2 * dk + dv),
        conv_history=conv.value.state_history_slots if conv.present else (max(0, history - 1) if history else KDA_CONV_DEFAULT_HISTORY_LEN),
        align_mode=align_mode, mamba_block_size=params.value.mamba_block_size if params.present else 0,
        record_bytes=float(params.value.record_bytes_per_token) if params.present and params.value.record_bytes_per_token else None,
        state_bytes=float(state_port.storage_bytes.value) if state_port is not None and state_port.storage_bytes.present else None,
        v_tile_width=kernel.value.gdn.value.bv if kernel.present and kernel.value.gdn.present else None,
    )


def _prepare_commit_group_logical(
    intent: _CommitIntent, selected: Sequence[tuple[str, int]], *, active: Sequence[RequestView],
    runtime: Software | None, machine: Hardware | None, async_commit: bool, family_kind: str,
    gdn_shared_prefix_default: bool = False,
) -> _PreparedCommitGroup:
    arch_family = recurrent._resolve_arch_family(runtime, machine=machine)
    align_mode = recurrent._is_align_mode_active(intent.align_mode, runtime) or (
        gdn_shared_prefix_default and intent.align_mode is None and runtime is not None and runtime.prefix_cache_mode == "shared"
    )
    phys_aivs = recurrent._available_aivs(machine)
    state_elements = intent.heads * intent.dk * intent.dv
    ord_sel, bnd_sel, bnd_ops, bnd_write, bnd_count = recurrent._evaluate_align_boundaries(
        [(r, c) for r, c in selected if c > 0], active_views=active, runtime=runtime,
        mamba_block_size=intent.mamba_block_size, state_elements=state_elements,
        state_bytes=intent.state_bytes if intent.state_bytes is not None else state_elements * dtype_bytes(intent.state_dtype),
        align_mode=align_mode, family_kind=family_kind,
    )
    return _PreparedCommitGroup(
        arch_family=arch_family, align_mode=align_mode, phys_aivs=phys_aivs,
        available_aivs=recurrent._cap_async_commit_aivs(phys_aivs, async_commit),
        commit_stream=ASYNC_COMMIT_STREAM if async_commit else "",
        ord_sel=tuple(odc.RequestTokenCount(r, c) for r, c in ord_sel),
        bnd_sel=tuple(odc.RequestTokenCount(r, c) for r, c in bnd_sel),
        bnd_ops=bnd_ops, bnd_write=bnd_write,
        bnd_count=bnd_count, valid_ids=frozenset(r for r, _ in (*ord_sel, *bnd_sel)),
    )


def _state_port_versions_logical(
    node: LogicalOpNode, owner: str, version: str, sequence: _CommitRequests, active: Sequence[RequestView],
) -> _LayerPublicationLogical:
    views = {str(v.request_id): v for v in active}
    req_versions = tuple((r, views[r].state_version) for r, _ in sequence if r in views)
    override = next((p.data_version.value for p in node.ports.tensor_outputs if p.port.value == "state" and p.data_version.present), None)
    published = _advance_published_version(version, owner, sum(c for _, c in sequence), explicit=override, per_request_versions=req_versions, selected=sequence)
    state_in_list = [odc.TensorGeometry(PortName("state"), data_version=Slot.of(version))]
    state_out_list = [odc.TensorGeometry(PortName("state"), data_version=Slot.of(published))]
    for req, count in sequence:
        if (view := views.get(req)) is not None:
            s_in = odc.TensorGeometry(
                PortName(f"state.{req}"), data_version=Slot.of(view.state_version),
                producer=Slot.of(state_input_node_id(view.previous_state_publication)) if view.previous_state_publication else EMPTY_SLOT,
            )
            state_in_list.append(s_in)
            state_out_list.append(replace(s_in, producer=EMPTY_SLOT, data_version=Slot.of(view.state_version + int(count > 0))))
    return _LayerPublicationLogical(
        node, owner, tuple(max(1, views[r].q_len) for r, _ in sequence if r in views),
        tuple(odc.RequestTokenCount(r, c) for r, c in sequence), tuple(state_in_list), tuple(state_out_list),
    )


def _publication_execution_logical(node: LogicalOpNode, pub: _LayerPublicationLogical) -> LogicalOpNode:
    rewrite = node.execution.rewrite.value_or(oxc.RewriteExecutionDeclaration())
    return replace(
        node, ports=replace(node.ports, tensor_inputs=pub.state_inputs, tensor_outputs=pub.state_outputs),
        execution=replace(
            node.execution,
            rewrite=Slot.of(replace(rewrite, owner_id=Slot.of(NodeId(pub.owner)), state_effect=Slot.of(True))),
            token_work=replace(node.execution.token_work, selected_tokens_by_request=pub.selected),
        ),
    )


def _bind_commit_native_call_logical(
    candidate: LogicalOpNode, *, binding: KernelBinding, plan_kernel: str, intent: _CommitIntent,
    publication: _LayerPublicationLogical, mode: str, layers: int, active_count: int,
    record_bytes: float, v_tile_width: int, align_mode: bool, async_commit: bool,
    active_aivs: int, launched_blocks: int, state_write_bytes: float, boundary_ops: int = 0,
) -> LogicalOpNode:
    symbol = SymbolName(binding.kernel_id)
    native_kinds = (symbol, SymbolName(plan_kernel)) if plan_kernel else (symbol,)
    candidate = _publication_execution_logical(candidate, publication)
    spec = ls.RecurrentKernelSpec(
        variant="recover_ssm_commit", lengths=publication.lengths,
        dtype=fr.node_primary_dtype(candidate), state_dtype=parse_dtype_code(intent.state_dtype),
        gdn=Slot.of(ls.GdnParams(intent.heads, intent.heads, intent.heads, intent.dk, intent.dv, bv=v_tile_width)) if intent.family == "gdn" else EMPTY_SLOT,
        kda=Slot.of(ls.KdaParams(intent.heads, intent.heads, intent.dk, intent.dv)) if intent.family == "kda" else EMPTY_SLOT,
        recover_ssm=Slot.of(ls.RecoverSsmParams(
            max_num_seqs=len(publication.selected), mamba_block_size=intent.mamba_block_size,
            record_bytes_per_token=int(record_bytes), kg_dtype=parse_dtype_code(intent.gate_dtype),
            async_commit=async_commit, align_mode="mrv2_aligned" if align_mode else "none",
            accepted_lengths=Slot.of(tuple(i.tokens for i in publication.selected)), num_layers=layers, boundary_ops=boundary_ops,
        )),
    )
    kernels = candidate.execution.kernels.value_or(oxc.KernelExecutionDeclarations())
    return replace(
        candidate, quant=replace(candidate.quant, state_dtype=Slot.of(DTypeCode(intent.state_dtype))),
        execution=replace(
            candidate.execution,
            recurrent=replace(
                candidate.execution.recurrent,
                state_contract=Slot.of(op_enums.parse_recurrent_state_contract(mode)),
                recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(intent.family)),
                dk=Slot.of(intent.dk), dv=Slot.of(intent.dv), recover_ssm=Slot.of(True),
                async_recover_ssm_commit=Slot.of(async_commit), state_write_bytes=Slot.of(state_write_bytes),
                num_layers=Slot.of(layers), state_rows=Slot.of(active_count),
            ),
            lowering=replace(
                candidate.execution.lowering, native_kind=Slot.of(symbol), native_kinds=native_kinds,
                execution_core=Slot.of("aiv"), active_aivs=Slot.of(active_aivs), launched_blocks=Slot.of(launched_blocks),
                native_call=Slot.of(odc.NativeCallDeclaration(
                    abi_id=Slot.of(binding.kernel_id), caller=Slot.of(binding.kernel_id),
                    inputs=publication.state_inputs, outputs=publication.state_outputs,
                    native_kinds=tuple(n.value for n in native_kinds),
                )),
            ),
            kernels=Slot.of(replace(kernels, recurrent=Slot.of(spec), lengths=Slot.of(publication.lengths), active_sequences=Slot.of(active_count))),
        ),
    )


def _build_shared_kda_plan_and_conv_logical(
    *, stage: int, phase: str, requests: tuple[str, ...], plan_deps: tuple[str, ...],
    verify_deps: tuple[str, ...], num_layers: int, active_count: int, align_mode: bool,
    intent: _CommitIntent, group_suffix: str = "", boundary_count: int = 0,
    commit_stream: str = "", capped_aivs: int | None = None,
) -> tuple[LogicalOpNode, LogicalOpNode]:
    batch = max(1, len(requests))
    plan_exec = oec.OpExecutionContract(
        lowering=oec.OpLoweringContract(native_kind=Slot.of(SymbolName(KDA_COMMIT_PLAN_KERNEL_NAME)), active_aivs=Slot.of(capped_aivs) if commit_stream and capped_aivs else EMPTY_SLOT),
        recurrent=oec.OpRecurrentContract(state_contract=Slot.of("commit_plan"), recurrent_attention_kind=Slot.of("kda"), async_recover_ssm_commit=Slot.of(bool(commit_stream)), num_layers=Slot.of(num_layers)),
    )
    plan_node = _vec_node_logical(
        op_id=f"s{stage}.kda_prepare_commit_plan{group_suffix}", port_name="requests", shape=(batch,),
        dtype=DTypeCode.INT32, deps=plan_deps, stage=stage, layer=-1, requests=requests, phase=phase,
        stream=commit_stream, quant=oc.EMPTY_OP_QUANT_CONTRACT, execution=plan_exec, preserve_builder_ports=True,
    )
    conv_dim, conv_hist = intent.conv_dim, intent.conv_history
    conv_elems = (active_count + (max(0, int(boundary_count)) if align_mode else 0)) * num_layers * conv_dim * conv_hist
    conv_bytes = float(conv_elems * KDA_CONV_ELEMENT_BYTES)
    conv_node = _rec_node_logical(
        op_id=f"s{stage}.kda_compact_conv_state{group_suffix}", port_name="conv_state",
        shape=(active_count, num_layers, conv_dim, conv_hist), dtype=DTypeCode.BF16, kind="causal_conv",
        deps=_ordered_unique((plan_node.op_id, *verify_deps)), stage=stage, layer=-1, requests=requests, phase=phase, stream=commit_stream,
        execution=replace(
            plan_exec,
            lowering=replace(plan_exec.lowering, native_kind=Slot.of(SymbolName(KDA_CONV_COMPACT_KERNEL_NAME))),
            recurrent=replace(plan_exec.recurrent, state_contract=Slot.of("conv_compact"), history_shape=Slot.of((active_count, num_layers, conv_dim, conv_hist)), state_write_bytes=Slot.of(conv_bytes)),
            kernels=Slot.of(oxc.KernelExecutionDeclarations(recurrent=Slot.of(ls.RecurrentKernelSpec(variant="causal_conv_update", causal_conv=Slot.of(ls.CausalConvParams(conv_dim, conv_hist + 1, state_history_slots=conv_hist)))))),
        ),
    )
    return plan_node, conv_node


def _build_shared_kda_physical_commit_logical(
    *, op_id: str, commit_kind: str, stage: int, phase: str, requests: tuple[str, ...], deps: tuple[str, ...],
    selected_subset: Sequence[tuple[str, int]], active: Sequence[RequestView], work_per_layer: Mapping[str, int | float],
    num_layers: int, covered_layers: tuple[int, ...], heads: int, dk: int, dv: int, state_dtype: str,
    v_tile_width: int, v_tiles: int, head_groups: int, align_mode: bool, k_binding: KernelBinding,
    available_aivs: int | None, publication: _LayerPublicationLogical, intent: _CommitIntent,
    total_aivs: int | None = None, commit_stream: str = "",
) -> LogicalOpNode:
    scale = float(max(1, num_layers))
    active_count, total_tokens = int(work_per_layer["active_sequences"]), int(work_per_layer["total_tokens"])
    read = (float(work_per_layer["state_read_bytes"]) + float(work_per_layer["physical_tiled_record_read_bytes"])) * scale
    write, vector = float(work_per_layer["state_write_bytes"]) * scale, float(work_per_layer["vector_ops"]) * scale
    req_lengths = tuple(max(1, next((v.q_len for v in active if v.request_id == r), 1)) for r, _ in selected_subset)
    sched = recurrent._commit_owner_schedule(
        active_count, heads, dk, dv, total_tokens, read, write, vector, state_dtype,
        num_layers=num_layers, v_tiles=v_tiles, head_groups=head_groups, available_aivs=available_aivs, total_aivs=total_aivs,
    )
    cand = _rec_node_logical(
        op_id=op_id, port_name="state", shape=(max(1, active_count), num_layers, heads, dv), dtype=parse_dtype_code(state_dtype),
        kind="recover_ssm_commit", deps=deps, stage=stage, layer=covered_layers[0] if len(covered_layers) == 1 else -1,
        requests=requests, phase=phase, stream=commit_stream, source_boundary="kernel",
    )
    return _bind_commit_native_call_logical(
        cand, binding=k_binding, plan_kernel=KDA_COMMIT_PLAN_KERNEL_NAME, intent=intent,
        publication=replace(publication, lengths=req_lengths, selected=tuple(odc.RequestTokenCount(r, c) for r, c in selected_subset)),
        mode="commit" if commit_kind == "ordinary" else "commit_boundary", layers=num_layers, active_count=active_count,
        record_bytes=float(work_per_layer["record_bytes_per_token"]), v_tile_width=v_tile_width, align_mode=align_mode,
        async_commit=bool(commit_stream), active_aivs=sched.active_owners, launched_blocks=sched.launched_owners,
        state_write_bytes=write, boundary_ops=int(work_per_layer["boundary_ops"]),
    )


def _collect_group_pub_records_logical(
    group: Sequence[_CommitMemberLogical], *, active: Sequence[RequestView],
    events: Mapping[str, str], bindings: Mapping[str, str], valid_req_ids: frozenset[str],
) -> tuple[list[str], list[str], list[_LayerPublicationLogical]]:
    plan_deps, verify_deps, records = list[str](), list[str](), list[_LayerPublicationLogical]()
    for node, _, owner, version, selected in group:
        if missing := [r for r, _ in selected if r not in events]:
            raise ModelingError("recover_ssm_commit_requires_acceptance_event:" + ",".join(sorted(missing)))
        plan_deps.extend(events[r] for r, _ in selected)
        if (binding := bindings.get(owner)) is not None:
            plan_deps.append(binding)
        verify_deps.extend(node.data_deps)
        pub = _state_port_versions_logical(node, owner, version, tuple((r, c if r in valid_req_ids else 0) for r, c in selected), active)
        plan_deps.extend(p.producer.value.value for p in pub.state_inputs if p.producer.present)
        records.append(pub)
    return plan_deps, verify_deps, records


def _emit_layer_publish_barriers_logical(
    records: Sequence[_LayerPublicationLogical], *, family_kind: str, phys_dep_tuple: tuple[str, ...],
    barrier_stream: str = "",
) -> tuple[LogicalOpNode, ...]:
    ctrl_edges, rec_kind = tuple(oc.ControlEdgeRecord(NodeId(d)) for d in phys_dep_tuple), op_enums.parse_recurrent_kind(family_kind)
    out: list[LogicalOpNode] = []
    for pub in records:
        intent = pub.intent
        bound = _publication_execution_logical(
            _barrier_node_logical(
                op_id=intent.op_id, deps=phys_dep_tuple, stage=intent.stage, layer=intent.layer_idx,
                requests=intent.requests, phase=intent.role, shape=(len(pub.selected),), family="barrier",
                dtype=DTypeCode.INT32, stream=barrier_stream, control_deps=phys_dep_tuple, is_component_exit=True,
                ports=oc.OpPortContract(component_exit=Slot.of(True), control_edges=Slot.of(ctrl_edges)),
                execution=oec.OpExecutionContract(recurrent=oec.OpRecurrentContract(state_contract=Slot.of("state_publish"), recurrent_attention_kind=Slot.of(rec_kind))),
            ),
            pub,
        )
        out.append(bound)
    return tuple(out)


def _materialize_shared_kda_group_logical(
    group: Sequence[_CommitMemberLogical], *, active: Sequence[RequestView], events: Mapping[str, str],
    bindings: Mapping[str, str], runtime: Software | None, machine: Hardware | None,
    group_suffix: str = "", async_commit: bool = False,
) -> tuple[LogicalOpNode, ...]:
    first_node, intent, first_owner, _, first_sel = group[0]
    stage, phase, heads, dk, dv, state_dtype = first_node.stage, first_node.role, intent.heads, intent.dk, intent.dv, intent.state_dtype
    prep = _prepare_commit_group_logical(intent, first_sel, active=active, runtime=runtime, machine=machine, async_commit=async_commit, family_kind="kda")
    k_binding = recurrent._commit_kernel_binding(family_kind="kda", runtime=runtime, arch_family=prep.arch_family)
    plan_deps_list, verify_deps_list, layer_pubs = _collect_group_pub_records_logical(group, active=active, events=events, bindings=bindings, valid_req_ids=prep.valid_ids)
    bv_ord, vt_ord, hg_ord = _resolve_v_tiles(intent, arch_family=prep.arch_family, align_mode=False)
    bv_bnd, vt_bnd, hg_bnd = _resolve_v_tiles(intent, arch_family=prep.arch_family, align_mode=True)
    ord_pairs, bnd_pairs = _sel_pairs(prep.ord_sel), _sel_pairs(prep.bnd_sel)
    ord_work, bnd_work = _kda_split_work(
        ordinary_selected=ord_pairs, boundary_selected=bnd_pairs, heads=heads, dk=dk, dv=dv,
        state_dtype=state_dtype, kg_dtype=intent.gate_dtype, v_tiles_ord=vt_ord, v_tiles_bnd=vt_bnd,
        boundary_ops=prep.bnd_ops, boundary_write=prep.bnd_write, record_override=intent.record_bytes, state_override=intent.state_bytes,
    )
    num_layers, covered_layers = len(group), tuple(m[0].layer_idx for m in group)
    reqs, plan_deps, verify_deps = _ordered_unique(r for r, _ in first_sel), _ordered_unique(plan_deps_list), _ordered_unique(verify_deps_list)
    plan_node, conv_node = _build_shared_kda_plan_and_conv_logical(
        stage=stage, phase=phase, requests=reqs, plan_deps=plan_deps, verify_deps=verify_deps, num_layers=num_layers,
        active_count=len(ord_pairs) + len(bnd_pairs), align_mode=prep.align_mode, intent=intent, group_suffix=group_suffix,
        boundary_count=prep.bnd_count, commit_stream=prep.commit_stream, capped_aivs=prep.available_aivs,
    )
    out_nodes, physical_ids = [plan_node, conv_node], list[str]()
    phys_deps = _ordered_unique((plan_node.op_id, conv_node.op_id, *verify_deps))
    shared_pub = replace(layer_pubs[0], owner=f"stage{stage}.kda{group_suffix}" if num_layers > 1 else first_owner)

    def _build_phys(
        *, op_id: str, commit_kind: str, req_ids: tuple[str, ...], selected_subset: Sequence[tuple[str, int]],
        work_per_layer: Mapping[str, int | float], v_tile_width: int, v_tiles: int, head_groups: int, align_mode: bool,
    ) -> LogicalOpNode:
        return _build_shared_kda_physical_commit_logical(
            op_id=op_id, commit_kind=commit_kind, stage=stage, phase=phase, requests=req_ids, deps=phys_deps,
            selected_subset=selected_subset, active=active, work_per_layer=work_per_layer, num_layers=num_layers,
            covered_layers=covered_layers, heads=heads, dk=dk, dv=dv, state_dtype=state_dtype,
            v_tile_width=v_tile_width, v_tiles=v_tiles, head_groups=head_groups, align_mode=align_mode,
            k_binding=k_binding, available_aivs=prep.available_aivs, publication=shared_pub, intent=intent,
            total_aivs=prep.phys_aivs, commit_stream=prep.commit_stream,
        )

    if prep.align_mode or ord_pairs or not bnd_pairs:
        ord_counts = dict(ord_pairs)
        ord_n = _build_phys(
            op_id=f"s{stage}.recover_ssm_commit{group_suffix}", commit_kind="ordinary", req_ids=reqs,
            selected_subset=tuple((r, fr.lookup_or(ord_counts, r, 0)) for r in reqs), work_per_layer=ord_work,
            v_tile_width=bv_ord, v_tiles=vt_ord, head_groups=hg_ord, align_mode=prep.align_mode,
        )
        out_nodes.append(ord_n)
        physical_ids.append(ord_n.op_id)
    if bnd_pairs:
        bnd_n = _build_phys(
            op_id=f"s{stage}.recover_ssm_commit_boundary{group_suffix}", commit_kind="boundary",
            req_ids=tuple(r for r, _ in bnd_pairs), selected_subset=bnd_pairs, work_per_layer=bnd_work,
            v_tile_width=bv_bnd, v_tiles=vt_bnd, head_groups=hg_bnd, align_mode=True,
        )
        out_nodes.append(bnd_n)
        physical_ids.append(bnd_n.op_id)
    out_nodes.extend(_emit_layer_publish_barriers_logical(layer_pubs, family_kind="kda", phys_dep_tuple=tuple(physical_ids), barrier_stream=prep.commit_stream))
    return tuple(out_nodes)


def _materialize_shared_gdn_group_logical(
    group: Sequence[_CommitMemberLogical], *, active: Sequence[RequestView], events: Mapping[str, str],
    bindings: Mapping[str, str], runtime: Software | None, machine: Hardware | None,
    group_suffix: str = "", async_commit: bool = False,
) -> tuple[LogicalOpNode, ...]:
    first_node, intent, first_owner, _, first_sel = group[0]
    stage, phase, heads, dk, dv, state_dtype = first_node.stage, first_node.role, intent.heads, intent.dk, intent.dv, intent.state_dtype
    prep = _prepare_commit_group_logical(intent, first_sel, active=active, runtime=runtime, machine=machine, async_commit=async_commit, family_kind="gdn", gdn_shared_prefix_default=True)
    plan_deps, verify_deps, layer_pubs = _collect_group_pub_records_logical(group, active=active, events=events, bindings=bindings, valid_req_ids=prep.valid_ids)
    v_w, v_t, h_grp, active_cnt, record, read_l, write_l, vec_l = _compute_single_layer_commit_work(
        intent, ord_sel=_sel_pairs(prep.ord_sel), bnd_sel=_sel_pairs(prep.bnd_sel), arch_family=prep.arch_family,
        align_mode=prep.align_mode, boundary_ops=prep.bnd_ops, boundary_write=prep.bnd_write,
    )
    k_binding = recurrent._commit_kernel_binding(family_kind="gdn", runtime=runtime, arch_family=prep.arch_family, grouped_heads=h_grp < heads)
    num_layers, covered_layers = len(group), tuple(m[0].layer_idx for m in group)
    scale, reqs, commit_deps = float(num_layers), _ordered_unique(r for r, _ in first_sel), _ordered_unique((*plan_deps, *verify_deps))
    pub = replace(layer_pubs[0], owner=f"stage{stage}.gdn{group_suffix}" if num_layers > 1 else first_owner)
    read, write, vector = read_l * scale, write_l * scale, vec_l * scale
    sched = recurrent._commit_owner_schedule(
        active_cnt, heads, dk, dv, sum(r.tokens for r in pub.selected), read, write, vector, state_dtype,
        num_layers=num_layers, v_tiles=v_t, head_groups=h_grp, available_aivs=prep.available_aivs, total_aivs=prep.phys_aivs,
    )
    commit_node = _bind_commit_native_call_logical(
        _rec_node_logical(
            op_id=f"s{stage}.recover_ssm_commit{group_suffix}", port_name="state",
            shape=(max(1, active_cnt), num_layers, heads, dv), dtype=parse_dtype_code(state_dtype),
            kind="recover_ssm_commit", deps=commit_deps, stage=stage,
            layer=covered_layers[0] if len(covered_layers) == 1 else -1, requests=reqs, phase=phase,
            stream=prep.commit_stream, source_boundary="kernel",
        ),
        binding=k_binding, plan_kernel="", intent=intent, publication=pub, mode="commit", layers=num_layers,
        active_count=active_cnt, record_bytes=record, v_tile_width=v_w, align_mode=prep.align_mode,
        async_commit=async_commit, active_aivs=sched.active_owners, launched_blocks=sched.launched_owners,
        state_write_bytes=write, boundary_ops=prep.bnd_ops,
    )
    replay = _ordered_unique(m[0].data_deps[0] for m in group)
    ctrl_deps = tuple(d for d in commit_deps if d not in replay)
    merged_in = dict.fromkeys((*commit_node.ports.input_bindings.value_or(()), *(oc.PortBindingRecord(NodeId(d), PortName("replay")) for d in replay)), False)
    commit_node = replace(
        commit_node, is_component_exit=True, control_deps=ctrl_deps,
        ports=replace(commit_node.ports, component_exit=Slot.of(True), control_edges=Slot.of(tuple(oc.ControlEdgeRecord(NodeId(d)) for d in ctrl_deps)), input_bindings=Slot.of(tuple(merged_in))),
    )
    barriers = _emit_layer_publish_barriers_logical(
        layer_pubs, family_kind="gdn", phys_dep_tuple=(commit_node.op_id,), barrier_stream=prep.commit_stream,
    )
    return (commit_node, *barriers)


def _materialize_commit_node_logical(
    node: LogicalOpNode, *, intent: _CommitIntent, owner: str, version: str, selected: list[tuple[str, int]],
    active: Sequence[RequestView], events: Mapping[str, str], bindings: Mapping[str, str],
    runtime: Software | None, machine: Hardware | None = None, async_commit: bool = False,
) -> LogicalOpNode:
    dependencies = list(node.data_deps)
    if missing := [r for r, _ in selected if r not in events]:
        raise ModelingError("recover_ssm_commit_requires_acceptance_event:" + ",".join(sorted(missing)))
    dependencies.extend(str(events[r]) for r, _ in selected)
    if (binding := bindings.get(owner)) is not None:
        dependencies.append(str(binding))
    prep = _prepare_commit_group_logical(intent, selected, active=active, runtime=runtime, machine=machine, async_commit=async_commit, family_kind=intent.family)
    v_w, v_t, h_grp, active_cnt, record, read, write, vector = _compute_single_layer_commit_work(
        intent, ord_sel=_sel_pairs(prep.ord_sel), bnd_sel=_sel_pairs(prep.bnd_sel), arch_family=prep.arch_family,
        align_mode=prep.align_mode, boundary_ops=prep.bnd_ops, boundary_write=prep.bnd_write,
    )
    pub = _state_port_versions_logical(node, owner, version, tuple((r, c if r in prep.valid_ids else 0) for r, c in selected), active)
    dependencies.extend(p.producer.value.value for p in pub.state_inputs if p.producer.present)
    k_binding = recurrent._commit_kernel_binding(family_kind=intent.family, runtime=runtime, arch_family=prep.arch_family, grouped_heads=h_grp < intent.heads)
    sched = recurrent._commit_owner_schedule(
        active_cnt, intent.heads, intent.dk, intent.dv, sum(c for _, c in selected if c > 0), read, write, vector,
        intent.state_dtype, v_tiles=v_t, head_groups=h_grp, available_aivs=prep.available_aivs, total_aivs=prep.phys_aivs,
    )
    return _bind_commit_native_call_logical(
        replace(node, data_deps=_ordered_unique(dependencies), stream=ASYNC_COMMIT_STREAM if async_commit else node.stream, source_boundary="kernel"),
        binding=k_binding, plan_kernel="" if intent.family == "gdn" else KDA_COMMIT_PLAN_KERNEL_NAME,
        intent=intent, publication=pub, mode="commit", layers=1, active_count=active_cnt, record_bytes=record,
        v_tile_width=v_w, align_mode=prep.align_mode, async_commit=async_commit, active_aivs=sched.active_owners,
        launched_blocks=sched.launched_owners, state_write_bytes=write, boundary_ops=prep.bnd_ops,
    )


def bind_recover_ssm_commits_logical(
    nodes: Sequence[LogicalOpNode], *, views: Sequence[RequestView], acceptance_events: Mapping[str, str] | None,
    state_bindings: Mapping[str, str] | None, runtime: Software | None, machine: Hardware | None = None,
    shared_kda_launch: bool | None = None, layer_plans: Sequence[LayerPlan] = (),
) -> tuple[LogicalOpNode, ...]:
    """Materialize acceptance-bound RecoverSSM commits purely on SSA ``LogicalOpNode``s."""
    active = tuple(v for v in views if is_recover_ssm_verify_view(v))
    if not active:
        return tuple(nodes)
    use_async = bool(_async_recover_ssm_commit(runtime) and _has_following_speculative_draft_logical(nodes, active, runtime))
    events, bindings = dict(acceptance_events or {}), dict(state_bindings or {})
    committed_by_req = {str(v.request_id): commit_tokens_for_view(v) for v in active}
    active_by_id, plans = {str(v.request_id): v for v in active}, {p.index: p for p in layer_plans}
    emitted: set[tuple[str, str, int, str]] = set()
    prepared: list[tuple[int, LogicalOpNode, _CommitIntent | None, str, str, list[tuple[str, int]]]] = []
    kda_groups: dict[_CommitGroupKey, list[int]] = {}
    for idx, node in enumerate(nodes):
        if not _is_pending_commit_logical(node):
            prepared.append((idx, node, None, "", "", []))
            continue
        intent, owner = _commit_intent_logical(node, plans.get(node.layer_idx)), _recover_state_owner_logical(node)
        selected = [(r, committed_by_req[r]) for r in tuple(str(x) for x in node.requests) if r in committed_by_req]
        if not selected:
            prepared.append((idx, node, None, "", "", []))
            continue
        version = next((str(p.data_version.value) for p in node.ports.tensor_inputs if p.port.value == "state" and p.data_version.present), "")
        if not version:
            versions = tuple((req, active_by_id[req].state_version) for req, _ in selected)
            base_v = max((num for _, num in versions), default=0)
            version = f"{owner}:per_request[" + ",".join(f"{r}:v{n}" for r, n in versions) + "]" if any(n != base_v for _, n in versions) else f"{owner}:v{base_v}"
        if (key := (owner, intent.scope, node.layer_idx, version)) in emitted:
            raise ModelingError(f"recover_ssm_duplicate_commit:{owner}:{version}")
        emitted.add(key)
        prepared.append((idx, node, intent, owner, version, selected))
        if intent.family in {"kda", "gdn"}:
            kda_groups.setdefault((
                node.stage, intent.scope, intent.family, intent.heads, intent.dk, intent.dv, intent.state_dtype,
                intent.gate_dtype, intent.conv_history, intent.conv_dim, intent.align_mode, intent.mamba_block_size, tuple(selected),
            ), []).append(idx)

    stage_group_counts: Counter[tuple[int, str]] = Counter((gk[0], gk[1]) for gk in kda_groups)
    shared_indices = {i: gk for gk, idxs in kda_groups.items() if gk[2] == "gdn" or shared_kda_launch is True or (shared_kda_launch is not False and len(idxs) > 1) for i in idxs}
    result, emitted_groups, stage_ord = list[LogicalOpNode](), set[_CommitGroupKey](), dict[tuple[int, str], int]()
    for idx, node, pending, owner, version, selected in prepared:
        if pending is None:
            result.append(node)
        elif idx in shared_indices:
            gk = shared_indices[idx]
            if gk in emitted_groups:
                continue
            emitted_groups.add(gk)
            ss_key = (gk[0], gk[1])
            ord_idx = fr.lookup_or(stage_ord, ss_key, 0)
            stage_ord[ss_key] = ord_idx + 1
            suffix = f".g{ord_idx}" if fr.lookup_or(stage_group_counts, ss_key, 1) > 1 else ""
            entries: list[_CommitMemberLogical] = []
            for i in kda_groups[gk]:
                _, member, decl, state_owner, input_version, committed = prepared[i]
                if decl is None:
                    raise ModelingError(f"recover_ssm_missing_group_intent:{member.op_id}")
                entries.append((member, decl, state_owner, input_version, committed))
            fn = _materialize_shared_gdn_group_logical if gk[2] == "gdn" else _materialize_shared_kda_group_logical
            result.extend(fn(
                entries, active=active, events=events, bindings=bindings,
                runtime=runtime, machine=machine, group_suffix=suffix, async_commit=use_async,
            ))
        else:
            result.append(_materialize_commit_node_logical(
                node, intent=pending, owner=owner, version=version, selected=selected,
                active=active, events=events, bindings=bindings,
                runtime=runtime, machine=machine, async_commit=use_async,
            ))
    return tuple(result)


# ---------------------------------------------------------------------------
# Frontend Iteration Mixin (Pure SSA Core)
# ---------------------------------------------------------------------------

if TYPE_CHECKING:
    class _FeatureFactory(Protocol):
        def __call__(self, runtime: Software, model: ModelSpec, /, *, machine: Hardware | None) -> _feat.FeatureConfig: ...

    class _ResolveImplementations(Protocol):
        def __call__(
            self, runtime: Software, views: _Views, /, *, padded_tokens: int,
            replay_scope: str, global_views: _Views | None,
        ) -> tuple[Software, _Selections]: ...


class _FrontendIteration(_body._FrontendBody):
    if TYPE_CHECKING:
        features: _feat.FeatureConfig | None
        resource_fusion: bool
        graph: GraphPolicy

        def lower_homogeneous_logical(
            self, *, entry_node: LogicalOpNode, pre_nodes: tuple[LogicalOpNode, ...], body_ready: str,
            plan: IterationPlan, model: ModelSpec, runtime: Software, views: _Views, local_views: _Views,
            valid: int, padded: int, local_tokens: int, scope: str, mode: str, requests: tuple[str, ...],
            selections: _Selections = ..., resource_fusion: bool = ..., assembly: str = ...,
            replica: int = ..., features: _feat.FeatureConfig | None = ...,
            body_global_tokens: int | None = ..., source_rows_by_replica: Sequence[int] | None = ...,
            routing_global_tokens: int | None = ..., routing_views: _Views = ...,
            physical_rank: int | None = ..., query_position: int | None = ...,
            before: Sequence[_LogicalLoweringRegion] = ...,
            has_after_draft: bool = ..., pcp_prefill: bool = ...,
            dispatch_fast_step: bool = ..., machine: Hardware | None = ...,
        ) -> tuple[LogicalOpNode, ...] | None: ...

    _prev_call_env: tuple[ModelSpec, Software, Hardware | None, int, _feat.FeatureConfig | None, ModelSpec, int | None, _feat.FeatureConfig] | None
    _prev_work_nodes: tuple[LogicalOpNode, ...] | None = None
    _active_draft_target_model: ModelSpec | None = None

    def body_logical(
        self, model: ModelSpec, runtime: Software, views: Sequence[RequestView], *,
        prefix: str = "", ready: str = "", tokens: int | None = None, mode: str = "prefill",
        global_tokens: int | None = None, stages: Sequence[int] | None = None, replica: int = 0,
        features: _feat.FeatureConfig | None = None, source_rows_by_replica: Sequence[int] | None = None,
        routing_global_tokens: int | None = None, routing_views: Sequence[RequestView] | None = None,
        cohort_views_by_replica: _CohortViews | None = None, physical_rank: int | None = None,
        explicit_physical_rank: bool = False, query_position: int | None = None,
        include_recover_commits: bool = False, machine: Hardware | None = None,
        layer_limit: int | None = None, topk_scope: dict[int, str] | None = None,
        reuse_index_selection: bool = False, rank_ledger: RankLedger | None = None,
        hc_collapse_before_sp_gather: bool = False, draft_attention_indices: str = "",
    ) -> tuple[tuple[LogicalOpNode, ...], str]:
        """Lower the layer body plus draft MLA prolog or DSpark aux taps in pure SSA."""
        eff_rt = _draft_gqa.strip_gqa_draft_sequence_parallel(model, runtime, mode)
        nodes, body_ready = super().body_logical(
            model, eff_rt, views, prefix=prefix, ready=ready, tokens=tokens, mode=mode, global_tokens=global_tokens,
            stages=stages, replica=replica, features=features, source_rows_by_replica=source_rows_by_replica,
            routing_global_tokens=routing_global_tokens, routing_views=routing_views,
            cohort_views_by_replica=cohort_views_by_replica, physical_rank=physical_rank,
            explicit_physical_rank=explicit_physical_rank, query_position=query_position,
            include_recover_commits=include_recover_commits, machine=machine, layer_limit=layer_limit,
            topk_scope=topk_scope, reuse_index_selection=reuse_index_selection, rank_ledger=rank_ledger,
            hc_collapse_before_sp_gather=hc_collapse_before_sp_gather,
            draft_attention_indices=draft_attention_indices,
        )
        if mode in {"draft", "draft_prefill"}:
            nodes = _draft_b.rewrite_mla_draft_body_prolog_logical(nodes, model=model, runtime=eff_rt, mode=mode, machine=machine, target_model=self._active_draft_target_model)
        else:
            nodes = _draft_gqa.emit_dspark_aux_attnres_taps_logical(nodes, model=model, runtime=eff_rt, mode=mode)
        return nodes, body_ready

    @staticmethod
    def partition_views(
        views: _Views, runtime: Software, padded: int, *, model: ModelSpec | None = None, lane: int | None = None,
    ) -> tuple[_Views, int, bool]:
        degree = runtime.parallel.pcp
        if degree == 1 or not any(v.phase == "prefill" for v in views):
            return views, padded, False
        attn_plans = [lp for lp in (model.layer_plans if model is not None else ()) if lp.attention in {"gqa", "mla"} and lp.cache_kind != "recurrent_unmodeled"]
        costs = [0.0] * degree
        for view in views:
            if view.phase != "prefill":
                continue
            for win in ((int(lp.window) if int(lp.window) > 0 and not lp.compress_ratio and not lp.index_topk else 0 for lp in attn_plans) if attn_plans else (0,)):
                costs = [old + cur for old, cur in zip(costs, split_pcp_pairs(view.q_len, view.context, degree, window=win).per_rank, strict=True)]
        rank = max(range(degree), key=costs.__getitem__) if lane is None else lane
        ranges = [pcp_rank_chunk_ranges(v.q_len, degree, rank) for v in views]
        local = tuple(replace(v, q_len=sum(e - s for s, e in p), global_q_len=v.q_len, query_ranges=p) if v.phase == "prefill" else v for v, p in zip(views, ranges, strict=True))
        padding = sum(hi - lo for lo, hi in pcp_rank_chunk_ranges(max(0, padded - sum(v.q_len for v in views)), degree, rank))
        return local, sum(v.q_len for v in local) + padding, True

    @staticmethod
    def pcp_cohort_tokens(
        views: Sequence[RequestView], local_views: Sequence[RequestView], local_tokens: int,
        runtime: Software, global_tokens: int | None = None, global_views: Sequence[RequestView] | None = None,
    ) -> int | None:
        p = runtime.parallel
        if global_tokens is None and not p.ep_spans_pcp:
            return None
        pcp_in_ep = min(p.pcp, max(1, p.ep // p.tp)) if p.ep_spans_pcp else 1
        gviews = global_views if global_views is not None else views
        expand = global_views is not None and (global_tokens is None or sum(v.q_len for v in gviews) < global_tokens)
        def q_of(v: RequestView) -> int:
            return v.q_len + (v.draft_proposal_tokens if expand else 0)
        dec_g, pf_views = sum(q_of(v) for v in gviews if v.phase != "prefill"), tuple(v for v in gviews if v.phase == "prefill")
        rank_totals = [sum(sum(e - s for s, e in pcp_rank_chunk_ranges(q_of(v), p.pcp, r)) for v in pf_views) for r in range(p.pcp)]
        pf_local = max((sum(rank_totals[g:g + pcp_in_ep]) for g in range(0, p.pcp, pcp_in_ep)), default=0)
        pad_extra = max(0, (global_tokens - dec_g - sum(q_of(v) for v in pf_views)) if global_tokens is not None else 0)
        return max(local_tokens, dec_g + pf_local + (pad_extra * pcp_in_ep + p.pcp - 1) // p.pcp)

    def _resolve_call_environment(
        self, model: ModelSpec, runtime: Software, machine: Hardware | None, replica: int, physical_rank: int | None,
    ) -> tuple[ModelSpec, int | None, _feat.FeatureConfig]:
        s_env = self._prev_call_env
        if (s_env is not None and s_env[_feat._ENV_MODEL] is model
                and (s_env[_feat._ENV_RUNTIME] is runtime or s_env[_feat._ENV_RUNTIME] == runtime)
                and s_env[_feat._ENV_MACHINE] is machine and s_env[_feat._ENV_REPLICA] == replica
                and s_env[_feat._ENV_FEATURES] is self.features):
            _, _, _, _, _, model, auto_rank, features = s_env
            return model, (auto_rank if physical_rank is None else physical_rank), features
        raw_model, model, auto_rank = model, normalize_model(model), None
        if machine is not None and runtime.parallel is not None and machine.dies:
            from mindie_agent.sim.prediction.topology import Topology
            if ranks := (Topology(machine, runtime.parallel).ranks(replica, 0) if 0 <= int(replica) < int(runtime.parallel.dp) else ()):
                auto_rank = ranks[0]
        from_rt: _FeatureFactory = _feat.FeatureConfig.from_runtime
        features = self.features if self.features is not None else from_rt(runtime, model, machine=machine)
        self._prev_call_env = (raw_model, runtime, machine, replica, self.features, model, auto_rank, features)
        return model, (auto_rank if physical_rank is None else physical_rank), features

    def _lower_iteration_inputs_logical(
        self, plan: IterationPlan, model: ModelSpec, runtime: Software, declared_runtime: Software,
        machine: Hardware | None, views: _Views, *, global_views: _Views | None, replica: int,
        requested_rank: int | None, mode: str, scope: str, valid: int, padded: int,
        requests: tuple[str, ...],
    ) -> _LogicalIterationInputs:
        del plan, declared_runtime, global_views
        entry = _barrier_node_logical(op_id="iteration_input", deps=(), stage=0, layer=-1, requests=requests, phase=mode, shape=(valid, model.hidden_size))
        nodes, previous, before = list[LogicalOpNode](), entry.op_id, list[_LogicalLoweringRegion]()
        for pub in _ordered_unique(str(v.previous_state_publication or "") for v in views if not v.padding and str(v.previous_state_publication or "")):
            pub_reqs = tuple(str(v.request_id) for v in views if not v.padding and str(v.previous_state_publication or "") == pub)
            nodes.append(_barrier_node_logical(op_id=state_input_node_id(pub).value, deps=(entry.op_id,), stage=0, layer=-1, requests=pub_reqs, phase=mode, shape=(len(pub_reqs),)))
        media_outputs = list[str]()
        for index, view in enumerate(views):
            if not view.media_encoded and view.phase == "prefill" and (m_tokens := runtime.media_engram.tokens_for(view.request_id)) > 0:
                m_nodes, m_last = _lower_media_nodes_logical(
                    index=index, entry_id=entry.op_id, model=model, runtime=runtime,
                    mode=mode, view=view, media_tokens=m_tokens,
                )
                if m_nodes:
                    nodes.extend(m_nodes)
                    media_outputs.append(m_last)
        from mindie_agent.sim.prediction.execution.rank_ledger import selected_lane
        select_lane: Callable[[ParallelSpec, Hardware | None, int, int | None], int | None] = selected_lane
        local_views, local_tokens, pcp_prefill = self.partition_views(views, runtime, padded, model=model, lane=select_lane(runtime.parallel, machine, replica, requested_rank))
        emb_plan = resolve_vocab_parallel_plan(
            runtime, scope="embedding", module_prefix="model.embed_tokens",
            model=model, machine=machine,
        )
        emb_group, tp = emb_plan.fg_factor, emb_plan.tp_width
        if valid or (local_tokens > 0 and (scope == "full" or emb_group > 1)):
            deps = tuple(media_outputs) or (previous,)
            if emb_plan.mode == "fine_grained":
                capacity = int(runtime.max_num_batched_tokens or 0)
                if capacity > 0 and local_tokens > capacity:
                    raise ModelingError(f"vocab_embedding_tokens_exceed_capacity:{local_tokens}>{capacity}")
                padded_rows = max(local_tokens, capacity) if capacity > 0 else max(1, local_tokens)
                nodes.extend(_coll.vocab_embedding_logical(
                    deps=deps, requests=requests, phase=mode, dtype=model.activation_dtype,
                    ranks=emb_group, rows=local_tokens, padded_rows=padded_rows,
                    hidden=model.hidden_size, stride=tp, vocab_size=model.vocab_size,
                ))
            else:
                nodes.extend(_coll.standard_vocab_embedding_logical(
                    deps=deps, requests=requests, phase=mode, dtype=model.activation_dtype,
                    tp=tp, rows=local_tokens, hidden=model.hidden_size, vocab_size=model.vocab_size,
                ))
            previous = nodes[-1].op_id
        if local_tokens > 0 and nodes and nodes[-1].op_id == previous and any(lp.residual_block_size and lp.attention == "kda" for lp in model.layer_plans):
            source, ready, live = nodes[-1], previous, min(local_tokens, sum(v.q_len for v in local_views if not v.padding))
            for label, rows, value in (("live", live, 0), ("pad", local_tokens - live, 1)):
                if rows > 0:
                    mask = _vec_node_logical(
                        op_id=f"runner_padding_mask.{label}", port_name="rows", shape=(rows,), dtype=DTypeCode.BOOL,
                        deps=(ready,), control_deps=(ready,), stage=0, layer=-1, requests=requests, phase=mode, family="fill",
                        ports=oc.OpPortContract(control_edges=Slot.of((oc.ControlEdgeRecord(NodeId(ready)),))),
                        execution=oec.OpExecutionContract(lowering=oec.OpLoweringContract(semantic_family=Slot.of(OpFamilyId("fill"))), matrix=Slot.of(oxc.MatrixExecutionDeclaration(group_list_values=Slot.of((value,))))),
                    )
                    nodes.append(mask)
                    ready = mask.op_id
            (rv,) = _coll.vocab_local_rows_logical(source, op_id="runner_model_input", rows=local_tokens, width=model.hidden_size)
            nodes.append(replace(rv, data_deps=(previous, ready), control_deps=(ready,), ports=replace(rv.ports, control_edges=Slot.of((oc.ControlEdgeRecord(NodeId(ready)),)))))
            previous = rv.op_id
        return entry, before, [_ports._tag_parameter_node_logical(n) for n in nodes], previous, local_views, local_tokens, pcp_prefill

    def _lower_draft_regions_logical(
        self, model: ModelSpec, runtime: Software, views: Sequence[RequestView],
        ready: str | Sequence[str], **options: Unpack[_DraftOptions],
    ) -> _LogicalDraftRegions:
        raise NotImplementedError

    def _lower_iteration_outputs_logical(
        self, nodes: list[LogicalOpNode], previous: str, *, entry: LogicalOpNode, plan: IterationPlan,
        views: _Views, model: ModelSpec, runtime: Software, declared_runtime: Software,
        machine: Hardware | None, before: Sequence[_LogicalLoweringRegion], assembly: str, replica: int,
        requested_rank: int | None, scope: str, mode: str, valid: int, padded: int, bucket: int | None,
        local_tokens: int, requests: tuple[str, ...], pcp_prefill: bool, deferred_commits: bool,
        has_prefill_draft: bool, has_decode_draft: bool, decode_proposal_views: _Views,
        global_decode_proposals: _Views, preparation_views: _Views, global_views: _Views | None,
        global_preparation: _Views, selections: _Selections, resource_fusion: bool,
        next_proposal_widths: Mapping[str, int], ngram_propose_views: _Views, vocab_head_rows: int = 0,
    ) -> LogicalIterationWork:
        """[Cohesive-Pipeline] Lower target logits, service tail, RecoverSSM commits, and draft steps in pure SSA."""
        restored_rows = padded
        if pcp_prefill:
            previous, restored_rows = _restore_target_pcp_hidden_logical(
                self, nodes, previous, views=views, model=model, runtime=runtime,
                mode=mode, local_tokens=local_tokens, padded=padded, requests=requests,
            )
        verify = any(v.draft_proposal_tokens and not v.padding for v in views)
        selected_rows = sum(v.q_len if v.phase == "decode" else 1 for v in views if v.samples and not v.padding) if verify else None
        heads, previous = self.logits_logical(
            model, runtime, views, previous, mode=mode, sample=not verify, selected_logit_rows=selected_rows,
            input_tokens=restored_rows, lmhead_pad_rows=vocab_head_rows,
            normalized=pcp_prefill and runtime.final_norm_scope == "all", machine=machine,
        )
        nodes.extend(heads)
        output_stage = runtime.parallel.pp - 1
        if verify and selected_rows:
            rejection = _lower_rejection_logical(views, model, previous, stage=output_stage, mode=mode, requests=requests)
            nodes.append(rejection)
            previous = rejection.op_id
        proposal_count, committed = _append_service_tail_logical(nodes, plan, views, previous, stage=output_stage, mode=mode, requests=requests)
        commit_ids: tuple[str, ...] = ()
        if deferred_commits:
            intents = tuple(n for n in nodes if _is_pending_commit_logical(n))
            unresolved = any(v.draft_proposal_tokens and not v.draft_advanced_tokens for v in views if v.phase == "decode" and not v.padding)
            if intents and assembly == "model" and (not proposal_count or unresolved):
                nodes = list(_body._strip_recover_intents_logical(nodes))
            elif intents:
                if unresolved:
                    raise ModelingError("speculative_acceptance_length_required:recover_ssm_commit")
                spec_views = tuple(v for v in views if is_recover_ssm_verify_view(v))
                anchor = next((n for n in reversed(nodes) if n.speculative_role.value_or("none") == "rejection_sample" or n.semantic_kind == "sampling"), None)
                if anchor is None:
                    raise ModelingError("recover_ssm_commit_requires_acceptance_boundary")
                kept = [n for n in nodes if not _is_pending_commit_logical(n)]
                bound = bind_recover_ssm_commits_logical(
                    intents, views=spec_views, acceptance_events={v.request_id: anchor.op_id for v in spec_views},
                    state_bindings={}, runtime=runtime, machine=machine, shared_kda_launch=True, layer_plans=model.layer_plans,
                )
                pos, consumed = next(i for i, n in enumerate(kept) if n.op_id == anchor.op_id) + 1, {d for n in bound for d in n.data_deps}
                commit_ids = tuple(n.op_id for n in bound if n.op_id not in consumed and n.execution.recurrent.state_contract.text_or("") in {"commit", "commit_boundary", "state_publish"})
                if assembly == "model":
                    bound = tuple(replace(n, is_component_exit=True, ports=replace(n.ports, component_exit=Slot.of(True))) if n.op_id in commit_ids else n for n in bound)
                kept[pos:pos] = bound
                async_commit = bool(has_decode_draft and not has_prefill_draft and _async_recover_ssm_commit(runtime))
                nodes = [replace(n, data_deps=_ordered_unique((*n.data_deps, *commit_ids)), stream=ASYNC_COMMIT_STREAM if async_commit else n.stream) if n.semantic_kind == "token_commit" else n for n in kept]
        after, transfer_producers = list[_LogicalLoweringRegion](), list[_DraftProducer]()
        if has_decode_draft or has_prefill_draft:
            prev_target, self._active_draft_target_model = self._active_draft_target_model, model
            try:
                draft_calls: list[tuple[_Views, _Views, str | tuple[str, ...], bool, str]] = []
                if has_decode_draft:
                    dec_ready: str | tuple[str, ...] = _ordered_unique((previous, *commit_ids)) if (commit_ids and not _async_recover_ssm_commit(runtime)) else previous
                    draft_calls.append((decode_proposal_views, global_decode_proposals, dec_ready, False, "proposals"))
                if has_prefill_draft:
                    draft_calls.append((preparation_views, global_preparation, committed.op_id, True, "draft_ready"))
                for d_views, d_glob, d_ready, is_pre, out_port in draft_calls:
                    d_regs_raw, d_prev, d_last = self._lower_draft_regions_logical(
                        model, declared_runtime, d_views, d_ready, global_views=d_glob if global_views else None,
                        prefill=is_pre, replica=replica, replay_scope=scope, machine=machine, assembly=assembly,
                        next_proposal_widths=next_proposal_widths, physical_rank=requested_rank,
                    )
                    d_regs = [
                        r if isinstance(r, impl_sel.LogicalLoweringRegion)
                        else impl_sel.LogicalLoweringRegion(
                            r.nodes, r.runtime, r.source_dtype, r.local_tokens, r.selection_fields, r.replay_scope,
                        )
                        for r in d_regs_raw
                    ]
                    _publish_draft_result_logical(d_regs, d_prev, out_port)
                    base_idx = len(after)
                    after.extend(d_regs)
                    if d_last is not None:
                        transfer_producers.append((d_views, is_pre, (base_idx + d_last[0], d_last[1])))
            finally:
                self._active_draft_target_model = prev_target
            if after and transfer_producers:
                _append_draft_proposal_transfer_logical(after, producers=transfer_producers, runtime=declared_runtime, previous=previous, widths=next_proposal_widths)
        spec_m = _spec_method(declared_runtime)
        if spec_m in _NGRAM_SPEC_METHODS and ngram_propose_views and assembly == "service":
            nodes = list(_append_non_neural_ngram_propose_logical(
                nodes, spec_method=spec_m, declared_runtime=declared_runtime, runtime=runtime,
                committed=committed, ngram_propose_views=ngram_propose_views, next_proposal_widths=next_proposal_widths, mode=mode,
            ))
        target_region = _LogicalLoweringRegion.create(
            _annotate_geometry_logical(nodes, active_rows=valid, physical_rows=padded),
            runtime, model.activation_dtype, local_tokens, selections,
        )
        regions: tuple[_LogicalLoweringRegion, ...] = (*before, target_region, *after)
        expanded = _dspark.expand_markov_sampling_op_groups_logical(tuple(r.nodes for r in regions), machine=machine, runtime=runtime)
        regions = tuple(replace(r, nodes=grp) for r, grp in zip(regions, expanded, strict=True))
        if assembly == "model":
            regions = _without_service_fragments_logical(regions)
        final_nodes, final_sels = impl_sel.lower_regions_logical(
            regions,
            replay_scope=scope,
            runtime=runtime,
            prefix=(entry,),
            resource_fusion=resource_fusion,
            graph=self.graph,
        )
        self._prev_work_nodes = final_nodes
        return LogicalIterationWork(
            nodes=final_nodes, plan=plan, stage_count=runtime.parallel.pp, valid_tokens=valid, padded_tokens=padded,
            graph_bucket=Slot.of(bucket) if bucket is not None else EMPTY_SLOT,
            mode=mode, replay_scope=scope, selections=_native_selections(final_sels),
        )

    def _resolve_speculative_draft_plan(
        self, plan: IterationPlan, runtime: Software, declared_runtime: Software, global_views: _Views | None, assembly: str,
    ) -> tuple[dict[str, int], _Views, _Views, bool, _Views, _Views, bool, _Views, bool]:
        out_by_req = {str(k): int(v) for k, v in (plan.output_tokens or ())}
        spec_off, non_neural = _spec_method(declared_runtime) == "none", _is_non_neural_spec(declared_runtime)
        all_views = tuple(plan.requests) + tuple(global_views or ())
        if not spec_off:
            from mindie_agent.sim.catalog.draft_spec import validate_fia_speculative_tokens
            for v in all_views:
                if not v.padding and int(v.draft_proposal_tokens or 0) != 0:
                    validate_fia_speculative_tokens(int(v.draft_proposal_tokens or 0))
        next_w = {str(v.request_id): (0 if spec_off else _next_proposal_width_for_view(v, runtime=declared_runtime, output_tokens_by_req=out_by_req)) for v in all_views if not v.padding}
        dec_p = () if spec_off else tuple(v for v in plan.requests if v.phase == "decode" and fr.lookup_or(next_w, str(v.request_id), 0) > 0)
        g_dec = () if spec_off else tuple(v for v in (global_views or plan.requests) if v.phase == "decode" and fr.lookup_or(next_w, str(v.request_id), 0) > 0)
        prep_v = () if spec_off else tuple(v for v in plan.requests if v.phase == "prefill" and v.draft_prepare)
        g_prep = () if spec_off else tuple(v for v in (global_views or plan.requests) if v.phase == "prefill" and v.draft_prepare)
        cfg_k = 0 if spec_off else _configured_spec_k(declared_runtime)
        ngram_v = () if spec_off else tuple(v for v in plan.requests if not v.padding and bool(v.samples) and not _is_view_eos(v, out_by_req) and (cfg_k > 0 or fr.lookup_or(next_w, str(v.request_id), 0) > 0))
        has_dec = (not spec_off) and (not non_neural) and bool(dec_p or (global_views and g_dec))
        has_pre = (not spec_off) and (not non_neural) and bool((_spec_method(runtime) or _spec_method(declared_runtime)) and (prep_v or (global_views and g_prep)))
        return next_w, dec_p, g_dec, has_dec, prep_v, g_prep, has_pre, ngram_v, bool(non_neural and not spec_off and assembly == "service" and ngram_v)

    def lower_iteration_logical(
        self, plan: IterationPlan, model: ModelSpec, runtime: Software, machine: Hardware | None, *,
        global_tokens: int | None = None, global_views: _Views | None = None, resource_fusion: bool | None = None,
        replica: int = 0, source_rows_by_replica: Sequence[int] | None = None,
        routing_global_tokens: int | None = None, routing_views: _Views | None = None,
        cohort_views_by_replica: _CohortViews | None = None, physical_rank: int | None = None,
        explicit_physical_rank: bool | None = None, query_position: int | None = None,
        assembly: str = "service", dispatch_binding: _DispatchBinding | None = None,
        dispatch_fast_step: bool = False,
    ) -> LogicalIterationWork:
        """[Cohesive-Pipeline] Native Stage-2 SSA lowering from admission through delivery."""
        del dispatch_binding
        requested_rank = physical_rank
        resolved_explicit_rank = requested_rank is not None if explicit_physical_rank is None else bool(explicit_physical_rank)
        if assembly not in {"model", "service"}:
            raise ModelingError(f"assembly_scope_unknown:{assembly}")
        resource_fusion = self.resource_fusion if resource_fusion is None else resource_fusion
        model, physical_rank, features = self._resolve_call_environment(model, runtime, machine, replica, physical_rank)
        if (runtime.parallel.tp > 1 and runtime.parallel.ep > 1
                and any(lp.residual_block_size and lp.attention == "kda" for lp in model.layer_plans)
                and "sequence_parallel" not in runtime.kernels
                and runtime.sharding_overrides.sp_enabled != Slot.of(False)):
            runtime = replace(runtime, kernels={**runtime.kernels, "sequence_parallel": project_json(right_padded_sequence_parallel())})
        mode = selected_mode(plan if plan.requests else replace(plan, requests=tuple(global_views or ())))
        if assembly == "model" and runtime.mtp_acceptance_length.present:
            mean = float(runtime.mtp_acceptance_length.value)
            plan = replace(plan, requests=tuple(
                replace(v, draft_advanced_tokens=min(_body._verify_query_len(v), max(1, math.floor((i + 1) * mean) - math.floor(i * mean))))
                if v.draft_proposal_tokens and not v.draft_advanced_tokens else v for i, v in enumerate(plan.requests)
            ))
        views = tuple(v if (qlen := _body._verify_query_len(v)) == v.q_len else replace(v, q_len=qlen) for v in plan.requests)
        cohort_target_views: _CohortViews | None = _body._expand_target_cohort_views(cohort_views_by_replica)
        valid, physical = sum(v.logical_q_len for v in views), sum(v.q_len for v in views)
        bucket, scope = self.graph.select(views, runtime) if views else (None, "none")
        verify = any(v.draft_proposal_tokens and not v.padding for v in views)
        if verify and mode == "decode":
            full_slots = runtime.graph_capture_keys if runtime.graph_capture_keys != runtime.decode_cudagraph_capture_request_sizes else ()
            slot_sizes = (*full_slots, *runtime.piecewise_capture_keys)
            if slot_sizes and len(views) * max(1 + _configured_spec_k(runtime), max(v.q_len for v in views)) > max(slot_sizes):
                bucket, scope = None, "none"
        padded, declared_runtime = max(physical, bucket or 0), runtime
        resolve: _ResolveImplementations = impl_sel.resolve
        runtime, selections = resolve(runtime, views, padded_tokens=padded, replay_scope=scope, global_views=global_views)
        runtime = _feat.mark_analytical_runtime(runtime, _selection_json(selections))
        deferred_commits = _recover_ssm_active(runtime) and any(is_recover_ssm_verify_view(v) for v in views)
        requests = tuple(v.request_id for v in views)
        entry, before, nodes, previous, local_views, local_tokens, pcp_prefill = self._lower_iteration_inputs_logical(
            plan, model, runtime, declared_runtime, machine, views, global_views=global_views, replica=replica,
            requested_rank=requested_rank, mode=mode, scope=scope, valid=valid, padded=padded, requests=requests,
        )
        pcp_cohort = runtime.parallel.pcp > 1 and any(v.phase == "prefill" for v in (global_views or views))
        body_global_tokens = self.pcp_cohort_tokens(views, local_views, local_tokens, runtime, global_tokens=global_tokens, global_views=global_views) if pcp_cohort else global_tokens
        eff_routing_views = routing_views if routing_views is not None else views
        first_query = next((v for v in (routing_views or views) if not v.padding), None)
        eff_query_pos = query_position if query_position is not None else (first_query.context if first_query is not None else None)
        next_w, dec_p, g_dec, has_dec, prep_v, g_prep, has_pre, ngram_v, has_ngram = self._resolve_speculative_draft_plan(plan, runtime, declared_runtime, global_views, assembly)
        lm_plan = resolve_vocab_parallel_plan(
            runtime, scope="lmhead", module_prefix="lm_head", model=model, machine=machine,
        )
        vocab_w, vocab_head_rows = lm_plan.fg_factor, 0
        if vocab_w > 1 and cohort_target_views is not None:
            first_rep = (replica // vocab_w) * vocab_w
            vocab_head_rows = max((sum(v.q_len if v.phase == "decode" else 1 for v in fr.lookup_or(cohort_target_views, peer, ()) if v.samples and not v.padding) for peer in range(first_rep, first_rep + vocab_w)), default=0)
        fast_nodes = None if (verify or deferred_commits or resolved_explicit_rank or vocab_head_rows or selections) else self.lower_homogeneous_logical(
            entry_node=entry, pre_nodes=tuple(nodes), body_ready=previous, plan=plan, model=model, runtime=runtime,
            views=views, local_views=local_views, valid=valid, padded=padded, local_tokens=local_tokens,
            scope=scope, mode=mode, requests=requests, selections=selections, resource_fusion=resource_fusion,
            assembly=assembly, replica=replica, features=features, body_global_tokens=body_global_tokens,
            source_rows_by_replica=source_rows_by_replica, routing_global_tokens=routing_global_tokens,
            routing_views=eff_routing_views, physical_rank=physical_rank, query_position=eff_query_pos,
            before=before, has_after_draft=has_pre or has_dec or has_ngram, pcp_prefill=pcp_prefill,
            dispatch_fast_step=dispatch_fast_step, machine=machine,
        )
        if fast_nodes is not None:
            self._prev_work_nodes = fast_nodes
            return LogicalIterationWork(
                nodes=fast_nodes, plan=plan, stage_count=runtime.parallel.pp, valid_tokens=valid, padded_tokens=padded,
                graph_bucket=Slot.of(bucket) if bucket is not None else EMPTY_SLOT,
                mode=mode, replay_scope=scope, selections=(),
            )
        body_nodes, previous = self.body_logical(
            model, runtime, local_views, ready=previous, tokens=local_tokens, mode=mode, global_tokens=body_global_tokens,
            replica=replica, features=features, source_rows_by_replica=source_rows_by_replica,
            routing_global_tokens=routing_global_tokens, routing_views=eff_routing_views,
            cohort_views_by_replica=cohort_target_views, physical_rank=physical_rank,
            explicit_physical_rank=resolved_explicit_rank, query_position=eff_query_pos,
            include_recover_commits=(assembly == "service" or any(v.draft_proposal_tokens for v in plan.requests)),
            machine=machine,
        )
        nodes.extend(body_nodes)
        return self._lower_iteration_outputs_logical(
            nodes, previous, entry=entry, plan=plan, views=views, model=model, runtime=runtime,
            declared_runtime=declared_runtime, machine=machine, before=before, assembly=assembly, replica=replica,
            requested_rank=requested_rank, scope=scope, mode=mode, valid=valid, padded=padded, bucket=bucket,
            local_tokens=local_tokens, requests=requests, pcp_prefill=pcp_prefill, deferred_commits=deferred_commits,
            has_prefill_draft=has_pre, has_decode_draft=has_dec, decode_proposal_views=dec_p,
            global_decode_proposals=g_dec, preparation_views=prep_v, global_views=global_views,
            global_preparation=g_prep, selections=selections, resource_fusion=resource_fusion,
            next_proposal_widths=next_w, ngram_propose_views=ngram_v, vocab_head_rows=vocab_head_rows,
        )

    def program_logical(
        self, plan: IterationPlan, model: ModelSpec, runtime: Software, machine: Hardware | None, *,
        assembly: str = "service", **options: Unpack[_ProgramOptions],
    ) -> LogicalModelProgram:
        """Native Stage-2 SSA model program with typed ports, triggers, and semantic regions."""
        quant_plan = options.pop("quant_plan", None)
        explicit_stack_id = str(options.pop("stack_id", "") or "").strip()
        call_options: _IterationOptions = options
        if quant_plan is not None:
            model = bind_gdn_projection_quant(model, quant_plan)
        work = self.lower_iteration_logical(plan, model, runtime, machine, assembly=assembly, **call_options)
        semantic_regions: tuple[SemanticRegion, ...] = ()
        if quant_plan is not None:
            eff_stack_id, eff_scope = _resolve_semantic_context(model, runtime, quant_plan=quant_plan, stack_id=explicit_stack_id)
            semantic_regions = _ports.build_semantic_regions_logical(work.nodes, parallel=runtime.parallel, quant_plan=quant_plan, stack_id=eff_stack_id, scope=eff_scope)
        return LogicalModelProgram(
            work=work, ports=_ports.ports_for_nodes_logical(work.nodes), triggers=_ports._program_triggers_logical(work.nodes),
            assembly=assembly, layer_scope="per_model_layer" if any(n.layer_idx >= 0 for n in work.nodes) else "none",
            semantic_regions=semantic_regions,
        )
