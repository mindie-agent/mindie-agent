# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Staged analytic GQA prefill on the common finite resource engine.

[Role] Lower causal prefill into owner-local query tiles and bounded KV streams.
[Invariants] A task retains its query tile and online max, sum and numerator.
  QK and PV price the actual KV rectangle through the causal diagonal.
  Logical pair counts remain a separate geometry ledger. Resident buffers
  use declared pools and each task writes its output once.
[Timeouts & Locks] Tasks use lazy owner strides and finite key-tile windows.
[Side-Effect Policy] Plans submit only to the caller's virtual engine.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from typing import Mapping

from mindie_agent.sim.prediction.mechanism import (
    Geometry, OperatorPlan, PlannedRecipe, Work,
)
from mindie_agent.sim.prediction.ownership import read_role
from .attention_kv_access import FixpipeHandoffPolicy, KVCacheAccess, gqa_fixpipe_policy, kv_access
# Stream-aware owner placement and SRAM allocation shared with staged decode;
# ``attention_prefill_issue`` and ``attention_prefill_nofd`` import them from here.
from .attention_pipeline import (
    _allocation, _allocations, _operand_role, _placement, _read_role, _write_role,
    append_gqa_handoff_stages,
)
from ..sharedkv.l0_sync import p02_load_setup_ms
from .attention_prefill_geometry import (
    IMPLEMENTATION, NATIVE_S2_PRELOAD, _DTYPE_ALIASES, _FP32_BYTES,
    _PREFILL_PHASES, _SOURCE_LARGE_HEAD_THRESHOLD, _SOURCE_QUERY_TILE_DEFAULT,
    _SOURCE_QUERY_TILE_LARGE_HEAD, _Spec, _Task, _ceil_div, _dtype,
    _explicit_reconstruct, _iter_tasks, _native_tasks, _nonnegative_int,
    _positive_int, _report, _task_at, _task_at_for, _task_pairs, _task_work,
    _time_major_tasks, _total_work, fd_split_partial_rows, logical_causal_pairs,
    prefill_handoff_workspace_bytes, source_query_tile,
)
from mindie_agent.sim.prediction.operators.attention.attention_prefill_issue import (
    c2_fixpipe_policy, source_c2_path, source_compatible_alternatives,
    source_issue_kind, source_issue_operand,
)
from mindie_agent.sim.prediction.operators.attention.attention_prefill_nofd import _PrefillProgram, owner_s2_plan
from mindie_agent.sim.prediction.program import KernelProgram, RecipeContext, Stage
from mindie_agent.sim.prediction.operators.matrix.refill_steady import PeriodicPipelineSpec, compact_periodic_pipeline
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec


DOUBLE_BUFFERED_L0A_KIB = 64
FIA_HOST_QUERY_TILE = 128
FIA_KEY_TILE = 128
FIA_WIDE_HEAD_THRESHOLD = 128
GENERIC_SOFTMAX_OUTER_ROWS = 8
ONLINE_UPDATE_OPS_PER_VALUE = 3
ONLINE_UPDATE_STATE_OPS = 9
OPERAND_MICROTILE_KIB = 32
PROBABILITY_SLOTS = 3
SOFTMAX_OPS_PER_SCORE = 7
STANDARD_FIA_QUERY_TILE = 64
WIDE_FIA_QUERY_TILE = 32

RECIPE_ID = IMPLEMENTATION

# Mechanism references pinned at ops-transformer HEAD.  They support the
# declared head-local policy; they are not evidence of a captured dispatch.
SOURCE_REFERENCES = (
    ("cann/ops-transformer", "a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
     "attention/prompt_flash_attention/op_host/prompt_flash_attention_tiling.cpp",
     "748-864,1095-1178",
     "Q heads and outer query blocks are independent tiling axes"),
    ("cann/ops-transformer", "a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
     "attention/fused_infer_attention_score/op_host/arch22/"
     "fused_infer_attention_score_tiling_v3.cpp", "1403-1408",
     "arch22 RouteToFia rejects TND without rope for headDim 256"),
    ("cann/ops-transformer", "a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
     "attention/fused_infer_attention_score/op_host/flash_attention_infer_tiling.h",
     "220-253,373-399",
     "FAInfer also uses one query head per task when query length exceeds 128"),
    ("cann/ops-transformer", "a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
     "attention/prompt_flash_attention/op_host/prompt_flash_attention_tiling.cpp",
     "6415-6443",
     "BF16 CVDiff starts Souter at 64 for aligned head size >=200 and at 128 "
     "for head size >=32; the query-tile panel is selected by head dimension"),
    ("cann/ops-transformer", "a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
     "attention/prompt_flash_attention/op_host/prompt_flash_attention_tiling.cpp",
     "161-167,2886-2894",
     "PP_BLOCK_BUFFER_SIZE=128*128 bounds the resident query/key panel; "
     "mUbd=floor(PP_BLOCK_BUFFER_SIZE/embeddingSizeAligned/128)*128"),
)


def source_softmax_outer(head_dim: int) -> int:
    """Arch35 ``softmaxSOuterFactor`` for the selected V4 FIA branch.

    ``FusedInferAttentionScoreTilingImpl::AdjustSinnerAndSouter`` starts at
    ``SOUTER_64`` and sets ``softmaxSOuterFactor=SOUTER_32`` only when
    ``vHeadDim > 128`` (and the prefill S1 is not 1).  This is the vector
    chunk, not the cube S1 basic block: ``sOuterSize = SOuterFactor*CV_RATIO``
    is 128 for the default V4 branch.
    """
    dim = _positive_int(head_dim, "head_dim")
    return WIDE_FIA_QUERY_TILE if dim > FIA_WIDE_HEAD_THRESHOLD else STANDARD_FIA_QUERY_TILE


def arch35_query_tile(head_dim: int) -> int:
    """Arch35 V4 cube S1 basic block (``SOuterFactor*CV_RATIO``).

    ``AdjustSinnerAndSouter`` defaults SOuter to 64; ``CV_RATIO`` is 2, so
    one cube task owns 128 query rows.  D256 non-quant GQA is excluded from
    the registered templates and uses this V4 branch; D128 uses the same
    128-row cube block in the fallback branch.
    """
    _positive_int(head_dim, "head_dim")
    return FIA_KEY_TILE


@dataclass(frozen=True)
class StagedGQAPrefill:
    """Explicit prefill tiling policy.

    ``query_tile`` bounds query rows per task; ``None`` selects the native
    CVDiff start from the declared head dimension.  ``key_tile`` bounds the
    actual K/V rows in one key-tile step.  ``slots`` is the finite K/V pipeline
    window.  Explicit integers remain available for counterfactual schedules.
    """

    query_tile: int | None = None
    key_tile: int = FIA_KEY_TILE
    # Generic K/V double buffer for non-native callers.  Native FIA with no
    # explicit reconstruct flag keeps preload 3.  That is not a template pick.
    slots: int = 2
    # SOFTMAX_BUFFER_NUM=3 is scratch capacity for softmax Exp/BMM2, not
    # concurrent tile depth.
    softmax_slots: int = PROBABILITY_SLOTS

    def __post_init__(self):
        if self.query_tile is not None:
            _positive_int(self.query_tile, "query_tile")
        _positive_int(self.key_tile, "key_tile")
        _positive_int(self.slots, "slots")
        _positive_int(self.softmax_slots, "softmax_slots")

    @classmethod
    def arch35_noquant_candidate(cls, **overrides):
        """Explicit counterfactual with the source S2 preload already used natively."""
        options = {"slots": PROBABILITY_SLOTS, "query_tile": FIA_HOST_QUERY_TILE, "key_tile": FIA_KEY_TILE}
        options.update(overrides)
        return cls(**options)

    def spec(self, op: OpSpec) -> "_Spec":
        return _spec(op, self)

    def work(self, op: OpSpec, *, include_mte1: bool = False,
             read: str = "mte2", vread: str | None = None,
             write: str | None = "mte3", operand: str | None = "mte1") -> Work:
        """Physical work, including the executed causal rectangle."""
        return _total_work(self.spec(op), include_mte1=include_mte1,
                           read=read, vread=vread, write=write, operand=operand)

    def report(self, op: OpSpec, *, resource_roles=None,
               cores: int) -> dict:
        """Geometry ledger separating logical pairs from executed rectangles.

        ``cores`` enables the source S2 ownership/FD ledger.  FD bytes are a
        workspace diagnostic until the split-range execution is bound; they
        are not silently added to the cyclic task work.
        """
        cores = _positive_int(cores, "cores")
        spec = self.spec(op)
        report = _report(spec)
        if spec.native_fia:
            gqa = dict(op.metadata).get("gqa_prefill")
            fields = gqa if isinstance(gqa, Mapping) else {}
            report["source_compatible"] = source_compatible_alternatives(
                spec.head_dim,
                tuple(query for query, _context in spec.requests),
                query_dtype=spec.query_dtype,
                kv_dtype=spec.kv_dtype,
                out_dtype=fields.get("out_dtype", spec.query_dtype),
                layout=fields.get("input_layout", "TND"),
                quant=fields.get("quant", "NoQuant"),
                mask=fields.get("mask", True),
                rope=fields.get("rope", False),
                kv_paged=fields.get("kv_paged", False),
                kv_prefix=fields.get("kv_prefix", False),
            )
        plan = owner_s2_plan(spec, cores)
        v_dim = spec.v_head_dim or spec.head_dim
        fd_partial_rows = fd_split_partial_rows(spec, plan) if spec.native_fia else 0
        partial = fd_partial_rows * v_dim * _FP32_BYTES
        lse = fd_partial_rows * 2 * _FP32_BYTES
        report.update({
            "owner_s2_loads": plan["loads"],
            "owner_s2_total": plan["total"],
            "fd_splits": plan["fd_splits"] if spec.native_fia else 0,
            "fd_fragments": plan["fd_fragments"] if spec.native_fia else 0,
            "fd_partial_write_bytes": partial,
            "fd_partial_read_bytes": partial,
            "fd_lse_bytes": lse,
            "fd_reduce_ops": fd_partial_rows * (v_dim + 2),
            "fd_service_basis": "source_owner_split_diagnostic",
        })
        if resource_roles is not None:
            roles = set(resource_roles)
            report["unmodeled_transfer_roles"] = [
                role for role, present in (
                    ("matrix_input_copy", bool(roles & {"mte2", "mte2_aic"})),
                    ("matrix_operand_copy", "mte1" in roles),
                    ("output_store", "mte3" in roles),
                ) if not present]
        return report

    def owner_plan(self, op: OpSpec, cores: int) -> dict:
        """Source S2-tile ownership and FD split count for this geometry."""
        return owner_s2_plan(self.spec(op), _positive_int(cores, "cores"))

    def build(self, op: OpSpec, geometry: Geometry | None = None) -> OperatorPlan:
        spec = self.spec(op)
        plan = None
        cores = 0
        if geometry is None:
            read, vread, write, operand = "mte2", "mte2", "mte3", "mte1"
            mte1 = False
            handoff = FixpipeHandoffPolicy()
            pv_handoff = handoff
        else:
            read = read_role(geometry.resource_units)
            vread = read_role(geometry.resource_units, aiv=0)
            write = "mte3" if "mte3" in geometry.resource_units else None
            operand = "mte1" if "mte1" in geometry.resource_units else None
            mte1 = operand is not None
            cores = max(1, int(geometry.compute_units))
            if geometry.stream_owners is not None:
                cores = max(1, min(cores, int(geometry.stream_owners.aic_limit)))
            handoff = gqa_fixpipe_policy(
                geometry, prefill_handoff_workspace_bytes(spec, cores),
            )
            pv_handoff = c2_fixpipe_policy(geometry, handoff, spec)
            if spec.kv_cache.needs_conversion and operand is None:
                raise ModelingError(
                    "attention_prefill_conversion_requires_mte1_operand_copy")
            if spec.kv_cache.needs_conversion and write is None:
                raise ModelingError(
                    "attention_prefill_conversion_requires_mte3_result_copy")
        if spec.native_fia and geometry is not None:
            from .attention_prefill_nofd import owner_s2_plan
            plan = owner_s2_plan(spec, cores)
        work = _total_work(
            spec, include_mte1=mte1, read=read, vread=vread,
            write=write, operand=operand, plan=plan,
            handoff=handoff, pv_handoff=pv_handoff)
        metadata = {"kv_cache_access": spec.kv_cache.report()}
        if plan is not None:
            metadata["prefill_plan"] = {
                "source": "owner_s2_plan",
                "cores": cores,
                "total": plan["total"],
                "loads": tuple(plan["loads"]),
                "fd_splits": plan["fd_splits"],
                "fd_fragments": 2 * plan["fd_fragments"],
                "split_tasks": plan["fd_fragments"],
                "issue_kind": spec.issue_kind,
            }
        return OperatorPlan(
            work, lambda context: _PrefillProgram(context, self, spec),
            metadata=metadata)

    def lower(self, context: RecipeContext) -> KernelProgram:
        spec = self.spec(context.op)
        return KernelProgram(
            (
                Stage("setup", latency=context.setup_ms),
                Stage("body", after=("setup",),
                      program=_PrefillProgram(context, self, spec)),
            ),
            minimum_ms=context.minimum_ms,
        )


def _spec(op: OpSpec, recipe: StagedGQAPrefill) -> _Spec:
    if getattr(op, "phase", None) not in _PREFILL_PHASES:
        raise ModelingError("attention_prefill_only_supports_prefill_phases")
    metadata = dict(getattr(op, "metadata", ()))
    raw = metadata.get("gqa_prefill")
    if not isinstance(raw, Mapping):
        raise ModelingError("attention_prefill_gqa_prefill_metadata_required")
    raw_requests = raw.get("requests")
    if not isinstance(raw_requests, (list, tuple)):
        raise ModelingError("attention_prefill_requests_must_be_sequence")
    requests = []
    for item in raw_requests:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ModelingError("attention_prefill_request_must_be_query_context_pair")
        requests.append((_nonnegative_int(item[0], "query_len"),
                         _nonnegative_int(item[1], "context")))
    requests = tuple(requests)
    heads = _positive_int(raw.get("query_heads"), "query_heads")
    kv_heads = _positive_int(raw.get("kv_heads"), "kv_heads")
    dim = _positive_int(raw.get("head_dim"), "head_dim")
    v_dim = _positive_int(raw.get("v_head_dim", dim), "v_head_dim")
    if heads % kv_heads:
        raise ModelingError("attention_prefill_query_heads_not_divisible_by_kv_heads")
    query_dtype = _dtype(raw.get("query_dtype"), "query_dtype")
    kv_dtype = _dtype(raw.get("kv_dtype"), "kv_dtype")
    if raw.get("causal") is not True:
        raise ModelingError("attention_prefill_causal_true_required")
    if raw.get("window", 0) != 0:
        raise ModelingError("attention_prefill_windowed_prefill_not_selected")
    if raw.get("cp", 1) != 1:
        raise ModelingError("attention_prefill_context_parallel_not_selected")
    # The ordinary FIA descriptor binds the actual selected primitive
    # (FusedInferAttentionScore).  Generic GQA prefill callers retain the
    # CVDiff query-tile rule; the selected A5 FIA V4 branch uses the arch35
    # cube S1 basic block (SOuter64*CV_RATIO).
    native_fia = any(
        str(key) == "native_operator" and str(value) == "FusedInferAttentionScore"
        for key, value in metadata.items())
    query_tile = (recipe.query_tile if recipe.query_tile is not None
                  else (arch35_query_tile(dim) if native_fia
                        else source_query_tile(dim)))

    ends, tile_counts, total = [], [], 0
    for query, _context in requests:
        tiles = _ceil_div(query, query_tile)
        tile_counts.append(tiles)
        total += heads * tiles
        ends.append(total)
    softmax_outer = (source_softmax_outer(v_dim) if native_fia else GENERIC_SOFTMAX_OUTER_ROWS)
    # Preload 3 stays on the unselected path.  issue_kind is set only from an
    # explicit reconstruct flag and is never inferred from the head dimension.
    s2_preload = NATIVE_S2_PRELOAD if native_fia else recipe.slots
    reconstruct = _explicit_reconstruct(metadata)
    issue_kind = source_issue_kind(reconstruct, dim) if native_fia else None
    return _Spec(requests, heads, kv_heads, dim, query_dtype, kv_dtype,
                 query_tile, recipe.key_tile, recipe.slots, s2_preload,
                 recipe.softmax_slots, softmax_outer, native_fia,
                 reconstruct, issue_kind, tuple(ends), tuple(tile_counts),
                 kv_access(op, query_dtype=query_dtype, kv_dtype=kv_dtype,
                           head_dim=dim, v_head_dim=v_dim),
                 v_head_dim=v_dim)


def build(op: OpSpec, geometry: Geometry | None = None) -> OperatorPlan:
    """Independent verification binding for the default recipe options."""
    return StagedGQAPrefill().build(op, geometry)


# ---------------------------------------------------------------------------
# Placement, buffers and executable programs.
# ---------------------------------------------------------------------------


def admitted_cores(context: RecipeContext) -> int:
    """AIC owners this op may dispatch: the stream's ``aic_limit`` when bound, else the die."""
    return max(1, min(int(context.core_count), int(context.effective_aic_cores)))


def _task_program(context: RecipeContext, recipe: StagedGQAPrefill,
                  spec: _Spec, task: _Task, core: int,
                  *, partial: bool = False) -> tuple[KernelProgram, PeriodicPipelineSpec]:
    dim, rows = spec.head_dim, task.rows
    v_dim = spec.v_head_dim or dim
    q_bytes = rows * dim * spec.query_bytes
    read = _read_role(context)
    write = _write_role(context)
    operand = _operand_role(context)
    cache = spec.kv_cache
    if cache.needs_conversion and not operand:
        raise ModelingError(
            "attention_prefill_conversion_requires_mte1_operand_copy")
    copy_in = (read,)
    vector_copy_in = (_read_role(context, vector=True),)
    copy_out = (write,) if write else ()
    operand_roles = (operand,) if operand else ()
    vector = ("vector",)

    q_l1 = _allocation(context, core, "l1", "q_l1", q_bytes)
    # Arch35 streams Q from L1 through the two shared 32KiB L0A microtile
    # buffers; full Q is not resident in L0A.
    q_l0a = _allocation(context, core, "l0a", "q_l0a", min(q_bytes, OPERAND_MICROTILE_KIB * 1024))
    ub_state = _allocation(context, core, "ub", "online_state",
                           rows * (v_dim * _FP32_BYTES + 2 * _FP32_BYTES))
    persistent = _allocations((q_l1, q_l0a, ub_state))
    outer, preload = _validate_prefill_working_set(
        context, recipe, spec, task, cache, rows, v_dim, q_bytes)
    q_work = {"hbm": q_bytes, read: q_bytes}
    stages = [
        Stage("q_load", context.bind(Work(resources=q_work)),
              acquire=persistent,
              placement=_placement(context, core, *copy_in)),
    ]
    page_meta = page_scale = 0
    page_scale_ub = None
    if cache.paged:
        page_start = task.key_start * recipe.key_tile
        page_end = min((task.key_start + task.key_tiles) * recipe.key_tile,
                       task.horizon)
        pages = cache.pages(page_start, page_end)
        page_meta = pages * cache.page_meta_bytes
        if cache.scale_scope == "page":
            page_scale = pages * cache.page_scale_bytes
    if page_meta or page_scale:
        page_work = {"hbm": page_meta + page_scale}
        if page_meta:
            page_work[read] = page_work.get(read, 0) + page_meta
        if page_scale:
            vector_read = _read_role(context, vector=True)
            page_work[vector_read] = page_work.get(vector_read, 0) + page_scale
            page_scale_ub = _allocation(
                context, core, "ub", "page_scale_ub", page_scale)
        stages.append(Stage(
            "page_access", context.bind(Work(resources=page_work)),
            acquire=_allocations((page_scale_ub,)), after=("q_load",),
            placement={
                **(_placement(context, core, *copy_in) if page_meta else {}),
                **(_placement(context, core, *vector_copy_in) if page_scale else {}),
            }))
    key_ready = "page_access" if (page_meta or page_scale) else "q_load"
    max_tile = min(recipe.key_tile, max(1, task.horizon))

    def tile(index: int):
        start = (task.key_start + index) * recipe.key_tile
        valid = min(recipe.key_tile, task.horizon - start)
        return tile_template(valid, index % preload)

    # All full key panels of an owner use the same work and buffer slots.
    # Only the final partial panel differs. Reuse bound stage descriptions;
    # PipelineProgram still creates independent events and lifetimes per panel.
    handoff = gqa_fixpipe_policy(
        context, prefill_handoff_workspace_bytes(spec, admitted_cores(context)),
    )
    pv_handoff = c2_fixpipe_policy(context, handoff, spec)

    @lru_cache(maxsize=preload + 1)
    def tile_template(valid: int, slot: int):
        return _prefill_tile_stages(
            valid, slot, context, core, spec, cache, rows, dim, outer, max_tile, q_bytes,
            read, write, operand, vector_copy_in, handoff, pv_handoff)

    # The native FIA key loop has a longer preload and drain than generic GQA.
    fill = NATIVE_S2_PRELOAD if spec.native_fia else 1
    pipeline = PeriodicPipelineSpec(task.key_tiles, preload, tile, head=fill, tail=fill, resident=persistent)
    stages.append(Stage("key_tiles", after=(key_ready,), program=pipeline.literal()))
    if page_scale_ub is not None:
        stages.append(Stage("page_scale_release", after=("key_tiles",),
                            free=_allocations((page_scale_ub,))))
    out_bytes = rows * v_dim * spec.output_bytes
    if partial:
        # A split S2 owner publishes an FP32 accumulator plus LSE partial;
        # the FD merge below consumes both and writes the final BF16 output.
        part = rows * v_dim * _FP32_BYTES
        lse = rows * 2 * _FP32_BYTES
        stages.append(Stage(
            "final_store", after=("key_tiles",),
            work=context.bind(Work(resources={
                "hbm": part + lse,
                **(({write: part + lse}) if write else {}),
                "vector": rows * (v_dim + 2),
            })),
            free=persistent,
            placement={**_placement(context, core, *copy_out),
                       **_placement(context, core, *vector)},
        ))
    else:
        stages.append(Stage(
            "final_store", after=("key_tiles",),
            work=context.bind(Work(resources={
                "hbm": out_bytes,
                **(({write: out_bytes}) if write else {}),
                "vector": rows * (v_dim + 1),
            })),
            free=persistent,
            placement={**_placement(context, core, *copy_out),
                       **_placement(context, core, *vector)},
        ))
    return KernelProgram(tuple(stages)), pipeline


def _validate_prefill_working_set(context, recipe, spec, task, cache, rows, dim, q_bytes):
    # Q remains resident while PV consumes a probability operand.  A larger
    # declared tile cannot make progress if these two mandatory buffers do not
    # fit together, even when each allocation individually fits.
    outer = min(rows, spec.softmax_outer)
    softmax_window = min(recipe.softmax_slots, task.key_tiles)
    l0a_required = DOUBLE_BUFFERED_L0A_KIB * 1024  # two shared 32 KiB arch35 L0A microtile buffers
    preload = spec.s2_preload
    ub_required = rows * (dim * _FP32_BYTES + 2 * _FP32_BYTES) \
        + softmax_window * outer * min(recipe.key_tile, task.horizon) * _FP32_BYTES
    max_rows = min(recipe.key_tile, task.horizon)
    p_l1_bytes = rows * max_rows * spec.query_bytes
    if cache.needs_conversion:
        # conversion needs packed input + converted output + scales in UB,
        # and the converted operand in L1 before the MTE1 L1->L0B copy.
        slots = max(1, min(recipe.slots, spec.s2_preload, task.key_tiles))
        per_slot = max_rows * (
            cache.key_payload_row + cache.value_payload_row
            + cache.key_scale_row + cache.value_scale_row)
        ub_conv = max(
            max_rows * (cache.key_payload_row + cache.key_operand_row
                        + cache.key_scale_row),
            max_rows * (cache.value_payload_row + cache.value_operand_row
                        + cache.value_scale_row))
        ub_required = (rows * (dim * _FP32_BYTES + 2 * _FP32_BYTES)
                       + softmax_window * outer * max_rows * _FP32_BYTES
                       + slots * per_slot + ub_conv)
        operand_row = max(cache.key_operand_row, cache.value_operand_row)
        l1_required = q_bytes + p_l1_bytes + slots * max_rows * operand_row
        l0b_required = slots * max_rows * operand_row
    else:
        l1_required = q_bytes + p_l1_bytes + max_rows * (
            cache.key_payload_row + cache.value_payload_row)
        l0b_required = 0
    required_pools = [("l0a", l0a_required), ("ub", ub_required),
                      ("l1", l1_required)]
    if cache.needs_conversion:
        required_pools.append(("l0b", l0b_required))
    for pool, required in required_pools:
        capacity = context.pool_capacities.get(pool)
        if pool in context.pool_names and capacity is not None and required > capacity:
            raise ModelingError(
                f"attention_prefill_resident_working_set_exceeds_pool:{pool}:{required}>{capacity}")
    return outer, preload


def _append_prefill_key_load(
    emitted, context, core, cache, valid, suffix, key_needs, key_payload, key_operand,
    key_scale, k_l1, k_l0b, read, write, operand, vector_copy_in,
    *, retain_scale_for_value: bool = False,
):
    copy_in = (read,)
    copy_out = (write,) if write else ()
    operand_roles = (operand,) if operand else ()
    vector = ("vector",)
    retained_scale = None
    scale_stage = None
    if key_needs:
        k_payload_ub = _allocation(
            context, core, "ub", f"k_payload_{suffix}", key_payload)
        k_conv_ub = _allocation(
            context, core, "ub", f"k_conv_{suffix}", key_operand)
        k_post_l1 = _allocation(
            context, core, "l1", f"k_post_{suffix}", key_operand)
        k_l0b = _allocation(
            context, core, "l0b", f"k_l0b_{suffix}", key_operand)
        k_scale_ub = (_allocation(
            context, core, "ub", f"k_scale_{suffix}", key_scale)
            if key_scale else None)
        emitted.append(Stage(
            "k_load", context.bind(Work(resources={
                "hbm": key_payload,
                _read_role(context, vector=True): key_payload})),
            acquire=_allocations((k_payload_ub,)),
            placement=_placement(context, core, *vector_copy_in)))
        after = ("k_load",)
        if key_scale:
            emitted.append(Stage(
                "k_scale_load", context.bind(Work(resources={
                    "hbm": key_scale,
                    _read_role(context, vector=True): key_scale})),
                after=("k_load",), acquire=_allocations((k_scale_ub,)),
                placement=_placement(context, core, *vector_copy_in)))
            after = ("k_scale_load",)
            scale_stage = "k_scale_load"
        if retain_scale_for_value and k_scale_ub is not None:
            retained_scale = k_scale_ub
            dequant_free = _allocations((k_payload_ub,))
        else:
            dequant_free = _allocations((k_payload_ub, k_scale_ub))
        emitted.append(Stage(
            "dequant_k", context.bind(Work(resources={
                "vector": cache.key_conversion_ops(valid)})),
            after=after, acquire=_allocations((k_conv_ub,)),
            free=dequant_free,
            placement=_placement(context, core, *vector)))
        emitted.append(Stage(
            "conv_store_k", context.bind(Work(resources={write: key_operand})),
            after=("dequant_k",), acquire=_allocations((k_post_l1,)),
            free=_allocations((k_conv_ub,)),
            placement=_placement(context, core, *copy_out)))
        emitted.append(Stage(
            "operand_k", context.bind(Work(resources={operand: key_operand})),
            after=("conv_store_k",), acquire=_allocations((k_l0b,)),
            free=_allocations((k_post_l1,)),
            placement=_placement(context, core, *operand_roles)))
        k_ready = "operand_k"
        k_free = _allocations((k_l0b,))
    else:
        k_load = {"hbm": key_payload, read: key_payload}
        if operand:
            k_load["mte1"] = key_payload
        emitted.append(Stage(
            "k_load", context.bind(Work(resources=k_load)),
            acquire=_allocations((k_l1, k_l0b)),
            placement={**_placement(context, core, *copy_in),
                       **_placement(context, core, *operand_roles)}))
        k_ready = "k_load"
        k_free = _allocations((k_l1, k_l0b))
    return k_ready, k_free, retained_scale, scale_stage


def _append_prefill_value_load(
    emitted, context, core, cache, valid, suffix, value_needs, value_payload, value_operand,
    value_scale, v_l1, v_l0b, read, write, operand, vector_copy_in,
    *, shared_scale_ub=None, shared_scale_stage: str | None = None,
):
    copy_in = (read,)
    copy_out = (write,) if write else ()
    operand_roles = (operand,) if operand else ()
    vector = ("vector",)
    if value_needs:
        v_payload_ub = _allocation(context, core, "ub", f"v_payload_{suffix}", value_payload)
        v_conv_ub = _allocation(context, core, "ub", f"v_conv_{suffix}", value_operand)
        v_post_l1 = _allocation(context, core, "l1", f"v_post_{suffix}", value_operand)
        v_l0b = _allocation(context, core, "l0b", f"v_l0b_{suffix}", value_operand)
        v_scale_ub = (
            _allocation(context, core, "ub", f"v_scale_{suffix}", value_scale)
            if value_scale else None
        )
        emitted.append(Stage(
            "v_load", context.bind(Work(resources={
                "hbm": value_payload, _read_role(context, vector=True): value_payload,
            })), after=("softmax",), acquire=_allocations((v_payload_ub,)),
            placement=_placement(context, core, *vector_copy_in)))
        after = ("v_load",)
        if value_scale:
            emitted.append(Stage(
                "v_scale_load", context.bind(Work(resources={
                    "hbm": value_scale, _read_role(context, vector=True): value_scale,
                })), after=("v_load",), acquire=_allocations((v_scale_ub,)),
                placement=_placement(context, core, *vector_copy_in)))
            after = ("v_scale_load",)
        elif shared_scale_stage is not None:
            after = ("v_load", shared_scale_stage)
        emitted.append(Stage(
            "dequant_v", context.bind(Work(resources={"vector": cache.value_conversion_ops(valid)})),
            after=after, acquire=_allocations((v_conv_ub,)),
            free=_allocations((v_payload_ub, v_scale_ub, shared_scale_ub)),
            placement=_placement(context, core, *vector)))
        emitted.append(Stage(
            "conv_store_v", context.bind(Work(resources={write: value_operand})),
            after=("dequant_v",), acquire=_allocations((v_post_l1,)),
            free=_allocations((v_conv_ub,)), placement=_placement(context, core, *copy_out)))
        emitted.append(Stage(
            "operand_v", context.bind(Work(resources={operand: value_operand})),
            after=("conv_store_v",), acquire=_allocations((v_l0b,)),
            free=_allocations((v_post_l1,)), placement=_placement(context, core, *operand_roles)))
        return "operand_v", v_l0b
    v_load = {"hbm": value_payload, read: value_payload}
    if operand:
        v_load["mte1"] = value_payload
    emitted.append(Stage(
        "v_load", context.bind(Work(resources=v_load)),
        after=("softmax",), acquire=_allocations((v_l1, v_l0b)),
        placement={**_placement(context, core, *copy_in), **_placement(context, core, *operand_roles)}))
    return "v_load", v_l0b


def _prefill_tile_stages(
    valid, slot, context, core, spec, cache, rows, dim, outer, max_tile, q_bytes, read, write,
    operand, vector_copy_in, handoff: FixpipeHandoffPolicy = FixpipeHandoffPolicy(),
    pv_handoff: FixpipeHandoffPolicy | None = None,
):
    eff_pv_handoff = handoff if pv_handoff is None else pv_handoff
    operand_roles = (operand,) if operand else ()
    copy_out = (write,) if write else ()
    cube, vector = ("cube",), ("vector",)
    rect = rows * valid
    key_needs, value_needs = cache.key_needs_conversion, cache.value_needs_conversion
    key_payload, value_payload = valid * cache.key_payload_row, valid * cache.value_payload_row
    key_operand, value_operand = valid * cache.key_operand_row, valid * cache.value_operand_row
    key_scale = (valid * cache.key_scale_row if cache.scale_scope == "row" else 0)
    value_scale = (valid * cache.value_scale_row if cache.scale_scope == "row" else 0)
    suffix = f"s{slot}"
    k_l1 = (_allocation(context, core, "l1", f"k_l1_{suffix}", key_payload) if not key_needs else None)
    k_l0b = (_allocation(
        context, core, "l0b", f"k_l0b_{suffix}",
        min(key_payload, OPERAND_MICROTILE_KIB * 1024)) if not key_needs else None)
    scores = _allocation(context, core, "l0c", f"scores_{suffix}", outer * max_tile * _FP32_BYTES)
    probs = _allocation(context, core, "ub", f"probs_{suffix}", outer * max_tile * _FP32_BYTES)
    p_l0a = _allocation(context, core, "l0a", f"p_l0a_{suffix}",
                        min(outer * valid * spec.query_bytes, OPERAND_MICROTILE_KIB * 1024))
    v_l1 = (_allocation(context, core, "l1", f"v_l1_{suffix}", value_payload) if not value_needs else None)
    v_l0b = (_allocation(
        context, core, "l0b", f"v_l0b_{suffix}",
        min(value_payload, OPERAND_MICROTILE_KIB * 1024)) if not value_needs else None)
    v_dim = spec.v_head_dim or dim
    pv_acc = _allocation(context, core, "l0c", f"pv_acc_{suffix}", rows * v_dim * _FP32_BYTES)
    score_acquire, prob_acquire, pv_acquire = _allocations((scores,)), _allocations((probs,)), _allocations((pv_acc,))
    score_release, prob_release = _allocations((scores,)), _allocations((probs,))

    qk = Work(matrix={spec.query_dtype: 2 * dim * rect}, resources=({"mte1": q_bytes} if operand else {}))
    softmax = Work(resources={"vector": SOFTMAX_OPS_PER_SCORE * rect + rows})
    pv = Work(matrix={spec.query_dtype: 2 * v_dim * rect})
    online = Work(resources={"vector": rows * (ONLINE_UPDATE_OPS_PER_VALUE * v_dim + ONLINE_UPDATE_STATE_OPS)})
    emitted = []

    retain_shared_scale = bool(
        cache.shared_row and cache.scale_scope == "row"
        and key_scale > 0 and value_scale == 0 and value_needs
    )
    k_ready, k_free, shared_scale_ub, shared_scale_stage = _append_prefill_key_load(
        emitted, context, core, cache, valid, suffix, key_needs, key_payload, key_operand,
        key_scale, k_l1, k_l0b, read, write, operand, vector_copy_in,
        retain_scale_for_value=retain_shared_scale)
    qk_after: tuple[str, ...] = (k_ready,)
    qk_split_setup_ms = p02_load_setup_ms(context) if dim > FIA_WIDE_HEAD_THRESHOLD else 0.0
    if qk_split_setup_ms > 0.0:
        emitted.append(Stage(
            "qk_split_setup", after=qk_after, latency=qk_split_setup_ms,
            keep_empty=True, placement=_placement(context, core, *operand_roles),
        ))
        qk_after = ("qk_split_setup",)
    emitted.append(Stage(
        "qk", context.bind(qk), after=qk_after, acquire=score_acquire, free=k_free,
        placement={**_placement(context, core, *cube), **_placement(context, core, *operand_roles)}))
    score_ready, softmax_free = append_gqa_handoff_stages(
        emitted, "score", "qk", rect * _FP32_BYTES, score_release, handoff, context, core, vector_copy_in[0],
    )
    emitted.append(Stage(
        "softmax", context.bind(softmax), after=(score_ready,),
        acquire=prob_acquire, free=softmax_free, placement=_placement(context, core, *vector)))
    prob_ready = "softmax"
    p_l1 = (
        _allocation(context, core, "l1", f"p_l1_{suffix}", rect * spec.query_bytes)
        if write else None
    )
    if write:
        emitted.append(Stage(
            "probability_store",
            context.bind(Work(resources={write: rect * spec.query_bytes})),
            after=("softmax",), acquire=_allocations((p_l1,)),
            placement=_placement(context, core, *copy_out)))
        prob_ready = "probability_store"

    v_ready, v_l0b = _append_prefill_value_load(
        emitted, context, core, cache, valid, suffix, value_needs, value_payload, value_operand,
        value_scale, v_l1, v_l0b, read, write, operand, vector_copy_in,
        shared_scale_ub=shared_scale_ub, shared_scale_stage=shared_scale_stage)
    pv_free = (
        _allocations((v_l0b, p_l0a))
        + (_allocations((v_l1,)) if not value_needs else ())
        + (() if eff_pv_handoff.enabled else tuple(pv_acquire))
    )
    emitted.append(Stage(
        "probability_operand",
        context.bind(Work(resources=({"mte1": rect * spec.query_bytes} if operand else {}))),
        after=(prob_ready,), acquire=_allocations((p_l0a,)),
        free=_allocations((p_l1,)),
        placement=_placement(context, core, *operand_roles),
    ))
    pv_after: tuple[str, ...] = (v_ready, "probability_operand")
    pv_split_setup_ms = p02_load_setup_ms(context) if v_dim > FIA_WIDE_HEAD_THRESHOLD else 0.0
    if pv_split_setup_ms > 0.0:
        emitted.append(Stage(
            "pv_split_setup", after=pv_after, latency=pv_split_setup_ms,
            keep_empty=True, placement=_placement(context, core, *operand_roles),
        ))
        pv_after = ("pv_split_setup",)
    emitted.append(Stage(
        "pv", context.bind(pv), after=pv_after,
        acquire=pv_acquire, free=pv_free, placement=_placement(context, core, *cube),
    ))
    pv_ready, _ = append_gqa_handoff_stages(
        emitted, "pv", "pv", rows * v_dim * _FP32_BYTES, tuple(pv_acquire), eff_pv_handoff, context, core, vector_copy_in[0],
    )
    emitted.append(Stage(
        "online_update", context.bind(online), after=(pv_ready,),
        free=prob_release, previous=("online_update",), placement=_placement(context, core, *vector)))
    return tuple(emitted)


class _StagedGQAPrefillPlan(OperatorPlan):
    """Prefill wrapper preserving the public recipe program name."""


_StagedGQAPrefillPlan.__name__ = "StagedGQAPrefill"


def staged_gqa_prefill(**options) -> PlannedRecipe:
    """Build a recipe-named staged prefill plan."""
    source = StagedGQAPrefill(**options)

    def _build(op, geometry):
        plan = source.build(op, geometry)
        return _StagedGQAPrefillPlan(plan.work, plan.program, plan.metadata, plan.native)

    return PlannedRecipe(_build)


def planned_prefill_recipe(**options) -> PlannedRecipe:
    """Preserve all prefill recipe options for the T10 factory."""
    return PlannedRecipe(StagedGQAPrefill(**options).build)


__all__ = [
    "IMPLEMENTATION",
    "RECIPE_ID",
    "SOURCE_REFERENCES",
    "StagedGQAPrefill",
    "build",
    "logical_causal_pairs",
    "planned_prefill_recipe",
    "staged_gqa_prefill",
]
