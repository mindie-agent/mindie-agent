# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure forward CATLASS (K2) and DSL/FuseRegion (K3) executable replay binding.

[Role] Resolve bound CATLASS (K2) and DSL/FuseRegion (K3) template edits into
  executable ``PlannedRecipe`` + ``FusedRegionSummary`` pairs for rewrite replay
  and verification without importing ``mindie_sim.optimization``.
[Invariants] Replay specialization and obligation derivation share one
  deterministic template lowering path; zero reverse op/recipe guessing and zero
  hardcoded model geometry defaults (no 96/7168).
[Timeouts & Locks] Local finite template specialization and lowering; no locks or I/O.
[Side-Effect Policy] Pure read-only capability queries and recipe construction.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import partial
from math import prod
from typing import Any

from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.physical_mechanisms import MAIN_STREAM

from .apply import AppliedPlan, ResolvedScenario, _die, _path
from .schema import FuseRegion

OperatorPlan = CanonicalOriginSpine.OperatorPlan
PlannedRecipe = CanonicalOriginSpine.PlannedRecipe
Work = CanonicalOriginSpine.Work
Program = CanonicalOriginSpine.Program
_merge_byte_intervals = CanonicalOriginSpine._merge_byte_intervals
bind_stream_owners = CanonicalOriginSpine.bind_stream_owners
_PeriodicCatlassProgram = CanonicalOriginSpine._PeriodicCatlassProgram
_StreamingCatlassProgram = CanonicalOriginSpine._StreamingCatlassProgram
CatlassProblem = CanonicalOriginSpine.CatlassProblem
matrix_problem = CanonicalOriginSpine.matrix_problem
streamk_partition = CanonicalOriginSpine.streamk_partition
DslKernelSpec = CanonicalOriginSpine.DslKernelSpec
FusedRegionSummary = CanonicalOriginSpine.FusedRegionSummary
DSL_KERNEL_IDS = CanonicalOriginSpine.DSL_KERNEL_IDS
builtin_template_catalog = CanonicalOriginSpine.builtin_template_catalog

MATRIX_RANK = 3
_PAIR_LEN = 2
_GROUPED_FAMILIES = frozenset({"grouped_gemm", "grouped_matmul", "grouped_moe", "mc2"})
_MX_MODES = frozenset({"mxfp8", "mxfp4", "a8w4_mx"})
_MX_SCALE_GROUP_SIZE = 32
_FP8_FORMATS = frozenset({"fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2"})
_FP4_FORMATS = frozenset({"fp4", "fp4_e2m1"})
_WEIGHT_ID_KEYS = ("weight_allocation_id", "allocation_id")
_CATLASS_FIELDS = (
    "dispatch_policy", "scheduler", "splitk_factor", "swizzle_offset", "swizzle_direction",
    "l1_tile_shape", "l0_tile_shape", "stages", "epilogue_kind", "simt_thread_block_dim",
)
_PIPE_ROLE_MAP = {
    "mte2_aic": "mte2",
    "mte2_aiv": "mte2",
    "vec_alu": "vector",
    "vec_reduce": "vector",
    "vec_sfu": "vector",
    "sort_topk": "vector",
    "aiv_simt": "vector",
}

__all__ = (
    "MATRIX_RANK",
    "streamk_crossing_partials",
    "_dsl_declarations",
    "_declared_regions",
    "_convex_members",
    "_matrix_problem",
    "_region_lowerer",
    "_encode_spec_value",
    "bind_catalog_recipe",
    "replay_catalog_binding",
)


def streamk_crossing_partials(b_tot: int, g_k: int, c_aic: int) -> int:
    """Return exact StreamK cross-tile partial count for ``(b_tot, g_k, c_aic)``."""
    if b_tot < 0 or g_k < 1 or c_aic < 0:
        raise ValueError("invalid StreamK geometry")
    return streamk_partition(b_tot, g_k, c_aic).partial_count if c_aic else 0


def _weight_allocation_id(meta: Mapping[str, object]) -> str | None:
    return next((
        value for key in _WEIGHT_ID_KEYS
        if isinstance(value := meta.get(key), str) and value.strip()
    ), None)


_CATLASS_DTYPE_ALIASES: Mapping[str, str] = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "float8_e4m3fn": "fp8_e4m3",
    "float8_e4m3": "fp8_e4m3",
    "fp8_e4m3fn": "fp8_e4m3",
    "fp8_e4m3": "fp8_e4m3",
    "float8_e5m2": "fp8_e5m2",
    "float4_e2m1": "fp4_e2m1",
    "fp4": "fp4_e2m1",
    "ue8m0": "fp8_e8m0",
}
_ABI_METHOD_MX_MODES: Mapping[str, str] = {
    "mx_fp8": "mxfp8",
    "mx_fp4": "mxfp4",
}


def _norm_catlass_dtype(raw: object) -> str:
    tok = str(raw or "").strip().lower()
    return _CATLASS_DTYPE_ALIASES.get(tok, tok)


def _weight_backing_offset(meta: Mapping[str, object]) -> int:
    ranges = meta.get("weight_ranges", meta.get("ranges"))
    if not isinstance(ranges, Sequence) or isinstance(ranges, (str, bytes)) or not ranges:
        return 0
    spans = []
    for item in ranges:
        if not isinstance(item, Sequence) or len(item) != _PAIR_LEN:
            raise ModelingError("rewrite_catlass_invalid_weight_ranges")
        lo, hi = item
        if type(lo) is not int or type(hi) is not int or lo < 0 or hi <= lo:
            raise ModelingError("rewrite_catlass_invalid_weight_ranges")
        spans.append((lo, hi))
    merged = _merge_byte_intervals(spans)
    if len(merged) > 1:
        raise ModelingError("rewrite_catlass_disjoint_weight_ranges")
    return merged[0][0]


def _weight_backing_version(meta: Mapping[str, object]) -> int:
    version = meta.get("weight_tensor_version", meta.get("tensor_version", 0))
    return version if type(version) is int and version >= 0 else 0


def _is_mx_weight_block(wt_block: object) -> bool:
    """Return True iff ``wt_block`` is a 1D ``(32,)`` or 2D ``(1, ..., 32)`` MX32 microscaling block."""
    if not isinstance(wt_block, Sequence) or isinstance(wt_block, (str, bytes)) or not wt_block:
        return False
    dims = tuple(int(dim) for dim in wt_block)
    return dims[-1] == _MX_SCALE_GROUP_SIZE and all(dim == 1 for dim in dims[:-1])


def _is_mx_group_size(meta: Mapping[str, object], p_abi=None) -> bool:
    """True when declared activation/weight microscaling group size matches hardware MX32."""
    mx_group = int(meta.get("mx_scale_group") or 0)
    if mx_group == _MX_SCALE_GROUP_SIZE:
        return True
    if p_abi is not None:
        wt_block = p_abi.weight_block or meta.get("weight_block") or ()
        act_group = int(p_abi.act_group_size or meta.get("activation_group_size") or 0)
    else:
        wt_block = meta.get("weight_block") or ()
        act_group = int(meta.get("activation_group_size") or meta.get("group_size") or 0)
    has_wt_block = isinstance(wt_block, Sequence) and not isinstance(wt_block, (str, bytes)) and bool(wt_block)
    if has_wt_block and not _is_mx_weight_block(wt_block):
        return False
    if act_group and act_group != _MX_SCALE_GROUP_SIZE:
        return False
    return act_group == _MX_SCALE_GROUP_SIZE or _is_mx_weight_block(wt_block)


def _resolve_catlass_precisions(op: OpSpec, meta: Mapping[str, object]) -> tuple[str, str, str, str, str | None]:
    """Derive ``(dtype_a, dtype_b, dtype_c, dtype_acc, mx_mode)`` from ``precision_abi`` + validated meta."""
    p_abi = getattr(op, "precision_abi", None)
    if p_abi is not None:
        dtype_a = _norm_catlass_dtype(p_abi.input_dtype or op.dtype)
        dtype_b = _norm_catlass_dtype(p_abi.weight_dtype or p_abi.input_dtype or op.dtype)
        dtype_c = _norm_catlass_dtype(p_abi.output_dtype or op.dtype)
        dtype_acc = _norm_catlass_dtype(
            p_abi.accum_dtype or ("int32" if dtype_a == "int8" else "fp32")
        )
        for field_name, expected, keys in (
            ("dtype_a", dtype_a, ("dtype_a", "activation_format")),
            ("dtype_b", dtype_b, ("dtype_b", "weight_format")),
            ("dtype_c", dtype_c, ("dtype_c", "output_format")),
            ("dtype_acc", dtype_acc, ("dtype_acc",)),
        ):
            for key in keys:
                raw_val = meta.get(key)
                if raw_val is not None and str(raw_val).strip() and _norm_catlass_dtype(raw_val) != expected:
                    raise ModelingError(
                        f"rewrite_catlass_precision_abi_conflict:{op.op_id}:{field_name}"
                    )
        scale_fmt = _norm_catlass_dtype(
            p_abi.weight_scale_dtype or meta.get("weight_scale_format") or ""
        )
        mode = meta.get("native_matrix_mode")
        abi_method_mode = _ABI_METHOD_MX_MODES.get(p_abi.linear_method)
        mx_mode = mode if mode in _MX_MODES else None
        needs_mx = mx_mode is None and (
            abi_method_mode is not None
            or (scale_fmt == "fp8_e8m0" and _is_mx_group_size(meta, p_abi))
        )
    else:
        dtype_a = _norm_catlass_dtype(meta.get("dtype_a", meta.get("activation_format", op.dtype)))
        dtype_b = _norm_catlass_dtype(meta.get("dtype_b", meta.get("weight_format", op.dtype)))
        dtype_c = _norm_catlass_dtype(meta.get("dtype_c", meta.get("output_format", op.dtype)))
        dtype_acc = _norm_catlass_dtype(
            meta.get("dtype_acc", "int32" if dtype_a == "int8" else "fp32")
        )
        scale_fmt = _norm_catlass_dtype(meta.get("weight_scale_format") or "")
        mode = meta.get("native_matrix_mode", op.dtype)
        abi_method_mode = _ABI_METHOD_MX_MODES.get(str(meta.get("linear_method") or ""))
        mx_mode = mode if mode in _MX_MODES else None
        needs_mx = mx_mode is None and (
            abi_method_mode is not None
            or (scale_fmt == "fp8_e8m0" and _is_mx_group_size(meta))
        )
    if needs_mx:
        if dtype_a in _FP8_FORMATS and dtype_b in _FP8_FORMATS:
            mx_mode = "mxfp8"
        elif dtype_a in _FP4_FORMATS and dtype_b in _FP4_FORMATS:
            mx_mode = "mxfp4"
        elif dtype_a in (_FP8_FORMATS | {"int8"}) and dtype_b in (_FP4_FORMATS | {"int4"}):
            mx_mode = "a8w4_mx"
        elif abi_method_mode is not None:
            mx_mode = abi_method_mode
    return dtype_a, dtype_b, dtype_c, dtype_acc, mx_mode


def _matrix_problem(op: OpSpec, meta: Mapping[str, object]) -> CatlassProblem | None:
    if op.source_boundary == "call":
        return None
    weight_id = _weight_allocation_id(meta)
    b_base_byte = _weight_backing_offset(meta) if weight_id is not None else 0
    b_version = _weight_backing_version(meta) if weight_id is not None else 0
    declared = meta.get("catlass_problem")
    if declared is not None:
        problem = matrix_problem(declared)
        if weight_id is not None:
            updates: dict[str, object] = {"b_id": weight_id}
            if problem.b_base_byte == 0 and b_base_byte:
                updates["b_base_byte"] = b_base_byte
            if problem.b_version == 0 and b_version:
                updates["b_version"] = b_version
            problem = replace(problem, **updates)
        return problem
    shape = tuple(meta.get("matrix_shape", op.local_shape))
    if len(shape) != MATRIX_RANK or min(shape, default=0) <= 0 or op.link_bytes or op.vector_ops:
        return None
    if sum(flops for _, flops in op.matrix_flops or ((op.dtype, op.flops),)) != _PAIR_LEN * prod(shape):
        return None
    groups = tuple(meta.get("group_rows", ()))
    if op.family in _GROUPED_FAMILIES and not groups:
        return None
    dtype_a, dtype_b, dtype_c, dtype_acc, mx_mode = _resolve_catlass_precisions(op, meta)
    p_abi = getattr(op, "precision_abi", None)
    has_weight_scale = bool(
        meta.get("weight_scale_format")
        or (p_abi is not None and p_abi.weight_scale_dtype)
    )
    if (dtype_a != dtype_b and not mx_mode) or (has_weight_scale and not mx_mode):
        return None
    return CatlassProblem(
        *shape, dtype_a, dtype_b, dtype_c, dtype_acc,
        groups=groups, a_id=f"{op.op_id}:a", b_id=weight_id or f"{op.op_id}:b",
        c_id=f"{op.op_id}:c", has_bias=bool(meta.get("has_bias")), mx_mode=mx_mode,
        b_base_byte=b_base_byte, b_version=b_version,
    )


def _catlass_specs(op, problem, datapath, aic, aiv, template_id=None):
    meta = dict(op.metadata)
    options: dict[str, object] = {}
    for key, parameter in (
        ("l1_tile_shape", "l1_tiles"),
        ("l0_tile_shape", "l0_tiles"),
        ("mutex_stages", "stage_options"),
        ("simt_thread_block_dim", "simt_thread_blocks"),
    ):
        if key in meta:
            options[parameter] = (tuple(meta[key]),)
    if "swizzle_offsets" in meta:
        options["swizzle_offsets"] = tuple(meta["swizzle_offsets"])
    return builtin_template_catalog().enumerate(
        "K2", problem, datapath, template_id=template_id, aic_budget=aic, aiv_budget=aiv,
        evg_tree=tuple(meta.get("evg_tree", ())), enable_unit_flag=bool(meta.get("enable_unit_flag")),
        enable_l1_resident=bool(meta.get("l1_resident_slot_match")), **options,
    )


def _dsl_declarations(op: OpSpec):
    base = dict(op.metadata)
    for index, override in enumerate(base.get("dsl_variants", ({},))):
        meta = {**base, **override}
        raw_id = meta.get("dsl_kernel")
        problem = meta.get("dsl_problem")
        if raw_id is None or problem is None:
            continue
        identifier = "dsl." + str(raw_id).removeprefix("dsl.")
        kernel = "dsl." + identifier.removeprefix("dsl.").partition(".")[0]
        if kernel in DSL_KERNEL_IDS:
            yield index, identifier, problem, tuple(meta.get("dsl_members", (op.op_id,)))


def _convex_members(ops: Sequence[OpSpec], ids: tuple[str, ...]) -> tuple[OpSpec, ...]:
    if len(ids) != len(set(ids)) or not ids:
        return ()
    members = set(ids)
    by_id = {op.op_id: op for op in ops}
    ordered = tuple(op for op in ops if op.op_id in members)
    if tuple(op.op_id for op in ordered) != ids or any(
        op.link_bytes or dict(op.metadata).get("collective_barrier") for op in ordered
    ):
        return ()
    internal: set[str] = set()
    outside: list[str] = []
    for op in ordered:
        if any(dep in members and dep not in internal for dep in op.deps):
            return ()
        internal.add(op.op_id)
        outside.extend(dep for dep in op.deps if dep not in members)
    seen: set[str] = set()
    while outside:
        dep = outside.pop()
        if dep in members:
            return ()
        if dep in by_id and dep not in seen:
            seen.add(dep)
            outside.extend(by_id[dep].deps)
    return ordered


def _declared_regions(ops: Sequence[OpSpec]):
    for op in ops:
        for index, declaration in enumerate(dict(op.metadata).get("fuse_regions", ())):
            if declaration.get("numerically_equivalent") and "compiler_options" in declaration:
                yield op.op_id, index, declaration


def _region_lowerer(declaration, members, graph_ops):
    options = dict(declaration["compiler_options"])
    options.update(
        dependencies={op.op_id: op.deps for op in graph_ops},
        edge_routes=tuple(declaration["edge_routes"]),
        live_in_obligations=tuple(declaration.get("live_in_obligations", ())),
        live_out_obligations=tuple(declaration.get("live_out_obligations", ())),
        backend=declaration["backend"],
    )

    def lower(datapath, *, region_id, **binding):
        _, result = builtin_template_catalog().compile_region(
            region_id, tuple(op.op_id for op in members), datapath, **{**options, **binding},
        )
        return result

    return lower


def _encode_spec_value(value):
    return ",".join(map(str, value)) if isinstance(value, tuple) else "" if value is None else value


def _catalog_lowerer(op, members, graph_ops, datapath, tier, identifier, params, limits):
    catalog = builtin_template_catalog()
    options = dict(params)
    if len(options) != len(params):
        raise ModelingError(f"rewrite_template_params_invalid:{op.op_id}")
    aic = options.pop("aic_budget", limits[0])
    aiv = options.pop("aiv_budget", limits[1])
    if any(type(budget) is not int or not 0 <= budget <= limit for budget, limit in zip((aic, aiv), limits, strict=False)):
        raise ModelingError(f"rewrite_template_core_budget_invalid:{op.op_id}")
    if tier == "K2":
        problem = _matrix_problem(op, dict(op.metadata))
        if problem is not None and options.keys() <= set(_CATLASS_FIELDS):
            for spec in _catlass_specs(op, problem, datapath, aic, aiv, identifier):
                if all(_encode_spec_value(getattr(spec, key)) == value for key, value in options.items()):
                    return partial(catalog.lower, tier, spec, problem)
    elif tier == "K3":
        index = options.pop("declaration", None)
        declaring_op = options.pop("declaring_op", None)
        if not options and op.family == "rewrite_fused" and (index is None or type(index) is int):
            ids = tuple(member.op_id for member in members)
            sources = members if (declaring_op is None or any(m.op_id == declaring_op for m in members)) else graph_ops
            matches = [
                entry for source_op, ordinal, entry in _declared_regions(sources)
                if entry["region_id"] == identifier and tuple(entry["op_ids"]) == ids
                and (declaring_op is None or source_op == declaring_op)
                and (index is None or ordinal == index)
            ]
            if len(matches) == 1:
                return _region_lowerer(matches[0], members, graph_ops)
            if len(matches) > 1:
                raise ModelingError(f"rewrite_template_recipe_unbound:{op.op_id}:{identifier}")
        kernel = "dsl." + identifier.removeprefix("dsl.").partition(".")[0]
        if options.keys() <= {"variant"} and (index is None or type(index) is int):
            choices = []
            member_ids = tuple(member.op_id for member in members)
            for source in members:
                if declaring_op is not None and source.op_id != declaring_op:
                    continue
                for ordinal, declared, problem, ids in _dsl_declarations(source):
                    if (
                        ids == member_ids and declared in {kernel, identifier}
                        and (index is None or index == ordinal)
                    ):
                        choices.append(problem)
            if len(choices) == 1:
                spec, = catalog.enumerate(
                    tier, choices[0], datapath, template_id=identifier,
                    aic_budget=aic, aiv_budget=aiv, **options,
                )
                return partial(catalog.lower, tier, spec, choices[0])
    raise ModelingError(f"rewrite_template_recipe_unbound:{op.op_id}:{identifier}")


@dataclass(frozen=True, slots=True)
class _CatalogReplayProgram:
    """Keep directional row registration intact through static DAG coalescing."""

    program: Program

    def start(self, engine, name, ready, *, owner=""):
        return self.program.start(engine, name, ready, owner=owner)


def bind_catalog_recipe(
    op, members, datapath, *, tier, identifier, params, limits, die, replica, graph_ops=None,
):
    """Resolve the edit against its problem and use one specialization for audit and execution."""
    lower = _catalog_lowerer(
        op, members, graph_ops if graph_ops is not None else members,
        datapath, tier, identifier, params, limits,
    )
    result = lower(datapath, die=die, region_id=op.op_id)
    raw = result.summary
    summary = replace(
        raw,
        op_ids=tuple(member.op_id for member in members),
        semantic_work=tuple(
            replace(item, die=die, replica=replica, pp_stage=op.stage)
            for item in raw.semantic_work
        ),
    )
    if isinstance(raw.spec, DslKernelSpec):
        summary = replace(summary, **{
            field_name: tuple(
                replace(item, allocation_id=f"{op.op_id}:{item.allocation_id}")
                for item in getattr(raw, field_name)
            )
            for field_name in ("read_obligations", "write_obligations")
        })
    resources: Counter = Counter()
    if hasattr(result.program, "resource_work"):
        for role, amount in result.program.resource_work:
            if role != "cube":
                resources[_PIPE_ROLE_MAP.get(role, role)] += amount
    else:
        for stage in result.program.stages:
            for role, amount in stage.work.items():
                if role != "cube":
                    resources[_PIPE_ROLE_MAP.get(role, role)] += amount
    work = Work(dict(summary.issued_cube_flops_by_dtype), resources)

    def build(_op, _geometry):
        def program(context):
            dp = context.datapath or datapath
            if hasattr(result.program, "with_context"):
                bound = result.program.with_context(dp, context)
            else:
                bound = lower(dp, context=context, die=die, region_id=op.op_id).program
            return _CatalogReplayProgram(bound) if getattr(bound, "hbm_bus", None) is not None else bound

        return OperatorPlan(work, program)

    return PlannedRecipe(build), summary


def replay_catalog_binding(scenario, entry, op, binding, applied, stream):
    if binding and binding.tier in {"K2", "K3"} and binding.template_id.startswith(("catlass.", "dsl.")):
        tier, identifier, params = binding.tier, binding.template_id, binding.params
        members = (op,)
    elif op.family == "rewrite_fused" and dict(op.metadata).get("fusion_tier") == "K3_dsl_pipeline":
        edit = next(edit for edit in applied.plan.edits if op.op_id == f"rewrite:{edit.edit_id}")
        operation = edit.operation
        if (
            not isinstance(operation, FuseRegion)
            or len(operation.kernel_boundaries) != 1
            or any(ref.kind != "atom" for ref in operation.members)
        ):
            return None
        ids = {ref.id for ref in operation.members}
        members = tuple(member for member in entry.ops if member.op_id in ids)
        boundary, = operation.kernel_boundaries
        tier, identifier, params = "K3", boundary.abi_id, boundary.params
        if not identifier.startswith("dsl.") and not any(
            decl["region_id"] == identifier for _, _, decl in _declared_regions(entry.ops)
        ):
            return None
    else:
        return None
    path = _path(scenario, entry.replica, op.stage)
    limits = path.aic_count, path.aiv_count
    if stream is not None:
        owners = bind_stream_owners(stream, path)[dict(stream.assignments).get(op.op_id, MAIN_STREAM)]
        limits = owners.aic_limit, owners.aiv_limit
    recipe, summary = bind_catalog_recipe(
        op, members, path, tier=tier, identifier=identifier, params=params, limits=limits,
        die=_die(scenario, entry.replica, op.stage).rank, replica=entry.replica, graph_ops=entry.ops,
    )
    if binding and op.family == "rewrite_fused":
        summary = replace(summary, op_ids=dict(applied.absorbed_atoms)[op.op_id])
    return recipe, summary


def _replay_ops(ops: Sequence[OpSpec]) -> tuple[OpSpec, ...]:
    return tuple(
        replace(op, metadata=tuple((k, v) for k, v in op.metadata if k != "fuse_regions"))
        if any(k == "fuse_regions" for k, _ in op.metadata) else op
        for op in ops
    )


def _canon_digest_value(value):
    if is_dataclass(value) and not isinstance(value, type):
        return (type(value).__qualname__, tuple(
            (name, _canon_digest_value(getattr(value, name)))  # ALLOWED_REFLECT: hash declared dataclass fields, including slots.
            for name in sorted(f.name for f in fields(value))
        ))
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _canon_digest_value(v)) for k, v in value.items()))
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(_canon_digest_value(v) for v in value))
    if isinstance(value, (list, tuple)):
        return tuple(_canon_digest_value(v) for v in value)
    return value


_MAX_CATALOG_MEMO_ENTRIES = 128
_RANK_LABEL_METADATA_KEYS = frozenset({
    "ep_rank", "rank", "local_rank", "dp_rank", "tp_rank",
    "pp_rank", "replica", "die_id", "die_rank", "owner_rank",
})
_CATLASS_SPEC_META_KEYS = (
    "l1_tile_shape", "l0_tile_shape", "mutex_stages", "simt_thread_block_dim",
    "swizzle_offsets", "evg_tree", "enable_unit_flag", "l1_resident_slot_match",
)


def _norm_catalog_op(item: OpSpec) -> tuple[Any, ...]:
    meta = tuple(
        sorted(
            (k, _canon_digest_value(v))
            for k, v in item.metadata
            if k not in _RANK_LABEL_METADATA_KEYS
        )
    )
    return (
        item.op_id, item.family, item.recipe, item.stage, item.layer,
        item.dtype, item.local_shape, item.padded_shape, item.launch_shape,
        item.layout, item.flops, item.matrix_flops, item.vector_ops,
        item.hbm_bytes, item.mte2_bytes, item.mte3_bytes, item.link_bytes,
        item.source_boundary, meta,
    )


def _can_retag_problem_ids(problem: Any) -> bool:
    raw = (problem.a_id, problem.b_id, problem.c_id, problem.indices_id)
    distinct = tuple(x for x in raw if x)
    if len(set(distinct)) != len(distinct):
        return False
    return not any(x != y and y.startswith(x + ":") for x in distinct for y in distinct)


def _alloc_id_replacements(old_problem: Any, new_problem: Any) -> tuple[tuple[str, str], ...]:
    if old_problem is None or new_problem is None:
        return ()
    pairs = (
        (old_problem.a_id, new_problem.a_id),
        (old_problem.b_id, new_problem.b_id),
        (old_problem.c_id, new_problem.c_id),
        (old_problem.indices_id, new_problem.indices_id),
    )
    return tuple((src, dst) for src, dst in pairs if src and dst and src != dst)


def _remap_alloc_id(value: str, replacements: tuple[tuple[str, str], ...]) -> str:
    for src, dst in replacements:
        if value == src:
            return dst
        if value.startswith(src + ":"):
            return dst + value[len(src):]
    return value


def _retag_access_record(rec: Any, target_die: int, replacements: tuple[tuple[str, str], ...]) -> Any:
    if rec is None:
        return None
    pat = rec.pattern
    new_tensor = _remap_alloc_id(pat.tensor_id, replacements) if replacements else pat.tensor_id
    rkey = pat.reuse_key
    if rkey is not None:
        rk_backing = _remap_alloc_id(rkey.backing_allocation, replacements) if replacements else rkey.backing_allocation
        rk_stream = (
            _remap_alloc_id(rkey.reuse_stream, replacements)
            if (replacements and rkey.reuse_stream)
            else rkey.reuse_stream
        )
        rkey = replace(rkey, die=target_die, backing_allocation=rk_backing, reuse_stream=rk_stream)
    return replace(rec, pattern=replace(pat, die=target_die, tensor_id=new_tensor, reuse_key=rkey))


def _retag_summary_for_site(
    raw_summary: Any,
    op_ids: tuple[str, ...],
    *,
    die: int,
    replica: int,
    stage: int,
    is_dsl: bool,
    op_id: str,
    alloc_replacements: tuple[tuple[str, str], ...] = (),
) -> Any:
    """Stamp exact per-site ``(die, replica, pp_stage, region_id, alloc_ids)`` on a pure summary."""
    old_rid = raw_summary.region_id
    old_prefix = f"{old_rid}:"
    new_prefix = f"{op_id}:"

    def _retag_work(item: Any) -> Any:
        wid = item.work_id
        if old_rid != op_id and wid.startswith(old_prefix):
            wid = new_prefix + wid[len(old_prefix):]
        return replace(item, work_id=wid, die=die, replica=replica, pp_stage=stage)

    def _retag_obligations(items: tuple[Any, ...]) -> tuple[Any, ...]:
        if is_dsl:
            return tuple(
                replace(item, die=die, allocation_id=f"{op_id}:{item.allocation_id}")
                for item in items
            )
        if alloc_replacements:
            return tuple(
                replace(item, die=die, allocation_id=_remap_alloc_id(item.allocation_id, alloc_replacements))
                for item in items
            )
        return tuple(replace(item, die=die) for item in items)

    return replace(
        raw_summary,
        region_id=op_id,
        op_ids=op_ids,
        semantic_work=tuple(_retag_work(item) for item in raw_summary.semantic_work),
        read_obligations=_retag_obligations(raw_summary.read_obligations),
        write_obligations=_retag_obligations(raw_summary.write_obligations),
    )


def _retag_catalog_program_for_site(
    program: _PeriodicCatlassProgram | _StreamingCatlassProgram,
    target_die: int,
    raw_summary_for_site: FusedRegionSummary,
    *,
    new_problem: CatlassProblem | None = None,
    alloc_replacements: tuple[tuple[str, str], ...] = (),
) -> Any:
    """Clone a pure lowered ``with_context`` catalog program onto ``(target_die, new_problem)``."""
    same_rid = program.summary.region_id == raw_summary_for_site.region_id
    if program.die == target_die and not alloc_replacements and same_rid:
        return program
    if any(state is not None for state in (program.context, program.hbm_bus, program.initial_state, program.live_state)):
        return None
    eff_problem = new_problem if new_problem is not None else program.problem
    if isinstance(program, _PeriodicCatlassProgram):
        retagged_waves = tuple(
            tuple(
                replace(
                    cohort,
                    phases=tuple(
                        replace(
                            phase,
                            panels=tuple(
                                replace(
                                    panel,
                                    gm_a=_retag_access_record(panel.gm_a, target_die, alloc_replacements),
                                    scale_a=_retag_access_record(panel.scale_a, target_die, alloc_replacements),
                                    gm_b=_retag_access_record(panel.gm_b, target_die, alloc_replacements),
                                    scale_b=_retag_access_record(panel.scale_b, target_die, alloc_replacements),
                                )
                                for panel in phase.panels
                            ),
                        )
                        for phase in cohort.phases
                    ),
                    drain=_retag_access_record(cohort.drain, target_die, alloc_replacements),
                )
                for cohort in wave_cohorts
            )
            for wave_cohorts in program.waves
        )
        return replace(
            program, die=target_die, problem=eff_problem,
            waves=retagged_waves, summary=raw_summary_for_site,
        )
    return replace(program, die=target_die, problem=eff_problem, summary=raw_summary_for_site)


def _resolve_catalog_request(op: Any, template: Any, applied: AppliedPlan, atomic_entry: Any):
    if template and template.tier in {"K2", "K3"} and template.template_id.startswith(("catlass.", "dsl.")):
        return template.tier, template.template_id, template.params, (op,), False
    if op.family == "rewrite_fused" and dict(op.metadata).get("fusion_tier") == "K3_dsl_pipeline":
        edit = next(edit for edit in applied.plan.edits if op.op_id == f"rewrite:{edit.edit_id}")
        operation = edit.operation
        if (
            not isinstance(operation, FuseRegion)
            or len(operation.kernel_boundaries) != 1
            or any(ref.kind != "atom" for ref in operation.members)
        ):
            return None
        ids = {ref.id for ref in operation.members}
        members = tuple(member for member in atomic_entry.ops if member.op_id in ids)
        boundary, = operation.kernel_boundaries
        identifier = boundary.abi_id
        if identifier.startswith("dsl."):
            return "K3", identifier, boundary.params, members, False
        if any(decl["region_id"] == identifier for _, _, decl in _declared_regions(atomic_entry.ops)):
            return "K3", identifier, boundary.params, members, True
    return None


def _memoized_catalog_lowering(
    scenario: ResolvedScenario,
    atomic_entry: Any,
    op: Any,
    template: Any,
    applied: AppliedPlan,
    stream: Any,
    catalog_memo: dict[Any, Any],
    *,
    need_program: bool,
) -> tuple[Any, Any, Any, Any, tuple[int, int], int, Callable[..., Any], Any] | None:
    """Resolve one K2/K3 site via cross-layer/cross-replica memo with exact per-site retagging."""
    req = _resolve_catalog_request(op, template, applied, atomic_entry)
    if req is None:
        return None
    tier, tpl_id, params, members, is_explicit_region = req
    if is_explicit_region:
        bound = replay_catalog_binding(scenario, atomic_entry, op, template, applied, stream)
        if bound is None:
            return None
        recipe, summary = bound
        return ("explicit", recipe, summary, None, (0, 0), 0, lambda *a, **kw: None, None)
    path = _path(scenario, atomic_entry.replica, op.stage)
    limits = (path.aic_count, path.aiv_count)
    if stream is not None:
        owners = bind_stream_owners(stream, path)[dict(stream.assignments).get(op.op_id, MAIN_STREAM)]
        limits = (owners.aic_limit, owners.aiv_limit)
    die = _die(scenario, atomic_entry.replica, op.stage).rank

    problem = _matrix_problem(op, dict(op.metadata)) if (tier == "K2" and tpl_id.startswith("catlass.")) else None
    if problem is not None and _can_retag_problem_ids(problem):
        meta_dict = dict(op.metadata)
        catlass_opts = tuple((k, _canon_digest_value(meta_dict[k])) for k in _CATLASS_SPEC_META_KEYS if k in meta_dict)
        norm_problem = replace(problem, a_id="__a__", b_id="__b__", c_id="__c__", indices_id="__idx__")
        memo_key: tuple[Any, ...] = (
            "K2_norm", tpl_id, _canon_digest_value(params), _canon_digest_value(norm_problem),
            catlass_opts, _canon_digest_value(replace(path, ub_peer_edges=())), limits,
        )
    else:
        problem = None
        memo_key = (
            tier, tpl_id, _canon_digest_value(params),
            _norm_catalog_op(op),
            tuple(_norm_catalog_op(member) for member in members),
            _canon_digest_value(replace(path, ub_peer_edges=())), limits,
        )
    cached = catalog_memo.get(memo_key)
    if cached is None:
        lower = _catalog_lowerer(op, members, atomic_entry.ops, path, tier, tpl_id, params, limits)
        result = lower(path, die=die, region_id=op.op_id)
        if len(catalog_memo) >= _MAX_CATALOG_MEMO_ENTRIES:
            catalog_memo.pop(next(iter(catalog_memo)))
        catalog_memo[memo_key] = (lower, result, problem, op.op_id, die)
        src_problem, src_op_id, src_die = problem, op.op_id, die
        site_prog = result.program if need_program else None
    else:
        lower, result, src_problem, src_op_id, src_die = cached
        site_prog = None
    alloc_repls = _alloc_id_replacements(src_problem, problem) if (src_problem is not None and problem is not None) else ()
    is_dsl = isinstance(result.summary.spec, DslKernelSpec)
    if need_program and site_prog is None:
        if isinstance(result.program, (_PeriodicCatlassProgram, _StreamingCatlassProgram)):
            raw_for_site = _retag_summary_for_site(
                result.summary, (op.op_id,) if not is_dsl else result.summary.op_ids,
                die=die, replica=0, stage=0, is_dsl=False, op_id=op.op_id,
                alloc_replacements=alloc_repls,
            )
            site_prog = _retag_catalog_program_for_site(
                result.program, die, raw_for_site, new_problem=problem, alloc_replacements=alloc_repls,
            )
            if site_prog is None:
                local_lower = (
                    lower if not alloc_repls
                    else _catalog_lowerer(op, members, atomic_entry.ops, path, tier, tpl_id, params, limits)
                )
                site_prog = local_lower(path, die=die, region_id=op.op_id).program
        elif not alloc_repls and src_op_id == op.op_id and src_die == die or is_dsl:
            site_prog = result.program
        else:
            # Programs without ``with_context`` are lowered lazily per executing site
            # via ``site.lower(dp, context=context, die=site.die, region_id=site.op_id)``.
            site_prog = None
    op_ids = (
        dict(applied.absorbed_atoms)[op.op_id]
        if (template and op.family == "rewrite_fused")
        else tuple(member.op_id for member in members)
    )
    summary = _retag_summary_for_site(
        result.summary, op_ids, die=die, replica=atomic_entry.replica, stage=op.stage,
        is_dsl=is_dsl, op_id=op.op_id, alloc_replacements=alloc_repls,
    )
    site_lower = (
        lower if (not alloc_repls and src_op_id == op.op_id)
        else _catalog_lowerer(op, members, atomic_entry.ops, path, tier, tpl_id, params, limits)
    )
    return ("memo", site_prog, summary, path, limits, die, site_lower, result)
