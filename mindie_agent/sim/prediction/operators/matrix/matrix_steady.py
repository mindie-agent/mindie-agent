# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compact finite matrix pipelines with resource-coupled steady progress.

[Role] Compress regular K-panel recurrences without removing their overlap.
[Invariants] Retain selected mapping, physical work, owner placement and finite
  tile buffers. The nominal recurrence preserves refill/consumer slot limits.
  External contention uses fluid backpressure; output tiles are serialized per
  owner. This is an explicit approximation, not arbitrary discrete equivalence.
[Timeouts & Locks] Bounded scalar recurrence and O(active owners) Engine state.
[Side-Effect Policy] Submit to the shared Engine; no observations or I/O.
"""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import math
from typing import Literal

from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from .matrix_cycle import matrix_cycle
from .matrix_epilogue import MatrixEpilogue
from .matrix_mapping import (MappedMatmul, footprint, matrix_geometry,
                             physical_owner_rate, splitk_executable)
from .matrix_mapping_owners import (
    _FRACTAL_ROWS,
    matrix_kernel_floor_ms,
    matrix_kernel_setup_ms,
    primitive_l2_params,
    primitive_nd2nz_mte2_rate_bps_per_aic,
    primitive_wave_cold_hbm_per_owner_bps,
)
from .matrix import (
    directional_mte1_available, l2_hbm_read_scale, operand_transfer, plain_store_role,
    prepend_trans_quant_param_v2_prologue,
)
from mindie_agent.sim.prediction.ownership import read_role
from mindie_agent.sim.prediction.program import (KernelProgram, ParallelProgram, PipelineProgram,
                      PipelineTemplateProgram, Stage)

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
_OPS_TRANSFORMER_REV = "2d3f4f6db0231ac2e9e487cf62e94f6e173eb946"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        "cann/ops-transformer", _OPS_TRANSFORMER_REV,
        "mc2/3rd/mat_mul_v3/op_host/op_tiling/matmul_v3_base_tiling.cpp",
        "472db5c1bb12fd01289005f636dfa7b86cb0d49c9ce8ee77313fe8c430d618a0",
    ),
    SourceRef(
        "cann/ops-transformer", _OPS_TRANSFORMER_REV,
        "mc2/3rd/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_basic_streamk_tiling.cpp",
        "1a1ba337c283965aa9495220b1df8b868c082591768c4b82e6c1d251b2def497",
    ),
)

DEFAULT_SPLIT_K = 1
MS_PER_SECOND = 1000
FP32_BYTES = 4
#: Upstream CalL1Tiling maximum double-buffered L1 pipeline depth (4 slots).
L1_MAX_PIPELINE_SLOTS = 4


def _resolve_calibrated_hbm_cap(
    context, recipe, geometry, *, dram_rate, width, hbm_read_scale, compulsory_miss,
):
    """Per-owner cold-HBM cap from calibrated P01/P05 wave-summed supply."""
    names = context.resource_names
    if "hbm" not in names or hbm_read_scale <= 0.0:
        return {}
    if getattr(context, "primitive_table", None) is None:
        if geometry.nm == 1 and dram_rate is not None:
            return {names["hbm"]: dram_rate / (MS_PER_SECOND * max(1, int(context.core_count)))}
        return {}
    _, n, k = geometry.local_shape
    active_groups = max(1, sum(1 for r in geometry.group_rows if r > 0))
    cold_tiles = (
        max(1, int(geometry.nn) * active_groups)
        if compulsory_miss else max(1, int(geometry.tiles))
    )
    row_bytes = int(min(recipe.tile_n, n) * width)
    stride_bytes = int(n * width)
    is_grouped = geometry.groups > 1
    active_cold = max(1, min(int(context.core_count), cold_tiles))
    coalesced = is_grouped and active_cold >= max(1, int(geometry.nn))
    per_owner_bps = primitive_wave_cold_hbm_per_owner_bps(
        context, cold_tiles=cold_tiles, row_bytes=row_bytes,
        stride_bytes=stride_bytes, is_grouped=is_grouped,
        is_full_row_coalesced=coalesced, nn_tiles=int(geometry.nn),
        m_tiles=int(geometry.nm), panel_rows=max(1, int(k)),
        group_rows=geometry.group_rows, tile_m=int(recipe.tile_m),
        first_m_only=bool(compulsory_miss),
    )
    if per_owner_bps is None or per_owner_bps <= 0.0:
        if geometry.nm == 1 and dram_rate is not None:
            return {names["hbm"]: dram_rate / (MS_PER_SECOND * max(1, int(context.core_count)))}
        return {}
    return {names["hbm"]: per_owner_bps / MS_PER_SECOND}


def _grouped_owner_rectangles_annotated(group_rows, n, tm, tn, cores):
    """Group-major owner rectangles annotated with ``(a, b, is_first_m, group_rows)``."""
    owners = [[] for _ in range(int(cores))]
    index = 0
    for row in group_rows:
        row = int(row)
        for start in range(0, row, int(tm)):
            a = min(int(tm), row - start)
            first_m = start == 0
            for column in range(0, int(n), int(tn)):
                b = min(int(tn), int(n) - column)
                owners[index % int(cores)].append((a, b, first_m, row))
                index += 1
    return tuple(tuple(shapes) for shapes in owners)


def _wrap_output_allocations(program, context, core, recipe, output, epilogue):
    """Wrap an owner program with persistent output buffer allocations when declared."""
    alloc_fn = getattr(output, "allocations", None) if output is not None else None
    if not callable(alloc_fn):
        return program
    buffers = alloc_fn(context, core, (recipe.tile_m, recipe.tile_n), epilogue)
    if not buffers:
        return program
    return KernelProgram((
        Stage("reserve_output", acquire=buffers),
        Stage("body", after=("reserve_output",), program=program),
        Stage("release_output", after=("body",), free=buffers),
    ))


@lru_cache(maxsize=1024)
def _cycle(load, steps, count, slots, compute_slots, tail_load, tail_steps):
    return matrix_cycle(load, steps, count, slots, compute_slots,
                        tail_load_ms=tail_load, tail_micro_steps=tail_steps)


def _tightened_caps(caps, extra):
    """Add declared ceilings without ever loosening an existing pipeline cap."""
    if not extra:
        return dict(caps)
    combined = dict(caps)
    for key, value in extra.items():
        combined[key] = min(combined[key], value) if key in combined else value
    return combined


def _build_steady_panel(
    context, recipe, *, core, cores, a, b, kd, k, total_m, n, groups, inputs, weights,
    fraction, width, compulsory_miss, first_m, group_row_count, active_groups,
    hbm_read_scale, operand_read, load_stage_caps, directional_mte1, compute,
    names, pt, transfer,
):
    k_fraction = kd / k
    left = inputs * a / total_m * k_fraction
    right = weights * b / (n * groups) * k_fraction
    if compulsory_miss and first_m is not None:
        weight_reads = right if first_m else 0.0
    elif recipe.reuse_weights:
        if group_row_count is not None and group_row_count > 0:
            weight_reads = right * (a / group_row_count)
        else:
            weight_reads = weights * (active_groups / groups) * fraction * k_fraction
    else:
        weight_reads = right
    reads = (
        (inputs * fraction * k_fraction if recipe.reuse_inputs else left)
        + weight_reads
    ) * hbm_read_scale
    load = Stage("load", transfer(operand_read, left + right, hbm=reads),
                 placement=context.owned(core, cores, (operand_read,)),
                 caps=load_stage_caps)
    steps = []
    cube_key = names.get("cube")
    for mi in range(0, a, recipe.compute_m):
        for ni in range(0, b, recipe.compute_n):
            ai, bi = min(recipe.compute_m, a - mi), min(recipe.compute_n, b - ni)
            inner_a = max(left * ai / a, ai * kd * width)
            inner_b = max(right * bi / b, bi * kd * width)
            operand = Stage("operand", operand_transfer(
                context, inner_a, inner_b, directional=directional_mte1),
                            placement=context.owned(core, cores, ("mte1",)))
            mat_work = {
                key: value * ai * bi / (total_m * n) * k_fraction
                for key, value in compute.items()
            }
            mat_caps = {}
            if pt is not None and cube_key in mat_work and ai < _FRACTAL_ROWS:
                per_core_cube = physical_owner_rate(
                    context, cube_key, context.owned(core, cores, ("cube",)).get(cube_key))
                mat_caps[cube_key] = per_core_cube * (float(ai) / float(_FRACTAL_ROWS))
            matrix = Stage("matrix", mat_work,
                           placement=context.owned(core, cores, ("cube", "vector")),
                           caps=mat_caps)
            steps.append((operand, matrix))
    return load, tuple(steps)


def _append_tile_epilogue(
    stages, context, recipe, *, core, cores, a, b, total_m, n, groups, fraction,
    op, output, epilogue, scale_read, store_role, hbm_read_scale, names, buffers,
    transfer,
):
    predecessor = "matrix"
    if output is not None:
        # Source publication consists of ordinary work stages. Native
        # cross-core chunk overlap stays outside this serial tile model.
        publication = output.lower(
            context, core=core, rows=a, columns=b,
            buffer_shape=(recipe.tile_m, recipe.tile_n), epilogue=epilogue,
            reuse_inputs=recipe.reuse_inputs, reuse_weights=recipe.reuse_weights)
        stages.extend(replace(stage, after=stage.after or ("matrix",))
                      for stage in publication.stages)
        predecessor = publication.stages[-1].name
    elif epilogue.operations_per_output:
        copy, hbm = epilogue.scales(
            a, b, total_m, n, groups, reuse_inputs=recipe.reuse_inputs,
            reuse_weights=recipe.reuse_weights)
        stages.extend((
            Stage("scales", transfer(scale_read, copy, hbm=hbm * hbm_read_scale),
                  after=("matrix",),
                  placement=context.owned(core, cores, (scale_read,))),
            Stage("epilogue", {names["vector"]: epilogue.operations_per_output * a * b},
                  after=("scales",), placement=context.owned(core, cores, ("vector",))),
        ))
        predecessor = "epilogue"
    writes = op.mte3_bytes * fraction
    if output is None:
        stages.append(Stage("store", transfer(store_role, writes, hbm=writes),
                            after=(predecessor,),
                            placement=context.owned(core, cores, (store_role,))))
    if buffers:
        stages[-1] = replace(stages[-1], free=stages[-1].free + buffers)


def _effective_l1_slots(context, recipe, geometry, *, pt):
    """Resolve one L1 pipeline slot count shared by recurrence and Engine allocation."""
    eff_slots = recipe.slots
    if pt is not None:
        l1_cap = int((context.pool_capacities or {}).get("l1", 0))
        base_l1 = footprint(context, replace(recipe, slots=1), geometry=geometry).get("l1", 0.0)
        if l1_cap > 0 and base_l1 > 0.0:
            eff_slots = max(recipe.slots, min(L1_MAX_PIPELINE_SLOTS, int(l1_cap // base_l1)))
    tile_fp = footprint(context, replace(recipe, slots=eff_slots), geometry=geometry)
    return eff_slots, tile_fp


def _make_tile_builder(context, recipe, geometry, dram_rate, output, directional_mte1, duration):
    op, names = context.op, context.resource_names
    total_m, n, k = geometry.local_shape
    meta, cores = dict(op.metadata), context.core_count
    groups, m = geometry.groups, geometry.m_per_group
    nm, nn = geometry.nm, geometry.nn
    count, tail = divmod(k, recipe.tile_k)
    epilogue = MatrixEpilogue.from_op(op)
    inputs, weights = epilogue.operands(op)
    active_groups = sum(1 for r in geometry.group_rows if r > 0)
    hbm_read_scale = l2_hbm_read_scale(
        op, inputs=inputs, weight=weights, groups=groups,
        group_rows=geometry.group_rows, nn=nn, tile_m=recipe.tile_m,
        reuse_inputs=recipe.reuse_inputs, reuse_weights=recipe.reuse_weights,
        row_scale_bytes=epilogue.row_scale_bytes,
        column_scale_bytes=epilogue.column_scale_bytes,
    )
    width = dtype_bytes(meta.get("compute_format", op.dtype or "bf16"))
    pt = getattr(context, "primitive_table", None)
    l2_bytes, _ = primitive_l2_params(context)
    # Compulsory-miss placement: when B is reused across M-tiles, charge cold
    # HBM weight miss on the first M-tile (m_idx == 0) while subsequent M-tiles
    # hit L2. Total HBM bytes are identically conserved.
    compulsory_miss = (
        pt is not None and recipe.reuse_weights and hbm_read_scale > 0.0
        and (groups > 1 or (nm > 1 and (l2_bytes <= 0 or weights <= l2_bytes)))
    )
    single_m_hbm_cap = _resolve_calibrated_hbm_cap(
        context, recipe, geometry, dram_rate=dram_rate, width=width,
        hbm_read_scale=hbm_read_scale, compulsory_miss=compulsory_miss,
    )
    eff_slots, tile_fp = _effective_l1_slots(context, recipe, geometry, pt=pt)
    active_owners = max(1, min(int(cores), int(geometry.tiles)))
    weight_layout = str(meta.get("weight_layout", "ND"))
    operand_read = read_role(names)
    scale_read = read_role(names, aiv=0)
    store_role = plain_store_role(names, epilogue)
    excluded = {
        names["hbm"], names.get("mte1"), names.get("mte2"),
        names.get("mte3"), names.get(operand_read), names.get(scale_read),
    }
    if store_role == "fixpipe":
        excluded.add(names.get("fixpipe"))
    compute = {key: value for key, value in context.work.items() if key not in excluded}
    if epilogue.operations_per_output:
        compute.pop(names["vector"], None)

    def transfer(role, amount, *, hbm=None):
        result = {names[role]: amount} if role in names and amount else {}
        if hbm:
            result[names["hbm"]] = result.get(names["hbm"], 0) + hbm
        return result

    def build(core, index, shape=None):
        first_m = None
        group_row_count = None
        if shape is None:
            tile = index * cores + core
            m_idx = (tile // nn) % nm
            a = min(recipe.tile_m, m - m_idx * recipe.tile_m)
            b = min(recipe.tile_n, n - (tile % nn) * recipe.tile_n)
            first_m = m_idx == 0
            group_row_count = m
        elif len(shape) == 4:
            a, b, first_m, group_row_count = shape
        elif len(shape) == 3:
            a, b, first_m = shape
        else:
            a, b = shape
        fraction = a * b / (total_m * n)
        tile_mte2_cap = {}
        if pt is not None and operand_read in names:
            eff_m_tiles = (
                max(1, math.ceil(group_row_count / recipe.tile_m))
                if group_row_count else int(nm)
            )
            eff_bps = primitive_nd2nz_mte2_rate_bps_per_aic(
                context, active_owners,
                inputs * a / total_m, weights * b / (n * groups),
                weight_layout=weight_layout,
                row_bytes=int(min(b, n) * width),
                stride_bytes=int(n * width),
                m_tiles=eff_m_tiles,
            )
            if eff_bps is not None and eff_bps > 0.0:
                tile_mte2_cap = {names[operand_read]: eff_bps / MS_PER_SECOND}
        tile_load_caps = _tightened_caps(single_m_hbm_cap, tile_mte2_cap)
        load_stage_caps = tile_load_caps if pt is not None else {}

        def panel(kd):
            return _build_steady_panel(
                context, recipe, core=core, cores=cores, a=a, b=b, kd=kd, k=k,
                total_m=total_m, n=n, groups=groups, inputs=inputs, weights=weights,
                fraction=fraction, width=width, compulsory_miss=compulsory_miss,
                first_m=first_m, group_row_count=group_row_count,
                active_groups=active_groups, hbm_read_scale=hbm_read_scale,
                operand_read=operand_read, load_stage_caps=load_stage_caps,
                directional_mte1=directional_mte1, compute=compute, names=names,
                pt=pt, transfer=transfer,
            )

        full = panel(recipe.tile_k) if count else None
        ending = panel(tail) if tail else None
        first = full or ending
        last = ending or full
        load0 = first[0]
        final = last[1][-1][1]
        full_times = tuple((duration(o), duration(c)) for o, c in full[1]) if full else ()
        tail_times = tuple((duration(o), duration(c)) for o, c in ending[1]) if ending else None
        cycle = _cycle(duration(full[0]) if full else 0, full_times or tail_times, count,
                       eff_slots, recipe.compute_slots,
                       duration(ending[0]) if ending else None, tail_times)
        work, placement = {}, {}
        for multiplicity, part in ((count, full), (int(bool(tail)), ending)):
            if part is None:
                continue
            for stage in (part[0], *(stage for pair in part[1] for stage in pair)):
                for key, value in stage.work.items():
                    work[key] = work.get(key, 0) + multiplicity * value
                placement.update(stage.placement)
        for stage in (load0, final):
            for key, value in stage.work.items():
                work[key] -= value
        work = {key: max(0, value) for key, value in work.items() if value > 0}
        steady = Stage("steady", work, placement=placement, coupled=True, caps=load_stage_caps)
        span = max(duration(steady),
                   cycle.span_ms - duration(load0) - duration(final))
        buffers = tuple(context.allocate(f"tile{index}:{pool}", pool, amount, (core,))
                        for pool, amount in tile_fp.items()
                        if pool in context.pool_names and amount)
        stages = [
            Stage("load", load0.work, acquire=buffers, placement=load0.placement,
                  caps=load0.caps),
            Stage("steady", work, after=("load",), placement=placement, coupled=True,
                  caps=_tightened_caps(
                      {key: amount / span for key, amount in work.items()}
                      if span else {}, tile_load_caps)),
            Stage("matrix", final.work, after=("steady",), placement=final.placement,
                  caps=final.caps),
        ]
        _append_tile_epilogue(
            stages, context, recipe, core=core, cores=cores, a=a, b=b,
            total_m=total_m, n=n, groups=groups, fraction=fraction, op=op,
            output=output, epilogue=epilogue, scale_read=scale_read,
            store_role=store_role, hbm_read_scale=hbm_read_scale,
            names=names, buffers=buffers, transfer=transfer,
        )
        return (Stage("tile", program=KernelProgram(tuple(stages))),)

    return build, single_m_hbm_cap, compulsory_miss, epilogue, tile_fp


@dataclass(frozen=True)
class SteadyMatmul(MappedMatmul):
    """Keep exact nominal K-loop dependencies and a compact contended body."""

    traffic_rewrite_capable: bool = True
    compact_output_tiles: bool = True
    #: Eligible one-tile owners reuse the finite template path.  Multi-tile
    #: owner_run stays its existing real KernelProgram branch.
    template_execution: bool = True
    #: Combine symmetric owners (identical tile count and shape sequence) into
    #: one cohort program: summed work/caps and the union of their units.  The
    #: Engine divides a placement over its units, so the cohort's per-unit
    #: demand, completion time and allocation accounting are the per-owner
    #: values; only task count falls.  ``False`` keeps the detailed per-owner
    #: programs, including asymmetric external contention between owners.
    owner_cohorts: bool = True

    def _build_owner_run(self, core, tiles, source_shapes, *, cores, m, n, nm, nn, recipe, build, duration, single_m_hbm_cap, compulsory_miss=False, continuous_tiles=False):
        tile_order = []
        built_by_shape = {}
        for index in range(tiles):
            if source_shapes is None:
                tile = index * cores + core
                m_idx = (tile // nn) % nm
                a = min(recipe.tile_m, m - m_idx * recipe.tile_m)
                b = min(recipe.tile_n, n - (tile % nn) * recipe.tile_n)
                shape = (a, b, m_idx == 0, m) if compulsory_miss else (a, b, m_idx == 0, m)
            else:
                shape = next(source_shapes)
            tile_order.append(shape)
            if shape not in built_by_shape:
                stages = build(core, index, shape)[0].program.stages
                if any(stage.program is not None for stage in stages):
                    return None
                built_by_shape[shape] = stages
        first = built_by_shape[tile_order[0]]
        last = built_by_shape[tile_order[-1]]
        work, placement = {}, {}
        if continuous_tiles:
            # 2-stage flow-shop recurrence over tile order: K-body of tile t+1
            # overlaps store of tile t while preserving every stage's own caps
            # (including 16-row Cube ceilings) and charging store exactly once.
            body_end = 0.0
            store_end = 0.0
            shape_timing = {}
            for shape, stages in built_by_shape.items():
                body_ms = sum(duration(stage) for stage in stages[:-1])
                store_ms = duration(stages[-1])
                shape_timing[shape] = (body_ms, store_ms)
            for shape in tile_order:
                stages = built_by_shape[shape]
                body_ms, store_ms = shape_timing[shape]
                body_end += body_ms
                store_end = max(body_end, store_end) + store_ms
                for stage in stages:
                    for key, value in stage.work.items():
                        work[key] = work.get(key, 0.0) + value
                    placement.update(stage.placement)
            total_span = store_end
        else:
            total_span = 0.0
            for shape in tile_order:
                for stage in built_by_shape[shape]:
                    total_span += duration(stage)
                    for key, value in stage.work.items():
                        work[key] = work.get(key, 0.0) + value
                    placement.update(stage.placement)
        load, store = first[0], last[-1]
        for stage in (load, store):
            total_span -= duration(stage)
            for key, value in stage.work.items():
                work[key] -= value
        body_span = max(0.0, total_span)
        work = {key: value for key, value in work.items() if value > 0}
        caps = _tightened_caps(
            {key: value / body_span for key, value in work.items()} if body_span > 0 else {},
            single_m_hbm_cap)
        return KernelProgram((
            Stage("load", load.work, acquire=load.acquire, placement=load.placement,
                  caps=load.caps),
            Stage("owner_run", work, after=("load",), placement=placement,
                  coupled=True, caps=caps),
            Stage("store", store.work, after=("owner_run",), free=load.acquire,
                  placement=store.placement, caps=store.caps),
        ))

    def lower(self, context, *, mapping=None, owner_tiles=None, group_rows=None,
              output=None, directional_mte1=None):
        from .matrix_mapping import freeze_owner_tiles, owner_records
        pt = getattr(context, "primitive_table", None)
        if directional_mte1 is None:
            directional_mte1 = pt is not None and directional_mte1_available(context)
        owner_tiles = (freeze_owner_tiles(owner_tiles)
                       if owner_tiles is not None else None)
        include_record = context.record_mapping is not None
        if mapping is None:
            recipe, record = self.select(context,
                                         include_record=include_record,
                                         group_rows=group_rows)
        else:
            recipe = mapping
            record = ({
                "basis": "declared_source_owner_mapping", "selected": asdict(mapping),
                "shape": list(context.op.local_shape[-3:]),
            } if include_record else None)
        if group_rows is not None and len(context.op.local_shape) >= 3:
            annotated = _grouped_owner_rectangles_annotated(
                group_rows, context.op.local_shape[-2], recipe.tile_m,
                recipe.tile_n, context.core_count)
            nonempty_annotated = tuple(shapes for shapes in annotated if shapes)
            plain_grouped = freeze_owner_tiles(tuple(
                (len(shapes), tuple((a, b) for a, b, _, _ in shapes))
                for shapes in nonempty_annotated
            ))
            if owner_tiles is None:
                sources = list(nonempty_annotated)
                explicit = owner_records(plain_grouped)
            elif owner_tiles == plain_grouped:
                sources = list(nonempty_annotated)
                explicit = owner_records(owner_tiles)
            else:
                sources = [tuple(tiles) for _, tiles in owner_tiles]
                explicit = owner_records(owner_tiles)
        elif owner_tiles is not None:
            sources = [tuple(tiles) for _, tiles in owner_tiles]
            explicit = owner_records(owner_tiles)
        else:
            sources = None
            explicit = None
        geometry = matrix_geometry(
            context, recipe, owners=explicit, group_rows=group_rows)
        if include_record:
            record.update({
                "execution_abstraction": "closed_form_k_pipeline",
                "overlap": "finite_K_micro_recurrence; inter_output_tiles_serial_per_owner",
                "contention": "dominant_resource_fair_coupled_fluid_progress",
                "buffer_model": "finite_selected_tile_reservation",
                "output_tile_execution": ("coupled_owner_run" if self.compact_output_tiles
                                          else "individual_serial_tiles"),
                "geometry": geometry.to_dict(),
            })
        dram_rate = context.service_rate("mte2_aic_dram")
        if (getattr(recipe, "k_splits", DEFAULT_SPLIT_K) > DEFAULT_SPLIT_K
                and output is None and splitk_executable(context, recipe)):
            if include_record:
                record.update({
                    "execution_abstraction": "finite_split_k",
                    "split_k": recipe.k_splits,
                    "partial_policy": "explicit_gm_fp32_partials_then_vector_merge",
                })
            from .matrix_splitk import splitk_program
            program = splitk_program(context, recipe.k_splits, recipe=recipe,
                                     geometry=geometry, record=record)
            if include_record:
                context.record_mapping(record)
            return program
        if include_record:
            context.record_mapping(record)
        declared_groups = int(dict(context.op.metadata).get("declared_group_count", 1) or 1)
        total_setup_ms = float(context.setup_ms or 0.0) + matrix_kernel_setup_ms(
            context, is_streamk=False, declared_groups=declared_groups)
        eff_min_ms = max(float(context.minimum_ms or 0.0), matrix_kernel_floor_ms(context))
        total_m, n, _ = geometry.local_shape
        if not total_m:
            return KernelProgram((Stage("setup", latency=total_setup_ms),),
                                 minimum_ms=eff_min_ms)
        cores, m = context.core_count, geometry.m_per_group
        nm, nn = geometry.nm, geometry.nn

        def duration(stage):
            return max((amount / min(stage.caps.get(key, math.inf),
                        physical_owner_rate(
                            context, key, stage.placement.get(key)))
                        for key, amount in stage.work.items()), default=0)

        build, single_m_hbm_cap, compulsory_miss, epilogue, tile_fp = _make_tile_builder(
            context, recipe, geometry, dram_rate, output, directional_mte1, duration,
        )
        l0c_cap = float((context.pool_capacities or {}).get("l0c", 0) or 0)
        tile_l0c = float(tile_fp.get("l0c", 0.0) or 0.0)
        l0c_double_buffered = (
            l0c_cap <= 0.0 or tile_l0c <= 0.0 or (2.0 * tile_l0c <= l0c_cap)
        )
        continuous_tiles = (
            pt is not None and output is None
            and not epilogue.operations_per_output
            and l0c_double_buffered
        )

        def owner_run(core, tiles, source_shapes=None):
            return self._build_owner_run(
                core, tiles, source_shapes, cores=cores, m=m, n=n, nm=nm, nn=nn,
                recipe=recipe, build=build, duration=duration,
                single_m_hbm_cap=single_m_hbm_cap,
                compulsory_miss=compulsory_miss,
                continuous_tiles=continuous_tiles)

        owners = []
        counts = (tuple(record[0] for record in geometry.owners)
                  if sources is None else tuple(len(shapes) for shapes in sources))
        if self.owner_cohorts:
            owners = self._cohort_owner_programs(
                context, recipe, geometry, sources, counts, build, owner_run,
                compulsory_miss=compulsory_miss, output=output, epilogue=epilogue,
            )
        else:
            for core, tiles in enumerate(counts):
                if not tiles:
                    continue
                compacted = None
                if self.compact_output_tiles and tiles > 1:
                    source = None if sources is None else iter(sources[core])
                    compacted = owner_run(core, tiles, source)
                if compacted is not None:
                    prog = compacted
                elif sources is None:
                    prog = PipelineProgram(
                        tiles, 1, lambda index, core=core: build(core, index, None),
                        homogeneous=True)
                else:
                    seq = tuple(sources[core])
                    prog = PipelineProgram(
                        tiles, 1, lambda index, core=core, seq=seq:
                        build(core, index, seq[index]), homogeneous=True)
                if self.template_execution and isinstance(prog, PipelineProgram) and prog.count == 1:
                    prog = PipelineTemplateProgram(prog.template(
                        owner=core, panels_per_output=1))
                owners.append(_wrap_output_allocations(
                    prog, context, core, recipe, output, epilogue))
        stages = (
            (Stage("setup", latency=total_setup_ms),
             Stage("owners", after=("setup",), program=ParallelProgram(tuple(owners))))
            if total_setup_ms
            else (Stage("owners", program=ParallelProgram(tuple(owners))),)
        )
        return KernelProgram(
            prepend_trans_quant_param_v2_prologue(stages, context),
            minimum_ms=eff_min_ms,
        )

    def _cohort_owner_programs(self, context, recipe, geometry, sources, counts, build, owner_run, *, compulsory_miss=False, output=None, epilogue=None):
        _, n, _ = geometry.local_shape
        cores, m = context.core_count, geometry.m_per_group
        nm, nn = geometry.nm, geometry.nn
        owners = []
        from mindie_agent.sim.prediction.ownership import unit_group
        from mindie_agent.sim.prediction.program import merge_programs
        #: Resource name -> owned-unit count, derived from the same
        #: declaration ``RecipeContext.owned`` consumes.
        name_units = {}
        for role, name in context.resource_names.items():
            name_units[name] = context.resource_units.get(
                role, context.core_count)

        def shapes_for(core, tiles):
            if sources is not None:
                return tuple(sources[core])
            result = []
            for index in range(tiles):
                tile = index * cores + core
                m_idx = (tile // nn) % nm
                a = min(recipe.tile_m, m - m_idx * recipe.tile_m)
                b = min(recipe.tile_n, n - (tile % nn) * recipe.tile_n)
                result.append((a, b, m_idx == 0, m))
            return tuple(result)

        def make(core, tiles, shapes):
            prog = None
            if self.compact_output_tiles and tiles > 1:
                prog = owner_run(core, tiles, iter(shapes))
            if prog is None:
                if self.template_execution and tiles == 1:
                    prog = build(core, 0, shapes[0])[0].program
                else:
                    prog = PipelineProgram(
                        tiles, 1, lambda index, core=core, shapes=shapes:
                        build(core, index, shapes[index]), homogeneous=True)
            return _wrap_output_allocations(prog, context, core, recipe, output, epilogue)

        def clone_stage(stage, core, reference):
            placement = {}
            for name, units in stage.placement.items():
                declared = name_units.get(name)
                if declared is None:
                    return None
                if reference is not None and unit_group(reference, cores, declared) != units:
                    return None
                placement[name] = unit_group(core, cores, declared)
            for item in (*stage.acquire, *stage.free):
                if len(item.units) != 1:
                    return None
            acquire = tuple(replace(item, units=(core,)) for item in stage.acquire)
            free = tuple(replace(item, units=(core,)) for item in stage.free)
            nested = None
            if stage.program is not None:
                nested = clone_program(stage.program, core, reference)
                if nested is None:
                    return None
            return replace(stage, placement=placement, acquire=acquire,
                           free=free, program=nested)

        def clone_program(program, core, reference=None):
            if isinstance(program, KernelProgram):
                stages = tuple(clone_stage(stage, core, reference)
                               for stage in program.stages)
                if any(stage is None for stage in stages):
                    return None
                return replace(program, stages=stages)
            if isinstance(program, PipelineTemplateProgram):
                template = program.template
                phases = []
                for phase in template.phases:
                    stages = tuple(clone_stage(stage, core, reference)
                                   for stage in phase.stages)
                    if any(stage is None for stage in stages):
                        return None
                    phases.append(replace(phase, stages=stages))
                return PipelineTemplateProgram(
                    replace(template, phases=tuple(phases)))
            return None

        grouped: dict[tuple, list[int]] = {}
        for core, tiles in enumerate(counts):
            if not tiles:
                continue
            grouped.setdefault((tiles, shapes_for(core, tiles)),
                               []).append(core)
        for (tiles, shapes), members in grouped.items():
            if len(members) == 1:
                owners.append(make(members[0], tiles, shapes))
                continue
            # One real lowering per symmetric cohort: identical tile count
            # and per-index shape sequence means identical work, caps and
            # allocation sizes; only the owned units differ.
            representative = make(members[0], tiles, shapes)
            clones = [representative]
            for core in members[1:]:
                clone = clone_program(representative, core, reference=members[0])
                if clone is None:
                    break
                clones.append(clone)
            merged = None
            if len(clones) == len(members):
                merged = merge_programs(
                    clones, scale_coupled_cohort=(tiles > 1))
            if merged is not None:
                owners.append(merged)
            else:
                owners.extend(make(core, tiles, shapes) for core in members)
        return owners
