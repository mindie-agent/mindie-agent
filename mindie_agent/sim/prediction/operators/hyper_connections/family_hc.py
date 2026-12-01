# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source-selected hyper-connection work on the common resource engine.

[Role] Price the inspected M/K-split HcPre and D-split HcPost implementations.
[Invariants] Gram diagonal and projection share one loaded X operand. Global
  cast/partial workspaces retain HBM service; no unproved L2 hit is assumed.
  Source choice is explicit and never inferred from a captured duration.
[Timeouts & Locks] Finite arithmetic and bounded per-owner pipelines; no I/O.
[Side-Effect Policy] Returns plans only; no observations or device contexts.
"""
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

from mindie_agent.sim.prediction.mechanism import OperatorPlan, Work
from mindie_agent.sim.prediction.ownership import read_role, unit_group
from mindie_agent.sim.prediction.program import KernelProgram, ParallelProgram, PipelineProgram, Stage
from .common import ARCH22, FP32_BYTES, MHC_COEFFICIENT_SCALARS, VLLM_REVISION

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
ALLOWED_ARCHS: frozenset[str] = frozenset({str(ARCH22)})
SOURCE_REFS: tuple[SourceRef, ...] = (
    SourceRef(
        "vllm-project/vllm-ascend",
        VLLM_REVISION,
        "csrc/moe/hc_pre/op_host/hc_pre_tiling.cpp",
        "29bd7606b274d6a9289ce02b6e6cc03ff947c3a163850263cfea622b53b5d26c",
    ),
    SourceRef(
        "vllm-project/vllm-ascend",
        VLLM_REVISION,
        "csrc/moe/hc_post/op_kernel/hc_post.cpp",
        "c735e1e4534bc2d701fbd06636e42082567c81ea3f0ed24e4e10b9a71867eda4",
    ),
)


PRE_PROFILE = "hc_pre_m_k_split_175ef4d4"
POST_PROFILE = "hc_post_d_split_175ef4d4"
_PRE_STREAMS = 4
_PRE_GRAM_VALUES = _PRE_STREAMS * _PRE_STREAMS
_PRE_MIXED_VALUES = 2 * _PRE_STREAMS + _PRE_GRAM_VALUES
_PRE_K_ALIGNMENT = 32
_PRE_CUBE_M_ALIGNMENT = 16
_PRE_M_TILE_ROWS = 256
_PRE_K_SPLIT_ALIGNMENT = 256
_PRE_RMS_INVERSE_OPS = 4
_PRE_AFFINE_OPS_PER_COEFF = 3
_PRE_GATE_OPS_PER_COEFF = 5
_PRE_SINKHORN_OPS_PER_ENTRY = 4
_POST_D_TILE = 2048
_POST_COEFFICIENT_ALIGNMENT_BYTES = 32
_POST_SCRATCH_ELEMS = 64
_POST_HIDDEN_ALIGNMENT = 64
_POST_MAX_STREAMS = 8
_MS_PER_SECOND = 1000.0
_NS_PER_MS = 1_000_000.0
SOURCE_REVISION = "175ef4d49c2072f9233619636f0309f4f88b4e2c"
SOURCE = {
    "revision": SOURCE_REVISION,
    "pre_cube": {
        "path": "csrc/moe/hc_pre/op_kernel/hc_pre_cube_compute.h",
        "sha256": "9056b512f88569025bd3cec598a66d5461b5fd4c14bf6a7eb6c963ff6537ed69",
        "lines": "234-251,267-341,418-478",
    },
    "pre_tiling": {
        "path": "csrc/moe/hc_pre/op_host/hc_pre_tiling.cpp",
        "sha256": "25bde622e9b6cc0635f0bd5802ad77868f3a69d54c9b0d29bedfb0aa7fb7d35b",
        "lines": "48-52,146-149,290-319",
    },
    "pre_owners": {
        "path": "csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h",
        "sha256": "f14eeb0888a27f80a17708fd6f5e57ec0a217176cfe97da512b6bac7218e7fac",
        "lines": "82-99,105-108,135-140,148-164",
    },
    "post": {
        "path": "csrc/moe/hc_post/op_kernel/hc_post_d_split.h",
        "sha256": "9b7a4a6e1d0fde01632813589566f173ac6561522d0c0cf62463589004f2d58a",
        "lines": "139-158,299-396",
    },
}


def _ceil(value, divisor):
    return (value + divisor - 1) // divisor


def _align(value, multiple):
    return _ceil(value, multiple) * multiple


def _primitive_p50(context, primitive_id: str, metric: str) -> float | None:
    """Read a calibrated primitive p50 scalar from ``context.primitive_table``."""
    table = getattr(context, "primitive_table", None)
    if table is None or primitive_id not in getattr(table, "primitives", ()):
        return None
    band = table.cell(primitive_id).metrics.get(metric)
    if band is None or band.p50 is None or float(band.p50) <= 0.0:
        return None
    return float(band.p50)


def _hc_dispatch_ms(
    context,
    *,
    mixed: bool,
    aiv_owners: int,
    aic_owners: int = 0,
) -> float:
    """Calibrated P15 RTS/STARS first-issue + P13 multi-core barrier latency (ms)."""
    issue_ns = (
        _primitive_p50(context, "P15_rts_stars", "aic_first_issue_ns")
        if mixed
        else None
    )
    if issue_ns is None:
        issue_ns = _primitive_p50(context, "P15_rts_stars", "aiv_first_issue_ns") or 0.0
    aiv_barrier_ns = (
        (_primitive_p50(context, "P13_crosscore_sync", "mode0_aiv_barrier_ns") or 0.0)
        if aiv_owners > 1
        else 0.0
    )
    aic_barrier_ns = (
        (_primitive_p50(context, "P13_crosscore_sync", "mode0_aic_barrier_ns") or 0.0)
        if mixed and aic_owners > 1
        else 0.0
    )
    return (issue_ns + aiv_barrier_ns + aic_barrier_ns) / _NS_PER_MS


def mhc_sigmoid_stage_caps(context, *, owner_count: int) -> dict[str, float]:
    """Calibrated P01 RW1:1 + P04 MTE3 + P08 SFU caps for mHC sigmoid collapse kernels."""
    return _hc_stage_caps(
        context,
        owner_count=owner_count,
        hbm_metric="hbm_rw11_bytes_per_s",
        mte3=True,
        vec_mode="sfu",
    )


def _hc_stage_caps(
    context,
    *,
    owner_count: int,
    hbm_metric: str | None = None,
    mte3: bool = False,
    vec_mode: str | None = None,
) -> dict[str, float]:
    """Build calibrated P01/P04/P07/P08 service caps bounded by engine peak rates."""
    caps: dict[str, float] = {}
    owners = max(1, int(owner_count))
    if hbm_metric is not None and "hbm" in context.resource_names:
        hbm_rate = _primitive_p50(context, "P01_datacopy", hbm_metric)
        if hbm_rate is not None:
            rname = context.resource_names["hbm"]
            if rname in context.rates:
                caps[rname] = min(hbm_rate / _MS_PER_SECOND, context.rates[rname])
    if mte3 and "mte3" in context.resource_names:
        mte3_per_aiv = _primitive_p50(context, "P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
        if mte3_per_aiv is not None:
            rname = context.resource_names["mte3"]
            if rname in context.rates:
                total_units = max(1, int(context.resource_units.get("mte3", context.core_count)))
                peak_share = context.rates[rname] * float(owners) / float(total_units)
                caps[rname] = min((mte3_per_aiv * float(owners)) / _MS_PER_SECOND, peak_share)
    if vec_mode is not None and "vector" in context.resource_names:
        if vec_mode == "sfu":
            vec_per_aiv = _primitive_p50(context, "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv")
        else:
            vec_per_aiv = _primitive_p50(context, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
        if vec_per_aiv is not None:
            rname = context.resource_names["vector"]
            if rname in context.rates:
                total_units = max(1, int(context.resource_units.get("vector", context.core_count)))
                peak_share = context.rates[rname] * float(owners) / float(total_units)
                caps[rname] = min((vec_per_aiv * float(owners)) / _MS_PER_SECOND, peak_share)
    return caps


def _pre_coefficient_parts(view, g, *, rows, owners, read_role):
    """Split coefficient work into ALU/load affine phase and P08-SFU gate+Sinkhorn phase."""
    hc = view["hc"]
    reductions = rows * (g.k_partitions - 1) * (g.mixed + _PRE_GRAM_VALUES)
    inverse_affine = reductions + rows * (_PRE_RMS_INVERSE_OPS + _PRE_AFFINE_OPS_PER_COEFF * g.mixed)
    pre_post_gate = rows * 2 * hc * _PRE_GATE_OPS_PER_COEFF
    sinkhorn = rows * (_PRE_SINKHORN_OPS_PER_ENTRY * hc * hc * (view["sinkhorn_iters"] + 1) - 2 * hc)
    partials = rows * g.k_partitions * (g.mixed + _PRE_GRAM_VALUES) * FP32_BYTES
    affine = _memory(
        read=owners * g.mixed * FP32_BYTES + partials + rows * MHC_COEFFICIENT_SCALARS * FP32_BYTES,
        vector=inverse_affine,
        read_role=read_role,
    )
    sfu_gate_sinkhorn = _memory(vector=pre_post_gate + sinkhorn)
    return affine, sfu_gate_sinkhorn


def _memory(*, read=0, write=0, vector=0, matrix=None, read_role="mte2",
            write_role="mte3"):
    resources = {}
    if read:
        resources[read_role] = read
    if write:
        resources[write_role] = write
    if vector:
        resources["vector"] = vector
    if read + write:
        resources["hbm"] = read + write
    return Work(dict(matrix or {}), resources)


def _source_read_role(geometry, *, vector):
    """Resolve the declared private read pipe; generic-only devices stay usable."""
    try:
        return read_role(geometry.resource_units, aiv=0 if vector else None)
    except ValueError as exc:
        raise ModelingError(str(exc)) from exc


def _sum(items):
    result = Work()
    for item in items:
        result += item
    return result


def _view(op):
    view = dict(op.metadata)["fusion_tensor_view"]
    if (view["dtype"] not in {"bf16", "fp16", "fp32"}
            or min(view["tokens"], view["hidden"], view["hc"]) < 1):
        raise ModelingError("hc_source_tensor_domain_not_supported")
    return view


@dataclass(frozen=True)
class PreGeometry:
    rows: int
    width: int
    mixed: int
    m_partitions: int
    k_partitions: int
    m_tile_count: int
    padded_rows: int
    m_tile: int
    cast_ring_bytes: int
    aiv_units: int
    row_former: int
    owner_count: int
    m_span: int
    k_span: int


def _pre_owner_groups(rows, aiv):
    """Host ceil-division row ownership, grouped by equal tail row counts."""
    row_former = _ceil(rows, aiv)
    owner_count = _ceil(rows, row_former)
    tail = rows - (owner_count - 1) * row_former
    if owner_count == 1 or tail == row_former:
        return row_former, owner_count, ((row_former, tuple(range(owner_count))),)
    return row_former, owner_count, (
        (row_former, tuple(range(owner_count - 1))),
        (tail, (owner_count - 1,)),
    )


def _require_arch22(geometry, profile: str) -> None:
    dp_arch = getattr(getattr(geometry, "datapath", None), "compute_arch", None)
    compute_arch = dp_arch or getattr(geometry, "compute_arch", None)
    arch_id = str(
        getattr(compute_arch, "arch_id", "")
        or getattr(compute_arch, "preset", "")
        or ""
    ).strip().lower()
    if arch_id and arch_id not in ALLOWED_ARCHS:
        raise ModelingError(f"{profile}_requires_arch22:{arch_id}")


def pre_geometry(view, geometry):
    """The source fixes N=24 and uses 256-row / 256-K-aligned partitions."""
    _require_arch22(geometry, PRE_PROFILE)
    rows, width = view["tokens"], view["hc"] * view["hidden"]
    if view["dtype"] != "bf16" or view["hc"] != _PRE_STREAMS or width % _PRE_K_ALIGNMENT:
        raise ModelingError("hc_pre_source_requires_bf16_hc4_and_k_multiple32")
    cores = geometry.compute_units
    aiv = geometry.resource_units.get("vector", cores)
    row_former, owner_count, _ = _pre_owner_groups(rows, aiv)
    m_partitions = min(cores, _ceil(rows, _PRE_M_TILE_ROWS))
    m_span = _align(_ceil(rows, m_partitions), _PRE_CUBE_M_ALIGNMENT)
    k_span = _align(_ceil(width, cores // m_partitions), _PRE_K_SPLIT_ALIGNMENT)
    k_partitions = _ceil(width, k_span)
    row_spans = [min(m_span, rows - index * m_span)
                 for index in range(m_partitions) if index * m_span < rows]
    return PreGeometry(
        rows, width, _PRE_MIXED_VALUES, len(row_spans), k_partitions,
        sum(_ceil(span, _PRE_M_TILE_ROWS) for span in row_spans),
        sum(_align(span, _PRE_CUBE_M_ALIGNMENT) for span in row_spans),
        min(_PRE_M_TILE_ROWS, m_span), cores * 2 * min(_PRE_M_TILE_ROWS, m_span) * 1024 * FP32_BYTES,
        aiv, row_former, owner_count, m_span, k_span,
    )


def _pre_mix_work(view, g, *, rows, read_role):
    hc, item_bytes = view["hc"], dtype_bytes(view["dtype"])
    mix = rows * view["hidden"] * (2 * hc - 1)
    if item_bytes < FP32_BYTES:
        mix += rows * view["hidden"] * (hc + 1)
    return _memory(
        read=rows * g.width * item_bytes,
        write=rows * view["hidden"] * item_bytes + rows * (hc + hc * hc) * FP32_BYTES,
        vector=mix,
        read_role=read_role,
    )


def pre_phase_work(view, geometry):
    """Logical transferred payloads; workspace row strides are not payload."""
    g = pre_geometry(view, geometry)
    rows, width, hc = g.rows, g.width, view["hc"]
    item_bytes = dtype_bytes(view["dtype"])
    vector_read = _source_read_role(geometry, vector=True)
    projection_read = _source_read_role(geometry, vector=False)
    projection_bytes = rows * g.k_partitions * g.mixed * FP32_BYTES
    gram_bytes = rows * g.k_partitions * _PRE_GRAM_VALUES * FP32_BYTES
    # MmadA2 computes each 16x16 Gram block, including off-diagonal products.
    # MmadAB reuses that same L1 X. MmadAB enables HF32; MmadA2 does not.
    matrix = {
        "hf32": 2 * g.padded_rows * width * g.mixed,
        "fp32": 2 * g.padded_rows * width * _PRE_GRAM_VALUES,
    }
    # Part2 host ceil division owns rowFormer rows per used AIV; a tail owner
    # owns fewer. Parameter/base reads are per owner, not per token.
    affine, gate = _pre_coefficient_parts(
        view, g, rows=rows, owners=g.owner_count, read_role=vector_read)
    coefficient = affine + gate
    mix = _pre_mix_work(view, g, rows=rows, read_role=vector_read)
    return {
        "cast": _memory(
            read=rows * width * item_bytes, write=rows * width * FP32_BYTES,
            vector=rows * width if item_bytes < FP32_BYTES else 0,
            read_role=vector_read),
        "projection_and_gram": _memory(
            read=rows * width * FP32_BYTES + g.m_tile_count * width * g.mixed * FP32_BYTES,
            write=projection_bytes + gram_bytes, matrix=matrix,
            read_role=projection_read, write_role="fixpipe"),
        "coefficients": coefficient,
        "mix_and_outputs": mix,
    }


def _owner_placement(context, owners, roles, *, domain=None):
    """Map source row owners to their own physical units, never an aggregate."""
    if domain is None:
        domain = context.resource_units.get("vector", context.core_count)
    placement = {}
    for role in roles:
        resource = context.physical_role(role)
        name = context.resource_names.get(resource)
        if name is None:
            raise ModelingError(f"hc_source_requires_read_service:{role}")
        units = context.resource_units.get(resource, context.core_count)
        assigned = set()
        for owner in owners:
            assigned.update(unit_group(owner, domain, units))
        placement.setdefault(name, set()).update(assigned)
    return {name: tuple(sorted(units)) for name, units in placement.items()}


def _owner_groups(context, groups, roles, domain, *, pools=()):
    """Collapse equal owners only when their physical partitions are disjoint."""
    shared = any(context.resource_units.get(context.physical_role(role),
                                             context.core_count) < domain
                 for role in roles)
    shared |= any(context.pool_units.get(pool, domain) < domain for pool in pools)
    if not shared:
        return groups
    return tuple((rows, (owner,)) for rows, owners in groups for owner in owners)


def _pre_stage1_owners(view, geometry):
    """AIC M/K partitions, with paired AIVs splitting each M panel's rows."""
    g = pre_geometry(view, geometry)
    if g.aiv_units != 2 * geometry.compute_units:
        raise ModelingError("hc_pre_source_requires_two_aiv_per_aic")
    vector_read = _source_read_role(geometry, vector=True)
    cube_read = _source_read_role(geometry, vector=False)
    cast, projection = [], []
    for m in range(g.m_partitions):
        rows = min(g.m_span, g.rows - m * g.m_span)
        full, tail = divmod(rows, g.m_tile)
        row_counts = (full * _ceil(g.m_tile, 2) + _ceil(tail, 2),
                      full * (g.m_tile // 2) + tail // 2)
        for k in range(g.k_partitions):
            width = min(g.k_span, g.width - k * g.k_span)
            owner = m * g.k_partitions + k
            for subcore, count in enumerate(row_counts):
                if count:
                    elements = count * width
                    cast.append((2 * owner + subcore, _memory(
                        read=2 * elements, write=FP32_BYTES * elements,
                        vector=elements, read_role=vector_read)))
            projection.append((owner, _memory(
                read=(rows * width * FP32_BYTES
                      + _ceil(rows, _PRE_M_TILE_ROWS) * width * _PRE_MIXED_VALUES * FP32_BYTES),
                write=rows * (_PRE_MIXED_VALUES + _PRE_GRAM_VALUES) * FP32_BYTES,
                matrix={"hf32": 2 * _align(rows, _PRE_CUBE_M_ALIGNMENT) * width * _PRE_MIXED_VALUES,
                        "fp32": 2 * _align(rows, _PRE_CUBE_M_ALIGNMENT) * width * _PRE_GRAM_VALUES},
                read_role=cube_read, write_role="fixpipe")))
    return cast, projection


def _pre_plan(op, geometry):
    metadata = dict(op.metadata)
    exposed = set(metadata["fusion_external_outputs"])
    for identifier, phase in zip(metadata["fusion_semantic_ids"], metadata["fusion_phases"]):
        if identifier in exposed and phase["recipe"] not in {"hc_sinkhorn", "hc_pre_mix"}:
            raise ModelingError("hc_pre_source_cannot_export_internal_intermediate")
    if "fixpipe" not in geometry.resource_units:
        raise ModelingError("hc_pre_source_requires_fixpipe_output")
    view = _view(op)
    phases = pre_phase_work(view, geometry)
    g = pre_geometry(view, geometry)
    vector_read = _source_read_role(geometry, vector=True)
    cube_read = _source_read_role(geometry, vector=False)
    cast_owners, projection_owners = _pre_stage1_owners(view, geometry)

    def group_stage(context, work, name, owners, roles, *, after=(), caps=None, latency=0.0):
        return Stage(name, context.bind(work), latency=latency, after=after,
                     placement=_owner_placement(context, owners, roles),
                     caps=caps or None)

    def program(context):
        def owner_phase(items, name, roles, domain, *, hbm_metric, mte3=False, vec_mode=None):
            caps = _hc_stage_caps(
                context, owner_count=1, hbm_metric=hbm_metric, mte3=mte3, vec_mode=vec_mode,
            )
            return ParallelProgram(tuple(KernelProgram((Stage(
                f"{name}_owner{owner}", context.bind(work),
                placement=_owner_placement(context, (owner,), roles, domain=domain),
                caps=caps or None,
            ),)) for owner, work in items))

        dispatch_ms = _hc_dispatch_ms(
            context, mixed=True, aiv_owners=len(cast_owners), aic_owners=len(projection_owners),
        )
        mode2_ns = _primitive_p50(context, "P13_crosscore_sync", "mode2_paired_ns") or 0.0
        mode0_ns = _primitive_p50(context, "P13_crosscore_sync", "mode0_aiv_barrier_ns") or 0.0
        pipe_v_ns = (
            _primitive_p50(context, "P12_intracore_flag", "pipe_v_barrier_ns")
            or _primitive_p50(context, "P12_intracore_flag", "flag_ns")
            or 0.0
        )
        m_tiles_per_owner = _ceil(g.m_span, _PRE_M_TILE_ROWS)
        aiv_to_aic_ms = (
            m_tiles_per_owner * mode2_ns + (mode0_ns if len(cast_owners) > 1 else 0.0)
        ) / _NS_PER_MS
        aic_to_aiv_ms = (m_tiles_per_owner * mode2_ns + mode0_ns) / _NS_PER_MS
        sinkhorn_sync_ms = (view["sinkhorn_iters"] * pipe_v_ns) / _NS_PER_MS

        stages = [
            Stage("dispatch", latency=dispatch_ms),
            Stage("cast", after=("dispatch",), program=owner_phase(
                cast_owners, "cast", ("vector", vector_read, "mte3"), g.aiv_units,
                hbm_metric="hbm_rw11_bytes_per_s", mte3=True, vec_mode="alu")),
            Stage("sync_aiv_to_aic", latency=aiv_to_aic_ms, after=("cast",)),
            Stage("projection_and_gram",
                  after=("sync_aiv_to_aic",),
                  program=owner_phase(
                      projection_owners, "projection",
                      ("cube", cube_read, "fixpipe"), geometry.compute_units,
                      hbm_metric="hbm_read_bytes_per_s")),
            Stage("sync_aic_to_aiv", latency=aic_to_aiv_ms, after=("projection_and_gram",)),
        ]
        coefficient_groups = []
        mix_groups = []
        _, _, ownership = _pre_owner_groups(g.rows, g.aiv_units)
        ownership = _owner_groups(
            context, ownership, ("vector", vector_read, "mte3"), g.aiv_units)
        for index, (owned_rows, owners) in enumerate(ownership):
            rows = owned_rows * len(owners)
            affine, sfu_gate = _pre_coefficient_parts(
                view, g, rows=rows, owners=len(owners), read_role=vector_read)
            mix = _pre_mix_work(view, g, rows=rows, read_role=vector_read)
            affine_caps = _hc_stage_caps(
                context, owner_count=len(owners),
                hbm_metric="hbm_read_bytes_per_s", vec_mode="alu",
            )
            sfu_caps = _hc_stage_caps(
                context, owner_count=len(owners), vec_mode="sfu",
            )
            mix_caps = _hc_stage_caps(
                context, owner_count=len(owners),
                hbm_metric="hbm_rw11_bytes_per_s", mte3=True, vec_mode="alu",
            )
            coefficient_groups.append(KernelProgram((
                group_stage(context, affine, f"coefficients_affine{index}",
                            owners, ("vector", vector_read), caps=affine_caps),
                group_stage(context, sfu_gate, f"coefficients_sfu{index}",
                            owners, ("vector",),
                            after=(f"coefficients_affine{index}",),
                            caps=sfu_caps, latency=sinkhorn_sync_ms),
            )))
            mix_groups.append(KernelProgram((
                group_stage(context, mix, f"mix{index}", owners,
                            ("vector", vector_read, "mte3"), caps=mix_caps),)))
        stages.append(Stage("coefficients", after=("sync_aic_to_aiv",),
                            program=ParallelProgram(tuple(coefficient_groups))))
        stages.append(Stage("mix_and_outputs", after=("coefficients",),
                            program=ParallelProgram(tuple(mix_groups))))
        return KernelProgram(tuple(stages))

    return OperatorPlan(_sum(phases.values()), program)


def post_chunk_work(view, cols, *, first, read_role="mte2",
                    write_role="mte3"):
    """One source D-loop, with coefficient reads once per token."""
    hc, size = view["hc"], dtype_bytes(view["dtype"])
    coefficient_size = dtype_bytes(view.get("coefficient_dtype", "fp32"))
    coefficients = (hc + hc * hc) * coefficient_size if first else 0
    return (
        ("coefficients", _memory(read=coefficients, read_role=read_role)),
        ("load_x", _memory(read=cols * size, read_role=read_role)),
        ("x_cast_and_post", _memory(vector=cols * (hc + (size < FP32_BYTES)))),
        ("load_residual", _memory(read=cols * hc * size, read_role=read_role)),
        ("residual_cast_mix", _memory(
            vector=cols * (2 * hc * hc + hc * (size < FP32_BYTES)))),
        ("cast_output", _memory(vector=cols * hc * (size < FP32_BYTES))),
        ("store", _memory(write=cols * hc * size, write_role=write_role)),
    )


def post_work(view, *, read_role="mte2", write_role="mte3"):
    rows, width = view["tokens"], view["hidden"]
    return _sum(work for _, work in post_chunk_work(
        view, width, first=True, read_role=read_role,
        write_role=write_role)).scaled(rows)


def post_buffer_bytes(view, *, tile=_POST_D_TILE):
    """Explicit source UB reservations for one vector owner, fixed D tile."""
    hc, item, coefficient = (view["hc"], dtype_bytes(view["dtype"]),
                             dtype_bytes(view.get("coefficient_dtype", "fp32")))
    coefficient_align = _align(hc, _POST_COEFFICIENT_ALIGNMENT_BYTES // coefficient)
    input_queue = 2 * hc * tile * item
    output_queue = 2 * hc * tile * item
    casts = hc * tile * FP32_BYTES * 2 if item == 2 else 0
    coefficient_casts = (hc * FP32_BYTES + hc * coefficient_align * FP32_BYTES
                         if coefficient == 2 else 0)
    return (input_queue + output_queue + casts + coefficient_casts
            + 2 * hc * coefficient + 2 * hc * coefficient_align * coefficient
            + 2 * _POST_SCRATCH_ELEMS * FP32_BYTES + hc * tile * FP32_BYTES)


def _post_plan(op, geometry):
    _require_arch22(geometry, POST_PROFILE)
    view = _view(op)
    if view.get("coefficient_dtype", "fp32") != "fp32":
        raise ModelingError("hc_post_source_plan_requires_fp32_coefficients")
    if view["hidden"] % _POST_HIDDEN_ALIGNMENT or view["hc"] > _POST_MAX_STREAMS:
        raise ModelingError("hc_post_source_requires_d_multiple64_and_hc_at_most8")
    rows, width = view["tokens"], view["hidden"]
    units = geometry.resource_units.get("vector", geometry.compute_units)
    used = min(rows, units)
    rows_per_core, remainder = divmod(rows, used)
    ownership = defaultdict(list)
    for unit in range(used):
        ownership[rows_per_core + (unit < remainder)].append(unit)
    chunks = _ceil(width, _POST_D_TILE)
    read = _source_read_role(geometry, vector=True)
    ub = geometry.buffers.get("ub")
    buffer_size = post_buffer_bytes(view)
    if ub is None:
        raise ModelingError("hc_post_source_requires_ub_capacity")
    if buffer_size > ub:
        raise ModelingError(
            f"hc_post_source_ub_capacity_insufficient:{buffer_size}>{ub}")

    def program(context):
        dispatch_ms = _hc_dispatch_ms(context, mixed=False, aiv_owners=used)
        flag_mte2_v_ms = (
            _primitive_p50(context, "P12_intracore_flag", "flag_mte2_v_ns") or 0.0
        ) / _NS_PER_MS
        flag_v_mte3_ms = (
            _primitive_p50(context, "P12_intracore_flag", "flag_v_mte3_ns") or 0.0
        ) / _NS_PER_MS
        programs = []
        groups = _owner_groups(context, tuple(ownership.items()),
                               ("vector", read, "mte3"), units, pools=("ub",))
        for owned_rows, owners in groups:
            placement = _owner_placement(context, owners, ("vector", read, "mte3"))
            allocations = tuple(
                context.allocate(
                    f"hc_post_source_ub:{owner}", "ub", buffer_size,
                    unit_group(owner, units,
                               context.pool_units.get("ub", units)))
                for owner in owners)

            read_caps = _hc_stage_caps(
                context, owner_count=len(owners), hbm_metric="hbm_read_bytes_per_s",
            )
            vec_caps = _hc_stage_caps(
                context, owner_count=len(owners), vec_mode="alu",
            )
            store_caps = _hc_stage_caps(
                context, owner_count=len(owners),
                hbm_metric="hbm_write_bytes_per_s", mte3=True,
            )

            def tile(index, owners=tuple(owners), placement=placement,
                     allocations=allocations, total=owned_rows * chunks,
                     read_caps=read_caps, vec_caps=vec_caps, store_caps=store_caps):
                chunk = index % chunks
                cols = min(_POST_D_TILE, width - chunk * _POST_D_TILE)
                stages = []
                for name, work in post_chunk_work(
                        view, cols, first=chunk == 0, read_role=read):
                    stage_latency = 0.0
                    if name == "store":
                        stage_caps = store_caps or None
                        stage_latency = flag_v_mte3_ms
                    elif name in {"coefficients", "load_x", "load_residual"}:
                        stage_caps = read_caps or None
                    else:
                        stage_caps = vec_caps or None
                        if name == "x_cast_and_post":
                            stage_latency = flag_mte2_v_ms
                    stages.append(Stage(
                        name, context.bind(work.scaled(len(owners))),
                        latency=stage_latency,
                        after=(stages[-1].name,) if stages else (),
                        previous=("cast_output",) if not stages else (),
                        placement=placement,
                        caps=stage_caps,
                        acquire=allocations if index == 0 and not stages else (),
                        free=allocations if index == total - 1 and name == "store" else ()))
                return tuple(stages)

            # Source owns two input/output queue slots. Next input may start
            # after output conversion; its store can still be in flight.
            programs.append(PipelineProgram(owned_rows * chunks, 2, tile))
        body = ParallelProgram(tuple(programs))
        if dispatch_ms <= 0.0:
            return body
        return KernelProgram((
            Stage("dispatch", latency=dispatch_ms),
            Stage("post_body", after=("dispatch",), program=body),
        ))

    return OperatorPlan(post_work(view, read_role=read), program)


def selected_plan(op, geometry):
    """Return only an explicitly selected source implementation's plan."""
    metadata = dict(op.metadata)
    profile = metadata.get("fusion_boundary", {}).get("traffic_profile")
    if profile == PRE_PROFILE:
        return _pre_plan(op, geometry)
    if profile == POST_PROFILE:
        return _post_plan(op, geometry)
    return None
