# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed rotary physics and the transitional OpSpec recipe."""
from __future__ import annotations

import math
from typing import Literal, cast

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    BufferAllocation,
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import RotaryParams, VectorNormKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec, Work
from mindie_agent.sim.schema.step import (
    FusedPipelineDescriptor,
    FusedPipelineSpec,
    PipelinePhase,
    WorkItem,
)

from ...program import KernelProgram, RecipeContext, Stage
from ..contracts import OperatorPlan, OperatorPlanningContext
from .family_v41_rotary import _owner_partition

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
IMPLEMENTATION = "rotary_position_embedding"
UPSTREAM_REVISION = "2d3f4f6db0231ac2e9e487cf62e94f6e173eb946"
KERNEL_SOURCE_SHA256 = (
    "5160d08c053ba32694df0c699d31ddc9b67a26d3ae4545f4fb9d6122efc3400e"
)
TILING_SOURCE_SHA256 = (
    "851736864e5038ea3c69a204d2b79303d79c818672780fc0554533be74b56e57"
)
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision=UPSTREAM_REVISION,
        relative_path=(
            "posembedding/rotary_position_embedding/op_kernel/"
            "rotary_position_embedding.cpp"
        ),
        source_sha256=KERNEL_SOURCE_SHA256,
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision=UPSTREAM_REVISION,
        relative_path=(
            "posembedding/rotary_position_embedding/op_host/"
            "rope_regbase_tiling_base.cpp"
        ),
        source_sha256=TILING_SOURCE_SHA256,
    ),
)
SUPPORTED_ABIS: frozenset[str] = frozenset({
    "aclnnRotaryPositionEmbedding",
})
SUPPORTED_ROTARY_DTYPES: frozenset[str] = frozenset({"fp16", "bf16", "fp32"})

# Rotate-half per element (ops-transformer rotate_half.h:124 & rotate_half_base.h:294-296):
# Muls(sin, -1, halfD) = 0.5 + Mul(x, cos) = 1.0 + Mul(xNew, sin) = 1.0 + Add(xNew, x) = 1.0.
ROTARY_OPS_PER_ELEMENT = 3.5
COS_SIN_TENSOR_COUNT = 2
FOUR_DIM_RANK = 4
BSND_MIN_RANK = 3
TWO_DIM_RANK = 2
BSD_THREE_DIM_LAYOUTS: frozenset[str] = frozenset({"BSD", "BSH"})
MS_PER_SECOND = 1000.0
AIV_DRAM_SERVICE_MODE = "mte2_aiv_dram"

def _has_declared_work(work: Work) -> bool:
    return any(v > 0.0 for v in work.matrix.values()) or any(
        v > 0.0 for v in work.resources.values()
    )


def _rotary_tokens(shape: tuple[int, ...], layout: str) -> int:
    """Extract cos/sin token extent using CANN RoPE layout axis order."""
    norm_layout = str(layout or "").strip().upper()
    if len(shape) == FOUR_DIM_RANK:
        # rope_regbase_tiling_base.cpp:166-168,359-380: 1SND=(1,N,S,D), BNSD=(B,N,S,D) vs BSND/SBND.
        if norm_layout == "1SND":
            return shape[1] * shape[2]
        return shape[0] * shape[2] if norm_layout == "BNSD" else shape[0] * shape[1]
    if len(shape) == BSND_MIN_RANK:
        return shape[0] * shape[1] if norm_layout in BSD_THREE_DIM_LAYOUTS else shape[0]
    if len(shape) > FOUR_DIM_RANK:
        return math.prod(shape[:-2])
    if len(shape) == TWO_DIM_RANK:
        return shape[0]
    return 1


def _derive_rotary_work(op: OpSpec) -> Work:
    """Derive exact rotate-half byte/vector work from local shape and dtype."""
    shape = tuple(int(dim) for dim in (op.local_shape or op.semantic_shape or ()))
    if not shape or any(dim < 0 for dim in shape):
        raise ModelingError(f"rotary_invalid_shape:{op.op_id}:{shape}")
    if any(dim == 0 for dim in shape):
        return Work()
    elem_bytes = dtype_bytes(op.dtype or "bf16")
    elements = math.prod(shape)
    coeff_elements = _rotary_tokens(shape, op.layout) * shape[-1]
    tensor_bytes = float(elements * elem_bytes)
    coeff_bytes = float(COS_SIN_TENSOR_COUNT * coeff_elements * elem_bytes)
    read_bytes = tensor_bytes + coeff_bytes
    write_bytes = tensor_bytes
    return Work(resources={
        "hbm": read_bytes + write_bytes,
        "mte2": read_bytes,
        "mte3": write_bytes,
        "vector": float(elements * ROTARY_OPS_PER_ELEMENT),
    })


def _legacy_pipeline(work: Work):
    """Schedule the legacy declaration on the same three directional phases."""
    def lower(context: RecipeContext):
        resources = work.resources
        hbm = resources.get("hbm", 0.0)
        write = min(hbm, resources.get("mte3", 0.0))
        ingress = context.bind(Work(resources={
            "hbm": hbm - write, "mte2": resources.get("mte2", resources.get("mte2_aiv", 0.0)),
        }))
        egress = context.bind(Work(resources={"hbm": write, "mte3": resources.get("mte3", 0.0)}))
        compute = context.bind(Work(work.matrix, {
            role: amount for role, amount in resources.items() if role not in {"hbm", "mte2", "mte2_aiv", "mte3"}
        }))
        rate = context.service_rate(AIV_DRAM_SERVICE_MODE)
        hbm_row = context.resource_names.get("hbm")
        cap = {hbm_row: rate / MS_PER_SECOND} if rate and hbm_row else {}
        return KernelProgram((
            Stage("tile_load", ingress, caps=cap),
            Stage("tile_compute", compute, after=("tile_load",)),
            Stage("tile_store", egress, after=("tile_compute",), caps=cap),
        ))

    return lower


def _pipeline_spec(work: Work, dtype: str) -> FusedPipelineSpec:
    hbm_total = float(work.resources.get("hbm", 0.0))
    mte2_bytes = float(
        work.resources.get("mte2", work.resources.get("mte2_aiv", 0.0))
    )
    mte3_bytes = float(work.resources.get("mte3", 0.0))
    vec_ops = float(work.resources.get("vector", 0.0))
    # Match physical_recipe_base.io_weight / vector_pipeline.py HBM read/write split.
    write_hbm = min(hbm_total, max(0.0, mte3_bytes)) if hbm_total > 0.0 else 0.0
    read_hbm = max(0.0, hbm_total - write_hbm)
    phases = (
        PipelinePhase(
            phase_id="tile_load",
            after=(),
            work=(
                WorkItem("hbm", "bytes", read_hbm, dtype),
                WorkItem("mte2_aiv", "bytes", mte2_bytes, dtype),
            ),
        ),
        PipelinePhase(
            phase_id="tile_compute",
            after=("tile_load",),
            work=(WorkItem("vector", "op", vec_ops, dtype),),
        ),
        PipelinePhase(
            phase_id="tile_store",
            after=("tile_compute",),
            work=(
                WorkItem("hbm", "bytes", write_hbm, dtype),
                WorkItem("mte3", "bytes", mte3_bytes, dtype),
            ),
        ),
    )
    return FusedPipelineSpec(
        family="rotary",
        implementation=IMPLEMENTATION,
        phases=phases,
        sources=SOURCES,
        repeats=1,
    )


def _validate_rotary_contract(op: OpSpec, ctx: OperatorPlanningContext) -> None:
    """Validate CANN aclnnRotaryPositionEmbedding dtype and rotate-half even head dim."""
    del ctx
    dtype = str(op.dtype or "bf16").strip().lower()
    if dtype not in SUPPORTED_ROTARY_DTYPES:
        raise ModelingError(f"rotary_dtype_unsupported:{op.op_id}:{dtype}")
    shape = tuple(int(dim) for dim in (op.local_shape or op.semantic_shape or ()))
    if any(dim < 0 for dim in shape):
        raise ModelingError(f"rotary_invalid_shape:{op.op_id}:{shape}")
    if shape and shape[-1] > 0 and shape[-1] % 2 != 0:
        raise ModelingError(f"rotary_head_dim_must_be_even:{op.op_id}:{shape[-1]}")


def build(op: OpSpec, ctx: OperatorPlanningContext, /) -> OperatorPlan:
    """Build the conserved AIV rotary ``OperatorPlan`` with attached ``FusedPipelineSpec``."""
    if op.family == "rotary":
        _validate_rotary_contract(op, ctx)
    declared = Work.from_op(op)
    work = declared if _has_declared_work(declared) else _derive_rotary_work(op)
    dtype = str(op.dtype or "bf16")
    spec = _pipeline_spec(work, dtype)
    return OperatorPlan(
        work=work,
        program=_legacy_pipeline(work),
        metadata={
            "implementation": IMPLEMENTATION,
            "arch_id": str(ctx.compute_arch.arch_id),
            "governed_family": "rotary",
        },
        pipeline_spec=spec,
        traffic_rewrite_capable=True,
    )


def describe(
    op: OpSpec,
    ctx: OperatorPlanningContext,
    plan: OperatorPlan,
    /,
) -> FusedPipelineDescriptor | None:
    """Project an occurrence-bound ``FusedPipelineDescriptor`` from ``plan``."""
    spec = plan.pipeline_spec
    if spec is None:
        return None
    return FusedPipelineDescriptor(
        owner=ctx.occurrence,
        family=spec.family,
        implementation=spec.implementation,
        member_op_ids=(op.op_id,),
        absorbed_source_op_ids=(),
        phases=spec.phases,
        sources=spec.sources,
        repeats=spec.repeats,
    )


__all__ = [
    "IMPLEMENTATION",
    "SOURCES",
    "SUPPORTED_ABIS",
    "SUPPORTED_ROTARY_DTYPES",
    "TARGET_BACKEND",
    "build",
    "describe",
]


class RotaryPhysics:
    """AIV loads, rotates and stores independent token/head slices."""

    __slots__ = ()

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        spec, rotary = _rotary_spec(op)
        arch = hw.microarch
        if arch is None:
            raise ValueError("rotary_requires_aiv_microarchitecture")
        heads, width = rotary.num_heads, rotary.rotary_width

        overlap = op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main")
        capture = op.capture_eligibility or CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode, "device_kernel",
        )
        cores = overlap.aiv_core_partition or tuple(range(arch.aiv_count))
        tokens = spec.rows // heads  # L0 rows count token/head pairs.
        part = _owner_partition(tokens, heads, len(cores))
        input_width = width if rotary.partial_inplace else rotary.head_dim
        input_row = math.ceil(input_width * dtype_bytes(spec.input_dtype))
        output_row = math.ceil(input_width * dtype_bytes(spec.output_dtype))
        coeff_row = math.ceil(width * dtype_bytes(rotary.coefficient_dtype))
        coeff_bytes = COS_SIN_TENSOR_COUNT * tokens * coeff_row
        l2_rate = dict(arch.pipe_rates_per_s).get("l2", 0.0)
        # Reserve cache reuse for environments that expose an executable L2 pipe.
        coeff_reuse = l2_rate > 0 and coeff_bytes <= arch.l2_bytes * arch.l2_effective_fraction
        precision = cast(ComputePrecision, spec.compute_dtype)
        peaks = dict(hw.vector_peaks_tflops)
        vector_peak = peaks[precision] if tokens else 0.0
        load_caps, compute_caps, store_caps = _stage_caps(hw)
        load_flag = hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns") or 0.0
        store_flag = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns") or 0.0
        envelope = hw.dispatch_envelope
        dispatch = max(envelope.aiv_floor_ms(part["owners"]), envelope.aiv_first_issue_ms) if (
            envelope is not None and tokens
        ) else 0.0

        stages, edges = [], []
        reads = writes = hits = mte2 = flops = ub_peak = 0
        if tokens:
            for token_start in range(0, tokens, part["block_factor"] if tokens > 1 else 1):
                owner_tokens = min(tokens - token_start, part["block_factor"] if tokens > 1 else 1)
                for head_start in range(0, heads, part["block_factor_n"]):
                    owner = cores[len(stages) // 3]
                    owner_heads = min(heads - head_start, part["block_factor_n"])
                    rows = owner_tokens * owner_heads
                    activation, output = rows * input_row, rows * output_row
                    cos_sin = COS_SIN_TENSOR_COUNT * owner_tokens * coeff_row
                    hit = cos_sin if head_start and coeff_reuse else 0
                    read = activation + cos_sin - hit
                    # The interleaved kernel negates one lane per pair. Rotate-half
                    # negates half of the sine row before it broadcasts across heads.
                    negated = rows if rotary.interleaved else owner_tokens
                    ops = 3 * rows * width + negated * (width // 2)
                    # UB allocations use sector alignment and one resident coefficient pair.
                    sector = arch.l2_sector_bytes
                    coeff_ub = COS_SIN_TENSOR_COUNT * math.ceil(coeff_row / sector) * sector
                    data_ub = (math.ceil(input_row / sector) + math.ceil(output_row / sector)) * sector
                    tile_rows = (arch.ub_bytes - coeff_ub) // data_ub
                    if tile_rows < 1:
                        raise ValueError("rotary_row_exceeds_ub")
                    # Tile one token at a time so its coefficient pair stays resident.
                    tiles = owner_tokens * (-(-owner_heads // tile_rows))
                    ub = coeff_ub + min(owner_heads, tile_rows) * data_ub
                    load_id, compute_id, store_id = f"load_{owner}", f"rotate_{owner}", f"store_{owner}"
                    alloc = BufferAllocation(f"rotary_ub_{owner}", "ub", ub, (owner,), lifetime="invocation")
                    die = op.occurrence_key[2]
                    stages.extend((
                        LeafStageSpec(
                            load_id, allocations=(alloc,), stream_id=op.stream_id,
                            hbm_accesses=(DirectionalHbmAccess(
                                die, "read", activation + cos_sin, activation + cos_sin, hit, read,
                                sector, read, "mte2_aiv",
                            ),),
                            placement=(PipePlacement("mte2_aiv", (owner,)),),
                            caps=load_caps,
                        ),
                        LeafStageSpec(
                            compute_id, ResourceWorkTerms(aiv_ops_by_dtype=((precision, ops),)),
                            latency_ms=tiles * load_flag / 1e6, stream_id=op.stream_id,
                            placement=(PipePlacement("aiv", (owner,)),),
                            caps=compute_caps,
                        ),
                        LeafStageSpec(
                            store_id, latency_ms=tiles * store_flag / 1e6, stream_id=op.stream_id,
                            allocations=(BufferAllocation(alloc.name, "ub", ub, (owner,), "release"),),
                            hbm_accesses=(DirectionalHbmAccess(
                                die, "write", output, output, 0, output, sector, output, "mte3",
                            ),),
                            placement=(PipePlacement("mte3", (owner,)),),
                            caps=store_caps,
                        ),
                    ))
                    edges.extend((SyncEdge(load_id, compute_id), SyncEdge(compute_id, store_id)))
                    if hit:
                        # The first head owner brings the shared coefficients into L2.
                        first = cores[len(stages) // 3 - 1 - head_start // part["block_factor_n"]]
                        edges.append(SyncEdge(f"load_{first}", load_id))
                    reads += read
                    writes += output
                    hits += hit
                    mte2 += activation + cos_sin
                    flops += ops
                    ub_peak = max(ub_peak, ub)

        work = ResourceWorkTerms(
            aiv_ops_by_dtype=((precision, flops),) if flops else (),
            mte2_aiv_bytes=mte2, mte3_bytes=writes, hbm_read_bytes=reads,
            hbm_write_bytes=writes, l2_bytes=hits,
        )
        memory = MemoryFootprintDelta(
            ub_peak_bytes=ub_peak, l2_working_set_bytes=coeff_bytes if coeff_reuse else 0,
            l2_hit_bytes=hits, l2_miss_bytes=reads + writes,
            hbm_read_bytes=reads, hbm_write_bytes=writes,
        )
        bound = _lower_bound(arch, work, memory, vector_peak, l2_rate, dispatch)
        abi = op.abi_binding
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "AIV", capture, bound, hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        floor = LowerBoundFloor(setup_ms=dispatch, provenance="p15_dispatch_envelope" if dispatch else "none")
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage, overlap,
            emitted_ports=op.output_ports, stages=tuple(stages), sync_edges=tuple(edges),
            floor=floor, memory_delta=memory,
        )


def _rotary_spec(op: PhysicalKernelOp) -> tuple[VectorNormKernelSpec, RotaryParams]:
    if op.spec.kind != "vector_norm":
        raise ValueError("rotary_requires_vector_norm_spec")
    spec = cast(VectorNormKernelSpec, op.spec)
    rotary = spec.rotary
    if rotary is None or spec.variant not in {"rotary_embedding", "inplace_partial_rotary_mul"}:
        raise ValueError("rotary_requires_rotary_params")
    heads, width = rotary.num_heads, rotary.rotary_width
    if (heads < 1 or spec.rows < 0 or spec.rows % heads or not 0 < rotary.rotary_dim <= rotary.head_dim
            or not 0 < width <= rotary.rotary_dim or rotary.rotary_dim % 2 or width % 2):
        raise ValueError("rotary_invalid_token_head_geometry")
    if rotary.partial_inplace != (spec.variant == "inplace_partial_rotary_mul"):
        raise ValueError("rotary_variant_does_not_match_inplace_contract")
    return spec, rotary


def _stage_caps(hw: ResolvedHardwareEnv):
    vec = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
    store = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
    read = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s")
    write = hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s")
    return (
        (PipeCapTerm("hbm_r", read / 1000),) if read else (),
        (PipeCapTerm("aiv", vec / 1000),) if vec else (),
        tuple(PipeCapTerm(pipe, rate / 1000) for pipe, rate in (("mte3", store), ("hbm_w", write)) if rate),
    )


def _lower_bound(arch, work, memory, vector_peak, l2_rate, dispatch):
    flops = work.total_aiv_ops
    compute_us = flops / (vector_peak * 1e6) if flops else 0.0
    read_us = memory.hbm_read_bytes / (arch.hbm_read_gbps * 1000)
    write_us = memory.hbm_write_bytes / (arch.hbm_write_gbps * 1000)
    hbm_us = max(read_us, write_us) + arch.hbm_rw_alpha * min(read_us, write_us)
    launch_us = dispatch * 1000
    l2_us = memory.l2_hit_bytes * 1e6 / l2_rate if memory.l2_hit_bytes else 0.0
    return TheoreticalLowerBound(
        max(compute_us, l2_us), hbm_us, 0.0, launch_us,
        l_star_us=max(compute_us, l2_us, hbm_us, launch_us),
    )
