# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed execution for dense MLA prefill and absorbed MLA decode."""

from dataclasses import dataclass, replace
from math import ceil
from typing import Literal

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import dtype_bytes

_DCP_GATHER = "universal_dcp_query_gather"
_PCP_GATHER = "dsv41_pcp_c2_ring_gather"


def _precision(dtype: str) -> ComputePrecision:
    match dtype:
        case "bf16" | "bfloat16":
            return "bf16"
        case "fp16" | "float16":
            return "fp16"
        case "int8" | "w8a8":
            return "int8"
        case "fp8" | "fp8_e4m3" | "float8_e4m3fn":
            return "fp8_e4m3"
        case "fp8_e5m2" | "float8_e5m2":
            return "fp8_e5m2"
        case "mxfp8" | "mxfp4":
            return dtype
        case _:
            raise ValueError(f"mla_compute_dtype_unsupported:{dtype}")


def _pairs(q: int, kv: int, causal: bool, window: int) -> int:
    if not causal:
        return q * (min(kv, window) if window else kv)

    def triangle(rows: int) -> int:
        return max(0, rows) * max(0, rows + 1) // 2

    visible = triangle(kv) - triangle(kv - q)
    return visible - (triangle(kv - window) - triangle(kv - q - window) if window else 0)


@dataclass(frozen=True, slots=True)
class _Geometry:
    spec: AttentionKernelSpec
    mla: MlaParams
    sequences: tuple[tuple[int, int], ...]
    heads: int
    rank: int
    sector: int

    @property
    def query_bytes(self) -> int:
        return ceil(self.spec.query_tokens * self.heads * self.qk_width * dtype_bytes(self.spec.query_dtype))

    @property
    def qk_width(self) -> int:
        return (self.mla.kv_lora_rank if self.mla.absorbed else self.mla.qk_nope_head_dim) + self.mla.qk_rope_head_dim

    @property
    def value_width(self) -> int:
        return self.mla.kv_lora_rank if self.mla.absorbed else self.mla.v_head_dim

    def access(self, direction: Literal["read", "write"], size: int, *, hit: bool = False) -> DirectionalHbmAccess:
        aligned = ceil(size / self.sector) * self.sector
        miss = 0 if hit else aligned
        return DirectionalHbmAccess(self.rank, direction, size, aligned, aligned - miss, miss,
                                    self.sector, miss, "mte2_aiv" if direction == "read" else "mte3")

    def stage(self, name: str, *, read: int = 0, write: int = 0, hit: int = 0,
              cube: int = 0, vector: int = 0, fixpipe: int = 0, comm: int = 0,
              precision: ComputePrecision = "bf16", latency_ms: float = 0) -> LeafStageSpec:
        accesses = tuple(self.access(direction, size, hit=cached) for direction, size, cached in (
            ("read", read, False), ("read", hit, True), ("write", write, False),
        ) if size)
        work = ResourceWorkTerms(
            aic_flops=((precision, cube),) if cube else (),
            aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
            fixpipe_bytes=fixpipe, hccl_bytes=comm,
            hbm_read_bytes=sum(a.miss_bytes for a in accesses if a.direction == "read"),
            hbm_write_bytes=sum(a.miss_bytes for a in accesses if a.direction == "write"),
        )
        return LeafStageSpec(name, work, hbm_accesses=accesses, latency_ms=latency_ms)

    def kv_projection(self, name: str, rows: int, precision: ComputePrecision) -> LeafStageSpec:
        width = self.heads * (self.mla.qk_nope_head_dim + self.mla.v_head_dim)
        elem = dtype_bytes(precision)
        return self.stage(name, read=ceil((rows + width) * self.mla.kv_lora_rank * elem),
                          write=ceil(rows * width * elem), cube=2 * rows * width * self.mla.kv_lora_rank,
                          fixpipe=4 * rows * width, precision=precision)

    def attention(self, name: str, pairs: int, keys: int, precision: ComputePrecision, *, partial: bool,
                  query_hit: bool = False, queries: int | None = None) -> LeafStageSpec:
        spec = self.spec
        row_bytes = (self.mla.kv_lora_rank + self.mla.qk_rope_head_dim) * dtype_bytes(spec.kv_dtype)
        if not self.mla.absorbed:
            row_bytes = (self.heads * (self.mla.qk_nope_head_dim + self.mla.v_head_dim)
                         + self.mla.qk_rope_head_dim) * dtype_bytes(spec.query_dtype)
        queries = spec.query_tokens if queries is None else queries
        q_bytes = ceil(queries * self.heads * self.qk_width * dtype_bytes(spec.query_dtype))
        scores = pairs * self.heads
        out = queries * self.heads * self.value_width
        lse = queries * self.heads * 4 if partial or spec.return_lse else 0
        conversion = (keys * (self.mla.kv_lora_rank + self.mla.qk_rope_head_dim)
                      if self.mla.absorbed and _precision(spec.kv_dtype) != precision else 0)
        return self.stage(name, read=ceil(keys * row_bytes) + (0 if query_hit else q_bytes),
                          hit=q_bytes if query_hit else 0, write=ceil(out * dtype_bytes(spec.output_dtype)) + lse,
                          cube=2 * scores * (self.qk_width + self.value_width),
                          vector=5 * scores + conversion, fixpipe=4 * (scores + out), precision=precision)


def _communication(g: _Geometry, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> tuple[LeafStageSpec, ...]:
    cp = g.spec.cp
    if cp is None or not g.spec.query_tokens:
        return ()
    flags = op.abi_binding.active_feature_flags
    pcp = cp.pcp_degree > 1 and g.spec.phase in {"prefill", "mixed"} and _PCP_GATHER in flags
    dcp = cp.dcp_degree > 1 and g.spec.phase != "prefill" and _DCP_GATHER in flags
    if not (pcp or dcp):
        return ()
    group = op.hccl_group
    degree = cp.pcp_degree if pcp else cp.dcp_degree
    if group is None or group.fabric_tier is None or len(group.ranks) != degree:
        raise ValueError(f"mla_context_parallel_group_missing:{op.occurrence_key}")
    # PCP sends padded compressor projections and gates, whose shape is supplied by the collective binder.
    payload = op.declared_work.hccl_bytes
    if dcp:
        payload = g.query_bytes * (degree - 1)
    if payload <= 0:
        raise ValueError(f"mla_context_parallel_payload_missing:{op.occurrence_key}")
    startup = hw.primitive_band("P18_hccl_collective_band", "startup_blocked_ns", mode=group.fabric_tier)
    name = "pcp_c2_ring_gather" if pcp else "dcp_query_gather"
    return (g.stage(name + "_startup", latency_ms=(startup or 0) / 1e6),
            g.stage(name, comm=payload)) if startup else (g.stage(name, comm=payload),)


def _dense_stages(g: _Geometry, op: PhysicalKernelOp, hw: ResolvedHardwareEnv,
                  precision: ComputePrecision) -> tuple[LeafStageSpec, ...]:
    spec, mla = g.spec, g.mla
    active = tuple((q, kv) for q, kv in g.sequences if q)
    history = sum(kv - q for q, kv in active)
    if mla.absorbed or not mla.chunked_history_load or not history:
        projection = () if mla.absorbed else (g.kv_projection("kv_b_current", sum(kv for _, kv in active), precision),)
        return (*projection, g.attention("attention", sum(_pairs(q, kv, spec.causal, spec.window_size)
                                                          for q, kv in active),
                                         sum(min(kv, spec.window_size + q - 1) if spec.window_size else kv
                                             for q, kv in active), precision, partial=False))

    # Current rows are already projected as an MLA input. History is gathered from the paged latent and RoPE planes.
    kv_elem = dtype_bytes(spec.kv_dtype)
    act_elem = dtype_bytes(spec.query_dtype)
    row_width = mla.kv_lora_rank + mla.qk_rope_head_dim
    page_size = spec.paged.page_size if spec.paged else 128
    history_views = tuple((q, min(kv - q, max(0, spec.window_size - 1)) if spec.window_size else kv - q)
                          for q, kv in active)
    history = sum(rows for _, rows in history_views)
    if not history:
        return (g.attention("attention_current", sum(_pairs(q, q, spec.causal, spec.window_size) for q, _ in active),
                            spec.query_tokens, precision, partial=False),)
    # The workspace is reusable across chunks. A zero workspace contract denotes a single history partition.
    chunk_rows = max(page_size, int(op.workspace_bytes // (row_width * act_elem))) if op.workspace_bytes else history
    if op.workspace_bytes:
        chunk_rows = chunk_rows // page_size * page_size
    stages = [g.attention("attention_current", sum(_pairs(q, q, spec.causal, spec.window_size) for q, _ in active),
                          spec.query_tokens, precision, partial=True)]
    arch = hw.microarch
    l2_capacity = int(arch.l2_bytes * arch.l2_effective_fraction) if dict(arch.pipe_rates_per_s).get("l2") else 0
    resident = g.query_bytes
    partial_read = 0
    merge_ops = 0
    for q, rows in history_views:
        for start in range(0, rows, chunk_rows):
            count = min(rows - start, chunk_rows)
            suffix = len(stages)
            read = ceil(count * row_width * kv_elem) + 4 * ceil(count / page_size)
            gather = g.stage(f"history_gather_{suffix}", read=read, write=ceil(count * row_width * act_elem))
            projection = g.kv_projection(f"kv_b_history_{suffix}", count, precision)
            stages.extend((gather, projection))
            resident += gather.work.total_hbm_bytes + projection.work.total_hbm_bytes
            history_pairs = (_pairs(q, q + rows - start, spec.causal, spec.window_size)
                             - _pairs(q, q + rows - start - count, spec.causal, spec.window_size))
            stages.append(g.attention(f"attention_history_{suffix}", history_pairs, count, precision,
                                      partial=True, queries=q, query_hit=resident <= l2_capacity))
            resident += stages[-1].work.total_hbm_bytes
            partial_read += ceil(q * g.heads * g.value_width * dtype_bytes(spec.output_dtype)) + q * g.heads * 4
            merge_ops += q * g.heads * (3 * g.value_width + 6)
    output = ceil(spec.query_tokens * g.heads * g.value_width * dtype_bytes(spec.output_dtype))
    lse = spec.query_tokens * g.heads * 4
    stages.append(g.stage("merge_lse", read=output + lse + partial_read,
                          write=output + (lse if spec.return_lse else 0), vector=merge_ops))
    return tuple(stages)


@dataclass(frozen=True, slots=True)
class MlaPhysics:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        match op.spec:
            case AttentionKernelSpec(variant="mla_prefill" | "mla_decode", mla=MlaParams() as mla) as spec:
                pass
            case _:
                raise ValueError(f"mla_attention_contract_required:{op.occurrence_key}")
        arch = hw.microarch
        if arch is None:
            raise ValueError("mla_microarchitecture_required")
        sequences = spec.sequences or ((spec.query_tokens, spec.query_tokens),)
        if any(q < 0 or q > kv for q, kv in sequences):
            raise ValueError(f"mla_sequence_geometry_invalid:{op.occurrence_key}")
        cp = spec.cp
        gathered = cp.dcp_degree if cp and spec.phase != "prefill" and _DCP_GATHER in op.abi_binding.active_feature_flags else 1
        g = _Geometry(spec, mla, sequences, max(spec.num_q_heads, mla.head_padding_to),
                      op.occurrence_key[2], arch.l2_sector_bytes)
        communication = _communication(g, op, hw)
        g = _Geometry(spec, mla, sequences, g.heads * gathered, g.rank, g.sector)
        precision = _precision(spec.query_dtype)
        stages = (*communication, *_dense_stages(g, op, hw, precision)) if spec.query_tokens else ()
        if stages and stages[-1].stage_id == "attention":
            # The final output DMA follows the attention producer on every architecture.
            attention = stages[-1]
            out_access = tuple(a for a in attention.hbm_accesses if a.direction == "write")
            compute = replace(attention, work=replace(attention.work, hbm_write_bytes=0),
                              hbm_accesses=tuple(a for a in attention.hbm_accesses if a.direction == "read"))
            output = LeafStageSpec("attention_output", ResourceWorkTerms(hbm_write_bytes=attention.work.hbm_write_bytes),
                                   hbm_accesses=out_access)
            stages = (*stages[:-1], compute, output)
        if spec.query_tokens:
            setup_ns = hw.primitive_band("P03_fixpipe", "setup_ns") or 1e9 / arch.clock_hz
            stages = (g.stage("fixpipe_setup", latency_ms=setup_ns / 1e6), *stages)
        works = tuple(stage.work for stage in stages)
        cube = sum(w.total_aic_flops for w in works)
        vector = sum(w.total_aiv_ops for w in works)
        read = sum(w.hbm_read_bytes for w in works)
        write = sum(w.hbm_write_bytes for w in works)
        fixpipe = sum(w.fixpipe_bytes for w in works)
        hits = sum(access.hit_bytes for stage in stages for access in stage.hbm_accesses)
        comm = sum(w.hccl_bytes for w in works)
        total = ResourceWorkTerms(aic_flops=((precision, cube),) if cube else (),
                                  aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
                                  hbm_read_bytes=read, hbm_write_bytes=write, fixpipe_bytes=fixpipe,
                                  l2_bytes=hits, hccl_bytes=comm)
        abi = op.abi_binding
        cube_us = cube / (hw.native_cube_peak_tflops(precision) * 1e6) if cube else 0.0
        fixpipe_us = fixpipe * 1e6 / dict(arch.pipe_rates_per_s)["fixpipe"] if fixpipe else 0.0
        compute_us = max(cube_us, fixpipe_us, total.vector_time_us(dict(hw.vector_peaks_tflops)))
        read_us, write_us = read / (arch.hbm_read_gbps * 1000), write / (arch.hbm_write_gbps * 1000)
        hbm_us = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
        link_us = 0.0
        if comm and op.hccl_group is not None:
            group = op.hccl_group
            peak = group.effective_rank_peak_gbps or next(
                link.physical_peak_gbps or link.bw_gbps for link in hw.links if link.fabric_tier == group.fabric_tier)
            link_us = comm / (peak * 1000)
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol, "MIX",
            op.capture_eligibility or CaptureEligibility(op.capture_mode != "eager", op.capture_mode, "device_kernel"),
            TheoreticalLowerBound(compute_us, hbm_us, link_us, l_star_us=max(compute_us, hbm_us, link_us)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage,
            op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main"), op.output_ports,
            stages=stages, sync_edges=tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in zip(stages[:-1], stages[1:], strict=True)),
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes, l2_hit_bytes=hits,
                                              l2_miss_bytes=read + write, hbm_read_bytes=read, hbm_write_bytes=write),
        )


MLA_DESCRIPTOR = LeafKernelDescriptor(
    "mla", frozenset({"attention"}), frozenset({"mla_prefill", "mla_decode"}), MlaPhysics(),
    frozenset({_DCP_GATHER, _PCP_GATHER}),
    upstream_sources=("vllm_ascend/attention/mla_v1.py", "vllm_ascend/attention/dsa_v41_cp.py"),
)
