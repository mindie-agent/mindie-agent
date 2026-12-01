# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed dense FIA and quantized GQA execution."""

from collections import Counter
from dataclasses import dataclass
from math import prod
from typing import cast

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StorageFormat,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import dtype_bytes

_FIA_TILE = 128
_QFA_SCALE_GROUP = 32
_QFA_KERNEL_PAGE = 512
_QFA_GROUP_QUERY_LIMIT = 80
_PAGED = frozenset({"PA_BSND", "PA_BBND", "PA_NZ", "C8_MXFP"})


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def qfa_query_scale(tokens: int, heads: int, kv_heads: int, width: int,
                    max_query: int) -> tuple[StorageFormat, tuple[int, ...]]:
    groups, remainder = divmod(heads, kv_heads)
    scale_tail = (_ceil_div(width, 64), 2)
    if remainder == 0 and groups * max_query <= _QFA_GROUP_QUERY_LIMIT:
        return "N2TGD", (kv_heads, tokens, groups, *scale_tail)
    return "TND", (tokens, heads, *scale_tail)


@dataclass(frozen=True, slots=True)
class _TileWork:
    useful_pairs: int
    issued_pairs: int
    kv_rows: int
    probability_rows: int
    fixpipe_score_bytes: int
    fixpipe_output_bytes: int
    page_reads: int
    value_scale_groups: int


def _visible(lo: int, hi: int, kv: int, window: int, causal: bool) -> tuple[int, int]:
    radius = window - 1
    start = max(0, lo - radius) if window else 0
    stop = hi if causal else min(kv, hi + radius) if window else kv
    return start, stop


def _tiles(spec: AttentionKernelSpec, q: int, kv: int, *, page: int, s2: int) -> _TileWork:
    """Collapse the inner S2 loop into interval lengths and tile counts."""
    if not 0 < q <= kv:
        raise ValueError(f"attention_sequence_geometry_invalid:{q}:{kv}")
    group = spec.num_q_heads // spec.num_kv_heads
    useful = q * kv if not spec.causal else q * (2 * kv - q + 1) // 2
    if spec.window_size:
        useful = sum(stop - start for start, stop in (
            _visible(pos, pos + 1, kv, spec.window_size, spec.causal)
            for pos in range(kv - q, kv)
        ))
    issued = loaded = row_visits = scores = outputs = pages = value_scales = 0
    # Each KV head addresses its own Q-head group. S1 rows may end mid-token.
    for row in range(0, q * group, _FIA_TILE):
        rows = min(_FIA_TILE, q * group - row)
        first_q = kv - q + row // group
        last_q = kv - q + _ceil_div(row + rows, group)
        lo, hi = _visible(first_q, last_q, kv, spec.window_size, spec.causal)
        start = lo // s2 * s2
        stop = min(kv, _ceil_div(hi, s2) * s2)
        tiles = _ceil_div(stop - start, s2)
        n = stop - start
        issued += rows * n
        loaded += n
        row_visits += rows * tiles
        scores += _ceil_div(rows, 2) * 2 * _ceil_div(n, 8) * 8 * 4
        outputs += _ceil_div(rows, 2) * 2 * _ceil_div(spec.v_head_dim, 8) * 8 * 4 * tiles
        pages += (_ceil_div(stop, page) - start // page) if page else 0
        value_scales += _ceil_div(stop, _QFA_SCALE_GROUP) - start // _QFA_SCALE_GROUP
    return _TileWork(useful * spec.num_q_heads, issued * spec.num_kv_heads,
                     loaded, row_visits * spec.num_kv_heads,
                     scores * spec.num_kv_heads, outputs * spec.num_kv_heads, pages, value_scales)


def _total(stages: list[LeafStageSpec], precision: ComputePrecision) -> ResourceWorkTerms:
    work = tuple(stage.work for stage in stages)
    accesses = tuple(access for stage in stages for access in stage.hbm_accesses)
    cube = sum(term.total_aic_flops for term in work)
    vector = sum(term.total_aiv_ops for term in work)
    return ResourceWorkTerms(
        aic_flops=((precision, cube),) if cube else (), aiv_ops=vector,
        aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
        mte1_bytes=sum(item.mte1_bytes for item in work),
        mte2_aic_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aic"),
        mte2_aiv_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aiv"),
        mte3_bytes=sum(item.mte3_bytes for item in work) + sum(
            a.aligned_bytes for a in accesses if a.copy_pipe == "mte3"),
        fixpipe_bytes=sum(item.fixpipe_bytes for item in work) + sum(
            a.aligned_bytes for a in accesses if a.copy_pipe == "fixpipe"),
        hbm_read_bytes=sum(item.hbm_read_bytes for item in work),
        hbm_write_bytes=sum(item.hbm_write_bytes for item in work),
        l2_bytes=sum(a.hit_bytes for a in accesses), hccl_bytes=sum(item.hccl_bytes for item in work),
    )


class _AttentionPhysics:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        """[Cohesive-Pipeline] Account for the operands and stage their ordered FIA handoffs."""
        if op.spec.kind != "attention":
            raise ValueError("attention_kernel_spec_required")
        spec = op.spec
        if any(item is not None for item in (spec.mla, spec.sharedkv, spec.prolog)):
            raise ValueError(f"attention_variant_requires_own_leaf:{spec.variant}")
        if min(spec.num_q_heads, spec.num_kv_heads, spec.head_dim, spec.v_head_dim) < 1:
            raise ValueError("attention_head_geometry_must_be_positive")
        if spec.num_q_heads % spec.num_kv_heads:
            raise ValueError("attention_query_heads_not_divisible_by_kv_heads")
        abi = op.abi_binding
        qfa = spec.fa_quant_mode == "mxfp8_qfa"
        if spec.phase == "mixed" and not qfa and op.capture_mode == "eager" and hw.soc_arch == "A5":
            raise ValueError("attention_mixed_eager_requires_separate_fia_invocations")
        sequence_geometry = spec.sequences
        if not sequence_geometry and spec.query_tokens:
            raise ValueError("attention_rank_local_sequences_required")
        active = tuple((q, kv) for q, kv in sequence_geometry if q)
        max_query = max((q for q, _ in active), default=0)
        gather = abi.implementation_id == "gqa_int8_nz_gather_bf16_fia"
        paged = spec.paged
        page = paged.page_size if paged is not None else (
            _QFA_KERNEL_PAGE if qfa else _FIA_TILE if spec.kv_layout in _PAGED else 0
        )
        if qfa and page % _QFA_KERNEL_PAGE:
            raise ValueError(f"attention_qfa_page_must_be_multiple_of_512:{page}")
        if qfa:
            # The block table always addresses native QFA pages, even with a larger scheduler block.
            page = _QFA_KERNEL_PAGE
        if paged is not None and (paged.selection_lists or paged.selected_tokens is not None):
            raise ValueError("attention_sparse_selection_requires_own_leaf")
        s2 = paged.s2_base_size if paged is not None and paged.s2_base_size else _FIA_TILE
        counts = Counter(active)
        tiled = tuple((q, kv, count, _tiles(spec, q, kv, page=page, s2=s2))
                      for (q, kv), count in counts.items())
        dtype = "mxfp8" if qfa else "bf16" if gather else spec.query_dtype
        precision = cast(ComputePrecision, {"bfloat16": "bf16", "float16": "fp16", "w8a8": "int8",
                                            "fp8": "fp8_e4m3"}.get(dtype, dtype))
        elem_bytes = 1 if qfa else 0.5 if precision == "mxfp4" else dtype_bytes(precision)
        arch = hw.microarch
        if arch is None:
            raise ValueError("attention_microarchitecture_required")
        sector = arch.l2_sector_bytes
        l2_capacity = int(arch.l2_bytes * arch.l2_effective_fraction) if any(
            pipe == "l2" for pipe, _ in arch.pipe_rates_per_s
        ) else 0
        die = op.occurrence_key[2]
        q_rows = spec.query_tokens * spec.num_q_heads
        q_payload = int(q_rows * spec.head_dim * elem_bytes)
        query_scale = 0
        if qfa:
            scale_layout, scale_shape = qfa_query_scale(spec.query_tokens, spec.num_q_heads,
                                                       spec.num_kv_heads, spec.head_dim, max_query)
            query_scale = prod(scale_shape)
            for port in op.input_ports:
                if port.port_name == "query_scale" and (
                    port.storage_format != scale_layout or port.physical_shape != scale_shape
                ):
                    raise ValueError("attention_qfa_query_scale_layout_mismatch")
        elif precision == "mxfp4":
            query_scale = q_rows * _ceil_div(spec.head_dim, _QFA_SCALE_GROUP)
        q_bytes = q_payload + query_scale
        kv_width = spec.num_kv_heads * (spec.head_dim + spec.v_head_dim)
        kv_elem = 1 if gather or qfa else 0.5 if spec.kv_dtype == "mxfp4" else dtype_bytes(spec.kv_dtype)
        kv_rows = sum(item.kv_rows * count for _, _, count, item in tiled)
        visible_rows = sum(kv * count for _, kv, count, _ in tiled)
        k_scale_row = spec.num_kv_heads * _ceil_div(spec.head_dim, _QFA_SCALE_GROUP)
        v_scale_row = spec.num_kv_heads * spec.v_head_dim
        v_groups = sum(item.value_scale_groups * count for _, _, count, item in tiled)
        v_unique = sum(_ceil_div(kv, _QFA_SCALE_GROUP) * count for _, kv, count, _ in tiled)
        kv_scales = kv_rows * k_scale_row + v_groups * v_scale_row if qfa else 0
        unique_scales = visible_rows * k_scale_row + v_unique * v_scale_row if qfa else 0
        if precision == "mxfp4":
            scale_row = k_scale_row + spec.num_kv_heads * _ceil_div(spec.v_head_dim, _QFA_SCALE_GROUP)
            kv_scales, unique_scales = kv_rows * scale_row, visible_rows * scale_row
        table_bytes = sum(item.page_reads * count for _, _, count, item in tiled) * 4
        unique_table = sum(_ceil_div(kv, page) * count for _, kv, count, _ in tiled) * 4 if page else 0
        raw_kv = int(kv_rows * kv_width * kv_elem) + kv_scales
        unique_kv = min(raw_kv, int(visible_rows * kv_width * kv_elem) + unique_scales)
        score = sum(item.fixpipe_score_bytes * count for _, _, count, item in tiled)
        partial = sum(item.fixpipe_output_bytes * count for _, _, count, item in tiled)
        pairs = sum(item.issued_pairs * count for _, _, count, item in tiled)
        useful = sum(item.useful_pairs * count for _, _, count, item in tiled)
        row_visits = sum(item.probability_rows * count for _, _, count, item in tiled)
        out_bytes = int(q_rows * spec.v_head_dim * dtype_bytes(spec.output_dtype))
        lse_bytes = q_rows * 4 if spec.return_lse else 0
        stages: list[LeafStageSpec] = []

        def compute(name: str, *, cube: int = 0, vector: int = 0, **pipes: float) -> None:
            stages.append(LeafStageSpec(name, ResourceWorkTerms(
                aic_flops=((precision, cube),) if cube else (), aiv_ops=vector,
                aiv_ops_by_dtype=(("fp32", vector),) if vector else (), **pipes,
            )))

        def memory(name: str, size: int, *, write: bool = False, hit: int = 0,
                   vector: bool = False, fixpipe: bool = False) -> None:
            if not size:
                return
            aligned = _ceil_div(size, sector) * sector
            miss = _ceil_div(size - hit, sector) * sector
            hit = aligned - miss
            pipe = "fixpipe" if fixpipe else "mte3" if write else "mte2_aiv" if vector else "mte2_aic"
            access = DirectionalHbmAccess(die, "write" if write else "read", size, aligned, hit, miss,
                                          sector, miss, pipe)
            stages.append(LeafStageSpec(name, ResourceWorkTerms(
                hbm_read_bytes=0 if write else miss, hbm_write_bytes=miss if write else 0,
            ), hbm_accesses=(access,)))

        if gather and kv_rows:
            blocks_per_sequence = paged.block_table_cols if paged is not None else 0
            blocks_per_sequence = blocks_per_sequence or max(_ceil_div(kv, page) for _, kv in active)
            nz_bytes = len(active) * blocks_per_sequence * page * kv_width
            dense_bytes = visible_rows * kv_width * 2
            memory("gather_block_table", len(active) * blocks_per_sequence * 4, vector=True)
            memory("gather_int8_nz", nz_bytes, vector=True)
            memory("antiquant_scales", kv_width * 2, vector=True)
            compute("gather_dequant_bf16", vector=visible_rows * kv_width)
            memory("dense_kv_materialize", dense_bytes, write=True)
            dense_read = kv_rows * kv_width * 2
            memory("dense_kv_read", dense_read, hit=dense_read if dense_bytes <= l2_capacity else 0)
            operands = dense_read
        else:
            working_set = unique_kv + unique_table
            reuse = working_set <= l2_capacity
            memory("block_table", table_bytes, vector=True, hit=table_bytes - unique_table if reuse else 0)
            memory("kv_payload_and_scales", raw_kv, hit=raw_kv - unique_kv if reuse else 0)
            operands = raw_kv
        for port in op.input_ports:
            if port.port_name == "query" and port.onchip_ub_resident:
                q_bytes = 0
        memory("query", q_bytes)
        for port in op.input_ports:
            if port.port_name == "attention_mask" and spec.causal and (not qfa or max_query > 1):
                memory("attention_mask", port.physical_bytes, vector=True)
        k_operand = (operands * spec.head_dim) // (spec.head_dim + spec.v_head_dim)
        compute("qk", cube=2 * pairs * spec.head_dim,
                mte1_bytes=int(row_visits * spec.head_dim * elem_bytes) + k_operand)
        # ARCH22 routes score, probability, and PV handoffs through a GM workspace.
        gm_workspace = not arch.has_l0c_to_ub
        probability = int(pairs * elem_bytes)
        if gm_workspace:
            score_tile = _FIA_TILE * s2 * 4
            workspace_fits_l2 = arch.aic_count * score_tile * 2 <= l2_capacity
            memory("score_fixpipe", score, write=True, hit=score if workspace_fits_l2 else 0, fixpipe=True)
            memory("score_workspace_read", score, vector=True, hit=score if workspace_fits_l2 else 0)
        else:
            compute("score_fixpipe", fixpipe_bytes=score)
        compute("online_softmax", vector=5 * pairs + 4 * row_visits)
        if gm_workspace:
            memory("probability_workspace_write", probability, write=True,
                   hit=probability if workspace_fits_l2 else 0)
            memory("probability_workspace_read", probability, hit=probability if workspace_fits_l2 else 0)
        else:
            compute("probability_to_l1", mte3_bytes=probability)
        compute("pv", cube=2 * pairs * spec.v_head_dim, mte1_bytes=probability + operands - k_operand)
        if gm_workspace:
            memory("pv_fixpipe", partial, write=True, hit=partial if workspace_fits_l2 else 0, fixpipe=True)
            memory("partial_workspace_read", partial, vector=True, hit=partial if workspace_fits_l2 else 0)
        else:
            compute("pv_fixpipe", fixpipe_bytes=partial)
        compute("normalize", vector=spec.v_head_dim * (2 * row_visits + q_rows))
        memory("output", out_bytes + lse_bytes, write=True)
        comm = op.declared_work.hccl_bytes
        link_us = 0.0
        if comm:
            group = op.hccl_group
            if group is None or group.fabric_tier is None or group.effective_rank_peak_gbps <= 0:
                raise ValueError("attention_communication_requires_resolved_fabric_group")
            compute("context_parallel_exchange", hccl_bytes=comm)
            link_us = comm / (group.effective_rank_peak_gbps * 1000)
        ports = op.output_ports or (TensorPortContract(
            "output", "TND", spec.output_dtype,
            (spec.query_tokens, spec.num_q_heads, spec.v_head_dim),
            (spec.query_tokens, spec.num_q_heads, spec.v_head_dim), out_bytes, out_bytes,
        ),)
        if spec.return_lse and all(port.port_name != "lse" for port in ports):
            shape = (spec.query_tokens, spec.num_q_heads)
            ports += (TensorPortContract("lse", "ND", "fp32", shape, shape, lse_bytes, lse_bytes),)
        total = _total(stages, precision)
        copied = tuple(access for stage in stages for access in stage.hbm_accesses)
        hits = sum(access.hit_bytes for access in copied)
        misses = sum(access.miss_bytes for access in copied)
        memory_delta = MemoryFootprintDelta(
            workspace_peak_bytes=op.workspace_bytes, l2_hit_bytes=hits, l2_miss_bytes=misses,
            hbm_read_bytes=int(total.hbm_read_bytes), hbm_write_bytes=int(total.hbm_write_bytes),
        )
        capture = op.capture_eligibility or CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode,
            "eager_host_dispatch" if op.capture_mode == "eager" else "aclgraph_replay",
        )
        setup_us = (hw.primitive_band("P02_load_data", "setup_ns") or 0.0) / 1000 if pairs else 0.0
        cube_us = total.total_aic_flops / (hw.native_cube_peak_tflops(precision) * 1e6) if pairs else 0.0
        vector_us = total.vector_time_us(dict(hw.vector_peaks_tflops))
        read_us = total.hbm_read_bytes / (arch.hbm_read_gbps * 1000)
        write_us = total.hbm_write_bytes / (arch.hbm_write_gbps * 1000)
        hbm_us = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
        compute_us = max(cube_us, vector_us)
        bound = TheoreticalLowerBound(compute_us, hbm_us, link_us, setup_us,
                                      l_star_us=max(compute_us, hbm_us, link_us, setup_us))
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "MIX", capture, bound, hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage,
            op.stream_overlap or StreamOverlapContract(op.stream_id, "compute_main"),
            emitted_ports=ports, stages=tuple(stages),
            sync_edges=tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in zip(stages, stages[1:], strict=False)),
            floor=LowerBoundFloor(setup_ms=setup_us / 1000, provenance="hardware_invocation"),
            memory_delta=memory_delta, useful_flops=((precision, 2 * useful * (spec.head_dim + spec.v_head_dim)),),
        )


ATTENTION_LEAF_DESCRIPTOR = LeafKernelDescriptor(
    "attention", frozenset({"attention"}),
    frozenset({"fused_infer_attention_score", "gqa_int8_nz_gather_bf16_fia", "qfa_mxfp8_tnd", "qfa_mxfp8_n2tgd"}),
    _AttentionPhysics(),
    upstream_sources=("vllm_ascend/attention/attention_v1.py", "vllm_ascend/attention/attention_c8_mxfp.py"),
)
