# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Track A MLA physics and sparse prefill envelopes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise
from math import ceil, lcm
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import ResourceKey
from mindie_agent.sim.ir.cache_abi import PAIRED_SFA_FLOAT_RECIPE
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DeliveryTerm,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    StageRole,
    SyncEdge,
    fabric_pipe_work,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaParams, PagedAttentionParams
from mindie_agent.sim.ir.op_enums import BindingOrigin
from mindie_agent.sim.ir.physical_plan import KernelVariant, PhysicalKernelOp, PlanCaptureMode
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.prediction.operators.attention.tiling import selected_widths
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import tier_port_key
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import (
    MlaOperandPorts,
    OperandParts,
    PagedMlaPhysics,
    contiguous_mla_traffic,
    mla_operand_port,
    mla_stage_work,
    tile_stage_share,
    uses_arch35_mla_datapath,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_host_v2 import (
    ARCH35_MLA_PLANE_COPY_CALLS,
    CUBE_FACE_ROWS,
    FD_SOFTMAX_STATE_SCALARS,
    _FiaHostPlan,
    align_bytes,
    ceil_div,
    fixpipe_rectangle_bytes,
    mla_decode_matrix,
    mla_mx_cache,
    mla_mx_cohorts,
    mla_pairs,
    mla_precision,
    mla_vector_caps,
    resolve_fia_host_plan,
    sparse_mla_pipeline,
)
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

from .geometry import (
    _FP32_BYTES,
    _SOFTMAX_OPS_PER_SCORE,
    _Geometry,
)

_SPLIT_MERGE_OPS_PER_VALUE: Final = 3
_SPLIT_MERGE_SCALAR_OPS_PER_HEAD: Final = 6

_DCP_GATHER = "universal_dcp_query_gather"
_PCP_GATHER = "dsv41_pcp_c2_ring_gather"
_DEFERRED_PRIMITIVES = ("superkernel", "load3d", "nddma", "dcci", "updatablegraph", "sqcq")
_FIA_SYMBOLS = frozenset(
    template.abi_id for name in (
        "FusedInferAttentionScore", "FusedInferAttentionScoreV2",
        "FusedInferAttentionScoreV3", "FusedInferAttentionScoreV4",
    ) if (template := lookup_abi_signature(name=name)) is not None
)
_IMPLEMENTATIONS = frozenset({"mla_prefill", "mla_decode"})
_UPSTREAM_SOURCES = (
    SourceRef("vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb", "vllm_ascend/attention/mla_v1.py", "f7f672e001651a748d2e88ef0f36797ef78db63321ac657f1c7a944c0f561c22"),
    SourceRef("vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb", "vllm_ascend/attention/context_parallel/dsa_v41_cp.py", "c1fc6cfbdf9d151ff0587709a3a448ec434025dc78c23bf3956b8954f8cfdb14"),
)
_INT32_BYTES = int(dtype_bytes("int32"))
_CUBE_K_FRACTAL_BYTES = 32
_FLOPS_PER_MAC = 2
_MS_PER_SECOND = 1_000
_US_PER_SECOND = 1_000_000
_NS_PER_MS = 1_000_000
_NS_PER_SECOND = _NS_PER_MS * _MS_PER_SECOND
_BYTES_PER_GB = 1_000_000_000
_BYTES_PER_GB_PER_US = _BYTES_PER_GB / _US_PER_SECOND
_BYTES_PER_GB_PER_MS = _BYTES_PER_GB / _MS_PER_SECOND
_NATIVE_FP8 = frozenset({"fp8_e4m3", "fp8_e5m2"})
_AIVS_PER_CUBE_OWNER = 2
_FIA_MLA_KV_SLOTS = 3
_FIA_MLA_NOPE_WIDTH = 512
_FIA_MLA_ROPE_WIDTH = 64
_FIA_MLA_L0_PANEL = 128
_FIA_MLA_FULLQUANT_L0_PANEL = 256
_FIA_MLA_FULLQUANT_MAX_QUERY = 16
_FIA_MLA_SOFTMAX_UPDATE_OPS = 4
_FIA_MLA_FD_ROWS = 8
_FIA_MLA_FD_COPY_CALLS = 3  # Max, sum and PV for each split.
_FIA_MLA_DENSE_LAYOUTS = frozenset({"ND", "BSND", "BNSD", "TND"})
_DEFAULT_HISTORY_PAGE_SIZE = 128
_PAIRED_SFA_LSE_WORDS: Final = 2


@dataclass(frozen=True, slots=True)
class _Communication:
    stages: tuple[LeafStageSpec, ...] = ()
    physical_floor_us: float = 0
    wire_bytes: float = 0


def _communication(g: _Geometry, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> _Communication:
    cp = (g.spec.cp.value if g.spec.cp.present else None)
    if cp is None or not g.spec.query_tokens:
        return _Communication()
    flags = op.abi_binding.active_feature_flags
    pcp = cp.pcp_degree > 1 and g.spec.phase in {"prefill", "mixed"} and _PCP_GATHER in flags
    dcp = cp.dcp_degree > 1 and g.spec.phase != "prefill" and _DCP_GATHER in flags
    if not (pcp or dcp):
        return _Communication()
    group = (op.hccl_group.value if op.hccl_group.present else None)
    degree = cp.pcp_degree if pcp else cp.dcp_degree
    if (group is None or group.fabric_tier == "infer" or len(group.ranks) != degree
            or len(set(group.ranks)) != degree or g.rank not in group.ranks):
        raise ValueError(f"mla_context_parallel_group_missing:{op.occurrence_key}")
    pcp_rows = sum(cp.pcp_rank_q_lens) if cp.pcp_rank_q_lens else g.spec.query_tokens
    pcp_row_bytes = (g.mx.latent + g.mx.rope + g.mx.groups if g.mx else
                     ceil((g.mla.kv_lora_rank + g.mla.qk_rope_head_dim) * dtype_bytes(g.spec.kv_dtype)))
    payload = g.query_bytes * (degree - 1) if dcp else pcp_rows * pcp_row_bytes * (degree - 1)
    if payload <= 0:
        raise ValueError(f"mla_context_parallel_payload_missing:{op.occurrence_key}")
    if not hw.fabric.present:
        raise ValueError(f"mla_context_parallel_fabric_missing:{group.fabric_tier}")
    fabric = hw.fabric.value
    tier_entry = fabric.tier(group.fabric_tier)
    if not tier_entry.found:
        raise ValueError(f"mla_context_parallel_fabric_missing:{group.fabric_tier}")
    tier = tier_entry.value
    rank_index = group.ranks.index(g.rank)
    next_rank = group.ranks[(rank_index + 1) % degree]
    prev_rank = group.ranks[(rank_index - 1) % degree]
    ports = (
        tier_port_key(tier, g.rank, next_rank, fabric.ranks_per_node, "tx"),
        tier_port_key(tier, g.rank, prev_rank, fabric.ranks_per_node, "rx"),
    )
    physical = group.effective_rank_peak_gbps or tier.aggregate_physical_peak_gbps(degree)
    wire_peak = min(physical, tier.physical_peak_gbps * tier.rails)
    service = min(physical, tier.service_bw_gbps * tier.rails)
    measured = hw.primitive_band("P18_hccl_collective_band", "startup_blocked_ns", mode=group.fabric_tier)
    propagation = (tier.latency_us + tier.switch_hops * tier.switch_hop_latency_us) / _MS_PER_SECOND
    startup = max(propagation, measured.value / _NS_PER_MS) if measured.found else propagation
    name = "pcp_c2_ring_gather" if pcp else "dcp_query_gather"
    rate = service * _BYTES_PER_GB_PER_MS
    transfer = LeafStageSpec(
        name, ResourceWorkTerms(extended=(
            fabric_pipe_work("hccl_tx", payload, ports[0]), fabric_pipe_work("hccl_rx", payload, ports[-1]),
        )),
        caps=(PipeCapTerm("link", rate), *(PipeCapTerm(ResourceKey(p.engine_resource_name), rate) for p in ports)),
        deliveries=(DeliveryTerm("hccl_tx_bytes", payload), DeliveryTerm("hccl_rx_bytes", payload)),
    )
    return _Communication((g.stage(name + "_startup", latency_ms=startup), transfer), payload / (wire_peak * _BYTES_PER_GB_PER_US), payload)


def _absorbed_decode_stages(
    g: _Geometry, op: PhysicalKernelOp, hw: ResolvedHardwareEnv, precision: ComputePrecision,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], int]:
    spec, mla, arch = g.spec, g.mla, (hw.microarch.value if hw.microarch.present else None)
    assert arch is not None
    active = tuple((q, kv, min(kv, spec.window_size + (q - 1 if spec.causal else 0))
                    if spec.window_size else kv) for q, kv in g.sequences if q)
    kv_elem = dtype_bytes(spec.kv_dtype)
    # FIA operands expose distinct latent and RoPE cache planes. Each plane
    # starts its own copy and the latent load is shared by QK and PV.
    row_bytes = (ceil(mla.kv_lora_rank * kv_elem), ceil(mla.qk_rope_head_dim * kv_elem))
    page_size = 0
    if spec.paged.present and (g.mx or spec.paged.value.block_table or spec.paged.value.block_table_cols):
        page_size = spec.paged.value.page_size
        if page_size <= 0:
            raise ValueError("mla_page_size_must_be_positive")
    aics = (op.stream_overlap.value.aic_core_partition if op.stream_overlap.present else ()) or tuple(range(arch.aic_count))
    aivs = op.stream_overlap.value.aiv_core_partition if op.stream_overlap.present else ()
    fetch_placement = (PipePlacement("mte2_aiv", aivs),) if aivs else ()
    copy_caps = []
    if read_rate := (measurement.value if (measurement := hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s")).found else None):
        copy_caps.append(PipeCapTerm("hbm_r", read_rate / _MS_PER_SECOND))
    if load_rate := (measurement.value if (measurement := hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core")).found else None):
        copy_caps.append(PipeCapTerm("mte2_aiv", load_rate * (len(aivs) or arch.aiv_count) / _MS_PER_SECOND))
    q_elem, out_elem = dtype_bytes(spec.query_dtype), dtype_bytes(spec.output_dtype)
    convert = mla_precision(spec.kv_dtype) != precision
    stages: list[LeafStageSpec] = []
    edges: list[SyncEdge] = []
    fetches: list[str] = []
    values: list[str] = []
    score_count = peak_fetch_bytes = 0
    for index, (q, kv, visible) in enumerate(active):
        suffix = f"_{index}" if index else ""
        rows = q * g.heads
        scores = mla_pairs(q, kv, spec.causal, spec.window_size) * g.heads
        score_count += scores
        page_entries = ceil_div(kv, page_size) - (kv - visible) // page_size if page_size else 0
        query = g.operands.query_parts(ceil(rows * g.qk_width * q_elem), ceil(rows * mla.qk_rope_head_dim * q_elem))
        table_port = mla_operand_port(g.operands.inputs, "block_table", "page_table")
        cache = g.operands.cache_planes(visible * row_bytes[0], visible * row_bytes[1])
        reads = (*g.transfers("read", query), *(access for part in (*cache, (page_entries * _INT32_BYTES, table_port))
                                               for access in g.transfers("read", (part,))))
        if g.mx:
            reads = (*g.transfers("read", query), *g.mx.reads(((kv - visible, visible, 1),), g.rank, arch, page_size),
                     *g.transfers("read", ((page_entries * _INT32_BYTES, table_port),)))
        conversion = g.mx.dequant_ops(visible) if g.mx else visible * g.qk_width if convert else 0
        fetch = LeafStageSpec(
            "attention_fetch" + suffix,
            ResourceWorkTerms(
                aiv_ops_by_dtype=(("fp32", conversion),) if conversion else (),
                hbm_read_bytes=sum(access.dram_service_bytes for access in reads),
                mte3_bytes=ceil(visible * g.qk_width * q_elem) if g.mx else 0,
            ),
            caps=tuple(copy_caps), placement=fetch_placement, hbm_accesses=reads,
        )
        if g.mx:
            owners = (aivs or tuple(range(arch.aiv_count)))[:min(len(aics) * _AIVS_PER_CUBE_OWNER, visible)]
            fetch = replace(
                fetch,
                placement=(PipePlacement("aiv", owners), PipePlacement("mte2_aiv", owners), PipePlacement("mte3", owners)),
            )
        peak_fetch_bytes = max(peak_fetch_bytes, sum(access.aligned_bytes for access in reads))
        qk = mla_decode_matrix("attention_qk" + suffix, rows, visible, g.qk_width, precision, hw, aics)
        pv = mla_decode_matrix("attention_pv" + suffix, rows, g.value_width, visible, precision, hw, aics)
        output = g.operands.output_parts(ceil(rows * g.value_width * out_elem), rows * _FP32_BYTES * spec.return_lse)
        sequence = (
            fetch, qk, g.stage("attention_softmax" + suffix, vector=scores * _SOFTMAX_OPS_PER_SCORE),
            pv, g.stage("attention_output" + suffix, accesses=g.transfers("write", output)),
        )
        stages.extend(sequence)
        edges.extend(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(sequence))
        fetches.append(fetch.stage_id)
        values.append(pv.stage_id)
    # Stream L1/L0 operand tiles while prefetching other sequences into shared L2.
    # Reserve space for the largest sequence in every slot. PV releases its slot.
    l2_bytes = int(arch.l2_bytes * arch.l2_effective_fraction)
    prefetch_slots = max(1, l2_bytes // peak_fetch_bytes)
    edges.extend(SyncEdge(src, dst) for src, dst in pairwise(fetches))
    edges.extend(SyncEdge(values[index - prefetch_slots], fetches[index])
                 for index in range(prefetch_slots, len(fetches)))
    return tuple(stages), tuple(edges), _FLOPS_PER_MAC * score_count * (g.qk_width + g.value_width)


@dataclass(frozen=True, slots=True)
class _FiaWork:
    """Device-wide useful traffic and the longest private owner streams."""

    q_bytes: int
    kv_bytes: int
    index_bytes: int
    rows_visited: int
    score_elements: int
    value_elements: int
    qk_cells: int
    pv_cells: int
    qk_lhs: int
    qk_rhs: int
    pv_lhs: int
    pv_rhs: int
    score_fixpipe: int
    value_fixpipe: int
    max_depth: int
    max_commands: int
    peak_qk: int
    peak_pv: int
    peak_softmax: int
    peak_visits: int
    peak_kv: int
    kv_extent: tuple[int, ...]
    mx_spans: tuple[tuple[int, int, int], ...]


def _fia_work(
    g: _Geometry, host: _FiaHostPlan, page_size: int, operand_row_bytes: int, latent_elem: float, kv_fractal: int,
) -> _FiaWork:
    """Count only visible S2 tiles and preserve each core's paired vector tails."""
    latent = g.mla.kv_lora_rank
    q_bytes = kv_bytes = index_bytes = rows_visited = score_elements = value_elements = 0
    qk_cells = pv_cells = qk_lhs = qk_rhs = pv_lhs = pv_rhs = score_fixpipe = value_fixpipe = 0
    max_depth = max_commands = 0
    page_tile_period = lcm(page_size, host.s2_tile)
    kv_extent = [0] * len(g.sequences)
    mx_spans: list[tuple[int, int, int]] = []
    peak_qk = peak_pv = peak_softmax = peak_visits = peak_kv = 0
    for segments in host.core_slices:
        depth = commands = vec_cells = vec_visits = 0
        before_qk, before_pv, before_kv = qk_cells, pv_cells, kv_bytes
        for sequence, m_block, first, count in segments:
            q, kv = g.sequences[sequence]
            row_start = m_block * host.m_tile
            rows = min(host.m_tile, q * g.heads - row_start)
            # The mask clips the final S2 tile after the last query in this M block.
            max_key = kv - q + ceil_div(row_start + rows, g.heads) if g.spec.causal else kv
            start = first * host.s2_tile
            stop = min(kv, (first + count) * host.s2_tile, align_bytes(max_key, host.s2_tile))
            if stop <= start:
                continue
            keys = stop - start
            tiles = ceil_div(keys, host.s2_tile)
            padded_rows = align_bytes(rows, CUBE_FACE_ROWS)
            depth += tiles
            q_bytes += rows * operand_row_bytes
            kv_bytes += keys * operand_row_bytes
            if g.mx:
                mx_spans.append((start, keys, 1))
            vec_cells += ceil_div(rows, _AIVS_PER_CUBE_OWNER) * keys
            vec_visits += ceil_div(rows, _AIVS_PER_CUBE_OWNER) * tiles
            kv_extent[sequence] = max(kv_extent[sequence], stop)
            if page_size:
                pages = ceil_div(stop, page_size) - start // page_size
                # Each plane copy ends at a page or S2 boundary. Count coincident ends once.
                common_ends = (stop - 1) // page_tile_period - start // page_tile_period
                page_commands = pages + tiles - 1 - common_ends
                commands += page_commands
                index_bytes += page_commands * _INT32_BYTES
            else:
                commands += tiles
            rows_visited += rows * tiles
            score_elements += rows * keys
            value_elements += rows * tiles * latent
            full, tail = divmod(keys, host.s2_tile)
            score_fixpipe += full * fixpipe_rectangle_bytes(rows, host.s2_tile) + fixpipe_rectangle_bytes(rows, tail)
            value_fixpipe += tiles * fixpipe_rectangle_bytes(rows, latent)
            qk_cells += padded_rows * align_bytes(keys, CUBE_FACE_ROWS)
            pv_cells += padded_rows * align_bytes(keys, kv_fractal)
            qk_lhs += padded_rows * tiles * operand_row_bytes
            qk_rhs += align_bytes(keys, CUBE_FACE_ROWS) * operand_row_bytes
            pv_lhs += ceil(align_bytes(keys, kv_fractal) * padded_rows * latent_elem)
            pv_rhs += ceil(align_bytes(keys, kv_fractal) * latent * latent_elem)
        peak_qk = max(peak_qk, qk_cells - before_qk)
        peak_kv = max(peak_kv, kv_bytes - before_kv)
        peak_pv = max(peak_pv, pv_cells - before_pv)
        peak_softmax = max(peak_softmax, vec_cells * _SOFTMAX_OPS_PER_SCORE + vec_visits * _FIA_MLA_SOFTMAX_UPDATE_OPS)
        peak_visits = max(peak_visits, vec_visits)
        max_depth = max(max_depth, depth)
        max_commands = max(max_commands, commands)
    return _FiaWork(
        q_bytes=q_bytes, kv_bytes=kv_bytes, index_bytes=index_bytes, rows_visited=rows_visited,
        score_elements=score_elements, value_elements=value_elements, qk_cells=qk_cells,
        pv_cells=pv_cells, qk_lhs=qk_lhs, qk_rhs=qk_rhs, pv_lhs=pv_lhs, pv_rhs=pv_rhs,
        score_fixpipe=score_fixpipe, value_fixpipe=value_fixpipe, max_depth=max_depth,
        max_commands=max_commands, peak_qk=peak_qk, peak_pv=peak_pv, peak_softmax=peak_softmax,
        peak_visits=peak_visits, peak_kv=peak_kv, kv_extent=tuple(kv_extent), mx_spans=tuple(mx_spans),
    )


class _LoadMode(StrEnum):
    COLD = "mte2_aic_dram"
    L0A = "mte1_l0a"
    L0B = "mte1_l0b"
    L0B_TRANSPOSE = "mte1_l0b_transpose"


def _fia_fetch(
    g: _Geometry, host: _FiaHostPlan, w: _FiaWork, arch: DieMicroarchSpec, aics: tuple[int, ...],
    operand_row_bytes: int, rope_row: int, full_quant: bool, load_ms: float,
) -> LeafStageSpec:
    """Weight misses and L2 replays on the same GM-to-L1 port."""
    unique_kv = sum(w.kv_extent) * operand_row_bytes
    unique_query = g.spec.query_tokens * g.heads * operand_row_bytes
    query_reuse = unique_kv + unique_query <= arch.l2_bytes * arch.l2_effective_fraction
    # The nonquant tiler disables KV caching when GS1 occupies at most one M tile.
    kv_reuse = query_reuse and (full_quant or max(q for q, _ in g.sequences) * g.heads > host.m_tile)
    q_cold, kv_cold = min(w.q_bytes, unique_query), min(w.kv_bytes, unique_kv)
    q_reload, kv_reload = w.q_bytes - q_cold, w.kv_bytes - kv_cold
    table_port = mla_operand_port(g.operands.inputs, "block_table", "page_table")
    transfers = (
        (g.operands.query_parts(q_cold, q_cold // operand_row_bytes * rope_row), False),
        (() if g.mx else g.operands.cache_parts(kv_cold, kv_cold // operand_row_bytes * rope_row), False),
        (g.operands.query_parts(q_reload, q_reload // operand_row_bytes * rope_row), query_reuse),
        (() if g.mx else g.operands.cache_parts(kv_reload, kv_reload // operand_row_bytes * rope_row), kv_reuse),
        (((w.index_bytes, table_port),), False),
    )
    accesses = tuple(access for parts, hit in transfers for access in g.transfers("read", parts, hit=hit, pipe="mte2_aic"))
    miss_bytes = sum(a.miss_bytes for a in accesses)
    hit_bytes = sum(a.hit_bytes for a in accesses)
    fetch_caps: tuple[PipeCapTerm, ...] = ()
    if miss_bytes:
        # The same MTE2 issues cold tile reads and L2 replays for both
        # planes. Weight the two service modes by their bytes on that pipe.
        cold_bps = next((rate for mode, rate in arch.service_mode_rates_per_s if mode == _LoadMode.COLD.value), None)
        if cold_bps:
            hit_bps = arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(bound_active_units) if (bound_active_units := len(aics)) is not None else Slot())
            cold_bps = min(hit_bps, cold_bps)
            service_s = miss_bytes / cold_bps + hit_bytes / hit_bps
            fetch_caps = (PipeCapTerm("mte2_aic", (miss_bytes + hit_bytes) / (service_s * _MS_PER_SECOND)),)
    commands = w.max_depth if g.mx else w.max_commands * ARCH35_MLA_PLANE_COPY_CALLS
    return LeafStageSpec(
        "attention_fetch", ResourceWorkTerms(hbm_read_bytes=miss_bytes), hbm_accesses=accesses, caps=fetch_caps,
        placement=(PipePlacement("mte2_aic", aics),), latency_ms=commands * load_ms,
    )


def _fia_partials(
    g: _Geometry, hw: ResolvedHardwareEnv, host: _FiaHostPlan, aivs: tuple[int, ...], load_ms: float, flag_ms: float,
) -> tuple[tuple[LeafStageSpec, ...], int]:
    """Publish and merge split rows before issuing the final output write."""
    latent = g.mla.kv_lora_rank
    partial_bytes = 0
    stages: tuple[LeafStageSpec, ...] = ()
    if host.fd_enabled:
        partial_rows = sum(min(host.m_tile, g.sequences[seq][0] * g.heads - m * host.m_tile) * splits
                           for (seq, m), splits in host.row_splits.items() if splits > 1)
        partial_bytes = partial_rows * (latent + FD_SOFTMAX_STATE_SCALARS) * _FP32_BYTES
        sync_ms = (hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0)) / _NS_PER_MS
        reducer_count = min(len(aivs), len(host.fd_reducers))
        # A reducer copies sum and max per split, then streams the FP32 PV rectangles.
        reducer_depth = max(sum(ceil_div(rows, _FIA_MLA_FD_ROWS) * splits for _, _, _, rows, splits in tasks)
                            for tasks in host.fd_reducers)
        fd_read = g.stage("attention_fd_reduce", read=partial_bytes,
                          vector=partial_rows * (_FLOPS_PER_MAC * latent + _SPLIT_MERGE_SCALAR_OPS_PER_HEAD),
                          latency_ms=reducer_depth * (_FIA_MLA_FD_COPY_CALLS * load_ms + flag_ms))
        stages += (
            replace(g.stage("attention_fd_write", write=partial_bytes), placement=(PipePlacement("mte3", aivs),)),
            g.stage("attention_fd_barrier", latency_ms=sync_ms),
            replace(fd_read, caps=mla_vector_caps(hw, partial_rows / max(
                sum(rows * splits for _, _, _, rows, splits in tasks) for tasks in host.fd_reducers)),
                    placement=(PipePlacement("mte2_aiv", aivs[:reducer_count]),
                                        PipePlacement("aiv", aivs[:reducer_count]))),
        )
    return stages, partial_bytes


def _arch35_fia_stages(
    g: _Geometry, op: PhysicalKernelOp, hw: ResolvedHardwareEnv, precision: ComputePrecision,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], tuple[tuple[ComputePrecision, int], ...], int]:
    """Price Arch35 MLA's (B, GS1, S2) slices and the on-device FD reduction."""
    arch, paged = (hw.microarch.value if hw.microarch.present else None), (g.spec.paged.value if g.spec.paged.present else None)
    assert arch is not None
    page_size = paged.page_size if paged is not None else 0
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    aics = stream.aic_core_partition or tuple(range(arch.aic_count))
    aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    host = resolve_fia_host_plan(sequences=g.sequences, physical_heads=g.heads, aic_count=len(aics),
                                 is_arch35=True, paged=bool(page_size), page_size=page_size,
                                 s2_tile=paged.s2_base_size if paged else None, causal=g.spec.causal,
                                 kv_splits=paged.kv_splits if paged else 1)
    aics = aics[:host.used_cores]
    aivs = (
        tuple(unit for unit in aivs if unit // _AIVS_PER_CUBE_OWNER in aics)
        or aivs[:len(aics) * _AIVS_PER_CUBE_OWNER]
    )
    cube = (PipePlacement("aic", aics), PipePlacement("mte1", aics), PipePlacement("fixpipe", aics))
    vector = (PipePlacement("aiv", aivs), PipePlacement("mte3", aivs))
    full_quant = precision in _NATIVE_FP8
    latent_elem = dtype_bytes(precision)
    # The full-quant template accumulates a separate BF16 RoPE MMAD into the
    # FP8 NoPE result and reuses the latent operand in PV.
    rope_elem = dtype_bytes("bf16") if full_quant else latent_elem
    latent, rope = g.mla.kv_lora_rank, g.mla.qk_rope_head_dim
    operand_row_bytes = ceil(latent * latent_elem + rope * rope_elem)
    kv_fractal = int(_CUBE_K_FRACTAL_BYTES / latent_elem)
    w = _fia_work(g, host, page_size, operand_row_bytes, latent_elem, kv_fractal)

    qk_work: tuple[tuple[ComputePrecision, float], ...] = (
        (precision, _FLOPS_PER_MAC * w.qk_cells * (latent if full_quant else latent + rope)),
    )
    if full_quant and rope:
        qk_work += (("bf16", _FLOPS_PER_MAC * w.qk_cells * rope),)
    pv_work = ((precision, _FLOPS_PER_MAC * w.pv_cells * latent),)
    setup_ms = (hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0.0)) / _NS_PER_MS
    handoff_ms = (hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0.0)) / _NS_PER_MS
    load_ms = (hw.primitive_band("P02_load_data", "setup_ns").value_or(0.0)) / _NS_PER_MS
    flag_ms = (hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0.0)) / _NS_PER_MS
    # MM1 loads both operands for each K panel. MM2 holds P in L0A
    # and streams one V load per output panel.
    panel = _FIA_MLA_FULLQUANT_L0_PANEL if full_quant else _FIA_MLA_L0_PANEL
    qk_panels = ceil_div(latent, panel) + bool(rope) if full_quant else ceil_div(latent + rope, panel)
    pv_loads = 1 + ceil_div(latent, panel)
    publish_ms = setup_ms + handoff_ms
    # Both UB destinations receive FP32. P03's input-side rate counts
    # accumulator bytes whereas the output-side rate counts narrowed bytes.
    fixpipe_rate_band = hw.primitive_band("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic")
    fixpipe_rate = fixpipe_rate_band.value if fixpipe_rate_band.found else None
    fixpipe_caps = (PipeCapTerm("fixpipe", fixpipe_rate * len(aics) / _MS_PER_SECOND),) if fixpipe_rate else ()
    modes = dict(arch.service_mode_rates_per_s)
    owner_fraction = len(aics) / arch.aic_count
    l0a_bps = modes[_LoadMode.L0A] * owner_fraction if _LoadMode.L0A in modes else 0.0
    l0b_bps = modes[_LoadMode.L0B] * owner_fraction if _LoadMode.L0B in modes else 0.0
    transpose_bps = modes[_LoadMode.L0B_TRANSPOSE] * owner_fraction if _LoadMode.L0B_TRANSPOSE in modes else 0.0

    def l0_caps(lhs: int, rhs: int, rhs_bps: float) -> tuple[PipeCapTerm, ...]:
        if not (l0a_bps and rhs_bps and lhs + rhs):
            return ()
        # Both operands share the MTE1 command pipe.
        return (PipeCapTerm("mte1", (lhs + rhs) / ((lhs / l0a_bps + rhs / rhs_bps) * _MS_PER_SECOND)),)

    publish_latency_ms = w.max_depth * (publish_ms + flag_ms)
    mx_stages: tuple[LeafStageSpec, ...] = ()
    if g.mx:
        mx_reads = g.mx.reads(w.mx_spans, g.rank, arch, page_size)
        mx_rows = sum(count for _, count, _ in w.mx_spans)
        # A fixed AIV pair owns each segment. A short final split
        # cannot donate either AIV to its neighbour's dequantization.
        vec_lanes = len(aivs) * w.kv_bytes / (len(aics) * w.peak_kv)
        cold = hw.cold_aic_hbm_bw(len(aics))
        caps = (PipeCapTerm("hbm_r", cold.value / _MS_PER_SECOND),) if cold.found else ()
        mx_stages = (
            LeafStageSpec("attention_mx_load", ResourceWorkTerms(
                hbm_read_bytes=sum(access.dram_service_bytes for access in mx_reads)),
                placement=(PipePlacement("mte2_aiv", aivs),), caps=caps, hbm_accesses=mx_reads,
                latency_ms=w.max_commands * len(mx_reads) * load_ms),
            LeafStageSpec("attention_mx_antiquant", ResourceWorkTerms(
                aiv_ops_by_dtype=(("fp32", g.mx.dequant_ops(mx_rows)),), mte3_bytes=mx_rows * operand_row_bytes),
                placement=vector, caps=mla_vector_caps(hw, vec_lanes), latency_ms=w.max_depth * (handoff_ms + flag_ms)),
        )
    softmax_ops = w.score_elements * _SOFTMAX_OPS_PER_SCORE + w.rows_visited * _FIA_MLA_SOFTMAX_UPDATE_OPS
    # NoPE and RoPE are separate GM copies before MM1 can acquire the KV slot.
    body = (
        _fia_fetch(g, host, w, arch, aics, operand_row_bytes, ceil(rope * rope_elem), full_quant, load_ms),
        *mx_stages,
        LeafStageSpec("attention_qk", ResourceWorkTerms(aic_flops=qk_work, mte1_bytes=w.qk_lhs + w.qk_rhs),
                      caps=(*l0_caps(w.qk_lhs, w.qk_rhs, l0b_bps), PipeCapTerm("aic", w.qk_cells / (arch.aic_count * w.peak_qk))),
                      placement=cube,
                      latency_ms=w.max_depth * qk_panels * (2 * load_ms + flag_ms)),
        LeafStageSpec("attention_score_publish", ResourceWorkTerms(fixpipe_bytes=w.score_fixpipe),
                      caps=fixpipe_caps, placement=cube, latency_ms=publish_latency_ms),
        LeafStageSpec("attention_softmax", ResourceWorkTerms(aiv_ops_by_dtype=(
            ("fp32", softmax_ops),
        )), placement=vector, caps=mla_vector_caps(hw, softmax_ops / w.peak_softmax)),
        LeafStageSpec("attention_probability_publish", ResourceWorkTerms(mte3_bytes=ceil(w.score_elements * latent_elem)),
                      placement=vector, latency_ms=w.max_depth * (handoff_ms / 2 + flag_ms)),
        LeafStageSpec("attention_pv", ResourceWorkTerms(aic_flops=pv_work, mte1_bytes=w.pv_lhs + w.pv_rhs),
                      caps=(*l0_caps(w.pv_lhs, w.pv_rhs, transpose_bps), PipeCapTerm("aic", w.pv_cells / (arch.aic_count * w.peak_pv))),
                      placement=cube,
                      latency_ms=w.max_depth * (pv_loads * load_ms + (pv_loads - 1) * flag_ms)),
        LeafStageSpec("attention_value_publish", ResourceWorkTerms(fixpipe_bytes=w.value_fixpipe),
                      caps=fixpipe_caps, placement=cube, latency_ms=publish_latency_ms),
        LeafStageSpec("attention_update", ResourceWorkTerms(aiv_ops_by_dtype=(
            ("fp32", w.value_elements * _FLOPS_PER_MAC + w.rows_visited),)), placement=vector,
                      caps=mla_vector_caps(hw, w.rows_visited / w.peak_visits)),
    )
    stages, partial_bytes = _fia_partials(g, hw, host, aivs, load_ms, flag_ms)
    rows = g.spec.query_tokens * g.heads
    output = g.operands.output_parts(ceil(rows * latent * dtype_bytes(g.spec.output_dtype)), rows * _FP32_BYTES * g.spec.return_lse)
    scores = g.heads * sum(mla_pairs(q, kv, g.spec.causal, g.spec.window_size) for q, kv in g.sequences)
    useful: tuple[tuple[ComputePrecision, int], ...] = (
        (precision, _FLOPS_PER_MAC * scores * (latent + (latent if full_quant else g.qk_width))),
    )
    if full_quant and rope:
        useful += (("bf16", _FLOPS_PER_MAC * scores * rope),)
    epilogue = (*stages, g.stage("attention_output", accesses=g.transfers("write", output)))
    # The rotating L1 KV/P slots stay live from MM1 through MM2.
    slots = max(1, min(w.max_depth, _FIA_MLA_KV_SLOTS))
    if (g.mx and slots > 1 and len(w.mx_spans) == len(aics) and len(set(w.mx_spans)) == 1
            and w.mx_spans[0][0] == 0 and page_size and host.s2_tile % page_size == 0
            and not host.fd_enabled and all(q == 1 for q, _ in g.sequences) and g.heads <= host.m_tile):
        cohorts = mla_mx_cohorts(
            body, g.mx, arch, g.rank, slots=slots, page=page_size, tile=host.s2_tile, tokens=w.mx_spans[0][1],
            owners=len(aics), padded_rows=align_bytes(g.heads, CUBE_FACE_ROWS), reduction=kv_fractal,
            score_ops=_SOFTMAX_OPS_PER_SCORE, update_ops=_FIA_MLA_SOFTMAX_UPDATE_OPS,
        )
    else:
        cohorts = tuple(tuple(
            replace(tile_stage_share(stage, slots, tail=slot == slots - 1),
                    stage_id=f"{stage.stage_id}_{slot}" if slot else stage.stage_id)
            for stage in body) for slot in range(slots))
    edges = tuple(SyncEdge(a.stage_id, b.stage_id) for cohort in (*cohorts, epilogue)
                  for a, b in pairwise(cohort))
    edges += tuple(SyncEdge(a.stage_id, b.stage_id) for previous, current in pairwise(cohorts)
                   for a, b in zip(previous, current, strict=True))
    edges += (SyncEdge(cohorts[-1][-1].stage_id, epilogue[0].stage_id),)
    return (*(stage for cohort in cohorts for stage in cohort), *epilogue), edges, useful, partial_bytes


def _dense_stages(g: _Geometry, op: PhysicalKernelOp, hw: ResolvedHardwareEnv,
                  precision: ComputePrecision) -> tuple[LeafStageSpec, ...]:
    spec, mla = g.spec, g.mla
    active = tuple((q, kv) for q, kv in g.sequences if q)
    history = sum(kv - q for q, kv in active)
    if mla.absorbed or not mla.chunked_history_load or not history:
        projection = () if mla.absorbed else (g.kv_projection("kv_b_current", sum(kv for _, kv in active), precision),)
        attention = g.attention("attention", sum(mla_pairs(q, kv, spec.causal, spec.window_size) for q, kv in active),
                                sum(min(kv, spec.window_size + q - 1) if spec.window_size else kv
                                    for q, kv in active), precision, partial=False)
        out_access = tuple(a for a in attention.hbm_accesses if a.direction == "write")
        compute = replace(attention, work=replace(attention.work, hbm_write_bytes=0),
                          hbm_accesses=tuple(a for a in attention.hbm_accesses if a.direction == "read"))
        output_stage = LeafStageSpec("attention_output", ResourceWorkTerms(hbm_write_bytes=attention.work.hbm_write_bytes),
                                     hbm_accesses=out_access)
        return (*projection, compute, output_stage)

    # Current rows are already projected as an MLA input. History is gathered from the paged latent and RoPE planes.
    kv_elem = dtype_bytes(spec.kv_dtype)
    act_elem = dtype_bytes(spec.query_dtype)
    row_width = mla.kv_lora_rank + mla.qk_rope_head_dim
    page_size = spec.paged.value.page_size if spec.paged.present else _DEFAULT_HISTORY_PAGE_SIZE
    history_views = tuple((q, min(kv - q, max(0, spec.window_size - 1)) if spec.window_size else kv - q)
                          for q, kv in active)
    history = sum(rows for _, rows in history_views)
    if not history:
        return (g.attention("attention_current", sum(mla_pairs(q, q, spec.causal, spec.window_size) for q, _ in active),
                            spec.query_tokens, precision, partial=False),)
    # The workspace is reusable across chunks. A zero workspace contract denotes a single history partition.
    chunk_rows = max(page_size, int(op.workspace_bytes // (row_width * act_elem))) if op.workspace_bytes else history
    if op.workspace_bytes:
        chunk_rows = chunk_rows // page_size * page_size
    stages = [g.attention("attention_current", sum(mla_pairs(q, q, spec.causal, spec.window_size) for q, _ in active),
                          spec.query_tokens, precision, partial=True)]
    arch = hw.microarch.value
    l2_capacity = 0
    if arch.l2_bytes and any(pipe == "l2" for pipe, _ in arch.pipe_rates_per_s):
        arch.chip_pipe_rate("l2")
        l2_capacity = int(arch.l2_bytes * arch.l2_effective_fraction)
    resident: float = g.query_bytes
    partial_read = 0
    merge_ops = 0
    for q, rows in history_views:
        for start in range(0, rows, chunk_rows):
            count = min(rows - start, chunk_rows)
            suffix = len(stages)
            table = mla_operand_port(g.operands.inputs, "block_table", "page_table")
            cache = g.operands.cache_parts(ceil(count * row_width * kv_elem), ceil(count * mla.qk_rope_head_dim * kv_elem))
            reads = g.transfers("read", (*cache, (_INT32_BYTES * ceil_div(count, page_size), table)))
            if g.mx:
                reads = (*g.mx.reads(((start, count, 1),), g.rank, arch, page_size),
                         *g.transfers("read", ((_INT32_BYTES * ceil_div(count, page_size), table),)))
            history_gather = g.stage(f"history_gather_{suffix}", accesses=reads, write=ceil(count * row_width * act_elem),
                                     vector=g.mx.dequant_ops(count) if g.mx else 0)
            history_projection = g.kv_projection(f"kv_b_history_{suffix}", count, precision)
            stages.extend((history_gather, history_projection))
            resident += history_gather.work.total_hbm_bytes + history_projection.work.total_hbm_bytes
            history_pairs = (mla_pairs(q, q + rows - start, spec.causal, spec.window_size)
                             - mla_pairs(q, q + rows - start - count, spec.causal, spec.window_size))
            stages.append(g.attention(f"attention_history_{suffix}", history_pairs, count, precision,
                                      partial=True, queries=q, query_hit=resident <= l2_capacity, history=True))
            resident += stages[-1].work.total_hbm_bytes
            partial_read += ceil(q * g.heads * g.value_width * dtype_bytes(spec.output_dtype)) + q * g.heads * 4
            merge_ops += q * g.heads * (_SPLIT_MERGE_OPS_PER_VALUE * g.value_width + _SPLIT_MERGE_SCALAR_OPS_PER_HEAD)
    output = ceil(spec.query_tokens * g.heads * g.value_width * dtype_bytes(spec.output_dtype))
    lse = spec.query_tokens * g.heads * _FP32_BYTES
    writes = g.transfers("write", g.operands.output_parts(output, lse if spec.return_lse else 0))
    stages.append(g.stage("merge_lse", read=output + lse + partial_read, accesses=writes, vector=merge_ops))
    return tuple(stages)


@dataclass(frozen=True, slots=True)
class MlaPhysics:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        deferred = []
        for flag in abi.active_feature_flags:
            compact = "".join(char for char in flag.casefold() if char.isalnum())
            if any(primitive in compact for primitive in _DEFERRED_PRIMITIVES):
                deferred.append(flag)
        if deferred:
            raise UnmodeledCapabilityError(
                capability="mla_deferred_primitive", entry="mla", code="SIM_CAPABILITY_GAP_V021",
                message=f"Unsupported MLA primitives: {sorted(deferred)}",
            )
        if undeclared := abi.active_feature_flags - MLA_DESCRIPTOR.declared_feature_flags:
            raise ValueError(f"leaf_feature_ownership_mismatch:{sorted(undeclared)}")
        match op.spec:
            case AttentionKernelSpec(variant="mla_prefill" | "mla_decode", mla=Slot(entries=(MlaParams() as mla,))) as spec:
                pass
            case _:
                raise ValueError(f"mla_attention_contract_required:{op.occurrence_key}")
        if abi.implementation_id != spec.variant or abi.aclnn_symbol not in _FIA_SYMBOLS:
            raise ValueError(f"mla_abi_binding_mismatch:{abi.implementation_id}:{abi.aclnn_symbol}:{spec.variant}")
        if spec.window_size is not None and spec.window_size < 0:
            raise ValueError(f"mla_negative_window_size:{spec.window_size}")
        arch = (hw.microarch.value if hw.microarch.present else None)
        if arch is None:
            raise ValueError("mla_microarchitecture_required")
        sequences = spec.sequences or ((spec.query_tokens, spec.query_tokens),)
        if min(spec.num_q_heads, mla.kv_lora_rank) < 1 or any(q < 0 or q > kv for q, kv in sequences):
            raise ValueError(f"mla_sequence_geometry_invalid:{op.occurrence_key}")
        if spec.sequences and sum(q for q, _ in spec.sequences) != spec.query_tokens:
            raise ValueError(f"mla_query_tokens_mismatch:{op.occurrence_key}:{spec.query_tokens}")
        if (
            spec.paged.present
            and spec.paged.value.selection_identities
            and spec.paged.value.selection_lists
            and len(spec.paged.value.selection_identities) != len(spec.paged.value.selection_lists)
        ):
            raise ValueError(f"mla_selection_identities_length_mismatch:{op.occurrence_key}")
        cp = (spec.cp.value if spec.cp.present else None)
        gathered = cp.dcp_degree if cp and spec.phase != "prefill" and _DCP_GATHER in op.abi_binding.active_feature_flags else 1
        g = _Geometry(spec, mla, sequences, max(spec.num_q_heads, mla.head_padding_to),
                      op.occurrence_key[2], arch, MlaOperandPorts(op.input_ports, op.output_ports, gathered > 1),
                      mla_mx_cache(spec, op.input_ports, arch35=uses_arch35_mla_datapath(hw)))
        communication = _communication(g, op, hw)
        g = replace(g, heads=g.heads * gathered)
        precision = mla_precision(spec.query_dtype)
        useful = None
        stages: tuple[LeafStageSpec, ...] = ()
        decode_edges: tuple[SyncEdge, ...] = ()
        fd_workspace = 0
        if spec.query_tokens:
            arch35_fia = (
                uses_arch35_mla_datapath(hw) and mla.absorbed and not spec.window_size
                and (spec.paged.value.page_size > 0 if spec.paged.present else spec.kv_layout in _FIA_MLA_DENSE_LAYOUTS)
                and spec.num_kv_heads == 1
                and mla.kv_lora_rank == _FIA_MLA_NOPE_WIDTH and mla.qk_rope_head_dim == _FIA_MLA_ROPE_WIDTH
            )
            cache_precision = mla_precision(spec.kv_dtype)
            if (arch35_fia and not g.mx and spec.paged.present and not op.input_ports and abi.binding_origin == BindingOrigin.CALLER.value
                    and precision == "bf16" and cache_precision == "fp8_e4m3"
                    and max(q for q, _ in sequences) <= _FIA_MLA_FULLQUANT_MAX_QUERY):
                # Geometry-only FIA callers may omit physical query operands.
                # Split-RoPE disallows antiquant and accepts E4M3 with E4M3 Q.
                precision = cache_precision
            if arch35_fia and (g.mx or (precision == cache_precision and precision in _NATIVE_FP8 | {"bf16", "fp16"})):
                stages, decode_edges, useful, fd_workspace = _arch35_fia_stages(g, op, hw, precision)
            elif mla.absorbed and spec.variant == "mla_decode":
                stages, decode_edges, useful_cube = _absorbed_decode_stages(g, op, hw, precision)
                useful = ((precision, useful_cube),)
            else:
                stages = _dense_stages(g, op, hw, precision)
        prefix: tuple[LeafStageSpec, ...] = ()
        if spec.query_tokens:
            setup_ns = hw.primitive_band("P03_fixpipe", "setup_ns").value_or(_NS_PER_SECOND / arch.clock_hz)
            prefix = (LeafStageSpec("fixpipe_setup", ResourceWorkTerms(), latency_ms=setup_ns / _NS_PER_MS, stage_role=StageRole.FIXPIPE_SETUP), *communication.stages)
        if spec.query_tokens and op.logical_attrs.selection_index_read_bytes.present:
            index_bytes = ceil(op.logical_attrs.selection_index_read_bytes.value)
            index_port = mla_operand_port(op.input_ports, "indices", "sparse_indices", "cmp_sparse_indices")
            if index_bytes:
                prefix = (*prefix, g.stage(
                    "load_selection_indices",
                    accesses=g.transfers("read", ((index_bytes, index_port),)),
                ))
        chain = (*prefix, *(stages[:1] if decode_edges else stages))
        edges = (*tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(chain)), *decode_edges)
        stages = (*prefix, *stages)
        total = replace(mla_stage_work(stages), hccl_bytes=communication.wire_bytes,
                        extended=tuple(term for stage in stages for term in stage.work.extended))
        useful_metric = Metric.present(useful) if useful is not None else Metric.unobserved()
        return _mla_result(op, hw, stages, edges, total, useful_metric, fd_workspace, communication.physical_floor_us)


def _mla_result(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, stages: tuple[LeafStageSpec, ...], edges: tuple[SyncEdge, ...],
    total: ResourceWorkTerms, useful: Metric[tuple[tuple[ComputePrecision, float], ...]], fd_workspace: int, link_us: float,
) -> LeafExecutionProgram:
    arch, abi = hw.microarch.value, op.abi_binding
    read, write, fixpipe = total.hbm_read_bytes, total.hbm_write_bytes, total.fixpipe_bytes
    accesses = tuple(access for stage in stages for access in stage.hbm_accesses)
    cube_us = sum(amount / (hw.native_cube_peak_tflops(dtype) * _US_PER_SECOND) for dtype, amount in total.aic_flops)
    fixpipe_us = fixpipe * _US_PER_SECOND / arch.chip_pipe_rate("fixpipe") if fixpipe else 0.0
    compute_us = max(cube_us, fixpipe_us, total.vector_time_us(dict(hw.vector_peaks_tflops)))
    read_us = read / (arch.hbm_read_gbps * _BYTES_PER_GB_PER_US)
    write_us = write / (arch.hbm_write_gbps * _BYTES_PER_GB_PER_US)
    hbm_us = hbm_service_time(read_us, write_us, arch.hbm_rw_alpha)
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol, "MIX",
        op.capture_eligibility.value_or(CaptureEligibility(op.capture_mode != PlanCaptureMode.EAGER.value, op.capture_mode, "device_kernel")),
        TheoreticalLowerBound(compute_us, hbm_us, link_us, l_star_us=max(compute_us, hbm_us, link_us)),
        hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage,
        op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main")), op.output_ports,
        stages=stages, sync_edges=edges, useful_flops=useful,
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=max(op.workspace_bytes, fd_workspace), l2_hit_bytes=round(total.l2_bytes),
            l2_miss_bytes=sum(a.miss_bytes for a in accesses), hbm_read_bytes=round(read), hbm_write_bytes=round(write),
        ),
    )


MLA_DESCRIPTOR = LeafKernelDescriptor(
    "mla", frozenset({"attention"}), _IMPLEMENTATIONS, MlaPhysics(), frozenset({_DCP_GATHER, _PCP_GATHER}),
    upstream_sources=tuple(source.relative_path for source in _UPSTREAM_SOURCES),
)
PCP_SPARSE_PREFILL = "pcp_sparse_mla_prefill"


@dataclass(frozen=True, slots=True)
class SparseAttentionEnvelopePhysics:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        """Derive the physical work envelope of a rank-local sparse MLA call from ``op.spec`` and ports."""
        abi = op.validate_executable_abi()
        if abi.implementation_id == PAIRED_SFA_FLOAT_RECIPE and abi.aclnn_symbol == cann_symbols.SparseFlashAttentionVllm:
            return PagedMlaPhysics().build_program(op, hw)
        if not hw.microarch.present:
            raise ModelingError("sparse_prefill_microarchitecture_required")
        if op.spec.kind != "attention":
            raise ModelingError("sparse_prefill_requires_attention_spec")
        arch, spec = hw.microarch.value, op.spec
        mla = spec.mla.value if spec.mla.present else None
        heads = max(spec.num_q_heads, mla.head_padding_to) if mla is not None else spec.num_q_heads
        qk_w, v_w = spec.arithmetic_widths()
        visible = spec.visible_pairs()
        pairs = op.logical_attrs.attention_local_pairs.value if op.logical_attrs.attention_local_pairs.present else (0 if visible is None else visible)
        params = spec.paged.value_or(PagedAttentionParams())
        max_slots = max(map(len, params.selection_lists), default=0)
        limit = min(params.selected_tokens.value_or(max_slots), spec.window_size or max_slots)
        widths = selected_widths(spec.query_tokens, spec.sequences, pairs, spec.causal, params.selection_lists, limit)
        pairs = sum(widths)
        paired_dcp = abi.implementation_id == PAIRED_SFA_FLOAT_RECIPE and spec.cp.present and spec.cp.value.dcp_degree > 1
        degree = spec.cp.value.dcp_degree if paired_dcp else 1
        kv_pairs = sum(ceil_div(w, degree) for w in widths)
        q_rows = sum(w > 0 for w in widths) * heads
        elem, kv_elem = dtype_bytes(spec.query_dtype), dtype_bytes(spec.kv_dtype)
        rope_width = mla.qk_rope_head_dim if mla is not None else 0
        kv_row = (heads * (mla.qk_nope_head_dim + mla.v_head_dim) + rope_width
                  if mla is not None and not mla.absorbed else qk_w)
        if mla is not None and not mla.absorbed:
            kv_elem = elem
        ports = MlaOperandPorts(op.input_ports, op.output_ports, False)
        die, sector = op.occurrence_key[2], arch.l2_sector_bytes

        def reads(parts: OperandParts, pipe: PipeName) -> tuple[DirectionalHbmAccess, ...]:
            return contiguous_mla_traffic(die, "read", parts, sector, pipe)

        query = reads(ports.query_parts(ceil(q_rows * qk_w * elem), ceil(q_rows * rope_width * elem)), "mte2_aic")
        cache = reads(ports.cache_parts(ceil(kv_pairs * kv_row * kv_elem), ceil(kv_pairs * rope_width * kv_elem)), "mte2_aiv")
        sel_port = mla_operand_port(op.input_ports, "sparse_indices", "indices", "topk_indices")
        slots = sum(ceil_div(min(limit, len(row)), degree) for row in params.selection_lists)
        if not params.selection_lists and (params.selected_tokens.present or sel_port.present):
            slots = kv_pairs
        index_bytes = max(round(op.logical_attrs.selection_index_read_bytes.value_or(0.0)), slots * _INT32_BYTES)
        table = mla_operand_port(op.input_ports, "block_table", "page_table")
        pages = kv_pairs if table.present or params.block_table else 0
        if params.page_touches:
            pages = sum(min(ceil_div(w, degree), n) for w, n in zip(widths, params.page_touches, strict=True))
        index = reads(((index_bytes, sel_port), (pages * _INT32_BYTES, table)), "mte2_aiv")
        out_rows = op.output_ports[0].logical_shape[0] if op.output_ports and op.output_ports[0].logical_shape else spec.query_tokens
        two_lse = paired_dcp and spec.variant == KernelVariant.MLA_DECODE.value and (mla is None or not mla.lse_merge_enabled)
        lse_rows = out_rows * heads if spec.return_lse else 0
        out = ports.output_parts(ceil(out_rows * heads * v_w * dtype_bytes(spec.output_dtype)),
                                 lse_rows * _FP32_BYTES * (_PAIRED_SFA_LSE_WORDS if two_lse else 1))
        output = contiguous_mla_traffic(die, "write", out, sector, "mte3")
        precision = mla_precision(spec.query_dtype)
        stages, workspace = sparse_mla_pipeline(
            hw, op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main")), die,
            widths, heads, qk_w, v_w, precision, query, cache, index, output,
            index_slots=slots, local_pairs=kv_pairs, paged=spec.kv_layout.startswith("PA_"),
            lse_rows=0 if two_lse else lse_rows, convert_ops=kv_pairs * kv_row if kv_elem != elem else 0,
        )
        useful = ((precision, float(_FLOPS_PER_MAC * pairs * heads * (qk_w + v_w))),)
        edges = tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages))
        return _mla_result(op, hw, stages, edges, mla_stage_work(stages), Metric.present(useful), workspace, 0.0)


PCP_SPARSE_PREFILL_LEAF = LeafKernelDescriptor(PCP_SPARSE_PREFILL, frozenset({"attention"}), frozenset({PCP_SPARSE_PREFILL}), SparseAttentionEnvelopePhysics())
PAIRED_SFA_FLOAT_LEAF = replace(PCP_SPARSE_PREFILL_LEAF, family_name=PAIRED_SFA_FLOAT_RECIPE, owned_implementation_ids=frozenset({PAIRED_SFA_FLOAT_RECIPE}))
