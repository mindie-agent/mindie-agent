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
from itertools import pairwise
from math import ceil, lcm
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.sim.ir import FabricPortKey, FabricTierSpec, ResolvedHardwareEnv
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
    SyncEdge,
    fabric_pipe_work,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaParams
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import (
    MlaOperandPorts,
    OperandParts,
    PagedMlaPhysics,
    contiguous_mla_traffic,
    mla_operand_port,
    tile_stage_share,
    uses_arch35_mla_datapath,
)
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_host_v2 import (
    ARCH35_MLA_PLANE_COPY_CALLS,
    CUBE_FACE_ROWS,
    FD_SOFTMAX_STATE_SCALARS,
    align_bytes,
    ceil_div,
    decode_block_faces,
    fixpipe_rectangle_bytes,
    resolve_fia_host_plan,
)
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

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
_FP32_BYTES: Final = int(dtype_bytes("fp32"))
_INT32_BYTES = int(dtype_bytes("int32"))
_CUBE_K_FRACTAL_BYTES = 32
_FP4_VALUES_PER_BYTE = 2
_FLOPS_PER_MAC = 2
_SOFTMAX_OPS_PER_SCORE: Final = 5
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
    operands: MlaOperandPorts

    @property
    def query_bytes(self) -> int:
        return ceil(self.spec.query_tokens * self.heads * self.qk_width * dtype_bytes(self.spec.query_dtype))

    @property
    def qk_width(self) -> int:
        return (self.mla.kv_lora_rank if self.mla.absorbed else self.mla.qk_nope_head_dim) + self.mla.qk_rope_head_dim

    @property
    def value_width(self) -> int:
        return self.mla.kv_lora_rank if self.mla.absorbed else self.mla.v_head_dim

    def transfers(
        self, direction: Literal["read", "write"], parts: OperandParts, *,
        hit: bool = False, pipe: PipeName | None = None,
    ) -> tuple[DirectionalHbmAccess, ...]:
        return contiguous_mla_traffic(self.rank, direction, parts, self.sector,
                                      pipe or ("mte2_aiv" if direction == "read" else "mte3"), cached=hit)

    def stage(self, name: str, *, read: int = 0, write: int = 0,
              accesses: tuple[DirectionalHbmAccess, ...] = (),
              cube: int = 0, vector: int = 0, fixpipe: int = 0,
              precision: ComputePrecision = "bf16", latency_ms: float = 0) -> LeafStageSpec:
        accesses = (*self.transfers("read", ((read, EMPTY_SLOT),)), *accesses,
                    *self.transfers("write", ((write, EMPTY_SLOT),)))
        work = ResourceWorkTerms(
            aic_flops=((precision, cube),) if cube else (),
            aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
            fixpipe_bytes=fixpipe,
            hbm_read_bytes=sum(a.miss_bytes for a in accesses if a.direction == "read"),
            hbm_write_bytes=sum(a.miss_bytes for a in accesses if a.direction == "write"),
        )
        return LeafStageSpec(name, work, hbm_accesses=accesses, latency_ms=latency_ms)

    def kv_projection(self, name: str, rows: int, precision: ComputePrecision) -> LeafStageSpec:
        width = self.heads * (self.mla.qk_nope_head_dim + self.mla.v_head_dim)
        elem = dtype_bytes(precision)
        total = ceil((rows + width) * self.mla.kv_lora_rank * elem)
        weight = ceil(width * self.mla.kv_lora_rank * elem)
        weight_port = mla_operand_port(self.operands.inputs, "weight_kv_b", "kv_b_weight", "weight")
        cache = self.operands.cache_parts(total - weight, 0) if name == "kv_b_current" else ((total - weight, EMPTY_SLOT),)
        return self.stage(name, accesses=self.transfers("read", (*cache, (weight, weight_port))),
                          write=ceil(rows * width * elem), cube=2 * rows * width * self.mla.kv_lora_rank,
                          fixpipe=4 * rows * width, precision=precision)

    def attention(self, name: str, pairs: int, keys: int, precision: ComputePrecision, *, partial: bool,
                  query_hit: bool = False, queries: int | None = None, history: bool = False) -> LeafStageSpec:
        spec = self.spec
        row_bytes = (self.mla.kv_lora_rank + self.mla.qk_rope_head_dim) * dtype_bytes(spec.kv_dtype)
        if not self.mla.absorbed:
            row_bytes = (self.heads * (self.mla.qk_nope_head_dim + self.mla.v_head_dim)
                         + self.mla.qk_rope_head_dim) * dtype_bytes(spec.query_dtype)
        queries = spec.query_tokens if queries is None else queries
        q_bytes = ceil(queries * self.heads * self.qk_width * dtype_bytes(spec.query_dtype))
        scores = pairs * self.heads
        out = queries * self.heads * self.value_width
        lse = queries * self.heads * _FP32_BYTES if partial or spec.return_lse else 0
        conversion = (keys * (self.mla.kv_lora_rank + self.mla.qk_rope_head_dim)
                      if self.mla.absorbed and _precision(spec.kv_dtype) != precision else 0)
        query = self.operands.query_parts(q_bytes, ceil(queries * self.heads * self.mla.qk_rope_head_dim
                                               * dtype_bytes(spec.query_dtype)))
        kv_bytes = ceil(keys * row_bytes)
        kv_rope = ceil(keys * self.mla.qk_rope_head_dim * dtype_bytes(
            spec.kv_dtype if self.mla.absorbed else spec.query_dtype))
        if self.mla.absorbed:
            cache = self.operands.cache_parts(kv_bytes, kv_rope)
        else:
            # KV-B's expanded NoPE and value planes live in workspace.
            rope_port = EMPTY_SLOT if history else mla_operand_port(self.operands.inputs, "key_rope", "k_rope", "k_pe", "kr_cache")
            cache = ((kv_bytes - kv_rope, EMPTY_SLOT), (kv_rope, rope_port))
        payload = ceil(out * dtype_bytes(spec.output_dtype))
        output = ((payload + lse, EMPTY_SLOT),) if partial else self.operands.output_parts(payload, lse)
        accesses = (*self.transfers("read", cache if query_hit else (*cache, *query)),
                    *(self.transfers("read", query, hit=True) if query_hit else ()),
                    *self.transfers("write", output))
        return self.stage(name, accesses=accesses,
                          cube=2 * scores * (self.qk_width + self.value_width),
                          vector=_SOFTMAX_OPS_PER_SCORE * scores + conversion, fixpipe=_FP32_BYTES * (scores + out), precision=precision)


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
    # Honest retention for PCP: ContextParallelParams lacks compressor_width / pcp_c2_send_rows.
    payload = g.query_bytes * (degree - 1) if dcp else op.declared_work.hccl_bytes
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
        _fabric_port(tier, g.rank, next_rank, fabric.ranks_per_node, "tx"),
        _fabric_port(tier, g.rank, prev_rank, fabric.ranks_per_node, "rx"),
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


def _fabric_port(
    tier: FabricTierSpec, rank: int, peer: int, ranks_per_node: int, direction: Literal["tx", "rx"],
) -> FabricPortKey:
    protocol = tier.protocol.upper()
    kind: Literal["nic_port", "pcie_rc", "switch_rail", "hccs_port", "sio_link"]
    node = rank // ranks_per_node
    endpoint = str(rank)
    if protocol.startswith("SIO"):
        kind = "sio_link"
        endpoint = f"{rank}->{peer}"
    elif protocol.startswith(("ROCE", "URMA")):
        kind = "nic_port"
        endpoint = str(node)
    elif protocol.startswith("PCIE"):
        kind = "pcie_rc"
    elif tier.semantics == "shared":
        kind = "switch_rail"
        domain = rank // tier.domain_max_ranks
        node = domain * tier.domain_max_ranks // ranks_per_node
        endpoint = str(domain)
    else:
        kind = "hccs_port" if protocol.startswith("HCCS") else "switch_rail"
        if tier.semantics == "per_pair":
            endpoint = f"{rank}->{peer}"
    return FabricPortKey(kind, node, f"{tier.tier}:{endpoint}", direction)


def _decode_matrix(
    name: str,
    m: int,
    n: int,
    k: int,
    precision: ComputePrecision,
    hw: ResolvedHardwareEnv,
    aics: tuple[int, ...],
) -> LeafStageSpec:
    arch = (hw.microarch.value if hw.microarch.present else None)
    assert arch is not None
    elem = dtype_bytes(precision)
    # MX scale bytes travel with the operands but do not occupy MMAD's K lanes.
    match precision:
        case "mxfp4":
            k_fractal = _CUBE_K_FRACTAL_BYTES * _FP4_VALUES_PER_BYTE
        case "mxfp8":
            k_fractal = _CUBE_K_FRACTAL_BYTES
        case _:
            k_fractal = int(_CUBE_K_FRACTAL_BYTES / elem)
    m_tiles, n_tiles = ceil_div(m, CUBE_FACE_ROWS), ceil_div(n, CUBE_FACE_ROWS)
    m_faces, n_faces = decode_block_faces(arch, m_tiles, n_tiles, ceil(CUBE_FACE_ROWS * k_fractal * elem))
    m_blocks, n_blocks = ceil_div(m_tiles, m_faces), ceil_div(n_tiles, n_faces)
    m_issued, n_issued, k_issued = m_tiles * CUBE_FACE_ROWS, n_tiles * CUBE_FACE_ROWS, align_bytes(k, k_fractal)
    output_elements = m_issued * n_issued
    cube = _FLOPS_PER_MAC * output_elements * k_issued
    fixpipe = output_elements * _FP32_BYTES
    lhs = ceil(m_issued * k_issued * elem * n_blocks)
    rhs = ceil(n_issued * k_issued * elem * m_blocks)

    tiles = m_tiles * n_tiles
    active = aics[:tiles]
    wave_slots = align_bytes(tiles, len(aics))
    # The scheduler's Cube row consumes chip-normalized service milliseconds.
    cube_rate = tiles / wave_slots * len(aics) / arch.aic_count
    caps = [PipeCapTerm("aic", cube_rate)]
    l0a_rate_band = hw.primitive_band("P02_load_data", "l1_to_l0a_bytes_per_s_per_aic")
    l0a_rate = l0a_rate_band.value if l0a_rate_band.found else None
    l0b_rate_band = hw.primitive_band("P02_load_data", "l1_to_l0b_bytes_per_s_per_aic")
    l0b_rate = l0b_rate_band.value if l0b_rate_band.found else None
    if l0a_rate and l0b_rate:
        copy_time = lhs / l0a_rate + rhs / l0b_rate
        caps.append(PipeCapTerm("mte1", (lhs + rhs) * len(active) / (copy_time * _MS_PER_SECOND)))
    fixpipe_metric = "fixpipe_in_bytes_per_s_per_aic" if uses_arch35_mla_datapath(hw) else "fixpipe_out_bytes_per_s_per_aic"
    if fixpipe_rate := (measurement.value if (measurement := hw.primitive_band("P03_fixpipe", fixpipe_metric)).found else None):
        caps.append(PipeCapTerm("fixpipe", fixpipe_rate * len(active) / _MS_PER_SECOND))
    return LeafStageSpec(
        name, ResourceWorkTerms(aic_flops=((precision, cube),), mte1_bytes=lhs + rhs, fixpipe_bytes=fixpipe),
        caps=tuple(caps), placement=tuple(PipePlacement(pipe, active) for pipe in ("aic", "mte1", "fixpipe")),
    )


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
    if spec.paged.present and (spec.paged.value.block_table or spec.paged.value.block_table_cols):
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
    convert = _precision(spec.kv_dtype) != precision
    stages: list[LeafStageSpec] = []
    edges: list[SyncEdge] = []
    fetches: list[str] = []
    values: list[str] = []
    score_count = peak_fetch_bytes = 0
    for index, (q, kv, visible) in enumerate(active):
        suffix = f"_{index}" if index else ""
        rows = q * g.heads
        scores = _pairs(q, kv, spec.causal, spec.window_size) * g.heads
        score_count += scores
        page_entries = ceil_div(kv, page_size) - (kv - visible) // page_size if page_size else 0
        query = g.operands.query_parts(ceil(rows * g.qk_width * q_elem), ceil(rows * mla.qk_rope_head_dim * q_elem))
        table_port = mla_operand_port(g.operands.inputs, "block_table", "page_table")
        cache = g.operands.cache_planes(visible * row_bytes[0], visible * row_bytes[1])
        reads = (*g.transfers("read", query), *(access for part in (*cache, (page_entries * _INT32_BYTES, table_port))
                                               for access in g.transfers("read", (part,))))
        fetch = LeafStageSpec(
            "attention_fetch" + suffix,
            ResourceWorkTerms(
                aiv_ops_by_dtype=(("fp32", visible * g.qk_width),) if convert else (),
                hbm_read_bytes=sum(access.miss_bytes for access in reads),
            ),
            caps=tuple(copy_caps), placement=fetch_placement, hbm_accesses=reads,
        )
        peak_fetch_bytes = max(peak_fetch_bytes, sum(access.aligned_bytes for access in reads))
        qk = _decode_matrix("attention_qk" + suffix, rows, visible, g.qk_width, precision, hw, aics)
        pv = _decode_matrix("attention_pv" + suffix, rows, g.value_width, visible, precision, hw, aics)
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


def _arch35_fia_stages(
    g: _Geometry, op: PhysicalKernelOp, hw: ResolvedHardwareEnv, precision: ComputePrecision,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], tuple[tuple[ComputePrecision, int], ...]]:
    """Price Arch35 MLA's (B, GS1, S2) slices and the on-device FD reduction."""
    arch, paged = (hw.microarch.value if hw.microarch.present else None), (g.spec.paged.value if g.spec.paged.present else None)
    assert arch is not None
    page_size = paged.page_size if paged is not None else 0
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    aics = stream.aic_core_partition or tuple(range(arch.aic_count))
    aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    host = resolve_fia_host_plan(sequences=g.sequences, physical_heads=g.heads, aic_count=len(aics),
                                 is_arch35=True, paged=bool(page_size), page_size=page_size)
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
    q_bytes = kv_bytes = index_bytes = rows_visited = score_elements = value_elements = 0
    qk_cells = pv_cells = qk_lhs = qk_rhs = pv_lhs = pv_rhs = score_fixpipe = value_fixpipe = 0
    max_depth = max_commands = 0
    page_tile_period = lcm(page_size, host.s2_tile)
    kv_extent = [0] * len(g.sequences)
    for segments in host.core_slices:
        depth = commands = 0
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
        max_depth = max(max_depth, depth)
        max_commands = max(max_commands, commands)

    unique_kv = sum(kv_extent) * operand_row_bytes
    unique_query = g.spec.query_tokens * g.heads * operand_row_bytes
    query_reuse = unique_kv + unique_query <= arch.l2_bytes * arch.l2_effective_fraction
    # The nonquant tiler disables KV caching when GS1 occupies at most one M tile.
    kv_reuse = query_reuse and (full_quant or max(q for q, _ in g.sequences) * g.heads > host.m_tile)
    q_cold, kv_cold = min(q_bytes, unique_query), min(kv_bytes, unique_kv)
    q_reload, kv_reload = q_bytes - q_cold, kv_bytes - kv_cold
    rope_row = ceil(rope * rope_elem)
    table_port = mla_operand_port(g.operands.inputs, "block_table", "page_table")
    transfers = (
        (g.operands.query_parts(q_cold, q_cold // operand_row_bytes * rope_row), False),
        (g.operands.cache_parts(kv_cold, kv_cold // operand_row_bytes * rope_row), False),
        (g.operands.query_parts(q_reload, q_reload // operand_row_bytes * rope_row), query_reuse),
        (g.operands.cache_parts(kv_reload, kv_reload // operand_row_bytes * rope_row), kv_reuse),
        (((index_bytes, table_port),), False),
    )
    accesses = tuple(access for parts, hit in transfers for access in g.transfers("read", parts, hit=hit, pipe="mte2_aic"))
    miss_bytes = sum(a.miss_bytes for a in accesses)
    hit_bytes = sum(a.hit_bytes for a in accesses)
    fetch_caps: tuple[PipeCapTerm, ...] = ()
    if miss_bytes:
        # The same MTE2 issues cold tile reads and L2 replays for both
        # planes. Weight the two service modes by their bytes on that pipe.
        cold_bps = next((rate for mode, rate in arch.service_mode_rates_per_s if mode == "mte2_aic_dram"), None)
        if cold_bps:
            hit_bps = arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(bound_active_units) if (bound_active_units := len(aics)) is not None else Slot())
            cold_bps = min(hit_bps, cold_bps)
            service_s = miss_bytes / cold_bps + hit_bytes / hit_bps
            fetch_caps = (PipeCapTerm("mte2_aic", (miss_bytes + hit_bytes) / (service_s * _MS_PER_SECOND)),)

    qk_work: tuple[tuple[ComputePrecision, float], ...] = (
        (precision, _FLOPS_PER_MAC * qk_cells * (latent if full_quant else latent + rope)),
    )
    if full_quant and rope:
        qk_work += (("bf16", _FLOPS_PER_MAC * qk_cells * rope),)
    pv_work = ((precision, _FLOPS_PER_MAC * pv_cells * latent),)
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
    l0a_bps = modes.get("mte1_l0a", 0.0) * owner_fraction
    l0b_bps = modes.get("mte1_l0b", 0.0) * owner_fraction
    transpose_bps = modes.get("mte1_l0b_transpose", 0.0) * owner_fraction

    def l0_caps(lhs: int, rhs: int, rhs_bps: float) -> tuple[PipeCapTerm, ...]:
        if not (l0a_bps and rhs_bps and lhs + rhs):
            return ()
        # Both operands share the MTE1 command pipe.
        return (PipeCapTerm("mte1", (lhs + rhs) / ((lhs / l0a_bps + rhs / rhs_bps) * _MS_PER_SECOND)),)

    publish_latency_ms = max_depth * (publish_ms + flag_ms)
    # NoPE and RoPE are separate GM copies before MM1 can acquire the KV slot.
    body = (
        LeafStageSpec("attention_fetch", ResourceWorkTerms(hbm_read_bytes=miss_bytes),
                      hbm_accesses=accesses, caps=fetch_caps, placement=(PipePlacement("mte2_aic", aics),),
                      latency_ms=max_commands * ARCH35_MLA_PLANE_COPY_CALLS * load_ms),
        LeafStageSpec("attention_qk", ResourceWorkTerms(aic_flops=qk_work, mte1_bytes=qk_lhs + qk_rhs),
                      caps=l0_caps(qk_lhs, qk_rhs, l0b_bps), placement=cube,
                      latency_ms=max_depth * qk_panels * (2 * load_ms + flag_ms)),
        LeafStageSpec("attention_score_publish", ResourceWorkTerms(fixpipe_bytes=score_fixpipe),
                      caps=fixpipe_caps, placement=cube, latency_ms=publish_latency_ms),
        LeafStageSpec("attention_softmax", ResourceWorkTerms(aiv_ops_by_dtype=(
            ("fp32", score_elements * _SOFTMAX_OPS_PER_SCORE + rows_visited * _FIA_MLA_SOFTMAX_UPDATE_OPS),
        )), placement=vector),
        LeafStageSpec("attention_probability_publish", ResourceWorkTerms(mte3_bytes=ceil(score_elements * latent_elem)),
                      placement=vector, latency_ms=max_depth * (handoff_ms / 2 + flag_ms)),
        LeafStageSpec("attention_pv", ResourceWorkTerms(aic_flops=pv_work, mte1_bytes=pv_lhs + pv_rhs),
                      caps=l0_caps(pv_lhs, pv_rhs, transpose_bps), placement=cube,
                      latency_ms=max_depth * (pv_loads * load_ms + (pv_loads - 1) * flag_ms)),
        LeafStageSpec("attention_value_publish", ResourceWorkTerms(fixpipe_bytes=value_fixpipe),
                      caps=fixpipe_caps, placement=cube, latency_ms=publish_latency_ms),
        LeafStageSpec("attention_update", ResourceWorkTerms(aiv_ops_by_dtype=(
            ("fp32", value_elements * _FLOPS_PER_MAC + rows_visited),)), placement=vector),
    )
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
                          vector=partial_rows * (_FLOPS_PER_MAC * latent),
                          latency_ms=reducer_depth * (_FIA_MLA_FD_COPY_CALLS * load_ms + flag_ms))
        stages += (
            g.stage("attention_fd_write", write=partial_bytes),
            g.stage("attention_fd_barrier", latency_ms=sync_ms),
            replace(fd_read, placement=(PipePlacement("mte2_aiv", aivs[:reducer_count]),
                                        PipePlacement("aiv", aivs[:reducer_count]))),
        )
    rows = g.spec.query_tokens * g.heads
    output = g.operands.output_parts(ceil(rows * latent * dtype_bytes(g.spec.output_dtype)), rows * _FP32_BYTES * g.spec.return_lse)
    scores = g.heads * sum(_pairs(q, kv, g.spec.causal, g.spec.window_size) for q, kv in g.sequences)
    useful: tuple[tuple[ComputePrecision, int], ...] = (
        (precision, _FLOPS_PER_MAC * scores * (latent + (latent if full_quant else g.qk_width))),
    )
    if full_quant and rope:
        useful += (("bf16", _FLOPS_PER_MAC * scores * rope),)
    epilogue = (*stages, g.stage("attention_output", accesses=g.transfers("write", output)))
    # The rotating L1 KV/P slots stay live from MM1 through MM2.
    slots = max(1, min(max_depth, _FIA_MLA_KV_SLOTS))
    cohorts = tuple(tuple(
        replace(tile_stage_share(stage, slots, tail=slot == slots - 1),
                stage_id=f"{stage.stage_id}_{slot}" if slot else stage.stage_id)
        for stage in body) for slot in range(slots))
    edges = tuple(SyncEdge(a.stage_id, b.stage_id) for cohort in (*cohorts, epilogue)
                  for a, b in pairwise(cohort))
    edges += tuple(SyncEdge(a.stage_id, b.stage_id) for previous, current in pairwise(cohorts)
                   for a, b in zip(previous, current, strict=True))
    edges += (SyncEdge(cohorts[-1][-1].stage_id, epilogue[0].stage_id),)
    return (*(stage for cohort in cohorts for stage in cohort), *epilogue), edges, useful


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
    page_size = spec.paged.value.page_size if spec.paged.present else _DEFAULT_HISTORY_PAGE_SIZE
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
            history_gather = g.stage(f"history_gather_{suffix}", accesses=reads, write=ceil(count * row_width * act_elem))
            history_projection = g.kv_projection(f"kv_b_history_{suffix}", count, precision)
            stages.extend((history_gather, history_projection))
            resident += history_gather.work.total_hbm_bytes + history_projection.work.total_hbm_bytes
            history_pairs = (_pairs(q, q + rows - start, spec.causal, spec.window_size)
                             - _pairs(q, q + rows - start - count, spec.causal, spec.window_size))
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
        cp = (spec.cp.value if spec.cp.present else None)
        gathered = cp.dcp_degree if cp and spec.phase != "prefill" and _DCP_GATHER in op.abi_binding.active_feature_flags else 1
        g = _Geometry(spec, mla, sequences, max(spec.num_q_heads, mla.head_padding_to),
                      op.occurrence_key[2], arch.l2_sector_bytes,
                      MlaOperandPorts(op.input_ports, op.output_ports, gathered > 1))
        communication = _communication(g, op, hw)
        g = replace(g, heads=g.heads * gathered)
        precision = _precision(spec.query_dtype)
        useful = None
        stages: tuple[LeafStageSpec, ...] = ()
        decode_edges: tuple[SyncEdge, ...] = ()
        if spec.query_tokens:
            arch35_fia = (
                uses_arch35_mla_datapath(hw) and mla.absorbed and not spec.window_size
                and (spec.paged.value.page_size > 0 if spec.paged.present else spec.kv_layout in _FIA_MLA_DENSE_LAYOUTS)
                and spec.num_kv_heads == 1
                and mla.kv_lora_rank == _FIA_MLA_NOPE_WIDTH and mla.qk_rope_head_dim == _FIA_MLA_ROPE_WIDTH
            )
            cache_precision = _precision(spec.kv_dtype)
            if (arch35_fia and spec.paged.present and not op.input_ports and abi.binding_origin == "caller"
                    and precision == "bf16" and cache_precision == "fp8_e4m3"
                    and max(q for q, _ in sequences) <= _FIA_MLA_FULLQUANT_MAX_QUERY):
                # Geometry-only FIA callers may omit physical query operands.
                # Split-RoPE disallows antiquant and accepts E4M3 with E4M3 Q.
                precision = cache_precision
            if arch35_fia and precision == cache_precision and precision in _NATIVE_FP8 | {"bf16", "fp16"}:
                stages, decode_edges, useful = _arch35_fia_stages(g, op, hw, precision)
            elif mla.absorbed and spec.variant == "mla_decode":
                stages, decode_edges, useful_cube = _absorbed_decode_stages(g, op, hw, precision)
                useful = ((precision, useful_cube),)
            else:
                stages = _dense_stages(g, op, hw, precision)
        if stages and stages[-1].stage_id == "attention":
            # The final output DMA follows the attention producer on every architecture.
            attention = stages[-1]
            out_access = tuple(a for a in attention.hbm_accesses if a.direction == "write")
            compute = replace(attention, work=replace(attention.work, hbm_write_bytes=0),
                              hbm_accesses=tuple(a for a in attention.hbm_accesses if a.direction == "read"))
            output = LeafStageSpec("attention_output", ResourceWorkTerms(hbm_write_bytes=attention.work.hbm_write_bytes),
                                   hbm_accesses=out_access)
            stages = (*stages[:-1], compute, output)
        prefix: tuple[LeafStageSpec, ...] = ()
        if spec.query_tokens:
            setup_ns = hw.primitive_band("P03_fixpipe", "setup_ns").value_or(_NS_PER_SECOND / arch.clock_hz)
            prefix = (LeafStageSpec("fixpipe_setup", ResourceWorkTerms(), latency_ms=setup_ns / _NS_PER_MS, stage_role="fixpipe_setup"), *communication.stages)
        chain = (*prefix, *(stages[:1] if decode_edges else stages))
        edges = (*tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(chain)), *decode_edges)
        stages = (*prefix, *stages)
        works = tuple(stage.work for stage in stages)
        cube_by_dtype: dict[ComputePrecision, float] = {}
        for w in works:
            for dtype, amount in w.aic_flops:
                cube_by_dtype[dtype] = cube_by_dtype.get(dtype, 0) + amount
        vector = sum(w.total_aiv_ops for w in works)
        read = sum(w.hbm_read_bytes for w in works)
        write = sum(w.hbm_write_bytes for w in works)
        fixpipe = sum(w.fixpipe_bytes for w in works)
        accesses = tuple(access for stage in stages for access in stage.hbm_accesses)
        hits = sum(access.hit_bytes for access in accesses)
        total = ResourceWorkTerms(
            aic_flops=tuple(cube_by_dtype.items()), aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
            mte1_bytes=sum(w.mte1_bytes for w in works),
            mte2_aic_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aic"),
            mte2_aiv_bytes=sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte2_aiv"),
            mte3_bytes=sum(w.mte3_bytes for w in works) + sum(a.aligned_bytes for a in accesses if a.copy_pipe == "mte3"),
            hbm_read_bytes=read, hbm_write_bytes=write, fixpipe_bytes=fixpipe, l2_bytes=hits,
            hccl_bytes=communication.wire_bytes, extended=tuple(term for w in works for term in w.extended),
        )
        cube_us = sum(amount / (hw.native_cube_peak_tflops(dtype) * _US_PER_SECOND) for dtype, amount in total.aic_flops)
        fixpipe_us = fixpipe * _US_PER_SECOND / arch.chip_pipe_rate("fixpipe") if fixpipe else 0.0
        compute_us = max(cube_us, fixpipe_us, total.vector_time_us(dict(hw.vector_peaks_tflops)))
        read_us = read / (arch.hbm_read_gbps * _BYTES_PER_GB_PER_US)
        write_us = write / (arch.hbm_write_gbps * _BYTES_PER_GB_PER_US)
        hbm_us = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
        link_us = communication.physical_floor_us
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol, "MIX",
            op.capture_eligibility.value_or(CaptureEligibility(op.capture_mode != "eager", op.capture_mode, "device_kernel")),
            TheoreticalLowerBound(compute_us, hbm_us, link_us, l_star_us=max(compute_us, hbm_us, link_us)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage,
            op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main")), op.output_ports,
            stages=stages, sync_edges=edges, useful_flops=Metric.present(useful) if useful is not None else Metric.unobserved(),
            memory_delta=MemoryFootprintDelta(
                workspace_peak_bytes=op.workspace_bytes, l2_hit_bytes=hits,
                l2_miss_bytes=round(read + write), hbm_read_bytes=round(read), hbm_write_bytes=round(write),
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
        flops = _FLOPS_PER_MAC * pairs * heads * (qk_w + v_w)
        if mla is not None and mla.absorbed:
            kv_row = (mla.kv_lora_rank + mla.qk_rope_head_dim) * dtype_bytes(spec.kv_dtype)
        elif mla is not None:
            kv_row = (heads * (mla.qk_nope_head_dim + mla.v_head_dim) + mla.qk_rope_head_dim) * dtype_bytes(spec.query_dtype)
        else:
            kv_row = qk_w * dtype_bytes(spec.kv_dtype)
        paired_dcp = abi.implementation_id == PAIRED_SFA_FLOAT_RECIPE and spec.cp.present and spec.cp.value.dcp_degree > 1
        if paired_dcp:
            # Honest retention: paired_mla_attention_analytic under DCP>1 shards KV reads while spec.sequences/pairs stay unsharded.
            read_bytes = ceil(op.declared_work.hbm_read_bytes)
        else:
            sparse_sel = ((spec.paged.present and spec.paged.value.selected_tokens.present)
                          or op.logical_attrs.selection_index_read_bytes.present or any(p.port_name == "sparse_indices" for p in op.input_ports))
            sel_read = max(round(op.logical_attrs.selection_index_read_bytes.value_or(0.0)), pairs * _INT32_BYTES) if sparse_sel else 0
            read_bytes = (ceil(spec.query_tokens * heads * qk_w * dtype_bytes(spec.query_dtype)) + ceil(pairs * kv_row) + sel_read) if (spec.query_tokens and pairs) else 0
        out_rows = op.output_ports[0].logical_shape[0] if op.output_ports and op.output_ports[0].logical_shape else spec.query_tokens
        lse_words = _PAIRED_SFA_LSE_WORDS if (paired_dcp and spec.variant == "mla_decode" and (mla is None or not mla.lse_merge_enabled)) else 1
        lse_bytes = out_rows * heads * lse_words * _FP32_BYTES if spec.return_lse else 0
        write_bytes = (ceil(out_rows * heads * v_w * dtype_bytes(spec.output_dtype)) + lse_bytes) if out_rows else 0
        work = ResourceWorkTerms(aic_flops=((_precision(spec.query_dtype), float(flops)),) if flops else (),
                                 aiv_ops=_SOFTMAX_OPS_PER_SCORE * pairs * heads,
                                 mte3_bytes=float(write_bytes), hbm_read_bytes=float(read_bytes), hbm_write_bytes=float(write_bytes))
        compute_us = max(sum(f / (hw.native_cube_peak_tflops(dt) * _US_PER_SECOND) for dt, f in work.aic_flops), work.vector_time_us(dict(hw.vector_peaks_tflops)))
        read_us, write_us = read_bytes / (arch.hbm_read_gbps * _BYTES_PER_GB_PER_US), write_bytes / (arch.hbm_write_gbps * _BYTES_PER_GB_PER_US)
        hbm_us = max(read_us + arch.hbm_rw_alpha * write_us, write_us + arch.hbm_rw_alpha * read_us)
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol, "MIX",
            op.capture_eligibility.value_or(CaptureEligibility(op.capture_mode != "eager", op.capture_mode, "device_kernel")),
            TheoreticalLowerBound(compute_us, hbm_us, 0.0, l_star_us=max(compute_us, hbm_us)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage,
            op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main")),
            op.output_ports, stages=(LeafStageSpec("sparse_attention", work),),
        )


PCP_SPARSE_PREFILL_LEAF = LeafKernelDescriptor(PCP_SPARSE_PREFILL, frozenset({"attention"}), frozenset({PCP_SPARSE_PREFILL}), SparseAttentionEnvelopePhysics())
PAIRED_SFA_FLOAT_LEAF = replace(PCP_SPARSE_PREFILL_LEAF, family_name=PAIRED_SFA_FLOAT_RECIPE, owned_implementation_ids=frozenset({PAIRED_SFA_FLOAT_RECIPE}))
