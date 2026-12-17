# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compressor projection and ring-state scheduling.

[Role] Bind projected and fused launches to the same history, slot and visible row counts.
[Invariants] Preserve physical tile ownership, ordered work and byte counts.
[Timeouts & Locks] Bounded arithmetic without I/O or locks.
[Side-Effect Policy] No changes to shared runtime state.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod

from mindie_agent.contracts.abi_registry import (
    symbols as cann_symbols,
)
from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_linkage import (
    StreamOverlapContract,
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipePlacement,
    ResourceWorkTerms,
    StageRole,
)
from mindie_agent.sim.ir.leaf_specs import (
    CompressionPoolParams,
    SparseIndexerKernelSpec,
    VectorNormKernelSpec,
    rms_work,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import matrix_load_cap
from mindie_agent.sim.schema.common import UnmodeledCapabilityError, align_up
from mindie_agent.sim.schema.step import MS_PER_SECOND, NS_PER_MS

from .index_traffic import (
    _ACC_BYTES,
    _CUBE_ROW_ALIGNMENT,
    _access,
    _aiv_alu_caps,
    _aiv_copy_caps,
    _bytes,
    _ceil_div,
    _l2_residency_bytes,
    _payload_bytes,
    _precision,
    _primitive_rate,
    compressor_metadata,
    compressor_pool_caps,
    compressor_transfer,
)
from .lightning import (
    _cube_read_caps,
)
from .scheduling import (
    CompressionWindow,
    compression_window,
    compressor_vector_owners,
)

_QUANT_COMPRESSOR_IDS = frozenset({
    "QuantCompressor",
    f"{cann_symbols.CANN_ENTRY_PREFIX}QuantCompressor",
})


# Fused Compressor / QuantCompressor tiling, workspace, and arithmetic constants
# (ops-transformer/experimental/attention/{compressor,quant_compressor}).
_COMPRESSOR_A3_FULL_M_BASE = 128
_COMPRESSOR_A5_M_BASE = 256
_COMPRESSOR_A3_NORMAL_D_BASE = 64
_COMPRESSOR_A5_NORMAL_D_BASE_NUM = 128
_COMPRESSOR_FULL_LOAD_N_BASE = 256
_COMPRESSOR_DB_RATIO = 2
_COMPRESSOR_N_SYNC_BLOCKS = 2
_COMPRESSOR_L0_TILE = 128  # compressor_block_cube.h M_L0_BASE and N_L0_BASE
_COMPRESSOR_POOL_PASSES = 7  # max, shift, exp, sum, normalize, weight and sum
_COMPRESSOR_POOL_REDUCTIONS = 3  # first element of each reduction is the initial value
_COMPRESSOR_ROPE_OPS = 3  # two products and one add/subtract per rotated element
_COMPRESSOR_DEQUANT_OPS = 2  # activation and weight factors on each output
_COMPRESSOR_PAIR_STREAMS = 2
_COMPRESSOR_FULL_LOAD_MAX_SEQ_A3 = 16
_COMPRESSOR_FULL_LOAD_MAX_TOK_A3 = 128
_COMPRESSOR_FULL_LOAD_MAX_SEQ_A5 = 4
_COMPRESSOR_FULL_LOAD_MAX_TOK_A5 = 256
_COMPRESSOR_INT8_K_ALIGN = 32
_COMPRESSOR_DEFAULT_RATIO = 4
_COMPRESSOR_DUAL_GEMM_FLOP_FACTOR = 4  # 2 GEMMs (w_kv + w_gate) x 2 FLOPs/MAC.


def _find_port(ports: tuple[TensorPortContract, ...], *names: str) -> TensorPortContract | None:
    return next((port for port in ports if port.port_name in names), None)


@dataclass(frozen=True, slots=True)
class _CompressorPorts:
    """Operands shared by fused and projected compressor launches."""

    ape_port: TensorPortContract | None
    norm_port: TensorPortContract | None
    out_port: TensorPortContract | None
    rope_cos_port: TensorPortContract | None
    rope_sin_port: TensorPortContract | None
    state_in_port: TensorPortContract | None
    state_out_port: TensorPortContract | None
    wgate_port: TensorPortContract | None
    wkv_port: TensorPortContract | None
    x_port: TensorPortContract | None


@dataclass(frozen=True, slots=True)
class _CompressorInputs:
    """Declared projection widths, active requests and compression window."""

    ports: _CompressorPorts
    aics: tuple[int, ...]
    aivs: tuple[int, ...]
    batch: int
    cmp_ratio: int
    coff: int
    die: int
    fused_cube: bool
    head_dim: int
    hidden: int
    in_dtype: str
    out_dtype: str
    pool_params: CompressionPoolParams | None
    quantized: bool
    sector: int
    spans: tuple[tuple[int, int], ...]
    tokens: int
    weight_dtype: str
    window: CompressionWindow


@dataclass(frozen=True, slots=True)
class _CompressionTraffic:
    """Shared state history, metadata, output visits and synchronization."""

    aic_barrier_ms: float
    aiv_barrier_ms: float
    exps: int
    page_accesses: tuple[DirectionalHbmAccess, ...]
    paired_ms: float
    result_writes: tuple[DirectionalHbmAccess, ...]
    ring_ops: int
    state_reads: tuple[DirectionalHbmAccess, ...]
    state_writes: tuple[DirectionalHbmAccess, ...]


@dataclass(frozen=True, slots=True)
class _CompressionTiles:
    """Fused Cube and vector ownership with the peak live workspace."""

    active_aic: int
    active_aiv: int
    cube_flops: float
    cube_owners: tuple[int, ...]
    d_base_num: int
    k_base_num: int
    lanes: float
    m_base_num: int
    m_loop_num: int
    m_peak: int
    mm1_handoff_bytes: int
    mm1_ws_peak: int
    precision: ComputePrecision
    useful_flops: float
    vec1_handoff_bytes: int
    vec1_res_peak: int
    vec_owners: tuple[int, ...]
    w_l0: int
    ws_peak: int
    x_l0: int


def _compressor_inputs(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec | VectorNormKernelSpec, arch: DieMicroarchSpec,
) -> _CompressorInputs:
    quantized = (
        op.abi_binding.implementation_id in _QUANT_COMPRESSOR_IDS
        or op.abi_binding.aclnn_symbol in _QUANT_COMPRESSOR_IDS
    )
    if quantized and not arch.has_l0c_to_ub:
        raise UnmodeledCapabilityError(
            capability="QuantCompressor", entry=op.occurrence_key[3],
            code="quant_compressor_requires_arch35",
            message="QuantCompressor requires Ascend A5 (Arch35) hardware",
        )
    die, sector = op.occurrence_key[2], arch.l2_sector_bytes
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    aics = stream.aic_core_partition or tuple(range(arch.aic_count))
    aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    wkv_port = _find_port(op.input_ports, "w_kv", "wkv", "weight_kv")
    wgate_port = _find_port(op.input_ports, "w_gate", "wgate", "weight_gate")
    x_port = _find_port(op.input_ports, "x", "input", "hidden_states")
    out_port = _find_port(op.output_ports, "cmp_kv", "compressed_kv", "compressed_out", "output", "out")
    state_in_port = _find_port(op.input_ports, "state_cache", "state", "ring_state")
    state_out_port = _find_port(op.output_ports, "state_cache", "cache_out", "kv_cache") or state_in_port
    ape_port = _find_port(op.input_ports, "ape")
    norm_port = _find_port(op.input_ports, "norm_weight", "gamma")
    rope_sin_port = _find_port(op.input_ports, "rope_sin", "sin")
    rope_cos_port = _find_port(op.input_ports, "rope_cos", "cos")

    pool_params = None
    spec_output_dtype = spec.output_dtype
    match spec:
        case SparseIndexerKernelSpec():
            tokens = spec.query_tokens
            head_dim = spec.index_dim
            hidden = (
                x_port.logical_shape[-1] if x_port is not None and x_port.logical_shape
                else wkv_port.logical_shape[-1] if wkv_port is not None and len(wkv_port.logical_shape) >= 2
                else spec.scanned_rows
            )
            coff = (
                max(1, wkv_port.logical_shape[0] // max(1, head_dim))
                if wkv_port is not None and len(wkv_port.logical_shape) >= 2
                else max(1, spec.index_heads)
            )
            cmp_ratio = max(1, spec.compress_ratio)
            batch = max(1, len(spec.request_spans) or spec.batch_size)
            completed_rows = (prod(out_port.logical_shape[:-1])
                              if out_port is not None and len(out_port.logical_shape) >= 2 else tokens // cmp_ratio)
            spans, page = spec.request_spans, spec.page_size
            in_dtype = str(spec.query_dtype)
            weight_dtype = str(wkv_port.dtype if wkv_port is not None else (spec.cache_dtype if quantized else spec.query_dtype))
            out_dtype = str(out_port.dtype if out_port is not None else (spec.query_dtype if spec_output_dtype == DTypeCode.INT32 else spec_output_dtype))
            fused_cube = hidden > 0
        case VectorNormKernelSpec():
            pool_params = spec.compression_pool.value if spec.compression_pool.present else None
            tokens = (
                prod(x_port.logical_shape[:-1]) if x_port is not None and len(x_port.logical_shape) >= 2
                else pool_params.valid_rows if pool_params and pool_params.valid_rows else spec.rows
            )
            head_dim = pool_params.width if pool_params is not None else spec.width
            hidden = (
                x_port.logical_shape[-1] if x_port is not None and len(x_port.logical_shape) >= 2 and wkv_port is not None
                else wkv_port.logical_shape[-1] if wkv_port is not None and len(wkv_port.logical_shape) >= 2
                else 0
            )
            coff = (
                pool_params.expansion if pool_params is not None
                else max(1, wkv_port.logical_shape[0] // max(1, head_dim))
                if wkv_port is not None and len(wkv_port.logical_shape) >= 2 else 1
            )
            cmp_ratio = pool_params.ratio if pool_params is not None else _COMPRESSOR_DEFAULT_RATIO
            batch = max(
                1,
                x_port.logical_shape[0] if x_port is not None and len(x_port.logical_shape) == 3
                else op.logical_attrs.sequence_count.value_or(1),
            )
            completed_rows = (
                pool_params.completed_rows if pool_params is not None
                else prod(out_port.logical_shape[:-1]) if out_port is not None and len(out_port.logical_shape) >= 2
                else max(1, tokens)
            )
            in_dtype = str(spec.input_dtype)
            weight_dtype = str(wkv_port.dtype if wkv_port is not None else spec.input_dtype)
            out_dtype = str(out_port.dtype if out_port is not None else spec_output_dtype)
            fused_cube = hidden > 0 and wkv_port is not None
            spans, page = (), cmp_ratio

    if min(tokens, head_dim, coff, cmp_ratio) <= 0:
        raise ValueError("compressor_requires_positive_geometry")
    if state_in_port is not None and len(state_in_port.logical_shape) >= 3:
        page = state_in_port.logical_shape[1]
    window = compression_window(
        tokens=tokens, ratio=cmp_ratio, expansion=coff, page=page, batch=batch,
        spans=spans, declared=completed_rows, history=op.logical_attrs.history_tokens,
    )
    ports = _CompressorPorts(
        ape_port=ape_port, norm_port=norm_port, out_port=out_port, rope_cos_port=rope_cos_port,
        rope_sin_port=rope_sin_port, state_in_port=state_in_port, state_out_port=state_out_port,
        wgate_port=wgate_port, wkv_port=wkv_port, x_port=x_port,
    )
    return _CompressorInputs(
        ports=ports, aics=aics, aivs=aivs, batch=batch, cmp_ratio=cmp_ratio, coff=coff, die=die,
        fused_cube=fused_cube, head_dim=head_dim, hidden=hidden, in_dtype=in_dtype, out_dtype=out_dtype,
        pool_params=pool_params, quantized=quantized, sector=sector, spans=spans, tokens=tokens,
        weight_dtype=weight_dtype, window=window,
    )


def _compression_traffic(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, inputs: _CompressorInputs,
) -> _CompressionTraffic:
    completed_rows = inputs.window.completed
    # CONTINUOUS stores a KV and a score row for each new input. Each
    # stream has coff*D channels, of which only D are needed per old group.
    state_stride = _COMPRESSOR_PAIR_STREAMS * inputs.head_dim * _ACC_BYTES
    state_reads = compressor_transfer(inputs.die, arch, inputs.ports.state_in_port, "read", inputs.window.history * state_stride)
    state_writes = compressor_transfer(inputs.die, arch, inputs.ports.state_out_port, "write", inputs.tokens * inputs.coff * state_stride)
    page_accesses = compressor_metadata(op, arch, inputs.window.pages, inputs.batch)
    out_bytes = _bytes(completed_rows, inputs.head_dim, inputs.out_dtype)
    result_writes = compressor_transfer(inputs.die, arch, inputs.ports.out_port, "write", out_bytes)
    reduce_width = inputs.cmp_ratio * inputs.coff
    exps = completed_rows * inputs.head_dim * reduce_width
    ring_ops = (completed_rows * inputs.head_dim * (reduce_width * _COMPRESSOR_POOL_PASSES - _COMPRESSOR_POOL_REDUCTIONS)
                + inputs.tokens * inputs.coff * inputs.head_dim)  # add APE once to each new score

    paired_ms = hw.primitive_band("P13_crosscore_sync", "mode2_paired_ns").value_or(0.0) / NS_PER_MS
    aiv_barrier_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0) / NS_PER_MS
    aic_barrier_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aic_barrier_ns").value_or(aiv_barrier_ms * NS_PER_MS) / NS_PER_MS
    return _CompressionTraffic(
        aic_barrier_ms=aic_barrier_ms, aiv_barrier_ms=aiv_barrier_ms, exps=exps, page_accesses=page_accesses,
        paired_ms=paired_ms, result_writes=result_writes, ring_ops=ring_ops, state_reads=state_reads,
        state_writes=state_writes,
    )


def _compression_tiles(inputs: _CompressorInputs, arch: DieMicroarchSpec) -> _CompressionTiles:
    completed_rows = inputs.window.completed
    precision = _precision(inputs.in_dtype)
    used_aic = len(inputs.aics)
    seq_per_req = max((q for q, _ in inputs.spans), default=_ceil_div(inputs.tokens, inputs.batch))
    full_load = (inputs.ports.x_port is not None and len(inputs.ports.x_port.logical_shape) == 3) and (
        (seq_per_req <= _COMPRESSOR_FULL_LOAD_MAX_SEQ_A5 and inputs.tokens <= _COMPRESSOR_FULL_LOAD_MAX_TOK_A5)
        if arch.has_l0c_to_ub
        else (seq_per_req <= _COMPRESSOR_FULL_LOAD_MAX_SEQ_A3 and inputs.tokens <= _COMPRESSOR_FULL_LOAD_MAX_TOK_A3)
    )
    m_base = (
        _COMPRESSOR_A5_M_BASE if arch.has_l0c_to_ub
        else (_COMPRESSOR_A3_FULL_M_BASE if full_load or inputs.coff == 2 else _COMPRESSOR_A5_M_BASE)
    )
    d_base_raw = (
        _COMPRESSOR_FULL_LOAD_N_BASE // (inputs.coff * 2) if full_load
        else (_COMPRESSOR_A5_NORMAL_D_BASE_NUM // inputs.coff if arch.has_l0c_to_ub else _COMPRESSOR_A3_NORMAL_D_BASE)
    )
    d_base = max(1, min(inputs.head_dim, d_base_raw))
    d_base_num = _ceil_div(inputs.head_dim, d_base)
    m_base_num = _ceil_div(inputs.tokens, m_base)
    core_group_num = max(1, used_aic // d_base_num)
    k_align = _COMPRESSOR_INT8_K_ALIGN if _payload_bytes(1, inputs.in_dtype) == 1 else _CUBE_ROW_ALIGNMENT
    k_extent = align_up(inputs.hidden, k_align)
    k_base_num = min(core_group_num, k_extent // k_align) if d_base_num * m_base_num < used_aic else 1
    # SplitK truncates all but the last panel to whole K fractals. All
    # K owners process every M tile. Otherwise groups cycle through M.
    k_base = _ceil_div(k_extent, k_base_num) // k_align * k_align
    k_peak = max(k_base, k_extent - (k_base_num - 1) * k_base)
    m_groups = 1 if k_base_num > 1 else min(m_base_num, core_group_num)
    m_loop_num = _ceil_div(m_base_num, m_groups)
    active_aic = min(used_aic, d_base_num * k_base_num * m_groups)
    active_aiv = compressor_vector_owners(inputs.window.groups, inputs.head_dim, len(inputs.aivs), split_k=k_base_num > 1)
    cube_owners, vec_owners = inputs.aics[:active_aic], inputs.aivs[:active_aiv]
    m_extent = align_up(inputs.tokens, _CUBE_ROW_ALIGNMENT)
    m_peak = (m_loop_num - 1) * m_base + min(m_base, m_extent - (m_loop_num - 1) * m_groups * m_base)
    n_extent = align_up(inputs.head_dim, _CUBE_ROW_ALIGNMENT)
    lanes = m_extent * k_extent * n_extent / (m_peak * k_peak * align_up(d_base, _CUBE_ROW_ALIGNMENT))
    useful_flops = float(_COMPRESSOR_DUAL_GEMM_FLOP_FACTOR * inputs.tokens * inputs.hidden * inputs.coff * inputs.head_dim)
    cube_flops = float(_COMPRESSOR_DUAL_GEMM_FLOP_FACTOR * m_extent * k_extent * n_extent * inputs.coff)
    # Each M_L0_BASE rectangle reloads B. For each coefficient a
    # concatenated KV/gate N panel is visited in N_L0_BASE chunks.
    n_visits = inputs.coff * _ceil_div(2 * n_extent, _COMPRESSOR_L0_TILE)
    m_visits = _ceil_div(m_extent, _COMPRESSOR_L0_TILE)
    x_l0 = m_extent * n_visits * _payload_bytes(k_extent, inputs.in_dtype)
    w_l0 = m_visits * 2 * inputs.coff * n_extent * _payload_bytes(k_extent, inputs.weight_dtype)

    # Both A3 and A5 route Cube MM1 (KV + Gate) partials through FP32 GM workspace.
    mm1_per_group_bytes = m_base * inputs.head_dim * inputs.coff * _ACC_BYTES
    mm1_ws_peak = 2 * _COMPRESSOR_DB_RATIO * core_group_num * mm1_per_group_bytes
    tail_cache_peak = (2 * _COMPRESSOR_DB_RATIO * inputs.cmp_ratio * inputs.head_dim * _ACC_BYTES) if inputs.coff == 2 else 0
    vec1_res_peak = (
        0 if inputs.quantized
        else _COMPRESSOR_DB_RATIO * core_group_num * m_base * inputs.head_dim * _COMPRESSOR_N_SYNC_BLOCKS * _ACC_BYTES
    )
    ws_peak = mm1_ws_peak + tail_cache_peak + vec1_res_peak

    mm1_handoff_bytes = 2 * k_base_num * inputs.tokens * inputs.coff * inputs.head_dim * _ACC_BYTES
    vec1_handoff_bytes = 0 if inputs.quantized else completed_rows * inputs.head_dim * _ACC_BYTES
    return _CompressionTiles(
        active_aic=active_aic, active_aiv=active_aiv, cube_flops=cube_flops, cube_owners=cube_owners,
        d_base_num=d_base_num, k_base_num=k_base_num, lanes=lanes, m_base_num=m_base_num,
        m_loop_num=m_loop_num, m_peak=m_peak, mm1_handoff_bytes=mm1_handoff_bytes,
        mm1_ws_peak=mm1_ws_peak, precision=precision, useful_flops=useful_flops,
        vec1_handoff_bytes=vec1_handoff_bytes, vec1_res_peak=vec1_res_peak, vec_owners=vec_owners,
        w_l0=w_l0, ws_peak=ws_peak, x_l0=x_l0,
    )


def _fused_compressor(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, inputs: _CompressorInputs,
    traffic: _CompressionTraffic, tiles: _CompressionTiles,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta, tuple[tuple[ComputePrecision, float], ...]]:
    completed_rows = inputs.window.completed
    x_bytes = inputs.ports.x_port.physical_bytes if inputs.ports.x_port is not None else _bytes(inputs.tokens, inputs.hidden, inputs.in_dtype)
    w_kv_bytes = inputs.ports.wkv_port.physical_bytes if inputs.ports.wkv_port is not None else _bytes(inputs.coff * inputs.head_dim, inputs.hidden, inputs.weight_dtype)
    w_gate_bytes = inputs.ports.wgate_port.physical_bytes if inputs.ports.wgate_port is not None else _bytes(inputs.coff * inputs.head_dim, inputs.hidden, inputs.weight_dtype)
    ape_bytes = inputs.ports.ape_port.payload_bytes if inputs.ports.ape_port is not None else inputs.cmp_ratio * inputs.coff * inputs.head_dim * _ACC_BYTES
    l2_cap = _l2_residency_bytes(arch)
    # Workspace slots are recycled. Only the live double buffer competes
    # with operand reuse, not all past iterations' stores.
    ws_live = min(tiles.mm1_handoff_bytes, tiles.mm1_ws_peak) + min(tiles.vec1_handoff_bytes, tiles.vec1_res_peak)
    inputs_total = x_bytes + w_kv_bytes + w_gate_bytes + sum(a.aligned_bytes for a in traffic.page_accesses)
    ws_resident = ws_live + inputs_total <= l2_cap
    ws_hit = tiles.mm1_handoff_bytes if ws_resident else 0
    vec1_hit = tiles.vec1_handoff_bytes if ws_resident else 0
    x_reads = compressor_transfer(inputs.die, arch, inputs.ports.x_port, "read", x_bytes, cube=True, copies=tiles.d_base_num,
                                  reusable=x_bytes <= l2_cap)
    w_reads = tuple(a for port, size in ((inputs.ports.wkv_port, w_kv_bytes), (inputs.ports.wgate_port, w_gate_bytes))
                    for a in compressor_transfer(inputs.die, arch, port, "read", size, cube=True, copies=tiles.m_base_num,
                                                 reusable=inputs_total <= l2_cap))
    load_cap = matrix_load_cap(hw, arch, tiles.active_aic, a_bytes=tiles.x_l0, b_bytes=tiles.w_l0, transpose_b=True)
    fraction = min(tiles.lanes / tiles.active_aic, 1.0)
    cube_caps = (*_cube_read_caps(hw, tiles.active_aic), PipeCapTerm("aic", fraction * tiles.active_aic / arch.aic_count),
                 replace(load_cap, max_rate=load_cap.max_rate * fraction))
    fix_rate = _primitive_rate(hw, "P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
    if fix_rate > 0:
        cube_caps += (PipeCapTerm("fixpipe", fix_rate * tiles.active_aic / MS_PER_SECOND),)
    fix_setup_ms = _primitive_rate(hw, "P03_fixpipe", "setup_ns") / NS_PER_MS
    aiv_read_caps = _aiv_copy_caps(hw, arch, "read", tiles.active_aiv)
    aiv_write_caps = _aiv_copy_caps(hw, arch, "write", tiles.active_aiv)
    partial_values = _COMPRESSOR_PAIR_STREAMS * inputs.tokens * inputs.coff * inputs.head_dim
    splitk_reduce_ops = (tiles.k_base_num - 1) * partial_values
    dequant_ops = _COMPRESSOR_DEQUANT_OPS * partial_values if inputs.quantized else 0
    vec1_ops = splitk_reduce_ops + dequant_ops + traffic.ring_ops
    aiv_alu_caps = compressor_pool_caps(hw, arch, tiles.active_aiv, vec1_ops, traffic.exps)
    ape_reads = compressor_transfer(inputs.die, arch, inputs.ports.ape_port, "read", ape_bytes, copies=tiles.m_loop_num,
                                    reusable=ape_bytes <= l2_cap)

    cube_stage = LeafStageSpec(
        "compressor_cube_proj",
        ResourceWorkTerms(
            aic_flops=((tiles.precision, tiles.cube_flops),),
            mte1_bytes=tiles.x_l0 + tiles.w_l0,
            fixpipe_bytes=tiles.mm1_handoff_bytes,
        ),
        hbm_accesses=(
            *x_reads, *w_reads,
            *(replace(a, copy_pipe="fixpipe") for a in _access(inputs.die, "write", tiles.mm1_handoff_bytes, inputs.sector, hit=ws_hit)),
        ),
        placement=(PipePlacement("aic", tiles.cube_owners), PipePlacement("mte1", tiles.cube_owners),
                   PipePlacement("mte2_aic", tiles.cube_owners), PipePlacement("fixpipe", tiles.cube_owners)),
        caps=cube_caps,
        latency_ms=2 * inputs.coff * _ceil_div(tiles.m_peak, _COMPRESSOR_L0_TILE) * fix_setup_ms, latency_from_first_service=True,
    )
    cv_sync_stage = LeafStageSpec(
        "compressor_cv_sync",
        stage_role=StageRole.SYNC,
        latency_ms=tiles.m_loop_num * (traffic.aic_barrier_ms + traffic.paired_ms + traffic.aiv_barrier_ms + traffic.paired_ms),
    )
    vec1_writes = traffic.result_writes if inputs.quantized else _access(inputs.die, "write", tiles.vec1_handoff_bytes, inputs.sector, hit=vec1_hit)
    vec1_stage = LeafStageSpec(
        "compressor_ring_pool",
        ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", vec1_ops),)),
        hbm_accesses=(
            *_access(inputs.die, "read", tiles.mm1_handoff_bytes, inputs.sector, hit=ws_hit),
            *traffic.page_accesses, *traffic.state_reads, *ape_reads, *traffic.state_writes, *vec1_writes,
        ),
        placement=(PipePlacement("mte2_aiv", tiles.vec_owners), PipePlacement("aiv", tiles.vec_owners),
                   PipePlacement("mte3", tiles.vec_owners)),
        caps=(*aiv_read_caps, *aiv_alu_caps, *aiv_write_caps),
    )
    stages: list[LeafStageSpec] = [cube_stage, cv_sync_stage, vec1_stage]
    if not inputs.quantized:
        sync_rounds = max(1, _ceil_div(tiles.m_loop_num, _COMPRESSOR_N_SYNC_BLOCKS))
        stages.append(LeafStageSpec(
            "compressor_vec_sync", stage_role=StageRole.SYNC, latency_ms=sync_rounds * traffic.aiv_barrier_ms,
        ))
    if not inputs.quantized and completed_rows:
        # SplitCoreV2 partitions compressed rows, not the larger set of
        # projected tokens. Only the rotary suffix consumes sin/cos.
        norm_owners = inputs.aivs[:completed_rows]
        count = len(norm_owners)
        if (inputs.ports.rope_sin_port is None) != (inputs.ports.rope_cos_port is None):
            raise ValueError("compressor_requires_both_rope_planes")
        rope_dim = inputs.ports.rope_sin_port.logical_shape[-1] if inputs.ports.rope_sin_port is not None else 0
        if rope_dim > inputs.head_dim or (inputs.ports.rope_cos_port is not None and inputs.ports.rope_cos_port.logical_shape[-1] != rope_dim):
            raise ValueError("compressor_rope_width_mismatch")
        rope_reads = tuple(a for p in (inputs.ports.rope_sin_port, inputs.ports.rope_cos_port) if p is not None
                           for a in compressor_transfer(inputs.die, arch, p, "read", _bytes(completed_rows, rope_dim, str(p.dtype))))
        norm_bytes = inputs.ports.norm_port.payload_bytes if inputs.ports.norm_port is not None else inputs.head_dim * _ACC_BYTES
        norm_reads = compressor_transfer(inputs.die, arch, inputs.ports.norm_port, "read", norm_bytes, copies=count,
                                         reusable=norm_bytes <= l2_cap)
        vec2_ops = sum(rms_work(completed_rows, inputs.head_dim)) + completed_rows * rope_dim * _COMPRESSOR_ROPE_OPS
        stages.append(LeafStageSpec(
            "compressor_norm_rope", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", vec2_ops),)),
            hbm_accesses=(
                *_access(inputs.die, "read", tiles.vec1_handoff_bytes, inputs.sector, hit=vec1_hit),
                *norm_reads, *rope_reads, *traffic.result_writes,
            ),
            placement=(
                PipePlacement("mte2_aiv", norm_owners),
                PipePlacement("aiv", norm_owners),
                PipePlacement("mte3", norm_owners),
            ),
            caps=(*_aiv_copy_caps(hw, arch, "read", count), *_aiv_alu_caps(hw, arch, count),
                  *_aiv_copy_caps(hw, arch, "write", count)),
        ))
    useful: tuple[tuple[ComputePrecision, float], ...] = ((tiles.precision, tiles.useful_flops),)
    return tuple(stages), MemoryFootprintDelta(
        workspace_peak_bytes=tiles.ws_peak,
        l2_working_set_bytes=ws_live if ws_resident else 0,
    ), useful


def _compressor(
    op: PhysicalKernelOp, spec: SparseIndexerKernelSpec | VectorNormKernelSpec,
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
) -> tuple[tuple[LeafStageSpec, ...], MemoryFootprintDelta, tuple[tuple[ComputePrecision, float], ...]]:
    """Fused Cube+Vector Compressor / QuantCompressor and projected AIV pools."""
    inputs = _compressor_inputs(op, spec, arch)
    traffic = _compression_traffic(op, hw, arch, inputs)
    if inputs.fused_cube:
        return _fused_compressor(hw, arch, inputs, traffic, _compression_tiles(inputs, arch))

    completed_rows = inputs.window.completed
    ring_ops, exps = traffic.ring_ops, traffic.exps
    # The projected ABI receives KV and score from separate GEMMs.
    # Its caller also owns RMSNorm unless weights are explicitly bound.
    owners = inputs.aivs[:compressor_vector_owners(inputs.window.groups, inputs.head_dim, len(inputs.aivs), split_k=False)]
    active_aiv = len(owners)
    projected = (_find_port(op.input_ports, "kv", "values"), _find_port(op.input_ports, "score", "gates"))
    reads = tuple(a for p in projected for a in compressor_transfer(
        inputs.die, arch, p, "read", _bytes(inputs.tokens, inputs.coff * inputs.head_dim, str(p.dtype) if p else inputs.in_dtype)))
    if inputs.ports.ape_port is not None:
        reads += compressor_transfer(inputs.die, arch, inputs.ports.ape_port, "read", inputs.ports.ape_port.payload_bytes)
    if inputs.ports.norm_port is not None and completed_rows:
        reads += compressor_transfer(inputs.die, arch, inputs.ports.norm_port, "read", inputs.ports.norm_port.payload_bytes)
        ring_ops += sum(rms_work(completed_rows, inputs.head_dim))
    if inputs.pool_params and inputs.pool_params.projection_passes.present:
        ring_ops = inputs.pool_params.arithmetic()
        exps = 0
    aiv_read_caps = _aiv_copy_caps(hw, arch, "read", active_aiv)
    aiv_write_caps = _aiv_copy_caps(hw, arch, "write", active_aiv)
    aiv_alu_caps = compressor_pool_caps(hw, arch, active_aiv, ring_ops, exps)
    stages_aiv = (
        LeafStageSpec(
            "compressor_ring_pool",
            ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", ring_ops),)),
            hbm_accesses=(*traffic.page_accesses, *reads, *traffic.state_reads, *traffic.state_writes, *traffic.result_writes),
            placement=(PipePlacement("mte2_aiv", owners), PipePlacement("aiv", owners), PipePlacement("mte3", owners)),
            caps=(*aiv_read_caps, *aiv_alu_caps, *aiv_write_caps),
        ),
        LeafStageSpec("compressor_vec_sync", stage_role=StageRole.SYNC, latency_ms=traffic.aiv_barrier_ms),
    )
    return stages_aiv, MemoryFootprintDelta(), ()
