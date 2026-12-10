# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MegaMoe chunked comm-compute overlap DAG, A3 BF16 fusion, and feasibility proofs.

[Role] Replace serial pairwise MegaMoe chains with chunked wave-pipelined DAGs
  routed through ``fabric_physics.build_pipelined_mc2_dag`` (3-wave A5 ring depth,
  lag clamping + AIC tail drain, paired AIV0/AIV1 placement, shared expert overlap).
[Invariants] Strictly directional tx/rx ports; exact work conservation across waves;
  zero serial pairwise chaining; pure hardware-physics feasibility verification.
[Timeouts & Locks] Pure in-memory scheduling and proof checks; no locks.
[Side-Effect Policy] Returns immutable LeafStageSpec tuples, SyncEdges, and verdicts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import ceil
from types import MappingProxyType
from typing import Final

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafStageSpec,
    PipeCapTerm,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    LeafKernelSpec,
    MatrixKernelSpec,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
    SpecializedVectorAbi,
)
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    MC2_MEGAMOE_RING_DEPTH,
    CollectiveKind,
    DirectedPeerFlow,
    Mc2PipelineConfig,
    Mc2WaveSpec,
    WireExchangeOptions,
    WireRoundTraffic,
    build_pipelined_mc2_dag,
    emit_wire_exchange_stages,
    resolve_fabric_route,
    resolve_hccl_executor,
)
from mindie_agent.sim.prediction.operators.vector.leaf import (
    CLAMPED_SWIGLU_KIND,
    STEP5_SWIGLU_KIND,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import ArchId, DatapathCapabilitySpec, SourceRef
from mindie_agent.sim.schema.scenario import PhysicalFeasibilityVerdict
from mindie_agent.sim.schema.step import MS_PER_SECOND, NS_PER_MS
from mindie_agent.sim.templates.contracts import MegaKernelFeasibilityProof

from .ep_dispatch_combine import (
    COMM_QUANT_MODE_INT8,
    COMM_QUANT_MODE_MX,
    COMM_QUANT_OPS_PER_ELEMENT,
    FLOAT_ROWS,
    INT8_QUANT_OPS,
    INT32_BYTES,
    aiv_triple_placement,
    merge_wire_emission,
    port_accesses,
    ports_bytes,
    precision,
    resolve_peer_flows,
    row_bytes,
    row_format,
    wire_row_geometry,
)

TARGET_BACKEND: Final[str] = "ascend"

_OPS_TRANSFORMER_REPO: Final[str] = "cann/ops-transformer"
_OPS_TRANSFORMER_REV: Final[str] = "db1f92d4c8e678068b6ab546a7179606caafcabf"
MEGAMOE_WAVE_A8W8_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/mega_moe/op_kernel/arch35/mega_moe_wave_a8w8.h",
    "dbe1cb74fbb3db5ce21c076225e37726940b47112d3c7e5a94edebb8c8c611e1",
)
MEGAMOE_WAVE_A8W4_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/mega_moe/op_kernel/arch35/mega_moe_wave_a8w4.h",
    "a2c50ede92e849483437b19d3a4b4e9103ef64ab00cad0fce49950ac98003521",
)
MEGAMOE_GM_LAYOUT_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/mega_moe/op_kernel/arch35_92/common/mega_moe_gm_layout.h",
    "a648f0ad5bf8da711f63d38b95751edbb538c60414079592835f872faff71e21",
)
MEGAMOE_TILING_CALC_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/mega_moe/op_host/op_tiling/arch35_92/mega_moe_tiling_buffer_calc.h",
    "fc7d4e73db77e895fb84d1794c46e16a8cc36b658b026f002034e56bd5971fc3",
)
MEGAMOE_KERNEL_A3_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/mega_moe/op_kernel/arch22/mega_moe_kernel_a3.hpp",
    "8f1854240edcbdca721b90c06803c5f62e039eb3922c5bb274e1d9c4943d589a",
)
SOURCE_REFS: Final[tuple[SourceRef, ...]] = (
    MEGAMOE_WAVE_A8W8_SOURCE, MEGAMOE_WAVE_A8W4_SOURCE,
    MEGAMOE_GM_LAYOUT_SOURCE, MEGAMOE_TILING_CALC_SOURCE, MEGAMOE_KERNEL_A3_SOURCE,
)

MEGAMOE_L1_TILE_M: Final[int] = 256
MEGAMOE_L1_TILE_N: Final[int] = 256
MEGAMOE_GMM1_WAVE_GROUP_FACTOR: Final[int] = 4
MEGAMOE_GMM2_LAG_MIN_TOKENS_A8W8: Final[int] = 4096
MEGAMOE_GMM2_LAG_MIN_TOKENS_A8W4: Final[int] = 2048
MEGAMOE_A3_PERMUTE_CHUNK_ROWS: Final[int] = 1024
_FUSED_MC2_QUANTIZED_MODE: Final[int] = 3
_FUSED_MC2_A3_MAX_EP: Final[int] = 32
_FUSED_MC2_MAX_EP: Final[int] = 64
_FUSED_MC2_MAX_TOPK: Final[int] = 16
_FUSED_MC2_MIN_HIDDEN: Final[int] = 1024
_FUSED_MC2_MAX_HIDDEN: Final[int] = 8192
_FUSED_MC2_HIDDEN_ALIGN: Final[int] = 512
_FUSED_MC2_MIN_INTER: Final[int] = 256
_FUSED_MC2_MAX_INTER: Final[int] = 4096
_FUSED_MC2_INTER_ALIGN: Final[int] = 128
_SWIGLU_CORE_OPS_PER_ELEMENT: Final[int] = 5
_CLAMPED_SWIGLU_EXTRA_OPS_PER_ELEMENT: Final[int] = 3
_BF16_SWIGLU_OPS_PER_ELEMENT: Final[int] = 8
_BF16_TAIL_BANK_EXPERTS: Final[int] = 2
_FIXPIPE_FP32_BYTES: Final[int] = 4
_GATE_UP_FLOP_FACTOR: Final[int] = 4
_BYTES_PER_GB: Final[int] = 1_000_000_000
_EXPERT_PROJECTION_COUNT: Final[int] = 2
_MEGAMOE_MIN_EP_WORLD_SIZE: Final[int] = 2
_MEGAMOE_SUPPORTED_ARCH_FAMILIES: Final[frozenset[str]] = frozenset({"A3", "A5"})
_MEGAMOE_ARCH22_ID: Final[ArchId] = ArchId("npu_arch_2201")
_MEGAMOE_ARCH35_ID: Final[ArchId] = ArchId("npu_arch_3510")

_UB_BUFFER_BYTES: Final[int] = 128 * 1024
_L1_BUFFER_BYTES: Final[int] = 256 * 1024
_L0A_BUFFER_BYTES: Final[int] = 32 * 1024
_L0B_BUFFER_BYTES: Final[int] = 32 * 1024
_L0C_BUFFER_BYTES: Final[int] = 64 * 1024

MEGAMOE_BUFFERS: Final[Mapping[str, int]] = MappingProxyType({
    "ub": _UB_BUFFER_BYTES, "l1": _L1_BUFFER_BYTES,
    "l0a": _L0A_BUFFER_BYTES, "l0b": _L0B_BUFFER_BYTES, "l0c": _L0C_BUFFER_BYTES,
})
_MATHEMATICAL_ACTIVATION_FAMILIES: Final[Mapping[str, str]] = MappingProxyType({
    "silu": "swiglu", "swiglu": "swiglu", "swigluoai": "swiglu",
    STEP5_SWIGLU_KIND: "swiglu", CLAMPED_SWIGLU_KIND: "swiglu",
    "gelu": "geglu", "geglu": "geglu", "gelu_tanh": "geglu", "gelu_pytorch_tanh": "geglu",
    "situ": "situ", "situglu": "situ",
})


@dataclass(frozen=True, slots=True)
class _FusedExpertGeometry:
    rows: int
    width: int
    inter: int
    routed_prec: ComputePrecision
    shared_rows: int
    shared_prec: ComputePrecision
    routed_gate_weights: int
    routed_down_weights: int
    shared_gate_weights: int
    shared_down_weights: int
    clamp_extra: int
    read_caps: tuple[PipeCapTerm, ...]
    sync_ms: float


def _dram_read_caps(hw: ResolvedHardwareEnv) -> tuple[PipeCapTerm, ...]:
    if not hw.microarch.present:
        return ()
    arch = hw.microarch.value
    dram_rate = next((r for name, r in arch.service_mode_rates_per_s if name == "mte2_aic_dram"), 0.0)
    if not dram_rate:
        nominal = arch.hbm_read_gbps * _BYTES_PER_GB
        dram_rate = min(nominal, hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(nominal))
    return (PipeCapTerm("hbm_r", dram_rate / MS_PER_SECOND, rate_scope="chip_total"),) if dram_rate > 0.0 else ()


def _validate_fused_expert_geometry(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, hw: ResolvedHardwareEnv,
) -> _FusedExpertGeometry:
    routing = spec.routing.value if spec.routing.present else None
    if routing is None or spec.intermediate_size <= 0:
        raise ValueError("mc2_fused_requires_expert_geometry")
    mode, ep = op.abi_binding.fused_mc2_mode, routing.ep_world_size
    if op.abi_binding.implementation_id == "dispatch_ffn_combine":
        eligible = mode == 1 and hw.soc_arch == "A3" and 1 < ep <= _FUSED_MC2_A3_MAX_EP
    else:
        runtime = hw.runtime_env.value if hw.runtime_env.present else None
        if runtime is None or "cann_ops_transformer" not in runtime.installed_providers:
            raise ValueError("cann_megamoe_fusion:optional_package_unavailable")
        eligible = (
            mode in {2, _FUSED_MC2_QUANTIZED_MODE} and hw.soc_arch in _MEGAMOE_SUPPORTED_ARCH_FAMILIES
            and 1 < ep <= _FUSED_MC2_MAX_EP and 1 <= routing.top_k <= _FUSED_MC2_MAX_TOPK
            and _FUSED_MC2_MIN_HIDDEN <= spec.hidden_size <= _FUSED_MC2_MAX_HIDDEN
            and not spec.hidden_size % _FUSED_MC2_HIDDEN_ALIGN
            and _FUSED_MC2_MIN_INTER <= spec.intermediate_size <= _FUSED_MC2_MAX_INTER
            and not spec.intermediate_size % _FUSED_MC2_INTER_ALIGN
            and op.abi_binding.mc2_comm_alg != "hierarchy" and spec.mc2_comm_alg != "hierarchy"
        )
        if mode == _FUSED_MC2_QUANTIZED_MODE:
            eligible &= (hw.soc_arch == "A3" and row_format(spec.dispatch_dtype) == "int8") or (
                hw.soc_arch == "A5" and row_format(spec.dispatch_dtype) in {"mxfp4", "mxfp8"}
            )
    if not eligible or spec.has_lora or spec.has_shared_expert_overlap:
        raise ValueError("mc2_fused_ineligible_abi")
    rows, width, inter = routing.local_received_tokens, spec.hidden_size, spec.intermediate_size
    routed_wt = tuple(p for p in op.input_ports if p.port_name in {"weight1", "weight2"})
    shared_wt = tuple(p for p in op.input_ports if p.port_name in {"shared_weight1", "shared_weight2"})
    if rows and not routed_wt:
        raise ModelingError("mc2_fused_requires_routed_weight_operands")
    routed_prec = precision(routed_wt[0].dtype if routed_wt else spec.dispatch_dtype)
    shared_rows = round(spec.tokens) if mode == _FUSED_MC2_QUANTIZED_MODE and shared_wt else 0
    shared_prec = precision(shared_wt[0].dtype) if shared_rows else routed_prec
    routed_g1 = sum(p.physical_bytes + p.scale_bytes for p in routed_wt if p.port_name == "weight1")
    routed_g2 = sum(p.physical_bytes + p.scale_bytes for p in routed_wt if p.port_name == "weight2")
    shared_g1 = sum(p.physical_bytes + p.scale_bytes for p in shared_wt if p.port_name == "shared_weight1") if shared_rows else 0
    shared_g2 = sum(p.physical_bytes + p.scale_bytes for p in shared_wt if p.port_name == "shared_weight2") if shared_rows else 0
    clamp = (
        _CLAMPED_SWIGLU_EXTRA_OPS_PER_ELEMENT
        if (op.semantics.present and isinstance(op.semantics.value, NormPointwiseSemantics)
            and op.semantics.value.activation.clamp_limit.value_or(0.0) > 0.0)
        or op.logical_attrs.activation_kind.text_or("") == "swiglu_clamped"
        else 0
    )
    sync_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0) / NS_PER_MS
    return _FusedExpertGeometry(
        rows, width, inter, routed_prec, shared_rows, shared_prec,
        routed_g1, routed_g2, shared_g1, shared_g2, clamp, _dram_read_caps(hw), sync_ms,
    )


def _expert_stages(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, hw: ResolvedHardwareEnv,
) -> tuple[LeafStageSpec, LeafStageSpec, LeafStageSpec]:
    """Build aggregate (gate_up, swiglu, down) expert stages for work-conservation checks."""
    geo = _validate_fused_expert_geometry(op, spec, hw)
    g1_wt, g2_wt = geo.routed_gate_weights + geo.shared_gate_weights, geo.routed_down_weights + geo.shared_down_weights
    disp = geo.rows * row_bytes(geo.width, spec.dispatch_dtype) + geo.shared_rows * row_bytes(geo.width, geo.shared_prec)
    inter_b = (geo.rows + geo.shared_rows) * row_bytes(geo.inter, spec.dispatch_dtype)
    swiglu = (geo.rows + geo.shared_rows) * geo.inter * (_SWIGLU_CORE_OPS_PER_ELEMENT + geo.clamp_extra)
    gate = ResourceWorkTerms(
        aic_flops=tuple((dt, cnt * _GATE_UP_FLOP_FACTOR * geo.width * geo.inter) for dt, cnt in ((geo.routed_prec, geo.rows), (geo.shared_prec, geo.shared_rows)) if cnt),
        mte2_aic_bytes=g1_wt, mte1_bytes=g1_wt + disp, hbm_read_bytes=g1_wt,
        fixpipe_bytes=(geo.rows + geo.shared_rows) * geo.inter * 2 * _FIXPIPE_FP32_BYTES,
    )
    act = ResourceWorkTerms(aiv_ops=swiglu, aiv_ops_by_dtype=(("fp32", swiglu),), mte3_bytes=inter_b)
    down = ResourceWorkTerms(
        aic_flops=tuple((dt, cnt * 2 * geo.width * geo.inter) for dt, cnt in ((geo.routed_prec, geo.rows), (geo.shared_prec, geo.shared_rows)) if cnt),
        mte2_aic_bytes=g2_wt, mte1_bytes=g2_wt + inter_b, hbm_read_bytes=g2_wt,
        fixpipe_bytes=(geo.rows + geo.shared_rows) * geo.width * _FIXPIPE_FP32_BYTES,
    )
    return (
        LeafStageSpec("gate_up", gate, caps=geo.read_caps if g1_wt else ()),
        LeafStageSpec("swiglu", act, latency_ms=geo.sync_ms),
        LeafStageSpec("down", down, caps=geo.read_caps if g2_wt else (), latency_ms=geo.sync_ms),
    )


def _partition_value(total: int, waves: int, idx: int) -> int:
    base, rem = divmod(total, waves)
    return base + (1 if idx < rem else 0)


def _split_flows_by_weight(flows: tuple[DirectedPeerFlow, ...], weights: Sequence[int], idx: int) -> tuple[DirectedPeerFlow, ...]:
    total_w, waves = sum(weights), len(weights)
    if total_w <= 0:
        return tuple(DirectedPeerFlow(f.peer_rank_index, part, f.explicit_port) for f in flows if (part := _partition_value(f.byte_count, waves, idx)) > 0)
    prefix, prefix_next = sum(weights[:idx]), sum(weights[:idx + 1])
    out: list[DirectedPeerFlow] = []
    for flow in flows:
        if (part := flow.byte_count * prefix_next // total_w - flow.byte_count * prefix // total_w) > 0:
            out.append(DirectedPeerFlow(flow.peer_rank_index, part, flow.explicit_port))
    return tuple(out)


def _megamoe_wave_schedule(spec: MoeDispatchKernelSpec, hw: ResolvedHardwareEnv, geo: _FusedExpertGeometry) -> tuple[int, int, int]:
    """Return ``(wave_count, ring_depth, gmm2_lag)`` from MegaMoe wave geometry."""
    routing = spec.routing.value
    if hw.soc_arch == "A5":
        n_aic = hw.microarch.value.aic_count if hw.microarch.present else 1
        gmm1_g = ceil(MEGAMOE_GMM1_WAVE_GROUP_FACTOR * n_aic / max(1, ceil((2 * geo.inter) / MEGAMOE_L1_TILE_N)))
        gmm2_g = ceil(n_aic / max(1, ceil(geo.width / MEGAMOE_L1_TILE_N)))
        m_groups_per_wave = max(1, max(gmm1_g, gmm2_g))
        if routing.per_expert_token_counts:
            g_total = sum(ceil(cnt / MEGAMOE_L1_TILE_M) for cnt in routing.per_expert_token_counts if cnt > 0)
        else:
            local_exp = max(1, routing.num_physical_experts // max(1, routing.ep_world_size))
            per_exp = ceil(geo.rows / local_exp) if geo.rows > 0 else 0
            g_total = local_exp * ceil(per_exp / MEGAMOE_L1_TILE_M) if per_exp > 0 else 1
        waves = max(1, ceil(max(1, g_total) / m_groups_per_wave), spec.internal_chunks if spec.internal_chunks > 1 else 1)
        lag_min = MEGAMOE_GMM2_LAG_MIN_TOKENS_A8W4 if geo.routed_prec in {"mxfp4", "fp4_e2m1", "int4"} else MEGAMOE_GMM2_LAG_MIN_TOKENS_A8W8
        return waves, MC2_MEGAMOE_RING_DEPTH, 1 if geo.rows >= lag_min else 0
    return max(1, ceil(max(1, spec.tokens) / MEGAMOE_A3_PERMUTE_CHUNK_ROWS), spec.internal_chunks), 1, 0


def _wave_wire_stage(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec, stage_id: str,
    outgoing: tuple[DirectedPeerFlow, ...], incoming: tuple[DirectedPeerFlow, ...], *,
    combine: bool, charge_startup: bool, aiv_owners: tuple[int, ...],
) -> tuple[Slot[LeafStageSpec], LeafStageSpec | None, float]:
    if not outgoing and not incoming:
        return EMPTY_SLOT, None, 0.0
    if not op.hccl_group.present or op.hccl_group.value.fabric_tier == "infer":
        raise ValueError("mc2_communication_requires_fabric_tier")
    route = resolve_fabric_route(hw, op.hccl_group.value, local_die=op.occurrence_key[2])
    payload = max(sum(f.byte_count for f in outgoing), sum(f.byte_count for f in incoming))
    collective: CollectiveKind = "mc2_combine" if combine else "mc2_dispatch"
    executor = resolve_hccl_executor(
        op, hw, route, collective=collective, payload_bytes=payload,
        dtype=row_format(spec.combine_dtype if combine else spec.dispatch_dtype), reduce_op="none",
    )
    emission = emit_wire_exchange_stages(
        route, executor, (WireRoundTraffic(stage_id, outgoing, incoming),),
        WireExchangeOptions(
            collective=collective, captured=op.capture_mode == "aclgraph_full",
            charge_startup=charge_startup, charge_memory_copy=False, active_aiv_units=len(aiv_owners),
        ),
    )
    merged, aicpu_stage = merge_wire_emission(stage_id, emission)
    if merged is None:
        return EMPTY_SLOT, aicpu_stage, 0.0
    placed = replace(merged, placement=aiv_triple_placement(aiv_owners) if aiv_owners else merged.placement)
    return Slot.of(placed), aicpu_stage, emission.link_floor_us


def _shared_expert_stages(spec: MoeDispatchKernelSpec, geo: _FusedExpertGeometry, aiv0_owners: tuple[int, ...]) -> tuple[LeafStageSpec, ...]:
    if geo.shared_rows <= 0:
        return ()
    disp_b = geo.shared_rows * row_bytes(geo.width, geo.shared_prec)
    inter_b = geo.shared_rows * row_bytes(geo.inter, spec.dispatch_dtype)
    ops = float(geo.shared_rows * geo.inter * (_SWIGLU_CORE_OPS_PER_ELEMENT + geo.clamp_extra))
    return (
        LeafStageSpec("shared_gmm1", ResourceWorkTerms(
            aic_flops=((geo.shared_prec, geo.shared_rows * _GATE_UP_FLOP_FACTOR * geo.width * geo.inter),),
            mte2_aic_bytes=geo.shared_gate_weights, mte1_bytes=geo.shared_gate_weights + disp_b,
            hbm_read_bytes=geo.shared_gate_weights, fixpipe_bytes=geo.shared_rows * geo.inter * 2 * _FIXPIPE_FP32_BYTES,
        ), caps=geo.read_caps if geo.shared_gate_weights else ()),
        LeafStageSpec("shared_act", ResourceWorkTerms(aiv_ops=ops, aiv_ops_by_dtype=(("fp32", ops),), mte3_bytes=inter_b),
                      placement=aiv_triple_placement(aiv0_owners)),
        LeafStageSpec("shared_gmm2", ResourceWorkTerms(
            aic_flops=((geo.shared_prec, geo.shared_rows * 2 * geo.width * geo.inter),),
            mte2_aic_bytes=geo.shared_down_weights, mte1_bytes=geo.shared_down_weights + inter_b,
            hbm_read_bytes=geo.shared_down_weights, fixpipe_bytes=geo.shared_rows * geo.width * _FIXPIPE_FP32_BYTES,
        ), caps=geo.read_caps if geo.shared_down_weights else ()),
    )


def build_megamoe_program(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float]:
    """Build chunked comm-compute overlapping MegaMoe DAG via ``build_pipelined_mc2_dag``."""
    abi = op.abi_binding
    geo = _validate_fused_expert_geometry(op, spec, hw)
    if not op.hccl_group.present or op.hccl_group.value.fabric_tier == "infer":
        raise ValueError("mc2_communication_requires_fabric_tier")
    route = resolve_fabric_route(hw, op.hccl_group.value, local_die=op.occurrence_key[2])
    mode = abi.comm_quant_mode.value if abi.comm_quant_mode.present else spec.comm_quant_mode
    disp_fmt = row_format(spec.dispatch_dtype)
    if mode == 0 and disp_fmt in {"mxfp4", "mxfp8"}:
        mode = COMM_QUANT_MODE_MX
    elif mode == 0 and disp_fmt == "int8" and row_format(spec.dtype) in FLOAT_ROWS:
        mode = COMM_QUANT_MODE_INT8
    disp_wire, _ = wire_row_geometry(spec, hw, mode, combine=False, framed=True)
    disp_out, disp_in, disp_traffic = resolve_peer_flows(op, spec, disp_wire, combine=False, gather=False)
    comb_out, comb_in, _ = resolve_peer_flows(op, spec, row_bytes(spec.hidden_size, spec.combine_dtype), combine=True, gather=False)

    wave_count, ring_depth, gmm2_lag = _megamoe_wave_schedule(spec, hw, geo)
    n_aiv = route.total_aiv_units
    aiv0 = tuple(range(0, n_aiv, 2)) if hw.soc_arch == "A5" and n_aiv >= 2 else ()
    aiv1 = tuple(range(1, n_aiv, 2)) if hw.soc_arch == "A5" and n_aiv >= 2 else ()
    wave_rows = tuple(_partition_value(geo.rows, wave_count, w) for w in range(wave_count))
    waves: list[Mc2WaveSpec] = []
    aicpu_gates: list[tuple[LeafStageSpec, str]] = []
    link_floor_us = 0.0
    disp_row_b, inter_row_b = row_bytes(geo.width, spec.dispatch_dtype), row_bytes(geo.inter, spec.dispatch_dtype)
    any_dispatch = disp_traffic.directional_bytes > 0.0
    for w in range(wave_count):
        w_rows = wave_rows[w]
        w_g1_wt = _partition_value(geo.routed_gate_weights, wave_count, w)
        w_g2_wt = _partition_value(geo.routed_down_weights, wave_count, w)
        d_slot, d_aicpu, d_us = _wave_wire_stage(
            op, hw, spec, f"dispatch_{w}", _split_flows_by_weight(disp_out, wave_rows, w),
            _split_flows_by_weight(disp_in, wave_rows, w), combine=False, charge_startup=(w == 0), aiv_owners=aiv1,
        )
        if w == 0 and d_aicpu is not None and d_slot.present:
            aicpu_gates.append((replace(d_aicpu, stage_id="dispatch_aicpu_launch"), d_slot.value.stage_id))
        c_slot, c_aicpu, c_us = _wave_wire_stage(
            op, hw, spec, f"combine_{w}", _split_flows_by_weight(comb_out, wave_rows, w),
            _split_flows_by_weight(comb_in, wave_rows, w), combine=True, charge_startup=(w == 0 and not any_dispatch), aiv_owners=aiv1,
        )
        if w == 0 and not aicpu_gates and c_aicpu is not None and c_slot.present:
            aicpu_gates.append((replace(c_aicpu, stage_id="combine_aicpu_launch"), c_slot.value.stage_id))
        link_floor_us += d_us + c_us
        w_swiglu = float(w_rows * geo.inter * (_SWIGLU_CORE_OPS_PER_ELEMENT + geo.clamp_extra))
        gmm1_w = LeafStageSpec(f"gmm1_{w}", ResourceWorkTerms(
            aic_flops=((geo.routed_prec, w_rows * _GATE_UP_FLOP_FACTOR * geo.width * geo.inter),) if w_rows else (),
            mte2_aic_bytes=w_g1_wt, mte1_bytes=w_g1_wt + w_rows * disp_row_b, hbm_read_bytes=w_g1_wt,
            fixpipe_bytes=w_rows * geo.inter * 2 * _FIXPIPE_FP32_BYTES,
        ), caps=geo.read_caps if w_g1_wt else (), keep_empty=True)
        act_w = LeafStageSpec(f"act_{w}", ResourceWorkTerms(
            aiv_ops=w_swiglu, aiv_ops_by_dtype=(("fp32", w_swiglu),) if w_swiglu else (), mte3_bytes=w_rows * inter_row_b,
        ), placement=aiv_triple_placement(aiv0), keep_empty=True)
        gmm2_w = LeafStageSpec(f"gmm2_{w}", ResourceWorkTerms(
            aic_flops=((geo.routed_prec, w_rows * 2 * geo.width * geo.inter),) if w_rows else (),
            mte2_aic_bytes=w_g2_wt, mte1_bytes=w_g2_wt + w_rows * inter_row_b, hbm_read_bytes=w_g2_wt,
            fixpipe_bytes=w_rows * geo.width * _FIXPIPE_FP32_BYTES,
        ), caps=geo.read_caps if w_g2_wt else (), keep_empty=True)
        waves.append(Mc2WaveSpec(w, d_slot, (gmm1_w, act_w, gmm2_w), c_slot))

    ingress = ports_bytes(op.input_ports[:1], op.inputs[:1]) if (op.input_ports[:1] or op.inputs[:1]) else ceil(spec.tokens * row_bytes(spec.hidden_size, spec.dtype))
    egress = ports_bytes(op.output_ports, op.outputs) if (op.output_ports or op.outputs) else ceil(spec.tokens * row_bytes(spec.hidden_size, spec.combine_dtype))
    materialized = bool(op.input_ports and op.input_ports[0].quant_already_materialized)
    if materialized:
        quantize = 0.0
    elif mode == COMM_QUANT_MODE_INT8:
        quantize = float(spec.tokens * (INT8_QUANT_OPS * spec.hidden_size - 1))
    elif mode == COMM_QUANT_MODE_MX:
        quantize = float(COMM_QUANT_OPS_PER_ELEMENT * spec.tokens * spec.hidden_size)
    else:
        quantize = 0.0
    reduction = float(spec.hidden_size * spec.tokens * (2 * spec.routing.value.top_k - 1))
    sector = hw.microarch.value.l2_sector_bytes if hw.microarch.present else 1
    prologue = (LeafStageSpec(
        "issue_done",
        ResourceWorkTerms(hbm_read_bytes=ingress, mte2_aiv_bytes=ingress, aiv_ops=quantize, aiv_ops_by_dtype=(("fp32", quantize),) if quantize else ()),
        hbm_accesses=port_accesses(op, op.input_ports[:1], ingress, sector, "read"),
    ),)
    epilogue = (LeafStageSpec(
        "drain_done",
        ResourceWorkTerms(aiv_ops=reduction, aiv_ops_by_dtype=(("fp32", reduction),) if reduction else (), hbm_write_bytes=egress, mte3_bytes=egress),
        hbm_accesses=port_accesses(op, op.output_ports, egress, sector, "write"),
    ),)
    config = Mc2PipelineConfig(
        pattern="megamoe_wave", ring_depth=ring_depth, gmm2_lag=gmm2_lag,
        prologue_stages=prologue, epilogue_stages=epilogue, shared_expert_stages=_shared_expert_stages(spec, geo, aiv0),
    )
    dag = build_pipelined_mc2_dag(route, waves, config, link_floor_us=link_floor_us)
    if not aicpu_gates:
        return dag.stages, dag.sync_edges, dag.link_floor_us
    extra_stages = tuple(st for st, _ in aicpu_gates)
    extra_edges = tuple(SyncEdge(st.stage_id, target_id, "control") for st, target_id in aicpu_gates)
    return (*extra_stages, *dag.stages), (*extra_edges, *dag.sync_edges), dag.link_floor_us


def build_dispatch_ffn_bf16_program(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float]:
    """Build pipelined A3 BF16 DispatchFFNCombine DAG via ``build_pipelined_mc2_dag``."""
    abi = op.abi_binding
    group = op.hccl_group.value if op.hccl_group.present else None
    routing = spec.routing.value if spec.routing.present else None
    if (
        hw.soc_arch != "A3" or group is None or group.transport != "HCCS" or routing is None
        or spec.stage != "fused_dispatch_ffn_combine" or spec.intermediate_size <= 0
        or spec.hidden_size <= 0 or spec.has_lora or spec.has_shared_expert_overlap
        or abi.fused_mc2_mode not in {0, 1} or spec.fused_mc2_mode not in {0, 1}
        or abi.comm_quant_mode.value_or(0) or spec.comm_quant_mode
        or "hierarchy" in {abi.mc2_comm_alg, spec.mc2_comm_alg}
        or any(row_format(dtype) != "bf16" for dtype in (spec.dtype, spec.dispatch_dtype, spec.combine_dtype))
    ):
        raise ValueError("mc2_dispatch_ffn_bf16_ineligible_abi")
    route = resolve_fabric_route(hw, group, local_die=op.occurrence_key[2])
    width, inter = spec.hidden_size, spec.intermediate_size
    row = row_bytes(width, "bf16")
    disp_out, disp_in, _ = resolve_peer_flows(op, spec, row, combine=False, gather=False)
    comb_out, comb_in, _ = resolve_peer_flows(op, spec, row, combine=True, gather=False)
    local = group.ranks.index(op.occurrence_key[2])
    route_count = (
        sum(r.source_rank == local for r in routing.ordered_routes) if routing.ordered_routes
        else routing.uniform_source_assignments[local] if routing.uniform_source_assignments
        else routing.local_input_tokens * routing.top_k
    )
    score_b, sync_ms = int(dtype_bytes("fp32")), route.aiv_barrier_us / 1_000.0
    counts = routing.per_expert_token_counts
    banks = tuple(b for b in (counts[:-_BF16_TAIL_BANK_EXPERTS], counts[-_BF16_TAIL_BANK_EXPERTS:]) if any(b)) or ((routing.local_received_tokens,),)
    bank_rows = tuple(sum(b) for b in banks)
    waves: list[Mc2WaveSpec] = []
    bf16_aicpu: list[tuple[LeafStageSpec, str]] = []
    link_floor_us = 0.0
    for idx, bank in enumerate(banks):
        local_rows, active_exp = bank_rows[idx], sum(c > 0 for c in bank)
        g1_wt, g2_wt = active_exp * 2 * inter * row, active_exp * inter * row
        activated = local_rows * row_bytes(inter, "bf16")
        g1_res = 2 * activated
        swiglu = float(local_rows * inter * _BF16_SWIGLU_OPS_PER_ELEMENT)
        d_slot, d_aicpu, d_us = _wave_wire_stage(
            op, hw, spec, f"dispatch_hccs_{idx}", _split_flows_by_weight(disp_out, bank_rows, idx),
            _split_flows_by_weight(disp_in, bank_rows, idx), combine=False, charge_startup=False, aiv_owners=(),
        )
        if idx == 0 and d_aicpu is not None and d_slot.present:
            bf16_aicpu.append((replace(d_aicpu, stage_id="dispatch_aicpu_launch"), d_slot.value.stage_id))
        c_slot, c_aicpu, c_us = _wave_wire_stage(
            op, hw, spec, f"combine_hccs_{idx}", _split_flows_by_weight(comb_out, bank_rows, idx),
            _split_flows_by_weight(comb_in, bank_rows, idx), combine=True, charge_startup=False, aiv_owners=(),
        )
        if idx == 0 and not bf16_aicpu and c_aicpu is not None and c_slot.present:
            bf16_aicpu.append((replace(c_aicpu, stage_id="combine_aicpu_launch"), c_slot.value.stage_id))
        link_floor_us += d_us + c_us
        waves.append(Mc2WaveSpec(idx, d_slot, (
            LeafStageSpec(f"gate_up_{idx}", ResourceWorkTerms(
                aic_flops=(("bf16", 2 * local_rows * width * (2 * inter)),),
                hbm_read_bytes=g1_wt, mte2_aic_bytes=g1_wt + local_rows * row, mte1_bytes=g1_wt + local_rows * row, fixpipe_bytes=g1_res,
            )),
            LeafStageSpec(f"swiglu_{idx}", ResourceWorkTerms(
                aiv_ops=swiglu, aiv_ops_by_dtype=(("fp32", swiglu),), mte2_aiv_bytes=g1_res, mte3_bytes=activated,
            ), latency_ms=sync_ms),
            LeafStageSpec(f"down_{idx}", ResourceWorkTerms(
                aic_flops=(("bf16", 2 * local_rows * inter * width),),
                hbm_read_bytes=g2_wt, mte2_aic_bytes=g2_wt + activated, mte1_bytes=g2_wt + activated, fixpipe_bytes=local_rows * row,
            )),
        ), c_slot))
    returned = routing.local_received_tokens * row
    scatter_read, expert_count = spec.tokens * row + route_count * INT32_BYTES, len(routing.per_expert_token_counts)
    reduction = float((route_count + max(0, route_count - routing.local_input_tokens)) * width)
    unpermute_read, output_write = route_count * (INT32_BYTES + score_b), spec.tokens * row
    prologue = (
        LeafStageSpec("route_pack", ResourceWorkTerms(hbm_read_bytes=scatter_read, mte2_aiv_bytes=scatter_read, mte3_bytes=route_count * row), latency_ms=sync_ms),
        LeafStageSpec("dispatch_local_gm", ResourceWorkTerms(mte2_aiv_bytes=returned, mte3_bytes=returned + expert_count * INT32_BYTES, hbm_write_bytes=expert_count * INT32_BYTES), latency_ms=sync_ms),
    )
    epilogue = (
        LeafStageSpec("combine_peer_window", ResourceWorkTerms(mte2_aiv_bytes=returned, mte3_bytes=returned)),
        LeafStageSpec("unpermute", ResourceWorkTerms(
            aiv_ops=reduction, aiv_ops_by_dtype=(("fp32", reduction),) if reduction else (),
            hbm_read_bytes=unpermute_read, hbm_write_bytes=output_write, mte2_aiv_bytes=unpermute_read + route_count * row, mte3_bytes=output_write,
        ), latency_ms=sync_ms),
    )
    dag = build_pipelined_mc2_dag(
        route, waves, Mc2PipelineConfig("megamoe_wave", ring_depth=1, gmm2_lag=0, prologue_stages=prologue, epilogue_stages=epilogue),
        link_floor_us=link_floor_us,
    )
    if not bf16_aicpu:
        return dag.stages, dag.sync_edges, dag.link_floor_us
    return (
        *(st for st, _ in bf16_aicpu), *dag.stages,
    ), (
        *(SyncEdge(st.stage_id, tid, "control") for st, tid in bf16_aicpu), *dag.sync_edges,
    ), dag.link_floor_us


def canonical_megamoe_activation(activation: str) -> str | None:
    """Normalize an activation spelling to its canonical mathematical family."""
    return _MATHEMATICAL_ACTIVATION_FAMILIES.get(str(activation or "").strip().lower())


def _validate_nonneg_sram_int(value: int, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"{code}:{value!r}")
    return value


def check_megamoe_physical_feasibility(
    *, arch_family: str, datapath: DatapathCapabilitySpec, num_experts: int,
    ep_world_size: int, hidden_dim: int, activation: str,
    required_sram_bytes: int, available_sram_bytes: int,
) -> PhysicalFeasibilityVerdict:
    """Check pure hardware-physics feasibility for MegaMoE."""
    raw_req = _validate_nonneg_sram_int(required_sram_bytes, "megamoe_required_sram_invalid")
    avail_sram = _validate_nonneg_sram_int(available_sram_bytes, "megamoe_available_sram_invalid")
    req_sram = raw_req if raw_req > 0 else int(MEGAMOE_BUFFERS["ub"])

    def _reject(reason: str, detail: str, *, req: int = req_sram, avail: int = avail_sram) -> PhysicalFeasibilityVerdict:
        return PhysicalFeasibilityVerdict(feasible=False, reason_code=reason, detail=detail, required_sram_bytes=req, available_sram_bytes=avail)

    arch_norm = str(arch_family or "").strip().upper()
    if arch_norm == "A2":
        return _reject("megamoe_unsupported_on_a2", "arch_family=A2")
    if not arch_norm:
        arch_norm = "A5" if datapath.arch_id == _MEGAMOE_ARCH35_ID else ("A3" if datapath.arch_id == _MEGAMOE_ARCH22_ID else "")
    if arch_norm not in _MEGAMOE_SUPPORTED_ARCH_FAMILIES:
        return _reject("megamoe_unsupported_arch", f"arch={arch_norm or datapath.arch_id}")
    if datapath.aic_count < 1:
        return _reject("megamoe_requires_aic_owners", f"aic_count={datapath.aic_count}")
    if datapath.aiv_count < 1:
        return _reject("megamoe_requires_aiv_owners", f"aiv_count={datapath.aiv_count}")
    if not datapath.has_path("l0c", "gm"):
        return _reject("megamoe_requires_l0c_to_gm", f"arch={arch_norm}")
    if (arch_norm == "A5" or datapath.arch_id == _MEGAMOE_ARCH35_ID) and not datapath.has_l0c_to_ub:
        return _reject("megamoe_arch35_requires_l0c_to_ub", f"arch={arch_norm}")
    declared_pools = dict(datapath.buffers)
    for pool_name, pool_required in MEGAMOE_BUFFERS.items():
        if pool_name in declared_pools and pool_required > (pool_avail := int(datapath.usable_bytes(pool_name))):
            return _reject("ub_capacity_overflow" if pool_name == "ub" else "sram_capacity_overflow", f"pool={pool_name}:required={pool_required}>available={pool_avail}", req=pool_required, avail=pool_avail)
    if req_sram > avail_sram:
        return _reject("sram_capacity_overflow", f"required_sram_bytes={req_sram}>available_sram_bytes={avail_sram}")
    if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0:
        return _reject("megamoe_hidden_dim_invalid", f"hidden_dim={hidden_dim}")
    if isinstance(ep_world_size, bool) or not isinstance(ep_world_size, int) or ep_world_size < _MEGAMOE_MIN_EP_WORLD_SIZE:
        return _reject("megamoe_ep_world_size_too_small", f"ep_world_size={ep_world_size}")
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts <= 0:
        return _reject("megamoe_num_experts_invalid", f"num_experts={num_experts}")
    if num_experts < ep_world_size:
        return _reject("megamoe_num_experts_lt_ep", f"num_experts={num_experts}<ep={ep_world_size}")
    if num_experts % ep_world_size != 0:
        return _reject("megamoe_num_experts_not_divisible_by_ep", f"num_experts={num_experts}:ep={ep_world_size}")
    canonical_act = canonical_megamoe_activation(activation)
    if canonical_act is None:
        return _reject("megamoe_activation_unknown", f"activation={str(activation or '').strip().lower()}")
    return PhysicalFeasibilityVerdict(
        feasible=True, reason_code=f"megamoe_{arch_norm.lower()}_physically_feasible",
        detail=f"arch={arch_norm}:E={num_experts}:ep={ep_world_size}:H={hidden_dim}:act={canonical_act}:sram={req_sram}/{avail_sram}",
        required_sram_bytes=req_sram, available_sram_bytes=avail_sram,
    )


def prove_megamoe_kernel(
    datapath: DatapathCapabilitySpec, *, ep: int, tp: int, sp: bool,
    expert_rows: tuple[int, ...], routed_assignments: int,
    peer_progress_verified: bool = False, whole_region_verified: bool = False,
) -> MegaKernelFeasibilityProof:
    """Check inner pool limits and the whole-region routing obligations."""
    pools = tuple((pool, peak, next((sz for k, sz in reversed(datapath.buffers) if k == pool), 0)) for pool, peak in MEGAMOE_BUFFERS.items())
    budgets = {pool: (peak, budget) for pool, peak, budget in pools}
    fits = all(0 < req <= avail for _, req, avail in pools)
    varlen = bool(expert_rows) and all(type(r) is int and r >= 0 for r in expert_rows) and sum(expert_rows) == routed_assignments
    partitioned = ep > 0 and tp > 0 and len(expert_rows) % ep == 0
    direct = datapath.has_path("l0c", "ub") and datapath.has_path("ub", "l1")
    boundaries = tuple(b for needed, b in ((ep > 1, "ep_dispatch"), (ep > 1, "ep_combine"), (tp > 1, "tp_reduce"), (sp, "sp_reshard")) if needed)
    parallel_safe = partitioned and (not boundaries or (direct and peer_progress_verified))
    reasons = tuple(r for failed, r in (
        (not fits, "megamoe_sram_budget"), (not varlen, "megamoe_expert_row_ledger_missing_or_invalid"),
        (not partitioned, "megamoe_invalid_expert_placement"), (bool(boundaries) and not direct, "megamoe_direct_cv_route_missing"),
        (bool(boundaries) and not peer_progress_verified, "megamoe_peer_progress_unverified"),
        (not whole_region_verified, "megamoe_whole_region_schedule_unverified"),
    ) if failed)
    return MegaKernelFeasibilityProof(
        fits, *budgets["l1"], *budgets["ub"], False, parallel_safe, f"EP{ep}/TP{tp}/SP{int(sp)}",
        boundaries if parallel_safe else (), varlen, ("ragged_expert_rows",) if varlen else (), 0, reasons, pools,
    )


def prove_local_megamoe_schedule(
    datapath: DatapathCapabilitySpec, specs: Sequence[LeafKernelSpec], *, ep: int, tp: int, boundaries: tuple[str, ...],
) -> MegaKernelFeasibilityProof:
    """Check route/compute/combine coverage and bound every local ragged expert length."""
    experts = tuple((s, s.grouped.value) for s in specs if isinstance(s, MatrixKernelSpec) and s.grouped.present)
    routing = tuple(s for s in specs if isinstance(s, MoeRoutingKernelSpec))
    selection = next((i for i in routing if i.variant in {"moe_gating_topk", SpecializedVectorAbi.ROUTER_SOFTMAX.value}), None)
    selected = selection.tokens * selection.top_k if selection is not None else 0
    route = next((g.routing.value for _, g in experts if g.routing.present), None)
    rows = route.per_expert_token_counts if route is not None else ()
    ragged = selected > 0 and all(
        e.m == selected and g.allocated_rows >= selected and (route is None or g.routing.present and g.routing.value == route and g.group_rows == rows)
        for e, g in experts
    )
    local = ep == 1 and not boundaries and ragged and len(experts) >= _EXPERT_PROJECTION_COUNT and any(i.variant == "moe_unpermute_finalize" for i in routing)
    proof = prove_megamoe_kernel(
        datapath, ep=ep, tp=1 if local else tp, sp=False, expert_rows=rows,
        routed_assignments=route.local_received_tokens if route is not None else 0, whole_region_verified=local,
    )
    if local and route is None:
        return replace(proof, varlen_seqlen_safe=True, supported_layouts=("ragged_expert_rows",),
                       blocking_reasons=tuple(r for r in proof.blocking_reasons if r != "megamoe_expert_row_ledger_missing_or_invalid"))
    if boundaries:
        return replace(proof, blocking_reasons=(*proof.blocking_reasons, "megamoe_collective_progress_unverified"), respected_collective_boundaries=boundaries)
    return proof
