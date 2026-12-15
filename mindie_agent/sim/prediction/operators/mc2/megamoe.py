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

from mindie_agent.sim.ir import PortName, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DeliveryTerm,
    DirectionalHbmAccess,
    LeafStageSpec,
    PipeCapTerm,
    PipePlacement,
    PipeWorkTerm,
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
from mindie_agent.sim.ir.modeling_contracts import MegaKernelFeasibilityProof
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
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
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import (
    matrix_aic_pipe_cap,
    matrix_handoff_ms,
    matrix_load_cap,
)
from mindie_agent.sim.prediction.operators.vector.leaf import (
    CLAMPED_SWIGLU_KIND,
    STEP5_SWIGLU_KIND,
)
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.datapath import ArchId, DatapathCapabilitySpec, SourceRef
from mindie_agent.sim.schema.scenario_contracts import PhysicalFeasibilityVerdict
from mindie_agent.sim.schema.step import MS_PER_SECOND, NS_PER_MS

from .ep_dispatch_combine import (
    COMM_QUANT_MODE_INT8,
    COMM_QUANT_MODE_MX,
    FLOAT_ROWS,
    INT8_QUANT_OPS,
    INT32_BYTES,
    MX32_TILE_ELEMS,
    MX_GROUP_SIZE,
    aiv_triple_placement,
    mx32_work,
    port_accesses,
    ports_bytes,
    precision,
    resolve_peer_flows,
    row_bytes,
    row_format,
    split_wire_emission,
)
from .megamoe_waves import (
    MEGAMOE_L1_TILE_M,
    MEGAMOE_L1_TILE_N,
    PACKED_FP4,
    ExpertWave,
    split_counts,
    split_peer_flows,
    wave_groups,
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
MEGAMOE_WAVE_A4W4_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/mega_moe/op_kernel/arch35/mega_moe_wave_a4w4.h",
    "2432a0256f6bbe005d0ef7e910b379e49c53dc9fab34104eb5aabf5e9d179e9c",
)
MEGAMOE_GMM_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/mega_moe/op_kernel/arch35_92/common/mega_moe_gmm_common.h",
    "da90dabcad986d77d7cd4ab64f8ac586c7d610959825f38865b2e845ea460c31",
)
MEGAMOE_WAVE_PLAN_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/mega_moe/op_kernel/arch35_92/common/mega_moe_utils.h",
    "eceebf5b1c7cb1d9618ac5501de679532e851f9c3774e5fd640c1e6abb9ada0e",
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
    MEGAMOE_WAVE_A8W8_SOURCE, MEGAMOE_WAVE_A8W4_SOURCE, MEGAMOE_WAVE_A4W4_SOURCE,
    MEGAMOE_GMM_SOURCE, MEGAMOE_WAVE_PLAN_SOURCE,
    MEGAMOE_GM_LAYOUT_SOURCE, MEGAMOE_TILING_CALC_SOURCE, MEGAMOE_KERNEL_A3_SOURCE,
)

MEGAMOE_L0_TILE_K: Final[int] = 128
# SetWaveWeightL2CacheHint tests the K stride and the paired E8M0 row separately.
_WAVE_B_K_ALIGNMENT: Final[int] = 256
_WAVE_SCALE_ROW_ALIGNMENT: Final[int] = 128
_A3_SINGLE_M_STRIPE: Final[int] = 128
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
_OAI_SWIGLU_ALPHA_BETA_EXTRA_OPS: Final[int] = 2
_BF16_SWIGLU_OPS_PER_ELEMENT: Final[int] = 8
_BF16_TAIL_BANK_EXPERTS: Final[int] = 2
_FIXPIPE_FP32_BYTES: Final[int] = 4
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
    clamp_extra: int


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
    act_kind = op.logical_attrs.activation_kind.text_or("")
    if op.semantics.present and isinstance(op.semantics.value, NormPointwiseSemantics):
        act = op.semantics.value.activation
        clamp = (
            (_CLAMPED_SWIGLU_EXTRA_OPS_PER_ELEMENT if act.clamp_limit.value_or(0.0) > 0.0 else 0)
            + int(act.alpha != 1.0)
            + int(act.beta != 0.0)
        )
    elif act_kind == "swigluoai":
        clamp = _CLAMPED_SWIGLU_EXTRA_OPS_PER_ELEMENT + _OAI_SWIGLU_ALPHA_BETA_EXTRA_OPS
    elif act_kind == "swiglu_clamped":
        clamp = _CLAMPED_SWIGLU_EXTRA_OPS_PER_ELEMENT
    else:
        clamp = 0
    return _FusedExpertGeometry(rows, width, inter, routed_prec, shared_rows, shared_prec, clamp)


_CUBE_M = 16
_MOE_ROW_METADATA = 8 * INT32_BYTES


def _projection_precision(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, geo: _FusedExpertGeometry, *, gate: bool, shared: bool,
) -> tuple[ComputePrecision, bool]:
    stored = geo.shared_prec if shared else geo.routed_prec
    if stored in PACKED_FP4:
        # A4W4 stores its activation as A8 after SwiGLU. A8W4 converts
        # packed B on the paired AIV before the FP8 MMAD.
        return ("mxfp4" if gate and row_format(spec.dispatch_dtype) in PACKED_FP4 else "mxfp8"), False
    if not shared and op.fused_expert_geometry.present:
        desc = op.fused_expert_geometry.value
        if (desc.gmm1_msd_w4a8 if gate else desc.gmm2_msd_w4a8):
            return "int4", True
    return stored, False


def _projection_stage(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, hw: ResolvedHardwareEnv, geo: _FusedExpertGeometry,
    wave: ExpertWave, name: str, *, gate: bool, shared: bool, activation_row: int, output_row: int,
    materialize_output: bool, cast_owners: tuple[int, ...],
) -> LeafStageSpec:
    """Issue per-expert Cube tiles while preserving exact GM result shapes."""
    if not wave.count:
        return LeafStageSpec(name, keep_empty=True)
    arch = hw.microarch.value
    dtype, msd = _projection_precision(op, spec, geo, gate=gate, shared=shared)
    n, k = (2 * geo.inter, geo.width) if gate else (geo.width, geo.inter)
    n_tiles = ceil(n / MEGAMOE_L1_TILE_N)
    owners = tuple(range(min(arch.aic_count, len(wave.rows) * n_tiles)))
    # MMAD has a 16-row physical minimum on each expert, not on the
    # concatenated batch. The two MSD limbs share each packed INT4 B.
    padded = tuple(align_up(m * (1 + msd), _CUBE_M) for m in wave.rows)
    issued = 2 * sum(padded) * n * k
    per_core = [0] * len(owners)
    for i, m in enumerate(padded):
        for tile in range(n_tiles):
            per_core[(i * n_tiles + tile) % len(owners)] += m * min(MEGAMOE_L1_TILE_N, n - tile * MEGAMOE_L1_TILE_N)
    occupancy = sum(per_core) / (arch.aic_count * max(per_core))
    caps = [PipeCapTerm("aic", occupancy)]
    cold = hw.cold_aic_hbm_bw(len(owners))
    if cold.found:
        caps.append(PipeCapTerm("hbm_r", cold.value / MS_PER_SECOND))
    weight_name = ("shared_" if shared else "") + ("weight1" if gate else "weight2")
    port = next(p for p in op.input_ports if p.port_name == weight_name)
    count = 1 if shared else spec.routing.value.active_experts_per_rank
    if count <= 0:
        raise ModelingError("mc2_active_expert_weight_count_required")
    bank, rem = divmod(port.physical_bytes, count)
    scale, scale_rem = divmod(port.scale_bytes, count)
    if rem or scale_rem:
        raise ModelingError("mc2_nonuniform_weight_banks")
    sector, die = arch.l2_sector_bytes, op.occurrence_key[2]
    tile_rows = max(wave.rows)
    capacity = arch.l2_bytes * arch.l2_effective_fraction
    warm = wave.cold_banks * (bank + scale) + tile_rows * activation_row <= capacity
    repeated = len(wave.rows) - wave.cold_banks if warm else 0
    # SetWaveWeightL2CacheHint sets independent bypass bits on B and
    # scaleB. A multi-M or split expert must retain its normal cache hint.
    if hw.soc_arch == "A5":
        aligned = port.storage_format in {"NZ", "FRACTAL_NZ", "FRACTAL_NZ_C0_32"} or k % _WAVE_B_K_ALIGNMENT == 0
        bypass = wave.whole_banks if aligned else 0
        scale_bypass = wave.whole_banks if n * 2 % _WAVE_SCALE_ROW_ALIGNMENT == 0 else 0
    else:
        bypass = wave.whole_banks if tile_rows <= _A3_SINGLE_M_STRIPE else 0
        scale_bypass = 0
    cast = (geo.shared_prec if shared else geo.routed_prec) in PACKED_FP4 and dtype == "mxfp8"
    weight_total, scale_total = bank * len(wave.rows), scale * len(wave.rows)
    activation = wave.count * activation_row
    a_read = activation * n_tiles
    a_hits = a_read - activation if tile_rows * activation_row <= capacity else 0
    accesses: list[DirectionalHbmAccess] = []

    def read(tag: str, amount: int, hit: int, bypass_l2: bool, *, vector: bool = False) -> None:
        if amount:
            accesses.append(DirectionalHbmAccess(
                die, "read", amount, amount, hit, amount - hit, sector, amount - hit,
                "mte2_aiv" if vector else "mte2_aic", l2_bypass=bypass_l2, operand_port=Slot.of(PortName(tag)),
            ))

    read(weight_name, bank * bypass, 0, True, vector=cast)
    read(weight_name, weight_total - bank * bypass, bank * repeated, False, vector=cast)
    read(weight_name, scale * scale_bypass, 0, True)
    read(weight_name, scale_total - scale * scale_bypass, scale * repeated, False)
    operand = ("shared_activation" if shared else "dispatch_received") if gate else (
        "shared_down_activation" if shared else "down_activation")
    read(operand, a_read, a_hits, False)
    fix = wave.count * output_row
    output = fix if materialize_output else 0
    if output:
        accesses.append(DirectionalHbmAccess(die, "write", output, output, 0, output, sector, output, "fixpipe"))
    cast_ops = 2 * weight_total if cast else 0
    # MMAD sees the full M16 fractal. MX uses a separate L1 scale bank,
    # and an A8W4 projection consumes unpacked FP8 in its L0B tiles.
    packed = dtype in PACKED_FP4 or dtype == "int4"
    l0a_elems = sum(padded) * k * n_tiles
    l0b_elems = len(wave.rows) * n * k
    l0a = (l0a_elems // 2 if packed else l0a_elems * (2 if dtype in FLOAT_ROWS else 1))
    l0b = (l0b_elems // 2 if packed else l0b_elems * (2 if dtype in FLOAT_ROWS else 1))
    mx = dtype in PACKED_FP4 or dtype in {"fp8_e4m3", "mxfp8"}
    scale_l0 = (l0a_elems + l0b_elems) // MX_GROUP_SIZE if mx else 0
    caps.extend((
        matrix_load_cap(hw, arch, len(owners), a_bytes=l0a, b_bytes=l0b, scale_bytes=scale_l0,
                        transpose_b=port.storage_format not in {"NZ", "FRACTAL_NZ", "FRACTAL_NZ_C0_32"}),
        matrix_aic_pipe_cap(hw, arch, "fixpipe", len(owners)),
    ))
    tile_count = ceil(len(wave.rows) * n_tiles / len(owners))
    setup_ms = 0.0
    if hw.soc_arch == "A5":
        setup = hw.primitive_band("P02_load_data", "setup_ns").value_or(0.0)
        # Arch35 issues one LoadData for each operand per L0 K step.
        setup_ms = 2 * tile_count * ceil(k / MEGAMOE_L0_TILE_K) * setup / NS_PER_MS
    placement: tuple[PipePlacement, ...] = (PipePlacement("aic", owners), PipePlacement("mte1", owners),
                 PipePlacement("mte2_aic", owners), PipePlacement("fixpipe", owners))
    if cast:
        cast_owners = cast_owners[:len(owners)]
        placement += (PipePlacement("aiv", cast_owners), PipePlacement("mte2_aiv", cast_owners),
                      PipePlacement("mte3_ub_l1", cast_owners))
    read_b = a_read - a_hits + (bank + scale) * (len(wave.rows) - repeated)
    work = ResourceWorkTerms(
        aic_flops=((dtype, issued),), hbm_read_bytes=read_b, hbm_write_bytes=output,
        mte2_aic_bytes=a_read + scale_total + (0 if cast else weight_total),
        mte2_aiv_bytes=weight_total if cast else 0,
        mte1_bytes=l0a + l0b,
        extended=(PipeWorkTerm("mte3_ub_l1", cast_ops, "bytes"),) if cast_ops else (),
        aiv_ops_by_dtype=(("fp32", cast_ops),) if cast_ops else (),
        fixpipe_bytes=fix,
    )
    return LeafStageSpec(name, work, coupled=True, caps=tuple(caps), placement=placement,
                         latency_ms=setup_ms, latency_from_first_service=bool(setup_ms),
                         hbm_accesses=tuple(accesses), deliveries=(
                             DeliveryTerm("mc2_useful_mac_flops", float(2 * wave.count * n * k)),))


def _wave_wire_stage(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec, stage_id: str,
    outgoing: tuple[DirectedPeerFlow, ...], incoming: tuple[DirectedPeerFlow, ...], *,
    combine: bool, charge_startup: bool, aiv_owners: tuple[int, ...],
) -> tuple[Slot[LeafStageSpec], LeafStageSpec | None, LeafStageSpec | None, float]:
    if not outgoing and not incoming:
        return EMPTY_SLOT, None, None, 0.0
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
    sync_stage, merged, aicpu_stage = split_wire_emission(stage_id, emission)
    if merged is None:
        return EMPTY_SLOT, sync_stage, aicpu_stage, 0.0
    placed = replace(merged, placement=aiv_triple_placement(aiv_owners) if aiv_owners else merged.placement)
    return Slot.of(placed), sync_stage, aicpu_stage, emission.link_floor_us


def _splice_sync_gates(
    stages: tuple[LeafStageSpec, ...],
    edges: tuple[SyncEdge, ...],
    gates: Sequence[tuple[LeafStageSpec, str]],
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...]]:
    """Insert serial rendezvous gates immediately before their target exchange stages."""
    if not gates:
        return stages, edges
    by_target = {target_id: gate for gate, target_id in gates}
    new_edges = [
        SyncEdge(edge.src_stage, by_target[edge.dst_stage].stage_id, edge.kind)
        if edge.dst_stage in by_target else edge
        for edge in edges
    ]
    new_edges.extend(SyncEdge(gate.stage_id, target_id, "control") for gate, target_id in gates)
    new_stages: list[LeafStageSpec] = []
    for stage in stages:
        if stage.stage_id in by_target:
            new_stages.append(by_target[stage.stage_id])
        new_stages.append(stage)
    return tuple(new_stages), tuple(new_edges)



def _row_buffer_stage(
    stage: Slot[LeafStageSpec], name: str, *, read: int, write: int, units: tuple[int, ...],
) -> Slot[LeafStageSpec]:
    """The same AIV issues peer window copies and fills the local GM ring."""
    if not stage.present and not (read or write):
        return EMPTY_SLOT
    base = stage.value if stage.present else LeafStageSpec(name, coupled=True, placement=aiv_triple_placement(units))
    work = replace(base.work, hbm_read_bytes=read, hbm_write_bytes=write,
                   mte2_aiv_bytes=read, mte3_bytes=write)
    return Slot.of(replace(base, work=work))


def _expert_stages_for_wave(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, hw: ResolvedHardwareEnv, geo: _FusedExpertGeometry,
    wave: ExpertWave, *, suffix: str, shared: bool, aiv0: tuple[int, ...], aiv1: tuple[int, ...],
) -> tuple[LeafStageSpec, ...]:
    prefix = "shared_" if shared else ""
    stored = geo.shared_prec if shared else geo.routed_prec
    a5 = hw.soc_arch == "A5"
    mx = a5 and row_format(spec.dispatch_dtype) in {"mxfp8", "mxfp4", "fp8_e4m3", "fp4_e2m1"}
    a8w4 = mx and stored in PACKED_FP4 and row_format(spec.dispatch_dtype) not in PACKED_FP4
    # MegaMoeTiling marks reserveGmm1Output for A8W4-NZ or topk
    # prefetch. The pinned wrapper uses topk_weights_type=0. Other
    # A5 paths pass the BF16 accumulator from FIXPIPE directly to UB.
    first_gm = not a5 or a8w4
    second_gm = shared or not a5
    inter_row = row_bytes(geo.inter, "mxfp8" if mx else spec.dispatch_dtype)
    input_row = row_bytes(geo.width, spec.dispatch_dtype)
    if not mx and row_format(spec.dispatch_dtype) == "int8":
        input_row += INT32_BYTES
        inter_row += INT32_BYTES
    result_bytes = 2 if a5 or stored in FLOAT_ROWS else _FIXPIPE_FP32_BYTES
    first_row, second_row = 2 * geo.inter * result_bytes, geo.width * result_bytes
    first = _projection_stage(
        op, spec, hw, geo, wave, f"{prefix}gmm1{suffix}", gate=True, shared=shared,
        activation_row=input_row, output_row=first_row, materialize_output=first_gm, cast_owners=aiv0,
    )
    second = _projection_stage(
        op, spec, hw, geo, wave, f"{prefix}gmm2{suffix}", gate=False, shared=shared,
        activation_row=inter_row, output_row=second_row, materialize_output=second_gm, cast_owners=aiv0,
    )
    activation = wave.count * geo.inter * (_SWIGLU_CORE_OPS_PER_ELEMENT + geo.clamp_extra)
    if mx:
        activation += wave.count * sum(mx32_work(align_up(geo.inter, MX32_TILE_ELEMS)).values())
    elif row_format(spec.dispatch_dtype) == "int8":
        activation += wave.count * (INT8_QUANT_OPS * geo.inter - 1)
    read = wave.count * first_row if first_gm else 0
    write = wave.count * inter_row
    # Gmm1UbActivationSync/Gmm1ActivationSync publish a Mode 4 event
    # to the paired AIV after each owned output tile.
    activation_owners = aiv1 if a8w4 else aiv0
    handoff = 0.0
    if a5 and wave.rows:
        tiles = len(wave.rows) * ceil(2 * geo.inter / MEGAMOE_L1_TILE_N)
        slots = min(len(activation_owners), tiles)
        activation_owners = activation_owners[:slots]
        handoff = ceil(tiles / slots) * matrix_handoff_ms(hw, local=True)
    act = LeafStageSpec(f"{prefix}act{suffix}", ResourceWorkTerms(
        aiv_ops=float(activation), aiv_ops_by_dtype=(("fp32", float(activation)),) if activation else (),
        mte2_aiv_bytes=read, mte3_bytes=write, hbm_read_bytes=read, hbm_write_bytes=write,
    ), placement=aiv_triple_placement(activation_owners), latency_ms=handoff, keep_empty=True)
    return first, act, second


def _shared_expert_stages(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, hw: ResolvedHardwareEnv, geo: _FusedExpertGeometry,
    aiv0: tuple[int, ...], aiv1: tuple[int, ...],
) -> tuple[LeafStageSpec, ...]:
    if geo.shared_rows <= 0:
        return ()
    if op.fused_expert_geometry.present and op.fused_expert_geometry.value.shared_intermediate:
        geo = replace(geo, inter=op.fused_expert_geometry.value.shared_intermediate)
    rows = tuple(min(MEGAMOE_L1_TILE_M, geo.shared_rows - i) for i in range(0, geo.shared_rows, MEGAMOE_L1_TILE_M))
    return _expert_stages_for_wave(
        op, spec, hw, geo, ExpertWave(rows, 1, int(len(rows) == 1)), suffix="", shared=True, aiv0=aiv0, aiv1=aiv1,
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
    # MegaMoe pulls source records directly from the peer memory window.
    # The standalone dispatch V3 flag framing is absent on this path.
    disp_row_b = row_bytes(geo.width, spec.dispatch_dtype) + (INT32_BYTES if disp_fmt == "int8" else 0)
    comb_row_b = row_bytes(geo.width, spec.combine_dtype)
    disp_out, disp_in, _ = resolve_peer_flows(op, spec, disp_row_b, combine=False, gather=False)
    comb_out, comb_in, _ = resolve_peer_flows(op, spec, comb_row_b, combine=True, gather=False)

    groups, ring_depth, gmm2_lag = wave_groups(spec, hw)
    a5 = hw.soc_arch == "A5"
    n_aiv = route.total_aiv_units
    aiv0 = tuple(range(0, n_aiv, 2)) if hw.soc_arch == "A5" and n_aiv >= 2 else ()
    aiv1 = tuple(range(1, n_aiv, 2)) if hw.soc_arch == "A5" and n_aiv >= 2 else ()
    wave_rows = tuple(wave.count for wave in groups)
    waves: list[Mc2WaveSpec] = []
    sync_gates: list[tuple[LeafStageSpec, str]] = []
    aicpu_gates: list[tuple[LeafStageSpec, str]] = []
    link_floor_us = 0.0
    assignments = round(spec.tokens * spec.routing.value.top_k)
    returns = split_counts(assignments, wave_rows)
    dispatch_tx = split_peer_flows(disp_out, wave_rows, disp_row_b)
    dispatch_rx = split_peer_flows(disp_in, wave_rows, disp_row_b)
    combine_tx = split_peer_flows(comb_out, wave_rows, comb_row_b)
    combine_rx = split_peer_flows(comb_in, wave_rows, comb_row_b)
    dispatch_issued = False
    combine_issued = False
    for w, wave in enumerate(groups):
        w_rows = wave_rows[w]
        d_slot, d_sync, d_aicpu, d_us = _wave_wire_stage(
            op, hw, spec, f"dispatch_{w}", dispatch_tx[w], dispatch_rx[w],
            combine=False, charge_startup=not dispatch_issued, aiv_owners=aiv1,
        )
        if d_sync is not None and d_slot.present:
            sync_gates.append((d_sync, d_slot.value.stage_id))
        if not aicpu_gates and d_aicpu is not None and d_slot.present:
            aicpu_gates.append((replace(d_aicpu, stage_id="dispatch_aicpu_launch"), d_sync.stage_id if d_sync is not None else d_slot.value.stage_id))
        dispatch_issued = dispatch_issued or d_slot.present
        c_slot, c_sync, c_aicpu, c_us = _wave_wire_stage(
            op, hw, spec, f"combine_{w}", combine_tx[w], combine_rx[w],
            combine=True, charge_startup=not combine_issued, aiv_owners=aiv1,
        )
        if c_sync is not None and c_slot.present:
            sync_gates.append((c_sync, c_slot.value.stage_id))
        if not aicpu_gates and c_aicpu is not None and c_slot.present:
            aicpu_gates.append((replace(c_aicpu, stage_id="combine_aicpu_launch"), c_sync.stage_id if c_sync is not None else c_slot.value.stage_id))
        combine_issued = combine_issued or c_slot.present
        link_floor_us += d_us + c_us
        # QuantizeLocalTokens writes one source record per input token.
        # DispatchTokenRange pulls a record per routed assignment, stores
        # separate data/scale planes and eight INT32 metadata words. The
        # following GMM reads that local GM ring, including local routes.
        metadata = w_rows * _MOE_ROW_METADATA if a5 else 0
        dispatch = w_rows * disp_row_b
        d_slot = _row_buffer_stage(
            d_slot, f"dispatch_{w}", read=dispatch, write=dispatch + metadata, units=aiv1,
        )
        # Unquantized A5 GMM2 sends its UB result directly to the target
        # rank's receive window. A3 first materializes an extra GM result.
        returned = returns[w] * comb_row_b
        result_bytes = 2 if geo.routed_prec in FLOAT_ROWS else _FIXPIPE_FP32_BYTES
        c_slot = _row_buffer_stage(
            c_slot, f"combine_{w}", read=metadata + (0 if a5 else w_rows * geo.width * result_bytes),
            write=returned, units=aiv1,
        )
        if a5 and w_rows and c_slot.present:
            # Gmm2CombineSyncForSubBlock<1> (arch35) has its own
            # counted Mode 4 notification, independent of dispatch.
            tiles = len(wave.rows) * ceil(geo.width / MEGAMOE_L1_TILE_N)
            delay = ceil(tiles / len(aiv1)) * matrix_handoff_ms(hw, local=True)
            c_slot = Slot.of(replace(c_slot.value, latency_ms=c_slot.value.latency_ms + delay))
        compute = _expert_stages_for_wave(
            op, spec, hw, geo, wave, suffix=f"_{w}", shared=False, aiv0=aiv0, aiv1=aiv1,
        )
        waves.append(Mc2WaveSpec(w, d_slot, compute, c_slot))

    ingress_ports = tuple(p for p in op.input_ports if not p.onchip_ub_resident
                          and p.port_name not in {"weight1", "weight2", "shared_weight1", "shared_weight2", "weights"})
    score_ports = tuple(p for p in op.input_ports if p.port_name == "weights")
    ingress = ports_bytes(ingress_ports, op.inputs[:1]) if ingress_ports or op.inputs else ceil(spec.tokens * row_bytes(spec.hidden_size, spec.dtype))
    egress = ports_bytes(op.output_ports, op.outputs) if (op.output_ports or op.outputs) else ceil(spec.tokens * row_bytes(spec.hidden_size, spec.combine_dtype))
    materialized = bool(ingress_ports and ingress_ports[0].quant_already_materialized)
    if materialized:
        quantize = 0.0
    elif mode == COMM_QUANT_MODE_INT8:
        quantize = float(spec.tokens * (INT8_QUANT_OPS * spec.hidden_size - 1))
    elif mode == COMM_QUANT_MODE_MX:
        quantize = float(spec.tokens * sum(mx32_work(spec.hidden_size).values()))
    else:
        quantize = 0.0
    reduction = float(spec.hidden_size * spec.tokens * (2 * spec.routing.value.top_k - 1 + int(bool(geo.shared_rows))))
    sector = hw.microarch.value.l2_sector_bytes if hw.microarch.present else 1
    die = op.occurrence_key[2]
    source_write = round(spec.tokens * disp_row_b)
    score_bytes = ports_bytes(score_ports, ())
    shared_result = geo.shared_rows * geo.width * (2 if a5 or geo.shared_prec in FLOAT_ROWS else _FIXPIPE_FP32_BYTES)
    read_window = assignments * comb_row_b + shared_result
    issue_writes = (DirectionalHbmAccess(
        die, "write", source_write, source_write, 0, source_write, sector, source_write, "mte3",
    ),) if source_write else ()
    drain_reads = (DirectionalHbmAccess(
        die, "read", read_window, read_window, 0, read_window, sector, read_window, "mte2_aiv",
    ),) if read_window else ()
    prologue = (LeafStageSpec(
        "issue_done", ResourceWorkTerms(
            hbm_read_bytes=ingress, mte2_aiv_bytes=ingress, hbm_write_bytes=source_write, mte3_bytes=source_write,
            aiv_ops=quantize, aiv_ops_by_dtype=(("fp32", quantize),) if quantize else (),
        ),
        hbm_accesses=(*port_accesses(op, ingress_ports, ingress, sector, "read"), *issue_writes),
    ),)
    epilogue = (LeafStageSpec(
        "drain_done", ResourceWorkTerms(
            aiv_ops=reduction, aiv_ops_by_dtype=(("fp32", reduction),) if reduction else (),
            hbm_read_bytes=read_window + score_bytes, mte2_aiv_bytes=read_window + score_bytes,
            hbm_write_bytes=egress, mte3_bytes=egress,
        ),
        hbm_accesses=(*drain_reads, *port_accesses(op, score_ports, score_bytes, sector, "read"),
                      *port_accesses(op, op.output_ports, egress, sector, "write")),
    ),)
    config = Mc2PipelineConfig(
        pattern="megamoe_wave", ring_depth=ring_depth, gmm2_lag=gmm2_lag, shared_brackets_routed=a5,
        prologue_stages=prologue, epilogue_stages=epilogue, shared_expert_stages=_shared_expert_stages(op, spec, hw, geo, aiv0, aiv1),
    )
    dag = build_pipelined_mc2_dag(route, waves, config, link_floor_us=link_floor_us)
    dag_stages, dag_edges = _splice_sync_gates(dag.stages, dag.sync_edges, sync_gates)
    if not aicpu_gates:
        return dag_stages, dag_edges, dag.link_floor_us
    extra_stages = tuple(st for st, _ in aicpu_gates)
    extra_edges = tuple(SyncEdge(st.stage_id, target_id, "control") for st, target_id in aicpu_gates)
    return (*extra_stages, *dag_stages), (*extra_edges, *dag_edges), dag.link_floor_us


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
    bf16_sync: list[tuple[LeafStageSpec, str]] = []
    bf16_aicpu: list[tuple[LeafStageSpec, str]] = []
    link_floor_us = 0.0
    dispatch_tx, dispatch_rx = split_peer_flows(disp_out, bank_rows, row), split_peer_flows(disp_in, bank_rows, row)
    combine_tx, combine_rx = split_peer_flows(comb_out, bank_rows, row), split_peer_flows(comb_in, bank_rows, row)
    dispatch_issued = combine_issued = False
    for idx, bank in enumerate(banks):
        local_rows, active_exp = bank_rows[idx], sum(c > 0 for c in bank)
        g1_wt, g2_wt = active_exp * 2 * inter * row, active_exp * inter * row
        activated = local_rows * row_bytes(inter, "bf16")
        g1_res, swiglu = 2 * activated, float(local_rows * inter * _BF16_SWIGLU_OPS_PER_ELEMENT)
        d_slot, d_sync, d_aicpu, d_us = _wave_wire_stage(
            op, hw, spec, f"dispatch_hccs_{idx}", dispatch_tx[idx], dispatch_rx[idx],
            combine=False, charge_startup=not dispatch_issued, aiv_owners=(),
        )
        if d_sync is not None and d_slot.present:
            bf16_sync.append((d_sync, d_slot.value.stage_id))
        if not bf16_aicpu and d_aicpu is not None and d_slot.present:
            bf16_aicpu.append((replace(d_aicpu, stage_id="dispatch_aicpu_launch"), d_sync.stage_id if d_sync is not None else d_slot.value.stage_id))
        dispatch_issued = dispatch_issued or d_slot.present
        c_slot, c_sync, c_aicpu, c_us = _wave_wire_stage(
            op, hw, spec, f"combine_hccs_{idx}", combine_tx[idx], combine_rx[idx],
            combine=True, charge_startup=not combine_issued, aiv_owners=(),
        )
        if c_sync is not None and c_slot.present:
            bf16_sync.append((c_sync, c_slot.value.stage_id))
        if not bf16_aicpu and c_aicpu is not None and c_slot.present:
            bf16_aicpu.append((replace(c_aicpu, stage_id="combine_aicpu_launch"), c_sync.stage_id if c_sync is not None else c_slot.value.stage_id))
        combine_issued = combine_issued or c_slot.present
        link_floor_us += d_us + c_us
        waves.append(Mc2WaveSpec(idx, d_slot, (
            LeafStageSpec(f"gate_up_{idx}", ResourceWorkTerms(aic_flops=(("bf16", 2 * local_rows * width * (2 * inter)),), hbm_read_bytes=g1_wt, mte2_aic_bytes=g1_wt + local_rows * row, mte1_bytes=g1_wt + local_rows * row, fixpipe_bytes=g1_res)),
            LeafStageSpec(f"swiglu_{idx}", ResourceWorkTerms(aiv_ops=swiglu, aiv_ops_by_dtype=(("fp32", swiglu),), mte2_aiv_bytes=g1_res, mte3_bytes=activated), latency_ms=sync_ms),
            LeafStageSpec(f"down_{idx}", ResourceWorkTerms(aic_flops=(("bf16", 2 * local_rows * inter * width),), hbm_read_bytes=g2_wt, mte2_aic_bytes=g2_wt + activated, mte1_bytes=g2_wt + activated, fixpipe_bytes=local_rows * row)),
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
        LeafStageSpec("unpermute", ResourceWorkTerms(aiv_ops=reduction, aiv_ops_by_dtype=(("fp32", reduction),) if reduction else (), hbm_read_bytes=unpermute_read, hbm_write_bytes=output_write, mte2_aiv_bytes=unpermute_read + route_count * row, mte3_bytes=output_write), latency_ms=sync_ms),
    )
    dag = build_pipelined_mc2_dag(route, waves, Mc2PipelineConfig("megamoe_wave", ring_depth=1, gmm2_lag=0, prologue_stages=prologue, epilogue_stages=epilogue), link_floor_us=link_floor_us)
    dag_stages, dag_edges = _splice_sync_gates(dag.stages, dag.sync_edges, bf16_sync)
    if not bf16_aicpu:
        return dag_stages, dag_edges, dag.link_floor_us
    return (*(st for st, _ in bf16_aicpu), *dag_stages), (*(SyncEdge(st.stage_id, tid, "control") for st, tid in bf16_aicpu), *dag_edges), dag.link_floor_us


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
