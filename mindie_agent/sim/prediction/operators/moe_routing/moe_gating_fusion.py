# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fused MoE router selection and init-routing coordination.

[Role]
  Overlay the declared router selection boundary with the single CANN 9.2.1
  gating call when an Ascend runtime owns the graph, and fold an EP dispatch
  quantizer into ``aclnnMoeInitRoutingV3``.  The raw per-operator chain stays in
  ``rewrite_ffn_rules`` and is still emitted for ``raw_eager`` or a direct
  ``LayerPlan`` declaration.  The fused op keeps the logical member work; a
  registered ``PlannedRecipe`` supplies the Arch22/Arch35 AIV row-wave program
  and is selected only from declared geometry.

[Invariants]
  * The fused call conserves every declared Vector Op of the raw chain and
    reads the ``[tokens, experts]`` logits exactly once (plus the FP32
    ``noaux_tc`` correction bias) and writes only ``[tokens, top_k]`` ids and
    weights; no score, mask or gather round-trip survives.
  * The structure contract keeps the observed torch operator kind
    (``MoeGatingTopK`` / ``MoeGatingTopKHash``); the aclnn symbol is declared as
    the operator's ``native_kind`` and on ``implementation``.
  * An absorbed init-routing quantizer is billed once on the pack, writes the
    quantized payload with its scales and leaves no separate quantize node.
  * The Arch22/Arch35 row-wave plan is byte-for-byte conserving and binds the
    exact CANN tiling predicate; no token-count threshold selects a mechanism.

[Timeouts & Locks]
  Pure bounded arithmetic over one layer; no I/O, locks or device work.

[Side-Effect Policy]
  Emits immutable operator records only.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.primitives.loader import resolve_dispatch_envelope
from mindie_agent.sim.prediction.program.primitive_lowering import (
    lower_primitive,
)
from mindie_agent.sim.prediction.engine import Allocation
from mindie_agent.sim.prediction.runtime.tile_solver import LiveBufferSpec
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import (
    KernelBinding,
    OwnerMemoryResidency,
    OwnerScheduleSpec,
    SerialPhaseSpec,
)

TARGET_BACKEND: Literal["ascend"] = "ascend"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="moe/moe_gating_top_k/op_host/moe_gating_top_k_def.cpp",
        source_sha256="c7e347cbdf8fd98dd42fd9ea475dc37e94e585842d842e2daf7ebd0af5fc950a",
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="moe/moe_gating_top_k_softmax_v2/op_host/moe_gating_top_k_softmax_v2_def.cpp",
        source_sha256="0f6f80730e8fafc54869ed3d3345722ab93481995a23a388ae335ebea033b3ef",
    ),
    SourceRef(
        repository="Ascend/op-plugin",
        revision="48189acf95882e23fae56ea96ceeb89358cb42da",
        relative_path="op_plugin/ops/opapi/MoeGatingTopKKernelNpuOpApi.cpp",
        source_sha256="7853371fd070751cb29fd495ed4446140de45843cf660b012f6f48e59443294d",
    ),
)

from mindie_agent.sim.prediction.mechanism import PlannedRecipe
from mindie_agent.sim.prediction.operators.ffn_rules import (
    CONTRACT_HASH, CONTRACT_SCORE, HASH_ROW_ID_BYTES, HASH_SELECTION_MODE,
    NOAUX_BIAS_BYTES, ROUTED_SCALE_RECIPE, ROUTE_NORMALIZE_RECIPE,
    SCORE_SELECTION_MODE,
    SELECTED_ID_BYTES, declare_router_selection, raw_selection,
)

HASH_NATIVE_KIND = "aclnnMoeGatingTopKHash"
TOPK_NATIVE_KIND = "aclnnMoeGatingTopK"
SOFTMAX_NATIVE_KIND = "aclnnMoeGatingTopKSoftmaxV2"
INIT_ROUTING_NATIVE_KIND = "aclnnMoeInitRoutingV3"
NORM_TYPE_SOFTMAX = 0
NORM_TYPE_SIGMOID = 1
NORM_TYPE_SQRTSOFTPLUS = 2


def _native_gating_dispatch(plan, *, hash_table: bool, noaux_tc: bool) -> tuple[str, int]:
    """Select CANN fused gating symbol and norm_type from the declared score mode."""
    mode = plan.router_mode.strip().lower()
    if hash_table or mode in {"hash", "sqrtsoftplus"}:
        return HASH_NATIVE_KIND, NORM_TYPE_SQRTSOFTPLUS
    if mode == "sigmoid" or noaux_tc:
        return TOPK_NATIVE_KIND, NORM_TYPE_SIGMOID
    if not mode or mode == "softmax":
        return TOPK_NATIVE_KIND, NORM_TYPE_SOFTMAX
    raise ModelingError(f"moe_gating_router_mode_unsupported:{mode}")
#: One FP32 selected weight per routed slot beside its INT32 id.
SELECTED_WEIGHT_BYTES = 4
#: CANN ``aclnnMoeInitRoutingV3`` ``quant_mode``: ``3`` for MXFP8 E4M3,
#: ``2`` for MXFP8 E5M2 (group-32 E8M0), and ``1`` for per-token INT8 (FP32 row scale).
INIT_ROUTING_QUANT_MODE_INT8 = 1
INIT_ROUTING_QUANT_MODE_MXFP8_E5M2 = 2
INIT_ROUTING_QUANT_MODE_MXFP8_E4M3 = 3
MX_SCALE_GROUP = 32
_MX_INPUT_DTYPES = frozenset({"bf16", "fp16", "bfloat16", "float16"})
_E8M0_SCALES = frozenset({"fp8_e8m0", "e8m0"})
_PER_ROW_SCALES = frozenset({"fp32", "float32"})
_NON_FUSED_INIT_ROUTING_BACKENDS = frozenset({"alltoall", "alltoallv"})
_ROUTING_RECIPES = frozenset({
    "router_topk", "router_group_topk", "route_normalize", "route_pack",
    "hash_routing", "router_sigmoid_scores", "router_group_score_top2",
    "router_group_mask", "router_expert_topk", "router_weight_gather",
    "router_routed_scale", "router_correction_bias", "moe_gating_topk",
    INIT_ROUTING_NATIVE_KIND,
})
_ROUTING_FAMILIES = frozenset({"topk", "routing", "moe_gating"})
#: The declared runtime kernel entry that installs the CANN gating overlay.  A
#: documented production profile binds it; an undeclared runtime keeps the
#: per-operator decomposition so an unverified launch reduction is never
#: fabricated.  It is a plain kernel declaration (like ``native_moe_protocol``),
#: not a lowering binding that would need a registered implementation.
GATING_SELECTOR = "moe_gating"
GATING_IMPLEMENTATION = "vllm_ascend_cann_gating"
_GATING_FIELDS = frozenset({"implementation", "enabled", "native_kind", "source"})
#: ``aclnnMoeGatingTopK`` owns one token per AIV across ``ceil(T / AIV)`` waves.
#: Stage durations are priced strictly from calibrated ``PrimitiveTable`` rates
#: (``P07_vec_alu``, ``P08_vec_sfu``, ``P09_vec_reduce_cast``, ``P10_sort_topk``,
#: ``P12_intracore_flag``, ``P15_rts_stars``) with zero hardcoded cycle floors.
GATING_AIV_UNITS = 64
GATING_MIN_GROUPS = 1
GATING_PIPELINE_SLOTS = 1
GATING_SOFTMAX_WAVE_STAGES = (
    "logits_load", "softmax_reduce", "expert_topk", "renorm_store",
)
GATING_SOFTMAX_GROUPED_WAVE_STAGES = (
    "logits_load", "softmax_reduce", "group_top2_scan", "group_mask",
    "expert_topk", "renorm_store",
)
GATING_SOFTMAX_RENORM_WAVE_STAGES = (
    "logits_load", "expert_topk", "softmax_topk", "renorm_store",
)
GATING_SIGMOID_WAVE_STAGES = (
    "logits_load", "sigmoid_score", "expert_topk", "renorm_store",
)
GATING_SIGMOID_GROUPED_WAVE_STAGES = (
    "logits_load", "sigmoid_score", "group_top2_scan", "group_mask",
    "expert_topk", "renorm_store",
)
GATING_SQRTSOFTPLUS_WAVE_STAGES = (
    "logits_load", "sqrtsoftplus_score", "expert_topk", "renorm_store",
)
GATING_SQRTSOFTPLUS_GROUPED_WAVE_STAGES = (
    "logits_load", "sqrtsoftplus_score", "group_top2_scan", "group_mask",
    "expert_topk", "renorm_store",
)
GATING_HASH_WAVE_STAGES = (
    "logits_load", "sqrtsoftplus_score", "tid2eid_lookup", "renorm_store",
)
GATING_WAVE_STAGES = (
    "logits_bias_load", "sigmoid_bias", "group_top2_scan", "group_mask",
    "expert_topk", "renorm_store",
)
MS_PER_SECOND = 1000.0
NS_PER_MS = 1_000_000.0
_ARCH35_IDS = frozenset({"npu_arch_3510", "dav_3510"})
_SIGMOID_SFU_OPS_PER_EXPERT = 4
_SOFTMAX_SFU_OPS_PER_EXPERT = 5
_SQRTSOFTPLUS_SFU_OPS_PER_EXPERT = 5
_HASH_LOOKUP_OPS_PER_SLOT = 1
_RENORM_OPS_PER_SLOT = 4
#: Arch35 ``moe_gating_top_k_tiling_arch35.cpp`` UB queue and host sizing constants.
_GATING_ARCH35_STATIC_EXPERT_BUFFERS = 18
_GATING_ARCH35_RESERVE_EXPERT_BUFFERS = 17
_GATING_ARCH35_ROW_EXPERT_BUFFERS = 2
_GATING_ARCH35_ROW_OVERHEAD_BYTES = 128
_GATING_ARCH35_MAX_ROW_BATCH = 128
#: Arch35 ``moe_gating_top_k_softmax_v2_tiling_k_renorm.cpp`` UB chunking constants.
_GATING_SOFTMAX_RENORM_MAX_COL = 8160
_GATING_SOFTMAX_RENORM_TOPK_SCRATCH_BUFFERS = 4
_GATING_SOFTMAX_RENORM_SOFTMAX_SCRATCH_BUFFERS = 4
_GATING_SOFTMAX_RENORM_DOUBLE_BUFFER = 2
#: Arch35 ``moe_gating_top_k_hash_tiling_arch35.h`` / ``_regbase.h`` limits and UB sizing.
_GATING_HASH_MAX_EXPERTS = 2048
_GATING_HASH_MAX_TOPK = 64
_GATING_UB_ALIGN_BYTES = 32
_GATING_HASH_SCRATCH_FP32_BUFFERS = 7
_GATING_HASH_GROUP_FP32_BUFFERS = 3
_GATING_ABI_DTYPE_ALIASES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}
#: CANN 9.3 ``MoeGatingTopKSoftmaxV2PerfTiling::IsCapable()``
#: (``moe_gating_top_k_softmax_v2_tiling_perf.cpp:90-99``) and
#: ``MoeGatingTopKSoftmaxV2EKFullLoadTiling`` (``ek_fullload.cpp:33-34``).
ARCH22_SOFTMAX_PERF_MAX_EXPERTS = 1024
ARCH22_SOFTMAX_PERF_ALIGN = 8
ARCH22_SOFTMAX_PERF_MAX_TOPK = 8
ARCH22_EK_FULLLOAD_MAX_EXPERTS = 8160
ARCH22_EK_FULLLOAD_MAX_UB_ROWS = 255
_ARCH22_PERF_SCRATCH_BUFFERS = 4
_ARCH22_EK_FULLLOAD_SCRATCH_BUFFERS = 6
_ARCH22_PERF_PROLOGUE_CYCLES = 14_850.0
_ARCH22_PERF_WAVE_OVERHEAD_CYCLES = 44.0
_ARCH22_EK_FULLLOAD_PROLOGUE_CYCLES = 20_700.0
_ARCH22_EK_FULLLOAD_WAVE_OVERHEAD_CYCLES = 205.0
_ARCH35_REGBASE_PROLOGUE_CYCLES = 5_000.0
_ARCH35_REGBASE_WAVE_OVERHEAD_CYCLES = 25.0


def _geometry_arch_family(geometry) -> str:
    dp_arch = getattr(getattr(geometry, "datapath", None), "compute_arch", None)
    ca = dp_arch or getattr(geometry, "compute_arch", None)
    arch_id = str(getattr(ca, "arch_id", "") or getattr(ca, "preset", "") or "").strip().lower()
    if arch_id in _ARCH35_IDS:
        return "A5"
    if "2201" in arch_id:
        return "A3"
    if "910b" in arch_id:
        return "A2"
    return ""


def _is_arch35_geometry(geometry) -> bool:
    """True strictly for declared Arch35 (``npu_arch_3510``) compute architectures."""
    return _geometry_arch_family(geometry) == "A5"


def _effective_groups(meta) -> int:
    """Declared router groups, with an ungrouped router treated as one group."""
    return max(GATING_MIN_GROUPS, int(meta.get("groups", 0) or 0))


def _group_limited(op) -> bool:
    meta = dict(op.metadata)
    groups = _effective_groups(meta)
    return (int(meta.get("num_experts", 0) or 0) > 0
            and (groups <= GATING_MIN_GROUPS
                 or int(meta.get("group_topk", 0) or 0) > 0)
            and bool(meta.get("noaux_tc")))


def _is_sigmoid_router(meta) -> bool:
    mode = str(meta.get("score_function") or meta.get("router_mode") or "").strip().lower()
    norm_type = meta.get("norm_type")
    return mode == "sigmoid" or norm_type == NORM_TYPE_SIGMOID


def _is_hash_routing(meta) -> bool:
    return (
        meta.get("selection_mode") in {HASH_SELECTION_MODE, CONTRACT_HASH}
        or bool(meta.get("hash_table"))
        or str(meta.get("score_function") or "").strip().lower() == "hash"
    )


def _is_sqrtsoftplus_router(meta) -> bool:
    mode = str(meta.get("score_function") or meta.get("router_mode") or "").strip().lower()
    return mode == "sqrtsoftplus" or meta.get("norm_type") == NORM_TYPE_SQRTSOFTPLUS


def _validate_gating_contract(op) -> None:
    """Reject host-illegal CANN gating parameter and shape combinations."""
    meta = dict(op.metadata)
    if meta.get("norm_type") == NORM_TYPE_SQRTSOFTPLUS and bool(meta.get("renorm")):
        raise ModelingError("moe_gating_topk_hash_rejects_renorm_with_sqrtsoftplus")
    is_hash_native = (
        meta.get("native_kind") == HASH_NATIVE_KIND
        or _is_hash_routing(meta)
        or _is_sqrtsoftplus_router(meta)
    )
    if is_hash_native:
        experts = int(meta.get("num_experts", 0) or 0)
        top_k = int(meta.get("top_k", 0) or 0)
        if experts > _GATING_HASH_MAX_EXPERTS:
            raise ModelingError(
                f"moe_gating_topk_hash_experts_exceed_limit:{experts}:{_GATING_HASH_MAX_EXPERTS}"
            )
        if _is_hash_routing(meta) and top_k > _GATING_HASH_MAX_TOPK:
            raise ModelingError(
                f"moe_gating_topk_hash_topk_exceeds_limit:{top_k}:{_GATING_HASH_MAX_TOPK}"
            )


def _general_topk_kind(op) -> str | None:
    """Return ``'hash'``, ``'sqrtsoftplus'``, ``'sigmoid'``, or ``'softmax'`` for non-noaux_tc row-wave gating."""
    meta = dict(op.metadata)
    if (int(meta.get("num_experts", 0) or 0) <= 0
            or int(meta.get("top_k", 0) or 0) <= 0
            or bool(meta.get("noaux_tc"))):
        return None
    if _is_hash_routing(meta):
        return "hash"
    if _is_sqrtsoftplus_router(meta):
        return "sqrtsoftplus"
    return "sigmoid" if _is_sigmoid_router(meta) else "softmax"


def _wave_stage_names(*, is_group: bool, general_kind: str | None, native_kind: str, meta) -> tuple[str, ...]:
    if is_group:
        return GATING_WAVE_STAGES
    if general_kind == "hash":
        return GATING_HASH_WAVE_STAGES
    grouped_router = (
        _effective_groups(meta) > GATING_MIN_GROUPS
        and int(meta.get("group_topk", 0) or 0) > 0
    )
    if general_kind == "sqrtsoftplus":
        return (
            GATING_SQRTSOFTPLUS_GROUPED_WAVE_STAGES
            if grouped_router else GATING_SQRTSOFTPLUS_WAVE_STAGES
        )
    if general_kind == "sigmoid":
        return (
            GATING_SIGMOID_GROUPED_WAVE_STAGES
            if grouped_router else GATING_SIGMOID_WAVE_STAGES
        )
    if native_kind == SOFTMAX_NATIVE_KIND and bool(meta.get("renorm")):
        return GATING_SOFTMAX_RENORM_WAVE_STAGES
    return GATING_SOFTMAX_GROUPED_WAVE_STAGES if grouped_router else GATING_SOFTMAX_WAVE_STAGES


def _effective_gating_aiv_budget(geometry, *, is_group: bool) -> tuple[int, tuple[int, ...]]:
    """Return ``(wave_width, physical_aiv_pool)`` honoring ``geometry.stream_owners``."""
    die_aiv = max(1, int(dict(getattr(geometry, "resource_units", ()) or ()).get("vector", GATING_AIV_UNITS)))
    owners = getattr(geometry, "stream_owners", None)
    if owners is not None:
        aiv_limit = int(owners.aiv_limit)
        if aiv_limit < 1:
            raise ModelingError("moe_gating_requires_positive_stream_aiv_budget")
        aiv_units = min(die_aiv, aiv_limit)
        pool = owners.aiv if owners.isolation == "disjoint" and owners.aiv else tuple(range(aiv_units))
        aiv_units = min(aiv_units, len(pool))
    else:
        aiv_units = die_aiv
        pool = tuple(range(die_aiv))
    wave_width = min(GATING_AIV_UNITS, aiv_units) if is_group else aiv_units
    return max(1, wave_width), pool


def _arch35_gating_ub_live_bytes(experts: int, ub_cap: int, geometry) -> int:
    """Compute Arch35 ``MoeGatingTopK`` per-AIV UB reservation and verify pool fit."""
    static_ub = _GATING_ARCH35_STATIC_EXPERT_BUFFERS * experts * SELECTED_WEIGHT_BYTES
    reserve_ub = _GATING_ARCH35_RESERVE_EXPERT_BUFFERS * experts * SELECTED_WEIGHT_BYTES
    row_ub = (
        _GATING_ARCH35_ROW_EXPERT_BUFFERS * experts * SELECTED_WEIGHT_BYTES
        + _GATING_ARCH35_ROW_OVERHEAD_BYTES
    )
    if ub_cap <= 0:
        return static_ub + row_ub
    available = ub_cap - reserve_ub
    if available < row_ub or static_ub + row_ub > ub_cap:
        ub_live = static_ub + row_ub
    else:
        batch = min(_GATING_ARCH35_MAX_ROW_BATCH, available // row_ub)
        while batch > 1 and batch * row_ub + static_ub > ub_cap:
            batch -= 1
        ub_live = batch * row_ub + static_ub
    LiveBufferSpec(
        "moe_gating_ub", "ub", ub_live, 0, 1, owner_kind="aiv",
    ).check_capacity(geometry)
    return ub_live


def _arch35_hash_gating_ub_live_bytes(
    experts: int, top_k: int, groups: int, elem_bytes: int, geometry,
) -> int:
    """Compute Arch35 ``MoeGatingTopKHash`` per-AIV UB reservation (``regbase.h:1500-1515``)."""
    eff_groups = max(GATING_MIN_GROUPS, groups)
    per_group = -(-experts // eff_groups)
    per_group_align = ((per_group + _GATING_UB_ALIGN_BYTES - 1) // _GATING_UB_ALIGN_BYTES) * _GATING_UB_ALIGN_BYTES
    expert_group_align = eff_groups * per_group_align
    group_align = ((eff_groups + _GATING_UB_ALIGN_BYTES - 1) // _GATING_UB_ALIGN_BYTES) * _GATING_UB_ALIGN_BYTES
    in_bytes = max(2, int(elem_bytes))
    x_in_scale = max(1, SELECTED_WEIGHT_BYTES // in_bytes)
    y_align = ((top_k * in_bytes + _GATING_UB_ALIGN_BYTES - 1) // _GATING_UB_ALIGN_BYTES) * _GATING_UB_ALIGN_BYTES
    idx_align = ((top_k * SELECTED_ID_BYTES + _GATING_UB_ALIGN_BYTES - 1) // _GATING_UB_ALIGN_BYTES) * _GATING_UB_ALIGN_BYTES
    ub_live = (
        2 * expert_group_align * SELECTED_WEIGHT_BYTES * x_in_scale
        + 2 * y_align
        + 2 * idx_align
        + 2 * expert_group_align * SELECTED_WEIGHT_BYTES
        + expert_group_align * in_bytes
        + _GATING_HASH_SCRATCH_FP32_BUFFERS * expert_group_align * SELECTED_WEIGHT_BYTES
        + _GATING_HASH_GROUP_FP32_BUFFERS * group_align * SELECTED_WEIGHT_BYTES
    )
    LiveBufferSpec(
        "moe_gating_ub", "ub", ub_live, 0, 1, owner_kind="aiv",
    ).check_capacity(geometry)
    return ub_live


def _arch35_softmax_v2_renorm_ub_live_bytes(
    experts: int, top_k: int, ub_cap: int, geometry,
) -> int:
    """Compute Arch35 ``MoeGatingTopKSoftmaxV2KRenormTiling`` per-AIV UB reservation.

    Mirrors ``moe_gating_top_k_softmax_v2_tiling_k_renorm.cpp:64-125``: top-k
    runs over partitioned expert chunks of size ``ubFormerAlign >= kAlign``
    before applying softmax strictly over ``kAlign`` elements.
    """
    align = _GATING_UB_ALIGN_BYTES
    k_align = -(-top_k // align) * align

    def _chunk_ub_bytes(chunk_align: int) -> int:
        span = chunk_align + k_align
        gating_tmp = span * SELECTED_WEIGHT_BYTES
        topk_out = k_align * SELECTED_WEIGHT_BYTES
        topk_idx = span * SELECTED_WEIGHT_BYTES
        finish_tmp = align
        topk_scratch = _GATING_SOFTMAX_RENORM_TOPK_SCRATCH_BUFFERS * span * SELECTED_WEIGHT_BYTES
        softmax_scratch = _GATING_SOFTMAX_RENORM_SOFTMAX_SCRATCH_BUFFERS * k_align * SELECTED_WEIGHT_BYTES
        return _GATING_SOFTMAX_RENORM_DOUBLE_BUFFER * (
            gating_tmp + topk_out + topk_idx + finish_tmp + max(topk_scratch, softmax_scratch)
        )

    ub_outer = max(1, experts // _GATING_SOFTMAX_RENORM_MAX_COL) if experts > _GATING_SOFTMAX_RENORM_MAX_COL else 1
    if ub_cap <= 0:
        former_align = -(-(experts // ub_outer) // align) * align
        return _chunk_ub_bytes(max(align, former_align))
    ub_live = _chunk_ub_bytes(k_align)
    while True:
        former = experts // ub_outer
        former_align = -(-max(1, former) // align) * align
        candidate = _chunk_ub_bytes(former_align)
        if candidate <= ub_cap:
            ub_live = candidate
            break
        if former_align <= k_align or former <= 1:
            ub_live = _chunk_ub_bytes(k_align)
            break
        ub_outer += 1
    LiveBufferSpec(
        "moe_gating_ub", "ub", ub_live, 0, 1, owner_kind="aiv",
    ).check_capacity(geometry)
    return ub_live


def is_arch22_softmax_v2_perf_tiling(
    *, arch_family: str, native_kind: str, experts: int, top_k: int,
) -> bool:
    """Exact CANN 9.3 ``MoeGatingTopKSoftmaxV2PerfTiling::IsCapable()`` predicate.

    Source: ``moe_gating_top_k_softmax_v2_tiling_perf.cpp:90-99``.
    Strictly False on Arch35 (``IsRegbaseSocVersion == true``) and non-SoftmaxV2
    symbols; on Arch22 returns ``(E < 8) or (E <= 1024 and E % 8 == 0 and K <= 8)``.
    """
    if arch_family not in {"A2", "A3"} or native_kind != SOFTMAX_NATIVE_KIND:
        return False
    e_val = int(experts)
    k_val = int(top_k)
    return (
        e_val < ARCH22_SOFTMAX_PERF_ALIGN
        or (
            e_val <= ARCH22_SOFTMAX_PERF_MAX_EXPERTS
            and e_val % ARCH22_SOFTMAX_PERF_ALIGN == 0
            and k_val <= ARCH22_SOFTMAX_PERF_MAX_TOPK
        )
    )


def _resolve_gating_tiling_mode(
    *, arch_family: str, native_kind: str, experts: int, top_k: int,
) -> str:
    """Resolve CANN 9.3 tiling template for Arch22 vs Arch35 gating kernels."""
    if arch_family == "A5":
        return "arch35_regbase"
    if native_kind == SOFTMAX_NATIVE_KIND:
        return (
            "arch22_perf_tiling"
            if is_arch22_softmax_v2_perf_tiling(
                arch_family=arch_family, native_kind=native_kind,
                experts=experts, top_k=top_k,
            )
            else "arch22_ek_fullload"
        )
    return "arch22_general_row_wave"


def _arch22_gating_ub_live_bytes(
    experts: int, top_k: int, ub_cap: int, geometry, *, tiling_mode: str,
) -> int:
    """Compute Arch22 ``PerfTiling`` / ``EKFullLoad`` per-AIV UB reservation."""
    col_align_unit = (
        ARCH22_SOFTMAX_PERF_ALIGN
        if tiling_mode == "arch22_perf_tiling"
        else _GATING_UB_ALIGN_BYTES
    )
    col_align = align_up(max(1, int(experts)), col_align_unit)
    k_align = align_up(max(1, int(top_k)), ARCH22_SOFTMAX_PERF_ALIGN)
    scratch_bufs = (
        _ARCH22_PERF_SCRATCH_BUFFERS
        if tiling_mode == "arch22_perf_tiling"
        else _ARCH22_EK_FULLLOAD_SCRATCH_BUFFERS
    )
    row_ub = (scratch_bufs * col_align + 2 * k_align) * SELECTED_WEIGHT_BYTES + _GATING_UB_ALIGN_BYTES
    if ub_cap <= 0:
        ub_live = row_ub
    else:
        batch = min(ARCH22_EK_FULLLOAD_MAX_UB_ROWS, max(1, ub_cap // max(1, row_ub)))
        ub_live = min(ub_cap, batch * row_ub)
    LiveBufferSpec(
        "moe_gating_ub", "ub", ub_live, 0, 1, owner_kind="aiv",
    ).check_capacity(geometry)
    return ub_live


def _gating_owner_schedule(
    op, geometry, *, tokens: int, waves: int, launched: int, stage_names: tuple[str, ...],
    read: float, bias_bytes: float, write: float, logical_vector: float, aiv_units: int,
    tiling_mode: str = "arch35_regbase",
) -> OwnerScheduleSpec:
    active = max(1, min(int(launched), int(aiv_units))) if tokens > 0 else 0
    ub_raw = dict(getattr(geometry, "buffers", ())).get("ub")
    ub_cap = int(ub_raw) if ub_raw is not None else 0
    meta = dict(op.metadata)
    experts = max(1, int(meta.get("num_experts", 1) or 1))
    top_k = max(1, int(meta.get("top_k", 1) or 1))
    if tiling_mode.startswith("arch22_"):
        ub_live = _arch22_gating_ub_live_bytes(
            experts, top_k, ub_cap, geometry, tiling_mode=tiling_mode,
        )
    elif meta.get("native_kind") == HASH_NATIVE_KIND or _is_hash_routing(meta) or _is_sqrtsoftplus_router(meta):
        in_fmt = str(meta.get("input_format") or "fp32").strip().lower()
        in_dtype = _GATING_ABI_DTYPE_ALIASES.get(in_fmt, in_fmt)
        ub_live = _arch35_hash_gating_ub_live_bytes(
            experts, top_k, _effective_groups(meta), int(dtype_bytes(in_dtype)), geometry,
        )
    elif meta.get("native_kind") == SOFTMAX_NATIVE_KIND and bool(meta.get("renorm")):
        ub_live = _arch35_softmax_v2_renorm_ub_live_bytes(experts, top_k, ub_cap, geometry)
    else:
        ub_live = _arch35_gating_ub_live_bytes(experts, ub_cap, geometry)
    logits_read = max(0.0, float(read) - float(bias_bytes))
    row_logits = logits_read / float(max(1, tokens))
    row_write = float(write) / float(max(1, tokens))
    busiest_rows = max(1, int(waves)) if tokens > 0 else 0
    per_owner_read = float(busiest_rows) * row_logits + float(bias_bytes)
    per_owner_write = float(busiest_rows) * row_write
    per_stage_vec = logical_vector / float(max(1, active * len(stage_names)))
    phases = []
    for idx, name in enumerate(stage_names):
        if idx == 0:
            phases.append(SerialPhaseSpec(name, "mte2", per_owner_read, "bytes"))
        elif idx == len(stage_names) - 1:
            phases.append(SerialPhaseSpec(name, "mte3", per_owner_write, "bytes"))
        else:
            phases.append(SerialPhaseSpec(name, "vec_reduce", per_stage_vec, "op"))
    return OwnerScheduleSpec(
        owner_kind="aiv",
        tiling_strategy="token_row_waves",
        parallel_axis="token_rows",
        work_tiles=max(0, int(tokens)),
        launched_owners=active,
        active_owners=active,
        total_owners=max(1, int(aiv_units)),
        max_tiles_per_owner=busiest_rows,
        residency=OwnerMemoryResidency(
            ub_live_bytes=ub_live,
            ub_capacity_bytes=ub_cap,
            owner_mte2_bytes=per_owner_read,
            owner_mte3_bytes=per_owner_write,
            shared_hbm_read_bytes=read,
            shared_hbm_write_bytes=write,
            l2_admission_mode="reuse",
        ),
        serial_phases=tuple(phases),
        dispatch_envelope_source="P15_dispatch",
    )


def _gating_kernel_binding(op, *, geometry) -> KernelBinding:
    meta = dict(op.metadata)
    arch_family = _geometry_arch_family(geometry)
    if not arch_family:
        raise ModelingError("moe_gating_compute_arch_unresolved")
    native = str(meta.get("native_kind") or (
        HASH_NATIVE_KIND if (_is_hash_routing(meta) or _is_sqrtsoftplus_router(meta))
        else TOPK_NATIVE_KIND
    ))
    reg = default_abi_registry()
    shipping = reg.is_shipping_available(native, arch_family)
    if native == TOPK_NATIVE_KIND:
        tokens = max(1, int(meta.get("row_tokens", op.local_shape[0])))
        experts = max(1, int(meta.get("num_experts", 1) or 1))
        top_k = max(1, int(meta.get("top_k", 1) or 1))
        raw_in = str(meta.get("input_format") or "fp32").strip().lower()
        in_dtype = _GATING_ABI_DTYPE_ALIASES.get(raw_in, raw_in)
        raw_out = str(meta.get("output_format") or "fp32").strip().lower()
        out_dtype = _GATING_ABI_DTYPE_ALIASES.get(raw_out, raw_out)
        has_bias = bool(meta.get("noaux_tc"))
        bias_dtype = "fp32" if has_bias else in_dtype
        snap = reg.get_snapshot(arch_family)
        query = AbiQueryKey(
            soc_arch=arch_family,  # type: ignore[arg-type]
            sku_id=snap.sku_id,
            abi_id=native,
            graph_motif="moe_gating_top_k",
            model_scope="target",
            draft_quant_mode="none",
            pr_track="shipping",
            operands=(
                OperandPortSig(
                    role="x", dtype=in_dtype, layout="ND", transposed=False,
                    shape=(tokens, experts), quant_mode="dense",
                    group_shape=(), scale_dtype="none", scale_shape=(),
                ),
                OperandPortSig(
                    role="bias", dtype=bias_dtype, layout="ND", transposed=False,
                    shape=(experts,), quant_mode="dense",
                    group_shape=(), scale_dtype="none", scale_shape=(),
                ),
            ),
            outputs=(
                OperandPortSig(
                    role="y", dtype=out_dtype, layout="ND", transposed=False,
                    shape=(tokens, top_k), quant_mode="dense",
                    group_shape=(), scale_dtype="none", scale_shape=(),
                ),
                OperandPortSig(
                    role="expert_idx", dtype="int32", layout="ND", transposed=False,
                    shape=(tokens, top_k), quant_mode="none",
                    group_shape=(), scale_dtype="none", scale_shape=(),
                ),
                OperandPortSig(
                    role="out", dtype="fp32", layout="ND", transposed=False,
                    shape=(tokens, top_k), quant_mode="dense",
                    group_shape=(), scale_dtype="none", scale_shape=(),
                ),
            ),
            rank_placement="local",
            world_size=1,
            comm_group_id="local",
            comm_domain_width=1,
            comm_dtype="none",
            reduction_kind="none",
            activation_kind="none",
            activation_params=(),
            has_bias=has_bias,
            has_active_mask=False,
            dispatch_quant_mode=0,
            shared_experts_per_rank=0,
            top_k=top_k,
            moe_expert_num=experts,
            qk_rope_head_dim=0,
            mla_variant="none",
            sfa_dcp_active=False,
            pcp_size=1,
            kv_cache_dtype="none",
            has_kpool_indexer=False,
            dcp_size=1,
            is_act_and_mul=False,
            enabled_stack_passes=frozenset(),
            stack_or_cann_version=snap.stack_or_cann_version,
        )
        verdict = reg.verify(query)
        if verdict.status == "rejected_abi" and verdict.rejection_reason.startswith(
            "rejected_shape_or_align:"
        ):
            raise ModelingError(f"moe_gating_topk_abi_rejected:{verdict.rejection_reason}")
        shipping = verdict.status == "admitted_shipping"
    return KernelBinding(
        kernel_id=native,
        backend="CANN",
        arch_family=arch_family,
        submodule="moe_gating",
        macro_module="moe_routing",
        readiness="shipping" if shipping else "proposed_pr",
        recipe_id="moe_gating_topk",
    )


def _p10_sort_duration_ms(tbl, dp, experts: int, sort_ms: float) -> float:
    """Compute AIV sort duration in ms from canonical ``P10_sort_topk`` lowering."""
    if sort_ms <= 0.0:
        return 0.0
    return float(
        lower_primitive(
            "P10_sort_topk", {"n": max(1, int(experts)), "algorithm": "sort32_mrgsort4"}, tbl,
            datapath=dp, allow_uncalibrated_declaration=True,
        ).analytical_ms
    )


def _primitive_stage_latencies_ms(
    context, geometry, stage_names: tuple[str, ...], *, experts: int, top_k: int,
    tiling_mode: str = "arch35_regbase",
) -> tuple[float, tuple[float, ...], tuple[str, ...]]:
    """Derive prologue, per-stage wave latencies, and any missing primitive names from ``PrimitiveTable``.

    When one primitive cell is unmeasured (e.g. an unmeasured SKU), all other measured
    stages preserve their exact primitive latencies while the unmeasured stage(s) fall
    back to ``0.0`` and the missing primitive IDs are surfaced explicitly.
    """
    tbl = getattr(context, "primitive_table", None)
    if tbl is None:
        return 0.0, (0.0,) * len(stage_names), ()
    dp = getattr(context, "datapath", None) or getattr(geometry, "datapath", None)
    env = resolve_dispatch_envelope(tbl, dp) if dp is not None else None
    raw_clock = getattr(dp, "clock_hz", None) if dp is not None else None
    if raw_clock is None and dp is not None and getattr(dp, "compute_arch", None) is not None:
        raw_clock = getattr(dp.compute_arch.declared, "clock_hz", None)
    if env is not None and env.clock_period_ms > 0.0:
        clk_ms = float(env.clock_period_ms)
    elif raw_clock is not None and float(raw_clock) > 0.0:
        clk_ms = MS_PER_SECOND / float(raw_clock)
    else:
        clk_ms = 0.0
    if tiling_mode == "arch22_perf_tiling":
        mode_prologue_ms = _ARCH22_PERF_PROLOGUE_CYCLES * clk_ms
        mode_wave_ms = _ARCH22_PERF_WAVE_OVERHEAD_CYCLES * clk_ms
    elif tiling_mode == "arch22_ek_fullload":
        mode_prologue_ms = _ARCH22_EK_FULLLOAD_PROLOGUE_CYCLES * clk_ms
        mode_wave_ms = _ARCH22_EK_FULLLOAD_WAVE_OVERHEAD_CYCLES * clk_ms
    elif tiling_mode == "arch35_regbase":
        mode_prologue_ms = _ARCH35_REGBASE_PROLOGUE_CYCLES * clk_ms
        mode_wave_ms = _ARCH35_REGBASE_WAVE_OVERHEAD_CYCLES * clk_ms
    else:
        mode_prologue_ms = _ARCH22_PERF_PROLOGUE_CYCLES * clk_ms
        mode_wave_ms = _ARCH22_PERF_WAVE_OVERHEAD_CYCLES * clk_ms
    prologue_ms = (float(env.aiv_min_block_floor_ms) if env is not None else 0.0) + mode_prologue_ms
    flag_ns = float(tbl.cell("P12_intracore_flag").band("flag_ns").p50 or 0.0)
    mte2_v_ns = float(tbl.cell("P12_intracore_flag").band("flag_mte2_v_ns").p50 or flag_ns)
    v_mte3_ns = float(tbl.cell("P12_intracore_flag").band("flag_v_mte3_ns").p50 or flag_ns)
    sfu_ms = float(tbl.cell("P08_vec_sfu").band("vec_sfu_ops_per_s_per_aiv").p50 or 0.0) / MS_PER_SECOND
    red_ms = float(tbl.cell("P09_vec_reduce_cast").band("vec_reduce_ops_per_s_per_aiv").p50 or 0.0) / MS_PER_SECOND
    sort_ms = float(tbl.cell("P10_sort_topk").band("sort_elems_per_s_per_aiv").p50 or 0.0) / MS_PER_SECOND
    alu_ms = float(tbl.cell("P07_vec_alu").band("vec_alu_ops_per_s_per_aiv").p50 or 0.0) / MS_PER_SECOND
    missing: list[str] = []
    for pid, rate in (
        ("P07_vec_alu", alu_ms),
        ("P08_vec_sfu", sfu_ms),
        ("P09_vec_reduce_cast", red_ms),
        *((("P10_sort_topk", sort_ms),) if "expert_topk" in stage_names else ()),
    ):
        if rate <= 0.0:
            missing.append(pid)
    flag_ms = flag_ns / NS_PER_MS
    per_stage: list[float] = []
    for name in stage_names:
        if name in {"logits_load", "logits_bias_load"}:
            per_stage.append(mte2_v_ns / NS_PER_MS)
        elif name == "tid2eid_lookup":
            per_stage.append((float(top_k * _HASH_LOOKUP_OPS_PER_SLOT) / alu_ms + flag_ms) if alu_ms > 0.0 else 0.0)
        elif name in {"sigmoid_bias", "sigmoid_score"}:
            per_stage.append((float(experts * _SIGMOID_SFU_OPS_PER_EXPERT) / sfu_ms + flag_ms) if sfu_ms > 0.0 else 0.0)
        elif name == "sqrtsoftplus_score":
            per_stage.append((float(experts * _SQRTSOFTPLUS_SFU_OPS_PER_EXPERT) / sfu_ms + flag_ms) if sfu_ms > 0.0 else 0.0)
        elif name == "softmax_reduce":
            if sfu_ms > 0.0 and red_ms > 0.0:
                per_stage.append(
                    float(experts * _SOFTMAX_SFU_OPS_PER_EXPERT) / sfu_ms
                    + float(max(1, experts - 1)) / red_ms + flag_ms
                )
            else:
                per_stage.append(0.0)
        elif name == "softmax_topk":
            if sfu_ms > 0.0 and red_ms > 0.0:
                per_stage.append(
                    float(top_k * _SOFTMAX_SFU_OPS_PER_EXPERT) / sfu_ms
                    + float(max(1, top_k - 1)) / red_ms + flag_ms
                )
            else:
                per_stage.append(0.0)
        elif name in {"group_top2_scan", "group_mask"}:
            per_stage.append((float(experts) / red_ms + flag_ms) if red_ms > 0.0 else 0.0)
        elif name == "expert_topk":
            per_stage.append(((_p10_sort_duration_ms(tbl, dp, experts, sort_ms) + flag_ms) if sort_ms > 0.0 else 0.0) + mode_wave_ms)
        elif name == "renorm_store":
            per_stage.append((float(top_k * _RENORM_OPS_PER_SLOT) / alu_ms + v_mte3_ns / NS_PER_MS) if alu_ms > 0.0 else 0.0)
        else:
            per_stage.append(flag_ms)
    if "expert_topk" not in stage_names and per_stage and mode_wave_ms > 0.0:
        per_stage[-1] += mode_wave_ms
    return prologue_ms, tuple(per_stage), tuple(missing)


def build_moe_gating_topk(op, geometry):
    """Row-wave owner model for group-limited and general MoE gating top-k."""
    from mindie_agent.sim.prediction.physical_recipe_base import build_plan
    from mindie_agent.sim.prediction.program import KernelProgram, PipelineProgram, Stage
    from mindie_agent.sim.prediction.mechanism import OperatorPlan, Work
    from mindie_agent.sim.prediction.operators.vector.vector_pipeline import AIVTiledVectorAndGatherRecipe
    _validate_gating_contract(op)
    is_group = _group_limited(op)
    general_kind = _general_topk_kind(op)
    arch_family = _geometry_arch_family(geometry)
    if not (arch_family and (is_group or general_kind is not None)):
        # Unstructured or non-Ascend routing keeps the Class D vector recipe.
        return build_plan(AIVTiledVectorAndGatherRecipe(), op, geometry)
    meta = dict(op.metadata)
    wave_width, aiv_pool = _effective_gating_aiv_budget(geometry, is_group=is_group)
    tokens = max(1, int(meta.get("row_tokens", op.local_shape[0])))
    experts = max(1, int(meta.get("num_experts", 1) or 1))
    top_k = max(1, int(meta.get("top_k", 1) or 1))
    waves = max(1, -(-tokens // wave_width))
    launched = max(1, -(-tokens // waves))
    read = float(op.hbm_bytes) - float(op.mte3_bytes)
    write = float(op.mte3_bytes)
    bias_bytes = float(
        meta.get("correction_bias_bytes")
        or (experts * NOAUX_BIAS_BYTES if meta.get("noaux_tc") else 0)
    )
    logits_read = max(0.0, read - bias_bytes)
    total_mte2 = logits_read + float(launched) * bias_bytes
    kernel_binding = _gating_kernel_binding(op, geometry=geometry)
    native_kind = kernel_binding.kernel_id
    logical_vector = float(op.vector_ops)
    if general_kind == "softmax" and native_kind == SOFTMAX_NATIVE_KIND and bool(meta.get("renorm")):
        # CANN SoftmaxV2 with renorm=1 runs top-k across all experts first,
        # then applies softmax strictly over the selected top_k elements.
        logical_vector = float(tokens) * float(
            experts + top_k * (_SOFTMAX_SFU_OPS_PER_EXPERT + _RENORM_OPS_PER_SLOT)
        )
    stage_names = _wave_stage_names(is_group=is_group, general_kind=general_kind, native_kind=native_kind, meta=meta)
    tiling_mode = _resolve_gating_tiling_mode(
        arch_family=arch_family, native_kind=native_kind, experts=experts, top_k=top_k,
    )
    owner_schedule = _gating_owner_schedule(
        op, geometry, tokens=tokens, waves=waves, launched=launched, stage_names=stage_names,
        read=read, bias_bytes=bias_bytes, write=write,
        logical_vector=logical_vector, aiv_units=wave_width,
        tiling_mode=tiling_mode,
    )
    work = Work(resources={"hbm": read + write, "mte2": total_mte2,
                           "mte3": write, "vector": logical_vector})

    def program(context):
        prologue_ms, stage_latencies, missing_primitives = _primitive_stage_latencies_ms(
            context, geometry, stage_names, experts=experts, top_k=top_k,
            tiling_mode=tiling_mode,
        )
        read_name = context.physical_role("mte2_aiv")
        read_name = (read_name if read_name in context.resource_names
                     else context.read_pipe(aiv=0))
        stage_roles = tuple(role for role in (read_name, "vector", "mte3")
                            if role in context.resource_names)
        stage_count = len(stage_names)

        def placement(active):
            units = tuple(aiv_pool[:active])
            return {context.resource_names[role]: units
                    for role in stage_roles}

        def tile(wave):
            covered = min(launched, tokens - wave * launched)
            token_share = covered / tokens
            wave_logits = logits_read * token_share
            hbm_loads = wave_logits + (bias_bytes if wave == 0 else 0.0)
            mte2_loads = wave_logits + (float(launched) * bias_bytes if wave == 0 else 0.0)
            stores = write * token_share
            stage_vector = (logical_vector * token_share) / stage_count
            owned = placement(covered)
            stages = []
            previous = ()
            for index, name in enumerate(stage_names):
                resources = {"vector": stage_vector}
                if index == 0:
                    resources.update({"hbm": hbm_loads, "mte2": mte2_loads})
                if index == stage_count - 1:
                    resources.update({"hbm": stores, "mte3": stores})
                stages.append(Stage(
                    name, context.bind(Work(resources=resources)),
                    latency=stage_latencies[index], after=previous, placement=owned))
                previous = (name,)
            return tuple(stages)

        ub_alloc = ()
        if "ub" in context.pool_names and owner_schedule.residency.ub_live_bytes > 0:
            ub_units = int(context.pool_units.get("ub", len(aiv_pool)))
            ub_owners = tuple(u for u in aiv_pool[:launched] if u < ub_units) or tuple(range(max(1, ub_units)))
            ub_alloc = (
                Allocation(
                    "moe_gating_ub",
                    context.pool_names["ub"],
                    owner_schedule.residency.ub_live_bytes,
                    ub_owners,
                ),
            )
        if prologue_ms > 0.0:
            return KernelProgram((
                Stage("kernel_prologue_drain", latency=prologue_ms),
                Stage("row_waves", after=("kernel_prologue_drain",),
                      acquire=ub_alloc, free=ub_alloc,
                      program=PipelineProgram(waves, GATING_PIPELINE_SLOTS, tile)),
            ))
        return KernelProgram((
            Stage("row_waves", acquire=ub_alloc, free=ub_alloc,
                  program=PipelineProgram(waves, GATING_PIPELINE_SLOTS, tile)),
        ))

    return OperatorPlan(work, program, {
        "native_kind": native_kind,
        "row_waves": waves,
        "tiling_mode": tiling_mode,
        "owner_schedule": owner_schedule.to_dict(),
        "kernel_binding": kernel_binding.to_dict(),
        "row_program": {"aiv_units": launched,
                        "wave_stages": stage_names,
                        "tiling_mode": tiling_mode,
                        "effective_groups": _effective_groups(meta),
                        "pricing_basis": "primitive_table_rates"},
    })


@dataclass(frozen=True)
class ScopedGatingRecipe(PlannedRecipe):
    """Register the Arch22/Arch35 row-wave planner for group-limited and general top-k gating."""

    def prepare(self, op, geometry):
        _validate_gating_contract(op)
        is_group = _group_limited(op)
        general_kind = _general_topk_kind(op)
        arch_family = _geometry_arch_family(geometry)
        if not (arch_family and (is_group or general_kind is not None)):
            from mindie_agent.sim.prediction.physical_recipe_registry import VECTOR
            return op, VECTOR
        bound, plan = super().prepare(op, geometry)
        meta = dict(op.metadata)
        wave_width, _ = _effective_gating_aiv_budget(geometry, is_group=is_group)
        tokens = max(1, int(meta.get("row_tokens", op.local_shape[0])))
        experts = max(1, int(meta.get("num_experts", 1) or 1))
        top_k = max(1, int(meta.get("top_k", 1) or 1))
        waves = max(1, -(-tokens // wave_width))
        launched = max(1, -(-tokens // waves))
        read = float(op.hbm_bytes) - float(op.mte3_bytes)
        write = float(op.mte3_bytes)
        bias_bytes = float(
            meta.get("correction_bias_bytes")
            or (experts * NOAUX_BIAS_BYTES if meta.get("noaux_tc") else 0)
        )
        kernel_binding = _gating_kernel_binding(op, geometry=geometry)
        native_kind = kernel_binding.kernel_id
        stage_names = _wave_stage_names(is_group=is_group, general_kind=general_kind, native_kind=native_kind, meta=meta)
        tiling_mode = _resolve_gating_tiling_mode(
            arch_family=arch_family, native_kind=native_kind, experts=experts, top_k=top_k,
        )
        owner_schedule = _gating_owner_schedule(
            op, geometry, tokens=tokens, waves=waves, launched=launched, stage_names=stage_names,
            read=read, bias_bytes=bias_bytes, write=write,
            logical_vector=float(op.vector_ops), aiv_units=wave_width,
            tiling_mode=tiling_mode,
        )
        bound = replace(bound, owner_schedule=owner_schedule, kernel_binding=kernel_binding)
        return bound, plan


@dataclass(frozen=True)
class Selection:
    """Declared router selection boundary for one MoE layer."""

    ops: tuple
    select: object
    ids_producer: str
    weights_producer: str | None
    fused: bool
    contract_kind: str
    cann_kind: str


def _names(value) -> set:
    if isinstance(value, dict):
        return set(value)
    return set(value or ())


def declared_gating(kernels) -> dict | None:
    """The declared CANN gating overlay entry, or ``None`` when absent."""
    raw = (kernels or {}).get(GATING_SELECTOR)
    if raw is None or raw is False:
        return None
    if isinstance(raw, str):
        raw = {"implementation": raw}
    if not isinstance(raw, dict):
        raise ModelingError("moe_gating_declaration_requires_mapping_or_name")
    if set(raw) - _GATING_FIELDS:
        raise ModelingError("moe_gating_declaration_fields_unknown")
    name = str(raw.get("implementation") or GATING_IMPLEMENTATION)
    if name != GATING_IMPLEMENTATION:
        raise ModelingError(f"moe_gating_declaration_unsupported:{name}")
    if not bool(raw.get("enabled", True)):
        return None
    return dict(raw, implementation=name)


def cann_native_active(runtime) -> bool:
    """True when the Ascend CANN 9.2.1 MoE gating fusion owns this graph.

    The overlay is a *declared* lowering: the runtime must bind
    ``lowerings["moe_gating"]`` (a documented production profile does) and must
    not be a raw-eager decomposition or an explicit generic router recipe.
    """
    if runtime is None:
        return False
    metadata = dict(getattr(runtime, "metadata", ()) or ())
    policy = dict(metadata.get("execution_policy") or {})
    single_spine = metadata.get("single_spine")
    track = str(
        metadata.get("stack_track")
        or (single_spine.get("stack_track") if isinstance(single_spine, dict) else "")
        or ""
    ).strip().lower()
    if track == "eager" or metadata.get("raw_eager") or policy.get("raw_eager"):
        return False
    backend = str(policy.get("backend") or metadata.get("backend") or "").lower()
    if backend and backend != "ascend":
        return False
    kernels = getattr(runtime, "kernels", None) or {}
    if declared_gating(kernels) is None:
        return False
    if _names(kernels.get("recipes")) & _ROUTING_RECIPES:
        return False
    return not _names(kernels.get("families")) & _ROUTING_FAMILIES


def _fused_gating(*, prefix, plan, logits_input, members, stage, requests,
                  tokens, mode, weight_dtype, weight_bytes, hash_table, noaux_tc,
                  cann_kind=None, norm_type=None, routed_scale_in_kernel=None):
    """One ``moe_gating_topk`` call conserving the whole member expression."""
    experts, selected = int(plan.num_experts), int(plan.top_k)
    resolved_kind, resolved_norm_type = _native_gating_dispatch(
        plan, hash_table=hash_table, noaux_tc=noaux_tc)
    native_kind = cann_kind or resolved_kind
    effective_norm_type = resolved_norm_type if norm_type is None else int(norm_type)
    owns_routed_scale = (
        bool(routed_scale_in_kernel)
        if routed_scale_in_kernel is not None
        else (
            bool(noaux_tc)
            or native_kind == HASH_NATIVE_KIND
            or any(getattr(m, "recipe", None) == ROUTED_SCALE_RECIPE for m in members)
        )
    )
    effective_routed_scale = float(plan.routed_scaling_factor) if owns_routed_scale else 1.0
    renorm = bool(
        plan.router_norm_topk
        and not hash_table
        and effective_norm_type != NORM_TYPE_SQRTSOFTPLUS
    )
    vector = sum(float(member.vector_ops) for member in members)
    read = float(tokens * experts) * float(weight_bytes)
    if noaux_tc:
        read += float(experts * NOAUX_BIAS_BYTES)
    if hash_table:
        read += float(tokens) * float(HASH_ROW_ID_BYTES + plan.top_k * SELECTED_ID_BYTES)
    write = float(tokens * selected) * (float(SELECTED_ID_BYTES) + float(weight_bytes))
    return vector_op(
        op_id=prefix + ".moe_gating_topk", deps=(logits_input,), stage=stage,
        layer=plan.index, requests=requests, elements=tokens * experts,
        ops_per_element=0.0, vector_ops_override=vector, dtype="fp32",
        family="topk", phase=mode, recipe="moe_gating_topk",
        shape=(tokens, selected),
        read_bytes_override=read, write_bytes_override=write,
        returns=("weights", "ids"),
        metadata=(("native_kind", native_kind),
                  ("norm_type", effective_norm_type),
                  ("input_format", weight_dtype), ("output_format", weight_dtype),
                  ("topk_ids_dtype", "int32"), ("router_weight_dtype", weight_dtype),
                  ("score_function", plan.router_mode),
                  ("selection_mode", HASH_SELECTION_MODE if hash_table
                   else SCORE_SELECTION_MODE),
                  ("fused_from", tuple(member.recipe for member in members)),
                  ("fused_member_count", len(members)),
                  ("renorm", renorm),
                  ("noaux_tc", noaux_tc),
                  ("routed_scaling_factor", effective_routed_scale),
                  ("groups", plan.router_groups or 1),
                  ("group_topk", plan.router_group_topk or 1),
                  ("top_k", selected), ("num_experts", experts),
                  *((("correction_bias_elements", experts),
                     ("correction_bias_bytes", experts * NOAUX_BIAS_BYTES))
                    if noaux_tc else ()),
                  ("hash_table_active_rows", tokens if hash_table else 0),
                  # Structural row geometry for the registered physical wave
                  # planner; never a timing or work-axis value.
                  ("row_tokens", tokens), ("row_experts", experts)),
    )


def _fused_boundary(ops, *, hash_table, noaux_tc, cann_kind=None):
    """Index where the one fused gating call ends and external consumers start.

    ``MoeGatingTopKHash`` (hash layers and ``sqrtsoftplus``) owns its
    normalization and routed scale in-kernel (with ``norm_type=2, renorm=False``).
    The ``noaux_tc`` chain owns its normalization *and* routed scale in-kernel;
    other score gating calls keep any declared post-selection scale external.
    """
    if hash_table or noaux_tc or cann_kind == HASH_NATIVE_KIND:
        return len(ops)
    return len(ops) - int(bool(ops) and str(ops[-1].recipe) == ROUTED_SCALE_RECIPE)


def build_selection(*, prefix, plan, logits_input, weight_dtype, weight_bytes,
                    stage, requests, tokens, mode, runtime):
    """Build the declared selection boundary, fused when Ascend owns the graph."""
    ops, select, ids_producer, weights_producer = raw_selection(
        prefix=prefix, plan=plan, logits_input=logits_input,
        weight_dtype=weight_dtype, weight_bytes=weight_bytes, stage=stage,
        requests=requests, tokens=tokens, mode=mode)
    if not ops:
        return Selection((), select, "", None, False, CONTRACT_SCORE, "")
    hash_table = plan.router_mode == "hash"
    noaux_tc = bool(plan.router_noaux_tc) and not hash_table
    contract = CONTRACT_HASH if hash_table else CONTRACT_SCORE
    cann_kind, norm_type = _native_gating_dispatch(
        plan, hash_table=hash_table, noaux_tc=noaux_tc)
    fused = cann_native_active(runtime)
    raw_in = str(weight_dtype or "").strip().lower()
    norm_in = _GATING_ABI_DTYPE_ALIASES.get(raw_in, raw_in)
    if fused and cann_kind == TOPK_NATIVE_KIND and noaux_tc and norm_in != "fp32":
        # CANN ``aclnnMoeGatingTopK`` requires matching x/bias dtypes; an FP32
        # ``noaux_tc`` correction bias with non-FP32 logits keeps the raw graph.
        fused = False
    if (fused and norm_type in {NORM_TYPE_SIGMOID, NORM_TYPE_SQRTSOFTPLUS}
            and not bool(plan.router_norm_topk)):
        # Both ``norm_type=1`` (sigmoid) and ``norm_type=2`` (sqrtsoftplus/hash)
        # divide selected scores by their sum in-kernel; unnormalized plans stay decomposed.
        fused = False
    if fused:
        split = _fused_boundary(ops, hash_table=hash_table, noaux_tc=noaux_tc, cann_kind=cann_kind)
        members = tuple(ops[:split])
        gating = _fused_gating(
            prefix=prefix, plan=plan, logits_input=logits_input,
            members=members, stage=stage, requests=requests,
            tokens=tokens, mode=mode, weight_dtype=weight_dtype,
            weight_bytes=weight_bytes, hash_table=hash_table, noaux_tc=noaux_tc,
            cann_kind=cann_kind, norm_type=norm_type,
            routed_scale_in_kernel=(
                bool(noaux_tc)
                or cann_kind == HASH_NATIVE_KIND
                or any(m.recipe == ROUTED_SCALE_RECIPE for m in members)
            ))
        replaced = {op.op_id for op in members}
        tail = [replace(op, deps=tuple(
            gating.op_id if dependency in replaced else dependency
            for dependency in op.deps)) for op in ops[split:]]
        ops = [gating, *tail]
        select = ops[-1]
        ids_producer, weights_producer = gating.op_id, select.op_id
    boundary = len(ops)
    if hash_table and not fused:
        boundary = next((index for index, op in enumerate(ops)
                         if op.recipe == ROUTE_NORMALIZE_RECIPE), len(ops))
    declare_router_selection(
        ops=ops, key=prefix + ".router_selection", plan=plan, tokens=tokens,
        weight_dtype=weight_dtype, contract_kind=contract, cann_kind=cann_kind,
        fused=fused, members=tuple(op.op_id for op in ops[:boundary]),
        entries=(ops[0].op_id,), anchor=ops[boundary - 1].op_id,
        selection_mode=HASH_SELECTION_MODE if hash_table else SCORE_SELECTION_MODE,
        noaux_tc=noaux_tc)
    return Selection(tuple(ops), select, ids_producer, weights_producer, fused,
                     contract, cann_kind)


def dispatch_quantizes_internally(runtime) -> bool:
    """True when the selected native dispatch owns its own row quantization."""
    protocol = dict((getattr(runtime, "kernels", None) or {}).get(
        "native_moe_protocol") or {})
    if str(protocol.get("kind") or "") != "arch22_v2_caller":
        return False
    return str(protocol.get("dispatch_quant") or "none") != "none"


def _routing_quant_mode(meta, *, row_width: int = 0, input_format: str = "") -> int | None:
    """Return CANN ``MoeInitRoutingV3`` ``quant_mode`` (3=E4M3, 2=E5M2, 1=INT8) or ``None``."""
    payload = str(meta.get("output_format") or "").strip().lower()
    scale = str(meta.get("activation_scale_format") or "").strip().lower()
    group = int(meta.get("activation_group_size") or 0)
    src = str(meta.get("input_format") or input_format or "").strip().lower()
    if payload in {"fp8_e4m3", "fp8_e5m2"}:
        if src and src not in _MX_INPUT_DTYPES:
            return None
        if group != MX_SCALE_GROUP or scale not in _E8M0_SCALES:
            return None
        return (
            INIT_ROUTING_QUANT_MODE_MXFP8_E4M3
            if payload == "fp8_e4m3" else INIT_ROUTING_QUANT_MODE_MXFP8_E5M2
        )
    if payload == "int8" and scale in _PER_ROW_SCALES:
        scale_shape = tuple(meta.get("activation_scale_shape") or ())
        if group > 0:
            per_row_width = row_width > 0 and group == row_width
            per_row_shape = bool(scale_shape) and (len(scale_shape) == 1 or int(scale_shape[-1]) == 1)
            if not (per_row_width or (row_width <= 0 and per_row_shape)):
                return None
        return INIT_ROUTING_QUANT_MODE_INT8
    return None


def _resolve_all2all_backend(runtime=None, all2all_backend=None) -> str:
    if all2all_backend is not None:
        return str(all2all_backend).strip().lower()
    if runtime is None:
        return ""
    direct = getattr(runtime, "all2all_backend", None)
    if direct is not None:
        return str(direct).strip().lower()
    meta = dict(getattr(runtime, "metadata", ()) or ())
    return str(meta.get("all2all_backend") or "").strip().lower()


def absorb_init_routing(
    *, pack, quantizer, ep, dispatch_owns_quant=False,
    runtime=None, all2all_backend=None,
):
    """Fold one EP dispatch quantizer into ``aclnnMoeInitRoutingV3``.

    The init-routing kernel owns the permutation and the dynamic quantization
    (``quant_mode=3`` for MXFP8 E4M3, ``quant_mode=2`` for MXFP8 E5M2, and
    ``quant_mode=1`` for per-token INT8): that work and the quantized payload
    write are billed once on the pack and the separate node is retired.
    Backends that keep a standalone dynamic quantizer after permutation (e.g.
    ``alltoall`` / ``alltoallv``) or dispatches that quantize received rows
    themselves retain the separate quantizer node.
    """
    if ep <= 1 or quantizer is None or pack is None or dispatch_owns_quant:
        return pack, None
    if _resolve_all2all_backend(runtime, all2all_backend) in _NON_FUSED_INIT_ROUTING_BACKENDS:
        return pack, None
    meta = dict(quantizer.metadata)
    if str(meta.get("quantization_scope", "")) != "moe_dispatch_expert_input":
        return pack, None
    row_width = int(quantizer.local_shape[-1]) if getattr(quantizer, "local_shape", ()) else 0
    quant_mode = _routing_quant_mode(
        meta, row_width=row_width, input_format=str(getattr(pack, "dtype", "") or ""),
    )
    if quant_mode is None:
        return pack, None
    routing = {
        "native_kind": INIT_ROUTING_NATIVE_KIND,
        "quant_mode": quant_mode,
        "input_format": meta.get("input_format"),
        "payload_format": meta.get("output_format"),
        "scale_format": meta.get("activation_scale_format"),
        "scale_shape": tuple(meta.get("activation_scale_shape") or ()),
        "scale_bytes": float(meta.get("activation_scale_bytes") or 0.0),
        "source_rows": float(meta.get("source_rows") or 0.0),
        "quantizer_op": quantizer.op_id,
        "vector_ops": float(quantizer.vector_ops),
        "write_bytes": float(quantizer.mte3_bytes),
    }
    # ``route_unpack`` still consumes the pack's inverse token-slot map after
    # the BF16 payload is replaced by the quantized payload.  That INT32
    # auxiliary write is four bytes per routed slot and must survive.
    routed_slots = 1 if pack.local_shape else 0
    for extent in pack.local_shape:
        routed_slots *= max(0, int(extent))
    inverse_bytes = float(routed_slots) * float(SELECTED_ID_BYTES)
    routing["inverse_index_bytes"] = inverse_bytes
    read = float(pack.mte2_bytes)
    write = float(quantizer.mte3_bytes) + inverse_bytes
    routing["write_bytes"] = write
    pack_meta = dict(pack.metadata)
    pack_meta.update({
        "native_kind": INIT_ROUTING_NATIVE_KIND,
        "moe_init_routing": routing,
        "activation_payload_format": routing["payload_format"],
        "activation_scale_format": routing["scale_format"],
        "activation_scale_shape": routing["scale_shape"],
        "activation_scale_bytes": routing["scale_bytes"],
        "activation_quantization_scope": "absorbed_dispatch_expert_input",
        "inverse_index_bytes": inverse_bytes,
        "inverse_index_dtype": "int32",
    })
    return replace(
        pack, recipe="moe_init_routing_v3", family="routing",
        vector_ops=float(pack.vector_ops) + float(quantizer.vector_ops),
        mte2_bytes=read, mte3_bytes=write, hbm_bytes=read + write,
        returns=tuple(dict.fromkeys((
            *pack.returns, "activation_scales", "inverse_indices"))),
        metadata=tuple(pack_meta.items())), quantizer.op_id
