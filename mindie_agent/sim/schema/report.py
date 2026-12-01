# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical immutable data models and domain taxonomies for ``mindie_sim.export``.

[Role] Define all shared export constants, multi-ecosystem Ascend kernel backend
  and readiness taxonomies, canonical submodule and macro-module vocabularies,
  hardware/topology aliases, closed-form quantization storage rules, and frozen
  dataclass records exchanged across ``kernel_catalog``, ``memory_ledger``,
  ``reconcile``, ``bundle``, ``xlsx_exporter``, and ``trace_exporter``.
[Invariants] Strictly data and constants only: zero engine evaluation, zero
  filesystem I/O, zero OOXML or Chrome Trace serialization, and zero circular
  imports into sibling export modules.
[Timeouts & Locks] Pure in-memory declarations; no runtime locks or devices.
[Side-Effect Policy] Zero filesystem, network, or global-state side effects.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from mindie_agent.contracts.ir.spine import EvaluationReceipt
from mindie_agent.sim.schema.bench_matrix import OperatorMatrixRow
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.defaults import (
    DEFAULT_SCENARIO_OUTPUT_TOKENS as DEFAULT_SCENARIO_OUTPUT_TOKENS,
)
from mindie_agent.sim.schema.defaults import (
    DEFAULT_SCENARIO_PROMPT_TOKENS as DEFAULT_SCENARIO_PROMPT_TOKENS,
)
from mindie_agent.sim.schema.defaults import (
    MODE_MODELING as MODE_MODELING,
)
from mindie_agent.sim.schema.defaults import (
    MODE_SIMULATION as MODE_SIMULATION,
)
from mindie_agent.sim.schema.memory import MemoryCalculatorLedger, ResidentMemoryReceipt
from mindie_agent.sim.schema.operators import KernelBinding, OpSpec, TensorPrecisionABI
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary
from mindie_agent.sim.schema.step import FusedPipelineDescriptor, OpOccurrence


class WorkbookParts(Protocol):
    @property
    def entries(self) -> tuple[tuple[str, str], ...]: ...

    def save(self, output_path: str | Path) -> int: ...


@dataclass(frozen=True, slots=True)
class TraceProjection:
    chunks: tuple[bytes, ...]
    summary: TraceExportSummary


@dataclass(frozen=True, slots=True)
class XlsxProjection:
    workbook: WorkbookParts
    summary: XlsxExportSummary
    agent_brief: bytes | None



#: Export bundle schema version and binary/decimal unit divisors.
EXPORT_BUNDLE_SCHEMA = "mindie-sim.export-bundle/2"
GIB_BYTES = 1024 * 1024 * 1024
MIB_BYTES = 1024 * 1024
KIB_BYTES = 1024
TB_BYTES = 1e12
#: Maximum read size for structured observation JSON manifests.
MAX_OBSERVATION_JSON_BYTES = 50 * MIB_BYTES
#: Microseconds per millisecond, nanoseconds per microsecond, microseconds per second.
US_PER_MS = 1000.0
NS_PER_US = 1000.0
NS_PER_US_INT = 1_000
NS_PER_MS = 1_000_000
US_PER_SECOND = 1_000_000.0
#: Positive denominator floors.
MIN_POSITIVE_SECONDS = 1e-12
MIN_DENOM_EPS = 1e-9
#: Default number of top gap-radar entries, top existing kernels to optimize, and target ladder trials.
DEFAULT_GAP_RADAR_TOP_K = 20
DEFAULT_TOP_OPTIMIZE_KERNELS = 6
DEFAULT_EXPORT_TARGET_TRIALS = 3
#: Absolute tolerance floor (us) and relative APE threshold (%) for reconciliation.
RECONCILE_ABS_FLOOR_US = 2.0
RECONCILE_APE_THRESHOLD_PCT = 10.0
#: Quantile constants for measured APE summary statistics.
P50_QUANTILE = 0.5
P90_QUANTILE = 0.9
#: Minimum semantic token length for automated kernel_details.csv matching.
MIN_MATCH_TOKEN_LEN = 2
#: Default batching, model-length, and scenario prompt/output parameters.
DEFAULT_MIN_BATCHED_TOKENS = 768
DEFAULT_MODEL_LEN_HEADROOM = 1024
DEFAULT_MIN_MODEL_LEN = 4096
#: Fallback sort key for any unrecognized archetype ordering.
ARCHETYPE_ORDER_FALLBACK = 999
#: Maximum character length for compact concatenated source-ref strings in Sheet 4.
MAX_SOURCE_REF_SUMMARY_LEN = 160
#: Closed-form MXFP and KV quantization group widths.
MXFP_GROUP_SIZE = 32
KV_QUANT_GROUP_SIZE = 128
#: Element width and per-channel auxiliary storage constants in bytes.
BF16_BYTES, FP32_BYTES = 2, 4
C8_INDEX_SCALE_BYTES, FP8_INDEX_SCALE_BYTES = 2, 4
INT8_CHANNEL_AUX_BYTES = 8
INT4_CHANNEL_AUX_BYTES = 16
#: Named resource keys for single-op / whole-step Lean L* projection (no fixed 5-slot fabric-last assumption).
CERT_LOCAL_RESOURCE_NAMES: tuple[str, ...] = (
    "cube", "vector", "hbm_read", "hbm_write", "h2d", "d2h",
)
CERT_FABRIC_RESOURCE_NAME = "link"
CERT_HOST_RC_H2D_NAME = "host_rc_h2d"
CERT_HOST_RC_D2H_NAME = "host_rc_d2h"
CERT_RESOURCE_NAMES: tuple[str, ...] = (*CERT_LOCAL_RESOURCE_NAMES, CERT_FABRIC_RESOURCE_NAME)
#: Microsecond threshold below which a Stream-1 op is considered fully overlapped.
OVERLAP_EXPOSED_EPS_US = 1e-3
#: Launch-bound diagnostic thresholds (us) and active-work floor ratio.
LAUNCH_BOUND_SHORT_US = 6.0
LAUNCH_BOUND_WORK_SHARE = 0.25
#: Maximum displayed layer indices in a compact archetype label before ellipsis.
MAX_EXPLICIT_LAYER_LABELS = 4
#: Graph digest hex truncation length.
GRAPH_DIGEST_HEX_LEN = 16
#: Tensor shape rank constants for contract formatting.
GEMM_SHAPE_RANK = 3
MATRIX_2D_RANK = 2
ATTN_4D_RANK = 4
ATTN_5D_RANK = 5

#: Canonical binding-state tags enforcing #428/#430 Simulation vs Modeling honesty.
BINDING_STATE_MEASURED = "bound_measured"
BINDING_STATE_BOUND = "bound_implementation"
BINDING_STATE_UNBOUND_FORMULA = "unbound_formula_projection"
BINDING_BADGE_BOUND = "[已绑定实现/实测]"
BINDING_BADGE_UNBOUND = "[未绑定实现 · 公式×硬件预演]"


def format_binding_badge(binding_state: str) -> str:
    """Map canonical ``binding_state`` to its human-readable provenance badge."""
    state = str(binding_state or "").strip()
    if state in {BINDING_STATE_BOUND, BINDING_STATE_MEASURED}:
        return BINDING_BADGE_BOUND
    if state == BINDING_STATE_UNBOUND_FORMULA:
        return BINDING_BADGE_UNBOUND
    raise ModelingError(f"unknown_binding_state:{binding_state!r}")


#: Strictly banned internal Python simulator recipe class names (never exported).
BANNED_IMPLEMENTATION_NAMES = frozenset({
    "AIVTiledVectorAndGatherRecipe",
    "SteadyMatmul",
    "ExpectedGroupedMatmul",
    "OperatorPlan",
    "TopologyCollectiveRecipe",
    "DirectPeerCollective",
    "ControlSyncRecipe",
    "TiledFlashAndPagedAttentionRecipe",
    "TiledSparseIndexerRecipe",
    "PhysicalRecipe",
    "Recipe",
})

#: Kernel backend / ecosystem taxonomy.
BACKEND_CANN = "CANN aclnn/AscendC"
BACKEND_ASCENDC = "AscendC"
BACKEND_TILELANG = "TileLang"
BACKEND_CATLASS = "Catlass"
BACKEND_TRITON = "Triton-Ascend"
BACKEND_TORCH_NPU = "torch_npu Custom Op"
BACKEND_HCCL_MC2 = "HCCL / MC2"
#: Normalized mapping from core ``structure.py`` ``backend_stack`` tokens.
STRUCTURE_BACKEND_MAP: dict[str, str] = {
    "aclnn": BACKEND_CANN,
    "ascendc": BACKEND_ASCENDC,
    "cann": BACKEND_CANN,
    "tilelang": BACKEND_TILELANG,
    "catlass": BACKEND_CATLASS,
    "triton": BACKEND_TRITON,
    "triton_ascend": BACKEND_TRITON,
    "triton-ascend": BACKEND_TRITON,
    "torch_npu": BACKEND_TORCH_NPU,
    "hccl": BACKEND_HCCL_MC2,
    "mc2": BACKEND_HCCL_MC2,
    "view_reshape": BACKEND_CANN,
}

#: Kernel readiness / development status labels.
KERNEL_STATUS_EXISTING = "现成可用 (Existing CANN/HCCL)"
KERNEL_STATUS_AT_FLOOR = "现成可用 / 已近物理极限 (Existing / At Floor)"
KERNEL_STATUS_FRAMEWORK = "框架适配使能 (Framework Enablement)"
KERNEL_STATUS_NEW_OP = "[需新开发算子]"
KERNEL_STATUS_EXTEND_ABI = "[需扩展算子 ABI]"
KERNEL_STATUS_EXTEND_TILING = "[需扩展算子 Tiling]"
KERNEL_STATUS_NEW_OR_EXTEND = "[需新开发/扩展算子]"
#: Normalized mapping from core ``structure.py`` ``readiness`` tokens.
STRUCTURE_READINESS_MAP: dict[str, tuple[str, bool]] = {
    "existing": (KERNEL_STATUS_EXISTING, False),
    "framework_enable": (KERNEL_STATUS_FRAMEWORK, False),
    "new_kernel_required": (KERNEL_STATUS_NEW_OP, True),
    "extend_tiling": (KERNEL_STATUS_EXTEND_TILING, True),
    "new_or_extend": (KERNEL_STATUS_NEW_OR_EXTEND, True),
}

#: Pending kernel categories rendered in Sheet 4 (``Pending_Kernel_Details``).
PENDING_KIND_TO_IMPLEMENT = "[需新开发融合算子]"
PENDING_KIND_TO_OPTIMIZE = "[现成算子深度调优]"
PENDING_KIND_AT_FLOOR = "[已近物理下界 / 无需改动]"

#: Canonical domain-standard Ascend submodule labels (zero "Other").
SUB_EMBED_TAIL = "Embedding / Logits / Spec Verify"
SUB_ATTN_RES = "AttnRes / Residual Norm"
SUB_MLA_PROLOG = "MLA Prolog (Q/KV Low-Rank & RoPE/NoPE)"
SUB_DSA_LI = "DSA Lightning Indexer (LI)"
SUB_LATENT_ATTN = "Latent Attention & DCP"
SUB_GATED_MLA_O = "Gated-MLA O-Proj & TP Comm"
SUB_KDA = "KDA Linear Attention"
SUB_GDN = "GDN Linear Attention"
SUB_STD_ATTN = "Standard GQA / SWA Attention"
SUB_MOE_ROUTER = "MoE Router & Dispatch"
SUB_MOE_ROUTED = "MoE Routed Experts"
SUB_MOE_SHARED = "MoE Shared Experts (MSO Stream 1)"
SUB_DENSE_FFN = "Dense FFN"
SUB_ENGRAM_PLE = "Engram / PLE Memory"
SUB_VISION = "Vision / Multimodal Encoder"
CANONICAL_EXPORT_SUBMODULES = frozenset({
    SUB_EMBED_TAIL, SUB_ATTN_RES, SUB_MLA_PROLOG, SUB_DSA_LI, SUB_LATENT_ATTN,
    SUB_GATED_MLA_O, SUB_KDA, SUB_GDN, SUB_STD_ATTN, SUB_MOE_ROUTER,
    SUB_MOE_ROUTED, SUB_MOE_SHARED, SUB_DENSE_FFN, SUB_ENGRAM_PLE, SUB_VISION,
})

#: Canonical architectural L2 macro-modules for Sheet 1 Block 3.
MACRO_MOD_KDA_GDN = "KDA / GDN Linear Attention"
MACRO_MOD_MLA_PROLOG = "MLA Prolog (Q/KV Low-Rank & Absorb)"
MACRO_MOD_DSA_LI = "DSA / Sparse Indexer (LI)"
MACRO_MOD_LATENT_ATTN = "Latent / Core Attention & DCP"
MACRO_MOD_GATED_O_PROJ = "Gated-MLA / Attention O-Proj"
MACRO_MOD_MOE_ROUTER = "MoE Router & Dispatch/Combine"
MACRO_MOD_MOE_ROUTED = "MoE Routed Experts (GMM1 / Act / GMM2)"
MACRO_MOD_MOE_SHARED = "MoE Shared Experts (MSO Overlapped vs Exposed)"
MACRO_MOD_DENSE_FFN = "Dense FFN"
MACRO_MOD_RESIDUAL_NORM = "Block AttnRes / mHC / RMSNorm"
MACRO_MOD_COLLECTIVES = "Exposed TP/SP/DCP Collectives"
MACRO_MOD_DRAFT_LAYERS = "Draft Layers (DSpark / MTP)"
MACRO_MOD_VERIFY_HEAD = "Verify & LM Head / Embedding"
MACRO_MOD_ENGRAM = "Engram / PLE Memory"
MACRO_MOD_VISION = "Vision / Multimodal Encoder"

#: Canonical L1 parent module groups for Sheet 1 Block 3 two-level hierarchy.
L1_MOD_ATTENTION = "1. Attention (注意力模块合计)"
L1_MOD_MOE_FFN = "2. MoE / FFN (专家与前馈模块合计)"
L1_MOD_RESIDUAL_MEM = "3. Residual / Norm / Memory (残差归一化与记忆模块合计)"
L1_MOD_COLLECTIVES = "4. Unfused Collectives (未掩盖通信合计)"
L1_MOD_SPEC_HEAD = "5. Speculative Draft & LM Head (投机草稿与词表头合计)"

#: Deterministic two-level L1 -> L2 hierarchy ordering for Sheet 1 Block 3.
MACRO_L1_HIERARCHY: tuple[tuple[str, tuple[str, ...]], ...] = (
    (L1_MOD_ATTENTION, (
        MACRO_MOD_KDA_GDN,
        MACRO_MOD_MLA_PROLOG,
        MACRO_MOD_DSA_LI,
        MACRO_MOD_LATENT_ATTN,
        MACRO_MOD_GATED_O_PROJ,
    )),
    (L1_MOD_MOE_FFN, (
        MACRO_MOD_MOE_ROUTER,
        MACRO_MOD_MOE_ROUTED,
        MACRO_MOD_MOE_SHARED,
        MACRO_MOD_DENSE_FFN,
    )),
    (L1_MOD_RESIDUAL_MEM, (
        MACRO_MOD_RESIDUAL_NORM,
        MACRO_MOD_ENGRAM,
        MACRO_MOD_VISION,
    )),
    (L1_MOD_COLLECTIVES, (
        MACRO_MOD_COLLECTIVES,
    )),
    (L1_MOD_SPEC_HEAD, (
        MACRO_MOD_DRAFT_LAYERS,
        MACRO_MOD_VERIFY_HEAD,
    )),
)

#: Display ordering of Sheet 1 Block 3 L2 macro-modules (optional modules appended if present).
MACRO_MODULE_CORE_ORDER: tuple[str, ...] = (
    MACRO_MOD_KDA_GDN, MACRO_MOD_MLA_PROLOG, MACRO_MOD_DSA_LI, MACRO_MOD_LATENT_ATTN,
    MACRO_MOD_GATED_O_PROJ, MACRO_MOD_MOE_ROUTER, MACRO_MOD_MOE_ROUTED,
    MACRO_MOD_MOE_SHARED, MACRO_MOD_DENSE_FFN, MACRO_MOD_RESIDUAL_NORM,
    MACRO_MOD_COLLECTIVES, MACRO_MOD_DRAFT_LAYERS, MACRO_MOD_VERIFY_HEAD,
)
MACRO_MODULE_OPTIONAL_ORDER: tuple[str, ...] = (MACRO_MOD_ENGRAM, MACRO_MOD_VISION)

#: Quantization rule tokens for live Excel Sheet 3 formulas.
QUANT_RULE_FOLLOW_PRESET = "FollowPreset"
QUANT_RULE_PRESET_LINEAR_FP8 = "PresetLinearFP8"
QUANT_RULE_PRESET_LINEAR_W8A8 = "PresetLinearW8A8"
QUANT_RULE_CHECKPOINT_IGNORE = "CheckpointIgnoreBF16"
QUANT_RULE_FIXED_BF16 = "FixedBF16"
QUANT_RULE_FIXED_FP32 = "FixedFP32"

#: Actionable 3-track responsibility identifiers (Config / Kernel / Framework).
TRACK_CONFIG_ENV = "config_and_env"
TRACK_FRAMEWORK = "framework_tasks"
TRACK_KERNEL = "kernel_tasks"
AGENT_BRIEF_SCHEMA = "mindie-sim.agent-brief/1"

#: Deployment mode canonical display labels.
DEPLOYMENT_MODE_LABELS: dict[str, str] = {
    "colocated": "混部 Colocated",
    "pd_disaggregated": "PD 分离 [Disaggregated]",
    "pd_prefill": "PD 仅 Prefill [P-Pool]",
    "pd_decode": "PD 仅 Decode [D-Pool]",
    "pd_unpooled": "PD 分离 [非池化]",
    "pd_pooled": "PD 分离 [池化]",
}

#: Internal pre-W5a merge bridge for untouched W5a memory_ledger/xlsx_memory; not exported in export/__init__.py.
WEIGHT_QUANT_FORMATS: dict[str, dict[str, float | int]] = {
    "BF16": {"bytes": 2.0, "group": 0, "scale": 0, "aux": 0},
    "FP32": {"bytes": 4.0, "group": 0, "scale": 0, "aux": 0},
    "FP8": {"bytes": 1.0, "group": 0, "scale": 0, "aux": 0},
    "W8A8": {"bytes": 1.0, "group": 0, "scale": 0, "aux": INT8_CHANNEL_AUX_BYTES},
    "W4A8": {"bytes": 0.5, "group": 0, "scale": 0, "aux": INT4_CHANNEL_AUX_BYTES},
    "W4A16": {"bytes": 0.5, "group": MXFP_GROUP_SIZE, "scale": 2 * BF16_BYTES, "aux": 0},
    "MXFP8": {"bytes": 1.0, "group": MXFP_GROUP_SIZE, "scale": 1, "aux": 0},
    "MXFP4": {"bytes": 0.5, "group": MXFP_GROUP_SIZE, "scale": 1, "aux": 0},
    "INT8": {"bytes": 1.0, "group": 0, "scale": 0, "aux": INT8_CHANNEL_AUX_BYTES},
    "INT4": {"bytes": 0.5, "group": 0, "scale": 0, "aux": INT4_CHANNEL_AUX_BYTES},
}

SUPPORTED_WEIGHT_QUANTS = ("BF16", "W8A8", "W4A8", "MXFP8", "MXFP4")
SUPPORTED_CACHE_DTYPES = ("BF16", "C8", "FP8", "MXFP8")

COLLECTIVE_FAMILIES = frozenset({
    "allreduce", "allgather", "reducescatter", "reduce_scatter", "alltoall",
    "alltoallv", "mc2", "mc2_transport", "mc2_protocol", "dispatch", "combine",
    "collective", "hccl", "p2p", "tp_allreduce", "engram_ids", "engram_broadcast",
})

BOUND_DISPLAY_LABELS: dict[str, str] = {
    "memory_bound": "HBM Weight/KV BW Bound",
    "cube_bound": "Cube AIC Compute Bound",
    "vector_bound": "Vector AIV Compute Bound",
    "link_bound": "Exposed HCCL Link Bound",
    "host_h2d_bound": "Host-Device H2D/D2H DMA Bound",
    "launch_bound": "Kernel Launch / Latency Bound",
}


@dataclass(frozen=True, slots=True)
class KernelObservationRow:
    """One unfused hardware kernel record parsed from ``msprof`` ``kernel_details.csv``."""

    index: int
    name: str
    op_type: str
    core: str
    start_us: float
    duration_us: float
    stream_id: str = ""
    task_id: str = ""
    input_shapes: str = ""
    input_dtypes: str = ""


@dataclass(frozen=True, slots=True)
class ReconciledKernelGroup:
    """1-to-N binding between one fused ``sim`` operator and ``N`` ``msprof`` kernels."""

    sim_op_id: str
    kernels: tuple[KernelObservationRow, ...]
    measured_sum_us: float | None
    ape_pct: float | None
    within_gate: bool | None


@dataclass(frozen=True, slots=True)
class LayerArchetypeSpec:
    """Canonical model scope + layer archetype + exact full-model repeat count."""

    archetype_id: str
    scope: str
    title: str
    short_label: str
    repeat_count: int
    layer_indices: tuple[int, ...]
    layer_range_text: str
    rep_layer_index: int | None
    single_span_us: float = 0.0


@dataclass(frozen=True, slots=True)
class TraceScheduleEntry:
    """One lightweight entry in the full-model streaming trace replay schedule."""

    archetype_id: str
    scope: str
    label: str
    full_layer_index: int | None


@dataclass(frozen=True, slots=True)
class AscendKernelDescriptor:
    """Human-native Ascend kernel identity, ecosystem backend, readiness & contract."""

    logical_role: str
    ascend_kernel: str
    kernel_backend: str
    kernel_status: str
    source_ref: str
    tensor_contract: str
    needs_new_kernel: bool
    new_kernel_spec: str
    canonical_op_key: str
    is_shipping_abi: bool = False
    abi_entry_id: str = ""
    binding_origin: str = ""


# Keep the directional counters and the modeled total independently on
# the v2 matrix wire, which has no separate field for the modeled total.
MATRIX_HBM_TOTAL_TERM = "HBM_total_bytes"


def matrix_hbm_bytes(row: OperatorMatrixRow) -> int:
    if MATRIX_HBM_TOTAL_TERM in row.formula_terms:
        return int(row.formula_terms[MATRIX_HBM_TOTAL_TERM])
    return row.hbm_read_bytes + row.hbm_write_bytes


@dataclass(frozen=True, slots=True)
class EvaluatedOperatorMatrixRow(OperatorMatrixRow):
    @property
    def hbm_total_bytes(self) -> int:
        return matrix_hbm_bytes(self)


@dataclass(frozen=True, slots=True)
class FabricOperatorCurvePoint:
    """Physics-grounded fabric collective scaling point aligned with ``BenchPlanV2`` fabric cases."""

    case_id: str
    op_type: str
    kernel_name: str
    sku: str
    soc_arch: str
    route: str
    participants: int
    payload_bytes: int
    algo_wire_bytes: int
    nominal_theo_us: float
    predicted_us: float
    measured_p50_us: float | None
    measured_p99_us: float | None
    bound_type: str
    achieved_bw_gb_s: float
    comm_bw_util_pct: float


_TRACE_SUMMARY_US_DECIMALS = 3


@dataclass(frozen=True, slots=True)
class TraceExportSummary:
    """Compact receipt returned after streaming a ``trace_view.json`` file."""

    schema: str
    output_path: str
    model_name: str
    hardware_sku: str
    phase: str
    graph_id: str
    total_events: int
    metadata_events: int
    complete_events: int
    flow_pairs: int
    counter_events: int
    step_span_us: float
    step_l_star_lean_us: float
    bytes_written: int
    replayed_layers: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "output_path": self.output_path,
            "model_name": self.model_name,
            "hardware_sku": self.hardware_sku,
            "phase": self.phase,
            "graph_id": self.graph_id,
            "total_events": self.total_events,
            "metadata_events": self.metadata_events,
            "complete_events": self.complete_events,
            "flow_pairs": self.flow_pairs,
            "counter_events": self.counter_events,
            "step_span_us": round(self.step_span_us, _TRACE_SUMMARY_US_DECIMALS),
            "step_l_star_lean_us": round(self.step_l_star_lean_us, _TRACE_SUMMARY_US_DECIMALS),
            "bytes_written": self.bytes_written,
            "replayed_layers": self.replayed_layers,
        }


@dataclass(frozen=True, slots=True)
class OccurrenceBound:
    l_star_us: float
    gap_us: float
    gap_ratio: float | None
    dominant_bound: str
    bound_display: str


@dataclass(frozen=True, slots=True)
class OperatorExportRow:
    """Complete physical, timing, Ascend kernel identity, and Lean ``L*`` row per op."""

    ordinal: int
    occurrence: OpOccurrence
    op_id: str
    layer: int | None
    layer_label: str
    submodule: str
    family: str
    recipe: str
    implementation: str
    stream: str
    stream_index: int
    task_type: str
    shape: tuple[int, ...]
    dtype: str
    predecessors: tuple[OpOccurrence, ...]
    start_us: float
    end_us: float
    dur_us: float
    flops: float
    vector_ops: float
    hbm_read_bytes: float
    hbm_write_bytes: float
    hbm_total_bytes: float
    mte2_bytes: float
    mte3_bytes: float
    fixpipe_bytes: float
    link_bytes: float
    l2_hit_pct: float
    dominant_bound: str
    l_star_lean_us: float
    gap_us: float
    gap_ratio: float | None
    gap_radar_rank: int
    roofline_efficiency: float | None
    absorbed_source_ops: tuple[str, ...]
    measured_kernels: tuple[KernelObservationRow, ...] = ()
    measured_sum_us: float | None = None
    ape_pct: float | None = None
    archetype_id: str = ""
    archetype_title: str = ""
    model_scope: str = "target"
    repeat_count: int = 1
    logical_role: str = ""
    ascend_kernel: str = ""
    kernel_backend: str = ""
    kernel_status: str = ""
    source_ref: str = ""
    tensor_contract: str = ""
    is_overlapped: bool = False
    exposed_dur_us: float = 0.0
    cube_peak_flops_per_s: float = 0.0
    bound_display: str = ""
    needs_new_kernel: bool = False
    new_kernel_spec: str = ""
    canonical_op_key: str = ""
    masked_by: str = ""
    opt_pillar: str = ""
    opt_attainment_pct: float | None = None
    config_howto: str = ""
    kernel_action: str = ""
    framework_action: str = ""
    semantic_atoms: tuple[str, ...] = ()
    comm_domain_tag: str = ""
    binding_state: str = ""
    is_shipping_abi: bool = False
    stream_core_budget: str = ""
    formula_eval: Any = None
    dur_ns: int = 0
    exposed_ns: int = 0
    l_star_ns: int = 0
    kernel_binding: KernelBinding | None = None
    precision_abi: TensorPrecisionABI | None = None
    op_spec: OpSpec | None = field(default=None, repr=False, compare=False)
    h2d_bytes: float = 0.0
    d2h_bytes: float = 0.0
    host_node_id: int = 0
    host_root_complex_id: str = ""
    h2d_service_bw_gbps: float | None = None
    h2d_physical_ceiling_gbps: float | None = None
    h2d_rate_source: str = ""


@dataclass(frozen=True, slots=True)
class AlignedComparisonRow:
    """Aligned Before <-> After operator group (1->1, N->1 fusion, M->N, staggered 1->0 / 0->1)."""

    archetype_id: str
    archetype_title: str
    repeat_count: int
    submodule: str
    before_ops: tuple[OperatorExportRow, ...]
    after_ops: tuple[OperatorExportRow, ...]
    relation: str
    action_note: str
    added_glue_note: str = ""
    before_repeat_count: int | None = None
    after_repeat_count: int | None = None

    @property
    def effective_before_repeat(self) -> int:
        raw = self.before_repeat_count if self.before_repeat_count is not None else self.repeat_count
        return max(1, int(raw)) if self.before_ops else 0

    @property
    def effective_after_repeat(self) -> int:
        raw = self.after_repeat_count if self.after_repeat_count is not None else self.repeat_count
        return max(1, int(raw)) if self.after_ops else 0


@dataclass(frozen=True, slots=True)
class MacroModuleRow:
    """Whole-network raw, masked, and exposed duration & share % by L1/L2 module."""

    module_name: str
    layer_calls_label: str
    layer_count: int
    before_ms: float
    before_share_pct: float
    after_ms: float
    after_share_pct: float
    saved_ms: float
    lstar_ms: float
    dominant_bound: str
    raw_before_ms: float = 0.0
    raw_after_ms: float = 0.0
    l1_group: str = ""
    masked_before_ms: float = 0.0
    masked_after_ms: float = 0.0
    masking_note: str = ""
    before_us_per_tok_die: float = 0.0
    after_us_per_tok_die: float = 0.0
    saved_us_per_tok_die: float = 0.0


@dataclass(frozen=True, slots=True)
class ActionRoadmapRow:
    """One concrete actionable task in Sheet 1 Block 4 & ``agent_brief.json``."""

    track: str
    track_label: str
    title: str
    expected_gain_ms: float | None
    action_detail: str
    cross_ref: str = ""
    before_value: str = ""
    after_value: str = ""


@dataclass(frozen=True, slots=True)
class NewKernelBacklogItem:
    """Pre-filled hardware/contract spec + 3-track actionable guidance for a pending kernel."""

    priority: int
    kernel_key: str
    target_kernel: str
    suggested_backend: str
    status: str
    replaces_chain: str
    source_refs: str
    archetype_summary: str
    total_calls_per_step: int
    expected_gain_ms: float
    tensor_contract: str
    microarch_target: str
    default_design_slot: str
    default_acceptance_slot: str
    category: str = PENDING_KIND_TO_IMPLEMENT
    logical_role: str = ""
    submodule: str = ""
    before_bound: str = ""
    after_bound: str = ""
    before_model_ms: float = 0.0
    after_model_ms: float = 0.0
    lstar_model_ms: float = 0.0
    gap_vs_lstar_ms: float = 0.0
    card_id: str = ""
    config_howto: str = ""
    kernel_action: str = ""
    framework_action: str = ""
    before_attainment_pct: float = 0.0
    target_attainment_pct: float = 0.0
    opt_pillar: str = ""
    before_us_per_tok_die: float = 0.0
    after_us_per_tok_die: float = 0.0
    saved_us_per_tok_die: float = 0.0
    math_formula: str = ""
    sram_residency_summary: str = ""
    binding_state: str = ""
    source_row_indices: tuple[int, ...] = ()
    core_budget: str = ""
    attributable_gain_ms: float | None = None
    attributable_gain_us_per_tok_die: float | None = None
    is_prerequisite: bool = False
    formula_summary: str = ""


#: Canonical alias used by Sheet 4 (``Pending_Kernel_Details``).
PendingKernelItem = NewKernelBacklogItem


@dataclass(frozen=True, slots=True)
class GapRadarRow:
    """Ranked Physical-Limit Gap Radar entry ordered by model-scaled ``T_pred - L*``."""

    rank: int
    layer_label: str
    submodule: str
    op_id: str
    family: str
    implementation: str
    dominant_bound: str
    l_star_lean_us: float
    pred_us: float
    gap_us: float
    gap_ratio: float | None
    share_of_step_pct: float
    repeat_count: int = 1
    logical_role: str = ""
    kernel_status: str = ""


@dataclass(frozen=True, slots=True)
class ReconciliationSummary:
    """Summary of 1-to-N reconciliation between ``sim`` ops and ``msprof`` kernels."""

    source_label: str
    total_sim_ops: int
    matched_sim_ops: int
    total_kernels: int
    matched_kernels: int
    unmatched_kernels: tuple[KernelObservationRow, ...]
    matched_sim_sum_us: float
    matched_measured_sum_us: float
    unmatched_measured_us: float
    median_ape_pct: float | None
    p90_ape_pct: float | None
    within_gate_count: int
    within_gate_pct: float | None


@dataclass(frozen=True, slots=True)
class ExportBundle:
    """Single O(Unique Archetypes) source of truth for XLSX and streaming Trace exports."""

    schema: str
    model_name: str
    hardware_sku: str
    phase: str
    scope: str
    graph_id: str
    tokens_per_seq: int
    context_tokens: int
    sequences: int
    step_span_us: float
    operator_sum_us: float
    step_l_star_lean_us: float
    step_certificate_valid: bool
    step_tight_resources: tuple[str, ...]
    throughput_tokens_per_s: float
    throughput_per_die_tokens_per_s: float
    network_cube_mfu: float
    network_vec_mfu: float
    network_mbu: float
    network_link_util: float
    network_roofline_efficiency: float
    exposed_breakdown_us: Mapping[str, float]
    bottleneck_mix: Mapping[str, Mapping[str, float]]
    hardware_peaks: Mapping[str, float]
    operators: tuple[OperatorExportRow, ...]
    pipelines: tuple[FusedPipelineDescriptor, ...]
    gap_radar: tuple[GapRadarRow, ...]
    memory_ledger: MemoryCalculatorLedger
    reconciliation: ReconciliationSummary | None = None
    archetypes: tuple[LayerArchetypeSpec, ...] = ()
    full_trace_schedule: tuple[TraceScheduleEntry, ...] = ()
    total_target_layers: int = 0
    total_draft_layers: int = 0
    graph_capture_mode: str = "full"
    feature_track: str = ""
    hardware_die_summary: str = ""
    topology_preset: str = ""
    deployment_mode: str = ""
    prompt_tokens: int = DEFAULT_SCENARIO_PROMPT_TOKENS
    output_tokens: int = DEFAULT_SCENARIO_OUTPUT_TOKENS
    tpot_slo_ms: float | None = None
    ttft_slo_ms: float | None = None
    spec_method: str = ""
    spec_proposals: int = 0
    avg_accepted_tokens: float = 1.0
    sequence_parallel: bool = False
    target_envelope_applied: bool = False
    parallelism_codesign_note: str = ""
    n_tok_per_die: float = 1.0
    us_per_tok_die: float = 0.0
    sla_regime: str = "SLA_LATENCY_BOUND"
    sla_slack_ms: float = 0.0
    semantic_audit_triggers: tuple[Any, ...] = ()
    macro_wall_trigger: Any = None
    rewrite_plan_sha256: str = ""
    rewrite_verification_passed: bool = False
    recommended_checkpoint: Mapping[str, Any] | None = None
    va_serving_rules_summary: Mapping[str, Any] | None = None
    analysis_mode: str = MODE_SIMULATION
    binding_state: str = ""
    has_unbound_formula_ops: bool = False
    handoff_tpot_ms: float = 0.0
    cluster_concurrency: int = 0
    deployment_total_dies: int = 0
    pd_pool_summary: Mapping[str, Any] | None = None
    calibration_basis: Mapping[str, Any] | None = None
    applied_edit_receipts: tuple[dict[str, Any], ...] = ()
    effective_config: dict[str, Any] = field(default_factory=dict)
    serve_script_supplied: bool = False
    per_layer_timings: Mapping[tuple[str, int], Mapping[str, Any]] = field(default_factory=dict)
    co_design_opportunities: tuple[Any, ...] = ()
    stage_waterfall: tuple[dict[str, Any], ...] = ()
    step_span_ns: int = 0
    idle_or_wait_ns: int = 0
    step_l_star_ns: int = 0
    case_digest: str = ""
    execution_key_sha256: str = ""
    engine_step_receipt: Any = None
    reverted_to_native_baseline: bool = False
    host_launch_us: float = 0.0
    graph_launch_us: float = 0.0
    h2d_startup_us: float = 0.0
    dual_track_bounds: DualTrackBoundSummary | None = None


@dataclass(frozen=True, slots=True)
class ComparisonRequest:
    """Role-tagged comparison polarity contract locking Before vs After roles."""

    before_case_digest: str
    after_case_digest: str
    before_execution_key: str = ""
    after_execution_key: str = ""
    before_plan_sha256: str = ""
    after_plan_sha256: str = ""
    comparison_policy: str = "monotonic_optimization"
    require_model_scope: bool = True


NS_FLOAT_CONSISTENCY_ABS_NS = 1.0
NS_FLOAT_CONSISTENCY_REL_TOL = 1e-6


def _ns_consistent(stored_ns: int, expected_ns_float: float) -> bool:
    if stored_ns <= 0:
        return False
    tol = max(NS_FLOAT_CONSISTENCY_ABS_NS, NS_FLOAT_CONSISTENCY_REL_TOL * float(stored_ns))
    return abs(float(stored_ns) - expected_ns_float) <= tol


def op_dur_int_ns(op: OperatorExportRow, repeat_count: int) -> int:
    """Resolve exact integer-ns total duration for ``op`` over ``repeat_count`` calls."""
    rep = max(1, int(repeat_count))
    expected = float(op.dur_us) * float(rep) * float(NS_PER_US)
    stored = int(op.dur_ns or 0)
    if int(op.repeat_count) == rep and _ns_consistent(stored, expected):
        return stored
    return max(0, int(round(expected)))


def op_exposed_int_ns(op: OperatorExportRow, repeat_count: int) -> int:
    """Resolve exact integer-ns exposed duration for ``op`` over ``repeat_count`` calls."""
    if op.is_overlapped:
        return 0
    rep = max(1, int(repeat_count))
    expected = float(op.exposed_dur_us) * float(rep) * float(NS_PER_US)
    stored = int(op.exposed_ns or 0)
    if int(op.repeat_count) == rep and _ns_consistent(stored, expected):
        return stored
    return max(0, int(round(expected)))


def op_lstar_int_ns(op: OperatorExportRow, repeat_count: int) -> int:
    """Resolve exact integer-ns L* lower bound for ``op`` over ``repeat_count`` calls."""
    if op.is_overlapped:
        return 0
    rep = max(1, int(repeat_count))
    expected = float(op.l_star_lean_us) * float(rep) * float(NS_PER_US)
    stored = int(op.l_star_ns or 0)
    if int(op.repeat_count) == rep and _ns_consistent(stored, expected):
        return stored
    return max(0, int(round(expected)))


def bundle_step_int_ns(bundle: ExportBundle) -> int:
    """Resolve exact integer-ns step span for ``bundle``."""
    expected = float(bundle.step_span_us) * float(NS_PER_US)
    stored = int(bundle.step_span_ns or 0)
    if _ns_consistent(stored, expected):
        return stored
    return max(0, int(round(expected)))

DEPTH_VARY_REL_THRESHOLD = 0.01


def _is_attnres_op(op_id: str, family: str = "") -> bool:
    low = f"{op_id} {family}".lower()
    return any(tok in low for tok in ("attn_res", "attnres", "self_attention_res", "mlp_res"))


def format_attnres_depth_note(
    op_id: str,
    layer_indices: Sequence[int],
    durs_us: Sequence[float],
    block_size: int,
    *,
    total_target_layers: int = 0,
    family: str = "",
) -> str:
    """Format exact physical layer depth & ``valid_blocks`` progression note."""
    low = str(op_id or "").lower()
    is_attnres = _is_attnres_op(low, family)
    if is_attnres and block_size > 0 and low.startswith("final."):
        n_layers = int(total_target_layers) or (max(layer_indices, default=0) + 1)
        v_final = (n_layers + int(block_size) - 1) // int(block_size)
        return f"final={n_layers}，valid_blocks={v_final}，Repeats=1"
    if not layer_indices or not durs_us:
        return ""
    pairs = sorted(zip(layer_indices, durs_us, strict=False), key=lambda kv: kv[0])
    first_l, first_d = int(pairs[0][0]), float(pairs[0][1])
    last_l, last_d = int(pairs[-1][0]), float(pairs[-1][1])
    if is_attnres and block_size > 0:
        bs = int(block_size)
        if "mlp" in low or "ffn" in low:
            v_min = (first_l // bs) + 1
            v_max = (last_l // bs) + 1
        else:
            v_min = (first_l + bs - 1) // bs
            v_max = (last_l + bs - 1) // bs
        return (
            f"L{first_l} -> L{last_l}，随层深 valid_blocks={v_min}..{v_max} 递增: "
            f"{first_d:.2f} us -> {last_d:.2f} us"
        )
    min_d, max_d = min(durs_us), max(durs_us)
    if min_d > 0.0 and (max_d - min_d) / min_d > DEPTH_VARY_REL_THRESHOLD:
        return f"L{first_l} -> L{last_l}，随层深递增: {first_d:.2f} us -> {last_d:.2f} us"
    return ""


@dataclass(frozen=True, slots=True)
class OccurrenceWork:
    """First-order work and service fields from an evaluated occurrence."""

    occurrence: OpOccurrence
    flops: float
    hbm_bytes: float
    link_payload_bytes: float
    work_bytes: int | None
    issued_cube_ops: float | None
    issued_vector_ops: float | None
    t_compute_us: float | None
    t_memory_us: float | None
    t_comm_us: float | None
    t_launch_us: float | None
    predicted_duration_us: float
    exposed_us: float
    hidden_us: float


@dataclass(frozen=True, slots=True)
class OriginReceipt:
    """Evaluated graph facts and the corresponding SDK report rows."""

    evaluation: EvaluationReceipt | None
    bundle: ExportBundle
    resident_memory: ResidentMemoryReceipt | None
    occurrence_work: tuple[OccurrenceWork, ...]
    workbook: XlsxProjection | None = None
    trace: TraceProjection | None = None


@dataclass(frozen=True, slots=True)
class XlsxExportSummary:
    """Compact receipt returned after writing an ``.xlsx`` workbook."""

    schema: str
    output_path: str
    model_name: str
    hardware_sku: str
    phase: str
    graph_id: str
    sheets: tuple[str, ...]
    merge_cell_counts: Mapping[str, int]
    operator_rows: int
    weight_rows: int
    has_comparison: bool
    has_measured: bool
    bytes_written: int
    new_kernel_backlog_count: int = 0
    to_optimize_kernel_count: int = 0
    agent_brief_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = {
            "schema": self.schema,
            "output_path": self.output_path,
            "model_name": self.model_name,
            "hardware_sku": self.hardware_sku,
            "phase": self.phase,
            "graph_id": self.graph_id,
            "sheets": list(self.sheets),
            "merge_cell_counts": dict(self.merge_cell_counts),
            "operator_rows": self.operator_rows,
            "weight_rows": self.weight_rows,
            "has_comparison": self.has_comparison,
            "has_measured": self.has_measured,
            "bytes_written": self.bytes_written,
            "new_kernel_backlog_count": self.new_kernel_backlog_count,
            "to_optimize_kernel_count": self.to_optimize_kernel_count,
        }
        if self.agent_brief_path:
            out["agent_brief_path"] = self.agent_brief_path
        return out


CONSERVATION_EPS_MS = 1e-6
