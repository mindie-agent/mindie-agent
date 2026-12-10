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
from typing import Literal, Protocol

from mindie_agent.contracts.abi_invocation import AbiInvocationSpec
from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.contracts.ir.spine import EvaluationReceipt
from mindie_agent.contracts.ir.types import Phase
from mindie_agent.sim.ir.cache_abi import CacheStateABI
from mindie_agent.sim.ir.ceiling_ir import (
    DualBoundCertificate,
    FiveLevelLadderMetrics,
    StepBoundChainWitness,
)
from mindie_agent.sim.ir.feature_plan import FeatureExecutionReceipt
from mindie_agent.sim.ir.linear_sharding import TensorShardingSpec
from mindie_agent.sim.ir.origin_receipt import (
    AccuracyGateVerdict,
    LayerOccurrenceDelta,
    NonKernelRecordLedger,
    ObsWallTiming,
    PerDieSummaryMetrics,
    RepresentativeDetailRef,
    StepCaptureSummary,
    StepStreamSyncEdge,
)
from mindie_agent.sim.ir.pipeline_schedule import (
    KernelDesignCard,
    KernelMicroarchTelemetry,
    KernelPipelineSchedule,
)
from mindie_agent.sim.ir.sla_ramp import SlaMetric, SlaRampSeries, SolveCoverageReceipt
from mindie_agent.sim.ir.subgraph_conservation import SubgraphConservationReceipt
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Metric, Slot
from mindie_agent.sim.ir.workload_distribution import (
    FeatureProductionViability,
    VariableLengthTaxReceipt,
    WorkloadDistributionSpec,
)
from mindie_agent.sim.schema.bench_matrix import BenchJson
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
from mindie_agent.sim.schema.export_format import ArtifactDescriptor, ns_to_us_exact
from mindie_agent.sim.schema.json_wire import WireEncoder
from mindie_agent.sim.schema.memory import MemoryCalculatorLedger, ResidentMemoryReceipt
from mindie_agent.sim.schema.operators import KernelBinding, OpSpec, TensorPrecisionABI
from mindie_agent.sim.schema.scenario import (
    CoDesignOpportunity,
    DualTrackBoundSummary,
    MacroWallTrigger,
)
from mindie_agent.sim.schema.step import EngineStepReceipt, FusedPipelineDescriptor, OpOccurrence


class WorkbookParts(Protocol):
    @property
    def entries(self) -> tuple[tuple[str, str], ...]: ...

    def save(self, output_path: str | Path) -> int: ...


@dataclass(frozen=True, slots=True)
class TraceProjection:
    chunks: tuple[bytes, ...]
    summary: TraceExportSummary
    ledger_sha256: str = ""


@dataclass(frozen=True, slots=True)
class XlsxProjection:
    workbook: Slot[WorkbookParts]
    summary: XlsxExportSummary
    agent_brief: Slot[bytes]
    workbook_zh: Slot[WorkbookParts] = EMPTY_SLOT
    ledger_sha256: str = ""



#: Export bundle schema version and binary/decimal unit divisors.
EXPORT_BUNDLE_SCHEMA = "mindie-sim.export-bundle/2"
EXPORT_BUNDLE_V3_SCHEMA = "mindie-sim.export-bundle/3"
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
# Cover capture, both L2 strategies, and the L3–L5 compositions with room for graph rewrites.
DEFAULT_EXPORT_TARGET_TRIALS = 8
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
KERNEL_STATUS_EXISTING = "Existing CANN/HCCL"
KERNEL_STATUS_AT_FLOOR = "Existing / At Physical Floor"
KERNEL_STATUS_FRAMEWORK = "Framework Enablement"
KERNEL_STATUS_NEW_OP = "[New Kernel Required]"
KERNEL_STATUS_EXTEND_ABI = "[Kernel ABI Extension Required]"
KERNEL_STATUS_EXTEND_TILING = "[Tiling Extension Required]"
KERNEL_STATUS_NEW_OR_EXTEND = "[New Kernel or Extension Required]"
#: Normalized mapping from core ``structure.py`` ``readiness`` tokens.
STRUCTURE_READINESS_MAP: dict[str, tuple[str, bool]] = {
    "existing": (KERNEL_STATUS_EXISTING, False),
    "framework_enable": (KERNEL_STATUS_FRAMEWORK, False),
    "new_kernel_required": (KERNEL_STATUS_NEW_OP, True),
    "extend_tiling": (KERNEL_STATUS_EXTEND_TILING, True),
    "new_or_extend": (KERNEL_STATUS_NEW_OR_EXTEND, True),
}

#: Pending kernel categories rendered in Sheet 4 (``Pending_Kernel_Details``).
PENDING_KIND_TO_OPTIMIZE = "[现成算子深度调优]"
PENDING_KIND_AT_FLOOR = "[已近物理下界 / 无需改动]"

#: Canonical domain-standard Ascend submodule labels (zero "Other").
SUB_EMBED_TAIL = "Embedding / Logits / Spec Verify"
SUB_ATTN_RES = "AttnRes / Residual Norm"
SUB_MLA_PROLOG = "MLA Prolog (Q/KV Low-Rank & RoPE/NoPE)"
SUB_DSA_LI = "DSA Lightning Indexer (LI)"
SUB_LATENT_ATTN = "Latent Attention & DCP"
SUB_GATED_MLA_O = "MLA / DSA O-Proj, Gate & TP Comm"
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
MACRO_MOD_GATED_O_PROJ = "MLA / DSA O-Proj & Output Gate"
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
    "colocated": "Colocated",
    "pd_disaggregated": "PD Disaggregated",
    "pd_prefill": "PD Prefill Only",
    "pd_decode": "PD Decode Only",
    "pd_unpooled": "PD Disaggregated (Unpooled)",
    "pd_pooled": "PD Disaggregated (Pooled)",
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

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "index": encode(self.index),
            "name": encode(self.name),
            "op_type": encode(self.op_type),
            "core": encode(self.core),
            "start_us": encode(self.start_us),
            "duration_us": encode(self.duration_us),
            "stream_id": encode(self.stream_id),
            "task_id": encode(self.task_id),
            "input_shapes": encode(self.input_shapes),
            "input_dtypes": encode(self.input_dtypes),
        }


@dataclass(frozen=True, slots=True)
class ReconciledKernelGroup:
    """1-to-N binding between one fused ``sim`` operator and ``N`` ``msprof`` kernels."""

    sim_op_id: str
    kernels: tuple[KernelObservationRow, ...]
    measured_sum_us: Slot[float]
    ape_pct: Slot[float]
    within_gate: Slot[bool]

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "sim_op_id": encode(self.sim_op_id),
            "kernels": encode(self.kernels),
            "measured_sum_us": encode(self.measured_sum_us),
            "ape_pct": encode(self.ape_pct),
            "within_gate": encode(self.within_gate),
        }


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
    rep_layer_index: Slot[int]
    single_span_us: float = 0.0

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "archetype_id": encode(self.archetype_id),
            "scope": encode(self.scope),
            "title": encode(self.title),
            "short_label": encode(self.short_label),
            "repeat_count": encode(self.repeat_count),
            "layer_indices": encode(self.layer_indices),
            "layer_range_text": encode(self.layer_range_text),
            "rep_layer_index": encode(self.rep_layer_index),
            "single_span_us": encode(self.single_span_us),
        }


@dataclass(frozen=True, slots=True)
class TraceScheduleEntry:
    """One lightweight entry in the full-model streaming trace replay schedule."""

    archetype_id: str
    scope: str
    label: str
    full_layer_index: Slot[int]

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "archetype_id": encode(self.archetype_id),
            "scope": encode(self.scope),
            "label": encode(self.label),
            "full_layer_index": encode(self.full_layer_index),
        }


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


class MatrixHbmCounters(Protocol):
    @property
    def formula_terms(self) -> Mapping[str, BenchJson]: ...

    @property
    def hbm_read_bytes(self) -> int: ...

    @property
    def hbm_write_bytes(self) -> int: ...


def matrix_hbm_bytes(row: MatrixHbmCounters) -> int:
    if MATRIX_HBM_TOTAL_TERM in row.formula_terms:
        total = row.formula_terms[MATRIX_HBM_TOTAL_TERM]
        if not isinstance(total, (str, int, float)):
            raise ModelingError("matrix_hbm_total_invalid")
        return int(total)
    return row.hbm_read_bytes + row.hbm_write_bytes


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
    measured_p50_us: Metric[float]
    measured_p99_us: Metric[float]
    bound_type: str
    achieved_bw_gb_s: float
    comm_bw_util_pct: float

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "case_id": encode(self.case_id),
            "op_type": encode(self.op_type),
            "kernel_name": encode(self.kernel_name),
            "sku": encode(self.sku),
            "soc_arch": encode(self.soc_arch),
            "route": encode(self.route),
            "participants": encode(self.participants),
            "payload_bytes": encode(self.payload_bytes),
            "algo_wire_bytes": encode(self.algo_wire_bytes),
            "nominal_theo_us": encode(self.nominal_theo_us),
            "predicted_us": encode(self.predicted_us),
            "measured_p50_us": encode(self.measured_p50_us),
            "measured_p99_us": encode(self.measured_p99_us),
            "bound_type": encode(self.bound_type),
            "achieved_bw_gb_s": encode(self.achieved_bw_gb_s),
            "comm_bw_util_pct": encode(self.comm_bw_util_pct),
        }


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

    def to_dict(self) -> JsonObject:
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
    gap_ratio: Metric[float]
    dominant_bound: str
    bound_display: str

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "l_star_us": encode(self.l_star_us),
            "gap_us": encode(self.gap_us),
            "gap_ratio": encode(self.gap_ratio),
            "dominant_bound": encode(self.dominant_bound),
            "bound_display": encode(self.bound_display),
        }


@dataclass(frozen=True, slots=True)
class FormulaEvaluationReceipt:
    """Formula and SRAM evidence carried by an evaluated operator report."""

    composed_equations: tuple[str, ...] = ()
    projected_us: Metric[float] = Metric.unobserved()
    after_pre_edit_exposed_us: Metric[float] = Metric.unobserved()
    ub_peak_bytes: Slot[int] = EMPTY_SLOT
    ub_budget_bytes: Slot[int] = EMPTY_SLOT
    l1_peak_bytes: Slot[int] = EMPTY_SLOT
    l1_budget_bytes: Slot[int] = EMPTY_SLOT
    l0_peak_bytes: Slot[int] = EMPTY_SLOT
    l0_budget_bytes: Slot[int] = EMPTY_SLOT
    sram_verified: Slot[bool] = EMPTY_SLOT
    dominant_pipe: str = ""
    tier: Slot[str] = EMPTY_SLOT
    engineering_cost_tier: Slot[str] = EMPTY_SLOT

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        out: JsonObject = {}
        if self.composed_equations:
            out["composed_equations"] = encode(self.composed_equations)
        if self.dominant_pipe:
            out["dominant_pipe"] = self.dominant_pipe
        for key, sample in (
            ("projected_us", self.projected_us),
            ("after_pre_edit_exposed_us", self.after_pre_edit_exposed_us),
        ):
            if sample.status == "present":
                out[key] = sample.value
        for key, slot in (
            ("ub_peak_bytes", self.ub_peak_bytes), ("ub_budget_bytes", self.ub_budget_bytes),
            ("l1_peak_bytes", self.l1_peak_bytes), ("l1_budget_bytes", self.l1_budget_bytes),
            ("l0_peak_bytes", self.l0_peak_bytes), ("l0_budget_bytes", self.l0_budget_bytes),
            ("sram_verified", self.sram_verified), ("tier", self.tier),
            ("engineering_cost_tier", self.engineering_cost_tier),
        ):
            if slot.present:
                out[key] = slot.value
        return out


@dataclass(frozen=True, slots=True)
class OperatorExportRow:
    """Complete physical, timing, Ascend kernel identity, and Lean ``L*`` row per op."""

    ordinal: int
    occurrence: OpOccurrence
    op_id: str
    layer: Slot[int]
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
    gap_ratio: Metric[float]
    gap_radar_rank: int
    roofline_efficiency: Metric[float]
    absorbed_source_ops: tuple[str, ...]
    measured_kernels: tuple[KernelObservationRow, ...] = ()
    measured_sum_us: Metric[float] = Metric.unobserved()
    ape_pct: Metric[float] = Metric.unobserved()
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
    opt_attainment_pct: Metric[float] = Metric.unobserved()
    config_howto: str = ""
    kernel_action: str = ""
    framework_action: str = ""
    semantic_atoms: tuple[str, ...] = ()
    comm_domain_tag: str = ""
    binding_state: str = ""
    is_shipping_abi: bool = False
    stream_core_budget: str = ""
    formula_eval: Slot[FormulaEvaluationReceipt] = EMPTY_SLOT
    dur_ns: int = 0
    exposed_ns: int = 0
    l_star_ns: int = 0
    kernel_binding: Slot[KernelBinding] = EMPTY_SLOT
    precision_abi: Slot[TensorPrecisionABI] = EMPTY_SLOT
    op_spec: Slot[OpSpec] = field(default=EMPTY_SLOT, repr=False)
    h2d_bytes: float = 0.0
    d2h_bytes: float = 0.0
    host_node_id: int = 0
    host_root_complex_id: str = ""
    h2d_service_bw_gbps: Metric[float] = Metric.unobserved()
    h2d_physical_ceiling_gbps: Metric[float] = Metric.unobserved()
    h2d_rate_source: str = ""
    subgraph_region: str = ""
    trigger_hook_id: str = ""
    capture_mode: str = ""
    capture_segment_id: str = ""
    stream_domain: str = ""
    core_type: str = ""
    abi_invocation: Slot[AbiInvocationSpec] = EMPTY_SLOT
    abi_call_signature: str = ""
    abi_signature_digest: str = ""
    microarch: Slot[KernelMicroarchTelemetry] = EMPTY_SLOT
    pipeline_schedule: Slot[KernelPipelineSchedule] = EMPTY_SLOT
    host_submit_ns: int = 0
    descriptor_issue_ns: int = 0
    mfu_pct: Metric[float] = Metric.unobserved()
    vec_mfu_pct: Metric[float] = Metric.unobserved()
    mbu_pct: Metric[float] = Metric.unobserved()
    read_mbu_pct: Metric[float] = Metric.unobserved()
    write_mbu_pct: Metric[float] = Metric.unobserved()
    link_util_pct: Metric[float] = Metric.unobserved()
    host_dma_util_pct: Metric[float] = Metric.unobserved()
    us_per_tok_die: Metric[float] = Metric.unobserved()
    pmu_source: Literal["simulated_model", "observed_msprof"] = "simulated_model"
    sim_aic_mac_ratio: Metric[float] = Metric.unobserved()
    sim_aic_mte1_ratio: Metric[float] = Metric.unobserved()
    sim_aic_mte2_active_ratio: Metric[float] = Metric.unobserved()
    sim_aic_mte2_stall_ratio: Metric[float] = Metric.unobserved()
    sim_aic_fixpipe_ratio: Metric[float] = Metric.unobserved()
    sim_aic_scalar_ratio: Metric[float] = Metric.unobserved()
    sim_aiv_vec_ratio: Metric[float] = Metric.unobserved()
    sim_aiv_mte2_active_ratio: Metric[float] = Metric.unobserved()
    sim_aiv_mte2_stall_ratio: Metric[float] = Metric.unobserved()
    sim_aiv_mte3_ratio: Metric[float] = Metric.unobserved()
    flag_wait_ratio: Metric[float] = Metric.unobserved()
    cv_sync_wait_ratio: Metric[float] = Metric.unobserved()
    obs_msprof_pmu: Metric[Mapping[str, float]] = Metric.unobserved()
    start_ns: int = 0
    end_ns: int = 0
    host_bubble_ns: int = 0

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "ordinal": encode(self.ordinal),
            "occurrence": encode(self.occurrence),
            "op_id": encode(self.op_id),
            "layer": encode(self.layer),
            "layer_label": encode(self.layer_label),
            "submodule": encode(self.submodule),
            "family": encode(self.family),
            "recipe": encode(self.recipe),
            "implementation": encode(self.implementation),
            "stream": encode(self.stream),
            "stream_index": encode(self.stream_index),
            "task_type": encode(self.task_type),
            "shape": encode(self.shape),
            "dtype": encode(self.dtype),
            "predecessors": encode(self.predecessors),
            "start_us": encode(self.start_us),
            "end_us": encode(self.end_us),
            "dur_us": encode(self.dur_us),
            "flops": encode(self.flops),
            "vector_ops": encode(self.vector_ops),
            "hbm_read_bytes": encode(self.hbm_read_bytes),
            "hbm_write_bytes": encode(self.hbm_write_bytes),
            "hbm_total_bytes": encode(self.hbm_total_bytes),
            "mte2_bytes": encode(self.mte2_bytes),
            "mte3_bytes": encode(self.mte3_bytes),
            "fixpipe_bytes": encode(self.fixpipe_bytes),
            "link_bytes": encode(self.link_bytes),
            "l2_hit_pct": encode(self.l2_hit_pct),
            "dominant_bound": encode(self.dominant_bound),
            "l_star_lean_us": encode(self.l_star_lean_us),
            "gap_us": encode(self.gap_us),
            "gap_ratio": encode(self.gap_ratio),
            "gap_radar_rank": encode(self.gap_radar_rank),
            "roofline_efficiency": encode(self.roofline_efficiency),
            "absorbed_source_ops": encode(self.absorbed_source_ops),
            "measured_kernels": encode(self.measured_kernels),
            "measured_sum_us": encode(self.measured_sum_us),
            "ape_pct": encode(self.ape_pct),
            "archetype_id": encode(self.archetype_id),
            "archetype_title": encode(self.archetype_title),
            "model_scope": encode(self.model_scope),
            "repeat_count": encode(self.repeat_count),
            "logical_role": encode(self.logical_role),
            "ascend_kernel": encode(self.ascend_kernel),
            "kernel_backend": encode(self.kernel_backend),
            "kernel_status": encode(self.kernel_status),
            "source_ref": encode(self.source_ref),
            "tensor_contract": encode(self.tensor_contract),
            "is_overlapped": encode(self.is_overlapped),
            "exposed_dur_us": encode(self.exposed_dur_us),
            "cube_peak_flops_per_s": encode(self.cube_peak_flops_per_s),
            "bound_display": encode(self.bound_display),
            "needs_new_kernel": encode(self.needs_new_kernel),
            "new_kernel_spec": encode(self.new_kernel_spec),
            "canonical_op_key": encode(self.canonical_op_key),
            "masked_by": encode(self.masked_by),
            "opt_pillar": encode(self.opt_pillar),
            "opt_attainment_pct": encode(self.opt_attainment_pct),
            "config_howto": encode(self.config_howto),
            "kernel_action": encode(self.kernel_action),
            "framework_action": encode(self.framework_action),
            "semantic_atoms": encode(self.semantic_atoms),
            "comm_domain_tag": encode(self.comm_domain_tag),
            "binding_state": encode(self.binding_state),
            "is_shipping_abi": encode(self.is_shipping_abi),
            "stream_core_budget": encode(self.stream_core_budget),
            "formula_eval": encode(self.formula_eval),
            "dur_ns": encode(self.dur_ns),
            "exposed_ns": encode(self.exposed_ns),
            "l_star_ns": encode(self.l_star_ns),
            "kernel_binding": encode(self.kernel_binding),
            "precision_abi": encode(self.precision_abi),
            "op_spec": encode(self.op_spec),
            "h2d_bytes": encode(self.h2d_bytes),
            "d2h_bytes": encode(self.d2h_bytes),
            "host_node_id": encode(self.host_node_id),
            "host_root_complex_id": encode(self.host_root_complex_id),
            "h2d_service_bw_gbps": encode(self.h2d_service_bw_gbps),
            "h2d_physical_ceiling_gbps": encode(self.h2d_physical_ceiling_gbps),
            "h2d_rate_source": encode(self.h2d_rate_source),
            "subgraph_region": encode(self.subgraph_region),
            "trigger_hook_id": encode(self.trigger_hook_id),
            "capture_mode": encode(self.capture_mode),
            "capture_segment_id": encode(self.capture_segment_id),
            "stream_domain": encode(self.stream_domain),
            "core_type": encode(self.core_type),
            "abi_invocation": encode(self.abi_invocation),
            "abi_call_signature": encode(self.abi_call_signature),
            "abi_signature_digest": encode(self.abi_signature_digest),
            "microarch": encode(self.microarch),
            "pipeline_schedule": encode(self.pipeline_schedule),
            "host_submit_ns": encode(self.host_submit_ns),
            "descriptor_issue_ns": encode(self.descriptor_issue_ns),
            "mfu_pct": encode(self.mfu_pct),
            "vec_mfu_pct": encode(self.vec_mfu_pct),
            "mbu_pct": encode(self.mbu_pct),
            "read_mbu_pct": encode(self.read_mbu_pct),
            "write_mbu_pct": encode(self.write_mbu_pct),
            "link_util_pct": encode(self.link_util_pct),
            "host_dma_util_pct": encode(self.host_dma_util_pct),
            "us_per_tok_die": encode(self.us_per_tok_die),
            "pmu_source": encode(self.pmu_source),
            "sim_aic_mac_ratio": encode(self.sim_aic_mac_ratio),
            "sim_aic_mte1_ratio": encode(self.sim_aic_mte1_ratio),
            "sim_aic_mte2_active_ratio": encode(self.sim_aic_mte2_active_ratio),
            "sim_aic_mte2_stall_ratio": encode(self.sim_aic_mte2_stall_ratio),
            "sim_aic_fixpipe_ratio": encode(self.sim_aic_fixpipe_ratio),
            "sim_aic_scalar_ratio": encode(self.sim_aic_scalar_ratio),
            "sim_aiv_vec_ratio": encode(self.sim_aiv_vec_ratio),
            "sim_aiv_mte2_active_ratio": encode(self.sim_aiv_mte2_active_ratio),
            "sim_aiv_mte2_stall_ratio": encode(self.sim_aiv_mte2_stall_ratio),
            "sim_aiv_mte3_ratio": encode(self.sim_aiv_mte3_ratio),
            "flag_wait_ratio": encode(self.flag_wait_ratio),
            "cv_sync_wait_ratio": encode(self.cv_sync_wait_ratio),
            "obs_msprof_pmu": encode(self.obs_msprof_pmu),
            "start_ns": encode(self.start_ns),
            "end_ns": encode(self.end_ns),
            "host_bubble_ns": encode(self.host_bubble_ns),
        }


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
    before_repeat_count: Slot[int] = EMPTY_SLOT
    after_repeat_count: Slot[int] = EMPTY_SLOT

    @property
    def effective_before_repeat(self) -> int:
        raw = self.before_repeat_count.value_or(self.repeat_count)
        return max(1, int(raw)) if self.before_ops else 0

    @property
    def effective_after_repeat(self) -> int:
        raw = self.after_repeat_count.value_or(self.repeat_count)
        return max(1, int(raw)) if self.after_ops else 0

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "archetype_id": encode(self.archetype_id),
            "archetype_title": encode(self.archetype_title),
            "repeat_count": encode(self.repeat_count),
            "submodule": encode(self.submodule),
            "before_ops": encode(self.before_ops),
            "after_ops": encode(self.after_ops),
            "relation": encode(self.relation),
            "action_note": encode(self.action_note),
            "added_glue_note": encode(self.added_glue_note),
            "before_repeat_count": encode(self.before_repeat_count),
            "after_repeat_count": encode(self.after_repeat_count),
        }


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
    expected_gain_ms: Slot[float]
    action_detail: str
    cross_ref: str = ""
    before_value: str = ""
    after_value: str = ""

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "track": encode(self.track),
            "track_label": encode(self.track_label),
            "title": encode(self.title),
            "expected_gain_ms": encode(self.expected_gain_ms),
            "action_detail": encode(self.action_detail),
            "cross_ref": encode(self.cross_ref),
            "before_value": encode(self.before_value),
            "after_value": encode(self.after_value),
        }


@dataclass(frozen=True, slots=True)
class KernelSramProof:
    sram_verified: bool
    ub_peak_bytes: int
    ub_budget_bytes: int
    l1_peak_bytes: int
    l1_budget_bytes: int
    l0_peak_bytes: int
    l0_budget_bytes: int

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "sram_verified": encode(self.sram_verified),
            "ub_peak_bytes": encode(self.ub_peak_bytes),
            "ub_budget_bytes": encode(self.ub_budget_bytes),
            "l1_peak_bytes": encode(self.l1_peak_bytes),
            "l1_budget_bytes": encode(self.l1_budget_bytes),
            "l0_peak_bytes": encode(self.l0_peak_bytes),
            "l0_budget_bytes": encode(self.l0_budget_bytes),
        }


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
    category: Literal["new_fused_kernel", "tune_existing_kernel", "at_physical_floor"] = "new_fused_kernel"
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
    attributable_gain_ms: Slot[float] = EMPTY_SLOT
    attributable_gain_us_per_tok_die: Slot[float] = EMPTY_SLOT
    is_prerequisite: bool = False
    formula_summary: str = ""
    tier: Slot[str] = EMPTY_SLOT
    engineering_cost_tier: Slot[str] = EMPTY_SLOT
    replaces_op_ids: tuple[str, ...] = ()
    eliminated_hbm_bytes: Slot[int] = EMPTY_SLOT
    saved_kernel_launches: Slot[int] = EMPTY_SLOT
    feasibility: tuple[KernelSramProof, ...] = ()

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "priority": encode(self.priority),
            "kernel_key": encode(self.kernel_key),
            "target_kernel": encode(self.target_kernel),
            "suggested_backend": encode(self.suggested_backend),
            "status": encode(self.status),
            "replaces_chain": encode(self.replaces_chain),
            "source_refs": encode(self.source_refs),
            "archetype_summary": encode(self.archetype_summary),
            "total_calls_per_step": encode(self.total_calls_per_step),
            "expected_gain_ms": encode(self.expected_gain_ms),
            "tensor_contract": encode(self.tensor_contract),
            "microarch_target": encode(self.microarch_target),
            "default_design_slot": encode(self.default_design_slot),
            "default_acceptance_slot": encode(self.default_acceptance_slot),
            "category": encode(self.category),
            "logical_role": encode(self.logical_role),
            "submodule": encode(self.submodule),
            "before_bound": encode(self.before_bound),
            "after_bound": encode(self.after_bound),
            "before_model_ms": encode(self.before_model_ms),
            "after_model_ms": encode(self.after_model_ms),
            "lstar_model_ms": encode(self.lstar_model_ms),
            "gap_vs_lstar_ms": encode(self.gap_vs_lstar_ms),
            "card_id": encode(self.card_id),
            "config_howto": encode(self.config_howto),
            "kernel_action": encode(self.kernel_action),
            "framework_action": encode(self.framework_action),
            "before_attainment_pct": encode(self.before_attainment_pct),
            "target_attainment_pct": encode(self.target_attainment_pct),
            "opt_pillar": encode(self.opt_pillar),
            "before_us_per_tok_die": encode(self.before_us_per_tok_die),
            "after_us_per_tok_die": encode(self.after_us_per_tok_die),
            "saved_us_per_tok_die": encode(self.saved_us_per_tok_die),
            "math_formula": encode(self.math_formula),
            "sram_residency_summary": encode(self.sram_residency_summary),
            "binding_state": encode(self.binding_state),
            "source_row_indices": encode(self.source_row_indices),
            "core_budget": encode(self.core_budget),
            "attributable_gain_ms": encode(self.attributable_gain_ms),
            "attributable_gain_us_per_tok_die": encode(self.attributable_gain_us_per_tok_die),
            "is_prerequisite": encode(self.is_prerequisite),
            "formula_summary": encode(self.formula_summary),
            "tier": encode(self.tier),
            "engineering_cost_tier": encode(self.engineering_cost_tier),
            "replaces_op_ids": encode(self.replaces_op_ids),
            "eliminated_hbm_bytes": encode(self.eliminated_hbm_bytes),
            "saved_kernel_launches": encode(self.saved_kernel_launches),
            "feasibility": encode(self.feasibility),
        }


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
    gap_ratio: Metric[float]
    share_of_step_pct: float
    repeat_count: int = 1
    logical_role: str = ""
    kernel_status: str = ""

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "rank": encode(self.rank),
            "layer_label": encode(self.layer_label),
            "submodule": encode(self.submodule),
            "op_id": encode(self.op_id),
            "family": encode(self.family),
            "implementation": encode(self.implementation),
            "dominant_bound": encode(self.dominant_bound),
            "l_star_lean_us": encode(self.l_star_lean_us),
            "pred_us": encode(self.pred_us),
            "gap_us": encode(self.gap_us),
            "gap_ratio": encode(self.gap_ratio),
            "share_of_step_pct": encode(self.share_of_step_pct),
            "repeat_count": encode(self.repeat_count),
            "logical_role": encode(self.logical_role),
            "kernel_status": encode(self.kernel_status),
        }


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
    median_ape_pct: Metric[float]
    p90_ape_pct: Metric[float]
    within_gate_count: int
    within_gate_pct: Metric[float]

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "source_label": encode(self.source_label),
            "total_sim_ops": encode(self.total_sim_ops),
            "matched_sim_ops": encode(self.matched_sim_ops),
            "total_kernels": encode(self.total_kernels),
            "matched_kernels": encode(self.matched_kernels),
            "unmatched_kernels": encode(self.unmatched_kernels),
            "matched_sim_sum_us": encode(self.matched_sim_sum_us),
            "matched_measured_sum_us": encode(self.matched_measured_sum_us),
            "unmatched_measured_us": encode(self.unmatched_measured_us),
            "median_ape_pct": encode(self.median_ape_pct),
            "p90_ape_pct": encode(self.p90_ape_pct),
            "within_gate_count": encode(self.within_gate_count),
            "within_gate_pct": encode(self.within_gate_pct),
        }


SlaVerdict = Literal["PASS", "FAIL", "UNRESOLVED", "UNCONSTRAINED"]
TailStatus = Literal["certified", "unresolved_tail", "not_applicable"]
ReproStatus = Literal["runnable", "template"]


@dataclass(frozen=True, slots=True)
class SlaDimensionReceipt:
    metric: SlaMetric
    quantile: float
    context_basis: str
    delivery_boundary: Literal["device_commit", "client_delivery"]
    rv: Literal["queue_wait", "sojourn", "step_latency"]
    target: Slot[float]
    observed: Metric[float]
    status: SlaVerdict
    sample_count: int
    effective_sample_count: float
    ci_halfwidth_ms: Metric[float]
    tail_status: TailStatus
    evidence_ref: str
    applicable: bool = True
    proof_status: Literal["observed", "certified", "unresolved"] = "unresolved"

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "metric": encode(self.metric),
            "quantile": encode(self.quantile),
            "context_basis": encode(self.context_basis),
            "delivery_boundary": encode(self.delivery_boundary),
            "rv": encode(self.rv),
            "target": encode(self.target),
            "observed": encode(self.observed),
            "status": encode(self.status),
            "sample_count": encode(self.sample_count),
            "effective_sample_count": encode(self.effective_sample_count),
            "ci_halfwidth_ms": encode(self.ci_halfwidth_ms),
            "tail_status": encode(self.tail_status),
            "evidence_ref": encode(self.evidence_ref),
            "applicable": encode(self.applicable),
            "proof_status": encode(self.proof_status),
        }


@dataclass(frozen=True, slots=True)
class StepKpiReceipt:
    step_span_ns: int
    idle_or_wait_ns: int
    step_l_star_ns: int
    step_conservation_err_ns: int
    waterfall_residual_ns: Metric[int]
    allocated_dies: int
    used_dies: int
    exposed_cube_ns: int
    exposed_vector_ns: int
    exposed_hbm_ns: int
    exposed_comm_ns: int
    exposed_aicpu_ns: int
    exposed_host_bubble_ns: int
    goodput_cluster_tps: Metric[float] = Metric.unobserved()
    goodput_tps_per_allocated_die: Metric[float] = Metric.unobserved()
    goodput_tps_per_used_die: Metric[float] = Metric.unobserved()
    goodput_tps_per_node: Metric[float] = Metric.unobserved()
    decode_only_tps_per_decode_die: Metric[float] = Metric.unobserved()
    qps: Metric[float] = Metric.unobserved()
    passing_output_tps_per_allocated_die: Metric[float] = Metric.unobserved()
    tpot_mean_ctx_ms: Metric[float] = Metric.unobserved()
    tpot_tail_ctx_ms: Metric[float] = Metric.unobserved()
    ttft_p50_ms: Metric[float] = Metric.unobserved()
    ttft_p95_ms: Metric[float] = Metric.unobserved()
    ttft_p99_ms: Metric[float] = Metric.unobserved()
    ttft_service_ms: Metric[float] = Metric.unobserved()
    ttft_queue_p99_ms: Metric[float] = Metric.unobserved()
    first_itl_ms: Metric[float] = Metric.unobserved()
    kv_transfer_total_ms: Metric[float] = Metric.unobserved()
    kv_transfer_exposed_ms: Metric[float] = Metric.unobserved()
    step_latency_ms: Metric[float] = Metric.unobserved()
    rebalance_step_spike_ms: Metric[float] = Metric.unobserved()
    sla_dimensions: tuple[SlaDimensionReceipt, ...] = ()
    sla_verdict: SlaVerdict = "UNCONSTRAINED"
    tail_status: TailStatus = "not_applicable"
    sla_metric: Slot[SlaMetric] = EMPTY_SLOT
    sla_target_ms: Slot[float] = EMPTY_SLOT
    step_budget_ms: Metric[float] = Metric.unobserved()
    sla_margin_ms: Metric[float] = Metric.unobserved()
    sla_margin_pct: Metric[float] = Metric.unobserved()
    b_active_per_dp: Metric[int] = Metric.unobserved()
    b_prefix_max: Metric[int] = Metric.unobserved()
    b_sla_max: Metric[int] = Metric.unobserved()
    b_sla_certified_global: bool = False
    b_vram_max: Metric[int] = Metric.unobserved()
    b_goodput_opt: Metric[int] = Metric.unobserved()
    unresolved_intervals: tuple[tuple[int, int], ...] = ()
    first_wall_hit: Metric[str] = Metric.unobserved()
    second_wall_hit: Metric[str] = Metric.unobserved()
    hbm_util_of_usable_pct: Metric[float] = Metric.unobserved()
    hbm_util_of_capacity_pct: Metric[float] = Metric.unobserved()
    l_star_attainment_pct: Metric[float] = Metric.unobserved()
    l_star_gap_ratio: Metric[float] = Metric.unobserved()
    active_span_us: Metric[float] = Metric.unobserved()
    bubble_ratio: Metric[float] = Metric.unobserved()
    cube_mfu_pct: Metric[float] = Metric.unobserved()
    vec_mfu_pct: Metric[float] = Metric.unobserved()
    hbm_mbu_pct: Metric[float] = Metric.unobserved()
    hbm_read_mbu_pct: Metric[float] = Metric.unobserved()
    hbm_write_mbu_pct: Metric[float] = Metric.unobserved()
    link_util_pct: Metric[float] = Metric.unobserved()
    unavailable_for_phase: Slot[Phase] = EMPTY_SLOT

    input_tps: Metric[float] = Metric.unobserved()
    serving_output_tps_per_die: Metric[float] = Metric.unobserved()
    serving_window_ns: Metric[int] = Metric.unobserved()
    active_weight_bytes: Metric[int] = Metric.unobserved()
    kv_read_bytes: Metric[int] = Metric.unobserved()
    kv_write_bytes: Metric[int] = Metric.unobserved()
    model_mbu_pct: Metric[float] = Metric.unobserved()
    model_traffic_ranks: tuple[int, ...] = ()
    model_hbm_peak_bytes_per_s: Metric[float] = Metric.unobserved()
    obs_wall: Slot[ObsWallTiming] = field(default=EMPTY_SLOT, kw_only=True)

    def __post_init__(self) -> None:
        exposed = (
            self.exposed_cube_ns, self.exposed_vector_ns, self.exposed_hbm_ns,
            self.exposed_comm_ns, self.exposed_aicpu_ns, self.exposed_host_bubble_ns,
        )
        if (
            min(*exposed, self.idle_or_wait_ns) < 0
            or self.step_conservation_err_ns != 0
            or sum(exposed) + self.idle_or_wait_ns != self.step_span_ns
        ):
            raise ModelingError("step_kpi_exposed_time_does_not_conserve_span")
        if self.waterfall_residual_ns.status == "present" and abs(self.waterfall_residual_ns.value) > 100:
            raise ModelingError("step_kpi_waterfall_residual_exceeds_100_ns")
        required = tuple(dim for dim in self.sla_dimensions if dim.status != "UNCONSTRAINED")
        if any(dim.status == "FAIL" for dim in required):
            verdict = "FAIL"
        elif required:
            verdict = (
                "PASS" if all(dim.status == "PASS" and (dim.tail_status == "certified" or dim.proof_status == "observed")
                              for dim in required)
                else "UNRESOLVED"
            )
        else:
            verdict = "UNCONSTRAINED"
        if self.sla_verdict != verdict:
            raise ModelingError("step_kpi_sla_verdict_conflicts_with_dimensions")
        if self.passing_output_tps_per_allocated_die.status == "present" and (
            verdict != "PASS" or self.tail_status != "certified"
        ):
            raise ModelingError("step_kpi_passing_goodput_requires_certified_pass")

    @property
    def exposed_cube_us(self) -> float:
        return ns_to_us_exact(self.exposed_cube_ns)

    @property
    def exposed_vector_us(self) -> float:
        return ns_to_us_exact(self.exposed_vector_ns)

    @property
    def exposed_hbm_us(self) -> float:
        return ns_to_us_exact(self.exposed_hbm_ns)

    @property
    def exposed_comm_us(self) -> float:
        return ns_to_us_exact(self.exposed_comm_ns)

    @property
    def exposed_aicpu_us(self) -> float:
        return ns_to_us_exact(self.exposed_aicpu_ns)

    @property
    def exposed_host_bubble_us(self) -> float:
        return ns_to_us_exact(self.exposed_host_bubble_ns)

    def non_operator_host_bubble_ns(self, operator_exposed_ns: int) -> int:
        """Return the step remainder for host dispatch between operators."""
        return max(0, self.step_span_ns - operator_exposed_ns - self.idle_or_wait_ns)

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "step_span_ns": encode(self.step_span_ns),
            "idle_or_wait_ns": encode(self.idle_or_wait_ns),
            "step_l_star_ns": encode(self.step_l_star_ns),
            "step_conservation_err_ns": encode(self.step_conservation_err_ns),
            "waterfall_residual_ns": encode(self.waterfall_residual_ns),
            "allocated_dies": encode(self.allocated_dies),
            "used_dies": encode(self.used_dies),
            "exposed_cube_ns": encode(self.exposed_cube_ns),
            "exposed_vector_ns": encode(self.exposed_vector_ns),
            "exposed_hbm_ns": encode(self.exposed_hbm_ns),
            "exposed_comm_ns": encode(self.exposed_comm_ns),
            "exposed_aicpu_ns": encode(self.exposed_aicpu_ns),
            "exposed_host_bubble_ns": encode(self.exposed_host_bubble_ns),
            "obs_wall": encode(self.obs_wall),
            "goodput_cluster_tps": encode(self.goodput_cluster_tps),
            "goodput_tps_per_allocated_die": encode(self.goodput_tps_per_allocated_die),
            "goodput_tps_per_used_die": encode(self.goodput_tps_per_used_die),
            "goodput_tps_per_node": encode(self.goodput_tps_per_node),
            "decode_only_tps_per_decode_die": encode(self.decode_only_tps_per_decode_die),
            "qps": encode(self.qps),
            "passing_output_tps_per_allocated_die": encode(self.passing_output_tps_per_allocated_die),
            "tpot_mean_ctx_ms": encode(self.tpot_mean_ctx_ms),
            "tpot_tail_ctx_ms": encode(self.tpot_tail_ctx_ms),
            "ttft_p50_ms": encode(self.ttft_p50_ms),
            "ttft_p95_ms": encode(self.ttft_p95_ms),
            "ttft_p99_ms": encode(self.ttft_p99_ms),
            "ttft_service_ms": encode(self.ttft_service_ms),
            "ttft_queue_p99_ms": encode(self.ttft_queue_p99_ms),
            "first_itl_ms": encode(self.first_itl_ms),
            "kv_transfer_total_ms": encode(self.kv_transfer_total_ms),
            "kv_transfer_exposed_ms": encode(self.kv_transfer_exposed_ms),
            "step_latency_ms": encode(self.step_latency_ms),
            "rebalance_step_spike_ms": encode(self.rebalance_step_spike_ms),
            "sla_dimensions": encode(self.sla_dimensions),
            "sla_verdict": encode(self.sla_verdict),
            "tail_status": encode(self.tail_status),
            "sla_metric": encode(self.sla_metric),
            "sla_target_ms": encode(self.sla_target_ms),
            "step_budget_ms": encode(self.step_budget_ms),
            "sla_margin_ms": encode(self.sla_margin_ms),
            "sla_margin_pct": encode(self.sla_margin_pct),
            "b_active_per_dp": encode(self.b_active_per_dp),
            "b_prefix_max": encode(self.b_prefix_max),
            "b_sla_max": encode(self.b_sla_max),
            "b_sla_certified_global": encode(self.b_sla_certified_global),
            "b_vram_max": encode(self.b_vram_max),
            "b_goodput_opt": encode(self.b_goodput_opt),
            "unresolved_intervals": encode(self.unresolved_intervals),
            "first_wall_hit": encode(self.first_wall_hit),
            "second_wall_hit": encode(self.second_wall_hit),
            "hbm_util_of_usable_pct": encode(self.hbm_util_of_usable_pct),
            "hbm_util_of_capacity_pct": encode(self.hbm_util_of_capacity_pct),
            "l_star_attainment_pct": encode(self.l_star_attainment_pct),
            "l_star_gap_ratio": encode(self.l_star_gap_ratio),
            "active_span_us": encode(self.active_span_us),
            "bubble_ratio": encode(self.bubble_ratio),
            "cube_mfu_pct": encode(self.cube_mfu_pct),
            "vec_mfu_pct": encode(self.vec_mfu_pct),
            "hbm_mbu_pct": encode(self.hbm_mbu_pct),
            "hbm_read_mbu_pct": encode(self.hbm_read_mbu_pct),
            "hbm_write_mbu_pct": encode(self.hbm_write_mbu_pct),
            "link_util_pct": encode(self.link_util_pct),
            "unavailable_for_phase": encode(self.unavailable_for_phase),
            "input_tps": encode(self.input_tps),
            "serving_output_tps_per_die": encode(self.serving_output_tps_per_die),
            "serving_window_ns": encode(self.serving_window_ns),
            "active_weight_bytes": encode(self.active_weight_bytes),
            "kv_read_bytes": encode(self.kv_read_bytes),
            "kv_write_bytes": encode(self.kv_write_bytes),
            "model_mbu_pct": encode(self.model_mbu_pct),
            "model_traffic_ranks": encode(self.model_traffic_ranks),
            "model_hbm_peak_bytes_per_s": encode(self.model_hbm_peak_bytes_per_s),
        }


@dataclass(frozen=True, slots=True)
class ComparisonDecisionReceipt:
    winner_origin_sha256: str
    challenger_origin_sha256: str
    reason: str


@dataclass(frozen=True, slots=True)
class InfeasibleDiagnosticReceipt:
    reason: str
    tried_dies: tuple[int, ...]
    required_hbm_gib: Slot[float]
    usable_hbm_gib: Slot[float]
    min_feasible_dies: Slot[int]
    suggested_cmd: str
    min_required_dies_lower_bound: Slot[int] = EMPTY_SLOT
    lower_bound_basis: Slot[str] = EMPTY_SLOT

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "reason": encode(self.reason),
            "tried_dies": encode(self.tried_dies),
            "required_hbm_gib": encode(self.required_hbm_gib),
            "usable_hbm_gib": encode(self.usable_hbm_gib),
            "min_feasible_dies": encode(self.min_feasible_dies),
            "suggested_cmd": encode(self.suggested_cmd),
            "min_required_dies_lower_bound": encode(self.min_required_dies_lower_bound),
            "lower_bound_basis": encode(self.lower_bound_basis),
        }


@dataclass(frozen=True, slots=True)
class DiffusionScheduleReceipt:
    denoise_steps: int
    cfg_scale: float
    latent_grid: tuple[int, ...]
    step_latency_ms: float
    total_video_s: float


@dataclass(frozen=True, slots=True)
class GraphSegmentSummary:
    capture_segment_id: str
    capture_mode: str
    stream_domain: str
    occurrences: tuple[OpOccurrence, ...]


@dataclass(frozen=True, slots=True)
class SubgraphRegionSummary:
    subgraph_region: str
    trigger_hook_id: str
    occurrences: tuple[OpOccurrence, ...]


@dataclass(frozen=True, slots=True)
class StreamTrackSummary:
    stream_domain: str
    stream_index: int
    occurrences: tuple[OpOccurrence, ...]


@dataclass(frozen=True, slots=True)
class ServingPlanReceipt:
    winner_origin_sha256: str
    challenger_origin_sha256: str
    resolved_deployment_sha256: str
    workload_binding_sha256: str
    representative_detail_ref: RepresentativeDetailRef
    kpi_receipt: StepKpiReceipt
    repro_cmd: str
    workload_distribution: Slot[WorkloadDistributionSpec] = EMPTY_SLOT
    variable_length_tax: Slot[VariableLengthTaxReceipt] = EMPTY_SLOT
    feature_viabilities: tuple[FeatureProductionViability, ...] = ()
    framework_capability_gaps: tuple[CapabilityGap, ...] = ()
    coverage_receipt: Slot[SolveCoverageReceipt] = EMPTY_SLOT
    comparison_decision: Slot[ComparisonDecisionReceipt] = EMPTY_SLOT
    schema: Literal["mindie-sim.serving-plan/2"] = field(init=False, default="mindie-sim.serving-plan/2")

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "winner_origin_sha256": encode(self.winner_origin_sha256),
            "challenger_origin_sha256": encode(self.challenger_origin_sha256),
            "resolved_deployment_sha256": encode(self.resolved_deployment_sha256),
            "workload_binding_sha256": encode(self.workload_binding_sha256),
            "representative_detail_ref": encode(self.representative_detail_ref),
            "kpi_receipt": encode(self.kpi_receipt),
            "repro_cmd": encode(self.repro_cmd),
            "workload_distribution": encode(self.workload_distribution),
            "variable_length_tax": encode(self.variable_length_tax),
            "feature_viabilities": encode(self.feature_viabilities),
            "framework_capability_gaps": encode(self.framework_capability_gaps),
            "coverage_receipt": encode(self.coverage_receipt),
            "comparison_decision": encode(self.comparison_decision),
            "schema": encode(self.schema),
        }


@dataclass(frozen=True, slots=True)
class AgentBriefReceipt:
    domain_outcome: Literal["ok", "partial", "infeasible"]
    scenario: Mapping[str, str | int | float | bool]
    repro_argv: tuple[str, ...]
    repro_cmd: str
    repro_status: ReproStatus
    repro_cmd_sha256: str
    kpis: Slot[StepKpiReceipt]
    origin_receipt_sha256: str = ""
    workload_fingerprint: Mapping[str, JsonValue] = field(default_factory=dict)
    walls: Mapping[str, JsonValue] = field(default_factory=dict)
    top_bottlenecks: tuple[Mapping[str, JsonValue], ...] = ()
    framework_capability_gaps: tuple[CapabilityGap, ...] = ()
    omitted_gap_count: int = 0
    run_id: str = ""
    data_manifest_sha256: str = ""
    infeasible_receipt: Slot[InfeasibleDiagnosticReceipt] = EMPTY_SLOT
    unavailable_reason: Literal["", "pre_eval_infeasible"] = ""
    schema: Literal["mindie-sim.agent-brief/2"] = field(init=False, default="mindie-sim.agent-brief/2")

    def __post_init__(self) -> None:
        if self.domain_outcome == "infeasible":
            if (
                not self.infeasible_receipt.present or self.kpis.present or self.top_bottlenecks
                or self.unavailable_reason != "pre_eval_infeasible"
            ):
                raise ModelingError("agent_brief_infeasible_requires_diagnostic_and_unavailable_kpis")
        elif not self.kpis.present or self.infeasible_receipt.present:
            raise ModelingError("agent_brief_evaluated_outcome_requires_kpis")

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "domain_outcome": encode(self.domain_outcome),
            "scenario": encode(self.scenario),
            "repro_argv": encode(self.repro_argv),
            "repro_cmd": encode(self.repro_cmd),
            "repro_status": encode(self.repro_status),
            "repro_cmd_sha256": encode(self.repro_cmd_sha256),
            "kpis": encode(self.kpis),
            "origin_receipt_sha256": encode(self.origin_receipt_sha256),
            "workload_fingerprint": encode(self.workload_fingerprint),
            "walls": encode(self.walls),
            "top_bottlenecks": encode(self.top_bottlenecks),
            "framework_capability_gaps": encode(self.framework_capability_gaps),
            "omitted_gap_count": encode(self.omitted_gap_count),
            "run_id": encode(self.run_id),
            "data_manifest_sha256": encode(self.data_manifest_sha256),
            "infeasible_receipt": encode(self.infeasible_receipt),
            "unavailable_reason": encode(self.unavailable_reason),
            "schema": encode(self.schema),
        }


@dataclass(frozen=True, slots=True)
class ExportBundle:
    """Single O(Unique Archetypes) source of truth for XLSX and streaming Trace exports."""

    schema: str
    model_name: str
    hardware_sku: str
    phase: Phase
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
    reconciliation: Slot[ReconciliationSummary] = EMPTY_SLOT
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
    tpot_slo_ms: Slot[float] = EMPTY_SLOT
    ttft_slo_ms: Slot[float] = EMPTY_SLOT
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
    semantic_audit_triggers: tuple[JsonObject, ...] = ()
    macro_wall_trigger: Slot[MacroWallTrigger] = EMPTY_SLOT
    rewrite_plan_sha256: str = ""
    rewrite_verification_passed: bool = False
    recommended_checkpoint: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT
    va_serving_rules_summary: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT
    analysis_mode: str = MODE_SIMULATION
    binding_state: str = ""
    has_unbound_formula_ops: bool = False
    handoff_tpot_ms: float = 0.0
    cluster_concurrency: int = 0
    deployment_total_dies: int = 0
    pd_pool_summary: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT
    calibration_basis: Slot[Mapping[str, JsonValue]] = EMPTY_SLOT
    applied_edit_receipts: tuple[JsonObject, ...] = ()
    effective_config: JsonObject = field(default_factory=dict)
    serve_script_supplied: bool = False
    per_layer_timings: Mapping[tuple[str, int], Mapping[str, JsonValue]] = field(default_factory=dict)
    co_design_opportunities: tuple[CoDesignOpportunity, ...] = ()
    stage_waterfall: tuple[JsonObject, ...] = ()
    step_span_ns: int = 0
    idle_or_wait_ns: int = 0
    step_l_star_ns: int = 0
    case_digest: str = ""
    execution_key_sha256: str = ""
    engine_step_receipt: Slot[EngineStepReceipt] = EMPTY_SLOT
    reverted_to_native_baseline: bool = False
    host_launch_us: float = 0.0
    graph_launch_us: float = 0.0
    h2d_startup_us: float = 0.0
    dual_track_bounds: Slot[DualTrackBoundSummary] = EMPTY_SLOT
    stack_label: str = "Python / Host Runtime"
    origin_receipt_sha256: str = ""
    resolved_deployment_sha256: str = ""
    workload_binding_sha256: str = ""
    representative_detail_ref: Slot[RepresentativeDetailRef] = EMPTY_SLOT
    kpi_receipt: Slot[StepKpiReceipt] = EMPTY_SLOT
    five_level_ladder: Slot[FiveLevelLadderMetrics] = EMPTY_SLOT
    dual_bound_certificate: Slot[DualBoundCertificate] = EMPTY_SLOT
    step_bound_chain_witness: Slot[StepBoundChainWitness] = EMPTY_SLOT
    sla_ramp: Slot[SlaRampSeries] = EMPTY_SLOT
    workload_distribution: Slot[WorkloadDistributionSpec] = EMPTY_SLOT
    variable_length_tax: Slot[VariableLengthTaxReceipt] = EMPTY_SLOT
    feature_viabilities: tuple[FeatureProductionViability, ...] = ()
    framework_capability_gaps: tuple[CapabilityGap, ...] = ()
    kernel_design_cards: tuple[KernelDesignCard, ...] = ()
    graph_segments: tuple[GraphSegmentSummary, ...] = ()
    subgraph_region_summaries: tuple[SubgraphRegionSummary, ...] = ()
    stream_tracks: tuple[StreamTrackSummary, ...] = ()
    stream_sync_edges: tuple[StepStreamSyncEdge, ...] = ()
    layer_deltas: tuple[LayerOccurrenceDelta, ...] = ()
    per_die_metrics: tuple[PerDieSummaryMetrics, ...] = ()
    step_capture_summary: Slot[StepCaptureSummary] = EMPTY_SLOT
    non_kernel_ledger: Slot[NonKernelRecordLedger] = EMPTY_SLOT
    non_kernel_ledger_ref: Slot[ArtifactDescriptor] = EMPTY_SLOT
    accuracy_verdict: Slot[AccuracyGateVerdict] = EMPTY_SLOT
    dit_schedule_summary: Slot[DiffusionScheduleReceipt] = EMPTY_SLOT
    comparison_decision: Slot[ComparisonDecisionReceipt] = EMPTY_SLOT
    infeasible_receipt: Slot[InfeasibleDiagnosticReceipt] = EMPTY_SLOT
    repro_argv: Slot[tuple[str, ...]] = EMPTY_SLOT
    repro_cmd: str = ""
    repro_status: ReproStatus = "template"
    trace_pipe_detail_mode: Literal["off", "archetype_rep", "all_occurrences", "summary_only"] = "off"
    sharding_summary: tuple[TensorShardingSpec, ...] = ()
    cache_abi_summary: tuple[CacheStateABI, ...] = ()
    feature_receipt: Slot[FeatureExecutionReceipt] = EMPTY_SLOT
    tiered_optimization_ladder: Slot[JsonObject] = EMPTY_SLOT
    subgraph_conservation: Slot[SubgraphConservationReceipt] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if self.schema == EXPORT_BUNDLE_V3_SCHEMA and not self.kpi_receipt.present:
            raise ModelingError("export_bundle_v3_requires_step_kpi_receipt")

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        fields = {
            "schema": encode(self.schema),
            "model_name": encode(self.model_name),
            "hardware_sku": encode(self.hardware_sku),
            "phase": encode(self.phase),
            "scope": encode(self.scope),
            "graph_id": encode(self.graph_id),
            "tokens_per_seq": encode(self.tokens_per_seq),
            "context_tokens": encode(self.context_tokens),
            "sequences": encode(self.sequences),
            "step_span_us": encode(self.step_span_us),
            "operator_sum_us": encode(self.operator_sum_us),
            "step_l_star_lean_us": encode(self.step_l_star_lean_us),
            "step_certificate_valid": encode(self.step_certificate_valid),
            "step_tight_resources": encode(self.step_tight_resources),
            "throughput_tokens_per_s": encode(self.throughput_tokens_per_s),
            "throughput_per_die_tokens_per_s": encode(self.throughput_per_die_tokens_per_s),
            "network_cube_mfu": encode(self.network_cube_mfu),
            "network_vec_mfu": encode(self.network_vec_mfu),
            "network_mbu": encode(self.network_mbu),
            "network_link_util": encode(self.network_link_util),
            "network_roofline_efficiency": encode(self.network_roofline_efficiency),
            "exposed_breakdown_us": encode(self.exposed_breakdown_us),
            "bottleneck_mix": encode(self.bottleneck_mix),
            "hardware_peaks": encode(self.hardware_peaks),
            "operators": encode(self.operators),
            "pipelines": encode(self.pipelines),
            "gap_radar": encode(self.gap_radar),
            "memory_ledger": encode(self.memory_ledger),
            "reconciliation": encode(self.reconciliation),
            "archetypes": encode(self.archetypes),
            "full_trace_schedule": encode(self.full_trace_schedule),
            "total_target_layers": encode(self.total_target_layers),
            "total_draft_layers": encode(self.total_draft_layers),
            "graph_capture_mode": encode(self.graph_capture_mode),
            "feature_track": encode(self.feature_track),
            "hardware_die_summary": encode(self.hardware_die_summary),
            "topology_preset": encode(self.topology_preset),
            "deployment_mode": encode(self.deployment_mode),
            "prompt_tokens": encode(self.prompt_tokens),
            "output_tokens": encode(self.output_tokens),
            "tpot_slo_ms": encode(self.tpot_slo_ms),
            "ttft_slo_ms": encode(self.ttft_slo_ms),
            "spec_method": encode(self.spec_method),
            "spec_proposals": encode(self.spec_proposals),
            "avg_accepted_tokens": encode(self.avg_accepted_tokens),
            "sequence_parallel": encode(self.sequence_parallel),
            "target_envelope_applied": encode(self.target_envelope_applied),
            "parallelism_codesign_note": encode(self.parallelism_codesign_note),
            "n_tok_per_die": encode(self.n_tok_per_die),
            "us_per_tok_die": encode(self.us_per_tok_die),
            "sla_regime": encode(self.sla_regime),
            "sla_slack_ms": encode(self.sla_slack_ms),
            "semantic_audit_triggers": encode(self.semantic_audit_triggers),
            "macro_wall_trigger": encode(self.macro_wall_trigger),
            "rewrite_plan_sha256": encode(self.rewrite_plan_sha256),
            "rewrite_verification_passed": encode(self.rewrite_verification_passed),
            "recommended_checkpoint": encode(self.recommended_checkpoint),
            "va_serving_rules_summary": encode(self.va_serving_rules_summary),
            "analysis_mode": encode(self.analysis_mode),
            "binding_state": encode(self.binding_state),
            "has_unbound_formula_ops": encode(self.has_unbound_formula_ops),
            "handoff_tpot_ms": encode(self.handoff_tpot_ms),
            "cluster_concurrency": encode(self.cluster_concurrency),
            "deployment_total_dies": encode(self.deployment_total_dies),
            "pd_pool_summary": encode(self.pd_pool_summary),
            "calibration_basis": encode(self.calibration_basis),
            "applied_edit_receipts": encode(self.applied_edit_receipts),
            "effective_config": encode(self.effective_config),
            "serve_script_supplied": encode(self.serve_script_supplied),
            "per_layer_timings": encode(self.per_layer_timings),
            "co_design_opportunities": encode(self.co_design_opportunities),
            "stage_waterfall": encode(self.stage_waterfall),
            "step_span_ns": encode(self.step_span_ns),
            "idle_or_wait_ns": encode(self.idle_or_wait_ns),
            "step_l_star_ns": encode(self.step_l_star_ns),
            "case_digest": encode(self.case_digest),
            "execution_key_sha256": encode(self.execution_key_sha256),
            "engine_step_receipt": encode(self.engine_step_receipt),
            "reverted_to_native_baseline": encode(self.reverted_to_native_baseline),
            "host_launch_us": encode(self.host_launch_us),
            "graph_launch_us": encode(self.graph_launch_us),
            "h2d_startup_us": encode(self.h2d_startup_us),
            "dual_track_bounds": encode(self.dual_track_bounds),
            "stack_label": encode(self.stack_label),
            "origin_receipt_sha256": encode(self.origin_receipt_sha256),
            "resolved_deployment_sha256": encode(self.resolved_deployment_sha256),
            "workload_binding_sha256": encode(self.workload_binding_sha256),
            "representative_detail_ref": encode(self.representative_detail_ref),
            "kpi_receipt": encode(self.kpi_receipt),
            "five_level_ladder": encode(self.five_level_ladder),
            "dual_bound_certificate": encode(self.dual_bound_certificate),
            "step_bound_chain_witness": encode(self.step_bound_chain_witness),
            "sla_ramp": encode(self.sla_ramp),
            "workload_distribution": encode(self.workload_distribution),
            "variable_length_tax": encode(self.variable_length_tax),
            "feature_viabilities": encode(self.feature_viabilities),
            "framework_capability_gaps": encode(self.framework_capability_gaps),
            "kernel_design_cards": encode(self.kernel_design_cards),
            "graph_segments": encode(self.graph_segments),
            "subgraph_region_summaries": encode(self.subgraph_region_summaries),
            "stream_tracks": encode(self.stream_tracks),
            "stream_sync_edges": encode(self.stream_sync_edges),
            "layer_deltas": encode(self.layer_deltas),
            "per_die_metrics": encode(self.per_die_metrics),
            "step_capture_summary": encode(self.step_capture_summary),
            "non_kernel_ledger": encode(self.non_kernel_ledger),
            "non_kernel_ledger_ref": encode(self.non_kernel_ledger_ref),
            "accuracy_verdict": encode(self.accuracy_verdict),
            "dit_schedule_summary": encode(self.dit_schedule_summary),
            "comparison_decision": encode(self.comparison_decision),
            "infeasible_receipt": encode(self.infeasible_receipt),
            "repro_argv": encode(self.repro_argv.value_or(())),
            "repro_cmd": encode(self.repro_cmd),
            "repro_status": encode(self.repro_status),
            "trace_pipe_detail_mode": encode(self.trace_pipe_detail_mode),
            "sharding_summary": encode(self.sharding_summary),
            "cache_abi_summary": encode(self.cache_abi_summary),
            "feature_receipt": encode(self.feature_receipt),
            "tiered_optimization_ladder": encode(self.tiered_optimization_ladder),
        }
        if self.subgraph_conservation.present:
            audit = self.subgraph_conservation.value
            fields["subgraph_conservation"] = {
                "provenance_tier": audit.provenance_tier.value,
                "enforcement_mode": audit.enforcement_mode,
                "demand_ledger_sha256": audit.demand_ledger_sha256,
                "five_tuple": encode(audit.five_tuple.value.canonical_dict() if audit.five_tuple.present else None),
                "checked_entries": audit.checked_entries,
                "violations": encode(audit.violations),
                "receipt_sha256": audit.receipt_sha256,
                "is_clean": audit.is_clean,
            }
        return fields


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
    low = op_id.lower()
    is_attnres = _is_attnres_op(low, family)
    if is_attnres and block_size > 0 and low.startswith("final."):
        n_layers = int(total_target_layers) or (max(layer_indices, default=0) + 1)
        v_final = (n_layers + int(block_size) - 1) // int(block_size)
        return f"final={n_layers}, valid_blocks={v_final}, repeats=1"
    pairs = sorted(zip(layer_indices, durs_us, strict=True))
    if not pairs:
        return ""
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
            f"depth-varying L{first_l} -> L{last_l}, valid_blocks={v_min}..{v_max}, "
            f"{first_d:.2f} us -> {last_d:.2f} us"
        )
    min_d, max_d = min(durs_us), max(durs_us)
    if min_d > 0.0 and (max_d - min_d) / min_d > DEPTH_VARY_REL_THRESHOLD:
        return f"depth-varying L{first_l} -> L{last_l}, {first_d:.2f} us -> {last_d:.2f} us"
    return ""


@dataclass(frozen=True, slots=True)
class OccurrenceWork:
    """First-order work and service fields from an evaluated occurrence."""

    occurrence: OpOccurrence
    flops: float
    hbm_bytes: float
    link_payload_bytes: float
    work_bytes: Metric[int]
    issued_cube_ops: Metric[float]
    issued_vector_ops: Metric[float]
    t_compute_us: Metric[float]
    t_memory_us: Metric[float]
    t_comm_us: Metric[float]
    t_launch_us: Metric[float]
    predicted_duration_us: float
    exposed_us: float
    hidden_us: float

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "occurrence": encode(self.occurrence),
            "flops": encode(self.flops),
            "hbm_bytes": encode(self.hbm_bytes),
            "link_payload_bytes": encode(self.link_payload_bytes),
            "work_bytes": encode(self.work_bytes),
            "issued_cube_ops": encode(self.issued_cube_ops),
            "issued_vector_ops": encode(self.issued_vector_ops),
            "t_compute_us": encode(self.t_compute_us),
            "t_memory_us": encode(self.t_memory_us),
            "t_comm_us": encode(self.t_comm_us),
            "t_launch_us": encode(self.t_launch_us),
            "predicted_duration_us": encode(self.predicted_duration_us),
            "exposed_us": encode(self.exposed_us),
            "hidden_us": encode(self.hidden_us),
        }


@dataclass(frozen=True, slots=True)
class OriginReceipt:
    """Evaluated graph facts and the corresponding SDK report rows."""

    evaluation: Slot[EvaluationReceipt]
    bundle: ExportBundle
    resident_memory: Slot[ResidentMemoryReceipt]
    occurrence_work: tuple[OccurrenceWork, ...]
    workbook: Slot[XlsxProjection] = EMPTY_SLOT
    trace: Slot[TraceProjection] = EMPTY_SLOT

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "evaluation": encode(self.evaluation),
            "bundle": encode(self.bundle),
            "resident_memory": encode(self.resident_memory),
            "occurrence_work": encode(self.occurrence_work),
            "workbook": encode(self.workbook),
            "trace": encode(self.trace),
        }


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

    def to_dict(self) -> JsonObject:
        out: JsonObject = {
            "schema": self.schema,
            "output_path": self.output_path,
            "model_name": self.model_name,
            "hardware_sku": self.hardware_sku,
            "phase": self.phase,
            "graph_id": self.graph_id,
            "sheets": [sheet for sheet in self.sheets],
            "merge_cell_counts": {name: count for name, count in self.merge_cell_counts.items()},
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
