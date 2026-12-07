# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Multi-model operator matrix engine, physics cliffs, dual-peak HBM gate & BenchPlanV2 compiler.

[Role] Compile catalog models, local HuggingFace ``config.json`` files, or inline
  ``ModelSpec`` mappings across Ascend SKUs (A2/A3/A5), phases, physics-derived
  sequence cliffs, concurrencies, and structural parallel arms through the single
  ``PredictionSpine`` (``build_export_bundle``) into ``OperatorMatrixManifest`` and
  deduplicated cross-model ``mindie-bench-plan/2`` plans with lossless occurrence
  reverse indices. Also hosts the canonical strict
  1-to-1 builder/ABI/topology/fabric/slot-plan/hardware-view resolvers formerly in
  unpackaged ``tools/bench_plan_*.py``.
[Invariants]
  * 100% AG014-clean: zero ``model_id`` branches and zero hardcoded model probes.
  * Un-derated ``HardwareNominalSpec`` (``utilization == 1.0, launch_us == 0.0``)
    supplies every Roofline lower bound and MFU/MBU/Link-BU denominator.
  * Dual-peak HBM + host DDR admissibility gate checks BOTH ``runtime_peak`` and
    ``load_peak`` on every die plus optional HiSparse host DDR caps before replay.
  * ``derive_physical_seq_cliffs`` enforces ``local_kv`` ABI divisibility on every
    non-``abi_rejection`` sequence point (``R2-PA-12b-07``).
  * Zero runtime imports of ``mindie_profiler`` or ``mindie_sim.onboarding``;
    zero ``predicted_*`` keys in ``BenchPlanV2``.
[Timeouts & Locks] Bounded in-memory compilation and single-spine replay; no locks
  or device contexts.
[Side-Effect Policy] Read-only over local config/campaign files. Emits structured
  onboarding diagnostics for occurrences without runnable benchmark evidence.
"""
from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, TypeAlias, TypedDict, TypeVar, runtime_checkable

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.symbols import (
    CANN_API_BACKEND,
    CANN_COMPRESSOR_RECIPE,
    CANN_ENTRY_PREFIX,
)
from mindie_agent.contracts.ir.spine import LinearShardingRole
from mindie_agent.contracts.ir.types import Phase as PhaseKind
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.ascend import (
    materialize as materialize_ascend,
)
from mindie_agent.sim.backends.ascend import (
    profiles as ascend_profiles,
)
from mindie_agent.sim.catalog import load_model as load_catalog_model
from mindie_agent.sim.catalog.cache import DEFAULT_CACHE_BLOCK_SIZE, layer_cache_components
from mindie_agent.sim.catalog.context_parallel import (
    has_kpool_indexer,
    is_v41_replicated_cache_model,
    validate_parallel,
)
from mindie_agent.sim.catalog.expert_slots import ExpertSlotPlan, expert_slot_plan
from mindie_agent.sim.catalog.implementation_evidence import operator_contract_wire
from mindie_agent.sim.catalog.serialization import parse_model_spec
from mindie_agent.sim.catalog.specs import build_model_spec
from mindie_agent.sim.compose.inputs import _resolve_hardware, resolve_hardware_sku
from mindie_agent.sim.export.public_view import ExportContractError, require_step_kpis
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir.bindings import assert_non_composite_implementation_id
from mindie_agent.sim.ir.cache_abi import KvChannelQuantization
from mindie_agent.sim.ir.leaf_linkage import TokenRouteWitness
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan
from mindie_agent.sim.ir.pipeline_schedule import KernelMicroarchTelemetry
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonObject,
    JsonValue,
    Metric,
    Slot,
)
from mindie_agent.sim.schema.abi import HARDWARE_USABLE_ABI_BACKENDS, AbiSupportVerdict
from mindie_agent.sim.schema.bench_matrix import (
    _DTYPE_PEAK_ALIASES,
    BENCH_PLAN_V2_SCHEMA,
    DEFAULT_ANCHOR_LADDER,
    DEFAULT_CLIFF_BUDGET_PER_ARM,
    DEFAULT_SEQ_MAX,
    DEFAULT_SEQ_MIN,
    PCT_SCALE,
    AcceleratorCore,
    BenchJson,
    BenchPlanCaseV2,
    BenchPlanV2,
    BoundType,
    CanonicalKernelKey,
    CaptureMode,
    CliffKind,
    HardwareNominalSpec,
    HbmAdmissibilityReceipt,
    KernelKeyKind,
    MatrixCellDisposition,
    MatrixOperatorCoverage,
    MatrixSpec,
    ModelScopeKind,
    OperatorMatrixManifest,
    OperatorMatrixRow,
    ParallelArmSpec,
    PlanSplit,
    ReverseIndexEntry,
    SeqCliffPoint,
    StepSummary,
    _req_nonempty_str,
    _req_soc_arch,
    canonical_sha256,
)
from mindie_agent.sim.schema.bench_matrix import (
    resolve_fabric_collective_abi as _schema_resolve_fabric_collective_abi,
)
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import (
    _PEAK_DTYPE_ALIASES,
    ModelingError,
    UnmodeledCapabilityError,
    dtype_bytes,
)
from mindie_agent.sim.schema.export_format import ns_to_us_exact
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.operators import (
    PCP_GDN_HUPDATE_ABIS,
    KernelBinding,
    OpSpec,
    TensorPrecisionABI,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.report import (
    BANNED_IMPLEMENTATION_NAMES,
    MATRIX_HBM_TOTAL_TERM,
    ExportBundle,
    FabricOperatorCurvePoint,
    OperatorExportRow,
    StepKpiReceipt,
    matrix_hbm_bytes,
)
from mindie_agent.sim.schema.step import OpOccurrence, StepRequest, resolve_arch_family_tag

_MatrixValue: TypeAlias = (
    None | JsonNull | bool | int | float | str | KvChannelQuantization | TokenRouteWitness
    | AbiSupportVerdict | Sequence["_MatrixValue"] | Mapping[str, "_MatrixValue"]
)


def _matrix_int(value: _MatrixValue) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'")


def _matrix_float(value: _MatrixValue) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")


def _collection(value: _MatrixValue) -> Collection[_MatrixValue]:
    if isinstance(value, (Sequence, Mapping)):
        return value
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def _pairs(values: _MatrixValue) -> Iterable[tuple[_MatrixValue, _MatrixValue]]:
    for row in _collection(values):
        left, right = _collection(row)
        yield left, right


def _copy_record(value: _MatrixValue) -> dict[str, _MatrixValue]:
    if isinstance(value, Mapping):
        return dict(value)
    record: dict[str, _MatrixValue] = {}
    for key, entry in _pairs(value):
        if not isinstance(key, str):
            raise TypeError(f"matrix record key must be a string: {key!r}")
        record[key] = entry
    return record


def _record(value: _MatrixValue) -> Mapping[str, _MatrixValue]:
    if isinstance(value, Mapping):
        return value
    raise TypeError(f"'{type(value).__name__}' object is not a mapping")


T = TypeVar("T")


def _field(record: Mapping[str, T], key: str) -> T | None:
    return record.get(key)


def _record_items(record: Mapping[str, T]) -> Iterable[tuple[str, T]]:
    return record.items()


def _unique_strings(values: Iterable[str]) -> list[str]:
    return list({value: None for value in values})


def _nullable(slot: Slot[T]) -> T | None:
    return slot.value if slot.present else None


@dataclass(frozen=True, slots=True)
class EvaluatedOperatorMatrixRow(OperatorMatrixRow):
    @property
    def hbm_total_bytes(self) -> int:
        return matrix_hbm_bytes(self)

# ---------------------------------------------------------------------------
# Constants & Canonical Builder / Topology Tables
# ---------------------------------------------------------------------------

_LOGGER = logging.getLogger(__name__)

ONBOARDING_HINT_SCHEMA = "mindie-unmodeled-structure-hint/1"
SUBGRAPH_PLAN_V1_SCHEMA = "mindie-bench-subgraph-plan/1"
SUBGRAPH_NODE_V1_SCHEMA = "mindie-bench-subgraph-node/1"
CONTROL_FAMILIES: frozenset[str] = frozenset({"barrier", "event", "hccl_boundary"})
BOUNDARY_BUILDER = "graph_boundary"
SUPPORTED_FABRIC_ROUTES: frozenset[str] = frozenset({
    "intra_package_die", "intra_node_hccs", "inter_node_roce",
})

DEFAULT_TP = 8
ALT_TP_QUARTER = 4
ALT_TP_WIDE = 16
DENSE_EP = 1
LOCAL_MOE_EP = 8
TRILLION_MOE_EP = 64
TRILLION_PARAMETER_COUNT = 1_000_000_000_000
DEFAULT_CP_DEGREE = 2
WIDE_MLA_DCP_DEGREE = 4
ROUTED_EXPERT_MATRIX_FACTOR = 3
MIB_BYTES = 1024 * 1024
GIB_BYTES = 1024 ** 3
S0_REPLAY_CEILING_BYTES = 8 * GIB_BYTES
FABRIC_COLD_RING_FACTOR = 3
FABRIC_SLOT_BYTES = 8 * MIB_BYTES
FABRIC_COLLECTIVES: tuple[str, ...] = (
    "all_reduce", "all_gather", "reduce_scatter", "all_to_all", "all_to_all_v",
)
FABRIC_ROUTES: tuple[str, ...] = ("intra_package_die", "intra_node_hccs", "inter_node_roce")
HELDOUT_FABRIC_BYTES: frozenset[int] = frozenset({1 << 15, 1 << 19, 1 << 23, 1 << 27})
FABRIC_LADDER_BYTES: tuple[int, ...] = tuple(sorted({*(1 << n for n in (12, 14, 18, 22, 26)), *HELDOUT_FABRIC_BYTES}))
FABRIC_PARTICIPANTS: Mapping[str, int] = MappingProxyType({
    "intra_package_die": 2,
    "intra_node_hccs": 4,
    "inter_node_roce": 8,
})
FABRIC_ROUTE_LINK_TIERS: Mapping[str, str] = MappingProxyType({
    "intra_package_die": "d2d_intra_package",
    "intra_node_hccs": "d2d_intra_node",
    "inter_node_roce": "d2d_inter_node",
})
PCP_HUPDATE_BUILDER = "chunk_gated_delta_rule_fwd_hupdate"
PCP_HUPDATE_KERNEL_ABI = "chunk_gated_delta_rule_fwd_kernel_hupdate_blockdim64"
_MX_QUANT_OUTPUT_DTYPES: frozenset[str] = frozenset({
    "fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8", "mx_fp8", "mxfp4", "mx_fp4", "fp4", "fp4_e2m1",
})


DEFAULT_HISPARSE_TOPK_BUFFER = 2048
DEFAULT_PREFILL_CHUNK_CAP = 2048
DEFAULT_OUTPUT_TOKENS_BUDGET = 128
DEFAULT_WAVE_TILE_STRIDE = 128
DEFAULT_HEAD_DIM = 128
DEFAULT_LIGHTNING_INDEXER_HEAD_DIM = 128
MLA_LATENT_DIM = 512
MLA_ROPE_DIM = 64
MLA_ABSORBED_KV_HEADS = 1
FIA_MAX_KV_KERNEL_BLOCK_SIZE = 512
QUANT_LIGHTNING_INDEXER_MAX_KV_KERNEL_BLOCK_SIZE = 1024
MX_QUANT_BLOCK_ELEMENTS = 32
PACKED_FOUR_BIT_ELEMS_PER_BYTE = 2
MIN_Q_VIEW_RANK_3D = 3
MIN_Q_VIEW_RANK_4D = 4
KV_HEAD_AXIS = -2
DOUBLE_BUFFER_FACTOR = 2
_FOUR_BIT_QUANT_DTYPES: frozenset[str] = frozenset({
    "int4", "fp4", "fp4_e2m1", "mxfp4", "w4a8", "w4a16", "compressed_tensors_w4a16",
})
_MX_QUANT_MARKERS: frozenset[str] = frozenset({
    "mxfp8", "mx_fp8", "mxfp4", "mx_fp4", "fp8_e8m0", "dynamic_mx32",
})
_STRUCTURED_ATTN_GEOMETRY_KEYS: tuple[str, ...] = (
    "gqa_decode",
    "gqa_prefill",
    "mla_decode",
    "mla_prefill",
    "paged_mla_geometry",
    "indexed_attention_geometry",
    "attention_tensor_view",
)
_LIGHTNING_INDEXER_BUILDERS: frozenset[str] = frozenset({
    "lightning_indexer",
    "pool_key_indexer",
})
_KV_OP_BUILDERS: frozenset[str] = frozenset({
    "absorbed_mla", "fused_infer_attention", "incre_flash_attention",
    "fusion_attention", "sparse_flash_attention", "mixed_quant_sparse_mla",
    "block_sparse_attention_c8", "scatter_pa_kv_cache", "scatter_index_cache",
    "lightning_indexer", "pool_key_indexer", "kv_compress_epilog",
})
_RECURRENT_4D_BUILDERS: frozenset[str] = frozenset({
    "recurrent_gated_delta_rule", "recurrent_gdn_recover_ssm", "fused_recurrent_kda",
    "chunk_gated_delta_rule", "chunk_gdn_fwd_prepare", "chunk_gdn_fwd_h",
    "chunk_gdn_fwd_o", PCP_HUPDATE_BUILDER, "chunk_kda_fwd",
    "kda_chunk_products", "kda_wy_transform", "kda_chunk_output",
})
_STATEFUL_RECURRENT_BUILDERS: frozenset[str] = frozenset({
    *_RECURRENT_4D_BUILDERS,
    "ssm_state_gather", "ssm_state_scatter", "key_pool",
    "causal_conv1d_update", "causal_conv1d_fn", "fused_gdn_gating",
})
_TOKEN_FIRST_4D_RECIPES: tuple[str, ...] = ("_hat_", "kda_decay", "token_first")
_HEAD_FIRST_4D_RECIPES: tuple[str, ...] = ("head_first", "A_caller_copy")
_CLAMP_ABI_MARKERS: tuple[str, ...] = ("clamp", "clipbyvalue")
_SLICE_DEFAULT_ABI = cann_symbols.InplaceCopy
_NON_CUBE_PRESERVED_DTYPES: frozenset[str] = frozenset({
    "fp32", "float32", "int32", "int64", "uint8", "bool",
})
_SITU_ELEMENTWISE_BUILDERS: Mapping[str, tuple[str, str]] = MappingProxyType({
    "situ_gate_div": ("vector_mul_gate", cann_symbols.Divs),
    "situ_up_div": ("vector_mul_gate", cann_symbols.Divs),
    "situ_gate_tanh": ("situ_activation", cann_symbols.Tanh),
    "situ_up_tanh": ("situ_activation", cann_symbols.Tanh),
    "situ_gate_scale": ("vector_mul_gate", cann_symbols.Muls),
    "situ_up_scale": ("vector_mul_gate", cann_symbols.Muls),
    "situ_gate_sigmoid": ("sigmoid", cann_symbols.Sigmoid),
    "situ_gate_mul": ("vector_mul_gate", cann_symbols.Mul),
    "situ_prod_mul": ("vector_mul_gate", cann_symbols.Mul),
})
L2_CLIFF_LOW_RATIO = 0.5
L2_CLIFF_HIGH_RATIO = 1.5
UB_SCORE_ELEM_BYTES = 4
MIN_POSITIVE_DENOM = 1e-12
ROUND_PCT_DIGITS = 4
ROUND_US_DIGITS = 6
HEX_DIGEST_SHORT = 16
FRACTAL_NZ_FORMAT_CODE = 29
DEFAULT_LEGACY_SKUS: tuple[str, ...] = ("Ascend910B4", "Ascend910_9362", "Ascend910_9382")
DEFAULT_LOCAL_KV_ABI_DIVISOR = 16
HOST_ALIGNMENT_SLAB_BYTES = 2 * MIB_BYTES
HELDOUT_BATCH = 16
HELDOUT_KV_SET: frozenset[int] = frozenset({16384, 262144, 409600})
HELDOUT_MATRIX_ROWS: frozenset[int] = frozenset({3, 12, 96, 384, 1536, 3072})
MISSING_LAYER = -1

EXPERT_BYTES_PER_ELEMENT: Mapping[str, float] = MappingProxyType({
    "bf16": 2.0, "fp16": 2.0, "fp32": 4.0, "fp8_e4m3": 1.0, "fp8_e5m2": 1.0,
    "int8": 1.0, "mxfp8": 1.0, "mxfp4": 0.5, "fp4": 0.5, "fp4_e2m1": 0.5,
    "int4": 0.5, "w4a8": 0.5, "w4a16": 0.5, "compressed_tensors_w4a16": 0.5,
    "mxfp4_routed_only": 0.5,
})
ELEMENT_BYTES: Mapping[str, int] = MappingProxyType({
    "bf16": 2, "fp16": 2, "fp32": 4, "int8": 1, "int4": 1,
    "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1, "mxfp8": 1, "mxfp4": 1,
})


class MatrixTopology(Protocol):
    parallel: ParallelSpec
    def ranks(self, replica: int, stage: int) -> Sequence[int]: ...
    def groups(self, axis: str, replica: int, stage: int, *, metadata: Mapping[str, _MatrixValue]) -> Sequence[Sequence[int]]: ...
    def expert_tp_groups(self, *, replica: int, stage: int) -> Sequence[Sequence[int]]: ...


@runtime_checkable
class _DataParallelPlacement(Protocol):
    @property
    def dp(self) -> int: ...


@runtime_checkable
class _ExternalDataParallelPlacement(Protocol):
    @property
    def external_dp(self) -> int: ...


@runtime_checkable
class _PipelinePlacement(Protocol):
    @property
    def pp(self) -> int: ...


@runtime_checkable
class _TopologyWithParallel(Protocol):
    @property
    def parallel(self) -> _DataParallelPlacement | _ExternalDataParallelPlacement | _PipelinePlacement | None: ...


def _topology_degrees(topology: _TopologyWithParallel | None) -> tuple[int, int, int]:
    parallel = topology.parallel if topology is not None else None
    dp = ext_dp = pp = 1
    match parallel:
        case _DataParallelPlacement(dp=dp):
            pass
    match parallel:
        case _ExternalDataParallelPlacement(external_dp=ext_dp):
            pass
    match parallel:
        case _PipelinePlacement(pp=pp):
            pass
    return max(1, int(dp or 1)), max(1, int(ext_dp or 1)), max(1, int(pp or 1))


@runtime_checkable
class _DensePrefixModel(Protocol):
    @property
    def first_k_dense_replace(self) -> int: ...


@runtime_checkable
class _LegacyIndexerHeads(Protocol):
    @property
    def index_n_heads(self) -> int: ...


@runtime_checkable
class _LegacyIndexerWidth(Protocol):
    @property
    def index_head_dim(self) -> int: ...


@runtime_checkable
class _RuntimeWithCacheDtype(Protocol):
    @property
    def kv_cache_dtype(self) -> str: ...


def _runtime_cache_dtype(runtime: Software) -> str:
    return runtime.kv_cache_dtype if isinstance(runtime, _RuntimeWithCacheDtype) else ""


class BenchTopologyError(ValueError):
    """Structured error raised when collective topology resolution fails."""


class BenchGeometryError(ValueError):
    """Structured error raised when a fabric route cannot be physically realized."""


class PlanError(RuntimeError):
    """Structured error raised on invalid plan geometry, ledger, or routing."""


COLLECTIVE_BUILDERS: frozenset[str] = frozenset({
    "all_reduce", "quantized_all_reduce", "all_gather", "reduce_scatter",
    "all_to_all", "all_to_all_v", "mc2_dispatch", "mc2_combine",
    "mc2_dispatch_v3", "mc2_combine_v3", "megamoe_fused_mc2", "p2p_send_recv",
})

def _resolve_unit_offset_rms_norm_binding() -> tuple[str, str]:
    """Resolve CANN unit-offset RMSNorm ``(builder, abi_symbol)`` from ``ProbedAbiRegistry``."""
    reg = resolve_abi_registry()
    for arch in sorted(reg.archs):
        for entry in reg.get_snapshot(arch).entries:
            if (
                entry.backend_kind == CANN_API_BACKEND
                and entry.graph_motif.endswith("_rms_norm")
                and "unit-offset" in entry.probe_domain_note.lower()
            ):
                return (str(entry.graph_motif), str(entry.symbol_or_kernel))
    return ("rms_norm", cann_symbols.RmsNorm)


_UNIT_OFFSET_RMS_NORM_BINDING = _resolve_unit_offset_rms_norm_binding()

BUILDERS: frozenset[str] = frozenset({
    *COLLECTIVE_BUILDERS, BOUNDARY_BUILDER,
    "all_gather_matmul", "matmul_reduce_scatter",
    "add_rms_norm_quant", "rms_norm_quant", "add_rms_norm", _UNIT_OFFSET_RMS_NORM_BINDING[0],
    "rms_norm", "layer_norm", "swiglu_oai", "swiglu", "geglu", "gelu",
    "situ_activation", "silu_mul", "sigmoid", "softmax",
    "dequant_swiglu_quant", "swiglu_dynamic_quant", "dequant_situ_quant",
    "dynamic_quant", "grouped_matmul_swiglu_quant", "grouped_matmul",
    "mla_prolog_v3", "mla_prolog_v2", "mla_kv_compressor",
    "dcp_lse_attention_merge", "dcp_query_pack", "dcp_output_pack",
    "mixed_quant_sparse_mla", "sparse_flash_attention", "absorbed_mla",
    "block_sparse_attention_c8", "incre_flash_attention", "fusion_attention",
    "fused_infer_attention", "pool_key_indexer", "lightning_indexer",
    "indexer_quant_cache", "key_pool", "kv_compress_epilog", "histogram_v2",
    "scatter_pa_kv_cache", "scatter_index_cache",
    "moe_gating_topk_hash", "moe_gating_topk", "indexer_topk",
    "moe_init_routing", "moe_token_permute", "strided_gather",
    "moe_token_unpermute", "moe_ffn", "split_qkv_rmsnorm_rope", "rotary_embedding",
    "causal_conv1d_fn", "causal_conv1d_update", "fused_gdn_gating",
    "chunk_gated_delta_rule", "chunk_gdn_fwd_prepare", "chunk_gdn_fwd_h",
    "chunk_gdn_fwd_o", PCP_HUPDATE_BUILDER, "recurrent_gdn_recover_ssm",
    "recurrent_gated_delta_rule", "fused_recurrent_kda", "chunk_kda_fwd",
    "kda_chunk_products", "kda_wy_transform", "kda_chunk_output",
    "kda_triangular_solve", "ssm_state_gather", "ssm_state_scatter",
    "hc_pre", "hc_post", "hc_combine_norm", "mhc_stream_mix",
    "attn_res_prefix", "ple_lookup", "engram_ngram_hash", "engram_uva_h2d",
    "gated_mul_add", "vocab_embedding", "rejection_sampler",
    "categorical_sampler", "quant_matmul", "matmul", "l2_norm",
    "rms_norm_gated", "vector_add", "muls_add", "vector_mul_gate",
    "vector_pack_indices", "index_add", "tensor_pad", "dtype_cast",
    "tensor_copy", "tensor_fill",
})

_CANONICAL_DENSE_GEMM_FAMILIES: tuple[str, ...] = (
    "gemm", "matmul", "linear", "dense_gemm", "qkv_projection", "output_projection",
    "gate_up_projection", "down_projection", "index_projection", "gate_projection",
    "projection", "latent_projection", "router", "logits", "attention_qk",
    "attention_pv", "vision_merge", "matrix", "quant_matmul",
)
_CANONICAL_GROUPED_GEMM_FAMILIES: tuple[str, ...] = (
    "grouped_moe", "grouped_gemm", "gemm", "moe", "mx_quant_matrix",
)
_CANONICAL_VECTOR_FAMILIES: tuple[str, ...] = (
    "vector", "elementwise", "activation", "rmsnorm", "add_rmsnorm",
    "rmsnorm_quant", "add_rmsnorm_quant", "layer_norm", "quantize",
    "rotary", "cache_store", "embedding", "hyper_connections", "engram",
)
_CANONICAL_RECURRENT_FAMILIES: tuple[str, ...] = (
    "linear_attention", "recurrent", "recurrent_scan", "recurrent_vector",
    "recurrent_local", "recurrent_output", "gdn_prefill", "gdn", "kda", "kda_recurrent",
)

BUILDER_TO_CANONICAL_FAMILY_MAP: Mapping[str, tuple[str, ...]] = MappingProxyType({
    # Collectives & MC2
    "all_reduce": ("allreduce", "all_reduce", "tp_allreduce"),
    "quantized_all_reduce": ("allreduce", "quantized_all_reduce", "tp_allreduce"),
    "all_gather": ("allgather", "all_gather", "engram_broadcast", "dcp_allgather", "comm_overlap"),
    "reduce_scatter": ("reduce_scatter",),
    "all_to_all": ("alltoall", "all_to_all"),
    "all_to_all_v": ("alltoallv", "all_to_all_v", "engram_ids"),
    "p2p_send_recv": ("p2p", "pp_p2p", "cache_transfer", "state_publish", "state_transfer", "p2p_send_recv"),
    "mc2_dispatch": ("mc2_protocol", "moe_transport", "alltoall", "alltoallv", "mc2_dispatch"),
    "mc2_combine": ("mc2_protocol", "moe_transport", "alltoall", "alltoallv", "mc2_combine"),
    "mc2_dispatch_v3": ("mc2_protocol", "moe_transport", "alltoall", "alltoallv", "mc2_dispatch_v3"),
    "mc2_combine_v3": ("mc2_protocol", "moe_transport", "alltoall", "alltoallv", "mc2_combine_v3"),
    "megamoe_fused_mc2": ("mc2_protocol", "moe_ffn", "moe_transport", "routing", "mhc", "alltoall", "alltoallv"),
    "all_gather_matmul": ("sp_matmul_collective", "allgather", "gemm", "all_gather_matmul"),
    "matmul_reduce_scatter": ("sp_matmul_collective", "reduce_scatter", "gemm", "matmul_reduce_scatter"),
    BOUNDARY_BUILDER: ("barrier", "event", "hccl_boundary", BOUNDARY_BUILDER),
    # Dense & Grouped GEMM
    "matmul": _CANONICAL_DENSE_GEMM_FAMILIES,
    "quant_matmul": _CANONICAL_DENSE_GEMM_FAMILIES,
    "dense_gemm": _CANONICAL_DENSE_GEMM_FAMILIES,
    "gemm": _CANONICAL_DENSE_GEMM_FAMILIES,
    "linear": _CANONICAL_DENSE_GEMM_FAMILIES,
    "grouped_matmul": _CANONICAL_GROUPED_GEMM_FAMILIES,
    "grouped_matmul_swiglu_quant": _CANONICAL_GROUPED_GEMM_FAMILIES,
    # Norms, Activations & Quantize
    "add_rms_norm_quant": ("add_rmsnorm_quant", "add_rmsnorm", "rmsnorm_quant", "rmsnorm", "quantize", "vector"),
    "rms_norm_quant": ("rmsnorm_quant", "add_rmsnorm_quant", "rmsnorm", "quantize", "vector"),
    "add_rms_norm": ("add_rmsnorm", "add_rmsnorm_quant", "rmsnorm", "vector"),
    "rms_norm": ("rmsnorm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant", "layer_norm", "vector"),
    "rmsnorm": ("rmsnorm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant", "layer_norm", "vector"),
    _UNIT_OFFSET_RMS_NORM_BINDING[0]: ("rmsnorm", "add_rmsnorm", "rmsnorm_quant", "layer_norm", "vector"),
    "layer_norm": ("layernorm", "layer_norm", "rmsnorm", "vector"),
    "rms_norm_gated": ("rms_norm_gated", "elementwise", "rmsnorm", "layer_norm", "vector"),
    "l2_norm": ("l2_norm", "elementwise", "rmsnorm", "vector"),
    "swiglu_oai": ("swiglu", "activation", "swiglu_oai", "vector"),
    "swiglu": ("swiglu", "activation", "vector"),
    "geglu": ("geglu", "activation", "vector"),
    "gelu": ("gelu", "activation", "vector"),
    "situ_activation": ("situ", "activation", "elementwise", "vector"),
    "silu_mul": ("activation", "silu_mul", "vector"),
    "sigmoid": ("sigmoid", "activation", "elementwise", "vector"),
    "softmax": ("softmax", "attention_softmax", "activation", "vector"),
    "dequant_swiglu_quant": ("dequant_swiglu_quant", "quantize", "swiglu", "activation", "vector"),
    "swiglu_dynamic_quant": ("quantize", "swiglu", "activation", "swiglu_dynamic_quant", "vector"),
    "dequant_situ_quant": ("quantize", "situ", "dequant_situ_quant", "vector"),
    "dynamic_quant": ("quantize", "rmsnorm_quant", "add_rmsnorm_quant", "vector"),
    # Attention, MLA, Sparse Indexer & KV Cache
    "mla_prolog_v3": ("mla", "mla_prolog", "mla_prolog_v3"),
    "mla_prolog_v2": ("mla_prolog", "mla", "mla_prolog_v2"),
    "mla_kv_compressor": ("compressed_attention", "mla_kv_compressor", "kv_compress_epilog", "mla"),
    "dcp_lse_attention_merge": ("attention_merge", "dcp_lse_attention_merge", "attention"),
    "dcp_query_pack": ("dcp_query_pack", "elementwise", "vector"),
    "dcp_output_pack": ("dcp_output_pack", "elementwise", "vector"),
    "mixed_quant_sparse_mla": ("mla", "attention", "sparse_attention", "mixed_quant_sparse_mla"),
    "sparse_flash_attention": ("attention", "sparse_attention", "mla", "sparse_flash_attention"),
    "absorbed_mla": ("mla", "paged_mla", "attention"),
    "paged_mla": ("mla", "paged_mla", "attention"),
    "block_sparse_attention_c8": ("attention", "block_sparse_attention_c8"),
    "incre_flash_attention": ("attention", "incre_flash_attention"),
    "fusion_attention": ("attention", "fusion_attention"),
    "fused_infer_attention": ("attention", "fused_infer_attention"),
    "pool_key_indexer": ("sparse_indexer", "indexer", "lightning_indexer", "pool_key_indexer"),
    "lightning_indexer": ("sparse_indexer", "indexer", "lightning_indexer"),
    "indexer_quant_cache": ("indexer_quant_cache", "sparse_indexer", "indexer", "cache_store"),
    "key_pool": ("key_pool", "sparse_indexer", "cache_store"),
    "kv_compress_epilog": ("kv_compress_epilog", "cache_store", "kv_cache_write"),
    "histogram_v2": ("histogram", "histogram_v2", "vector"),
    "scatter_pa_kv_cache": ("cache_store", "kv_cache_write", "kv_cache", "scatter", "paged_attention", "vector"),
    "scatter_index_cache": ("cache_store", "kv_cache_write", "kv_cache", "scatter", "vector"),
    "kv_cache_write": ("cache_store", "kv_cache_write", "kv_cache", "scatter", "paged_attention", "vector"),
    # MoE Routing, TopK & Permute
    "moe_gating_topk_hash": ("topk", "moe_routing", "routing", "moe_gating_topk_hash"),
    "moe_gating_topk": ("topk", "moe_routing", "routing", "moe_gating_topk"),
    "indexer_topk": ("topk", "indexer", "sparse_indexer", "indexer_topk"),
    "moe_init_routing": ("moe_init_routing", "routing", "moe_routing"),
    "moe_token_permute": ("routing", "moe_routing", "moe_token_permute"),
    "strided_gather": ("gather", "strided_gather", "tensor_select", "routing", "vector", "elementwise"),
    "moe_token_unpermute": ("routing", "moe_routing", "moe_token_unpermute"),
    "moe_ffn": ("moe_ffn", "grouped_moe", "moe"),
    # Rotary, Recurrent, Conv & SSM
    "split_qkv_rmsnorm_rope": ("rotary", "rmsnorm", "elementwise", "vector", "split", "qkv_split"),
    "rotary_embedding": ("rotary", "elementwise", "vector"),
    "causal_conv1d_fn": ("causal_conv", "causal_conv1d_fn", "short_convolution", "conv1d", "conv", "vector"),
    "causal_conv1d_update": ("causal_conv", "short_convolution", "conv1d", "elementwise", "conv", "vector"),
    "causal_conv1d_fwd": ("causal_conv", "causal_conv1d_fn", "short_convolution", "conv1d", "conv", "vector"),
    "fused_gdn_gating": ("gdn_gating", "elementwise", "linear_attention", "recurrent", "gdn", "vector"),
    "chunk_gated_delta_rule": _CANONICAL_RECURRENT_FAMILIES,
    "chunk_gdn_fwd_prepare": ("gdn_prepare", *_CANONICAL_RECURRENT_FAMILIES),
    "chunk_gdn_fwd_h": ("gdn_state", *_CANONICAL_RECURRENT_FAMILIES),
    "chunk_gdn_fwd_o": ("gdn_output", *_CANONICAL_RECURRENT_FAMILIES),
    PCP_HUPDATE_BUILDER: ("gdn_state", PCP_HUPDATE_BUILDER, *_CANONICAL_RECURRENT_FAMILIES),
    "recurrent_gdn_recover_ssm": ("recurrent_vector", *_CANONICAL_RECURRENT_FAMILIES),
    "recurrent_gated_delta_rule": ("recurrent_vector", *_CANONICAL_RECURRENT_FAMILIES),
    "fused_recurrent_kda": _CANONICAL_RECURRENT_FAMILIES,
    "chunk_kda_fwd": _CANONICAL_RECURRENT_FAMILIES,
    "kda_chunk_products": ("recurrent_local", *_CANONICAL_RECURRENT_FAMILIES),
    "kda_wy_transform": ("recurrent_local", *_CANONICAL_RECURRENT_FAMILIES),
    "kda_chunk_output": ("recurrent_output", *_CANONICAL_RECURRENT_FAMILIES),
    "kda_triangular_solve": ("triangular_solve", "kda", "linear_attention"),
    "ssm_state_gather": ("state_gather", "copy", "linear_attention", "recurrent", "vector"),
    "ssm_state_scatter": ("state_scatter", "elementwise", "linear_attention", "recurrent", "vector"),
    # Hyper-Connections, Engram, Embedding, Sampling & Vector Ops
    "hc_pre": ("mhc", "hyper_connections", "hc_pre", "vector", "elementwise"),
    "hc_post": ("mhc", "hyper_connections", "hc_post", "vector", "elementwise"),
    "hc_combine_norm": ("mhc", "hyper_connections", "hc_combine_norm", "rmsnorm", "vector", "elementwise"),
    "mhc_stream_mix": ("mhc", "hyper_connections", "mhc_stream_mix", "vector", "elementwise"),
    "attn_res_prefix": ("attn_res_prefix", "vector", "elementwise"),
    "ple_lookup": ("engram_gather", "engram", "embedding", "vector"),
    "engram_ngram_hash": ("engram_query", "engram", "vector"),
    "engram_uva_h2d": ("engram_rh2d", "kv_prefetch", "sparse_kv_offload", "engram"),
    "gated_mul_add": ("engram_apply", "engram", "elementwise", "vector"),
    "vocab_embedding": ("embedding", "vocab_embedding"),
    "rejection_sampler": ("acceptance", "sampling", "rejection_sampler"),
    "categorical_sampler": ("sampling", "confidence", "token_commit", "categorical_sampler"),
    "vector_add": ("elementwise", "residual_add", "add", *_CANONICAL_VECTOR_FAMILIES),
    "muls_add": ("elementwise", "muls_add", *_CANONICAL_VECTOR_FAMILIES),
    "vector_mul_gate": ("elementwise", "gate", "mul", *_CANONICAL_VECTOR_FAMILIES),
    "vector_pack_indices": ("elementwise", "vector_pack_indices", "vector"),
    "index_add": ("index_add", "scatter_add", "vector", "elementwise"),
    "tensor_pad": ("pad", "tensor_pad", "vector", "elementwise"),
    "dtype_cast": ("cast", "dtype_cast", "vector", "elementwise"),
    "tensor_copy": ("tensor_copy", "tensor_materialization", "tensor_view", "kv_cache_read", "copy", "slice", "vector"),
    "tensor_fill": ("tensor_fill", "zero_fill", "fill", "vector", "elementwise"),
})

_QUANT_DTYPES: frozenset[str] = frozenset({
    "int8", "int4", "w4a8", "w4a16", "w8a8", "fp8", "fp8_e4m3", "fp8_e5m2",
    "mxfp8", "mxfp4", "fp4", "fp4_e2m1",
})
_DENSE_GEMM_FAMILIES: frozenset[str] = frozenset({
    "gemm", "matmul", "linear", "qkv_projection", "output_projection",
    "gate_up_projection", "down_projection", "index_projection",
    "gate_projection", "projection", "router", "logits",
    "attention_qk", "attention_pv", "vision_merge",
})
_UNQUANTIZED_GEMM_ROLES: frozenset[str] = frozenset({
    "router", "logits", "attention_qk", "attention_pv", "vision_merge",
})
_ELEMENTWISE_ADD_RECIPES: frozenset[str] = frozenset({
    "residual_add", "expert_add", "draft_feature_add", "vector_add", "add",
    "catalog_engram_residual_add", "markov_bias", "attention_residual_mix",
    "catalog_aligner_bias", "catalog_vision_bias",
    "catalog_vision_residual", "router_correction_bias",
})
_ELEMENTWISE_MUL_GATE_RECIPES: frozenset[str] = frozenset({
    "attention_gate", "gated_output", "shared_gate_apply",
    "index_key_basis_scale", "index_query_basis_scale",
    "route_normalize", "router_group_mask",
})
_DIRECT_FAMILY_BUILDERS: Mapping[str, tuple[str, str]] = MappingProxyType({
    "allgather": ("all_gather", "hcclAllGather"),
    "engram_broadcast": ("all_gather", "hcclAllGather"),
    "dcp_allgather": ("all_gather", "hcclAllGather"),
    "engram_ids": ("all_to_all_v", "hcclAlltoAllV"),
    "reduce_scatter": ("reduce_scatter", "hcclReduceScatter"),
    "pp_p2p": ("p2p_send_recv", "hcclSendRecv"),
    "cache_transfer": ("p2p_send_recv", "hcclSendRecv"),
    "state_publish": ("p2p_send_recv", "hcclSendRecv"),
    "state_transfer": ("p2p_send_recv", "hcclSendRecv"),
    "add_rmsnorm": ("add_rms_norm", cann_symbols.AddRmsNorm),
    "layernorm": ("layer_norm", cann_symbols.LayerNorm),
    "geglu": ("geglu", cann_symbols.GeGluV2),
    "gelu": ("gelu", cann_symbols.Gelu),
    "situ": ("situ_activation", cann_symbols.Situ),
    "sigmoid": ("sigmoid", cann_symbols.Sigmoid),
    "softmax": ("softmax", cann_symbols.SoftmaxV2),
    "attention_softmax": ("softmax", cann_symbols.SoftmaxV2),
    "dequant_swiglu_quant": ("dequant_swiglu_quant", cann_symbols.DequantSwigluQuant),
    "attention_merge": ("dcp_lse_attention_merge", cann_symbols.RingAttentionUpdate),
    "indexer_quant_cache": ("indexer_quant_cache", cann_symbols.IndexerQuantCache),
    "key_pool": ("key_pool", cann_symbols.KeyPool),
    "kv_compress_epilog": ("kv_compress_epilog", cann_symbols.KvCompressEpilog),
    "histogram": ("histogram_v2", cann_symbols.HistogramV2),
    "moe_init_routing": ("moe_init_routing", cann_symbols.MoeInitRoutingV3),
    "causal_conv1d_fn": ("causal_conv1d_fn", cann_symbols.CausalConv1d),
    "short_convolution": ("causal_conv1d_update", cann_symbols.CausalConv1dUpdate),
    "conv1d": ("causal_conv1d_update", cann_symbols.CausalConv1dUpdate),
    "gdn_gating": ("fused_gdn_gating", "fused_gdn_gating_kernel"),
    "gdn_prepare": ("chunk_gdn_fwd_prepare", cann_symbols.ChunkGatedDeltaRuleFwdPrepare),
    "gdn_state": ("chunk_gdn_fwd_h", cann_symbols.ChunkFwdH),
    "gdn_output": ("chunk_gdn_fwd_o", cann_symbols.ChunkFwdO),
    "triangular_solve": ("kda_triangular_solve", "solve_tril_16x16_kernel"),
    "state_gather": ("ssm_state_gather", "_gather_ssm_states_kernel"),
    "state_scatter": ("ssm_state_scatter", "_scatter_ssm_states_kernel"),
    "attn_res_prefix": ("attn_res_prefix", cann_symbols.AttnResFwd),
    "engram_gather": ("ple_lookup", cann_symbols.Embedding),
    "engram_query": ("engram_ngram_hash", "engram_ngram_ids_kernel"),
    "engram_rh2d": ("engram_uva_h2d", "aclrtMemcpyAsync"),
    "engram_apply": ("gated_mul_add", cann_symbols.Mul),
    "embedding": ("vocab_embedding", cann_symbols.Embedding),
    "sampling": ("categorical_sampler", "_categorical_sample_kernel"),
    "confidence": ("categorical_sampler", "_categorical_sample_kernel"),
    "token_commit": ("categorical_sampler", "_categorical_sample_kernel"),
    "moe_ffn": ("megamoe_fused_mc2", cann_symbols.MegaMoe),
    "index_add": ("index_add", cann_symbols.IndexAdd),
    "scatter_add": ("index_add", cann_symbols.IndexAdd),
    "gather": ("strided_gather", cann_symbols.IndexSelect),
    "strided_gather": ("strided_gather", cann_symbols.IndexSelect),
    "tensor_select": ("strided_gather", cann_symbols.IndexSelect),
    "pad": ("tensor_pad", cann_symbols.PadV3),
    "cast": ("dtype_cast", cann_symbols.Cast),
    "tensor_copy": ("tensor_copy", cann_symbols.InplaceCopy),
    "tensor_materialization": ("tensor_copy", cann_symbols.InplaceCopy),
    "tensor_view": ("tensor_copy", cann_symbols.InplaceCopy),
    "slice": ("tensor_copy", cann_symbols.InplaceCopy),
    "tensor_fill": ("tensor_fill", cann_symbols.InplaceZero),
    "zero_fill": ("tensor_fill", cann_symbols.InplaceZero),
    "fill": ("tensor_fill", cann_symbols.InplaceZero),
    "dcp_query_pack": ("dcp_query_pack", "_q_gather_prep_head_major_kernel"),
    "dcp_output_pack": ("dcp_output_pack", "_pack_dcp_output_lse_kernel"),
    "sparse_indexer": ("lightning_indexer", cann_symbols.QuantLightningIndexerV2),
    "kv_cache_read": ("tensor_copy", cann_symbols.InplaceCopy),
    "kv_prefetch": ("engram_uva_h2d", "aclrtMemcpyAsync"),
    "sparse_kv_offload": ("engram_uva_h2d", "aclrtMemcpyAsync"),
    "comm_overlap": ("all_gather", "hcclAllGather"),
})

LADDER_KV_FAMILIES: frozenset[str] = frozenset({
    "attention", "compressed_attention", "indexer", "indexer_quant_cache",
    "kv_compress_epilog", "cache_store", "key_pool", "attn_res_prefix",
    "recurrent_scan", "recurrent_vector", "recurrent_local", "recurrent_output",
    "kda_recurrent", "short_convolution", "rotary",
})
_ROCE_STRICT_MARKERS = ("roce", "rdma", "scaleout", "scale_out")
_CROSS_NODE_LINK_MARKERS = (*_ROCE_STRICT_MARKERS, "inter_node", "inter_pod")
_TRITON_ABI_MARKERS = ("_kernel", "triton", "recompute_w_u")
_TORCH_NPU_ABI_MARKERS = ("torch_npu.", "torch.")


def _short_digest(value: BenchJson, prefix: str = "") -> str:
    return prefix + canonical_sha256(value)[:HEX_DIGEST_SHORT]


# ---------------------------------------------------------------------------
# Strict 1-to-1 Builder, ABI Backend, Topology, Fabric & Slot-Plan Resolvers
# ---------------------------------------------------------------------------

def _is_bound_abi_symbol(sym: str) -> bool:
    if not sym or sym in BANNED_IMPLEMENTATION_NAMES or sym.startswith("rewrite_formula:"):
        return False
    if sym.startswith((
        CANN_ENTRY_PREFIX, "Hccl", "hccl", "hcom_", "aclrt",
        "torch_npu.", "torch.", "catlass.", "dsl.", "triton.", "cann_ops_", "_",
    )):
        return True
    return "_kernel" in sym or sym[0].isupper()


def _is_mx_dynamic_quant(
    dtypes: Sequence[str],
    meta_dict: Mapping[str, _MatrixValue],
    rec: str,
    imp: str,
) -> bool:
    out_fmt = str(meta_dict.get("output_format") or "").strip().lower()
    if out_fmt == "int8":
        return False
    scale_fmt = str(meta_dict.get("activation_scale_format") or "").strip().lower()
    native_kind = str(meta_dict.get("native_norm_kind") or meta_dict.get("native_kind") or "").strip()
    imp_low = imp.lower()
    rec_low = rec.lower()
    if (
        out_fmt in _MX_QUANT_OUTPUT_DTYPES
        or scale_fmt == "fp8_e8m0"
        or native_kind in {"AddRmsNormDynamicMxQuant", "RmsNormDynamicMxQuant"}
        or "mxquant" in imp_low
        or "mx_quant" in rec_low
        or "mxquant" in rec_low
    ):
        return True
    if not out_fmt and not scale_fmt:
        return any(str(d).strip().lower() in _MX_QUANT_OUTPUT_DTYPES for d in dtypes)
    return False


def _resolve_locked_builder_abi(
    fam: str,
    rec: str,
    imp: str,
    dtypes: Sequence[str],
    meta_dict: Mapping[str, _MatrixValue],
) -> tuple[str, str] | None:
    if (
        rec in PCP_GDN_HUPDATE_ABIS
        or fam in PCP_GDN_HUPDATE_ABIS
        or imp in PCP_GDN_HUPDATE_ABIS
        or str(meta_dict.get("abi") or "").strip() in PCP_GDN_HUPDATE_ABIS
        or str(meta_dict.get("native_kind") or "").strip() in PCP_GDN_HUPDATE_ABIS
    ):
        return (PCP_HUPDATE_BUILDER, PCP_HUPDATE_KERNEL_ABI)
    if fam == "add_rmsnorm_quant":
        if _is_mx_dynamic_quant(dtypes, meta_dict, rec, imp):
            return ("add_rms_norm_quant", cann_symbols.AddRmsNormDynamicMxQuant)
        return ("add_rms_norm_quant", cann_symbols.AddRmsNormDynamicQuantV2)
    if fam == "rmsnorm_quant":
        if _is_mx_dynamic_quant(dtypes, meta_dict, rec, imp):
            return ("rms_norm_quant", cann_symbols.RmsNormDynamicMxQuant)
        return ("rms_norm_quant", cann_symbols.RmsNormDynamicQuant)
    return None


def resolve_builder_strict(
    family: str,
    recipe: str,
    impl: str,
    dtypes: Sequence[str],
    meta: Mapping[str, _MatrixValue] | None = None,
    *,
    model_id: str = "",
    layer_idx: int = -1,
    local_shape: Sequence[_MatrixValue] | None = None,
    phase: str = "",
) -> tuple[str, str]:
    """Resolve a builder and its proposed ABI for onboarding and structure declarations."""
    meta_dict = dict(meta or {})
    fam = str(family or "").strip()
    rec = str(recipe or "").strip()
    imp = str(impl or "").strip()
    if rec == "sparse_index_remap" or imp == "_remap_sort":
        return "vector_pack_indices", "_remap_sort"
    if rec == "candidate_sort_prepare" or imp == "_prepare_local_sort_inputs":
        return "vector_pack_indices", "_prepare_local_sort_inputs"
    if rec.startswith(("candidate_gather_scores", "candidate_gather_ids")) or imp in {
        "GatherElements", "GatherElementsV2",
    }:
        return "strided_gather", cann_symbols.GatherElements
    if rec == "pcp_hidden_restore":
        return "strided_gather", cann_symbols.IndexSelect
    if fam == "mhc" and rec == "hc_final_collapse_sigmoid":
        return "sigmoid", cann_symbols.Sigmoid
    if fam == "elementwise" and (
        rec == "SparseFlashMlaMetadata"
        or imp in {"SparseFlashMlaMetadata", cann_symbols.SparseFlashMlaMetadata}
    ):
        return "sparse_flash_mla_metadata", cann_symbols.SparseFlashMlaMetadata
    if fam == "attention_metadata" and rec == "generic_block_sparse_attention_metadata":
        return "generic_block_sparse_attention_metadata", cann_symbols.GenericBlockSparseAttentionMetadata
    if fam == "elementwise" and rec in {
        "clipped_swiglu_clamp", "clipped_swiglu_clamp_gate", "clipped_swiglu_clamp_up",
    }:
        return "clamp", cann_symbols.Clamp
    if fam == "elementwise" and rec == "clipped_swiglu_sigmoid":
        return "sigmoid", cann_symbols.Sigmoid
    if fam == "elementwise" and (rec == "compress_pool" or imp == cann_symbols.Compressor):
        return "mla_kv_compressor", cann_symbols.Compressor
    if fam in {"rotary", "vector", "elementwise"} and (
        rec == "output_inverse_rotary" or imp == cann_symbols.InplacePartialRotaryMul
    ):
        return "rotary_embedding", cann_symbols.InplacePartialRotaryMul
    if fam == "native_fusion" and str(meta_dict.get("fusion_role") or "").strip() == "mla_prolog":
        return "mla_prolog_v2", cann_symbols.MlaPrologV2WeightNz
    if fam == "elementwise" and rec == "router_routed_scale":
        return "muls_add", cann_symbols.Muls
    if fam in CONTROL_FAMILIES:
        return (BOUNDARY_BUILDER, fam)
    locked = _resolve_locked_builder_abi(fam, rec, imp, dtypes, meta_dict)
    if locked is not None:
        return locked
    has_quant = (
        any(str(d).lower() in _QUANT_DTYPES for d in dtypes)
        or str(meta_dict.get("weight_format") or "").lower() in _QUANT_DTYPES
        or str(meta_dict.get("dequant") or "").lower() not in {"", "none"}
    )
    resolved = _resolve_builder_family_rules(
        fam, rec, imp, has_quant, dtypes, meta_dict, phase=phase, local_shape=local_shape,
    )
    if resolved is None and fam in _DIRECT_FAMILY_BUILDERS:
        resolved = _DIRECT_FAMILY_BUILDERS[fam]
    if resolved is None and fam == "copy":
        resolved = ("tensor_copy", cann_symbols.InplaceCopy)
    if resolved is not None:
        builder, default_abi = resolved
        imp_low = imp.lower()
        explicit_cann = str(meta_dict.get("aclnn_symbol") or "").strip()
        is_slice_copy = (
            builder == "tensor_copy"
            or fam == "slice"
            or (
                "slice" in rec.lower()
                and fam in {"tensor_copy", "copy", "slice", "tensor_view", "tensor_materialization"}
            )
            or str(meta_dict.get("native_kind") or "").strip().lower() == "slice"
            or str(meta_dict.get("tensor_copy_kind") or "").strip().lower() == "strided_slice"
        )
        if is_slice_copy:
            if (
                explicit_cann
                and explicit_cann.lower() != "slice"
                and not any(m in explicit_cann.lower() for m in _CLAMP_ABI_MARKERS)
            ):
                return ("tensor_copy", explicit_cann)
            return ("tensor_copy", _SLICE_DEFAULT_ABI)
        if rec in _SITU_ELEMENTWISE_BUILDERS:
            if explicit_cann and not any(m in explicit_cann.lower() for m in _CLAMP_ABI_MARKERS):
                return (builder, explicit_cann)
            return (builder, default_abi)
        if builder == "dtype_cast" and explicit_cann and _is_bound_abi_symbol(explicit_cann):
            return (builder, explicit_cann)
        if builder == "fused_infer_attention" and "fusion_attention" in imp_low:
            return (builder, default_abi)
        if builder == "absorbed_mla" and (
            "fusion_attention" in imp_low or imp == cann_symbols.FusedInferAttentionScore
        ):
            return (builder, default_abi)
        return (builder, default_abi)
    hint: dict[str, _MatrixValue] = {
        "schema": ONBOARDING_HINT_SCHEMA,
        "model_id": str(model_id),
        "layer_idx": int(layer_idx),
        "family": fam,
        "recipe": rec,
        "implementation": imp,
        "local_shape": [int(x) if isinstance(x, int) else x for x in (local_shape or ())],
        "dtypes": [str(d) for d in dtypes],
        "metadata": {
            str(k): v for k, v in meta_dict.items()
            if isinstance(v, (str, int, float, bool, type(None)))
        },
        "agent_action": "inspect upstream kernel ABI and register explicit PhysicalRecipe + bench operator builder",
    }
    err = UnmodeledCapabilityError(
        capability=f"{fam}:{rec}:{imp}",
        entry="operator_matrix.resolve_builder_strict",
        code="unmodeled_bench_operator",
        message=json.dumps(hint, sort_keys=True),
        minimal_replay_input={
            "model_id": str(model_id), "layer_idx": int(layer_idx),
            "family": fam, "recipe": rec, "implementation": imp,
        },
    )
    # The legacy hint carries Python nulls and shape tuples. Preserve their
    # representation in the exception's public fields and structured gap.
    hints = (dict(hint),)
    onboarding_hint = dict(hints[0])
    state: dict[str, _MatrixValue] = {
        "payload": hint,
        "onboarding_hint": onboarding_hint,
        "unmodeled_structure_onboarding_hints": hints,
        "gap": {
            **err.gap,
            "onboarding_hint": onboarding_hint,
            "unmodeled_structure_onboarding_hints": list(hints),
        },
    }
    err.__setstate__(state)
    raise err


def _has_mx_quant_signal(dtypes: Sequence[str], meta_dict: Mapping[str, _MatrixValue]) -> bool:
    tokens = {
        str(d).strip().lower() for d in dtypes if d
    } | {
        str(meta_dict.get(k) or "").strip().lower()
        for k in (
            "linear_method", "weight_format", "weight_dtype", "output_format",
            "activation_quant_mode", "activation_scale_format", "weight_scale_dtype", "act_scale_dtype",
        )
    }
    return bool(tokens & _MX_QUANT_MARKERS) or any("mxfp" in t or "mx32" in t for t in tokens)


def _resolve_grouped_gemm_abi(
    has_quant: bool, dtypes: Sequence[str], meta_dict: Mapping[str, _MatrixValue],
) -> tuple[str, str]:
    is_mx = _has_mx_quant_signal(dtypes, meta_dict)
    if meta_dict.get("onchip_handoff_to"):
        return (
            ("grouped_matmul_swiglu_quant", cann_symbols.GroupedMatmulSwigluQuantV2)
            if is_mx else ("grouped_matmul_swiglu_quant", cann_symbols.GroupedMatmulSwigluQuantWeightNZ)
        )
    if is_mx or has_quant or meta_dict.get("weight_block") or meta_dict.get("activation_quant_mode"):
        return ("grouped_matmul", cann_symbols.GroupedMatmulV4)
    return ("grouped_matmul", cann_symbols.GroupedMatmul)


def _resolve_dense_gemm_abi(
    fam: str, rec: str, has_quant: bool, dtypes: Sequence[str], meta_dict: Mapping[str, _MatrixValue],
) -> tuple[str, str]:
    if not has_quant or fam in _UNQUANTIZED_GEMM_ROLES:
        return ("matmul", cann_symbols.Matmul)
    if _has_mx_quant_signal(dtypes, meta_dict):
        return ("quant_matmul", cann_symbols.QuantMatmulV5)
    w_fmt = str(meta_dict.get("weight_format") or meta_dict.get("linear_method") or "").strip().lower()
    dt_low = {str(d).strip().lower() for d in dtypes if d}
    if w_fmt in {"w4a16", "compressed_tensors_w4a16"} or "w4a16" in dt_low:
        return ("quant_matmul", cann_symbols.WeightQuantBatchMatmulV2)
    if (
        "v4" in rec.lower()
        or meta_dict.get("weight_block")
        or str(meta_dict.get("activation_quant_mode") or "").strip().lower() == "dynamic_per_token"
    ):
        return ("quant_matmul", cann_symbols.QuantMatmulV4)
    return ("quant_matmul", cann_symbols.QuantMatmulWeightNz)


def _resolve_builder_family_rules(
    fam: str,
    rec: str,
    imp: str,
    has_quant: bool,
    dtypes: Sequence[str],
    meta_dict: Mapping[str, _MatrixValue],
    *,
    phase: str = "",
    local_shape: Sequence[_MatrixValue] | None = None,
) -> tuple[str, str] | None:
    if fam == "sp_matmul_collective" or rec == "sp_matmul_collective_pipeline":
        direction = str(
            meta_dict.get("sp_collective_kind")
            or ("allgather" if meta_dict.get("pipeline_gather") and not meta_dict.get("pipeline_scatter")
                else "reduce_scatter")
        )
        return ("all_gather_matmul", cann_symbols.AllGatherMatmul) if (
            "all_gather" in direction or "allgather" in direction
        ) else ("matmul_reduce_scatter", cann_symbols.MatmulReduceScatter)
    if fam == "mc2_protocol":
        return _resolve_mc2_builder(rec, imp, meta_dict)
    if fam in {"alltoall", "alltoallv"}:
        return _resolve_alltoall_builder(fam, rec, imp, meta_dict)
    if fam in {"allreduce", "tp_allreduce"}:
        if (meta_dict.get("quantized_all_reduce")
                or meta_dict.get("quantized_all_reduce_applied")
                or rec == "quantized_all_reduce"):
            return ("quantized_all_reduce", "hcclAllReduceInt8")
        return ("all_reduce", "hcclAllReduce")
    if fam == "norm" and (rec == "rms_norm" or imp == cann_symbols.RmsNorm):
        return ("rms_norm", cann_symbols.RmsNorm)
    if fam == "rmsnorm":
        unit_builder, unit_abi = _UNIT_OFFSET_RMS_NORM_BINDING
        unit_native = unit_abi.removeprefix(CANN_ENTRY_PREFIX)
        if (
            _matrix_float(meta_dict.get("norm_weight_offset") or 0.0) != 0.0
            or str(meta_dict.get("native_norm_kind") or "") == unit_native
            or rec == unit_builder
            or imp in {unit_abi, unit_native}
        ):
            return (unit_builder, unit_abi)
        return ("rms_norm", cann_symbols.RmsNorm)
    if fam == "swiglu":
        return ("swiglu_oai", cann_symbols.SwiGluOai) if "oai" in rec else ("swiglu", cann_symbols.SwiGlu)
    if fam == "activation":
        if "swiglu" in rec:
            return ("swiglu_oai", cann_symbols.SwiGluOai) if "oai" in rec else ("swiglu", cann_symbols.SwiGlu)
        if "gelu" in rec:
            return ("gelu", cann_symbols.Gelu)
        return ("silu_mul", cann_symbols.Silu)
    if fam == "quantize":
        if rec == "swiglu_quantize":
            return ("swiglu_dynamic_quant", cann_symbols.SwigluQuant)
        if rec == "situ_quantize":
            return ("dequant_situ_quant", cann_symbols.DequantSituQuant)
        if rec in {"dynamic_quantize", "index_query_quantize", "quantize"} or "quant" in rec:
            return ("dynamic_quant", cann_symbols.DynamicQuantV2)
    if fam == "grouped_gemm" or (fam == "gemm" and rec in {"grouped_output_a", "grouped_output_b"}):
        return _resolve_grouped_gemm_abi(has_quant, dtypes, meta_dict)
    if fam == "mla" and rec == "draft_context_mla_prolog_v3":
        return ("mla_prolog_v3", cann_symbols.MlaPrologV3WeightNz)
    if fam == "mla_prolog" or rec in {"mla_prolog_v2", "mla_prolog", "mla_preprocess"}:
        return ("mla_prolog_v2", cann_symbols.MlaPrologV2WeightNz)
    if fam == "compressed_attention" and rec == CANN_COMPRESSOR_RECIPE:
        return ("mla_kv_compressor", cann_symbols.Compressor)
    if fam == "attention":
        return _resolve_attention_builder(rec, imp, meta_dict, phase=phase, local_shape=local_shape)
    if fam in {"lightning_indexer", "indexer"}:
        return _resolve_indexer_builder(fam, rec, imp)
    if fam in {"kv_cache_write", "cache_store"}:
        if rec in {"scatter_pa_kv_cache", "kv_store", "draft_context_kv_scatter"} or "kv" in rec:
            return ("scatter_pa_kv_cache", cann_symbols.ScatterPaKvCache)
        if rec in {"qsa_index_cache_write", "index_store", "cann_keypool_cache_write"} or "index" in rec:
            return ("scatter_index_cache", cann_symbols.ScatterNdUpdate)
    if fam == "topk":
        if rec == "moe_gating_topk":
            return ("moe_gating_topk_hash", cann_symbols.MoeGatingTopKHash) if "Hash" in imp else (
                "moe_gating_topk", cann_symbols.MoeGatingTopKSoftmaxV2
            )
        return ("indexer_topk", cann_symbols.TopkV2)
    if fam == "routing":
        return _resolve_routing_builder(rec, meta_dict)
    if fam == "rotary" or (fam == "elementwise" and rec in {"rotary", "v41_partial_rotary"}):
        if rec in {"split_qkv_rmsnorm_mrope_fused", "split_qkv_rmsnorm_rope_fused", "split_qkv_rmsnorm_rope_vnorm_fused"}:
            return ("split_qkv_rmsnorm_rope", "split_qkv_rmsnorm_mrope_kernel")
        return ("rotary_embedding", "torch_npu.npu_rotary_mul")
    if fam in {"gdn_prefill", "recurrent_vector", "recurrent_scan", "kda_recurrent", "recurrent_local", "recurrent_output"}:
        return _resolve_recurrent_builder(fam, rec, imp, meta_dict)
    if fam == "copy" and rec == "cann_keypool_state_gather":
        return ("ssm_state_gather", "_gather_ssm_states_kernel")
    if fam == "mhc":
        return _resolve_mhc_builder(rec)
    if fam == "acceptance" and rec == "speculative_acceptance":
        return ("rejection_sampler", "rejection_sample_kernel")
    if rec == "mc2_routed_expert_program":
        return ("megamoe_fused_mc2", cann_symbols.MegaMoe)
    if fam in _DENSE_GEMM_FAMILIES:
        return _resolve_dense_gemm_abi(fam, rec, has_quant, dtypes, meta_dict)
    if fam == "elementwise":
        return _resolve_elementwise_builder(rec, meta_dict)
    return None


def _resolve_mc2_builder(rec: str, imp: str, meta_dict: Mapping[str, _MatrixValue]) -> tuple[str, str] | None:
    if _matrix_int(meta_dict.get("mc2_mode") or 0) in {2, 3}:
        return ("megamoe_fused_mc2", cann_symbols.MegaMoe)
    native_kind = str(meta_dict.get("native_kind") or "")
    is_v2 = ("V2" in imp or "v2" in rec or native_kind.endswith("V2"))
    if "Dispatch" in imp or "dispatch" in rec or "Dispatch" in native_kind:
        return ("mc2_dispatch", cann_symbols.MoeDistributeDispatchV2) if is_v2 else (
            "mc2_dispatch_v3", cann_symbols.MoeDistributeDispatchV3
        )
    if "Combine" in imp or "combine" in rec or "Combine" in native_kind:
        return ("mc2_combine", cann_symbols.MoeDistributeCombineV2) if is_v2 else (
            "mc2_combine_v3", cann_symbols.MoeDistributeCombineV3
        )
    return None


def _resolve_alltoall_builder(fam: str, rec: str, imp: str, meta_dict: Mapping[str, _MatrixValue]) -> tuple[str, str] | None:
    if _matrix_int(meta_dict.get("mc2_mode") or 0) in {2, 3}:
        return ("megamoe_fused_mc2", cann_symbols.MegaMoe)
    transport = str(meta_dict.get("moe_transport_kind") or "").strip().lower()
    native_kind = str(meta_dict.get("native_kind") or "")
    imp_low = imp.lower()
    is_explicit_mc2 = (
        rec == "arch22_v2_declared_peer_channel"
        or "mc2" in transport
        or "arch22_v2" in transport
        or "arch35_fullmesh" in transport
        or "moedistributedispatch" in imp_low
        or "moedistributecombine" in imp_low
        or "MoeDistributeDispatch" in native_kind
        or "MoeDistributeCombine" in native_kind
    )
    if is_explicit_mc2 and "hcclalltoall" not in imp_low and transport != "alltoall":
        is_v2 = ("v2" in imp_low or "v2" in rec or native_kind.endswith("V2") or "arch22_v2" in transport)
        if "combine" in imp_low or "combine" in rec or "Combine" in native_kind:
            return ("mc2_combine", cann_symbols.MoeDistributeCombineV2) if is_v2 else (
                "mc2_combine_v3", cann_symbols.MoeDistributeCombineV3
            )
        return ("mc2_dispatch", cann_symbols.MoeDistributeDispatchV2) if is_v2 else (
            "mc2_dispatch_v3", cann_symbols.MoeDistributeDispatchV3
        )
    if rec in {"all_to_all", "dcp_output_alltoall"}:
        return ("all_to_all", "hcclAlltoAll")
    if (
        fam == "alltoallv"
        or "alltoallv" in imp_low
        or rec in {"alltoall", "all_to_all_v", "expert_quantized_dispatch", "expert_scale_dispatch"}
    ):
        return ("all_to_all_v", "hcclAlltoAllV")
    return ("all_to_all", "hcclAlltoAll")


def _extract_attention_dims_for_builder(
    meta_dict: Mapping[str, _MatrixValue], local_shape: Sequence[_MatrixValue] | None,
) -> tuple[int, int]:
    """Resolve ``(head_dim, kv_heads)`` from structured attention metadata or local shape."""
    head_dim = _matrix_int(meta_dict.get("head_dim") or 0)
    kv_heads = _matrix_int(meta_dict.get("kv_heads") or meta_dict.get("key_heads") or 0)
    tv = meta_dict.get("attention_tensor_view")
    if isinstance(tv, Mapping):
        q_sh = tuple(int(x) for x in _collection(tv.get("query_shape") or ()) if isinstance(x, int))
        k_sh = tuple(int(x) for x in _collection(tv.get("key_shape") or tv.get("cache_head_shape") or ()) if isinstance(x, int))
        head_dim = head_dim or _matrix_int(tv.get("head_dim") or (q_sh[-1] if len(q_sh) >= MIN_Q_VIEW_RANK_3D else 0))
        kv_heads = kv_heads or _matrix_int(tv.get("kv_heads") or (k_sh[KV_HEAD_AXIS] if len(k_sh) >= 2 else 0))
    for gqa_key in ("gqa_decode", "gqa_prefill"):
        gqa = meta_dict.get(gqa_key)
        if isinstance(gqa, Mapping):
            head_dim = head_dim or _matrix_int(gqa.get("head_dim") or 0)
            kv_heads = kv_heads or _matrix_int(gqa.get("kv_heads") or 0)
    abi = meta_dict.get("native_attention_abi")
    if isinstance(abi, Mapping):
        head_dim = head_dim or _matrix_int(abi.get("latent_width") or 0)
    if not head_dim and local_shape:
        dims = [int(d) for d in local_shape if isinstance(d, int) and not isinstance(d, bool) and d > 0]
        if len(dims) >= MIN_Q_VIEW_RANK_3D:
            head_dim = dims[-1]
    return head_dim, kv_heads


def _resolve_attention_builder(
    rec: str,
    imp: str,
    meta_dict: Mapping[str, _MatrixValue],
    *,
    phase: str = "",
    local_shape: Sequence[_MatrixValue] | None = None,
) -> tuple[str, str] | None:
    rec_low = rec.lower()
    imp_low = imp.lower()
    if rec == "cann_mixed_quant_sparse_flash_mla" or imp == cann_symbols.MixedQuantSparseFlashMla:
        return ("mixed_quant_sparse_mla", cann_symbols.MixedQuantSparseFlashMla)
    if rec in {"sparse_flash_attention", "dsa_sparse_attention"} or imp == "SparseFlashAttention":
        return ("sparse_flash_attention", cann_symbols.SparseFlashAttention)
    raw_is_prefill = meta_dict.get("is_prefill")
    eff_phase = str(phase or meta_dict.get("phase") or "").strip().lower()
    is_decode = (
        (raw_is_prefill is not None and _matrix_int(raw_is_prefill) == 0)
        or eff_phase == "decode"
        or bool(meta_dict.get("gqa_decode") or meta_dict.get("mla_decode") or meta_dict.get("paged_mla_geometry"))
        or "decode" in rec_low
    )
    has_mla_geometry = (
        isinstance(meta_dict.get("paged_mla_geometry"), Mapping)
        or isinstance(meta_dict.get("indexed_attention_geometry"), Mapping)
        or bool(meta_dict.get("mla_decode"))
    )
    eff_head_dim, eff_kv_heads = _extract_attention_dims_for_builder(meta_dict, local_shape)
    is_mla_decode = has_mla_geometry or (
        is_decode and eff_head_dim == MLA_LATENT_DIM and eff_kv_heads == MLA_ABSORBED_KV_HEADS
    )
    if (
        rec in {
            "ascend_paged_mla_decode_arch22", "ascend_paged_mla_decode_arch35",
            "latent_attention0", "latent_attention_batch", "paired_mla_attention_analytic",
        }
        or "mla" in rec_low
        or is_mla_decode
    ):
        return ("absorbed_mla", cann_symbols.FusedInferAttentionScoreV4)
    if (
        str(meta_dict.get("cache_layout") or "") == "int8_fa3"
        or rec in {"gbsa_attention", "generic_block_sparse_attention", "block_sparse_attention"}
        or imp in {cann_symbols.BlockSparseAttention, cann_symbols.GenericBlockSparseAttention}
        or "blocksparseattention" in imp_low
    ):
        abi = cann_symbols.BlockSparseAttention if imp == cann_symbols.BlockSparseAttention else cann_symbols.GenericBlockSparseAttention
        return ("block_sparse_attention_c8", abi)
    if imp.startswith(cann_symbols.IncreFlashAttention):
        return ("incre_flash_attention", cann_symbols.IncreFlashAttention)
    if (
        is_decode
        or rec == "fused_infer_attention"
        or imp.startswith(cann_symbols.FusedInferAttentionScore)
    ):
        return ("fused_infer_attention", cann_symbols.FusedInferAttentionScore)
    if rec in {"flash_attention", "flash_attention_prefill"}:
        return ("fusion_attention", cann_symbols.FlashAttentionVarLenScoreV2)
    if "flash" in rec_low or "attention" in rec_low:
        return ("fused_infer_attention", cann_symbols.FusedInferAttentionScore)
    return None


def _resolve_indexer_builder(fam: str, rec: str, imp: str) -> tuple[str, str] | None:
    if fam == "lightning_indexer" and rec == "bf16_lightning_indexer_v2":
        return ("lightning_indexer", cann_symbols.LightningIndexerV2)
    if rec == "cann_pool_key_indexer" or imp == "PoolKeyIndexer":
        return ("pool_key_indexer", cann_symbols.PoolKeyIndexer)
    if rec in {"quant_lightning_indexer", "index_scores", "index_online_topk", "lightning_indexer"} or "index" in rec:
        return ("lightning_indexer", cann_symbols.QuantLightningIndexerV2)
    return None


def _resolve_routing_builder(rec: str, meta_dict: Mapping[str, _MatrixValue]) -> tuple[str, str] | None:
    if rec == "moe_init_routing_v3" or rec == "moe_init_routing":
        return ("moe_init_routing", cann_symbols.MoeInitRoutingV3)
    if rec == "route_pack":
        return ("moe_token_permute", cann_symbols.MoeTokenPermute)
    if rec == "router_weight_gather":
        return ("strided_gather", cann_symbols.GatherElements)
    if rec == "route_unpack":
        return ("megamoe_fused_mc2", cann_symbols.MegaMoe) if _matrix_int(meta_dict.get("mc2_mode") or 0) == 3 else (
            "moe_token_unpermute", cann_symbols.MoeTokenUnpermute
        )
    return None


def _resolve_recurrent_builder(fam: str, rec: str, imp: str, meta_dict: Mapping[str, _MatrixValue]) -> tuple[str, str] | None:
    if fam == "gdn_prefill" and rec == "gdn_phase6_arch22":
        return ("chunk_gated_delta_rule", cann_symbols.ChunkGatedDeltaRuleFwd)
    if fam == "recurrent_vector":
        if "recover_ssm" in rec or bool(meta_dict.get("recover_ssm")):
            return ("recurrent_gdn_recover_ssm", cann_symbols.RecurrentGatedDeltaRule)
        return ("recurrent_gated_delta_rule", cann_symbols.RecurrentGatedDeltaRule)
    if fam in {"recurrent_scan", "kda_recurrent"}:
        if rec.endswith(("recurrent_kda_arch22", "recurrent_kda_arch35")) or imp == "RecurrentKda":
            return ("fused_recurrent_kda", cann_symbols.RecurrentKda)
        if "gdn_state_contract" in meta_dict or "pcp_segment" in meta_dict:
            return ("chunk_gated_delta_rule", cann_symbols.ChunkGatedDeltaRuleFwd)
        if rec.startswith("recurrent_scan") or rec in {"chunk_kda_fwd", "chunk_kda_fwd_arch22"} or fam == "kda_recurrent":
            return ("chunk_kda_fwd", cann_symbols.ChunkKdaFwd)
    if fam == "recurrent_local":
        if rec.startswith("chunk_products"):
            return ("kda_chunk_products", cann_symbols.ChunkKdaFwdPrepare)
        if rec.startswith("wy_transform"):
            return ("kda_wy_transform", "recompute_w_u_fwd_kernel")
    if fam == "recurrent_output" and rec.startswith("recurrent_output"):
        return ("kda_chunk_output", cann_symbols.ChunkKdaFwdFinalize)
    return None


def _resolve_mhc_builder(rec: str) -> tuple[str, str] | None:
    if rec in {"hc_pre_fused", "hc_pre", "hc_pre_mix"}:
        return ("hc_pre", cann_symbols.HcPre)
    if rec in {"hc_post_fused", "hc_post", "hc_post_mix"}:
        return ("hc_post", cann_symbols.HcPost)
    if rec in {"hc_combine_norm", "hc_combine_rmsnorm"}:
        return ("hc_combine_norm", "_hc_combine_norm_kernel")
    if rec == "mc2_routed_expert_program":
        return ("megamoe_fused_mc2", cann_symbols.MegaMoe)
    if rec in {"hc_inverse_rms", "hc_normalize_scale_bias_gate", "hc_sinkhorn", "hc_gate_mix", "hc_combine"}:
        return ("mhc_stream_mix", f"mhc_{rec}_kernel")
    if rec == "hc_final_collapse_mix":
        return ("mhc_stream_mix", "mhc_hc_combine_kernel")
    return None


def _resolve_elementwise_builder(
    rec: str, meta_dict: Mapping[str, _MatrixValue] | None = None,
) -> tuple[str, str] | None:
    if rec == "short_convolution":
        return ("causal_conv1d_update", cann_symbols.CausalConv1dUpdate)
    if rec == "delta_gates":
        return ("fused_gdn_gating", "fused_gdn_gating_kernel")
    if rec == "recover_ssm_commit":
        return ("ssm_state_scatter", "_scatter_ssm_states_kernel")
    if rec in {"decode_q_l2norm", "decode_k_l2norm", "phase6_q_l2norm", "phase6_k_l2norm", "qk_l2norm"} or "l2norm" in rec:
        return ("l2_norm", "l2norm_fwd_kernel2")
    if rec == "linear_output_norm_gate":
        return ("rms_norm_gated", "_layer_norm_fwd_1pass_kernel_npu")
    if (
        rec in _ELEMENTWISE_ADD_RECIPES
        or rec.endswith(("_merger_bias", "_gamma_shift"))
        or bool((meta_dict or {}).get("weight_offset"))
    ):
        return ("vector_add", cann_symbols.Add)
    if rec in {"muls_add", "moe_muls_add"}:
        return ("muls_add", "muls_add_kernel")
    if rec in _ELEMENTWISE_MUL_GATE_RECIPES:
        return ("vector_mul_gate", cann_symbols.Mul)
    if rec in {"gdn_packed_prepare", "candidate_blocks", "candidate_pack"}:
        return ("vector_pack_indices", cann_symbols.IndexSelect)
    if rec in _SITU_ELEMENTWISE_BUILDERS:
        return _SITU_ELEMENTWISE_BUILDERS[rec]
    if rec == "dcp_query_pack":
        return ("dcp_query_pack", "_q_gather_prep_head_major_kernel")
    if rec == "dcp_output_pack":
        return ("dcp_output_pack", "_pack_dcp_output_lse_kernel")
    return None


def resolve_abi_backend(builder: str, upstream_abi: str, kernel_backend: str = "") -> str:
    """Resolve one canonical ``HARDWARE_USABLE_ABI_BACKENDS`` tag."""
    kb = str(kernel_backend or "").strip().lower()
    if kb in HARDWARE_USABLE_ABI_BACKENDS:
        return kb
    if "triton" in kb:
        return "triton"
    if "catlass" in kb:
        return "catlass"
    if "hccl" in kb or "mc2" in kb:
        return "hccl_mc2"
    if "torch_npu" in kb:
        return "torch_npu"
    if "csrc" in kb:
        return "third_party_wheel"
    if builder in COLLECTIVE_BUILDERS or str(upstream_abi).lower().startswith(("hccl", "hcom")):
        return "hccl_mc2"
    low_abi = str(upstream_abi or "").lower()
    if low_abi in {"_remap_sort", "_prepare_local_sort_inputs"} or any(
        marker in low_abi for marker in _TRITON_ABI_MARKERS
    ):
        return "triton"
    if any(low_abi.startswith(marker) for marker in _TORCH_NPU_ABI_MARKERS):
        return "torch_npu"
    return CANN_API_BACKEND


def resolve_fabric_collective_abi(collective_op: str) -> tuple[str, str]:
    """Resolve ``(builder_id, upstream_abi)`` for a fabric collective."""
    try:
        return _schema_resolve_fabric_collective_abi(collective_op)
    except ModelingError as exc:
        raise BenchTopologyError(str(exc)) from exc


_ONBOARDING_FAMILY_DEFAULTS: Mapping[str, tuple[str, str]] = MappingProxyType({
    "attention": ("attention", "latent_attention0"),
    "indexer": ("indexer", "lightning_indexer"),
    "sparse_indexer": ("indexer", "lightning_indexer"),
    "lightning_indexer": ("indexer", "lightning_indexer"),
    "rmsnorm": ("rmsnorm", "rmsnorm"),
    "add_rmsnorm": ("add_rmsnorm", "add_rmsnorm"),
    "layernorm": ("layernorm", "layernorm"),
    "swiglu": ("swiglu", "swiglu"),
    "rotary": ("elementwise", "rotary"),
    "gemm": ("gemm", "linear"),
    "matmul": ("gemm", "linear"),
    "linear": ("gemm", "linear"),
    "grouped_gemm": ("grouped_gemm", "grouped_matmul"),
    "routing": ("moe_init_routing", "moe_init_routing_v3"),
    "moe_init_routing": ("moe_init_routing", "moe_init_routing_v3"),
    "kv_compress_epilog": ("kv_compress_epilog", "kv_store"),
    "attention_merge": ("attention_merge", "dcp_lse_merge"),
    "dcp_allgather": ("dcp_allgather", "dcp_allgather"),
    "allgather": ("allgather", "allgather"),
    "allreduce": ("allreduce", "allreduce"),
    "alltoall": ("alltoall", "alltoall"),
    "reduce_scatter": ("reduce_scatter", "reduce_scatter"),
    "dcp_query_pack": ("elementwise", "dcp_query_pack"),
    "dcp_output_pack": ("elementwise", "dcp_output_pack"),
})

_BUILDER_REGISTRY_ABI_IDS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "absorbed_mla": (cann_symbols.FusedInferAttentionScore,),
    "lightning_indexer": (cann_symbols.LightningIndexer, cann_symbols.QuantLightningIndexerV2),
    "rms_norm": ("torch_npu.npu_rms_norm",),
    "add_rms_norm": ("torch_npu.npu_add_rms_norm", "AddRmsNormBias"),
    "layer_norm": ("_layer_norm_fwd_1pass_kernel_npu",),
    "swiglu": (cann_symbols.SwiGlu,),
    "rotary_embedding": ("torch_npu.npu_rotary_mul",),
    "matmul": (cann_symbols.Matmul,),
    "grouped_matmul": (cann_symbols.GroupedMatmul,),
    "moe_init_routing": ("torch_npu.npu_moe_init_routing_v2",),
    "kv_compress_epilog": (cann_symbols.KvRmsNormRopeCacheV2,),
    "dcp_lse_attention_merge": (cann_symbols.RingAttentionUpdateV2,),
    "all_gather": ("hcom_allGather",),
    "all_reduce": ("hcom_allReduce",),
    "all_to_all": ("hcom_alltoall", "hcom_alltoallv"),
    "all_to_all_v": ("hcom_alltoallv", "hcom_alltoall"),
    "reduce_scatter": ("hcom_reduceScatter",),
    "dcp_query_pack": ("_q_gather_prep_head_major_kernel",),
    "dcp_output_pack": ("_pack_dcp_output_lse_kernel", "_pack_dcp_output_lse_batched_kernel"),
})


def is_onboarding_family(family: str) -> bool:
    """Return True when ``family`` has a canonical onboarding builder/ABI mapping."""
    return str(family or "").strip() in _ONBOARDING_FAMILY_DEFAULTS


def resolve_onboarding_builder_and_abi(
    arch: str,
    family: str,
    recipe: str = "",
    *,
    prefer_quant_indexer: bool = False,
) -> tuple[str, str, str, str]:
    """Resolve ``(pfam, prec, builder, probed_abi_symbol)`` via canonical builder + ProbedAbiRegistry."""
    fam_key = str(family or "").strip()
    pfam, default_rec = _ONBOARDING_FAMILY_DEFAULTS.get(fam_key, (fam_key, str(recipe or fam_key)))
    prec = str(recipe or "").strip() or default_rec
    resolve_rec = "all_to_all" if (fam_key == "alltoall" and prec == "alltoall") else prec
    builder, upstream_abi = resolve_builder_strict(pfam, resolve_rec, "", ())
    cands = _BUILDER_REGISTRY_ABI_IDS.get(builder, (upstream_abi,))
    if builder == "lightning_indexer" and prefer_quant_indexer:
        cands = (cann_symbols.QuantLightningIndexerV2, cann_symbols.LightningIndexer)
    reg = resolve_abi_registry()
    for abi_id in cands:
        hits = reg.lookup(abi_id, arch, available_only=True)
        if hits:
            return pfam, default_rec, builder, str(hits[0].symbol_or_kernel)
    raise UnmodeledCapabilityError(
        capability="profiler_abi",
        entry=f"{arch}:{fam_key}",
        code="profiler_abi_unavailable",
        message=f"profiler_abi_unavailable:arch={arch}:family={fam_key}:candidates={list(cands)}",
    )


def attention_shape_dims(
    raw_meta: Mapping[str, _MatrixValue],
    dims: Sequence[int],
    *,
    sequences: int = 1,
    kv_length: int | None = None,
    phase: str = "decode",
) -> dict[str, int]:
    """Extract caller-faithful attention shape with explicit sequences, q_len, and kv_len."""
    seqs_val = max(1, int(sequences or 1))
    is_prefill = 1 if str(phase) == "prefill" else 0
    gqa = raw_meta.get("gqa_decode") or raw_meta.get("gqa_prefill")
    if isinstance(gqa, Mapping):
        reqs = gqa.get("requests") or ()
        s_cnt = len(_collection(reqs)) if reqs else seqs_val
        tokens = sum(_matrix_int(q) for q, _ in _pairs(reqs)) if reqs else (int(dims[0]) if dims else 0)
        seq_len = max((_matrix_int(q) + _matrix_int(c) for q, c in _pairs(reqs)), default=max(1, int(kv_length or tokens)))
        q_len = max((_matrix_int(q) for q, _ in _pairs(reqs)), default=max(1, tokens // max(1, s_cnt)))
        heads = _matrix_int(gqa.get("query_heads") or 1)
        return {
            "tokens": tokens, "sequences": s_cnt, "q_len": q_len, "kv_len": seq_len,
            "is_prefill": is_prefill, "heads": heads,
            "kv_heads": _matrix_int(gqa.get("kv_heads") or heads),
            "seq_len": seq_len, "head_dim": _matrix_int(gqa.get("head_dim") or DEFAULT_HEAD_DIM),
        }
    mla = raw_meta.get("paged_mla_geometry")
    if isinstance(mla, Mapping):
        kvs, ctxs = mla.get("kv_lengths") or (), mla.get("contexts") or ()
        s_cnt = len(_collection(kvs)) or len(_collection(ctxs)) or _matrix_int(mla.get("active_sequence_count") or 0) or seqs_val
        tokens = _matrix_int(mla.get("tokens") or (dims[0] if dims else s_cnt))
        heads = _matrix_int(mla.get("logical_heads") or mla.get("heads") or mla.get("query_heads") or 1)
        kv_heads = _matrix_int(mla.get("kv_heads") or MLA_ABSORBED_KV_HEADS)
        seq_len = (
            max((_matrix_int(v) for v in _collection(kvs)), default=1) if kvs
            else (
                _matrix_int(mla.get("kv_len")) if mla.get("kv_len")
                else max((_matrix_int(c) + 1 for c in _collection(ctxs)), default=max(1, int(kv_length or 1)))
            )
        )
        abi = raw_meta.get("native_attention_abi")
        latent = _matrix_int(
            mla.get("latent_width") or mla.get("head_dim")
            or (abi.get("latent_width") if isinstance(abi, Mapping) else 0)
            or MLA_LATENT_DIM
        )
        return {
            "tokens": tokens, "sequences": s_cnt, "q_len": max(1, tokens // max(1, s_cnt)),
            "kv_len": seq_len, "is_prefill": is_prefill, "heads": heads,
            "kv_heads": kv_heads, "seq_len": seq_len, "head_dim": latent,
        }
    idx = raw_meta.get("indexed_attention_geometry")
    if isinstance(idx, Mapping):
        seqs = idx.get("sequences") or ()
        kvs = idx.get("kv_lengths") or ()
        s_cnt = len(_collection(seqs)) or len(_collection(kvs)) or seqs_val
        tokens = sum(_matrix_int(q) for q, _ in _pairs(seqs)) if seqs else _matrix_int(idx.get("query") or (dims[0] if dims else 0))
        seq_len = (
            max((_matrix_int(q) + _matrix_int(c) for q, c in _pairs(seqs)), default=1) if seqs
            else (
                max((_matrix_int(v) for v in _collection(kvs)), default=1) if kvs
                else (
                    _matrix_int(idx.get("kv_len")) if idx.get("kv_len")
                    else max(1, _matrix_int(idx.get("query") or 0) + _matrix_int(idx.get("context") or 0) or int(kv_length or 1))
                )
            )
        )
        q_len = max((_matrix_int(q) for q, _ in _pairs(seqs)), default=max(1, tokens // max(1, s_cnt)))
        return {
            "tokens": tokens, "sequences": s_cnt, "q_len": q_len, "kv_len": seq_len,
            "is_prefill": is_prefill,
            "heads": _matrix_int(idx.get("heads") or idx.get("query_heads") or 1),
            "kv_heads": _matrix_int(idx.get("kv_heads") or MLA_ABSORBED_KV_HEADS),
            "seq_len": seq_len,
            "head_dim": _matrix_int(idx.get("latent") or idx.get("head_dim") or MLA_LATENT_DIM),
        }
    tv = raw_meta.get("attention_tensor_view")
    if isinstance(tv, Mapping):
        q_sh = tuple(int(x) for x in _collection(tv.get("query_shape") or ()) if isinstance(x, int))
        k_sh = tuple(int(x) for x in _collection(tv.get("key_shape") or tv.get("cache_head_shape") or ()) if isinstance(x, int))
        kvs = tv.get("kv_lengths") or ()
        s_cnt = len(_collection(kvs)) or _matrix_int(tv.get("sequences") or 0) or seqs_val
        tokens = _matrix_int(tv.get("tokens") or (q_sh[0] if q_sh else (int(dims[0]) if dims else 0)))
        heads = _matrix_int(tv.get("heads") or tv.get("query_heads") or (q_sh[1] if len(q_sh) >= 2 else 1))
        head_dim = _matrix_int(tv.get("head_dim") or (q_sh[-1] if len(q_sh) >= MIN_Q_VIEW_RANK_3D else DEFAULT_HEAD_DIM))
        kv_heads = _matrix_int(tv.get("kv_heads") or tv.get("num_kv_heads") or (k_sh[KV_HEAD_AXIS] if len(k_sh) >= 2 else 1))
        seq_len = (
            max((_matrix_int(v) for v in _collection(kvs)), default=1) if kvs else (
                _matrix_int(tv.get("kv_len") or tv.get("seq_len")) if (tv.get("kv_len") or tv.get("seq_len")) else (
                    k_sh[0] if len(k_sh) == MIN_Q_VIEW_RANK_3D else (
                        int(kv_length) if kv_length is not None else (
                            int(dims[1]) if len(dims) >= MIN_Q_VIEW_RANK_4D else max(1, tokens)
                        )
                    )
                )
            )
        )
        return {
            "tokens": tokens, "sequences": s_cnt, "q_len": max(1, tokens // max(1, s_cnt)),
            "kv_len": seq_len, "is_prefill": is_prefill, "heads": heads,
            "kv_heads": kv_heads, "seq_len": seq_len, "head_dim": head_dim,
        }
    tokens = int(dims[0]) if dims else 0
    heads = _matrix_int(raw_meta.get("heads") or (
        dims[2] if len(dims) >= MIN_Q_VIEW_RANK_4D else (dims[1] if len(dims) > 1 else 1)
    ))
    seq_len = (
        int(kv_length) if kv_length is not None else (
            int(dims[1]) if len(dims) >= MIN_Q_VIEW_RANK_4D
            else _matrix_int(raw_meta.get("seq_len") or (dims[2] if len(dims) > 2 else max(1, tokens)))
        )
    )
    return {
        "tokens": tokens, "sequences": seqs_val, "q_len": max(1, tokens // seqs_val),
        "kv_len": seq_len, "is_prefill": is_prefill, "heads": heads,
        "kv_heads": _matrix_int(raw_meta.get("key_heads") or heads), "seq_len": seq_len,
        "head_dim": int(dims[3]) if len(dims) > MIN_Q_VIEW_RANK_3D else _matrix_int(raw_meta.get("head_dim") or DEFAULT_HEAD_DIM),
    }


class _FabricMachine(Protocol):
    @property
    def ranks_per_node(self) -> int: ...

    @property
    def dies_per_package(self) -> int: ...


class _RankedDie(Protocol):
    @property
    def rank(self) -> int: ...


@runtime_checkable
class _DieNode(Protocol):
    @property
    def node(self) -> int: ...


@runtime_checkable
class _DiePackage(Protocol):
    @property
    def package(self) -> int: ...


@runtime_checkable
class _LinkMembers(Protocol):
    @property
    def members(self) -> Sequence[int] | None: ...


@runtime_checkable
class _LinkChannel(Protocol):
    @property
    def channel(self) -> str: ...


@runtime_checkable
class _LinkName(Protocol):
    @property
    def name(self) -> str: ...


@runtime_checkable
class _MachineDies(Protocol):
    @property
    def dies(self) -> Sequence[_RankedDie] | None: ...


@runtime_checkable
class _MachineLinks(Protocol):
    @property
    def links(self) -> Sequence[_LinkMembers | _MatrixValue] | None: ...


def _inter_link_groups(links: Iterable[_LinkMembers | _MatrixValue], rank_node: Mapping[int, int]) -> list[list[list[int]]]:
    strict_groups: list[list[list[int]]] = []
    generic_groups: list[list[list[int]]] = []
    for lnk in links:
        match lnk:
            case Mapping():
                text = f"{lnk.get('channel', '')} {lnk.get('name', '')}"
                ranks = _collection(lnk.get("members") or ())
            case _LinkMembers(members=raw_members):
                channel = name = ""
                match lnk:
                    case _LinkChannel(channel=channel):
                        pass
                match lnk:
                    case _LinkName(name=name):
                        pass
                text = f"{channel} {name}"
                ranks = raw_members or ()
            case _:
                continue
        members = sorted({rank for rank in map(_matrix_int, ranks) if rank in rank_node})
        text = text.lower()
        nids = sorted({rank_node[r] for r in members})
        if len(nids) < 2:
            continue
        grouped = [[r for r in members if rank_node[r] == nid] for nid in nids]
        if any(m in text for m in _ROCE_STRICT_MARKERS):
            strict_groups.append(grouped)
        elif any(m in text for m in _CROSS_NODE_LINK_MARKERS):
            generic_groups.append(grouped)
    return strict_groups + generic_groups


def _machine_topology(
    hardware: Mapping[str, _MatrixValue], machine: _FabricMachine | None,
) -> tuple[list[list[int]], list[list[int]], list[list[list[int]]], bool, set[int] | None]:
    if machine is not None:
        dies = machine.dies if isinstance(machine, _MachineDies) else ()
        placement = [
            (int(die.rank), int(die.node) if isinstance(die, _DieNode) else 0,
             int(die.package) if isinstance(die, _DiePackage) else 0)
            for die in dies or ()
        ]
        node_ids = sorted({node for _, node, _ in placement})
        pkg_keys = sorted({(node, package) for _, node, package in placement})
        by_node = [sorted(rank for rank, node, _ in placement if node == n) for n in node_ids]
        by_pkg = [
            sorted(rank for rank, node, package in placement if (node, package) == key)
            for key in pkg_keys
        ]
        rank_node = {rank: node for rank, node, _ in placement}
        links = machine.links if isinstance(machine, _MachineLinks) else ()
        inter = _inter_link_groups(links or (), rank_node)
        return by_node, by_pkg, inter, bool(inter), set(rank_node)
    raw_by_node = hardware.get("ranks_by_node")
    raw_by_pkg = hardware.get("package_ranks")
    raw_ranks = hardware.get("ranks")
    avail = {_matrix_int(r) for r in _collection(raw_ranks)} if raw_ranks is not None else None
    if raw_by_node is not None:
        by_node = [[_matrix_int(r) for r in _collection(grp)] for grp in _collection(raw_by_node)]
        by_pkg = [[_matrix_int(r) for r in _collection(grp)] for grp in _collection(raw_by_pkg or ())]
        rank_node = {r: idx for idx, grp in enumerate(by_node) for r in grp}
        declared_links = hardware.get("declared_links")
        inter = _inter_link_groups(_collection(declared_links), rank_node) if declared_links is not None else []
        has_inter = bool(inter) if declared_links is not None else bool(hardware.get("has_inter_node_link", len(by_node) >= 2))
        if avail is None:
            avail = {r for grp in by_node for r in grp}
        return by_node, by_pkg, inter, has_inter, avail
    return [], [], [], bool(hardware.get("has_inter_node_link", True)), avail


def fabric_route_ranks(
    route: str,
    participants: int,
    hardware: Mapping[str, _MatrixValue],
    *,
    available_ranks: Sequence[int] | None = None,
    machine: _FabricMachine | None = None,
) -> list[int]:
    """Construct verified physical rank IDs guaranteed to traverse ``route``."""
    route_key = str(route or "").strip()
    if route_key not in SUPPORTED_FABRIC_ROUTES:
        raise BenchGeometryError(f"fabric_route_unknown:{route_key}")
    if isinstance(participants, bool) or not isinstance(participants, int) or participants < 2:
        raise BenchGeometryError(f"fabric_participants_invalid:{participants}")
    raw_pkg = int(machine.dies_per_package) if machine is not None else hardware.get("dies_per_package")
    raw_node = int(machine.ranks_per_node) if machine is not None else hardware.get("dies_per_node")
    if isinstance(raw_pkg, bool) or not isinstance(raw_pkg, int) or raw_pkg < 1:
        raise BenchGeometryError(f"fabric_dies_per_package_invalid:{raw_pkg}")
    if isinstance(raw_node, bool) or not isinstance(raw_node, int) or raw_node < raw_pkg:
        raise BenchGeometryError(f"fabric_dies_per_node_invalid:{raw_node}:per_pkg={raw_pkg}")
    if raw_node % raw_pkg != 0:
        raise BenchGeometryError(f"fabric_node_not_divisible_by_package:dies_per_node={raw_node},dies_per_package={raw_pkg}")
    by_node, by_pkg, inter_groups, has_inter, declared_avail = _machine_topology(hardware, machine)
    ranks = _select_fabric_route_ranks(
        route_key, participants, raw_pkg, raw_node, by_node, by_pkg, inter_groups, has_inter, hardware,
    )
    effective_avail = {int(r) for r in available_ranks} if available_ranks is not None else declared_avail
    if effective_avail is not None:
        missing = [r for r in ranks if r not in effective_avail]
        if missing:
            raise BenchGeometryError(f"fabric_route_ranks_unavailable:route={route_key},missing={missing}")
    return ranks


def _select_fabric_route_ranks(
    route_key: str,
    participants: int,
    raw_pkg: int,
    raw_node: int,
    by_node: list[list[int]],
    by_pkg: list[list[int]],
    inter_groups: list[list[list[int]]],
    has_inter: bool,
    hardware: Mapping[str, _MatrixValue],
) -> list[int]:
    if route_key == "intra_package_die":
        if raw_pkg < 2 or participants > raw_pkg:
            raise BenchGeometryError(f"fabric_intra_package_unrealizable:participants={participants},dies_per_package={raw_pkg}")
        if by_pkg:
            pkg = next((grp for grp in by_pkg if len(grp) >= participants), None)
            if pkg is None:
                raise BenchGeometryError(f"fabric_intra_package_unrealizable:participants={participants}")
            return list(pkg[:participants])
        return list(range(participants))
    if route_key == "intra_node_hccs":
        if participants > raw_node:
            raise BenchGeometryError(f"fabric_intra_node_exceeds_node:participants={participants},dies_per_node={raw_node}")
        packages_per_node = raw_node // raw_pkg
        if packages_per_node < 2:
            raise BenchGeometryError(f"fabric_intra_node_hccs_requires_multiple_packages:packages={packages_per_node}")
        if by_node:
            node0 = by_node[0]
            if len(node0) < participants:
                raise BenchGeometryError(f"fabric_intra_node_exceeds_node:participants={participants},node_dies={len(node0)}")
            node0_set = set(node0)
            node0_pkgs = [grp for grp in by_pkg if grp and grp[0] in node0_set]
            return [grp[0] for grp in node0_pkgs[:participants]] if len(node0_pkgs) >= participants else list(node0[:participants])
        return [idx * raw_pkg for idx in range(participants)] if participants <= packages_per_node else list(range(participants))
    declared_nodes = len(by_node) if by_node else _matrix_int(hardware.get("nodes") or 1)
    if declared_nodes < 2 or not has_inter:
        raise BenchTopologyError(f"fabric_inter_node_requires_multi_node:nodes={declared_nodes}")
    half, rem = participants // 2, participants - (participants // 2)
    if inter_groups:
        chosen_pair = next(
            ((ga, gb) for grp in inter_groups for i, ga in enumerate(grp)
             for gb in grp[i + 1 :] if len(ga) >= half and len(gb) >= rem),
            None,
        )
        if chosen_pair is None:
            raise BenchGeometryError(f"fabric_inter_node_half_exceeds_node:half={rem}")
        return [*chosen_pair[0][:half], *chosen_pair[1][:rem]]
    if by_node:
        if len(by_node[0]) < half or len(by_node[1]) < rem:
            raise BenchGeometryError(f"fabric_inter_node_half_exceeds_node:half={rem},node_dies={len(by_node[0])}")
        return [*by_node[0][:half], *by_node[1][:rem]]
    if rem > raw_node:
        raise BenchGeometryError(f"fabric_inter_node_half_exceeds_node:half={rem},dies_per_node={raw_node}")
    return [*range(half), *range(raw_node, raw_node + rem)]


def _operator_wire_declarations(operator: Mapping[str, _MatrixValue]) -> dict[str, _MatrixValue]:
    fields = _copy_record(operator.get("metadata") or {})
    execution = _record(operator.get("execution") or {})
    for contract in (operator.get("ports"), operator.get("quant"), operator.get("sharding"), *execution.values()):
        if isinstance(contract, Mapping):
            fields.update((key, value) for key, value in contract.items()
                          if value not in (None, JsonNull.NULL, []))
    group = fields.get("group_axis")
    if isinstance(group, Mapping):
        fields["group_axis"] = group.get("value")
    return fields


def _device_kernel_group(node: Mapping[str, _MatrixValue]) -> _MatrixValue:
    declarations = _operator_wire_declarations(_record(node.get("operator") or {}))
    return _field(declarations, "kernel_group") or _field(declarations, "device_kernel_group")


def is_ladder_kv_node(node: Mapping[str, _MatrixValue]) -> bool:
    fam = str(node.get("family") or "")
    if fam in LADDER_KV_FAMILIES:
        return True
    return str(_field(_operator_wire_declarations(_record(node.get("operator") or {})), "group_axis") or "") in {"cp", "pcp"}


def resolve_collective_cosets(
    topology: MatrixTopology, metadata: Mapping[str, _MatrixValue], stage: int = 0,
) -> list[list[int]]:
    """Resolve all physical rank cosets across every internal and ``external_dp`` replica."""
    if topology is None:
        raise BenchTopologyError("collective_topology_missing")
    raw_axis = str(_field(metadata, "group_axis") or "tp").strip()
    axis = "cp" if raw_axis == "dcp" else raw_axis
    stage_idx = int(stage)
    dp, ext_dp, pp = _topology_degrees(topology if isinstance(topology, _TopologyWithParallel) else None)
    total_dp = ext_dp * dp
    if axis == "dp":
        return _resolve_dp_cosets(topology, ext_dp, dp, stage_idx)
    if axis == "pp":
        return _resolve_pp_cosets(topology, total_dp, pp)

    seen: set[tuple[int, ...]] = set()
    cosets: list[list[int]] = []
    for replica in range(total_dp):
        try:
            if not topology.ranks(replica, stage_idx):
                raise BenchTopologyError(f"collective_topology_missing_ranks:axis={axis},stage={stage_idx},replica={replica}")
            groups = (
                topology.expert_tp_groups(replica=replica, stage=stage_idx)
                if axis == "etp"
                else topology.groups(axis, replica, stage_idx, metadata=metadata)
            )
        except BenchTopologyError:
            raise
        except Exception as exc:
            raise BenchTopologyError(
                f"collective_topology_resolution_failed:axis={axis},stage={stage_idx},replica={replica}:{exc}"
            ) from exc
        for grp in groups:
            key = tuple(int(r) for r in grp)
            if not key:
                raise BenchTopologyError(f"collective_topology_empty_group:axis={axis},stage={stage_idx},replica={replica}")
            if key not in seen:
                seen.add(key)
                cosets.append(list(key))
    if not cosets:
        raise BenchTopologyError(f"collective_topology_no_groups:axis={axis},stage={stage_idx}")
    return cosets


def _resolve_dp_cosets(topology: MatrixTopology, ext_dp: int, dp: int, stage_idx: int) -> list[list[int]]:
    cosets: list[list[int]] = []
    for ext in range(ext_dp):
        try:
            per_rep = [tuple(int(r) for r in topology.ranks(ext * dp + r, stage_idx)) for r in range(dp)]
        except Exception as exc:
            raise BenchTopologyError(f"collective_topology_dp_failed:stage={stage_idx}:{exc}") from exc
        if not per_rep or not per_rep[0]:
            raise BenchTopologyError(f"collective_topology_dp_empty:stage={stage_idx},ext={ext}")
        width = len(per_rep[0])
        if any(len(row) != width for row in per_rep):
            raise BenchTopologyError(f"collective_topology_dp_ragged:stage={stage_idx},ext={ext}")
        cosets.extend([per_rep[r][off] for r in range(dp)] for off in range(width))
    return cosets


def _resolve_pp_cosets(topology: MatrixTopology, total_dp: int, pp: int) -> list[list[int]]:
    cosets: list[list[int]] = []
    try:
        for replica in range(total_dp):
            per_stage = [tuple(int(r) for r in topology.ranks(replica, s)) for s in range(pp)]
            if not per_stage or not per_stage[0]:
                raise BenchTopologyError(f"collective_topology_pp_empty:replica={replica}")
            width = len(per_stage[0])
            if any(len(row) != width for row in per_stage):
                raise BenchTopologyError(f"collective_topology_pp_ragged:replica={replica}")
            cosets.extend([per_stage[s][off] for s in range(pp)] for off in range(width))
    except BenchTopologyError:
        raise
    except Exception as exc:
        raise BenchTopologyError(f"collective_topology_pp_failed:{exc}") from exc
    return cosets


def resolve_collective_group_ranks(
    topology: MatrixTopology | None, metadata: Mapping[str, _MatrixValue], stage: int = 0, *, rank: int | None = None,
) -> list[int] | None:
    """Return the coset matching declared ``group_ranks`` or physical ``rank``."""
    if topology is None:
        return None
    cosets = resolve_collective_cosets(topology, metadata, stage)
    declared = _field(metadata, "group_ranks")
    meta_rank = _field(metadata, "physical_rank")
    if meta_rank is None:
        meta_rank = _field(metadata, "rank")
    if declared is not None:
        members = tuple(_matrix_int(r) for r in _collection(declared))
        matched = next((grp for grp in cosets if len(grp) == len(members) and set(grp) == set(members)), None)
        if matched is None:
            raise BenchTopologyError(f"collective_declared_group_unmatched:declared={list(members)},cosets={cosets}")
        if meta_rank is not None and _matrix_int(meta_rank) not in matched:
            raise BenchTopologyError(f"collective_metadata_rank_not_in_declared_group:rank={meta_rank},declared={list(members)}")
        if rank is not None and int(rank) not in matched:
            raise BenchTopologyError(f"collective_rank_not_in_declared_group:rank={rank},declared={list(members)}")
        return list(matched)
    target = int(rank) if rank is not None else _matrix_int(meta_rank if meta_rank is not None else 0)
    chosen = next((grp for grp in cosets if target in grp), None)
    if chosen is None:
        raise BenchTopologyError(f"collective_rank_not_in_cosets:rank={target},stage={stage},cosets={cosets}")
    return list(chosen)


def collapse_device_kernel_groups(
    nodes: Sequence[Mapping[str, _MatrixValue]],
    subgraphs: Sequence[Mapping[str, _MatrixValue]],
) -> tuple[list[dict[str, _MatrixValue]], list[dict[str, _MatrixValue]]]:
    """Collapse multi-phase ``device_kernel_group`` records into one physical invocation."""
    buckets: dict[tuple[int, int, int, str], list[Mapping[str, _MatrixValue]]] = {}
    for node in nodes:
        if str(node.get("family") or "") in CONTROL_FAMILIES:
            continue
        dkg = _device_kernel_group(node)
        if isinstance(dkg, Mapping) and dkg.get("id"):
            gkey = (_matrix_int(node.get("replica", 0)), _matrix_int(node.get("stage", 0)), _matrix_int(node.get("layer", -1)), str(dkg["id"]))
            buckets.setdefault(gkey, []).append(node)
    if not buckets:
        return [dict(n) for n in nodes], [dict(s) for s in subgraphs]
    alias: dict[str, str] = {}
    collapsed_by_owner: dict[str, dict[str, _MatrixValue]] = {}
    removed_ids: set[str] = set()
    for members in buckets.values():
        owner = next(
            (m for m in reversed(members)
             if _record(_device_kernel_group(m) or {}).get("exit")),
            members[-1],
        )
        owner_id = str(owner["node_id"])
        member_ids = {str(m["node_id"]) for m in members}
        for mid in member_ids:
            alias[mid] = owner_id
            if mid != owner_id:
                removed_ids.add(mid)
        ext_deps = _unique_strings(
            str(d) for m in members for d in _collection(m.get("deps") or ()) if str(d) not in member_ids
        )
        work: dict[str, _MatrixValue] = {
            k: sum(_matrix_float(_record(m.get("physical_work") or {}).get(k, 0.0)) for m in members)
            for k in ("flops", "hbm_bytes", "mte2_bytes", "mte3_bytes", "vector_ops", "link_bytes")
        }
        mflops: dict[str, float] = {}
        rwork: dict[str, float] = {}
        for m in members:
            member_work = _record(m.get("physical_work") or {})
            for dt, val in _copy_record(member_work.get("matrix_flops") or {}).items():
                mflops[str(dt)] = mflops.get(str(dt), 0.0) + _matrix_float(val)
            for rk, val in _copy_record(member_work.get("resource_work") or {}).items():
                rwork[str(rk)] = rwork.get(str(rk), 0.0) + _matrix_float(val)
        work.update(matrix_flops=mflops, resource_work=rwork, launches=1)
        op_copy = dict(_record(owner.get("operator") or {}))
        meta_copy = _operator_wire_declarations(op_copy)
        meta_copy.pop("device_kernel_group", None)
        op_copy["metadata"] = meta_copy
        sig = (
            owner["physical_signature"] if len(members) == 1
            else "dkg:" + "|".join(str(m["physical_signature"]) for m in members)
        )
        collapsed_by_owner[owner_id] = {
            **dict(owner), "deps": ext_deps, "operator": op_copy,
            "physical_work": work, "physical_signature": sig,
        }
    out_nodes: list[dict[str, _MatrixValue]] = []
    for node in nodes:
        nid = str(node["node_id"])
        if nid in removed_ids:
            continue
        rec = dict(collapsed_by_owner.get(nid, node))
        rec["deps"] = _unique_strings(
            alias.get(str(d), str(d)) for d in _collection(rec.get("deps") or ()) if alias.get(str(d), str(d)) != nid
        )
        out_nodes.append(rec)
    out_subs = [
        {**dict(sub), "node_ids": _unique_strings(alias.get(str(nid), str(nid)) for nid in _collection(sub.get("node_ids") or ()))}
        for sub in subgraphs
    ]
    return out_nodes, out_subs


def slot_plan_for(experts: int, ep: int, *, redundant: int = 0) -> ExpertSlotPlan:
    """Resolve an ``ExpertSlotPlan`` for ``experts`` across ``ep`` ranks."""
    if ep <= 0:
        raise PlanError(f"expert_slot_ep_invalid:{ep}")
    return expert_slot_plan(
        LayerPlan(index=0, num_experts=experts),
        ParallelSpec(ep=ep, redundant_experts_per_rank=redundant),
    )


def expert_bank_bytes(model: ModelSpec, parallel: Mapping[str, _MatrixValue], *, slots: ExpertSlotPlan | None = None) -> dict[str, _MatrixValue] | None:
    """Resident routed-expert bank aligned with ``expert_slot_plan`` padded/redundant slots."""
    experts = int(model.num_experts)
    if experts <= 0:
        return None
    ep = _matrix_int(parallel["ep"])
    redundant = _matrix_int(parallel.get("redundant_experts_per_rank") or 0)
    resolved = slots if slots is not None else slot_plan_for(experts, ep, redundant=redundant)
    local_base = int(resolved.base_slots_by_rank[0])
    local_extra = int(resolved.redundant_slots_by_rank[0])
    local_total = len(resolved.expert_ids_by_rank[0])
    padded_slots = ep * local_base - experts
    intermediate = int(model.moe_intermediate_size) or max(
        (int(plan.moe_intermediate_size) for plan in model.layer_plans), default=0,
    )
    fmt = str(model.quant.value.expert_weight_format)
    if fmt not in EXPERT_BYTES_PER_ELEMENT:
        raise PlanError(f"unknown_expert_weight_format:{fmt}")
    width = EXPERT_BYTES_PER_ELEMENT[fmt]
    elements = local_total * ROUTED_EXPERT_MATRIX_FACTOR * int(model.hidden_size) * intermediate
    return {
        "local_experts": local_total,
        "base_local_experts": local_base,
        "redundant_local_experts": local_extra,
        "local_weight_expert_ids": list(resolved.expert_ids_by_rank[0]),
        "padded_expert_slots": padded_slots,
        "expert_count": experts,
        "ep": ep,
        "expert_weight_format": fmt,
        "bytes_per_element": width,
        "matrices_per_expert": ROUTED_EXPERT_MATRIX_FACTOR,
        "resident_expert_bank_bytes": int(elements * width),
        "resident_expert_bank_mib": round(elements * width / MIB_BYTES, 3),
        "scope": "three_routed_matrices_before_scales_and_workspace",
        "basis": "expert_slot_plan_declared_format",
    }


def explicit_ledger(
    expert_rows: Sequence[int],
    topk_ids: Sequence[Sequence[int]],
    ep: int,
    *,
    redundant: int = 0,
    slots: ExpertSlotPlan | None = None,
) -> dict[str, _MatrixValue]:
    """Build exact per-rank integer routing ledger aligned with ``expert_slot_plan``."""
    experts = len(expert_rows)
    if ep <= 0 or experts <= 0:
        raise PlanError(f"explicit_ledger_invalid_geometry:{experts}:{ep}")
    if any(type(v) is not int or v < 0 for v in expert_rows):
        raise PlanError("explicit_ledger_expert_rows_require_nonnegative_integers")
    declared = [int(v) for v in expert_rows]
    observed = [0] * experts
    for ids in topk_ids:
        for raw_id in ids:
            if type(raw_id) is not int or not (0 <= raw_id < experts):
                raise PlanError(f"explicit_ledger_topk_expert_out_of_range:{raw_id}:experts={experts}")
            observed[raw_id] += 1
    if observed != declared:
        raise PlanError(f"explicit_ledger_topk_histogram_mismatch:declared={declared},observed={observed}")
    resolved = slots if slots is not None else slot_plan_for(experts, ep, redundant=redundant)
    if int(resolved.logical_experts) != experts or int(resolved.ranks) != ep:
        raise PlanError(f"explicit_ledger_slot_plan_mismatch:{resolved.logical_experts}:{resolved.ranks}")
    base = int(resolved.base_slots_by_rank[0])
    rank_rows = [[0] * len(resolved.expert_ids_by_rank[r]) for r in range(ep)]
    copy_index: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for rank_idx, ids in enumerate(resolved.expert_ids_by_rank):
        for pos, eid in enumerate(ids):
            copy_index[int(eid)].append((rank_idx, pos))
    for expert in range(experts):
        copies = copy_index.get(expert)
        if not copies:
            raise PlanError(f"explicit_ledger_expert_unplaced:{expert}")
        for offset in range(declared[expert]):
            owner_rank, slot_index = copies[offset % len(copies)]
            rank_rows[owner_rank][slot_index] += 1
    local_rows = list(rank_rows[0])
    return {
        "basis": "explicit_token_routing_integer",
        "expert_rows": declared,
        "rank_expert_rows": rank_rows,
        "rank_assignment_rows": [sum(row) for row in rank_rows],
        "local_expert_rows": local_rows,
        "local_weight_expert_ids": list(resolved.expert_ids_by_rank[0]),
        "redundant_local_experts": int(resolved.redundant_slots_by_rank[0]),
        "padded_expert_slots": ep * base - experts,
        "topk_ids": [list(row) for row in topk_ids],
        "group_list": local_rows,
        "group_list_cumulative": list(accumulate(local_rows)),
        "group_list_type": 1,
        "m": sum(local_rows),
    }


def collective_group_size(metadata: Mapping[str, _MatrixValue], parallel: Mapping[str, _MatrixValue]) -> int:
    """Resolve the physical group size of a collective from its ``group_axis``."""
    explicit = _matrix_int(_field(metadata, "group_size") or _field(metadata, "participants") or 0)
    if explicit > 0:
        return explicit
    axis = str(_field(metadata, "group_axis") or "tp")
    tp = _matrix_int(parallel.get("tp") or 1)
    pcp = _matrix_int(parallel.get("pcp") or 1)
    dcp = _matrix_int(parallel.get("dcp") or parallel.get("cp") or 1)
    ep = _matrix_int(parallel.get("ep") or 1)
    dp = _matrix_int(parallel.get("dp") or 1)
    pp = _matrix_int(parallel.get("pp") or 1)
    raw_etp = parallel.get("expert_tp")
    etp = (
        _matrix_int(raw_etp) if raw_etp is not None
        else (tp if ep <= 1 else (tp // ep if ep <= tp and tp % ep == 0 else 1))
    )
    axis_sizes = {"tp": tp, "ep": ep, "pcp": pcp, "cp": dcp, "dcp": dcp, "dp": dp, "pp": pp, "etp": etp}
    return max(1, int(axis_sizes.get(axis, tp)))


def declared_implementation(metadata: Mapping[str, _MatrixValue]) -> str:
    """Return an explicitly declared implementation/ABI from metadata, or empty."""
    for key in ("native_kind", "native_implementation", "kernel", "kernel_name", "implementation", "caller_implementation"):
        value = _field(metadata, key)
        if isinstance(value, str) and value and value not in {"static", "declared"}:
            return value
    binding = _field(metadata, "implementation_binding")
    if isinstance(binding, Mapping):
        for key in ("implementation", "selector", "program_recipe"):
            if binding.get(key):
                return str(binding[key])
    return ""


def display_name(family: _MatrixValue, recipe: _MatrixValue, fallback: str = "") -> str:
    """Human-readable display label (never certified as an upstream ABI)."""
    return f"{family or 'operator'}:{recipe or fallback}"


def _collective_nbytes(operator: Mapping[str, _MatrixValue], metadata: Mapping[str, _MatrixValue], dtype: _MatrixValue) -> int | None:
    for key in ("nbytes", "payload_bytes", "peer_bytes"):
        value = _field(metadata, key)
        if type(value) is int and value > 0:
            return value
    elements = 1
    for value in _collection(operator.get("launch_shape") or operator.get("local_shape") or ()):
        if type(value) is not int:
            return None
        elements *= value
    return elements * ELEMENT_BYTES.get(str(dtype), 4)


def _v1_shape_dims(
    family: str,
    builder: str,
    operator: Mapping[str, _MatrixValue],
    metadata: Mapping[str, _MatrixValue],
    parallel: Mapping[str, _MatrixValue],
    *,
    raw_meta: Mapping[str, _MatrixValue] | None = None,
    batch: int = 1,
    kv_length: int | None = None,
    phase: str = "decode",
) -> dict[str, int]:
    local = [int(v) for v in _collection(operator.get("local_shape") or ()) if type(v) is int]
    dims = local or [int(v) for v in _collection(operator.get("launch_shape") or ()) if type(v) is int]
    groups = _field(metadata, "matrix_group_rows") or ()
    if builder in {"matmul", "quant_matmul", "all_gather_matmul", "matmul_reduce_scatter"} or (
        family in _DENSE_GEMM_FAMILIES and len(dims) >= 2
    ):
        shape = {"m": dims[0], "n": dims[1], "k": dims[2]} if len(dims) >= 3 else ({"m": dims[0], "k": dims[-1]} if dims else {})
        return {k: _matrix_int(v) for k, v in shape.items() if v is not None}
    if builder in {"grouped_matmul", "grouped_matmul_swiglu_quant"}:
        shape = {
            "m": dims[0] if dims else 0,
            "n": dims[1] if len(dims) > 1 else 0,
            "k": dims[2] if len(dims) > 2 else 0,
            "e": _matrix_int(_field(metadata, "num_experts") or len(_collection(groups)) or _field(metadata, "matrix_groups") or 0),
        }
        return {k: _matrix_int(v) for k, v in shape.items() if v is not None}
    if builder in {
        "fusion_attention", "fused_infer_attention", "incre_flash_attention",
        "absorbed_mla", "sparse_flash_attention", "mixed_quant_sparse_mla", "block_sparse_attention_c8",
    }:
        shape = attention_shape_dims(
            raw_meta if raw_meta is not None else metadata, dims,
            sequences=batch, kv_length=kv_length, phase=phase,
        )
        return {k: _matrix_int(v) for k, v in shape.items() if v is not None}
    if builder in _LIGHTNING_INDEXER_BUILDERS:
        src_meta = raw_meta if raw_meta is not None else metadata
        shape = _lightning_indexer_shape_dict(
            dims, src_meta,
            concurrency=batch, q_len_step=1, local_kv=max(1, int(kv_length or 1)),
            kv_block_size=_matrix_int(src_meta.get("kv_block_size") or DEFAULT_CACHE_BLOCK_SIZE),
            model_spec=None,
        )
        return {k: _matrix_int(v) for k, v in shape.items() if v is not None}
    if builder == "vocab_embedding":
        src_meta = raw_meta if raw_meta is not None else metadata
        shape = _vocab_embedding_shape_dict(dims, src_meta, concurrency=batch, q_len_step=1, model_spec=None)
        return {k: _matrix_int(v) for k, v in shape.items() if v is not None}
    if builder in {"topk", "moe_gating_topk", "moe_gating_topk_hash", "moe_init_routing"}:
        shape = {"tokens": dims[0] if dims else 0, "e": _matrix_int(_field(metadata, "num_experts") or 0), "top_k": _matrix_int(_field(metadata, "top_k") or 0)}
        return {k: _matrix_int(v) for k, v in shape.items() if v is not None}
    if builder in COLLECTIVE_BUILDERS:
        nbytes = _collective_nbytes(operator, metadata, operator.get("dtype"))
        group_size = collective_group_size(metadata, parallel)
        return {"bytes": nbytes, "group_size": group_size} if nbytes is not None else {"group_size": group_size}
    src_meta = raw_meta if raw_meta is not None else metadata
    if dims:
        return _structured_nd_shape_dict(
            dims,
            builder,
            recipe=str(operator.get("recipe") or ""),
            meta_dict=src_meta,
            concurrency=batch,
            q_len_step=1,
        )
    return {k: _matrix_int(v) for k, v in shape.items() if v is not None}


def build_v1_node_fields(
    *,
    node_id: str,
    family: _MatrixValue,
    recipe: _MatrixValue,
    operator: Mapping[str, _MatrixValue],
    metadata: Mapping[str, _MatrixValue],
    deps: Sequence[_MatrixValue],
    outputs: Sequence[_MatrixValue],
    parallel: Mapping[str, _MatrixValue],
    model_id: str = "",
    layer_idx: int = MISSING_LAYER,
    topology: MatrixTopology | None = None,
    stage_idx: int = 0,
    replica_idx: int = 0,
    batch: int = 1,
    kv_length: int | None = None,
    phase: str = "decode",
) -> dict[str, _MatrixValue]:
    """Build one ``mindie-bench-subgraph-node/1`` record preserving ABI separation & cosets."""
    raw_meta = _operator_wire_declarations(operator)
    dtype = str(operator.get("dtype") or raw_meta.get("payload_dtype") or "").strip()
    raw_layout = str(operator.get("layout") or "").strip()
    layout = "contiguous" if raw_layout in {"", "declared"} else raw_layout
    decl_impl = declared_implementation(raw_meta)
    disp_name = display_name(family, recipe, str(recipe or family or "operator"))
    dtypes = [d for d in (dtype, str(raw_meta.get("output_dtype") or ""), str(raw_meta.get("activation_format") or "")) if d]
    builder, upstream_abi = resolve_builder_strict(
        str(family or ""), str(recipe or ""), decl_impl, dtypes, raw_meta,
        model_id=model_id, layer_idx=int(layer_idx), local_shape=tuple(_collection(operator.get("local_shape") or ())),
        phase=str(phase),
    )
    kind = (
        "boundary" if str(family or "") in CONTROL_FAMILIES
        else ("collective" if builder in COLLECTIVE_BUILDERS else "operator")
    )
    collective = builder in COLLECTIVE_BUILDERS
    if not dtype:
        if kind != "boundary":
            raise ModelingError(f"bench_node_dtype_required:{node_id}:{builder}")
        dtype = "none"
    topo_meta = {key: value for key, value in _record_items(metadata)}
    for key in ("group_ranks", "physical_rank", "rank"):
        if key in raw_meta:
            topo_meta[key] = raw_meta[key]
    cosets = resolve_collective_cosets(topology, topo_meta, stage_idx) if (collective and topology is not None) else None
    granks: list[int] | None = None
    if topology is not None and cosets is not None:
        if any(k in topo_meta for k in ("group_ranks", "physical_rank", "rank")):
            granks = resolve_collective_group_ranks(topology, topo_meta, stage_idx, rank=None)
        else:
            rep_ranks = tuple(topology.ranks(int(replica_idx), stage_idx))
            if not rep_ranks:
                raise BenchTopologyError(f"collective_replica_has_no_ranks:replica={replica_idx},stage={stage_idx}")
            granks = resolve_collective_group_ranks(topology, topo_meta, stage_idx, rank=int(rep_ranks[0]))
    gsize = len(granks) if granks else (collective_group_size(metadata, parallel) if collective else None)
    shape = _v1_shape_dims(
        str(family or ""), builder, operator, metadata, parallel,
        raw_meta=raw_meta, batch=batch, kv_length=kv_length, phase=phase,
    )
    if collective and gsize is not None:
        shape["group_size"] = int(gsize)
    realization = _field(metadata, "routing_realization")
    group = (
        list(_collection(realization.get("local_expert_rows") or ()))
        if isinstance(realization, Mapping) and realization.get("local_expert_rows")
        else _field(metadata, "matrix_group_rows")
    )
    return {
        "schema": SUBGRAPH_NODE_V1_SCHEMA,
        "node_id": str(node_id),
        "kind": kind,
        "op": str(recipe or family or "unknown"),
        "display_name": disp_name,
        "builder": builder,
        "upstream_abi": upstream_abi,
        "phase": str(phase),
        "dtype": dtype,
        "layout": layout,
        "output_dtype": str(_field(metadata, "output_dtype") or dtype),
        "group_list_type": 1,
        "shape": shape,
        "inputs": [str(v) for v in deps],
        "outputs": [str(v) for v in outputs],
        "implementation": decl_impl or upstream_abi,
        "implementation_source": "metadata" if decl_impl else "builder_upstream_abi",
        "kernel": str(_field(metadata, "kernel") or _field(metadata, "native_kind") or upstream_abi),
        "group_list": [_matrix_int(v) for v in _collection(group)] if group else None,
        "per_token_scale": bool(_field(metadata, "per_token_scale")) if "per_token_scale" in metadata else None,
        "format_code": FRACTAL_NZ_FORMAT_CODE if layout == "FRACTAL_NZ" else None,
        "nbytes": _collective_nbytes(operator, metadata, dtype) if collective else None,
        "group_size": gsize,
        "group": str(_field(metadata, "group_axis") or _field(metadata, "collective") or "tp") if collective else None,
        **({"group_ranks": granks, "group_cosets": cosets} if granks else {}),
    }


def _hardware_machine_direct(sku: str) -> tuple[Hardware, Device]:
    """Materialize a pure ``Hardware`` machine from Ascend profiles with zero model probes (AG014)."""
    resolved_sku = resolve_hardware_sku(sku)
    profile = ascend_profiles().get(resolved_sku)
    if profile is None:
        raise ModelingError(f"unknown_ascend_sku:{sku}")
    dies_per_pkg = max(1, _matrix_int(profile.get("dies_per_package") or 1))
    n_devices = DEFAULT_TP * dies_per_pkg
    raw_machine = materialize_ascend({
        "sku": resolved_sku,
        "num_devices": n_devices,
        "ranks_per_node": n_devices,
    })
    machine = parse_hardware(raw_machine)
    return machine, machine.dies[0]


def _capability_tokens(die: Device) -> tuple[str, ...]:
    cap = die.capability
    return tuple(sorted({
        f"preset:{cap.preset}",
        *(f"representation:{i.name}" for i in cap.representations),
        *(f"mode:{i.name}" for i in cap.native_modes),
        *(f"path:{i.name}" for i in cap.paths),
        *(f"runtime:{i}" for i in cap.runtimes),
    }))


def build_hardware_view(sku: str, structure_sku: str | None = None) -> dict[str, _MatrixValue]:
    """Return a neutral hardware topology summary without probing any catalog model (AG014)."""
    resolved_sku = resolve_hardware_sku(sku)
    machine, die = _hardware_machine_direct(resolved_sku)
    l2_bytes = int(declared_field(tuple(reversed(die.buffers)), "l2").value_or(0))
    cold_ring = FABRIC_COLD_RING_FACTOR * l2_bytes
    node_ids = sorted({int(d.node) for d in machine.dies})
    pkg_keys = sorted({(int(d.node), int(d.package)) for d in machine.dies})
    rank_node = {int(d.rank): int(d.node) for d in machine.dies}
    has_inter = any(
        len({rank_node[int(r)] for r in lnk.members if int(r) in rank_node}) >= 2
        and any(m in f"{lnk.channel} {lnk.name}".lower() for m in _CROSS_NODE_LINK_MARKERS)
        for lnk in machine.links
    )
    return {
        "sku": resolved_sku,
        "architecture": machine.arch_family,
        "capability_preset": die.capability.preset,
        "dies_per_node": int(machine.ranks_per_node),
        "capability_digest": _short_digest(_capability_tokens(die)),
        "dies_per_package": int(machine.dies_per_package),
        "l2_bytes_per_die": l2_bytes,
        "hbm_bytes_per_die": int(die.memory_bytes),
        "fabric_cold_ring_bytes": cold_ring,
        "structure_identity_sku": resolve_hardware_sku(structure_sku or resolved_sku),
        "nodes": len(node_ids),
        "total_dies": len(machine.dies),
        "ranks": [int(d.rank) for d in machine.dies],
        "ranks_by_node": [sorted(int(d.rank) for d in machine.dies if int(d.node) == n) for n in node_ids],
        "package_ranks": [
            sorted(int(d.rank) for d in machine.dies if (int(d.node), int(d.package)) == k)
            for k in pkg_keys
        ],
        "has_inter_node_link": has_inter,
        "declared_links": [
            {"name": lnk.name, "channel": lnk.channel, "members": sorted(int(r) for r in lnk.members)}
            for lnk in machine.links
        ],
        "fabric_cold_ring_8mib_slots": int(math.ceil(cold_ring / FABRIC_SLOT_BYTES)),
        "structure_identity_is_sku_independent": False,
    }


class _FabricCase(TypedDict):
    case_id: str
    kind: str
    family: str
    recipe: str
    phase: str
    scope: str
    sku: str
    route: str
    participants: int
    group_ranks: list[int]
    group_cosets: list[list[int]]
    fabric_bytes: int
    work_bytes: int
    stage: str
    nodes: list[dict[str, _MatrixValue]]
    edges: list[tuple[str, str]]
    timed_boundary: dict[str, list[str]]
    occurrence_count: int
    split: PlanSplit
    split_reasons: list[str]


def build_fabric_cases(hardware: Mapping[str, _MatrixValue]) -> list[_FabricCase]:
    """Generate physical interconnect probe cases matching realized routes on ``hardware``."""
    routes = [
        r for r in FABRIC_ROUTES
        if (r != "intra_package_die" or _matrix_int(hardware["dies_per_package"]) >= 2)
        and (r != "intra_node_hccs" or _matrix_int(hardware["dies_per_node"]) // max(1, _matrix_int(hardware["dies_per_package"])) >= 2)
        and (r != "inter_node_roce" or (_matrix_int(hardware.get("nodes") or 1) >= 2 and bool(hardware.get("has_inter_node_link", True))))
    ]
    cases: list[_FabricCase] = []
    for collective_op in FABRIC_COLLECTIVES:
        builder, upstream_abi = resolve_fabric_collective_abi(collective_op)
        for route in routes:
            participants = FABRIC_PARTICIPANTS[route]
            ranks = fabric_route_ranks(route, participants, hardware)
            for payload in FABRIC_LADDER_BYTES:
                split: PlanSplit = "heldout" if int(payload) in HELDOUT_FABRIC_BYTES else "train"
                node: dict[str, _MatrixValue] = {
                    "schema": SUBGRAPH_NODE_V1_SCHEMA,
                    "node_id": "fab0",
                    "kind": "collective",
                    "op": collective_op,
                    "display_name": f"collective:{collective_op}",
                    "builder": builder,
                    "upstream_abi": upstream_abi,
                    "dtype": "fp32",
                    "output_dtype": "fp32",
                    "layout": "contiguous",
                    "inputs": [],
                    "outputs": [],
                    "group_list": None,
                    "group_list_type": 1,
                    "per_token_scale": None,
                    "format_code": None,
                    "nbytes": int(payload),
                    "group_size": participants,
                    "group": route,
                    "group_ranks": ranks,
                    "group_cosets": [ranks],
                    "implementation": upstream_abi,
                    "implementation_source": "builder_upstream_abi",
                    "kernel": upstream_abi,
                    "shape": {"bytes": int(payload), "group_size": participants},
                }
                cases.append({
                    "case_id": _short_digest(("fabric", collective_op, route, payload), "fabric-"),
                    "kind": "fabric",
                    "family": "collective",
                    "recipe": collective_op,
                    "phase": "fabric",
                    "scope": "interconnect",
                    "sku": str(hardware["sku"]),
                    "route": route,
                    "participants": participants,
                    "group_ranks": ranks,
                    "group_cosets": [ranks],
                    "fabric_bytes": int(payload),
                    "work_bytes": int(payload),
                    "stage": "s1_joint",
                    "nodes": [node],
                    "edges": [],
                    "timed_boundary": {"include": ["fab0"]},
                    "occurrence_count": 0,
                    "split": split,
                    "split_reasons": [f"fabric_bytes:{payload}"] if split == "heldout" else [],
                })
    return cases


# ---------------------------------------------------------------------------
# Physics-Derived Sequence Cliffs (100% AG014-Clean + R2-PA-12b-07 Safe)
# ---------------------------------------------------------------------------

def _snap_executable_seq(
    raw_seq: int, *, seq_min: int, seq_max: int, align: int,
) -> int | None:
    if seq_max < seq_min:
        return None
    clamped = max(seq_min, min(seq_max, int(raw_seq)))
    if align <= 1:
        return clamped
    down = (clamped // align) * align
    up = ((clamped + align - 1) // align) * align
    cands = [v for v in (down, up) if seq_min <= v <= seq_max and v > 0]
    if not cands:
        return None
    return min((abs(v - clamped), v) for v in cands)[1]


def _neighbor_executable_seqs(
    knee: int, *, seq_min: int, seq_max: int, align: int, delta_override: int | None = None,
) -> tuple[int, ...]:
    step = max(align, delta_override if delta_override is not None else align)
    if step % align != 0:
        step = ((step + align - 1) // align) * align
    snapped_knee = _snap_executable_seq(knee, seq_min=seq_min, seq_max=seq_max, align=align)
    if snapped_knee is None:
        return ()
    out: list[int] = []
    for raw in (snapped_knee - step, snapped_knee, snapped_knee + step):
        val = _snap_executable_seq(raw, seq_min=seq_min, seq_max=seq_max, align=align)
        if val is not None and val not in out:
            out.append(val)
    return tuple(out)


def _estimate_layer_kv_and_ub_bytes(
    model: ModelSpec, parallel: ParallelSpec | ParallelArmSpec,
) -> tuple[float, float, int, int | None]:
    """Derive per-token KV bytes, per-position UB bytes, local KV heads, and sparse top-k from ``ModelSpec``."""
    plans = tuple(model.layer_plans)
    tp = max(1, int(parallel.tp or 1))
    dcp = max(1, int(parallel.dcp or 1))
    pcp = max(1, int(parallel.pcp or 1))
    cp_total = max(1, dcp * pcp)
    kv_b_per_tok = 0.0
    ub_b_per_pos = 0.0
    local_kv_heads = 1
    sparse_topk: int | None = None
    kv_dt = model.quant.value.kv_dtype if model.quant.present else model.kv_dtype
    kv_elem_b = max(1.0, float(dtype_bytes(kv_dt)))
    pspec = ParallelSpec(
        dp=max(1, int(parallel.dp or 1)),
        tp=tp,
        ep=max(1, int(parallel.ep or 1)),
        pp=max(1, int(parallel.pp or 1)),
        dcp=Slot.of(dcp),
        pcp=pcp,
    )
    probe_blk = DEFAULT_CACHE_BLOCK_SIZE

    for lp in plans:
        attn = str(lp.attention or "gqa")
        if attn == "mla":
            latent = max(1, int(lp.kv_lora_rank or MLA_LATENT_DIM))
            rope = max(0, int(lp.qk_rope_head_dim or MLA_ROPE_DIM))
            comp_bytes = (latent + rope) * kv_elem_b
            kv_b_per_tok = max(kv_b_per_tok, comp_bytes / float(cp_total))
            heads_loc = max(1, int(lp.num_heads or 16) // tp)
            ub_b_per_pos = max(ub_b_per_pos, float(heads_loc * UB_SCORE_ELEM_BYTES + comp_bytes))
            local_kv_heads = max(local_kv_heads, 1)
        elif attn in {"gqa", "mha", "swa"}:
            n_kv = max(1, int(lp.num_kv_heads or 1))
            h_dim = max(1, int(lp.head_dim or DEFAULT_HEAD_DIM))
            loc_kv = max(1, n_kv // min(tp, n_kv))
            local_kv_heads = max(local_kv_heads, loc_kv)
            tok_bytes = 2.0 * float(loc_kv * h_dim) * kv_elem_b / float(cp_total)
            kv_b_per_tok = max(kv_b_per_tok, tok_bytes)
            n_q = max(1, int(lp.num_heads or loc_kv))
            heads_loc = max(1, n_q // tp)
            ub_b_per_pos = max(ub_b_per_pos, float(heads_loc * UB_SCORE_ELEM_BYTES) + tok_bytes)
        c1 = layer_cache_components(model, lp, pspec, probe_blk, capacity_padded=False)
        c2 = layer_cache_components(model, lp, pspec, 2 * probe_blk, capacity_padded=False)
        s1 = sum(float(v) for v in c1.values() if isinstance(v, (int, float)) and v > 0)
        s2 = sum(float(v) for v in c2.values() if isinstance(v, (int, float)) and v > 0)
        delta_per_tok = max(0.0, (s2 - s1) / float(probe_blk))
        if delta_per_tok > 0.0:
            kv_b_per_tok = max(kv_b_per_tok, delta_per_tok)
        idx_topk = int(lp.index_topk or 0)
        if bool(lp.indexer) or idx_topk > 0:
            sparse_topk = max(sparse_topk or 0, idx_topk or DEFAULT_HISPARSE_TOPK_BUFFER)

    if ub_b_per_pos <= 0.0:
        ub_b_per_pos = float(DEFAULT_HEAD_DIM * UB_SCORE_ELEM_BYTES)
    return kv_b_per_tok, ub_b_per_pos, local_kv_heads, sparse_topk


def _resolve_local_kv_abi_divisor(model: ModelSpec, parallel: ParallelSpec | ParallelArmSpec) -> int:
    """Resolve executable local-KV ABI alignment divisor structurally (R2-PA-12b-07)."""
    dcp = max(1, int(parallel.dcp or 1))
    pcp = max(1, int(parallel.pcp or 1))
    if dcp * pcp <= 1:
        return 1
    for lp in (model.layer_plans or ()):
        attn = str(lp.attention or "").lower()
        if attn in {"mla", "gqa", "mha", "swa"} or bool(lp.indexer):
            return DEFAULT_LOCAL_KV_ABI_DIVISOR
    return 1


def _cliff_sequence_order(point: SeqCliffPoint) -> tuple[int, int]:
    return point.seq_len, point.priority


def _cliff_priority_order(point: SeqCliffPoint) -> tuple[int, str, int]:
    return point.priority, point.cliff_kind, point.seq_len


def derive_physical_seq_cliffs(
    model: ModelSpec,
    device: Device,
    parallel: ParallelSpec | ParallelArmSpec,
    *,
    seq_min: int = DEFAULT_SEQ_MIN,
    seq_max: int = DEFAULT_SEQ_MAX,
    anchor_ladder: Sequence[int] = DEFAULT_ANCHOR_LADDER,
    concurrency: int = 1,
    kv_block_size: int = DEFAULT_CACHE_BLOCK_SIZE,
    cliff_budget_per_arm: int = DEFAULT_CLIFF_BUDGET_PER_ARM,
    auto_physical_cliffs: bool = True,
    sparse_topk_buffer_size: int | None = None,
    local_kv_abi_divisor: int = 1,
    include_abi_rejection: bool = False,
) -> tuple[SeqCliffPoint, ...]:
    """[Cohesive-Pipeline] Derive 100% AG014-clean physical sequence cliffs with ``R2-PA-12b-07`` ABI divisibility."""
    dcp = max(1, int(parallel.dcp or 1))
    pcp = max(1, int(parallel.pcp or 1))
    cp_stride = max(1, dcp * pcp)
    abi_div = max(1, int(local_kv_abi_divisor))
    exec_align = cp_stride * abi_div
    blk = max(1, int(kv_block_size))
    batch = max(1, int(concurrency))

    aic = max(1, int(device.units("cube")))
    aiv = max(1, int(device.units("vector")))
    ub_cap = max(1, int(device.pool_capacity("ub")))
    l2_cap = max(1, int(device.pool_capacity("l2")))
    ub_carve = max(0, int(device.simt_ub_carveout_bytes or 0))
    ub_eff = max(1, ub_cap - ub_carve)
    kv_b_per_tok, ub_b_per_pos, local_kv_heads, sparse_topk = _estimate_layer_kv_and_ub_bytes(model, parallel)

    by_seq: dict[int, SeqCliffPoint] = {}
    anchors: list[int] = []
    for raw_a in anchor_ladder:
        if seq_min <= int(raw_a) <= seq_max:
            snapped = _snap_executable_seq(int(raw_a), seq_min=seq_min, seq_max=seq_max, align=exec_align)
            if snapped is not None and snapped not in by_seq:
                anchors.append(snapped)
                by_seq[snapped] = SeqCliffPoint.create(
                    seq_len=snapped,
                    cliff_kind="anchor",
                    split="train",
                    priority=0,
                    formula_expr=f"anchor_ladder_clamped(align={exec_align})",
                    hw_inputs={"cp_stride": cp_stride, "local_kv_abi_divisor": abi_div},
                    rationale="Standard production context ladder anchor.",
                )
    if not anchors:
        fallback_a = _snap_executable_seq(seq_min, seq_min=seq_min, seq_max=seq_max, align=exec_align)
        if fallback_a is not None:
            by_seq[fallback_a] = SeqCliffPoint.create(
                seq_len=fallback_a,
                cliff_kind="anchor",
                split="train",
                priority=0,
                formula_expr=f"seq_min_anchor(align={exec_align})",
                hw_inputs={"cp_stride": cp_stride, "local_kv_abi_divisor": abi_div},
                rationale="Range lower-bound executable anchor.",
            )
    if not auto_physical_cliffs or cliff_budget_per_arm <= 0:
        return tuple(sorted(by_seq.values(), key=_cliff_sequence_order))

    candidates: list[SeqCliffPoint] = []
    hw_base = {
        "aic_count": aic, "aiv_count": aiv, "ub_eff_bytes": ub_eff,
        "l2_bytes": l2_cap, "cp_stride": cp_stride, "local_kv_heads": local_kv_heads,
        "kv_block_size": blk, "concurrency": batch, "local_kv_abi_divisor": abi_div,
    }

    # 1. Wave quantization cliff (AIC/AIV core waves)
    wave_seq = cp_stride * math.ceil(aic / max(1, batch * local_kv_heads)) * DEFAULT_WAVE_TILE_STRIDE
    for mult in (1, 2):
        for s_val in _neighbor_executable_seqs(mult * wave_seq, seq_min=seq_min, seq_max=seq_max, align=exec_align):
            candidates.append(SeqCliffPoint.create(
                seq_len=s_val, cliff_kind="wave_cliff", split="heldout", priority=1,
                formula_expr=f"{mult} * dcp*pcp * ceil(AIC / (B*H_kv_loc)) * {DEFAULT_WAVE_TILE_STRIDE}",
                hw_inputs={**hw_base, "wave_seq": wave_seq, "wave_mult": mult},
                rationale="AIC/AIV core-wave tail quantization boundary.",
            ))

    # 2. UB double-buffer reload cliff
    s_ub = int(ub_eff // max(1.0, float(DOUBLE_BUFFER_FACTOR) * ub_b_per_pos)) * cp_stride
    for s_val in _neighbor_executable_seqs(s_ub, seq_min=seq_min, seq_max=seq_max, align=exec_align, delta_override=blk):
        candidates.append(SeqCliffPoint.create(
            seq_len=s_val, cliff_kind="ub_cliff", split="heldout", priority=2,
            formula_expr="floor(U_eff / (2 * b_ub_per_pos)) * dcp * pcp",
            hw_inputs={**hw_base, "s_ub_raw": s_ub, "ub_bytes_per_pos": round(ub_b_per_pos, 2)},
            rationale="Unified Buffer double-buffered single-pass reload knee.",
        ))

    # 3. Shared L2 cache residency cliff (buffer_units.l2 == 1; skipped for fixed-size recurrent-only models)
    s_l2 = int(l2_cap // max(1.0, float(batch) * kv_b_per_tok)) if kv_b_per_tok > 0.0 else 0
    if kv_b_per_tok > 0.0 and s_l2 > 0:
        for mult_tag, raw_s in (
            ("0.5", int(s_l2 * L2_CLIFF_LOW_RATIO)),
            ("1.0", s_l2),
            ("1.5", int(math.ceil(s_l2 * L2_CLIFF_HIGH_RATIO))),
        ):
            snapped = _snap_executable_seq(raw_s, seq_min=seq_min, seq_max=seq_max, align=exec_align)
            if snapped is not None:
                candidates.append(SeqCliffPoint.create(
                    seq_len=snapped, cliff_kind="l2_cliff", split="heldout", priority=1,
                    formula_expr=f"{mult_tag} * floor(L2 / (B * b_kv_per_tok))",
                    hw_inputs={**hw_base, "s_l2_raw": s_l2, "kv_bytes_per_tok": round(kv_b_per_tok, 2)},
                    rationale="Shared L2 warm-to-HBM-streaming transition knee.",
                ))

    # 4. Paged KV block-table boundary cliff nearest L2/UB knee
    pivot = max(blk, min(seq_max, s_l2 if (s_l2 > 0 and seq_min <= s_l2 <= seq_max) else s_ub))
    page_edge = max(blk, (pivot // blk) * blk)
    for raw_s in (page_edge - exec_align, page_edge + exec_align):
        snapped = _snap_executable_seq(raw_s, seq_min=seq_min, seq_max=seq_max, align=exec_align)
        if snapped is not None:
            candidates.append(SeqCliffPoint.create(
                seq_len=snapped, cliff_kind="kv_block_cliff", split="heldout", priority=3,
                formula_expr=f"m * block_size({blk}) +/- align({exec_align})",
                hw_inputs={**hw_base, "page_edge": page_edge},
                rationale="Paged KV cache tail-block allocation transition.",
            ))

    # 5. Sparse indexer top-k & HiSparse host buffer transition cliff
    for label, threshold in (
        ("index_topk", sparse_topk),
        ("hisparse_buffer", sparse_topk_buffer_size),
    ):
        if threshold is None or threshold <= 0:
            continue
        for s_val in _neighbor_executable_seqs(int(threshold), seq_min=seq_min, seq_max=seq_max, align=exec_align):
            candidates.append(SeqCliffPoint.create(
                seq_len=s_val, cliff_kind="index_pool_cliff", split="heldout", priority=1,
                formula_expr=f"{label}({threshold}) +/- align({exec_align})",
                hw_inputs={**hw_base, label: int(threshold)},
                rationale=f"Sparse {label} dense-to-sparse / host-offload threshold.",
            ))

    # Deduplicate and respect cliff_budget_per_arm while ensuring cliff-kind diversity
    added = 0
    seen_kinds: set[str] = set()
    ordered = sorted(candidates, key=_cliff_priority_order)
    # First pass: at least one point per cliff kind
    for cand in ordered:
        if added >= cliff_budget_per_arm:
            break
        if cand.seq_len in by_seq or cand.cliff_kind in seen_kinds:
            continue
        by_seq[cand.seq_len] = cand
        seen_kinds.add(cand.cliff_kind)
        added += 1
    # Second pass: fill remaining budget by priority
    for cand in ordered:
        if added >= cliff_budget_per_arm:
            break
        if cand.seq_len in by_seq:
            continue
        by_seq[cand.seq_len] = cand
        added += 1

    # Optional explicit negative ABI rejection probe when exec_align > 1
    if include_abi_rejection and exec_align > 1:
        rej_seq = min(seq_max, max(seq_min, ((seq_min + exec_align - 1) // exec_align) * exec_align + 1))
        if rej_seq % exec_align != 0 and rej_seq not in by_seq:
            by_seq[rej_seq] = SeqCliffPoint.create(
                seq_len=rej_seq,
                cliff_kind="kv_block_cliff",
                split="abi_rejection",
                priority=9,
                formula_expr=f"indivisible_probe(align={exec_align})",
                hw_inputs=hw_base,
                rationale="Intentional ABI-indivisible negative probe point.",
            )

    return tuple(sorted(by_seq.values(), key=_cliff_sequence_order))


# ---------------------------------------------------------------------------
# Structural Parallel-Arm Enumerator (First-Principles General + Shipping Rule)
# ---------------------------------------------------------------------------

def _model_heads_divisible(model: ModelSpec, tp: int, pcp: int = 1) -> bool:
    for lp in model.layer_plans:
        heads = int(lp.num_heads or 0)
        if heads > 0 and heads % tp != 0:
            return False
        if str(lp.attention) == "kda" and heads > 0 and heads % (tp * pcp) != 0:
            return False
    return True


def _model_has_sparse_indexer(model: ModelSpec) -> bool:
    return any(
        bool(lp.indexer) or int(lp.index_topk or 0) > 0
        for lp in model.layer_plans
    )


def _validate_arm_for_model(
    model: ModelSpec,
    arm: ParallelArmSpec,
    *,
    feature_track: str = "shipping",
) -> tuple[bool, str]:
    if not _model_heads_divisible(model, arm.tp, arm.pcp):
        return False, f"heads_not_divisible:tp={arm.tp},pcp={arm.pcp}"
    experts = int(model.num_experts or 0)
    if arm.ep > 1 and experts <= 0:
        return False, f"ep_requested_for_dense_model:ep={arm.ep}"
    if experts > 0 and arm.ep > experts:
        return False, f"ep_exceeds_experts:ep={arm.ep},experts={experts}"
    if arm.routed_expert_tp > 1:
        if experts <= 0:
            return False, "routed_expert_tp_requires_moe"
        if str(feature_track).strip().lower() == "shipping":
            return False, "shipping_requires_routed_expert_tp_1"
    if arm.sparse_kv_offload and not _model_has_sparse_indexer(model):
        return False, "hisparse_requires_sparse_indexer_model"
    for role, width in arm.linear_sharding.placements:
        if arm.dp % width:
            return False, f"local_tp_width_not_divisor_of_dp:{width}!|{arm.dp}"
        if role != "logits" and width > arm.tp and width % arm.tp:
            return False, f"local_tp_width_not_multiple_of_tp:{width}%{arm.tp}"
    try:
        pspec = ParallelSpec(
            dp=arm.dp, tp=arm.tp, ep=arm.ep, pp=arm.pp,
            dcp=Slot.of(arm.dcp), pcp=arm.pcp,
            expert_tp=Slot.of(arm.routed_expert_tp) if experts > 0 else EMPTY_SLOT,
            linear_sharding=arm.linear_sharding,
        )
        validate_parallel(pspec, model)
    except ModelingError as exc:
        return False, f"parallel_spec_invalid:{exc}"
    if experts > 0 and str(feature_track).strip().lower() == "shipping" and int(pspec.etp) != 1:
        return False, "shipping_requires_routed_expert_tp_1"
    if arm.pcp > 1 and any(layer.attention == "gdn" for layer in (model.layer_plans or (model,))):
        return False, "pcp_unsupported_on_gdn"
    if arm.dcp > 1 and model.engram.present:
        return False, "dcp_unsupported_on_engram"
    if arm.dcp > 1 and not _supports_dcp(model, arm):
        return False, "dcp_model_or_topology"
    return True, "ok"


def _supports_dcp(model: ModelSpec, arm: ParallelArmSpec) -> bool:
    if is_v41_replicated_cache_model(model) or has_kpool_indexer(model):
        return False
    domain = arm.tp * arm.pcp
    has_kv = False
    for layer in model.layer_plans or (model,):
        attention = layer.attention
        if attention in {"gqa", "mha", "mqa"}:
            has_kv = True
            kv_heads = layer.num_kv_heads or model.num_kv_heads
            if kv_heads < 1 or arm.tp <= kv_heads or arm.tp % kv_heads:
                return False
            if (arm.tp // kv_heads * arm.pcp) % arm.dcp or (arm.pcp > 1 and arm.dcp != arm.pcp):
                return False
        elif attention in {"mla", "dsa"} or (layer.cache_kind if isinstance(layer, LayerPlan) else "") == "window_compressed":
            has_kv = True
            sparse = attention == "dsa" or (
                isinstance(layer, LayerPlan)
                and (layer.topk_owner_layer_id != -1 or layer.index_k_owner_layer_id != -1 or layer.indexer or layer.owns_topk)
            )
            if (sparse and arm.dcp not in {arm.pcp, domain}) or domain % arm.dcp:
                return False
    return has_kv


def _effective_arm_model(model: ModelSpec, layers: int | None) -> ModelSpec:
    if layers is None:
        return model
    total = len(model.layer_plans) or model.layers
    limit = min(total, max(1, layers))
    plans = model.layer_plans[:limit]
    dense_only = (plans and not any(layer.ffn == "moe" for layer in plans)) or (
        not plans and int((model.first_k_dense_replace if isinstance(model, _DensePrefixModel) else 0) or 0) >= limit
    )
    if dense_only:
        return replace(
            model, layers=limit, layer_plans=LayerSequence.from_layers(plans), ffn="dense", num_experts=0,
            num_shared_experts=0, top_k=0, moe_intermediate_size=0, expert_routing=(), zero_expert_num=0,
        )
    return replace(model, layers=limit, layer_plans=LayerSequence.from_layers(plans))


def _default_production_arms_for_model(
    model: ModelSpec, *, feature_track: str = "shipping", deployment_mode: str = "colocated",
) -> list[ParallelArmSpec]:
    experts = int(model.num_experts or 0)
    candidates: list[ParallelArmSpec] = []
    if experts > 0:
        base_tp = DEFAULT_TP if _model_heads_divisible(model, DEFAULT_TP) else (
            ALT_TP_QUARTER if _model_heads_divisible(model, ALT_TP_QUARTER) else 1
        )
        base_ep = min(experts, max(base_tp, LOCAL_MOE_EP))
        if base_ep % base_tp != 0:
            base_ep = base_tp if base_tp <= experts else 1
        dp_base = max(1, base_ep // max(1, base_tp))
        candidates.append(ParallelArmSpec.create(
            arm_id=f"tp{base_tp}_ep{base_ep}", dp=dp_base, tp=base_tp, ep=base_ep,
            num_devices=Slot.of(dp_base * base_tp), deployment_mode=deployment_mode,
        ))
        if base_ep > 1:
            candidates.append(ParallelArmSpec.create(
                arm_id=f"dp{base_ep}_ep{base_ep}", dp=base_ep, tp=1, ep=base_ep,
                num_devices=Slot.of(base_ep), deployment_mode=deployment_mode,
            ))
        if base_tp >= 2:
            dcp_deg = base_tp if _model_has_sparse_indexer(model) else DEFAULT_CP_DEGREE
            candidates.append(ParallelArmSpec.create(
                arm_id=f"dp_dcp{dcp_deg}_tp{base_tp}_ep{base_ep}",
                dp=dp_base, tp=base_tp, ep=base_ep, dcp=dcp_deg,
                num_devices=Slot.of(dp_base * base_tp), deployment_mode=deployment_mode,
            ))
            candidates.append(ParallelArmSpec.create(
                arm_id=f"local_tp{base_tp}_sh{base_tp}",
                dp=dp_base, tp=base_tp, ep=base_ep,
                linear_sharding=LinearShardingPlan((
                    (LinearShardingRole.ATTENTION_INPUT, base_tp),
                    (LinearShardingRole.ATTENTION_OUTPUT, base_tp),
                    (LinearShardingRole.SHARED_EXPERT, base_tp),
                )),
                num_devices=Slot.of(dp_base * base_tp), deployment_mode=deployment_mode,
            ))
        if base_tp >= ALT_TP_QUARTER and _model_heads_divisible(model, ALT_TP_QUARTER, DEFAULT_CP_DEGREE):
            pcp_ep = min(experts, max(ALT_TP_QUARTER * DEFAULT_CP_DEGREE, base_ep))
            pcp_dp = max(1, pcp_ep // (ALT_TP_QUARTER * DEFAULT_CP_DEGREE))
            candidates.append(ParallelArmSpec.create(
                arm_id=f"pcp{DEFAULT_CP_DEGREE}_dcp{DEFAULT_CP_DEGREE}_tp{ALT_TP_QUARTER}",
                dp=pcp_dp, tp=ALT_TP_QUARTER, ep=pcp_ep,
                pcp=DEFAULT_CP_DEGREE, dcp=DEFAULT_CP_DEGREE,
                num_devices=Slot.of(pcp_dp * ALT_TP_QUARTER * DEFAULT_CP_DEGREE),
                deployment_mode=deployment_mode,
            ))
        if _model_has_sparse_indexer(model):
            candidates.append(ParallelArmSpec.create(
                arm_id=f"hisparse_tp{base_tp}_ep{base_ep}",
                dp=dp_base, tp=base_tp, ep=base_ep,
                sparse_kv_offload=True, num_devices=Slot.of(dp_base * base_tp),
                deployment_mode=deployment_mode,
            ))
        if str(feature_track).strip().lower() != "shipping" and base_tp >= 2:
            etp_ep = max(1, base_ep // 2)
            candidates.append(ParallelArmSpec.create(
                arm_id=f"physics_etp2_ep{etp_ep}",
                dp=max(1, (etp_ep * 2) // base_tp), tp=base_tp, ep=etp_ep,
                routed_expert_tp=2, linear_sharding=LinearShardingPlan(((LinearShardingRole.SHARED_EXPERT, base_tp),)),
                num_devices=Slot.of(max(base_tp, etp_ep * 2)),
                deployment_mode=deployment_mode,
            ))
    else:
        for tp_cand in (DEFAULT_TP, ALT_TP_QUARTER, 1):
            if _model_heads_divisible(model, tp_cand):
                candidates.append(ParallelArmSpec.create(
                    arm_id=f"tp{tp_cand}", dp=1, tp=tp_cand, ep=1, num_devices=Slot.of(tp_cand),
                    deployment_mode=deployment_mode,
                ))
                break
        if _model_heads_divisible(model, ALT_TP_QUARTER, DEFAULT_CP_DEGREE):
            candidates.append(ParallelArmSpec.create(
                arm_id=f"pcp{DEFAULT_CP_DEGREE}_dcp{DEFAULT_CP_DEGREE}_tp{ALT_TP_QUARTER}",
                dp=1, tp=ALT_TP_QUARTER, ep=1, pcp=DEFAULT_CP_DEGREE, dcp=DEFAULT_CP_DEGREE,
                num_devices=Slot.of(ALT_TP_QUARTER * DEFAULT_CP_DEGREE),
                deployment_mode=deployment_mode,
            ))
    return candidates


def enumerate_parallel_arms(
    model: ModelSpec,
    sku: str,
    requested_arms: Sequence[ParallelArmSpec | str] = (),
    *,
    model_ref: str | Mapping[str, _MatrixValue] | None = None,
    deployment_mode: str = "colocated",
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    seq_len: int = DEFAULT_SEQ_MIN,
    layers: int | None = None,
    feature_track: str = "shipping",
) -> tuple[tuple[ParallelArmSpec, ...], tuple[dict[str, str], ...]]:
    """Expand and validate structural parallel arms for ``model`` without AG014 model checks."""
    del sku, model_ref, ttft_slo_ms, tpot_slo_ms, seq_len
    model = _effective_arm_model(model, layers)
    raw_list: list[ParallelArmSpec] = []
    skipped: list[dict[str, str]] = []
    explicit_request = bool(requested_arms)
    if not requested_arms:
        raw_list.extend(_default_production_arms_for_model(
            model, feature_track=feature_track, deployment_mode=deployment_mode,
        ))
    else:
        for item in requested_arms:
            if isinstance(item, ParallelArmSpec):
                if item.auto_sla:
                    raise ModelingError("auto_sla_requires_reporting_orchestrator")
                raw_list.append(item)
            else:
                tok = str(item).strip().lower()
                expanded, exp_skip = _expand_named_arm_preset(
                    tok, model, deployment_mode=deployment_mode, feature_track=feature_track,
                )
                raw_list.extend(expanded)
                skipped.extend(exp_skip)
    valid: list[ParallelArmSpec] = []
    seen_ids: set[str] = set()
    for arm in raw_list:
        ok, reason = _validate_arm_for_model(model, arm, feature_track=feature_track)
        if not ok:
            skipped.append({"arm_id": arm.arm_id, "reason": reason})
            continue
        if arm.arm_id not in seen_ids:
            seen_ids.add(arm.arm_id)
            valid.append(arm)
    if not valid and not explicit_request:
        fallback = ParallelArmSpec.create(
            arm_id="tp1", dp=1, tp=1, ep=1, pp=1, num_devices=Slot.of(1), deployment_mode=deployment_mode,
        )
        ok, _ = _validate_arm_for_model(model, fallback, feature_track=feature_track)
        if ok:
            valid.append(fallback)
    return tuple(valid), tuple(skipped)


def _expand_named_arm_preset(
    tok: str,
    model: ModelSpec,
    *,
    deployment_mode: str,
    feature_track: str,
) -> tuple[list[ParallelArmSpec], list[dict[str, str]]]:
    if tok == "auto_production":
        return _default_production_arms_for_model(
            model, feature_track=feature_track, deployment_mode=deployment_mode,
        ), []
    if tok == "auto_sla":
        raise ModelingError("auto_sla_requires_reporting_orchestrator")
    experts = int(model.num_experts or 0)
    base_tp = DEFAULT_TP if _model_heads_divisible(model, DEFAULT_TP) else (
        ALT_TP_QUARTER if _model_heads_divisible(model, ALT_TP_QUARTER) else 1
    )
    base_ep = min(experts, max(base_tp, LOCAL_MOE_EP)) if experts > 0 else 1
    if experts > 0 and base_ep % base_tp != 0:
        base_ep = base_tp if base_tp <= experts else 1
    dp_base = max(1, base_ep // max(1, base_tp)) if experts > 0 else 1
    presets: dict[str, ParallelArmSpec] = {
        "tp_x_ep": ParallelArmSpec.create(
            arm_id=f"tp{base_tp}_ep{base_ep}", dp=dp_base, tp=base_tp, ep=base_ep,
            num_devices=Slot.of(dp_base * base_tp), deployment_mode=deployment_mode,
        ),
        "dp_x_ep": ParallelArmSpec.create(
            arm_id=f"dp{max(1, base_ep)}_ep{max(1, base_ep)}", dp=max(1, base_ep), tp=1, ep=max(1, base_ep),
            num_devices=Slot.of(max(1, base_ep)), deployment_mode=deployment_mode,
        ),
        "dp_x_dcp": ParallelArmSpec.create(
            arm_id=f"dp_dcp{base_tp if _model_has_sparse_indexer(model) else DEFAULT_CP_DEGREE}",
            dp=dp_base, tp=base_tp, ep=base_ep,
            dcp=base_tp if _model_has_sparse_indexer(model) else DEFAULT_CP_DEGREE,
            num_devices=Slot.of(dp_base * base_tp), deployment_mode=deployment_mode,
        ),
        "dp_dcp": ParallelArmSpec.create(
            arm_id=f"dp_dcp{base_tp if _model_has_sparse_indexer(model) else DEFAULT_CP_DEGREE}",
            dp=dp_base, tp=base_tp, ep=base_ep,
            dcp=base_tp if _model_has_sparse_indexer(model) else DEFAULT_CP_DEGREE,
            num_devices=Slot.of(dp_base * base_tp), deployment_mode=deployment_mode,
        ),
        "local_tp": ParallelArmSpec.create(
            arm_id=f"local_tp{base_tp}_sh{base_tp}",
            dp=dp_base, tp=base_tp, ep=base_ep,
            linear_sharding=LinearShardingPlan((
                (LinearShardingRole.ATTENTION_INPUT, base_tp),
                (LinearShardingRole.ATTENTION_OUTPUT, base_tp),
                (LinearShardingRole.SHARED_EXPERT, base_tp),
            )),
            num_devices=Slot.of(dp_base * base_tp), deployment_mode=deployment_mode,
        ),
        "pcp_x_dcp": ParallelArmSpec.create(
            arm_id=f"pcp{DEFAULT_CP_DEGREE}_dcp{DEFAULT_CP_DEGREE}_tp{ALT_TP_QUARTER}",
            dp=1, tp=ALT_TP_QUARTER, ep=min(experts, ALT_TP_QUARTER * DEFAULT_CP_DEGREE) if experts > 0 else 1,
            pcp=DEFAULT_CP_DEGREE, dcp=DEFAULT_CP_DEGREE,
            num_devices=Slot.of(ALT_TP_QUARTER * DEFAULT_CP_DEGREE), deployment_mode=deployment_mode,
        ),
        "hisparse": ParallelArmSpec.create(
            arm_id=f"hisparse_tp{base_tp}_ep{base_ep}",
            dp=dp_base, tp=base_tp, ep=base_ep, sparse_kv_offload=True,
            num_devices=Slot.of(dp_base * base_tp), deployment_mode=deployment_mode,
        ),
    }
    if tok in presets:
        return [presets[tok]], []
    if tok.startswith("tp") and tok[2:].isdigit():
        tval = max(1, int(tok[2:]))
        return [ParallelArmSpec.create(
            arm_id=f"tp{tval}", dp=1, tp=tval, ep=1, num_devices=Slot.of(tval), deployment_mode=deployment_mode,
        )], []
    raise ModelingError(f"unknown_parallel_arm_preset:{tok!r}")


# ---------------------------------------------------------------------------
# Dual-Peak HBM + HiSparse Host DDR Admissibility Gate (Astra #4)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# White-Box Formulas, msprof Mapping & 31-Field CanonicalKernelKey
# ---------------------------------------------------------------------------

def _msprof_accelerator_core(op: OperatorExportRow, builder: str) -> AcceleratorCore:
    if builder in COLLECTIVE_BUILDERS:
        return "HCCL"
    tt = str(op.task_type or "").strip().upper()
    match tt:
        case "AI_CORE" | "AI_VECTOR_CORE" | "MIX_AIC" | "MIX_AIV" | "HCCL" | "DSA":
            return tt
    if "HCCL" in tt or "COMM" in tt:
        return "HCCL"
    if "MIX_AIC" in tt or "MIX" in tt:
        return "MIX_AIC"
    if "VECTOR" in tt or "AIV" in tt:
        return "AI_VECTOR_CORE"
    if op.flops > 0 and op.vector_ops > 0:
        return "MIX_AIC"
    if op.flops > 0:
        return "AI_CORE"
    return "AI_VECTOR_CORE"


_MATRIX_BOUNDS: Mapping[str, tuple[BoundType, str]] = MappingProxyType({
    "memory_bound": ("Memory Bound (HBM)", "hbm"),
    "cube_bound": ("Compute Bound (Cube)", "cube"),
    "vector_bound": ("Compute Bound (Vector)", "vector"),
    "link_bound": ("Communication Bound", "link"),
    "host_h2d_bound": ("Communication Bound", "host_h2d"),
    "launch_bound": ("Latency Bound", "launch"),
    "": ("Latency Bound", "launch"),
})


def _clean_cube_dtype(raw_dtype: str, nominal_spec: HardwareNominalSpec, *, has_cube_work: bool = True) -> str:
    declared = raw_dtype.strip().lower()
    aliases = _DTYPE_PEAK_ALIASES.get(declared) or _PEAK_DTYPE_ALIASES.get(declared, (declared,))
    canonical = aliases[0]
    if has_cube_work and canonical not in nominal_spec.cube_peaks_flops_per_s:
        raise ModelingError(f"nominal_spec_unsupported_cube_dtype:{nominal_spec.sku}:{raw_dtype}")
    return canonical


def _format_tensor_triplet(shapes: Sequence[Sequence[int]], dtypes: Sequence[str], layouts: Sequence[str]) -> tuple[str, str, str]:
    sh_str = ";".join(",".join(str(int(d)) for d in s) for s in shapes if s)
    dt_str = ";".join(str(d).upper() for d in dtypes if d)
    ly_str = ";".join(str(ly).upper() for ly in layouts if ly)
    return sh_str, dt_str, ly_str


def build_operator_formula(
    op: OperatorExportRow,
    builder: str,
    *,
    shape_dict: Mapping[str, int],
    cube_dtype: str,
    seq_len: int,
    concurrency: int,
) -> tuple[str, dict[str, BenchJson]]:
    """Produce a human-readable white-box analytical formula and substituted parameters (pure English)."""
    b_el = max(1, ELEMENT_BYTES.get(cube_dtype.lower(), 2))
    if builder in {"matmul", "quant_matmul", "all_gather_matmul", "matmul_reduce_scatter"}:
        m = int(shape_dict.get("m", op.shape[0] if op.shape else concurrency))
        n = int(shape_dict.get("n", op.shape[1] if len(op.shape) > 1 else 1))
        k = int(shape_dict.get("k", op.shape[2] if len(op.shape) > 2 else 1))
        return (
            "FLOPs = 2*M*N*K; HBM = M*K*b_in + K*N*b_w + M*N*b_out; T_theo = max(FLOPs/P_cube_nom, HBM/B_hbm_nom)",
            {"M": m, "N": n, "K": k, "b_in": b_el, "b_w": b_el, "b_out": b_el},
        )
    if builder in {"grouped_matmul", "grouped_matmul_swiglu_quant"}:
        m = int(shape_dict.get("m", op.shape[0] if op.shape else concurrency))
        n = int(shape_dict.get("n", op.shape[1] if len(op.shape) > 1 else 1))
        k = int(shape_dict.get("k", op.shape[2] if len(op.shape) > 2 else 1))
        e = int(shape_dict.get("e", 1))
        return (
            "FLOPs = 2*M_sum*N*K; HBM = M_sum*K*b_in + E_act*K*N*b_w + M_sum*N*b_out; T_theo = max(FLOPs/P_cube_nom, HBM/B_hbm_nom)",
            {"M_sum": m, "N": n, "K": k, "E_act": e, "b_w": b_el},
        )
    if builder in {
        "absorbed_mla", "fused_infer_attention", "incre_flash_attention",
        "fusion_attention", "sparse_flash_attention", "mixed_quant_sparse_mla", "block_sparse_attention_c8",
    }:
        return (
            "FLOPs = 2*B*H_q*Q*S_kv*(D_qk + D_v); HBM = Q_bytes + KV_read_bytes + O_bytes; T_theo = max(FLOPs/P_cube_nom, HBM/B_hbm_nom)",
            {
                "B": int(shape_dict.get("sequences", concurrency)),
                "H_q": int(shape_dict.get("heads", 1)),
                "Q": int(shape_dict.get("q_len", 1)),
                "S_kv": int(shape_dict.get("kv_len", seq_len)),
                "D": int(shape_dict.get("head_dim", DEFAULT_HEAD_DIM)),
            },
        )
    if builder in COLLECTIVE_BUILDERS:
        nbytes = int(shape_dict.get("bytes", int(round(op.link_bytes))))
        gsize = max(1, int(shape_dict.get("group_size", 1)))
        return (
            "CommBytes = V_rank * factor(N_ranks); T_theo = CommBytes / B_link_raw_nom",
            {"CommBytes": nbytes, "N_ranks": gsize},
        )
    if builder in {"lightning_indexer", "pool_key_indexer"}:
        return (
            "FLOPs = 2*B*H_idx*Q*S_kv*D_idx; HBM = Q_idx + K_idx + Scores; T_theo = max(FLOPs/P_cube_nom, HBM/B_hbm_nom)",
            {"B": concurrency, "S_kv": seq_len, "HBM_bytes": int(round(op.hbm_total_bytes))},
        )
    return (
        "T_theo = max(FLOPs/P_cube_nom, VecOps/P_vec_nom, (HBM_read + HBM_write)/B_hbm_nom)",
        {
            "FLOPs": int(round(op.flops)),
            "VecOps": int(round(op.vector_ops)),
            "HBM_read": int(round(op.hbm_read_bytes)),
            "HBM_write": int(round(op.hbm_write_bytes)),
        },
    )


def _contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    if not shape:
        return ()
    out = [1] * len(shape)
    acc = 1
    for idx in range(len(shape) - 1, -1, -1):
        out[idx] = acc
        acc *= max(1, int(shape[idx]))
    return tuple(out)


def _clamp_kv_kernel_block_size(
    builder: str,
    allocator_block_size: int,
    explicit_kernel_block_size: int | None = None,
) -> int:
    """Clamp kernel KV tile size to legal CANN tile cap while preserving allocator block size separately."""
    max_blk = (
        QUANT_LIGHTNING_INDEXER_MAX_KV_KERNEL_BLOCK_SIZE
        if builder in _LIGHTNING_INDEXER_BUILDERS
        else FIA_MAX_KV_KERNEL_BLOCK_SIZE
    )
    raw_blk = (
        int(explicit_kernel_block_size)
        if (explicit_kernel_block_size is not None and int(explicit_kernel_block_size) > 0)
        else int(allocator_block_size)
    )
    return min(max(1, raw_blk), max_blk)


def _resolve_effective_k(
    raw_k: int,
    meta_dict: Mapping[str, _MatrixValue],
    precision_abi: TensorPrecisionABI | None = None,
) -> int:
    """Resolve effective logical GEMM K accounting for explicit effective_k or packed 4-bit K."""
    explicit_k = meta_dict.get("effective_k") or meta_dict.get("unpacked_k") or meta_dict.get("logical_k")
    if isinstance(explicit_k, int) and not isinstance(explicit_k, bool) and explicit_k > 0:
        return explicit_k
    w_dt = str(
        (precision_abi.weight_dtype if precision_abi is not None else "")
        or meta_dict.get("weight_dtype")
        or meta_dict.get("weight_format")
        or ""
    ).strip().lower()
    if bool(meta_dict.get("packed_k")) and w_dt in _FOUR_BIT_QUANT_DTYPES:
        return max(1, int(raw_k)) * PACKED_FOUR_BIT_ELEMS_PER_BYTE
    return max(1, int(raw_k))


def _resolve_gemm_scale_shapes(
    *,
    m: int,
    n: int,
    k: int,
    e: int | None,
    precision_abi: TensorPrecisionABI | None,
    dtypes: Mapping[str, str],
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """Derive exact weight-scale and activation-scale tensor shapes from ``TensorPrecisionABI``."""
    w_scale_shape: tuple[int, ...] | None = None
    a_scale_shape: tuple[int, ...] | None = None
    w_blk = tuple(int(v) for v in ((precision_abi.weight_block if precision_abi is not None else ()) or ()) if int(v) > 0)
    w_sc_dt = str(dtypes.get("weight_scale") or (precision_abi.weight_scale_dtype if precision_abi is not None else "") or "").lower()
    w_dt = str(dtypes.get("weight") or (precision_abi.weight_dtype if precision_abi is not None else "") or "").lower()
    if "weight_scale" in dtypes:
        w_k_blk = w_blk[-1] if w_blk else (
            MX_QUANT_BLOCK_ELEMENTS if (w_sc_dt == "fp8_e8m0" or w_dt in {"mxfp8", "mxfp4"}) else 0
        )
        w_n_blk = w_blk[0] if len(w_blk) >= 2 else 1
        if w_k_blk > 0:
            k_groups = max(1, (k + w_k_blk - 1) // w_k_blk)
            n_groups = max(1, (n + w_n_blk - 1) // w_n_blk)
            w_scale_shape = (e, k_groups, n_groups) if e is not None else (k_groups, n_groups)
        else:
            w_scale_shape = (e, n) if e is not None else (n,)
    if "act_scale" in dtypes:
        act_mode = str(precision_abi.activation_quant_mode if precision_abi is not None else "none").lower()
        a_sc_dt = str(dtypes.get("act_scale") or (precision_abi.act_scale_dtype if precision_abi is not None else "") or "").lower()
        a_k_blk = int((precision_abi.act_group_size if precision_abi is not None else 0) or 0)
        if a_k_blk <= 0 and (act_mode == "dynamic_mx32" or a_sc_dt == "fp8_e8m0"):
            a_k_blk = MX_QUANT_BLOCK_ELEMENTS
        if a_k_blk > 0:
            a_scale_shape = (m, max(1, (k + a_k_blk - 1) // a_k_blk))
        elif act_mode == "static_per_tensor":
            a_scale_shape = (1,)
        else:
            a_scale_shape = (m,)
    return w_scale_shape, a_scale_shape


def _build_kernel_quant_meta(
    *,
    builder: str,
    is_gemm: bool,
    w_layout: str,
    precision_abi: TensorPrecisionABI | None,
    canonical_shapes: Mapping[str, int],
    dtypes: Mapping[str, str],
) -> dict[str, BenchJson]:
    q_meta: dict[str, BenchJson] = {}
    if w_layout == "FRACTAL_NZ":
        q_meta["format_code"] = FRACTAL_NZ_FORMAT_CODE
    if precision_abi is not None:
        abi_sig = str(precision_abi.abi_signature or "").strip()
        if abi_sig:
            q_meta["precision_abi_signature"] = abi_sig
        lin_method = str(precision_abi.linear_method).strip()
        if lin_method:
            q_meta["linear_method"] = lin_method
        w_blk = tuple(int(v) for v in precision_abi.weight_block if int(v) > 0)
        if w_blk:
            q_meta["weight_block"] = list(w_blk)
        if str(precision_abi.activation_quant_mode) != "none":
            q_meta["activation_quant_mode"] = str(precision_abi.activation_quant_mode)
    if is_gemm and "k" in canonical_shapes:
        m_val = max(1, int(canonical_shapes.get("m", 1)))
        n_val = max(1, int(canonical_shapes.get("n", 1)))
        k_val = max(1, int(canonical_shapes.get("k", 1)))
        e_val = (
            max(1, int(canonical_shapes.get("e", 1)))
            if builder in {"grouped_matmul", "grouped_matmul_swiglu_quant"} else None
        )
        w_sc_sh, a_sc_sh = _resolve_gemm_scale_shapes(
            m=m_val, n=n_val, k=k_val, e=e_val, precision_abi=precision_abi, dtypes=dtypes,
        )
        if w_sc_sh is not None:
            q_meta["weight_scale_shape"] = list(w_sc_sh)
        if a_sc_sh is not None:
            q_meta["act_scale_shape"] = list(a_sc_sh)
        if w_sc_sh is not None or a_sc_sh is not None or precision_abi is not None:
            q_meta["effective_k"] = k_val
    return q_meta


def _resolve_op_state_dtype(
    op: OperatorExportRow | None,
    builder: str,
    meta_dict: Mapping[str, _MatrixValue] | None = None,
    model_spec: ModelSpec | None = None,
) -> str:
    """Resolve explicit state tensor dtype (e.g. ``fp32`` for GDN/KDA/SSM/KeyPool state)."""
    meta = meta_dict or operator_contract_wire(_nullable(op.op_spec) if op is not None else None)
    for key in ("state_dtype", "state_precision", "recurrent_state_dtype"):
        val = str(_field(meta, key) or "").strip().lower()
        if val:
            return val
    for contract_key in ("gdn_state_contract", "kda_state_contract"):
        contract = _field(meta, contract_key)
        if isinstance(contract, Mapping):
            c_dt = str(contract.get("state_dtype") or "").strip().lower()
            if c_dt:
                return c_dt
    if builder in {"causal_conv1d_update", "causal_conv1d_fn"}:
        c_dt = str(_field(meta, "conv_state_dtype") or "").strip().lower()
        if c_dt:
            return c_dt
    if builder == "fused_gdn_gating":
        for key in ("A_log_dtype", "dt_bias_dtype", "beta_dtype", "gate_dtype"):
            val = str(_field(meta, key) or "").strip().lower()
            if val:
                return val
    if builder not in _STATEFUL_RECURRENT_BUILDERS:
        return ""
    if builder in {"ssm_state_gather", "ssm_state_scatter"} and op is not None:
        op_dt = str(op.dtype or "").strip().lower()
        if op_dt:
            return op_dt
    if model_spec is not None and model_spec.layer_plans:
        plans = (lp for lp in model_spec.layer_plans if str(lp.attention or "").lower() in {"gdn", "kda", "mamba"})
        uses_conv_state = builder in {"causal_conv1d_update", "causal_conv1d_fn"}
        for lp in plans:
            lp_dt = str((lp.conv_state_dtype if uses_conv_state else lp.recurrent_state_dtype) or "").strip().lower()
            if lp_dt:
                return lp_dt
    if builder in _RECURRENT_4D_BUILDERS or builder in {"ssm_state_gather", "ssm_state_scatter", "key_pool"}:
        return "fp32"
    return ""


def build_canonical_kernel_key(
    op: OperatorExportRow,
    *,
    sku: str,
    soc_arch: str,
    builder: str,
    upstream_abi: str,
    abi_backend: str,
    phase: PhaseKind,
    seq_len: int,
    concurrency: int,
    capture_mode: CaptureMode,
    parallel: ParallelArmSpec,
    kv_block_size: int,
    shape_dict: Mapping[str, int],
    cube_dtype: str,
    link_tier: str,
    per_expert_token_counts: tuple[int, ...] | None = None,
    per_rank_token_counts: tuple[int, ...] | None = None,
    group_ranks: tuple[int, ...] | None = None,
    precision_abi: TensorPrecisionABI | None = None,
    cache_dtype: str = "",
    cache_layout: str = "",
    kv_kernel_block_size: int | None = None,
    collective_algorithm: str | None = None,
    split_sizes: tuple[int, ...] | None = None,
    state_dtype: str = "",
    state_layout: str = "",
) -> CanonicalKernelKey:
    """[Cohesive-Pipeline] Build exact 31-field stateless model-agnostic ``CanonicalKernelKey``."""
    kind: KernelKeyKind = "collective" if builder in COLLECTIVE_BUILDERS else "operator"
    dims = tuple(max(1, int(d)) for d in (op.shape or ()))
    is_kv_op = builder in _KV_OP_BUILDERS
    in_layout = "TND" if is_kv_op else "ND"
    op_spec = _nullable(op.op_spec)
    declarations = operator_contract_wire(op_spec)
    raw_op_dt = str(op.dtype or "").strip().lower()
    fallback_dt = raw_op_dt if raw_op_dt in _NON_CUBE_PRESERVED_DTYPES else str(cube_dtype).lower()
    in_dt = str(
        (precision_abi.input_dtype if precision_abi is not None else "")
        or declarations.get("input_format")
        or declarations.get("input_dtype")
        or fallback_dt
    ).strip().lower()
    out_dt = str(
        (precision_abi.output_dtype if precision_abi is not None else "")
        or declarations.get("output_format")
        or declarations.get("output_dtype")
        or fallback_dt
    ).strip().lower()
    w_dt = str((precision_abi.weight_dtype if precision_abi is not None else "") or cube_dtype).lower()
    w_layout = str(
        (precision_abi.weight_layout if precision_abi is not None else "")
        or ("FRACTAL_NZ" if builder in {"quant_matmul", "grouped_matmul", "grouped_matmul_swiglu_quant"} else "ND")
    )
    dtypes: dict[str, str] = {"input": in_dt, "output": out_dt}
    layouts: dict[str, str] = {"input": in_layout, "output": in_layout}
    is_gemm = builder in {
        "matmul", "quant_matmul", "grouped_matmul", "grouped_matmul_swiglu_quant",
        "all_gather_matmul", "matmul_reduce_scatter",
    }
    if is_gemm:
        dtypes["weight"] = w_dt
        layouts["weight"] = w_layout
        w_sc = str((precision_abi.weight_scale_dtype if precision_abi is not None else "") or "").lower()
        a_sc = str((precision_abi.act_scale_dtype if precision_abi is not None else "") or "").lower()
        if w_sc:
            dtypes["weight_scale"] = w_sc
            layouts["weight_scale"] = "ND"
        if a_sc:
            dtypes["act_scale"] = a_sc
            layouts["act_scale"] = "ND"
    if is_kv_op:
        c_dt = str(cache_dtype or in_dt).strip().lower()
        dtypes["cache"] = c_dt
        layouts["cache"] = str(cache_layout or "PA_BSND").strip() or "PA_BSND"
    if builder == "absorbed_mla":
        rope_dt = dtypes.get("cache", in_dt)
        dtypes["query_rope"] = in_dt
        dtypes["key_rope"] = rope_dt
        layouts["query_rope"] = in_layout
        layouts["key_rope"] = layouts.get("cache", "PA_BSND")
    eff_state_dt = str(state_dtype or "").strip().lower() or _resolve_op_state_dtype(op, builder, declarations)
    if eff_state_dt:
        dtypes["state"] = eff_state_dt
        layouts["state"] = str(state_layout or "ND").strip() or "ND"
    strides: dict[str, tuple[int, ...]] = {}
    offsets: dict[str, int] = {}
    if dims:
        strides["input"] = _contiguous_strides(dims)
        offsets["input"] = 0
    cp_stride = max(1, parallel.dcp * parallel.pcp)
    local_kv = int(shape_dict.get("kv_len", max(1, seq_len // cp_stride)))
    page_geo: dict[str, int] | None = None
    kv_alloc_blk: int | None = None
    kv_kern_blk: int | None = None
    cp_interleave: int | None = None
    canonical_shapes = dict(shape_dict)
    if is_kv_op:
        kv_alloc_blk = max(1, int(kv_block_size))
        kv_kern_blk = _clamp_kv_kernel_block_size(builder, kv_alloc_blk, kv_kernel_block_size)
        if builder in _LIGHTNING_INDEXER_BUILDERS and "kv_kernel_block_size" in canonical_shapes:
            canonical_shapes["kv_kernel_block_size"] = kv_kern_blk
        cp_interleave = kv_alloc_blk if local_kv < seq_len else None
        num_pages = max(1, (local_kv + kv_alloc_blk - 1) // kv_alloc_blk) * max(1, concurrency)
        slot_stride = int(shape_dict.get("head_dim", DEFAULT_HEAD_DIM))
        page_geo = {
            "num_pages": num_pages,
            "page_bytes": kv_alloc_blk * slot_stride * max(1, ELEMENT_BYTES.get(dtypes["cache"], 2)),
            "slot_stride": slot_stride,
        }
    ordered_ranks: tuple[int, ...] | None = None
    link_tiers: tuple[str, ...] | None = None
    coll_algo: str | None = (
        str(collective_algorithm).strip().lower()
        if (kind == "collective" and collective_algorithm and str(collective_algorithm).strip())
        else None
    )
    if kind == "collective":
        if not group_ranks:
            raise BenchTopologyError(f"collective_participants_missing:{builder}")
        ordered_ranks = tuple(int(r) for r in group_ranks)
        if not str(link_tier or "").strip():
            raise BenchTopologyError(f"collective_link_tier_missing:{builder}")
        link_tiers = (str(link_tier).strip(),)
    q_meta = _build_kernel_quant_meta(
        builder=builder,
        is_gemm=is_gemm,
        w_layout=w_layout,
        precision_abi=precision_abi,
        canonical_shapes=canonical_shapes,
        dtypes=dtypes,
    )
    return CanonicalKernelKey.create(
        kind=kind,
        sku=_req_nonempty_str(sku, "canonical_key_sku_required"),
        soc_arch=_req_soc_arch(soc_arch, "canonical_key_soc_arch_invalid"),
        abi_backend=abi_backend,
        upstream_abi=upstream_abi,
        bench_builder=builder,
        canonical_shapes=canonical_shapes,
        strides=strides,
        storage_offsets=offsets,
        dtypes=dtypes,
        layouts=layouts,
        kv_allocator_block_size=Slot.of(kv_alloc_blk) if kv_alloc_blk is not None else EMPTY_SLOT,
        kv_kernel_block_size=Slot.of(kv_kern_blk) if kv_kern_blk is not None else EMPTY_SLOT,
        cp_kv_cache_interleave_size=Slot.of(cp_interleave) if cp_interleave is not None else EMPTY_SLOT,
        page_geometry=Slot.of(page_geo) if page_geo is not None else EMPTY_SLOT,
        per_expert_token_counts=Slot.of(per_expert_token_counts) if per_expert_token_counts is not None else EMPTY_SLOT,
        per_rank_token_counts=Slot.of(per_rank_token_counts) if per_rank_token_counts is not None else EMPTY_SLOT,
        capture_mode=capture_mode,
        aclgraph_padded_bucket=(Slot.of(max(1, concurrency)) if capture_mode == "aclgraph" else EMPTY_SLOT),
        workspace_policy="default",
        stream_dependencies=(),
        residency="cold_hbm",
        quant_meta=q_meta,
        op_attrs={"phase": str(phase)},
        ordered_rank_placement=Slot.of(ordered_ranks) if ordered_ranks is not None else EMPTY_SLOT,
        link_tiers=Slot.of(link_tiers) if link_tiers is not None else EMPTY_SLOT,
        collective_algorithm=Slot.of(coll_algo) if coll_algo is not None else EMPTY_SLOT,
        split_sizes=(Slot.of(tuple(int(v) for v in split_sizes)) if split_sizes else EMPTY_SLOT),
        timed_nodes=EMPTY_SLOT,
        edges=EMPTY_SLOT,
    )


# ---------------------------------------------------------------------------
# Single-Spine Operator Matrix Evaluation
# ---------------------------------------------------------------------------

def resolve_model_spec_public(model_ref: str | Path | Mapping[str, JsonValue] | ModelSpec) -> ModelSpec:
    """Resolve a catalog ID, local HuggingFace ``config.json``, or inline mapping via public catalog APIs."""
    if isinstance(model_ref, ModelSpec):
        return model_ref
    if isinstance(model_ref, Mapping):
        raw = dict(model_ref)
        if "layers" in raw and "hidden_size" in raw and "model_type" not in raw:
            return parse_model_spec(raw)
        return build_model_spec(str(raw.get("name") or raw.get("model_type") or "inline-model"), raw)
    path = Path(model_ref)
    if path.is_file():
        raw_cfg = _load_model_config(path)
        if "layers" in raw_cfg and "hidden_size" in raw_cfg and "model_type" not in raw_cfg:
            return parse_model_spec(raw_cfg)
        return build_model_spec(path.stem, raw_cfg)
    if path.is_dir() and (path / "config.json").is_file():
        return build_model_spec(path.name, _load_model_config(path / "config.json"))
    return load_catalog_model(str(model_ref))


def _load_model_config(path: Path) -> JsonObject:
    raw: JsonValue = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AttributeError(f"'{type(raw).__name__}' object has no attribute 'get'")
    return raw


def _resolve_model_label(model_input: str | Path | Mapping[str, _MatrixValue], model_spec: ModelSpec) -> str:
    if isinstance(model_input, str):
        p = Path(model_input)
        if p.suffix.lower() == ".json":
            return str(model_spec.name or p.stem)
        return model_input.strip()
    if isinstance(model_input, Path):
        return str(model_spec.name or model_input.stem)
    return str(model_spec.name or "custom-model")


def _build_cell_dag(operators: Sequence[OperatorExportRow]) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Build acyclic unfolded DAG ``(nodes, edges)`` keyed by full ``OpOccurrence``."""
    nodes: list[str] = []
    node_set: set[str] = set()
    edges: list[tuple[str, str]] = []
    by_occ: dict[OpOccurrence, OperatorExportRow] = {op.occurrence: op for op in operators}
    unique_op_ids = len({op.op_id for op in operators}) == len(operators)

    def _base_nid(op: OperatorExportRow) -> str:
        if unique_op_ids:
            return op.op_id
        occ = op.occurrence
        rk = f".d{int(occ.rank.value)}" if occ.rank.present else ""
        return f"r{int(occ.replica)}.s{int(occ.stage)}{rk}:{op.op_id}"

    last_on_stream: dict[tuple[int, int, int | None, str], str] = {}
    for op in operators:
        occ = op.occurrence
        rep = max(1, int(op.repeat_count))
        base_id = _base_nid(op)
        stream_key = (int(occ.replica), int(occ.stage), _nullable(occ.rank), str(op.stream or f"stream_{int(op.stream_index or 0)}"))
        explicit_preds: list[str] = []
        for pred in op.predecessors:
            p_op = by_occ.get(pred)
            if p_op is not None and p_op.occurrence != occ:
                p_base = _base_nid(p_op)
                src = p_base if int(p_op.repeat_count) <= 1 else f"{p_base}#{int(p_op.repeat_count)}"
                if src in node_set:
                    explicit_preds.append(src)
        if rep == 1:
            nid = base_id
            nodes.append(nid)
            node_set.add(nid)
            for src in explicit_preds:
                edges.append((src, nid))
            if not explicit_preds and stream_key in last_on_stream and last_on_stream[stream_key] != nid:
                edges.append((last_on_stream[stream_key], nid))
            last_on_stream[stream_key] = nid
        else:
            chain_prev = last_on_stream.get(stream_key) if not explicit_preds else None
            for occ_idx in range(1, rep + 1):
                nid = f"{base_id}#{occ_idx}"
                nodes.append(nid)
                node_set.add(nid)
                if occ_idx == 1 and explicit_preds:
                    for src in explicit_preds:
                        edges.append((src, nid))
                elif chain_prev is not None and chain_prev != nid:
                    edges.append((chain_prev, nid))
                chain_prev = nid
            if chain_prev is not None:
                last_on_stream[stream_key] = chain_prev
    return tuple(nodes), tuple(edges)


def _extract_int_tuple(raw: _MatrixValue) -> tuple[int, ...] | None:
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and raw:
        vals: list[int] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                return None
            vals.append(max(0, int(round(item))))
        return tuple(vals)
    return None


def _resolve_op_link_tier(
    op: OperatorExportRow,
    op_spec: OpSpec | None,
    meta_dict: Mapping[str, _MatrixValue],
    nominal_spec: HardwareNominalSpec,
    *,
    group_ranks: tuple[int, ...],
    ranks_per_node: int,
    dies_per_pkg: int,
) -> str:
    raw_hint = str(
        meta_dict.get("link_tier")
        or meta_dict.get("channel")
        or meta_dict.get("route")
        or (op_spec.link_scope if op_spec is not None else "")
        or op.comm_domain_tag
        or ""
    ).strip().lower()
    peaks = nominal_spec.raw_link_peaks_bytes_per_s
    if raw_hint in peaks:
        return raw_hint
    if "inter_node" in raw_hint or "roce" in raw_hint:
        for cand in ("roce_inter_node", "d2d_inter_node"):
            if cand in peaks:
                return cand
    if "intra_pkg" in raw_hint or "sio" in raw_hint or "intra_package" in raw_hint:
        for cand in ("d2d_intra_pkg", "sio"):
            if cand in peaks:
                return cand
    if group_ranks:
        span_nodes = len({r // max(1, ranks_per_node) for r in group_ranks})
        span_pkgs = len({r // max(1, dies_per_pkg) for r in group_ranks})
        if span_nodes > 1:
            for cand in ("roce_inter_node", "d2d_inter_node"):
                if cand in peaks:
                    return cand
        if dies_per_pkg > 1 and span_pkgs == 1 and len(group_ranks) > 1:
            for cand in ("d2d_intra_pkg", "sio"):
                if cand in peaks:
                    return cand
        if span_nodes == 1 and "d2d_intra_node" in peaks:
            return "d2d_intra_node"
    if group_ranks:
        raise BenchTopologyError(
            f"collective_link_tier_unresolved:op={op.op_id}:ranks={list(group_ranks)}:hint={raw_hint!r}"
        )
    if "d2d_intra_node" in peaks:
        return "d2d_intra_node"
    return next(iter(peaks), "d2d_intra_node")


def _infer_collective_axis(op: OperatorExportRow, meta_dict: Mapping[str, _MatrixValue]) -> str:
    explicit = str(meta_dict.get("group_axis") or "").strip().lower()
    if explicit:
        return explicit
    domain = str(meta_dict.get("comm_domain") or meta_dict.get("collective_domain") or op.comm_domain_tag or "").lower()
    fam = str(op.family or "").lower()
    rec = str(op.recipe or "").lower()
    if "ep" in domain or fam in {"alltoall", "alltoallv", "mc2_protocol"} or "expert" in rec:
        return "ep"
    if "dcp" in domain or "dcp" in fam or "pcp" in domain or "pcp" in fam or domain == "cp":
        return "cp"
    if "pp" in domain or fam == "pp_p2p":
        return "pp"
    if "dp" in domain:
        return "dp"
    return "tp"


def _resolve_collective_participants(
    op: OperatorExportRow,
    meta_dict: Mapping[str, _MatrixValue],
    parallel: ParallelArmSpec | None = None,
    *,
    topology: MatrixTopology | None = None,
) -> tuple[int, ...]:
    """Resolve exact physical collective rank coset from metadata or ``Topology`` (never synthetic ``range``)."""
    del parallel
    raw_ranks = _extract_int_tuple(
        meta_dict.get("group_ranks")
        or meta_dict.get("participating_ranks")
        or meta_dict.get("ranks")
    )
    if raw_ranks:
        return raw_ranks
    if topology is not None:
        axis = _infer_collective_axis(op, meta_dict)
        occ = op.occurrence
        stage_idx = occ.stage
        replica_idx = int(occ.replica or 0)
        occ_rank = _nullable(occ.rank)
        phys_rank = (
            int(occ_rank)
            if occ_rank is not None
            else (
                _matrix_int(meta_dict["physical_rank"])
                if meta_dict.get("physical_rank") is not None
                else (_matrix_int(meta_dict["rank"]) if meta_dict.get("rank") is not None else None)
            )
        )
        if phys_rank is None:
            rep_ranks = tuple(int(r) for r in (topology.ranks(replica_idx, stage_idx) or ()))
            if rep_ranks:
                phys_rank = rep_ranks[0]
        topo_meta = {**meta_dict, "group_axis": axis}
        resolved = resolve_collective_group_ranks(topology, topo_meta, stage_idx, rank=phys_rank)
        if resolved:
            return tuple(int(r) for r in resolved)
    raise BenchTopologyError(f"collective_participants_unresolved:op={op.op_id}:family={op.family}")


def _lightning_indexer_shape_dict(
    dims: Sequence[int],
    meta_dict: Mapping[str, _MatrixValue],
    *,
    concurrency: int,
    q_len_step: int,
    local_kv: int,
    kv_block_size: int,
    model_spec: ModelSpec | None,
) -> dict[str, int]:
    """Emit structured lightning_indexer geometry (never flattening batch*kv_len into tokens)."""
    q_work = meta_dict.get("quant_indexer_work")
    b_work = meta_dict.get("lightning_indexer_work")
    work = q_work if isinstance(q_work, Mapping) else (b_work if isinstance(b_work, Mapping) else {})
    ntv = meta_dict.get("native_tensor_view")
    ntv_map = ntv if isinstance(ntv, Mapping) else {}
    q_sh = tuple(int(x) for x in _collection(ntv_map.get("query_shape") or ()) if isinstance(x, int))
    c_sh = tuple(int(x) for x in _collection(ntv_map.get("cache_head_shape") or ()) if isinstance(x, int))
    native_domain = work.get("native_domain")
    dom = native_domain if isinstance(native_domain, Mapping) else {}
    seq_part = work.get("sequence_partition") or ()
    lp0 = model_spec.layer_plans[0] if (model_spec is not None and model_spec.layer_plans) else None
    mla_cfg = _nullable(model_spec.mla) if model_spec is not None else None
    batch = len(_collection(seq_part)) if seq_part else _matrix_int(meta_dict.get("batch") or meta_dict.get("sequences") or concurrency or 1)
    q_len = (
        max((_matrix_int(q) for q, _ in _pairs(seq_part)), default=max(1, q_len_step))
        if seq_part else _matrix_int(meta_dict.get("q_len") or q_len_step or 1)
    )
    kv_len = (
        max((_matrix_int(q) + _matrix_int(c) for q, c in _pairs(seq_part)), default=max(1, local_kv))
        if seq_part else _matrix_int(meta_dict.get("kv_len") or local_kv or 1)
    )
    heads = _matrix_int(
        work.get("heads")
        or (q_sh[1] if len(q_sh) >= 2 else 0)
        or meta_dict.get("heads")
        or meta_dict.get("index_n_heads")
        or (lp0.index_n_heads if isinstance(lp0, _LegacyIndexerHeads) else 0)
        or (mla_cfg.index_n_heads if mla_cfg is not None else 0)
        or 1
    )
    kv_heads = _matrix_int(
        work.get("kv_heads")
        or (c_sh[0] if len(c_sh) >= 2 else 0)
        or meta_dict.get("kv_heads")
        or 1
    )
    head_dim = _matrix_int(
        work.get("head_dim")
        or dom.get("head_dim")
        or (q_sh[-1] if len(q_sh) >= MIN_Q_VIEW_RANK_3D else 0)
        or meta_dict.get("head_dim")
        or meta_dict.get("index_head_dim")
        or (lp0.index_head_dim if isinstance(lp0, _LegacyIndexerWidth) else 0)
        or (mla_cfg.index_head_dim if mla_cfg is not None else 0)
        or DEFAULT_LIGHTNING_INDEXER_HEAD_DIM
    )
    index_topk = _matrix_int(
        work.get("index_topk")
        or work.get("topk")
        or meta_dict.get("index_topk")
        or meta_dict.get("topk")
        or (lp0.index_topk if lp0 is not None else 0)
        or (mla_cfg.index_topk if mla_cfg is not None else 0)
        or (dims[-1] if len(dims) >= MIN_Q_VIEW_RANK_3D else DEFAULT_HISPARSE_TOPK_BUFFER)
    )
    explicit_blk = (
        work.get("key_block_size")
        or ntv_map.get("key_block_size")
        or meta_dict.get("kv_kernel_block_size")
        or meta_dict.get("kernel_block_size")
    )
    kv_kern_blk = _clamp_kv_kernel_block_size(
        "lightning_indexer",
        kv_block_size,
        int(explicit_blk) if isinstance(explicit_blk, int) and not isinstance(explicit_blk, bool) else None,
    )
    return {
        "batch": max(1, batch),
        "q_len": max(1, q_len),
        "kv_len": max(1, kv_len),
        "heads": max(1, heads),
        "kv_heads": max(1, kv_heads),
        "head_dim": max(1, head_dim),
        "index_topk": max(1, index_topk),
        "kv_kernel_block_size": kv_kern_blk,
    }


def _vocab_embedding_shape_dict(
    dims: Sequence[int],
    meta_dict: Mapping[str, _MatrixValue],
    *,
    concurrency: int,
    q_len_step: int,
    model_spec: ModelSpec | None,
) -> dict[str, int]:
    """Preserve 2D ``(tokens, width)`` + ``vocab_size`` for ``vocab_embedding`` (never flatten)."""
    hidden = _matrix_int(
        meta_dict.get("width")
        or meta_dict.get("hidden_size")
        or (model_spec.hidden_size if model_spec is not None else 0)
        or 0
    )
    vocab_sz = _matrix_int(
        meta_dict.get("vocab_size")
        or (model_spec.vocab_size if model_spec is not None else 0)
        or 1
    )
    if len(dims) >= 2:
        tok_cnt, emb_width = dims[0], dims[-1]
    elif len(dims) == 1 and hidden > 0 and dims[0] >= hidden and dims[0] % hidden == 0:
        tok_cnt, emb_width = dims[0] // hidden, hidden
    else:
        tok_cnt = max(1, concurrency * q_len_step)
        emb_width = hidden if hidden > 0 else (dims[0] if dims else 1)
    return {
        "tokens": max(1, tok_cnt),
        "width": max(1, emb_width),
        "vocab_size": max(1, vocab_sz),
    }


def _recurrent_shape_dict(
    dims: Sequence[int],
    builder: str,
    meta_dict: Mapping[str, _MatrixValue],
    *,
    concurrency: int,
    q_len_step: int,
) -> dict[str, int]:
    """Emit structured 3D/4D recurrent/GDN/KDA geometry preserving ``heads`` and state dims."""
    meta_heads = _matrix_int(meta_dict.get("heads") or 0)
    seg_len = _matrix_int(meta_dict.get("state_segment_length") or 0)
    is_o_token_first = builder == "chunk_gdn_fwd_o" and len(dims) >= MIN_Q_VIEW_RANK_4D
    is_batch_state_4d = (
        builder in {"chunk_gdn_fwd_prepare", "chunk_gdn_fwd_h", PCP_HUPDATE_BUILDER}
        and len(dims) >= MIN_Q_VIEW_RANK_4D
    )
    if is_o_token_first:
        batch = dims[0]
        tokens = dims[1]
        heads = meta_heads or dims[2]
        v_head_dim = dims[-1]
        head_dim = _matrix_int(meta_dict.get("head_dim_k") or meta_dict.get("head_dim") or v_head_dim)
    elif is_batch_state_4d:
        batch = dims[0]
        tokens = seg_len or max(1, concurrency * q_len_step)
        heads = meta_heads or dims[1]
        head_dim = _matrix_int(meta_dict.get("head_dim_k") or dims[2])
        v_head_dim = _matrix_int(meta_dict.get("head_dim_v") or dims[-1])
    elif len(dims) >= MIN_Q_VIEW_RANK_4D:
        batch = 0
        tokens = dims[0]
        heads = meta_heads or dims[1]
        head_dim = _matrix_int(meta_dict.get("head_dim_k") or dims[2])
        v_head_dim = _matrix_int(meta_dict.get("head_dim_v") or dims[-1])
    elif len(dims) == MIN_Q_VIEW_RANK_3D:
        batch = 0
        tokens = dims[0]
        heads = meta_heads or dims[1]
        head_dim = dims[2]
        v_head_dim = dims[2]
    else:
        batch = 0
        tokens = dims[0] if dims else max(1, concurrency * q_len_step)
        heads = meta_heads or 1
        head_dim = dims[-1] if len(dims) >= 2 else DEFAULT_HEAD_DIM
        v_head_dim = head_dim
    out: dict[str, int] = {
        "tokens": max(1, tokens),
        "heads": max(1, heads),
        "head_dim": max(1, head_dim),
        "v_head_dim": max(1, v_head_dim),
        "state_dim": max(1, head_dim),
        "width": max(1, v_head_dim),
    }
    if batch > 0:
        out["batch"] = batch
    key_heads = _matrix_int(meta_dict.get("key_heads") or 0)
    if key_heads > 0:
        out["key_heads"] = key_heads
    chunk_sz = _matrix_int(meta_dict.get("chunk") or meta_dict.get("chunk_size") or 0)
    if chunk_sz > 0:
        out["chunk_size"] = chunk_sz
    return out


def _structured_nd_shape_dict(
    dims: Sequence[int],
    builder: str,
    *,
    recipe: str = "",
    meta_dict: Mapping[str, _MatrixValue] | None = None,
    concurrency: int = 1,
    q_len_step: int = 1,
) -> dict[str, int]:
    """Preserve all 3D/4D+ axes (never silently flattening ``(T, H, ...)`` to ``{tokens, width}``)."""
    meta = meta_dict or {}
    if builder in _RECURRENT_4D_BUILDERS:
        return _recurrent_shape_dict(
            dims, builder, meta, concurrency=concurrency, q_len_step=q_len_step,
        )
    if builder == "kda_triangular_solve" and len(dims) >= MIN_Q_VIEW_RANK_4D:
        return {
            "tokens": max(1, dims[0] * dims[2]),
            "chunks": dims[0],
            "heads": dims[1],
            "chunk_size": dims[2],
            "head_dim": dims[2],
            "width": dims[-1],
        }
    if builder in {"ssm_state_gather", "ssm_state_scatter"} and len(dims) >= MIN_Q_VIEW_RANK_4D:
        if "state_layout" in meta or recipe in {"gather_recurrent_state", "scatter_recurrent_state"}:
            return {
                "tokens": dims[0],
                "heads": dims[1],
                "head_dim": dims[2],
                "v_head_dim": dims[-1],
                "state_dim": dims[2],
                "width": dims[-1],
            }
        return {
            "tokens": dims[0],
            "layers": dims[1],
            "heads": dims[2],
            "width": dims[-1],
        }
    if builder == "moe_token_unpermute" and len(dims) >= MIN_Q_VIEW_RANK_3D:
        return {"tokens": dims[0], "top_k": dims[1], "width": dims[2]}
    if builder == "indexer_topk" and len(dims) >= MIN_Q_VIEW_RANK_3D:
        out = {"tokens": dims[0], "heads": dims[1], "top_k": dims[2], "width": dims[2]}
        cand_w = _matrix_int(_field(meta, "sort_row_width") or 0)
        if cand_w > 0:
            out["candidates"] = cand_w
        return out
    if builder in {"rotary_embedding", "split_qkv_rmsnorm_rope"} and len(dims) >= MIN_Q_VIEW_RANK_3D:
        out = {"tokens": dims[0], "heads": dims[1], "head_dim": dims[2], "width": dims[2]}
        r_dim = _matrix_int(_field(meta, "rotary_dim") or 0)
        if r_dim > 0:
            out["rotary_dim"] = r_dim
        return out
    if len(dims) == MIN_Q_VIEW_RANK_3D:
        return {"tokens": dims[0], "heads": dims[1], "head_dim": dims[2], "width": dims[2]}
    if len(dims) == MIN_Q_VIEW_RANK_4D:
        if dims[0] == 1 and (builder == "l2_norm" or any(tok in recipe for tok in _TOKEN_FIRST_4D_RECIPES)):
            return {"batch": dims[0], "tokens": dims[1], "heads": dims[2], "head_dim": dims[-1], "width": dims[-1]}
        if dims[0] == 1 and any(tok in recipe for tok in _HEAD_FIRST_4D_RECIPES):
            return {"batch": dims[0], "heads": dims[1], "tokens": dims[2], "head_dim": dims[-1], "width": dims[-1]}
        return {
            "tokens": dims[0],
            "heads": dims[1],
            "head_dim": dims[2],
            "v_head_dim": dims[-1],
            "width": dims[-1],
        }
    if len(dims) > MIN_Q_VIEW_RANK_4D:
        return {
            "tokens": dims[0],
            "heads": dims[1],
            "mid_dims": math.prod(dims[2:-1]),
            "width": dims[-1],
        }
    if len(dims) == 2:
        return {"tokens": dims[0], "width": dims[-1]}
    if dims:
        return {"tokens": dims[0], "width": 1}
    return {"tokens": max(1, concurrency * q_len_step), "width": 1}


def _op_shape_dict(
    op: OperatorExportRow,
    builder: str,
    *,
    seq_len: int,
    concurrency: int,
    parallel: ParallelArmSpec,
    phase: PhaseKind,
    q_len_step: int,
    meta_dict: Mapping[str, _MatrixValue],
    model_spec: ModelSpec,
    group_ranks: tuple[int, ...],
    kv_block_size: int = DEFAULT_CACHE_BLOCK_SIZE,
    precision_abi: TensorPrecisionABI | None = None,
) -> dict[str, int]:
    dims = [int(d) for d in (op.shape or ()) if isinstance(d, int) and d > 0]
    if builder in {"matmul", "quant_matmul", "all_gather_matmul", "matmul_reduce_scatter"}:
        if len(dims) >= MIN_Q_VIEW_RANK_3D:
            return {"m": dims[0], "n": dims[1], "k": _resolve_effective_k(dims[2], meta_dict, precision_abi)}
        if len(dims) == 2:
            return {"m": dims[0], "n": dims[1], "k": _resolve_effective_k(dims[1], meta_dict, precision_abi)}
        raw_k = dims[0] if dims else 1
        return {
            "m": max(1, concurrency * q_len_step),
            "n": dims[0] if dims else 1,
            "k": _resolve_effective_k(raw_k, meta_dict, precision_abi),
        }
    if builder in {"grouped_matmul", "grouped_matmul_swiglu_quant"}:
        exp_counts = _extract_int_tuple(
            meta_dict.get("per_expert_token_counts")
            or meta_dict.get("expert_token_counts")
            or meta_dict.get("routing_counts")
        )
        local_e = (
            len(exp_counts) if exp_counts
            else _matrix_int(meta_dict.get("local_experts") or 0)
            or (dims[3] if len(dims) > MIN_Q_VIEW_RANK_3D else max(1, int((model_spec.num_experts if model_spec is not None else 1) or 1) // max(1, parallel.ep)))
        )
        raw_k = dims[2] if len(dims) > 2 else 1
        return {
            "m": dims[0] if dims else max(1, concurrency * q_len_step),
            "n": dims[1] if len(dims) > 1 else 1,
            "k": _resolve_effective_k(raw_k, meta_dict, precision_abi),
            "e": max(1, local_e),
        }
    if builder in _LIGHTNING_INDEXER_BUILDERS:
        local_kv = max(1, seq_len // max(1, parallel.dcp * parallel.pcp))
        return _lightning_indexer_shape_dict(
            dims, meta_dict,
            concurrency=concurrency, q_len_step=q_len_step,
            local_kv=local_kv, kv_block_size=kv_block_size, model_spec=model_spec,
        )
    if builder in {
        "absorbed_mla", "fused_infer_attention", "incre_flash_attention",
        "fusion_attention", "sparse_flash_attention", "mixed_quant_sparse_mla", "block_sparse_attention_c8",
    }:
        local_kv = max(1, seq_len // max(1, parallel.dcp * parallel.pcp))
        if any(meta_dict.get(key) for key in _STRUCTURED_ATTN_GEOMETRY_KEYS):
            return attention_shape_dims(meta_dict, dims, sequences=concurrency, kv_length=local_kv, phase=phase)
        lp0 = model_spec.layer_plans[0] if model_spec.layer_plans else None
        q_len = max(1, int(q_len_step))
        heads = _matrix_int(
            meta_dict.get("heads")
            or (dims[2] if len(dims) >= MIN_Q_VIEW_RANK_4D else (dims[1] if len(dims) >= 2 else max(1, int((lp0.num_heads if lp0 is not None else 1) or 1) // max(1, parallel.tp))))
        )
        raw_kv_h = int((lp0.num_kv_heads if lp0 is not None else 1) or 1)
        kv_h = _matrix_int(
            meta_dict.get("kv_heads")
            or meta_dict.get("key_heads")
            or (1 if str(lp0.attention if lp0 is not None else "") == "mla" else max(1, raw_kv_h // min(max(1, parallel.tp), max(1, raw_kv_h))))
        )
        h_dim = _matrix_int(meta_dict.get("head_dim") or (dims[-1] if dims else int((lp0.head_dim if lp0 is not None else DEFAULT_HEAD_DIM) or DEFAULT_HEAD_DIM)))
        kv_actual = _matrix_int(meta_dict.get("kv_len") or (dims[1] if len(dims) >= MIN_Q_VIEW_RANK_4D else local_kv))
        return {
            "tokens": dims[0] if dims else max(1, concurrency * q_len),
            "sequences": max(1, concurrency),
            "q_len": q_len,
            "kv_len": max(1, kv_actual),
            "heads": max(1, heads),
            "kv_heads": max(1, kv_h),
            "head_dim": max(1, h_dim),
            "is_prefill": 1 if phase == "prefill" else 0,
        }
    if builder == "vocab_embedding":
        return _vocab_embedding_shape_dict(
            dims, meta_dict, concurrency=concurrency, q_len_step=q_len_step, model_spec=model_spec,
        )
    if builder in COLLECTIVE_BUILDERS:
        return {"bytes": max(1, int(round(op.link_bytes))), "group_size": max(1, len(group_ranks))}
    return _structured_nd_shape_dict(
        dims,
        builder,
        recipe=str(op.recipe or ""),
        meta_dict=meta_dict,
        concurrency=concurrency,
        q_len_step=q_len_step,
    )


def _resolve_op_port_abi(
    op: OperatorExportRow,
    builder: str,
    shape_dict: Mapping[str, int],
    ck: CanonicalKernelKey,
    precision_abi: TensorPrecisionABI | None,
) -> tuple[str, str, str, str, str, str]:
    """Emit per-port CANN msprof Input/Output Shapes, Data Types, and Formats."""
    in_dt = ck.dtypes.get("input", "bf16")
    out_dt = ck.dtypes.get("output", in_dt)
    in_fm = ck.layouts.get("input", "ND")
    out_fm = ck.layouts.get("output", in_fm)
    if builder in {"matmul", "quant_matmul", "all_gather_matmul", "matmul_reduce_scatter"}:
        m, n, k = int(shape_dict.get("m", 1)), int(shape_dict.get("n", 1)), int(shape_dict.get("k", 1))
        in_shapes: list[tuple[int, ...]] = [(m, k), (k, n)]
        in_dts: list[str] = [in_dt, ck.dtypes.get("weight", in_dt)]
        in_fms: list[str] = [in_fm, ck.layouts.get("weight", "ND")]
        w_sc_sh, a_sc_sh = _resolve_gemm_scale_shapes(
            m=m, n=n, k=k, e=None, precision_abi=precision_abi, dtypes=ck.dtypes,
        )
        if w_sc_sh is not None:
            in_shapes.append(w_sc_sh)
            in_dts.append(ck.dtypes["weight_scale"])
            in_fms.append("ND")
        if a_sc_sh is not None:
            in_shapes.append(a_sc_sh)
            in_dts.append(ck.dtypes["act_scale"])
            in_fms.append("ND")
        return (*_format_tensor_triplet(in_shapes, in_dts, in_fms), *_format_tensor_triplet(((m, n),), (out_dt,), (out_fm,)))
    if builder in {"grouped_matmul", "grouped_matmul_swiglu_quant"}:
        m, n, k, e = int(shape_dict.get("m", 1)), int(shape_dict.get("n", 1)), int(shape_dict.get("k", 1)), int(shape_dict.get("e", 1))
        in_shapes = [(m, k), (e, k, n), (e,)]
        in_dts = [in_dt, ck.dtypes.get("weight", in_dt), "int64"]
        in_fms = [in_fm, ck.layouts.get("weight", "FRACTAL_NZ"), "ND"]
        w_sc_sh, a_sc_sh = _resolve_gemm_scale_shapes(
            m=m, n=n, k=k, e=e, precision_abi=precision_abi, dtypes=ck.dtypes,
        )
        if w_sc_sh is not None:
            in_shapes.append(w_sc_sh)
            in_dts.append(ck.dtypes["weight_scale"])
            in_fms.append("ND")
        if a_sc_sh is not None:
            in_shapes.append(a_sc_sh)
            in_dts.append(ck.dtypes["act_scale"])
            in_fms.append("ND")
        return (*_format_tensor_triplet(in_shapes, in_dts, in_fms), *_format_tensor_triplet(((m, n),), (out_dt,), (out_fm,)))
    if builder in _LIGHTNING_INDEXER_BUILDERS:
        tok = max(1, int(shape_dict.get("batch", 1)) * int(shape_dict.get("q_len", 1)))
        kv_l = int(shape_dict.get("kv_len", 1))
        h = int(shape_dict.get("heads", 1))
        kvh = int(shape_dict.get("kv_heads", 1))
        hd = int(shape_dict.get("head_dim", DEFAULT_LIGHTNING_INDEXER_HEAD_DIM))
        topk = int(shape_dict.get("index_topk", DEFAULT_HISPARSE_TOPK_BUFFER))
        c_dt, c_fm = ck.dtypes.get("cache", in_dt), ck.layouts.get("cache", "PA_BSND")
        return (
            *_format_tensor_triplet(((tok, h, hd), (kv_l, kvh, hd)), (in_dt, c_dt), (in_fm, c_fm)),
            *_format_tensor_triplet(((tok, kvh, topk),), ("int32",), ("ND",)),
        )
    if builder == "vocab_embedding":
        tok = max(1, int(shape_dict.get("tokens", 1)))
        width = max(1, int(shape_dict.get("width", 1)))
        vocab = max(1, int(shape_dict.get("vocab_size", 1)))
        return (
            *_format_tensor_triplet(((tok,), (vocab, width)), ("int64", in_dt), ("ND", in_fm)),
            *_format_tensor_triplet(((tok, width),), (out_dt,), (out_fm,)),
        )
    if "kv_len" in shape_dict and "heads" in shape_dict:
        tok = int(shape_dict.get("tokens", max(1, int(shape_dict.get("batch", 1)) * int(shape_dict.get("q_len", 1)))))
        kv_l, h, kvh, hd = (
            int(shape_dict["kv_len"]),
            int(shape_dict["heads"]),
            int(shape_dict.get("kv_heads", 1)),
            int(shape_dict.get("head_dim", DEFAULT_HEAD_DIM)),
        )
        c_dt, c_fm = ck.dtypes.get("cache", in_dt), ck.layouts.get("cache", "PA_BSND")
        if builder == "absorbed_mla":
            qr_dt = ck.dtypes.get("query_rope", in_dt)
            kr_dt = ck.dtypes.get("key_rope", c_dt)
            return (
                *_format_tensor_triplet(
                    ((tok, h, hd), (tok, h, MLA_ROPE_DIM), (kv_l, kvh, hd), (kv_l, kvh, MLA_ROPE_DIM)),
                    (in_dt, qr_dt, c_dt, kr_dt),
                    (in_fm, in_fm, c_fm, c_fm),
                ),
                *_format_tensor_triplet(((tok, h, hd),), (out_dt,), (out_fm,)),
            )
        return (
            *_format_tensor_triplet(((tok, h, hd), (kv_l, kvh, hd), (kv_l, kvh, hd)), (in_dt, c_dt, c_dt), (in_fm, c_fm, c_fm)),
            *_format_tensor_triplet(((tok, h, hd),), (out_dt,), (out_fm,)),
        )
    dims = tuple(int(d) for d in (op.shape or ()) if isinstance(d, int) and d > 0)
    if "state" in ck.dtypes and builder in _RECURRENT_4D_BUILDERS:
        st_dt = ck.dtypes["state"]
        st_fm = ck.layouts.get("state", "ND")
        h_cnt = int(shape_dict.get("heads", 1))
        k_dim = int(shape_dict.get("state_dim", shape_dict.get("head_dim", DEFAULT_HEAD_DIM)))
        v_dim = int(shape_dict.get("v_head_dim", shape_dict.get("width", DEFAULT_HEAD_DIM)))
        batch_sz = max(1, int(shape_dict.get("batch", shape_dict.get("tokens", 1))))
        st_shape = (batch_sz, h_cnt, k_dim, v_dim)
        in_shapes_r = (dims, st_shape) if dims else (st_shape,)
        in_dts_r = (in_dt, st_dt) if dims else (st_dt,)
        in_fms_r = (in_fm, st_fm) if dims else (st_fm,)
        out_shapes_r = (dims, st_shape) if dims else (st_shape,)
        out_dts_r = (out_dt, st_dt) if dims else (st_dt,)
        out_fms_r = (out_fm, st_fm) if dims else (st_fm,)
        return (
            *_format_tensor_triplet(in_shapes_r, in_dts_r, in_fms_r),
            *_format_tensor_triplet(out_shapes_r, out_dts_r, out_fms_r),
        )
    return (
        *_format_tensor_triplet((dims,) if dims else (), (in_dt,), (in_fm,)),
        *_format_tensor_triplet((dims,) if dims else (), (out_dt,), (out_fm,)),
    )


_EXECUTABLE_BINDING_BACKENDS = MappingProxyType({
    "CANN": CANN_API_BACKEND, "HCCL/MC2": "hccl_mc2", "Triton": "triton",
    "Catlass": "catlass", "PyTorch-NPU": "torch_npu",
})


def _evaluated_matrix_abi(
    op: OperatorExportRow, metadata: Mapping[str, _MatrixValue], soc_arch: str, arch_family: str,
) -> tuple[str, str] | None:
    verdict = _field(metadata, "abi_verdict")
    if verdict is not None:
        if (
            isinstance(verdict, AbiSupportVerdict)
            and verdict.status in {"admitted_shipping", "admitted_proposed_pr"}
            and verdict.device_arch == soc_arch
        ):
            return _executable_matrix_symbol(verdict.symbol_or_kernel, verdict.backend_kind)
        return None
    binding = _nullable(op.kernel_binding)
    if not isinstance(binding, KernelBinding) or binding.readiness not in {"shipping", "proposed_pr"}:
        return None
    if binding.arch_family.casefold() != arch_family.casefold():
        return None
    backend = _EXECUTABLE_BINDING_BACKENDS.get(binding.backend)
    op_spec = _nullable(op.op_spec)
    if backend is None or (
        not binding.source_ref.present and (op_spec is None or _nullable(op_spec.kernel_binding) != binding)
    ):
        return None
    return _executable_matrix_symbol(binding.kernel_id, backend)


def _executable_matrix_symbol(symbol: str, backend: str) -> tuple[str, str] | None:
    if not _is_bound_abi_symbol(symbol):
        return None
    return assert_non_composite_implementation_id(symbol), backend


def _realized_capture_mode(
    op: OperatorExportRow, metadata: Mapping[str, _MatrixValue], configured_mode: str,
) -> CaptureMode | None:
    captured = _field(metadata, "graph_captured")
    if captured is True:
        return "aclgraph"
    if captured is False:
        return "eager"
    # The eager frontend leaves evaluated OpSpecs unannotated when capture is disabled.
    if "graph_captured" not in metadata and op.op_spec.present and configured_mode == "none":
        return "eager"
    return None


def _extract_bundle_rows(
    bundle: ExportBundle,
    *,
    parsed_case: Case,
    topology: MatrixTopology,
    step_req: StepRequest,
    cell_id: str,
    model_id: str,
    sku: str,
    nominal_spec: HardwareNominalSpec,
    phase: PhaseKind,
    seq_len: int,
    cliff_kind: CliffKind,
    concurrency: int,
    arm: ParallelArmSpec,
    arm_display_id: str,
    stage: str,
    kv_block_size: int,
) -> tuple[list[OperatorMatrixRow], dict[str, list[ReverseIndexEntry]], dict[str, CanonicalKernelKey], StepSummary]:
    """[Cohesive-Pipeline] Project single-spine ``ExportBundle`` + lowered ``OpSpec`` rows into nominal Roofline rows."""
    kpis = require_step_kpis(bundle)
    step_span_us = ns_to_us_exact(kpis.step_span_ns)
    num_dies = max(1, int(arm.num_devices.value_or(arm.dp * arm.tp * arm.pp * arm.pcp)))
    ranks_per_node = max(1, int(parsed_case.machine.ranks_per_node or num_dies))
    dies_per_pkg = max(1, int(parsed_case.machine.dies_per_package or 1))
    arch_family = resolve_arch_family_tag(parsed_case)
    arch_by_id = {a.archetype_id: a for a in (bundle.archetypes or ())}

    rows: list[OperatorMatrixRow] = []
    rev_entries: dict[str, list[ReverseIndexEntry]] = defaultdict(list)
    key_by_cid: dict[str, CanonicalKernelKey] = {}
    total_hbm_rw_pipeline = 0
    flops_by_dtype: dict[str, int] = defaultdict(int)
    link_by_tier: dict[str, int] = defaultdict(int)
    onboarding: dict[tuple[str, str, str], dict[str, _MatrixValue]] = {}
    operator_coverage: list[MatrixOperatorCoverage] = []

    for op in bundle.operators:
        fam = str(op.family or "elementwise")
        rec = str(op.recipe or fam)
        if fam in CONTROL_FAMILIES:
            continue
        op_spec = _nullable(op.op_spec)
        meta_dict: dict[str, _MatrixValue] = {**operator_contract_wire(op_spec)}
        prec_abi = _nullable(op.precision_abi)
        if prec_abi is None and op_spec is not None:
            prec_abi = _nullable(op_spec.precision_abi)
        if prec_abi is not None:
            for abi_attr, val in (
                ("linear_method", prec_abi.linear_method),
                ("weight_dtype", prec_abi.weight_dtype),
                ("activation_quant_mode", prec_abi.activation_quant_mode),
                ("weight_scale_dtype", prec_abi.weight_scale_dtype),
                ("act_scale_dtype", prec_abi.act_scale_dtype),
                ("weight_block", prec_abi.weight_block),
            ):
                if val and abi_attr not in meta_dict:
                    meta_dict[abi_attr] = val
        raw_cube_dt = str((prec_abi.compute_dtype if prec_abi is not None else "") or op.dtype)
        flops_i = max(0, int(round(float(op.flops))))
        cube_dtype = _clean_cube_dtype(raw_cube_dt, nominal_spec, has_cube_work=op.flops > 0)
        rep = max(1, int(op.repeat_count or 1))
        total_hbm_rw_pipeline += int(round(op.hbm_total_bytes)) * rep
        if flops_i > 0:
            flops_by_dtype[cube_dtype] += flops_i * rep
        link_i = max(0, int(round(float(op.link_bytes))))
        hint: Mapping[str, _MatrixValue] = {}
        try:
            abi = _evaluated_matrix_abi(op, meta_dict, nominal_spec.soc_arch, arch_family)
        except ValueError as exc:
            abi = None
            hint = {"detail": str(exc)}
        capture_mode = _realized_capture_mode(op, meta_dict, bundle.graph_capture_mode)
        dtype_candidates = (
            cube_dtype, (prec_abi.weight_dtype if prec_abi is not None else ""),
            (prec_abi.output_dtype if prec_abi is not None else "") if fam in {"add_rmsnorm_quant", "rmsnorm_quant"} else "",
            meta_dict.get("output_format") if fam in {"add_rmsnorm_quant", "rmsnorm_quant"} else "",
        )
        builder_dtypes = tuple(_unique_strings(str(dtype) for dtype in dtype_candidates if dtype))
        builder = ""
        if abi is None:
            reason = "unverified_executable_abi"
        elif capture_mode is None:
            reason = "unpairable_capture_mode"
        else:
            try:
                builder, _ = resolve_builder_strict(
                    fam, rec, abi[0], builder_dtypes, meta_dict,
                    model_id=model_id, layer_idx=int(op.layer.value_or(-1)),
                    local_shape=op.shape, phase=str((op_spec.phase if op_spec is not None else "") or phase),
                )
            except UnmodeledCapabilityError as exc:
                reason = "unmodeled_bench_operator"
                hint = exc.onboarding_hint
        group_ranks = (
            _resolve_collective_participants(op, meta_dict, arm, topology=topology)
            if builder in COLLECTIVE_BUILDERS else ()
        )
        op_link_tier = _resolve_op_link_tier(
            op, op_spec, meta_dict, nominal_spec,
            group_ranks=group_ranks, ranks_per_node=ranks_per_node, dies_per_pkg=dies_per_pkg,
        )
        if link_i > 0:
            link_by_tier[op_link_tier] += link_i * rep
        if not builder:
            operator_coverage.append(MatrixOperatorCoverage(
                cell_id=cell_id, op_id=op.op_id, family=fam, recipe=rec,
                occurrence_count=rep, duration_us=op.dur_us, reason=reason,
            ))
            diagnostic = onboarding.setdefault((fam, rec, reason), {
                "schema": ONBOARDING_HINT_SCHEMA, "cell_id": cell_id, "model_id": model_id,
                "sku": sku, "phase": phase, "op_id": op.op_id, "family": fam, "recipe": rec,
                "local_shape": list(op.shape), "reason": reason, "occurrences": 0,
                "implementation": abi[0] if abi is not None else op.implementation,
                **hint,
            })
            diagnostic["occurrences"] = _matrix_int(diagnostic["occurrences"]) + rep
            continue
        assert abi is not None and capture_mode is not None
        upstream_abi, abi_backend = abi
        bound_kv_blk = _matrix_int(meta_dict.get("kv_block_size") or meta_dict.get("cache_block_size") or kv_block_size)
        raw_kern_blk = meta_dict.get("kv_kernel_block_size") or meta_dict.get("kernel_block_size") or meta_dict.get("key_block_size")
        bound_kv_kern_blk = (
            int(raw_kern_blk)
            if isinstance(raw_kern_blk, int) and not isinstance(raw_kern_blk, bool) and raw_kern_blk > 0
            else None
        )
        shape_dict = _op_shape_dict(
            op, builder, seq_len=seq_len, concurrency=concurrency, parallel=arm, phase=phase,
            q_len_step=int(step_req.tokens), meta_dict=meta_dict, model_spec=parsed_case.model,
            group_ranks=group_ranks, kv_block_size=bound_kv_blk, precision_abi=prec_abi,
        )
        per_exp = _extract_int_tuple(
            meta_dict.get("per_expert_token_counts") or meta_dict.get("expert_token_counts") or meta_dict.get("routing_counts")
        )
        per_rk = _extract_int_tuple(meta_dict.get("per_rank_token_counts") or meta_dict.get("rank_token_counts"))
        split_sz = _extract_int_tuple(meta_dict.get("split_sizes") or meta_dict.get("send_split_sizes"))
        explicit_coll_algo = str(meta_dict.get("collective_algorithm") or meta_dict.get("algorithm") or "").strip().lower() or None
        bound_cache_dt = str(meta_dict.get("cache_dtype") or _runtime_cache_dtype(parsed_case.runtime) or "").strip()
        bound_cache_layout = str(meta_dict.get("cache_layout") or "").strip()
        bound_state_dt = _resolve_op_state_dtype(op, builder, meta_dict, parsed_case.model)
        ck = build_canonical_kernel_key(
            op, sku=sku, soc_arch=nominal_spec.soc_arch, builder=builder, upstream_abi=upstream_abi,
            abi_backend=abi_backend, phase=phase, seq_len=seq_len, concurrency=concurrency,
            capture_mode=capture_mode, parallel=arm, kv_block_size=bound_kv_blk,
            shape_dict=shape_dict, cube_dtype=cube_dtype, link_tier=op_link_tier,
            per_expert_token_counts=per_exp, per_rank_token_counts=per_rk,
            group_ranks=group_ranks or None, precision_abi=prec_abi,
            cache_dtype=bound_cache_dt, cache_layout=bound_cache_layout,
            kv_kernel_block_size=bound_kv_kern_blk,
            collective_algorithm=explicit_coll_algo,
            split_sizes=split_sz,
            state_dtype=bound_state_dt,
        )
        cid = ck.case_id()
        key_by_cid[cid] = ck

        hbm_rd = max(0, int(round(float(op.hbm_read_bytes))))
        hbm_wr = max(0, int(round(float(op.hbm_write_bytes))))
        hbm_total = int(round(op.hbm_total_bytes))
        vec_i = max(0, int(round(float(op.vector_ops))))
        telemetry = op.microarch.value if op.microarch.present else None
        if not isinstance(telemetry, KernelMicroarchTelemetry):
            raise ExportContractError(f"MATRIX_OPERATOR_MICROARCH_REQUIRED:{op.op_id}")
        per_call_us = op.dur_us
        exposed_us = ns_to_us_exact(op.exposed_ns)
        share_pct = (exposed_us / step_span_us) * PCT_SCALE if step_span_us else 0.0
        mfu = _sealed_metric(op.mfu_pct, "mfu_pct", applicable=bool(flops_i))
        accel_core = _msprof_accelerator_core(op, builder)
        vec_mfu = (
            Metric.present(_sealed_metric(op.vec_mfu_pct, "vec_mfu_pct", applicable=True))
            if vec_i or accel_core == "AI_VECTOR_CORE" else Metric.not_applicable()
        )
        mbu_rw = _sealed_metric(op.mbu_pct, "mbu_pct", applicable=bool(hbm_total))
        mbu_rd = _sealed_metric(op.read_mbu_pct, "read_mbu_pct", applicable=bool(hbm_rd))
        link_bu = _sealed_metric(op.link_util_pct, "link_util_pct", applicable=bool(link_i))
        bound_type, bottleneck_res = _MATRIX_BOUNDS[op.dominant_bound]
        formula_sym, formula_terms = build_operator_formula(
            op, builder, shape_dict=shape_dict, cube_dtype=cube_dtype, seq_len=seq_len, concurrency=concurrency,
        )
        if hbm_total != hbm_rd + hbm_wr:
            formula_terms = {**formula_terms, MATRIX_HBM_TOTAL_TERM: hbm_total}
        in_sh, in_dt, in_fm, out_sh, out_dt, out_fm = _resolve_op_port_abi(op, builder, shape_dict, ck, prec_abi)
        native_layer = max(0, int(op.layer.value_or(0)))
        model_scope: ModelScopeKind = "draft" if str(op.model_scope or "").lower() == "draft" else "target"
        occ_rank = op.occurrence.rank.value_or(0) if op.occurrence is not None else 0
        clean_op_name = str(op.logical_role or op.op_id or fam).replace("Stage ", "Step ")
        l_star_us = max(0.0, float(op.l_star_lean_us))

        row = EvaluatedOperatorMatrixRow.create(
            cell_id=cell_id,
            model_id=model_id,
            sku=sku,
            soc_arch=nominal_spec.soc_arch,
            phase=phase,
            seq_len=seq_len,
            seq_point_kind=cliff_kind,
            concurrency=concurrency,
            parallel_arm=arm_display_id,
            layer_archetype_id=str(op.archetype_id or "body"),
            native_layer=native_layer,
            model_scope=model_scope,
            replica=int(op.occurrence.replica) if op.occurrence is not None else 0,
            rank=Slot.of(occ_rank),
            op_id=str(op.op_id),
            occurrence_count=rep,
            family=fam,
            recipe=rec,
            abi_backend=abi_backend,
            upstream_abi=upstream_abi,
            bench_builder=builder,
            bench_case_id=cid,
            capture_mode=capture_mode,
            formula_symbolic=formula_sym,
            formula_terms=formula_terms,
            nominal_theo_us=round(telemetry.roofline_ceiling_us, ROUND_US_DIGITS),
            per_call_stage0_us=round(per_call_us, ROUND_US_DIGITS),
            model_exposed_stage0_us=round(exposed_us, ROUND_US_DIGITS),
            step_share_pct=round(share_pct, ROUND_PCT_DIGITS),
            l_star_us=round(l_star_us, ROUND_US_DIGITS),
            hbm_read_bytes=hbm_rd,
            hbm_write_bytes=hbm_wr,
            sim_mfu_pct=round(mfu, ROUND_PCT_DIGITS),
            sim_mbu_rw_pct=round(mbu_rw, ROUND_PCT_DIGITS),
            sim_mbu_read_pct=round(mbu_rd, ROUND_PCT_DIGITS),
            sim_link_bu_pct=round(link_bu, ROUND_PCT_DIGITS),
            sim_vec_mfu_pct=vec_mfu,
            achieved_bw_gbps=(
                Metric.present(telemetry.achieved_bw_gbps)
                if (link_i or hbm_total) and per_call_us > 0 else Metric.not_applicable()
            ),
            op_name=clean_op_name,
            op_type=fam,
            kernel_name=upstream_abi,
            accelerator_core=accel_core,
            block_dim=telemetry.block_dim,
            mix_block_dim=telemetry.mix_block_dim,
            stream_id=max(0, int(op.stream_index or 0)),
            input_shapes=in_sh,
            input_data_types=in_dt,
            input_formats=in_fm,
            output_shapes=out_sh,
            output_data_types=out_dt,
            output_formats=out_fm,
            arithmetic_intensity=round(telemetry.arithmetic_intensity, ROUND_PCT_DIGITS),
            bound_type=bound_type,
            cube_flops=flops_i,
            cube_dtype=cube_dtype,
            vector_ops=vec_i,
            l2_bytes=telemetry.l2_traffic_bytes,
            ub_bytes=next((entry.bytes for entry in reversed(telemetry.sram_high_water_bytes) if entry.buffer.value == "UB"), 0),
            link_bytes=link_i,
            link_tier=op_link_tier,
            bottleneck_resource=bottleneck_res,
            tensor_shapes=shape_dict,
            strides=ck.strides,
            dtypes=ck.dtypes,
            layouts=ck.layouts,
            stage=stage,
            clock_operator="elapsed_span",
            normalized_clock_mhz=Metric.present(nominal_spec.nominal_clock_mhz),
            participating_ranks=tuple(ck.ordered_rank_placement.value_or((occ_rank,))),
            timed_nodes=("n0",),
        )
        rows.append(row)
        arch = arch_by_id.get(str(op.archetype_id))
        expanded_layers = (
            tuple(int(li) for li in arch.layer_indices)
            if (arch is not None and arch.layer_indices and rep == len(arch.layer_indices))
            else ()
        )
        if expanded_layers:
            per_layer_share = round(row.step_share_pct / float(len(expanded_layers)), ROUND_PCT_DIGITS)
            for li in expanded_layers:
                rev_entries[cid].append(ReverseIndexEntry.create(
                    cell_id=cell_id, stage=stage, scope=model_scope, native_layer=li,
                    replica=row.replica, rank=Slot.of(occ_rank), op_id=row.op_id, model_id=model_id,
                    sku=sku, phase=phase, seq_len=seq_len, concurrency=concurrency,
                    parallel_arm=arm_display_id, layer_archetype_id=row.layer_archetype_id,
                    occurrence_count=1, model_step_share_pct=per_layer_share,
                ))
        else:
            rev_entries[cid].append(ReverseIndexEntry.create(
                cell_id=cell_id, stage=stage, scope=model_scope, native_layer=native_layer,
                replica=row.replica, rank=Slot.of(occ_rank), op_id=row.op_id, model_id=model_id,
                sku=sku, phase=phase, seq_len=seq_len, concurrency=concurrency,
                parallel_arm=arm_display_id, layer_archetype_id=row.layer_archetype_id,
                occurrence_count=rep, model_step_share_pct=row.step_share_pct,
            ))
    for diagnostic in onboarding.values():
        _LOGGER.warning("%s", json.dumps(diagnostic, sort_keys=True))

    step_summary = _build_step_summary(
        kpis=kpis,
        operator_coverage=tuple(operator_coverage),
        cell_id=cell_id,
        model_id=model_id,
        sku=sku,
        nominal_spec=nominal_spec,
        phase=phase,
        seq_len=seq_len,
        concurrency=concurrency,
        arm=arm,
        arm_display_id=arm_display_id,
        num_dies=num_dies,
        total_hbm_rw_pipeline=total_hbm_rw_pipeline,
        flops_by_dtype=flops_by_dtype,
        link_by_tier=link_by_tier,
    )
    return rows, rev_entries, key_by_cid, step_summary


def _sealed_metric(metric: Metric[float], name: str, *, applicable: bool = True) -> float:
    value = metric.value if metric.status == "present" else None
    if value is None and not applicable:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ExportContractError(f"MATRIX_SEALED_METRIC_REQUIRED:{name}")
    return value


def _build_step_summary(
    *,
    kpis: StepKpiReceipt,
    operator_coverage: tuple[MatrixOperatorCoverage, ...],
    cell_id: str,
    model_id: str,
    sku: str,
    nominal_spec: HardwareNominalSpec,
    phase: PhaseKind,
    seq_len: int,
    concurrency: int,
    arm: ParallelArmSpec,
    arm_display_id: str,
    num_dies: int,
    total_hbm_rw_pipeline: int,
    flops_by_dtype: Mapping[str, int],
    link_by_tier: Mapping[str, int],
) -> StepSummary:
    # Pipeline operators span all arm.pp stages; replicate across stage_replicas = num_dies // arm.pp (zero PP double-count!).
    stage_replicas = max(1, int(num_dies) // max(1, int(arm.pp)))
    total_rw_cluster = total_hbm_rw_pipeline * stage_replicas
    total_flops_cluster = sum(flops_by_dtype.values()) * stage_replicas
    total_link_cluster = sum(link_by_tier.values()) * stage_replicas
    step_us = ns_to_us_exact(kpis.step_span_ns)
    if (
        step_us <= 0 or not kpis.model_traffic_ranks
        or kpis.active_weight_bytes.status != "present"
        or kpis.kv_read_bytes.status != "present"
        or kpis.kv_write_bytes.status != "present"
        or kpis.model_mbu_pct.status != "present"
        or kpis.model_hbm_peak_bytes_per_s.status != "present"
        or kpis.model_hbm_peak_bytes_per_s.value <= 0
    ):
        raise ExportContractError(f"MATRIX_MODEL_TRAFFIC_SCOPE_REQUIRED:{cell_id}")

    dom_cube_dtype = (
        max((value, dtype) for dtype, value in flops_by_dtype.items())[1]
        if flops_by_dtype else ""
    )
    dom_link_tier = (
        max((value, tier) for tier, value in link_by_tier.items())[1]
        if link_by_tier else next(iter(nominal_spec.raw_link_peaks_bytes_per_s), "d2d_intra_node")
    )
    return StepSummary(
        cell_id=cell_id,
        model_id=model_id,
        sku=sku,
        soc_arch=nominal_spec.soc_arch,
        phase=phase,
        seq_len=seq_len,
        concurrency=concurrency,
        parallel_arm=arm_display_id,
        num_dies=num_dies,
        admissible=True,
        sim_step_us=Metric.present(step_us),
        l_star_step_us=Metric.present(round(ns_to_us_exact(kpis.step_l_star_ns), ROUND_US_DIGITS)),
        active_weight_bytes=kpis.active_weight_bytes.value,
        kv_read_bytes=kpis.kv_read_bytes.value,
        new_kv_write_bytes=kpis.kv_write_bytes.value,
        total_step_hbm_rw_bytes=total_rw_cluster,
        total_step_cube_flops=total_flops_cluster,
        model_mbu_pct=kpis.model_mbu_pct.value,
        model_traffic_ranks=kpis.model_traffic_ranks,
        model_hbm_peak_bytes_per_s=kpis.model_hbm_peak_bytes_per_s,
        operator_coverage=operator_coverage,
        hbm_bus_util_pct=round(_sealed_metric(kpis.hbm_mbu_pct, "hbm_mbu_pct", applicable=bool(total_rw_cluster)), ROUND_PCT_DIGITS),
        step_sim_mfu_pct=round(_sealed_metric(kpis.cube_mfu_pct, "cube_mfu_pct", applicable=bool(total_flops_cluster)), ROUND_PCT_DIGITS),
        total_step_link_bytes=total_link_cluster,
        step_sim_link_bu_pct=round(_sealed_metric(kpis.link_util_pct, "link_util_pct", applicable=bool(total_link_cluster)), ROUND_PCT_DIGITS),
        cube_dtype=dom_cube_dtype,
        link_tier=dom_link_tier,
    )


def project_matrix_cell(
    bundle: ExportBundle,
    *,
    parsed_case: Case,
    topology: MatrixTopology,
    step_req: StepRequest,
    cell_id: str,
    model_id: str,
    sku: str,
    nominal_spec: HardwareNominalSpec,
    phase: PhaseKind,
    seq_len: int,
    cliff_kind: CliffKind,
    concurrency: int,
    arm: ParallelArmSpec,
    arm_display_id: str,
    stage: str,
) -> tuple[
    list[OperatorMatrixRow],
    dict[str, list[ReverseIndexEntry]],
    dict[str, CanonicalKernelKey],
    StepSummary,
    tuple[tuple[str, ...], tuple[tuple[str, str], ...]],
]:
    """Pure read-only cell projection from an evaluated ``ExportBundle``."""
    cell_rows, cell_rev, cell_keys, step_sum = _extract_bundle_rows(
        bundle, parsed_case=parsed_case, topology=topology, step_req=step_req,
        cell_id=cell_id, model_id=model_id, sku=sku,
        nominal_spec=nominal_spec, phase=phase, seq_len=seq_len,
        cliff_kind=cliff_kind, concurrency=concurrency, arm=arm, arm_display_id=arm_display_id,
        stage=stage, kv_block_size=int(parsed_case.runtime.kv_block_size or DEFAULT_CACHE_BLOCK_SIZE),
    )
    return cell_rows, cell_rev, cell_keys, step_sum, _build_cell_dag(bundle.operators)


def finalize_operator_matrix_manifest(
    *,
    spec: MatrixSpec,
    nominal_specs: Mapping[str, HardwareNominalSpec],
    cliffs: Sequence[SeqCliffPoint],
    hbm_receipts: Sequence[HbmAdmissibilityReceipt],
    rows: Sequence[OperatorMatrixRow],
    step_summaries: Sequence[StepSummary],
    reverse_index: Mapping[str, Sequence[ReverseIndexEntry]],
    canonical_keys: Mapping[str, CanonicalKernelKey],
    step_dags: Mapping[str, tuple[tuple[str, ...], tuple[tuple[str, str], ...]]] | tuple[()] = (),
    cell_dispositions: Sequence[MatrixCellDisposition] = (),
) -> OperatorMatrixManifest:
    """Assemble a frozen matrix from projected occurrences and canonical keys."""
    return OperatorMatrixManifest.create(
        spec=spec,
        nominal_specs=dict(nominal_specs),
        cliffs=tuple(cliffs),
        hbm_receipts=tuple(hbm_receipts),
        rows=tuple(rows),
        step_summaries=tuple(step_summaries),
        reverse_index={cid: tuple(entries) for cid, entries in sorted(reverse_index.items())},
        canonical_keys=dict(sorted(canonical_keys.items())),
        cell_dispositions=tuple(cell_dispositions),
    )


# ---------------------------------------------------------------------------
# Deduplicated Cross-Model BenchPlanV2 Compiler & V1 Compat Projector
# ---------------------------------------------------------------------------


def _split_for_row(row: OperatorMatrixRow) -> PlanSplit:
    if row.seq_point_kind != "anchor" or row.seq_len in HELDOUT_KV_SET or row.concurrency == HELDOUT_BATCH:
        return "heldout"
    m_rows = row.tensor_shapes.get("m")
    if isinstance(m_rows, int) and m_rows in HELDOUT_MATRIX_ROWS:
        return "heldout"
    return "train"


def _fabric_v2_cases_for_sku(sku: str, soc_arch: str) -> list[BenchPlanCaseV2]:
    hw_view = build_hardware_view(sku)
    raw_fab = build_fabric_cases(hw_view)
    out: list[BenchPlanCaseV2] = []
    for idx, fab in enumerate(raw_fab, start=1):
        nd = fab["nodes"][0]
        ck = CanonicalKernelKey.create(
            kind="collective",
            sku=_req_nonempty_str(sku, "canonical_key_sku_required"),
            soc_arch=_req_soc_arch(soc_arch, "canonical_key_soc_arch_invalid"),
            abi_backend="hccl_mc2",
            upstream_abi=str(nd["upstream_abi"]),
            bench_builder=str(nd["builder"]),
            canonical_shapes={"bytes": fab["fabric_bytes"], "group_size": fab["participants"]},
            dtypes={"input": "fp32", "output": "fp32"},
            layouts={"input": "ND", "output": "ND"},
            capture_mode="eager",
            residency="cold_hbm",
            ordered_rank_placement=Slot.of(tuple(fab["group_ranks"])),
            link_tiers=Slot.of((str(fab["route"]),)),
            collective_algorithm=EMPTY_SLOT,
        )
        out.append(BenchPlanCaseV2.create(
            acquisition_uid=f"acq-fab-{idx:04d}",
            case_id=ck.case_id(),
            canonical_key_digest=ck.digest(),
            canonical_key=ck,
            kind="collective",
            level="L1",
            boundary="device_kernel",
            split=fab["split"],
            phase="fabric",
            stage="s1_joint",
            capture_mode="eager",
            residency="cold_hbm",
            clock_operator="elapsed_span",
            work_flops=0,
            work_bytes=fab["fabric_bytes"],
            nodes=({
                "node_id": "fab0",
                "kind": "collective",
                "builder": str(nd["builder"]),
                "upstream_abi": str(nd["upstream_abi"]),
                "abi_backend": "hccl_mc2",
                "group_ranks": list(fab["group_ranks"]),
            },),
            edges=(),
            timed_boundary={"include": ["fab0"]},
            identities={},
        ))
    return out


def build_bench_plans_by_sku(
    manifest: OperatorMatrixManifest,
    *,
    include_fabric: bool = True,
) -> dict[str, BenchPlanV2]:
    """Compile deduplicated, SHA-256-sealed ``mindie-bench-plan/2`` plans from an evaluated manifest."""
    if not isinstance(manifest, OperatorMatrixManifest):
        raise ModelingError(
            "build_bench_plans_by_sku_requires_manifest: call mindie_sim.reporting.build_bench_plans_by_sku "
            "for MatrixSpec evaluation"
        )
    rows_by_sku: dict[str, list[OperatorMatrixRow]] = defaultdict(list)
    for row in manifest.rows:
        rows_by_sku[row.sku].append(row)
    for sku in manifest.nominal_specs:
        rows_by_sku.setdefault(sku, [])

    plans: dict[str, BenchPlanV2] = {}
    for sku, nom_spec in sorted(manifest.nominal_specs.items()):
        sku_rows = rows_by_sku.get(sku, [])
        cases_by_cid: dict[str, BenchPlanCaseV2] = {}
        rev_by_cid: dict[str, list[ReverseIndexEntry]] = defaultdict(list)
        max_world = 1
        seq_idx = 0
        for cid_m, entries_m in manifest.reverse_index.items():
            sku_entries = [e for e in entries_m if e.sku == sku]
            if sku_entries:
                rev_by_cid[cid_m].extend(sku_entries)
        for row in sku_rows:
            cid = row.bench_case_id
            if cid not in manifest.reverse_index:
                rev_by_cid[cid].append(ReverseIndexEntry.create(
                    cell_id=row.cell_id, stage=row.stage, scope=row.model_scope,
                    native_layer=row.native_layer, replica=row.replica, rank=row.rank,
                    op_id=row.op_id, model_id=row.model_id, sku=row.sku, phase=row.phase,
                    seq_len=row.seq_len, concurrency=row.concurrency, parallel_arm=row.parallel_arm,
                    layer_archetype_id=row.layer_archetype_id, occurrence_count=row.occurrence_count,
                    model_step_share_pct=row.step_share_pct,
                ))
            split = _split_for_row(row)
            if cid in cases_by_cid:
                existing = cases_by_cid[cid]
                if existing.split != split and split == "heldout":
                    cases_by_cid[cid] = replace(existing, split="heldout")
                continue
            seq_idx += 1
            ck = manifest.canonical_keys.get(cid)
            if ck is None:
                raise ModelingError(f"missing_manifest_canonical_key:{cid}")
            if ck.ordered_rank_placement.present:
                max_world = max(max_world, max(ck.ordered_rank_placement.value) + 1, len(ck.ordered_rank_placement.value))
            stage_tag = "s1_joint" if ck.kind == "collective" else "s0_local"
            node_obj: dict[str, BenchJson] = {
                "node_id": "n0",
                "kind": ck.kind,
                "builder": ck.bench_builder,
                "upstream_abi": ck.upstream_abi,
                "abi_backend": ck.abi_backend,
            }
            if ck.ordered_rank_placement.present:
                node_obj["group_ranks"] = list(ck.ordered_rank_placement.value)
            if ck.per_expert_token_counts.present:
                node_obj["per_expert_token_counts"] = list(ck.per_expert_token_counts.value)
            cases_by_cid[cid] = BenchPlanCaseV2.create(
                acquisition_uid=f"acq-{seq_idx:04d}",
                case_id=cid,
                canonical_key_digest=ck.digest(),
                canonical_key=ck,
                kind=ck.kind,
                level="L1",
                boundary="device_kernel",
                split=split,
                phase=str(row.phase),
                stage=stage_tag,
                capture_mode=row.capture_mode,
                residency="cold_hbm",
                clock_operator=row.clock_operator,
                work_flops=row.cube_flops,
                work_bytes=matrix_hbm_bytes(row) + row.link_bytes,
                nodes=(node_obj,),
                edges=(),
                timed_boundary={"include": ["n0"]},
                identities={},
            )
        if include_fabric:
            for fab_case in _fabric_v2_cases_for_sku(sku, nom_spec.soc_arch):
                if fab_case.case_id not in cases_by_cid:
                    cases_by_cid[fab_case.case_id] = fab_case
                    rev_by_cid.setdefault(fab_case.case_id, [])
                    ranks_f = fab_case.canonical_key.ordered_rank_placement.value_or(())
                    if ranks_f:
                        max_world = max(max_world, max(ranks_f) + 1, len(ranks_f))
        ordered_cases = tuple(cases_by_cid[cid] for cid in sorted(cases_by_cid))
        ordered_rev = {cid: tuple(rev_by_cid.get(cid, ())) for cid in sorted(cases_by_cid)}
        digest = _short_digest([c.case_id for c in ordered_cases])
        has_joint = any(c.stage == "s1_joint" for c in ordered_cases)
        plan = BenchPlanV2.create(
            plan_id=f"plan2-{sku}-{digest}",
            sku=sku,
            soc_arch=nom_spec.soc_arch,
            cases=ordered_cases,
            reverse_index=ordered_rev,
            plan_kind="model_matrix",
            stage="s1_joint" if has_joint else "s0_local",
            cache_partition=manifest.spec.cache_partition,
            world_size=max_world,
        ).with_computed_seal()
        plans[sku] = plan
    return plans


def build_bench_plan(
    manifest: OperatorMatrixManifest,
    *,
    sku: str | None = None,
    include_fabric: bool = True,
    compat_v1: bool = False,
) -> BenchPlanV2:
    """Build one sealed ``BenchPlanV2`` from evaluated occurrences."""
    if compat_v1:
        raise ModelingError("bench_plan_v1_requires_explicit_conversion")
    plans = build_bench_plans_by_sku(manifest, include_fabric=include_fabric)
    if sku is not None:
        r_sku, _, _ = _resolve_hardware(sku)
        if r_sku not in plans:
            raise ModelingError(f"bench_plan_sku_not_found:{sku}")
        chosen = plans[r_sku]
    else:
        if len(plans) != 1:
            raise ModelingError(f"build_bench_plan_requires_sku_for_multi_sku:{sorted(plans)}")
        chosen = next(iter(plans.values()))
    return chosen


def render_subgraph_plan_v1(plan_v2: BenchPlanV2) -> dict[str, _MatrixValue]:
    """Project a sealed ``BenchPlanV2`` losslessly to ``mindie-bench-subgraph-plan/1``."""
    v1_cases: list[dict[str, _MatrixValue]] = []
    v1_rev: dict[str, list[JsonObject]] = {}
    split_counts: Counter[str] = Counter()
    stage_counts: Counter[str] = Counter()
    total_occurrences = 0
    exec_modes: set[str] = set()
    for case in plan_v2.cases:
        ck = case.canonical_key
        input_dtype = ck.dtypes.get("input")
        if not input_dtype:
            raise ModelingError(f"bench_node_dtype_required:{case.case_id}:{ck.bench_builder}")
        exec_modes.add(case.capture_mode)
        v1_nodes: list[dict[str, _MatrixValue]] = []
        for nd in case.nodes:
            v1_nodes.append({
                "schema": SUBGRAPH_NODE_V1_SCHEMA,
                "node_id": str(nd.get("node_id") or "n0"),
                "kind": str(nd.get("kind") or case.kind),
                "op": ck.bench_builder,
                "display_name": f"{case.kind}:{ck.bench_builder}",
                "builder": ck.bench_builder,
                "upstream_abi": ck.upstream_abi,
                "abi_backend": ck.abi_backend,
                "phase": case.phase,
                "dtype": input_dtype,
                "output_dtype": ck.dtypes.get("output", input_dtype),
                "layout": ck.layouts.get("input", "ND"),
                "shape": dict(ck.canonical_shapes),
                "inputs": [],
                "outputs": [],
                "implementation": ck.upstream_abi,
                "implementation_source": "builder_upstream_abi",
                "kernel": ck.upstream_abi,
                **({"group_ranks": list(ck.ordered_rank_placement.value)} if ck.ordered_rank_placement.present else {}),
            })
        entries = plan_v2.reverse_index.get(case.case_id, ())
        occ_total = sum(e.occurrence_count for e in entries)
        total_occurrences += occ_total
        split_counts[case.split] += 1
        stage_counts[case.stage] += 1
        v1_cases.append({
            "case_id": case.case_id,
            "acquisition_uid": case.acquisition_uid,
            "canonical_key_digest": case.canonical_key_digest,
            "kind": case.kind,
            "level": case.level,
            "boundary": case.boundary,
            "split": case.split,
            "phase": case.phase,
            "stage": case.stage,
            "sku": plan_v2.sku,
            "execution_mode": case.capture_mode,
            "execution_modes": [case.capture_mode],
            "clock_operator": case.clock_operator,
            "occurrence_count": occ_total,
            "work_flops": case.work_flops,
            "work_bytes": case.work_bytes,
            "nodes": v1_nodes,
            "edges": [
                {"from": str(e[0]), "to": str(e[1]), "kind": str(e[2]) if len(e) > 2 else "data"}
                for e in case.edges if len(e) >= 2
            ],
            "timed_boundary": dict(case.timed_boundary),
            "timing": {"boundary": case.boundary, "protocol": "v2_compat_projection"},
            **({"group_ranks": list(ck.ordered_rank_placement.value)} if ck.ordered_rank_placement.present else {}),
        })
        v1_rev[case.case_id] = [e.to_dict() for e in entries]
    return {
        "schema": SUBGRAPH_PLAN_V1_SCHEMA,
        "source_schema": BENCH_PLAN_V2_SCHEMA,
        "plan_id": plan_v2.plan_id,
        "plan_sha256": plan_v2.plan_sha256,
        "sku": plan_v2.sku,
        "soc_arch": plan_v2.soc_arch,
        "stage": plan_v2.stage,
        "world_size": plan_v2.world_size,
        "execution_modes": sorted(exec_modes or {"eager"}),
        "cases": v1_cases,
        "reverse_index": v1_rev,
        "summary": {
            "cases": len(v1_cases),
            "splits": dict(sorted(split_counts.items())),
            "by_stage": dict(sorted(stage_counts.items())),
            "occurrences": total_occurrences,
        },
    }


# ---------------------------------------------------------------------------
# CLI Parsing Helpers
# ---------------------------------------------------------------------------

def _parse_int_suffix(token: str) -> int:
    s = str(token or "").strip().lower().replace("_", "")
    if not s:
        raise ModelingError("empty_integer_token")
    if s.endswith("k"):
        return int(round(float(s[:-1]) * 1024))
    if s.endswith("m"):
        return int(round(float(s[:-1]) * 1024 * 1024))
    return int(s)


def parse_seq_range(text: str) -> tuple[int, int]:
    """Parse ``'512..400k'`` or ``'4096'`` into ``(seq_min, seq_max)``."""
    raw = str(text or "").strip()
    if ".." in raw:
        left, right = raw.split("..", 1)
        lo, hi = _parse_int_suffix(left), _parse_int_suffix(right)
    elif ":" in raw:
        left, right = raw.split(":", 1)
        lo, hi = _parse_int_suffix(left), _parse_int_suffix(right)
    else:
        lo = hi = _parse_int_suffix(raw)
    if lo < 1 or hi < lo:
        raise ModelingError(f"invalid_seq_range:{text!r}")
    return lo, hi


def parse_parallel_arm_tokens(tokens: Sequence[str], *, deduplicate: bool = True) -> tuple[str, ...]:
    """Normalize comma/whitespace-separated parallel-arm tokens for ``enumerate_parallel_arms``."""
    out: list[str] = []
    for tok in tokens:
        for part in str(tok or "").split(","):
            cleaned = part.strip()
            if cleaned and (not deduplicate or cleaned not in out):
                out.append(cleaned)
    return tuple(out)


render_subgraph_plan_v1_compat = render_subgraph_plan_v1


__all__ = (
    "BOUNDARY_BUILDER",
    "BUILDERS",
    "BUILDER_TO_CANONICAL_FAMILY_MAP",
    "COLLECTIVE_BUILDERS",
    "CONTROL_FAMILIES",
    "DEFAULT_LEGACY_SKUS",
    "FIA_MAX_KV_KERNEL_BLOCK_SIZE",
    "ONBOARDING_HINT_SCHEMA",
    "QUANT_LIGHTNING_INDEXER_MAX_KV_KERNEL_BLOCK_SIZE",
    "SUBGRAPH_NODE_V1_SCHEMA",
    "SUBGRAPH_PLAN_V1_SCHEMA",
    "SUPPORTED_FABRIC_ROUTES",
    "BenchGeometryError",
    "BenchTopologyError",
    "FABRIC_ROUTE_LINK_TIERS",
    "FabricOperatorCurvePoint",
    "PlanError",
    "UnmodeledCapabilityError",
    "attention_shape_dims",
    "build_bench_plan",
    "build_bench_plans_by_sku",
    "build_canonical_kernel_key",
    "build_fabric_cases",
    "build_hardware_view",
    "build_operator_formula",
    "build_v1_node_fields",
    "collapse_device_kernel_groups",
    "collective_group_size",
    "declared_implementation",
    "derive_physical_seq_cliffs",
    "display_name",
    "enumerate_parallel_arms",
    "expert_bank_bytes",
    "explicit_ledger",
    "fabric_route_ranks",
    "finalize_operator_matrix_manifest",
    "is_ladder_kv_node",
    "is_onboarding_family",
    "parse_parallel_arm_tokens",
    "parse_seq_range",
    "project_matrix_cell",
    "render_subgraph_plan_v1",
    "render_subgraph_plan_v1_compat",
    "resolve_abi_backend",
    "resolve_builder_strict",
    "resolve_collective_cosets",
    "resolve_collective_group_ranks",
    "resolve_fabric_collective_abi",
    "resolve_onboarding_builder_and_abi",
    "slot_plan_for",
)
