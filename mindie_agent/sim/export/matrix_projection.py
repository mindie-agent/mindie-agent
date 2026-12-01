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
  reverse indices and ``--compat-v1`` projection. Also hosts the canonical strict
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
[Side-Effect Policy] Pure in-memory evaluation; read-only over local config/campaign
  files when paths are supplied.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.backends.ascend import (
    materialize as materialize_ascend,
)
from mindie_agent.sim.backends.ascend import (
    profiles as ascend_profiles,
)
from mindie_agent.sim.catalog import load_model as load_catalog_model
from mindie_agent.sim.catalog.cache import DEFAULT_CACHE_BLOCK_SIZE, layer_cache_components
from mindie_agent.sim.catalog.context_parallel import (
    validate_parallel,
    validate_vllm_ascend_dcp_codomain,
)
from mindie_agent.sim.catalog.expert_slots import expert_slot_plan
from mindie_agent.sim.catalog.serialization import parse_model_spec
from mindie_agent.sim.catalog.specs import build_model_spec
from mindie_agent.sim.compose.inputs import _resolve_hardware, resolve_hardware_sku
from mindie_agent.sim.schema.abi import HARDWARE_USABLE_ABI_BACKENDS, AbiSupportVerdict
from mindie_agent.sim.schema.bench_matrix import (
    BENCH_PLAN_V2_SCHEMA,
    DEFAULT_ANCHOR_LADDER,
    DEFAULT_CLIFF_BUDGET_PER_ARM,
    DEFAULT_SEQ_MAX,
    DEFAULT_SEQ_MIN,
    PCT_SCALE,
    US_PER_SECOND,
    AcceleratorCore,
    BenchPlanCaseV2,
    BenchPlanV2,
    BoundType,
    CanonicalKernelKey,
    CaptureMode,
    CliffKind,
    HardwareNominalSpec,
    HbmAdmissibilityReceipt,
    KernelKeyKind,
    MatrixSpec,
    ModelScopeKind,
    OperatorMatrixManifest,
    OperatorMatrixRow,
    ParallelArmSpec,
    PhaseKind,
    PlanSplit,
    ReverseIndexEntry,
    SeqCliffPoint,
    StepSummary,
    canonical_sha256,
)
from mindie_agent.sim.schema.bench_matrix import (
    resolve_fabric_collective_abi as _schema_resolve_fabric_collective_abi,
)
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import (
    ModelingError,
    UnmodeledCapabilityError,
    dtype_bytes,
    inclusion_probability,
)
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import PCP_GDN_HUPDATE_ABIS, KernelBinding, OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.report import (
    BANNED_IMPLEMENTATION_NAMES,
    MATRIX_HBM_TOTAL_TERM,
    EvaluatedOperatorMatrixRow,
    ExportBundle,
    FabricOperatorCurvePoint,
    OperatorExportRow,
    matrix_hbm_bytes,
)
from mindie_agent.sim.schema.step import OpOccurrence, StepRequest

# ---------------------------------------------------------------------------
# Constants & Canonical Builder / Topology Tables
# ---------------------------------------------------------------------------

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
FABRIC_PARTICIPANTS: Mapping[str, int] = {
    "intra_package_die": 2,
    "intra_node_hccs": 4,
    "inter_node_roce": 8,
}
FABRIC_ROUTE_LINK_TIERS: Mapping[str, str] = {
    "intra_package_die": "d2d_intra_package",
    "intra_node_hccs": "d2d_intra_node",
    "inter_node_roce": "d2d_inter_node",
}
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
_SLICE_DEFAULT_ABI = "aclnnInplaceCopy"
_NON_CUBE_PRESERVED_DTYPES: frozenset[str] = frozenset({
    "fp32", "float32", "int32", "int64", "uint8", "bool",
})
_SITU_ELEMENTWISE_BUILDERS: Mapping[str, tuple[str, str]] = {
    "situ_gate_div": ("vector_mul_gate", "aclnnDivs"),
    "situ_up_div": ("vector_mul_gate", "aclnnDivs"),
    "situ_gate_tanh": ("situ_activation", "aclnnTanh"),
    "situ_up_tanh": ("situ_activation", "aclnnTanh"),
    "situ_gate_scale": ("vector_mul_gate", "aclnnMuls"),
    "situ_up_scale": ("vector_mul_gate", "aclnnMuls"),
    "situ_gate_sigmoid": ("sigmoid", "aclnnSigmoid"),
    "situ_gate_mul": ("vector_mul_gate", "aclnnMul"),
    "situ_prod_mul": ("vector_mul_gate", "aclnnMul"),
}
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

EXPERT_BYTES_PER_ELEMENT: Mapping[str, float] = {
    "bf16": 2.0, "fp16": 2.0, "fp32": 4.0, "fp8_e4m3": 1.0, "fp8_e5m2": 1.0,
    "int8": 1.0, "mxfp8": 1.0, "mxfp4": 0.5, "fp4": 0.5, "fp4_e2m1": 0.5,
    "int4": 0.5, "w4a8": 0.5, "w4a16": 0.5, "compressed_tensors_w4a16": 0.5,
    "mxfp4_routed_only": 0.5,
}
ELEMENT_BYTES: Mapping[str, int] = {
    "bf16": 2, "fp16": 2, "fp32": 4, "int8": 1, "int4": 1,
    "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1, "mxfp8": 1, "mxfp4": 1,
}


class MatrixTopology(Protocol):
    parallel: ParallelSpec
    def ranks(self, replica: int, stage: int) -> Sequence[int]: ...
    def groups(self, axis: str, replica: int, stage: int, *, metadata: Mapping[str, Any]) -> Sequence[Sequence[int]]: ...
    def expert_tp_groups(self, *, replica: int, stage: int) -> Sequence[Sequence[int]]: ...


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

@lru_cache(maxsize=1)
def _unit_offset_rms_norm_binding() -> tuple[str, str]:
    """Resolve CANN unit-offset RMSNorm ``(builder, abi_symbol)`` from ``ProbedAbiRegistry``."""
    reg = default_abi_registry()
    for arch in sorted(reg.archs):
        for entry in reg.get_snapshot(arch).entries:
            if (
                entry.backend_kind == "cann_aclnn"
                and entry.graph_motif.endswith("_rms_norm")
                and "unit-offset" in entry.probe_domain_note.lower()
            ):
                return (str(entry.graph_motif), str(entry.symbol_or_kernel))
    return ("rms_norm", "aclnnRmsNorm")


BUILDERS: frozenset[str] = frozenset({
    *COLLECTIVE_BUILDERS, BOUNDARY_BUILDER,
    "all_gather_matmul", "matmul_reduce_scatter",
    "add_rms_norm_quant", "rms_norm_quant", "add_rms_norm", _unit_offset_rms_norm_binding()[0],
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

BUILDER_TO_CANONICAL_FAMILY_MAP: Mapping[str, tuple[str, ...]] = {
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
    _unit_offset_rms_norm_binding()[0]: ("rmsnorm", "add_rmsnorm", "rmsnorm_quant", "layer_norm", "vector"),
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
}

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
_DIRECT_FAMILY_BUILDERS: dict[str, tuple[str, str]] = {
    "allgather": ("all_gather", "hcclAllGather"),
    "engram_broadcast": ("all_gather", "hcclAllGather"),
    "dcp_allgather": ("all_gather", "hcclAllGather"),
    "engram_ids": ("all_to_all_v", "hcclAlltoAllV"),
    "reduce_scatter": ("reduce_scatter", "hcclReduceScatter"),
    "pp_p2p": ("p2p_send_recv", "hcclSendRecv"),
    "cache_transfer": ("p2p_send_recv", "hcclSendRecv"),
    "state_publish": ("p2p_send_recv", "hcclSendRecv"),
    "state_transfer": ("p2p_send_recv", "hcclSendRecv"),
    "add_rmsnorm": ("add_rms_norm", "aclnnAddRmsNorm"),
    "layernorm": ("layer_norm", "aclnnLayerNorm"),
    "geglu": ("geglu", "aclnnGeGluV2"),
    "gelu": ("gelu", "aclnnGelu"),
    "situ": ("situ_activation", "aclnnSitu"),
    "sigmoid": ("sigmoid", "aclnnSigmoid"),
    "softmax": ("softmax", "aclnnSoftmaxV2"),
    "attention_softmax": ("softmax", "aclnnSoftmaxV2"),
    "dequant_swiglu_quant": ("dequant_swiglu_quant", "aclnnDequantSwigluQuant"),
    "attention_merge": ("dcp_lse_attention_merge", "aclnnRingAttentionUpdate"),
    "indexer_quant_cache": ("indexer_quant_cache", "aclnnIndexerQuantCache"),
    "key_pool": ("key_pool", "aclnnKeyPool"),
    "kv_compress_epilog": ("kv_compress_epilog", "aclnnKvCompressEpilog"),
    "histogram": ("histogram_v2", "aclnnHistogramV2"),
    "moe_init_routing": ("moe_init_routing", "aclnnMoeInitRoutingV3"),
    "causal_conv1d_fn": ("causal_conv1d_fn", "aclnnCausalConv1d"),
    "short_convolution": ("causal_conv1d_update", "aclnnCausalConv1dUpdate"),
    "conv1d": ("causal_conv1d_update", "aclnnCausalConv1dUpdate"),
    "gdn_gating": ("fused_gdn_gating", "fused_gdn_gating_kernel"),
    "gdn_prepare": ("chunk_gdn_fwd_prepare", "aclnnChunkGatedDeltaRuleFwdPrepare"),
    "gdn_state": ("chunk_gdn_fwd_h", "aclnnChunkFwdH"),
    "gdn_output": ("chunk_gdn_fwd_o", "aclnnChunkFwdO"),
    "triangular_solve": ("kda_triangular_solve", "solve_tril_16x16_kernel"),
    "state_gather": ("ssm_state_gather", "_gather_ssm_states_kernel"),
    "state_scatter": ("ssm_state_scatter", "_scatter_ssm_states_kernel"),
    "attn_res_prefix": ("attn_res_prefix", "aclnnAttnResFwd"),
    "engram_gather": ("ple_lookup", "aclnnEmbedding"),
    "engram_query": ("engram_ngram_hash", "engram_ngram_ids_kernel"),
    "engram_rh2d": ("engram_uva_h2d", "aclrtMemcpyAsync"),
    "engram_apply": ("gated_mul_add", "aclnnMul"),
    "embedding": ("vocab_embedding", "aclnnEmbedding"),
    "sampling": ("categorical_sampler", "_categorical_sample_kernel"),
    "confidence": ("categorical_sampler", "_categorical_sample_kernel"),
    "token_commit": ("categorical_sampler", "_categorical_sample_kernel"),
    "moe_ffn": ("megamoe_fused_mc2", "aclnnMegaMoe"),
    "index_add": ("index_add", "aclnnIndexAdd"),
    "scatter_add": ("index_add", "aclnnIndexAdd"),
    "gather": ("strided_gather", "aclnnIndexSelect"),
    "strided_gather": ("strided_gather", "aclnnIndexSelect"),
    "tensor_select": ("strided_gather", "aclnnIndexSelect"),
    "pad": ("tensor_pad", "aclnnPadV3"),
    "cast": ("dtype_cast", "aclnnCast"),
    "tensor_copy": ("tensor_copy", "aclnnInplaceCopy"),
    "tensor_materialization": ("tensor_copy", "aclnnInplaceCopy"),
    "tensor_view": ("tensor_copy", "aclnnInplaceCopy"),
    "slice": ("tensor_copy", "aclnnInplaceCopy"),
    "tensor_fill": ("tensor_fill", "aclnnInplaceZero"),
    "zero_fill": ("tensor_fill", "aclnnInplaceZero"),
    "fill": ("tensor_fill", "aclnnInplaceZero"),
    "dcp_query_pack": ("dcp_query_pack", "_q_gather_prep_head_major_kernel"),
    "dcp_output_pack": ("dcp_output_pack", "_pack_dcp_output_lse_kernel"),
    "sparse_indexer": ("lightning_indexer", "aclnnQuantLightningIndexerV2"),
    "kv_cache_read": ("tensor_copy", "aclnnInplaceCopy"),
    "kv_prefetch": ("engram_uva_h2d", "aclrtMemcpyAsync"),
    "sparse_kv_offload": ("engram_uva_h2d", "aclrtMemcpyAsync"),
    "comm_overlap": ("all_gather", "hcclAllGather"),
}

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


def _short_digest(value: Any, prefix: str = "") -> str:
    return prefix + canonical_sha256(value)[:HEX_DIGEST_SHORT]


# ---------------------------------------------------------------------------
# Strict 1-to-1 Builder, ABI Backend, Topology, Fabric & Slot-Plan Resolvers
# ---------------------------------------------------------------------------

def _is_bound_abi_symbol(sym: str) -> bool:
    if not sym or sym in BANNED_IMPLEMENTATION_NAMES or sym.startswith("rewrite_formula:"):
        return False
    if sym.startswith((
        "aclnn", "Hccl", "hccl", "hcom_", "aclrt",
        "torch_npu.", "torch.", "catlass.", "dsl.", "triton.", "cann_ops_", "_",
    )):
        return True
    return "_kernel" in sym or sym[0].isupper()


def _is_mx_dynamic_quant(
    dtypes: Sequence[str],
    meta_dict: Mapping[str, Any],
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
    meta_dict: Mapping[str, Any],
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
            return ("add_rms_norm_quant", "aclnnAddRmsNormDynamicMxQuant")
        return ("add_rms_norm_quant", "aclnnAddRmsNormDynamicQuantV2")
    if fam == "rmsnorm_quant":
        if _is_mx_dynamic_quant(dtypes, meta_dict, rec, imp):
            return ("rms_norm_quant", "aclnnRmsNormDynamicMxQuant")
        return ("rms_norm_quant", "aclnnRmsNormDynamicQuant")
    return None


def resolve_builder_strict(
    family: str,
    recipe: str,
    impl: str,
    dtypes: Sequence[str],
    meta: Mapping[str, Any] | None = None,
    *,
    model_id: str = "",
    layer_idx: int = -1,
    local_shape: Sequence[Any] | None = None,
    phase: str = "",
) -> tuple[str, str]:
    """Return canonical ``(builder_name, upstream_abi)`` or raise ``UnmodeledCapabilityError``."""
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
        return "strided_gather", "aclnnGatherElements"
    if rec == "pcp_hidden_restore":
        return "strided_gather", "aclnnIndexSelect"
    if fam == "mhc" and rec == "hc_final_collapse_sigmoid":
        return "sigmoid", "aclnnSigmoid"
    if fam == "elementwise" and (
        rec == "SparseFlashMlaMetadata"
        or imp in {"SparseFlashMlaMetadata", "aclnnSparseFlashMlaMetadata"}
    ):
        return "sparse_flash_mla_metadata", "aclnnSparseFlashMlaMetadata"
    if fam == "attention_metadata" and rec == "generic_block_sparse_attention_metadata":
        return "generic_block_sparse_attention_metadata", "aclnnGenericBlockSparseAttentionMetadata"
    if fam == "elementwise" and rec in {
        "clipped_swiglu_clamp", "clipped_swiglu_clamp_gate", "clipped_swiglu_clamp_up",
    }:
        return "clamp", "aclnnClamp"
    if fam == "elementwise" and rec == "clipped_swiglu_sigmoid":
        return "sigmoid", "aclnnSigmoid"
    if fam == "elementwise" and (rec == "compress_pool" or imp == "aclnnCompressor"):
        return "mla_kv_compressor", "aclnnCompressor"
    if fam in {"rotary", "vector", "elementwise"} and (
        rec == "output_inverse_rotary" or imp == "aclnnInplacePartialRotaryMul"
    ):
        return "rotary_embedding", "aclnnInplacePartialRotaryMul"
    if fam == "native_fusion" and str(meta_dict.get("fusion_role") or "").strip() == "mla_prolog":
        return "mla_prolog_v2", "aclnnMlaPrologV2WeightNz"
    if fam == "elementwise" and rec == "router_routed_scale":
        return "muls_add", "aclnnMuls"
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
        resolved = ("tensor_copy", "aclnnInplaceCopy")
    if resolved is not None:
        builder, default_abi = resolved
        imp_low = imp.lower()
        explicit_aclnn = str(meta_dict.get("aclnn_symbol") or "").strip()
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
                explicit_aclnn
                and explicit_aclnn.lower() != "slice"
                and not any(m in explicit_aclnn.lower() for m in _CLAMP_ABI_MARKERS)
            ):
                return ("tensor_copy", explicit_aclnn)
            if not imp or imp == "Slice" or any(m in imp_low for m in _CLAMP_ABI_MARKERS):
                return ("tensor_copy", _SLICE_DEFAULT_ABI)
        if rec in _SITU_ELEMENTWISE_BUILDERS:
            if explicit_aclnn and not any(m in explicit_aclnn.lower() for m in _CLAMP_ABI_MARKERS):
                return (builder, explicit_aclnn)
            return (builder, imp if imp.startswith("aclnn") else default_abi)
        if builder == "dtype_cast" and explicit_aclnn and _is_bound_abi_symbol(explicit_aclnn):
            return (builder, explicit_aclnn)
        if builder == "fused_infer_attention" and "fusion_attention" in imp_low:
            return (builder, default_abi)
        if builder == "absorbed_mla" and (
            "fusion_attention" in imp_low or imp == "aclnnFusedInferAttentionScore"
        ):
            return (builder, default_abi)
        return (builder, imp if _is_bound_abi_symbol(imp) else default_abi)
    hint = {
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
        "agent_action": "inspect upstream kernel ABI in vllm-ascend and register explicit PhysicalRecipe + bench operator builder",
    }
    err = UnmodeledCapabilityError(
        capability=f"{fam}:{rec}:{imp}",
        entry="operator_matrix.resolve_builder_strict",
        code="unmodeled_bench_operator",
        message=json.dumps(hint, sort_keys=True),
        hints=(hint,),
        minimal_replay_input={
            "model_id": str(model_id), "layer_idx": int(layer_idx),
            "family": fam, "recipe": rec, "implementation": imp,
        },
    )
    err.payload = hint
    raise err


def _has_mx_quant_signal(dtypes: Sequence[str], meta_dict: Mapping[str, Any]) -> bool:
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
    has_quant: bool, dtypes: Sequence[str], meta_dict: Mapping[str, Any],
) -> tuple[str, str]:
    is_mx = _has_mx_quant_signal(dtypes, meta_dict)
    if meta_dict.get("onchip_handoff_to"):
        return (
            ("grouped_matmul_swiglu_quant", "aclnnGroupedMatmulSwigluQuantV2")
            if is_mx else ("grouped_matmul_swiglu_quant", "aclnnGroupedMatmulSwigluQuantWeightNZ")
        )
    if is_mx or has_quant or meta_dict.get("weight_block") or meta_dict.get("activation_quant_mode"):
        return ("grouped_matmul", "aclnnGroupedMatmulV4")
    return ("grouped_matmul", "aclnnGroupedMatmul")


def _resolve_dense_gemm_abi(
    fam: str, rec: str, has_quant: bool, dtypes: Sequence[str], meta_dict: Mapping[str, Any],
) -> tuple[str, str]:
    if not has_quant or fam in _UNQUANTIZED_GEMM_ROLES:
        return ("matmul", "aclnnMatmul")
    if _has_mx_quant_signal(dtypes, meta_dict):
        return ("quant_matmul", "aclnnQuantMatmulV5")
    w_fmt = str(meta_dict.get("weight_format") or meta_dict.get("linear_method") or "").strip().lower()
    dt_low = {str(d).strip().lower() for d in dtypes if d}
    if w_fmt in {"w4a16", "compressed_tensors_w4a16"} or "w4a16" in dt_low:
        return ("quant_matmul", "aclnnWeightQuantBatchMatmulV2")
    if (
        "v4" in rec.lower()
        or meta_dict.get("weight_block")
        or str(meta_dict.get("activation_quant_mode") or "").strip().lower() == "dynamic_per_token"
    ):
        return ("quant_matmul", "aclnnQuantMatmulV4")
    return ("quant_matmul", "aclnnQuantMatmulWeightNz")


def _resolve_builder_family_rules(
    fam: str,
    rec: str,
    imp: str,
    has_quant: bool,
    dtypes: Sequence[str],
    meta_dict: Mapping[str, Any],
    *,
    phase: str = "",
    local_shape: Sequence[Any] | None = None,
) -> tuple[str, str] | None:
    if fam == "sp_matmul_collective" or rec == "sp_matmul_collective_pipeline":
        direction = str(
            meta_dict.get("sp_collective_kind")
            or ("allgather" if meta_dict.get("pipeline_gather") and not meta_dict.get("pipeline_scatter")
                else "reduce_scatter")
        )
        return ("all_gather_matmul", "aclnnAllGatherMatmul") if (
            "all_gather" in direction or "allgather" in direction
        ) else ("matmul_reduce_scatter", "aclnnMatmulReduceScatter")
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
    if fam == "rmsnorm":
        unit_builder, unit_abi = _unit_offset_rms_norm_binding()
        unit_native = unit_abi.removeprefix("aclnn")
        if (
            float(meta_dict.get("norm_weight_offset") or 0.0) != 0.0
            or str(meta_dict.get("native_norm_kind") or "") == unit_native
            or rec == unit_builder
            or imp in {unit_abi, unit_native}
        ):
            return (unit_builder, unit_abi)
        return ("rms_norm", "aclnnRmsNorm")
    if fam == "swiglu":
        return ("swiglu_oai", "aclnnSwiGluOai") if "oai" in rec else ("swiglu", "aclnnSwiGlu")
    if fam == "activation":
        if "swiglu" in rec:
            return ("swiglu_oai", "aclnnSwiGluOai") if "oai" in rec else ("swiglu", "aclnnSwiGlu")
        if "gelu" in rec:
            return ("gelu", "aclnnGelu")
        return ("silu_mul", "aclnnSilu")
    if fam == "quantize":
        if rec == "swiglu_quantize":
            return ("swiglu_dynamic_quant", "aclnnSwigluQuant")
        if rec == "situ_quantize":
            return ("dequant_situ_quant", "aclnnDequantSituQuant")
        if rec in {"dynamic_quantize", "index_query_quantize", "quantize"} or "quant" in rec:
            return ("dynamic_quant", "aclnnDynamicQuantV2")
    if fam == "grouped_gemm" or (fam == "gemm" and rec in {"grouped_output_a", "grouped_output_b"}):
        return _resolve_grouped_gemm_abi(has_quant, dtypes, meta_dict)
    if fam == "mla" and rec == "draft_context_mla_prolog_v3":
        return ("mla_prolog_v3", "aclnnMlaPrologV3WeightNz")
    if fam == "mla_prolog" or rec in {"mla_prolog_v2", "mla_prolog", "mla_preprocess"}:
        return ("mla_prolog_v2", "aclnnMlaPrologV2WeightNz")
    if fam == "compressed_attention" and rec == "aclnn_compressor":
        return ("mla_kv_compressor", "aclnnCompressor")
    if fam == "attention":
        return _resolve_attention_builder(rec, imp, meta_dict, phase=phase, local_shape=local_shape)
    if fam in {"lightning_indexer", "indexer"}:
        return _resolve_indexer_builder(fam, rec, imp)
    if fam in {"kv_cache_write", "cache_store"}:
        if rec in {"scatter_pa_kv_cache", "kv_store", "draft_context_kv_scatter"} or "kv" in rec:
            return ("scatter_pa_kv_cache", "aclnnScatterPaKvCache")
        if rec in {"qsa_index_cache_write", "index_store", "cann_keypool_cache_write"} or "index" in rec:
            return ("scatter_index_cache", "aclnnScatterNdUpdate")
    if fam == "topk":
        if rec == "moe_gating_topk":
            return ("moe_gating_topk_hash", "aclnnMoeGatingTopKHash") if "Hash" in imp else (
                "moe_gating_topk", "aclnnMoeGatingTopKSoftmaxV2"
            )
        return ("indexer_topk", "aclnnTopkV2")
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
        return ("megamoe_fused_mc2", "aclnnMegaMoe")
    if fam in _DENSE_GEMM_FAMILIES:
        return _resolve_dense_gemm_abi(fam, rec, has_quant, dtypes, meta_dict)
    if fam == "elementwise":
        return _resolve_elementwise_builder(rec, meta_dict)
    return None


def _resolve_mc2_builder(rec: str, imp: str, meta_dict: Mapping[str, Any]) -> tuple[str, str] | None:
    if int(meta_dict.get("mc2_mode") or 0) in {2, 3}:
        return ("megamoe_fused_mc2", "aclnnMegaMoe")
    native_kind = str(meta_dict.get("native_kind") or "")
    is_v2 = ("V2" in imp or "v2" in rec or native_kind.endswith("V2"))
    if "Dispatch" in imp or "dispatch" in rec or "Dispatch" in native_kind:
        return ("mc2_dispatch", "aclnnMoeDistributeDispatchV2") if is_v2 else (
            "mc2_dispatch_v3", "aclnnMoeDistributeDispatchV3"
        )
    if "Combine" in imp or "combine" in rec or "Combine" in native_kind:
        return ("mc2_combine", "aclnnMoeDistributeCombineV2") if is_v2 else (
            "mc2_combine_v3", "aclnnMoeDistributeCombineV3"
        )
    return None


def _resolve_alltoall_builder(fam: str, rec: str, imp: str, meta_dict: Mapping[str, Any]) -> tuple[str, str] | None:
    if int(meta_dict.get("mc2_mode") or 0) in {2, 3}:
        return ("megamoe_fused_mc2", "aclnnMegaMoe")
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
            return ("mc2_combine", "aclnnMoeDistributeCombineV2") if is_v2 else (
                "mc2_combine_v3", "aclnnMoeDistributeCombineV3"
            )
        return ("mc2_dispatch", "aclnnMoeDistributeDispatchV2") if is_v2 else (
            "mc2_dispatch_v3", "aclnnMoeDistributeDispatchV3"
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
    meta_dict: Mapping[str, Any], local_shape: Sequence[Any] | None,
) -> tuple[int, int]:
    """Resolve ``(head_dim, kv_heads)`` from structured attention metadata or local shape."""
    head_dim = int(meta_dict.get("head_dim") or 0)
    kv_heads = int(meta_dict.get("kv_heads") or meta_dict.get("key_heads") or 0)
    tv = meta_dict.get("attention_tensor_view")
    if isinstance(tv, Mapping):
        q_sh = tuple(int(x) for x in (tv.get("query_shape") or ()) if isinstance(x, int))
        k_sh = tuple(int(x) for x in (tv.get("key_shape") or tv.get("cache_head_shape") or ()) if isinstance(x, int))
        head_dim = head_dim or int(tv.get("head_dim") or (q_sh[-1] if len(q_sh) >= MIN_Q_VIEW_RANK_3D else 0))
        kv_heads = kv_heads or int(tv.get("kv_heads") or (k_sh[KV_HEAD_AXIS] if len(k_sh) >= 2 else 0))
    for gqa_key in ("gqa_decode", "gqa_prefill"):
        gqa = meta_dict.get(gqa_key)
        if isinstance(gqa, Mapping):
            head_dim = head_dim or int(gqa.get("head_dim") or 0)
            kv_heads = kv_heads or int(gqa.get("kv_heads") or 0)
    abi = meta_dict.get("native_attention_abi")
    if isinstance(abi, Mapping):
        head_dim = head_dim or int(abi.get("latent_width") or 0)
    if not head_dim and local_shape:
        dims = [int(d) for d in local_shape if isinstance(d, int) and not isinstance(d, bool) and d > 0]
        if len(dims) >= MIN_Q_VIEW_RANK_3D:
            head_dim = dims[-1]
    return head_dim, kv_heads


def _resolve_attention_builder(
    rec: str,
    imp: str,
    meta_dict: Mapping[str, Any],
    *,
    phase: str = "",
    local_shape: Sequence[Any] | None = None,
) -> tuple[str, str] | None:
    rec_low = rec.lower()
    imp_low = imp.lower()
    if rec == "aclnn_mixed_quant_sparse_flash_mla" or imp == "aclnnMixedQuantSparseFlashMla":
        return ("mixed_quant_sparse_mla", "aclnnMixedQuantSparseFlashMla")
    if rec in {"sparse_flash_attention", "dsa_sparse_attention"} or imp == "SparseFlashAttention":
        return ("sparse_flash_attention", "aclnnSparseFlashAttention")
    raw_is_prefill = meta_dict.get("is_prefill")
    eff_phase = str(phase or meta_dict.get("phase") or "").strip().lower()
    is_decode = (
        (raw_is_prefill is not None and int(raw_is_prefill) == 0)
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
        return ("absorbed_mla", "aclnnFusedInferAttentionScoreV4")
    if (
        str(meta_dict.get("cache_layout") or "") == "int8_fa3"
        or rec in {"gbsa_attention", "generic_block_sparse_attention", "block_sparse_attention"}
        or imp in {"aclnnBlockSparseAttention", "aclnnGenericBlockSparseAttention"}
        or "blocksparseattention" in imp_low
    ):
        return ("block_sparse_attention_c8", "aclnnGenericBlockSparseAttention")
    if imp.startswith("aclnnIncreFlashAttention"):
        return ("incre_flash_attention", "aclnnIncreFlashAttention")
    if (
        is_decode
        or rec == "fused_infer_attention"
        or imp.startswith("aclnnFusedInferAttentionScore")
    ):
        return ("fused_infer_attention", "aclnnFusedInferAttentionScore")
    if rec in {"flash_attention", "flash_attention_prefill"}:
        return ("fusion_attention", "aclnnFlashAttentionVarLenScoreV2")
    if "flash" in rec_low or "attention" in rec_low:
        return ("fused_infer_attention", "aclnnFusedInferAttentionScore")
    return None


def _resolve_indexer_builder(fam: str, rec: str, imp: str) -> tuple[str, str] | None:
    if fam == "lightning_indexer" and rec == "bf16_lightning_indexer_v2":
        return ("lightning_indexer", "aclnnLightningIndexerV2")
    if rec == "cann_pool_key_indexer" or imp == "PoolKeyIndexer":
        return ("pool_key_indexer", "aclnnPoolKeyIndexer")
    if rec in {"quant_lightning_indexer", "index_scores", "index_online_topk", "lightning_indexer"} or "index" in rec:
        return ("lightning_indexer", "aclnnQuantLightningIndexerV2")
    return None


def _resolve_routing_builder(rec: str, meta_dict: Mapping[str, Any]) -> tuple[str, str] | None:
    if rec == "moe_init_routing_v3" or rec == "moe_init_routing":
        return ("moe_init_routing", "aclnnMoeInitRoutingV3")
    if rec == "route_pack":
        return ("moe_token_permute", "aclnnMoeTokenPermute")
    if rec == "router_weight_gather":
        return ("strided_gather", "aclnnGatherElements")
    if rec == "route_unpack":
        return ("megamoe_fused_mc2", "aclnnMegaMoe") if int(meta_dict.get("mc2_mode") or 0) == 3 else (
            "moe_token_unpermute", "aclnnMoeTokenUnpermute"
        )
    return None


def _resolve_recurrent_builder(fam: str, rec: str, imp: str, meta_dict: Mapping[str, Any]) -> tuple[str, str] | None:
    if fam == "gdn_prefill" and rec == "gdn_phase6_arch22":
        return ("chunk_gated_delta_rule", "aclnnChunkGatedDeltaRuleFwd")
    if fam == "recurrent_vector":
        if "recover_ssm" in rec or bool(meta_dict.get("recover_ssm")):
            return ("recurrent_gdn_recover_ssm", "aclnnRecurrentGatedDeltaRule")
        return ("recurrent_gated_delta_rule", "aclnnRecurrentGatedDeltaRule")
    if fam in {"recurrent_scan", "kda_recurrent"}:
        if rec in {"vllm_ascend_recurrent_kda_arch22", "vllm_ascend_recurrent_kda_arch35"} or imp == "RecurrentKda":
            return ("fused_recurrent_kda", "aclnnRecurrentKda")
        if "gdn_state_contract" in meta_dict or "pcp_segment" in meta_dict:
            return ("chunk_gated_delta_rule", "aclnnChunkGatedDeltaRuleFwd")
        if rec.startswith("recurrent_scan") or rec in {"chunk_kda_fwd", "chunk_kda_fwd_arch22"} or fam == "kda_recurrent":
            return ("chunk_kda_fwd", "aclnnChunkKdaFwd")
    if fam == "recurrent_local":
        if rec.startswith("chunk_products"):
            return ("kda_chunk_products", "aclnnChunkKdaFwdPrepare")
        if rec.startswith("wy_transform"):
            return ("kda_wy_transform", "recompute_w_u_fwd_kernel")
    if fam == "recurrent_output" and rec.startswith("recurrent_output"):
        return ("kda_chunk_output", "aclnnChunkKdaFwdFinalize")
    return None


def _resolve_mhc_builder(rec: str) -> tuple[str, str] | None:
    if rec in {"hc_pre_fused", "hc_pre", "hc_pre_mix"}:
        return ("hc_pre", "aclnnHcPre")
    if rec in {"hc_post_fused", "hc_post", "hc_post_mix"}:
        return ("hc_post", "aclnnHcPost")
    if rec in {"hc_combine_norm", "hc_combine_rmsnorm"}:
        return ("hc_combine_norm", "_hc_combine_norm_kernel")
    if rec == "mc2_routed_expert_program":
        return ("megamoe_fused_mc2", "aclnnMegaMoe")
    if rec in {"hc_inverse_rms", "hc_normalize_scale_bias_gate", "hc_sinkhorn", "hc_gate_mix", "hc_combine"}:
        return ("mhc_stream_mix", f"mhc_{rec}_kernel")
    if rec == "hc_final_collapse_mix":
        return ("mhc_stream_mix", "mhc_hc_combine_kernel")
    return None


def _resolve_elementwise_builder(
    rec: str, meta_dict: Mapping[str, Any] | None = None,
) -> tuple[str, str] | None:
    if rec == "short_convolution":
        return ("causal_conv1d_update", "aclnnCausalConv1dUpdate")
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
        return ("vector_add", "aclnnAdd")
    if rec in {"muls_add", "moe_muls_add"}:
        return ("muls_add", "muls_add_kernel")
    if rec in _ELEMENTWISE_MUL_GATE_RECIPES:
        return ("vector_mul_gate", "aclnnMul")
    if rec in {"gdn_packed_prepare", "candidate_blocks", "candidate_pack"}:
        return ("vector_pack_indices", "aclnnIndexSelect")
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
    if "csrc" in kb or "vllm_ascend" in kb:
        return "vllm_ascend_csrc"
    if builder in COLLECTIVE_BUILDERS or str(upstream_abi).lower().startswith(("hccl", "hcom")):
        return "hccl_mc2"
    low_abi = str(upstream_abi or "").lower()
    if low_abi in {"_remap_sort", "_prepare_local_sort_inputs"} or any(
        marker in low_abi for marker in _TRITON_ABI_MARKERS
    ):
        return "triton"
    if any(low_abi.startswith(marker) for marker in _TORCH_NPU_ABI_MARKERS):
        return "torch_npu"
    return "cann_aclnn"


def resolve_fabric_collective_abi(collective_op: str) -> tuple[str, str]:
    """Resolve ``(builder_id, upstream_abi)`` for a fabric collective."""
    try:
        return _schema_resolve_fabric_collective_abi(collective_op)
    except ModelingError as exc:
        raise BenchTopologyError(str(exc)) from exc


_ONBOARDING_FAMILY_DEFAULTS: Mapping[str, tuple[str, str]] = {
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
}

_BUILDER_REGISTRY_ABI_IDS: Mapping[str, tuple[str, ...]] = {
    "absorbed_mla": ("aclnnFusedInferAttentionScore",),
    "lightning_indexer": ("aclnnLightningIndexer", "aclnnQuantLightningIndexerV2"),
    "rms_norm": ("torch_npu.npu_rms_norm",),
    "add_rms_norm": ("torch_npu.npu_add_rms_norm", "AddRmsNormBias"),
    "layer_norm": ("_layer_norm_fwd_1pass_kernel_npu",),
    "swiglu": ("aclnnSwiGlu",),
    "rotary_embedding": ("torch_npu.npu_rotary_mul",),
    "matmul": ("aclnnMatmul",),
    "grouped_matmul": ("aclnnGroupedMatmul",),
    "moe_init_routing": ("torch_npu.npu_moe_init_routing_v2",),
    "kv_compress_epilog": ("aclnnKvRmsNormRopeCacheV2",),
    "dcp_lse_attention_merge": ("aclnnRingAttentionUpdateV2",),
    "all_gather": ("hcom_allGather",),
    "all_reduce": ("hcom_allReduce",),
    "all_to_all": ("hcom_alltoall", "hcom_alltoallv"),
    "all_to_all_v": ("hcom_alltoallv", "hcom_alltoall"),
    "reduce_scatter": ("hcom_reduceScatter",),
    "dcp_query_pack": ("_q_gather_prep_head_major_kernel",),
    "dcp_output_pack": ("_pack_dcp_output_lse_kernel", "_pack_dcp_output_lse_batched_kernel"),
}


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
        cands = ("aclnnQuantLightningIndexerV2", "aclnnLightningIndexer")
    reg = default_abi_registry()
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
    raw_meta: Mapping[str, Any],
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
        s_cnt = len(reqs) if reqs else seqs_val
        tokens = sum(int(q) for q, _ in reqs) if reqs else (int(dims[0]) if dims else 0)
        seq_len = max((int(q) + int(c) for q, c in reqs), default=max(1, int(kv_length or tokens)))
        q_len = max((int(q) for q, _ in reqs), default=max(1, tokens // max(1, s_cnt)))
        heads = int(gqa.get("query_heads") or 1)
        return {
            "tokens": tokens, "sequences": s_cnt, "q_len": q_len, "kv_len": seq_len,
            "is_prefill": is_prefill, "heads": heads,
            "kv_heads": int(gqa.get("kv_heads") or heads),
            "seq_len": seq_len, "head_dim": int(gqa.get("head_dim") or DEFAULT_HEAD_DIM),
        }
    mla = raw_meta.get("paged_mla_geometry")
    if isinstance(mla, Mapping):
        kvs, ctxs = mla.get("kv_lengths") or (), mla.get("contexts") or ()
        s_cnt = len(kvs) or len(ctxs) or int(mla.get("active_sequence_count") or 0) or seqs_val
        tokens = int(mla.get("tokens") or (dims[0] if dims else s_cnt))
        heads = int(mla.get("logical_heads") or mla.get("heads") or mla.get("query_heads") or 1)
        kv_heads = int(mla.get("kv_heads") or MLA_ABSORBED_KV_HEADS)
        seq_len = (
            max((int(v) for v in kvs), default=1) if kvs
            else (
                int(mla.get("kv_len")) if mla.get("kv_len")
                else max((int(c) + 1 for c in ctxs), default=max(1, int(kv_length or 1)))
            )
        )
        abi = raw_meta.get("native_attention_abi")
        latent = int(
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
        s_cnt = len(seqs) or len(kvs) or seqs_val
        tokens = sum(int(q) for q, _ in seqs) if seqs else int(idx.get("query") or (dims[0] if dims else 0))
        seq_len = (
            max((int(q) + int(c) for q, c in seqs), default=1) if seqs
            else (
                max((int(v) for v in kvs), default=1) if kvs
                else (
                    int(idx.get("kv_len")) if idx.get("kv_len")
                    else max(1, int(idx.get("query") or 0) + int(idx.get("context") or 0) or int(kv_length or 1))
                )
            )
        )
        q_len = max((int(q) for q, _ in seqs), default=max(1, tokens // max(1, s_cnt)))
        return {
            "tokens": tokens, "sequences": s_cnt, "q_len": q_len, "kv_len": seq_len,
            "is_prefill": is_prefill,
            "heads": int(idx.get("heads") or idx.get("query_heads") or 1),
            "kv_heads": int(idx.get("kv_heads") or MLA_ABSORBED_KV_HEADS),
            "seq_len": seq_len,
            "head_dim": int(idx.get("latent") or idx.get("head_dim") or MLA_LATENT_DIM),
        }
    tv = raw_meta.get("attention_tensor_view")
    if isinstance(tv, Mapping):
        q_sh = tuple(int(x) for x in (tv.get("query_shape") or ()) if isinstance(x, int))
        k_sh = tuple(int(x) for x in (tv.get("key_shape") or tv.get("cache_head_shape") or ()) if isinstance(x, int))
        kvs = tv.get("kv_lengths") or ()
        s_cnt = len(kvs) or int(tv.get("sequences") or 0) or seqs_val
        tokens = int(tv.get("tokens") or (q_sh[0] if q_sh else (int(dims[0]) if dims else 0)))
        heads = int(tv.get("heads") or tv.get("query_heads") or (q_sh[1] if len(q_sh) >= 2 else 1))
        head_dim = int(tv.get("head_dim") or (q_sh[-1] if len(q_sh) >= MIN_Q_VIEW_RANK_3D else DEFAULT_HEAD_DIM))
        kv_heads = int(tv.get("kv_heads") or tv.get("num_kv_heads") or (k_sh[KV_HEAD_AXIS] if len(k_sh) >= 2 else 1))
        seq_len = (
            max((int(v) for v in kvs), default=1) if kvs else (
                int(tv.get("kv_len") or tv.get("seq_len")) if (tv.get("kv_len") or tv.get("seq_len")) else (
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
    heads = int(raw_meta.get("heads") or (
        dims[2] if len(dims) >= MIN_Q_VIEW_RANK_4D else (dims[1] if len(dims) > 1 else 1)
    ))
    seq_len = (
        int(kv_length) if kv_length is not None else (
            int(dims[1]) if len(dims) >= MIN_Q_VIEW_RANK_4D
            else int(raw_meta.get("seq_len") or (dims[2] if len(dims) > 2 else max(1, tokens)))
        )
    )
    return {
        "tokens": tokens, "sequences": seqs_val, "q_len": max(1, tokens // seqs_val),
        "kv_len": seq_len, "is_prefill": is_prefill, "heads": heads,
        "kv_heads": int(raw_meta.get("key_heads") or heads), "seq_len": seq_len,
        "head_dim": int(dims[3]) if len(dims) > MIN_Q_VIEW_RANK_3D else int(raw_meta.get("head_dim") or DEFAULT_HEAD_DIM),
    }


def _inter_link_groups(links: Sequence[Any], rank_node: Mapping[int, int]) -> list[list[list[int]]]:
    strict_groups: list[list[list[int]]] = []
    generic_groups: list[list[list[int]]] = []
    for lnk in links:
        text = (
            f"{lnk.get('channel', '')} {lnk.get('name', '')}" if isinstance(lnk, Mapping)
            else f"{getattr(lnk, 'channel', '')} {getattr(lnk, 'name', '')}"
        ).lower()
        raw_members = lnk.get("members", ()) if isinstance(lnk, Mapping) else getattr(lnk, "members", ())
        members = sorted({int(r) for r in (raw_members or ()) if int(r) in rank_node})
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
    hardware: Mapping[str, Any], machine: Any | None,
) -> tuple[list[list[int]], list[list[int]], list[list[list[int]]], bool, set[int] | None]:
    if machine is not None:
        dies = list(getattr(machine, "dies", ()) or ())
        node_ids = sorted({int(getattr(d, "node", 0)) for d in dies})
        pkg_keys = sorted({(int(getattr(d, "node", 0)), int(getattr(d, "package", 0))) for d in dies})
        by_node = [sorted(int(d.rank) for d in dies if int(getattr(d, "node", 0)) == n) for n in node_ids]
        by_pkg = [
            sorted(int(d.rank) for d in dies if (int(getattr(d, "node", 0)), int(getattr(d, "package", 0))) == k)
            for k in pkg_keys
        ]
        rank_node = {int(d.rank): int(getattr(d, "node", 0)) for d in dies}
        inter = _inter_link_groups(list(getattr(machine, "links", ()) or ()), rank_node)
        return by_node, by_pkg, inter, bool(inter), {int(d.rank) for d in dies}
    raw_by_node = hardware.get("ranks_by_node")
    raw_by_pkg = hardware.get("package_ranks")
    raw_ranks = hardware.get("ranks")
    avail = {int(r) for r in raw_ranks} if raw_ranks is not None else None
    if raw_by_node is not None:
        by_node = [[int(r) for r in grp] for grp in raw_by_node]
        by_pkg = [[int(r) for r in grp] for grp in (raw_by_pkg or ())]
        rank_node = {r: idx for idx, grp in enumerate(by_node) for r in grp}
        declared_links = hardware.get("declared_links")
        inter = _inter_link_groups(declared_links, rank_node) if declared_links is not None else []
        has_inter = bool(inter) if declared_links is not None else bool(hardware.get("has_inter_node_link", len(by_node) >= 2))
        if avail is None:
            avail = {r for grp in by_node for r in grp}
        return by_node, by_pkg, inter, has_inter, avail
    return [], [], [], bool(hardware.get("has_inter_node_link", True)), avail


def fabric_route_ranks(
    route: str,
    participants: int,
    hardware: Mapping[str, Any],
    *,
    available_ranks: Sequence[int] | None = None,
    machine: Any | None = None,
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
    hardware: Mapping[str, Any],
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
    declared_nodes = len(by_node) if by_node else int(hardware.get("nodes") or 1)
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


def is_ladder_kv_node(node: Mapping[str, Any]) -> bool:
    fam = str(node.get("family") or "")
    if fam in LADDER_KV_FAMILIES:
        return True
    meta = dict((node.get("operator") or {}).get("metadata") or {})
    return str(meta.get("group_axis") or "") in {"cp", "pcp"}


def resolve_collective_cosets(
    topology: Any, metadata: Mapping[str, Any], stage: int = 0,
) -> list[list[int]]:
    """Resolve all physical rank cosets across every internal and ``external_dp`` replica."""
    if topology is None:
        raise BenchTopologyError("collective_topology_missing")
    raw_axis = str(metadata.get("group_axis") or "tp").strip()
    axis = "cp" if raw_axis == "dcp" else raw_axis
    stage_idx = int(stage)
    parallel = getattr(topology, "parallel", None)
    dp = max(1, int(getattr(parallel, "dp", 1) or 1))
    ext_dp = max(1, int(getattr(parallel, "external_dp", 1) or 1))
    pp = max(1, int(getattr(parallel, "pp", 1) or 1))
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


def _resolve_dp_cosets(topology: Any, ext_dp: int, dp: int, stage_idx: int) -> list[list[int]]:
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


def _resolve_pp_cosets(topology: Any, total_dp: int, pp: int) -> list[list[int]]:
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
    topology: Any, metadata: Mapping[str, Any], stage: int = 0, *, rank: int | None = None,
) -> list[int] | None:
    """Return the coset matching declared ``group_ranks`` or physical ``rank``."""
    if topology is None:
        return None
    cosets = resolve_collective_cosets(topology, metadata, stage)
    declared = metadata.get("group_ranks")
    meta_rank = metadata.get("physical_rank")
    if meta_rank is None:
        meta_rank = metadata.get("rank")
    if declared is not None:
        members = tuple(int(r) for r in declared)
        matched = next((grp for grp in cosets if len(grp) == len(members) and set(grp) == set(members)), None)
        if matched is None:
            raise BenchTopologyError(f"collective_declared_group_unmatched:declared={list(members)},cosets={cosets}")
        if meta_rank is not None and int(meta_rank) not in matched:
            raise BenchTopologyError(f"collective_metadata_rank_not_in_declared_group:rank={meta_rank},declared={list(members)}")
        if rank is not None and int(rank) not in matched:
            raise BenchTopologyError(f"collective_rank_not_in_declared_group:rank={rank},declared={list(members)}")
        return list(matched)
    target = int(rank) if rank is not None else int(meta_rank if meta_rank is not None else 0)
    chosen = next((grp for grp in cosets if target in grp), None)
    if chosen is None:
        raise BenchTopologyError(f"collective_rank_not_in_cosets:rank={target},stage={stage},cosets={cosets}")
    return list(chosen)


def collapse_device_kernel_groups(
    nodes: Sequence[Mapping[str, Any]],
    subgraphs: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collapse multi-phase ``device_kernel_group`` records into one physical invocation."""
    buckets: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for node in nodes:
        if str(node.get("family") or "") in CONTROL_FAMILIES:
            continue
        dkg = dict((node.get("operator") or {}).get("metadata") or {}).get("device_kernel_group")
        if isinstance(dkg, Mapping) and dkg.get("id"):
            gkey = (int(node.get("replica", 0)), int(node.get("stage", 0)), int(node.get("layer", -1)), str(dkg["id"]))
            buckets.setdefault(gkey, []).append(node)
    if not buckets:
        return [dict(n) for n in nodes], [dict(s) for s in subgraphs]
    alias: dict[str, str] = {}
    collapsed_by_owner: dict[str, dict[str, Any]] = {}
    removed_ids: set[str] = set()
    for members in buckets.values():
        owner = next(
            (m for m in reversed(members)
             if dict(dict((m.get("operator") or {}).get("metadata") or {}).get("device_kernel_group") or {}).get("exit")),
            members[-1],
        )
        owner_id = str(owner["node_id"])
        member_ids = {str(m["node_id"]) for m in members}
        for mid in member_ids:
            alias[mid] = owner_id
            if mid != owner_id:
                removed_ids.add(mid)
        ext_deps = list(dict.fromkeys(
            str(d) for m in members for d in (m.get("deps") or ()) if str(d) not in member_ids
        ))
        work: dict[str, Any] = {
            k: sum(float((m.get("physical_work") or {}).get(k, 0.0)) for m in members)
            for k in ("flops", "hbm_bytes", "mte2_bytes", "mte3_bytes", "vector_ops", "link_bytes")
        }
        mflops: dict[str, float] = {}
        rwork: dict[str, float] = {}
        for m in members:
            for dt, val in dict((m.get("physical_work") or {}).get("matrix_flops") or {}).items():
                mflops[str(dt)] = mflops.get(str(dt), 0.0) + float(val)
            for rk, val in dict((m.get("physical_work") or {}).get("resource_work") or {}).items():
                rwork[str(rk)] = rwork.get(str(rk), 0.0) + float(val)
        work.update(matrix_flops=mflops, resource_work=rwork, launches=1)
        op_copy = dict(owner.get("operator") or {})
        meta_copy = dict(op_copy.get("metadata") or {})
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
    out_nodes: list[dict[str, Any]] = []
    for node in nodes:
        nid = str(node["node_id"])
        if nid in removed_ids:
            continue
        rec = dict(collapsed_by_owner.get(nid, node))
        rec["deps"] = list(dict.fromkeys(
            alias.get(str(d), str(d)) for d in (rec.get("deps") or ()) if alias.get(str(d), str(d)) != nid
        ))
        out_nodes.append(rec)
    out_subs = [
        {**dict(sub), "node_ids": list(dict.fromkeys(alias.get(str(nid), str(nid)) for nid in (sub.get("node_ids") or ())))}
        for sub in subgraphs
    ]
    return out_nodes, out_subs


def slot_plan_for(experts: int, ep: int, *, redundant: int = 0) -> Any:
    """Resolve an ``ExpertSlotPlan`` for ``experts`` across ``ep`` ranks."""
    if ep <= 0:
        raise PlanError(f"expert_slot_ep_invalid:{ep}")
    return expert_slot_plan(
        None,
        SimpleNamespace(num_experts=int(experts), index=0),
        SimpleNamespace(ep=int(ep), redundant_experts_per_rank=int(redundant)),
    )


def expert_bank_bytes(model: Any, parallel: Mapping[str, Any], *, slots: Any = None) -> dict[str, Any] | None:
    """Resident routed-expert bank aligned with ``expert_slot_plan`` padded/redundant slots."""
    experts = int(model.num_experts)
    if experts <= 0:
        return None
    ep = int(parallel["ep"])
    redundant = int(parallel.get("redundant_experts_per_rank") or 0)
    resolved = slots if slots is not None else slot_plan_for(experts, ep, redundant=redundant)
    local_base = int(resolved.base_slots_by_rank[0])
    local_extra = int(resolved.redundant_slots_by_rank[0])
    local_total = len(resolved.expert_ids_by_rank[0])
    padded_slots = ep * local_base - experts
    intermediate = int(model.moe_intermediate_size) or max(
        (int(plan.moe_intermediate_size) for plan in model.layer_plans), default=0,
    )
    fmt = str(model.quant.expert_weight_format)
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
    slots: Any = None,
) -> dict[str, Any]:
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


def collective_group_size(metadata: Mapping[str, Any], parallel: Mapping[str, Any]) -> int:
    """Resolve the physical group size of a collective from its ``group_axis``."""
    explicit = int(metadata.get("group_size") or metadata.get("participants") or 0)
    if explicit > 0:
        return explicit
    axis = str(metadata.get("group_axis") or "tp")
    tp = int(parallel.get("tp") or 1)
    pcp = int(parallel.get("pcp") or 1)
    dcp = int(parallel.get("dcp") or parallel.get("cp") or 1)
    ep = int(parallel.get("ep") or 1)
    dp = int(parallel.get("dp") or 1)
    pp = int(parallel.get("pp") or 1)
    raw_etp = parallel.get("expert_tp")
    etp = (
        int(raw_etp) if raw_etp is not None
        else (tp if ep <= 1 else (tp // ep if ep <= tp and tp % ep == 0 else 1))
    )
    axis_sizes = {"tp": tp, "ep": ep, "pcp": pcp, "cp": dcp, "dcp": dcp, "dp": dp, "pp": pp, "etp": etp}
    return max(1, int(axis_sizes.get(axis, tp)))


def declared_implementation(metadata: Mapping[str, Any]) -> str:
    """Return an explicitly declared implementation/ABI from metadata, or empty."""
    for key in ("native_kind", "native_implementation", "kernel", "kernel_name", "implementation", "caller_implementation"):
        value = metadata.get(key)
        if isinstance(value, str) and value and value not in {"static", "declared"}:
            return value
    binding = metadata.get("implementation_binding")
    if isinstance(binding, Mapping):
        for key in ("implementation", "selector", "program_recipe"):
            if binding.get(key):
                return str(binding[key])
    return ""


def display_name(family: Any, recipe: Any, fallback: str = "") -> str:
    """Human-readable display label (never certified as an upstream ABI)."""
    return f"{family or 'operator'}:{recipe or fallback}"


def _collective_nbytes(operator: Mapping[str, Any], metadata: Mapping[str, Any], dtype: Any) -> int | None:
    for key in ("nbytes", "payload_bytes", "peer_bytes"):
        value = metadata.get(key)
        if type(value) is int and value > 0:
            return value
    elements = 1
    for value in operator.get("launch_shape") or operator.get("local_shape") or ():
        if type(value) is not int:
            return None
        elements *= value
    return elements * ELEMENT_BYTES.get(str(dtype), 4)


def _v1_shape_dims(
    family: str,
    builder: str,
    operator: Mapping[str, Any],
    metadata: Mapping[str, Any],
    parallel: Mapping[str, Any],
    *,
    raw_meta: Mapping[str, Any] | None = None,
    batch: int = 1,
    kv_length: int | None = None,
    phase: str = "decode",
) -> dict[str, int]:
    local = [int(v) for v in (operator.get("local_shape") or ()) if type(v) is int]
    dims = local or [int(v) for v in (operator.get("launch_shape") or ()) if type(v) is int]
    groups = metadata.get("matrix_group_rows") or ()
    shape: dict[str, Any] = {}
    if builder in {"matmul", "quant_matmul", "all_gather_matmul", "matmul_reduce_scatter"} or (
        family in _DENSE_GEMM_FAMILIES and len(dims) >= 2
    ):
        shape = {"m": dims[0], "n": dims[1], "k": dims[2]} if len(dims) >= 3 else ({"m": dims[0], "k": dims[-1]} if dims else {})
        return {k: int(v) for k, v in shape.items() if v is not None}
    if builder in {"grouped_matmul", "grouped_matmul_swiglu_quant"}:
        shape = {
            "m": dims[0] if dims else 0,
            "n": dims[1] if len(dims) > 1 else 0,
            "k": dims[2] if len(dims) > 2 else 0,
            "e": int(metadata.get("num_experts") or len(groups) or metadata.get("matrix_groups") or 0),
        }
        return {k: int(v) for k, v in shape.items() if v is not None}
    if builder in {
        "fusion_attention", "fused_infer_attention", "incre_flash_attention",
        "absorbed_mla", "sparse_flash_attention", "mixed_quant_sparse_mla", "block_sparse_attention_c8",
    }:
        shape = attention_shape_dims(
            raw_meta if raw_meta is not None else metadata, dims,
            sequences=batch, kv_length=kv_length, phase=phase,
        )
        return {k: int(v) for k, v in shape.items() if v is not None}
    if builder in _LIGHTNING_INDEXER_BUILDERS:
        src_meta = raw_meta if raw_meta is not None else metadata
        shape = _lightning_indexer_shape_dict(
            dims, src_meta,
            concurrency=batch, q_len_step=1, local_kv=max(1, int(kv_length or 1)),
            kv_block_size=int(src_meta.get("kv_block_size") or DEFAULT_CACHE_BLOCK_SIZE),
            model_spec=None,
        )
        return {k: int(v) for k, v in shape.items() if v is not None}
    if builder == "vocab_embedding":
        src_meta = raw_meta if raw_meta is not None else metadata
        shape = _vocab_embedding_shape_dict(dims, src_meta, concurrency=batch, q_len_step=1, model_spec=None)
        return {k: int(v) for k, v in shape.items() if v is not None}
    if builder in {"topk", "moe_gating_topk", "moe_gating_topk_hash", "moe_init_routing"}:
        shape = {"tokens": dims[0] if dims else 0, "e": int(metadata.get("num_experts") or 0), "top_k": int(metadata.get("top_k") or 0)}
        return {k: int(v) for k, v in shape.items() if v is not None}
    if builder in COLLECTIVE_BUILDERS:
        shape = {"bytes": _collective_nbytes(operator, metadata, operator.get("dtype")), "group_size": collective_group_size(metadata, parallel)}
        return {k: int(v) for k, v in shape.items() if v is not None}
    src_meta = raw_meta if raw_meta is not None else metadata
    if dims:
        shape = _structured_nd_shape_dict(
            dims,
            builder,
            recipe=str(operator.get("recipe") or ""),
            meta_dict=src_meta,
            concurrency=batch,
            q_len_step=1,
        )
    return {k: int(v) for k, v in shape.items() if v is not None}


def build_v1_node_fields(
    *,
    node_id: str,
    family: Any,
    recipe: Any,
    operator: Mapping[str, Any],
    metadata: Mapping[str, Any],
    deps: Sequence[Any],
    outputs: Sequence[Any],
    parallel: Mapping[str, Any],
    model_id: str = "",
    layer_idx: int = MISSING_LAYER,
    topology: Any = None,
    stage_idx: int = 0,
    replica_idx: int = 0,
    batch: int = 1,
    kv_length: int | None = None,
    phase: str = "decode",
) -> dict[str, Any]:
    """Build one ``mindie-bench-subgraph-node/1`` record preserving ABI separation & cosets."""
    raw_meta = dict(operator.get("metadata") or {})
    dtype = str(operator.get("dtype") or "")
    raw_layout = str(operator.get("layout") or "").strip()
    layout = "contiguous" if raw_layout in {"", "declared"} else raw_layout
    decl_impl = declared_implementation(raw_meta)
    disp_name = display_name(family, recipe, str(recipe or family or "operator"))
    dtypes = [d for d in (dtype, str(raw_meta.get("output_dtype") or ""), str(raw_meta.get("activation_format") or "")) if d]
    builder, upstream_abi = resolve_builder_strict(
        str(family or ""), str(recipe or ""), decl_impl, dtypes, raw_meta,
        model_id=model_id, layer_idx=int(layer_idx), local_shape=tuple(operator.get("local_shape") or ()),
        phase=str(phase),
    )
    kind = (
        "boundary" if str(family or "") in CONTROL_FAMILIES
        else ("collective" if builder in COLLECTIVE_BUILDERS else "operator")
    )
    collective = builder in COLLECTIVE_BUILDERS
    topo_meta = {**metadata, **{k: raw_meta[k] for k in ("group_ranks", "physical_rank", "rank") if k in raw_meta}}
    cosets = resolve_collective_cosets(topology, topo_meta, stage_idx) if (collective and topology is not None) else None
    granks: list[int] | None = None
    if cosets is not None:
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
    realization = metadata.get("routing_realization")
    group = (
        list(realization.get("local_expert_rows") or ())
        if isinstance(realization, Mapping) and realization.get("local_expert_rows")
        else metadata.get("matrix_group_rows")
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
        "dtype": dtype or "fp32",
        "layout": layout,
        "output_dtype": str(metadata.get("output_dtype") or dtype or "fp32"),
        "group_list_type": 1,
        "shape": shape,
        "inputs": [str(v) for v in deps],
        "outputs": [str(v) for v in outputs],
        "implementation": decl_impl or upstream_abi,
        "implementation_source": "metadata" if decl_impl else "builder_upstream_abi",
        "kernel": str(metadata.get("kernel") or metadata.get("native_kind") or upstream_abi),
        "group_list": [int(v) for v in group] if group else None,
        "per_token_scale": bool(metadata["per_token_scale"]) if "per_token_scale" in metadata else None,
        "format_code": FRACTAL_NZ_FORMAT_CODE if layout == "FRACTAL_NZ" else None,
        "nbytes": _collective_nbytes(operator, metadata, dtype) if collective else None,
        "group_size": gsize,
        "group": str(metadata.get("group_axis") or metadata.get("collective") or "tp") if collective else None,
        **({"group_ranks": granks, "group_cosets": cosets} if granks else {}),
    }


def _hardware_machine_direct(sku: str) -> tuple[Hardware, Device]:
    """Materialize a pure ``Hardware`` machine from Ascend profiles with zero model probes (AG014)."""
    resolved_sku = resolve_hardware_sku(sku)
    profile = ascend_profiles().get(resolved_sku)
    if profile is None:
        raise ModelingError(f"unknown_ascend_sku:{sku}")
    dies_per_pkg = max(1, int(profile.get("dies_per_package") or 1))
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


def build_hardware_view(sku: str, structure_sku: str | None = None) -> dict[str, Any]:
    """Return a neutral hardware topology summary without probing any catalog model (AG014)."""
    resolved_sku = resolve_hardware_sku(sku)
    machine, die = _hardware_machine_direct(resolved_sku)
    l2_bytes = int(dict(die.buffers).get("l2", 0))
    cold_ring = FABRIC_COLD_RING_FACTOR * l2_bytes
    node_ids = sorted({int(getattr(d, "node", 0)) for d in machine.dies})
    pkg_keys = sorted({(int(getattr(d, "node", 0)), int(getattr(d, "package", 0))) for d in machine.dies})
    rank_node = {int(d.rank): int(getattr(d, "node", 0)) for d in machine.dies}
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
        "ranks_by_node": [sorted(int(d.rank) for d in machine.dies if int(getattr(d, "node", 0)) == n) for n in node_ids],
        "package_ranks": [
            sorted(int(d.rank) for d in machine.dies if (int(getattr(d, "node", 0)), int(getattr(d, "package", 0))) == k)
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


def build_fabric_cases(hardware: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Generate physical interconnect probe cases matching realized routes on ``hardware``."""
    routes = [
        r for r in FABRIC_ROUTES
        if (r != "intra_package_die" or int(hardware["dies_per_package"]) >= 2)
        and (r != "intra_node_hccs" or int(hardware["dies_per_node"]) // max(1, int(hardware["dies_per_package"])) >= 2)
        and (r != "inter_node_roce" or (int(hardware.get("nodes") or 1) >= 2 and bool(hardware.get("has_inter_node_link", True))))
    ]
    cases: list[dict[str, Any]] = []
    for collective_op in FABRIC_COLLECTIVES:
        builder, upstream_abi = resolve_fabric_collective_abi(collective_op)
        for route in routes:
            participants = FABRIC_PARTICIPANTS[route]
            ranks = fabric_route_ranks(route, participants, hardware)
            for payload in FABRIC_LADDER_BYTES:
                split: PlanSplit = "heldout" if int(payload) in HELDOUT_FABRIC_BYTES else "train"
                node = {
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
    return min(cands, key=lambda v: (abs(v - clamped), v))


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
    tp = max(1, int(getattr(parallel, "tp", 1) or 1))
    dcp = max(1, int(getattr(parallel, "dcp", getattr(parallel, "cp", 1)) or 1))
    pcp = max(1, int(getattr(parallel, "pcp", 1) or 1))
    cp_total = max(1, dcp * pcp)
    kv_b_per_tok = 0.0
    ub_b_per_pos = 0.0
    local_kv_heads = 1
    sparse_topk: int | None = None
    kv_dt = str(getattr(getattr(model, "quant", None), "kv_dtype", "") or "bf16")
    kv_elem_b = max(1.0, float(dtype_bytes(kv_dt)))
    pspec = ParallelSpec(
        dp=max(1, int(getattr(parallel, "dp", 1) or 1)),
        tp=tp,
        ep=max(1, int(getattr(parallel, "ep", 1) or 1)),
        pp=max(1, int(getattr(parallel, "pp", 1) or 1)),
        dcp=dcp,
        pcp=pcp,
    )
    probe_blk = DEFAULT_CACHE_BLOCK_SIZE

    for lp in plans:
        attn = str(getattr(lp, "attention", "gqa") or "gqa")
        if attn == "mla":
            latent = max(1, int(getattr(lp, "kv_lora_rank", MLA_LATENT_DIM) or MLA_LATENT_DIM))
            rope = max(0, int(getattr(lp, "qk_rope_head_dim", MLA_ROPE_DIM) or MLA_ROPE_DIM))
            comp_bytes = (latent + rope) * kv_elem_b
            kv_b_per_tok = max(kv_b_per_tok, comp_bytes / float(cp_total))
            heads_loc = max(1, int(getattr(lp, "num_heads", 16) or 16) // tp)
            ub_b_per_pos = max(ub_b_per_pos, float(heads_loc * UB_SCORE_ELEM_BYTES + comp_bytes))
            local_kv_heads = max(local_kv_heads, 1)
        elif attn in {"gqa", "mha", "swa"}:
            n_kv = max(1, int(getattr(lp, "num_kv_heads", 1) or 1))
            h_dim = max(1, int(getattr(lp, "head_dim", DEFAULT_HEAD_DIM) or DEFAULT_HEAD_DIM))
            loc_kv = max(1, n_kv // min(tp, n_kv))
            local_kv_heads = max(local_kv_heads, loc_kv)
            tok_bytes = 2.0 * float(loc_kv * h_dim) * kv_elem_b / float(cp_total)
            kv_b_per_tok = max(kv_b_per_tok, tok_bytes)
            n_q = max(1, int(getattr(lp, "num_heads", loc_kv) or loc_kv))
            heads_loc = max(1, n_q // tp)
            ub_b_per_pos = max(ub_b_per_pos, float(heads_loc * UB_SCORE_ELEM_BYTES) + tok_bytes)
        c1 = layer_cache_components(model, lp, pspec, probe_blk, capacity_padded=False)
        c2 = layer_cache_components(model, lp, pspec, 2 * probe_blk, capacity_padded=False)
        s1 = sum(float(v) for v in c1.values() if isinstance(v, (int, float)) and v > 0)
        s2 = sum(float(v) for v in c2.values() if isinstance(v, (int, float)) and v > 0)
        delta_per_tok = max(0.0, (s2 - s1) / float(probe_blk))
        if delta_per_tok > 0.0:
            kv_b_per_tok = max(kv_b_per_tok, delta_per_tok)
        idx_topk = int(getattr(lp, "index_topk", 0) or 0)
        if bool(getattr(lp, "indexer", False)) or idx_topk > 0:
            sparse_topk = max(sparse_topk or 0, idx_topk or DEFAULT_HISPARSE_TOPK_BUFFER)

    if ub_b_per_pos <= 0.0:
        ub_b_per_pos = float(DEFAULT_HEAD_DIM * UB_SCORE_ELEM_BYTES)
    return kv_b_per_tok, ub_b_per_pos, local_kv_heads, sparse_topk


def _resolve_local_kv_abi_divisor(model: ModelSpec, parallel: ParallelSpec | ParallelArmSpec) -> int:
    """Resolve executable local-KV ABI alignment divisor structurally (R2-PA-12b-07)."""
    dcp = max(1, int(getattr(parallel, "dcp", getattr(parallel, "cp", 1)) or 1))
    pcp = max(1, int(getattr(parallel, "pcp", 1) or 1))
    if dcp * pcp <= 1:
        return 1
    for lp in (model.layer_plans or ()):
        attn = str(getattr(lp, "attention", "") or "").lower()
        if attn in {"mla", "gqa", "mha", "swa"} or bool(getattr(lp, "indexer", False)):
            return DEFAULT_LOCAL_KV_ABI_DIVISOR
    return 1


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
    dcp = max(1, int(getattr(parallel, "dcp", getattr(parallel, "cp", 1)) or 1))
    pcp = max(1, int(getattr(parallel, "pcp", 1) or 1))
    cp_stride = max(1, dcp * pcp)
    abi_div = max(1, int(local_kv_abi_divisor))
    exec_align = cp_stride * abi_div
    blk = max(1, int(kv_block_size))
    batch = max(1, int(concurrency))

    aic = max(1, int(device.units("cube")))
    aiv = max(1, int(device.units("vector")))
    ub_cap = max(1, int(device.pool_capacity("ub")))
    l2_cap = max(1, int(device.pool_capacity("l2")))
    ub_carve = max(0, int(getattr(device, "simt_ub_carveout_bytes", 0) or 0))
    ub_eff = max(1, ub_cap - ub_carve)
    kv_b_per_tok, ub_b_per_pos, local_kv_heads, sparse_topk = _estimate_layer_kv_and_ub_bytes(model, parallel)

    by_seq: dict[int, SeqCliffPoint] = {}
    anchors: list[int] = []
    for raw_a in anchor_ladder:
        if seq_min <= int(raw_a) <= seq_max:
            snapped = _snap_executable_seq(int(raw_a), seq_min=seq_min, seq_max=seq_max, align=exec_align)
            if snapped is not None and snapped not in by_seq:
                anchors.append(snapped)
                by_seq[snapped] = SeqCliffPoint(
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
            by_seq[fallback_a] = SeqCliffPoint(
                seq_len=fallback_a,
                cliff_kind="anchor",
                split="train",
                priority=0,
                formula_expr=f"seq_min_anchor(align={exec_align})",
                hw_inputs={"cp_stride": cp_stride, "local_kv_abi_divisor": abi_div},
                rationale="Range lower-bound executable anchor.",
            )
    if not auto_physical_cliffs or cliff_budget_per_arm <= 0:
        return tuple(sorted(by_seq.values(), key=lambda pt: (pt.seq_len, pt.priority)))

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
            candidates.append(SeqCliffPoint(
                seq_len=s_val, cliff_kind="wave_cliff", split="heldout", priority=1,
                formula_expr=f"{mult} * dcp*pcp * ceil(AIC / (B*H_kv_loc)) * {DEFAULT_WAVE_TILE_STRIDE}",
                hw_inputs={**hw_base, "wave_seq": wave_seq, "wave_mult": mult},
                rationale="AIC/AIV core-wave tail quantization boundary.",
            ))

    # 2. UB double-buffer reload cliff
    s_ub = int(ub_eff // max(1.0, float(DOUBLE_BUFFER_FACTOR) * ub_b_per_pos)) * cp_stride
    for s_val in _neighbor_executable_seqs(s_ub, seq_min=seq_min, seq_max=seq_max, align=exec_align, delta_override=blk):
        candidates.append(SeqCliffPoint(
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
            s_val = _snap_executable_seq(raw_s, seq_min=seq_min, seq_max=seq_max, align=exec_align)
            if s_val is not None:
                candidates.append(SeqCliffPoint(
                    seq_len=s_val, cliff_kind="l2_cliff", split="heldout", priority=1,
                    formula_expr=f"{mult_tag} * floor(L2 / (B * b_kv_per_tok))",
                    hw_inputs={**hw_base, "s_l2_raw": s_l2, "kv_bytes_per_tok": round(kv_b_per_tok, 2)},
                    rationale="Shared L2 warm-to-HBM-streaming transition knee.",
                ))

    # 4. Paged KV block-table boundary cliff nearest L2/UB knee
    pivot = max(blk, min(seq_max, s_l2 if (s_l2 > 0 and seq_min <= s_l2 <= seq_max) else s_ub))
    page_edge = max(blk, (pivot // blk) * blk)
    for raw_s in (page_edge - exec_align, page_edge + exec_align):
        s_val = _snap_executable_seq(raw_s, seq_min=seq_min, seq_max=seq_max, align=exec_align)
        if s_val is not None:
            candidates.append(SeqCliffPoint(
                seq_len=s_val, cliff_kind="kv_block_cliff", split="heldout", priority=3,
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
            candidates.append(SeqCliffPoint(
                seq_len=s_val, cliff_kind="index_pool_cliff", split="heldout", priority=1,
                formula_expr=f"{label}({threshold}) +/- align({exec_align})",
                hw_inputs={**hw_base, label: int(threshold)},
                rationale=f"Sparse {label} dense-to-sparse / host-offload threshold.",
            ))

    # Deduplicate and respect cliff_budget_per_arm while ensuring cliff-kind diversity
    added = 0
    seen_kinds: set[str] = set()
    ordered = sorted(candidates, key=lambda c: (c.priority, c.cliff_kind, c.seq_len))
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
            by_seq[rej_seq] = SeqCliffPoint(
                seq_len=rej_seq,
                cliff_kind="kv_block_cliff",
                split="abi_rejection",
                priority=9,
                formula_expr=f"indivisible_probe(align={exec_align})",
                hw_inputs=hw_base,
                rationale="Intentional ABI-indivisible negative probe point.",
            )

    return tuple(sorted(by_seq.values(), key=lambda pt: (pt.seq_len, pt.priority)))


# ---------------------------------------------------------------------------
# Structural Parallel-Arm Enumerator (First-Principles General + Shipping Rule)
# ---------------------------------------------------------------------------

def _model_heads_divisible(model: ModelSpec, tp: int, pcp: int = 1) -> bool:
    for lp in model.layer_plans:
        heads = int(getattr(lp, "num_heads", 0) or 0)
        if heads > 0 and heads % tp != 0:
            return False
        if str(getattr(lp, "attention", "")) == "kda" and heads > 0 and heads % (tp * pcp) != 0:
            return False
    return True


def _model_has_sparse_indexer(model: ModelSpec) -> bool:
    return any(
        bool(getattr(lp, "indexer", False)) or int(getattr(lp, "index_topk", 0) or 0) > 0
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
    experts = int(getattr(model, "num_experts", 0) or 0)
    if arm.ep > 1 and experts <= 0:
        return False, f"ep_requested_for_dense_model:ep={arm.ep}"
    if experts > 0 and arm.ep > experts:
        return False, f"ep_exceeds_experts:ep={arm.ep},experts={experts}"
    if arm.routed_expert_tp > 1:
        if experts <= 0:
            return False, "routed_expert_tp_requires_moe"
        if str(feature_track).strip().lower() == "shipping":
            return False, "shipping_vllm_ascend_requires_routed_expert_tp_1"
    if arm.sparse_kv_offload and not _model_has_sparse_indexer(model):
        return False, "hisparse_requires_sparse_indexer_model"
    eff_etp = int(arm.routed_expert_tp) if experts > 0 else 1
    try:
        pspec = ParallelSpec(
            dp=arm.dp, tp=arm.tp, ep=arm.ep, pp=arm.pp,
            dcp=arm.dcp, pcp=arm.pcp,
            expert_tp=(eff_etp if experts > 0 else None),
            q_proj_tp=arm.q_proj_tp or 1,
            o_proj_tp=arm.o_proj_tp or 1,
            dcp_linear_tp=arm.dcp_linear_tp or 1,
            shared_expert_tp=arm.shared_expert_tp or 1,
        )
        validate_parallel(pspec, model)
    except Exception as exc:
        return False, f"parallel_spec_invalid:{exc}"
    if experts > 0 and str(feature_track).strip().lower() == "shipping" and int(pspec.etp) != 1:
        return False, "shipping_vllm_ascend_requires_routed_expert_tp_1"
    if arm.dcp > 1:
        ok, reason = validate_vllm_ascend_dcp_codomain(model, pspec)
        if not ok:
            return False, f"dcp_codomain_invalid:{reason}"
    return True, "ok"


def _default_production_arms_for_model(
    model: ModelSpec, *, feature_track: str = "shipping", deployment_mode: str = "colocated",
) -> list[ParallelArmSpec]:
    experts = int(getattr(model, "num_experts", 0) or 0)
    candidates: list[ParallelArmSpec] = []
    if experts > 0:
        base_tp = DEFAULT_TP if _model_heads_divisible(model, DEFAULT_TP) else (
            ALT_TP_QUARTER if _model_heads_divisible(model, ALT_TP_QUARTER) else 1
        )
        base_ep = min(experts, max(base_tp, LOCAL_MOE_EP))
        if base_ep % base_tp != 0:
            base_ep = base_tp if base_tp <= experts else 1
        dp_base = max(1, base_ep // max(1, base_tp))
        candidates.append(ParallelArmSpec(
            arm_id=f"tp{base_tp}_ep{base_ep}", dp=dp_base, tp=base_tp, ep=base_ep,
            num_devices=dp_base * base_tp, deployment_mode=deployment_mode,
        ))
        if base_ep > 1:
            candidates.append(ParallelArmSpec(
                arm_id=f"dp{base_ep}_ep{base_ep}", dp=base_ep, tp=1, ep=base_ep,
                num_devices=base_ep, deployment_mode=deployment_mode,
            ))
        if base_tp >= 2:
            dcp_deg = base_tp if _model_has_sparse_indexer(model) else DEFAULT_CP_DEGREE
            candidates.append(ParallelArmSpec(
                arm_id=f"dp_dcp{dcp_deg}_tp{base_tp}_ep{base_ep}",
                dp=dp_base, tp=base_tp, ep=base_ep, dcp=dcp_deg,
                num_devices=dp_base * base_tp, deployment_mode=deployment_mode,
            ))
            candidates.append(ParallelArmSpec(
                arm_id=f"local_tp{base_tp}_sh{base_tp}",
                dp=dp_base, tp=base_tp, ep=base_ep,
                q_proj_tp=base_tp, o_proj_tp=base_tp,
                dcp_linear_tp=base_tp, shared_expert_tp=base_tp,
                num_devices=dp_base * base_tp, deployment_mode=deployment_mode,
            ))
        if base_tp >= ALT_TP_QUARTER and _model_heads_divisible(model, ALT_TP_QUARTER, DEFAULT_CP_DEGREE):
            pcp_ep = min(experts, max(ALT_TP_QUARTER * DEFAULT_CP_DEGREE, base_ep))
            pcp_dp = max(1, pcp_ep // (ALT_TP_QUARTER * DEFAULT_CP_DEGREE))
            candidates.append(ParallelArmSpec(
                arm_id=f"pcp{DEFAULT_CP_DEGREE}_dcp{DEFAULT_CP_DEGREE}_tp{ALT_TP_QUARTER}",
                dp=pcp_dp, tp=ALT_TP_QUARTER, ep=pcp_ep,
                pcp=DEFAULT_CP_DEGREE, dcp=DEFAULT_CP_DEGREE,
                num_devices=pcp_dp * ALT_TP_QUARTER * DEFAULT_CP_DEGREE,
                deployment_mode=deployment_mode,
            ))
        if _model_has_sparse_indexer(model):
            candidates.append(ParallelArmSpec(
                arm_id=f"hisparse_tp{base_tp}_ep{base_ep}",
                dp=dp_base, tp=base_tp, ep=base_ep,
                sparse_kv_offload=True, num_devices=dp_base * base_tp,
                deployment_mode=deployment_mode,
            ))
        if str(feature_track).strip().lower() != "shipping" and base_tp >= 2:
            etp_ep = max(1, base_ep // 2)
            candidates.append(ParallelArmSpec(
                arm_id=f"physics_etp2_ep{etp_ep}",
                dp=max(1, (etp_ep * 2) // base_tp), tp=base_tp, ep=etp_ep,
                routed_expert_tp=2, shared_expert_tp=base_tp,
                num_devices=max(base_tp, etp_ep * 2),
                deployment_mode=deployment_mode,
            ))
    else:
        for tp_cand in (DEFAULT_TP, ALT_TP_QUARTER, 1):
            if _model_heads_divisible(model, tp_cand):
                candidates.append(ParallelArmSpec(
                    arm_id=f"tp{tp_cand}", dp=1, tp=tp_cand, ep=1, num_devices=tp_cand,
                    deployment_mode=deployment_mode,
                ))
                break
        if _model_heads_divisible(model, ALT_TP_QUARTER, DEFAULT_CP_DEGREE):
            candidates.append(ParallelArmSpec(
                arm_id=f"pcp{DEFAULT_CP_DEGREE}_dcp{DEFAULT_CP_DEGREE}_tp{ALT_TP_QUARTER}",
                dp=1, tp=ALT_TP_QUARTER, ep=1, pcp=DEFAULT_CP_DEGREE, dcp=DEFAULT_CP_DEGREE,
                num_devices=ALT_TP_QUARTER * DEFAULT_CP_DEGREE,
                deployment_mode=deployment_mode,
            ))
    return candidates


def enumerate_parallel_arms(
    model: ModelSpec,
    sku: str,
    requested_arms: Sequence[ParallelArmSpec | str] = (),
    *,
    model_ref: str | Mapping[str, Any] | None = None,
    deployment_mode: str = "colocated",
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    seq_len: int = DEFAULT_SEQ_MIN,
    layers: int | None = None,
    feature_track: str = "shipping",
) -> tuple[tuple[ParallelArmSpec, ...], tuple[dict[str, Any], ...]]:
    """Expand and validate structural parallel arms for ``model`` without AG014 model checks."""
    del sku, model_ref, ttft_slo_ms, tpot_slo_ms, seq_len, layers
    raw_list: list[ParallelArmSpec] = []
    skipped: list[dict[str, Any]] = []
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
        fallback = ParallelArmSpec(
            arm_id="tp1", dp=1, tp=1, ep=1, pp=1, num_devices=1, deployment_mode=deployment_mode,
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
) -> tuple[list[ParallelArmSpec], list[dict[str, Any]]]:
    if tok == "auto_production":
        return _default_production_arms_for_model(
            model, feature_track=feature_track, deployment_mode=deployment_mode,
        ), []
    if tok == "auto_sla":
        raise ModelingError("auto_sla_requires_reporting_orchestrator")
    experts = int(getattr(model, "num_experts", 0) or 0)
    base_tp = DEFAULT_TP if _model_heads_divisible(model, DEFAULT_TP) else (
        ALT_TP_QUARTER if _model_heads_divisible(model, ALT_TP_QUARTER) else 1
    )
    base_ep = min(experts, max(base_tp, LOCAL_MOE_EP)) if experts > 0 else 1
    if experts > 0 and base_ep % base_tp != 0:
        base_ep = base_tp if base_tp <= experts else 1
    dp_base = max(1, base_ep // max(1, base_tp)) if experts > 0 else 1
    presets: dict[str, ParallelArmSpec] = {
        "tp_x_ep": ParallelArmSpec(
            arm_id=f"tp{base_tp}_ep{base_ep}", dp=dp_base, tp=base_tp, ep=base_ep,
            num_devices=dp_base * base_tp, deployment_mode=deployment_mode,
        ),
        "dp_x_ep": ParallelArmSpec(
            arm_id=f"dp{max(1, base_ep)}_ep{max(1, base_ep)}", dp=max(1, base_ep), tp=1, ep=max(1, base_ep),
            num_devices=max(1, base_ep), deployment_mode=deployment_mode,
        ),
        "dp_x_dcp": ParallelArmSpec(
            arm_id=f"dp_dcp{base_tp if _model_has_sparse_indexer(model) else DEFAULT_CP_DEGREE}",
            dp=dp_base, tp=base_tp, ep=base_ep,
            dcp=base_tp if _model_has_sparse_indexer(model) else DEFAULT_CP_DEGREE,
            num_devices=dp_base * base_tp, deployment_mode=deployment_mode,
        ),
        "dp_dcp": ParallelArmSpec(
            arm_id=f"dp_dcp{base_tp if _model_has_sparse_indexer(model) else DEFAULT_CP_DEGREE}",
            dp=dp_base, tp=base_tp, ep=base_ep,
            dcp=base_tp if _model_has_sparse_indexer(model) else DEFAULT_CP_DEGREE,
            num_devices=dp_base * base_tp, deployment_mode=deployment_mode,
        ),
        "local_tp": ParallelArmSpec(
            arm_id=f"local_tp{base_tp}_sh{base_tp}",
            dp=dp_base, tp=base_tp, ep=base_ep,
            q_proj_tp=base_tp, o_proj_tp=base_tp, dcp_linear_tp=base_tp, shared_expert_tp=base_tp,
            num_devices=dp_base * base_tp, deployment_mode=deployment_mode,
        ),
        "pcp_x_dcp": ParallelArmSpec(
            arm_id=f"pcp{DEFAULT_CP_DEGREE}_dcp{DEFAULT_CP_DEGREE}_tp{ALT_TP_QUARTER}",
            dp=1, tp=ALT_TP_QUARTER, ep=min(experts, ALT_TP_QUARTER * DEFAULT_CP_DEGREE) if experts > 0 else 1,
            pcp=DEFAULT_CP_DEGREE, dcp=DEFAULT_CP_DEGREE,
            num_devices=ALT_TP_QUARTER * DEFAULT_CP_DEGREE, deployment_mode=deployment_mode,
        ),
        "hisparse": ParallelArmSpec(
            arm_id=f"hisparse_tp{base_tp}_ep{base_ep}",
            dp=dp_base, tp=base_tp, ep=base_ep, sparse_kv_offload=True,
            num_devices=dp_base * base_tp, deployment_mode=deployment_mode,
        ),
    }
    if tok in presets:
        return [presets[tok]], []
    if tok.startswith("tp") and tok[2:].isdigit():
        tval = max(1, int(tok[2:]))
        return [ParallelArmSpec(
            arm_id=f"tp{tval}", dp=1, tp=tval, ep=1, num_devices=tval, deployment_mode=deployment_mode,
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
    if tt in {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV", "HCCL", "DSA"}:
        return tt  # type: ignore[return-value]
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


_MATRIX_BOUNDS: Mapping[str, tuple[BoundType, str]] = {
    "memory_bound": ("Memory Bound (HBM)", "hbm"),
    "cube_bound": ("Compute Bound (Cube)", "cube"),
    "vector_bound": ("Compute Bound (Vector)", "vector"),
    "link_bound": ("Communication Bound", "link"),
    "host_h2d_bound": ("Communication Bound", "host_h2d"),
    "launch_bound": ("Latency Bound", "launch"),
    "": ("Latency Bound", "launch"),
}


def _clean_cube_dtype(raw_dtype: str, nominal_spec: HardwareNominalSpec) -> str:
    low = str(raw_dtype or "bf16").strip().lower()
    for token in (low, low.split("/")[0], low.split("_")[0], "bf16", "fp16"):
        try:
            nominal_spec.cube_peak_for_dtype(token)
            return token
        except ModelingError:
            continue
    return next(iter(nominal_spec.cube_peaks_flops_per_s))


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
) -> tuple[str, dict[str, Any]]:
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
    meta_dict: Mapping[str, Any],
    precision_abi: Any = None,
) -> int:
    """Resolve effective logical GEMM K accounting for explicit effective_k or packed 4-bit K."""
    explicit_k = meta_dict.get("effective_k") or meta_dict.get("unpacked_k") or meta_dict.get("logical_k")
    if isinstance(explicit_k, int) and not isinstance(explicit_k, bool) and explicit_k > 0:
        return explicit_k
    w_dt = str(
        getattr(precision_abi, "weight_dtype", "")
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
    precision_abi: Any,
    dtypes: Mapping[str, str],
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """Derive exact weight-scale and activation-scale tensor shapes from ``TensorPrecisionABI``."""
    w_scale_shape: tuple[int, ...] | None = None
    a_scale_shape: tuple[int, ...] | None = None
    w_blk = tuple(int(v) for v in (getattr(precision_abi, "weight_block", ()) or ()) if int(v) > 0)
    w_sc_dt = str(dtypes.get("weight_scale") or getattr(precision_abi, "weight_scale_dtype", "") or "").lower()
    w_dt = str(dtypes.get("weight") or getattr(precision_abi, "weight_dtype", "") or "").lower()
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
        act_mode = str(getattr(precision_abi, "activation_quant_mode", "none") or "none").lower()
        a_sc_dt = str(dtypes.get("act_scale") or getattr(precision_abi, "act_scale_dtype", "") or "").lower()
        a_k_blk = int(getattr(precision_abi, "act_group_size", 0) or 0)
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
    precision_abi: Any,
    canonical_shapes: Mapping[str, int],
    dtypes: Mapping[str, str],
) -> dict[str, Any]:
    q_meta: dict[str, Any] = {}
    if w_layout == "FRACTAL_NZ":
        q_meta["format_code"] = FRACTAL_NZ_FORMAT_CODE
    if precision_abi is not None:
        abi_sig = str(getattr(precision_abi, "abi_signature", "") or "").strip()
        if abi_sig:
            q_meta["precision_abi_signature"] = abi_sig
        lin_method = str(getattr(precision_abi, "linear_method", "") or "").strip()
        if lin_method:
            q_meta["linear_method"] = lin_method
        w_blk = tuple(int(v) for v in (getattr(precision_abi, "weight_block", ()) or ()) if int(v) > 0)
        if w_blk:
            q_meta["weight_block"] = list(w_blk)
        if str(getattr(precision_abi, "activation_quant_mode", "none")) != "none":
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
    meta_dict: Mapping[str, Any] | None = None,
    model_spec: ModelSpec | None = None,
) -> str:
    """Resolve explicit state tensor dtype (e.g. ``fp32`` for GDN/KDA/SSM/KeyPool state)."""
    meta = dict(meta_dict or {})
    if not meta and op is not None:
        op_spec = getattr(op, "op_spec", None)
        if op_spec is not None and op_spec.metadata:
            meta = dict(op_spec.metadata)
    for key in ("state_dtype", "state_precision", "recurrent_state_dtype"):
        val = str(meta.get(key) or "").strip().lower()
        if val:
            return val
    for contract_key in ("gdn_state_contract", "kda_state_contract"):
        contract = meta.get(contract_key)
        if isinstance(contract, Mapping):
            c_dt = str(contract.get("state_dtype") or "").strip().lower()
            if c_dt:
                return c_dt
    if builder in {"causal_conv1d_update", "causal_conv1d_fn"}:
        c_dt = str(meta.get("conv_state_dtype") or "").strip().lower()
        if c_dt:
            return c_dt
    if builder == "fused_gdn_gating":
        for key in ("A_log_dtype", "dt_bias_dtype", "beta_dtype", "gate_dtype"):
            val = str(meta.get(key) or "").strip().lower()
            if val:
                return val
    if builder not in _STATEFUL_RECURRENT_BUILDERS:
        return ""
    if builder in {"ssm_state_gather", "ssm_state_scatter"} and op is not None:
        op_dt = str(getattr(op, "dtype", "") or "").strip().lower()
        if op_dt:
            return op_dt
    if model_spec is not None and getattr(model_spec, "layer_plans", None):
        plans = tuple(model_spec.layer_plans)
        raw_layer = getattr(op, "layer", None) if op is not None else None
        cand_plans = []
        if isinstance(raw_layer, int) and 0 <= raw_layer < len(plans):
            cand_plans.append(plans[raw_layer])
        cand_plans.extend(
            lp for lp in plans
            if str(getattr(lp, "attention", "") or "").lower() in {"gdn", "kda", "mamba"}
        )
        attr = "conv_state_dtype" if builder in {"causal_conv1d_update", "causal_conv1d_fn"} else "recurrent_state_dtype"
        for lp in cand_plans:
            lp_dt = str(getattr(lp, attr, "") or "").strip().lower()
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
    precision_abi: Any = None,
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
    op_spec = getattr(op, "op_spec", None)
    op_meta = dict(op_spec.metadata) if (op_spec is not None and op_spec.metadata) else {}
    raw_op_dt = str(getattr(op, "dtype", "") or "").strip().lower()
    fallback_dt = raw_op_dt if raw_op_dt in _NON_CUBE_PRESERVED_DTYPES else str(cube_dtype).lower()
    in_dt = str(
        getattr(precision_abi, "input_dtype", "")
        or op_meta.get("input_format")
        or op_meta.get("input_dtype")
        or fallback_dt
    ).strip().lower()
    out_dt = str(
        getattr(precision_abi, "output_dtype", "")
        or op_meta.get("output_format")
        or op_meta.get("output_dtype")
        or fallback_dt
    ).strip().lower()
    w_dt = str(getattr(precision_abi, "weight_dtype", "") or cube_dtype).lower()
    w_layout = str(
        getattr(precision_abi, "weight_layout", "")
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
        w_sc = str(getattr(precision_abi, "weight_scale_dtype", "") or "").lower()
        a_sc = str(getattr(precision_abi, "act_scale_dtype", "") or "").lower()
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
    eff_state_dt = str(state_dtype or "").strip().lower() or _resolve_op_state_dtype(op, builder, op_meta)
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
    page_geo: dict[str, Any] | None = None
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
    return CanonicalKernelKey(
        kind=kind,
        sku=sku,
        soc_arch=soc_arch,  # type: ignore[arg-type]
        abi_backend=abi_backend,
        upstream_abi=upstream_abi,
        bench_builder=builder,
        canonical_shapes=canonical_shapes,
        strides=strides,
        storage_offsets=offsets,
        dtypes=dtypes,
        layouts=layouts,
        kv_allocator_block_size=kv_alloc_blk,
        kv_kernel_block_size=kv_kern_blk,
        cp_kv_cache_interleave_size=cp_interleave,
        page_geometry=page_geo,
        per_expert_token_counts=per_expert_token_counts,
        per_rank_token_counts=per_rank_token_counts,
        capture_mode=capture_mode,
        aclgraph_padded_bucket=(max(1, concurrency) if capture_mode == "aclgraph" else None),
        workspace_policy="default",
        stream_dependencies=(),
        residency="cold_hbm",
        quant_meta=q_meta,
        op_attrs={"phase": str(phase)},
        ordered_rank_placement=ordered_ranks,
        link_tiers=link_tiers,
        collective_algorithm=coll_algo,
        split_sizes=(tuple(int(v) for v in split_sizes) if split_sizes else None),
        timed_nodes=None,
        edges=None,
    )


# ---------------------------------------------------------------------------
# Single-Spine Operator Matrix Evaluation
# ---------------------------------------------------------------------------

def resolve_model_spec_public(model_ref: str | Path | Mapping[str, Any] | ModelSpec) -> ModelSpec:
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
        cfg_file = path / "config.json" if path.is_dir() else path
        raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        if isinstance(raw_cfg, Mapping) and "layers" in raw_cfg and "hidden_size" in raw_cfg and "model_type" not in raw_cfg:
            return parse_model_spec(raw_cfg)
        return build_model_spec(cfg_file.stem, raw_cfg)
    if path.is_dir() and (path / "config.json").is_file():
        raw_cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        return build_model_spec(path.name, raw_cfg)
    return load_catalog_model(str(model_ref))


def _resolve_model_label(model_input: str | Path | Mapping[str, Any], model_spec: ModelSpec) -> str:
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
        rk = "" if occ.rank is None else f".d{int(occ.rank)}"
        return f"r{int(occ.replica)}.s{int(occ.stage)}{rk}:{op.op_id}"

    last_on_stream: dict[tuple[int, int, int | None, str], str] = {}
    for op in operators:
        occ = op.occurrence
        rep = max(1, int(op.repeat_count))
        base_id = _base_nid(op)
        stream_key = (int(occ.replica), int(occ.stage), occ.rank, str(op.stream or f"stream_{int(op.stream_index or 0)}"))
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


def _extract_int_tuple(raw: Any) -> tuple[int, ...] | None:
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
    meta_dict: Mapping[str, Any],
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


def _infer_collective_axis(op: OperatorExportRow, meta_dict: Mapping[str, Any]) -> str:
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
    meta_dict: Mapping[str, Any],
    parallel: ParallelArmSpec | None = None,
    *,
    topology: Any = None,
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
        occ = getattr(op, "occurrence", None)
        stage_idx = occ.stage
        replica_idx = int(getattr(occ, "replica", 0) or 0)
        occ_rank = getattr(occ, "rank", None)
        phys_rank = (
            int(occ_rank)
            if occ_rank is not None
            else (
                int(meta_dict["physical_rank"])
                if meta_dict.get("physical_rank") is not None
                else (int(meta_dict["rank"]) if meta_dict.get("rank") is not None else None)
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
    meta_dict: Mapping[str, Any],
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
    q_sh = tuple(int(x) for x in (ntv_map.get("query_shape") or ()) if isinstance(x, int))
    c_sh = tuple(int(x) for x in (ntv_map.get("cache_head_shape") or ()) if isinstance(x, int))
    dom = work.get("native_domain") if isinstance(work.get("native_domain"), Mapping) else {}
    seq_part = work.get("sequence_partition") or ()
    lp0 = model_spec.layer_plans[0] if (model_spec is not None and model_spec.layer_plans) else None
    mla_cfg = getattr(model_spec, "mla", None) if model_spec is not None else None
    batch = len(seq_part) if seq_part else int(meta_dict.get("batch") or meta_dict.get("sequences") or concurrency or 1)
    q_len = (
        max((int(q) for q, _ in seq_part), default=max(1, q_len_step))
        if seq_part else int(meta_dict.get("q_len") or q_len_step or 1)
    )
    kv_len = (
        max((int(q) + int(c) for q, c in seq_part), default=max(1, local_kv))
        if seq_part else int(meta_dict.get("kv_len") or local_kv or 1)
    )
    heads = int(
        work.get("heads")
        or (q_sh[1] if len(q_sh) >= 2 else 0)
        or meta_dict.get("heads")
        or meta_dict.get("index_n_heads")
        or getattr(lp0, "index_n_heads", 0)
        or getattr(mla_cfg, "index_n_heads", 0)
        or 1
    )
    kv_heads = int(
        work.get("kv_heads")
        or (c_sh[0] if len(c_sh) >= 2 else 0)
        or meta_dict.get("kv_heads")
        or 1
    )
    head_dim = int(
        work.get("head_dim")
        or dom.get("head_dim")
        or (q_sh[-1] if len(q_sh) >= MIN_Q_VIEW_RANK_3D else 0)
        or meta_dict.get("head_dim")
        or meta_dict.get("index_head_dim")
        or getattr(lp0, "index_head_dim", 0)
        or getattr(mla_cfg, "index_head_dim", 0)
        or DEFAULT_LIGHTNING_INDEXER_HEAD_DIM
    )
    index_topk = int(
        work.get("index_topk")
        or work.get("topk")
        or meta_dict.get("index_topk")
        or meta_dict.get("topk")
        or getattr(lp0, "index_topk", 0)
        or getattr(mla_cfg, "index_topk", 0)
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
    meta_dict: Mapping[str, Any],
    *,
    concurrency: int,
    q_len_step: int,
    model_spec: ModelSpec | None,
) -> dict[str, int]:
    """Preserve 2D ``(tokens, width)`` + ``vocab_size`` for ``vocab_embedding`` (never flatten)."""
    hidden = int(
        meta_dict.get("width")
        or meta_dict.get("hidden_size")
        or getattr(model_spec, "hidden_size", 0)
        or 0
    )
    vocab_sz = int(
        meta_dict.get("vocab_size")
        or getattr(model_spec, "vocab_size", 0)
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
    meta_dict: Mapping[str, Any],
    *,
    concurrency: int,
    q_len_step: int,
) -> dict[str, int]:
    """Emit structured 3D/4D recurrent/GDN/KDA geometry preserving ``heads`` and state dims."""
    meta_heads = int(meta_dict.get("heads") or 0)
    seg_len = int(meta_dict.get("state_segment_length") or 0)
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
        head_dim = int(meta_dict.get("head_dim_k") or meta_dict.get("head_dim") or v_head_dim)
    elif is_batch_state_4d:
        batch = dims[0]
        tokens = seg_len or max(1, concurrency * q_len_step)
        heads = meta_heads or dims[1]
        head_dim = int(meta_dict.get("head_dim_k") or dims[2])
        v_head_dim = int(meta_dict.get("head_dim_v") or dims[-1])
    elif len(dims) >= MIN_Q_VIEW_RANK_4D:
        batch = 0
        tokens = dims[0]
        heads = meta_heads or dims[1]
        head_dim = int(meta_dict.get("head_dim_k") or dims[2])
        v_head_dim = int(meta_dict.get("head_dim_v") or dims[-1])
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
    key_heads = int(meta_dict.get("key_heads") or 0)
    if key_heads > 0:
        out["key_heads"] = key_heads
    chunk_sz = int(meta_dict.get("chunk") or meta_dict.get("chunk_size") or 0)
    if chunk_sz > 0:
        out["chunk_size"] = chunk_sz
    return out


def _structured_nd_shape_dict(
    dims: Sequence[int],
    builder: str,
    *,
    recipe: str = "",
    meta_dict: Mapping[str, Any] | None = None,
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
        cand_w = int(meta.get("sort_row_width") or 0)
        if cand_w > 0:
            out["candidates"] = cand_w
        return out
    if builder in {"rotary_embedding", "split_qkv_rmsnorm_rope"} and len(dims) >= MIN_Q_VIEW_RANK_3D:
        out = {"tokens": dims[0], "heads": dims[1], "head_dim": dims[2], "width": dims[2]}
        r_dim = int(meta.get("rotary_dim") or 0)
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
    meta_dict: Mapping[str, Any],
    model_spec: ModelSpec,
    group_ranks: tuple[int, ...],
    kv_block_size: int = DEFAULT_CACHE_BLOCK_SIZE,
    precision_abi: Any = None,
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
            else int(meta_dict.get("local_experts") or 0)
            or (dims[3] if len(dims) > MIN_Q_VIEW_RANK_3D else max(1, int(getattr(model_spec, "num_experts", 1) or 1) // max(1, parallel.ep)))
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
        heads = int(
            meta_dict.get("heads")
            or (dims[2] if len(dims) >= MIN_Q_VIEW_RANK_4D else (dims[1] if len(dims) >= 2 else max(1, int(getattr(lp0, "num_heads", 1) or 1) // max(1, parallel.tp))))
        )
        raw_kv_h = int(getattr(lp0, "num_kv_heads", 1) or 1)
        kv_h = int(
            meta_dict.get("kv_heads")
            or meta_dict.get("key_heads")
            or (1 if str(getattr(lp0, "attention", "")) == "mla" else max(1, raw_kv_h // min(max(1, parallel.tp), max(1, raw_kv_h))))
        )
        h_dim = int(meta_dict.get("head_dim") or (dims[-1] if dims else int(getattr(lp0, "head_dim", DEFAULT_HEAD_DIM) or DEFAULT_HEAD_DIM)))
        kv_actual = int(meta_dict.get("kv_len") or (dims[1] if len(dims) >= MIN_Q_VIEW_RANK_4D else local_kv))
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
    precision_abi: Any,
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
    capture_mode: CaptureMode = "aclgraph" if str(bundle.graph_capture_mode or "").lower() != "none" and phase == "decode" else "eager"
    step_span_us = max(float(bundle.step_span_us), MIN_POSITIVE_DENOM)
    num_dies = max(1, int(arm.num_devices or (arm.dp * arm.tp * arm.pp * arm.pcp)))
    ranks_per_node = max(1, int(getattr(parsed_case.machine, "ranks_per_node", num_dies) or num_dies))
    dies_per_pkg = max(1, int(getattr(parsed_case.machine, "dies_per_package", 1) or 1))
    arch_by_id = {a.archetype_id: a for a in (bundle.archetypes or ())}

    rows: list[OperatorMatrixRow] = []
    rev_entries: dict[str, list[ReverseIndexEntry]] = defaultdict(list)
    key_by_cid: dict[str, CanonicalKernelKey] = {}
    total_hbm_rw_pipeline = 0
    flops_by_dtype: dict[str, int] = defaultdict(int)
    link_by_tier: dict[str, int] = defaultdict(int)

    for op in bundle.operators:
        fam = str(op.family or "elementwise")
        rec = str(op.recipe or fam)
        if fam in CONTROL_FAMILIES:
            continue
        op_spec = op.op_spec
        meta_dict = dict(op_spec.metadata) if (op_spec is not None and op_spec.metadata) else {}
        prec_abi = op.precision_abi if op.precision_abi is not None else (op_spec.precision_abi if op_spec is not None else None)
        if prec_abi is not None:
            for abi_attr in ("linear_method", "weight_dtype", "activation_quant_mode", "weight_scale_dtype", "act_scale_dtype", "weight_block"):
                val = getattr(prec_abi, abi_attr, None)
                if val and abi_attr not in meta_dict:
                    meta_dict[abi_attr] = val
        raw_cube_dt = str(getattr(prec_abi, "compute_dtype", "") or op.dtype or "bf16")
        cube_dtype = _clean_cube_dtype(raw_cube_dt, nominal_spec)
        verdict = meta_dict.get("abi_verdict")
        verdict_sym = (
            str(verdict.symbol_or_kernel or "").strip()
            if (isinstance(verdict, AbiSupportVerdict) and verdict.status in {"admitted_shipping", "admitted_proposed_pr"})
            else ""
        )
        kb = op.kernel_binding
        kb_sym = (
            str(kb.kernel_id or "").strip()
            if (isinstance(kb, KernelBinding) and str(kb.backend or "").lower() != "logical" and _is_bound_abi_symbol(str(kb.kernel_id or "").strip()))
            else ""
        )
        kernel_sym = verdict_sym or kb_sym or str(op.ascend_kernel or op.implementation or "").strip()
        builder_dtypes_list: list[str] = [cube_dtype]
        for cand_dt in (
            getattr(prec_abi, "weight_dtype", ""),
            getattr(prec_abi, "output_dtype", "") if fam in {"add_rmsnorm_quant", "rmsnorm_quant"} else "",
            meta_dict.get("output_format") if fam in {"add_rmsnorm_quant", "rmsnorm_quant"} else "",
        ):
            clean_dt = str(cand_dt or "").strip()
            if clean_dt and clean_dt not in builder_dtypes_list:
                builder_dtypes_list.append(clean_dt)
        builder, upstream_abi = resolve_builder_strict(
            fam, rec, kernel_sym, tuple(builder_dtypes_list), meta_dict,
            model_id=model_id, layer_idx=int(op.layer if op.layer is not None else -1), local_shape=op.shape,
            phase=str((op_spec.phase if op_spec is not None else "") or phase),
        )
        abi_backend = resolve_abi_backend(builder, upstream_abi, op.kernel_backend)
        group_ranks = (
            _resolve_collective_participants(op, meta_dict, arm, topology=topology)
            if builder in COLLECTIVE_BUILDERS else ()
        )
        op_link_tier = _resolve_op_link_tier(
            op, op_spec, meta_dict, nominal_spec,
            group_ranks=group_ranks, ranks_per_node=ranks_per_node, dies_per_pkg=dies_per_pkg,
        )
        bound_kv_blk = int(meta_dict.get("kv_block_size") or meta_dict.get("cache_block_size") or kv_block_size)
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
        bound_cache_dt = str(meta_dict.get("cache_dtype") or getattr(parsed_case.runtime, "kv_cache_dtype", "") or "").strip()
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

        hbm_rd = max(0, int(round(float(op.hbm_read_bytes or 0.0))))
        hbm_wr = max(0, int(round(float(op.hbm_write_bytes or 0.0))))
        hbm_total = int(round(op.hbm_total_bytes))
        flops_i = max(0, int(round(float(op.flops or 0.0))))
        vec_i = max(0, int(round(float(op.vector_ops or 0.0))))
        link_i = max(0, int(round(float(op.link_bytes or 0.0))))
        hit_frac = max(0.0, min(99.9, float(op.l2_hit_pct or 0.0))) / PCT_SCALE
        l2_from_meta = meta_dict.get("l2_traffic_bytes") or meta_dict.get("l2_bytes")
        l2_i = (
            max(0, int(round(float(l2_from_meta))))
            if isinstance(l2_from_meta, (int, float)) and not isinstance(l2_from_meta, bool)
            else (int(round(hbm_rd * hit_frac / max(1e-6, 1.0 - hit_frac))) if (hbm_rd > 0 and hit_frac > 0.0) else 0)
        )
        ub_from_meta = meta_dict.get("ub_working_set_bytes") or meta_dict.get("ub_bytes") or meta_dict.get("sram_working_set_bytes")
        ub_i = (
            max(0, int(round(float(ub_from_meta))))
            if isinstance(ub_from_meta, (int, float)) and not isinstance(ub_from_meta, bool)
            else (min(int(nominal_spec.ub_capacity_bytes), hbm_rd + hbm_wr) if (vec_i > 0 and (hbm_rd + hbm_wr) > 0) else 0)
        )
        nom_theo_us = nominal_spec.nominal_theo_us(
            cube_flops=float(flops_i), cube_dtype=cube_dtype, vector_ops=float(vec_i),
            hbm_read_bytes=float(hbm_total),
            link_bytes=float(link_i), link_tier=op_link_tier,
        )
        # Preserve raw simulator prediction faithfully (NEVER clamp to nominal_theo_us!).
        per_call_us = max(float(op.dur_us or 0.0), 1e-6)
        rep = max(1, int(op.repeat_count or 1))
        exposed_us = max(0.0, float(op.exposed_dur_us or 0.0) * float(rep))
        share_pct = (exposed_us / step_span_us) * PCT_SCALE
        mfu, _, mbu_rd, link_bu = nominal_spec.utilization_pcts(
            per_call_us,
            cube_flops=float(flops_i), cube_dtype=cube_dtype,
            hbm_read_bytes=float(hbm_rd), hbm_write_bytes=float(hbm_wr),
            link_bytes=float(link_i), link_tier=op_link_tier,
        )
        mbu_rw = hbm_total * US_PER_SECOND * PCT_SCALE / (per_call_us * nominal_spec.hbm_peak_bytes_per_s)
        bound_type, bottleneck_res = _MATRIX_BOUNDS[op.dominant_bound]
        accel_core = _msprof_accelerator_core(op, builder)
        blk_dim = nominal_spec.aic_count if accel_core in {"AI_CORE", "MIX_AIC"} else (
            nominal_spec.aiv_count if accel_core in {"AI_VECTOR_CORE", "MIX_AIV"} else 1
        )
        mix_blk = nominal_spec.aiv_count if accel_core in {"MIX_AIC", "MIX_AIV"} else 0
        formula_sym, formula_terms = build_operator_formula(
            op, builder, shape_dict=shape_dict, cube_dtype=cube_dtype, seq_len=seq_len, concurrency=concurrency,
        )
        if hbm_total != hbm_rd + hbm_wr:
            formula_terms = {**formula_terms, MATRIX_HBM_TOTAL_TERM: hbm_total}
        in_sh, in_dt, in_fm, out_sh, out_dt, out_fm = _resolve_op_port_abi(op, builder, shape_dict, ck, prec_abi)
        ai = float(flops_i) / float(max(1, hbm_total)) if flops_i > 0 else 0.0
        native_layer = max(0, int(op.layer if op.layer is not None and int(op.layer) >= 0 else 0))
        model_scope: ModelScopeKind = "draft" if str(op.model_scope or "").lower() == "draft" else "target"
        occ_rank = int(op.occurrence.rank) if (op.occurrence is not None and getattr(op.occurrence, "rank", None) is not None) else 0
        clean_op_name = str(op.logical_role or op.op_id or fam).replace("Stage ", "Step ")
        l_star_us = max(0.0, float(op.l_star_lean_us or 0.0))

        row = EvaluatedOperatorMatrixRow(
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
            rank=occ_rank,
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
            nominal_theo_us=round(nom_theo_us, ROUND_US_DIGITS),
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
            op_name=clean_op_name,
            op_type=fam,
            kernel_name=upstream_abi,
            accelerator_core=accel_core,
            block_dim=blk_dim,
            mix_block_dim=mix_blk,
            stream_id=max(0, int(op.stream_index or 0)),
            input_shapes=in_sh,
            input_data_types=in_dt,
            input_formats=in_fm,
            output_shapes=out_sh,
            output_data_types=out_dt,
            output_formats=out_fm,
            arithmetic_intensity=round(ai, ROUND_PCT_DIGITS),
            bound_type=bound_type,
            cube_flops=flops_i,
            cube_dtype=cube_dtype,
            vector_ops=vec_i,
            l2_bytes=l2_i,
            ub_bytes=ub_i,
            link_bytes=link_i,
            link_tier=op_link_tier,
            bottleneck_resource=bottleneck_res,
            tensor_shapes=shape_dict,
            strides=ck.strides,
            dtypes=ck.dtypes,
            layouts=ck.layouts,
            stage=stage,
            clock_operator="elapsed_span",
            normalized_clock_mhz=nominal_spec.nominal_clock_mhz,
            participating_ranks=tuple(ck.ordered_rank_placement or (occ_rank,)),
            timed_nodes=("n0",),
        )
        rows.append(row)
        arch = arch_by_id.get(str(op.archetype_id or ""))
        expanded_layers = (
            tuple(int(li) for li in arch.layer_indices)
            if (arch is not None and arch.layer_indices and rep == len(arch.layer_indices))
            else ()
        )
        if expanded_layers:
            per_layer_share = round(row.step_share_pct / float(len(expanded_layers)), ROUND_PCT_DIGITS)
            for li in expanded_layers:
                rev_entries[cid].append(ReverseIndexEntry(
                    cell_id=cell_id, stage=stage, scope=model_scope, native_layer=li,
                    replica=row.replica, rank=occ_rank, op_id=row.op_id, model_id=model_id,
                    sku=sku, phase=phase, seq_len=seq_len, concurrency=concurrency,
                    parallel_arm=arm_display_id, layer_archetype_id=row.layer_archetype_id,
                    occurrence_count=1, model_step_share_pct=per_layer_share,
                ))
        else:
            rev_entries[cid].append(ReverseIndexEntry(
                cell_id=cell_id, stage=stage, scope=model_scope, native_layer=native_layer,
                replica=row.replica, rank=occ_rank, op_id=row.op_id, model_id=model_id,
                sku=sku, phase=phase, seq_len=seq_len, concurrency=concurrency,
                parallel_arm=arm_display_id, layer_archetype_id=row.layer_archetype_id,
                occurrence_count=rep, model_step_share_pct=row.step_share_pct,
            ))
        total_hbm_rw_pipeline += hbm_total * rep
        if flops_i > 0:
            flops_by_dtype[cube_dtype] += flops_i * rep
        if link_i > 0:
            link_by_tier[op_link_tier] += link_i * rep

    step_summary = _build_step_summary(
        bundle=bundle,
        parsed_case=parsed_case,
        step_req=step_req,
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


def _step_active_weights_and_kv(
    bundle: ExportBundle,
    parsed_case: Case,
    step_req: StepRequest,
    *,
    concurrency: int,
    stage_replicas: int,
) -> tuple[int, int, int]:
    """Compute true cluster active weights, prefix KV reads, and new KV writes for Model MBU."""
    ledger = bundle.memory_ledger
    model = parsed_case.model
    experts = int(getattr(model, "num_experts", 0) or 0)
    top_k = max(1, int(getattr(model, "num_experts_per_tok", 1) or 1))
    step_tokens_per_dp = max(1, int(concurrency) * max(1, int(step_req.tokens)))
    routed_active_frac = (
        inclusion_probability(float(step_tokens_per_dp), min(1.0, float(top_k) / float(experts)))
        if experts > 0 else 1.0
    )
    active_w_pipeline = 0.0
    if ledger.weight_rows:
        for wr in ledger.weight_rows:
            cat_low = f"{wr.group}:{wr.category}:{wr.name}".lower()
            is_routed = (
                experts > 0
                and ("routed" in cat_low or ("expert" in cat_low and "shared" not in cat_low))
            )
            stage_sum = float(sum(int(r) for r in wr.stage_repeats)) if wr.stage_repeats else float(max(1, int(wr.max_stage_repeats)))
            per_layer_b = float(wr.per_die_bytes) / float(max(1, int(wr.max_stage_repeats or 1)))
            pipeline_b = per_layer_b * stage_sum
            active_w_pipeline += pipeline_b * (routed_active_frac if is_routed else 1.0)
    else:
        active_w_pipeline = float(sum(float(v) for v in (ledger.sim_memory_weight_bytes_by_stage or ())))
        if active_w_pipeline <= 0.0:
            active_w_pipeline = float(getattr(ledger, "weight_footprint_per_die_bytes", 0.0) or 0.0)

    kv_b_per_tok_pipeline = 0.0
    fixed_state_pipeline = 0.0
    for cr in (ledger.cache_rows or ()):
        total_layers = sum(int(v) for v in cr.active_layers_per_stage) if cr.active_layers_per_stage else int(cr.max_stage_layers or 0)
        if cr.scales_with_tokens:
            kv_b_per_tok_pipeline += float(cr.bytes_per_token_per_layer) * float(max(0, total_layers))
        else:
            fixed_state_pipeline += float(sum(float(v) for v in cr.per_stage_bytes)) if cr.per_stage_bytes else float(cr.batch_total_bytes)

    ctx_tok = max(0, int(step_req.context))
    new_tok = max(0, int(step_req.tokens))
    kv_read_pipeline = (kv_b_per_tok_pipeline * float(ctx_tok) * float(concurrency)) + (
        fixed_state_pipeline if ctx_tok > 0 else 0.0
    )
    new_kv_pipeline = (kv_b_per_tok_pipeline * float(new_tok) * float(concurrency)) + fixed_state_pipeline
    return (
        max(0, int(round(active_w_pipeline * float(stage_replicas)))),
        max(0, int(round(kv_read_pipeline * float(stage_replicas)))),
        max(0, int(round(new_kv_pipeline * float(stage_replicas)))),
    )


def _build_step_summary(
    *,
    bundle: ExportBundle,
    parsed_case: Case,
    step_req: StepRequest,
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
    active_w_cluster, kv_read_cluster, new_kv_cluster = _step_active_weights_and_kv(
        bundle, parsed_case, step_req, concurrency=concurrency, stage_replicas=stage_replicas,
    )
    total_rw_cluster = total_hbm_rw_pipeline * stage_replicas
    total_flops_cluster = sum(flops_by_dtype.values()) * stage_replicas
    total_link_cluster = sum(link_by_tier.values()) * stage_replicas

    dur_s = max(float(bundle.step_span_us) / US_PER_SECOND, MIN_POSITIVE_DENOM)
    hbm_denom = float(num_dies) * dur_s * nominal_spec.hbm_peak_bytes_per_s
    irreducible = active_w_cluster + kv_read_cluster + new_kv_cluster
    model_mbu = (float(irreducible) / hbm_denom) * PCT_SCALE if hbm_denom > 0.0 else 0.0

    # Order-independent mixed-precision MFU: sum (flops_d / P_peak_d) across dtypes.
    ideal_compute_die_s = sum(
        float(fl * stage_replicas) / nominal_spec.cube_peak_for_dtype(dt)
        for dt, fl in sorted(flops_by_dtype.items()) if fl > 0
    )
    step_mfu = (ideal_compute_die_s / (float(num_dies) * dur_s)) * PCT_SCALE if (dur_s > 0.0 and ideal_compute_die_s > 0.0) else 0.0
    dom_cube_dtype = (
        max(sorted(flops_by_dtype.items()), key=lambda kv: (kv[1], kv[0]))[0]
        if flops_by_dtype else _clean_cube_dtype("bf16", nominal_spec)
    )
    dom_link_tier = (
        max(sorted(link_by_tier.items()), key=lambda kv: (kv[1], kv[0]))[0]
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
        sim_step_us=round(float(bundle.step_span_us), ROUND_US_DIGITS),
        l_star_step_us=round(float(bundle.step_l_star_lean_us), ROUND_US_DIGITS),
        active_weight_bytes=active_w_cluster,
        kv_read_bytes=kv_read_cluster,
        new_kv_write_bytes=new_kv_cluster,
        total_step_hbm_rw_bytes=total_rw_cluster,
        total_step_cube_flops=total_flops_cluster,
        model_mbu_pct=round(model_mbu, ROUND_PCT_DIGITS),
        hbm_bus_util_pct=round(bundle.network_mbu, ROUND_PCT_DIGITS),
        step_sim_mfu_pct=round(step_mfu, ROUND_PCT_DIGITS),
        total_step_link_bytes=total_link_cluster,
        step_sim_link_bu_pct=round(bundle.network_link_util, ROUND_PCT_DIGITS),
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
    step_dags: Mapping[str, tuple[tuple[str, ...], tuple[tuple[str, str], ...]]] = (),
) -> OperatorMatrixManifest:
    """Assemble a frozen matrix from projected occurrences and canonical keys."""
    return OperatorMatrixManifest(
        spec=spec,
        nominal_specs=dict(nominal_specs),
        cliffs=tuple(cliffs),
        hbm_receipts=tuple(hbm_receipts),
        rows=tuple(rows),
        step_summaries=tuple(step_summaries),
        reverse_index={cid: tuple(entries) for cid, entries in sorted(reverse_index.items())},
        canonical_keys=dict(sorted(canonical_keys.items())),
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
        ck = CanonicalKernelKey(
            kind="collective",
            sku=sku,
            soc_arch=soc_arch,  # type: ignore[arg-type]
            abi_backend="hccl_mc2",
            upstream_abi=str(nd["upstream_abi"]),
            bench_builder=str(nd["builder"]),
            canonical_shapes={"bytes": int(fab["fabric_bytes"]), "group_size": int(fab["participants"])},
            dtypes={"input": "fp32", "output": "fp32"},
            layouts={"input": "ND", "output": "ND"},
            capture_mode="eager",
            residency="cold_hbm",
            ordered_rank_placement=tuple(int(r) for r in fab["group_ranks"]),
            link_tiers=(str(fab["route"]),),
            collective_algorithm=None,
        )
        out.append(BenchPlanCaseV2(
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
            work_bytes=int(fab["fabric_bytes"]),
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
                rev_by_cid[cid].append(ReverseIndexEntry(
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
            if ck.ordered_rank_placement:
                max_world = max(max_world, max(ck.ordered_rank_placement) + 1, len(ck.ordered_rank_placement))
            stage_tag = "s1_joint" if ck.kind == "collective" else "s0_local"
            node_obj: dict[str, Any] = {
                "node_id": "n0",
                "kind": ck.kind,
                "builder": ck.bench_builder,
                "upstream_abi": ck.upstream_abi,
                "abi_backend": ck.abi_backend,
            }
            if ck.ordered_rank_placement:
                node_obj["group_ranks"] = list(ck.ordered_rank_placement)
            if ck.per_expert_token_counts:
                node_obj["per_expert_token_counts"] = list(ck.per_expert_token_counts)
            cases_by_cid[cid] = BenchPlanCaseV2(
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
                    ranks_f = fab_case.canonical_key.ordered_rank_placement
                    if ranks_f:
                        max_world = max(max_world, max(ranks_f) + 1, len(ranks_f))
        ordered_cases = tuple(cases_by_cid[cid] for cid in sorted(cases_by_cid))
        ordered_rev = {cid: tuple(rev_by_cid.get(cid, ())) for cid in sorted(cases_by_cid)}
        digest = _short_digest([c.case_id for c in ordered_cases])
        has_joint = any(c.stage == "s1_joint" for c in ordered_cases)
        plan = BenchPlanV2(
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
) -> BenchPlanV2 | dict[str, Any]:
    """Build one sealed ``BenchPlanV2`` (or v1-compat dict when ``compat_v1=True``)."""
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
    return render_subgraph_plan_v1_compat(chosen) if compat_v1 else chosen


def render_subgraph_plan_v1_compat(plan_v2: BenchPlanV2) -> dict[str, Any]:
    """Project a sealed ``BenchPlanV2`` losslessly to ``mindie-bench-subgraph-plan/1``."""
    v1_cases: list[dict[str, Any]] = []
    v1_rev: dict[str, list[dict[str, Any]]] = {}
    exec_modes: set[str] = set()
    for case in plan_v2.cases:
        ck = case.canonical_key
        exec_modes.add(case.capture_mode)
        v1_nodes: list[dict[str, Any]] = []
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
                "dtype": ck.dtypes.get("input", "bf16"),
                "output_dtype": ck.dtypes.get("output", ck.dtypes.get("input", "bf16")),
                "layout": ck.layouts.get("input", "ND"),
                "shape": dict(ck.canonical_shapes),
                "inputs": [],
                "outputs": [],
                "implementation": ck.upstream_abi,
                "implementation_source": "builder_upstream_abi",
                "kernel": ck.upstream_abi,
                **({"group_ranks": list(ck.ordered_rank_placement)} if ck.ordered_rank_placement else {}),
            })
        entries = plan_v2.reverse_index.get(case.case_id, ())
        occ_total = sum(e.occurrence_count for e in entries)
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
            **({"group_ranks": list(ck.ordered_rank_placement)} if ck.ordered_rank_placement else {}),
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
            "splits": dict(sorted(Counter(c["split"] for c in v1_cases).items())),
            "by_stage": dict(sorted(Counter(c["stage"] for c in v1_cases).items())),
            "occurrences": sum(c["occurrence_count"] for c in v1_cases),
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


def parse_parallel_arm_tokens(tokens: Sequence[str]) -> tuple[str, ...]:
    """Normalize comma/whitespace-separated parallel-arm tokens for ``enumerate_parallel_arms``."""
    out: list[str] = []
    for tok in tokens:
        for part in str(tok or "").split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in out:
                out.append(cleaned)
    return tuple(out)


__all__ = [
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
    "render_subgraph_plan_v1_compat",
    "resolve_abi_backend",
    "resolve_builder_strict",
    "resolve_collective_cosets",
    "resolve_collective_group_ranks",
    "resolve_fabric_collective_abi",
    "resolve_onboarding_builder_and_abi",
    "slot_plan_for",
]
