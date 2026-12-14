#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Live Law 5 v2 silicon three-band accuracy verifier and operator coverage gate.

[Role] Re-evaluate Law 5 v2 A3/A5 silicon measurements strictly through live
  ``mindie_sim`` execution (``compose_case`` -> ``apply_sku_observed_clock`` ->
  ``parse_case`` -> ``build_export_bundle`` / ``replay_step_dag_us`` /
  ``operator_costs``), enforce clock pre-normalization, three volatility bands
  (C > B > A), simultaneous Small/M-Knee/Large regime gating, zero trend/cliff
  direction inversions, physics bound invariants (``pred_us >= l_star_us`` and
  matched ``l_star_us <= p50_us``), capture-floor diagnostics, non-regression
  baseline ratcheting, and operator-module operator coverage auditing.
[Invariants] Rejects any pre-baked ``predicted_*`` or ``sim_us`` shortcut keys;
  empty slices fail closed; upper-tail nearest-rank P90 catches 1-of-10
  outliers; unknown fabric builders fail closed (never default to AllReduce or
  pass API bytes as wire ``link_bytes``); never drops ``aclgraph`` samples from
  fail-closed scoring denominators; segregates out-of-band clocks into
  ``env_disqualified_clock``; preserves full accounting of non-scored statuses,
  segregated benchmark contract mismatches, and deferred fault files.
[Timeouts & Locks] Prebuilds C11 accel once in parent before worker fan-out;
  guards per-cell evaluation with POSIX ``SIGALRM`` plus a parent-side hard
  ``SIGKILL`` forked worker watchdog (``--cell-timeout-s``).
  Read-only over store/gold/deliverables directories; no cross-process locks.
[Side-Effect Policy] Writes only to user-specified ``--write-baseline`` JSON
  and ``--write-report`` Markdown paths (plus stdout summary). Never mutates
  repository source files or campaign stores.
"""
from __future__ import annotations

import argparse
import ast
import gc
import gzip
import hashlib
import heapq
import json
import math
import multiprocessing as mp
import os
import re
import signal
import statistics
import sys
import time
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from importlib import import_module
from multiprocessing.connection import wait as _mp_wait
from pathlib import Path, PurePosixPath
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.reconciliation import P90, percentile
from mindie_agent.contracts.reconciliation import effective_ape_pct as grade_effective_ape_pct
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.reconciliation.campaign_integrity import (
    _grade_effective_apes,
    apply_sku_observed_clock,
    extract_observed_clock_mhz,
    nominal_spec_for_sku,
    verify_clock_in_band,
)
from mindie_agent.sim.reconciliation.contracts import CampaignIntegrityError, Law5TolerancePolicy
from mindie_agent.sim.reconciliation.ruler import (
    DEFAULT_TIMED_NODES,
    bind_case_prediction_reference,
)
from mindie_agent.sim.schema.bench_matrix import (
    CampaignCaseRecord,
    CanonicalKernelKey,
    ReverseIndexEntry,
    normalize_collective_family,
)
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.parallel import ParallelSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "ci" / "sim"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# ---------------------------------------------------------------------------
# Authoritative Law 5 v2 Silicon Band, Regime, Clock & Ratchet Constants
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "mindie-sim.law5-silicon-bands/2"
SIM_CLOCK_OPERATOR = "elapsed_span"
REASON_INCOMPARABLE_BASELINE_SCHEMA = "incomparable_baseline_schema"
REASON_INCOMPARABLE_POINT_MANIFEST = "incomparable_point_manifest"
REASON_EMPTY_COMPARISON_SCOPE = "empty_comparison_scope"
L2_MAX_VALID_ASSIGNMENTS = 2
L2_MAX_CAUSAL_SOLUTIONS = 32
CATALOG_MIN_PROBE_LAYERS = 1
CATALOG_PROBE_FULL_ARITY = 12
CATALOG_PROBE_LEGACY_ARITY = 9
FABRIC_DEVICE_ALIGN = 2

DISPOSITION_SCORED = "scored"
DISPOSITION_MISMATCH = "benchmark_contract_mismatch"
DISPOSITION_EVAL_ERROR = "eval_error"
DISPOSITION_UNEXECUTED_CAP = "unexecuted_cell_cap"
DISPOSITION_FLOOR_DISQUALIFIED = "env_disqualified_aclgraph_timer_floor"
DISPOSITION_FLOOR_AMBIGUOUS = "env_ambiguous_aclgraph_floor_transition"
DISPOSITION_SHELL_DIAGNOSTIC = "aclgraph_shell_diagnostic_only"
DISPOSITION_MISSING = "missing"

M2_DISPOSITION_BARE_ELIGIBLE = "bare_kernel_eligible"
M2_DISPOSITION_FLOOR_DISQUALIFIED = DISPOSITION_FLOOR_DISQUALIFIED
M2_DISPOSITION_FLOOR_AMBIGUOUS = DISPOSITION_FLOOR_AMBIGUOUS
M2_DISPOSITION_FLOOR_CENSORED = "aclgraph_empty_control_censored"
M2_DISPOSITION_SHELL_DIAGNOSTIC = DISPOSITION_SHELL_DIAGNOSTIC
SHELL_DIAGNOSTIC_M2_DISPOSITIONS: frozenset[str] = frozenset({
    M2_DISPOSITION_SHELL_DIAGNOSTIC,
    M2_DISPOSITION_FLOOR_CENSORED,
})
FLOOR_DISQUALIFIED_M2_DISPOSITIONS: frozenset[str] = frozenset({
    M2_DISPOSITION_FLOOR_DISQUALIFIED,
    M2_DISPOSITION_FLOOR_AMBIGUOUS,
})
A3_DIE_HBM_PEAK_BYTES_PER_S = 1.6e12
A5_DIE_HBM_PEAK_BYTES_PER_S = 4.0e12
US_PER_SECOND = 1e6
_KV_COMPRESS_GROUP_SIZE = 128
_KV_COMPRESS_SCALE_BYTES = 2
_KV_COMPRESS_ALU_OPS = 14
_KV_COMPRESS_REDUCE_OPS = 2
_KV_COMPRESS_SYNC_FLAGS = 4
_KV_COMPRESS_QUANT_ABIS: frozenset[str] = frozenset({
    "aclnnKvCompressEpilog",
    "aclnnDynamicBlockQuant",
})
_MC2_FULLMESH_RECIPE = "arch35_fullmesh_resource_phase"
_MC2_SHAPE_ALIGN_BUILDERS: frozenset[str] = frozenset({
    "mc2_dispatch",
    "mc2_combine",
    "mc2_dispatch_v3",
    "mc2_combine_v3",
})
_LIGHTNING_INDEXER_QUANT_LEDGER_KEY = "quant_indexer_arch35_work"
_LIGHTNING_INDEXER_DEFAULT_BLOCK_SIZE = 128
_LIGHTNING_INDEXER_INDEX_BYTES = 4
_LIGHTNING_INDEXER_SCORE_BYTES = 4
_LIGHTNING_INDEXER_FP8_SCALE_BYTES = 2
_LIGHTNING_INDEXER_MX_GROUP = 32
_LIGHTNING_INDEXER_DEFAULT_CORES = 24
_CANDIDATE_MERGE_ABIS: frozenset[str] = frozenset({
    "_merge_owner_prefix",
    "_merge_candidates",
})
_INCRE_FLASH_ATTN_BUILDERS: frozenset[str] = frozenset({
    "incre_flash_attention",
    "fused_infer_attention",
})
_L1_SHAPE_ALIGN_KV_COMPRESS_BUILDERS: frozenset[str] = frozenset({
    "kv_compress_epilog",
})
_L1_SHAPE_ALIGN_LIGHTNING_INDEXER_BUILDERS: frozenset[str] = frozenset({
    "lightning_indexer",
})
_L1_SHAPE_REBIND_GEMM_BUILDERS: frozenset[str] = frozenset({
    "matmul",
    "quant_matmul",
    "dense_gemm",
    "gemm",
    "linear",
    "grouped_matmul",
})
_UB_FULLMESH_ROUTE_PREFIX = "intra_node_ub"
_COMPOSITE_ROTARY_FALLBACK_ABIS: frozenset[str] = frozenset({"add"})
_COMPOSITE_VECTOR_MUL_GATE_ABIS: frozenset[str] = frozenset({"add", "sigmoid"})
_COMPOSITE_SWIGLU_CLIP_ABIS: frozenset[str] = frozenset({"clipbyvalue"})
_COMPOSITE_TWO_INPUT_MULT = 2.0
_COMPOSITE_THREE_INPUT_MULT = 3.0
_DENSE_E1_GROUPS = 1
_SHAPE_RANK_4D = 4
_V41_PARTIAL_ROTARY_RECIPES: frozenset[str] = frozenset({
    "q_rotary",
    "kv_rotary",
    "output_inverse_rotary",
})
_ROTARY_MUL_ABI_TOKEN = "npu_rotary_mul"
_ROTARY_COS_SIN_TENSORS = 2.0
_ROTARY_OPS_PER_ELEM = 3.5
_ROTARY_EVEN_MOD = 2
_MLA_GROUPED_OUTPUT_RECIPES: frozenset[str] = frozenset({
    "grouped_output_a",
    "grouped_output_b",
})
_GROUPED_MOE_VALID_LAYOUTS_B: frozenset[str] = frozenset({
    "NZ",
    "FRACTAL_NZ",
    "FRACTAL_NZ_C0_16",
    "FRACTAL_NZ_C0_32",
    "ND",
    "CONTIGUOUS",
})
_GROUPED_MOE_STALE_META_KEYS: tuple[str, ...] = (
    "requested_abi",
    "abi",
    "megamoe_geometry",
    "grouped_moe_geometry",
    "group_list",
    "group_list_type",
    "cumulative",
    "valid_rows",
    "routed_rows",
    "allocated_rows",
    "expected_row_scale",
    "enable_dbo",
    "dbo_split",
    "enable_fused_mc2",
    "shared_intermediate",
    "f",
    "F",
    "moe_intermediate",
    "expert_rows",
    "scale_group_size",
)
_GROUPED_MOE_SCALE_META_KEYS: tuple[str, ...] = (
    "weight_scale_format",
    "weight_scale_dtype",
    "act_scale_dtype",
    "activation_scale_format",
    "weight_block",
    "weight_representation",
)
_QUANT_MATMUL_E8M0_TOKENS: frozenset[str] = frozenset({"fp8_e8m0", "e8m0"})
_TRANS_QUANT_PARAM_KERNEL_MARKER = "transquantparamv2"
_QUANT_LOWBIT_FP4_TOKENS: frozenset[str] = frozenset({"mxfp4", "mx_fp4", "fp4", "fp4_e2m1"})
_QUANT_FP8_OPERAND_TOKENS: frozenset[str] = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2", "hifloat8", "hif8", "mxfp8", "mx_fp8"})
_QUANT_INT8_OPERAND_TOKENS: frozenset[str] = frozenset({"int8", "w8a8"})
_QUANT_INT4_OPERAND_TOKENS: frozenset[str] = frozenset({"int4", "w4a8"})
_STORE_CHUNK_TARGET_BYTES = 16 * 1024 * 1024
_MC2_CARRIER_MODEL = "deepseek-v3.2"
_MC2_CARRIER_LAYERS = 4
_MC2_CARRIER_EXPERTS = 256
_EXECUTED_REPLICA_STAGE_RE = re.compile(r"@r(\d+):s(\d+)\b")

SUPPORTED_CLOCK_OPERATORS: frozenset[str] = frozenset({"elapsed_span", "busy_union"})
EXPECTED_OPERATOR_MODULE_COUNT = 286
EXPECTED_ZERO_DEF_OPERATOR_LEAVES = 10
CATALOG_PROBE_MIN_MOE_LAYERS = 4
CATALOG_PROBE_MAX_MOE_LAYERS = 8
MHC_STREAM_MIX_WIDTH_DIVISOR = 4
GROUPED_MATMUL_FP8_DTYPE_TOKENS: frozenset[str] = frozenset({"fp8_e4m3", "hifloat8"})
A3_FLOOR_DISQUALIFY_MAX_US = 310.0
A3_FLOOR_AMBIGUOUS_MAX_US = 350.0
A5_DEFAULT_EMPTY_GRAPH_FLOOR_US = 15.43
A3_CLEAN_EMPTY_GRAPH_FLOOR_US = 9.73
A3_FLOORED_EMPTY_GRAPH_FLOOR_US = 283.0
SHA256_HEX_LENGTH = 64
SHA256_STREAM_CHUNK_BYTES = 65536
STORE_SCHEMA_V2 = "campaign_store_v2"
STORE_SCHEMA_V3 = "campaign_store_v3"

LINK_TIER_TO_SCOPE: Mapping[str, str] = {
    "d2d_intra_package": "package",
    "d2d_intra_node": "node",
    "d2d_inter_node": "cross_node",
}
SCOPE_TO_LINK_TIER: Mapping[str, str] = {
    "package": "d2d_intra_package",
    "node": "d2d_intra_node",
    "cross_node": "d2d_inter_node",
}
SCOPE_RANK_ORDER: Mapping[str, int] = {
    "package": 0,
    "node": 1,
    "cross_node": 2,
}

BAND_A = "A"
BAND_B = "B"
BAND_C = "C"

BAND_A_STREAMING_MIN_US = 50.0


BAND_C_MICRO_MAX_US = Law5TolerancePolicy(BAND_C).atol_below_us
BAND_C_MICRO_ATOL_US = Law5TolerancePolicy(BAND_C).atol_us

CV_NOISE_MULT = 1.5
TILE_CLIFF_STRIDE = 128
TILE_CLIFF_WINDOW = 16
PREFIX_CACHE_BLOCK_TOKENS = 128
RATCHET_MAX_REGRESSION_PCT = 0.5

INDEXER_EXPAND_RATIO = 4
INDEXER_SEQ_ABS_THRESHOLD = 16
SHAPE_RANK_3D = 3
CATALOG_OVERLAY_LAYERS = 2
CATALOG_OVERLAY_TP = 2
CATALOG_OVERLAY_EP = 8
CATALOG_OVERLAY_MTP_TOKENS = 3

CLOCK_MIN_RATIO = 0.90
CLOCK_MAX_RATIO = 1.15

L2_BOUNDARY_LOW_MULT = 0.5
L2_BOUNDARY_HIGH_MULT = 1.5
GEMM_FULL_WAVE_MULT = 4
REGIME_MIN_POPULATED_BUCKETS = 2
REGIME_MIN_DISTINCT_POINTS = 3
REGIME_TERTILE_DIVISOR = 3

CAPTURE_FLOOR_SOC_ARCH = "A3"
CAPTURE_FLOOR_MIN_US = 275.0
CAPTURE_FLOOR_MAX_US = 298.0
A3_ACLGRAPH_COHORT_CLEAN = "a3_aclgraph_clean_4envs"
A3_ACLGRAPH_COHORT_FLOORED = "a3_aclgraph_floored_11envs"
A3_ACLGRAPH_COHORT_UNKNOWN = "unknown"
A3_CLEAN_ACLGRAPH_ENV_FINGERPRINTS: frozenset[str] = frozenset({
    "env-ascend910_9362-cann9.3.0-53cd526bf99e3ccd",
    "env-ascend910_9362-cann9.3.0-5464b686a8539171",
    "env-ascend910_9362-cann9.3.0-8f3292a748ff32e0",
    "env-ascend910_9362-cann9.3.0-a7ffb9caa8bbc514",
})
A3_FLOORED_ACLGRAPH_ENV_FINGERPRINTS: frozenset[str] = frozenset({
    "env-ascend910_9362-cann9.3.0-2938e1c41bf5ad58",
    "env-ascend910_9362-cann9.3.0-30cc8ba81e624d89",
    "env-ascend910_9362-cann9.3.0-461983802b6a4d2a",
    "env-ascend910_9362-cann9.3.0-48f6cdd10f28ed4d",
    "env-ascend910_9362-cann9.3.0-59e2afc6999f39a8",
    "env-ascend910_9362-cann9.3.0-616d33301fe43144",
    "env-ascend910_9362-cann9.3.0-76dd033e33c51c89",
    "env-ascend910_9362-cann9.3.0-b806f7c5d8f4a9ab",
    "env-ascend910_9362-cann9.3.0-c68af5f11576b8c1",
    "env-ascend910_9362-cann9.3.0-d6330615c266b48b",
    "env-ascend910_9362-cann9.3.0-dde73668e42d2036",
})
A5_SINGLE_ENV_FINGERPRINTS: frozenset[str] = frozenset({
    "env-ascend950dt_9582-cann9.3.0-3fa000d42b118dcf",
})
EMPTY_GRAPH_CONTROL_BY_FINGERPRINT_US: Mapping[str, float] = {
    **{fp: A3_CLEAN_EMPTY_GRAPH_FLOOR_US for fp in A3_CLEAN_ACLGRAPH_ENV_FINGERPRINTS},
    **{fp: A3_FLOORED_EMPTY_GRAPH_FLOOR_US for fp in A3_FLOORED_ACLGRAPH_ENV_FINGERPRINTS},
    **{fp: A5_DEFAULT_EMPTY_GRAPH_FLOOR_US for fp in A5_SINGLE_ENV_FINGERPRINTS},
}

MISMATCH_ABI = "abi_mismatch"
MISMATCH_BUILDER = "builder_mismatch"
MISMATCH_V2_CONV1D_UPDATE = "v2_defect_m1_1_conv1d_update_in_prefill"
MISMATCH_V2_STATIC_ADD_RMS_NORM_QUANT = "v2_defect_m1_2_static_add_rms_norm_quant"
MISMATCH_V2_VOCAB_EMBEDDING_FLATTENED = "v2_defect_m1_3_vocab_embedding_flattened"
MISMATCH_V2_PACK_INDICES_STRIDED_GATHER = "v2_defect_m1_4_pack_indices_strided_gather"
MISMATCH_V2_MHC_STREAM_MIX_WIDTH = "v2_defect_mhc_stream_mix_width_div4"
MISMATCH_V2_GROUPED_MATMUL_INT8_FP8 = "v2_defect_grouped_matmul_int8_fp8_label"
MISMATCH_V2_CAUSAL_CONV_SUBTENSOR = "v2_defect_causal_conv1d_fn_subtensor"
MISMATCH_V2_A5_QUANT_MATMUL_AMBIGUOUS_SCALE = "v2_defect_a5_quant_matmul_ambiguous_scale_abi"
MISMATCH_DUMMY_K1_MEGA_MOE = "dummy_k1_mega_moe"
MISMATCH_POOLED_INDEXER = "pooled_indexer_expansion"
MISMATCH_SHAPE = "shape_mismatch"
MISMATCH_SPARSE_VS_DENSE_MLA = "sparse_vs_dense_mla"
MISMATCH_KV_DTYPE = "kv_dtype_mismatch"
MISMATCH_CAUSAL_MASK = "causal_mask_mismatch"
MISMATCH_DCP_SHARDING = "dcp_sharding_mismatch"
HISTORICAL_V2_DEFECT_MISMATCH_REASONS: frozenset[str] = frozenset({
    MISMATCH_V2_CONV1D_UPDATE,
    MISMATCH_V2_STATIC_ADD_RMS_NORM_QUANT,
    MISMATCH_V2_VOCAB_EMBEDDING_FLATTENED,
    MISMATCH_V2_PACK_INDICES_STRIDED_GATHER,
    MISMATCH_V2_MHC_STREAM_MIX_WIDTH,
    MISMATCH_V2_GROUPED_MATMUL_INT8_FP8,
    MISMATCH_V2_CAUSAL_CONV_SUBTENSOR,
    MISMATCH_V2_A5_QUANT_MATMUL_AMBIGUOUS_SCALE,
    MISMATCH_DUMMY_K1_MEGA_MOE,
    MISMATCH_POOLED_INDEXER,
})
BENCHMARK_MISMATCH_REASONS: tuple[str, ...] = (
    MISMATCH_ABI,
    MISMATCH_BUILDER,
    MISMATCH_V2_CONV1D_UPDATE,
    MISMATCH_V2_STATIC_ADD_RMS_NORM_QUANT,
    MISMATCH_V2_VOCAB_EMBEDDING_FLATTENED,
    MISMATCH_V2_PACK_INDICES_STRIDED_GATHER,
    MISMATCH_V2_MHC_STREAM_MIX_WIDTH,
    MISMATCH_V2_GROUPED_MATMUL_INT8_FP8,
    MISMATCH_V2_CAUSAL_CONV_SUBTENSOR,
    MISMATCH_V2_A5_QUANT_MATMUL_AMBIGUOUS_SCALE,
    MISMATCH_DUMMY_K1_MEGA_MOE,
    MISMATCH_POOLED_INDEXER,
    MISMATCH_SHAPE,
    MISMATCH_SPARSE_VS_DENSE_MLA,
    MISMATCH_KV_DTYPE,
    MISMATCH_CAUSAL_MASK,
    MISMATCH_DCP_SHARDING,
)
P99_UPPER_TAIL_NUMERATOR = 99
P99_UPPER_TAIL_DENOMINATOR = 100
ALLREDUCE_RING_PHASES = 2
MIN_FABRIC_PARTICIPANTS = 2
CLOCK_GROUP_ROUND_DIGITS = 1
CAUSAL_MASK_DENSE_EQUIV_RATIO = 0.94
CAUSAL_TRIANGLE_DIVISOR = 2.0
SHAPE_RANK_2D = 2
FORBIDDEN_SHORTCUT_KEY_PREFIXES: tuple[str, ...] = ("predicted_",)
FORBIDDEN_SHORTCUT_EXACT_KEYS: frozenset[str] = frozenset({
    "sim_us",
    "sim_ms",
    "sim_ns",
    "sim_reference",
    "roofline_l*",
    "roofline_l_star",
    "roofline_l_star_us",
})
DENSE_FIA_PREFILL_BUILDERS = frozenset({"fusion_attention", "fused_infer_attention"})
BLOCK_SPARSE_NATIVE_KINDS = frozenset({
    "aclnngenericblocksparseattention",
    "aclnnblocksparseattention",
})
_DTYPE_NORM_MAP: Mapping[str, str] = {
    "bfloat16": "bf16",
    "bf16": "bf16",
    "float16": "fp16",
    "fp16": "fp16",
    "float32": "fp32",
    "fp32": "fp32",
    "float8_e4m3fn": "fp8_e4m3",
    "fp8_e4m3fn": "fp8_e4m3",
    "fp8_e4m3": "fp8_e4m3",
    "fp8": "fp8_e4m3",
    "hifloat8": "hifloat8",
    "hifp8": "hifloat8",
    "hif8": "hifloat8",
    "int8": "int8",
    "c8": "int8",
    "int4": "int4",
    "fp4_e2m1": "fp4_e2m1",
    "mxfp4": "fp4_e2m1",
    "fp4": "fp4_e2m1",
}
INDEXER_BUILDERS = frozenset({"lightning_indexer", "pool_key_indexer"})
NORM_HEAD_CHECK_BUILDERS = frozenset({"rms_norm", "gemma_rms_norm", "layer_norm"})
ROTARY_HEAD_CHECK_BUILDERS = frozenset({"rotary_embedding", "split_qkv_rmsnorm_rope"})
DENSE_GEMM_SHAPE_BUILDERS = frozenset({"matmul", "quant_matmul"})
ROUTING_CONFLICT_TOKENS: tuple[str, ...] = (
    "combine", "dispatch", "finalize_routing", "init_routing",
)
CATALOG_PRIMARY_OVERLAY_SKUS: tuple[str, ...] = (
    "Ascend910_9362",
    "Ascend950DT_9582",
)
_INDEX_SCORES_OP_SUFFIX = ".index_scores"
_INDEX_TOPK_OP_SUFFIX = ".index_topk"
_INDEX_LIGHTNING_OP_SUFFIX = ".index_lightning"
_RECURRENT_MICRO_SUFFIXES: tuple[str, ...] = (
    ".recurrent_scan", ".chunk_kda", ".recurrent_output", ".recurrent_local",
)
_RECURRENT_MICRO_FIRST_INDEX = 0
_RECURRENT_ALIAS_SUFFIX_MAP: Mapping[str, tuple[str, ...]] = {
    ".recurrent_scan": (".recurrent_scan0", ".recurrent_scan0_seg0", ".decode_recurrent_scan", ".gdn_state"),
    ".chunk_kda": (".chunk_kda0", ".recurrent_scan0", ".recurrent_scan0_seg0", ".recurrent_scan"),
    ".recurrent_output": (".recurrent_output0", ".gdn_output"),
    ".recurrent_local": (".recurrent_local0", ".chunk_products0", ".wy_transform0", ".gdn_prepare"),
}
_RECURRENT_NUMBERED_SUFFIX_RE = re.compile(r"\.(recurrent_scan|chunk_kda|recurrent_output|recurrent_local)\d+$")
_OP_ID_LAYER_RE = re.compile(r"\.l(\d+)\.")
_ROUTING_INDEX_BYTES = 4
_SLOT_INDEX_BYTES = 8
_NOAUX_BIAS_BYTES = 4
_TOPK_VALUE_INDEX_EXTRA_BYTES = 4
_LOG2_FLOOR_CANDIDATES = 2
_M1_4_PACK_INDICES_BUILDERS: frozenset[str] = frozenset({"strided_gather", "vector_pack_indices"})
_L1_SHAPE_ALIGN_VECTOR_BUILDERS: frozenset[str] = frozenset({
    "tensor_fill", "tensor_copy", "ssm_state_gather", "ssm_state_scatter",
    "gated_mul_add", "tensor_pad", "dtype_cast", "dcp_output_pack", "dcp_query_pack",
    "vector_add", "muls_add", "vector_mul_gate", "sigmoid", "gelu", "l2_norm",
    "rms_norm", "rmsnorm", "gemma_rms_norm", "add_rms_norm", "rms_norm_quant",
    "add_rms_norm_quant", "rms_norm_gated", "layer_norm", "dynamic_quant",
})
_L1_SHAPE_ALIGN_CAUSAL_CONV_BUILDERS: frozenset[str] = frozenset({
    "causal_conv1d_fn", "causal_conv1d_fwd", "causal_conv1d_update",
})
_L1_SHAPE_ALIGN_TRIL_BUILDERS: frozenset[str] = frozenset({
    "kda_triangular_solve",
})
_CAUSAL_CONV_DEFAULT_STATE_LEN = 4
_CAUSAL_CONV_OPS_PER_TAP = 2
_TRIL_DEFAULT_CHUNK = 64
_SELECT_HIDDEN_OP_ID = "select_hidden"
_SELECT_HIDDEN_ALIASES: tuple[str, ...] = (
    "draft0.select_hidden", "s0.select_hidden", "s1.select_hidden",
)
_L1_SHAPE_ALIGN_ACTIVATION_3D_BUILDERS: frozenset[str] = frozenset({
    "silu_mul", "swiglu", "swiglu_oai", "geglu",
})
_L1_SHAPE_ALIGN_ROUTING_BUILDERS: frozenset[str] = frozenset({"moe_init_routing", "moe_token_permute"})
_L1_SHAPE_ALIGN_TOPK_BUILDERS: frozenset[str] = frozenset({
    "moe_gating_topk", "moe_gating_topk_hash", "indexer_topk",
})
_L1_SHAPE_ALIGN_KV_SCATTER_BUILDERS: frozenset[str] = frozenset({
    "scatter_index_cache", "scatter_pa_kv_cache", "kv_cache_write",
})
_ICW_SCATTER_RECIPES: frozenset[str] = frozenset({
    "scatter_pa_kv_cache", "kv_store", "qsa_index_cache_write",
    "cache_key", "cache_value", "compressed_store", "cann_indexer_quant_cache_c8",
})
_KV_TWO_PLANES = 2
_GEMM_FLOPS_PER_MAC = 2.0
_L2_VECTOR_TWO_INPUT_BUILDERS: frozenset[str] = frozenset({
    "add_rms_norm", "add_rms_norm_quant", "vector_add", "muls_add",
    "vector_mul_gate", "gated_mul_add", "silu_mul", "swiglu", "swiglu_oai", "geglu",
})
_L2_BUILDER_CANONICAL_RECIPE: Mapping[str, tuple[str, str]] = {
    "matmul": ("gemm", ""),
    "quant_matmul": ("gemm", ""),
    "dense_gemm": ("gemm", ""),
    "gemm": ("gemm", ""),
    "linear": ("gemm", ""),
    "grouped_matmul": ("grouped_gemm", ""),
    "grouped_matmul_swiglu_quant": ("grouped_gemm", ""),
    "rms_norm": ("rmsnorm", ""),
    "rmsnorm": ("rmsnorm", ""),
    "gemma_rms_norm": ("rmsnorm", ""),
    "add_rms_norm": ("add_rmsnorm", ""),
    "rms_norm_quant": ("rmsnorm_quant", ""),
    "add_rms_norm_quant": ("add_rmsnorm_quant", ""),
    "rms_norm_gated": ("elementwise", ""),
    "layer_norm": ("layernorm", ""),
    "l2_norm": ("elementwise", ""),
    "dynamic_quant": ("quantize", "dynamic_quantize"),
    "dequant_swiglu_quant": ("quantize", "dynamic_quantize"),
    "swiglu_dynamic_quant": ("quantize", "dynamic_quantize"),
    "rotary_embedding": ("rotary", ""),
    "split_qkv_rmsnorm_rope": ("rotary", ""),
    "vocab_embedding": ("embedding", ""),
    "scatter_pa_kv_cache": ("cache_store", "scatter_pa_kv_cache"),
    "scatter_index_cache": ("cache_store", "scatter_pa_kv_cache"),
    "kv_cache_write": ("cache_store", "scatter_pa_kv_cache"),
    "kv_compress_epilog": ("kv_compress_epilog", "kv_compress_epilog"),
    "indexer_topk": ("topk", "index_topk"),
    "moe_gating_topk": ("topk", "moe_gating_topk"),
    "moe_gating_topk_hash": ("topk", "moe_gating_topk"),
    "moe_init_routing": ("routing", "moe_init_routing_v3"),
    "moe_token_permute": ("routing", "moe_init_routing_v2"),
    "moe_token_unpermute": ("routing", ""),
    "strided_gather": ("tensor_select", "strided_gather"),
    "tensor_pad": ("pad", ""),
    "dtype_cast": ("cast", ""),
    "tensor_copy": ("tensor_copy", ""),
    "tensor_fill": ("tensor_fill", ""),
    "ssm_state_gather": ("state_gather", ""),
    "ssm_state_scatter": ("state_scatter", ""),
    "swiglu": ("swiglu", ""),
    "swiglu_oai": ("swiglu", ""),
    "silu_mul": ("activation", ""),
    "geglu": ("activation", ""),
    "gelu": ("activation", ""),
    "sigmoid": ("activation", ""),
    "softmax": ("activation", ""),
    "vector_add": ("elementwise", ""),
    "muls_add": ("elementwise", ""),
    "vector_mul_gate": ("elementwise", ""),
    "gated_mul_add": ("engram_apply", ""),
    "engram_ngram_hash": ("engram_query", ""),
    "ple_lookup": ("engram_gather", ""),
    "hc_pre": ("mhc", ""),
    "hc_post": ("mhc", ""),
    "hc_combine_norm": ("mhc", "hc_combine_rmsnorm"),
    "mhc_stream_mix": ("mhc", "hc_gate_mix"),
    "attn_res_prefix": ("attn_res_prefix", "attn_res_fwd"),
    "causal_conv1d_update": ("conv1d", ""),
    "causal_conv1d_fn": ("conv1d", ""),
    "causal_conv1d_fwd": ("conv1d", ""),
    "short_convolution": ("elementwise", "short_convolution"),
    "fused_gdn_gating": ("gdn_gating", ""),
    "dcp_lse_attention_merge": ("attention_merge", "dcp_lse_merge"),
    "dcp_query_pack": ("elementwise", ""),
    "dcp_output_pack": ("elementwise", ""),
    "fused_infer_attention": ("attention", ""),
    "fusion_attention": ("attention", ""),
    "incre_flash_attention": ("attention", ""),
    "absorbed_mla": ("mla", "absorbed_mla"),
    "paged_mla": ("mla", "absorbed_mla"),
    "sparse_flash_attention": ("attention", "sparse_flash_attention"),
    "block_sparse_attention_c8": ("attention", "block_sparse_attention_c8"),
    "mla_kv_compressor": ("elementwise", ""),
    "key_pool": ("elementwise", ""),
    "lightning_indexer": ("indexer", "sparse_indexer"),
    "pool_key_indexer": ("indexer", "pool_key_indexer"),
    "indexer_quant_cache": ("cache_store", "cann_indexer_quant_cache_c8"),
    "fused_recurrent_kda": ("recurrent_scan", ""),
    "chunk_kda_fwd": ("recurrent_scan", ""),
    "chunk_gated_delta_rule": ("recurrent_scan", ""),
    "recurrent_gated_delta_rule": ("recurrent_scan", ""),
    "kda_chunk_products": ("recurrent_local", ""),
    "kda_wy_transform": ("recurrent_local", ""),
    "kda_triangular_solve": ("triangular_solve", "triangular_solve0"),
    "rejection_sampler": ("acceptance", ""),
    "mla_prolog": ("mla_prolog", ""),
}

PERCENT_SCALE = 100.0
US_PER_MS = 1000.0
MIN_POSITIVE_US = 1e-9
METRIC_ROUND_DIGITS = 4
ARCHETYPE_MAX_LAYERS = 8

DEFAULT_MAX_POINTS_PER_SLICE = 30
DEFAULT_WORKERS = 64
DEFAULT_CELL_TIMEOUT_S = 240
_HARD_WATCHDOG_GRACE_S = 10.0
_HARD_WATCHDOG_POLL_S = 1.0
_HARD_WATCHDOG_MIN_POLL_S = 0.01
_HARD_WATCHDOG_JOIN_S = 2.0
_HARD_WATCHDOG_CLEANUP_S = 1.0
DEFAULT_TTFT_SLO_MS = 2000.0
DEFAULT_TPOT_SLO_MS = 50.0
DEFAULT_MIN_BATCHED_TOKENS = 4096
DEFAULT_MODEL_LEN_MARGIN = 64
DEFAULT_PROMPT_TOKENS = 128
DEFAULT_CATALOG_SEQ_LEN = 256
TOP_REPORT_FAILURES = 25
STRATIFIED_CLIFF_SHARE_DIVISOR = 6
OPERATOR_FAMILY_PATH_MIN_PARTS = 5
OPERATOR_FAMILY_PART_INDEX = 3
OPERATOR_MODULE_PART_INDEX = 4
CELL_INELIGIBLE_PENALTY = 1_000_000.0
CELL_FULL_LAYERS_COST_MULT = 4.0
CELL_PREFILL_COST_MULT = 1.5
EXIT_OK = 0
EXIT_FAIL = 1

REGIME_SMALL = "Small"
REGIME_KNEE = "M-Knee"
REGIME_LARGE = "Large"
REGIME_ORDER = (REGIME_SMALL, REGIME_KNEE, REGIME_LARGE)
BAND_ORDER = (BAND_A, BAND_B, BAND_C)

STORE_RESULT_FILES = (
    "s0_l1_results.jsonl",
    "s0_l2_results.jsonl",
    "s1_joint_results.jsonl",
)
SKU_SHORT_TO_CANONICAL: Mapping[str, str] = {
    "a3": "Ascend910_9362",
    "a5": "Ascend950DT_9582",
}
CANONICAL_TO_SKU_SHORT: Mapping[str, str] = {
    "Ascend910_9362": "a3",
    "Ascend950DT_9582": "a5",
}

_BAND_POLICIES = {band: Law5TolerancePolicy(band) for band in BAND_ORDER}
BAND_MED_LIMITS = {band: policy.median_ape_pct for band, policy in _BAND_POLICIES.items()}
BAND_P90_LIMITS = {band: policy.p90_ape_pct for band, policy in _BAND_POLICIES.items()}
BAND_POINT_LIMITS = BAND_P90_LIMITS
BAND_A_MED_PCT, BAND_B_MED_PCT, BAND_C_MED_PCT = (BAND_MED_LIMITS[band] for band in BAND_ORDER)
BAND_A_P90_PCT, BAND_B_P90_PCT, BAND_C_P90_PCT = (BAND_P90_LIMITS[band] for band in BAND_ORDER)
FABRIC_COLLECTIVE_RECIPES: Mapping[str, tuple[str, str]] = {
    "all_reduce": ("allreduce", "catalog_tp_allreduce"),
    "allreduce": ("allreduce", "catalog_tp_allreduce"),
    "all_gather": ("allgather", "catalog_sp_allgather"),
    "allgather": ("allgather", "catalog_sp_allgather"),
    "reduce_scatter": ("reduce_scatter", "catalog_sp_reduce_scatter"),
    "reducescatter": ("reduce_scatter", "catalog_sp_reduce_scatter"),
    "all_to_all": ("alltoall", "alltoall"),
    "alltoall": ("alltoall", "alltoall"),
    "all_to_all_v": ("alltoallv", "alltoall"),
    "alltoallv": ("alltoallv", "alltoall"),
    "alltoall_v": ("alltoallv", "alltoall"),
    "hcclalltoallv": ("alltoallv", "alltoall"),
    "p2p_send_recv": ("pp_p2p", "pp_p2p"),
    "p2p_send": ("pp_p2p", "pp_p2p"),
    "p2p_recv": ("pp_p2p", "pp_p2p"),
    "send_recv": ("pp_p2p", "pp_p2p"),
    "pp_p2p": ("pp_p2p", "pp_p2p"),
    "hcclsendrecv": ("pp_p2p", "pp_p2p"),
    "hcclsend": ("pp_p2p", "pp_p2p"),
    "hcclrecv": ("pp_p2p", "pp_p2p"),
}

COLLECTIVE_BUILDERS = frozenset({
    "all_reduce", "allreduce", "all_gather", "allgather",
    "reduce_scatter", "reducescatter", "all_to_all", "alltoall",
    "all_to_all_v", "alltoallv", "alltoall_v", "broadcast",
    "p2p_send", "p2p_recv", "p2p_send_recv", "quantized_all_reduce",
    "matmul_all_reduce", "all_gather_matmul", "matmul_reduce_scatter",
    "moe_distribute_dispatch", "moe_distribute_combine",
    "moe_dispatch", "moe_combine", "megamoe",
})
COLLECTIVE_BUILDER_PREFIXES = ("mc2_", "megamoe_", "hccl_", "all_reduce", "all_gather", "reduce_scatter", "all_to_all")
COLLECTIVE_FAMILIES = frozenset({
    "collective", "collectives", "allreduce", "all_reduce", "tp_allreduce",
    "quantized_all_reduce", "allgather", "all_gather", "dcp_allgather",
    "engram_broadcast", "engram_ids", "comm_overlap",
    "reduce_scatter", "reducescatter", "all_to_all", "alltoall", "all_to_all_v", "alltoallv",
    "mc2", "mc2_protocol", "megamoe", "sp_matmul_collective",
    "matmul_all_reduce", "all_gather_matmul", "matmul_reduce_scatter",
    "moe_dispatch", "moe_combine", "moe_transport",
    "p2p", "pp_p2p", "send_recv", "pipeline_comm",
    "cache_transfer", "state_publish", "state_transfer",
})

BAND_B_EXACT_BUILDERS = frozenset({
    "absorbed_mla", "fused_infer_attention", "incre_flash_attention", "fusion_attention",
    "sparse_flash_attention", "mixed_quant_sparse_mla", "block_sparse_attention_c8",
    "mla_kv_compressor", "lightning_indexer", "pool_key_indexer", "key_pool",
    "kv_compress_epilog", "chunk_gated_delta_rule", "fused_recurrent_kda",
    "chunk_kda_fwd", "fused_gdn_gating", "grouped_matmul",
})
BAND_B_BUILDER_PREFIXES = (
    "mla_prolog", "indexer_", "dcp_", "chunk_gdn_", "recurrent_",
    "kda_", "causal_conv1d_", "ssm_state_", "grouped_matmul", "moe_",
)
BAND_B_FAMILIES = frozenset({
    "attention", "mla", "paged_mla", "mla_prolog", "sparse_indexer", "sharedkv",
    "linear_attention", "recurrent", "kda", "causal_conv",
    "grouped_moe", "moe_routing", "mx_quant_matrix", "subgraph",
})

DENSE_GEMM_BUILDERS = frozenset({"matmul", "dense_gemm", "gemm", "quant_matmul", "linear"})
DENSE_GEMM_FAMILIES = frozenset({
    "gemm", "matmul", "matrix", "dense_gemm", "qkv_projection", "projection",
    "gate_up_projection", "down_projection", "latent_projection", "router",
    "index_projection", "logits", "quant_matmul",
})
LOW_BIT_QUANT_MARKERS = ("w4a8", "mxfp", "fp4", "int4", "mx_quant", "nf4")

STREAMING_VECTOR_EXACT = frozenset({
    "layer_norm", "geglu", "gelu", "silu_mul", "sigmoid", "dynamic_quant",
    "rotary_embedding", "split_qkv_rmsnorm_rope", "gated_mul_add", "dtype_cast",
    "vocab_embedding", "strided_gather", "attn_res_prefix", "ple_lookup",
})
STREAMING_VECTOR_PREFIXES = ("swiglu", "vector_", "tensor_", "mhc_", "hc_", "engram_", "scatter_")
STREAMING_VECTOR_FAMILIES = frozenset({
    "vector", "rmsnorm", "rmsnorm_quant", "add_rmsnorm", "add_rmsnorm_quant",
    "layer_norm", "quantize", "rotary", "cache_store", "embedding",
    "hyper_connections", "activation", "elementwise", "engram",
})

KV_OP_BUILDERS = frozenset({
    "absorbed_mla", "fused_infer_attention", "incre_flash_attention", "fusion_attention",
    "sparse_flash_attention", "mixed_quant_sparse_mla", "block_sparse_attention_c8",
    "lightning_indexer", "pool_key_indexer", "mla_kv_compressor",
})

_FALLBACK_BUILDER_TO_CANONICAL_FAMILY_MAP: Mapping[str, tuple[str, ...]] = {
    "all_reduce": ("allreduce", "all_reduce", "collective"),
    "allreduce": ("allreduce", "all_reduce", "collective"),
    "all_gather": ("allgather", "all_gather", "collective"),
    "allgather": ("allgather", "all_gather", "collective"),
    "reduce_scatter": ("reduce_scatter", "reducescatter", "collective"),
    "reducescatter": ("reduce_scatter", "reducescatter", "collective"),
    "all_to_all": ("alltoall", "all_to_all", "moe_transport", "collective"),
    "alltoall": ("alltoall", "all_to_all", "moe_transport", "collective"),
    "all_to_all_v": ("alltoallv", "all_to_all_v", "moe_transport", "collective"),
    "alltoallv": ("alltoallv", "all_to_all_v", "moe_transport", "collective"),
    "hcclalltoallv": ("alltoallv", "all_to_all_v", "moe_transport", "collective"),
    "matmul": (
        "gemm", "matmul", "matrix", "dense_gemm", "qkv_projection", "projection",
        "gate_up_projection", "down_projection", "latent_projection", "router",
        "index_projection", "logits", "quant_matmul", "gate_projection",
        "output_projection", "attention_qk", "attention_pv", "vision_merge",
    ),
    "quant_matmul": (
        "gemm", "matmul", "matrix", "dense_gemm", "qkv_projection", "projection",
        "gate_up_projection", "down_projection", "latent_projection", "router",
        "index_projection", "logits", "quant_matmul", "gate_projection",
        "output_projection", "attention_qk", "attention_pv", "vision_merge",
    ),
    "dense_gemm": (
        "gemm", "matmul", "matrix", "dense_gemm", "qkv_projection", "projection",
        "gate_up_projection", "down_projection", "latent_projection", "router",
        "index_projection", "logits", "quant_matmul", "gate_projection",
        "output_projection", "attention_qk", "attention_pv", "vision_merge",
    ),
    "gemm": (
        "gemm", "matmul", "matrix", "dense_gemm", "qkv_projection", "projection",
        "gate_up_projection", "down_projection", "latent_projection", "router",
        "index_projection", "logits", "quant_matmul", "gate_projection",
        "output_projection", "attention_qk", "attention_pv", "vision_merge",
    ),
    "linear": (
        "gemm", "matmul", "matrix", "dense_gemm", "qkv_projection", "projection",
        "gate_up_projection", "down_projection", "latent_projection", "router",
        "index_projection", "logits", "quant_matmul", "gate_projection",
        "output_projection", "attention_qk", "attention_pv", "vision_merge",
    ),
    "grouped_matmul": ("grouped_moe", "grouped_gemm", "moe", "mx_quant_matrix"),
    "rms_norm": ("rmsnorm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant", "layer_norm", "vector"),
    "rmsnorm": ("rmsnorm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant", "layer_norm", "vector"),
    "gemma_rms_norm": ("rmsnorm", "add_rmsnorm", "rmsnorm_quant", "layer_norm", "vector"),
    "add_rms_norm": ("add_rmsnorm", "add_rmsnorm_quant", "rmsnorm", "vector"),
    "rms_norm_quant": ("rmsnorm_quant", "add_rmsnorm_quant", "rmsnorm", "quantize", "vector"),
    "add_rms_norm_quant": ("add_rmsnorm_quant", "rmsnorm_quant", "add_rmsnorm", "rmsnorm", "quantize"),
    "rms_norm_gated": ("rms_norm_gated", "elementwise", "rmsnorm", "vector"),
    "layer_norm": ("layer_norm", "rmsnorm", "vector"),
    "dynamic_quant": ("quantize", "rmsnorm_quant", "add_rmsnorm_quant", "vector"),
    "rotary_embedding": ("rotary", "vector"),
    "split_qkv_rmsnorm_rope": ("rotary", "rmsnorm", "vector", "split", "qkv_split"),
    "vocab_embedding": ("embedding", "vocab_embedding"),
    "scatter_pa_kv_cache": ("cache_store", "kv_cache_write", "kv_cache", "scatter", "paged_attention", "vector"),
    "scatter_index_cache": ("cache_store", "kv_cache_write", "kv_cache", "scatter", "indexer", "vector"),
    "kv_cache_write": ("cache_store", "kv_cache_write", "kv_cache", "scatter"),
    "fusion_attention": ("attention",),
    "incre_flash_attention": ("attention",),
    "fused_infer_attention": ("attention",),
    "block_sparse_attention_c8": ("attention", "sparse_attention", "block_sparse_attention"),
    "sparse_flash_attention": ("attention", "sparse_attention", "mla"),
    "absorbed_mla": ("mla", "paged_mla", "attention"),
    "paged_mla": ("mla", "paged_mla", "attention"),
    "lightning_indexer": ("sparse_indexer", "indexer"),
    "pool_key_indexer": ("sparse_indexer", "indexer"),
    "indexer_topk": ("topk", "indexer", "sparse_indexer"),
    "chunk_gated_delta_rule": ("linear_attention", "recurrent", "recurrent_scan", "recurrent_vector", "gdn"),
    "recurrent_gated_delta_rule": ("linear_attention", "recurrent", "recurrent_scan", "recurrent_vector", "gdn"),
    "fused_recurrent_kda": ("linear_attention", "recurrent", "recurrent_scan", "recurrent_vector", "kda"),
    "chunk_kda_fwd": ("linear_attention", "recurrent", "recurrent_scan", "recurrent_vector", "kda"),
    "causal_conv1d_update": ("causal_conv", "conv", "vector"),
    "causal_conv1d_fwd": ("causal_conv", "conv", "vector"),
    "hc_pre": ("mhc", "hyper_connections", "vector"),
    "hc_post": ("mhc", "hyper_connections", "vector"),
    "hc_combine_norm": ("mhc", "hyper_connections", "vector"),
    "mhc_stream_mix": ("mhc", "hyper_connections", "vector"),
    "tensor_pad": ("pad", "tensor_pad", "copy", "vector"),
    "strided_gather": ("gather", "routing", "vector", "copy"),
    "swiglu_oai": ("swiglu", "activation", "vector"),
    "vector_add": ("elementwise", "residual_add", "add", "vector"),
    "vector_mul_gate": ("elementwise", "gate", "mul", "vector"),
    "sigmoid": ("activation", "elementwise", "vector"),
    "silu_mul": ("activation", "swiglu", "elementwise", "vector"),
    "swiglu": ("swiglu", "activation", "elementwise", "vector"),
    "geglu": ("activation", "elementwise", "vector"),
    "gelu": ("activation", "elementwise", "vector"),
    "dtype_cast": ("cast", "elementwise", "vector"),
    "tensor_copy": ("copy", "transpose", "pad", "reshape", "vector"),
    "moe_gating_topk": ("moe_routing", "routing", "router", "gating", "moe"),
    "moe_init_routing": ("moe_routing", "routing", "moe"),
    "moe_token_permute": ("moe_routing", "routing", "moe", "permute"),
    "moe_token_unpermute": ("moe_routing", "routing", "moe", "unpermute"),
}
BUILDER_TO_CANONICAL_FAMILY_MAP: Mapping[str, tuple[str, ...]] = getattr(
    import_module("mindie_agent.sim.export.matrix_projection"),
    "BUILDER_TO_CANONICAL_FAMILY_MAP",
    _FALLBACK_BUILDER_TO_CANONICAL_FAMILY_MAP,
)
BENCH_BUILDER_FAMILY_FALLBACK: Mapping[str, str] = {
    builder: fams[0] for builder, fams in BUILDER_TO_CANONICAL_FAMILY_MAP.items() if fams
}

QUANT_TAG_MAP: Mapping[str, tuple[str | None, str | None]] = {
    "native": (None, None),
    "bf16": ("bf16", "bf16"),
    "w8a8": ("w8a8_dynamic", "c8"),
    "w4a8_dyn": ("w4a8_dynamic", "c8"),
    "mxfp8_fp8kv": ("mxfp8", "fp8_e4m3"),
    "mxfp4_fp8kv": ("mxfp8_mxfp4", "fp8_e4m3"),
}

_ARM_TOKEN_RE = re.compile(r"^(pp|pcp|dcp|dp|tp|ep)(\d+)$")
_LOCAL_TP_RE = re.compile(r"^local_tp(\d+)$")
_CASE_ID_JSON_PREFIX = b'"case_id":"'
_CELL_ID_JSON_PREFIX = b'"cell_id":"'
_LEVEL_L1_JSON_TOKEN = b'"level":"L1"'
_QUOTE_BYTE = b'"'
_WIN_MLA_ATTN_KINDS = frozenset({"mla", "swa", "sliding_window", "window_mla"})
_SUBMODULE_STAGE_HINTS: tuple[tuple[str, str], ...] = (
    ("draft", "speculative_draft_block"),
    ("mtp", "speculative_draft_block"),
    ("dspark", "speculative_draft_block"),
    ("embed", "embed_logits_block"),
    ("logit", "embed_logits_block"),
    ("lm_head", "embed_logits_block"),
    ("attn", "attention_block"),
    ("attention", "attention_block"),
    ("mla", "attention_block"),
    ("gdn", "attention_block"),
    ("kda", "attention_block"),
    ("indexer", "attention_block"),
    ("conv", "attention_block"),
    ("moe", "moe_ffn_block"),
    ("ffn", "moe_ffn_block"),
    ("mlp", "moe_ffn_block"),
    ("expert", "moe_ffn_block"),
)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CampaignArmConfig:
    """Benchmark-only campaign options paired with canonical ``ParallelSpec``."""

    raw: str
    parallel: ParallelSpec = field(default_factory=ParallelSpec)
    sp: bool = False
    sparse_kv_offload: bool = False


@dataclass(frozen=True, slots=True)
class BoundReverseIndexRef:
    """Canonical ``ReverseIndexEntry`` paired with campaign-only reverse-index labels."""

    entry: ReverseIndexEntry
    case_id: str
    level: str
    block_stage: str = ""
    bench_builder: str = ""
    motif: str = ""
    native_layer_explicit: bool = True

    def occurrence_key(self) -> tuple[str, str, str, int, int, int | None, str]:
        """Delegate exact ``(cell_id, stage, scope, native_layer, replica, rank, op_id)`` key."""
        cid, stage, scope, layer, replica, rank, op = self.entry.occurrence_key()
        return cid, stage, scope, layer, replica, rank.value_or(None), op


@dataclass(frozen=True, slots=True)
class BoundCampaignCase:
    """Canonical ``CampaignCaseRecord`` + ``CanonicalKernelKey`` with campaign-only labels."""

    case: CampaignCaseRecord
    canonical_key: CanonicalKernelKey
    level: str
    normalized_clock_mhz: float
    env_fingerprint_id: str = ""
    source_file: str = ""
    timer: str = "event"

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        intern = sys.intern
        return (
            _unpickle_bound_campaign_case,
            (
                self.case,
                self.canonical_key,
                intern(self.level) if type(self.level) is str else self.level,
                self.normalized_clock_mhz,
                intern(self.env_fingerprint_id) if type(self.env_fingerprint_id) is str else self.env_fingerprint_id,
                intern(self.source_file) if type(self.source_file) is str else self.source_file,
                intern(self.timer) if type(self.timer) is str else self.timer,
            ),
        )


_BCC_SET_CASE = BoundCampaignCase.case.__set__
_BCC_SET_KEY = BoundCampaignCase.canonical_key.__set__
_BCC_SET_LEVEL = BoundCampaignCase.level.__set__
_BCC_SET_CLK = BoundCampaignCase.normalized_clock_mhz.__set__
_BCC_SET_ENV = BoundCampaignCase.env_fingerprint_id.__set__
_BCC_SET_SRC = BoundCampaignCase.source_file.__set__
_BCC_SET_TIMER = BoundCampaignCase.timer.__set__


def _unpickle_bound_campaign_case(
    case: CampaignCaseRecord,
    canonical_key: CanonicalKernelKey,
    level: str,
    normalized_clock_mhz: float,
    env_fingerprint_id: str,
    source_file: str,
    timer: str,
) -> BoundCampaignCase:
    """Fast trusted-state pickle reconstructor for ``BoundCampaignCase``."""
    obj = object.__new__(BoundCampaignCase)
    _BCC_SET_CASE(obj, case)
    _BCC_SET_KEY(obj, canonical_key)
    _BCC_SET_LEVEL(obj, level)
    _BCC_SET_CLK(obj, normalized_clock_mhz)
    _BCC_SET_ENV(obj, env_fingerprint_id)
    _BCC_SET_SRC(obj, source_file)
    _BCC_SET_TIMER(obj, timer)
    return obj


@dataclass(frozen=True, slots=True)
class FrozenTargetSpec:
    """Candidate-independent target spec frozen strictly from acquisition evidence."""

    acquisition_uid: str
    case_id: str
    boundary: str
    split: str
    timer: str
    mode: str
    timing_mode: str
    family: str
    regime: str
    band: str
    point_limit: float
    axes: tuple[str, ...]
    primary_x: int
    kv_len: int | None
    sequences: int | None
    is_dense_gemm: bool
    gemm_tiles: int | None
    acquisition_work_bytes: float
    cold_coverage_verified: bool
    m2_disposition: str
    arrival_skew_inclusive: bool
    heldout_device_trace_linked: bool
    empty_control_p50_us: float | None = None
    empty_control_band_us: float | None = None


def _case_shape(rec: BoundCampaignCase) -> dict[str, Any]:
    """Return executed shape if recorded, otherwise canonical key shapes."""
    if rec.case.actual_executed_shape:
        return dict(rec.case.actual_executed_shape)
    return dict(rec.canonical_key.canonical_shapes)


def _case_world_size(rec: BoundCampaignCase) -> int:
    """Return physical participant count from canonical rank placement or case ranks."""
    if rec.canonical_key.ordered_rank_placement.value_or(()):
        return len(rec.canonical_key.ordered_rank_placement.value_or(()))
    if rec.case.participating_ranks:
        return len(rec.case.participating_ranks)
    return 1


def _case_link_tiers(rec: BoundCampaignCase) -> tuple[str, ...]:
    """Return canonical declared physical link tiers."""
    return tuple(rec.canonical_key.link_tiers.value_or(()))


def _case_collective_algorithm(rec: BoundCampaignCase) -> str:
    """Return canonical declared collective algorithm name (or empty string)."""
    return str(rec.canonical_key.collective_algorithm.value_or(""))


def _case_cv_pct(rec: BoundCampaignCase) -> float:
    """Return observed CV percentage (defaulting to 0.0 when omitted)."""
    return rec.case.cv_pct.value if rec.case.cv_pct.status == "present" else 0.0


@dataclass(slots=True)
class ScoredSample:
    """One live-predicted + silicon-measured point ready for band/regime gating."""

    case_id: str
    sku: str
    soc_arch: str
    level: str
    kind: str
    family: str
    bench_builder: str
    upstream_abi: str
    capture_mode: str
    p50_us: float
    pred_us: float
    l_star_us: float
    cv_pct: float
    observed_clock_mhz: float
    raw_ape_pct: float
    effective_ape_pct: float
    band: str
    primary_x: int
    is_dense_gemm: bool
    gemm_tiles: int | None
    work_bytes: float
    regime: str = ""
    regime_frozen: bool = False
    fixed_slice_key: str = ""
    kv_len: int | None = None
    sequences: int | None = None
    suspected_capture_floor: bool = False
    implementation: str = ""
    recipe: str = ""
    is_tile_cliff: bool = False
    shape: dict[str, Any] = field(default_factory=dict)
    env_fingerprint_id: str = ""
    timing_mode: str = ""
    program_implementation: str = ""
    entered_modules: tuple[str, ...] = ()
    acquisition_uid: str = ""
    boundary: str = ""
    split: str = ""
    timer: str = "event"
    cold_coverage_verified: bool = False
    m2_disposition: str = M2_DISPOSITION_BARE_ELIGIBLE
    arrival_skew_inclusive: bool = False
    heldout_device_trace_linked: bool = False
    empty_control_p50_us: float | None = None
    empty_control_band_us: float | None = None


class _CellTimeoutError(TimeoutError):
    """Raised by per-cell POSIX ``SIGALRM`` guard."""


@dataclass(frozen=True, slots=True)
class CellStepParams:
    """Per-sequence step sizing derived from a Law 5 v2 catalog cell."""

    phase: str
    seq_len: int
    concurrency: int
    total_tokens: int
    per_seq_tokens: int
    prefix_tokens: int
    step_context: int
    output_tokens: int
    max_num_batched_tokens: int
    max_model_len: int
    dcp: int = 1


def resolve_cell_step_params(cell_meta: Mapping[str, Any]) -> CellStepParams:
    """Convert batch-total ``cell_meta['tokens']`` into per-sequence ``StepRequest`` params."""
    phase = str(cell_meta.get("phase") or "decode")
    seq_len = max(1, int(cell_meta.get("seq_len") or DEFAULT_PROMPT_TOKENS))
    concurrency = max(1, int(cell_meta.get("concurrency") or 1))
    default_total = seq_len * concurrency if phase == "prefill" else concurrency
    total_tokens = max(1, int(cell_meta.get("tokens") or default_total))
    per_seq_tokens = max(1, total_tokens // concurrency)
    prefix_ratio = float(cell_meta.get("prefix_ratio") or 0.0)
    if phase == "prefill" and prefix_ratio > 0.0:
        aligned_prefix = (
            int(seq_len * prefix_ratio) // PREFIX_CACHE_BLOCK_TOKENS
        ) * PREFIX_CACHE_BLOCK_TOKENS
        raw_uncached = max(1, seq_len - int(round(seq_len * prefix_ratio)))
        aligned_uncached = max(1, seq_len - aligned_prefix)
        if abs(per_seq_tokens - raw_uncached) <= 1 and aligned_uncached > per_seq_tokens:
            per_seq_tokens = aligned_uncached
            total_tokens = per_seq_tokens * concurrency
        prefix_tokens = aligned_prefix
    else:
        prefix_tokens = max(0, int(round(seq_len * prefix_ratio)))
    prefill_context = max(prefix_tokens, max(0, seq_len - per_seq_tokens))
    step_context = prefill_context if phase == "prefill" else seq_len
    base_arm = str(cell_meta.get("base_arm_id") or "").strip()
    dcp_val = parse_arm(base_arm).parallel.dcp if base_arm else max(1, int(cell_meta.get("dcp") or 1))
    return CellStepParams(
        phase=phase,
        seq_len=seq_len,
        concurrency=concurrency,
        total_tokens=total_tokens,
        per_seq_tokens=per_seq_tokens,
        prefix_tokens=prefix_tokens,
        step_context=step_context,
        output_tokens=max(1, per_seq_tokens if phase == "decode" else 1),
        max_num_batched_tokens=max(DEFAULT_MIN_BATCHED_TOKENS, total_tokens, seq_len * concurrency),
        max_model_len=max(seq_len + per_seq_tokens + DEFAULT_MODEL_LEN_MARGIN, DEFAULT_MIN_BATCHED_TOKENS),
        dcp=dcp_val,
    )


# ---------------------------------------------------------------------------
# Arm, Quant & Clock Pre-Normalization Helpers
# ---------------------------------------------------------------------------
def parse_arm(base_arm_id: str) -> CampaignArmConfig:
    """Normalize a Law 5 v2 ``base_arm_id`` directly into canonical ``ParallelSpec``."""
    text = str(base_arm_id or "").strip()
    if not text:
        return CampaignArmConfig(raw="")
    parts = text.split("_")
    axes = {"pp": 1, "pcp": 1, "dcp": 1, "dp": 1, "tp": 1, "ep": 1}
    sp = False
    local_tp = 1
    sparse_kv = False
    idx = 0
    while idx < len(parts):
        tok = parts[idx]
        if tok == "local" and idx + 1 < len(parts) and parts[idx + 1].startswith("tp"):
            joined = f"local_{parts[idx + 1]}"
            match = _LOCAL_TP_RE.match(joined)
            if match is None:
                raise ValueError(f"unrecognized_local_tp_token:{joined!r}")
            local_tp = int(match.group(1))
            idx += 2
            continue
        if tok == "hisparse":
            sparse_kv = True
            idx += 1
            continue
        if tok == "sp":
            sp = True
            idx += 1
            continue
        match = _ARM_TOKEN_RE.match(tok)
        if match is None:
            raise ValueError(f"unrecognized_arm_token:{tok!r}:in:{text!r}")
        axes[match.group(1)] = int(match.group(2))
        idx += 1
    parallel = ParallelSpec(
        dp=axes["dp"],
        tp=axes["tp"],
        ep=axes["ep"],
        pp=axes["pp"],
        dcp=axes["dcp"],
        pcp=axes["pcp"],
        linear_sharding=LinearShardingPlan((
            ("attention_input", local_tp), ("attention_output", local_tp), ("shared_expert", local_tp),
        )),
    )
    return CampaignArmConfig(
        raw=text,
        parallel=parallel,
        sp=sp,
        sparse_kv_offload=sparse_kv,
    )


def resolve_quant_tag(
    quant_tag: str, *, win_mla: bool = False,
) -> tuple[str | None, str | None]:
    """Map Law 5 v2 ``quant_tag`` into ``(quant, kv_cache_dtype)``."""
    tag = str(quant_tag or "native").strip()
    if tag not in QUANT_TAG_MAP:
        raise ValueError(f"unknown_quant_tag:{tag!r}")
    quant, kv_dtype = QUANT_TAG_MAP[tag]
    if tag in {"w8a8", "w4a8_dyn"} and win_mla:
        return quant, None
    return quant, kv_dtype


def classify_record_clock(
    record: Mapping[str, Any],
    nominal_spec: Any = None,
    *,
    min_ratio: float = CLOCK_MIN_RATIO,
    max_ratio: float = CLOCK_MAX_RATIO,
) -> tuple[bool, float | None, str]:
    """Validate record AICore clock against nominal band; segregate out-of-band clocks."""
    ck = record.get("canonical_key") if isinstance(record.get("canonical_key"), Mapping) else {}
    sku = str(record.get("sku") or ck.get("sku") or "").strip()
    obs_mhz = extract_observed_clock_mhz(record)
    if obs_mhz is None:
        return False, None, "missing_observed_clock_mhz"
    try:
        verify_clock_in_band(
            sku,
            obs_mhz,
            nominal_spec=nominal_spec,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
        )
    except CampaignIntegrityError as exc:
        return False, obs_mhz, str(exc)
    return True, obs_mhz, "ok"


# ---------------------------------------------------------------------------
# Physical Volatility Band, Regime, Effective APE & Inversion Rules
# ---------------------------------------------------------------------------
def is_off_grid_tile_cliff(x_val: int, x_prev: int | None = None) -> bool:
    """Return True if ``x_val`` lands in an off-grid 128-tile cliff overhang."""
    if x_val > TILE_CLIFF_STRIDE and 0 < (x_val % TILE_CLIFF_STRIDE) <= TILE_CLIFF_WINDOW:
        return True
    return (x_prev is not None and x_prev > 0 and x_prev % TILE_CLIFF_STRIDE == 0
            and 0 < x_val - x_prev <= TILE_CLIFF_WINDOW)


def is_collective_or_mc2(kind: str, bench_builder: str, family: str) -> bool:
    """Return True if operator is a collective or fused MC2 communication kernel."""
    k = kind.lower()
    b = bench_builder.lower()
    f = family.lower()
    if k == "collective" or b in COLLECTIVE_BUILDERS or f in COLLECTIVE_FAMILIES:
        return True
    return b.startswith(COLLECTIVE_BUILDER_PREFIXES)


def _is_mc2_dispatch_combine_record(
    bench_builder: str,
    upstream_abi: str = "",
    family: str = "",
) -> bool:
    """Return True for MC2 MoE dispatch/combine ops lowered via native MC2 recipes."""
    b = bench_builder.strip().lower()
    u = upstream_abi.strip().lower()
    f = family.strip().lower()
    if b in _MC2_SHAPE_ALIGN_BUILDERS or b.startswith(("mc2_dispatch", "mc2_combine")):
        return True
    if f in {"mc2_dispatch", "mc2_combine"}:
        return True
    return "moedistributedispatch" in u or "moedistributecombine" in u


def _is_supported_fabric_collective_record(rec: BoundCampaignCase) -> bool:
    """Return True iff ``rec`` should be evaluated by ``evaluate_fabric_collectives``."""
    if rec.level == "L2" or rec.canonical_key.kind == "subgraph":
        return False
    ck = rec.canonical_key
    builder_lo = ck.bench_builder.strip().lower()
    uabi_lo = ck.upstream_abi.strip().lower()
    if builder_lo in FABRIC_COLLECTIVE_RECIPES or uabi_lo in FABRIC_COLLECTIVE_RECIPES:
        return True
    if _is_mc2_dispatch_combine_record(builder_lo, uabi_lo, resolve_canonical_family(rec)):
        return False
    return ck.kind == "collective"


def _partition_unmapped_records(
    unmapped_recs: Sequence[BoundCampaignCase],
) -> tuple[list[BoundCampaignCase], list[BoundCampaignCase]]:
    """Route unmapped records to HCCL fabric collectives vs standalone native replay."""
    fabric_recs: list[BoundCampaignCase] = []
    standalone_recs: list[BoundCampaignCase] = []
    for rec in unmapped_recs:
        if _is_supported_fabric_collective_record(rec):
            fabric_recs.append(rec)
        else:
            standalone_recs.append(rec)
    return fabric_recs, standalone_recs


def _json_default(obj: Any) -> Any:
    """Serialize frozen ``Mapping`` and container types safely for JSON encoding."""
    if isinstance(obj, Mapping):
        return dict(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def is_low_bit_quant_matmul(
    bench_builder: str,
    upstream_abi: str,
    quant_meta: Mapping[str, Any],
    dtypes: Mapping[str, Any],
) -> bool:
    """Return True for W4A8/MXFP/FP4 quantized matmuls (Band B)."""
    if bench_builder.lower() not in {"quant_matmul", "matmul", "dense_gemm"}:
        return False
    blob = " ".join([
        upstream_abi.lower(),
        json.dumps(quant_meta, sort_keys=True, default=_json_default).lower() if quant_meta else "",
        " ".join(str(v).lower() for v in dtypes.values()) if dtypes else "",
    ])
    return any(tok in blob for tok in LOW_BIT_QUANT_MARKERS)


def is_dense_gemm_op(
    kind: str,
    bench_builder: str,
    family: str,
    upstream_abi: str = "",
    quant_meta: Mapping[str, Any] | None = None,
    dtypes: Mapping[str, Any] | None = None,
) -> bool:
    """Return True for dense GEMM / W8A8 matmul (excluding grouped/low-bit/MC2)."""
    if kind.lower() in {"collective", "subgraph"}:
        return False
    b = bench_builder.lower()
    f = family.lower()
    if is_collective_or_mc2(kind, b, f) or b.startswith("grouped_matmul") or f == "grouped_moe":
        return False
    if is_low_bit_quant_matmul(b, upstream_abi, quant_meta or {}, dtypes or {}):
        return False
    return b in DENSE_GEMM_BUILDERS or f in DENSE_GEMM_FAMILIES


def is_streaming_vector_op(bench_builder: str, family: str) -> bool:
    """Return True for streaming elementwise/norm/RoPE/embedding vector kernels."""
    b = bench_builder.lower()
    f = family.lower()
    if "rms_norm" in b or b in STREAMING_VECTOR_EXACT or b.startswith(STREAMING_VECTOR_PREFIXES):
        return True
    return f in STREAMING_VECTOR_FAMILIES


def _is_band_b_complex_op(
    level: str,
    kind: str,
    bench_builder: str,
    family: str,
    upstream_abi: str,
    quant_meta: Mapping[str, Any],
    dtypes: Mapping[str, Any],
) -> bool:
    b = bench_builder.lower()
    f = family.lower()
    if level.upper() == "L2" or kind.lower() == "subgraph":
        return True
    if b in BAND_B_EXACT_BUILDERS or b.startswith(BAND_B_BUILDER_PREFIXES) or f in BAND_B_FAMILIES:
        return True
    return is_low_bit_quant_matmul(b, upstream_abi, quant_meta, dtypes)


def compute_gemm_tiles(shape: Mapping[str, Any]) -> int | None:
    """Return ``ceil(m/128) * ceil(n/128)`` tile count for GEMM shapes."""
    m_raw = shape.get("m", shape.get("tokens"))
    n_raw = shape.get("n")
    if m_raw is None or n_raw is None:
        return None
    m_val = max(1, int(m_raw))
    n_val = max(1, int(n_raw))
    return math.ceil(m_val / TILE_CLIFF_STRIDE) * math.ceil(n_val / TILE_CLIFF_STRIDE)


def extract_primary_x(
    kind: str,
    bench_builder: str,
    family: str,
    shape: Mapping[str, Any],
) -> tuple[int, int | None, int | None]:
    """Return ``(primary_x, kv_len, sequences)`` for regime and monotonicity sorting."""
    if is_collective_or_mc2(kind, bench_builder, family):
        nbytes = shape.get("bytes", shape.get("nbytes", shape.get("input_bytes", 1)))
        return max(1, int(nbytes or 1)), None, None
    b = bench_builder.lower()
    kv_raw = shape.get("kv_len", shape.get("seq_len"))
    seq_raw = shape.get("sequences")
    if (b in KV_OP_BUILDERS or "attention" in b or "mla" in b or "indexer" in b) and kv_raw is not None:
        kv_len = max(1, int(kv_raw))
        seqs = max(1, int(seq_raw or 1))
        return kv_len * seqs, kv_len, seqs
    if "m" in shape and shape["m"] is not None:
        return max(1, int(shape["m"])), None, None
    if "tokens" in shape and shape["tokens"] is not None:
        toks = max(1, int(shape["tokens"]))
        width = max(1, int(shape.get("width") or 1))
        return toks * width, None, None
    nbytes = shape.get("bytes", shape.get("nbytes", 1))
    return max(1, int(nbytes or 1)), None, None


def _has_alltoallv_split_spec(
    rec: BoundCampaignCase,
    shape: Mapping[str, Any],
) -> bool:
    """Return True when ``rec`` explicitly carries ``alltoallv`` split-size metadata."""
    ck = rec.canonical_key
    extra = rec.case.extra_fields
    return any(
        cand is not None
        for cand in (
            ck.split_sizes.value_or(None),
            shape.get("split_sizes"),
            shape.get("send_split_sizes"),
            shape.get("input_split_sizes"),
            extra.get("split_sizes"),
            extra.get("send_split_sizes"),
            extra.get("input_split_sizes"),
            ck.op_attrs.get("split_sizes"),
            ck.op_attrs.get("input_split_sizes"),
            ck.quant_meta.get("split_sizes"),
        )
    )


def _extract_record_primary_x(
    rec: BoundCampaignCase,
    family: str,
    shape: Mapping[str, Any],
) -> tuple[int, int | None, int | None]:
    """Extract ``(primary_x, kv_len, sequences)``, decoding split-only ``alltoallv`` traffic."""
    ck = rec.canonical_key
    prim_x, kv_len, seqs = extract_primary_x(ck.kind, ck.bench_builder, family, shape)
    has_scalar_bytes = any(
        (_safe_int(shape.get(key)) or 0) > 0
        for key in ("bytes", "nbytes", "input_bytes")
    )
    is_a2av = (
        family == "alltoallv"
        or ck.bench_builder.strip().lower() == "all_to_all_v"
        or normalize_collective_family(ck.upstream_abi) == "alltoallv"
    )
    if is_a2av and not has_scalar_bytes and _has_alltoallv_split_spec(rec, shape):
        ordered_ranks, rank_err = _resolve_fabric_ordered_ranks(rec, shape)
        if rank_err is None and ordered_ranks is not None:
            _pd, _lb, _om, wire_bytes, api_bytes, _meta = decode_alltoallv_peer_traffic(
                rec, ordered_ranks,
            )
            eff_bytes = api_bytes or wire_bytes
            if eff_bytes > 0.0:
                prim_x = max(1, int(round(eff_bytes)))
    return prim_x, kv_len, seqs


def resolve_canonical_family(rec: BoundCampaignCase) -> str:
    """Resolve canonical family strictly from acquisition record & builder before execution."""
    ck = rec.canonical_key
    case = rec.case
    if rec.level == "L2" or ck.kind == "subgraph":
        raw_fam = str(case.family or "").strip()
        if raw_fam.startswith("subgraph:"):
            return raw_fam
        stage = str(case.extra_fields.get("block_stage") or "").strip()
        return f"subgraph:{stage}" if stage else (raw_fam or "subgraph")
    coll_fam = ck.canonical_collective_family().value_or(None)
    if coll_fam:
        return coll_fam
    raw_fam = str(case.family or "").strip()
    if raw_fam:
        norm_coll = normalize_collective_family(raw_fam)
        if norm_coll:
            return norm_coll
        return raw_fam
    builder_lo = ck.bench_builder.strip().lower()
    if builder_lo:
        mapped = BUILDER_TO_CANONICAL_FAMILY_MAP.get(builder_lo)
        if mapped:
            return mapped[0]
        return builder_lo
    return ""


def filter_records_by_family(
    records: Mapping[str, BoundCampaignCase],
    family_filter: str | None,
) -> dict[str, BoundCampaignCase]:
    """Resolve canonical family BEFORE freezing planned targets (R3 #4)."""
    if not family_filter:
        return dict(records)
    raw_target = str(family_filter).strip()
    norm_target = normalize_collective_family(raw_target) or raw_target
    return {
        cid: rec
        for cid, rec in records.items()
        if resolve_canonical_family(rec) in {raw_target, norm_target}
    }


def _dtype_byte_width(raw: Any, default_bytes: float = 2.0) -> float:
    norm = _norm_dtype_token(raw)
    if not norm:
        return float(default_bytes)
    return float(dtype_bytes(norm))


def acquisition_work_bytes_from_shape(
    shape: Mapping[str, Any],
    dtypes: Mapping[str, Any] | None = None,
    quant_meta: Mapping[str, Any] | None = None,
) -> float:
    """Estimate deterministic working-set bytes strictly from acquisition shape & dtypes."""
    _ = quant_meta
    if not shape:
        return 0.0
    dt = dtypes or {}
    m_val = _safe_int(shape.get("m"))
    n_val = _safe_int(shape.get("n"))
    k_val = _safe_int(shape.get("k"))
    if m_val and n_val and k_val and m_val > 0 and n_val > 0 and k_val > 0:
        in_b = _dtype_byte_width(dt.get("input", shape.get("dtype")), 2.0)
        w_b = _dtype_byte_width(dt.get("weight", dt.get("input", shape.get("dtype"))), in_b)
        out_b = _dtype_byte_width(dt.get("output", "bf16"), 2.0)
        return float(m_val * k_val * in_b + k_val * n_val * w_b + m_val * n_val * out_b)
    raw_bytes = _safe_int(shape.get("bytes", shape.get("nbytes")))
    if raw_bytes is not None and raw_bytes > 0:
        return float(raw_bytes)
    toks = _safe_int(shape.get("tokens"))
    width = _safe_int(shape.get("width"))
    if toks and width and toks > 0 and width > 0:
        in_b = _dtype_byte_width(dt.get("input", shape.get("dtype")), 2.0)
        return float(2 * toks * width * in_b)
    return 0.0


def classify_m2_aclgraph_censoring(
    soc_arch: str,
    capture_mode: str,
    env_fingerprint_id: str,
    p50_us: float,
    *,
    cv_pct: float = 0.0,
    timer: str = "event",
    empty_control_p50_us: float | None = None,
    empty_control_band_us: float | None = None,
) -> str:
    """Classify M2 ACLGraph censoring strictly from observed timing & matched full-fingerprint control."""
    cap_lo = capture_mode.strip().lower()
    timer_lo = timer.strip().lower()
    if cap_lo != "aclgraph" or timer_lo in {"msprof", "msprof_bare", "device_trace"}:
        return M2_DISPOSITION_BARE_ELIGIBLE
    obs = float(p50_us)
    cohort = classify_a3_aclgraph_env_cohort(soc_arch, capture_mode, env_fingerprint_id)
    if cohort == A3_ACLGRAPH_COHORT_FLOORED:
        if obs <= A3_FLOOR_DISQUALIFY_MAX_US:
            return M2_DISPOSITION_FLOOR_DISQUALIFIED
        if obs <= A3_FLOOR_AMBIGUOUS_MAX_US:
            return M2_DISPOSITION_FLOOR_AMBIGUOUS
        return M2_DISPOSITION_SHELL_DIAGNOSTIC
    fp_key = env_fingerprint_id.strip().lower()
    ctrl_us = (
        float(empty_control_p50_us)
        if empty_control_p50_us is not None
        else EMPTY_GRAPH_CONTROL_BY_FINGERPRINT_US.get(fp_key)
    )
    if ctrl_us is not None:
        band_us = (
            float(empty_control_band_us)
            if empty_control_band_us is not None
            else max(BAND_C_MICRO_ATOL_US, (CV_NOISE_MULT * float(cv_pct) / PERCENT_SCALE) * ctrl_us)
        )
        if obs <= ctrl_us + band_us:
            return M2_DISPOSITION_FLOOR_CENSORED
    return M2_DISPOSITION_SHELL_DIAGNOSTIC


def has_linked_heldout_device_trace(rec: BoundCampaignCase) -> bool:
    """Require a verified heldout device trace before accepting startup-overhead evidence."""
    case = rec.case
    return bool(
        str(case.split or "").strip().lower() == "heldout"
        and bool(case.traced_interval_verified)
        and bool(str(case.capture_uri or "").strip())
        and len(str(case.raw_sha256 or "").strip()) == SHA256_HEX_LENGTH
    )


def is_s1_joint_arrival_skew_inclusive(rec: BoundCampaignCase) -> bool:
    """Tag unsynchronized multi-rank ``s1_joint`` rows as ``arrival_skew_inclusive``."""
    extra = rec.case.extra_fields
    is_s1 = (
        rec.source_file == "s1_joint_results.jsonl"
        or bool(extra.get("s1_joint"))
        or str(extra.get("campaign_stage") or "").strip().lower() == "s1_joint"
    )
    if not is_s1:
        return False
    if extra.get("barrier_synchronized") is True:
        return False
    for sha_key in ("profiler_commit", "profiler_sha", "bench_commit", "harness_commit"):
        sha_val = str(extra.get(sha_key) or "").strip().lower()
        if sha_val.startswith("bc7ecc2"):
            return False
    return _case_world_size(rec) >= MIN_FABRIC_PARTICIPANTS or rec.canonical_key.kind == "collective"


def reduce_aligned_iterations_before_quantiles(
    per_rank_iterations: Mapping[int, Sequence[float]],
    *,
    reducer: str = "max",
) -> dict[str, float]:
    """Reduce aligned per-iteration samples across ranks BEFORE computing quantiles."""
    if not per_rank_iterations:
        raise CampaignIntegrityError("aligned_iterations_empty")
    series_list = [tuple(float(v) for v in vals) for _, vals in sorted(per_rank_iterations.items())]
    lengths = {len(s) for s in series_list}
    if len(lengths) != 1 or 0 in lengths:
        raise CampaignIntegrityError(f"aligned_iterations_length_mismatch:{sorted(lengths)}")
    n_iters = next(iter(lengths))
    reduced: list[float] = []
    for idx in range(n_iters):
        step_vals = [s[idx] for s in series_list]
        if any(not math.isfinite(v) or v < 0.0 for v in step_vals):
            raise CampaignIntegrityError(f"aligned_iterations_invalid_value:iter={idx}")
        if reducer == "max":
            reduced.append(max(step_vals))
        elif reducer == "mean":
            reduced.append(float(statistics.fmean(step_vals)))
        else:
            raise CampaignIntegrityError(f"aligned_iterations_unsupported_reducer:{reducer}")
    ordered = sorted(reduced)
    p50 = float(statistics.median(ordered))
    p90 = float(interpolated_p90(ordered))
    p99_idx = min(
        len(ordered) - 1,
        (P99_UPPER_TAIL_NUMERATOR * len(ordered)) // P99_UPPER_TAIL_DENOMINATOR,
    )
    p99 = float(ordered[p99_idx])
    mean_v = float(statistics.fmean(ordered))
    stdev_v = float(statistics.pstdev(ordered)) if len(ordered) > 1 else 0.0
    cv_pct = (stdev_v / mean_v) * PERCENT_SCALE if mean_v > 0.0 else 0.0
    return {
        "iterations": float(n_iters),
        "p50_us": p50,
        "p90_us": p90,
        "p99_us": p99,
        "cv_pct": cv_pct,
    }


def classify_band(
    *,
    level: str,
    kind: str,
    bench_builder: str,
    family: str,
    p50_us: float,
    primary_x: int,
    aic_count: int,
    l2_capacity_bytes: float,
    acquisition_work_bytes: float | None = None,
    shape: Mapping[str, Any] | None = None,
    upstream_abi: str = "",
    quant_meta: Mapping[str, Any] | None = None,
    dtypes: Mapping[str, Any] | None = None,
    x_prev: int | None = None,
    capture_mode: str = "eager",
    suspected_capture_floor: bool = False,
) -> str:
    """Classify sample into volatility Band C, B, or A strictly from acquisition evidence."""
    sh = shape or {}
    qm = quant_meta or {}
    dt = dtypes or {}
    # Priority 1: Band C
    if is_collective_or_mc2(kind, bench_builder, family):
        return BAND_C
    if p50_us < BAND_C_MICRO_MAX_US:
        return BAND_C
    if is_off_grid_tile_cliff(primary_x, x_prev):
        return BAND_C
    # Priority 2: Band B
    if _is_band_b_complex_op(level, kind, bench_builder, family, upstream_abi, qm, dt):
        return BAND_B
    if is_dense_gemm_op(kind, bench_builder, family, upstream_abi, qm, dt):
        tiles = compute_gemm_tiles(sh)
        if tiles is not None and tiles < max(1, int(aic_count)):
            return BAND_B
        acq_bytes = (
            float(acquisition_work_bytes)
            if acquisition_work_bytes is not None
            else acquisition_work_bytes_from_shape(sh, dt, qm)
        )
        if l2_capacity_bytes > 0.0 and acq_bytes > 0.0:
            lo_b = L2_BOUNDARY_LOW_MULT * l2_capacity_bytes
            hi_b = L2_BOUNDARY_HIGH_MULT * l2_capacity_bytes
            if lo_b <= acq_bytes <= hi_b:
                return BAND_B
        return BAND_A
    if is_streaming_vector_op(bench_builder, family):
        if (
            p50_us > BAND_A_STREAMING_MIN_US
            and capture_mode.lower() == "eager"
            and not suspected_capture_floor
        ):
            return BAND_A
        return BAND_B
    return BAND_B


def effective_ape_pct(pred_us: float, p50_us: float, band: str) -> tuple[float, float]:
    """Return ``(raw_ape_pct, effective_ape_pct)`` applying Band C micro-op 1.5 us atol."""
    return grade_effective_ape_pct(float(pred_us), float(p50_us), _BAND_POLICIES[band])


def is_suspected_capture_floor(
    soc_arch: str,
    capture_mode: str,
    p50_us: float,
    *,
    env_fingerprint_id: str = "",
    cv_pct: float = 0.0,
    timer: str = "event",
    empty_control_p50_us: float | None = None,
    empty_control_band_us: float | None = None,
) -> bool:
    """Flag ACLGraph capture-floor censoring strictly from observed timing & matched full-fingerprint control."""
    disp = classify_m2_aclgraph_censoring(
        soc_arch,
        capture_mode,
        env_fingerprint_id,
        p50_us,
        cv_pct=cv_pct,
        timer=timer,
        empty_control_p50_us=empty_control_p50_us,
        empty_control_band_us=empty_control_band_us,
    )
    if disp in {
        M2_DISPOSITION_FLOOR_DISQUALIFIED,
        M2_DISPOSITION_FLOOR_AMBIGUOUS,
        M2_DISPOSITION_FLOOR_CENSORED,
    }:
        return True
    return (
        not env_fingerprint_id
        and soc_arch.upper() == CAPTURE_FLOOR_SOC_ARCH
        and capture_mode.lower() == "aclgraph"
        and CAPTURE_FLOOR_MIN_US <= p50_us <= CAPTURE_FLOOR_MAX_US
    )


def _assign_group_regimes_from_axes(
    items: Sequence[tuple[str, int, bool, int | None]],
    aic_count: int,
) -> dict[str, str]:
    """Assign Small / M-Knee / Large regimes strictly from acquisition geometry."""
    if not items:
        return {}
    eff_aic = max(1, int(aic_count))
    if all(is_gemm and tiles is not None for _, _, is_gemm, tiles in items):
        out: dict[str, str] = {}
        buckets: set[str] = set()
        for cid, _px, _is_gemm, tiles in items:
            t_val = int(tiles or 0)
            if t_val < eff_aic:
                reg = REGIME_SMALL
            elif t_val < GEMM_FULL_WAVE_MULT * eff_aic:
                reg = REGIME_KNEE
            else:
                reg = REGIME_LARGE
            out[cid] = reg
            buckets.add(reg)
        if len(buckets) >= REGIME_MIN_POPULATED_BUCKETS:
            return out
    distinct_xs = sorted({px for _, px, _, _ in items})
    count = len(distinct_xs)
    if count < REGIME_MIN_DISTINCT_POINTS:
        rank_map = {distinct_xs[0]: REGIME_SMALL}
        if count == REGIME_MIN_POPULATED_BUCKETS:
            rank_map[distinct_xs[1]] = REGIME_LARGE
        return {cid: rank_map[px] for cid, px, _, _ in items}
    lo_idx = count // REGIME_TERTILE_DIVISOR
    hi_idx = (2 * count) // REGIME_TERTILE_DIVISOR
    rank_of = {val: idx for idx, val in enumerate(distinct_xs)}
    out = {}
    for cid, px, _, _ in items:
        idx = rank_of[px]
        if idx < lo_idx:
            out[cid] = REGIME_SMALL
        elif idx < hi_idx:
            out[cid] = REGIME_KNEE
        else:
            out[cid] = REGIME_LARGE
    return out


def validate_acquisition_records(
    records: Mapping[str, BoundCampaignCase],
    *,
    planned_case_ids: Sequence[str] | None = None,
    sealed_sources: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """Fail closed on missing acquisitions, invalid identities, builder mismatches, or bad cache aliases."""
    if planned_case_ids is not None:
        missing = sorted(set(str(c) for c in planned_case_ids) - set(records))
        if missing:
            raise CampaignIntegrityError(f"missing_acquisition:{missing[0]}:count={len(missing)}")
    for cid, rec in records.items():
        case = rec.case
        ck = rec.canonical_key
        if not str(case.acquisition_uid or "").strip():
            raise CampaignIntegrityError(f"missing_acquisition_uid:{cid}")
        if not str(case.capture_uri or "").strip() or len(str(case.raw_sha256 or "").strip()) != SHA256_HEX_LENGTH:
            raise CampaignIntegrityError(f"missing_acquisition_provenance:{cid}")
        if not str(case.boundary or "").strip() or not str(case.split or "").strip():
            raise CampaignIntegrityError(f"missing_acquisition_boundary_or_split:{cid}")
        if case.bench_builder and ck.bench_builder and case.bench_builder.strip().lower() != ck.bench_builder.strip().lower():
            raise CampaignIntegrityError(
                f"mismatched_builder:{cid}:case={case.bench_builder}:key={ck.bench_builder}"
            )
        if sealed_sources is not None:
            resolve_and_verify_cache_aliases([rec], sealed_sources)


def resolve_and_verify_cache_aliases(
    records: Sequence[BoundCampaignCase],
    sealed_sources: Mapping[str, Mapping[str, Any]],
) -> dict[str, str]:
    """Resolve cache alias acquisitions to sealed source acquisitions; fail closed on mismatch."""
    resolved: dict[str, str] = {}
    for rec in records:
        case = rec.case
        extra = case.extra_fields
        is_alias = (
            str(getattr(case, "cache_status", None) or extra.get("cache_status") or "").strip().lower() == "hit"
            or bool(extra.get("cache_alias_source_uid"))
            or bool(extra.get("source_acquisition_uid"))
        )
        if not is_alias:
            resolved[case.case_id] = case.acquisition_uid
            continue
        src_uid = str(
            extra.get("cache_alias_source_uid")
            or extra.get("source_acquisition_uid")
            or ""
        ).strip()
        if not src_uid or src_uid not in sealed_sources:
            raise CampaignIntegrityError(f"cache_alias_missing_source:{case.case_id}:{src_uid}")
        src = sealed_sources[src_uid]
        src_cid = str(src.get("case_id") or "").strip()
        src_digest = str(src.get("canonical_key_digest") or "").strip()
        src_sha = str(src.get("raw_sha256") or "").strip()
        if src_cid != case.case_id:
            raise CampaignIntegrityError(
                f"cache_alias_source_case_id_mismatch:{case.case_id}!={src_cid}:source={src_uid}"
            )
        if src_digest and src_digest != case.canonical_key_digest:
            raise CampaignIntegrityError(
                f"cache_alias_source_digest_mismatch:{case.case_id}:source={src_uid}"
            )
        if src_sha and case.raw_sha256 and src_sha != case.raw_sha256:
            raise CampaignIntegrityError(
                f"cache_alias_source_sha256_mismatch:{case.case_id}:source={src_uid}"
            )
        resolved[case.case_id] = src_uid
    return resolved


def freeze_evaluation_grid(
    records: Mapping[str, BoundCampaignCase],
    nominal_specs: Mapping[str, Any],
    *,
    planned_case_ids: Sequence[str] | None = None,
    sealed_sources: Mapping[str, Mapping[str, Any]] | None = None,
    empty_controls_by_env: Mapping[str, tuple[float, float | None]] | None = None,
) -> dict[str, FrozenTargetSpec]:
    """Freeze band, regime, point limit, axes, and acquisition identity strictly BEFORE candidate execution."""
    target_ids = sorted(set(planned_case_ids)) if planned_case_ids is not None else sorted(records)
    validate_acquisition_records(records, planned_case_ids=target_ids, sealed_sources=sealed_sources)
    controls = {
        str(fp).strip().lower(): val
        for fp, val in (empty_controls_by_env or {}).items()
    }
    prelim: dict[str, tuple[BoundCampaignCase, str, int, int | None, int | None, bool, int | None, float, str, str, float | None, float | None]] = {}
    by_group: dict[tuple[str, str, str], list[tuple[str, int, bool, int | None]]] = defaultdict(list)

    for cid in target_ids:
        rec = records[cid]
        ck = rec.canonical_key
        case = rec.case
        nom = nominal_specs.get(ck.sku) or nominal_spec_for_sku(ck.sku)
        fam = resolve_canonical_family(rec)
        shape = _case_shape(rec)
        prim_x, kv_len, seqs = _extract_record_primary_x(rec, fam, shape)
        dense_gemm = is_dense_gemm_op(ck.kind, ck.bench_builder, fam, ck.upstream_abi, ck.quant_meta, ck.dtypes)
        tiles = compute_gemm_tiles(shape) if dense_gemm else None
        acq_bytes = acquisition_work_bytes_from_shape(shape, ck.dtypes, ck.quant_meta)
        fp_key = rec.env_fingerprint_id.strip().lower()
        ctrl_p50, ctrl_band = controls.get(fp_key, (None, None))
        eff_ctrl_p50 = (
            float(ctrl_p50)
            if ctrl_p50 is not None
            else EMPTY_GRAPH_CONTROL_BY_FINGERPRINT_US.get(fp_key)
        )
        eff_ctrl_band = float(ctrl_band) if ctrl_band is not None else None
        eff_arch = ck.soc_arch or nom.soc_arch
        m2_disp = classify_m2_aclgraph_censoring(
            eff_arch,
            case.capture_mode,
            rec.env_fingerprint_id,
            case.p50_us,
            cv_pct=_case_cv_pct(rec),
            timer=rec.timer,
            empty_control_p50_us=ctrl_p50,
            empty_control_band_us=ctrl_band,
        )
        censored = m2_disp in {
            M2_DISPOSITION_FLOOR_DISQUALIFIED,
            M2_DISPOSITION_FLOOR_AMBIGUOUS,
            M2_DISPOSITION_FLOOR_CENSORED,
        }
        band = classify_band(
            level=rec.level,
            kind=ck.kind,
            bench_builder=ck.bench_builder,
            family=fam,
            p50_us=case.p50_us,
            primary_x=prim_x,
            aic_count=nom.aic_count,
            l2_capacity_bytes=float(nom.l2_capacity_bytes),
            acquisition_work_bytes=acq_bytes,
            shape=shape,
            upstream_abi=ck.upstream_abi,
            quant_meta=ck.quant_meta,
            dtypes=ck.dtypes,
            capture_mode=case.capture_mode,
            suspected_capture_floor=censored,
        )
        prelim[cid] = (
            rec, fam, prim_x, kv_len, seqs, dense_gemm, tiles, acq_bytes, m2_disp, band,
            eff_ctrl_p50, eff_ctrl_band,
        )
        by_group[(fam, ck.upstream_abi, ck.sku)].append((cid, prim_x, dense_gemm, tiles))

    regime_by_cid: dict[str, str] = {}
    for (_fam, _abi, sku), grp_items in by_group.items():
        nom = nominal_specs.get(sku) or nominal_spec_for_sku(sku)
        regime_by_cid.update(_assign_group_regimes_from_axes(grp_items, nom.aic_count))

    frozen: dict[str, FrozenTargetSpec] = {}
    for cid in target_ids:
        (
            rec, fam, prim_x, kv_len, seqs, dense_gemm, tiles, acq_bytes, m2_disp, band,
            eff_ctrl_p50, eff_ctrl_band,
        ) = prelim[cid]
        case = rec.case
        axes = ("primary_x", "kv_len", "sequences") if (kv_len is not None and seqs is not None) else ("primary_x",)
        frozen[cid] = FrozenTargetSpec(
            acquisition_uid=case.acquisition_uid,
            case_id=case.case_id,
            boundary=case.boundary,
            split=case.split,
            timer=rec.timer,
            mode=case.capture_mode,
            timing_mode=case.timing_mode,
            family=fam,
            regime=regime_by_cid[cid],
            band=band,
            point_limit=float(BAND_POINT_LIMITS[band]),
            axes=axes,
            primary_x=prim_x,
            kv_len=kv_len,
            sequences=seqs,
            is_dense_gemm=dense_gemm,
            gemm_tiles=tiles,
            acquisition_work_bytes=acq_bytes,
            cold_coverage_verified=bool(case.cold_coverage_verified),
            m2_disposition=m2_disp,
            arrival_skew_inclusive=is_s1_joint_arrival_skew_inclusive(rec),
            heldout_device_trace_linked=has_linked_heldout_device_trace(rec),
            empty_control_p50_us=eff_ctrl_p50,
            empty_control_band_us=eff_ctrl_band,
        )
    return frozen


def assign_regimes(samples: Sequence[ScoredSample], aic_count: int) -> None:
    """Assign ``Small`` / ``M-Knee`` / ``Large`` regimes in-place for unfrozen samples in one group."""
    mutable = [s for s in samples if not s.regime_frozen]
    if not mutable:
        return
    eff_aic = max(1, int(aic_count))
    all_gemm_tiles = all(s.is_dense_gemm and s.gemm_tiles is not None for s in mutable)
    if all_gemm_tiles:
        buckets: set[str] = set()
        for sample in mutable:
            tiles = int(sample.gemm_tiles or 0)
            if tiles < eff_aic:
                sample.regime = REGIME_SMALL
            elif tiles < GEMM_FULL_WAVE_MULT * eff_aic:
                sample.regime = REGIME_KNEE
            else:
                sample.regime = REGIME_LARGE
            buckets.add(sample.regime)
        if len(buckets) >= REGIME_MIN_POPULATED_BUCKETS:
            return
    distinct_xs = sorted({s.primary_x for s in mutable})
    count = len(distinct_xs)
    if count < REGIME_MIN_DISTINCT_POINTS:
        rank_map = {distinct_xs[0]: REGIME_SMALL}
        if count == REGIME_MIN_POPULATED_BUCKETS:
            rank_map[distinct_xs[1]] = REGIME_LARGE
        for sample in mutable:
            sample.regime = rank_map[sample.primary_x]
        return
    lo_idx = count // REGIME_TERTILE_DIVISOR
    hi_idx = (2 * count) // REGIME_TERTILE_DIVISOR
    rank_of = {val: idx for idx, val in enumerate(distinct_xs)}
    for sample in mutable:
        idx = rank_of[sample.primary_x]
        if idx < lo_idx:
            sample.regime = REGIME_SMALL
        elif idx < hi_idx:
            sample.regime = REGIME_KNEE
        else:
            sample.regime = REGIME_LARGE


def interpolated_p90(values: Sequence[float]) -> float:
    """Return the shared linearly interpolated P90."""
    return percentile(values, P90) or 0.0


def assert_no_predicted_shortcut_keys(
    payload: Any, *, context: str = "record",
) -> None:
    """Fail closed if input records or column headers carry ``predicted_*`` or ``sim_us`` keys."""
    def _check_key(raw_key: Any, path: str) -> None:
        key_lo = str(raw_key).strip().lower()
        if (
            key_lo in FORBIDDEN_SHORTCUT_EXACT_KEYS
            or key_lo.startswith(FORBIDDEN_SHORTCUT_KEY_PREFIXES)
        ):
            raise CampaignIntegrityError(
                f"forbidden_prediction_shortcut_key:{context}:{path}"
            )

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, Mapping):
            for raw_k, val in obj.items():
                child = f"{path}.{raw_k}"
                _check_key(raw_k, child)
                _walk(val, child)
        elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")

    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
        for idx, item in enumerate(payload):
            if isinstance(item, str):
                _check_key(item, f"{context}[{idx}]")
            else:
                _walk(item, f"{context}[{idx}]")
        return
    _walk(payload, context)


def evaluate_physics_invariants(samples: Sequence[ScoredSample]) -> dict[str, Any]:
    """Flag any exact-unit ``pred_us < l_star_us`` or ``l_star_us > p50_us`` breach."""
    pred_lt_lstar: list[dict[str, Any]] = []
    lstar_gt_obs: list[dict[str, Any]] = []
    for sample in samples:
        pred_us = float(sample.pred_us)
        l_star_us = float(sample.l_star_us)
        p50_us = float(sample.p50_us)
        if l_star_us > 0.0 and pred_us < l_star_us:
            pred_lt_lstar.append({
                "case_id": sample.case_id,
                "sku": sample.sku,
                "family": sample.family,
                "upstream_abi": sample.upstream_abi,
                "pred_us": pred_us,
                "l_star_us": l_star_us,
                "p50_us": p50_us,
            })
        if l_star_us > 0.0 and p50_us > 0.0 and l_star_us > p50_us:
            lstar_gt_obs.append({
                "case_id": sample.case_id,
                "sku": sample.sku,
                "family": sample.family,
                "upstream_abi": sample.upstream_abi,
                "pred_us": pred_us,
                "l_star_us": l_star_us,
                "p50_us": p50_us,
            })
    return {
        "passed": len(pred_lt_lstar) == 0 and len(lstar_gt_obs) == 0,
        "pred_below_l_star_count": len(pred_lt_lstar),
        "l_star_above_obs_count": len(lstar_gt_obs),
        "pred_below_l_star_samples": pred_lt_lstar[:TOP_REPORT_FAILURES],
        "l_star_above_obs_samples": lstar_gt_obs[:TOP_REPORT_FAILURES],
    }


def _point_outcome_record(sample: ScoredSample, point_limit: float) -> dict[str, Any]:
    """Build exact unrounded per-point outcome record for gating & baseline ratchets."""
    pred_us = float(sample.pred_us)
    l_star_us = float(sample.l_star_us)
    p50_us = float(sample.p50_us)
    eff_ape = float(sample.effective_ape_pct)
    raw_ape = float(sample.raw_ape_pct)
    pred_lt_lstar = bool(l_star_us > 0.0 and pred_us < l_star_us)
    lstar_gt_obs = bool(l_star_us > 0.0 and p50_us > 0.0 and l_star_us > p50_us)
    point_ok = bool(eff_ape <= point_limit and not pred_lt_lstar and not lstar_gt_obs)
    return {
        "case_id": sample.case_id,
        "band": sample.band,
        "regime": sample.regime,
        "raw_ape_pct": raw_ape,
        "effective_ape_pct": eff_ape,
        "point_limit_pct": float(point_limit),
        "pred_us": pred_us,
        "l_star_us": l_star_us,
        "p50_us": p50_us,
        "pred_below_l_star": pred_lt_lstar,
        "l_star_above_obs": lstar_gt_obs,
        "timing_mode": str(sample.timing_mode or ""),
        "arrival_skew_inclusive": bool(sample.arrival_skew_inclusive),
        "passed": point_ok,
    }


def evaluate_band_slice(samples: Sequence[ScoredSample], band: str) -> dict[str, Any]:
    """Enforce per-point error limits, MedAPE, P90 APE, CV noise floor, and exact physics."""
    med_limit_base = BAND_MED_LIMITS[band]
    p90_limit = BAND_P90_LIMITS[band]
    point_limit = BAND_POINT_LIMITS[band]
    if not samples:
        return {
            "band": band,
            "count": 0,
            "case_ids": [],
            "med_ape_pct": 0.0,
            "p90_ape_pct": 0.0,
            "max_ape_pct": 0.0,
            "raw_med_ape_pct": 0.0,
            "raw_p90_ape_pct": 0.0,
            "median_cv_pct": 0.0,
            "med_limit_pct": round(med_limit_base, METRIC_ROUND_DIGITS),
            "p90_limit_pct": round(p90_limit, METRIC_ROUND_DIGITS),
            "point_limit_pct": round(point_limit, METRIC_ROUND_DIGITS),
            "point_breach_count": 0,
            "point_breaches": [],
            "point_outcomes": {},
            "pred_below_l_star_count": 0,
            "l_star_above_obs_count": 0,
            "physics_invariants_passed": False,
            "passed": False,
        }
    ordered_samples = sorted(samples, key=lambda s: s.case_id)
    point_outcomes: dict[str, dict[str, Any]] = {}
    point_breaches: list[dict[str, Any]] = []
    for sample in ordered_samples:
        pt = _point_outcome_record(sample, point_limit)
        point_outcomes[sample.case_id] = pt
        if float(sample.effective_ape_pct) > point_limit:
            point_breaches.append({
                "case_id": sample.case_id,
                "effective_ape_pct": float(sample.effective_ape_pct),
                "point_limit_pct": float(point_limit),
                "pred_us": float(sample.pred_us),
                "p50_us": float(sample.p50_us),
            })
    eff_apes = [float(s.effective_ape_pct) for s in ordered_samples]
    raw_apes = [float(s.raw_ape_pct) for s in ordered_samples]
    cvs = [max(0.0, float(s.cv_pct)) for s in ordered_samples]
    max_ape = max(eff_apes)
    product_grade = _grade_effective_apes(band, "subgraph", _BAND_POLICIES[band], eff_apes)
    med_ape = product_grade.median_ape_pct
    p90_ape = product_grade.p90_ape_pct
    raw_med = float(statistics.median(raw_apes))
    raw_p90 = float(interpolated_p90(raw_apes))
    slice_cv = float(statistics.median(cvs))
    med_limit = max(med_limit_base, CV_NOISE_MULT * slice_cv)
    phys = evaluate_physics_invariants(ordered_samples)
    points_ok = len(point_breaches) == 0
    passed = bool(points_ok and med_ape <= med_limit and p90_ape <= p90_limit and phys["passed"])
    return {
        "band": band,
        "count": len(ordered_samples),
        "case_ids": [s.case_id for s in ordered_samples],
        "med_ape_pct": round(med_ape, METRIC_ROUND_DIGITS),
        "p90_ape_pct": round(p90_ape, METRIC_ROUND_DIGITS),
        "max_ape_pct": round(max_ape, METRIC_ROUND_DIGITS),
        "raw_med_ape_pct": round(raw_med, METRIC_ROUND_DIGITS),
        "raw_p90_ape_pct": round(raw_p90, METRIC_ROUND_DIGITS),
        "median_cv_pct": round(slice_cv, METRIC_ROUND_DIGITS),
        "med_limit_pct": round(med_limit, METRIC_ROUND_DIGITS),
        "p90_limit_pct": round(p90_limit, METRIC_ROUND_DIGITS),
        "point_limit_pct": round(point_limit, METRIC_ROUND_DIGITS),
        "point_breach_count": len(point_breaches),
        "point_breaches": point_breaches[:TOP_REPORT_FAILURES],
        "point_outcomes": point_outcomes,
        "pred_below_l_star_count": phys["pred_below_l_star_count"],
        "l_star_above_obs_count": phys["l_star_above_obs_count"],
        "physics_invariants_passed": phys["passed"],
        "passed": passed,
    }


def _evaluate_regime_bucket(samples: Sequence[ScoredSample]) -> dict[str, Any]:
    """Evaluate one regime bucket, holding every present band to its own ceiling."""
    if not samples:
        return {
            "band": BAND_C,
            "bands_present": [],
            "count": 0,
            "case_ids": [],
            "med_ape_pct": 0.0,
            "p90_ape_pct": 0.0,
            "max_ape_pct": 0.0,
            "raw_med_ape_pct": 0.0,
            "raw_p90_ape_pct": 0.0,
            "median_cv_pct": 0.0,
            "med_limit_pct": round(BAND_MED_LIMITS[BAND_C], METRIC_ROUND_DIGITS),
            "p90_limit_pct": round(BAND_P90_LIMITS[BAND_C], METRIC_ROUND_DIGITS),
            "point_breach_count": 0,
            "by_band": {},
            "passed": False,
        }
    by_band: dict[str, list[ScoredSample]] = defaultdict(list)
    for sample in samples:
        by_band[sample.band].append(sample)
    band_results = {
        band: evaluate_band_slice(band_samples, band)
        for band, band_samples in sorted(by_band.items())
    }
    strictest_band = min(by_band, key=BAND_ORDER.index)
    all_eff = [s.effective_ape_pct for s in samples]
    all_raw = [s.raw_ape_pct for s in samples]
    all_cv = [max(0.0, float(s.cv_pct)) for s in samples]
    med_ape = float(statistics.median(all_eff))
    p90_ape = float(interpolated_p90(all_eff))
    passed = bool(band_results) and all(res["passed"] for res in band_results.values())
    return {
        "band": strictest_band,
        "bands_present": sorted(by_band),
        "count": len(samples),
        "case_ids": sorted(s.case_id for s in samples),
        "med_ape_pct": round(med_ape, METRIC_ROUND_DIGITS),
        "p90_ape_pct": round(p90_ape, METRIC_ROUND_DIGITS),
        "max_ape_pct": round(max(all_eff), METRIC_ROUND_DIGITS),
        "raw_med_ape_pct": round(float(statistics.median(all_raw)), METRIC_ROUND_DIGITS),
        "raw_p90_ape_pct": round(float(interpolated_p90(all_raw)), METRIC_ROUND_DIGITS),
        "median_cv_pct": round(float(statistics.median(all_cv)), METRIC_ROUND_DIGITS),
        "med_limit_pct": band_results[strictest_band]["med_limit_pct"],
        "p90_limit_pct": band_results[strictest_band]["p90_limit_pct"],
        "point_breach_count": sum(int(res["point_breach_count"]) for res in band_results.values()),
        "by_band": band_results,
        "passed": passed,
    }


def _sweep_axis_inversions(
    points: Sequence[tuple[int, float, float, float]],
    *,
    axis_name: str,
    slice_key: str,
) -> tuple[int, int, int, list[dict[str, Any]]]:
    """Check consecutive ``(X_i, X_j)`` pairs along one fixed sweep slice."""
    by_x: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    for x_val, obs_us, pred_us, cv_pct in points:
        by_x[x_val].append((obs_us, pred_us, cv_pct))
    ordered = [
        (
            x_val,
            float(statistics.median(p[0] for p in rows)),
            float(statistics.median(p[1] for p in rows)),
            max(p[2] for p in rows),
        )
        for x_val, rows in sorted(by_x.items())
    ]
    trend_inv = 0
    cliff_inv = 0
    noise_ties = 0
    details: list[dict[str, Any]] = []
    for idx in range(len(ordered) - 1):
        x_i, y_i, p_i, cv_i = ordered[idx]
        x_j, y_j, p_j, cv_j = ordered[idx + 1]
        if x_j <= x_i:
            continue
        micro_floor = BAND_C_MICRO_ATOL_US if min(y_i, y_j) < BAND_C_MICRO_MAX_US else 0.0
        cv_floor = (CV_NOISE_MULT * max(cv_i, cv_j) / PERCENT_SCALE) * max(y_i, y_j)
        deadband = max(micro_floor, cv_floor)
        delta_obs = y_j - y_i
        if abs(delta_obs) <= deadband:
            noise_ties += 1
            continue
        obs_dir = 1 if delta_obs > 0.0 else -1
        delta_pred = p_j - p_i
        pred_dir = 1 if delta_pred > 0.0 else (-1 if delta_pred < 0.0 else 0)
        if pred_dir != 0 and pred_dir != obs_dir:
            trend_inv += 1
            details.append({
                "kind": "trend_inversion",
                "axis": axis_name,
                "slice_key": slice_key,
                "x_prev": x_i,
                "x_curr": x_j,
                "obs_prev_us": round(y_i, METRIC_ROUND_DIGITS),
                "obs_curr_us": round(y_j, METRIC_ROUND_DIGITS),
                "pred_prev_us": round(p_i, METRIC_ROUND_DIGITS),
                "pred_curr_us": round(p_j, METRIC_ROUND_DIGITS),
                "deadband_us": round(deadband, METRIC_ROUND_DIGITS),
            })
        if (is_off_grid_tile_cliff(x_j, x_i) and abs(delta_obs) > deadband
                and ((obs_dir > 0 and pred_dir <= 0) or (obs_dir < 0 and pred_dir >= 0))):
            cliff_inv += 1
            details.append({
                "kind": "cliff_inversion",
                "axis": axis_name,
                "slice_key": slice_key,
                "x_prev": x_i,
                "x_curr": x_j,
                "obs_prev_us": round(y_i, METRIC_ROUND_DIGITS),
                "obs_curr_us": round(y_j, METRIC_ROUND_DIGITS),
                "pred_prev_us": round(p_i, METRIC_ROUND_DIGITS),
                "pred_curr_us": round(p_j, METRIC_ROUND_DIGITS),
                "deadband_us": round(deadband, METRIC_ROUND_DIGITS),
                "obs_direction": obs_dir,
                "pred_direction": pred_dir,
            })
    return trend_inv, cliff_inv, noise_ties, details


def build_fixed_slice_key(record: BoundCampaignCase, sweep_axis: str = "primary") -> str:
    """Freeze all non-swept shape/dtype/capture/clock/env/timing/route keys for monotone slicing."""
    ck = record.canonical_key
    case = record.case
    shape = _case_shape(record)
    drop_keys = {"m", "tokens", "bytes", "nbytes", "input_bytes", "output_bytes", "elements", "output_elements"}
    if sweep_axis == "kv_len":
        drop_keys |= {"kv_len", "seq_len", "total_kv_tokens"}
    elif sweep_axis == "sequences":
        drop_keys |= {"sequences", "total_kv_tokens"}
    else:
        if ck.bench_builder.lower() in KV_OP_BUILDERS or "kv_len" in shape:
            drop_keys |= {"kv_len", "seq_len", "sequences", "total_kv_tokens"}
    frozen_shape = {
        k: v for k, v in sorted(shape.items())
        if k not in drop_keys
    }
    payload = {
        "cap": case.capture_mode,
        "clock_op": case.clock_operator,
        "env": record.env_fingerprint_id,
        "tmode": case.timing_mode,
        "skew": is_s1_joint_arrival_skew_inclusive(record),
        "ws": _case_world_size(record),
        "ranks": list(ck.ordered_rank_placement.value_or(()) or case.participating_ranks),
        "links": list(_case_link_tiers(record)),
        "algo": _case_collective_algorithm(record),
        "dtypes": dict(ck.dtypes),
        "qsig": ck.quant_meta.get("precision_abi_signature", ""),
        "shape": frozen_shape,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default)


def classify_a3_aclgraph_env_cohort(
    soc_arch: str,
    capture_mode: str,
    env_fingerprint_id: str,
    *,
    suspected_capture_floor: bool = False,
) -> str:
    """Classify an A3 aclgraph exact full fingerprint (zero prefix matching)."""
    _ = suspected_capture_floor
    if soc_arch.upper() != CAPTURE_FLOOR_SOC_ARCH or capture_mode.lower() != "aclgraph":
        return ""
    raw_env = env_fingerprint_id.strip().lower()
    if raw_env in A3_CLEAN_ACLGRAPH_ENV_FINGERPRINTS:
        return A3_ACLGRAPH_COHORT_CLEAN
    if raw_env in A3_FLOORED_ACLGRAPH_ENV_FINGERPRINTS:
        return A3_ACLGRAPH_COHORT_FLOORED
    return A3_ACLGRAPH_COHORT_UNKNOWN


def detect_trend_and_cliff_inversions(samples: Sequence[ScoredSample]) -> dict[str, Any]:
    """Detect trend direction reversals and missed tile cliffs with noise deadband."""
    by_primary: dict[str, list[tuple[int, float, float, float]]] = defaultdict(list)
    by_kv: dict[str, list[tuple[int, float, float, float]]] = defaultdict(list)
    by_seq: dict[str, list[tuple[int, float, float, float]]] = defaultdict(list)
    for sample in samples:
        skey = sample.fixed_slice_key or f"{sample.capture_mode}"
        by_primary[skey].append((sample.primary_x, sample.p50_us, sample.pred_us, sample.cv_pct))
        if sample.kv_len is not None and sample.sequences is not None:
            by_kv[f"{skey}|seq={sample.sequences}"].append(
                (sample.kv_len, sample.p50_us, sample.pred_us, sample.cv_pct),
            )
            by_seq[f"{skey}|kv={sample.kv_len}"].append(
                (sample.sequences, sample.p50_us, sample.pred_us, sample.cv_pct),
            )
    total_trend = 0
    total_cliff = 0
    total_ties = 0
    examples: list[dict[str, Any]] = []
    for axis_name, groups in (("primary_x", by_primary), ("kv_len", by_kv), ("sequences", by_seq)):
        for skey, pts in sorted(groups.items()):
            t_inv, c_inv, ties, dets = _sweep_axis_inversions(pts, axis_name=axis_name, slice_key=skey)
            total_trend += t_inv
            total_cliff += c_inv
            total_ties += ties
            if len(examples) < TOP_REPORT_FAILURES:
                examples.extend(dets[: TOP_REPORT_FAILURES - len(examples)])
    return {
        "trend_inversions": total_trend,
        "cliff_inversions": total_cliff,
        "noise_ties": total_ties,
        "examples": examples,
    }


def compute_capture_floor_diagnostics(samples: Sequence[ScoredSample]) -> dict[str, Any]:
    """Emit all / eager_only / aclgraph_only + A3 host-floor cohort diagnostics."""
    def _agg(rows: Sequence[ScoredSample]) -> dict[str, Any]:
        if not rows:
            return {"count": 0, "med_ape_pct": 0.0, "p90_ape_pct": 0.0, "raw_med_ape_pct": 0.0}
        eff = [r.effective_ape_pct for r in rows]
        raw = [r.raw_ape_pct for r in rows]
        return {
            "count": len(rows),
            "med_ape_pct": round(float(statistics.median(eff)), METRIC_ROUND_DIGITS),
            "p90_ape_pct": round(float(interpolated_p90(eff)), METRIC_ROUND_DIGITS),
            "raw_med_ape_pct": round(float(statistics.median(raw)), METRIC_ROUND_DIGITS),
        }

    eager = [s for s in samples if s.capture_mode.lower() == "eager"]
    aclgraph = [s for s in samples if s.capture_mode.lower() == "aclgraph"]
    a3_clean: list[ScoredSample] = []
    a3_floored: list[ScoredSample] = []
    a3_unknown: list[ScoredSample] = []
    clean_env_ids: set[str] = set()
    floored_env_ids: set[str] = set()
    unknown_env_ids: set[str] = set()
    for sample in aclgraph:
        cohort = classify_a3_aclgraph_env_cohort(
            sample.soc_arch,
            sample.capture_mode,
            sample.env_fingerprint_id,
            suspected_capture_floor=sample.suspected_capture_floor,
        )
        if cohort == A3_ACLGRAPH_COHORT_CLEAN:
            a3_clean.append(sample)
            if sample.env_fingerprint_id:
                clean_env_ids.add(sample.env_fingerprint_id)
        elif cohort == A3_ACLGRAPH_COHORT_FLOORED:
            a3_floored.append(sample)
            if sample.env_fingerprint_id:
                floored_env_ids.add(sample.env_fingerprint_id)
        elif cohort == A3_ACLGRAPH_COHORT_UNKNOWN:
            a3_unknown.append(sample)
            if sample.env_fingerprint_id:
                unknown_env_ids.add(sample.env_fingerprint_id)
    floor_count = sum(1 for s in samples if s.suspected_capture_floor)
    a3_floored_disq = [
        s for s in a3_floored
        if classify_m2_aclgraph_censoring(
            s.soc_arch, s.capture_mode, s.env_fingerprint_id, s.p50_us, cv_pct=s.cv_pct, timer=s.timer,
        ) == M2_DISPOSITION_FLOOR_DISQUALIFIED
    ]
    a3_floored_ambig = [
        s for s in a3_floored
        if classify_m2_aclgraph_censoring(
            s.soc_arch, s.capture_mode, s.env_fingerprint_id, s.p50_us, cv_pct=s.cv_pct, timer=s.timer,
        ) == M2_DISPOSITION_FLOOR_AMBIGUOUS
    ]
    a3_floored_shell = [
        s for s in a3_floored
        if classify_m2_aclgraph_censoring(
            s.soc_arch, s.capture_mode, s.env_fingerprint_id, s.p50_us, cv_pct=s.cv_pct, timer=s.timer,
        ) == M2_DISPOSITION_SHELL_DIAGNOSTIC
    ]
    tmode_eager = [s for s in samples if s.timing_mode.strip().lower() == "eager"]
    tmode_sat = [s for s in samples if s.timing_mode.strip().lower() == "stream_saturated"]
    skew_inclusive = [s for s in samples if s.arrival_skew_inclusive]
    non_skew = [s for s in samples if not s.arrival_skew_inclusive]
    return {
        "all": _agg(samples),
        "eager_only": _agg(eager),
        "aclgraph_only": _agg(aclgraph),
        A3_ACLGRAPH_COHORT_CLEAN: _agg(a3_clean),
        A3_ACLGRAPH_COHORT_FLOORED: _agg(a3_floored),
        A3_ACLGRAPH_COHORT_UNKNOWN: _agg(a3_unknown),
        "a3_floored_partition": {
            M2_DISPOSITION_FLOOR_DISQUALIFIED: _agg(a3_floored_disq),
            M2_DISPOSITION_FLOOR_AMBIGUOUS: _agg(a3_floored_ambig),
            M2_DISPOSITION_SHELL_DIAGNOSTIC: _agg(a3_floored_shell),
        },
        "timing_mode_partition": {
            "eager": _agg(tmode_eager),
            "stream_saturated": _agg(tmode_sat),
            "arrival_skew_inclusive_count": len(skew_inclusive),
            "arrival_skew_inclusive": _agg(skew_inclusive),
            "non_skew_synchronized": _agg(non_skew),
        },
        "a3_aclgraph_env_cohorts": {
            "clean_envs": sorted(clean_env_ids),
            "floored_envs": sorted(floored_env_ids),
            "unknown_envs": sorted(unknown_env_ids),
        },
        "suspected_capture_floor_count": floor_count,
    }


def _evaluate_eager_subset_passed(
    samples: Sequence[ScoredSample], *, aic_count: int,
) -> bool | None:
    """Evaluate simultaneous regime + 0-inversion + physics gate over eager-only samples."""
    eager = [s for s in samples if s.capture_mode.lower() == "eager"]
    if not eager:
        return None
    by_regime: dict[str, list[ScoredSample]] = defaultdict(list)
    for sample in eager:
        by_regime[sample.regime].append(sample)
    regimes_ok = all(
        _evaluate_regime_bucket(by_regime[reg])["passed"]
        for reg in REGIME_ORDER
        if reg in by_regime
    )
    inversions = detect_trend_and_cliff_inversions(eager)
    phys = evaluate_physics_invariants(eager)
    _ = aic_count
    return bool(
        regimes_ok
        and inversions["trend_inversions"] == 0
        and inversions["cliff_inversions"] == 0
        and phys["passed"]
    )


def _evaluate_non_skew_subset_passed(
    samples: Sequence[ScoredSample], *, aic_count: int,
) -> bool | None:
    """Evaluate simultaneous regime + 0-inversion + physics gate over synchronized non-skew samples."""
    non_skew = [s for s in samples if not s.arrival_skew_inclusive]
    if not non_skew:
        return None
    by_regime: dict[str, list[ScoredSample]] = defaultdict(list)
    for sample in non_skew:
        by_regime[sample.regime].append(sample)
    regimes_ok = all(
        _evaluate_regime_bucket(by_regime[reg])["passed"]
        for reg in REGIME_ORDER
        if reg in by_regime
    )
    inversions = detect_trend_and_cliff_inversions(non_skew)
    phys = evaluate_physics_invariants(non_skew)
    _ = aic_count
    return bool(
        regimes_ok
        and inversions["trend_inversions"] == 0
        and inversions["cliff_inversions"] == 0
        and phys["passed"]
    )


def _is_aclgraph_shell_consistent(
    sample: ScoredSample,
    *,
    empty_control_p50_us: float | None = None,
    empty_control_band_us: float | None = None,
) -> bool:
    """Validate aclgraph L1 shell diagnostic point on physical lower/upper shell bounds."""
    pred = float(sample.pred_us)
    l_star = float(sample.l_star_us)
    if pred < l_star - MIN_POSITIVE_US:
        return False
    obs = float(sample.p50_us)
    phys_tol = max(
        BAND_C_MICRO_ATOL_US,
        (CV_NOISE_MULT * float(sample.cv_pct) / PERCENT_SCALE) * max(obs, 1.0),
    )
    if l_star > obs + phys_tol:
        return False
    if pred > obs + phys_tol:
        return False
    fp_key = sample.env_fingerprint_id.strip().lower()
    ctrl_raw = (
        empty_control_p50_us
        if empty_control_p50_us is not None
        else sample.empty_control_p50_us
    )
    ctrl_us = (
        float(ctrl_raw)
        if ctrl_raw is not None
        else EMPTY_GRAPH_CONTROL_BY_FINGERPRINT_US.get(fp_key)
    )
    if ctrl_us is None:
        return False
    band_raw = (
        empty_control_band_us
        if empty_control_band_us is not None
        else sample.empty_control_band_us
    )
    if band_raw is not None:
        noise_us = max(
            max(0.0, float(band_raw)),
            (CV_NOISE_MULT * float(sample.cv_pct) / PERCENT_SCALE) * max(obs, 1.0),
        )
    else:
        noise_us = max(
            BAND_C_MICRO_ATOL_US,
            (CV_NOISE_MULT * float(sample.cv_pct) / PERCENT_SCALE) * max(obs, float(ctrl_us)),
        )
    return obs <= pred + float(ctrl_us) + noise_us


def evaluate_group_samples(
    samples: Sequence[ScoredSample], *, aic_count: int,
) -> dict[str, Any]:
    """Evaluate one ``(family, upstream_abi, sku)`` group with bare-eligible regime + shell-envelope gating."""
    if not samples:
        return {
            "family": "",
            "upstream_abi": "",
            "sku": "",
            "soc_arch": "",
            "level": "",
            "count": 0,
            "bare_eligible_count": 0,
            "case_ids": [],
            "point_outcomes": {},
            "passed": False,
            "eager_only_passed": None,
            "non_skew_only_passed": None,
            "regimes": {},
            "trend_inversions": 0,
            "cliff_inversions": 0,
            "noise_ties": 0,
            "inversion_examples": [],
            "physics_invariants": evaluate_physics_invariants(()),
            "capture_floor_diagnostics": compute_capture_floor_diagnostics(()),
            "shell_diagnostic_summary": {"count": 0, "consistent_count": 0, "passed": True},
        }
    unassigned = [s for s in samples if not s.regime and not s.regime_frozen]
    if unassigned:
        assign_regimes(unassigned, aic_count)
    bare_samples = [s for s in samples if s.m2_disposition == M2_DISPOSITION_BARE_ELIGIBLE]
    shell_samples = [s for s in samples if s.m2_disposition in SHELL_DIAGNOSTIC_M2_DISPOSITIONS]
    disq_samples = [s for s in samples if s.m2_disposition in FLOOR_DISQUALIFIED_M2_DISPOSITIONS]
    gate_samples = bare_samples if bare_samples else list(samples)
    by_regime: dict[str, list[ScoredSample]] = defaultdict(list)
    for sample in gate_samples:
        by_regime[sample.regime].append(sample)
    regimes_out = {
        reg: _evaluate_regime_bucket(by_regime[reg])
        for reg in REGIME_ORDER
        if reg in by_regime
    }
    shell_consistent = {s.case_id: _is_aclgraph_shell_consistent(s) for s in shell_samples}
    shell_ok = all(shell_consistent.values())
    point_outcomes: dict[str, dict[str, Any]] = {}
    for sample in sorted(samples, key=lambda s: s.case_id):
        po = _point_outcome_record(sample, BAND_POINT_LIMITS[sample.band])
        if sample.case_id in shell_consistent:
            po["shell_diagnostic_only"] = True
            po["shell_envelope_consistent"] = shell_consistent[sample.case_id]
        point_outcomes[sample.case_id] = po
    inversions = detect_trend_and_cliff_inversions(gate_samples)
    phys = evaluate_physics_invariants(gate_samples)
    diag = compute_capture_floor_diagnostics(samples)
    regimes_pass = bool(regimes_out) and all(r["passed"] for r in regimes_out.values())
    if bare_samples:
        passed = (
            regimes_pass
            and inversions["trend_inversions"] == 0
            and inversions["cliff_inversions"] == 0
            and phys["passed"]
            and shell_ok
        )
    else:
        passed = bool(shell_samples) and shell_ok and not disq_samples and phys["passed"]
    first = samples[0]
    return {
        "family": first.family,
        "upstream_abi": first.upstream_abi,
        "sku": first.sku,
        "soc_arch": first.soc_arch,
        "level": first.level,
        "count": len(samples),
        "bare_eligible_count": len(bare_samples),
        "case_ids": sorted(s.case_id for s in samples),
        "point_outcomes": point_outcomes,
        "passed": passed,
        "eager_only_passed": _evaluate_eager_subset_passed(samples, aic_count=aic_count),
        "non_skew_only_passed": _evaluate_non_skew_subset_passed(samples, aic_count=aic_count),
        "regimes": regimes_out,
        "trend_inversions": inversions["trend_inversions"],
        "cliff_inversions": inversions["cliff_inversions"],
        "noise_ties": inversions["noise_ties"],
        "inversion_examples": inversions["examples"],
        "physics_invariants": phys,
        "capture_floor_diagnostics": diag,
        "shell_diagnostic_summary": {
            "count": len(shell_samples),
            "consistent_count": sum(1 for ok in shell_consistent.values() if ok),
            "passed": shell_ok,
        },
    }


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return int(val)
    return None


def _extract_metadata_dict(spec: Any) -> dict[str, Any]:
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode

    if isinstance(spec, LogicalOpNode):
        from mindie_agent.sim.catalog.implementation_evidence import operator_contract_wire

        return dict(operator_contract_wire(spec))
    raw_meta = getattr(spec, "metadata", None) if spec is not None else None
    if not raw_meta:
        return {}
    if isinstance(raw_meta, Mapping):
        return dict(raw_meta)
    try:
        return dict(raw_meta)
    except (TypeError, ValueError):
        return {}


def _extract_program_implementation(row: object) -> str:
    """Read the implementation identity carried by the evaluated row."""
    spec = _row_op_spec(row)
    meta = _extract_metadata_dict(spec)
    prog = meta.get("program_execution")
    if isinstance(prog, Mapping):
        prog_impl = str(prog.get("implementation") or "").strip()
        if prog_impl:
            return prog_impl
    return str(getattr(row, "implementation", "") or "").strip()


def _detect_abi_contract_mismatch(
    rec: BoundCampaignCase, row_impl: str, row_fam: str,
) -> tuple[str, str] | None:
    ck = rec.canonical_key
    uabi = ck.upstream_abi.strip()
    uabi_lo = uabi.lower()
    impl_lo = row_impl.strip().lower()
    if not uabi_lo or not impl_lo:
        return None
    if "mega_moe" in uabi_lo and "mega_moe" not in impl_lo and "megamoe" not in impl_lo:
        return MISMATCH_ABI, f"silicon={uabi} vs sim={row_impl}"
    if ("recurrentkda" in uabi_lo or "recurrent_kda" in uabi_lo) and ("chunk" in impl_lo or "gdn" in impl_lo):
        return MISMATCH_ABI, f"silicon={uabi} vs sim={row_impl}"
    if "chunkgateddeltarule" in uabi_lo and "kda" in impl_lo:
        return MISMATCH_ABI, f"silicon={uabi} vs sim={row_impl}"
    if "recurrentgateddeltarule" in uabi_lo and ("chunk" in impl_lo or "kda" in impl_lo):
        return MISMATCH_ABI, f"silicon={uabi} vs sim={row_impl}"
    uabi_is_routing = any(tok in uabi_lo for tok in ROUTING_CONFLICT_TOKENS)
    impl_is_routing = any(tok in impl_lo for tok in ROUTING_CONFLICT_TOKENS)
    uabi_is_gmm = "groupedmatmul" in uabi_lo or "mega_moe" in uabi_lo
    impl_is_gmm = "groupedmatmul" in impl_lo or "mega_moe" in impl_lo
    if (impl_is_routing and uabi_is_gmm) or (uabi_is_routing and impl_is_gmm):
        return MISMATCH_ABI, f"silicon={uabi} vs sim={row_impl}"
    if "hccl" in impl_lo and "hccl" not in uabi_lo and not is_collective_or_mc2(ck.kind, ck.bench_builder, row_fam):
        return MISMATCH_ABI, f"silicon={uabi} vs sim={row_impl}"
    if "hccl" in uabi_lo and "hccl" not in impl_lo and not is_collective_or_mc2("", "", row_fam):
        return MISMATCH_ABI, f"silicon={uabi} vs sim={row_impl}"
    return None


def _norm_dtype_token(raw: Any) -> str:
    if raw is None:
        return ""
    low = str(raw).strip().lower()
    if not low:
        return ""
    return _DTYPE_NORM_MAP.get(low, low)


def _extract_int_tuple(raw: Any) -> tuple[int, ...]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return ()
    out: list[int] = []
    for item in raw:
        val = _safe_int(item)
        if val is None:
            return ()
        out.append(val)
    return tuple(out)


def _extract_rec_length_tuple(
    shape: Mapping[str, Any],
    op_attrs: Mapping[str, Any],
    tuple_keys: tuple[str, ...],
    scalar_keys: tuple[str, ...],
    default_count: int,
) -> tuple[int, ...]:
    for source in (shape, op_attrs):
        for key in tuple_keys:
            parsed = _extract_int_tuple(source.get(key))
            if parsed:
                return parsed
    for key in scalar_keys:
        val = _safe_int(shape.get(key))
        if val is not None:
            rec_seqs = _safe_int(
                shape.get("sequences") if "sequences" in shape else (
                    shape.get("batch") if "batch" in shape else shape.get("b")
                )
            )
            count = max(1, rec_seqs if rec_seqs is not None else default_count)
            return (val,) * count
    return ()


def _detect_block_sparse_and_mla_mismatch(
    rec: BoundCampaignCase,
    row_impl: str,
    spec: Any,
    meta: Mapping[str, Any],
    step_params: CellStepParams,
) -> tuple[str, str] | None:
    """Segregate BlockSparseAttention dense-bench & sparse/FP8 latent MLA mismatches."""
    ck = rec.canonical_key
    builder_lo = ck.bench_builder.strip().lower()
    uabi_lo = ck.upstream_abi.strip().lower()
    impl_lo = row_impl.strip().lower()
    shape = _case_shape(rec)

    if builder_lo == "fusion_attention":
        native_kind_lo = str(meta.get("native_kind") or "").strip().lower()
        is_block_sparse = (
            "blocksparseattention" in uabi_lo
            or native_kind_lo in BLOCK_SPARSE_NATIVE_KINDS
            or "block_sparse" in impl_lo
            or "gbsa" in impl_lo
        )
        rec_is_prefill = ck.op_attrs.get("is_prefill", shape.get("is_prefill"))
        spec_phase = str(getattr(spec, "phase", "") or "").strip().lower()
        is_decode_phase = (
            rec_is_prefill in (0, False)
            or (rec_is_prefill is None and (spec_phase == "decode" or step_params.phase == "decode"))
        )
        if is_block_sparse or is_decode_phase:
            return (
                MISMATCH_ABI,
                f"fusion_attention_contract:uabi={ck.upstream_abi},native_kind={native_kind_lo},decode={is_decode_phase}",
            )

    if builder_lo == "absorbed_mla":
        rec_kv_dt = _norm_dtype_token(
            ck.dtypes.get("kv_cache")
            or ck.dtypes.get("kv")
            or ck.dtypes.get("cache")
            or ck.dtypes.get("k")
            or "bf16"
        )
        idx_geom = meta.get("indexed_attention_geometry")
        if isinstance(idx_geom, Mapping):
            topk = _safe_int(idx_geom.get("topk")) or 0
            window = _safe_int(idx_geom.get("window")) or 0
            comp = _safe_int(idx_geom.get("compression_ratio")) or 1
            if topk > 0 or window > 0 or comp > 1:
                return (
                    MISMATCH_SPARSE_VS_DENSE_MLA,
                    f"absorbed_mla_dense_bench vs indexed_geom(topk={topk},win={window},comp={comp})",
                )
            live_kv_dt = _norm_dtype_token(idx_geom.get("cache_dtype"))
            if live_kv_dt and rec_kv_dt and live_kv_dt != rec_kv_dt:
                return MISMATCH_KV_DTYPE, f"absorbed_mla_kv_dtype:bench={rec_kv_dt} vs live={live_kv_dt}"
        tv = meta.get("attention_tensor_view")
        if isinstance(tv, Mapping):
            live_kv_dt = _norm_dtype_token(tv.get("cache_dtype"))
            if live_kv_dt and rec_kv_dt and live_kv_dt != rec_kv_dt:
                return MISMATCH_KV_DTYPE, f"absorbed_mla_view_kv_dtype:bench={rec_kv_dt} vs live={live_kv_dt}"
    return None


def _detect_paged_mla_swap_mismatch(
    rec: BoundCampaignCase, meta: Mapping[str, Any],
) -> tuple[str, str] | None:
    """Segregate paged_mla ``(1,H,1,512)->(1,kv=H,H=1,512)`` swap & full KV-tuple mismatches."""
    pm_geom = meta.get("paged_mla_geometry")
    if not isinstance(pm_geom, Mapping):
        return None
    ck = rec.canonical_key
    shape = _case_shape(rec)
    live_heads = _safe_int(pm_geom.get("heads"))
    rec_heads = _safe_int(shape.get("heads") if "heads" in shape else shape.get("num_heads"))
    if live_heads is not None and rec_heads is not None and rec_heads != live_heads:
        return MISMATCH_SHAPE, f"paged_mla_heads={rec_heads} vs live_heads={live_heads}"
    live_active = _safe_int(pm_geom.get("active_sequence_count"))
    rec_seqs = _safe_int(shape.get("sequences") if "sequences" in shape else shape.get("batch"))
    if live_active is not None and rec_seqs is not None and rec_seqs != live_active:
        return MISMATCH_SHAPE, f"paged_mla_seqs={rec_seqs} vs live_active={live_active}"
    live_kv_lengths = _extract_int_tuple(pm_geom.get("kv_lengths"))
    live_contexts = _extract_int_tuple(pm_geom.get("contexts"))
    live_targets = tuple(t for t in (live_kv_lengths, live_contexts) if t)
    if not live_targets:
        return None
    rec_kv_tuple = _extract_rec_length_tuple(
        shape,
        ck.op_attrs,
        ("kv_lengths", "actual_seq_lengths_kv", "seq_lens", "contexts"),
        ("kv_len", "seq_len"),
        default_count=len(live_targets[0]),
    )
    if rec_kv_tuple and rec_kv_tuple not in live_targets:
        return MISMATCH_SHAPE, f"paged_mla_kv_lengths={rec_kv_tuple} vs live={live_targets[0]}"
    return None


def _detect_dense_fia_prefill_mismatch(
    rec: BoundCampaignCase,
    spec: Any,
    local_shape: tuple[int, ...],
    meta: Mapping[str, Any],
    step_params: CellStepParams,
) -> tuple[str, str] | None:
    """Segregate non-causal ``q==kv``, ``dcp>1`` unsharded, dtype & full-tuple FIA mismatches."""
    ck = rec.canonical_key
    builder_lo = ck.bench_builder.strip().lower()
    if builder_lo not in DENSE_FIA_PREFILL_BUILDERS:
        return None
    shape = _case_shape(rec)
    world_size = _case_world_size(rec)
    tv = meta.get("attention_tensor_view") if isinstance(meta.get("attention_tensor_view"), Mapping) else {}
    live_q_dt = _norm_dtype_token(tv.get("query_dtype") or _logical_dtype(spec, default=""))
    rec_q_dt = _norm_dtype_token(ck.dtypes.get("query") or ck.dtypes.get("q") or ck.dtypes.get("input"))
    if live_q_dt and rec_q_dt and live_q_dt != rec_q_dt:
        return MISMATCH_KV_DTYPE, f"fia_query_dtype:bench={rec_q_dt} vs live={live_q_dt}"
    live_kv_dt = _norm_dtype_token(tv.get("cache_dtype"))
    rec_kv_dt = _norm_dtype_token(ck.dtypes.get("kv_cache") or ck.dtypes.get("kv") or ck.dtypes.get("k"))
    if live_kv_dt and rec_kv_dt and live_kv_dt != rec_kv_dt:
        return MISMATCH_KV_DTYPE, f"fia_kv_dtype:bench={rec_kv_dt} vs live={live_kv_dt}"

    req_shapes_raw = meta.get("request_shapes")
    req_pairs: list[tuple[int, int]] = []
    if isinstance(req_shapes_raw, Sequence) and not isinstance(req_shapes_raw, (str, bytes)):
        for pair in req_shapes_raw:
            vals = _extract_int_tuple(pair)
            if len(vals) == SHAPE_RANK_2D:
                req_pairs.append((vals[0], vals[1]))
    default_seqs = len(req_pairs) if req_pairs else max(1, step_params.concurrency)
    rec_kv_tuple = _extract_rec_length_tuple(
        shape,
        ck.op_attrs,
        ("kv_lengths", "actual_seq_lengths_kv", "seq_lens"),
        ("kv_len", "seq_len"),
        default_count=default_seqs,
    )
    rec_q_tuple = _extract_rec_length_tuple(
        shape,
        ck.op_attrs,
        ("q_lengths", "actual_seq_lengths", "query_lengths"),
        ("q_len", "query_len"),
        default_count=default_seqs,
    )

    cp_pairs = meta.get("cp_per_rank_pairs")
    cp_sweeps = meta.get("cp_per_rank_sweeps")
    live_cp = max(
        len(cp_pairs) if isinstance(cp_pairs, Sequence) and not isinstance(cp_pairs, (str, bytes)) else 1,
        len(cp_sweeps) if isinstance(cp_sweeps, Sequence) and not isinstance(cp_sweeps, (str, bytes)) else 1,
        _safe_int(meta.get("dcp")) or 1,
        _safe_int(meta.get("cp")) or 1,
        _safe_int(meta.get("cp_size")) or 1,
        step_params.dcp,
    )
    if live_cp > 1:
        rec_dcp = _safe_int(ck.op_attrs.get("dcp") or shape.get("dcp") or shape.get("cp_size"))
        live_local_kv = local_shape[1] if len(local_shape) >= SHAPE_RANK_2D else None
        unsharded_kv = (
            live_local_kv is not None
            and live_local_kv > 0
            and bool(rec_kv_tuple)
            and any(kv_v > live_local_kv for kv_v in rec_kv_tuple)
        )
        if (rec_dcp is None or rec_dcp == 1) and (world_size <= 1 or unsharded_kv):
            return (
                MISMATCH_DCP_SHARDING,
                f"fia_dcp_unsharded:live_cp={live_cp},bench_kv={rec_kv_tuple},live_local_kv={live_local_kv}",
            )

    if req_pairs:
        live_q_full = tuple(q_i for q_i, _ in req_pairs)
        live_kv_full = tuple(q_i + ctx_i for q_i, ctx_i in req_pairs)
        if rec_q_tuple and rec_q_tuple != live_q_full:
            return MISMATCH_SHAPE, f"fia_q_lengths={rec_q_tuple} vs live={live_q_full}"
        if rec_kv_tuple and rec_kv_tuple != live_kv_full:
            return MISMATCH_SHAPE, f"fia_kv_lengths={rec_kv_tuple} vs live={live_kv_full}"

    spec_phase = str(getattr(spec, "phase", "") or "").strip().lower()
    rec_is_prefill = ck.op_attrs.get("is_prefill", shape.get("is_prefill"))
    is_prefill = (
        rec_is_prefill in (1, True)
        or spec_phase == "prefill"
        or (spec_phase == "" and step_params.phase == "prefill")
    )
    if not is_prefill:
        return None
    live_is_causal = not (
        meta.get("noncausal") is True
        or meta.get("causal") is False
        or meta.get("is_causal") is False
        or tv.get("causal") is False
    )
    rec_sparse = ck.op_attrs.get("sparse_mode", shape.get("sparse_mode"))
    rec_causal = ck.op_attrs.get("causal", shape.get("causal"))
    bench_is_causal = (
        (rec_sparse is not None and _safe_int(rec_sparse) not in (None, 0))
        or rec_causal is True
    )
    if live_is_causal == bench_is_causal:
        return None
    if rec_q_tuple and rec_kv_tuple and len(rec_q_tuple) == len(rec_kv_tuple):
        check_pairs = list(zip(rec_q_tuple, rec_kv_tuple, strict=True))
    elif rec_q_tuple and rec_kv_tuple:
        return MISMATCH_SHAPE, f"fia_q_kv_arity_mismatch:q={rec_q_tuple},kv={rec_kv_tuple}"
    else:
        fallback_q = rec_q_tuple[0] if rec_q_tuple else step_params.per_seq_tokens
        fallback_kv = (
            rec_kv_tuple[0]
            if rec_kv_tuple
            else (step_params.per_seq_tokens + step_params.step_context)
        )
        check_pairs = [(fallback_q, fallback_kv)]
    for q_i, kv_i in check_pairs:
        if q_i <= 1:
            continue
        eff_kv = max(q_i, kv_i)
        causal_pairs = float(q_i * (eff_kv - q_i)) + (float(q_i * (q_i + 1)) / CAUSAL_TRIANGLE_DIVISOR)
        dense_pairs = float(q_i * eff_kv)
        ratio = causal_pairs / max(dense_pairs, 1.0)
        if q_i >= kv_i or ratio < CAUSAL_MASK_DENSE_EQUIV_RATIO:
            return (
                MISMATCH_CAUSAL_MASK,
                f"fia_mask_mismatch:live_causal={live_is_causal},bench_causal={bench_is_causal},q={q_i},kv={kv_i},ratio={ratio:.4f}",
            )
    return None


def _is_ambiguous_a5_quant_matmul_scale(
    rec: BoundCampaignCase,
    shape: Mapping[str, Any],
) -> str | None:
    """Return declared E8M0 scale token when an A5 FP8 ``quant_matmul`` record lacks scale-ABI proof."""
    ck = rec.canonical_key
    extra = rec.case.extra_fields
    is_a5 = ck.soc_arch.strip().upper() == "A5" or "950" in ck.sku.lower()
    if not is_a5:
        return None
    in_dt = _norm_dtype_token(ck.dtypes.get("input") or shape.get("dtype") or "")
    w_dt = _norm_dtype_token(ck.dtypes.get("weight") or shape.get("weight_dtype") or in_dt)
    declared_ws = _norm_dtype_token(
        ck.dtypes.get("weight_scale")
        or shape.get("weight_scale")
        or ck.quant_meta.get("weight_scale_format")
        or ck.quant_meta.get("weight_scale_dtype")
    )
    exec_ws = _norm_dtype_token(extra.get("executed_weight_scale_dtype"))
    if (
        in_dt == "fp8_e4m3"
        and w_dt == "fp8_e4m3"
        and declared_ws in _QUANT_MATMUL_E8M0_TOKENS
        and not exec_ws
        and not _has_trans_quant_param_v2_kernel(extra)
        and not bool(extra.get("mxfp8_scale_e8m0_verified"))
    ):
        return declared_ws
    return None


def detect_v2_profiler_builder_defect(
    rec: BoundCampaignCase,
    *,
    row: Any | None = None,
    step_params: CellStepParams | None = None,
) -> tuple[str, str] | None:
    """Detect proven v2 profiler builder defects (M1-1..M1-4, mhc_stream_mix, grouped_matmul FP8/INT8)."""
    ck = rec.canonical_key
    case = rec.case
    builder_lo = ck.bench_builder.strip().lower()
    uabi_lo = ck.upstream_abi.strip().lower()
    shape = _case_shape(rec)
    extra = case.extra_fields
    spec = _row_op_spec(row) if row is not None else None
    local_shape = _logical_shape(spec)
    row_impl = str(getattr(row, "implementation", "") or "").strip().lower() if row is not None else ""
    row_oid = str(getattr(row, "op_id", "") or "").strip().lower() if row is not None else ""

    # M1-1: conv1d|aclnnCausalConv1d invoking causal_conv1d_update in multi-token/prefill
    if builder_lo == "causal_conv1d_update" and (
        (step_params is not None and (step_params.phase == "prefill" or step_params.per_seq_tokens > 1))
        or (
            _safe_int(shape.get("batch")) is not None
            and _safe_int(shape.get("tokens")) is not None
            and _safe_int(shape.get("batch")) == _safe_int(shape.get("tokens"))
            and (_safe_int(shape.get("seq_len")) or 1) > 1
        )
    ):
        return MISMATCH_V2_CONV1D_UPDATE, f"builder={ck.bench_builder}:shape={shape}"

    # causal_conv1d_fn sub-tensor defect: observed p50 violates compulsory 2*T*W*eb HBM speed-of-light
    conv_kernel_lo = str(shape.get("conv_kernel") or "").strip().lower()
    conv_mode_lo = str(shape.get("conv_mode") or "").strip().lower()
    if builder_lo == "causal_conv1d_fn" or (
        builder_lo == "causal_conv1d_update"
        and conv_kernel_lo == "npu_causal_conv1d_fn"
        and conv_mode_lo == "prefill"
    ):
        conv_t = _safe_int(shape.get("conv_tokens")) or _safe_int(shape.get("tokens"))
        conv_w = _safe_int(shape.get("conv_width")) or _safe_int(shape.get("width"))
        obs_us = float(case.p50_us or 0.0)
        if conv_t and conv_w and conv_t > 0 and conv_w > 0 and obs_us > 0.0:
            conv_dt = _norm_dtype_token(
                shape.get("dtype") or ck.dtypes.get("input") or "bf16"
            ) or "bf16"
            compulsory_bytes = float(_KV_TWO_PLANES * conv_t * conv_w) * float(dtype_bytes(conv_dt))
            arch_up = ck.soc_arch.strip().upper()
            hbm_peak_bps = (
                A5_DIE_HBM_PEAK_BYTES_PER_S
                if (arch_up == "A5" or "950" in ck.sku.lower())
                else A3_DIE_HBM_PEAK_BYTES_PER_S
            )
            hbm_sol_us = (compulsory_bytes / hbm_peak_bps) * US_PER_SECOND
            if obs_us < hbm_sol_us:
                return (
                    MISMATCH_V2_CAUSAL_CONV_SUBTENSOR,
                    f"builder={ck.bench_builder}:t={conv_t}:w={conv_w}:obs={obs_us:.3f}us<hbm_sol={hbm_sol_us:.3f}us",
                )

    # M1-2: A5 add_rms_norm_quant invoking static npu_add_rms_norm_quant instead of dynamic
    if (builder_lo == "add_rms_norm_quant" and ck.soc_arch.upper() == "A5"
            and "npu_add_rms_norm_quant" in uabi_lo and "dynamic" not in uabi_lo
            and (not row_impl or "dynamic" in row_impl or "dynamic" in str(ck.quant_meta).lower())):
        return MISMATCH_V2_STATIC_ADD_RMS_NORM_QUANT, f"silicon={ck.upstream_abi}:live={row_impl}"

    # M1-3: vocab_embedding flattened to (tokens * hidden, 1)
    if builder_lo == "vocab_embedding":
        rec_w = _safe_int(shape.get("width"))
        rec_toks = _safe_int(shape.get("tokens"))
        live_w = local_shape[-1] if local_shape else None
        if rec_w == 1 and ((live_w is not None and live_w > 1) or (rec_toks is not None and rec_toks > 1)):
            return MISMATCH_V2_VOCAB_EMBEDDING_FLATTENED, f"tokens={rec_toks},width={rec_w},live_w={live_w}"

    # M1-4: vector_pack_indices aliased to strided_gather(idx=zeros)
    pack_hint = " ".join((
        uabi_lo,
        str(extra.get("op_name") or "").lower(),
        str(extra.get("source_op") or "").lower(),
        row_oid,
    ))
    if (
        builder_lo in _M1_4_PACK_INDICES_BUILDERS
        and not bool(extra.get("triton_sort_verified"))
        and any(
            tok in pack_hint for tok in ("_pack_sorted_candidates", "_prepare_local_sort_inputs", "vector_pack_indices")
        )
    ):
        return MISMATCH_V2_PACK_INDICES_STRIDED_GATHER, f"builder={ck.bench_builder}:hint={pack_hint.strip()}"

    # mhc_stream_mix width/4 or width==1 truncation defect
    if builder_lo == "mhc_stream_mix":
        rec_w = _safe_int(shape.get("width"))
        live_w = local_shape[-1] if local_shape else _safe_int(extra.get("expected_width"))
        if rec_w is not None and (
            (rec_w == 1 and (live_w is None or live_w > 1))
            or (live_w is not None and live_w > 0 and rec_w * MHC_STREAM_MIX_WIDTH_DIVISOR == live_w)
            or bool(extra.get("width_divided_by_4"))
        ):
            return MISMATCH_V2_MHC_STREAM_MIX_WIDTH, f"width={rec_w}:live_w={live_w}"

    # grouped_matmul INT8-allocated FP8-labeled defect
    if builder_lo == "grouped_matmul":
        declared_dtypes = {_norm_dtype_token(v) for v in ck.dtypes.values() if v}
        fp8_labeled = bool(
            (declared_dtypes & GROUPED_MATMUL_FP8_DTYPE_TOKENS)
            or "fp8" in uabi_lo
            or "hifloat8" in uabi_lo
        )
        alloc_tokens = {
            _norm_dtype_token(extra.get(k))
            for k in ("allocated_dtype", "storage_dtype", "buffer_dtype", "weight_allocated_dtype")
            if extra.get(k)
        } | {
            _norm_dtype_token(ck.quant_meta.get(k))
            for k in ("allocated_dtype", "storage_dtype", "buffer_dtype")
            if ck.quant_meta.get(k)
        }
        if fp8_labeled and "int8" in alloc_tokens:
            return MISMATCH_V2_GROUPED_MATMUL_INT8_FP8, f"dtypes={dict(ck.dtypes)}:alloc={sorted(alloc_tokens)}"

    # A5 FP8+E8M0 quant_matmul lacking explicit executed weight-scale ABI proof
    if builder_lo == "quant_matmul":
        ambig_ws = _is_ambiguous_a5_quant_matmul_scale(rec, shape)
        if ambig_ws is not None:
            return (
                MISMATCH_V2_A5_QUANT_MATMUL_AMBIGUOUS_SCALE,
                f"sku={ck.sku}:dtypes={dict(ck.dtypes)}:weight_scale={ambig_ws}",
            )
    return None


def detect_benchmark_contract_mismatch(
    rec: BoundCampaignCase,
    row: Any,
    step_params: CellStepParams,
) -> tuple[str, str] | None:
    """Detect exact 1:1 ABI/builder/shape contract mismatches between campaign & live sim."""
    ck = rec.canonical_key
    row_impl = str(getattr(row, "implementation", "") or "").strip()
    row_fam = str(getattr(row, "family", "") or "").strip().lower()
    spec = _row_op_spec(row)
    local_shape = _logical_shape(spec)
    meta = _extract_metadata_dict(spec)
    uabi_lo = ck.upstream_abi.strip().lower()
    builder_lo = ck.bench_builder.strip().lower()
    shape = _case_shape(rec)
    world_size = _case_world_size(rec)

    if rec.case.bench_builder and ck.bench_builder and rec.case.bench_builder.strip().lower() != builder_lo:
        return MISMATCH_BUILDER, f"case_builder={rec.case.bench_builder} vs key_builder={ck.bench_builder}"

    v2_defect = detect_v2_profiler_builder_defect(rec, row=row, step_params=step_params)
    if v2_defect is not None:
        return v2_defect

    fused_indexer_topk = (
        builder_lo == "indexer_topk"
        and row_fam == "indexer"
        and _is_fused_lightning_indexer_row(row)
    )
    if not fused_indexer_topk:
        abi_hit = _detect_abi_contract_mismatch(rec, row_impl, row_fam)
        if abi_hit is not None:
            return abi_hit

    row_oid_lo = str(getattr(row, "op_id", "") or "").strip().lower()
    row_recipe_lo = (_row_recipe(row) or _logical_recipe(spec)).strip().lower()
    is_mla_grouped_output = (
        builder_lo == "grouped_matmul"
        and (
            row_recipe_lo in _MLA_GROUPED_OUTPUT_RECIPES
            or any(tok in row_oid_lo for tok in _MLA_GROUPED_OUTPUT_RECIPES)
        )
    )

    if (
        not fused_indexer_topk
        and not is_mla_grouped_output
        and row_fam
        and builder_lo in BUILDER_TO_CANONICAL_FAMILY_MAP
    ):
        compat_fams = set(BUILDER_TO_CANONICAL_FAMILY_MAP[builder_lo])
        if builder_lo == "grouped_matmul":
            compat_fams.discard("gemm")
        norm_row_fam = normalize_collective_family(row_fam) or row_fam
        if row_fam not in compat_fams and norm_row_fam not in compat_fams:
            return MISMATCH_BUILDER, f"builder={ck.bench_builder} incompatible with row_family={row_fam}"

    if builder_lo == "grouped_matmul" and not is_mla_grouped_output:
        rec_e = (
            _safe_int(shape.get("e"))
            or _safe_int(shape.get("matrix_groups"))
            or _safe_int(shape.get("experts"))
            or _safe_int(shape.get("num_experts"))
        )
        live_groups = (
            _safe_int(meta.get("matrix_groups"))
            or _safe_int(meta.get("num_experts"))
            or _safe_int(meta.get("experts"))
        )
        is_dense_e1_row = (
            live_groups == _DENSE_E1_GROUPS
            or row_fam in DENSE_GEMM_FAMILIES
            or ".shared." in row_oid_lo
            or "shared_expert" in row_oid_lo
        )
        if rec_e is not None and rec_e > _DENSE_E1_GROUPS and is_dense_e1_row:
            return (
                MISMATCH_BUILDER,
                f"grouped_matmul_e={rec_e}_bound_to_dense_e1:family={row_fam}:groups={live_groups}:op={row_oid_lo}",
            )

    attn_mla_hit = _detect_block_sparse_and_mla_mismatch(rec, row_impl, spec, meta, step_params)
    if attn_mla_hit is not None:
        return attn_mla_hit

    paged_hit = _detect_paged_mla_swap_mismatch(rec, meta)
    if paged_hit is not None:
        return paged_hit

    fia_hit = _detect_dense_fia_prefill_mismatch(rec, spec, local_shape, meta, step_params)
    if fia_hit is not None:
        return fia_hit

    if "mega_moe" in uabi_lo or "megamoe" in uabi_lo or builder_lo.startswith("megamoe"):
        rec_k = _safe_int(shape.get("k"))
        live_comm = _safe_int(meta.get("comm_group_size") or meta.get("ep_size")) or 0
        if rec_k == 1 or (world_size <= 1 and live_comm > 1):
            return MISMATCH_DUMMY_K1_MEGA_MOE, f"silicon_k={rec_k},ws={world_size} vs live_comm={live_comm}"

    is_indexer = (
        builder_lo in INDEXER_BUILDERS
        or "lightningindexer" in uabi_lo
        or "msaindexscore" in uabi_lo
    )
    if is_indexer and step_params.phase == "decode":
        rec_seqs = _safe_int(shape.get("sequences"))
        rec_q_len = _safe_int(shape.get("q_len"))
        if rec_seqs is not None and rec_seqs > max(step_params.concurrency * INDEXER_EXPAND_RATIO, INDEXER_SEQ_ABS_THRESHOLD):
            return MISMATCH_POOLED_INDEXER, f"decode_seqs={rec_seqs} vs live_conc={step_params.concurrency}"
        if rec_q_len is not None and rec_q_len > max(step_params.per_seq_tokens * INDEXER_EXPAND_RATIO, INDEXER_SEQ_ABS_THRESHOLD):
            return MISMATCH_POOLED_INDEXER, f"decode_q_len={rec_q_len} vs live_per_seq={step_params.per_seq_tokens}"

    if builder_lo in DENSE_GEMM_SHAPE_BUILDERS and len(local_shape) == SHAPE_RANK_3D:
        rec_n, rec_k = _safe_int(shape.get("n")), _safe_int(shape.get("k"))
        live_n, live_k = local_shape[1], local_shape[2]
        if (rec_n is not None and live_n > 0 and rec_n != live_n) or (rec_k is not None and live_k > 0 and rec_k != live_k):
            return MISMATCH_SHAPE, f"gemm_nk=({rec_n},{rec_k}) vs live_nk=({live_n},{live_k})"
    if local_shape and any(dim == 0 for dim in local_shape):
        return MISMATCH_SHAPE, f"live_zero_shape={local_shape}"
    if is_collective_or_mc2(ck.kind, ck.bench_builder, row_fam):
        live_comm = _safe_int(meta.get("comm_group_size"))
        if live_comm is not None and live_comm > 1 and world_size != live_comm:
            return MISMATCH_SHAPE, f"collective_ws={world_size} vs live_comm={live_comm}"
    if (builder_lo == "moe_token_unpermute" and len(local_shape) == SHAPE_RANK_3D
            and local_shape[1] > 1 and _safe_int(shape.get("top_k")) == 1):
        return MISMATCH_SHAPE, f"moe_unpermute_topk=1 vs live_topk={local_shape[1]}"
    return None


def summarize_benchmark_contract_mismatches(
    mismatches: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize segregated benchmark contract mismatches with exact per-reason counts."""
    counts = Counter(str(m.get("reason") or MISMATCH_SHAPE) for m in mismatches)
    by_reason = {reason: int(counts.get(reason, 0)) for reason in BENCHMARK_MISMATCH_REASONS}
    for extra_reason, cnt in sorted(counts.items()):
        if extra_reason not in by_reason:
            by_reason[extra_reason] = int(cnt)
    return {
        "total": len(mismatches),
        "by_reason": by_reason,
        "samples": list(mismatches[:TOP_REPORT_FAILURES]),
    }


def normalize_eval_error_kind(error_msg: str) -> str:
    """Normalize a raw cell/op evaluation error string into a canonical kind."""
    text = str(error_msg or "").strip()
    if not text:
        return "unknown_eval_error"
    parts = text.split(":")
    head = parts[0]
    if head in {"cell_eval_error", "fabric_eval_error", "ref_eval_error"} and len(parts) >= SHAPE_RANK_3D:
        if head == "ref_eval_error" and len(parts) > SHAPE_RANK_3D:
            return f"cell_eval_error:{parts[SHAPE_RANK_3D]}"
        return f"{head}:{parts[2]}"
    return head


def summarize_eval_errors_by_kind(eval_errors: Sequence[str]) -> dict[str, int]:
    """Group all evaluation errors by normalized error kind."""
    counts = Counter(normalize_eval_error_kind(err) for err in eval_errors)
    return dict(sorted(counts.items()))


# ---------------------------------------------------------------------------
# Deferred Accounting, Store Streaming & Greedy Set-Cover
# ---------------------------------------------------------------------------
def load_deferred_accounting(
    store_dir: Path, skus: Sequence[str],
) -> dict[str, Any]:
    """Load deferred physics-only and ``blocked_hw_fabric`` JSON tallies."""
    files_out: list[dict[str, Any]] = []
    physics_only_total = 0
    blocked_hw_fabric_total = 0
    seen_paths: set[Path] = set()
    search_dirs: list[Path] = []
    for sku_short in skus:
        sub = store_dir / sku_short
        if sub.is_dir():
            search_dirs.append(sub)
    if not search_dirs and store_dir.is_dir():
        search_dirs.append(store_dir)
    for base in search_dirs:
        for path in sorted(base.glob("*deferred*.json")):
            if path in seen_paths or not path.is_file():
                continue
            seen_paths.add(path)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except TimeoutError:
                raise
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            status = str(payload.get("status") or "physics_only_deferred")
            count = int(
                payload.get("total_blocked")
                or payload.get("total_deferred")
                or len(payload.get("case_ids") or payload.get("deferred_case_ids") or ())
            )
            if status == "blocked_hw_fabric":
                blocked_hw_fabric_total += count
            else:
                physics_only_total += count
            files_out.append({
                "file": path.name,
                "sku": str(payload.get("sku") or ""),
                "soc_arch": str(payload.get("soc_arch") or ""),
                "status": status,
                "reason": str(payload.get("reason") or ""),
                "count": count,
                "by_kind": dict(payload.get("by_kind") or {}),
                "by_world_size": dict(payload.get("by_world_size") or {}),
                "by_source": dict(payload.get("by_source") or {}),
            })
    return {
        "physics_only_deferred_total": physics_only_total,
        "blocked_hw_fabric_total": blocked_hw_fabric_total,
        "files": files_out,
    }


def _extract_edges(raw_edges: Any) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw_edges, Sequence) or isinstance(raw_edges, (str, bytes)):
        return ()
    out: list[tuple[str, str]] = []
    for edge in raw_edges:
        if isinstance(edge, Sequence) and not isinstance(edge, (str, bytes)) and len(edge) >= 2:
            out.append((str(edge[0]), str(edge[1])))
    return tuple(out)


def _build_qualified_record(
    rec: Mapping[str, Any],
    obs_mhz: float,
    *,
    source_file: str = "",
) -> BoundCampaignCase:
    assert_no_predicted_shortcut_keys(rec, context=str(rec.get("case_id") or "record"))
    raw_ck = rec.get("canonical_key")
    if isinstance(raw_ck, CanonicalKernelKey):
        ck = raw_ck
    elif isinstance(raw_ck, Mapping):
        ck = CanonicalKernelKey.from_mapping(raw_ck)
    else:
        raise CampaignIntegrityError(f"missing_canonical_key:{rec.get('case_id') or ''}")
    case_payload = {str(k): v for k, v in rec.items() if str(k) != "canonical_key"}
    case_payload.setdefault("observed_clock_mhz", float(obs_mhz))
    case_rec = CampaignCaseRecord.from_mapping(case_payload)
    if case_rec.case_id != ck.case_id() or case_rec.canonical_key_digest != ck.digest():
        raise CampaignIntegrityError(
            f"canonical_key_case_id_mismatch:{case_rec.case_id}!={ck.case_id()}"
        )
    if case_rec.bench_builder and ck.bench_builder and case_rec.bench_builder.strip().lower() != ck.bench_builder.strip().lower():
        raise CampaignIntegrityError(
            f"mismatched_builder:{case_rec.case_id}:case={case_rec.bench_builder}:key={ck.bench_builder}"
        )
    level = str(rec.get("level") or ("L2" if ck.kind == "subgraph" else "L1"))
    env_fp = str(
        rec.get("env_fingerprint_id")
        or case_rec.extra_fields.get("env_fingerprint_id")
        or ""
    )
    timer = str(
        rec.get("timer")
        or case_rec.extra_fields.get("timer")
        or ("msprof" if "msprof" in source_file.lower() else "event")
    )
    return BoundCampaignCase(
        case=case_rec,
        canonical_key=ck,
        level=level,
        normalized_clock_mhz=float(obs_mhz),
        env_fingerprint_id=env_fp,
        source_file=source_file,
        timer=timer,
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(SHA256_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _expected_sha256_from_siblings(jsonl_path: Path) -> str | None:
    sums_path = jsonl_path.parent / "SHA256SUMS.txt"
    if sums_path.is_file():
        for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
            parts = raw_line.strip().split()
            if len(parts) >= 2 and Path(parts[-1]).name == jsonl_path.name:
                return parts[0].strip().lower()
    manifest_path = jsonl_path.parent / "manifest.json"
    if manifest_path.is_file():
        try:
            doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, json.JSONDecodeError):
            doc = None
        if isinstance(doc, Mapping):
            for key in ("jsonl_sha256", "sha256", "file_sha256"):
                val = doc.get(key)
                if isinstance(val, str) and len(val.strip()) == SHA256_HEX_LENGTH:
                    return val.strip().lower()
    return None


def load_sealed_msprof_supplement(
    jsonl_path: Path,
    *,
    expected_sha256: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load & SHA256-verify a sealed supplemental ``msprof`` JSONL (e.g., A5 7-op recapture)."""
    if not jsonl_path.is_file():
        raise CampaignIntegrityError(f"missing_supplemental_msprof:{jsonl_path}")
    actual_sha = _file_sha256(jsonl_path)
    exp_sha = (expected_sha256 or _expected_sha256_from_siblings(jsonl_path) or "").strip().lower()
    if exp_sha and actual_sha != exp_sha:
        raise CampaignIntegrityError(
            f"supplemental_msprof_sha256_mismatch:{jsonl_path.name}:expected={exp_sha}:actual={actual_sha}"
        )
    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            doc = json.loads(line)
            if not isinstance(doc, Mapping):
                raise CampaignIntegrityError(f"supplemental_msprof_invalid_row:{jsonl_path.name}:{idx}")
            assert_no_predicted_shortcut_keys(doc, context=f"{jsonl_path.name}:{idx}")
            rows.append(dict(doc))
    meta = {
        "file": jsonl_path.name,
        "sha256": actual_sha,
        "sha256_verified": bool(exp_sha),
        "record_count": len(rows),
    }
    return rows, meta


_FULL_CAMPAIGN_RECORD_REQUIRED_KEYS: frozenset[str] = frozenset({
    "canonical_key",
    "canonical_key_digest",
    "split",
    "status",
    "timing_mode",
    "clock_operator",
    "p50_us",
})


def _extract_msprof_overlay_metrics(
    row: Mapping[str, Any],
    existing: BoundCampaignCase,
) -> tuple[float | None, float | None, float | None, float, int, str]:
    """Extract bare ``msprof`` latency, tail quantiles, CV, sample count, and capture mode."""
    nested_eager = row.get("msprof_eager_bare") if isinstance(row.get("msprof_eager_bare"), Mapping) else None
    nested_acl = row.get("msprof_aclgraph_bare") if isinstance(row.get("msprof_aclgraph_bare"), Mapping) else None
    p50_raw: Any = None
    nested: Mapping[str, Any] | None = None
    inferred_cap = "eager"
    eager_candidates = (
        row.get("msprof_eager_bare_kernel_p50_us"),
        row.get("msprof_eager_bare_p50_us"),
        nested_eager.get("p50_us") if nested_eager is not None else None,
    )
    for cand in eager_candidates:
        if cand is not None:
            p50_raw = cand
            nested = nested_eager
            inferred_cap = "eager"
            break
    if p50_raw is None and row.get("msprof_bare_kernel_p50_us") is not None:
        p50_raw = row.get("msprof_bare_kernel_p50_us")
        nested = nested_eager or nested_acl
        inferred_cap = "eager" if nested_eager is not None else str(existing.case.capture_mode or "eager")
    if p50_raw is None:
        acl_candidates = (
            row.get("msprof_aclgraph_bare_kernel_p50_us"),
            row.get("msprof_aclgraph_bare_p50_us"),
            nested_acl.get("p50_us") if nested_acl is not None else None,
        )
        for cand in acl_candidates:
            if cand is not None:
                p50_raw = cand
                nested = nested_acl
                inferred_cap = "aclgraph"
                break
    if p50_raw is None:
        p50_raw = row.get("p50_us")
        nested = nested_eager or nested_acl
    p50_val: float | None = None
    if p50_raw is not None:
        try:
            cand_f = float(p50_raw)
        except (TypeError, ValueError):
            cand_f = math.nan
        if math.isfinite(cand_f) and cand_f > 0.0:
            p50_val = cand_f
    p90_raw = (
        row.get("p90_us")
        if row.get("p90_us") is not None
        else (nested.get("p90_us") if nested is not None else None)
    )
    p90_val = float(p90_raw) if p90_raw is not None else p50_val
    p99_raw = (
        row.get("p99_us")
        if row.get("p99_us") is not None
        else (
            nested.get("p99_us")
            if nested is not None and nested.get("p99_us") is not None
            else (nested.get("max_us") if nested is not None else None)
        )
    )
    p99_val = float(p99_raw) if p99_raw is not None else p90_val
    cv_raw = (
        nested.get("cv_pct")
        if nested is not None and nested.get("cv_pct") is not None
        else row.get("cv_pct")
    )
    cv_val = float(cv_raw) if cv_raw is not None else _case_cv_pct(existing)
    sc_raw = (
        nested.get("sample_count")
        if nested is not None and nested.get("sample_count") is not None
        else (row.get("samples_count") or row.get("sample_count"))
    )
    samples_cnt = int(sc_raw) if sc_raw is not None else int(existing.case.samples_count)
    cap_mode = str(row.get("capture_mode") or inferred_cap)
    return p50_val, p90_val, p99_val, cv_val, samples_cnt, cap_mode


def apply_sealed_msprof_supplement(
    records: dict[str, BoundCampaignCase],
    supplement_rows: Sequence[Mapping[str, Any]],
    *,
    source_file: str = "a5_l1_zero_eager_sealed.jsonl",
    source_sha256: str = "",
) -> dict[str, Any]:
    """Ingest sealed supplemental ``msprof`` rows into ``records`` preserving canonical identity."""
    overlaid = 0
    added = 0
    cold_verified_count = 0
    for row in supplement_rows:
        assert_no_predicted_shortcut_keys(row, context=f"{source_file}:{row.get('case_id') or ''}")
        cid = str(row.get("case_id") or "").strip()
        if not cid:
            raise CampaignIntegrityError(f"supplemental_msprof_missing_case_id:{source_file}")
        existing = records.get(cid)
        has_full_record = (
            isinstance(row.get("canonical_key"), Mapping)
            and _FULL_CAMPAIGN_RECORD_REQUIRED_KEYS.issubset(row.keys())
        )
        if existing is None and has_full_record:
            sku_name = str(row.get("sku") or row["canonical_key"].get("sku") or "")
            nom = nominal_spec_for_sku(sku_name) if sku_name else None
            obs_clk = float(row.get("observed_clock_mhz") or (nom.nominal_clock_mhz if nom else 0.0))
            built = _build_qualified_record(row, obs_clk, source_file=source_file)
            built = BoundCampaignCase(
                case=built.case,
                canonical_key=built.canonical_key,
                level=built.level,
                normalized_clock_mhz=built.normalized_clock_mhz,
                env_fingerprint_id=built.env_fingerprint_id,
                source_file=source_file,
                timer="msprof",
            )
            records[cid] = built
            added += 1
            if built.case.cold_coverage_verified:
                cold_verified_count += 1
            continue
        if existing is None:
            raise CampaignIntegrityError(f"supplemental_msprof_unmatched_case_id:{cid}")
        p50_val, p90_val, p99_val, cv_val, samples_cnt, cap_mode = _extract_msprof_overlay_metrics(
            row, existing,
        )
        if p50_val is None:
            raise CampaignIntegrityError(f"supplemental_msprof_invalid_p50:{cid}:{row.get('p50_us')!r}")
        cold_ok = bool(row.get("cold_coverage_verified", False))
        base_dict = existing.case.to_dict()
        base_dict["p50_us"] = p50_val
        base_dict["p90_us"] = p90_val if p90_val is not None else p50_val
        base_dict["p99_us"] = p99_val if p99_val is not None else base_dict["p90_us"]
        base_dict["cv_pct"] = cv_val
        base_dict["samples_count"] = samples_cnt
        base_dict["capture_mode"] = cap_mode
        base_dict["cold_coverage_verified"] = cold_ok
        base_dict["traced_interval_verified"] = True
        if isinstance(row.get("actual_executed_shape"), Mapping):
            base_dict["actual_executed_shape"] = dict(row["actual_executed_shape"])
        if source_sha256 and len(source_sha256) == SHA256_HEX_LENGTH:
            base_dict["raw_sha256"] = source_sha256
        base_dict["timer"] = "msprof"
        base_dict["supplemental_msprof_source"] = source_file
        if row.get("observed_kernels") is not None:
            base_dict["observed_kernels"] = list(row["observed_kernels"])
        updated_case = CampaignCaseRecord.from_mapping(base_dict)
        records[cid] = BoundCampaignCase(
            case=updated_case,
            canonical_key=existing.canonical_key,
            level=existing.level,
            normalized_clock_mhz=existing.normalized_clock_mhz,
            env_fingerprint_id=str(row.get("env_fingerprint_id") or existing.env_fingerprint_id),
            source_file=source_file,
            timer="msprof",
        )
        overlaid += 1
        if cold_ok:
            cold_verified_count += 1
    return {
        "source_file": source_file,
        "overlaid_count": overlaid,
        "added_count": added,
        "cold_verified_count": cold_verified_count,
    }


def load_campaign_store_crosswalk(store_dir: Path) -> tuple[str, dict[str, str]]:
    """Detect ``campaign_store_v2`` vs ``campaign_store_v3`` and load optional versioned crosswalk."""
    schema_version = STORE_SCHEMA_V3 if "v3" in store_dir.name.lower() else STORE_SCHEMA_V2
    crosswalk: dict[str, str] = {}
    for fname in ("campaign_manifest.json", "manifest.json", "crosswalk.json", "v2_to_v3_crosswalk.json"):
        path = store_dir / fname
        if not path.is_file():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, Mapping):
            continue
        raw_ver = str(doc.get("store_schema") or doc.get("schema_version") or doc.get("store_version") or "").lower()
        if "v3" in raw_ver or raw_ver == "3":
            schema_version = STORE_SCHEMA_V3
        raw_cw = doc.get("crosswalk") or doc.get("v2_to_v3_case_id_map") or (doc if "crosswalk" in fname else None)
        if isinstance(raw_cw, Mapping):
            for k, v in raw_cw.items():
                if isinstance(k, str) and isinstance(v, str) and k and v:
                    crosswalk[k] = v
    return schema_version, crosswalk


def _plan_jsonl_byte_chunks(
    fpath: Path,
    chunk_bytes: int = _STORE_CHUNK_TARGET_BYTES,
) -> list[tuple[int, int]]:
    """Partition ``fpath`` into contiguous newline-aligned ``(start, end)`` byte ranges."""
    try:
        file_size = int(fpath.stat().st_size)
    except TimeoutError:
        raise
    except OSError as exc:
        raise RuntimeError(f"failed_reading_store_file:{fpath}:{exc}") from exc
    if file_size <= 0:
        return []
    step = int(chunk_bytes)
    if step <= 0 or file_size <= step:
        return [(0, file_size)]
    ranges: list[tuple[int, int]] = []
    start = 0
    try:
        with fpath.open("rb") as handle:
            while start < file_size:
                target_end = min(file_size, start + step)
                if target_end >= file_size:
                    ranges.append((start, file_size))
                    break
                handle.seek(target_end)
                tail = handle.readline()
                end = target_end + len(tail)
                ranges.append((start, end))
                start = end
    except TimeoutError:
        raise
    except OSError as exc:
        raise RuntimeError(f"failed_reading_store_file:{fpath}:{exc}") from exc
    return ranges


def _load_store_file_chunk(
    task: tuple[str, Path, int, int],
) -> tuple[dict[str, BoundCampaignCase], Counter[str], int, list[dict[str, Any]], int, int, list[str]]:
    sku_short, fpath, start_byte, end_byte = task
    nom_cache: dict[str, Any] = {}
    qualified: dict[str, BoundCampaignCase] = {}
    status_counts: Counter[str] = Counter()
    unqualified_count = 0
    disqualified_clocks: list[dict[str, Any]] = []
    missing_case_ids = 0
    duplicate_case_ids: list[str] = []
    total_rows = 0
    if end_byte <= start_byte:
        return (
            qualified, status_counts, unqualified_count, disqualified_clocks,
            total_rows, missing_case_ids, duplicate_case_ids,
        )
    try:
        with fpath.open("rb") as handle:
            handle.seek(start_byte)
            pos = start_byte
            while pos < end_byte:
                raw_bytes = handle.readline()
                if not raw_bytes:
                    break
                pos += len(raw_bytes)
                line = raw_bytes.decode("utf-8").strip()
                if not line:
                    continue
                total_rows += 1
                rec = json.loads(line)
                assert_no_predicted_shortcut_keys(rec, context=f"{fpath.name}@{start_byte}:{total_rows}")
                status = str(rec.get("status") or "unknown")
                status_counts[status] += 1
                p50_val = rec.get("p50_us")
                p50_ok = (
                    isinstance(p50_val, (int, float))
                    and not isinstance(p50_val, bool)
                    and math.isfinite(float(p50_val))
                    and float(p50_val) > 0.0
                )
                if status != "ok" or not bool(rec.get("qualified")) or not p50_ok:
                    if status == "ok":
                        unqualified_count += 1
                    continue
                ck_raw = rec.get("canonical_key") if isinstance(rec.get("canonical_key"), Mapping) else {}
                sku_name = str(rec.get("sku") or ck_raw.get("sku") or SKU_SHORT_TO_CANONICAL.get(sku_short, ""))
                if sku_name not in nom_cache:
                    nom_cache[sku_name] = nominal_spec_for_sku(sku_name) if sku_name else None
                nom = nom_cache[sku_name]
                clk_ok, obs_mhz, reason = classify_record_clock(rec, nom)
                if not clk_ok or obs_mhz is None:
                    disqualified_clocks.append({
                        "case_id": str(rec.get("case_id") or ""),
                        "sku": sku_name,
                        "observed_clock_mhz": obs_mhz,
                        "reason": reason,
                    })
                    continue
                if not str(rec.get("case_id") or "").strip():
                    missing_case_ids += 1
                    continue
                qrec = _build_qualified_record(rec, obs_mhz, source_file=fpath.name)
                cid = qrec.case.case_id
                if cid in qualified:
                    duplicate_case_ids.append(cid)
                qualified[cid] = qrec
    except TimeoutError:
        raise
    except OSError as exc:
        raise RuntimeError(f"failed_reading_store_file:{fpath}:{exc}") from exc
    return (
        qualified, status_counts, unqualified_count, disqualified_clocks,
        total_rows, missing_case_ids, duplicate_case_ids,
    )


def _load_single_store_file(
    task: tuple[str, Path],
) -> tuple[dict[str, BoundCampaignCase], Counter[str], int, list[dict[str, Any]], int, int, list[str]]:
    sku_short, fpath = task
    try:
        file_size = int(fpath.stat().st_size)
    except TimeoutError:
        raise
    except OSError as exc:
        raise RuntimeError(f"failed_reading_store_file:{fpath}:{exc}") from exc
    return _load_store_file_chunk((sku_short, fpath, 0, file_size))


def _is_cache_alias_record(rec: BoundCampaignCase) -> bool:
    """Return True when ``rec`` declares a cache hit or explicit cache-alias provenance."""
    case = rec.case
    extra = case.extra_fields
    return bool(
        str(getattr(case, "cache_status", None) or extra.get("cache_status") or "").strip().lower() == "hit"
        or extra.get("cache_alias_source_uid")
        or extra.get("source_acquisition_uid")
    )


def _verify_in_store_cache_aliases(records: Sequence[BoundCampaignCase]) -> None:
    """Verify cache aliases against in-store sources without building the source map when unused."""
    alias_records = [rec for rec in records if _is_cache_alias_record(rec)]
    if not alias_records:
        return
    in_store_sources = {
        rec.case.acquisition_uid: {
            "case_id": rec.case.case_id,
            "canonical_key_digest": rec.case.canonical_key_digest,
            "raw_sha256": rec.case.raw_sha256,
        }
        for rec in records
        if str(getattr(rec.case, "cache_status", None) or rec.case.extra_fields.get("cache_status") or "").strip().lower() != "hit"
    }
    resolve_and_verify_cache_aliases(alias_records, in_store_sources)


def load_campaign_records(
    store_dir: Path,
    skus: Sequence[str],
    nominal_specs: Mapping[str, Any],
    *,
    workers: int = 1,
    fail_on_duplicate_case_id: bool = True,
    sealed_sources: Mapping[str, Mapping[str, Any]] | None = None,
    chunk_bytes: int = _STORE_CHUNK_TARGET_BYTES,
) -> tuple[dict[str, BoundCampaignCase], dict[str, Any]]:
    """Stream campaign_store_v2/v3 JSONLs in parallel newline-aligned chunks with full tallies."""
    _ = nominal_specs
    store_schema_version, crosswalk = load_campaign_store_crosswalk(store_dir)
    chunk_tasks: list[tuple[str, Path, int, int]] = []
    for sku_short in skus:
        sku_dir = store_dir / sku_short
        if not sku_dir.is_dir():
            continue
        for fname in STORE_RESULT_FILES:
            fpath = sku_dir / fname
            if fpath.is_file():
                for start_byte, end_byte in _plan_jsonl_byte_chunks(fpath, chunk_bytes=chunk_bytes):
                    chunk_tasks.append((sku_short, fpath, start_byte, end_byte))

    qualified: dict[str, BoundCampaignCase] = {}
    status_counts: Counter[str] = Counter()
    unqualified_count = 0
    disqualified_clocks: list[dict[str, Any]] = []
    missing_case_ids = 0
    duplicate_case_ids: list[str] = []
    total_rows = 0

    eff_workers = max(1, min(int(workers), len(chunk_tasks) or 1))
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        if eff_workers == 1 or len(chunk_tasks) <= 1:
            results = [_load_store_file_chunk(task) for task in chunk_tasks]
        else:
            with ProcessPoolExecutor(max_workers=eff_workers) as pool:
                results = list(pool.map(_load_store_file_chunk, chunk_tasks))

        for sub_q, sub_status, sub_unq, sub_clk, sub_total, sub_miss, sub_dups in results:
            for cid, qrec in sub_q.items():
                if cid in qualified:
                    duplicate_case_ids.append(cid)
                qualified[cid] = qrec
            status_counts.update(sub_status)
            unqualified_count += sub_unq
            disqualified_clocks.extend(sub_clk)
            total_rows += sub_total
            missing_case_ids += sub_miss
            duplicate_case_ids.extend(sub_dups)

        if fail_on_duplicate_case_id and duplicate_case_ids:
            raise CampaignIntegrityError(
                f"duplicate_case_id:{duplicate_case_ids[0]}:count={len(duplicate_case_ids)}"
            )

        q_values = list(qualified.values())
        if sealed_sources is not None:
            resolve_and_verify_cache_aliases(q_values, sealed_sources)
        else:
            _verify_in_store_cache_aliases(q_values)

        deferred = load_deferred_accounting(store_dir, skus)
    finally:
        if gc_was_enabled:
            gc.enable()
    non_ok_total = sum(cnt for st, cnt in status_counts.items() if st != "ok")
    conserved_total = non_ok_total + unqualified_count + len(disqualified_clocks) + missing_case_ids + len(qualified) + len(duplicate_case_ids)
    accounting = {
        "store_schema_version": store_schema_version,
        "crosswalk_count": len(crosswalk),
        "total_live_records": total_rows,
        "by_status": dict(sorted(status_counts.items())),
        "unqualified_ok_count": unqualified_count,
        "env_disqualified_clock_count": len(disqualified_clocks),
        "env_disqualified_clock_samples": disqualified_clocks[:TOP_REPORT_FAILURES],
        "missing_case_id_count": missing_case_ids,
        "duplicate_case_id_count": len(duplicate_case_ids),
        "duplicate_case_id_samples": duplicate_case_ids[:TOP_REPORT_FAILURES],
        "qualified_clock_valid_count": len(qualified),
        "raw_store_conservation": {
            "total_live_records": total_rows,
            "accounted_records": conserved_total,
            "conserved": conserved_total == total_rows,
            "non_ok_count": non_ok_total,
            "unqualified_ok_count": unqualified_count,
            "env_disqualified_clock_count": len(disqualified_clocks),
            "missing_case_id_count": missing_case_ids,
            "duplicate_case_id_count": len(duplicate_case_ids),
            "qualified_clock_valid_count": len(qualified),
        },
        "deferred": deferred,
    }
    return qualified, accounting


def load_cells_catalog(gold_dir: Path, skus: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Load cell definitions from ``reverse_index/{a3,a5}_cells_catalog*.jsonl.gz``."""
    rev_dir = gold_dir / "reverse_index"
    if not rev_dir.is_dir():
        rev_dir = gold_dir
    cells: dict[str, dict[str, Any]] = {}
    for sku_short in skus:
        for path in sorted(rev_dir.glob(f"{sku_short}_cells_catalog*.jsonl.gz")):
            try:
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    for line in handle:
                        raw = line.strip()
                        if not raw:
                            continue
                        doc = json.loads(raw)
                        cid = str(doc.get("cell_id") or "")
                        if cid:
                            cells[cid] = doc
            except TimeoutError:
                raise
            except OSError as exc:
                raise RuntimeError(f"failed_reading_cells_catalog:{path}:{exc}") from exc
    return cells


def _parse_reverse_index_ref(
    doc: Mapping[str, Any], *, default_sku: str = "",
) -> BoundReverseIndexRef:
    """Parse one reverse-index JSON row into canonical ``ReverseIndexEntry`` + labels."""
    raw_layer = doc.get("native_layer")
    native_layer_explicit = raw_layer is not None
    eff_layer = int(raw_layer) if native_layer_explicit else 0
    stage = str(doc.get("stage") or doc.get("phase") or "decode").strip() or "decode"
    sku = str(doc.get("sku") or default_sku)
    entry = ReverseIndexEntry.from_mapping({
        **doc,
        "stage": stage,
        "native_layer": eff_layer,
        "sku": sku,
    })
    return BoundReverseIndexRef(
        entry=entry,
        case_id=str(doc.get("case_id") or ""),
        level=str(doc.get("level") or "L1"),
        block_stage=str(doc.get("block_stage") or ""),
        bench_builder=str(doc.get("bench_builder") or ""),
        motif=str(doc.get("motif") or ""),
        native_layer_explicit=native_layer_explicit,
    )


def _load_single_reverse_index(
    task: tuple[str, Path, set[str]],
) -> tuple[dict[str, list[BoundReverseIndexRef]], dict[str, set[str]], dict[str, list[BoundReverseIndexRef]]]:
    sku_short, rpath, target_case_ids = task
    case_to_refs: dict[str, list[BoundReverseIndexRef]] = defaultdict(list)
    cell_to_cases: dict[str, set[str]] = defaultdict(set)
    cell_l1_refs: dict[str, list[BoundReverseIndexRef]] = defaultdict(list)
    seen_case_occ: set[tuple[str, tuple[Any, ...]]] = set()
    seen_l1_occ: set[tuple[Any, ...]] = set()
    target_bytes = {cid.encode("utf-8") for cid in target_case_ids}
    prefix_len = len(_CASE_ID_JSON_PREFIX)
    default_sku = SKU_SHORT_TO_CANONICAL.get(sku_short, "")
    try:
        with gzip.open(rpath, "rb") as handle:
            for raw_bytes in handle:
                raw = raw_bytes.strip()
                if not raw:
                    continue
                pos = raw.find(_CASE_ID_JSON_PREFIX)
                if pos >= 0:
                    start = pos + prefix_len
                    end = raw.find(_QUOTE_BYTE, start)
                    if end > start and raw[start:end] not in target_bytes:
                        continue
                doc = json.loads(raw)
                case_id = str(doc.get("case_id") or "")
                cell_id = str(doc.get("cell_id") or "")
                if not case_id or not cell_id or case_id not in target_case_ids:
                    continue
                ref = _parse_reverse_index_ref(doc, default_sku=default_sku)
                occ_key = ref.occurrence_key()
                case_occ_key = (case_id, occ_key)
                if case_occ_key not in seen_case_occ:
                    seen_case_occ.add(case_occ_key)
                    case_to_refs[case_id].append(ref)
                    cell_to_cases[cell_id].add(case_id)
                if ref.level == "L1" and occ_key not in seen_l1_occ:
                    seen_l1_occ.add(occ_key)
                    cell_l1_refs[cell_id].append(ref)
    except TimeoutError:
        raise
    except OSError as exc:
        raise RuntimeError(f"failed_reading_reverse_index:{rpath}:{exc}") from exc
    return dict(case_to_refs), dict(cell_to_cases), dict(cell_l1_refs)


def load_reverse_index(
    deliverables_dir: Path,
    skus: Sequence[str],
    target_case_ids: set[str],
    *,
    workers: int = 1,
) -> tuple[dict[str, list[BoundReverseIndexRef]], dict[str, set[str]], dict[str, list[BoundReverseIndexRef]]]:
    """Stream reverse_index gzip JSONLs for target cases and per-cell L1 occurrences."""
    tasks = [
        (sku_short, deliverables_dir / f"reverse_index_{sku_short}.jsonl.gz", target_case_ids)
        for sku_short in skus
        if (deliverables_dir / f"reverse_index_{sku_short}.jsonl.gz").is_file()
    ]
    eff_workers = max(1, min(int(workers), len(tasks) or 1))
    if eff_workers == 1 or len(tasks) <= 1:
        parts = [_load_single_reverse_index(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            parts = list(pool.map(_load_single_reverse_index, tasks))

    case_to_refs: dict[str, list[BoundReverseIndexRef]] = defaultdict(list)
    cell_to_cases: dict[str, set[str]] = defaultdict(set)
    cell_l1_refs: dict[str, list[BoundReverseIndexRef]] = defaultdict(list)
    seen_case_occ: set[tuple[str, tuple[Any, ...]]] = set()
    seen_l1_occ: set[tuple[Any, ...]] = set()
    for sub_c2r, sub_cell2c, sub_l1 in parts:
        for cid, refs in sub_c2r.items():
            for ref in refs:
                ckey = (cid, ref.occurrence_key())
                if ckey not in seen_case_occ:
                    seen_case_occ.add(ckey)
                    case_to_refs[cid].append(ref)
        for cell_id, cset in sub_cell2c.items():
            cell_to_cases[cell_id].update(cset)
        for cell_id, refs in sub_l1.items():
            for ref in refs:
                okey = ref.occurrence_key()
                if okey not in seen_l1_occ:
                    seen_l1_occ.add(okey)
                    cell_l1_refs[cell_id].append(ref)
    return case_to_refs, cell_to_cases, cell_l1_refs


def _load_single_cell_l1_refs(
    task: tuple[str, Path, set[str]],
) -> dict[str, list[BoundReverseIndexRef]]:
    sku_short, rpath, target_cell_ids = task
    cell_l1_refs: dict[str, list[BoundReverseIndexRef]] = defaultdict(list)
    seen_l1_occ: set[tuple[Any, ...]] = set()
    target_bytes = {cid.encode("utf-8") for cid in target_cell_ids}
    prefix_len = len(_CELL_ID_JSON_PREFIX)
    default_sku = SKU_SHORT_TO_CANONICAL.get(sku_short, "")
    try:
        with gzip.open(rpath, "rb") as handle:
            for raw_bytes in handle:
                raw = raw_bytes.strip()
                if not raw or _LEVEL_L1_JSON_TOKEN not in raw:
                    continue
                pos = raw.find(_CELL_ID_JSON_PREFIX)
                if pos >= 0:
                    start = pos + prefix_len
                    end = raw.find(_QUOTE_BYTE, start)
                    if end > start and raw[start:end] not in target_bytes:
                        continue
                doc = json.loads(raw)
                cell_id = str(doc.get("cell_id") or "")
                level = str(doc.get("level") or "L1")
                if level != "L1" or not cell_id or cell_id not in target_cell_ids:
                    continue
                ref = _parse_reverse_index_ref(doc, default_sku=default_sku)
                occ_key = ref.occurrence_key()
                if occ_key in seen_l1_occ:
                    continue
                seen_l1_occ.add(occ_key)
                cell_l1_refs[cell_id].append(ref)
    except TimeoutError:
        raise
    except OSError as exc:
        raise RuntimeError(f"failed_reading_reverse_index:{rpath}:{exc}") from exc
    return dict(cell_l1_refs)


def load_cell_l1_refs_for_cells(
    deliverables_dir: Path,
    skus: Sequence[str],
    target_cell_ids: set[str],
    *,
    workers: int = 1,
) -> dict[str, list[BoundReverseIndexRef]]:
    """Load complete constituent L1 ``BoundReverseIndexRef`` lists for selected L2 cells."""
    if not target_cell_ids:
        return {}
    tasks = [
        (sku_short, deliverables_dir / f"reverse_index_{sku_short}.jsonl.gz", target_cell_ids)
        for sku_short in skus
        if (deliverables_dir / f"reverse_index_{sku_short}.jsonl.gz").is_file()
    ]
    eff_workers = max(1, min(int(workers), len(tasks) or 1))
    if eff_workers == 1 or len(tasks) <= 1:
        parts = [_load_single_cell_l1_refs(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            parts = list(pool.map(_load_single_cell_l1_refs, tasks))
    merged: dict[str, list[BoundReverseIndexRef]] = defaultdict(list)
    seen_occ: set[tuple[Any, ...]] = set()
    for sub in parts:
        for cell_id, refs in sub.items():
            for ref in refs:
                occ_key = ref.occurrence_key()
                if occ_key not in seen_occ:
                    seen_occ.add(occ_key)
                    merged[cell_id].append(ref)
    return dict(merged)


def _cell_cover_cost(cell_meta: Mapping[str, Any]) -> float:
    """Estimate relative replay cost so set-cover prefers fast, eligible cells."""
    if bool(cell_meta.get("recover_ssm")) and int(cell_meta.get("mtp_tokens") or 0) > 0:
        return CELL_INELIGIBLE_PENALTY
    parallel = parse_arm(str(cell_meta.get("base_arm_id") or "tp1")).parallel
    cost = float(max(1, parallel.dp * parallel.pp * parallel.dcp))
    if bool(cell_meta.get("full_layers_eval", False)):
        cost *= CELL_FULL_LAYERS_COST_MULT
    if str(cell_meta.get("phase") or "decode") == "prefill":
        cost *= CELL_PREFILL_COST_MULT
    return cost


def greedy_set_cover(
    case_to_cells: Mapping[str, Sequence[str]],
    cell_to_cases: Mapping[str, set[str]],
    all_case_ids: Iterable[str],
    *,
    max_cells: int | None = None,
    cell_costs: Mapping[str, float] | None = None,
) -> tuple[list[str], dict[str, list[str]], list[str], list[str]]:
    """Deterministically pick cells covering mapped cases; return unmapped and capped residual separately."""
    all_ids = sorted(set(all_case_ids))
    mapped = {cid for cid in all_ids if case_to_cells.get(cid)}
    unmapped = [cid for cid in all_ids if cid not in mapped]
    uncovered = set(mapped)
    selected_cells: list[str] = []
    assignments: dict[str, list[str]] = {}
    remaining_by_cell: dict[str, set[str]] = {
        cell_id: (cases & uncovered)
        for cell_id, cases in cell_to_cases.items()
        if cases & uncovered
    }
    def _heap_key(cid: str, count: int) -> tuple[float, int, str]:
        if cell_costs is not None:
            return (float(cell_costs.get(cid, 1.0)) / float(count), -count, cid)
        return (float(-count), -count, cid)

    heap: list[tuple[float, int, str]] = [
        _heap_key(cid, len(cases)) for cid, cases in remaining_by_cell.items()
    ]
    heapq.heapify(heap)
    while uncovered and heap:
        if max_cells is not None and len(selected_cells) >= max_cells:
            break
        _score, neg_count, best_cell = heapq.heappop(heap)
        cur_cases = remaining_by_cell.get(best_cell)
        if not cur_cases:
            continue
        if -neg_count != len(cur_cases):
            heapq.heappush(heap, _heap_key(best_cell, len(cur_cases)))
            continue
        covered_now = sorted(remaining_by_cell.pop(best_cell))
        selected_cells.append(best_cell)
        assignments[best_cell] = covered_now
        newly_covered = set(covered_now)
        uncovered -= newly_covered
        touched: set[str] = set()
        for cid in newly_covered:
            touched.update(case_to_cells.get(cid, ()))
        for cell_id in touched:
            if cell_id in remaining_by_cell:
                remaining_by_cell[cell_id] -= newly_covered
                if not remaining_by_cell[cell_id]:
                    del remaining_by_cell[cell_id]
    unexecuted = sorted(uncovered)
    return selected_cells, assignments, unmapped, unexecuted


def select_stratified_case_ids(
    records: Mapping[str, BoundCampaignCase],
    *,
    max_points_per_slice: int,
) -> set[str]:
    """Select deterministic stratified cases covering every slice and regime."""
    slices: dict[tuple[str, str, str, str, str], list[tuple[int, str, str]]] = defaultdict(list)
    for case_id, rec in records.items():
        ck = rec.canonical_key
        shape = _case_shape(rec)
        prim_x, _, _ = _extract_record_primary_x(rec, "", shape)
        skey = (ck.sku, rec.level, ck.kind, ck.bench_builder, ck.upstream_abi)
        slices[skey].append((prim_x, rec.case.capture_mode, case_id))
    chosen: set[str] = set()
    cap = max(1, int(max_points_per_slice))
    for _skey, entries in sorted(slices.items()):
        entries.sort()
        if len(entries) <= cap:
            chosen.update(cid for _, _, cid in entries)
            continue
        picked: list[str] = []
        picked_set: set[str] = set()
        # Prioritize off-grid cliff points + both capture modes first
        cliffs = [cid for x_val, _, cid in entries if is_off_grid_tile_cliff(x_val)]
        for cid in cliffs[: max(1, cap // STRATIFIED_CLIFF_SHARE_DIVISOR)]:
            if cid not in picked_set:
                picked.append(cid)
                picked_set.add(cid)
        for mode in ("eager", "aclgraph"):
            mode_entries = [cid for _, cm, cid in entries if cm.lower() == mode]
            if mode_entries and len(picked) < cap:
                for idx in (0, len(mode_entries) // 2, len(mode_entries) - 1):
                    cid = mode_entries[idx]
                    if cid not in picked_set and len(picked) < cap:
                        picked.append(cid)
                        picked_set.add(cid)
        # Fill remaining quota evenly across quantile indices (Small / M-Knee / Large)
        remaining = cap - len(picked)
        if remaining > 0:
            total = len(entries)
            for step in range(remaining):
                pos = int(round(step * (total - 1) / max(1, remaining - 1))) if remaining > 1 else total // 2
                cid = entries[min(total - 1, max(0, pos))][2]
                if cid not in picked_set:
                    picked.append(cid)
                    picked_set.add(cid)
        chosen.update(picked)
    # Retain all sealed supplemental msprof points deterministically (candidate-independent).
    for case_id, rec in records.items():
        if rec.timer == "msprof" or bool(rec.case.extra_fields.get("supplemental_msprof_source")):
            chosen.add(case_id)
    return chosen


# ---------------------------------------------------------------------------
# Live mindie_sim Cell & Fabric Re-Evaluation Engine
# ---------------------------------------------------------------------------
def _model_is_win_mla(model_id: str) -> bool:
    from mindie_agent.sim.compose import _resolve_model_spec

    spec = _resolve_model_spec(model_id)
    if bool(getattr(spec, "mla", False)):
        return True
    attn = str(getattr(spec, "attention", "") or "").lower()
    if attn in _WIN_MLA_ATTN_KINDS:
        return True
    for lp in getattr(spec, "layer_plans", None) or ():
        if int(getattr(lp, "kv_lora_rank", 0) or 0) > 0 or int(getattr(lp, "window", 0) or 0) > 0:
            return True
    return False


def archetype_layers(
    model_id: str,
    pp: int,
    full_layers_eval: bool,
    *,
    min_required_layer: int = 0,
) -> int | None:
    """Return min layer prefix ``<= 8`` covering early archetypes (aligned to ``pp``)."""
    if full_layers_eval:
        return None
    from mindie_agent.sim.compose import _resolve_model_spec

    spec = _resolve_model_spec(model_id)
    total = int(getattr(spec, "layers", 0) or 0)
    if total <= ARCHETYPE_MAX_LAYERS:
        return None
    if min_required_layer >= ARCHETYPE_MAX_LAYERS:
        return None
    layer_plans = getattr(spec, "layer_plans", None) or ()
    early = layer_plans[: min(len(layer_plans), ARCHETYPE_MAX_LAYERS)]
    if not early:
        needed = max(1, pp, min_required_layer + 1)
    else:
        sigs = [
            (
                getattr(lp, "attention", ""),
                getattr(lp, "ffn", ""),
                bool(getattr(lp, "indexer", False)),
                int(getattr(lp, "window", 0) or 0),
                getattr(lp, "mla_variant", ""),
                bool(getattr(lp, "engram", False)),
                bool(getattr(lp, "hyper_connections", False)),
                int(getattr(lp, "compress_ratio", 0) or 0),
            )
            for lp in early
        ]
        target_sigs = set(sigs)
        seen: set[tuple[Any, ...]] = set()
        needed = 1
        for idx, sig in enumerate(sigs, 1):
            seen.add(sig)
            if seen == target_sigs:
                needed = idx
                break
        needed = max(needed, min_required_layer + 1)
    eff_pp = max(1, int(pp))
    aligned = ((max(needed, eff_pp) + eff_pp - 1) // eff_pp) * eff_pp
    if aligned > ARCHETYPE_MAX_LAYERS or aligned >= total:
        return None
    return aligned


def _infer_block_stage(row: Any) -> str:
    row_scope = str(getattr(row, "model_scope", "") or "").strip().lower()
    if row_scope == "draft":
        return "speculative_draft_block"
    spec = _row_op_spec(row)
    meta = _extract_metadata_dict(spec)
    sblock = str(meta.get("structure_block") or "").lower()
    if sblock in {"speculative_draft", "speculative_draft_block", "draft", "mtp", "dspark"}:
        return "speculative_draft_block"
    if sblock in {"embedding", "logits", "lm_head", "embed_logits"}:
        return "embed_logits_block"
    if sblock in {"attention", "linear_attention", "mla", "gdn", "kda"}:
        return "attention_block"
    if sblock in {"ffn", "mlp", "moe", "moe_ffn"}:
        return "moe_ffn_block"
    sub = f"{getattr(row, 'op_id', '')} {getattr(row, 'submodule', '')}".lower()
    for token, stage_name in _SUBMODULE_STAGE_HINTS:
        if token in sub:
            return stage_name
    return "attention_block"


def _index_ops_by_id(bundle_ops: Sequence[Any]) -> dict[str, list[Any]]:
    """Index ALL live occurrences by ``op_id`` without collapsing replicas or ranks."""
    indexed: dict[str, list[Any]] = defaultdict(list)
    for row in bundle_ops:
        oid = str(getattr(row, "op_id", "") or "")
        if oid:
            indexed[oid].append(row)
    return indexed


def _row_occ_key(row: Any) -> Any:
    """Return canonical ``OpOccurrence`` when present, else unique row identity."""
    occ = getattr(row, "occurrence", None)
    if occ is not None:
        return occ
    return (str(getattr(row, "op_id", "") or ""), id(row))


def _row_matches_rank(row: Any, target_rank: int) -> bool:
    """Return True when ``row`` executes on ``target_rank`` (exact ``occ.rank`` or ``rank_group``)."""
    occ = getattr(row, "occurrence", None)
    if occ is None or occ.rank is None:
        return True
    if int(occ.rank) == int(target_rank):
        return True
    rank_group = getattr(row, "rank_group", None)
    return bool(rank_group and int(target_rank) in rank_group)


def _row_matches_ref_coordinates(row: Any, ref: BoundReverseIndexRef) -> bool:
    """Verify live ``row`` matches ``ReverseIndexEntry`` scope, layer, replica, and rank."""
    entry = ref.entry
    row_scope = getattr(row, "model_scope", None)
    if entry.scope and row_scope is not None and row_scope != entry.scope:
        return False
    row_layer = getattr(row, "layer", None)
    if ref.native_layer_explicit and row_layer is not None and row_layer != entry.native_layer:
        return False
    occ = getattr(row, "occurrence", None)
    if occ is not None:
        if int(occ.replica) != int(entry.replica):
            return False
        if entry.rank.present and not _row_matches_rank(row, entry.rank.value):
            return False
    return True


def _is_fused_lightning_indexer_row(cand: object) -> bool:
    if str(getattr(cand, "family", "") or "").strip().lower() != "indexer":
        return False
    meta = _extract_metadata_dict(_row_op_spec(cand))
    fused = meta.get("fused_members")
    has_fused_member = (
        isinstance(fused, Sequence)
        and not isinstance(fused, (str, bytes))
        and ("index_scores" in fused or "index_topk" in fused)
    )
    native_kind = str(meta.get("native_kind") or "").strip().lower()
    impl_lo = str(getattr(cand, "implementation", "") or "").strip().lower()
    return has_fused_member or "aclnnlightningindexer" in native_kind or "aclnnlightningindexer" in impl_lo


def _candidates_for_op_id(ops_by_id: Mapping[str, Any], op_id: str) -> list[Any]:
    raw = ops_by_id.get(op_id)
    if raw is None:
        return []
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return list(raw)
    return [raw]


def _extract_layer_from_op_id(op_id: str) -> int | None:
    """Extract numeric layer index from canonical ``s<stage>.l<layer>.*`` op_id when present."""
    match = _OP_ID_LAYER_RE.search(str(op_id or ""))
    return int(match.group(1)) if match is not None else None


def _recurrent_op_id_aliases(op_id: str) -> tuple[str, ...]:
    """Return canonical live op_id aliases for recurrent KDA/GDN micro-op suffixes."""
    for suffix, replacements in _RECURRENT_ALIAS_SUFFIX_MAP.items():
        if op_id.endswith(suffix):
            prefix = op_id[: -len(suffix)]
            return tuple(f"{prefix}{rep}" for rep in replacements)
    numbered = _RECURRENT_NUMBERED_SUFFIX_RE.search(op_id)
    if numbered is not None:
        base_suffix = f".{numbered.group(1)}"
        prefix = op_id[: numbered.start()]
        out: list[str] = []
        for rep in (base_suffix, *_RECURRENT_ALIAS_SUFFIX_MAP.get(base_suffix, ())):
            cand = f"{prefix}{rep}"
            if cand != op_id and cand not in out:
                out.append(cand)
        return tuple(out)
    return ()


def _resolve_l1_op_row(
    ref: BoundReverseIndexRef, ops_by_id: Mapping[str, Any],
) -> Any | None:
    """Resolve an L1 ``BoundReverseIndexRef`` uniquely via ``OpOccurrence`` coordinates."""
    op_id = ref.entry.op_id
    cands = _candidates_for_op_id(ops_by_id, op_id)
    if not cands and op_id.endswith(_INDEX_SCORES_OP_SUFFIX):
        prefix = op_id[: -len(_INDEX_SCORES_OP_SUFFIX)]
        cands = [
            cand for cand in _candidates_for_op_id(ops_by_id, f"{prefix}{_INDEX_LIGHTNING_OP_SUFFIX}")
            if _is_fused_lightning_indexer_row(cand)
        ]
    if not cands and op_id.endswith(_INDEX_TOPK_OP_SUFFIX):
        prefix = op_id[: -len(_INDEX_TOPK_OP_SUFFIX)]
        cands = [
            cand for cand in _candidates_for_op_id(ops_by_id, f"{prefix}{_INDEX_LIGHTNING_OP_SUFFIX}")
            if _is_fused_lightning_indexer_row(cand)
        ]
        if not cands and prefix.startswith("draft"):
            # Fallback to target-layer fused lightning indexer when draft layer omits separate topk.
            dot_idx = prefix.find(".")
            if dot_idx > 0:
                target_prefix = prefix[dot_idx + 1 :]
                cands = [
                    cand for cand in _candidates_for_op_id(ops_by_id, f"{target_prefix}{_INDEX_LIGHTNING_OP_SUFFIX}")
                    if _is_fused_lightning_indexer_row(cand)
                ]
    if not cands and (op_id == _SELECT_HIDDEN_OP_ID or op_id.endswith(f".{_SELECT_HIDDEN_OP_ID}")):
        alias_list = (
            _SELECT_HIDDEN_ALIASES
            if op_id == _SELECT_HIDDEN_OP_ID
            else (_SELECT_HIDDEN_OP_ID, *_SELECT_HIDDEN_ALIASES)
        )
        for alias_oid in alias_list:
            cands = _candidates_for_op_id(ops_by_id, alias_oid)
            if cands:
                break
    if not cands:
        for alias_oid in _recurrent_op_id_aliases(op_id):
            cands = _candidates_for_op_id(ops_by_id, alias_oid)
            if cands:
                break
    matches = [row for row in cands if _row_matches_ref_coordinates(row, ref)]
    if len(matches) == 1:
        return matches[0]
    if not matches and cands:
        # Allow unique non-collective PP-stage placement match (stage > 0 with local rank=0 bench)
        # or draft->target fused index_topk alias when scope/layer/replica match uniquely.
        is_draft_topk = op_id.endswith(_INDEX_TOPK_OP_SUFFIX) and op_id.startswith("draft")
        relaxed = [
            row for row in cands
            if (
                (not ref.entry.scope or getattr(row, "model_scope", None) in {None, ref.entry.scope} or is_draft_topk)
                and (not ref.native_layer_explicit or getattr(row, "layer", None) in {None, ref.entry.native_layer})
                and (
                    getattr(row, "occurrence", None) is None
                    or int(row.occurrence.replica) == int(ref.entry.replica)
                )
                and (
                    is_draft_topk
                    or (
                        ref.entry.rank.value_or(None) in {None, 0}
                        and getattr(row, "occurrence", None) is not None
                        and int(getattr(row.occurrence, "stage", 0) or 0) > 0
                    )
                )
                and float(getattr(row, "link_bytes", 0.0) or 0.0) <= 0.0
                and not is_collective_or_mc2("", "", str(getattr(row, "family", "") or ""))
            )
        ]
        if len(relaxed) == 1:
            return relaxed[0]
    return None


def _l2_row_matches_context(
    row: Any,
    ref: BoundReverseIndexRef,
    *,
    is_joint: bool,
    capture_mode: str,
    participating_ranks: Sequence[int] = (),
    enforce_block_stage: bool = True,
    enforce_layer: bool = True,
) -> bool:
    """Verify one candidate occurrence matches scope, layer, replica, rank, block stage, and capture mode."""
    entry = ref.entry
    row_layer = getattr(row, "layer", None)
    if enforce_layer and ref.native_layer_explicit:
        if ref.block_stage == "embed_logits_block":
            if row_layer is not None and row_layer != entry.native_layer:
                return False
        elif row_layer != entry.native_layer:
            return False
    if entry.scope and getattr(row, "model_scope", "target") != entry.scope:
        return False
    occ = getattr(row, "occurrence", None)
    if occ is not None:
        if int(occ.replica) != int(entry.replica):
            return False
        if entry.rank.present and not _row_matches_rank(row, entry.rank.value):
            return False
        if (participating_ranks and occ.rank is not None
                and not any(_row_matches_rank(row, int(rk)) for rk in participating_ranks)):
            return False
    if enforce_block_stage and ref.block_stage and _infer_block_stage(row) != ref.block_stage:
        return False
    row_is_coll = (
        float(getattr(row, "link_bytes", 0.0) or 0.0) > 0.0
        or is_collective_or_mc2("", "", str(getattr(row, "family", "") or ""))
    )
    if not is_joint and row_is_coll:
        return False
    cap_lo = capture_mode.strip().lower()
    if cap_lo:
        meta = _extract_metadata_dict(_row_op_spec(row))
        row_cap = str(meta.get("graph_capture_mode") or "").strip().lower()
        if row_cap:
            if cap_lo == "eager" and row_cap not in {"none", "eager"}:
                return False
            if cap_lo == "aclgraph" and row_cap in {"none", "eager"}:
                return False
    return True


def _l2_node_compatible_families(builder_lo: str, block_stage: str) -> frozenset[str]:
    fams = set(BUILDER_TO_CANONICAL_FAMILY_MAP.get(builder_lo, ()))
    fams.update(_FALLBACK_BUILDER_TO_CANONICAL_FAMILY_MAP.get(builder_lo, ()))
    if builder_lo == "grouped_matmul":
        fams.discard("gemm")
    if builder_lo in {"all_to_all_v", "alltoallv", "hcclalltoallv"}:
        fams.update({"alltoall", "all_to_all", "moe_transport", "collective"})
    if not fams and builder_lo:
        fams.add(builder_lo)
    if block_stage == "embed_logits_block" and builder_lo in DENSE_GEMM_BUILDERS:
        fams.add("logits")
    return frozenset(fams)


def _l2_node_matches_explicit_coords(node_doc: Mapping[str, Any], row: Any) -> bool:
    """Verify optional per-node replica, rank, layer, and scope constraints."""
    occ = getattr(row, "occurrence", None)
    node_rep = _safe_int(node_doc.get("replica"))
    if node_rep is not None and occ is not None and int(occ.replica) != node_rep:
        return False
    node_rank = _safe_int(node_doc.get("rank"))
    if node_rank is not None and not _row_matches_rank(row, node_rank):
        return False
    node_layer = _safe_int(node_doc.get("layer"))
    if node_layer is not None:
        row_layer = getattr(row, "layer", None)
        if row_layer is not None and int(row_layer) != node_layer:
            return False
    node_scope = str(node_doc.get("scope") or "").strip()
    return not (node_scope and getattr(row, "model_scope", "target") != node_scope)


def _l2_explicit_op_id_matches(explicit_oid: str, row_oid: str) -> bool:
    if row_oid == explicit_oid:
        return True
    return row_oid in _recurrent_op_id_aliases(explicit_oid)


def _l2_shape_match_score(
    builder_lo: str,
    node_abi: str,
    node_shape: Mapping[str, Any],
    row_fam: str,
    row_oid: str,
    spec: Any,
    local_shape: tuple[int, ...],
) -> int | None:
    """Validate L2 node->row shape, matrix_groups/e, and head compatibility; None rejects."""
    if not (node_shape and local_shape):
        return 0
    if builder_lo in DENSE_GEMM_SHAPE_BUILDERS and len(local_shape) == SHAPE_RANK_3D:
        rec_m = _safe_int(node_shape.get("m"))
        rec_n = _safe_int(node_shape.get("n"))
        rec_k = _safe_int(node_shape.get("k"))
        if rec_m is not None and local_shape[0] > 0 and rec_m != local_shape[0]:
            return None
        if rec_n is not None and local_shape[1] > 0 and rec_n != local_shape[1]:
            return None
        if rec_k is not None and local_shape[2] > 0 and rec_k != local_shape[2]:
            return None
        return 2
    if builder_lo == "grouped_matmul" and len(local_shape) >= SHAPE_RANK_3D:
        rec_e = (
            _safe_int(node_shape.get("e"))
            or _safe_int(node_shape.get("matrix_groups"))
            or _safe_int(node_shape.get("experts"))
            or _safe_int(node_shape.get("num_experts"))
        )
        rec_m = _safe_int(node_shape.get("m")) or _safe_int(node_shape.get("tokens"))
        rec_n = _safe_int(node_shape.get("n"))
        rec_k = _safe_int(node_shape.get("k"))
        row_meta = _extract_metadata_dict(spec)
        live_groups = (
            _safe_int(row_meta.get("matrix_groups"))
            or _safe_int(row_meta.get("num_experts"))
            or _safe_int(row_meta.get("experts"))
            or (local_shape[0] if len(local_shape) >= _SHAPE_RANK_4D else None)
        )
        oid_lo_gm = row_oid.lower()
        is_dense_e1 = (
            live_groups == _DENSE_E1_GROUPS
            or row_fam in DENSE_GEMM_FAMILIES
            or ".shared." in oid_lo_gm
            or "shared_expert" in oid_lo_gm
        )
        if (rec_e is not None and rec_e > _DENSE_E1_GROUPS
                and (is_dense_e1 or (live_groups is not None and live_groups != rec_e))):
            return None
        if "mega_moe" in node_abi and rec_k == 1:
            if rec_n is not None and rec_n not in {local_shape[-2], local_shape[-1]}:
                return None
            return 1
        live_m = local_shape[-SHAPE_RANK_3D]
        if rec_m is not None and live_m > 0 and rec_m != live_m:
            return None
        if rec_n is not None and local_shape[-2] > 0 and rec_n != local_shape[-2]:
            return None
        if rec_k is not None and local_shape[-1] > 0 and rec_k != local_shape[-1]:
            return None
        return 2
    if (
        (builder_lo in NORM_HEAD_CHECK_BUILDERS or builder_lo in ROTARY_HEAD_CHECK_BUILDERS)
        and len(local_shape) == SHAPE_RANK_3D
    ):
        rec_heads = _safe_int(node_shape.get("heads"))
        if rec_heads is not None and local_shape[1] > 0 and rec_heads != local_shape[1]:
            return None
        rec_w = _safe_int(node_shape.get("width"))
        if rec_w is not None and local_shape[2] > 0 and rec_w != local_shape[2]:
            return None
        return 2
    rec_w = _safe_int(node_shape.get("width"))
    rec_t = _safe_int(node_shape.get("tokens"))
    prod_lsh = math.prod(x for x in local_shape if x > 0)
    if rec_t is not None and rec_w is not None and rec_t > 0 and rec_w > 0:
        if len(local_shape) >= SHAPE_RANK_2D and local_shape[-2] == rec_t and local_shape[-1] == rec_w:
            return 2
        if prod_lsh == rec_t * rec_w:
            return 2
        if local_shape[-1] == rec_w:
            return 1
        return 0
    return 1 if (rec_w is not None and local_shape[-1] == rec_w) else 0


def _l2_candidate_match_score(
    node_doc: Mapping[str, Any],
    row: Any,
    block_stage: str,
) -> tuple[int, int, int, int] | None:
    """Score strict node->occurrence compatibility on op_id, coords, kind, family, ABI, and shape."""
    if not _l2_node_matches_explicit_coords(node_doc, row):
        return None
    explicit_oid = str(node_doc.get("op_id") or "").strip()
    row_oid = str(getattr(row, "op_id", "") or "").strip()
    if explicit_oid and not _l2_explicit_op_id_matches(explicit_oid, row_oid):
        return None

    node_kind = str(node_doc.get("kind") or "").strip().lower()
    row_fam = str(getattr(row, "family", "") or "").strip().lower()
    row_is_coll = (
        float(getattr(row, "link_bytes", 0.0) or 0.0) > 0.0
        or is_collective_or_mc2("", "", row_fam)
    )
    if node_kind == "collective" and not row_is_coll:
        return None
    if node_kind == "operator" and row_is_coll:
        return None

    builder_lo = str(node_doc.get("builder") or "").strip().lower()
    exact_fam = True
    if not explicit_oid:
        if not builder_lo:
            return None
        compat_fams = _l2_node_compatible_families(builder_lo, block_stage)
        oid_lo = row_oid.lower()
        exact_fam = row_fam in compat_fams
        oid_match_fams = (
            tuple(f for f in compat_fams if f != "moe")
            if builder_lo == "grouped_matmul"
            else tuple(compat_fams)
        )
        oid_match = bool(builder_lo in oid_lo or any(fam in oid_lo for fam in oid_match_fams))
        if not exact_fam and not oid_match:
            return None

    node_abi = str(node_doc.get("upstream_abi") or "").strip().lower()
    row_impl = str(getattr(row, "implementation", "") or "").strip().lower()
    prog_impl = _extract_program_implementation(row).strip().lower()
    abi_score = 0
    if (
        (builder_lo in DENSE_GEMM_SHAPE_BUILDERS or builder_lo == "grouped_matmul")
        and any(tok in row_impl or tok in row_oid.lower() for tok in ROUTING_CONFLICT_TOKENS)
    ):
        return None
    if node_abi and (row_impl or prog_impl) and (node_abi in row_impl or node_abi in prog_impl):
        abi_score = 2

    node_shape = node_doc.get("shape") if isinstance(node_doc.get("shape"), Mapping) else {}
    spec = _row_op_spec(row)
    local_shape = _logical_shape(spec)
    shape_score = _l2_shape_match_score(
        builder_lo, node_abi, node_shape, row_fam, row_oid, spec, local_shape,
    )
    if shape_score is None:
        return None
    if builder_lo in {"hc_post", "hc_pre"} and builder_lo in row_oid.lower():
        abi_score += 1
    return (1 if explicit_oid else 0, 1 if exact_fam else 0, abi_score, shape_score)


def _compute_dag_transitive_closure(
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str]],
) -> dict[str, set[str]] | None:
    """Return strict DAG transitive reachability ``u ->+ v`` or ``None`` on cycle/bad edge."""
    valid = set(nodes)
    succs: dict[str, list[str]] = {n: [] for n in nodes}
    indeg: dict[str, int] = {n: 0 for n in nodes}
    for src, dst in edges:
        if src not in valid or dst not in valid or src == dst:
            return None
        succs[src].append(dst)
        indeg[dst] += 1
    topo: list[str] = []
    ready = [n for n in nodes if indeg[n] == 0]
    while ready:
        cur = ready.pop()
        topo.append(cur)
        for nxt in succs[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    if len(topo) != len(nodes):
        return None
    reach: dict[str, set[str]] = {n: set() for n in nodes}
    for cur in reversed(topo):
        cur_reach: set[str] = set()
        for nxt in succs[cur]:
            cur_reach.add(nxt)
            cur_reach.update(reach[nxt])
        reach[cur] = cur_reach
    return reach


def _compute_spine_transitive_closure(
    all_spine_rows: Sequence[Any],
) -> dict[Any, set[Any]]:
    """Compute transitive downstream reachability across ALL Spine rows (including untimed nodes)."""
    succs: dict[Any, list[Any]] = defaultdict(list)
    all_keys: list[Any] = []
    seen: set[Any] = set()
    for row in all_spine_rows:
        rkey = _row_occ_key(row)
        if rkey not in seen:
            seen.add(rkey)
            all_keys.append(rkey)
        for pred in getattr(row, "predecessors", None) or ():
            succs[pred].append(rkey)
    reach: dict[Any, set[Any]] = {}
    for start in all_keys:
        visited: set[Any] = set()
        stack = list(succs.get(start, ()))
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(succs.get(cur, ()))
        reach[start] = visited
    return reach


def _has_injective_row_assignment(
    order: Sequence[str],
    candidates: Mapping[str, Sequence[int]],
) -> bool:
    """Return True when at least one injective node->row assignment exists ignoring causality."""
    used: set[int] = set()

    def _dfs(pos: int) -> bool:
        if pos == len(order):
            return True
        for r_idx in candidates[order[pos]]:
            if r_idx in used:
                continue
            used.add(r_idx)
            if _dfs(pos + 1):
                return True
            used.remove(r_idx)
        return False

    return _dfs(0)


def _resolve_unique_l2_assignment_with_status(
    node_ids: Sequence[str],
    timed_nodes: Sequence[Mapping[str, Any]],
    bench_reach: Mapping[str, set[str]],
    stage_rows: Sequence[Any],
    spine_reach: Mapping[Any, set[Any]],
    block_stage: str,
) -> tuple[dict[str, Any] | None, bool]:
    """Resolve a unique injective assignment and report whether a causal conflict occurred."""
    row_keys = [_row_occ_key(row) for row in stage_rows]
    candidates: dict[str, list[int]] = {}
    for nid, node_doc in zip(node_ids, timed_nodes, strict=True):
        scored: list[tuple[tuple[int, int, int, int], int]] = []
        for idx, row in enumerate(stage_rows):
            sc = _l2_candidate_match_score(node_doc, row, block_stage)
            if sc is not None:
                scored.append((sc, idx))
        if not scored:
            return None, False
        top_score = max(sc for sc, _ in scored)
        candidates[nid] = [idx for sc, idx in scored if sc == top_score]

    order = sorted(node_ids, key=lambda n: (len(candidates[n]), n))
    assigned: dict[str, int] = {}
    used_rows: set[int] = set()
    solutions: list[dict[str, int]] = []

    def _causal_compatible(nid: str, r_idx: int) -> bool:
        occ_new = row_keys[r_idx]
        reach_new = spine_reach.get(occ_new, ())
        for other_id, other_idx in assigned.items():
            occ_other = row_keys[other_idx]
            if occ_other in reach_new and other_id not in bench_reach[nid]:
                return False
            if occ_new in spine_reach.get(occ_other, ()) and nid not in bench_reach[other_id]:
                return False
        return True

    def _search(pos: int) -> None:
        if len(solutions) >= L2_MAX_CAUSAL_SOLUTIONS:
            return
        if pos == len(order):
            solutions.append(dict(assigned))
            return
        nid = order[pos]
        for r_idx in candidates[nid]:
            if r_idx in used_rows or not _causal_compatible(nid, r_idx):
                continue
            assigned[nid] = r_idx
            used_rows.add(r_idx)
            _search(pos + 1)
            used_rows.remove(r_idx)
            del assigned[nid]
            if len(solutions) >= L2_MAX_CAUSAL_SOLUTIONS:
                return

    _search(0)
    if not solutions:
        return None, _has_injective_row_assignment(order, candidates)
    if len(solutions) > 1:
        def _preserved_causal_pairs(sol: Mapping[str, int]) -> int:
            return sum(
                1
                for src, dsts in bench_reach.items()
                for dst in dsts
                if row_keys[sol[dst]] in spine_reach.get(row_keys[sol[src]], ())
            )

        best_causal = max(_preserved_causal_pairs(sol) for sol in solutions)
        solutions = [sol for sol in solutions if _preserved_causal_pairs(sol) == best_causal]
    if len(solutions) > 1:
        # Allow deterministic tie-break ONLY when all valid solutions match the exact same
        # unordered multiset of Spine occurrences and swap only structurally identical siblings.
        base_sol = solutions[0]
        base_rows = frozenset(base_sol.values())
        def _row_sig(idx: int) -> tuple[str, str, tuple[int, ...]]:
            rw = stage_rows[idx]
            sp = _row_op_spec(rw)
            return (
                str(getattr(rw, "family", "") or ""),
                str(getattr(rw, "implementation", "") or ""),
                _logical_shape(sp),
            )
        isomorphic = all(
            frozenset(sol.values()) == base_rows
            and all(_row_sig(sol[n]) == _row_sig(base_sol[n]) for n in node_ids)
            for sol in solutions[1:]
        )
        if not isomorphic:
            return None, False
    return {nid: stage_rows[idx] for nid, idx in solutions[0].items()}, False


def _resolve_unique_l2_assignment(
    node_ids: Sequence[str],
    timed_nodes: Sequence[Mapping[str, Any]],
    bench_reach: Mapping[str, set[str]],
    stage_rows: Sequence[Any],
    spine_reach: Mapping[Any, set[Any]],
    block_stage: str,
) -> dict[str, Any] | None:
    """Resolve a unique injective node->occurrence assignment preserving transitive Spine causality."""
    matched, _ = _resolve_unique_l2_assignment_with_status(
        node_ids, timed_nodes, bench_reach, stage_rows, spine_reach, block_stage,
    )
    return matched


def compute_clock_operator_span_us(
    intervals_us: Sequence[tuple[float, float]],
    clock_operator: str = SIM_CLOCK_OPERATOR,
) -> float:
    """Compute exact ``elapsed_span`` or ``busy_union`` (us) over recorded node intervals."""
    op_name = str(clock_operator or SIM_CLOCK_OPERATOR).strip().lower()
    if op_name not in SUPPORTED_CLOCK_OPERATORS:
        raise CampaignIntegrityError(f"unsupported_clock_operator:{clock_operator}")
    clean = [
        (float(s), float(e))
        for s, e in intervals_us
        if math.isfinite(float(s)) and math.isfinite(float(e)) and float(e) >= float(s)
    ]
    if not clean:
        return 0.0
    if op_name == "elapsed_span":
        return max(e for _, e in clean) - min(s for s, _ in clean)
    ordered = sorted(clean)
    merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


def _topo_sort_dag(
    node_ids: Sequence[str],
    edges: Sequence[tuple[str, str]],
) -> tuple[list[str], dict[str, list[str]]] | None:
    valid = list(dict.fromkeys(str(n) for n in node_ids))
    valid_set = set(valid)
    preds: dict[str, list[str]] = {n: [] for n in valid}
    succs: dict[str, list[str]] = {n: [] for n in valid}
    indeg: dict[str, int] = {n: 0 for n in valid}
    for src, dst in edges:
        s, d = str(src), str(dst)
        if s not in valid_set or d not in valid_set or s == d:
            return None
        preds[d].append(s)
        succs[s].append(d)
        indeg[d] += 1
    ready = [n for n in valid if indeg[n] == 0]
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in succs[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    if len(order) != len(valid):
        return None
    return order, preds


def replay_l2_engine_schedule(
    node_specs: Sequence[Mapping[str, Any]],
    edges: Sequence[tuple[str, str]],
    *,
    clock_operator: str = SIM_CLOCK_OPERATOR,
) -> tuple[float, dict[str, tuple[float, float]]]:
    """Replay an L2 DAG through one cold ``Engine`` with exclusive/separate engine contention."""
    from mindie_agent.sim.prediction.runtime.engine import Engine
    from mindie_agent.sim.prediction.runtime.engine_types import Resource

    if str(clock_operator or SIM_CLOCK_OPERATOR).strip().lower() not in SUPPORTED_CLOCK_OPERATORS:
        raise CampaignIntegrityError(f"unsupported_clock_operator:{clock_operator}")
    spec_by_id: dict[str, Mapping[str, Any]] = {}
    node_ids: list[str] = []
    for item in node_specs:
        nid = str(item.get("node_id") or "").strip()
        if not nid or nid in spec_by_id:
            raise CampaignIntegrityError(f"invalid_l2_node_id:{nid!r}")
        spec_by_id[nid] = item
        node_ids.append(nid)
    if not node_ids:
        return 0.0, {}
    topo = _topo_sort_dag(node_ids, edges)
    if topo is None:
        raise CampaignIntegrityError("l2_dag_cycle_or_bad_edge")
    order, preds = topo

    resource_names: dict[str, Resource] = {}
    for nid in order:
        item = spec_by_id[nid]
        res_name = str(item.get("engine") or item.get("stream") or item.get("resource") or "stream:main")
        if res_name not in resource_names:
            resource_names[res_name] = Resource(res_name, 1.0, unit="us", policy="fifo", units=1)

    engine = Engine(tuple(resource_names.values()))
    starts_us: dict[str, float] = {}
    ends_us: dict[str, float] = {}
    complete_events: dict[str, Any] = {}
    for nid in order:
        item = spec_by_id[nid]
        dur_us = float(item.get("dur_us", 0.0))
        if not math.isfinite(dur_us) or dur_us < 0.0:
            raise CampaignIntegrityError(f"l2_invalid_node_duration:{nid}:{dur_us!r}")
        res_name = str(item.get("engine") or item.get("stream") or item.get("resource") or "stream:main")
        dep_evs = tuple(complete_events[p] for p in preds[nid])
        release_us = item.get("release_us")
        rel_val = float(release_us) if release_us is not None else (0.0 if not dep_evs else None)
        work = {res_name: dur_us} if dur_us > 0.0 else None

        def _make_on_start(node_key: str):
            return lambda event: starts_us.__setitem__(
                node_key, float(event.started if event.started is not None else engine.now),
            )

        def _make_on_complete(node_key: str):
            return lambda event: ends_us.__setitem__(
                node_key, float(event.time if event.time is not None else engine.now),
            )

        ev = engine.submit(
            f"l2:{nid}",
            work=work,
            after=dep_evs,
            release=rel_val,
            on_start=_make_on_start(nid),
            on_complete=_make_on_complete(nid),
        )
        complete_events[nid] = ev

    done_ev = engine.submit("l2:done", after=tuple(complete_events.values()))
    engine.advance(until=(done_ev,))
    intervals: dict[str, tuple[float, float]] = {}
    for nid in order:
        end_t = float(ends_us.get(nid, complete_events[nid].time))
        start_t = float(starts_us.get(nid, end_t))
        intervals[nid] = (start_t, end_t)
    span_us = compute_clock_operator_span_us(list(intervals.values()), clock_operator)
    return span_us, intervals


def replay_l2_execution_graph(
    parsed: Any,
    node_ids: Sequence[str],
    edges: Sequence[tuple[str, str]],
    node_ops: Mapping[str, Any],
    *,
    clock_operator: str = SIM_CLOCK_OPERATOR,
    replica: int = 0,
) -> tuple[float, dict[str, tuple[float, float]]]:
    """Replay L2 subgraph through one cold Engine initialized at graph entry."""
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
    from mindie_agent.sim.prediction.evaluation import EvaluationContext, select_execution_programs
    from mindie_agent.sim.prediction.execution.operator_replay import (
        OperatorProgramReplay,
        _prepare_node_for_replay_logical,
        _replay_scope_logical,
    )
    from mindie_agent.sim.prediction.frontend.leaf_replay import LeafReplayPrograms
    from mindie_agent.sim.prediction.network.cost import CostLedger
    from mindie_agent.sim.prediction.program import NativeProgram
    from mindie_agent.sim.public.operator_replay import _is_fused_megamoe_node
    from mindie_agent.sim.schema.step import StepRequest

    if str(clock_operator or SIM_CLOCK_OPERATOR).strip().lower() not in SUPPORTED_CLOCK_OPERATORS:
        raise CampaignIntegrityError(f"unsupported_clock_operator:{clock_operator}")
    topo = _topo_sort_dag(node_ids, edges)
    if topo is None:
        raise CampaignIntegrityError("l2_dag_cycle_or_bad_edge")
    order, preds = topo
    if not order:
        return 0.0, {}

    book = select_execution_programs(parsed.runtime.kernels)
    feature_plan = EMPTY_SLOT
    if any(_is_fused_megamoe_node(node_ops[nid]) for nid in order):
        req = StepRequest("decode", tokens=1, context=0, sequences=1, scope="body")
        feature_plan = Slot.of(CanonicalOriginSpine(parsed).resolve_environment(req).feature_plan)
    recipes = LeafReplayPrograms(book, parsed, feature_plan=feature_plan)
    ctx = EvaluationContext.create(parsed, recipes=recipes)
    prepared_ops = {
        nid: _prepare_node_for_replay_logical(node_ops[nid], case=parsed, decode_alltoallv=True)
        for nid in order
    }
    r_scope = _replay_scope_logical(tuple(prepared_ops.values()), None)
    execution = OperatorProgramReplay(
        parsed,
        ctx.cost,
        recipes=recipes,
        bindings=ctx.bindings,
        ledger=CostLedger(),
        isolated_replica=int(replica),
        evaluation=ctx,
    )
    engine = execution.engine
    graph_entry = engine.submit("l2_graph_entry", release=0.0)
    complete_events: dict[str, Any] = {}
    start_events: dict[str, Any] = {}
    stream_tail: dict[str, Any] = {}
    for nid in order:
        op, recipe = execution.prepare_logical(prepared_ops[nid], replica)
        op_ctx = execution._context_logical(op, replica, r_scope, recipe=recipe)
        program = execution.lower_program(op_ctx, recipe)
        program = execution._apply_stream_owners_program(op_ctx, program)
        stream_key = str(op.stream or "main")
        deps = [complete_events[p] for p in preds[nid]]
        if stream_key in stream_tail and stream_tail[stream_key] not in deps:
            deps.append(stream_tail[stream_key])
        if not deps:
            deps.append(graph_entry)
        start_ev = engine.submit(f"l2_start:{nid}", after=tuple(deps))
        start_events[nid] = start_ev
        if isinstance(program, NativeProgram):
            rank_index = execution.participant_rank_index(replica, op.stage)
            done_ev = execution.start_native_participant_with_handles(
                program,
                f"l2:{nid}",
                start_ev,
                rank_index=rank_index,
                resource_names=execution.native_resource_names(
                    op_ctx, program, rank=rank_index, replica=replica,
                ),
                transport=execution.native_transport_logical(op, replica),
            )[0]
        else:
            done_ev = program.start(engine, f"l2:{nid}", start_ev)
        complete_events[nid] = done_ev
        stream_tail[stream_key] = done_ev

    l2_done_ev = engine.submit("l2_graph_done", after=tuple(complete_events.values()))
    engine.advance(until=(l2_done_ev,))
    intervals_us = {
        nid: (float(start_events[nid].time) * US_PER_MS, float(complete_events[nid].time) * US_PER_MS)
        for nid in order
    }
    span_us = compute_clock_operator_span_us(list(intervals_us.values()), clock_operator)
    return span_us, intervals_us


def _row_stream(row: object) -> str:
    from types import SimpleNamespace

    from mindie_agent.sim.schema.report import OperatorExportRow
    from mindie_agent.sim.schema.step import OperatorSequenceRow

    if isinstance(row, (OperatorExportRow, OperatorSequenceRow)):
        return str(row.stream or "main")
    if isinstance(row, SimpleNamespace):
        return str(row.__dict__.get("stream") or "main")
    return "main"


def _row_recipe(row: object) -> str:
    from types import SimpleNamespace

    from mindie_agent.sim.schema.report import OperatorExportRow
    from mindie_agent.sim.schema.step import OperatorSequenceRow

    if isinstance(row, (OperatorExportRow, OperatorSequenceRow)):
        return str(row.recipe or "")
    if isinstance(row, SimpleNamespace):
        return str(row.__dict__.get("recipe") or "")
    return ""


def _infer_row_engine_key(row: object) -> str:
    spec = _row_op_spec(row)
    stream = spec.stream if (spec is not None and spec.stream) else _row_stream(row)
    return f"stream:{stream}"


def _observed_kernels_indicate_scatter_nd(rec: BoundCampaignCase | None) -> bool:
    """Return True when observed msprof kernels or builder indicate ``aclnnScatterNdUpdate``."""
    if rec is None:
        return False
    ck = rec.canonical_key
    if ck.bench_builder.strip().lower() == "scatter_index_cache":
        return True
    if "scatterndupdate" in ck.upstream_abi.strip().lower():
        return True
    obs_kernels = rec.case.extra_fields.get("observed_kernels")
    if not isinstance(obs_kernels, Sequence) or isinstance(obs_kernels, (str, bytes)):
        return False
    for item in obs_kernels:
        if isinstance(item, Mapping):
            blob = f"{item.get('name', '')} {item.get('type', '')}".lower()
        else:
            blob = str(item or "").lower()
        if "scatterndupdate" in blob:
            return True
    return False


def _logical_shape(node: object) -> tuple[int, ...]:
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.prediction.fusion_regions import node_primary_shape

    if not isinstance(node, LogicalOpNode):
        return ()
    if node.execution.matrix.present and node.execution.matrix.value.matrix_shape.present:
        return node.execution.matrix.value.matrix_shape.value
    if node.logical_attrs.matrix_geometry.present:
        geo = node.logical_attrs.matrix_geometry.value
        return (geo.m, geo.n, geo.k)
    return node_primary_shape(node)


def _logical_dtype(node: object, default: str = "bf16") -> str:
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.prediction.fusion_regions import node_primary_dtype

    if not isinstance(node, LogicalOpNode):
        return default
    if node.quant.execution_compute_format.present:
        exec_dt = node.quant.execution_compute_format.value.strip()
        if exec_dt:
            return exec_dt
    if node.quant.input_dtype.present:
        return node.quant.input_dtype.value.value
    if node.quant.compute_dtype.present:
        return node.quant.compute_dtype.value.value
    if (
        node.logical_outputs
        or node.quant.output_dtype.present
        or node.quant.output_format.present
        or node.logical_inputs
    ):
        return node_primary_dtype(node).value or default
    return default


def _logical_family(node: object) -> str:
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode

    if not isinstance(node, LogicalOpNode):
        return ""
    if node.semantic_kind != "custom":
        return str(node.semantic_kind)
    if node.execution.lowering.semantic_family.present:
        return node.execution.lowering.semantic_family.value.value
    return str(node.semantic_kind)


def _logical_recipe(node: object) -> str:
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode

    if not isinstance(node, LogicalOpNode):
        return ""
    return node.execution.lowering.implementation.value if node.execution.lowering.implementation.present else ""


def _logical_link_bytes(node: object) -> float:
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode

    if not isinstance(node, LogicalOpNode):
        return 0.0
    if node.sharding.wire_bytes.present:
        return float(node.sharding.wire_bytes.value)
    if node.execution.lowering.resource_work.present:
        return float(node.execution.lowering.resource_work.value.hccl_bytes)
    return 0.0


def _logical_rw(
    node: object,
) -> tuple[float, float, float, float, float, tuple[tuple[str, float], ...]]:
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode

    if not isinstance(node, LogicalOpNode) or not node.execution.lowering.resource_work.present:
        return 0.0, 0.0, 0.0, 0.0, 0.0, ()
    rw = node.execution.lowering.resource_work.value
    mte2 = float(rw.mte2_aic_bytes + rw.mte2_aiv_bytes) or float(rw.hbm_read_bytes)
    mte3 = float(rw.mte3_bytes) or float(rw.hbm_write_bytes)
    hbm = float(rw.hbm_read_bytes + rw.hbm_write_bytes)
    vec = float(rw.aiv_ops)
    mf = tuple((str(dt), float(val)) for dt, val in rw.aic_flops if float(val) > 0.0)
    flops = float(sum(val for _, val in mf))
    return mte2, mte3, hbm, vec, flops, mf


def _with_logical_rank_placement(node: object, ranks_t: tuple[int, ...]) -> object:
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.total_values import Slot

    if not isinstance(node, LogicalOpNode):
        return node
    sharding = _dc_replace(
        node.sharding,
        group_ranks=ranks_t,
        comm_group_size=Slot.of(len(ranks_t)),
    )
    execution = node.execution
    if execution.transport.present and execution.transport.value.collective.present:
        coll = _dc_replace(
            execution.transport.value.collective.value,
            explicit_group_ranks=Slot.of(ranks_t),
        )
        execution = _dc_replace(
            execution,
            transport=Slot.of(_dc_replace(execution.transport.value, collective=Slot.of(coll))),
        )
    return _dc_replace(node, sharding=sharding, execution=execution)


def _update_logical_node(
    node: object,
    *,
    shape: tuple[int, ...] | None = None,
    dtype: str | None = None,
    family: str | None = None,
    recipe: str | None = None,
    native_kind: str | None = None,
    mte2: float | None = None,
    mte3: float | None = None,
    hbm: float | None = None,
    vec: float | None = None,
    flops: float | None = None,
    matrix_flops: tuple[tuple[str, float], ...] | None = None,
    link_bytes: float | None = None,
    preserve_formats: bool = False,
    quant: object | None = None,
    ports: object | None = None,
    sharding: object | None = None,
    execution: object | None = None,
    logical_attrs: object | None = None,
) -> object:
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir import op_enums
    from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.logical_graph import (
        LogicalOpAttributes,
        LogicalOpNode,
        TensorSpec,
    )
    from mindie_agent.sim.ir.op_contracts import (
        OpPortContract,
        OpQuantContract,
        OpShardingContract,
    )
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

    if not isinstance(node, LogicalOpNode):
        return node
    eff_dt = dtype or _logical_dtype(node)
    dt_code = _standalone_dtype_code(eff_dt)
    eff_exec = execution if isinstance(execution, OpExecutionContract) else node.execution
    lowering = eff_exec.lowering
    sem_kind = node.semantic_kind
    quant_role = node.quant_role
    if family is not None:
        sem_kind, is_custom = _standalone_kernel_family(family)
        quant_role = sem_kind
        lowering = _dc_replace(
            lowering,
            semantic_family=Slot.of(OpFamilyId(family)) if is_custom else EMPTY_SLOT,
        )
    if recipe is not None:
        lowering = _dc_replace(
            lowering,
            implementation=Slot.of(recipe) if recipe else EMPTY_SLOT,
        )
    if native_kind is not None:
        lowering = _dc_replace(
            lowering,
            native_kind=Slot.of(SymbolName(native_kind)) if native_kind else EMPTY_SLOT,
        )
    work_changed = any(
        val is not None for val in (mte2, mte3, hbm, vec, flops, matrix_flops, link_bytes)
    )
    if work_changed:
        base_rw = lowering.resource_work.value if lowering.resource_work.present else ResourceWorkTerms()
        next_aic = base_rw.aic_flops
        if matrix_flops is not None:
            next_aic = tuple(
                (_standalone_compute_precision(k), float(v))
                for k, v in matrix_flops
                if float(v) > 0.0
            )
        elif flops is not None:
            next_aic = (
                ((_standalone_compute_precision(eff_dt), float(flops)),)
                if float(flops) > 0.0
                else ()
            )
        next_mte2 = base_rw.mte2_aic_bytes if mte2 is None else float(mte2)
        next_mte2_aiv = base_rw.mte2_aiv_bytes if mte2 is None else 0.0
        next_mte3 = base_rw.mte3_bytes if mte3 is None else float(mte3)
        next_hbm_r = base_rw.hbm_read_bytes
        next_hbm_w = base_rw.hbm_write_bytes
        if mte2 is not None:
            next_hbm_r = float(mte2)
        if mte3 is not None:
            next_hbm_w = float(mte3)
        if hbm is not None and mte2 is None and mte3 is None:
            next_hbm_r = float(hbm)
            next_hbm_w = 0.0
        elif hbm is not None and mte2 == 0.0 and mte3 is not None and float(hbm) > float(mte3):
            next_hbm_r = max(0.0, float(hbm) - float(mte3))
        next_rw = _dc_replace(
            base_rw,
            aic_flops=next_aic,
            aiv_ops=base_rw.aiv_ops if vec is None else float(vec),
            mte2_aic_bytes=next_mte2,
            mte2_aiv_bytes=next_mte2_aiv,
            mte3_bytes=next_mte3,
            hbm_read_bytes=next_hbm_r,
            hbm_write_bytes=next_hbm_w,
            hccl_bytes=base_rw.hccl_bytes if link_bytes is None else float(link_bytes),
        )
        lowering = _dc_replace(lowering, resource_work=Slot.of(next_rw))
    eff_exec = _dc_replace(eff_exec, lowering=lowering)
    eff_outputs = node.logical_outputs
    eff_inputs = node.logical_inputs
    eff_ports = ports if isinstance(ports, OpPortContract) else node.ports
    if shape is not None:
        out_name = eff_outputs[0].name if eff_outputs else "output"
        out_bytes = (
            max(
                int(round(mte3)) if mte3 is not None else 0,
                math.prod(max(1, int(d)) for d in shape) * int(round(dtype_bytes(dt_code.value))),
            )
            if shape
            else int(round(mte3 or 0.0))
        )
        eff_outputs = (TensorSpec(out_name, shape, dt_code, out_bytes), *eff_outputs[1:])
        if ports is None:
            eff_ports = _dc_replace(
                eff_ports,
                output_shape=Slot.of(shape),
                tensor_outputs=(),
                tensor_inputs=(),
                output_layout=EMPTY_SLOT,
            )
    if mte2 is not None and eff_inputs:
        in0 = eff_inputs[0]
        eff_inputs = (_dc_replace(in0, bytes=int(round(max(0.0, float(mte2))))), *eff_inputs[1:])
    eff_quant = quant if isinstance(quant, OpQuantContract) else node.quant
    if quant is None and dtype is not None and not preserve_formats:
        num_fmt = op_enums.parse_numeric_format(dt_code.value)
        eff_quant = _dc_replace(
            eff_quant,
            input_dtype=Slot.of(dt_code),
            output_dtype=Slot.of(dt_code),
            input_format=Slot.of(num_fmt),
            output_format=Slot.of(num_fmt),
        )
    eff_sharding = sharding if isinstance(sharding, OpShardingContract) else node.sharding
    if link_bytes is not None:
        eff_sharding = _dc_replace(
            eff_sharding,
            wire_bytes=Slot.of(float(link_bytes)) if float(link_bytes) > 0.0 else EMPTY_SLOT,
        )
    eff_attrs = logical_attrs if isinstance(logical_attrs, LogicalOpAttributes) else node.logical_attrs
    return _dc_replace(
        node,
        semantic_kind=sem_kind,
        quant_role=quant_role,
        logical_inputs=eff_inputs,
        logical_outputs=eff_outputs,
        logical_attrs=eff_attrs,
        ports=eff_ports,
        quant=eff_quant,
        sharding=eff_sharding,
        execution=eff_exec,
    )


def _align_l1_routing_op_spec(
    op_spec: object,
    shape: Mapping[str, object],
    eff_dt: str,
    eb_f: float,
    uabi_raw: str,
) -> object:
    """Bind ``moe_init_routing`` / ``moe_token_permute`` ``LogicalOpNode`` to exact executed shape."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    t = _safe_int(shape.get("tokens"))
    width = _safe_int(shape.get("width"))
    if t is None or t <= 0 or width is None or width <= 0:
        return op_spec
    top_k = max(1, _safe_int(shape.get("top_k")) or 1)
    experts = (
        _safe_int(shape.get("e"))
        or _safe_int(shape.get("experts"))
        or _safe_int(shape.get("num_experts"))
    )
    elems = t * top_k
    mte2_b = float(t) * (float(width) * eb_f + float(top_k * _ROUTING_INDEX_BYTES))
    mte3_b = float(t * top_k) * (float(width) * eb_f + float(_ROUTING_INDEX_BYTES))
    uabi_lo = uabi_raw.lower()
    recipe_name = "moe_init_routing_v2" if "v2" in uabi_lo else "moe_init_routing_v3"
    dt_code = _standalone_dtype_code(eff_dt)
    moe = _dc_replace(
        op_spec.execution.moe,
        num_experts=Slot.of(experts) if (experts is not None and experts > 0) else op_spec.execution.moe.num_experts,
        top_k=Slot.of(top_k),
        moe_init_routing=EMPTY_SLOT,
        expected_active_experts=EMPTY_SLOT,
    )
    token_work = _dc_replace(op_spec.execution.token_work, tokens=Slot.of(t), expected_rows=EMPTY_SLOT)
    kernels_slot = op_spec.execution.kernels
    if kernels_slot.present and kernels_slot.value.routing.present:
        routing_spec = kernels_slot.value.routing.value
        next_routing = _dc_replace(
            routing_spec,
            variant="moe_init_routing_v2" if "v2" in uabi_lo else "moe_init_routing_v3",
            tokens=t,
            hidden_size=width,
            top_k=top_k,
            num_experts=experts if (experts is not None and experts > 0) else routing_spec.num_experts,
            dtype=dt_code,
            output_dtype=dt_code,
        )
        kernels_slot = Slot.of(_dc_replace(kernels_slot.value, routing=Slot.of(next_routing)))
    attrs = _dc_replace(
        op_spec.logical_attrs,
        hidden_size=Slot.of(width),
        elements=Slot.of(elems),
        top_k=Slot.of(top_k),
        num_experts=Slot.of(experts) if (experts is not None and experts > 0) else op_spec.logical_attrs.num_experts,
    )
    exec_c = _dc_replace(op_spec.execution, moe=moe, token_work=token_work, kernels=kernels_slot)
    return _update_logical_node(
        op_spec,
        shape=(t, top_k),
        dtype=eff_dt,
        recipe=recipe_name,
        native_kind=uabi_raw if uabi_raw else None,
        mte2=mte2_b,
        mte3=mte3_b,
        hbm=mte2_b + mte3_b,
        vec=float(elems),
        execution=exec_c,
        logical_attrs=attrs,
    )


def _align_l1_topk_op_spec(
    op_spec: object,
    shape: Mapping[str, object],
    eff_dt: str,
    eb_f: float,
    uabi_raw: str,
    builder_lo: str,
) -> object:
    """Bind ``moe_gating_topk`` / ``indexer_topk`` ``LogicalOpNode`` to exact executed shape."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    t = _safe_int(shape.get("tokens"))
    cand_w = (
        _safe_int(shape.get("e"))
        or _safe_int(shape.get("experts"))
        or _safe_int(shape.get("width"))
        or _safe_int(shape.get("candidates"))
    )
    if t is None or t <= 0 or cand_w is None or cand_w <= 0:
        return op_spec
    cur_recipe = _logical_recipe(op_spec).strip()
    kernels_slot = op_spec.execution.kernels
    has_merge = kernels_slot.present and kernels_slot.value.candidate_merge.present
    is_candidate_merge = (
        cur_recipe == "candidate_merge"
        or has_merge
        or uabi_raw in _CANDIDATE_MERGE_ABIS
    )
    if builder_lo == "indexer_topk" and is_candidate_merge:
        raw_lsh = _logical_shape(op_spec)
        old_rows = (
            (kernels_slot.value.candidate_merge.value.tile_rows if has_merge else None)
            or (_safe_int(raw_lsh[0]) if raw_lsh else None)
            or t
        )
        old_rows = max(1, old_rows)
        row_scale = float(t) / float(old_rows)
        old_k = (
            (_safe_int(raw_lsh[1]) if len(raw_lsh) >= SHAPE_RANK_2D else None)
            or (kernels_slot.value.candidate_merge.value.top_k if has_merge else None)
            or (op_spec.execution.attention.sel_topk.value if op_spec.execution.attention.sel_topk.present else None)
            or 1
        )
        raw_k = _safe_int(shape.get("top_k")) or _safe_int(shape.get("k"))
        eff_k_merge = (
            raw_k
            if (cand_w > 1 and raw_k is not None and raw_k > 1)
            else max(1, old_k)
        )
        if has_merge:
            cm = _dc_replace(kernels_slot.value.candidate_merge.value, tile_rows=t, top_k=eff_k_merge)
            kernels_slot = Slot.of(_dc_replace(kernels_slot.value, candidate_merge=Slot.of(cm)))
        old_mte2, old_mte3, old_hbm, old_vec, _, _ = _logical_rw(op_spec)
        new_mte2 = old_mte2 * row_scale
        new_mte3 = old_mte3 * row_scale
        new_hbm = old_hbm * row_scale
        if new_hbm <= 0.0 and (new_mte2 > 0.0 or new_mte3 > 0.0):
            new_hbm = new_mte2 + new_mte3
        new_vec = old_vec * row_scale
        exec_c = _dc_replace(op_spec.execution, kernels=kernels_slot)
        return _update_logical_node(
            op_spec,
            shape=(t, eff_k_merge),
            native_kind=uabi_raw if uabi_raw else None,
            mte2=new_mte2,
            mte3=new_mte3,
            hbm=new_hbm,
            vec=new_vec,
            execution=exec_c,
        )
    raw_k = _safe_int(shape.get("top_k")) or _safe_int(shape.get("k"))
    default_k = (
        (op_spec.execution.moe.top_k.value if op_spec.execution.moe.top_k.present else None)
        or (op_spec.execution.attention.sel_topk.value if op_spec.execution.attention.sel_topk.present else None)
        or (op_spec.logical_attrs.top_k.value if op_spec.logical_attrs.top_k.present else None)
        or 1
    )
    eff_k = max(1, min(raw_k if (raw_k is not None and raw_k > 0) else default_k, cand_w))
    if builder_lo == "indexer_topk":
        next_kernels = (
            Slot.of(_dc_replace(kernels_slot.value, candidate_merge=EMPTY_SLOT))
            if kernels_slot.present
            else EMPTY_SLOT
        )
        next_attn = _dc_replace(
            op_spec.execution.attention,
            sel_topk=Slot.of(eff_k),
            indexed_attention_geometry=EMPTY_SLOT,
            kv_lens=(),
            block_table_columns=EMPTY_SLOT,
        )
        next_moe = _dc_replace(op_spec.execution.moe, num_experts=EMPTY_SLOT)
        next_fusion = _dc_replace(op_spec.execution.fusion, fused_members=())
        next_lowering = _dc_replace(op_spec.execution.lowering, structure_subgraphs=())
        exec_c = _dc_replace(
            op_spec.execution,
            attention=next_attn,
            moe=next_moe,
            fusion=next_fusion,
            lowering=next_lowering,
            kernels=next_kernels,
        )
        attrs = _dc_replace(op_spec.logical_attrs, top_k=Slot.of(eff_k), num_experts=EMPTY_SLOT)
        mte2_b = float(t * cand_w) * eb_f
        mte3_b = float(t * eff_k) * (eb_f + float(_TOPK_VALUE_INDEX_EXTRA_BYTES))
        vec_ops = float(t * cand_w)
        return _update_logical_node(
            op_spec,
            family="topk",
            recipe="index_topk",
            shape=(t, eff_k),
            dtype=eff_dt,
            native_kind=uabi_raw if uabi_raw else None,
            flops=0.0,
            matrix_flops=(),
            mte2=mte2_b,
            mte3=mte3_b,
            hbm=mte2_b + mte3_b,
            vec=vec_ops,
            execution=exec_c,
            logical_attrs=attrs,
        )
    moe = op_spec.execution.moe
    old_groups = moe.groups.value if moe.groups.present else 0
    eff_groups = (
        (old_groups if (old_groups <= cand_w and cand_w % old_groups == 0) else 1)
        if old_groups > 0
        else 0
    )
    old_gtopk = moe.group_topk.value if moe.group_topk.present else 0
    eff_gtopk = min(old_gtopk, eff_groups) if (eff_groups > 0 and old_gtopk > 0) else old_gtopk
    noaux = moe.noaux_tc.value if moe.noaux_tc.present else False
    bias_b = float(cand_w * _NOAUX_BIAS_BYTES) if noaux else 0.0
    next_moe = _dc_replace(
        moe,
        num_experts=Slot.of(cand_w),
        top_k=Slot.of(eff_k),
        groups=Slot.of(eff_groups) if eff_groups > 0 else moe.groups,
        group_topk=Slot.of(eff_gtopk) if (eff_groups > 0 and old_gtopk > 0) else moe.group_topk,
        correction_bias_bytes=Slot.of(bias_b) if bias_b > 0.0 else EMPTY_SLOT,
        correction_bias_elements=Slot.of(cand_w) if bias_b > 0.0 else EMPTY_SLOT,
    )
    token_work = _dc_replace(op_spec.execution.token_work, tokens=Slot.of(t))
    dt_code = _standalone_dtype_code(eff_dt)
    if kernels_slot.present and kernels_slot.value.routing.present:
        r_spec = kernels_slot.value.routing.value
        next_r = _dc_replace(
            r_spec,
            tokens=t,
            num_experts=cand_w,
            top_k=eff_k,
            group_count=eff_groups if eff_groups > 0 else r_spec.group_count,
            group_topk=eff_gtopk if (eff_groups > 0 and old_gtopk > 0) else r_spec.group_topk,
            dtype=dt_code,
            output_dtype=dt_code,
        )
        kernels_slot = Slot.of(_dc_replace(kernels_slot.value, routing=Slot.of(next_r)))
    exec_c = _dc_replace(op_spec.execution, moe=next_moe, token_work=token_work, kernels=kernels_slot)
    attrs = _dc_replace(op_spec.logical_attrs, num_experts=Slot.of(cand_w), top_k=Slot.of(eff_k))
    mte2_b = float(t * cand_w) * eb_f + bias_b
    mte3_b = float(t * eff_k) * (eb_f + float(_TOPK_VALUE_INDEX_EXTRA_BYTES))
    vec_ops = float(t * cand_w) * max(1.0, math.log2(float(max(_LOG2_FLOOR_CANDIDATES, cand_w))))
    return _update_logical_node(
        op_spec,
        shape=(t, eff_k),
        dtype=eff_dt,
        native_kind=uabi_raw if uabi_raw.lower().startswith("aclnnmoegating") else None,
        mte2=mte2_b,
        mte3=mte3_b,
        hbm=mte2_b + mte3_b,
        vec=vec_ops,
        execution=exec_c,
        logical_attrs=attrs,
    )


def _align_l1_kv_scatter_op_spec(
    op_spec: object,
    rec: BoundCampaignCase | None,
    shape: Mapping[str, object],
    eff_dt: str,
    eb_f: float,
    builder_lo: str,
) -> object:
    """Bind ``scatter_index_cache`` vs ``scatter_pa_kv_cache`` to exact executed shape & ABI."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir.bindings import PortName
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.op_contracts import KvPortGeometry
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    t = _safe_int(shape.get("tokens"))
    w = _safe_int(shape.get("width"))
    if t is None or t <= 0 or w is None or w <= 0:
        return op_spec
    is_scatter_nd = builder_lo == "scatter_index_cache" or _observed_kernels_indicate_scatter_nd(rec)
    plane_row_b = float(w) * eb_f
    dt_code = _standalone_dtype_code(eff_dt)
    row_b_int = int(round(plane_row_b))
    _, _, _, old_vec, _, _ = _logical_rw(op_spec)
    if is_scatter_nd:
        write_b = float(t) * plane_row_b
        slot_b = float(t * _ROUTING_INDEX_BYTES)
        new_shape = (t, w)
        kv_ports = (KvPortGeometry(PortName("key"), 1, w, dt_code, Slot.of(row_b_int)),)
        plane_count = 1
        native_kind = "aclnnScatterNdUpdate"
        vec_ops = float(t) if old_vec > 0.0 else 0.0
    else:
        write_b = float(_KV_TWO_PLANES * t) * plane_row_b
        slot_b = float(t * _SLOT_INDEX_BYTES)
        new_shape = (t, _KV_TWO_PLANES * w)
        kv_ports = (
            KvPortGeometry(PortName("key"), 1, w, dt_code, Slot.of(row_b_int)),
            KvPortGeometry(PortName("value"), 1, w, dt_code, Slot.of(row_b_int)),
        )
        plane_count = _KV_TWO_PLANES
        native_kind = "aclnnScatterPaKvCache"
        old_elems = math.prod(int(d) for d in _logical_shape(op_spec) if int(d) > 0)
        vec_ops = (
            old_vec * float(_KV_TWO_PLANES * t * w) / float(old_elems)
            if (old_vec > 0.0 and old_elems > 0)
            else 0.0
        )
    read_b = write_b + slot_b
    cur_recipe = _logical_recipe(op_spec)
    eff_recipe = cur_recipe if cur_recipe in _ICW_SCATTER_RECIPES else "scatter_pa_kv_cache"
    ports = _dc_replace(
        op_spec.ports,
        kv_ports=kv_ports,
        output_shape=Slot.of(new_shape),
        tensor_outputs=(),
        tensor_inputs=(),
        output_layout=EMPTY_SLOT,
    )
    attn = _dc_replace(op_spec.execution.attention, kv_plane_count=Slot.of(plane_count), cache_epilog=EMPTY_SLOT)
    mem = _dc_replace(op_spec.execution.memory, slot_table_bytes=Slot.of(slot_b))
    attrs = _dc_replace(op_spec.logical_attrs, kv_plane_count=Slot.of(plane_count))
    exec_c = _dc_replace(op_spec.execution, attention=attn, memory=mem)
    return _update_logical_node(
        op_spec,
        shape=new_shape,
        dtype=eff_dt,
        recipe=eff_recipe,
        native_kind=native_kind,
        mte2=read_b,
        mte3=write_b,
        hbm=read_b + write_b,
        vec=vec_ops,
        ports=ports,
        execution=exec_c,
        logical_attrs=attrs,
    )


def _align_l1_vector_op_spec(
    op_spec: object,
    shape: Mapping[str, object],
    eff_dt: str,
    eb_f: float,
    builder_lo: str,
) -> object:
    """Bind C4 vector builders to exact executed ``(tokens, width)`` preserving R/W semantics."""
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode

    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    t = _safe_int(shape.get("tokens"))
    w = _safe_int(shape.get("width"))
    if t is None or t <= 0 or w is None or w <= 0:
        return op_spec
    raw_lsh = _logical_shape(op_spec)
    old_shape = tuple(int(d) for d in raw_lsh if int(d) > 0)
    if builder_lo in _L1_SHAPE_ALIGN_ACTIVATION_3D_BUILDERS and len(old_shape) <= SHAPE_RANK_2D:
        return op_spec
    heads = _safe_int(shape.get("heads"))
    layers = _safe_int(shape.get("layers"))
    state_dim = _safe_int(shape.get("state_dim"))
    head_dim = _safe_int(shape.get("head_dim"))
    mid_dims = _safe_int(shape.get("mid_dims"))
    batch = _safe_int(shape.get("batch"))
    if layers is not None and layers > 0 and heads is not None and heads > 0:
        target_shape: tuple[int, ...] = (t, layers, heads, w)
    elif heads is not None and heads > 0:
        if state_dim is not None and state_dim > 0:
            target_shape = (t, heads, state_dim, w)
        elif shape.get("v_head_dim") is not None and head_dim is not None and head_dim > 0:
            target_shape = (t, heads, head_dim, w)
        elif mid_dims is not None and mid_dims > 0:
            target_shape = (t, heads, mid_dims, w)
        elif batch is not None and batch > 0:
            target_shape = (batch, t, heads, w)
        else:
            target_shape = (t, heads, w)
    else:
        target_shape = (t, w)
    old_elems = math.prod(old_shape) if old_shape else 0
    rec_elems = math.prod(target_shape)
    old_dt = _logical_dtype(op_spec, eff_dt)
    old_eb_f = float(dtype_bytes(old_dt))
    old_mte2, old_mte3, old_hbm, old_vec, _, _ = _logical_rw(op_spec)
    elem_ratio = (float(rec_elems) / float(old_elems)) if old_elems > 0 else 1.0

    if builder_lo == "tensor_fill":
        write_b = float(rec_elems) * eb_f
        vec_ops = (old_vec * elem_ratio) if (old_elems > 0 and old_vec > 0.0) else 0.0
        return _update_logical_node(
            op_spec,
            shape=target_shape,
            dtype=eff_dt,
            mte2=0.0,
            mte3=write_b,
            hbm=write_b,
            vec=vec_ops,
        )
    if builder_lo in {"ssm_state_gather", "ssm_state_scatter"}:
        payload = float(rec_elems) * eb_f
        vec_ops = (old_vec * elem_ratio) if (old_elems > 0 and old_vec > 0.0) else 0.0
        return _update_logical_node(
            op_spec,
            shape=target_shape,
            dtype=eff_dt,
            mte2=payload,
            mte3=payload,
            hbm=2.0 * payload,
            vec=vec_ops,
        )
    if builder_lo == "tensor_copy" and old_vec == 0.0 and math.isclose(old_mte2, old_mte3, rel_tol=1e-6, abs_tol=1.0):
        payload = float(rec_elems) * eb_f
        return _update_logical_node(
            op_spec,
            shape=target_shape,
            dtype=eff_dt,
            mte2=payload,
            mte3=payload,
            hbm=2.0 * payload,
            vec=0.0,
        )
    if old_elems <= 0:
        return op_spec
    same_shape = old_shape == target_shape and rec_elems == old_elems
    if same_shape and math.isclose(eb_f, old_eb_f, rel_tol=1e-6):
        return op_spec
    is_cast_pair = builder_lo in {"tensor_copy", "dtype_cast"} and not math.isclose(
        old_mte2, old_mte3, rel_tol=1e-6, abs_tol=1.0,
    )
    byte_ratio = elem_ratio if is_cast_pair else elem_ratio * (eb_f / max(old_eb_f, 1e-6))
    new_dt = old_dt if is_cast_pair else eff_dt
    new_mte2 = old_mte2 * byte_ratio
    new_mte3 = old_mte3 * byte_ratio
    return _update_logical_node(
        op_spec,
        shape=target_shape,
        dtype=new_dt,
        mte2=new_mte2,
        mte3=new_mte3,
        hbm=old_hbm * byte_ratio,
        vec=old_vec * elem_ratio,
        preserve_formats=is_cast_pair,
    )


_TRIL_FLOP_DIVISOR = 3.0
_ATTENTION_TWO_PLANES = 2.0
_INDEXER_DEFAULT_HEADS = 32
_INDEXER_DEFAULT_HEAD_DIM = 128
_INDEXER_DEFAULT_TOPK = 2048
_MLA_DEFAULT_LATENT = 512
_MLA_DEFAULT_ROPE = 64
_ATTN_DEFAULT_HEADS = 16
_ATTN_DEFAULT_HEAD_DIM = 128
_RECURRENT_DEFAULT_HEADS = 8
_RECURRENT_DEFAULT_HEAD_DIM = 128
_RECURRENT_STATE_BYTES_MULT = 4.0
_RECURRENT_OPS_PER_ELEM = 8.0


def _align_l1_causal_conv_op_spec(
    op_spec: object,
    shape: Mapping[str, object],
    eff_dt: str,
    eb_f: float,
    builder_lo: str,
) -> object:
    """Bind ``causal_conv1d_*`` ``LogicalOpNode`` bytes & vector ops to exact executed shape."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.total_values import Slot

    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    t = _safe_int(shape.get("conv_tokens")) or _safe_int(shape.get("tokens"))
    w = _safe_int(shape.get("conv_width")) or _safe_int(shape.get("width"))
    if t is None or t <= 0 or w is None or w <= 0:
        return op_spec
    state_len = max(1, _safe_int(shape.get("state_len")) or _CAUSAL_CONV_DEFAULT_STATE_LEN)
    elems = t * w
    x_bytes = float(elems) * eb_f
    w_bytes = float(state_len * w) * eb_f
    if builder_lo == "causal_conv1d_update":
        state_bytes = float(elems * max(0, state_len - 1)) * eb_f
        mte2_b = x_bytes + state_bytes + w_bytes
        mte3_b = x_bytes + state_bytes
    else:
        mte2_b = x_bytes + w_bytes
        mte3_b = x_bytes
    vec_ops = float(elems * _CAUSAL_CONV_OPS_PER_TAP * state_len)
    dt_code = _standalone_dtype_code(eff_dt)
    recurrent = _dc_replace(op_spec.execution.recurrent, kernel_width=Slot.of(state_len))
    token_work = _dc_replace(op_spec.execution.token_work, tokens=Slot.of(t))
    kernels_slot = op_spec.execution.kernels
    if kernels_slot.present and kernels_slot.value.recurrent.present:
        rec_spec = kernels_slot.value.recurrent.value
        cc_slot = rec_spec.causal_conv
        if cc_slot.present:
            cc_slot = Slot.of(_dc_replace(cc_slot.value, width=w, kernel_width=state_len))
        next_rec = _dc_replace(
            rec_spec,
            lengths=(t,),
            dtype=dt_code,
            state_dtype=dt_code,
            causal_conv=cc_slot,
        )
        kernels_slot = Slot.of(_dc_replace(kernels_slot.value, recurrent=Slot.of(next_rec)))
    exec_c = _dc_replace(op_spec.execution, recurrent=recurrent, token_work=token_work, kernels=kernels_slot)
    return _update_logical_node(
        op_spec,
        shape=(elems,),
        dtype=eff_dt,
        mte2=mte2_b,
        mte3=mte3_b,
        hbm=mte2_b + mte3_b,
        vec=vec_ops,
        execution=exec_c,
    )


def _align_l1_triangular_solve_op_spec(
    op_spec: object,
    shape: Mapping[str, object],
    eff_dt: str,
    eb_f: float,
) -> object:
    """Bind ``kda_triangular_solve`` (``SolveTril``) ``LogicalOpNode`` to exact executed chunk geometry."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.total_values import Slot

    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    t = _safe_int(shape.get("tokens"))
    if t is None or t <= 0:
        return op_spec
    heads = max(1, _safe_int(shape.get("heads")) or _RECURRENT_DEFAULT_HEADS)
    bt = max(1, _safe_int(shape.get("head_dim")) or _safe_int(shape.get("width")) or _TRIL_DEFAULT_CHUNK)
    chunks = max(1, math.ceil(t / bt))
    new_shape = (chunks, heads, bt, bt)
    new_elems = chunks * heads * bt * bt
    raw_lsh = _logical_shape(op_spec)
    old_shape = tuple(int(d) for d in raw_lsh if int(d) > 0)
    old_elems = math.prod(old_shape) if old_shape else 0
    old_mte2, old_mte3, old_hbm, old_vec, old_flops, _ = _logical_rw(op_spec)
    if old_elems > 0 and (old_mte2 > 0.0 or old_mte3 > 0.0):
        old_dt = _logical_dtype(op_spec, eff_dt)
        old_eb_f = float(dtype_bytes(old_dt))
        old_bt = old_shape[-1] if old_shape else bt
        elem_ratio = float(new_elems) / float(old_elems)
        byte_ratio = elem_ratio * (eb_f / max(old_eb_f, 1e-6))
        mte2_b = old_mte2 * byte_ratio
        mte3_b = old_mte3 * byte_ratio
        hbm_b = old_hbm * byte_ratio if old_hbm > 0.0 else (mte2_b + mte3_b)
        flops = old_flops * elem_ratio * (float(bt) / float(max(1, old_bt)))
        vec_ops = old_vec * elem_ratio
    else:
        payload = float(new_elems) * eb_f
        mte2_b = payload
        mte3_b = payload
        hbm_b = mte2_b + mte3_b
        flops = float(new_elems * bt) / _TRIL_FLOP_DIVISOR
        vec_ops = float(new_elems)
    recurrent = _dc_replace(op_spec.execution.recurrent, chunks=Slot.of(chunks), chunk=Slot.of(bt))
    attn = _dc_replace(op_spec.execution.attention, heads=Slot.of(heads), head_dim=Slot.of(bt))
    exec_c = _dc_replace(op_spec.execution, recurrent=recurrent, attention=attn)
    return _update_logical_node(
        op_spec,
        shape=new_shape,
        dtype=eff_dt,
        flops=flops,
        mte2=mte2_b,
        mte3=mte3_b,
        hbm=hbm_b,
        vec=vec_ops,
        execution=exec_c,
    )


_L1_SHAPE_ALIGN_ATTN_RES_BUILDERS: frozenset[str] = frozenset({"attn_res_prefix"})


def _align_l1_attn_res_op_spec(
    op_spec: object,
    shape: Mapping[str, object],
    eff_dt: str,
    eb_f: float,
    uabi_raw: str,
) -> object:
    """Bind ``attn_res_prefix`` ``LogicalOpNode`` to exact executed ``tokens``, ``width``, and ``valid_blocks``."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir.leaf_specs import AttnResParams, HyperConnKernelSpec
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
    from mindie_agent.sim.ir.total_values import Slot

    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    t = _safe_int(shape.get("tokens")) or _safe_int(shape.get("m"))
    w = _safe_int(shape.get("width")) or _safe_int(shape.get("n"))
    if t is None or t <= 0 or w is None or w <= 0:
        return op_spec
    vb = max(
        1,
        _safe_int(shape.get("valid_blocks"))
        or _safe_int(shape.get("num_valid_blocks"))
        or _safe_int(shape.get("blocks"))
        or _safe_int(shape.get("capacity"))
        or 1,
    )
    cap = max(vb, _safe_int(shape.get("bank_capacity")) or _safe_int(shape.get("capacity")) or vb)
    elems = t * w
    mte2_b = float((vb + 1) * elems) * eb_f
    mte3_b = float(elems) * eb_f
    dt_code = _standalone_dtype_code(eff_dt)
    k_decl = op_spec.execution.kernels.value if op_spec.execution.kernels.present else KernelExecutionDeclarations()
    if k_decl.hyper_connection.present and k_decl.hyper_connection.value.attn_res.present:
        prev_ar = k_decl.hyper_connection.value.attn_res.value
        next_ar = _dc_replace(prev_ar, bank_capacity=cap, valid_blocks=vb, block_token_stride=cap * w)
        next_hc = _dc_replace(
            k_decl.hyper_connection.value,
            variant="attn_res_prefix",
            tokens=t,
            hidden_size=w,
            dtype=dt_code,
            attn_res=Slot.of(next_ar),
        )
    else:
        next_hc = HyperConnKernelSpec(
            variant="attn_res_prefix",
            tokens=t,
            hidden_size=w,
            dtype=dt_code,
            attn_res=Slot.of(AttnResParams(cap, vb, cap * w)),
        )
    token_work = _dc_replace(op_spec.execution.token_work, tokens=Slot.of(t))
    exec_c = _dc_replace(
        op_spec.execution,
        token_work=token_work,
        kernels=Slot.of(_dc_replace(k_decl, hyper_connection=Slot.of(next_hc))),
    )
    return _update_logical_node(
        op_spec,
        shape=(t, w),
        dtype=eff_dt,
        native_kind=uabi_raw if uabi_raw else None,
        mte2=mte2_b,
        mte3=mte3_b,
        hbm=mte2_b + mte3_b,
        vec=float(vb * elems),
        execution=exec_c,
    )


def _align_l1_kv_compress_epilog_op_spec(
    op_spec: object,
    rec: BoundCampaignCase,
    shape: Mapping[str, object],
    eff_dt: str,
    eb_f: float,
    uabi_raw: str,
) -> object:
    """Bind ``kv_compress_epilog`` to exact ``(tokens, width)`` quantizing vs non-quantizing work."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir.domain_types import SymbolName
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.total_values import Slot

    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    t = _safe_int(shape.get("tokens"))
    w = _safe_int(shape.get("width"))
    if t is None or t <= 0 or w is None or w <= 0:
        return op_spec
    cache_dt = _norm_dtype_token(rec.canonical_key.dtypes.get("cache") or "")
    existing_kv_dt = (
        op_spec.quant.kv_cache_dtype.value.value
        if op_spec.quant.kv_cache_dtype.present
        else ""
    )
    is_quant = (
        uabi_raw in _KV_COMPRESS_QUANT_ABIS
        or (bool(cache_dt) and cache_dt != eff_dt)
        or (bool(existing_kv_dt) and existing_kv_dt != eff_dt)
    )
    group_size = max(1, op_spec.quant.group_size.value if op_spec.quant.group_size.present else _KV_COMPRESS_GROUP_SIZE)
    read_b = float(t * w) * eb_f
    if is_quant:
        scale_row_b = math.ceil(w / group_size) * _KV_COMPRESS_SCALE_BYTES
        out_row_b = float(w + scale_row_b)
        write_b = float(t) * out_row_b
        vec_ops = float(t * w * (_KV_COMPRESS_ALU_OPS + _KV_COMPRESS_REDUCE_OPS))
    else:
        out_row_b = float(w) * eb_f
        write_b = float(t) * out_row_b
        vec_ops = 0.0
    prev_nk = op_spec.execution.lowering.native_kind.value.value if op_spec.execution.lowering.native_kind.present else ""
    native_kind = uabi_raw or prev_nk or "aclnnKvCompressEpilog"
    attn = _dc_replace(op_spec.execution.attention, cache_epilog=Slot.of(SymbolName(native_kind)))
    mem = _dc_replace(op_spec.execution.memory, row_bytes=Slot.of(out_row_b))
    exec_c = _dc_replace(op_spec.execution, attention=attn, memory=mem)
    return _update_logical_node(
        op_spec,
        family="kv_compress_epilog",
        recipe="kv_compress_epilog",
        shape=(t, w),
        dtype=eff_dt,
        native_kind=native_kind,
        mte2=read_b,
        mte3=write_b,
        hbm=read_b + write_b,
        vec=vec_ops,
        execution=exec_c,
    )


def _align_l1_lightning_indexer_op_spec(
    op_spec: object,
    shape: Mapping[str, object],
    eff_dt: str,
    eb_f: float,
    uabi_raw: str,
) -> object:
    """Bind ``lightning_indexer`` (``aclnnQuantLightningIndexerV2`` / V1 / V2) to executed ``q_len`` & ``seq_len``."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.op_contracts import SequenceLengthPair
    from mindie_agent.sim.ir.total_values import Slot

    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    seqs = max(1, _safe_int(shape.get("sequences")) or 1)
    q_len = _safe_int(shape.get("q_len"))
    kv_len = _safe_int(shape.get("seq_len")) or _safe_int(shape.get("kv_len"))
    raw_tokens = _safe_int(shape.get("tokens"))
    if q_len is None or q_len <= 0:
        q_len = max(1, raw_tokens // seqs) if (raw_tokens and raw_tokens > 0) else None
    if q_len is None or kv_len is None or kv_len <= 0:
        return op_spec
    query_rows = raw_tokens if (raw_tokens and raw_tokens > 0) else (seqs * q_len)
    raw_lsh = _logical_shape(op_spec)
    old_heads = _safe_int(raw_lsh[1]) if len(raw_lsh) >= SHAPE_RANK_3D else None
    old_dim = _safe_int(raw_lsh[2]) if len(raw_lsh) >= SHAPE_RANK_3D else None
    heads = max(1, _safe_int(shape.get("eff_heads")) or _safe_int(shape.get("heads")) or old_heads or _INDEXER_DEFAULT_HEADS)
    head_dim = max(
        1,
        _safe_int(shape.get("eff_head_dim"))
        or _safe_int(shape.get("head_dim"))
        or _safe_int(shape.get("width"))
        or old_dim
        or _INDEXER_DEFAULT_HEAD_DIM,
    )
    top_k = max(1, min(_safe_int(shape.get("top_k")) or _INDEXER_DEFAULT_TOPK, kv_len))
    total_kv = _safe_int(shape.get("total_kv_tokens")) or (seqs * kv_len)
    q_dt = _norm_dtype_token(shape.get("query_dtype") or eff_dt) or eff_dt
    k_dt = _norm_dtype_token(shape.get("cache_dtype") or q_dt) or q_dt
    q_eb = float(dtype_bytes(q_dt))
    k_eb = float(dtype_bytes(k_dt))
    spans = tuple((q_len, kv_len) for _ in range(seqs))
    attn = op_spec.execution.attention
    idx_geom = attn.indexed_attention_geometry
    if idx_geom.present:
        idx_geom = Slot.of(_dc_replace(
            idx_geom.value,
            query_rows=Slot.of(query_rows),
            context_rows=Slot.of(total_kv),
            logical_heads=Slot.of(heads),
            head_dim=Slot.of(head_dim),
            top_k=Slot.of(top_k),
            kv_lengths=(kv_len,) * seqs,
        ))
    next_attn = _dc_replace(
        attn,
        kv_lens=(kv_len,) * seqs,
        sequences=tuple(SequenceLengthPair(q_len, kv_len) for _ in range(seqs)),
        query_rows=Slot.of(query_rows),
        heads=Slot.of(heads),
        head_dim=Slot.of(head_dim),
        sel_topk=Slot.of(top_k),
        indexed_attention_geometry=idx_geom,
    )
    kernels_slot = op_spec.execution.kernels
    if kernels_slot.present and kernels_slot.value.sparse_indexer.present:
        si = kernels_slot.value.sparse_indexer.value
        next_si = _dc_replace(
            si,
            batch_size=seqs,
            query_tokens=query_rows,
            scanned_rows=total_kv,
            index_heads=heads,
            index_dim=head_dim,
            topk_items=top_k,
            request_spans=spans,
            query_dtype=_standalone_dtype_code(q_dt),
            cache_dtype=_standalone_dtype_code(k_dt),
        )
        kernels_slot = Slot.of(_dc_replace(kernels_slot.value, sparse_indexer=Slot.of(next_si)))
    exec_c = _dc_replace(op_spec.execution, attention=next_attn, kernels=kernels_slot)
    flops = _GEMM_FLOPS_PER_MAC * float(query_rows * heads * kv_len * head_dim)
    q_bytes = float(query_rows * heads * head_dim) * q_eb
    k_bytes = float(total_kv * head_dim) * k_eb
    mte2_b = q_bytes + k_bytes
    mte3_b = float(query_rows * top_k * _LIGHTNING_INDEXER_INDEX_BYTES)
    vec_ops = float(query_rows * kv_len * heads)
    eff_mat_dt = q_dt if q_dt not in {"int32", "int64"} else "bf16"
    return _update_logical_node(
        op_spec,
        shape=(query_rows, heads, head_dim),
        dtype=eff_mat_dt,
        native_kind=uabi_raw if uabi_raw else None,
        flops=flops,
        matrix_flops=((eff_mat_dt, flops),),
        mte2=mte2_b,
        mte3=mte3_b,
        hbm=mte2_b + mte3_b,
        vec=vec_ops,
        execution=exec_c,
    )


def _align_l1_incre_flash_attention_op_spec(
    op_spec: object,
    rec: BoundCampaignCase,
    shape: Mapping[str, object],
) -> object:
    """Align ``incre_flash_attention`` ``kv_dtype`` to ``actual_executed_shape``/``dtypes``."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.total_values import Slot

    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    exec_kv_dt = _norm_dtype_token(
        shape.get("cache_dtype")
        or shape.get("kv_dtype")
        or rec.canonical_key.dtypes.get("cache")
        or rec.canonical_key.dtypes.get("kv")
        or shape.get("dtype")
        or rec.canonical_key.dtypes.get("input")
        or ""
    )
    if not exec_kv_dt:
        return op_spec
    old_kv_dt = ""
    if op_spec.quant.kv_cache_dtype.present:
        old_kv_dt = _norm_dtype_token(op_spec.quant.kv_cache_dtype.value.value)
    elif op_spec.logical_attrs.kv_dtype.present:
        old_kv_dt = _norm_dtype_token(op_spec.logical_attrs.kv_dtype.value.value)
    elif op_spec.execution.attention.attention_contract.present:
        old_kv_dt = _norm_dtype_token(op_spec.execution.attention.attention_contract.value.geometry.kv_dtype.value)
    else:
        meta = _extract_metadata_dict(op_spec)
        old_kv_dt = _norm_dtype_token(
            meta.get("kv_dtype")
            or meta.get("kv_format")
            or meta.get("kv_cache_dtype")
            or meta.get("cache_dtype")
            or ""
        )
    if not old_kv_dt or old_kv_dt == exec_kv_dt:
        return op_spec
    exec_kv_code = _standalone_dtype_code(exec_kv_dt)
    next_quant = _dc_replace(op_spec.quant, kv_cache_dtype=Slot.of(exec_kv_code))
    next_attrs = _dc_replace(op_spec.logical_attrs, kv_dtype=Slot.of(exec_kv_code))
    attn = op_spec.execution.attention
    if attn.attention_contract.present:
        ac = attn.attention_contract.value
        next_ac = _dc_replace(ac, geometry=_dc_replace(ac.geometry, kv_dtype=exec_kv_code))
        attn = _dc_replace(attn, attention_contract=Slot.of(next_ac))
    exec_c = _dc_replace(op_spec.execution, attention=attn)
    old_eb = max(float(dtype_bytes(old_kv_dt)), MIN_POSITIVE_US)
    new_eb = float(dtype_bytes(exec_kv_dt))
    dt_ratio = new_eb / old_eb
    old_mte2, old_mte3, _, _, _, _ = _logical_rw(op_spec)
    new_mte2 = old_mte2 * dt_ratio
    return _update_logical_node(
        op_spec,
        mte2=new_mte2,
        hbm=new_mte2 + old_mte3,
        quant=next_quant,
        execution=exec_c,
        logical_attrs=next_attrs,
    )


def _align_l1_mc2_op_spec(
    op_spec: object,
    rec: BoundCampaignCase | None,
    shape: Mapping[str, object],
    eff_dt: str,
    eb_f: float,
    builder_lo: str,
    *,
    ordered_ranks: tuple[int, ...] = (),
) -> object:
    """Bind ``mc2_dispatch*`` / ``mc2_combine*`` to ``actual_executed_shape`` & per-rank wire bytes."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir import op_enums
    from mindie_agent.sim.ir.domain_types import AxisName
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.op_extended_contracts import TransportExecutionDeclaration
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    exec_arr = shape.get("actual_executed_shape")
    arr_t = (
        _safe_int(exec_arr[0])
        if (isinstance(exec_arr, Sequence) and not isinstance(exec_arr, (str, bytes)) and len(exec_arr) >= SHAPE_RANK_2D)
        else None
    )
    arr_w = (
        _safe_int(exec_arr[1])
        if (isinstance(exec_arr, Sequence) and not isinstance(exec_arr, (str, bytes)) and len(exec_arr) >= SHAPE_RANK_2D)
        else None
    )
    tokens = arr_t or _safe_int(shape.get("tokens"))
    width = arr_w or _safe_int(shape.get("width"))
    if tokens is None or tokens <= 0 or width is None or width <= 0:
        return op_spec
    top_k = max(1, _safe_int(shape.get("actual_top_k")) or _safe_int(shape.get("top_k")) or 1)
    rank_count = (
        len(ordered_ranks)
        if len(ordered_ranks) >= MIN_FABRIC_PARTICIPANTS
        else (_case_world_size(rec) if rec is not None else 0)
    )
    ep = max(
        MIN_FABRIC_PARTICIPANTS,
        _safe_int(shape.get("group_size")) or rank_count,
    )
    experts = max(ep, _safe_int(shape.get("e")) or _safe_int(shape.get("experts")) or ep)
    actual_bytes = float(
        _safe_int(shape.get("actual_bytes"))
        or _safe_int(shape.get("bytes"))
        or _safe_int(shape.get("nbytes"))
        or int(round(float(tokens * top_k * width) * eb_f))
    )
    remote_wire_bytes = actual_bytes * float(ep - 1) / float(ep)
    has_ranks = len(ordered_ranks) >= MIN_FABRIC_PARTICIPANTS
    sharding = _dc_replace(
        op_spec.sharding,
        group_axis=op_spec.sharding.group_axis if op_spec.sharding.group_axis.present else Slot.of(AxisName("ep")),
        comm_axis=op_spec.sharding.comm_axis if op_spec.sharding.comm_axis.present else Slot.of(AxisName("ep")),
        comm_group_size=Slot.of(len(ordered_ranks) if has_ranks else ep),
        ep=Slot.of(ep),
        wire_bytes=Slot.of(remote_wire_bytes),
        group_ranks=ordered_ranks if has_ranks else op_spec.sharding.group_ranks,
    )
    moe = _dc_replace(op_spec.execution.moe, num_experts=Slot.of(experts), top_k=Slot.of(top_k))
    tr = op_spec.execution.transport.value if op_spec.execution.transport.present else TransportExecutionDeclaration()
    mc2_phase_slot = tr.mc2_phase
    if mc2_phase_slot.present:
        prev_p = mc2_phase_slot.value
        dt_fmt = op_enums.parse_numeric_format(_standalone_dtype_code(eff_dt).value)
        is_dispatch = "dispatch" in builder_lo
        keep_payload = prev_p.dispatch_quant.present and prev_p.dispatch_quant.value != "none"
        next_p = _dc_replace(
            prev_p,
            kind=Slot.of("dispatch" if is_dispatch else "combine"),
            source_tokens=Slot.of(float(tokens)),
            width=Slot.of(width),
            top_k=Slot.of(top_k),
            ep=Slot.of(ep),
            experts=Slot.of(experts),
            source_assignments=Slot.of(float(tokens * top_k)),
            received_assignments=Slot.of(float(tokens * top_k)),
            dtype=Slot.of(dt_fmt),
            payload_dtype=prev_p.payload_dtype if keep_payload else Slot.of(dt_fmt),
            uniform_payload_bytes=Slot.of(actual_bytes),
            route_matrix=(),
            route_matrix_bytes=(),
            global_bs=EMPTY_SLOT,
        )
        mc2_phase_slot = Slot.of(next_p)
    coll_slot = tr.collective
    if has_ranks and coll_slot.present:
        coll_slot = Slot.of(_dc_replace(coll_slot.value, explicit_group_ranks=Slot.of(ordered_ranks)))
    next_tr = _dc_replace(
        tr,
        moe_ep_size=Slot.of(ep),
        moe_num_experts=Slot.of(experts),
        mc2_phase=mc2_phase_slot,
        collective=coll_slot,
    )
    exec_c = _dc_replace(op_spec.execution, moe=moe, transport=Slot.of(next_tr))
    return _update_logical_node(
        op_spec,
        shape=(tokens, width),
        dtype=eff_dt,
        link_bytes=remote_wire_bytes,
        mte2=actual_bytes,
        mte3=actual_bytes,
        hbm=actual_bytes * _COMPOSITE_TWO_INPUT_MULT,
        sharding=sharding,
        execution=exec_c,
    )


def _has_trans_quant_param_v2_kernel(extra: Mapping[str, Any]) -> bool:
    """Return True when msprof kernel breakdown records a ``TransQuantParamV2`` launch."""
    for key in ("msprof_eager_bare", "msprof_aclgraph_bare"):
        sub = extra.get(key)
        rows = sub.get("kernel_breakdown") if isinstance(sub, Mapping) else None
        if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)) and any(
            isinstance(krow, Mapping)
            and _TRANS_QUANT_PARAM_KERNEL_MARKER
            in str(krow.get("name") or krow.get("type") or "").lower()
            for krow in rows
        ):
            return True
    rows = extra.get("kernel_breakdown")
    if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
        return any(
            isinstance(krow, Mapping)
            and _TRANS_QUANT_PARAM_KERNEL_MARKER
            in str(krow.get("name") or krow.get("type") or "").lower()
            for krow in rows
        )
    return False


def _resolve_l1_quant_matmul_weight_scale_format(
    rec: BoundCampaignCase,
    shape: Mapping[str, Any],
) -> str:
    """Resolve executed ``quant_matmul`` weight-scale dtype strictly from acquisition metadata."""
    ck = rec.canonical_key
    extra = rec.case.extra_fields
    exec_ws = _norm_dtype_token(extra.get("executed_weight_scale_dtype"))
    if exec_ws:
        return exec_ws
    if _has_trans_quant_param_v2_kernel(extra):
        return "fp32"
    return _norm_dtype_token(
        ck.dtypes.get("weight_scale")
        or shape.get("weight_scale")
        or ck.quant_meta.get("weight_scale_format")
        or ck.quant_meta.get("weight_scale_dtype")
    )


def _scale_dtype_bytes(scale_fmt: str) -> int:
    """Derive scalar weight-scale element width in bytes from resolved scale dtype."""
    norm = _norm_dtype_token(scale_fmt)
    if not norm:
        return 0
    if norm in _QUANT_MATMUL_E8M0_TOKENS:
        return 1
    try:
        return max(1, int(round(float(dtype_bytes(norm)))))
    except Exception:
        return 0


def _infer_gemm_linear_method(in_dt: str, w_dt: str, ws_dt: str) -> str:
    """Resolve canonical ``TensorPrecisionABI.linear_method`` from operand and scale dtypes."""
    in_n = _norm_dtype_token(in_dt)
    w_n = _norm_dtype_token(w_dt)
    ws_n = _norm_dtype_token(ws_dt)
    if w_n in _QUANT_LOWBIT_FP4_TOKENS:
        return "mx_fp4"
    if w_n in {"mxfp8", "mx_fp8"} or (w_n in _QUANT_FP8_OPERAND_TOKENS and ws_n in _QUANT_MATMUL_E8M0_TOKENS):
        return "mx_fp8"
    if w_n in _QUANT_FP8_OPERAND_TOKENS:
        return "fp8"
    if w_n in _QUANT_INT4_OPERAND_TOKENS:
        if in_n in _QUANT_INT8_OPERAND_TOKENS or in_n in _QUANT_FP8_OPERAND_TOKENS:
            return "w4a8"
        if in_n in _QUANT_INT4_OPERAND_TOKENS:
            return "w4a4_laos"
        return "w4a16"
    if w_n in _QUANT_INT8_OPERAND_TOKENS:
        return "w8a8" if in_n in _QUANT_INT8_OPERAND_TOKENS else "w8a16"
    return "dense"


def _resolve_grouped_matmul_rows(
    m: int,
    sources: Sequence[Mapping[str, Any]],
    *,
    declared_experts: int | None = None,
) -> tuple[int, ...]:
    """Resolve executed grouped-GEMM row histogram via canonical ``normalize_group_rows``."""
    from mindie_agent.sim.prediction.operators.grouped_moe.leaf import normalize_group_rows

    raw_list: Sequence[Any] | None = None
    list_key = ""
    gl_type_raw: Any = None
    cum_raw: Any = None
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        if raw_list is None:
            for key in ("group_list", "matrix_group_rows", "group_rows", "expert_rows"):
                cand = src.get(key)
                if isinstance(cand, Sequence) and not isinstance(cand, (str, bytes)) and len(cand) > 0:
                    raw_list = cand
                    list_key = key
                    break
        if gl_type_raw is None and "group_list_type" in src and src.get("group_list_type") is not None:
            gl_type_raw = src.get("group_list_type")
        if cum_raw is None and "cumulative" in src and src.get("cumulative") is not None:
            cum_raw = src.get("cumulative")
    if raw_list is not None:
        if isinstance(cum_raw, bool):
            cumulative = cum_raw
        elif list_key == "group_list":
            gl_type = _safe_int(gl_type_raw)
            cumulative = (gl_type == 0) if gl_type is not None else False
        else:
            cumulative = False
        counts = tuple(
            cnt for _, cnt in normalize_group_rows(
                raw_list, cumulative=cumulative, expected_total=m,
            )
        )
        if declared_experts is not None and len(counts) < declared_experts:
            counts = counts + (0,) * (declared_experts - len(counts))
        return counts
    eff_experts = max(1, int(declared_experts) if (declared_experts is not None and declared_experts > 0) else 1)
    q_rows, r_rows = divmod(m, eff_experts)
    return (q_rows + 1,) * r_rows + (q_rows,) * (eff_experts - r_rows)


def _rebind_l1_grouped_matmul_to_moe(
    op_spec: object,
    rec: BoundCampaignCase,
    shape: Mapping[str, object],
    eff_dt: str,
    m: int,
    n: int,
    k: int,
    groups: int | None,
    *,
    group_rows_override: tuple[int, ...] | None = None,
) -> object:
    """Rebind ``grouped_matmul`` onto ``grouped_moe``/``grouped_gemm`` with exact ``group_rows``."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir import op_enums
    from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.op_domain_contracts import LogicalMatrixGeometry
    from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    ck = rec.canonical_key
    extra = rec.case.extra_fields
    op_attrs = extra.get("op_attrs") if isinstance(extra.get("op_attrs"), Mapping) else {}
    in_dt = _norm_dtype_token(ck.dtypes.get("input") or shape.get("dtype") or eff_dt) or eff_dt
    prev_w_dt = op_spec.quant.weight_dtype.value.value if op_spec.quant.weight_dtype.present else ""
    prev_out_dt = op_spec.quant.output_dtype.value.value if op_spec.quant.output_dtype.present else ""
    w_dt = _norm_dtype_token(ck.dtypes.get("weight") or shape.get("weight_dtype") or prev_w_dt or in_dt) or in_dt
    out_dt = _norm_dtype_token(ck.dtypes.get("output") or shape.get("output_dtype") or prev_out_dt or "bf16") or "bf16"
    ws_dt = _norm_dtype_token(
        ck.dtypes.get("weight_scale")
        or shape.get("weight_scale")
        or ck.quant_meta.get("weight_scale_format")
        or ck.quant_meta.get("weight_scale_dtype")
    )
    as_dt = _norm_dtype_token(
        ck.dtypes.get("act_scale") or shape.get("act_scale") or ck.quant_meta.get("act_scale_dtype")
    )
    group_rows = (
        group_rows_override
        if group_rows_override is not None
        else _resolve_grouped_matmul_rows(
            m,
            (shape, extra, op_attrs, ck.quant_meta),
            declared_experts=groups,
        )
    )
    eff_groups = len(group_rows)
    in_code = _standalone_dtype_code(in_dt)
    w_code = _standalone_dtype_code(w_dt)
    out_code = _standalone_dtype_code(out_dt)
    raw_wb = ck.quant_meta.get("weight_block")
    wb_slot = (
        Slot.of(tuple(int(v) for v in raw_wb))
        if (isinstance(raw_wb, (list, tuple)) and len(raw_wb) == SHAPE_RANK_2D)
        else op_spec.quant.weight_block
    )
    prev_w_lay = op_spec.quant.weight_layout
    if prev_w_lay.present and prev_w_lay.value.upper() not in _GROUPED_MOE_VALID_LAYOUTS_B:
        prev_w_lay = EMPTY_SLOT
    next_quant = _dc_replace(
        op_spec.quant,
        input_dtype=Slot.of(in_code),
        dtype_a=Slot.of(in_code),
        compute_dtype=Slot.of(in_code),
        weight_dtype=Slot.of(w_code),
        dtype_b=Slot.of(w_code),
        output_dtype=Slot.of(out_code),
        input_format=Slot.of(op_enums.parse_numeric_format(in_code.value)),
        compute_format=Slot.of(op_enums.parse_numeric_format(in_code.value)),
        activation_format=Slot.of(in_code),
        weight_format=Slot.of(op_enums.parse_numeric_format(w_code.value)),
        output_format=Slot.of(op_enums.parse_numeric_format(out_code.value)),
        weight_scale_format=Slot.of(op_enums.parse_scale_format(_standalone_dtype_code(ws_dt).value)) if ws_dt else EMPTY_SLOT,
        activation_scale_format=Slot.of(op_enums.parse_scale_format(_standalone_dtype_code(as_dt).value)) if as_dt else EMPTY_SLOT,
        weight_scale_bytes=EMPTY_SLOT if not ws_dt else op_spec.quant.weight_scale_bytes,
        weight_block=wb_slot,
        weight_layout=prev_w_lay,
        precision_abi_signature=EMPTY_SLOT,
        matrix_epilogue=EMPTY_SLOT,
    )
    prev_mat = op_spec.execution.matrix.value if op_spec.execution.matrix.present else MatrixExecutionDeclaration()
    grouped_params = (
        _dc_replace(prev_mat.grouped.value, group_rows=group_rows, allocated_rows=m, group_list=group_rows)
        if prev_mat.grouped.present
        else GroupedMatrixParams(group_rows=group_rows, allocated_rows=m, group_list=group_rows)
    )
    next_mat = _dc_replace(
        prev_mat,
        matrix_shape=Slot.of((m, n, k)),
        grouped=Slot.of(grouped_params),
        expert_rows=group_rows,
        group_list_values=group_rows,
        variant=Slot.of("grouped_gemm"),
    )
    next_lowering = _dc_replace(
        op_spec.execution.lowering,
        matrix_groups=Slot.of(eff_groups),
        matrix_group_rows=group_rows,
    )
    next_moe = _dc_replace(op_spec.execution.moe, num_experts=Slot.of(eff_groups))
    exec_c = _dc_replace(
        op_spec.execution,
        matrix=Slot.of(next_mat),
        lowering=next_lowering,
        moe=next_moe,
    )
    attrs = _dc_replace(
        op_spec.logical_attrs,
        matrix_geometry=Slot.of(LogicalMatrixGeometry(m, n, k)),
        num_experts=Slot.of(eff_groups),
    )
    active_groups = sum(1 for row_cnt in group_rows if row_cnt > 0)
    flops = _GEMM_FLOPS_PER_MAC * float(m * n * k)
    mte2_b = float(m * k) * float(dtype_bytes(in_dt)) + float(active_groups * n * k) * float(dtype_bytes(w_dt))
    mte3_b = float(m * n) * float(dtype_bytes(out_dt))
    return _update_logical_node(
        op_spec,
        family="grouped_moe",
        recipe="grouped_moe",
        shape=(m, n, k),
        dtype=in_dt,
        flops=flops,
        matrix_flops=((in_dt, flops),),
        mte2=mte2_b,
        mte3=mte3_b,
        hbm=mte2_b + mte3_b,
        quant=next_quant,
        execution=exec_c,
        logical_attrs=attrs,
    )


def _align_l1_rotary_op_spec(
    op_spec: object,
    rec: BoundCampaignCase | None,
    shape: Mapping[str, object],
    eff_dt: str,
    eb_f: float,
    *,
    dtypes: Mapping[str, object] | None = None,
) -> object:
    """Bind rotary input, output, cos, and sin traffic from individual executed shapes and dtypes."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir import op_enums
    from mindie_agent.sim.ir.leaf_specs import RotaryParams
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.total_values import Slot

    _ = eb_f
    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    t = _safe_int(shape.get("tokens"))
    rec_heads = _safe_int(shape.get("heads"))
    rec_hdim = _safe_int(shape.get("head_dim"))
    rec_w = _safe_int(shape.get("width"))
    if rec_heads is not None and rec_heads > 0:
        heads = rec_heads
        head_dim = (
            rec_hdim
            if (rec_hdim is not None and rec_hdim > 0)
            else (rec_w // heads if (rec_w is not None and rec_w >= heads and rec_w % heads == 0) else rec_w)
        )
    elif rec_hdim is not None and rec_hdim > 0 and rec_w is not None and rec_w >= rec_hdim and rec_w % rec_hdim == 0:
        heads = rec_w // rec_hdim
        head_dim = rec_hdim
    else:
        heads = 1
        head_dim = rec_hdim if (rec_hdim is not None and rec_hdim > 0) else rec_w
    if not (t and heads and head_dim and t > 0 and heads > 0 and head_dim >= _ROTARY_EVEN_MOD):
        return op_spec
    if head_dim % _ROTARY_EVEN_MOD != 0:
        return op_spec
    exec_rotary_dim = min(
        head_dim,
        _safe_int(shape.get("rotary_dim")) or _safe_int(shape.get("rope")) or head_dim,
    )
    if exec_rotary_dim < _ROTARY_EVEN_MOD or exec_rotary_dim % _ROTARY_EVEN_MOD != 0:
        return op_spec
    rec_dtypes: Mapping[str, object] = (
        dtypes
        if dtypes is not None
        else (rec.canonical_key.dtypes if rec is not None else {})
    )
    in_dt = _norm_dtype_token(
        rec_dtypes.get("input") or rec_dtypes.get("x") or shape.get("dtype") or eff_dt
    ) or eff_dt
    out_dt = _norm_dtype_token(
        rec_dtypes.get("output") or shape.get("output_dtype") or in_dt
    ) or in_dt
    cos_dt = _norm_dtype_token(
        shape.get("cos_dtype")
        or shape.get("coefficient_dtype")
        or rec_dtypes.get("cos")
        or rec_dtypes.get("coefficient")
        or in_dt
    ) or in_dt
    sin_dt = _norm_dtype_token(
        shape.get("sin_dtype")
        or shape.get("coefficient_dtype")
        or rec_dtypes.get("sin")
        or rec_dtypes.get("coefficient")
        or cos_dt
    ) or cos_dt
    coeff_dt = cos_dt
    rotated_elems = t * heads * exec_rotary_dim
    in_bytes = float(rotated_elems) * float(dtype_bytes(in_dt))
    out_bytes = float(rotated_elems) * float(dtype_bytes(out_dt))
    cos_bytes = float(t * exec_rotary_dim) * float(dtype_bytes(cos_dt))
    sin_bytes = float(t * exec_rotary_dim) * float(dtype_bytes(sin_dt))
    coeff_once = cos_bytes + sin_bytes
    new_mte2 = in_bytes + coeff_once
    new_mte3 = out_bytes
    new_hbm = new_mte2 + new_mte3
    new_vec = float(rotated_elems) * _ROTARY_OPS_PER_ELEM
    in_code = _standalone_dtype_code(in_dt)
    out_code = _standalone_dtype_code(out_dt)
    coeff_code = _standalone_dtype_code(coeff_dt)
    attn = op_spec.execution.attention
    if attn.rope_parameters.present:
        next_rope = _dc_replace(
            attn.rope_parameters.value,
            rotary_dim=exec_rotary_dim,
            rotary_width=exec_rotary_dim,
            num_heads=heads,
            head_dim=head_dim,
            coefficient_dtype=coeff_code,
        )
    else:
        next_rope = RotaryParams(
            rotary_dim=exec_rotary_dim,
            rotary_width=exec_rotary_dim,
            num_heads=heads,
            head_dim=head_dim,
            coefficient_dtype=coeff_code,
        )
    next_attn = _dc_replace(
        attn,
        heads=Slot.of(heads),
        head_dim=Slot.of(head_dim),
        rope_parameters=Slot.of(next_rope),
    )
    exec_c = _dc_replace(op_spec.execution, attention=next_attn)
    next_quant = _dc_replace(
        op_spec.quant,
        input_dtype=Slot.of(in_code),
        output_dtype=Slot.of(out_code),
        input_format=Slot.of(op_enums.parse_numeric_format(in_code.value)),
        output_format=Slot.of(op_enums.parse_numeric_format(out_code.value)),
    )
    return _update_logical_node(
        op_spec,
        shape=(t, heads, head_dim),
        dtype=in_dt,
        mte2=new_mte2,
        mte3=new_mte3,
        hbm=new_hbm,
        vec=new_vec,
        quant=next_quant,
        execution=exec_c,
    )


def _align_l1_gemm_shape_rebind_op_spec(
    op_spec: object,
    rec: BoundCampaignCase,
    shape: Mapping[str, object],
    eff_dt: str,
    eb_f: float,
    builder_lo: str,
) -> object:
    """Rebind dense/grouped GEMM ops to executed ``(m, n, k, e)``, operand ports, and scale ABI."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir import op_enums
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.op_domain_contracts import LogicalMatrixGeometry
    from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
    from mindie_agent.sim.schema.operators import TensorPrecisionABI, operator_choice

    _ = eb_f
    if not isinstance(op_spec, LogicalOpNode):
        return op_spec
    m = _safe_int(shape.get("m")) or _safe_int(shape.get("tokens"))
    n = _safe_int(shape.get("n"))
    k = _safe_int(shape.get("k"))
    if m is None or n is None or k is None or m <= 0 or n <= 0 or k <= 0:
        return op_spec
    rec_e = _safe_int(shape.get("e")) or _safe_int(shape.get("matrix_groups")) or _safe_int(shape.get("experts"))
    if builder_lo == "grouped_matmul":
        extra = rec.case.extra_fields
        op_attrs = extra.get("op_attrs") if isinstance(extra.get("op_attrs"), Mapping) else {}
        group_rows = _resolve_grouped_matmul_rows(
            m,
            (shape, extra, op_attrs, rec.canonical_key.quant_meta),
            declared_experts=rec_e,
        )
        if len(group_rows) > _DENSE_E1_GROUPS or (rec_e is not None and rec_e > _DENSE_E1_GROUPS):
            return _rebind_l1_grouped_matmul_to_moe(
                op_spec, rec, shape, eff_dt, m, n, k, len(group_rows),
                group_rows_override=group_rows,
            )
    old_shape = _logical_shape(op_spec)
    if len(old_shape) < SHAPE_RANK_3D:
        return op_spec
    old_m, old_n, old_k = old_shape[-SHAPE_RANK_3D], old_shape[-2], old_shape[-1]
    q = op_spec.quant
    old_e = (
        (op_spec.execution.lowering.matrix_groups.value if op_spec.execution.lowering.matrix_groups.present else None)
        or (op_spec.execution.moe.num_experts.value if op_spec.execution.moe.num_experts.present else None)
        or _DENSE_E1_GROUPS
    )
    ck = rec.canonical_key
    old_op_dt = _norm_dtype_token(_logical_dtype(op_spec, ""))
    old_in_dt = _norm_dtype_token(
        old_op_dt
        or (q.activation_format.value.value if q.activation_format.present else "")
        or (str(q.input_format.value) if q.input_format.present else "")
        or eff_dt
    ) or eff_dt
    old_w_dt = _norm_dtype_token(
        (q.weight_dtype.value.value if q.weight_dtype.present else "")
        or (str(q.weight_format.value) if q.weight_format.present else "")
        or old_in_dt
    ) or old_in_dt
    old_out_dt = _norm_dtype_token(
        (q.output_dtype.value.value if q.output_dtype.present else "")
        or (str(q.output_format.value) if q.output_format.present else "")
        or "bf16"
    ) or "bf16"
    old_ws = _norm_dtype_token(str(q.weight_scale_format.value) if q.weight_scale_format.present else "")
    old_as = _norm_dtype_token(str(q.activation_scale_format.value) if q.activation_scale_format.present else "")
    in_dt = _norm_dtype_token(ck.dtypes.get("input") or ck.dtypes.get("x") or shape.get("dtype") or old_in_dt) or old_in_dt
    w_dt = _norm_dtype_token(ck.dtypes.get("weight") or shape.get("weight_dtype") or old_w_dt) or in_dt
    out_dt = _norm_dtype_token(ck.dtypes.get("output") or shape.get("output_dtype") or old_out_dt) or old_out_dt
    if builder_lo == "quant_matmul":
        exec_ws = _resolve_l1_quant_matmul_weight_scale_format(rec, shape)
    else:
        exec_ws = _norm_dtype_token(
            ck.dtypes.get("weight_scale")
            or shape.get("weight_scale")
            or ck.quant_meta.get("weight_scale_format")
            or ck.quant_meta.get("weight_scale_dtype")
        )
    exec_as = _norm_dtype_token(
        ck.dtypes.get("act_scale")
        or shape.get("act_scale")
        or ck.quant_meta.get("act_scale_dtype")
        or ck.quant_meta.get("activation_scale_format")
    )
    ws_final = _norm_dtype_token(exec_ws or old_ws)
    as_final = _norm_dtype_token(exec_as or old_as)
    ws_bytes_final = _scale_dtype_bytes(ws_final) if ws_final else 0
    scale_changed = bool(exec_ws) and exec_ws != old_ws
    operand_ports_changed = (
        old_op_dt != in_dt
        or old_in_dt != in_dt
        or old_w_dt != w_dt
        or old_out_dt != out_dt
    )
    ports_changed = operand_ports_changed or (bool(exec_as) and exec_as != old_as)
    shape_same = (m, n, k) == (old_m, old_n, old_k) and (rec_e is None or rec_e == old_e)
    linear_method_str = _infer_gemm_linear_method(in_dt, w_dt, ws_final)
    accum_dt = "int32" if in_dt in (_QUANT_INT8_OPERAND_TOKENS | _QUANT_INT4_OPERAND_TOKENS) else "fp32"
    w_layout = str(q.weight_layout.value) if q.weight_layout.present else "ND"
    pabi = TensorPrecisionABI(
        linear_method=linear_method_str,
        input_dtype=in_dt,
        weight_dtype=w_dt,
        output_dtype=out_dt,
        compute_dtype=in_dt,
        accum_dtype=accum_dt,
        weight_layout=w_layout,
        weight_scale_dtype=ws_final,
        weight_scale_bytes=ws_bytes_final,
        act_scale_dtype=as_final,
    )
    if shape_same and not scale_changed and not ports_changed:
        return op_spec
    in_code = _standalone_dtype_code(in_dt)
    w_code = _standalone_dtype_code(w_dt)
    out_code = _standalone_dtype_code(out_dt)
    accum_code = _standalone_dtype_code(accum_dt)
    groups = rec_e if (builder_lo == "grouped_matmul" and rec_e is not None and rec_e > 0) else _DENSE_E1_GROUPS
    flops = _GEMM_FLOPS_PER_MAC * float(m * n * k)
    act_b = float(m * k) * float(dtype_bytes(in_dt))
    weight_b = float(groups * n * k) * float(dtype_bytes(w_dt))
    mte2_b = act_b + weight_b
    mte3_b = float(m * n) * float(dtype_bytes(out_dt))
    old_mte2, old_mte3, old_hbm, _, old_flops, old_mf = _logical_rw(op_spec)
    need_recompute_work = (
        not shape_same
        or operand_ports_changed
        or old_flops <= 0.0
        or old_mte2 <= 0.0
    )
    linear_method_code = operator_choice(
        linear_method_str,
        ("dense", "w8a8", "w4a8", "w4a16", "w8a16", "w4a4_laos", "fp8", "mx_fp8", "mx_fp4", "none"),
    )
    next_quant = _dc_replace(
        q,
        input_dtype=Slot.of(in_code),
        dtype_a=Slot.of(in_code) if q.dtype_a.present else q.dtype_a,
        compute_dtype=Slot.of(in_code),
        accum_dtype=Slot.of(accum_code),
        weight_dtype=Slot.of(w_code),
        dtype_b=Slot.of(w_code) if q.dtype_b.present else q.dtype_b,
        output_dtype=Slot.of(out_code),
        activation_format=Slot.of(in_code),
        input_format=Slot.of(op_enums.parse_numeric_format(in_code.value)),
        compute_format=Slot.of(op_enums.parse_numeric_format(in_code.value)),
        weight_format=Slot.of(op_enums.parse_numeric_format(w_code.value)),
        output_format=Slot.of(op_enums.parse_numeric_format(out_code.value)),
        weight_scale_format=(
            Slot.of(op_enums.parse_scale_format(_standalone_dtype_code(ws_final).value))
            if ws_final
            else q.weight_scale_format
        ),
        activation_scale_format=(
            Slot.of(op_enums.parse_scale_format(_standalone_dtype_code(as_final).value))
            if as_final
            else q.activation_scale_format
        ),
        weight_scale_bytes=(
            Slot.of(float(ws_bytes_final))
            if (ws_bytes_final > 0 and q.weight_scale_bytes.present)
            else q.weight_scale_bytes
        ),
        linear_method=Slot.of(linear_method_code),
        precision_abi_signature=Slot.of(pabi.abi_signature),
        packed_weight_bytes=(
            Slot.of(int(round(weight_b)))
            if (need_recompute_work and q.packed_weight_bytes.present)
            else q.packed_weight_bytes
        ),
        weight_payload_bytes=(
            Slot.of(weight_b)
            if (need_recompute_work and q.weight_payload_bytes.present)
            else q.weight_payload_bytes
        ),
        fixpipe_bytes=(
            Slot.of(mte3_b)
            if (need_recompute_work and q.fixpipe_bytes.present)
            else q.fixpipe_bytes
        ),
        matrix_epilogue=EMPTY_SLOT if (need_recompute_work and (not shape_same or operand_ports_changed)) else q.matrix_epilogue,
    )
    new_shape = (groups, m, n, k) if len(old_shape) >= _SHAPE_RANK_4D else (m, n, k)
    attrs = _dc_replace(op_spec.logical_attrs, matrix_geometry=Slot.of(LogicalMatrixGeometry(m, n, k)))
    mat_slot = op_spec.execution.matrix
    if mat_slot.present:
        mat_slot = Slot.of(_dc_replace(mat_slot.value, matrix_shape=Slot.of(new_shape)))
    elif len(new_shape) >= _SHAPE_RANK_4D:
        mat_slot = Slot.of(MatrixExecutionDeclaration(matrix_shape=Slot.of(new_shape)))
    next_lowering = (
        _dc_replace(op_spec.execution.lowering, matrix_groups=Slot.of(groups))
        if builder_lo == "grouped_matmul"
        else op_spec.execution.lowering
    )
    exec_c = _dc_replace(op_spec.execution, matrix=mat_slot, lowering=next_lowering)
    eff_flops = flops if need_recompute_work else old_flops
    eff_mf = (
        ((in_dt, flops),)
        if need_recompute_work
        else (
            ((in_dt, float(sum(v for _, v in old_mf))),)
            if old_mf
            else ((in_dt, flops),)
        )
    )
    return _update_logical_node(
        op_spec,
        shape=new_shape,
        dtype=in_dt,
        flops=eff_flops,
        matrix_flops=eff_mf,
        mte2=mte2_b if need_recompute_work else old_mte2,
        mte3=mte3_b if need_recompute_work else old_mte3,
        hbm=(mte2_b + mte3_b) if need_recompute_work else old_hbm,
        quant=next_quant,
        execution=exec_c,
        logical_attrs=attrs,
    )


def _build_composite_l1_op_sequence(
    op_spec: object,
    rec: BoundCampaignCase | None,
) -> list[object] | None:
    """Lower composite PyTorch fallback builders to their exact 2-3 op elementwise sequence."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.ir.logical_graph import LogicalOpNode

    if not isinstance(op_spec, LogicalOpNode) or rec is None:
        return None
    ck = rec.canonical_key
    builder_lo = ck.bench_builder.strip().lower()
    uabi_lo = ck.upstream_abi.strip().lower()
    shape = _case_shape(rec)
    t = _safe_int(shape.get("tokens"))
    w = _safe_int(shape.get("width"))
    if t is None or t <= 0 or w is None or w <= 0:
        return None
    raw_dt = str(
        shape.get("dtype")
        or ck.dtypes.get("input")
        or _logical_dtype(op_spec)
        or "bf16"
    )
    eff_dt = _norm_dtype_token(raw_dt) or "bf16"
    eb_f = float(dtype_bytes(eff_dt))
    elems = t * w
    payload = float(elems) * eb_f
    base_oid = str(op_spec.op_id or "composite")

    def _ew_step(suffix: str, native_kind: str, in_mult: float) -> LogicalOpNode:
        mte2_b = payload * in_mult
        mte3_b = payload
        step_meta = (
            ("input_format", eff_dt),
            ("native_kind", native_kind),
            ("output_format", eff_dt),
            ("read_bytes", mte2_b),
            ("write_bytes", mte3_b),
        )
        built = _build_standalone_logical_node(
            op_id=f"{base_oid}.{suffix}",
            family="elementwise",
            phase=op_spec.role,
            layer=op_spec.layer_idx,
            shape_t=(t, w),
            dtype=eff_dt,
            recipe="",
            flops=0.0,
            mte2_bytes=mte2_b,
            mte3_bytes=mte3_b,
            hbm_bytes=mte2_b + mte3_b,
            vector_ops=float(elems),
            requests=op_spec.requests,
            metadata=step_meta,
        )
        return _dc_replace(built, stage=op_spec.stage, stream=op_spec.stream)

    if builder_lo == "vector_mul_gate" and uabi_lo in _COMPOSITE_VECTOR_MUL_GATE_ABIS:
        first_kind = "Sigmoid" if uabi_lo == "sigmoid" else "Add"
        first_in = 1.0 if uabi_lo == "sigmoid" else _COMPOSITE_TWO_INPUT_MULT
        return [
            _ew_step("gate_prep", first_kind, first_in),
            _ew_step("gate_mul", "aclnnMul", _COMPOSITE_TWO_INPUT_MULT),
        ]
    if builder_lo in {"rotary_embedding", "split_qkv_rmsnorm_rope"} and uabi_lo in _COMPOSITE_ROTARY_FALLBACK_ABIS:
        return [
            _ew_step("rotary_mul_cos", "aclnnMul", 1.0),
            _ew_step("rotary_mul_sin", "aclnnMul", 1.0),
            _ew_step("rotary_add", "Add", _COMPOSITE_TWO_INPUT_MULT),
        ]
    if builder_lo in {"swiglu", "swiglu_oai"} and uabi_lo in _COMPOSITE_SWIGLU_CLIP_ABIS:
        return [
            _ew_step("clip_gate", "ClipByValue", 1.0),
            _ew_step("silu_mul_gate", "aclnnMul", _COMPOSITE_TWO_INPUT_MULT),
        ]
    return None


def _can_rebind_shape_only_l1(rec: BoundCampaignCase, row: Any) -> bool:
    """Return True when ``MISMATCH_SHAPE`` is valid shape-only drift on a compatible ABI/builder."""
    ck = rec.canonical_key
    builder_lo = ck.bench_builder.strip().lower()
    if builder_lo not in _L1_SHAPE_REBIND_GEMM_BUILDERS:
        return False
    shape = _case_shape(rec)
    m = _safe_int(shape.get("m")) or _safe_int(shape.get("tokens"))
    n = _safe_int(shape.get("n"))
    k = _safe_int(shape.get("k"))
    if not (m and n and k and m > 0 and n > 0 and k > 0):
        return False
    return _row_op_spec(row) is not None


def _align_l1_op_spec_to_executed_shape(
    op_spec: Any,
    rec: BoundCampaignCase | None,
) -> Any:
    """Bind standalone L1 ``LogicalOpNode`` dimensions, bytes, and metadata to ``actual_executed_shape``."""
    if op_spec is None or rec is None:
        return op_spec
    ck = rec.canonical_key
    builder_lo = ck.bench_builder.strip().lower()
    shape = _case_shape(rec)
    if not shape:
        return op_spec
    uabi_raw = str(ck.upstream_abi or "").strip()
    raw_dt = str(
        shape.get("dtype")
        or ck.dtypes.get("input")
        or ck.dtypes.get("x")
        or _logical_dtype(op_spec)
        or "bf16"
    )
    eff_dt = _norm_dtype_token(raw_dt) or _logical_dtype(op_spec)
    eb_f = float(dtype_bytes(eff_dt))
    if builder_lo in _L1_SHAPE_ALIGN_ROUTING_BUILDERS:
        return _align_l1_routing_op_spec(op_spec, shape, eff_dt, eb_f, uabi_raw)
    if builder_lo in _L1_SHAPE_ALIGN_TOPK_BUILDERS:
        return _align_l1_topk_op_spec(op_spec, shape, eff_dt, eb_f, uabi_raw, builder_lo)
    if builder_lo in _L1_SHAPE_ALIGN_KV_COMPRESS_BUILDERS:
        return _align_l1_kv_compress_epilog_op_spec(op_spec, rec, shape, eff_dt, eb_f, uabi_raw)
    if builder_lo in _L1_SHAPE_ALIGN_KV_SCATTER_BUILDERS:
        return _align_l1_kv_scatter_op_spec(op_spec, rec, shape, eff_dt, eb_f, builder_lo)
    if builder_lo in _L1_SHAPE_ALIGN_LIGHTNING_INDEXER_BUILDERS:
        return _align_l1_lightning_indexer_op_spec(op_spec, shape, eff_dt, eb_f, uabi_raw)
    if builder_lo in _INCRE_FLASH_ATTN_BUILDERS:
        return _align_l1_incre_flash_attention_op_spec(op_spec, rec, shape)
    if builder_lo in _MC2_SHAPE_ALIGN_BUILDERS:
        return _align_l1_mc2_op_spec(op_spec, rec, shape, eff_dt, eb_f, builder_lo)
    if builder_lo in _L1_SHAPE_ALIGN_CAUSAL_CONV_BUILDERS:
        return _align_l1_causal_conv_op_spec(op_spec, shape, eff_dt, eb_f, builder_lo)
    if builder_lo in _L1_SHAPE_ALIGN_TRIL_BUILDERS:
        return _align_l1_triangular_solve_op_spec(op_spec, shape, eff_dt, eb_f)
    if builder_lo in _L1_SHAPE_ALIGN_ATTN_RES_BUILDERS:
        return _align_l1_attn_res_op_spec(op_spec, shape, eff_dt, eb_f, uabi_raw)
    if (
        (
            _ROTARY_MUL_ABI_TOKEN in uabi_raw.lower()
            or (
                builder_lo == "rotary_embedding"
                and uabi_raw.lower() not in _COMPOSITE_ROTARY_FALLBACK_ABIS
            )
        )
        and (
            builder_lo in ROTARY_HEAD_CHECK_BUILDERS
            or _logical_family(op_spec).strip().lower() == "rotary"
        )
    ):
        return _align_l1_rotary_op_spec(op_spec, rec, shape, eff_dt, eb_f)
    if builder_lo in _L1_SHAPE_REBIND_GEMM_BUILDERS:
        return _align_l1_gemm_shape_rebind_op_spec(op_spec, rec, shape, eff_dt, eb_f, builder_lo)
    if builder_lo in _L1_SHAPE_ALIGN_VECTOR_BUILDERS or builder_lo in _L1_SHAPE_ALIGN_ACTIVATION_3D_BUILDERS:
        return _align_l1_vector_op_spec(op_spec, shape, eff_dt, eb_f, builder_lo)
    return op_spec


def _standalone_logical_role(phase: str) -> Any:
    p = str(phase or "decode").strip().lower()
    if p in {"prefill", "decode", "mixed", "denoise", "text_encode", "vae_decode", "vision_encode", "draft", "verify"}:
        return p
    if p == "denoise_step":
        return "denoise"
    if p == "draft_prefill":
        return "draft"
    return "decode"


def _standalone_compute_precision(raw: str) -> Any:
    tok = _norm_dtype_token(raw) or "bf16"
    if tok in {"bf16", "fp16", "fp32", "hf32", "int8", "int4", "fp8_e4m3", "fp8_e5m2", "hifloat8", "mxfp8", "mxfp4", "fp4_e2m1"}:
        return tok
    return "bf16"


def _standalone_dtype_code(raw: str) -> Any:
    from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code

    tok = _norm_dtype_token(raw) or "bf16"
    try:
        return parse_dtype_code(tok)
    except Exception:
        return DTypeCode.BF16


def _standalone_kernel_family(family: str) -> tuple[Any, bool]:
    from typing import get_args

    from mindie_agent.sim.ir import op_enums

    valid = frozenset(get_args(op_enums.KernelFamily))
    if family in valid:
        return op_enums.parse_kernel_family(family), False
    return op_enums.parse_kernel_family("custom"), True


def _build_standalone_logical_node(
    *,
    op_id: str,
    family: str,
    phase: str,
    layer: int,
    shape_t: tuple[int, ...],
    dtype: str = "bf16",
    recipe: str = "",
    flops: float | None = None,
    matrix_flops: tuple[tuple[str, float], ...] = (),
    hbm_bytes: float = 0.0,
    mte2_bytes: float = 0.0,
    mte3_bytes: float = 0.0,
    vector_ops: float = 0.0,
    link_bytes: float = 0.0,
    requests: tuple[str, ...] = (),
    precision_abi: Any = None,
    metadata: tuple[tuple[str, Any], ...] = (),
    sharding: Any = None,
    execution: Any = None,
    quant: Any = None,
) -> Any:
    from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.logical_graph import (
        EMPTY_LOGICAL_OP_ATTRIBUTES,
        LogicalOpAttributes,
        LogicalOpNode,
        TensorSpec,
    )
    from mindie_agent.sim.ir.op_contracts import OpQuantContract, OpShardingContract
    from mindie_agent.sim.ir.op_domain_contracts import LogicalMatrixGeometry
    from mindie_agent.sim.ir.op_execution_contracts import (
        OpExecutionContract,
        OpLoweringContract,
        OpMemoryContract,
        OpMoeContract,
    )
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

    sem_kind, is_custom = _standalone_kernel_family(family)
    dt_code = _standalone_dtype_code(dtype)
    meta = dict(metadata) if metadata else {}
    out_bytes = max(int(round(mte3_bytes)), math.prod(max(1, int(d)) for d in shape_t) * int(round(dtype_bytes(dt_code.value)))) if shape_t else int(round(mte3_bytes))
    outputs = (TensorSpec("output", shape_t, dt_code, out_bytes),)
    inputs = (TensorSpec("input", shape_t, dt_code, int(round(mte2_bytes))),) if mte2_bytes > 0.0 else ()
    attrs = (
        LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(int(shape_t[0]), int(shape_t[1]), int(shape_t[2]))))
        if len(shape_t) == SHAPE_RANK_3D and family in {"gemm", "matmul", "grouped_moe", "grouped_gemm", "linear"}
        else EMPTY_LOGICAL_OP_ATTRIBUTES
    )
    aic_entries: tuple[tuple[Any, float], ...] = ()
    if matrix_flops:
        aic_entries = tuple((_standalone_compute_precision(k), float(v)) for k, v in matrix_flops if float(v) > 0.0)
    elif flops is not None and float(flops) > 0.0:
        aic_entries = ((_standalone_compute_precision(dtype), float(flops)),)
    has_rw = bool(aic_entries) or vector_ops > 0.0 or hbm_bytes > 0.0 or mte2_bytes > 0.0 or mte3_bytes > 0.0 or link_bytes > 0.0
    rw_slot = (
        Slot.of(ResourceWorkTerms(
            aic_flops=aic_entries,
            aiv_ops=float(vector_ops),
            mte2_aic_bytes=float(mte2_bytes),
            mte3_bytes=float(mte3_bytes),
            hbm_read_bytes=float(mte2_bytes if mte2_bytes > 0.0 else (hbm_bytes if mte3_bytes <= 0.0 else 0.0)),
            hbm_write_bytes=float(mte3_bytes),
            hccl_bytes=float(link_bytes),
        ))
        if has_rw else EMPTY_SLOT
    )
    native_kind_raw = str(meta.get("native_kind") or "").strip()
    group_rows_raw = meta.get("matrix_group_rows") or meta.get("group_rows")
    group_rows_t = tuple(int(v) for v in group_rows_raw) if isinstance(group_rows_raw, (list, tuple)) else ()
    matrix_groups_v = _safe_int(meta.get("matrix_groups"))
    lowering = OpLoweringContract(
        implementation=Slot.of(recipe) if recipe else EMPTY_SLOT,
        native_kind=Slot.of(SymbolName(native_kind_raw)) if native_kind_raw else EMPTY_SLOT,
        semantic_family=Slot.of(OpFamilyId(family)) if is_custom else EMPTY_SLOT,
        resource_work=rw_slot,
        matrix_groups=Slot.of(matrix_groups_v) if matrix_groups_v is not None else EMPTY_SLOT,
        matrix_group_rows=group_rows_t,
    )
    num_experts_v = _safe_int(meta.get("num_experts")) or _safe_int(meta.get("experts"))
    top_k_v = _safe_int(meta.get("top_k"))
    moe_c = OpMoeContract(
        num_experts=Slot.of(num_experts_v) if num_experts_v is not None else EMPTY_SLOT,
        top_k=Slot.of(top_k_v) if top_k_v is not None else EMPTY_SLOT,
    )
    api_b = meta.get("api_bytes_per_rank")
    mem_c = OpMemoryContract(
        api_bytes_per_rank=Slot.of(float(api_b)) if isinstance(api_b, (int, float)) and float(api_b) > 0.0 else EMPTY_SLOT,
    )
    exec_c = execution if execution is not None else OpExecutionContract(lowering=lowering, moe=moe_c, memory=mem_c)
    if quant is None:
        w_dt = str(meta.get("weight_format") or meta.get("weight_dtype") or "").strip()
        o_dt = str(meta.get("output_format") or meta.get("output_dtype") or "").strip()
        in_dt = str(meta.get("activation_format") or meta.get("input_format") or dtype or "").strip()
        ws_dt = str(meta.get("weight_scale_format") or meta.get("weight_scale_dtype") or "").strip()
        as_dt = str(meta.get("activation_scale_format") or meta.get("act_scale_dtype") or "").strip()
        quant_c = OpQuantContract(
            input_dtype=Slot.of(_standalone_dtype_code(in_dt)) if in_dt else EMPTY_SLOT,
            weight_dtype=Slot.of(_standalone_dtype_code(w_dt)) if w_dt else EMPTY_SLOT,
            output_dtype=Slot.of(_standalone_dtype_code(o_dt)) if o_dt else EMPTY_SLOT,
            precision_abi_signature=(
                Slot.of(precision_abi.abi_signature) if precision_abi is not None and hasattr(precision_abi, "abi_signature") else EMPTY_SLOT
            ),
            weight_scale_format=Slot.of(_standalone_dtype_code(ws_dt)) if ws_dt else EMPTY_SLOT,
            activation_scale_format=Slot.of(_standalone_dtype_code(as_dt)) if as_dt else EMPTY_SLOT,
        )
    else:
        quant_c = quant
    shard_c = (
        sharding
        if sharding is not None
        else OpShardingContract(wire_bytes=Slot.of(float(link_bytes)) if link_bytes > 0.0 else EMPTY_SLOT)
    )
    return LogicalOpNode(
        op_id=op_id,
        semantic_kind=sem_kind,
        layer_idx=layer,
        role=_standalone_logical_role(phase),
        logical_inputs=inputs,
        logical_outputs=outputs,
        data_deps=(),
        control_deps=(),
        quant_role=sem_kind,
        logical_attrs=attrs,
        quant=quant_c,
        sharding=shard_c,
        execution=exec_c,
        stage=0,
        requests=requests,
    )


def _build_standalone_collective_node(
    *,
    op_id: str,
    coll_fam: str,
    coll_rec: str,
    phase: str,
    layer_idx: int,
    shape_t: tuple[int, ...],
    eff_dt: str,
    wire_bytes: float,
    api_bytes: float,
    comm_axis: str,
    comm_size: int,
    ordered_ranks: tuple[int, ...] = (),
    requests: tuple[str, ...] = (),
    uabi_raw: str = "",
    req_algo: str = "",
    peer_traffic: Any = None,
    send_split_sizes: tuple[int, ...] = (),
    payload_matrix_bytes: tuple[tuple[float, ...], ...] = (),
    local_copy_bytes: float = 0.0,
) -> Any:
    from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
    from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
    from mindie_agent.sim.ir.op_contracts import OpShardingContract
    from mindie_agent.sim.ir.op_execution_contracts import (
        OpExecutionContract,
        OpLoweringContract,
        OpMemoryContract,
    )
    from mindie_agent.sim.ir.op_extended_contracts import (
        CollectiveExecutionDeclaration,
        TransportExecutionDeclaration,
    )
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

    dt_code = _standalone_dtype_code(eff_dt)
    spec_coll = "send" if coll_fam == "pp_p2p" else coll_fam
    algo_norm = req_algo.strip().lower()
    spec_algo: Any = algo_norm if algo_norm else "auto"
    spec_axis = comm_axis if comm_axis in {"tp", "etp", "local_tp", "sp", "dp", "ep", "cp", "pcp", "dcp", "dcp_tp", "dcp_dp", "dcp_a2a", "dcp_pcp", "pp", "ulysses", "cfg", "pd"} else "tp"
    proto = CollectiveKernelSpec(
        collective=spec_coll if spec_coll in {"allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv", "direct_peer"} else "allreduce",
        comm_axis=spec_axis,
        algorithm=spec_algo,
        payload_bytes=max(0, int(round(api_bytes))),
        dtype=dt_code,
        payload_matrix_bytes=payload_matrix_bytes,
    )
    coll_decl = CollectiveExecutionDeclaration(
        explicit_group_ranks=Slot.of(ordered_ranks) if len(ordered_ranks) >= MIN_FABRIC_PARTICIPANTS else EMPTY_SLOT,
        send_split_sizes=Slot.of(send_split_sizes) if send_split_sizes else EMPTY_SLOT,
        protocol=Slot.of(proto),
    )
    sharding = OpShardingContract(
        collective=Slot.of(spec_coll) if spec_coll in {"allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "gather", "scatter", "send", "recv", "sendrecv", "allgatherv", "direct_peer"} else EMPTY_SLOT,
        group_axis=Slot.of(AxisName(comm_axis)),
        comm_axis=Slot.of(AxisName(comm_axis)),
        comm_group_size=Slot.of(comm_size),
        group_ranks=ordered_ranks if len(ordered_ranks) >= MIN_FABRIC_PARTICIPANTS else (),
        wire_bytes=Slot.of(float(wire_bytes)),
        peer_traffic=Slot.of(peer_traffic) if peer_traffic is not None else EMPTY_SLOT,
    )
    execution = OpExecutionContract(
        lowering=OpLoweringContract(
            implementation=Slot.of(coll_rec) if coll_rec else EMPTY_SLOT,
            native_kind=Slot.of(SymbolName(uabi_raw)) if uabi_raw else EMPTY_SLOT,
        ),
        memory=OpMemoryContract(
            api_bytes_per_rank=Slot.of(float(api_bytes)) if api_bytes > 0.0 else EMPTY_SLOT,
            local_copy_bytes=Slot.of(float(local_copy_bytes)) if local_copy_bytes > 0.0 else EMPTY_SLOT,
        ),
        transport=Slot.of(TransportExecutionDeclaration(collective=Slot.of(coll_decl))),
    )
    return _build_standalone_logical_node(
        op_id=op_id,
        family=coll_fam,
        phase=phase,
        layer=layer_idx,
        shape_t=shape_t,
        dtype=eff_dt,
        recipe=coll_rec,
        link_bytes=wire_bytes,
        requests=requests,
        sharding=sharding,
        execution=execution,
    )


def _decode_a2av_splits_via_logical(
    raw_splits: Any, eff_dt: str, comm_size: int,
) -> tuple[Any, tuple[int, ...], tuple[tuple[int, ...], ...]]:
    from mindie_agent.sim.prediction.execution.operator_replay import (
        _decode_alltoallv_splits_logical,
    )

    eb = int(round(dtype_bytes(eff_dt)))
    send_splits: tuple[int, ...] = ()
    matrix_bytes: tuple[tuple[float, ...], ...] = ()
    if isinstance(raw_splits, Sequence) and not isinstance(raw_splits, (str, bytes)):
        if raw_splits and isinstance(raw_splits[0], Sequence) and not isinstance(raw_splits[0], (str, bytes)):
            matrix_bytes = tuple(tuple(float(int(v) * eb) for v in row) for row in raw_splits)
        else:
            send_splits = tuple(int(v) for v in raw_splits)
    seed = _build_standalone_collective_node(
        op_id="decode.a2av",
        coll_fam="alltoallv",
        coll_rec="alltoall",
        phase="decode",
        layer_idx=0,
        shape_t=(1, max(1, comm_size)),
        eff_dt=eff_dt,
        wire_bytes=0.0,
        api_bytes=0.0,
        comm_axis="ep",
        comm_size=comm_size,
        send_split_sizes=send_splits,
        payload_matrix_bytes=matrix_bytes,
    )
    peer_traffic, local_copy_bytes = _decode_alltoallv_splits_logical(seed, comm_size)
    offdiag_matrix = tuple(tuple(int(round(v)) for v in row.payload_bytes) for row in peer_traffic.rows)
    return peer_traffic, local_copy_bytes, offdiag_matrix


def _build_standalone_mc2_op_spec(
    builder_lo: str,
    node_shape: Mapping[str, Any],
    *,
    op_id: str,
    phase: str,
    layer_idx: int,
    eff_dt: str,
    eb_f: float,
    uabi_raw: str,
    node_dtypes: Mapping[str, Any],
    node_qmeta: Mapping[str, Any],
    eff_ranks_t: tuple[int, ...],
    rec: BoundCampaignCase | None = None,
) -> Any | None:
    """Construct governed standalone MC2 dispatch/combine ``LogicalOpNode``."""
    from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.op_contracts import OpShardingContract
    from mindie_agent.sim.ir.op_execution_contracts import (
        OpExecutionContract,
        OpLoweringContract,
        OpMoeContract,
    )
    from mindie_agent.sim.ir.op_extended_contracts import (
        Mc2RoutingDeclaration,
        TransportExecutionDeclaration,
    )
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

    exec_arr = node_shape.get("actual_executed_shape")
    arr_t = _safe_int(exec_arr[0]) if (isinstance(exec_arr, Sequence) and not isinstance(exec_arr, (str, bytes)) and len(exec_arr) >= SHAPE_RANK_2D) else None
    arr_w = _safe_int(exec_arr[1]) if (isinstance(exec_arr, Sequence) and not isinstance(exec_arr, (str, bytes)) and len(exec_arr) >= SHAPE_RANK_2D) else None
    tokens = arr_t or _safe_int(node_shape.get("tokens"))
    width = arr_w or _safe_int(node_shape.get("width"))
    if tokens is None or tokens <= 0 or width is None or width <= 0:
        return None
    is_dispatch = "dispatch" in builder_lo or "dispatch" in uabi_raw.lower()
    family = "mc2_dispatch" if is_dispatch else "mc2_combine"
    out_dt = _norm_dtype_token(node_dtypes.get("output") or node_shape.get("output_dtype") or "")
    quant_mode = str(
        node_qmeta.get("dispatch_quant")
        or node_shape.get("dispatch_quant")
        or ""
    ).strip().lower()
    if not quant_mode:
        if is_dispatch and out_dt in _QUANT_INT8_OPERAND_TOKENS:
            quant_mode = "per_token_int8"
        elif is_dispatch and out_dt in _QUANT_FP8_OPERAND_TOKENS:
            quant_mode = "mx"
        else:
            quant_mode = "none"
    if quant_mode == "per_token_int8":
        payload_dt = "int8"
    elif quant_mode == "mx":
        payload_dt = "fp8_e4m3"
    else:
        payload_dt = eff_dt
    top_k = max(1, _safe_int(node_shape.get("actual_top_k")) or _safe_int(node_shape.get("top_k")) or 1)
    rank_count = (
        len(eff_ranks_t)
        if len(eff_ranks_t) >= MIN_FABRIC_PARTICIPANTS
        else (_case_world_size(rec) if rec is not None else 0)
    )
    ep = max(MIN_FABRIC_PARTICIPANTS, _safe_int(node_shape.get("group_size")) or rank_count)
    experts = max(ep, _safe_int(node_shape.get("e")) or _safe_int(node_shape.get("experts")) or ep)
    actual_bytes = float(
        _safe_int(node_shape.get("actual_bytes"))
        or _safe_int(node_shape.get("bytes"))
        or _safe_int(node_shape.get("nbytes"))
        or int(round(float(tokens * top_k * width) * eb_f))
    )
    remote_wire_bytes = actual_bytes * float(ep - 1) / float(ep)
    mc2_q = quant_mode if quant_mode in {"none", "mx", "per_token_int8"} else "none"
    mc2_decl = Mc2RoutingDeclaration(
        width=Slot.of(width),
        experts=Slot.of(experts),
        ep=Slot.of(ep),
        top_k=Slot.of(top_k),
        dtype=Slot.of(_standalone_compute_precision(eff_dt)),
        payload_dtype=Slot.of(_standalone_compute_precision(payload_dt)),
        source_assignments=Slot.of(float(tokens * top_k)),
        received_assignments=Slot.of(float(tokens * top_k)),
        source_tokens=Slot.of(float(tokens)),
        uniform_payload_bytes=Slot.of(actual_bytes),
        kind=Slot.of("dispatch" if is_dispatch else "combine"),
        dispatch_quant=Slot.of(mc2_q),
    )
    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName("ep")),
        comm_axis=Slot.of(AxisName("ep")),
        comm_group_size=Slot.of(len(eff_ranks_t) if len(eff_ranks_t) >= MIN_FABRIC_PARTICIPANTS else ep),
        group_ranks=eff_ranks_t if len(eff_ranks_t) >= MIN_FABRIC_PARTICIPANTS else (),
        wire_bytes=Slot.of(remote_wire_bytes),
    )
    execution = OpExecutionContract(
        lowering=OpLoweringContract(
            implementation=Slot.of(_MC2_FULLMESH_RECIPE),
            native_kind=Slot.of(SymbolName(uabi_raw)) if uabi_raw else EMPTY_SLOT,
            resource_work=Slot.of(ResourceWorkTerms(
                mte2_aic_bytes=actual_bytes,
                mte3_bytes=actual_bytes,
                hbm_read_bytes=actual_bytes,
                hbm_write_bytes=actual_bytes,
                hccl_bytes=remote_wire_bytes,
            )),
        ),
        moe=OpMoeContract(num_experts=Slot.of(experts), top_k=Slot.of(top_k)),
        transport=Slot.of(TransportExecutionDeclaration(moe_ep_size=Slot.of(ep), moe_num_experts=Slot.of(experts), mc2_phase=Slot.of(mc2_decl))),
    )
    return _build_standalone_logical_node(
        op_id=op_id,
        family=family,
        phase=phase,
        layer=layer_idx,
        shape_t=(tokens, width),
        dtype=eff_dt,
        recipe=_MC2_FULLMESH_RECIPE,
        mte2_bytes=actual_bytes,
        mte3_bytes=actual_bytes,
        hbm_bytes=actual_bytes * _COMPOSITE_TWO_INPUT_MULT,
        link_bytes=remote_wire_bytes,
        sharding=sharding,
        execution=execution,
    )


def _build_standalone_l2_collective_op(
    builder_lo: str,
    node_shape: Mapping[str, Any],
    *,
    op_id: str,
    phase: str,
    layer_idx: int,
    eff_dt: str,
    eb_f: float,
    uabi_raw: str,
    eff_ranks_t: tuple[int, ...],
    node_dtypes: Mapping[str, Any] = (),
    node_qmeta: Mapping[str, Any] = (),
    rec: BoundCampaignCase | None = None,
) -> Any | None:
    """Construct one canonical standalone collective ``LogicalOpNode`` for an L2 ``timed_node``."""
    if _is_mc2_dispatch_combine_record(builder_lo, uabi_raw):
        return _build_standalone_mc2_op_spec(
            builder_lo,
            node_shape,
            op_id=op_id,
            phase=phase,
            layer_idx=layer_idx,
            eff_dt=eff_dt,
            eb_f=eb_f,
            uabi_raw=uabi_raw,
            node_dtypes=dict(node_dtypes) if isinstance(node_dtypes, Mapping) else {},
            node_qmeta=dict(node_qmeta) if isinstance(node_qmeta, Mapping) else {},
            eff_ranks_t=eff_ranks_t,
            rec=rec,
        )

    raw_bytes = (
        _safe_int(node_shape.get("bytes"))
        or _safe_int(node_shape.get("nbytes"))
        or _safe_int(node_shape.get("input_bytes"))
    )
    if raw_bytes is None or raw_bytes <= 0:
        elems = _safe_int(node_shape.get("elements"))
        if elems is not None and elems > 0:
            raw_bytes = int(round(float(elems) * eb_f))
        else:
            t_val = _safe_int(node_shape.get("tokens")) or _safe_int(node_shape.get("m"))
            w_val = _safe_int(node_shape.get("width")) or _safe_int(node_shape.get("n"))
            if t_val is not None and w_val is not None and t_val > 0 and w_val > 0:
                raw_bytes = int(round(float(t_val * w_val) * eb_f))
    if raw_bytes is None or raw_bytes <= 0:
        return None
    fab_pair = FABRIC_COLLECTIVE_RECIPES.get(builder_lo)
    if fab_pair is not None:
        coll_fam, coll_rec = fab_pair
    else:
        norm_fam = normalize_collective_family(builder_lo) or BENCH_BUILDER_FAMILY_FALLBACK.get(builder_lo, builder_lo)
        coll_fam, coll_rec = FABRIC_COLLECTIVE_RECIPES.get(norm_fam, (norm_fam, norm_fam))
    comm_size = (
        len(eff_ranks_t)
        if len(eff_ranks_t) >= MIN_FABRIC_PARTICIPANTS
        else max(MIN_FABRIC_PARTICIPANTS, _safe_int(node_shape.get("group_size")) or MIN_FABRIC_PARTICIPANTS)
    )
    comm_axis = "ep" if coll_fam in {"alltoall", "alltoallv"} else ("pp" if coll_fam == "pp_p2p" else "tp")
    wire_bytes = float(raw_bytes)
    peer_traffic: Any = None
    local_copy_total = 0.0
    send_splits_t: tuple[int, ...] = ()
    if coll_fam == "alltoallv":
        raw_splits = (
            node_shape.get("split_sizes")
            or node_shape.get("send_split_sizes")
            or node_shape.get("input_split_sizes")
        )
        split_style = str(node_shape.get("split_style") or "").strip().lower()
        if raw_splits is None:
            raw_elems = _safe_int(node_shape.get("elements")) or int(round(float(raw_bytes) / max(eb_f, 1.0)))
            if raw_elems >= comm_size and split_style in {"", "uniform"}:
                base_q, rem_r = divmod(raw_elems, comm_size)
                raw_splits = tuple(base_q + (1 if i < rem_r else 0) for i in range(comm_size))
        if raw_splits is None:
            return None
        peer_traffic, local_copy_bytes, offdiag_matrix = _decode_a2av_splits_via_logical(raw_splits, eff_dt, comm_size)
        wire_bytes = float(sum(sum(row) for row in offdiag_matrix)) / float(comm_size)
        local_copy_total = float(max(local_copy_bytes, default=0))
        if isinstance(raw_splits, Sequence) and not isinstance(raw_splits, (str, bytes)) and raw_splits and isinstance(raw_splits[0], int):
            send_splits_t = tuple(int(v) for v in raw_splits)
    elif coll_fam in {"allreduce", "allgather", "reduce_scatter", "alltoall", "pp_p2p"}:
        wire_bytes = fabric_wire_bytes_from_api(coll_fam, comm_size, float(raw_bytes))
    shape_elems = max(1, int(round(float(raw_bytes) / max(eb_f, 1.0))))
    return _build_standalone_collective_node(
        op_id=op_id,
        coll_fam=coll_fam,
        coll_rec=coll_rec,
        phase=phase,
        layer_idx=layer_idx,
        shape_t=(1, shape_elems),
        eff_dt=eff_dt,
        wire_bytes=wire_bytes,
        api_bytes=float(raw_bytes),
        comm_axis=comm_axis,
        comm_size=comm_size,
        ordered_ranks=eff_ranks_t,
        uabi_raw=uabi_raw,
        peer_traffic=peer_traffic,
        send_split_sizes=send_splits_t,
        local_copy_bytes=local_copy_total,
    )


def _build_standalone_complex_op_spec(
    *,
    canon_fam: str,
    canon_recipe: str,
    builder_lo: str,
    node_shape: Mapping[str, Any],
    node_dtypes: Mapping[str, Any],
    node_qmeta: Mapping[str, Any],
    eff_dt: str,
    eb_f: float,
    uabi_raw: str,
    make_op: Any,
) -> Any | None:
    """[Cohesive-Pipeline] Build standalone ``LogicalOpNode`` for attention, MLA, sparse indexer, recurrent, and acceptance ops."""
    if canon_fam in {"attention", "mla"}:
        tokens = max(1, _safe_int(node_shape.get("tokens")) or _safe_int(node_shape.get("m")) or 1)
        seqs = max(1, _safe_int(node_shape.get("actual_sequences")) or _safe_int(node_shape.get("sequences")) or 1)
        q_len = max(1, _safe_int(node_shape.get("actual_q_len")) or _safe_int(node_shape.get("q_len")) or max(1, tokens // seqs))
        kv_len = max(1, _safe_int(node_shape.get("kv_len")) or _safe_int(node_shape.get("seq_len")) or q_len)
        heads = max(1, _safe_int(node_shape.get("heads")) or _ATTN_DEFAULT_HEADS)
        kv_heads = max(1, _safe_int(node_shape.get("kv_heads")) or 1)
        kv_dt = _norm_dtype_token(node_dtypes.get("cache") or node_shape.get("cache_dtype") or eff_dt) or eff_dt
        kv_eb = float(dtype_bytes(kv_dt))
        is_mla = canon_fam == "mla" or builder_lo in {"absorbed_mla", "paged_mla"}
        if is_mla:
            latent = max(1, _safe_int(node_shape.get("latent")) or _safe_int(node_shape.get("head_dim")) or _MLA_DEFAULT_LATENT)
            rope = max(0, _safe_int(node_shape.get("rope")) or _MLA_DEFAULT_ROPE)
            qk_dim = latent + rope
            v_dim = latent
            kv_row_b = float(_safe_int(node_shape.get("kv_bytes_per_token")) or int(round(float(qk_dim) * kv_eb)))
            total_kv = max(kv_len, _safe_int(node_shape.get("total_kv_tokens")) or (seqs * kv_len))
            q_bytes = float(tokens * heads * qk_dim) * eb_f
            kv_bytes = float(total_kv) * kv_row_b
            o_bytes = float(tokens * heads * v_dim) * eb_f
            flops = _GEMM_FLOPS_PER_MAC * float(tokens * heads * kv_len * (qk_dim + v_dim))
            shape_t = (tokens, heads, qk_dim)
        else:
            head_dim = max(1, _safe_int(node_shape.get("head_dim")) or _safe_int(node_shape.get("width")) or _ATTN_DEFAULT_HEAD_DIM)
            total_kv = max(kv_len, _safe_int(node_shape.get("total_kv_tokens")) or (seqs * kv_len))
            q_bytes = float(tokens * heads * head_dim) * eb_f
            kv_bytes = _ATTENTION_TWO_PLANES * float(total_kv * kv_heads * head_dim) * kv_eb
            o_bytes = q_bytes
            flops = _GEMM_FLOPS_PER_MAC * _ATTENTION_TWO_PLANES * float(tokens * heads * kv_len * head_dim)
            shape_t = (tokens, heads, head_dim)
        meta: dict[str, Any] = dict(node_qmeta)
        meta.update({
            "tokens": tokens,
            "sequences": seqs,
            "q_len": q_len,
            "kv_len": kv_len,
            "seq_len": kv_len,
            "heads": heads,
            "kv_heads": kv_heads,
            "input_format": eff_dt,
            "cache_dtype": kv_dt,
            "kv_cache_dtype": kv_dt,
            "read_bytes": q_bytes + kv_bytes,
            "write_bytes": o_bytes,
            "is_prefill": int(_safe_int(node_shape.get("is_prefill")) or 0),
        })
        if uabi_raw:
            meta["native_kind"] = uabi_raw
        return make_op(
            family="attention" if not is_mla else "mla",
            shape_t=shape_t,
            recipe=canon_recipe,
            flops=flops,
            hbm_bytes=q_bytes + kv_bytes + o_bytes,
            mte2_bytes=q_bytes + kv_bytes,
            mte3_bytes=o_bytes,
            vector_ops=float(tokens * heads * kv_len),
            metadata=tuple(sorted(meta.items())),
        )

    if canon_fam == "indexer":
        tokens = max(1, _safe_int(node_shape.get("tokens")) or 1)
        seqs = max(1, _safe_int(node_shape.get("sequences")) or 1)
        kv_len = max(1, _safe_int(node_shape.get("kv_len")) or _safe_int(node_shape.get("seq_len")) or tokens)
        heads = max(1, _safe_int(node_shape.get("eff_heads")) or _safe_int(node_shape.get("heads")) or _INDEXER_DEFAULT_HEADS)
        head_dim = max(1, _safe_int(node_shape.get("eff_head_dim")) or _safe_int(node_shape.get("head_dim")) or _safe_int(node_shape.get("width")) or _INDEXER_DEFAULT_HEAD_DIM)
        top_k = max(1, _safe_int(node_shape.get("top_k")) or min(kv_len, _INDEXER_DEFAULT_TOPK))
        q_dt = _norm_dtype_token(node_shape.get("query_dtype") or node_dtypes.get("input") or eff_dt) or eff_dt
        k_dt = _norm_dtype_token(node_shape.get("cache_dtype") or node_dtypes.get("cache") or eff_dt) or eff_dt
        total_kv = max(kv_len, _safe_int(node_shape.get("total_kv_tokens")) or (seqs * kv_len))
        q_bytes = float(tokens * heads * head_dim) * float(dtype_bytes(q_dt))
        k_bytes = float(total_kv * head_dim) * float(dtype_bytes(k_dt))
        out_bytes = float(tokens * min(top_k, kv_len) * _ROUTING_INDEX_BYTES)
        flops = _GEMM_FLOPS_PER_MAC * float(tokens * heads * kv_len * head_dim)
        q_per_seq = max(1, _safe_int(node_shape.get("q_len")) or max(1, tokens // seqs))
        contract = {
            "query_tokens": tokens,
            "scanned_rows": kv_len,
            "index_heads": heads,
            "index_dim": head_dim,
            "block_size": 1,
            "topk_items": min(top_k, kv_len),
            "fused_topk": True,
            "cache_dtype": k_dt,
            "query_dtype": q_dt,
            "has_head_weights": True,
            "abi": uabi_raw or "aclnnLightningIndexer",
            "batch_size": seqs,
            "request_spans": tuple((q_per_seq, kv_len) for _ in range(seqs)),
        }
        meta = dict(node_qmeta)
        meta["indexer_contract"] = contract
        meta["query_dtype"] = q_dt
        meta["cache_dtype"] = k_dt
        meta["read_bytes"] = q_bytes + k_bytes
        meta["write_bytes"] = out_bytes
        if uabi_raw:
            meta["native_kind"] = uabi_raw
        return make_op(
            family="indexer",
            shape_t=(tokens, heads, head_dim),
            recipe=canon_recipe,
            flops=flops,
            hbm_bytes=q_bytes + k_bytes + out_bytes,
            mte2_bytes=q_bytes + k_bytes,
            mte3_bytes=out_bytes,
            vector_ops=float(tokens * kv_len),
            metadata=tuple(sorted(meta.items())),
        )

    if canon_fam in {"recurrent_scan", "recurrent_local"}:
        tokens = max(1, _safe_int(node_shape.get("tokens")) or _safe_int(node_shape.get("m")) or 1)
        heads = max(1, _safe_int(node_shape.get("heads")) or _RECURRENT_DEFAULT_HEADS)
        hdim = max(1, _safe_int(node_shape.get("head_dim")) or _safe_int(node_shape.get("width")) or _RECURRENT_DEFAULT_HEAD_DIM)
        v_hdim = max(1, _safe_int(node_shape.get("v_head_dim")) or hdim)
        state_dt = _norm_dtype_token(node_dtypes.get("state"))
        state_eb = float(dtype_bytes(state_dt)) if state_dt else _RECURRENT_STATE_BYTES_MULT
        state_b = float(heads * hdim * v_hdim) * state_eb
        io_b = float(tokens * heads * v_hdim) * eb_f
        mte2_b = io_b * _ATTENTION_TWO_PLANES + state_b
        mte3_b = io_b + state_b
        meta = {"input_format": eff_dt, "output_format": eff_dt, "read_bytes": mte2_b, "write_bytes": mte3_b}
        if state_dt:
            meta["state_dtype"] = state_dt
        if uabi_raw:
            meta["native_kind"] = uabi_raw
        return make_op(
            family=canon_fam,
            shape_t=(tokens, heads, hdim),
            recipe=canon_recipe,
            flops=_GEMM_FLOPS_PER_MAC * float(tokens * heads * hdim * v_hdim),
            hbm_bytes=mte2_b + mte3_b,
            mte2_bytes=mte2_b,
            mte3_bytes=mte3_b,
            vector_ops=float(tokens * heads * v_hdim) * _RECURRENT_OPS_PER_ELEM,
            metadata=tuple(sorted(meta.items())),
        )

    if canon_fam == "acceptance":
        tokens = max(1, _safe_int(node_shape.get("num_logits")) or _safe_int(node_shape.get("tokens")) or 1)
        vocab = max(1, _safe_int(node_shape.get("vocab_size")) or _safe_int(node_shape.get("width")) or 1)
        mte2_b = float(tokens * vocab) * eb_f
        mte3_b = float(tokens * _ROUTING_INDEX_BYTES)
        meta = {"read_bytes": mte2_b, "write_bytes": mte3_b}
        if uabi_raw:
            meta["native_kind"] = uabi_raw
        return make_op(
            family="acceptance",
            shape_t=(tokens, vocab),
            recipe=canon_recipe,
            hbm_bytes=mte2_b + mte3_b,
            mte2_bytes=mte2_b,
            mte3_bytes=mte3_b,
            vector_ops=float(tokens * vocab),
            metadata=tuple(sorted(meta.items())),
        )
    return None


def _align_l2_node_op_spec(
    raw_op: Any,
    node_doc: Mapping[str, Any],
) -> tuple[Any, bool]:
    """Align a matched live L2 ``LogicalOpNode`` to ``node_doc['shape']``; return ``(op, aligned)``."""
    builder_lo = str(node_doc.get("builder") or "").strip().lower()
    node_shape = node_doc.get("shape") if isinstance(node_doc.get("shape"), Mapping) else {}
    if not builder_lo or not node_shape:
        return raw_op, False
    node_dtypes = node_doc.get("dtypes") if isinstance(node_doc.get("dtypes"), Mapping) else {}
    uabi_raw = str(node_doc.get("upstream_abi") or "").strip()
    raw_dt = str(
        node_shape.get("dtype")
        or node_dtypes.get("input")
        or _logical_dtype(raw_op)
        or "bf16"
    )
    eff_dt = _norm_dtype_token(raw_dt) or _logical_dtype(raw_op)
    eb_f = float(dtype_bytes(eff_dt))
    if builder_lo in _L1_SHAPE_ALIGN_ROUTING_BUILDERS:
        aligned = _align_l1_routing_op_spec(raw_op, node_shape, eff_dt, eb_f, uabi_raw)
        return aligned, aligned is not raw_op
    if builder_lo in _L1_SHAPE_ALIGN_TOPK_BUILDERS:
        aligned = _align_l1_topk_op_spec(raw_op, node_shape, eff_dt, eb_f, uabi_raw, builder_lo)
        return aligned, aligned is not raw_op
    if builder_lo in _L1_SHAPE_ALIGN_KV_SCATTER_BUILDERS:
        aligned = _align_l1_kv_scatter_op_spec(raw_op, None, node_shape, eff_dt, eb_f, builder_lo)
        return aligned, aligned is not raw_op
    if builder_lo in _L1_SHAPE_ALIGN_CAUSAL_CONV_BUILDERS:
        aligned = _align_l1_causal_conv_op_spec(raw_op, node_shape, eff_dt, eb_f, builder_lo)
        return aligned, aligned is not raw_op
    if builder_lo in _L1_SHAPE_ALIGN_TRIL_BUILDERS:
        aligned = _align_l1_triangular_solve_op_spec(raw_op, node_shape, eff_dt, eb_f)
        return aligned, aligned is not raw_op
    if builder_lo in _L1_SHAPE_ALIGN_ATTN_RES_BUILDERS:
        aligned = _align_l1_attn_res_op_spec(raw_op, node_shape, eff_dt, eb_f, uabi_raw)
        return aligned, aligned is not raw_op
    if (
        (
            _ROTARY_MUL_ABI_TOKEN in uabi_raw.lower()
            or (
                builder_lo == "rotary_embedding"
                and uabi_raw.lower() not in _COMPOSITE_ROTARY_FALLBACK_ABIS
            )
        )
        and (
            builder_lo in ROTARY_HEAD_CHECK_BUILDERS
            or _logical_family(raw_op).strip().lower() == "rotary"
        )
    ):
        aligned = _align_l1_rotary_op_spec(
            raw_op, None, node_shape, eff_dt, eb_f, dtypes=node_dtypes,
        )
        return aligned, aligned is not raw_op
    if builder_lo in _L1_SHAPE_ALIGN_VECTOR_BUILDERS or builder_lo in _L1_SHAPE_ALIGN_ACTIVATION_3D_BUILDERS:
        aligned = _align_l1_vector_op_spec(raw_op, node_shape, eff_dt, eb_f, builder_lo)
        return aligned, aligned is not raw_op
    return raw_op, False


def _build_standalone_l2_op_spec(
    node_doc: Mapping[str, Any],
    *,
    nid: str,
    parsed: Any,
    ref: BoundReverseIndexRef,
    eff_ranks_t: tuple[int, ...],
    rec: BoundCampaignCase | None = None,
) -> Any | None:
    """[Cohesive-Pipeline] Construct one canonical standalone ``LogicalOpNode`` from an L2 ``timed_node`` record."""
    from mindie_agent.sim.schema.operators import TensorPrecisionABI

    builder_lo = str(node_doc.get("builder") or "").strip().lower()
    if not builder_lo:
        return None
    node_kind = str(node_doc.get("kind") or "").strip().lower()
    uabi_raw = str(node_doc.get("upstream_abi") or "").strip()
    node_shape = node_doc.get("shape") if isinstance(node_doc.get("shape"), Mapping) else {}
    node_dtypes = node_doc.get("dtypes") if isinstance(node_doc.get("dtypes"), Mapping) else {}
    node_qmeta = node_doc.get("quant_meta") if isinstance(node_doc.get("quant_meta"), Mapping) else {}
    node_extra = node_doc.get("extra_fields") if isinstance(node_doc.get("extra_fields"), Mapping) else {}
    phase = str(ref.entry.phase or "decode")
    layer_idx = _safe_int(node_doc.get("layer"))
    if layer_idx is None:
        layer_idx = int(ref.entry.native_layer) if ref.native_layer_explicit else 0
    raw_dt = str(
        node_dtypes.get("input")
        or node_dtypes.get("x")
        or node_shape.get("dtype")
        or getattr(getattr(parsed, "model", None), "activation_dtype", None)
        or "bf16"
    )
    eff_dt = _norm_dtype_token(raw_dt) or "bf16"
    eb_f = float(dtype_bytes(eff_dt))
    op_id = f"l2.{nid}"

    def _make_op(
        *,
        family: str,
        shape_t: tuple[int, ...],
        recipe: str = "",
        flops: float | None = None,
        matrix_flops: tuple[tuple[str, float], ...] = (),
        hbm_bytes: float = 0.0,
        mte2_bytes: float = 0.0,
        mte3_bytes: float = 0.0,
        vector_ops: float = 0.0,
        link_bytes: float = 0.0,
        precision_abi: Any = None,
        metadata: tuple[tuple[str, Any], ...] = (),
    ) -> Any:
        return _build_standalone_logical_node(
            op_id=op_id,
            family=family,
            phase=phase,
            layer=layer_idx,
            shape_t=shape_t,
            flops=flops,
            matrix_flops=matrix_flops,
            hbm_bytes=hbm_bytes,
            mte2_bytes=mte2_bytes,
            mte3_bytes=mte3_bytes,
            vector_ops=vector_ops,
            link_bytes=link_bytes,
            dtype=eff_dt,
            precision_abi=precision_abi,
            recipe=recipe,
            metadata=metadata,
        )

    if node_kind == "collective" or is_collective_or_mc2(node_kind, builder_lo, ""):
        return _build_standalone_l2_collective_op(
            builder_lo,
            node_shape,
            op_id=op_id,
            phase=phase,
            layer_idx=layer_idx,
            eff_dt=eff_dt,
            eb_f=eb_f,
            uabi_raw=uabi_raw,
            eff_ranks_t=eff_ranks_t,
            node_dtypes=node_dtypes,
            node_qmeta=node_qmeta,
            rec=rec,
        )

    mapping = _L2_BUILDER_CANONICAL_RECIPE.get(builder_lo)
    if mapping is None:
        return None
    canon_fam, canon_recipe = mapping

    if canon_fam == "gemm":
        m = _safe_int(node_shape.get("m")) or _safe_int(node_shape.get("tokens"))
        n = _safe_int(node_shape.get("n"))
        k = _safe_int(node_shape.get("k"))
        if m is None or n is None or k is None or m <= 0 or n <= 0 or k <= 0:
            return None
        w_dt = _norm_dtype_token(node_dtypes.get("weight") or node_shape.get("weight_dtype") or eff_dt) or eff_dt
        out_dt = _norm_dtype_token(node_dtypes.get("output") or node_shape.get("output_dtype") or "bf16") or "bf16"
        if builder_lo == "quant_matmul" and rec is not None:
            ws_dt = _resolve_l1_quant_matmul_weight_scale_format(rec, node_shape)
        else:
            ws_dt = _norm_dtype_token(
                node_dtypes.get("weight_scale")
                or node_shape.get("weight_scale")
                or node_qmeta.get("weight_scale_format")
                or node_qmeta.get("weight_scale_dtype")
            )
        as_dt = _norm_dtype_token(
            node_dtypes.get("act_scale")
            or node_shape.get("act_scale")
            or node_qmeta.get("act_scale_dtype")
            or node_qmeta.get("activation_scale_format")
        )
        mte2_b = float(m * k) * eb_f + float(n * k) * float(dtype_bytes(w_dt))
        mte3_b = float(m * n) * float(dtype_bytes(out_dt))
        flops_v = _GEMM_FLOPS_PER_MAC * float(m * n * k)
        meta = dict(node_qmeta)
        meta["activation_format"] = eff_dt
        meta["input_format"] = eff_dt
        meta["compute_format"] = eff_dt
        meta["weight_dtype"] = w_dt
        meta["weight_format"] = w_dt
        meta["output_dtype"] = out_dt
        meta["output_format"] = out_dt
        if ws_dt:
            meta["weight_scale_format"] = ws_dt
            meta["weight_scale_dtype"] = ws_dt
        if as_dt:
            meta["act_scale_dtype"] = as_dt
            meta["activation_scale_format"] = as_dt
        if uabi_raw:
            meta["native_kind"] = uabi_raw
        pabi = TensorPrecisionABI(
            linear_method=_infer_gemm_linear_method(eff_dt, w_dt, ws_dt),
            input_dtype=eff_dt,
            weight_dtype=w_dt,
            output_dtype=out_dt,
            compute_dtype=eff_dt,
            accum_dtype="int32" if eff_dt in (_QUANT_INT8_OPERAND_TOKENS | _QUANT_INT4_OPERAND_TOKENS) else "fp32",
            weight_layout=str(meta.get("weight_layout") or meta.get("layout_b") or "ND"),
            weight_scale_dtype=ws_dt,
            weight_scale_bytes=_scale_dtype_bytes(ws_dt) if ws_dt else 0,
            act_scale_dtype=as_dt,
        )
        return _make_op(
            family="gemm",
            shape_t=(m, n, k),
            flops=flops_v,
            matrix_flops=((eff_dt, flops_v),),
            hbm_bytes=mte2_b + mte3_b,
            mte2_bytes=mte2_b,
            mte3_bytes=mte3_b,
            precision_abi=pabi,
            recipe=canon_recipe,
            metadata=tuple(sorted(meta.items())),
        )

    if canon_fam == "grouped_gemm":
        m = _safe_int(node_shape.get("m")) or _safe_int(node_shape.get("tokens"))
        n = _safe_int(node_shape.get("n"))
        k = _safe_int(node_shape.get("k"))
        if m is None or n is None or k is None or m <= 0 or n <= 0 or k <= 0:
            return None
        declared_e = (
            _safe_int(node_shape.get("e"))
            or _safe_int(node_shape.get("experts"))
            or _safe_int(node_shape.get("num_experts"))
            or _safe_int(node_shape.get("matrix_groups"))
        )
        extra_attrs = node_extra.get("op_attrs") if isinstance(node_extra.get("op_attrs"), Mapping) else {}
        group_rows = _resolve_grouped_matmul_rows(
            m,
            (node_shape, node_doc, node_extra, extra_attrs, node_qmeta),
            declared_experts=declared_e,
        )
        experts = len(group_rows)
        active_groups = sum(1 for row_cnt in group_rows if row_cnt > 0)
        w_dt = _norm_dtype_token(node_dtypes.get("weight") or node_shape.get("weight_dtype") or eff_dt) or eff_dt
        out_dt = _norm_dtype_token(node_dtypes.get("output") or node_shape.get("output_dtype") or "bf16") or "bf16"
        ws_dt = _norm_dtype_token(
            node_dtypes.get("weight_scale")
            or node_shape.get("weight_scale")
            or node_qmeta.get("weight_scale_format")
            or node_qmeta.get("weight_scale_dtype")
        )
        as_dt = _norm_dtype_token(
            node_dtypes.get("act_scale")
            or node_shape.get("act_scale")
            or node_qmeta.get("act_scale_dtype")
            or node_qmeta.get("activation_scale_format")
        )
        mte2_b = float(m * k) * eb_f + float(active_groups * n * k) * float(dtype_bytes(w_dt))
        mte3_b = float(m * n) * float(dtype_bytes(out_dt))
        flops_v = _GEMM_FLOPS_PER_MAC * float(m * n * k)
        meta = dict(node_qmeta)
        for stale_key in _GROUPED_MOE_STALE_META_KEYS:
            meta.pop(stale_key, None)
        meta.update({
            "mode": ("gmm_swiglu_quant" if builder_lo == "grouped_matmul_swiglu_quant" else "grouped_gemm"),
            "m": m,
            "n": n,
            "k": k,
            "group_rows": group_rows,
            "matrix_group_rows": group_rows,
            "matrix_groups": experts,
            "num_experts": experts,
            "experts": experts,
            "dtype_a": eff_dt,
            "input_dtype": eff_dt,
            "input_format": eff_dt,
            "activation_format": eff_dt,
            "dtype_b": w_dt,
            "weight_dtype": w_dt,
            "weight_format": w_dt,
            "output_dtype": out_dt,
            "output_format": out_dt,
            "compute_dtype": eff_dt,
            "compute_format": eff_dt,
        })
        if ws_dt:
            meta["weight_scale_format"] = ws_dt
            meta["weight_scale_dtype"] = ws_dt
        if as_dt:
            meta["act_scale_dtype"] = as_dt
            meta["activation_scale_format"] = as_dt
        if uabi_raw:
            meta["native_kind"] = uabi_raw
        return _make_op(
            family="grouped_moe",
            shape_t=(m, n, k),
            flops=flops_v,
            matrix_flops=((eff_dt, flops_v),),
            hbm_bytes=mte2_b + mte3_b,
            mte2_bytes=mte2_b,
            mte3_bytes=mte3_b,
            recipe="grouped_moe",
            metadata=tuple(sorted(meta.items())),
        )

    if canon_fam in {"attention", "mla", "indexer", "recurrent_scan", "recurrent_local", "acceptance"}:
        return _build_standalone_complex_op_spec(
            canon_fam=canon_fam,
            canon_recipe=canon_recipe,
            builder_lo=builder_lo,
            node_shape=node_shape,
            node_dtypes=node_dtypes,
            node_qmeta=node_qmeta,
            eff_dt=eff_dt,
            eb_f=eb_f,
            uabi_raw=uabi_raw,
            make_op=_make_op,
        )

    base_op = _make_op(
        family=canon_fam,
        shape_t=(1, 1),
        recipe=canon_recipe,
        metadata=(("native_kind", uabi_raw),) if uabi_raw else (),
    )
    if builder_lo in _L1_SHAPE_ALIGN_ROUTING_BUILDERS:
        aligned = _align_l1_routing_op_spec(base_op, node_shape, eff_dt, eb_f, uabi_raw)
        return None if aligned is base_op else aligned
    if builder_lo in _L1_SHAPE_ALIGN_TOPK_BUILDERS:
        aligned = _align_l1_topk_op_spec(base_op, node_shape, eff_dt, eb_f, uabi_raw, builder_lo)
        return None if aligned is base_op else aligned
    if builder_lo in _L1_SHAPE_ALIGN_KV_SCATTER_BUILDERS or builder_lo == "indexer_quant_cache":
        aligned = _align_l1_kv_scatter_op_spec(base_op, None, node_shape, eff_dt, eb_f, builder_lo)
        return None if aligned is base_op else aligned
    if builder_lo in _L1_SHAPE_ALIGN_CAUSAL_CONV_BUILDERS:
        aligned = _align_l1_causal_conv_op_spec(base_op, node_shape, eff_dt, eb_f, builder_lo)
        return None if aligned is base_op else aligned
    if builder_lo in _L1_SHAPE_ALIGN_TRIL_BUILDERS:
        aligned = _align_l1_triangular_solve_op_spec(base_op, node_shape, eff_dt, eb_f)
        return None if aligned is base_op else aligned
    if builder_lo in _L1_SHAPE_ALIGN_ATTN_RES_BUILDERS:
        aligned = _align_l1_attn_res_op_spec(base_op, node_shape, eff_dt, eb_f, uabi_raw)
        return None if aligned is base_op else aligned
    if (
        (
            _ROTARY_MUL_ABI_TOKEN in uabi_raw.lower()
            or (
                builder_lo == "rotary_embedding"
                and uabi_raw.lower() not in _COMPOSITE_ROTARY_FALLBACK_ABIS
            )
        )
        and builder_lo in ROTARY_HEAD_CHECK_BUILDERS
    ):
        aligned = _align_l1_rotary_op_spec(
            base_op, rec, node_shape, eff_dt, eb_f, dtypes=node_dtypes,
        )
        if aligned is not base_op:
            return aligned

    t = _safe_int(node_shape.get("tokens")) or _safe_int(node_shape.get("m"))
    w = _safe_int(node_shape.get("width")) or _safe_int(node_shape.get("n"))
    if (t is None or w is None or t <= 0 or w <= 0) and _safe_int(node_shape.get("elements")):
        elems_raw = int(_safe_int(node_shape.get("elements")) or 0)
        if elems_raw > 0:
            t, w = 1, elems_raw
    if t is None or w is None or t <= 0 or w <= 0:
        return None
    elems = t * w
    payload = float(elems) * eb_f
    if builder_lo == "tensor_fill":
        mte2_b, mte3_b, vec_ops = 0.0, payload, float(elems)
    elif builder_lo == "tensor_copy":
        mte2_b, mte3_b, vec_ops = payload, payload, 0.0
    elif builder_lo == "dtype_cast":
        out_dt = _norm_dtype_token(node_dtypes.get("output") or node_shape.get("output_dtype") or "bf16") or "bf16"
        mte2_b, mte3_b, vec_ops = payload, float(elems) * float(dtype_bytes(out_dt)), float(elems)
    elif builder_lo in _L2_VECTOR_TWO_INPUT_BUILDERS:
        mte2_b, mte3_b, vec_ops = 2.0 * payload, payload, float(elems)
    else:
        mte2_b, mte3_b, vec_ops = payload, payload, float(elems)
    vec_meta: dict[str, Any] = {}
    if uabi_raw:
        vec_meta["native_kind"] = uabi_raw
    if canon_recipe == "attn_res_fwd":
        vb = max(
            1,
            _safe_int(node_shape.get("valid_blocks"))
            or _safe_int(node_shape.get("blocks"))
            or _safe_int(node_shape.get("capacity"))
            or 1,
        )
        cap = max(vb, _safe_int(node_shape.get("bank_capacity")) or _safe_int(node_shape.get("capacity")) or vb)
        vec_meta["capacity"] = cap
        vec_meta["bank_capacity"] = cap
        vec_meta["valid_blocks"] = vb
        vec_meta["valid_history"] = vb
        vec_meta["block_token_stride"] = cap * w
    return _make_op(
        family=canon_fam,
        shape_t=(t, w),
        hbm_bytes=mte2_b + mte3_b,
        mte2_bytes=mte2_b,
        mte3_bytes=mte3_b,
        vector_ops=vec_ops,
        recipe=canon_recipe,
        metadata=tuple(sorted(vec_meta.items())),
    )


def _row_op_spec(row: object) -> object | None:
    """Resolve the canonical ``LogicalOpNode`` carried by a live export/sequence row."""
    from types import SimpleNamespace

    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.schema.report import OperatorExportRow
    from mindie_agent.sim.schema.step import OperatorSequenceRow

    if isinstance(row, (OperatorExportRow, OperatorSequenceRow)):
        return row.logical_op.value if row.logical_op.present else None
    if isinstance(row, SimpleNamespace):
        logical = row.__dict__.get("logical_op")
        if isinstance(logical, Slot):
            logical = logical.value if logical.present else None
        if isinstance(logical, LogicalOpNode):
            return logical
        return None
    return None


def _build_standalone_l2_node_ops(
    node_ids: Sequence[str],
    timed_nodes: Sequence[Mapping[str, Any]],
    *,
    parsed: Any,
    ref: BoundReverseIndexRef,
    rec: BoundCampaignCase,
    all_spine_rows: Sequence[Any],
    eff_ranks_t: tuple[int, ...],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Resolve Path A standalone cold-HBM ``LogicalOpNode``s per timed node (reusing live templates when available)."""
    from dataclasses import replace as _dc_replace
    from types import SimpleNamespace

    is_joint = ref.motif.endswith("__joint") or any(
        str(n.get("kind") or "").lower() == "collective" for n in timed_nodes
    )
    pool_rows = [
        row for row in all_spine_rows
        if _row_op_spec(row) is not None
        and _l2_row_matches_context(
            row,
            ref,
            is_joint=is_joint,
            capture_mode=rec.case.capture_mode,
            participating_ranks=rec.case.participating_ranks,
            enforce_block_stage=False,
            enforce_layer=False,
        )
    ]
    node_ops: dict[str, Any] = {}
    matched_rows: dict[str, Any] = {}
    for nid, node_doc in zip(node_ids, timed_nodes, strict=True):
        best_row = None
        best_score: tuple[int, int, int, int] | None = None
        for row in pool_rows:
            sc = _l2_candidate_match_score(node_doc, row, ref.block_stage)
            if sc is not None and (best_score is None or sc > best_score):
                best_score = sc
                best_row = row
        if best_row is not None:
            from mindie_agent.sim.ir.logical_graph import LogicalOpNode
            from mindie_agent.sim.ir.total_values import Slot
            from mindie_agent.sim.schema.report import OperatorExportRow
            from mindie_agent.sim.schema.step import OperatorSequenceRow

            matched_node = _row_op_spec(best_row)
            if not isinstance(matched_node, LogicalOpNode):
                continue
            raw_op = _dc_replace(matched_node, op_id=f"l2.{nid}")
            raw_op, _aligned = _align_l2_node_op_spec(raw_op, node_doc)
            if eff_ranks_t:
                row_is_coll = (
                    _logical_link_bytes(raw_op) > 0.0
                    or is_collective_or_mc2("", "", _logical_family(raw_op))
                )
                if row_is_coll:
                    raw_op = _with_logical_rank_placement(raw_op, eff_ranks_t)
            node_ops[nid] = raw_op
            raw_stream = raw_op.stream if (isinstance(raw_op, LogicalOpNode) and raw_op.stream) else _row_stream(best_row)
            occ = best_row.occurrence if isinstance(best_row, (OperatorExportRow, OperatorSequenceRow)) else (
                best_row.__dict__.get("occurrence") if isinstance(best_row, SimpleNamespace) else None
            )
            matched_rows[nid] = SimpleNamespace(
                op_id=raw_op.op_id if isinstance(raw_op, LogicalOpNode) else f"l2.{nid}",
                family=_logical_family(raw_op),
                recipe=_logical_recipe(raw_op),
                link_bytes=_logical_link_bytes(raw_op),
                dur_us=0.0,
                l_star_lean_us=0.0,
                logical_op=Slot.of(raw_op),
                occurrence=occ,
                stream=raw_stream,
            )
            continue
        synth_op = _build_standalone_l2_op_spec(
            node_doc, nid=nid, parsed=parsed, ref=ref, eff_ranks_t=eff_ranks_t, rec=rec,
        )
        if synth_op is None:
            return None
        from mindie_agent.sim.ir.logical_graph import LogicalOpNode
        from mindie_agent.sim.ir.total_values import Slot
        from mindie_agent.sim.prediction.collectives.topology import Topology
        from mindie_agent.sim.schema.step import OpOccurrence

        synth_rep = int(ref.entry.replica)
        synth_stage = int(synth_op.stage) if isinstance(synth_op, LogicalOpNode) else 0
        exec_die_ranks = tuple(int(r) for r in Topology(parsed.machine, parsed.runtime.parallel).ranks(synth_rep, synth_stage))
        exec_rank = exec_die_ranks[0] if exec_die_ranks else 0
        node_ops[nid] = synth_op
        matched_rows[nid] = SimpleNamespace(
            op_id=synth_op.op_id,
            family=_logical_family(synth_op),
            recipe=_logical_recipe(synth_op),
            link_bytes=_logical_link_bytes(synth_op),
            dur_us=0.0,
            l_star_lean_us=0.0,
            logical_op=Slot.of(synth_op),
            occurrence=OpOccurrence(replica=synth_rep, stage=synth_stage, rank=exec_rank, op_id=synth_op.op_id),
            rank_group=exec_die_ranks,
            evaluated_ranks=(),
            stream=str(synth_op.stream or "main") if isinstance(synth_op, LogicalOpNode) else "main",
        )
    return node_ops, matched_rows


_STANDALONE_PARSED_CACHE: dict[tuple[str, int, int, int, int, float], Any] = {}
_STANDALONE_MC2_PARSED_CACHE: dict[tuple[str, int, int, int, int, tuple[int, ...], float], Any] = {}


def _build_standalone_parsed_for_ranks(
    sku: str,
    clk_mhz: float,
    ordered_ranks: Sequence[int] = (),
    *,
    parsed_cache: dict[tuple[str, int, int, int, int, float], Any] | None = None,
) -> Any:
    """Build clock-normalized standalone ``parsed`` dense carrier (``ep=1``) covering ``ordered_ranks``."""
    from mindie_agent.sim import compose_case, parse_case

    cache = _STANDALONE_PARSED_CACHE if parsed_cache is None else parsed_cache
    ranks_t = tuple(int(r) for r in ordered_ranks)
    parts = max(1, len(ranks_t))
    req_devices = max(parts, (max(ranks_t) + 1) if ranks_t else 1)
    if parts >= MIN_FABRIC_PARTICIPANTS:
        align = math.lcm(FABRIC_DEVICE_ALIGN, parts)
    elif req_devices >= MIN_FABRIC_PARTICIPANTS:
        align = FABRIC_DEVICE_ALIGN
    else:
        align = 1
    num_devices = max(1, ((req_devices + align - 1) // align) * align)
    use_tp = parts in {2, 4, 8}
    cfg_tp = parts if use_tp else 1
    cfg_dp = max(1, num_devices // cfg_tp)
    cfg_ep = 1
    clk_key = round(float(clk_mhz), CLOCK_GROUP_ROUND_DIGITS)
    cache_key = (sku, num_devices, cfg_tp, cfg_dp, cfg_ep, clk_key)
    if cache_key in cache:
        return cache[cache_key]
    raw = compose_case(
        "qwen3-32b",
        hardware=sku,
        tp=cfg_tp,
        dp=cfg_dp,
        ep=cfg_ep,
        pp=1,
        layers=1,
        num_devices=num_devices,
        prompt_tokens=DEFAULT_PROMPT_TOKENS,
        output_tokens=1,
        concurrency=1,
    )
    raw = apply_sku_observed_clock(raw, clk_key)
    parsed = parse_case(raw)
    cache[cache_key] = parsed
    return parsed


def _build_standalone_mc2_parsed_for_ranks(
    sku: str,
    clk_mhz: float,
    ordered_ranks: Sequence[int],
    *,
    parsed_cache: dict[tuple[str, int, int, int, int, tuple[int, ...], float], Any] | None = None,
) -> Any:
    """Build clock-normalized standalone MoE carrier with active EP group covering ``ordered_ranks``."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim import compose_case, parse_case
    from mindie_agent.sim.prediction.collectives.topology import Topology

    cache = _STANDALONE_MC2_PARSED_CACHE if parsed_cache is None else parsed_cache
    ranks_t = tuple(int(r) for r in ordered_ranks)
    parts = max(MIN_FABRIC_PARTICIPANTS, len(ranks_t))
    req_devices = max(parts, (max(ranks_t) + 1) if ranks_t else parts)
    align = math.lcm(FABRIC_DEVICE_ALIGN, parts)
    num_devices = max(parts, ((req_devices + align - 1) // align) * align)
    use_tp = parts in {2, 4, 8}
    cfg_tp = parts if use_tp else 1
    cfg_dp = max(1, num_devices // cfg_tp)
    cfg_ep = parts if (_MC2_CARRIER_EXPERTS % parts == 0) else 1
    clk_key = round(float(clk_mhz), CLOCK_GROUP_ROUND_DIGITS)
    cache_key = (sku, num_devices, cfg_tp, cfg_dp, cfg_ep, ranks_t, clk_key)
    if cache_key in cache:
        return cache[cache_key]
    raw = compose_case(
        _MC2_CARRIER_MODEL,
        hardware=sku,
        tp=cfg_tp,
        dp=cfg_dp,
        ep=cfg_ep,
        pp=1,
        layers=_MC2_CARRIER_LAYERS,
        num_devices=num_devices,
        prompt_tokens=DEFAULT_PROMPT_TOKENS,
        output_tokens=1,
        concurrency=1,
    )
    raw = apply_sku_observed_clock(raw, clk_key)
    parsed = parse_case(raw)
    if len(ranks_t) >= MIN_FABRIC_PARTICIPANTS:
        topo = Topology(parsed.machine, parsed.runtime.parallel)
        rep_idx, _ = _resolve_standalone_replica_for_rank(parsed, ranks_t[0], stage=0)
        default_ep_groups = tuple(topo.groups("ep", rep_idx, 0))
        if ranks_t not in default_ep_groups:
            new_par = _dc_replace(parsed.runtime.parallel, rank_table=(ranks_t,))
            new_rt = _dc_replace(parsed.runtime, parallel=new_par)
            parsed = _dc_replace(parsed, runtime=new_rt)
    cache[cache_key] = parsed
    return parsed


def _resolve_standalone_replica_for_rank(
    parsed: Any,
    target_rank: int,
    *,
    stage: int = 0,
) -> tuple[int, tuple[int, ...]]:
    """Return ``(replica, executed_ranks)`` on ``parsed`` owning physical die ``target_rank``."""
    from mindie_agent.sim.prediction.collectives.topology import Topology

    topo = Topology(parsed.machine, parsed.runtime.parallel)
    p = parsed.runtime.parallel
    dp_count = max(1, int(getattr(p, "dp", 1) or 1))
    tgt = int(target_rank)
    for rep in range(dp_count):
        rep_ranks = tuple(int(r) for r in topo.ranks(rep, stage))
        if tgt in rep_ranks:
            return rep, rep_ranks
    raise CampaignIntegrityError(
        f"standalone_rank_not_in_topology:target_rank={tgt}:dies={len(parsed.machine.dies)}"
    )


def _extract_executed_ranks_from_op_row(
    parsed: Any,
    op_spec: Any,
    op_row: Mapping[str, Any],
    *,
    fallback_replica: int = 0,
) -> tuple[int, tuple[int, ...]]:
    """Derive executed ``(replica, participating_ranks)`` strictly from execution evidence."""
    from mindie_agent.sim.prediction.collectives.topology import Topology

    exec_rep = int(fallback_replica)
    exec_stage = int(getattr(op_spec, "stage", 0) or 0)
    found_rs = False
    for svc_key in ("serviced", "declared_service"):
        svc = op_row.get(svc_key)
        if isinstance(svc, Mapping) and svc:
            for raw_k in svc:
                m_rs = _EXECUTED_REPLICA_STAGE_RE.search(str(raw_k))
                if m_rs is not None:
                    exec_rep = int(m_rs.group(1))
                    exec_stage = int(m_rs.group(2))
                    found_rs = True
                    break
        if found_rs:
            break
    eval_groups = op_row.get("evaluated_group_ranks")
    if isinstance(eval_groups, Sequence) and eval_groups and isinstance(eval_groups[0], Sequence):
        return exec_rep, tuple(int(r) for r in eval_groups[0])
    topo = Topology(parsed.machine, parsed.runtime.parallel)
    if _is_mc2_dispatch_combine_record(
        "",
        str(_extract_metadata_dict(op_spec).get("native_kind") or ""),
        _logical_family(op_spec),
    ):
        ep_groups = tuple(topo.groups("ep", exec_rep, exec_stage))
        if ep_groups:
            return exec_rep, tuple(int(r) for r in ep_groups[0])
    die_ranks = tuple(int(r) for r in topo.ranks(exec_rep, exec_stage))
    if not die_ranks:
        raise CampaignIntegrityError(f"standalone_executed_ranks_missing:replica={exec_rep}:stage={exec_stage}")
    return exec_rep, die_ranks


def _resolve_standalone_l2_executed_ranks(
    parsed: Any,
    matched_rows: Mapping[str, Any],
    *,
    fallback_replica: int = 0,
) -> tuple[int, ...]:
    """Collect ordered executed die/group ranks from standalone L2 replay evidence."""
    from mindie_agent.sim.prediction.collectives.topology import Topology

    topo = Topology(parsed.machine, parsed.runtime.parallel)
    ordered: list[int] = []
    seen: set[int] = set()
    for row in matched_rows.values():
        eval_r = getattr(row, "evaluated_ranks", ()) or ()
        if eval_r:
            ranks_src = tuple(int(r) for r in eval_r)
        else:
            occ = getattr(row, "occurrence", None)
            rep = int(occ.replica) if occ is not None else int(fallback_replica)
            stg = int(occ.stage) if occ is not None else 0
            rg = getattr(row, "rank_group", ()) or ()
            ranks_src = tuple(int(r) for r in rg) if rg else tuple(int(r) for r in topo.ranks(rep, stg))
        for rk in ranks_src:
            if rk not in seen:
                seen.add(rk)
                ordered.append(rk)
    if ordered:
        return tuple(ordered)
    return tuple(int(r) for r in topo.ranks(int(fallback_replica), 0))


def _replay_l2_with_fallback(
    parsed: Any,
    rec: BoundCampaignCase,
    ref: BoundReverseIndexRef,
    node_ids: Sequence[str],
    timed_nodes: Sequence[Mapping[str, Any]],
    bench_edges: Sequence[tuple[str, str]],
    node_ops: dict[str, Any],
    matched: dict[str, Any],
    *,
    clock_op: str,
    eff_ranks_t: tuple[int, ...],
    any_aligned: bool,
) -> tuple[float, float, dict[str, Any]] | None:
    """Execute L2 DAG cold replay with clean standalone fallback when cell topology mismatches."""
    from types import SimpleNamespace

    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.collectives.topology import Topology
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.schema.step import OpOccurrence

    def _run(
        eval_p: Any,
        cur_ops: Mapping[str, Any],
        cur_matched: Mapping[str, Any],
        force_lstar: bool,
        *,
        eval_replica: int,
    ) -> tuple[float, float]:
        if eval_p is not None and all(op is not None for op in cur_ops.values()):
            pred_v, _ = replay_l2_execution_graph(
                eval_p,
                node_ids,
                bench_edges,
                cur_ops,
                clock_operator=clock_op,
                replica=eval_replica,
            )
        else:
            dur_specs = [
                {
                    "node_id": nid,
                    "dur_us": max(0.0, float(cur_matched[nid].dur_us)),
                    "engine": _infer_row_engine_key(cur_matched[nid]),
                }
                for nid in node_ids
            ]
            pred_v, _ = replay_l2_engine_schedule(dur_specs, bench_edges, clock_operator=clock_op)
        need_ls = (
            eval_p is not None
            and all(op is not None for op in cur_ops.values())
            and (
                force_lstar
                or any(float(getattr(cur_matched[nid], "l_star_lean_us", 0.0) or 0.0) <= 0.0 for nid in node_ids)
            )
        )
        comp_ls: dict[str, float] = {}
        comp_ranks: dict[str, tuple[int, ...]] = {}
        if need_ls:
            comp_ls, comp_ranks = _compute_batch_l_star_and_ranks(
                eval_p,
                [(nid, cur_ops[nid]) for nid in node_ids],
                replica=eval_replica,
            )
            for nid, rks in comp_ranks.items():
                if nid in cur_matched and hasattr(cur_matched[nid], "evaluated_ranks"):
                    cur_matched[nid].evaluated_ranks = rks
        ls_specs = [
            {
                "node_id": nid,
                "dur_us": max(
                    0.0,
                    float(comp_ls[nid] if nid in comp_ls else cur_matched[nid].l_star_lean_us),
                ),
                "engine": _infer_row_engine_key(cur_matched[nid]),
            }
            for nid in node_ids
        ]
        ls_v, _ = replay_l2_engine_schedule(ls_specs, bench_edges, clock_operator=clock_op)
        return pred_v, ls_v

    try:
        pred_us, lstar_us = _run(parsed, node_ops, matched, any_aligned, eval_replica=int(ref.entry.replica))
        return pred_us, lstar_us, matched
    except (ModelingError, ValueError):
        if parsed is None:
            return None
    # Standalone topology-normalized cold replay (never bypasses causal_conflict).
    fb_ranks = eff_ranks_t or tuple(
        int(r) for r in (rec.canonical_key.ordered_rank_placement.value_or(()) or rec.case.participating_ranks or (0,))
    )
    fb_parsed = _build_standalone_parsed_for_ranks(
        rec.canonical_key.sku,
        rec.normalized_clock_mhz,
        fb_ranks,
    )
    fb_replica, fb_die_ranks = _resolve_standalone_replica_for_rank(
        fb_parsed, fb_ranks[0] if fb_ranks else 0, stage=0,
    )
    fb_topo = Topology(fb_parsed.machine, fb_parsed.runtime.parallel)
    fb_ops: dict[str, Any] = {}
    fb_matched: dict[str, Any] = {}
    for nid, node_doc in zip(node_ids, timed_nodes, strict=True):
        synth = _build_standalone_l2_op_spec(
            node_doc, nid=nid, parsed=fb_parsed, ref=ref, eff_ranks_t=eff_ranks_t, rec=rec,
        )
        if synth is None:
            return None
        synth_stage = int(synth.stage)
        node_die_ranks = tuple(int(r) for r in fb_topo.ranks(fb_replica, synth_stage)) or fb_die_ranks
        fb_ops[nid] = synth
        fb_matched[nid] = SimpleNamespace(
            op_id=synth.op_id,
            family=_logical_family(synth),
            recipe=_logical_recipe(synth),
            link_bytes=_logical_link_bytes(synth),
            dur_us=0.0,
            l_star_lean_us=0.0,
            logical_op=Slot.of(synth),
            occurrence=OpOccurrence(replica=fb_replica, stage=synth_stage, rank=node_die_ranks[0], op_id=synth.op_id),
            rank_group=node_die_ranks,
            evaluated_ranks=(),
            stream=str(synth.stream or "main"),
        )
    try:
        pred_us, lstar_us = _run(fb_parsed, fb_ops, fb_matched, True, eval_replica=fb_replica)
    except (ModelingError, ValueError):
        return None
    return pred_us, lstar_us, fb_matched


def _replay_l2_subgraph_with_rows(
    rec: BoundCampaignCase,
    ref: BoundReverseIndexRef,
    ops_by_id: Mapping[str, Any],
    bundle_ops: Sequence[Any],
    cell_l1_for_stage: Sequence[BoundReverseIndexRef],
    *,
    parsed: Any | None = None,
) -> tuple[float, float, dict[str, Any]] | None:
    """Replay L2 DAG through cold-entry ``Execution`` / ``Engine`` with unique ``OpOccurrence`` join."""
    ck = rec.canonical_key
    timed_nodes = ck.timed_nodes.value_or(())
    if not timed_nodes:
        return None
    node_ids = [str(n.get("node_id") or "").strip() for n in timed_nodes]
    if any(not nid for nid in node_ids) or len(set(node_ids)) != len(node_ids):
        return None
    if rec.case.timed_nodes and tuple(rec.case.timed_nodes) != tuple(node_ids):
        return None
    bench_edges = _extract_edges(ck.edges.value_or(None))
    bench_reach = _compute_dag_transitive_closure(node_ids, bench_edges)
    if bench_reach is None:
        return None
    clock_op = str(rec.case.clock_operator or SIM_CLOCK_OPERATOR).strip().lower()
    if clock_op not in SUPPORTED_CLOCK_OPERATORS:
        return None

    is_joint = ref.motif.endswith("__joint") or any(
        str(n.get("kind") or "").lower() == "collective" for n in timed_nodes
    )
    all_spine_rows: list[Any] = []
    seen_all: set[Any] = set()
    for row in bundle_ops:
        rkey = _row_occ_key(row)
        if rkey not in seen_all:
            seen_all.add(rkey)
            all_spine_rows.append(row)
    for l1_ref in cell_l1_for_stage:
        row = _resolve_l1_op_row(l1_ref, ops_by_id)
        if row is not None:
            rkey = _row_occ_key(row)
            if rkey not in seen_all:
                seen_all.add(rkey)
                all_spine_rows.append(row)

    spine_reach = _compute_spine_transitive_closure(all_spine_rows)
    matched: dict[str, Any] | None = None
    search_scopes: list[tuple[bool, bool]] = [(True, True)]
    if ref.block_stage and ref.block_stage != "embed_logits_block":
        search_scopes.append((False, True))
        if ref.native_layer_explicit:
            search_scopes.append((False, False))
    for enforce_stage, enforce_layer in search_scopes:
        cand_rows = [
            row for row in all_spine_rows
            if _l2_row_matches_context(
                row,
                ref,
                is_joint=is_joint,
                capture_mode=rec.case.capture_mode,
                participating_ranks=rec.case.participating_ranks,
                enforce_block_stage=enforce_stage,
                enforce_layer=enforce_layer,
            )
        ]
        if len(cand_rows) < len(timed_nodes):
            continue
        matched, causal_conflict = _resolve_unique_l2_assignment_with_status(
            node_ids, timed_nodes, bench_reach, cand_rows, spine_reach, ref.block_stage,
        )
        if causal_conflict:
            return None
        if matched is not None:
            break

    eff_ranks_t = (
        tuple(int(r) for r in (ck.ordered_rank_placement.value_or(()) or rec.case.participating_ranks))
        if (is_joint and len(ck.ordered_rank_placement.value_or(()) or rec.case.participating_ranks) >= MIN_FABRIC_PARTICIPANTS)
        else ()
    )
    any_aligned = False
    node_by_id = dict(zip(node_ids, timed_nodes, strict=True))
    node_ops: dict[str, Any] = {}
    if matched is not None:
        for nid in node_ids:
            raw_op = _row_op_spec(matched[nid])
            if raw_op is not None:
                raw_op, was_aligned = _align_l2_node_op_spec(raw_op, node_by_id[nid])
                if was_aligned:
                    any_aligned = True
                if eff_ranks_t:
                    row_is_coll = (
                        _logical_link_bytes(raw_op) > 0.0
                        or is_collective_or_mc2("", "", _logical_family(raw_op))
                    )
                    if row_is_coll:
                        raw_op = _with_logical_rank_placement(raw_op, eff_ranks_t)
            node_ops[nid] = raw_op
    elif parsed is not None:
        standalone = _build_standalone_l2_node_ops(
            node_ids,
            timed_nodes,
            parsed=parsed,
            ref=ref,
            rec=rec,
            all_spine_rows=all_spine_rows,
            eff_ranks_t=eff_ranks_t,
        )
        if standalone is None:
            return None
        node_ops, matched = standalone
        any_aligned = True
    else:
        return None

    return _replay_l2_with_fallback(
        parsed,
        rec,
        ref,
        node_ids,
        timed_nodes,
        bench_edges,
        node_ops,
        matched,
        clock_op=clock_op,
        eff_ranks_t=eff_ranks_t,
        any_aligned=any_aligned,
    )


def _replay_l2_subgraph(
    rec: BoundCampaignCase,
    ref: BoundReverseIndexRef,
    ops_by_id: Mapping[str, Any],
    bundle_ops: Sequence[Any],
    cell_l1_for_stage: Sequence[BoundReverseIndexRef],
) -> tuple[float, float] | None:
    """Replay L2 gold DAG strictly by joining timed nodes to unique live occurrences."""
    res = _replay_l2_subgraph_with_rows(rec, ref, ops_by_id, bundle_ops, cell_l1_for_stage)
    if res is None:
        return None
    pred_us, lstar_us, _matched = res
    return pred_us, lstar_us


def _lower_step_without_structure(
    parsed: Any,
    sreq: Any,
    *,
    scenario_contract: Any,
    runtime_quant_plan: Any,
    stack_lowering_plan: Any,
) -> Any:
    """Lower through the Hub with lazy structure export."""
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.schema.step import LoweringRequest

    step_slot = sreq if isinstance(sreq, Slot) else Slot.of(sreq)
    return CanonicalOriginSpine(parsed).lower(
        parsed, LoweringRequest(step=step_slot), scenario_contract=scenario_contract,
        runtime_quant_plan=runtime_quant_plan, stack_lowering_plan=stack_lowering_plan,
    )


def _compute_op_row_l_star_us(
    parsed: Any,
    op_spec: Any,
    op_row: Mapping[str, Any],
    *,
    replica: int = 0,
) -> float:
    """Compute exact physical ``L*`` (us) for one ``operator_costs`` row with 0.0 bundle drift."""
    from fractions import Fraction

    from mindie_agent.sim.public.origin import (
        _HOST_RC_PIPE_PREFIX,
        _HOST_SOLO_D2H_PREFIX,
        _HOST_SOLO_H2D_PREFIX,
        NS_PER_SECOND,
        NS_PER_US,
        _die_peaks_for_stage,
        _replay_resource_demands_ns,
    )
    from mindie_agent.sim.schema.step import inward_floor_ns

    bound_ms = op_row.get("transport_bound_ms")
    svc = op_row.get("declared_service") or op_row.get("serviced") or {}
    agg: dict[str, float] = {}
    if isinstance(svc, Mapping):
        for raw_k, raw_v in svc.items():
            base = str(raw_k).split("@", 1)[0].strip().lower()
            agg[base] = agg.get(base, 0.0) + float(raw_v or 0.0)
    stage = int(getattr(op_spec, "stage", 0) or 0)
    peaks = _die_peaks_for_stage(parsed, stage, int(replica))
    hbm_read = agg.get("hbm_read_bytes", 0.0) + agg.get("hbm_read", 0.0)
    hbm_write = agg.get("hbm_write_bytes", 0.0) + agg.get("hbm_write", 0.0)
    if hbm_read == 0.0 and hbm_write == 0.0:
        hbm_read = agg.get("memory", 0.0) + agg.get("hbm", 0.0)
    solo_h2d = 0.0
    solo_d2h = 0.0
    rc_h2d = 0.0
    rc_d2h = 0.0
    ns_solo_h2d = f":{_HOST_SOLO_H2D_PREFIX}"
    ns_solo_d2h = f":{_HOST_SOLO_D2H_PREFIX}"
    ns_rc_prefix = f":{_HOST_RC_PIPE_PREFIX}"
    for base, amt in agg.items():
        if amt <= 0.0:
            continue
        if base.startswith(_HOST_SOLO_H2D_PREFIX) or ns_solo_h2d in base:
            solo_h2d = max(solo_h2d, amt)
        elif base.startswith(_HOST_SOLO_D2H_PREFIX) or ns_solo_d2h in base:
            solo_d2h = max(solo_d2h, amt)
        elif base.startswith(_HOST_RC_PIPE_PREFIX) or ns_rc_prefix in base:
            rc_dir = base.rsplit(":", 1)[-1]
            if rc_dir == "h2d":
                rc_h2d = max(rc_h2d, amt)
            elif rc_dir == "d2h":
                rc_d2h = max(rc_d2h, amt)
    h2d_bytes = max(agg.get("h2d", 0.0) + agg.get("pcie_h2d", 0.0), solo_h2d)
    d2h_bytes = max(agg.get("d2h", 0.0) + agg.get("pcie_d2h", 0.0), solo_d2h)
    act_dt = str(getattr(parsed.model, "activation_dtype", None) or "bf16")
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode

    eff_dt = _logical_dtype(op_spec, act_dt)
    eff_link_bytes = _logical_link_bytes(op_spec)
    eff_recipe = _logical_recipe(op_spec).strip()
    raw_mf = (
        op_spec.execution.lowering.resource_work.value.aic_flops
        if isinstance(op_spec, LogicalOpNode) and op_spec.execution.lowering.resource_work.present
        else ()
    )
    if eff_link_bytes <= 0.0:
        eff_link_bytes = float(agg.get("link", 0.0) or 0.0)
    if (
        eff_recipe == _MC2_FULLMESH_RECIPE
        and eff_link_bytes > 0.0
    ):
        op_meta = _extract_metadata_dict(op_spec)
        mc2_phase = op_meta.get("mc2_phase")
        ep_size = (
            _safe_int(mc2_phase.get("ep"))
            if isinstance(mc2_phase, Mapping)
            else None
        ) or _safe_int(op_meta.get("comm_group_size")) or _safe_int(op_meta.get("ep_size")) or 1
        if ep_size >= MIN_FABRIC_PARTICIPANTS:
            eff_link_bytes = eff_link_bytes / float(ep_size - 1)
    mf_pairs = (
        tuple((str(k), float(v)) for k, v in raw_mf.items())
        if isinstance(raw_mf, Mapping)
        else tuple((str(k), float(v)) for k, v in raw_mf)
    )
    dem, _ = _replay_resource_demands_ns(
        flops=agg.get("cube", 0.0) + agg.get("matrix", 0.0) + agg.get("flops", 0.0),
        vector_ops=agg.get("vector", 0.0) + agg.get("vector_ops", 0.0),
        hbm_read=hbm_read,
        hbm_write=hbm_write,
        link_bytes=eff_link_bytes,
        dtype=eff_dt,
        peaks=peaks,
        matrix_flops=mf_pairs,
        transport_bound_ms=bound_ms,
        transport_obligations=op_row.get("transport_obligations"),
        h2d_bytes=h2d_bytes,
        d2h_bytes=d2h_bytes,
    )
    max_ns = max((int(v) for v in dem.values()), default=0)
    for rc_bytes_val, rate_key in (
        (rc_h2d, "h2d_rc_physical_ceiling_bps"),
        (rc_d2h, "d2h_rc_physical_ceiling_bps"),
    ):
        rc_rate = float(peaks.get(rate_key, 0.0) or 0.0)
        if rc_bytes_val > 0.0 and rc_rate > 0.0:
            rc_ns = inward_floor_ns(Fraction(rc_bytes_val) * NS_PER_SECOND / Fraction(rc_rate))
            if rc_ns > max_ns:
                max_ns = rc_ns
    return float(max_ns) / float(NS_PER_US)


def _compute_batch_l_star_and_ranks(
    parsed: Any,
    named_ops: Sequence[tuple[str, Any]],
    *,
    replica: int = 0,
) -> tuple[dict[str, float], dict[str, tuple[int, ...]]]:
    """Compute exact per-node ``L*`` (us) and executed ranks via one cold ``operator_costs`` call."""
    from mindie_agent.sim import operator_costs

    if not named_ops:
        return {}, {}
    rep_i = int(replica)
    oc = operator_costs(parsed, [op for _, op in named_ops], replica=rep_i)
    op_rows = oc.get("operators") or ()
    out_ls: dict[str, float] = {}
    out_ranks: dict[str, tuple[int, ...]] = {}
    for (nid, op), op_row in zip(named_ops, op_rows, strict=True):
        exec_rep, exec_ranks = _extract_executed_ranks_from_op_row(
            parsed, op, op_row, fallback_replica=rep_i,
        )
        out_ls[nid] = _compute_op_row_l_star_us(parsed, op, op_row, replica=exec_rep)
        out_ranks[nid] = exec_ranks
    return out_ls, out_ranks


def _compute_batch_l_star_us(
    parsed: Any,
    named_ops: Sequence[tuple[str, Any]],
    *,
    replica: int = 0,
) -> dict[str, float]:
    """Compute exact per-node ``L*`` (us) for matched L2 ops via one cold ``operator_costs`` call."""
    out_ls, _ = _compute_batch_l_star_and_ranks(parsed, named_ops, replica=replica)
    return out_ls


def _lower_case_ops_for_replicas(
    parsed: Any,
    sreq: Any,
    needed_replicas: set[int] | frozenset[int] | None = None,
) -> tuple[list[Any], Any]:
    """Lower ``parsed`` via ``PredictionSpine`` for only ``needed_replicas`` (no whole-cell run_step)."""
    from types import SimpleNamespace

    from mindie_agent.sim.compose.runtime import resolve_step_contracts
    from mindie_agent.sim.export.kernel_catalog import (
        _resolve_arch_family,
        extract_layer_index,
        resolve_ascend_kernel_identity,
    )
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.collectives.topology import Topology
    from mindie_agent.sim.prediction.results import resolve_operator_kernel_binding
    from mindie_agent.sim.public.reporting import _distinct_cohort_workloads
    from mindie_agent.sim.schema.step import OpOccurrence

    cohort_workloads = _distinct_cohort_workloads(parsed, sreq)
    selected_targets: list[tuple[Any, Any, set[int] | None]] = []
    if cohort_workloads:
        for grp, c_case, c_req in cohort_workloads:
            grp_set = {int(r) for r in grp}
            if needed_replicas is None or (grp_set & set(needed_replicas)):
                sub_reps = (grp_set & set(needed_replicas)) if needed_replicas is not None else grp_set
                selected_targets.append((c_case, c_req, sub_reps))
        if not selected_targets:
            grp0, c_case0, c_req0 = cohort_workloads[0]
            selected_targets.append((c_case0, c_req0, {int(r) for r in grp0}))
    else:
        selected_targets.append((parsed, sreq, set(needed_replicas) if needed_replicas is not None else None))

    rows: list[Any] = []
    eff_case_out = parsed
    for eval_case, req, rep_filter in selected_targets:
        sc, qp, lp = resolve_step_contracts(eval_case, req)
        prep = _lower_step_without_structure(
            eval_case,
            req,
            scenario_contract=sc,
            runtime_quant_plan=qp,
            stack_lowering_plan=lp,
        )
        eff_case = prep.case
        eff_case_out = eff_case
        topo = Topology(eff_case.machine, eff_case.runtime.parallel)
        arch = _resolve_arch_family(eff_case)
        lp_by_idx = {i: plan for i, plan in enumerate(eff_case.model.layer_plans)}
        act_dt = str(getattr(eff_case.model, "activation_dtype", None) or "bf16")
        impl_cache: dict[tuple[Any, ...], str] = {}
        for raw_rep, r_nodes in prep.graph.executable_nodes:
            rep = int(raw_rep)
            if rep_filter is not None and rep not in rep_filter:
                continue
            occ_by_id: dict[str, OpOccurrence] = {}
            rks_by_id: dict[str, tuple[int, ...]] = {}
            for op in r_nodes:
                if op.op_id == "iteration_input":
                    continue
                stg = int(op.stage)
                rks = tuple(int(r) for r in topo.ranks(rep, stg))
                rk = rks[0] if rks else 0
                occ_by_id[op.op_id] = OpOccurrence(replica=rep, stage=stg, rank=rk, op_id=op.op_id)
                rks_by_id[op.op_id] = rks
            for op in r_nodes:
                if op.op_id == "iteration_input":
                    continue
                occ = occ_by_id[op.op_id]
                dep_ids = dict.fromkeys((*op.data_deps, *op.control_deps, *(p for _, p, _ in op.input_producers)))
                preds = tuple(occ_by_id[d] for d in dep_ids if d in occ_by_id)
                layer_idx = extract_layer_index(op.op_id, op.layer_idx)
                meta = _extract_metadata_dict(op)
                op_fam = _logical_family(op)
                op_rec = _logical_recipe(op)
                op_shape = _logical_shape(op)
                mscope = str(meta.get("model_scope") or ("draft" if op.op_id.startswith("draft") else "target"))
                eff_dt = _logical_dtype(op, default="") or str(meta.get("activation_format") or meta.get("input_format") or act_dt)
                lplan = lp_by_idx.get(layer_idx) if (mscope == "target" and layer_idx is not None) else None
                kb = resolve_operator_kernel_binding(op, family=op_fam, implementation="", arch_family=arch)
                kb_id = kb.kernel_id if kb is not None else ""
                cache_key = (
                    op_fam, op_rec, op_shape, eff_dt,
                    id(lplan), kb_id, str(meta.get("native_kind") or ""),
                    str(meta.get("implementation") or ""),
                )
                impl = impl_cache.get(cache_key)
                if impl is None:
                    try:
                        desc = resolve_ascend_kernel_identity(
                            op.op_id, op, op_fam, op_rec, op_shape, eff_dt,
                            eff_case, lplan, (), kernel_binding=kb,
                        )
                        impl = str(desc.ascend_kernel or "")
                    except Exception:
                        impl = str(kb_id or meta.get("implementation") or meta.get("native_kind") or op_rec or "")
                    impl_cache[cache_key] = impl
                rows.append(SimpleNamespace(
                    op_id=op.op_id,
                    family=op_fam,
                    recipe=op_rec,
                    layer=layer_idx,
                    model_scope=mscope,
                    submodule=str(meta.get("structure_block") or meta.get("submodule") or ""),
                    implementation=impl,
                    program_implementation=str(meta.get("program_implementation") or meta.get("native_kind") or ""),
                    link_bytes=_logical_link_bytes(op),
                    dur_us=0.0,
                    l_star_lean_us=0.0,
                    logical_op=Slot.of(op),
                    occurrence=occ,
                    rank_group=rks_by_id[op.op_id],
                    predecessors=preds,
                    stream=str(op.stream or "main"),
                ))
    return rows, eff_case_out


def _evaluate_canonical_step(parsed: Any, request: Any) -> Any:
    from mindie_agent.sim.public.api_support import compile_origin_step

    spine, _, _, plan = compile_origin_step(parsed, request)
    return spine.evaluate(plan, request.scope)


def _eval_case_bundle_fast(parsed: Any, sreq: Any) -> Any:
    """Project the canonical evaluated step for the verifier's declared boundary."""
    from mindie_agent.sim.public.reporting import build_export_bundle

    return build_export_bundle(parsed, request=sreq, apply_target_envelope=False)


def _resolve_record_graph_capture(
    cell_meta: Mapping[str, Any], rec: BoundCampaignCase | Mapping[str, Any],
) -> str | None:
    """Resolve explicit ``graph_capture_mode`` per record (never silently default to ``full``)."""
    raw_cap = rec.case.capture_mode if isinstance(rec, BoundCampaignCase) else rec.get("capture_mode")
    cap = str(raw_cap or "").strip().lower()
    raw_gmode = str(cell_meta.get("graph_mode") or "").strip().lower()
    if cap == "eager":
        return "none"
    if cap == "aclgraph":
        if raw_gmode and raw_gmode not in {"eager", "none"}:
            return raw_gmode
        return "full"
    if raw_gmode:
        return "none" if raw_gmode in {"eager", "none"} else raw_gmode
    return None


def _resolve_live_row_ranks(
    row: Any,
    ref: BoundReverseIndexRef,
    parsed: Any,
    *,
    is_collective: bool,
    requested_ranks: Sequence[int] = (),
) -> tuple[int, ...]:
    """Resolve live participating ranks for an evaluated L1/L2 row from ``OpOccurrence`` / ``Topology``."""
    occ = getattr(row, "occurrence", None)
    if ref.entry.rank.present and _row_matches_rank(row, ref.entry.rank.value):
        row_rank = ref.entry.rank.value
    elif len(requested_ranks) == 1 and _row_matches_rank(row, int(requested_ranks[0])):
        row_rank = int(requested_ranks[0])
    elif occ is not None and occ.rank is not None:
        row_rank = int(occ.rank)
    else:
        row_rank = ref.entry.rank.value if ref.entry.rank.present else 0
    if not is_collective:
        if ref.entry.rank.present and _row_matches_rank(row, ref.entry.rank.value):
            return (ref.entry.rank.value,)
        if len(requested_ranks) == 1 and (
            not ref.entry.rank.present or _row_matches_rank(row, int(requested_ranks[0]))
        ):
            return (int(requested_ranks[0]),)
        return (row_rank,)
    meta = _extract_metadata_dict(_row_op_spec(row))
    for key in ("ordered_rank_placement", "group_ranks"):
        raw = meta.get(key)
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and raw:
            return tuple(int(r) for r in raw)
    axis = str(meta.get("group_axis") or meta.get("comm_axis") or "").strip()
    if axis and parsed is not None:
        from mindie_agent.sim.prediction.collectives.topology import Topology

        topo = Topology(parsed.machine, parsed.runtime.parallel)
        rep = int(occ.replica) if occ is not None else int(ref.entry.replica)
        stg = int(occ.stage) if occ is not None else 0
        try:
            groups = tuple(topo.groups(axis, rep, stg, metadata=meta))
        except Exception:
            groups = ()
        for grp in groups:
            if row_rank in grp:
                return tuple(int(r) for r in grp)
        if groups:
            return tuple(int(r) for r in groups[0])
    return (row_rank,)


def _resolve_l2_matched_ranks(
    matched_rows: Mapping[str, Any],
    ref: BoundReverseIndexRef,
    parsed: Any,
    *,
    requested_ranks: Sequence[int] = (),
) -> tuple[int, ...]:
    """Collect ordered participating ranks across all matched occurrences in an L2 subgraph."""
    ordered: list[int] = []
    seen: set[int] = set()
    for row in matched_rows.values():
        is_coll = (
            float(getattr(row, "link_bytes", 0.0) or 0.0) > 0.0
            or is_collective_or_mc2("", "", str(getattr(row, "family", "") or ""))
        )
        for rk in _resolve_live_row_ranks(
            row, ref, parsed, is_collective=is_coll, requested_ranks=requested_ranks,
        ):
            if rk not in seen:
                seen.add(rk)
                ordered.append(rk)
    return tuple(ordered) if ordered else (ref.entry.rank.value_or(0),)


def _evaluate_l1_cold_standalone(
    parsed: Any,
    row: Any,
    *,
    ordered_ranks: Sequence[int] | None = None,
    rec: BoundCampaignCase | None = None,
) -> tuple[float, float, tuple[str, ...], tuple[int, ...]]:
    """Evaluate one L1 ``LogicalOpNode`` (or composite fallback sequence) standalone via cold ``operator_costs``."""
    from mindie_agent.sim import operator_costs

    op_spec = _row_op_spec(row)
    if op_spec is None:
        return float(row.dur_us), float(row.l_star_lean_us), (), ()
    comp_ops = _build_composite_l1_op_sequence(op_spec, rec)
    if comp_ops:
        occ = getattr(row, "occurrence", None)
        rep = int(occ.replica) if occ is not None else 0
        comp_pred_us = 0.0
        comp_l_star_us = 0.0
        comp_mods: list[str] = []
        comp_ok = True
        for sub_op in comp_ops:
            res, sub_mods = _trace_entered_operator_modules(
                REPO_ROOT,
                lambda op=sub_op: operator_costs(parsed, [op]),
            )
            comp_mods.extend(sub_mods)
            op_rows = res.get("operators") or ()
            if len(op_rows) != 1:
                comp_ok = False
                break
            comp_pred_us += float(op_rows[0]["duration_ms"]) * US_PER_MS
            comp_l_star_us += _compute_op_row_l_star_us(parsed, sub_op, op_rows[0], replica=rep)
        if comp_ok:
            return comp_pred_us, comp_l_star_us, tuple(dict.fromkeys(comp_mods)), ()
    eval_op = _align_l1_op_spec_to_executed_shape(op_spec, rec)
    ranks_t: tuple[int, ...] = ()
    if ordered_ranks and len(ordered_ranks) >= MIN_FABRIC_PARTICIPANTS:
        ranks_t = tuple(int(r) for r in ordered_ranks)
        eval_op = _with_logical_rank_placement(eval_op, ranks_t)
    res, entered_mods = _trace_entered_operator_modules(
        REPO_ROOT,
        lambda: operator_costs(parsed, [eval_op]),
    )
    op_rows = res.get("operators") or ()
    if len(op_rows) == 1:
        op_row = op_rows[0]
        pred_us = float(op_row["duration_ms"]) * US_PER_MS
        occ = getattr(row, "occurrence", None)
        rep = int(occ.replica) if occ is not None else 0
        l_star_us = _compute_op_row_l_star_us(parsed, eval_op, op_row, replica=rep)
        if l_star_us <= 0.0 and float(getattr(row, "l_star_lean_us", 0.0) or 0.0) > 0.0:
            l_star_us = float(row.l_star_lean_us)
        eval_groups = op_row.get("evaluated_group_ranks")
        live_ranks: tuple[int, ...] = ()
        if isinstance(eval_groups, Sequence) and eval_groups and isinstance(eval_groups[0], Sequence):
            live_ranks = tuple(int(r) for r in eval_groups[0])
        elif ranks_t:
            live_ranks = ranks_t
        return pred_us, l_star_us, entered_mods, live_ranks
    return float(row.dur_us), float(row.l_star_lean_us), entered_mods, ranks_t


def _evaluate_single_cell_ref(
    ref: BoundReverseIndexRef,
    *,
    rec: BoundCampaignCase,
    fspec: FrozenTargetSpec,
    step_params: CellStepParams,
    ops_by_id: Mapping[str, Any],
    lowered_ops: Sequence[Any],
    l1_by_stage: Mapping[tuple[str, int | None, str], Sequence[BoundReverseIndexRef]],
    eval_parsed: Any,
    obs_clk: float,
    nom: Any,
    out_samples: list[ScoredSample],
    errors: list[str],
    mismatches: list[dict[str, Any]],
) -> None:
    """[Cohesive-Pipeline] Evaluate one L1/L2 ref in isolation so a single ref fault never drops sibling refs."""
    ck = rec.canonical_key
    case_rec = rec.case
    shape = _case_shape(rec)
    entered_mods: tuple[str, ...] = ()
    if ref.level == "L1":
        row = _resolve_l1_op_row(ref, ops_by_id)
        if row is None:
            errors.append(f"unmatched_op_id:{ref.entry.cell_id}:{ref.entry.op_id}:{ref.case_id}")
            return
        impl_name = str(row.implementation or "")
        prog_impl = _extract_program_implementation(row)
        mismatch = detect_benchmark_contract_mismatch(rec, row, step_params)
        if mismatch is not None:
            m_reason, m_detail = mismatch
            if not (m_reason == MISMATCH_SHAPE and _can_rebind_shape_only_l1(rec, row)):
                mismatches.append({
                    "case_id": case_rec.case_id,
                    "cell_id": ref.entry.cell_id,
                    "op_id": ref.entry.op_id,
                    "sku": ck.sku,
                    "bench_builder": ck.bench_builder,
                    "upstream_abi": ck.upstream_abi,
                    "sim_implementation": impl_name,
                    "reason": m_reason,
                    "detail": m_detail,
                })
                return
        canon_family = fspec.family or str(
            row.family or BENCH_BUILDER_FAMILY_FALLBACK.get(ck.bench_builder, ck.bench_builder)
        )
        work_bytes = fspec.acquisition_work_bytes
        recipe_name = str(row.recipe or "")
        is_coll = (
            float(getattr(row, "link_bytes", 0.0) or 0.0) > 0.0
            or is_collective_or_mc2(ck.kind, ck.bench_builder, canon_family)
        )
        req_ordered_ranks = (
            ck.ordered_rank_placement.value_or(())
            or (
                case_rec.participating_ranks
                if len(case_rec.participating_ranks) >= MIN_FABRIC_PARTICIPANTS
                else None
            )
        ) if is_coll else None
        pred_us, l_star_us, entered_mods, eval_ranks = _evaluate_l1_cold_standalone(
            eval_parsed,
            row,
            ordered_ranks=req_ordered_ranks,
            rec=rec,
        )
        pred_ranks = (
            eval_ranks
            if eval_ranks
            else _resolve_live_row_ranks(
                row,
                ref,
                eval_parsed,
                is_collective=is_coll,
                requested_ranks=case_rec.participating_ranks,
            )
        )
        pred_nodes = (case_rec.timed_nodes[0],) if len(case_rec.timed_nodes) == 1 else DEFAULT_TIMED_NODES
    else:
        layer_key = ref.entry.native_layer if ref.native_layer_explicit else None
        stage_l1 = l1_by_stage.get((ref.entry.scope, layer_key, ref.block_stage), ())
        l2_res, l2_entered_mods = _trace_entered_operator_modules(
            REPO_ROOT,
            lambda: _replay_l2_subgraph_with_rows(
                rec, ref, ops_by_id, lowered_ops, stage_l1, parsed=eval_parsed,
            ),
        )
        if l2_res is None:
            errors.append(f"unmatched_l2_subgraph:{ref.entry.cell_id}:{ref.entry.op_id}:{ref.case_id}")
            return
        entered_mods = l2_entered_mods
        pred_us, l_star_us, matched_rows = l2_res
        canon_family = fspec.family or (f"subgraph:{ref.block_stage}" if ref.block_stage else "subgraph")
        work_bytes = fspec.acquisition_work_bytes
        impl_name = ""
        prog_impl = ""
        recipe_name = ""
        is_joint_l2 = (
            ref.motif.endswith("__joint")
            or len(case_rec.participating_ranks) >= MIN_FABRIC_PARTICIPANTS
            or any(
                str(n.get("kind") or "").lower() == "collective" for n in (ck.timed_nodes.value_or(()))
            )
        )
        l2_req_ranks = ck.ordered_rank_placement.value_or(()) or (
            case_rec.participating_ranks
            if len(case_rec.participating_ranks) >= MIN_FABRIC_PARTICIPANTS
            else ()
        )
        pred_ranks = (
            tuple(int(r) for r in l2_req_ranks)
            if (is_joint_l2 and l2_req_ranks)
            else _resolve_l2_matched_ranks(
                matched_rows,
                ref,
                eval_parsed,
                requested_ranks=case_rec.participating_ranks,
            )
        )
        pred_nodes = tuple(str(n.get("node_id") or "") for n in (ck.timed_nodes.value_or(())))

    clock_op = str(case_rec.clock_operator or SIM_CLOCK_OPERATOR).strip().lower()
    try:
        bind_case_prediction_reference(
            case_rec,
            pred_us=pred_us,
            l_star_us=l_star_us,
            timed_nodes=pred_nodes,
            participating_ranks=pred_ranks,
            clock_operator=clock_op,
            normalized_clock_mhz=obs_clk,
            sku=ck.sku,
            nominal_spec=nom,
        )
    except CampaignIntegrityError as exc:
        errors.append(f"reconcile_binding_error:{ref.entry.cell_id}:{case_rec.case_id}:{exc}")
        return

    eff_soc_arch = ck.soc_arch or nom.soc_arch
    band = fspec.band
    suspected_floor = fspec.m2_disposition in {
        M2_DISPOSITION_FLOOR_DISQUALIFIED,
        M2_DISPOSITION_FLOOR_AMBIGUOUS,
        M2_DISPOSITION_FLOOR_CENSORED,
    }
    raw_ape, eff_ape = effective_ape_pct(pred_us, case_rec.p50_us, band)
    out_samples.append(ScoredSample(
        case_id=case_rec.case_id,
        sku=ck.sku,
        soc_arch=eff_soc_arch,
        level=rec.level,
        kind=ck.kind,
        family=canon_family,
        bench_builder=ck.bench_builder,
        upstream_abi=ck.upstream_abi,
        capture_mode=case_rec.capture_mode,
        p50_us=case_rec.p50_us,
        pred_us=pred_us,
        l_star_us=l_star_us,
        cv_pct=_case_cv_pct(rec),
        observed_clock_mhz=case_rec.observed_clock_mhz,
        raw_ape_pct=raw_ape,
        effective_ape_pct=eff_ape,
        band=band,
        primary_x=fspec.primary_x,
        is_dense_gemm=fspec.is_dense_gemm,
        gemm_tiles=fspec.gemm_tiles,
        work_bytes=work_bytes,
        regime=fspec.regime,
        regime_frozen=True,
        fixed_slice_key=build_fixed_slice_key(rec),
        kv_len=fspec.kv_len,
        sequences=fspec.sequences,
        suspected_capture_floor=suspected_floor,
        implementation=impl_name,
        recipe=recipe_name,
        is_tile_cliff=is_off_grid_tile_cliff(fspec.primary_x),
        shape=dict(shape),
        env_fingerprint_id=rec.env_fingerprint_id,
        timing_mode=case_rec.timing_mode,
        program_implementation=prog_impl,
        entered_modules=entered_mods,
        acquisition_uid=fspec.acquisition_uid,
        boundary=fspec.boundary,
        split=fspec.split,
        timer=fspec.timer,
        cold_coverage_verified=fspec.cold_coverage_verified,
        m2_disposition=fspec.m2_disposition,
        arrival_skew_inclusive=fspec.arrival_skew_inclusive,
        heldout_device_trace_linked=fspec.heldout_device_trace_linked,
        empty_control_p50_us=fspec.empty_control_p50_us,
        empty_control_band_us=fspec.empty_control_band_us,
    ))


def _compose_and_eval_cell(
    cell_meta: Mapping[str, Any],
    assigned_refs: Sequence[BoundReverseIndexRef],
    cell_l1_refs: Sequence[BoundReverseIndexRef],
    records_by_id: Mapping[str, BoundCampaignCase],
    nominal_specs: Mapping[str, Any],
    cell_timeout_s: int,
    *,
    frozen_grid: Mapping[str, FrozenTargetSpec] | None = None,
) -> tuple[list[ScoredSample], list[str], list[dict[str, Any]]]:
    """[Cohesive-Pipeline] Evaluate one model cell split by ``(graph_capture, clock)``."""
    from mindie_agent.sim import compose_case, parse_case
    from mindie_agent.sim.compose.runtime import (
        resolve_step_contracts,
        sync_case_lowerings_from_plan,
    )
    from mindie_agent.sim.schema.step import StepRequest

    errors: list[str] = []
    out_samples: list[ScoredSample] = []
    mismatches: list[dict[str, Any]] = []
    eff_frozen = (
        frozen_grid
        if frozen_grid is not None
        else freeze_evaluation_grid(records_by_id, nominal_specs)
    )

    def _on_alarm(_signum: int, _frame: Any) -> None:
        raise _CellTimeoutError(f"cell_timeout_exceeded:{cell_meta.get('cell_id')}:{cell_timeout_s}s")

    prev_handler = None
    if hasattr(signal, "SIGALRM") and cell_timeout_s > 0:
        prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(int(cell_timeout_s))
    try:
        model_id = str(cell_meta["model_id"])
        sku = str(cell_meta["sku"])
        step_params = resolve_cell_step_params(cell_meta)
        phase = step_params.phase
        arm = parse_arm(str(cell_meta.get("base_arm_id") or "tp1"))
        parallel = arm.parallel
        win_mla = _model_is_win_mla(model_id)
        quant, kv_dtype = resolve_quant_tag(str(cell_meta.get("quant_tag") or "native"), win_mla=win_mla)

        max_layer = max(
            (
                max(
                    r.entry.native_layer if r.native_layer_explicit else 0,
                    _extract_layer_from_op_id(r.entry.op_id) or 0,
                )
                for r in assigned_refs
            ),
            default=0,
        )
        layers_val = archetype_layers(
            model_id,
            parallel.pp,
            bool(cell_meta.get("full_layers_eval", False)),
            min_required_layer=max_layer,
        )

        dep_mode = str(cell_meta.get("deployment_mode") or "colocated")
        fmc2_raw = str(cell_meta.get("fused_mc2") or "mc2_auto").lower()
        fused_mc2 = 1 if fmc2_raw == "mc2_on" else (0 if fmc2_raw == "mc2_off" else None)
        spec_raw = str(cell_meta.get("spec_method") or "none").lower()
        spec_method = None if spec_raw in {"", "none"} else spec_raw
        mtp_toks = int(cell_meta.get("mtp_tokens") or 0)
        mtp_acc = float(cell_meta.get("mtp_accept") or 1.0)

        base_compose_kwargs: dict[str, Any] = {
            "model": model_id,
            "hardware": sku,
            "parallel": {
                "tp": parallel.tp,
                "dp": parallel.dp,
                "ep": parallel.ep,
                "pp": parallel.pp,
                "pcp": parallel.pcp,
                "dcp": parallel.dcp,
            },
            "sp": arm.sp,
            "linear_sharding": parallel.linear_sharding,
            "quant": quant,
            "kv_cache_dtype": kv_dtype,
            "layers": layers_val,
            "prompt_tokens": step_params.seq_len,
            "output_tokens": step_params.output_tokens,
            "concurrency": step_params.concurrency,
            "prefix_tokens": step_params.prefix_tokens,
            "max_num_seqs": max(step_params.concurrency, 1),
            "max_num_batched_tokens": step_params.max_num_batched_tokens,
            "max_model_len": step_params.max_model_len,
            "deployment_mode": dep_mode,
            "enable_fused_mc2": fused_mc2,
            "spec_method": spec_method,
            "mtp_proposal_tokens": mtp_toks if mtp_toks > 0 else None,
            "mtp_acceptance_length": mtp_acc if mtp_toks > 0 else None,
            "recover_ssm": bool(cell_meta["recover_ssm"]) if cell_meta.get("recover_ssm") is not None else None,
            "_stack_phase": phase,
        }
        if dep_mode == "pd_prefill":
            base_compose_kwargs["ttft_slo_ms"] = DEFAULT_TTFT_SLO_MS
        elif dep_mode == "pd_decode":
            base_compose_kwargs["tpot_slo_ms"] = DEFAULT_TPOT_SLO_MS

        grouped_by_capture: dict[str, dict[float, list[BoundReverseIndexRef]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for ref in assigned_refs:
            rec = records_by_id.get(ref.case_id)
            if rec is None:
                continue
            graph_cap = _resolve_record_graph_capture(cell_meta, rec)
            if graph_cap is None:
                errors.append(f"missing_capture_mode:{cell_meta.get('cell_id')}:{rec.case.case_id}")
                continue
            clk_key = round(float(rec.normalized_clock_mhz), CLOCK_GROUP_ROUND_DIGITS)
            grouped_by_capture[graph_cap][clk_key].append(ref)

        l1_by_stage: dict[tuple[str, int | None, str], list[BoundReverseIndexRef]] = defaultdict(list)
        for l1_ref in cell_l1_refs:
            layer_key = l1_ref.entry.native_layer if l1_ref.native_layer_explicit else None
            l1_by_stage[(l1_ref.entry.scope, layer_key, l1_ref.block_stage)].append(l1_ref)

        sreq = StepRequest(
            phase=phase,
            tokens=step_params.per_seq_tokens,
            context=step_params.step_context,
            sequences=step_params.concurrency,
            scope="model",
        )
        nom = nominal_specs[sku]
        from dataclasses import replace as _dc_replace

        for graph_capture, clk_buckets in sorted(grouped_by_capture.items()):
            compose_kwargs = dict(base_compose_kwargs)
            compose_kwargs["graph_capture_mode"] = graph_capture
            base_raw_case = compose_case(**compose_kwargs)
            if arm.sparse_kv_offload:
                from mindie_agent.sim.schema.case import SparseKvOffloadOptions

                parsed_offload = parse_case(base_raw_case)
                if parsed_offload.runtime.spine_contract.present:
                    receipt = parsed_offload.runtime.spine_contract.value
                    requested = _dc_replace(
                        receipt.requested_options,
                        sparse_kv_offload=Slot.of(SparseKvOffloadOptions(enabled=Slot.of(True))),
                    )
                    parsed_offload = _dc_replace(
                        parsed_offload,
                        runtime=_dc_replace(
                            parsed_offload.runtime,
                            spine_contract=Slot.of(_dc_replace(receipt, requested_options=requested)),
                        ),
                    )
                _, _, lplan = resolve_step_contracts(parsed_offload, phase=phase)
                base_raw_case = parsed_offload.to_dict()
                sync_case_lowerings_from_plan(base_raw_case, lplan)

            needed_replicas = {
                int(r.entry.replica) for sub in clk_buckets.values() for r in sub
            }
            lowered_ops, base_eval_parsed = _lower_case_ops_for_replicas(
                parse_case(base_raw_case), sreq, needed_replicas=needed_replicas,
            )
            ops_by_id = _index_ops_by_id(lowered_ops)

            for obs_clk, sub_refs in sorted(clk_buckets.items()):
                clk_parsed = parse_case(apply_sku_observed_clock(base_raw_case, obs_clk))
                eval_parsed = _dc_replace(base_eval_parsed, machine=clk_parsed.machine)
                for ref in sub_refs:
                    rec = records_by_id[ref.case_id]
                    fspec = eff_frozen[rec.case.case_id]
                    try:
                        _evaluate_single_cell_ref(
                            ref,
                            rec=rec,
                            fspec=fspec,
                            step_params=step_params,
                            ops_by_id=ops_by_id,
                            lowered_ops=lowered_ops,
                            l1_by_stage=l1_by_stage,
                            eval_parsed=eval_parsed,
                            obs_clk=obs_clk,
                            nom=nom,
                            out_samples=out_samples,
                            errors=errors,
                            mismatches=mismatches,
                        )
                    except (_CellTimeoutError, TimeoutError):
                        raise
                    except Exception as exc:
                        msg = str(exc)
                        if "recover_ssm_topology_ineligible" in msg:
                            errors.append(f"recover_ssm_topology_ineligible:{ref.entry.cell_id}:{ref.case_id}:{msg}")
                        else:
                            errors.append(
                                f"ref_eval_error:{ref.entry.cell_id}:{ref.case_id}:{type(exc).__name__}:{msg}"
                            )
    except _CellTimeoutError as exc:
        errors.append(str(exc))
    except TimeoutError:
        raise
    except Exception as exc:
        msg = str(exc)
        if "recover_ssm_topology_ineligible" in msg:
            errors.append(f"recover_ssm_topology_ineligible:{cell_meta.get('cell_id')}:{msg}")
        else:
            errors.append(f"cell_eval_error:{cell_meta.get('cell_id')}:{type(exc).__name__}:{msg}")
    finally:
        if hasattr(signal, "SIGALRM") and cell_timeout_s > 0:
            signal.alarm(0)
            if prev_handler is not None:
                signal.signal(signal.SIGALRM, prev_handler)
    return out_samples, errors, mismatches


def _worker_eval_cell(task: tuple[Any, ...]) -> tuple[list[ScoredSample], list[str], list[dict[str, Any]]]:
    cell_meta, assigned_refs, cell_l1_refs, records_by_id, cell_timeout_s = task[:5]
    frozen_grid = task[5] if len(task) > 5 else None
    sku = str(cell_meta["sku"])
    nominal_specs = {sku: nominal_spec_for_sku(sku)}
    return _compose_and_eval_cell(
        cell_meta,
        assigned_refs,
        cell_l1_refs,
        records_by_id,
        nominal_specs,
        cell_timeout_s,
        frozen_grid=frozen_grid,
    )


def fabric_wire_bytes_from_api(
    coll_family: str, participants: int, payload_bytes: float,
) -> float:
    """Convert caller API payload bytes into per-rank wire volume ``link_bytes``."""
    fam = coll_family.strip().lower()
    if participants < MIN_FABRIC_PARTICIPANTS or payload_bytes <= 0.0:
        raise ValueError(
            f"invalid_fabric_wire_inputs:family={fam!r},participants={participants},payload={payload_bytes}"
        )
    if fam == "allreduce":
        return float(payload_bytes) * float(ALLREDUCE_RING_PHASES * (participants - 1)) / float(participants)
    if fam == "allgather":
        return float(payload_bytes) * float(participants - 1)
    if fam in {"reduce_scatter", "alltoall"}:
        return float(payload_bytes) * float(participants - 1) / float(participants)
    if fam in {"pp_p2p", "p2p", "send_recv"}:
        return float(payload_bytes)
    if fam == "alltoallv":
        raise ValueError("alltoallv_requires_explicit_split_sizes_peer_matrix")
    raise ValueError(f"unknown_fabric_collective_family:{coll_family!r}")


def fabric_api_bytes_per_rank(
    coll_family: str, participants: int, payload_bytes: float,
) -> float:
    """Return canonical per-rank API tensor size matching ``band_plan.api_bytes_from_link_volume``."""
    fam = coll_family.strip().lower()
    if participants < MIN_FABRIC_PARTICIPANTS or payload_bytes <= 0.0:
        raise ValueError(
            f"invalid_fabric_api_inputs:family={fam!r},participants={participants},payload={payload_bytes}"
        )
    if fam in {"allreduce", "allgather", "reduce_scatter", "alltoall", "pp_p2p", "p2p", "send_recv"}:
        return float(payload_bytes)
    if fam == "alltoallv":
        raise ValueError("alltoallv_requires_explicit_split_sizes_peer_matrix")
    raise ValueError(f"unknown_fabric_collective_family:{coll_family!r}")


def decode_alltoallv_peer_traffic(
    rec: BoundCampaignCase,
    ordered_ranks: Sequence[int],
) -> tuple[dict[str, object], tuple[int, ...], tuple[tuple[int, ...], ...], float, float, dict[str, Any]]:
    """Decode ``alltoallv`` ``split_sizes`` + dtype + ``split_style`` in ordered communicator coords."""
    ck = rec.canonical_key
    case = rec.case
    shape = _case_shape(rec)
    extra = case.extra_fields
    raw_splits = None
    for cand_splits in (
        ck.split_sizes.value_or(None),
        shape.get("split_sizes"),
        shape.get("send_split_sizes"),
        shape.get("input_split_sizes"),
        extra.get("split_sizes"),
        extra.get("send_split_sizes"),
        extra.get("input_split_sizes"),
        ck.op_attrs.get("split_sizes"),
        ck.op_attrs.get("input_split_sizes"),
        ck.quant_meta.get("split_sizes"),
    ):
        if cand_splits is not None:
            raw_splits = cand_splits
            break
    split_style = (
        shape.get("split_style")
        or extra.get("split_style")
        or ck.op_attrs.get("split_style")
        or ck.quant_meta.get("split_style")
    )
    comm_size = len(ordered_ranks)
    if raw_splits is None:
        # Campaign v2 symmetric fabric hcclAlltoAllV executes exact uniform splits when
        # style is omitted (fabric_probe_script_template.py:_call_once -> style or "uniform").
        # Reconstruct ONLY when full balanced I/O provenance is explicitly recorded; otherwise fail closed.
        in_bytes = _safe_int(shape.get("input_bytes"))
        out_bytes = _safe_int(shape.get("output_bytes"))
        in_elems = _safe_int(shape.get("elements"))
        out_elems = _safe_int(shape.get("output_elements"))
        style_lo = str(split_style or "").strip().lower()
        if (
            in_bytes is not None
            and out_bytes is not None
            and in_elems is not None
            and out_elems is not None
            and in_bytes > 0
            and in_bytes == out_bytes
            and in_elems > 0
            and in_elems == out_elems
            and comm_size >= MIN_FABRIC_PARTICIPANTS
            and in_elems % comm_size == 0
            and style_lo in {"", "uniform"}
        ):
            raw_splits = tuple([in_elems // comm_size] * comm_size)
            split_style = "uniform"
    if raw_splits is None:
        raise CampaignIntegrityError(f"alltoallv_split_sizes_required:{case.case_id}")
    raw_dtype = (
        ck.dtypes.get("input")
        or shape.get("dtype")
        or extra.get("dtype")
        or "bf16"
    )
    norm_dt = _norm_dtype_token(raw_dtype) or str(raw_dtype)
    meta: dict[str, Any] = {"split_sizes": raw_splits, "dtype": norm_dt}
    if split_style is not None:
        meta["split_style"] = str(split_style)
    peer_traffic, local_copy_bytes, offdiag_matrix = _decode_a2av_splits_via_logical(
        raw_splits, norm_dt, comm_size,
    )
    peer_dict: dict[str, object] = {
        "model": "matrix",
        "rows": [[int(round(v)) for v in row.payload_bytes] for row in peer_traffic.rows],
    }
    total_offdiag = sum(sum(row) for row in offdiag_matrix)
    api_bytes = float(
        max(
            (sum(row) + int(local_copy_bytes[idx]) for idx, row in enumerate(offdiag_matrix)),
            default=0,
        )
    )
    avg_wire = float(total_offdiag) / float(comm_size)
    return peer_dict, local_copy_bytes, offdiag_matrix, avg_wire, api_bytes, meta


def _resolve_fabric_ordered_ranks(
    rec: BoundCampaignCase, shape: Mapping[str, Any],
) -> tuple[tuple[int, ...] | None, str | None]:
    """Extract and validate explicit ordered physical ranks (never synthesize ``range(parts)``)."""
    ck = rec.canonical_key
    case_rec = rec.case
    raw_ranks = ck.ordered_rank_placement.value_or(()) or (
        case_rec.participating_ranks if len(case_rec.participating_ranks) >= MIN_FABRIC_PARTICIPANTS else None
    )
    if not raw_ranks or len(raw_ranks) < MIN_FABRIC_PARTICIPANTS:
        return None, f"missing_ordered_rank_placement:{case_rec.case_id}"
    ordered = tuple(int(r) for r in raw_ranks)
    if len(set(ordered)) != len(ordered) or any(r < 0 for r in ordered):
        return None, f"invalid_ordered_rank_placement:{case_rec.case_id}:ranks={ordered}"
    declared_gs = _safe_int(shape.get("group_size"))
    if declared_gs is not None and declared_gs != len(ordered):
        return None, f"invalid_fabric_geometry:{case_rec.case_id}:group_size={declared_gs}:ranks={ordered}"
    return ordered, None


def _validate_fabric_link_tiers(
    requested_tiers: Sequence[str],
    receipt: Mapping[str, Any],
) -> str | None:
    """Verify evaluated receipt channels and outermost scope match requested ``link_tiers``."""
    if not requested_tiers:
        return None
    raw_resources = receipt.get("resources")
    res_entries = (
        raw_resources.values() if isinstance(raw_resources, Mapping)
        else (raw_resources if isinstance(raw_resources, Sequence) else ())
    )
    eval_channels = {
        str(rv.get("channel") or "").strip().lower()
        for rv in res_entries
        if isinstance(rv, Mapping) and rv.get("channel")
    }
    eval_scopes = {
        str(s).strip().lower()
        for s in (receipt.get("scopes") or ())
        if s
    }
    req_scopes: list[str] = []
    for tier in requested_tiers:
        t_lo = str(tier).strip().lower()
        if t_lo not in eval_channels:
            return f"missing_tier:{t_lo}:evaluated_channels={sorted(eval_channels)}"
        exp_scope = LINK_TIER_TO_SCOPE.get(t_lo)
        if exp_scope:
            req_scopes.append(exp_scope)
            if exp_scope not in eval_scopes:
                return f"missing_scope:{exp_scope}:evaluated_scopes={sorted(eval_scopes)}"
    known_eval_scopes = [s for s in eval_scopes if s in SCOPE_RANK_ORDER]
    if known_eval_scopes and req_scopes:
        max_eval = max(known_eval_scopes, key=lambda s: SCOPE_RANK_ORDER[s])
        max_req = max(req_scopes, key=lambda s: SCOPE_RANK_ORDER[s])
        if max_eval != max_req:
            return f"outer_tier_mismatch:requested={SCOPE_TO_LINK_TIER[max_req]}:evaluated={SCOPE_TO_LINK_TIER[max_eval]}"
    return None


def _is_ub_fullmesh_placeholder_ring(
    rec: BoundCampaignCase,
    parsed: Any,
    req_algo: str,
    nom: Any,
) -> bool:
    """Return True when ``collective_algorithm='ring'`` is a placeholder on A5 UB full-mesh routes."""
    if req_algo != "ring":
        return False
    extra = rec.case.extra_fields
    route_lo = str(extra.get("route") or "").strip().lower()
    if route_lo.startswith(_UB_FULLMESH_ROUTE_PREFIX):
        return True
    tiers = _case_link_tiers(rec)
    if "d2d_inter_node" in tiers:
        return False
    arch_up = str(rec.canonical_key.soc_arch or getattr(nom, "soc_arch", "") or "").strip().upper()
    if arch_up == "A5" or "950" in rec.canonical_key.sku.lower():
        return True
    machine = getattr(parsed, "machine", None)
    inter = getattr(machine, "interconnect", None)
    link_sem = str(getattr(inter, "intra_node_link_semantics", "") or "").strip().lower()
    return link_sem == "per_pair"


def _close_conn_quietly(conn: Any) -> None:
    """Close a multiprocessing pipe connection without masking ``TimeoutError``."""
    try:
        conn.close()
    except TimeoutError:
        raise
    except OSError:
        pass


def _watchdog_worker_loop(
    slot: int,
    worker_fn: Any,
    to_worker_r: Any,
    from_worker_w: Any,
) -> None:
    """Persistent forked worker loop reporting start/done/error over per-slot pipes."""
    try:
        while True:
            try:
                msg = to_worker_r.recv()
            except EOFError:
                break
            if msg is None:
                break
            idx, payload = msg
            from_worker_w.send(("started", slot, idx))
            try:
                result = worker_fn(payload)
            except Exception as exc:
                from_worker_w.send(("error", slot, idx, f"{type(exc).__name__}:{exc}"))
            else:
                from_worker_w.send(("done", slot, idx, result))
    finally:
        _close_conn_quietly(to_worker_r)
        _close_conn_quietly(from_worker_w)


def _watchdog_spawn_slot(ctx: Any, slot: int, worker_fn: Any) -> dict[str, Any]:
    """Spawn one persistent forked worker with dedicated non-shared task/result pipes."""
    to_r, to_w = ctx.Pipe(duplex=False)
    from_r, from_w = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_watchdog_worker_loop,
        args=(slot, worker_fn, to_r, from_w),
    )
    proc.start()
    _close_conn_quietly(to_r)
    _close_conn_quietly(from_w)
    return {
        "slot": slot,
        "proc": proc,
        "to_w": to_w,
        "from_r": from_r,
        "pos": None,
        "idx": None,
        "payload": None,
        "started_at": 0.0,
    }


def _watchdog_kill_slot(slot_rec: dict[str, Any]) -> None:
    """Immediately ``SIGKILL`` a stuck worker slot, reap it with bounded join, and close pipes."""
    proc = slot_rec["proc"]
    if proc.is_alive() and proc.pid is not None:
        with suppress(ProcessLookupError):
            os.kill(proc.pid, signal.SIGKILL)
    proc.join(timeout=_HARD_WATCHDOG_JOIN_S)
    _close_conn_quietly(slot_rec["to_w"])
    _close_conn_quietly(slot_rec["from_r"])


def _watchdog_shutdown_slots(slots: Mapping[int, dict[str, Any]]) -> None:
    """Gracefully stop idle workers, then hard-kill any lingering child without hanging."""
    for slot_rec in slots.values():
        try:
            slot_rec["to_w"].send(None)
        except TimeoutError:
            raise
        except (BrokenPipeError, EOFError, OSError, ValueError):
            pass
    deadline = time.monotonic() + _HARD_WATCHDOG_CLEANUP_S
    for slot_rec in slots.values():
        proc = slot_rec["proc"]
        proc.join(timeout=max(0.0, deadline - time.monotonic()))
        if proc.is_alive():
            _watchdog_kill_slot(slot_rec)
        else:
            _close_conn_quietly(slot_rec["to_w"])
            _close_conn_quietly(slot_rec["from_r"])


def _watchdog_assign_task(
    ctx: Any,
    slots: dict[int, dict[str, Any]],
    slot_id: int,
    worker_fn: Any,
    pending: deque[tuple[int, int, Any]],
    results: list[Any],
    err_factory: Any,
    *,
    respawn: bool = False,
) -> int:
    """Assign next pending task to ``slot_id`` (respawning if needed); return immediate error count."""
    if not pending:
        if respawn:
            slots.pop(slot_id, None)
        elif slot_id in slots:
            slots[slot_id]["pos"] = None
            slots[slot_id]["idx"] = None
            slots[slot_id]["payload"] = None
        return 0
    if respawn or slot_id not in slots:
        slots[slot_id] = _watchdog_spawn_slot(ctx, slot_id, worker_fn)
    slot_rec = slots[slot_id]
    pos, idx, payload = pending.popleft()
    slot_rec["pos"] = pos
    slot_rec["idx"] = idx
    slot_rec["payload"] = payload
    slot_rec["started_at"] = time.monotonic()
    try:
        slot_rec["to_w"].send((idx, payload))
        return 0
    except TimeoutError:
        raise
    except (BrokenPipeError, EOFError, OSError, ValueError) as exc:
        results[pos] = err_factory(idx, payload, f"watchdog_dispatch_failed:{type(exc).__name__}:{exc}")
        _watchdog_kill_slot(slot_rec)
        slots.pop(slot_id, None)
        return 1


def _run_tasks_with_hard_watchdog(
    worker_fn: Any,
    indexed_tasks: Sequence[tuple[int, Any]],
    *,
    workers: int,
    task_timeout_s: int | float,
    timeout_error_factory: Any,
    worker_error_factory: Any | None = None,
    grace_s: float | None = None,
    poll_s: float | None = None,
) -> list[Any]:
    """Run indexed tasks with POSIX ``fork`` parent-side hard ``SIGKILL`` watchdog and exact-order reassembly."""
    total = len(indexed_tasks)
    if total == 0:
        return []
    eff_workers = max(1, min(int(workers), total))
    use_fork_watchdog = (
        "fork" in mp.get_all_start_methods()
        and int(workers) > 1
        and float(task_timeout_s) > 0.0
    )
    if not use_fork_watchdog:
        if eff_workers <= 1:
            return [worker_fn(payload) for _idx, payload in indexed_tasks]
        ordered_results: list[Any] = [None] * total
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            fut_to_pos = {
                pool.submit(worker_fn, payload): pos
                for pos, (_idx, payload) in enumerate(indexed_tasks)
            }
            for fut in as_completed(fut_to_pos):
                ordered_results[fut_to_pos[fut]] = fut.result()
        return ordered_results

    ctx = mp.get_context("fork")
    pending: deque[tuple[int, int, Any]] = deque(
        (pos, idx, payload) for pos, (idx, payload) in enumerate(indexed_tasks)
    )
    results: list[Any] = [None] * total
    remaining = total
    eff_grace_s = _HARD_WATCHDOG_GRACE_S if grace_s is None else float(grace_s)
    eff_poll_base_s = _HARD_WATCHDOG_POLL_S if poll_s is None else float(poll_s)
    hard_timeout_s = float(task_timeout_s) + max(0.0, eff_grace_s)
    eff_poll_s = max(_HARD_WATCHDOG_MIN_POLL_S, min(eff_poll_base_s, hard_timeout_s))
    err_factory = (
        worker_error_factory
        if worker_error_factory is not None
        else (lambda idx, payload, _exc: timeout_error_factory(idx, payload, task_timeout_s))
    )
    slots: dict[int, dict[str, Any]] = {}
    try:
        for slot_id in range(eff_workers):
            remaining -= _watchdog_assign_task(
                ctx, slots, slot_id, worker_fn, pending, results, err_factory, respawn=True,
            )
        while remaining > 0:
            readers = {
                s["from_r"]: s for s in slots.values() if s["pos"] is not None
            }
            if not readers:
                if not pending:
                    break
                next_slot = max(slots, default=-1) + 1
                remaining -= _watchdog_assign_task(
                    ctx, slots, next_slot, worker_fn, pending, results, err_factory, respawn=True,
                )
                continue
            ready = _mp_wait(list(readers), timeout=eff_poll_s)
            for conn in ready:
                slot_rec = readers[conn]
                slot_id = int(slot_rec["slot"])
                try:
                    msg = conn.recv()
                except TimeoutError:
                    raise
                except (EOFError, OSError):
                    exit_code = slot_rec["proc"].exitcode
                    results[slot_rec["pos"]] = err_factory(
                        slot_rec["idx"], slot_rec["payload"], f"worker_crashed:exitcode={exit_code}",
                    )
                    remaining -= 1
                    _watchdog_kill_slot(slot_rec)
                    remaining -= _watchdog_assign_task(
                        ctx, slots, slot_id, worker_fn, pending, results, err_factory, respawn=True,
                    )
                    continue
                kind = msg[0]
                if kind == "started":
                    slot_rec["started_at"] = time.monotonic()
                elif kind == "done":
                    results[slot_rec["pos"]] = msg[3]
                    remaining -= 1
                    remaining -= _watchdog_assign_task(
                        ctx, slots, slot_id, worker_fn, pending, results, err_factory, respawn=False,
                    )
                elif kind == "error":
                    results[slot_rec["pos"]] = err_factory(slot_rec["idx"], slot_rec["payload"], msg[3])
                    remaining -= 1
                    remaining -= _watchdog_assign_task(
                        ctx, slots, slot_id, worker_fn, pending, results, err_factory, respawn=False,
                    )
            now = time.monotonic()
            for slot_id in list(slots):
                slot_rec = slots[slot_id]
                if slot_rec["pos"] is None:
                    continue
                if now - float(slot_rec["started_at"]) > hard_timeout_s:
                    results[slot_rec["pos"]] = timeout_error_factory(
                        slot_rec["idx"], slot_rec["payload"], task_timeout_s,
                    )
                    remaining -= 1
                    _watchdog_kill_slot(slot_rec)
                    remaining -= _watchdog_assign_task(
                        ctx, slots, slot_id, worker_fn, pending, results, err_factory, respawn=True,
                    )
    finally:
        _watchdog_shutdown_slots(slots)
    return results


def _error_record_order(err: str, order_by_cid: Mapping[str, int], default_idx: int) -> int:
    """Resolve original record index for a shard error string via embedded ``case_id``."""
    for tok in str(err).split(":"):
        if tok in order_by_cid:
            return order_by_cid[tok]
    return default_idx


def _worker_eval_fabric_shard(
    payload: tuple[list[BoundCampaignCase], dict[str, Any], dict[str, FrozenTargetSpec] | None],
) -> tuple[list[ScoredSample], list[str]]:
    recs, nominal_specs, sub_frozen = payload
    return evaluate_fabric_collectives(recs, nominal_specs, frozen_grid=sub_frozen, workers=1)


def _worker_eval_standalone_shard(
    payload: tuple[list[BoundCampaignCase], dict[str, Any], dict[str, FrozenTargetSpec] | None],
) -> tuple[list[ScoredSample], list[str]]:
    recs, nominal_specs, sub_frozen = payload
    return evaluate_standalone_unmapped_cases(recs, nominal_specs, frozen_grid=sub_frozen, workers=1)


def _dispatch_record_shards(
    worker_fn: Any,
    records: Sequence[BoundCampaignCase],
    nominal_specs: Mapping[str, Any],
    frozen_grid: Mapping[str, FrozenTargetSpec] | None,
    workers: int,
    *,
    cell_timeout_s: int = DEFAULT_CELL_TIMEOUT_S,
) -> tuple[list[ScoredSample], list[str]]:
    """Evaluate round-robin strided record shards under hard watchdog with exact original-order reassembly."""
    eff_workers = max(1, min(int(workers), len(records)))
    nom_dict = dict(nominal_specs)
    indexed_tasks: list[
        tuple[int, tuple[list[BoundCampaignCase], dict[str, Any], dict[str, FrozenTargetSpec] | None]]
    ] = []
    for shard_idx in range(eff_workers):
        chunk = list(records[shard_idx::eff_workers])
        if not chunk:
            continue
        sub_frozen = (
            {r.case.case_id: frozen_grid[r.case.case_id] for r in chunk if r.case.case_id in frozen_grid}
            if frozen_grid is not None
            else None
        )
        indexed_tasks.append((shard_idx, (chunk, nom_dict, sub_frozen)))

    def _shard_timeout_error(
        _idx: int, payload: Any, timeout_s: int | float,
    ) -> tuple[list[ScoredSample], list[str]]:
        chunk = payload[0]
        return [], [f"shard_watchdog_killed:{rec.case.case_id}:{timeout_s}s" for rec in chunk]

    def _shard_worker_error(
        _idx: int, payload: Any, exc_str: str,
    ) -> tuple[list[ScoredSample], list[str]]:
        chunk = payload[0]
        return [], [f"shard_worker_error:{rec.case.case_id}:{exc_str}" for rec in chunk]

    shard_results = _run_tasks_with_hard_watchdog(
        worker_fn,
        indexed_tasks,
        workers=eff_workers,
        task_timeout_s=cell_timeout_s,
        timeout_error_factory=_shard_timeout_error,
        worker_error_factory=_shard_worker_error,
    )
    order_by_cid = {rec.case.case_id: idx for idx, rec in enumerate(records)}
    default_order = len(records)
    samples: list[ScoredSample] = []
    errors: list[str] = []
    for chunk_samples, chunk_errs in shard_results:
        samples.extend(chunk_samples)
        errors.extend(chunk_errs)
    samples.sort(key=lambda s: order_by_cid.get(s.case_id, default_order))
    errors.sort(key=lambda err: _error_record_order(err, order_by_cid, default_order))
    return samples, errors


def evaluate_fabric_collectives(
    records: Sequence[BoundCampaignCase],
    nominal_specs: Mapping[str, Any],
    *,
    frozen_grid: Mapping[str, FrozenTargetSpec] | None = None,
    workers: int = 1,
    cell_timeout_s: int = DEFAULT_CELL_TIMEOUT_S,
) -> tuple[list[ScoredSample], list[str]]:
    """[Cohesive-Pipeline] Evaluate fabric collectives via ``operator_costs_logical`` and its own transport receipt."""
    from mindie_agent.sim import compose_case, parse_case
    from mindie_agent.sim.ir.op_contracts import PeerTraffic, PeerTrafficRow
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.execution.operator_replay import operator_costs_logical

    if not records:
        return [], []
    if int(workers) > 1 and len(records) > 1:
        return _dispatch_record_shards(
            _worker_eval_fabric_shard,
            records,
            nominal_specs,
            frozen_grid,
            int(workers),
            cell_timeout_s=cell_timeout_s,
        )
    parsed_cache: dict[tuple[str, int, int, int, int, float], Any] = {}
    samples: list[ScoredSample] = []
    errors: list[str] = []

    for rec in records:
        ck = rec.canonical_key
        case_rec = rec.case
        shape = _case_shape(rec)
        builder_lo = ck.bench_builder.strip().lower()
        uabi_lo = ck.upstream_abi.strip().lower()
        recipe_pair = FABRIC_COLLECTIVE_RECIPES.get(builder_lo) or FABRIC_COLLECTIVE_RECIPES.get(uabi_lo)
        if recipe_pair is None:
            errors.append(f"unknown_fabric_builder:{case_rec.case_id}:{ck.bench_builder}")
            continue
        nom = nominal_specs.get(ck.sku)
        if nom is None:
            errors.append(f"unknown_fabric_sku:{case_rec.case_id}:{ck.sku}")
            continue
        prim_x, _, _ = extract_primary_x(ck.kind, ck.bench_builder, "collective", shape)
        ordered_ranks, rank_err = _resolve_fabric_ordered_ranks(rec, shape)
        if rank_err is not None or ordered_ranks is None:
            errors.append(rank_err or f"invalid_fabric_geometry:{case_rec.case_id}:bytes={prim_x}")
            continue
        parts = len(ordered_ranks)
        coll_fam, coll_rec = recipe_pair
        norm_abi_fam = normalize_collective_family(uabi_lo)
        if norm_abi_fam == "alltoallv":
            coll_fam, coll_rec = "alltoallv", "alltoall"
        req_algo = _case_collective_algorithm(rec).strip().lower()

        peer_traffic_dict: dict[str, object] | None = None
        local_copy_bytes: tuple[int, ...] | None = None
        a2av_meta: dict[str, Any] = {}
        if coll_fam == "alltoallv":
            try:
                (
                    peer_traffic_dict,
                    local_copy_bytes,
                    _offdiag_mat,
                    wire_bytes,
                    api_bytes,
                    a2av_meta,
                ) = decode_alltoallv_peer_traffic(rec, ordered_ranks)
            except Exception as exc:
                errors.append(f"alltoallv_split_decode_error:{case_rec.case_id}:{exc}")
                continue
            eff_prim_x = max(1, int(round(api_bytes or wire_bytes or prim_x)))
        else:
            if prim_x <= 0:
                errors.append(f"invalid_fabric_geometry:{case_rec.case_id}:bytes={prim_x}")
                continue
            wire_bytes = fabric_wire_bytes_from_api(coll_fam, parts, float(prim_x))
            api_bytes = fabric_api_bytes_per_rank(coll_fam, parts, float(prim_x))
            eff_prim_x = prim_x

        req_devices = max(parts, max(ordered_ranks) + 1)
        align = math.lcm(FABRIC_DEVICE_ALIGN, parts)
        num_devices = ((req_devices + align - 1) // align) * align
        if coll_fam == "pp_p2p":
            cfg_tp = 1
            cfg_dp = max(1, num_devices // parts)
            cfg_pp = parts
            comm_axis = "pp"
        else:
            use_tp_axis = parts in {2, 4, 8}
            cfg_tp = parts if use_tp_axis else 1
            cfg_dp = (num_devices // parts) if use_tp_axis else parts
            cfg_pp = 1 if use_tp_axis else max(1, num_devices // parts)
            comm_axis = "tp" if use_tp_axis else "dp"
        clk_key = round(float(rec.normalized_clock_mhz), CLOCK_GROUP_ROUND_DIGITS)
        cache_key = (ck.sku, num_devices, cfg_tp, cfg_dp, cfg_pp, clk_key)
        parsed = parsed_cache.get(cache_key)
        if parsed is None:
            raw = compose_case(
                "qwen3-32b",
                hardware=ck.sku,
                tp=cfg_tp,
                dp=cfg_dp,
                ep=1,
                pp=cfg_pp,
                layers=max(1, cfg_pp),
                num_devices=num_devices,
                prompt_tokens=DEFAULT_PROMPT_TOKENS,
                output_tokens=1,
                concurrency=1,
            )
            raw = apply_sku_observed_clock(raw, clk_key)
            parsed = parse_case(raw)
            parsed_cache[cache_key] = parsed

        sh = (1, max(1, eff_prim_x))
        eff_req_algo = (
            ""
            if (coll_fam == "pp_p2p" or _is_ub_fullmesh_placeholder_ring(rec, parsed, req_algo, nom))
            else req_algo
        )
        eff_dt = _norm_dtype_token(ck.dtypes.get("input") or ck.dtypes.get("x") or shape.get("dtype") or "") or parsed.model.activation_dtype
        peer_decl: Any = None
        if peer_traffic_dict is not None:
            raw_rows = peer_traffic_dict.get("rows")
            if isinstance(raw_rows, Sequence):
                peer_decl = PeerTraffic(
                    rows=tuple(PeerTrafficRow(idx, tuple(float(v) for v in row)) for idx, row in enumerate(raw_rows)),
                    model=Slot.of("matrix"),
                )
        raw_a2av_splits = a2av_meta.get("split_sizes")
        send_splits_t = (
            tuple(int(v) for v in raw_a2av_splits)
            if isinstance(raw_a2av_splits, Sequence) and not isinstance(raw_a2av_splits, (str, bytes)) and raw_a2av_splits and isinstance(raw_a2av_splits[0], int)
            else ()
        )
        op_spec = _build_standalone_collective_node(
            op_id=f"fabric.{case_rec.case_id}",
            coll_fam=coll_fam,
            coll_rec=coll_rec,
            phase="decode",
            layer_idx=0,
            shape_t=sh,
            eff_dt=eff_dt,
            wire_bytes=wire_bytes,
            api_bytes=api_bytes,
            comm_axis=comm_axis,
            comm_size=parts,
            ordered_ranks=ordered_ranks,
            requests=("fabric:0",),
            uabi_raw=ck.upstream_abi,
            req_algo=eff_req_algo,
            peer_traffic=peer_decl,
            send_split_sizes=send_splits_t,
            local_copy_bytes=float(max(local_copy_bytes, default=0)) if local_copy_bytes is not None else 0.0,
        )
        try:
            res, entered_mods = _trace_entered_operator_modules(
                REPO_ROOT,
                partial(operator_costs_logical, parsed, [op_spec]),
            )
            op_rows = res.get("operators") or ()
            if len(op_rows) != 1:
                errors.append(f"fabric_operator_row_count_invalid:{case_rec.case_id}:count={len(op_rows)}")
                continue
            op_row = op_rows[0]
            receipt = op_row.get("transport_obligations")
            bound_ms = op_row.get("transport_bound_ms")
            eval_groups = op_row.get("evaluated_group_ranks")
            if not isinstance(receipt, Mapping) or bound_ms is None or not eval_groups:
                errors.append(f"fabric_receipt_missing:{case_rec.case_id}")
                continue
            if eval_groups != [list(ordered_ranks)]:
                errors.append(
                    f"fabric_rank_placement_mismatch:{case_rec.case_id}:"
                    f"requested={list(ordered_ranks)}:evaluated={eval_groups}"
                )
                continue
            selected_algo = str(receipt.get("algorithm") or "").strip().lower()
            if eff_req_algo and selected_algo != eff_req_algo and coll_fam != "pp_p2p":
                errors.append(
                    f"collective_algorithm_mismatch:{case_rec.case_id}:requested={eff_req_algo}:selected={selected_algo}"
                )
                continue
            tier_err = _validate_fabric_link_tiers(_case_link_tiers(rec), receipt)
            if tier_err is not None:
                errors.append(f"fabric_link_tier_mismatch:{case_rec.case_id}:{tier_err}")
                continue
            pred_us = float(op_row["duration_ms"]) * US_PER_MS
            first_eval_rank = int(eval_groups[0][0])
            eval_replica = first_eval_rank // max(1, int(cfg_pp) * int(cfg_tp))
            l_star_us = _compute_op_row_l_star_us(parsed, op_spec, op_row, replica=eval_replica)
            wire_total = float(receipt.get("total_wire_bytes") or 0.0)
            pred_nodes = (case_rec.timed_nodes[0],) if len(case_rec.timed_nodes) == 1 else DEFAULT_TIMED_NODES
            bind_case_prediction_reference(
                case_rec,
                pred_us=pred_us,
                l_star_us=l_star_us,
                timed_nodes=pred_nodes,
                participating_ranks=tuple(int(r) for r in eval_groups[0]),
                clock_operator=SIM_CLOCK_OPERATOR,
                normalized_clock_mhz=clk_key,
                sku=ck.sku,
                nominal_spec=nom,
            )
        except TimeoutError:
            raise
        except CampaignIntegrityError as exc:
            errors.append(f"fabric_binding_error:{case_rec.case_id}:{exc}")
            continue
        except Exception as exc:
            errors.append(f"fabric_eval_error:{case_rec.case_id}:{type(exc).__name__}:{exc}")
            continue

        fspec = frozen_grid.get(case_rec.case_id) if frozen_grid is not None else None
        canon_family = (
            fspec.family if fspec is not None
            else (coll_fam if coll_fam == "alltoallv" else resolve_canonical_family(rec))
        )
        eff_arch = ck.soc_arch or nom.soc_arch
        m2_disp = (
            fspec.m2_disposition if fspec is not None
            else classify_m2_aclgraph_censoring(
                eff_arch, case_rec.capture_mode, rec.env_fingerprint_id,
                case_rec.p50_us, cv_pct=_case_cv_pct(rec), timer=rec.timer,
            )
        )
        suspected_floor = m2_disp in {
            M2_DISPOSITION_FLOOR_DISQUALIFIED,
            M2_DISPOSITION_FLOOR_AMBIGUOUS,
            M2_DISPOSITION_FLOOR_CENSORED,
        }
        band = fspec.band if fspec is not None else BAND_C
        raw_ape, eff_ape = effective_ape_pct(pred_us, case_rec.p50_us, band)
        samples.append(ScoredSample(
            case_id=case_rec.case_id,
            sku=ck.sku,
            soc_arch=eff_arch,
            level=rec.level,
            kind=ck.kind,
            family=canon_family,
            bench_builder=ck.bench_builder,
            upstream_abi=ck.upstream_abi,
            capture_mode=case_rec.capture_mode,
            p50_us=case_rec.p50_us,
            pred_us=pred_us,
            l_star_us=l_star_us,
            cv_pct=_case_cv_pct(rec),
            observed_clock_mhz=case_rec.observed_clock_mhz,
            raw_ape_pct=raw_ape,
            effective_ape_pct=eff_ape,
            band=band,
            primary_x=(fspec.primary_x if fspec is not None else eff_prim_x),
            is_dense_gemm=False,
            gemm_tiles=None,
            work_bytes=wire_total,
            regime=(fspec.regime if fspec is not None else ""),
            regime_frozen=(fspec is not None),
            fixed_slice_key=build_fixed_slice_key(rec),
            suspected_capture_floor=suspected_floor,
            implementation=selected_algo,
            recipe=coll_rec,
            shape=dict(shape),
            env_fingerprint_id=rec.env_fingerprint_id,
            timing_mode=case_rec.timing_mode,
            entered_modules=entered_mods,
            acquisition_uid=case_rec.acquisition_uid,
            boundary=case_rec.boundary,
            split=case_rec.split,
            timer=rec.timer,
            cold_coverage_verified=bool(case_rec.cold_coverage_verified),
            m2_disposition=m2_disp,
            arrival_skew_inclusive=(
                fspec.arrival_skew_inclusive if fspec is not None else is_s1_joint_arrival_skew_inclusive(rec)
            ),
            heldout_device_trace_linked=(
                fspec.heldout_device_trace_linked if fspec is not None else has_linked_heldout_device_trace(rec)
            ),
            empty_control_p50_us=(fspec.empty_control_p50_us if fspec is not None else None),
            empty_control_band_us=(fspec.empty_control_band_us if fspec is not None else None),
        ))
    return samples, errors


def evaluate_standalone_unmapped_cases(
    records: Sequence[BoundCampaignCase],
    nominal_specs: Mapping[str, Any],
    *,
    frozen_grid: Mapping[str, FrozenTargetSpec] | None = None,
    workers: int = 1,
    cell_timeout_s: int = DEFAULT_CELL_TIMEOUT_S,
) -> tuple[list[ScoredSample], list[str]]:
    """[Cohesive-Pipeline] Evaluate unmapped non-collective L1/L2 cases standalone via live ``mindie_sim``."""
    from mindie_agent.sim import operator_costs

    if not records:
        return [], []
    if int(workers) > 1 and len(records) > 1:
        return _dispatch_record_shards(
            _worker_eval_standalone_shard,
            records,
            nominal_specs,
            frozen_grid,
            int(workers),
            cell_timeout_s=cell_timeout_s,
        )
    parsed_cache: dict[tuple[str, int, int, int, int, float], Any] = {}
    mc2_parsed_cache: dict[tuple[str, int, int, int, int, tuple[int, ...], float], Any] = {}
    samples: list[ScoredSample] = []
    errors: list[str] = []

    for rec in records:
        ck = rec.canonical_key
        case_rec = rec.case
        nom = nominal_specs.get(ck.sku)
        if nom is None:
            errors.append(f"unknown_standalone_sku:{case_rec.case_id}:{ck.sku}")
            continue
        shape = _case_shape(rec)
        clk_key = round(float(rec.normalized_clock_mhz), CLOCK_GROUP_ROUND_DIGITS)
        is_l2 = rec.level == "L2" or ck.kind == "subgraph"
        is_mc2_l1 = (not is_l2) and _is_mc2_dispatch_combine_record(
            ck.bench_builder, ck.upstream_abi, resolve_canonical_family(rec),
        )
        raw_ranks = ck.ordered_rank_placement.value_or(()) or case_rec.participating_ranks or (0,)
        eff_ranks_t = tuple(int(r) for r in raw_ranks)
        try:
            if is_mc2_l1:
                parsed = _build_standalone_mc2_parsed_for_ranks(
                    ck.sku,
                    clk_key,
                    eff_ranks_t,
                    parsed_cache=mc2_parsed_cache,
                )
            else:
                parsed = _build_standalone_parsed_for_ranks(
                    ck.sku,
                    clk_key,
                    eff_ranks_t,
                    parsed_cache=parsed_cache,
                )
            eval_replica, exec_single_ranks = _resolve_standalone_replica_for_rank(
                parsed,
                eff_ranks_t[0] if eff_ranks_t else 0,
                stage=0,
            )
        except TimeoutError:
            raise
        except CampaignIntegrityError as exc:
            errors.append(f"standalone_binding_error:{case_rec.case_id}:{exc}")
            continue
        except Exception as exc:
            errors.append(f"standalone_eval_error:{case_rec.case_id}:{type(exc).__name__}:{exc}")
            continue
        dummy_entry = ReverseIndexEntry.create(
            cell_id="standalone",
            stage="s0_local",
            scope="target",
            native_layer=0,
            replica=eval_replica,
            rank=Slot.of(exec_single_ranks[0]),
            op_id=f"standalone.{case_rec.case_id}",
            sku=ck.sku,
            phase="prefill" if int(_safe_int(shape.get("is_prefill")) or 0) > 0 else "decode",
        )
        dummy_ref = BoundReverseIndexRef(
            entry=dummy_entry,
            case_id=case_rec.case_id,
            level="L2" if is_l2 else "L1",
            block_stage=str(case_rec.extra_fields.get("block_stage") or ""),
            bench_builder=ck.bench_builder,
            motif=str(case_rec.extra_fields.get("motif") or ""),
            native_layer_explicit=False,
        )
        clock_op = str(case_rec.clock_operator or SIM_CLOCK_OPERATOR).strip().lower()
        used_recipe = ck.bench_builder
        try:
            if is_l2:
                l2_res, entered_mods = _trace_entered_operator_modules(
                    REPO_ROOT,
                    partial(_replay_l2_subgraph_with_rows, rec, dummy_ref, {}, (), (), parsed=parsed),
                )
                if l2_res is None:
                    errors.append(f"unmatched_standalone_l2:{case_rec.case_id}:{ck.bench_builder}")
                    continue
                pred_us, l_star_us, matched_rows = l2_res
                pred_nodes = tuple(str(n.get("node_id") or "") for n in (ck.timed_nodes.value_or(())))
                executed_ranks = _resolve_standalone_l2_executed_ranks(
                    parsed, matched_rows, fallback_replica=eval_replica,
                )
            else:
                node_doc: dict[str, Any] = {
                    "builder": ck.bench_builder,
                    "kind": ck.kind,
                    "upstream_abi": ck.upstream_abi,
                    "shape": shape,
                    "dtypes": dict(ck.dtypes),
                    "quant_meta": dict(ck.quant_meta),
                    "extra_fields": dict(case_rec.extra_fields),
                }
                op_spec = _build_standalone_l2_op_spec(
                    node_doc,
                    nid=case_rec.case_id,
                    parsed=parsed,
                    ref=dummy_ref,
                    eff_ranks_t=eff_ranks_t if len(eff_ranks_t) >= MIN_FABRIC_PARTICIPANTS else (),
                    rec=rec,
                )
                if op_spec is None:
                    errors.append(f"unknown_standalone_builder:{case_rec.case_id}:{ck.bench_builder}")
                    continue
                used_recipe = _logical_recipe(op_spec) or ck.bench_builder
                res, entered_mods = _trace_entered_operator_modules(
                    REPO_ROOT,
                    partial(operator_costs, parsed, [op_spec], replica=eval_replica),
                )
                op_rows = res.get("operators") or ()
                if len(op_rows) != 1:
                    errors.append(f"standalone_operator_row_count_invalid:{case_rec.case_id}:count={len(op_rows)}")
                    continue
                op_row = op_rows[0]
                pred_us = float(op_row["duration_ms"]) * US_PER_MS
                exec_rep, executed_ranks = _extract_executed_ranks_from_op_row(
                    parsed, op_spec, op_row, fallback_replica=eval_replica,
                )
                l_star_us = _compute_op_row_l_star_us(parsed, op_spec, op_row, replica=exec_rep)
                pred_nodes = (case_rec.timed_nodes[0],) if len(case_rec.timed_nodes) == 1 else DEFAULT_TIMED_NODES
            bind_case_prediction_reference(
                case_rec,
                pred_us=pred_us,
                l_star_us=l_star_us,
                timed_nodes=pred_nodes,
                participating_ranks=executed_ranks,
                clock_operator=clock_op,
                normalized_clock_mhz=clk_key,
                sku=ck.sku,
                nominal_spec=nom,
            )
        except TimeoutError:
            raise
        except CampaignIntegrityError as exc:
            errors.append(f"standalone_binding_error:{case_rec.case_id}:{exc}")
            continue
        except Exception as exc:
            errors.append(f"standalone_eval_error:{case_rec.case_id}:{type(exc).__name__}:{exc}")
            continue

        fspec = frozen_grid.get(case_rec.case_id) if frozen_grid is not None else None
        canon_family = fspec.family if fspec is not None else resolve_canonical_family(rec)
        eff_arch = ck.soc_arch or nom.soc_arch
        m2_disp = (
            fspec.m2_disposition if fspec is not None
            else classify_m2_aclgraph_censoring(
                eff_arch, case_rec.capture_mode, rec.env_fingerprint_id,
                case_rec.p50_us, cv_pct=_case_cv_pct(rec), timer=rec.timer,
            )
        )
        suspected_floor = m2_disp in {
            M2_DISPOSITION_FLOOR_DISQUALIFIED,
            M2_DISPOSITION_FLOOR_AMBIGUOUS,
            M2_DISPOSITION_FLOOR_CENSORED,
        }
        band = fspec.band if fspec is not None else BAND_B
        raw_ape, eff_ape = effective_ape_pct(pred_us, case_rec.p50_us, band)
        prim_x, kv_len, seqs = extract_primary_x(ck.kind, ck.bench_builder, canon_family, shape)
        samples.append(ScoredSample(
            case_id=case_rec.case_id,
            sku=ck.sku,
            soc_arch=eff_arch,
            level=rec.level,
            kind=ck.kind,
            family=canon_family,
            bench_builder=ck.bench_builder,
            upstream_abi=ck.upstream_abi,
            capture_mode=case_rec.capture_mode,
            p50_us=case_rec.p50_us,
            pred_us=pred_us,
            l_star_us=l_star_us,
            cv_pct=_case_cv_pct(rec),
            observed_clock_mhz=case_rec.observed_clock_mhz,
            raw_ape_pct=raw_ape,
            effective_ape_pct=eff_ape,
            band=band,
            primary_x=fspec.primary_x if fspec is not None else prim_x,
            is_dense_gemm=fspec.is_dense_gemm if fspec is not None else False,
            gemm_tiles=fspec.gemm_tiles if fspec is not None else None,
            work_bytes=fspec.acquisition_work_bytes if fspec is not None else 0.0,
            regime=(fspec.regime if fspec is not None else ""),
            regime_frozen=(fspec is not None),
            fixed_slice_key=build_fixed_slice_key(rec),
            kv_len=fspec.kv_len if fspec is not None else kv_len,
            sequences=fspec.sequences if fspec is not None else seqs,
            suspected_capture_floor=suspected_floor,
            implementation=ck.upstream_abi,
            recipe=used_recipe,
            is_tile_cliff=is_off_grid_tile_cliff(fspec.primary_x if fspec is not None else prim_x),
            shape=dict(shape),
            env_fingerprint_id=rec.env_fingerprint_id,
            timing_mode=case_rec.timing_mode,
            entered_modules=entered_mods,
            acquisition_uid=case_rec.acquisition_uid,
            boundary=case_rec.boundary,
            split=case_rec.split,
            timer=rec.timer,
            cold_coverage_verified=bool(case_rec.cold_coverage_verified),
            m2_disposition=m2_disp,
            arrival_skew_inclusive=(
                fspec.arrival_skew_inclusive if fspec is not None else is_s1_joint_arrival_skew_inclusive(rec)
            ),
            heldout_device_trace_linked=(
                fspec.heldout_device_trace_linked if fspec is not None else has_linked_heldout_device_trace(rec)
            ),
            empty_control_p50_us=(fspec.empty_control_p50_us if fspec is not None else None),
            empty_control_band_us=(fspec.empty_control_band_us if fspec is not None else None),
        ))
    return samples, errors


# ---------------------------------------------------------------------------
# Operator-Module Operator Coverage Table (AST + 43x16 Catalog + Law 5 Silicon)
# ---------------------------------------------------------------------------
def _enumerate_operator_modules(repo_root: Path) -> list[str]:
    op_root = repo_root / "mindie_agent" / "sim" / "prediction" / "operators"
    if not op_root.is_dir():
        return []
    out: list[str] = []
    for path in sorted(op_root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        out.append(path.relative_to(repo_root).as_posix())
    return out


def _compute_ast_reachable_operator_modules(repo_root: Path) -> set[str]:
    """Reuse ``scripts/_arch_governance_ag015.py`` reachability solver verbatim."""
    import _arch_governance_ag015 as ag015

    resolved = repo_root.resolve()
    governed = ag015._enumerate_governed_files(resolved)
    parsed_py: dict[PurePosixPath, ast.Module] = {}
    texts: dict[PurePosixPath, str] = {}
    sim_mod_to_rel: dict[str, PurePosixPath] = {}
    for rel in governed:
        if rel.suffix != ".py":
            continue
        try:
            text = (resolved / rel).read_text(encoding="utf-8")
            tree = ast.parse(text, filename=rel.as_posix())
        except TimeoutError:
            raise
        except (OSError, SyntaxError):
            continue
        texts[rel] = text
        parsed_py[rel] = tree
        if rel.parts[0] == "mindie_sim":
            sim_mod_to_rel[ag015._module_name_for_rel(rel)] = rel
    indices = {
        mod: ag015._build_module_index(mod, rel, parsed_py[rel], sim_mod_to_rel)
        for mod, rel in sorted(sim_mod_to_rel.items())
    }
    seeds, _ = ag015._check_public_entrypoint_contract(resolved, indices)
    impl_entries, _ = ag015._parse_implementations_registry(indices)
    stack_plugins = ag015._parse_builtin_stack_plugins(indices)
    manifest_witnesses = ag015._stack_manifest_recipe_witnesses(resolved, governed)
    solver = ag015._ReachabilitySolver(
        indices, sim_mod_to_rel, impl_entries, stack_plugins, manifest_witnesses, texts,
    )
    solver.solve(seeds)
    return {
        sim_mod_to_rel[mod].as_posix()
        for mod in solver.reached_modules
        if mod in sim_mod_to_rel and sim_mod_to_rel[mod].parts[:3] == ("mindie_sim", "prediction", "operators")
    }


def _resolve_module_rel_path(repo_root: Path, dotted_module: str) -> str:
    """Resolve a dotted Python module path to its ``.py`` or ``/__init__.py`` path."""
    rel_base = dotted_module.replace(".", "/")
    file_rel = f"{rel_base}.py"
    if (repo_root / file_rel).is_file():
        return file_rel
    pkg_rel = f"{rel_base}/__init__.py"
    if (repo_root / pkg_rel).is_file():
        return pkg_rel
    return file_rel


_CODE_OP_REL_PATH_UNSET = object()
_CODE_OP_REL_PATH_CACHE: dict[tuple[str, str], dict[str, str | None]] = {}


def _resolve_code_op_rel_path(
    code: Any,
    code_cache: dict[str, str | None],
    op_prefix: str,
    root_len: int,
) -> str | None:
    """Resolve static operator-module relative path for one code object via filename lookup."""
    fname = code.co_filename
    if not fname.startswith(op_prefix) or code.co_name == "<module>":
        return None
    rel = code_cache.get(fname, _CODE_OP_REL_PATH_UNSET)
    if rel is _CODE_OP_REL_PATH_UNSET:
        rel = fname[root_len:]
        code_cache[fname] = rel
    return rel if isinstance(rel, str) else None


def _trace_via_sys_monitoring(
    root_prefix: str,
    op_prefix: str,
    fn: Any,
) -> tuple[bool, Any, tuple[str, ...]]:
    """Run ``fn()`` under Python 3.12 PEP 669 ``PY_START`` without ``DISABLE`` or ``restart_events``."""
    mon = getattr(sys, "monitoring", None)
    if mon is None:
        return False, None, ()
    tool_id = mon.PROFILER_ID
    if mon.get_tool(tool_id) is not None:
        return False, None, ()
    entered: set[str] = set()
    code_cache = _CODE_OP_REL_PATH_CACHE.setdefault((root_prefix, op_prefix), {})
    root_len = len(root_prefix)

    def _on_start(code: Any, _offset: int) -> None:
        # Reject unrelated frames before calling the Python path resolver.
        if code.co_filename.startswith(op_prefix) and (
            rel := _resolve_code_op_rel_path(code, code_cache, op_prefix, root_len)
        ) is not None:
            entered.add(rel)
        return None

    mon.use_tool_id(tool_id, "mindie_law5_op_cov")
    try:
        mon.register_callback(tool_id, mon.events.PY_START, _on_start)
        mon.set_events(tool_id, mon.events.PY_START)
        result = fn()
    finally:
        mon.set_events(tool_id, 0)
        mon.register_callback(tool_id, mon.events.PY_START, None)
        mon.free_tool_id(tool_id)
    return True, result, tuple(sorted(entered))


def _trace_entered_operator_modules(
    repo_root: Path,
    fn: Any,
) -> tuple[Any, tuple[str, ...]]:
    """Run ``fn()`` and record operator modules whose functions were genuinely entered."""
    resolved_root = repo_root.resolve()
    root_prefix = str(resolved_root) + "/"
    op_prefix = str(resolved_root / "mindie_agent" / "sim" / "prediction" / "operators") + "/"
    ok, mon_result, mon_entered = _trace_via_sys_monitoring(root_prefix, op_prefix, fn)
    if ok:
        return mon_result, mon_entered
    entered: set[str] = set()
    code_cache = _CODE_OP_REL_PATH_CACHE.setdefault((root_prefix, op_prefix), {})
    root_len = len(root_prefix)
    prev_profiler = sys.getprofile()

    def _profile_hook(frame: Any, event: str, _arg: Any) -> None:
        if event != "call":
            return
        rel = _resolve_code_op_rel_path(frame.f_code, code_cache, op_prefix, root_len)
        if rel is not None:
            entered.add(rel)

    sys.setprofile(_profile_hook)
    try:
        result = fn()
    finally:
        sys.setprofile(prev_profiler)
    return result, tuple(sorted(entered))


def _build_hit_resolvers(
    repo_root: Path = REPO_ROOT,
) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
    from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry

    impl_to_rel: dict[str, str] = {}
    recipe_to_rel: dict[str, str] = {}
    for descriptor in DefaultLeafFamilyRegistry().descriptors():
        mod = type(descriptor.kernel).__module__
        if mod.startswith("mindie_agent.sim.prediction.operators."):
            rel = _resolve_module_rel_path(repo_root, mod)
            recipe_to_rel[descriptor.family_name] = rel
            impl_to_rel.update(dict.fromkeys(descriptor.owned_implementation_ids, rel))
    family_inits: dict[str, list[str]] = defaultdict(list)
    for rel in _enumerate_operator_modules(repo_root):
        parts = PurePosixPath(rel).parts
        if len(parts) >= OPERATOR_FAMILY_PATH_MIN_PARTS and parts[OPERATOR_MODULE_PART_INDEX] == "__init__.py":
            family_inits[parts[OPERATOR_FAMILY_PART_INDEX]].append(rel)
    return impl_to_rel, recipe_to_rel, family_inits


def _detect_zero_def_operator_modules(
    repo_root: Path,
    all_operator_modules: Sequence[str],
) -> frozenset[str]:
    """Identify operator modules that contain zero ``def``/``async def`` declarations."""
    zero_defs: set[str] = set()
    for rel in all_operator_modules:
        fpath = repo_root / rel
        if not fpath.is_file():
            continue
        try:
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=rel)
        except TimeoutError:
            raise
        except (OSError, SyntaxError):
            continue
        has_fn = any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            for node in ast.walk(tree)
        )
        if not has_fn:
            zero_defs.add(rel)
    return frozenset(zero_defs)


def _record_op_module_hit(
    counter: Counter[str],
    *,
    family: str,
    recipe: str,
    implementation: str,
    impl_to_rel: Mapping[str, str],
    recipe_to_rel: Mapping[str, str],
    family_inits: Mapping[str, Sequence[str]],
    entered_modules: Sequence[str] = (),
    diagnostic_counter: Counter[str] | None = None,
) -> None:
    """Credit ONLY genuinely entered modules as active; record selected names as diagnostic only."""
    _ = family, family_inits
    if diagnostic_counter is not None:
        if implementation and implementation in impl_to_rel:
            diagnostic_counter[impl_to_rel[implementation]] += 1
        if recipe and recipe in recipe_to_rel:
            diagnostic_counter[recipe_to_rel[recipe]] += 1
    for mod_rel in entered_modules:
        if mod_rel:
            counter[mod_rel] += 1


def _record_prepared_step_hits(
    prep: Any,
    hits: Counter[str],
    impl_to_rel: Mapping[str, str],
    recipe_to_rel: Mapping[str, str],
    family_inits: Mapping[str, Sequence[str]],
    *,
    entered_modules: Sequence[str] = (),
    diagnostic_hits: Counter[str] | None = None,
) -> None:
    """Record active entered-frame hits; selected implementation/recipe names go to diagnostics only."""
    from mindie_agent.sim.prediction.spine import PreparedStep

    if isinstance(prep, PreparedStep):
        for op in prep.operators:
            meta = _extract_metadata_dict(op)
            prog = meta.get("program_execution")
            impl_id = str(prog.get("implementation") or "") if isinstance(prog, Mapping) else ""
            _record_op_module_hit(
                hits,
                family=_logical_family(op),
                recipe=_logical_recipe(op),
                implementation=impl_id,
                impl_to_rel=impl_to_rel,
                recipe_to_rel=recipe_to_rel,
                family_inits=family_inits,
                diagnostic_counter=diagnostic_hits,
            )
        for _rep, rk_nodes in prep.graph.executable_nodes:
            for spec in rk_nodes:
                meta = _extract_metadata_dict(spec)
                prog = meta.get("program_execution")
                impl_id = str(prog.get("implementation") or "") if isinstance(prog, Mapping) else ""
                _record_op_module_hit(
                    hits,
                    family=_logical_family(spec),
                    recipe=_logical_recipe(spec),
                    implementation=impl_id,
                    impl_to_rel=impl_to_rel,
                    recipe_to_rel=recipe_to_rel,
                    family_inits=family_inits,
                    diagnostic_counter=diagnostic_hits,
                )
    for mod_rel in entered_modules:
        if mod_rel:
            hits[mod_rel] += 1


def _parse_catalog_probe(
    probe: tuple[Any, ...],
) -> tuple[str, str, str, str | None, int, int, int | None, str, int, int, int, int]:
    """Unpack a 12-field (or legacy 9-field) catalog probe without altering dimensions."""
    if len(probe) == CATALOG_PROBE_FULL_ARITY:
        model_id, sku, phase, quant, ep, tp, fused_mc2, graph_capture, mtp_tokens, dp, pp, layers = probe
        return (
            str(model_id), str(sku), str(phase), quant, int(ep), int(tp),
            fused_mc2, str(graph_capture), int(mtp_tokens), int(dp), int(pp), int(layers),
        )
    if len(probe) == CATALOG_PROBE_LEGACY_ARITY:
        model_id, sku, phase, quant, ep, tp, fused_mc2, graph_capture, mtp_tokens = probe
        return (
            str(model_id), str(sku), str(phase), quant, int(ep), int(tp),
            fused_mc2, str(graph_capture), int(mtp_tokens), 1, 1, CATALOG_OVERLAY_LAYERS,
        )
    raise ValueError(f"invalid_catalog_probe_arity:{len(probe)}")


def _format_catalog_probe_id(probe: tuple[Any, ...], reason: str = "") -> str:
    """Format canonical probe identity including deployment dimensions and layer scope."""
    model_id, sku, phase, quant, ep, tp, fused_mc2, graph_capture, mtp_tokens, dp, pp, layers = _parse_catalog_probe(probe)
    ident = (
        f"{model_id}|{sku}|{phase}|quant={quant}|dp={dp}|tp={tp}|ep={ep}|pp={pp}|"
        f"layers={layers}|mc2={fused_mc2}|cap={graph_capture}|mtp={mtp_tokens}"
    )
    return f"{ident}|{reason}" if reason else ident


def _prepared_case_matches_probe(
    prep: Any,
    *,
    dp: int,
    tp: int,
    ep: int,
    pp: int,
    layers: int,
) -> bool:
    """Verify prepared case deployment dimensions and layer scope exactly match the probe."""
    case_obj = getattr(prep, "case", None)
    runtime = getattr(case_obj, "runtime", None)
    parallel = getattr(runtime, "parallel", None)
    model = getattr(case_obj, "model", None)
    if parallel is None or model is None:
        return False
    actual_dims = (int(parallel.dp), int(parallel.tp), int(parallel.ep), int(parallel.pp))
    if actual_dims != (int(dp), int(tp), int(ep), int(pp)):
        return False
    actual_layers = int(getattr(model, "layers", 0) or len(getattr(model, "layer_plans", ()) or ()))
    return actual_layers == int(layers)


def _plan_catalog_probe_deployment(
    model_id: str, requested_ep: int, requested_tp: int,
) -> tuple[int, int, int, int, int]:
    """Plan legal ``(dp, tp, ep, pp, layers)`` that reaches the requested mechanism natively."""
    from mindie_agent.sim.compose import _resolve_model_spec

    spec = _resolve_model_spec(model_id)
    total_layers = max(CATALOG_MIN_PROBE_LAYERS, int(getattr(spec, "layers", CATALOG_MIN_PROBE_LAYERS) or CATALOG_MIN_PROBE_LAYERS))
    layer_plans = getattr(spec, "layer_plans", None) or ()
    moe_indices = [
        idx for idx, lp in enumerate(layer_plans)
        if "moe" in str(getattr(lp, "ffn", "") or "").lower()
    ]
    tp = max(1, int(requested_tp))
    if requested_ep > 1 and moe_indices:
        first_moe = moe_indices[0]
        moe_lp = layer_plans[first_moe]
        n_exp = int(getattr(moe_lp, "experts", 0) or getattr(moe_lp, "num_experts", 0) or 0)
        if n_exp <= 0 or (n_exp >= requested_ep and n_exp % requested_ep == 0):
            ep = int(requested_ep)
        else:
            ep = max((d for d in range(1, min(requested_ep, n_exp) + 1) if n_exp % d == 0), default=1)
        layers = min(
            total_layers,
            min(CATALOG_PROBE_MAX_MOE_LAYERS, max(CATALOG_PROBE_MIN_MOE_LAYERS, first_moe + 1)),
        )
    else:
        ep = 1
        tp = tp if requested_ep <= 1 else 1
        layers = min(total_layers, CATALOG_OVERLAY_LAYERS)

    # Ensure every distinct early layer archetype (attention/FFN/indexer/window/noncausal/HC/engram)
    # within the bounded prefix is present so hybrid & sparse-indexed models lower faithfully.
    seen_archetypes: set[tuple[Any, ...]] = set()
    archetype_needed = layers
    for idx, lp in enumerate(layer_plans[: min(total_layers, CATALOG_PROBE_MAX_MOE_LAYERS)], start=1):
        sig = (
            str(getattr(lp, "attention", "") or ""),
            str(getattr(lp, "ffn", "") or ""),
            bool(getattr(lp, "index_topk", 0) or getattr(lp, "indexer", False)),
            bool(getattr(lp, "noncausal_attention", False)),
            bool(getattr(lp, "window", 0)),
            bool(getattr(lp, "hyper_connections", False)),
            bool(getattr(lp, "engram", False)),
            str(getattr(lp, "mla_variant", "") or ""),
        )
        if sig not in seen_archetypes:
            seen_archetypes.add(sig)
            archetype_needed = max(archetype_needed, idx)
    layers = min(total_layers, archetype_needed)

    for lp in layer_plans[:layers]:
        if (
            str(getattr(lp, "indexer_kind", "") or "").strip().lower() == "region_csa"
            and (getattr(lp, "indexer", False) or getattr(lp, "owns_index_k", False) or getattr(lp, "owns_topk", False))
        ):
            req_kv_heads = max(1, int(getattr(lp, "num_kv_heads", 1) or 1))
            if tp < req_kv_heads:
                tp = req_kv_heads

    dp = max(1, (ep + tp - 1) // tp) if ep > 1 else 1
    while ep > 1 and (dp * tp) % ep != 0:
        dp += 1
    return dp, tp, ep, 1, layers


def _sku_quant_capabilities(sku: str) -> tuple[bool, bool]:
    """Return ``(has_fp8, has_fp4)`` directly from hardware profiles (mirrors compose/inputs.py)."""
    from mindie_agent.sim.backends.ascend import profiles as ascend_profiles

    profile = ascend_profiles().get(sku) or {}
    arch = str(profile.get("architecture") or "").strip().lower()
    peaks = (profile.get("device") or {}).get("compute_peaks") or {}
    has_fp8 = arch not in {"a2", "a3"} and any(k in peaks for k in ("fp8", "fp8_e4m3"))
    has_fp4 = arch not in {"a2", "a3"} and any(k in peaks for k in ("mxfp4", "fp4"))
    return has_fp8, has_fp4


def _model_native_spec_method(model_id: str) -> str | None:
    """Return the model's native speculative method (``mtp`` or ``dspark``) or ``None``."""
    from mindie_agent.sim.compose import _resolve_model_spec

    spec = _resolve_model_spec(model_id)
    aux = getattr(spec, "auxiliary", None)
    mtp = getattr(aux, "mtp", None) if aux is not None else None
    if mtp is None:
        return None
    if (
        str(getattr(mtp, "kind", "") or "").strip().lower() in {"dspark", "mtp_dspark", "dflash"}
        or bool(getattr(mtp, "noncausal_query_block", False))
        or str(getattr(mtp, "execution_mode", "") or "").strip().lower() == "block_dspark"
    ):
        return "dspark"
    return "mtp"


def _lower_single_catalog_probe(
    spine: Any,
    probe: tuple[Any, ...],
    *,
    repo_root: Path = REPO_ROOT,
) -> tuple[Any, tuple[str, ...]] | None:
    from mindie_agent.sim import compose_case, parse_case
    from mindie_agent.sim.compose.runtime import resolve_step_contracts
    from mindie_agent.sim.schema.step import StepRequest

    model_id, sku, phase, quant, ep, tp, fused_mc2, graph_capture, mtp_tokens, dp, pp, layers = _parse_catalog_probe(probe)
    is_prefill = phase == "prefill"
    sreq = StepRequest(
        phase=phase,
        tokens=DEFAULT_CATALOG_SEQ_LEN if is_prefill else 1,
        context=0 if is_prefill else DEFAULT_CATALOG_SEQ_LEN,
        sequences=1,
        scope="model",
    )
    try:
        compose_kw: dict[str, Any] = {
            "model": model_id,
            "hardware": sku,
            "layers": layers,
            "prompt_tokens": DEFAULT_CATALOG_SEQ_LEN,
            "output_tokens": 1,
            "concurrency": 1,
            "dp": dp,
            "tp": tp,
            "ep": ep,
            "pp": pp,
            "quant": quant,
            "enable_fused_mc2": fused_mc2,
            "graph_capture_mode": graph_capture,
            "_stack_phase": phase,
        }
        if mtp_tokens > 0:
            compose_kw["spec_method"] = _model_native_spec_method(model_id) or "mtp"
            compose_kw["mtp_proposal_tokens"] = mtp_tokens
            compose_kw["mtp_acceptance_length"] = 1.0
        def _compose_and_lower() -> tuple[Any, Any]:
            raw_case = compose_case(**compose_kw)
            parsed_case = parse_case(raw_case)
            sc_i, qp_i, lp_i = resolve_step_contracts(parsed_case, sreq, phase=phase)
            prep_i = _lower_step_without_structure(
                parsed_case,
                sreq,
                scenario_contract=sc_i,
                runtime_quant_plan=qp_i,
                stack_lowering_plan=lp_i,
            )
            return prep_i, sc_i

        (prep, _), entered_lower = _trace_entered_operator_modules(
            repo_root, _compose_and_lower,
        )
        if not _prepared_case_matches_probe(prep, dp=dp, tp=tp, ep=ep, pp=pp, layers=layers):
            return None
        _run_res, entered_run = _trace_entered_operator_modules(
            repo_root,
            partial(_evaluate_canonical_step, prep.case, sreq),
        )
        entered_mods = tuple(sorted(set(entered_lower) | set(entered_run)))
        return prep, entered_mods
    except TimeoutError:
        raise
    except Exception:
        return None


def _worker_catalog_lowering_chunk(
    task: tuple[Sequence[tuple[Any, ...]], Mapping[str, str], Mapping[str, str], Mapping[str, Sequence[str]], Path],
) -> tuple[Counter[str], list[str]]:
    from mindie_agent.sim.prediction.spine import default_spine

    probes, impl_to_rel, recipe_to_rel, family_inits, repo_root = task
    hits: Counter[str] = Counter()
    failed_probes: list[str] = []
    spine = default_spine()
    for probe in probes:
        _mid, _sku, _ph, _q, ep, tp, _mc2, _cap, _mtp, dp, pp, layers = _parse_catalog_probe(probe)
        lowered = _lower_single_catalog_probe(spine, probe, repo_root=repo_root)
        if lowered is None:
            failed_probes.append(_format_catalog_probe_id(probe, "probe_failed"))
            continue
        prep, entered_mods = lowered
        if not _prepared_case_matches_probe(prep, dp=dp, tp=tp, ep=ep, pp=pp, layers=layers):
            failed_probes.append(_format_catalog_probe_id(probe, "probe_identity_mismatch"))
            continue
        _record_prepared_step_hits(
            prep,
            hits,
            impl_to_rel,
            recipe_to_rel,
            family_inits,
            entered_modules=entered_mods,
        )
    return hits, failed_probes


def _partition_catalog_pairs(
    pairs: Sequence[Any], workers: int,
) -> list[list[Any]]:
    eff_workers = max(1, min(int(workers), len(pairs) or 1))
    chunks: list[list[Any]] = [[] for _ in range(eff_workers)]
    for idx, pair in enumerate(pairs):
        chunks[idx % eff_workers].append(pair)
    return [chunk for chunk in chunks if chunk]


def _build_catalog_lowering_probes(
    eff_models: Sequence[str], eff_skus: Sequence[str],
) -> list[tuple[Any, ...]]:
    """Build legal decode baseline probes plus hardware- and model-valid prefill/quant/EP/MTP overlays."""
    probes: list[tuple[Any, ...]] = []
    base_plan: dict[str, tuple[int, int, int, int, int]] = {}
    moe_plan: dict[str, tuple[int, int, int, int, int]] = {}
    mtp_ok: dict[str, bool] = {}
    for model_id in eff_models:
        base_plan[model_id] = _plan_catalog_probe_deployment(model_id, 1, 1)
        moe_plan[model_id] = _plan_catalog_probe_deployment(model_id, CATALOG_OVERLAY_EP, CATALOG_OVERLAY_TP)
        mtp_ok[model_id] = _model_native_spec_method(model_id) is not None
        b_dp, b_tp, b_ep, b_pp, b_layers = base_plan[model_id]
        for sku in eff_skus:
            probes.append((model_id, sku, "decode", None, b_ep, b_tp, None, "full", 0, b_dp, b_pp, b_layers))

    overlay_skus = [s for s in CATALOG_PRIMARY_OVERLAY_SKUS if s in eff_skus] or list(eff_skus[:2])
    sku_caps = {sku: _sku_quant_capabilities(sku) for sku in overlay_skus}
    for model_id in eff_models:
        b_dp, b_tp, b_ep, b_pp, b_layers = base_plan[model_id]
        m_dp, m_tp, m_ep, m_pp, m_layers = moe_plan[model_id]
        for sku in overlay_skus:
            has_fp8, has_fp4 = sku_caps[sku]
            probes.append((model_id, sku, "prefill", None, b_ep, b_tp, None, "none", 0, b_dp, b_pp, b_layers))
            probes.append((model_id, sku, "decode", "w8a8_dynamic", m_ep, m_tp, 0, "full", 0, m_dp, m_pp, m_layers))
            probes.append((model_id, sku, "decode", "w4a8_dynamic", m_ep, m_tp, None, "full", 0, m_dp, m_pp, m_layers))
            probes.append((model_id, sku, "prefill", "w8a8_dynamic", b_ep, b_tp, None, "none", 0, b_dp, b_pp, b_layers))
            if has_fp8:
                probes.append((model_id, sku, "decode", "mxfp8", b_ep, b_tp, None, "none", 0, b_dp, b_pp, b_layers))
            if has_fp8 and has_fp4:
                probes.append((model_id, sku, "decode", "mxfp8_mxfp4", m_ep, m_tp, None, "full", 0, m_dp, m_pp, m_layers))
            if mtp_ok[model_id]:
                probes.append((model_id, sku, "decode", None, b_ep, b_tp, None, "full", CATALOG_OVERLAY_MTP_TOKENS, b_dp, b_pp, b_layers))
    return probes


def _collect_catalog_lowering_hits(
    impl_to_rel: Mapping[str, str],
    recipe_to_rel: Mapping[str, str],
    family_inits: Mapping[str, Sequence[str]],
    *,
    repo_root: Path = REPO_ROOT,
    workers: int = 1,
    model_ids: Sequence[str] | None = None,
    skus: Sequence[str] | None = None,
) -> tuple[Counter[str], list[str]]:
    """Run ``PredictionSpine`` lowering across models x SKUs and record entered modules."""
    from mindie_agent.sim.backends.ascend import profiles as ascend_profiles

    if model_ids is None:
        model_dirs = (
            repo_root / "mindie_agent" / "sim" / "_data" / "model_configs",
            repo_root / "mindie_agent" / "sim" / "catalog" / "configs",
        )
        eff_models = sorted({
            p.stem for d in model_dirs if d.is_dir() for p in d.glob("*.json")
        })
    else:
        eff_models = list(model_ids)
    eff_skus = list(skus) if skus is not None else sorted(ascend_profiles().keys())
    probes = _build_catalog_lowering_probes(eff_models, eff_skus)
    if not probes:
        return Counter(), []
    eff_workers = max(1, min(int(workers), len(probes)))
    if eff_workers == 1:
        hits, failed = _worker_catalog_lowering_chunk(
            (probes, impl_to_rel, recipe_to_rel, family_inits, repo_root),
        )
        return hits, failed
    chunks = _partition_catalog_pairs(probes, eff_workers)
    tasks = [
        (chunk, dict(impl_to_rel), dict(recipe_to_rel), {k: list(v) for k, v in family_inits.items()}, repo_root)
        for chunk in chunks
    ]
    hits = Counter()
    failed_all: list[str] = []
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        for sub_hits, sub_failed in pool.map(_worker_catalog_lowering_chunk, tasks):
            hits.update(sub_hits)
            failed_all.extend(sub_failed)
    return hits, failed_all


def _run_traced_stage_b_probe(
    repo_root: Path,
    probe_name: str,
    fn: Any,
    stage_b_hits: Counter[str],
    failed: list[str],
) -> None:
    """Execute one Stage B probe under frame-entry tracing and record genuine hits or failures."""
    try:
        _, mods = _trace_entered_operator_modules(repo_root, fn)
        for mod_rel in mods:
            stage_b_hits[mod_rel] += 1
    except TimeoutError:
        raise
    except Exception as exc:
        failed.append(f"stage_b:{probe_name}:{type(exc).__name__}:{exc}")


def _run_stage_b_spine_step(
    spine: Any,
    raw_case: Mapping[str, Any],
    *,
    phase: str,
    tokens: int,
    context: int,
    mutate_parsed: Any = None,
) -> Any:
    """Execute a concrete Stage B model case through the canonical origin."""
    from mindie_agent.sim import parse_case
    from mindie_agent.sim.schema.step import StepRequest

    parsed = parse_case(raw_case)
    if mutate_parsed is not None:
        parsed = mutate_parsed(parsed)
    sreq = StepRequest(phase=phase, tokens=tokens, context=context, sequences=1, scope="model")
    return _evaluate_canonical_step(parsed, sreq)


def _stage_b_probe_diffusion_hccl_and_vector(
    repo_root: Path,
    case_a3: Any,
    case_a5: Any,
    stage_b_hits: Counter[str],
    failed: list[str],
) -> None:
    """[Cohesive-Pipeline] Stage B group 1: builtin families, Diffusion stack/ops, HCCL engines, vector & partial_attention."""
    from dataclasses import replace

    from mindie_agent.contracts.abi_registry import symbols as cann_symbols
    from mindie_agent.sim import compose_case, parse_case
    from mindie_agent.sim.catalog.quant import quant_preset
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
    from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.domain_types import AxisName
    from mindie_agent.sim.ir.leaf_specs import (
        DiffusionBlockParams,
        DiffusionKernelSpec,
        DiffusionSparseAttnParams,
        VectorNormKernelSpec,
    )
    from mindie_agent.sim.ir.op_contracts import OpShardingContract
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
    from mindie_agent.sim.ir.physical_plan import HcclCommGroup
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.execution.operator_replay import operator_costs_logical
    from mindie_agent.sim.prediction.frontend.collective_builders import lower_hccl_logical
    from mindie_agent.sim.prediction.frontend.partial_attention_builders import (
        projection_only_logical,
    )
    from mindie_agent.sim.prediction.operators.collectives.leaf import CollectiveLeaf
    from mindie_agent.sim.prediction.operators.diffusion.leaf import DiffusionLeaf
    from mindie_agent.sim.prediction.operators.vector.leaf import VectorPhysicsKernel
    from mindie_agent.sim.schema.checkpoint import CheckpointProvenance, CheckpointQuantMap
    from mindie_agent.sim.schema.workload import RequestView
    from mindie_agent.sim.stacks.diffusion_native import DiffusionNativeStackAdapter

    _run_traced_stage_b_probe(repo_root, "leaf_descriptors", DefaultLeafFamilyRegistry, stage_b_hits, failed)

    def _run_diffusion() -> None:
        adapter = DiffusionNativeStackAdapter()
        p_d = parse_case(compose_case("hunyuan-video-dit", hardware=CATALOG_PRIMARY_OVERLAY_SKUS[0], layers=1))
        opts = adapter.resolve_options(
            p_d.model, p_d.machine, p_d.runtime.parallel,
            role="single", track="shipping",
            requested_options={"step_cache_interval": 2, "laurel_low_rank": 64, "custom_ops": {"rainfusion": {}}},
            field_origins={},
        )
        ckpt = CheckpointQuantMap(
            provenance=CheckpointProvenance(
                "unquantized/hunyuan-video-dit", "unquantized_native", origin="unquantized_native",
            ),
            native_float_dtype="bf16",
        )
        qp = adapter.resolve_quant_instantiation(
            p_d.model, ckpt, p_d.machine, p_d.runtime.parallel, opts, role="single", phase="denoise_step",
        )
        adapter.select_lowering_plan(p_d.model, qp, p_d.machine, p_d.runtime.parallel, opts)
        tokens, hidden, heads, head_dim = 256, 3072, 24, 128
        block = Slot.of(DiffusionBlockParams(tokens, hidden, laurel_rank=64))
        sparse = Slot.of(DiffusionSparseAttnParams(
            1, heads, head_dim, tokens, tokens, head_dim, head_dim, 0.5,
        ))
        for case, abi_name, symbol, spec in (
            (case_a3, "rainfusion", "RainFusionBlockSparseAttention",
             DiffusionKernelSpec(variant="rainfusion_attention", sparse_attn=sparse)),
            (case_a3, "adalayernorm", "AdaLayerNormFused",
             DiffusionKernelSpec(variant="adalayernorm", block=block)),
            (case_a3, "laurel", "LaurelLowRankResidual", DiffusionKernelSpec(variant="laurel", block=block)),
            (case_a5, "quant_four_over_six_a5", "QuantFourOverSixA5",
             DiffusionKernelSpec(variant="quant_four_over_six_a5", block=block)),
        ):
            op = _stage_b_leaf_op("diffusion", f"mindie_sd_{abi_name}", symbol, spec)
            DiffusionLeaf().build_program(op, resolve_hardware_env(case.machine))

    _run_traced_stage_b_probe(repo_root, "diffusion_native", _run_diffusion, stage_b_hits, failed)

    def _run_hccl() -> None:
        api_bytes = float(DEFAULT_MIN_BATCHED_TOKENS * 2)
        op_node: Any = None
        for fam, algo in (
            ("allreduce", "ring"), ("allreduce", "tree"), ("allgather", "ring"),
            ("reduce_scatter", "ring"), ("alltoall", "direct"),
        ):
            op_node = _build_standalone_collective_node(
                op_id=f"stage_b.{fam}.{algo}",
                coll_fam=fam,
                coll_rec=FABRIC_COLLECTIVE_RECIPES.get(fam, (fam, fam))[1],
                phase="decode",
                layer_idx=0,
                shape_t=(1, DEFAULT_MIN_BATCHED_TOKENS),
                eff_dt="bf16",
                wire_bytes=fabric_wire_bytes_from_api(fam, 4, api_bytes),
                api_bytes=api_bytes,
                comm_axis="tp",
                comm_size=4,
                ordered_ranks=(0, 1, 2, 3),
                requests=("stage_b:0",),
                req_algo=algo,
            )
            operator_costs_logical(case_a3, [op_node])
        for case, expansion, template in (
            (case_a3, "AICPU_TS", "mesh_oneshot"),
            (case_a3, "AIV", "mesh_oneshot"),
            (case_a5, "CCU_SCHED", "mesh_oneshot_v1"),
        ):
            ranks = case.runtime.parallel.tp
            runtime = replace(case.runtime, kernels={"hccl": {"allreduce": {
                "expansion": expansion, "template": template,
            }}})
            collective = replace(
                op_node,
                semantic_kind="allreduce",
                sharding=OpShardingContract(
                    collective=Slot.of("allreduce"),
                    group_axis=Slot.of(AxisName("tp")),
                    wire_bytes=Slot.of(fabric_wire_bytes_from_api("allreduce", ranks, api_bytes)),
                ),
                execution=OpExecutionContract(
                    lowering=OpLoweringContract(implementation=Slot.of("ring_allreduce")),
                ),
            )
            (lowered,) = lower_hccl_logical((collective,), runtime, "bf16", payload_bytes_by_id={collective.op_id: api_bytes})
            declared = lowered.execution.transport.value.collective.value
            hw = resolve_hardware_env(case.machine)
            tier = hw.fabric.value.tier("d2d_intra_node").value
            group = HcclCommGroup("tp:stage_b", tuple(range(ranks)), tier.protocol,
                                  fabric_tier=tier.tier, link_semantics=tier.semantics)
            spec = declared.protocol.value
            op = _stage_b_leaf_op("allreduce", "collectives", "HcclAllReduce", spec, implementation="allreduce")
            op = replace(op, hccl_group=Slot.of(group),
                         abi_binding=replace(op.abi_binding, launch_path="hccl", hccl_expansion_mode=Slot.of(expansion)))
            CollectiveLeaf().build_program(op, hw)

    _run_traced_stage_b_probe(repo_root, "hccl_engines", _run_hccl, stage_b_hits, failed)

    def _run_vector_and_partial() -> None:
        hw = resolve_hardware_env(case_a5.machine)
        vector = VectorPhysicsKernel()
        for label, symbol in (("pointwise", cann_symbols.Add), ("copy", "aclnnInplaceCopy")):
            spec = VectorNormKernelSpec(
                variant="pointwise_alu" if label == "pointwise" else "tensor_move",
                rows=16, width=1024,
            )
            op = _stage_b_leaf_op(f"stage_b.{label}", "vector", symbol, spec)
            vector.build_program(op, hw)
        ring = VectorNormKernelSpec(variant="ring_attention_update", rows=256, width=128,
                                    num_heads=16, head_dim=128,
                                    input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16)
        op_ru = _stage_b_leaf_op("stage_b.ru", "vector", cann_symbols.RingAttentionUpdateV2, ring,
                                implementation="ring_attention_update")
        VectorPhysicsKernel().build_program(op_ru, resolve_hardware_env(case_a5.machine))
        parsed_pa = parse_case(compose_case(
            "qwen3-32b", hardware=CATALOG_PRIMARY_OVERLAY_SKUS[-1], dp=1, tp=1, ep=1, layers=1, num_devices=1,
        ))
        qcfg = quant_preset("bf16", model=Slot.of(parsed_pa.model))
        views = (RequestView(request_id="stage_b:0", q_len=1, context=DEFAULT_CATALOG_SEQ_LEN, samples=True, phase="decode"),)
        projection_only_logical(
            prefix="s0.l0", deps="s0.l0.in", stage=0, plan=parsed_pa.model.layer_plans[0],
            views=views, mode="decode", model=parsed_pa.model,
            parallel=parsed_pa.runtime.parallel, quant=qcfg,
            padded_tokens=1, cache_ids={}, stage_of=lambda _layer: 0,
        )

    _run_traced_stage_b_probe(repo_root, "vector_and_partial_attention", _run_vector_and_partial, stage_b_hits, failed)


def _stage_b_leaf_op(op_id, family, symbol, spec, *, implementation=None):
    from mindie_agent.sim.ir import ResolvedAbiCapability
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT

    abi = ResolvedAbiCapability(implementation or symbol, symbol, True, EMPTY_SLOT,
                                "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, op_id), (op_id,), family, abi, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )


def _stage_b_probe_governed_arch_dispatch(
    repo_root: Path,
    spine: Any,
    case_a3: Any,
    case_a5: Any,
    stage_b_hits: Counter[str],
    failed: list[str],
) -> None:
    """[Cohesive-Pipeline] Stage B group 2: A3/A5 governed dispatch for paged_mla, mla_prolog, hc, grouped_moe, linattn, sharedkv."""
    from dataclasses import replace

    from mindie_agent.contracts.abi_registry.symbols import GroupedMatmul as GROUPED_MATMUL_ABI
    from mindie_agent.contracts.abi_signatures import lookup_abi_signature
    from mindie_agent.sim import compose_case, parse_case
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.domain_types import SymbolName
    from mindie_agent.sim.ir.leaf_specs import (
        AttentionKernelSpec,
        AttnResParams,
        GdnParams,
        GroupedMatrixParams,
        HyperConnKernelSpec,
        KdaParams,
        MatrixKernelSpec,
        MhcParams,
        MlaParams,
        MlaPrologParams,
        PagedAttentionParams,
        RecurrentKernelSpec,
        SharedKvParams,
    )
    from mindie_agent.sim.ir.op_execution_contracts import (
        NativeAttentionContract,
        OpAttentionContract,
        OpExecutionContract,
        OpLoweringContract,
    )
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.execution.operator_replay import operator_costs_logical
    from mindie_agent.sim.prediction.frontend import paged_mla_builders
    from mindie_agent.sim.prediction.operators.attention.leaf import SFA_V1_ABI
    from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import (
        DSL_FLASH_ABI,
        FIA_ABI,
    )
    from mindie_agent.sim.prediction.operators.sharedkv.leaf import SCFA_IMPLEMENTATION
    from mindie_agent.sim.schema.structure_native import SPARSE_SHARED_KV_NATIVE_KIND
    from mindie_agent.sim.schema.workload import RequestView

    def _run_paged_mla_and_prolog() -> None:
        for case, label, abi in ((case_a3, "a3", FIA_ABI), (case_a5, "a5", DSL_FLASH_ABI)):
            spec = AttentionKernelSpec(
                variant="paged_mla", query_tokens=2, batch_size=2, num_q_heads=128,
                head_dim=576, v_head_dim=512, sequences=((1, 512), (1, 512)),
                mla=Slot.of(MlaParams(kv_lora_rank=512, v_head_dim=512)),
                paged=Slot.of(PagedAttentionParams(page_size=128)),
            )
            implementation = "paged_mla_attention_membase" if label == "a3" else abi
            op = _stage_b_leaf_op(f"stage_b.pmla.{label}", "paged_mla", abi, spec,
                                  implementation=implementation)
            spine.lower_kernel(op, resolve_hardware_env(case.machine))
        for hw, impl in (
            (CATALOG_PRIMARY_OVERLAY_SKUS[0], "ascend_paged_mla_decode_arch22"),
            (CATALOG_PRIMARY_OVERLAY_SKUS[-1], "ascend_paged_mla_decode_arch35"),
        ):
            raw_pm = compose_case(
                "deepseek-v3", hardware=hw, layers=1, quant="bf16",
                prompt_tokens=512, output_tokens=1, concurrency=1, dp=1, tp=8, ep=1, pp=1, graph_capture_mode="none",
            )
            raw_pm["runtime"].setdefault("kernels", {}).setdefault("lowerings", {})["paged_mla_attention"] = {
                "implementation": impl,
            }
            _run_stage_b_spine_step(spine, raw_pm, phase="decode", tokens=1, context=512)
        parsed_pm = parse_case(compose_case(
            "deepseek-v3", hardware=CATALOG_PRIMARY_OVERLAY_SKUS[-1], layers=1, quant="bf16",
            prompt_tokens=512, output_tokens=1, concurrency=1, dp=1, tp=8, ep=1, pp=1, graph_capture_mode="none",
        ))
        views_pm = (RequestView(request_id="stage_b:0", q_len=1, context=512, samples=True, phase="decode"),)
        paged_mla_builders.native_contract(
            views=views_pm, plan=parsed_pm.model.layer_plans[0],
            parallel=parsed_pm.runtime.parallel, runtime=parsed_pm.runtime, kv_splits=1, padded_tokens=1,
        )
        def _make_prolog_node(oid: str, abi_sym: str, weight_quant_mode: int) -> Any:
            contract = NativeAttentionContract(
                abi=SymbolName(abi_sym),
                geometry=AttentionKernelSpec(
                    variant="mla_prolog",
                    phase="decode",
                    query_tokens=8,
                    num_q_heads=128,
                    head_dim=512,
                    v_head_dim=512,
                    query_dtype=DTypeCode.BF16,
                    kv_dtype=DTypeCode.BF16,
                    output_dtype=DTypeCode.BF16,
                    prolog=Slot.of(MlaPrologParams(
                        7168, 1536, 512, 128, 64,
                        weight_quant_mode=weight_quant_mode,
                        kv_cache_quant_mode=0,
                    )),
                ),
            )
            exec_c = OpExecutionContract(
                attention=OpAttentionContract(attention_contract=Slot.of(contract)),
                lowering=OpLoweringContract(
                    implementation=Slot.of("mla_prolog"),
                    aclnn_symbol=Slot.of(SymbolName(abi_sym)),
                    native_kind=Slot.of(SymbolName(abi_sym)),
                ),
            )
            return _build_standalone_logical_node(
                op_id=oid,
                family="mla_prolog",
                phase="decode",
                layer=0,
                shape_t=(8, 7168),
                dtype="bf16",
                recipe="mla_prolog",
                requests=("stage_b:0",),
                execution=exec_c,
            )

        op_mp_a3 = _make_prolog_node("stage_b.mlap.a3", "aclnnMlaPrologV3WeightNz", 0)
        op_mp_a5 = _make_prolog_node("stage_b.mlap.a5", "aclnnMlaPrologV4WeightNz", 3)
        operator_costs_logical(case_a3, [op_mp_a3])
        operator_costs_logical(case_a5, [op_mp_a5])

    _run_traced_stage_b_probe(repo_root, "paged_mla_and_prolog", _run_paged_mla_and_prolog, stage_b_hits, failed)

    def _run_hc_grouped_linattn_sharedkv() -> None:
        spec = HyperConnKernelSpec(
            variant="attn_res_prefix", tokens=16, hidden_size=4096,
            attn_res=Slot.of(AttnResParams(capacity=8, valid_history=4)),
        )
        for case in (case_a3, case_a5):
            op = _stage_b_leaf_op("stage_b.ar", "hyper_connections", "AttnResFwd", spec)
            spine.lower_kernel(op, resolve_hardware_env(case.machine))
        pre = HyperConnKernelSpec(tokens=16, hidden_size=4096, mhc=Slot.of(
            MhcParams(hc_mult=4, sinkhorn_iters=20),
        ))
        op = _stage_b_leaf_op("stage_b.hcc", "hyper_connections", "HcPre", pre)
        spine.lower_kernel(op, resolve_hardware_env(case_a5.machine))
        grouped = MatrixKernelSpec(variant="grouped_gemm", m=64, n=2048, k=4096, grouped=Slot.of(
            GroupedMatrixParams(group_rows=(16, 16, 16, 16), allocated_rows=64),
        ))
        for case in (case_a3, case_a5):
            op = _stage_b_leaf_op("stage_b.gmoe", "grouped_moe", GROUPED_MATMUL_ABI, grouped,
                                  implementation="grouped_gemm")
            spine.lower_kernel(op, resolve_hardware_env(case.machine))
        for case, chunk_id, chunk_symbol in (
            (case_a3, "aclnnChunkGatedDeltaRuleArch22", "aclnnChunkGatedDeltaRuleArch22"),
            (case_a5, "aclnnChunkGatedDeltaRuleArch35", "aclnnChunkGatedDeltaRuleArch35"),
        ):
            for impl, symbol, variant, lengths in (
                (chunk_id, chunk_symbol, "gdn_prefill_chunk64", (64,)),
                ("aclnnRecurrentGatedDeltaRule", "aclnnRecurrentGatedDeltaRule", "gdn_decode", (1, 1, 1, 1)),
            ):
                spec = RecurrentKernelSpec(
                    variant=variant, lengths=lengths, gdn=Slot.of(GdnParams(16, 16, 16, 128, 128)),
                )
                op = _stage_b_leaf_op(variant, "recurrent", symbol, spec, implementation=impl)
                spine.lower_kernel(op, resolve_hardware_env(case.machine))
        for variant, implementation, symbol, launch, lengths in (
            ("kda_chunk_prefill", "kda_chunk_fla", "fla_npu_stable::npu_chunk_kda_fwd", "fla_npu", (64,)),
            ("kda_recurrent_decode", "RecurrentKda", "aclnnRecurrentKda", "aclnn", (1, 1, 1, 1)),
        ):
            spec = RecurrentKernelSpec(
                variant=variant, lengths=lengths,
                kda=Slot.of(KdaParams(16, 16, 128, 128, 64)),
            )
            op = _stage_b_leaf_op(variant, "kda", symbol, spec, implementation=implementation)
            op = replace(op, abi_binding=replace(op.abi_binding, launch_path=launch))
            spine.lower_kernel(op, resolve_hardware_env(case_a3.machine))
        sfa_contract = NativeAttentionContract(
            abi=SymbolName(SFA_V1_ABI),
            geometry=AttentionKernelSpec(
                variant="mla_decode",
                phase="decode",
                batch_size=1,
                query_tokens=1,
                num_q_heads=128,
                num_kv_heads=1,
                head_dim=576,
                v_head_dim=512,
                sequences=((1, 2048),),
                return_lse=False,
                query_dtype=DTypeCode.BF16,
                kv_dtype=DTypeCode.BF16,
                output_dtype=DTypeCode.BF16,
                paged=Slot.of(PagedAttentionParams(
                    page_size=128,
                    selected_tokens=Slot.of(2048),
                    kv_splits=1,
                )),
            ),
        )
        op_sfa = _build_standalone_logical_node(
            op_id="stage_b.sfa",
            family="attention",
            phase="decode",
            layer=0,
            shape_t=(1, 128, 512),
            dtype="bf16",
            recipe=SFA_V1_ABI,
            requests=("stage_b:0",),
            execution=OpExecutionContract(
                attention=OpAttentionContract(attention_contract=Slot.of(sfa_contract)),
                lowering=OpLoweringContract(
                    implementation=Slot.of(SFA_V1_ABI),
                    aclnn_symbol=Slot.of(SymbolName(SFA_V1_ABI)),
                ),
            ),
        )
        operator_costs_logical(case_a5, [op_sfa])
        signature = lookup_abi_signature(op_type=SPARSE_SHARED_KV_NATIVE_KIND)
        if signature is None:
            raise ValueError("stage_b_sharedkv_abi_missing")
        skv = AttentionKernelSpec(
            variant="sharedkv", phase="prefill", query_tokens=1024, num_q_heads=16,
            head_dim=512, v_head_dim=512, sequences=((1024, 4096),), kv_layout="PA_ND",
            window_size=512, sharedkv=Slot.of(SharedKvParams(512, 512, 1, cmp_ratio=4)),
        )
        op = _stage_b_leaf_op("stage_b.skv", "sharedkv", signature.abi_id, skv,
                              implementation=SCFA_IMPLEMENTATION)
        op = replace(op, abi_binding=replace(
            op.abi_binding, abi_id=signature.abi_id, launch_path=signature.ecosystem,
        ))
        spine.lower_kernel(op, resolve_hardware_env(case_a3.machine))

    _run_traced_stage_b_probe(repo_root, "governed_hc_gmoe_linattn_sharedkv", _run_hc_grouped_linattn_sharedkv, stage_b_hits, failed)


def _stage_b_probe_sparse_kda_and_conv(
    repo_root: Path,
    spine: Any,
    case_a3: Any,
    case_a5: Any,
    stage_b_hits: Counter[str],
    failed: list[str],
) -> None:
    """Stage B group 3: sparse_indexer BF16/Quant/lowering, KDA prepare/state, and causal_conv."""
    from dataclasses import replace

    from mindie_agent.sim import compose_case, parse_case
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability
    from mindie_agent.sim.ir.leaf_specs import (
        CausalConvParams,
        KdaParams,
        RecurrentKernelSpec,
        SparseIndexerKernelSpec,
    )
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
    from mindie_agent.sim.prediction.frontend.software_bindings import select
    from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import LIGHTNING_ABI, QLI_V2_ABI
    from mindie_agent.sim.schema.step import StepRequest

    def _run_sparse_indexer() -> None:
        for case, dtype, symbol, implementation in (
            (case_a3, DTypeCode.BF16, LIGHTNING_ABI, "bf16_lightning_indexer_v2"),
            (case_a5, DTypeCode.BF16, LIGHTNING_ABI, "bf16_lightning_indexer_v2"),
            (case_a5, DTypeCode.INT8, QLI_V2_ABI, QLI_V2_ABI),
        ):
            spec = SparseIndexerKernelSpec(
                variant="lightning_indexer_fused_topk", batch_size=2, query_tokens=64,
                scanned_rows=512, index_heads=64, topk_items=2048, fused_topk=True,
                request_spans=((32, 256), (32, 512)), query_dtype=dtype, cache_dtype=dtype,
            )
            op = _stage_b_leaf_op("stage_b.si", "sparse_indexer", symbol, spec,
                                  implementation=implementation)
            spine.lower_kernel(op, resolve_hardware_env(case.machine))
        select({"lightning_indexer": "cann_bf16_lightning_indexer_v2_complete"}, "lightning_indexer")
        raw_qi = compose_case(
            "deepseek-v3.2", hardware=CATALOG_PRIMARY_OVERLAY_SKUS[0], layers=2, quant="w8a8_dynamic",
            prompt_tokens=DEFAULT_CATALOG_SEQ_LEN, output_tokens=1, concurrency=1,
            dp=1, tp=1, ep=1, pp=1, graph_capture_mode="none",
        )
        raw_qi["runtime"].setdefault("kernels", {}).setdefault("lowerings", {})["quant_lightning_indexer"] = {
            "implementation": "cann_quant_lightning_indexer_v2_complete",
        }
        parsed = parse_case(raw_qi)
        parsed = replace(parsed, model=replace(
            parsed.model,
            layer_plans=tuple(replace(lp, compress_ratio=1) for lp in parsed.model.layer_plans),
            quant=Slot.of(replace(parsed.model.quant.value, index_dtype="int8", index_scale_dtype="fp16")),
        ))
        origin = CanonicalOriginSpine(parsed)
        request = StepRequest("prefill", tokens=DEFAULT_CATALOG_SEQ_LEN, context=0, sequences=1, scope="model")
        logical = origin.build_logical_graph(request, origin.resolve_environment(request))
        if not any(node.op_id.endswith(".quant_lightning_indexer_v2")
                   for _, nodes in logical.nodes_by_rank for node in nodes):
            raise ValueError("stage_b_missing_quant_lightning_indexer_v2")

    _run_traced_stage_b_probe(repo_root, "sparse_indexer_suite", _run_sparse_indexer, stage_b_hits, failed)

    def _run_kda_and_conv() -> None:
        canonical = CanonicalOriginSpine(case_a5)
        environment = canonical.resolve_environment(
            StepRequest("prefill", tokens=64, context=0, sequences=1, scope="body"))
        binding = ResolvedAbiCapability(
            "kda_chunk_fla", "fla_npu_stable::npu_chunk_kda_fwd", True,
            EMPTY_SLOT, "fla_npu", "caller", EMPTY_SLOT)
        for variant in ("kda_prepare", "kda_chunk_prefill", "kda_state_gather_scatter"):
            spec = RecurrentKernelSpec(
                variant=variant, lengths=(64,), dtype=DTypeCode.BF16, state_dtype=DTypeCode.FP32,
                kda=Slot.of(KdaParams(16, 16, 128, 128, 64)),
                has_initial_state=(True,))
            op = PhysicalKernelOp(
                (0, 0, 0, variant), (variant,), "kda", binding, (), (), spec,
                0, EMPTY_SLOT, 0, "eager", (), ())
            program = canonical.lower_kernel(op, environment.hardware).source
            if not program.stages:
                raise ValueError(f"stage_b_kda_leaf_has_no_stages:{variant}")
        for case in (case_a3, case_a5):
            spec = RecurrentKernelSpec(
                variant="causal_conv_update", lengths=(1,), state_dtype=DTypeCode.BF16,
                causal_conv=Slot.of(CausalConvParams(
                    channels=2048, kernel_width=4, state_history_slots=3, state_rows=1,
                )),
                has_initial_state=(True,),
            )
            op = _stage_b_leaf_op("stage_b.cc", "causal_conv", "aclnnCausalConv1d", spec,
                                  implementation="ascend_causal_conv1d_update")
            spine.lower_kernel(op, resolve_hardware_env(case.machine))

    _run_traced_stage_b_probe(repo_root, "kda_and_causal_conv", _run_kda_and_conv, stage_b_hits, failed)


def _stage_b_probe_moe_quant_and_wrappers(
    repo_root: Path,
    spine: Any,
    case_a3: Any,
    case_a5: Any,
    stage_b_hits: Counter[str],
    failed: list[str],
) -> None:
    """[Cohesive-Pipeline] Stage B group 4: grouped MoE builders/quant/GEMM, MX quant matrix, MC2 unfused, wrappers, receipts."""
    from dataclasses import replace

    from mindie_agent.contracts.abi_registry import symbols
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.leaf_specs import (
        GroupedMatrixParams,
        MatrixKernelSpec,
        MoeRoutingKernelSpec,
        MxQuantEpilogueParams,
        VectorNormKernelSpec,
    )
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.frontend.gdn_call_builders import make_call_logical
    from mindie_agent.sim.prediction.frontend.grouped_call_builders import (
        build_quantized_grouped_source_call_logical,
        plan_quant_grouped,
    )

    hw_a3, hw_a5 = (resolve_hardware_env(case.machine) for case in (case_a3, case_a5))
    grouped = Slot.of(GroupedMatrixParams(group_rows=(16, 16, 16, 16), allocated_rows=64))

    def _run_grouped_and_calls() -> None:
        gdn_call = make_call_logical("gating", {"rows": 8, "heads": 16})
        (gating,) = gdn_call.nodes
        rows, heads = gating.logical_outputs[0].shape
        spec = VectorNormKernelSpec(variant="gdn_gating", rows=rows, width=heads,
                                    input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32)
        op = _stage_b_leaf_op(gating.op_id, "vector", "fused_gdn_gating_kernel", spec)
        spine.lower_kernel(replace(op, abi_binding=replace(op.abi_binding, launch_path="triton")), hw_a5)
        qgc_spec, qgc_tiling, _qgc_nodes = build_quantized_grouped_source_call_logical({
            "expert_rows": (16, 16, 16, 16), "n": 2048, "k": 4096,
            "split_item": 2, "group_type": 0, "group_list_type": 1,
            "weight_layout": "FRACTAL_NZ", "x_dtype": "int8", "weight_dtype": "int8",
            "scale_dtype": "float32", "per_token_scale_dtype": "float32", "output_dtype": "bf16",
            "tiling": {"base_m": 128, "base_n": 256, "base_k": 256, "used_cores": 24},
        })
        plan_quant_grouped(qgc_spec.expert_rows, qgc_spec.n, qgc_spec.k, qgc_tiling)
        dense = MatrixKernelSpec(variant="dense_gemm", m=64, n=2048, k=4096)
        spine.lower_kernel(_stage_b_leaf_op("stage_b.dense", "matrix", symbols.Matmul, dense), hw_a5)
        spec = MatrixKernelSpec(variant="grouped_gemm", m=64, n=2048, k=4096, grouped=grouped)
        op = _stage_b_leaf_op("stage_b.gg", "grouped_moe", symbols.GroupedMatmul, spec,
                              implementation="grouped_gemm")
        spine.lower_kernel(op, hw_a3)
        dequant = replace(spec, variant="dequant_swiglu_quant", n=1024, dtype_a=DTypeCode.INT32,
                          mx_quant=Slot.of(MxQuantEpilogueParams(epilogue_activation="swiglu",
                                                                 epilogue_quant_dtype=DTypeCode.INT8)))
        op = _stage_b_leaf_op("stage_b.gq", "grouped_moe", symbols.DequantSwigluQuant, dequant)
        spine.lower_kernel(op, hw_a5)

    _run_traced_stage_b_probe(repo_root, "grouped_moe_and_calls", _run_grouped_and_calls, stage_b_hits, failed)

    def _run_mx_quant_wrappers_and_moe_misc() -> None:
        init = MoeRoutingKernelSpec(
            variant="moe_init_routing_v3", tokens=32, top_k=8, hidden_size=7168,
            num_experts=256, quant_mode="dynamic_mxfp8",
        )
        op = _stage_b_leaf_op(
            "stage_b.mi", "moe_routing", symbols.MoeInitRoutingV3, init,
            implementation="ascend_moe_init_routing_v3_mxfp8",
        )
        spine.lower_kernel(op, hw_a5)
        m4 = MatrixKernelSpec(
            variant="grouped_gemm", m=64, n=2048, k=4096, grouped=grouped,
            dtype_a=DTypeCode.MXFP8, dtype_b=DTypeCode.MXFP4, compute_dtype=DTypeCode.MXFP4,
            mx_quant=Slot.of(MxQuantEpilogueParams(act_mx_scaled=True, weight_mx_scaled=True)),
        )
        op = _stage_b_leaf_op("stage_b.mxfp4", "grouped_moe", symbols.GroupedMatmul, m4,
                              implementation="grouped_gemm")
        spine.lower_kernel(op, hw_a5)
        w4 = replace(m4, n=4096, k=2048, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT4, compute_dtype=DTypeCode.INT4,
                     mx_quant=Slot.of(MxQuantEpilogueParams(weight_scale_dtype=DTypeCode.FP32)))
        op = _stage_b_leaf_op("stage_b.w4d", "grouped_moe", symbols.GroupedMatmul, w4,
                              implementation="grouped_gemm")
        spine.lower_kernel(op, hw_a3)
        mx = MatrixKernelSpec(
            variant="mxfp8_gemm", m=16, n=1024, k=4096,
            dtype_a=DTypeCode.MXFP8, dtype_b=DTypeCode.MXFP8, compute_dtype=DTypeCode.MXFP8,
            mx_quant=Slot.of(MxQuantEpilogueParams(act_mx_scaled=True, weight_mx_scaled=True)),
        )
        op = _stage_b_leaf_op("stage_b.lp", "mx_quant_matrix", symbols.QuantBatchMatmulV3, mx)
        spine.lower_kernel(op, hw_a5)

    _run_traced_stage_b_probe(repo_root, "mx_quant_wrappers_and_moe_misc", _run_mx_quant_wrappers_and_moe_misc, stage_b_hits, failed)


def _collect_stage_b_runtime_hits(
    repo_root: Path,
    entered_hits: Counter[str],
) -> tuple[Counter[str], list[str]]:
    """Stage B probes exercising registered Diffusion, HCCL, A3/A5 governed families, KDA/conv, and MoE/MX ops."""
    from mindie_agent.sim import compose_case, parse_case
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine

    stage_b_hits: Counter[str] = Counter()
    failed: list[str] = []
    case_a3 = parse_case(compose_case(
        "qwen3-32b", hardware=CATALOG_PRIMARY_OVERLAY_SKUS[0], dp=1, tp=4, ep=1, layers=1, num_devices=4,
    ))
    case_a5 = parse_case(compose_case(
        "qwen3-32b", hardware=CATALOG_PRIMARY_OVERLAY_SKUS[-1], dp=1, tp=4, ep=1, layers=1, num_devices=4,
    ))
    spine = CanonicalOriginSpine(case_a5)
    _stage_b_probe_diffusion_hccl_and_vector(repo_root, case_a3, case_a5, stage_b_hits, failed)
    _stage_b_probe_governed_arch_dispatch(repo_root, spine, case_a3, case_a5, stage_b_hits, failed)
    _stage_b_probe_sparse_kda_and_conv(repo_root, spine, case_a3, case_a5, stage_b_hits, failed)
    _stage_b_probe_moe_quant_and_wrappers(repo_root, spine, case_a3, case_a5, stage_b_hits, failed)
    entered_hits.update(stage_b_hits)
    return stage_b_hits, failed


def _witness_zero_def_operator_leaves(
    repo_root: Path,
    zero_def_modules: frozenset[str],
    entered_hits: Mapping[str, int],
) -> Counter[str]:
    """Witness actual runtime binding/consumption of zero-``def`` operator data/package leaves."""
    witnesses: Counter[str] = Counter()
    entered_pkgs = {
        PurePosixPath(mod).parent.as_posix()
        for mod, cnt in entered_hits.items()
        if cnt > 0
    }
    for rel in sorted(zero_def_modules):
        p = PurePosixPath(rel)
        dotted = ".".join(p.with_suffix("").parts)
        if p.name == "__init__.py":
            dotted = ".".join(p.parent.parts)
        mod_obj = sys.modules.get(dotted)
        if mod_obj is None:
            continue
        pkg_dir = p.parent.as_posix()
        if p.name == "__init__.py":
            if pkg_dir in entered_pkgs:
                witnesses[rel] += 1
            continue
        if any(
            not attr.startswith("_") and getattr(mod_obj, attr, None) is not None
            for attr in dir(mod_obj)
        ) and pkg_dir in entered_pkgs:
            witnesses[rel] += 1
    _ = repo_root
    return witnesses


def build_operator_coverage_table(
    all_operator_modules: Sequence[str],
    static_reachable_modules: set[str],
    catalog_hits: Mapping[str, int],
    silicon_hits: Mapping[str, int],
    *,
    failed_probes: Sequence[str] = (),
    diagnostic_selected_hits: Mapping[str, int] | None = None,
    zero_def_modules: set[str] | frozenset[str] | None = None,
    structural_data_witnesses: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Build falsifiable operator coverage enforcing entered execution or zero-``def`` witness."""
    diag_map = diagnostic_selected_hits or {}
    zero_def_set = frozenset(zero_def_modules or ())
    witness_map = structural_data_witnesses or {}
    rows: list[dict[str, Any]] = []
    static_reachable_count = 0
    catalog_covered_count = 0
    silicon_covered_count = 0
    observed_execution_count = 0
    structural_data_witness_count = 0
    diagnostic_selected_only_count = 0
    static_only_count = 0
    active_count = 0
    zombie_count = 0
    families_seen: set[str] = set()
    for rel in sorted(all_operator_modules):
        parts = PurePosixPath(rel).parts
        family_dir = parts[OPERATOR_FAMILY_PART_INDEX] if len(parts) >= OPERATOR_FAMILY_PATH_MIN_PARTS else "_root"
        if family_dir != "_root":
            families_seen.add(family_dir)
        static_ok = rel in static_reachable_modules
        is_zero_def = rel in zero_def_set
        cat_n = int(catalog_hits.get(rel, 0))
        sil_n = int(silicon_hits.get(rel, 0))
        diag_n = int(diag_map.get(rel, 0))
        witness_n = int(witness_map.get(rel, 0)) if is_zero_def else 0
        entered_ok = cat_n > 0 or sil_n > 0
        witnessed_ok = is_zero_def and witness_n > 0
        observed_ok = entered_ok or witnessed_ok
        if static_ok:
            static_reachable_count += 1
        if cat_n > 0:
            catalog_covered_count += 1
        if sil_n > 0:
            silicon_covered_count += 1
        if witnessed_ok:
            structural_data_witness_count += 1
        if diag_n > 0 and not observed_ok:
            diagnostic_selected_only_count += 1
        if observed_ok:
            observed_execution_count += 1
        if static_ok and not observed_ok:
            static_only_count += 1
        is_active = static_ok and observed_ok
        status = "ACTIVE" if is_active else ("STATIC_ONLY" if static_ok else "ZOMBIE_CANDIDATE")
        if is_active:
            active_count += 1
        else:
            zombie_count += 1
        rows.append({
            "module": rel,
            "family": family_dir,
            "static_reachable": static_ok,
            "ast_reachable": static_ok,
            "is_zero_def": is_zero_def,
            "catalog_hits": cat_n,
            "silicon_hits": sil_n,
            "diagnostic_selected_hits": diag_n,
            "structural_data_witness_hits": witness_n,
            "observed_execution": observed_ok,
            "status": status,
        })
    failed_list = list(failed_probes)
    unexplained_count = sum(1 for r in rows if not r["static_reachable"])
    passed = bool(
        rows
        and len(failed_list) == 0
        and unexplained_count == 0
        and static_only_count == 0
        and active_count == len(rows)
    )
    return {
        "total_modules": len(rows),
        "family_count": len(families_seen),
        "static_reachable_count": static_reachable_count,
        "catalog_covered_count": catalog_covered_count,
        "silicon_covered_count": silicon_covered_count,
        "observed_execution_count": observed_execution_count,
        "zero_def_module_count": len(zero_def_set & set(all_operator_modules)),
        "structural_data_witness_count": structural_data_witness_count,
        "diagnostic_selected_only_count": diagnostic_selected_only_count,
        "static_only_count": static_only_count,
        "active_count": active_count,
        "zombie_candidate_count": zombie_count,
        "failed_probe_count": len(failed_list),
        "failed_probes": failed_list[:TOP_REPORT_FAILURES],
        "passed": passed,
        "modules": rows,
    }


def compute_full_operator_coverage(
    repo_root: Path,
    scored_samples: Sequence[ScoredSample],
    *,
    workers: int = 1,
) -> dict[str, Any]:
    """Compute falsifiable operator-module coverage requiring entered functions or zero-``def`` witnesses."""
    all_mods = _enumerate_operator_modules(repo_root)
    static_reached = _compute_ast_reachable_operator_modules(repo_root)
    zero_def_mods = _detect_zero_def_operator_modules(repo_root, all_mods)
    impl_to_rel, recipe_to_rel, family_inits = _build_hit_resolvers(repo_root)

    sil_direct: Counter[str] = Counter()
    diag_selected: Counter[str] = Counter()
    for sample in scored_samples:
        eff_impl = sample.program_implementation or sample.implementation
        _record_op_module_hit(
            sil_direct,
            family=sample.family,
            recipe=sample.recipe,
            implementation=eff_impl,
            impl_to_rel=impl_to_rel,
            recipe_to_rel=recipe_to_rel,
            family_inits=family_inits,
            entered_modules=sample.entered_modules,
            diagnostic_counter=diag_selected,
        )
    cat_direct, failed_probes = _collect_catalog_lowering_hits(
        impl_to_rel, recipe_to_rel, family_inits, repo_root=repo_root, workers=workers,
    )
    _, stage_b_failed = _collect_stage_b_runtime_hits(repo_root, cat_direct)
    failed_probes.extend(stage_b_failed)
    combined_entered = Counter(cat_direct)
    combined_entered.update(sil_direct)
    witnesses = _witness_zero_def_operator_leaves(repo_root, zero_def_mods, combined_entered)
    return build_operator_coverage_table(
        all_mods,
        static_reached,
        cat_direct,
        sil_direct,
        failed_probes=failed_probes,
        diagnostic_selected_hits=diag_selected,
        zero_def_modules=zero_def_mods,
        structural_data_witnesses=witnesses,
    )


# ---------------------------------------------------------------------------
# Non-Regression Ratchet & Markdown Report Rendering
# ---------------------------------------------------------------------------
def _compare_point_outcomes(
    gkey: str,
    base_points: Mapping[str, Any],
    curr_points: Mapping[str, Any],
    *,
    max_regression_pct: float,
    regressions: list[dict[str, Any]],
) -> int:
    """Enforce key-set equality and per-point non-regression within one group."""
    base_ids = set(base_points)
    curr_ids = set(curr_points)
    missing = sorted(base_ids - curr_ids)
    extra = sorted(curr_ids - base_ids)
    if missing:
        regressions.append({
            "group": gkey,
            "regime": "POINT_SET",
            "reason": "missing_baseline_case_ids",
            "count": len(missing),
            "case_ids": missing[:TOP_REPORT_FAILURES],
        })
    if extra:
        regressions.append({
            "group": gkey,
            "regime": "POINT_SET",
            "reason": "extra_current_case_ids",
            "count": len(extra),
            "case_ids": extra[:TOP_REPORT_FAILURES],
        })
    checked = 0
    for cid in sorted(base_ids & curr_ids):
        bpt = base_points[cid]
        cpt = curr_points[cid]
        checked += 1
        if bool(bpt.get("passed")) and not bool(cpt.get("passed")):
            regressions.append({
                "group": gkey,
                "regime": str(cpt.get("regime") or bpt.get("regime") or "POINT"),
                "case_id": cid,
                "reason": "point_pass_to_fail_flip",
                "base_effective_ape_pct": bpt.get("effective_ape_pct"),
                "curr_effective_ape_pct": cpt.get("effective_ape_pct"),
            })
            continue
        b_ape = float(bpt.get("effective_ape_pct") or 0.0)
        c_ape = float(cpt.get("effective_ape_pct") or 0.0)
        delta = c_ape - b_ape
        if delta > max_regression_pct:
            regressions.append({
                "group": gkey,
                "regime": str(cpt.get("regime") or bpt.get("regime") or "POINT"),
                "case_id": cid,
                "reason": "point_ape_regression",
                "delta_pct": round(delta, METRIC_ROUND_DIGITS),
                "limit_pct": max_regression_pct,
            })
        if (not bool(bpt.get("pred_below_l_star")) and bool(cpt.get("pred_below_l_star"))) or (
            not bool(bpt.get("l_star_above_obs")) and bool(cpt.get("l_star_above_obs"))
        ):
            regressions.append({
                "group": gkey,
                "regime": str(cpt.get("regime") or bpt.get("regime") or "POINT"),
                "case_id": cid,
                "reason": "new_point_physics_breach",
            })
    return checked


def _extract_comparable_point_manifest(
    container: Mapping[str, Any],
    *,
    require_count_match: bool,
) -> tuple[set[str] | None, Mapping[str, Any] | None, str | None]:
    """Validate that ``container`` carries a self-consistent ``(case_ids, point_outcomes)`` manifest."""
    if "case_ids" not in container or "point_outcomes" not in container:
        return None, None, REASON_INCOMPARABLE_BASELINE_SCHEMA
    raw_ids = container.get("case_ids")
    raw_pts = container.get("point_outcomes")
    if (
        not isinstance(raw_ids, Sequence)
        or isinstance(raw_ids, (str, bytes))
        or not isinstance(raw_pts, Mapping)
    ):
        return None, None, REASON_INCOMPARABLE_BASELINE_SCHEMA
    id_list = [str(cid) for cid in raw_ids]
    id_set = set(id_list)
    if len(id_set) != len(id_list):
        return None, None, REASON_INCOMPARABLE_POINT_MANIFEST
    pt_keys = {str(k) for k in raw_pts}
    if id_set != pt_keys:
        return None, None, REASON_INCOMPARABLE_POINT_MANIFEST
    if require_count_match and "count" in container and int(container["count"]) != len(id_list):
        return None, None, REASON_INCOMPARABLE_POINT_MANIFEST
    return id_set, raw_pts, None


def _check_top_level_ratchet_manifest(
    current: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    family_filter: str | None,
    regressions: list[dict[str, Any]],
) -> None:
    """Require comparable top-level point manifests on full reports (no silent skip)."""
    has_report_envelope = (
        "schema" in baseline
        or "schema" in current
        or "case_ids" in baseline
        or "case_ids" in current
        or "point_outcomes" in baseline
        or "point_outcomes" in current
    )
    if not has_report_envelope:
        return
    base_top, _base_pts, base_err = _extract_comparable_point_manifest(
        baseline, require_count_match=False,
    )
    curr_top, _curr_pts, curr_err = _extract_comparable_point_manifest(
        current, require_count_match=False,
    )
    if base_err is not None:
        regressions.append({
            "group": "ALL",
            "regime": "SCHEMA",
            "side": "baseline",
            "reason": base_err,
            "baseline_schema": str(baseline.get("schema") or ""),
        })
    if curr_err is not None:
        regressions.append({
            "group": "ALL",
            "regime": "SCHEMA",
            "side": "current",
            "reason": curr_err,
            "current_schema": str(current.get("schema") or ""),
        })
    if family_filter or base_top is None or curr_top is None:
        return
    if base_top - curr_top:
        regressions.append({
            "group": "ALL",
            "regime": "CASE_SET",
            "reason": "missing_baseline_case_ids",
            "count": len(base_top - curr_top),
            "case_ids": sorted(base_top - curr_top)[:TOP_REPORT_FAILURES],
        })
    if curr_top - base_top:
        regressions.append({
            "group": "ALL",
            "regime": "CASE_SET",
            "reason": "extra_current_case_ids",
            "count": len(curr_top - base_top),
            "case_ids": sorted(curr_top - base_top)[:TOP_REPORT_FAILURES],
        })
    if "planned_case_ids" in baseline and "planned_case_ids" in current:
        base_planned = {str(c) for c in (baseline.get("planned_case_ids") or ())}
        curr_planned = {str(c) for c in (current.get("planned_case_ids") or ())}
        if base_planned != curr_planned:
            regressions.append({
                "group": "ALL",
                "regime": "PLANNED_SET",
                "reason": "planned_case_id_set_mismatch",
                "missing": sorted(base_planned - curr_planned)[:TOP_REPORT_FAILURES],
                "extra": sorted(curr_planned - base_planned)[:TOP_REPORT_FAILURES],
            })


def compare_against_ratchet_baseline(
    current: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    max_regression_pct: float = RATCHET_MAX_REGRESSION_PCT,
    family_filter: str | None = None,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Enforce comparable point manifests, key-set equality, <=+0.5% drift, and 0 new inversions."""
    curr_groups = current.get("groups") or {}
    base_groups = baseline.get("groups") or {}
    regressions: list[dict[str, Any]] = []
    checked_cells = 0
    checked_points = 0

    _check_top_level_ratchet_manifest(
        current, baseline, family_filter=family_filter, regressions=regressions,
    )

    filtered_base = {
        gk: gv for gk, gv in base_groups.items()
        if not family_filter or str(gv.get("family") or "") == family_filter
    }
    filtered_curr = {
        gk: gv for gk, gv in curr_groups.items()
        if not family_filter or str(gv.get("family") or "") == family_filter
    }
    for extra_gk in sorted(set(filtered_curr) - set(filtered_base)):
        regressions.append({
            "group": extra_gk,
            "regime": "ALL",
            "reason": "extra_current_group",
        })
    if not filtered_base and not filtered_curr:
        regressions.append({
            "group": "ALL",
            "regime": "ALL",
            "reason": REASON_EMPTY_COMPARISON_SCOPE,
        })

    for gkey, bgroup in sorted(filtered_base.items()):
        cgroup = filtered_curr.get(gkey)
        if cgroup is None:
            regressions.append({
                "group": gkey,
                "regime": "ALL",
                "reason": "missing_baseline_group",
            })
            continue
        if bool(bgroup.get("passed")) and not bool(cgroup.get("passed")):
            regressions.append({
                "group": gkey,
                "regime": "ALL",
                "reason": "group_pass_to_fail_flip",
            })
        _b_ids, b_points, b_err = _extract_comparable_point_manifest(
            bgroup, require_count_match=True,
        )
        _c_ids, c_points, c_err = _extract_comparable_point_manifest(
            cgroup, require_count_match=True,
        )
        if b_err is not None:
            regressions.append({
                "group": gkey,
                "regime": "SCHEMA",
                "side": "baseline",
                "reason": b_err,
            })
        if c_err is not None:
            regressions.append({
                "group": gkey,
                "regime": "SCHEMA",
                "side": "current",
                "reason": c_err,
            })
        if b_err is None and c_err is None and b_points is not None and c_points is not None:
            checked_points += _compare_point_outcomes(
                gkey, b_points, c_points, max_regression_pct=max_regression_pct, regressions=regressions,
            )
        b_regimes = bgroup.get("regimes") or {}
        c_regimes = cgroup.get("regimes") or {}
        for rname, bcell in sorted(b_regimes.items()):
            if not bool(bcell.get("passed")):
                continue
            checked_cells += 1
            if rname not in c_regimes:
                regressions.append({
                    "group": gkey,
                    "regime": rname,
                    "reason": "missing_previously_passing_cell",
                })
                continue
            ccell = c_regimes[rname]
            if not bool(ccell.get("passed")):
                regressions.append({
                    "group": gkey,
                    "regime": rname,
                    "reason": "pass_to_fail_flip",
                    "base_med_ape_pct": bcell["med_ape_pct"],
                    "curr_med_ape_pct": ccell["med_ape_pct"],
                    "base_p90_ape_pct": bcell["p90_ape_pct"],
                    "curr_p90_ape_pct": ccell["p90_ape_pct"],
                })
                continue
            med_delta = float(ccell["med_ape_pct"]) - float(bcell["med_ape_pct"])
            p90_delta = float(ccell["p90_ape_pct"]) - float(bcell["p90_ape_pct"])
            if med_delta > max_regression_pct:
                regressions.append({
                    "group": gkey,
                    "regime": rname,
                    "reason": "med_ape_regression",
                    "delta_pct": round(med_delta, METRIC_ROUND_DIGITS),
                    "limit_pct": max_regression_pct,
                })
            if p90_delta > max_regression_pct:
                regressions.append({
                    "group": gkey,
                    "regime": rname,
                    "reason": "p90_ape_regression",
                    "delta_pct": round(p90_delta, METRIC_ROUND_DIGITS),
                    "limit_pct": max_regression_pct,
                })
        b_trend = int(bgroup.get("trend_inversions") or 0)
        b_cliff = int(bgroup.get("cliff_inversions") or 0)
        c_trend = int(cgroup.get("trend_inversions") or 0)
        c_cliff = int(cgroup.get("cliff_inversions") or 0)
        if c_trend > b_trend or c_cliff > b_cliff:
            regressions.append({
                "group": gkey,
                "regime": "ALL",
                "reason": "new_trend_or_cliff_inversion",
                "base_inversions": b_trend + b_cliff,
                "curr_inversions": c_trend + c_cliff,
            })

    if checked_points == 0 and not regressions:
        regressions.append({
            "group": "ALL",
            "regime": "POINT_SET",
            "reason": REASON_INCOMPARABLE_BASELINE_SCHEMA,
        })
    passed = len(regressions) == 0 and checked_points > 0
    top_reason = "ok" if passed else str(regressions[0]["reason"])
    return {
        "passed": passed,
        "reason": top_reason,
        "baseline_schema": str(baseline.get("schema") or ""),
        "current_schema": str(current.get("schema") or ""),
        "checked_passing_cells": checked_cells,
        "checked_points": checked_points,
        "regression_count": len(regressions),
        "regressions": regressions,
    }


def render_markdown_report(payload: Mapping[str, Any]) -> str:
    """Render concise Markdown summary of silicon bands, diagnostics, ratchet & coverage."""
    meta = payload["metadata"]
    acct = payload["accounting"]
    diag = payload["capture_floor_diagnostics"]
    groups = payload["groups"]
    total_groups = len(groups)
    passed_groups = sum(1 for g in groups.values() if g["passed"])
    eager_groups = [g for g in groups.values() if g.get("eager_only_passed") is not None]
    eager_passed = sum(1 for g in eager_groups if g.get("eager_only_passed"))
    mismatch_acct = acct.get("benchmark_contract_mismatch") or {"total": 0, "by_reason": {}}
    phys_acct = payload.get("physics_invariants") or {"passed": True, "pred_below_l_star_count": 0, "l_star_above_obs_count": 0}
    err_kinds = meta.get("eval_error_counts_by_kind") or acct.get("eval_error_counts_by_kind") or {}
    a3_clean = diag.get(A3_ACLGRAPH_COHORT_CLEAN) or {"count": 0, "med_ape_pct": 0.0, "p90_ape_pct": 0.0}
    a3_floored = diag.get(A3_ACLGRAPH_COHORT_FLOORED) or {"count": 0, "med_ape_pct": 0.0, "p90_ape_pct": 0.0}
    a3_unknown = diag.get(A3_ACLGRAPH_COHORT_UNKNOWN) or {"count": 0, "med_ape_pct": 0.0, "p90_ape_pct": 0.0}

    lines = [
        "# Law 5 v2 Silicon Three-Band Verification Report",
        "",
        f"- **Mode**: `{meta['mode']}` | **SKUs**: `{','.join(meta['skus'])}` | **Cells Evaluated**: `{meta['cells_evaluated']}` | **Scored Samples**: `{meta['scored_samples']}` | **Elapsed**: `{meta['elapsed_s']}s`",
        f"- **Group Pass Rate**: `{passed_groups}/{total_groups}` (`(family, upstream_abi, sku)` simultaneous regime + 0 inversion + physics gate) | **Eager-Only Group Pass Rate**: `{eager_passed}/{len(eager_groups)}`",
        "",
        "## 1. Accounting, Clock Pre-Normalization & Contract Segregation",
        "",
        f"- Live store records scanned: `{acct['total_live_records']}` | Clock-valid qualified: `{acct['qualified_clock_valid_count']}` | Unqualified ok: `{acct['unqualified_ok_count']}`",
        f"- Missing/duplicate case_ids: missing=`{acct.get('missing_case_id_count', 0)}`, duplicate=`{acct.get('duplicate_case_id_count', 0)}`",
        f"- Segregated `env_disqualified_clock`: `{acct['env_disqualified_clock_count']}`",
        f"- Segregated `benchmark_contract_mismatch`: total=`{mismatch_acct['total']}`, by_reason=`{json.dumps(mismatch_acct['by_reason'], sort_keys=True)}`",
        f"- Physics invariants: `pred < l*`=`{phys_acct['pred_below_l_star_count']}`, matched `l* > obs`=`{phys_acct['l_star_above_obs_count']}` (passed=`{phys_acct['passed']}`)",
        f"- Eval errors: total=`{meta.get('eval_error_count', 0)}`, by_kind=`{json.dumps(err_kinds, sort_keys=True)}`",
        f"- Status breakdown: `{json.dumps(acct['by_status'], sort_keys=True)}`",
        f"- Deferred `blocked_hw_fabric`: `{acct['deferred']['blocked_hw_fabric_total']}` | `physics_only_deferred`: `{acct['deferred']['physics_only_deferred_total']}`",
        "",
        "## 2. Capture Floor Diagnostics (Fail-Closed Denominator Preserved)",
        "",
        f"- `all`: n=`{diag['all']['count']}`, MedAPE=`{diag['all']['med_ape_pct']}%`, P90=`{diag['all']['p90_ape_pct']}%`",
        f"- `eager_only`: n=`{diag['eager_only']['count']}`, MedAPE=`{diag['eager_only']['med_ape_pct']}%`, P90=`{diag['eager_only']['p90_ape_pct']}%` (groups pass: `{eager_passed}/{len(eager_groups)}`)",
        f"- `aclgraph_only`: n=`{diag['aclgraph_only']['count']}`, MedAPE=`{diag['aclgraph_only']['med_ape_pct']}%`, P90=`{diag['aclgraph_only']['p90_ape_pct']}%`",
        f"- `{A3_ACLGRAPH_COHORT_CLEAN}`: n=`{a3_clean['count']}`, MedAPE=`{a3_clean['med_ape_pct']}%`, P90=`{a3_clean['p90_ape_pct']}%`",
        f"- `{A3_ACLGRAPH_COHORT_FLOORED}`: n=`{a3_floored['count']}`, MedAPE=`{a3_floored['med_ape_pct']}%`, P90=`{a3_floored['p90_ape_pct']}%`",
        f"- `{A3_ACLGRAPH_COHORT_UNKNOWN}`: n=`{a3_unknown['count']}`, MedAPE=`{a3_unknown['med_ape_pct']}%`, P90=`{a3_unknown['p90_ape_pct']}%`",
        f"- `suspected_capture_floor_count`: `{diag['suspected_capture_floor_count']}`",
        "",
        "## 3. Group Results Summary (Top Failures First)",
        "",
        "| Family | Upstream ABI | SKU | N | Eager (n: Med/P90%) | Regimes (Med/P90%) | Inv (T/C) | Status |",
        "| --- | --- | --- | ---: | --- | --- | ---: | --- |",
    ]
    ordered = sorted(
        groups.values(),
        key=lambda g: (bool(g["passed"]), -max((r["p90_ape_pct"] for r in g["regimes"].values()), default=0.0), g["family"], g["upstream_abi"]),
    )
    for grp in ordered[:TOP_REPORT_FAILURES]:
        reg_str = ", ".join(
            f"{rn}({rd['band']}):{rd['med_ape_pct']}/{rd['p90_ape_pct']}%"
            for rn, rd in grp["regimes"].items()
        )
        e_diag = (grp.get("capture_floor_diagnostics") or {}).get("eager_only") or {}
        e_n = int(e_diag.get("count") or 0)
        e_str = f"{e_n}:{e_diag.get('med_ape_pct', 0.0)}/{e_diag.get('p90_ape_pct', 0.0)}%" if e_n > 0 else "-"
        inv_str = f"{grp['trend_inversions']}/{grp['cliff_inversions']}"
        st = "PASS" if grp["passed"] else "FAIL"
        lines.append(
            f"| `{grp['family']}` | `{grp['upstream_abi']}` | `{grp['sku']}` | {grp['count']} | {e_str} | {reg_str} | {inv_str} | **{st}** |"
        )

    if eager_groups:
        lines.extend([
            "",
            "### Genuine Eager-Only Top Gaps (Prioritized Closure Table)",
            "",
            "| Family | Upstream ABI | SKU | Eager N | Eager MedAPE% | Eager P90% | Eager Status |",
            "| --- | --- | --- | ---: | ---: | ---: | --- |",
        ])
        eager_ordered = sorted(
            eager_groups,
            key=lambda g: (
                bool(g.get("eager_only_passed")),
                -float(((g.get("capture_floor_diagnostics") or {}).get("eager_only") or {}).get("med_ape_pct", 0.0)),
                g["family"],
                g["upstream_abi"],
            ),
        )
        for grp in eager_ordered[:TOP_REPORT_FAILURES]:
            e_diag = (grp.get("capture_floor_diagnostics") or {}).get("eager_only") or {}
            e_st = "PASS" if grp.get("eager_only_passed") else "FAIL"
            lines.append(
                f"| `{grp['family']}` | `{grp['upstream_abi']}` | `{grp['sku']}` | {e_diag.get('count', 0)} | {e_diag.get('med_ape_pct', 0.0)}% | {e_diag.get('p90_ape_pct', 0.0)}% | **{e_st}** |"
            )

    ratchet = payload.get("ratchet")
    if isinstance(ratchet, Mapping):
        lines.extend([
            "",
            "## 4. Non-Regression Ratchet",
            "",
            f"- Checked passing cells: `{ratchet['checked_passing_cells']}` | Regressions: `{ratchet['regression_count']}` | Status: **{'PASS' if ratchet['passed'] else 'FAIL'}**",
        ])

    cov = payload.get("operator_coverage")
    if isinstance(cov, Mapping):
        lines.extend([
            "",
            "## 5. Operator Module Coverage Audit",
            "",
            (
                f"- Total modules: `{cov['total_modules']}` across `{cov['family_count']}` families | "
                f"`static_reachable`: `{cov.get('static_reachable_count', cov['active_count'])}` | "
                f"`observed_execution`: `{cov.get('observed_execution_count', cov['active_count'])}` "
                f"(catalog=`{cov.get('catalog_covered_count', 0)}`, silicon=`{cov.get('silicon_covered_count', 0)}`) | "
                f"`ACTIVE`: `{cov['active_count']}` | `ZOMBIE_CANDIDATE`: `{cov['zombie_candidate_count']}`"
            ),
        ])
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Orchestration
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Law 5 v2 silicon three-band verification."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store-dir", type=Path, required=True, help="Path to campaign_store_v2 or campaign_store_v3 directory.")
    parser.add_argument("--gold-dir", type=Path, required=True, help="Path to law5_gold_library_v2 directory.")
    parser.add_argument("--deliverables-dir", type=Path, required=True, help="Path to deliverables_v2 directory.")
    parser.add_argument("--supplemental-msprof", type=Path, default=None, help="Optional SHA256-sealed supplemental msprof JSONL.")
    parser.add_argument("--supplemental-msprof-sha256", default=None, help="Expected SHA256 for --supplemental-msprof.")
    parser.add_argument("--sku", choices=("a3", "a5", "both"), default="both", help="SKU subset to verify.")
    parser.add_argument("--mode", choices=("stratified", "full"), default="stratified", help="Verification scope.")
    parser.add_argument("--max-points-per-slice", type=int, default=DEFAULT_MAX_POINTS_PER_SLICE)
    parser.add_argument("--max-cells", type=int, default=None, help="Optional cap on evaluated cells.")
    parser.add_argument("--family", default=None, help="Optional filter for canonical family name.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Parallel worker process count.")
    parser.add_argument("--cell-timeout-s", type=int, default=DEFAULT_CELL_TIMEOUT_S, help="Per-cell SIGALRM timeout.")
    parser.add_argument("--write-baseline", type=Path, default=None, help="Output JSON path for baseline payload.")
    parser.add_argument("--write-report", type=Path, default=None, help="Output Markdown path for summary report.")
    parser.add_argument("--ratchet-baseline", type=Path, default=None, help="Previous baseline JSON for ratchet check.")
    parser.add_argument("--fail-on-band-breach", action="store_true", help="Exit 1 if any group fails band gating.")
    parser.add_argument("--skip-coverage", action="store_true", help="Skip operator-module operator coverage table.")
    return parser


def _cell_work_priority(cell_meta: Mapping[str, Any]) -> int:
    parallel = parse_arm(str(cell_meta.get("base_arm_id") or "tp1")).parallel
    conc = max(1, int(cell_meta.get("concurrency") or 1))
    return parallel.dp * parallel.pp * parallel.tp * parallel.ep * parallel.dcp * max(1, int(math.log2(conc) + 1))


def _select_cell_ref_for_case(
    refs: Sequence[BoundReverseIndexRef],
    cell_id: str,
    rec: BoundCampaignCase | None,
) -> BoundReverseIndexRef | None:
    """Select the exact occurrence ref for ``(case_id, cell_id)`` matching rank when available."""
    in_cell = [ref for ref in refs if ref.entry.cell_id == cell_id]
    if not in_cell:
        return None
    if len(in_cell) == 1:
        return in_cell[0]
    if rec is not None:
        rank_matched = [
            ref for ref in in_cell
            if ref.entry.rank.present and ref.entry.rank.value == int(rec.case.rank)
        ]
        if rank_matched:
            in_cell = rank_matched
    return min(in_cell, key=lambda ref: ref.occurrence_key())


def _evaluate_cells_parallel(
    selected_cells: Sequence[str],
    cells_catalog: Mapping[str, Mapping[str, Any]],
    assignments: Mapping[str, Sequence[str]],
    case_to_refs: Mapping[str, Sequence[BoundReverseIndexRef]],
    cell_l1_refs: Mapping[str, Sequence[BoundReverseIndexRef]],
    records: Mapping[str, BoundCampaignCase],
    *,
    workers: int,
    cell_timeout_s: int,
    frozen_grid: Mapping[str, FrozenTargetSpec] | None = None,
) -> tuple[list[ScoredSample], list[str], list[dict[str, Any]]]:
    from mindie_agent.sim.prediction.runtime import accel_build

    accel_build.build_accel()
    tasks: list[tuple[Any, ...]] = []
    for cell_id in selected_cells:
        meta = cells_catalog.get(cell_id)
        if meta is None:
            continue
        assigned_cids = sorted(set(assignments.get(cell_id, ())))
        refs: list[BoundReverseIndexRef] = []
        for cid in assigned_cids:
            chosen_ref = _select_cell_ref_for_case(
                case_to_refs.get(cid, ()), cell_id, records.get(cid),
            )
            if chosen_ref is not None:
                refs.append(chosen_ref)
        if not refs:
            continue
        sub_records = {r.case_id: records[r.case_id] for r in refs if r.case_id in records}
        sub_frozen = (
            {cid: frozen_grid[cid] for cid in sub_records if cid in frozen_grid}
            if frozen_grid is not None
            else None
        )
        tasks.append((meta, refs, cell_l1_refs.get(cell_id, ()), sub_records, cell_timeout_s, sub_frozen))
    tasks.sort(key=lambda t: _cell_work_priority(t[0]), reverse=True)
    if not tasks:
        return [], [], []

    def _cell_timeout_error(
        _idx: int, payload: Any, timeout_s: int | float,
    ) -> tuple[list[ScoredSample], list[str], list[dict[str, Any]]]:
        cell_id = str(payload[0].get("cell_id") or "")
        return [], [f"cell_watchdog_killed:{cell_id}:{timeout_s}s"], []

    def _cell_worker_error(
        _idx: int, payload: Any, exc_str: str,
    ) -> tuple[list[ScoredSample], list[str], list[dict[str, Any]]]:
        cell_id = str(payload[0].get("cell_id") or "")
        return [], [f"cell_worker_error:{cell_id}:{exc_str}"], []

    cell_results = _run_tasks_with_hard_watchdog(
        _worker_eval_cell,
        list(enumerate(tasks)),
        workers=int(workers),
        task_timeout_s=cell_timeout_s,
        timeout_error_factory=_cell_timeout_error,
        worker_error_factory=_cell_worker_error,
    )
    all_samples: list[ScoredSample] = []
    all_errors: list[str] = []
    all_mismatches: list[dict[str, Any]] = []
    for samples, errs, mismatches in cell_results:
        all_samples.extend(samples)
        all_errors.extend(errs)
        all_mismatches.extend(mismatches)
    return all_samples, all_errors, all_mismatches


def _extract_errored_case_ids(
    eval_errors: Sequence[str],
    planned_set: set[str],
    assignments: Mapping[str, Sequence[str]],
) -> set[str]:
    """Identify every planned ``case_id`` directly or cell-level impacted by an eval error."""
    errored: set[str] = set()
    for err in eval_errors:
        tokens = str(err).split(":")
        direct = [tok for tok in tokens if tok in planned_set]
        if direct:
            errored.update(direct)
            continue
        for tok in tokens:
            if tok in assignments:
                errored.update(cid for cid in assignments[tok] if cid in planned_set)
    return errored


def _build_target_plan_accounting(
    planned_target_ids: Sequence[str],
    scored_all: Sequence[ScoredSample],
    scored_filtered: Sequence[ScoredSample],
    mismatches: Sequence[Mapping[str, Any]],
    eval_errors: Sequence[str],
    unexecuted_case_ids: Sequence[str],
    assignments: Mapping[str, Sequence[str]],
    *,
    family_filter: str | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Assign every frozen planned target ID exactly one disposition and verify completeness."""
    planned_list = sorted(set(planned_target_ids))
    planned_set = set(planned_list)
    scored_counts = Counter(s.case_id for s in scored_all)
    duplicate_scored = sorted(cid for cid, cnt in scored_counts.items() if cnt > 1)
    extra_scored = sorted(set(scored_counts) - planned_set)
    filtered_set = {s.case_id for s in scored_filtered}
    _ = family_filter
    scored_all_set = set(scored_counts)
    mismatch_set = {str(m.get("case_id") or "") for m in mismatches if m.get("case_id")}
    unexecuted_set = {str(cid) for cid in unexecuted_case_ids if cid in planned_set}
    errored_set = _extract_errored_case_ids(eval_errors, planned_set, assignments)

    dispositions: dict[str, str] = {}
    missing_ids: list[str] = []
    for cid in planned_list:
        if cid in filtered_set:
            dispositions[cid] = DISPOSITION_SCORED
        elif cid in mismatch_set:
            dispositions[cid] = DISPOSITION_MISMATCH
        elif cid in unexecuted_set:
            dispositions[cid] = DISPOSITION_UNEXECUTED_CAP
        elif cid in errored_set:
            dispositions[cid] = DISPOSITION_EVAL_ERROR
        else:
            dispositions[cid] = DISPOSITION_MISSING
            missing_ids.append(cid)

    counts = dict(sorted(Counter(dispositions.values()).items()))
    complete = (
        len(dispositions) == len(planned_list)
        and filtered_set == planned_set
        and scored_all_set == planned_set
        and not missing_ids
        and not duplicate_scored
        and not extra_scored
        and not unexecuted_set
        and not mismatch_set
        and not errored_set
    )
    summary = {
        "planned_count": len(planned_list),
        "scored_count": len(filtered_set & planned_set),
        "duplicate_scored_count": len(duplicate_scored),
        "duplicate_scored_case_ids": duplicate_scored[:TOP_REPORT_FAILURES],
        "extra_scored_count": len(extra_scored),
        "extra_scored_case_ids": extra_scored[:TOP_REPORT_FAILURES],
        "missing_target_count": len(missing_ids),
        "missing_target_case_ids": missing_ids[:TOP_REPORT_FAILURES],
        "unexecuted_count": len(unexecuted_set),
        "unexecuted_case_ids": sorted(unexecuted_set)[:TOP_REPORT_FAILURES],
        "mismatched_count": len(mismatch_set & planned_set),
        "errored_count": len(errored_set & planned_set),
        "disposition_counts": counts,
        "complete": complete,
    }
    return dispositions, summary


def compute_required_point_coverage(
    all_records: Mapping[str, BoundCampaignCase],
    planned_target_ids: Sequence[str],
    frozen_grid: Mapping[str, FrozenTargetSpec],
    scored: Sequence[ScoredSample],
    mismatches: Sequence[Mapping[str, Any]],
    eval_errors: Sequence[str],
    assignments: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Separate raw-store conservation from required-point bare/shell/historical-defect coverage."""
    planned_set = set(planned_target_ids)
    scored_by_id = {s.case_id: s for s in scored if s.case_id in planned_set}
    mismatch_by_id = {
        str(m.get("case_id") or ""): str(m.get("reason") or MISMATCH_SHAPE)
        for m in mismatches
        if m.get("case_id") in planned_set
    }
    mismatch_ids = set(mismatch_by_id)
    historical_defect_mismatch_ids = {
        cid for cid, reason in mismatch_by_id.items()
        if reason in HISTORICAL_V2_DEFECT_MISMATCH_REASONS
    }
    unaccounted_mismatch_ids = mismatch_ids - historical_defect_mismatch_ids
    errored_ids = _extract_errored_case_ids(eval_errors, planned_set, assignments)

    bare_covered_ids: set[str] = set()
    verified_shell_diag_ids: set[str] = set()
    cold_verified_ids: set[str] = set()
    cold_unverified_ids: set[str] = set()
    floor_disq_ids: set[str] = set()
    floor_ambig_ids: set[str] = set()
    shell_diag_ids: set[str] = set()
    for cid in sorted(planned_set):
        fspec = frozen_grid.get(cid)
        sample = scored_by_id.get(cid)
        m2_disp = (
            sample.m2_disposition if sample is not None
            else (fspec.m2_disposition if fspec is not None else M2_DISPOSITION_BARE_ELIGIBLE)
        )
        if m2_disp == M2_DISPOSITION_FLOOR_DISQUALIFIED:
            floor_disq_ids.add(cid)
        elif m2_disp == M2_DISPOSITION_FLOOR_AMBIGUOUS:
            floor_ambig_ids.add(cid)
        elif m2_disp in SHELL_DIAGNOSTIC_M2_DISPOSITIONS:
            shell_diag_ids.add(cid)
        if sample is None or cid in mismatch_ids or cid in errored_ids:
            continue
        if m2_disp == M2_DISPOSITION_BARE_ELIGIBLE:
            bare_covered_ids.add(cid)
            if sample.cold_coverage_verified:
                cold_verified_ids.add(cid)
            else:
                cold_unverified_ids.add(cid)
        elif m2_disp in SHELL_DIAGNOSTIC_M2_DISPOSITIONS:
            if _is_aclgraph_shell_consistent(
                sample,
                empty_control_p50_us=(
                    sample.empty_control_p50_us
                    if sample.empty_control_p50_us is not None
                    else (fspec.empty_control_p50_us if fspec is not None else None)
                ),
                empty_control_band_us=(
                    sample.empty_control_band_us
                    if sample.empty_control_band_us is not None
                    else (fspec.empty_control_band_us if fspec is not None else None)
                ),
            ):
                verified_shell_diag_ids.add(cid)
                if sample.cold_coverage_verified:
                    cold_verified_ids.add(cid)
                else:
                    cold_unverified_ids.add(cid)
            elif not sample.cold_coverage_verified:
                cold_unverified_ids.add(cid)
        elif not sample.cold_coverage_verified:
            cold_unverified_ids.add(cid)

    # Preserve ALL absent qualified slices present in raw store with 0 scored samples
    scored_slice_keys = {
        (s.sku, s.level, s.kind, s.bench_builder, s.upstream_abi)
        for s in scored
    }
    raw_slices: dict[tuple[str, str, str, str, str], int] = Counter()
    for rec in all_records.values():
        ck = rec.canonical_key
        raw_slices[(ck.sku, rec.level, ck.kind, ck.bench_builder, ck.upstream_abi)] += 1
    absent_slices = [
        {
            "sku": sk[0],
            "level": sk[1],
            "kind": sk[2],
            "bench_builder": sk[3],
            "upstream_abi": sk[4],
            "qualified_records": int(cnt),
        }
        for sk, cnt in sorted(raw_slices.items())
        if sk not in scored_slice_keys
    ]

    required_count = len(planned_set)
    scored_verified_ids = bare_covered_ids | verified_shell_diag_ids
    accounted_ids = scored_verified_ids | historical_defect_mismatch_ids
    coverage_complete = bool(
        required_count > 0
        and len(accounted_ids) == required_count
        and len(cold_verified_ids) == len(scored_verified_ids)
        and not cold_unverified_ids
        and not unaccounted_mismatch_ids
        and not errored_ids
        and not floor_disq_ids
        and not floor_ambig_ids
    )
    return {
        "required_count": required_count,
        "scored_count": len(scored_by_id),
        "bare_covered_count": len(bare_covered_ids),
        "verified_shell_diagnostic_count": len(verified_shell_diag_ids),
        "historical_v2_defect_mismatch_count": len(historical_defect_mismatch_ids),
        "contract_mismatch_zero_coverage_count": len(unaccounted_mismatch_ids),
        "cold_verified_covered_count": len(cold_verified_ids),
        "cold_unverified_count": len(cold_unverified_ids),
        "mismatched_zero_coverage_count": len(mismatch_ids),
        "errored_zero_coverage_count": len(errored_ids),
        "env_disqualified_aclgraph_timer_floor_count": len(floor_disq_ids),
        "env_ambiguous_aclgraph_floor_transition_count": len(floor_ambig_ids),
        "aclgraph_shell_diagnostic_only_count": len(shell_diag_ids),
        "absent_qualified_slice_count": len(absent_slices),
        "absent_qualified_slices": absent_slices,
        "coverage_complete": coverage_complete,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """[Cohesive-Pipeline] CLI entrypoint executing live Law 5 v2/v3 silicon verification."""
    t_start = time.monotonic()
    args = build_arg_parser().parse_args(argv)
    skus = ("a3", "a5") if args.sku == "both" else (args.sku,)
    nominal_specs = {
        SKU_SHORT_TO_CANONICAL[s]: nominal_spec_for_sku(SKU_SHORT_TO_CANONICAL[s])
        for s in skus
    }

    records, accounting = load_campaign_records(
        args.store_dir, skus, nominal_specs, workers=args.workers,
    )
    if args.supplemental_msprof is not None:
        supp_rows, supp_meta = load_sealed_msprof_supplement(
            args.supplemental_msprof,
            expected_sha256=args.supplemental_msprof_sha256,
        )
        supp_apply = apply_sealed_msprof_supplement(
            records,
            supp_rows,
            source_file=args.supplemental_msprof.name,
            source_sha256=supp_meta["sha256"],
        )
        accounting["supplemental_msprof"] = {**supp_meta, **supp_apply}

    scoped_records = filter_records_by_family(records, args.family)
    target_ids = (
        set(scoped_records)
        if args.mode == "full"
        else select_stratified_case_ids(scoped_records, max_points_per_slice=args.max_points_per_slice)
    )
    planned_target_ids = tuple(sorted(target_ids))
    frozen_grid = freeze_evaluation_grid(
        scoped_records, nominal_specs, planned_case_ids=planned_target_ids,
    )
    cells_catalog = load_cells_catalog(args.gold_dir, skus)
    case_to_refs, cell_to_cases, cell_l1_refs = load_reverse_index(
        args.deliverables_dir, skus, set(planned_target_ids), workers=args.workers,
    )
    case_to_cell_ids = {
        cid: [r.entry.cell_id for r in refs if r.entry.cell_id in cells_catalog]
        for cid, refs in case_to_refs.items()
    }
    filtered_cell_to_cases = {
        cid: cases for cid, cases in cell_to_cases.items() if cid in cells_catalog
    }
    cover_costs = {
        cid: _cell_cover_cost(cells_catalog[cid]) for cid in filtered_cell_to_cases
    }
    selected_cells, assignments, unmapped_fabric, capped_unexecuted = greedy_set_cover(
        case_to_cell_ids,
        filtered_cell_to_cases,
        planned_target_ids,
        max_cells=(max(0, int(args.max_cells)) if args.max_cells is not None else None),
        cell_costs=cover_costs,
    )
    l2_selected_cells = {
        cell_id
        for cell_id in selected_cells
        if any(
            scoped_records[cid].level == "L2"
            for cid in assignments.get(cell_id, ())
            if cid in scoped_records
        )
    }
    if l2_selected_cells:
        extra_l1 = load_cell_l1_refs_for_cells(
            args.deliverables_dir, skus, l2_selected_cells, workers=args.workers,
        )
        for cell_id, refs in extra_l1.items():
            existing_occs = {r.occurrence_key() for r in cell_l1_refs.get(cell_id, ())}
            merged_refs = list(cell_l1_refs.get(cell_id, ()))
            for ref in refs:
                occ_key = ref.occurrence_key()
                if occ_key not in existing_occs:
                    existing_occs.add(occ_key)
                    merged_refs.append(ref)
            cell_l1_refs[cell_id] = merged_refs

    scored_all, eval_errors, mismatches = _evaluate_cells_parallel(
        selected_cells,
        cells_catalog,
        assignments,
        case_to_refs,
        cell_l1_refs,
        scoped_records,
        workers=args.workers,
        cell_timeout_s=args.cell_timeout_s,
        frozen_grid=frozen_grid,
    )
    unmapped_recs = [scoped_records[cid] for cid in unmapped_fabric if cid in scoped_records]
    fabric_recs, standalone_unmapped_recs = _partition_unmapped_records(unmapped_recs)
    unexecuted_case_ids = list(capped_unexecuted)
    if args.max_cells is None or args.max_cells > 0:
        fab_samples, fab_errs = evaluate_fabric_collectives(
            fabric_recs,
            nominal_specs,
            frozen_grid=frozen_grid,
            workers=args.workers,
            cell_timeout_s=args.cell_timeout_s,
        )
        scored_all.extend(fab_samples)
        eval_errors.extend(fab_errs)
        if standalone_unmapped_recs:
            st_samples, st_errs = evaluate_standalone_unmapped_cases(
                standalone_unmapped_recs,
                nominal_specs,
                frozen_grid=frozen_grid,
                workers=args.workers,
                cell_timeout_s=args.cell_timeout_s,
            )
            scored_all.extend(st_samples)
            eval_errors.extend(st_errs)
    else:
        unexecuted_case_ids.extend(unmapped_fabric)
    unexecuted_case_ids = sorted(set(unexecuted_case_ids))

    scored = list(scored_all)
    dispositions, target_plan_accounting = _build_target_plan_accounting(
        planned_target_ids,
        scored_all,
        scored,
        mismatches,
        eval_errors,
        unexecuted_case_ids,
        assignments,
        family_filter=args.family,
    )
    required_coverage = compute_required_point_coverage(
        records,
        planned_target_ids,
        frozen_grid,
        scored,
        mismatches,
        eval_errors,
        assignments,
    )

    by_group: dict[tuple[str, str, str], list[ScoredSample]] = defaultdict(list)
    for sample in scored:
        by_group[(sample.family, sample.upstream_abi, sample.sku)].append(sample)

    groups_payload: dict[str, Any] = {}
    for (fam, abi, sku), grp_samples in sorted(by_group.items()):
        nom = nominal_specs[sku]
        gkey = f"{fam}|{abi}|{sku}"
        groups_payload[gkey] = evaluate_group_samples(grp_samples, aic_count=nom.aic_count)

    err_counts_by_kind = summarize_eval_errors_by_kind(eval_errors)
    mismatch_summary = summarize_benchmark_contract_mismatches(mismatches)
    physics_invariants = evaluate_physics_invariants(scored)
    accounting["benchmark_contract_mismatch"] = mismatch_summary
    accounting["eval_error_counts_by_kind"] = err_counts_by_kind
    accounting["target_plan"] = target_plan_accounting
    accounting["required_point_coverage"] = required_coverage

    all_point_outcomes = {
        s.case_id: _point_outcome_record(s, BAND_POINT_LIMITS[s.band])
        for s in sorted(scored, key=lambda item: item.case_id)
    }
    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "planned_case_ids": list(planned_target_ids),
        "case_ids": sorted(all_point_outcomes),
        "point_outcomes": all_point_outcomes,
        "dispositions": dispositions,
        "unexecuted_case_ids": unexecuted_case_ids,
        "disposition_counts": target_plan_accounting["disposition_counts"],
        "target_plan_accounting": target_plan_accounting,
        "raw_store_conservation": accounting["raw_store_conservation"],
        "required_point_coverage": required_coverage,
        "coverage_complete": required_coverage["coverage_complete"],
        "metadata": {
            "mode": args.mode,
            "skus": list(skus),
            "family_filter": args.family,
            "target_cases": len(planned_target_ids),
            "selected_cells_total": len(selected_cells),
            "cells_evaluated": len(selected_cells),
            "fabric_cases_evaluated": len(fabric_recs) if (args.max_cells is None or args.max_cells > 0) else 0,
            "unexecuted_case_count": len(unexecuted_case_ids),
            "scored_samples": len(scored),
            "benchmark_contract_mismatch_count": mismatch_summary["total"],
            "pred_below_l_star_count": physics_invariants["pred_below_l_star_count"],
            "l_star_above_obs_count": physics_invariants["l_star_above_obs_count"],
            "eval_error_count": len(eval_errors),
            "eval_error_counts_by_kind": err_counts_by_kind,
            "eval_errors_sample": eval_errors[:TOP_REPORT_FAILURES],
            "elapsed_s": round(time.monotonic() - t_start, METRIC_ROUND_DIGITS),
        },
        "accounting": accounting,
        "physics_invariants": physics_invariants,
        "capture_floor_diagnostics": compute_capture_floor_diagnostics(scored),
        "groups": groups_payload,
    }
    if not args.skip_coverage:
        payload["operator_coverage"] = compute_full_operator_coverage(
            REPO_ROOT, scored, workers=args.workers,
        )

    exit_code = EXIT_OK
    if args.ratchet_baseline is not None:
        try:
            base_doc = json.loads(args.ratchet_baseline.read_text(encoding="utf-8"))
        except TimeoutError:
            raise
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[ERROR] Failed loading ratchet baseline: {exc}", file=sys.stderr)
            return EXIT_FAIL
        ratchet_res = compare_against_ratchet_baseline(
            payload, base_doc, family_filter=args.family,
        )
        payload["ratchet"] = ratchet_res
        if not ratchet_res["passed"]:
            exit_code = EXIT_FAIL

    if args.fail_on_band_breach and (
        not scored
        or any(not g["passed"] for g in groups_payload.values())
        or not physics_invariants["passed"]
        or bool(eval_errors)
        or bool(mismatches)
        or not bool(target_plan_accounting["complete"])
        or not bool(required_coverage["coverage_complete"])
        or int(accounting.get("missing_case_id_count") or 0) > 0
        or int(accounting.get("duplicate_case_id_count") or 0) > 0
        or (not args.skip_coverage and not bool(payload["operator_coverage"]["passed"]))
    ):
        exit_code = EXIT_FAIL

    if args.write_baseline is not None:
        args.write_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.write_baseline.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8",
        )
    if args.write_report is not None:
        args.write_report.parent.mkdir(parents=True, exist_ok=True)
        args.write_report.write_text(render_markdown_report(payload), encoding="utf-8")

    passed_n = sum(1 for g in groups_payload.values() if g["passed"])
    print(
        f"[LAW5-BANDS] mode={args.mode} cells={len(selected_cells)} "
        f"scored={len(scored)} mismatches={mismatch_summary['total']} "
        f"groups_pass={passed_n}/{len(groups_payload)} "
        f"errors={len(eval_errors)} exit={exit_code}"
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
