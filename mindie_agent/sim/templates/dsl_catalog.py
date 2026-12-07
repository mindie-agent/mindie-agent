# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Reference TileLang/AscendC tile pipelines and host dispatch for Tier K3.

[Role] Describe concrete open-source DSL kernel ABIs, capacity and scheduler decisions.
[Invariants] Workspace extents and source-pinned constants have explicit units.
[Timeouts & Locks] Local finite schedule arithmetic. No I/O or locks.
[Side-Effect Policy] Pure CPU modeling of launcher and kernel structures.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from itertools import chain
from types import MappingProxyType
from typing import Literal, TypedDict, TypeVar, Unpack

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, LookupResult, Slot
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
from mindie_agent.sim.prediction.runtime.tile_solver import (
    AlgorithmKind,
    LiveBufferSpec,
    TileCandidate,
    TileInfeasibleError,
    TileShape,
    TileSolution,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
from mindie_agent.sim.schema.json_wire import JsonTree
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.scenario import ResolvedLayerGeometry
from mindie_agent.sim.schema.stack import CacheStateABI, RuntimeQuantPlan
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.subgraphs import SemanticRegion
from mindie_agent.sim.schema.workload import RequestView, commit_tokens_for_view

from .catlass_catalog import dtype_name, unmodeled
from .contracts import (
    ATTN_RES_SYSTEM_RESERVED_UB_BYTES,
    BF16_BYTES,
    DIRECT_MATRIX_ARCH_IDS,
    FP32_BYTES,
    KDA_HEAD_DIM,
    KDA_STATE_HALF,
    DslKernelSpec,
    TemplateSourceRef,
    attn_res_tiling,
    attn_res_ub_footprint,
    ceil_div,
    commit_rows,
    flash_kda_rounds,
)
from .tile_geometry import solve_template_tile

DSL_REPOSITORY = "Ascend/ops-transformer (tilelang-0.1.15)"
DSL_REVISION = "2d3f4f6db0231ac2e9e487cf62e94f6e173eb946"
DSL_SOURCE_REFS = (
    TemplateSourceRef(
        DSL_REPOSITORY, DSL_REVISION, "attention/flash_kda/op_dsl/arch35/flash_kda_metadata.py",
        "78daefe5a42d384557ef3f78ff4716b583edb7b6189e308fa9a78750b5e54572", "_select_template_on_host", (561, 660),
    ),
    TemplateSourceRef(
        DSL_REPOSITORY, DSL_REVISION, "attention/flash_kda/op_dsl/arch35/flash_kda_metadata.py",
        "78daefe5a42d384557ef3f78ff4716b583edb7b6189e308fa9a78750b5e54572", "_DT_ROUTE_PARAMETERS", (1538, 1562),
    ),
    TemplateSourceRef(
        DSL_REPOSITORY, DSL_REVISION, "attention/flash_kda/op_dsl/arch35/flash_kda_persistent.py",
        "20ca2cb501778657240dce4fbaeb2a72ee2cc7dfab56008b619a572f4eb0c313", "CHUNK_SIZE", (82, 160),
    ),
    TemplateSourceRef(
        DSL_REPOSITORY, DSL_REVISION, "attention/flash_kda/op_dsl/arch35/flash_kda_staged.py",
        "6d700560384b670fa08acb71642e6c147b7252a61a7ac1d02aa875254f4fa54f", "_L2_CACHE_DISABLE", (68, 130),
    ),
    TemplateSourceRef(
        DSL_REPOSITORY, DSL_REVISION, "experimental/attention/mega_recurrent_kda/op_dsl/arch35/mega_recurrent_kda_backend.py",
        "ed6987f093cb6cd3ad529bd85ab7f3a583495a428d76a9e62ff15618cb8da5c4", "RecurrentKDAStage", (553, 720),
    ),
    TemplateSourceRef(
        DSL_REPOSITORY, DSL_REVISION, "attention/recurrent_kda/op_host/op_api/aclnn_recurrent_kda.cpp",
        "7a1b6b43921ed6f7b4c0c760ad2a865aac739ec90a2d820be18b7830de5077c7", cann_symbols.RecurrentKdaGetWorkspaceSize, (503, 590),
    ),
    TemplateSourceRef(
        DSL_REPOSITORY, DSL_REVISION, "attention/mla_prolog_v3/examples/arch35/test_aclnn_mla_prolog_v4_weight_nz_fqkvq.cpp",
        "eacd138b302594199e390ea59a9c7a7898233d113ddfae9d009b10e66059f71a", cann_symbols.MlaPrologV4WeightNz, (380, 440),
    ),
    TemplateSourceRef(
        "cann/cannbot-dsl", "5e7ace8cdcc16a5b062ba69d8fdf93d4f1d62223",
        "samples/vector/block_attn_res_update_rms_norm/block_attn_res_update_rms_norm.py",
        "fa29996cbc9f746f6ff6de05775dee3a7cc128fe58b2abdd1d32e4a07060d443", "_launch_update_kernel", (889, 908),
    ),
    TemplateSourceRef(
        DSL_REPOSITORY, DSL_REVISION, "attention/quant_sparse_lightning_indexer/op_dsl/quant_sparse_lightning_indexer.py",
        "2e1500889ac1ec292d1cba0c3f3c8ca876f52d346152a127df1f5289212e60f0", "QsliCube", (1005, 1110),
    ),
    TemplateSourceRef(
        DSL_REPOSITORY, DSL_REVISION, "attention/mixed_quant_sparse_flash_mla/op_api/aclnn_mixed_quant_sparse_flash_mla.cpp",
        "25299f4b4f35b01f007962d49eb3821fd7c184fd2a2564f78c7261f88261725a", cann_symbols.MixedQuantSparseFlashMlaGetWorkspaceSize, (43, 85),
    ),
)
FLASH_KDA = "dsl.flash_kda"
MEGA_KDA = "dsl.mega_recurrent_kda"
COMMIT_KDA = "dsl.commit_recurrent_kda"
MLA_PROLOG = "dsl.mla_prolog_v4"
ATTN_RES = "dsl.block_attn_res_update_rms_norm"
QSLI = "dsl.quant_sparse_lightning_indexer"
MQSMLA = "dsl.mixed_quant_sparse_flash_mla"
_FLASH_SOURCE_COUNT = 4
_DSL_SOURCES = dict(zip(
    (FLASH_KDA, MEGA_KDA, COMMIT_KDA, MLA_PROLOG, ATTN_RES, QSLI, MQSMLA),
    (DSL_SOURCE_REFS[:_FLASH_SOURCE_COUNT], *(DSL_SOURCE_REFS[i:i + 1] for i in range(_FLASH_SOURCE_COUNT, len(DSL_SOURCE_REFS)))),
    strict=True,
))
DSL_KERNEL_IDS = (FLASH_KDA, MEGA_KDA, COMMIT_KDA, MLA_PROLOG, ATTN_RES, QSLI, MQSMLA)
INT32_BYTES = 4
KDA_CHUNK = 64
KDA_INVERSE_BUFFERS = 4
KDA_AIC_CORE_LIMIT = 32
KDA_DEFAULT_WORKSPACE_SLOTS = 861
KDA_CHUNK_TASK_WORDS = 6
KDA_HEADER_WORDS = 11
KDA_CALIBRATED_CHUNK_RANGE = range(64, 257)
KDA_CALIBRATED_GROUP_LIMIT = 16
KDA_MAX_VALUE_HEADS = 96
KDA_MAX_CHUNK_GROUP = 512
KDA_SHORT_TRAIN_GROUP = 13
KDA_SHORT_TRAIN_MIN_LENGTH = 8192
KDA_BETA_TILE = 16
KDA_CONV_TAPS = 4
KDA_CONV_STREAMS = 3
KDA_CONV_HISTORY_KEEP = KDA_CONV_TAPS - 2
MEGA_MODEL_HEADS = 96
MEGA_HIDDEN_SIZE = 7168
MEGA_TP_DEGREES = (4, 8, 16)
MEGA_SEQUENCE_LENGTHS = (4, 8)
KDA_REPLAY_CAPACITY = max(MEGA_SEQUENCE_LENGTHS)
MEGA_MODEL_BATCH_LIMIT = 32
MEGA_AIC_QUOTAS = (8, 16, 24, 28, 32)
COMMIT_CORE_QUOTAS = (8, 24, 28, 32)
ATTN_RES_HIDDEN_SIZE = 7168
ATTN_RES_VL = 64
ROUTE_COST_SCALE = 64
PARTS_PER_MILLION = 1_000_000
_ROUTE_PARAMS_STRIDE = 16
_ROUTE_SCHEMA = 13
_ROUTE_SCHEMAS = frozenset({6, 7})
_INT64_MAX = (1 << 63) - 1
_MAX_SCALED_QUANTITY = _INT64_MAX // ROUTE_COST_SCALE
_ARCH35_BASE_ROUTE_PARAMETERS = (
    0, 2711857704, 699286307, 16555661144, 28359460, 94263834, 94263834, 12013349865,
    1045656019, 84358156, 12842477, 2527878117, 181898838, 6, 8441, 0,
    0, 692059912, 851406583, 21510815509, 73490570, 81791118, 166178779, 12029971961,
    2552246171, 459139222, 45086212, 2303638937, 143977434, 6, 18992, 0,
)
_ARCH35_HIGH_BW_ROUTE_PARAMETERS = (
    4135271144, 193981546, 366448654, 12881511041, 29417161, 4351059785, 158980371, 10652650460,
    3206978745, 332321804, 0, 419242242, 29945874, 7, 0, 0,
    20317858430, 1160598799, 1018161115, 1015361233, 14389959, 933231823, 115749683, 11499084207,
    4373896639, 413928806, 41555011, 0, 0, 7, 0, 0,
)
_FLASH_ROUTE_PROFILES: Mapping[str, tuple[int, ...]] = MappingProxyType({
    "arch35_high_bw": _ARCH35_HIGH_BW_ROUTE_PARAMETERS,
    "arch35_base": _ARCH35_BASE_ROUTE_PARAMETERS,
})
_HIGH_BW_HBM_THRESHOLD_BPS = 2_500_000_000_000.0
_ARCH35_BASE_SKU_TAGS = frozenset({"ascend950pr", "ascend950pr_9579", "ascend950pr_958b", "arch35_base"})
_ARCH35_HIGH_BW_SKU_TAGS = frozenset({
    "ascend950dt", "ascend950dt_9581", "ascend950dt_9582", "ascend950dt_9589", "arch35_high_bw",
})
MLA_COLUMN_TILE = 96
MLA_K_TILE = 128
MLA_QB_GROUP_HEADS = 4
MLA_DIM_MIN = 1024
MLA_DIM_MAX = 8192
MLA_DIM_ALIGN = 256
MLA_Q_LORA_WIDTHS = frozenset({640, 1024, 1536, 2048})
MLA_MAX_HEADS = 128
MLA_KV_LORA_DIM = 512
MLA_NOPE_ROPE_PAIRS = frozenset({(128, 64), (192, 64), (256, 0)})
MLA_PAGE_SIZE_MIN = 16
MLA_PAGE_SIZE_MAX = 1024
MLA_PAGE_SIZE_ALIGN = 16
MLA_TOKEN_PROFILES = ((1, 1, 1), (8, 2, 8), (16, 9, 16), (32, 17, 32), (64, 33, 64), (128, 65, 128))
MLA_SMALL_PARTIAL_MAX_ROWS = 8
MLA_GLOBAL_FRONT_MAX_ROWS = 64
MLA_DEFAULT_KVR = 576
MLA_DEFAULT_HEADS = 128
MLA_DEFAULT_NOPE = 128
MLA_DEFAULT_ROPE = 64
MLA_CACHE_PAGE_SIZE = 16
MLA_CACHE_NZ_LANE_BYTES = 32
MLA_SCRATCH_TOKEN_CAP = 1024
MLA_SCRATCH_TARGET_BYTES = 32 * 1024 * 1024
MLA_SCRATCH_ALIGNMENT = 32
MLA_QA_PARTIALS = 4
MLA_NZ_PARTIAL_Q_LORA = 1536
MLA_AMAX_LANES = 64
MLA_FRONT_SMALL_NZ_WIDTH = 32
MLA_FRONT_PARTIAL_1536_WIDTH = 48
MLA_FRONT_MEDIUM_NZ_WIDTH = 64
MLA_GLOBAL_FRONT_1536_WIDTH = 192
MLA_SMALL_NZ_Q_LORA_WIDTHS = frozenset({640, 1024})
MLA_QB_GROUP_Q_LORA_WIDTHS = frozenset({1536, 2048})
MLA_QB_GROUP_MIN_HEADS = 96
MLA_QB_GROUP_BM16_HEADS = 2
MLA_QB_GROUP_MAX_BM = 16
MLA_QB_WIDE_WIDTHS = (256, 192)
MLA_QB_NZ_WIDTHS = (128, 96, 64)
MLA_WKB_STREAM_MIN_HEADS = 64
MLA_WKB_N_CHUNKS = 4
QSLI_TILE_M = 32
QSLI_TILE_N = 512
QSLI_PACKED_D = 64
QSLI_SCALE_ROW_BYTES = 4
QSLI_CANDIDATE_BLOCK_SIZE = 8
QSLI_CANDIDATE_CAPACITY = 2048
QSLI_MAX_TOPK = 8192
QSLI_TRUNK = 16384
QSLI_HISTOGRAM_BINS = 256
QSLI_MERGE_ALIGN = 128
QSLI_STAGING_DEPTH = 4
QSLI_MAX_CUBE_WORKERS = 36
QSLI_METADATA_BYTES = 1024 * 8
MQSMLA_HEADS = 64
MQSMLA_SMALL_HEAD_BUCKET = 32
MQSMLA_KV_HEADS = 1
MQSMLA_NOPE_DIM = 448
MQSMLA_ROPE_DIM = 64
MQSMLA_HEAD_DIM = MQSMLA_NOPE_DIM + MQSMLA_ROPE_DIM
MQSMLA_KV_TILE = 128
KV_ROW_BYTES_ORI = 544
KV_ROW_BYTES_CMP = 320
MQSMLA_L1_KV_BYTES = 384 * 1024
MQSMLA_Q_L1_WIDTH = 896
MQSMLA_L1_Q_BYTES = MQSMLA_HEADS * MQSMLA_Q_L1_WIDTH * BF16_BYTES
MQSMLA_L1_P_BYTES = MQSMLA_HEADS * MQSMLA_KV_TILE * BF16_BYTES
MQSMLA_KV_DEPTH = 3
MQSMLA_L0_SLOTS = 4
MQSMLA_PV_ACC_SLOTS = 8
MQSMLA_RESULT_CHANNELS = 2
MQSMLA_RESULT_HALF_D = MQSMLA_HEAD_DIM // 2
MQSMLA_RESULT_ROW_FACTOR = 2
MQSMLA_RAW_GATHER_ROWS = 32
MQSMLA_V0_OUT_FRACTALS = MQSMLA_HEAD_DIM // 16
MQSMLA_V0_OUT_PAD_ROWS = 17
MQSMLA_V0_OUT_LANE = 16
MQSMLA_V0_OUT_DEPTH = 2
MQSMLA_SOFTMAX_STATE_VECTORS = 8
MQSMLA_FD_SLOT_BYTES = (MQSMLA_HEADS * MQSMLA_HEAD_DIM + 2 * MQSMLA_HEADS) * FP32_BYTES
MQSMLA_FD_BYTES_PER_CORE = 2 * MQSMLA_FD_SLOT_BYTES


class QkvQuantMode(StrEnum):
    A16C16 = "A16C16"
    FP8 = "FP8"
    FP8_TENSOR = "FP8_TENSOR"
    HiF8 = "HiF8"
    PA_BSND = "PA_BSND"

    __str__ = Enum.__str__


@dataclass(frozen=True, slots=True)
class FlashKdaProblem:
    lengths: tuple[int, ...]
    value_heads: int = 1
    query_heads: int = 1
    requested_template: str = "auto"
    route_coefficients: tuple[int, ...] = ()
    workspace_slots: int = KDA_DEFAULT_WORKSPACE_SLOTS
    max_chunk_group: Slot[int] = EMPTY_SLOT
    layout_kind: int = 0
    has_cu: bool = False
    calibration_enabled: bool = True
    metadata_word_capacity: Slot[int] = EMPTY_SLOT
    metadata_ms: float = 0
    eager_d2h_bytes: int = 0
    eager_d2h_ms: float = 0
    save_matrices: bool = False
    save_kernel_caches: bool = False
    save_chunk_states: bool = False
    device_name: str = ""
    has_initial_state: bool = False
    return_final_state: bool = True
    enable_grad: bool = False


@dataclass(frozen=True, slots=True)
class MegaRecurrentKdaProblem:
    """Equal-length optimized schedule. Batch is the model batch before TP."""

    batch: int
    tp: int
    sequence: int
    num_heads: int
    hidden_size: int
    unfused_launches: tuple[str, ...] = (
        "input_projection", "causal_conv", "recurrent_kda", "output_gate", "output_projection",
    )
    state_indices: tuple[int, ...] = ()
    replay_capacity: Slot[int] = EMPTY_SLOT
    u_stride0: Slot[int] = EMPTY_SLOT
    k_stride0: Slot[int] = EMPTY_SLOT
    decay_stride0: Slot[int] = EMPTY_SLOT
    checkpoint_stride0: Slot[int] = EMPTY_SLOT
    conv_state_stride0: Slot[int] = EMPTY_SLOT
    conv_accepted: tuple[int, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class CommitRecurrentKdaProblem:
    accepted: tuple[int, ...]
    heads: int = 1
    row_partitions: Slot[int] = EMPTY_SLOT
    state_indices: tuple[int, ...] = ()
    replay_capacity: Slot[int] = EMPTY_SLOT
    u_stride0: Slot[int] = EMPTY_SLOT
    k_stride0: Slot[int] = EMPTY_SLOT
    decay_stride0: Slot[int] = EMPTY_SLOT
    checkpoint_stride0: Slot[int] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class MlaPrologProblem:
    tokens: int
    dim: int
    q_lora: int = MLA_NZ_PARTIAL_Q_LORA
    kvr: int = MLA_DEFAULT_KVR
    heads: int = MLA_DEFAULT_HEADS
    q_nope: int = MLA_DEFAULT_NOPE
    rope: int = MLA_DEFAULT_ROPE
    mode: QkvQuantMode | int = QkvQuantMode.A16C16
    weight_format: str = "nz"
    return_qr: bool = True
    cache_layout: str = "PA_BSND"
    cache_page_size: int = MLA_CACHE_PAGE_SIZE
    cache_index: Slot[tuple[int, ...]] = EMPTY_SLOT

    @property
    def quant_mode(self) -> QkvQuantMode:
        mode = self.mode
        if isinstance(mode, int):
            if type(mode) is int and 0 <= mode < len(_MLA_QUANT_MODES):
                return _MLA_QUANT_MODES[mode]
            raise ValueError(f"{mode!r} is not a valid QkvQuantMode")
        return QkvQuantMode.A16C16 if mode == QkvQuantMode.PA_BSND else mode

    @property
    def cache_row_bytes(self) -> int:
        if self.quant_mode == QkvQuantMode.FP8:
            latent = self.kvr - self.rope
            return latent + self.rope * BF16_BYTES + ceil_div(latent, KDA_HEAD_DIM) * FP32_BYTES
        return self.kvr * BF16_BYTES if self.quant_mode == QkvQuantMode.A16C16 else self.kvr


_MLA_QUANT_MODES = (QkvQuantMode.A16C16, QkvQuantMode.FP8, QkvQuantMode.FP8_TENSOR, QkvQuantMode.HiF8)
MLA_QUANTIZED_QUERY = frozenset({QkvQuantMode.FP8_TENSOR, QkvQuantMode.HiF8})


@dataclass(frozen=True, slots=True)
class AttnResProblem:
    tokens: int
    hidden_size: int
    dtype: str = "bf16"


@dataclass(frozen=True, slots=True)
class QsliProblem:
    query_rows: int
    candidates: int
    topk: int
    split_parts: int = 1
    metadata_ms: float = 0
    candidate_block_indices: tuple[int, ...] | tuple[tuple[int, ...], ...] = ()
    block_table: tuple[int, ...] | tuple[tuple[int, ...], ...] = ()
    pa_block_size: int = QSLI_CANDIDATE_BLOCK_SIZE

    def block_ids(self, query: int) -> tuple[int, ...]:
        return _table_row(self.candidate_block_indices, query)

    def page_table(self, query: int) -> tuple[int, ...]:
        return _table_row(self.block_table, query)


@dataclass(frozen=True, slots=True)
class MixedQuantSparseMlaProblem:
    n_ori: int
    n_cmp: int
    queries: int = 1
    heads: int = MQSMLA_HEADS
    kv_heads: int = MQSMLA_KV_HEADS
    head_dim: int = MQSMLA_HEAD_DIM
    split_parts: int = 1
    metadata_ms: float = 0
    part_lengths: tuple[int, ...] = ()
    topk_indices: tuple[int, ...] | tuple[tuple[int, ...], ...] = ()
    page_table: tuple[int, ...] = field(default_factory=tuple)
    block_table: tuple[int, ...] = field(default_factory=tuple)
    page_size: int = MQSMLA_KV_TILE
    has_sink: bool = True
    sink_size: int = 0
    ori_block_table: tuple[int, ...] = field(default_factory=tuple)
    cmp_block_table: tuple[int, ...] = field(default_factory=tuple)

    @property
    def block_tables(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return self.ori_block_table or self.page_table or self.block_table, self.cmp_block_table

    def sparse_rows(self, query: int) -> tuple[int, ...]:
        return _table_row(self.topk_indices, query)


def _table_row(table: Sequence[int | Sequence[int]], query: int) -> tuple[int, ...]:
    row = table[query] if table and isinstance(table[0], (tuple, list)) else table
    if isinstance(row, int):
        raise ModelingError("dsl_query_table_row_invalid")
    entries = tuple(item for item in row if isinstance(item, int))
    if len(entries) != len(row):
        raise ModelingError("dsl_query_table_entry_invalid")
    return entries


_DSL_PROBLEMS = dict(zip(DSL_KERNEL_IDS, (
    FlashKdaProblem, MegaRecurrentKdaProblem, CommitRecurrentKdaProblem, MlaPrologProblem,
    AttnResProblem, QsliProblem, MixedQuantSparseMlaProblem,
), strict=True))


DslProblem = (
    FlashKdaProblem | MegaRecurrentKdaProblem | CommitRecurrentKdaProblem | MlaPrologProblem
    | AttnResProblem | QsliProblem | MixedQuantSparseMlaProblem
)

_DSL_REFERENCE_PROBES: Mapping[str, DslProblem] = MappingProxyType({
    FLASH_KDA: FlashKdaProblem((KDA_CHUNK,)),
    MEGA_KDA: MegaRecurrentKdaProblem(
        batch=1, tp=MEGA_TP_DEGREES[0], sequence=MEGA_SEQUENCE_LENGTHS[0],
        num_heads=MEGA_MODEL_HEADS, hidden_size=MEGA_HIDDEN_SIZE,
    ),
    COMMIT_KDA: CommitRecurrentKdaProblem((1,)),
    MLA_PROLOG: MlaPrologProblem(tokens=1, dim=MLA_DIM_MIN),
    ATTN_RES: AttnResProblem(tokens=1, hidden_size=ATTN_RES_HIDDEN_SIZE),
    QSLI: QsliProblem(query_rows=1, candidates=QSLI_TILE_N, topk=1),
    MQSMLA: MixedQuantSparseMlaProblem(n_ori=MQSMLA_KV_TILE, n_cmp=MQSMLA_KV_TILE),
})


def reference_probe_problem(kernel_id: str) -> DslProblem:
    """Return the representative problem for a registered DSL reference."""
    if kernel_id not in _DSL_REFERENCE_PROBES:
        raise ModelingError(f"template_probe_problem_unavailable:{kernel_id}")
    return _DSL_REFERENCE_PROBES[kernel_id]


_Scalar = TypeVar("_Scalar", int, str, bool)


def _dsl_scalar(value: JsonTree, expected: type[_Scalar]) -> _Scalar:
    if type(value) is expected and isinstance(value, expected):
        return value
    raise ModelingError(f"dsl_scalar_declaration_invalid:{expected.__name__}:{value!r}")


def _dsl_number(value: JsonTree) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    raise ModelingError(f"dsl_numeric_declaration_invalid:{value!r}")


def _dsl_row(value: JsonTree, element: type[_Scalar]) -> tuple[_Scalar, ...]:
    if not isinstance(value, (list, tuple)):
        raise ModelingError(f"dsl_row_declaration_invalid:{value!r}")
    return tuple(_dsl_scalar(item, element) for item in value)


def _dsl_table(value: JsonTree) -> tuple[int, ...] | tuple[tuple[int, ...], ...]:
    if not isinstance(value, (list, tuple)):
        raise ModelingError(f"dsl_table_declaration_invalid:{value!r}")
    if value and isinstance(value[0], (tuple, list)):
        return tuple(_dsl_row(row, int) for row in value)
    return _dsl_row(value, int)


def _dsl_int_override(value: JsonTree) -> Slot[int]:
    if value is None or value is JsonNull.NULL:
        return EMPTY_SLOT
    return Slot.of(_dsl_scalar(value, int))


def _dsl_cache_index(value: JsonTree) -> Slot[tuple[int, ...]]:
    if value is None or value is JsonNull.NULL:
        return EMPTY_SLOT
    return Slot.of(_dsl_row(value, int))


def _dsl_quant_mode(value: JsonTree) -> QkvQuantMode | int:
    if type(value) is int:
        return value
    if isinstance(value, str):
        return QkvQuantMode(value)
    raise ModelingError(f"dsl_quant_mode_invalid:{value!r}")


def _decode_dsl_problem(name: str, fields: Mapping[str, JsonTree]) -> DslProblem:
    if name == FLASH_KDA:
        unknown = set(fields).difference({
            "lengths", "value_heads", "query_heads", "requested_template",
            "route_coefficients", "workspace_slots", "max_chunk_group", "layout_kind",
            "has_cu", "calibration_enabled", "metadata_word_capacity", "metadata_ms",
            "eager_d2h_bytes", "eager_d2h_ms", "save_matrices", "save_kernel_caches",
            "save_chunk_states", "device_name", "has_initial_state", "return_final_state",
            "enable_grad",
        })
        if unknown:
            raise ModelingError(f"dsl_problem_fields_unknown:{name}:{','.join(sorted(unknown))}")
        return FlashKdaProblem(
            lengths=_dsl_row(fields["lengths"], int),
            value_heads=_dsl_scalar(fields.get("value_heads", 1), int),
            query_heads=_dsl_scalar(fields.get("query_heads", 1), int),
            requested_template=_dsl_scalar(fields.get("requested_template", 'auto'), str),
            route_coefficients=_dsl_row(fields["route_coefficients"], int) if "route_coefficients" in fields else (),
            workspace_slots=_dsl_scalar(fields.get("workspace_slots", KDA_DEFAULT_WORKSPACE_SLOTS), int),
            max_chunk_group=_dsl_int_override(fields.get("max_chunk_group", JsonNull.NULL)),
            layout_kind=_dsl_scalar(fields.get("layout_kind", 0), int),
            has_cu=_dsl_scalar(fields.get("has_cu", False), bool),
            calibration_enabled=_dsl_scalar(fields.get("calibration_enabled", True), bool),
            metadata_word_capacity=_dsl_int_override(fields.get("metadata_word_capacity", JsonNull.NULL)),
            metadata_ms=_dsl_number(fields.get("metadata_ms", 0)),
            eager_d2h_bytes=_dsl_scalar(fields.get("eager_d2h_bytes", 0), int),
            eager_d2h_ms=_dsl_number(fields.get("eager_d2h_ms", 0)),
            save_matrices=_dsl_scalar(fields.get("save_matrices", False), bool),
            save_kernel_caches=_dsl_scalar(fields.get("save_kernel_caches", False), bool),
            save_chunk_states=_dsl_scalar(fields.get("save_chunk_states", False), bool),
            device_name=_dsl_scalar(fields.get("device_name", ''), str),
            has_initial_state=_dsl_scalar(fields.get("has_initial_state", False), bool),
            return_final_state=_dsl_scalar(fields.get("return_final_state", True), bool),
            enable_grad=_dsl_scalar(fields.get("enable_grad", False), bool),
        )
    if name == MEGA_KDA:
        unknown = set(fields).difference({
            "batch", "tp", "sequence", "num_heads",
            "hidden_size", "unfused_launches", "state_indices", "replay_capacity",
            "u_stride0", "k_stride0", "decay_stride0", "checkpoint_stride0",
            "conv_state_stride0", "conv_accepted",
        })
        if unknown:
            raise ModelingError(f"dsl_problem_fields_unknown:{name}:{','.join(sorted(unknown))}")
        return MegaRecurrentKdaProblem(
            batch=_dsl_scalar(fields["batch"], int),
            tp=_dsl_scalar(fields["tp"], int),
            sequence=_dsl_scalar(fields["sequence"], int),
            num_heads=_dsl_scalar(fields["num_heads"], int),
            hidden_size=_dsl_scalar(fields["hidden_size"], int),
            unfused_launches=_dsl_row(fields["unfused_launches"], str) if "unfused_launches" in fields else ('input_projection', 'causal_conv', 'recurrent_kda', 'output_gate', 'output_projection'),
            state_indices=_dsl_row(fields["state_indices"], int) if "state_indices" in fields else (),
            replay_capacity=_dsl_int_override(fields.get("replay_capacity", JsonNull.NULL)),
            u_stride0=_dsl_int_override(fields.get("u_stride0", JsonNull.NULL)),
            k_stride0=_dsl_int_override(fields.get("k_stride0", JsonNull.NULL)),
            decay_stride0=_dsl_int_override(fields.get("decay_stride0", JsonNull.NULL)),
            checkpoint_stride0=_dsl_int_override(fields.get("checkpoint_stride0", JsonNull.NULL)),
            conv_state_stride0=_dsl_int_override(fields.get("conv_state_stride0", JsonNull.NULL)),
            conv_accepted=_dsl_row(fields["conv_accepted"], int) if "conv_accepted" in fields else (),
        )
    if name == COMMIT_KDA:
        unknown = set(fields).difference({
            "accepted", "heads", "row_partitions", "state_indices",
            "replay_capacity", "u_stride0", "k_stride0", "decay_stride0",
            "checkpoint_stride0",
        })
        if unknown:
            raise ModelingError(f"dsl_problem_fields_unknown:{name}:{','.join(sorted(unknown))}")
        return CommitRecurrentKdaProblem(
            accepted=_dsl_row(fields["accepted"], int),
            heads=_dsl_scalar(fields.get("heads", 1), int),
            row_partitions=_dsl_int_override(fields.get("row_partitions", JsonNull.NULL)),
            state_indices=_dsl_row(fields["state_indices"], int) if "state_indices" in fields else (),
            replay_capacity=_dsl_int_override(fields.get("replay_capacity", JsonNull.NULL)),
            u_stride0=_dsl_int_override(fields.get("u_stride0", JsonNull.NULL)),
            k_stride0=_dsl_int_override(fields.get("k_stride0", JsonNull.NULL)),
            decay_stride0=_dsl_int_override(fields.get("decay_stride0", JsonNull.NULL)),
            checkpoint_stride0=_dsl_int_override(fields.get("checkpoint_stride0", JsonNull.NULL)),
        )
    if name == MLA_PROLOG:
        unknown = set(fields).difference({
            "tokens", "dim", "q_lora", "kvr",
            "heads", "q_nope", "rope", "mode",
            "weight_format", "return_qr", "cache_layout", "cache_page_size",
            "cache_index",
        })
        if unknown:
            raise ModelingError(f"dsl_problem_fields_unknown:{name}:{','.join(sorted(unknown))}")
        return MlaPrologProblem(
            tokens=_dsl_scalar(fields["tokens"], int),
            dim=_dsl_scalar(fields["dim"], int),
            q_lora=_dsl_scalar(fields.get("q_lora", MLA_NZ_PARTIAL_Q_LORA), int),
            kvr=_dsl_scalar(fields.get("kvr", MLA_DEFAULT_KVR), int),
            heads=_dsl_scalar(fields.get("heads", MLA_DEFAULT_HEADS), int),
            q_nope=_dsl_scalar(fields.get("q_nope", MLA_DEFAULT_NOPE), int),
            rope=_dsl_scalar(fields.get("rope", MLA_DEFAULT_ROPE), int),
            mode=_dsl_quant_mode(fields.get("mode", QkvQuantMode.A16C16)),
            weight_format=_dsl_scalar(fields.get("weight_format", 'nz'), str),
            return_qr=_dsl_scalar(fields.get("return_qr", True), bool),
            cache_layout=_dsl_scalar(fields.get("cache_layout", 'PA_BSND'), str),
            cache_page_size=_dsl_scalar(fields.get("cache_page_size", MLA_CACHE_PAGE_SIZE), int),
            cache_index=_dsl_cache_index(fields.get("cache_index", JsonNull.NULL)),
        )
    if name == ATTN_RES:
        unknown = set(fields).difference({
            "tokens", "hidden_size", "dtype",
        })
        if unknown:
            raise ModelingError(f"dsl_problem_fields_unknown:{name}:{','.join(sorted(unknown))}")
        tokens = _dsl_scalar(fields["tokens"], int)
        hidden_size = _dsl_scalar(fields["hidden_size"], int)
        if "dtype" in fields:
            return AttnResProblem(tokens, hidden_size, dtype=_dsl_scalar(fields["dtype"], str))
        return AttnResProblem(tokens, hidden_size)
    if name == QSLI:
        unknown = set(fields).difference({
            "query_rows", "candidates", "topk", "split_parts",
            "metadata_ms", "candidate_block_indices", "block_table", "pa_block_size",
        })
        if unknown:
            raise ModelingError(f"dsl_problem_fields_unknown:{name}:{','.join(sorted(unknown))}")
        return QsliProblem(
            query_rows=_dsl_scalar(fields["query_rows"], int),
            candidates=_dsl_scalar(fields["candidates"], int),
            topk=_dsl_scalar(fields["topk"], int),
            split_parts=_dsl_scalar(fields.get("split_parts", 1), int),
            metadata_ms=_dsl_number(fields.get("metadata_ms", 0)),
            candidate_block_indices=_dsl_table(fields["candidate_block_indices"]) if "candidate_block_indices" in fields else (),
            block_table=_dsl_table(fields["block_table"]) if "block_table" in fields else (),
            pa_block_size=_dsl_scalar(fields.get("pa_block_size", QSLI_CANDIDATE_BLOCK_SIZE), int),
        )
    if name == MQSMLA:
        unknown = set(fields).difference({
            "n_ori", "n_cmp", "queries", "heads",
            "kv_heads", "head_dim", "split_parts", "metadata_ms",
            "part_lengths", "topk_indices", "page_table", "block_table",
            "page_size", "has_sink", "sink_size", "ori_block_table",
            "cmp_block_table",
        })
        if unknown:
            raise ModelingError(f"dsl_problem_fields_unknown:{name}:{','.join(sorted(unknown))}")
        return MixedQuantSparseMlaProblem(
            n_ori=_dsl_scalar(fields["n_ori"], int),
            n_cmp=_dsl_scalar(fields["n_cmp"], int),
            queries=_dsl_scalar(fields.get("queries", 1), int),
            heads=_dsl_scalar(fields.get("heads", MQSMLA_HEADS), int),
            kv_heads=_dsl_scalar(fields.get("kv_heads", MQSMLA_KV_HEADS), int),
            head_dim=_dsl_scalar(fields.get("head_dim", MQSMLA_HEAD_DIM), int),
            split_parts=_dsl_scalar(fields.get("split_parts", 1), int),
            metadata_ms=_dsl_number(fields.get("metadata_ms", 0)),
            part_lengths=_dsl_row(fields["part_lengths"], int) if "part_lengths" in fields else (),
            topk_indices=_dsl_table(fields["topk_indices"]) if "topk_indices" in fields else (),
            page_table=_dsl_row(fields["page_table"], int) if "page_table" in fields else (),
            block_table=_dsl_row(fields["block_table"], int) if "block_table" in fields else (),
            page_size=_dsl_scalar(fields.get("page_size", MQSMLA_KV_TILE), int),
            has_sink=_dsl_scalar(fields.get("has_sink", True), bool),
            sink_size=_dsl_scalar(fields.get("sink_size", 0), int),
            ori_block_table=_dsl_row(fields["ori_block_table"], int) if "ori_block_table" in fields else (),
            cmp_block_table=_dsl_row(fields["cmp_block_table"], int) if "cmp_block_table" in fields else (),
        )
    raise ModelingError(f"dsl_kernel_unknown:{name}")


def dsl_problem(
    kernel_id: str, problem: DslProblem | Mapping[str, JsonTree],
) -> tuple[str, DslProblem]:
    name = next((key for key in DSL_KERNEL_IDS if kernel_id == key or kernel_id.startswith(key + ".")), None)
    if name is None:
        raise ModelingError(f"dsl_kernel_unknown:{kernel_id}")
    normalized = _decode_dsl_problem(name, problem) if isinstance(problem, Mapping) else problem
    if not isinstance(normalized, _DSL_PROBLEMS[name]):
        raise ModelingError(f"dsl_problem_type_mismatch:{kernel_id}")
    return name, normalized


_ATTENTION_REGION_KINDS = frozenset({"latent_attention", "softmax_attention"})
_COMMIT_KDA_REGION_KINDS = frozenset({"linear_attention", "speculative_control"})
_MLA_STATE_SLOT_KINDS = frozenset({"mla_latent_rope"})
_INDEX_STATE_SLOT_KINDS = frozenset({"dsa_sparse_index"})
_LINEAR_STATE_SLOT_KINDS = frozenset({"linear_conv_recurrent", "recover_ssm_ring"})


def _validate_region_builder_inputs(
    region: SemanticRegion,
    layer_geometry: ResolvedLayerGeometry,
    quant_plan: RuntimeQuantPlan,
    step_request: StepRequest,
    ops_by_id: Mapping[str, OpSpec],
) -> tuple[OpSpec, ...]:
    """Validate typed K3 region-builder contracts and resolve ordered region ``OpSpec``s."""
    if not isinstance(region, SemanticRegion):
        raise ModelingError("dsl_region_builder_requires_semantic_region")
    if not isinstance(layer_geometry, ResolvedLayerGeometry):
        raise ModelingError("dsl_region_builder_requires_layer_geometry")
    if not isinstance(quant_plan, RuntimeQuantPlan):
        raise ModelingError("dsl_region_builder_requires_runtime_quant_plan")
    if not isinstance(step_request, StepRequest):
        raise ModelingError("dsl_region_builder_requires_step_request")
    if region.layer >= 0 and region.layer != layer_geometry.layer_index:
        return ()
    return tuple(ops_by_id[oid] for oid in region.op_ids if oid in ops_by_id)


def _explicit_step_views(
    step_request: StepRequest,
    *,
    replica: int = 0,
    request_views: Slot[Sequence[RequestView]] = EMPTY_SLOT,
) -> Slot[tuple[RequestView, ...]]:
    """Resolve explicit views, preserving an explicit empty assignment."""
    if request_views.present:
        assigned = request_views.value
    elif step_request.requests_by_replica:
        by_replica = dict(step_request.requests_by_replica)
        assigned = by_replica.get(replica, ())
    elif step_request.requests:
        assigned = step_request.requests
    else:
        return EMPTY_SLOT
    return Slot.of(tuple(view for view in assigned if not view.padding and view.logical_q_len > 0))


def resolve_step_request_views(
    step_request: StepRequest,
    *,
    replica: int = 0,
    request_views: Slot[Sequence[RequestView]] = EMPTY_SLOT,
) -> tuple[RequestView, ...]:
    """Resolve rank-local active ``RequestView`` objects for ``replica``.

    Tuple ``StepRequest.sequences`` encodes per-replica sequence counts (never
    per-sequence token lengths), each carrying ``step_request.tokens`` query
    tokens and ``step_request.context`` prior context tokens.
    """
    explicit = _explicit_step_views(step_request, replica=replica, request_views=request_views)
    if explicit.present:
        return explicit.value
    raw_seqs = step_request.sequences
    if isinstance(raw_seqs, tuple):
        seq_count = max(0, raw_seqs[replica]) if 0 <= replica < len(raw_seqs) else 0
    else:
        seq_count = max(0, raw_seqs)
    q_tok = max(0, int(step_request.tokens))
    ctx_tok = max(0, int(step_request.context))
    if seq_count <= 0 or q_tok <= 0:
        return ()
    return tuple(
        RequestView.create(
            request_id=f"r{int(replica)}:s{idx}",
            q_len=q_tok,
            context=ctx_tok,
            samples=(step_request.phase == "decode"),
            phase=step_request.phase,
        )
        for idx in range(seq_count)
    )


def _step_sequence_lengths(
    step_request: StepRequest,
    region_ops: Sequence[OpSpec],
    *,
    request_views: Slot[Sequence[RequestView]] = EMPTY_SLOT,
    replica: int = 0,
) -> tuple[int, ...]:
    """Resolve active per-sequence query lengths strictly from rank-local ``RequestView``s."""
    del region_ops
    views = resolve_step_request_views(step_request, replica=replica, request_views=request_views)
    return tuple(int(view.logical_q_len) for view in views)


def _step_visible_kv_length(
    step_request: StepRequest,
    *,
    request_views: Slot[Sequence[RequestView]] = EMPTY_SLOT,
    replica: int = 0,
) -> int:
    """Resolve visible KV length per query strictly from active ``RequestView.kv_len``."""
    views = resolve_step_request_views(step_request, replica=replica, request_views=request_views)
    return max((int(view.kv_len) for view in views), default=0)


def _find_region_cache_abi(
    region: SemanticRegion,
    quant_plan: RuntimeQuantPlan,
    *,
    slot_kinds: frozenset[str],
    plan_bucket: Sequence[CacheStateABI],
) -> LookupResult[CacheStateABI]:
    """Resolve the authoritative ``CacheStateABI`` via ``region.state_slots`` or ``RuntimeQuantPlan``."""
    for slot in region.state_slots:
        if slot.kind in slot_kinds:
            found = quant_plan.cache_abi_for(slot.cache_producer_key)
            if found.found:
                return found
    for abi in plan_bucket:
        if abi.scope == region.scope and abi.native_layer == region.layer:
            return LookupResult.hit(abi)
    return LookupResult.miss()


def _resolve_mla_prolog_quant_mode(
    kv_abi: LookupResult[CacheStateABI],
    region_ops: Sequence[OpSpec],
) -> QkvQuantMode:
    """Derive ``QkvQuantMode`` strictly from ``CacheStateABI`` planes and ``OpSpec.precision_abi``."""
    cache_dtype = ""
    if kv_abi.found and kv_abi.value.planes:
        planes = kv_abi.value.planes
        payload_plane = next((p for p in planes if p.plane_kind == "payload"), planes[0])
        cache_dtype = payload_plane.dtype.strip().lower()
    query_dtype = ""
    for op in region_ops:
        if op.precision_abi.present and op.precision_abi.value.input_dtype:
            query_dtype = op.precision_abi.value.input_dtype.strip().lower()
            break
        if op.dtype:
            query_dtype = op.dtype.strip().lower()
            break
    if "hif" in query_dtype:
        return QkvQuantMode.HiF8
    if "fp8" in cache_dtype:
        return QkvQuantMode.FP8
    if "fp8" in query_dtype:
        return QkvQuantMode.FP8_TENSOR
    return QkvQuantMode.A16C16


def build_mla_prolog_problem_from_region(
    region: SemanticRegion,
    layer_geometry: ResolvedLayerGeometry,
    quant_plan: RuntimeQuantPlan,
    step_request: StepRequest,
    ops_by_id: Mapping[str, OpSpec],
    *,
    request_views: Slot[Sequence[RequestView]] = EMPTY_SLOT,
    replica: int = 0,
) -> LookupResult[MlaPrologProblem]:
    """Build ``MlaPrologProblem`` strictly from typed region, layer geometry, quant plan, and step."""
    region_ops = _validate_region_builder_inputs(region, layer_geometry, quant_plan, step_request, ops_by_id)
    if not region_ops or region.kind != "latent_attention":
        return LookupResult.miss()
    tokens = sum(_step_sequence_lengths(step_request, region_ops, request_views=request_views, replica=replica))
    dim = layer_geometry.hidden_size
    q_lora = layer_geometry.q_lora_rank
    latent = layer_geometry.kv_lora_rank
    q_nope = layer_geometry.qk_nope_head_dim
    rope = layer_geometry.qk_rope_head_dim
    heads = layer_geometry.local_q_heads
    if (
        tokens < 1
        or not (MLA_DIM_MIN <= dim <= MLA_DIM_MAX and dim % MLA_DIM_ALIGN == 0)
        or q_lora not in MLA_Q_LORA_WIDTHS
        or latent != MLA_KV_LORA_DIM
        or not (1 <= heads <= MLA_MAX_HEADS)
        or (q_nope, rope) not in MLA_NOPE_ROPE_PAIRS
    ):
        return LookupResult.miss()
    kv_abi = _find_region_cache_abi(
        region, quant_plan, slot_kinds=_MLA_STATE_SLOT_KINDS, plan_bucket=quant_plan.kv_cache_abi,
    )
    page_size = MLA_CACHE_PAGE_SIZE
    if kv_abi.found:
        raw_page = kv_abi.value.kv_block_size
        if MLA_PAGE_SIZE_MIN <= raw_page <= MLA_PAGE_SIZE_MAX and raw_page % MLA_PAGE_SIZE_ALIGN == 0:
            page_size = raw_page
    return LookupResult.hit(MlaPrologProblem(
        tokens=tokens,
        dim=dim,
        q_lora=q_lora,
        kvr=latent + rope,
        heads=heads,
        q_nope=q_nope,
        rope=rope,
        mode=_resolve_mla_prolog_quant_mode(kv_abi, region_ops),
        weight_format="nz",
        return_qr=rope > 0,
        cache_layout="PA_BSND",
        cache_page_size=page_size,
    ))


def build_qsli_problem_from_region(
    region: SemanticRegion,
    layer_geometry: ResolvedLayerGeometry,
    quant_plan: RuntimeQuantPlan,
    step_request: StepRequest,
    ops_by_id: Mapping[str, OpSpec],
    *,
    request_views: Slot[Sequence[RequestView]] = EMPTY_SLOT,
    replica: int = 0,
) -> LookupResult[QsliProblem]:
    """Build ``QsliProblem`` strictly from typed region, layer geometry, quant plan, and step."""
    region_ops = _validate_region_builder_inputs(region, layer_geometry, quant_plan, step_request, ops_by_id)
    if not region_ops or region.kind not in _ATTENTION_REGION_KINDS:
        return LookupResult.miss()
    topk = layer_geometry.index_topk
    if layer_geometry.index_n_heads < 1 or not (1 <= topk <= QSLI_MAX_TOPK):
        return LookupResult.miss()
    query_rows = sum(_step_sequence_lengths(step_request, region_ops, request_views=request_views, replica=replica))
    candidates = _step_visible_kv_length(step_request, request_views=request_views, replica=replica)
    if query_rows < 1 or candidates < 1:
        return LookupResult.miss()
    idx_abi = _find_region_cache_abi(
        region, quant_plan, slot_kinds=_INDEX_STATE_SLOT_KINDS, plan_bucket=quant_plan.index_cache_abi,
    )
    raw_blk = (idx_abi.value.kernel_block_size or idx_abi.value.kv_block_size) if idx_abi.found else QSLI_CANDIDATE_BLOCK_SIZE
    pa_blk = (
        max(QSLI_CANDIDATE_BLOCK_SIZE, ceil_div(raw_blk, QSLI_CANDIDATE_BLOCK_SIZE) * QSLI_CANDIDATE_BLOCK_SIZE)
        if raw_blk > 0
        else QSLI_CANDIDATE_BLOCK_SIZE
    )
    return LookupResult.hit(QsliProblem(
        query_rows=query_rows,
        candidates=candidates,
        topk=topk,
        split_parts=1,
        pa_block_size=pa_blk,
    ))


def build_mqsmla_problem_from_region(
    region: SemanticRegion,
    layer_geometry: ResolvedLayerGeometry,
    quant_plan: RuntimeQuantPlan,
    step_request: StepRequest,
    ops_by_id: Mapping[str, OpSpec],
    *,
    request_views: Slot[Sequence[RequestView]] = EMPTY_SLOT,
    replica: int = 0,
) -> LookupResult[MixedQuantSparseMlaProblem]:
    """Build ``MixedQuantSparseMlaProblem`` strictly from typed region, geometry, quant plan, and step."""
    region_ops = _validate_region_builder_inputs(region, layer_geometry, quant_plan, step_request, ops_by_id)
    if not region_ops or region.kind != "latent_attention":
        return LookupResult.miss()
    heads = layer_geometry.local_q_heads
    head_dim = layer_geometry.kv_lora_rank
    if not (1 <= heads <= MQSMLA_HEADS) or head_dim != MQSMLA_HEAD_DIM:
        return LookupResult.miss()
    queries = sum(_step_sequence_lengths(step_request, region_ops, request_views=request_views, replica=replica))
    visible_kv = _step_visible_kv_length(step_request, request_views=request_views, replica=replica)
    if queries < 1 or visible_kv < 1:
        return LookupResult.miss()
    kv_abi = _find_region_cache_abi(
        region, quant_plan, slot_kinds=_MLA_STATE_SLOT_KINDS, plan_bucket=quant_plan.kv_cache_abi,
    )
    topk = layer_geometry.index_topk
    if topk > 0:
        n_ori = min(topk, visible_kv)
        comp_ratio = kv_abi.value.compression_ratio if kv_abi.found else 1
        n_cmp = (visible_kv - n_ori) // comp_ratio if (comp_ratio > 1 and visible_kv > n_ori) else 0
    else:
        n_ori = visible_kv
        n_cmp = 0
    if n_ori <= 0 and n_cmp <= 0:
        return LookupResult.miss()
    page_size = kv_abi.value.kv_block_size if (kv_abi.found and kv_abi.value.kv_block_size > 0) else MQSMLA_KV_TILE
    return LookupResult.hit(MixedQuantSparseMlaProblem(
        n_ori=n_ori,
        n_cmp=n_cmp,
        queries=queries,
        heads=heads,
        kv_heads=MQSMLA_KV_HEADS,
        head_dim=head_dim,
        split_parts=1,
        page_size=page_size,
    ))


def build_flash_kda_problem_from_region(
    region: SemanticRegion,
    layer_geometry: ResolvedLayerGeometry,
    quant_plan: RuntimeQuantPlan,
    step_request: StepRequest,
    ops_by_id: Mapping[str, OpSpec],
    *,
    request_views: Slot[Sequence[RequestView]] = EMPTY_SLOT,
    replica: int = 0,
) -> LookupResult[FlashKdaProblem]:
    """Build ``FlashKdaProblem`` strictly from typed region, layer geometry, quant plan, and step."""
    region_ops = _validate_region_builder_inputs(region, layer_geometry, quant_plan, step_request, ops_by_id)
    if not region_ops or region.kind != "linear_attention":
        return LookupResult.miss()
    if (
        layer_geometry.linear_key_head_dim != KDA_HEAD_DIM
        or layer_geometry.linear_value_head_dim != KDA_HEAD_DIM
        or layer_geometry.linear_num_value_heads < 1
        or layer_geometry.linear_num_key_heads < 1
    ):
        return LookupResult.miss()
    local_vh = max(1, layer_geometry.linear_num_value_heads // layer_geometry.tp)
    local_kh = max(1, layer_geometry.linear_num_key_heads // layer_geometry.tp)
    if not (1 <= local_vh <= KDA_MAX_VALUE_HEADS) or local_vh % local_kh != 0:
        return LookupResult.miss()
    lengths = _step_sequence_lengths(step_request, region_ops, request_views=request_views, replica=replica)
    if not lengths:
        return LookupResult.miss()
    rec_abi = _find_region_cache_abi(
        region, quant_plan, slot_kinds=_LINEAR_STATE_SLOT_KINDS, plan_bucket=quant_plan.recurrent_state_abi,
    )
    return LookupResult.hit(FlashKdaProblem(
        lengths=lengths,
        value_heads=local_vh,
        query_heads=local_kh,
        has_initial_state=step_request.context > 0 or rec_abi.found,
    ))


def build_mega_recurrent_kda_problem_from_region(
    region: SemanticRegion,
    layer_geometry: ResolvedLayerGeometry,
    quant_plan: RuntimeQuantPlan,
    step_request: StepRequest,
    ops_by_id: Mapping[str, OpSpec],
    *,
    request_views: Slot[Sequence[RequestView]] = EMPTY_SLOT,
    replica: int = 0,
) -> LookupResult[MegaRecurrentKdaProblem]:
    """Build ``MegaRecurrentKdaProblem`` strictly from typed region, geometry, quant plan, and step."""
    region_ops = _validate_region_builder_inputs(region, layer_geometry, quant_plan, step_request, ops_by_id)
    if not region_ops or region.kind != "linear_attention":
        return LookupResult.miss()
    if (
        layer_geometry.linear_key_head_dim != KDA_HEAD_DIM
        or layer_geometry.linear_value_head_dim != KDA_HEAD_DIM
        or layer_geometry.tp not in MEGA_TP_DEGREES
        or layer_geometry.linear_num_value_heads != MEGA_MODEL_HEADS
        or layer_geometry.hidden_size != MEGA_HIDDEN_SIZE
    ):
        return LookupResult.miss()
    lengths = _step_sequence_lengths(step_request, region_ops, request_views=request_views, replica=replica)
    if not lengths or len(set(lengths)) != 1:
        return LookupResult.miss()
    seq_len = lengths[0]
    if seq_len not in MEGA_SEQUENCE_LENGTHS:
        return LookupResult.miss()
    batch_per_tp = max(1, len(lengths) // layer_geometry.tp)
    if not (1 <= batch_per_tp <= MEGA_MODEL_BATCH_LIMIT):
        return LookupResult.miss()
    slot_depth = max((int(s.rollback_depth) for s in region.state_slots if s.kind == "recover_ssm_ring"), default=0)
    rec_abi = _find_region_cache_abi(
        region, quant_plan, slot_kinds=_LINEAR_STATE_SLOT_KINDS, plan_bucket=quant_plan.recurrent_state_abi,
    )
    abi_depth = int(rec_abi.value.rollback_slots) if rec_abi.found else 0
    depth = max(slot_depth, abi_depth)
    if depth > 0 and depth < seq_len:
        return LookupResult.miss()
    replay_cap = Slot.of(depth) if depth > 0 else EMPTY_SLOT
    return LookupResult.hit(MegaRecurrentKdaProblem(
        batch=batch_per_tp,
        tp=layer_geometry.tp,
        sequence=seq_len,
        num_heads=layer_geometry.linear_num_value_heads,
        hidden_size=layer_geometry.hidden_size,
        replay_capacity=replay_cap,
    ))


def build_commit_recurrent_kda_problem_from_region(
    region: SemanticRegion,
    layer_geometry: ResolvedLayerGeometry,
    quant_plan: RuntimeQuantPlan,
    step_request: StepRequest,
    ops_by_id: Mapping[str, OpSpec],
    *,
    request_views: Slot[Sequence[RequestView]] = EMPTY_SLOT,
    replica: int = 0,
) -> LookupResult[CommitRecurrentKdaProblem]:
    """Build ``CommitRecurrentKdaProblem`` strictly from typed region, geometry, quant plan, and step."""
    region_ops = _validate_region_builder_inputs(region, layer_geometry, quant_plan, step_request, ops_by_id)
    if not region_ops or region.kind not in _COMMIT_KDA_REGION_KINDS:
        return LookupResult.miss()
    if (
        layer_geometry.linear_key_head_dim != KDA_HEAD_DIM
        or layer_geometry.linear_value_head_dim != KDA_HEAD_DIM
        or layer_geometry.linear_num_value_heads < 1
    ):
        return LookupResult.miss()
    slot_depth = max((int(s.rollback_depth) for s in region.state_slots if s.kind == "recover_ssm_ring"), default=0)
    rec_abi = _find_region_cache_abi(
        region, quant_plan, slot_kinds=_LINEAR_STATE_SLOT_KINDS, plan_bucket=quant_plan.recurrent_state_abi,
    )
    abi_depth = int(rec_abi.value.rollback_slots) if rec_abi.found else 0
    rollback_depth = max(slot_depth, abi_depth)
    if rollback_depth < 1:
        return LookupResult.miss()
    views = tuple(
        view for view in resolve_step_request_views(step_request, replica=replica, request_views=request_views)
        if view.phase == "decode" and view.logical_q_len > 1
    )
    if not views:
        return LookupResult.miss()
    if any(int(view.logical_q_len) > rollback_depth for view in views):
        return LookupResult.miss()
    accepted = tuple(commit_tokens_for_view(view) for view in views)
    if any(count > rollback_depth for count in accepted):
        return LookupResult.miss()
    local_vh = max(1, layer_geometry.linear_num_value_heads // layer_geometry.tp)
    return LookupResult.hit(CommitRecurrentKdaProblem(
        accepted=accepted,
        heads=local_vh,
        replay_capacity=Slot.of(rollback_depth),
    ))


def flash_kda_lane_tasks(
    p: FlashKdaProblem, spec: DslKernelSpec, *, datapath: Slot[DatapathCapabilitySpec] = EMPTY_SLOT,
) -> Iterator[tuple[tuple[int, int, int, int, int], ...]]:
    chunks = tuple(ceil_div(length, KDA_CHUNK) for length in p.lengths)
    if spec.template_variant == "persistent":
        loads = [0] * spec.aic_budget
        for _, batch in sorted((-count, index) for index, count in enumerate(chunks)):
            for head in range(p.value_heads):
                owner = min(range(len(loads)), key=loads.__getitem__)
                loads[owner] += chunks[batch]
                yield tuple((batch, head, chunk, owner, 0) for chunk in range(chunks[batch]))
        return
    _, group = flash_kda_schedule(p, spec.aic_budget, datapath=datapath)
    consumed = [0] * len(chunks)
    for first, batch_counts in flash_kda_rounds(chunks, p.value_heads, p.workspace_slots, group):
        tasks: list[tuple[int, int, int, int, int]] = []
        for batch, count in enumerate(batch_counts, first):
            for head in range(p.value_heads):
                owner = (batch * p.value_heads + head) % spec.aic_budget
                for chunk in range(consumed[batch], consumed[batch] + count):
                    tasks.append((batch, head, chunk, owner, len(tasks)))
            consumed[batch] += count
        yield tuple(tasks)


def flash_kda_schedule(
    problem: FlashKdaProblem, core_count: int, *, datapath: Slot[DatapathCapabilitySpec] = EMPTY_SLOT,
) -> tuple[Literal["persistent", "staged"], int]:
    p = problem
    return resolve_flash_kda_route(
        p.lengths, p.value_heads, core_count, requested_template=p.requested_template,
        device_name=p.device_name, route_coefficients=p.route_coefficients, layout_kind=p.layout_kind,
        workspace_slots=p.workspace_slots, max_chunk_group=p.max_chunk_group, metadata_word_capacity=p.metadata_word_capacity,
        has_cu=p.has_cu, calibration_enabled=p.calibration_enabled, enable_grad=p.enable_grad, query_heads=Slot.of(p.query_heads),
        datapath=datapath,
    )


def _select_flash_route_parameters(
    *, datapath: Slot[DatapathCapabilitySpec], route_profile: Slot[str], device_name: str,
) -> tuple[int, ...]:
    if route_profile.present:
        name = route_profile.value
        if name not in _FLASH_ROUTE_PROFILES:
            raise ModelingError(f"flash_kda_route_profile_unknown:{name}")
        return _FLASH_ROUTE_PROFILES[name]
    if datapath.present:
        supply = datapath.value
        if supply.arch_id not in DIRECT_MATRIX_ARCH_IDS:
            raise unmodeled(FLASH_KDA, "flash_kda_requires_arch35")
        hbm_read = supply.hbm_read_bytes_per_s
        if hbm_read.present and 0.0 < hbm_read.value < _HIGH_BW_HBM_THRESHOLD_BPS:
            return _ARCH35_BASE_ROUTE_PARAMETERS
        return _ARCH35_HIGH_BW_ROUTE_PARAMETERS
    if device_name:
        tok = device_name.strip().lower()
        if tok in _ARCH35_BASE_SKU_TAGS:
            return _ARCH35_BASE_ROUTE_PARAMETERS
        if tok in _ARCH35_HIGH_BW_SKU_TAGS:
            return _ARCH35_HIGH_BW_ROUTE_PARAMETERS
        return _ARCH35_BASE_ROUTE_PARAMETERS
    return _ARCH35_HIGH_BW_ROUTE_PARAMETERS


def resolve_flash_kda_route(
    lengths: Sequence[int], value_heads: int, core_count: int, *,
    requested_template: str = "auto", device_name: str = "", route_coefficients: Sequence[int] = (),
    layout_kind: int = 0, workspace_slots: int = KDA_DEFAULT_WORKSPACE_SLOTS, max_chunk_group: Slot[int] = EMPTY_SLOT,
    metadata_word_capacity: Slot[int] = EMPTY_SLOT, has_cu: bool = False, calibration_enabled: bool = True,
    enable_grad: bool = False, query_heads: Slot[int] = EMPTY_SLOT,
    datapath: Slot[DatapathCapabilitySpec] = EMPTY_SLOT, route_profile: Slot[str] = EMPTY_SLOT,
) -> tuple[Literal["persistent", "staged"], int]:
    """Replay the pinned launcher and host route comparison in integer units."""
    if (
        not lengths or min(lengths) < 1 or not 1 <= value_heads <= KDA_MAX_VALUE_HEADS
        or not 1 <= core_count <= KDA_AIC_CORE_LIMIT or layout_kind not in {0, 1}
        or workspace_slots < value_heads
    ):
        raise ModelingError("flash_kda_workspace_or_layout_invalid")
    q_heads = query_heads.value_or(value_heads)
    if q_heads < 1 or q_heads > value_heads or value_heads % q_heads != 0:
        raise ModelingError("flash_kda_workspace_or_layout_invalid")
    if max_chunk_group.present:
        group_limit = max_chunk_group.value
    else:
        short_training = (
            enable_grad and layout_kind == 0 and not has_cu and len(lengths) == 1
            and q_heads == value_heads == core_count == KDA_AIC_CORE_LIMIT
            and lengths[0] >= KDA_SHORT_TRAIN_MIN_LENGTH and lengths[0] % KDA_CHUNK == 0
        )
        group_limit = KDA_SHORT_TRAIN_GROUP if short_training else KDA_MAX_CHUNK_GROUP
    if not 1 <= group_limit <= KDA_MAX_CHUNK_GROUP:
        raise ModelingError("flash_kda_workspace_or_layout_invalid")
    if requested_template == "persistent":
        return "persistent", group_limit
    if requested_template == "staged":
        return "staged", group_limit
    if requested_template != "auto":
        raise ModelingError("flash_kda_requested_template_invalid")
    if not calibration_enabled:
        return "staged", group_limit
    chunks = tuple(ceil_div(length, KDA_CHUNK) for length in lengths)
    if (
        layout_kind == 1 and core_count == KDA_AIC_CORE_LIMIT
        and len(chunks) == 1 and value_heads > KDA_AIC_CORE_LIMIT
        and chunks[0] in KDA_CALIBRATED_CHUNK_RANGE
    ):
        group_limit = min(group_limit, KDA_CALIBRATED_GROUP_LIMIT)
    if has_cu and len(chunks) > 1 and max(chunks) <= 2:
        return "persistent", group_limit
    params = tuple(route_coefficients) if route_coefficients else _select_flash_route_parameters(
        datapath=datapath, route_profile=route_profile, device_name=device_name,
    )
    start = layout_kind * _ROUTE_PARAMS_STRIDE
    if len(params) == _ROUTE_PARAMS_STRIDE and layout_kind == 0:
        selected_coeffs = params
    elif len(params) >= start + _ROUTE_PARAMS_STRIDE:
        selected_coeffs = params[start:start + _ROUTE_PARAMS_STRIDE]
    else:
        raise ModelingError("flash_kda_route_coefficients_invalid")
    route = _flash_route(
        lengths, chunks, value_heads, q_heads, core_count, workspace_slots,
        group_limit, metadata_word_capacity, selected_coeffs,
    )
    return route, group_limit


def _flash_route(
    lengths: Sequence[int], chunks: tuple[int, ...], heads: int, q_heads: int, cores: int, slots: int,
    max_group: int, metadata_capacity: Slot[int], coefficients: tuple[int, ...],
) -> Literal["persistent", "staged"]:
    if len(coefficients) != _ROUTE_PARAMS_STRIDE:
        raise ModelingError("flash_kda_route_coefficients_invalid")
    (s0, s_parallel, s_peak, s_round, s_query, s_compute, s_mem, p0, p_peak, p_heads,
     p_query, p_compute, p_mem, schema, margin, _) = coefficients
    if schema not in _ROUTE_SCHEMAS or not 0 <= margin < PARTS_PER_MILLION or min(coefficients[:_ROUTE_SCHEMA]) < 0:
        raise ModelingError("flash_kda_route_coefficients_invalid")
    cyc, lpt, core_rows = [0] * cores, [0] * cores, [0] * cores
    head_count = heads * len(chunks)
    min_metadata = KDA_HEADER_WORDS + KDA_AIC_CORE_LIMIT + KDA_CHUNK_TASK_WORDS * head_count + len(chunks)
    if metadata_capacity.present and min_metadata > metadata_capacity.value:
        return "staged"
    query_rows, total_rows = q_heads * sum(lengths), heads * sum(lengths)
    parallel = ceil_div(heads * sum(chunks), cores)
    if max(query_rows, total_rows) > _INT64_MAX or parallel > _MAX_SCALED_QUANTITY:
        raise ModelingError("flash_kda_route_cost_overflow")
    for batch, count in enumerate(chunks):
        for head in range(heads):
            cyc[(batch * heads + head) % cores] += count
    for _, batch in sorted((-count, index) for index, count in enumerate(chunks)):
        for _ in range(heads):
            owner = min(range(cores), key=lpt.__getitem__)
            lpt[owner] += chunks[batch]
            core_rows[owner] += lengths[batch]
    staged_peak, persistent_peak = max(cyc), max(lpt)
    rounds = sum(1 for _ in flash_kda_rounds(chunks, heads, slots, max_group))
    if max(parallel, staged_peak, persistent_peak, rounds, head_count) > _MAX_SCALED_QUANTITY:
        raise ModelingError("flash_kda_route_cost_overflow")
    staged = (
        (s0 + s_parallel * parallel + s_peak * staged_peak + s_round * rounds) * ROUTE_COST_SCALE
        + s_query * query_rows + max(s_compute * parallel * ROUTE_COST_SCALE, s_mem * total_rows)
    )
    persistent = (p0 + p_peak * persistent_peak + p_heads * head_count) * ROUTE_COST_SCALE + p_query * query_rows
    previous = 0
    for rows in sorted(set(core_rows) - {0}):
        active = sum(length > previous for length in core_rows)
        mem = p_mem * active
        if mem > _INT64_MAX:
            raise ModelingError("flash_kda_route_cost_overflow")
        persistent += max(p_compute, mem) * (rows - previous)
        previous = rows
    if max(persistent, staged) > _INT64_MAX:
        raise ModelingError("flash_kda_route_cost_overflow")
    required_gain = staged * margin // PARTS_PER_MILLION
    return "persistent" if persistent < staged - required_gain else "staged"


class _FlashKdaLimits(TypedDict, total=False):
    value_heads: int
    query_heads: int
    workspace_slots: int
    max_chunk_group: Slot[int]
    layout_kind: int
    has_cu: bool
    calibration_enabled: bool
    metadata_word_capacity: Slot[int]
    metadata_ms: float
    eager_d2h_bytes: int
    eager_d2h_ms: float
    save_matrices: bool
    save_kernel_caches: bool
    save_chunk_states: bool
    device_name: str
    has_initial_state: bool
    return_final_state: bool
    enable_grad: bool


def select_flash_kda_template(
    lengths: Sequence[int], core_count: int, requested_template: str = "auto",
    cost_coefficients: Sequence[int] = (), **limits: Unpack[_FlashKdaLimits],
) -> Literal["persistent", "staged"]:
    problem = FlashKdaProblem(
        tuple(lengths), requested_template=requested_template, route_coefficients=tuple(cost_coefficients), **limits,
    )
    return flash_kda_schedule(problem, core_count)[0]


def commit_aic_quota(available: int) -> int:
    choices = tuple(quota for quota in COMMIT_CORE_QUOTAS if quota <= available)
    if not choices:
        raise ModelingError("commit_kda_minimum_aic_quota_unavailable")
    return choices[-1]


def _aligned(value: int, boundary: int) -> int:
    return ceil_div(value, boundary) * boundary


def mla_workspaces(p: MlaPrologProblem, aic: int) -> tuple[dict[str, int], int, int, bool]:
    """Replay launcher scratch shapes, alignment and alias groups."""
    mode = p.quant_mode
    profile = next((size for size, lo, hi in MLA_TOKEN_PROFILES if lo <= p.tokens <= hi), 0)
    rows = profile or _aligned(p.tokens, MLA_K_TILE)
    qp = p.heads * (p.q_nope + p.rope)
    padded_qa, padded_kva, padded_qp = (_aligned(width, MLA_COLUMN_TILE) for width in (p.q_lora, p.kvr, qp))
    quantized = mode in MLA_QUANTIZED_QUERY
    scratch_rows = rows
    if rows > MLA_SCRATCH_TOKEN_CAP:
        per_row = BF16_BYTES * (max(padded_qa, padded_qp) + padded_kva + p.q_lora + p.dim)
        if quantized:
            per_row += FP32_BYTES * p.heads * p.kvr
        scratch_rows = MLA_SCRATCH_TOKEN_CAP
        while scratch_rows > MLA_K_TILE and scratch_rows * per_row > MLA_SCRATCH_TARGET_BYTES:
            scratch_rows //= 2
    recompute = (mode == QkvQuantMode.HiF8 and rows > scratch_rows
                 and rows * p.heads * p.kvr * FP32_BYTES > MLA_SCRATCH_TARGET_BYTES
                 and (p.return_qr or p.q_lora * BF16_BYTES < p.heads * p.kvr * FP32_BYTES))
    partials = (
        p.weight_format == "nd" and 0 < profile <= MLA_SMALL_PARTIAL_MAX_ROWS
        or p.weight_format == "nz" and mode == QkvQuantMode.A16C16
        and MLA_SMALL_PARTIAL_MAX_ROWS < p.tokens <= MLA_GLOBAL_FRONT_MAX_ROWS and p.q_lora == MLA_NZ_PARTIAL_Q_LORA
    )
    specs = {
        "ws_qa": scratch_rows * padded_qa * (MLA_QA_PARTIALS * FP32_BYTES if partials else BF16_BYTES),
        "ws_kva": scratch_rows * padded_kva * BF16_BYTES,
        "ws_q_proj": scratch_rows * padded_qp * BF16_BYTES,
        "ws_qb_aux": (0 if p.return_qr else rows if recompute else scratch_rows) * p.q_lora * BF16_BYTES,
    }
    if quantized:
        q_rows = rows if mode == QkvQuantMode.HiF8 and not recompute else scratch_rows
        specs["ws_q_fp"] = q_rows * p.heads * p.kvr * FP32_BYTES
    if mode == QkvQuantMode.HiF8:
        specs["ws_amax"] = _aligned(aic, MLA_AMAX_LANES) * FP32_BYTES
    if rows != p.tokens:
        specs["ws_x_pad"] = scratch_rows * p.dim * BF16_BYTES
    groups = [max(specs["ws_qa"], specs["ws_q_proj"]), specs["ws_qb_aux"], specs.get("ws_x_pad", 0),
              specs.get("ws_amax", 0)]
    if mode == QkvQuantMode.FP8_TENSOR or recompute:
        groups.append(max(specs["ws_kva"], specs["ws_q_fp"]))
    else:
        groups.extend((specs["ws_kva"], specs.get("ws_q_fp", 0)))
    return specs, sum(_aligned(size, MLA_SCRATCH_ALIGNMENT) for size in groups), scratch_rows, recompute


def mla_projection_widths(p: MlaPrologProblem, aic: int, rows: Slot[int] = EMPTY_SLOT) -> tuple[int, int, int, bool, bool, int]:
    """Resolve native MLA prolog projection tile widths and WKB grouping by format and token profile."""
    mode = p.quant_mode
    nz_active = p.weight_format == "nz"
    bf16_cache = mode == QkvQuantMode.A16C16
    profile = next((size for size, lo, hi in MLA_TOKEN_PROFILES if lo <= p.tokens <= hi), 0)
    bm = MLA_K_TILE if profile == 0 else profile
    head_dim = p.q_nope + p.rope
    qp = p.heads * head_dim
    global_front = (
        nz_active and bf16_cache and MLA_SMALL_PARTIAL_MAX_ROWS < p.tokens <= MLA_GLOBAL_FRONT_MAX_ROWS
        and p.q_lora == MLA_NZ_PARTIAL_Q_LORA
    )
    if global_front:
        wqa_w = MLA_GLOBAL_FRONT_1536_WIDTH
    elif nz_active:
        if 0 < profile <= MLA_SMALL_PARTIAL_MAX_ROWS:
            if p.q_lora == MLA_NZ_PARTIAL_Q_LORA:
                wqa_w = MLA_FRONT_PARTIAL_1536_WIDTH
            elif p.q_lora in MLA_SMALL_NZ_Q_LORA_WIDTHS:
                wqa_w = MLA_FRONT_SMALL_NZ_WIDTH
            else:
                wqa_w = MLA_FRONT_MEDIUM_NZ_WIDTH
        else:
            wqa_w = MLA_K_TILE if profile == 0 else MLA_FRONT_MEDIUM_NZ_WIDTH
    else:
        wqa_w = MLA_COLUMN_TILE
    if nz_active and (bm <= MLA_SMALL_PARTIAL_MAX_ROWS
                      or (MLA_SMALL_PARTIAL_MAX_ROWS < bm <= MLA_GLOBAL_FRONT_MAX_ROWS and bf16_cache)):
        wkva_w = MLA_FRONT_SMALL_NZ_WIDTH
    else:
        wkva_w = MLA_FRONT_MEDIUM_NZ_WIDTH
    qb_grouped = (
        nz_active and bm <= MLA_QB_GROUP_MAX_BM and bf16_cache
        and p.q_lora in MLA_QB_GROUP_Q_LORA_WIDTHS and p.heads >= MLA_QB_GROUP_MIN_HEADS
    )
    if not nz_active:
        wqb_w = MLA_COLUMN_TILE
    elif qb_grouped:
        wqb_w = (MLA_QB_GROUP_BM16_HEADS if bm == MLA_QB_GROUP_MAX_BM else MLA_QB_GROUP_HEADS) * head_dim
    else:
        candidates = chain(MLA_QB_WIDE_WIDTHS, MLA_QB_NZ_WIDTHS) if (
            bf16_cache and p.heads >= MLA_WKB_STREAM_MIN_HEADS
        ) else iter(MLA_QB_NZ_WIDTHS)
        wqb_w = next((w for w in candidates if qp % w == 0), MLA_COLUMN_TILE)
        if bf16_cache and 0 < profile <= MLA_SMALL_PARTIAL_MAX_ROWS and wqb_w > MLA_K_TILE and qp % MLA_K_TILE == 0 and qp // wqb_w < aic:
            wqb_w = MLA_K_TILE
    allow_grouped = nz_active and mode != QkvQuantMode.FP8_TENSOR
    m_tiles = ceil_div(rows.value_or(p.tokens), bm)
    if MLA_SMALL_PARTIAL_MAX_ROWS < bm <= MLA_GLOBAL_FRONT_MAX_ROWS and allow_grouped:
        wkb_grouped = p.heads >= MLA_WKB_STREAM_MIN_HEADS
    elif bm <= MLA_SMALL_PARTIAL_MAX_ROWS and allow_grouped:
        wkb_grouped = m_tiles * p.heads >= 2 * aic
    else:
        wkb_grouped = False
    return wqa_w, wkva_w, wqb_w, qb_grouped, wkb_grouped, bm


def _buf(name: str, pool: str, size: int, slots: int = 1, *, start: int = 0, end: int = 1, scale: int = 0) -> LiveBufferSpec:
    return LiveBufferSpec(name, pool, size, start, end, owner_kind="aiv" if pool == "ub" else "aic",
                          scale_bytes=scale, slots=slots)


_DslDescription = tuple[
    str, tuple[int, int, int], tuple[LiveBufferSpec, ...], int,
    tuple[tuple[str, str, str], ...], tuple[tuple[str, str], ...], int,
]


def _flash(
    p: FlashKdaProblem, aic: int, datapath: DatapathCapabilitySpec, variant: Slot[str],
) -> _DslDescription:
    automatic, _ = flash_kda_schedule(p, aic, datapath=Slot.of(datapath))
    route = variant.value_or(automatic) or automatic
    if route not in {"persistent", "staged"}:
        raise ModelingError("flash_kda_variant_invalid")
    sizes: tuple[LiveBufferSpec, ...] = (
        _buf("wy_inverse", "l1", KDA_CHUNK**2 * BF16_BYTES, KDA_INVERSE_BUFFERS),
        _buf("q_l0", "l0a", KDA_CHUNK * KDA_HEAD_DIM * BF16_BYTES, 2),
        _buf("k_l0", "l0b", KDA_CHUNK * KDA_HEAD_DIM * BF16_BYTES, 2),
        _buf("score_l0", "l0c", KDA_CHUNK**2 * FP32_BYTES, 2),
        _buf("state_delta", "ub", KDA_HEAD_DIM * KDA_STATE_HALF * FP32_BYTES),
    )
    workspace = p.workspace_slots * KDA_HEAD_DIM * (KDA_CHUNK * BF16_BYTES + FP32_BYTES)
    workspace += aic * 2 * 2 * KDA_CHUNK * FP32_BYTES
    policy_names: list[str] = []
    if p.save_matrices:
        policy_names.extend(("Akk", "Aqk"))
    if p.save_kernel_caches:
        policy_names.extend(("qg", "g_cumsum"))
    if route == "staged" or p.save_chunk_states:
        policy_names.append("h")
    if route == "persistent":
        sizes += (_buf("state_fp32", "ub", KDA_HEAD_DIM * KDA_STATE_HALF * FP32_BYTES),
                  _buf("state_l1", "l1", KDA_HEAD_DIM**2 * BF16_BYTES, 2))
    else:
        padded = sum(ceil_div(length, KDA_CHUNK) * KDA_CHUNK for length in p.lengths) * p.value_heads
        workspace += padded * (2 * 2 * KDA_HEAD_DIM * BF16_BYTES + KDA_CHUNK * BF16_BYTES)
        if not p.save_chunk_states:
            workspace += padded // KDA_CHUNK * KDA_HEAD_DIM**2 * FP32_BYTES
    return (route, (KDA_CHUNK, KDA_CHUNK, KDA_HEAD_DIM), sizes, workspace,
            (("score", "l0c", "ub"), ("operands", "ub", "l1")), tuple((name, "disable") for name in policy_names),
            sum(ceil_div(n, KDA_CHUNK) for n in p.lengths) * p.value_heads)


def _mega(p: MegaRecurrentKdaProblem, aic: int, aiv: int) -> _DslDescription:
    if (
        p.tp not in MEGA_TP_DEGREES or p.sequence not in MEGA_SEQUENCE_LENGTHS
        or not 1 <= p.batch <= MEGA_MODEL_BATCH_LIMIT
        or p.num_heads != MEGA_MODEL_HEADS or p.hidden_size != MEGA_HIDDEN_SIZE
        or aic not in MEGA_AIC_QUOTAS or aiv < 2 * aic
    ):
        raise ModelingError("mega_kda_schedule_unsupported")
    _validate_kda_slots(p, p.batch * p.tp, p.sequence)
    heads = p.num_heads // p.tp
    rows = p.batch * p.tp * p.sequence
    workspace = mega_workspace_sizes(p)
    buffers = (
        _buf("state_ring", "ub", KDA_HEAD_DIM * KDA_STATE_HALF * FP32_BYTES, 2),
        _buf("replay", "ub", KDA_HEAD_DIM * BF16_BYTES, 2),
        _buf("a_l1", "l1", KDA_HEAD_DIM**2 * BF16_BYTES, 2),
        _buf("b_l1", "l1", KDA_HEAD_DIM**2 * BF16_BYTES, 2),
        _buf("l0a", "l0a", KDA_HEAD_DIM**2 * BF16_BYTES),
        _buf("l0b", "l0b", KDA_HEAD_DIM**2 * BF16_BYTES),
        _buf("l0c", "l0c", KDA_HEAD_DIM**2 * FP32_BYTES),
    )
    return (f"tp{p.tp}_s{p.sequence}", (p.sequence, KDA_HEAD_DIM, KDA_HEAD_DIM), buffers,
            sum(workspace.values()), (), (), rows * heads)


def mega_workspace_sizes(p: MegaRecurrentKdaProblem) -> dict[str, int]:
    if p.num_heads < 1 or p.num_heads % p.tp != 0:
        raise ModelingError("mega_kda_geometry_invalid")
    heads = p.num_heads // p.tp
    rows = p.batch * p.tp * p.sequence
    head_bytes = rows * heads * KDA_HEAD_DIM * BF16_BYTES
    return {
        **{name: head_bytes for name in ("Q", "K", "V", "decay", "output_gate")},
        "beta": rows * _aligned(heads, KDA_BETA_TILE) * BF16_BYTES,
        "fa": rows * KDA_HEAD_DIM * BF16_BYTES,
        "norm": KDA_HEAD_DIM**2 * FP32_BYTES,
    }


def _commit(p: CommitRecurrentKdaProblem, aic: int, aiv: int) -> _DslDescription:
    if p.heads < 1 or (p.accepted and min(p.accepted) < 0):
        raise ModelingError("commit_kda_problem_invalid")
    _validate_kda_slots(p, len(p.accepted), max(p.accepted, default=0))
    scheduling = commit_rows(p, aiv)
    rows = max((row[2] for lane in scheduling for row in lane), default=KDA_HEAD_DIM)
    buffers = (
        _buf("state_current", "ub", KDA_HEAD_DIM**2 * FP32_BYTES),
        _buf("state_next", "ub", KDA_HEAD_DIM**2 * FP32_BYTES),
        _buf("replay_u", "ub", KDA_HEAD_DIM * FP32_BYTES, 2),
        _buf("u_fp32", "ub", KDA_HEAD_DIM * FP32_BYTES),
        _buf("replay_k", "ub", KDA_HEAD_DIM * BF16_BYTES, 2),
        _buf("replay_decay", "ub", KDA_HEAD_DIM * FP32_BYTES, 2),
    )
    return (f"quota{aic}", (rows, KDA_HEAD_DIM, 1), buffers, 0, (), (), sum(map(len, scheduling)))


def mega_conv_stride_elems(p: MegaRecurrentKdaProblem) -> int:
    """Resolve physical per-slot element stride for Mega KDA causal_conv state."""
    if p.num_heads < 1 or p.num_heads % p.tp != 0:
        raise ModelingError("mega_kda_geometry_invalid")
    heads = p.num_heads // p.tp
    batch = p.batch * p.tp
    conv_width = KDA_CONV_STREAMS * heads * KDA_HEAD_DIM
    if p.conv_accepted and (len(p.conv_accepted) != batch or any(type(a) is not int or a < 0 for a in p.conv_accepted)):
        raise ModelingError("recurrent_kda_paged_state_geometry_invalid")
    max_hist_off = max((max(a - 1, 0) for a in p.conv_accepted), default=0)
    min_rows = max(KDA_CONV_HISTORY_KEEP + p.sequence, max_hist_off + KDA_CONV_TAPS - 1)
    min_stride = min_rows * conv_width
    if p.conv_state_stride0.present:
        stride = p.conv_state_stride0.value
        if type(stride) is not int or stride < min_stride:
            raise ModelingError("recurrent_kda_pool_stride_invalid")
        return stride
    return min_stride


def _validate_kda_slots(p: MegaRecurrentKdaProblem | CommitRecurrentKdaProblem, batch: int, required: int) -> None:
    slots = p.state_indices
    capacity = replay_pool_capacity(p.replay_capacity, required)
    if type(capacity) is not int or capacity < max(1, required) or (slots and (
        len(slots) != batch or len(set(slots)) != batch or any(type(i) is not int or i < 0 for i in slots)
    )):
        raise ModelingError("recurrent_kda_paged_state_geometry_invalid")
    if isinstance(p, CommitRecurrentKdaProblem):
        heads = p.heads
    else:
        mega_conv_stride_elems(p)
        heads = p.num_heads // p.tp
    replay_pool_strides(p, heads, capacity)


def replay_pool_strides(
    p: MegaRecurrentKdaProblem | CommitRecurrentKdaProblem, heads: int, capacity: int,
) -> tuple[int, ...]:
    dense = heads * capacity * KDA_HEAD_DIM
    checkpoint = heads * KDA_HEAD_DIM**2
    strides = (p.u_stride0, p.k_stride0, p.decay_stride0, p.checkpoint_stride0)
    widths = (dense, dense, dense, checkpoint)
    if any(stride.present and (type(stride.value) is not int or stride.value < width)
           for stride, width in zip(strides, widths, strict=True)):
        raise ModelingError("recurrent_kda_pool_stride_invalid")
    return tuple(stride.value_or(width) for stride, width in zip(strides, widths, strict=True))


def replay_pool_capacity(requested: Slot[int], required: int) -> int:
    return requested.value_or(max(KDA_REPLAY_CAPACITY, required))


def _mla(p: MlaPrologProblem, aic: int, aiv: int) -> _DslDescription:
    if (
        p.tokens < 0
        or not (MLA_DIM_MIN <= p.dim <= MLA_DIM_MAX and p.dim % MLA_DIM_ALIGN == 0)
        or p.q_lora not in MLA_Q_LORA_WIDTHS
        or not 1 <= p.heads <= MLA_MAX_HEADS
        or p.kvr - p.rope != MLA_KV_LORA_DIM
        or (p.q_nope, p.rope) not in MLA_NOPE_ROPE_PAIRS
        or not (MLA_PAGE_SIZE_MIN <= p.cache_page_size <= MLA_PAGE_SIZE_MAX
                and p.cache_page_size % MLA_PAGE_SIZE_ALIGN == 0)
        or p.weight_format not in {"nd", "nz"}
        or p.cache_layout not in {"PA_BSND", "PA_NZ"}
    ):
        raise ModelingError("mla_prolog_problem_invalid")
    if p.cache_index.present and (
        len(p.cache_index.value) != p.tokens or any(type(i) is not int for i in p.cache_index.value)
    ):
        raise ModelingError("mla_prolog_cache_index_invalid")
    mode = p.quant_mode
    if mode == QkvQuantMode.FP8 and p.cache_layout != "PA_BSND":
        raise ModelingError("mla_prolog_group_fp8_requires_pa_bsnd")
    if p.cache_layout == "PA_NZ" and p.cache_row_bytes % MLA_CACHE_NZ_LANE_BYTES:
        raise ModelingError("mla_prolog_pa_nz_cache_row_unaligned")
    variant_name = QkvQuantMode.PA_BSND.value if p.mode == QkvQuantMode.PA_BSND else mode.value
    if p.tokens == 0:
        return variant_name, (1, MLA_COLUMN_TILE, MLA_K_TILE), (), 0, (), (), 0
    _, workspace, scratch_rows, _ = mla_workspaces(p, aic)
    m = min(scratch_rows, MLA_K_TILE)
    tile = (m, MLA_COLUMN_TILE, MLA_K_TILE)
    buffers = (
        _buf("projection_a", "l1", m * MLA_K_TILE * BF16_BYTES, 2),
        _buf("projection_b", "l1", MLA_COLUMN_TILE * MLA_K_TILE * BF16_BYTES, 2),
        _buf("projection_a_l0", "l0a", m * MLA_K_TILE * BF16_BYTES),
        _buf("projection_b_l0", "l0b", MLA_COLUMN_TILE * MLA_K_TILE * BF16_BYTES),
        _buf("projection_out", "l0c", m * MLA_COLUMN_TILE * FP32_BYTES),
        _buf("norm_rope_quant", "ub", min(m, KDA_STATE_HALF) * MLA_COLUMN_TILE * FP32_BYTES, 2),
    )
    return variant_name, tile, buffers, workspace, (), (), p.tokens


def _attn_res(p: AttnResProblem, aiv: int, datapath: DatapathCapabilitySpec) -> _DslDescription:
    if p.hidden_size != ATTN_RES_HIDDEN_SIZE or dtype_name(p.dtype) != "bf16":
        raise ModelingError("attn_res_requires_fixed_bf16_width")
    if p.tokens < 0:
        raise ModelingError("attn_res_token_count_negative")
    if p.tokens == 0:
        return "inplace", (1, p.hidden_size, 1), (), 0, (), (), 0
    budget = datapath.usable_bytes("ub") - ATTN_RES_SYSTEM_RESERVED_UB_BYTES
    if budget <= 0:
        raise ModelingError("attn_res_double_buffered_row_does_not_fit")
    _, _, rows, depth = attn_res_tiling(p.tokens, aiv, budget, p.hidden_size)
    buffers = (_buf("query_gamma_tile_and_stats", "ub", attn_res_ub_footprint(p.hidden_size, rows, depth)),)
    return "inplace", (rows, p.hidden_size, 1), buffers, 0, (), (), p.tokens


def qsli_workspace_sizes(p: QsliProblem, aic: int) -> dict[str, int]:
    staging = QSLI_MAX_CUBE_WORKERS * QSLI_STAGING_DEPTH * QSLI_TILE_N
    return {
        "staging_key": staging * QSLI_PACKED_D, "staging_scale": staging * QSLI_SCALE_ROW_BYTES,
        "key_workspace": aic * p.candidates * BF16_BYTES,
        "selected_position_workspace": aic * p.topk * INT32_BYTES,
        "partial_indices": 2 * aic * p.topk * INT32_BYTES,
        "partial_values": 2 * aic * p.topk * BF16_BYTES,
    }


QSLI_MATRIX_DTYPE = "mxfp4"


def _qsli(p: QsliProblem, aic: int, datapath: DatapathCapabilitySpec) -> _DslDescription:
    arch = datapath.compute_arch.declared.value if datapath.compute_arch.declared.present else None
    if arch is None or not arch.supports_native("matrix", QSLI_MATRIX_DTYPE, Slot.of("fp32")):
        raise unmodeled(QSLI, "qsli_requires_native_mxfp4")
    num_tiles = max(1, ceil_div(p.candidates, QSLI_TILE_N))
    if (not 1 <= p.topk <= QSLI_MAX_TOPK or p.candidates < 0 or p.query_rows < 1
            or not 1 <= p.split_parts <= min(num_tiles, aic)
            or aic > QSLI_MAX_CUBE_WORKERS
            or type(p.pa_block_size) is not int or p.pa_block_size < QSLI_CANDIDATE_BLOCK_SIZE
            or p.pa_block_size % QSLI_CANDIDATE_BLOCK_SIZE != 0):
        raise ModelingError("qsli_problem_invalid")
    num_blocks = ceil_div(p.candidates, QSLI_CANDIDATE_BLOCK_SIZE)
    blocks_per_page = p.pa_block_size // QSLI_CANDIDATE_BLOCK_SIZE
    if p.candidate_block_indices:
        if not num_blocks:
            raise ModelingError("qsli_candidate_indices_invalid")
        batched = isinstance(p.candidate_block_indices[0], (tuple, list))
        if batched and len(p.candidate_block_indices) != p.query_rows:
            raise ModelingError("qsli_candidate_indices_invalid")
        for row in p.candidate_block_indices if batched else (p.candidate_block_indices,):
            if (not isinstance(row, (tuple, list)) or len(row) != num_blocks
                    or any(type(i) is not int or i < 0 for i in row)):
                raise ModelingError("qsli_candidate_indices_invalid")
    if p.block_table:
        batched_bt = isinstance(p.block_table[0], (tuple, list))
        if batched_bt and len(p.block_table) != p.query_rows:
            raise ModelingError("qsli_block_table_invalid")
        for q_idx in range(p.query_rows):
            table = p.page_table(q_idx)
            if not isinstance(table, (tuple, list)) or any(type(pg) is not int or pg < 0 for pg in table):
                raise ModelingError("qsli_block_table_invalid")
            if num_blocks:
                ids = p.block_ids(q_idx)
                max_blk = max(ids) if ids else num_blocks - 1
                if max_blk // blocks_per_page >= len(table):
                    raise ModelingError("qsli_block_table_invalid")
    if not p.candidates:
        return "histogram_topk", (1, 1, 1), (), 0, (), (), p.query_rows
    buffers = (
        _buf("q_l1", "l1", QSLI_TILE_M * QSLI_PACKED_D, scale=QSLI_TILE_M * QSLI_SCALE_ROW_BYTES),
        _buf("k_l1", "l1", QSLI_TILE_N * QSLI_PACKED_D, 2, scale=QSLI_TILE_N * QSLI_SCALE_ROW_BYTES),
        _buf("l0a", "l0a", QSLI_TILE_M * QSLI_PACKED_D),
        _buf("l0b", "l0b", QSLI_TILE_N * QSLI_PACKED_D, 2),
        _buf("l0c", "l0c", QSLI_TILE_M * QSLI_TILE_N * FP32_BYTES, 2),
        _buf("score_half", "ub", QSLI_TILE_M * QSLI_TILE_N // 2 * FP32_BYTES),
        _buf("masked_histogram", "ub", QSLI_HISTOGRAM_BINS * BF16_BYTES, start=1, end=2),
        _buf("topk_merge", "ub", 2 * _aligned(_aligned(p.topk, QSLI_HISTOGRAM_BINS) + QSLI_TRUNK,
                                               QSLI_MERGE_ALIGN) * BF16_BYTES, start=1, end=2),
    )
    return ("histogram_topk", (QSLI_TILE_M, QSLI_TILE_N, KDA_HEAD_DIM), buffers,
            sum(qsli_workspace_sizes(p, aic).values()), (("score", "l0c", "ub"),), (), p.query_rows)


def mqsmla_tile_m(heads: int) -> int:
    return MQSMLA_SMALL_HEAD_BUCKET if heads <= MQSMLA_SMALL_HEAD_BUCKET else MQSMLA_HEADS


def mqsmla_tile_partitions(p: MixedQuantSparseMlaProblem) -> tuple[tuple[tuple[str, int, int], ...], ...]:
    """Build independent ORI/CMP S2 tiles and partition strictly on tile boundaries."""
    tiles = (
        *(("ori", pos, min(MQSMLA_KV_TILE, p.n_ori - pos)) for pos in range(0, p.n_ori, MQSMLA_KV_TILE)),
        *(("cmp", pos, min(MQSMLA_KV_TILE, p.n_cmp - pos)) for pos in range(0, p.n_cmp, MQSMLA_KV_TILE)),
    )
    if p.split_parts > max(1, len(tiles)):
        raise ModelingError("mqsmla_split_geometry_invalid")
    if p.part_lengths:
        if (min(p.part_lengths) < 1 or len(p.part_lengths) != p.split_parts
                or sum(p.part_lengths) != p.n_ori + p.n_cmp):
            raise ModelingError("mqsmla_split_geometry_invalid")
        parts = []
        cursor = 0
        for target in p.part_lengths:
            part_tiles = []
            acc = 0
            while cursor < len(tiles) and acc < target:
                part_tiles.append(tiles[cursor])
                acc += tiles[cursor][2]
                cursor += 1
            if acc != target or not part_tiles:
                raise ModelingError("mqsmla_split_geometry_invalid")
            parts.append(tuple(part_tiles))
        if cursor != len(tiles):
            raise ModelingError("mqsmla_split_geometry_invalid")
        return tuple(parts)
    if not tiles:
        return ((),)
    return tuple(
        tiles[len(tiles) * part // p.split_parts:len(tiles) * (part + 1) // p.split_parts]
        for part in range(p.split_parts)
    )


def _mqsmla(p: MixedQuantSparseMlaProblem, aic: int, aiv: int) -> _DslDescription:
    if (not 1 <= p.heads <= MQSMLA_HEADS
            or (p.kv_heads, p.head_dim) != (MQSMLA_KV_HEADS, MQSMLA_HEAD_DIM)):
        raise ModelingError("mqsmla_fixed_head_geometry_required")
    if min(p.n_ori, p.n_cmp) < 0 or p.queries < 1 or not 1 <= p.split_parts <= aic:
        raise ModelingError("mqsmla_problem_invalid")
    tables = p.block_tables
    valid_sink = (p.sink_size in (0, p.heads)) if p.has_sink else (p.sink_size == 0)
    if (sum(map(bool, (p.ori_block_table, p.page_table, p.block_table))) > 1 or p.page_size < 1
            or not valid_sink
            or any(type(page) is not int or page < 0 for table in tables for page in table)):
        raise ModelingError("mqsmla_paged_operand_invalid")
    total = p.n_ori + p.n_cmp
    if p.topk_indices:
        batched = isinstance(p.topk_indices[0], (tuple, list))
        if batched and len(p.topk_indices) != p.queries:
            raise ModelingError("mqsmla_sparse_indices_invalid")
        for row in p.topk_indices if batched else (p.topk_indices,):
            if not isinstance(row, (tuple, list)) or len(row) != total or any(
                type(i) is not int or i < 0 or (table and i // p.page_size >= len(table))
                for table, indices in zip(tables, (row[:p.n_ori], row[p.n_ori:]), strict=True) for i in indices
            ):
                raise ModelingError("mqsmla_sparse_indices_invalid")
    elif any(table and rows > len(table) * p.page_size for table, rows in zip(tables, (p.n_ori, p.n_cmp), strict=True)):
        raise ModelingError("mqsmla_paged_operand_invalid")
    if p.split_parts > 1 and p.queries * p.split_parts > 2 * aic:
        raise ModelingError("mqsmla_fd_partial_slots_exhausted")
    mqsmla_tile_partitions(p)
    tile_m = mqsmla_tile_m(p.heads)
    tile_vec_m = tile_m // 2
    buffers = (
        _buf("kv_l1", "l1", MQSMLA_L1_KV_BYTES // MQSMLA_KV_DEPTH, MQSMLA_KV_DEPTH),
        _buf("q_l1", "l1", tile_m * MQSMLA_Q_L1_WIDTH * BF16_BYTES),
        _buf("p_l1", "l1", tile_m * MQSMLA_KV_TILE * BF16_BYTES),
        _buf("qk_l0c", "l0c", tile_m * MQSMLA_KV_TILE * FP32_BYTES),
        _buf("pv_l0c", "l0c", tile_m * KDA_CHUNK * FP32_BYTES, MQSMLA_PV_ACC_SLOTS),
        _buf("q_l0a", "l0a", tile_m * MQSMLA_KV_TILE * BF16_BYTES, MQSMLA_L0_SLOTS),
        _buf("kv_l0b", "l0b", MQSMLA_KV_TILE * KDA_CHUNK * BF16_BYTES, MQSMLA_L0_SLOTS),
        _buf("result_channels", "ub", MQSMLA_RESULT_ROW_FACTOR * tile_vec_m * MQSMLA_RESULT_HALF_D * FP32_BYTES,
             MQSMLA_RESULT_CHANNELS),
        _buf("qk_ub", "ub", tile_vec_m * MQSMLA_KV_TILE * FP32_BYTES),
        _buf("p_out", "ub", (tile_vec_m + 1) * MQSMLA_KV_TILE * BF16_BYTES),
        _buf("ch_batch_bytes", "ub", MQSMLA_RAW_GATHER_ROWS * KV_ROW_BYTES_ORI, MQSMLA_KV_DEPTH),
        _buf("v0_out", "ub", MQSMLA_V0_OUT_FRACTALS * MQSMLA_V0_OUT_PAD_ROWS * MQSMLA_V0_OUT_LANE * BF16_BYTES,
             MQSMLA_V0_OUT_DEPTH),
        _buf("softmax_state", "ub", MQSMLA_SOFTMAX_STATE_VECTORS * tile_vec_m * FP32_BYTES),
    )
    return ("dual_bank", (tile_m, MQSMLA_KV_TILE, p.head_dim), buffers,
            aic * MQSMLA_FD_BYTES_PER_CORE, (("scores", "l0c", "ub"), ("p", "ub", "l1")), (), p.queries)


def _describe_problem(
    p: DslProblem, aic: int, aiv: int, datapath: DatapathCapabilitySpec, variant: Slot[str],
) -> _DslDescription:
    match p:
        case FlashKdaProblem():
            return _flash(p, aic, datapath, variant)
        case MegaRecurrentKdaProblem():
            return _mega(p, aic, aiv)
        case CommitRecurrentKdaProblem():
            return _commit(p, aic, aiv)
        case MlaPrologProblem():
            return _mla(p, aic, aiv)
        case AttnResProblem():
            return _attn_res(p, aiv, datapath)
        case QsliProblem():
            return _qsli(p, aic, datapath)
        case MixedQuantSparseMlaProblem():
            return _mqsmla(p, aic, aiv)

_VECTOR_ONLY = frozenset({ATTN_RES, COMMIT_KDA})
_ZERO_AIC_DSL_KERNELS = frozenset({ATTN_RES})
_ALGORITHMS: Mapping[str, AlgorithmKind] = MappingProxyType({FLASH_KDA: "chunk_recurrence", MEGA_KDA: "chunk_recurrence",
               COMMIT_KDA: "chunk_recurrence", MQSMLA: "online_reduce"})


def describe_dsl_kernel(
    kernel_id: str, problem: DslProblem | Mapping[str, JsonTree], datapath: DatapathCapabilitySpec, *,
    aic_budget: Slot[int] = EMPTY_SLOT, aiv_budget: Slot[int] = EMPTY_SLOT,
    memory_view: Slot[AdmissionMemoryView] = EMPTY_SLOT, die: int = 0,
    variant: Slot[str] = EMPTY_SLOT,
) -> tuple[DslKernelSpec, TileSolution]:
    name, p = dsl_problem(kernel_id, problem)
    if datapath.arch_id not in DIRECT_MATRIX_ARCH_IDS:
        raise unmodeled(name, "dsl_requires_arch35")
    aic = aic_budget.value_or(datapath.aic_count)
    aiv = aiv_budget.value_or(datapath.aiv_count)
    min_aic = 0 if name in _ZERO_AIC_DSL_KERNELS else 1
    if not (min_aic <= aic <= datapath.aic_count and 1 <= aiv <= datapath.aiv_count):
        raise ModelingError("dsl_core_budget_invalid")
    if name == COMMIT_KDA:
        aic = commit_aic_quota(aic)
        aiv = min(aiv, 2 * aic)
    if kernel_id != name:
        supplied = kernel_id.removeprefix(name + ".")
        if variant.present and supplied != variant.value:
            raise ModelingError("dsl_kernel_variant_conflict")
        variant = Slot.of(supplied)
    selected, dims, buffers, workspace, routes, cache, items = _describe_problem(p, aic, aiv, datapath, variant)
    if variant.present and selected != variant.value:
        raise ModelingError(f"dsl_kernel_variant_invalid:{name}:{variant.value}")
    for _, src, dst in routes:
        pairs = tuple((c, v) for c, aivs in datapath.aic_aiv_pairs if c < aic for v in aivs if v < aiv)
        active = min(aic, max(1, items * p.split_parts if isinstance(p, (QsliProblem, MixedQuantSparseMlaProblem)) else items))
        if not set(range(active)) <= {c for c, _ in pairs}:
            raise unmodeled(name, "dsl_cross_core_pairing_unavailable")
        if name in {QSLI, FLASH_KDA, MQSMLA} and any(sum(c == core for c, _ in pairs) < 2 for core in range(active)):
            raise unmodeled(
                name, "qsli_requires_two_paired_subblocks" if name == QSLI else "dsl_requires_two_paired_subblocks",
            )
        for cube, vector in pairs:
            datapath.route(src, dst, "fp32" if src == "l0c" else "bf16",
                           Slot.of((cube, vector) if src == "l0c" else (vector, cube)))
    owner: Literal["aic", "aiv"] = "aiv" if name in _VECTOR_ONLY else "aic"
    algo = _ALGORITHMS.get(name, "resident_1pass")
    solution = solve_template_tile(datapath, name, TileCandidate(
        algo, TileShape(*dims), max((b.slots for b in buffers), default=1), (aic, aiv), items,
        ceil_div(items, aiv if owner == "aiv" else aic), buffers, owner_axis=owner,
    ), state=memory_view, die=die)
    peaks = {peak.pool: peak.peak_bytes for peak in solution.pool_peaks}
    spec = DslKernelSpec(
        name + "." + selected, "vector_only" if owner == "aiv" else "mix_cube_vector", algo, selected,
        dims, tuple((b.name, b.pool, b.slots) for b in buffers), routes, cache, workspace,
        name in {FLASH_KDA, QSLI, MQSMLA}, isinstance(p, FlashKdaProblem) and bool(p.eager_d2h_bytes or p.eager_d2h_ms),
        False, aic, aiv, peaks.get("ub", 0), peaks.get("l1", 0), peaks.get("l0c", 0), _DSL_SOURCES[name],
    )
    return spec, solution


class _DslOptions(TypedDict, total=False):
    aic_budget: Slot[int]
    aiv_budget: Slot[int]
    memory_view: Slot[AdmissionMemoryView]
    die: int
    variant: Slot[str]


def enumerate_dsl_specs(
    kernel_id: str, problem: DslProblem | Mapping[str, JsonTree], datapath: DatapathCapabilitySpec, *, all_variants: bool = False,
    **options: Unpack[_DslOptions],
) -> tuple[DslKernelSpec, ...]:
    name, p = dsl_problem(kernel_id, problem)
    if all_variants and kernel_id == name == FLASH_KDA:
        feasible: list[DslKernelSpec] = []
        if "variant" in options:
            raise ModelingError("dsl_kernel_variant_conflict")
        for variant in ("persistent", "staged"):
            try:
                selected = options.copy()
                selected["variant"] = Slot.of(variant)
                feasible.append(describe_dsl_kernel(kernel_id, p, datapath, **selected)[0])
            except TileInfeasibleError:
                continue
        return tuple(feasible)
    return (describe_dsl_kernel(kernel_id, p, datapath, **options)[0],)
