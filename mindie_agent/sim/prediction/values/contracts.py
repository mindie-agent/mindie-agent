# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Immutable tensor descriptors shared by SSA production, binding and lowering."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, TypeAlias

from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.op_enums import OperandLayoutKind
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.tensors import TensorBindingKind, TensorLayout


class ValuePort(StrEnum):
    ACTIVATION = "activation"
    AUXILIARY = "auxiliary"
    DECLARED_OUTPUT = "declared_output"
    INDEX = "index"
    INPUT = "input"
    OUTPUT = "output"
    SCALE = "scale"
    SELECTION_INDICES = "selection_indices"
    WEIGHT = "weight"
    PAYLOAD = "payload"
    WEIGHTS = "weights"
    PROBS = "probs"
    IDS = "ids"
    EXPERT_IDX = "expert_idx"
    INDICES = "indices"
    TOPK_IDS = "topk_ids"
    INVERSE_INDICES = "inverse_indices"
    EXPANDED_ROW_IDX = "expanded_row_idx"
    ACTIVATION_SCALES = "activation_scales"
    INDEX_SCALES = "index_scales"
    EXPERT_TOKENS_COUNT = "expert_tokens_count"
    EXPERT_TOKEN_NUMS = "expert_token_nums"
    EP_RECV_COUNTS = "ep_recv_counts"
    GROUP_LIST = "group_list"
    METADATA = "metadata"
    RESIDUAL = "residual"
    SCALE_CACHE = "scale_cache"
    CANDIDATE_LENGTHS = "candidate_lengths"


class ValueOperation(StrEnum):
    EVENT = "event"
    BARRIER = "barrier"
    RMSNORM = "rmsnorm"
    ADD_RMSNORM = "add_rmsnorm"
    ELEMENTWISE = "elementwise"
    VIEW = "view"
    CAST = "cast"
    TENSOR_COPY = "tensor_copy"
    SIGMOID = "sigmoid"
    ALLREDUCE = "allreduce"
    ALLGATHER = "allgather"
    COPY = "copy"
    O_PROJECTION = "o_projection"
    TENSOR_MATERIALIZATION = "tensor_materialization"
    GEMM = "gemm"
    ATTENTION_METADATA = "attention_metadata"
    CACHE_TRANSFER = "cache_transfer"
    ENGRAM_RH2D = "engram_rh2d"
    LOGITS = "logits"
    TOPK = "topk"
    CACHE_STORE = "cache_store"
    KV_CACHE_WRITE = "kv_cache_write"
    GROUPED_GEMM = "grouped_gemm"
    GROUPED_MOE = "grouped_moe"
    MC2_PROTOCOL = "mc2_protocol"
    VISION_POSITION_EMBEDDING = "vision_position_embedding"


class CacheStore(StrEnum):
    INDEX_STORE = "index_store"
    INDEX_SCALE_STORE = "index_scale_store"


class RoutingUse(StrEnum):
    PACK = "pack"
    GATHER = "gather"
    UNPACK = "unpack"


LoweringRole: TypeAlias = Literal[
    "activation", "auxiliary", "declared_output", "index", "input", "output",
    "scale", "selection_indices", "weight",
]


@dataclass(frozen=True, slots=True)
class LoweringValue:
    """One SSA value or a consumer's view of it.

    Layout strides address the producer's axes. A consumer may reshape the
    storage view independently of that address map and the logical payload.
    Zero is a valid state generation and a valid explicit byte count.
    """

    value_id: str
    producer: str
    output: str | int
    dtype: DTypeCode
    logical_shape: tuple[int, ...]
    storage_shape: tuple[int, ...]
    layout: TensorLayout
    layout_kind: OperandLayoutKind
    bytes: float
    storage_bytes: float
    materialized: bool
    role: LoweringRole
    source: str
    semantic_producer: str
    semantic_output: str | int
    layout_name: str = ""
    quant: str = ""
    transposed: bool = False
    storage: str = ""
    alias_of: str = ""
    state_version: Slot[int] = EMPTY_SLOT
    binding: TensorBindingKind = "static"
    binding_name: str = ""
    contract: str = ""
    write_bytes: Slot[float] = EMPTY_SLOT
    declared_bytes: Slot[float] = EMPTY_SLOT
    source_format: str = ""
    source_outputs: Slot[tuple[str, ...]] = EMPTY_SLOT
    layout_gap: Literal["", "missing_source_layout"] = ""
    consumer: str = ""
    consumer_field: str = ""
    access_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    read_elements: int = 0
    repeats: int = 1
    base_read_bytes: float = 0.0
    read_bytes: Slot[float] = EMPTY_SLOT

    @property
    def port_key(self) -> tuple[str, str]:
        """Identify the producing SSA port, including numbered outputs."""
        return self.producer, str(self.output)

    @property
    def input_name(self) -> str:
        """The consumer port inherits the producer port until explicitly bound."""
        return self.consumer_field or str(self.output)
