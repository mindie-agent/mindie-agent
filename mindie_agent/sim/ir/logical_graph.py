# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Hardware-agnostic logical model graph."""

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Literal

from .bindings import ResolvedCheckpointQuant, cached_canonical_sha256
from .leaf_linkage import SpeculativeMethod


@dataclass(frozen=True, slots=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str
    logical_bytes: int


@dataclass(frozen=True, slots=True)
class ParallelTopology:
    tp: int
    dp: int
    ep: int
    pp: int
    sp: bool
    pcp: int = 1
    dcp: int = 1
    rank_grid_order: tuple[str, ...] = ("tp", "pcp", "dp", "pp")

    expert_tp: int | None = None
    kvpp_group_size: int = 1
    external_dp: int = 1
    pp_layer_partition: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.external_dp < 1:
            raise ValueError("external_dp_must_be_positive")
        partition = self.pp_layer_partition
        if partition is not None and (len(partition) != self.pp or any(layers < 0 for layers in partition)):
            raise ValueError("pp_layer_partition_invalid")

    @property
    def effective_expert_tp(self) -> int:
        return self.tp if self.expert_tp is None else self.expert_tp

    @property
    def world_size(self) -> int:
        """Count ranks once. DCP, expert TP and KVPP partition existing ranks."""
        return self.tp * self.dp * self.pp * self.pcp * self.external_dp


@dataclass(frozen=True, slots=True)
class SpeculativeContract:
    method: SpeculativeMethod
    num_speculative_tokens: int
    accepted_tokens_expected: float | Fraction
    draft_model_id: str | None = None
    mrv2_aligned_ssm_copy: bool = False

    @property
    def verify_width(self) -> int:
        return 1 + self.num_speculative_tokens


@dataclass(frozen=True, slots=True)
class LogicalOpNode:
    op_id: str
    semantic_kind: str
    layer_idx: int
    role: Literal["prefill", "decode", "mixed", "draft", "verify", "denoise"]
    logical_inputs: tuple[TensorSpec, ...]
    logical_outputs: tuple[TensorSpec, ...]
    data_deps: tuple[str, ...]
    control_deps: tuple[str, ...]
    quant_role: str
    attrs: tuple[tuple[str, str | int | float | bool | Enum | None], ...] = ()


@dataclass(frozen=True, slots=True)
class LogicalModelGraph:
    model_id: str
    checkpoint_quant: ResolvedCheckpointQuant
    parallel: ParallelTopology
    phase: Literal["prefill", "decode", "mixed", "denoise"]
    role: Literal["colocated", "pd_prefill", "pd_decode"]
    batch_size: int
    prompt_tokens: int
    context_tokens: int
    speculative: SpeculativeContract
    nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...]
    schema_version: Literal["sim.logical_graph/1"] = field(init=False, default="sim.logical_graph/1")
    _digest_cache: str = field(default="", init=False, repr=False, compare=False, hash=False)

    @property
    def logical_graph_sha256(self) -> str:
        return cached_canonical_sha256(self)
