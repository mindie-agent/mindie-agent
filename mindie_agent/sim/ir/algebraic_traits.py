# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import dataclass, field
from typing import Literal

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import JsonObject


@dataclass(frozen=True, slots=True)
class OpRef:
    """Promoted verbatim from live sim/rewrite/schema.py:45 (preserves atom / result_of chaining!)."""

    kind: Literal["atom", "result_of"]
    id: str
    output: str = "op"

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "kind": encode(self.kind),
            "id": encode(self.id),
            "output": encode(self.output),
        }


@dataclass(frozen=True, slots=True)
class PortRef:
    """Single canonical PortRef (superset of rewrite/schema.py:52 with full occurrence & slice key)."""

    op: OpRef
    name: str
    version: int = 0
    producer_occ_id: str = ""
    slice_offset: tuple[int, ...] = field(default_factory=tuple)
    slice_extent: tuple[int, ...] = field(default_factory=tuple)
    strides: tuple[int, ...] = ()
    quant_format_id: str = "BF16"
    scale_port_id: str = ""

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "op": encode(self.op),
            "name": encode(self.name),
            "version": encode(self.version),
            "producer_occ_id": encode(self.producer_occ_id),
            "slice_offset": encode(self.slice_offset),
            "slice_extent": encode(self.slice_extent),
            "strides": encode(self.strides),
            "quant_format_id": encode(self.quant_format_id),
            "scale_port_id": encode(self.scale_port_id),
        }


@dataclass(frozen=True, slots=True)
class AlgebraicOpTraits:
    """Exact algebraic legality flags for Axioms 1-4."""

    is_exact_sum_decomposable: bool = False
    has_replicated_additive: bool = False           # Affine bias P*b forbids naive AllReduce hoisting!
    is_wire_quantized: bool = False
    is_abi_fused: bool = False
    preserves_token_order: bool = True
    rounding_boundary_sensitive: bool = False
