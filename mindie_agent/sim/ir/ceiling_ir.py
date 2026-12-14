# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Integer resource and event-path witnesses for a fixed execution problem."""

from dataclasses import dataclass

from .bindings import CanonicalValueEncoder
from .total_values import JsonObject


@dataclass(frozen=True, slots=True)
class FarkasCertificate:
    scale_d: int
    lambda_num: tuple[int, ...]
    mu_num: tuple[int, ...]
    lower_bound_ns: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "lambda_num": encode(self.lambda_num),
            "lower_bound_ns": encode(self.lower_bound_ns),
            "mu_num": encode(self.mu_num),
            "scale_d": encode(self.scale_d),
        }


@dataclass(frozen=True, slots=True)
class DagEdge:
    src: int
    dst: int
    wire_ns: int


@dataclass(frozen=True, slots=True)
class EventDagSpec:
    node_quantum_ns: tuple[int, ...]
    edges: tuple[DagEdge, ...]


@dataclass(frozen=True, slots=True)
class DualBoundCertificate:
    """Joint lower bound for a fixed choice program and event DAG."""

    farkas: FarkasCertificate
    path_edges: tuple[int, ...]
    sink_node_id: int
    l_star_lean_ns: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "farkas": encode(self.farkas),
            "l_star_lean_ns": encode(self.l_star_lean_ns),
            "path_edges": encode(self.path_edges),
            "sink_node_id": encode(self.sink_node_id),
        }
