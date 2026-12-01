# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Layout-realized kernel plan and its execution bindings."""

from dataclasses import dataclass, field
from typing import Literal

from .bindings import (
    FabricTier,
    LinkSemantics,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    cached_canonical_sha256,
)
from .bindings import OccurrenceKey as OccurrenceKey
from .feature_plan import ResolvedFeaturePlan
from .leaf_linkage import CaptureEligibility, StreamOverlapContract, TensorPortContract
from .leaf_program import ResourceWorkTerms
from .leaf_specs import LeafKernelSpec


@dataclass(frozen=True, slots=True)
class HcclCommGroup:
    group_id: str
    ranks: tuple[int, ...]
    transport: Literal["HCCS", "RoCE", "URMA", "PCIe_H2D", "PCIe_D2H"]
    comm_quant_mode: int | None = None
    fabric_tier: FabricTier | None = None
    link_semantics: LinkSemantics = "per_port"
    effective_rank_peak_gbps: float = 0.0


@dataclass(frozen=True, slots=True)
class PhysicalTensorLayout:
    name: str
    logical_shape: tuple[int, ...]
    physical_shape: tuple[int, ...]
    storage_format: str
    dtype: str
    payload_bytes: int
    physical_bytes: int
    scale_bytes: int = 0


@dataclass(frozen=True, slots=True)
class PhysicalKernelOp:
    occurrence_key: OccurrenceKey
    source_logical_ids: tuple[str, ...]
    family: str
    abi_binding: ResolvedAbiCapability
    inputs: tuple[PhysicalTensorLayout, ...]
    outputs: tuple[PhysicalTensorLayout, ...]
    spec: LeafKernelSpec
    workspace_bytes: int
    hccl_group: HcclCommGroup | None
    stream_id: int
    capture_mode: Literal["eager", "aclgraph_full", "aclgraph_piecewise"]
    data_deps: tuple[str, ...]
    control_deps: tuple[str, ...]
    input_ports: tuple[TensorPortContract, ...] = ()
    output_ports: tuple[TensorPortContract, ...] = ()
    stream_overlap: StreamOverlapContract | None = None
    declared_work: ResourceWorkTerms = field(default_factory=ResourceWorkTerms)
    feature_lineage_ids: tuple[str, ...] = ()
    capture_eligibility: CaptureEligibility | None = None
    _digest_cache: str = field(default="", init=False, repr=False, compare=False, hash=False)

    @property
    def kernel_sha256(self) -> str:
        return cached_canonical_sha256(self)


@dataclass(frozen=True, slots=True)
class PhysicalRegionMembership:
    """The evaluated operator occurrences owned by a lowered semantic region."""
    region_id: str
    kind: str
    scope: Literal["target", "draft", "vision", "diffusion"]
    stage: int
    layer: int
    op_ids: tuple[str, ...]
    entry_op_ids: tuple[str, ...] = ()
    exit_op_ids: tuple[str, ...] = ()


SemanticRegion = PhysicalRegionMembership


@dataclass(frozen=True, slots=True)
class PersistentBufferSpec:
    buffer_id: str
    role: str
    rank: int
    layout: PhysicalTensorLayout


@dataclass(frozen=True, slots=True)
class PhysicalKernelPlan:
    logical_graph_sha256: str
    hardware_env: ResolvedHardwareEnv
    stack_id: str
    rewrite_plan_digest: str
    kernels_by_rank: tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...]
    semantic_regions: tuple[PhysicalRegionMembership, ...]
    persistent_buffers: tuple[PersistentBufferSpec, ...]
    feature_plan: ResolvedFeaturePlan | None = None
    schema_version: Literal["sim.physical_plan/1"] = field(init=False, default="sim.physical_plan/1")
    _digest_cache: str = field(default="", init=False, repr=False, compare=False, hash=False)

    @property
    def physical_plan_sha256(self) -> str:
        return cached_canonical_sha256(self)
