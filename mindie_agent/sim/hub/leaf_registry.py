# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Registry for typed operator physics leaves and their capabilities."""

from dataclasses import replace
from types import MappingProxyType

from mindie_agent.contracts.abi_invocation import L1_BACKEND_KINDS
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import LookupResult
from mindie_agent.sim.prediction.operators.attention import ATTENTION_LEAF_DESCRIPTOR
from mindie_agent.sim.prediction.operators.causal_conv import CAUSAL_CONV_DESCRIPTOR
from mindie_agent.sim.prediction.operators.collectives import (
    AICPU_COMM_LEAF_DESCRIPTOR,
    COLLECTIVES_DESCRIPTOR,
)
from mindie_agent.sim.prediction.operators.diffusion.leaf import DIFFUSION_DESCRIPTOR
from mindie_agent.sim.prediction.operators.grouped_moe import GROUPED_MOE_DESCRIPTOR
from mindie_agent.sim.prediction.operators.hyper_connections import HYPER_CONNECTIONS_DESCRIPTOR
from mindie_agent.sim.prediction.operators.kda import KDA_DESCRIPTOR
from mindie_agent.sim.prediction.operators.linear_attention import LINEAR_ATTENTION_DESCRIPTOR
from mindie_agent.sim.prediction.operators.matrix import MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mc2 import MC2_LEAF_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mla.leaf import (
    MLA_DESCRIPTOR,
    PAIRED_SFA_FLOAT_LEAF,
    PCP_SPARSE_PREFILL_LEAF,
)
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import MLA_PROLOG_LEAF
from mindie_agent.sim.prediction.operators.moe_routing.leaf import (
    MOE_ROUTING_DESCRIPTOR,
    MoeRoutingLeaf,
)
from mindie_agent.sim.prediction.operators.moe_transport.leaf import MOE_TRANSPORT_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import PAGED_MLA_LEAF
from mindie_agent.sim.prediction.operators.recurrent.leaf import RECURRENT_DESCRIPTOR
from mindie_agent.sim.prediction.operators.rotary import ROTARY_DESCRIPTOR
from mindie_agent.sim.prediction.operators.sharedkv import SHAREDKV_DESCRIPTOR
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import SPARSE_INDEXER_LEAF
from mindie_agent.sim.prediction.operators.triton import TRITON_BUFFER_FEATURE_FLAGS
from mindie_agent.sim.prediction.operators.vector import VECTOR_DESCRIPTOR
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError

from .abi_resolver import (
    SuperKernelAbiBinding,
    _deferred_primitive,
    _is_dcci_primitive,
    _is_superkernel_primitive,
    superkernel_capability_gap,
)

_SHARED_CAPABILITIES = frozenset({
    "sequence_parallel",
    "fused_recover_ssm",
    "recurrent_decode_native_kernels",
    "local_projection_tp",
    "weight_nz_mode",
    "tp_mc2_overlap",
}) | TRITON_BUFFER_FEATURE_FLAGS


_DEFAULT_DESCRIPTORS = (
    ATTENTION_LEAF_DESCRIPTOR,
    CAUSAL_CONV_DESCRIPTOR,
    COLLECTIVES_DESCRIPTOR,
    AICPU_COMM_LEAF_DESCRIPTOR,
    DIFFUSION_DESCRIPTOR,
    GROUPED_MOE_DESCRIPTOR,
    HYPER_CONNECTIONS_DESCRIPTOR,
    KDA_DESCRIPTOR,
    LINEAR_ATTENTION_DESCRIPTOR,
    MATRIX_DESCRIPTOR,
    MC2_LEAF_DESCRIPTOR,
    MLA_DESCRIPTOR,
    MLA_PROLOG_LEAF,
    replace(MOE_ROUTING_DESCRIPTOR, kernel=MoeRoutingLeaf(dma_ramp=lambda hw: hw.routing_dma_ramps)),
    MOE_TRANSPORT_DESCRIPTOR,
    MX_QUANT_MATRIX_DESCRIPTOR,
    PAIRED_SFA_FLOAT_LEAF,
    PCP_SPARSE_PREFILL_LEAF,
    PAGED_MLA_LEAF,
    RECURRENT_DESCRIPTOR,
    ROTARY_DESCRIPTOR,
    SHAREDKV_DESCRIPTOR,
    SPARSE_INDEXER_LEAF,
    VECTOR_DESCRIPTOR,
)


def _claim(index: dict[str, LeafKernelDescriptor], key: str, descriptor: LeafKernelDescriptor, kind: str) -> None:
    if key in index:
        raise ValueError(f"duplicate_leaf_{kind}:{key}:{index[key].family_name}:{descriptor.family_name}")
    index[key] = descriptor


class DefaultLeafFamilyRegistry:
    __slots__ = ("_descriptors", "_families", "_implementations", "_features")

    def __init__(self, descriptors: tuple[LeafKernelDescriptor, ...] = _DEFAULT_DESCRIPTORS) -> None:
        families: dict[str, LeafKernelDescriptor] = {}
        implementations: dict[str, LeafKernelDescriptor] = {}
        features: dict[str, tuple[LeafKernelDescriptor, ...]] = {}
        for descriptor in descriptors:
            _claim(families, descriptor.family_name, descriptor, "family")
            for key in sorted(descriptor.owned_implementation_ids):
                _claim(implementations, key, descriptor, "implementation")
            for key in sorted(descriptor.declared_feature_flags):
                owners = features.get(key, ())
                if owners and key not in _SHARED_CAPABILITIES:
                    raise ValueError(f"duplicate_leaf_feature:{key}:{owners[0].family_name}:{descriptor.family_name}")
                features[key] = (*owners, descriptor)
        self._descriptors = descriptors
        self._families = MappingProxyType(families)
        self._implementations = MappingProxyType(implementations)
        self._features = MappingProxyType(features)

    @property
    def owned_implementation_ids(self) -> frozenset[str]:
        return frozenset(self._implementations)

    def descriptors(self) -> tuple[LeafKernelDescriptor, ...]:
        return self._descriptors

    def descriptor_for_family(self, family: str, /) -> LookupResult[LeafKernelDescriptor]:
        descriptor = self._families.get(family)
        return LookupResult.miss() if descriptor is None else LookupResult.hit(descriptor)

    def feature_owner(self, feature_id: str, /) -> LookupResult[LeafKernelDescriptor]:
        owners = self.feature_owners(feature_id)
        return LookupResult.hit(owners[0]) if len(owners) == 1 else LookupResult.miss()

    def feature_owners(self, feature_id: str, /) -> tuple[LeafKernelDescriptor, ...]:
        return self._features.get(feature_id, ())

    def lookup(self, op: PhysicalKernelOp, /) -> LeafKernelDescriptor:
        abi = op.abi_binding
        if abi.l1_backend not in L1_BACKEND_KINDS:
            raise ModelingError(f"leaf_l1_backend_invalid:{op.occurrence_key}:{abi.l1_backend}")
        labels = (op.family, abi.implementation_id, abi.aclnn_symbol, abi.abi_id,
                  *abi.device_kernel_expansion, *abi.active_feature_flags)
        if not isinstance(abi, SuperKernelAbiBinding):
            primitive = next((label for label in labels
                              if _is_superkernel_primitive(label) or _is_dcci_primitive(label)), "")
            if primitive:
                raise UnmodeledCapabilityError(
                    capability=primitive, entry="leaf_registry", code="SIM_CAPABILITY_GAP_V021",
                    message=f"Unsupported capability: {primitive} is not modeled in the current simulator without verified region evidence",
                    blockers=({"reason": "superkernel_region_evidence_required"},),
                )
        if primitive := next(
            (label for label in labels if _deferred_primitive(label)),
            "",
        ):
            message = f"Unsupported capability: {primitive} is not modeled in the current simulator"
            raise UnmodeledCapabilityError(
                capability=primitive, entry="leaf_registry", code="SIM_CAPABILITY_GAP_V021",
                message=message,
            )
        descriptor = self._implementations.get(abi.implementation_id)
        if descriptor is None:
            if isinstance(abi, SuperKernelAbiBinding):
                superkernel_capability_gap(abi.aclnn_symbol, "superkernel_sealed_phases_required", entry="leaf_registry")
            raise ModelingError(f"leaf_implementation_unregistered:{op.occurrence_key}:{abi.implementation_id}")
        if descriptor.family_name != op.family or op.spec.kind not in descriptor.supported_spec_kinds:
            raise ModelingError(f"leaf_descriptor_binding_mismatch:{op.occurrence_key}")
        if not descriptor.declared_feature_flags.issuperset(abi.active_feature_flags):
            raise ModelingError(f"leaf_feature_ownership_mismatch:{op.occurrence_key}")
        return descriptor
