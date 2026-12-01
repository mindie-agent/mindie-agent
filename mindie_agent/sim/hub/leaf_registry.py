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

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.operators.attention import ATTENTION_LEAF_DESCRIPTOR
from mindie_agent.sim.prediction.operators.causal_conv import CAUSAL_CONV_DESCRIPTOR
from mindie_agent.sim.prediction.operators.collectives import COLLECTIVES_DESCRIPTOR
from mindie_agent.sim.prediction.operators.diffusion import DIFFUSION_DESCRIPTOR
from mindie_agent.sim.prediction.operators.grouped_moe import GROUPED_MOE_DESCRIPTOR
from mindie_agent.sim.prediction.operators.hyper_connections import HYPER_CONNECTIONS_DESCRIPTOR
from mindie_agent.sim.prediction.operators.kda import KDA_DESCRIPTOR
from mindie_agent.sim.prediction.operators.linear_attention import LINEAR_ATTENTION_DESCRIPTOR
from mindie_agent.sim.prediction.operators.matrix import MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mc2 import MC2_LEAF_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mla import MLA_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mla_prolog.common import MLA_PROLOG_LEAF
from mindie_agent.sim.prediction.operators.moe_routing import MOE_ROUTING_DESCRIPTOR
from mindie_agent.sim.prediction.operators.moe_transport import MOE_TRANSPORT_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import PAGED_MLA_LEAF
from mindie_agent.sim.prediction.operators.recurrent import RECURRENT_DESCRIPTOR
from mindie_agent.sim.prediction.operators.rotary import ROTARY_DESCRIPTOR
from mindie_agent.sim.prediction.operators.sharedkv import SHAREDKV_DESCRIPTOR
from mindie_agent.sim.prediction.operators.sparse_indexer.leaf import SPARSE_INDEXER_LEAF
from mindie_agent.sim.prediction.operators.vector import VECTOR_DESCRIPTOR
from mindie_agent.sim.schema.common import ModelingError

_SHARED_CAPABILITIES = frozenset({
    "sequence_parallel",
    "fused_recover_ssm",
    "recurrent_decode_native_kernels",
    "local_projection_tp",
    "weight_nz_mode",
    "tp_mc2_overlap",
})
_DEFAULT_DESCRIPTORS = (
    ATTENTION_LEAF_DESCRIPTOR,
    CAUSAL_CONV_DESCRIPTOR,
    COLLECTIVES_DESCRIPTOR,
    DIFFUSION_DESCRIPTOR,
    GROUPED_MOE_DESCRIPTOR,
    HYPER_CONNECTIONS_DESCRIPTOR,
    KDA_DESCRIPTOR,
    LINEAR_ATTENTION_DESCRIPTOR,
    MATRIX_DESCRIPTOR,
    MC2_LEAF_DESCRIPTOR,
    MLA_DESCRIPTOR,
    MLA_PROLOG_LEAF,
    MOE_ROUTING_DESCRIPTOR,
    MOE_TRANSPORT_DESCRIPTOR,
    MX_QUANT_MATRIX_DESCRIPTOR,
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


@dataclass(frozen=True, slots=True)
class _RegistryRecords:
    _descriptors: tuple[LeafKernelDescriptor, ...]
    _families: Mapping[str, LeafKernelDescriptor] = field(repr=False, compare=False, hash=False)
    _implementations: Mapping[str, LeafKernelDescriptor] = field(repr=False, compare=False, hash=False)
    _features: Mapping[str, tuple[LeafKernelDescriptor, ...]] = field(repr=False, compare=False, hash=False)


@dataclass(frozen=True, slots=True, init=False)
class DefaultLeafFamilyRegistry(_RegistryRecords):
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
        _RegistryRecords.__init__(self, descriptors, MappingProxyType(families),
                                  MappingProxyType(implementations), MappingProxyType(features))

    @property
    def owned_implementation_ids(self) -> frozenset[str]:
        return frozenset(self._implementations)

    def descriptors(self) -> tuple[LeafKernelDescriptor, ...]:
        return self._descriptors

    def descriptor_for_family(self, family: str, /) -> LeafKernelDescriptor | None:
        return self._families.get(family)

    def feature_owner(self, feature_id: str, /) -> LeafKernelDescriptor | None:
        owners = self.feature_owners(feature_id)
        return owners[0] if len(owners) == 1 else None

    def feature_owners(self, feature_id: str, /) -> tuple[LeafKernelDescriptor, ...]:
        return self._features.get(feature_id, ())

    def lookup(self, op: PhysicalKernelOp, /) -> LeafKernelDescriptor:
        abi = op.abi_binding
        descriptor = self._implementations.get(abi.implementation_id)
        if descriptor is None:
            raise ModelingError(f"leaf_implementation_unregistered:{op.occurrence_key}:{abi.implementation_id}")
        if descriptor.family_name != op.family or op.spec.kind not in descriptor.supported_spec_kinds:
            raise ModelingError(f"leaf_descriptor_binding_mismatch:{op.occurrence_key}")
        if not abi.active_feature_flags <= descriptor.declared_feature_flags:
            raise ModelingError(f"leaf_feature_ownership_mismatch:{op.occurrence_key}")
        return descriptor
