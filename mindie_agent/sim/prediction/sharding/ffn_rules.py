# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compatibility imports for :mod:`mindie_agent.sim.prediction.frontend.moe_router_builders`."""

import math as math
from dataclasses import (
    replace as replace,
)

from mindie_agent.sim.catalog.expert_slots import (
    expert_slot_plan as expert_slot_plan,
)
from mindie_agent.sim.catalog.ops import (
    gemm_op as gemm_op,
)
from mindie_agent.sim.catalog.ops import (
    vector_op as vector_op,
)
from mindie_agent.sim.prediction.frontend.gated_activation import (
    SITU_SOURCE as SITU_SOURCE,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    _FUSED_ACT_QUANT_KERNELS as _FUSED_ACT_QUANT_KERNELS,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    _FUSED_ACT_QUANT_RECIPES as _FUSED_ACT_QUANT_RECIPES,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    _GMM_GATE_UP_RECIPES as _GMM_GATE_UP_RECIPES,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    _MX_FP4_DTYPES as _MX_FP4_DTYPES,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    _MX_QUANT_DTYPES as _MX_QUANT_DTYPES,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    _MX_SCALE_DTYPES as _MX_SCALE_DTYPES,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    _SITU_INT8_INPUT_DTYPES as _SITU_INT8_INPUT_DTYPES,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    _SWIGLU_INT8_INPUT_DTYPES as _SWIGLU_INT8_INPUT_DTYPES,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    _resolve_activation_quant_abi as _resolve_activation_quant_abi,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    activation_quant_fusion as activation_quant_fusion,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    gmm_swiglu_quant_fusion as gmm_swiglu_quant_fusion,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    moe_tail_residual_fusion as moe_tail_residual_fusion,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    routed_expert_work as routed_expert_work,
)
from mindie_agent.sim.prediction.frontend.moe_fusion_declarations import (
    _build_moe_abi_query as _build_moe_abi_query,
)
from mindie_agent.sim.prediction.frontend.moe_fusion_declarations import (
    _normalize_abi_dtype as _normalize_abi_dtype,
)
from mindie_agent.sim.prediction.frontend.moe_fusion_declarations import (
    _probe_grouped_moe_fusion_status as _probe_grouped_moe_fusion_status,
)
from mindie_agent.sim.prediction.frontend.moe_fusion_declarations import (
    declare_gate_up_fusion_group as declare_gate_up_fusion_group,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    CONTRACT_HASH as CONTRACT_HASH,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    CONTRACT_SCORE as CONTRACT_SCORE,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    HASH_ROW_ID_BYTES as HASH_ROW_ID_BYTES,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    HASH_SELECTION_MODE as HASH_SELECTION_MODE,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    MX32_SCALE_GROUP as MX32_SCALE_GROUP,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    MX32_SCALE_PAIR as MX32_SCALE_PAIR,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    NO_PORTS as NO_PORTS,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    NOAUX_BIAS_ADD_OPS_PER_ELEMENT as NOAUX_BIAS_ADD_OPS_PER_ELEMENT,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    NOAUX_BIAS_BYTES as NOAUX_BIAS_BYTES,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    NOAUX_GROUP_MASK_OPS_PER_ELEMENT as NOAUX_GROUP_MASK_OPS_PER_ELEMENT,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    NOAUX_GROUP_TOP2_SCAN_OPS as NOAUX_GROUP_TOP2_SCAN_OPS,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    NOAUX_GROUP_TOPK_OPS_PER_GROUP as NOAUX_GROUP_TOPK_OPS_PER_GROUP,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    NOAUX_ROUTED_SCALE_OPS_PER_SELECTED as NOAUX_ROUTED_SCALE_OPS_PER_SELECTED,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    NOAUX_SIGMOID_OPS_PER_ELEMENT as NOAUX_SIGMOID_OPS_PER_ELEMENT,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    NOAUX_WEIGHT_GATHER_OPS_PER_SELECTED as NOAUX_WEIGHT_GATHER_OPS_PER_SELECTED,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    ROUTE_NORMALIZE_OPS_PER_SELECTED as ROUTE_NORMALIZE_OPS_PER_SELECTED,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    ROUTE_NORMALIZE_RECIPE as ROUTE_NORMALIZE_RECIPE,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    ROUTED_SCALE_RECIPE as ROUTED_SCALE_RECIPE,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    ROUTER_SCORE_AND_TOPK_OPS as ROUTER_SCORE_AND_TOPK_OPS,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    ROUTER_SPLITK_MAX_N as ROUTER_SPLITK_MAX_N,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    ROUTER_TORCH_SOURCE as ROUTER_TORCH_SOURCE,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    SCORE_SELECTION_MODE as SCORE_SELECTION_MODE,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    SELECTED_ID_BYTES as SELECTED_ID_BYTES,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    SITU_OVERLAY_ADAPTER_LINES as SITU_OVERLAY_ADAPTER_LINES,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    _noaux_tc_chain as _noaux_tc_chain,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    declare_router_selection as declare_router_selection,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    raw_selection as raw_selection,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import (
    router_gemm as router_gemm,
)
from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
    _MOE_ACTIVATION_FAMILIES as _MOE_ACTIVATION_FAMILIES,
)
from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
    _MOE_COLLECTIVE_FAMILIES as _MOE_COLLECTIVE_FAMILIES,
)
from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
    _MOE_ROUTE_FAMILIES as _MOE_ROUTE_FAMILIES,
)
from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
    _classify_moe_op_phases as _classify_moe_op_phases,
)
from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
    _exact_slot_realization as _exact_slot_realization,
)
from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
    _moe_ancestors_and_descendants as _moe_ancestors_and_descendants,
)
from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
    bind_expert_slot_work as bind_expert_slot_work,
)
from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
    bind_expert_slots as bind_expert_slots,
)
from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
    bind_transport_gate as bind_transport_gate,
)
from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
    derive_ep_alltoall_reshard as derive_ep_alltoall_reshard,
)
from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
    derive_moe_phase_op_ids as derive_moe_phase_op_ids,
)
from mindie_agent.sim.prediction.operators.moe_routing.leaf import (
    physical_slot_work as physical_slot_work,
)
from mindie_agent.sim.prediction.operators.mx_quant_matrix import (
    SWIGLU_MX_AIV_UNITS as SWIGLU_MX_AIV_UNITS,
)
from mindie_agent.sim.prediction.operators.mx_quant_matrix import (
    SWIGLU_MX_GROUP as SWIGLU_MX_GROUP,
)
from mindie_agent.sim.prediction.operators.mx_quant_matrix import (
    SWIGLU_MX_STAGES as SWIGLU_MX_STAGES,
)
from mindie_agent.sim.prediction.program.implementation_audit import (
    append_audit as append_audit,
)
from mindie_agent.sim.prediction.rewrite_mhc_rules import (
    merge_meta as merge_meta,
)
from mindie_agent.sim.prediction.rewrite_mhc_rules import (
    users_map as users_map,
)
from mindie_agent.sim.prediction.structure_groups import (
    declare_group as declare_group,
)
from mindie_agent.sim.prediction.structure_groups import (
    source_reference as source_reference,
)
from mindie_agent.sim.prediction.values.rewrite import (
    attach_quantized_ports as attach_quantized_ports,
)
from mindie_agent.sim.prediction.values.rewrite import (
    rewire_replacements as rewire_replacements,
)
from mindie_agent.sim.schema.common import (
    ModelingError as ModelingError,
)
from mindie_agent.sim.schema.common import (
    dtype_bytes as dtype_bytes,
)
from mindie_agent.sim.schema.model_types import (
    QuantSpec as QuantSpec,
)
from mindie_agent.sim.schema.parallel import (
    AxisPartition as AxisPartition,
)
from mindie_agent.sim.schema.parallel import (
    ReshardAction as ReshardAction,
)
from mindie_agent.sim.schema.parallel import (
    TensorShardingSpec as TensorShardingSpec,
)
from mindie_agent.sim.schema.parallel import (
    derive_reshard as derive_reshard,
)
from mindie_agent.sim.schema.runtime_features import (
    split_routing_features as split_routing_features,
)
from mindie_agent.sim.schema.subgraphs import (
    MOE_PHASE_NAMES as MOE_PHASE_NAMES,
)
