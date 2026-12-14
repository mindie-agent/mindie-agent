# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit shared-KV sparse attention declarations."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.catalog.cache_format import cache_format
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, SharedKvParams
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionExecutionOptions,
    AttentionIndexGeometry,
    NativeSelection,
)
from mindie_agent.sim.ir.op_execution_contracts import NativeAttentionContract
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.operators.sharedkv.leaf import SCFA_IMPLEMENTATION
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Protocol

    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _SharedKvSelection(Protocol):
        @property
        def name(self) -> str: ...

        @property
        def options(self) -> Mapping[str, JsonValue]: ...

IMPLEMENTATION = SCFA_IMPLEMENTATION
OWNER_SCHEDULE = "metadata_cost_balanced"


def lower_op_logical(
    node: LogicalOpNode, *, selection: _SharedKvSelection, view: RequestView, plan: LayerPlan,
    views: Sequence[RequestView], heads: int, parallel: ParallelSpec, model: ModelSpec,
    quant: QuantSpec,
) -> LogicalOpNode:
    """Bind shared-KV SCFA native attention contracts directly onto ``LogicalOpNode``."""
    if any(cache_format(model, region).group_size
           or cache_format(model, region).dtype != quant.kv_dtype
           for region in ("window", "compressed_kv")):
        raise ModelingError("sharedkv_scfa_packed_cache_representation_not_supported")
    options = selection.options
    declarations = (
        ("owner_schedule", OWNER_SCHEDULE), ("selected_rows", "valid_prefix"),
        ("sinks_dtype", "fp32"), ("metadata_s2_split", False), ("return_softmax_lse", False),
    )
    for key, value in declarations:
        if key not in options or options[key] != value:
            raise ModelingError("sharedkv_scfa_explicit_declaration_required:" + key)
    policy = lookup_or(options, "scratch_policy", "offchip")
    scratch_policy: Literal["offchip", "resident"]
    match policy:
        case "offchip":
            scratch_policy = "offchip"
        case "resident":
            scratch_policy = "resident"
        case _:
            raise ModelingError("sharedkv_scfa_scratch_policy_unknown:" + str(policy))
    if (len(views) != 1 or view.phase != "prefill"
            or parallel.cp != 1 or parallel.pcp != 1
            or view.draft_proposal_tokens
            or (view.query_ranges and view.query_ranges != ((0, view.q_len),))):
        raise ModelingError("sharedkv_scfa_requires_single_contiguous_prefill_sequence")
    if (plan.mla_variant != "latent_mqa" or plan.cache_kind != "window_compressed"
            or plan.compress_ratio <= 0 or plan.index_topk <= 0):
        raise ModelingError("sharedkv_scfa_requires_compressed_sparse_index_producer")
    geometry = AttentionKernelSpec(
        variant="sharedkv", phase="prefill", query_tokens=view.q_len,
        num_q_heads=heads, num_kv_heads=1, head_dim=plan.head_dim, v_head_dim=plan.head_dim,
        sequences=((view.q_len, view.context + view.q_len),),
        window_size=plan.window, kv_layout="ND", kv_dtype=parse_dtype_code(quant.kv_dtype),
        query_dtype=parse_dtype_code(model.activation_dtype), output_dtype=parse_dtype_code(model.activation_dtype),
        sharedkv=Slot.of(SharedKvParams(
            prefix_tokens=min(plan.window, view.context), suffix_tokens=plan.index_topk,
            shared_batch_size=1, scratch_policy=scratch_policy, cmp_ratio=plan.compress_ratio,
        )),
    )
    attention = node.execution.attention
    return replace(
        node,
        source_boundary="kernel",
        execution=replace(
            node.execution,
            attention=replace(
                attention,
                attention_contract=Slot.of(NativeAttentionContract(SymbolName(IMPLEMENTATION), geometry)),
                heads=Slot.of(heads), head_dim=Slot.of(plan.head_dim),
                query_rows=Slot.of(view.q_len), context_rows=Slot.of(view.context),
                compress_ratio=Slot.of(plan.compress_ratio), sel_topk=Slot.of(plan.index_topk),
                kv_layout=Slot.of("PA_ND"), kv_block_size=Slot.of(1),
                indexed_attention_geometry=Slot.of(AttentionIndexGeometry(
                    query_rows=Slot.of(view.q_len), context_rows=Slot.of(view.context),
                    logical_heads=Slot.of(heads), head_dim=Slot.of(plan.head_dim),
                    top_k=Slot.of(plan.index_topk), key_block_size=Slot.of(1),
                )),
                attention_execution=Slot.of(AttentionExecutionOptions(
                    cache_policy=Slot.of(op_enums.parse_cache_policy(str(policy))),
                )),
            ),
            lowering=replace(node.execution.lowering, selection=Slot.of(NativeSelection(
                selector_label="sharedkv_attention", implementation=selection.name,
                selection_evidence="prefill_SCFA_with_nonempty_compressed_index_tensor",
            ))),
        ),
    )


_lower_op_logical = lower_op_logical
