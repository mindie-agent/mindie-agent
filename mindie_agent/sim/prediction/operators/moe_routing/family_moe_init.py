# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ordinary local-expert routing and MX activation producer boundary.

[Role] Replace selected route packing with one source initialization kernel.
[Invariants] Preserve router, expert matrices, down quantization and inverse
  mapping consumers. Only the matching gate-up input quantizer is replaced.
[Timeouts & Locks] Linear in the finite frontend graph; no external I/O.
[Side-Effect Policy] Returns immutable operators and recipe declarations.
"""
from dataclasses import replace
from typing import Literal

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.prediction.program.implementation_registry import select
from mindie_agent.sim.prediction.mechanism import PlannedRecipe
from .moe_init_instructions import INDEX_BYTES
from .moe_init_mxfp8 import (
    MAX_COUNT_MODE_EXPERTS, MX_SCALE_GROUP_SIZE, RECIPE, SOURCE, build, mxfp8_scale_cols,
)

TARGET_BACKEND: Literal["ascend"] = "ascend"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision="a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
        relative_path="moe/moe_init_routing_v3/op_host/moe_init_routing_v3_tiling_arch35.cpp",
        source_sha256="1507153599d4ccae0cc056dc5b1e4f4849c02cf97893736f3d6913a43b52385d",
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision="a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
        relative_path="moe/moe_init_routing_v3/op_kernel/arch35/moe_v3_gather_mxfp8_quant.h",
        source_sha256="34b49b8e82da39bfe59dc4e80c46fc3eea96f93ae16ade54b913c0cfea5df813",
    ),
)

CAPABILITIES = frozenset({
    "moe_init_routing", "local_experts", "bf16_input", "fp8_e4m3_output",
    "mx32_scales", "full_local_expert_range", "no_transport_quantization",
})


def capabilities():
    """Machine-readable producer boundary and dynamic attributes."""
    return {
        "selector": "moe_init_routing",
        "implementation": RECIPE,
        "native_kind": "MoeInitRoutingV3",
        "source_boundary": "kernel",
        "input_dtypes": ("bf16",),
        "output_dtypes": ("fp8_e4m3",),
        "scale_format": "fp8_e8m0",
        "scale_group_size": MX_SCALE_GROUP_SIZE,
        "dynamic_attributes": (
            "tokens", "topk", "width", "experts", "local_rows",
            "activation_scale_shape", "output_contracts",
        ),
        "requires": (
            "parallel.ep == 1", "no_moe_transport_quantization",
            "direct_unique_grouped_gate_up_consumer",
            "complete_mxfp8_activation_assignment",
        ),
        "source": SOURCE,
    }


def recipes():
    return {RECIPE: PlannedRecipe(build)}


def tensor_contract(op):
    cfg = op['metadata']['moe_init_config']
    tokens, topk, width, experts = (cfg[k] for k in ('tokens', 'topk', 'width', 'experts'))
    rows = tokens * topk
    return ('moe_init_routing_mxfp8_active', 'MoeInitRoutingV3',
            (((tokens, width), 'bf16', 'ND'), ((tokens, topk), 'int32', 'ND')),
            (((rows, width), 'fp8_e4m3', 'ND'), ((rows,), 'int32', 'ND'),
             ((experts,), 'int64', 'ND'), ((rows, mxfp8_scale_cols(width)), 'fp8_e8m0', 'ND')))


def apply(ops, bindings, runtime):
    selected = select(bindings, "moe_init_routing")
    if not selected:
        return ops
    rt_meta = dict(getattr(runtime, "metadata", ()) or ())
    arch_family = str(rt_meta.get("arch_family") or "").strip().upper()
    if arch_family and arch_family != "A5":
        raise ModelingError(f"moe_init_mxfp8_requires_arch35_a5:{arch_family}")
    if runtime.parallel.ep != 1 or runtime.kernels.get("moe_transport"):
        raise ModelingError("moe_init_mxfp8_requires_local_experts_without_transport_quantization")
    replacements = {}
    absorbed = set()
    for pack in ops:
        if pack.recipe != "route_pack":
            continue
        if pack.plan_required or "implementation_binding" in dict(pack.metadata):
            raise ModelingError("moe_init_mxfp8_conflicts_with_explicit_route_pack_implementation")
        tokens, topk = pack.local_shape
        if type(topk) is not int or topk < 1:
            raise ModelingError("moe_init_mxfp8_requires_positive_topk")
        if not tokens:
            continue
        matrices = [op for op in ops if op.recipe in {"grouped_gate_up", "balanced_grouped_gate_up"}
                    and pack.op_id in op.deps]
        if not matrices:
            # A preactivated frontend has already materialized the gate-input
            # quantizer between the route pack and the grouped gate-up matrix
            # (``pack -> dynamic_quantize -> expert_up``).  That quantizer is
            # exactly the ``fp8_e4m3``/MX32 producer this kernel replaces, so
            # the unique intervening producer is resolved and retired together
            # with the pack instead of being counted as a second consumer.
            quantizers = [op for op in ops
                          if pack.op_id in op.deps
                          and op.recipe in {"dynamic_quantize", "quantize"}]
            if len(quantizers) == 1:
                producer = quantizers[0]
                matrices = [op for op in ops
                            if op.recipe in {"grouped_gate_up",
                                             "balanced_grouped_gate_up"}
                            and producer.op_id in op.deps]
                if len(matrices) == 1 and tuple(matrices[0].deps) != (
                        producer.op_id,):
                    matrices = []
                elif len(matrices) == 1:
                    absorbed.add(producer.op_id)
        if len(matrices) != 1:
            raise ModelingError("moe_init_mxfp8_requires_direct_unique_grouped_gate_up_consumer")
        matrix = matrices[0]
        meta = dict(matrix.metadata)
        width, rows = matrix.local_shape[2], matrix.local_shape[0]
        if type(width) is not int or width < 1:
            raise ModelingError("moe_init_mxfp8_requires_positive_width")
        scale_cols = mxfp8_scale_cols(width)
        scale_shape = (rows, scale_cols)
        if (pack.dtype != "bf16" or meta.get("activation_format") != "fp8_e4m3"
                or meta.get("activation_scale_format") != "fp8_e8m0"
                or meta.get("activation_group_size") != MX_SCALE_GROUP_SIZE
                or rows != tokens * topk or meta.get("expected_rows", rows) != rows
                or meta.get("activation_scale_bytes") != rows * scale_cols):
            raise ModelingError("moe_init_mxfp8_requires_complete_BF16_to_E4M3_MX32_assignments")
        pm = dict(pack.metadata)
        for producer in (pm.get("topk_ids_producer"), pm.get("payload_producer")):
            if producer not in pack.deps:
                raise ModelingError("moe_init_mxfp8_requires_actual_ids_and_payload_producer")
        experts = pm["num_experts"]
        if type(experts) is not int or experts < 1:
            raise ModelingError("moe_init_mxfp8_requires_positive_local_experts")
        if experts > MAX_COUNT_MODE_EXPERTS:
            raise ModelingError(
                f"moe_init_mxfp8_count_mode_experts_exceed_limit:{experts}:{MAX_COUNT_MODE_EXPERTS}"
            )
        pm.update({
            "implementation": RECIPE, "implementation_binding": {"selector": "moe_init_routing",
                                                                   "implementation": RECIPE},
            "native_kind": "MoeInitRoutingV3", "invocation_class": "vector",
            "moe_init_config": {"tokens": tokens, "topk": topk, "width": width, "experts": experts},
            "source": SOURCE, "input_format": "bf16", "output_format": "fp8_e4m3",
            "activation_scale_format": "fp8_e8m0", "activation_scale_group_size": MX_SCALE_GROUP_SIZE,
            "activation_scale_shape": scale_shape,
            "output_contracts": {"expanded_x": (rows, width), "expanded_row_idx": (rows,),
                                 "expert_counts": (experts,), "expanded_scale": scale_shape},
            "expert_ids": "declared_valid_full_local_range; no_sampled_topk_ids_invented",
            "row_idx_type": "GATHER", "expert_tokens_num_type": "count",
        })
        replacements[pack.op_id] = replace(pack, recipe=RECIPE, family="moe_init_routing",
            source_boundary="kernel", returns=("activation_scales", "expert_counts", "inverse_indices"),
            metadata=tuple(pm.items()))
        # Existing activation lowering recognizes this complete producer. It
        # still creates down/input conversions for every other matrix.
        meta.update(activation_producer="explicit_routing_quantization",
                    activation_producer_kind="local_routing_mxfp8_quantization",
                    activation_payload_producer=pack.op_id, activation_scale_producer=pack.op_id,
                    activation_scale_producer_shape=scale_shape,
                    activation_scale_consumer_view="contiguous_reshape_same_E8M0_payload")
        deps = (pack.op_id,) if any(
            dep in absorbed for dep in matrix.deps) else matrix.deps
        replacements[matrix.op_id] = replace(
            matrix, deps=deps, metadata=tuple(meta.items()))
        inverse_bytes = float(rows * INDEX_BYTES)
        for unpack in ops:
            if unpack.recipe != "route_unpack":
                continue
            um = dict(unpack.metadata)
            if um.get("inverse_index_producer") != pack.op_id:
                continue
            if float(um.get("inverse_index_bytes") or 0.0) > 0.0:
                continue
            read_bytes = float(unpack.mte2_bytes) + inverse_bytes
            hbm_bytes = float(unpack.hbm_bytes) + inverse_bytes
            um.update({
                "inverse_index_dtype": "int32",
                "inverse_index_bytes": inverse_bytes,
                "read_bytes": read_bytes,
            })
            replacements[unpack.op_id] = replace(
                unpack,
                mte2_bytes=read_bytes,
                hbm_bytes=hbm_bytes,
                metadata=tuple(um.items()),
            )
    return tuple(op for op in (replacements.get(op.op_id, op) for op in ops)
                 if op.op_id not in absorbed)


__all__ = ["CAPABILITIES", "RECIPE", "SOURCE", "apply", "capabilities",
           "recipes", "tensor_contract"]
