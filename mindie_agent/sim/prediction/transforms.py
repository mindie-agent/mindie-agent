# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Representation conversions and structural kernel fusion.


[Role] Lower semantic tensor producers into software-selected device operators.
[Invariants] A low-precision input has a producer for payload and scales.
  Fusion removes intermediate traffic but preserves live residual outputs.
  Source planners own their conversions and kernel boundaries; generic passes
  do not rewrite those declared implementations.
  Passes match tensor contracts and dependencies, never model names.
[Timeouts & Locks] Linear passes over an active graph, no I/O or locks.
[Side-Effect Policy] Returns new immutable operators.
"""

import math
from collections.abc import Mapping
from dataclasses import replace
from functools import partial

from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir import ResolvedFeaturePlan
from mindie_agent.sim.prediction.operators.vector.transform_norm_quant import (
    _norm_quant_domain,
    norm_quant,
    residual_norm,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

from .fusion_regions import fold_region_metadata_dict
from .program.implementation_audit import (
    append_audit,
    capture_fusion_overlap,
    field_disposition,
    input_ports,
)
from .rewrite_mhc_rules import (
    MHC_DEFAULT_CUTOFF_ROWS,
    gdn_projection_overlap,
    kda_in_kernel_l2norm,
    merge_meta,
    mhc_boundary_fusion_overlap,
    qkv_norm_rope_fusion,
    users_map,
)
from .sharding.ffn_rules import (
    activation_quant_fusion,
    gmm_swiglu_quant_fusion,
    moe_tail_residual_fusion,
)
from .sharding.local_tp import tp_mc2_overlap_fusion
from .values.rewrite import add_input_ports, rewire_replacements, set_input_ports
from .values.typed import merge_typed_roles, produced_values, typed_outputs
from .values.uses import producer_input_values

TORCH_COMPILE_PASSES = frozenset({
    "norm_quant",
    "activation_quant",
    "gmm_swiglu_quant",
    "moe_tail_residual",
})
NPUGRAPH_EX_PASSES = frozenset({
    "gmm_swiglu_quant",
    "moe_tail_residual",
})


# A selected source subgraph owns its own kernel boundaries.  A generic rewrite
# of the same operators is refused instead of being applied before that source.
#: Generic passes whose fusion domain overlaps an explicitly selected native
#: group.  Members of those groups are excluded from the generic rewrite; other
#: independent groups in the same graph remain eligible.
NATIVE_EXCLUSION_ROLES = {
    "activation_quant": frozenset({
        "situ_quant", "grouped_gate_up_situ_quant",
        "grouped_gate_up_activation_quant"}),
    "mhc_boundary_pr": frozenset({"hc_pre", "hc_post"}),
    "mhc_boundary_ideal": frozenset({"hc_pre", "hc_post"}),
}


def _native_group_members(ops, roles):
    """Members of declared native groups whose role is explicitly selected."""
    if not roles:
        return frozenset()
    from mindie_agent.sim.prediction.operators.hyper_connections.native_fusion import _groups
    members = set()
    for declaration, group in _groups(ops):
        if declaration.get("role") in roles:
            members.update(op.op_id for op in group)
    return frozenset(members)


def _rewrite_outside_native_groups(fn, ops, source_dtype, excluded):
    """Run one generic pass with selected native-group members left intact."""
    kept = [op for op in ops if op.op_id not in excluded]
    transformed = list(fn(kept, source_dtype))
    transformed_by_id = {op.op_id: op for op in transformed}
    replacement_of = {}
    for op in transformed:
        for origin in dict(op.metadata).get("fused_origin_scopes", ()):
            source = origin.get("op_id") if isinstance(origin, dict) else None
            if source and source not in transformed_by_id:
                replacement_of.setdefault(source, op.op_id)
    rebuilt = []
    for op in ops:
        if op.op_id in transformed_by_id:
            rebuilt.append(transformed_by_id[op.op_id])
        elif op.op_id in excluded:
            rebuilt.append(op)
    seen = {op.op_id for op in rebuilt}
    rebuilt.extend(op for op in transformed if op.op_id not in seen)
    aliased = []
    for op in rebuilt:
        deps = tuple(dict.fromkeys(
            replacement_of.get(dep, dep) for dep in op.deps))
        aliased.append(replace(op, deps=deps) if deps != op.deps else op)
    # If a reader still names a rewritten-away member and the pass declared no
    # replacement for it, keep the original declared graph.
    removed = {op.op_id for op in kept} - set(transformed_by_id)
    if any(dep in removed for op in aliased for dep in op.deps):
        return list(ops)
    return aliased


def _fusion_metadata(*ops):
    return fold_region_metadata_dict(ops)


_LOW_PRECISION_ACTIVATION_FORMATS = frozenset({
    "int8", "fp8", "fp8_e4m3", "fp8_e5m2", "fp4", "fp4_e2m1", "mxfp8", "mxfp4",
})
_STALE_ACT_SCALE_KEYS = (
    "activation_group_size",
    "activation_scale_format",
    "activation_scale_shape",
    "activation_scale_bytes",
    "activation_scale_in_mte2",
)


def _clean_float_matmul_stale_scales(op, meta):
    """Strip stale activation scale metadata on FLOAT matmuls before shortcuts."""
    if meta.get("program_kind") != "matmul":
        return op, meta, False
    act_fmt = str(meta.get("activation_format") or "").lower().replace("-", "_")
    if act_fmt in _LOW_PRECISION_ACTIVATION_FORMATS:
        return op, meta, False
    if any(key in meta for key in _STALE_ACT_SCALE_KEYS):
        cleaned = {k: v for k, v in meta.items() if k not in _STALE_ACT_SCALE_KEYS}
        return replace(op, metadata=tuple(cleaned.items())), cleaned, True
    return op, meta, True


_QUANT_VEC_OPS_PER_ELEM = 4
_QUANT_VEC_OPS_PER_GROUP = 3


def _build_activation_quantizer_op(
    op, meta, input_value, conversion_input,
    rows, cols, shape_rows, expected_rows, read_dtype, output_dtype, read_bytes,
):
    """Materialize one explicit dynamic activation-quantization op with audit metadata."""
    output = expected_rows * cols * dtype_bytes(output_dtype) + meta["activation_scale_bytes"]
    groups = expected_rows * math.ceil(cols / meta["activation_group_size"])
    # Per-group absolute maximum, scale construction, rescale and cast.
    vector = _QUANT_VEC_OPS_PER_ELEM * expected_rows * cols - groups + _QUANT_VEC_OPS_PER_GROUP * groups
    quant_meta = {
        "output_format": output_dtype,
        "primary_output": "payload",
        **{key: meta[key] for key in (
            "activation_group_size", "activation_scale_shape",
            "activation_scale_format", "activation_scale_bytes")},
        **{key: meta[key] for key in ("structure_block", "structure_role",
            "graph_active_query_rows", "graph_physical_query_rows") if key in meta},
    }
    if meta.get("input_conversion_subgraphs"):
        quant_meta["structure_subgraph_memberships"] = meta["input_conversion_subgraphs"]
    quantized = vector_op(
        op_id=op.op_id + ".quantize", deps=op.deps, stage=op.stage, layer=op.layer,
        requests=op.requests, elements=rows * cols, ops_per_element=0,
        vector_ops_override=vector, dtype=read_dtype, family="quantize",
        phase=op.phase, recipe="dynamic_quantize", shape=(shape_rows, cols),
        read_bytes_override=read_bytes,
        write_bytes_override=output, returns=("activation_scales",),
        metadata=tuple(quant_meta.items()),
    )
    quantized = replace(quantized, stream=op.stream)
    outputs = typed_outputs(quantized)
    quant_meta = dict(quantized.metadata)
    audit = {
        "kind": "activation_materialization",
        "replaces_work": True, "replaces_allocation": True,
        "replaced_occurrences": (),
        "replacement_occurrence": quantized.op_id,
        "work": {"mte2_bytes": quantized.mte2_bytes,
                 "mte3_bytes": quantized.mte3_bytes,
                 "hbm_bytes": quantized.hbm_bytes,
                 "vector_ops": quantized.vector_ops,
                 "flops": quantized.flops},
        "allocations": {"inserted": (quantized.op_id,),
                        "materialized": tuple(value["output"] for value in outputs)},
        "external_outputs": (),
        "external_consumers": (),
        "events": {"deps": list(quantized.deps),
                   "stream": quantized.stream or "main",
                   "outputs": list(quantized.returns)},
        "capture": capture_fusion_overlap((quantized,), kind="activation")["capture"],
        "overlap": capture_fusion_overlap((quantized,), kind="activation")["overlap"],
        "capture_fusion_overlap_separate": True,
        "typed_inputs": (conversion_input,),
        "typed_outputs": outputs,
        "typed_roles": merge_typed_roles(op, quantized),
        "output_ports": tuple(
            {"output": value["output"], "dtype": value["dtype"],
             "role": value["role"]} for value in outputs),
        "field_dispositions": (
            field_disposition("activation.input", "consume", op.op_id,
                              "read once by grouped dynamic quantization"),
            field_disposition("activation.payload", "rewrite", quantized.op_id,
                              "low-precision payload materialized"),
            field_disposition("activation.scales", "rewrite", quantized.op_id,
                              "scale output is an independent value"),
            field_disposition("activation.group_size", "consume", op.op_id,
                              "grouped amax and scale construction"),
            field_disposition("matrix.activation_operand", "rewrite", quantized.op_id,
                              "consumer edge is rebound to the payload port"),
        ),
        "materialization": {
            "kind": "implicit_activation_conversion",
            "inserted_occurrence": quantized.op_id,
            "rewired_consumer": op.op_id,
            "replaces_implicit_conversion": True,
            "outputs": tuple(value["output"] for value in outputs),
        },
    }
    append_audit(quant_meta, kind="activation_materialization",
                 op_id=quantized.op_id, boundary=audit,
                 layer=quantized.layer, stage=quantized.stage,
                 block=quant_meta.get("structure_block"),
                 role=quant_meta.get("structure_role"))
    quantized = replace(quantized, metadata=tuple(quant_meta.items()))
    old_producer = input_value.get("producer") or (op.deps[0] if op.deps else "")
    old_output = input_value.get("output") or "output"
    return add_input_ports(quantized, ({
        "op": old_producer, "output": old_output,
        "source_op": old_producer},))


def activation_quantization(ops, source_dtype):
    result, conversions, positions = [], {}, {}
    outputs_by_id = {}
    for op in ops:
        try:
            outputs_by_id[op.op_id] = produced_values(op)
        except ModelingError:
            outputs_by_id[op.op_id] = ()
    for op in ops:
        meta = dict(op.metadata)
        op, meta, is_float_matmul = _clean_float_matmul_stale_scales(op, meta)
        if (is_float_matmul or op.plan_required or meta.get("program_kind") != "matmul"
                or not meta.get("activation_scale_bytes")
                or meta.get("activation_producer") in {
                    "explicit_transport_quantization", "explicit_routing_quantization",
                    "explicit_quantization"}):
            # Selected callers or an earlier pass already produced this
            # low-precision payload and scales, or the MatMul consumes FLOAT
            # activations directly (never insert DynamicQuant/DynamicMxQuant).
            result.append(op)
            continue
        rows, _, cols = op.local_shape
        expected_rows = meta.get("expected_rows", rows)
        shape_rows = int(math.ceil(expected_rows)) if expected_rows > 0 else 0
        output_dtype = meta["activation_format"]
        inputs = producer_input_values(op, outputs_by_id, source_dtype)
        if not inputs:
            raise ModelingError("activation_quantization_requires_typed_operand:" + op.op_id)
        input_value = inputs[0]
        read_dtype = str(input_value["dtype"])
        # A conversion has its own access plan.  It inherits representation,
        # not the matrix's repeats; the matrix repeats move to the payload.
        storage_shape = tuple(input_value.get("storage_shape") or ())
        logical_shape = tuple(input_value.get("logical_shape") or ())
        if (storage_shape and logical_shape and storage_shape != logical_shape
                and expected_rows == storage_shape[0]):
            read_bytes = float(expected_rows * cols * dtype_bytes(read_dtype))
        else:
            read_bytes = input_value.get("base_read_bytes")
            if read_bytes is None:
                read_bytes = expected_rows * cols * dtype_bytes(read_dtype)
        conversion_input = {**input_value, "read_bytes": read_bytes,
                            "repeats": 1, "access_shape": list(
                                input_value.get("access_shape")
                                or input_value.get("logical_shape") or [])}
        # The cache key carries the complete conversion contract.  A new
        # batch/route/layer/phase must not reuse a conversion bound to another
        # live producer merely because its element count is equal.
        layout = input_value.get("layout") or {}
        signature = (
            op.deps, op.stage, op.phase, op.layer, op.requests, op.stream,
            rows, cols, op.dtype, source_dtype, read_dtype, output_dtype,
            meta["activation_group_size"], meta["activation_scale_shape"],
            meta["activation_scale_format"], expected_rows,
            input_value.get("producer"), input_value.get("output"),
            tuple(layout.get("strides", ())) if isinstance(layout, dict) else (),
            layout.get("offset", 0) if isinstance(layout, dict) else 0,
            tuple(layout.get("storage_shape", ())) if isinstance(layout, dict) else (),
            input_value.get("state_version"), input_value.get("binding"),
            input_value.get("binding_name"), read_bytes,
        )
        if signature not in conversions:
            quantized = _build_activation_quantizer_op(
                op, meta, input_value, conversion_input,
                rows, cols, shape_rows, expected_rows, read_dtype, output_dtype, read_bytes,
            )
            result.append(quantized)
            conversions[signature] = quantized.op_id
            positions[quantized.op_id] = len(result) - 1
        elif meta.get("input_conversion_subgraphs"):
            index = positions[conversions[signature]]
            quantized = result[index]
            quant_meta = dict(quantized.metadata)
            quant_meta["structure_subgraph_memberships"] = tuple(dict.fromkeys((
                *quant_meta.get("structure_subgraph_memberships", ()),
                *meta["input_conversion_subgraphs"],
            )))
            result[index] = replace(quantized, metadata=tuple(quant_meta.items()))
        old_producer = input_value.get("producer") or (op.deps[0] if op.deps else "")
        old_output = input_value.get("output") or "output"
        consumer_meta = dict(op.metadata)
        for key in ("input_repeats", "operand_read_bytes"):
            mapping = consumer_meta.get(key)
            if isinstance(mapping, dict):
                moved = dict(mapping)
                for old_key in (old_producer, old_output):
                    if old_key in moved:
                        moved["payload"] = moved.pop(old_key)
                consumer_meta[key] = moved
        consumer_meta["activation_producer"] = "explicit_quantization"
        retained_deps = tuple(dict.fromkeys((
            conversions[signature],
            *(dep for dep in op.deps if dep != old_producer),
        )))
        consumer = replace(op, deps=retained_deps,
                           metadata=tuple(consumer_meta.items()))
        existing = [entry for entry in input_ports(op)
                    if entry.get("op") != old_producer]
        new_ports = [{"op": conversions[signature], "output": "payload",
                      "source_op": old_producer}]
        if meta.get("activation_scale_bytes"):
            new_ports.append({"op": conversions[signature],
                              "output": "activation_scales",
                              "source_op": old_producer})
        consumer = set_input_ports(
            consumer, tuple(existing + new_ports))
        result.append(consumer)
    return result


NO_WORK = 0
LOCAL_REDUCTION_SHARDS = 1
NO_PORTS: dict = {}
COMPLETE_LOCAL_REDUCTION = "complete_local"
SCORE_RECIPES = frozenset({"index_scores", "batch_prefix_indexer"})


def online_indexer_topk(ops, source_dtype):
    """Opt-in algorithm; not an assertion about a CANN binary's workspace."""
    del source_dtype
    by_id, users = {item.op_id: item for item in ops}, users_map(ops)
    replacements, aliases, removed = {}, {}, set()
    for topk in ops:
        if (topk.recipe != "index_topk" or topk.plan_required
                or len(topk.deps) != LOCAL_REDUCTION_SHARDS):
            continue
        score = by_id.get(topk.deps[NO_WORK])
        if (score is None or score.plan_required
                or score.recipe not in SCORE_RECIPES
                or users[score.op_id] != [topk.op_id]
                or score.stage != topk.stage or score.stream != topk.stream):
            continue
        metadata = dict(score.metadata)
        if (metadata.get("index_score_shards") != LOCAL_REDUCTION_SHARDS
                or metadata.get("index_context_partitions") != LOCAL_REDUCTION_SHARDS
                or metadata.get("index_candidate_filter")
                or metadata.get("index_head_reduction") != COMPLETE_LOCAL_REDUCTION
                or metadata.get("graph_segment")
                != dict(topk.metadata).get("graph_segment")):
            continue
        score_bytes = float(score.mte3_bytes)
        if score_bytes != float(topk.mte2_bytes):
            continue
        hbm = score.hbm_bytes + topk.hbm_bytes - score_bytes - topk.mte2_bytes
        if hbm < NO_WORK:
            continue
        matrix = {}
        for item in (score, topk):
            work = dict(item.matrix_flops) or ({item.dtype: item.flops}
                                               if item.flops else {})
            for dtype, amount in work.items():
                matrix[dtype] = matrix.get(dtype, NO_WORK) + amount
        fused = replace(
            topk, deps=score.deps, family="indexer", recipe="index_online_topk",
            dtype=score.dtype, flops=score.flops + topk.flops,
            matrix_flops=tuple(sorted(matrix.items())),
            vector_ops=score.vector_ops + topk.vector_ops,
            hbm_bytes=hbm, mte2_bytes=score.mte2_bytes,
            mte3_bytes=topk.mte3_bytes,
            metadata=merge_meta(score, topk, extra=(
                ("score_materialization", "analytical_online_ub"),
                ("native_binary_claimed", False),
                ("output_format", "int32"),
                ("removed_score_roundtrip_bytes", score_bytes + topk.mte2_bytes),
            )))
        replacements[topk.op_id] = fused
        aliases[score.op_id] = topk.op_id
        removed.add(score.op_id)
    if not replacements:
        return list(ops)
    return rewire_replacements(
        ops, replacements=replacements,
        aliases={**{key: key for key in replacements}, **aliases},
        removed=removed, ports=NO_PORTS)


LOWERING_PASSES = {
    "activation_quantization": activation_quantization,
    "norm_quant": norm_quant,
    "residual_norm": residual_norm,
    "indexer_online_topk": online_indexer_topk,
    "mhc_boundary_pr": partial(mhc_boundary_fusion_overlap,
                               max_rows=MHC_DEFAULT_CUTOFF_ROWS,
                               require_captured=True),
    "mhc_boundary_ideal": partial(mhc_boundary_fusion_overlap,
                                  max_rows=0, require_captured=False),
    "activation_quant": activation_quant_fusion,
    "gmm_swiglu_quant": gmm_swiglu_quant_fusion,
    "qkv_norm_rope": qkv_norm_rope_fusion,
    "kda_in_kernel_l2norm": kda_in_kernel_l2norm,
    "gdn_projection_overlap": gdn_projection_overlap,
    "moe_tail_residual": moe_tail_residual_fusion,
    "tp_mc2_overlap": tp_mc2_overlap_fusion,
}


def insert_representations(ops, runtime, source_dtype):
    """Insert representation/source nodes before the one actual partition."""
    inserted = False
    result = tuple(ops)
    for name in runtime.lowering_passes:
        if name == "activation_quantization":
            result = tuple(activation_quantization(result, source_dtype))
            inserted = True
    return result, inserted


def _resolve_runtime_arch_family(runtime, machine=None) -> str:
    """Resolve declared Ascend architecture family (``a2``/``a3``/``a5`` or ``""``)."""
    candidates: list[object] = []
    if machine is not None:
        if isinstance(machine, Mapping):
            candidates.extend((machine.get("arch_family"), machine.get("architecture"), machine.get("sku")))
        else:
            candidates.extend((
                getattr(machine, "arch_family", None),
                getattr(machine, "architecture", None),
                getattr(machine, "sku", None),
            ))
    meta = dict(getattr(runtime, "metadata", ()) or ()) if runtime is not None else {}
    candidates.append(meta.get("arch_family"))
    va_prof = meta.get("va_profile")
    if isinstance(va_prof, Mapping):
        candidates.extend((va_prof.get("hardware_arch"), va_prof.get("sku")))
    for raw in candidates:
        low = str(raw or "").strip().lower()
        if not low:
            continue
        if low in {"a5", "arch35", "dav_3510"} or low.startswith(("ascend950", "ascend910_95")):
            return "a5"
        if low in {"a3", "arch22"} or low.startswith("ascend910_93"):
            return "a3"
        if low in {"a2", "arch20"} or low.startswith("ascend910b"):
            return "a2"
    return ""


def _validate_hccl_arch_compatibility(runtime, machine=None) -> None:
    """Reject explicit hardware CCU collective bindings on non-CCU architectures."""
    bindings = (getattr(runtime, "kernels", None) or {}).get("hccl", {})
    if not isinstance(bindings, Mapping) or not bindings:
        return
    arch = _resolve_runtime_arch_family(runtime, machine=machine)
    if arch not in {"a2", "a3"}:
        return
    for collective, raw in bindings.items():
        if not isinstance(raw, Mapping):
            continue
        expansion = str(raw.get("expansion") or "").strip().upper()
        if expansion.startswith("CCU"):
            raise ModelingError(
                f"hccl_ccu_unsupported_on_arch:{arch.upper()}:{collective}:{expansion}"
            )


def lower_implementations(ops, runtime, source_dtype, *, passes=None, resource_fusion=True,
                          local_tokens=None, replay_scope=None, capture_state=None,
                          skip_passes=(), preactivated=False, machine=None,
                          feature_plan: ResolvedFeaturePlan | None = None):
    from .program.implementation_audit import capture_partition
    from .program.implementation_registry import lower_operators, select

    bindings = runtime.kernels.get("lowerings", {})
    from mindie_agent.sim.prediction.operators.mx_quant_matrix.family_shared_quant import (
        lower_shared_experts,
    )
    # Bind explicitly selected kernels before generic fusion can erase them.
    # A fused-family selection binds after that family is actually produced.
    ops = lower_operators(ops, bindings)
    from mindie_agent.sim.prediction.operators.moe_routing.family_moe_init import (
        apply as apply_moe_init,
    )
    ops = apply_moe_init(ops, bindings, runtime)
    consumers, external_output = _norm_quant_domain(runtime.kernels)
    registry = {**LOWERING_PASSES, "norm_quant": partial(
        norm_quant, consumers=consumers, external_output=external_output),
        **(passes or {})}
    activation_quantized = bool(preactivated)
    native = select(bindings, "native_fusion")
    native_roles = set(native.options.get("roles", ())) if native else set()
    enable_compile = bool(getattr(runtime, "enable_torch_compile", True))
    enable_npugraph_ex = bool(
        enable_compile and getattr(runtime, "enable_npugraph_ex", True)
    )
    rt_meta = dict(getattr(runtime, "metadata", ()) or ())
    qkv_fx_only = rt_meta.get("qkv_norm_rope_mode") == "fx"
    lowering_passes = tuple(runtime.lowering_passes)
    for pass_index, name in enumerate(lowering_passes):
        if name in skip_passes:
            continue
        if name in TORCH_COMPILE_PASSES and not enable_compile:
            continue
        if name in NPUGRAPH_EX_PASSES and not enable_npugraph_ex:
            continue
        if name == "qkv_norm_rope" and qkv_fx_only and not enable_npugraph_ex:
            continue
        excluded_roles = NATIVE_EXCLUSION_ROLES.get(name)
        excluded = (_native_group_members(ops, excluded_roles & native_roles)
                    if excluded_roles else frozenset())
        activation_quantized |= name == "activation_quantization"
        if name == "norm_quant":
            state = (capture_state if capture_state is not None
                     else capture_partition(ops, runtime, replay_scope))
            transformed = norm_quant(
                ops, source_dtype, consumers=consumers,
                external_output=external_output, capture_state=state)
        elif name == "residual_norm":
            state = (capture_state if capture_state is not None
                     else capture_partition(ops, runtime, replay_scope))
            transformed = residual_norm(ops, source_dtype, capture_state=state)
        elif excluded:
            transformed = _rewrite_outside_native_groups(
                registry[name], ops, source_dtype, excluded)
        else:
            transformed = registry[name](ops, source_dtype)
        # Defer rmsnorm_quant native binding until a pending residual_norm pass
        # has had a chance to fuse Add + RmsNormDynamicMxQuant into one op.
        pending_residual = (
            "residual_norm" in lowering_passes[pass_index + 1:]
            and "residual_norm" not in skip_passes
            and ("residual_norm" not in TORCH_COMPILE_PASSES or enable_compile)
        )
        step_bindings = (
            {key: value for key, value in bindings.items() if key != "rmsnorm_quant"}
            if (pending_residual and "rmsnorm_quant" in bindings)
            else bindings
        )
        ops = lower_operators(transformed, step_bindings,
                              activation_quantized=activation_quantized)
        if capture_state is not None:
            generated = capture_partition(ops, runtime, replay_scope)
            if generated:
                for identifier, value in generated.items():
                    capture_state.setdefault(identifier, value)
    from mindie_agent.sim.prediction.sharding.context_parallel import rewrite_quantized_allreduce
    ops = rewrite_quantized_allreduce(ops, runtime, source_dtype)
    ops = lower_operators(ops, bindings, activation_quantized=activation_quantized, final=True)
    ops = lower_shared_experts(ops, bindings)
    grouped_int8 = select(bindings, "grouped_int8_caller")
    if grouped_int8:
        ops = grouped_int8.module.lower(ops, bindings)
    from mindie_agent.sim.prediction.operators.moe_routing.moe_group_list import (
        lower as lower_group_list,
    )
    ops = lower_group_list(ops, bindings)
    wrapper = select(bindings, "matrix_wrapper")
    if wrapper:
        ops = wrapper.module.apply_matrix_wrapper(
            ops, wrapper, runtime, local_tokens=local_tokens)
    mx_matrix = select(bindings, "mx_matrix")
    if mx_matrix:
        ops = mx_matrix.module.apply(ops, mx_matrix, local_tokens=local_tokens)
    _validate_hccl_arch_compatibility(runtime, machine=machine)
    from mindie_agent.sim.prediction.operators.collectives.hccl_graph import lower as lower_hccl
    ops = lower_hccl(ops, runtime, source_dtype)
    return apply_resource_fusion(
        ops, runtime, local_tokens=local_tokens, feature_plan=feature_plan,
    ) if resource_fusion else tuple(ops)


def apply_resource_fusion(
    ops, runtime, *, local_tokens=None, public_outputs=(),
    feature_plan: ResolvedFeaturePlan | None = None,
):
    from .operators.hyper_connections.native_fusion import lower_native_fusions
    from .program.implementation_registry import select

    bindings = runtime.kernels.get("lowerings", {})
    native = select(bindings, "native_fusion")
    metadata = dict(runtime.metadata)
    role = metadata.get("deployment_role") or metadata.get("single_spine", {}).get("deployment_mode")
    mla_enabled = feature_plan.fusions.mla_prolog_enabled if feature_plan is not None else role != "pd_prefill"
    suppressed_roles = {"mla_prolog"} if not mla_enabled or local_tokens == 0 else set()
    if native and suppressed_roles.intersection(native.options.get("roles", ())):
        options = dict(native.options)
        roles = tuple(name for name in options["roles"] if name not in suppressed_roles)
        if not roles:
            return tuple(ops)
        options["roles"] = roles
        for key in ("program_profiles", "program_options", "traffic_profile"):
            if isinstance(options.get(key), dict):
                options[key] = {name: value for name, value in options[key].items()
                                if name not in suppressed_roles}
        lowerings = {**bindings, "native_fusion": {"implementation": native.name, "options": options}}
        runtime = replace(runtime, kernels={**runtime.kernels, "lowerings": lowerings})
    return tuple(lower_native_fusions(ops, runtime, local_tokens=local_tokens, public_outputs=public_outputs))


def lower_implementations_with_capture(ops, runtime, source_dtype, *,
                                        replay_scope=None, capture_state=None,
                                        **kwargs):
    """Return the lowered ops and the complete capture state.

    The state includes identifiers created by representation insertion
    (for example a quantizer), so a public body entry must consume this return
    instead of copying an older pre-insertion mapping.
    """
    state = dict(capture_state) if capture_state is not None else {}
    lowered = lower_implementations(
        ops, runtime, source_dtype, replay_scope=replay_scope,
        capture_state=state, **kwargs)
    return lowered, state
