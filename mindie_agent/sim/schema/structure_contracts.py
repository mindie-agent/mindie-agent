# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared tensor contracts for declared operator structures.

[Role] Describe shape/dtype/representation contracts independently of latency.
[Invariants] Contracts preserve the native ABI and declared conditions. A tensor
  match does not establish a vendor implementation, layer identity or timing.
  Each projected value keeps its own dtype/layout/quant/attrs. Unsupported or
  absent descriptors become named gaps; no measured shape gates recognition.
[Timeouts & Locks] Bounded per-operator metadata arithmetic; no I/O or locks.
[Side-Effect Policy] Pure records; no profiler dependency or device contexts.
"""
from __future__ import annotations

import math

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from .common import ModelingError
from .structure_native import (
    ABSENT_TENSOR,
    NULL,
    Contract,
    Shape,
    StructureOperator,
    WireFields,
    WireValue,
    add_rmsnorm_bias_contract,
    attention_contract,
    cache_contract,
    gated_norm_contract,
    gemma_norm_contract,
    layer_norm_contract,
    matrix_comparison_scope,
    matrix_contract,
    transpose_batchmatmul_contract,
    wire_array,
    wire_field,
    wire_int,
    wire_shape,
    wire_text,
    wire_truth,
)
from .structure_values import typed_values as typed_values

GDN_KINDS = {"gdn_prepare": "ChunkGatedDeltaRuleFwdPrepare",
             "gdn_state": "ChunkFwdH", "gdn_output": "ChunkFwdO"}
DEFAULT_GDN_CHUNK_TOKENS = 64
GDN_QKV_OPERAND_COUNT = 3
GDN_PREPARE_BF16_OUTPUTS = 5
GDN_PREPARE_FP32_OUTPUTS = 3
GDN_OUTPUT_BF16_INPUTS = 4
GDN_GATING_RANK = 2
GDN_GATING_DTYPES = frozenset({"bf16", "fp16", "fp32"})
GDN_GATING_FUSED_IMPLEMENTATION = "ascend_gdn_fused_gating"
GDN_GATING_NATIVE_KINDS = frozenset({"", "fused_gdn_gating_kernel"})
GDN_GATING_FP32_A_LOG_SOURCES = frozenset({
    GDN_GATING_FUSED_IMPLEMENTATION,
    "ascend_gdn_decode_gating",
    "fused_gdn_gating",
    "fused_gdn_gating_fp32_call",
})
GDN_GATING_BETA_TAGS = {
    "bf16_beta": "bf16",
    "fp16_beta": "fp16",
    "fp32_beta": "fp32",
}
#: Fused native cache epilogs keep the active cache-store tensor boundary.
CACHE_STORE_FAMILIES = frozenset({
    "cache_store", "kv_compress_epilog", "indexer_quant_cache", "kv_cache_write",
})


def quant_contract(op: StructureOperator) -> Slot[Contract]:
    shape, family = op.local_shape, op.family
    if op.matrix.mc2_unfused_storage.present:
        shape = wire_shape(op.precision.physical_shape).value_or(())
        if shape != op.padded_shape:
            return EMPTY_SLOT
    if len(shape) != 2:
        return EMPTY_SLOT
    source, output, scale_dtype = (
        op.precision.input_format, op.precision.output_format, op.precision.activation_scale_format)
    declared_scale_shape = wire_shape(op.precision.activation_scale_shape)
    if source is NULL or output is NULL or scale_dtype is NULL or not declared_scale_shape.present:
        return EMPTY_SLOT
    scale_shape = declared_scale_shape.value
    if output == "int8" and scale_dtype == "fp32" and scale_shape == (shape[0],):
        x, y, scale = (shape, source, "ND"), (shape, output, "ND"), (scale_shape, scale_dtype, "ND")
        if family == "quantize":
            return Slot.of(("dynamic_quant_active", "DynamicQuant", x, y, scale))
        if family == "add_rmsnorm_quant" and op.norm.norm_has_weight is True:
            if op.norm.norm_weight_offset not in (NULL, 0.0):
                return EMPTY_SLOT
            gamma = ((shape[-1],), source, "ND")
            affine = gamma if wire_truth(op.norm.norm_has_bias) else ABSENT_TENSOR
            return Slot.of(("add_rmsnorm_dynamic_quant_active", "AddRmsNormDynamicQuant",
                    (x, x, gamma, affine), (y, x, scale)))
        return EMPTY_SLOT
    if output != "fp8_e4m3" or scale_dtype != "fp8_e8m0":
        return EMPTY_SLOT
    if family == "rmsnorm_quant":
        if (op.norm.norm_has_weight is not True or wire_truth(op.norm.norm_weight_offset)
                or shape[-1] % 64 or scale_shape != (shape[0], shape[-1] // 64, 2)):
            return EMPTY_SLOT
        return Slot.of(("rmsnorm_mxquant_active", "RmsNormDynamicMxQuant",
                (shape, source, "ND"), ((shape[-1],), source, "ND"),
                (shape, output, "ND"), (scale_shape, scale_dtype, "NCL")))
    kind = "DynamicMxQuant" if family == "quantize" else "AddRmsNormDynamicMxQuant"
    return Slot.of((kind, shape, source, output, scale_shape, scale_dtype))


def _gdn_head_dim(primary: WireValue, legacy: WireValue) -> WireValue:
    if primary is not NULL:
        return primary
    return legacy if legacy is not NULL else 128


def gdn_contract(op: StructureOperator) -> Slot[Contract]:
    """Pinned native ABI shapes; flags still require independent caller evidence."""
    lengths = wire_shape(op.recurrent.lengths).value
    heads, keys = wire_int(op.recurrent.heads), wire_int(op.recurrent.key_heads)
    inputs: tuple[Shape, ...]
    outputs: tuple[Shape, ...]
    tokens = sum(lengths)
    dk = wire_int(_gdn_head_dim(op.recurrent.head_dim_k, op.recurrent.dk))
    dv = wire_int(_gdn_head_dim(op.recurrent.head_dim_v, op.recurrent.dv))
    chunk = wire_int(op.recurrent.chunk) if wire_truth(op.recurrent.chunk) else DEFAULT_GDN_CHUNK_TOKENS
    chunks = sum(math.ceil(length / chunk) for length in lengths)
    qk, v = (1, keys, tokens, dk), (1, heads, tokens, dv)
    g, cu, ci = (1, heads, tokens), (len(lengths) + 1,), (chunks * 2,)
    h = (1, heads, chunks, dk, dv)
    gate_dtype = op.recurrent.gate_dtype
    beta_dtype = op.recurrent.beta_dtype if op.recurrent.beta_dtype is not NULL else gate_dtype
    family = op.family
    if family == "gdn_prepare":
        inputs = (qk, qk, v, g, g, cu, ci)
        outputs = (g, (1, heads, tokens, dk), v, (1, heads, tokens, chunk),
                   qk, qk, (1, keys, tokens), (1, keys, tokens), g)
        ins = ("bf16",) * GDN_QKV_OPERAND_COUNT + (gate_dtype, beta_dtype) + ("int64",) * 2
        outs = ("fp32",) + ("bf16",) * GDN_PREPARE_BF16_OUTPUTS + ("fp32",) * GDN_PREPARE_FP32_OUTPUTS
    elif family == "gdn_state":
        initial = ((len(lengths), heads, dv, dk) if op.recurrent.state_v_first is True
                   else (len(lengths), heads, dk, dv))
        inputs = (qk, (1, heads, tokens, dk), v, g, initial, cu, ci)
        outputs = (h, v, (len(lengths) * heads * dk * dv,))
        ins = ("bf16",) * GDN_QKV_OPERAND_COUNT + (gate_dtype, "fp32") + ("int64",) * 2
        outs = ("bf16", "bf16", "fp32")
        if op.recurrent.use_initial_state is not True or op.recurrent.output_final_state is not True:
            return EMPTY_SLOT
    else:
        inputs, outputs = (qk, qk, v, h, g, cu, ci), ((tokens * heads * dv,),)
        ins = ("bf16",) * GDN_OUTPUT_BF16_INPUTS + (gate_dtype,) + ("int64",) * 2
        outs = ("bf16",)
    return Slot.of((GDN_KINDS[family], inputs, outputs, ins, outs))


def gdn_gating_contract(op: StructureOperator) -> Slot[Contract]:
    """Emit declared GDN gating operand and result precisions matching observed ABI."""
    native_kind = wire_text(op.native.native_kind)
    if native_kind not in GDN_GATING_NATIVE_KINDS:
        return EMPTY_SLOT
    shape = op.local_shape
    if len(shape) != GDN_GATING_RANK or min(shape) <= 0:
        return EMPTY_SLOT
    a_dtype = wire_text(op.recurrent.a_dtype) or wire_text(op.precision.input_format) or op.dtype
    recurrent = op.recurrent
    out_dtypes = recurrent.output_dtypes
    outputs_tag = tuple(wire_text(tag) for tag in wire_array(op.recurrent.outputs))
    tagged_beta = next(
        (GDN_GATING_BETA_TAGS[tag] for tag in outputs_tag if tag in GDN_GATING_BETA_TAGS),
        "",
    )
    declared_beta = wire_text(recurrent.beta_dtype)
    output_beta = wire_text(wire_field(out_dtypes, "beta"))
    b_dtype = wire_text(recurrent.b_dtype) or declared_beta or output_beta or tagged_beta or a_dtype
    beta_dtype = output_beta or declared_beta or tagged_beta or b_dtype
    source_name = wire_text(wire_field(op.values.native_source, "name"))
    impl_name = wire_text(wire_field(op.native.implementation_binding, "implementation"))
    a_log_dtype = wire_text(op.recurrent.a_log_dtype) or wire_text(op.recurrent.legacy_a_log_dtype)
    if not a_log_dtype:
        if (source_name not in GDN_GATING_FP32_A_LOG_SOURCES
                and impl_name not in GDN_GATING_FP32_A_LOG_SOURCES
                and "fp32_decay" not in outputs_tag
                and not native_kind):
            raise ModelingError("gdn_gating_a_log_dtype_required")
        a_log_dtype = "fp32"
    g_dtype = wire_text(wire_field(out_dtypes, "g")) or wire_text(op.recurrent.decay_dtype)
    if not g_dtype:
        if "fp32_decay" not in outputs_tag:
            raise ModelingError("gdn_gating_decay_dtype_required")
        g_dtype = "fp32"
    fused_gating = (
        wire_truth(op.recurrent.has_dt_bias)
        or impl_name == GDN_GATING_FUSED_IMPLEMENTATION
        or source_name == GDN_GATING_FUSED_IMPLEMENTATION
    )
    default_dt_bias = "fp32" if fused_gating else ""
    dt_bias_dtype = wire_text(op.recurrent.dt_bias_dtype) or default_dt_bias
    checked = [a_log_dtype, a_dtype, b_dtype]
    if dt_bias_dtype:
        checked.append(dt_bias_dtype)
    if any(dtype not in GDN_GATING_DTYPES for dtype in checked):
        return EMPTY_SLOT
    if g_dtype != "fp32" or beta_dtype != b_dtype:
        return EMPTY_SLOT
    head_shape = (shape[-1],)
    input_slots: tuple[tuple[Shape, str, str], ...] = (
        (head_shape, a_log_dtype, "ND"),
        (shape, a_dtype, "ND"),
        (shape, b_dtype, "ND"),
    )
    if dt_bias_dtype:
        input_slots += ((head_shape, dt_bias_dtype, "ND"),)
    out_shape = (1, *shape)
    output_slots = ((out_shape, g_dtype, "ND"), (out_shape, beta_dtype, "ND"))
    return Slot.of(("gdn_gating", shape, input_slots, output_slots))


def conv_contract(op: StructureOperator) -> Slot[Contract]:
    """Active FN descriptors; full cache capacity and values are not inferred."""
    lengths = wire_shape(op.recurrent.lengths).value
    tokens, dim, width = sum(lengths), wire_int(op.recurrent.dim), wire_int(op.recurrent.width)
    batch = len(lengths)
    has_conv_states = wire_field(op.recurrent.dispatch, "has_conv_states")
    state = wire_truth(op.recurrent.state_history_slots) and (
        wire_truth(op.recurrent.state_rows) if op.recurrent.state_rows is not NULL else wire_truth(has_conv_states)
    )
    cache, flags = op.recurrent.cache_indices is not NULL, op.recurrent.has_initial_state is not NULL
    shapes = ((tokens, dim), (width, dim), (dim,) if op.precision.bias else (),
              (op.recurrent.state_history_slots, dim) if state else (),
              (batch + 1,), (batch,) if cache else (), (batch,) if flags else ())
    declared_dtypes = op.recurrent.index_dtypes
    state_dtype = wire_text(op.recurrent.state_dtype) or op.recurrent.dtype
    dtypes = (op.recurrent.dtype, op.recurrent.dtype, op.recurrent.dtype if op.precision.bias else NULL,
              state_dtype if state else NULL, declared_dtypes["query_start_loc"],
              declared_dtypes["cache_indices"] if cache else NULL,
              declared_dtypes["has_initial_state"] if flags else NULL)
    return Slot.of(("CausalConv1d", shapes, ((tokens, dim),), dtypes, (op.recurrent.dtype,)))


def short_conv_active_contract(op: StructureOperator) -> Slot[Contract]:
    """Source caller's active tensors, without inventing its native index ABI."""
    shape = op.local_shape
    if (op.phase != "decode" or len(shape) != 2
            or op.recurrent.caller_implementation != "ascend_gdn_decode"):
        return EMPTY_SLOT
    history = op.recurrent.state_history_slots
    if not isinstance(history, int) or not history:
        return EMPTY_SLOT
    dtype, dim = op.dtype, shape[-1]

    def tensor(dims: Shape) -> tuple[Shape, str, str]:
        return dims, dtype, "ND"

    return Slot.of(("causal_conv1d_active", "CausalConv1d", tensor(shape),
            tensor((wire_int(op.recurrent.kernel_width), dim)),
            tensor((dim,)) if op.precision.bias else ABSENT_TENSOR,
            tensor((history, dim)), tensor(shape)))


def _recurrent_state_dtype(op: StructureOperator) -> Slot[str]:
    state_dtype = wire_text(op.recurrent.state_dtype)
    if (op.dtype == "bf16" and state_dtype in {"bf16", "fp32"}
            and op.recurrent.state_element_bytes == {"bf16": 2, "fp32": 4}[state_dtype]):
        return Slot.of(state_dtype)
    return EMPTY_SLOT


def _is_gated_norm(op: StructureOperator) -> bool:
    return op.norm.gate_present is True and op.norm.norm_kind == "rmsnorm"


def comparison_scope(op: StructureOperator) -> str | WireFields:
    family = op.family
    if wire_truth(op.norm.native_norm_kind):
        return ("selected_native_normalization_tensor_boundary; explicit_caller_beta_and_external_gamma_shift; "
                "scalar_values_and_capture_checkpoint_identity_not_established; "
                + wire_text(op.norm.norm_auxiliary_scope))
    if op.source_boundary == "call":
        return "source_call; expand_to_kernel_boundaries_before_tensor_comparison"
    if op.native.native_tensor_view.kind == "transpose_batchmatmul":
        return ("canonical_batch_matrix_geometry_and_operand_precision; "
                "physical_permutation_and_native_dispatch_not_compared")
    if op.native.native_tensor_view.kind == "quant_lightning_indexer_v2":
        return ("quantized_query_weights_scales_cache_head_and_indices_shape_dtype; "
                "cache_capacity_blocksize_sequence_metadata_values_and_scalar_modes_not_compared; "
                "no_dispatch_or_occurrence_proof")
    if op.native.program_kind == "matmul":
        return matrix_comparison_scope(op)
    if family == "layernorm":
        return ("active_input_affine_and_primary_output_descriptors; "
                "mean_rstd_auxiliary_outputs_epsilon_and_dispatch_not_compared")
    if _is_gated_norm(op):
        if op.recurrent.recurrent_attention_kind == "kda":
            return ("active_gated_norm_rows_width_weight_dtype_and_format; "
                    "leading_tensor_axes_epsilon_activation_residual_bias_and_auxiliary_stats_not_compared; "
                    "no_kernel_implementation_or_occurrence_proof")
        return ("native_tensor_abi; norm_kind_grouping_weight_gate_declared; "
                "epsilon_gate_activation_and_norm_order_not_observed")
    if family == "rmsnorm" and op.norm.norm_weight_offset == 1.0:
        return ("native_tensor_abi; gemma_weight_offset_declared_from_model_source; "
                "epsilon_and_weight_values_not_observed")
    if op.native.attention_tensor_view.kind in {
        "indexed_latent", "shared_kv",
    }:
        return ("active_query_output_and_cache_head_descriptors; "
                "cache_capacity_page_size_sequence_and_index_tensors_sink_and_dispatch_not_compared; "
                "no_kernel_implementation_or_occurrence_proof")
    if op.native.attention_tensor_view.kind == "paged_gqa":
        return {
            "comparison_scope": "active_paged_attention_tensor_descriptors",
            "basis": "independently_declared_paged_GQA_storage_and_query_geometry",
            "compared": ["native_operator_type", "query_shape_dtype_format",
                         "cache_block_size_packed_row_width_dtype_format",
                         "main_output_shape_dtype_format", "block_table_batch_count"],
            "not_compared": ["cache_capacity", "block_table_column_count_and_values",
                             "sequence_length_array_values", "kv_head_factorization",
                             "mask_descriptor_and_values", "optional_auxiliary_tensors",
                             "scale", "sparse_mode", "causal_flag", "logical_input_layout",
                             "phase", "context_length", "verify_or_draft_role"],
            "conditions": "Context and execution geometry remain independent declarations; "
                          "tensor equality does not identify a layer or verify/draft invocation.",
            "occurrence_identity": False,
        }
    if op.native.attention_tensor_view.kind == "paged_latent":
        return {
            "comparison_scope": "active_paged_mla_rotary_tensor_descriptors",
            "basis": "declared_source_BNSD_query_NBSD_output_and_shared_paged_latent_cache",
            "compared": ["native_operator_type", "native_BNSD_query_shape_dtype_format",
                         "native_BNSD_query_rope_shape_dtype_format",
                         "cache_heads_block_size_width_dtype_format",
                         "native_NBSD_output_shape_dtype_format", "block_table_batch_count"],
            "not_compared": ["cache_capacity", "block_table_column_count_and_values",
                             "sequence_length_values", "scale", "sparse_mode", "causal_flag",
                             "auxiliary_output", "phase", "context_length", "verify_or_draft_role",
                             "captured_binary_identity", "captured_host_split_dispatch"],
            "conditions": "Active tensor equality does not establish captured sequence lengths, "
                          "host dispatch, binary identity, or occurrence identity. Context and "
                          "dispatch still determine the independently declared physical work.",
            "occurrence_identity": False,
        }
    if family == "attention":
        return ("active_qkv_and_primary_output_descriptors; "
                "mask_auxiliary_tensors_sequence_values_layout_scalar_and_dispatch_not_compared; "
                "no_kernel_implementation_or_occurrence_proof")
    if family in CACHE_STORE_FAMILIES:
        return ("active_key_value_element_counts_dtypes_and_slot_count; "
                "native_storage_layout_cache_capacity_slot_dtype_values_and_scalar_flags_not_compared; "
                "no_kernel_implementation_or_occurrence_proof")
    if family in GDN_KINDS:
        return "native_tensor_abi; per_sequence_lengths_and_dispatch_flags_declared_not_observed"
    if family == "causal_conv1d_fn":
        return ("active_tensor_descriptors; cache_capacity_rows_not_compared; "
                "run_mode_activation_lengths_cache_indices_initial_flags_declared_not_observed")
    if family == "short_convolution":
        return ("source_caller_active_input_weight_bias_output_and_per_sequence_history_descriptors; "
                "state_bank_capacity_index_prefix_array_abi_scalar_values_and_dispatch_not_compared; "
                "no_native_full_ABI_or_occurrence_identity_proof")
    if family == "moe_init_routing":
        return ("active_BF16_INT32_inputs_and_four_MXFP8_INT32_INT64_E8M0_outputs; "
                "expert_ids_sort_order_quant_flags_scalar_parameters_and_binary_dispatch_not_compared")
    if family == "recurrent_vector":
        supported = _recurrent_state_dtype(op).present
        return {
            "comparison_scope": "active_recurrent_gdn_geometry",
            "basis": "declared_BF16_operands_and_BF16_or_FP32_state",
            "contract_support": "supported" if supported else "unsupported_recurrent_gdn_dtype",
            "declared_operand_dtype": op.dtype,
            "declared_state_dtype": op.recurrent.state_dtype,
            "declared_state_element_bytes": op.recurrent.state_element_bytes,
            "compared": ["query_token_count", "query_key_heads", "value_heads",
                         "key_width", "value_width", "sequence_count", "state_dtype"],
            "not_compared": ["state_capacity", "state_indices_values", "sequence_length_values",
                             "accepted_token_values", "scale", "phase", "verify_or_draft_role"],
            "occurrence_identity": False,
        }
    if family == "tensor_copy":
        return "tensor_shapes; slice_offsets_not_observed"
    return "tensor_contract; analytical_program_not_binary_tiling"


def predicted_contract(
    op: StructureOperator, *, native_tensor_contract: Slot[Contract] = EMPTY_SLOT,
) -> Slot[Contract]:
    shape = op.local_shape
    family = op.family
    if op.source_boundary == "call":
        return EMPTY_SLOT
    if family == "cast" and op.matrix.mc2_unfused_storage.present:
        return Slot.of(("native_tensor_abi", "Cast", ((shape, "fp32", "ND"),),
                ((shape, "bf16", "ND"),)))
    if (family == "tensor_materialization"
            and op.native.native_kind == "TensorMove"
            and op.native.native_tensor_layout == "ND"):
        tensor = (shape, op.dtype, "ND")
        return Slot.of(("native_tensor_abi", "TensorMove", (tensor,), (tensor,)))
    if op.native.native_tensor_view.kind == "transpose_batchmatmul":
        return transpose_batchmatmul_contract(op)
    if op.native.native_tensor_view.kind == "quant_lightning_indexer_v2":
        view = op.native.native_tensor_view
        if (view.query_dtype != "int8" or view.cache_dtype != "int8"
                or view.layout != "ND" or not (view.weight_dtype and view.scale_dtype) or view.output_dtype != "int32"
                or len(view.query_shape.value_or(())) != 3
                or len(view.cache_head_shape.value_or(())) != 2
                or len(view.output_shape.value_or(())) != 3):
            return EMPTY_SLOT
        rows, heads, width = view.query_shape.value
        return Slot.of((
            "quant_lightning_indexer_active", "VllmAscendQuantLightningIndexerV2",
            (((rows, heads, width), view.query_dtype, "ND"),
             ((rows, heads), view.weight_dtype, "ND"),
             ((rows, heads), view.scale_dtype, "ND")),
            ((view.cache_head_shape.value, view.cache_dtype, "ND"),
             ((1,), view.scale_dtype, "ND")),
            (view.output_shape.value, view.output_dtype, "ND"),
        ))
    if family == "layernorm":
        return layer_norm_contract(op)
    if _is_gated_norm(op):
        return gated_norm_contract(op)
    if family == "attention":
        return attention_contract(op)
    if family in CACHE_STORE_FAMILIES:
        return cache_contract(op)
    if op.family in GDN_KINDS:
        return gdn_contract(op)
    if op.family == "causal_conv1d_fn":
        return conv_contract(op)
    if family == "short_convolution":
        return short_conv_active_contract(op)
    if family == "moe_init_routing":
        return native_tensor_contract
    if op.native.program_kind == "matmul":
        return matrix_contract(op)
    if family in {"quantize", "add_rmsnorm_quant", "rmsnorm_quant"}:
        return quant_contract(op)
    if family == "dequant_swiglu_quant":
        return native_tensor_contract
    if op.family == "gdn_gating":
        return gdn_gating_contract(op)
    if op.family == "recurrent_vector":
        recurrent = op.recurrent
        # The retained native scalar-decay ABI supports BF16 Q/K/V/beta.
        # Equal byte widths do not make FP16 and BF16 state interchangeable.
        state_dtype = _recurrent_state_dtype(op)
        if not state_dtype.present:
            return EMPTY_SLOT
        geometry = (recurrent.tokens, recurrent.key_heads, recurrent.heads, recurrent.dk, recurrent.dv)
        sequence_count = len(recurrent.sequence_tokens) if recurrent.sequence_tokens is not NULL else 1
        return Slot.of(("recurrent_vector", geometry, sequence_count, state_dtype.value))
    if family == "tensor_copy" and op.values.source_layout.present:
        layout = op.values.source_layout.value
        if (layout.storage_shape.present and len(layout.storage_shape.value) == 2
                and layout.shape.present and len(layout.shape.value) == 2):
            return Slot.of(("slice_copy", layout.storage_shape.value, layout.shape.value,
                            op.precision.input_format, op.precision.output_format))
    if family in {"rmsnorm", "add_rmsnorm"}:
        if op.norm.native_norm_kind == "AddRmsNormBias":
            return add_rmsnorm_bias_contract(op)
        if not op.op_semantics.norm_has_weight.present:
            return EMPTY_SLOT
        if op.op_semantics.norm_weight_offset.value_or(0.0) != 0.0:
            return gemma_norm_contract(op)
        return Slot.of((family, shape, op.dtype, op.op_semantics.norm_has_weight.value))
    if family == "swiglu" and shape:
        if op.matrix.mc2_unfused_storage.present:
            shape = wire_shape(op.precision.physical_shape).value_or(())
            if shape != op.padded_shape:
                return EMPTY_SLOT
        return Slot.of(("swiglu", shape, op.dtype))
    if family == "relu" and shape:
        return Slot.of(("relu", shape, op.dtype))
    return EMPTY_SLOT
