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
import math

from .structure_native import (
    add_rmsnorm_bias_contract,
    attention_contract,
    cache_contract,
    gated_norm_contract,
    gemma_norm_contract,
    layer_norm_contract,
    matrix_comparison_scope,
    matrix_contract,
    transpose_batchmatmul_contract,
)

GDN_KINDS = {"gdn_prepare": "ChunkGatedDeltaRuleFwdPrepare",
             "gdn_state": "ChunkFwdH", "gdn_output": "ChunkFwdO"}
DEFAULT_GDN_CHUNK_TOKENS = 64
GDN_QKV_OPERAND_COUNT = 3
GDN_PREPARE_BF16_OUTPUTS = 5
GDN_PREPARE_FP32_OUTPUTS = 3
GDN_OUTPUT_BF16_INPUTS = 4
GDN_GATING_RANK = 2
GDN_GATING_DTYPES = frozenset({"bf16", "fp16", "fp32"})
GDN_GATING_FUSED_RECIPE = "vllm_ascend_gdn_fused_gating"
GDN_GATING_NATIVE_KINDS = frozenset({"", "fused_gdn_gating_kernel"})
GDN_GATING_BETA_TAGS = {
    "bf16_beta": "bf16",
    "fp16_beta": "fp16",
    "fp32_beta": "fp32",
}
#: Fused native cache epilogs keep the active cache-store tensor boundary.
CACHE_STORE_FAMILIES = frozenset({
    "cache_store", "kv_compress_epilog", "indexer_quant_cache", "kv_cache_write",
})


def quant_contract(op):
    meta, shape, family = op["metadata"], tuple(op["local_shape"]), op["family"]
    if "mc2_unfused_storage" in meta:
        shape = tuple(meta.get("physical_shape", ()))
        if shape != tuple(op["padded_shape"]):
            return None
    required = {"input_format", "output_format", "activation_scale_shape",
                "activation_scale_format"}
    if not required <= meta.keys() or len(shape) != 2:
        return None
    source, output, scale_dtype = (
        meta["input_format"], meta["output_format"], meta["activation_scale_format"])
    scale_shape = tuple(meta["activation_scale_shape"])
    if output == "int8" and scale_dtype == "fp32" and scale_shape == (shape[0],):
        x, y, scale = (shape, source, "ND"), (shape, output, "ND"), (scale_shape, scale_dtype, "ND")
        if family == "quantize":
            return "dynamic_quant_active", "DynamicQuant", x, y, scale
        if family == "add_rmsnorm_quant" and meta.get("norm_has_weight") is True:
            if meta.get("norm_weight_offset", 0.0) != 0.0:
                return None
            gamma = ((shape[-1],), source, "ND")
            affine = gamma if meta.get("norm_has_bias") else ((), None, None)
            return ("add_rmsnorm_dynamic_quant_active", "AddRmsNormDynamicQuant",
                    (x, x, gamma, affine), (y, x, scale))
        return None
    if output != "fp8_e4m3" or scale_dtype != "fp8_e8m0":
        return None
    if family == "rmsnorm_quant":
        if (meta.get("norm_has_weight") is not True or meta.get("norm_weight_offset", 0.0)
                or shape[-1] % 64 or scale_shape != (shape[0], shape[-1] // 64, 2)):
            return None
        return ("rmsnorm_mxquant_active", "RmsNormDynamicMxQuant",
                (shape, source, "ND"), ((shape[-1],), source, "ND"),
                (shape, output, "ND"), (scale_shape, scale_dtype, "NCL"))
    kind = "DynamicMxQuant" if family == "quantize" else "AddRmsNormDynamicMxQuant"
    return kind, shape, source, output, scale_shape, scale_dtype


def gdn_contract(op):
    """Pinned native ABI shapes; flags still require independent caller evidence."""
    meta = op["metadata"]
    lengths, heads, keys = meta["lengths"], meta["heads"], meta["key_heads"]
    tokens = sum(lengths)
    dk, dv = meta.get("head_dim_k", meta.get("dk", 128)), meta.get("head_dim_v", meta.get("dv", 128))
    chunk = int(meta.get("chunk", DEFAULT_GDN_CHUNK_TOKENS) or DEFAULT_GDN_CHUNK_TOKENS)
    chunks = sum(math.ceil(length / chunk) for length in lengths)
    qk, v = (1, keys, tokens, dk), (1, heads, tokens, dv)
    g, cu, ci = (1, heads, tokens), (len(lengths) + 1,), (chunks * 2,)
    h = (1, heads, chunks, dk, dv)
    gate_dtype = meta["gate_dtype"]
    beta_dtype = meta.get("beta_dtype", gate_dtype)
    family = op["family"]
    if family == "gdn_prepare":
        inputs = (qk, qk, v, g, g, cu, ci)
        outputs = (g, (1, heads, tokens, dk), v, (1, heads, tokens, chunk),
                   qk, qk, (1, keys, tokens), (1, keys, tokens), g)
        ins = ("bf16",) * GDN_QKV_OPERAND_COUNT + (gate_dtype, beta_dtype) + ("int64",) * 2
        outs = ("fp32",) + ("bf16",) * GDN_PREPARE_BF16_OUTPUTS + ("fp32",) * GDN_PREPARE_FP32_OUTPUTS
    elif family == "gdn_state":
        initial = ((len(lengths), heads, dv, dk) if meta["state_v_first"]
                   else (len(lengths), heads, dk, dv))
        inputs = (qk, (1, heads, tokens, dk), v, g, initial, cu, ci)
        outputs = (h, v, (len(lengths) * heads * dk * dv,))
        ins = ("bf16",) * GDN_QKV_OPERAND_COUNT + (gate_dtype, "fp32") + ("int64",) * 2
        outs = ("bf16", "bf16", "fp32")
        if not meta["use_initial_state"] or not meta["output_final_state"]:
            return None
    else:
        inputs, outputs = (qk, qk, v, h, g, cu, ci), ((tokens * heads * dv,),)
        ins = ("bf16",) * GDN_OUTPUT_BF16_INPUTS + (gate_dtype,) + ("int64",) * 2
        outs = ("bf16",)
    return GDN_KINDS[family], inputs, outputs, ins, outs


def gdn_gating_contract(op):
    """Emit declared GDN gating operand and result precisions matching observed ABI."""
    meta = op["metadata"]
    native_kind = str(meta.get("native_kind") or "")
    if native_kind not in GDN_GATING_NATIVE_KINDS:
        return None
    shape = tuple(op["local_shape"])
    if len(shape) != GDN_GATING_RANK or min(shape) <= 0:
        return None
    a_dtype = meta.get("a_dtype") or meta.get("input_format") or op.get("dtype")
    out_dtypes = meta.get("output_dtypes") if isinstance(meta.get("output_dtypes"), dict) else {}
    outputs_tag = tuple(meta.get("outputs") or ())
    tagged_beta = next(
        (GDN_GATING_BETA_TAGS[tag] for tag in outputs_tag if tag in GDN_GATING_BETA_TAGS),
        None,
    )
    b_dtype = meta.get("b_dtype") or meta.get("beta_dtype") or out_dtypes.get("beta") or tagged_beta or a_dtype
    beta_dtype = out_dtypes.get("beta") or meta.get("beta_dtype") or tagged_beta or b_dtype
    a_log_dtype = meta.get("a_log_dtype") or meta.get("A_log_dtype") or "fp32"
    g_dtype = out_dtypes.get("g") or meta.get("decay_dtype") or "fp32"
    default_dt_bias = (
        "fp32"
        if meta.get("has_dt_bias") or op.get("recipe") == GDN_GATING_FUSED_RECIPE
        else None
    )
    dt_bias_dtype = meta.get("dt_bias_dtype") or default_dt_bias
    checked = (a_log_dtype, a_dtype, b_dtype, *(
        (dt_bias_dtype,) if dt_bias_dtype is not None else ()
    ))
    if any(dtype not in GDN_GATING_DTYPES for dtype in checked):
        return None
    if g_dtype != "fp32" or beta_dtype != b_dtype:
        return None
    head_shape = (shape[-1],)
    input_slots = (
        (head_shape, a_log_dtype, "ND"),
        (shape, a_dtype, "ND"),
        (shape, b_dtype, "ND"),
        *(((head_shape, dt_bias_dtype, "ND"),) if dt_bias_dtype is not None else ()),
    )
    out_shape = (1, *shape)
    output_slots = ((out_shape, g_dtype, "ND"), (out_shape, beta_dtype, "ND"))
    return ("gdn_gating", shape, input_slots, output_slots)


def conv_contract(op):
    """Active FN descriptors; full cache capacity and values are not inferred."""
    meta = op["metadata"]
    tokens, dim, width = sum(meta["lengths"]), meta["dim"], meta["width"]
    batch = len(meta["lengths"])
    has_conv_states = (meta.get("dispatch") or {}).get("has_conv_states")
    state = bool(meta["state_history_slots"]) and (
        bool(meta["state_rows"]) if meta["state_rows"] is not None else bool(has_conv_states)
    )
    cache, flags = meta["cache_indices"] is not None, meta["has_initial_state"] is not None
    shapes = ((tokens, dim), (width, dim), (dim,) if meta["bias"] else (),
              (meta["state_history_slots"], dim) if state else (),
              (batch + 1,), (batch,) if cache else (), (batch,) if flags else ())
    metadata_dtypes = meta["metadata_dtypes"]
    state_dtype = meta.get("state_dtype") or meta["dtype"]
    dtypes = (meta["dtype"], meta["dtype"], meta["dtype"] if meta["bias"] else None,
              state_dtype if state else None, metadata_dtypes["query_start_loc"],
              metadata_dtypes["cache_indices"] if cache else None,
              metadata_dtypes["has_initial_state"] if flags else None)
    return "CausalConv1d", shapes, ((tokens, dim),), dtypes, (meta["dtype"],)


def short_conv_active_contract(op):
    """Source caller's active tensors, without inventing its native index ABI."""
    meta, shape = op["metadata"], tuple(op["local_shape"])
    if (op["phase"] != "decode" or len(shape) != 2
            or meta.get("caller_implementation") != "vllm_ascend_gdn_decode"):
        return None
    history = meta.get("state_history_slots", 0)
    if not history:
        return None
    dtype, dim = op["dtype"], shape[-1]
    tensor = lambda dims: (dims, dtype, "ND")
    return ("causal_conv1d_active", "CausalConv1d", tensor(shape),
            tensor((meta["kernel_width"], dim)),
            tensor((dim,)) if meta["bias"] else ((), None, None),
            tensor((history, dim)), tensor(shape))


def _recurrent_state_dtype(op):
    meta = op["metadata"]
    state_dtype = meta.get("state_dtype")
    if (op["dtype"] == "bf16" and state_dtype in {"bf16", "fp32"}
            and meta.get("state_element_bytes") == {"bf16": 2, "fp32": 4}[state_dtype]):
        return state_dtype
    return None


def comparison_scope(op):
    family = op["family"]
    if op["metadata"].get("native_norm_kind"):
        return ("selected_native_normalization_tensor_boundary; explicit_caller_beta_and_external_gamma_shift; "
                "scalar_values_and_capture_checkpoint_identity_not_established; "
                + op["metadata"]["norm_auxiliary_scope"])
    if op.get("source_boundary") == "call":
        return "source_call; expand_to_kernel_boundaries_before_tensor_comparison"
    if op["metadata"].get("native_tensor_view", {}).get("kind") == "transpose_batchmatmul":
        return ("canonical_batch_matrix_geometry_and_operand_precision; "
                "physical_permutation_and_native_dispatch_not_compared")
    if op["metadata"].get("native_tensor_view", {}).get("kind") == "quant_lightning_indexer_v2":
        return ("quantized_query_weights_scales_cache_head_and_indices_shape_dtype; "
                "cache_capacity_blocksize_sequence_metadata_values_and_scalar_modes_not_compared; "
                "no_dispatch_or_occurrence_proof")
    if op["metadata"].get("program_kind") == "matmul":
        return matrix_comparison_scope(op)
    if family == "layernorm":
        return ("active_input_affine_and_primary_output_descriptors; "
                "mean_rstd_auxiliary_outputs_epsilon_and_dispatch_not_compared")
    if op["recipe"] == "linear_output_norm_gate":
        if op["metadata"].get("recurrent_attention_kind") == "kda":
            return ("active_gated_norm_rows_width_weight_dtype_and_format; "
                    "leading_tensor_axes_epsilon_activation_residual_bias_and_auxiliary_stats_not_compared; "
                    "no_kernel_implementation_or_occurrence_proof")
        return ("native_tensor_abi; norm_kind_grouping_weight_gate_declared; "
                "epsilon_gate_activation_and_norm_order_not_observed")
    if family == "rmsnorm" and op["metadata"].get("norm_weight_offset") == 1.0:
        return ("native_tensor_abi; gemma_weight_offset_declared_from_model_source; "
                "epsilon_and_weight_values_not_observed")
    if op["metadata"].get("attention_tensor_view", {}).get("kind") in {
        "indexed_latent", "shared_kv",
    }:
        return ("active_query_output_and_cache_head_descriptors; "
                "cache_capacity_page_size_sequence_and_index_tensors_sink_and_dispatch_not_compared; "
                "no_kernel_implementation_or_occurrence_proof")
    if op["metadata"].get("attention_tensor_view", {}).get("kind") == "paged_gqa":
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
    if op["metadata"].get("attention_tensor_view", {}).get("kind") == "paged_latent":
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
        supported = _recurrent_state_dtype(op) is not None
        return {
            "comparison_scope": "active_recurrent_gdn_geometry",
            "basis": "declared_BF16_operands_and_BF16_or_FP32_state",
            "contract_support": "supported" if supported else "unsupported_recurrent_gdn_dtype",
            "declared_operand_dtype": op["dtype"],
            "declared_state_dtype": op["metadata"].get("state_dtype"),
            "declared_state_element_bytes": op["metadata"].get("state_element_bytes"),
            "compared": ["query_token_count", "query_key_heads", "value_heads",
                         "key_width", "value_width", "sequence_count", "state_dtype"],
            "not_compared": ["state_capacity", "state_indices_values", "sequence_length_values",
                             "accepted_token_values", "scale", "phase", "verify_or_draft_role"],
            "occurrence_identity": False,
        }
    if family == "tensor_copy":
        return "tensor_shapes; slice_offsets_not_observed"
    return "tensor_contract; analytical_program_not_binary_tiling"


def predicted_contract(op, *, native_tensor_contract=None):
    meta = op["metadata"]
    shape = tuple(op["local_shape"])
    family = op["family"]
    if op.get("source_boundary") == "call":
        return None
    if (family == "cast" and op["recipe"] == "expert_weight_scale_cast"
            and "mc2_unfused_storage" in meta):
        return ("native_tensor_abi", "Cast", ((shape, "fp32", "ND"),),
                ((shape, "bf16", "ND"),))
    if (family == "tensor_materialization" and op["recipe"] == "tensor_copy"
            and meta.get("native_kind") == "TensorMove"
            and meta.get("native_tensor_layout") == "ND"):
        tensor = (shape, op["dtype"], "ND")
        return "native_tensor_abi", "TensorMove", (tensor,), (tensor,)
    if meta.get("native_tensor_view", {}).get("kind") == "transpose_batchmatmul":
        return transpose_batchmatmul_contract(op)
    if meta.get("native_tensor_view", {}).get("kind") == "quant_lightning_indexer_v2":
        view = meta["native_tensor_view"]
        if (view.get("query_dtype") != "int8" or view.get("cache_dtype") != "int8"
                or view.get("layout") != "ND" or view.get("output_dtype") != "int32"
                or len(view.get("query_shape", ())) != 3
                or len(view.get("cache_head_shape", ())) != 2
                or len(view.get("output_shape", ())) != 3):
            return None
        rows, heads, width = tuple(view["query_shape"])
        return (
            "quant_lightning_indexer_active", "VllmAscendQuantLightningIndexerV2",
            (((rows, heads, width), view["query_dtype"], "ND"),
             ((rows, heads), view["weight_dtype"], "ND"),
             ((rows, heads), view["scale_dtype"], "ND")),
            ((tuple(view["cache_head_shape"]), view["cache_dtype"], "ND"),
             ((1,), view["scale_dtype"], "ND")),
            (tuple(view["output_shape"]), view["output_dtype"], "ND"),
        )
    if family == "layernorm":
        return layer_norm_contract(op)
    if op["recipe"] == "linear_output_norm_gate":
        return gated_norm_contract(op)
    if family == "attention":
        return attention_contract(op)
    if family in CACHE_STORE_FAMILIES:
        return cache_contract(op)
    if op["family"] in GDN_KINDS:
        return gdn_contract(op)
    if op["family"] == "causal_conv1d_fn":
        return conv_contract(op)
    if family == "short_convolution":
        return short_conv_active_contract(op)
    if family == "moe_init_routing":
        return native_tensor_contract
    if meta.get("program_kind") == "matmul":
        return matrix_contract(op)
    if family in {"quantize", "add_rmsnorm_quant", "rmsnorm_quant"}:
        return quant_contract(op)
    if family == "dequant_swiglu_quant":
        return native_tensor_contract
    if op["family"] == "gdn_gating":
        return gdn_gating_contract(op)
    if op["family"] == "recurrent_vector":
        # The retained native scalar-decay ABI supports BF16 Q/K/V/beta.
        # Equal byte widths do not make FP16 and BF16 state interchangeable.
        state_dtype = _recurrent_state_dtype(op)
        if state_dtype is None:
            return None
        return ("recurrent_vector", tuple(meta[k] for k in ("tokens", "key_heads", "heads", "dk", "dv")),
                len(meta.get("sequence_tokens", (meta["tokens"],))), state_dtype)
    if op["family"] == "tensor_copy" and meta.get("source_layout"):
        layout = meta["source_layout"]
        if len(layout["storage_shape"]) == 2 and len(layout["shape"]) == 2:
            return ("slice_copy", tuple(layout["storage_shape"]), tuple(layout["shape"]),
                    meta["input_format"], meta["output_format"])
    if family in {"rmsnorm", "add_rmsnorm"}:
        if meta.get("native_norm_kind") == "AddRmsNormBias":
            return add_rmsnorm_bias_contract(op)
        semantic = {**meta, **meta.get("semantic_metadata", {})}
        if "norm_has_weight" not in semantic:
            return None
        if semantic.get("norm_weight_offset", 0.0) != 0.0:
            return gemma_norm_contract(op)
        return family, shape, op["dtype"], bool(semantic["norm_has_weight"])
    if family == "swiglu" and shape:
        if "mc2_unfused_storage" in meta:
            shape = tuple(meta.get("physical_shape", ()))
            if shape != tuple(op["padded_shape"]):
                return None
        return "swiglu", shape, op["dtype"]
    if family == "relu" and shape:
        return "relu", shape, op["dtype"]
    return None


def typed_values(operator, contract, *, context=None):
    """Compatibility entry; the projection lives in ``structure_values``."""
    from .structure_values import typed_values as _typed_values

    return _typed_values(operator, contract, context=context)
