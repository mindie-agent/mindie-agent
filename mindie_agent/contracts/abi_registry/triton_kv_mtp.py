# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Triton ABI templates for the captured KV-cache and decoding tail.

[Role]
  Identify exact kernel symbols and describe the tensor slots exposed by profiling.

[Invariants]
  Slot order follows the capture within each direction. Pinned citations identify
  the source definitions used to interpret slots and specialize launch attributes.
  When both capture directions lack tensor metadata, use the source signature.
  Unresolved slots retain their observed ordinal and an explicit provenance note.

[Timeouts & Locks]
  In-memory template construction requires no waits or locks.

[Side-Effect Policy]
  No runtime filesystem, profiler, or accelerator access.
"""

from typing import Literal

from ..abi_signature_types import (
    AbiAttrTemplate,
    AbiSignatureTemplate,
    AbiSlotTemplate,
    CallsiteFixedAttr,
)

_ASCEND_REV = "vllm-ascend@0744daac050fc7708e16a7d823e693fa4b55aace"


def _in(name: str, role: str, *, optional: bool = False) -> AbiSlotTemplate:
    return AbiSlotTemplate(
        name, name, "input", role, optional=optional, undefined_means_null=optional
    )


def _out(name: str, role: str) -> AbiSlotTemplate:
    return AbiSlotTemplate(name, name, "output", role)


def _attr(name: str, kind: Literal["int", "bool", "float"] = "int") -> AbiAttrTemplate:
    return AbiAttrTemplate(name, kind)


def _fixed(name: str, value: int, source: str) -> CallsiteFixedAttr:
    return CallsiteFixedAttr("vllm-ascend", name, value, "int", f"{_ASCEND_REV}:{source}")


TEMPLATES: tuple[AbiSignatureTemplate, ...] = (
    AbiSignatureTemplate(
        abi_id="_compute_slot_mapping_kernel",
        family="cache",
        ecosystem="triton",
        inputs=(
            _in("query_start_loc_ptr", "index"),
            _in("positions_ptr", "position"),
            _in("block_table_ptr", "block_table"),
        ),
        outputs=(_out("slot_mapping_ptr", "slot_mapping"),),
        attrs=(_attr("IS_CIRCULAR", "bool"),),
        notes=("vllm-ascend@v0.30.0:vllm_ascend/ops/triton/compute_slot_mapping.py#L11."),
    ),
    AbiSignatureTemplate(
        abi_id="_compute_slot_mappings_kernel",
        family="cache",
        ecosystem="triton",
        inputs=(
            _in("idx_mapping", "index"),
            _in("query_start_loc", "index"),
            _in("pos", "position"),
            _in("block_table_ptrs", "block_table"),
            _in("block_table_strides", "stride"),
        ),
        attrs=(
            _attr("CP_SIZE"),
            _attr("CP_INTERLEAVE"),
            _attr("PAD_ID"),
            _attr("HAS_SLOT_MAPPING_ENABLED", "bool"),
        ),
        notes=(
            f"{_ASCEND_REV}:vllm_ascend/ops/triton/block_table/compute_slot_mappings.py#L14."
            " The capture omits slot_mappings_ptr and additional per-group metadata."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_prepare_pos_seq_lens_kernel",
        family="sequence",
        ecosystem="triton",
        inputs=(
            _in("idx_mapping_ptr", "index"),
            _in("query_start_loc_ptr", "index"),
            _in("num_computed_tokens_ptr", "length"),
        ),
        outputs=(
            _out("pos_ptr", "position"),
            _out("seq_lens_ptr", "length"),
        ),
        attrs=(_attr("BLOCK_SIZE"),),
        notes=("vllm@v0.14.1:vllm/v1/worker/gpu/input_batch.py#L218."),
    ),
    AbiSignatureTemplate(
        abi_id="_combine_sampled_and_draft_tokens_kernel",
        family="spec_decode",
        ecosystem="triton",
        inputs=(
            _in("idx_mapping_ptr", "index"),
            _in("last_sampled_tokens_ptr", "token_ids"),
            _in("query_start_loc_ptr", "index"),
            _in("cu_num_logits_ptr", "index"),
        ),
        outputs=(_out("input_ids_ptr", "token_ids"),),
        attrs=(_attr("BLOCK_SIZE"),),
        notes=(
            "vllm@v0.14.1:vllm/v1/worker/gpu/input_batch.py#L276."
            " The capture omits the logits_indices_ptr output."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_gather_block_tables_kernel",
        family="cache",
        ecosystem="triton",
        inputs=(
            _in("batch_idx_to_req_idx", "index"),
            _in("src_block_table_ptrs", "block_table"),
            _in("dst_block_table_ptrs", "block_table"),
            _in("block_table_strides", "stride"),
        ),
        outputs=(_out("dst_block_table_ptrs", "block_table"),),
        attrs=(_attr("BLOCK_SIZE"),),
        notes=(
            "vllm@v0.14.1:vllm/v1/worker/gpu/block_table.py#L146."
            " The destination address table is read and its pointees are written."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_get_num_sampled_and_rejected_kernel",
        family="spec_decode",
        ecosystem="triton",
        inputs=(
            _in("num_sampled_ptr", "length"),
            _in("seq_lens_ptr", "length"),
            _in("cu_num_logits_ptr", "index"),
        ),
        outputs=(
            _out("num_sampled_ptr", "length"),
            _out("num_rejected_ptr", "length"),
        ),
        notes=("vllm@v0.14.1:vllm/v1/worker/gpu/input_batch.py#L370."),
    ),
    AbiSignatureTemplate(
        abi_id="_post_update_kernel",
        family="sequence",
        ecosystem="triton",
        inputs=(
            _in("idx_mapping_ptr", "index"),
            _in("num_computed_tokens_ptr", "length"),
            _in("output_bin_counts_ptr", "histogram"),
        ),
        outputs=(
            _out("num_computed_tokens_ptr", "length"),
            _out("last_sampled_tokens_ptr", "token_ids"),
        ),
        notes=(
            "vllm@v0.14.1:vllm/v1/worker/gpu/input_batch.py#L419."
            " The capture omits several source reads and the histogram write."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_bias_kernel",
        family="sampling",
        ecosystem="triton",
        inputs=(
            _in("logits_ptr", "logits"),
            _in("idx_mapping_ptr", "index"),
            _in("num_allowed_token_ids_ptr", "length"),
            _in("allowed_token_ids_ptr", "token_ids"),
        ),
        outputs=(_out("logits_ptr", "logits"),),
        attrs=(
            _attr("BLOCK_SIZE"),
            _attr("LOGITS_BLOCK_SIZE"),
        ),
        notes=("vllm@v0.14.1:vllm/v1/worker/gpu/sample/logit_bias.py#L138."),
    ),
    AbiSignatureTemplate(
        abi_id="_categorical_prepare_mass_kernel",
        family="sampling",
        ecosystem="triton",
        inputs=(_in("logits_ptr", "logits"),),
        outputs=(
            _out("block_argmax_ptr", "index"),
            _out("block_max_ptr", "workspace"),
            _out("block_mass_ptr", "workspace"),
            _out("fine_mass_ptr", "workspace"),
        ),
        attrs=(
            _attr("COARSE_BLOCK_SIZE"),
            _attr("FINE_BLOCK_SIZE"),
            _attr("NUM_FINE_BLOCKS"),
            _attr("APPLY_TEMPERATURE", "bool"),
            _attr("PER_TOKEN_COL", "bool"),
        ),
        callsite_fixed_attrs=(
            _fixed(
                "COARSE_BLOCK_SIZE",
                8192,
                "vllm_ascend/ops/triton/sample/categorical_sample.py#L379",
            ),
            _fixed(
                "FINE_BLOCK_SIZE", 1024, "vllm_ascend/ops/triton/sample/categorical_sample.py#L380"
            ),
            _fixed(
                "NUM_FINE_BLOCKS", 8, "vllm_ascend/ops/triton/sample/categorical_sample.py#L381"
            ),
        ),
        notes=(
            f"{_ASCEND_REV}:vllm_ascend/ops/triton/sample/categorical_sample.py#L45."
            " The capture omits the conditional temperature and logits-cache operands."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_categorical_sample_kernel",
        family="sampling",
        ecosystem="triton",
        inputs=(
            _in("block_argmax_ptr", "index"),
            _in("block_max_ptr", "workspace"),
            _in("block_mass_ptr", "workspace"),
            _in("fine_mass_ptr", "workspace"),
        ),
        outputs=(_out("sampled_ptr", "token_ids"),),
        attrs=(
            _attr("COARSE_BLOCK_SIZE"),
            _attr("FINE_BLOCK_SIZE"),
            _attr("NUM_FINE_BLOCKS"),
            _attr("APPLY_TEMPERATURE", "bool"),
            _attr("IS_DRAFTING", "bool"),
        ),
        callsite_fixed_attrs=(
            _fixed(
                "COARSE_BLOCK_SIZE",
                8192,
                "vllm_ascend/ops/triton/sample/categorical_sample.py#L408",
            ),
            _fixed(
                "FINE_BLOCK_SIZE", 1024, "vllm_ascend/ops/triton/sample/categorical_sample.py#L409"
            ),
            _fixed(
                "NUM_FINE_BLOCKS", 8, "vllm_ascend/ops/triton/sample/categorical_sample.py#L410"
            ),
        ),
        notes=(
            f"{_ASCEND_REV}:vllm_ascend/ops/triton/sample/categorical_sample.py#L148."
            " The capture exposes the intermediate statistics and sampled result."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_scatter_num_accepted_kernel",
        family="spec_decode",
        ecosystem="triton",
        inputs=(
            _in("idx_mapping_ptr", "index"),
            _in("num_sampled_ptr", "length"),
        ),
        outputs=(_out("num_accepted_ptr", "length"),),
        notes=("vllm@v0.30.0:vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L377."),
    ),
    AbiSignatureTemplate(
        abi_id="_prepare_rope_positions_kernel",
        family="sequence",
        ecosystem="triton",
        inputs=(
            _in("prefill_positions_ptr", "position"),
            _in("prefill_delta_ptr", "position"),
            _in("idx_mapping_ptr", "index"),
            _in("query_start_loc_ptr", "index"),
        ),
        outputs=(_out("positions_ptr", "position"),),
        attrs=(
            _attr("BLOCK_SIZE"),
            _attr("NUM_DIMS"),
        ),
        notes=(
            "vllm@v0.30.0:vllm/v1/worker/gpu/mm/rope.py#L133."
            " The capture omits prefill_lens_ptr and num_computed_tokens_ptr."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_zero_kv_blocks_kernel",
        family="cache",
        ecosystem="triton",
        inputs=(
            _in("seg_addrs_ptr", "kv_cache"),
            _in("seg_block_strides_ptr", "stride"),
            _in("seg_page_sizes_ptr", "length"),
            _in("block_ids_ptr", "index"),
        ),
        outputs=(_out("seg_addrs_ptr", "kv_cache"),),
        attrs=(_attr("BLOCK_SIZE"),),
        notes=(
            "vllm@v0.30.0:vllm/v1/worker/utils.py#L57."
            " The segment address table is read and the selected cache blocks are written."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_apply_write_kernel",
        family="cache",
        ecosystem="triton",
        inputs=(
            _in("write_indices_ptr", "index"),
            _in("write_starts_ptr", "index"),
            _in("write_contents_ptr", "payload"),
            _in("write_cu_lens_ptr", "length"),
        ),
        outputs=(_out("output_ptr", "payload"),),
        attrs=(_attr("BLOCK_SIZE"),),
        notes=("vllm@v0.14.1:vllm/v1/worker/gpu/buffer_utils.py#L201."),
    ),
    AbiSignatureTemplate(
        abi_id="batch_memcpy_kernel",
        family="cache",
        ecosystem="triton",
        inputs=(
            _in("src_ptrs", "address"),
            _in("dst_ptrs", "address"),
            _in("sizes", "length"),
        ),
        outputs=(_out("dst_ptrs", "address"),),
        attrs=(_attr("BLOCK_SIZE"),),
        notes=(
            f"{_ASCEND_REV}:vllm_ascend/ops/triton/batch_memcpy.py#L10."
            " The destination address table is read and its pointees are written."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="prepare_inputs_padded_kernel",
        family="spec_decode",
        ecosystem="triton",
        inputs=(
            _in("cu_num_draft_tokens_ptr", "length"),
            _in("valid_sampled_tokens_count_ptr", "length"),
            _in("query_start_loc_gpu_ptr", "index"),
        ),
        outputs=(
            _out("token_indices_to_sample_ptr", "index"),
            _out("num_rejected_tokens_gpu_ptr", "length"),
        ),
        attrs=(_attr("BLOCK_SIZE"),),
        notes=("vllm-ascend@v0.30.0:vllm_ascend/ops/triton/spec_decode/utils.py#L21."),
    ),
    AbiSignatureTemplate(
        abi_id="_prepare_prefill_inputs_kernel",
        family="sequence",
        ecosystem="triton",
        inputs=(
            _in("idx_mapping_ptr", "index"),
            _in("query_start_loc_ptr", "index"),
            _in("prefill_token_ids_ptr", "token_ids"),
        ),
        outputs=(
            _out("input_ids_ptr", "token_ids"),
            _out("next_prefill_tokens_ptr", "token_ids"),
        ),
        attrs=(_attr("BLOCK_SIZE"),),
        notes=("vllm@v0.14.1:vllm/v1/worker/gpu/input_batch.py#L158."),
    ),
    AbiSignatureTemplate(
        abi_id="rejection_greedy_sample_triton",
        family="sampling",
        ecosystem="triton",
        inputs=(
            _in("cu_num_draft_tokens_ptr", "length"),
            _in("draft_token_ids_ptr", "token_ids"),
            _in("target_argmax_ptr", "token_ids"),
            _in("bonus_token_ids_ptr", "token_ids"),
        ),
        outputs=(_out("output_token_ids_ptr", "token_ids"),),
        attrs=(
            _attr("vec_len"),
            _attr("max_spec_len"),
            _attr("BLOCK_SIZE"),
        ),
        notes=("vllm-ascend@v0.18.0:vllm_ascend/ops/triton/reject_sample.py."),
    ),
    AbiSignatureTemplate(
        abi_id="rejection_greedy_sample_spec_len_1_triton",
        family="sampling",
        ecosystem="triton",
        inputs=(
            _in("output_token_ids_ptr", "token_ids"),
            _in("draft_token_ids_ptr", "token_ids"),
            _in("target_argmax_ptr", "token_ids"),
            _in("bonus_token_ids_ptr", "token_ids"),
        ),
        outputs=(_out("output_token_ids_ptr", "token_ids"),),
        attrs=(
            _attr("vec_len"),
            _attr("BLOCK_SIZE"),
        ),
        notes=(
            "vllm-ascend@v0.18.0:vllm_ascend/ops/triton/reject_sample.py."
            " The capture exposes the destination on both sides."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_expand_idx_mapping_kernel",
        family="sequence",
        ecosystem="triton",
        inputs=(
            _in("idx_mapping_ptr", "index"),
            _in("cu_num_logits_ptr", "index"),
        ),
        outputs=(
            _out("expanded_idx_mapping_ptr", "index"),
            _out("expanded_local_pos_ptr", "position"),
        ),
        attrs=(_attr("BLOCK_SIZE"),),
        notes=("vllm@v0.30.0:vllm/v1/worker/gpu/input_batch.py#L638."),
    ),
    AbiSignatureTemplate(
        abi_id="_engram_host_uva_gather_dequant_kernel",
        family="engram",
        ecosystem="triton",
        inputs=(
            _in("codes_ptrs", "weight"),
            _in("scales_ptrs", "scale", optional=True),
            _in("ids", "index"),
        ),
        outputs=(_out("output", "activation"),),
        attrs=(
            _attr("CHUNK"),
            _attr("WIDTH"),
            _attr("GROUP"),
            _attr("HEAD_START"),
            _attr("LOCAL_HEADS"),
            _attr("PAD_HEADS"),
            _attr("QUANTIZED", "bool"),
            _attr("MXFP8", "bool"),
        ),
        notes=(f"{_ASCEND_REV}:vllm_ascend/ops/triton/engram_lookup.py#L109."),
    ),
    AbiSignatureTemplate(
        abi_id="_engram_req_index_kernel",
        family="engram",
        ecosystem="triton",
        inputs=(_in("query_start_loc", "index"),),
        outputs=(_out("req_ids", "index"),),
        attrs=(_attr("BLOCK_T"),),
        callsite_fixed_attrs=(
            _fixed("BLOCK_T", 32, "vllm_ascend/models/deepseek_v41/engram/hash_state.py#L119"),
        ),
        notes=(f"{_ASCEND_REV}:vllm_ascend/ops/triton/engram_hash.py#L9."),
    ),
    AbiSignatureTemplate(
        abi_id="_engram_gate_kernel",
        family="engram",
        ecosystem="triton",
        inputs=(
            _in("hidden", "activation"),
            _in("kv", "activation"),
            _in("q", "weight"),
            _in("k", "weight"),
            _in("mask", "mask"),
        ),
        outputs=(_out("output", "activation"),),
        attrs=(
            _attr("EPS", "float"),
            _attr("DIM"),
            _attr("HC"),
            _attr("BLOCK"),
        ),
        notes=(
            f"{_ASCEND_REV}:vllm_ascend/ops/triton/engram_gate.py#L10."
            " The capture has no tensor metadata. Slots describe the source definition."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_hash_ids_kernel",
        family="engram",
        ecosystem="triton",
        inputs=(
            _in("input_ids", "token_ids"),
            _in("token_map", "index"),
            _in("dead_mask", "mask"),
            _in("positions", "position"),
            _in("query_start_loc", "index"),
        ),
        attrs=(
            _attr("MAX_NGRAM"),
            _attr("BLOCK_T"),
            _attr("BLOCK_H"),
        ),
        callsite_fixed_attrs=(
            _fixed("BLOCK_T", 32, "vllm_ascend/models/deepseek_v41/engram/hash_state.py#L152"),
        ),
        notes=(
            f"{_ASCEND_REV}:vllm_ascend/ops/triton/engram_hash.py#L47."
            " The capture omits additional hash inputs and the output buffer."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_gather_lookback_kernel",
        family="engram",
        ecosystem="triton",
        inputs=(
            _in("idx_mapping_ptr", "index"),
            _in("num_computed_tokens_ptr", "length"),
            _in("all_token_ids_ptr", "token_ids"),
        ),
        outputs=(_out("lookback_ptr", "token_ids"),),
        attrs=(
            _attr("DEPTH"),
            _attr("BLOCK_DEPTH"),
        ),
        notes=(f"{_ASCEND_REV}:vllm_ascend/ops/triton/engram_lookback.py#L10."),
    ),
    AbiSignatureTemplate(
        abi_id="_build_packed_cache_slot_mapping_kernel",
        family="cache",
        ecosystem="triton",
        inputs=(
            _in("slots_ptr", "slot_mapping"),
            _in("positions_ptr", "position"),
            _in("query_start_loc_ptr", "index"),
        ),
        outputs=(
            _out("coordinates_ptr", "index"),
            _out("flat_slots_ptr", "slot_mapping"),
        ),
        attrs=(
            _attr("PAGE_SIZE"),
            _attr("COMPRESS_RATIO"),
            _attr("BLOCK_SIZE"),
        ),
        notes=(f"{_ASCEND_REV}:vllm_ascend/ops/triton/packed_cache_slot_mapping.py#L19."),
    ),
    AbiSignatureTemplate(
        abi_id="_update_draft_inputs_kernel",
        family="spec_decode",
        ecosystem="triton",
        inputs=(
            _in("positions_ptr", "position"),
            _in("sample_src_positions_ptr", "position"),
            _in("seq_lens_ptr", "length"),
            _in("draft_tokens_ptr", "token_ids"),
            _in("current_draft_step_ptr", "index"),
            _in("hidden_states_ptr", "activation"),
        ),
        outputs=(
            _out("output_draft_tokens_ptr", "token_ids"),
            _out("next_input_hidden_states_ptr", "activation"),
            _out("input_ids_ptr", "token_ids"),
            _out("positions_ptr", "position"),
            _out("sample_src_positions_ptr", "position"),
            _out("seq_lens_ptr", "length"),
        ),
        attrs=(
            _attr("BLOCK_SIZE"),
            _attr("ADVANCE_DRAFT_POSITIONS", "bool"),
        ),
        notes=(
            "vllm@v0.30.0:vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py#L844."
            " The capture has no tensor metadata. Slots describe the source definition."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_gather_draft_sampled_kernel",
        family="spec_decode",
        ecosystem="triton",
        inputs=(
            _in("input_ids_ptr", "token_ids"),
            _in("positions_ptr", "position"),
            _in("logits_indices_ptr", "index"),
        ),
        outputs=(
            _out("draft_sampled_ptr", "token_ids"),
            _out("pos_ptr", "position"),
        ),
        attrs=(_attr("BLOCK_SIZE"),),
        notes=(
            "vllm@c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15:vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L77."
            " The capture exposes the gather operands and omits prefill checks."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_compute_local_logits_stats_kernel",
        family="sampling",
        ecosystem="triton",
        inputs=(
            _in("draft_local_max_ptr", "workspace"),
            _in("draft_local_sumexp_ptr", "workspace"),
        ),
        outputs=(
            _out("target_local_argmax_ptr", "index"),
            _out("target_local_max_ptr", "workspace"),
            _out("target_local_sumexp_ptr", "workspace"),
        ),
        attrs=(
            _attr("BLOCK_SIZE"),
            _attr("HAS_DRAFT_LOGITS", "bool"),
        ),
        notes=(
            "vllm@c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15:vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py#L209."
            " The capture lists the draft statistics buffers on the input side."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_probabilistic_rejection_kernel",
        family="sampling",
        ecosystem="triton",
        inputs=(_in("target_logits_ptr", "logits"),),
        outputs=(
            _out("sampled_ptr", "token_ids"),
            _out("rejected_steps_ptr", "index"),
            _out("target_rejected_logsumexp_ptr", "workspace"),
            _out("draft_rejected_logsumexp_ptr", "workspace"),
        ),
        attrs=(
            _attr("HAS_DRAFT_LOGITS", "bool"),
            _attr("SYNTHETIC_MODE", "bool"),
            _attr("USE_BLOCK_VERIFICATION", "bool"),
            _attr("USE_ENTROPY_VERIFY", "bool"),
        ),
        notes=(f"{_ASCEND_REV}:vllm_ascend/worker/v2/spec_decode/rejection_sampler_utils.py#L48."),
    ),
    AbiSignatureTemplate(
        abi_id="_resample_kernel",
        family="sampling",
        ecosystem="triton",
        inputs=(
            _in("target_logits_ptr", "logits"),
            _in("target_rejected_logsumexp_ptr", "workspace"),
        ),
        outputs=(
            _out("local_argmax_ptr", "index"),
            _out("local_max_ptr", "workspace"),
            _out("local_mass_ptr", "workspace"),
        ),
        attrs=(
            _attr("BLOCK_SIZE"),
            _attr("HAS_DRAFT_LOGITS", "bool"),
            _attr("USE_BLOCK_VERIFICATION", "bool"),
        ),
        notes=(f"{_ASCEND_REV}:vllm_ascend/ops/triton/spec_decode/resample.py#L35."),
    ),
    AbiSignatureTemplate(
        abi_id="_categorical_finalize_kernel",
        family="sampling",
        ecosystem="triton",
        inputs=(
            _in("local_argmax_ptr", "index"),
            _in("local_max_ptr", "workspace"),
            _in("local_mass_ptr", "workspace"),
        ),
        outputs=(
            _out("sampled_ptr", "token_ids"),
            _out("num_sampled_ptr", "length"),
        ),
        attrs=(
            _attr("BLOCK_SIZE"),
            _attr("HAS_DRAFT_LOGITS", "bool"),
            _attr("USE_BLOCK_VERIFICATION", "bool"),
        ),
        notes=(f"{_ASCEND_REV}:vllm_ascend/ops/triton/spec_decode/resample.py#L159."),
    ),
    AbiSignatureTemplate(
        abi_id="_fused_eh_norm_kernel",
        family="norm",
        ecosystem="triton",
        inputs=(
            _in("pos_ptr", "position"),
            _in("embeds_ptr", "activation"),
            _in("prev_ptr", "activation"),
            _in("enorm_w_ptr", "weight"),
            _in("hnorm_w_ptr", "weight"),
        ),
        attrs=(
            _attr("eps", "float"),
            _attr("H"),
            _attr("BLOCK"),
        ),
        notes=(
            f"{_ASCEND_REV}:vllm_ascend/ops/triton/linearnorm/fused_eh_norm.py#L17."
            " The capture omits out_ptr."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_prepare_decode_inputs_kernel",
        family="spec_decode",
        ecosystem="triton",
        inputs=(
            _in("draft_tokens_ptr", "token_ids"),
            _in("input_1", "unknown"),
            _in("num_rejected_ptr", "length"),
            _in("input_ids_ptr", "token_ids"),
        ),
        outputs=(_out("input_ids_ptr", "token_ids"),),
        attrs=(
            _attr("BLOCK_SIZE"),
            _attr("ADVANCE_DRAFT_POSITIONS", "bool"),
        ),
        notes=(
            "vllm@v0.30.0:vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py#L765."
            " The float input has no verified source parameter match."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_prepare_dflash_inputs_kernel",
        family="spec_decode",
        ecosystem="triton",
        outputs=(
            _out("out_input_ids_ptr", "token_ids"),
            _out("out_query_positions_ptr", "position"),
            _out("out_query_start_loc_ptr", "index"),
            _out("out_seq_lens_ptr", "length"),
            _out("out_query_slot_mapping_ptr", "slot_mapping"),
        ),
        attrs=(
            _attr("SAMPLE_FROM_ANCHOR", "bool"),
            _attr("PAD_SLOT_ID"),
            _attr("CP_SIZE"),
            _attr("CP_INTERLEAVE"),
            _attr("BLOCK_SIZE"),
        ),
        notes=(
            f"{_ASCEND_REV}:vllm_ascend/ops/triton/spec_decode/prepare_dflash_inputs.py#L86."
            " The capture exposes only the first five output buffers."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_build_dspark_swa_indices_kernel",
        family="spec_decode",
        ecosystem="triton",
        inputs=(
            _in("query_start_loc_ptr", "index"),
            _in("seq_lens_ptr", "length"),
        ),
        outputs=(
            _out("indices_ptr", "index"),
            _out("lengths_ptr", "length"),
        ),
        attrs=(
            _attr("WINDOW_SIZE"),
            _attr("BLOCK_REQS"),
            _attr("BLOCK_COLS"),
        ),
        notes=(f"{_ASCEND_REV}:vllm_ascend/ops/triton/spec_decode/dspark_swa_indices.py#L9."),
    ),
    AbiSignatureTemplate(
        abi_id="compute_slot_mapping_fused_groups_adaptive_kernel",
        family="cache",
        ecosystem="triton",
        inputs=(
            _in("query_start_loc_ptr", "index"),
            _in("positions_ptr", "position"),
            _in("block_table_addrs_ptr", "block_table"),
            _in("slot_mapping_addrs_ptr", "slot_mapping"),
        ),
        outputs=(_out("slot_mapping_addrs_ptr", "slot_mapping"),),
        notes=(
            "vllm-ascend@v0.30.0:vllm_ascend/ops/triton/compute_slot_mapping.py#L212."
            " The cited revision spells the adaptive entry point with a leading underscore."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_compute_slot_mapping_fused_groups_kernel",
        family="cache",
        ecosystem="triton",
        inputs=(
            _in("query_start_loc_ptr", "index"),
            _in("positions_ptr", "position"),
            _in("block_table_addrs_ptr", "block_table"),
            _in("slot_mapping_addrs_ptr", "slot_mapping"),
        ),
        outputs=(_out("slot_mapping_addrs_ptr", "slot_mapping"),),
        attrs=(
            _attr("HAS_CIRCULAR", "bool"),
            _attr("PAD_ID"),
            _attr("TILE_BLOCK_SIZE"),
            _attr("PARALLEL_TILES"),
            _attr("BLOCK_TABLE_WINDOW_SIZE"),
        ),
        notes=(
            "vllm-ascend@v0.30.0:vllm_ascend/ops/triton/compute_slot_mapping.py#L146."
            " The destination address table indexes the written slots."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_gather_replay_batch_kernel",
        family="sequence",
        ecosystem="triton",
        inputs=(
            _in("query_start_loc", "index"),
            _in("dropped_before", "length"),
            _in("seq_lens", "length"),
            _in("encoder_replay_start", "position"),
            _in("positions", "position"),
        ),
        attrs=(
            _attr("WINDOW"),
            _attr("NUM_GROUPS"),
            _attr("BLOCK"),
        ),
        notes=(
            f"{_ASCEND_REV}:vllm_ascend/ops/triton/decoder_replay.py#L11."
            " The capture omits slot_mappings and all replay outputs."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_build_c2_ring_metadata_kernel",
        family="cache",
        ecosystem="triton",
        inputs=(
            _in("query_start_loc_ptr", "index"),
            _in("seq_lens_ptr", "length"),
            _in("positions_ptr", "position"),
            _in("block_table_ptr", "block_table"),
            _in("source_cos_ptr", "rope"),
        ),
        attrs=(
            _attr("REQ_BLOCK"),
            _attr("TOKEN_BLOCK"),
            _attr("ROPE_DIM"),
            _attr("ROPE_BLOCK"),
        ),
        notes=(
            f"{_ASCEND_REV}:vllm_ascend/ops/triton/c2_ring_metadata.py#L20."
            " The capture omits the sine table and the metadata and RoPE outputs."
        ),
    ),
    AbiSignatureTemplate(
        abi_id="_build_window_indices_kernel",
        family="cache",
        ecosystem="triton",
        inputs=(_in("positions_ptr", "position"),),
        outputs=(
            _out("indices_ptr", "index"),
            _out("lengths_ptr", "length"),
        ),
        attrs=(
            _attr("HAS_VISIBLE_LENGTHS", "bool"),
            _attr("WINDOW_SIZE"),
            _attr("BLOCK_SIZE"),
        ),
        notes=(f"{_ASCEND_REV}:vllm_ascend/ops/triton/build_window_indices.py#L12."),
    ),
    AbiSignatureTemplate(
        abi_id="_pad_v2_replayed_slots_kernel",
        family="cache",
        ecosystem="triton",
        inputs=(
            _in("slot_mappings_ptr", "slot_mapping"),
            _in("cacheable_groups_ptr", "index"),
            _in("query_start_loc_ptr", "index"),
            _in("positions_ptr", "position"),
        ),
        outputs=(_out("slot_mappings_ptr", "slot_mapping"),),
        attrs=(
            _attr("NUM_GROUPS"),
            _attr("BLOCK"),
        ),
        notes=(
            f"{_ASCEND_REV}:vllm_ascend/models/deepseek_v41/engram/model_state.py#L38."
            " The capture omits replay_start_ptr."
        ),
    ),
)

__all__ = ["TEMPLATES"]
