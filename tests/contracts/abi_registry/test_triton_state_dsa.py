# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify coverage and slot direction for the state and sparse indexer ABI pack.

[Role]
  Exercise exact resolution and source-specific tensor contracts.

[Invariants]
  Tests use the local pack and installed registry entries.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  No device access or persistent state changes.
"""

import re

from mindie_agent.contracts.abi_registry import all_registry_templates
from mindie_agent.contracts.abi_registry.triton_state_dsa import TEMPLATES
from mindie_agent.contracts.abi_signatures import AbiSignatureRegistry

_EXPECTED_IDS = {
    "layer_norm_gated_fwd_kernel",
    "_gather_ssm_states_kernel",
    "_scatter_ssm_states_kernel",
    "CompressorMetadata",
    "_prepare_indexer_indices_kernel",
    "_quantize_indexer_query_kernel",
    "postprocess_mamba_fused_kernel",
    "preprocess_mamba_align_fused_kernel",
    "precopy_mamba_align_fused_kernel",
    "_copy_conv_state_kernel",
    "SwigluGroupQuant",
    "InterleaveRope",
    "KvRmsNormRopeCache",
    "MlaPreprocess",
    "KvCompressEpilogV2",
    "PoolKeyIndexer",
    "_pack_indices_kernel",
    "_glm5_next_kpool_tail_compress_kernel",
    "_store_kpool_tail_kernel",
    "_glm5_next_lightning_indexer_score_kernel",
    "_expand_pool_indices",
    "_quantize_mxfp4_indexer_kernel",
    "_write_mxfp4_indexer_cache_kernel",
    "_kda_state_copy_kernel",
    "QuantSparseLightningIndexer",
    "_fold_indexer_rows",
    "_gather_pool_cache",
    "RmsNormDynamicMxQuant",
    "DynamicBlockQuant",
    "SituMxQuant",
    "GroupedMatmulSituQuant",
    "GatherPaKvCache",
}


def _keys(templates):
    return [
        re.sub(r"[^a-z0-9]+", "", key.lower())
        for template in templates
        for key in (template.abi_id, *template.aliases)
    ]


def test_coverage_and_namespace():
    keys = _keys(TEMPLATES)
    assert {template.abi_id for template in TEMPLATES} == _EXPECTED_IDS
    assert len(keys) == len(set(keys))
    existing = (template for template in all_registry_templates() if template not in TEMPLATES)
    assert set(keys).isdisjoint(_keys(existing))

    registry = AbiSignatureRegistry(TEMPLATES)
    for template in TEMPLATES:
        assert registry.resolve(op_type=template.abi_id) is template
        assert re.search(r"@[0-9a-f]{40}:[^#]+#L[1-9][0-9]*", template.notes)
    for name in ("RmsNormDynamicMxQuant", "GatherPaKvCache"):
        assert registry.resolve(name=f"aclnn{name}_{name}_{name}") is registry.get(name)
    assert registry.resolve(name="aclnnKvRmsNormRopeCacheV2") is None
    assert registry.resolve(name="aclnnKvCompressEpilog") is None


def test_state_gather_and_scatter_have_distinct_tensor_directions():
    registry = AbiSignatureRegistry(TEMPLATES)
    gather = registry.get("_gather_ssm_states_kernel")
    scatter = registry.get("_scatter_ssm_states_kernel")
    assert tuple(slot.name for slot in gather.inputs) == (
        "state_ptr",
        "indices_ptr",
        "has_initial_state_ptr",
    )
    assert tuple(slot.name for slot in gather.outputs) == ("output_ptr",)
    assert tuple(slot.name for slot in scatter.inputs) == ("indices_ptr", "source_ptr")
    assert tuple(slot.name for slot in scatter.outputs) == ("state_ptr",)


def test_mamba_preprocess_updates_state_and_produces_copy_coordinates():
    registry = AbiSignatureRegistry(TEMPLATES)
    prep = registry.get("preprocess_mamba_align_fused_kernel")
    copy = registry.get("precopy_mamba_align_fused_kernel")
    assert tuple(slot.name for slot in prep.outputs) == (
        "state_idx_ptr",
        "num_accepted_tokens_ptr",
        "src_col_ptr",
        "src_off_ptr",
    )
    assert {"state_idx_ptr", "num_accepted_tokens_ptr"} <= {slot.name for slot in prep.inputs}
    assert copy.outputs == ()
    assert "state_base_addrs_ptr" in {slot.name for slot in copy.inputs}


def test_quantized_cache_updates_and_optional_inputs():
    registry = AbiSignatureRegistry(TEMPLATES)
    epilog = registry.get("KvCompressEpilogV2")
    assert tuple(slot.name for slot in epilog.inputs) == ("cache", "x", "slot_mapping")
    assert tuple(slot.name for slot in epilog.outputs) == ("cache",)
    from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY

    attention = DEFAULT_ABI_REGISTRY.resolve(op_type="KvQuantSparseFlashAttentionVllm")
    assert attention is DEFAULT_ABI_REGISTRY.get("_C_ascend.npu_kv_quant_sparse_flash_attention_vllm")
    assert [slot.name for slot in attention.inputs if slot.undefined_means_null][:2] == [
        "key_dequant_scale",
        "value_dequant_scale",
    ]
    grouped = registry.get("GroupedMatmulSituQuant")
    assert [slot.name for slot in grouped.inputs if slot.is_list] == ["weight", "weight_scale"]


def test_fixed_query_quantization_constants():
    quantize = AbiSignatureRegistry(TEMPLATES).get("_quantize_indexer_query_kernel")
    fixed = quantize.callsite_attrs_for("vllm-ascend")
    assert {item.attr_name: item.value for item in fixed} == {
        "QUANT_MAX": 127.0,
        "MIN_SCALE": 2.0**-24,
    }
    assert all("quantize_indexer_query.py#L" in item.source_ref for item in fixed)
