# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify exact Triton tail symbols and captured tensor-slot counts.

[Role]
  Exercise registry resolution, tensor directions, and source-sensitive slots.

[Invariants]
  The test cases use a frozen projection of the capture and require no device runtime.

[Timeouts & Locks]
  In-memory comparisons require no waits or locks.

[Side-Effect Policy]
  Tests leave the registry and profiler data unchanged.
"""

import re

import pytest
from mindie_agent.contracts.abi_registry.triton_kv_mtp import TEMPLATES
from mindie_agent.contracts.abi_signatures import AbiSignatureRegistry

_BY_ID = {template.abi_id: template for template in TEMPLATES}

# Counts come from the capture, with source signatures for the two N/A-only rows.
_EXPECTED_COUNTS = {
    "_compute_slot_mapping_kernel": (3, 1),
    "_compute_slot_mappings_kernel": (5, 0),
    "_prepare_pos_seq_lens_kernel": (3, 2),
    "_combine_sampled_and_draft_tokens_kernel": (4, 1),
    "_gather_block_tables_kernel": (4, 1),
    "_get_num_sampled_and_rejected_kernel": (3, 2),
    "_post_update_kernel": (3, 2),
    "_bias_kernel": (4, 1),
    "_categorical_prepare_mass_kernel": (1, 4),
    "_categorical_sample_kernel": (4, 1),
    "_scatter_num_accepted_kernel": (2, 1),
    "_prepare_rope_positions_kernel": (4, 1),
    "_zero_kv_blocks_kernel": (4, 1),
    "_apply_write_kernel": (4, 1),
    "batch_memcpy_kernel": (3, 1),
    "prepare_inputs_padded_kernel": (3, 2),
    "_prepare_prefill_inputs_kernel": (3, 2),
    "rejection_greedy_sample_triton": (4, 1),
    "rejection_greedy_sample_spec_len_1_triton": (4, 1),
    "_expand_idx_mapping_kernel": (2, 2),
    "_engram_host_uva_gather_dequant_kernel": (3, 1),
    "_engram_req_index_kernel": (1, 1),
    "_engram_gate_kernel": (5, 1),
    "_hash_ids_kernel": (5, 0),
    "_gather_lookback_kernel": (3, 1),
    "_build_packed_cache_slot_mapping_kernel": (3, 2),
    "_update_draft_inputs_kernel": (6, 6),
    "_gather_draft_sampled_kernel": (3, 2),
    "_compute_local_logits_stats_kernel": (2, 3),
    "_probabilistic_rejection_kernel": (1, 4),
    "_resample_kernel": (2, 3),
    "_categorical_finalize_kernel": (3, 2),
    "_fused_eh_norm_kernel": (5, 0),
    "_prepare_decode_inputs_kernel": (4, 1),
    "_prepare_dflash_inputs_kernel": (0, 5),
    "_build_dspark_swa_indices_kernel": (2, 2),
    "compute_slot_mapping_fused_groups_adaptive_kernel": (4, 1),
    "_compute_slot_mapping_fused_groups_kernel": (4, 1),
    "_gather_replay_batch_kernel": (5, 0),
    "_build_c2_ring_metadata_kernel": (5, 0),
    "_build_window_indices_kernel": (1, 2),
    "_pad_v2_replayed_slots_kernel": (4, 1),
}


@pytest.mark.tier0
def test_exact_tail_coverage() -> None:
    assert len(TEMPLATES) == len(_EXPECTED_COUNTS) == 42
    assert set(_BY_ID) == set(_EXPECTED_COUNTS)
    keys = [
        re.sub(r"[^a-z0-9]+", "", key.lower())
        for template in TEMPLATES
        for key in (template.abi_id, *template.aliases)
    ]
    assert len(keys) == len(set(keys))


@pytest.mark.tier0
@pytest.mark.parametrize("name", _EXPECTED_COUNTS)
def test_captured_tensor_slots(name: str) -> None:
    template = _BY_ID[name]
    assert template.ecosystem == "triton"
    assert (len(template.inputs), len(template.outputs)) == _EXPECTED_COUNTS[name]
    for direction, slots in (("input", template.inputs), ("output", template.outputs)):
        for slot in slots:
            assert slot.direction == direction
            assert slot.name == slot.c_name
            assert slot.optional == slot.undefined_means_null
    assert template.notes


@pytest.mark.tier0
def test_distinct_slot_mapping_and_greedy_kernels_resolve_independently() -> None:
    registry = AbiSignatureRegistry(TEMPLATES)
    for name in (
        "_compute_slot_mapping_kernel",
        "_compute_slot_mappings_kernel",
        "_compute_slot_mapping_fused_groups_kernel",
        "compute_slot_mapping_fused_groups_adaptive_kernel",
        "rejection_greedy_sample_triton",
        "rejection_greedy_sample_spec_len_1_triton",
    ):
        assert registry.resolve(name) is _BY_ID[name]


@pytest.mark.tier0
def test_batch_memcpy_destination_is_indirect_and_read_write() -> None:
    template = _BY_ID["batch_memcpy_kernel"]
    assert tuple(slot.c_name for slot in template.inputs) == ("src_ptrs", "dst_ptrs", "sizes")
    assert tuple(slot.c_name for slot in template.outputs) == ("dst_ptrs",)


@pytest.mark.tier0
def test_engram_scales_pointer_is_nullable() -> None:
    template = _BY_ID["_engram_host_uva_gather_dequant_kernel"]
    scales = template.inputs[1]
    assert scales.c_name == "scales_ptrs"
    assert scales.role == "scale"
    assert scales.optional and scales.undefined_means_null


@pytest.mark.tier0
@pytest.mark.parametrize("name", ("_categorical_prepare_mass_kernel", "_categorical_sample_kernel"))
def test_categorical_block_sizes_are_pinned(name: str) -> None:
    template = _BY_ID[name]
    fixed = template.callsite_attrs_for("vllm-ascend")
    assert {attr.attr_name: attr.value for attr in fixed} == {
        "COARSE_BLOCK_SIZE": 8192,
        "FINE_BLOCK_SIZE": 1024,
        "NUM_FINE_BLOCKS": 8,
    }
    assert all(
        re.fullmatch(r"vllm-ascend@[0-9a-f]{40}:.+\.py#L\d+", attr.source_ref) for attr in fixed
    )
