# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for Wave B0b profiler ABI and repro cutovers."""


import pytest
from mindie_agent.contracts.abi_derivation import derive_captured_abi_invocation
from mindie_agent.profiler.analyze.advisor_rules import scan_aicpu_fallbacks
from mindie_agent.profiler.analyze.classify import classify_event
from mindie_agent.profiler.sim_export.sim_bridge_observed import _build_case, _bundle_from_mapping
from mindie_agent.profiler.sources.errors import ProfilerUsageError
from mindie_agent.profiler.sources.sources_db_schema import load_mapping

pytestmark = pytest.mark.tier0


def test_db_mapping_is_deep_copied_for_each_consumer():
    first = load_mapping()
    expected = list(first["db_columns"]["task_required"])
    first["db_columns"]["task_required"].clear()
    assert load_mapping()["db_columns"]["task_required"] == expected


@pytest.mark.parametrize(
    ("layout", "query", "key", "key_format", "extra", "heads"),
    [
        ("BNSD", "2,16,1,128", "2,4,64,128", "BNSD", "", 4),
        ("TND", "2,16,128", "64,4,128", "TND", "", 4),
        ("BSH", "2,1,2048", "2,64,512", "BSH", "", 4),
        ("BNSD", "2,16,1,128", "32,64,4,128", "PA_BSND", ";2,4", 4),
    ],
)
def test_fia_sparse_slots_and_head_axes(layout, query, key, key_format, extra, heads):
    spec = derive_captured_abi_invocation(
        op_type="FusedInferAttentionScoreV3",
        input_shapes=f"{query};{key};{key}{extra}",
        input_dtypes="BF16;BF16;BF16" + (";INT32" if extra else ""),
        input_formats=f"{layout};{key_format};{key_format}" + (";ND" if extra else ""),
        output_shapes=f"{query};2,16,1,1", output_dtypes="BF16;FP32", output_formats="ND;ND",
        explicit_attrs={"num_heads": 16, "input_layout": layout, "scale_value": 0.125, "sparse_mode": 0},
    )
    assert spec.attr_map()["num_kv_heads"].value == heads
    assert "num_key_value_heads" not in spec.attr_map()
    assert spec.status == "partial_missing_attrs"
    if extra:
        assert spec.input_map()["block_table"].shape == (2, 4)
        assert spec.attr_map()["block_size"].value == 64
    else:
        assert spec.attr_map()["block_size"].value is None


def test_surplus_descriptors_cannot_complete_abi():
    spec = derive_captured_abi_invocation(
        op_type="RmsNorm", input_shapes="4,16;16;4", input_dtypes="BF16;BF16;BF16",
        input_formats="ND;ND;ND", output_shapes="4,16;4,1", output_dtypes="BF16;FP32",
        output_formats="ND;ND", explicit_attrs={"epsilon": 1e-5},
    )
    assert spec.status == "partial_missing_shapes"
    assert [item.shape for item in spec.extra_unmatched_inputs] == [(4,)]


def test_cann_taxonomy_uses_type_and_distinguishes_hccl_physical_receive():
    assert classify_event(name="AivKernel", op_type="SwiGlu").cann_family == "GEMM_FFN"
    assert classify_event(name="unseen", task_type="SDMA").block == "SDMA"
    assert classify_event(name="unseen").block == "Unclassified"
    name = "hcom_receive_AicpuKernel_2"
    physical = classify_event(name=name)
    assert physical.cann_family == "HCCL_AICPU_Sched"
    assert (physical.is_comm, physical.is_aicpu, physical.is_hccl_aicpu_shadow) == (True, True, False)
    findings = scan_aicpu_fallbacks(events=[{
        "name": name, "op_type": name, "task_type": "AI_CPU", "is_aicpu": True,
        "start_ns": 1, "end_ns": 50_001,
    }])
    assert findings["hccl_schedule_aicpu_count"] == 0
    assert not findings["findings"]


def test_cann_taxonomy_retains_hccl_scheduler_shadow():
    scheduler = classify_event(name="allreduceAicpuKernel")
    assert scheduler.cann_family == "HCCL_AICPU_Sched"
    assert (scheduler.is_comm, scheduler.is_aicpu, scheduler.is_hccl_aicpu_shadow) == (False, True, True)
    assert (scheduler.block, scheduler.mapping_rule, scheduler.execution_engine) == (
        "Unclassified", "hccl_aicpu_schedule_shadow", "aicpu",
    )


@pytest.mark.parametrize(
    ("name", "abi_id"),
    [
        ("aclnnFlatQuantV2_FlatQuantAICore_FlatQuant", "aclnnFlatQuantV2"),
        ("_triton_rope", "_triton_rope"),
        ("split_qkv_rmsnorm_rope_kernel", "split_qkv_rmsnorm_rope_kernel"),
        ("split_qkv_rmsnorm_rope_simt_kernel", "split_qkv_rmsnorm_rope_simt_kernel"),
        ("_map_to_physical_kernel", "_map_to_physical_kernel"),
        ("_record_expert_tokens_kernel", "_record_expert_tokens_kernel"),
        ("_ngram_scan_kernel", "_ngram_scan_kernel"),
        ("_ngram_finalize_kernel", "_ngram_finalize_kernel"),
        ("_selector_walk_kernel_ascend", "_selector_walk_kernel_ascend"),
        ("aclnnNonzeroV2_NonzeroAiCore_NonZero", "aclnnNonzeroV2"),
        ("hcom_receive__412_0", "HcclRecv"), ("hcom_send_AicpuKernel_2", "HcclSend"),
        ("_post_update_num_computed_tokens_kernel", "_post_update_num_computed_tokens_kernel"),
        ("SparseFlashAttentionVllm", "aclnnSparseFlashAttentionVllm"),
        ("_write_output", "_write_output"), ("_prepare_gdn_kernel", "_prepare_gdn_kernel"),
        ("fused_qkvzba_split_reshape_cat_kernel", "fused_qkvzba_split_reshape_cat_kernel"),
        ("ScatterPaCache", "ScatterPaCache"),
        ("RoepWithSinCosCacheAICore", "aclnnRopeWithSinCosCacheV2"),
        ("_fused_merge_kernel", "_fused_merge_kernel"), ("SearchSorted", "aclnnSearchSorted"),
        ("_dcp_local_seq_lens_kernel", "_dcp_local_seq_lens_kernel"),
        ("sk_368_full_model_start_static_kernel_21", "SuperKernel"),
        ("_penalties_kernel", "_penalties_kernel"),
        ("UniqueWithCountsAndSorting", "UniqueWithCountsAndSorting"),
        ("_pack_t1_peer", "_pack_t1_peer"), ("_bincount_kernel", "_bincount_kernel"),
        ("_pack_prompt_bin_mask_kernel", "_pack_prompt_bin_mask_kernel"),
        ("DynamicMxQuant", "DynamicMxQuant"), ("HcPre", "HcPre"), ("HcPost", "HcPost"),
    ],
)
def test_wave14_instance_and_operator_names(name, abi_id):
    assert derive_captured_abi_invocation(name=name).abi_id == abi_id


def test_sim_bridge_requires_hardware_and_rejects_predictions():
    with pytest.raises(ProfilerUsageError, match="machine.hardware"):
        _build_case({"hardware": None}, {}, ())
    with pytest.raises(ProfilerUsageError, match="unrecognized hardware"):
        _build_case({"hardware": "Ascend910_9999"}, {}, ())
    with pytest.raises(ProfilerUsageError, match=r"nested\[0\].predicted_us"):
        _bundle_from_mapping({"nested": [{"predicted_us": 12}]}, None)


def test_quant_matmul_uses_scale_axes_and_normalizes_nz_weight():
    spec = derive_captured_abi_invocation(
        op_type="QuantBatchMatmulV5", input_shapes="4,64;2,4,16,16;4;32",
        input_dtypes="INT8;INT8;FP32;FP32", input_formats="ND;FRACTAL_NZ;ND;ND",
        output_shapes="4,32", output_dtypes="BF16", output_formats="ND",
        explicit_attrs={"group_size": 32},
    )
    inputs = spec.input_map()
    assert inputs["x1_scale"].shape == (4,)
    assert inputs["x2_scale"].shape == (32,)
    assert inputs["x2"].shape == (64, 32)
    assert inputs["x2"].physical_shape == (2, 4, 16, 16)
    assert "FRACTAL_NZ(C0=16, phys=[2, 4, 16, 16])" in spec.render_call_signature()

    no_weight_scale = derive_captured_abi_invocation(
        op_type="QuantBatchMatmulV5", input_shapes="4,64;64,32;4",
        input_dtypes="INT8;INT8;FP32", input_formats="ND;ND;ND",
        output_shapes="4,32", output_dtypes="BF16", output_formats="ND",
        explicit_attrs={"group_size": 32},
    )
    assert no_weight_scale.status == "partial_missing_shapes"
    assert "x2_scale" in no_weight_scale.missing_required_inputs


def test_grouped_matmul_binds_trailing_group_list():
    spec = derive_captured_abi_invocation(
        op_type="GroupedMatmulV5", input_shapes="8,32;4,32,64;4",
        input_dtypes="BF16;BF16;INT64", input_formats="ND;ND;ND",
        output_shapes="8,64", output_dtypes="BF16", output_formats="ND",
        explicit_attrs={"group_list_type": 1, "split_item": 2, "group_type": 0, "act_type": 0},
    )
    groups = spec.input_map()["group_list"]
    assert groups.abi_index == 8 and groups.shape == (4,)
    assert not spec.extra_unmatched_inputs
