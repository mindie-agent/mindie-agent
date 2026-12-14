# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real-model and real-compose hydration regressions for Wave II-B5a2 typed schemas."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.sim.catalog.serialization import explicit_model
from mindie_agent.sim.compose import compose_case, decode_case
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR, SpeculativeExecutionPolicy
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionPolicy
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.model_catalog import list_models, load_model
from mindie_agent.sim.prediction.frontend.features import FeatureConfig
from mindie_agent.sim.prediction.frontend.mqsmla_builders import _abi_options_from_runtime
from mindie_agent.sim.prediction.mechanism import OperatorPlan
from mindie_agent.sim.prediction.program.stages import KernelProgram
from mindie_agent.sim.schema.case import (
    KvTransferConfigOption,
    QuantizedAllReduceOverride,
    RequestMediaTokensEntry,
    RuntimeSpeculativeInput,
    RuntimeStackContext,
    ScopedTpOverride,
    Software,
    SpineRequestedOptions,
)
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import (
    CachePageGroupMemberSpec,
    CachePageGroupSpec,
    CacheRegionFormatSpec,
    ModelCachePolicy,
    NativeKeypoolCallerSpec,
    cache_region_spec_to_legacy_dict,
)
from mindie_agent.sim.schema.operators import Work
from mindie_agent.sim.schema.stack import ManifestBinding, StackTrackSpec


def _assert_no_instance_dict(instance: object) -> None:
    with pytest.raises(AttributeError):
        object.__getattribute__(instance, "__dict__")


def _assert_no_metadata_attr(instance: object) -> None:
    assert "metadata" not in dir(instance)
    with pytest.raises(AttributeError):
        object.__getattribute__(instance, "metadata")


def test_real_catalog_dit_ngram_and_kimi_hydration() -> None:
    dit_model = load_model("hunyuan-video-dit")
    _assert_no_instance_dict(dit_model)
    assert dit_model.lowering_hints.dit_config.present
    dit = dit_model.lowering_hints.dit_config.value
    assert dit.video_height == 720
    assert dit.video_width == 1280
    assert dit.video_frames == 129
    assert dit.vae_temporal_stride == 4
    assert dit.vae_spatial_stride == 8
    assert dit.patch_size == Slot.of((1, 2, 2))
    assert dit.latent_channels == 16
    assert dit.latent_width() == 64
    assert dit.rope_axes == (16, 56, 56)
    assert dit.text_sequence_len == 256
    assert dit.infer_steps == 50
    assert dit.dit_cache_method == "no_cache"
    assert dit.sparse_attention_op == "no_sparse"
    assert dit.double_stream_layers == 20
    assert dit.single_stream_layers == 40
    assert dit.cfg_branches == 2
    assert dit.cfg_parallel == 1

    longcat = load_model("longcat-flash-lite")
    _assert_no_instance_dict(longcat)
    assert longcat.lowering_hints.ngram_embedding.present
    ngram = longcat.lowering_hints.ngram_embedding.value
    assert ngram.ngram_vocab_size_ratio == 78
    assert ngram.emb_neighbor_num == 4
    assert ngram.emb_split_num == 4

    kimi = load_model("kimi-k3.1")
    _assert_no_instance_dict(kimi)
    assert kimi.cache_policy.cache_allocator == "paired_sfa"
    assert kimi.cache_policy.attention_execution.present
    assert kimi.cache_policy.attention_execution.value.dcp_indexer_sharded is True
    assert kimi.cache_policy.attention_execution.value.dcp_output_merge == "alltoall"

    llama = load_model("llama-3.1-8b")
    assert llama.lowering_hints.rope_parameters.present
    assert llama.lowering_hints.rope_parameters.value.original_max_position_embeddings == Slot.of(8192)
    assert llama.lowering_hints.rope_parameters.value.low_freq_factor == Slot.of(1.0)
    assert llama.lowering_hints.rope_parameters.value.high_freq_factor == Slot.of(4.0)

    for entry in list_models():
        spec = load_model(entry["key"])
        _assert_no_instance_dict(spec)
        _assert_no_metadata_attr(spec)


def test_model_cache_policy_and_lowering_hints_typed_hydration() -> None:
    model = explicit_model({
        "name": "synthetic-b5a2",
        "layers": 4,
        "hidden_size": 256,
        "num_heads": 4,
        "head_dim": 64,
        "intermediate_size": 512,
        "vocab_size": 1024,
        "metadata": {
            "model_type": "fallback_model_type",
            "cache_allocator": "shared_slab_private_aux",
            "declared_cache_allocator": "component",
            "cache_allocator_selection": "selected_layers_have_no_paired_mla_regions",
            "cache_representations": {
                "mla_kv": {
                    "dtype": "fp8_e4m3",
                    "group_size": 128,
                    "scale_dtype": "fp32",
                    "suffix_elements": 64,
                    "suffix_dtype": "bf16",
                    "alignment": 32,
                    "packed_elements": 1,
                },
            },
            "native_keypool_caller": {"tail_capacity": 64},
            "mla_head_padding": {
                "implementation": "ascend_mla_head_padding",
                "timing_boundary": "expanded_semantic",
                "layers": {
                    "0": {
                        "logical_heads": 1,
                        "physical_heads": 4,
                        "tp": 8,
                        "prepared_weight_policy": "retain_original_prefill_weights",
                        "capacity_basis": "upper_bound_nd_parent_aliasing_unresolved",
                    },
                },
            },
            "kda_input_projection": {
                "implementation": "ascend_kda_mixed_projection",
                "layers": {
                    "1": {
                        "dtype": "bf16",
                        "decay_rows": 128,
                        "resident_policy": "retain_original_f_a_f_b_and_add_composed_f",
                    },
                },
            },
            "causal_conv_update": {
                "implementation": "ascend_causal_conv_update",
                "layers": {
                    "1": {
                        "dtype": "fp16",
                        "state_history_slots": 3,
                        "conv_width": 256,
                        "state_layout": "slots_history_channels",
                        "prepared_weight_policy": "retain_original_fp32_checkpoint_weight",
                    },
                },
            },
            "prepared_mx32_matrix": {
                "layers": {"0": ["q_b", "o_a", "o_b"]},
                "projection_recipes": ["q_b", "grouped_output_a", "grouped_output_b"],
                "scale_storage": "replace_checkpoint_scales",
                "preparation_boundary": "declared_post_load_residency",
            },
            "rope_parameters": {"rope_type": "yarn", "rope_theta": 50000.0},
            "mla_use_nope": True,
            "layer_quant_overrides": {
                "layers": {
                    "0": {
                        "weight_format": "fp8_e4m3",
                        "activation_format": "fp8_e4m3",
                        "category_overrides": {
                            "routed_expert": {
                                "weight_format": "fp4_e2m1",
                                "expert_quant_count": 8,
                                "expert_quant_overrides": [
                                    {"expert_indices": [0, 1], "fields": {"weight_format": "bf16"}},
                                ],
                            },
                        },
                    },
                },
                "native_layers": {
                    "3": {"weight_format": "int8", "kv_dtype": "int8"},
                },
            },
            "dit_config": {"patch_size": 2, "latent_channels": 16},
        },
    })
    _assert_no_instance_dict(model)
    _assert_no_metadata_attr(model)
    assert "metadata" not in model.to_dict()
    assert model.source_model_type == "fallback_model_type"
    assert model.cache_policy.cache_allocator == "shared_slab_private_aux"
    assert model.cache_policy.declared_cache_allocator == "component"
    assert model.cache_policy.cache_allocator_selection == "selected_layers_have_no_paired_mla_regions"
    reg = model.cache_policy.region_spec("mla_kv").value
    assert reg.suffix_dtype == "bf16"
    assert reg.alignment == 32
    reg_dict = cache_region_spec_to_legacy_dict(reg)
    assert reg_dict["suffix_dtype"] == "bf16"
    assert reg_dict["alignment"] == 32

    assert model.cache_policy.native_keypool_caller == Slot.of(NativeKeypoolCallerSpec(tail_capacity=64, enabled=True))
    pad = model.cache_policy.mla_head_padding.value
    assert pad.implementation == "ascend_mla_head_padding"
    layer0 = pad.layer_for(0).value
    assert (layer0.logical_heads, layer0.physical_heads, layer0.tp) == (1, 4, 8)

    kda_hint = model.lowering_hints.kda_input_projection.value
    assert kda_hint.layer_for(1).value.dtype == "bf16"
    assert kda_hint.layer_for(1).value.decay_rows == 128

    conv_hint = model.lowering_hints.causal_conv_update.value
    assert conv_hint.layer_for(1).value.dtype == "fp16"
    assert conv_hint.layer_for(1).value.state_history_slots == 3
    assert conv_hint.layer_for(1).value.conv_width == 256

    mx_hint = model.lowering_hints.prepared_mx32_matrix.value
    assert mx_hint.layer_for(0).value.matrix_names == ("q_b", "o_a", "o_b")
    assert mx_hint.scale_storage == "replace_checkpoint_scales"

    assert model.lowering_hints.rope_parameters.present
    assert model.lowering_hints.rope_parameters.value.mla_use_nope == Slot.of(True)
    assert model.lowering_hints.has_expert_quant_overrides is True
    ov0 = model.lowering_hints.lookup_layer_quant_override(0).value
    assert ov0.weight_format == "fp8_e4m3"
    assert ov0.has_expert_overrides is True
    assert ov0.category_overrides[0].category == "routed_expert"
    ov_native = model.lowering_hints.lookup_layer_quant_override(99, native_layer_id=3).value
    assert ov_native.weight_format == "int8"
    assert ov_native.kv_dtype == "int8"

    assert model.lowering_hints.dit_config.value.patch_size == Slot.of((2,))
    assert model.lowering_hints.dit_config.value.latent_width() == 32


def test_real_composed_cases_hydrate_index_geometry_speculative_and_track_report() -> None:
    kimi_case = decode_case(compose_case(
        "kimi-k3.1",
        "a3",
        prompt_tokens=4096,
        output_tokens=128,
        concurrency=16,
        tp=8,
        dp=1,
        ep=8,
        enable_pcp_o_proj_weight_sharding=True,
        enable_sfa_dcp_sharded_indexer=True,
        dcp_q_replicate=True,
    ))
    rt = kimi_case.runtime
    _assert_no_instance_dict(rt)
    _assert_no_metadata_attr(rt)
    assert "metadata" not in rt.to_dict()
    assert rt.execution_overrides.index_cache_page_geometry.present
    geom = rt.execution_overrides.index_cache_page_geometry.value
    assert geom.manager_block_size > 0
    assert geom.default_kernel_block_size > 0
    assert geom.pages_per_manager_block > 0
    assert len(geom.layers) > 0
    assert geom.layer_for(geom.layers[0].layer_key).present
    assert rt.stack_context.feature_track_report.present
    assert rt.stack_context.feature_track_report.value.feature_track == "shipping"
    assert rt.stack_context.scenario_declared == Slot.of(True)
    assert rt.sharding_overrides.enable_pcp_o_proj_weight_sharding is True
    assert rt.sharding_overrides.enable_sfa_dcp_sharded_indexer == Slot.of(True)
    assert rt.sharding_overrides.dcp_q_replicate is True

    rt_roundtrip = Software.from_mapping(rt.to_dict())
    _assert_no_instance_dict(rt_roundtrip)
    assert rt_roundtrip.execution_overrides.index_cache_page_geometry == rt.execution_overrides.index_cache_page_geometry
    assert rt_roundtrip.stack_context.feature_track_report == rt.stack_context.feature_track_report
    assert rt_roundtrip.sharding_overrides == rt.sharding_overrides
    assert rt_roundtrip.stack_context == rt.stack_context

    v41_case = decode_case(compose_case(
        "deepseek-v4.1",
        "a3",
        prompt_tokens=4096,
        output_tokens=128,
        concurrency=16,
        tp=8,
        dp=1,
        ep=8,
        mtp_proposal_tokens=3,
        draft_max_model_len=8192,
    ))
    spec_in = v41_case.runtime.speculative_input
    assert spec_in.draft_proposal_tokens == 3
    assert spec_in.draft_proposal_count == 3
    assert spec_in.draft_mode in {"mtp", "dspark"}
    assert spec_in.draft_max_model_len == 8192
    v41_rt = Software.from_mapping(v41_case.runtime.to_dict())
    assert v41_rt.speculative_input == spec_in


def test_software_hydration_covers_all_speculative_sharding_execution_context_and_provenance_gaps() -> None:
    rt = Software.from_mapping({
        "metadata": {
            "device_arch": "A3",
            "deployment_mode": "pd_decode",
            "model_runner_v2": False,
            "scenario_declared": False,
            "recover_ssm": True,
            "kda_parallel_axis": "tp_x_pcp",
            "draft_mode": "ngram_gpu",
            "spec_tokens": 4,
            "draft_proposal_tokens": [2, 3],
            "draft_capture_bucket": 16,
            "multi_module_mtp_n_predict": 3,
            "num_speculative_state_blocks": 6,
            "num_prefill_checkpoint_blocks": 2,
            "mamba_cache_mode": "align",
            "mamba_cache_dtype": "bfloat16",
            "mamba_ssm_cache_dtype": "float32",
            "record_stride": 5,
            "speculative_contract": {"archetype": "mtp", "spec_method": "mtp", "num_speculative_tokens": 4, "draft_tp": 2},
            "speculative_config": {"draft_max_model_len": 16384, "max_model_len": 32768},
            "speculative": {"draft_len": 3, "acceptance": [0.9, 0.8, 0.7]},
            "cp_kv_cache_interleave_size": 256,
            "mm_encoder_tp_mode": "data",
            "stack_extra_config": {
                "dcp_indexer_sharded": True,
                "enable_dcp_q_replicate": True,
                "universal_dcp_query_gather": False,
                "sfa_dcp_imbalance": 1.25,
                "enable_pcp_w8a8_allgather": True,
            },
            "gbsa_cache_layout": "int8_fa3",
            "cache_allocator": "shared_slab",
            "kv_pool_storage": "flat_slab",
            "vision_accounting": "full_checkpoint",
            "kv_cache_memory_bytes": 1073741824,
            "num_gpu_blocks_override": 2048,
            "handoff_tpot_ms": 1.75,
            "startup_memory_profile": {
                "total_hbm_bytes": 68719476736,
                "peak_activation_bytes": 4294967296,
                "non_torch_bytes": 1073741824,
            },
            "offload": {"expert_ddr_ratio": 0.5, "weight_ddr_ratio": 0.25, "kvc_ddr_ratio": 0.2, "ddr_bw_gbps": 200.0},
            "offload_policy": True,
            "sparse_kv_offload": {
                "implementation": "ascend_sparse_kv_offload",
                "options": {"use_fused_copy_sfa": True, "keep_device_kv_cache": False, "num_shared_layers": 2},
                "block_size": 128,
                "kv_row_bytes": 576,
                "index_row_bytes": 128,
                "kv_row_bytes_by_layer": {"0": 576, "1": 640},
                "offload_layers": [0, 1],
                "offload_layers_by_stage": [[0], [1]],
                "static_npu_bytes_per_stage_rank": [1048576, 1048576],
                "topk_buffer_size": 2048,
                "dram_max_tokens_per_dp": 65536,
            },
            "token_owner_partition": [[0, 64], [64, 128]],
            "diagnostic_gaps": "missing_kv_capture",
            "single_spine": {
                "stack_id": "vllm-ascend",
                "contract_inputs": {
                    "requested_options": {"cudagraph_capture_sizes": [1, 2, 4, 8]},
                },
                "scenario_contract": {
                    "speculative_policy": {"spec_method": "mtp", "num_speculative_tokens": 3},
                },
            },
            "profiler_provenance": {"source_kind": "msprof_capture", "schema_version": "v1"},
            "observed_profile": {"step_time_ms": 12.5},
            "bridge_summary": {"system": {"hardware": "Ascend910_9362"}},
            "capture_model_config": {"vision_config": {"hidden_size": 1024}},
            "profile_step": {
                "step_id": "s0",
                "phase": "decode",
                "scope": "model",
                "query_tokens": [1],
                "context_tokens": [4096],
                "sequences": [{"request_id": "r0", "prompt_tokens": 4096, "samples": True}],
                "replica_assignment": {"r0": 0},
            },
        },
    })
    _assert_no_instance_dict(rt)
    _assert_no_metadata_attr(rt)

    assert rt.stack_context.target_arch == "A3"
    assert rt.stack_context.deployment_role == "pd_decode"
    assert rt.stack_context.model_runner_v2 == Slot.of(False)
    assert rt.stack_context.scenario_declared == Slot.of(False)
    assert rt.model_runner_v2 is False
    assert rt.recover_ssm is True

    spec = rt.speculative_input
    assert spec.draft_mode == "ngram_gpu"
    assert spec.num_speculative_tokens == 4
    assert spec.draft_proposal_tokens == (2, 3)
    assert spec.draft_proposal_count == 3
    assert spec.speculative_draft_tensor_parallel_size == 2
    assert spec.draft_max_model_len == 16384
    assert spec.draft_capture_bucket == Slot.of(16)
    assert spec.multi_module_mtp_n_predict == 3
    assert spec.num_speculative_state_blocks == Slot.of(6)
    assert spec.num_prefill_checkpoint_blocks == 2
    assert spec.mamba_cache_mode == "align"
    assert spec.mamba_cache_dtype == "bf16"
    assert spec.mamba_ssm_cache_dtype == "fp32"
    assert spec.record_stride == Slot.of(5)
    assert spec.speculative_contract.present
    assert spec.speculative_contract.value.draft_tp == 2
    assert spec.speculative_spec.present
    assert spec.speculative_spec.value.draft_len == 3
    assert spec.speculative_spec.value.acceptance == Slot.of((0.9, 0.8, 0.7))

    shard = rt.sharding_overrides
    assert shard.kda_parallel_axis == "tp_x_pcp"
    assert shard.cp_kv_cache_interleave_size == 256
    assert shard.mm_encoder_tp_mode == "data"
    assert shard.enable_sfa_dcp_sharded_indexer == Slot.of(True)
    assert shard.dcp_q_replicate is True
    assert shard.universal_dcp_query_gather == Slot.of(False)
    assert shard.dcp_sparse_imbalance == Slot.of(1.25)
    assert shard.pcp_w8a8_quantized_allgather is True

    exe = rt.execution_overrides
    assert exe.gbsa_cache_layout == "int8_fa3"
    assert exe.cache_allocator == "shared_slab"
    assert exe.kv_pool_storage == "flat_slab"
    assert exe.vision_accounting.present
    assert exe.vision_accounting.value.mode == "full_checkpoint"
    assert exe.kv_cache_memory_bytes == Slot.of(1073741824)
    assert exe.num_gpu_blocks_override == Slot.of(2048)
    assert exe.handoff_tpot_ms == Slot.of(1.75)
    assert exe.startup_memory_profile.present
    assert exe.startup_memory_profile.value.total_hbm_bytes == 68719476736
    assert exe.offload.present
    assert exe.offload.value.expert_ddr_ratio == 0.5
    assert exe.offload.value.weight_ddr_ratio == 0.25
    assert exe.offload_policy.present
    assert exe.sparse_kv_offload is True
    assert exe.sparse_kv_offload_budget.present
    budget = exe.sparse_kv_offload_budget.value
    assert budget.block_size == 128
    assert budget.kv_row_bytes_for(1) == 640
    assert budget.offload_layers == (0, 1)
    assert budget.offload_layers_by_stage == ((0,), (1,))
    assert budget.static_npu_bytes_per_stage_rank == Slot.of((1048576.0, 1048576.0))
    assert budget.dram_max_tokens_per_dp == 65536
    assert exe.rank_token_owners.present
    assert exe.rank_token_owners.value.spans == ((0, 64), (64, 128))

    assert rt.admission.diagnostic_gaps == ("missing_kv_capture",)
    assert rt.spine_contract.present
    assert rt.spine_contract.value.requested_options.cudagraph_capture_sizes == Slot.of((1, 2, 4, 8))
    assert rt.spine_contract.value.speculative_policy_method == "mtp"
    assert rt.spine_contract.value.speculative_policy_tokens == 3

    assert rt.profiler_provenance.present
    prov = rt.profiler_provenance.value
    assert prov.source_kind == "msprof_capture"
    assert prov.profile_step_geometry.present
    step_wire = prov.profile_step_geometry.value.to_wire_dict()
    assert step_wire["step_id"] == "s0"
    assert step_wire["phase"] == "decode"
    assert step_wire["replica_assignment"] == {"r0": 0}

    # Bidirectional round-trip Software.from_mapping(to_dict())
    roundtripped = Software.from_mapping(rt.to_dict())
    _assert_no_instance_dict(roundtripped)
    assert roundtripped.recover_ssm is True
    assert roundtripped.stack_context == rt.stack_context
    assert roundtripped.admission == rt.admission
    assert roundtripped.speculative_input == rt.speculative_input
    assert roundtripped.sharding_overrides == rt.sharding_overrides
    assert roundtripped.execution_overrides == rt.execution_overrides
    assert roundtripped.spine_contract == rt.spine_contract
    assert roundtripped.profiler_provenance == rt.profiler_provenance


def test_b5_clobber_guards_and_tristate_defaults() -> None:
    default_rt = Software()
    assert default_rt.stack_context.model_runner_v2 == EMPTY_SLOT
    assert default_rt.stack_context.scenario_declared == EMPTY_SLOT
    assert default_rt.model_runner_v2 is False

    # 1. replace(rt, stack_context=...) and replace(rt, recover_ssm=False) must never be clobbered.
    rt_meta = Software.from_mapping({"metadata": {"target_arch": "A2", "recover_ssm": True}})
    rt_over = replace(
        rt_meta,
        stack_context=RuntimeStackContext(target_arch="A5", scenario_declared=Slot.of(True)),
        recover_ssm=False,
    )
    assert rt_over.stack_context.target_arch == "A5"
    assert rt_over.stack_context.scenario_declared == Slot.of(True)
    assert rt_over.recover_ssm is False

    # 2. Software.from_mapping with mixed metadata + explicit typed section & explicit recover_ssm=False.
    rt_mixed = Software.from_mapping({
        "recover_ssm": False,
        "stack_context": {"target_arch": "A5", "deployment_role": "pd_prefill"},
        "metadata": {"target_arch": "A2", "recover_ssm": True, "gbsa_cache_layout": "int8_fa3"},
    })
    assert rt_mixed.recover_ssm is False
    assert rt_mixed.stack_context.target_arch == "A5"
    assert rt_mixed.stack_context.deployment_role == "pd_prefill"
    assert rt_mixed.execution_overrides.gbsa_cache_layout == "int8_fa3"

    # 3. replace(model, language_model_only=..., cache_policy=...) must never be clobbered.
    model = explicit_model({
        "name": "clobber-guard",
        "layers": 2,
        "hidden_size": 128,
        "num_heads": 2,
        "head_dim": 64,
        "intermediate_size": 256,
        "vocab_size": 512,
        "metadata": {"language_model_only": False, "cache_allocator": "standard"},
    })
    updated_model = replace(
        model,
        language_model_only=True,
        cache_policy=ModelCachePolicy(
            cache_allocator="paired_sfa",
            cache_representations=(CacheRegionFormatSpec(region_key="mla_kv", dtype="fp8_e4m3", alignment=16),),
        ),
    )
    assert updated_model.language_model_only is True
    assert updated_model.cache_policy.cache_allocator == "paired_sfa"
    assert updated_model.cache_policy.region_spec("mla_kv").value.alignment == 16

    # 4. SpineRequestedOptions.to_adapter_mapping preserves cudagraph_capture_sizes.
    opts = SpineRequestedOptions.from_mapping({"cudagraph_capture_sizes": [1, 4, 8]})
    assert opts.cudagraph_capture_sizes == Slot.of((1, 4, 8))
    assert opts.to_adapter_mapping()["cudagraph_capture_sizes"] == [1, 4, 8]


def test_recover_ssm_explicit_typed_precedence_over_legacy_metadata() -> None:
    # 1. Explicit recover_ssm=False wins over wire metadata["recover_ssm"]=True.
    rt_false = Software.from_mapping({"recover_ssm": False, "metadata": {"recover_ssm": True}})
    assert rt_false.recover_ssm is False

    # 2. Explicit recover_ssm=True wins over wire metadata["recover_ssm"]=False.
    rt_true = Software.from_mapping({"recover_ssm": True, "metadata": {"recover_ssm": False}})
    assert rt_true.recover_ssm is True

    # 3. Typed replace preserves recover_ssm without any metadata attribute on Software.
    rt_rep_false = replace(rt_false, max_num_seqs=128)
    assert rt_rep_false.recover_ssm is False
    rt_rep_true = replace(rt_true, max_num_seqs=128)
    assert rt_rep_true.recover_ssm is True

    # 4. Explicit engine_feature_essence or speculative_policy preserves recover_ssm=False.
    rt_essence = Software(
        engine_feature_essence=Slot.of(
            EngineFeatureEssenceIR(
                speculative=SpeculativeExecutionPolicy(
                    method="mtp",
                    draft_mode="mtp",
                    num_speculative_tokens=2,
                    acceptance_mode="uniform_geometric",
                    recover_recurrent_state_enabled=False,
                ),
            ),
        ),
    )
    assert rt_essence.recover_ssm is False
    rt_spec_policy = Software.from_mapping({
        "metadata": {"recover_ssm": True},
        "speculative_input": {
            "speculative_policy": {
                "method": "mtp",
                "draft_mode": "mtp",
                "num_speculative_tokens": 2,
                "acceptance_mode": "uniform_geometric",
                "recover_recurrent_state_enabled": False,
            },
        },
    })
    assert rt_spec_policy.recover_ssm is False
    rt_typed_policy = Software(
        speculative_input=RuntimeSpeculativeInput(
            speculative_policy=Slot.of(
                SpeculativeExecutionPolicy(
                    method="mtp",
                    draft_mode="mtp",
                    num_speculative_tokens=2,
                    acceptance_mode="uniform_geometric",
                    recover_recurrent_state_enabled=False,
                ),
            ),
        ),
    )
    assert rt_typed_policy.recover_ssm is False

    # 5. Wire metadata["recover_ssm"] still hydrates when recover_ssm is omitted at ingress.
    rt_wire_map = Software.from_mapping({"metadata": {"recover_ssm": True}})
    assert rt_wire_map.recover_ssm is True
    _assert_no_metadata_attr(rt_wire_map)


def test_b5a3_sharding_qar_attnres_speculative_media_and_page_group_hydration() -> None:
    base_groups_raw: list[dict[str, object]] = [
        {
            "layers": [0, 1],
            "tokens_per_page": 128,
            "bytes_per_layer_page": 73728,
            "components": ["mla_kv"],
            "resident_tokens": 0,
        },
        {
            "members": [{"layer": 2, "component": "index_k"}],
            "tokens_per_page": 64,
            "bytes_per_group_page": 8192,
            "allocation": "max_model_len",
            "metadata_scan": "all",
            "auxiliary": True,
        },
    ]
    rt = Software.from_mapping({
        "metadata": {
            "force_eplb_mode": "mc2_tp",
            "enable_ep_alltoall": True,
            "ep_ranks_per_node": 16,
            "quantized_all_reduce_config": {"enable": True, "min_numel": 1},
            "attnres_shipping_arch": "A5",
            "draft_proposal_tokens": 0,
            "num_speculative_tokens": 3,
            "draft_accept_tokens": 1,
            "media_tokens_by_request": '{"req_b": 256, "req_a": 512}',
            "sparse_kv_offload_base_page_groups": base_groups_raw,
        },
    })
    _assert_no_instance_dict(rt)

    # 1. RuntimeShardingOverrides new EPLB + EP alltoall + QAR fields.
    assert rt.sharding_overrides.force_eplb_mode == "mc2_tp"
    assert rt.sharding_overrides.enable_ep_alltoall is True
    assert rt.sharding_overrides.ep_ranks_per_node == 16
    assert rt.sharding_overrides.quantized_allreduce == Slot.of(
        QuantizedAllReduceOverride(enabled=True, min_numel=Slot.of(1)),
    )

    # stack_extra_config.quantized_all_reduce_config fallback.
    rt_extra_qar = Software.from_mapping({
        "metadata": {
            "stack_extra_config": {"quantized_all_reduce_config": {"enable": True, "min_numel": 2048}},
        },
    })
    assert rt_extra_qar.sharding_overrides.quantized_allreduce == Slot.of(
        QuantizedAllReduceOverride(enabled=True, min_numel=Slot.of(2048)),
    )

    # 2. attnres_shipping_arch on RuntimeExecutionOverrides.
    assert rt.execution_overrides.attnres_shipping_arch == "A5"

    # 3. RuntimeSpeculativeInput explicit-0 vs undeclared distinction + draft_accept_tokens.
    assert rt.speculative_input.draft_proposal_tokens == 0
    assert rt.speculative_input.draft_proposal_tokens_declared is True
    assert rt.speculative_input.num_speculative_tokens == 3
    assert rt.speculative_input.num_speculative_tokens_declared is True
    assert rt.speculative_input.declared_proposal_tokens == Slot.of(0)
    assert rt.speculative_input.draft_accept_tokens == Slot.of(1.0)

    rt_undeclared = Software.from_mapping({"metadata": {"draft_mode": "mtp"}})
    assert rt_undeclared.speculative_input.draft_proposal_tokens_declared is False
    assert rt_undeclared.speculative_input.num_speculative_tokens_declared is False
    assert rt_undeclared.speculative_input.declared_proposal_tokens == EMPTY_SLOT
    assert rt_undeclared.speculative_input.draft_accept_tokens == EMPTY_SLOT

    rt_num_zero = Software.from_mapping({"metadata": {"num_speculative_tokens": 0}})
    assert rt_num_zero.speculative_input.draft_proposal_tokens_declared is False
    assert rt_num_zero.speculative_input.num_speculative_tokens_declared is True
    assert rt_num_zero.speculative_input.declared_proposal_tokens == Slot.of(0)

    # 4. media_tokens_by_request hydration (JSON string & mapping).
    assert rt.media_engram.request_media_tokens == (
        RequestMediaTokensEntry(request_id="req_a", tokens=512),
        RequestMediaTokensEntry(request_id="req_b", tokens=256),
    )
    assert rt.media_engram.tokens_for("req_a") == 512
    assert rt.media_engram.tokens_for("missing") == 0

    rt_media_map = Software.from_mapping({"metadata": {"media_tokens_by_request": {"req_x": 128}}})
    assert rt_media_map.media_engram.request_media_tokens == (
        RequestMediaTokensEntry(request_id="req_x", tokens=128),
    )

    # 5. Structured sparse_kv_offload_base_page_groups on Software and ModelSpec.
    expected_groups = (
        CachePageGroupSpec(
            layers=(0, 1),
            tokens_per_page=128,
            bytes_per_layer_page=73728,
            components=("mla_kv",),
            resident_tokens=Slot.of(0),
        ),
        CachePageGroupSpec(
            members=(CachePageGroupMemberSpec(layer=2, component="index_k"),),
            tokens_per_page=64,
            bytes_per_group_page=8192,
            allocation="max_model_len",
            metadata_scan="all",
            auxiliary=True,
        ),
    )
    assert rt.execution_overrides.sparse_kv_offload_base_page_groups == Slot.of(expected_groups)
    assert expected_groups[0].to_wire_dict() == {
        "layers": [0, 1],
        "components": ["mla_kv"],
        "tokens_per_page": 128,
        "bytes_per_layer_page": 73728,
        "resident_tokens": 0,
    }
    assert expected_groups[1].to_wire_dict() == {
        "members": [{"layer": 2, "component": "index_k"}],
        "tokens_per_page": 64,
        "bytes_per_group_page": 8192,
        "allocation": "max_model_len",
        "metadata_scan": "all",
        "auxiliary": True,
    }

    # Explicit empty [] preserves Slot.of(()) vs absent EMPTY_SLOT.
    rt_empty_pg = Software.from_mapping({"metadata": {"sparse_kv_offload_base_page_groups": []}})
    assert rt_empty_pg.execution_overrides.sparse_kv_offload_base_page_groups == Slot.of(())
    assert Software().execution_overrides.sparse_kv_offload_base_page_groups == EMPTY_SLOT

    model_pg = explicit_model({
        "name": "sparse-pg-test",
        "layers": 4,
        "hidden_size": 256,
        "num_heads": 4,
        "head_dim": 64,
        "intermediate_size": 512,
        "vocab_size": 1024,
        "metadata": {"sparse_kv_offload_base_page_groups": base_groups_raw},
    })
    _assert_no_instance_dict(model_pg)
    _assert_no_metadata_attr(model_pg)
    assert model_pg.cache_policy.sparse_kv_offload_base_page_groups == Slot.of(expected_groups)
    model_pg_rt = explicit_model(model_pg.canonical_fields(project_json))
    assert model_pg_rt.cache_policy.sparse_kv_offload_base_page_groups == Slot.of(expected_groups)

    # 6. Full round-trip Software.from_mapping(rt.to_dict()).
    rt_rt = Software.from_mapping(rt.to_dict())
    _assert_no_instance_dict(rt_rt)
    assert rt_rt.sharding_overrides == rt.sharding_overrides
    assert rt_rt.execution_overrides == rt.execution_overrides
    assert rt_rt.speculative_input == rt.speculative_input
    assert rt_rt.media_engram == rt.media_engram
    rt_empty_rt = Software.from_mapping(rt_empty_pg.to_dict())
    assert rt_empty_rt.execution_overrides.sparse_kv_offload_base_page_groups == Slot.of(())


def test_b5a4_speculative_policy_sharding_context_and_execution_hydration() -> None:
    rt = Software.from_mapping({
        "metadata": {
            "hardware_sku": "Ascend910_9362",
            "stack_track": "shipping",
            "va_recommended": False,
            "va_profile": {"name": "a3_dsv41", "sp": True, "hardware_arch": "A3"},
            "wy_cube_speculative_verify": True,
            "async_recover_ssm_commit": True,
            "recover_ssm_readiness": "shipping",
            "execution_policy": {
                "production": True,
                "va_recommended": False,
                "mlapo": True,
                "sp": True,
                "sp_source": "profile",
                "host_dma_sources": {"h2d": "sku_default", "host_memory": "explicit_link"},
            },
            "moe_comm_mode": "dynamic",
            "moe_dynamic_comm_enabled": True,
            "moe_dynamic_default_max_seqs": 256,
            "kda_pcp_head_sharding": False,
            "scoped_tp_config": {"oproj_tensor_parallel_size": 2, "embedding_tp": 2, "lmhead_tp": 4},
            "enable_mlapo": False,
            "stack_extra_config": {"enable_mlapo": True},
            "is_strided_kv_cache": True,
            "kv_transfer_config": {
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "is_kv_consumer": True,
                "is_kv_producer": False,
            },
            "analytical_implementations": ["kda", "mla_fallback"],
        },
    })
    _assert_no_instance_dict(rt)

    # 1. RuntimeStackContext additions + tri-state va_recommended_explicit.
    ctx = rt.stack_context
    assert ctx.hardware_sku == "Ascend910_9362"
    assert ctx.stack_track == "shipping"
    assert ctx.va_recommended is False
    assert ctx.va_recommended_explicit == Slot.of(False)
    assert ctx.va_profile_present is True
    assert ctx.va_profile_sp == Slot.of(True)
    assert ctx.va_profile_name == "a3_dsv41"
    assert ctx.va_profile_hardware_arch == "A3"
    assert Software().stack_context.va_recommended_explicit == EMPTY_SLOT

    # 2. RuntimeSpeculativeInput additions.
    spec = rt.speculative_input
    assert spec.wy_cube_speculative_verify is True
    assert spec.async_recover_ssm_commit is True
    assert spec.recover_ssm_readiness == "shipping"

    # 3. OpExecutionPolicy additions + sp_source closed set ("profile" and "raw_eager").
    assert rt.execution_overrides.execution_policy.present
    pol = rt.execution_overrides.execution_policy.value
    assert pol == OpExecutionPolicy(
        production=Slot.of(True),
        va_recommended=Slot.of(False),
        mlapo=Slot.of(True),
        sp=Slot.of(True),
        sp_source=Slot.of("profile"),
        host_dma_h2d_source="sku_default",
        host_dma_memory_source="explicit_link",
    )
    rt_eager = Software.from_mapping({
        "metadata": {
            "execution_policy": {"raw_eager": True, "production": False, "mlapo": False, "sp_source": "raw_eager"},
        },
    })
    assert rt_eager.execution_overrides.execution_policy.present
    eager_pol = rt_eager.execution_overrides.execution_policy.value
    assert eager_pol.raw_eager == Slot.of(True)
    assert eager_pol.production == Slot.of(False)
    assert eager_pol.mlapo == Slot.of(False)
    assert eager_pol.sp_source == Slot.of("raw_eager")

    # 4. RuntimeShardingOverrides additions + stack_extra_config fallback + embedding_tensor_parallel_size alias.
    shard = rt.sharding_overrides
    assert shard.moe_comm_mode == "dynamic"
    assert shard.moe_dynamic_comm_enabled == Slot.of(True)
    assert shard.moe_dynamic_default_max_seqs == 256
    assert shard.kda_pcp_head_sharding == Slot.of(False)
    assert shard.scoped_tp_config == Slot.of(
        ScopedTpOverride(o_proj_tp_size=2, embed_tp_size=2, lmhead_tp_size=4),
    )
    rt_extra_scoped = Software.from_mapping({
        "metadata": {
            "embedding_tensor_parallel_size": 2,
            "stack_extra_config": {
                "scoped_tp_config": {"mlp_tensor_parallel_size": 4, "lmhead_tensor_parallel_size": 2},
                "enable_mlapo": True,
            },
        },
    })
    assert rt_extra_scoped.sharding_overrides.embed_tp_size == 2
    assert rt_extra_scoped.sharding_overrides.scoped_tp_config == Slot.of(
        ScopedTpOverride(mlp_tp_size=4, lmhead_tp_size=2),
    )
    assert rt_extra_scoped.execution_overrides.enable_mlapo == Slot.of(True)

    # 5. RuntimeExecutionOverrides additions + enable_mlapo precedence (top-level > stack_extra_config / mlapo).
    exe = rt.execution_overrides
    assert exe.enable_mlapo == Slot.of(False)
    assert exe.is_strided_kv_cache is True
    assert exe.kv_transfer_config == Slot.of(
        KvTransferConfigOption(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_consumer",
            is_kv_consumer=Slot.of(True),
            is_kv_producer=Slot.of(False),
        ),
    )
    assert exe.analytical_implementations == ("kda", "mla_fallback")

    rt_mlapo_alias = Software.from_mapping({"metadata": {"mlapo": True}})
    assert rt_mlapo_alias.execution_overrides.enable_mlapo == Slot.of(True)
    assert Software().execution_overrides.enable_mlapo == EMPTY_SLOT

    # 6. Full bidirectional round-trip Software.from_mapping(rt.to_dict()) preserves every new field.
    rt_rt = Software.from_mapping(rt.to_dict())
    _assert_no_instance_dict(rt_rt)
    assert rt_rt.stack_context == rt.stack_context
    assert rt_rt.speculative_input == rt.speculative_input
    assert rt_rt.sharding_overrides == rt.sharding_overrides
    assert rt_rt.execution_overrides == rt.execution_overrides
    rt_eager_rt = Software.from_mapping(rt_eager.to_dict())
    assert rt_eager_rt.execution_overrides.execution_policy == Slot.of(eager_pol)
    rt_default_rt = Software.from_mapping(Software().to_dict())
    assert rt_default_rt.stack_context.va_recommended_explicit == EMPTY_SLOT
    assert rt_default_rt.execution_overrides.enable_mlapo == EMPTY_SLOT


def test_b5_fix3_tail_schema_hydration_and_roundtrip() -> None:
    readiness_doc: JsonObject = {"schema": "mindie-profiler/collective-readiness/1", "calls": []}
    profile_doc: JsonObject = {"schema": "mindie-sim/collective-participant-profile/1", "calls": []}
    rt = Software.from_mapping({
        "metadata": {
            "arch_family": " a6-prereq ",
            "draft_sample_method": " Probabilistic ",
            "stack_extra_config": {"sfa_dcp_force_tmajor_restore": True, "fuse_muls_add": False},
            "moe_dispatch_quantization": "routed_expert",
            "eplb_peak_to_avg": 1.25,
            "ep_overlap_ratio": 0.25,
            "enable_group_send": False,
            "shared_expert_layout": "tp_sharded",
            "shared_expert_parallel_mode": "TENSOR_PARALLEL",
            "moe_grouped_gemm_rows": "full_eager_allocation",
            "moe_mega_moe_supported": True,
            "multistream_dsv4_dsa_overlap": False,
            "resource_fusion": False,
            "collective_readiness": readiness_doc,
            "collective_participant_profile": profile_doc,
        },
    })
    _assert_no_instance_dict(rt)

    # 1. Relaxed target_arch preserves dynamic extension SoC names.
    assert rt.stack_context.target_arch == "A6-PREREQ"
    rt_unreg = Software.from_mapping({"metadata": {"arch_family": "unregistered-arch"}})
    assert rt_unreg.stack_context.target_arch == "UNREGISTERED-ARCH"

    # 2. RuntimeSpeculativeInput.draft_sample_method (top-level and speculative_config fallback).
    assert rt.speculative_input.draft_sample_method == "probabilistic"
    rt_cfg_sample = Software.from_mapping({"metadata": {"speculative_config": {"draft_sample_method": "greedy"}}})
    assert rt_cfg_sample.speculative_input.draft_sample_method == "greedy"

    # 3. RuntimeShardingOverrides tail fields (including int and str moe_grouped_gemm_rows).
    shard = rt.sharding_overrides
    assert shard.sfa_dcp_force_tmajor_restore is True
    assert shard.moe_dispatch_quantization == "routed_expert"
    assert shard.eplb_peak_to_avg == Slot.of(1.25)
    assert shard.ep_overlap_ratio == Slot.of(0.25)
    assert shard.enable_group_send == Slot.of(False)
    assert shard.shared_expert_layout == "tp_sharded"
    assert shard.shared_expert_parallel_mode == "TENSOR_PARALLEL"
    assert shard.moe_grouped_gemm_rows == Slot.of("full_eager_allocation")
    assert shard.moe_mega_moe_supported == Slot.of(True)
    rt_int_rows = Software.from_mapping({"metadata": {"moe_grouped_gemm_rows": 128}})
    assert rt_int_rows.sharding_overrides.moe_grouped_gemm_rows == Slot.of(128)

    # 4. RuntimeExecutionOverrides tail fields (tri-state bools + canonical JSON/str telemetry).
    exe = rt.execution_overrides
    assert exe.multistream_dsv4_dsa_overlap == Slot.of(False)
    assert exe.resource_fusion == Slot.of(False)
    assert exe.fuse_muls_add == Slot.of(False)
    assert exe.collective_readiness == '{"calls":[],"schema":"mindie-profiler/collective-readiness/1"}'
    assert exe.collective_participant_profile == '{"calls":[],"schema":"mindie-sim/collective-participant-profile/1"}'

    # 5. Default Software preserves EMPTY_SLOT on tri-state fields.
    default_rt = Software()
    assert default_rt.sharding_overrides.eplb_peak_to_avg == EMPTY_SLOT
    assert default_rt.sharding_overrides.ep_overlap_ratio == EMPTY_SLOT
    assert default_rt.sharding_overrides.enable_group_send == EMPTY_SLOT
    assert default_rt.sharding_overrides.moe_grouped_gemm_rows == EMPTY_SLOT
    assert default_rt.sharding_overrides.moe_mega_moe_supported == EMPTY_SLOT
    assert default_rt.execution_overrides.multistream_dsv4_dsa_overlap == EMPTY_SLOT
    assert default_rt.execution_overrides.resource_fusion == EMPTY_SLOT
    assert default_rt.execution_overrides.fuse_muls_add == EMPTY_SLOT

    # 6. Full bidirectional round-trip Software.from_mapping(to_dict()).
    rt_rt = Software.from_mapping(rt.to_dict())
    _assert_no_instance_dict(rt_rt)
    assert rt_rt.stack_context == rt.stack_context
    assert rt_rt.speculative_input == rt.speculative_input
    assert rt_rt.sharding_overrides == rt.sharding_overrides
    assert rt_rt.execution_overrides == rt.execution_overrides
    assert Software.from_mapping(rt_int_rows.to_dict()).sharding_overrides == rt_int_rows.sharding_overrides
    assert Software.from_mapping(default_rt.to_dict()).execution_overrides == default_rt.execution_overrides


def test_b5e_burned_metadata_and_typed_abi_track_roundtrip() -> None:
    default_sw = Software()
    default_model = ModelSpec(
        name="burn-check",
        layers=2,
        hidden_size=128,
        num_heads=2,
        head_dim=64,
        intermediate_size=256,
        vocab_size=512,
    )
    default_feat = FeatureConfig()
    default_plan = OperatorPlan(Work(), lambda _ctx: KernelProgram(()))
    _assert_no_metadata_attr(default_sw)
    _assert_no_metadata_attr(default_model)
    _assert_no_metadata_attr(default_feat)
    _assert_no_metadata_attr(default_plan)
    assert "declaration_fields" not in dir(default_feat)
    assert "metadata" not in default_sw.to_dict()
    assert "metadata" not in default_model.to_dict()

    binding = ManifestBinding(
        mechanism_id="mqsmla_dsl_544_320",
        state="unmerged_pr",
        ref="pr#544",
        lowering_pass_id="mqsmla_attention",
        archs=("a5",),
        models=("deepseek-v4.1",),
        options=(("addressing", "scalar"),),
    )
    track_spec = StackTrackSpec(
        stack_id="vllm-ascend",
        track="proposed",
        optimization_mode="simulation",
        active_bindings=(binding,),
        allowed_readiness=frozenset({"shipping", "proposed_pr"}),
    )
    rt_typed = Software(
        stack_context=RuntimeStackContext(
            target_arch="A5",
            hardware_sku="ascend950_a5",
            abi_track_spec=Slot.of(track_spec),
            abi_pr_track="proposed",
            abi_manifest_bindings=(binding,),
        ),
    )
    _assert_no_instance_dict(rt_typed)
    _assert_no_metadata_attr(rt_typed)

    rt_rt = Software.from_mapping(rt_typed.to_dict())
    assert rt_rt.stack_context.abi_track_spec == Slot.of(track_spec)
    assert rt_rt.stack_context.abi_pr_track == "proposed"
    assert rt_rt.stack_context.abi_manifest_bindings == (binding,)

    soc, sku, pr_track, resolved_spec, resolved_bindings = _abi_options_from_runtime(rt_rt)
    assert soc == "A5"
    assert sku == "ascend950_a5"
    assert pr_track == "proposed"
    assert resolved_spec == track_spec
    assert resolved_bindings == (binding,)

    rt_pr_only = Software.from_mapping({"metadata": {"soc_arch": "a5", "sku_id": "Ascend950", "abi_pr_track": "target"}})
    soc2, sku2, pr_track2, spec2, bindings2 = _abi_options_from_runtime(rt_pr_only)
    assert (soc2, sku2, pr_track2, spec2, bindings2) == ("A5", "ascend950", "target", None, ())
