# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real-model and clean-sheet typed contract regressions for Wave II-B5 schemas."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.sim.catalog.serialization import explicit_model
from mindie_agent.sim.ir.bindings import canonical_sha256
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR, SpeculativeExecutionPolicy
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionPolicy
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.model_catalog import BUILTIN_MODEL_KEYS, load_model
from mindie_agent.sim.prediction.mechanism import OperatorPlan
from mindie_agent.sim.prediction.program.stages import KernelProgram
from mindie_agent.sim.resolve import resolve_scenario
from mindie_agent.sim.resolve.deployment import resolve_deployment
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
from mindie_agent.sim.schema.runtime_contracts import (
    RuntimeAdmissionPolicy,
    RuntimeExecutionOverrides,
    RuntimeMediaEngramInput,
    RuntimeOffloadSpec,
    RuntimeShardingOverrides,
    RuntimeSpeculativeAcceptanceSpec,
    RuntimeSpeculativeContractSpec,
    RuntimeSpeculativeInput,
    RuntimeStackContext,
    RuntimeStartupMemoryProfile,
    Software,
    SparseKvOffloadBudgetSpec,
)
from mindie_agent.sim.schema.runtime_evidence import (
    ProfileReplicaAssignmentEntry,
    ProfilerProvenance,
    ProfileStepEntry,
    ProfileStepGeometrySpec,
    ProfileStepSequenceEntry,
    ScopedTpOverride,
)
from mindie_agent.sim.schema.runtime_execution import (
    LayerIntEntry,
    RankTokenOwnerPartition,
    RequestMediaTokensEntry,
    VisionAccountingOverride,
)
from mindie_agent.sim.schema.runtime_policies import QuantizedAllReduceOverride
from mindie_agent.sim.schema.runtime_receipt import (
    KvTransferConfigOption,
    SingleSpineContractReceipt,
    SpineRequestedOptions,
)
from mindie_agent.sim.schema.stack_capabilities import ManifestBinding, StackTrackSpec
from mindie_agent.sim.spec import (
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)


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
    assert (dit.video_height, dit.video_width, dit.video_frames) == (720, 1280, 129)
    assert (dit.vae_temporal_stride, dit.vae_spatial_stride) == (4, 8)
    assert dit.patch_size == Slot.of((1, 2, 2))
    assert (dit.latent_channels, dit.latent_width()) == (16, 64)
    assert (dit.rope_axes, dit.text_sequence_len, dit.infer_steps) == ((16, 56, 56), 256, 50)
    assert (dit.dit_cache_method, dit.sparse_attention_op) == ("no_cache", "no_sparse")
    assert (dit.double_stream_layers, dit.single_stream_layers) == (20, 40)
    assert (dit.cfg_branches, dit.cfg_parallel) == (2, 1)

    longcat = load_model("longcat-flash-lite")
    _assert_no_instance_dict(longcat)
    assert longcat.lowering_hints.ngram_embedding.present
    ngram = longcat.lowering_hints.ngram_embedding.value
    assert (ngram.ngram_vocab_size_ratio, ngram.emb_neighbor_num, ngram.emb_split_num) == (78, 4, 4)

    kimi = load_model("kimi-k3.1")
    _assert_no_instance_dict(kimi)
    assert kimi.cache_policy.cache_allocator == "paired_sfa"
    assert kimi.cache_policy.attention_execution.present
    assert kimi.cache_policy.attention_execution.value.dcp_indexer_sharded is True
    assert kimi.cache_policy.attention_execution.value.dcp_output_merge == "alltoall"

    llama = load_model("llama-3.1-8b")
    assert llama.lowering_hints.rope_parameters.present
    rope = llama.lowering_hints.rope_parameters.value
    assert rope.original_max_position_embeddings == Slot.of(8192)
    assert rope.low_freq_factor == Slot.of(1.0)
    assert rope.high_freq_factor == Slot.of(4.0)

    for model_key in BUILTIN_MODEL_KEYS:
        spec = load_model(model_key)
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
                    "dtype": "fp8_e4m3", "group_size": 128, "scale_dtype": "fp32",
                    "suffix_elements": 64, "suffix_dtype": "bf16", "alignment": 32, "packed_elements": 1,
                },
            },
            "native_keypool_caller": {"tail_capacity": 64},
            "mla_head_padding": {
                "implementation": "ascend_mla_head_padding",
                "timing_boundary": "expanded_semantic",
                "layers": {
                    "0": {
                        "logical_heads": 1, "physical_heads": 4, "tp": 8,
                        "prepared_weight_policy": "retain_original_prefill_weights",
                        "capacity_basis": "upper_bound_nd_parent_aliasing_unresolved",
                    },
                },
            },
            "kda_input_projection": {
                "implementation": "ascend_kda_mixed_projection",
                "layers": {"1": {"dtype": "bf16", "decay_rows": 128, "resident_policy": "retain_original_f_a_f_b_and_add_composed_f"}},
            },
            "causal_conv_update": {
                "implementation": "ascend_causal_conv_update",
                "layers": {
                    "1": {
                        "dtype": "fp16", "state_history_slots": 3, "conv_width": 256,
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
                "native_layers": {"3": {"weight_format": "int8", "kv_dtype": "int8"}},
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
    assert (reg.suffix_dtype, reg.alignment) == ("bf16", 32)
    reg_dict = cache_region_spec_to_legacy_dict(reg)
    assert (reg_dict["suffix_dtype"], reg_dict["alignment"]) == ("bf16", 32)

    assert model.cache_policy.native_keypool_caller == Slot.of(NativeKeypoolCallerSpec(tail_capacity=64, enabled=True))
    pad = model.cache_policy.mla_head_padding.value
    assert pad.implementation == "ascend_mla_head_padding"
    layer0 = pad.layer_for(0).value
    assert (layer0.logical_heads, layer0.physical_heads, layer0.tp) == (1, 4, 8)

    kda_layer = model.lowering_hints.kda_input_projection.value.layer_for(1).value
    assert (kda_layer.dtype, kda_layer.decay_rows) == ("bf16", 128)
    conv_layer = model.lowering_hints.causal_conv_update.value.layer_for(1).value
    assert (conv_layer.dtype, conv_layer.state_history_slots, conv_layer.conv_width) == ("fp16", 3, 256)
    mx_hint = model.lowering_hints.prepared_mx32_matrix.value
    assert mx_hint.layer_for(0).value.matrix_names == ("q_b", "o_a", "o_b")
    assert mx_hint.scale_storage == "replace_checkpoint_scales"

    assert model.lowering_hints.rope_parameters.value.mla_use_nope == Slot.of(True)
    assert model.lowering_hints.has_expert_quant_overrides is True
    ov0 = model.lowering_hints.lookup_layer_quant_override(0).value
    assert (ov0.weight_format, ov0.has_expert_overrides) == ("fp8_e4m3", True)
    assert ov0.category_overrides[0].category == "routed_expert"
    ov_native = model.lowering_hints.lookup_layer_quant_override(99, native_layer_id=3).value
    assert (ov_native.weight_format, ov_native.kv_dtype) == ("int8", "int8")
    assert model.lowering_hints.dit_config.value.patch_size == Slot.of((2,))
    assert model.lowering_hints.dit_config.value.latent_width() == 32


def test_real_resolved_scenarios_hydrate_block_geometry_speculative_and_deployment() -> None:
    kimi_spec = SimulationSpec(
        model="kimi-k3.1",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=8),
        parallel=ParallelSpec(tp=8, dp=1, ep=8, pcp_o_proj_weight_sharding=True, dcp_q_replicate=True),
        env=RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=OptimizationSpec(sfa_dcp_sharded_indexer=True),
        workload=WorkloadSpec(prompt_tokens=4096, output_tokens=128, concurrency=16),
    )
    kimi_sc = resolve_scenario(kimi_spec)
    assert kimi_sc.block_geometry.allocator_block_size == 768
    assert kimi_sc.block_geometry.kernel_block_size == 128
    assert kimi_sc.block_geometry.sub_blocks_per_manager_block == 6
    assert kimi_sc.parallel.pcp_o_proj_weight_sharding is True
    assert kimi_sc.parallel.dcp_q_replicate is True
    assert kimi_sc.moe_comm.sfa_dcp_sharded_indexer is True
    deployment = resolve_deployment(kimi_sc)
    kimi_case = deployment.as_case()
    kimi_contract = deployment.contract
    rt = kimi_case.runtime
    _assert_no_instance_dict(rt)
    _assert_no_metadata_attr(rt)
    assert "metadata" not in rt.stack_context.canonical_fields(project_json)
    assert kimi_contract.stack_track == "shipping"
    assert rt.kv_block_size == 768

    v41_spec = SimulationSpec(
        model="deepseek-v4.1-flash",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=8),
        parallel=ParallelSpec(tp=8, dp=1, ep=8),
        speculation=SpeculationSpec(method="mtp", proposal_tokens=3, draft_max_model_len=8192),
        workload=WorkloadSpec(prompt_tokens=4096, output_tokens=128, concurrency=16),
    )
    v41_sc = resolve_scenario(v41_spec)
    v41_case = resolve_deployment(v41_sc).as_case()
    spec_in = v41_case.runtime.speculative_input
    assert (spec_in.draft_proposal_tokens, spec_in.draft_proposal_count, spec_in.draft_mode) == (3, 3, "mtp")
    assert spec_in.declared_proposal_tokens == Slot.of(3)


def test_typed_software_contracts_and_canonical_fields_preserve_all_subgroups() -> None:
    expected_groups = (
        CachePageGroupSpec(
            layers=(0, 1), tokens_per_page=128, bytes_per_layer_page=73728,
            components=("mla_kv",), resident_tokens=Slot.of(0),
        ),
        CachePageGroupSpec(
            members=(CachePageGroupMemberSpec(layer=2, component="index_k"),),
            tokens_per_page=64, bytes_per_group_page=8192,
            allocation="max_model_len", metadata_scan="all", auxiliary=True,
        ),
    )
    pol = OpExecutionPolicy(
        production=Slot.of(True), va_recommended=Slot.of(False), mlapo=Slot.of(True),
        sp=Slot.of(True), sp_source=Slot.of("profile"),
        host_dma_h2d_source="sku_default", host_dma_memory_source="explicit_link",
    )
    budget = SparseKvOffloadBudgetSpec(
        block_size=128, kv_row_bytes=576, index_row_bytes=128,
        kv_row_bytes_by_layer=(LayerIntEntry(layer_index=0, value=576), LayerIntEntry(layer_index=1, value=640)),
        offload_layers=(0, 1), offload_layers_by_stage=((0,), (1,)),
        static_npu_bytes_per_stage_rank=Slot.of((1048576.0, 1048576.0)),
        topk_buffer_size=2048, dram_max_tokens_per_dp=65536,
    )
    step_geo = ProfileStepGeometrySpec(
        steps=(
            ProfileStepEntry(
                step_id="s0", phase="decode", scope="model", query_tokens=(1,), context_tokens=(4096,),
                sequences=(ProfileStepSequenceEntry(request_id="r0", prompt_tokens=4096, samples=Slot.of(True)),),
                replica_assignment=(ProfileReplicaAssignmentEntry(request_id="r0", replica=0),),
            ),
        ),
    )
    req_opts = SpineRequestedOptions(cudagraph_capture_sizes=Slot.of((1, 2, 4, 8)))
    rt = Software(
        recover_ssm=True,
        stack_context=RuntimeStackContext(
            target_arch="A3", hardware_sku="Ascend910_9362", stack_track="shipping",
            deployment_role="pd_decode", model_runner_v2=Slot.of(False),
            scenario_declared=Slot.of(False), va_recommended=False,
            va_recommended_explicit=Slot.of(False), va_profile_present=True,
            va_profile_sp=Slot.of(True), va_profile_name="a3_dsv41", va_profile_hardware_arch="A3",
        ),
        admission=RuntimeAdmissionPolicy(diagnostic_gaps=("missing_kv_capture",)),
        speculative_input=RuntimeSpeculativeInput(
            draft_mode="ngram_gpu", num_speculative_tokens=4, num_speculative_tokens_declared=True,
            draft_proposal_tokens=(2, 3), draft_proposal_tokens_declared=True,
            draft_accept_tokens=Slot.of(1.0), speculative_draft_tensor_parallel_size=2,
            draft_max_model_len=16384, draft_capture_bucket=Slot.of(16),
            multi_module_mtp_n_predict=3, num_speculative_state_blocks=Slot.of(6),
            num_prefill_checkpoint_blocks=2, mamba_cache_mode="align",
            mamba_cache_dtype="bf16", mamba_ssm_cache_dtype="fp32", record_stride=Slot.of(5),
            draft_sample_method="probabilistic", wy_cube_speculative_verify=True,
            async_recover_ssm_commit=True, recover_ssm_readiness="shipping",
            speculative_contract=Slot.of(RuntimeSpeculativeContractSpec(
                archetype="mtp", spec_method="mtp", num_speculative_tokens=4, draft_tp=2,
            )),
            speculative_spec=Slot.of(RuntimeSpeculativeAcceptanceSpec(
                draft_len=3, acceptance=Slot.of((0.9, 0.8, 0.7)),
            )),
        ),
        sharding_overrides=RuntimeShardingOverrides(
            kda_parallel_axis="tp_x_pcp", cp_kv_cache_interleave_size=256, mm_encoder_tp_mode="data",
            enable_sfa_dcp_sharded_indexer=Slot.of(True), dcp_q_replicate=True,
            universal_dcp_query_gather=Slot.of(False), dcp_sparse_imbalance=Slot.of(1.25),
            pcp_w8a8_quantized_allgather=True, force_eplb_mode="mc2_tp",
            enable_ep_alltoall=True, ep_ranks_per_node=16,
            quantized_allreduce=Slot.of(QuantizedAllReduceOverride(enabled=True, min_numel=Slot.of(1))),
            moe_comm_mode="dynamic", moe_dynamic_comm_enabled=Slot.of(True),
            moe_dynamic_default_max_seqs=256, kda_pcp_head_sharding=Slot.of(False),
            scoped_tp_config=Slot.of(ScopedTpOverride(o_proj_tp_size=2, embed_tp_size=2, lmhead_tp_size=4)),
            sfa_dcp_force_tmajor_restore=True, moe_dispatch_quantization="routed_expert",
            eplb_peak_to_avg=Slot.of(1.25), ep_overlap_ratio=Slot.of(0.25),
            enable_group_send=Slot.of(False), shared_expert_layout="tp_sharded",
            shared_expert_parallel_mode="TENSOR_PARALLEL",
            moe_grouped_gemm_rows=Slot.of("full_eager_allocation"),
            moe_mega_moe_supported=Slot.of(True),
        ),
        execution_overrides=RuntimeExecutionOverrides(
            execution_policy=Slot.of(pol), gbsa_cache_layout="int8_fa3",
            cache_allocator="shared_slab", kv_pool_storage="flat_slab",
            vision_accounting=Slot.of(VisionAccountingOverride(mode="full_checkpoint")),
            kv_cache_memory_bytes=Slot.of(1073741824), num_gpu_blocks_override=Slot.of(2048),
            handoff_tpot_ms=Slot.of(1.75),
            startup_memory_profile=Slot.of(RuntimeStartupMemoryProfile(
                total_hbm_bytes=68719476736, peak_activation_bytes=4294967296, non_torch_bytes=1073741824,
            )),
            offload=Slot.of(RuntimeOffloadSpec(expert_ddr_ratio=0.5, weight_ddr_ratio=0.25, kvc_ddr_ratio=0.2, ddr_bw_gbps=Slot.of(200.0))),
            sparse_kv_offload=True, sparse_kv_offload_budget=Slot.of(budget),
            sparse_kv_offload_base_page_groups=Slot.of(expected_groups),
            attnres_shipping_arch="A5", enable_mlapo=Slot.of(False), is_strided_kv_cache=True,
            kv_transfer_config=Slot.of(KvTransferConfigOption(
                kv_connector="MooncakeConnectorV2", kv_role="kv_consumer",
                is_kv_consumer=Slot.of(True), is_kv_producer=Slot.of(False),
            )),
            analytical_implementations=("kda", "mla_fallback"),
            rank_token_owners=Slot.of(RankTokenOwnerPartition(spans=((0, 64), (64, 128)))),
            multistream_dsv4_dsa_overlap=Slot.of(False), resource_fusion=Slot.of(False),
            fuse_muls_add=Slot.of(False),
        ),
        media_engram=RuntimeMediaEngramInput(
            request_media_tokens=(
                RequestMediaTokensEntry(request_id="req_a", tokens=512),
                RequestMediaTokensEntry(request_id="req_b", tokens=256),
            ),
        ),
        spine_contract=Slot.of(SingleSpineContractReceipt(
            stack_id="vllm-ascend", requested_options=req_opts,
            speculative_policy_method="mtp", speculative_policy_tokens=3,
        )),
        profiler_provenance=Slot.of(ProfilerProvenance(
            source_kind="msprof_capture", schema_version="v1", profile_step_geometry=Slot.of(step_geo),
        )),
    )
    _assert_no_instance_dict(rt)
    _assert_no_metadata_attr(rt)
    assert rt.recover_ssm is True
    assert rt.speculative_input.draft_proposal_count == 3
    assert rt.speculative_input.declared_proposal_tokens == Slot.of(3)
    assert rt.execution_overrides.sparse_kv_offload_budget.value.kv_row_bytes_for(1) == 640
    assert rt.media_engram.tokens_for("req_a") == 512
    assert rt.media_engram.tokens_for("missing") == 0
    assert req_opts.cudagraph_capture_sizes == Slot.of((1, 2, 4, 8))
    assert "cudagraph_capture_sizes" in req_opts.canonical_fields(project_json)
    assert step_geo.to_wire_dict() == {
        "step_id": "s0", "phase": "decode", "scope": "model",
        "query_tokens": [1], "context_tokens": [4096],
        "sequences": [{
            "request_id": "r0", "prompt_tokens": 4096, "prefix_tokens": 0, "prefix_generation": 0,
            "draft_proposal_tokens": 0, "draft_accepted_tokens": 0, "prefix_cache_key": "",
            "media_encoded": False, "samples": True,
        }],
        "replica_assignment": {"r0": 0}, "chunk_id": 0,
    }
    assert expected_groups[0].to_wire_dict() == {
        "layers": [0, 1], "components": ["mla_kv"],
        "tokens_per_page": 128, "bytes_per_layer_page": 73728, "resident_tokens": 0,
    }
    assert expected_groups[1].to_wire_dict() == {
        "members": [{"layer": 2, "component": "index_k"}], "tokens_per_page": 64,
        "bytes_per_group_page": 8192, "allocation": "max_model_len", "metadata_scan": "all", "auxiliary": True,
    }
    assert canonical_sha256(rt.stack_context) == canonical_sha256(replace(rt.stack_context))
    assert canonical_sha256(rt.execution_overrides) == canonical_sha256(replace(rt.execution_overrides))
    assert "metadata" not in rt.execution_overrides.canonical_fields(project_json)


def test_tristate_defaults_clobber_guards_and_model_page_groups_roundtrip() -> None:
    default_rt = Software()
    assert default_rt.stack_context.model_runner_v2 == EMPTY_SLOT
    assert default_rt.stack_context.scenario_declared == EMPTY_SLOT
    assert default_rt.stack_context.va_recommended_explicit == EMPTY_SLOT
    assert default_rt.execution_overrides.enable_mlapo == EMPTY_SLOT
    assert default_rt.execution_overrides.sparse_kv_offload_base_page_groups == EMPTY_SLOT
    assert default_rt.execution_overrides.multistream_dsv4_dsa_overlap == EMPTY_SLOT
    assert default_rt.execution_overrides.resource_fusion == EMPTY_SLOT
    assert default_rt.execution_overrides.fuse_muls_add == EMPTY_SLOT
    assert default_rt.sharding_overrides.eplb_peak_to_avg == EMPTY_SLOT
    assert default_rt.sharding_overrides.ep_overlap_ratio == EMPTY_SLOT
    assert default_rt.sharding_overrides.enable_group_send == EMPTY_SLOT
    assert default_rt.sharding_overrides.moe_grouped_gemm_rows == EMPTY_SLOT
    assert default_rt.sharding_overrides.moe_mega_moe_supported == EMPTY_SLOT
    assert default_rt.recover_ssm is False

    # Explicit 0 proposal width vs undeclared fallback on RuntimeSpeculativeInput.
    spec_zero = RuntimeSpeculativeInput(draft_proposal_tokens=0, draft_proposal_tokens_declared=True, num_speculative_tokens=3)
    assert spec_zero.declared_proposal_tokens == Slot.of(0)
    spec_undef = RuntimeSpeculativeInput(draft_mode="mtp")
    assert spec_undef.declared_proposal_tokens == EMPTY_SLOT
    spec_num_zero = RuntimeSpeculativeInput(num_speculative_tokens=0, num_speculative_tokens_declared=True)
    assert spec_num_zero.declared_proposal_tokens == Slot.of(0)

    # replace() preserves recover_ssm and stack_context without clobber.
    rt_over = replace(
        Software(recover_ssm=True, stack_context=RuntimeStackContext(target_arch="A2")),
        stack_context=RuntimeStackContext(target_arch="A5", scenario_declared=Slot.of(True)),
        recover_ssm=False,
    )
    assert (rt_over.stack_context.target_arch, rt_over.stack_context.scenario_declared, rt_over.recover_ssm) == ("A5", Slot.of(True), False)
    assert replace(rt_over, max_num_seqs=128).recover_ssm is False

    # EngineFeatureEssenceIR / SpeculativeExecutionPolicy explicit recover_recurrent_state_enabled=False.
    policy_no_rec = SpeculativeExecutionPolicy(
        method="mtp", draft_mode="mtp", num_speculative_tokens=2,
        acceptance_mode="uniform_geometric", recover_recurrent_state_enabled=False,
    )
    rt_essence = Software(engine_feature_essence=Slot.of(EngineFeatureEssenceIR(speculative=policy_no_rec)))
    rt_typed_policy = Software(speculative_input=RuntimeSpeculativeInput(speculative_policy=Slot.of(policy_no_rec)))
    assert rt_essence.recover_ssm is False
    assert rt_typed_policy.recover_ssm is False

    # ModelSpec replace() and sparse_kv_offload_base_page_groups explicit_model roundtrip.
    base_groups_raw: list[JsonValue] = [
        {"layers": [0, 1], "tokens_per_page": 128, "bytes_per_layer_page": 73728, "components": ["mla_kv"], "resident_tokens": 0},
    ]
    model = explicit_model({
        "name": "clobber-guard", "layers": 2, "hidden_size": 128, "num_heads": 2,
        "head_dim": 64, "intermediate_size": 256, "vocab_size": 512,
        "metadata": {"language_model_only": False, "cache_allocator": "standard", "sparse_kv_offload_base_page_groups": base_groups_raw},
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
    model_rt = explicit_model(model.canonical_fields(project_json))
    assert model_rt.cache_policy.sparse_kv_offload_base_page_groups == model.cache_policy.sparse_kv_offload_base_page_groups


def test_b5e_burned_metadata_and_typed_abi_track_resolution() -> None:
    default_sw = Software()
    default_model = ModelSpec(
        name="burn-check", layers=2, hidden_size=128, num_heads=2,
        head_dim=64, intermediate_size=256, vocab_size=512,
    )
    default_plan = OperatorPlan(Work(), lambda _ctx: KernelProgram(()))
    _assert_no_metadata_attr(default_sw)
    _assert_no_metadata_attr(default_model)
    _assert_no_metadata_attr(default_plan)
    assert "metadata" not in default_sw.stack_context.canonical_fields(project_json)
    assert "metadata" not in default_model.to_dict()

    binding = ManifestBinding(
        mechanism_id="mqsmla_dsl_544_320", state="unmerged_pr", ref="pr#544",
        lowering_pass_id="mqsmla_attention", archs=("a5",), models=("deepseek-v4.1",),
        options=(("addressing", "scalar"),),
    )
    track_spec = StackTrackSpec(
        stack_id="vllm-ascend", track="proposed", optimization_mode="simulation",
        active_bindings=(binding,), allowed_readiness=frozenset({"shipping", "proposed_pr"}),
    )
    ctx = RuntimeStackContext(
        target_arch="A5", hardware_sku="ascend950_a5", abi_track_spec=Slot.of(track_spec),
        abi_pr_track="proposed", abi_manifest_bindings=(binding,),
    )
    rt_typed = Software(stack_context=ctx)
    _assert_no_instance_dict(rt_typed)
    _assert_no_metadata_attr(rt_typed)
    assert ctx.resolved_abi_track() == "proposed"
    assert ctx.resolved_abi_bindings(pr_track="proposed") == (binding,)
    assert RuntimeStackContext(target_arch="A5", hardware_sku="Ascend950", abi_pr_track="target").resolved_abi_track() == "target"
