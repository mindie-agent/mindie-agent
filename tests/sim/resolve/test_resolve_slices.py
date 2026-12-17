# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit and slice-resolution tests for L2 ``mindie_agent.sim.resolve``."""
from __future__ import annotations

import pytest
from mindie_agent.sim.ir.op_enums import ExecutorMode
from mindie_agent.sim.resolve import (
    ResidentMemoryReceipt,
    ResolvedScenario,
    ResolvedStep,
    compute_resident_memory,
    resolve_scenario,
    resolve_step,
)
from mindie_agent.sim.spec import (
    DecodeRequest,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RuntimeEnv,
    SimDiagnosticError,
    SimulationSpec,
    SpeculationSpec,
    VerifyRequest,
    WorkloadSpec,
    from_launch,
)


def test_slice1_dense_gqa_tp_aclgraph_and_static_scenario_reuse() -> None:
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=4),
        env=RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        workload=WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
    )
    scenario: ResolvedScenario = resolve_scenario(spec, enforce_production_admission=True)

    assert scenario.hardware.sku == "Ascend910_9362"
    assert scenario.hardware.arch_family == "A3"
    assert len(scenario.table_sha256) == 64
    assert len(scenario.effective_table_sha256) == 64
    assert scenario.receipt.table_sha256 == scenario.table_sha256
    assert scenario.receipt.effective_table_sha256 == scenario.effective_table_sha256
    assert scenario.receipt.calibration_status.calibrated is True
    assert scenario.block_geometry.allocator_block_size == 128
    assert scenario.block_geometry.kernel_block_size == 128
    assert scenario.model_traits.has_gqa is True
    assert scenario.model_traits.is_moe is False

    # Reuse the single static ResolvedScenario across varying batch sizes, contexts, and phases.
    step_dec_small: ResolvedStep = resolve_step(scenario, DecodeRequest(bs=5, ctx=1024))
    step_dec_large: ResolvedStep = resolve_step(scenario, DecodeRequest(bs=30, ctx=4096))
    step_prefill: ResolvedStep = resolve_step(scenario, PrefillRequest(bs=2, prompt_len=2048, prefix_len=256))

    assert step_dec_small.scenario is scenario
    assert step_dec_large.scenario is scenario
    assert step_prefill.scenario is scenario
    assert step_dec_small.spec_digest == scenario.spec_digest
    assert step_dec_small.resolved_digest != step_dec_large.resolved_digest
    assert step_dec_small.capture_bucket == 8
    assert step_dec_small.padded_batch_size == 8
    assert step_dec_large.capture_bucket == 32
    assert step_dec_large.padded_batch_size == 32
    assert step_prefill.capture_bucket == 0
    assert step_prefill.active_tokens == 2 * (2048 - 256)
    assert "paged_attention_gqa" in step_dec_small.active_mechanisms
    assert "dense_swiglu_tp" in step_dec_small.active_mechanisms
    assert "aclgraph_full_decode" in step_dec_small.active_mechanisms

    mem: ResidentMemoryReceipt = compute_resident_memory(scenario)
    assert mem.is_oom is False
    assert mem.weights_bytes > 0
    assert mem.max_kv_blocks_per_rank > 0
    assert mem.max_kv_tokens_per_rank == mem.max_kv_blocks_per_rank * 128


def test_slice2_mla_dsa_paged_kv_and_allocator_vs_kernel_block_split() -> None:
    spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=16),
        parallel=ParallelSpec(tp=8, dp=2, ep=16),
        env=RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=OptimizationSpec(quant="mxfp8", kv_cache_dtype="bf16", fused_mc2=3, mlapo=True),
        workload=WorkloadSpec(block_size=256, max_model_len=32768, max_num_seqs=128),
    )
    scenario = resolve_scenario(spec, enforce_production_admission=True)

    assert scenario.hardware.arch_family == "A5"
    assert scenario.receipt.calibration_status.badge == "calibrated"
    assert scenario.receipt.calibration_status.calibrated_primitives == 20
    assert scenario.model_traits.has_mla is True
    assert scenario.model_traits.has_dsa_indexer is True
    assert scenario.model_traits.has_shared_expert is True
    assert scenario.model_traits.has_gated_shared_expert is False

    # Allocator block size (256) vs sparse index kernel block size (128).
    assert scenario.block_geometry.allocator_block_size == 256
    assert scenario.block_geometry.kernel_block_size == 128
    assert scenario.block_geometry.sub_blocks_per_manager_block == 2
    assert any(n.rule_id == "BLOCK_INDEX_KERNEL_SPLIT" for n in scenario.receipt.normalizations)

    # Ungated shared expert on A5 Nightly keeps fused_mc2=3 active.
    assert scenario.moe_comm.effective_fused_mc2 == 3
    assert scenario.moe_comm.megamoe_shared_expert_fusion is True
    assert scenario.moe_comm.hccl_op_expansion_mode == ExecutorMode.AI_CPU.value

    # Sparse DSA bounds logical KV step read tokens by index_topk rather than full context or pool.
    step = resolve_step(scenario, DecodeRequest(bs=4, ctx=16384))
    assert scenario.model_traits.index_topk > 0
    assert step.kv_step_read_tokens == 4 * scenario.model_traits.index_topk
    assert "absorbed_paged_mla" in step.active_mechanisms
    assert "sparse_flash_mla_dsa" in step.active_mechanisms
    assert "mlapo_fused_prolog" in step.active_mechanisms
    assert step.allocator_block_size == 256
    assert step.kernel_block_size == 128

    # Paired SFA lifts default allocator block size while keeping kernel block size = 128.
    paired_spec = SimulationSpec(
        model="kimi-k3.1",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=16),
        parallel=ParallelSpec(tp=8, dp=2, ep=16),
        env=RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
    )
    paired_scenario = resolve_scenario(paired_spec)
    assert paired_scenario.block_geometry.allocator_block_size == 768
    assert paired_scenario.block_geometry.kernel_block_size == 128
    assert paired_scenario.block_geometry.sub_blocks_per_manager_block == 6
    assert any(n.rule_id == "BLOCK_PAIRED_SFA_MANAGER_LIFT" for n in paired_scenario.receipt.normalizations)


def test_slice3_gdn_moe_mtp_mso_capture_verify_width_and_mc2_downgrade() -> None:
    # Slice 3A: GDN/MoE + MTP + MSO (fused_mc2=0 -> MSO enabled, verify_width=4).
    spec_mso = SimulationSpec(
        model="qwen3.5-35b-a3b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=4, ep=4),
        env=RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=OptimizationSpec(
            quant="w8a8",
            graph_capture="full_decode_only",
            fused_mc2=0,
            multistream_shared_expert=True,
        ),
        speculation=SpeculationSpec(method="mtp", proposal_tokens=3),
        workload=WorkloadSpec(block_size=128, max_num_seqs=64),
    )
    scenario_mso = resolve_scenario(spec_mso, enforce_production_admission=True)

    assert scenario_mso.model_traits.has_gdn is True
    assert scenario_mso.model_traits.is_moe is True
    assert scenario_mso.model_traits.has_gated_shared_expert is True
    assert scenario_mso.moe_comm.effective_fused_mc2 == 0
    assert scenario_mso.moe_comm.multistream_shared_expert is True
    assert scenario_mso.speculation.verify_width == 4
    assert scenario_mso.speculation.recover_ssm is True
    assert all(bucket % 4 == 0 for bucket in scenario_mso.capture.decode_capture_buckets)

    # Decode step with bs=5 and verify_width=4 -> active_tokens=20 -> capture_bucket=32 (8 * 4).
    step_dec = resolve_step(scenario_mso, DecodeRequest(bs=5, ctx=2048))
    assert step_dec.verify_width == 4
    assert step_dec.active_tokens == 20
    assert step_dec.capture_bucket == 32
    assert step_dec.padded_batch_size == 8
    assert "gdn_gated_delta_net" in step_dec.active_mechanisms
    assert "multistream_shared_expert_overlap" in step_dec.active_mechanisms
    assert "mtp_speculative_verify" in step_dec.active_mechanisms
    assert "mtp_recover_ssm_rollback" in step_dec.active_mechanisms

    # Dynamic VerifyRequest with explicit proposal_tokens=2 -> verify_width=3.
    step_ver = resolve_step(scenario_mso, VerifyRequest(bs=5, ctx=2048, proposal_tokens=2, accepted_tokens=1))
    assert step_ver.phase == "verify"
    assert step_ver.verify_width == 3
    assert step_ver.active_tokens == 15
    assert step_ver.capture_bucket == 24
    assert step_ver.capture_bucket % step_ver.verify_width == 0
    assert step_ver.padded_batch_size == 8

    # Recurrent GDN state pool is accounted separately in static ResidentMemoryReceipt.
    mem = compute_resident_memory(scenario_mso)
    assert mem.is_oom is False
    assert mem.recurrent_state_pool_bytes > 0

    # Slice 3B: fused_mc2=3 on gated-shared-expert model conditionally downgrades 3 -> 2
    # and disables mutually exclusive multistream_shared_expert, both recorded in receipt!
    spec_mc2_3 = (
        spec_mso.with_hardware(sku="Ascend950DT_9582", num_devices=4)
        .with_opt(fused_mc2=3, multistream_shared_expert=True)
    )
    scenario_mc2 = resolve_scenario(spec_mc2_3)
    assert scenario_mc2.moe_comm.requested_fused_mc2 == 3
    assert scenario_mc2.moe_comm.effective_fused_mc2 == 2
    assert scenario_mc2.moe_comm.megamoe_shared_expert_fusion is False
    assert scenario_mc2.moe_comm.multistream_shared_expert is False

    norms = {entry.rule_id: entry for entry in scenario_mc2.receipt.normalizations}
    assert norms["MC2_SHARED_EXPERT_DOWNGRADE"].requested_value == "3"
    assert norms["MC2_SHARED_EXPERT_DOWNGRADE"].effective_value == "2"
    assert "gated shared expert" in norms["MC2_SHARED_EXPERT_DOWNGRADE"].reason
    assert norms["MSO_MC2_MUTEX"].requested_value == "true"
    assert norms["MSO_MC2_MUTEX"].effective_value == "false"

    # RC1 vs Nightly track difference on ungated shared-expert MoE: RC1 downgrades 3 -> 2.
    rc1_spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=16),
        parallel=ParallelSpec(tp=8, dp=2, ep=16),
        env=RuntimeEnv(stack="vllm_ascend", stack_pin="v0.19.0rc1"),
        opt=OptimizationSpec(fused_mc2=3),
    )
    rc1_scenario = resolve_scenario(rc1_spec)
    assert rc1_scenario.stack_profile.track == "rc1"
    assert rc1_scenario.moe_comm.effective_fused_mc2 == 2
    assert any(n.rule_id == "MC2_SHARED_EXPERT_DOWNGRADE" for n in rc1_scenario.receipt.normalizations)


def test_resident_memory_oom_and_validation_counterexamples() -> None:
    # Forced KV token overload triggers deterministic OOM receipt.
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=4),
        workload=WorkloadSpec(block_size=128),
    )
    scenario = resolve_scenario(spec)
    oom_mem = compute_resident_memory(scenario, target_total_kv_tokens=50_000_000)
    assert oom_mem.is_oom is True
    assert oom_mem.free_hbm_bytes < 0
    assert "exceeds usable HBM" in oom_mem.oom_reason

    # Uncalibrated A5 PR SKU exposes uncalibrated badge truthfully.
    uncal_scenario = resolve_scenario(spec.with_hardware(sku="Ascend950PR_9579", num_devices=4))
    assert uncal_scenario.receipt.calibration_status.badge == "uncalibrated"
    assert uncal_scenario.receipt.calibration_status.calibrated is False
    assert uncal_scenario.receipt.calibration_status.calibrated_primitives == 0

    # A3 rejects A5-only MXFP8 quant and A5-only CCU_SCHED HCCL mode.
    with pytest.raises(SimDiagnosticError) as quant_exc:
        resolve_scenario(spec.with_opt(quant="mxfp8"))
    assert quant_exc.value.code == "SIM_RESOLVE_QUANT_ISA_UNSUPPORTED"

    with pytest.raises(SimDiagnosticError) as hccl_exc:
        resolve_scenario(spec.with_env(hccl_op_expansion_mode="CCU_SCHED"))
    assert hccl_exc.value.code == "SIM_RESOLVE_HCCL_MODE_UNSUPPORTED"

    # World size mismatch raises SimDiagnosticError.
    with pytest.raises(SimDiagnosticError) as world_exc:
        resolve_scenario(spec.with_hardware(num_devices=8))
    assert world_exc.value.code == "SIM_RESOLVE_WORLD_SIZE_MISMATCH"

    # Launch -> resolve receipt merge preserves unconsumed flags alongside hardware dual SHAs.
    launch_spec, launch_receipt = from_launch(
        ["vllm", "serve", "qwen3-32b", "--tensor-parallel-size", "4", "--mystery-flag", "1"],
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
    )
    merged = resolve_scenario(launch_spec, launch_receipt=launch_receipt)
    assert merged.receipt.has_unconsumed_unknowns is True
    assert merged.receipt.table_sha256 == merged.table_sha256
    assert merged.receipt.effective_table_sha256 == merged.effective_table_sha256


def test_pd_prefill_vs_decode_memory_and_w4a8_dynamic_weights() -> None:
    base = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=4),
        workload=WorkloadSpec(prompt_tokens=2048, output_tokens=1024, concurrency=8, role="prefill"),
    )
    pre_sc = resolve_scenario(base)
    dec_sc = resolve_scenario(base.with_workload(role="decode"))
    assert pre_sc.serving.deployment_role == "pd_prefill"
    assert dec_sc.serving.deployment_role == "pd_decode"
    assert pre_sc.resolved_digest != dec_sc.resolved_digest
    pre_mem = compute_resident_memory(pre_sc)
    dec_mem = compute_resident_memory(dec_sc)
    assert dec_mem.kv_cache_required_bytes > pre_mem.kv_cache_required_bytes > 0

    bf16_sc = resolve_scenario(base.with_opt(quant="bf16"))
    w4_sc = resolve_scenario(base.with_opt(quant="w4a8_dynamic"))
    assert w4_sc.quant.weight_bytes_per_elem == 0.5
    assert w4_sc.quant.quant_activation_dtype == "int8"
    assert w4_sc.quant.activation_dtype == "bf16"
    assert w4_sc.weight_layout.per_rank_weight_bytes < bf16_sc.weight_layout.per_rank_weight_bytes // 2

    # Derived A5 SKU (Ascend950DT_425_96) resolves cleanly with transferred calibration badge.
    der_sc = resolve_scenario(SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend950DT_425_96", num_devices=2),
        parallel=ParallelSpec(tp=2),
    ))
    assert der_sc.hardware.sku == "Ascend950DT_425_96"
    assert der_sc.hardware.arch_family == "A5"
    assert der_sc.hardware.aic_count == 28
    assert der_sc.hardware.hbm_bytes_per_device == 96 * (1024 ** 3)
    assert der_sc.hardware.calibration_status.badge == "transferred"
