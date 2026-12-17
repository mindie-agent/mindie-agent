# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the device stages produced by the real V2 speculative graph."""

from __future__ import annotations

from dataclasses import replace
from math import ceil
from typing import Literal

import mindie_agent.sim as sim
import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, SyncEdge
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalPort
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.schema.common import ModelingError
from tests.sim._support.modes import DraftOp, DraftStage, ObservedKernel, ObservedPort


def _step(
    k: int, graph: Literal["eager", "full_decode_only"], accepted: tuple[int, ...] = (0, 0), *, context: int = 1024,
) -> sim.ResolvedStep:
    spec = sim.SimulationSpec(
        model="qwen3.5-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend910_9599", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture=graph),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=k) if k else sim.SpeculationSpec(),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    scenario = sim.resolve_scenario(spec)
    if not k:
        return sim.resolve_step(scenario, sim.DecodeRequest(bs=len(accepted), ctx=context))
    request = sim.VerifyRequest(bs=len(accepted), ctx=context, proposal_tokens=k, accepted_tokens=0)
    base = sim.resolve_step(scenario, request)
    views = tuple(
        replace(v, draft_accepted_tokens=a, draft_advanced_tokens=a + 1, draft_acceptance_resolved=True)
        for v, a in zip(base.request_views, accepted, strict=True)
    )
    return sim.resolve_step(scenario, replace(request, request_views=views))


def _kernels(step: sim.ResolvedStep) -> tuple[dict[str, PhysicalKernelOp], CanonicalOriginSpine, ResolvedHardwareEnv]:
    compiled = sim.compile_step(step)
    plan = compiled.physical_plan
    assert plan is not None
    kernels = {k.occurrence_key[-1]: k for k in dict(plan.kernels_by_rank)[0]}
    return kernels, CanonicalOriginSpine(resolve_deployment(step.scenario).as_case()), plan.hardware_env


def _payload(program: LeafExecutionProgram, stage_id: str) -> int:
    return sum(
        a.logical_bytes for stage in program.stages if stage.stage_id == stage_id
        for a in stage.hbm_accesses if a.operand_port.present
    )


@pytest.mark.parametrize(("accepted", "compared", "bonus"), [
    ((0, 0), 2, 0), ((3, 3), 6, 2), ((0, 3), 4, 1), ((1, 2), 5, 0),
])
def test_greedy_prefix_and_bonus_are_per_request(
    accepted: tuple[int, int], compared: int, bonus: int,
) -> None:
    # (0, 3) and (1, 2) make the same total progress. Only the former
    # consumes a bonus row. Their verification costs cannot share a key.
    k = 3
    kernels, spine, hw = _kernels(_step(k, "full_decode_only", accepted))
    op = kernels["accept"]
    rows, vocab = op.input_ports[0].logical_shape
    batch = len(accepted)
    assert op.input_ports[0].dtype == DTypeCode.BF16
    assert op.output_ports[0].logical_shape == (rows, 1)
    assert rows == batch * (k + 1)
    assert op.logical_attrs.num_tokens == Slot.of(compared)
    assert op.logical_attrs.abi.value.active_requests == Slot.of(batch)
    assert op.logical_attrs.count == Slot.of(bonus)
    p = spine.lower_kernel(op, hw).source
    stages = {s.stage_id: s for s in p.stages}
    stats, resample = ceil(vocab / 8192), ceil(vocab / 1024)
    assert _payload(p, "_compute_local_logits_stats_kernel.read") == (rows - batch) * vocab * 2
    assert _payload(p, "_resample_kernel.read") == bonus * vocab * 2
    assert stages["_compute_local_logits_stats_kernel.reduce"].work.total_aiv_ops == (rows - batch) * (vocab - stats)
    assert stages["_probabilistic_rejection_kernel.reduce"].work.total_aiv_ops == compared * (stats - 1)
    assert stages["_resample_kernel.alu"].work.total_aiv_ops == 5 * batch * resample + bonus * vocab
    if bonus:
        assert stages["_resample_kernel.sfu"].work.total_aiv_ops == bonus * vocab
        assert stages["_resample_kernel.reduce"].work.total_aiv_ops == 2 * bonus * (vocab - resample)
    else:
        assert DraftStage.RESAMPLE_KERNEL_SFU.value not in stages
        assert DraftStage.RESAMPLE_KERNEL_WRITE.value not in stages
    assert SyncEdge("_categorical_finalize_kernel.write", "_get_num_sampled_and_rejected_kernel.read") in p.sync_edges
    assert p.total_work.aiv_ops == sum(s.work.total_aiv_ops for s in p.stages)
    assert p.memory_delta.workspace_peak_bytes >= rows * stats * (8 + 4 * 4) + batch * resample * (8 + 2 * 4)


@pytest.mark.parametrize(("k", "graph"), [(1, "eager"), (3, "full_decode_only")])
def test_autoregressive_heads_and_verify_input_preparation(
    k: int, graph: Literal["eager", "full_decode_only"],
) -> None:
    step = _step(k, graph)
    kernels, spine, hw = _kernels(step)
    prelude = spine.lower_kernel(kernels["accept"], hw).source
    writes = {s.stage_id: sum(a.logical_bytes for a in s.hbm_accesses) for s in prelude.stages}
    tokens = sum(v.verify_query_len for v in step.request_views)
    assert writes["_expand_idx_mapping_kernel.write"] == 2 * tokens * 4
    assert writes["_prepare_pos_seq_lens_kernel.write"] == tokens * 8 + len(step.request_views) * 4
    assert writes["_compute_slot_mappings_kernel.write"] == step.scenario.capacity.max_num_batched_tokens * 4
    assert SyncEdge("_compute_slot_mappings_kernel.write", "_gather_draft_sampled_kernel.read") in prelude.sync_edges
    assert sum(name.endswith(".sample") for name in kernels) == k
    for i in range(k):
        embed = kernels[f"draft{i}.embed"]
        assert ("accept" if not i else f"draft{i - 1}.sample") in embed.data_deps
        assert not any(s.stage_id.startswith("_compute_slot") for s in spine.lower_kernel(embed, hw).source.stages)
        scores = kernels[f"draft{i}.proposals"]
        sample = kernels[f"draft{i}.sample"]
        assert sample.data_deps == (f"draft{i}.proposals",)
        assert sample.abi_binding.aclnn_symbol == symbols.ArgMax
        assert sample.output_ports[0].dtype == DTypeCode.INT64
        batch, vocab = scores.output_ports[0].logical_shape
        assert batch == len(step.request_views)
        assert sample.output_ports[0].logical_shape == (batch,)
        leaf = spine.lower_kernel(sample, hw).source
        assert leaf.total_work.aiv_ops == batch * (vocab - 1)
        assert leaf.total_work.hbm_read_bytes == batch * vocab * 2
        assert leaf.tile_waves and 0 < leaf.memory_delta.ub_peak_bytes <= hw.microarch.value.ub_bytes


def test_decode_without_drafts_has_no_verify_passes() -> None:
    kernels, spine, hw = _kernels(_step(0, "full_decode_only"))
    assert DraftOp.ACCEPT.value not in kernels
    assert not any(name.startswith("draft") for name in kernels)
    assert not any(s.stage_id.startswith("_compute_slot") for s in spine.lower_kernel(kernels["embedding"], hw).source.stages)


def test_incomplete_prefix_or_slot_geometry_is_rejected() -> None:
    kernels, spine, hw = _kernels(_step(1, "full_decode_only"))
    op = kernels["accept"]
    broken = replace(op, logical_attrs=replace(op.logical_attrs, num_tokens=Slot.of(3)))
    with pytest.raises(ModelingError, match="greedy_verification_invalid_extents"):
        spine.lower_kernel(broken, hw)
    broken = replace(op, logical_attrs=replace(op.logical_attrs, elements=EMPTY_SLOT))
    with pytest.raises(ModelingError, match="verify_input_requires_slot_geometry"):
        spine.lower_kernel(broken, hw)


@pytest.mark.parametrize(("context", "visible"), [(1024, 16), (7936, 2), (8064, 1)])
def test_slot_mapping_stages_a_masked_window_per_request(context: int, visible: int) -> None:
    # 128 positions per manager block give next_power_of_2(1024 / 128 + 1)
    # table entries. The last two cases start near the 64-block row end.
    step = _step(1, "eager", context=context)
    kernels, spine, hw = _kernels(step)
    accept = kernels["accept"]
    batch = len(step.request_views)
    assert accept.logical_attrs.selection_index_read_bytes == Slot.of(float(visible * batch * 4))
    prog = spine.lower_kernel(accept, hw).source
    read = next(s for s in prog.stages if s.stage_id == DraftStage.COMPUTE_SLOT_MAPPINGS_KERNEL_READ.value)
    tokens = 2 * batch
    assert sum(a.logical_bytes for a in read.hbm_accesses) == (batch + batch + 1 + visible * batch) * 4 + tokens * 8
    bad = replace(accept, logical_attrs=replace(accept.logical_attrs, selection_index_read_bytes=Slot.of(1.0)))
    with pytest.raises(ModelingError, match="verify_invalid_block_table_bytes"):
        spine.lower_kernel(bad, hw)


def _lm_head_step(fg: int, *, uneven: bool = False) -> sim.ResolvedStep:
    spec = sim.SimulationSpec(
        model="glm-5.2", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(
            tp=2, dp=2, ep=4, sp=False,
            scoped_tp=(("lmhead_tensor_parallel_size", fg),) if fg > 1 else (),
        ),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8c8", kv_cache_dtype="int8"),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=1),
        expert=sim.ExpertOverrides(layers=2, n_routed_experts=64, num_experts_per_tok=8),
        admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    request = sim.VerifyRequest(bs=3 if uneven else 4, ctx=256, proposal_tokens=1, accepted_tokens=1)
    step = sim.resolve_step(scenario, request)
    if uneven:
        return sim.resolve_step(scenario, replace(request, request_views=step.request_views))
    return step


@pytest.mark.parametrize("fg", [1, 2])
def test_draft_lm_head_shards_and_collectives(fg: int) -> None:
    kernels, spine, hw = _kernels(_lm_head_step(fg))
    assert DraftOp.DRAFT0_LM_HEAD_PAD.value not in kernels
    head = kernels["draft0.lm_head"]
    gather = kernels["draft0.proposals"]
    rows, vocab = gather.output_ports[0].logical_shape
    assert head.output_ports[0].logical_shape == (rows * fg, vocab // (2 * fg))
    assert gather.hccl_group.value.ranks == (0, 1)
    assert spine.lower_kernel(gather, hw).source.total_work.hccl_bytes == rows * (vocab // 2) * 2
    assert kernels["draft0.sample"].data_deps == (DraftOp.DRAFT0_PROPOSALS.value,)
    if fg == 2:
        hidden = kernels["draft0.hidden_gather"]
        exchange = kernels["draft0.vocab_exchange"]
        assert hidden.hccl_group.value.ranks == exchange.hccl_group.value.ranks == (0, 2)
        assert spine.lower_kernel(hidden, hw).source.total_work.hccl_bytes == rows * head.input_ports[0].logical_shape[1] * 2
        assert spine.lower_kernel(exchange, hw).source.total_work.hccl_bytes == rows * (vocab // 4) * 2
        assert gather.data_deps == (DraftOp.DRAFT0_VOCAB_EXCHANGE.value,)
    else:
        assert DraftOp.DRAFT0_HIDDEN_GATHER.value not in kernels and DraftOp.DRAFT0_VOCAB_EXCHANGE.value not in kernels
        assert gather.data_deps == (DraftOp.DRAFT0_LM_HEAD.value,)


def test_uneven_dp_lanes_agree_on_wire_shape_and_slice_before_sampling() -> None:
    step = _lm_head_step(2, uneven=True)
    assert [len(views) for _, views in step.requests_by_replica] == [2, 1]
    plan = sim.compile_step(step).physical_plan
    assert plan is not None
    spine = CanonicalOriginSpine(resolve_deployment(step.scenario).as_case())
    lanes = {
        rank: {op.occurrence_key[-1]: op for op in ops}
        for rank, ops in plan.kernels_by_rank
    }
    assert DraftOp.DRAFT0_LM_HEAD_PAD.value not in lanes[0]
    pad = lanes[2]["draft0.lm_head_pad"]
    assert pad.abi_binding.aclnn_symbol == symbols.ConstantPadNd
    assert pad.output_ports[0].logical_shape[0] == 2 * pad.input_ports[0].logical_shape[0]
    for name in ("draft0.hidden_gather", "draft0.vocab_exchange", "draft0.aligned_logits"):
        first, second = lanes[0][name], lanes[2][name]
        assert first.input_ports[0].logical_shape == second.input_ports[0].logical_shape
        traffic = tuple(spine.lower_kernel(op, plan.hardware_env).source.total_work.hccl_bytes for op in (first, second))
        assert traffic[0] == traffic[1] > 0
    for rank, live in ((0, 2), (2, 1)):
        sampler = lanes[rank]["draft0.sample"]
        assert sampler.data_deps == (DraftOp.DRAFT0_ALIGNED_LOGITS.value,)
        assert sampler.input_ports[0].logical_shape[0] == live
        assert sampler.output_ports[0].logical_shape == (live,)


def test_mtp_recycles_post_norm_after_residual_fusion() -> None:
    spec = sim.SimulationSpec(
        model="glm-5.3-flash",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(dp=1, tp=8, ep=8, pp=1),
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
        workload=sim.WorkloadSpec(prompt_tokens=512, output_tokens=48, concurrency=1),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    step = sim.resolve_step(scenario, sim.VerifyRequest(bs=1, ctx=512, proposal_tokens=3))
    kernels, _, _ = _kernels(step)
    for i in (1, 2):
        feature = kernels[f"draft{i}.eh_norm"]
        assert feature.abi_binding.aclnn_symbol == ObservedKernel.FUSED_EH_NORM.value
        prior = f"draft{i - 1}.final_norm"
        assert prior in feature.data_deps
        previous = next(p for p in feature.input_ports if p.port_name == ObservedPort.PREV_PTR.value)
        assert (previous.producer_op_id, previous.producer_port_name) == (prior, PhysicalPort.OUTPUT.value)
        assert kernels[f"draft{i}.embed"].data_deps == (f"draft{i - 1}.sample",)


def test_ragged_verification_masks_stats_rows_but_reserves_sample_slab() -> None:
    step = _step(3, "eager", (0, 2))
    short, long = step.request_views
    views = (replace(short, q_len=2, draft_proposal_tokens=1), long)
    ragged = sim.resolve_step(
        step.scenario, sim.VerifyRequest(bs=2, ctx=1024, proposal_tokens=3, request_views=views),
    )
    kernels, spine, hw = _kernels(ragged)
    accept = kernels["accept"]
    rows, vocab = accept.input_ports[0].logical_shape
    assert rows == 2 + 4
    assert accept.logical_attrs.abi.value.token_aligned_rows == Slot.of(2 * (3 + 1))
    assert accept.logical_attrs.num_tokens == Slot.of(1 + 3)
    program = spine.lower_kernel(accept, hw).source
    assert _payload(program, "_compute_local_logits_stats_kernel.read") == 4 * vocab * 2
    assert _payload(program, "_resample_kernel.read") == 0
