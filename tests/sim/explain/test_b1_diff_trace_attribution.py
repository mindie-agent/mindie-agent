# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""B1 comparator, rank/occurrence_key integrity, and 4-way Slice attribution unit tests."""

from __future__ import annotations

import csv
import random
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.sim import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    predict,
)
from mindie_agent.sim.explain import (
    KernelTraceEntry,
    explain_against_trace,
    kernel_trace_from_plan,
    layered_kernel_trace_from_plan,
    load_kernel_details_csv,
)
from mindie_agent.sim.ir.affine_legalize import GlueInitRole, classify_glue_or_init_symbol
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.leaf_specs import VectorNormKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan

pytestmark = pytest.mark.tier0


def _compile_dsv32_a3_plan():
    spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=2, dp=2, ep=4),
        opt=OptimizationSpec(quant="w4a8"),
        env=RuntimeEnv(stack="vllm-ascend"),
        expert=ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    return predict(spec, request=DecodeRequest(bs=2, ctx=128))


def _compile_qwen3_plan():
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=ParallelSpec(tp=2),
        opt=OptimizationSpec(quant="bf16"),
        env=RuntimeEnv(stack="vllm-ascend"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    return predict(spec, request=DecodeRequest(bs=1, ctx=128))


def test_replica_full_occurrence_key_binding_survives_receipt_shuffle() -> None:
    """Two replicas sharing the same op_id with distinct M/durations bind strictly via 4-tuple key."""
    pred = _compile_dsv32_a3_plan()
    plan = pred.physical_plan
    receipt = pred.evaluated_origin
    assert plan is not None and receipt is not None

    ops_r0 = dict(plan.kernels_by_rank)[0]
    ops_r2 = dict(plan.kernels_by_rank)[2]
    target_op_id = ops_r0[0].occurrence_key[-1]
    assert any(op.occurrence_key[-1] == target_op_id for op in ops_r2)

    # Give replica 0 (M=2 -> keep shape, dur=12_345ns) and replica 1/rank 2 (different M & dur=98_765ns)
    # distinct timings for the same op_id.
    def _scaled_op(op: PhysicalKernelOp, batch_dim: int) -> PhysicalKernelOp:
        if not op.input_ports:
            return op
        first_in = op.input_ports[0]
        if not first_in.logical_shape:
            return op
        new_shape = (batch_dim, *first_in.logical_shape[1:])
        return replace(op, input_ports=(replace(first_in, logical_shape=new_shape), *op.input_ports[1:]))

    mutated_r0 = tuple(_scaled_op(op, 2) if op.occurrence_key[-1] == target_op_id else op for op in ops_r0)
    mutated_r2 = tuple(_scaled_op(op, 6) if op.occurrence_key[-1] == target_op_id else op for op in ops_r2)
    plan_two_m = replace(plan, kernels_by_rank=((0, mutated_r0), (2, mutated_r2)))

    mutated_krs = []
    for kr in receipt.kernels:
        if kr.occurrence_key[-1] == target_op_id:
            if kr.occurrence_key[2] == 0:
                mutated_krs.append(replace(kr, duration_ns=12_345, duration_us=12.345))
            elif kr.occurrence_key[2] == 2:
                mutated_krs.append(replace(kr, duration_ns=98_765, duration_us=98.765))
            else:
                mutated_krs.append(kr)
        else:
            mutated_krs.append(kr)

    base_receipt = replace(receipt, kernels=tuple(mutated_krs))
    baseline_r0 = kernel_trace_from_plan(plan_two_m, base_receipt, rank=0)
    baseline_r2 = kernel_trace_from_plan(plan_two_m, base_receipt, rank=2)

    assert baseline_r0[0].input_shapes[0][0] == 2
    assert baseline_r0[0].duration_ns == 12_345
    assert baseline_r2[0].input_shapes[0][0] == 6
    assert baseline_r2[0].duration_ns == 98_765

    # Shuffling receipt.kernels in any order must leave rank 0 per-kernel durations strictly identical.
    rng = random.Random(42)
    for _ in range(5):
        shuffled = list(mutated_krs)
        rng.shuffle(shuffled)
        shuffled_receipt = replace(receipt, kernels=tuple(shuffled))
        r0_entries = kernel_trace_from_plan(plan_two_m, shuffled_receipt, rank=0)
        assert [e.duration_ns for e in r0_entries] == [e.duration_ns for e in baseline_r0]
        assert [e.occurrence_key for e in r0_entries] == [e.occurrence_key for e in baseline_r0]
        assert r0_entries[0].input_shapes[0][0] == 2
        assert r0_entries[0].duration_ns == 12_345


def test_strict_errors_for_missing_rank_duplicate_occ_step_conflict_and_unexpanded_one_to_many(
    tmp_path: Path,
) -> None:
    """Missing target rank, duplicate occurrence_key, ambiguous step, and unexpanded 1:N fail closed."""
    pred = _compile_qwen3_plan()
    plan = pred.physical_plan
    receipt = pred.evaluated_origin
    assert plan is not None and receipt is not None

    ops0 = dict(plan.kernels_by_rank)[0]
    first_op = ops0[0]

    # 1. Missing target rank never silently falls back to rank 0.
    with pytest.raises(ModelingError, match="trace_missing_rank:7"):
        kernel_trace_from_plan(plan, receipt, rank=7)

    # 2. Duplicate rank entry in kernels_by_rank.
    dup_rank_plan = replace(plan, kernels_by_rank=((0, ops0), (0, ops0)))
    with pytest.raises(ModelingError, match="trace_duplicate_plan_rank:0"):
        kernel_trace_from_plan(dup_rank_plan, receipt, rank=0)

    # 3. Duplicate full occurrence_key in plan and in receipt.
    dup_plan = replace(plan, kernels_by_rank=((0, (first_op, *ops0)),))
    with pytest.raises(ModelingError, match="trace_duplicate_plan_occurrence_key"):
        kernel_trace_from_plan(dup_plan, receipt, rank=0)

    dup_receipt = replace(receipt, kernels=(receipt.kernels[0], *receipt.kernels))
    with pytest.raises(ModelingError, match="trace_duplicate_receipt_occurrence_key"):
        kernel_trace_from_plan(plan, dup_receipt, rank=0)

    # 4. Ambiguous/non-single step keys in plan and receipt.
    step1_op = replace(first_op, occurrence_key=(0, 1, 0, f"{first_op.occurrence_key[3]}_s1"))
    multi_step_plan = replace(plan, kernels_by_rank=((0, (*ops0, step1_op)),))
    with pytest.raises(ModelingError, match="trace_ambiguous_plan_steps"):
        kernel_trace_from_plan(multi_step_plan, receipt, rank=0)

    step1_kr = replace(receipt.kernels[0], occurrence_key=(0, 1, 0, receipt.kernels[0].occurrence_key[3]))
    multi_step_receipt = replace(receipt, kernels=(*receipt.kernels, step1_kr))
    with pytest.raises(ModelingError, match="trace_ambiguous_receipt_steps"):
        kernel_trace_from_plan(plan, multi_step_receipt, rank=0)

    # Conflicting CSV Iteration ID vs Step ID or mixed steps without iteration_id filter.
    bad_csv = tmp_path / "conflict_step.csv"
    with bad_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Name", "Type", "Stream ID", "Iteration ID", "Step ID"])
        w.writerow(["RmsNorm", "RmsNorm", "0", "0", "1"])
    with pytest.raises(ModelingError, match="trace_conflicting_csv_step_keys"):
        load_kernel_details_csv(bad_csv)

    mixed_csv = tmp_path / "mixed_step.csv"
    with mixed_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Name", "Type", "Stream ID", "Step ID"])
        w.writerow(["RmsNorm", "RmsNorm", "0", "0"])
        w.writerow(["MatMulV3", "MatMulV3", "0", "1"])
    with pytest.raises(ModelingError, match="trace_ambiguous_csv_steps"):
        load_kernel_details_csv(mixed_csv)

    # 5. Unexpanded 1:N mappings (composite fallback / pad_two_launch=True with single kernel).
    unexpanded_composite = replace(
        first_op,
        abi_binding=replace(
            first_op.abi_binding,
            abi_available=True,
            implementation_id="custom_composite",
            aclnn_symbol="aclnnCustom",
            launch_path="torch_composite",
            abi_verification_basis="composite_fallback",
            device_kernel_expansion=(),
        ),
    )
    bad_comp_plan = replace(plan, kernels_by_rank=((0, (unexpanded_composite, *ops0[1:])),))
    with pytest.raises(ModelingError, match="trace_unexpanded_one_to_many"):
        kernel_trace_from_plan(bad_comp_plan, None, rank=0)

    unexpanded_pad = replace(
        first_op,
        spec=VectorNormKernelSpec(pad_two_launch=True),
        abi_binding=replace(first_op.abi_binding, device_kernel_expansion=("PadV3",)),
    )
    bad_pad_plan = replace(plan, kernels_by_rank=((0, (unexpanded_pad, *ops0[1:])),))
    with pytest.raises(ModelingError, match="trace_unexpanded_one_to_many"):
        kernel_trace_from_plan(bad_pad_plan, None, rank=0)


def test_dsv32_a3_device0_exposes_14_slice_kernels_and_no_parent_duration_double_count() -> None:
    """DS-V3.2 A3 rank 0 surfaces all 14 Slice device kernels without duplicating 1:N parent durations."""
    pred = _compile_dsv32_a3_plan()
    plan = pred.physical_plan
    receipt = pred.evaluated_origin
    assert plan is not None and receipt is not None

    dev_entries = kernel_trace_from_plan(plan, receipt, rank=0)
    slice_entries = [
        entry
        for entry in dev_entries
        if (cls := classify_glue_or_init_symbol(entry.symbol, kernel_type=entry.kernel_type)) is not None
        and cls.role is GlueInitRole.SLICE
    ]
    assert len(slice_entries) == 14
    assert all(entry.parent_call == "aclnnContiguous" for entry in slice_entries)
    assert all(entry.has_affine_evidence is True for entry in slice_entries)
    assert all(entry.occurrence_key is not None and entry.occurrence_key[2] == 0 for entry in slice_entries)

    # Legacy parent-call view hides Slice under aclnnContiguous, while layered trace preserves both.
    parent_entries = kernel_trace_from_plan(plan, receipt, rank=0, granularity="parent_call")
    assert not any(
        (cls := classify_glue_or_init_symbol(e.symbol)) is not None and cls.role is GlueInitRole.SLICE
        for e in parent_entries
    )
    assert sum(1 for e in parent_entries if e.symbol == "aclnnContiguous") == 14

    layered = layered_kernel_trace_from_plan(plan, receipt, rank=0)
    assert layered.logical_graph_sha256 == plan.logical_graph_sha256
    assert layered.rank == 0
    assert layered.step_id == 0
    # The old 80/80 snapshot silently assumed one device launch per parent.
    # Join each rank-local occurrence to its receipt and expand the actual ABI in order.
    ops0 = dict(plan.kernels_by_rank)[0]
    durations = {k.occurrence_key: k.duration_ns for k in receipt.kernels if k.occurrence_key[2] == 0}
    keys = [op.occurrence_key for op in ops0]
    assert len(set(keys)) == len(keys) == len(durations)
    assert [p.occurrence_key for p in layered.parent_calls] == keys
    assert [p.duration_ns for p in layered.parent_calls] == [durations[key] for key in keys]
    assert layered.device_kernels == tuple(child for p in layered.parent_calls for child in p.device_kernels)
    assert layered.device_kernels == dev_entries
    for op, parent in zip(ops0, layered.parent_calls, strict=True):
        expansion = op.abi_binding.device_kernel_expansion
        assert expansion and parent.device_kernel_expansion == expansion
        assert [(c.occurrence_key, c.sub_index, c.sub_count, c.symbol) for c in parent.device_kernels] == [
            (op.occurrence_key, i, len(expansion), symbol) for i, symbol in enumerate(expansion)
        ]
        for child in parent.device_kernels:
            assert child.parent_duration_ns == parent.duration_ns
            assert child.duration_ns == (parent.duration_ns if len(expansion) == 1 else None)

    # Real self-diff passes with 14 attributed affine_glue entries and zero unattributed entries.
    self_diff = explain_against_trace(plan, dev_entries, explain_map=pred.explain_map, receipt=receipt, rank=0)
    assert self_diff.exact_order_match is True
    assert self_diff.exact_launch_claim_blocked is False
    assert self_diff.unattributed_count == 0
    assert self_diff.logical_graph_sha256 == plan.logical_graph_sha256
    assert self_diff.rank == 0
    assert self_diff.step_id == 0
    assert len(self_diff.correspondence_details) == len(dev_entries)
    assert self_diff.slice_attribution_count_map()["affine_glue"] == 14

    # 1:N expansion: split parent vs sub-kernels cleanly; never copy parent_duration_ns onto each sub-kernel.
    base_op = ops0[0]
    multi_op = replace(
        base_op,
        spec=VectorNormKernelSpec(pad_two_launch=True),
        abi_binding=replace(
            base_op.abi_binding,
            aclnn_symbol="aclnnPadV3",
            device_kernel_expansion=("MemSet", "PadV3"),
        ),
    )
    multi_plan = PhysicalKernelPlan(
        logical_graph_sha256=plan.logical_graph_sha256,
        hardware_env=plan.hardware_env,
        stack_id=plan.stack_id,
        rewrite_plan_digest=plan.rewrite_plan_digest,
        kernels_by_rank=((0, (multi_op,)),),
        semantic_regions=(),
        persistent_buffers=(),
    )
    one_kr = replace(receipt.kernels[0], occurrence_key=multi_op.occurrence_key, duration_ns=5_000, duration_us=5.0)
    multi_receipt = replace(receipt, kernels=(one_kr,))
    multi_entries = kernel_trace_from_plan(multi_plan, multi_receipt, rank=0)
    assert len(multi_entries) == 2
    assert [e.symbol for e in multi_entries] == ["MemSet", "PadV3"]
    assert [e.sub_index for e in multi_entries] == [0, 1]
    assert all(e.sub_count == 2 for e in multi_entries)
    assert all(e.parent_call == "aclnnPadV3" for e in multi_entries)
    assert all(e.occurrence_key == multi_op.occurrence_key for e in multi_entries)
    assert all(e.parent_duration_ns == 5_000 for e in multi_entries)
    assert all(e.duration_ns is None for e in multi_entries)
    assert sum(e.duration_ns or 0 for e in multi_entries) == 0


def test_four_way_slice_attribution_and_unattributed_blocks_exact_launch_claim() -> None:
    """Strictly verify (a) device_kernel_expansion_present, (b) affine_glue, (c) abi_expansion_missing, (d) unattributed."""
    # (a) device_kernel_expansion_present: parent view exposes aclnnContiguous while device trace shows Slice.
    pred = _compile_dsv32_a3_plan()
    plan = pred.physical_plan
    receipt = pred.evaluated_origin
    assert plan is not None and receipt is not None

    parent_entries = kernel_trace_from_plan(plan, receipt, rank=0, granularity="parent_call")
    dev_entries = kernel_trace_from_plan(plan, receipt, rank=0, granularity="device_kernel")
    parent_vs_dev = explain_against_trace(parent_entries, dev_entries, explain_map=pred.explain_map)
    assert parent_vs_dev.exact_order_match is False
    counts_a = parent_vs_dev.slice_attribution_count_map()
    assert counts_a["device_kernel_expansion_present"] == 14
    assert counts_a["unattributed"] == 0

    # (b) affine_glue: independent producer->consumer tensor edge with ABI incompatibility.
    prod = KernelTraceEntry(
        "k0", "MatMulV3", stream_id=0, output_shapes=((2, 2112),), output_layouts=("ND",),
    )
    cons = KernelTraceEntry(
        "k1", "RmsNorm", stream_id=0, input_shapes=((2, 1536),), input_layouts=("ND",),
    )
    obs_prod = KernelTraceEntry(
        "o0", "MatMulV3", stream_id=0, output_shapes=((2, 2112),), output_layouts=("ND",),
    )
    obs_slice_affine = KernelTraceEntry(
        "o1",
        "Slice",
        stream_id=0,
        input_shapes=((2, 2112),),
        output_shapes=((2, 1536),),
        dtypes=("bf16",),
        source_ports=("k0:output",),
        duration_ns=2_100,
    )
    obs_cons = KernelTraceEntry(
        "o2", "RmsNorm", stream_id=0, input_shapes=((2, 1536),), input_layouts=("ND",),
    )
    diff_b = explain_against_trace((prod, cons), (obs_prod, obs_slice_affine, obs_cons))
    assert diff_b.slice_attribution_count_map()["affine_glue"] == 1
    assert diff_b.unattributed_count == 0

    # (c) abi_expansion_missing: parent_call & IO ports match expected op, yet device_kernel_expansion omitted ViewCopy/MemSet.
    exp_mm = KernelTraceEntry(
        "k0",
        "MatMulV3",
        stream_id=0,
        parent_call="aclnnMatmul",
        input_shapes=((2, 1536),),
        output_shapes=((2, 1536),),
        dtypes=("bf16",),
        source_ports=("qkv:out",),
        device_kernel_expansions=("MatMulV3",),
    )
    obs_extra_vc = KernelTraceEntry(
        "o1",
        "ViewCopy",
        stream_id=0,
        parent_call="aclnnMatmul",
        input_shapes=((2, 1536),),
        output_shapes=((2, 1536),),
        dtypes=("bf16",),
        source_ports=("qkv:out",),
        duration_ns=1_500,
    )
    obs_explicit_init = KernelTraceEntry(
        "o2",
        "MemSet",
        stream_id=0,
        parent_call="torch.zeros",
        input_shapes=((2, 1536),),
        dtypes=("bf16",),
        source_code_explicit_init=True,
        duration_ns=900,
    )
    diff_c = explain_against_trace((exp_mm,), (exp_mm, obs_extra_vc, obs_explicit_init))
    assert diff_c.slice_attribution_count_map()["abi_expansion_missing"] == 2
    assert diff_c.unattributed_count == 0

    # (d) unattributed: matched only by kernel name and neighbor position (missing parent/edge/stream/sig).
    # Must retain count & duration and explicitly BLOCK claiming exact launch match.
    bare_exp = (
        KernelTraceEntry("e0", "RmsNorm", stream_id=0, dtypes=("bf16",)),
        KernelTraceEntry("e1", "Slice"),
        KernelTraceEntry("e2", "MatMulV3", stream_id=0, dtypes=("bf16",)),
    )
    bare_obs = (
        KernelTraceEntry("o0", "RmsNorm", stream_id=0, dtypes=("bf16",)),
        KernelTraceEntry("o1", "Slice", duration_ns=7_500),
        KernelTraceEntry("o2", "MatMulV3", stream_id=0, dtypes=("bf16",)),
    )
    diff_d = explain_against_trace(bare_exp, bare_obs)
    assert diff_d.unattributed_count == 1
    assert diff_d.unattributed_duration_ns == 7_500
    assert diff_d.slice_attribution_count_map()["unattributed"] == 1
    assert diff_d.exact_launch_claim_blocked is True
    assert diff_d.exact_order_match is False
    assert diff_d.first_divergence_kind == "unattributed_glue"
    wire = diff_d.to_dict()
    assert wire["exact_order_match"] is False
    assert wire["exact_launch_claim_blocked"] is True
    assert wire["unattributed_count"] == 1
    assert wire["unattributed_duration_ns"] == 7_500
    assert isinstance(wire["correspondence_details"], list) and len(wire["correspondence_details"]) == 3


def test_multicriteria_adjudication_catches_stream_and_cross_stream_event_order() -> None:
    """Identical symbol sequence with swapped stream/cross-stream event dependencies must diverge."""
    exp = (
        KernelTraceEntry("k0", "MatMulV3", stream_id=0, signal_events=("ev1",), rank=0, step_id=0, phase="decode"),
        KernelTraceEntry("k1", "MatMulV3", stream_id=1, wait_events=("ev1",), rank=0, step_id=0, phase="decode"),
    )
    obs_swapped = (
        KernelTraceEntry("o0", "MatMulV3", stream_id=1, wait_events=("ev1",), rank=0, step_id=0, phase="decode"),
        KernelTraceEntry("o1", "MatMulV3", stream_id=0, signal_events=("ev1",), rank=0, step_id=0, phase="decode"),
    )
    diff = explain_against_trace(exp, obs_swapped)
    assert diff.exact_order_match is False
    assert diff.first_divergence_kind == "signature_mismatch"
    assert diff.signature_mismatches[0].mismatch_fields == ("stream_id", "wait_events", "signal_events")
    assert diff.sampling_window == "rank=0 step=0 iter=- phase=decode"
