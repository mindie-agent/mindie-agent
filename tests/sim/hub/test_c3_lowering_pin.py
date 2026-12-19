# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural launch, physical quantization and pin invariants for CANN lowering."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from _support.clean_step import build_clean_spec, compile_clean_step, compose_clean_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.profiler.reconcile.ingest import read_kernel_details
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_specs import (
    CollectiveKernelSpec,
    MatrixKernelSpec,
    VectorNormKernelSpec,
    mx_quant_terms,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import DecodeRequest, VerifyRequest
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned NPU")
def test_live_dense_clone_launches(tmp_path: Path) -> None:
    """Isolate clone launches between inexpensive in-place correctness checks."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    # Probe both binary and decimal cutoffs, including one BF16 element
    # on either side. The sentinel writes only half the destination.
    boundaries = (400_000, 400 * 1024, 448 * 1024, 480 * 1024, 500_000, 500 * 1024, 512 * 1024)
    sizes = sorted({4096, 393_216, 397_312, 520_192, 1_048_576,
                    *(k * 1024 for k in range(400, 509, 4)),
                    *(n + delta for n in boundaries for delta in (-2, 0, 2))})
    base = torch.ones((max(sizes) // 2,), dtype=torch.bfloat16, device=device)
    mask = torch.arange(base.numel()).remainder(2).eq(0).to(device)
    base.clone().masked_fill_(mask, 0)
    torch.npu.synchronize()
    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(tmp_path)),
    ) as capture:
        copies = []
        for contiguous in (False, True):
            for byte_count in sizes:
                rows = byte_count // base.element_size()
                source = base[:rows]
                cloned = source.clone(memory_format=torch.contiguous_format) if contiguous else source.clone()
                copies.append(cloned.masked_fill_(mask[:rows], 0))
        torch.npu.synchronize()
        capture.step()
    assert base.cpu().eq(1).all().item()
    expected = (~mask.cpu()).to(dtype=torch.bfloat16)
    assert all(torch.equal(copy.cpu(), expected[:copy.numel()]) for copy in copies)
    (details,) = tmp_path.rglob("kernel_details.csv")
    launches: list[tuple[str, ...]] = []
    group: list[str] = []
    for record in read_kernel_details(details):
        if record.kernel_type == "MaskedFill":
            launches.append(tuple(group))
            group.clear()
        else:
            group.append(record.kernel_type)
    assert not group and len(launches) == len(copies)
    for index, layout in enumerate(("preserve", "contiguous")):
        begin = index * len(sizes)
        for i, nbytes in enumerate(sizes):
            assert launches[begin + i] == (() if nbytes <= 400_000 else ("TensorMove",)), (layout, nbytes)


_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3, _A5 = "Ascend910_9382", "Ascend950DT_9582"
_RC, _NIGHTLY = StackReleasePin.ASCEND_V0340RC1, StackReleasePin.ASCEND_NIGHTLY
_PREVIEW = StackReleasePin.ASCEND_QWEN4_PREVIEW


def _plan(
    sku: str, pin: StackReleasePin, *, rows: int, quant: str = "bf16", tp: int = 2,
    model: str = "qwen3-32b", capture: bool = False, phase: Literal["decode", "prefill"] = "decode",
) -> PhysicalKernelPlan:
    case = compose_clean_case(model, sku, options={
        "admission_mode": _PROBE, "layers": 1, "tp": tp, "stack_version": pin.value,
        "quant": quant, "graph_capture_mode": "full" if capture else "none",
    })
    request = StepRequest(
        phase, tokens=rows if phase == "prefill" else 1, sequences=rows if phase == "decode" else 1,
        context=32, scope="model", admission_mode=_PROBE,
    )
    _, _, _, plan = compile_clean_step(case, request)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    return plan


@pytest.mark.tier0
@pytest.mark.parametrize(("sku", "pin", "tp", "active", "bucket"), [
    (_A3, _RC, 2, 3, 4), (_A5, _NIGHTLY, 2, 5, 8), (_A3, _RC, 1, 3, 4), (_A5, _RC, 4, 4, 4),
])
def test_tp_capture_bucket_matches_both_collective_launch_ports(
    sku: str, pin: StackReleasePin, tp: int, active: int, bucket: int,
) -> None:
    plan = _plan(sku, pin, rows=active, tp=tp, capture=True)
    for _, kernels in plan.kernels_by_rank:
        by_id = {k.occurrence_key[-1]: k for k in kernels}
        assert by_id["embedding"].output_ports[0].logical_shape[0] == bucket
        expected_expansion = ("hcom_allReduce_AicpuKernel",) if sku == _A5 else ("hcom_allReduce_",)
        reductions = [k for k in kernels if k.abi_binding.device_kernel_expansion == expected_expansion]
        if tp == 1:
            assert not reductions
            continue
        assert {"embedding_allreduce", "s0.l0.attn_allreduce", "s0.l0.ffn_allreduce"} <= {k.occurrence_key[-1] for k in reductions}
        for k in reductions:
            assert k.input_ports[0].physical_shape == k.output_ports[0].physical_shape
            assert k.input_ports[0].physical_shape[0] == bucket
            assert isinstance(k.spec, CollectiveKernelSpec)
            assert k.spec.payload_bytes == k.input_ports[0].physical_bytes == k.output_ports[0].physical_bytes
        assert by_id["s0.l0.attn_allreduce"].input_ports[0].logical_shape[0] == active


@pytest.mark.tier0
@pytest.mark.parametrize("tp", [1, 2])
def test_draft_projection_storage_tracks_capture_while_each_round_keeps_its_query_rows(tp: int) -> None:
    case = compose_clean_case("qwen3-8b", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": tp, "quant": "bf16",
        "spec_method": "eagle3", "mtp_proposal_tokens": 2, "mtp_acceptance_length": 1.0,
        "graph_capture_mode": "decode_only_graph_capture",
        "concurrency": 3, "prompt_tokens": 512, "output_tokens": 16,
    })
    request = StepRequest("decode", 3, 512, 3, admission_mode=_PROBE, scope="model")
    spine, _, graph, plan = compile_clean_step(case, request)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    assert spine.evaluate(plan).subgraph_conservation.value.is_clean
    for rank, kernels in plan.kernels_by_rank:
        draft = {n.op_id: n for n in dict(graph.nodes_by_rank)[rank] if n.role == "draft" and n.layer_idx == 0}
        projections: list[int] = []
        reductions: list[int] = []
        for op in kernels:
            node = draft.get(op.occurrence_key[-1])
            if node is None:
                continue
            # Only the initial verification round uses the padded three-position
            # capture. The following draft call launches one row per request.
            storage = 12 if node.op_id.startswith("draft0.") else 3
            if isinstance(op.spec, MatrixKernelSpec):
                x, = (port for port in op.input_ports if port.port_name != "weight")
                assert x.logical_shape == (op.spec.m, op.spec.k)
                assert x.physical_shape == (storage, op.spec.k)
                assert x.physical_bytes == storage * op.spec.k * 2
                assert op.output_ports[0].logical_shape == (op.spec.m, op.spec.n)
                assert op.output_ports[0].physical_shape == (storage, op.spec.n)
                projections.append(op.spec.m)
            elif isinstance(op.spec, CollectiveKernelSpec):
                x, = op.input_ports
                assert x.physical_shape == op.output_ports[0].physical_shape == (storage, 4096)
                assert x.physical_bytes == op.spec.payload_bytes == storage * 4096 * 2
                reductions.append(x.logical_shape[0])
        # Four projections per round. The initial verification covers all
        # three positions, then each request contributes one query.
        assert projections == [9] * 4 + [3] * 4
        assert reductions == ([9, 9, 3, 3] if tp == 2 else [])


@pytest.mark.tier0
@pytest.mark.parametrize("pin", [_RC, _NIGHTLY, _PREVIEW])
def test_nightly_out_of_place_collective_and_rotary(pin: StackReleasePin) -> None:
    plan = _plan(_A3, pin, rows=512, phase="prefill")
    for _, kernels in plan.kernels_by_rank:
        by_id = {k.occurrence_key[-1]: k for k in kernels}
        for name, parent in (("embedding_allreduce", "embedding.mask"), ("s0.l0.attn_allreduce", "s0.l0.o_proj"), ("s0.l0.ffn_allreduce", "s0.l0.down")):
            (dependency,) = by_id[name].data_deps
            if pin == _NIGHTLY:
                copy = by_id[dependency]
                assert copy.abi_binding.device_kernel_expansion == ("TensorMove",)
                assert copy.data_deps == (parent,)
                assert copy.input_ports[0].physical_shape == by_id[name].input_ports[0].physical_shape
            else:
                assert dependency == parent
        rope = by_id["s0.l0.rope"]
        if pin == _NIGHTLY:
            assert rope.abi_binding.device_kernel_expansion == ("_triton_rope",)
            assert tuple(p.port_name for p in rope.input_ports) == ("query", "key", "cos_sin_cache", "positions")
            assert rope.input_ports[-1].logical_shape == (512,)
            assert rope.input_ports[-1].dtype == DTypeCode.INT64
            for dependency, source in zip(rope.data_deps, ("s0.l0.q_norm", "s0.l0.k_norm"), strict=True):
                copied = by_id[dependency]
                assert copied.data_deps == (source,)
                assert copied.abi_binding.device_kernel_expansion == ("TensorMove",)
                assert copied.input_ports[0].physical_shape == by_id[source].output_ports[0].physical_shape
        else:
            assert not any(dep.startswith(rope.occurrence_key[-1] + ".affine.before.") for dep in rope.data_deps)


@pytest.mark.tier0
@pytest.mark.parametrize(("pin", "rows", "expected"), [(_NIGHTLY, 1, 0), (_NIGHTLY, 2, 1), (_RC, 2, 0)])
def test_packed_gdn_avoids_repacking_single_row(pin: StackReleasePin, rows: int, expected: int) -> None:
    plan = _plan(_A3, pin, model="qwen3.8-27b", rows=rows, quant="w8a8_dynamic", tp=4)
    for _, kernels in plan.kernels_by_rank:
        names = tuple(name for k in kernels for name in k.abi_binding.device_kernel_expansion)
        assert names.count("fused_gdn_prepare_kernel") == expected


@pytest.mark.tier0
@pytest.mark.parametrize("quant", ["mxfp8", "mxfp4", "w4a8_mxfp"])
def test_dense_mx_weight_pairs_follow_k_and_n(quant: str) -> None:
    plan = _plan(_A5, _RC, rows=8, quant=quant)
    for _, kernels in plan.kernels_by_rank:
        projections = [k for k in kernels if k.occurrence_key[-1] in {"s0.l0.qkv", "s0.l0.gate_up", "s0.l0.down"}]
        assert len(projections) == 3
        for kernel in projections:
            spec = kernel.spec
            assert isinstance(spec, MatrixKernelSpec)
            (weight,) = (p for p in kernel.input_ports if p.port_name == "weight")
            pairs = (spec.k + 63) // 64
            assert weight.scales.kind == "e8m0_block1x32"
            assert weight.scales.dtype == DTypeCode.FP8_E8M0
            assert weight.scales.group_size == 32
            assert weight.scales.shape == (pairs, spec.n, 2)
            assert weight.scales.byte_count == 2 * pairs * spec.n


@pytest.mark.tier0
@pytest.mark.parametrize(("dtype", "emax"), [
    (DTypeCode.FP4_E2M1, 2), (DTypeCode.MXFP4, 2), (DTypeCode.FP8_E4M3, 8), (DTypeCode.FP8_E5M2, 15),
])
def test_mx_scale_uses_target_exponent_bound(dtype: DTypeCode, emax: int) -> None:
    terms = mx_quant_terms("activation", (5, 128), (5, 2, 2), dtype, 32)
    assert next(t.operands for t in terms if t.operation == "mx_exponent") == ("mx_max", emax)
    assert terms[-2].conversion.value.dst_dtype == dtype
    assert terms[-1].conversion.value.dst_dtype == DTypeCode.FP8_E8M0


@pytest.mark.tier0
@pytest.mark.parametrize(("rows", "moved"), [(1, ()), (48, ()), (49, ("query",)), (390, ("query",)), (391, ("query", "key"))])
def test_rotary_copies_independently_follow_device_copy_limit(rows: int, moved: tuple[str, ...]) -> None:
    plan = _plan(_A3, _NIGHTLY, rows=rows, phase="prefill")
    for _, kernels in plan.kernels_by_rank:
        by_id = {k.occurrence_key[-1]: k for k in kernels}
        rope = by_id["s0.l0.rope"]
        query, key, coefficients, positions = rope.input_ports
        assert query.logical_shape == (rows, 32, 128)
        assert key.logical_shape == (rows, 4, 128)
        assert coefficients.logical_shape == (rows, 128)
        assert positions.logical_shape == (rows,)
        assert rope.output_ports[0].logical_shape == (rows, 32, 128)
        assert rope.output_ports[1].logical_shape == (rows, 4, 128)
        assert tuple(
            p.port_name for p in (query, key)
            if by_id[p.producer_op_id].abi_binding.device_kernel_expansion == ("TensorMove",)
        ) == moved


@pytest.mark.tier0
def test_consumer_views_do_not_duplicate_existing_situ_slice_bindings() -> None:
    plan = _plan(_A3, _NIGHTLY, rows=4, model="kimi-k3", tp=2)
    for _, kernels in plan.kernels_by_rank:
        by_id = {k.occurrence_key[-1]: k for k in kernels}
        gate = by_id["s0.l0.situ.gate"]
        (operand,) = gate.input_ports
        source = by_id[operand.producer_op_id]
        assert operand.port_name == "output"
        assert source.data_deps == ("s0.l0.gate_up",)
        assert source.abi_binding.device_kernel_expansion == ("Slice",)


@pytest.mark.tier0
def test_partial_rotary_views_restore_tokens_after_flat_gemma_rmsnorm() -> None:
    spec = build_clean_spec("minimax-m3", _A3, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 4, "ep": 4,
        "stack_version": _NIGHTLY.value, "quant": "bf16",
        "spec_method": "eagle3", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.5,
        "graph_capture_mode": "full_decode_only", "enable_flashcomm1": False, "sp": False,
    })
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    plan = compile_logical_step(resolve_step(scenario, VerifyRequest(bs=4, ctx=528, proposal_tokens=3))).physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        by_id = {k.occurrence_key[-1]: k for k in kernels}
        rope = by_id["s0.l0.rope"]
        query, key, coefficients, positions = rope.input_ports
        # GemmaRmsNorm reduces the last axis. Its leaf flattens the
        # leading axes for work, while the buffer retains the head view.
        for operand, heads in ((query, 16), (key, 1)):
            norm = by_id[operand.producer_op_id]
            assert norm.abi_binding.aclnn_symbol == "aclnnGemmaRmsNorm"
            assert isinstance(norm.spec, VectorNormKernelSpec)
            assert (norm.spec.rows, norm.spec.width) == (16 * heads, 128)
            source, = (p for p in norm.output_ports if p.port_name == operand.producer_port_name)
            assert source.physical_shape == operand.physical_shape == (16, heads, 128)
            assert source.physical_bytes == operand.physical_bytes == 16 * heads * 128 * 2
            assert source.dtype == operand.dtype == DTypeCode.BF16
        assert query.logical_shape == (16, 16, 128)
        assert key.logical_shape == (16, 1, 128)
        assert coefficients.logical_shape == (16, 64)
        assert positions.logical_shape == (16,)
        assert rope.output_ports[0].logical_shape == (16, 16, 128)
        assert rope.output_ports[1].logical_shape == (16, 1, 128)


@pytest.mark.tier0
def test_body_entry_shard_preserves_external_backing_and_rejects_missing_supply() -> None:
    spec = build_clean_spec("qwen3.6-35b-a3b", "Ascend910_9362", options={
        "admission_mode": _PROBE, "layers": 1, "tp": 4, "ep": 4, "stack_version": _NIGHTLY.value,
        "quant": "w8a8", "graph_capture_mode": "full_decode_only", "concurrency": 8,
        "prompt_tokens": 4096, "output_tokens": 8, "enable_flashcomm1": True, "sp": True,
    })
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=8, ctx=4096))
    plan = compile_logical_step(step, scope="body").physical_plan
    assert plan.verify_work_conservation().value.is_clean
    shard = next(w for w in plan.structural_aliases if w.occurrence == (0, 0, 0, "sp_shard"))
    assert shard.producer == (0, 0, 0, "analysis_input")
    assert shard.boundary_input.value.shape == (8, 2048)
    assert shard.payload_bytes == 2 * 2048 * 2
    with pytest.raises(ModelingError, match="invalid_structural_alias_boundary_input"):
        replace(shard, producer=(0, 0, 1, "analysis_input"))
    with pytest.raises(ModelingError, match="invalid_structural_alias_boundary_input"):
        replace(shard, producer_port="unknown")
    broken = tuple(replace(w, boundary_input=EMPTY_SLOT) if w is shard else w for w in plan.structural_aliases)
    with pytest.raises(ModelingError, match="payload_bytes_deficit.*sp_shard"):
        replace(plan, structural_aliases=broken).verify_work_conservation()


@pytest.mark.tier0
@pytest.mark.parametrize(("sku", "owners", "peak"), [("Ascend910_9362", 2, 82944), (_A5, 64, 2048)])
def test_head_broadcast_partial_rotary_has_no_expanded_coefficient_tensor(sku: str, owners: int, peak: int) -> None:
    case = compose_clean_case("deepseek-v4-flash", sku, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "ep": 1, "stack_version": _NIGHTLY.value,
        "quant": "bf16", "graph_capture_mode": "full_decode_only", "concurrency": 2,
        "prompt_tokens": 512, "output_tokens": 16,
    })
    request = StepRequest("decode", 1, 528, 2, scope="model", admission_mode=_PROBE)
    spine, _, _, plan = compile_clean_step(case, request)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    (op,) = (k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l0.output_inverse_rotary")
    assert op.input_ports[0].logical_shape == (2, 1, 64, 512)
    assert op.output_ports[0].logical_shape == (2, 1, 64, 512)
    program = spine.lower_kernel(op, plan.hardware_env).source
    active = {owner for stage, _ in program.stage_runs() if stage.work.total_aiv_ops for owner in stage.placement[0].units}
    assert len(active) == owners
    assert program.memory_delta.ub_peak_bytes == peak
    # Cast in/out, interleave, two products, addition, and one sign flip per pair.
    assert program.total_work.total_aiv_ops == 2 * 64 * 64 * 13 // 2
    receipt = spine.evaluate(plan, request.scope)
    assert not any(v.source_id == op.occurrence_key[-1] for v in receipt.subgraph_conservation.value.violations)
