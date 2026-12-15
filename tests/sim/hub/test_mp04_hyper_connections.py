# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Catalog-backed Hyper-Connections launch and work conservation checks."""

import os
from dataclasses import replace
from importlib import import_module

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.abi_resolver import load_cann_abi_snapshot
from mindie_agent.sim.hub.evaluator import leaf_occurrence
from mindie_agent.sim.hub.graph_rewrite import text_gated_admitted
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.physical_plan import _kernel_work_budget, kernel_work_totals
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    WorkloadSpec,
)
from tests.profiler.live_npu_bench_support import require_live_npu
from tests.sim.hub._fixtures import compose_hub_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _plan(model, hardware, layers, *, quant, scope="model", phase="decode", tp=4, ep=4, dp=1, resource_fusion=True):
    case = compose_hub_case(model, hardware, options={
        "admission_mode": _PROBE, "layers": layers, "quant": quant, "tp": tp, "ep": ep, "dp": dp,
        "prompt_tokens": 128, "output_tokens": 4, "concurrency": dp,
    })
    spine = CanonicalOriginSpine(case, resource_fusion=resource_fusion)
    request = StepRequest(phase, 1 if phase == "decode" else 16, 128, (1,) * dp, scope=scope, admission_mode=_PROBE)
    invocation = spine.resolve_invocation(request)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    assert plan.verify_work_conservation().value.is_clean
    return plan


@pytest.mark.parametrize(("model", "hardware", "quant", "phase"), [
    ("deepseek-v4-flash-0731", _A5, "bf16", "decode"),
    ("deepseek-v4-flash-0731", _A5, "bf16", "prefill"),
    ("deepseek-v4-flash-0731", "Ascend910_9382", "w4a8_dynamic", "decode"),
])
def test_deepseek_head_collapse_preserves_residual_and_fp32_coefficients(model, hardware, quant, phase):
    plan = _plan(model, hardware, 1, quant=quant, phase=phase, tp=1, dp=2, ep=2)
    plan.validate_executable_abis()
    for _, kernels in plan.kernels_by_rank:
        (head,) = (kernel for kernel in kernels if kernel.occurrence_key[-1] == "hc_head_mix")
        assert head.abi_binding.implementation_id == "_hc_combine_final_kernel"
        residual, coefficients = head.input_ports
        assert residual.producer_op_id.endswith(".hc_post")
        assert (coefficients.producer_op_id, coefficients.dtype) == ("hc_head_sigmoid", "fp32")
        rows, streams = coefficients.logical_shape
        assert residual.dtype == "bf16"
        assert residual.logical_shape == (rows, streams * head.output_ports[0].logical_shape[-1])


def test_deepseek_v41_omits_learned_hc_head_collapse():
    plan = _plan("deepseek-v4.1-flash", "Ascend910_9382", 1, quant="w4a8_dynamic", phase="decode", tp=1, dp=2, ep=2)
    plan.validate_executable_abis()
    for _, kernels in plan.kernels_by_rank:
        assert not any(
            kernel.occurrence_key[-1] in {"hc_head_proj", "hc_head_sigmoid", "hc_head_mix"}
            for kernel in kernels
        )


def test_text_gated_norm_gamma_owns_a_persistent_buffer():
    plan = _plan("qwen3.8-flash-next", _A5, 1, quant="w8a8", tp=2, ep=2)
    plan.validate_executable_abis()
    buffers = {(buffer.rank, buffer.buffer_id): buffer for buffer in plan.persistent_buffers}
    for rank, kernels in plan.kernels_by_rank:
        gated = [kernel for kernel in kernels if kernel.abi_binding.aclnn_symbol == symbols.TextGatedResidual]
        assert len(gated) == 3
        for kernel in gated:
            (gamma,) = (port for port in kernel.input_ports if port.port_name == "gamma")
            assert gamma.producer_op_id == f"r{rank}:{kernel.occurrence_key[-1]}.gamma"
            assert gamma.producer_port_name == "weight"
            buffer = buffers[rank, gamma.producer_op_id]
            assert buffer.role == "norm_gamma"
            assert buffer.layout.dtype == gamma.dtype == "fp32"
            assert buffer.layout.logical_shape == gamma.logical_shape == (kernel.spec.text_gated.value.d_dim,)


@pytest.mark.parametrize("hardware", [_A3, _A5])
def test_deepseek_v41_hyper_connection_pairs(hardware):
    quant = "w4a8" if hardware == _A3 else "w8a8"
    plan = _plan("deepseek-v4.1-flash", hardware, 16, quant=quant, scope="body", tp=1, dp=2, ep=2)
    registry = DefaultLeafFamilyRegistry()
    for _, kernels in plan.kernels_by_rank:
        pre = {kernel.occurrence_key[-1]: kernel for kernel in kernels
               if kernel.abi_binding.aclnn_symbol == "_C_ascend.hc_pre"}
        post = [kernel for kernel in kernels if kernel.abi_binding.aclnn_symbol == "_C_ascend.hc_post"]
        assert len(pre) == len(post) == 32
        assert not {"hc_inv_rms", "hc_affine", "hc_sinkhorn"} & {
            kernel.abi_binding.implementation_id for kernel in kernels
        }
        consumed = set()
        for result in post:
            _, residual, coeff, comb = result.input_ports
            assert coeff.producer_op_id == comb.producer_op_id
            source = pre[coeff.producer_op_id]
            assert source.input_ports[0].producer_op_id == residual.producer_op_id
            assert coeff.dtype == comb.dtype == "fp32"
            rows, streams = coeff.logical_shape
            hidden = source.spec.hidden_size
            mixes = streams * (streams + 2)
            assert comb.logical_shape == (rows, streams, streams)
            assert (coeff.producer_port_name, comb.producer_port_name) == ("post", "comb")
            assert source.spec.mhc.value.hc_mult == streams
            assert kernel_work_totals(source)[0] == 2 * rows * streams * hidden * mixes
            expected_x_bytes = (
                2 * rows * streams * hidden
                if source.input_ports[0].producer_op_id
                else 2 * rows * hidden
            )
            assert source.input_ports[0].payload_bytes == expected_x_bytes
            assert sum(port.payload_bytes for port in source.input_ports[1:]) == 4 * (mixes * streams * hidden + mixes + 3)
            assert sum(port.payload_bytes for port in source.output_ports) == 2 * rows * hidden + 4 * rows * (streams + streams ** 2)
            assert _kernel_work_budget(result).work["vector_alu", result.spec.dtype] == rows * streams * hidden * (2 * streams + 1)
            consumed.add(source.occurrence_key[-1])
        assert consumed == pre.keys()
        bound = leaf_occurrence(post[0], registry)
        leaf = registry.lookup(bound).kernel.build_program(bound, plan.hardware_env)
        if hardware == _A3:
            assert leaf.stages[0].stage_id.startswith(("coefficients.", "aiv_grid_issue"))


def test_text_gated_residual_body_and_head_use_final_injection():
    plan = _plan("qwen3.8-flash-next", _A5, 48, quant="w8a8", tp=2, ep=2)
    for replica, kernels in plan.kernels_by_rank:
        gated = {kernel.occurrence_key[-1]: kernel for kernel in kernels
                 if kernel.abi_binding.aclnn_symbol == symbols.TextGatedResidual}
        combines = [kernel for kernel in kernels if kernel.abi_binding.implementation_id == "_hc_combine_final_kernel"]
        assert len(gated) == 97
        assert len(combines) == 96
        (head,) = (kernel for kernel in gated.values() if not kernel.spec.text_gated.value.has_gate)
        assert len(head.output_ports) == 1
        for combine in combines:
            residual, block, inject = combine.input_ports
            producer = gated[inject.producer_op_id]
            spec = producer.spec
            text = spec.text_gated.value
            assert residual.producer_op_id == producer.input_ports[0].producer_op_id
            assert inject.producer_port_name == "inject"
            assert inject.dtype == spec.dtype
            assert inject.logical_shape == (spec.tokens, text.hc_mult)
            assert block.logical_shape == (spec.tokens, spec.hidden_size)
            assert text.has_gate and text.has_gamma
            assert kernel_work_totals(producer)[0] == 2 * spec.tokens * text.d_dim * (2 * text.rank + text.hc_mult)
            assert kernel_work_totals(combine)[1] == 2 * spec.tokens * text.d_dim
        victim = next(kernel for kernel in gated.values() if kernel is not head)
        changed = replace(victim, spec=replace(victim.spec, tokens=0))
        mutated = replace(plan, kernels_by_rank=tuple(
            (rank, tuple(changed if kernel is victim else kernel for kernel in rank_kernels) if rank == replica else rank_kernels)
            for rank, rank_kernels in plan.kernels_by_rank
        ))
        with pytest.raises(ModelingError, match="post_lowering_work_conservation_violation:semantic_work_deficit"):
            mutated.verify_work_conservation()


def test_a3_text_gated_admitted_and_fuses_hc_with_split_fallback():
    snapshot = load_cann_abi_snapshot("A3", installed_providers=("cann_ops_transformer",))
    assert text_gated_admitted(snapshot)
    disabled = replace(
        snapshot,
        available_symbols=snapshot.available_symbols - {symbols.TextGatedResidual},
        entries=tuple(row for row in snapshot.entries if row.symbol_or_kernel != symbols.TextGatedResidual),
    )
    assert not text_gated_admitted(disabled)
    plan = _plan("qwen3.8-flash-next", _A3, 1, quant="w8a8", tp=2, ep=2)
    for _, kernels in plan.kernels_by_rank:
        launches = {kernel.abi_binding.implementation_id for kernel in kernels}
        assert symbols.TextGatedResidual in launches
        assert "_hc_combine_final_kernel" in launches
        assert "_hc_combine_norm_kernel" not in launches
        assert "_hc_gate_mix_kernel" not in launches


@pytest.mark.parametrize("pin", [StackReleasePin.ASCEND_NIGHTLY, StackReleasePin.ASCEND_QWEN4_PREVIEW])
def test_p253_mso_superkernel_markers_preserve_hc_text_gated_fusion(pin: StackReleasePin) -> None:
    spec = SimulationSpec(
        model="qwen3.8-flash-next",
        hardware=HardwareTarget(sku=_A5, num_devices=8),
        parallel=ParallelSpec(dp=4, tp=2, ep=8, pp=1, sp=True, shared_expert_dp=True),
        env=RuntimeEnv(stack_pin=pin.value),
        opt=OptimizationSpec(
            quant="w4a8_mxfp",
            graph_capture="full_decode_only",
            multistream_shared_expert=True,
            flashcomm1=True,
            fused_mc2=0,
        ),
        workload=WorkloadSpec(prompt_tokens=512, output_tokens=8, concurrency=16),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    compiled = compile_logical_step(
        resolve_step(resolve_scenario(spec, enforce_production_admission=False), DecodeRequest(bs=4, ctx=512)),
    )
    plan = compiled.physical_plan
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        launches = {kernel.abi_binding.implementation_id for kernel in kernels}
        aclnn_syms = {kernel.abi_binding.aclnn_symbol for kernel in kernels}
        assert symbols.TextGatedResidual in launches
        assert "_hc_combine_final_kernel" in launches
        assert "_hc_gate_mix_kernel" not in launches
        markers = {"sk_scope_kernel_begin_dav_3510", "sk_placeholder_kernel_dav_3510", "sk_scope_kernel_end_dav_3510"}
        assert aclnn_syms & markers == (markers if pin == StackReleasePin.ASCEND_NIGHTLY else set())


@pytest.mark.parametrize("hardware", [_A3, _A5])
def test_split_hc_combine_dispatch_and_logit_slice(hardware):
    plan = _plan("qwen3.8-flash-next", hardware, 1, quant="w8a8", tp=2, ep=2, resource_fusion=False)
    for _, kernels in plan.kernels_by_rank:
        combines = [kernel for kernel in kernels if kernel.abi_binding.implementation_id == "_hc_combine_kernel"]
        assert len(combines) == 2
        for combine in combines:
            residual, block, logits = combine.input_ports
            assert residual.port_name == "residual" and block.port_name == "block_output"
            assert logits.port_name == "injection" and logits.producer_op_id.endswith(".hc_down_inject")
            assert logits.logical_shape == (combine.spec.tokens, combine.spec.mhc.value.hc_mult)


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_hc_pre_post_fp32_coefficients():
    torch, _ = require_live_npu()
    assert import_module("vllm_ascend.utils").enable_custom_op()
    device = torch.device("npu", torch.npu.current_device())
    rows, channels, width = 2, 4, 256
    mixed_channels = channels * (channels + 2)
    residual = torch.arange(rows * channels * width, device=device, dtype=torch.float32)
    residual = (residual.remainder(17) / 16).reshape(1, rows, channels, width).bfloat16()
    weights = torch.zeros((mixed_channels, channels * width), device=device, dtype=torch.float32)
    scale = torch.ones(3, device=device, dtype=torch.float32)
    base = torch.linspace(-0.5, 0.5, mixed_channels, device=device, dtype=torch.float32)
    ops = torch.ops._C_ascend
    legacy = hasattr(ops, "hc_pre")
    pre = ops.hc_pre if legacy else ops.npu_hc_pre_v2
    post = ops.hc_post if legacy else ops.npu_hc_post
    mixed, post_coeff, comb = pre(residual, weights, scale, base, hc_mult=channels,
                                  hc_sinkhorn_iters=4, norm_eps=1e-6, hc_eps=1e-6)
    assert mixed.shape == (1, rows, width)
    assert post_coeff.shape == (1, rows, channels)
    assert comb.shape == (1, rows, channels, channels)
    assert post_coeff.dtype == comb.dtype == torch.float32
    actual = post(mixed, residual, post_coeff, comb).cpu()
    expected = (comb.cpu().transpose(-2, -1) @ residual.cpu().float()
                + post_coeff.cpu().unsqueeze(-1) * mixed.cpu().float().unsqueeze(-2))
    torch.testing.assert_close(actual.reshape_as(expected), expected.bfloat16(), atol=0.015625, rtol=0.01)


def test_hc_query_ports_deleted_and_logical_ssa_rewrites_conserve_contracts() -> None:
    from mindie_agent.sim.hub import graph_rewrite
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.graph_rewriter import build_def_use_index
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec

    assert not hasattr(graph_rewrite, "hc_query_ports")

    case = compose_hub_case("deepseek-v4.1-flash", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "quant": "w4a8", "tp": 1, "ep": 2, "dp": 2,
        "prompt_tokens": 128, "output_tokens": 4, "concurrency": 2,
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", 1, 128, (1, 1), scope="body", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(invocation.program, invocation)
    nodes = invocation.logical_graph.nodes_by_rank[0][1]
    rewritten = graph_rewrite.rewrite_hyper_connections_logical(
        nodes, {0: 4}, text_gated=False, combine_norm=False,
    )
    roles = {n.execution.pointwise.hc_role.text_or("") for n in rewritten}
    assert {"pre_fused", "post_fused"} <= roles
    assert not ({"inv_rms", "affine", "sinkhorn"} & roles)
    live_ids = {n.op_id for n in rewritten}
    def_use = build_def_use_index(rewritten)
    for node in rewritten:
        for _, prod, _ in node.input_producers:
            assert prod in live_ids
    assert any(consumers for consumers in def_use.values())

    edges = {n.op_id: (n.data_deps, n.control_deps) for n in rewritten}
    exec_edges = graph_rewrite.executable_edges_logical(rewritten, edges, frozenset(), {})
    assert exec_edges

    # Verify apply_release_track_isolation_logical inserts TensorMove on large A3 P253 AllReduce.
    src_node = LogicalOpNode(
        op_id="s0.l0.o_proj", semantic_kind="gemm", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (128, 2048), DTypeCode.BF16, 524_288),),
        data_deps=(), control_deps=(), quant_role="gemm",
    )
    ar_node = LogicalOpNode(
        op_id="s0.l0.tp_ar", semantic_kind="tp_allreduce", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (128, 2048), DTypeCode.BF16, 524_288),),
        logical_outputs=(TensorSpec("output", (128, 2048), DTypeCode.BF16, 524_288),),
        data_deps=("s0.l0.o_proj",), control_deps=(), quant_role="tp_allreduce",
        input_producers=((0, "s0.l0.o_proj", "output"),),
    )
    isolated = graph_rewrite.apply_release_track_isolation_logical(
        (src_node, ar_node), soc_arch="A3", feature_plan=plan.feature_plan.value,
        stack_revision=StackReleasePin.ASCEND_NIGHTLY.value,
    )
    iso_by_id = {n.op_id: n for n in isolated}
    assert "s0.l0.tp_ar.nightly_tensor_move" in iso_by_id
    assert iso_by_id["s0.l0.tp_ar"].data_deps == ("s0.l0.tp_ar.nightly_tensor_move",)
    assert iso_by_id["s0.l0.tp_ar"].input_producers == ((0, "s0.l0.tp_ar.nightly_tensor_move", "out"),)
