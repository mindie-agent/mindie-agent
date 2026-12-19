# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Kimi checkpoint, cache placement and executed device ABI regressions."""

import os

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.paired_sfa import paired_sfa_group_descriptors
from mindie_agent.sim.catalog.parameter_obligations import native_layer_id
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.abi.types import release_for
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, resolve_abi_registry
from mindie_agent.sim.hub.evaluator import _typed_engine, leaf_occurrence
from mindie_agent.sim.hub.lowering.compile import compile_rank
from mindie_agent.sim.hub.lowering.ssa_ops import _paired_mla_cache_layouts
from mindie_agent.sim.hub.lowering.values import prepare_rank_inputs
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics, VectorSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec.requests import DecodeRequest
from tests.profiler.live_npu_bench_support import require_live_npu
from tests.sim.prediction._helpers import (
    build_pred_spec,
    compile_pred_step,
    compose_pred_case,
    resolve_pred_environment,
    resolve_pred_invocation,
)

_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_SWA = "Inferact/Kimi-K3.1-Pro-DSpark"
_MLA_DRAFT = "Inferact/Kimi-K3.1-Pro-DSpark-preview"
_WINDOW = 2048
_QUANT = "w4a8_mxfp"
pytestmark = pytest.mark.tier0


def _case(model="kimi-k3.1", **options):
    return compose_pred_case(model, _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 4, "ep": 4,
        "enable_force_eplb": False, "quant": _QUANT,
        "graph_capture_mode": "none", "prompt_tokens": 4096, "output_tokens": 8,
        **options,
    })


def _draft_case(checkpoint, **options):
    built = _case(
        spec_method="dspark", draft_model=checkpoint,
        mtp_proposal_tokens=6, mtp_acceptance_length=3, **options,
    )
    assert built.model.auxiliary.value.dspark.value.checkpoint_repo == checkpoint
    return built


def _compile(case, context=4096):
    req = StepRequest("decode", 1, context, 1, scope="model", admission_mode=_PROBE)
    spine, _, _, plan = compile_pred_step(case, req)
    invocation = resolve_pred_invocation(case, req)
    return spine, invocation, plan, plan.kernels_by_rank[0][1]


def _compile_subset(spine, invocation, ops):
    environment = invocation.environment
    bound = invocation.base.case
    graph = invocation.logical_graph
    items = tuple(ops)
    return tuple(compile_rank(
        0, graph.nodes_by_rank[0][1], environment.hardware, environment.stack_policy,
        environment.abi_snapshot, DefaultAbiCapabilityResolver(leaf_registry=spine.leaf_registry), graph,
        Topology(bound.machine, bound.runtime.parallel), Slot.of(environment.feature_plan), bound.model, bound.runtime,
        invocation.request_views[0], prepared=prepare_rank_inputs(0, items), prepared_replica=0,
    ))


def test_ngp19_nightly_paired_sfa_rejects_non_c8_dcp():
    # NGP#19 is a shipping gate. The probe tier permits structural exploration.
    spec, _ = build_pred_spec(
        "kimi-k3.1", _A5, admission_mode=SimulationAdmissionMode.CERTIFIED_SHIPPING,
        tp=4, ep=4, dcp=2, quant=_QUANT, kv_cache_dtype="bf16",
        stack_version=StackReleasePin.ASCEND_NIGHTLY.value,
    )
    with pytest.raises(ModelingError, match=r"^NGP#19:paired_sfa_dcp_requires_native_c8_or_fp8_kv:bf16:dcp=2$"):
        resolve_scenario(spec, enforce_production_admission=True)


def test_swa_draft_rejects_shared_full_attention_cache():
    case = _draft_case(_SWA, layers=13, dcp=1, kv_cache_dtype="fp8_e4m3")
    with pytest.raises(ModelingError, match="paired_sfa_draft_swa_requires_separate_unsharded_cache"):
        paired_sfa_group_descriptors(case, dict.fromkeys(range(13), 0), 7)
    with pytest.raises(ModelingError, match="paired_sfa_draft_swa_requires_separate_unsharded_cache"):
        resolve_pred_environment(case, StepRequest("decode", context=4096, admission_mode=_PROBE))


def test_swa_draft_dcp4_separate_admission_and_native_fia():
    spec, _ = build_pred_spec(
        "kimi-k3.1", _A5, admission_mode=_PROBE, layers=13, tp=4, ep=4, dcp=4,
        enable_force_eplb=False, quant=_QUANT, graph_capture_mode="none",
        prompt_tokens=4096, output_tokens=8, max_model_len=131072, kv_cache_dtype="fp8_e4m3",
        spec_method="dspark", draft_model=_SWA, mtp_proposal_tokens=6, mtp_acceptance_length=3,
    )
    scenario = resolve_scenario(spec)
    case = resolve_deployment(scenario).as_case()
    draft = case.model.auxiliary.value.dspark.value
    assert draft.checkpoint_repo == _SWA
    assert (draft.num_heads, draft.num_kv_heads, draft.head_dim, draft.sliding_window) == (96, 16, 64, _WINDOW)
    assert (draft.block_size, draft.markov_rank, draft.causal, draft.sample_from_anchor.value) == (7, 512, True, True)
    assert draft.aux_hidden_state_layer_ids == (9, 10, 11, 12, 13)
    assert draft.dcp_sharded is False
    target, drafter = paired_sfa_group_descriptors(case, dict.fromkeys(range(13), 0), 7)
    assert target.tokens_per_page == 4 * drafter.tokens_per_page
    assert drafter.auxiliary and drafter.overlay_region == "draft_dedicated"
    assert drafter.draft_cp == 1 and drafter.resident_tokens.value == _WINDOW
    contracts = []
    for context in (4096, 32768, 131072):
        compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=context)))
        plan = compiled.physical_plan
        plan.validate_executable_abis()
        assert plan.verify_work_conservation().value.is_clean
        feature_plan = compiled.environment.feature_plan
        assert not feature_plan.speculative.recover_ssm_enabled
        assert not any(feature.feature_id == "kda_recoverssm_shipping" for feature in feature_plan.rejected_features)
        calls = [
            k for k in plan.kernels_by_rank[0][1]
            if k.occurrence_key[-1].startswith("draft0.") and k.spec.kind == "attention"
        ]
        assert len(calls) == draft.layers
        assert all(call.abi_binding.device_kernel_expansion == ("FusedInferAttentionScore",) for call in calls)
        assert all(call.spec.kind == "attention" and call.spec.window_size == _WINDOW for call in calls)
        contracts.append(tuple((call.spec.sequences, call.spec) for call in calls if call.spec.kind == "attention"))
    assert contracts[0] == contracts[1] == contracts[2]
    with pytest.raises(ModelingError, match="MX-10:recover_ssm_method_or_topology"):
        resolve_scenario(spec.with_speculation(recover_ssm=True))


def test_dcp2_c8_recurrent_scan_publishes_value_geometry():
    case = _draft_case(_SWA, layers=4, dcp=2, kv_cache_dtype="int8")
    spine, invocation, _, _ = _compile(case, context=4096)
    ops = spine.expand_source_calls_logical(dict(invocation.logical_graph.nodes_by_rank)[0])
    first_scan = next(index for index, op in enumerate(ops) if op.op_id == "s0.l0.recurrent_scan0")
    kernels = _compile_subset(spine, invocation, ops[:first_scan + 1])
    scan, = (kernel for kernel in kernels if kernel.occurrence_key[-1] == "s0.l0.recurrent_scan0")
    params = scan.spec.kda.value
    output, = scan.output_ports
    assert scan.abi_binding.implementation_id == "kda_recurrent_raw_beta"
    assert scan.abi_binding.device_kernel_expansion == ("RecurrentKda",)
    assert output.dtype == "bf16" and output.logical_shape == (sum(scan.spec.lengths), params.heads, params.dv)


@pytest.mark.case_timeout(45)
def test_mc05_flashcomm1_preview_prolog_conserves_work():
    case = _draft_case(_MLA_DRAFT, tp=4, ep=4, sp=True, enable_flashcomm1=True, layers=13, kv_cache_dtype="bf16")
    _, _, plan, kernels = _compile(case)
    assert plan.verify_work_conservation().value.is_clean
    prolog, = (kernel for kernel in kernels if kernel.occurrence_key[-1] == "draft0.context_kv0.mla_prolog_v3")
    assert prolog.abi_binding.device_kernel_expansion == ("MlaPrologV3",)
    assert prolog.spec.kind == "attention"
    assert prolog.spec.num_q_heads == 32
    norm, = (kernel for kernel in kernels if kernel.occurrence_key[-1] == "draft0.s0.l0.norm1")
    assert norm.abi_binding.device_kernel_expansion == ("RmsNorm",)
    assert norm.output_ports[0].dtype == "bf16"


@pytest.mark.parametrize("gate_tp_key", ["g_proj_tp", "gproj_tensor_parallel_size"])
def test_native_gate_output_and_dense_tp_widths_stay_independent(gate_tp_key):
    case = _case(
        role="pd_decode", tp=1, dp=8, ep=8, graph_capture_mode="decode_only_graph_capture",
        max_num_seqs=8, max_num_batched_tokens=8,
        scoped_tp_config={gate_tp_key: 2, "oproj_tp": 4, "mlp_tp": 8},
    )
    assert case.runtime.parallel.linear_sharding.to_dict() == {
        "attention_input": 2, "attention_output": 4, "dense_mlp": 8,
    }


@pytest.mark.parametrize("model", ["kimi-k3", "kimi-k3.1"])
def test_kimi_mx_checkpoint_declares_probed_grouped_situ_contract(model):
    case = _case(model)
    _, env, graph, plan = compile_pred_step(case, StepRequest("decode", context=4096, admission_mode=_PROBE))
    registry = resolve_abi_registry()
    row, = registry.lookup("GroupedMatmulSituQuant", "A5")
    version = release_for(env.abi_snapshot)
    assert row.available_on_device and row.upstream_track == "merged" and row.supports_cann_version(version)
    # The A5 manifest has a supported version range without an exact CANN
    # verification pin for this caller. Never elevate range evidence to verified.
    basis = "verified_shipping" if version in row.verified_cann_versions else "range_inferred_shipping"
    kernels = {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}
    groups = [
        op for op in graph.nodes_by_rank[0][1]
        if op.semantic_kind == "grouped_gemm" and op.execution.fusion.member_recipes == ("grouped_gemm", "situ", "quantize")
    ]
    assert groups
    for gate in groups:
        binding = kernels[gate.op_id].abi_binding
        assert binding.aclnn_symbol == "_C_ascend.grouped_matmul_situ_quant_weight_nz"
        assert binding.abi_id == row.abi_id and binding.aclnn_symbol == row.symbol_or_kernel
        assert binding.abi_verification_basis == basis == row.verification_basis(version).value
        assert binding.upstream_source_ref == f"{row.source_ref.repository}@{row.source_ref.revision}:{row.source_ref.relative_path}"
        assert binding.device_kernel_expansion == ("GroupedMatmulSituQuant",)
        situ = gate.semantics.value
        assert isinstance(situ, VectorSemantics) and situ.situ.present
        assert (situ.situ.value.beta, situ.situ.value.linear_beta.value) == (4, 25)
        mx = gate.execution.matrix.value.mx_quant.value
        assert mx.epilogue_activation == "situ" and mx.activation_scale_group_size == 32
        assert mx.epilogue_scale_plane == "e8m0_block1x32"
        # The SSA term names (mx_payload, mx_scales) differ from the caller
        # port names. Check both bindings through to the actual two device outputs.
        payload, scales = (output for _, output in situ.outputs)
        assert (payload.port_name, scales.port_name) == ("payload", "activation_scales")
        assert (payload.dtype, scales.dtype) == ("fp8_e4m3", "fp8_e8m0")
        rows, cols = payload.logical_shape
        assert scales.logical_shape == (rows, cols // (2 * mx.activation_scale_group_size), 2)
        assert scales.payload_bytes == rows * cols // mx.activation_scale_group_size
        for sem, declared, physical in zip(
            (payload, scales), gate.ports.tensor_outputs, kernels[gate.op_id].output_ports, strict=True,
        ):
            assert sem.port_name == declared.port.value == physical.port_name
            assert sem.logical_shape == declared.shape.value == physical.logical_shape
            assert sem.dtype == declared.dtype.value == physical.dtype
    for abi, kernel in (
        ("GroupedMatmulSituQuant", "GroupedMatmulSituQuant"),
        ("SituMxQuant", "SituMxQuant"),
        ("aclnnRmsNormDynamicMxQuant", "RmsNormDynamicMxQuant"),
    ):
        assert any(row.device_kernel_expansion == (kernel,) for row in registry.lookup(abi, "A5"))


@pytest.mark.parametrize(("model", "scaled_qkv"), [("kimi-k3.1", False), ("kimi-k3.1-pro-w4a8-mxfp", True)])
def test_kimi_tp8_split_kda_projections_bind_checkpoint_weights(model, scaled_qkv):
    case = _case(model, tp=8, ep=8, quant=None)
    invocation = resolve_pred_invocation(
        case, StepRequest("decode", 1, 4096, 1, scope="model", admission_mode=_PROBE),
    )
    nodes = invocation.logical_graph.nodes_by_rank[0][1]
    native_layer = native_layer_id(case.model.layer_plans[0])
    bindings = {
        (source.binding.consumer_role, source.binding.consumer_port.value): source.binding.source_id.value
        for node in nodes if node.layer_idx == 0 for source in node.source_bindings
    }
    qkv = ("kda_q", "kda_k", "kda_v")
    # K3.1's routed-only MXFP4 leaves KDA unquantized. The W4A8 MX
    # checkpoint scales Q/K/V while the B/F/G projections remain BF16.
    for role in (*qkv, "kda_b", "kda_f_a", "kda_f_b", "kda_g"):
        assert bindings[role, "weight"] == f"model.layers.{native_layer}.{role}.weight"
        if scaled_qkv and role in qkv:
            assert bindings[role, "weight_scale"] == f"model.layers.{native_layer}.{role}.weight_scale"
        else:
            assert (role, "weight_scale") not in bindings


def test_k31_a5_vector_calls_lower_and_replay_with_typed_terms():
    case = _case()
    spine, _, plan, kernels = _compile(case)
    hw = plan.hardware_env
    assert plan.verify_work_conservation().value.is_clean
    symbols = {"GroupedMatmulSituQuant", "SituMxQuant", "AttnResFwd", "RmsNormDynamicMxQuant"}
    for symbol in sorted(symbols):
        op = next(kernel for kernel in kernels if kernel.abi_binding.device_kernel_expansion == (symbol,))
        program = op.semantics.value
        assert isinstance(program, (VectorSemantics, NormPointwiseSemantics))
        physical = leaf_occurrence(op, spine.leaf_registry)
        leaf = spine.leaf_registry.lookup(physical).kernel.build_program(physical, hw)
        engine = _typed_engine(hw, (physical,))
        done = lower_leaf_program(leaf, hw).start(engine, symbol, engine.submit("ready"))
        engine.advance()
        assert done.time is not None
        assert 0 < leaf.lineage.theoretical_bound.l_star_us <= done.time * 1000
        assert leaf.memory_delta.ub_peak_bytes <= hw.microarch.value.ub_bytes
        if "Situ" in symbol:
            assert isinstance(program, VectorSemantics)
            assert program.situ.present and program.situ.value.linear_beta.value == 25.0
            assert {term.operation for term in program.terms} >= {"tanh", "sigmoid", "mx_scale", "max", "convert"}
            assert [port.dtype for _, port in program.outputs] == ["fp8_e4m3", "fp8_e8m0"]
        if symbol == "GroupedMatmulSituQuant":
            assert leaf.total_work.total_aic_flops > 0 and leaf.total_work.fixpipe_bytes > 0
            assert any(stage.stage_id == "gate_tanh" for stage, _ in leaf.stage_runs())
            assert leaf.floor.minimum_ms == dict(hw.microarch.value.invocation_floors_ms)["cube"]
        if symbol == "AttnResFwd":
            assert isinstance(program, VectorSemantics)
            assert {"reduce", "cast", "unary"} <= {term.kind for term in program.terms}
        if symbol == "RmsNormDynamicMxQuant":
            if isinstance(program, NormPointwiseSemantics):
                assert program.op_kind == "rmsnorm"
            else:
                assert any(term.operation == "rsqrt" for term in program.terms)
    down = next(kernel for kernel in kernels if kernel.occurrence_key[-1].endswith(".expert_down"))
    assert "GroupedMatmul" in down.abi_binding.device_kernel_expansion


@pytest.mark.live_npu
def test_live_k31_situ_separate_slice_casts_match_fp32_reference():
    torch, _ = require_live_npu()
    width = 16896
    sample = torch.linspace(-32, 32, steps=4 * width, dtype=torch.float32).reshape(2, 2 * width).to(torch.bfloat16)

    def situ(payload):
        gate, up = payload.chunk(2, dim=-1)
        gate = gate.float()
        up = up.float()
        return (4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * (25 * torch.tanh(up / 25))).to(payload.dtype)

    expected = situ(sample)
    actual = situ(sample.to("npu")).cpu()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(("dtype", "width"), [("bf16", 576), ("int8", 656), ("fp8_e4m3", 656)])
def test_paired_mla_pool_layout_uses_the_resolved_manager_blocks(dtype, width):
    case = _case(kv_cache_dtype=dtype)
    environment = resolve_pred_environment(
        case, StepRequest("decode", context=4096, admission_mode=_PROBE),
    )
    abi = next(abi for abi in environment.cache_state_abis if abi.component_role == "mla_latent")
    backing, key, rope = _paired_mla_cache_layouts(abi)
    assert backing.shape == (abi.physical_key_view_pages(abi.kv_pool_num_blocks.value),
                             abi.effective_kernel_block_size, 1, width)
    assert backing.payload_bytes == abi.kv_pool_num_blocks.value * abi.manager_page_bytes()
    if dtype == "bf16":
        assert key.alloc_id == rope.value.alloc_id == backing.alloc_id
        assert key.shape[-1] == 512 and rope.value.shape[-1] == 64
        assert not key.dense and not rope.value.dense
        assert rope.value.offset_bits - key.offset_bits == abi.effective_kernel_block_size * 512 * 16
    else:
        assert backing == key and not rope.present
        payload, rotary, scales = abi.planes
        assert payload.layout == "packed_row" and payload.dtype == dtype
        assert [p.plane_kind for p in abi.planes] == ["payload", "suffix", "scale"]
        assert [p.exact_bytes() for p in abi.planes] == [512, 64 * 2, (512 // 128) * 4]
        assert rotary.dtype == "bf16" and scales.dtype == "fp32"
        assert [p.offset_in_page for p in abi.planes] == [0, 512, 512 + 64 * 2]
        assert all(p.page_pitch == width for p in abi.planes)
        assert abi.manager_page_bytes() == width * abi.kv_block_size


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_swa_fia_ignores_pre_window_values():
    torch, torch_npu = require_live_npu()
    query = torch.zeros((1, 96, 1, 64), device="npu", dtype=torch.bfloat16)
    key = torch.zeros((1, 16, 2 * _WINDOW, 64), device="npu", dtype=torch.bfloat16)
    value = torch.ones_like(key)
    value[:, :, :_WINDOW // 2, :] = 64
    out, _ = torch_npu.npu_fused_infer_attention_score(
        query, key, value, num_heads=96, num_key_value_heads=16,
        input_layout="BNSD", scale=0.125, pre_tokens=_WINDOW - 1, next_tokens=0,
        sparse_mode=4, atten_mask=torch.ones((_WINDOW, _WINDOW), dtype=torch.bool, device="npu").triu(1),
    )
    torch.testing.assert_close(out, torch.ones_like(out))
