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

import math
import os
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.ops import _vector_logical
from mindie_agent.sim.catalog.paired_sfa import paired_sfa_group_descriptors
from mindie_agent.sim.catalog.parameter_obligations import native_layer_id
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, resolve_abi_registry
from mindie_agent.sim.hub.evaluator import _typed_engine, leaf_occurrence
from mindie_agent.sim.hub.lowering import _compile_rank, _rank_inputs
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.affine_legalize import (
    AliasZeroCopyWitness,
    AuthorizedBitRegion,
    BitAffineLayout,
    ConsumerPortContract,
    legalize_affine_edge,
)
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.context_parallel_attention import (
    sparse_attention_affine_port,
)
from mindie_agent.sim.prediction.frontend.features import FeatureConfig
from mindie_agent.sim.prediction.frontend.mla_cache_builders import _paired_mla_cache_layouts
from mindie_agent.sim.prediction.frontend.moe_caller_plan import configure_moe_caller
from mindie_agent.sim.prediction.fusion_regions import resolve_subgraph_groups_logical
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.tensors import TensorLayout
from mindie_agent.sim.stacks.vllm_ascend.adapter import VllmAscendStackAdapter
from mindie_agent.sim.stacks.vllm_ascend.speculative import attach_default_speculative_companion
from tests.profiler.live_npu_bench_support import require_live_npu

_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_SWA = "Inferact/Kimi-K3.1-Pro-DSpark"
_MLA_DRAFT = "Inferact/Kimi-K3.1-Pro-DSpark-preview"
_WINDOW = 2048
_QUANT = "w4a8_mxfp"
pytestmark = pytest.mark.tier0


def _case(model="kimi-k3.1", **options):
    return compose_case(model, _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 4, "ep": 4,
        "enable_force_eplb": False, "quant": _QUANT,
        "graph_capture_mode": "none", "prompt_tokens": 4096, "output_tokens": 8,
        **options,
    })


def _draft_case(checkpoint, **options):
    target = _case(layers=options.get("layers", 4)).model
    model = attach_default_speculative_companion(
        target, "dspark", hw_family="a5", tp=4, proposals=6, draft_model=Slot.of(checkpoint),
    )
    return _case(
        model.to_dict(), spec_method="dspark", mtp_proposal_tokens=6, mtp_acceptance_length=3, **options,
    )


def _compile(case, context=4096):
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(
        StepRequest("decode", 1, context, 1, scope="model", admission_mode=_PROBE),
    )
    plan = spine.compile_physical_plan(invocation.program, invocation)
    return invocation, plan, plan.kernels_by_rank[0][1]


def _compile_subset(spine, invocation, ops):
    environment = invocation.environment
    bound = invocation.base.case
    graph = invocation.logical_graph
    items = tuple(ops)
    return tuple(_compile_rank(
        0, graph.nodes_by_rank[0][1], environment.hardware, environment.stack_policy,
        environment.abi_snapshot, DefaultAbiCapabilityResolver(leaf_registry=spine.leaf_registry), graph,
        Topology(bound.machine, bound.runtime.parallel), Slot.of(environment.feature_plan), bound,
        invocation.logical_graphs.request_views[0], prepared=_rank_inputs(0, items), prepared_replica=0,
    ))


def test_ngp19_nightly_paired_sfa_rejects_non_c8_dcp():
    case = _case(layers=13)
    with pytest.raises(ModelingError, match=r"NGP#19:paired_sfa_dcp_requires_native_c8_or_fp8_kv"):
        VllmAscendStackAdapter().resolve_options(
            case.model, case.machine, ParallelSpec(tp=4, ep=4, dcp=Slot.of(2)),
            role="colocated", track="shipping", field_origins={},
            requested_options={"stack_version": StackReleasePin.ASCEND_NIGHTLY.value, "kv_cache_dtype": "bf16"},
        )


def test_swa_draft_rejects_shared_full_attention_cache():
    case = _draft_case(_SWA, layers=13, dcp=1, kv_cache_dtype="fp8_e4m3")
    with pytest.raises(ModelingError, match="paired_sfa_draft_swa_requires_separate_unsharded_cache"):
        paired_sfa_group_descriptors(case, dict.fromkeys(range(13), 0), 7)
    with pytest.raises(ModelingError, match="paired_sfa_draft_swa_requires_separate_unsharded_cache"):
        CanonicalOriginSpine(case).resolve_environment(StepRequest("decode", context=4096, admission_mode=_PROBE))


def test_swa_draft_dcp4_separate_admission_and_native_fia():
    case = _draft_case(_SWA, layers=13, dcp=4, kv_cache_dtype="fp8_e4m3", max_model_len=131072)
    draft = case.model.auxiliary.value.dspark.value
    assert (draft.num_heads, draft.num_kv_heads, draft.head_dim, draft.sliding_window) == (96, 16, 64, _WINDOW)
    assert (draft.block_size, draft.markov_rank, draft.causal, draft.sample_from_anchor.value) == (7, 512, True, True)
    assert draft.aux_hidden_state_layer_ids == (9, 10, 11, 12, 13)
    assert draft.dcp_sharded is False
    target, drafter = paired_sfa_group_descriptors(case, dict.fromkeys(range(13), 0), 7)
    assert target.tokens_per_page == 4 * drafter.tokens_per_page
    assert drafter.auxiliary and drafter.overlay_region == "draft_dedicated"
    assert drafter.draft_cp == 1 and drafter.resident_tokens.value == _WINDOW
    contracts = []
    spine = CanonicalOriginSpine(case)
    for context in (4096, 32768, 131072):
        invocation = spine.resolve_invocation(
            StepRequest("decode", context=context, scope="model", admission_mode=_PROBE),
        )
        environment = invocation.environment
        feature_plan = environment.feature_plan
        assert not feature_plan.speculative.recover_ssm_enabled
        assert not any(feature.feature_id == "kda_recoverssm_shipping" for feature in feature_plan.rejected_features)
        ops = spine.expand_source_calls_logical(invocation.logical_graphs[0])
        kernels = _compile_subset(spine, invocation, (op for op in ops if op.op_id.startswith("draft0.")))
        calls = [kernel for kernel in kernels if kernel.spec.kind == "attention"]
        assert len(calls) == draft.layers
        assert all(call.abi_binding.device_kernel_expansion == ("FusedInferAttentionScore",) for call in calls)
        assert all(call.spec.window_size == _WINDOW for call in calls)
        contracts.append(tuple((call.spec.sequences, call.spec) for call in calls))
    assert contracts[0] == contracts[1] == contracts[2]
    replay = CanonicalOriginSpine(replace(case, runtime=replace(case.runtime, recover_ssm=True)))
    with pytest.raises(ModelingError, match="kda_recoverssm_shipping:MX-10"):
        replay.resolve_environment(StepRequest("decode", context=4096, scope="model", admission_mode=_PROBE))


def test_dcp2_c8_recurrent_scan_publishes_value_geometry():
    case = _draft_case(_SWA, layers=4, dcp=2, kv_cache_dtype="int8")
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", context=4096, scope="model", admission_mode=_PROBE))
    ops = spine.expand_source_calls_logical(invocation.logical_graphs[0])
    first_scan = next(index for index, op in enumerate(ops) if op.op_id == "s0.l0.recurrent_scan0")
    kernels = _compile_subset(spine, invocation, ops[:first_scan + 1])
    scan, = (kernel for kernel in kernels if kernel.occurrence_key[-1] == "s0.l0.recurrent_scan0")
    params = scan.spec.kda.value
    output, = scan.output_ports
    assert scan.abi_binding.implementation_id == "kda_recurrent_raw_beta"
    assert scan.abi_binding.device_kernel_expansion == ("RecurrentKda",)
    assert output.dtype == "bf16" and output.logical_shape == (sum(scan.spec.lengths), params.heads, params.dv)


def test_mc05_flashcomm1_preview_prolog_conserves_work():
    case = _draft_case(_MLA_DRAFT, tp=4, ep=4, sp=True, enable_flashcomm1=True, layers=13, kv_cache_dtype="bf16")
    _, plan, kernels = _compile(case)
    assert plan.verify_work_conservation().value.is_clean
    prolog, = (kernel for kernel in kernels if kernel.occurrence_key[-1] == "draft0.context_kv0.mla_prolog_v3")
    assert prolog.abi_binding.device_kernel_expansion == ("MlaPrologV3",)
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
    with pytest.raises(ModelingError, match=r"ascend_config_rejected:.*:AssertionError:.*require graph mode"):
        _case(
            role="pd_decode", tp=1, dp=8, ep=8, graph_capture_mode="none",
            max_num_seqs=8, max_num_batched_tokens=8, scoped_tp_config={gate_tp_key: 2},
        )


@pytest.mark.parametrize("model", ["kimi-k3", "kimi-k3.1"])
def test_kimi_mx_checkpoint_declares_probed_grouped_situ_contract(model):
    case = _case(model)
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", context=4096, admission_mode=_PROBE))
    groups = [
        (group, members)
        for group, _anchor, members in resolve_subgraph_groups_logical(invocation.logical_graph.nodes_by_rank[0][1])
        if group.role.value_or("") == "grouped_gate_up_situ_quant"
    ]
    assert groups and all(
        group.selection.present
        and group.selection.value.reason == "probed_abi_shipping:a5_csrc_grouped_matmul_situ_quant"
        for group, _ in groups
    )
    for _, members in groups:
        gate = next(member for member in members if member.semantic_kind == "grouped_gemm")
        situ = next(member.semantics.value for member in members if member.semantic_kind == "situ")
        assert isinstance(situ, VectorSemantics) and situ.situ.present
        assert (situ.situ.value.beta, situ.situ.value.linear_beta.value) == (4, 25)
        assert gate.quant.activation_group_size.value == 32
        assert gate.quant.activation_scale_format.text_or("") == "fp8_e8m0"
    registry = resolve_abi_registry()
    for abi, kernel in (
        ("GroupedMatmulSituQuant", "GroupedMatmulSituQuant"),
        ("SituMxQuant", "SituMxQuant"),
        ("aclnnRmsNormDynamicMxQuant", "RmsNormDynamicMxQuant"),
    ):
        assert any(row.device_kernel_expansion == (kernel,) for row in registry.lookup(abi, "A5"))


def test_kimi_tp8_split_kda_projections_bind_checkpoint_weights():
    case = _case(tp=8, ep=8, quant="auto_va")
    invocation = CanonicalOriginSpine(case).resolve_invocation(
        StepRequest("decode", 1, 4096, 1, scope="model", admission_mode=_PROBE),
    )
    nodes = invocation.logical_graph.nodes_by_rank[0][1]
    native_layer = native_layer_id(case.model.layer_plans[0])
    bindings = {
        (source.binding.consumer_role, source.binding.consumer_port.value): source.binding.source_id.value
        for node in nodes if node.layer_idx == 0 for source in node.source_bindings
    }
    for role in ("kda_q", "kda_k", "kda_v", "kda_b", "kda_f_a", "kda_f_b", "kda_g"):
        assert bindings[role, "weight"] == f"model.layers.{native_layer}.{role}.weight"
    for role in ("kda_q", "kda_k", "kda_v"):
        assert bindings[role, "weight_scale"] == f"model.layers.{native_layer}.{role}.weight_scale"


def test_k31_a3_situ_physical_launch_order_and_precision():
    from mindie_agent.sim.prediction.frontend.gated_activation import situ_eager_chain_logical

    case = compose_case("kimi-k3.1", "Ascend910_9382", options={
        "admission_mode": _PROBE, "layers": 4, "quant": "bf16", "tp": 4, "ep": 4,
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", context=4096, admission_mode=_PROBE))
    packed = _vector_logical(
        op_id="packed_situ", deps=(), stage=0, layer=0, requests=(), shape=(2, 33792),
        dtype="bf16", family="view", phase="decode",
    )
    ops = situ_eager_chain_logical(
        plan=case.model.layer_plans[0], op_id="situ", deps=(packed.op_id,), rows=2, width=16896,
        dtype="bf16", stage=0, requests=(), phase="decode",
    )
    kernels = _compile_subset(spine, invocation, (packed, *ops))
    assert tuple(kernel.abi_binding.device_kernel_expansion[0] for kernel in kernels) == (
        "Slice", "Cast", "Slice", "Cast", "RealDiv", "Tanh", "Mul", "Sigmoid", "Mul",
        "RealDiv", "Tanh", "Mul", "Mul", "Cast",
    )
    assert all(kernel.spec.vector_terms.present for kernel in kernels)
    assert tuple(kernel.output_ports[0].dtype for kernel in kernels) == (
        "bf16", "fp32", "bf16", *(("fp32",) * 10), "bf16",
    )
    hw = invocation.environment.hardware
    for kernel in kernels:
        physical = leaf_occurrence(kernel, spine.leaf_registry)
        leaf = spine.leaf_registry.lookup(physical).kernel.build_program(physical, hw)
        assert leaf.floor.minimum_ms >= 0.0023
        assert leaf.memory_delta.ub_peak_bytes <= hw.microarch.value.ub_bytes


def test_k31_a5_vector_calls_lower_and_replay_with_typed_terms():
    case = _case()
    spine = CanonicalOriginSpine(case)
    invocation, plan, kernels = _compile(case)
    hw = plan.hardware_env
    assert plan.verify_work_conservation().value.is_clean
    symbols = {"GroupedMatmulSituQuant", "SituMxQuant", "AttnResFwd", "RmsNormDynamicMxQuant"}
    for symbol in sorted(symbols):
        op = next(kernel for kernel in kernels if kernel.abi_binding.device_kernel_expansion == (symbol,))
        program = op.semantics.value
        assert isinstance(program, VectorSemantics)
        physical = leaf_occurrence(op, spine.leaf_registry)
        leaf = spine.leaf_registry.lookup(physical).kernel.build_program(physical, hw)
        engine = _typed_engine(hw, (physical,))
        done = lower_leaf_program(leaf, hw).start(engine, symbol, engine.submit("ready"))
        engine.advance()
        assert 0 < leaf.lineage.theoretical_bound.l_star_us <= done.time * 1000
        assert leaf.memory_delta.ub_peak_bytes <= hw.microarch.value.ub_bytes
        if "Situ" in symbol:
            assert program.situ.present and program.situ.value.linear_beta.value == 25.0
            assert {term.operation for term in program.terms} >= {"tanh", "sigmoid", "mx_scale", "max", "convert"}
            assert [port.dtype for _, port in program.outputs] == ["fp8_e4m3", "fp8_e8m0"]
        if symbol == "GroupedMatmulSituQuant":
            assert leaf.total_work.total_aic_flops > 0 and leaf.total_work.fixpipe_bytes > 0
            assert any(stage.stage_id == "gate_tanh" for stage, _ in leaf.stage_runs())
            assert leaf.floor.minimum_ms == dict(hw.microarch.value.invocation_floors_ms)["cube"]
        if symbol == "AttnResFwd":
            assert {"reduce", "cast", "unary"} <= {term.kind for term in program.terms}
        if symbol == "RmsNormDynamicMxQuant":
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


def test_a5_caller_uses_allgather_above_mc2_capacity():
    case = _case(sp=False, moe_comm_mode="dynamic", enable_fused_mc2=0)
    layer = next(layer for layer in case.model.layer_plans if layer.ffn == "moe")
    assert case.runtime.parallel.ep <= layer.top_k
    selected, caller = configure_moe_caller(
        case.runtime, case.model, layer, FeatureConfig(tp=4, ep=4, graph_buckets=(8,)),
        tokens=16, global_tokens=16, source_rows=(16,), sequence_plan=None, phase="decode",
    )
    assert selected.moe_recipe == "allgather"
    assert caller is not None


def test_sfa_copy_witness_charges_only_the_three_output_regions():
    traffic = []
    for port, heads, width in (("key", 144, 512), ("value", 144, 512), ("key_rope", 1152, 64)):
        storage = TensorLayout.contiguous((146908, heads, width))
        view = storage.narrow(0, 0, 40066).narrow(1, 0, 128)
        caller = sparse_attention_affine_port(
            symbols.SparseFlashAttentionVllm, "A5", port, view,
            format_name="ND", dtype="bf16", release=StackReleasePin.ASCEND_NIGHTLY.value,
        )
        capacity = math.prod(storage.shape) * 16
        producer = BitAffineLayout(
            "sfa", capacity, 16, 0, storage.shape, tuple(stride * 16 for stride in storage.strides), 16, DTypeCode.BF16,
        )
        verdict = legalize_affine_edge(
            replace(producer, shape=view.shape, strides_bits=tuple(stride * 16 for stride in view.strides)),
            AuthorizedBitRegion("sfa", port, 0, 0, capacity),
            ConsumerPortContract("sparse_attention", port, DTypeCode.BF16, 16, realization=caller),
            producer_layout=Slot.of(producer),
        )
        stage, = verdict.before_stages
        assert not verdict.after_stages
        assert stage.kind == "Slice"
        traffic.append(stage.source.payload_bytes + stage.destination.payload_bytes)
    assert traffic == [40066 * 128 * width * 4 for width in (512, 512, 64)]


@pytest.mark.parametrize(("dtype", "width"), [("bf16", 576), ("int8", 656)])
def test_paired_mla_pool_layout_uses_the_resolved_manager_blocks(dtype, width):
    case = _case(kv_cache_dtype=dtype)
    environment = CanonicalOriginSpine(case).resolve_environment(
        StepRequest("decode", context=4096, admission_mode=_PROBE),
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
        consumer = sparse_attention_affine_port(
            symbols.KvQuantSparseFlashAttentionVllm, "A5", "key", TensorLayout.contiguous(key.shape),
            format_name="ND", dtype=dtype, release=StackReleasePin.ASCEND_NIGHTLY.value,
        )
        verdict = legalize_affine_edge(
            key, AuthorizedBitRegion("allocate", "key", 0, *key.bounds()),
            ConsumerPortContract("attention", "key", parse_dtype_code(dtype), 8, realization=consumer),
        )
        assert isinstance(verdict, AliasZeroCopyWitness)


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
