# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source-facing communication and symbol regressions for Wave 5R2b."""

from dataclasses import dataclass, replace

import pytest
from mindie_agent import sim
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend import build_logical_graph
from mindie_agent.sim.frontend.common import (
    ExplainAccumulator,
    build_step_capture_intent,
    default_kv_pool_num_blocks,
)
from mindie_agent.sim.frontend.driver import (
    _build_replica_graph,
    _make_replica_context,
    compile_logical_step,
    resolve_capsule_registry,
)
from mindie_agent.sim.hub.lowering.types import node_link_bytes
from mindie_agent.sim.hub.lowering.values import prepare_rank_inputs
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.affine_legalize import MaterializeGlueOpWitness
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics, RotaryPositionalSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.sharding import routing, sequence_parallel
from mindie_agent.sim.prediction.sharding.local_tp import vocab_tp_width
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives, resolve_deployment
from mindie_agent.sim.resolve.step import resolve_step_request
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_evidence import ScopedTpOverride
from mindie_agent.sim.schema.runtime_policies import RuntimeShardingOverrides, RuntimeStackContext
from mindie_agent.sim.schema.stack_contracts import compute_model_checkpoint_fingerprint
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
    WorkloadSpec,
)
from mindie_agent.sim.spec import ParallelSpec as SpecParallelSpec

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_A2 = "Ascend910B4-1"
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_MOE = "qwen3-30b-a3b"


def _case_spec(model=_MOE, sku=_A3, **options):
    tp = int(options.get("tp", 1))
    dp = int(options.get("dp", 1))
    ep = int(options.get("ep", 1))
    pp = int(options.get("pp", 1))
    pcp = int(options.get("pcp", 1))
    raw_cap = str(options.get("graph_capture_mode", "eager"))
    cap = "eager" if raw_cap in {"none", "eager"} else raw_cap
    return SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp * dp * pp * pcp, ep * pp, 1)),
        parallel=SpecParallelSpec(
            tp=tp,
            dp=dp,
            ep=ep,
            pp=pp,
            pcp=pcp,
            sp=options.get("sp", UNSET),
            scoped_tp=options.get("scoped_tp", UNSET),
        ),
        env=RuntimeEnv(
            stack=options.get("stack", UNSET),
            stack_pin=options.get("stack_pin", UNSET),
        ),
        opt=OptimizationSpec(
            quant=str(options.get("quant", "bf16")),
            graph_capture=cap,
            torch_compile=options.get("enable_torch_compile", UNSET),
            flashcomm1=options.get("enable_flashcomm1", UNSET),
            moe_comm_mode=str(options["moe_comm_mode"]) if "moe_comm_mode" in options else UNSET,
        ),
        workload=WorkloadSpec(
            prompt_tokens=int(options.get("prompt_tokens", 32)),
            output_tokens=int(options.get("output_tokens", 9)),
            concurrency=int(options.get("concurrency", 2)),
            max_num_batched_tokens=(
                int(options["max_num_batched_tokens"]) if "max_num_batched_tokens" in options else UNSET
            ),
        ),
        expert=ExpertOverrides(layers=int(options.get("layers", 1))),
        admission_tier="structural_probe",
    )


def _case(model=_MOE, sku=_A3, **options):
    spec = _case_spec(model, sku, **options)
    return resolve_deployment(resolve_scenario(spec, enforce_production_admission=False)).as_case()


def _spec_from_case_faithful(case):
    par = case.runtime.parallel
    rt = case.runtime
    sh = rt.sharding_overrides
    sc = rt.stack_context
    num_devices = max(len(case.machine.dies), par.world_size, 1)
    emb_tp = vocab_tp_width(rt, scope="embedding")
    lm_tp = vocab_tp_width(rt, scope="lmhead")
    scoped: list[tuple[str, int]] = []
    if emb_tp != par.tp:
        scoped.append(("embedding", emb_tp))
    if lm_tp != par.tp:
        scoped.append(("lm_head", lm_tp))
    raw_cap = rt.graph_capture_mode.lower() if rt.graph_capture_mode else "eager"
    cap = "eager" if raw_cap in {"none", "eager"} else raw_cap
    quant = case.model.quant.value.name if case.model.quant.present else UNSET
    raw_comm = sh.moe_comm_mode.strip().lower()
    comm_opt = raw_comm if raw_comm in {"allgather", "alltoall", "alltoallv", "ep_alltoall", "mc2", "dynamic"} else UNSET
    stack_val = sc.stack_id or rt.stack_impl
    if sc.raw_eager or not sc.stack_id:
        stack_opt = "raw-eager"
    elif stack_val in {"vllm-ascend", "vllm_ascend"}:
        stack_opt = "vllm_ascend"
    else:
        stack_opt = stack_val
    return SimulationSpec(
        model=case.model.name,
        hardware=HardwareTarget(sku=case.machine.sku, num_devices=num_devices),
        parallel=SpecParallelSpec(
            tp=par.tp,
            dp=par.dp,
            ep=par.ep,
            pp=par.pp,
            pcp=par.pcp,
            dcp=par.dcp,
            sp=sh.sp_enabled.value if sh.sp_enabled.present else UNSET,
            scoped_tp=tuple(scoped) if scoped else UNSET,
        ),
        env=RuntimeEnv(stack=stack_opt),
        opt=OptimizationSpec(
            quant=quant,
            graph_capture=cap,
            flashcomm1=sh.enable_flashcomm1 if sh.enable_flashcomm1 else UNSET,
            moe_comm_mode=comm_opt,
        ),
        workload=WorkloadSpec(
            max_num_batched_tokens=rt.max_num_batched_tokens if rt.max_num_batched_tokens else UNSET,
        ),
        expert=ExpertOverrides(layers=case.model.layers),
        admission_tier="structural_probe",
    )


def _operators(case, *, phase="decode", tokens=1):
    spec = _spec_from_case_faithful(case)
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    req = PrefillRequest(bs=1, prompt_len=tokens) if phase == "prefill" else DecodeRequest(bs=tokens, ctx=64)
    step = resolve_step(scenario, req)
    rt = case.runtime
    has_direct_runtime_override = (
        rt.sharding_overrides.moe_dynamic_comm_enabled.present
        or "force_eplb_source" in rt.kernels
        or not rt.stack_context.stack_id
    )
    if has_direct_runtime_override:
        deployment = resolve_deployment(step.scenario)
        step_request = resolve_step_request(step)
        deployment = replace(deployment, runtime=rt)
        views = dict(step_request.requests_by_replica)[0]
        all_seq = tuple(v.q_len + v.context for v in step.request_views if not v.padding)
        pool_blocks = default_kv_pool_num_blocks(scenario, all_seq, step.allocator_block_size)
        ctx = _make_replica_context(
            step, deployment, step_request, 0, views, kv_pool_num_blocks=pool_blocks,
            capture_intent=build_step_capture_intent(step),
        )
        return _build_replica_graph(
            ctx,
            explain=ExplainAccumulator(),
            capsules=resolve_capsule_registry(),
        ).nodes
    return compile_logical_step(step).verified_program.graph.nodes_by_rank[0][1]


def _compile_spec(spec, *, phase="decode", tokens=1, context=16):
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    req = PrefillRequest(bs=1, prompt_len=tokens) if phase == "prefill" else DecodeRequest(bs=tokens, ctx=context)
    step = resolve_step(scenario, req)
    compiled = compile_logical_step(step)
    built_graph = compiled.build_result
    spine = CanonicalOriginSpine(
        built_graph.deployment, primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)), resource_fusion=False,
    )
    return spine, compiled.environment, compiled.verified_program.graph, compiled.physical_plan


def _op(ops, op_id):
    return next(op for op in ops if op.op_id == op_id)


def _native(op):
    kind = op.execution.lowering.native_kind
    return kind.value.value if kind.present else ""


def _axis(op):
    axis = op.sharding.group_axis
    return axis.value.value if axis.present else ""


@pytest.mark.parametrize("model, expected", [("qwen3-32b", False), ("qwen3.5-27b", True),
                                             ("qwen3.6-27b", True), ("qwen3.8-27b", True)])
def test_dense_flashcomm_uses_hf_text_model_type(model, expected):
    case = _case(model, tp=2, enable_flashcomm1=True, graph_capture_mode="full")
    views = (RequestView("r", 1, 64, True, "decode"),)
    select = sequence_parallel.select
    assert (select(case.runtime, case.model, views, tokens=1) is not None) == expected
    for axes in ({"tp": 1}, {"pp": 2}):
        runtime = replace(case.runtime, parallel=ParallelSpec(**({"tp": 2} | axes)))
        assert select(runtime, case.model, views, tokens=1) is None
    if not expected:
        ops = _operators(case)
        assert _op(ops, "s0.l0.attn_allreduce").semantic_kind == "allreduce"
        assert not any(".sp_" in op.op_id for op in ops)


def test_synthetic_dense_sp_without_model_type():
    case = _case("qwen3-32b", tp=2, sp=True)
    kernels = case.runtime.kernels
    runtime = replace(case.runtime, kernels={
        **kernels,
        "sequence_parallel": {**kernels["sequence_parallel"], "dense_sp_model_gated": True},
    })
    model = replace(case.model, catalog_facts=())
    views = (RequestView("r", 1, 64, True, "decode"),)
    plan = sequence_parallel.select(runtime, model, views, tokens=1)
    assert plan is not None and plan.tokens_local == 1
    assert sequence_parallel.select(runtime, case.model, views, tokens=1) is None


@pytest.mark.parametrize(("model_type", "enabled"), [("qwen3", False), ("qwen3_5_text", True), (None, True)])
def test_saved_dense_stack_sequence_parallel_model_gate(model_type, enabled):
    case = _case("qwen3-32b", tp=2, sp=True)
    declaration = dict(case.runtime.kernels["sequence_parallel"])
    declaration.pop("dense_sp_model_gated", None)
    declaration.update(implementation="stack_sequence_parallel", padding="right_to_tp")
    runtime = replace(case.runtime, kernels={"sequence_parallel": declaration})
    model = replace(case.model, catalog_facts=() if model_type is None else (("model_type", model_type),))
    views = (RequestView("r", 1, 64, True, "decode"),)
    assert (sequence_parallel.select(runtime, model, views, tokens=1) is not None) == enabled


def test_expert_tensor_reduce_follows_unpermute_at_token_width():
    case = _case(sku=_A2, tp=4, ep=1)
    ops = _operators(case)
    down = _op(ops, "s0.l0.expert_down")
    unpack = _op(ops, "s0.l0.unpack")
    reduce = _op(ops, "s0.l0.ffn_allreduce")
    hidden, top_k = case.model.hidden_size, case.model.top_k
    assert ops.index(down) < ops.index(unpack) < ops.index(reduce)
    assert down.op_id in unpack.data_deps
    assert reduce.data_deps == (unpack.op_id,)
    assert unpack.logical_inputs[0].shape == (top_k, hidden)
    assert unpack.logical_outputs[0].shape == reduce.logical_outputs[0].shape == (1, hidden)
    assert node_link_bytes(reduce) == 2 * (4 - 1) / 4 * hidden * 2


@pytest.mark.parametrize("sku, version, dp, ep", [(_A3, "V2", 1, 2), (_A3, "V2", 2, 4), (_A5, "V3", 1, 2)])
def test_non_sp_mc2_slices_then_gathers_on_tp(sku, version, dp, ep):
    case = _case(sku=sku, tp=2, dp=dp, ep=ep, moe_comm_mode="mc2")
    ops = _operators(case)
    dispatch, = (op for op in ops if _native(op) == f"MoeDistributeDispatch{version}")
    combine, = (op for op in ops if _native(op) == f"MoeDistributeCombine{version}")
    gather = _op(ops, "s0.l0.moe_sp_gather")
    assert ops.index(dispatch) < ops.index(combine)
    assert ops.index(gather) == ops.index(combine) + 1
    assert gather.data_deps == (combine.op_id,)
    assert _axis(gather) == "tp" and gather.semantic_kind == "allgather"
    assert gather.logical_inputs[0].shape == (1, case.model.hidden_size)
    assert gather.logical_outputs[0].shape == (2, case.model.hidden_size)
    assert _op(ops, "s0.l0.moe_sp_trim").logical_outputs[0].shape == (1, case.model.hidden_size)
    assert not any(op.semantic_kind == "alltoall" for op in ops)


def test_non_sp_alltoall_reconstructs_tp_rows():
    case = _case(tp=2, ep=2, moe_comm_mode="alltoall")
    ops = _operators(case)
    view = _op(ops, "s0.l0.moe_sp_shard")
    gather = _op(ops, "s0.l0.moe_sp_gather")
    assert view.logical_outputs[0].shape == (1, case.model.hidden_size)
    assert gather.semantic_kind == "allgather" and _axis(gather) == "tp"
    assert gather.data_deps == ("s0.l0.unpack",)


def test_a2_alltoall_token_view_preserves_pack_payload():
    spec = _case_spec(
        _MOE, "Ascend910B4", quant="bf16", dp=2, tp=2, ep=4, layers=1, sp=False,
        moe_comm_mode="alltoall", prompt_tokens=16, output_tokens=2,
    )
    spine, _, graph, plan = _compile_spec(spec, tokens=1, context=16)
    logical_pack = _op(graph.nodes_by_rank[0][1], "s0.l0.pack")
    assert "s0.l0.moe_sp_shard" in logical_pack.data_deps
    kernels = {op.occurrence_key[-1]: op for _, ops in plan.kernels_by_rank for op in ops}
    pack = kernels["s0.l0.pack"]
    assert pack.input_ports[0].logical_shape[0] == 1
    reorder = kernels["s0.l0.moe_receive_reorder"]
    assert reorder.output_ports[1].dtype == "int32"
    unorder = kernels["s0.l0.moe_combine_unorder"]
    assert unorder.input_ports[1].producer_port_name == "inverse_reorder_map"
    assert spine.evaluate(plan).summary.step_span_ns > 0


@pytest.mark.parametrize(("compile_options", "symbol", "expect_leaf_write"), [
    pytest.param({}, "aclnnGroupedMatmulSwigluQuant", 34580, id="gmm-swiglu-quant"),
    pytest.param({"enable_torch_compile": False}, "aclnnGroupedMatmulSwigluQuant", 34580, id="dynamic-quant"),
])
def test_a3_mc2_v2_expert_down_quantize_writes_active_rows(compile_options, symbol, expect_leaf_write):
    spec = _case_spec(
        _MOE, _A3, quant="w8a8", dp=2, tp=2, ep=4, layers=1, sp=False,
        moe_comm_mode="mc2", prompt_tokens=16, output_tokens=2, **compile_options,
    )
    spine, _, _, plan = _compile_spec(spec, tokens=1, context=16)
    quantize = next(op for _, ops in plan.kernels_by_rank for op in ops
                    if op.occurrence_key[-1] == "s0.l0.expert_down_quant")
    assert quantize.abi_binding.aclnn_symbol == symbol
    payload, scales = quantize.output_ports
    assert payload.logical_shape == (5, 768)
    assert payload.payload_bytes == 3840 and payload.physical_bytes == 24576
    assert scales.logical_shape == (5,)
    assert scales.physical_bytes == 20
    leaf = spine.lower_kernel(quantize, plan.hardware_env).source
    assert payload.payload_bytes + scales.physical_bytes == 3860
    assert leaf.total_work.hbm_write_bytes == expect_leaf_write
    assert spine.evaluate(plan).summary.step_span_ns > 0


def _saved_a5_moe_operators(stack_id, enabled=None):
    case = _case(sku=_A5, tp=2, ep=2)
    runtime = replace(
        case.runtime,
        moe_recipe="alltoall",
        stack_context=RuntimeStackContext(target_arch="A5", stack_id=stack_id or ""),
        spine_contract=EMPTY_SLOT,
        sharding_overrides=RuntimeShardingOverrides(
            moe_dynamic_comm_enabled=Slot.of(enabled) if enabled is not None else EMPTY_SLOT,
        ),
        kernels={},
    )
    return _operators(replace(case, runtime=runtime))


@pytest.mark.parametrize(
    ("stack_id", "enabled", "uses_mc2"),
    [("vllm-ascend", None, True), ("raw-eager", None, False), (None, None, False),
     ("vllm-ascend", False, False)],
)
def test_saved_a5_moe_runtime_uses_dynamic_communication(stack_id, enabled, uses_mc2):
    ops = _saved_a5_moe_operators(stack_id, enabled)
    assert any(_native(op) == "MoeDistributeDispatchV3" for op in ops) == uses_mc2
    assert any(op.semantic_kind == "alltoall" for op in ops) == (not uses_mc2)


@pytest.mark.parametrize("dp, tp", [(4, 1), (2, 2)])
def test_a2_allgather_local_experts(dp, tp):
    case = _case(sku=_A2, dp=dp, tp=tp, ep=4)
    ops = _operators(case)
    hidden = _op(ops, "s0.l0.moe_hidden_gather")
    logits = _op(ops, "s0.l0.moe_logits_gather")
    scatter = _op(ops, "s0.l0.moe_dp_reduce_scatter")
    assert ops.index(hidden) < ops.index(logits) < ops.index(scatter)
    assert [_axis(op) for op in (hidden, logits, scatter)] == ["dp"] * 3
    assert [op.semantic_kind for op in (hidden, logits, scatter)] == ["allgather", "allgather", "reduce_scatter"]
    assert hidden.logical_outputs[0].shape == (dp, case.model.hidden_size)
    assert logits.logical_outputs[0].shape == (dp, case.model.num_experts)
    reduced = tuple(op for op in ops if op.op_id.endswith(".moe_output_reduce"))
    expected = (("tp", (scatter.op_id,)),) if tp > 1 else ()
    assert tuple((_axis(op), op.data_deps) for op in reduced) == expected
    assert not any(op.semantic_kind == "alltoall" for op in ops)


def test_a2_ep_sp_allgather_prepares_quantized_payload_and_scales():
    case = _case(sku=_A2, dp=2, tp=2, ep=4, sp=True, quant="w8a8")
    ops = _operators(case)
    gathers = tuple(op for op in ops if _axis(op) == "ep" and op.semantic_kind == "allgather")
    assert {op.op_id for op in gathers} == {
        "s0.l0.moe_hidden_gather", "s0.l0.moe_logits_gather", "s0.l0.moe_scale_gather",
    }
    scatter = _op(ops, "s0.l0.moe_ep_reduce_scatter")
    assert _axis(scatter) == "ep" and scatter.semantic_kind == "reduce_scatter"
    assert _op(ops, "s0.l0.moe_hidden_gather").logical_outputs[0].dtype == "int8"
    assert _op(ops, "s0.l0.moe_scale_gather").logical_outputs[0].dtype == "fp32"
    pack = _op(ops, "s0.l0.pack")
    gate = _op(ops, "s0.l0.expert_down_quant")
    assert "s0.l0.moe_scale_gather" in pack.data_deps
    assert gate.execution.operands.value.activation_scale_producer.value.value == pack.op_id
    assert not any(op.op_id.endswith(".moe_output_reduce") or op.semantic_kind.startswith("alltoall") for op in ops)


def test_lm_head_tp_alone_leaves_embedding_unsharded():
    case = _case(sku=_A2, dp=4, tp=1, ep=4, max_num_batched_tokens=32)
    case = replace(case, runtime=replace(
        case.runtime,
        sharding_overrides=replace(case.runtime.sharding_overrides, lmhead_tp_size=4),
    ))
    assert vocab_tp_width(case.runtime, scope="embedding") == 1
    assert vocab_tp_width(case.runtime, scope="lmhead") == 4
    ops = _operators(case)
    assert not any(op.op_id in {"embedding_vocab_gather", "embedding_vocab_scatter"} for op in ops)
    head = _op(ops, "lm_head")
    output = _op(ops, "logits_vocab_gather")
    assert head.logical_outputs[0].shape[1] * 4 == output.logical_outputs[0].shape[1]
    assert _axis(output) == "local_tp" and output.sharding.comm_group_size.value == 4


def test_explicit_vocab_tp_widths_override_scoped_config():
    case = _case(sku=_A5, dp=4, tp=1, ep=4)
    runtime = replace(
        case.runtime,
        sharding_overrides=RuntimeShardingOverrides(
            embed_tp_size=2,
            lmhead_tp_size=4,
            scoped_tp_config=Slot.of(ScopedTpOverride(embed_tp_size=1, lmhead_tp_size=1)),
        ),
    )
    assert vocab_tp_width(runtime, scope="embedding") == 2
    assert vocab_tp_width(runtime, scope="lmhead") == 4


def test_vocab_tp_has_independent_embedding_and_lm_head_groups():
    case = _case(sku=_A2, dp=4, tp=1, ep=4, max_num_batched_tokens=32)
    case = replace(case, runtime=replace(
        case.runtime,
        sharding_overrides=replace(
            case.runtime.sharding_overrides,
            scoped_tp_config=Slot.of(ScopedTpOverride(embed_tp_size=2, lmhead_tp_size=4)),
        ),
    ))
    ops = _operators(case)
    pad, gather, lookup, masked, restore, local = (
        _op(ops, name) for name in ("embedding_pad", "embedding_vocab_gather", "embedding", "embedding.mask",
                                    "embedding_vocab_scatter", "embedding_local_rows")
    )
    assert pad.semantic_kind == "tensor_materialization" and _native(lookup) == "GatherV2"
    assert [op.data_deps for op in (gather, lookup, masked, restore, local)] == [
        (op.op_id,) for op in (pad, gather, lookup, masked, restore)
    ]
    assert local.logical_outputs[0].shape == (1, case.model.hidden_size)
    head = _op(ops, "lm_head")
    output = _op(ops, "logits_vocab_gather")
    assert head.logical_outputs[0].shape[1] * 4 == output.logical_outputs[0].shape[1]
    for op in (gather, restore):
        assert _axis(op) == "local_tp" and op.sharding.comm_group_size.value == 2
    assert _axis(output) == "local_tp" and output.sharding.comm_group_size.value == 4
    assert not any(op.op_id.endswith("attn_allreduce") for op in ops)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_pcp_publishes_distinct_key_and_value_collectives(phase):
    case = _case("qwen3-32b", tp=2, pcp=2)
    ops = _operators(case, phase=phase, tokens=8 if phase == "prefill" else 1)
    key, value = (_op(ops, id_) for id_ in ("s0.l0.kv_gather", "s0.l0.value_gather"))
    assert key.data_deps == ("s0.l0.rope",) and value.data_deps == ("s0.l0.qkv",)
    assert node_link_bytes(key) == node_link_bytes(value) > 0
    assert [_axis(op) for op in (key, value)] == ["pcp", "pcp"]
    assert all(op.semantic_kind == "allgather" and op.sharding.comm_group_size.value == 2 for op in (key, value))


def test_pure_text_unfused_qk_norm_and_rope():
    case = _case()
    model = replace(case.model, catalog_facts=())
    admission = replace(
        case.runtime.admission,
        model_checkpoint_fingerprint=compute_model_checkpoint_fingerprint(model),
    )
    ops = _operators(replace(case, model=model, runtime=replace(case.runtime, admission=admission)), tokens=2)
    rope = _op(ops, "s0.l0.rope")
    assert rope.execution.lowering.kernel.value.value == "_triton_rope"
    assert isinstance(rope.semantics.value, RotaryPositionalSemantics)
    qkv = _op(ops, "s0.l0.qkv")
    prepared = prepare_rank_inputs(0, ops)
    for port, name in (("query", "q"), ("key", "k")):
        assert not any(op.op_id == f"s0.l0.{name}_slice" for op in ops)
        norm = _op(ops, f"s0.l0.{name}_norm")
        assert _native(norm) == "RmsNorm"
        assert norm.data_deps == (qkv.op_id,) and norm.op_id in rope.data_deps
        assert isinstance(norm.semantics.value, NormPointwiseSemantics)
        assert len(norm.ports.affine_realizations) == 1
        real = norm.ports.affine_realizations[0]
        assert real.port_name == port and real.shared_temporary == f"s0.l0.{name}_slice"
        verdict = prepared.affine.verdicts[norm.op_id, port]
        assert isinstance(verdict, MaterializeGlueOpWitness)
        assert verdict.kind == "Slice"
        assert verdict.before_stages[0].aclnn_symbol == cann_symbols.Contiguous
        transfers = [
            transfer for transfer in prepared.affine.transfers.values()
            if transfer.consumer_op_id == norm.op_id
        ]
        assert len(transfers) == 1
        assert transfers[0].kind == "Slice" and transfers[0].aclnn_symbol == cann_symbols.Contiguous
        assert transfers[0].source_auth.value.producer_op_id == qkv.op_id


@pytest.mark.parametrize("model", ["qwen3.5-27b", "qwen3.6-27b", "qwen3.8-27b"])
def test_shifted_residual_norm_preserves_typed_algebra(model):
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=_A3, num_devices=2),
        parallel=SpecParallelSpec(tp=2),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    step = resolve_step(resolve_scenario(spec, enforce_production_admission=False), DecodeRequest(bs=1, ctx=128))
    nodes = build_logical_graph(step).nodes_by_rank[0][1]
    norm2 = next(node for node in nodes if node.op_id == "s0.l0.norm2")
    assert isinstance(norm2.semantics.value, NormPointwiseSemantics)
    assert norm2.semantic_kind in {"rmsnorm", "add_rmsnorm", "add_rmsnorm_quant"}


@pytest.mark.parametrize("sp", [True, False])
def test_eager_mc2_force_eplb_keeps_the_explicit_caller_contract(sp):
    case = _case(sku=_A5, tp=2, ep=2, sp=sp)
    mode = "ascend_sp_mc2" if sp else "ascend_mc2_tp"
    kernels = {**case.runtime.kernels, "force_eplb_source": {"kind": mode, "global_bs": 0}}
    if sp:
        kernels["native_moe_protocol"] = {"kind": "arch35_fullmesh"}
    else:
        kernels["moe_token_partition"] = {"kind": "ascend_mc2_tp_slice"}
    runtime = replace(
        case.runtime,
        kernels=kernels,
        routing={"policy": "balanced"},
        stack_context=replace(case.runtime.stack_context, raw_eager=True, feature_track="eager"),
    )
    ledger = routing.select(
        runtime, case.model.layer_plans[0], tokens=1 if sp else 2,
        valid_tokens=1, global_tokens=None, token_shards=2 if sp else 1,
        valid_source_tokens=1 if sp else None, replica=0,
    )
    assert ledger is not None and len(ledger.traffic) == 2
    assert sum(map(sum, ledger.traffic)) == case.model.top_k


@dataclass(frozen=True)
class _Geometry:
    owner: int = 2
    valid: tuple[int, ...] = (3, 0, 1, 0)
    allocated: tuple[int, ...] = (4, 4, 2, 2)


@pytest.mark.parametrize("recipe", ["allgather", "alltoall"])
@pytest.mark.parametrize("eager", [True, False])
def test_force_eplb_allgather_returns_directed_rank_ledger(recipe, eager):
    case = _case(dp=2, tp=2, ep=4)
    runtime = replace(
        case.runtime,
        moe_recipe=recipe,
        routing={"policy": "balanced"},
        stack_context=replace(case.runtime.stack_context, raw_eager=eager),
        kernels={
            **case.runtime.kernels,
            "force_eplb_source": {"kind": "ascend_allgather_force_eplb", "global_bs": 0},
        },
    )
    layer = replace(case.model.layer_plans[0], top_k=3)
    geometry = _Geometry()
    ledger = routing.select(
        runtime, layer, tokens=2, valid_tokens=1, global_tokens=12, token_shards=1,
        valid_source_tokens=None, replica=1, source_geometry=geometry,
    )
    assert ledger is not None
    assert ledger.allocated_by_rank == geometry.allocated and ledger.representative_rank == 2
    assert len(ledger.traffic) == 4 and all(len(row) == 4 for row in ledger.traffic)
    assert tuple(map(sum, ledger.traffic)) == (9, 0, 3, 0)
    assert ledger.traffic[0][1] == 2 and ledger.traffic[1][0] == 0
    assert ledger.payload_matrix(2, reverse=True)[1][0] == 4
    assert ledger.payload_matrix(2)[0][0] == 0
    with pytest.raises(sim.ModelingError, match="requires_balanced_allgather_caller"):
        routing.select(
            replace(runtime, routing={}), layer, tokens=2, valid_tokens=1,
            global_tokens=12, token_shards=1, valid_source_tokens=None, replica=1,
        )


def test_eager_allgather_force_eplb_reaches_the_frontend():
    spec = _case_spec(tp=4, ep=4).with_opt(force_eplb=True, moe_comm_mode="allgather")
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=1, ctx=64))
    compiled = compile_logical_step(step)
    assert compiled.build_result.deployment.runtime.sharding_overrides.force_eplb_transport == "allgather"
    ops = compiled.verified_program.graph.nodes_by_rank[0][1]
    routed = _op(ops, "s0.l0.expert_up")
    ledger = routed.execution.moe.assignment_ledger.value
    assert ledger.basis == "source_force_eplb_masked_integer_counts"
    assert len(ledger.peer_assignment_rows) == 4
    assert not any(op.semantic_kind.startswith("alltoall") or op.semantic_kind == "mc2_protocol" for op in ops)
    assert _op(ops, "s0.l0.moe_output_reduce").data_deps == ("s0.l0.unpack",)


def test_explicit_token_routing_keeps_directed_skew():
    placement = ((0, 0), (0, 1), (1, 0), (1, 1))
    ids, owners = ((2,), (3,), (2,), (0,)), (0, 0, 0, 1)
    rows, banks, traffic, _, _ = routing._explicit_ledger(ids, placement, owners, 4, 1)
    route = routing.ExplicitTokenRouting(
        "body", 0, "decode", 4, ids, placement, owners, rows, banks, traffic,
    )
    assert route.traffic == ((0, 3), (1, 0))
    assert route.payload_matrix(4, reverse=True) == ((0, 4), (12, 0))


@pytest.mark.parametrize("sku", ("Ascend910B4", _A3, _A5))
def test_w8a8_alltoall_receive_reorder_admits_scaled_int8_ports(sku):
    spec = _case_spec(
        _MOE, sku, quant="w8a8", dp=2, tp=2, ep=4, layers=1, sp=False,
        moe_comm_mode="alltoall", prompt_tokens=16, output_tokens=2,
    )
    spine, _, _, plan = _compile_spec(spec, tokens=1, context=16)
    kernels = {op.occurrence_key[-1]: op for _, ops in plan.kernels_by_rank for op in ops}
    reorder = kernels["s0.l0.moe_receive_reorder"]
    assert len(reorder.input_ports) == 3
    assert len(reorder.output_ports) == 3
    assert reorder.output_ports[0].dtype == "int8"
    assert reorder.output_ports[1].dtype == "int32"
    assert reorder.output_ports[2].dtype == "fp32"
    assert spine.evaluate(plan).summary.step_span_ns > 0
