# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Kimi-K3.1 DSpark silicon parity, typed Spine policy, and draft lowering regressions."""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import fields, replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.draft_geometry import native_draft_layer_plans
from mindie_agent.sim.catalog.kimi import kimi_dspark_for_checkpoint
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, _speculative
from mindie_agent.sim.ir.conservation import admit_logical_graph
from mindie_agent.sim.ir.domain_types import SealedStackState
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, kernel_work_totals
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.resolve.deployment import deployment_primitives, resolve_deployment
from mindie_agent.sim.resolve.step import resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import DraftSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec.requests import DecodeRequest
from tests.sim.prediction._helpers import (
    PredStepEvaluation,
    compile_pred_step,
    compose_pred_case,
    evaluate_pred_step,
    resolve_pred_environment,
    resolve_pred_scenario,
)

pytestmark = pytest.mark.tier0

_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_SWA_DRAFT = "Inferact/Kimi-K3.1-Pro-DSpark"
_MLA_PREVIEW = "Inferact/Kimi-K3.1-Pro-DSpark-preview"
_BLOCK5_DRAFT = "Inferact/Kimi-K3-DSpark-Block5"
_K31_LAYERS = 13
_DRAFT_LAYERS = 5
_TP4 = 4
_EP4 = 4
_DCP4 = 4
_PROMPT_TOKENS = 4096
_OUTPUT_TOKENS = 8
_SWA_PROPOSALS = 7
_PREVIEW_PROPOSALS = 6
_SWA_ACCEPTANCE = 4.5
_PREVIEW_ACCEPTANCE = 4.0
_PREVIEW_HEADS = 96
_PREVIEW_BLOCK_SIZE = 7
_PREVIEW_MARKOV_RANK = 512
_BLOCK5_HEADS = 64
_LOCAL_HEADS_TP4 = 24
_PADDED_HEADS_TP4 = 32
_LOCAL_HEADS_TP1 = 96
_PADDED_HEADS_TP1 = 128
_KV_LORA_RANK = 512
_QK_ROPE_DIM = 64
_TARGET_ATTNRES_COUNT = 27
_PREVIEW_PROLOG_COUNT = 10
_A5_MLA_PROLOG_COUNT = 13
_SWA_SCATTER_COUNT = 10
_A5_MLA_SCATTER_COUNT = 10
_SWA_DRAFT_TP_ALLREDUCE_COUNT = 10
_MARKOV_VOCAB = 163840
_MARKOV_ROWS = 1
_FAIL_CLOSED_PROPOSALS = 3
_EXPLICIT_K = 7
_SEALED_STACK_FIELDS = frozenset({
    "model", "stack", "stack_revision", "capture", "speculation", "sequence_parallel",
})


def _k31_case(hw: str, **options):
    return compose_pred_case("kimi-k3.1", hw, options={
        "admission_mode": _PROBE,
        "layers": _K31_LAYERS,
        "tp": _TP4,
        "ep": _EP4,
        "graph_capture_mode": "none",
        "prompt_tokens": _PROMPT_TOKENS,
        "output_tokens": _OUTPUT_TOKENS,
        **options,
    })


def _compile_model(case):
    spine, _, graph, plan = compile_pred_step(
        case,
        StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", admission_mode=_PROBE),
    )
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    return spine, graph, plan, plan.kernels_by_rank[0][1]


def test_spine_speculative_policy_is_typed_and_fails_closed():
    case = _k31_case(
        _A3, quant="bf16", spec_method="dspark",
        mtp_proposal_tokens=_PREVIEW_PROPOSALS, mtp_acceptance_length=_PREVIEW_ACCEPTANCE,
    )
    step = StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", admission_mode=_PROBE)
    env = resolve_pred_environment(case, step)
    state = env.stack_state
    assert isinstance(state, SealedStackState)
    assert {item.name for item in fields(state)} == _SEALED_STACK_FIELDS
    assert state.speculation.value == env.feature_plan.essence.speculative
    assert state.speculation.value.method == "dspark"
    assert state.speculation.value.num_speculative_tokens == _PREVIEW_PROPOSALS
    assert env.feature_plan.serving.kv_pool_storage == "paged"
    assert env.feature_plan.essence.kv_cache.kv_pool_storage == "paged"

    # Fail-closed when proposals arrive without a declared speculative method (no silent "mtp" fallback).
    plain_case = _k31_case(_A3, quant="bf16")
    plain_env = resolve_pred_environment(plain_case, step)
    view = RequestView.create(
        "req_fail_closed", 1, _PROMPT_TOKENS, True, "decode",
        draft_verify=True, draft_proposal_tokens=_FAIL_CLOSED_PROPOSALS,
    )
    fail_step = StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", requests=(view,), admission_mode=_PROBE)
    with pytest.raises(ModelingError, match=r"^unsupported_speculative_method:none$"):
        _speculative(plain_case, fail_step, {0: (view,)}, plain_env.feature_plan)


def test_spine_flat_slab_and_iteration_spec_k_use_typed_policies():
    scenario = resolve_pred_scenario(
        "kimi-k3.1", _A5, layers=_K31_LAYERS, tp=_TP4, ep=_EP4, admission_mode=_PROBE,
        prompt_tokens=_PROMPT_TOKENS, output_tokens=_OUTPUT_TOKENS, graph_capture_mode="none",
        quant="w4a8_mxfp", kv_cache_dtype="fp8_e4m3", enable_force_eplb=False,
    )
    deployment = resolve_deployment(scenario)
    base = deployment.as_case()
    flat_runtime = replace(
        base.runtime,
        execution_overrides=replace(base.runtime.execution_overrides, kv_pool_storage="flat_slab"),
    )
    flat_case = replace(base, runtime=flat_runtime)
    spine = CanonicalOriginSpine(flat_case, primitive_table=Slot.of(deployment_primitives(scenario)))
    env = spine.resolve_environment(
        StepRequest("decode", 1, _PROMPT_TOKENS, 1, scope="model", admission_mode=_PROBE),
        scenario=deployment.contract,
    )
    assert env.feature_plan.serving.kv_pool_storage == "flat_slab"
    assert env.feature_plan.essence.kv_cache.kv_pool_storage == "flat_slab"


def test_default_k31_pro_companion_and_explicit_overrides():
    target = _k31_case(_A5, quant="w4a8_mxfp", enable_force_eplb=False).model
    swa = kimi_dspark_for_checkpoint(target, _SWA_DRAFT).value
    assert swa.context_projection_mode == "fused_kv_bank"
    assert swa.markov_rank == _PREVIEW_MARKOV_RANK
    preview = kimi_dspark_for_checkpoint(target, _MLA_PREVIEW).value
    assert preview.checkpoint_repo == _MLA_PREVIEW
    assert preview.num_heads == _PREVIEW_HEADS
    assert preview.block_size == _PREVIEW_BLOCK_SIZE
    assert preview.markov_rank == _PREVIEW_MARKOV_RANK
    # A companion bound after model load must still publish its own five
    # layer plans to the source ledger and to the draft emitter.
    scenario = resolve_pred_scenario(
        "kimi-k3.1", _A3, layers=_K31_LAYERS, tp=_TP4, ep=_EP4, admission_mode=_PROBE,
        prompt_tokens=_PROMPT_TOKENS, output_tokens=_OUTPUT_TOKENS, graph_capture_mode="none",
        quant="bf16", spec_method="dspark", draft_model=_MLA_PREVIEW,
        mtp_proposal_tokens=_PREVIEW_PROPOSALS, mtp_acceptance_length=_PREVIEW_ACCEPTANCE,
    )
    bound = resolve_deployment(scenario).contract.model.auxiliary.value.dspark.value
    assert bound.checkpoint_repo == _MLA_PREVIEW
    assert len(bound.layer_plans) == _DRAFT_LAYERS
    for index, layer in enumerate(bound.layer_plans):
        assert (layer.index, layer.scope, layer.attention) == (index, "draft", "mla")
        assert layer.num_heads == _PREVIEW_HEADS and layer.qk_rope_head_dim == _QK_ROPE_DIM
        assert layer.kv_lora_rank == _KV_LORA_RANK and not layer.mla_output_gate
    block5 = kimi_dspark_for_checkpoint(target, _BLOCK5_DRAFT).value
    assert block5.num_heads == _BLOCK5_HEADS


@pytest.mark.parametrize(
    ("hw", "quant", "kv_dtype", "extra"),
    [
        (_A3, "bf16", "int8", {"sp": True, "enable_flashcomm1": True}),
        (_A5, "w4a8_mxfp", "fp8_e4m3", {"enable_force_eplb": False}),
    ],
)
def test_dspark_swa2048_fused_kv_bank_no_sp_single_norm_and_32_attnres(hw, quant, kv_dtype, extra):
    case = _k31_case(
        hw, quant=quant, kv_cache_dtype=kv_dtype, dcp=_DCP4,
        spec_method="dspark", draft_model=_SWA_DRAFT,
        mtp_proposal_tokens=_SWA_PROPOSALS, mtp_acceptance_length=_SWA_ACCEPTANCE,
        **extra,
    )
    _, graph, _, kernels = _compile_model(case)
    op_ids = {kernel.occurrence_key[-1] for kernel in kernels}
    symbols = Counter(symbol for kernel in kernels for symbol in kernel.abi_binding.device_kernel_expansion)

    # Fix 2.1: 1x fused KV-bank MatMul + 1x coalesced RoPE (no per-layer qkv_proj).
    assert "draft0.context_kv_bank" in op_ids
    assert "draft0.context_k_rope" in op_ids
    assert not any(oid.startswith("draft0.context_kv") and oid.endswith(".qkv_proj") for oid in op_ids)
    assert symbols["ScatterPaKvCache"] == _SWA_SCATTER_COUNT

    # Fix 2.3: single post-projection RmsNorm (`main_norm`), no duplicate `context_norm`.
    assert "draft0.main_norm" in op_ids
    assert "draft0.context_norm" not in op_ids

    # Fix 2.4: zero SP collectives inside dense GQA draft body; 10 standard TP AllReduces.
    draft_kernels = [kernel for kernel in kernels if kernel.occurrence_key[-1].startswith("draft0.")]
    assert not any(
        symbol in {"hcom_reduceScatter_", "PadV3"}
        or kernel.occurrence_key[-1].endswith((".sp_gather", ".sp_shard", ".sp_output_gather"))
        for kernel in draft_kernels
        for symbol in kernel.abi_binding.device_kernel_expansion
    )
    expected_allreduce = "hcom_allReduce_AicpuKernel" if hw == _A5 else "hcom_allReduce_"
    draft_body_allreduces = [
        kernel for kernel in draft_kernels
        if ".s0.l" in kernel.occurrence_key[-1]
        and expected_allreduce in kernel.abi_binding.device_kernel_expansion
    ]
    assert len(draft_body_allreduces) == _SWA_DRAFT_TP_ALLREDUCE_COUNT

    # The old 32-count expectation recomputed the end-layer tap. The
    # fifth boundary is final.attn_res_fwd itself, already in the target.
    _check_materialized_taps(graph, kernels, sequence_parallel=True)


def test_swa_materialized_taps_feed_the_replicated_context_without_sp() -> None:
    case = _k31_case(
        _A3, quant="bf16", kv_cache_dtype="int8", dcp=_DCP4, sp=False, enable_flashcomm1=False,
        spec_method="dspark", draft_model=_SWA_DRAFT,
        mtp_proposal_tokens=_SWA_PROPOSALS, mtp_acceptance_length=_SWA_ACCEPTANCE,
    )
    _, graph, _, kernels = _compile_model(case)
    _check_materialized_taps(graph, kernels, sequence_parallel=False)


@pytest.mark.parametrize(("sp", "proposals"), [(False, _SWA_PROPOSALS), (True, _SWA_PROPOSALS), (True, 6)])
def test_swa_pipeline_sends_only_captures_before_the_partition(sp: bool, proposals: int) -> None:
    case = _k31_case(
        _A3, quant="bf16", kv_cache_dtype="int8", dcp=_DCP4, pp=4, sp=sp, enable_flashcomm1=sp,
        spec_method="dspark", draft_model=_SWA_DRAFT,
        mtp_proposal_tokens=proposals, mtp_acceptance_length=_SWA_ACCEPTANCE,
    )
    _, graph, plan, _ = _compile_model(case)
    nodes = {n.op_id: n for n in graph.nodes_by_rank[0][1]}
    # Partition [4, 3, 3, 3] puts the cut at 10. The receiving stage owns
    # the layer-10 input capture, while layer 9 has exactly one PP sender.
    previous = nodes["s2.l9.aux_attn_res"]
    current = nodes["s3.l10.aux_attn_res"]
    assert current.stage == previous.stage + 1
    transfers = [n for n in nodes.values() if n.semantic_kind == "pp_p2p" and n.op_id.startswith("s3.aux_")]
    send, = transfers
    rows, width = proposals + 1, case.model.hidden_size
    size = rows * width * 2
    assert send.sharding.wire_bytes.value == (size if sp else size // _TP4)
    assert send.stage == previous.stage
    assert send.logical_outputs[0].logical_bytes == send.sharding.wire_bytes.value
    if sp:
        assert nodes["s2.aux_9_gather"].input_producers == ((0, previous.op_id, "materialized"),)
        assert send.op_id == "s3.aux_9"
    else:
        assert send.input_producers == ((0, previous.op_id, "materialized"),)
        assert nodes["s3.aux_9"].logical_outputs[0].shape == (rows, width)
    launches = {k.occurrence_key[-1]: k for _, ks in plan.kernels_by_rank for k in ks}
    pack = launches["exit.aux_pack" if sp else "draft0.aux_pack"]
    assert len(pack.input_ports) == _DRAFT_LAYERS + int(sp)
    assert pack.input_ports[int(sp) + 1].producer_op_id == current.op_id
    assert launches["draft0.context_features"].input_ports[0].logical_shape == (rows, _DRAFT_LAYERS * width)


def _check_materialized_taps(
    graph: LogicalModelGraph, kernels: tuple[PhysicalKernelOp, ...], *, sequence_parallel: bool,
) -> None:
    launches = {k.occurrence_key[-1]: k for k in kernels}
    nodes = {n.op_id: n for n in graph.nodes_by_rank[0][1]}
    rows, hidden = nodes["final.attn_res_fwd"].logical_outputs[0].shape
    full_rows = _SWA_PROPOSALS + 1
    assert rows == (full_rows // _TP4 if sequence_parallel else full_rows)
    boundaries = tuple(range(_K31_LAYERS - _DRAFT_LAYERS + 1, _K31_LAYERS))
    targets = [k for k in kernels if "AttnResFwd" in k.abi_binding.device_kernel_expansion]
    assert len(targets) == 2 * _K31_LAYERS + 1 + len(boundaries)
    expected = []
    for idx in boundaries:
        op = f"s0.l{idx}.aux_attn_res"
        expected.append((op, "materialized"))
        tap = launches[op]
        assert tap.spec.kind == "hyper_conn"
        history = tap.spec.attn_res.value
        assert history.save_materialized and not history.fuse_add and not history.output_norm
        assert history.valid_history == 1 and history.capacity == 2
        assert nodes[op].input_producers == ((0, f"s0.l{idx}.attention.attn_res_fwd", "prefix_out"),)
        assert {o.port_name for o in tap.output_ports} == {"hidden_states", "prefix_out", "materialized"}
        assert not nodes[op].state_aliases
    final = ("final.attn_res_fwd", "hidden_states")
    expected.append(final)
    if sequence_parallel:
        expected.insert(0, final)
    pack = launches["exit.aux_pack" if sequence_parallel else "draft0.aux_pack"]
    assert [(p.producer_op_id, p.producer_port_name) for p in pack.input_ports] == expected
    assert pack.abi_binding.abi_verification_basis == "caller_unverified"
    assert len(pack.inputs) == len(expected)
    assert sum(p.payload_bytes for p in pack.input_ports) == pack.output_ports[0].payload_bytes
    with pytest.raises(ModelingError, match="invalid_variadic_concat"):
        replace(pack, inputs=pack.inputs[:2], input_ports=pack.input_ports[:2])
    projection = launches["draft0.context_features"].input_ports[0]
    assert projection.logical_shape == (full_rows, _DRAFT_LAYERS * hidden)
    if sequence_parallel:
        gather = launches["exit.sp_close_allgather"]
        assert gather.output_ports[0].logical_shape == (full_rows, len(expected) * hidden)
        assert gather.input_ports[0].producer_op_id == pack.occurrence_key[-1]
        assert launches[projection.producer_op_id].input_ports[0].producer_op_id == gather.occurrence_key[-1]
    else:
        assert "exit.sp_close_allgather" not in launches
        assert projection.producer_op_id == pack.occurrence_key[-1]


def test_swa_context_and_query_share_distinct_key_value_planes() -> None:
    scenario = resolve_pred_scenario(
        "kimi-k3.1", _A3, layers=_K31_LAYERS, tp=_TP4, ep=_EP4, dcp=_DCP4, admission_mode=_PROBE,
        prompt_tokens=_PROMPT_TOKENS, output_tokens=_OUTPUT_TOKENS, graph_capture_mode="none",
        quant="bf16", kv_cache_dtype="int8", sp=True, enable_flashcomm1=True,
        spec_method="dspark", draft_model=_SWA_DRAFT,
        mtp_proposal_tokens=_SWA_PROPOSALS, mtp_acceptance_length=_SWA_ACCEPTANCE,
    )
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=_PROMPT_TOKENS)))
    graph = compiled.verified_program.graph
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    _check_swa_bank(graph, plan.kernels_by_rank[0][1])

    rank, nodes = graph.nodes_by_rank[0]
    store = next(n for n in nodes if n.op_id == "draft0.s0.l0.kv_cache_store")
    # Even swapping both declarations must not turn a V read into a K
    # read. The consumer has an independent directed input declaration.
    swapped = replace(
        store, ports=replace(store.ports, kv_ports=store.ports.kv_ports[::-1]),
        state_aliases=store.state_aliases[::-1],
    )
    trial = replace(graph, nodes_by_rank=(
        (rank, tuple(swapped if n is store else n for n in nodes)), *graph.nodes_by_rank[1:],
    ))
    with pytest.raises(ModelingError, match="kv_consumer_producer_plane_mismatch|conflicting_kv_output_plane"):
        admit_logical_graph(trial, compiled.source_ledger, materialized_boundary=True)


def _check_swa_bank(graph: LogicalModelGraph, kernels: tuple[PhysicalKernelOp, ...]) -> None:
    nodes = {n.op_id: n for n in graph.nodes_by_rank[0][1]}
    launches = {k.occurrence_key[-1]: k for k in kernels}
    rows = _SWA_PROPOSALS + 1
    local, width = 4, 64
    size = local * width * 2
    rope = launches["draft0.context_k_rope"]
    assert rope.input_ports[0].logical_shape == (_DRAFT_LAYERS * rows, local, width)
    assert set(rope.data_deps) == {f"draft0.context_kv{i}.k_copy" for i in range(_DRAFT_LAYERS)}
    for layer in range(_DRAFT_LAYERS):
        context, body = f"draft0.context_kv{layer}", f"draft0.s0.l{layer}"
        copy = nodes[f"{context}.k_copy"]
        assert copy.ports.target_layout.value.offset == layer * rows * local * width
        work = copy.execution.lowering.resource_work.value
        assert work.hbm_read_bytes == work.hbm_write_bytes == rows * size
        initial, update = nodes[f"{context}.kv_scatter"], nodes[f"{body}.kv_cache_store"]
        for first, second, read in zip(initial.state_aliases, update.state_aliases,
                                       nodes[f"{body}.attn"].port_geometries, strict=True):
            assert first.output_state == second.input_state
            assert first.backing_pool_id == second.backing_pool_id == read.geometry.allocated_storage.pool_id
        assert len({a.backing_pool_id for a in update.state_aliases}) == 2
        for node, active in ((initial, rows), (update, _SWA_PROPOSALS)):
            writer = launches[node.op_id]
            spec = writer.spec
            assert spec.kind == "cache_commit" and spec.source_dtype == spec.cache_dtype == "bf16"
            assert spec.tokens == active and spec.row_bytes == 2 * size
            key, value, k_page, v_page, slots = writer.input_ports
            assert key.logical_shape == value.logical_shape == (active, local, width)
            assert slots.logical_shape == (active,) and k_page.producer_op_id != v_page.producer_op_id
            assert kernel_work_totals(writer) == (0, 0)
            for broken in (
                replace(writer, spec=replace(spec, row_bytes=size)),
                replace(writer, input_ports=(key, value, k_page, replace(v_page, producer_op_id=k_page.producer_op_id), slots)),
            ):
                with pytest.raises(ModelingError, match="gqa_writer_scatter"):
                    kernel_work_totals(broken)
        attn = launches[f"{body}.attn"]
        assert [p.producer_port_name for p in attn.input_ports[1:]] == ["output", "out_v"]
        assert all(p.producer_op_id == update.op_id for p in attn.input_ports[1:])


def _check_draft_writers(graph: LogicalModelGraph, kernels: tuple[PhysicalKernelOp, ...], *, flash: bool) -> None:
    """One verifier prefix and one query block advance the same layer's cache twice."""
    nodes = {node.op_id: node for node in graph.nodes_by_rank[0][1]}
    launches = {kernel.occurrence_key[-1]: kernel for kernel in kernels}
    for layer in range(_DRAFT_LAYERS):
        aliases = []
        query = f"draft0.s0.l{layer}"
        for prefix, rows in ((f"draft0.context_kv{layer}", _PREVIEW_BLOCK_SIZE), (query, _PREVIEW_PROPOSALS)):
            op = f"{prefix}.mla_prolog_v3"
            projection = nodes[op]
            prolog = launches[op]
            assert prolog.spec.kind == "attention" and prolog.spec.query_tokens == rows
            assert not prolog.spec.prolog.value.emit_query_norm_out
            assert {p.port_name: p.logical_shape for p in prolog.output_ports[-2:]} == {
                "kv_cache_ref": (rows, 1, _KV_LORA_RANK),
                "kr_cache_ref": (rows, 1, _QK_ROPE_DIM),
            }
            writer = nodes[f"{prefix}.kv_scatter"] if flash else projection
            alias, = writer.state_aliases
            assert alias.input_state.native_layer_id == Slot.of(layer)
            aliases.append(alias)
            if flash:
                assert not projection.state_aliases
                _check_flash_scatter(launches[writer.op_id], rows)

        context_alias, query_alias = aliases
        assert context_alias.output_state == query_alias.input_state
        attention = launches[f"{query}.attn"]
        spec = attention.spec
        assert spec.kind == "attention" and spec.num_q_heads == (_LOCAL_HEADS_TP1 if flash else _PADDED_HEADS_TP4)
        assert spec.sequences == ((_PREVIEW_PROPOSALS, _PROMPT_TOKENS + _PREVIEW_PROPOSALS),)
        assert spec.paged.value.page_size == 128
        if flash:
            assert attention.abi_binding.device_kernel_expansion == ("FlashMla",)
            q, cache, table, lengths = attention.input_ports
            assert q.logical_shape == (_PREVIEW_PROPOSALS, _LOCAL_HEADS_TP1, _KV_LORA_RANK + _QK_ROPE_DIM)
            assert cache.logical_shape == nodes[f"{query}.attn"].port_geometries[0].geometry.allocated_storage.pool_dims
            assert table.dtype == lengths.dtype == "int32" and table.logical_shape == (1, 33)
            assert lengths.logical_shape == (1,)
        else:
            assert attention.abi_binding.device_kernel_expansion == ("FusedInferAttentionScore",)
            assert {p.producer_port_name for p in attention.input_ports} >= {"kv_cache_ref", "kr_cache_ref"}
        expand = launches[f"{query}.v_expand"]
        weight = next(p for p in expand.input_ports if p.port_name == "weight")
        assert weight.logical_shape[0] == (_LOCAL_HEADS_TP1 if flash else _LOCAL_HEADS_TP4)


def _check_flash_scatter(scatter: PhysicalKernelOp, rows: int) -> None:
    spec = scatter.spec
    assert spec.kind == "cache_commit" and spec.tokens == rows
    assert spec.row_bytes == (_KV_LORA_RANK + _QK_ROPE_DIM) * 2
    latent, rope, page, rope_page, slots = scatter.input_ports
    assert slots.logical_shape == (rows,)
    assert latent.payload_bytes + rope.payload_bytes == rows * spec.row_bytes
    assert kernel_work_totals(scatter) == (0, 0)  # Two addressed copies, no conversion.
    for broken in (
        replace(scatter, spec=replace(spec, row_bytes=_KV_LORA_RANK * 2)),
        replace(scatter, input_ports=(latent, replace(rope, producer_port_name="query_rope_out"), page, rope_page, slots)),
    ):
        with pytest.raises(ModelingError, match="mla_writer_scatter"):
            kernel_work_totals(broken)


def test_dspark_preview_mla_body_prolog_v3_head_padding_and_27_attnres():
    case = _k31_case(
        _A3, quant="bf16", sp=True, enable_flashcomm1=True,
        spec_method="dspark", draft_model=_MLA_PREVIEW,
        mtp_proposal_tokens=_PREVIEW_PROPOSALS, mtp_acceptance_length=_PREVIEW_ACCEPTANCE,
    )
    _, graph, _, kernels = _compile_model(case)
    _check_draft_writers(graph, kernels, flash=False)
    op_ids = {kernel.occurrence_key[-1] for kernel in kernels}
    symbols = Counter(symbol for kernel in kernels for symbol in kernel.abi_binding.device_kernel_expansion)

    assert "draft0.main_norm" in op_ids
    assert "draft0.context_norm" not in op_ids
    assert symbols["AttnResFwd"] == _TARGET_ATTNRES_COUNT
    assert symbols["MlaPrologV3"] == _PREVIEW_PROLOG_COUNT

    for layer in range(_DRAFT_LAYERS):
        prefix = f"draft0.s0.l{layer}"
        prolog, = (
            k for k in kernels if k.occurrence_key[-1].startswith(f"{prefix}.")
            and k.spec.kind == "attention" and k.spec.variant == "mla_prolog"
        )
        assert prolog.abi_binding.device_kernel_expansion == ("MlaPrologV3",)
        assert prolog.spec.num_q_heads == _PADDED_HEADS_TP4
        q_nope_slice = next(
            kernel for kernel in kernels
            if kernel.occurrence_key[-1] == f"{prefix}.q_nope_slice.affine.before.query_out.0"
        )
        q_rope_slice = next(
            kernel for kernel in kernels
            if kernel.occurrence_key[-1] == f"{prefix}.q_rope_slice.affine.before.query_rope_out.0"
        )
        q_rope_pad = next(kernel for kernel in kernels if kernel.occurrence_key[-1] == f"{prefix}.q_rope_pad")
        q_nope_pad = next(kernel for kernel in kernels if kernel.occurrence_key[-1] == f"{prefix}.q_nope_pad")
        assert q_nope_slice.abi_binding.device_kernel_expansion == ("Slice",)
        assert q_nope_slice.spec.affine_transfer.present
        assert q_nope_slice.output_ports[0].logical_shape[1:] == (_LOCAL_HEADS_TP4, _KV_LORA_RANK)
        assert q_rope_slice.abi_binding.device_kernel_expansion == ("Slice",)
        assert q_rope_slice.spec.affine_transfer.present
        assert q_rope_slice.output_ports[0].logical_shape[1:] == (_LOCAL_HEADS_TP4, _QK_ROPE_DIM)
        assert "PadV3" in q_rope_pad.abi_binding.device_kernel_expansion
        assert q_rope_pad.output_ports[0].logical_shape[1:] == (_PADDED_HEADS_TP4, _QK_ROPE_DIM)
        assert "PadV3" in q_nope_pad.abi_binding.device_kernel_expansion
        assert q_nope_pad.output_ports[0].logical_shape[1:] == (_PADDED_HEADS_TP4, _KV_LORA_RANK)
        assert f"{prefix}.qkv_a" not in op_ids
        assert f"{prefix}.q_b" not in op_ids


@pytest.mark.case_timeout(45)
def test_dspark_a5_tp1_mla_body_prolog_v3_with_staging_scatter_and_slice_only():
    case = _k31_case(
        _A5, quant="w4a8_mxfp", kv_cache_dtype="bf16", tp=1, dp=4, ep=4, enable_force_eplb=False,
        spec_method="dspark", draft_model=_MLA_PREVIEW,
        mtp_proposal_tokens=_PREVIEW_PROPOSALS, mtp_acceptance_length=_PREVIEW_ACCEPTANCE,
    )
    _, graph, _, kernels = _compile_model(case)
    _check_draft_writers(graph, kernels, flash=True)
    op_ids = {kernel.occurrence_key[-1] for kernel in kernels}
    symbols = Counter(symbol for kernel in kernels for symbol in kernel.abi_binding.device_kernel_expansion)

    assert symbols["MlaPrologV3"] == _A5_MLA_PROLOG_COUNT
    assert symbols["ScatterPaKvCache"] == _A5_MLA_SCATTER_COUNT
    assert symbols["AttnResFwd"] == _TARGET_ATTNRES_COUNT

    for layer in range(_DRAFT_LAYERS):
        prefix = f"draft0.s0.l{layer}"
        prolog, = (
            k for k in kernels if k.occurrence_key[-1].startswith(f"{prefix}.")
            and k.spec.kind == "attention" and k.spec.variant == "mla_prolog"
        )
        assert prolog.abi_binding.device_kernel_expansion == ("MlaPrologV3",)
        assert prolog.spec.num_q_heads == _PADDED_HEADS_TP1
        scatter = next(kernel for kernel in kernels if kernel.occurrence_key[-1] == f"{prefix}.kv_scatter")
        assert scatter.abi_binding.device_kernel_expansion == ("ScatterPaKvCache",)
        q_nope_slice = next(
            kernel for kernel in kernels
            if kernel.occurrence_key[-1] == f"{prefix}.q_nope_slice.affine.before.query_out.0"
        )
        q_rope_slice = next(
            kernel for kernel in kernels
            if kernel.occurrence_key[-1] == f"{prefix}.q_rope_slice.affine.before.query_rope_out.0"
        )
        assert q_nope_slice.abi_binding.device_kernel_expansion == ("Slice",)
        assert q_nope_slice.spec.affine_transfer.present
        assert q_nope_slice.output_ports[0].logical_shape[1:] == (_LOCAL_HEADS_TP1, _KV_LORA_RANK)
        assert q_rope_slice.abi_binding.device_kernel_expansion == ("Slice",)
        assert q_rope_slice.spec.affine_transfer.present
        assert q_rope_slice.output_ports[0].logical_shape[1:] == (_LOCAL_HEADS_TP1, _QK_ROPE_DIM)
        assert f"{prefix}.q_nope_pad" not in op_ids
        assert f"{prefix}.q_rope_pad" not in op_ids


def test_draft_geometry_does_not_copy_target_mla_output_gate_onto_dspark():
    target = _k31_case(_A3, quant="bf16").model
    gated_layers = tuple(
        replace(layer, mla_output_gate=True, mla_use_nope=True)
        if layer.attention == "mla" else layer
        for layer in target.layer_plans
    )
    gated_target = replace(target, layer_plans=gated_layers)
    dspark_draft = DraftSpec(
        kind="dspark", layers=_DRAFT_LAYERS, hidden_size=target.hidden_size,
        intermediate_size=target.intermediate_size,
        num_heads=_PREVIEW_HEADS, num_kv_heads=1, head_dim=192,
        q_width=_PREVIEW_HEADS * 192, kv_width=_KV_LORA_RANK + _QK_ROPE_DIM,
        q_lora_rank=1536, kv_lora_rank=_KV_LORA_RANK,
        qk_nope_head_dim=128, qk_rope_head_dim=_QK_ROPE_DIM, v_head_dim=128,
        attention_kind="mla", mla_variant="latent_mla",
        independent_context=True, context_projection_mode="mla_prolog",
    )
    dspark_plans = native_draft_layer_plans(gated_target, dspark_draft)
    assert all(not plan.mla_output_gate and not plan.mla_use_nope for plan in dspark_plans)

    mtp_draft = replace(dspark_draft, kind="mtp", independent_context=False, context_projection_mode="none")
    mtp_plans = native_draft_layer_plans(gated_target, mtp_draft)
    assert all(plan.mla_output_gate for plan in mtp_plans)


def test_markov_sampling_masked_fill_abi_sealed_across_a3_and_a5():
    registry = resolve_abi_registry()
    for arch in ("A3", "A5"):
        entries = registry.lookup("aclnnInplaceMaskedFillScalar", arch)
        assert entries
        assert any(
            entry.device_kernel_expansion == ("MaskedFill",)
            and "draft" in entry.allowed_model_scopes
            and ("self:bf16:ND:dense::none", "mask:bool:ND:dense::none") in entry.dtype_tuple
            and ("self:bf16:ND",) in entry.allowed_output_tuples
            for entry in entries
        )


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_npu_k31_dspark_markov_sampling_and_plan_on_live_sku() -> None:
    import torch
    import torch_npu
    from mindie_agent.contracts.stage_e_admission import STAGE_E_ACTIVE_SKUS

    torch_npu.npu.set_device(0)
    sku = torch_npu.npu.get_device_name(0)
    assert sku in STAGE_E_ACTIVE_SKUS
    dev = torch.device("npu:0")
    logits = torch.tensor([[0.1, 2.5, 1.3, 0.4]], device=dev, dtype=torch.float32)
    banned = torch.ne(torch.tensor([[0, 1, 0, 0]], device=dev, dtype=torch.int32), 0)
    masked = logits.masked_fill(banned, float("-inf"))
    selected = torch.argmax(masked, dim=-1)
    torch_npu.npu.synchronize()
    assert selected.cpu().tolist() == [2]

    case = compose_pred_case("kimi-k3.1", sku, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 4, "dp": 1, "ep": 4,
        "quant": "bf16", "kv_cache_dtype": "bf16", "indexer_kv_dtype": "int8",
        "spec_method": "dspark", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2,
        "graph_capture_mode": "none", "prompt_tokens": 512, "output_tokens": 8,
    })
    request = StepRequest("decode", tokens=4, context=512, sequences=1, scope="model", admission_mode=_PROBE)
    ev = evaluate_pred_step(case, request)
    assert isinstance(ev, PredStepEvaluation)
    ev.physical_plan.validate_executable_abis()
    assert ev.physical_plan.hardware_env.canonical_sku == sku and ev.step_time_ms > 0.0
    kernels = ev.physical_plan.kernels_by_rank[0][1]
    assert any(k.occurrence_key[-1].startswith("draft0.") for k in kernels)
    assert all(k.family != "elementwise_generic" for k in kernels)
