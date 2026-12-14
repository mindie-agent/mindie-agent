# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock SSA/typed-policy migration regressions for ``frontend/iteration.py``."""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.feature_plan import (
    DiffusionExecutionPolicy,
    EngineFeatureEssenceIR,
    SpeculativeExecutionPolicy,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import RequestTokenCount, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpRecurrentContract
from mindie_agent.sim.ir.op_extended_contracts import RewriteExecutionDeclaration
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.iteration import (
    _append_non_neural_ngram_propose_logical,
    _async_recover_ssm_commit,
    _emit_layer_publish_barriers_logical,
    _has_following_speculative_draft_logical,
    _is_non_neural_spec,
    _LayerPublicationLogical,
    _recover_ssm_active,
    _resolve_semantic_context,
    _spec_method,
    bind_recover_ssm_commits_logical,
)
from mindie_agent.sim.prediction.operators.recurrent.leaf import (
    ASYNC_COMMIT_STREAM,
    COMMIT_INTENT_STAGE,
)
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import RuntimeSpeculativeInput, RuntimeStackContext, Software
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from scripts.ci.check_sim_feature_truth import source_findings
from scripts.ci.sim._arch_governance_ratchet import _scan_ag025

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"

_STATE_HEADS = 16
_STATE_DK = 128
_STATE_DV = 128
_SPEC_PROPOSALS = 3
_SPEC_VERIFY_QLEN = 1 + _SPEC_PROPOSALS
_SPEC_ACCEPTED = 2
_CONTEXT_256 = 256
_CONTEXT_512 = 512
_PROMPT_LOOKUP_MIN = 3
_PROMPT_LOOKUP_MAX = 5
_LAYERS_4 = 4
_DECODE_BATCH_4 = 4
_OUTPUT_TOKENS_48 = 48
_MTP_ACCEPTANCE_2 = 2.0
_EXPECTED_AG025_SHAPES = 0
_EXPECTED_AG025_OPSPECS = 0
_EXPECTED_RTMETA_COUNT = 0
_EXPECTED_PUBLISH_BARRIERS_4L = 3


def _pending_commit_intent(
    *,
    op_id: str,
    dep: str,
    layer: int,
    family_kind: str,
    requests: tuple[str, ...],
) -> LogicalOpNode:
    shape = (len(requests), _STATE_HEADS, _STATE_DK, _STATE_DV)
    state_bytes = len(requests) * _STATE_HEADS * _STATE_DK * _STATE_DV * 2
    return LogicalOpNode(
        op_id=op_id,
        semantic_kind="elementwise",
        layer_idx=layer,
        role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", shape, DTypeCode.BF16, state_bytes),),
        data_deps=(dep,),
        control_deps=(),
        quant_role="vector",
        stage=0,
        requests=requests,
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(PortName("state"), data_version=Slot.of(f"layer{layer}:v0")),),
        ),
        execution=OpExecutionContract(
            recurrent=OpRecurrentContract(
                state_contract=Slot.of(COMMIT_INTENT_STAGE),
                recurrent_attention_kind=Slot.of("kda" if family_kind == "kda" else "gdn"),
                dk=Slot.of(_STATE_DK),
                dv=Slot.of(_STATE_DV),
            ),
            rewrite=Slot.of(RewriteExecutionDeclaration(owner_id=Slot.of(NodeId(f"layer{layer}")))),
        ),
    )


@pytest.mark.parametrize(("family_kind", "barrier_stream"), [
    ("kda", ""),
    ("gdn", ASYNC_COMMIT_STREAM),
])
def test_emit_layer_publish_barriers_uses_barrier_op_contract(
    family_kind: str,
    barrier_stream: str,
) -> None:
    requests = ("req0", "req1")
    intent = _pending_commit_intent(
        op_id="s0.l0.recover_ssm_commit",
        dep="s0.l0.recurrent_scan0",
        layer=0,
        family_kind=family_kind,
        requests=requests,
    )
    selected = (
        RequestTokenCount("req0", _SPEC_ACCEPTED),
        RequestTokenCount("req1", 1),
    )
    state_in = (TensorGeometry(PortName("state"), data_version=Slot.of("layer0:v0")),)
    state_out = (TensorGeometry(PortName("state"), data_version=Slot.of("layer0:v1")),)
    publication = _LayerPublicationLogical(
        intent=intent,
        owner="layer0",
        lengths=(_SPEC_VERIFY_QLEN, _SPEC_VERIFY_QLEN),
        selected=selected,
        state_inputs=state_in,
        state_outputs=state_out,
    )
    deps = ("s0.recover_ssm_commit",)

    (barrier,) = _emit_layer_publish_barriers_logical(
        (publication,),
        family_kind=family_kind,
        phys_dep_tuple=deps,
        barrier_stream=barrier_stream,
    )

    assert barrier.op_id == "s0.l0.recover_ssm_commit"
    assert barrier.semantic_kind == "barrier"
    assert barrier.logical_outputs[0].dtype == DTypeCode.INT32
    assert barrier.logical_outputs[0].shape == (len(selected),)
    assert barrier.stream == barrier_stream
    assert barrier.source_boundary == ""
    assert barrier.data_deps == deps
    assert barrier.control_deps == deps
    assert not barrier.execution.lowering.resource_work.present
    assert barrier.ports.component_exit == Slot.of(True)
    assert barrier.ports.control_edges == Slot.of((ControlEdgeRecord(NodeId("s0.recover_ssm_commit")),))
    assert barrier.ports.tensor_inputs == state_in
    assert barrier.ports.tensor_outputs == state_out
    assert barrier.execution.recurrent.state_contract == Slot.of("state_publish")
    assert barrier.execution.recurrent.recurrent_attention_kind == Slot.of(family_kind)
    assert barrier.execution.rewrite.value.owner_id == Slot.of(NodeId("layer0"))
    assert barrier.execution.rewrite.value.state_effect == Slot.of(True)
    assert barrier.execution.token_work.selected_tokens_by_request == selected


def test_typed_speculative_and_diffusion_policies_short_circuit_metadata() -> None:
    assert not _recover_ssm_active(None)
    assert not _recover_ssm_active(
        Software(recover_ssm=False, speculative_input=RuntimeSpeculativeInput(async_recover_ssm_commit=True)),
    )
    assert _recover_ssm_active(Software(recover_ssm=True))

    typed_recover_rt = Software(
        recover_ssm=False,
        engine_feature_essence=Slot.of(
            EngineFeatureEssenceIR(
                speculative=SpeculativeExecutionPolicy(
                    method="mtp",
                    draft_mode="mtp",
                    num_speculative_tokens=_SPEC_PROPOSALS,
                    acceptance_mode="uniform_geometric",
                    recover_recurrent_state_enabled=True,
                    cube_speculative_verify=True,
                ),
            )
        ),
    )
    assert _recover_ssm_active(typed_recover_rt)
    assert _async_recover_ssm_commit(typed_recover_rt)
    assert not _async_recover_ssm_commit(None)
    assert not _async_recover_ssm_commit(Software())
    assert _async_recover_ssm_commit(
        Software(speculative_input=RuntimeSpeculativeInput(async_recover_ssm_commit=True)),
    )

    assert _spec_method(typed_recover_rt) == "mtp"
    assert not _is_non_neural_spec(typed_recover_rt)

    typed_disabled_rt = Software(
        speculative_input=RuntimeSpeculativeInput(spec_method="mtp"),
        engine_feature_essence=Slot.of(
            EngineFeatureEssenceIR(
                speculative=SpeculativeExecutionPolicy(method="none", draft_mode="none"),
            )
        ),
    )
    assert _spec_method(typed_disabled_rt) == "none"

    typed_ngram_rt = Software(
        engine_feature_essence=Slot.of(
            EngineFeatureEssenceIR(
                speculative=SpeculativeExecutionPolicy(
                    method="ngram",
                    draft_mode="ngram",
                    num_speculative_tokens=_SPEC_PROPOSALS,
                    acceptance_mode="uniform_geometric",
                    prompt_lookup_min_max=(_PROMPT_LOOKUP_MIN, _PROMPT_LOOKUP_MAX),
                ),
            )
        ),
    )
    assert _spec_method(typed_ngram_rt) == "ngram"
    assert _is_non_neural_spec(typed_ngram_rt)

    intent = _pending_commit_intent(
        op_id="s0.l0.recover_ssm_commit",
        dep="s0.l0.recurrent_scan0",
        layer=0,
        family_kind="kda",
        requests=("req0",),
    )
    view = RequestView.create(
        "req0", _SPEC_VERIFY_QLEN, _CONTEXT_256, True, "decode",
        draft_proposal_tokens=_SPEC_PROPOSALS, draft_advanced_tokens=_SPEC_ACCEPTED,
    )
    assert not _has_following_speculative_draft_logical((intent,), (view,), typed_ngram_rt)
    assert _has_following_speculative_draft_logical((intent,), (view,), typed_recover_rt)

    committed = LogicalOpNode(
        op_id="token_commit", semantic_kind="barrier", layer_idx=-1, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (1,), DTypeCode.INT32, 4),),
        data_deps=("accept",), control_deps=(), quant_role="barrier", stage=0, requests=("req0",),
    )
    gpu_ops = _append_non_neural_ngram_propose_logical(
        (committed,),
        spec_method="ngram",
        declared_runtime=typed_ngram_rt,
        runtime=typed_ngram_rt,
        committed=committed,
        ngram_propose_views=(view,),
        next_proposal_widths={"req0": _SPEC_PROPOSALS},
        mode="decode",
    )
    assert [op.op_id for op in gpu_ops] == ["token_commit", "ngram_gpu_scan", "ngram_gpu_propose"]
    assert gpu_ops[1].execution.speculation.prompt_lookup_min == Slot.of(_PROMPT_LOOKUP_MIN)
    assert gpu_ops[1].execution.speculation.prompt_lookup_max == Slot.of(_PROMPT_LOOKUP_MAX)
    assert gpu_ops[2].execution.speculation.prompt_lookup_min == Slot.of(_PROMPT_LOOKUP_MIN)
    assert gpu_ops[2].execution.speculation.prompt_lookup_max == Slot.of(_PROMPT_LOOKUP_MAX)

    host_ngram_rt = Software(
        stack_context=RuntimeStackContext(model_runner_v2=Slot.of(False)),
        engine_feature_essence=typed_ngram_rt.engine_feature_essence,
    )
    host_ops = _append_non_neural_ngram_propose_logical(
        (committed,),
        spec_method="ngram",
        declared_runtime=host_ngram_rt,
        runtime=host_ngram_rt,
        committed=committed,
        ngram_propose_views=(view,),
        next_proposal_widths={"req0": _SPEC_PROPOSALS},
        mode="decode",
    )
    assert [op.op_id for op in host_ops] == ["token_commit"]
    assert host_ops[0].execution.speculation.ngram_speculator == Slot.of("NgramHostSpeculator")
    assert host_ops[0].execution.speculation.prompt_lookup_min == Slot.of(_PROMPT_LOOKUP_MIN)
    assert host_ops[0].execution.speculation.prompt_lookup_max == Slot.of(_PROMPT_LOOKUP_MAX)

    model = load_model("glm-5.3-flash")
    dit_rt = Software(
        engine_feature_essence=Slot.of(
            EngineFeatureEssenceIR(diffusion=DiffusionExecutionPolicy(enabled=True))
        ),
    )
    assert _resolve_semantic_context(model, dit_rt) == ("diffusion-native", "diffusion")
    assert _resolve_semantic_context(model, Software()) == ("", "target")


def test_path_b_retained_kda_and_gdn_commit_kernels_preserve_4d_shapes_and_bindings() -> None:
    machine = compose_case(
        "glm-5.3-flash", _A5, options={"admission_mode": _PROBE, "layers": 1, "quant": "bf16"},
    ).machine
    view = RequestView.create(
        "req0", _SPEC_VERIFY_QLEN, _CONTEXT_256, True, "decode",
        draft_proposal_tokens=_SPEC_PROPOSALS, draft_advanced_tokens=_SPEC_ACCEPTED,
    )
    typed_async_rt = Software(
        recover_ssm=True,
        speculative_input=RuntimeSpeculativeInput(recover_ssm_readiness="shipping"),
        engine_feature_essence=Slot.of(
            EngineFeatureEssenceIR(
                speculative=SpeculativeExecutionPolicy(
                    method="mtp",
                    draft_mode="mtp",
                    num_speculative_tokens=_SPEC_PROPOSALS,
                    acceptance_mode="uniform_geometric",
                    recover_recurrent_state_enabled=True,
                    cube_speculative_verify=True,
                ),
            )
        ),
    )

    kda_intents = (
        _pending_commit_intent(
            op_id="s0.l0.recover_ssm_commit", dep="s0.l0.recurrent_scan0",
            layer=0, family_kind="kda", requests=("req0",),
        ),
        _pending_commit_intent(
            op_id="s0.l1.recover_ssm_commit", dep="s0.l1.recurrent_scan0",
            layer=1, family_kind="kda", requests=("req0",),
        ),
    )
    kda_bound = bind_recover_ssm_commits_logical(
        kda_intents,
        views=(view,),
        acceptance_events={"req0": "accept"},
        state_bindings={},
        runtime=typed_async_rt,
        machine=machine,
        shared_kda_launch=True,
    )
    kda_by_id = {op.op_id: op for op in kda_bound}
    assert set(kda_by_id) == {
        "s0.kda_prepare_commit_plan",
        "s0.kda_compact_conv_state",
        "s0.recover_ssm_commit",
        "s0.l0.recover_ssm_commit",
        "s0.l1.recover_ssm_commit",
    }
    plan_op = kda_by_id["s0.kda_prepare_commit_plan"]
    conv_op = kda_by_id["s0.kda_compact_conv_state"]
    commit_op = kda_by_id["s0.recover_ssm_commit"]
    assert plan_op.logical_outputs[0].shape == (1,)
    assert plan_op.execution.lowering.native_kind.value.value == "_prepare_commit_plan_kernel"
    assert plan_op.stream == ASYNC_COMMIT_STREAM
    assert len(conv_op.logical_outputs[0].shape) == 4
    assert conv_op.execution.lowering.native_kind.value.value == "_compact_conv_state_kernel"
    assert conv_op.stream == ASYNC_COMMIT_STREAM
    assert commit_op.logical_outputs[0].shape == (1, 2, _STATE_HEADS, _STATE_DV)
    assert commit_op.source_boundary == "kernel"
    assert commit_op.execution.lowering.active_aivs.present
    assert commit_op.execution.lowering.launched_blocks.present
    assert commit_op.execution.lowering.native_call.present
    assert commit_op.stream == ASYNC_COMMIT_STREAM
    for layer_id in ("s0.l0.recover_ssm_commit", "s0.l1.recover_ssm_commit"):
        pub = kda_by_id[layer_id]
        assert pub.semantic_kind == "barrier"
        assert pub.stream == ASYNC_COMMIT_STREAM
        assert not pub.execution.lowering.resource_work.present

    gdn_intents = (
        _pending_commit_intent(
            op_id="s0.l0.recover_ssm_commit", dep="s0.l0.recurrent_scan0",
            layer=0, family_kind="gdn", requests=("req0",),
        ),
        _pending_commit_intent(
            op_id="s0.l1.recover_ssm_commit", dep="s0.l1.recurrent_scan0",
            layer=1, family_kind="gdn", requests=("req0",),
        ),
    )
    gdn_bound = bind_recover_ssm_commits_logical(
        gdn_intents,
        views=(view,),
        acceptance_events={"req0": "accept"},
        state_bindings={},
        runtime=typed_async_rt,
        machine=machine,
    )
    gdn_by_id = {op.op_id: op for op in gdn_bound}
    gdn_commit = gdn_by_id["s0.recover_ssm_commit"]
    assert gdn_commit.logical_outputs[0].shape == (1, 2, _STATE_HEADS, _STATE_DV)
    assert gdn_commit.source_boundary == "kernel"
    assert gdn_commit.execution.lowering.active_aivs.present
    assert gdn_commit.execution.lowering.launched_blocks.present
    assert gdn_commit.execution.lowering.native_call.present
    assert gdn_commit.stream == ASYNC_COMMIT_STREAM
    assert gdn_by_id["s0.l0.recover_ssm_commit"].semantic_kind == "barrier"
    assert gdn_by_id["s0.l1.recover_ssm_commit"].semantic_kind == "barrier"


@pytest.mark.parametrize(("model_id", "sku", "options", "request_spec", "expected_barriers"), [
    (
        "glm-5.3-flash",
        _A5,
        {
            "admission_mode": _PROBE, "layers": _LAYERS_4, "quant": "w8a8_mxfp8",
            "dp": 2, "tp": 2, "ep": 4, "prompt_tokens": _CONTEXT_512,
            "output_tokens": _OUTPUT_TOKENS_48, "concurrency": _DECODE_BATCH_4,
            "spec_method": "mtp", "mtp_proposal_tokens": _SPEC_PROPOSALS,
            "mtp_acceptance_length": _MTP_ACCEPTANCE_2, "recover_ssm": True,
        },
        StepRequest("decode", _SPEC_VERIFY_QLEN, _CONTEXT_512, _DECODE_BATCH_4, scope="model", admission_mode=_PROBE),
        _EXPECTED_PUBLISH_BARRIERS_4L,
    ),
    (
        "kimi-k3.1",
        _A5,
        {
            "admission_mode": _PROBE, "layers": _LAYERS_4, "quant": "w8a8_mxfp8",
            "dp": 2, "tp": 2, "ep": 4, "prompt_tokens": _CONTEXT_512,
            "output_tokens": _OUTPUT_TOKENS_48, "concurrency": _DECODE_BATCH_4,
            "spec_method": "dspark", "mtp_proposal_tokens": _SPEC_PROPOSALS,
            "mtp_acceptance_length": _MTP_ACCEPTANCE_2, "recover_ssm": True,
        },
        StepRequest("decode", _SPEC_VERIFY_QLEN, _CONTEXT_512, _DECODE_BATCH_4, scope="model", admission_mode=_PROBE),
        _EXPECTED_PUBLISH_BARRIERS_4L,
    ),
    (
        "kimi-k3.1",
        _A3,
        {
            "admission_mode": _PROBE, "layers": _LAYERS_4, "quant": "bf16",
            "dp": 1, "tp": 2, "ep": 4, "pcp": 2, "prompt_tokens": _CONTEXT_512,
            "output_tokens": _OUTPUT_TOKENS_48, "concurrency": _DECODE_BATCH_4,
        },
        StepRequest("decode", 1, _CONTEXT_512, _DECODE_BATCH_4, scope="model", admission_mode=_PROBE),
        0,
    ),
    (
        "qwen3.6-35b-a3b",
        _A5,
        {
            "admission_mode": _PROBE, "layers": _LAYERS_4, "quant": "bf16",
            "dp": 1, "tp": 4, "ep": 4, "prompt_tokens": _CONTEXT_256,
            "output_tokens": _OUTPUT_TOKENS_48, "concurrency": 2,
            "spec_method": "ngram", "mtp_proposal_tokens": 2,
            "mtp_acceptance_length": _MTP_ACCEPTANCE_2, "recover_ssm": True,
            "prefix_cache_mode": "shared",
        },
        StepRequest("decode", _SPEC_PROPOSALS, _CONTEXT_256, 2, scope="model", admission_mode=_PROBE),
        _EXPECTED_PUBLISH_BARRIERS_4L,
    ),
])
def test_live_models_compile_and_conserve_work(
    model_id: str,
    sku: str,
    options: Mapping[str, SimulationAdmissionMode | bool | int | float | str],
    request_spec: StepRequest,
    expected_barriers: int,
) -> None:
    case = compose_case(model_id, sku, options=options)
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(request_spec)
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    conservation = plan.verify_work_conservation()
    assert conservation.present and conservation.value.is_clean
    barriers = [
        op for op in inv.logical_graphs[0]
        if op.execution.recurrent.state_contract == Slot.of("state_publish")
    ]
    assert len(barriers) == expected_barriers
    assert all(
        b.semantic_kind == "barrier"
        and not b.execution.lowering.resource_work.present
        and b.logical_outputs[0].logical_bytes == 0
        and b.logical_outputs[0].dtype == DTypeCode.INT32
        for b in barriers
    )


def test_iteration_ag025_and_rtmeta_ratchets_match_exact_path_a_b_split() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    target_rel = "mindie_agent/sim/prediction/frontend/iteration.py"
    shapes, opspecs = _scan_ag025(repo_root)
    shape_counts = Counter(item.path.as_posix() for item in shapes)
    op_counts = Counter(item.path.as_posix() for item in opspecs)
    assert (shape_counts[target_rel], op_counts[target_rel]) == (
        _EXPECTED_AG025_SHAPES,
        _EXPECTED_AG025_OPSPECS,
    )

    tree = ast.parse((repo_root / target_rel).read_text(encoding="utf-8"))
    f2_findings = [
        item for item in source_findings("prediction/frontend/iteration.py", tree, set(), frozenset())
        if item.rule == "F2"
    ]
    assert len(f2_findings) == _EXPECTED_RTMETA_COUNT
