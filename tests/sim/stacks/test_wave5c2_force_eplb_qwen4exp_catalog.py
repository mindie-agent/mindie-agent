# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 5C2-W11 public bridges and discriminating adverse controls."""
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise, product
from platform import machine

import pytest
from mindie_agent.contracts.ir.capability import QualificationContext
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.api import compose_case, evaluate_step
from mindie_agent.sim.catalog.fleet import (
    build_fleet_model,
    catalog_reduction_inventory,
    catalog_stage_word,
)
from mindie_agent.sim.catalog.glm import _glm_hybrid_plans
from mindie_agent.sim.catalog.obligation_deriver import verify_catalog_reduction
from mindie_agent.sim.catalog.parameter_obligations import (
    CatalogRoutedOccurrence,
    CatalogRoutingRank,
)
from mindie_agent.sim.compose import _resolve_model_spec
from mindie_agent.sim.hub.feature_resolver import (
    FeatureCompositionWitness,
    FeatureMechanismResolver,
    FeaturePredecessor,
    FeatureRequestOptions,
    PackedNibbleWrite,
    RationalErrorStep,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR, SequenceParallelPolicy
from mindie_agent.sim.ir.stack_protocol import AdapterEventIdentity, Qwen4ExpSyncEvidence
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.moe_communication import (
    CAPACITY_AND_WORLD_SIZE,
    DYNAMIC,
    MoeCommConfig,
)
from mindie_agent.sim.prediction.operators.moe_routing.leaf import select_moe_init_routing_tiling
from mindie_agent.sim.prediction.sharding.routing import (
    SourceForceEplb,
    independent_topk_peak,
    select_realization,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.stack import ManifestBinding
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.stacks.registry import RuntimeStackRegistry
from mindie_agent.sim.stacks.vllm_ascend import capability_catalog as ascend_catalog
from mindie_agent.sim.stacks.vllm_ascend.adapter import VllmAscendStackAdapter

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_A3 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_QWEN3 = "qwen3-30b-a3b"
_QWEN4 = "qwen3.8-flash-next"


def test_feature_composition_exact_rational_and_adverse_witnesses():
    case = compose_case(_QWEN3, _A3, options={"admission_mode": _PROBE, "layers": 1})
    env = CanonicalOriginSpine(case).resolve_environment(StepRequest("decode", context=16, admission_mode=_PROBE))
    pred = (
        FeaturePredecessor(0, 1, "data"), FeaturePredecessor(0, 1, "effect"),
        FeaturePredecessor(0, 1, "fifo"), FeaturePredecessor(1, 0, "arbitration", 1),
        FeaturePredecessor(1, 0, "credit", 2),
    )
    deliveries = ((0, 0, 0, 1), (0, 1, 0, 1))
    witness = FeatureCompositionWitness(
        initial_bound=(1, 3), grid=3,
        rational_steps=(RationalErrorStep(1, 0, 2, (1, 6)), RationalErrorStep(2, 1, 3, (4, 9))),
        expected_deliveries=deliveries, deliveries=deliveries[::-1],
        events=(0, 1), required_predecessors=pred, predecessors=pred[::-1],
        packed_writes=(PackedNibbleWrite(0, 1, False, 1), PackedNibbleWrite(1, 2, True, 33)),
    )

    def resolve(composition):
        return FeatureMechanismResolver().resolve(
            hw=env.hardware, weight_quant=env.checkpoint_quant, abi_snapshot=env.abi_snapshot,
            stack_policy=env.stack_policy, model=Slot.of(case.model), composition=Slot.of(composition),
            request=FeatureRequestOptions(sp=Override.of(True), enable_mlapo=Override.of(True), allow_rejected_plan=True),
        )

    plan = resolve(witness)
    assert plan.composition_bound.value == (8, 18)
    assert [(d.severity, d.rule) for d in plan.diagnostics if d.rule in {"MX-03", "MX-06"}] == [(0, "MX-03"), (1, "MX-06")]
    reverse = replace(witness, packed_writes=(PackedNibbleWrite(0, 2, True, 32), PackedNibbleWrite(32, 1, False, 33)))
    assert resolve(reverse).composition_bound == plan.composition_bound
    mutants = (
        (replace(witness, grid=0), "positive_grid_and_denominator"),
        (replace(witness, initial_bound=(1, 0)), "positive_grid_and_denominator"),
        (replace(witness, rational_steps=(RationalErrorStep(1, 0, 0, (1, 6)),)), "positive_grid_and_denominator"),
        (replace(witness, rational_steps=(RationalErrorStep(-1, 2, 1, (1, 1)),)), "negative_gain"),
        (replace(witness, rational_steps=(RationalErrorStep(1, 0, 2, (1, 5)),)), "unscaled_step_exceeds_bound"),
        (replace(witness, deliveries=(deliveries[0], deliveries[0])), "delivery_count_mismatch"),
        (replace(witness, predecessors=pred[:-1]), "predecessor_inventory_mismatch"),
        (replace(witness, events=(1, 0)), "invalid_predecessor_order"),
        (replace(witness, packed_writes=(*witness.packed_writes[:1], PackedNibbleWrite(0, 2, True, 32))),
         "stale_packed_write"),
    )
    for mutation, reason in mutants:
        with pytest.raises(ModelingError, match=reason):
            resolve(mutation)


def test_feature_diagnostics_and_bindings_are_input_order_invariant():
    catalog = ascend_catalog.capability_catalog()
    rules = {rule.rule_id: rule for rule in catalog.mutual_exclusions}
    context = QualificationContext(
        "vllm_ascend", "shipping", "shipping", "decode", "colocated", "A3", (("tp", 1), ("ep", 1)),
        model_facts=(("is_moe", True), ("force_eplb", True)), hardware_caps=frozenset({"SuperKernel"}),
    )
    policy = EngineFeatureEssenceIR(sequence_parallel=SequenceParallelPolicy(enabled=True))
    qualified = ascend_catalog.qualify_policy(policy, context)
    reordered = ascend_catalog.qualify_policy(policy, replace(context, model_facts=context.model_facts[::-1]))
    assert qualified.gaps == reordered.gaps
    assert qualified.dispositions == reordered.dispositions
    assert qualified.effective_policy_sha256 == reordered.effective_policy_sha256
    assert not qualified.eligible_for_shipping
    assert tuple(gap.gap_id for gap in qualified.gaps) == ("MX-03", "MX-11", "simulation:SuperKernel")
    assert tuple(item.reason for item in qualified.dispositions) == ("MX-03", "MX-11")
    for gap in qualified.gaps[:2]:
        rule = rules[gap.gap_id]
        assert (gap.reason, gap.remediation) == (rule.reason, rule.remediation)
    bindings = (ManifestBinding("fuse", "merged", "ref-b"), ManifestBinding("fuse", "merged", "ref-a"),
                ManifestBinding("another", "merged", "ref-c"))
    select = FeatureMechanismResolver.select_manifest_bindings
    kwargs = {"track": "shipping", "arch": "A3", "phase": Slot.of("decode"), "capabilities": {}}
    assert select(bindings, **kwargs) == select(bindings[::-1], **kwargs)


_ARM64 = machine().lower() in {"aarch64", "arm64"}
_FROZEN_WORKLOADS = (
    ("a3_9382_qwen3_30b_a3b_forced_lb_aclgraph", "dp1_tp2_ep2_eager", "decode_c1_p256_o32", _A3_9382, 1, 2, 2, 1, 256),
    ("a3_9382_qwen3_30b_a3b_forced_lb_aclgraph", "dp1_tp2_ep2_eager", "decode_c4_p512_o32", _A3_9382, 1, 2, 2, 4, 512),
    ("a3_9382_qwen3_30b_a3b_forced_lb_aclgraph", "dp2_tp1_ep2_eager", "decode_c2_p256_o32", _A3_9382, 2, 1, 2, 2, 256),
    ("a3_9382_qwen3_30b_a3b_forced_lb_aclgraph", "dp2_tp1_ep2_eager", "decode_c8_p512_o32", _A3_9382, 2, 1, 2, 8, 512),
    ("a3_qwen3_30b_a3b_ep4_forced_lb_aclgraph", "dp4_tp1_ep4_eager", "decode_c4_p256_o32", _A3, 4, 1, 4, 4, 256),
    ("a3_qwen3_30b_a3b_ep4_forced_lb_aclgraph", "dp4_tp1_ep4_eager", "decode_c8_p512_o32", _A3, 4, 1, 4, 8, 512),
)


@dataclass(frozen=True, slots=True)
class _Geometry:
    allocated: tuple[int, ...]
    valid: tuple[int, ...]
    owner: int = 0


def _cursor_oracle(geometry, experts, top_k):
    width = len(geometry.allocated)
    experts_per_rank = experts // width
    rows = []
    for rank, (allocated, valid) in enumerate(zip(geometry.allocated, geometry.valid, strict=True)):
        stream = []
        for i in range(valid * top_k):
            columns, dest = divmod(i + (allocated * top_k + 1) * rank, width)
            stream.append(dest * experts_per_rank + columns % experts_per_rank)
        rows.extend((rank, tuple(stream[i:i + top_k])) for i in range(0, len(stream), top_k))
    counts = Counter(expert for _, ids in rows for expert in ids)
    peers = Counter((source, expert // experts_per_rank) for source, ids in rows for expert in ids)
    return tuple(rows), tuple(counts[e] for e in range(experts)), tuple(
        tuple(peers[s, d] for d in range(width)) for s in range(width)
    )


def _row_assignment_ledger(row):
    if row.logical_op.present and row.logical_op.value.execution.moe.assignment_ledger.present:
        return row.logical_op.value.execution.moe.assignment_ledger.value
    return None


def _physical_routing(evaluation):
    assert isinstance(evaluation, OriginStepEvaluation)
    return tuple(
        (row, ledger)
        for row in evaluation.operators
        if (ledger := _row_assignment_ledger(row)) is not None
    )


@pytest.mark.parametrize("eager", [{"raw_eager": True}, {"feature_track": "eager"}], ids=("raw_eager", "feature_track"))
@pytest.mark.parametrize("hw,dp,tp,ep,concurrency,prompt", [
    pytest.param(
        *row[3:],
        id="::".join(row[:3]),
        marks=pytest.mark.case_timeout(60) if _ARM64 and row[1] == "dp4_tp1_ep4_eager" else (),
    )
    for row in _FROZEN_WORKLOADS
])
def test_all_frozen_force_eplb_eager_ids(hw, dp, tp, ep, concurrency, prompt, eager):
    case = compose_case(_QWEN3, hw, options={
        "admission_mode": _PROBE,
        "dp": dp, "tp": tp, "ep": ep, "prompt_tokens": prompt, "output_tokens": 32,
        "concurrency": concurrency, "enable_force_eplb": True, **eager,
    })
    layer = case.model.layer_plans[0]
    assert case.runtime.sharding_overrides.moe_comm_mode == "mc2"
    request = StepRequest("decode", tokens=1, context=prompt, sequences=(concurrency // dp,) * dp, scope="model", admission_mode=_PROBE)
    evaluation = evaluate_step(case, request)
    assert evaluation.admission_mode == _PROBE
    assert evaluation.span_ms > 0
    routed = _physical_routing(evaluation)
    assert routed
    width, extra = divmod(concurrency, ep)
    geometry = _Geometry(tuple(width + (rank < extra) for rank in range(ep)),
                         tuple(width + (rank < extra) for rank in range(ep)))
    ids, expert_rows, peers = _cursor_oracle(geometry, layer.num_experts, layer.top_k)
    for _, receipt in routed:
        assert receipt.basis == "source_force_eplb_masked_integer_counts"
        assert receipt.valid_token_rank_counts == geometry.valid
        assert receipt.allocated_global_tokens.value == concurrency
        assert receipt.global_expert_rows == expert_rows and receipt.peer_assignment_rows == peers
    assert any(work.amount > 0 for row, _ in routed for work in row.work)
    source = select_realization(case.runtime, layer, phase="decode", tokens=concurrency // dp,
                                valid_tokens=concurrency // dp, source_geometry=geometry)
    assert isinstance(source, SourceForceEplb)
    assert source.transport == "mc2"
    assert source.caller_mode == "dp_ep"
    assert source.communicator == tuple(range(ep))
    assert tuple(d.allocated_rows for d in source.sources) == geometry.allocated
    assert tuple(d.valid_rows for d in source.sources) == geometry.valid
    assert all(d.routing_width == layer.top_k for d in source.sources)
    assert source.token_order() == ids
    kernels = tuple(kernel for _, group in evaluation.physical_plan.kernels_by_rank for kernel in group)
    assert all(kernel.capture_mode == "eager" for kernel in kernels)
    assert {"aclnnMoeDistributeDispatchV2", "aclnnMoeDistributeCombineV2"} <= {
        kernel.abi_binding.aclnn_symbol for kernel in kernels
    }


def test_p4_b_composes_force_eplb_across_pipeline_stages():
    case = compose_case(_QWEN3, _A3, options={
        "admission_mode": _PROBE,
        "dp": 1, "tp": 2, "ep": 2, "pp": 2, "enable_force_eplb": True,
        "graph_capture_mode": "decode_only_graph_capture", "prompt_tokens": 512,
        "output_tokens": 32, "concurrency": 4,
    })
    assert case.runtime.parallel.pp == 2
    assert case.runtime.sharding_overrides.force_eplb_transport == "mc2"


def test_force_eplb_explicit_allgather():
    case = compose_case(_QWEN3, _A3, options={
        "admission_mode": _PROBE,
        "dp": 2, "ep": 2, "layers": 1, "enable_force_eplb": True,
        "raw_eager": True, "moe_comm_mode": "allgather",
    })
    assert case.runtime.sharding_overrides.force_eplb_transport == "allgather"
    source = select_realization(case.runtime, case.model.layer_plans[0], phase="decode", tokens=1, valid_tokens=1)
    assert isinstance(source, SourceForceEplb)
    assert source.transport == source.caller_mode == "allgather"
    result = evaluate_step(case, StepRequest("decode", context=256, sequences=(2, 2), scope="model", admission_mode=_PROBE))
    assert _physical_routing(result)
    symbols = {kernel.abi_binding.aclnn_symbol for _, group in result.physical_plan.kernels_by_rank for kernel in group}
    assert {"HcclAllGather", "aclnnMoeInitRoutingV3", "aclnnMoeTokenUnpermute", "HcclReduceScatter"} <= symbols
    assert "aclnnMoeDistributeDispatchV2" not in symbols


def test_a5_force_eplb_dp_ep_communicator():
    options = {
        "dp": 8, "tp": 1, "ep": 8, "quant": "fp8", "enable_force_eplb": True,
        "graph_capture_mode": "decode_only_graph_capture", "concurrency": 8,
        "prompt_tokens": 4096, "output_tokens": 32,
    }
    case = compose_case("deepseek-v4.1-flash", _A5, options={**options, "admission_mode": _PROBE})
    assert case.runtime.sharding_overrides.force_eplb_mode == "dp_ep"
    assert case.runtime.sharding_overrides.force_eplb_transport == "mc2"
    with pytest.raises(ModelingError, match="force_eplb_requires_compatible_communicator"):
        compose_case("deepseek-v4.1-flash", _A5, options={"admission_mode": _PROBE, **options, "ep": 1})


def test_a5_force_eplb_mtp_draft_uses_ordinary_routing():
    case = compose_case("deepseek-v3.2", _A5, options={
        "admission_mode": _PROBE,
        "dp": 1, "tp": 8, "ep": 8, "quant": "fp8", "layers": 16, "enable_force_eplb": True,
        "graph_capture_mode": "decode_only_graph_capture", "spec_method": "mtp",
        "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0, "concurrency": 4,
        "prompt_tokens": 512, "output_tokens": 32,
    })
    result = evaluate_step(case, StepRequest("decode", 4, 512, 4, scope="model", admission_mode=_PROBE))
    routed = _physical_routing(result)
    assert any(row.occurrence.op_id.startswith("draft") for row in result.operators)
    forced = [row for row, ledger in routed if ledger.basis == "source_force_eplb_masked_integer_counts"]
    assert forced and all(not row.occurrence.op_id.startswith("draft") for row in forced)


def test_pipeline_mtp_proposal_transfer_is_a_component_exit():
    case = compose_case("deepseek-v3.2", _A3, options={
        "admission_mode": _PROBE,
        "dp": 2, "tp": 4, "ep": 8, "pp": 2, "quant": "w8a8", "layers": 4, "spec_method": "mtp",
        "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0, "concurrency": 4,
        "prompt_tokens": 512, "output_tokens": 32,
    })
    invocation = CanonicalOriginSpine(case).resolve_invocation(StepRequest("decode", 4, 512, 4, scope="model", admission_mode=_PROBE))
    graph = invocation.logical_graph
    transfers = [(rank, node) for rank, nodes in graph.nodes_by_rank for node in nodes
                 if node.op_id == "draft_proposal_transfer"]
    assert transfers
    for rank, node in transfers:
        assert (rank, node.op_id) in graph.boundary_roots
        assert node.data_deps
        assert node.logical_attrs.destination_stage.value == 0


@pytest.mark.parametrize("allocated,valid,expected", [
    ((1, 1), (1, 1), (2, 0)),
    ((1, 2), (1, 1), (1, 1)),
    ((1, 2), (1, 2), (2, 1)),
])
def test_force_eplb_rotated_loads(allocated, valid, expected):
    case = compose_case(_QWEN3, _A3, options={"admission_mode": _PROBE, "dp": 2, "ep": 2, "enable_force_eplb": True, "raw_eager": True})
    layer = replace(case.model.layer_plans[0], num_experts=4, top_k=1)
    source = select_realization(case.runtime, layer, phase="decode", tokens=1, valid_tokens=1,
                                source_geometry=_Geometry(allocated, valid))
    assert isinstance(source, SourceForceEplb)
    assert source.rank_assignment_rows == expected
    ids, _, traffic = _cursor_oracle(_Geometry(allocated, valid), 4, 1)
    assert source.token_order() == ids
    assert source.payload_matrix(8) == ((0, traffic[0][1] * 8), (traffic[1][0] * 8, 0))


def test_force_eplb_pgf_and_transport_controls():
    choices = [(x // 2, y // 2) for x, y in product(range(4), repeat=2)]
    peak = Fraction(sum(max(Counter(pair).values()) for pair in choices), len(choices))
    assert independent_topk_peak((2, 2), 2, 1) == peak == Fraction(3, 2)
    with pytest.raises(ModelingError, match="requires_compatible_communicator"):
        compose_case(_QWEN3, _A3, options={"admission_mode": _PROBE, "ep": 1, "raw_eager": True, "enable_force_eplb": True})
    case = compose_case(_QWEN3, _A3, options={
        "admission_mode": _PROBE,
        "dp": 2, "ep": 2, "layers": 1, "enable_force_eplb": True, "feature_track": "eager", "moe_comm_mode": "alltoall",
    })
    source = select_realization(case.runtime, case.model.layer_plans[0], phase="decode", tokens=1, valid_tokens=1)
    assert isinstance(source, SourceForceEplb) and source.transport == source.caller_mode == "alltoall"
    request = StepRequest("decode", context=256, sequences=(2, 2), scope="model", admission_mode=_PROBE)
    result = evaluate_step(case, request)
    assert _physical_routing(result)
    assert any("alltoall" in row.family for row in result.operators)
    layer = case.model.layer_plans[0]
    for runtime, spec, rows, reason in (
        (replace(case.runtime, kernels={}), layer, 1, "requires_caller_descriptor"),
        (replace(case.runtime, moe_recipe="tp_join_reduce"), layer, 1, "requires_aligned|requires_balanced|requires_alltoall"),
        (replace(case.runtime, kernels={**case.runtime.kernels,
                                       "force_eplb_source": {"kind": "ascend_allgather_force_eplb", "global_bs": 0}}),
         layer, 1, "transport_mismatch"),
        (case.runtime, replace(layer, top_k=0), 1, "positive_routing_width"),
        (case.runtime, layer, 0, "positive_allocated_tokens"),
    ):
        with pytest.raises(ModelingError, match=reason):
            select_realization(runtime, spec, phase="decode", tokens=rows, valid_tokens=rows)


@pytest.mark.parametrize("hardware", [_A3, _A5])
@pytest.mark.parametrize("method,selector", [("ngram", False), ("mtp", True)],
                         ids=("ngram_spec3_acc2", "mtp_spec3_acc2"))
def test_qwen4_exp_selector_and_step_evidence(hardware, method, selector):
    case = compose_case(_QWEN4, hardware, options={
        "admission_mode": _PROBE,
        "tp": 4, "ep": 4, "pcp": 1, "dcp": 1, "spec_method": method,
        "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2, "sparse_kv_offload": False,
        "enable_force_eplb": True,
    })
    request = StepRequest("decode", scope="model", requests=(RequestView("r", 4, 256, True, "decode", draft_proposal_tokens=3),), admission_mode=_PROBE)
    plan = CanonicalOriginSpine(case).resolve_environment(request).qwen4_exp_length_sync.value
    assert plan.effective_selector is selector and plan.init_sync_required is selector
    assert plan.steady_copy_and_wait is not selector
    assert plan.speculator_class == ("AscendMTPSpeculator" if selector else "NgramGPUSpeculator")
    sample = Qwen4ExpSyncEvidence(effective_selector=selector, rank=0, step_index=4, steady_window_complete=True)
    if selector:
        initial = Qwen4ExpSyncEvidence(init_sync_observed=True, init_sync_stream_id="cpu-length-init", rank=0)
        steady = replace(sample, steady_exact_snapshot_updated=False, optimistic_cpu_lengths=(260,),
                         rejection_adjusted_device_positions=(257,), rejection_adjusted_device_lengths=(258,))
        assert plan.bind_evidence(steady, init=initial).init_sync_stream_id == "cpu-length-init"
        with pytest.raises(ModelingError, match="separate_initialization"):
            plan.bind_evidence(steady)
        with pytest.raises(ModelingError, match="steady_skip_and_device_lengths"):
            plan.bind_evidence(replace(steady, steady_copy_bytes=4), init=initial)
    else:
        steady = replace(sample, steady_copy_bytes=4, steady_copy_stream_id="d2h-copy", steady_event_id="exact-4",
                         steady_consumer_event_id="exact-4", steady_consumer_wait_observed=True,
                         steady_exact_snapshot_updated=True)
        assert plan.bind_evidence(steady) == steady
        with pytest.raises(ModelingError, match="steady_copy_and_matching_wait"):
            plan.bind_evidence(replace(steady, steady_consumer_event_id="exact-3"))
        with pytest.raises(ModelingError, match="complete_steady_window"):
            plan.bind_evidence(Qwen4ExpSyncEvidence(init_sync_observed=True, init_sync_stream_id="init"))


def test_qwen4_exp_memfabric_specific_negative():
    with pytest.raises(ModelingError, match="P-22:sparse_kv_offload_requires_uncompressed_index_topk"):
        compose_case(_QWEN4, _A3, options={"admission_mode": _PROBE, "tp": 4, "ep": 4, "spec_method": "mtp", "mtp_proposal_tokens": 3,
                                          "sparse_kv_offload": True})


@pytest.fixture
def routing_receipts():
    def build(model, indices, *, tokens=4, experts=None):
        rows = []
        for index in indices:
            layer = model.layer_plans[index]
            if layer.ffn != "moe":
                continue
            count = experts or layer.num_experts
            tiler = select_moe_init_routing_tiling(tokens=tokens, top_k=layer.top_k, cols=2048, experts=count,
                                                  elem_bytes=2, arch_family="A5", aiv_core_num=64, total_ub_bytes=262144)
            dispatch = MoeCommConfig(DYNAMIC, CAPACITY_AND_WORLD_SIZE, 64, 16, 1, layer.top_k, count).select(tokens)
            rows.append(CatalogRoutedOccurrence(index, count, layer.top_k, layer.router_groups or 1,
                                               layer.router_group_topk or 1, "bf16", 2048, 262144, 64,
                                               (CatalogRoutingRank(0, 0, count, tokens, tiler.emitted_mode, dispatch),)))
        return tuple(rows)
    return build


_CERTIFIED_WORDS = (
    ("deepseek-v3.2", (61,), (6,), (0, 1, 2, 3, 4, 60)),
    ("qwen3.5-35b-a3b", (40,), (8,), (0, 1, 2, 3, 36, 37, 38, 39)),
    ("qwen3.5-35b-a3b", (20, 20), (8, 8), (*range(8), *range(32, 40))),
    ("glm-5.3-flash", (45,), (9,), (0, 1, 2, 3, 40, 41, 42, 43, 44)),
    (_QWEN3, (48,), (4,), (0, 1, 46, 47)),
)


@pytest.mark.parametrize("name,stages,reduced_stages,indices", _CERTIFIED_WORDS)
def test_certified_reduced_catalog_words(name, stages, reduced_stages, indices, routing_receipts):
    model = _resolve_model_spec(name)
    word = catalog_stage_word(model, stages)
    graph = catalog_reduction_inventory(tuple((i, word[i]) for i in indices))
    full = routing_receipts(model, range(model.layers))
    retained = routing_receipts(model, indices)
    result = verify_catalog_reduction(model, indices, full_stage_layers=stages, retained_stage_layers=reduced_stages,
                                      inventory=graph, full_routing=full, retained_routing=retained)
    assert result.retained_indices == indices
    assert set(pairwise(result.full_word)) == set(pairwise(result.retained_word))
    assert sum(n for _, n in result.full_repetitions) == model.layers
    assert len(result.certificate_sha256) == 64


def test_reduced_catalog_rejects_defective_word_graph_and_tiling(routing_receipts):
    model = _resolve_model_spec("qwen3.5-35b-a3b")
    indices = (0, 1, 2, 3, 36, 37, 38, 39)
    word = catalog_stage_word(model, (20, 20))
    graph = catalog_reduction_inventory(tuple((i, word[i]) for i in indices))
    full = routing_receipts(model, range(model.layers))
    retained = routing_receipts(model, indices)
    with pytest.raises(ModelingError, match="tagged_motif_or_seam_mismatch"):
        verify_catalog_reduction(model, indices, full_stage_layers=(20, 20), retained_stage_layers=(4, 4),
                                 inventory=graph, full_routing=full, retained_routing=retained)

    model = _resolve_model_spec("glm-5.3-flash")
    indices = (0, 1, 2, 3, 40, 41, 42, 43, 44)
    word = catalog_stage_word(model, (45,))
    graph = catalog_reduction_inventory(tuple((i, word[i]) for i in indices))
    full = routing_receipts(model, range(model.layers), tokens=1024)
    retained = routing_receipts(model, indices, tokens=1024)

    def verify(keep=indices, inventory=graph, rows=retained):
        return verify_catalog_reduction(model, keep, full_stage_layers=(45,), retained_stage_layers=(len(keep),),
                                        inventory=inventory, full_routing=full, retained_routing=rows)

    assert verify().retained_indices == indices
    with pytest.raises(ModelingError, match="invalid_occurrence_map"):
        verify((0, 0, *indices[2:]))
    with pytest.raises(ModelingError, match="incomplete_dense_prefix"):
        verify(indices[1:])
    with pytest.raises(ModelingError, match="missing_seam_endpoint"):
        verify(inventory=replace(graph, vertices=tuple(v for v in graph.vertices if v != (3, "entry"))))
    # Both occurrences share a vertex type. One physical tile still undercounts it.
    repeated = graph.tiles[0].vertex
    tiles = tuple(tile for tile in graph.tiles if tile.vertex != repeated or tile == graph.tiles[0])
    with pytest.raises(ModelingError, match="tile_projection_mismatch"):
        verify(inventory=replace(graph, tiles=tiles))
    with pytest.raises(ModelingError, match="duplicate_tile"):
        verify(inventory=replace(graph, tiles=(*graph.tiles, graph.tiles[0])))
    with pytest.raises(ModelingError, match="crossed_tiler_or_dispatch_threshold"):
        verify(rows=routing_receipts(model, indices, tokens=1024, experts=128))
    with pytest.raises(ModelingError, match="crossed_tiler_or_dispatch_threshold"):
        verify(rows=routing_receipts(model, indices, tokens=4))
    with pytest.raises(ModelingError, match="retained_expert_inventory_mismatch"):
        verify(rows=routing_receipts(model, indices, tokens=1024, experts=144))


def test_step5_and_glm_layer_declarations_are_checked():
    step5 = _resolve_model_spec("step-5-preview")
    assert step5.layers == 92 and tuple(p.native_layer_id for p in step5.auxiliary.value.mtp.value.layer_plans) == (92, 93, 94)
    assert [p.index for p in step5.layer_plans if p.ffn == "dense"] == [0, 1, 2, 91]
    malformed_step = {"model_type": "step5", "num_hidden_layers": 4, "layer_types": ["full_attention"] * 4,
                      "sparse_config": {}, "swiglu_limits": [1, 2, 3]}
    with pytest.raises(ModelingError, match="layer_array_length_mismatch:swiglu_limits"):
        build_fleet_model("example", malformed_step)
    glm = _resolve_model_spec("glm-5.3-flash")
    assert [(p.attention, p.ffn) for p in glm.layer_plans[:4]] == [("kda", "dense")] * 3 + [("mla", "moe")]
    malformed_glm = {
        "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 2, "q_lora_rank": 8, "kv_lora_rank": 8,
        "qk_head_dim": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"], "first_k_dense_replace": 1,
    }
    with pytest.raises(ModelingError, match="mlp_schedule_invalid"):
        _glm_hybrid_plans({**malformed_glm, "mlp_layer_types": ["dense"]})
    with pytest.raises(ModelingError, match="dense_prefix_invalid"):
        _glm_hybrid_plans({**malformed_glm, "mlp_layer_types": ["sparse", "dense"]})


def test_adapter_generation_drain_cancellation_and_registry_cache():
    registry = RuntimeStackRegistry(auto_discover=False)
    original = VllmAscendStackAdapter()
    replacement = VllmAscendStackAdapter()
    stack = original.capabilities().stack_id
    registry.register(original)
    assert registry.resolve_for_scenario() is original
    first = registry.generation(stack)
    event = AdapterEventIdentity(stack, first, "0" * 64, "request", "cache", "slot", 0, 0)
    registry.begin_event(event)
    with pytest.raises(ModelingError, match="requires_drain_or_cancellation"):
        registry.register(replacement, replace=True)
    with pytest.raises(ModelingError, match="requires_drain_or_cancellation"):
        registry.unregister(stack)
    for wrong in (replace(event, plan_sha256="1" * 64), replace(event, request_id="other"),
                  replace(event, version=1), replace(event, incarnation=1)):
        with pytest.raises(ModelingError, match="callback_identity_mismatch"):
            registry.complete_event(wrong)
    registry.complete_event(event)
    with pytest.raises(ModelingError, match="stale_slot_version"):
        registry.begin_event(event)
    registry.register(replacement, replace=True)
    assert registry.resolve_for_scenario() is replacement
    second = registry.generation(stack)
    assert second != first
    with pytest.raises(ModelingError, match="stale_generation"):
        registry.begin_event(event)
    event = replace(event, generation_id=second)
    registry.begin_event(event)
    registry.request_cancellation(event)
    with pytest.raises(ModelingError, match="requires_drain_or_cancellation"):
        registry.unregister(stack)
    with pytest.raises(ModelingError, match="awaiting_cancellation_acknowledgment"):
        registry.complete_event(event)
    registry.acknowledge_cancellation(event)
    assert registry.unregister(stack).value is replacement
    with pytest.raises(ModelingError):
        registry.resolve_for_scenario()
    registry.register(original)
    assert registry.generation(stack) not in {first, second}
    assert registry.resolve_for_scenario() is original
