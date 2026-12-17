# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""RC-6 work conservation, production evidence, and train-only HCCL timing."""

import os
from dataclasses import replace
from typing import Literal

import pytest
from _support.clean_step import build_clean_spec
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.evaluator import build_typed_replay, leaf_occurrence
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering.semantics import logical_attributes
from mindie_agent.sim.hub.lowering.specs_domain import collective_spec
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, CompiledInvocation, ResolvedInvocation
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.conservation import admit_logical_graph, derive_directed_port_edges
from mindie_agent.sim.ir.feature_plan import QuantAllReduceDtype
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract, StreamWaitHandle
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives.readiness import (
    SCHEMA,
    bind_pipeline_ready,
    rank_ready_span,
    readiness_skew,
    synchronous_collective_timing,
)
from mindie_agent.sim.prediction.operators.collectives import CollectiveLeaf
from mindie_agent.sim.prediction.operators.vector.leaf import VectorPhysicsKernel
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.values.typed import typed_value
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import PlainJsonValue
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.runtime_policies import QuantizedAllReduceOverride
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import DecodeRequest
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim.operators.test_collectives_mc2_and_attention_roofline import (
    _check_single_kernel_step,
    _lower,
    _plan,
    _standalone,
)
from tests.sim.spec_oracle.oracles import oracle_collective_work

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_A5 = "Ascend950DT_9582"
_A3_9362 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"


def _delivered_elements(program: LeafExecutionProgram) -> float:
    return sum(n * term.amount for stage, n in program.stage_runs()
               for term in stage.deliveries if term.counter_id == "hccl_reduce_elements")


@pytest.mark.parametrize("kind,symbol", (
    ("allreduce", "HcclAllReduce"),
    ("reduce_scatter", "HcclReduceScatter"),
))
@pytest.mark.parametrize("matrix", ((), ((0, 64), (64, 0))))
def test_ccu_reduction_algebra(kind, symbol, matrix):
    hw = resolve_hardware_env(_A5)
    op = _standalone(hw, kind, symbol, CollectiveKernelSpec(
        collective=kind, payload_bytes=64, payload_matrix_bytes=matrix, reduction_op_kind="sum",
    ), ranks=2)
    program = CollectiveLeaf().build_program(op, hw)
    expected = oracle_collective_work("allreduce", 2, 64, False)["reduction_ops"]
    # A sliced two-rank reduction combines one half shard per rank.
    assert _delivered_elements(program) == (expected if matrix else expected // 2)
    assert program.total_work.total_aiv_ops == 0
    row = _check_single_kernel_step(hw, op)
    assert 0 < row.l_star_us <= row.duration_us

    disabled = replace(op, spec=replace(op.spec, reduction_op_kind="none"))
    with pytest.raises(ValueError, match="collective_requires_reduction_op"):
        CollectiveLeaf().build_program(disabled, hw)


def test_ccu_matrix_reduction_uses_transport_throughput():
    hw = resolve_hardware_env(_A5)
    hw = replace(hw, vector_peak_entries=tuple(
        replace(peak, tflops=1e-6) if peak.dtype.value == "bf16" else peak for peak in hw.vector_peak_entries
    ))
    op = _standalone(hw, "allreduce", "HcclAllReduce", CollectiveKernelSpec(
        payload_bytes=64, payload_matrix_bytes=((0, 64), (64, 0)), reduction_op_kind="sum",
    ), ranks=2)
    row = _check_single_kernel_step(hw, op)
    assert _delivered_elements(CollectiveLeaf().build_program(op, hw)) == 32
    assert row.vector_ops == row.issued_work.value.total_aiv_ops == 0
    assert row.vec_mfu == 0
    assert row.capture_lineage.value.theoretical_bound.compute_floor_us == 0


def test_matrix_reduction_requires_whole_elements_on_each_peer_edge():
    hw = resolve_hardware_env(_A5)
    op = _standalone(hw, "allreduce", "HcclAllReduce", CollectiveKernelSpec(
        payload_bytes=2, payload_matrix_bytes=((0, 1, 1), (1, 0, 1), (1, 1, 0)),
    ), ranks=3)
    with pytest.raises(ValueError, match="collective_payload_requires_whole_storage_blocks"):
        CollectiveLeaf().build_program(op, hw)


@pytest.mark.parametrize("ranks", (1, 2))
@pytest.mark.parametrize("alias", (False, True))
def test_alltoall_diagonal_delivery(ranks, alias):
    hw = resolve_hardware_env(_A5)
    op = _standalone(hw, "alltoall", "HcclAlltoAll", CollectiveKernelSpec(
        collective="alltoall", payload_bytes=64, in_place_alias_witness=alias,
    ), ranks=ranks)
    leaf = CollectiveLeaf().build_program(op, hw)
    work = leaf.total_work
    assert {"wire_bytes": work.hccl_bytes, "read_bytes": work.hbm_read_bytes,
            "write_bytes": work.hbm_write_bytes} == oracle_collective_work("alltoall", ranks, 64, alias)
    assert any(stage.stage_id == "self_copy" for stage in leaf.stages) is not alias


@pytest.mark.parametrize("alias", (False, True))
def test_alltoallv_explicit_diagonal(alias):
    hw = resolve_hardware_env(_A5)
    op = _standalone(hw, "alltoallv", "HcclAlltoAllV", CollectiveKernelSpec(
        collective="alltoallv", payload_bytes=64, payload_matrix_bytes=((48, 16), (32, 32)),
        in_place_alias_witness=alias,
    ), ranks=2)
    work = CollectiveLeaf().build_program(op, hw).total_work
    diagonal = 0 if alias else 48
    assert (work.hccl_bytes, work.hbm_read_bytes, work.hbm_write_bytes) == (
        16, 16 + diagonal, 32 + diagonal,
    )


@pytest.mark.parametrize(("alias", "offset", "witness"), (
    ("pack", 0, False), ("pack.first", 0, False), ("pack.second", 0, True), ("pack.second", 1, False),
))
def test_local_tp_alltoall_uses_full_payload_and_exact_alias_port(alias, offset, witness):
    hw = resolve_hardware_env(_A5)
    physical = _standalone(hw, "alltoall", "HcclAlltoAll", CollectiveKernelSpec(collective="alltoall"), ranks=2)
    shape = (32,)
    tensor = TensorSpec("x", shape, DTypeCode.BF16, 64)
    node = LogicalOpNode(
        "exchange", "alltoall", 0, "decode", (tensor,), (tensor,), (), (), "alltoall",
        sharding=OpShardingContract(wire_bytes=Slot.of(32.0)),
    )
    first, second = (
        typed_value(producer="pack", output=port, shape=shape, dtype="bf16", role="output", source="pack")
        for port in ("first", "second")
    )
    output = typed_value(producer="exchange", output="output", shape=shape, dtype="bf16", role="output", source="exchange",
                         offset=offset, alias_of=alias)
    spec = collective_spec(
        node, "alltoall", "local_tp", "bf16", physical.hccl_group, hw.runtime_env,
        inputs=(second,), outputs=(output,), values={"pack": (first, second)},
    )
    assert spec.comm_axis == "local_tp"
    assert spec.in_place_alias_witness is witness
    leaf = CollectiveLeaf().build_program(replace(physical, spec=spec), hw)
    work = leaf.total_work
    traffic = 32 if witness else 64
    assert (work.hccl_bytes, work.hbm_read_bytes, work.hbm_write_bytes) == (32, traffic, traffic)


def _compile_tp_protocol(
    protocol: Slot[CollectiveKernelSpec],
) -> tuple[LogicalOpNode, PhysicalKernelPlan]:
    """Admit a typed protocol on a real TP call, preserving the model's independent ledger."""
    spec = build_clean_spec("qwen3-32b", _A5, admission_mode=_PROBE, layers=1, graph_capture="full", tp=4, quant="bf16")
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=4, ctx=1024)), scope="body")
    graph = compiled.verified_program.graph
    logical = next(node for _, nodes in graph.nodes_by_rank for node in nodes if node.semantic_kind == "allreduce")
    assert logical.logical_outputs[0].shape == (4, 5120)
    if protocol.present:
        transport = logical.execution.transport.value_or(TransportExecutionDeclaration())
        declaration = transport.collective.value_or(CollectiveExecutionDeclaration(collective_op=Slot.of("allreduce")))
        transport = replace(transport, collective=Slot.of(replace(declaration, protocol=protocol)))
        original = logical
        logical = replace(original, execution=replace(original.execution, transport=Slot.of(transport)))
        graph = replace(graph, nodes_by_rank=tuple(
            (rank, tuple(logical if node is original else node for node in nodes))
            for rank, nodes in graph.nodes_by_rank
        ))
    verified = admit_logical_graph(
        graph, compiled.source_ledger, port_edges=derive_directed_port_edges(graph), materialized_boundary=True,
    )
    built = compiled.build_result
    spine = CanonicalOriginSpine.from_deployment(built.deployment, deployment_primitives(scenario))
    plan = spine.compile_logical_program(
        verified, environment=compiled.environment, request=built.request,
        request_views=dict(built.request.requests_by_replica),
    )
    return logical, plan


@pytest.mark.parametrize("declare_evidence", (False, True))
def test_compose_compile_leaf_evidence(declare_evidence):
    protocol = Slot.of(CollectiveKernelSpec(
        payload_bytes=4 * 5120 * 2, in_place_alias_witness=True, reduction_op_kind="max",
        ready_time_skew_ns=rank_ready_span((91, 97, 91, 101)),
    )) if declare_evidence else Slot()
    logical, plan = _compile_tp_protocol(protocol)
    physical = tuple(op for _, ops in plan.kernels_by_rank for op in ops if op.occurrence_key[-1] == logical.op_id)
    assert physical
    alias, reduction, skew_ns = (True, "max", 10.0) if declare_evidence else (False, "sum", 0.0)
    if declare_evidence:
        evidence = logical.execution.transport.value.collective.value.protocol.value
        assert (evidence.in_place_alias_witness, evidence.reduction_op_kind, evidence.ready_time_skew_ns) == (
            alias, reduction, skew_ns,
        )
    for op in physical:
        assert isinstance(op.spec, CollectiveKernelSpec)
        assert op.spec.payload_bytes == 4 * 5120 * 2
        assert (op.spec.in_place_alias_witness, op.spec.reduction_op_kind, op.spec.ready_time_skew_ns) == (
            alias, reduction, skew_ns,
        )
        assert op.hccl_group.value.ranks == (0, 1, 2, 3)
        assert logical.op_id in op.source_logical_ids
        program = CollectiveLeaf().build_program(op, plan.hardware_env)
        assert _delivered_elements(program) > 0
        wait = [stage for stage in program.stages if stage.stage_id == "wait_rank_ready_skew"]
        assert [stage.latency_ms for stage in wait] == ([skew_ns / 1e6] if declare_evidence else [])


def test_engine_readiness_separates_intrinsic_duration_and_ignores_c7_clocks():
    engine = Engine(())
    ready = {0: engine.submit("ready.0", latency=0.003), 1: engine.submit("ready.1", latency=0.027)}
    complete = engine.submit("complete", after=tuple(ready.values()), latency=0.011)
    assert not synchronous_collective_timing(ready, complete).present
    engine.advance(until=(complete,))
    report: PlainJsonValue = {"schema": SCHEMA, "calls": [
        {"rank_index": rank, "operation": {"dtype": "bf16", "typed_bytes": 64},
         "entry": {"start_ns": stamp}, "completion": {"end_ns": stamp + 1}}
        for rank, stamp in ((0, 900_000), (1, 1))
    ]}
    context = bind_pipeline_ready(report, ready)
    assert readiness_skew(context)["skew_ms"] == pytest.approx(0.024)
    assert synchronous_collective_timing(ready, complete).value == pytest.approx((0.011, 0.024))


def test_builder_rejects_none_for_reducing_collective():
    protocol = CollectiveKernelSpec(payload_bytes=4 * 5120 * 2, reduction_op_kind="none")
    with pytest.raises(ModelingError, match="collective_requires_reduction_op"):
        _compile_tp_protocol(Slot.of(protocol))


def test_legacy_hccl_runtime_dictionary_cannot_be_silently_ignored():
    case = compose_case("qwen3-32b", _A5, options={"admission_mode": _PROBE, "layers": 1, "tp": 4, "quant": "bf16"})
    case = replace(case, runtime=replace(case.runtime, kernels={"hccl": {"allreduce": {
        "in_place_alias_witness": True, "reduction_op_kind": "max", "rank_ready_times_ns": [91, 97, 91, 101],
    }}}))
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=1, context=32, scope="body")
    with pytest.raises(ModelingError, match="hccl"):
        CanonicalOriginSpine(case).resolve_invocation(request)


def _compile_a2_reduction(
    dtype: QuantAllReduceDtype, minimum: int | Literal["auto"], *, capture: bool = False, tp: int = 4,
) -> tuple[ResolvedInvocation, CompiledInvocation]:
    case = compose_case("qwen3-32b", "Ascend910B4", options={
        "admission_mode": _PROBE, "layers": 1, "tp": tp, "sp": False, "quant": "bf16",
        "graph_capture_mode": "full" if capture else "none", "enable_flashcomm1": False,
    })
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=3 if capture else 1, context=32, scope="body")
    options = FeatureRequestOptions(
        sp=Override.of(False), quantized_allreduce_dtype=Override.of(dtype),
        quantized_allreduce_min_numel=minimum,
    )
    spine = CanonicalOriginSpine(case, feature_options=Slot.of(options))
    invocation = spine.resolve_invocation(request)
    return invocation, spine.compile_invocation(invocation.program, invocation)


@pytest.mark.parametrize(("dtype", "minimum", "quantized"), (
    ("int8", 1, True), ("int8", 5120, True), ("int8", 5121, False), ("none", 1, False),
))
def test_quant_allreduce_amax_sync_uses_max_in_abi_and_leaf(
    dtype: QuantAllReduceDtype, minimum: int, quantized: bool,
) -> None:
    invocation, compiled = _compile_a2_reduction(dtype, minimum)
    plan = compiled.physical_plan
    features = invocation.environment.feature_plan.parallel
    assert features.quantized_allreduce_dtype == dtype
    if dtype == "int8":
        assert features.quantized_allreduce_min_numel == minimum
    # The A2 communicator gates on element count. Each of attention and FFN
    # synchronizes one FP32 absmax per channel before summing its INT8 payload.
    pair = (
        ("max", DTypeCode.FP32, (5120,), 5120 * 4),
        ("sum", DTypeCode.INT8, (1, 5120), 5120),
    )
    expected = (pair if quantized else (("sum", DTypeCode.BF16, (1, 5120), 5120 * 2),)) * 2
    source = tuple(n for n in invocation.program.graph.nodes_by_rank[0][1] if n.semantic_kind == "allreduce")
    assert len(source) == 2
    assert all(n.logical_outputs[0].dtype == DTypeCode.BF16 for n in source)
    nodes = compiled.logical_nodes[0][1]
    reductions = tuple(op for op in nodes if op.semantic_kind == "allreduce")
    assert len(reductions) == len(expected)
    cache = invocation.environment.checkpoint_quant.cache_state_abi
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for logical, (reduction, port_dtype, shape, nbytes) in zip(reductions, expected, strict=True):
        assert logical_attributes(logical, cache).reduction_kind == Slot.of(reduction)
        assert [(t.dtype, t.shape) for t in logical.logical_outputs] == [(port_dtype, shape)]
        (op,) = (op for op in plan.kernels_by_rank[0][1] if op.occurrence_key[-1] == logical.op_id)
        assert op.abi_binding.aclnn_symbol == "HcclAllreduce"
        assert op.abi_binding.abi_id == "hcom_allReduce"
        assert op.abi_binding.device_kernel_expansion == ("hcom_allReduce_",)
        assert op.hccl_group.value.ranks == (0, 1, 2, 3)
        assert isinstance(op.spec, CollectiveKernelSpec)
        assert (op.spec.reduction_op_kind, op.spec.dtype, op.spec.payload_bytes) == (reduction, port_dtype, nbytes)
        assert CollectiveLeaf().build_program(op, plan.hardware_env).total_work.hccl_bytes > 0


@pytest.mark.parametrize(("tp", "elements_mi"), ((2, 8), (4, 16), (8, 30)))
def test_quant_allreduce_uses_per_tp_default_elements(tp: int, elements_mi: int) -> None:
    invocation, compiled = _compile_a2_reduction("int8", "auto", tp=tp)
    assert invocation.environment.feature_plan.parallel.quantized_allreduce_min_numel == elements_mi * 1024**2
    assert all(k.spec.dtype == DTypeCode.BF16 for k in compiled.physical_plan.kernels_by_rank[0][1]
               if isinstance(k.spec, CollectiveKernelSpec) and k.spec.collective == "allreduce")


def test_quant_allreduce_capture_shares_one_scale_and_quantizes_all_launch_rows() -> None:
    channels, active, bucket = 5120, 3, 4
    _, compiled = _compile_a2_reduction("int8", bucket * channels, capture=True)
    plan = compiled.physical_plan
    assert plan.verify_work_conservation().value.is_clean
    kernels = plan.kernels_by_rank[0][1]
    by_id = {k.occurrence_key[-1]: k for k in kernels}
    restored = [k for k in kernels if k.abi_binding.abi_id == "torch_npu.npu_anti_quant"]
    assert len(restored) == 2
    for result in restored:
        summed = by_id[result.input_ports[0].producer_op_id]
        quant = by_id[summed.input_ports[0].producer_op_id]
        scale = by_id[quant.input_ports[1].producer_op_id]
        ratio = by_id[scale.input_ports[0].producer_op_id]
        synced = by_id[ratio.input_ports[0].producer_op_id]
        cast = by_id[synced.input_ports[0].producer_op_id]
        amax = by_id[cast.input_ports[0].producer_op_id]
        assert amax.input_ports[0].producer_op_id == quant.input_ports[0].producer_op_id
        assert quant.input_ports[1] == result.input_ports[1]
        assert quant.abi_binding.abi_id == "torch_npu.npu_quantize"
        assert amax.abi_binding.abi_id == "torch.linalg.vector_norm"
        assert isinstance(synced.spec, CollectiveKernelSpec) and synced.spec.reduction_op_kind == "max"
        assert isinstance(summed.spec, CollectiveKernelSpec) and summed.spec.reduction_op_kind == "sum"
        assert synced.spec.payload_bytes == channels * 4
        assert summed.spec.payload_bytes == bucket * channels
        assert isinstance(ratio.spec, VectorNormKernelSpec) and isinstance(scale.spec, VectorNormKernelSpec)
        assert ratio.spec.vector_terms.value.terms[0].operands == ("x", 127 // 4)
        assert scale.spec.vector_terms.value.terms[0].operands == ("x", 1e-8)
        for op in (result, summed, quant):
            assert op.output_ports[0].logical_shape == (active, channels)
            assert op.output_ports[0].physical_shape == (bucket, channels)
        for op, read, written in (
            (amax, 2 * bucket, 2), (quant, 2 * bucket + 4, bucket), (result, bucket + 4, 2 * bucket),
        ):
            assert op.abi_binding.abi_verification_basis == "caller_unverified"
            assert isinstance(op.spec, VectorNormKernelSpec)
            assert all(t.iteration_shape == (bucket, channels) for t in op.spec.vector_terms.value.terms)
            work = VectorPhysicsKernel().build_program(op, plan.hardware_env).total_work
            assert (work.hbm_read_bytes, work.hbm_write_bytes) == (read * channels, written * channels)


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned NPU")
def test_live_channel_quantize_and_anti_quant_exact_rank_bound() -> None:
    """Exercise the real single-device operators at both signed TP4 extremums."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    width, ranks = 128, 4
    bound = 127 // ranks
    scale = torch.tensor([0, 0.5, 1, 2] * (width // 4), dtype=torch.float32)
    x = torch.tensor([bound, -bound, 0, 1], dtype=torch.float32)[:, None] * scale
    flat = x.to(device=device, dtype=torch.bfloat16)
    amax = torch.linalg.vector_norm(flat, dim=0, ord=float("inf")).float()
    channel_scale = (amax / bound).clamp_min(1e-8)
    payload = torch_npu.npu_quantize(flat, channel_scale, None, torch.int8, 1, True)
    assert payload.abs().max().item() == bound
    reduced = payload * ranks
    restored = torch_npu.npu_anti_quant(reduced, channel_scale, dst_dtype=flat.dtype)
    torch.testing.assert_close(restored.cpu(), (x * ranks).bfloat16(), rtol=0, atol=0)


def test_quant_allreduce_rejects_explicit_zero_minimum() -> None:
    with pytest.raises(ValueError, match="min_numel"):
        _compile_a2_reduction("int8", 0)


def test_legacy_quantized_allreduce_override_cannot_be_silently_ignored():
    case = compose_case("qwen3-32b", "Ascend910B4", options={"admission_mode": _PROBE, "layers": 1, "tp": 4, "quant": "bf16"})
    case = replace(case, runtime=replace(
        case.runtime,
        sharding_overrides=replace(
            case.runtime.sharding_overrides,
            quantized_allreduce=Slot.of(QuantizedAllReduceOverride(enabled=True, min_numel=Slot.of(1))),
        ),
    ))
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=1, context=32, scope="body")
    with pytest.raises(ModelingError, match="quantized_allreduce"):
        CanonicalOriginSpine(case).resolve_invocation(request)


def test_ready_skew_delays_replay_without_changing_physical_work_or_bound():
    hw = resolve_hardware_env(_A5)
    spec = CollectiveKernelSpec(payload_bytes=10_240, reduction_op_kind="sum")
    base = _standalone(hw, "allreduce", "HcclAllReduce", spec)
    skew_ns = 270_000
    staggered = replace(base, spec=replace(spec, ready_time_skew_ns=skew_ns))
    leaf = CollectiveLeaf()
    synchronous = leaf.build_program(base, hw)
    delayed = leaf.build_program(staggered, hw)
    assert synchronous.total_work == delayed.total_work
    assert synchronous.lineage.theoretical_bound == delayed.lineage.theoretical_bound
    assert delayed.stages[0].stage_id == "wait_rank_ready_skew"
    assert delayed.stages[0].latency_ms == skew_ns / 1e6
    sync_row = _check_single_kernel_step(hw, base)
    late_row = _check_single_kernel_step(hw, staggered)
    assert late_row.duration_us - sync_row.duration_us == pytest.approx(skew_ns / 1_000)
    assert late_row.l_star_us == sync_row.l_star_us


def test_replayed_rank_events_resolve_arrival_skew_once():
    hw = resolve_hardware_env(_A5)
    spec = CollectiveKernelSpec(payload_bytes=64)
    base = _standalone(hw, "allreduce", "HcclAllReduce", spec, ranks=2)
    base = leaf_occurrence(base, DefaultLeafFamilyRegistry())

    def replay(skew_ns):
        ranks = tuple(replace(
            base, occurrence_key=(rank, 0, rank, "allreduce"), spec=replace(spec, ready_time_skew_ns=skew_ns),
            stream_overlap=Slot.of(StreamOverlapContract(
                base.stream_id, "comm_hccl_tp_sp",
                wait_events=(StreamWaitHandle(f"arrival.{rank}", base.stream_id, "comm_hccl_tp_sp"),),
            )),
        ) for rank in range(2))
        plan = replace(_plan(hw, base), kernels_by_rank=tuple((rank, (op,)) for rank, op in enumerate(ranks)))
        return build_typed_replay(
            plan, ranks, _lower, external_events={"arrival.0": 0.0, "arrival.1": 1.0},
        ).kernels

    baseline = replay(0)
    early, late = replay(1_000_000)
    assert late.end_ns > 1_000_000
    assert late.start_ns - early.start_ns == pytest.approx(1_000_000, abs=1_000)
    assert (early.end_ns, late.end_ns) == tuple(row.end_ns for row in baseline)
    assert (early.l_star_us, late.l_star_us) == tuple(row.l_star_us for row in baseline)


# Only the supplied 5D2 train cells with specified A3/A5 topology are compared.
# The tolerance covers approximate backend and graph-control service, not skew.
@pytest.mark.parametrize("sku,kind,ranks,rows,width,tier,measured_us", (
    (_A3_9362, "allreduce", 4, 1, 5120, "d2d_intra_node", 12.0802),
    (_A3_9382, "allgather", 2, 1, 2048, "d2d_intra_package", 8.0237),
    (_A5, "allreduce", 4, 4, 5120, "d2d_intra_node", 15.2311),
    (_A3_9362, "allreduce", 4, 8, 5120, "d2d_intra_node", 13.4004),
    (_A3_9382, "allreduce", 2, 1, 2048, "d2d_intra_package", 9.9493),
    (_A5, "allreduce", 4, 1, 5120, "d2d_intra_node", 10.4729),
    (_A3_9362, "allreduce", 4, 16, 5120, "d2d_intra_node", 13.5802),
))
def test_tiny_synchronous_hccl_train_cells(sku, kind, ranks, rows, width, tier, measured_us):
    hw = resolve_hardware_env(sku)
    symbol = "HcclAllReduce" if kind == "allreduce" else "HcclAllGather"
    op = _standalone(hw, kind, symbol, CollectiveKernelSpec(
        collective=kind, payload_bytes=rows * width * 2,
    ), ranks=ranks, tier=tier)
    receipt = _check_single_kernel_step(hw, op)
    assert 0 < receipt.l_star_us <= receipt.duration_us
    assert receipt.duration_us == pytest.approx(measured_us, rel=0.26)


def test_a2_fp32_allgather_train_reference(record_property):
    hw = resolve_hardware_env("Ascend910B4")
    op = _standalone(hw, "allgather", "HcclAllGather", CollectiveKernelSpec(
        collective="allgather", payload_bytes=4 * 128 * 4, dtype=DTypeCode.FP32,
    ))
    receipt = _check_single_kernel_step(hw, op)
    assert 0 < receipt.l_star_us <= receipt.duration_us
    # A2 is a comparison cell outside the A3/A5 tiny-path accuracy target.
    record_property("a2_allgather_prediction_us", receipt.duration_us)
    record_property("a2_allgather_training_p50_us", 18.4803)
