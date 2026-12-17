# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Regression witnesses for the Wave 5B2 physical plan and routing contracts."""

from __future__ import annotations

import copyreg
import io
import json
import pickle
import sys
from dataclasses import fields, replace
from itertools import product
from pathlib import Path
from time import perf_counter
from types import MappingProxyType

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.evaluator import (
    _replica_replay_sources,
    event_start,
    event_time,
)
from mindie_agent.sim.hub.lowering.specs_domain import uniform_moe_routing
from mindie_agent.sim.hub.lowering.specs_matrix_attn import matrix_spec
from mindie_agent.sim.hub.lowering.types import matrix_transposes
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability, canonical_json_value
from mindie_agent.sim.ir.leaf_linkage import RoutingRealizationContract, TokenRouteWitness
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec, MxQuantEpilogueParams
from mindie_agent.sim.ir.linear_sharding import (
    AxisPartition,
    QuantFormatSpec,
    TensorShardingSpec,
    _chunk_boxes,
    derive_reshard,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PeerTraffic,
)
from mindie_agent.sim.ir.op_domain_contracts import LogicalMatrixGeometry, LogicalOpAttributes
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpPointwiseContract
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import LinearSemantics
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.collectives.directed_obligations import (
    project_directed_transport_obligations_logical,
    single_ep_cut_ms,
)
from mindie_agent.sim.prediction.collectives.protocol import lower_collective
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.network.peaks import occurrence_transport_bound_ms
from mindie_agent.sim.prediction.operators.mc2.leaf import _routing_traffic
from mindie_agent.sim.prediction.operators.moe_transport.leaf import _routed_traffic
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.json_wire import encode_json
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
)
from tests.sim._support.clean_step import compile_clean_step, compose_clean_case
from tests.sim.hub._fixtures import compile_hub_step as compile_origin_step
from tests.sim.hub._fixtures import compose_hub_case as compose_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def test_global_scale_transfer_preserves_box_origins() -> None:
    fmt = QuantFormatSpec(
        "int8", 8, 8, scale_elem_bits=8, group_shape=(2, 4), scale_domain="global_pre_shard",
    )
    box = ((1, 3), (3, 7))
    assert fmt.physical_bytes_for_box(box) == (8, 4, 0)
    local = replace(fmt, scale_domain="shard_local_requant")
    assert local.physical_bytes_for_box(box) == (8, 1, 0)
    packed = replace(fmt, scale_pack_multiple=4, second_level_scale_bits=16)
    assert packed.physical_bytes_for_box(((1, 3), (1, 3), (3, 7))) == (16, 14, 0)
    assert packed.physical_bytes_for_box(((3, 7),)) == (4, 6, 0)
    shard = AxisPartition(1, "tp", 4, per_rank_extents=(3, 4, 1, 4))
    src = TensorShardingSpec("x", (1, 12), (shard,), (0, 1, 2, 3))
    dst = replace(src, group_ranks=(0, 3, 2, 1))
    action = derive_reshard(src, dst, elem_bits=Slot.of(8), quant_format=Slot.of(fmt))
    assert next(edge.wire_bytes for step in action.steps for edge in step.directed_transfers
                if (edge.src_rank, edge.dst_rank) == (1, 3)) == 6


def test_global_scale_full_dim_groups() -> None:
    fmt = QuantFormatSpec("int8", 8, 8, scale_elem_bits=8, scale_domain="global_pre_shard")
    assert fmt.physical_bytes_for_box(((3, 7),)) == (4, 1, 0)
    assert replace(fmt, group_shape=(0, 4)).physical_bytes_for_box(((3, 7), (3, 7))) == (16, 2, 0)


def test_ring_allreduce_preserves_row_scale_groups() -> None:
    fmt = QuantFormatSpec("int8", 8, 8, scale_elem_bits=8, group_shape=(1, 0), scale_domain="global_pre_shard")
    assert _chunk_boxes(((0, 2), (0, 2), (0, 8)), 2, EMPTY_SLOT) == (
        ((0, 1), (0, 2), (0, 8)), ((1, 2), (0, 2), (0, 8)),
    )
    src = TensorShardingSpec("x", (2, 2, 8), (AxisPartition(-1, "tp", 2, is_partial_sum=True),), (0, 1))
    action = derive_reshard(src, replace(src, partitions=()), elem_bits=Slot.of(8), quant_format=Slot.of(fmt))
    assert action.kind == "allreduce"
    assert action.partition_shards == (18, 18)
    transfers = action.steps[0].directed_transfers
    assert tuple((edge.logical_bytes, edge.wire_bytes, edge.scale_bytes) for edge in transfers) == ((16, 18, 2),) * 4


def test_ring_allreduce_accepts_flat_per_rank_extents_without_an_axis() -> None:
    partition = AxisPartition(-1, "tp", 2, is_partial_sum=True, per_rank_extents=(4, 4))
    src = TensorShardingSpec("x", (2, 4), (partition,), (0, 1))
    action = derive_reshard(src, replace(src, partitions=()), elem_bits=Slot.of(8))

    assert action.kind == "allreduce"
    assert action.partition_shards == (4, 4)
    assert tuple(edge.wire_bytes for edge in action.steps[0].directed_transfers) == (4,) * 4


def test_global_scale_box_matches_full_tensor_bytes() -> None:
    fmt = QuantFormatSpec("int4", 4, 8, scale_elem_bits=8, second_level_scale_bits=16,
                          scale_pack_multiple=2, scale_domain="global_pre_shard")
    for shape, group in product(((), (0,), (7,), (2, 7), (2, 3, 7), (3, 2, 3, 7)), product((0, 1, 4), repeat=2)):
        quant = replace(fmt, group_shape=group)
        box = tuple((0, extent) for extent in shape)
        assert quant.physical_bytes_for_box(box, full_shape=shape) == quant.physical_bytes(shape)


def test_global_scale_strided_rows_use_the_full_tensor_shape() -> None:
    fmt = QuantFormatSpec("int8", 8, 8, scale_elem_bits=8, group_shape=(4, 4), scale_domain="global_pre_shard")
    full_shape = (3, 7, 8)
    box = ((0, 3), (1, 3), (3, 7))
    assert fmt.physical_bytes_for_box(box, full_shape=full_shape) == (24, 8, 0)
    assert fmt.physical_bytes_for_box(box) == (24, 6, 0)

    shard = AxisPartition(1, "tp", 2, per_rank_extents=(3, 4))
    src = TensorShardingSpec("x", full_shape, (shard,), (0, 1))
    action = derive_reshard(src, replace(src, group_ranks=(1, 0)), quant_format=Slot.of(fmt))
    assert next(edge.wire_bytes for step in action.steps for edge in step.directed_transfers
                if (edge.src_rank, edge.dst_rank) == (0, 1)) == 82


def test_separate_process_replays_declared_fields() -> None:
    options = {"tp": 2, "layers": 1, "quant": "bf16", "runtime_stack": "vllm_ascend"}
    case = compose_case("qwen3-32b", "Ascend950DT_9582", options={"admission_mode": _PROBE, **options})
    step = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=128, sequences=1, scope="model")
    spine, _, _, plan = compile_origin_step(case, step)
    assert type(plan) is PhysicalKernelPlan
    assert plan.capture_declarations and plan.directed_wire_cuts_us
    expected = spine.evaluate(plan)
    empty = replace(plan, requests_by_replica=())
    assert empty.physical_plan_sha256 != plan.physical_plan_sha256
    assert canonical_json_value(empty) != canonical_json_value(plan)
    assert spine.evaluate(empty).summary.goodput_cluster_tps == 0 < expected.summary.goodput_cluster_tps

    # Send the declared values only. The child creates its own spine from
    # the case and cannot access the compiler's projection metadata.
    code = """
import json, pickle, sys
from hashlib import sha256
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import canonical_json_value
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from tests.sim.hub._fixtures import compose_hub_case as compose_case
from mindie_agent.sim.schema.json_wire import encode_json

options, values = pickle.loads(sys.stdin.buffer.read())
case = compose_case('qwen3-32b', 'Ascend950DT_9582', options=options)
plan = PhysicalKernelPlan(**values)
receipt = CanonicalOriginSpine(case).evaluate(plan)
digest = sha256(encode_json(canonical_json_value(plan)).encode()).hexdigest()
print(json.dumps([plan.physical_plan_sha256, digest, receipt.receipt_sha256]))
"""
    from hashlib import sha256

    values = {decl.name: getattr(plan, decl.name) for decl in fields(PhysicalKernelPlan) if decl.init}
    stream = io.BytesIO()
    pickler = pickle.Pickler(stream)
    pickler.dispatch_table = {**copyreg.dispatch_table, MappingProxyType: lambda value: (dict, (dict(value),))}
    pickler.dump((options, values))
    result = run_owned(ProcessSpec(
        (sys.executable, "-c", code), Deadline.from_timeout(20),
        cwd=Path(__file__).resolve().parents[3],
        stdin_bytes=stream.getvalue(),
    ))
    assert result.exit_code == 0, result.stderr.decode()
    digest = sha256(encode_json(canonical_json_value(plan)).encode()).hexdigest()
    assert json.loads(result.stdout) == [plan.physical_plan_sha256, digest, expected.receipt_sha256]


def _routing_witness(assignments: tuple[int, ...], top_k: int) -> RoutingRealizationContract:
    peers = len(assignments)
    counts = [0] * peers
    routes = []
    for src, rows in enumerate(assignments):
        for index in range(rows):
            token, choice = divmod(index, top_k)
            dst = (src + index) % peers
            routes.append(TokenRouteWitness(src, token, choice, dst, counts[dst], len(routes)))
            counts[dst] += 1
    total = sum(assignments)
    mean = total / peers
    return RoutingRealizationContract(
        "test", "balanced" if max(counts) - min(counts) <= 1 else "skewed",
        peers, peers, peers, 0, top_k, total, assignments[0] // top_k, counts[0],
        (counts[0],), int(counts[0] > 0), mean, max(counts), max(counts) / mean if mean else 1,
        ordered_routes=tuple(routes),
    )


@pytest.mark.parametrize(("peers", "top_k"), tuple(product((2, 4, 8), (1, 2, 4, 6, 8))))
def test_uniform_pairs_match_each_ordered_route(peers: int, top_k: int) -> None:
    # Include a tail of each length, asymmetric senders, and a silent sender.
    for tail in range(top_k):
        for assignments in ((19 * top_k + tail,) * peers,
                            tuple(src * 7 * top_k + tail if src else 0 for src in range(peers))):
            exact = _routing_witness(assignments, top_k)
            compact = replace(exact, ordered_routes=(), uniform_source_assignments=assignments)
            assert tuple(compact.local_token_groups().items()) == tuple(exact.local_token_groups().items())
            group = HcclCommGroup("ep:test", tuple(range(peers)), "HCCS", "d2d_intra_node", 1.0, "direct")
            abi = ResolvedAbiCapability("moe_alltoall", "HcclAlltoAll", True, EMPTY_SLOT, "hccl",
                                        "auto_default", EMPTY_SLOT)
            for deep, stage, rank in product((False, True), ("dispatch", "combine"), range(peers)):
                spec = MoeDispatchKernelSpec(
                    variant="moe_ep_alltoall_normal" if deep else "moe_alltoall",
                    stage=stage, routing=Slot.of(exact), status_bytes=17,
                )
                encoded = replace(spec, routing=Slot.of(compact))
                assert _routed_traffic(encoded, rank, peers) == _routed_traffic(spec, rank, peers)
                op = PhysicalKernelOp((0, 0, rank, "test"), (), "moe_transport", abi, (), (), spec,
                                      0, Slot.of(group), 0, "eager", (), ())
                for status in (0, 4):
                    args = {"combine": stage == "combine", "gather": False, "status_per_peer": status}
                    assert _routing_traffic(op, encoded, 48, **args) == _routing_traffic(op, spec, 48, **args)


def test_uniform_routing_constructs_large_contract_directly() -> None:
    case = compose_case("qwen3-30b-a3b", "Ascend950DT_9582", options={"admission_mode": _PROBE, "dp": 4, "ep": 4, "layers": 1})
    step = StepRequest("prefill", admission_mode=_PROBE, tokens=16, scope="body")
    spine = CanonicalOriginSpine(case)
    graph = spine.build_logical_graph(step, spine.resolve_environment(step))
    layer = case.model.layer_plans[0]
    disp_tensor = TensorSpec("x", (46032, 2048), DTypeCode.BF16, 46032 * 2048 * 2)
    disp_node = LogicalOpNode(
        "dispatch", "alltoall", 0, "prefill", (disp_tensor,), (disp_tensor,), (), (), "alltoall",
        sharding=OpShardingContract(peer_traffic=Slot.of(PeerTraffic(
            model=Slot.of("uniform_peers"), source_bytes=(1,) * 4,
        ))),
    )
    start = perf_counter()
    for _ in range(100):
        routing = uniform_moe_routing(disp_node, "bf16", 46032, 2048, Slot.of(layer),
                                       graph.parallel, EMPTY_SLOT).value
        assert routing.uniform_source_assignments == (46032,) * 4
        assert routing.ordered_routes == ()
    assert (perf_counter() - start) / 100 < 0.01


def test_matrix_execution_cannot_override_resolved_precision_or_transposes() -> None:
    mat_tensor = TensorSpec("x", (4, 8, 16), DTypeCode.BF16, 4 * 8 * 2)
    mat_node = LogicalOpNode(
        "mat", "qkv_projection", 0, "prefill", (mat_tensor,), (mat_tensor,), (), (), "qkv_projection",
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(4, 8, 16))),
        semantics=Slot.of(LinearSemantics(transpose_a=False, transpose_b=True)),
        ports=OpPortContract(),
        quant=OpQuantContract(
            linear_method=Slot.of("w8a8"),
            input_format=Slot.of(DTypeCode.INT8),
            input_dtype=Slot.of(DTypeCode.FP16),
            weight_dtype=Slot.of(DTypeCode.INT8),
            weight_format=Slot.of(DTypeCode.FP16),
            output_format=Slot.of(DTypeCode.BF16),
            output_dtype=Slot.of(DTypeCode.FP16),
            compute_format=Slot.of(DTypeCode.INT8),
            weight_layout=Slot.of("NZ"),
        ),
        execution=OpExecutionContract(
            operands=Slot.of(OperandExecutionDeclaration(is_a_trans=Slot.of(True))),
            matrix=Slot.of(MatrixExecutionDeclaration(
                b_transposed=Slot.of(False), mx_quant=Slot.of(MxQuantEpilogueParams(epilogue_activation="silu")),
            )),
            pointwise=OpPointwiseContract(activation=Slot.of("gelu")),
        ),
        provenance=OpaqueProvenance.from_diagnostic("transpose_a", "true"),
    )
    spec = matrix_spec(mat_node, "bf16", EMPTY_SLOT, "qkv_projection")
    assert (spec.dtype_a, spec.dtype_b, spec.output_dtype, spec.layout_b) == ("int8", "int8", "bf16", "NZ")
    assert (spec.transpose_a, spec.transpose_b) == (False, True)
    assert spec.mx_quant.value.epilogue_activation == "silu"


def test_group_list_type_prefers_the_semantic_declaration() -> None:
    shape = (5, 8, 16)
    grp_tensor = TensorSpec("x", shape, DTypeCode.BF16, 5 * 8 * 2)
    grp_node = LogicalOpNode(
        "grouped", "grouped_gemm", 0, "prefill", (grp_tensor,), (grp_tensor,), (), (), "grouped_gemm",
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(*shape))),
        semantics=Slot.of(LinearSemantics(group_list_encoding="count")),
        execution=OpExecutionContract(matrix=Slot.of(MatrixExecutionDeclaration(group_list_values=Slot.of((2, 3))))),
        provenance=OpaqueProvenance.from_diagnostic("group_list_type", "cumsum"),
    )
    grouped = matrix_spec(grp_node, "bf16", EMPTY_SLOT, "grouped_gemm").grouped.value
    assert (grouped.group_list_type, grouped.group_rows) == ("count", (2, 3))


@pytest.mark.parametrize("a_key,b_key", [("transpose_a", "transpose_b"), ("is_a_trans", "is_b_trans"),
                                        ("is_a_trans", "b_transposed")])
def test_matrix_transposes_use_explicit_semantics(a_key: str, b_key: str) -> None:
    shape = (4, 8, 16)
    mat_tensor = TensorSpec("x", shape, DTypeCode.BF16, 4 * 8 * 2)
    mat_node = LogicalOpNode(
        "mat", "qkv_projection", 0, "prefill", (mat_tensor,), (mat_tensor,), (), (), "qkv_projection",
        semantics=Slot.of(LinearSemantics(transpose_a=False, transpose_b=False)),
        provenance=OpaqueProvenance.from_diagnostic(a_key, "true").merged(
            OpaqueProvenance.from_diagnostic(b_key, "true"),
        ),
    )
    assert matrix_transposes(mat_node) == (False, False)


@pytest.mark.parametrize("variable", [False, True])
def test_alltoall_framing_follows_each_directed_shard_and_skips_local_copies(variable: bool) -> None:
    case = compose_clean_case(
        "deepseek-v3", "Ascend950DT_9582", admission_mode=_PROBE, tp=4, ep=4, layers=4,
    )
    topology = Topology(case.machine, case.runtime.parallel)
    group = (0, 1, 2, 3)
    family = "alltoallv" if variable else "alltoall"
    sizes = (0, 1, 4096, 4097)
    matrix = tuple(sizes[src:] + sizes[:src] if variable else sizes for src in group)
    plan = lower_collective(
        family, group, topology, sum(sizes), group_axis="ep", dtype="bytes",
        explicit_shards=None if variable else sizes, peer_matrix=matrix if variable else None,
    )
    assert dict(plan.self_copy_bytes_by_rank) == {i: matrix[i][i] for i in group}
    edges = {(i, j): matrix[i][j] for i in group for j in group if i != j and matrix[i][j]}
    phase, = plan.phases
    assert len(phase.transfers) == len(edges)
    mtu, frame = plan.band.payload_bytes_per_frame, plan.band.wire_bytes_per_frame
    for edge in phase.transfers:
        payload = edges.pop((edge.source, edge.destination))
        frames = (payload + mtu - 1) // mtu
        wire = frames * frame if plan.band.short_final_frame_policy == "pad_full_frame" else payload + frames * (frame - mtu)
        assert (edge.payload_bytes, edge.frames, edge.wire_bytes) == (payload, frames, wire)
        assert edge.hops[0].source == edge.source and edge.hops[-1].destination == edge.destination
        caps = [h.flow_cap_bytes_per_ms for h in edge.hops if h.flow_cap_bytes_per_ms is not None]
        assert edge.flow_cap_bytes_per_ms == min(caps, default=None)
    assert not edges


def test_sparse_ep_replay_preserves_busy_and_idle_schedules_and_local_signals() -> None:
    case = compose_clean_case(
        "deepseek-v3", "Ascend950DT_9582", admission_mode=_PROBE, tp=8, dp=4, ep=32,
        layers=4, max_model_len=65, max_num_seqs=1, max_num_batched_tokens=1,
        graph_capture_mode="none", moe_comm_mode="alltoall",
    )
    request = StepRequest("decode", 1, 64, (1, 0, 0, 0), scope="body", admission_mode=_PROBE)
    spine, _, graph, plan = compile_clean_step(case, request)
    topology = Topology(case.machine, case.runtime.parallel)
    # Compare the streaming EP cut to the independently published full
    # per-source resource receipt on both the live and the padding ranks.
    cuts = []
    for replica, nodes in graph.nodes_by_rank[:2]:
        for node in nodes:
            cut = single_ep_cut_ms(node, topology, replica)
            if not cut.present:
                continue
            projected = project_directed_transport_obligations_logical((node,), topology=topology, replica=replica)
            service = occurrence_transport_bound_ms(obligations=projected[node.op_id]["receipt"])
            assert service is not None and cut.value == service[0]
            cuts.append((replica, cut.value))
    assert any(replica == 0 and ms > 0 for replica, ms in cuts)
    assert any(replica == 1 and ms == 0 for replica, ms in cuts)

    kernels = tuple(op for _, ops in plan.kernels_by_rank for op in ops)
    submitted = spine._submit_independent(plan, kernels, primitive_table=spine.primitive_table)
    assert submitted.replay_dies == {0: 0, 8: 8, 16: 8, 24: 8}
    assert {replica for replica, _ in submitted.events} == {0, 1}
    assert set(submitted.completion) == set(submitted.occurrences)
    full = spine.evaluate(plan, scope=request.scope, reuse_periodic_lowering=False)
    replay = spine.evaluate(plan, scope=request.scope, reuse_periodic_lowering=True)
    assert full == replay
    assert full.receipt_sha256 == replay.receipt_sha256

    # Rewire a real idle wait to a different replica. Even with identical
    # local leaf work, the dependency prevents independent replay.
    leaves = dict(submitted.leaves)
    key, leaf = next((k, v) for k, v in leaves.items() if k[0] == 2 and v.source.stream_overlap.wait_events)
    overlap = leaf.source.stream_overlap
    wait, = overlap.wait_events
    other, = leaves[1, key[1]].source.stream_overlap.wait_events
    assert wait.event_id != other.event_id
    redirected = replace(overlap, wait_events=(replace(wait, event_id=other.event_id),))
    leaves[key] = replace(leaf, source=replace(leaf.source, stream_overlap=redirected))
    assert _replica_replay_sources(
        submitted.occurrences, leaves, dict(plan.capture_declarations), submitted.cuts, submitted.engine.resources,
    ) == {}


def test_replica_replay_accepts_rank_local_buffers_only() -> None:
    def _compile_a2(moe_comm_mode: str | None = None):
        opt = (
            OptimizationSpec(moe_comm_mode=moe_comm_mode, graph_capture="eager")
            if moe_comm_mode is not None
            else OptimizationSpec(graph_capture="eager")
        )
        spec = SimulationSpec(
            model="qwen3-30b-a3b",
            hardware=HardwareTarget(sku="Ascend910B4", num_devices=4),
            parallel=ParallelSpec(dp=4, tp=1, ep=4),
            opt=opt,
            expert=ExpertOverrides(layers=1),
            admission_tier="structural_probe",
        )
        compiled = compile_logical_step(
            resolve_step(resolve_scenario(spec, enforce_production_admission=False), DecodeRequest(bs=1, ctx=244)),
        )
        case_out = compiled.build_result.deployment.as_case()
        return case_out, CanonicalOriginSpine(case_out), compiled.physical_plan

    case, spine, plan = _compile_a2("alltoall")
    kernels = tuple(op for _, ops in plan.kernels_by_rank for op in ops)
    submitted = spine._submit_independent(plan, kernels, primitive_table=spine.primitive_table)
    replay_dies = dict.fromkeys(range(4), 0)
    assert submitted.replay_dies == replay_dies
    _, default_spine, default_plan = _compile_a2()
    assert default_spine._submit_independent(
        default_plan, tuple(op for _, ops in default_plan.kernels_by_rank for op in ops),
        primitive_table=default_spine.primitive_table,
    ).replay_dies == {}

    occurrences = dict(submitted.occurrences)
    key, op, index = next(
        (key, op, index)
        for key, op in occurrences.items() if op.occurrence_key[2] == 1
        for index, port in enumerate(op.input_ports) if port.producer_op_id == "r1:embedding_weight"
    )
    ports = list(op.input_ports)
    ports[index] = replace(
        ports[index],
        producer_op_id="r0:embedding_weight",
        producer_kind="persistent_buffer",
        producer_rank=0,
    )
    occurrences[key] = replace(op, input_ports=tuple(ports))
    replay_inputs = (submitted.leaves, dict(plan.capture_declarations), submitted.cuts, submitted.engine.resources)
    assert _replica_replay_sources(submitted.occurrences, *replay_inputs) == replay_dies
    assert _replica_replay_sources(occurrences, *replay_inputs) == {}

    local = {key: op for key, op in submitted.occurrences.items() if op.occurrence_key[2] in (1, 2)}
    # The first submission may share the rank-zero service program. A subset
    # that excludes its owner needs its own rank-local lowering before replay.
    local_leaves = {key: spine.lower_kernel(op, plan.hardware_env) for key, op in local.items()}
    local_inputs = (local_leaves, dict(plan.capture_declarations), submitted.cuts, submitted.engine.resources)
    assert _replica_replay_sources(local, *local_inputs) == {1: 1, 2: 1}
    for field, port_index in (("input_ports", index), ("output_ports", 0)):
        foreign = local.copy()
        for die in (1, 2):
            peer_key = (die, key[1])
            peer = local[peer_key]
            ports = list(getattr(peer, field))
            ports[port_index] = replace(
                ports[port_index],
                producer_op_id="r0:buffer",
                producer_kind="persistent_buffer",
                producer_rank=0,
            )
            foreign[peer_key] = replace(peer, **{field: tuple(ports)})
        assert _replica_replay_sources(foreign, *local_inputs) == {}

    fresh = PhysicalKernelPlan(**{decl.name: getattr(plan, decl.name) for decl in fields(PhysicalKernelPlan) if decl.init})
    assert CanonicalOriginSpine(case).evaluate(fresh).receipt_sha256 == spine.evaluate(plan).receipt_sha256


@pytest.mark.parametrize(("sku", "mode", "eager"), [
    ("Ascend910_9362", "AI_CPU", False), ("Ascend910_9362", "AIV", False),
    ("Ascend910_9382", "AIV", False), ("Ascend910_9362", "AIV", True),
])
def test_a3_collectives_omit_synthetic_aicpu_companions(sku: str, mode: str, eager: bool) -> None:
    options = {"tp": 2, "layers": 1, "quant": "bf16"}
    if eager:
        options["graph_capture_mode"] = "none"
    case = compose_case("qwen3-8b", sku, options={"admission_mode": _PROBE, **options})
    spine = CanonicalOriginSpine(case)
    step = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=128, scope="model")
    environment = spine.resolve_environment(step)
    hw = environment.hardware
    assert hw.runtime_env.value.hccl_op_expansion_mode == "AIV"
    if mode == "AI_CPU":
        hw = replace(hw, runtime_env=Slot.of(replace(hw.runtime_env.value, hccl_op_expansion_mode="AI_CPU")))
    invocation = spine.resolve_invocation(step, environment=replace(environment, hardware=hw))
    compiled = spine.compile_invocation(invocation.program, invocation)
    plan = compiled.physical_plan
    kernels = {op.occurrence_key: op for _, ops in plan.kernels_by_rank for op in ops}
    collectives = [op for op in kernels.values() if op.family in {"allreduce", "allgather"} and op.hccl_group.present]
    assert {op.family for op in collectives} == {"allreduce", "allgather"}
    companions = [op for op in kernels.values() if op.occurrence_key[-1].endswith(".aicpu_comm")]
    if mode == "AI_CPU":
        assert len(companions) == len(collectives)
        expected_symbols = {"allreduce": "allreduceAicpuKernel", "allgather": "allgatherAicpuKernel"}
        for op in collectives:
            companion_key = (*op.occurrence_key[:3], f"{op.occurrence_key[-1]}.aicpu_comm")
            companion = kernels[companion_key]
            assert companion.family == "aicpu_comm"
            assert companion.source_logical_ids == ()
            assert companion.abi_binding.aclnn_symbol == expected_symbols[op.family]
            assert companion.abi_binding.device_kernel_expansion == (expected_symbols[op.family],)
            assert op.spec.aicpu_launch_externalized is True
            assert companion_key[-1] in op.control_deps
            assert op.abi_binding.device_kernel_expansion == (
                ("hcom_allReduce_",) if op.family == "allreduce" else ("hcom_allGather_",)
            )
    else:
        assert companions == []
        assert all(op.spec.aicpu_launch_externalized is False for op in collectives)
    assert {op.abi_binding.hccl_expansion_mode.value for op in collectives} == {mode}
    assert plan.verify_work_conservation().value.is_clean is True
    assert spine.evaluate(plan).summary.step_span_ns > 0


def test_a5_captured_rope_has_closed_launch_only_companions() -> None:
    case = compose_case("qwen3-8b", "Ascend950DT_9582", options={"admission_mode": _PROBE, "tp": 1, "layers": 1})
    step = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=128, scope="model")
    spine, _, _, plan = compile_origin_step(case, step)
    kernels = {op.occurrence_key: op for _, ops in plan.kernels_by_rank for op in ops}
    fused = [op for op in kernels.values() if op.abi_binding.aclnn_symbol == "split_qkv_rmsnorm_rope_simt_kernel"]
    assert fused and all(op.capture_mode != "eager" for op in fused)
    plan.validate_executable_abis()
    for op in fused:
        companion = kernels[(*op.occurrence_key[:3], op.occurrence_key[-1] + ".rope_precompute")]
        assert companion.capture_mode == op.capture_mode
        assert companion.capture_eligibility == op.capture_eligibility
        assert companion.occurrence_key[-1] in op.control_deps
        assert {port.producer_op_id for port in companion.input_ports} <= {buf.buffer_id for buf in plan.persistent_buffers}
        assert len(companion.outputs) == len(companion.output_ports) == 1
        assert companion.output_ports[0].port_name == "cos_sin_table"
        leaf = spine.lower_kernel(companion, plan.hardware_env).source
        assert leaf.emitted_ports == companion.output_ports
        assert leaf.floor.minimum_ms > 0
        assert leaf.total_work.hbm_read_bytes == leaf.total_work.hbm_write_bytes == leaf.total_work.hccl_bytes == 0
    assert spine.evaluate(plan).summary.step_span_ns > 0


def test_capture_group_bills_replay_when_rope_precompute_is_first() -> None:
    case = compose_case("qwen3-8b", "Ascend950DT_9582", options={"admission_mode": _PROBE, "tp": 1, "layers": 1})
    step = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=128, scope="model")
    spine, _, _, plan = compile_origin_step(case, step)
    kernels = {op.occurrence_key: op for _, ops in plan.kernels_by_rank for op in ops}
    parent = next(op for op in kernels.values() if op.abi_binding.aclnn_symbol == "split_qkv_rmsnorm_rope_simt_kernel")
    companion = kernels[(*parent.occurrence_key[:3], parent.occurrence_key[-1] + ".rope_precompute")]
    parent_key = (parent.occurrence_key[0], parent.occurrence_key[-1])
    companion_key = (companion.occurrence_key[0], companion.occurrence_key[-1])

    parent = replace(parent, data_deps=(), control_deps=())
    parent_ops = (parent,)
    companion_ops = (replace(companion, control_deps=()), replace(parent, control_deps=(companion_key[1],)))
    parent_only = spine._submit_independent(
        replace(plan, kernels_by_rank=((parent_key[0], parent_ops),)), parent_ops,
        primitive_table=spine.primitive_table,
    )
    with_companion = spine._submit_independent(
        replace(plan, kernels_by_rank=((parent_key[0], companion_ops),)), companion_ops,
        primitive_table=spine.primitive_table,
    )

    parent_start, parent_submit, _, _ = parent_only.dispatch[parent_key]
    companion_start, companion_submit, _, _ = with_companion.dispatch[companion_key]
    expected_replay_ms = event_time(parent_submit) - event_start(parent_start)
    assert expected_replay_ms > 0
    assert event_time(companion_submit) - event_start(companion_start) == pytest.approx(expected_replay_ms)
    assert with_companion.capture.graph_replay_count == parent_only.capture.graph_replay_count == 1
    assert parent_key not in with_companion.dispatch
