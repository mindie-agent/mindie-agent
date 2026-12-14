# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 5R0 red examples for the typed L0 contracts."""

from dataclasses import dataclass, fields, is_dataclass, make_dataclass, replace
from enum import Enum
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
from itertools import product
from pkgutil import walk_packages
from sys import version_info

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import ir
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.leaf_program import FabricPortBinding, PipeWorkTerm, fabric_pipe_work
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.json_wire import encode_json, project_json
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def qwen_spine():
    return CanonicalOriginSpine(compose_case("qwen3-32b", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "layers": 1, "tp": 2, "quant": "bf16", "runtime_stack": "vllm_ascend",
    }))


@pytest.fixture(scope="module")
def qwen(qwen_spine):
    request = StepRequest("decode", admission_mode=_PROBE, context=128, scope="model")
    env = qwen_spine.resolve_environment(request)
    invocation = qwen_spine.resolve_invocation(request, environment=env)
    graph = invocation.logical_graph
    return graph, qwen_spine.compile_physical_plan(invocation.program, invocation)


def _with_op(plan, old, new):
    return replace(plan, kernels_by_rank=tuple(
        (rank, tuple(new if op is old else op for op in kernels))
        for rank, kernels in plan.kernels_by_rank
    ))


def test_physical_ports_closed(qwen):
    _, plan = qwen
    plan.validate_executable_abis()
    op = next(op for _, ops in plan.kernels_by_rank for op in ops if op.occurrence_key[-1] == "embedding_allreduce")
    port, *rest = op.input_ports
    assert port.producer_op_id == "embedding.mask"
    masked = next(k for _, ops in plan.kernels_by_rank for k in ops if k.occurrence_key[-1] == port.producer_op_id)
    assert masked.input_ports[0].producer_op_id == "embedding"
    for broken, error in (
        (replace(port, producer_port_name="nonexistent_output"), "dangling_input_port_producer_port"),
        (replace(port, dtype=ir.DTypeCode.FP32), "input_port_dtype_mismatch"),
        (replace(port, producer_port_name=""), "missing_input_port_producer_port_name"),
    ):
        candidate = _with_op(plan, op, replace(op, input_ports=(broken, *rest)))
        with pytest.raises(ModelingError, match=rf"{error}:.*embedding_allreduce:.*embedding"):
            candidate.validate_executable_abis()


def test_physical_wire_transfers_and_fabric_pipe_work_are_sealed(qwen):
    _, plan = qwen
    op = next(op for _, ops in plan.kernels_by_rank for op in ops if op.occurrence_key[-1] == "embedding_allreduce")
    route = ir.PhysicalRouteKey(0, 1, "roce", "rail0")
    port = ir.FabricPortKey("nic_port", 0, "rail0", "tx")
    transfer = ir.DirectedWireTransfer(route, port, 64)
    spec = ir.AicpuCommKernelSpec(comm_domain="TP", group_ranks=(0, 1), transfers=(transfer,))
    greater = replace(spec, transfers=(replace(transfer, byte_count=128),))

    assert type(transfer) is ir.AicpuCommTransfer
    assert not isinstance(spec, ir.CollectiveKernelSpec)
    assert spec.kind in ir.LEAF_SPEC_KINDS
    first = _with_op(plan, op, replace(op, spec=spec))
    second = _with_op(plan, op, replace(op, spec=greater))
    assert first.physical_plan_sha256 != second.physical_plan_sha256
    assert ir.canonical_json_value(first) != ir.canonical_json_value(second)

    work = fabric_pipe_work("hccl_tx", 64, port, 1.0)
    assert isinstance(work, PipeWorkTerm) and work.fabric.present
    assert ir.canonical_sha256(work) != ir.canonical_sha256(replace(work, fabric=EMPTY_SLOT))
    assert ir.canonical_sha256(work) != ir.canonical_sha256(
        replace(work, fabric=ir.Slot.of(replace(work.fabric.value, port_rate=2.0)))
    )
    assert ir.canonical_sha256(work) != ir.canonical_sha256(
        replace(work, fabric=ir.Slot.of(replace(work.fabric.value, port=replace(port, port_or_rail_id="rail1"))))
    )
    for bad_rate in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="invalid_fabric_port_rate"):
            FabricPortBinding(port, bad_rate)


def test_canonical_wire_bijection():
    encode = ir.canonical_json_value
    digest = ir.canonical_sha256
    assert ir.CANONICAL_WIRE_VERSION == "sim.canonical_wire/2"
    assert encode(ir.Slot()) == {"$slot": False}
    assert encode(ir.Slot.of(ir.Slot())) == {"$slot": True, "v": {"$slot": False}}
    assert encode(-0.0) == encode(0.0) == {"$f64": "0x0000000000000000"}
    assert digest(-0.0) == digest(0.0)
    assert encode(Fraction(1, 2)) == {"$fraction": [1, 2]}
    assert encode(ir.DTypeCode.FP16) == {
        "$enum": "mindie_agent.sim.ir.bindings.DTypeCode.FP16", "value": "fp16",
    }
    assert encode(ir.Metric.present(1)) == {"$metric": "present", "v": 1}
    assert encode(ir.Metric.unobserved()) == {"$metric": "unobserved"}
    assert encode(frozenset({2, 1})) == {"$frozenset": [1, 2]}
    assert encode({"$slot": False, "0": "first"}) == {"$map": [["$slot", False], ["0", "first"]]}
    for left, right in (
        (ir.Slot(), ir.Slot.of(ir.Slot())), (1, 1.0), (True, 1), (Fraction(1, 2), 0.5),
        ((1, 2), [1, 2]), ({"$slot": False}, ir.Slot()), (ir.DTypeCode.FP16, "fp16"),
    ):
        assert digest(left) != digest(right)
    assert type(encode(True)) is bool
    for value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ModelingError, match="canonical_wire_nonfinite_float"):
            encode(value)

    @dataclass(frozen=True, slots=True)
    class IncompleteRecord:
        amount: int

        def canonical_fields(self, encode):
            return {"unexpected": encode(self.amount)}

    with pytest.raises(ModelingError, match=r"canonical_fields_mismatch:.*missing=\['amount'\]:extra=\['unexpected'\]"):
        encode(IncompleteRecord(1))


def test_canonical_wire_distinguishes_same_qualname_across_modules():
    def canonical_fields(self, encode):
        return {"value": encode(self.value)}

    def record(module):
        namespace = {"canonical_fields": canonical_fields}
        if version_info >= (3, 12):
            return make_dataclass(
                "Record", [("value", int)], frozen=True, slots=True, module=module, namespace=namespace,
            )(1)
        namespace["__module__"] = module
        return make_dataclass("Record", [("value", int)], frozen=True, slots=True, namespace=namespace)(1)

    first, second = (record(module) for module in ("first_module", "second_module"))
    enum_first, enum_second = (
        Enum("Kind", {"ITEM": 1}, module=module).ITEM
        for module in ("first_module", "second_module")
    )
    for left, right in ((first, second), (enum_first, enum_second)):
        assert type(left).__qualname__ == type(right).__qualname__
        assert ir.canonical_json_value(left) != ir.canonical_json_value(right)
        assert ir.canonical_sha256(left) != ir.canonical_sha256(right)


def test_canonical_hash_matches_sorted_json(qwen, qwen_spine):
    graph, plan = qwen
    receipt = qwen_spine.evaluate(plan)
    for value in (
        graph, plan, receipt, ir.Slot(), ir.Slot.of("昇腾"), ir.Metric.present(-0.0),
        ir.Metric.unobserved(), ir.Metric.not_applicable(), ir.DTypeCode.FP16, Fraction(1, 3),
        frozenset({3, 1, "昇腾", '"', "\\"}), {"z": "/", "a": True, "昇腾": [None, JsonNull.NULL]},
        None, JsonNull.NULL, False, -1, 1.5, '昇腾"\\', (1, "昇腾"),
    ):
        expected = sha256(encode_json(ir.canonical_json_value(value)).encode("utf-8"))
        assert ir.canonical_sha256(value) == expected.hexdigest()


def test_request_view_keeps_legacy_projection_and_v2_field_order():
    view = RequestView.create("request", 1, 8, True, "decode", prefix_cache_key="p", prefix_generation=2)
    projected = project_json(view)
    assert projected["prefix_cache_key"] == "p"
    assert projected["prefix_generation"] == 2
    wire = ir.canonical_json_value(view)
    assert [key for key, _ in wire["fields"]] == [field.name for field in fields(view)]
    canonical_fields = dict(wire["fields"])
    assert canonical_fields["draft_acceptance_resolved"] is False
    assert canonical_fields["prefix_identity"] == {
        "$type": "mindie_agent.sim.schema.workload.PrefixIdentity",
        "fields": [["cache_key", "p"], ["generation", 2]],
    }


def test_positive_lag_credit_and_cut_red_examples():
    unit = ir.PositiveLagWindowSpec("writer", 1, 1, (ir.LagReaderEdge("reader", 1),))
    audit = ir.validate_positive_lag_window(unit)
    assert audit.reader_bindings == (ir.ReaderCreditBinding("reader", 1, (-1,), 0, 0),)
    assert audit.zero_overwrite_verified and audit.epilogue_steps == 1 and not audit.carry_out.present
    with pytest.raises(ModelingError, match="positive_lag_credit_overwrite_violation"):
        ir.validate_positive_lag_window(unit, override_credit_lag=ir.Slot.of(1))

    carry_mode = ir.TerminalLagMode.LIVE_OUT_CARRY
    short = ir.PositiveLagWindowSpec("writer", 2, 1, (ir.LagReaderEdge("reader", 2),), carry_mode)
    manifest = ir.export_carry_out_manifest(short)
    assert manifest.live_entries == (
        ir.CarryOutEntry(-2, 1, ("reader",)), ir.CarryOutEntry(-1, 0, ("reader",)),
    )
    assert manifest.next_slot_phase == 1
    assert ir.verify_two_window_splice(short, replace(short, initial_slot_phase=1))
    with pytest.raises(ModelingError, match="positive_lag_carry_out_clamped_live_seed"):
        ir.validate_positive_lag_window(short, clamp_carry_out_to_zero=True)
    with pytest.raises(ModelingError, match="InsufficientRingBufferSlots:ring_slots=1:max_lag=2"):
        replace(short, ring_slots=1)
    with pytest.raises(ModelingError, match="positive_lag_splice_phase_mismatch"):
        ir.verify_two_window_splice(short, short)

    mixed = ir.PositiveLagWindowSpec(
        "writer", 4, 2, (ir.LagReaderEdge("fast", 1), ir.LagReaderEdge("slow", 3)), carry_mode, 3,
    )
    audit = ir.validate_positive_lag_window(mixed)
    assert tuple(binding.credit_return_lag for binding in audit.reader_bindings) == (3, 1)
    assert tuple(entry.pending_readers for entry in audit.carry_out.value.live_entries) == (
        ("slow",), ("slow",), ("fast", "slow"),
    )
    with pytest.raises(ModelingError, match="positive_lag_credit_overwrite_violation"):
        ir.validate_positive_lag_window(mixed, override_credit_lag=ir.Slot.of(4))


def test_exhaustive_small_ring_splices():
    for slots in range(1, 5):
        for lag, phase, first_steps, second_steps, terminal in product(
            range(1, slots + 1), range(slots), range(1, 4), range(1, 4), ir.TerminalLagMode,
        ):
            first = ir.PositiveLagWindowSpec(
                "writer", slots, first_steps, (ir.LagReaderEdge("a", 1), ir.LagReaderEdge("b", lag)),
                ir.TerminalLagMode.LIVE_OUT_CARRY, phase,
            )
            second = replace(
                first, window_steps=second_steps, initial_slot_phase=(phase + first_steps) % slots,
                terminal_mode=terminal,
            )
            assert ir.verify_two_window_splice(first, second)


def test_transfer_refinement_charges_host_ddr_only_for_staged_transfer():
    direct = ir.OneHopDirectDma(payload_bytes=64)
    staged = ir.TwoHopHostStaged(
        bounce_lease=ir.BounceBufferLease(ir.MemoryPoolTier.HOST_DRAM, 2, 64), payload_bytes=64,
    )
    assert direct.host_ddr_write_bytes == direct.host_ddr_read_bytes == 0
    assert staged.host_ddr_write_bytes == staged.host_ddr_read_bytes == 64
    with pytest.raises(ModelingError, match="host_staged_transfer_exceeds_bounce_slot"):
        replace(staged, payload_bytes=65)


def test_closed_operator_families_are_canonical_records():
    reduction = ir.LinearSemantics().reduction
    cache_plane = ir.QuantPlaneSpec("unquantized", ir.DTypeCode.BF16)
    cp = ir.ContextParallelSemantics(1, 2, "kv_head_striped", reduction, "varlen_prefix")
    cast = ir.CastConversionSpec(ir.DTypeCode.FP32, ir.DTypeCode.BF16, ir.RoundingMode.RNE,
                                 ir.SaturationMode.IEEE_OVERFLOW)
    state = ir.RecurrentStatePlaneSpec("gdn_recurrent_ssm", (16,), ir.DTypeCode.FP32, 0)
    choice = ir.OrderedTokenChoiceTable(1, 2, ((0, 1),))
    branches: tuple[ir.OpAlgebraicSemantics, ...] = (
        ir.LinearSemantics(),
        ir.AttentionSemantics(
            variant="mha_gqa", q_heads_local=8, kv_heads_local=2, qk_nope_dim=64, qk_rope_dim=64, v_head_dim=128,
            kv_lora_rank=EMPTY_SLOT, softmax_scale=0.125, score_reduction=reduction, mask_kind="causal",
            sliding_window=EMPTY_SLOT, has_attention_sinks=False, position_convention="paged_slot_index",
            k_cache_plane=cache_plane, v_cache_plane=cache_plane, kv_owner_layer_id=0, cp_semantics=ir.Slot.of(cp),
        ),
        ir.SparseIndexerSemantics("lightning_fp16", 8, 128, 16, 4, 0, reduction),
        ir.RotaryPositionalSemantics("neox_1d", 128, (128,), "cached_cos_sin_index"),
        ir.NormPointwiseSemantics(
            op_kind="rmsnorm", eps=ir.Slot.of(1e-6), gamma_offset=1.0, has_weight=True, has_norm_bias=False,
            residual_order="none", gated_norm_order="none", variance_reduction=ir.Slot.of(reduction),
            activation=ir.ActivationScalarSpec("none"), cast_spec=ir.Slot.of(cast),
        ),
        ir.RecurrentSemantics(
            mechanism="gdn_recurrent_step", q_heads_local=1, k_heads_local=1, v_heads_local=1,
            head_k_dim=16, head_v_dim=16, conv_kernel_size=EMPTY_SLOT, wy_transform_enabled=False,
            ssm_state_plane=ir.Slot.of(state), conv_state_plane=EMPTY_SLOT,
        ),
        ir.MoeRoutingSemantics(
            "gate_select", 64, 64, (0, 1), ir.GroupedTopkScoreSelector(top_k=2), ir.ExpertLogitWeightLaw(),
            choice_witness=ir.Slot.of(choice),
        ),
        ir.SpeculationSamplingSemantics("draft_propose", False, "none", 1),
        ir.EmbeddingSemantics(0, 128, 0), ir.AuxiliaryModelSemantics("vit_patch_conv"),
        ir.CollectiveSemantics("allreduce", "tp", (0, 1)), ir.TransferOffloadSemantics(),
        ir.op_semantics.VectorSemantics((), (), ()),
    )
    assert len(branches) == len(ir.OP_SEMANTICS_FAMILY_TAGS) == len({ir.canonical_sha256(op) for op in branches}) == 13
    assert {op.family_tag for op in branches} == ir.OP_SEMANTICS_FAMILY_TAGS
    for spec in (*branches, ir.TopkScoreSelector(), ir.HashTableIdSelector(), ir.UniformConstantWeightLaw(0.5)):
        assert [name for name, _ in ir.canonical_json_value(spec)["fields"]] == [field.name for field in fields(spec)]


def test_moe_router_numerics():
    weights = ir.evaluate_moe_routing_weights
    v2 = ir.ExpertLogitWeightLaw(renormalize_selected=False)
    assert weights((0.0,) * 35, (7, 12), v2) == (1 / 35, 1 / 35)
    selected = replace(v2, score_domain="selected_topk_after_gather")
    assert weights((0.0,) * 35, (7, 12), selected) == (0.5, 0.5)

    v4 = ir.ExpertLogitWeightLaw(
        score_fn="sqrtsoftplus", denom_mode="sum_plus_eps", explicit_eps=1e-20, routed_scaling_factor=1.5,
    )
    low, high = weights((-1000.0, 1000.0), (0, 1), v4)
    assert (low, high) == (0.0, 1.5)
    assert weights((1000.0, -1000.0), (0, 1), v4) == (high, low)
    assert weights((-40.0,), (0,), replace(v4, explicit_eps=1e-8))[0] < 1.5

    fp16 = replace(v4, denom_mode="max_sum_finfo_tiny", compute_dtype=ir.DTypeCode.FP16)
    assert weights((-17.0, -100.0), (0, 1), fp16) == (1.5, 0.0)
    assert weights((-100.0, -100.0), (0, 1), fp16) == (0.0, 0.0)
    tiny = replace(fp16, score_fn="identity", routed_scaling_factor=1.0)
    assert weights((2.0**-24,), (0,), tiny) == (2.0**-10,)
    for dtype in (ir.DTypeCode.BF16, ir.DTypeCode.FP32):
        assert weights((2.0**-127,), (0,), replace(tiny, compute_dtype=dtype)) == (0.5,)
    plain = replace(tiny, compute_dtype=ir.DTypeCode.FP32, denom_mode="plain_sum")
    floor = replace(plain, denom_mode="max_sum_explicit_floor", explicit_eps=8.0)
    assert weights((1.0, 3.0), (1, 0), plain) == (0.75, 0.25)
    assert weights((1.0, 3.0), (1, 0), floor) == (0.375, 0.125)
    sigmoid = replace(plain, score_fn="sigmoid", renormalize_selected=False)
    assert weights((-1000.0, 1000.0), (0, 1), sigmoid) == (0.0, 1.0)
    assert weights((), (3, 2), ir.UniformConstantWeightLaw(constant_weight=0.5)) == (0.5, 0.5)


def test_logical_admission_rejects_phantom_nodes_and_swapped_ports(qwen):
    base, _ = qwen
    tensor = ir.TensorSpec("hidden", (8,), ir.DTypeCode.BF16, 16)
    producer = ir.LogicalOpNode("producer", "linear", 0, "decode", (), (tensor,), (), (), "linear")
    consumer = ir.LogicalOpNode(
        "consumer", "attention", 0, "decode", (tensor, replace(tensor, name="key"), replace(tensor, name="value")),
        (tensor,), (), (), "attention",
    )
    cache = replace(
        producer, op_id="cache", semantic_kind="cache_store", logical_outputs=(),
        logical_attrs=LogicalOpAttributes(cache_store_kind=ir.Slot.of("gqa_kv"), cache_kind=ir.Slot.of("gqa")),
    )
    nodes = (producer, consumer, cache)
    graph = replace(base, nodes_by_rank=((0, nodes),), state_effects=(), published_outputs=())
    edge = ir.LogicalPortEdge(ir.NodeId("producer"), ir.PortName("hidden"), ir.NodeId("consumer"),
                              ir.PortName("hidden"), ir.DTypeCode.BF16)
    bit_map = ir.BitAffineIndexMap((8,), 4, (16,), 16)
    assert bit_map.bit_offset((7,)) == 116
    key = ir.DirectedInputBinding(
        0, 0, ir.Slot.of(0), ir.Slot.of(0), "attention", ir.PortName("key"), "state_plane",
        ir.ModelKey("key_cache"), "kv_k", 0, bit_map,
    )
    value = replace(key, consumer_port=ir.PortName("value"), source_id=ir.ModelKey("value_cache"), plane_kind="kv_v")
    transitions = (
        ir.StateTransitionObligation(0, 0, "kv_k", tensor.logical_bytes, tensor.logical_bytes, 0, 1),
        ir.StateTransitionObligation(0, 0, "kv_v", tensor.logical_bytes, tensor.logical_bytes, 0, 1),
    )
    published = ir.PublishedExitObligation(ir.NodeId("consumer"), ir.PortName("hidden"), ir.DTypeCode.BF16, (8,))
    ledger = replace(
        ir.derive_source_obligation_ledger("example", ir.StepBoundary("decode", 1, 8, 1, "model"), ()),
        input_bindings=(key, value), state_transitions=transitions, published_exits=(published,),
    )
    options = {
        "port_edges": (edge,), "graph_input_bindings": (value, key),
        "graph_state_transitions": transitions, "graph_published_exits": (published,),
    }
    verified = ir.admit_logical_graph(graph, ledger, **options)
    assert isinstance(verified, ir.VerifiedLogicalProgram)
    assert verified.graph is graph and verified.ledger is ledger and len(verified.witness_sha256) == 64
    assert ir.canonical_sha256(verified)
    with pytest.raises(ModelingError, match="forged_verified_logical_program"):
        replace(verified, _token=object())
    with pytest.raises(ModelingError, match="invalid_logical_output_port"):
        ir.admit_logical_graph(graph, ledger, **(options | {"port_edges": (replace(edge, dtype=ir.DTypeCode.FP32),)}))
    with pytest.raises(ModelingError, match="invalid_logical_input_port"):
        ir.admit_logical_graph(
            graph, ledger, **(options | {"port_edges": (replace(edge, consumer_port=ir.PortName("absent")),)}),
        )

    phantom = replace(producer, op_id="phantom_read", logical_outputs=())
    with pytest.raises(ir.DeadObligationNodeError, match=r"dead_obligation_nodes:\['phantom_read'\]"):
        ir.admit_logical_graph(replace(graph, nodes_by_rank=((0, (*nodes, phantom)),)), ledger, **options)
    with pytest.raises(ModelingError, match="logical_obligation_bijection_mismatch:input_bindings"):
        swapped = (replace(key, consumer_port=value.consumer_port), replace(value, consumer_port=key.consumer_port))
        ir.admit_logical_graph(graph, ledger, **(options | {"graph_input_bindings": swapped}))

    # A second root keeps the state publication and its control dependency live.
    commit = replace(
        producer, op_id="commit", semantic_kind="ssm_state_commit", control_deps=("phantom_read",),
    )
    state = ir.StateTransitionObligation(0, 0, "ssm", 64, 16, 0, 1)
    extended_transitions = (*transitions, state)
    verified = ir.admit_logical_graph(
        replace(graph, nodes_by_rank=((0, (*nodes, phantom, commit)),)),
        replace(ledger, state_transitions=extended_transitions),
        **(options | {"graph_state_transitions": extended_transitions}),
    )
    assert verified.ledger.state_transitions == extended_transitions


def test_execution_envelope_capacity_is_sealed(qwen):
    _, plan = qwen
    envelope = ir.SealedExecutionEnvelope(
        ir.ReplayScopeSpec(), ir.SealedPlacementPhysics("hardware", 2, 4096, "topology"),
        ir.SealedRunnerSchedule("eager", "serial", 1),
        ir.SealedCapacityState(0.9, 8, 64, 1024),
        ir.SealedPrimitiveSupply("primitives", "provenance", 4), "implementation",
    )
    first = replace(plan, execution_envelope=ir.Slot.of(envelope))
    second = replace(first, execution_envelope=ir.Slot.of(
        replace(envelope, capacity_state=replace(envelope.capacity_state, usable_hbm_ratio=0.5)),
    ))
    assert first.physical_plan_sha256 != second.physical_plan_sha256
    with pytest.raises(ModelingError, match="invalid_sealed_capacity_usable_hbm_ratio"):
        replace(envelope.capacity_state, usable_hbm_ratio=0.0)


def test_all_ir_dataclass_fields_participate_in_equality():
    violations: list[str] = [
        f"{info.name}.{name}.{f.name}"
        for info in walk_packages(ir.__path__, prefix=ir.__name__ + ".")
        for name, cls in vars(import_module(info.name)).items()
        if isinstance(cls, type) and cls.__module__ == info.name and is_dataclass(cls)
        for f in fields(cls)
        if not f.compare
    ]
    assert violations == []
