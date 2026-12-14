# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""L4 Ascend deployment, execution, ABI, acquisition and metric receipts."""

import json
from dataclasses import replace

import pytest
from mindie_agent.contracts import codec as c
from mindie_agent.contracts import digest as digest_module
from mindie_agent.contracts.ir import spine as s


def parallel(*, tp, dcp, pp=1, pcp=1, dp=1, ep=1):
    return s.ParallelSpec(
        pp=pp,
        pcp=pcp,
        dp=dp,
        tp=tp,
        dcp=dcp,
        ep=ep,
        world_size=pp * pcp * dp * tp,
        expert_tp=1,
        expert_dp=1,
        linear_sharding=s.LinearShardingPlan(((s.LinearShardingRole.ATTENTION_OUTPUT, 2),)),
        redundant_experts_per_rank=0,
        sequence_parallel=False,
    )


def placement(tp, dcp, node):
    p = parallel(tp=tp, dcp=dcp)
    ranks = tuple(
        s.RankCoord(
            rank=i,
            node=node,
            package=f"p{i}",
            die=0,
            phy_id=i,
            pp=0,
            pcp=0,
            dp=0,
            tp=i,
            dcp=i % dcp,
            ep=0,
        )
        for i in range(tp)
    )
    return s.RankPlacement(parallel=p, ranks=ranks)


def group(name, ranks):
    return s.Group(id=name, members=tuple(sorted(ranks)), ordered_ranks=ranks, backend="hccl")


def leaf(name, ranks, group_id, rendezvous):
    return s.TimedLeaf(
        id=name, member_ranks=ranks, group_id=group_id, timed_op_ids=("n0",), rendezvous=rendezvous
    )


def roundtrip(x):
    wire = c.encode(x)
    y = c.decode(wire, expect=type(x))
    z = c.loads(c.dumps(x), expect=type(x))
    assert x == y == z
    assert c.CODEC.digest("audit", x) == c.CODEC.digest("audit", y) == c.CODEC.digest("audit", z)


@pytest.fixture(scope="module")
def scenarios():
    a = placement(4, 2, "prefill")
    b = placement(2, 1, "decode")
    pre = s.Pool(phase=s.Phase.PREFILL, replicas=(a,))
    dec = s.Pool(
        phase=s.Phase.DECODE, replicas=(b, placement(2, 1, "decode2"), placement(2, 1, "decode3"))
    )
    standalone = s.Deployment(
        mode=s.Mode.PREFILL,
        pools=False,
        colocated=None,
        prefill=pre,
        decode=None,
        transfer=None,
        ttft_slo_ns=2_000_000,
        tpot_slo_ns=None,
    )
    assert standalone.decode is None and standalone.transfer is None
    assert a.parallel.world_size == 4 and [r.dcp for r in a.ranks] == [0, 1, 0, 1]
    transfer = s.Transfer(transport="hccl_p2p", schedule="credit_gated", readiness="kv_ready")
    asym = replace(
        standalone,
        mode=s.Mode.PD,
        pools=True,
        decode=dec,
        transfer=transfer,
        tpot_slo_ns=30_000_000,
    )
    assert sum(x.parallel.world_size for x in asym.prefill.replicas) == 4
    assert sum(x.parallel.world_size for x in asym.decode.replicas) == 6

    protocol = s.TimingProtocolSpec(
        protocol_version="bench-timing/2",
        timing_modes=("stream_saturated",),
        warmups=2,
        trials=4,
        repeats_per_trial=4,
        burst_repeats_per_arm=4,
        require_single_repeat_mode=False,
        l2_ring_multiple=3,
        l2_evict_multiple=3,
        blocker_target_ns=10_000,
        vram_budget_bytes=0,
    )
    world = (0, 1, 2, 3)
    g23 = group("ep", (3, 2))
    g01 = group("tp01", (0, 1))
    gall = group("world", world)
    sub = s.ExecutionPlan(
        case_sha256="a" * 64,
        world_ranks=world,
        create_order=(g23,),
        case_ranks=(2, 3),
        node_groups=(s.NodeGroupBinding(op_id="pre", group_id="ep", semantic_rank_order=(3, 2)),),
        timed_leaves=(leaf("compute", (2, 3), "ep", "compute_scope"),),
        timing=protocol,
    )
    two = replace(
        sub,
        create_order=(gall, g01, g23),
        case_ranks=world,
        node_groups=(s.NodeGroupBinding(op_id="pre", group_id="world", semantic_rank_order=world),),
        timed_leaves=(
            leaf("tp0", (0, 1), "tp01", "timed_group"),
            leaf("tp1", (2, 3), "ep", "timed_group"),
        ),
    )
    assert sub.create_order[0].members == (2, 3) and sub.node_groups[0].semantic_rank_order == (
        3,
        2,
    )
    assert two.timed_leaves[0].group_id != two.timed_leaves[1].group_id

    p = s.PrecisionSpec(
        weight_dtype=s.DType.INT8,
        activation_dtype=s.DType.INT8,
        compute_dtype=s.DType.BF16,
        kv_dtype=s.DType.FP16,
        output_dtype=s.DType.BF16,
        accumulate_dtype=s.DType.FP32,
        act_scale_dtype=s.DType.FP32,
        weight_scale_dtype=s.DType.UINT64,
        draft_dtype=None,
        weight_offset_dtype=None,
        act_group_size=None,
        weight_group_size=128,
        quant_recipe="mixed",
        precision_policy_id="p0",
    )
    scalar = s.TensorDesc(
        logical_shape=(),
        storage_shape=(),
        strides=(),
        offset_elements=0,
        dtype=s.DType.UINT64,
        format_code=2,
        storage_bytes=8,
        storage_id="owner0",
    )
    empty = s.TensorDesc(
        logical_shape=(0, 16),
        storage_shape=(0, 16),
        strides=(16, 1),
        offset_elements=0,
        dtype=s.DType.BF16,
        format_code=2,
        storage_bytes=0,
        storage_id="owner1",
    )
    nz = s.TensorDesc(
        logical_shape=(16, 32),
        storage_shape=(2, 1, 16, 16),
        strides=(32, 1),
        offset_elements=0,
        dtype=s.DType.BF16,
        format_code=29,
        storage_bytes=1024,
        storage_id="owner2",
    )
    slots = tuple(
        s.TensorSlot(
            abi_index=i,
            name=name,
            role="input",
            presence=presence,
            tensors=tensors,
            is_list=is_list,
        )
        for i, (name, presence, tensors, is_list) in enumerate(
            (
                ("scale", s.Presence.PRESENT, (scalar,), False),
                ("optional", s.Presence.ABSENT, None, False),
                ("empty", s.Presence.PRESENT, (empty,), False),
                ("list", s.Presence.PRESENT, (nz, replace(nz, offset_elements=1)), True),
                ("undef", s.Presence.UNDEFINED, None, False),
            )
        )
    )
    assert slots[0].tensors[0].logical_shape == ()
    assert slots[2].tensors[0].storage_bytes == 0 and slots[3].tensors[1].storage_id == "owner2"
    binding = s.KernelBinding(
        provider="abi",
        build="fixture",
        symbol="op",
        boundary=s.Boundary.KERNEL,
        launches=("op",),
        source_sha256="f" * 64,
    )
    geometry = s.NativeGeometry(
        family="scale",
        padding_contract="full_padded_tensor",
        dimensions=(("n", 16),),
        index_vectors=(),
        source_variant="test",
    )
    op = s.SubgraphOpNode(
        op_id="n0",
        precision=p,
        tensor_slots=slots,
        attributes=(),
        boundary=s.Boundary.KERNEL,
        binding=binding,
        capability_gap=None,
        target_formula_id=None,
        geometry=geometry,
        ragged=None,
        comm=None,
        declared_resident_hbm_bytes=4096,
    )
    graph = s.SubgraphSpec(nodes=(op,), edges=(), timed_op_ids=("n0",), boundary=s.Boundary.KERNEL)
    case = s.BenchCaseSpec(
        case_id="case01",
        acquisition_uid="fresh-01",
        acquisition=s.AcquisitionInput(
            seed=17, input_id="input-01", input_sha256="a" * 64, role="decode"
        ),
        subgraph=graph,
        phase=s.Phase.DECODE,
        split=s.Split.HOLDOUT,
        capture_mode="eager",
        residency="cold_hbm",
        placement=a,
        declared_resident_hbm_bytes=4096,
        work_flops=72,
        work_hbm_bytes=2048,
        work_link_payload_bytes=0,
    )
    sealed = c.seal_case(case)
    plan = s.BenchPlanSpec(plan_id="heldout-01", cases=(sealed,), timing=protocol)
    return {
        "standalone-prefill": standalone,
        "tp4-dcp2": a,
        "asymmetric-pd": asym,
        "subgroup": sub,
        "two-coset": two,
        "mixed-precision": p,
        "ordered-optional-scalar-empty-nz-alias": op,
        "fresh-timing-free-holdout": plan,
    }


@pytest.mark.parametrize(
    "name",
    [
        "standalone-prefill",
        "tp4-dcp2",
        "asymmetric-pd",
        "subgroup",
        "two-coset",
        "mixed-precision",
        "ordered-optional-scalar-empty-nz-alias",
        "fresh-timing-free-holdout",
    ],
)
def test_ascend_scenario_roundtrip(name, scenarios):
    roundtrip(scenarios[name])


def test_deployment_and_timed_partition_controls(scenarios):
    standalone = scenarios["standalone-prefill"]
    with pytest.raises(ValueError, match="deployment_pool_policy"):
        replace(standalone, pools=True)
    with pytest.raises(ValueError, match="off_role_tpot"):
        replace(standalone, tpot_slo_ns=1)
    with pytest.raises(ValueError, match="dcp_must_divide_tp"):
        replace(scenarios["tp4-dcp2"].parallel, dcp=3)
    two = scenarios["two-coset"]
    with pytest.raises(ValueError, match="timed_partition"):
        replace(two, timed_leaves=(two.timed_leaves[0],) * 2)


def test_numeric_wire_tokens_and_duplicate_keys():
    integral = s.ComputeRateEntry(dtype=s.DType.BF16, rate=100)
    binary64 = replace(integral, rate=100.0)
    for rate in (integral, binary64):
        roundtrip(rate)
        assert type(c.encode(rate)["dtype"]) is str
        assert type(c.loads(c.dumps(rate)).rate) is type(rate.rate)
    assert c.CODEC.digest("rate", integral) != c.CODEC.digest("rate", binary64)
    assert digest_module.canonical_digest("zero", -0.0) != digest_module.canonical_digest(
        "zero", 0.0
    )
    with pytest.raises(c.CodecError, match="duplicate_key"):
        c.loads(b'{"outer":{"x":1,"x":2}}')
    with pytest.raises(c.CodecError, match="nonfinite"):
        c.loads(b'{"x":NaN}')


def test_sealed_holdout_rejects_tampering_before_wrapper(scenarios):
    import sys

    plan = scenarios["fresh-timing-free-holdout"]
    sealed = plan.cases[0]
    wire = c.encode(sealed)
    wire["body"]["subgraph"]["nodes"][0]["precision"]["weight_scale_dtype"] = "fp32"

    wrapper_code = s.SealedBenchCase.__init__.__code__
    wrapper_entered: list[bool] = []
    previous_profiler = sys.getprofile()

    def trace_calls(frame, event, _arg):
        if event == "call" and frame.f_code is wrapper_code:
            wrapper_entered.append(True)

    sys.setprofile(trace_calls)
    try:
        with pytest.raises(c.CodecError, match="seal_mismatch"):
            c.decode(wire)
    finally:
        sys.setprofile(previous_profiler)
    assert not wrapper_entered, "Attempted to construct a wrapper before authenticating its body"
    wire = c.encode(sealed)
    wire["body"]["reference_eval"] = None
    with pytest.raises(c.CodecError, match="record_fields"):
        c.decode(wire)
    assert "reference_eval" not in json.dumps(c.encode(plan))
    assert b'"p50_ns"' not in c.dumps(plan) and b'"cube_mfu"' not in c.dumps(plan)


def test_origin_metrics_and_realized_observation(scenarios):
    op = scenarios["ordered-optional-scalar-empty-nz-alias"]
    graph = scenarios["fresh-timing-free-holdout"].cases[0].body.subgraph
    sealed = scenarios["fresh-timing-free-holdout"].cases[0]
    slots = op.tensor_slots
    sub = scenarios["subgroup"]
    g23 = sub.create_order[0]
    span = s.Interval(begin_ns=0, end_ns=100)
    frac = s.FractionMetric(numerator=20, denominator=100, unit="ns", value=0.2, unavailable=None)
    link = s.LinkUtil(
        link_id="0->1", src="0", dst="1", window=span, wire_bytes=20, utilization=frac
    )
    bound = s.PhysicalBound(
        graph_sha256="b" * 64,
        scope="fixed_trace",
        dispatch="ideal_zero",
        unavailable="no_rate",
        lower_ns=None,
        feasible_ns=100.0,
        gap_ns=None,
        headroom=None,
        residual_ns=None,
        proof_id=None,
    )
    peak = s.MemoryPeak(
        phase="runtime",
        die_id="0",
        time_ns=30,
        event_ordinal=3,
        used_bytes=1024,
        usable_bytes=2048,
        headroom_bytes=1024,
        by_component=(s.MemoryComponent(category="workspace", bytes=1024),),
        ledger_id="peak0",
    )
    service = s.ServiceMetrics(
        replay_window=span,
        request_count=1,
        useful_tokens=2,
        allocated_device_ns=100,
        quantile_policy="nearest_rank",
        ttft_ns=(10,),
        tpot_ns=(20.0,),
        itl_ns=(20,),
        goodput_tokens_s=20_000_000.0,
        throughput_per_device=20_000_000.0,
    )
    metrics = s.OpEvalMetrics(
        occurrence_id="n0",
        eligible_owners=("die0",),
        supply_id="supply0",
        evidence_kind="predicted",
        window=span,
        duration_ns=80,
        exposed_ns=60,
        hidden_ns=20,
        useful_cube_ops=10,
        issued_cube_ops=20,
        useful_vector_ops=20,
        issued_vector_ops=20,
        hbm_read_bytes=32,
        hbm_write_bytes=48,
        cube_mfu=frac,
        vector_util=frac,
        read_mbu=frac,
        write_mbu=frac,
        total_mbu=frac,
        two_row_mbu=frac,
        directed_link_util=(link,),
        logical_link_payload_bytes=20,
        cube_vector_overlap=(s.Interval(begin_ns=10, end_ns=30),),
        overlap_ratio=frac,
        bound=bound,
    )
    receipt = s.EvaluationReceipt(
        graph_sha256="b" * 64,
        cohort_id="cohort0",
        occurrence_metrics=(metrics,),
        layer_metrics=(metrics,),
        phase_metrics=(metrics,),
        step_metrics=metrics,
        memory_peaks=(peak,),
        service=service,
        bench_case_ids=("case01",),
    )
    peer = s.PeerBytes(src=2, dst=3, payload_bytes=4096)
    comm = s.CommPayload(
        group_intent=s.GroupIntent(
            selection="explicit", name=None, ordered_ranks=(2, 3), template_axis=None
        ),
        kind="all_reduce",
        convention="all_reduce_per_rank",
        logical_link_payload_bytes=4096,
        send_splits=(peer,),
        recv_splits=(peer,),
        logical_input_bytes=4096,
        logical_output_bytes=4096,
    )
    proof = s.DispatchProof(
        trace_id="trace0",
        loaded_binary_sha256="e" * 64,
        provider_build="fixture",
        symbols_in_order=("op",),
        numerics_passed=True,
        preallocated_outputs=True,
        allocations_inside_boundary=0,
    )
    ragged = s.RaggedGeometry(
        q_lens=(4, 3),
        kv_lens=(4, 3),
        start_positions=(0, 0),
        pooled_rows=1,
        reserve_block_zero=True,
    )
    attr = s.AbiAttribute(abi_index=5, name="q_lens", value=(4, 3))
    real = s.RealizedBinding(
        op_id="n0",
        slots=slots,
        attributes=(attr,),
        ragged=ragged,
        proof=proof,
        group=g23,
        comm=comm,
    )
    observation = s.OpMeasurement(
        case_sha256=sealed.sha256,
        execution_sha256="d" * 64,
        env_sha256="c" * 64,
        leaf=sub.timed_leaves[0],
        realized=(real,),
        samples_ns=(50, 60),
        p50_ns=50,
        p90_ns=60,
        cache_partition="heldout",
        source="silicon",
        timing_protocol_sha256="b" * 64,
        provenance=s.MeasurementProvenance(
            environment_sha256="c" * 64,
            wheel_sha256="e" * 64,
            installed_sdk_sha256="f" * 64,
            source_build_sha256="a" * 64,
            lease_receipt_id="fixture",
            physical_rank_ids=(2, 3),
            clock_band="fixture",
            free_hbm_bytes_before=0,
            capture_mode="eager",
            cold_verified=True,
            telemetry_receipt_id=None,
        ),
        payload_bytes=4096,
        observed_hbm_bytes=8192,
        legacy_work_bytes=12288,
    )
    edge = s.SubgraphEdge(producer="n0", consumer="n1", kind="data", port="y")
    roundtrip(
        replace(
            graph, nodes=(op, replace(op, op_id="n1")), edges=(edge,), boundary=s.Boundary.SUBGRAPH
        )
    )
    roundtrip(receipt)
    roundtrip(observation)
