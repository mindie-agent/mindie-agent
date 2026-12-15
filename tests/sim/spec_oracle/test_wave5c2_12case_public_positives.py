# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Repaired Wave 5C2 public paths and mutations of their original failure inputs."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from fractions import Fraction

import pytest
from mindie_agent.contracts.reconciliation import (
    ExpectedStepPlan,
    ExpectedStepSummary,
    ObservedStepAccounting,
    ObservedStepBundle,
    ObservedStepSelection,
)
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.io import sha256_file
from mindie_agent.integrations import reconciliation_bridge
from mindie_agent.profiler.reconcile import dvfs, ingest
from mindie_agent.profiler.reconcile import engine as reconcile_engine
from mindie_agent.sim import api
from mindie_agent.sim.backends.abi_registry import register_abi_snapshot, unregister_abi_snapshot
from mindie_agent.sim.frontend import admit_and_compile_step, build_logical_graph
from mindie_agent.sim.hub.abi_resolver import (
    DefaultAbiCapabilityResolver,
    load_cann_abi_snapshot,
    resolve_abi_registry,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, project_origin_step
from mindie_agent.sim.ir.bindings import HOST_DRAM, canonical_sha256
from mindie_agent.sim.ir.leaf_program import SyncEdge
from mindie_agent.sim.ir.logical_graph import SpeculativeContract
from mindie_agent.sim.ir.stack_protocol import Qwen4ExpSyncEvidence
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.ir.window_lag import BounceBufferLease, MemoryPoolTier
from mindie_agent.sim.observations.captures import CaptureCaseMetadata
from mindie_agent.sim.prediction.disaggregated import serving
from mindie_agent.sim.prediction.offload import (
    bind_offload_access_events,
    release_offload_access,
    schedule_expert_layer_offload,
    schedule_kv_layer_offload,
)
from mindie_agent.sim.prediction.pd_connector import PDConnector, PDHandoff, PDTransfer
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.sharding.routing import (
    SourceForceEplb,
    expert_assignment_ledger,
    select_realization,
)
from mindie_agent.sim.prediction.structure_types import LogicalIterationWork
from mindie_agent.sim.reconciliation import ruler
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.runtime_bridge import (
    bridge_scenario_to_contracts,
    bridge_step_to_runtime,
)
from mindie_agent.sim.schema.abi import AbiCatalogSnapshot
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)
from mindie_agent.sim.sweep.pd import _case_to_pd_dict, sweep_pd_disaggregation_ratios
from tests.profiler.test_wave5c2_dvfs_sk_bridge import (
    _CLOCK,
    _HARDWARE,
    _estimate,
    _kernel,
    _row_witness,
)
from tests.sim.spec_oracle._fixtures import (
    _FROZEN_WORKLOADS,
    _access,
    _execution,
    _Geometry,
    _handoff,
    _leaf,
    _policy,
    _replay,
    _work,
)
from tests.sim.spec_oracle._fixtures import moe_case as moe_case
from tests.sim.spec_oracle._fixtures import priced_step as priced_step
from tests.sim.spec_oracle._fixtures import region_inputs as region_inputs
from tests.sim.spec_oracle._fixtures import two_die_handoff as two_die_handoff
from tests.sim.spec_oracle.oracles import oracle_force_eplb_and_spec_commit

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_MOE = "qwen3-30b-a3b"


@pytest.mark.parametrize(("name", "raw_core", "core"), (
    ("sk_12_MatMulV3_AddRmsNormBias", "MIX_AIC", "MIX"),
    ("sk_19_Scatter", "AI_VECTOR_CORE", "AIV"),
))
def test_p1_a_superkernel_ingest_and_reconciliation(tmp_path, name, raw_core, core):
    path = tmp_path / "kernel_details.csv"
    ops = (
        ("Embedding", "16,8;3", "3,8"), ("RmsNorm", "3,8", "3,8"),
        ("FusedInferAttentionScore", "", ""), (name, "", ""),
        ("SwiGlu", "", ""), ("MatMulV3", "3,8;8,16", "3,16"),
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Name", "Type", "Task Type", "Task Start Time(us)", "Duration(us)",
                         "Input Shapes", "Input Dtypes", "Output Shapes", "Iteration ID", "Phase",
                         "SuperKernel Region ID", "SuperKernel ABI Symbol", "Compiler Revision",
                         "Compiler Receipt SHA256", "DCCI After Kernel End"))
        for i, (symbol, inputs, output) in enumerate(ops):
            compiler = ("layer0", name, "compiler-pin", "a" * 64, ".*") if symbol == name else ("",) * 5
            writer.writerow((symbol, symbol, raw_core if symbol == name else "AI_VECTOR_CORE", i, 0.5,
                             inputs, "BF16;INT32", output, 0, "decode", *compiler))
    rows = ingest.read_kernel_details(path, rank_csvs=())
    row = rows[3]
    assert row.family == "super_kernel" and row.core_type == core
    evidence = row.superkernel_admission
    assert evidence is not None and evidence.dcci_after_kernel_end == (".*",)
    bundle = ObservedStepBundle("capture://sk", "sha", "body", 0, "aclgraph_full", rows,
                                ObservedStepAccounting(1, 1, 1, 0, 0))
    steady = ingest.select_steady_decode_step(bundle, expected_layers=1)
    assert steady.status == "selected" and 3 in steady.row_indices
    kernel = replace(_kernel(name, 3000, 3500, core=core), superkernel_admission=evidence)
    plan = ExpectedStepPlan("receipt", "plan", "body", 0, _HARDWARE, ExpectedStepSummary(3.5), (kernel,), ())
    selection = ObservedStepSelection("selected", row_indices=(3,))
    report = reconcile_engine.reconcile_four_layer(plan, bundle, scope="body", step_selection=selection,
                                                    include_scorecard_3d=False)
    assert [op.match_status for op in report.layer1_ops] == ["matched"]
    assert ingest.select_steady_decode_step(replace(bundle, kernels=(row,))).status == "unavailable"
    with pytest.raises(reconcile_engine.ReconciliationCapabilityGap, match="no matching physical region"):
        reconcile_engine.reconcile_four_layer(replace(plan, kernels=()), bundle, scope="body", step_selection=selection)
    with pytest.raises(reconcile_engine.ReconciliationCapabilityGap, match="missing or invalid compiler receipt"):
        invalid = replace(bundle, kernels=(replace(row, superkernel_admission=None),))
        reconcile_engine.reconcile_four_layer(plan, invalid, scope="body", step_selection=selection)


def test_p1_a_superkernel_verifies_compiler_and_native_abi(region_inputs):  # noqa: F811
    _, hardware, region, core, query, _ = region_inputs
    snapshot = load_cann_abi_snapshot("A5")
    resolver = DefaultAbiCapabilityResolver()
    admitted = resolver.resolve_superkernel(region=region, core_type=core, hw=hardware,
                                            snapshot=snapshot, query=query)
    assert admitted.aclnn_symbol == region.abi_symbol and admitted.dcci_enabled
    with pytest.raises(UnmodeledCapabilityError, match="superkernel_compiler_dcci_evidence_required"):
        resolver.resolve_superkernel(
            region=replace(region, compiler_receipt_sha256=Slot.empty()), core_type=core,
            hw=hardware, snapshot=snapshot, query=query,
        )


def test_p2_a_ssd_payload_visits_ddr_rc_and_bounce(moe_case):  # noqa: F811
    # The repro used a half-SSD policy. Find a whole page mapped to SSD,
    # then replay the same access through the old no-staging route control.
    policy = _policy(kvc_ssd_ratio=0.5, kv_block_size=4)
    execution = _execution(moe_case, policy)
    accesses = tuple(_access(f"page{page}", "read", span=((4 * page, 4 * page + 4),)) for page in range(16))
    engine = execution.engine
    completions = schedule_kv_layer_offload(
        execution, "load", 0, 0, 0, _work(), engine.submit("ready"), (), {}, state_accesses=accesses,
    )
    engine.advance()
    published = [event for event in completions if event.name.endswith(":publish")]
    publication, = published
    assert publication.done
    payload = len(accesses) * 4 // 2
    assert engine.serviced["test:offload_ssd@r0:s0"] == payload
    assert engine.serviced["test:offload_ddr_d2h@r0:s0"] == payload
    assert engine.serviced["test:offload_ddr_h2d@r0:s0"] == payload
    assert engine.serviced["test:pcie_rc:h2d"] == payload
    assert engine.serviced["hbm0"] == payload
    pool, = (key for key in engine.pools if "offload_bounce" in key)
    assert engine.peak_allocated[pool] > 0 and engine.allocated[pool] == 0
    hops = [row for row in engine.trace if row["task"].endswith((":hop0", ":hop1"))]
    first, second = hops
    assert first["end_ms"] <= second["start_ms"] <= second["end_ms"] == publication.time

    unaligned = BounceBufferLease(MemoryPoolTier.HOST_DRAM, 1, 1024, Slot.of(HOST_DRAM))
    broken = _execution(moe_case, replace(policy, bounce_buffer_leases=(unaligned,)))
    with pytest.raises(ModelingError, match="offload_bounce_lease_requires_aligned_host_dram"):
        schedule_kv_layer_offload(
            broken, "bare", 0, 0, 0, _work(), broken.engine.submit("ready"), (), {}, state_accesses=accesses,
        )


def test_p2_b_binding_lifetime_and_nonweak_work(moe_case):  # noqa: F811
    execution = _execution(moe_case, _policy(kvc_ddr_ratio=1))
    event = execution.engine.submit("real-producer")
    # offload/events.py anchors weakref registry on LogicalIterationWork.plan.
    work = LogicalIterationWork(
        (), IterationPlan((RequestView("req", 1, 8, True, "decode"),)), 1, 1, 1, EMPTY_SLOT, "decode", "test",
    )
    assert bind_offload_access_events(execution, work, {"a": event}) == 1
    assert bind_offload_access_events(execution, work, {"b": event}) == 2
    release_offload_access(execution, work)
    assert bind_offload_access_events(execution, work, {"a": event}) == 1
    del work
    gc.collect()
    assert not execution._offload_access_batches

    @dataclass(frozen=True, slots=True)
    class UnanchoredWork:
        iteration: int

    unanchored = UnanchoredWork(0)
    assert bind_offload_access_events(execution, unanchored, {"a": event}) == 1
    # A retained strong reference would also retain the first binding.
    assert bind_offload_access_events(execution, unanchored, {"b": event}) == 1
    assert not execution._offload_access_batches


def test_p2_c_expert_miss_fetches_an_integral_expert(moe_case):  # noqa: F811
    execution = _execution(moe_case, _policy(expert_ddr_ratio=0.1))
    engine = execution.engine
    done = schedule_expert_layer_offload(execution, "expert", 0, 0, 0, 1, engine.submit("ready"))
    engine.advance()
    assert done is not None and done.done
    expert_bytes = 9_437_184
    billed = engine.serviced["test:offload_ddr_h2d@r0:s0"]
    assert billed == expert_bytes
    fractional_repro = Fraction(8, 10) * expert_bytes
    assert billed != fractional_repro and fractional_repro % expert_bytes
    resident = _execution(moe_case, _policy(expert_ddr_ratio=0))
    assert schedule_expert_layer_offload(
        resident, "resident", 0, 0, 0, 1, resident.engine.submit("ready"),
    ) is None


def test_p2_d_lagged_leaf_consumes_seed_and_prior_iteration():
    hardware = resolve_hardware_env("Ascend910_9382")
    edges = (SyncEdge("write", "read", iteration_lag=1), SyncEdge("read", "write"))
    program = lower_leaf_program(_leaf(edges), hardware)
    engine = Engine((), trace_limit=64)
    ready = engine.submit("ready")
    seed = engine.submit("seed", release=4)
    result = program.start(engine, "lag", ready, iterations=2, iteration_seeds={(-1, "write"): seed})
    engine.advance()
    assert result.time == 4 + 2 * (2 + 3)
    with pytest.raises(ModelingError, match="iteration_seed_missing"):
        program.start(engine, "lost-seed", ready, iterations=2)
    with pytest.raises(ModelingError, match="zero_lag_cycle"):
        lower_leaf_program(_leaf((replace(edges[0], iteration_lag=0), edges[1])), hardware)


def test_p2_e_fourth_arch_executes_ordinary_ffn_with_registered_symbols():
    arch, sku = "A6-S2", "Wave5C2-S2"
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(_A3, 1),
        opt=OptimizationSpec(quant="bf16"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec)
    step = resolve_step(scenario, DecodeRequest(bs=1, ctx=128))
    bridge = bridge_step_to_runtime(step)
    case = bridge.case
    built = build_logical_graph(step)
    base = resolve_abi_registry().get_snapshot("A3")
    catalog = AbiCatalogSnapshot.create(
        arch, sku, base.stack_or_cann_version,
        tuple(replace(row, device_arch=arch) for row in base.entries), schema_version=base.schema_version,
    )
    hardware = resolve_hardware_env(case.machine)
    rates = {f"vector_{dtype}": rate * 1e12 for dtype, rate in hardware.vector_peaks_tflops if dtype != "vector"}
    dies = tuple(replace(die, arch_family=arch, sku=sku, rates=tuple(sorted((dict(die.rates) | rates).items())))
                 for die in case.machine.dies)
    migrated = replace(case, machine=replace(case.machine, arch_family=arch, sku=sku, dies=dies))
    request = StepRequest("decode", tokens=1, context=128, sequences=1, scope="model", admission_mode=_PROBE)

    def _eval_migrated() -> OriginStepEvaluation:
        spine = CanonicalOriginSpine(migrated, resource_fusion=False)
        env = spine.resolve_environment(
            request,
            scenario=bridge.scenario_contract,
            quant_plan=bridge.quant_plan,
            lowering=bridge.lowering_plan,
        )
        prog = spine._admit_verified_program(
            spine.case,
            request,
            env,
            built.nodes_by_rank,
            request_views=built.bridge.request_views,
            speculative=SpeculativeContract("none", 0, 1.0),
            lowering_binding_sha256=canonical_sha256(
                (request, env.quant_plan_digest, env.lowering_plan_digest, env.feature_plan),
            ),
        )
        plan = spine.compile_logical_program(
            prog,
            environment=env,
            request=request,
            request_views=built.bridge.request_views,
            resource_fusion=False,
        )
        receipt = spine.evaluate(plan, scope=request.scope)
        return project_origin_step(
            spine.case,
            request,
            env,
            plan,
            receipt,
            primitive_table=spine.primitive_table.value if spine.primitive_table.present else None,
            logical_nodes=prog.graph.nodes_by_rank,
        )

    register_abi_snapshot(catalog)
    try:
        result = _eval_migrated()
        assert result.span_ms > 0
        assert isinstance(result, OriginStepEvaluation) and result.physical_plan.hardware_env.soc_arch == arch
        assert any(
            (kernel.family == "gate_up_projection" or any(src.endswith(".gate_up") for src in kernel.source_logical_ids))
            and kernel.abi_binding.aclnn_symbol
            for _, kernels in result.physical_plan.kernels_by_rank for kernel in kernels
        )
    finally:
        unregister_abi_snapshot(arch)
    with pytest.raises(ModelingError, match="hardware_env_requires_homogeneous_ascend:Wave5C2-S2:A6-S2"):
        _eval_migrated()


@pytest.mark.parametrize(("rank_pair", "root", "span"), (((0, 1), "", 100), ((0, 0), "", 200), ((0, 1), "rc0", 200)))
def test_p3_a_handoff_charges_both_dies_or_shared_root_complex(two_die_handoff, rank_pair, root, span):  # noqa: F811
    engine, execution, ranks = two_die_handoff
    connector = PDConnector({"link": {"capacity_bytes_per_ms": 1, "root_complex_id": root}},
                            nodes={0: 0, 1: 0, 2: 1, 3: 1})
    ends = []
    for index, rank in enumerate(rank_pair):
        request = f"r{index}"
        handoff = _handoff(request, rank)
        work, _, _ = serving._handoff_memory_work(handoff, request, execution, ranks)
        assert work == [{f"prefill:die{rank}:hbm": 100, f"decode:die{rank}:hbm": 100}]
        physical = PDHandoff.build(request, (PDTransfer(rank, rank + 2, 100, rail_id=f"rail{index}"),))
        ready = engine.submit(f"{request}:ready")
        ends.append(connector.submit_handoff(
            engine, physical, source_ready_by_rank={rank: ready}, destination_ready_by_rank={rank + 2: ready},
            flow_memory_work=work,
        ))
    engine.advance(until=tuple(ends), first=False)
    assert engine.now == pytest.approx(span) and connector.wire_bytes == 200
    assert sum(engine.serviced[f"prefill:die{rank}:hbm"] for rank in set(rank_pair)) == 200
    assert sum(engine.serviced[f"decode:die{rank}:hbm"] for rank in set(rank_pair)) == 200

    # Collapsing source and destination onto the same physical resource is invalid.
    with pytest.raises(ModelingError, match="pd_duplicate_physical_port"):
        serving._handoff_memory_work(_handoff("collapsed", 0), "collapsed",
                                     {**execution, "decode": execution["prefill"]}, ranks)


def test_p3_b_isolated_steps_submit_work_instead_of_timers(priced_step):  # noqa: F811
    case, view, origin = priced_step
    engine = Engine(())
    replay = _replay(case, engine, "prefill:")
    ends = [replay.submit_isolated_step(IterationPlan((view,), iteration=i), view, origin).device_complete
            for i in range(2)]
    engine.advance(until=tuple(ends), first=False)
    assert [end.time for end in ends] == pytest.approx([100, 200])
    assert sum(engine.serviced.values()) == pytest.approx(200)

    timer_only = Engine(())
    for i in range(2):
        timer_only.submit(f"mutant:{i}:device_commit", latency=100)
    timer_only.advance()
    assert timer_only.now == 100 and not timer_only.serviced
    assert timer_only.now != engine.now


@pytest.mark.case_timeout(120)
def test_p3_c_public_sweep_consumes_every_context():
    prompt, output = 512, 128
    spec = SimulationSpec(
        model="qwen3-8b",
        hardware=HardwareTarget(_A5, 1),
        workload=WorkloadSpec(prompt_tokens=prompt, output_tokens=output, concurrency=1),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    case, _, _, _ = bridge_scenario_to_contracts(resolve_scenario(spec))
    report = sweep_pd_disaggregation_ratios(
        case, case, admission_mode=_PROBE, total_dies=2, prompt_tokens=prompt, output_tokens=output,
        ttft_sla_ms=100, tpot_sla_ms=100,
    )
    row, = report["ratios"]
    assert row["feasible"], row.get("infeasible_reason")
    assert row["decode_replay_basis"] == "shared_engine"
    assert row["replay_completed_requests"] == 1 and row["replay_completed_output_tokens"] == output

    # Read the exercised context from physical KV traffic in a traced replay.
    raw = _case_to_pd_dict(case)
    pool = {key: raw[key] for key in ("machine", "runtime")}
    replay = CanonicalOriginSpine.predict_pd({
        **raw, "pools": {"prefill": pool, "decode": pool},
        "connector": {"link": {"capacity_bytes_per_ms": row["kv_transfer_bw_gbps"] * 1_000_000}},
    }, trace_limit=output, event_limit=100_000, admission_mode=_PROBE)
    request, = replay["requests"]
    assert request["status"] == "served" and request["committed_tokens"] == output
    decode = [step for step in replay["traces"] if step["pool"] == "decode"]
    assert len(decode) == output - 1 and all(step["valid_tokens"] == 1 for step in decode)
    kv_bytes = 2 * 2 * case.model.num_kv_heads * case.model.head_dim  # K and V, BF16
    stream_bytes = [
        event["demand"]["decode:mte2_aic@r0:s0"] for event in replay["events"]
        if event["task"].startswith("decode:") and event["task"].endswith(":s2_decode_stream")
    ]
    contexts = [amount / kv_bytes - 1 for amount in stream_bytes]
    assert contexts == list(range(prompt, prompt + output - 1))
    assert sum(contexts) == 73_025
    repeated_tail = [contexts[0], *([contexts[-1]] * (len(contexts) - 1))]
    assert sum(repeated_tail) == 80_900 and repeated_tail != contexts


def test_p4_a_dvfs_keeps_absolute_releases_and_reprices_hbm_bound():
    first = _kernel("first", 0, 400)
    after = replace(_kernel("after", 1000, 1200), causal_predecessors=(first.occurrence_key,))
    overlap = replace(_kernel("overlap", 300, 500), causal_predecessors=(first.occurrence_key,))
    hbm = _kernel("hbm", 0, 1000, "hbm")
    plan = ExpectedStepPlan("receipt", "plan", "model", 0, _HARDWARE, ExpectedStepSummary(1.2, 1200),
                            (first, after, overlap, hbm), ())
    half = dvfs.apply_piecewise_dvfs(plan, _estimate((0, _CLOCK / 2)))
    half_rows = {row.aclnn_symbol: row for row in half.kernels}
    assert half_rows["first"].interval_ns == (0, 800)
    assert half_rows["after"].interval_ns == (1000, 1400)
    assert half_rows["overlap"].interval_ns == (800, 1200)
    assert half_rows["after"].start_ns != 1400 and half_rows["overlap"].start_ns != 700
    quarter = dvfs.apply_piecewise_dvfs(plan, _estimate((0, _CLOCK / 4)))
    crossover = next(row for row in quarter.kernels if row.aclnn_symbol == "hbm")
    assert crossover.interval_ns == (0, 2000) and crossover.bound_type == "aic"
    assert crossover.duration_ns != hbm.duration_ns
    mutant = replace(plan, kernels=(first, after, replace(overlap, causal_predecessors=()), hbm))
    bad = dvfs.apply_piecewise_dvfs(mutant, _estimate((0, _CLOCK / 2)))
    assert next(row for row in bad.kernels if row.aclnn_symbol == "overlap").start_ns == 300


def _row_assignment_ledger(row):
    if row.logical_op.present and row.logical_op.value.execution.moe.assignment_ledger.present:
        return row.logical_op.value.execution.moe.assignment_ledger.value
    return None


def _routed(result):
    assert isinstance(result, OriginStepEvaluation) and result.span_ms > 0
    rows = [
        (row, ledger)
        for row in result.operators
        if (ledger := _row_assignment_ledger(row)) is not None
    ]
    assert rows
    return rows


def test_p4_b_public_a3_pipeline_force_eplb_and_incompatible_transport():
    spec = SimulationSpec(
        model=_MOE,
        hardware=HardwareTarget(_A3, 4),
        parallel=ParallelSpec(dp=1, tp=2, ep=2, pp=2),
        opt=OptimizationSpec(force_eplb=True, graph_capture="full_decode_only"),
        workload=WorkloadSpec(prompt_tokens=512, output_tokens=32, concurrency=4),
        expert=ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec)
    case, _, _, _ = bridge_scenario_to_contracts(scenario)
    assert case.runtime.parallel.pp == 2
    assert case.runtime.sharding_overrides.force_eplb_transport == "mc2"
    step = resolve_step(scenario, DecodeRequest(bs=4, ctx=512))
    compiled = admit_and_compile_step(step, evaluate=True)
    assert compiled.span_ms > 0
    layer = case.model.layer_plans[0]
    routing = select_realization(case.runtime, layer, phase="decode", tokens=4, valid_tokens=4)
    assert isinstance(routing, SourceForceEplb) and routing.transport == "mc2"
    assert expert_assignment_ledger(routing).present
    with pytest.raises(ModelingError, match="requires_compatible_communicator"):
        resolve_scenario(spec.with_parallel(ep=1))


@pytest.mark.parametrize(("live", "physical", "spec_k"), (
    (3, 4, 0), (7, 8, 0), (31, 32, 0), (15, 128, 7), (3, 16, 3), (3, 20, 4),
))
def test_p5_a_padded_capture_requires_digest_bound_geometry(tmp_path, live, physical, spec_k):
    width = spec_k + 1
    padded = physical // width
    geometry = _row_witness((width,) * live, padded)
    path = tmp_path / "kernel_details.csv"
    ops = (
        ("Embedding", "16,8;3", "3,8"), ("RmsNorm", f"{physical},8", f"{physical},8"),
        ("FusedInferAttentionScore", "", ""), ("SwiGlu", "", ""), ("MatMulV3", "3,8;8,16", "3,16"),
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Name", "Type", "Task Type", "Task Start Time(us)", "Duration(us)",
                         "Input Shapes", "Input Dtypes", "Output Shapes", "Iteration ID", "Phase"))
        for i, (name, inputs, output) in enumerate(ops):
            writer.writerow((name, name, "AI_VECTOR_CORE", i, 0.5, inputs, "BF16;INT32", output, 0, "decode"))
    digest = sha256_file(path)
    metadata = {
        "kernel_csvs": [{"file": path.name, "active_batch_size": live, "sha256": digest}],
        "profiled_requests": [{"usage": {"prompt_tokens": 128, "completion_tokens": 32}}],
        "ragged_row_geometry": [dict(asdict(geometry), rank=0, capture_sha256=digest, step_index=0)],
    }
    meta = tmp_path / "capture_meta.json"
    case = CaptureCaseMetadata(
        "case", path, model_key="qwen3-8b", num_layers=1, ep=1, execution_slice="aclgraph_full_decode",
        hardware=_A5, spec_k=spec_k, spec_method="ngram" if spec_k else None,
        observed_acceptance_length=2.0 if spec_k else None,
    )
    with ruler.use_reconciliation_runtime(None):
        reconciliation_bridge.install_reconciliation_runtime()
        meta.write_text(json.dumps(metadata), encoding="utf-8")
        evaluation = ruler.evaluate_capture_case(case, prediction_api=api, dvfs_replay_mode="piecewise")
        assert evaluation.reason is None
        assert evaluation.selection is not None and evaluation.selection.ragged_row_geometry == geometry
        assert evaluation.report is not None
        assert evaluation.selection.observed_query_tokens == physical
        assert sum(geometry.valid_mask) == live * width

        metadata["ragged_row_geometry"][0]["capture_sha256"] = "0" * 64
        meta.write_text(json.dumps(metadata), encoding="utf-8")
        rejected = ruler.evaluate_capture_case(case, prediction_api=api, dvfs_replay_mode="piecewise")
        assert rejected.report is None and rejected.reason == "missing_profiled_row_geometry_evidence"


@pytest.mark.case_timeout(120)
@pytest.mark.parametrize("eager", ({"feature_track": "eager"}, {"graph_capture": "eager"}), ids=("track", "raw"))
@pytest.mark.parametrize("hw,dp,tp,ep,concurrency,prompt", [
    pytest.param(*row[3:], id="::".join(row[:3])) for row in _FROZEN_WORKLOADS
])
def test_frozen_force_eplb_public_eager_transport(hw, dp, tp, ep, concurrency, prompt, eager):
    spec = SimulationSpec(
        model=_MOE,
        hardware=HardwareTarget(hw, dp * tp),
        parallel=ParallelSpec(dp=dp, tp=tp, ep=ep),
        opt=OptimizationSpec(force_eplb=True, **eager),
        workload=WorkloadSpec(prompt_tokens=prompt, output_tokens=32, concurrency=concurrency),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec)
    case, _, _, _ = bridge_scenario_to_contracts(scenario)
    step = resolve_step(scenario, DecodeRequest(bs=concurrency, ctx=prompt))
    compiled = admit_and_compile_step(step, evaluate=True)
    assert compiled.span_ms > 0
    layer = case.model.layer_plans[0]
    width, extra = divmod(concurrency, ep)
    geometry = tuple(width + (rank < extra) for rank in range(ep))
    expected = oracle_force_eplb_and_spec_commit(geometry, geometry, layer.num_experts, layer.top_k)
    source = select_realization(case.runtime, layer, phase="decode", tokens=concurrency // dp,
                                valid_tokens=concurrency // dp, source_geometry=_Geometry(geometry, geometry))
    assert isinstance(source, SourceForceEplb)
    assert case.runtime.sharding_overrides.moe_comm_mode == source.transport == "mc2"
    assert source.caller_mode == "dp_ep"
    assert source.communicator == tuple(range(ep))
    assert [(row.rank, row.allocated_rows, row.valid_rows, row.routing_width) for row in source.sources] == [
        (rank, value, value, layer.top_k) for rank, value in enumerate(geometry)
    ]
    assert [[rank, list(ids)] for rank, ids in source.token_order()] == expected["assignments"]
    assert source.payload_matrix(16) == tuple(
        tuple(0 if src == dst else count * 16 for dst, count in enumerate(row))
        for src, row in enumerate(expected["peer_rows"])
    )
    experts_per_rank = layer.num_experts // ep
    receipt = expert_assignment_ledger(source).value
    assert receipt.basis == "source_force_eplb_masked_integer_counts"
    assert receipt.valid_token_rank_counts == geometry and receipt.allocated_global_tokens.value == concurrency
    assert list(receipt.global_expert_rows) == expected["expert_rows"]
    assert [list(counts) for counts in receipt.peer_assignment_rows] == expected["peer_rows"]
    for rank in range(ep):
        base = rank * experts_per_rank
        local = expected["expert_rows"][base:base + experts_per_rank]
        assert list(receipt.rank_expert_rows[rank]) == local
        issued_rows = sum(((count + 15) // 16) * 16 for count in local)
        col_width = layer.moe_intermediate_size // case.runtime.parallel.etp
        assert 2 * issued_rows * case.model.hidden_size * col_width >= 0
    kernels = tuple(kernel for _, group in compiled.physical_plan.kernels_by_rank for kernel in group)
    assert all(kernel.capture_mode == "eager" for kernel in kernels)
    assert {"aclnnMoeDistributeDispatchV2", "aclnnMoeDistributeCombineV2"} <= {
        kernel.abi_binding.aclnn_symbol for kernel in kernels
    }


def test_force_eplb_frozen_eager_subset():
    ids = sorted("::".join(row[:3]) for row in _FROZEN_WORKLOADS)
    # The six repaired eager cells are a subset of the published 132 clean cells.
    assert hashlib.sha256("".join(f"{case_id}\n" for case_id in ids).encode()).hexdigest() == (
        "daabfeb1171c4d60c532f26d3294d299eba229a57109fd0730f9f94f113d1d1f"
    )
    assert len(set(ids)) == 6
    clean_counts = {_A3: 98, "Ascend910_9382": 10, _A5: 24}
    tested_counts = Counter(row[3] for row in _FROZEN_WORKLOADS)
    assert tested_counts == {_A3: 2, "Ascend910_9382": 4}
    assert sum(clean_counts.values()) == 132
    assert sum((Counter(clean_counts) - tested_counts).values()) == 126


@pytest.mark.parametrize("transport", ("allgather", "alltoall"))
def test_force_eplb_explicit_transport_controls(transport):
    spec = SimulationSpec(
        model=_MOE,
        hardware=HardwareTarget(_A3, 2),
        parallel=ParallelSpec(dp=2, tp=1, ep=2),
        opt=OptimizationSpec(force_eplb=True, graph_capture="eager", moe_comm_mode=transport),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec)
    case, _, _, _ = bridge_scenario_to_contracts(scenario)
    assert case.runtime.sharding_overrides.force_eplb_transport == transport
    assert case.runtime.sharding_overrides.moe_comm_mode == transport
    assert case.runtime.kernels["force_eplb_source"] == {"kind": f"ascend_{transport}_force_eplb", "global_bs": 0}
    step = resolve_step(scenario, DecodeRequest(bs=4, ctx=256))
    compiled = admit_and_compile_step(step, evaluate=True)
    assert compiled.span_ms > 0
    layer = case.model.layer_plans[0]
    routing = select_realization(case.runtime, layer, phase="decode", tokens=2, valid_tokens=2)
    assert isinstance(routing, SourceForceEplb) and routing.transport == routing.caller_mode == transport
    assert expert_assignment_ledger(routing).value.basis == "source_force_eplb_masked_integer_counts"
    with pytest.raises(ModelingError, match="requires_compatible_communicator"):
        resolve_scenario(spec.with_parallel(ep=1))
    with pytest.raises(ModelingError, match="requires_caller_descriptor"):
        select_realization(replace(case.runtime, kernels={}), layer, phase="decode", tokens=2, valid_tokens=2)


@pytest.mark.parametrize(("method", "selector"), (("ngram", False), ("mtp", True)),
                         ids=("ngram_spec3_acc2", "mtp_spec3_acc2"))
def test_qwen4exp_public_effective_length_sync(method, selector):
    spec = SimulationSpec(
        model="qwen3.8-flash-next",
        hardware=HardwareTarget(_A3, 4),
        parallel=ParallelSpec(tp=4, ep=4, pcp=1, dcp=1),
        opt=OptimizationSpec(sparse_kv_offload=False, force_eplb=True),
        speculation=SpeculationSpec(method=method, proposal_tokens=3, acceptance_length=2.0),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec)
    case, sc, qp, lp = bridge_scenario_to_contracts(scenario)
    request = StepRequest("decode", scope="model", requests=(
        RequestView("r", 4, 256, True, "decode", draft_proposal_tokens=3),
    ), admission_mode=_PROBE)
    plan = CanonicalOriginSpine(case).resolve_environment(
        request, scenario=sc, quant_plan=qp, lowering=lp,
    ).qwen4_exp_length_sync.value
    assert plan.effective_selector is selector and plan.init_sync_required is selector
    assert plan.steady_copy_and_wait is not selector
    sample = Qwen4ExpSyncEvidence(effective_selector=selector, rank=0, step_index=4, steady_window_complete=True)
    if selector:
        initial = Qwen4ExpSyncEvidence(init_sync_observed=True, init_sync_stream_id="cpu-length-init", rank=0)
        steady = replace(sample, steady_exact_snapshot_updated=False, optimistic_cpu_lengths=(260,),
                         rejection_adjusted_device_positions=(257,), rejection_adjusted_device_lengths=(258,))
        assert plan.bind_evidence(steady, init=initial).init_sync_stream_id == "cpu-length-init"
        with pytest.raises(ModelingError, match="separate_initialization"):
            plan.bind_evidence(steady)
    else:
        steady = replace(sample, steady_copy_bytes=4, steady_copy_stream_id="d2h-copy", steady_event_id="exact-4",
                         steady_consumer_event_id="exact-4", steady_consumer_wait_observed=True,
                         steady_exact_snapshot_updated=True)
        assert plan.bind_evidence(steady) == steady
        with pytest.raises(ModelingError, match="steady_copy_and_matching_wait"):
            plan.bind_evidence(replace(steady, steady_consumer_event_id="exact-3"))


def test_qwen4exp_p22_sparse_offload_rejection():
    with pytest.raises(ModelingError, match="P-22:sparse_kv_offload_requires_uncompressed_index_topk"):
        resolve_scenario(
            SimulationSpec(
                model="qwen3.8-flash-next",
                hardware=HardwareTarget(_A3, 4),
                parallel=ParallelSpec(tp=4, ep=4),
                opt=OptimizationSpec(sparse_kv_offload=True),
                speculation=SpeculationSpec(method="mtp", proposal_tokens=3),
                admission_tier="structural_probe",
            )
        )
