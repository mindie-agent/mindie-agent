# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""L0 canonical wire custody for Ascend tensor and benchmark records."""

import json
from dataclasses import FrozenInstanceError, dataclass, replace
from enum import Enum
from fractions import Fraction
from hashlib import sha256
from time import perf_counter
from typing import get_args

import pytest
from mindie_agent.contracts import codec, wire
from mindie_agent.contracts.ir.spine import (
    DispatchProof,
    DType,
    Presence,
    RealizedBinding,
    TensorDesc,
    TensorSlot,
)
from mindie_agent.profiler.bench.planner import BackendCapabilities, compile_wire_case
from mindie_agent.profiler.bench.profile_plans import build_calibration_plan
from mindie_agent.profiler.sources.sources_csv import CsvSource, probe_csv
from mindie_agent.sim import ir as sim_ir
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.program.stages import KernelProgram, NativeProgram
from mindie_agent.sim.prediction.runtime.engine import Engine, Resource
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.primitives.loader import (
    load_primitives,
    resolve_dispatch_envelope,
    resolve_gather_cold_bw,
)
from mindie_agent.sim.schema.datapath import datapath_for_die
from tests.perf.conftest import QWEN_DENSE, ROOT, Workload

pytestmark = pytest.mark.tier0

CAPTURE = ROOT / "tests/profiler/fixtures/r64_qbmm_dual_load/kernel_details.csv"


def _roundtrip(perf, record, culprit):
    payload = codec.dumps(record)
    times = []
    for _ in range(25):
        start = perf_counter()
        restored = codec.loads(codec.dumps(record), expect=type(record))
        times.append((perf_counter() - start) * 1000)
    perf.check("codec_roundtrip_p95_ms", 5.0, sorted(times)[23], relation="lt",
               culprit=culprit, details={"samples_ms": times, "wire_bytes": len(payload)})
    perf.check("canonical_ir_equal", record, restored, culprit=culprit)
    perf.check("canonical_wire_equal", payload, codec.dumps(restored), culprit=culprit)
    digest = codec.CODEC.digest("perf-ir", record)
    perf.check("canonical_digest", digest, codec.CODEC.digest("perf-ir", restored), culprit=culprit)
    perf.check("digest_domain_separation", False,
               digest == codec.CODEC.digest("perf-observation", restored), culprit=culprit)


def test_a5_qbmm_realized_binding_and_fractal_nz_codec(perf):
    perf.scenario(Workload("glm5.1", "Ascend950DT_9582", tp=1, ep=16, dp=16, batch=1,
                           seq_len=1024, layers=0))
    with perf.stage("capture_ingress"):
        captured = CAPTURE.read_bytes()
        provenance = json.loads(CAPTURE.with_name("provenance.json").read_bytes())
        perf.check("capture_sha256", provenance["fixture_csv_sha256"], sha256(captured).hexdigest(),
                   culprit="serialization: kernel_details.csv")
        tail, full = CsvSource(probe_csv(CAPTURE), rank_id="2", rank_index=2).iter_events(strict=True)
        perf.check("captured_kernel_duration_ns", 246_132, full.duration_ns, culprit=full.name)
        perf.check("captured_tail_duration_ns", 34_665, tail.duration_ns, culprit=tail.name)
    with perf.stage("realized_binding_codec"):
        # Storage and logical layout come from the full-grid captured NZ QBMM row.
        weight = TensorDesc(logical_shape=(16384, 6144), storage_shape=(192, 1024, 16, 32),
                            strides=(6144, 1), offset_elements=0, dtype=DType.FP8_E4M3,
                            format_code=29, storage_bytes=16384 * 6144, storage_id="weight")
        binding = RealizedBinding(
            op_id=full.name,
            slots=(TensorSlot(abi_index=1, name="weight", role="input", presence=Presence.PRESENT,
                              tensors=(weight,), is_list=False),),
            attributes=(), ragged=None, group=None, comm=None,
            # The capture supplies a dispatch symbol and task ID. The codec replay makes no
            # claim of a numerics pass, binary qualification, or an allocation-free launch.
            proof=DispatchProof(trace_id=full.task_id, loaded_binary_sha256="", provider_build="",
                                symbols_in_order=(full.name,), numerics_passed=False,
                                preallocated_outputs=False, allocations_inside_boundary=0),
        )
        _roundtrip(perf, binding, full.name)
        nd = replace(weight, storage_shape=weight.logical_shape, format_code=2)
        altered = replace(binding, slots=(replace(binding.slots[0], tensors=(nd,)),))
        perf.check("digest_binds_storage_layout", False,
                   codec.CODEC.digest("perf-ir", binding) == codec.CODEC.digest("perf-ir", altered),
                   culprit=f"{full.name}: ABI slot 1 FRACTAL_NZ")


def test_calibration_plan_seal_and_timing_free_custody(tmp_path, perf):
    perf.scenario(replace(QWEN_DENSE, tp=1, batch=1))
    with perf.stage("calibration_plan_codec"):
        plan = build_calibration_plan("quick", "matmul", sku=QWEN_DENSE.chip,
                                      dtypes=("bf16",), capture_modes=("eager",))
        # The public calibration compiler carries a reverse lookup. The blind handoff
        # carries only the plan declaration and uses a new seal over that exact body.
        blind = {key: value for key, value in plan.items()
                 if key not in {"plan_sha256", "reverse_index", "profile", "op_family", "training_manifest_sha256"}}
        blind["cases"] = [{key: val for key, val in row.items() if key != "identities"}
                          for row in plan["cases"]]
        blind["plan_sha256"] = sha256(wire.canonical_bytes(blind)).hexdigest()
        path = tmp_path / "calibration.json"
        path.write_bytes(wire.canonical_bytes(blind))
        loaded = wire.read_bench_plan(path.read_bytes(), blind=True)
        perf.check("blind_plan_schema", "mindie-bench-plan/2", loaded.source_schema,
                   culprit="serialization: public calibration wire")
        perf.check("blind_plan_case_identity", [row["case_id"] for row in plan["cases"]],
                   [row.case_id for row in loaded.cases], culprit="serialization: case IDs")
        perf.check("blind_plan_canonical_bytes", path.read_bytes(), wire.write_bench_plan(loaded),
                   culprit="serialization: canonical plan write")
        with pytest.raises(codec.CodecError) as tampered:
            wire.read_bench_plan(wire.canonical_bytes({**blind, "sku": "Ascend910_9362"}), blind=True)
        perf.check("tamper_diagnosis", True, "public_plan_seal_mismatch" in str(tampered.value),
                   culprit="serialization: plan_sha256")
        leaked_plan = {key: val for key, val in blind.items() if key != "plan_sha256"}
        leaked_plan["predicted_ms"] = 0.125
        leaked_plan["plan_sha256"] = sha256(wire.canonical_bytes(leaked_plan)).hexdigest()
        with pytest.raises(codec.CodecError) as leaked:
            wire.read_bench_plan(wire.canonical_bytes(leaked_plan), blind=True)
        perf.check("timing_leak_diagnosis", True, "blind_prediction_field" in str(leaked.value),
                   culprit="serialization: blind prediction fields")
    with perf.stage("execution_plan_codec"):
        execution = compile_wire_case(plan["cases"][0], 1, stage="s0_local",
                                      caps=BackendCapabilities())
        _roundtrip(perf, execution, f"{loaded.cases[0].case_id}: compiled GEMM plan")


@pytest.mark.parametrize("member", get_args(sim_ir.LeafKernelSpec))
def test_leaf_spec_is_a_closed_frozen_union(member):
    spec = member()
    assert spec.kind in sim_ir.LEAF_SPEC_KINDS
    assert "__dict__" not in dir(spec)
    with pytest.raises(FrozenInstanceError):
        spec.kind = "unknown"


def test_unique_leaf_discriminators_and_descriptor():
    members = get_args(sim_ir.LeafKernelSpec)
    assert len(members) == len(sim_ir.LEAF_SPEC_KINDS) == 12
    assert {member().kind for member in members} == sim_ir.LEAF_SPEC_KINDS

    @dataclass(frozen=True, slots=True)
    class VectorLeaf:
        def build_program(self, op, hw):
            return _leaf()

    owner = sim_ir.LeafKernelDescriptor(
        "vector", frozenset({"vector_norm"}), frozenset({"rms_norm"}), VectorLeaf(),
        declared_feature_flags=frozenset({"quantized_norm"}),
    )
    assert owner.declared_feature_flags == {"quantized_norm"}
    assert owner.kernel.build_program(None, None).family == owner.family_name
    with pytest.raises(ValueError, match="unknown_leaf_spec_kinds"):
        replace(owner, supported_spec_kinds=frozenset({"unknown"}))

    realized = sim_ir.ResolvedAbiCapability(
        "rms_norm", "aclnnRmsNorm", True, None, "aclnn", "caller", None,
        active_feature_flags=owner.declared_feature_flags,
    )
    assert realized.active_feature_flags <= owner.declared_feature_flags


def test_tensor_port_and_pd_cache_plane_keep_layout_and_scale_bytes():
    port = sim_ir.TensorPortContract(
        "activation", "MXFP8", sim_ir.DTypeCode.MXFP8, (2, 32), (2, 32), 64, 64,
        scales=sim_ir.ScalePlane("e8m0_block1x32", sim_ir.DTypeCode.FP8_E8M0, "", (2, 1), 2, 32),
        producer_op_id="norm", producer_port_name="quantized",
        quant_already_materialized=True, onchip_ub_resident=True,
    )
    transfer = sim_ir.CacheTransferContract(
        "t1", "mla_latent", "prefill_to_decode", sim_ir.DTypeCode.BF16, sim_ir.DTypeCode.MXFP8, "PACKED_LATENT",
        "C8_MXFP", (0,), (1,), ((0, 64), (64, 66)), port.payload_bytes,
        port.scale_bytes, 66, "RoCE", is_blocking_ttft=True, requires_cast_before_send=True,
    )
    spec = sim_ir.CacheCommitKernelSpec(
        variant="pd_kv_handoff_cast", state_plane=transfer.state_plane,
        cache_dtype=transfer.decode_dtype, cache_layout=transfer.decode_layout, transfer=transfer,
    )
    assert spec.transfer.wire_bytes == port.payload_bytes + port.scale_bytes
    assert spec.transfer.requires_cast_before_send and spec.transfer.is_blocking_ttft
    assert sim_ir.canonical_sha256(transfer) != sim_ir.canonical_sha256(replace(transfer, transport="HCCS"))


@pytest.mark.parametrize(("proposals", "accepted"), [(3, Fraction(2)), (7, Fraction(4)), (3, Fraction(5, 2))])
def test_speculative_width_and_draft_routing_conservation(proposals, accepted):
    spec = sim_ir.SpeculativeStepContract(
        "mtp", "draft_step", proposals, 1 + proposals, accepted, 1 + proposals,
        1 + proposals - accepted, mrv2_aligned_ssm_copy=True,
    )
    routing = sim_ir.RoutingRealizationContract(
        "draft-routing", "skewed", 2, 4, 4, 0, 2, 6, 3, 4, (4, 0),
        1, 3.0, 4, 4 / 3, (4, 0), is_draft_layer=True, verify_width=spec.verify_width, speculative=Slot.of(spec) if spec is not None else Slot.empty(),
    )
    assert routing.active_experts_per_rank == 1
    assert routing.max_rank_received_tokens == 4
    assert routing.token_shards == 1 and not routing.routing_sp_enabled
    balanced = replace(routing, routing_policy="balanced", local_received_tokens=3, per_expert_token_counts=(2, 1),
                       active_experts_per_rank=2, max_rank_received_tokens=3, straggler_skew_ratio=1.0,
                       straggler_rank_token_counts=(2, 1))
    assert balanced.active_experts_per_rank > routing.active_experts_per_rank
    assert balanced.max_rank_received_tokens < routing.max_rank_received_tokens
    with pytest.raises(ValueError, match="experts_not_divisible_by_ep"):
        replace(routing, num_physical_experts=5, redundant_slots=1)
    with pytest.raises(ValueError, match="routing_local_token_conservation_violated"):
        replace(routing, local_received_tokens=3)
    with pytest.raises(ValueError, match="routing_straggler_token_conservation_violated"):
        replace(routing, straggler_rank_token_counts=(3, 0))
    with pytest.raises(ValueError, match="routing_spec_verify_width_mismatch"):
        replace(routing, verify_width=1)
    with pytest.raises(ValueError, match="spec_verify_width_mismatch"):
        replace(spec, verify_width=1)
    with pytest.raises(ValueError, match="spec_accepted_tokens_out_of_bounds"):
        replace(spec, accepted_tokens_expected=float("nan"))


def test_pcp_query_and_kv_vectors_describe_the_same_rank():
    cp = sim_ir.ContextParallelParams(
        2, 1, cp_mode="pcp_ring", pcp_rank_q_lens=(2, 1),
        pcp_rank_kv_lens=(10, 7), global_seq_lens=(20, 14),
    )
    spec = sim_ir.AttentionKernelSpec(query_tokens=3, sequences=((2, 10), (1, 7)), cp=Slot.of(cp))
    with pytest.raises(ValueError, match="attention_local_query_tokens_mismatch"):
        replace(spec, query_tokens=5)
    with pytest.raises(ValueError, match="attention_sequences_mismatch_pcp_rank_q_lens"):
        replace(spec, sequences=((1, 10), (2, 7)))
    with pytest.raises(ValueError, match="attention_sequences_mismatch_pcp_rank_kv_lens"):
        replace(spec, sequences=((2, 20), (1, 14)))


def _leaf(**changes):
    key = (0, 0, 0, "vector.0")
    lineage = sim_ir.CaptureAndCalibrationLineage(
        key, ("logical.0",), "vector", "rms_norm", "aclnnRmsNorm", "AIV",
        sim_ir.CaptureEligibility(True, "aclgraph_full", "aclgraph_replay", 2.0, 1.0),
        sim_ir.TheoreticalLowerBound(2.0, 1.0, 0.0, l_star_us=2.0),
    )
    source = sim_ir.LeafExecutionProgram(
        key, "vector", "rms_norm", "dag", sim_ir.ResourceWorkTerms(), lineage,
        sim_ir.StreamOverlapContract(0, "compute_main"),
    )
    return replace(source, **changes)


def test_capture_and_lower_bound_lineage():
    lineage = _leaf().lineage
    assert lineage.theoretical_bound.l2_hit_adjusted
    assert lineage.theoretical_bound.l_star_us == 2.0
    assert lineage.capture.captured_replay_launch_us <= lineage.capture.eager_host_launch_us
    with pytest.raises(ValueError, match="aclgraph_launch_exceeds_eager"):
        replace(lineage.capture, eager_host_launch_us=0.5)
    with pytest.raises(ValueError, match="d2h_sync_incompatible_with_graph_capture"):
        replace(lineage.capture, requires_d2h_sync=True)
    with pytest.raises(ValueError, match="theoretical_l_star_mismatch"):
        replace(lineage.theoretical_bound, l_star_us=1.0)


def test_symbolic_limits_include_nested_programs():
    stage = sim_ir.LeafStageSpec("copy")
    phase = sim_ir.WavePhaseSpec("tile", (stage,), repeat_count=10**12)
    wave = sim_ir.TileWaveSpec(1, (0,), (phase,), wave_repeats=10**12)
    assert len(wave.phases) == len(phase.stages) == 1
    assert wave.phases[0].repeat_count == wave.wave_repeats == 10**12
    large_phase = replace(phase, stages=(stage,) * 257)
    assert len(large_phase.stages) == 257
    with pytest.raises(ValueError, match="tile_wave_phase_limit_exceeded"):
        replace(wave, phases=(phase,) * 65)
    with pytest.raises(ValueError, match="tile_wave_slots_depth_out_of_bounds"):
        replace(wave, slots_depth=17)
    streamed = _leaf(branches=(sim_ir.ParallelBranchSpec("aux", 1, tile_waves=(wave,) * 129),))
    assert sum(mult for _, mult in streamed.stage_runs()) == 129 * (10**24)
    with pytest.raises(ValueError, match="native_peer_num_chunks_out_of_bounds"):
        sim_ir.NativePeerProtocolSpec("mc2_fullmesh", (1,), 0, 4096, 65)
    with pytest.raises(ValueError, match="c11_wave_accel_requires_tile_waves"):
        _leaf(use_c11_wave_accel=True)


def test_type_tags_and_digest_cache_preserve_value_semantics(monkeypatch):
    @dataclass(frozen=True, slots=True)
    class OtherStage:
        stage_id: str

        def canonical_fields(self, encode):
            return {"stage_id": encode(self.stage_id)}

    @dataclass(frozen=True, slots=True)
    class First:
        value: str

        def canonical_fields(self, encode):
            return {"value": encode(self.value)}

    @dataclass(frozen=True, slots=True)
    class Second:
        value: str

        def canonical_fields(self, encode):
            return {"value": encode(self.value)}

    class Flag(Enum):
        SET = "on"

    assert sim_ir.canonical_sha256(First("x")) != sim_ir.canonical_sha256(Second("x"))
    assert sim_ir.canonical_sha256(Flag.SET) != sim_ir.canonical_sha256("on")
    assert sim_ir.canonical_sha256(OtherStage("s")) != sim_ir.canonical_sha256({"stage_id": "s"})
    leaf = _leaf()
    duplicate = replace(leaf)
    digest = leaf.program_sha256
    assert digest == sim_ir.canonical_sha256(leaf)
    assert leaf == duplicate and hash(leaf) == hash(duplicate)

    def unexpected_hash(_):
        pytest.fail("Repeated digest access recomputed the record")

    monkeypatch.setattr("mindie_agent.sim.ir.bindings.canonical_sha256", unexpected_hash)
    assert leaf.program_sha256 == digest


@pytest.mark.parametrize("sku", ["Ascend910B4", "Ascend910_9362", "Ascend950DT_9582"])
def test_bound_primitive_surface_matches_verified_table(sku):
    hw = resolve_hardware_env(sku)
    table = load_primitives(hw.primitive_binding.sku_id)
    for name, value in table.binding_bands():
        primitive, *path, stat = name.split(".")
        if len(path) == 1:
            looked = hw.primitive_band(primitive, path[0], stat=stat)
            got = looked.matches[0] if looked.matches else None
            assert got == (value if value > 0 else None)
    for row in (1, 88, 256, 520, 786, 2048, 10**6):
        for scatter in (True, False):
            assert hw.gather_cold_bw(row, scatter=scatter) == resolve_gather_cold_bw(Slot.of(table), row, scatter=scatter)
    assert hw.microarch.present
    assert hw.microarch.value.aic_count > 0 and hw.microarch.value.aiv_count > 0
    assert hw.microarch.value.hbm_read_gbps > 0.0
    if hw.dispatch_envelope.present:
        from mindie_agent.sim.hub.hardware_env import _ascend_hardware
        other = resolve_dispatch_envelope(table, datapath_for_die(_ascend_hardware(sku, None).dies[0]))
        assert other.present
        assert hw.dispatch_envelope.value.aiv_sync_floor_ms(8) == other.value.aiv_sync_floor_ms(8)
        assert hw.dispatch_envelope.value.stream_event_ms == other.value.stream_event_ms


def test_leaf_dag_and_parallel_branches_share_engine_stream_events():
    hw = resolve_hardware_env("Ascend950DT_9582", mode="disabled")
    linked_signal = sim_ir.StreamEventHandle("tile-ready", "producer", 0, "compute_main", "produce")
    linked_wait = sim_ir.StreamWaitHandle("tile-ready", 1, "compute_shared_expert")
    produce = sim_ir.LeafStageSpec("produce", sim_ir.ResourceWorkTerms(aiv_ops=64),
                                  deliveries=(sim_ir.DeliveryTerm("token", 1),))
    tail = sim_ir.LeafStageSpec("tail", latency_ms=3.0, keep_empty=True)
    signals = sim_ir.StreamOverlapContract(0, "compute_main", signal_events=(linked_signal,))
    waits = sim_ir.StreamOverlapContract(1, "compute_shared_expert", wait_events=(linked_wait,))
    producer = lower_leaf_program(_leaf(
        stages=(tail, produce), sync_edges=(sim_ir.SyncEdge("produce", "tail"),), stream_overlap=signals,
    ), hw)
    consumer = lower_leaf_program(_leaf(
        execution_kind="parallel_branches", stream_overlap=waits,
        branches=(
            sim_ir.ParallelBranchSpec("left", 1, (sim_ir.LeafStageSpec("wait", latency_ms=2.0),)),
            sim_ir.ParallelBranchSpec("right", 2, (sim_ir.LeafStageSpec("wait", latency_ms=1.0),)),
        ),
        floor=sim_ir.LowerBoundFloor(setup_ms=0.25, minimum_ms=2.5),
    ), hw)
    engine = Engine([Resource("vector", 64.0)], backend=Slot.of("python"))
    ready = engine.submit("ready")
    events = {}
    received = consumer.start(engine, "consumer", ready, stream_events=events)
    produced = producer.start(engine, "producer", ready, stream_events=events)
    engine.advance(until=(produced, received), first=False)
    assert events["tile-ready"].time == 1.0
    assert produced.time == 4.0
    assert received.time == 3.5
    assert engine.delivered["token"] == 1


def test_leaf_wave_packs_bounded_c11_plan_and_matches_python_engine():
    hw = resolve_hardware_env("Ascend950DT_9582")
    copy = sim_ir.LeafStageSpec("tile", sim_ir.ResourceWorkTerms(aiv_ops=128),
                               caps=(sim_ir.PipeCapTerm("aiv", 128.0),),
                               placement=(sim_ir.PipePlacement("aiv", (0,)),),
                               deliveries=(sim_ir.DeliveryTerm("copy_bytes", 64),))
    drain = sim_ir.LeafStageSpec("drain", latency_ms=0.25)
    phase = sim_ir.WavePhaseSpec("tile", (copy,), repeat_count=4)
    wave = sim_ir.TileWaveSpec(1, (0,), (phase,), Slot.of(sim_ir.WavePhaseSpec("end", (drain,), is_drain=True)),
                               slots_depth=3, wave_repeats=2)
    source = _leaf(execution_kind="periodic_waves", tile_waves=(wave,), use_c11_wave_accel=True)
    lowered = lower_leaf_program(source, hw)
    results = []
    for backend in ("python", "c"):
        engine = Engine([Resource("vector", 128.0)], backend=Slot.of(backend))
        packed = lowered.program.pack(engine, wave.wave_repeats)
        assert packed.present
        struct = packed.value.struct
        assert struct.slots_depth == 3
        assert struct.n_waves == wave.wave_repeats and struct.n_wsigs == struct.n_pruns == 1
        assert struct.n_phases == 2 and struct.n_stages == 2
        assert struct.prun_count[0] == 4
        assert struct.core_res_units[0] == 0
        assert struct.lnk_cap[0] == 128.0
        done = lowered.start(engine, "test", engine.submit("ready"))
        engine.advance(until=(done,))
        results.append((done.time, dict(engine.serviced), dict(engine.delivered)))
        if backend == "c":
            assert engine._accel.present
            assert engine._accel.value.native_epochs_executed == 1
    assert results[0] == results[1] == (8.5, {"vector": 1024.0}, {"copy_bytes": 512.0})


def test_leaf_wave_uses_engine_stages_for_allocation_and_lag():
    hw = resolve_hardware_env("Ascend950DT_9582")
    stage = sim_ir.LeafStageSpec(
        "load", sim_ir.ResourceWorkTerms(mte1_bytes=32), priority=2,
        allocations=(sim_ir.BufferAllocation("slot", "l1", 32),),
    )
    phase = sim_ir.WavePhaseSpec("body", (stage,), (sim_ir.SyncEdge("load", "load", "loop_lag", 2),), 4)
    wave = sim_ir.TileWaveSpec(1, (0,), (phase,), slots_depth=3)
    source = _leaf(execution_kind="periodic_waves", tile_waves=(wave,), use_c11_wave_accel=True)
    engine = Engine([Resource("mte1", 32.0)], pools={"l1": 32}, backend=Slot.of("c"))
    lowered = lower_leaf_program(source, hw)
    assert not lowered.program.pack(engine, wave.wave_repeats).present
    done = lowered.start(engine, "with_slot", engine.submit("ready"))
    engine.advance(until=(done,))
    assert done.time == 4.0
    assert engine.peak_allocated["l1"] == 32
    assert not engine.allocations


def test_leaf_native_peer_passes_full_spec_to_cohort_binder():
    hw = resolve_hardware_env("Ascend950DT_9582")
    protocol = sim_ir.NativePeerProtocolSpec("shmem_direct_peer", (1, 2), 0, 4096, 4,
                                             hop_startup_ms=0.002, status_sync_bytes=16)
    source = _leaf(execution_kind="native_peer", native_peer=Slot.of(protocol))
    with pytest.raises(ValueError, match="leaf_native_peer_requires_protocol_binder"):
        lower_leaf_program(source, hw)
    native = NativeProgram(KernelProgram(()), (("link_bytes", Fraction(4096)),))

    def bind(program, hardware):
        assert program.native_peer.value is protocol and hardware is hw
        return native

    assert lower_leaf_program(source, hw, bind_native_peer=bind).program is native


def test_leaf_hbm_access_keeps_copy_and_l2_work_separate_from_dram_service():
    hw = resolve_hardware_env("Ascend950DT_9582")
    read = sim_ir.DirectionalHbmAccess(0, "read", 48, 64, 32, 32, 32, 40.0, "mte2_aic")
    source = _leaf(stages=(sim_ir.LeafStageSpec("load", coupled=True, hbm_accesses=(read,)),))
    lowered = lower_leaf_program(source, hw)
    bus, = lowered.buses
    stage, = lowered.program.stages
    assert stage.work["mte2_aic"] == 64.0
    assert stage.work["l2"] == 32.0
    assert stage.work[bus.row_r] == 40.0 / bus.read_bytes_per_ms
    assert lowered.source.stages[0].hbm_accesses == (read,)
    totals = []
    for backend in ("python", "c"):
        engine = Engine([Resource("mte2_aic", 64.0), Resource("l2", 32.0)], backend=Slot.of(backend))
        done = lowered.start(engine, "hbm", engine.submit("ready"))
        engine.advance(until=(done,))
        totals.append((done.time, dict(engine.serviced), dict(engine.delivered)))
        assert engine.delivered[bus.ctr_r] == 40.0
    assert totals[0] == totals[1]
