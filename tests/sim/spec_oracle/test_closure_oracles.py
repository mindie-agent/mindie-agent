# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Differential oracle tests and red-to-green ratchet against closure_manifest.json."""

from __future__ import annotations

import ast
import json
import struct
from collections import Counter
from dataclasses import fields, replace
from fractions import Fraction
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from traceback import walk_tb
from typing import Any

import pytest
from mindie_agent import sim
from mindie_agent.contracts.reconciliation import (
    ClockIntervalSample,
    DvfsEstimate,
    ExpectedHardwareProfile,
    ExpectedKernelSpec,
    ExpectedStepPlan,
    ExpectedStepSummary,
    Law5TolerancePolicy,
    Layer1OpDiff,
    ObservedKernelRecord,
    ObservedStepAccounting,
    ObservedStepBundle,
    ObservedStepSelection,
    ObservedTraceStep,
    RawSignedInterval,
    SuperKernelAdmissionEvidence,
    effective_ape_pct,
)
from mindie_agent.contracts.stage_e_admission import ProvenanceTier, SimulationAdmissionMode
from mindie_agent.profiler.reconcile.dvfs import (
    _waterfall_bins,
    apply_piecewise_dvfs,
    integrate_clock_work_ratio,
)
from mindie_agent.profiler.reconcile.engine import (
    ReconciliationCapabilityGap,
    _guard_superkernel,
    reconcile_four_layer,
)
from mindie_agent.profiler.reconcile.law5_and_waterfall import _delta_group, grade_accuracy
from mindie_agent.profiler.reconcile.layers import select_scoped_window
from mindie_agent.sim.agent import api as agent_api
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.catalog.checkpoint_reader import read_modelslim_description_mapping
from mindie_agent.sim.catalog.fleet import catalog_reduction_inventory, catalog_stage_word
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.obligation_deriver import (
    ObligationDerivationContext,
    bind_logical_boundary,
    derive_source_ledger,
    verify_catalog_reduction,
)
from mindie_agent.sim.export.bundle import project_sealed_winner
from mindie_agent.sim.export.ooxml import Worksheet
from mindie_agent.sim.export.surface_validation import validate_export_bundle
from mindie_agent.sim.export.xlsx_summary import (
    TamperedSurfaceProjectionError,
    populate_summary_sheet,
)
from mindie_agent.sim.frontend.driver import (
    _build_parallel_topology,
    admit_and_compile_step,
    build_logical_graph,
    compile_logical_step,
)
from mindie_agent.sim.hub import spine as spine_mod
from mindie_agent.sim.hub.abi_resolver import (
    DCCI_AFTER_KERNEL_END,
    SUPERKERNEL_FAMILY,
    DefaultAbiCapabilityResolver,
    load_cann_abi_snapshot,
)
from mindie_agent.sim.hub.evaluator import _bind_l2_reads, _residency_access, lower_physical_kernel
from mindie_agent.sim.hub.feature_resolver import (
    FeatureCompositionWitness,
    FeatureMechanismResolver,
    FeaturePredecessor,
    FeatureRequestOptions,
    PackedNibbleWrite,
    RationalErrorStep,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering import SuperKernelTransaction, seal_superkernel_region
from mindie_agent.sim.hub.quant_resolver import resolve_checkpoint_weight_quant
from mindie_agent.sim.hub.roofline import dram_service, kernel_roofline
from mindie_agent.sim.ir.affine_legalize import (
    AliasZeroCopyWitness,
    AuthorizedBitRegion,
    BitAffineLayout,
    ConsumerPortContract,
    ExplicitCapabilityGap,
    MaterializeGlueOpWitness,
    check_alignment_bits,
    check_authorized_bit_region,
    check_write_injective,
    is_dense_bit_affine_map,
    is_dense_bits,
    legalize_affine_edge,
)
from mindie_agent.sim.ir.bindings import (
    CANONICAL_WIRE_VERSION,
    HBM,
    HOST_DRAM,
    SSD_NVME,
    DTypeCode,
    FabricPortKey,
    PhysicalRouteKey,
    PortName,
    ResourceKey,
    StoragePoolId,
    ValidatedDomainId,
    canonical_json_value,
    canonical_sha256,
)
from mindie_agent.sim.ir.ceiling_ir import DualBoundCertificate, EventDagSpec
from mindie_agent.sim.ir.conservation import BitAffineIndexMap, StepBoundary, admit_logical_graph
from mindie_agent.sim.ir.hub_contracts import ResolvedAbiCapability, StackBindingPolicy
from mindie_agent.sim.ir.leaf_linkage import CaptureEligibility
from mindie_agent.sim.ir.leaf_program import (
    DeliveryTerm,
    DirectionalHbmAccess,
    LeafStageSpec,
    ResourceWorkTerms,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    AicpuCommKernelSpec,
    CollectiveKernelSpec,
    DirectedWireTransfer,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec, derive_reshard
from mindie_agent.sim.ir.logical_graph import (
    ElimWitness,
    LogicalModelGraph,
    LogicalOpNode,
    SpeculativeContract,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import KvPortGeometry
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    LinearSemantics,
    NormPointwiseSemantics,
)
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
    SealedExecutionEnvelope,
    TensorPortContract,
)
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.ir.window_lag import (
    LagReaderEdge,
    PositiveLagWindowSpec,
    TerminalLagMode,
    validate_positive_lag_window,
    verify_two_window_splice,
)
from mindie_agent.sim.ir.workload_distribution import HandoffDemand
from mindie_agent.sim.modeling.contracts import ResourceChoiceProgram
from mindie_agent.sim.modeling.linear_program import check_bound_certificate, solve_farkas_dual
from mindie_agent.sim.prediction.cache_execution import CacheExecution
from mindie_agent.sim.prediction.cache_path import SpeculativeTreeCommit
from mindie_agent.sim.prediction.disaggregated import serving as pd_serving
from mindie_agent.sim.prediction.execution.submission import is_zero_kernel_view
from mindie_agent.sim.prediction.graph_analysis import DeclaredGraphReplay
from mindie_agent.sim.prediction.offload.policy import _RouteHop, _validate_offload_route
from mindie_agent.sim.prediction.operators.collectives.leaf import CollectiveLeaf
from mindie_agent.sim.prediction.operators.vector import VECTOR_DESCRIPTOR
from mindie_agent.sim.prediction.pd_connector.handoff import PDHandoff, PDTransfer
from mindie_agent.sim.prediction.runtime.l2_residency import (
    AdmissionMemoryView,
    admit_memory_ledger,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    MemoryAccessPattern,
    ReuseKey,
    SectorCoverage,
    directional_access_record_for,
)
from mindie_agent.sim.prediction.sharding.routing import (
    SourceForceEplb,
    independent_topk_peak,
    select_realization,
)
from mindie_agent.sim.prediction.structure import normalize_case
from mindie_agent.sim.primitives.loader import CalibratedRateOverlay
from mindie_agent.sim.reconciliation.contracts import ProfilerCapture
from mindie_agent.sim.reconciliation.projection import project_observed_step_bundle
from mindie_agent.sim.reconciliation.ruler import compile_reconciliation_step
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.json_wire import encode_json
from mindie_agent.sim.schema.model import ModelSpec, RequestSpec, WorkloadSpec
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.parallel import AxisPartition, ParallelSpec, TensorShardingSpec
from mindie_agent.sim.schema.runtime_contracts import Case, Software
from mindie_agent.sim.schema.runtime_policies import RuntimeShardingOverrides
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    RuntimeEnv,
    SimulationSpec,
)
from mindie_agent.sim.spec import ParallelSpec as SpecParallelSpec
from mindie_agent.sim.spec import WorkloadSpec as SpecWorkloadSpec
from mindie_agent.sim.sweep.pd import (
    _certified_decode_blocks,
    _DecodeRegime,
    _DecodeTransition,
    _sum_decode_prefix,
)
from tests.profiler.test_wave5c2_dvfs_sk_bridge import _CLOCK, _HARDWARE, _estimate, _kernel
from tests.sim._support.hardware import hardware_case
from tests.sim.prediction.test_wave5c2_scoped_spec_commit import (
    _CHILD,
    _FOREST,
    _ROOT_A,
    _ROOT_B,
    _SCOPE,
)
from tests.sim.spec_oracle._fixtures import (
    _CERTIFIED_WORDS,
    _attempt,
    _Geometry,
    _handoff,
    assert_global_bound_contracts,
    assert_single_receipt_static,
    build_backend_case,
)
from tests.sim.spec_oracle._fixtures import region_inputs as region_inputs
from tests.sim.spec_oracle._fixtures import routing_receipts as routing_receipts
from tests.sim.spec_oracle._fixtures import two_die_handoff as two_die_handoff
from tests.sim.spec_oracle.oracles import (
    _pd_read_cut_ns,
    _unrolled_step_recurrence,
    oracle_affine_bit_legalization,
    oracle_anchored_alignment_entailment,
    oracle_canonical_wire_bijection,
    oracle_case_free_replay,
    oracle_causal_dvfs_and_waterfall,
    oracle_certificate_published_field,
    oracle_collective_work,
    oracle_conservation_phantom,
    oracle_disagg_resource_conservation,
    oracle_dvfs_causal_waterfall,
    oracle_fold_fixedpoint,
    oracle_force_eplb_and_spec_commit,
    oracle_fusion_equiv,
    oracle_global_scale_groups,
    oracle_khop_offload_conservation,
    oracle_l2_access_sequence,
    oracle_layer_obligation_ledger,
    oracle_ledger_port_bijection,
    oracle_observation_invariance,
    oracle_pd_decode_sum,
    oracle_pd_decode_sum_stateful,
    oracle_pd_resource,
    oracle_pointwise_gate,
    oracle_positive_lag_credit_cut,
    oracle_pure_bytes_replay,
    oracle_reduced_homomorphism,
    oracle_roofline_upper_supply,
    oracle_select_window,
    oracle_semantic_factorization,
    oracle_single_receipt_surface,
    oracle_sound_global_bound_and_surface,
    oracle_struct_feature_comp,
    oracle_superkernel_min,
    oracle_total_structural_eq,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_MANIFEST_PATH = Path(__file__).resolve().with_name("closure_manifest.json")


def _load_manifest() -> dict[str, Any]:
    return json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))


def _entry(inv_id: str) -> tuple[dict[str, Any], set[str]]:
    manifest = _load_manifest()
    active_closed = set(manifest.get("active_closed_waves", ()))
    for item in manifest["invariants"]:
        if item["inv_id"] == inv_id:
            return item, active_closed
    raise KeyError(f"missing invariant in manifest: {inv_id}")


def _check_witness(entry: dict, active_closed: set[str], observed: dict, oracle: dict) -> None:
    inv_id = entry["inv_id"]
    assert oracle == entry["expected_oracle_value"], f"{inv_id} registered oracle disagrees with computation"
    baseline = entry["baseline_prod_value"]
    assert baseline.keys() == oracle.keys(), f"{inv_id} incomparable fields"
    if entry["closes_in"] in active_closed or entry["baseline_status"] == "green":
        assert observed == oracle, f"{inv_id} due wave {entry['closes_in']} expected green={oracle}, got {observed}"
    else:
        assert observed in (baseline, oracle), f"{inv_id} unregistered drift: {observed}"


def _assert_ratchet(inv_id: str, observed_prod: dict, expected_oracle: dict) -> None:
    print("CLOSURE_WITNESS", json.dumps([inv_id, observed_prod, expected_oracle], allow_nan=False))
    entry, active_closed = _entry(inv_id)
    _check_witness(entry, active_closed, observed_prod, expected_oracle)


def test_inv_scale_span() -> None:
    assert oracle_global_scale_groups(3, 7, 4) == 2
    assert oracle_global_scale_groups(8, 12, 4) == 1
    assert oracle_global_scale_groups(5, 5, 4) == 0

    qfmt = QuantFormatSpec(
        "int8", 8, 8, scale_dtype=DTypeCode.FP8_E4M3, scale_elem_bits=8,
        group_shape=(1, 4), group_axis="k", scale_domain="global_pre_shard",
    )
    src_s = TensorShardingSpec("x", (1, 12), (AxisPartition(1, "tp", 4, per_rank_extents=(3, 4, 1, 4)),), (0, 1, 2, 3))
    dst_s = TensorShardingSpec("x", (1, 12), (AxisPartition(1, "tp", 4, per_rank_extents=(3, 4, 1, 4)),), (0, 3, 2, 1))
    act = derive_reshard(src_s, dst_s, elem_bytes=Slot.of(Fraction(1)), quant_format=Slot.of(qfmt))
    wire_1_to_3 = next(
        t.wire_bytes for step in act.steps for t in step.directed_transfers if t.src_rank == 1 and t.dst_rank == 3
    )
    _assert_ratchet("INV-SCALE-SPAN", {"wire_bytes_1_to_3": wire_1_to_3},
                    {"wire_bytes_1_to_3": 4 + oracle_global_scale_groups(3, 7, 4)})


def test_inv_pointwise_gate() -> None:
    pts = [(100.0, 100.0)] * 9 + [(107.0, 100.0)]
    ok, reason = oracle_pointwise_gate(6.0, pts)
    assert (ok, reason) == (False, "pointwise_violation")
    assert oracle_pointwise_gate(6.0, [(0.0, 0.0)]) == (True, "pass")

    res = grade_accuracy("tier2_in_domain_step_6pct", pts)
    try:
        zero_ape = list(effective_ape_pct(0.0, 0.0, Law5TolerancePolicy("B")))
    except ValueError as exc:
        assert exc.args == ("law5_duration_invalid",)
        zero_ape = []
    _assert_ratchet("INV-POINTWISE-GATE", {"passed": res.passed, "zero_ape_pct": zero_ape},
                    {"passed": ok, "zero_ape_pct": [0.0, 0.0]})


def test_inv_window_group() -> None:
    cnt, ev = oracle_select_window([("wA", True, 1), ("wB", True, 1), ("wA", True, 1)], "wA")
    assert (cnt, ev) == (2, "complete")
    assert oracle_select_window([("wA", True, 0)], "wA") == (1, "partial")

    hw_prof = ExpectedHardwareProfile("Ascend950DT_9582", "sha", 32, 64, 1650.0, 1650.0)
    plan = ExpectedStepPlan("rsha", "psha", "body", 0, hw_prof, ExpectedStepSummary(100.0), (), ())
    r_a1 = ObservedKernelRecord("k1", "Op", "AIV", 0, 10.0, step=ObservedTraceStep("wA", "decode", None, None, True))
    r_b1 = ObservedKernelRecord("k2", "Op", "AIV", 10, 10.0, step=ObservedTraceStep("wB", "decode", None, None, True))
    r_a2 = ObservedKernelRecord("k3", "Op", "AIV", 20, 10.0, step=ObservedTraceStep("wA", "decode", None, None, True))
    win, obs_ev = select_scoped_window(plan, (r_a1, r_b1, r_a2))
    _, empty_evidence = select_scoped_window(plan, (replace(r_a1, step=None, capture_window_id="wA"),))
    _assert_ratchet("INV-WINDOW-GROUP",
                    {"len": len(win), "names": [w.name for w in win], "evidence": obs_ev, "empty": empty_evidence},
                    {"len": cnt, "names": ["k1", "k3"], "evidence": ev,
                     "empty": oracle_select_window([("wA", True, 0)], "wA")[1]})


def test_inv_plan_identity() -> None:
    l0 = oracle_layer_obligation_ledger(((0, "input_layernorm.bias"), (0, "q_proj.weight"), (1, "q_proj.weight")))
    l1 = oracle_layer_obligation_ledger(((1, "input_layernorm.bias"), (0, "q_proj.weight"), (1, "q_proj.weight")))
    assert l0 != l1

    c0 = read_modelslim_description_mapping({
        "model.layers.0.input_layernorm.bias": "FLOAT",
        "model.layers.0.self_attn.q_proj.weight": "W8A8",
        "model.layers.1.self_attn.q_proj.weight": "W8A8",
    })
    c1 = read_modelslim_description_mapping({
        "model.layers.1.input_layernorm.bias": "FLOAT",
        "model.layers.0.self_attn.q_proj.weight": "W8A8",
        "model.layers.1.self_attn.q_proj.weight": "W8A8",
    })
    _assert_ratchet("INV-PLAN-IDENTITY", {"bias_layer0_eq_layer1": c0 == c1},
                    {"bias_layer0_eq_layer1": l0 == l1})


def test_inv_cert_published_field() -> None:
    resources = ResourceChoiceProgram(1, (10,), ())
    dag = EventDagSpec((3,), ())
    proof, _ = solve_farkas_dual(resources)
    published = {"valid_10": 10, "tampered_1000": 1000}
    observed = {label: check_bound_certificate(
        resources, dag, DualBoundCertificate(proof, (), 0, value),
    ) for label, value in published.items()}
    expected = {label: oracle_certificate_published_field(10, value) for label, value in published.items()}
    # Only a miss crosses the external DRAM bus on a second resident read.
    state = Slot.of(AdmissionMemoryView({0: 4096}))
    address = AddressRunPlan((AddressRun(0, 1, 1024, 1024),), sector_bytes=Slot.of(64))
    pattern = MemoryAccessPattern("warm", 0, 0, 0, "read", "mte2_aiv", 1024, address,
                                  reuse_key=Slot.of(ReuseKey(0, "warm", 0)))
    admit_memory_ledger(pattern, state, commit=True)
    ledger, resolved, _ = admit_memory_ledger(pattern, state, commit=True)
    assert ledger.l2_hit_bytes == 1024 and ledger.dram_miss_copy_bytes == 0
    record = directional_access_record_for(resolved, ledger)
    observed["warm_compulsory_hbm_bytes"] = record.dram_miss_bytes
    key = (0, "warm", 0, 1024, 0)
    expected["warm_compulsory_hbm_bytes"] = oracle_l2_access_sequence(64, [(key, 1024)], (key,))[1]
    _assert_ratchet("INV-CERT-PUBLISHED-FIELD", observed, expected)
    assert assert_global_bound_contracts() == 6


def _vector_fixture(hw, ports=()):
    abi = ResolvedAbiCapability("vec", "Add", True, Slot(), "aclnn", "caller", Slot())
    op = PhysicalKernelOp(
        (0, 0, 0, "op1"), ("swiglu",), "swiglu", abi, (), (), VectorNormKernelSpec(rows=1, width=512),
        0, Slot(), 0, "aclgraph_full", (), (), input_ports=ports,
        capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
    )
    return op, VECTOR_DESCRIPTOR.kernel.build_program(op, hw)


def test_inv_roofline_upper_supply() -> None:
    hw = resolve_hardware_env("Ascend950DT_9582")
    arch = hw.microarch.value
    rates = tuple(replace(row, rate_per_s=5530e9) if row.pipe.value == "fixpipe" else row
                  for row in arch.pipe_rate_entries)
    scopes = tuple(replace(row, scope="chip_total") if row.pipe.value == "fixpipe" else row
                   for row in arch.pipe_rate_scope_entries)
    spec_arch = replace(arch, pipe_rate_entries=rates, pipe_rate_scope_entries=scopes)
    overlay = CalibratedRateOverlay(hw.canonical_sku, "fixture", "spec", (("fixpipe", 50e9),))
    observed, expected = {}, {}
    for name, physical, gbps in (("spec_5530", spec_arch, 5530), ("sku_9582", arch, 6758.4)):
        assert physical.chip_pipe_rate("fixpipe") == gbps * 1e9
        env = replace(hw, microarch=Slot.of(physical), rate_overlay=Slot.of(overlay))
        op, leaf = _vector_fixture(env)
        work = ResourceWorkTerms(fixpipe_bytes=1000)
        leaf = replace(leaf, execution_kind="dag", stages=(LeafStageSpec("fixpipe", work),), tile_waves=(), total_work=work)
        receipt, _ = kernel_roofline(op, env, 0, 1.0, Slot.of(leaf))
        try:
            kernel_roofline(op, env, 0, 0.010, Slot.of(leaf))
            legal_accepted = True
        except ModelingError as exc:
            if not str(exc).startswith("law1_kernel_conservation_violated:"):
                raise
            legal_accepted = False
        observed[name] = {"fixpipe_floor_ps": round(receipt.l_star_us * 1e6), "legal_10ns_accepted": legal_accepted}
        expected[name] = oracle_roofline_upper_supply(1000, gbps, 10)
    _assert_ratchet("INV-ROOFLINE-UPPER-SUPPLY", observed, expected)


def test_inv_l2_identity() -> None:
    hw = resolve_hardware_env("Ascend950DT_9582")
    arch = replace(hw.microarch.value, l2_sector_bytes=64, hbm_burst_granule_bytes=64)
    hw = replace(hw, microarch=Slot.of(arch))

    def port(name, size, producer):
        return TensorPortContract(name, "ND", DTypeCode.INT8, (size,), (size,), size, size,
                                  producer_op_id=producer, producer_port_name="out")

    def read(name, size):
        access = DirectionalHbmAccess(0, "read", size, size, 0, size, 64, size, "mte2_aiv")
        return LeafStageSpec(name, ResourceWorkTerms(hbm_read_bytes=size), hbm_accesses=(access,))

    def bind(ports, stages, seeded, *, serial_wave=False):
        op, leaf = _vector_fixture(hw, ports)
        total = ResourceWorkTerms(hbm_read_bytes=sum(stage.work.hbm_read_bytes for stage in stages))
        # Each phase reads the next 64 B of the same address stream.
        waves = (TileWaveSpec(0, (0,), tuple(WavePhaseSpec(str(i), (stage,)) for i, stage in enumerate(stages))),) if serial_wave else ()
        leaf = replace(leaf, execution_kind="periodic_waves" if serial_wave else "dag",
                       stages=() if serial_wave else stages, tile_waves=waves, total_work=total)
        view = AdmissionMemoryView({0: 4096})
        users = Counter()
        for producer, size in seeded:
            backing = f"0:0:{producer}:out"
            cold = _residency_access(view, 0, backing, size, sector_bytes=64, pipe="mte2_aiv")
            warm = _residency_access(view, 0, backing, size, sector_bytes=64, pipe="mte2_aiv")
            assert (cold, warm) == ((0, size), (size, 0))
            users[0, backing] += 1
        bound = _bind_l2_reads(op, leaf, hw, Slot.of(view), users, {})
        service = dram_service(bound)
        return ([service.l2_hit_bytes, service.read_bytes],
                [access.hit_bytes for stage, _ in bound.stage_runs() for access in stage.hbm_accesses])

    p0, p1 = port("x", 1024, "p0"), port("y", 1024, "p1")
    serial = bind((port("x", 128, "p0"),), (read("x", 64), read("x", 64)), (("p0", 64),), serial_wave=True)
    observed = {
        "two_resident": bind((p0, p1), (read("x", 1024), read("y", 1024)), (("p0", 1024), ("p1", 1024)))[0],
        "unrelated_scratch": bind((p0,), (read("scratch", 1024),), (("p0", 1024),))[0],
        "serial_halves": serial[0], "serial_hit_by_stage": serial[1],
    }
    def key(alloc, start, size):
        return (0, alloc, start, start + size, 0)
    x, y, scratch = (key(name, 0, 1024) for name in ("p0", "p1", "scratch"))
    first, last = key("p0", 0, 64), key("p0", 64, 64)
    expected = {
        "two_resident": list(oracle_l2_access_sequence(64, [(x, 1024), (y, 1024)], (x, y))),
        "unrelated_scratch": list(oracle_l2_access_sequence(64, [(scratch, 1024)], (x,))),
        "serial_halves": list(oracle_l2_access_sequence(64, [(first, 64), (last, 64)], (first,))),
        "serial_hit_by_stage": [oracle_l2_access_sequence(64, [(span, 64)], (first,))[0] for span in (first, last)],
    }
    _assert_ratchet("INV-L2-IDENTITY", observed, expected)


_MODEL_STEP = StepRequest("decode", tokens=1, context=128, sequences=1, scope="model", admission_mode=_PROBE)


def _qwen_step_spec(*, layers: int = 1, tp: int = 2, pp: int = 1) -> SimulationSpec:
    return SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=max(1, tp * pp)),
        parallel=SpecParallelSpec(tp=tp, pp=pp),
        opt=OptimizationSpec(quant="bf16"),
        env=RuntimeEnv(stack="vllm-ascend"),
        expert=ExpertOverrides(layers=layers),
        admission_tier="structural_probe",
    )


def _qwen_spine_and_plan(*, layers: int = 1, tp: int = 2, pp: int = 1):
    step = resolve_step(
        resolve_scenario(_qwen_step_spec(layers=layers, tp=tp, pp=pp), enforce_production_admission=False),
        DecodeRequest(bs=1, ctx=_MODEL_STEP.context),
    )
    build_res = build_logical_graph(step)
    built_graph = build_res
    # Bind explicit 2-plane KV ports if the GQA builder has not yet attached them.
    nodes_by_rank = []
    for rank, nodes in build_res.nodes_by_rank:
        patched = []
        for node in nodes:
            if node.semantic_kind == "cache_store" and not node.ports.kv_ports:
                kv_heads = max(1, built_graph.deployment.contract.model.num_kv_heads // built_graph.deployment.runtime.parallel.tp)
                hdim = built_graph.deployment.contract.model.head_dim
                dt = node.logical_inputs[0].dtype
                kv_ports = (
                    KvPortGeometry(PortName("key"), kv_heads, hdim, dt),
                    KvPortGeometry(PortName("value"), kv_heads, hdim, dt),
                )
                node = replace(
                    node,
                    ports=replace(node.ports, kv_ports=kv_ports),
                    execution=replace(
                        node.execution,
                        attention=replace(node.execution.attention, kv_layout=Slot.of("ND")),
                    ),
                )
            patched.append(node)
        nodes_by_rank.append((rank, tuple(patched)))
    spine = spine_mod.CanonicalOriginSpine(
        built_graph.deployment, primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)), resource_fusion=False,
    )
    env = spine.resolve_environment(built_graph.request, scenario=built_graph.deployment.contract)
    req = built_graph.request
    raw_graph = LogicalModelGraph(
        model_id=built_graph.deployment.contract.model.name,
        checkpoint_quant=env.checkpoint_quant,
        parallel=_build_parallel_topology(built_graph.deployment, env),
        phase="decode",
        role="colocated",
        batch_size=1,
        prompt_tokens=req.tokens,
        context_tokens=req.context,
        speculative=SpeculativeContract("none", 0, 1.0),
        nodes_by_rank=tuple(nodes_by_rank),
        lowering_binding_sha256=canonical_sha256((
            req, env.quant_plan_digest, env.lowering_plan_digest, env.feature_plan,
        )),
    )
    src_boundary = StepBoundary(req.phase, req.tokens, req.context, 1, req.scope)
    src_ctx = ObligationDerivationContext.from_runtime(built_graph.deployment.runtime)
    ledger_req = replace(req, requests=(), requests_by_replica=tuple(sorted(dict(built_graph.request.requests_by_replica).items())))
    source_ledger = derive_source_ledger(
        built_graph.deployment.contract.model, env.checkpoint_quant, src_ctx, ledger_req, src_boundary,
    )
    bound_graph = bind_logical_boundary(raw_graph, built_graph.deployment.contract.model, src_ctx, ledger_req, src_boundary)
    verified = admit_logical_graph(bound_graph, source_ledger, materialized_boundary=True)
    plan = spine.compile_logical_program(
        verified, environment=env, request=req, request_views=dict(built_graph.request.requests_by_replica), resource_fusion=False,
    )
    return spine, plan


@pytest.fixture
def qwen_step():
    spine, plan = _qwen_spine_and_plan()
    assert plan.stack_id in {"vllm_ascend", "vllm-ascend"} and plan.hardware_env.canonical_sku == "Ascend950DT_9582"
    return spine, plan


def test_inv_fold_fixedpoint() -> None:
    assert [_unrolled_step_recurrence(k) for k in (1, 2, 3, 5)] == [11, 12, 13, 16]
    spine, full_plan = _qwen_spine_and_plan(layers=14, tp=1, pp=2)
    sampled_depths = []

    def measure(sample, service_times, repeat, structure):
        sampled_depths.append(sample.case.model.layers)
        return sample._measure_step_spans(_MODEL_STEP, service_times, repeat, structure)

    folded = spine._measure_periodic(measure)
    full_receipt = spine.evaluate(full_plan, _MODEL_STEP.scope)
    assert len({kernel.occurrence_key[-1] for kernel in full_receipt.kernels
                if kernel.family == "qkv_projection" or kernel.occurrence_key[-1].endswith(".qkv")}) == spine.case.model.layers
    full_ns = round(full_receipt.summary.step_span_us * 1000)
    if folded.present:
        assert spine._repeat.value.count >= 5 and sampled_depths
        span_ns = round(max(folded.value.values()) * 1_000_000)
    else:
        span_ns = round(max(spine._measure_independent(full_plan).value.values()) * 1_000_000)
    # The measured values and the returned projection contain only per-replica times.
    # No boundary state or isomorphism proof accompanies the three shorter bodies.
    observed = {
        "fold_minus_full_ns": span_ns - full_ns,
        "admitted_from_short_samples_alone": folded.present and max(sampled_depths) < spine.case.model.layers,
    }
    _assert_ratchet("INV-FOLD-FIXEDPOINT", observed, oracle_fold_fixedpoint(full_ns))


def test_inv_conservation_phantom(qwen_step) -> None:
    spine, plan = qwen_step
    rank, kernels = plan.kernels_by_rank[0]
    embedding = next(op for op in kernels if op.family == "embedding")
    cache = next(op for op in kernels if op.family == "cache_store")
    norm = next(op for op in kernels if op.family == "rmsnorm")
    producers = {op.occurrence_key[-1] for op in kernels} | {buf.buffer_id for buf in plan.persistent_buffers}
    gamma_shape = (norm.spec.width,)
    dangling = replace(norm.input_ports[0], port_name="phase5_phantom_input", producer_op_id="nonexistent_producer_op",
                       producer_port_name="weight", logical_shape=gamma_shape, physical_shape=gamma_shape)
    gamma = replace(norm.inputs[0], name="nonexistent_producer_op.weight", logical_shape=gamma_shape, physical_shape=gamma_shape)
    mutated = replace(norm, inputs=(*norm.inputs, gamma), input_ports=(*norm.input_ports, dangling))
    broken = replace(plan, kernels_by_rank=(
        (rank, tuple(mutated if op is norm else op for op in kernels)), *plan.kernels_by_rank[1:],
    ))
    try:
        broken.validate_executable_abis()
    except ModelingError as exc:
        assert dangling.producer_op_id in str(exc) or dangling.port_name in str(exc)
        validates = False
    else:
        validates = True
    try:
        evaluates = spine.evaluate(broken, _MODEL_STEP.scope).summary.step_span_us > 0
    except ModelingError as exc:
        assert dangling.producer_op_id in str(exc) or dangling.port_name in str(exc)
        evaluates = False
    observed = {
        "persistent_buffers_present": bool(plan.persistent_buffers),
        "embedding_inputs": len(embedding.input_ports),
        "cache_store_inputs": len(cache.input_ports),
        "rms_norm_has_gamma": any(port.port_name == "gamma" for port in norm.input_ports),
        "dangling_port_validates": validates,
        "dangling_port_evaluates": evaluates,
    }
    _assert_ratchet("INV-CONSERVATION-PHANTOM", observed, oracle_conservation_phantom(producers, dangling.producer_op_id))


def decode_plan_fixture(payload: bytes) -> PhysicalKernelPlan:
    """Read canonical bytes generated by a trusted plan fixture in these tests."""
    def decode(value):
        if isinstance(value, list):
            return list(map(decode, value))
        if not isinstance(value, dict):
            return value
        if "$type" in value:
            module, _, name = value["$type"].rpartition(".")
            assert module.startswith("mindie_agent.")
            cls = getattr(import_module(module), name)
            members = dict(value["fields"])
            decoded = {field.name: decode(members[field.name]) for field in fields(cls) if field.init}
            if cls in (SealedExecutionEnvelope, EvaluatedOriginReceipt):
                decoded["admission_mode"] = SimulationAdmissionMode(decoded["admission_mode"])
                decoded["provenance_tier"] = ProvenanceTier(decoded["provenance_tier"])
                assert isinstance(decoded["five_tuple_key"], Slot)
                assert isinstance(decoded["scope_sha256"], str)
                assert isinstance(decoded["ledger_sha256"], str)
            return cls(**decoded)
        if "$enum" in value:
            module, name, member = value["$enum"].rsplit(".", 2)
            assert module.startswith("mindie_agent.")
            return getattr(import_module(module), name)[member]
        if "$tuple" in value:
            return tuple(map(decode, value["$tuple"]))
        if "$frozenset" in value:
            return frozenset(map(decode, value["$frozenset"]))
        if "$map" in value:
            return {key: decode(member) for key, member in value["$map"]}
        if "$slot" in value:
            return Slot.of(decode(value["v"])) if value["$slot"] else Slot.empty()
        if "$metric" in value:
            return Metric(value["$metric"], (decode(value["v"]),) if "v" in value else ())
        if "$f64" in value:
            return struct.unpack(">d", bytes.fromhex(value["$f64"].removeprefix("0x")))[0]
        if "$fraction" in value:
            return Fraction(*value["$fraction"])
        raise AssertionError(f"unexpected canonical tag: {value.keys()}")

    plan = decode(json.loads(payload))
    assert isinstance(plan, PhysicalKernelPlan)
    return plan


def test_inv_pure_bytes_replay(qwen_step) -> None:
    spine, bound = qwen_step
    receipt = spine.evaluate(bound, _MODEL_STEP.scope)
    wire = encode_json(canonical_json_value(bound)).encode()
    declaration = decode_plan_fixture(wire)
    assert encode_json(canonical_json_value(declaration)).encode() == wire
    try:
        raw = spine.evaluate(declaration, _MODEL_STEP.scope)
    except ModelingError as exc:
        raw_replay = str(exc)
    else:
        raw_replay = "identical_receipt" if raw.receipt_sha256 == receipt.receipt_sha256 else "different_receipt"
    emptied = replace(bound, requests_by_replica=())
    empty_receipt = spine.evaluate(emptied, _MODEL_STEP.scope)
    request_ids = [view.request_id for _, views in bound.requests_by_replica for view in views]
    assert request_ids
    payload_changed = canonical_json_value(bound) != canonical_json_value(emptied)
    assert payload_changed == (bound.physical_plan_sha256 != emptied.physical_plan_sha256)
    observed = {
        "raw_replay": raw_replay,
        "request_removal_changes_plan_sha": bound.physical_plan_sha256 != emptied.physical_plan_sha256,
        "request_removal_changes_receipt_sha": receipt.receipt_sha256 != empty_receipt.receipt_sha256,
        "original_goodput_positive": receipt.summary.goodput_cluster_tps > 0,
        "empty_goodput_zero": empty_receipt.summary.goodput_cluster_tps == 0,
    }
    _assert_ratchet("INV-PURE-BYTES-REPLAY", observed, oracle_pure_bytes_replay(request_ids, ()))


def test_inv_single_receipt_surface(qwen_step) -> None:
    spine, plan = qwen_step
    step = _MODEL_STEP
    canonical = spine.evaluate(plan, step.scope)
    spine_ns = round(canonical.summary.step_span_us * 1000)
    assert spine_ns > 0
    try:
        public_step = agent_api.predict(spine.case, request=step)
    except ModelingError as exc:
        observed = {"sdk_outcome": f"ModelingError:{exc}", "sdk_minus_spine_ns": -1}
    else:
        sdk_ns = round(public_step.span_ms * 1_000_000)
        assert sdk_ns > 0
        observed = {"sdk_outcome": "ok", "sdk_minus_spine_ns": sdk_ns - spine_ns}
    _assert_ratchet("INV-SINGLE-RECEIPT-SURFACE", observed, oracle_single_receipt_surface(canonical.summary.step_span_us))
    assert_single_receipt_static()


def test_inv_obs_invariance() -> None:
    case = build_backend_case(
        "deepseek-v3.2", "Ascend910B4",
        tp=2, dcp=2, layers=1, quant="bf16", runtime_stack="vllm-ascend",
        admission_mode=_PROBE,
    )
    assert case.machine.arch_family == "A2" and case.runtime.parallel.cp == 2
    capture = ProfilerCapture("capture://decode", "sha", "model", 0, "aclgraph_full", (),
                              ObservedStepAccounting(10.0, 10.0, 10.0, 0.0, 0.0))

    def nominal_ops(rows):
        # Observe the real nominal graph at compiler admission. The A2 ABI rejects
        # candidate-sort and sparse-attention tuples downstream of this boundary.
        variant = replace(capture, kernels=rows)
        shared = project_observed_step_bundle(variant)
        assert isinstance(shared, ObservedStepBundle) and shared.kernels == rows
        try:
            plan, receipt, _ = compile_reconciliation_step(case, _MODEL_STEP, variant)
        except UnmodeledCapabilityError as exc:
            assert exc.code in {"executable_abi_unavailable", "caller_abi_unavailable"}
            compiler_codes = {
                spine_mod.CanonicalOriginSpine.compile_physical_plan.__code__,
                spine_mod.CanonicalOriginSpine.compile_logical_program.__code__,
            }
            graph, = (frame.f_locals["program"].graph for frame, _ in walk_tb(exc.__traceback__)
                      if frame.f_code in compiler_codes)
            abi_outcome = ("rejected", exc.code, exc.message)
        else:
            compiled = admit_and_compile_step(
                resolve_step(
                    resolve_scenario(_qwen_step_spec(layers=1, tp=2, pp=1), enforce_production_admission=False),
                    DecodeRequest(bs=1, ctx=_MODEL_STEP.context),
                ),
                evaluate=False,
            )
            graph = compiled.verified_program.graph
            abi_outcome = ("evaluated", plan.physical_plan_sha256, receipt.receipt_sha256)
        # LogicalOpNode equality covers tensor shapes, dtypes, I/O, data/control
        # dependency endpoints, semantic kind and attributes for every rank.
        return [(rank, node) for rank, nodes in graph.nodes_by_rank for node in nodes], abi_outcome

    index = ObservedKernelRecord("aclnnIndexSelect", "IndexSelect", "AIV", 0, 10.0)
    empty_ops, empty_abi = nominal_ops(())
    index_ops, index_abi = nominal_ops((index,))
    remap_ops, remap_abi = nominal_ops((replace(index, name="_remap_sort"),))
    observed = {
        "index_select_op_delta": len(index_ops) - len(empty_ops),
        "remap_op_delta": len(remap_ops) - len(empty_ops),
        "index_select_changes_ops": index_ops != empty_ops,
        "remap_changes_ops": remap_ops != empty_ops,
        "index_select_changes_abi_outcome": index_abi != empty_abi,
        "remap_changes_abi_outcome": remap_abi != empty_abi,
    }
    _assert_ratchet("INV-OBS-INVARIANCE", observed, oracle_observation_invariance(len(empty_ops)))


def test_inv_comm_algebra() -> None:
    hw = resolve_hardware_env("Ascend950DT_9582")
    tier = hw.fabric.value.tier("d2d_intra_node").value

    def collective(kind, count, matrix=()):
        group = HcclCommGroup(f"tp:{count}", tuple(range(count)), "HCCS", fabric_tier="d2d_intra_node",
                              link_semantics=tier.semantics, effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(count))
        abi = ResolvedAbiCapability(kind, {"allreduce": "HcclAllReduce", "alltoall": "HcclAlltoAll"}[kind],
                                    True, Slot(), "hccl", "caller", Slot(), hccl_expansion_mode=Slot.of("CCU_SCHED"))
        src = PhysicalTensorLayout("src", (32,), (32,), "ND", DTypeCode.BF16, 64, 64, 0)
        dst = replace(src, name="dst")
        op = PhysicalKernelOp(
            (0, 0, 0, kind), (kind,), kind, abi, (src,), (dst,),
            CollectiveKernelSpec(
                collective=kind, payload_bytes=64, dtype=DTypeCode.BF16, payload_matrix_bytes=matrix,
            ),
            0, Slot.of(group), 0, "aclgraph_full", (), (),
            capture_eligibility=Slot.of(CaptureEligibility(True, "aclgraph_full", "device_kernel")),
        )
        return CollectiveLeaf().build_program(op, hw)

    ar = collective("allreduce", 2, ((0, 64), (64, 0)))
    # The CCU performs the reduction, so the independent logical count
    # comes from delivered elements and must not allocate vector service.
    assert ar.total_work.total_aiv_ops == 0
    reduced = sum(n * item.amount for stage, n in ar.stage_runs() for item in stage.deliveries
                  if item.counter_id == "hccl_reduce_elements")
    observed = {"ar_reduction_ops": reduced}
    expected = {"ar_reduction_ops": oracle_collective_work("allreduce", 2, 64, False)["reduction_ops"]}
    for count in (1, 2):
        work = collective("alltoall", count).total_work
        observed[f"alltoall_{count}"] = {"wire_bytes": work.hccl_bytes, "read_bytes": work.hbm_read_bytes,
                                          "write_bytes": work.hbm_write_bytes}
        expected[f"alltoall_{count}"] = oracle_collective_work("alltoall", count, 64, False)
    _assert_ratchet("INV-COMM-ALGEBRA", observed, expected)


def _pd_case(*, tp=1, dp=1):
    raw = hardware_case()
    raw["machine"]["num_devices"] = tp * dp
    raw["machine"]["device"]["rates"]["memory"] = 1e9  # 1 B/ns per physical die
    machine = parse_hardware(raw["machine"])
    model = ModelSpec(
        name="geometry", layers=1, hidden_size=8 * tp, num_heads=tp,
        num_kv_heads=1, head_dim=8, intermediate_size=16, vocab_size=16,
    )
    workload = WorkloadSpec((RequestSpec("r", 0.0, 1, 1),))
    runtime = Software(parallel=ParallelSpec(tp=tp, dp=dp))
    return normalize_case(Case(machine=machine, model=model, workload=workload, runtime=runtime))


def _qwen_pd_case(dp=1):
    return build_backend_case(
        "qwen3-8b", "Ascend950DT_9582",
        tp=1, dp=dp, num_devices=dp, layers=1, prompt_tokens=4095, output_tokens=35,
        admission_mode=_PROBE,
    )


def _full_decode_origin(case, view):
    par = case.runtime.parallel
    spec = SimulationSpec(
        model=case.model.name,
        hardware=HardwareTarget(sku=case.machine.sku or case.machine.name, num_devices=max(1, len(case.machine.dies))),
        parallel=SpecParallelSpec(tp=par.tp, dp=par.dp, ep=par.ep, pp=par.pp),
        workload=SpecWorkloadSpec(
            prompt_tokens=max(1, view.context),
            output_tokens=max(1, case.workload.requests[0].output_tokens) if case.workload.requests else 1,
            concurrency=1,
        ),
        expert=ExpertOverrides(layers=case.model.layers),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    resolved = resolve_step(scenario, DecodeRequest(bs=1, ctx=max(1, view.context), request_views=(view,)))
    compiled = compile_logical_step(resolved, iteration_plans={0: IterationPlan((view,))})
    built_graph = compiled.build_result
    spine = spine_mod.CanonicalOriginSpine(built_graph.deployment, primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)))
    return spine.evaluate(compiled.physical_plan, "model")


def test_inv_pd_resource() -> None:
    # TP peers share a stage label while each owns physical HBM.
    case = _pd_case(tp=2)
    context = spine_mod.CanonicalOriginSpine.replay_context(case)
    pools = {
        name: DeclaredGraphReplay(case, context.cost, bindings=context.bindings, namespace=name + ":")
        for name in ("prefill", "decode")
    }
    rank_locations = {name: {i: (0, 0, i) for i in (0, 1)} for name in pools}

    # DP replicas use independent dies. Release both origins at the same engine time.
    isolated_case = _qwen_pd_case(dp=2)
    views = tuple(RequestView(f"r{i}", 1, 4095, True, "decode") for i in range(2))
    origins = tuple(_full_decode_origin(isolated_case, view) for view in views)
    read_bytes = [sum(k.hbm_read_bytes for k in origin.kernels) for origin in origins]
    assert read_bytes[0] == read_bytes[1] > 0
    # Each receipt prices one replica's physical DRAM service. The shared-die
    # lower bound is their summed read volume at the die-wide physical peak.
    physical_gbps = origins[0].hardware_env.hbm_peak_gbps
    assert physical_gbps == origins[0].hardware_env.microarch.value.hbm_read_gbps
    isolated_context = spine_mod.CanonicalOriginSpine.replay_context(isolated_case)
    observed, expected = {}, {}
    for name, ranks in (("shared", (0, 0)), ("disjoint", (0, 1))):
        amounts = (100, 100)
        handoff = PDHandoff("r", tuple(PDTransfer(rank, rank, amount) for rank, amount in zip(ranks, amounts, strict=True)),
                            receive_capacity_bytes=tuple((rank, ranks.count(rank) * 100) for rank in sorted(set(ranks))),
                            receive_buffer_ids=tuple((rank, f"recv{rank}") for rank in sorted(set(ranks))),
                            demand=HandoffDemand("r", (), sum(amounts), 0, 0, 1, receive_storage="alias_final"))
        flow, _, _ = pd_serving._handoff_memory_work(handoff, "r", pools, rank_locations)
        source = [{key: value for key, value in row.items() if key.startswith("prefill:")} for row in flow]
        destination = [{key: value for key, value in row.items() if key.startswith("decode:")} for row in flow]
        runner = DeclaredGraphReplay(
            isolated_case, isolated_context.cost, bindings=isolated_context.bindings, include_submission=False
        )
        completion = []
        for i, rank in enumerate(ranks):
            view = views[i]
            plan = IterationPlan((view,), iteration=i)
            step = runner.submit_isolated_step(plan, view, origins[i], replica=rank)
            completion.append(step.device_complete)
        runner.engine.advance(until=tuple(completion), first=False)
        assert all(event.done for event in completion)
        span_ns = round(max(event.time for event in completion) * 1e6)
        expected[name] = oracle_pd_resource(ranks, amounts)
        hbm_cut_ns = _pd_read_cut_ns(ranks, read_bytes, physical_gbps)
        observed[name] = {"read_cut_shortfall_ns": max(0, hbm_cut_ns - span_ns),
                          "source_resource_count": len(set().union(*source)), "destination_resource_count": len(set().union(*destination)),
                          "flow_source_bytes": [sum(row.values()) for row in source],
                          "flow_destination_bytes": [sum(row.values()) for row in destination]}
    _assert_ratchet("INV-PD-RESOURCE", observed, expected)


def test_inv_pd_decode_sum() -> None:
    case = _qwen_pd_case()
    request = case.workload.requests[0]
    assert request.output_tokens == 35
    contexts = range(request.prompt_tokens, request.prompt_tokens + request.output_tokens - 1)
    views = [RequestView(request.request_id, 1, context, True, "decode") for context in contexts]
    full_spans = [_full_decode_origin(case, view).summary.step_span_ns for view in views]
    assert len(set(full_spans)) > 1
    regime = _DecodeRegime(0, 0, 0, 0, 0, 0, 0)

    def step(state: int, context: int) -> _DecodeTransition[int]:
        assert state == context
        span = full_spans[context - request.prompt_tokens]
        return _DecodeTransition(state + 1, regime, (), Fraction(span))

    blocks = tuple(_certified_decode_blocks(request.prompt_tokens, request.prompt_tokens, request.output_tokens, step))
    end_context, _, elapsed = _sum_decode_prefix(request.prompt_tokens, blocks, len(full_spans))
    assert end_context == contexts.stop
    # Profiles and scheduling may change the timings. Every prefix must
    # still equal the literal sum at its own contexts, without truncation.
    errors = []
    for count in range(len(full_spans) + 1):
        final, _, prefix = _sum_decode_prefix(request.prompt_tokens, blocks, count)
        assert final == request.prompt_tokens + count
        errors.append(abs(prefix - oracle_pd_decode_sum(full_spans[:count])))
    assert max(errors) == 0
    assert elapsed.denominator == 1
    _assert_ratchet("INV-PD-DECODE-SUM", {"final_sum_error_ns": abs(int(elapsed) - oracle_pd_decode_sum(full_spans))},
                    {"final_sum_error_ns": 0})


def test_inv_causal_dvfs_waterfall() -> None:
    end_ns, independent, bucket = oracle_causal_dvfs_and_waterfall(
        [(False, 10.0), (True, 10.0)], [(0.0, 10.0, 0.5), (10.0, 100.0, 1.0)],
        (12.0, 2.0), matched=False, is_comm=True,
    )
    est = DvfsEstimate("timestamped", 1000.0, 1000.0, (ClockIntervalSample(0, 500.0), ClockIntervalSample(10, 1000.0)), "pmu")
    dvfs_t = integrate_clock_work_ratio(est, 0, 20.0, clock_sensitive_ratio=0.5, reference_mhz=1000.0)
    diff_row = Layer1OpDiff(
        (0, 0, 0, "k1"), "comm", "hccl", "HcclAllReduce", "hcom_allReduce", "HCCL",
        "extra_in_silicon", "HCCL", "HCCL", obs_duration_ns=20000, communication=True,
    )
    # Independent HBM B on a second die, no edge from A, under a sustained half clock.
    a = ExpectedKernelSpec((0, 0, 0, "a"), "Compute", "compute", "AIV", 0, .010, .010, 0, 10, 10,
                           1, 0, "aiv", clock_sensitive_ratio=1)
    b = ExpectedKernelSpec((0, 0, 1, "b"), "Copy", "copy", "AIV", .012, .002, .002, 12, 14, 2,
                           0, 1, "hbm", clock_sensitive_ratio=0)
    plan = ExpectedStepPlan("rsha", "psha", "body", 0, ExpectedHardwareProfile("sku", "sha", 1, 1, 1000, 1000),
                            ExpectedStepSummary(.014, step_span_ns=14, exposed_vector_us=.010, exposed_hbm_us=.002, idle_or_wait_ns=2),
                            (a, b), ())
    half = replace(est, intervals=(ClockIntervalSample(0, 500.0),))
    retimed = apply_piecewise_dvfs(plan, half)
    rows = {k.occurrence_key: k.interval_ns for k in retimed.kernels}
    assert rows[a.occurrence_key] == (0, 20)
    _assert_ratchet("INV-CAUSAL-DVFS-WATERFALL", {
        "dvfs_ns": dvfs_t, "independent_interval_ns": list(rows[b.occurrence_key]), "extra_hccl_bucket": _delta_group(diff_row),
    }, {"dvfs_ns": end_ns, "independent_interval_ns": list(independent), "extra_hccl_bucket": bucket})


def test_inv_superkernel_feasibility() -> None:
    assert oracle_superkernel_min(100, 60, legal=True) == 60
    assert oracle_superkernel_min(100, 60, legal=False) == 100

    name = "MixSuperKernel_op"
    evidence = SuperKernelAdmissionEvidence("region", name, "compiler-v1", "a" * 64, ())
    sk_row = ObservedKernelRecord(name, "SuperKernel", "MIX", 0, 1.0, superkernel_admission=evidence)
    sk_acc = ObservedStepAccounting(1.0, 1.0, 1.0, 0.0, 0.0)
    sk_bundle = ObservedStepBundle("uri", "sha", "body", 0, "aclgraph_full", (sk_row,), sk_acc)
    kernel = ExpectedKernelSpec((0, 0, 0, "sk"), name, "super_kernel", "MIX", 0, .060, .060, 0, 60, 60,
                                0, 0, "aic", superkernel_admission=evidence)
    plan = ExpectedStepPlan("rsha", "psha", "body", 0, ExpectedHardwareProfile("sku", "sha", 1, 1, 1000, 1000),
                            ExpectedStepSummary(.060, step_span_ns=60), (kernel,), ())
    with pytest.raises(ReconciliationCapabilityGap, match="no matching physical region"):
        _guard_superkernel((sk_bundle,), replace(plan, kernels=()))
    try:
        _guard_superkernel((sk_bundle,), plan)
        sk_res = "admitted"
    except ReconciliationCapabilityGap as exc:
        sk_res = f"{type(exc).__name__}:{exc.code}"
    _assert_ratchet("INV-SUPERKERNEL-FEASIBILITY", {"superkernel_outcome": sk_res},
                    {"superkernel_outcome": "admitted" if oracle_superkernel_min(100, 60, legal=True) == 60
                     else "excluded"})


def test_closure_ratchet_rejects_expired_red_wave() -> None:
    entry, _ = _entry("INV-SCALE-SPAN")
    with pytest.raises(AssertionError, match="expected green"):
        _check_witness(entry, {entry["closes_in"]}, {"wire_bytes_1_to_3": 5}, {"wire_bytes_1_to_3": 6})


def test_inv_semantic_factorization() -> None:
    shape = (8, 8)
    tensor = TensorSpec("x", shape, DTypeCode.BF16, 128)
    capture_a = OpaqueProvenance.from_diagnostic("source_note", "capture-a")
    capture_b = OpaqueProvenance.from_diagnostic("source_note", "capture-b")
    linear = LogicalOpNode(
        "linear", "matrix", 0, "decode", (tensor,), (tensor,), (), (), "matrix",
        semantics=Slot.of(LinearSemantics(transpose_b=True)), provenance=capture_a,
    )
    same = replace(linear, provenance=capture_b)
    flipped = replace(linear, semantics=Slot.of(LinearSemantics(transpose_b=False)))
    norm_semantics = NormPointwiseSemantics(
        op_kind="rmsnorm", eps=Slot.of(1e-6), gamma_offset=0.0, has_weight=True, has_norm_bias=False,
        residual_order="none", gated_norm_order="none", variance_reduction=Slot(),
        activation=ActivationScalarSpec("none"), cast_spec=Slot(),
    )
    norm = replace(linear, op_id="norm", semantic_kind="rmsnorm", quant_role="rmsnorm", semantics=Slot.of(norm_semantics))
    shifted = replace(norm, semantics=Slot.of(replace(norm_semantics, gamma_offset=1.0)))
    projections = tuple(op.semantic_projection() for op in (linear, same, flipped, norm, shifted))
    digests = tuple(map(canonical_sha256, projections))
    assert linear.provenance != same.provenance
    assert all("provenance" not in projection for projection in projections)
    assert not hasattr(linear, "metadata")
    assert not hasattr(LogicalOpNode, "attrs")
    observed = {
        "same_semantics_same_digest": digests[0] == digests[1],
        "transpose_flip_changes_digest": digests[0] != digests[2],
        "gamma_offset_flip_changes_digest": digests[3] != digests[4],
        "metadata_bypass_count": sum(
            key in projection for projection in projections for key in ("metadata", "transpose_b", "gamma_offset")
        ),
    }
    _assert_ratchet("INV-SEMANTIC-FACTORIZATION", observed, oracle_semantic_factorization(True, False, 0.0, 1.0))


def test_inv_positive_lag_credit_cut() -> None:
    unit = PositiveLagWindowSpec("writer", 1, 1, (LagReaderEdge("reader", 1),))
    assert validate_positive_lag_window(unit).reader_bindings[0].credit_return_lag == 0
    with pytest.raises(ModelingError, match="positive_lag_credit_overwrite_violation") as naive:
        validate_positive_lag_window(unit, override_credit_lag=Slot.of(unit.ring_slots))

    lags = (1, 3)
    short = PositiveLagWindowSpec("writer", 3, 1, (LagReaderEdge("fast", 1), LagReaderEdge("slow", 3)),
                                  TerminalLagMode.LIVE_OUT_CARRY)
    audit = validate_positive_lag_window(short)
    carry = audit.carry_out.value
    continuation = replace(short, initial_slot_phase=carry.next_slot_phase)
    with pytest.raises(ModelingError, match="positive_lag_carry_out_clamped_live_seed") as clamped:
        validate_positive_lag_window(short, clamp_carry_out_to_zero=True)
    observed = {
        "max_lag": audit.max_lag,
        "capacity_ok": audit.zero_overwrite_verified,
        "credit_lags": [binding.credit_return_lag for binding in audit.reader_bindings],
        "entry_seed_counts": [len(binding.entry_seed_versions) for binding in audit.reader_bindings],
        "live_carry_offsets": [entry.relative_offset for entry in carry.live_entries],
        "next_slot_phase": carry.next_slot_phase,
        "two_window_splice_exact": verify_two_window_splice(short, continuation),
        "naive_lag_b_rejected": naive.type is ModelingError,
        "clamped_carry_rejected": clamped.type is ModelingError,
    }
    _assert_ratchet("INV-POSITIVE-LAG-CREDIT-CUT", observed,
                    oracle_positive_lag_credit_cut(short.ring_slots, short.window_steps, lags))


def _with_kernel(plan, rank, original, replacement):
    return replace(plan, kernels_by_rank=tuple(
        (r, tuple(replacement if kernel is original else kernel for kernel in kernels) if r == rank else kernels)
        for r, kernels in plan.kernels_by_rank
    ))


def _rejects_modeling_input(operation):
    try:
        operation()
    except ModelingError:
        return True
    return False


def test_inv_ledger_port_bijection(qwen_step) -> None:
    _, plan = qwen_step
    rank, kernels = plan.kernels_by_rank[0]
    cache = next(op for op in kernels if op.family == "cache_store")
    key, value = (next(port for port in cache.input_ports if port.port_name == name)
                  for name in ("key_cache", "value_cache"))
    assert key.dtype == value.dtype and key.producer_op_id != value.producer_op_id
    sources = {key.port_name: value, value.port_name: key}
    swapped = replace(cache, input_ports=tuple(
        replace(port, producer_op_id=other.producer_op_id, producer_port_name=other.producer_port_name)
        if (other := sources.get(port.port_name)) is not None else port for port in cache.input_ports
    ))
    first, *rest = cache.input_ports
    phantom = replace(cache, input_ports=(replace(first, producer_port_name="nonexistent_output"), *rest))
    dead = replace(cache, occurrence_key=(*cache.occurrence_key[:-1], "unused_cache_store"))
    with_dead = replace(plan, kernels_by_rank=((rank, (*kernels, dead)), *plan.kernels_by_rank[1:]))
    observed = {
        "valid_plan_admitted": not _rejects_modeling_input(plan.validate_executable_abis),
        "phantom_port_rejected": _rejects_modeling_input(
            _with_kernel(plan, rank, cache, phantom).validate_executable_abis),
        "kv_port_swap_rejected": _rejects_modeling_input(
            _with_kernel(plan, rank, cache, swapped).validate_executable_abis),
        "dead_node_rejected": _rejects_modeling_input(with_dead.validate_executable_abis),
    }
    _assert_ratchet("INV-LEDGER-PORT-BIJECTION", observed, oracle_ledger_port_bijection(True, False, False))


def test_inv_affine_bit_legalization() -> None:
    extent, stride, elem, base, start, end, alignment = 2, 32, 16, 0, 0, 64, 16
    index = BitAffineIndexMap((extent,), base, (stride,), elem)
    from mindie_agent.sim.ir.op_contracts import OpPortContract
    from mindie_agent.sim.ir.op_domain_contracts import TensorLayoutDeclaration

    shape = (extent,)
    view_tensor = TensorSpec("x", shape, DTypeCode.BF16, extent * 2)
    view = LogicalOpNode(
        "strided_view", "slice_view", 0, "decode", (view_tensor,), (view_tensor,), (), (), "slice_view",
        ports=OpPortContract(source_layout=Slot.of(TensorLayoutDeclaration(
            Slot.of(shape), (stride // elem,), Slot.of((end // elem,)),
        ))),
    )
    zero_kernel = is_zero_kernel_view(view)
    layout = BitAffineLayout("buffer", end, alignment, base, shape, (stride,), elem, DTypeCode.BF16)
    auth = AuthorizedBitRegion("producer", "output", 0, start, end)
    consumer = ConsumerPortContract("consumer", "x", DTypeCode.BF16, alignment)
    observed = {
        "is_dense": zero_kernel and is_dense_bit_affine_map(index),
        "requires_slice": not zero_kernel and isinstance(legalize_affine_edge(layout, auth, consumer),
                                                        MaterializeGlueOpWitness),
        "span_contained": check_authorized_bit_region(layout, auth),
        "aligned": check_alignment_bits(layout, alignment),
    }
    assert is_dense_bit_affine_map(index) == zero_kernel
    _assert_ratchet("INV-AFFINE-BIT-LEGALIZATION", observed,
                    oracle_affine_bit_legalization(extent, stride, elem, base, start, end, alignment))

    assert oracle_affine_bit_legalization(2, 24, 16, 0, 0, 64, 16)["aligned"] is False
    unaligned = BitAffineLayout("buffer", 64, 16, 0, (2,), (24,), 16, DTypeCode.BF16)
    assert check_alignment_bits(unaligned, 16) is False
    empty = BitAffineLayout("buffer", 0, 16, 0, (0, 2), (8, 0), 16, DTypeCode.BF16)
    assert check_write_injective(empty) is True
    assert check_alignment_bits(empty, 16) is True
    assert check_alignment_bits(replace(empty, offset_bits=8), 16) is False

    compact = replace(layout, alloc_bits=4096, shape=(1, 128), strides_bits=(4096, 16))
    compact_auth = replace(auth, end_bits=4096)
    assert is_dense_bits(compact.shape, compact.strides_bits, compact.elem_bits)
    assert isinstance(legalize_affine_edge(compact, compact_auth, consumer), AliasZeroCopyWitness)

    headed = replace(layout, alloc_bits=16384, shape=(1, 8, 64), strides_bits=(16384, 2048, 16))
    headed_auth = replace(auth, end_bits=16384)
    assert not is_dense_bits(headed.shape, headed.strides_bits, headed.elem_bits)
    verdict = legalize_affine_edge(headed, headed_auth, consumer)
    assert isinstance(verdict, MaterializeGlueOpWitness) and verdict.kind == "Slice"
    assert legalize_affine_edge(headed, replace(headed_auth, end_bits=2048), consumer) == ExplicitCapabilityGap(
        "out_of_authorized_bit_region",
    )

    int4 = replace(layout, offset_bits=4, strides_bits=(4,), elem_bits=4, dtype=DTypeCode.INT4)
    verdict = legalize_affine_edge(int4, auth, replace(consumer, required_dtype=DTypeCode.INT4, required_align_bits=8))
    assert isinstance(verdict, MaterializeGlueOpWitness) and verdict.kind == "ContiguousTensorMove"
    assert legalize_affine_edge(replace(layout, strides_bits=(0,)), auth, replace(consumer, writable=True)) == (
        ExplicitCapabilityGap("non_injective_write_broadcast")
    )


def test_inv_anchored_alignment_entailment() -> None:
    predicted = ExpectedKernelSpec((0, 0, 0, "norm"), "aclnnRmsNorm", "rmsnorm", "AIV", 0, .01, .01,
                                   0, 10, 10, 0, 0, "aiv")
    plan = ExpectedStepPlan("rsha", "psha", "body", 0, ExpectedHardwareProfile("sku", "sha", 1, 1, 1000, 1000),
                            ExpectedStepSummary(.02, step_span_ns=20), (predicted,), ())
    first = ObservedKernelRecord("aclnnRmsNorm", "RmsNorm", "AIV", 0, .01, duration_ns=10)
    second = replace(first, start_ns=10, duration_us=.011, duration_ns=11)
    capture = ObservedStepBundle("capture://ambiguous", "sha", "body", 0, "eager", (first, second),
                                 ObservedStepAccounting(.021, .021, .021, 0.0, 0.0),
                                 step_selection=ObservedStepSelection("selected", row_indices=(0, 1)))

    def classify(expected: ExpectedStepPlan, observed_capture: ObservedStepBundle) -> dict[str, object]:
        report = reconcile_four_layer(expected, observed_capture, scope="body", include_scorecard_3d=False)
        return {
            "inconsistent": report.alignment_inconsistent,
            "anchor_certified": any(row.occurrence_key == predicted.occurrence_key
                                    and row.alignment_certification == "anchor_certified"
                                    for row in report.layer1_ops),
        }

    observed = classify(plan, capture)
    _assert_ratchet("INV-ANCHORED-ALIGNMENT-ENTAILMENT", observed,
                    oracle_anchored_alignment_entailment((((0, 0),), ((0, 1),)), (0, 0)))

    anchored = replace(predicted, capture_window_id="generation", stream_id=0, task_id=7, correlation_id="call-7")
    anchored_plan = replace(plan, kernels=(anchored,))
    anchored_first = replace(first, capture_window_id="generation", stream_id=0, task_id=7, correlation_id="call-7")
    assert classify(anchored_plan, replace(capture, kernels=(anchored_first, second))) == (
        oracle_anchored_alignment_entailment((((0, 0),),), (0, 0))
    )

    contradictory = replace(
        capture, kernels=(replace(anchored_first, correlation_id=""), replace(second, correlation_id="call-7")),
    )
    assert classify(anchored_plan, contradictory) == oracle_anchored_alignment_entailment((), (0, 0))


def test_inv_case_free_replay(qwen_step) -> None:
    spine, plan = qwen_step
    sealed_sha = plan.physical_plan_sha256
    baseline = spine.evaluate(plan, _MODEL_STEP.scope)
    runtime = replace(spine.case.runtime, gpu_memory_utilization=0.5)
    ambient = spine_mod.CanonicalOriginSpine(replace(spine.case, runtime=runtime))
    replay = ambient.evaluate(plan, _MODEL_STEP.scope)
    standalone = spine_mod.evaluate_physical_plan(plan)
    assert standalone.receipt_sha256 == baseline.receipt_sha256
    assert sealed_sha == plan.physical_plan_sha256 == baseline.physical_plan_sha256
    _assert_ratchet("INV-CASE-FREE-REPLAY", {
        "ambient_case_mutation_changes_receipt": baseline.receipt_sha256 != replay.receipt_sha256,
        "ambient_case_mutation_changes_plan_sha": sealed_sha != replay.physical_plan_sha256,
    }, oracle_case_free_replay())


def test_inv_canonical_wire_bijection(qwen_step) -> None:
    _, plan = qwen_step
    rank, kernels = plan.kernels_by_rank[0]
    collective = next(op for op in kernels if op.family == "allreduce")
    route = PhysicalRouteKey(0, 1, "roce", "rail0")
    port = FabricPortKey("nic_port", 0, "rail0", "tx")
    transfer = DirectedWireTransfer(route, port, 64)
    spec = AicpuCommKernelSpec(comm_domain="TP", group_ranks=(0, 1), transfers=(transfer,))
    first = _with_kernel(plan, rank, collective, replace(collective, spec=spec))
    larger = replace(spec, transfers=(replace(transfer, byte_count=128),))
    second = _with_kernel(plan, rank, collective, replace(collective, spec=larger))
    observed = {
        "wire_version": CANONICAL_WIRE_VERSION,
        "empty_slot_ne_nested_slot": canonical_sha256(Slot()) != canonical_sha256(Slot.of(Slot())),
        "neg_zero_eq_pos_zero": canonical_sha256(-0.0) == canonical_sha256(0.0),
        "int_ne_float": canonical_sha256(1) != canonical_sha256(1.0),
        "bool_ne_int": canonical_sha256(True) != canonical_sha256(1),
        "tuple_ne_list": canonical_sha256((1,)) != canonical_sha256([1]),
        "aicpu_transfers_mutation_changes_plan_sha": first.physical_plan_sha256 != second.physical_plan_sha256,
    }
    _assert_ratchet("INV-CANONICAL-WIRE-BIJECTION", observed, oracle_canonical_wire_bijection())


def test_inv_total_structural_eq() -> None:
    sim_dir = Path(sim.__file__).resolve().parent
    comparisons_omitted = 0
    for path in sorted(sim_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        comparisons_omitted += sum(
            keyword.arg == "compare" and isinstance(keyword.value, ast.Constant) and keyword.value.value is False
            for node in ast.walk(tree) if isinstance(node, ast.Call)
            and ((isinstance(node.func, ast.Name) and node.func.id == "field")
                 or (isinstance(node.func, ast.Attribute) and ast.unparse(node.func) == "dataclasses.field"))
            for keyword in node.keywords
        )
    overlap = SectorCoverage(intervals=((0, 64), (32, 96)))
    merged = SectorCoverage(intervals=((0, 96),))
    assert overlap == merged
    _assert_ratchet("INV-TOTAL-STRUCTURAL-EQ", {
        "sim_compare_false_count": comparisons_omitted,
        "equal_sector_coverage_equal_bytes": overlap.measure_bytes() == merged.measure_bytes() == 96,
    }, oracle_total_structural_eq())


def _assert_surface_rejects_tampering(spine, plan, request):
    faster = spine.evaluate(plan, request.scope)
    kernel = plan.kernels_by_rank[0][1][0]
    program = spine.lower_kernel(kernel, plan.hardware_env).source
    delayed = replace(program, floor=replace(program.floor, minimum_ms=2 * faster.summary.step_span_us / 1000))
    slow_plan = replace(plan, sealed_leaf_programs=((kernel.occurrence_key, delayed),))
    slower = spine.evaluate(slow_plan, request.scope)
    assert slower.summary.step_span_ns > faster.summary.step_span_ns > 0
    bundle = project_sealed_winner(faster, plan, request)
    bundle = replace(bundle, evaluated_origins=(slower, faster))
    kpis = bundle.kpi_receipt.value
    forged = (
        (replace(bundle, kpi_receipt=Slot.of(replace(
            kpis, goodput_cluster_tps=Metric.present(kpis.goodput_cluster_tps.value + 1),
        ))), "goodput_cluster_tps"),
        (replace(bundle, throughput_per_die_tokens_per_s=bundle.throughput_per_die_tokens_per_s + 1),
         "throughput_per_die_tokens_per_s"),
        (replace(bundle, winner_origin_sha256=slower.receipt_sha256), "winner_origin_sha256"),
        (replace(bundle, origin_receipt_sha256=slower.receipt_sha256, winner_origin_sha256=slower.receipt_sha256),
         "origin_receipt_sha256"),
    )
    validate_export_bundle(bundle)
    populate_summary_sheet(Worksheet("Summary"), bundle)
    for wrong, field in forged:
        with pytest.raises(TamperedSurfaceProjectionError, match=field):
            validate_export_bundle(wrong)
        with pytest.raises(TamperedSurfaceProjectionError, match=field):
            populate_summary_sheet(Worksheet("Summary"), wrong)
    return faster, slower


def test_inv_sound_global_bound_and_surface(qwen_step) -> None:
    spine, plan = qwen_step
    faster, slower = _assert_surface_rejects_tampering(spine, plan, _MODEL_STEP)
    global_ns = assert_global_bound_contracts()
    feasible_costs = (10, 6)
    assert_single_receipt_static()
    _assert_ratchet("INV-SOUND-GLOBAL-BOUND-AND-SURFACE", {
        "global_bound_sound": global_ns == min(feasible_costs),
        "local_or_optional_bound_rejected": True,
        "tampered_surface_scalar_rejected": True,
        "tampered_winner_rejected": True,
    }, oracle_sound_global_bound_and_surface(
        feasible_costs, global_ns, faster.summary.step_span_ns, slower.summary.step_span_ns,
    ))


def test_inv_struct_feature_comp() -> None:
    case = build_backend_case("qwen3-30b-a3b", "Ascend910_9362", layers=1, admission_mode=_PROBE)
    hw = resolve_hardware_env("Ascend910_9362")
    weight_quant = resolve_checkpoint_weight_quant(case.model, hw=Slot.of(hw), runtime_quant=case.model.quant)
    abi_snapshot = load_cann_abi_snapshot(hw.soc_arch)
    stack_policy = StackBindingPolicy("vllm-ascend", "decode", "colocated")
    predecessors = (FeaturePredecessor(0, 1, "data"), FeaturePredecessor(1, 0, "credit", 1))
    deliveries = ((0, 0, 0, 1), (0, 1, 0, 1))
    witness = FeatureCompositionWitness(
        initial_bound=(1, 3), grid=3,
        rational_steps=(RationalErrorStep(1, 0, 2, (1, 6)), RationalErrorStep(2, 1, 3, (4, 9))),
        expected_deliveries=deliveries, deliveries=deliveries[::-1],
        events=(0, 1), required_predecessors=predecessors, predecessors=predecessors[::-1],
        packed_writes=(PackedNibbleWrite(0, 1, False, 1), PackedNibbleWrite(1, 2, True, 33)),
    )

    def resolve(composition):
        return FeatureMechanismResolver().resolve(
            hw=hw, weight_quant=weight_quant, abi_snapshot=abi_snapshot,
            stack_policy=stack_policy, model=Slot.of(case.model), composition=Slot.of(composition),
            request=FeatureRequestOptions(sp=Override.of(True), enable_mlapo=Override.of(True), allow_rejected_plan=True),
        )

    plan = resolve(witness)
    diagnostics = ((1, "MX-06"), (0, "MX-03"))
    rules = {rule for _, rule in diagnostics}
    observed = {"bound": list(plan.composition_bound.value), "packed": witness.packed_writes[-1].after,
                "diagnostics": [[row.severity, row.rule] for row in plan.diagnostics if row.rule in rules]}
    for mutant, reason in (
        (replace(witness, grid=0), "positive_grid_and_denominator"),
        (replace(witness, rational_steps=(RationalErrorStep(-1, 0, 2, (1, 6)),)), "negative_gain"),
        (replace(witness, deliveries=(deliveries[0],) * 2), "delivery_count_mismatch"),
        (replace(witness, predecessors=predecessors[:1]), "predecessor_inventory_mismatch"),
        (replace(witness, packed_writes=(witness.packed_writes[1],)), "stale_packed_write"),
    ):
        with pytest.raises(ModelingError, match=reason):
            resolve(mutant)
    _assert_ratchet("INV-STRUCT-FEATURE-COMP", observed, oracle_struct_feature_comp(
        (1, 3), ((1, 2, (0, 2)), (2, 3, (1, 3))), 3, ((False, 1), (True, 2)), diagnostics,
    ))


def test_inv_reduced_homomorphism(routing_receipts) -> None:
    observed, expected = {}, {}
    for name, stages, retained_stages, indices in _CERTIFIED_WORDS:
        model = load_model(name)
        word = catalog_stage_word(model, stages)
        graph = catalog_reduction_inventory(tuple((i, word[i]) for i in indices))
        full = routing_receipts(model, range(model.layers))
        retained = routing_receipts(model, indices)
        receipt = verify_catalog_reduction(
            model, indices, full_stage_layers=stages, retained_stage_layers=retained_stages,
            inventory=graph, full_routing=full, retained_routing=retained,
        )
        key = f"{name}-pp{len(stages)}"
        expected[key] = oracle_reduced_homomorphism(word, indices)
        assert receipt.retained_indices == indices
        assert receipt.retained_word == tuple(word[i] for i in indices)
        assert set(pairwise(receipt.retained_word)) == set(pairwise(word))
        observed[key] = {
            "layers": sum(count for _, count in receipt.full_repetitions),
            "retained": len(receipt.retained_word),
            "seam_types": len(set(pairwise(receipt.retained_word))),
            "ports": len(graph.vertices), "edges": len(graph.edges),
        }
        with pytest.raises(ModelingError, match="missing_seam_endpoint"):
            verify_catalog_reduction(
                model, indices, full_stage_layers=stages, retained_stage_layers=retained_stages,
                inventory=replace(graph, vertices=graph.vertices[1:]), full_routing=full, retained_routing=retained,
            )
        if len(stages) == 2:
            short = (*indices[:4], *indices[-4:])
            with pytest.raises(ModelingError, match="tagged_motif_or_seam_mismatch"):
                verify_catalog_reduction(
                    model, short, full_stage_layers=stages, retained_stage_layers=(4, 4),
                    inventory=catalog_reduction_inventory(tuple((i, word[i]) for i in short)),
                    full_routing=full, retained_routing=routing_receipts(model, short),
                )
    _assert_ratchet("INV-REDUCED-HOMOMORPHISM", observed, expected)


@pytest.mark.usefixtures("region_inputs")
def test_inv_fusion_equiv(request: pytest.FixtureRequest) -> None:
    ordinary, hw, region, core, query, _ = request.getfixturevalue("region_inputs")
    anchor = ordinary.occurrence_key
    members = (region.members[0], (anchor[0], "consume"))
    domain = ValidatedDomainId(f"die:{anchor[2]}:l2")
    witness = ElimWitness(
        "tx41", "l2:intermediate", 0, 1, 16, 16, version=7,
        producer=Slot.of(members[0]), consumers=(members[1],), coherence_domain=Slot.of(domain),
    )
    txs = tuple(SuperKernelTransaction(
        key, "write", size, members[0], (members[1],), 7, domain,
    ) for key, size in (("tx41", 16), ("retained", 8), ("spill", 4)))
    lowered = lower_physical_kernel(ordinary, hw, DefaultLeafFamilyRegistry()).source

    def phase(idx, writes, l2):
        work = ResourceWorkTerms(
            aic_flops=lowered.total_work.aic_flops if idx == 0 else (),
            aiv_ops=64 if idx else 0, l2_bytes=l2, hbm_write_bytes=sum(tx.bytes for tx in writes),
        )
        deliveries = tuple(DeliveryTerm(tx.transaction_id, tx.bytes) for tx in writes)
        if l2:
            deliveries = (*deliveries, DeliveryTerm(witness.replacement_residence_id, l2))
        return replace(
            lowered, occurrence_key=(*anchor[:3], members[idx][1]), execution_kind="dag",
            stages=(LeafStageSpec(members[idx][1], work=work, deliveries=deliveries),),
            branches=(), tile_waves=(), sync_edges=(), use_c11_wave_accel=False, total_work=work,
        )

    original = (phase(0, txs[:2], 0), phase(1, (), 0))
    candidate = (phase(0, txs[1:2], 16), phase(1, txs[2:], 16))
    declaration = replace(region, members=members, eliminations=(witness,))
    abi = DefaultAbiCapabilityResolver().resolve_superkernel(
        region=declaration, core_type=core, hw=hw, snapshot=load_cann_abi_snapshot("A5"), query=query,
    )
    op = replace(ordinary, abi_binding=abi, family=SUPERKERNEL_FAMILY, source_logical_ids=tuple(x[1] for x in members))
    with pytest.raises(ModelingError, match="superkernel_elimination_identity_mismatch"):
        seal_superkernel_region(op, hw, candidate, unfused=original, dcci_writeback_bytes=Slot.of(12),
                                transactions=(replace(txs[0], version=8), *txs[1:]))
    program = seal_superkernel_region(
        op, hw, candidate, unfused=original, dcci_writeback_bytes=Slot.of(12), transactions=txs,
    )
    assert program.memory_delta.l2_working_set_bytes >= witness.bytes
    assert program.phases[-1].total_work.hbm_write_bytes == 12
    _assert_ratchet("INV-FUSION-EQUIV", {
        "write_bytes": program.phases[0].total_work.hbm_write_bytes,
        "spill_bytes": program.phases[1].total_work.hbm_write_bytes,
        "fences": [edge for p in program.phases for edge in p.sync_edges],
        "dcci": sum(st.stage_id == DCCI_AFTER_KERNEL_END for p in program.phases for st in p.stages),
        "exposed_launches": len(program.abi.device_kernel_expansion),
    }, oracle_fusion_equiv((8,), (4,), True))


def test_inv_khop_offload_conservation() -> None:
    tiers = (SSD_NVME, HOST_DRAM, StoragePoolId("cxl_mem"), HBM)
    hops = (
        (("up-left", 0, 1, 0, 1, True), ("up-right", 1, 4, 0, 2, True)),
        (("retry", 0, 2, 2, 3, False), ("middle", 0, 4, 3, 4, True)),
        (("left", 0, 2, 4, 5, True), ("right", 2, 4, 4, 6, True)),
    )
    route = tuple(
        _RouteHop(tiers[i], tiers[i + 1], tuple(_attempt(name, start, end, lo, hi, success=ok)
                                                for name, lo, hi, start, end, ok in attempts))
        for i, attempts in enumerate(hops)
    )
    observed, expected = {}, {}
    for count in (1, 2, 3):
        publication = _validate_offload_route(("kv", 7), 4, tiers[count], route[:count])
        observed[str(count)] = {
            "hop_bytes": [sum(row.evidence.payload_bytes for row in hop.attempts) for hop in route[:count]],
            "publication": list(publication),
        }
        expected[str(count)] = oracle_khop_offload_conservation(4, hops[:count])
    with pytest.raises(ModelingError, match="causal_byte_coverage"):
        retry, middle = route[1].attempts
        premature = replace(route[1], attempts=(replace(retry, start=1), middle))
        _validate_offload_route(("kv", 7), 4, HBM, (route[0], premature, route[2]))
    with pytest.raises(ModelingError, match="destination_or_size_mismatch"):
        _validate_offload_route(("kv", 7), 4, HOST_DRAM, route)
    _assert_ratchet("INV-KHOP-OFFLOAD-CONSERVATION", observed, expected)


def test_inv_disagg_resource_conservation(two_die_handoff) -> None:
    engine, execution, ranks = two_die_handoff
    handoff = _handoff("request", 0, 1)
    flow, totals, _ = pd_serving._handoff_memory_work(handoff, "request", execution, ranks)
    for index, work in enumerate(flow):
        engine.submit(f"flow{index}", work=work, coupled=True)
    engine.advance()
    with pytest.raises(ModelingError, match="pd_missing_physical_port:decode:1"):
        pd_serving._handoff_memory_work(handoff, "request", execution, {**ranks, "decode": {0: (0, 0, 0)}})
    with pytest.raises(ModelingError, match="pd_duplicate_physical_port"):
        pd_serving._handoff_memory_work(handoff, "request", {**execution, "decode": execution["prefill"]}, ranks)
    _assert_ratchet("INV-DISAGG-RESOURCE-CONSERVATION", {
        "port_bytes": {port: engine.serviced[port] for port in totals}, "concurrent_span": engine.now,
    }, oracle_disagg_resource_conservation(
        [(100, (f"prefill:die{rank}:hbm", f"decode:die{rank}:hbm")) for rank in range(2)],
    ))


def test_inv_pd_decode_sum_stateful() -> None:
    prompt = 512
    hbm, cube = ResourceKey("hbm"), ResourceKey("cube")
    first_regime = _DecodeRegime(0, 0, 0, 0, 0, 0, 0)
    second_regime = replace(first_regime, cache=1)

    def step(state, context):
        position, version, resident = state
        assert context == position
        elapsed = 10 if version == 0 else 1 if resident else 4
        regime = first_regime if context < 576 else second_regime
        return _DecodeTransition((position + 1, version + 1, resident), regime,
                                 ((hbm, Fraction(context)), (cube, Fraction(2))), Fraction(elapsed))

    observed, expected = {}, {}
    for output, resident in ((0, True), (1, True), (128, True), (512, True), (128, False)):
        initial = (prompt, 0, resident)
        blocks = tuple(_certified_decode_blocks(initial, prompt, output, step))
        prefixes = oracle_pd_decode_sum_stateful(prompt, output, resident=resident)
        for count, prefix in enumerate(prefixes):
            state, work, elapsed = _sum_decode_prefix(initial, blocks, count)
            totals = dict(work)
            assert (*state, totals.get(hbm, 0), totals.get(cube, 0), elapsed) == prefix
        for block in blocks:
            block.certify(block.states[0], step)
        if output > 64:
            assert 576 in {block.start_context for block in blocks}
        key = f"{output}-{'resident' if resident else 'cold'}"
        expected[key] = list(prefixes[-1])
        observed[key] = [*state, int(totals.get(hbm, 0)), int(totals.get(cube, 0)), int(elapsed)]
        if blocks:
            first = blocks[0]
            assert first.elapsed.slope < 0
            with pytest.raises(ModelingError, match="pd_decode_block_mismatch"):
                replace(first, work=first.work[:1]).certify(initial, step)
            changed = (*first.states[-1][:2], not resident)
            with pytest.raises(ModelingError, match="pd_decode_block_mismatch"):
                replace(first, states=(*first.states[:-1], changed)).certify(initial, step)
    assert observed["128-resident"][3] != prompt + 126 * (prompt + 126) == 80_900
    _assert_ratchet("INV-PD-DECODE-SUM-STATEFUL", observed, expected)


def test_inv_dvfs_causal_waterfall() -> None:
    a = _kernel("release", 0, 400)
    b = replace(_kernel("consumer", 1000, 1200), causal_predecessors=(a.occurrence_key,))
    c = _kernel("crossover", 0, 1000, "hbm")
    tiny = _kernel("tick", 0, 1)
    plan = ExpectedStepPlan("receipt", "plan", "model", 0, _HARDWARE,
                            ExpectedStepSummary(1.2, 1200), (a, b, c, tiny), ())
    retimed = apply_piecewise_dvfs(plan, _estimate((0, _CLOCK / 4)))
    raw_intervals = ((2, 5, 0), (1, 4, 1), (4, 7, 4), (7, 8, 5))
    observed = {"intervals": {row.aclnn_symbol: list(row.interval_ns) for row in retimed.kernels},
                "waterfall": dict(_waterfall_bins(0, 9, tuple(RawSignedInterval(*row) for row in raw_intervals)))}
    assert next(row for row in retimed.kernels if row.aclnn_symbol == "crossover").bound_type == "aic"
    for raw, reason in (
        (RawSignedInterval(0, -1, 0), "invalid_bounds"),
        (RawSignedInterval(4, 3, 0), "invalid_bounds"),
        (RawSignedInterval(0, 1, -1), "invalid_owner"),
        (RawSignedInterval(0, 1, 7), "invalid_owner"),
    ):
        with pytest.raises(ValueError, match=f"raw_interval_{reason}"):
            _waterfall_bins(0, 10, (raw,))
    _assert_ratchet("INV-DVFS-CAUSAL-WATERFALL", observed, oracle_dvfs_causal_waterfall(
        (("release", 0, 400, 0, ()), ("consumer", 1000, 200, 0, ("release",)),
         ("crossover", 0, 500, 1000, ()), ("tick", 0, 1, 0, ())), (Fraction(1, 4),), 0, 9, raw_intervals,
    ))


def test_inv_force_eplb_and_spec_commit() -> None:
    case = build_backend_case(
        "qwen3-30b-a3b", "Ascend910_9362",
        dp=2, ep=2, moe_recipe="alltoall",
        kernels={
            "force_eplb_source": {"kind": "ascend_dp_ep", "global_bs": 0},
            "native_moe_protocol": {"kind": "arch22_v2_caller"},
        },
        sharding_overrides=RuntimeShardingOverrides(
            force_eplb_mode="dp_ep", force_eplb_transport="mc2", moe_comm_mode="mc2",
        ),
        admission_mode=_PROBE,
    )
    layer = replace(case.model.layer_plans[0], num_experts=4, top_k=1)
    active = SpeculativeTreeCommit(_SCOPE, "activeCommit", (_ROOT_B.ref, _CHILD.ref), (_ROOT_A.ref,))
    forest = tuple((slot.scope, slot.ref.slot_id) for slot in _FOREST)
    observed, expected = {}, {}
    for allocated, valid in (((1, 1), (1, 1)), ((1, 2), (1, 1)), ((1, 2), (1, 2))):
        source = select_realization(case.runtime, layer, phase="decode", tokens=1, valid_tokens=1,
                                    source_geometry=_Geometry(allocated, valid))
        assert isinstance(source, SourceForceEplb)
        for commit in (active, SpeculativeTreeCommit(_SCOPE, "retireTree", ())):
            result = CacheExecution.commit_speculative_tree(_FOREST, commit)
            key = f"{allocated}-{valid}-{commit.disposition}"
            observed[key] = {
                "assignments": [[rank, list(ids)] for rank, ids in source.token_order()],
                "expert_rows": list(source.expert_rows), "peer_rows": [list(row) for row in source.peer_assignments],
                "gather": list(result.gather_indices), "retired": [slot.ref.slot_id for slot in result.retired],
                "live": [slot.ref.slot_id for slot in result.live],
            }
            expected[key] = oracle_force_eplb_and_spec_commit(
                allocated, valid, 4, 1, forest, _SCOPE, tuple(ref.slot_id for ref in commit.path),
            )
    outcomes = [max(1, 2 - (left // 2 != right // 2)) for left in range(4) for right in range(4)]
    assert independent_topk_peak((2, 2), 2, 1) == Fraction(sum(outcomes), len(outcomes))
    with pytest.raises(ModelingError, match="positive_routing_width"):
        select_realization(case.runtime, replace(layer, top_k=0), phase="decode", tokens=1, valid_tokens=1)
    with pytest.raises(ModelingError, match="empty_active_commit_rejected"):
        CacheExecution.commit_speculative_tree(_FOREST, replace(active, path=()))
    _assert_ratchet("INV-FORCE-EPLB-AND-SPEC-COMMIT", observed, expected)
