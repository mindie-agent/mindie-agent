# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""PG-07 through PG-11 against typed leaves and evaluated receipts."""

from dataclasses import replace
from functools import partial
from math import isclose

import pytest
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import ScalePlane, TensorPortContract
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec, MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import logical_boundary_sha256
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    PhysicalKernelOp,
    executable_port_bindings,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.leaf import COLLECTIVES_DESCRIPTOR
from mindie_agent.sim.prediction.operators.matrix import MATRIX_DESCRIPTOR
from mindie_agent.sim.reconciliation.campaign_integrity import require_disjoint
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
    WorkloadSpec,
)
from tests.property_guards.conftest import property_examples
from tests.property_guards.test_pg_calibration_firewall_and_custody import _write_bundle


def _plan(sku, *, batch=1, capture="eager", tp=1):
    graph_capture = "eager" if capture in {"none", "eager"} else capture
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku=sku, num_devices=tp),
        parallel=ParallelSpec(tp=tp, dp=1, ep=1, pp=1),
        opt=OptimizationSpec(graph_capture=graph_capture),
        workload=WorkloadSpec(prompt_tokens=128, output_tokens=2, concurrency=batch),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    resolved_step = resolve_step(scenario, DecodeRequest(bs=batch, ctx=128))
    compiled = compile_logical_step(resolved_step)
    built_graph = compiled.build_result
    spine = CanonicalOriginSpine(
        built_graph.deployment.as_case(),
        primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)),
        resource_fusion=False,
    )
    return spine, compiled.physical_plan


def test_pg07_cold_matrix_physics():
    hw = resolve_hardware_env("Ascend910_9382")
    abi = ResolvedAbiCapability("aclnnMatmul", "aclnnMatmul", True, Slot(), "aclnn", "caller", Slot(), abi_id="aclnnMatmul")
    base = MatrixKernelSpec(m=2, n=32768, k=16384, l2_weight_cache_disable=True)
    op = PhysicalKernelOp((0, 0, 0, "gemm"), ("gemm",), "matrix", abi, (), (), base, 0, Slot.empty(), 0, "eager", (), ())
    kernel = MATRIX_DESCRIPTOR.kernel
    for m in (1, 2, 4, 8):
        bandwidth = {}
        for dtype, dtype_code, size in (("bf16", DTypeCode.BF16, 2), ("w8a8", DTypeCode.INT8, 1)):
            spec = replace(base, m=m, dtype_a=dtype_code, dtype_b=dtype_code, compute_dtype=dtype_code)
            assert spec.n * spec.k * size >= 2 * hw.microarch.value.l2_bytes
            ports = ()
            if dtype == "w8a8":
                activation = (m, spec.k)
                weights = (spec.n, spec.k)
                activation_bytes, weight_bytes = m * spec.k, spec.n * spec.k
                ports = (
                    TensorPortContract(
                        "activation", "ND", DTypeCode.INT8, activation, activation, activation_bytes, activation_bytes,
                        ScalePlane("per_token_fp32", DTypeCode.FP32, "ND", (m,), 4 * m, 0),
                    ),
                    TensorPortContract(
                        "weight", "NZ", DTypeCode.INT8, weights, (spec.k // 32, spec.n // 16, 16, 32), weight_bytes,
                        weight_bytes, ScalePlane("per_channel_fp32", DTypeCode.FP32, "ND", (spec.n,), 4 * spec.n, 0),
                    ),
                )
            program = kernel.build_program(replace(op, spec=spec, input_ports=ports), hw)
            floor = program.lineage.theoretical_bound
            assert floor.hbm_floor_us > 0
            # L* permits an initially full L2 even when this invocation
            # disables fills. Restore those compulsory bytes for a cold read.
            warm_bytes = min((spec.m + spec.n) * spec.k * size, hw.microarch.value.l2_bytes)
            cold_floor_us = floor.hbm_floor_us + warm_bytes / (hw.microarch.value.hbm_read_gbps * 1000)
            bound_bandwidth = program.total_work.hbm_read_bytes / (cold_floor_us * 1000)
            assert 0 < bound_bandwidth <= hw.hbm_peak_gbps * 1.05
            # The theoretical GEMM floor covers operand payloads. Charge the
            # separately declared scale reads before comparing physical bandwidth.
            scale_bytes = sum(port.scale_bytes for port in ports)
            scaled_floor_us = cold_floor_us + scale_bytes / (hw.microarch.value.hbm_read_gbps * 1000)
            bandwidth[dtype] = program.total_work.hbm_read_bytes / (scaled_floor_us * 1000)
            assert 0 < bandwidth[dtype] <= hw.hbm_peak_gbps * 1.05
            if dtype == "w8a8":
                assert program.total_work.hbm_read_bytes > (spec.m + spec.n) * spec.k
        assert bandwidth["w8a8"] <= bandwidth["bf16"]


def test_pg08_collective_alpha_beta():
    for sku in ("Ascend910_9382", "Ascend950DT_9582"):
        spine, plan = _plan(sku, tp=2)
        hw = plan.hardware_env
        tier = hw.fabric.value.tier("d2d_intra_node").value
        registry = DefaultLeafFamilyRegistry((COLLECTIVES_DESCRIPTOR,))
        original = next(op for _, ops in plan.kernels_by_rank for op in ops if op.spec.kind == "collective")
        group = HcclCommGroup("tp", (0, 1), tier.protocol, fabric_tier=tier.tier, link_semantics=tier.semantics,
                              effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(2))
        abi = replace(original.abi_binding, implementation_id="allreduce", active_feature_flags=frozenset())
        previous = 0.0
        for exponent in range(16, 27):
            spec = CollectiveKernelSpec(collective="allreduce", payload_bytes=2**exponent, algorithm="ring")
            detached_inputs = tuple(
                replace(port, producer_op_id="", producer_port_name="")
                for port in original.input_ports
            )
            op = replace(original, family="collectives", spec=spec, abi_binding=abi, hccl_group=Slot.of(group),
                         input_ports=detached_inputs, data_deps=(), control_deps=(), stream_overlap=Slot.empty())
            replica, _, rank, op_id = op.occurrence_key
            roots = ((replica, op_id),)
            kernels = ((rank, (op,)),)
            envelope = plan.execution_envelope.value
            graph_sha = logical_boundary_sha256(envelope.logical_graph_payload_sha256, roots)
            envelope = replace(
                envelope, logical_roots=roots, subgraph_demand_sha256="", pre_contraction_demand_sha256="",
                runner_schedule=replace(envelope.runner_schedule, runner_io=False, transfers_by_replica=()),
            ).with_port_bindings(graph_sha, executable_port_bindings(kernels))
            context = replace(plan.replay_context.value, logical_op_ids=roots, runner_io=False)
            single = replace(
                plan,
                logical_graph_sha256=graph_sha,
                kernels_by_rank=kernels,
                subgraph_demand=EMPTY_SLOT,
                pre_contraction_demand=EMPTY_SLOT,
                semantic_regions=(),
                persistent_buffers=(),
                capture_segments=(),
                capture_declarations=(),
                directed_wire_cuts_us=(),
                replay_context=Slot.of(context),
                execution_envelope=Slot.of(envelope),
            )
            result = evaluate_plan(single, "model", primitive_table=spine.primitive_table,
                                   registry=registry, lower=partial(spine.lower_kernel, registry=Slot.of(registry)))
            receipt, = result.kernels
            duration = receipt.duration_us
            assert duration > 0 and previous <= duration
            assert duration >= tier.latency_us
            assert receipt.link_bytes / (duration * 1000) <= group.effective_rank_peak_gbps + 1e-9
            previous = duration


@pytest.mark.parametrize("batch", (1, 8, 32, 128, 256))
def test_pg09_capture_launch_and_step_monotonicity(batch):
    sku = "Ascend950DT_9582"
    dispatch = resolve_hardware_env(sku).dispatch_envelope.value
    assert 0 < dispatch.npugraph_issue_ms <= dispatch.host_submit_ms <= dispatch.host_submit_burst_ms
    assert dispatch.stars_queue_depth == 64
    eager_spine, eager_plan = _plan(sku, batch=batch)
    graph_spine, graph_plan = _plan(sku, batch=batch, capture="full")
    eager = eager_spine.evaluate(eager_plan, "model")
    graph = graph_spine.evaluate(graph_plan, "model")
    assert eager.step_capture_summary.value.capture_mode == "eager"
    assert graph.step_capture_summary.value.capture_mode == "aclgraph_full"
    assert graph.summary.step_span_us <= eager.summary.step_span_us


def test_pg10_evaluated_roofline_conservation():
    for sku in ("Ascend910_9362", "Ascend910_9382", "Ascend950DT_9582"):
        spine, plan = _plan(sku, batch=4, tp=2)
        receipt = spine.evaluate(plan, "model")
        assert receipt.kernels
        for kernel in receipt.kernels:
            assert 0 <= kernel.l_star_us <= kernel.duration_us + 1e-6
            assert isclose(kernel.gap_vs_l_star_us, kernel.duration_us - kernel.l_star_us, abs_tol=1e-6)
            assert kernel.hbm_total_bytes == kernel.hbm_read_bytes + kernel.hbm_write_bytes
            metrics = (kernel.mfu, kernel.vec_mfu, kernel.mbu, kernel.link_util, kernel.roofline_efficiency)
            assert all(0 <= metric <= 1 + 1e-6 for metric in metrics)
            assert isclose(kernel.l_star_us, kernel.duration_us * kernel.roofline_efficiency, abs_tol=1e-6)
            if kernel.capture_lineage.present:
                bound = kernel.capture_lineage.value.theoretical_bound
                assert bound.l_star_us == max(bound.compute_floor_us, bound.hbm_floor_us,
                                              bound.link_floor_us, bound.launch_floor_us)
        summary = receipt.summary
        assert 0 <= summary.l_star_step_us <= summary.step_span_us + 1e-6
        assert summary.l_star_step_us == max(summary.l_star_resource_cut_us, summary.l_star_critical_path_us)
        assert isclose(summary.mfu, summary.active_mfu * (1 - summary.bubble_ratio), abs_tol=1e-6)
        assert isclose(summary.mbu, summary.active_mbu * (1 - summary.bubble_ratio), abs_tol=1e-6)


def test_pg11_disjoint_lineage_and_empty_calibration(tmp_path):
    def check(index):
        digest = f"{index:064x}"
        fit = (f"capture://fit/primitive/{digest}",)
        require_disjoint(fit, (f"capture://eval/model/{index + 1:064x}",))
        for uri in (fit[0], f"capture://eval/model/{digest}"):
            with pytest.raises(ValueError, match="fit_evaluation_lineage_overlap"):
                require_disjoint(fit, (uri,))

    property_examples(check, upper=2**32, name="pg11_lineage")
    bundle = tmp_path / "bundle.json"
    sku = "Ascend910_9382"
    _write_bundle(bundle, empirical_summary={"sample_count": 0, "status": "diagnostic_only"})
    calibration = resolve_hardware_env(sku, calibration_bundle=Slot.of(bundle)).calibration_receipt.value
    assert calibration.bundle_admitted and not calibration.applied
    assert calibration.fabric_tiers_applied == ()
