# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 locks for eager vs graph capture service scope and zero host-floor leakage into L_global."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    StreamWaitHandle,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec, ResourceWorkTerms
from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction.evaluation import ExecutionBindings
from mindie_agent.sim.prediction.execution.runner import Execution
from mindie_agent.sim.prediction.network.cost import CostModel
from mindie_agent.sim.prediction.physical_recipe_registry import physical_family_bindings
from mindie_agent.sim.prediction.program.invocation import InvocationPolicy, InvocationProgram
from mindie_agent.sim.prediction.program.recipes import RecipeBook
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.schema.invocation import InvocationTiming
from mindie_agent.sim.schema.stack import CaptureBucketRule, StarsSubmitPolicy

pytestmark = pytest.mark.tier0

A5_SKU = "Ascend950DT_9582"


def _make_execution(sku: str = A5_SKU) -> tuple[Execution, object]:
    case = parse_case({
        "name": "capture_scope_lock",
        "machine": {"backend": "ascend", "sku": sku, "count": 1},
        "model": {
            "name": "capture_scope",
            "layers": 1,
            "hidden_size": 4096,
            "num_heads": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
            "intermediate_size": 11008,
            "vocab_size": 32000,
        },
        "runtime": {"parallel": {"tp": 1, "dp": 1, "pp": 1}},
        "workload": {"num_requests": 1, "prompt_len": 128, "output_tokens": 1},
    })
    pt = load_primitives(sku, require_calibrated=True)
    rb = RecipeBook(families=physical_family_bindings())
    bindings = ExecutionBindings.create(case, recipes=rb, primitive_table=pt)
    ex = Execution(case, CostModel(case), recipes=rb, bindings=bindings)
    return ex, pt


def _small_vec_op(op_id: str = "norm_t1", *, metadata: tuple = ()):
    return vector_op(
        op_id=op_id,
        deps=(),
        stage=0,
        layer=0,
        requests=(),
        elements=4096,
        ops_per_element=5,
        dtype="bf16",
        family="rmsnorm",
        phase="decode",
        recipe="rmsnorm",
        shape=(1, 4096),
        read_bytes_override=4096 * 2 + 4096 * 2,
        write_bytes_override=4096 * 2 + 4,
        metadata=(("norm_has_weight", True), *metadata),
    )


def test_capture_bucket_rule_tokens_one_decode_vs_prefill() -> None:
    decode_only = CaptureBucketRule(mode="full_decode_only", full_keys=(1,))
    assert decode_only.select_bucket(phase="decode", active_tokens=1) == (1, "full")
    assert decode_only.select_bucket(phase="prefill", active_tokens=1) == (None, "none")

    hybrid = CaptureBucketRule(
        mode="full_and_piecewise",
        full_keys=(1, 4),
        piecewise_keys=(8, 16),
        enforce_eager_scopes=("draft",),
    )
    assert hybrid.select_bucket(phase="decode", active_tokens=1) == (1, "full")
    assert hybrid.select_bucket(phase="prefill", active_tokens=1) == (8, "piecewise")
    assert hybrid.select_bucket(phase="decode", active_tokens=1, scope="draft") == (None, "none")


def test_invocation_policy_kernel_boundary_and_unknown_class_stripping() -> None:
    ex, _pt = _make_execution()
    dies = ex.stage_dies[(0, 0)]

    # Valid vector op receives hardware kernel minimum at device_kernel boundary.
    op_ok = _small_vec_op("norm_ok")
    op_prep, recipe = ex.prepare(op_ok)
    ctx_ok = ex._context(op_prep, 0, "cap", recipe=recipe)
    sel_ok = InvocationPolicy().select(ctx_ok, recipe, devices=dies)
    assert sel_ok is not None
    timing_ok, _record_ok = sel_ok
    assert timing_ok.minimum_ms > 0.0

    # Resource sub-phase boundary must not re-apply kernel invocation minima.
    phase_ctx = replace(ctx_ok, service_boundary="resource_phase")
    assert InvocationPolicy().select(phase_ctx, recipe, devices=dies) is None

    # Unregistered invocation_class="swiglu" strips vector hardware invocation timing.
    op_bad_cls = _small_vec_op("swiglu_unreg", metadata=(("invocation_class", "swiglu"),))
    op_bad_prep, recipe_bad = ex.prepare(op_bad_cls)
    ctx_bad = ex._context(op_bad_prep, 0, "cap", recipe=recipe_bad)
    assert InvocationPolicy().select(ctx_bad, recipe_bad, devices=dies) is None
    assert ctx_bad.invocation_timing is None

    # Explicit replay_scope rule distinguishes captured full graph vs eager none.
    policy = InvocationPolicy((
        {"match": {"family": "rmsnorm", "replay_scope": "full"}, "minimum_ms": 0.0009},
        {"match": {"family": "rmsnorm", "replay_scope": "none"}, "minimum_ms": 0.0024},
    ))
    ctx_full = replace(ctx_ok, service_identity={**dict(ctx_ok.service_identity), "replay_scope": "full"})
    ctx_eager = replace(ctx_ok, service_identity={**dict(ctx_ok.service_identity), "replay_scope": "none"})
    assert policy.select(ctx_full, recipe, devices=dies)[0].minimum_ms == pytest.approx(0.0009)
    assert policy.select(ctx_eager, recipe, devices=dies)[0].minimum_ms == pytest.approx(0.0024)


def test_stars_submit_policy_separates_eager_and_graph_timed_boundaries() -> None:
    pt = load_primitives(A5_SKU, require_calibrated=True)
    p15 = pt.cell("P15_rts_stars")
    host_submit_ns = float(p15.band("host_submit_ns").p50)
    npugraph_issue_ns = float(p15.band("npugraph_issue_ns").p50)
    issue_interval_ns = float(p15.band("issue_interval_ns").p50)
    assert npugraph_issue_ns < host_submit_ns

    eager_policy = StarsSubmitPolicy(
        owner_kind="aiv",
        replay_mode="eager",
        issue_cadence_ns=issue_interval_ns,
        first_issue_cost_ns=host_submit_ns,
    )
    graph_policy = StarsSubmitPolicy(
        owner_kind="aiv",
        replay_mode="full_graph",
        issue_cadence_ns=npugraph_issue_ns,
        first_issue_cost_ns=npugraph_issue_ns,
    )
    assert eager_policy.replay_mode == "eager"
    assert graph_policy.replay_mode == "full_graph"
    assert graph_policy.first_issue_cost_ns < eager_policy.first_issue_cost_ns


@pytest.mark.parametrize("backend", ("python", "c"))
@pytest.mark.parametrize("captured", (False, True), ids=("eager", "aclgraph"))
def test_leaf_dispatch_and_stream_wait_use_resolved_envelope(backend, captured) -> None:
    hw = resolve_hardware_env(A5_SKU)
    dispatch = replace(
        hw.dispatch_envelope, host_submit_ms=0.002, issue_interval_ms=0.008,
        min_kernel_floor_ms=0.003, issue_interval_includes_min_kernel=True,
        npugraph_issue_ms=0.001, stream_event_ms=0.004,
    )
    hw = replace(
        hw,
        primitive_binding=replace(hw.primitive_binding, dispatch_envelope=dispatch),
        runtime_env=replace(hw.runtime_env, task_queue_level=0),
    )
    capture = CaptureEligibility(
        captured, "aclgraph_full" if captured else "eager",
        "aclgraph_replay" if captured else "eager_host_dispatch",
        eager_host_launch_us=1.0, captured_replay_launch_us=0.5,
    )
    key = (0, 0, 0, "dispatch_test")
    lineage = CaptureAndCalibrationLineage(
        key, ("dispatch_test",), "vector", "test", "", "AIV",
        capture, TheoreticalLowerBound(0, 0, 0),
    )
    overlap = StreamOverlapContract(
        0, "compute_main", wait_events=(StreamWaitHandle("upstream", 0, "compute_main"),),
    )
    work = ResourceWorkTerms(aiv_ops=1.0)
    leaf = LeafExecutionProgram(
        key, "vector", "test", "dag", work, lineage, overlap,
        stages=(LeafStageSpec("compute", work),),
    )
    lowered = lower_leaf_program(leaf, hw, include_dispatch=True)
    engine = Engine([Resource("vector", 100.0)], backend=backend)
    ready = engine.submit("ready")
    done = lowered.start(engine, "leaf", ready, stream_events={"upstream": ready})
    engine.advance(until=(done,))

    expected_dispatch_ms = 0.001 if captured else 0.007
    assert lowered.dispatch_ms == pytest.approx(expected_dispatch_ms)
    assert done.time == pytest.approx(expected_dispatch_ms + 0.004 + 0.01)
    if backend == "c":
        assert engine.accel_status()["native_steps"] > 0
    engine.close()


def test_zero_host_launch_floors_leak_into_l_global() -> None:
    ex, pt = _make_execution()
    op = _small_vec_op("norm_bound")
    op_prep, recipe = ex.prepare(op)
    ctx = ex._context(op_prep, 0, "cap", recipe=recipe)
    dp = ex.stage_profiles[(0, 0)].datapath
    vec_upper = float(pt.cell("P07_vec_alu").band("vec_alu_ops_per_s_per_aiv").certified_upper_capacity) * int(dp.aiv_count)
    hbm_upper = float(pt.cell("P01_datacopy").band("hbm_read_bytes_per_s").certified_upper_capacity)

    # Pure hardware lower bound L_global uses only physical work / certified upper rates (0 host floor).
    vec_l_global_ms = float(op_prep.vector_ops) / vec_upper * 1000.0
    hbm_l_global_ms = float(op_prep.hbm_bytes) / hbm_upper * 1000.0
    l_global_ms = max(vec_l_global_ms, hbm_l_global_ms)

    # Timed boundary without host floor vs with P15 eager host submit startup floor.
    prog_body = recipe.lower(ctx)
    start0 = ex.engine.submit("s0", latency=0.0)
    done_kernel = prog_body.start(ex.engine, "kernel_only", start0)
    ex.engine.advance()
    t_kernel_ms = float(done_kernel.time)

    host_submit_ms = float(pt.cell("P15_rts_stars").band("host_submit_ns").p50) / 1e6
    ex2, _ = _make_execution()
    op2, recipe2 = ex2.prepare(op)
    ctx2 = ex2._context(op2, 0, "cap", recipe=recipe2)
    inv_prog = InvocationProgram(
        body=recipe2.lower(ctx2),
        timing=InvocationTiming(startup_ms=host_submit_ms, minimum_ms=0.0),
    )
    start1 = ex2.engine.submit("s1", latency=0.0)
    done_timed = inv_prog.start(ex2.engine, "timed_eager", start1)
    ex2.engine.advance()
    t_timed_ms = float(done_timed.time)

    # Host startup floor stays strictly inside timed boundary and never inflates L_global.
    assert l_global_ms > 0.0
    assert l_global_ms <= t_kernel_ms
    assert t_timed_ms >= t_kernel_ms + host_submit_ms - 1e-9
    assert l_global_ms < host_submit_ms
