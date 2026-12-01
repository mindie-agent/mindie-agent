# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression witnesses for the L4 hub and the DeepSeek IR extensions."""

from dataclasses import replace

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering import _abi_ports
from mindie_agent.sim.hub.roofline import (
    coupled_hbm_mbu,
    dram_service,
    kernel_receipt,
    paired_compute_overlap,
    step_roofline,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    PipeWorkTerm,
    ResourceWorkTerms,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import FlashMlaUbAllocation, MatrixKernelSpec
from mindie_agent.sim.ir.origin_receipt import StepSummaryMetrics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest


def _kernel():
    abi = ResolvedAbiCapability("gemm", "aclnnMm", True, None, "aclnn", "caller", None)
    return PhysicalKernelOp((0, 0, 0, "gemm"), ("gemm",), "matrix", abi, (), (),
                            MatrixKernelSpec(), 0, None, 0, "eager", (), ())


class _MatrixLeaf:
    def build_program(self, op, hw):
        overlap = StreamOverlapContract(0, "compute_main")
        capture = CaptureEligibility(False, "eager", "device_kernel")
        lineage = CaptureAndCalibrationLineage(op.occurrence_key, op.source_logical_ids, "matrix", "gemm", "aclnnMm",
                                               "AIC", capture, TheoreticalLowerBound(0, 0, 0))
        work = ResourceWorkTerms(aic_flops=(("bf16", dict(hw.cube_peaks_tflops)["bf16"] * 90e6),))
        return LeafExecutionProgram(op.occurrence_key, "matrix", "gemm", "dag", work, lineage, overlap)


def test_registry_has_single_implementation_and_feature_owners():
    owner = LeafKernelDescriptor("matrix", frozenset({"matrix"}), frozenset({"gemm"}),
                                 _MatrixLeaf(), frozenset({"fused"}))
    registry = DefaultLeafFamilyRegistry((owner,))
    assert registry.lookup(_kernel()) is owner
    assert registry.feature_owner("fused") is owner
    with pytest.raises(ValueError, match="duplicate_leaf_implementation"):
        DefaultLeafFamilyRegistry((owner, replace(owner, family_name="linear")))
    with pytest.raises(ValueError, match="duplicate_leaf_feature"):
        DefaultLeafFamilyRegistry((owner, replace(owner, family_name="linear", owned_implementation_ids=frozenset({"x"}))))


def test_default_registry_allows_only_declared_shared_capabilities():
    registry = DefaultLeafFamilyRegistry()
    assert len(registry.descriptors()) == 21
    assert sum(len(descriptor.owned_implementation_ids) for descriptor in registry.descriptors()) == 184
    flags = frozenset({"sequence_parallel", "fused_recover_ssm", "recurrent_decode_native_kernels",
                       "local_projection_tp", "weight_nz_mode", "tp_mc2_overlap"})
    first = LeafKernelDescriptor("test_a", frozenset({"matrix"}), frozenset({"gemm_a"}), _MatrixLeaf(), flags)
    second = replace(first, family_name="test_b", owned_implementation_ids=frozenset({"gemm_b"}))
    shared = DefaultLeafFamilyRegistry((first, second))
    for flag in flags:
        assert registry.feature_owners(flag)
        assert shared.feature_owners(flag) == (first, second)
        assert shared.feature_owner(flag) is None


def test_spine_accepts_context_free_denoise_request():
    spine = CanonicalOriginSpine(compose_case("hunyuan-video-dit", "A3", tp=4, layers=1))
    request = StepRequest("denoise", context=None, scope="model")
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    receipt = spine.evaluate(plan, request.scope)
    assert graph.phase == "denoise"
    assert receipt.summary.step_span_us > 0
    assert any(kernel.traffic_basis == "executed_leaf" for kernel in receipt.kernels)


def test_wall_clock_mfu_counts_host_bubble_and_cube_overlap():
    hw = resolve_hardware_env("Ascend910B4")
    op = _kernel()
    program = _MatrixLeaf().build_program(op, hw)
    receipt = kernel_receipt(op, hw, 900.0, 100.0, program)
    step = StepSummaryMetrics(1_000, 0, 0, 0, 0, 0, 1, None, None, 0, 0)
    metrics = step_roofline(step, (receipt,), hw, scalar_ranks=frozenset(),
                            resource_cut_us=90, critical_path_us=90)
    assert (metrics.mfu, metrics.active_mfu, metrics.bubble_ratio) == pytest.approx((0.09, 0.9, 0.9))
    assert receipt.bound_type == "aic"
    assert paired_compute_overlap(((0, 8), (4, 10)), ((3, 7), (9, 12))) == pytest.approx(5 / 7)


def test_directional_dram_uses_admitted_service_and_runs():
    hw = resolve_hardware_env("Ascend910B4")
    program = _MatrixLeaf().build_program(_kernel(), hw)
    read = DirectionalHbmAccess(0, "read", 4096, 4096, 3072, 1024, 512, 1024, "mte2_aic")
    write = DirectionalHbmAccess(0, "write", 512, 512, 0, 512, 512, 512, "fixpipe", l2_bypass=True)
    stage = LeafStageSpec("tile", ResourceWorkTerms(hbm_read_bytes=50_000), hbm_accesses=(read, write))
    wave = TileWaveSpec(1, (0,), (WavePhaseSpec("body", (stage,), repeat_count=2),), wave_repeats=300)
    program = replace(program, execution_kind="periodic_waves", tile_waves=(wave,))
    traffic = dram_service(program)
    assert (traffic.read_bytes, traffic.write_bytes, traffic.l2_hit_bytes) == (614_400, 307_200, 1_843_200)
    assert dram_service(replace(program, hbm_bus_policy="l2_bypass")).l2_hit_bytes == 0
    assert coupled_hbm_mbu(4000, 2000, 10, 4, 1, 0.5) == pytest.approx(0.25)


def test_qfa_port_layout_survives_abi_lowering():
    port = TensorPortContract("q_descale", "N2TGD", "fp8_e8m0", (1, 4, 8, 2, 2), (1, 4, 8, 2, 2), 128, 128)
    sig, = _abi_ports(({"layout_kind": "N2TGD"},), (port,))
    nd, = _abi_ports(({"layout_kind": "ND"},), (replace(port, storage_format="ND"),))
    assert sig.layout == "N2TGD" and nd.layout == "ND"


def test_full_flashmla_ub_requires_pinned_compiler_flag():
    assert FlashMlaUbAllocation(253_952).bytes_per_aiv == 253_952
    with pytest.raises(ValueError, match="flash_mla_ub_allocation_exceeds_ceiling"):
        FlashMlaUbAllocation(259_264)
    with pytest.raises(ValueError, match="flash_mla_ub_allocation_exceeds_ceiling"):
        FlashMlaUbAllocation(262_144)
    flag = frozenset({"--cce-disable-vf-stack-reserved-ubuf"})
    assert FlashMlaUbAllocation(259_264, flag).bytes_per_aiv == 259_264
    assert FlashMlaUbAllocation(262_144, flag).bytes_per_aiv == 262_144


def test_typed_engine_declares_multicore_units_pool_units_and_ssbuffer():
    hw = resolve_hardware_env("Ascend950DT_9581")
    engine = _typed_engine(hw, ())
    arch = hw.microarch
    for pipe in ("cube", "mte1", "mte2_aic", "fixpipe"):
        assert engine.resources[pipe].units == arch.aic_count
    for pipe in ("vector", "mte2_aiv", "mte3"):
        assert engine.resources[pipe].units == arch.aiv_count
    assert "ssbuffer" in engine.pools and engine.pools["ssbuffer"] > 0
    for pool in ("l1", "l0a", "l0b", "l0c", "ssbuffer"):
        assert engine.pool_units[pool] == arch.aic_count
    assert engine.pool_units["ub"] == arch.aiv_count
    assert engine.pool_units["hbm"] == 1


def test_fixpipe_bytes_in_lstar_and_non_aiv_extended_excluded_from_vec_mfu():
    hw = resolve_hardware_env("Ascend950DT_9581")
    rates = dict(hw.microarch.pipe_rates_per_s)
    op = _kernel()
    base = _MatrixLeaf().build_program(op, hw)
    fixpipe_bytes = rates["fixpipe"] * 50e-6
    fixpipe_only = replace(base, total_work=ResourceWorkTerms(
        fixpipe_bytes=fixpipe_bytes,
        extended=(PipeWorkTerm("mte1", rates["mte1"] * 40e-6, "bytes"),),
    ))
    r_fix = kernel_receipt(op, hw, 0.0, 100.0, fixpipe_only)
    assert r_fix.l_star_us == pytest.approx(50.0)
    assert r_fix.bound_type == "aic"
    assert r_fix.vec_mfu == 0.0

    with_aiv = replace(base, total_work=ResourceWorkTerms(
        fixpipe_bytes=fixpipe_bytes,
        extended=(
            PipeWorkTerm("mte1", rates["mte1"] * 40e-6, "bytes"),
            PipeWorkTerm("reg_alu_lanes", rates["reg_alu_lanes"] * 20e-6, "lanes"),
        ),
    ))
    r_aiv = kernel_receipt(op, hw, 0.0, 100.0, with_aiv)
    assert r_aiv.vec_mfu == pytest.approx(0.2)


def test_coupled_directional_hbm_resource_cut_and_step_law1_violation():
    hw = resolve_hardware_env("Ascend950DT_9581")
    arch = hw.microarch
    base = _MatrixLeaf().build_program(_kernel(), hw)
    r_bytes = round(arch.hbm_read_gbps * 1e9 * 100e-6)
    w_bytes = round(arch.hbm_write_gbps * 1e9 * 100e-6)
    op_r = _kernel()
    op_w = replace(_kernel(), occurrence_key=(0, 0, 0, "write_op"))
    p_r = replace(base, stages=(LeafStageSpec("r", ResourceWorkTerms(hbm_read_bytes=r_bytes)),),
                  hbm_bus_policy="coupled_directional")
    p_w = replace(base, stages=(LeafStageSpec("w", ResourceWorkTerms(hbm_write_bytes=w_bytes)),),
                  hbm_bus_policy="coupled_directional")
    rec_r = kernel_receipt(op_r, hw, 0.0, 120.0, p_r)
    rec_w = kernel_receipt(op_w, hw, 0.0, 120.0, p_w)
    step = StepSummaryMetrics(250.0, 0, 0, 0, 0, 0, 1, None, None, 0, 0)
    metrics = step_roofline(step, (rec_r, rec_w), hw, scalar_ranks=frozenset(),
                            resource_cut_us=100.0, critical_path_us=100.0)
    expected_coupled = 100.0 * (1.0 + arch.hbm_rw_alpha)
    assert metrics.l_star_resource_cut_us == pytest.approx(expected_coupled, rel=1e-5)
    assert metrics.l_star_step_us == pytest.approx(expected_coupled, rel=1e-5)

    bad_step = StepSummaryMetrics(expected_coupled - 5.0, 0, 0, 0, 0, 0, 1, None, None, 0, 0)
    with pytest.raises(ModelingError, match="law1_step_conservation_violated"):
        step_roofline(bad_step, (rec_r, rec_w), hw, scalar_ranks=frozenset(),
                      resource_cut_us=100.0, critical_path_us=100.0)
