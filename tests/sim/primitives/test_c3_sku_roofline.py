# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Arch22 node widths, Arch35 analytical transfer and launch-to-fabric units."""

import pytest
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env, resolve_runtime_env_semantics
from mindie_agent.sim.hub.roofline import _hbm_times
from mindie_agent.sim.ir.bindings import RuntimeEnvSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    DEFAULT_HCCL_BUFFSIZE_BYTES,
)
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.resolve import resolve_scenario
from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.device_input import validate_hbm_rw_alpha
from mindie_agent.sim.schema.runtime_contracts import RuntimeEnvironmentDeclaration, Software
from mindie_agent.sim.spec import RuntimeEnv
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from mindie_agent.sim.spec.launch import from_launch

_A3_WIDE = "Ascend910_9382"
_DT = "Ascend950DT_9582"
_PR = "Ascend950PR_9579"


@pytest.mark.parametrize(("preset", "width"), [("", 8), ("a3_8p", 8), ("a3_16p", 16), ("a3_superpod", 16)])
def test_a3_explicit_full_node_preserves_native_geometry_and_isolated_links(preset, width):
    hw = resolve_hardware_env(_A3_WIDE, topology_preset=preset)
    assert hw.die_count_per_node == hw.fabric.value.ranks_per_node == width
    assert hw.microarch.value.aic_count == 24
    assert hw.microarch.value.aiv_count == 48
    assert hw.microarch.value.l2_bytes == 192 * 1024**2
    assert hw.observed_clock.value.calibration_clock_mhz == 1800
    p18 = "P18_hccl_collective_band"
    link = "link_bytes_per_s"
    assert hw.primitive_band(p18, link, mode="d2d_intra_package").value == pytest.approx(107.863888629e9)
    assert hw.primitive_band(p18, link, mode="d2d_intra_node").value == pytest.approx(97.1933e9, rel=1e-5)
    assert not hw.primitive_band(p18, link, mode="d2d_inter_node").found


def test_950pr_uses_parent_evidence_with_target_ports_and_local_memory():
    assert not load_primitives(_PR).provenance.calibrated
    parent = resolve_hardware_env(_DT)
    target = resolve_hardware_env(_PR)
    assert target.canonical_sku == _PR
    assert target.primitive_binding.sku_id == _DT
    assert target.tilelang_calibration.value.observed_silicon == _DT
    assert target.calibration_receipt.value.warnings == (f"analytical_primitive_transfer:{_DT}:{_PR}",)
    assert not target.calibration_receipt.value.primitives_applied
    assert target.microarch.value.aic_count == 28
    assert target.microarch.value.aiv_count == 56
    assert target.installed_hbm_bytes == 128 * 1024**3
    assert target.hbm_peak_gbps == target.microarch.value.hbm_read_gbps == 1600
    assert target.microarch.value.hbm_rw_alpha == target.rate_overlay.value.hbm_rw_alpha.value
    assert target.microarch.value.l2_effective_fraction == target.primitive_band(
        "P05_l2_residency_reuse", "l2_effective_fraction"
    ).value
    assert target.l2_service_bytes_per_s == parent.warm_aic_mte2_bw(28).value
    assert target.warm_aic_mte2_bw(28).value == target.l2_service_bytes_per_s
    assert not target.warm_aic_mte2_bw(29).found
    assert not target.cold_aic_hbm_bw(29).found
    assert target.cold_aic_hbm_bw(28).value <= target.rate_overlay.value.hbm_read_bytes_per_s.value
    assert target.primitive_band("P05_l2_residency_reuse", "l2_die_bytes_per_s").value == target.l2_service_bytes_per_s
    for key in ("hbm_read_bytes_per_s", "hbm_write_bytes_per_s", "hbm_rw11_bytes_per_s", "hbm_rw21_bytes_per_s"):
        assert target.primitive_band("P01_datacopy", key).value == pytest.approx(
            parent.primitive_band("P01_datacopy", key).value * 1600 / 4000
        )
    tr = dict(target.rate_overlay.value.rates)
    pr = dict(parent.rate_overlay.value.rates)
    assert tr["hbm_atomic_rmw"] == pytest.approx(pr["hbm_atomic_rmw"] * 1600 / 4000)
    assert tr["mte1_l0a"] == pytest.approx(pr["mte1_l0a"] * 28 / 32)
    assert tr["vector"] == pytest.approx(pr["vector"] * 56 / 64)
    assert not resolve_hardware_env(_PR, mode="disabled").rate_overlay.present
    assert not resolve_hardware_env("Ascend950PR_958b").warm_aic_mte2_bw(1).found
    own = resolve_hardware_env(_PR, primitive_table=Slot.of(load_primitives(_PR)))
    assert not own.warm_aic_mte2_bw(1).found
    assert not own.calibration_receipt.value.warnings


def _env_decl(
    *,
    task_queue_level: int = 2,
    hccl_buffsize_mib: int = 200,
    hccl_buffsize_ep_mib: Slot[int] = EMPTY_SLOT,
    configured_hccl_buffsize_mib: Slot[int] = EMPTY_SLOT,
) -> RuntimeEnvironmentDeclaration:
    return RuntimeEnvironmentDeclaration(
        expansion_mode="",
        stack_expansion_mode="",
        task_queue_level=task_queue_level,
        hccl_buffsize_mib=hccl_buffsize_mib,
        hccl_buffsize_ep_mib=hccl_buffsize_ep_mib,
        hccl_intra_roce_enable=False,
        hccl_intra_pcie_enable=False,
        hccl_algorithms=Slot(),
        hccl_algo_overrides=(),
        allocator_settings="",
        cann_version="9.3",
        configured_hccl_buffsize_mib=configured_hccl_buffsize_mib,
    )


def test_hccl_bytes_agree_across_case_codec_and_fabric():
    runtime = RuntimeEnvSemantics(parse_cann_version("9.3"))
    assert runtime.hccl_buffsize_mib == 200
    assert runtime.effective_buffsize_bytes("tp") == DEFAULT_HCCL_BUFFSIZE_BYTES == 200 * 1024**2
    for case in (
        Software(),
        Software(environment=Slot.of(_env_decl())),
        Software(environment=Slot.of(_env_decl(task_queue_level=1))),
    ):
        assert not case.environment_declaration.configured_hccl_buffsize_mib.present
        assert resolve_runtime_env_semantics(case, "A5").effective_buffsize_bytes("ep") == 200 * 1024**2
    for stack in ("raw_eager", "vllm_ascend"):
        launch_spec, _ = from_launch(
            "vllm serve qwen3-8b --tensor-parallel-size 1",
            hardware=_A3_WIDE,
            overrides={"env.stack": stack},
            admission_tier="structural_probe",
        )
        bridged_case, _, _, _ = bridge_scenario_to_contracts(resolve_scenario(launch_spec))
        assert resolve_runtime_env_semantics(bridged_case.runtime, "A3").hccl_buffsize_mib == 200
    case = Software(
        environment=Slot.of(
            _env_decl(
                hccl_buffsize_mib=1024,
                hccl_buffsize_ep_mib=Slot.of(1536),
                configured_hccl_buffsize_mib=Slot.of(1024),
            )
        )
    )
    assert case.environment_declaration.configured_hccl_buffsize_mib.value == 1024
    runtime = resolve_runtime_env_semantics(case, "A5")
    assert runtime.effective_buffsize_bytes("tp") == 1024**3
    assert runtime.effective_buffsize_bytes("ep") == 1536 * 1024**2
    launch_spec_cfg, _ = from_launch(
        "export HCCL_BUFFSIZE=1024\nexport HCCL_BUFFSIZE_EP=1536\nvllm serve qwen3-8b --tensor-parallel-size 1",
        hardware=_DT,
        admission_tier="structural_probe",
    )
    assert launch_spec_cfg.env.hccl_buffsize_mib == 1024
    assert launch_spec_cfg.env.hccl_buffsize_ep_mib == 1536
    bridged_cfg, _, _, _ = bridge_scenario_to_contracts(resolve_scenario(launch_spec_cfg))
    cfg_rt = resolve_runtime_env_semantics(bridged_cfg.runtime, "A5")
    assert cfg_rt.effective_buffsize_bytes("tp") == 1024**3
    assert cfg_rt.effective_buffsize_bytes("ep") == 1536 * 1024**2


@pytest.mark.parametrize("invalid", [True, -2, 3.5, "none"])
def test_invalid_hccl_size_rejected_at_wire_ingress(invalid):
    with pytest.raises(SimDiagnosticError):
        RuntimeEnv(hccl_buffsize_mib=invalid)  # type: ignore[arg-type]
    with pytest.raises(SimDiagnosticError):
        from_launch(
            f"export HCCL_BUFFSIZE={invalid}\nvllm serve Qwen/Qwen3-8B --tensor-parallel-size 1",
            hardware=_DT,
            admission_tier="structural_probe",
        )


def test_alpha_only_penalizes_overlapped_turnaround():
    alpha = validate_hbm_rw_alpha(1.355)
    assert _hbm_times(2e6, 0, 1000, 500, alpha) == (2, 0, 2)
    assert _hbm_times(0, 1e6, 1000, 500, alpha) == (0, 2, 2)
    assert _hbm_times(2e6, 0.5e6, 1000, 500, alpha) == (2, 1, 2 + alpha)
    assert _hbm_times(1e6, 1e6, 1000, 500, alpha) == (1, 2, 2 + alpha)
    with pytest.raises(ModelingError, match="hbm_rw_alpha_out_of_range"):
        validate_hbm_rw_alpha(2.0001)
