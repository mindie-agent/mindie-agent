# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Keep Engram placement consistent from scenario resolution to HBM admission."""
from __future__ import annotations

import os

import pytest
from mindie_agent.sim.catalog.weights import stage_parameter_placement_table
from mindie_agent.sim.cli.commands import run_sweep
from mindie_agent.sim.cli.parser import parse_cli_args
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.resolve import compute_resident_memory, resolve_scenario, resolve_step
from mindie_agent.sim.resolve.case_input import case_request_to_resolved_step
from mindie_agent.sim.resolve.deployment import deployment_primitives, resolve_deployment
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    ParallelSpec,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError


def test_ep8_engram_offload_moves_only_the_tables() -> None:
    spec = SimulationSpec(
        model="deepseek-v4.1-flash",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=8, ranks_per_node=8),
        parallel=ParallelSpec(tp=1, dp=8, ep=8, pp=1),
        speculation=SpeculationSpec(method="dspark", proposal_tokens=3, acceptance_length=3.25),
        workload=WorkloadSpec(prompt_tokens=131072, output_tokens=1024, max_model_len=132096, concurrency=16),
        admission_tier="structural_probe",
    )
    device = resolve_scenario(spec.with_opt(engram_cpu_offload=False))
    host = resolve_scenario(spec.with_opt(engram_cpu_offload=True))
    default = resolve_scenario(spec)
    assert default.weight_layout == host.weight_layout
    table = resolve_deployment(device).contract.model.engram.value
    shard_bytes = table.table_storage_bytes(node_rows=Slot.of(8))
    assert compute_resident_memory(device).weights_bytes - compute_resident_memory(host).weights_bytes == shard_bytes

    for scenario, offloaded in ((device, False), (host, True), (default, True)):
        deployment = resolve_deployment(scenario)
        case = deployment.as_case()
        assert case.runtime.engram_cpu_offload is offloaded
        assert case.runtime.model_runner_v2 == resolve_deployment(device).runtime.model_runner_v2
        options = deployment.contract.stack_options
        assert dict(options.effective_mechanisms)["engram_cpu_offload"] is offloaded
        requested = dict(options.requested_mechanisms)
        field, = (entry for entry in scenario.receipt.resolved_fields if entry.field_path == "opt.engram_cpu_offload")
        assert field.value == str(offloaded)
        if scenario is default:
            assert field.source == "stack_rule" and "engram_cpu_offload" not in requested
        else:
            assert field.source == "explicit_caller" and requested["engram_cpu_offload"] is offloaded
        request = StepRequest("decode", tokens=1, context=128, sequences=1)
        rebound = case_request_to_resolved_step(case, request).scenario
        assert resolve_deployment(rebound).runtime.engram_cpu_offload is offloaded
        memory = Memory(case, workspace_tokens=8)
        ledger = memory.ledger_from_receipt(memory.resident_memory_receipt(
            sequence_tokens=131076, batch_per_dp=2, query_tokens=4,
        ))
        assert ledger.fits_hbm is offloaded
        assert len(ledger.dies) == 8
        placements = stage_parameter_placement_table(
            case.model, case.runtime.parallel, case.machine.ranks_per_node, runtime=Slot.of(case.runtime),
        )
        # Eight rank views map the same NUMA backing on the host.
        assert placements.host_ddr_bytes_total() == (table.table_storage_bytes() if offloaded else 0)
        for die in ledger.dies:
            assert die.weights.engram_weight_hbm_bytes == (0 if offloaded else shard_bytes)
            assert die.weights.engram_weight_host_bytes == (table.table_storage_bytes() if offloaded else 0)


@pytest.mark.parametrize("setting", ["unset", "false", "true"])
def test_engram_physical_lookup_matches_the_sealed_ledger(setting: str) -> None:
    spec = SimulationSpec(
        model="deepseek-v4.1-flash",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2, ranks_per_node=2),
        parallel=ParallelSpec(tp=1, dp=2, ep=2),
        expert=ExpertOverrides(layers=2), admission_tier="structural_probe",
    )
    offloaded = setting != "false"
    if setting != "unset":
        spec = spec.with_opt(engram_cpu_offload=offloaded)
    scenario = resolve_scenario(spec)
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=2, ctx=128)))
    plan = compiled.physical_plan
    assert plan.verify_work_conservation().value.is_clean
    ledger = plan.execution_envelope.value.capacity_state.resident_baseline.value
    assert ledger.offload_policy.engram_cpu_offload is offloaded
    assert plan.feature_plan.value.serving.offload_policy.engram_cpu_offload is offloaded
    abi = compiled.verified_program.graph.checkpoint_quant.cache_state_abi
    assert abi.engram_residency == ("host_uva" if offloaded else "hbm")
    spine = CanonicalOriginSpine.from_deployment(compiled.build_result.deployment, deployment_primitives(scenario))
    table = scenario.model_spec.engram.value.tables[0]
    for _, ops in plan.kernels_by_rank:
        kernels = {op.occurrence_key[-1]: op for op in ops}
        if offloaded:
            host = kernels["s0.l1.engram_host_t0"]
            assert host.abi_binding.aclnn_symbol == "_engram_host_uva_gather_dequant_kernel"
            assert "s0.l1.engram_gather_t0" not in kernels
            assert "s0.l1.engram_response_t0" not in kernels
            assert kernels["s0.l1.engram_ids_t0"].family != "allgather"
            continue
        assert "s0.l1.engram_host_t0" not in kernels
        exchange = kernels["s0.l1.engram_ids_t0"]
        assert exchange.abi_binding.aclnn_symbol == "HcclAllGather"
        assert exchange.output_ports[0].dtype is DTypeCode.INT64
        assert kernels["s0.l1.engram_response_t0"].abi_binding.aclnn_symbol == "HcclAlltoAll"
        lookup = kernels["s0.l1.engram_gather_t0"]
        assert lookup.abi_binding.aclnn_symbol == "_engram_int8_gather_dequant_kernel"
        weight, ids = lookup.input_ports
        assert weight.dtype is DTypeCode.BF16
        assert weight.logical_shape == ((table.rows + 1) // 2, table.width)
        assert ids.producer_op_id == exchange.occurrence_key[-1]
        rows, width = lookup.output_ports[0].logical_shape
        assert ids.logical_shape == (2 * rows,)
        program = spine.lower_kernel(lookup, plan.hardware_env).source
        reads = [access.logical_bytes for stage, repeats in program.stage_runs() for access in stage.hbm_accesses
                 for _ in range(repeats) if access.direction == "read"]
        assert reads == [rows * width * 2, rows * 8]
        assert program.total_work.hbm_write_bytes == rows * width * 2


def test_engram_offload_requires_tables() -> None:
    spec = SimulationSpec(
        model="qwen3-32b", hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=1),
        admission_tier="structural_probe",
    )
    with pytest.raises(SimDiagnosticError, match="opt.engram_cpu_offload"):
        resolve_scenario(spec.with_opt(engram_cpu_offload=True))
    assert not resolve_deployment(resolve_scenario(spec.with_opt(engram_cpu_offload=False))).runtime.engram_cpu_offload


@pytest.mark.parametrize("offloaded", [False, True])
def test_ple_uses_the_resolved_table_placement(offloaded: bool) -> None:
    spec = SimulationSpec(
        model="qwen4-35b-a3b",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2, ranks_per_node=2),
        parallel=ParallelSpec(tp=2, dp=1, ep=2),
        expert=ExpertOverrides(layers=2), admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec.with_opt(engram_cpu_offload=offloaded))
    table = scenario.model_spec.engram.value
    assert resolve_scenario(spec).weight_layout.engram_cpu_offload
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=128)))
    plan = compiled.physical_plan
    assert plan.verify_work_conservation().value.is_clean
    ledger = plan.execution_envelope.value.capacity_state.resident_baseline.value
    assert ledger.offload_policy.engram_cpu_offload is offloaded
    for die in ledger.dies:
        assert die.weights.engram_weight_hbm_bytes == (0 if offloaded else table.table_storage_bytes(node_rows=Slot.of(2)))
        assert die.weights.engram_weight_host_bytes == (table.table_storage_bytes() if offloaded else 0)
    for _, ops in plan.kernels_by_rank:
        lookup, = (op for op in ops if op.family in {"engram_gather", "engram_rh2d"})
        assert lookup.abi_binding.aclnn_symbol == ("_lookup" if offloaded else "aclnnEmbedding")
        if not offloaded:
            weight, ids = lookup.input_ports
            assert weight.dtype is DTypeCode.BF16 and ids.dtype is DTypeCode.INT64
            assert ids.producer_op_id == "s0.l1.ple_ngram_ids_t0"


def test_sweep_ranks_only_the_engram_placement_that_fits() -> None:
    result = run_sweep(parse_cli_args([
        "sweep", "--model", "deepseek-v4.1-flash", "--hardware", "a5", "--num-devices", "1",
        "--layers", "2", "--mode", "step", "--batch-grid", "1", "--ctx", "128",
        "--override-grid", "opt.engram_cpu_offload=false,true", "--jobs", "1", "--stdout-only",
    ]))
    assert result.exit_code == 0
    points = {point["label"]: point for point in result.payload["points"]}
    device = points["bs=1,opt.engram_cpu_offload=False"]
    host = points["bs=1,opt.engram_cpu_offload=True"]
    assert (device["fits_hbm"], device["status"]) == (False, "infeasible_memory")
    assert (host["fits_hbm"], host["status"]) == (True, "ok")
    assert result.payload["pareto_labels"] == [host["label"]]
    assert result.payload["recommended"] == host["label"]


@pytest.mark.live_npu
@pytest.mark.case_timeout(75)
@pytest.mark.skipif(os.getenv("MINDIE_LIVE_NPU") != "1", reason="requires a leased NPU")
def test_bf16_engram_device_lookup_on_leased_die() -> None:
    """Exercise the unscaled branch, including a strided hash slice and a remote head."""
    assert all(device.isdecimal() for device in os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","))
    import torch
    import torch_npu

    torch_npu.npu.set_device(0)
    from vllm_ascend.ops.triton.engram_lookup import _engram_int8_gather_dequant_kernel

    width = 256
    table = torch.arange(3 * width).reshape(3, width).bfloat16()
    hashes = torch.tensor([[[0, 0, 0, 0], [8, 7, 9, 8]], [[0, 0, 0, 0], [8, 10, 6, 8]]], dtype=torch.int64)
    ids = hashes.to("npu")[:, 1]
    result = torch.empty((2, 2, width), dtype=torch.bfloat16, device="npu")
    _engram_int8_gather_dequant_kernel[(4,)](
        table.to("npu"), None, ids, result, 4, 7, 10, ids.stride(0), WIDTH=width, GROUP=32,
        HEAD_START=1, LOCAL_HEADS=2, PAD_HEADS=2, QUANTIZED=False, MXFP8=False,
    )
    expected = torch.zeros((2, 2, width), dtype=torch.bfloat16)
    expected[0] = table[[0, 2]]
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
