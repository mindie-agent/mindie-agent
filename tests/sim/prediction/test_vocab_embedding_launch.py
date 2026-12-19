# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Vocabulary-parallel lookup, row masking and reduction on the real SSA spine."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.profiler.reconcile.ingest import read_kernel_details
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.catalog.weight_terms import vocab_parallel_rows
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec.requests import DecodeRequest, PrefillRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    WorkloadSpec,
)
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids

_RC, _NIGHTLY = StackReleasePin.ASCEND_V0340RC1, StackReleasePin.ASCEND_NIGHTLY
_A2, _A3, _A5 = "Ascend910B4", "Ascend910_9382", "Ascend950DT_9582"


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("sku", "pin", "tp", "quant", "phase", "rows", "lookup_launches"),
    [
        (_A3, _RC, 1, "bf16", "decode", 1, ("GatherV2",)),
        (_A2, _RC, 2, "bf16", "decode", 3, ("IndexCheck", "Index")),
        (_A3, _RC, 2, "bf16", "prefill", 17, ("GatherV2",)),
        (_A3, _RC, 8, "w4a8_dynamic", "decode", 1, ("GatherV2",)),
        (_A5, _NIGHTLY, 4, "w8a8", "decode", 3, ("Embedding",)),
        (_A5, _RC, 4, "mxfp8", "prefill", 129, ("GatherV2",)),
    ],
)
def test_standard_vocab_lookup_mask_and_sum(
    sku: str, pin: StackReleasePin, tp: int, quant: str,
    phase: Literal["prefill", "decode"], rows: int, lookup_launches: tuple[str, ...],
) -> None:
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku=sku, num_devices=tp),
        parallel=ParallelSpec(tp=tp),
        env=RuntimeEnv(stack_pin=pin.value),
        opt=OptimizationSpec(quant=quant, graph_capture="eager"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(
        scenario,
        PrefillRequest(bs=1, prompt_len=rows) if phase == "prefill" else DecodeRequest(bs=rows, ctx=32),
    )
    compiled = compile_logical_step(step)
    case = compiled.build_result.deployment.as_case()
    spine = CanonicalOriginSpine(case)
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        names = [op.occurrence_key[-1] for op in kernels]
        start = names.index("embedding")
        lookup = kernels[start]
        assert lookup.abi_binding.device_kernel_expansion == lookup_launches
        if tp == 1:
            assert "embedding.mask" not in names
            assert "embedding_allreduce" not in names
            continue
        if sku == _A5:
            assert names[start:start + 4] == [
                "embedding", "embedding.mask", "embedding_allreduce.aicpu_comm", "embedding_allreduce",
            ]
            assert names.count("embedding.mask") == 1
            masked, aicpu_launch, reduction = kernels[start + 1:start + 4]
            assert aicpu_launch.abi_binding.device_kernel_expansion == ("HcclLaunchAicpuKernel",)
            expected_allreduce = ("hcom_allReduce_AicpuKernel",)
        else:
            assert names[start:start + 3] == ["embedding", "embedding.mask", "embedding_allreduce"]
            assert names.count("embedding.mask") == 1
            masked, reduction = kernels[start + 1:start + 3]
            expected_allreduce = ("hcom_allReduce_",)
        assert masked.abi_binding.aclnn_symbol == symbols.InplaceMaskedFillScalar
        assert masked.abi_binding.device_kernel_expansion == ("MaskedFill",)
        assert reduction.abi_binding.device_kernel_expansion == expected_allreduce
        assert masked.data_deps == ("embedding",)
        assert reduction.data_deps == ("embedding.mask",)
        payload, mask, scalar = masked.input_ports
        assert payload.producer_op_id == "embedding"
        assert reduction.input_ports[0].producer_op_id == "embedding.mask"
        assert payload.dtype == lookup.output_ports[0].dtype == scalar.dtype == DTypeCode.BF16
        assert mask.dtype == DTypeCode.BOOL and mask.logical_shape == (rows, 1)
        assert mask.payload_bytes == rows and scalar.logical_shape == ()
        assert payload.logical_shape == masked.output_ports[0].logical_shape == (rows, case.model.hidden_size)
        algebra = masked.semantics.value
        assert isinstance(algebra, VectorSemantics)
        broadcast, select = algebra.terms
        assert (broadcast.operation, broadcast.operands) == ("expand", ("mask",))
        assert (select.operation, select.operands) == ("where", (broadcast.result, 0, "self"))
        assert spine.lower_kernel(masked, plan.hardware_env).source.stages


@pytest.mark.tier0
def test_graph_bucket_preserves_lookup_and_mask_row_domain() -> None:
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku=_A3, num_devices=2),
        parallel=ParallelSpec(tp=2),
        env=RuntimeEnv(stack_pin=_RC.value),
        opt=OptimizationSpec(quant="bf16", graph_capture="full"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=3, ctx=32)))
    case = compiled.build_result.deployment.as_case()
    graph = compiled.verified_program.graph
    for _, nodes in graph.nodes_by_rank:
        by_id = {n.op_id: n for n in nodes}
        lookup, masked, reduced = (by_id[k] for k in ("embedding", "embedding.mask", "embedding_allreduce"))
        assert lookup.ports.tensor_inputs[0].shape == Slot.of((4,))
        assert lookup.ports.tensor_inputs[0].dtype == Slot.of(DTypeCode.INT64)
        assert masked.ports.tensor_inputs[1].shape == Slot.of((4, 1))
        for node in (lookup, masked, reduced):
            assert node.logical_outputs[0].shape == (4, case.model.hidden_size)


@pytest.mark.tier0
@pytest.mark.parametrize("tp", [1, 2])
def test_exchange_masks_all_padded_rows_before_scattering_local_rows(tp: int) -> None:
    spec = SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=HardwareTarget(sku=_A5, num_devices=2 * tp),
        parallel=ParallelSpec(tp=tp, dp=2, ep=1, scoped_tp=(("embedding_tp", 2),)),
        env=RuntimeEnv(stack_pin=_RC.value),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=WorkloadSpec(max_num_batched_tokens=32),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=32)))
    case = compiled.build_result.deployment.as_case()
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        lookup, masked, scatter = (by_id[key] for key in ("embedding", "embedding.mask", "embedding_vocab_scatter"))
        weight, ids = lookup.input_ports[:2]
        assert weight.logical_shape == (vocab_parallel_rows(case.model.vocab_size, 2 * tp), case.model.hidden_size)
        assert ids.dtype == DTypeCode.INT64 and ids.logical_shape == (64,)
        convert = by_id[ids.producer_op_id]
        assert convert.input_ports[0].producer_op_id == "embedding_vocab_gather"
        assert convert.input_ports[0].dtype == DTypeCode.INT32
        assert masked.input_ports[1].logical_shape == (64, 1)
        assert masked.input_ports[0].producer_op_id == "embedding"
        assert scatter.input_ports[0].producer_op_id == "embedding.mask"
        assert scatter.output_ports[0].logical_shape == (32, case.model.hidden_size)
        if tp == 1:
            assert "embedding_allreduce" not in by_id
        else:
            reduction = by_id["embedding_allreduce"]
            assert reduction.input_ports[0].producer_op_id == "embedding_vocab_scatter"
            assert reduction.input_ports[0].logical_shape == (1, case.model.hidden_size)


@pytest.mark.tier0
@pytest.mark.parametrize("arch", ["A2", "A3", "A5"])
def test_vocab_mask_scalar_abi_preserves_payload_and_requires_bool(arch: str) -> None:
    registry = default_abi_registry()
    for dtype in ("bf16", "fp16"):
        (entry,) = registry.lookup(
            symbols.InplaceMaskedFillScalar, arch, version=Slot.of("9.3.0"),
            dtype_tuple=Slot.of((dtype, "bool")),
        )
        index = entry.dtype_tuple.index((f"self:{dtype}:ND:dense::none", "mask:bool:ND:dense::none"))
        assert entry.allowed_output_tuples[index] == (f"self:{dtype}:ND",)
        assert not registry.lookup(symbols.InplaceMaskedFillScalar, arch, dtype_tuple=Slot.of((dtype, "int32")))


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned NPU")
def test_live_vocab_shard_lookup_then_zero_nonlocal_rows(tmp_path: Path) -> None:
    """Profile one shard with both local and nonlocal IDs on the assigned die."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    ordinal = torch.npu.current_device()
    device = torch.device("npu", ordinal)
    arch = resolve_hardware_env(torch.npu.get_device_name(ordinal)).soc_arch
    ids = torch.tensor([3, 4, 6, 7, 8, 4], dtype=torch.int64)
    local = (ids >= 4) & (ids < 8)
    indices = torch.where(local, ids - 4, 0).to(device)
    mask = (~local).unsqueeze(-1).to(device)
    weights = torch.arange(1, 5, dtype=torch.float32).unsqueeze(1).expand(4, 64).contiguous()
    tables = [weights.to(device=device, dtype=dt) for dt in (torch.bfloat16, torch.float16)]
    for table in tables:
        torch.nn.functional.embedding(indices, table).masked_fill_(mask, 0)
    torch.npu.synchronize()
    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(tmp_path)),
    ) as capture:
        outputs = [torch.nn.functional.embedding(indices, table).masked_fill_(mask, 0) for table in tables]
        torch.npu.synchronize()
        capture.step()
    expected = torch.tensor([0, 1, 3, 4, 0, 1], dtype=torch.float32).unsqueeze(1).expand(-1, 64)
    for result in outputs:
        torch.testing.assert_close(result.cpu().float(), expected, atol=0, rtol=0)
    (details,) = tmp_path.rglob("kernel_details.csv")
    lookup = "Embedding" if arch == "A5" else "GatherV2"
    assert tuple(row.kernel_type for row in read_kernel_details(details)) == (lookup, "MaskedFill") * len(tables)
