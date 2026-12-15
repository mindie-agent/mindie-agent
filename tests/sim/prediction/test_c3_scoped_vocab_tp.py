# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""RC1 unprefixed input embeddings and explicitly named output heads."""

from __future__ import annotations

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    WorkloadSpec,
)


@pytest.mark.tier0
@pytest.mark.parametrize(("width", "cols"), [(2, 124160), (4, 62080)])
def test_unprefixed_embedding_and_prefixed_head_bind_different_groups(width: int, cols: int) -> None:
    spec = SimulationSpec(
        model="qwen3.8-2.4t-a95b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(
            tp=1, dp=4, ep=4, sp=False, shared_expert_dp=True,
            scoped_tp=(("embedding_tp", width), ("lmhead_tp", width)),
        ),
        env=RuntimeEnv(stack_pin=StackReleasePin.ASCEND_V0340RC1.value),
        opt=OptimizationSpec(
            quant="w8a8_dynamic", graph_capture="full_decode_only", flashcomm1=False, force_eplb=True,
        ),
        workload=WorkloadSpec(
            prompt_tokens=4096, output_tokens=24, concurrency=16, max_model_len=131632,
            max_num_seqs=16, max_num_batched_tokens=8192,
        ),
        expert=ExpertOverrides(layers=1, n_routed_experts=64, num_experts_per_tok=10),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    requested = dict(scenario.parallel.scoped_tp)
    actual = bridge_scenario_to_contracts(scenario)[0].runtime.sharding_overrides
    assert (requested["embedding_tp"], requested["lmhead_tp"]) == (width, width)
    assert (actual.embed_tp_size or 1, actual.lmhead_tp_size) == (1, width)
    plan = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=4, ctx=4108))).physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    assert len(plan.kernels_by_rank) == 4
    for rank, kernels in plan.kernels_by_rank:
        mapped = {op.occurrence_key[-1]: op for op in kernels}
        assert not {"embedding_pad", "embedding.mask", "embedding_vocab_gather", "embedding_vocab_scatter"} & mapped.keys()
        embedding = mapped["embedding"]
        assert embedding.abi_binding.device_kernel_expansion == ("GatherV2",)
        assert [port.logical_shape for port in embedding.input_ports[:2]] == [(248320, 8192), (4,)]
        assert embedding.output_ports[0].logical_shape == (4, 8192)
        gather, head, exchange = (mapped[name] for name in ("logits_hidden_gather", "lm_head", "logits_vocab_gather"))
        start = rank // width * width
        group = tuple(range(start, start + width))
        assert gather.hccl_group.value.ranks == exchange.hccl_group.value.ranks == group
        assert gather.input_ports[0].producer_op_id == "final_norm"
        assert gather.input_ports[0].logical_shape == (4, 8192)
        assert gather.output_ports[0].logical_shape == (4 * width, 8192)
        assert head.abi_binding.device_kernel_expansion == ("MatMulV2",)
        assert head.input_ports[0].producer_op_id == "logits_hidden_gather"
        assert head.input_ports[1].logical_shape == (cols, 8192)
        assert head.input_ports[1].dtype == DTypeCode.BF16
        assert exchange.input_ports[0].producer_op_id == "lm_head"
        assert exchange.input_ports[0].logical_shape == (4 * width, cols)
        assert exchange.output_ports[0].logical_shape == (4, 248320)
        assert not any(k.abi_binding.aclnn_symbol == symbols.QuantBatchMatmulV3 for k in kernels)
        for name in ("s0.l0.expert_down_quant", "s0.l0.expert_down"):
            assert mapped[name].input_ports[0].dtype == DTypeCode.INT8
