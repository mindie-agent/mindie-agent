# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Zero-mock tests for MLA sibling ordering, C8KV rotary split, and QSA row stores."""
from __future__ import annotations

from collections import Counter

from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
)


def _eval_plan(
    model: str, sku: str, options: dict[str, object], *, sequences: int = 4,
) -> PhysicalKernelPlan:
    tp = int(options.get("tp", 1)) if isinstance(options.get("tp"), int) else 1
    dp = int(options.get("dp", 1)) if isinstance(options.get("dp"), int) else 1
    ep = int(options.get("ep", 1)) if isinstance(options.get("ep"), int) else 1
    layers = options.get("layers")
    quant = options.get("quant")
    kv_dtype = options.get("kv_cache_dtype")
    idx_dtype = options.get("indexer_kv_dtype")
    stack_pin = options.get("stack_version")
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp * dp, ep, 1)),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin=stack_pin if isinstance(stack_pin, str) else UNSET),
        opt=OptimizationSpec(
            quant=quant if isinstance(quant, str) else UNSET,
            kv_cache_dtype=kv_dtype if isinstance(kv_dtype, str) else UNSET,
            indexer_kv_dtype=idx_dtype if isinstance(idx_dtype, str) else UNSET,
        ),
        expert=ExpertOverrides(layers=layers if isinstance(layers, int) else UNSET),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=sequences, ctx=4096))
    compiled = compile_logical_step(step)
    compiled.physical_plan.validate_executable_abis()
    return compiled.physical_plan


def test_mla_sibling_order_and_c8kv_rotary_split() -> None:
    dsv41 = _eval_plan("deepseek-v4.1-flash", "Ascend950DT_9582", {"tp": 1, "dp": 4, "ep": 4, "layers": 4, "quant": "w8a8_dynamic", "stack_version": "v0.34.0rc1@f76408ca"}, sequences=8)
    ops41 = [k.occurrence_key[3] for k in dsv41.kernels_by_rank[0][1]]
    # v0.34 dsa_v41._preprocess normalizes Q before _project_kv, then rotates Q
    # after KV RoPE. _multistream_qkv preserves both dependencies with events.
    assert (
        ops41.index("s0.l0.q_norm") < ops41.index("s0.l0.kv_norm")
        < ops41.index("s0.l0.kv_rotary") < ops41.index("s0.l0.q_rotary")
    )

    dsv32 = _eval_plan("deepseek-v3.2", "Ascend910_9382", {"tp": 4, "dp": 1, "ep": 4, "layers": 4, "quant": "w8a8_dynamic", "stack_version": "nightly-main@a28bbccfd"})
    ops32 = [k.occurrence_key[3] for k in dsv32.kernels_by_rank[0][1]]
    assert ops32.index("s0.l0.index_norm.affine.before.output.0") < ops32.index("s0.l0.index_weights.affine.before.output.0")

    glm52 = _eval_plan("glm-5.2", "Ascend910_9362", {"tp": 4, "dp": 1, "ep": 4, "layers": 4, "quant": "w8a8c8", "kv_cache_dtype": "int8", "indexer_kv_dtype": "int8", "stack_version": "nightly-main@a28bbccfd"})
    ropes = [k for k in glm52.kernels_by_rank[0][1] if k.occurrence_key[3].startswith("s0.l0.") and "InterleaveRope" in k.abi_binding.device_kernel_expansion]
    # Nightly sfa_v1 applies the KV rotation in the KV-cache branch before
    # rotating the expanded query. Distinguish the siblings by their sources.
    assert [k.input_ports[0].producer_op_id for k in ropes] == ["s0.l0.qkv_a_proj", "s0.l0.q_b"]
    assert [tuple(k.input_ports[0].logical_shape) for k in ropes] == [(4, 1, 1, 64), (4, 16, 1, 64)]
    assert [tuple(k.output_ports[0].logical_shape) for k in ropes] == [(4, 1, 1, 64), (4, 16, 1, 64)]


def test_qsa_four_plane_row_stores_capability_gated() -> None:
    rc1 = _eval_plan("qwen3.8-flash-next", "Ascend910_9362", {"tp": 4, "dp": 1, "ep": 4, "layers": 4, "quant": "bf16", "stack_version": "v0.34.0rc1@f76408ca"})
    trkc = _eval_plan("qwen4-35b-a3b", "Ascend910_9362", {"tp": 4, "dp": 1, "ep": 4, "layers": 4, "quant": "bf16", "stack_version": "qwen4-35b-a3b@cd01a021"})
    # Both shipping profiles enable split BF16 stores. Check each plane
    # independently so a duplicated launch cannot mask an omitted store.
    for plan in (rc1, trkc):
        launches = Counter(
            k.occurrence_key[-1] for k in plan.kernels_by_rank[0][1]
            for symbol in k.abi_binding.device_kernel_expansion if symbol == "_store_qsa_rows_kernel"
        )
        assert launches == Counter({
            "s0.l3.kv_cache_store_k": 1, "s0.l3.kv_cache_store": 1,
            "s0.l3.index_cache_store_raw": 1, "s0.l3.index_cache_store": 1,
        })
