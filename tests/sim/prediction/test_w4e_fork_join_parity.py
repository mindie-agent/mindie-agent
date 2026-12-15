# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock fork/join parity tests for Kimi-K3.1 and DeepSeek-V4-Flash aux streams."""
from __future__ import annotations

import pytest
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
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

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
pytestmark = pytest.mark.tier0


def _compile(
    model: str, sku: str, options: dict[str, object], *, tokens: int = 4, context: int = 1024,
) -> tuple[PhysicalKernelOp, ...]:
    tp = int(options.get("tp", 1)) if isinstance(options.get("tp"), int) else 1
    dp = int(options.get("dp", 1)) if isinstance(options.get("dp"), int) else 1
    ep = int(options.get("ep", 1)) if isinstance(options.get("ep"), int) else 1
    sp = options.get("sp")
    se_dp = options.get("enable_shared_expert_dp")
    layers = options.get("layers")
    quant = options.get("quant")
    kv_dtype = options.get("kv_cache_dtype")
    idx_dtype = options.get("indexer_kv_dtype")
    mso = options.get("multistream_overlap_shared_expert")
    flashcomm1 = options.get("enable_flashcomm1")
    stack_pin = options.get("stack_version")
    raw_cap = options.get("graph_capture_mode")
    graph_capture = "full_decode_only" if raw_cap == "decode_only_graph_capture" else UNSET
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp * dp, ep, 1)),
        parallel=ParallelSpec(
            tp=tp,
            dp=dp,
            ep=ep,
            sp=sp if isinstance(sp, bool) else UNSET,
            shared_expert_dp=se_dp if isinstance(se_dp, bool) else UNSET,
        ),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin=stack_pin if isinstance(stack_pin, str) else UNSET),
        opt=OptimizationSpec(
            quant=quant if isinstance(quant, str) else UNSET,
            kv_cache_dtype=kv_dtype if isinstance(kv_dtype, str) else UNSET,
            indexer_kv_dtype=idx_dtype if isinstance(idx_dtype, str) else UNSET,
            multistream_shared_expert=mso if isinstance(mso, bool) else UNSET,
            flashcomm1=flashcomm1 if isinstance(flashcomm1, bool) else UNSET,
            graph_capture=graph_capture,
        ),
        expert=ExpertOverrides(layers=layers if isinstance(layers, int) else UNSET),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=tokens, ctx=context))
    comp = compile_logical_step(step)
    comp.physical_plan.validate_executable_abis()
    assert comp.physical_plan.verify_work_conservation().value.is_clean
    return dict(comp.physical_plan.kernels_by_rank)[0]


def _events(kernel: PhysicalKernelOp) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not kernel.stream_overlap.present:
        return (), ()
    ov = kernel.stream_overlap.value
    return tuple(e.event_id for e in ov.signal_events), tuple(e.event_id for e in ov.wait_events)


def test_kimi_k31_a3_c8kv_mso_indexer_aux_uses_dataflow_consumers() -> None:
    kernels = _compile(
        "kimi-k3.1", _A3,
        {
            "tp": 4, "dp": 1, "ep": 4, "layers": 4, "quant": "bf16", "kv_cache_dtype": "int8",
            "indexer_kv_dtype": "int8", "multistream_overlap_shared_expert": True,
            "enable_flashcomm1": True, "sp": True, "enable_shared_expert_dp": True,
            "graph_capture_mode": "decode_only_graph_capture", "stack_version": "nightly-main@a28bbccfd",
        },
        tokens=1, context=4096,
    )
    oids = [k.source_logical_ids[0] for k in kernels if k.source_logical_ids]
    assert oids.index("s0.l3.index_query_quantize") < oids.index("s0.l3.index_cache_store")
    index_q = [k for k in kernels if k.source_logical_ids and k.source_logical_ids[0].endswith(".index_q")]
    assert index_q
    for kernel in index_q:
        sigs, _ = _events(kernel)
        # Same-stream producer of index_query_hadamard: no cross-stream signal to index_quant_lightning.
        assert not sigs


def test_kimi_k31_a5_kda_as_strided_preserves_quantize_wait_event() -> None:
    kernels = _compile(
        "kimi-k3.1", _A5,
        {
            "tp": 4, "dp": 1, "ep": 4, "layers": 4, "quant": "w4a8_mxfp", "kv_cache_dtype": "bf16",
            "sp": True, "graph_capture_mode": "decode_only_graph_capture", "stack_version": "nightly-main@a28bbccfd",
        },
        tokens=4, context=528,
    )
    as_strided = [k for k in kernels if "AsStrided" in k.abi_binding.device_kernel_expansion]
    assert as_strided
    for kernel in as_strided:
        _, waits = _events(kernel)
        assert any(w.endswith(".linear_qkv.quantize") for w in waits)


def test_dsv4_flash_tp8_single_group_output_and_dsa_kv_stream_join() -> None:
    kernels = _compile(
        "deepseek-v4-flash", _A3,
        {
            "tp": 8, "dp": 1, "ep": 8, "layers": 4, "quant": "bf16", "kv_cache_dtype": "bf16",
            "graph_capture_mode": "decode_only_graph_capture", "stack_version": "v0.34.0rc1@f76408ca",
        },
        tokens=1, context=4096,
    )
    # Single-group eff_groups==1 lowers to MatMulV2 rather than TransposeBatchMatMul.
    assert not any("TransposeBatchMatMul" in k.abi_binding.device_kernel_expansion for k in kernels)
    # index_weights_fp16 Cast stays on stream 0 (never collides with next-layer kv_a on dsa_kv_stream).
    idx_w_fp16 = [k for k in kernels if k.source_logical_ids and k.source_logical_ids[0].endswith(".index_weights_fp16")]
    assert idx_w_fp16 and all(k.stream_id == 0 for k in idx_w_fp16)
    # kv_cache_store joins on output_inverse_rotary rather than wo_a.
    inv_rot = [k for k in kernels if k.source_logical_ids and k.source_logical_ids[0].endswith(".output_inverse_rotary")]
    assert inv_rot and all(any(w.endswith(".kv_cache_store") for w in _events(k)[1]) for k in inv_rot)
    grp_a = [k for k in kernels if k.source_logical_ids and k.source_logical_ids[0].endswith(".wo_a")]
    assert grp_a and all(not any(w.endswith(".kv_cache_store") for w in _events(k)[1]) for k in grp_a)
