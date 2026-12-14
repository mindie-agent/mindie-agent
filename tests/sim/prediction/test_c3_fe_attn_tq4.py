# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""End-to-end MLA producer identities through native multi-result contractions."""

from __future__ import annotations

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3, _A5 = "Ascend910_9382", "Ascend950DT_9582"


@pytest.mark.tier0
@pytest.mark.parametrize("pin", [StackReleasePin.ASCEND_V0340RC1, StackReleasePin.ASCEND_NIGHTLY])
def test_packed_sparse_attention_and_index_q_use_distinct_prolog_results(pin: StackReleasePin) -> None:
    case = compose_case("kimi-k3.1", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "quant": "mxfp8_mxfp4",
        "stack_version": pin.value, "tp": 2, "ep": 2,
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", sequences=1, context=16, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        by_id = {k.occurrence_key[-1]: k for k in kernels}
        attention = by_id["s0.l3.latent_attention_batch"]
        index_q = by_id["s0.l3.index_q"]
        prolog = by_id["s0.l3.mla_prolog.native"]
        query, latent, cache, indices = attention.input_ports
        projection, scales, weight = index_q.input_ports
        assert indices.dtype == DTypeCode.INT32
        assert query.dtype == DTypeCode.BF16 and query.logical_shape == (1, 48, 512)
        assert latent.logical_shape == (1, 512) and cache.dtype == DTypeCode.FP8_E4M3
        assert projection.dtype == DTypeCode.FP8_E4M3 and projection.logical_shape == (1, 1536)
        assert weight.logical_shape[-1] == projection.logical_shape[-1]
        assert scales.dtype == DTypeCode.FP8_E8M0 and scales.logical_shape == (1, 24, 2)
        published = {p.port_name: p for p in prolog.output_ports}
        consumers = (projection, scales, query, latent, cache)
        assert len({p.producer_port_name for p in consumers}) == len(consumers)
        for p in consumers:
            assert p.producer_op_id == prolog.occurrence_key[-1]
            output = published[p.producer_port_name]
            assert (output.dtype, output.logical_shape) == (p.dtype, p.logical_shape)


@pytest.mark.tier0
@pytest.mark.parametrize(("sku", "quant"), [(_A3, "bf16"), (_A5, "w8a8_dynamic")])
def test_mla_batched_projection_preserves_independent_head_batches(sku: str, quant: str) -> None:
    case = compose_case("deepseek-v3.2", sku, options={
        "admission_mode": _PROBE, "layers": 1, "quant": quant, "tp": 4,
        "stack_version": StackReleasePin.ASCEND_V0340RC1.value, "graph_capture_mode": "none",
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", sequences=3, context=32, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        bmm = [k for k in kernels if k.abi_binding.implementation_id == "torch_npu.npu_transpose_batchmatmul"]
        assert bmm
        for k in bmm:
            spec = k.spec
            assert isinstance(spec, MatrixKernelSpec)
            x, weight = k.input_ports[:2]
            assert (spec.batch_groups, spec.m) == (32, 3)
            assert not spec.transpose_b
            assert x.logical_shape == (spec.m, spec.batch_groups, spec.k)
            assert weight.logical_shape == (spec.batch_groups, spec.k, spec.n)
            assert weight.payload_bytes == spec.batch_groups * spec.k * spec.n * 2
            assert k.output_ports[0].logical_shape == (spec.m, spec.batch_groups, spec.n)
            program = spine.lower_kernel(k, plan.hardware_env).source
            assert sum(flops for _, flops in program.total_work.aic_flops) == 2 * spec.batch_groups * spec.padded_m * spec.n * spec.k
            assert sum(flops for _, flops in program.useful_flops.value) == 2 * spec.batch_groups * spec.m * spec.n * spec.k


@pytest.mark.tier0
@pytest.mark.parametrize(("tp", "pin"), [(2, StackReleasePin.ASCEND_V0340RC1), (4, StackReleasePin.ASCEND_NIGHTLY)])
def test_static_sfa_publishes_five_native_values_and_two_distinct_caches(tp: int, pin: StackReleasePin) -> None:
    case = compose_case("deepseek-v3.2", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "quant": "w8a8", "tp": tp,
        "stack_version": pin.value, "graph_capture_mode": "none",
    })
    spine = CanonicalOriginSpine(case)
    rows, heads = 3, 128 // tp
    inv = spine.resolve_invocation(StepRequest("decode", sequences=rows, context=32, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    for _, kernels in plan.kernels_by_rank:
        by_id = {k.occurrence_key[-1]: k for k in kernels}
        node = by_id["s0.l0.mla_prolog.native"]
        assert node.abi_binding.aclnn_symbol == "aclnnMlaPreprocess"
        inputs, outputs = node.abi_binding.project_launch_ports(node.input_ports, node.output_ports)
        assert (len(inputs), len(outputs)) == (23, 5)
        assert inputs[3].storage_format == inputs[16].storage_format == "FRACTAL_NZ"
        assert inputs[3].physical_shape == (1, 224, 2112, 32)
        assert inputs[16].physical_shape == (1, 48, heads * 192, 32)
        assert inputs[18].physical_shape == (heads, 128, 512)
        assert inputs[10:12] == inputs[12:14]
        assert inputs[19].physical_shape == (2112,) and inputs[20].physical_shape == (heads * 192,)
        assert inputs[19].dtype == inputs[20].dtype == DTypeCode.FP32
        assert inputs[1].dtype == inputs[7].dtype == DTypeCode.BF16
        assert [p.physical_shape for p in outputs] == [
            (rows, heads, 512), (rows, 1, 512), (rows, heads, 64), (rows, 1, 64), (rows, 1536),
        ]
        attn = by_id["s0.l0.latent_attention_batch"]
        assert {p.producer_port_name for p in attn.input_ports if p.producer_op_id == node.occurrence_key[-1]} == {
            "q_out", "q_rope_out", "kv_cache_out", "kr_cache_out",
        }
        index_input = by_id["s0.l0.index_q.quantize"].input_ports[0]
        assert index_input.producer_op_id == node.occurrence_key[-1]
        assert index_input.producer_port_name == "norm" and index_input.logical_shape == (rows, 1536)
        work = spine.lower_kernel(node, plan.hardware_env).source
        touched = {
            a.operand_port.value.value for stage, _ in work.stage_runs()
            for a in stage.hbm_accesses if a.operand_port.present
        }
        assert {"wdqkv", "wuq", "wuk", "descale_0", "descale_1", "bias_0", "bias_1", "norm"} <= touched


@pytest.mark.tier0
def test_static_sparse_checkpoint_keeps_unquantized_indexer_when_ascend950_omits_mlapo() -> None:
    case = compose_case("Eco-Tech/DeepSeek-V3.2-w8a8-mtp-QuaRot", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "stack_version": StackReleasePin.ASCEND_V0340RC1.value,
    })
    assert case.model.quant.value.format_for("mla.q_b") == "int8"
    assert case.model.quant.value.format_for("indexer.wq") == "bf16"
    assert "mla_prolog" not in case.runtime.kernels["lowerings"]
