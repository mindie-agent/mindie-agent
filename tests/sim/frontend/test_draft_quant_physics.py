# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Quantized draft projections, routed experts and the two MXFP8 KV scale axes."""

from __future__ import annotations

from math import ceil, prod

import mindie_agent.sim as sim
import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.frontend.modes import OpKind
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.op_enums import AccessDirection
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalPort
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.schema.model_types import QuantSpec
from tests.sim._support.modes import DraftOp, ObservedKernel, ObservedPort, ObservedStage

_DRAFT = "draft0.s0.l0."
_BATCH, _CONTEXT = 2, 128


def _compile(
    quant: str | QuantSpec, kv: str, sku: str = "Ascend950DT_9582", *, prefill: bool = False,
) -> tuple[dict[str, PhysicalKernelOp], CanonicalOriginSpine, ResolvedHardwareEnv]:
    spec = sim.SimulationSpec(
        model="qwen3.5-35b-a3b", hardware=sim.HardwareTarget(sku=sku, num_devices=1),
        parallel=sim.ParallelSpec(tp=1, dp=1, ep=1, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=(
            sim.OptimizationSpec(quant=quant, kv_cache_dtype=kv) if isinstance(quant, str)
            else sim.OptimizationSpec(quant_spec=quant, kv_cache_dtype=kv)
        ),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=1),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    request = sim.PrefillRequest(bs=_BATCH, prompt_len=16) if prefill else sim.VerifyRequest(
        bs=_BATCH, ctx=_CONTEXT, proposal_tokens=1, accepted_tokens=1,
    )
    step = sim.resolve_step(scenario, request)
    plan = sim.compile_step(step).physical_plan
    assert plan is not None
    plan.validate_executable_abis()
    kernels = {op.occurrence_key[-1]: op for op in dict(plan.kernels_by_rank)[0]}
    return kernels, CanonicalOriginSpine(resolve_deployment(step.scenario).as_case()), plan.hardware_env


def _logical_bytes(program: LeafExecutionProgram, stage_id: str) -> int:
    return sum(
        a.logical_bytes for stage in program.stages if stage.stage_id == stage_id for a in stage.hbm_accesses
    )


def test_mxfp8_kv_writes_token_scales_and_reads_channel_scales() -> None:
    ops, spine, hw = _compile("mxfp8", "mxfp8")

    def program(name: str) -> LeafExecutionProgram:
        return spine.lower_kernel(ops[_DRAFT + name], hw).source

    key = ops[_DRAFT + "k_mxfp8_quant"]
    payload, scales = key.output_ports
    rows, heads, width = payload.logical_shape
    assert (rows, heads, width) == (2 * _BATCH, 2, 256)
    assert (payload.dtype, scales.dtype) == (DTypeCode.FP8_E4M3, DTypeCode.FP8_E8M0)
    assert scales.logical_shape == (rows, heads, ceil(width / 64), 2)
    elements, scale_bytes = prod(payload.logical_shape), prod(scales.logical_shape)
    assert scale_bytes == payload.scale_bytes == elements // 32
    key_work = program("k_mxfp8_quant")
    assert _logical_bytes(key_work, "read") == 2 * elements
    assert _logical_bytes(key_work, "out_write") == elements
    assert _logical_bytes(key_work, "scale_write") == scale_bytes
    # Only K has a per-token scale write. The three scatter indices
    # are the cache page, segment and fragment within that segment.
    scatter = ops[_DRAFT + "k_scale_scatter"]
    update = next(p for p in scatter.input_ports if p.port_name == PhysicalPort.UPDATES.value)
    assert (update.producer_op_id, update.producer_port_name) == (_DRAFT + "k_mxfp8_quant", PhysicalPort.ACTIVATION_SCALES.value)
    assert _logical_bytes(program("k_scale_scatter"), "read") == scale_bytes + 3 * rows * 8
    assert _logical_bytes(program("k_scale_scatter"), "write") == scale_bytes
    assert _DRAFT + "v_scale_scatter" not in ops
    assert _logical_bytes(program("v_mxfp8_inv_scale"), "read") == 2 * (elements + heads * width)
    assert _logical_bytes(program("v_mxfp8_quant"), "write") == elements
    store = ops[_DRAFT + "kv_cache_store"]
    assert {p.port_name: p.dtype for p in store.input_ports if p.port_name in {PhysicalPort.KEY.value, PhysicalPort.VALUE.value}} == {
        PhysicalPort.KEY.value: DTypeCode.FP8_E4M3, PhysicalPort.VALUE.value: DTypeCode.FP8_E4M3,
    }
    assert _logical_bytes(program("kv_cache_store"), "load_index_cache_source") == 2 * elements + 4 * rows
    assert _logical_bytes(program("kv_cache_store"), "store_index_cache") == 2 * elements
    attn = ops[_DRAFT + "attn"]
    assert attn.abi_binding.aclnn_symbol == symbols.QuantFlashAttn
    assert {_DRAFT + "kv_cache_store", _DRAFT + "k_scale_scatter"} <= set(attn.data_deps)
    # PA_NZ stores E8M0 values in pairs. K groups run along the head
    # dimension and V groups span sequence positions within each request.
    length = _CONTEXT + 2
    read = program("attn")
    assert _logical_bytes(read, "key_load") == _BATCH * heads * length * (width + 2 * ceil(width / 64))
    assert _logical_bytes(read, "value_load") == _BATCH * heads * width * (length + 2 * ceil(length / 64))


@pytest.mark.parametrize(("quant", "weight"), [("mxfp8", DTypeCode.FP8_E4M3), ("mxfp4", DTypeCode.FP4_E2M1)])
def test_mx_draft_projection_owns_one_activation_scale_plane(quant: str, weight: DTypeCode) -> None:
    ops, spine, hw = _compile(quant, "bf16")
    for name in ("qkv", "o_proj", "expert_down"):
        op = ops[_DRAFT + name]
        ports = {p.port_name: p for p in op.input_ports}
        x, scale, w = ports["payload"], ports["activation_scales"], ports["weight"]
        assert (x.dtype, scale.dtype, w.dtype) == (DTypeCode.FP8_E4M3, DTypeCode.FP8_E8M0, weight)
        assert x.producer_op_id == scale.producer_op_id
        assert (x.producer_port_name, scale.producer_port_name) == (ObservedPort.PAYLOAD.value, PhysicalPort.ACTIVATION_SCALES.value)
        rows, width = x.logical_shape
        assert scale.logical_shape == (rows, ceil(width / 64), 2)
        assert x.scale_bytes == prod(scale.logical_shape)
        if name != ObservedStage.EXPERT_DOWN.value:
            producer = spine.lower_kernel(ops[x.producer_op_id], hw).source
            writes = [
                a.logical_bytes for stage in producer.stages for a in stage.hbm_accesses
                if a.direction == AccessDirection.WRITE.value and a.operand_port.present and a.operand_port.value.value == PhysicalPort.ACTIVATION_SCALES.value
            ]
            assert writes == [x.scale_bytes]
    router = ops[_DRAFT + "router"]
    assert router.abi_binding.aclnn_symbol == symbols.Matmul
    assert all(p.dtype == DTypeCode.BF16 for p in router.input_ports)
    assert not any(name.startswith(_DRAFT) and DTypeCode.MXFP8 in name for name in ops)
    assert _DRAFT + "k_scale_scatter" not in ops
    assert _DRAFT + "q_qfa_quant" not in ops


@pytest.mark.parametrize(
    ("sku", "quant", "expert_weight", "activation", "scale_dtype"),
    [
        ("Ascend910_9599", "w4a8_dynamic", DTypeCode.INT4, DTypeCode.INT8, DTypeCode.FP32),
        ("Ascend950DT_9582", "mxfp4_routed_only", DTypeCode.FP4_E2M1, DTypeCode.FP8_E4M3, DTypeCode.FP8_E8M0),
    ],
)
def test_float_mtp_exclusion_does_not_erase_target_expert_quantization(
    sku: str, quant: str, expert_weight: DTypeCode, activation: DTypeCode, scale_dtype: DTypeCode,
) -> None:
    ops, _, _ = _compile(quant, "bf16", sku)
    down = {p.port_name: p for p in ops["s0.l0.expert_down"].input_ports}
    assert (down["weight"].dtype, down["payload"].dtype) == (expert_weight, activation)
    assert down["activation_scales"].dtype == scale_dtype
    rows, width = down["payload"].logical_shape
    expected = 4 * rows if scale_dtype == DTypeCode.FP32 else rows * ceil(width / 64) * 2
    assert down["payload"].scale_bytes == expected
    for name in ("qkv", "o_proj", "router", "expert_up", "expert_down"):
        op = ops[_DRAFT + name]
        assert next(p for p in op.input_ports if p.port_name == PhysicalPort.WEIGHT.value).dtype == DTypeCode.BF16
        assert PhysicalPort.ACTIVATION_SCALES.value not in {p.port_name for p in op.input_ports}
    assert not any(k.startswith(_DRAFT) and op.family == OpKind.QUANTIZE.value for k, op in ops.items())


def test_quantized_prefill_prepares_draft_state_without_sampling() -> None:
    ops, _, _ = _compile("mxfp8", "mxfp8", prefill=True)
    prefix = "draft_prefill.s0.l0."
    assert ops[prefix + "kv_cache_store"].output_ports[0].logical_shape[0] == _BATCH * 16
    assert ops[prefix + "k_scale_scatter"].output_ports[0].logical_shape[0] == _BATCH * 16
    payload = next(p for p in ops[prefix + "expert_down"].input_ports if p.port_name == ObservedPort.PAYLOAD.value)
    assert payload.dtype == DTypeCode.FP8_E4M3 and payload.scale_bytes > 0
    assert DraftOp.DRAFT_PREFILL_PROPOSALS.value not in ops
    assert DraftOp.DRAFT_PREFILL_SAMPLE.value not in ops


def test_float_dense_and_w4a8_routed_experts_have_separate_activation_contracts() -> None:
    policy = QuantSpec(
        name="FLOAT_EXPERTS_W4A8", weight_format="bf16", activation_format="bf16",
        expert_weight_format="int4", kv_dtype="bf16",
        category_overrides=(("routed_expert", (("weight_format", "int4"), ("activation_format", "int8"))),),
    )
    ops, spine, hw = _compile(policy, "bf16", "Ascend910_9599")
    for name in ("s0.l3.qkv", "s0.l3.o_proj", "s0.l0.router"):
        assert ops[name].abi_binding.aclnn_symbol == symbols.Matmul
        assert all(p.dtype == DTypeCode.BF16 for p in ops[name].input_ports)
    down = {p.port_name: p for p in ops["s0.l0.expert_down"].input_ports}
    assert (down["weight"].dtype, down["payload"].dtype) == (DTypeCode.INT4, DTypeCode.INT8)
    assert down["activation_scales"].dtype == DTypeCode.FP32
    scale = down["activation_scales"]
    assert scale.producer_op_id == down["payload"].producer_op_id
    rows, width = down["payload"].logical_shape
    assert scale.logical_shape == (rows,)
    src = spine.lower_kernel(ops[scale.producer_op_id], hw).source
    assert sum(
        a.logical_bytes for stage in src.stages for a in stage.hbm_accesses if a.direction == AccessDirection.WRITE.value
    ) == rows * (width + 4)


@pytest.mark.parametrize("sp", [True, False])
def test_mtp_quantization_trims_sp_padding_before_projection_and_head(sp: bool) -> None:
    tp, batch, k = 2, 3, 2
    spec = sim.SimulationSpec(
        model="glm-5.3-flash", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=tp, dp=2, ep=4, sp=sp),
        env=sim.RuntimeEnv(
            stack="vllm_ascend", stack_pin="nightly", installed_providers=frozenset({"cann_ops_transformer"}),
        ),
        opt=sim.OptimizationSpec(quant="w8a8_mxfp8", fused_mc2=3, flashcomm1=sp),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=k),
        workload=sim.WorkloadSpec(prompt_tokens=512, output_tokens=48, concurrency=batch),
        expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    step = sim.resolve_step(scenario, sim.VerifyRequest(bs=batch, ctx=512, proposal_tokens=k))
    plan = sim.compile_step(step).physical_plan
    assert plan is not None
    plan.validate_executable_abis()
    ops = {op.occurrence_key[-1]: op for op in dict(plan.kernels_by_rank)[0]}
    width = scenario.model_spec.hidden_size
    for i, rows in enumerate((batch * (k + 1), batch)):
        call, layer = f"draft{i}.", f"draft{i}.s0.l0."
        local = ceil(rows / tp) if sp else rows
        assert ops[layer + "norm1"].input_ports[0].logical_shape == (local, width)
        assert ops[layer + "router"].input_ports[0].logical_shape == (local, width)
        packed = ops[layer + "qkv_a_proj"]
        assert packed.input_ports[0].logical_shape == (rows, width)
        assert packed.input_ports[1].logical_shape == (rows, ceil(width / 64), 2)
        assert ops[call + "lm_head"].input_ports[0].logical_shape == (batch, width)
        final = ops[call + "final_norm"]
        assert final.abi_binding.aclnn_symbol == ObservedKernel.ADD_RMS_NORM_BIAS.value
        assert [p.logical_shape for p in final.input_ports[:2]] == [(rows, width), (rows, width)]
        assert layer + "ffn_residual_add" not in ops
        if sp:
            assert ops[layer + "attention.sp_gather"].output_ports[0].logical_shape == (local * tp, width)
            assert ops[layer + "output_reduce.reduce_scatter"].output_ports[0].logical_shape == (local, width)
            gather = ops[call + "sp_output_gather"]
            assert gather.input_ports[0].logical_shape == (local, 2 * width)
            assert gather.output_ports[0].logical_shape == (local * tp, 2 * width)
            for port in ("x", "residual"):
                assert ops[call + f"final_norm.affine.before.{port}.0"].abi_binding.aclnn_symbol == symbols.Slice
        else:
            assert layer + "attention.sp_gather" not in ops
            assert call + "sp_residual_concat" not in ops
            assert call + "sp_output_gather" not in ops
