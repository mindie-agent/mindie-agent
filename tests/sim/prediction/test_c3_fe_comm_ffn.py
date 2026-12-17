# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check real EP gathers, local MoE routing and activation quantizer dependencies."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.ops import _gemm_logical, _vector_logical
from mindie_agent.sim.catalog.quant import quant_preset
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.evaluator import evaluate_physical_plan
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId
from mindie_agent.sim.ir.leaf_specs import (
    MatrixKernelSpec,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
)
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives.moe_transport import resolve_ep_token_partition
from mindie_agent.sim.prediction.transforms import activation_quantization_logical
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec import DecodeRequest
from tests.sim.prediction._helpers import build_pred_spec, compile_pred_step, compose_pred_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A2, _A5 = "Ascend910B4-1", "Ascend950DT_9582"
pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(("sku", "quant"), [(_A2, "w8a8"), (_A5, "fp8"), (_A5, "w8a8_mxfp8"), (_A5, "w8a8")])
def test_allgather_routing_preserves_local_bank_and_quantized_scale(sku: str, quant: str) -> None:
    model = "qwen3-30b-a3b" if sku == _A2 else "qwen3.6-35b-a3b"
    ep = 4 if sku == _A2 else 2
    case = compose_pred_case(model, sku, options={
        "admission_mode": _PROBE, "layers": 1, "quant": quant, "ep": ep, "tp": 2, "moe_comm_mode": "allgather",
        # PrepareAndFinalizeWithAllGather._prepare_with_ep_group gathers TP-local hidden and
        # router rows. Without SP, DP=1 skips those collectives altogether.
        "sp": True, "enable_flashcomm1": True,
        **({"dp": 2, "graph_capture_mode": "none", "va_recommended": False} if sku == _A2 else {}),
    })
    spine, _, _, plan = compile_pred_step(
        case, StepRequest("decode", tokens=16, sequences=16, context=4096, scope="model", admission_mode=_PROBE),
    )
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    assert len(plan.kernels_by_rank) == (2 if sku == _A2 else 1)
    for die, kernels in plan.kernels_by_rank:
        by_name = {k.occurrence_key[-1]: k for k in kernels}
        (pack,) = (k for k in kernels if k.abi_binding.aclnn_symbol == symbols.MoeInitRoutingV3)
        spec = pack.spec
        assert isinstance(spec, MoeRoutingKernelSpec)
        assert spec.variant == "moe_init_routing_v3" and spec.expert_tokens_num_type == "count"
        local = case.model.num_experts // ep
        assert (spec.expert_range_start, spec.expert_range_end) == (die * local, (die + 1) * local)
        hidden, ids, *scales = pack.input_ports
        assert hidden.producer_op_id == "s0.l0.moe_hidden_gather"
        assert ids.producer_port_name == "expert_idx" and ids.dtype == DTypeCode.INT32
        assert hidden.logical_shape == (spec.tokens, spec.hidden_size)
        assert ids.logical_shape == (spec.tokens, spec.top_k)
        capacity = spec.tokens * spec.top_k
        payload, inverse, counts, *routed = pack.output_ports
        active = payload.logical_shape[0]
        assert 0 < active < capacity and payload.physical_shape == (capacity, spec.hidden_size)
        assert inverse.logical_shape == (capacity,) and counts.logical_shape == (local,)
        assert inverse.dtype == DTypeCode.INT32 and counts.dtype == DTypeCode.INT64
        matrices = [
            k for k in kernels if isinstance(k.spec, MatrixKernelSpec) and k.spec.grouped.present
            and any(p.port_name == "weight" and len(p.physical_shape) == 3 for p in k.input_ports)
        ]
        assert len(matrices) == 2
        for mat in matrices:
            assert mat.spec.grouped.value.group_list_type == "count"
            group, = (p for p in mat.input_ports if p.port_name == "group_list")
            assert (group.producer_op_id, group.producer_port_name) == (pack.occurrence_key[-1], counts.port_name)
            assert group.payload_bytes == counts.payload_bytes
        assert spec.quant_mode == "none" and hidden.dtype == payload.dtype
        program = spine.lower_kernel(pack, plan.hardware_env).source
        transactions = [
            (access.direction, access.operand_port.value.value, access.logical_bytes)
            for stage in program.stages for access in stage.hbm_accesses if access.operand_port.present
        ]
        assert ("write", "expert_tokens_count", local * 8) in transactions
        assert ("write", "inverse_indices", capacity * 4) in transactions
        if quant == "fp8":
            assert hidden.dtype == DTypeCode.BF16 and not scales and not routed and not spec.has_input_scale
            assert "s0.l0.moe_scale_gather" not in by_name
            block = by_name[by_name["s0.l0.expert_up"].input_ports[0].producer_op_id]
            assert block.abi_binding.aclnn_symbol == symbols.DynamicBlockQuantV2
            assert block.input_ports[0].producer_op_id == pack.occurrence_key[-1]
            assert block.output_ports[1].logical_shape == (active, spec.hidden_size // 128)
            assert block.output_ports[1].dtype == DTypeCode.FP32
            continue
        assert spec.has_input_scale
        gather_order = tuple(k.occurrence_key[-1] for k in kernels if k.occurrence_key[-1].startswith("s0.l0.moe_") and k.occurrence_key[-1].endswith("_gather"))
        assert gather_order == ("s0.l0.moe_hidden_gather", "s0.l0.moe_logits_gather", "s0.l0.moe_scale_gather")
        (source,), (dest,) = scales, routed
        mx = quant == "w8a8_mxfp8"
        scale_cols = (spec.hidden_size // 64, 2) if mx else ()
        assert hidden.dtype == (DTypeCode.FP8_E4M3 if mx else DTypeCode.INT8)
        assert source.producer_op_id == "s0.l0.moe_scale_gather"
        assert source.dtype == dest.dtype == (DTypeCode.FP8_E8M0 if mx else DTypeCode.FP32)
        assert source.logical_shape == (spec.tokens, *scale_cols)
        assert dest.logical_shape == (active, *scale_cols) and dest.physical_shape == (capacity, *scale_cols)
        assert ("read", "scale", dest.payload_bytes) in transactions
        assert ("write", "activation_scales", dest.payload_bytes) in transactions
        (consumer,) = (k for k in kernels if any(
            p.producer_op_id == pack.occurrence_key[-1] and p.producer_port_name == "activation_scales" for p in k.input_ports
        ))
        x, scale = consumer.input_ports[:2]
        assert x.producer_op_id == scale.producer_op_id == pack.occurrence_key[-1]
        assert x.scale_shape == scale.physical_shape == dest.physical_shape
        assert x.logical_shape == payload.logical_shape and scale.logical_shape == dest.logical_shape
        assert spine.lower_kernel(consumer, plan.hardware_env).source.total_work.hbm_read_bytes >= payload.payload_bytes + dest.payload_bytes


def test_quantizer_shares_only_matching_control_dependencies() -> None:
    src = _vector_logical(
        op_id="pre", deps=(), stage=0, layer=0, requests=("r",), shape=(3, 128),
        dtype="bf16", family="elementwise", phase="decode",
    )
    op = _gemm_logical(
        op_id="up", deps=(src.op_id,), stage=0, layer=0, requests=("r",), m=3, n=256, k=128,
        quant=quant_preset("w8a8_dynamic"), category="dense", phase="decode",
    )
    edge = ControlEdgeRecord(NodeId("wait_for_aux"))
    synced = replace(op, op_id="gate", control_deps=("wait_for_aux",), ports=replace(op.ports, control_edges=Slot.of((edge,))))
    aux = replace(src, op_id="wait_for_aux")
    graph = activation_quantization_logical((src, aux, op, synced, replace(synced, op_id="other")), "bf16")
    by_name = {n.op_id: n for n in graph}
    first, second = [n for n in graph if n.semantic_kind == "quantize"]
    assert not first.control_deps and not first.ports.control_edges.present
    assert second.control_deps == (aux.op_id,) and second.ports.control_edges.value == (edge,)
    assert by_name["up"].ports.activation_producer.value == NodeId(first.op_id)
    assert by_name["gate"].ports.activation_producer == by_name["other"].ports.activation_producer == Slot.of(NodeId(second.op_id))
    branch = replace(synced, stream="dsa_kv_stream")
    graph = activation_quantization_logical((src, aux, op, branch), "bf16")
    assert len([n for n in graph if n.semantic_kind == "quantize"]) == 2
    after_wait = replace(src, data_deps=(aux.op_id,))
    graph = activation_quantization_logical((aux, after_wait, op, branch), "bf16")
    (shared,) = (n for n in graph if n.semantic_kind == "quantize")
    assert graph[-1].ports.activation_producer.value.value == shared.op_id
    assert graph[-1].control_deps == (aux.op_id,) and graph[-1].ports.control_edges.value == (edge,)


@pytest.mark.parametrize(("quant", "mode"), [("w8a8_mxfp8", "dynamic_mxfp8"), ("w8a8", "dynamic_int8"), ("fp8", "none")])
def test_non_sp_dispatch_quantizes_only_selected_rows(quant: str, mode: str) -> None:
    case = compose_pred_case("qwen3.6-35b-a3b", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "quant": quant, "tp": 1, "dp": 2, "ep": 2,
        "sp": False, "enable_flashcomm1": False, "moe_comm_mode": "allgather", "concurrency": 32,
        "enable_fused_mc2": 0, "installed_providers": ["cann_ops_transformer"],
    })
    spine, _, _, plan = compile_pred_step(
        case, StepRequest("decode", tokens=16, sequences=16, context=4096, scope="body", admission_mode=_PROBE),
    )
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    kernels = plan.kernels_by_rank[0][1]
    by_id = {k.occurrence_key[-1]: k for k in kernels}
    pack = by_id["s0.l0.dispatch"]
    assert pack.abi_binding.aclnn_symbol == symbols.MoeInitRoutingV3
    spec = pack.spec
    assert isinstance(spec, MoeRoutingKernelSpec)
    assert spec.quant_mode == mode and not spec.has_input_scale
    hidden, ids = pack.input_ports
    assert hidden.dtype == DTypeCode.BF16 and ids.dtype == DTypeCode.INT32
    payload, inverse, counts, *routed = pack.output_ports
    active, width = payload.logical_shape
    capacity = spec.tokens * spec.top_k
    assert 0 < active < capacity and inverse.logical_shape == (capacity,)
    assert counts.logical_shape == (case.model.num_experts // 2,)
    if mode == "none":
        assert payload.dtype == DTypeCode.BF16 and not routed
        block = by_id[by_id["s0.l0.expert_up"].input_ports[0].producer_op_id]
        assert block.abi_binding.aclnn_symbol == symbols.DynamicBlockQuantV2
        assert block.input_ports[0].producer_op_id == pack.occurrence_key[-1]
        assert block.input_ports[0].logical_shape == (active, width)
        assert block.output_ports[1].logical_shape == (active, width // 128)
        return
    (scale,) = routed
    mx = mode == "dynamic_mxfp8"
    scale_cols = (width // 64, 2) if mx else ()
    assert payload.dtype == (DTypeCode.FP8_E4M3 if mx else DTypeCode.INT8)
    assert scale.dtype == (DTypeCode.FP8_E8M0 if mx else DTypeCode.FP32)
    assert scale.logical_shape == (active, *scale_cols) and scale.physical_shape == (capacity, *scale_cols)
    assert "s0.l0.moe_scale_gather" not in by_id
    (consumer,) = (k for k in kernels if any(
        p.producer_op_id == pack.occurrence_key[-1] and p.producer_port_name == "activation_scales" for p in k.input_ports
    ))
    # The gate/up projection may be fused with SwiGLU and the down quantizer.
    assert isinstance(consumer.spec, MatrixKernelSpec) and consumer.spec.grouped.present
    assert consumer.spec.k == width and consumer.spec.m == active
    x, sideband = consumer.input_ports[:2]
    assert x.producer_op_id == sideband.producer_op_id == pack.occurrence_key[-1]
    assert (x.producer_port_name, sideband.producer_port_name) == (payload.port_name, scale.port_name)
    assert x.logical_shape == payload.logical_shape and x.physical_shape == payload.physical_shape
    assert sideband.logical_shape == scale.logical_shape and sideband.physical_shape == scale.physical_shape
    assert x.scale_shape == sideband.physical_shape
    writes = [a for stage in spine.lower_kernel(pack, plan.hardware_env).source.stages
              for a in stage.hbm_accesses if a.direction == "write" and a.operand_port.present]
    assert sum(a.logical_bytes for a in writes if a.operand_port.value.value == "activation_scales") == scale.payload_bytes



@pytest.mark.parametrize(("rows", "quant", "combine_mode"), [(1, "w8a8_mxfp8", 4), (16, "w8a8_mxfp8", 4), (1, "mxfp8_mxfp4", 0)])
def test_mc2_v3_explicit_routes_and_local_expert_prefixes(rows: int, quant: str, combine_mode: int) -> None:
    case = compose_pred_case("qwen3.6-35b-a3b", _A5, options={
        "admission_mode": _PROBE, "quant": quant, "layers": 1, "tp": 1, "dp": 2, "ep": 2,
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value, "graph_capture_mode": "full",
        "concurrency": rows * 2, "prompt_tokens": 4096, "output_tokens": 8, "enable_fused_mc2": 0,
        "installed_providers": ["cann_ops_transformer"], "moe_comm_mode": "dynamic",
    })
    spine, _, _, plan = compile_pred_step(
        case, StepRequest("decode", 1, 4096, rows, scope="body", admission_mode=_PROBE),
    )
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    kernels = {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}
    dispatch, combine = kernels["s0.l0.dispatch"], kernels["s0.l0.unpack"]
    assert isinstance(dispatch.spec, MoeDispatchKernelSpec) and isinstance(combine.spec, MoeDispatchKernelSpec)
    assert dispatch.spec.comm_quant_mode == 4 and combine.spec.comm_quant_mode == combine_mode
    assert combine.spec.combine_dtype == DTypeCode.BF16
    ids = dispatch.input_ports[1]
    assert ids.producer_port_name == "expert_idx" and ids.dtype == DTypeCode.INT32
    payload, scales, assist, groups, recv, expand = dispatch.output_ports
    assert payload.dtype == DTypeCode.FP8_E4M3 and scales.dtype == DTypeCode.FP8_E8M0
    capacity = payload.physical_shape[0]
    assert assist.logical_shape == (max(rows * dispatch.spec.top_k, capacity * 128),)
    assert expand.logical_shape == (capacity,) and recv.logical_shape == (case.model.num_experts,)
    assert groups.logical_shape == (case.model.num_experts // 2,) and groups.dtype == DTypeCode.INT64
    assert [p.producer_port_name for p in combine.input_ports] == [
        "output", "assist_info_for_combine", "ep_recv_counts", "expand_scales", "expert_idx", "weights",
    ]
    assert combine.input_ports[0].producer_op_id == "s0.l0.expert_down" and combine.input_ports[0].dtype == DTypeCode.BF16
    assert all(p.producer_op_id == ids.producer_op_id for p in combine.input_ports[-2:])
    matrices = [k for k in kernels.values() if isinstance(k.spec, MatrixKernelSpec) and k.spec.grouped.present]
    assert len(matrices) == 2
    for kernel in matrices:
        assert isinstance(kernel.spec, MatrixKernelSpec) and kernel.spec.grouped.value.group_list_type == "cumsum"
        (prefix,) = (p for p in kernel.input_ports if p.port_name == "group_list")
        assert prefix.producer_op_id == dispatch.occurrence_key[-1] and prefix.producer_port_name == groups.port_name
        assert prefix.dtype == DTypeCode.INT64 and prefix.logical_shape == groups.logical_shape
        program = spine.lower_kernel(kernel, plan.hardware_env).source
        assert sum(
            repeat * access.logical_bytes for stage, repeat in program.stage_runs() for access in stage.hbm_accesses
            if access.operand_port.present and access.operand_port.value.value == "group_list"
        ) == groups.payload_bytes


def test_skewed_capture_keeps_remote_bucket_and_live_tp_lanes_separate() -> None:
    views = {
        0: (RequestView("r0", 3, 0, True, "prefill"),),
        1: (RequestView("r1", 5, 0, True, "prefill"),),
    }
    for replica, (active, bucket) in enumerate(((3, 4), (5, 8))):
        part = resolve_ep_token_partition(
            ep=4, dp=2, tp=2, replica=replica, active_tokens=active, capture_padded_tokens=bucket,
            views_by_replica=views, allocated_dp_rows=(4, 8),
        )
        assert part.valid_rows_by_rank == (2, 1, 4, 1)
        assert part.allocated_rows_by_rank == (2, 2, 4, 4)
        assert part.local_allocated_tokens == part.local_valid_tokens == bucket // 2
        assert part.global_valid_tokens == 8
    with pytest.raises(ModelingError, match="moe_invalid_dp_allocation"):
        resolve_ep_token_partition(
            ep=4, dp=2, tp=2, replica=0, active_tokens=3, capture_padded_tokens=4,
            views_by_replica=views, allocated_dp_rows=(4, 4),
        )


@pytest.mark.parametrize(("live", "bucket"), [(3, 4), (12, 16), (15, 16)])
def test_megamoe_uses_router_storage_but_retains_live_assignments(live: int, bucket: int) -> None:
    spec, _ = build_pred_spec("qwen3.6-35b-a3b", _A5, options={
        "admission_mode": _PROBE, "quant": "w8a8_mxfp8", "layers": 1, "tp": 1, "dp": 2, "ep": 2,
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value, "graph_capture_mode": "full",
        "concurrency": live * 2, "prompt_tokens": 4096, "output_tokens": 8, "enable_fused_mc2": 2,
        "installed_providers": ["cann_ops_transformer"], "moe_comm_mode": "dynamic",
    })
    scenario = resolve_scenario(
        spec.with_opt(cudagraph_capture_sizes=(bucket,)), enforce_production_admission=False,
    )
    step = resolve_step(scenario, DecodeRequest(bs=live, ctx=4096))
    assert (step.active_tokens, step.padded_tokens) == (live, bucket)
    compiled = compile_logical_step(step, scope="body")
    plan = compiled.physical_plan
    spine = CanonicalOriginSpine.from_deployment(
        compiled.build_result.deployment, deployment_primitives(scenario), resource_fusion=False,
    )
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    assert not evaluate_physical_plan(plan, scope="body").subgraph_conservation.value.violations
    kernels = {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}
    op = kernels["s0.l0.unpack"]
    assert op.abi_binding.aclnn_symbol == symbols.MegaMoe
    assert isinstance(op.spec, MoeDispatchKernelSpec)
    # MC2 prepare pads hidden and router logits before top-k. Only the
    # unmasked source tokens contribute assignments on the two EP ranks.
    routing = op.spec.routing.value
    assert routing.source_valid_tokens == (live, live)
    assert routing.source_allocated_tokens == (bucket, bucket)
    assert routing.source_valid_slots == (live * 8,) * 2
    assert routing.valid_slots == routing.global_routed_tokens == 2 * live * 8
    hidden, ids, probs = op.input_ports[:3]
    assert hidden.physical_shape == (bucket, 2048)
    router = kernels["s0.l0.moe_gating_topk"]
    assert router.abi_binding.aclnn_symbol == symbols.MoeGatingTopK
    assert router.input_ports[0].logical_shape == (bucket, 256)
    for port in (ids, probs):
        assert port.logical_shape == port.physical_shape == (bucket, 8)
        assert port.producer_op_id == "s0.l0.moe_gating_topk"
    assert ids.producer_port_name == router.output_ports[1].port_name == "expert_idx"
    assert probs.producer_port_name == router.output_ports[0].port_name
    assert (ids.dtype, probs.dtype) == (DTypeCode.INT32, DTypeCode.FP32)
    sigmoid = kernels["s0.l0.shared_gate_sigmoid"]
    assert sigmoid.output_ports[0].logical_shape == (live, 1)
    assert spine.lower_kernel(sigmoid, plan.hardware_env).source.total_work.total_aiv_ops == bucket
