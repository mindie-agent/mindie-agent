# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Qwen catalog, ModelSlim operand ownership, and QSA launch regressions."""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.catalog.checkpoint_reader import read_modelslim_description_file
from mindie_agent.sim.catalog.loading import CATALOG, load_model, resolve_catalog_alias
from mindie_agent.sim.catalog.ops import _vector_logical
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, PortBindingRecord
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.attention_builders import gqa_logical
from mindie_agent.sim.prediction.frontend.indexer_call_geometry import is_qsa_pooled_indexer
from mindie_agent.sim.prediction.frontend.norm_quant_rewrite import norm_quant_logical
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.stack import ResolvedStackOptions, RuntimeQuantPlan
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.stacks.vllm_ascend.quant_policy import instantiate_runtime_quant_plan
from tests.profiler.live_npu_bench_support import require_live_npu

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _description(tmp_path: Path, weights: dict[str, str]) -> CheckpointQuantMap:
    descriptor = tmp_path / "quant_model_description.json"
    descriptor.write_text(json.dumps(weights), encoding="utf-8")
    return read_modelslim_description_file(descriptor, base_config={"torch_dtype": "bfloat16"}, chunk_size=31)


def _quant_plan(
    model: str, hardware: str, checkpoint: CheckpointQuantMap, *, layers: int = 4,
) -> RuntimeQuantPlan:
    case = api.compose_case(model, hardware, options={"admission_mode": _PROBE, "layers": layers})
    return instantiate_runtime_quant_plan(
        case.model, checkpoint, case.machine, case.runtime.parallel, ResolvedStackOptions("vllm-ascend", "shipping"),
        role="colocated", phase="decode",
    )


@pytest.mark.parametrize(("alias", "canonical"), (
    ("qwen3-next", "qwen3-next-80b-a3b"),
    ("qwen3.6", "qwen3.6-35b-a3b"),
    ("qwen3.8-24t", "qwen3.8-2.4t-a95b"),
    ("qwen4-exp-48l", "qwen3.8-flash-next"),
    ("qwen4-exp", "qwen3.8-flash-next"),
))
def test_qwen_fleet_alias_resolves_to_existing_asset(alias: str, canonical: str) -> None:
    assert alias not in CATALOG and canonical in CATALOG
    assert resolve_catalog_alias(alias) == canonical
    assert load_model(alias) is load_model(canonical)


@pytest.mark.parametrize("tag", ("W8A8_MIX", "W8A8_DYNAMIC"))
@pytest.mark.parametrize(("group", "quantized", "floating"), (
    ("self_attn.qkv_proj", "self_attn.q_proj", "self_attn.v_proj"),
    ("mlp.gate_up_proj", "mlp.gate_proj", "mlp.up_proj"),
    ("mlp.experts.expert_projections", "mlp.experts.gate_up_proj", "mlp.experts.down_proj"),
))
def test_modelslim_rejects_mixed_fused_shards(
    tmp_path: Path, tag: str, group: str, quantized: str, floating: str,
) -> None:
    layer = "model.layers.0"
    with pytest.raises(ModelingError, match=f"heterogeneous_modelslim_fused_shard_quantization:{layer}.{group}"):
        _description(tmp_path, {
            "model_quant_type": "W8A8_MIX",
            f"{layer}.{quantized}.weight": tag,
            f"{layer}.{floating}.weight": "FLOAT",
        })


def test_modelslim_checks_fused_shards_within_each_layer(tmp_path: Path) -> None:
    description = {"model_quant_type": "W8A8_MIX"}
    for layer, tag in enumerate(("W8A8_DYNAMIC", "FLOAT", "W8A8_MIX")):
        for operand in ("q_proj", "k_proj", "v_proj"):
            description[f"model.layers.{layer}.self_attn.{operand}.weight"] = tag
    for layer in range(3):
        description[f"model.layers.{layer}.self_attn.o_proj.weight"] = "FLOAT"
    checkpoint = _description(tmp_path, description)
    runtime = _quant_plan("qwen3-32b", _A3, checkpoint, layers=3)
    ports = dict(runtime.port_abis)
    assert tuple(ports["target", layer, "q_proj"].weight_dtype for layer in range(3)) == ("int8", "bf16", "int8")
    assert all(ports["target", layer, "o_proj"].weight_dtype == "bf16" for layer in range(3))


def test_expert_only_w4a8_packed_checkpoint_operands(tmp_path: Path) -> None:
    checkpoint = _description(tmp_path, {
        "model_quant_type": "W4A8_DYNAMIC",
        "model.layers.0.linear_attn.in_proj_qkvz.weight": "FLOAT",
        "model.layers.0.linear_attn.in_proj_ba.weight": "FLOAT",
        "model.layers.0.linear_attn.out_proj.weight": "FLOAT",
        "model.layers.0.mlp.shared_expert.gate_up_proj.weight": "FLOAT",
        "model.layers.0.mlp.shared_expert.down_proj.weight": "FLOAT",
        "model.layers.0.mlp.experts.gate_up_proj.weight": "W4A8_DYNAMIC",
        "model.layers.0.mlp.experts.down_proj.weight": "W4A8_DYNAMIC",
    })
    runtime = _quant_plan("qwen3.6", _A3, checkpoint, layers=1)
    ports = dict(runtime.port_abis)
    for role in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b",
                 "linear_attn.in_proj_a", "linear_attn.out_proj", "mlp.shared_expert.gate_proj",
                 "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"):
        assert ports["target", 0, role].weight_dtype == "bf16"
    for role in ("mlp.experts.w13", "mlp.experts.w2"):
        abi = ports["target", 0, role]
        assert (abi.weight_dtype, abi.input_dtype) == ("int4", "int8")


def test_qwen38_27b_resolves_layer_operands_before_packing(tmp_path: Path) -> None:
    checkpoint = _description(tmp_path, {
        "model_quant_type": "W4A4_MXFP4",
        "model.layers.0.linear_attn.in_proj_qkvz.weight": "W4A4_MXFP4",
        "model.layers.0.linear_attn.in_proj_ba.weight": "FLOAT",
        "model.layers.0.linear_attn.out_proj.weight": "W4A4_MXFP4",
        "model.layers.0.mlp.gate_up_proj.weight": "W4A4_MXFP4",
        "model.layers.0.mlp.down_proj.weight": "FLOAT",
        "model.layers.3.self_attn.qkv_proj.weight": "W4A4_MXFP4",
        "model.layers.3.self_attn.o_proj.weight": "FLOAT",
    })
    ports = dict(_quant_plan("qwen3.8-27b", _A5, checkpoint).port_abis)
    for layer, role in ((0, "linear_attn.in_proj_qkv"), (0, "linear_attn.in_proj_z"),
                        (0, "linear_attn.out_proj"), (0, "mlp.gate_proj"), (0, "mlp.up_proj"),
                        (3, "q_proj"), (3, "k_proj"), (3, "v_proj")):
        assert ports["target", layer, role].weight_dtype == "fp4_e2m1"
    for layer, role in ((0, "linear_attn.in_proj_b"), (0, "linear_attn.in_proj_a"),
                        (0, "mlp.down_proj"), (3, "o_proj")):
        assert ports["target", layer, role].weight_dtype == "bf16"


@pytest.mark.parametrize(("model", "tag"), (("qwen3.8-27b", "W4A4_MXFP4"), ("qwen3.6", "W8A8_MXFP8")))
def test_qwen_128k_mx_kv_packet_counts_payload_and_scales(tmp_path: Path, model: str, tag: str) -> None:
    checkpoint = _description(tmp_path, {
        "model_quant_type": tag,
        "kv_cache_type": "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL",
        "model.layers.3.self_attn.qkv_proj.weight": tag,
    })
    runtime = _quant_plan(model, _A5, checkpoint)
    cache = next(abi for abi in runtime.kv_cache_abi if abi.scope == "target" and abi.native_layer == 3)
    planes = {plane.plane_id: plane for plane in cache.planes}
    key, key_scale = planes["k_payload"], planes["k_scale"]
    value, value_scale = planes["v_payload"], planes["v_scale"]
    heads, page_tokens, key_width = key.logical_shape
    value_width = value.logical_shape[-1]
    pages = math.ceil((128 * 1024) / page_tokens)
    payload = heads * page_tokens * (key_width * dtype_bytes(key.dtype) + value_width * dtype_bytes(value.dtype))
    scales = heads * (
        page_tokens * math.ceil(key_width / key_scale.group_extents[0]) * dtype_bytes(key_scale.dtype)
        + value_width * math.ceil(page_tokens / value_scale.group_extents[0]) * dtype_bytes(value_scale.dtype)
    )
    assert pages * cache.total_plane_bytes(include_padding=False) == pages * (payload + scales)
    assert key_scale.offset_in_page == key.exact_bytes()
    assert value_scale.offset_in_page == key.exact_bytes() + key_scale.exact_bytes() + value.exact_bytes()


def test_qwen4exp_prefill_accounts_for_qsa_packing_operands() -> None:
    model = load_model("qwen4-exp-48l")
    assert sum(is_qsa_pooled_indexer(layer) for layer in model.layer_plans) == 12
    case = api.compose_case("qwen4-exp-48l", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "dp": 1, "tp": 4, "ep": 4,
        "quant": "bf16", "prompt_tokens": 16, "output_tokens": 1, "concurrency": 1,
    })
    plan = next(layer for layer in case.model.layer_plans if is_qsa_pooled_indexer(layer))
    request = RequestView("request", 16, 0, True, "prefill")
    result = gqa_logical(
        prefix="qsa", plan=plan, views=(request,), stage=0, deps="hidden_states",
        model=case.model, parallel=case.runtime.parallel, quant=case.model.quant.value, mode="prefill",
        padded_tokens=request.q_len, runtime=case.runtime, machine=case.machine,
    )
    pack, = (node for node in result.nodes
             if node.execution.lowering.native_kind == Slot.of(SymbolName("_pack_qsa_group_indices_kernel")))
    ratio = plan.index_kpool
    group_width = plan.index_topk // ratio
    assert pack.logical_outputs[0].shape == (request.q_len, group_width + ratio - 1)
    assert pack.logical_inputs[0].shape == (request.q_len, group_width)
    assert pack.logical_inputs[0].logical_bytes == request.q_len * group_width * dtype_bytes("int32")
    assert pack.logical_outputs[0].logical_bytes == math.prod(pack.logical_outputs[0].shape) * dtype_bytes("int32")


def test_norm_quant_preserves_unquantized_output_for_typed_consumer() -> None:
    shape = (2, 64)
    node = partial(
        _vector_logical, stage=0, layer=0, requests=("request",), phase="decode", shape=shape,
    )
    hidden = node(
        op_id="hidden", deps=(), family="fill", dtype="bf16",
        execution=OpExecutionContract(lowering=OpLoweringContract(implementation=Slot.of("fill"))),
    )
    norm = node(
        op_id="norm", deps=(hidden.op_id,), family="rmsnorm", dtype="bf16",
        execution=OpExecutionContract(lowering=OpLoweringContract(implementation=Slot.of("rmsnorm"))),
    )
    quant = replace(
        node(
            op_id="quant", deps=(norm.op_id,), family="quantize", dtype="fp8_e4m3",
            execution=OpExecutionContract(lowering=OpLoweringContract(implementation=Slot.of("dynamic_quantize"))),
        ),
        quant=OpQuantContract(input_format=Slot.of(DTypeCode.BF16), output_format=Slot.of(DTypeCode.FP8_E4M3)),
    )
    consumer = node(
        op_id="consumer", deps=(), family="copy", dtype="bf16",
        ports=OpPortContract(input_bindings=Slot.of((PortBindingRecord(NodeId(norm.op_id), PortName("output")),))),
        execution=OpExecutionContract(lowering=OpLoweringContract(implementation=Slot.of("copy"))),
    )
    assert norm_quant_logical((hidden, norm, quant), None)[-1].semantic_kind == "rmsnorm_quant"
    assert norm_quant_logical((hidden, norm, quant, consumer), None) == (hidden, norm, quant, consumer)


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_qwen4exp_live_prefill_dispatch_consumes_packed_indices() -> None:
    torch, _ = require_live_npu()
    from vllm_ascend.models.qwen4_exp.attention_dispatch import (
        build_qsa_request_plan,
        dispatch_qsa_attention,
        prepare_qsa_union_batches,
    )
    from vllm_ascend.models.qwen4_exp.gbsa_union import GBSA_PAGE_SIZE

    plan = next(layer for layer in load_model("qwen4-exp-48l").layer_plans if is_qsa_pooled_indexer(layer))
    device = torch.device("npu", torch.npu.current_device())
    query = torch.zeros((1, 1, plan.head_dim), dtype=torch.bfloat16, device=device)
    key = torch.zeros((1, GBSA_PAGE_SIZE, 1, plan.head_dim), dtype=torch.bfloat16, device=device)
    value = torch.zeros_like(key)
    value[0, 0].fill_(2)
    tail_slots = plan.index_kpool - 1
    width = plan.index_topk // plan.index_kpool + tail_slots
    indices = torch.full((1, width), -1, dtype=torch.int32, device=device)
    indices[0, -tail_slots] = 0
    positions = torch.zeros(1, dtype=torch.int64, device=device)
    token_to_req = torch.zeros(1, dtype=torch.int32, device=device)
    seq_lens = torch.ones(1, dtype=torch.int32, device=device)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    request_plan = build_qsa_request_plan(torch.tensor([0, 1]), 1, torch.tensor([True]))
    request_plan = prepare_qsa_union_batches(request_plan, seq_lens, seq_lens, table)
    output = torch.empty_like(query)
    dispatch_qsa_attention(query, key, value, indices, table, token_to_req, positions, seq_lens, output, request_plan)
    torch.testing.assert_close(output, torch.full_like(query, 2), rtol=0, atol=0)
