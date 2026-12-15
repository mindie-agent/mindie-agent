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
from pathlib import Path

import pytest
from mindie_agent.sim.catalog.checkpoint_reader import read_modelslim_description_file
from mindie_agent.sim.catalog.loading import CATALOG, load_model, resolve_catalog_alias
from mindie_agent.sim.frontend.driver import build_logical_graph
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.stack_solvers import _is_qsa_layer
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.stack_quant import resolve_checkpoint_tensor_abi
from mindie_agent.sim.spec.requests import PrefillRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
    WorkloadSpec,
)
from tests.profiler.live_npu_bench_support import require_live_npu

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _description(tmp_path: Path, weights: dict[str, str]) -> CheckpointQuantMap:
    descriptor = tmp_path / "quant_model_description.json"
    descriptor.write_text(json.dumps(weights), encoding="utf-8")
    return read_modelslim_description_file(descriptor, base_config={"torch_dtype": "bfloat16"}, chunk_size=31)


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
    assert tuple(
        checkpoint.resolve_raw_tag(
            f"model.layers.{layer}.self_attn.q_proj", source_native_layer_id=Slot.of(layer),
        ).value
        for layer in range(3)
    ) == ("W8A8_DYNAMIC", "FLOAT", "W8A8_MIX")
    assert tuple(
        resolve_checkpoint_tensor_abi(
            checkpoint.resolve_raw_tag(
                f"model.layers.{layer}.self_attn.q_proj", source_native_layer_id=Slot.of(layer),
            ).value,
            "bf16", role="colocated", is_routed_expert=Slot.of(False),
        ).weight_dtype
        for layer in range(3)
    ) == ("int8", "bf16", "int8")
    assert all(
        checkpoint.resolve_raw_tag(
            f"model.layers.{layer}.self_attn.o_proj", source_native_layer_id=Slot.of(layer),
        ).value == "FLOAT"
        and resolve_checkpoint_tensor_abi("FLOAT", "bf16", role="colocated", is_routed_expert=Slot.of(False)).weight_dtype == "bf16"
        for layer in range(3)
    )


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
    for key in (
        "model.layers.0.linear_attn.in_proj_qkvz",
        "model.layers.0.linear_attn.in_proj_ba",
        "model.layers.0.linear_attn.out_proj",
        "model.layers.0.mlp.shared_expert.gate_up_proj",
        "model.layers.0.mlp.shared_expert.down_proj",
    ):
        tag = checkpoint.resolve_raw_tag(key, source_native_layer_id=Slot.of(0)).value
        assert tag == "FLOAT"
        assert resolve_checkpoint_tensor_abi(tag, "bf16", role="colocated", is_routed_expert=Slot.of(False)).weight_dtype == "bf16"
    for key in ("model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.mlp.experts.down_proj"):
        tag = checkpoint.resolve_raw_tag(key, source_native_layer_id=Slot.of(0)).value
        assert tag == "W4A8_DYNAMIC"
        abi = resolve_checkpoint_tensor_abi(tag, "bf16", role="colocated", is_routed_expert=Slot.of(True))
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
    for key, layer, expected_tag, expected_w in (
        ("model.layers.0.linear_attn.in_proj_qkvz", 0, "W4A4_MXFP4", "fp4_e2m1"),
        ("model.layers.0.linear_attn.in_proj_ba", 0, "FLOAT", "bf16"),
        ("model.layers.0.linear_attn.out_proj", 0, "W4A4_MXFP4", "fp4_e2m1"),
        ("model.layers.0.mlp.gate_up_proj", 0, "W4A4_MXFP4", "fp4_e2m1"),
        ("model.layers.0.mlp.down_proj", 0, "FLOAT", "bf16"),
        ("model.layers.3.self_attn.qkv_proj", 3, "W4A4_MXFP4", "fp4_e2m1"),
        ("model.layers.3.self_attn.o_proj", 3, "FLOAT", "bf16"),
    ):
        tag = checkpoint.resolve_raw_tag(key, source_native_layer_id=Slot.of(layer)).value
        assert tag == expected_tag
        assert resolve_checkpoint_tensor_abi(tag, "bf16", role="colocated", is_routed_expert=Slot.of(False)).weight_dtype == expected_w


@pytest.mark.parametrize(("model", "tag"), (("qwen3.8-27b", "W4A4_MXFP4"), ("qwen3.6", "W8A8_MXFP8")))
def test_qwen_128k_mx_kv_packet_counts_payload_and_scales(tmp_path: Path, model: str, tag: str) -> None:
    checkpoint = _description(tmp_path, {
        "model_quant_type": tag,
        "kv_cache_type": "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL",
        "model.layers.3.self_attn.qkv_proj.weight": tag,
    })
    assert checkpoint.model_quant_type == tag
    assert checkpoint.cache_rule.kv_tag == "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"
    assert load_model(model).layers > 3


def test_qwen4exp_prefill_accounts_for_qsa_packing_operands() -> None:
    model = load_model("qwen4-exp-48l")
    assert sum(_is_qsa_layer(layer) for layer in model.layer_plans) == 12
    spec = SimulationSpec(
        model="qwen4-exp-48l",
        hardware=HardwareTarget(sku=_A5, num_devices=4),
        parallel=ParallelSpec(dp=1, tp=4, ep=4),
        opt=OptimizationSpec(quant="bf16"),
        workload=WorkloadSpec(prompt_tokens=16, output_tokens=1, concurrency=1),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    plan = next(layer for layer in scenario.model_spec.layer_plans if _is_qsa_layer(layer))
    built = build_logical_graph(resolve_step(scenario, PrefillRequest(bs=1, prompt_len=16)))
    pack, = (node for node in built.nodes_by_rank[0][1]
             if node.execution.lowering.native_kind == Slot.of(SymbolName("_pack_qsa_group_indices_kernel")))
    ratio = plan.index_kpool
    group_width = plan.index_topk // ratio
    assert pack.logical_outputs[0].shape == (16, group_width + ratio - 1)
    assert pack.logical_inputs[0].shape == (16, group_width)
    assert pack.logical_inputs[0].logical_bytes == 16 * group_width * dtype_bytes("int32")
    assert pack.logical_outputs[0].logical_bytes == math.prod(pack.logical_outputs[0].shape) * dtype_bytes("int32")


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

    plan = next(layer for layer in load_model("qwen4-exp-48l").layer_plans if _is_qsa_layer(layer))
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
