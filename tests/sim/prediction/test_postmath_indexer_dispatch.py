# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for independent index precision and TurboQuant KV packets."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import SHARDED_QUANT_INDEXER_ABI
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.catalog.hardware_family import normalize_hw_family
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir.cache_abi import CacheStateABI
from mindie_agent.sim.ir.leaf_specs import (
    SparseIndexerKernelSpec,
    index_score_selection_work,
    sort32_topk_work,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.checkpoint import (
    CacheQuantRule,
    CheckpointProvenance,
    CheckpointQuantMap,
)
from mindie_agent.sim.schema.json_wire import JsonValue
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack_cache_abi import resolve_checkpoint_cache_abis
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    SimulationSpec,
)
from mindie_agent.sim.spec import ParallelSpec as SpecParallelSpec
from tests.profiler.live_npu_bench_support import require_live_npu

_A3 = "Ascend910_9362"
_PHASE: Literal["decode"] = "decode"
_ROLE = "colocated"
_W8A8 = QuantSpec(
    "W8A8", weight_format="int8", activation_format="int8", expert_weight_format="int8",
    kv_dtype="int8", index_dtype="bf16", index_scale_dtype="none",
)


def _model(quant: QuantSpec = _W8A8, *, layers: int = 1) -> ModelSpec:
    model = load_model("deepseek-v3.2")
    return replace(model, layers=layers, layer_plans=tuple(model.layer_plans)[:layers], quant=Slot.of(quant))


def _checkpoint(rule: CacheQuantRule) -> CheckpointQuantMap:
    return CheckpointQuantMap(
        CheckpointProvenance("explicit-preset/w8a8", "explicit_synthetic_preset", origin="explicit_synthetic_preset"),
        native_float_dtype="bf16", model_quant_type="W8A8", cache_rule=rule,
    )


def _cache_abis(
    model: ModelSpec, rule: CacheQuantRule, opts: Mapping[str, JsonValue],
    *, speculative_k: int = 0,
) -> tuple[tuple[CacheStateABI, ...], tuple[CacheStateABI, ...]]:
    layers = tuple(model.layer_plans)
    if speculative_k > 0 and model.auxiliary.present and model.auxiliary.value.mtp.present:
        draft_plans = tuple(
            replace(plan, scope="draft")
            for plan in model.auxiliary.value.mtp.value.layer_plans[:speculative_k]
        )
        layers = (*layers, *draft_plans)
    idx_override = str(opts.get("indexer_kv_dtype", "") or "")
    idx_explicit = bool(opts.get("indexer_kv_dtype_explicit", False))
    kv, index, _ = resolve_checkpoint_cache_abis(
        layers,
        _checkpoint(rule),
        ParallelSpec(),
        "bf16",
        role=_ROLE,
        phase=_PHASE,
        default_index_tag=idx_override,
        index_tag_override_explicit=idx_explicit,
    )
    return kv, index


def test_compressed_index_work_matches_source_and_bound_kernel() -> None:
    spec = SparseIndexerKernelSpec(
        query_tokens=4, scanned_rows=266, compress_ratio=2, request_spans=((4, 532),),
    )
    assert spec.visible_pairs() == 1060
    assert sort32_topk_work(4, 272) == 4864
    assert index_score_selection_work(32771, 4, 32771) == 524336


@pytest.mark.tier0
@pytest.mark.parametrize("kv_tag", ["C8", "BF16", "FP8_E4M3"])
@pytest.mark.parametrize("index_tag", ["", "auto", "none", "BFLOAT16"])
def test_unquantized_index_has_independent_native_planes(kv_tag: str, index_tag: str) -> None:
    model = _model()
    kv, index = _cache_abis(model, CacheQuantRule(kv_tag=kv_tag, index_tag=index_tag), {})
    assert kv[0].planes[0].dtype == {"C8": "int8", "BF16": "bf16", "FP8_E4M3": "fp8_e4m3"}[kv_tag]
    assert tuple(plane.dtype for plane in index[0].planes) == ("bf16",)


@pytest.mark.tier1
@pytest.mark.parametrize("kv_dtype", ["int8", "bf16"])
def test_a3_w8a8_sparse_mla_lowers_without_index_quantization(kv_dtype: str) -> None:
    spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku=_A3, num_devices=2),
        parallel=SpecParallelSpec(tp=2, dp=1, ep=1),
        opt=OptimizationSpec(
            quant="w8a8",
            kv_cache_dtype=kv_dtype,
            indexer_kv_dtype="bf16",
            graph_capture="eager",
            force_eplb=False,
        ),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=256)), evaluate=False)
    compiled.physical_plan.validate_executable_abis()
    kernels = compiled.physical_plan.kernels_by_rank[0][1]
    selection, = (op for op in kernels if op.family == "indexer" and ".l0." in op.occurrence_key[-1])
    assert selection.abi_binding.aclnn_symbol == symbols.LightningIndexer
    assert isinstance(selection.spec, SparseIndexerKernelSpec)
    assert (selection.spec.query_dtype, selection.spec.cache_dtype) == ("bf16", "bf16")
    assert not [
        op.occurrence_key[-1] for op in kernels
        if "quant_lightning" in op.occurrence_key[-1]
    ]


@pytest.mark.tier0
@pytest.mark.parametrize(("arch", "dtype", "scale", "sharded_wrapper", "score_dtype"), [
    ("a3", "int8", "fp16", False, "bf16"),
    ("a3", "int8", "fp16", True, "fp32"),
    ("a5", "fp8_e4m3", "fp32", False, "bf16"),
])
def test_explicit_quantized_index_retains_its_score_abi(
    arch: str, dtype: str, scale: str, sharded_wrapper: bool, score_dtype: str,
) -> None:
    model = _model(replace(_W8A8, index_dtype=dtype, index_scale_dtype=scale))
    for rule, opts, expected_scale in (
        (CacheQuantRule(kv_tag="BF16", index_tag="BF16"), {"indexer_kv_dtype": dtype, "indexer_kv_dtype_explicit": True}, "fp32"),
        (CacheQuantRule(kv_tag="BF16", index_tag=dtype, index_scale_dtype=scale), {}, scale),
    ):
        _, index = _cache_abis(model, rule, opts)
        assert tuple(plane.dtype for plane in index[0].planes) == (dtype, expected_scale)
    abi = SHARDED_QUANT_INDEXER_ABI if sharded_wrapper else symbols.QuantLightningIndexerV2
    assert {
        output for entry in resolve_abi_registry().lookup(abi, arch.upper(), available_only=False)
        for outputs in entry.allowed_output_tuples for output in outputs if output.startswith("sparse_values:")
    } == {f"sparse_values:{score_dtype}:ND"}


@pytest.mark.tier0
def test_target_scoped_index_tag_preserves_native_and_quantized_layers() -> None:
    model = _model(layers=2)
    rule = CacheQuantRule(kv_tag="C8", index_tag="INT8", layer_scoped_index=((1, "auto"),))
    _, index = _cache_abis(model, rule, {})
    assert tuple(abi.planes[0].dtype for abi in index) == ("int8", "bf16")
    _, explicit_index = _cache_abis(
        model, rule, {"indexer_kv_dtype": "float16", "indexer_kv_dtype_explicit": True},
    )
    assert tuple(abi.planes[0].dtype for abi in explicit_index) == ("fp16", "fp16")


@pytest.mark.tier0
@pytest.mark.parametrize(("kv_tag", "expected_kv_dtype"), [("C8", "int8"), ("BF16", "bf16")])
def test_draft_index_tag_is_independent_of_draft_kv(kv_tag: str, expected_kv_dtype: str) -> None:
    model = replace(_model(), name="deepseek-v3.2-draft-policy")
    draft = model.auxiliary.value.mtp.value.layer_plans[0]
    native_id = draft.native_layer_id if draft.native_layer_id >= 0 else draft.index
    rule = CacheQuantRule(
        kv_tag="BF16", index_tag="INT8",
        draft_layer_scoped_kv=((native_id, kv_tag),),
        draft_layer_scoped_index=((native_id, "auto"),),
    )
    kv, index = _cache_abis(model, rule, {"spec_method": "mtp"}, speculative_k=1)
    target_idx, draft_idx = index
    assert (target_idx.scope, target_idx.planes[0].dtype) == ("target", "int8")
    assert (draft_idx.scope, tuple(plane.dtype for plane in draft_idx.planes)) == ("draft", ("bf16",))
    draft_kv, = (abi for abi in kv if abi.scope == "draft")
    assert draft_kv.planes[0].dtype == expected_kv_dtype


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_native_indexer_with_w8a8_c8_policy() -> None:
    torch, torch_npu = require_live_npu()
    arch = normalize_hw_family(torch.npu.get_device_name(torch.npu.current_device()))
    assert arch in {"a2", "a3", "a5"}
    model = _model()
    plan = model.layer_plans[0]
    _, index = _cache_abis(model, CacheQuantRule(kv_tag="C8"), {})
    assert index[0].planes[0].dtype == "bf16"

    device = torch.device("npu", torch.npu.current_device())
    rows = 128
    query = torch.ones((1, plan.index_heads, plan.index_dim), dtype=torch.bfloat16, device=device)
    weights = torch.ones((1, plan.index_heads), dtype=torch.bfloat16, device=device)
    key = torch.arange(rows, dtype=torch.bfloat16, device=device).view(rows, 1, 1)
    key = key.expand(rows, 1, plan.index_dim).contiguous()
    indices, *_ = torch_npu.npu_lightning_indexer(
        query, key, weights,
        actual_seq_lengths_query=torch.tensor([1], dtype=torch.int32, device=device),
        actual_seq_lengths_key=torch.tensor([rows], dtype=torch.int32, device=device),
        layout_query="TND", layout_key="TND", sparse_count=1, sparse_mode=0,
    )
    assert indices.dtype == torch.int32
    assert indices.item() == rows - 1
