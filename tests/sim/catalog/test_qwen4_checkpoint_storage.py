# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Qwen4 ModelSlim lookup planes, checkpoint precedence and per-TP storage."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.sim.catalog.checkpoint_reader import (
    KNOWN_MODELSLIM_CACHE_TAGS,
    KNOWN_MODELSLIM_WEIGHT_TAGS,
    EngramStorageMode,
    LocalCheckpointQuant,
    ModelSlimQuantTag,
    exact_tensor_bits,
    quant_spec_from_checkpoint_map,
    read_local_checkpoint_quant,
    read_modelslim_description_file,
)
from mindie_agent.sim.catalog.loading import CONFIG_DIR
from mindie_agent.sim.catalog.parameter_obligations import parameter_consumer_roles
from mindie_agent.sim.catalog.qwen4_exp import _lower_ple_logical
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.hub.abi.types import resolve_abi_registry
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver
from mindie_agent.sim.hub.lowering.abi_query import build_abi_query
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, canonical_sha256
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.vector.leaf import vector_program_ub_peak
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.resolve.scenario import resolve_bound_scenario, resolve_model_declaration
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.spec import (
    DecodeRequest,
    HardwareTarget,
    OptimizationSpec,
    PrefillRequest,
    RequestView,
    SimulationSpec,
)
from mindie_agent.sim.spec import ParallelSpec as RequestedParallel

pytestmark = pytest.mark.tier1

_TABLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
_SHARD = f"{_TABLE}.shard_0"


def _description(path: Path, tag: ModelSlimQuantTag = ModelSlimQuantTag.INT8_SYM) -> Path:
    records = {
        "model_quant_type": "W4A8_DYNAMIC",
        "kv_cache_type": "C8",
        "model.language_model.layers.1.self_attn.q_proj.weight": "W8A8_DYNAMIC",
        "model.language_model.layers.1.mlp.experts.0.gate_proj.weight": "W4A8_DYNAMIC",
        "model.language_model.layers.1.ple.ple_embedding.norm.weight": "FLOAT",
        **{f"{_TABLE}.shard_{i}.quant_type": tag.value for i in range(128)},
    }
    descriptor = path / "quant_model_description.json"
    descriptor.write_text(json.dumps(records), encoding="utf-8")
    return descriptor


def _plane(path: Path, key: str, dtype: str, shape: tuple[int, int]) -> None:
    size = exact_tensor_bits(shape, dtype) // 8
    header = json.dumps({key: {"dtype": dtype, "shape": shape, "data_offsets": [0, size]}}).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(size))


def _local(path: Path) -> LocalCheckpointQuant:
    return read_local_checkpoint_quant(path, native=DTypeCode.BF16, has_engram=True)


def test_modelslim_table_marker_survives_compression_and_float_neighbours(tmp_path: Path) -> None:
    qmap = read_modelslim_description_file(_description(tmp_path), base_config={"torch_dtype": "bfloat16"})
    quant = quant_spec_from_checkpoint_map(qmap)
    assert quant.engram_table_mode == EngramStorageMode.DEVICE_INT8_FP32
    assert quant.matrix_bytes(128, 128, "engram_table") == 128 * (128 + 4 * 4)
    assert quant.expert_weight_format == DTypeCode.INT4
    assert quant.weight_format == DTypeCode.INT8
    assert quant.kv_dtype == DTypeCode.INT8


@pytest.mark.parametrize("module", [_SHARD, "model.layers.0.ple_embedding", "model.layers.0.ngram_embedding"])
def test_header_only_pairs_exact_table_paths_across_shards(tmp_path: Path, module: str) -> None:
    _plane(tmp_path / "a.safetensors", f"{module}.weight", "I8", (2, 128))
    _plane(tmp_path / "b.safetensors", f"{module}.scale", "F32", (2, 4))
    evidence = _local(tmp_path)
    assert not evidence.description.present
    assert evidence.table_mode.value is EngramStorageMode.DEVICE_INT8_FP32
    _plane(tmp_path / "b.safetensors", f"{module}.scale", "F32", (2, 3))
    with pytest.raises(ModelingError, match="checkpoint_engram_scale_shape"):
        _local(tmp_path)


def _mxfp_description(path: Path) -> Path:
    records = {
        "model_quant_type": "W4A8_MXFP",
        "fa_quant_type": "FAKQuant",
        "model.language_model.layers.3.self_attn.q_proj.weight": "W8A8_MXFP8",
        "model.language_model.layers.3.mlp.experts.0.gate_proj.weight": "W4A8_MXFP",
        f"{_SHARD}.weight": "W8A8_MXFP8",
    }
    for layer in range(3, 40, 4):
        prefix = f"model.language_model.layers.{layer}.self_attn"
        records[f"{prefix}.quant_type"] = "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"
        records[f"{prefix}.indexer.quant_type"] = "QK_FP8_DYNAMIC"
        records[f"{prefix}.fa_v.scale"] = "FAQuant"
        records[f"{prefix}.fa_v.offset"] = "FAQuant"
    descriptor = path / "quant_model_description.json"
    descriptor.write_text(json.dumps(records), encoding="utf-8")
    return descriptor


def test_mxfp_kv_indexer_and_table_are_independent(tmp_path: Path) -> None:
    tag = ModelSlimQuantTag.decode("QK_FP8_DYNAMIC")
    assert tag is ModelSlimQuantTag.QK_FP8_DYNAMIC
    assert tag.value in KNOWN_MODELSLIM_CACHE_TAGS
    assert tag.value not in KNOWN_MODELSLIM_WEIGHT_TAGS
    assert not tag.table_mode.present
    assert tag.cache_dtype == DTypeCode.FP8_E4M3
    with pytest.raises(ModelingError, match="unknown_checkpoint_quant_tag"):
        ModelSlimQuantTag.decode("QK_FP8_DYNAMIC_UNKNOWN")
    qmap = read_modelslim_description_file(_mxfp_description(tmp_path), base_config={"torch_dtype": "bfloat16"})
    rule = qmap.cache_rule
    assert rule.layer_scoped_index == tuple((layer, tag.value) for layer in range(3, 40, 4))
    assert rule.kv_tag == "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL"
    assert rule.kv_scale_dtype == DTypeCode.FP8_E8M0
    assert rule.index_scale_dtype == DTypeCode.FP32
    quant = quant_spec_from_checkpoint_map(qmap)
    assert quant.index_dtype == DTypeCode.FP8_E4M3
    assert quant.kv_dtype == DTypeCode.FP8_E4M3
    assert quant.index_scale_dtype == DTypeCode.FP32
    assert quant.engram_table_mode is EngramStorageMode.DEVICE_MXFP8_E8M0
    assert quant.matrix_bytes(2, 128, "engram_table") == 2 * (128 + 4)
    _plane(tmp_path / "a.safetensors", f"{_SHARD}.weight", "F8_E4M3", (2, 128))
    _plane(tmp_path / "b.safetensors", f"{_SHARD}.weight_scale", "U8", (2, 4))
    assert _local(tmp_path).table_mode.value is EngramStorageMode.DEVICE_MXFP8_E8M0
    _plane(tmp_path / "b.safetensors", f"{_SHARD}.weight_scale", "F32", (2, 4))
    with pytest.raises(ModelingError, match="incompatible_weight_scale_planes"):
        _local(tmp_path)


def test_checkpoint_rejects_incomplete_mispaired_and_conflicting_table_planes(tmp_path: Path) -> None:
    _plane(tmp_path / "a.safetensors", f"{_SHARD}.weight", "I8", (2, 128))
    with pytest.raises(ModelingError, match="incompatible_weight_scale_planes"):
        _local(tmp_path)
    _plane(tmp_path / "b.safetensors", f"{_TABLE}.shard_1.scale", "F32", (2, 4))
    with pytest.raises(ModelingError, match="incompatible_weight_scale_planes"):
        _local(tmp_path)
    _plane(tmp_path / "b.safetensors", f"{_SHARD}.scale", "F32", (2, 4))
    _description(tmp_path, ModelSlimQuantTag.FLOAT)
    with pytest.raises(ModelingError, match="descriptor_header_mismatch"):
        _local(tmp_path)
    _description(tmp_path)
    assert _local(tmp_path).description.value.engram_table_mode == EngramStorageMode.DEVICE_INT8_FP32


def _request(path: Path, *, tp: int = 1, dp: int = 1, ep: int = 1) -> SimulationSpec:
    (path / "config.json").write_bytes((CONFIG_DIR / "qwen4-35b-a3b.json").read_bytes())
    return SimulationSpec(
        model=str(path), hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=tp * dp),
        parallel=RequestedParallel(tp=tp, dp=dp, ep=ep), admission_tier="structural_probe",
    )


@pytest.mark.parametrize(("tp", "dp", "ep"), [(1, 1, 1), (2, 1, 2), (4, 2, 4)])
def test_qwen4_bound_solver_retains_table_and_local_geometry(tmp_path: Path, tp: int, dp: int, ep: int) -> None:
    spec = _request(tmp_path, tp=tp, dp=dp, ep=ep)
    _description(tmp_path)
    model, options = resolve_model_declaration(spec)
    bound = resolve_bound_scenario(replace(spec, model=model.name, opt=options), model)
    explicit = resolve_scenario(spec.with_opt(quant="w4a8"))
    for solved in (bound, explicit):
        assert solved.quant.quant_method == "w4a8"
        assert solved.model_spec.engram.value.storage_mode == EngramStorageMode.DEVICE_INT8_FP32
        assert solved.model_spec.quant.value.engram_table_mode == EngramStorageMode.DEVICE_INT8_FP32
        assert solved.quant.kv_cache_dtype == DTypeCode.INT8
    assert bound.weight_layout == explicit.weight_layout
    table_bytes = model.engram.value.table_storage_bytes(node_rows=Slot.of(tp))
    assert explicit.weight_layout.max_stage_weight_bytes > table_bytes
    table = model.engram.value.tables[0]
    nodes, _ = _lower_ple_logical(
        prefix=f"s0.l{table.layer_id}", plan=model.layer_plans[table.layer_id], stage=0, deps="input",
        model=model, parallel=ParallelSpec(tp=tp, dp=dp, ep=ep), quant=model.quant.value, mode="decode",
        padded_tokens=1, views=(), runtime=EMPTY_SLOT,
    )
    lookup = nodes[1]
    assert f"ple_table_{table.table_id}" in parameter_consumer_roles(lookup)
    call = lookup.execution.lowering.native_implementation.value
    assert [p.dtype.value for p in call.inputs] == [DTypeCode.INT8, DTypeCode.FP32, DTypeCode.INT64]
    assert call.inputs[0].shape.value == (table.rows // tp, 128)
    assert call.inputs[1].shape.value == (table.rows // tp, 4)
    assert lookup.execution.memory.random_row_cache_line_bytes.value == (16 // tp) * (128 + 4 * 4)


@pytest.mark.parametrize(("mode", "interleaved"), [
    (EngramStorageMode.DEVICE_INT8_FP32, False),
    (EngramStorageMode.DEVICE_INT8_FP32, True),
    (EngramStorageMode.DEVICE_MXFP8_E8M0, False),
])
def test_qwen4_mixed_query_and_index_rows_follow_the_selected_attention_kernel(
    tmp_path: Path, mode: EngramStorageMode, interleaved: bool,
) -> None:
    spec = _request(tmp_path).with_expert(layers=4).with_opt(graph_capture="full_decode_only")
    if mode.device_int8:
        _description(tmp_path)
    else:
        _mxfp_description(tmp_path)
    scenario = resolve_scenario(spec)
    first = RequestView.create("d0", 1, 128000, True, "decode")
    second = RequestView.create("d1", 1, 127500, True, "decode")
    prompt = RequestView.create("p0", 126, 127874, True, "prefill")
    views = (first, prompt, second) if interleaved else (first, second, prompt)
    groups = ((first,), (prompt,), (second,)) if interleaved else ((first, second), (prompt,))
    if not mode.device_int8:
        groups = (views,)
    step = resolve_step(scenario, PrefillRequest(bs=len(views), prompt_len=128000, request_views=views))
    compiled = admit_and_compile_step(step)
    plan = compiled.physical_plan
    assert plan.verify_work_conservation().value.is_clean
    nodes = {node.op_id: node for node in compiled.verified_program.graph.nodes_by_rank[0][1]}
    kernels = tuple(kernel for kernel in plan.kernels_by_rank[0][1] if kernel.occurrence_key[-1].endswith(".attn"))
    gate = nodes["s0.l3.output_gate"]
    assert len(kernels) == len(groups)
    assert gate.requests == tuple(view.request_id for view in views)
    spine = CanonicalOriginSpine.from_deployment(compiled.build_result.deployment, deployment_primitives(scenario))
    offset = 0
    for kernel, group in zip(kernels, groups, strict=True):
        node = nodes[kernel.occurrence_key[-1]]
        assert node.op_id in gate.data_deps
        assert node.requests == tuple(view.request_id for view in group)
        rows = sum(view.q_len for view in group)
        inputs = {port.port.value: port for port in node.ports.tensor_inputs}
        for port in (inputs["q"], inputs["sparse_indices"]):
            layout = port.layout.value
            assert port.shape.value[0] == rows
            assert layout.offset == offset * layout.strides[0]
        assert inputs["sparse_indices"].producer.value.value == "s0.l3.index_pack"
        assert kernel.capture_mode == "eager"
        assert kernel.spec.sequences == tuple((view.q_len, 2048) for view in group)
        if mode.device_int8:
            assert node.role == kernel.spec.phase == group[0].phase
            assert kernel.abi_binding.implementation_id == "fused_infer_attention_score"
        else:
            assert node.role == "mixed"
            assert kernel.abi_binding.implementation_id == "qfa_mxfp8_tnd"
        assert spine.lower_kernel(kernel, plan.hardware_env).source.total_work.hbm_read_bytes > 0
        offset += rows
    assert offset == sum(view.q_len for view in views)


@pytest.mark.parametrize(("tp", "dp", "ep"), [(1, 1, 1), (4, 2, 4)])
@pytest.mark.parametrize(("mode", "dtype", "quant_mode", "scale_dtype", "scale_bytes"), [
    (EngramStorageMode.DEVICE_INT8_FP32, "int8", "per_channel_int8", "fp32", 4),
    (EngramStorageMode.DEVICE_MXFP8_E8M0, "fp8_e4m3fn", "mx_fp8", "fp8_e8m0", 1),
])
def test_ple_int8_admits_only_the_declared_lookup_ports(
    tmp_path: Path, tp: int, dp: int, ep: int,
    mode: EngramStorageMode, dtype: str, quant_mode: str, scale_dtype: str, scale_bytes: int,
) -> None:
    spec = _request(tmp_path, tp=tp, dp=dp, ep=ep).with_expert(layers=2)
    if mode is EngramStorageMode.DEVICE_INT8_FP32:
        _description(tmp_path)
        spec = spec.with_opt(quant="w4a8")
    else:
        _mxfp_description(tmp_path)
    scenario = resolve_scenario(spec)
    assert scenario.model_spec.quant.value.engram_table_mode is mode
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=dp, ctx=128000)))
    assert not scenario.weight_layout.engram_cpu_offload
    assert not compiled.build_result.deployment.runtime.engram_cpu_offload
    assert compiled.verified_program.graph.checkpoint_quant.cache_state_abi.engram_residency == "hbm"
    graph, env = compiled.verified_program.graph, compiled.environment
    nodes = {node.op_id: node for node in graph.nodes_by_rank[0][1]}
    lookup = nodes["s0.l1.ple_device_lookup_t0"]
    query = build_abi_query(lookup, env.hardware, env.abi_snapshot, graph, EMPTY_SLOT, (), (), nodes).value
    assert query.abi_id == "_engram_int8_gather_dequant_kernel"
    assert query.graph_motif == "engram_int8_lookup"
    assert query.world_size == 1 and query.rank_placement == "local"
    rows = scenario.model_spec.engram.value.tables[0].rows // tp
    assert [(p.role, p.dtype, p.quant_mode, p.scale_dtype, p.shape) for p in query.operands] == [
        ("weight", dtype, quant_mode, scale_dtype, (rows, 128)),
        ("scale", scale_dtype, "dense", "none", (rows, 4)),
        ("ids", "int64", "none", "none", (16,)),
    ]
    registry = resolve_abi_registry()
    verdict = registry.verify(query)
    assert (verdict.status, verdict.matched_entry_id) == ("admitted_shipping", "a5_triton_engram_int8_lookup")
    plan = compiled.physical_plan
    assert plan.verify_work_conservation().value.is_clean
    kernel = next(k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == lookup.op_id)
    assert kernel.abi_binding.abi_verification_basis == "verified_shipping"
    assert kernel.abi_binding.abi_id == query.abi_id
    assert kernel.abi_binding.device_kernel_expansion == (query.abi_id,)
    spine = CanonicalOriginSpine.from_deployment(compiled.build_result.deployment, deployment_primitives(scenario))
    program = spine.lower_kernel(kernel, plan.hardware_env).source
    work = program.total_work
    hits = 16 // tp
    assert kernel.input_ports[0].physical_bytes == rows * 128
    assert kernel.input_ports[1].physical_bytes == rows * 4 * scale_bytes
    assert kernel.input_ports[2].producer_op_id == "s0.l1.ple_ngram_ids_t0"
    reads = [access.logical_bytes for stage, repeats in program.stage_runs() for access in stage.hbm_accesses
             for _ in range(repeats) if access.direction == "read"]
    assert reads == [hits * 128, hits * 4 * scale_bytes, 16 * 8]
    burst = plan.hardware_env.microarch.value.hbm_burst_granule_bytes
    assert work.hbm_read_bytes == sum((size + burst - 1) // burst * burst for size in reads)
    assert work.hbm_write_bytes == 16 * 128 * 2
    assert work.total_aiv_ops == hits * 128 * 3 + (0 if mode.device_int8 else hits * 4)
    weight, scale, ids = query.operands
    assert weight.group_shape == (() if mode.device_int8 else (32,))
    for invalid in (
        (replace(weight, quant_mode="dense", scale_dtype="none"), scale, ids),
        (weight, replace(scale, dtype="fp8_e8m0" if mode.device_int8 else "fp32"), ids),
        (weight, scale, replace(ids, dtype="int32")),
        (weight, scale, replace(ids, quant_mode="dense")),
    ):
        bad = replace(query, operands=invalid)
        rejected = registry.verify(bad)
        assert rejected.status == "rejected_abi"
        assert rejected.rejection_reason.startswith("rejected_dtype:operand_tuple_mismatch:")
        with pytest.raises(UnmodeledCapabilityError, match="operand_tuple_mismatch"):
            DefaultAbiCapabilityResolver().resolve_abi(
                logical_op=lookup, hw=env.hardware, cann_abi_snapshot=env.abi_snapshot,
                stack_policy=env.stack_policy, quant_binding=env.checkpoint_quant.layer_bindings[1],
                requested_layout="ND", abi_query=Slot.of(bad),
            )


@pytest.mark.parametrize(("mode", "scale_bytes"), [
    (EngramStorageMode.DEVICE_INT8_FP32, 4),
    (EngramStorageMode.DEVICE_MXFP8_E8M0, 1),
])
def test_sharded_ple_prefill_streams_ids_and_preserves_full_traffic(
    tmp_path: Path, mode: EngramStorageMode, scale_bytes: int,
) -> None:
    spec = _request(tmp_path, tp=4, dp=2, ep=4).with_expert(layers=2)
    if mode.device_int8:
        _description(tmp_path)
    else:
        _mxfp_description(tmp_path)
    scenario = resolve_scenario(spec)
    step = resolve_step(scenario, PrefillRequest(bs=1, prompt_len=8192))
    compiled = admit_and_compile_step(step)
    plan = compiled.physical_plan
    assert plan.verify_work_conservation().value.is_clean
    kernel = next(k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l1.ple_device_lookup_t0")
    arch = plan.hardware_env.microarch.value
    ids = kernel.input_ports[2]
    assert ids.physical_bytes == 8 * ids.logical_shape[0] > arch.ub_bytes
    assert kernel.spec.kind == "vector_norm"
    vector = kernel.spec.vector_terms.value
    assert vector.row_index_stream.value == PortName("ids")
    assert vector.inputs[2][1] == ids
    hits = ids.logical_shape[0] // 4
    assert vector.independent_rows == hits
    spine = CanonicalOriginSpine.from_deployment(compiled.build_result.deployment, deployment_primitives(scenario))
    program = spine.lower_kernel(kernel, plan.hardware_env).source
    assert 0 < program.memory_delta.ub_peak_bytes <= arch.ub_bytes
    work = program.total_work
    assert work.hbm_read_bytes == hits * (128 + 4 * scale_bytes) + ids.physical_bytes
    assert work.hbm_write_bytes == ids.logical_shape[0] * 128 * 2
    assert work.total_aiv_ops == hits * (128 * 3 + (0 if mode.device_int8 else 4))
    with pytest.raises(ModelingError, match="invalid_vector_row_index_stream"):
        replace(vector, row_index_stream=Slot.of(PortName("weight")))
    shared = replace(vector, row_index_stream=EMPTY_SLOT)
    assert canonical_sha256(shared) != canonical_sha256(vector)
    with pytest.raises(ModelingError, match="vector_ssa_minimum_tile_exceeds_ub"):
        vector_program_ub_peak(shared, arch.aiv_count, arch.ub_bytes)


def test_header_only_storage_survives_nonfloat_preset_but_not_bf16_override(tmp_path: Path) -> None:
    spec = _request(tmp_path)
    _plane(tmp_path / "a.safetensors", f"{_SHARD}.weight", "I8", (2, 128))
    _plane(tmp_path / "b.safetensors", f"{_SHARD}.scale", "F32", (2, 4))
    quantized = resolve_scenario(spec.with_opt(quant="w4a8"))
    assert quantized.model_spec.engram.value.storage_mode == EngramStorageMode.DEVICE_INT8_FP32
    assert quantized.model_spec.quant.value.engram_table_mode == EngramStorageMode.DEVICE_INT8_FP32
    _description(tmp_path)
    native = resolve_scenario(replace(spec, opt=OptimizationSpec(quant="bf16")))
    assert native.quant.weight_dtype == DTypeCode.BF16
    assert native.model_spec.engram.value.storage_mode == EngramStorageMode.DEVICE_BF16
    assert native.model_spec.quant.value.engram_table_mode == EngramStorageMode.DEVICE_BF16
    assert quantized.weight_layout.per_rank_weight_bytes < native.weight_layout.per_rank_weight_bytes


@pytest.mark.live_npu
@pytest.mark.case_timeout(75)
@pytest.mark.skipif(os.getenv("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
@pytest.mark.parametrize("mxfp8", [False, True], ids=["int8-fp32", "mxfp8-e8m0"])
def test_qwen4_ple_gather_on_leased_die(mxfp8: bool) -> None:
    """Verify owned rows, disjoint vocabulary ranges and untouched head padding on the shipping kernel."""
    mask = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    assert all(item.strip().isdecimal() for item in mask)
    import torch
    import torch_npu

    torch_npu.npu.set_device(0)  # First local ordinal inside the coordinator's mask.
    lookup = pytest.importorskip("vllm_ascend.ops.triton.engram_lookup")
    width, group = 128, 32
    codes = (torch.arange(3 * width).reshape(3, width) % 15 - 7).float()
    scales = torch.tensor([[0.5, 1.0, 2.0, 4.0], [2.0, 0.5, 1.0, 2.0], [1.0, 4.0, 0.5, 2.0]])
    weights = codes.to(torch.float8_e4m3fn if mxfp8 else torch.int8)
    factors = (scales.log2() + 127).to(torch.uint8) if mxfp8 else scales
    ids = torch.tensor([[8, 7, 9, 8], [8, 10, 6, 8]], dtype=torch.int64)
    result = torch.full((2, 4, width), -33.0, dtype=torch.bfloat16)
    expected = result.clone()
    expected[:, :2].zero_()
    expected[0, :2] = (codes * scales.repeat_interleave(group, dim=1))[[0, 2]].bfloat16()
    output = result.to("npu")
    lookup._engram_int8_gather_dequant_kernel[(4,)](
        weights.to("npu"), factors.to("npu"), ids.to("npu"), output,
        4, 7, 10, ids.stride(0), WIDTH=width, GROUP=group, HEAD_START=1,
        LOCAL_HEADS=2, PAD_HEADS=4, QUANTIZED=True, MXFP8=mxfp8,
    )
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
