# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock SSA/typed-contract parity tests for sparse MLA & candidate merge builders."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub.evaluator import leaf_occurrence
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, _hydrate_stage2_logical_nodes
from mindie_agent.sim.ir.bindings import CacheDtypeBinding, DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_contracts import OpPortContract, SequenceLengthPair
from mindie_agent.sim.ir.op_domain_contracts import AttentionIndexGeometry, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.total_values import JsonValue, Slot
from mindie_agent.sim.prediction.frontend.indexed_mla_builders import batch_analytic_ops_logical
from mindie_agent.sim.prediction.frontend.indexer_call_contracts import (
    SparseIndexerContract,
    make_op_logical,
)
from mindie_agent.sim.prediction.frontend.mla_candidate_merge import (
    bind_mxfp4_indexer_ports_logical,
    emit_sharded_candidate_merge_logical,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import MXFP4_INDEXER_NATIVE_KIND
from mindie_agent.sim.prediction.frontend.sparse_builders import (
    BF16_V2_IMPLEMENTATION,
    make_bf16_lightning_node_logical,
    strip_case,
)
from mindie_agent.sim.prediction.frontend.sparse_mla_builders import (
    METADATA_WORD_BYTES,
)
from mindie_agent.sim.prediction.frontend.sparse_mla_builders import (
    NATIVE as SPARSE_META_NATIVE,
)
from mindie_agent.sim.prediction.lowering import Builder
from mindie_agent.sim.prediction.operator_analysis import _target_ops_logical
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import (
    Case,
    SparseKvOffloadBudgetSpec,
    SparseKvOffloadOptions,
)
from mindie_agent.sim.schema.model_types import CachePageGroupSpec
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from tests.sim._support.operator_cases import sparse_mla_metadata_raw_case

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _glm53_case(sku: str, kv_cache_dtype: str) -> Case:
    if sku == _A5:
        return compose_case("glm-5.3-flash", sku, options={
            "layers": 4,
            "tp": 2,
            "ep": 4,
            "dp": 2,
            "quant": "w8a8_mxfp8",
            "kv_cache_dtype": kv_cache_dtype,
            "sp": True,
            "enable_flashcomm1": True,
            "enable_npugraph_ex": True,
            "enable_shared_expert_dp": True,
            "enable_fused_mc2": 3,
            "stack_version": StackReleasePin.ASCEND_V0340RC1.value,
            "admission_mode": _PROBE,
        })
    return compose_case("glm-5.3-flash", sku, options={
        "layers": 4,
        "tp": 2,
        "ep": 4,
        "dp": 2,
        "quant": "w8a8",
        "kv_cache_dtype": kv_cache_dtype,
        "sp": True,
        "enable_flashcomm1": True,
        "enable_npugraph_ex": True,
        "enable_shared_expert_dp": True,
        "stack_version": StackReleasePin.ASCEND_V0340RC1.value,
        "admission_mode": _PROBE,
    })


def test_sparse_mla_metadata_lower_emits_typed_vector_ops() -> None:
    raw = sparse_mla_metadata_raw_case()
    views = tuple(RequestView(f"r{idx}", 1, 4096, True, "decode") for idx in range(4))
    nodes = _target_ops_logical(parse_case(raw), views, "body", phase="decode")
    by_id = {node.op_id: node for node in nodes}
    build = by_id["s0.sparse_metadata_group0.build"]
    publish = by_id["s0.sparse_metadata_group0.publish"]

    expected_writes = float(1024 * METADATA_WORD_BYTES)
    assert build.semantic_kind == "attention_metadata"
    assert build.logical_outputs[0].shape == (1024,)
    assert build.logical_outputs[0].dtype == DTypeCode.INT32
    assert build.logical_outputs[0].logical_bytes == int(expected_writes)
    assert build.execution.lowering.native_kind == Slot.of(SymbolName(SPARSE_META_NATIVE))
    assert build.execution.lowering.invocation_class == Slot.of("aicpu")
    assert build.execution.lowering.metadata_call.present
    assert len(build.ports.tensor_outputs) == 1
    assert build.ports.tensor_outputs[0].port == PortName("metadata")
    assert build.ports.tensor_outputs[0].shape == Slot.of((1024,))
    assert build.ports.tensor_outputs[0].dtype == Slot.of(DTypeCode.INT32)
    assert build.logical_outputs[0].shape == (1024,)
    assert build.logical_outputs[0].dtype == DTypeCode.INT32
    assert build.logical_outputs[0].logical_bytes == int(expected_writes)
    assert build.source_boundary == "kernel"
    assert not build.ports.output_shape.present

    build_vals = produced_values_logical(build)
    assert len(build_vals) == 1
    assert build_vals[0]["output"] == "metadata"
    assert build_vals[0]["dtype"] == "int32"
    assert tuple(build_vals[0]["logical_shape"]) == (1024,)
    assert build_vals[0]["storage_bytes"] == expected_writes

    assert publish.semantic_kind == "copy"
    assert publish.data_deps == (build.op_id,)
    assert publish.logical_outputs[0].shape == (1024,)
    assert publish.logical_outputs[0].dtype == DTypeCode.INT32
    assert publish.logical_outputs[0].logical_bytes == int(expected_writes)
    assert publish.execution.memory.metadata_buffer_publication == Slot.of(True)
    pub_vals = produced_values_logical(publish)
    assert len(pub_vals) == 1
    assert pub_vals[0]["dtype"] == "int32"
    assert tuple(pub_vals[0]["logical_shape"]) == (1024,)
    assert pub_vals[0]["storage_bytes"] == expected_writes


@pytest.mark.parametrize(("sku", "kv_dtype", "expected_symbol"), [
    (_A3, "bf16", cann_symbols.SparseFlashAttentionVllm),
    (_A5, "bf16", cann_symbols.SparseFlashMla),
    (_A3, "int8", cann_symbols.KvQuantSparseFlashAttentionVllm),
    (_A5, "int8", cann_symbols.KvQuantSparseFlashAttentionVllm),
])
def test_glm53_nope_sparse_mla_physical_ports_and_aicpu_metadata(
    sku: str, kv_dtype: str, expected_symbol: str,
) -> None:
    case = _glm53_case(sku, kv_dtype)
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(
        StepRequest("decode", 1, 4096, 8, scope="model", admission_mode=_PROBE),
    )
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    conservation = plan.verify_work_conservation()
    assert conservation.present and conservation.value.is_clean

    r0_nodes = {node.op_id: node for node in inv.logical_graph.nodes_by_rank[0][1]}
    attn_node = r0_nodes["s0.l3.latent_attention_batch"]
    assert not attn_node.ports.output_shape.present
    assert attn_node.logical_outputs[0].shape[0] == 8
    if kv_dtype == "int8":
        assert attn_node.logical_outputs[0].shape == (8, 32, 512)
        assert len(attn_node.ports.tensor_outputs) == 1
        assert attn_node.ports.tensor_outputs[0].shape == Slot.of((8, 32, 512))
        assert attn_node.execution.attention.attention_contract.present

    kernels = plan.kernels_by_rank[0][1]
    attn_kernel = next(k for k in kernels if k.occurrence_key[-1] == "s0.l3.latent_attention_batch")
    assert attn_kernel.abi_binding.aclnn_symbol == expected_symbol
    assert tuple(attn_kernel.output_ports[0].logical_shape) == (8, 32, 512)
    assert attn_kernel.output_ports[0].dtype == DTypeCode.BF16

    if sku == _A5 and kv_dtype == "bf16":
        registry = DefaultLeafFamilyRegistry()
        meta_kernel = next(k for k in kernels if k.abi_binding.aclnn_symbol == cann_symbols.SparseFlashMlaMetadata)
        assert tuple(meta_kernel.output_ports[0].logical_shape) == (1024,)
        assert meta_kernel.output_ports[0].physical_bytes == 1024 * METADATA_WORD_BYTES
        occ = leaf_occurrence(meta_kernel, registry)
        prog = registry.lookup(occ).kernel.build_program(occ, plan.hardware_env)
        assert prog.lineage.core_type == "AICPU"
        assert prog.total_work.hbm_write_bytes == 1024 * METADATA_WORD_BYTES
        assert not prog.total_work.total_aiv_ops


def test_make_bf16_lightning_op_and_strip_case_preserve_typed_contracts() -> None:
    node = make_bf16_lightning_node_logical(
        query_rows=4, context=4096, heads=4, head_dim=128, topk=512,
        compression=4, page_size=128, weight_dtype="fp32",
        exchange_grant={"name": "li_ws", "bytes": 65536},
    )
    assert node.semantic_kind == "lightning_indexer"
    assert node.logical_outputs[0].shape == (4, 512)
    assert node.logical_outputs[0].dtype == DTypeCode.INT32
    assert node.logical_outputs[0].logical_bytes == 4 * 512 * 4
    assert node.ports.tensor_inputs[0].shape == Slot.of((4, 4, 128))
    assert node.ports.tensor_inputs[0].dtype == Slot.of(DTypeCode.BF16)
    assert not node.ports.output_shape.present
    assert tuple(p.port.value for p in node.ports.tensor_inputs) == ("query", "key", "weights")
    assert len(node.ports.tensor_outputs) == 1
    assert node.ports.tensor_outputs[0].port == PortName("indices")
    assert node.ports.tensor_outputs[0].shape == Slot.of((4, 1, 512))
    assert node.ports.tensor_outputs[0].dtype == Slot.of(DTypeCode.INT32)
    assert node.execution.lowering.implementation == Slot.of(BF16_V2_IMPLEMENTATION)
    assert node.execution.kernels.present and node.execution.kernels.value.sparse_indexer.present
    assert node.execution.kernels.value.workspace_bytes == Slot.of(65536.0)

    vals = produced_values_logical(node)
    assert len(vals) == 1
    assert (vals[0]["output"], vals[0]["dtype"], tuple(vals[0]["logical_shape"])) == ("indices", "int32", (4, 1, 512))

    case = _glm53_case(_A5, "bf16")
    base_group = CachePageGroupSpec(layers=(0,), tokens_per_page=128)
    base_groups: JsonValue = [base_group.to_wire_dict()]
    runtime = replace(
        case.runtime,
        memory={**case.runtime.memory, "cache_page_groups": [{"layers": [0], "resident_tokens": 0}]},
        execution_overrides=replace(
            case.runtime.execution_overrides,
            kv_pool_storage="paged",
            sparse_kv_offload=True,
            sparse_kv_offload_budget=Slot.of(
                SparseKvOffloadBudgetSpec(options=Slot.of(SparseKvOffloadOptions(enabled=Slot.of(True)))),
            ),
            sparse_kv_offload_base_page_groups=Slot.of((base_group,)),
        ),
    )
    model = replace(
        case.model,
        cache_policy=replace(case.model.cache_policy, sparse_kv_offload=True),
    )
    clean_model, clean_runtime = strip_case(model, runtime)
    assert clean_model.cache_policy.sparse_kv_offload is False
    assert clean_model.cache_policy.cache_allocator == case.model.cache_policy.cache_allocator
    assert clean_runtime.execution_overrides.sparse_kv_offload is False
    assert not clean_runtime.execution_overrides.sparse_kv_offload_budget.present
    assert not clean_runtime.execution_overrides.sparse_kv_offload_base_page_groups.present
    assert clean_runtime.execution_overrides.kv_pool_storage == "paged"
    assert clean_runtime.memory["cache_page_groups"] == base_groups


def test_indexed_mla_batch_analytic_ops_preserves_batch_shapes_and_iteration_joins() -> None:
    case = _glm53_case(_A5, "bf16")
    plan = next(p for p in case.model.layer_plans if p.attention == "mla" and p.indexer)
    views = (
        RequestView("r0", 1, 1024, True, "decode"),
        RequestView("r1", 1, 2048, True, "decode"),
    )
    builder = Builder("s0.l3", plan, 0, views, case.model, "decode")
    geom_base = AttentionIndexGeometry(
        logical_heads=Slot.of(32), physical_heads=Slot.of(32), head_dim=Slot.of(512), top_k=Slot.of(2048),
    )
    initial_nodes = []
    out_ids: list[str] = []
    for idx, view in enumerate(views):
        node = builder.work_logical(
            f"latent_attention{idx}", ("s0.l3.q_proj",), (view.q_len, view.context, 32, 512, 512),
            family="attention", dtype="bf16", flops=1024.0, vector=64.0, read=4096.0, write=2048.0,
            execution=OpExecutionContract(
                attention=OpAttentionContract(
                    kv_lora_rank=Slot.of(512),
                    indexed_attention_geometry=Slot.of(replace(
                        geom_base,
                        query_rows=Slot.of(view.q_len),
                        context_rows=Slot.of(view.context),
                        kv_lengths=(view.q_len + view.context,),
                    )),
                ),
            ),
        )
        initial_nodes.append(node)
        out_ids.append(node.op_id)
    runtime = replace(
        case.runtime,
        kernels={"programs": {"indexed_attention": {"kind": "indexed_attention_pipeline"}}},
    )
    batched_nodes, batched_ids = batch_analytic_ops_logical(
        tuple(initial_nodes), out_ids, runtime=runtime, views=views, prefix="s0.l3",
    )
    assert batched_ids == ("s0.l3.latent_attention_batch",)
    assert len(batched_nodes) == 1
    batched = batched_nodes[0]
    assert not batched.ports.output_shape.present
    assert batched.logical_outputs[0].shape[0] == 2
    assert batched.logical_outputs[0].shape == (2, 32, 512)
    assert len(batched.ports.tensor_outputs) == 1
    assert batched.ports.tensor_outputs[0].shape == Slot.of((2, 32, 512))
    assert batched.execution.attention.attention_batch == Slot.of(2)
    assert batched.execution.attention.sequences == (SequenceLengthPair(1, 1024), SequenceLengthPair(1, 2048))
    vals = produced_values_logical(batched)
    assert tuple(vals[0]["logical_shape"]) == (2, 32, 512)

    # Verify bind_iteration_joins=True preserves iteration_attention_join_rows across batched + sibling attention
    sibling = builder.work_logical(
        "latent_attention_tail", ("s0.l3.q_proj",), (1, 1024, 32, 512, 512),
        family="attention", dtype="bf16", flops=512.0, vector=32.0, read=2048.0, write=1024.0,
    )
    o_proj = builder.work_logical(
        "o_proj", (batched.op_id, sibling.op_id), (3, 4096, 16384),
        family="output_projection", dtype="bf16",
    )
    cache = CacheDtypeBinding(
        DTypeCode.BF16, Slot.of(DTypeCode.BF16), Slot.of(DTypeCode.BF16),
        DTypeCode.FP32, DTypeCode.BF16, False, "PA_BSND", "none",
    )
    hydrated = {
        node.op_id: node
        for node in _hydrate_stage2_logical_nodes(
            (*batched_nodes, sibling, o_proj), "decode", cache,
            model=case.model, bind_iteration_joins=True,
        )
    }
    assert hydrated[o_proj.op_id].logical_attrs.iteration_attention_join_rows == Slot.of(3)


@pytest.mark.parametrize(("sku", "dcp"), [
    (_A3, 2),
    (_A3, 4),
    (_A5, 2),
    (_A5, 4),
])
def test_kimi_k31_dcp_candidate_merge_typed_ports_and_parity(sku: str, dcp: int) -> None:
    case = compose_case("kimi-k3.1", sku, options={
        "admission_mode": _PROBE,
        "layers": 4,
        "tp": dcp,
        "dp": 1,
        "ep": dcp,
        "dcp": dcp,
        "sp": False,
        "enable_force_eplb": False,
        "enable_sfa_dcp_sharded_indexer": True,
    })
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(
        StepRequest("decode", 1, 8192, 4, scope="model", admission_mode=_PROBE),
    )
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    conservation = plan.verify_work_conservation()
    assert conservation.present and conservation.value.is_clean

    r0_nodes = inv.logical_graph.nodes_by_rank[0][1]
    pack_node = next(node for node in r0_nodes if node.op_id.endswith(".candidate_pack"))
    assert not pack_node.ports.output_shape.present
    assert len(pack_node.ports.tensor_outputs) == 1
    assert pack_node.ports.tensor_outputs[0].shape == Slot.of((4, 2048, 2))
    assert pack_node.ports.tensor_outputs[0].dtype == Slot.of(DTypeCode.INT32)

    kernels = {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}
    pack_k = kernels["s0.l3.candidate_pack"]
    gather_k = kernels["s0.l3.candidate_gather"]
    merge_k = kernels["s0.l3.candidate_merge"]
    assert tuple(pack_k.output_ports[0].logical_shape) == (4, 2048, 2)
    assert tuple(gather_k.output_ports[0].logical_shape) == (dcp, 4, 2048, 2)
    assert tuple(merge_k.output_ports[0].logical_shape) == (4, 2048)
    assert merge_k.abi_binding.aclnn_symbol == "_merge_owner_prefix"


def test_candidate_merge_all_pack_routes_and_mxfp4_ports_use_tensor_outputs() -> None:
    case = compose_case("kimi-k3.1", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 2, "dp": 1, "ep": 2, "dcp": 2, "sp": False,
    })
    plan = next(p for p in case.model.layer_plans if p.indexer)

    # 1. Non-presorted route (_unpack_candidates, topk != 2048) & fused-sort route (eff_dcp=8, topk=2048)
    for topk, eff_dcp, return_local, expected_merge in (
        (1024, 2, True, "_unpack_candidates"),
        (2048, 8, True, "_merge_owner_prefix"),
        (2048, 2, False, "_merge_candidates"),
    ):
        (caller,) = make_op_logical(SparseIndexerContract(
            query_tokens=2, scanned_rows=4096, index_heads=plan.index_heads, index_dim=plan.index_dim,
            topk_items=topk, cache_dtype="bf16", abi=cann_symbols.LightningIndexer, return_values=True,
        ), op_id="idx.select")
        emitted, updated_caller, last_merge = emit_sharded_candidate_merge_logical(
            (caller,), caller.op_id, prefix="idx", stage=0, layer=plan.index, requests=(), phase="decode",
            valid=2, index_topk=topk, eff_dcp=eff_dcp,
            runtime=case.runtime, machine=None, return_local=return_local,
        )
        select_node = updated_caller if updated_caller is not None else caller
        by_id = {select_node.op_id: select_node, **{node.op_id: node for node in emitted}}
        pack_node = by_id["idx.candidate_pack"]
        merge_node = by_id[last_merge]
        assert not select_node.ports.output_shape.present
        assert not pack_node.ports.output_shape.present
        assert len(pack_node.ports.tensor_outputs) == 1
        assert pack_node.ports.tensor_outputs[0].shape == Slot.of((2, topk, 2))
        assert tuple(produced_values_logical(pack_node)[0]["logical_shape"]) == (2, topk, 2)
        assert merge_node.execution.lowering.kernel == Slot.of(SymbolName(expected_merge))

    # 2. bind_mxfp4_indexer_ports_logical attaches typed tensor_outputs without ports.output_shape
    mxfp4_builder = Builder("mxfp4", plan, 0, (), case.model, "decode")
    q_node = mxfp4_builder.work_logical("q_index", (), (4, 32, 128), family="quantize", dtype="mxfp4")
    cache_node = mxfp4_builder.work_logical(
        "index_store", (q_node.op_id,), (4, 128), family="cache_store", dtype="mxfp4",
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(MXFP4_INDEXER_NATIVE_KIND))),
        ),
    )
    sel_node = mxfp4_builder.work_logical(
        "select", (q_node.op_id, cache_node.op_id), (4, 2048), family="sparse_indexer", dtype="bf16",
        ports=OpPortContract(),
    )
    bound_nodes = bind_mxfp4_indexer_ports_logical(
        (q_node, cache_node, sel_node), sel_node.op_id, q_node.op_id, cache_node.op_id, rows=4, topk=2048,
    )
    bound_sel = next(node for node in bound_nodes if node.op_id == sel_node.op_id)
    assert not bound_sel.ports.output_shape.present
    assert len(bound_sel.ports.tensor_outputs) == 1
    assert bound_sel.ports.tensor_outputs[0].shape == Slot.of((4, 2048))
    assert bound_sel.ports.tensor_outputs[0].dtype == Slot.of(DTypeCode.INT32)
    assert tuple(produced_values_logical(bound_sel)[0]["logical_shape"]) == (4, 2048)

    # 3. bind_mxfp4_indexer_ports_logical preserves pre-existing multi-port tensor_outputs
    multi_outputs = (
        TensorGeometry(PortName("sparse_indices"), Slot.of(DTypeCode.INT32), Slot.of((4, 2048))),
        TensorGeometry(PortName("candidate_scores"), Slot.of(DTypeCode.FP32), Slot.of((4, 2048))),
    )
    sel_multi = mxfp4_builder.work_logical(
        "select_multi", (q_node.op_id, cache_node.op_id), (4, 2048), family="sparse_indexer", dtype="bf16",
        ports=OpPortContract(primary_output=Slot.of(PortName("sparse_indices")), tensor_outputs=multi_outputs),
    )
    bound_multi_nodes = bind_mxfp4_indexer_ports_logical(
        (q_node, cache_node, sel_multi), sel_multi.op_id, q_node.op_id, cache_node.op_id, rows=4, topk=2048,
    )
    bound_multi = next(node for node in bound_multi_nodes if node.op_id == sel_multi.op_id)
    assert not bound_multi.ports.output_shape.present
    assert bound_multi.ports.tensor_outputs == multi_outputs
