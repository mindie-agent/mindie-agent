# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural witnesses for Kimi DCP indexer ABIs and PP latent MoE."""

from dataclasses import replace
from math import log2, prod

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import SHARDED_QUANT_INDEXER_CANN_ALIAS
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, resolve_abi_registry
from mindie_agent.sim.hub.lowering import _compile_rank, _rank_inputs
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.frontend.indexer_call_contracts import (
    SparseIndexerContract,
    make_op,
)
from mindie_agent.sim.prediction.frontend.mla_candidate_merge import _emit_sharded_candidate_merge
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    SHARDED_FUSED_SORT_BITONIC_HALF,
    SHARDED_GATHER_VECTOR_OPS,
    SHARDED_PACK_VECTOR_OPS,
    SHARDED_RADIX_GATHER_STREAMS,
)
from mindie_agent.sim.prediction.frontend.moe_caller_plan import (
    MC2_PARTITION_KIND,
    configure_moe_caller,
)
from mindie_agent.sim.prediction.frontend.moe_transport_builders import select_token_partition
from mindie_agent.sim.prediction.lowering import Builder
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.step import RankOps, StepRequest

pytestmark = pytest.mark.tier0
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"
_A3 = "Ascend910_9362"
_ROWS = 3
_EVEN_ROWS = 4
_TOPK = 2048
_CTX = 8192


@pytest.mark.parametrize(("index_dtype", "abi", "values_dtype", "item_bytes", "passes"), [
    ("bf16", symbols.LightningIndexer, "fp32", 4, 4),
    ("int8", symbols.QuantLightningIndexerV2, "bf16", 2, 3),
])
def test_kimi_a5_dcp_indexer_scores(
    index_dtype: str, abi: str, values_dtype: str, item_bytes: int, passes: int,
) -> None:
    """Lower through the candidate merge, then exercise the wider-DCP radix path."""
    case = compose_case("kimi-k3.1", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 2, "dp": 1, "ep": 2, "dcp": 2, "sp": False,
        "enable_force_eplb": False, "indexer_kv_dtype": index_dtype,
        "enable_sfa_dcp_sharded_indexer": True,
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(
        StepRequest("decode", 1, _CTX, _EVEN_ROWS, scope="model", admission_mode=_PROBE),
    )
    environment = invocation.environment
    graph = invocation.logical_graph
    assert environment.feature_plan.moe.force_eplb_mode == "off"
    assert (graph.parallel.tp, graph.parallel.dp, graph.parallel.ep, graph.parallel.dcp) == (2, 1, 2, 2)
    bound_case = invocation.base.case
    topology = Topology(bound_case.machine, bound_case.runtime.parallel)
    for replica, nodes in graph.nodes_by_rank:
        ops = spine.expand_source_calls(invocation.graphs[replica], bound_case.runtime.kernels)
        merge = next(position for position, op in enumerate(ops) if op.op_id.endswith(".candidate_merge"))
        entry = RankOps(replica, ops[:merge + 1])
        kernels = tuple(_compile_rank(
            entry, nodes, environment.hardware, environment.stack_policy, environment.abi_snapshot,
            DefaultAbiCapabilityResolver(leaf_registry=spine.leaf_registry), graph, topology,
            Slot.of(environment.feature_plan), bound_case, invocation.graphs.request_views[replica],
            prepared=_rank_inputs(entry), prepared_replica=replica,
        ))
        indexer, = (op for op in kernels if op.abi_binding.aclnn_symbol == abi)
        assert indexer.validate_executable_abi().abi_verification_basis == "verified_shipping"
        scores, = (port for port in indexer.output_ports if port.port_name in {"candidate_scores", "sparse_values"})
        elements = prod(scores.logical_shape)
        assert scores.dtype == values_dtype
        assert scores.physical_bytes == elements * item_bytes
        assert indexer.declared_work.mte3_bytes == elements * (4 + item_bytes)
        leaf = spine.lower_kernel(indexer, environment.hardware).source
        score_store, = (
            access for stage, _ in leaf.stage_runs() for access in stage.hbm_accesses
            if access.direction == "write" and access.operand_port.present and access.operand_port.value.value == scores.port_name
        )
        assert score_store.logical_bytes == elements * item_bytes
        prepare, = (op for op in kernels if op.occurrence_key[-1].endswith(".candidate_sort_prepare"))
        assert prepare.validate_executable_abi().aclnn_symbol == "_prepare_local_sort_inputs"
        assert kernels[-1].validate_executable_abi().aclnn_symbol == "_merge_owner_prefix"
        score_input, = (port for port in prepare.input_ports if port.producer_port_name == scores.port_name)
        assert (score_input.dtype, score_input.physical_bytes) == (values_dtype, scores.physical_bytes)
        assert prepare.declared_work.hbm_read_bytes == elements * (4 + item_bytes)
        assert not any(
            op.abi_binding.aclnn_symbol == symbols.Cast
            and any(port.producer_port_name == scores.port_name for port in op.input_ports)
            for op in kernels
        )

    layer = next(layer for layer in case.model.layer_plans if layer.indexer)
    builder = Builder("indexer", layer, 0, (), case.model, "decode")
    caller = make_op(SparseIndexerContract(
        query_tokens=1, scanned_rows=_CTX, index_heads=layer.index_heads, index_dim=layer.index_dim,
        topk_items=_TOPK, cache_dtype=index_dtype, abi=abi, return_values=True,
    ), op_id="indexer.select")
    values, = (port for port in caller.ports.tensor_outputs if port.port.value == "sparse_values")
    assert values.dtype.value.value == values_dtype
    assert values.storage_bytes.value == _TOPK * item_bytes
    assert caller.mte3_bytes == _TOPK * (4 + item_bytes)
    builder.add(caller)
    _emit_sharded_candidate_merge(
        builder, caller.op_id, valid=1, index_topk=_TOPK, eff_dcp=8, runtime=case.runtime, machine=None,
    )
    pack, = (op for op in builder.ops if op.recipe == "candidate_pack")
    assert pack.execution.attention.sharded_fused_sort.value
    assert pack.mte2_bytes == _TOPK * (4 + item_bytes)
    log_k = log2(_TOPK)
    work_per_pass = (
        SHARDED_FUSED_SORT_BITONIC_HALF * log_k * (log_k + 1)
        + SHARDED_RADIX_GATHER_STREAMS * SHARDED_GATHER_VECTOR_OPS
    )
    assert pack.vector_ops == _TOPK * (passes * work_per_pass + SHARDED_PACK_VECTOR_OPS)


@pytest.mark.parametrize(("abi", "cache_dtype", "score_dtype"), [
    (symbols.LightningIndexer, "bf16", "fp32"),
    (symbols.InnerLightningIndexerV2, "bf16", "fp32"),
    (symbols.QuantLightningIndexerV2, "int8", "bf16"),
    (SHARDED_QUANT_INDEXER_CANN_ALIAS, "int8", "fp32"),
    (symbols.InnerQuantLightningIndexer, "int8", None),
])
def test_indexer_caller_scores_match_sealed_matrices(abi: str, cache_dtype: str, score_dtype: str | None) -> None:
    registry = resolve_abi_registry()
    for arch in ("A2", "A3", "A5"):
        entries = registry.lookup(abi, arch, available_only=False)
        assert entries
        matrix_scores = {
            output for entry in entries for outputs in entry.allowed_output_tuples
            for output in outputs if output.startswith("sparse_values:")
        }
        assert matrix_scores == ({f"sparse_values:{score_dtype}:ND"} if score_dtype else set())
    caller = SparseIndexerContract(
        query_tokens=1, scanned_rows=_CTX, index_heads=32, index_dim=128, abi=abi, cache_dtype=cache_dtype,
    )
    if score_dtype is None:
        with pytest.raises(ModelingError, match="sparse_indexer_sparse_values_abi"):
            make_op(replace(caller, return_values=True), op_id="indexer")
    else:
        op = make_op(replace(caller, return_values=True), op_id="indexer")
        output, = (port for port in op.ports.tensor_outputs if port.port.value == "sparse_values")
        assert output.dtype.value.value == score_dtype


def test_kimi_a3_pp2_latent_moe() -> None:
    case = compose_case("kimi-k3.1", _A3, options={
        "admission_mode": _PROBE, "layers": 3, "pp": 2, "tp": 2, "dp": 1, "ep": 2, "sp": False,
        "graph_capture_mode": "none",
    })
    _, _, even_graph, physical = compile_origin_step(
        case, StepRequest("decode", 1, 256, _EVEN_ROWS, scope="model", admission_mode=_PROBE),
    )
    physical.validate_executable_abis()
    assert (even_graph.parallel.pp, even_graph.parallel.tp, even_graph.parallel.ep) == (2, 2, 2)
    stages = set()
    for _, kernels in physical.kernels_by_rank:
        kernels_by_id = {op.occurrence_key[-1]: op for op in kernels}
        for op_id, down_kernel in kernels_by_id.items():
            if not op_id.endswith(".latent_down"):
                continue
            prefix = op_id.removesuffix(".latent_down")
            stages.add(down_kernel.occurrence_key[1])
            up_kernel = kernels_by_id[prefix + ".latent_up"]
            gather_kernel = kernels_by_id[prefix + ".mc2_tp_gather"]
            assert isinstance(down_kernel.spec, MatrixKernelSpec)
            assert isinstance(up_kernel.spec, MatrixKernelSpec)
            latent, hidden = down_kernel.spec.n, case.model.hidden_size
            assert 0 < latent < hidden
            assert (down_kernel.spec.m, down_kernel.spec.k) == (_EVEN_ROWS, hidden)
            assert (up_kernel.spec.m, up_kernel.spec.n, up_kernel.spec.k) == (_EVEN_ROWS, hidden, latent)
            assert gather_kernel.output_ports[0].logical_shape == (_EVEN_ROWS, latent)
            assert gather_kernel.declared_work.hccl_bytes == (_EVEN_ROWS // 2) * latent * dtype_bytes(case.model.activation_dtype)
    assert stages == {0, 1}
    odd_request = StepRequest("decode", 1, 256, _ROWS, scope="model", admission_mode=_PROBE)
    odd_graph = CanonicalOriginSpine(case).resolve_invocation(odd_request).logical_graph
    for _, nodes in odd_graph.nodes_by_rank:
        by_id = {node.op_id: node for node in nodes}
        order = {node.op_id: index for index, node in enumerate(nodes)}
        downs = [node for node in nodes if node.op_id.endswith(".latent_down")]
        assert downs
        for down in downs:
            prefix = down.op_id.removesuffix(".latent_down")
            layer = case.model.layer_plans[down.layer_idx]
            latent = layer.expert_latent_size
            assert latent and latent < case.model.hidden_size
            activation, = (node for node in nodes if node.op_id in {
                prefix + ".mc2_input_view", prefix + ".alltoall_input_view",
            })
            caller = activation.op_id.removesuffix("_input_view")
            logits = by_id[caller + "_logits_view"]
            gather = by_id[caller + "_tp_gather"]
            trim = by_id[caller + "_output_trim"]
            norm = by_id[prefix + ".latent_norm"]
            up = by_id[prefix + ".latent_up"]
            assert order[down.op_id] < order[activation.op_id] < order[gather.op_id]
            assert order[gather.op_id] < order[trim.op_id] < order[norm.op_id] < order[up.op_id]
            assert by_id[activation.data_deps[0]].data_deps == (down.op_id,)
            assert by_id[logits.data_deps[0]].data_deps == (prefix + ".router",)
            quantize = by_id[prefix + ".latent_up.quantize"]
            assert up.data_deps == (quantize.op_id,)
            assert quantize.data_deps == (norm.op_id,)
            assert norm.data_deps == (trim.op_id,)
            assert down.logical_outputs[0].shape == norm.logical_outputs[0].shape == (_ROWS, latent)
            assert activation.logical_outputs[0].shape == (2, latent)
            assert logits.logical_outputs[0].shape == (2, layer.num_experts)
            assert gather.logical_outputs[0].shape == (4, latent)
            assert trim.logical_outputs[0].logical_bytes == _ROWS * latent * dtype_bytes(case.model.activation_dtype)
            assert up.logical_outputs[0].shape == (_ROWS, case.model.hidden_size)


def test_explicit_transport_prevents_duplicate_mc2_partition() -> None:
    case = compose_case("kimi-k3.1", _A3, options={
        "admission_mode": _PROBE, "layers": 2, "pp": 2, "tp": 2, "dp": 1, "ep": 2, "sp": False,
    })
    layer = next(layer for layer in case.model.layer_plans if layer.ffn == "moe")
    runtime = replace(case.runtime, kernels={
        **case.runtime.kernels, "moe_transport": {"kind": "separate_quantized_payload"},
    })
    assert "moe_token_partition" not in runtime.kernels
    assert configure_moe_caller(
        runtime, case.model, layer, None,
        tokens=_ROWS, global_tokens=None, source_rows=None, sequence_plan=None, phase="decode",
    ) == (runtime, None)
    duplicate = replace(runtime, kernels={
        **runtime.kernels, "moe_token_partition": {"kind": MC2_PARTITION_KIND, "padding": "right_to_tp"},
    })
    with pytest.raises(ModelingError, match="mc2_tp_slice_disallows_separate_transport"):
        select_token_partition(duplicate, parallel=runtime.parallel, plan=layer, model=case.model, tokens=_ROWS)
