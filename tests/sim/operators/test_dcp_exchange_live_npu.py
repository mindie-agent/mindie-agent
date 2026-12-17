# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Reconcile DCP packets end to end and verify the pack/merge kernels on one leased die."""

from __future__ import annotations

import importlib
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path

import mindie_agent.sim as sim
import pytest
from mindie_agent.profiler.reconcile.ingest import read_kernel_details
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.frontend.common import build_step_capture_intent
from mindie_agent.sim.frontend.driver import build_logical_graph
from mindie_agent.sim.frontend.spmd import (
    emit_dcp_output_exchange_and_lse_merge,
    plan_spmd_sharding,
)
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError
from mindie_agent.sim.ir.conservation import admit_logical_graph
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CollectiveKernelSpec,
    VectorNormKernelSpec,
    prolog_vector_work,
)
from mindie_agent.sim.ir.physical_plan import kernel_work_totals
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.collectives import CollectiveLeaf
from mindie_agent.sim.resolve.step import ResolvedStep
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids


def _step(model: str, tokens: int, ranks: int, pin: str, replicate: bool, dp: int = 1, pcp: int = 1) -> ResolvedStep:
    spec = sim.SimulationSpec(
        model=model,
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=ranks * dp * pcp),
        parallel=sim.ParallelSpec(tp=ranks, ep=ranks, dcp=ranks, dp=dp, pcp=pcp, dcp_q_replicate=replicate),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin=pin),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    return sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=tokens, ctx=512))


@pytest.mark.tier0
@pytest.mark.parametrize(("sparse", "tokens", "ranks", "pin", "replicate", "dp", "symbol"), [
    (True, 1, 2, "rc1", False, 1, "_pack_t1_peer"),
    (False, 1, 2, "nightly", True, 1, "_pack_t1_peer"),
    (True, 3, 4, "nightly", True, 1, "_pack_token_peer"),
    (False, 4, 4, "rc1", False, 1, "_pack_token_peer"),
    (True, 256, 2, "nightly", False, 1, "_pack_token_peer"),
    (True, 257, 2, "rc1", False, 2, "_pack_token_peer_tiled"),
    (False, 320, 2, "nightly", False, 1, "_pack_token_peer_tiled"),
])
def test_dcp_physical_exchange_conserves_directional_bytes_and_statistics(
    sparse: bool, tokens: int, ranks: int, pin: str, replicate: bool, dp: int, symbol: str,
) -> None:
    """The send buffer contains the self shard. TX and RX each omit it exactly once."""
    step = _step("deepseek-v3.2" if sparse else "deepseek-v3", tokens, ranks, pin, replicate, dp)
    assert step.scenario.parallel.dcp_q_replicate is (replicate and not sparse)
    normalized = any(n.field_path == "parallel.dcp_q_replicate" for n in step.scenario.receipt.normalizations)
    assert normalized is (sparse and replicate)
    compiled = admit_and_compile_step(step)
    receipt = compiled.evaluated_origin.value
    assert receipt.subgraph_conservation.value.is_clean
    assert compiled.physical_plan.verify_work_conservation().value.is_clean
    issued = {row.occurrence_key: row.issued_work.value for row in receipt.kernels}
    heads, width = 128, 512
    local = heads // ranks
    peer_bytes = tokens * local * (width * 2 + 4)
    wire_bytes = peer_bytes * (ranks - 1)
    stats = ("softmax_max", "softmax_sum") if sparse else ("lse",)
    graph = compiled.verified_program.graph
    assert len(graph.nodes_by_rank) == len(compiled.physical_plan.kernels_by_rank) == dp
    for _, nodes in graph.nodes_by_rank:
        by_id = {n.op_id: n for n in nodes}
        assert ("s0.l0.dcp_query_allgather" in by_id) is (sparse or not replicate)
        attention = by_id["s0.l0.attn"]
        assert attention.logical_outputs[0].shape == (tokens, heads, width)
        assert by_id["s0.l0.dcp_output_pack"].input_producers == tuple(
            (i, attention.op_id, name) for i, name in enumerate(("output", *stats))
        )
        collective = by_id["s0.l0.dcp_output_alltoall"]
        assert collective.sharding.wire_bytes.value == wire_bytes
        assert collective.execution.memory.api_bytes_per_rank.value == peer_bytes * ranks
        assert collective.execution.memory.row_bytes.value == peer_bytes
        assert by_id["s0.l0.dcp_lse_merge"].logical_outputs[0].shape == (tokens, local, width)
    for _, kernels in compiled.physical_plan.kernels_by_rank:
        if not sparse:
            prolog, = (k.spec for k in kernels if isinstance(k.spec, AttentionKernelSpec) and k.spec.prolog.present)
            projection_heads = heads if replicate else local
            assert prolog.num_q_heads == projection_heads
            # Two weighted RMSNorms, one rotary key and one rotary query per projected head.
            # RMSNorm has three products per lane, a mean and epsilon per vector, and one rsqrt.
            lanes = 1536 + 512
            assert prolog_vector_work(prolog) == (
                tokens * (3 * lanes + 4 + 6 * (projection_heads + 1) * 64),
                tokens * (lanes - 2),
                tokens * 2,
            )
        pack, = (k for k in kernels if k.occurrence_key[-1].endswith(".dcp_output_pack"))
        exchange, = (k for k in kernels if k.occurrence_key[-1].endswith(".dcp_output_alltoall"))
        assert pack.abi_binding.abi_id == symbol
        assert isinstance(pack.spec, VectorNormKernelSpec)
        assert tuple(p.producer_port_name for p in pack.input_ports) == ("output", *stats)
        assert pack.output_ports[0].logical_shape == (ranks, peer_bytes // 4)
        program = pack.spec.triton_program.value
        assert program.grid_programs == ranks and not program.tail_work.present
        assert [t.rows * t.row_bytes for t in program.work.reads] == [
            tokens * local * width * 2, *(tokens * local * 4 for _ in stats),
        ]
        assert sum(t.rows * t.row_bytes for t in program.work.writes) == peer_bytes
        # MAX + log(SUM) is one FP32 add and one logarithm. LSE itself is a bit copy.
        ops = tokens * local if sparse else 0
        assert program.work.vector_ops == program.work.sfu_ops == ops
        assert kernel_work_totals(pack) == (0, 2 * ops * ranks)
        assert issued[pack.occurrence_key].aiv_ops == 2 * ops * ranks
        assert isinstance(exchange.spec, CollectiveKernelSpec)
        assert exchange.spec.payload_bytes == peer_bytes * ranks == pack.output_ports[0].payload_bytes
        assert exchange.input_ports[0].payload_bytes == exchange.output_ports[0].payload_bytes == peer_bytes * ranks
        leaf = CollectiveLeaf().build_program(exchange, compiled.environment.hardware)
        counters: Counter[str] = Counter()
        for stage, repeats in leaf.stage_runs():
            for delivery in stage.deliveries:
                counters[delivery.counter_id] += int(delivery.amount) * repeats
        assert counters["hccl_tx_bytes"] == counters["hccl_rx_bytes"] == wire_bytes
        assert issued[exchange.occurrence_key].hccl_bytes == wire_bytes


@pytest.mark.tier0
@pytest.mark.parametrize(("heads", "local", "max_port", "sum_source", "error"), [
    (128, 128, "softmax_max", "attn", "dcp_output_head_partition"),
    (127, 64, "softmax_max", "attn", "dcp_output_head_partition"),
    (128, 64, "softmax_sum", "attn", "dcp_statistic_binding"),
    (128, 64, "softmax_max", "other", "dcp_statistic_binding"),
])
def test_dcp_rejects_duplicated_heads_and_misbound_statistics(
    heads: int, local: int, max_port: str, sum_source: str, error: str,
) -> None:
    step = _step("deepseek-v3.2", 1, 2, "nightly", False)
    partial = TensorValue("attn", DTypeCode.BF16, TensorLayout.contiguous((1, heads, 512)), "output")
    layout = TensorLayout.contiguous((1, heads))
    with pytest.raises(ModelingError, match=error):
        emit_dcp_output_exchange_and_lse_merge(
            partial, lse=TensorValue("attn", DTypeCode.FP32, layout, max_port),
            softmax_sum=Slot.of(TensorValue(sum_source, DTypeCode.FP32, layout, "softmax_sum")),
            cp_plan=plan_spmd_sharding(step).cp_plan, local_heads=local, layer_idx=0, prefix="s0.l0", stage=0,
            role="decode", requests=("r",), replica=0, capture_intent=build_step_capture_intent(step),
        )


@pytest.mark.tier0
@pytest.mark.parametrize("ranks", [2, 4])
def test_dcp_pcp_gathers_only_after_tp_exchange(ranks: int) -> None:
    """Generic BF16 encodes one LSE with four lanes. PCP contributes independent KV partitions."""
    tokens, pcp = 4, 2
    step = _step("deepseek-v3", tokens, ranks, "nightly", True, pcp=pcp)
    assert not step.scenario.parallel.dcp_q_replicate
    tp_group, local = ranks // pcp, 128 // ranks
    by_id = {n.op_id: n for n in build_logical_graph(step).nodes_by_rank[0][1]}
    peer = (local, tokens, 512 + 4)
    assert by_id["s0.l0.dcp_output_pack"].logical_outputs[0].shape == (tp_group, *peer)
    if tp_group > 1:
        query = by_id["s0.l0.dcp_query_allgather"]
        assert query.sharding.group_axis.value.value == "dcp_tp"
        assert query.sharding.comm_group_size.value == tp_group
        assert query.logical_outputs[0].shape == (local * tp_group, tokens, 512 + 64)
        exchange = by_id["s0.l0.dcp_output_alltoall"]
        assert exchange.sharding.group_axis.value.value == "dcp_a2a"
        assert exchange.sharding.comm_group_size.value == tp_group
        peer_bytes = local * tokens * (512 * 2 + 8)
        assert exchange.execution.memory.api_bytes_per_rank.value == peer_bytes * tp_group
        assert exchange.sharding.wire_bytes.value == peer_bytes * (tp_group - 1)
    else:
        assert "s0.l0.dcp_output_alltoall" not in by_id and "s0.l0.dcp_query_allgather" not in by_id
        assert admit_and_compile_step(step).evaluated_origin.value.subgraph_conservation.value.is_clean
    gather = by_id["s0.l0.dcp_pcp_allgather"]
    assert gather.sharding.comm_group_size.value == pcp
    assert gather.logical_outputs[0].shape == (ranks, *peer)
    assert by_id["s0.l0.dcp_lse_merge"].logical_outputs[0].shape == (tokens, local, 512)


@pytest.mark.tier0
def test_dcp_readmission_checks_wire_fraction_and_statistic_roles() -> None:
    """Even coordinated edits to equal-size FP32 edges must preserve the consumer roles."""
    compiled = admit_and_compile_step(_step("deepseek-v3.2", 4, 2, "nightly", False), evaluate=False)
    graph = compiled.verified_program.graph
    (rank, nodes), = graph.nodes_by_rank
    pack, = (n for n in nodes if n.op_id.endswith(".dcp_output_pack"))
    exchange, = (n for n in nodes if n.op_id.endswith(".dcp_output_alltoall"))
    memory = exchange.execution.memory
    wire = exchange.sharding.wire_bytes.value
    bindings = pack.ports.input_bindings.value
    x, maximum, total = pack.ports.tensor_inputs
    swapped = replace(
        pack, logical_inputs=(pack.logical_inputs[0], pack.logical_inputs[2], pack.logical_inputs[1]),
        input_producers=((0, x.producer.value.value, "output"), (1, x.producer.value.value, "softmax_sum"),
                         (2, x.producer.value.value, "softmax_max")),
        ports=replace(
            pack.ports, input_bindings=Slot.of((bindings[0], bindings[2], bindings[1])),
            tensor_inputs=(x, replace(maximum, producer_port=total.producer_port),
                           replace(total, producer_port=maximum.producer_port)),
        ),
    )
    for mutation, error in (
        (swapped, "dcp_statistic_binding"),
        (replace(exchange, sharding=replace(exchange.sharding, wire_bytes=Slot.of(2 * wire))), "dcp_alltoall_bytes"),
        (replace(exchange, execution=replace(
            exchange.execution, memory=replace(memory, api_bytes_per_rank=Slot.of(2 * memory.api_bytes_per_rank.value)),
        )), "dcp_alltoall_bytes"),
    ):
        trial = replace(graph, nodes_by_rank=((rank, tuple(mutation if n.op_id == mutation.op_id else n for n in nodes)),))
        with pytest.raises(ModelingError, match=error):
            admit_logical_graph(trial, compiled.source_ledger, materialized_boundary=True)


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
@pytest.mark.parametrize(("tokens", "heads", "ranks", "from_stats", "pack_symbol"), [
    (1, 32, 2, False, "_pack_t1_peer"),
    (4, 32, 2, False, "_pack_token_peer"),
    (1, 128, 2, False, "_pack_token_peer_tiled"),
    (4, 128, 2, False, "_pack_token_peer_tiled"),
    (1, 32, 4, True, "_pack_t1_peer"),
    (4, 32, 4, True, "_pack_token_peer"),
    (257, 64, 2, True, "_pack_token_peer_tiled"),
])
def test_dcp_exchange_pack_and_lse_merge(
    tmp_path: Path, tokens: int, heads: int, ranks: int, from_stats: bool, pack_symbol: str,
) -> None:
    """Check head shards without launching a distributed process group."""
    visible_live_phy_ids()
    torch, torch_npu = require_live_npu()
    exchange = importlib.import_module("vllm_ascend.ops.triton.dcp.sfa_dcp_exchange")
    device = torch.device("npu", torch.npu.current_device())
    width = 512
    output = torch.arange(tokens * ranks * heads * width).reshape(tokens, ranks, heads, width)
    output = ((output % 11) - 5).to(torch.bfloat16).reshape(tokens, ranks * heads, width)
    indices = torch.arange(tokens * ranks * heads).reshape(tokens, ranks * heads, 1)
    logits = (indices % 512).float() / 128
    sums = 1.0 + (indices % 13).float() / 4
    sum_input = sums.to(device) if from_stats else None
    values, lse = output.to(device), logits.to(device)
    assert exchange.can_exchange(values, lse, ranks)
    words = values.view(torch.int32)
    payload_words = tokens * heads * (width // 2)
    peer_words = payload_words + tokens * heads
    send = torch.empty((ranks, peer_words), dtype=torch.int32, device=device)

    def pack() -> None:
        if tokens == 1:
            exchange._launch_exchange_t1_pack(
                words.view(-1), lse, sum_input, send, heads, width // 2, ranks, exchange._launch_kernel,
            )
        else:
            exchange._launch_exchange_tokens_pack(
                words, lse, sum_input, send, tokens, heads, width // 2, ranks, exchange._vector_cores, exchange._launch_kernel,
            )

    pack()
    # Treat locally generated packets as incoming partials.
    # The exchange itself is deliberately outside this single-die test.
    partials = send.view(torch.bfloat16).as_strided(
        (ranks, tokens, heads, width), (peer_words * 2, heads * width, width, 1),
    )
    stats = send.view(torch.float32).as_strided(
        (ranks, tokens, heads), (peer_words, heads, 1), storage_offset=payload_words,
    )
    token_dim = 1 if tokens > 1 else 2
    if token_dim == 2:
        partials, stats = partials.transpose(1, 2), stats.transpose(1, 2)
    exchange.fused_merge(partials, stats, token_dim=token_dim)
    torch.npu.synchronize()
    profiler = torch_npu.profiler
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(tmp_path)),
    ) as capture:
        pack()
        merged = exchange.fused_merge(partials, stats, token_dim=token_dim)
        torch.npu.synchronize()
        capture.step()

    by_peer = output.view(tokens, ranks, heads, width).transpose(0, 1).contiguous()
    expected_lse = logits + sums.log() if from_stats else logits
    by_peer_lse = expected_lse.view(tokens, ranks, heads).transpose(0, 1).contiguous()
    packet = send.cpu()
    assert torch.equal(packet[:, :payload_words], by_peer.view(torch.int32).reshape(ranks, -1))
    stats_words = packet[:, payload_words:].contiguous()
    if from_stats:
        torch.testing.assert_close(stats_words.view(torch.float32), by_peer_lse.flatten(1), atol=2e-6, rtol=2e-6)
    else:
        assert torch.equal(stats_words, by_peer_lse.view(torch.int32).flatten(1))
    assert merged.dtype == torch.float32
    reference = (by_peer.float() * by_peer_lse.softmax(dim=0).unsqueeze(-1)).sum(dim=0)
    torch.testing.assert_close(merged.cpu(), reference, atol=2e-5, rtol=2e-5)
    details, = tmp_path.rglob("kernel_details.csv")
    launches = [k.name for k in read_kernel_details(details)]
    assert [name for name in launches if name in (pack_symbol, "_fused_merge_kernel")] == [
        pack_symbol, "_fused_merge_kernel",
    ]
