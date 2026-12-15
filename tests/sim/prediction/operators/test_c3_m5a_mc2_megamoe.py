# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime measurements are excluded. Check MC2 layout and conservation with real kernels."""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.frontend import admit_and_compile_step, evaluate_compiled_step
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import DirectedPeerFlow
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import GROUPED_MOE_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mc2.ep_dispatch_combine import _source_payload_passes
from mindie_agent.sim.prediction.operators.mc2.leaf import MC2_LEAF_DESCRIPTOR, combine_layout
from mindie_agent.sim.prediction.operators.mc2.megamoe_waves import split_peer_flows, wave_groups
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    WorkloadSpec,
)
from tests.profiler.live_npu_bench_support import visible_live_phy_ids

_A5 = "Ascend950DT_9582"
_H, _I, _TOPK, _EXPERTS = 2048, 512, 8, 256
_LAYER_WEIGHT = 3 * _H * _I
_LAYER_SCALE = _LAYER_WEIGHT // 32


def _program(level, batch, quant="w8a8_mxfp8", layers=1):
    spec = SimulationSpec(
        model="qwen3.6-35b-a3b",
        hardware=HardwareTarget(sku=_A5, num_devices=2),
        parallel=ParallelSpec(tp=1, dp=2, ep=2, sp=False),
        env=RuntimeEnv(
            stack="vllm-ascend",
            stack_pin="nightly",
            installed_providers=frozenset({"cann_ops_transformer"}),
        ),
        opt=OptimizationSpec(
            quant=quant,
            fused_mc2=level,
            moe_comm_mode="dynamic",
            graph_capture="full",
            multistream_shared_expert=False,
        ),
        workload=WorkloadSpec(concurrency=2 * batch, prompt_tokens=4096, output_tokens=8),
        expert=ExpertOverrides(layers=layers),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=batch, ctx=4096))
    compiled = admit_and_compile_step(step, evaluate=False)
    plan = compiled.physical_plan
    assert plan.verify_work_conservation().value.is_clean
    assert plan.feature_plan.value.moe.enable_fused_mc2 == level
    return compiled, plan, step


def _logical_reads(program, names):
    return sum(a.logical_bytes * count for stage, count in program.stage_runs()
               for a in stage.hbm_accesses if a.direction == "read" and a.operand_port.present
               and a.operand_port.value.value in names)


def _delivery(program, name):
    return sum(t.amount * n for stage, n in program.stage_runs() for t in stage.deliveries if t.counter_id == name)


def _backing(program, names):
    return sum(a.miss_bytes * count for stage, count in program.stage_runs()
               for a in stage.hbm_accesses if a.direction == "read" and a.operand_port.present
               and a.operand_port.value.value in names)


def _routed(ops, hw, level, batch, rows, banks):
    if level:
        assert "dispatch" not in ops
        (fused,) = [k for k in ops.values() if k.abi_binding.aclnn_symbol == "aclnnMegaMoe"]
        counts = fused.spec.routing.value.per_expert_token_counts
        assert len(counts) == _EXPERTS // 2
        assert (sum(counts), sum(c > 0 for c in counts)) == (rows, banks)
        assert max(counts) <= 16
        program = MC2_LEAF_DESCRIPTOR.kernel.build_program(fused, hw)
        assert all(not s.stage_id.startswith("shared_") for s in program.stages)
        assert _backing(program, {"weight1", "weight2"}) == banks * (_LAYER_WEIGHT + _LAYER_SCALE)
        # MegaMoe defaults to a BF16 return. Each dispatch has a pair of
        # E8M0 factors for every 64 payload elements.
        remote = batch * _TOPK // 2
        assert _delivery(program, "hccl_tx_bytes") == remote * (_H + _H // 32 + 2 * _H)
        assert _delivery(program, "hccl_rx_bytes") == _delivery(program, "hccl_tx_bytes")
        issue = next(s for s in program.stages if s.stage_id == "issue_done")
        assert issue.work.hbm_write_bytes == batch * (_H + _H // 32)
        return (program,)
    dispatch, combine = ops["dispatch"], ops["unpack"]
    assert dispatch.spec.mc2_experts.value == _EXPERTS
    assert dispatch.spec.local_expert_rows.value == combine.spec.local_expert_rows.value == rows
    assert dispatch.spec.comm_quant_mode == combine.spec.comm_quant_mode == 4
    outgoing = MC2_LEAF_DESCRIPTOR.kernel.build_program(dispatch, hw)
    incoming = MC2_LEAF_DESCRIPTOR.kernel.build_program(combine, hw)
    frames = 5 * 512
    assert _delivery(outgoing, "hccl_tx_bytes") == batch * _TOPK // 2 * frames + _EXPERTS // 2 * 32
    assert _delivery(incoming, "hccl_tx_bytes") == batch * _TOPK // 2 * frames
    assert _delivery(outgoing, "mc2_source_loads") == batch * _TOPK
    assert _logical_reads(outgoing, {"payload"}) == batch * _TOPK * _H * 2
    assert _backing(outgoing, {"payload"}) == batch * _H * 2
    assert _logical_reads(incoming, {"output"}) == rows * _H * 2
    assert _logical_reads(incoming, {"assist_info_for_combine"}) == rows * 3 * 4
    assert _logical_reads(incoming, {"weights"}) == batch * _TOPK * 4
    published = {a.operand_port.value.value: a.logical_bytes for st in outgoing.stages for a in st.hbm_accesses
                 if a.direction == "write" and a.operand_port.present}
    assert published["output"] == rows * _H
    assert published["activation_scales"] == rows * _H // 32
    assert published["assist_info_for_combine"] == rows * 3 * 4
    assert published["expert_token_nums"] == _EXPERTS // 2 * 8
    assert published["ep_recv_counts"] == _EXPERTS * 4
    assert "expand_scales" not in published
    launches = [ops["expert_down_quant"], ops["expert_down"]]
    assert all(k.spec.m == rows and k.spec.grouped.value.declared_active_banks == banks for k in launches)
    programs = tuple(GROUPED_MOE_DESCRIPTOR.kernel.build_program(k, hw) for k in launches)
    assert all(_logical_reads(p, {"group_list"}) == _EXPERTS // 2 * 8 for p in programs)
    assert sum(_backing(p, {"weight"}) for p in programs) == banks * _LAYER_WEIGHT
    assert sum(_backing(p, {"scale_b"}) for p in programs) == banks * _LAYER_SCALE
    return programs


@pytest.mark.parametrize(("batch", "rows", "banks"), [(1, 10, 10), (16, 134, 85)])
def test_two_layers_preserve_expert_work_and_cold_weights_through_fusion(batch, rows, banks):
    # Each rank carries a critical-route envelope. The wire expectation
    # remains symmetric, while active-expert occupancy drives bank touches.
    shared_work = []
    for level in (0, 2):
        compiled, plan, _ = _program(level, batch, layers=2)
        replay = evaluate_compiled_step(compiled).evaluated_origin.value
        by_key = {k.occurrence_key: k for k in replay.kernels}
        assert len(plan.kernels_by_rank) == 2
        shared = []
        for _, kernels in plan.kernels_by_rank:
            for layer in range(2):
                prefix = f"s0.l{layer}."
                ops = {k.occurrence_key[-1][len(prefix):]: k for k in kernels if k.occurrence_key[-1].startswith(prefix)}
                programs = _routed(ops, plan.hardware_env, level, batch, rows, banks)
                useful = sum(x for p in programs for _, x in p.useful_flops.value)
                assert useful == 2 * rows * _LAYER_WEIGHT
                assert sum(p.total_work.total_aic_flops for p in programs) == 2 * banks * 16 * _LAYER_WEIGHT
                assert sum(by_key[p.occurrence_key].hbm_read_bytes for p in programs) >= banks * (_LAYER_WEIGHT + _LAYER_SCALE)
                for name, size in (("shared.gate_up", 2 * _H * _I), ("shared.down", _H * _I)):
                    row = by_key[ops[name].occurrence_key]
                    assert row.useful_flops == 2 * batch * size
                    assert row.hbm_read_bytes >= size + size // 32
                    shared.append((row.useful_flops, row.hbm_read_bytes, row.hbm_write_bytes, row.l2_hit_bytes))
        shared_work.append(shared)
    assert shared_work[0] == shared_work[1]


@pytest.mark.parametrize(("quant", "input_kind", "first"), [
    ("w4a8_mxfp4", "fp8_e4m3", "mxfp8"),
    ("w4a4_mxfp4", "fp4_e2m1", "mxfp4"),
])
def test_megamoe_fp4_weight_and_scale_planes_and_promoted_gmm2(quant, input_kind, first):
    _, plan, _ = _program(2, 1, quant)
    (kernel,) = [k for k in plan.kernels_by_rank[0][1] if k.abi_binding.aclnn_symbol == "aclnnMegaMoe"]
    ports = {t.port_name: t for t in kernel.input_ports}
    assert str(ports["dispatch_received"].dtype) == input_kind
    assert str(ports["down_activation"].dtype) == "fp8_e4m3"
    for name, size in (("weight1", 2 * _H * _I), ("weight2", _H * _I)):
        assert ports[name].storage_format == (
            "FRACTAL_NZ" if first == "mxfp4" and name == "weight1" else "FRACTAL_NZ_C0_32")
        assert ports[name].physical_bytes == 10 * size // 2
        assert ports[name].scale_bytes == 10 * size // 32
    program = MC2_LEAF_DESCRIPTOR.kernel.build_program(kernel, plan.hardware_env)
    stages = {stage.stage_id: stage for stage in program.stages}
    assert stages["gmm1_0"].work.aic_flops[0][0] == first
    assert stages["gmm2_0"].work.aic_flops[0][0] == "mxfp8"
    assert sum(term.amount for term in program.total_work.extended if term.pipe == "mte3_ub_l1") == (
        10 * _H * _I * (3 if first == "mxfp8" else 1))


def test_megamoe_split_wave_retains_only_the_split_banks():
    _, plan, _ = _program(2, 16)
    (kernel,) = [k for k in plan.kernels_by_rank[0][1] if k.abi_binding.aclnn_symbol == "aclnnMegaMoe"]
    # Two consecutive 17-row chunks touch nine two-row banks apiece.
    # The last row in the first chunk and the first in the next share B.
    op = replace(kernel, spec=replace(kernel.spec, internal_chunks=8))
    program = MC2_LEAF_DESCRIPTOR.kernel.build_program(op, plan.hardware_env)
    stages = {s.stage_id: s for s in program.stages}
    for stage, port, matrix in (("gmm1", "weight1", 2 * _H * _I), ("gmm2", "weight2", _H * _I)):
        for idx in (0, 1):
            accesses = [a for a in stages[f"{stage}_{idx}"].hbm_accesses
                        if a.operand_port.present and a.operand_port.value.value == port]
            assert sorted(a.logical_bytes for a in accesses if a.l2_bypass) == [8 * matrix // 32, 8 * matrix]
            cached = [a for a in accesses if not a.l2_bypass]
            assert sorted(a.logical_bytes for a in cached) == [matrix // 32, matrix]
            assert all(a.miss_bytes == (1 - idx) * a.logical_bytes for a in cached)
    # Revisited banks have another MTE2 read but no second cold load.
    assert _logical_reads(program, {"weight1", "weight2"}) > _backing(program, {"weight1", "weight2"})
    assert _backing(program, {"weight1", "weight2"}) == 85 * (_LAYER_WEIGHT + _LAYER_SCALE)


def test_megamoe_waves_preserve_mx_record_boundaries_and_reverse_traffic():
    _, plan, _ = _program(2, 16)
    (kernel,) = [k for k in plan.kernels_by_rank[0][1] if k.abi_binding.aclnn_symbol == "aclnnMegaMoe"]
    program = MC2_LEAF_DESCRIPTOR.kernel.build_program(kernel, plan.hardware_env)
    stages = {s.stage_id: s for s in program.stages}
    dispatch_row = _H + _H // 32
    combine_row = 2 * _H
    # 32 / 32 / 21 different expert banks give 64 / 49 / 21 routed
    # rows. The peer matrix has 64 remote assignments in each direction.
    totals = returned = 0
    for idx, rows in enumerate((64, 49, 21)):
        send, recv = stages[f"dispatch_{idx}"], stages[f"combine_{idx}"]
        assert send.work.hbm_read_bytes == rows * dispatch_row
        assert recv.work.hbm_write_bytes % combine_row == 0
        returned += recv.work.hbm_write_bytes // combine_row
        for counter in ("hccl_tx_bytes", "hccl_rx_bytes"):
            tx = sum(t.amount for t in send.deliveries if t.counter_id == counter)
            rx = sum(t.amount for t in recv.deliveries if t.counter_id == counter)
            assert tx % dispatch_row == rx % combine_row == 0
            assert tx // dispatch_row == rx // combine_row
            assert 0 < tx // dispatch_row <= rows
        totals += rows
        assert returned == 16 * _TOPK * totals // 134
    assert returned == 16 * _TOPK


def test_megamoe_many_single_token_peers_share_waves_without_tearing_rows():
    unit = _H + _H // 32
    flows = tuple(DirectedPeerFlow(i, unit) for i in range(1, 9))
    weights = (1, 4, 3)
    waves = split_peer_flows(flows, weights, unit)
    assert tuple(len(wave) for wave in waves) == weights
    assert sorted((p.peer_rank_index, p.byte_count) for wave in waves for p in wave) == [
        (i, unit) for i in range(1, 9)
    ]
    # A declared expected marginal can include a partial row. It must
    # neither fabricate a token nor silently lose the peer's last bytes.
    expected = (DirectedPeerFlow(1, 3 * unit + 7), DirectedPeerFlow(5, 1))
    waves = split_peer_flows(expected, weights, unit)
    for p in expected:
        assert sum(f.byte_count for wave in waves for f in wave if f.peer_rank_index == p.peer_rank_index) == p.byte_count


@pytest.mark.parametrize(("quant", "lag"), [("w4a8_mxfp4", 1), ("w8a8_mxfp8", 1), ("w4a4_mxfp4", 0)])
def test_megamoe_generic_wave_lag_uses_local_tokens_and_layout(quant, lag):
    _, plan, _ = _program(2, 16, quant)
    (kernel,) = [k for k in plan.kernels_by_rank[0][1] if k.abi_binding.aclnn_symbol == "aclnnMegaMoe"]
    (weight,) = [p for p in kernel.input_ports if p.port_name == "weight1"]
    assert weight.storage_format == {
        "w8a8_mxfp8": "ND", "w4a8_mxfp4": "FRACTAL_NZ_C0_32", "w4a4_mxfp4": "FRACTAL_NZ",
    }[quant]
    for tokens in (2048, 4095, 4096):
        # The source count drives activation of the lag path independently
        # of the histogram of experts assigned to this rank.
        spec = replace(kernel.spec, tokens=tokens)
        _, depth, selected = wave_groups(spec, plan.hardware_env)
        assert depth == 3
        assert selected == (lag if tokens >= 4096 else 0)


def test_a5_segment_boundaries_and_return_frame_granules():
    assert _source_payload_passes(1, 8, 64) == 8
    assert _source_payload_passes(16, 8, 64) == 128
    assert _source_payload_passes(128, 8, 64) == 128
    assert _source_payload_passes(131, 8, 64) == 128 + 2 * 3
    assert _source_payload_passes(131, 1, 64) == 131
    plain = combine_layout(7168)
    int8 = combine_layout(7168, comm_quant_mode=2)
    assert plain.payload_bytes == 14336 and plain.scale_bytes == 0
    assert int8.payload_bytes == 7168 and int8.scale_bytes == 2 * 7168 // 8
    assert int8.blocks == 19
    for mode, dtype in ((3, "fp8_e5m2"), (4, "fp8_e4m3")):
        full = combine_layout(7168, comm_quant_mode=mode)
        packed = combine_layout(7168, comm_quant_mode=mode, mx_in_flag=True)
        assert full.payload_dtype == packed.payload_dtype == dtype
        assert full.scale_bytes == packed.scale_bytes == 7168 // 32
        assert full.input_bytes == packed.materialized_bytes == 2 * 7168
        assert (full.blocks, packed.blocks) == (16, 15)
    with pytest.raises(ModelingError, match="combine_quantization_mode_unsupported"):
        combine_layout(7168, comm_quant_mode=5)
    with pytest.raises(ModelingError, match="flag_packing_requires_mx"):
        combine_layout(7168, comm_quant_mode=2, mx_in_flag=True)


@pytest.mark.live_npu
@pytest.mark.case_timeout(85)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned MC2 pair")
def test_live_fullmesh_two_rank_weighted_roundtrip():
    visible_live_phy_ids(min_count=2)
    with TemporaryDirectory() as directory:
        result = run_owned(ProcessSpec(
            (sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
             str(Path(__file__).resolve())),
            Deadline.from_timeout(70, cleanup_grace_s=3), env_overrides=(("TMPDIR", directory),),
        ))
    assert result.exit_code == 0, result.stderr.decode(errors="replace")
    assert result.stdout.count(b"MC2 weighted roundtrip verified") == 2


def _live_mc2_rank():
    import torch
    import torch.distributed as dist
    import torch_npu

    rank = int(os.environ["LOCAL_RANK"])
    torch_npu.npu.set_device(rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=30))
    try:
        device = torch.device(f"npu:{rank}")
        rows, width, experts = 4, 2048, 8
        group = dist.group.WORLD
        dist.all_reduce(torch.ones(1, device=device))
        link = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        # One local and one remote slot for every source, and two empty
        # experts per rank. The returned contribution identifies both slots.
        ids = torch.tensor([[0, 4], [1, 5], [0, 5], [1, 4]], dtype=torch.int32, device=device)
        x = (torch.arange(rows, dtype=torch.float32) + 1 + 4 * rank).view(-1, 1).repeat(1, width).bfloat16().to(device)
        scores = torch.tensor([[0.25, 0.75]] * rows, dtype=torch.float32, device=device)
        common = dict(expert_ids=ids, expert_shard_type=0, shared_expert_rank_num=0, moe_expert_num=experts,
                      group_ep=link, ep_world_size=2, ep_rank_id=rank, global_bs=0, comm_alg="",
                      group_tp=link, tp_world_size=1, tp_rank_id=0)
        out = torch_npu.npu_moe_distribute_dispatch_v2(
            x=x, scales=None, quant_mode=0, expert_token_nums_type=0, **common)
        expanded, _, assist, ends, counts, tp_counts, scales = out[:7]
        assert ends.cpu().tolist() == [4, 8, 8, 8]
        assert sorted(expanded[:8, 0].cpu().tolist()) == list(range(1, 9))
        y = torch_npu.npu_moe_distribute_combine_v2(
            expand_x=expanded + rank * 4, expert_scales=scores, assist_info_for_combine=assist,
            ep_send_counts=counts, tp_send_counts=tp_counts, expand_scales=scales, comm_quant_mode=0, **common)
        torch.testing.assert_close(y.cpu().float(), x.cpu().float() + 3, atol=0, rtol=0)
        print("MC2 weighted roundtrip verified", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _live_mc2_rank()
