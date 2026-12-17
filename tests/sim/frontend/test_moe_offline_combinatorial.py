# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock offline combinatorial MoE routing and PP x DP comm selection tests.

Verifies:
1. Unified integer MoE allocation ledger shared across logical routing contract,
   MC2 transport declaration, and physical GroupedMatmulV4 kernel spec.
2. Strict separation of real framework ``opt.force_eplb`` from conditional
   strongly-balanced workload assumptions (``workload.moe_routing_assumption``).
3. Grouped top-k per-token destination deduplication (56 vs 112 remote rows
   under identical expert histograms and slot peer matrix M), both with explicit
   witnesses and compact ``deduplicated_peer_rows``.
4. Same-load topology locality negative test (0 vs 4 cross-node assignments).
5. A5 PP x DP 4-cell comm selection (MC2, AllGather, MC2, AllGather) plus
   16-card negative control (AllToAll), dual-control AST cross-check, and
   cold-start offline A -> D -> A determinism without torch/torch_npu.
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from typing import Literal

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec, MoeDispatchKernelSpec
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives.moe_transport import (
    build_ep_routing_realization,
    resolve_ep_token_partition,
)
from mindie_agent.sim.prediction.operators.moe_transport.leaf import _routed_traffic
from mindie_agent.sim.prediction.sharding.routing import (
    continuous_balanced_ledger,
    grouped_balanced_ledger,
    link_locality_counts,
)
from mindie_agent.sim.prediction.sharding.routing import ledger as force_eplb_ledger
from mindie_agent.sim.resolve.stack_rules_matrix import (
    ASCEND_FORWARD_CONTEXT_BLOB,
    ASCEND_FORWARD_CONTEXT_PATH,
    MOUNTED_NPU_COMMUNICATOR_BLOB,
    MOUNTED_TOKEN_DISPATCHER_BLOB,
    MOUNTED_VLLM_ASCEND_HEAD,
    MOUNTED_VLLM_ASCEND_VERSION,
    NPU_COMMUNICATOR_PATH,
    TOKEN_DISPATCHER_PATH,
    SourceBlobAnchor,
)
from mindie_agent.sim.resolve.stack_solvers import (
    HostSourceArtifact,
    Mc2CapacityInputs,
    MoeCommSelectorInputs,
    compute_git_blob_sha1,
    compute_mc2_tokens_capacity,
    select_moe_comm_contract,
    verify_moe_comm_chain_against_sources,
    verify_moe_comm_contract_against_source,
)
from mindie_agent.sim.schema.common import ModelingError


@pytest.mark.parametrize("bs", (3, 4, 64))
def test_unified_force_eplb_ledger_conserved_across_consumers(bs: int) -> None:
    """Force-EPLB logical contract, MC2 phase, and physical GMM consume one integer ledger."""
    spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=1, tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(
            quant="bf16",
            graph_capture="full_decode_only",
            fused_mc2=0,
            force_eplb=True,
        ),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    sc = sim.resolve_scenario(spec)
    step = sim.resolve_step(sc, sim.DecodeRequest(bs=bs, ctx=256))
    compiled = admit_and_compile_step(step, evaluate=False)
    (_, ops), = compiled.physical_plan.kernels_by_rank
    (_, nodes), = compiled.verified_program.graph.nodes_by_rank
    logical = {n.op_id: n for n in nodes}

    moe = logical["s0.l0.expert_up"].execution.moe
    phase = logical["s0.l0.dispatch"].execution.transport.value.mc2_phase.value
    up_op, = (op for op in ops if op.occurrence_key[-1] == "s0.l0.expert_up")
    assert isinstance(up_op.spec, MatrixKernelSpec)
    grp = up_op.spec.grouped.value
    contract = grp.routing.value

    assert contract == moe.routing_realization.value
    part = resolve_ep_token_partition(
        ep=4,
        dp=1,
        tp=4,
        replica=0,
        active_tokens=step.active_tokens,
        capture_padded_tokens=step.padded_tokens,
    )
    expected = force_eplb_ledger(
        contract.num_logical_experts,
        contract.ep_world_size,
        contract.top_k,
        part.allocated_rows_by_rank[0],
        sum(part.valid_rows_by_rank),
        valid_by_rank=part.valid_rows_by_rank,
        allocated_by_rank=part.allocated_rows_by_rank,
        owner=0,
    )
    expected_local = expected.rank_expert_rows[0]
    expected_recv = sum(expected_local)

    assert moe.routing_valid_tokens.value == bs
    assert contract.valid_tokens == bs
    assert contract.global_routed_tokens == bs * contract.top_k
    assert contract.uniform_source_assignments == tuple(v * contract.top_k for v in part.valid_rows_by_rank)
    assert contract.peer_assignment_rows == expected.peer_assignments
    assert phase.payload_basis.value == "source_cursor_and_active_mask_exact_integer_matrix"
    assert phase.received_assignments.value == float(expected_recv)
    assert phase.global_bs.value == 0
    assert phase.route_matrix == expected.peer_assignments
    assert up_op.spec.m == expected_recv
    assert grp.allocated_rows == up_op.spec.padded_m
    assert grp.group_rows == expected_local
    assert sum(grp.group_rows) == expected_recv


def test_remainder_force_eplb_uniform_rank_traffic_uses_exact_peers() -> None:
    """Remainder case E=4, P=2, K=1 matches SourceForceEplb peer matrix without modulo drift."""
    src = force_eplb_ledger(4, 2, 1, 1, 2, valid_by_rank=(1, 1), allocated_by_rank=(1, 1))
    contract = build_ep_routing_realization(
        stage=0,
        layer_idx=0,
        role="decode",
        ep=2,
        logical_experts=4,
        physical_experts=4,
        total_redundant_slots=0,
        force_eplb_active=True,
        top_k=1,
        tokens=1,
        group_rows=src.rank_expert_rows[0],
        verify_width=1,
    )
    observed = tuple(contract.uniform_rank_traffic(rank, deduplicate=False)[0] for rank in range(2))
    assert src.peer_assignments == ((1, 0), (1, 0))
    assert observed == src.peer_assignments
    assert contract.routing_policy == "source_force_eplb"


def test_continuous_balanced_assumption_does_not_enable_force_eplb() -> None:
    """Conditional balanced routing assumption drives the unified ledger without toggling force_eplb."""
    matrices: dict[int, tuple[tuple[int, ...], ...]] = {}
    for phase_val in (0, 2):
        spec = sim.SimulationSpec(
            model="qwen3-30b-a3b",
            hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
            parallel=sim.ParallelSpec(dp=1, tp=4, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(
                quant="bf16",
                graph_capture="full_decode_only",
                fused_mc2=0,
                force_eplb=False,
                moe_comm_mode="mc2",
            ),
            workload=sim.WorkloadSpec(
                block_size=128,
                max_num_seqs=64,
                moe_routing_assumption="continuous_balanced",
                moe_routing_phase=phase_val,
            ),
            expert=sim.ExpertOverrides(layers=2),
            admission_tier="structural_probe",
        )
        sc = sim.resolve_scenario(spec)
        assert sc.moe_comm.force_eplb_mode == "off"
        step = sim.resolve_step(sc, sim.DecodeRequest(bs=3, ctx=256))
        compiled = admit_and_compile_step(step, evaluate=False)
        (_, ops), = compiled.physical_plan.kernels_by_rank
        (_, nodes), = compiled.verified_program.graph.nodes_by_rank
        logical = {n.op_id: n for n in nodes}

        moe = logical["s0.l0.expert_up"].execution.moe
        mc2_phase = logical["s0.l0.dispatch"].execution.transport.value.mc2_phase.value
        up_op, = (op for op in ops if op.occurrence_key[-1] == "s0.l0.expert_up")
        assert isinstance(up_op.spec, MatrixKernelSpec)
        grp = up_op.spec.grouped.value
        contract = grp.routing.value

        expected = continuous_balanced_ledger(
            128,
            4,
            8,
            (1, 1, 1, 0),
            allocated_by_rank=(1, 1, 1, 1),
            phase=phase_val,
            owner=0,
        )
        assert max(expected.expert_rows) - min(expected.expert_rows) <= 1
        assert contract.routing_policy == "balanced"
        assert contract.allocation_basis == "continuous_balanced_cursor"
        assert contract.valid_tokens == 3
        assert moe.routing_valid_tokens.value == 3
        assert grp.group_rows == expected.rank_expert_rows[0]
        assert mc2_phase.payload_basis.value == "continuous_cursor_exact_integer_matrix"
        assert mc2_phase.route_matrix == expected.peer_assignments
        matrices[phase_val] = expected.peer_assignments
    assert matrices[0] == ((2, 2, 2, 2), (2, 2, 2, 2), (2, 2, 2, 2), (0, 0, 0, 0))


def test_grouped_topk_deduplication_distinguishes_56_vs_112_remote_rows() -> None:
    """Identical expert histogram and slot matrix M distinguish 56 vs 112 deduplicated rows."""
    ledgers = {
        groups_used: grouped_balanced_ledger(
            256, 8, 8, (4,) * 8, groups_used=groups_used, max_groups=4, owner=0,
        )
        for groups_used in (2, 4)
    }
    assert ledgers[2].expert_rows == ledgers[4].expert_rows == (1,) * 256
    assert ledgers[2].peer_assignments == ledgers[4].peer_assignments

    for groups_used, expected_dedup_remote in ((2, 56), (4, 112)):
        src = ledgers[groups_used]
        contract_compact = build_ep_routing_realization(
            stage=0,
            layer_idx=0,
            role="decode",
            ep=8,
            logical_experts=256,
            physical_experts=256,
            total_redundant_slots=0,
            force_eplb_active=False,
            top_k=8,
            tokens=4,
            group_rows=src.rank_expert_rows[0],
            verify_width=1,
            source_ledger=src,
        )
        contract_witnessed = replace(contract_compact, ordered_routes=src.ordered_routes)
        variants: tuple[Literal["moe_alltoallv", "moe_ep_alltoall_normal"], ...] = (
            "moe_alltoallv",
            "moe_ep_alltoall_normal",
        )
        for contract in (contract_compact, contract_witnessed):
            for variant in variants:
                disp_spec = MoeDispatchKernelSpec(
                    variant=variant,
                    routing=Slot.of(contract),
                    stage="dispatch",
                    tokens=4,
                    top_k=8,
                    hidden_size=2048,
                )
                traffic = tuple(_routed_traffic(disp_spec, rank, 8) for rank in range(8))
                assert all(
                    traffic[s].sent[d] == traffic[d].received[s]
                    for s in range(8)
                    for d in range(8)
                )
                remote = sum(sum(t.sent) for t in traffic)
                if variant == "moe_alltoallv":
                    assert remote == 224
                    assert traffic[0].sent == (0, 4, 4, 4, 4, 4, 4, 4)
                else:
                    assert remote == expected_dedup_remote
                    assert traffic[0].sent == (0,) + (groups_used // 2,) * 7


def test_equal_load_swapped_topology_locality_negative_case() -> None:
    """Same expert histogram and peer matrix M changes cross-node hops from 0 to 4 under placement."""
    bal = continuous_balanced_ledger(4, 4, 1, (1, 1, 1, 1), phase=2, owner=0)
    assert bal.expert_rows == (1, 1, 1, 1)
    assert bal.peer_assignments == (
        (0, 0, 1, 0),
        (0, 0, 0, 1),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
    )
    same_node_map = link_locality_counts(bal.peer_assignments, (0, 1, 0, 1))
    cross_node_map = link_locality_counts(bal.peer_assignments, (0, 0, 1, 1))
    assert (same_node_map.local_self, same_node_map.same_node_remote, same_node_map.cross_node_remote) == (0, 4, 0)
    assert (cross_node_map.local_self, cross_node_map.same_node_remote, cross_node_map.cross_node_remote) == (0, 0, 4)


def _compile_a5_cell(
    *, dp: int, tp: int, ep: int, pp: int, pair: tuple[int, ...],
) -> tuple[dict[int, set[str]], dict[int, tuple[str, ...]]]:
    spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=dp * tp * pp),
        parallel=sim.ParallelSpec(dp=dp, tp=tp, ep=ep, pp=pp),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(
            quant="bf16",
            graph_capture="eager",
            fused_mc2=0,
            force_eplb=False,
            prefill_mc2=False,
            moe_comm_mode="auto",
        ),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=128, max_num_batched_tokens=4096),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    sc = sim.resolve_scenario(spec)
    assert sc.moe_comm.moe_comm_mode == "auto"
    req = sim.PrefillRequest(bs=len(pair), prompt_len=max(pair), prompt_lens=pair)
    views = sim.resolve_step(sc, req).request_views
    step = sim.resolve_step(sc, replace(req, request_views=views))
    compiled = admit_and_compile_step(step, evaluate=False)
    split = dict(compiled.build_result.request.requests_by_replica)
    actual = tuple(sum(v.q_len for v in split[i] if not v.padding) for i in range(dp))
    assert actual == pair
    all_syms: dict[int, set[str]] = {}
    disp_syms: dict[int, tuple[str, ...]] = {}
    for rank, ks in compiled.physical_plan.kernels_by_rank:
        all_syms[rank] = {k.abi_binding.aclnn_symbol for k in ks}
        disp_syms[rank] = tuple(
            k.abi_binding.aclnn_symbol
            for k in ks
            if k.occurrence_key[-1].endswith(".dispatch")
        )
    return all_syms, disp_syms


def test_a5_pp_dp_four_cell_and_negative_control_offline_selection() -> None:
    """A5 PP x DP 4 cells select (MC2, AllGather, MC2, AllGather); 16-card G>K selects AllToAll."""
    cells = (
        ("A_PP1_T128", 2, 4, 8, 1, (128, 32), "aclnnMoeDistributeDispatchV3", "mc2"),
        ("B_PP1_T144", 2, 4, 8, 1, (144, 16), "aclnnMoeInitRoutingV3", "allgather"),
        ("C_PP2_T128", 2, 4, 8, 2, (128, 32), "aclnnMoeDistributeDispatchV3", "mc2"),
        ("D_PP2_T144_holdout", 2, 4, 8, 2, (144, 16), "aclnnMoeInitRoutingV3", "allgather"),
        ("E_neg_PP1_DP4_16card", 4, 4, 16, 1, (144, 8, 4, 4), "HcclAlltoAll", "alltoall"),
    )
    for label, dp, tp, ep, pp, pair, expected_disp, mode in cells:
        all_syms, disp_syms = _compile_a5_cell(dp=dp, tp=tp, ep=ep, pp=pp, pair=pair)
        assert disp_syms, label
        for rank, syms in disp_syms.items():
            assert syms and all(sym == expected_disp for sym in syms), (label, rank, syms)
            if mode == "allgather":
                assert "HcclAllGather" in all_syms[rank]
                assert "HcclReduceScatter" in all_syms[rank]
                assert "HcclAlltoAll" not in all_syms[rank]
            elif mode == "mc2":
                assert "aclnnMoeDistributeCombineV3" in all_syms[rank]
            elif mode == "alltoall":
                assert "HcclAlltoAll" in all_syms[rank]


def _make_chain_artifacts() -> tuple[HostSourceArtifact, HostSourceArtifact, HostSourceArtifact]:
    """Construct representative multi-file upstream MoE comm caller chain AST artifacts."""
    fwd_ctx_src = (
        b"from enum import Enum, auto\n"
        b"from vllm_ascend.distributed.device_communicators.npu_communicator import NpuCommunicator\n"
        b"from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcher\n\n"
        b"class MoECommType(Enum):\n"
        b"    ALLGATHER = auto()\n"
        b"    MC2 = auto()\n"
        b"    ALLTOALL = auto()\n"
        b"    LOCAL = auto()\n\n"
        b"def set_mc2_tokens_capacity(vllm_config, capacity_cfg):\n"
        b"    tp = max(1, vllm_config.parallel_config.tensor_parallel_size)\n"
        b"    if capacity_cfg.prefill_mc2:\n"
        b"        raw_max = max(1, capacity_cfg.max_num_batched_tokens)\n"
        b"    elif capacity_cfg.graph_capture_mode != 'eager' and capacity_cfg.decode_capture_buckets:\n"
        b"        raw_max = max(capacity_cfg.decode_capture_buckets)\n"
        b"    else:\n"
        b"        raw_max = max(1, capacity_cfg.max_num_seqs * max(1, capacity_cfg.verify_width))\n"
        b"    tokens_per_tp = (raw_max + tp - 1) // tp\n"
        b"    limit = 4096 if (capacity_cfg.effective_fused_mc2 > 0 and capacity_cfg.megamoe_supported) else 512\n"
        b"    return min(tokens_per_tp, limit) * tp\n\n"
        b"def _select_capacity_and_world_size_moe_comm_method(\n"
        b"    num_tokens, vllm_config, num_experts_per_tok, mc2_tokens_capacity,\n"
        b"    arch_family='A5', local_physical_experts=16,\n"
        b"):\n"
        b"    ep_world_size = (\n"
        b"        vllm_config.parallel_config.world_size_across_dp\n"
        b"        // vllm_config.parallel_config.pipeline_parallel_size\n"
        b"    )\n"
        b"    req = vllm_config.parallel_config.moe_comm_mode\n"
        b"    if (not vllm_config.model_config.is_moe or not vllm_config.parallel_config.enable_expert_parallel\n"
        b"            or vllm_config.parallel_config.ep_size <= 1 or ep_world_size <= 1):\n"
        b"        if req not in ('auto', 'local'):\n"
        b"            raise ValueError('cli_override_requires_ep')\n"
        b"        return MoECommType.LOCAL\n"
        b"    if req == 'local':\n"
        b"        raise ValueError('local_forbids_active_ep')\n"
        b"    if vllm_config.lora_config is not None:\n"
        b"        if req == 'mc2':\n"
        b"            raise ValueError('lora_forbids_mc2')\n"
        b"        if req not in ('auto', 'alltoall', 'alltoallv', 'ep_alltoall'):\n"
        b"            raise ValueError('lora_requires_alltoall')\n"
        b"        return MoECommType.ALLTOALL\n"
        b"    if vllm_config.additional_config.combine_quant_mode != 0 and arch_family != 'A5':\n"
        b"        raise ValueError('combine_quant_mode_requires_a5')\n"
        b"    if req == 'mc2':\n"
        b"        if arch_family == 'A2' and (local_physical_experts > 24 or ep_world_size < 16):\n"
        b"            raise ValueError('a2_mc2_hardware_guard')\n"
        b"        return MoECommType.MC2\n"
        b"    if req == 'allgather':\n"
        b"        return MoECommType.ALLGATHER\n"
        b"    if req in ('alltoall', 'alltoallv', 'ep_alltoall'):\n"
        b"        return MoECommType.ALLTOALL\n"
        b"    if arch_family == 'A5':\n"
        b"        if num_tokens <= mc2_tokens_capacity and ep_world_size > 1:\n"
        b"            return MoECommType.MC2\n"
        b"        if ep_world_size <= num_experts_per_tok:\n"
        b"            return MoECommType.ALLGATHER\n"
        b"        return MoECommType.ALLTOALL\n"
        b"    if arch_family == 'A3':\n"
        b"        if num_tokens <= mc2_tokens_capacity and ep_world_size > 1:\n"
        b"            return MoECommType.MC2\n"
        b"        return MoECommType.ALLTOALL\n"
        b"    if local_physical_experts <= 24 and ep_world_size >= 16 and num_tokens <= mc2_tokens_capacity:\n"
        b"        return MoECommType.MC2\n"
        b"    if vllm_config.parallel_config.data_parallel_size > 1:\n"
        b"        return MoECommType.ALLGATHER\n"
        b"    return MoECommType.ALLTOALL\n\n"
        b"def select_moe_comm_for_forward(\n"
        b"    vllm_config, num_tokens_across_dp, capacity_cfg, arch_family,\n"
        b"    num_experts_per_tok, local_physical_experts,\n"
        b"):\n"
        b"    if vllm_config.parallel_config.pipeline_parallel_size < 1:\n"
        b"        raise ValueError('invalid_pp')\n"
        b"    if vllm_config.parallel_config.world_size_across_dp % vllm_config.parallel_config.pipeline_parallel_size != 0:\n"
        b"        raise ValueError('pp_world_non_divisible')\n"
        b"    max_tokens_across_dp = max(num_tokens_across_dp)\n"
        b"    mc2_tokens_capacity = set_mc2_tokens_capacity(vllm_config, capacity_cfg)\n"
        b"    ep_world_size = (\n"
        b"        vllm_config.parallel_config.world_size_across_dp\n"
        b"        // vllm_config.parallel_config.pipeline_parallel_size\n"
        b"    )\n"
        b"    comm_type = _select_capacity_and_world_size_moe_comm_method(\n"
        b"        max_tokens_across_dp, vllm_config, num_experts_per_tok,\n"
        b"        mc2_tokens_capacity, arch_family=arch_family,\n"
        b"        local_physical_experts=local_physical_experts,\n"
        b"    )\n"
        b"    comm_backend = NpuCommunicator(ep_world_size).resolve_comm_backend(comm_type)\n"
        b"    dispatched = TokenDispatcher(comm_backend).dispatch_comm_path(ep_world_size)\n"
        b"    return {\n"
        b"        'comm_type': dispatched,\n"
        b"        'ep_world_size': ep_world_size,\n"
        b"        'max_tokens_across_dp': max_tokens_across_dp,\n"
        b"        'mc2_tokens_capacity': mc2_tokens_capacity,\n"
        b"    }\n"
    )
    comm_src = (
        b"class NpuCommunicator:\n"
        b"    def __init__(self, ep_world_size):\n"
        b"        self.ep_world_size = ep_world_size\n\n"
        b"    def resolve_comm_backend(self, comm_type):\n"
        b"        if comm_type.name == 'MC2' and self.ep_world_size <= 1:\n"
        b"            raise ValueError('mc2_requires_ep_gt_1')\n"
        b"        return comm_type\n"
    )
    disp_src = (
        b"class TokenDispatcher:\n"
        b"    def __init__(self, comm_type):\n"
        b"        self.comm_type = comm_type\n\n"
        b"    def dispatch_comm_path(self, ep_world_size):\n"
        b"        if self.comm_type.name == 'LOCAL' and ep_world_size > 1:\n"
        b"            return 'local'\n"
        b"        return self.comm_type.value\n"
    )
    return (
        HostSourceArtifact(
            ASCEND_FORWARD_CONTEXT_PATH, fwd_ctx_src,
            expected_blob_sha1=compute_git_blob_sha1(fwd_ctx_src),
            role="caller_context", entry_function="select_moe_comm_for_forward",
        ),
        HostSourceArtifact(
            NPU_COMMUNICATOR_PATH, comm_src,
            expected_blob_sha1=compute_git_blob_sha1(comm_src),
            role="communicator",
        ),
        HostSourceArtifact(
            TOKEN_DISPATCHER_PATH, disp_src,
            expected_blob_sha1=compute_git_blob_sha1(disp_src),
            role="dispatcher",
        ),
    )


def test_selector_contract_full_chain_thresholds_pp_and_all_archs() -> None:
    """Upgraded pure-Host AST verifies DP max, threshold sides, group width, PP, and A2/A3/A5."""
    cap_inputs = Mc2CapacityInputs(
        max_num_seqs=128,
        max_num_batched_tokens=4096,
        verify_width=1,
        decode_capture_buckets=(),
        graph_capture_mode="eager",
        prefill_mc2=False,
    )
    cap = compute_mc2_tokens_capacity(
        tensor_parallel_size=4,
        max_num_seqs=cap_inputs.max_num_seqs,
        max_num_batched_tokens=cap_inputs.max_num_batched_tokens,
        verify_width=cap_inputs.verify_width,
        decode_capture_buckets=cap_inputs.decode_capture_buckets,
        graph_capture_mode=cap_inputs.graph_capture_mode,
        prefill_mc2=cap_inputs.prefill_mc2,
    )
    assert cap == 128
    artifacts = _make_chain_artifacts()

    # Check both sides of capacity (128 vs 129), group-width (ep=8 <= k=8 vs ep=16 > k=8), PP, and A5/A3/A2.
    chain_cases: tuple[tuple[Literal["A2", "A3", "A5"], int, int, int, int, tuple[int, ...], str], ...] = (
        ("A5", 2, 1, 4, 16, (128, 32), "mc2"),          # A5 at capacity upper bound (128 <= 128)
        ("A5", 2, 1, 4, 16, (129, 16), "allgather"),    # A5 just above capacity (129 > 128), ep=8 <= k=8
        ("A5", 2, 2, 4, 16, (128, 32), "mc2"),          # A5 PP=2, world=16 -> ep=8, T=128
        ("A5", 2, 2, 4, 16, (129, 16), "allgather"),    # A5 PP=2, ep=8 <= k=8 -> allgather (wrong_pp -> alltoall)
        ("A5", 4, 1, 4, 16, (144, 8, 4, 4), "alltoall"),  # A5 ep=16 > k=8 -> alltoall
        ("A3", 2, 1, 4, 16, (128, 16), "mc2"),          # A3 at capacity upper bound
        ("A3", 2, 1, 4, 16, (129, 16), "alltoall"),     # A3 over capacity -> alltoall
        ("A2", 4, 1, 4, 24, (128, 16), "mc2"),          # A2 ep=16 >= 16, local_experts=24 <= 24, T <= 128
        ("A2", 4, 1, 4, 25, (128, 16), "allgather"),    # A2 local_experts=25 > 24 with dp=4 -> allgather
        ("A2", 1, 1, 16, 16, (128,), "alltoall"),       # A2 ep=15? No, below tests ep < 16 with dp=1 -> alltoall
    )
    for arch, dp, pp, tp, local_exp, vec, expected in chain_cases:
        world = (15 if (arch == "A2" and dp == 1) else dp * tp * pp)
        inputs = MoeCommSelectorInputs(
            arch_family=arch,
            world_size_across_dp=world,
            pipeline_parallel_size=pp,
            tensor_parallel_size=tp,
            ep_world_size=world // pp,
            num_experts_per_tok=8,
            local_physical_experts=local_exp,
            dp_valid_tokens=vec,
            mc2_tokens_capacity=cap,
            dp_size=dp,
        )
        res = verify_moe_comm_chain_against_sources(
            artifacts,
            inputs,
            stack_pin=MOUNTED_VLLM_ASCEND_VERSION,
            mc2_capacity_inputs=cap_inputs,
            observed_head_commit=MOUNTED_VLLM_ASCEND_HEAD,
        )
        assert res.status == "verified"
        assert res.contract_decision is not None
        assert res.contract_decision.comm_type == res.host_comm_type == expected
        assert res.host_ep_world_size == world // pp
        assert res.host_max_tokens_across_dp == max(vec)
        assert res.host_mc2_tokens_capacity == cap
        assert len(res.verified_chain_steps) >= 3

    # Falsify wrong world (missing // pp) and wrong DP sum vs max directly via single-source A5/A3/A2 AST.
    fwd_art = artifacts[0]
    a5_pp_in = MoeCommSelectorInputs("A5", 16, 2, 4, 8, 8, 16, (129, 16), cap, dp_size=2)
    assert select_moe_comm_contract(replace(a5_pp_in, pipeline_parallel_size=1)).comm_type == "alltoall"
    a5_dp_in = MoeCommSelectorInputs("A5", 8, 1, 4, 8, 8, 16, (100, 32), cap, dp_size=2)
    assert select_moe_comm_contract(replace(a5_dp_in, dp_valid_tokens=(sum((100, 32)),))).comm_type == "allgather"

    # Verify non-A5 legacy single-file verification also passes without A5-only or body[-4:] restriction.
    a3_dec, a3_host = verify_moe_comm_contract_against_source(
        fwd_art.source_bytes,
        MoeCommSelectorInputs("A3", 8, 1, 4, 8, 8, 16, (129, 16), cap, dp_size=2),
        expected_blob=fwd_art.expected_blob_sha1 or "",
    )
    assert a3_dec.comm_type == a3_host == "alltoall"

    # Fail-closed on unexpected blob hash or sum/selector drift in AST.
    with pytest.raises(ModelingError, match="moe_comm_host_source_blob_mismatch"):
        verify_moe_comm_chain_against_sources(
            (replace(fwd_art, expected_blob_sha1="0" * 40), artifacts[1], artifacts[2]),
            a5_dp_in,
            stack_pin=MOUNTED_VLLM_ASCEND_VERSION,
            mc2_capacity_inputs=cap_inputs,
        )
    sum_bug_src = fwd_art.source_bytes.replace(
        b"max_tokens_across_dp = max(num_tokens_across_dp)",
        b"max_tokens_across_dp = sum(num_tokens_across_dp)",
    )
    with pytest.raises(ModelingError, match="moe_comm_selector_contract_source_mismatch"):
        verify_moe_comm_chain_against_sources(
            (replace(fwd_art, expected_blob_sha1=compute_git_blob_sha1(sum_bug_src), source_bytes=sum_bug_src), artifacts[1], artifacts[2]),
            a5_dp_in,
            stack_pin=MOUNTED_VLLM_ASCEND_VERSION,
            mc2_capacity_inputs=cap_inputs,
        )


def test_selector_contract_cli_overrides_and_unsupported_combinations() -> None:
    """Verifies CLI overrides and dual-control rejections for unsupported combinations."""
    artifacts = _make_chain_artifacts()
    cap_inputs = Mc2CapacityInputs(128, 4096, 1, (), "eager", False)
    cap = 128

    for req_mode, expected_comm in (("allgather", "allgather"), ("alltoall", "alltoall"), ("mc2", "mc2")):
        over_cap_in = MoeCommSelectorInputs(
            "A5", 16, 1, 4, 16, 8, 8, (512, 16), cap, dp_size=4, requested_comm_mode=req_mode,
        )
        res = verify_moe_comm_chain_against_sources(
            artifacts, over_cap_in, stack_pin=MOUNTED_VLLM_ASCEND_VERSION, mc2_capacity_inputs=cap_inputs,
        )
        assert res.status == "verified"
        assert res.contract_decision is not None and res.contract_decision.comm_type == res.host_comm_type == expected_comm

    unsupported_cases = (
        MoeCommSelectorInputs("A5", 16, 1, 4, 16, 8, 8, (64,), cap, has_lora=True, requested_comm_mode="mc2"),
        MoeCommSelectorInputs("A3", 8, 1, 4, 8, 8, 16, (64,), cap, combine_quant_mode=1),
        MoeCommSelectorInputs("A2", 16, 1, 4, 16, 8, 25, (64,), cap, requested_comm_mode="mc2"),
        MoeCommSelectorInputs("A2", 8, 1, 4, 8, 8, 16, (64,), cap, requested_comm_mode="mc2"),
        MoeCommSelectorInputs("A5", 8, 1, 4, 8, 8, 16, (64,), cap, enable_expert_parallel=False, requested_comm_mode="mc2"),
        MoeCommSelectorInputs("A5", 10, 4, 2, 2, 8, 16, (64,), cap),
    )
    for bad_inputs in unsupported_cases:
        res = verify_moe_comm_chain_against_sources(
            artifacts, bad_inputs, stack_pin=MOUNTED_VLLM_ASCEND_VERSION, mc2_capacity_inputs=cap_inputs,
        )
        assert res.status == "verified_rejection"
        assert res.contract_rejected_reason is not None
        assert res.host_rejected_reason is not None


def test_selector_contract_blob_anchors_and_explicit_capability_gaps() -> None:
    """Strictly separates version pin, HEAD, and file blob anchors; emits structured CapabilityGap."""
    artifacts = _make_chain_artifacts()
    cap_inputs = Mc2CapacityInputs(128, 4096, 1, (), "eager", False)
    sample = MoeCommSelectorInputs("A5", 16, 2, 4, 8, 8, 16, (144, 16), 128, dp_size=2)

    # Case 1: nightly-main@a28bbccfd vs mounted container 0.19.1rc2.dev4080+g90f2e7b91 sharing a7b71ec672fc.
    # Supplying only ascend_forward_context.py MUST NOT falsely return verified parity!
    observed_container_anchors = (
        SourceBlobAnchor(ASCEND_FORWARD_CONTEXT_PATH, ASCEND_FORWARD_CONTEXT_BLOB, "caller_context"),
        SourceBlobAnchor(NPU_COMMUNICATOR_PATH, MOUNTED_NPU_COMMUNICATOR_BLOB, "communicator"),
        SourceBlobAnchor(TOKEN_DISPATCHER_PATH, MOUNTED_TOKEN_DISPATCHER_BLOB, "dispatcher"),
    )
    gap_res = verify_moe_comm_chain_against_sources(
        (artifacts[0],),
        sample,
        stack_pin="nightly-main@a28bbccfd",
        mc2_capacity_inputs=cap_inputs,
        observed_head_commit=MOUNTED_VLLM_ASCEND_HEAD,
        observed_upstream_version=MOUNTED_VLLM_ASCEND_VERSION,
        observed_blob_anchors=observed_container_anchors,
    )
    assert gap_res.status == "capability_gap"
    gap_codes = {gap.code for gap in gap_res.capability_gaps}
    assert "STACK_VERSION_HEAD_DIVERGENCE" in gap_codes
    assert "HOST_AST_CHAIN_FILE_MISSING" in gap_codes
    assert "STACK_MANIFEST_CHAIN_UNANCHORED" in gap_codes

    # Case 2: Unprovable external runtime call in AST emits structured HOST_AST_CHAIN_UNPROVABLE gap.
    unprovable_fwd = (
        b"from torch_npu.contrib import runtime_probe\n"
        b"def select_moe_comm_for_forward(vllm_config, num_tokens_across_dp, capacity_cfg):\n"
        b"    return runtime_probe(num_tokens_across_dp)\n"
    )
    unprovable_res = verify_moe_comm_chain_against_sources(
        (HostSourceArtifact(ASCEND_FORWARD_CONTEXT_PATH, unprovable_fwd, compute_git_blob_sha1(unprovable_fwd)), artifacts[1], artifacts[2]),
        sample,
        stack_pin=MOUNTED_VLLM_ASCEND_VERSION,
        mc2_capacity_inputs=cap_inputs,
    )
    assert unprovable_res.status == "capability_gap"
    assert any(gap.code == "HOST_AST_CHAIN_UNPROVABLE" for gap in unprovable_res.capability_gaps)


def test_offline_cold_start_no_network_no_torch_a_d_a_determinism() -> None:
    """Cold-start offline subprocess with blocked sockets executes A -> D -> A deterministically."""
    script = """
import json, socket, sys
from dataclasses import replace

def _deny_net(*args, **kwargs):
    raise RuntimeError("offline_network_disabled")

socket.socket = _deny_net  # type: ignore[misc]

from mindie_agent import sim
from mindie_agent.sim.frontend import admit_and_compile_step

def run_cell(pp, pair):
    spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8 * pp),
        parallel=sim.ParallelSpec(dp=2, tp=4, ep=8, pp=pp),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(
            quant="bf16", graph_capture="eager", fused_mc2=0,
            force_eplb=False, prefill_mc2=False, moe_comm_mode="auto",
        ),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=128, max_num_batched_tokens=4096),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    sc = sim.resolve_scenario(spec)
    req = sim.PrefillRequest(bs=2, prompt_len=max(pair), prompt_lens=pair)
    views = sim.resolve_step(sc, req).request_views
    step = sim.resolve_step(sc, replace(req, request_views=views))
    compiled = admit_and_compile_step(step, evaluate=True)
    disp = sorted({
        k.abi_binding.aclnn_symbol
        for _, ks in compiled.physical_plan.kernels_by_rank
        for k in ks
        if k.occurrence_key[-1].endswith(".dispatch")
    })
    return {
        "sha": compiled.realized_execution_sha256,
        "span_ms": compiled.span_ms,
        "disp": disp,
    }

a1 = run_cell(1, (128, 32))
d = run_cell(2, (144, 16))
a2 = run_cell(1, (128, 32))
loaded = [m for m in ("torch", "torch_npu") if m in sys.modules]
assert a1 == a2, (a1, a2)
assert a1["disp"] == ["aclnnMoeDistributeDispatchV3"], a1
assert d["disp"] == ["aclnnMoeInitRoutingV3"], d
assert not loaded, loaded
print(json.dumps({"a1": a1, "d": d, "a2": a2, "loaded": loaded}))
"""
    env = {
        k: v for k, v in os.environ.items()
        if k not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"}
    }
    env["ASCEND_RT_VISIBLE_DEVICES"] = ""
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["PYTHONPATH"] = os.getcwd()
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert '"loaded": []' in proc.stdout


def test_b3_five_way_slot_conservation_and_replica_alignment() -> None:
    """Verify five-way MoE slot accounting, no skewed uniform fallback, AG-tail/AG-force, and Track C parity."""
    from dataclasses import replace as _dc_replace

    from mindie_agent.sim.frontend import admit_and_compile_step
    from mindie_agent.sim.schema.common import ModelingError

    with pytest.raises(ModelingError, match="source_force_eplb_requires_allocation_ledger"):
        build_ep_routing_realization(
            stage=0,
            layer_idx=3,
            role="decode",
            ep=4,
            logical_experts=16,
            physical_experts=16,
            total_redundant_slots=0,
            force_eplb_active=True,
            top_k=8,
            tokens=0,
            group_rows=(0, 0, 0, 0),
            verify_width=1,
            valid_rank_tokens=(0, 0, 0, 0),
            allocated_rank_tokens=(0, 0, 0, 0),
        )

    skewed_prob = build_ep_routing_realization(
        stage=0,
        layer_idx=3,
        role="prefill",
        ep=8,
        logical_experts=128,
        physical_experts=128,
        total_redundant_slots=0,
        force_eplb_active=False,
        top_k=8,
        tokens=36,
        group_rows=(11,) * 14 + (10, 10),
        verify_width=1,
        valid_rank_tokens=(36, 36, 36, 36, 4, 4, 4, 4),
        allocated_rank_tokens=(36, 36, 36, 36, 4, 4, 4, 4),
        padded_transport_tokens=288,
        is_probabilistic=True,
    )
    assert skewed_prob.allocation_basis == "probabilistic_ep_estimate"
    assert skewed_prob.realization_mode == "probabilistic_estimate"
    assert skewed_prob.applicability_scope == "probabilistic_straggler_ep_bound"
    assert skewed_prob.routing_policy == "skewed"
    assert skewed_prob.global_routed_tokens == skewed_prob.valid_slots == 1280
    assert skewed_prob.padded_transport_slots == 2304
    assert skewed_prob.uniform_source_assignments == (288, 288, 288, 288, 32, 32, 32, 32)
    assert skewed_prob.local_received_tokens == 174

    # AG-tail (BS=3) via resolve_ep_token_partition + resolve_ep_load_estimate + build_ep_routing_realization:
    # source_valid_slots == (8, 8, 8, 0), valid_slots == 24, capacity == padded == 32.
    from mindie_agent.sim.prediction.collectives.moe_transport import (
        resolve_ep_load_estimate,
        resolve_ep_token_partition,
    )
    from mindie_agent.sim.resolve.deployment import resolve_deployment
    from mindie_agent.sim.resolve.step import resolve_step_request

    spec_tail = sim.SimulationSpec(
        model="deepseek-v3",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="eager", moe_comm_mode="allgather"),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=16, max_num_batched_tokens=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    sc_tail = sim.resolve_scenario(spec_tail)
    st_tail = sim.resolve_step(sc_tail, sim.DecodeRequest(bs=3, ctx=64))
    deployment = resolve_deployment(st_tail.scenario)
    m_tail = deployment.contract.model
    plan_tail = m_tail.layer_plans[3]
    part_tail = resolve_ep_token_partition(
        ep=4, dp=1, tp=4, replica=0, active_tokens=3, capture_padded_tokens=3,
        views_by_replica=dict(resolve_step_request(st_tail).requests_by_replica),
    )
    load_tail = resolve_ep_load_estimate(
        model=m_tail, plan=plan_tail, schema_parallel=deployment.runtime.parallel,
        partition=part_tail, top_k=plan_tail.top_k, ep=4, force_eplb_active=False,
        total_redundant_slots=0, probabilistic_allowed=True, routing_assumption="continuous_balanced",
        ep_rank=0, physical_experts=plan_tail.num_experts,
    )
    assert load_tail.allocation_ledger is not None
    rt_tail = build_ep_routing_realization(
        stage=0, layer_idx=3, role="decode", ep=4,
        logical_experts=plan_tail.num_experts, physical_experts=plan_tail.num_experts,
        total_redundant_slots=0, force_eplb_active=False, top_k=plan_tail.top_k,
        tokens=part_tail.local_allocated_tokens, group_rows=load_tail.allocation_ledger.rank_expert_rows[0],
        verify_width=1, ep_rank=0, source_ledger=load_tail.allocation_ledger,
        valid_rank_tokens=part_tail.valid_rows_by_rank,
        allocated_rank_tokens=part_tail.allocated_rows_by_rank,
        padded_transport_tokens=4, is_probabilistic=False,
    )
    assert rt_tail.uniform_source_assignments == (8, 8, 8, 0)
    assert rt_tail.global_routed_tokens == rt_tail.valid_slots == 24
    assert rt_tail.capacity_slots == 32
    assert rt_tail.padded_transport_slots == 32
    assert rt_tail.realization_mode == "exact_routing"
    assert rt_tail.applicability_scope == "balanced_expert_ledger"
    assert rt_tail.local_received_tokens == 6

    # AG-force (BS=3, force_eplb=True): logical == physical GMM group.routing parity.
    spec_force = _dc_replace(
        spec_tail,
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="eager", moe_comm_mode="allgather", force_eplb=True),
    )
    sc_force = sim.resolve_scenario(spec_force)
    st_force = sim.resolve_step(sc_force, sim.DecodeRequest(bs=3, ctx=64))
    comp_force = admit_and_compile_step(st_force, evaluate=False)
    log_force = next(
        n for _, ns in comp_force.build_result.nodes_by_rank
        for n in ns if n.op_id == "s0.l3.expert_down"
    )
    phy_force = next(
        k for _, ks in comp_force.physical_plan.kernels_by_rank
        for k in ks if k.occurrence_key[-1] == "s0.l3.expert_down"
    )
    assert log_force.execution.moe.routing_realization.value == phy_force.spec.grouped.value.routing.value
    assert phy_force.spec.grouped.value.routing.value.allocation_basis == "source_force_eplb_cursor"
    assert phy_force.spec.grouped.value.routing.value.uniform_source_assignments == (8, 8, 8, 0)

    # Track C DP skew across all replicas (TP4/K8 -> 1280, TP2/K4 -> 640).
    for tp_val, ep_val, pair, expected_slots in (
        (4, 8, (144, 16), 1280),
        (2, 4, (144, 16), 640),
    ):
        spec_b = sim.SimulationSpec(
            model="deepseek-v3",
            hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=ep_val),
            parallel=sim.ParallelSpec(dp=2, tp=tp_val, ep=ep_val),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="w8a8", graph_capture="eager", moe_comm_mode="allgather"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=16, max_num_batched_tokens=512),
            expert=sim.ExpertOverrides(layers=4, num_experts_per_tok=expected_slots // 160),
            admission_tier="structural_probe",
        )
        sc_b = sim.resolve_scenario(spec_b)
        req_b = sim.PrefillRequest(bs=2, prompt_len=max(pair), prompt_lens=pair)
        views_b = sim.resolve_step(sc_b, req_b).request_views
        st_b = sim.resolve_step(sc_b, _dc_replace(req_b, request_views=views_b))
        comp_b = admit_and_compile_step(st_b, evaluate=False)
        for rank, ks in comp_b.physical_plan.kernels_by_rank:
            up_op = next(
                k for k in ks if k.occurrence_key[-1] in {"s0.l3.expert_up", "s0.l3.expert_down"}
            )
            rt = up_op.spec.grouped.value.routing.value
            assert rt.global_routed_tokens == rt.valid_slots == expected_slots, (rank, rt)
            assert rt.realization_mode == "probabilistic_estimate"
            assert rt.allocation_basis == "probabilistic_ep_estimate"
            assert rt.uniform_source_assignments == tuple(v * rt.top_k for v in rt.source_valid_tokens)
