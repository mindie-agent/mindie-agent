# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import replace
from math import prod

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    PortName,
    ResolvedAbiCapability,
    parse_dtype_code,
)
from mindie_agent.sim.ir.leaf_linkage import (
    RoutingRealizationContract,
    TensorPortContract,
    TokenRouteWitness,
)
from mindie_agent.sim.ir.leaf_program import DirectionalHbmAccess, LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import (
    AttnResParams,
    HyperConnKernelSpec,
    LeafKernelSpec,
    MhcParams,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.hyper_connections import leaf as hc_leaf_module
from mindie_agent.sim.prediction.operators.hyper_connections.leaf import (
    HYPER_CONNECTIONS_DESCRIPTOR,
    HyperConnectionsLeaf,
)
from mindie_agent.sim.prediction.operators.moe_routing.leaf import MoeRoutingLeaf
from mindie_agent.sim.prediction.operators.moe_transport import MoeTransportLeaf, bind_native_peer
from mindie_agent.sim.schema.common import dtype_bytes

pytestmark = pytest.mark.tier0

_A5 = "Ascend950DT_9582"


def _port(name: str, shape: tuple[int, ...], dtype: str | DTypeCode = DTypeCode.BF16) -> TensorPortContract:
    dtype_code = parse_dtype_code(dtype)
    size = int(prod(shape) * dtype_bytes(dtype_code))
    return TensorPortContract(name, "ND", dtype_code, shape, shape, size, size)


def _op(
    family: str, impl: str, spec: LeafKernelSpec, *,
    inputs: tuple[TensorPortContract, ...] = (), outputs: tuple[TensorPortContract, ...] = (),
    group: Slot[HcclCommGroup] = EMPTY_SLOT,
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(impl, impl, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, "wave5d2"), ("wave5d2",), family, abi, (), (), spec, 0, group, 0, "eager", (), (),
        input_ports=inputs, output_ports=outputs,
    )


def _stage_ports(program: LeafExecutionProgram, stage_id: str) -> tuple[Slot[PortName], ...]:
    stage = next(stage for stage in program.stages if stage.stage_id == stage_id)
    return tuple(access.operand_port for access in stage.hbm_accesses)


def _names(*ports: str) -> tuple[Slot[PortName], ...]:
    return tuple(Slot.of(PortName(name)) for name in ports)


def _wave_accesses(program: LeafExecutionProgram) -> dict[str, tuple[DirectionalHbmAccess, ...]]:
    waves = (*program.tile_waves, *(wave for branch in program.branches for wave in branch.tile_waves))
    return {
        stage.stage_id: stage.hbm_accesses
        for wave in waves for stage, _ in wave.stage_runs() if stage.hbm_accesses
    }


def test_routing_gate_binds_bias_replicas_and_actual_output_names() -> None:
    op = _op(
        "moe_routing", "moe_gating_topk",
        MoeRoutingKernelSpec(tokens=4, num_experts=8, top_k=2, has_correction_bias=True),
        inputs=(_port("logits", (4, 8)), _port("bias", (8,))),
        outputs=(_port("ids", (4, 2), "int32"), _port("weights", (4, 2))),
    )
    program = MoeRoutingLeaf().build_program(op, resolve_hardware_env(_A5))
    assert _stage_ports(program, "load") == _names("logits", "bias", "bias")
    assert _stage_ports(program, "store") == _names("weights", "ids")
    assert [edge.dst_stage for edge in program.sync_edges] == ["score", "expert_topk", "selected_weights", "store"]
    assert program.total_work.total_aiv_ops > 0


def test_routing_pack_binds_gather_payload_separately_from_the_sort_input() -> None:
    op = _op(
        "moe_routing", symbols.MoeInitRoutingV3,
        MoeRoutingKernelSpec(variant="moe_init_routing_v3", tokens=4, hidden_size=64, num_experts=8, top_k=2),
        inputs=(_port("x", (4, 64)), _port("expert_idx", (4, 2), "int32")),
        outputs=(_port("expanded_x", (8, 64)), _port("expanded_row_idx", (8,), "int32"),
                 _port("expert_tokens_count", (8,), "int64")),
    )
    program = MoeRoutingLeaf().build_program(op, resolve_hardware_env(_A5))
    assert _stage_ports(program, "load") == _names("expert_idx", "expert_idx")
    gather = _stage_ports(program, "gather_load")
    assert gather and all(port == Slot.of(PortName("x")) for port in gather)
    assert _stage_ports(program, "store") == _names("expanded_row_idx", "expert_tokens_count", "expanded_x")


def test_routing_topk_keeps_candidate_workspace_unbound() -> None:
    op = _op(
        "moe_routing", symbols.Topk,
        MoeRoutingKernelSpec(tokens=2, num_experts=16_384, top_k=4),
        inputs=(_port("x", (2, 16_384)),),
        outputs=(_port("values", (2, 4)), _port("indices", (2, 4), "int64")),
    )
    program = MoeRoutingLeaf().build_program(op, resolve_hardware_env(_A5))
    assert _stage_ports(program, "load") == _names("x")
    assert _stage_ports(program, "publish_candidates") == (EMPTY_SLOT, EMPTY_SLOT)
    assert _stage_ports(program, "reload_candidates") == (EMPTY_SLOT, EMPTY_SLOT)
    assert _stage_ports(program, "store") == _names("values", "indices")


def test_native_transport_records_directed_urma_queue_and_lowered_work() -> None:
    routing = RoutingRealizationContract(
        "wave5d2", "balanced", 2, 2, 2, 0, 1, 2, 1, 1, (1,), 1, 1.0, 1, 1.0,
        ordered_routes=(TokenRouteWitness(0, 0, 0, 1, 0, 0), TokenRouteWitness(1, 0, 0, 0, 0, 1)),
    )
    op = _op(
        "moe_transport", "ep_alltoall_dispatch",
        MoeDispatchKernelSpec(variant="moe_ep_alltoall_normal", tokens=1, hidden_size=64, routing=Slot.of(routing)),
        group=Slot.of(HcclCommGroup("ep", (0, 1), "URMA", fabric_tier="d2d_inter_node")),
    )
    hw = resolve_hardware_env(_A5)
    program = MoeTransportLeaf().build_program(op, hw)
    protocol = program.native_peer.value
    assert program.execution_kind == "native_peer"
    assert protocol.protocol_kind == "urma_peer"
    assert protocol.incoming_peer_ranks == (1,)
    assert protocol.chunk_bytes == 192
    (entry,) = protocol.queue_trace.value.submissions
    assert (entry.peer_rank, entry.wqebb_count, entry.payload_bytes) == (1, 2, 192)
    assert [stage.stage_id for stage in program.stages] == [
        "peer_routes_ready", "issue_done", "peer_arrival", "drain_done", "consumer_ready",
    ]
    assert program.core_type == "HCCL"
    assert program.stages[0].stage_role == "launch"
    lowered = bind_native_peer(program, hw)
    work = dict(lowered.work)
    assert "link" not in work
    assert work["nic_port:0:d2d_inter_node:0:tx"] == work["nic_port:0:d2d_inter_node:0:rx"] == 192

    engine = _typed_engine(hw, (op,))
    ready = engine.submit("ready")
    incoming = engine.future("incoming")
    outgoing = engine.future("outgoing")
    completion = engine.submit("remote-arrival", latency=1.0)
    engine.on_complete(completion, lambda _: engine.resolve(incoming), native_hook=True)
    done, _ = lowered.start_with_handles(
        engine, "dispatch", ready,
        send_placeholders={(0, 1, "payload_exchange"): outgoing, (1, 0, "payload_exchange"): incoming},
    )
    engine.advance()
    assert outgoing.time is not None and incoming.time is not None and done.time is not None
    assert outgoing.time < incoming.time < done.time


def test_transport_collective_preserves_fractional_token_work() -> None:
    op = _op(
        "moe_transport", "moe_transport_allgather",
        MoeDispatchKernelSpec(variant="moe_allgather_dispatch", tokens=1.5, hidden_size=64),
    )
    hw = resolve_hardware_env(_A5)
    program = MoeTransportLeaf().build_program(op, hw)
    assert program.execution_kind == "dag"
    assert program.total_work.hbm_read_bytes == program.total_work.hbm_write_bytes == 192
    assert not program.native_peer.present
    with pytest.raises(ValueError, match="moe_transport_requires_peer_queue"):
        bind_native_peer(program, hw)


@pytest.mark.parametrize("sku", (_A5, "Ascend910_9382"))
def test_hc_post_binds_each_coefficient_plane_and_residual_output(sku: str) -> None:
    op = _op(
        "hyper_connections", "HcPost",
        HyperConnKernelSpec(variant="mhc_post_mix", tokens=2, hidden_size=64, mhc=Slot.of(MhcParams(4))),
        inputs=(_port("x", (2, 64)), _port("residual", (2, 4, 64)),
                _port("post", (2, 4), "fp32"), _port("comb", (2, 4, 4), "fp32")),
        outputs=(_port("y", (2, 4, 64)),),
    )
    leaf = HyperConnectionsLeaf()
    assert isinstance(HYPER_CONNECTIONS_DESCRIPTOR.kernel, HyperConnectionsLeaf)
    hw = resolve_hardware_env(sku)
    program = leaf.build_program(op, hw)
    if sku == _A5:
        accesses = _wave_accesses(program)
        assert program.execution_kind == "parallel_branches"
        assert tuple(access.operand_port for access in accesses["post.0.r0.coeff"]) == _names("post", "comb")
        assert tuple(access.operand_port for access in accesses["post.0.r0.d0.read"]) == _names("x", "residual")
        assert tuple(access.operand_port for access in accesses["post.0.r0.d0.write"]) == _names("y")
    else:
        assert _stage_ports(program, "coefficients.0") == _names("post", "comb")
        assert _stage_ports(program, "load_x.0") == _names("x")
        assert _stage_ports(program, "load_residual.0") == _names("residual")
        assert _stage_ports(program, "store.0") == _names("y")
        aggregate = leaf.build_program(replace(op, input_ports=()), hw)
        assert _stage_ports(aggregate, "coefficients.0") == (EMPTY_SLOT,)
    assert program.total_work.total_aiv_ops > 0


def test_hc_pre_keeps_split_k_workspace_unbound() -> None:
    op = _op(
        "hyper_connections", "HcPre",
        HyperConnKernelSpec(variant="mhc_fused_native", tokens=2, hidden_size=256, mhc=Slot.of(MhcParams(4))),
        inputs=(_port("x", (2, 4, 256)), _port("hc_fn", (24, 1024), "fp32"),
                _port("hc_scale", (3,), "fp32"), _port("hc_base", (24,), "fp32")),
        outputs=(_port("y", (2, 256)), _port("post", (2, 4), "fp32"), _port("comb_frag", (2, 4, 4), "fp32")),
    )
    program = HyperConnectionsLeaf().build_program(op, resolve_hardware_env(_A5))
    assert program.execution_kind == "periodic_waves"
    assert program.memory_delta.workspace_peak_bytes > 0
    accesses = _wave_accesses(program)
    for suffix, port in ((".weight", "hc_fn"), (".base", "hc_base"), (".pre_scale", "hc_scale"),
                         (".post_out", "post"), (".comb_out", "comb_frag")):
        bindings = tuple(access.operand_port for stage, terms in accesses.items()
                         if stage.endswith(suffix) for access in terms)
        assert bindings and bindings == _names(*(port,) * len(bindings))
    for suffix in (".projection_out", ".partials"):
        bindings = tuple(access.operand_port for stage, terms in accesses.items()
                         if stage.endswith(suffix) for access in terms)
        assert bindings and all(port == EMPTY_SLOT for port in bindings)


def test_hc_attention_residual_binds_history_and_leaves_score_scratch_unbound() -> None:
    op = _op(
        "hyper_connections", "AttnResFwd",
        HyperConnKernelSpec(variant="attn_res_prefix", tokens=2, hidden_size=64,
                            attn_res=Slot.of(AttnResParams(2, 2, 2))),
        inputs=(_port("prefix_sum", (2, 64)), _port("block_residual", (2, 2, 64)),
                _port("proj_weight", (1, 64)), _port("norm_weight", (64,))),
        outputs=(_port("hidden_states", (2, 64)),),
    )
    hw = resolve_hardware_env(_A5)
    leaf = HyperConnectionsLeaf()
    assert isinstance(HYPER_CONNECTIONS_DESCRIPTOR.kernel, HyperConnectionsLeaf)
    program = leaf.build_program(op, hw)
    assert _stage_ports(program, "prefix_inputs") == _names("prefix_sum")
    assert _stage_ports(program, "history_inputs") == _names("block_residual")
    assert _stage_ports(program, "score_weights") == _names("proj_weight", "norm_weight")
    assert _stage_ports(program, "history_scores_store") == (EMPTY_SLOT,)
    assert _stage_ports(program, "history_scores_reload") == (EMPTY_SLOT,)
    assert _stage_ports(program, "prefix_output") == _names("hidden_states")
    legacy = leaf.build_program(replace(op, input_ports=(), output_ports=()), hw)
    assert legacy.total_work == program.total_work

    fused_abi = replace(op.abi_binding, active_feature_flags=frozenset({"attn_res_prefix_fusion"}))
    fused = leaf.build_program(replace(op, abi_binding=fused_abi), hw)
    fused_stages = {stage.stage_id for stage in fused.stages}
    assert "history_scores_store" not in fused_stages
    assert "history_scores_reload" not in fused_stages
    assert fused.memory_delta.ub_peak_bytes > 0
    assert fused.total_work.total_aiv_ops == program.total_work.total_aiv_ops


def test_hyper_connections_leaf_retires_concrete_subclass_inheritance() -> None:
    assert "RegBaseHcLeaf" not in vars(hc_leaf_module)
    assert HyperConnectionsLeaf.__subclasses__() == []
    assert isinstance(HYPER_CONNECTIONS_DESCRIPTOR.kernel, HyperConnectionsLeaf)
    assert "attn_res_prefix_fusion" in HYPER_CONNECTIONS_DESCRIPTOR.declared_feature_flags
