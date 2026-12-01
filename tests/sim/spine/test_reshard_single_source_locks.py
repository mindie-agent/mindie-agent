# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression locks for Pass 4.4b-1 (RC-2): single-source per-occurrence ReshardAction & exact region reattachment."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from mindie_agent.sim import api
from mindie_agent.sim.catalog.ops import comm_op, vector_op
from mindie_agent.sim.optimization.dual_bound import (
    build_dual_inputs_from_scenario,
    build_global_pre_lowering_inputs,
    certify_lower_bound,
)
from mindie_agent.sim.prediction.collectives.protocol import lower_reshard_action
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.network.peaks import occurrence_transport_bound_ms
from mindie_agent.sim.prediction.frontend.ports import (
    _reattach_semantic_regions,
    build_semantic_regions,
    project_directed_transport_obligations,
)
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.operators.attention._cp_tiling import (
    CACHE_GQA_SITE,
    CACHE_PUBLICATION,
    HISTORY_ATTENTION,
    HISTORY_DECODE_SITE,
    VLLM_REVISION,
    ContextParallelPlan,
    cp_decode_suffix,
    lower_cp_collectives,
)
from mindie_agent.sim.prediction.operators.moe_transport import moe_transport_exchange as mte
from mindie_agent.sim.prediction.operators.moe_transport.moe_transport import Transport
from mindie_agent.sim.prediction.sharding import local_tp, sequence_parallel
from mindie_agent.sim.prediction.sharding.ffn_rules import derive_ep_alltoall_reshard
from mindie_agent.sim.prediction.spine import _extract_prepared_semantic_regions
from mindie_agent.sim.primitives import load_primitives
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import AxisPartition, ParallelSpec, ReshardAction, TensorShardingSpec, derive_reshard
from mindie_agent.sim.schema.stack import RuntimeQuantPlan
from mindie_agent.sim.schema.subgraphs import SemanticRegion, SemanticRegionGraph

pytestmark = pytest.mark.tier0


def _empty_quant_plan() -> RuntimeQuantPlan:
    return RuntimeQuantPlan(
        checkpoint_digest="rc2-test-checkpoint",
        stack_id="vllm-ascend",
    )


def _dummy_work_op(op_id: str = "l0.work", *, layer: int = 0, deps: tuple[str, ...] = ()) -> OpSpec:
    return OpSpec(
        op_id=op_id,
        family="rmsnorm",
        phase="decode",
        stage=0,
        layer=layer,
        requests=("r0",),
        semantic_shape=(128, 4096),
        local_shape=(128, 4096),
        padded_shape=(128, 4096),
        launch_shape=(128, 4096),
        vector_ops=1e8,
        deps=deps,
        dtype="bf16",
    )


def test_ep_zero_remote_fraction_yields_zero_bytes_and_no_l_global_inversion() -> None:
    """Defect 1: ep_remote_fraction=0.0 must yield 0 B (not uniform (ep-1)/ep) and keep L_global <= L_cur."""
    zero_action = derive_ep_alltoall_reshard((128, 4096), ep=2, elem_bytes=2, remote_fraction=0)
    assert zero_action.kind == "alltoall"
    assert zero_action.axis == "ep"
    assert zero_action.group_width == 2
    assert zero_action.directional_bytes_per_rank == 0
    assert zero_action.irreducible is False

    uniform_action = derive_ep_alltoall_reshard((128, 4096), ep=2, elem_bytes=2)
    assert uniform_action.directional_bytes_per_rank == 524_288
    assert uniform_action.irreducible is True

    # Exact Codex Astra Max counterexample: 2-rank A5 EP=2 with all-local alltoallv(link_bytes=0).
    work = _dummy_work_op("l0.pre")
    local_only_a2a = replace(
        comm_op(
            op_id="l0.ep_alltoallv",
            deps=(work.op_id,),
            stage=0,
            layer=0,
            requests=("r0",),
            family="alltoallv",
            phase="decode",
            recipe="expert_dispatch",
            link_bytes=0.0,
            shape=(128, 4096),
            metadata=(("group_axis", "ep"), ("comm_group_size", 2)),
        ),
        dtype="bf16",
    )
    parallel = ParallelSpec(dp=2, tp=1, ep=2, pp=1)
    regions = build_semantic_regions((work, local_only_a2a), parallel=parallel, quant_plan=_empty_quant_plan())
    assert all(len(reg.irreducible_reshards) == 0 for reg in regions)

    pt_a5 = load_primitives("Ascend950DT_9582")
    a5_case = api.compose_case(
        "qwen3.8-flash-next",
        "Ascend950DT_9582",
        options={"layers": 1, "tp": 1, "ep": 2, "dp": 2, "pp": 1, "num_devices": 2},
    )
    machine = parse_case(a5_case).machine
    scen = SimpleNamespace(
        machine=machine,
        atomic_ops=(
            SimpleNamespace(replica=0, ops=(work, local_only_a2a)),
            SimpleNamespace(replica=1, ops=(work, local_only_a2a)),
        ),
        semantic_regions=regions,
    )
    for rate_mode in ("engine_ceiling", "certified_upper_capacity"):
        g_prog, g_dag, _ = build_global_pre_lowering_inputs(scen, primitive_table=pt_a5, rate_mode=rate_mode)
        c_prog, c_dag, _ = build_dual_inputs_from_scenario(scen, primitive_table=pt_a5, rate_mode=rate_mode)
        g_cert, _ = certify_lower_bound(g_prog, g_dag)
        c_cert, _ = certify_lower_bound(c_prog, c_dag)
        assert 0 < g_cert.l_star_lean_ns <= c_cert.l_star_lean_ns, (
            f"rate_mode={rate_mode}: L_global={g_cert.l_star_lean_ns} > L_cur={c_cert.l_star_lean_ns}"
        )


def test_matmul_reduce_scatter_avoids_k_fold_overcount() -> None:
    """Defect 2: matmul_reduce_scatter with 3D GEMM local_shape=(M, N, K) bills 2D activation bytes only."""
    m_dim, n_dim, k_dim, tp = 128, 4096, 7168, 4
    expected_bytes = (m_dim * n_dim * 2 * (tp - 1)) // tp  # 786_432 (not 786_432 * 7168!)
    mmrs_with_input = OpSpec(
        op_id="l0.o_proj.mmrs",
        family="matmul_reduce_scatter",
        phase="prefill",
        stage=0,
        layer=0,
        requests=("r0",),
        semantic_shape=(m_dim, n_dim, k_dim),
        local_shape=(m_dim, n_dim, k_dim),
        padded_shape=(m_dim, n_dim, k_dim),
        launch_shape=(m_dim, n_dim, k_dim),
        flops=float(2 * m_dim * n_dim * k_dim),
        link_bytes=float(expected_bytes),
        recipe="mc2_matmul_reduce_scatter",
        dtype="bf16",
        metadata=(
            ("collective", "reduce_scatter"),
            ("group_axis", "tp"),
            ("comm_group_size", tp),
            ("input_shape", (m_dim, n_dim)),
            ("output_shape", (m_dim // tp, n_dim)),
            ("mc2_contract", {"abi": "matmul_reduce_scatter", "world_size": tp, "m": m_dim, "n": n_dim, "k": k_dim}),
        ),
    )
    mmrs_3d_only = replace(
        mmrs_with_input,
        op_id="l0.down_proj.mmrs",
        deps=(mmrs_with_input.op_id,),
        metadata=(("group_axis", "tp"), ("comm_group_size", tp)),
    )
    regions = build_semantic_regions(
        (mmrs_with_input, mmrs_3d_only),
        parallel=ParallelSpec(dp=1, tp=tp, ep=1, pp=1),
        quant_plan=_empty_quant_plan(),
    )
    reshards = [a for reg in regions for a in reg.irreducible_reshards]
    assert len(reshards) == 2
    for action, op in zip(reshards, (mmrs_with_input, mmrs_3d_only)):
        assert action.kind == "reduce_scatter"
        assert action.axis == "tp"
        assert action.group_width == tp
        assert action.directional_bytes_per_rank == expected_bytes
        assert action.op_id == op.op_id


def test_quantized_moe_dispatch_fp4_int8_and_all_local_routing() -> None:
    """Defect 3a: FP4 (0.5 B) and INT8 (1 B) MoE dispatch use payload_dtype without clamping; all-local routing is 0 B."""
    fp4_direct = derive_ep_alltoall_reshard((128, 4096), ep=4, elem_bytes=0.5)
    assert fp4_direct.directional_bytes_per_rank == 196_608  # (128 * 4096 * 0.5) * 3 / 4

    plan = SimpleNamespace(index=0, num_experts=8, top_k=2)
    quantized_op = vector_op(
        op_id="l0.quant", deps=(), stage=0, layer=0, requests=("r0",),
        elements=128, ops_per_element=1, dtype="fp4", family="quantize",
        phase="prefill", recipe="moe_quant", shape=(128, 4096),
    )
    for dispatch_dtype, payload_dtype, scale_dtype, expected_payload_b in (
        ("mxfp4", "fp4", "e8m0", 196_608),
        ("int8", "int8", "fp32", 393_216),
    ):
        transport = Transport(
            kind="alltoall",
            payload_dtype=payload_dtype,
            scale_dtype=scale_dtype,
            scale_granularity="block_32" if payload_dtype == "fp4" else "per_token",
            histogram_dtype="int32",
            dispatch_dtype=dispatch_dtype,
            scale_group=32 if payload_dtype == "fp4" else 0,
        )
        ops, _, _ = mte.dispatch(
            prefix="l0.moe",
            plan=plan,
            stage=0,
            requests=("r0",),
            quantized=quantized_op,
            transport=transport,
            rows=128,
            width=4096,
            ep=4,
            partitions=1,
            mode="prefill",
        )
        payload_op = next(op for op in ops if op.op_id.endswith(".moe_payload_dispatch"))
        assert int(round(payload_op.link_bytes)) == expected_payload_b
        # Lock both emitted payload_op and empty-op.dtype wire-only payload_dtype variant.
        for variant in (payload_op, replace(payload_op, dtype="")):
            regions = build_semantic_regions(
                (variant,),
                parallel=ParallelSpec(dp=4, tp=1, ep=4, pp=1),
                quant_plan=_empty_quant_plan(),
            )
            reshards = [a for reg in regions for a in reg.irreducible_reshards]
            assert len(reshards) == 1
            assert reshards[0].directional_bytes_per_rank == expected_payload_b
            assert reshards[0].op_id == payload_op.op_id

    # Explicit all-local routing matrix produces 0 link_bytes, remote_fraction=0.0, and 0 irreducible reshards.
    all_local_quant = replace(
        quantized_op,
        metadata=(
            ("moe_peer_counts", ((64, 0), (0, 64))),
            ("moe_peer_rank", 0),
            ("moe_peer_basis", "exact_local"),
        ),
    )
    t_int8 = Transport(
        kind="alltoall", payload_dtype="int8", scale_dtype="fp32",
        scale_granularity="per_token", histogram_dtype="int32", dispatch_dtype="int8",
    )
    local_ops, _, payload_id = mte.dispatch(
        prefix="l0.local_moe", plan=plan, stage=0, requests=("r0",),
        quantized=all_local_quant, transport=t_int8, rows=64, width=4096,
        ep=2, partitions=1, mode="decode",
    )
    local_combine = mte.combine(
        prefix="l0.local_moe", plan=plan, stage=0, requests=("r0",),
        deps=str(payload_id), transport=t_int8, rows=64, width=4096,
        ep=2, partitions=1, mode="decode", payload_dispatch=payload_id,
    )
    assert local_combine is not None
    all_local_colls = [op for op in (*local_ops, local_combine) if op.family == "alltoall"]
    assert all(op.link_bytes == 0.0 for op in all_local_colls)
    payload_meta = dict(next(op for op in all_local_colls if op.op_id.endswith(".moe_payload_dispatch")).metadata)
    assert payload_meta["remote_fraction"] == 0.0
    local_regions = build_semantic_regions(
        tuple(all_local_colls),
        parallel=ParallelSpec(dp=2, tp=1, ep=2, pp=1),
        quant_plan=_empty_quant_plan(),
    )
    assert all(len(reg.irreducible_reshards) == 0 for reg in local_regions)


def test_cp_tiling_avoids_double_count_on_byte_shaped_and_lse_collectives() -> None:
    """Defect 3b: _cp_tiling byte-shaped allgather and output_lse_exchange/pcp_gather match exact link_bytes."""
    cp_plan = ContextParallelPlan(
        stack_revision=VLLM_REVISION,
        caller_site=CACHE_GQA_SITE,
        phase="prefill",
        case=CACHE_PUBLICATION,
        tensors=(("cache_key", (16, 4, 128), 2), ("cache_value", (16, 4, 128), 2)),
        pcp_size=4,
        dcp_size=1,
    )
    cp_ops = lower_cp_collectives(cp_plan, op_id="l0.cp", stage=0, layer=0, requests=("r0",))
    assert len(cp_ops) == 1
    expected_bytes = 2 * (16 * 4 * 128 * 2) * 3  # local_bytes * (ranks - 1) = 98_304 (NOT 196_608!)
    assert int(cp_ops[0].link_bytes) == expected_bytes
    regions = build_semantic_regions(
        cp_ops,
        parallel=ParallelSpec(dp=1, tp=1, ep=1, pp=1, pcp=4),
        quant_plan=_empty_quant_plan(),
    )
    reshards = [a for reg in regions for a in reg.irreducible_reshards]
    assert len(reshards) == 1
    assert reshards[0].kind == "allgather"
    assert reshards[0].axis == "pcp"
    assert reshards[0].directional_bytes_per_rank == expected_bytes

    # Also verify cp_decode_suffix output_lse_exchange & output_lse_pcp_gather match exact link_bytes.
    hist_plan = ContextParallelPlan(
        stack_revision=VLLM_REVISION,
        caller_site=HISTORY_DECODE_SITE,
        phase="decode",
        case=HISTORY_ATTENTION,
        tensors=(("query", (4, 8, 128), 2),),
        pcp_size=2,
        dcp_size=4,
        distinct_head_ranks=2,
    )
    contract = SimpleNamespace(
        cp_plan=(hist_plan,),
        query_tokens=4,
        num_heads=16,
        head_dim=128,
        v_head_dim=128,
    )
    base_op = _dummy_work_op("l0.attn")
    suffix_ops = cp_decode_suffix(base_op, contract)
    coll_ops = [op for op in suffix_ops if op.family in {"alltoall", "allgather"}]
    assert len(coll_ops) == 2
    suffix_regions = build_semantic_regions(
        tuple(coll_ops),
        parallel=ParallelSpec(dp=1, tp=2, ep=1, pp=1, pcp=2, cp=4),
        quant_plan=_empty_quant_plan(),
    )
    by_op_id = {a.op_id: a for reg in suffix_regions for a in reg.irreducible_reshards}
    for op in coll_ops:
        assert by_op_id[op.op_id].directional_bytes_per_rank == int(op.link_bytes)


def test_sp_and_local_tp_reduce_scatter_no_one_over_tp_undercount() -> None:
    """Defect 4: SP and LocalTP reduce_scatter with local_shape=(local_rows, width) bill global 3,072 B on TP4."""
    tp = 4
    plan = sequence_parallel.SequenceParallelPlan(
        implementation=sequence_parallel.IMPLEMENTATION,
        tokens_global=8,
        tokens_local=2,
        cohort_tokens=8,
        source_partitions=1,
        tp=tp,
        ep=1,
        dp=1,
        phases=("prefill",),
        source=(),
        assumptions=(),
        padding="right_to_tp",
        input_rows=8,
        sp_scope="stage_entry_all_layers",
    )
    sp_rs = sequence_parallel.reduce_scatter(
        plan=plan, op_id="l0.sp_rs", deps=("l0.proj",), stage=0, layer=0,
        requests=("r0",), phase="prefill", width=256, dtype="bf16",
    )
    assert sp_rs.local_shape == (2, 256)
    assert int(sp_rs.link_bytes) == 3_072

    ltp_rs = local_tp._collective(
        _dummy_work_op("l0.down"),
        suffix="reduce_scatter",
        family="reduce_scatter",
        recipe="ring_reduce_scatter",
        payload=local_tp._local_tp_reshard_bytes(
            "reduce_scatter", local_rows=2, cols=256, width=tp, dtype="bf16",
        ),
        shape=(2, 256),
        role="dense_mlp_down",
        group=(0, 1, 2, 3),
        width=tp,
        deps=("l0.down_gemm",),
        scope="target",
        dtype="bf16",
        public_id="l0.ltp_rs",
    )
    assert ltp_rs.local_shape == (2, 256)
    assert int(ltp_rs.link_bytes) == 3_072

    regions = build_semantic_regions(
        (sp_rs, ltp_rs),
        parallel=ParallelSpec(dp=1, tp=tp, ep=1, pp=1),
        quant_plan=_empty_quant_plan(),
    )
    by_op_id = {a.op_id: a for reg in regions for a in reg.irreducible_reshards}
    assert by_op_id["l0.sp_rs"].directional_bytes_per_rank == 3_072
    assert by_op_id["l0.ltp_rs"].directional_bytes_per_rank == 3_072


def test_repeated_equal_value_collectives_in_moe_block_both_preserved() -> None:
    """Defect 5: dispatch + combine with identical bytes in one moe_block must NOT drop the second occurrence."""
    router = OpSpec(
        op_id="l0.router", family="router", phase="decode", stage=0, layer=0,
        requests=("r0",), semantic_shape=(64, 8), local_shape=(64, 8),
        padded_shape=(64, 8), launch_shape=(64, 8), vector_ops=1e4,
        metadata=(("structure_block", "ffn"),),
    )
    dispatch_op = replace(
        comm_op(
            op_id="l0.moe_payload_dispatch", deps=(router.op_id,), stage=0, layer=0,
            requests=("r0",), family="alltoall", phase="decode", recipe="expert_quantized_dispatch",
            link_bytes=262_144.0, shape=(64, 4096),
            metadata=(
                ("structure_block", "ffn"),
                ("group_axis", "ep"),
                ("comm_group_size", 2),
                ("payload_dtype", "bf16"),
                ("semantic_effects", ("moe_dispatch",)),
            ),
        ),
        dtype="bf16",
    )
    gmm = OpSpec(
        op_id="l0.gmm", family="grouped_gemm", phase="decode", stage=0, layer=0,
        deps=(dispatch_op.op_id,), requests=("r0",),
        semantic_shape=(64, 4096, 4096), local_shape=(64, 4096, 4096),
        padded_shape=(64, 4096, 4096), launch_shape=(64, 4096, 4096),
        flops=1e9, dtype="bf16",
        metadata=(("structure_block", "ffn"), ("expert_slot_weight_kind", "gate_up")),
    )
    combine_op = replace(
        comm_op(
            op_id="l0.expert_combine", deps=(gmm.op_id,), stage=0, layer=0,
            requests=("r0",), family="alltoall", phase="decode", recipe="expert_combine",
            link_bytes=262_144.0, shape=(64, 4096),
            metadata=(
                ("structure_block", "ffn"),
                ("group_axis", "ep"),
                ("comm_group_size", 2),
                ("payload_dtype", "bf16"),
                ("semantic_effects", ("moe_reverse_transport",)),
            ),
        ),
        dtype="bf16",
    )
    regions = build_semantic_regions(
        (router, dispatch_op, gmm, combine_op),
        parallel=ParallelSpec(dp=2, tp=1, ep=2, pp=1),
        quant_plan=_empty_quant_plan(),
    )
    moe_regs = [r for r in regions if r.kind == "moe_block"]
    assert len(moe_regs) == 1
    reshards = moe_regs[0].irreducible_reshards
    assert len(reshards) == 2
    assert [a.op_id for a in reshards] == ["l0.moe_payload_dispatch", "l0.expert_combine"]
    assert sum(a.directional_bytes_per_rank for a in reshards) == 524_288


def test_local_tp_uneven_slice_uses_derive_reshard_with_zero_raw_byte_fallback() -> None:
    """Defect 6b: uneven column restore slices (non-divisible full_n & packed slices) route through derive_reshard."""
    # width=4, full_n=10, local_n=3 -> remote_n=7 (not divisible by width-1=3, and 10 % 3 != 0).
    action = local_tp._column_restore_reshard_action(
        {}, pad_tok=16, width=4, local_n=3, full_n=10, quant=None, dtype="bf16", is_logits=False,
    )
    assert isinstance(action, ReshardAction)
    assert action.kind == "alltoall"
    assert action.axis == "local_tp"
    assert action.group_width == 4
    assert action.directional_bytes_per_rank == 16 * 7 * 2
    assert action.irreducible is True
    assert local_tp._column_restore_reshard_bytes(
        {}, pad_tok=16, width=4, local_n=3, full_n=10, quant=None, dtype="bf16", is_logits=False,
    ) == float(16 * 7 * 2)

    # Packed slices mixing replicated (rem=0) and non-divisible sharded (size=10, local=3, rem=7) slices.
    packed_meta = {
        "packed_projection_slices": (
            {"shape": (16, 4), "replicated": True},
            {"shape": (16, 10), "replicated": False},
        ),
    }
    packed_action = local_tp._column_restore_reshard_action(
        packed_meta, pad_tok=16, width=4, local_n=7, full_n=14, quant=None, dtype="bf16", is_logits=False,
    )
    assert packed_action.directional_bytes_per_rank == 16 * 7 * 2
    assert local_tp._column_restore_reshard_bytes(
        packed_meta, pad_tok=16, width=4, local_n=7, full_n=14, quant=None, dtype="bf16", is_logits=False,
    ) == float(16 * 7 * 2)


def test_spine_exact_set_region_reattachment_includes_newly_inserted_residual_op() -> None:
    """Defect 6a: spine & _reattach_semantic_regions check exact op-set equality and attach newly inserted ops."""
    op_proj = OpSpec(
        op_id="l0.proj", family="o_projection", phase="decode", stage=0, layer=0,
        requests=("r0",), semantic_shape=(1, 4096, 4096), local_shape=(1, 4096, 4096),
        padded_shape=(1, 4096, 4096), launch_shape=(1, 4096, 4096), flops=1e8, dtype="bf16",
        metadata=(("structure_block", "attention"),),
    )
    op_norm = OpSpec(
        op_id="l0.post_norm", family="rmsnorm", phase="decode", stage=0, layer=0,
        deps=(op_proj.op_id,), requests=("r0",),
        semantic_shape=(1, 4096), local_shape=(1, 4096),
        padded_shape=(1, 4096), launch_shape=(1, 4096), vector_ops=1e5, dtype="bf16",
        metadata=(("structure_block", "ffn"),),
    )
    parallel = ParallelSpec(dp=1, tp=1, ep=1, pp=1)
    pre_regions = build_semantic_regions((op_proj, op_norm), parallel=parallel, quant_plan=_empty_quant_plan())
    assert {oid for r in pre_regions for oid in r.op_ids} == {"l0.proj", "l0.post_norm"}

    # Lowering inserts a new residual op between l0.proj and l0.post_norm (pre_regions is a strict subset!).
    op_residual = OpSpec(
        op_id="l0.attn_residual_add", family="elementwise", phase="decode", stage=0, layer=0,
        deps=(op_proj.op_id,), requests=("r0",),
        semantic_shape=(1, 4096), local_shape=(1, 4096),
        padded_shape=(1, 4096), launch_shape=(1, 4096), vector_ops=4096.0, dtype="bf16",
        metadata=(("structure_block", "attention"), ("structure_role", "residual")),
    )
    op_norm_rewired = replace(op_norm, deps=(op_residual.op_id,))
    final_ops = (op_proj, op_residual, op_norm_rewired)

    # 1. Direct _reattach_semantic_regions check.
    reattached = _reattach_semantic_regions(pre_regions, final_ops, parallel=parallel)
    covered = [oid for r in reattached for oid in r.op_ids]
    assert set(covered) == {"l0.proj", "l0.attn_residual_add", "l0.post_norm"}
    assert len(covered) == len(final_ops)
    # Must remain strictly acyclic.
    graph = SemanticRegionGraph(graph_id="rc2-reattach", scope="target", regions=reattached)
    assert len(graph.regions) == len(reattached)

    # 2. Spine _extract_prepared_semantic_regions check (exact equality, not subset!).
    prog = SimpleNamespace(semantic_regions=pre_regions)
    tg = SimpleNamespace(program=lambda replica: prog)
    rewritten = SimpleNamespace(
        executable=(SimpleNamespace(replica=0, ops=final_ops),),
        target_graphs=tg,
    )
    eff_case = SimpleNamespace(runtime=SimpleNamespace(parallel=parallel))
    extracted = _extract_prepared_semantic_regions(
        rewritten,
        effective_case=eff_case,
        runtime_quant_plan=None,
        stack_id="vllm-ascend",
    )
    ext_covered = [oid for r in extracted for oid in r.op_ids]
    assert set(ext_covered) == {"l0.proj", "l0.attn_residual_add", "l0.post_norm"}
    assert len(ext_covered) == len(final_ops)
    SemanticRegionGraph(graph_id="rc2-spine-extract", scope="target", regions=extracted)


def test_axis_bound_transpose_rectangles_and_local_copy_conservation() -> None:
    """Bound tensor axes derive exact transpose rectangles, single-packed packets, and separate local copies."""
    case_2d = parse_case(api.compose_case(
        "qwen3-32b", "Ascend910_9362",
        options={"layers": 1, "tp": 2, "dp": 1, "ep": 1, "pp": 1, "num_devices": 2},
    ))
    topo = Topology(case_2d.machine, case_2d.runtime.parallel)
    group = (0, 1)

    def _placement(axis: str, shape: tuple[int, ...] = (3, 4), *, dim: int | None = None) -> TensorShardingSpec:
        return TensorShardingSpec("activation", shape, (AxisPartition(axis, "tp", 2, dim=dim),), group)

    # 3x4 BF16 dim0->dim1: row ownership (2,1), col ownership (2,2) -> remote edges 8 B and 4 B (NOT 6/6 B).
    action = derive_reshard(_placement("dim0"), _placement("dim1"), elem_bytes=2)
    assert action.irreducible is False
    assert action.kind == "alltoallv"
    assert action.directed_peer_bytes == ((0, 1, 8), (1, 0, 4))
    assert action.local_copy_bytes == (8, 4)
    assert action.peer_matrix_bytes == ((0, 8), (4, 0))
    assert action.total_directed_bytes + action.total_local_copy_bytes == 3 * 4 * 2
    lowered = lower_reshard_action(action, group, topo, dtype="bf16")
    edges = {(t.source, t.destination): t.payload_bytes for ph in lowered.phases for t in ph.transfers}
    assert edges == {(0, 1): 8, (1, 0): 4}

    # Reversed dim1->dim0 transpose swaps off-diagonal remote rectangles while keeping diagonal copies (8, 4).
    rev = derive_reshard(_placement("dim1"), _placement("dim0"), elem_bytes=2)
    assert rev.irreducible is False
    assert rev.directed_peer_bytes == ((0, 1, 4), (1, 0, 8))
    assert rev.local_copy_bytes == (8, 4)

    # Sub-byte FP4 single-packet packing on 3x5 dim0->dim1: rects (6,4;3,2) elems -> (3,2;2,1) B.
    fp4 = derive_reshard(
        _placement("rows", (3, 5), dim=0),
        _placement("cols", (3, 5), dim=1),
        elem_bytes=0.5,
    )
    assert fp4.irreducible is False
    assert fp4.directed_peer_bytes == ((0, 1, 2), (1, 0, 2))
    assert fp4.local_copy_bytes == (3, 1)

    # Evenly divisible 4x4 BF16 transpose remains irreducible alltoall with explicit diagonal local copies.
    even = derive_reshard(_placement("dim0", (4, 4)), _placement("dim1", (4, 4)), elem_bytes=2)
    assert even.irreducible is True
    assert even.kind == "alltoall"
    assert even.directional_bytes_per_rank == 8
    assert even.local_copy_bytes == (8, 8)

    # Identical bound coordinates with different symbolic names require zero resharding.
    ident = derive_reshard(
        _placement("tokens", (3, 4), dim=0),
        _placement("seq", (3, 4), dim=0),
        elem_bytes=2,
    )
    assert ident.kind == "none" and ident.directional_bytes_per_rank == 0

    with pytest.raises(ModelingError, match="tensor_sharding_dim_out_of_bounds"):
        TensorShardingSpec("activation", (3, 4), (AxisPartition("bad", "tp", 2, dim=2),), group)


def test_axis_bound_collective_shards_avoid_flat_divisibility_distortion() -> None:
    """AllGather and ReduceScatter shard along their bound dimension rather than flattening."""
    group = (0, 1)
    rep = TensorShardingSpec("activation", (3, 4), (), group)
    sh_row = TensorShardingSpec("activation", (3, 4), (AxisPartition("rows", "tp", 2, dim=0),), group)
    sh_col = TensorShardingSpec("activation", (3, 4), (AxisPartition("cols", "tp", 2, dim=-1),), group)
    assert sh_col.partitions[0].dim == 1

    ag_row = derive_reshard(sh_row, rep, elem_bytes=2)
    assert ag_row.irreducible is False
    assert ag_row.partition_shards == (16, 8)

    ag_col = derive_reshard(sh_col, rep, elem_bytes=2)
    assert ag_col.irreducible is True
    assert ag_col.partition_shards == (12, 12)

    partial = TensorShardingSpec("activation", (3, 4), (AxisPartition("k", "tp", 2, is_partial_sum=True),), group)
    rs_row = derive_reshard(partial, sh_row, elem_bytes=2)
    assert rs_row.kind == "reduce_scatter"
    assert rs_row.irreducible is False
    assert rs_row.partition_shards == (16, 8)


def test_dcp_subaxis_projection_matches_physical_groups_and_lower_bound() -> None:
    """DCP sub-axes (dcp_tp/dcp_pcp/dcp_dp/dcp_a2a) project onto exact subgroup ranks and satisfy pred >= l*."""
    # 1. Compound 3-axis PCP=2 x TP=4 x DP=2 x DCP=8 topology: every sub-axis matches Topology.groups identically.
    compound = parse_case(api.compose_case(
        "deepseek-v3", "Ascend910_9362",
        options={
            "layers": 2, "tp": 4, "pcp": 2, "dp": 2, "dcp": 8, "num_devices": 16,
            "graph_capture_mode": "none", "prompt_tokens": 1024, "output_tokens": 16,
            "concurrency": 16, "max_num_seqs": 16,
        },
    ))
    c_topo = Topology(compound.machine, compound.runtime.parallel)
    base_factors = (("dcp_tp_gather", 2), ("dcp_pcp_factor", 2), ("dcp_dp_width", 2))
    for sub_axis, fam, grp_sz, shape, extra in (
        ("dcp_tp", "allgather", 2, (1, 8, 512), (("gathered_heads", 8),)),
        ("dcp_pcp", "allgather", 2, (2, 4, 1, 4, 512), ()),
        ("dcp_dp", "allgather", 2, (2, 8, 512), ()),
        ("dcp_a2a", "alltoall", 4, (1, 4, 512), (("source", "sfa_dcp_exchange"), ("lse_wire_bytes", 4))),
    ):
        op = comm_op(
            op_id=f"s0.l0.{sub_axis}", deps=(), stage=0, layer=0, requests=("r0",),
            family=fam, phase="decode",
            recipe="dcp_output_alltoall" if sub_axis == "dcp_a2a" else sub_axis,
            link_bytes=4096.0, shape=shape,
            metadata=(("group_axis", sub_axis), ("comm_axis", "dcp"), ("comm_group_size", grp_sz), *base_factors, *extra),
        )
        obl = project_directed_transport_obligations((op,), topology=c_topo, replica=0, source_rank=0)
        assert obl[op.op_id]["reshard"].axis == "dcp"
        actual_groups = {g.ranks for g in obl[op.op_id]["plan"].groups}
        expected_groups = {tuple(int(r) for r in g) for g in c_topo.groups(sub_axis, 0, 0, metadata=dict(op.metadata))}
        assert actual_groups == expected_groups

    # 2. Dual-die 8-rank TP=8 DCP=2 decode: dcp_query_allgather & dcp_output_alltoall bind 2-rank intra-package groups
    #    and satisfy pred_us >= l_star_us > 0 (closing the 20.85 us < 34.27 us inversion caused by TP=8 fallback).
    raw = api.compose_case(
        "gemma-4-31b", "Ascend910_9362",
        options={
            "layers": 6, "tp": 8, "dcp": 2, "dp": 1, "pp": 1, "ep": 1, "num_devices": 8,
            "graph_capture_mode": "none", "prompt_tokens": 8192, "output_tokens": 16,
            "concurrency": 256, "max_num_seqs": 256,
        },
    )
    case = parse_case(raw)
    step = api.evaluate_step(case, StepRequest(phase="decode", tokens=1, context=8192, sequences=256, scope="model"))
    by_op = {r.occurrence.op_id: r for r in step.operators}
    for op_id, expected_link in (
        ("s0.l5.dcp_query_allgather", 1_048_576),
        ("s0.l5.dcp_output_alltoall", 1_052_672),
    ):
        row = by_op[op_id]
        assert row.reshard_action is not None
        assert row.reshard_action.axis == "dcp"
        assert row.reshard_action.directional_bytes_per_rank == expected_link
        assert row.transport_obligations is not None
        assert row.transport_obligations["group_axis"] == "dcp"
        assert row.transport_obligations["group_size"] == 2
        pred_ms = float(row.end_ms - row.start_ms)
        bound_ms = float(occurrence_transport_bound_ms(row.transport_obligations)[0])
        assert bound_ms > 0.0 and pred_ms >= bound_ms, (
            f"{op_id}: pred={pred_ms * 1000.0:.4f} us < l*={bound_ms * 1000.0:.4f} us"
        )


def test_physical_owner_permutation_reshard_and_transpose_intervals() -> None:
    """Physical rank permutations derive exact directed peer transfers and physical-owner local copies."""
    # Exact 1D physical owner swap: (0, 1) -> (1, 0) on (2,) BF16 must exchange 2 B each way (4 B total).
    a = TensorShardingSpec("activation", (2,), (AxisPartition("dim0", "tp", 2),), (0, 1))
    perm = derive_reshard(a, replace(a, group_ranks=(1, 0)), elem_bytes=2)
    assert perm.kind == "alltoallv"
    assert perm.axis == "tp"
    assert perm.group_ranks == (0, 1)
    assert perm.directed_peer_bytes == ((0, 1, 2), (1, 0, 2))
    assert {(s, d): b for s, d, b in perm.directed_peer_bytes} == {(0, 1): 2, (1, 0): 2}
    assert perm.total_directed_bytes == 4
    assert perm.total_local_copy_bytes == 0
    assert perm.local_copy_bytes == (0, 0)
    assert perm.peer_matrix_bytes == ((0, 2), (2, 0))
    assert perm.directional_bytes_per_rank == 2

    # Same partition AND same physical rank order stays a zero-byte no-op.
    ident = derive_reshard(a, replace(a, group_ranks=(0, 1)), elem_bytes=2)
    assert ident.kind == "none"
    assert ident.directed_peer_bytes == ()
    assert ident.total_directed_bytes == 0

    # Partial 3-rank permutation (0, 1, 2) -> (0, 2, 1): rank 0 keeps local copy; ranks 1 <-> 2 exchange.
    a3 = TensorShardingSpec("activation", (3,), (AxisPartition("dim0", "tp", 3),), (0, 1, 2))
    perm3 = derive_reshard(a3, replace(a3, group_ranks=(0, 2, 1)), elem_bytes=2)
    assert perm3.kind == "alltoallv"
    assert perm3.directed_peer_bytes == ((1, 2, 2), (2, 1, 2))
    assert perm3.local_copy_bytes == (2, 0, 0)
    assert perm3.total_directed_bytes + perm3.total_local_copy_bytes == 3 * 2

    # 3x5 BF16 dim0 -> dim1 transpose with permuted dst owners checks physical owner equality, not ordinal diagonal.
    src_3x5 = TensorShardingSpec("activation", (3, 5), (AxisPartition("dim0", "tp", 2),), (0, 1))
    dst_3x5_id = TensorShardingSpec("activation", (3, 5), (AxisPartition("dim1", "tp", 2),), (0, 1))
    dst_3x5_swap = replace(dst_3x5_id, group_ranks=(1, 0))
    tr_id = derive_reshard(src_3x5, dst_3x5_id, elem_bytes=2)
    assert tr_id.directed_peer_bytes == ((0, 1, 8), (1, 0, 6))
    assert tr_id.local_copy_bytes == (12, 4)
    assert tr_id.total_directed_bytes + tr_id.total_local_copy_bytes == 3 * 5 * 2
    tr_swap = derive_reshard(src_3x5, dst_3x5_swap, elem_bytes=2)
    assert tr_swap.directed_peer_bytes == ((0, 1, 12), (1, 0, 4))
    assert tr_swap.local_copy_bytes == (8, 6)
    assert tr_swap.total_directed_bytes + tr_swap.total_local_copy_bytes == 3 * 5 * 2

    # Disjoint physical rank groups (0, 1) -> (2, 3) emit directed edges across the union group with zero local copy.
    disjoint = derive_reshard(a, replace(a, group_ranks=(2, 3)), elem_bytes=2)
    assert disjoint.kind == "alltoallv"
    assert disjoint.group_ranks == (0, 1, 2, 3)
    assert disjoint.directed_peer_bytes == ((0, 2, 2), (1, 3, 2))
    assert disjoint.local_copy_bytes == (0, 0, 0, 0)
    assert disjoint.total_directed_bytes == 4

    # Same-partition EP owner permutation also emits exact directed edges rather than uniform (W-1)/W.
    ep_spec = TensorShardingSpec("activation", (2,), (AxisPartition("dim0", "ep", 2),), (0, 1))
    ep_perm = derive_reshard(ep_spec, replace(ep_spec, group_ranks=(1, 0)), elem_bytes=2)
    assert ep_perm.kind == "alltoallv"
    assert ep_perm.axis == "ep"
    assert ep_perm.directed_peer_bytes == ((0, 1, 2), (1, 0, 2))
    assert ep_perm.total_directed_bytes == 4

    with pytest.raises(ModelingError, match="reshard_group_ranks_width_mismatch"):
        derive_reshard(a, replace(a, group_ranks=(1, 0, 2)), elem_bytes=2)
