# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 locks for M1a BlockSparse selection traffic, sector union, and min-union certs."""
from __future__ import annotations

from dataclasses import replace

import pytest

pytestmark = pytest.mark.tier0

from mindie_agent.sim.prediction.memory_traffic import (
    AttentionAccessSpec,
    AttentionSchedule,
    plan_attention_traffic,
    union_selected_sector_bytes,
)
from mindie_agent.sim.prediction.operators.attention.attention import AttentionPolicy, gqa
from mindie_agent.sim.prediction.operators.attention.common import (
    AttentionContract,
    GBSA_ABI,
    selection_access_spec,
)
from mindie_agent.sim.catalog.quant import quant_preset
from mindie_agent.sim.prediction.runtime.memory_physics import AddressRun, AddressRunPlan
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
from mindie_agent.sim.schema.workload import RequestView


def _hierarchy(l2_bytes: int = 192 * 1024 * 1024) -> MemoryHierarchySpec:
    return MemoryHierarchySpec(l2_bytes, 0.75, 128, True, {})


def _sparse_model(
    *,
    num_heads: int = 16,
    num_kv_heads: int = 1,
    head_dim: int = 192,
    index_topk: int = 2048,
    candidate_block_size: int = 64,
    candidate_topk_blocks: int = 32,
    index_kpool: int = 1,
    index_kpool_compress: bool = False,
    index_kpool_always_select_tail: bool = False,
    noncausal: bool = False,
) -> tuple[ModelSpec, LayerPlan]:
    plan = LayerPlan(
        index=0,
        attention="gqa",
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        indexer=True,
        owns_index_k=True,
        owns_topk=True,
        index_heads=1,
        index_dim=64,
        index_topk=index_topk,
        candidate_block_size=candidate_block_size,
        candidate_topk_blocks=candidate_topk_blocks,
        index_kpool=index_kpool,
        index_kpool_compress=index_kpool_compress,
        index_kpool_always_select_tail=index_kpool_always_select_tail,
        noncausal_attention=noncausal,
    )
    model = ModelSpec(
        name="synthetic_sparse_gqa",
        layers=1,
        hidden_size=num_heads * head_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=num_heads * head_dim,
        vocab_size=32000,
        activation_dtype="bf16",
        compute_dtype="bf16",
        kv_dtype="bf16",
        quant=replace(quant_preset("bf16"), kv_dtype="bf16"),
        layer_plans=(plan,),
    )
    return model, plan


def test_selection_lists_identical_vs_distinct_gbsa_contract():
    """CX lock: (a,a) yields (128,64) rows while (a,b) yields (128,128) rows."""
    row_bytes = (64 + 64) * 2
    a = tuple(i * row_bytes for i in range(64))
    b = tuple((64 + i) * row_bytes for i in range(64))
    hier = _hierarchy()
    sched = AttentionSchedule(query_tile=128)

    same = AttentionContract(
        2, 1, 1, 64, 64, abi=GBSA_ABI, phase="prefill",
        selection_lists=(a, a), kv_tensor_id="kv",
    )
    diff = AttentionContract(
        2, 1, 1, 64, 64, abi=GBSA_ABI, phase="prefill",
        selection_lists=(a, b), kv_tensor_id="kv",
    )
    p_same = plan_attention_traffic(selection_access_spec(same, rank=0, lifetime="step"), hier, sched)
    p_diff = plan_attention_traffic(selection_access_spec(diff, rank=0, lifetime="step"), hier, sched)

    assert (p_same.logical_read_bytes, p_same.hbm_read_bytes) == (128 * row_bytes, 64 * row_bytes)
    assert (p_diff.logical_read_bytes, p_diff.hbm_read_bytes) == (128 * row_bytes, 128 * row_bytes)
    assert p_same.cert_hbm_read_bytes == 64 * row_bytes
    assert p_diff.cert_hbm_read_bytes == 128 * row_bytes
    assert p_same.l2_hit_bytes == 64 * row_bytes
    assert p_same.residency_basis == "selector_sector_union_resident"


def test_sector_union_respects_alloc_ver_rank_lifetime_and_alignment():
    """Sectors union ONLY when (alloc, ver, rank, lifetime) match and alloc is named."""
    row_bytes = 64
    a = (0, 64)
    hier = _hierarchy()
    sched = AttentionSchedule()
    base = dict(
        q_lengths=(2,), context_lengths=(128,), row_bytes=row_bytes,
        phase="prefill", topk=2, selection_lists=(a, a),
    )

    same_id = plan_attention_traffic(
        AttentionAccessSpec(**base, selection_identities=(("kv", 1, 0, "s0"), ("kv", 1, 0, "s0"))),
        hier, sched,
    )
    diff_alloc = plan_attention_traffic(
        AttentionAccessSpec(**base, selection_identities=(("kv0", 1, 0, "s0"), ("kv1", 1, 0, "s0"))),
        hier, sched,
    )
    diff_ver = plan_attention_traffic(
        AttentionAccessSpec(**base, selection_identities=(("kv", 0, 0, "s0"), ("kv", 1, 0, "s0"))),
        hier, sched,
    )
    diff_rank = plan_attention_traffic(
        AttentionAccessSpec(**base, selection_identities=(("kv", 1, 0, "s0"), ("kv", 1, 1, "s0"))),
        hier, sched,
    )
    diff_life = plan_attention_traffic(
        AttentionAccessSpec(**base, selection_identities=(("kv", 1, 0, "t0"), ("kv", 1, 0, "t1"))),
        hier, sched,
    )
    unnamed = plan_attention_traffic(
        AttentionAccessSpec(**base, alloc_id=""),
        hier, sched,
    )

    assert same_id.hbm_read_bytes == 128.0
    for other in (diff_alloc, diff_ver, diff_rank, diff_life, unnamed):
        assert other.hbm_read_bytes == 256.0
    assert unnamed.residency_basis == "unproven_selector_backing_per_query_gather"
    assert unnamed.cert_hbm_read_bytes == 128.0

    # Sub-sector alignment: two 16B rows inside the same 32B sector union to 32B.
    r0 = AddressRunPlan((AddressRun(0, 1, 16, 16),), sector_bytes=32)
    r1 = AddressRunPlan((AddressRun(16, 1, 16, 16),), sector_bytes=32)
    r2 = AddressRunPlan((AddressRun(32, 1, 16, 16),), sector_bytes=32)
    assert union_selected_sector_bytes([(("kv", 0, 0, "s"), r0), (("kv", 0, 0, "s"), r1)], sector_bytes=32) == 32
    assert union_selected_sector_bytes([(("kv", 0, 0, "s"), r0), (("kv", 0, 0, "s"), r2)], sector_bytes=32) == 64
    assert union_selected_sector_bytes([(("kv", 0, 0, "s"), r0), (("kv", 1, 0, "s"), r1)], sector_bytes=32) == 64


def test_block_table_sector_union_deduplicates_shared_physical_blocks():
    """Shared physical block IDs under identical identity union once; distinct blocks do not."""
    hier = _hierarchy()
    sched = AttentionSchedule(query_tile=16)
    shared = plan_attention_traffic(
        AttentionAccessSpec(
            q_lengths=(16, 16), context_lengths=(16, 16), row_bytes=256,
            phase="prefill", block_size=16, block_table=((0, 1), (0, 2)),
            alloc_id="paged_kv", tensor_version=2, rank=0, lifetime="step",
        ),
        hier, sched,
    )
    disjoint = plan_attention_traffic(
        AttentionAccessSpec(
            q_lengths=(16, 16), context_lengths=(16, 16), row_bytes=256,
            phase="prefill", block_size=16, block_table=((0, 1), (2, 3)),
            alloc_id="paged_kv", tensor_version=2, rank=0, lifetime="step",
        ),
        hier, sched,
    )
    assert shared.hbm_read_bytes == 48 * 256
    assert disjoint.hbm_read_bytes == 64 * 256
    assert shared.logical_read_bytes == 64 * 256


def test_scalar_selected_rows_known_cannot_collapse_hbm_and_cert_uses_min_union():
    """Scalar selected_rows_known=True without real selector keeps unknown gather; cert is min-union."""
    hier = _hierarchy()
    sched = AttentionSchedule(query_tile=128)
    plan = plan_attention_traffic(
        AttentionAccessSpec(
            q_lengths=(896,), context_lengths=(7296,), row_bytes=512,
            unique_rows=8192, refill_rows=14336, selected_rows=14336,
            unique_rows_known=True, refill_rows_known=True,
            selected_rows_known=True, phase="prefill", topk=2048,
        ),
        hier, sched,
    )
    assert plan.residency_basis == "unknown_dynamic_topk_per_query_gather"
    assert plan.hbm_read_bytes == 14336 * 512
    assert plan.private_refill_bytes == 14336 * 512
    assert plan.cert_hbm_read_bytes == 2048 * 512


def test_block_table_topk_selection_preserves_min_sector_cert_vs_scheduled_gather():
    """Unknown TopK over a block_table never enumerates the full horizon as selected."""
    hier = MemoryHierarchySpec(1 << 20, 1.0, 128, True, {})
    sched = AttentionSchedule(query_tile=16, resident=False)

    # Single-row TopK=1 with and without explicit selection_lists yields 128 B, never 4,096 B.
    for kw in ({}, {"selection_lists": ((31 * 128,),)}):
        spec = AttentionAccessSpec(
            (1,), (31,), row_bytes=128, alloc_id="kv", phase="decode",
            block_size=16, topk=1, block_table=((0, 1),), **kw,
        )
        plan = plan_attention_traffic(spec, hier, sched)
        assert (plan.hbm_read_bytes, plan.cert_hbm_read_bytes) == (128.0, 128.0)

    # Multi-query unknown TopK separates scheduled gather from provable minimum sector union.
    multi_q = plan_attention_traffic(
        AttentionAccessSpec(
            (32,), (32,), row_bytes=128, alloc_id="kv", phase="prefill",
            block_size=16, topk=4, block_table=((0, 1, 2, 3),),
        ),
        hier, sched,
    )
    assert multi_q.residency_basis == "unknown_dynamic_topk_per_query_gather"
    assert multi_q.hbm_read_bytes == 32 * 4 * 128.0
    assert multi_q.cert_hbm_read_bytes == 4 * 128.0

    # Cross-sequence block sharing vs disjointness under proven vs unproven backing.
    shared_k1 = plan_attention_traffic(
        AttentionAccessSpec(
            (1, 1), (31, 31), row_bytes=128, alloc_id="kv", phase="decode",
            block_size=16, topk=1, block_table=((0, 1), (0, 2)),
        ),
        hier, sched,
    )
    shared_k20 = plan_attention_traffic(
        AttentionAccessSpec(
            (1, 1), (31, 31), row_bytes=128, alloc_id="kv", phase="decode",
            block_size=16, topk=20, block_table=((0, 1), (0, 2)),
        ),
        hier, sched,
    )
    disjoint_k1 = plan_attention_traffic(
        AttentionAccessSpec(
            (1, 1), (31, 31), row_bytes=128, alloc_id="kv", phase="decode",
            block_size=16, topk=1, block_table=((0, 1), (2, 3)),
        ),
        hier, sched,
    )
    unproven_k1 = plan_attention_traffic(
        AttentionAccessSpec(
            (1, 1), (31, 31), row_bytes=128, alloc_id="", phase="decode",
            block_size=16, topk=1, block_table=((0, 1), (2, 3)),
        ),
        hier, sched,
    )
    assert (shared_k1.hbm_read_bytes, shared_k1.cert_hbm_read_bytes) == (256.0, 128.0)
    assert (shared_k20.hbm_read_bytes, shared_k20.cert_hbm_read_bytes) == (40 * 128.0, 24 * 128.0)
    assert (disjoint_k1.hbm_read_bytes, disjoint_k1.cert_hbm_read_bytes) == (256.0, 256.0)
    assert (unproven_k1.hbm_read_bytes, unproven_k1.cert_hbm_read_bytes) == (256.0, 128.0)


def test_block_table_nonresident_multi_tile_sums_visits_and_applies_causal_window_first():
    """Nonresident query-tile visits sum HBM passes while cert keeps compulsory physical union."""
    hier = MemoryHierarchySpec(1 << 20, 1.0, 128, True, {})
    nonres = AttentionSchedule(query_tile=16, resident=False)
    res = AttentionSchedule(query_tile=16, resident=True)

    noncausal_spec = AttentionAccessSpec(
        (32,), (0,), row_bytes=128, alloc_id="kv", phase="prefill",
        block_size=16, block_table=((0, 1),), noncausal=True,
    )
    p_nonres = plan_attention_traffic(noncausal_spec, hier, nonres)
    assert (p_nonres.private_refill_bytes, p_nonres.hbm_read_bytes, p_nonres.cert_hbm_read_bytes) == (
        8192.0, 8192.0, 4096.0,
    )
    assert p_nonres.l2_hit_bytes == 0.0

    p_res = plan_attention_traffic(noncausal_spec, hier, res)
    assert (p_res.private_refill_bytes, p_res.hbm_read_bytes, p_res.cert_hbm_read_bytes) == (
        8192.0, 4096.0, 4096.0,
    )
    assert p_res.l2_hit_bytes == 4096.0

    # Causal prefill maps [0, 16) on tile 0 and [0, 32) on tile 1 before page lookup.
    causal_p = plan_attention_traffic(
        AttentionAccessSpec(
            (32,), (0,), row_bytes=128, alloc_id="kv", phase="prefill",
            block_size=16, block_table=((0, 1),), noncausal=False,
        ),
        hier, nonres,
    )
    assert (causal_p.private_refill_bytes, causal_p.hbm_read_bytes, causal_p.cert_hbm_read_bytes) == (
        6144.0, 6144.0, 4096.0,
    )

    # Sliding window clips each query tile before mapping through block_table.
    win_p = plan_attention_traffic(
        AttentionAccessSpec(
            (32,), (32,), row_bytes=128, alloc_id="kv", phase="prefill",
            block_size=16, window=16, block_table=((0, 1, 2, 3),), noncausal=False,
        ),
        hier, nonres,
    )
    assert (win_p.hbm_read_bytes, win_p.cert_hbm_read_bytes) == (62 * 128.0, 47 * 128.0)


def test_block_msa_prefill_tile_sweeps_and_realized_vs_cert_hbm_separation():
    """Sparse GQA bills realized gather HBM reads on OpSpec while preserving min-union cert."""
    hier = _hierarchy()
    parallel = ParallelSpec()
    policy = AttentionPolicy(query_tile=128)

    # q=640, kv=640, H=16/1, D=192: 5 block-shared tiles -> 1920 realized rows vs 640 min-union.
    model_a, plan_a = _sparse_model(num_heads=16, num_kv_heads=1, head_dim=192, index_topk=2048)
    res_a = gqa(
        prefix="l0", plan=plan_a,
        views=(RequestView("r0", q_len=640, context=0, samples=False, phase="prefill"),),
        stage=0, deps="in", model=model_a, parallel=parallel, quant=model_a.quant,
        mode="prefill", padded_tokens=640, policy=policy, hierarchy=hier,
    )
    attn_a = next(op for op in res_a.ops if op.family == "attention")
    meta_a = dict(attn_a.metadata)
    # 5 block-shared tiles (128+256+384+512+640 = 1920), NOT 640*641/2 = 205,120.
    assert meta_a["kv_sweeps"] == 1920
    assert meta_a["selection_read_bytes"] > 0.0
    kv_a = attn_a.hbm_bytes - 2.0 * attn_a.mte3_bytes - meta_a["selection_read_bytes"]
    assert kv_a == 1920 * 768.0
    assert meta_a["attention_traffic_plan"]["hbm_read_bytes"] == 1920 * 768.0
    assert meta_a["attention_traffic_plan"]["cert_hbm_read_bytes"] == 640 * 768.0
    assert meta_a["cert_kv_hbm_read_bytes"] == 640 * 768.0
    assert meta_a["cert_hbm_bytes"] < attn_a.hbm_bytes
    assert attn_a.mte2_bytes == attn_a.hbm_bytes - attn_a.mte3_bytes

    # q=896, ctx=7296, kv=8192, H=16/1, D=128, topk=2048: 7 MiB realized KV vs 1 MiB cert floor.
    model_b, plan_b = _sparse_model(num_heads=16, num_kv_heads=1, head_dim=128, index_topk=2048)
    for fused_batch in (True, False):
        res_b = gqa(
            prefix="l0", plan=plan_b,
            views=(RequestView("r0", q_len=896, context=7296, samples=False, phase="prefill"),),
            stage=0, deps="in", model=model_b, parallel=parallel, quant=model_b.quant,
            mode="prefill", padded_tokens=896,
            policy=AttentionPolicy(query_tile=128, fused_batch=fused_batch),
            hierarchy=hier,
        )
        attn_b = next(op for op in res_b.ops if op.family == "attention")
        meta_b = dict(attn_b.metadata)
        assert meta_b["kv_sweeps"] == 7 * 2048
        kv_b = attn_b.hbm_bytes - 2.0 * attn_b.mte3_bytes - meta_b["selection_read_bytes"]
        assert kv_b == 7_340_032.0
        assert meta_b["attention_traffic_plan"]["hbm_read_bytes"] == 7_340_032.0
        assert meta_b["attention_traffic_plan"]["cert_hbm_read_bytes"] == 1_048_576.0
        assert meta_b["cert_kv_hbm_read_bytes"] == 1_048_576.0
        assert meta_b["cert_hbm_bytes"] == (
            1_048_576.0 + 2.0 * attn_b.mte3_bytes + meta_b["selection_read_bytes"]
        )


def test_qsa_masks_pool_tail_and_dcp_rank_semantics_preserved():
    """QSA FIA mask path, pool-tail accounting, and DCP rank split stay intact."""
    hier = _hierarchy()
    model_qsa, plan_qsa = _sparse_model(
        num_heads=16, num_kv_heads=1, head_dim=128, index_topk=2048,
        candidate_block_size=0, candidate_topk_blocks=0,
        index_kpool=64, index_kpool_compress=True, index_kpool_always_select_tail=True,
    )
    # Short prefill (kv=4096 <= 24k) uses QSA FIA mask kernels; long prefill (kv=32768) uses GBSA.
    res_qsa = gqa(
        prefix="l0", plan=plan_qsa,
        views=(
            RequestView("short", q_len=256, context=3840, samples=False, phase="prefill"),
            RequestView("long", q_len=256, context=32512, samples=False, phase="prefill"),
        ),
        stage=0, deps="in", model=model_qsa, parallel=ParallelSpec(), quant=model_qsa.quant,
        mode="prefill", padded_tokens=512, policy=AttentionPolicy(query_tile=128), hierarchy=hier,
    )
    recipes = {op.recipe for op in res_qsa.ops}
    assert {"qsa_fia_mask_init", "qsa_fia_mask_prep", "qsa_fia_mask_scatter",
            "qsa_fia_mask_copy", "qsa_fia_output_copy"} <= recipes
    gbsa_ops = [op for op in res_qsa.ops if op.family == "attention"
                and dict(op.metadata).get("native_kind") == GBSA_ABI]
    assert len(gbsa_ops) == 1
    assert dict(gbsa_ops[0].metadata)["kv_sweeps"] == 2 * 2048

    # Pool-tail with non-aligned kv_len (4106 % 64 == 10 tail tokens) + DCP=2 rank split.
    model_dcp, plan_dcp = _sparse_model(
        num_heads=16, num_kv_heads=1, head_dim=128, index_topk=2048,
        candidate_block_size=0, candidate_topk_blocks=0,
        index_kpool=64, index_kpool_compress=True, index_kpool_always_select_tail=True,
    )
    res_dcp = gqa(
        prefix="l0", plan=plan_dcp,
        views=(RequestView("r0", q_len=1, context=4105, samples=True, phase="decode"),),
        stage=0, deps="in", model=model_dcp,
        parallel=ParallelSpec(tp=2, dcp=2, cp=2), quant=model_dcp.quant,
        mode="decode", padded_tokens=1, policy=AttentionPolicy(query_tile=128), hierarchy=hier,
    )
    attn_dcp = next(op for op in res_dcp.ops if op.family == "attention")
    meta_dcp = dict(attn_dcp.metadata)
    assert sum(meta_dcp["cp_per_rank_sweeps"]) == 2058  # 2048 + 10 always-selected tail
    assert len(meta_dcp["cp_per_rank_sweeps"]) == 2


def test_unknown_sparse_cert_bounds_shared_prefix_and_disjoint_backings():
    """Coarse unknown TopK cert never exceeds a shared-prefix witness and sums only provably disjoint backings."""
    hier = MemoryHierarchySpec(1 << 20, 1.0, 128, True, {})
    sched = AttentionSchedule()
    shared_spec = AttentionAccessSpec(
        (1, 1), (31, 31), row_bytes=128, topk=1,
        alloc_id="kv", prefix_tokens=16, prefix_key="p",
    )
    coarse = plan_attention_traffic(shared_spec, hier, sched)
    witness = plan_attention_traffic(
        replace(shared_spec, block_size=16, block_table=((0, 1), (0, 2)), selection_lists=((0,), (0,))),
        hier, sched,
    )
    assert coarse.cert_hbm_read_bytes == 128.0 <= witness.hbm_read_bytes == 128.0
    assert coarse.hbm_read_bytes == 256.0
    assert coarse.residency_basis == "unknown_dynamic_topk_per_query_gather"

    # Same backing without block_table or unproven empty alloc_id cannot sum across requests.
    same_pool = plan_attention_traffic(
        AttentionAccessSpec((1, 1), (31, 31), row_bytes=128, topk=1, alloc_id="kv"),
        hier, sched,
    )
    unproven = plan_attention_traffic(
        AttentionAccessSpec((1, 1), (31, 31), row_bytes=128, topk=1),
        hier, sched,
    )
    assert (same_pool.hbm_read_bytes, same_pool.cert_hbm_read_bytes) == (256.0, 128.0)
    assert (unproven.hbm_read_bytes, unproven.cert_hbm_read_bytes) == (256.0, 128.0)

    # Provably disjoint named backings sum without shared prefix, and tighten tightly with prefix_tokens.
    disjoint_ids = (("kv0", 0, 0, "s"), ("kv1", 0, 0, "s"))
    disjoint_k1 = plan_attention_traffic(
        AttentionAccessSpec((1, 1), (31, 31), row_bytes=128, topk=1, selection_identities=disjoint_ids),
        hier, sched,
    )
    disjoint_pref_k1 = plan_attention_traffic(
        AttentionAccessSpec(
            (1, 1), (31, 31), row_bytes=128, topk=1,
            prefix_tokens=16, prefix_key="p", selection_identities=disjoint_ids,
        ),
        hier, sched,
    )
    disjoint_pref_k20 = plan_attention_traffic(
        AttentionAccessSpec(
            (1, 1), (31, 31), row_bytes=128, topk=20,
            prefix_tokens=16, prefix_key="p", selection_identities=disjoint_ids,
        ),
        hier, sched,
    )
    disjoint_win_past_pref = plan_attention_traffic(
        AttentionAccessSpec(
            (1, 1), (31, 31), row_bytes=128, topk=4, window=16,
            prefix_tokens=16, prefix_key="p", selection_identities=disjoint_ids,
        ),
        hier, sched,
    )
    assert (disjoint_k1.hbm_read_bytes, disjoint_k1.cert_hbm_read_bytes) == (256.0, 256.0)
    assert (disjoint_pref_k1.hbm_read_bytes, disjoint_pref_k1.cert_hbm_read_bytes) == (256.0, 128.0)
    assert (disjoint_pref_k20.hbm_read_bytes, disjoint_pref_k20.cert_hbm_read_bytes) == (40 * 128.0, 24 * 128.0)
    assert (disjoint_win_past_pref.hbm_read_bytes, disjoint_win_past_pref.cert_hbm_read_bytes) == (
        8 * 128.0, 8 * 128.0,
    )
