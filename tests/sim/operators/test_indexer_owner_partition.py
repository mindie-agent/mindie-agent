# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 owner-partition locks for BF16 LightningIndexerV2 (Wave 5.2 Baton L1)."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest

pytestmark = pytest.mark.tier0

from mindie_agent.sim.api import compose_case
from mindie_agent.sim.prediction.evaluation import EvaluationContext
from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.prediction.operator_analysis import operator_costs
from mindie_agent.sim.prediction.operators.sparse_indexer import bf16_lightning
from mindie_agent.sim.prediction.program import KernelProgram, ParallelProgram, RecipeContext
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.schema.common import ModelingError


def _a5_geometry(*, cores: int | None = None, l1: int | None = None,
                 ub: int | None = None, gm: int | None = None,
                 split_mte2: bool = True) -> Geometry:
    case = compose_case("kimi-k3.1", "a5", options={"tp": 8})
    geom = Geometry.from_devices(
        case.machine.dies, links=case.machine.links,
        transfer_channels=case.machine.transfer_channels,
    )
    buffers = dict(geom.buffers)
    if l1 is not None:
        buffers["l1"] = l1
    if ub is not None:
        buffers["ub"] = ub
    if gm is not None:
        buffers["gm"] = gm
    units = dict(geom.resource_units)
    rates = dict(geom.rates)
    if cores is not None:
        units = {k: (2 * cores if k in ("vector", "mte3", "mte2_aiv") else cores) for k in units}
    else:
        cores = geom.compute_units
    if not split_mte2:
        units.pop("mte2_aic", None)
        units.pop("mte2_aiv", None)
        units["mte2"] = cores
        rates["mte2"] = rates.get("mte2_aic", 1.0)
    return replace(geom, compute_units=cores, resource_units=units, rates=rates, buffers=buffers)


def _recipe_ctx(geom: Geometry, op) -> RecipeContext:
    pools = {p: p for p in geom.buffers}
    pool_caps = {p: float(v) for p, v in geom.buffers.items()}
    pool_units = {
        "l1": geom.compute_units,
        "ub": geom.resource_units.get("vector", 2 * geom.compute_units),
        "l2": 1,
    }
    if "gm" in geom.buffers:
        pool_units["gm"] = 1
    rnames = {r: r for r in (*geom.rates, *geom.resource_units)}
    return RecipeContext(
        op=op, work={}, resource_names=rnames, rates=dict(geom.rates),
        compute_peaks=dict(geom.compute_peaks), core_count=geom.compute_units,
        resource_units=dict(geom.resource_units), pool_names=pools,
        pool_units=pool_units, pool_capacities=pool_caps,
        datapath=geom.datapath, compute_arch=geom.compute_arch,
    )


def _walk_stages(prog):
    out = []
    if isinstance(prog, KernelProgram):
        for stage in prog.stages:
            if stage.program is not None:
                out.extend(_walk_stages(stage.program))
            else:
                out.append(stage)
    elif isinstance(prog, ParallelProgram):
        for branch in prog.programs:
            out.extend(_walk_stages(branch))
    return out


def _assert_exact_union_and_conservation(geom: Geometry, serial_geom: Geometry, op_kwargs: dict):
    op_par = bf16_lightning.make_op(op_id="v2_par", **op_kwargs)
    op_ser = bf16_lightning.make_op(op_id="v2_ser", **{**op_kwargs, "cache_owner": 0})
    p_par = bf16_lightning._build(op_par, geom)
    p_ser = bf16_lightning._build(op_ser, serial_geom)
    m_par, m_ser = p_par.metadata["mechanism"], p_ser.metadata["mechanism"]

    def _sig(mech):
        return [
            (
                t["request"], t["q_start"], t["q_end"], t["visible_rows"],
                tuple((p["key_start"], p["key_end"], p["pairs"], p["logical_bytes"]) for p in t["panels"]),
            )
            for t in mech["key_access"]["tiles"]
        ]

    assert _sig(m_par) == _sig(m_ser)
    assert dict(p_par.work.matrix) == dict(p_ser.work.matrix)
    shared_keys = ("vector", "mte1", "fixpipe", "mte3", "hbm")
    if "mte2_aiv" in p_par.work.resources:
        shared_keys = (*shared_keys, "mte2_aiv")
    for key in shared_keys:
        assert math.isclose(p_par.work.resources[key], p_ser.work.resources[key], rel_tol=1e-12, abs_tol=1e-9)

    rc = _recipe_ctx(geom, op_par)
    prog = p_par.program(rc)
    sums: dict[str, float] = {}
    for stage in _walk_stages(prog):
        for res, amt in stage.work.items():
            sums[res] = sums.get(res, 0.0) + float(amt)
    expected = rc.bind(p_par.work)
    for key in set(sums) | set(expected):
        assert math.isclose(sums.get(key, 0.0), expected.get(key, 0.0), rel_tol=1e-9, abs_tol=1e-9)
    return p_par, p_ser, prog


def _assert_disjoint_branches(prog, expected_owners: int, *, expect_shared_l2: bool) -> None:
    if expected_owners == 1:
        assert isinstance(prog, KernelProgram)
        return
    if expect_shared_l2:
        assert isinstance(prog, KernelProgram)
        l2_acqs = [a for s in prog.stages if s.program is None for a in s.acquire if a.pool == "l2"]
        l2_frees = [a for s in prog.stages if s.program is None for a in s.free if a.pool == "l2"]
        assert len(l2_acqs) == 1 and len(l2_frees) == 1
        par_prog = next(s.program for s in prog.stages if isinstance(s.program, ParallelProgram))
    else:
        par_prog = prog if isinstance(prog, ParallelProgram) else next(
            s.program for s in prog.stages if isinstance(s.program, ParallelProgram)
        )
    assert len(par_prog.programs) == expected_owners
    seen_l1, seen_ub, seen_aic, seen_aiv, seen_gm_names = set(), set(), set(), set(), set()
    for branch in par_prog.programs:
        stages = _walk_stages(branch)
        assert not any(a.pool == "l2" for s in stages for a in s.acquire)
        l1_u = {u for s in stages for a in s.acquire if a.pool == "l1" for u in a.units}
        ub_u = {u for s in stages for a in s.acquire if a.pool == "ub" for u in a.units}
        gm_n = {a.name for s in stages for a in s.acquire if a.pool == "gm"}
        aic_u = {u for s in stages for r in ("cube", "mte1", "fixpipe", "mte2_aic", "mte2") for u in s.placement.get(r, ())}
        aiv_u = {u for s in stages for r in ("vector", "mte3", "mte2_aiv") for u in s.placement.get(r, ())}
        assert l1_u and seen_l1.isdisjoint(l1_u)
        assert ub_u and seen_ub.isdisjoint(ub_u)
        assert seen_gm_names.isdisjoint(gm_n)
        assert aic_u and seen_aic.isdisjoint(aic_u)
        assert aiv_u and seen_aiv.isdisjoint(aiv_u)
        seen_l1 |= l1_u
        seen_ub |= ub_u
        seen_gm_names |= gm_n
        seen_aic |= aic_u
        seen_aiv |= aiv_u


def test_owner_partition_1_2_and_gt_aic_tiles_exact_union_and_disjoint_resources() -> None:
    g_a5 = _a5_geometry()
    g_ser = _a5_geometry(cores=1)
    l2_cap = g_a5.buffers["l2"]

    for q_rows, exp_owners, base_owner in ((16, 1, 0), (32, 2, 0), (1024, 32, 0), (64, 4, 30)):
        p_par, _, prog = _assert_exact_union_and_conservation(
            g_a5, g_ser,
            dict(query_rows=q_rows, context=128, heads=32, topk=128, compression=4,
                 weight_dtype="bf16", cache_owner=base_owner, l2_capacity_bytes=l2_cap),
        )
        mech = p_par.metadata["mechanism"]
        assert mech["active_owner_count"] == exp_owners
        assert mech["active_owners"] == tuple((base_owner + i) % 32 for i in range(exp_owners))
        assert len(mech["aiv_owner_units"]) == 2 * exp_owners
        assert len(set(mech["aiv_owner_units"])) == 2 * exp_owners
        _assert_disjoint_branches(prog, exp_owners, expect_shared_l2=True)


def test_multi_request_partial_s2_empty_rows_and_topk_conservation() -> None:
    g_a5 = _a5_geometry()
    g_ser = _a5_geometry(cores=1)
    l2_cap = g_a5.buffers["l2"]

    # Ragged multi-request batch: full tile, partial tail tile, empty-visible req, and long-context exchange req.
    p_multi, _, prog_multi = _assert_exact_union_and_conservation(
        g_a5, g_ser,
        dict(query_lengths=(16, 20, 3, 40), context_lengths=(1024, 256, 0, 512),
             heads=32, topk=64, compression=4, weight_dtype="bf16", l2_capacity_bytes=l2_cap),
    )
    assert p_multi.metadata["mechanism"]["active_owner_count"] == 7
    _assert_disjoint_branches(prog_multi, 7, expect_shared_l2=True)

    # All-empty-visible-rows batch across multiple owners: zero K/cube/mte1, full sentinel TopK + output store.
    p_empty, _, prog_empty = _assert_exact_union_and_conservation(
        g_a5, g_ser,
        dict(query_lengths=(2, 3), context_lengths=(0, 0), heads=32, topk=64,
             compression=4, weight_dtype="bf16", l2_capacity_bytes=l2_cap),
    )
    assert p_empty.work.matrix == {}
    assert p_empty.work.resources["mte1"] == 0 and p_empty.work.resources["fixpipe"] == 0
    assert p_empty.work.resources["vector"] == (2 + 3) * 64
    assert p_empty.metadata["mechanism"]["active_owner_count"] == 2
    _assert_disjoint_branches(prog_empty, 2, expect_shared_l2=False)

    # Partial S2 non-divisible key panels (tiny private L1) with TopK exchange (topk=64) and Top1 panel merge.
    g_small_l1 = _a5_geometry(l1=48 * 1024)
    g_small_ser = _a5_geometry(cores=1, l1=48 * 1024)
    for topk in (64, 1):
        p_s2, _, prog_s2 = _assert_exact_union_and_conservation(
            g_small_l1, g_small_ser,
            dict(query_rows=40, context=1020, heads=8, topk=topk, compression=4, l2_capacity_bytes=l2_cap),
        )
        tiles = p_s2.metadata["mechanism"]["key_access"]["tiles"]
        assert any(len(t["panels"]) >= 2 and t["panels"][-1]["rows"] < t["panels"][0]["rows"] for t in tiles)
        _assert_disjoint_branches(prog_s2, p_s2.metadata["mechanism"]["active_owner_count"], expect_shared_l2=True)

    # Non-split mte2 geometry conserves stage work identically across owners.
    g_nosplit = _a5_geometry(split_mte2=False)
    g_nosplit_ser = _a5_geometry(cores=1, split_mte2=False)
    _assert_exact_union_and_conservation(
        g_nosplit, g_nosplit_ser,
        dict(query_rows=48, context=1024, heads=32, topk=64, compression=4, l2_capacity_bytes=l2_cap),
    )


def test_disjoint_gm_exchange_grants_and_capacity_guards() -> None:
    g_gm = _a5_geometry(gm=4 * 1024 * 1024)
    op = bf16_lightning.make_op(
        op_id="exch_gm", query_rows=48, context=2000, heads=32, topk=64, compression=4,
        l2_capacity_bytes=g_gm.buffers["l2"],
    )
    plan = bf16_lightning._build(op, g_gm)
    mech = plan.metadata["mechanism"]
    grants = mech["exchange_storage"]["disjoint_grants"]
    assert len(grants) == 3 and len({g["grant"] for g in grants}) == 3
    for first, second in zip(grants, grants[1:]):
        assert first["offset"] + first["bytes"] <= second["offset"]
    total_slot = mech["exchange_storage"]["total_concurrent_slot_bytes"]
    max_slot = mech["exchange_storage"]["per_tile_bytes"]
    assert total_slot == sum(g["bytes"] for g in grants) == 3 * max_slot
    assert mech["exchange_storage"]["capacity_feedback"]["fits"] is True
    _assert_disjoint_branches(plan.program(_recipe_ctx(g_gm, op)), 3, expect_shared_l2=True)

    # Engine GM pool smaller than sum of concurrent slots sets waits_for_grant; smaller than 1 slot raises.
    plan_wait = bf16_lightning._build(op, _a5_geometry(gm=max_slot))
    assert plan_wait.metadata["mechanism"]["exchange_storage"]["capacity_feedback"]["fits"] is False
    assert plan_wait.metadata["mechanism"]["exchange_storage"]["capacity_feedback"]["waits_for_grant"] is True
    with pytest.raises(ModelingError, match="bf16_lightning_indexer_exchange_gm_capacity"):
        bf16_lightning._build(op, _a5_geometry(gm=max_slot - 1))

    # Caller-held grant requires disjoint capacity for all concurrent exchange owners (zero silent aliasing).
    g_a5 = _a5_geometry()
    op_ok = bf16_lightning.make_op(
        op_id="exch_caller_ok", query_rows=48, context=2000, heads=32, topk=64, compression=4,
        exchange_grant={"name": "caller_ws", "bytes": total_slot},
    )
    ok_grants = bf16_lightning._build(op_ok, g_a5).metadata["mechanism"]["exchange_storage"]["disjoint_grants"]
    assert len(ok_grants) == 3 and len({g["grant"] for g in ok_grants}) == 3
    op_short = bf16_lightning.make_op(
        op_id="exch_caller_short", query_rows=48, context=2000, heads=32, topk=64, compression=4,
        exchange_grant={"name": "caller_ws", "bytes": total_slot - 1},
    )
    with pytest.raises(ModelingError, match="bf16_lightning_indexer_exchange_grant_too_small"):
        bf16_lightning._build(op_short, g_a5)


def test_shared_l2_prevents_hbm_duplication_and_multi_owner_scales_latency() -> None:
    case = compose_case("kimi-k3.1", "a5", options={"tp": 8})
    g_a5 = _a5_geometry()
    g_ser = _a5_geometry(cores=1)
    ec = EvaluationContext.create(case, primitive_table=load_primitives("Ascend950DT_9582"))

    # Two tiles sharing K prefix: private L1 causes each AIC to fetch its own L1 copy, shared L2 keeps HBM 1x.
    op_2t = bf16_lightning.make_op(
        op_id="l2_share", query_rows=32, context=256, heads=32, topk=64, compression=4,
        l2_capacity_bytes=g_a5.buffers["l2"],
    )
    p_par = bf16_lightning._build(op_2t, g_a5)
    p_ser = bf16_lightning._build(op_2t, g_ser)
    assert p_par.metadata["mechanism"]["key_hbm_bytes"] == p_ser.metadata["mechanism"]["key_hbm_bytes"]
    assert p_par.metadata["mechanism"]["key_gm_bytes"] > p_ser.metadata["mechanism"]["key_gm_bytes"]

    # Live A5 V2 prefill 2048x2048 (comp=1) and comp=4 fan out across all 32 AICs (previously 1875.93 us on 1 AIC).
    op_v2_c1 = bf16_lightning.make_op(
        op_id="a5_v2_c1", query_rows=2048, context=0, heads=32, topk=2048,
        compression=1, weight_dtype="bf16", l2_capacity_bytes=g_a5.buffers["l2"],
    )
    v2_c1_us = float(operator_costs(case, (op_v2_c1,), evaluation=ec)["operator_sum_ms"]) * 1000.0
    assert 20.0 <= v2_c1_us <= 150.0, f"A5 V2 2048x2048 did not scale across 32 AICs: {v2_c1_us:.2f} us"

    op_v2_c4 = bf16_lightning.make_op(
        op_id="a5_v2_c4", query_rows=2048, context=4096, heads=64, topk=512,
        compression=4, l2_capacity_bytes=g_a5.buffers["l2"],
    )
    v2_c4_us = float(operator_costs(case, (op_v2_c4,), evaluation=ec)["operator_sum_ms"]) * 1000.0
    assert 30.0 <= v2_c4_us <= 250.0, f"A5 V2 comp=4 2048x6144 did not scale across 32 AICs: {v2_c4_us:.2f} us"
