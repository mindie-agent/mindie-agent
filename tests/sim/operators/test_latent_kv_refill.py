# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0 locks for M1b latent KV backing/version sector union, head-owner refills, and cert bounds."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.tier0

from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.prediction.memory_traffic import TrafficPlan
from mindie_agent.sim.prediction.operators.mla.generic_latent_attention import (
    batch_general_mla_ops, batch_ops, build,
)
from mindie_agent.sim.prediction.program import KernelProgram, ParallelProgram, PipelineTemplateProgram
from mindie_agent.sim.prediction.program.binding import RecipeContext
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun, AddressRunPlan, MemoryAccessPattern, ReuseKey,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
from mindie_agent.sim.schema.workload import RequestView


def _geom(*, ub_bytes: int = 163840, l2_bytes: int = 192 * 1024 * 1024,
          l2_units: int = 1, admission: AdmissionMemoryView | None = None) -> Geometry:
    hierarchy = MemoryHierarchySpec(l2_bytes, 1.0, 128, True, {})
    return Geometry(
        compute_units=24,
        resource_units={"hbm": 1, "mte2": 24, "mte3": 24, "vector": 24, "cube": 24},
        buffers={"ub": ub_bytes, "l1": 1024 * 1024, "l0a": 65536, "l0b": 65536, "l0c": 262144, "l2": l2_bytes},
        buffer_units={"ub": 24, "l1": 24, "l0a": 24, "l0b": 24, "l0c": 24, "l2": l2_units},
        physical_mechanisms=SimpleNamespace(memory_hierarchy=hierarchy),
        rank=0, admission_memory_view=admission,
    )


def _ctx(op: OpSpec, *, cores: int = 8) -> RecipeContext:
    return RecipeContext(
        op=op, work={},
        resource_names={"hbm": "hbm", "mte2": "mte2", "mte3": "mte3", "vector": "vector", "cube": "cube"},
        rates={"hbm": 1.0, "mte2": 1.0, "mte3": 1.0, "vector": 1.0, "cube": 1.0},
        core_count=cores,
        pool_names={"ub": "ub", "l1": "l1", "l0a": "l0a", "l0b": "l0b", "l0c": "l0c"},
        resource_units={"hbm": 1, "mte2": cores, "mte3": cores, "vector": cores, "cube": cores},
        pool_units={"ub": cores, "l1": cores, "l0a": cores, "l0b": cores, "l0c": cores},
        compute_peaks={"bf16": 1.0},
    )


def _stage_totals(program) -> dict[str, float]:
    totals: dict[str, float] = {}
    if isinstance(program, KernelProgram):
        for stage in program.stages:
            if stage.program is not None:
                for k, v in _stage_totals(stage.program).items():
                    totals[k] = totals.get(k, 0.0) + v
            for k, v in stage.work.items():
                totals[k] = totals.get(k, 0.0) + float(v)
    elif isinstance(program, ParallelProgram):
        for branch in program.programs:
            for k, v in _stage_totals(branch).items():
                totals[k] = totals.get(k, 0.0) + v
    elif isinstance(program, PipelineTemplateProgram):
        for phase in program.template.phases:
            for stage in phase.stages:
                for k, v in stage.work.items():
                    totals[k] = totals.get(k, 0.0) + float(v) * phase.count
    return totals


def _latent_op(schedule: dict, *, op_id: str = "l0.latent_attention0", request_id: str = "r0") -> OpSpec:
    heads, qk_dim, latent_dim = int(schedule["heads"]), int(schedule.get("qk_dim", 576)), int(schedule.get("latent_dim", 512))
    kv_row, keys = int(schedule["kv_row_bytes"]), int(schedule.get("keys", 0))
    q_b, out_b, kv_b = heads * qk_dim * 2, heads * latent_dim * 2, keys * kv_row
    meta = (("program_kind", "dense_latent_attention_generic"), ("latent_attention_schedule", schedule))
    return OpSpec(
        op_id=op_id, family="attention", phase="decode", stage=0, layer=0, requests=(request_id,),
        semantic_shape=(1, keys, heads, qk_dim), local_shape=(1, keys, heads, qk_dim),
        padded_shape=(1, keys, heads, qk_dim), launch_shape=(1, keys, heads, qk_dim),
        flops=1, vector_ops=1, hbm_bytes=q_b + kv_b + out_b, mte2_bytes=q_b + kv_b, mte3_bytes=out_b,
        recipe="latent_attention0", dtype="bf16", metadata=meta,
    )


def test_multi_head_owner_cold_refill_vs_shared_l2_warm_and_cert_bound():
    """2 AIC head owners keep 2x HBM refill when cold/unproven, drop on shared L2/warm, and hold l* <= realized."""
    geom = _geom(ub_bytes=163840)  # 64 heads/owner -> 128 heads split into 2 AIC head owners
    kv_row, keys, heads = 1152, 256, 128
    unique = keys * kv_row
    base = {"heads": heads, "query_rows": 1, "keys": keys, "qk_dim": 576, "latent_dim": 512, "kv_row_bytes": kv_row}

    unproven_op = _latent_op(dict(base))
    unproven = build(unproven_op, geom)
    um = unproven.metadata["generic_latent_attention"]
    assert um["head_owners_per_sequence"] == (2,)
    assert (um["kv_unique_bytes"], um["kv_refill_bytes"], um["kv_hbm_read_bytes"],
            um["cert_kv_hbm_read_bytes"]) == (unique, 2 * unique, 2 * unique, unique)
    assert um["cert_hbm_bytes"] < um["realized_hbm_bytes"] == unproven.work.resources["hbm"]
    assert um["residency_basis"] == "unproven_backing_per_owner_refill"
    st_u = _stage_totals(unproven.program(_ctx(unproven_op)))
    assert st_u["hbm"] == pytest.approx(unproven.work.resources["hbm"])
    assert st_u["mte2"] == pytest.approx(unproven.work.resources["mte2"])

    # Named backing without proven shared L2 residency still pays 2x cold refill; cert stays 1x.
    named = build(_latent_op({**base, "alloc_id": "kv0", "tensor_version": 0, "rank": 0, "lifetime": "step"}), geom)
    nm = named.metadata["generic_latent_attention"]
    assert (nm["kv_unique_bytes"], nm["kv_refill_bytes"], nm["kv_hbm_read_bytes"],
            nm["cert_kv_hbm_read_bytes"]) == (unique, 2 * unique, 2 * unique, unique)
    assert nm["residency_basis"] == "cold_unproven_l2_per_owner_refill"

    # Proven shared L2 residency on cold fill collapses realized HBM to 1x unique while MTE2 stays 2x refill.
    shared_op = _latent_op({**base, "alloc_id": "kv0", "tensor_version": 0, "rank": 0, "lifetime": "step", "resident": True})
    shared = build(shared_op, geom)
    sm = shared.metadata["generic_latent_attention"]
    assert (sm["kv_unique_bytes"], sm["kv_refill_bytes"], sm["kv_hbm_read_bytes"],
            sm["kv_l2_hit_bytes"], sm["cert_kv_hbm_read_bytes"]) == (unique, 2 * unique, unique, unique, unique)
    assert sm["residency_basis"] == "shared_l2_sector_union_resident"
    st_s = _stage_totals(shared.program(_ctx(shared_op)))
    assert st_s["hbm"] == pytest.approx(shared.work.resources["hbm"])
    assert st_s["mte2"] == pytest.approx(shared.work.resources["mte2"])

    # Proven L2 warm backing eliminates HBM KV traffic while preserving 2x MTE2 refills and 0 cert.
    warm_op = _latent_op({**base, "alloc_id": "kv0", "tensor_version": 0, "rank": 0, "lifetime": "step", "kv_residency": "l2_warm"})
    warm = build(warm_op, geom)
    wm = warm.metadata["generic_latent_attention"]
    assert (wm["kv_unique_bytes"], wm["kv_refill_bytes"], wm["kv_hbm_read_bytes"],
            wm["kv_l2_hit_bytes"], wm["cert_kv_hbm_read_bytes"]) == (unique, 2 * unique, 0.0, 2 * unique, 0.0)
    assert wm["residency_basis"] == "proven_l2_warm_resident"
    assert wm["kv_traffic_plan"]["cert_hbm_read_bytes"] == 0.0
    assert _stage_totals(warm.program(_ctx(warm_op)))["hbm"] == pytest.approx(warm.work.resources["hbm"])

    # Unproven backing cannot claim l2_warm on realized HBM, while cert stays sound at 0.
    uw = build(_latent_op({**base, "kv_residency": "l2_warm"}), geom).metadata["generic_latent_attention"]
    assert (uw["kv_hbm_read_bytes"], uw["cert_kv_hbm_read_bytes"]) == (2 * unique, 0.0)


def test_backing_identity_same_vs_distinct_alloc_ver_rank_lifetime_and_sectors():
    """Sectors union ONLY when (alloc, ver, rank, lifetime) match and alloc is named; covers block tables & 32B sectors."""
    geom = _geom(ub_bytes=512 * 1024)
    base = {"heads": 16, "qk_dim": 64, "latent_dim": 64, "kv_row_bytes": 64,
            "sequences": ((1, 2), (1, 2)), "selection_lists": ((0, 64), (0, 64)), "resident": True}
    same = build(_latent_op({**base, "selection_identities": (("kv", 1, 0, "s0"), ("kv", 1, 0, "s0"))}), geom)
    distincts = (
        (("kv0", 1, 0, "s0"), ("kv1", 1, 0, "s0")),
        (("kv", 0, 0, "s0"), ("kv", 1, 0, "s0")),
        (("kv", 1, 0, "s0"), ("kv", 1, 1, "s0")),
        (("kv", 1, 0, "t0"), ("kv", 1, 0, "t1")),
    )
    sm = same.metadata["generic_latent_attention"]
    assert (sm["kv_unique_bytes"], sm["kv_hbm_read_bytes"], sm["cert_kv_hbm_read_bytes"],
            sm["kv_l2_hit_bytes"]) == (128, 128.0, 128.0, 128.0)
    for pair in distincts:
        dm = build(_latent_op({**base, "selection_identities": pair}), geom).metadata["generic_latent_attention"]
        assert (dm["kv_unique_bytes"], dm["kv_hbm_read_bytes"], dm["cert_kv_hbm_read_bytes"],
                dm["kv_l2_hit_bytes"]) == (256, 256.0, 256.0, 0.0)
    um = build(_latent_op(dict(base)), geom).metadata["generic_latent_attention"]
    assert (um["kv_unique_bytes"], um["kv_hbm_read_bytes"], um["cert_kv_hbm_read_bytes"]) == (256, 256.0, 128.0)

    # Paged block_table shared prefix deduplicates under matching identity, never across versions.
    blk = {"heads": 16, "qk_dim": 64, "latent_dim": 64, "kv_row_bytes": 256,
           "sequences": ((1, 32), (1, 32)), "block_size": 16, "block_table": ((0, 1), (0, 2)), "resident": True}
    b_same = build(_latent_op({**blk, "selection_identities": (("pkv", 2, 0, "s"), ("pkv", 2, 0, "s"))}), geom)
    b_ver = build(_latent_op({**blk, "selection_identities": (("pkv", 2, 0, "s"), ("pkv", 3, 0, "s"))}), geom)
    assert (b_same.metadata["generic_latent_attention"]["kv_unique_bytes"],
            b_same.metadata["generic_latent_attention"]["kv_hbm_read_bytes"]) == (48 * 256, 48 * 256)
    assert (b_ver.metadata["generic_latent_attention"]["kv_unique_bytes"],
            b_ver.metadata["generic_latent_attention"]["kv_hbm_read_bytes"]) == (64 * 256, 64 * 256)

    # Sub-sector 16B rows inside the same 32B sector union to 32B only under identical backing.
    sub = {"heads": 16, "qk_dim": 64, "latent_dim": 64, "kv_row_bytes": 16,
           "sequences": ((1, 1), (1, 1)), "selection_lists": ((0,), (16,)), "resident": True}
    assert build(_latent_op({**sub, "selection_identities": (("kv", 0, 0, "s"), ("kv", 0, 0, "s"))}),
                 geom).metadata["generic_latent_attention"]["kv_unique_bytes"] == 32
    assert build(_latent_op({**sub, "selection_identities": (("kv", 0, 0, "s"), ("kv", 1, 0, "s"))}),
                 geom).metadata["generic_latent_attention"]["kv_unique_bytes"] == 64


def test_l2_capacity_spill_unshared_l2_and_admission_view_residency():
    """Spills interpolate realized HBM above cert; unshared L2 blocks reuse; AdmissionMemoryView proves warm."""
    kv_row, keys, heads = 1152, 256, 128
    unique = keys * kv_row
    base = {"heads": heads, "query_rows": 1, "keys": keys, "qk_dim": 576, "latent_dim": 512,
            "kv_row_bytes": kv_row, "alloc_id": "kv_spill", "tensor_version": 0, "rank": 0, "lifetime": "step"}
    spill_geom = _geom(ub_bytes=163840, l2_bytes=unique // 2)

    cs = build(_latent_op({**base, "resident": True}), spill_geom).metadata["generic_latent_attention"]
    assert cs["residency_basis"] == "shared_l2_sector_union_spill"
    assert cs["cert_kv_hbm_read_bytes"] == unique
    assert cs["kv_hbm_read_bytes"] == pytest.approx(1.5 * unique)
    assert cs["kv_hbm_read_bytes"] + cs["kv_l2_hit_bytes"] == pytest.approx(2 * unique)

    ws = build(_latent_op({**base, "kv_residency": "l2_warm"}), spill_geom).metadata["generic_latent_attention"]
    assert ws["residency_basis"] == "proven_l2_warm_capacity_spill"
    assert ws["cert_kv_hbm_read_bytes"] == pytest.approx(0.5 * unique)
    assert ws["kv_hbm_read_bytes"] == pytest.approx(unique)
    assert ws["cert_kv_hbm_read_bytes"] <= ws["kv_hbm_read_bytes"] <= ws["kv_refill_bytes"]

    unshared = build(_latent_op({**base, "resident": True}), _geom(ub_bytes=163840, l2_units=2))
    assert (unshared.metadata["generic_latent_attention"]["kv_hbm_read_bytes"],
            unshared.metadata["generic_latent_attention"]["cert_kv_hbm_read_bytes"]) == (2 * unique, unique)

    admission = AdmissionMemoryView({0: 4 * unique})
    admission.admit_access(MemoryAccessPattern(
        tensor_id="kv_live", version=3, die=0, owner=0, direction="read", pipe="mte2_aic",
        logical_bytes=unique, runs=AddressRunPlan((AddressRun(0, keys, kv_row, kv_row),), sector_bytes=32),
        reuse_key=ReuseKey(0, "kv_live", 3, "step"),
    ))
    live_geom = _geom(ub_bytes=163840, l2_bytes=4 * unique, admission=admission)
    hit = build(_latent_op({**base, "alloc_id": "kv_live", "tensor_version": 3}), live_geom).metadata["generic_latent_attention"]
    miss = build(_latent_op({**base, "alloc_id": "kv_live", "tensor_version": 4}), live_geom).metadata["generic_latent_attention"]
    assert (hit["kv_hbm_read_bytes"], hit["cert_kv_hbm_read_bytes"]) == (0.0, 0.0)
    assert (miss["kv_hbm_read_bytes"], miss["cert_kv_hbm_read_bytes"]) == (2 * unique, unique)


def test_batch_ops_preserves_backing_residency_and_cohort_conservation():
    """batch_ops preserves per-request backing/version/residency and reconciles with multi-owner build() & cohorts."""
    geom = _geom(ub_bytes=163840)
    kv_row, keys, heads = 1152, 64, 128
    unique = keys * kv_row
    runtime = SimpleNamespace(
        parallel=ParallelSpec(), kernels={"families": {}, "recipes": {}},
        attention_policy={"fused_batch": True}, l2_capacity_bytes=192 * 1024 * 1024,
    )
    views = (
        RequestView("r0", q_len=1, context=keys - 1, samples=True, phase="decode"),
        RequestView("r1", q_len=1, context=keys - 1, samples=True, phase="decode"),
    )
    base = {"heads": heads, "query_rows": 1, "keys": keys, "qk_dim": 576, "latent_dim": 512,
            "kv_row_bytes": kv_row, "resident": True}

    for ident1, exp_unique in ((("kv", 0, 0, "s"), unique), (("kv", 1, 0, "s"), 2 * unique)):
        op0 = _latent_op({**base, "alloc_id": "kv", "tensor_version": 0, "rank": 0, "lifetime": "s"}, op_id="l0.a0", request_id="r0")
        op1 = _latent_op({**base, "alloc_id": ident1[0], "tensor_version": ident1[1],
                          "rank": ident1[2], "lifetime": ident1[3]}, op_id="l0.a1", request_id="r1")
        ops = [op0, op1]
        assert batch_ops(ops, [op0.op_id, op1.op_id], runtime=runtime, views=views, prefix="l0") == ["l0.latent_attention_batch"]
        meta = build(ops[0], geom).metadata["generic_latent_attention"]
        assert (meta["kv_unique_bytes"], meta["kv_refill_bytes"], meta["kv_hbm_read_bytes"],
                meta["cert_kv_hbm_read_bytes"]) == (exp_unique, 4 * unique, exp_unique, exp_unique)

    op_w = _latent_op({**base, "alloc_id": "kv_w", "tensor_version": 0, "rank": 0, "lifetime": "s", "kv_residency": "l2_warm"},
                      op_id="l0.w", request_id="r0")
    op_c = _latent_op({**base, "alloc_id": "kv_c", "tensor_version": 0, "rank": 0, "lifetime": "s", "kv_residency": "hbm_cold"},
                      op_id="l0.c", request_id="r1")
    mixed = [op_w, op_c]
    batch_ops(mixed, [op_w.op_id, op_c.op_id], runtime=runtime, views=views, prefix="l0")
    mp = build(mixed[0], geom)
    mm = mp.metadata["generic_latent_attention"]
    assert mm["kv_residencies"] == ("l2_warm", "hbm_cold")
    assert (mm["kv_unique_bytes"], mm["kv_hbm_read_bytes"], mm["cert_kv_hbm_read_bytes"]) == (2 * unique, unique, unique)
    assert mm["residency_basis"] == "mixed_backing_residency_reconciled"
    # Periodic cohort template path (cores=1, 4 owner items: 2 warm + 2 cold) preserves exact HBM/MTE2 totals.
    ct = _stage_totals(mp.program(_ctx(mixed[0], cores=1)))
    assert ct["hbm"] == pytest.approx(mp.work.resources["hbm"])
    assert ct["mte2"] == pytest.approx(mp.work.resources["mte2"])


def test_batch_general_mla_ops_cert_bound_and_validation_errors():
    """batch_general_mla_ops keeps unproven cert sound, and invalid identities/tables raise ModelingError."""
    geom = _geom()
    tp0 = TrafficPlan(256.0, 256.0, 0.0, 0.0, 256.0, 0.0, 0.0, 256.0,
                      "unproven_selector_backing_per_query_gather", cert_hbm_read_bytes=128.0).to_dict()
    tp1 = TrafficPlan(512.0, 512.0, 0.0, 0.0, 512.0, 0.0, 0.0, 512.0,
                      "unproven_selector_backing_per_query_gather", cert_hbm_read_bytes=256.0).to_dict()
    m0 = OpSpec("l0.m0", "attention", "prefill", 0, 0, ("r0",), (4, 16, 8, 64), (4, 16, 8, 64),
                (4, 16, 8, 64), (4, 16, 8, 64), 1, 1, 256, 256, 64, recipe="mla0", dtype="bf16",
                metadata=(("attention_traffic_plan", tp0),))
    m1 = OpSpec("l0.m1", "attention", "prefill", 0, 0, ("r1",), (4, 32, 8, 64), (4, 32, 8, 64),
                (4, 32, 8, 64), (4, 32, 8, 64), 1, 1, 512, 512, 64, recipe="mla1", dtype="bf16",
                metadata=(("attention_traffic_plan", tp1),))
    ops = [m0, m1]
    views = (RequestView("r0", 4, 12, False, "prefill"), RequestView("r1", 4, 28, False, "prefill"))
    runtime = SimpleNamespace(kernels={"families": {}, "recipes": {}}, metadata=())
    batch_general_mla_ops(ops, ["l0.m0", "l0.m1"], views=views, prefix="l0", runtime=runtime, policy=None)
    btp = dict(ops[0].metadata)["attention_traffic_plan"]
    assert btp["cert_hbm_read_bytes"] == 256.0 <= btp["hbm_read_bytes"] == 768.0

    for bad in (
        {"heads": 16, "keys": 8, "kv_row_bytes": 64, "tensor_version": True},
        {"heads": 16, "keys": 8, "kv_row_bytes": 64, "selection_identities": (("kv", 0, 0),)},
        {"heads": 16, "keys": 8, "kv_row_bytes": 64, "kv_residency": "unknown_tier"},
        {"heads": 16, "keys": 32, "kv_row_bytes": 64, "block_size": 16, "block_table": ((0,),)},
    ):
        with pytest.raises(ModelingError):
            build(_latent_op(bad), geom)


def _kv_access(
    base_byte: int,
    row_bytes: int,
    *,
    rows: int = 1,
    version: int = 0,
    direction: str = "read",
    pipe: str = "mte2_aic",
    alloc_id: str = "kv",
    lifetime: str = "s",
) -> MemoryAccessPattern:
    return MemoryAccessPattern(
        tensor_id=alloc_id,
        version=version,
        die=0,
        owner=0,
        direction=direction,
        pipe=pipe,
        logical_bytes=rows * row_bytes,
        runs=AddressRunPlan((AddressRun(base_byte, rows, row_bytes, row_bytes),), sector_bytes=32),
        reuse_key=ReuseKey(0, alloc_id, version, lifetime),
    )


def test_admission_view_address_run_residency_and_write_allocate():
    """build() intersects exact address runs against AdmissionMemoryView across full, partial, disjoint, version, and write-allocate cases."""
    l2_bytes = 1024 * 1024
    full_row = 1152
    half_row = 576
    disjoint_base = 2304
    base = {"keys": 1, "kv_row_bytes": full_row, "alloc_id": "kv", "tensor_version": 0, "rank": 0, "lifetime": "s"}

    # 1. Full overlap: [0, 1152) resident, [0, 1152) requested -> 0 HBM reads.
    full_view = AdmissionMemoryView({0: l2_bytes})
    full_view.admit_access(_kv_access(0, full_row))
    assert full_view.preview_access(_kv_access(0, full_row)) == (full_row, 0)
    full_single = build(_latent_op({**base, "heads": 16, "kv_base_byte": 0}),
                        _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=full_view))
    fsm = full_single.metadata["generic_latent_attention"]
    assert (fsm["kv_hbm_read_bytes"], fsm["cert_kv_hbm_read_bytes"], fsm["kv_l2_hit_bytes"]) == (0.0, 0.0, float(full_row))
    assert fsm["kv_residencies"] == ("l2_warm",)
    full_two = build(_latent_op({**base, "heads": 128, "kv_base_byte": 0}),
                     _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=full_view))
    ftm = full_two.metadata["generic_latent_attention"]
    assert (ftm["kv_hbm_read_bytes"], ftm["cert_kv_hbm_read_bytes"], ftm["kv_l2_hit_bytes"]) == (0.0, 0.0, float(2 * full_row))

    # 2. Partial overlap: [0, 576) resident, [0, 1152) requested -> uncovered [576, 1152) billed once in cert and per owner in HBM.
    part_view = AdmissionMemoryView({0: l2_bytes})
    part_view.admit_access(_kv_access(0, half_row))
    assert part_view.preview_access(_kv_access(0, full_row)) == (half_row, half_row)
    part_single = build(_latent_op({**base, "heads": 16, "kv_base_byte": 0}),
                        _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=part_view))
    psm = part_single.metadata["generic_latent_attention"]
    assert (psm["kv_hbm_read_bytes"], psm["cert_kv_hbm_read_bytes"], psm["kv_l2_hit_bytes"]) == (
        float(half_row), float(half_row), float(half_row),
    )
    assert psm["kv_residencies"] == ("partial_l2_warm",)
    assert psm["residency_basis"] == "mixed_backing_residency_reconciled"

    part_two_op = _latent_op({**base, "heads": 128, "kv_base_byte": 0})
    part_two = build(part_two_op, _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=part_view))
    ptm = part_two.metadata["generic_latent_attention"]
    assert (ptm["head_owners_per_sequence"], ptm["cert_kv_hbm_read_bytes"],
            ptm["kv_hbm_read_bytes"], ptm["kv_l2_hit_bytes"]) == (
        (2,), float(half_row), float(2 * half_row), float(2 * half_row),
    )
    st_pt = _stage_totals(part_two.program(_ctx(part_two_op)))
    assert st_pt["hbm"] == pytest.approx(part_two.work.resources["hbm"])
    assert st_pt["mte2"] == pytest.approx(part_two.work.resources["mte2"])

    part_shared = build(_latent_op({**base, "heads": 128, "kv_base_byte": 0, "resident": True}),
                        _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=part_view)).metadata["generic_latent_attention"]
    assert (part_shared["cert_kv_hbm_read_bytes"], part_shared["kv_hbm_read_bytes"],
            part_shared["kv_l2_hit_bytes"]) == (float(half_row), float(half_row), float(3 * half_row))

    # 3. Disjoint addresses under identical (die, alloc_id, version, lifetime): full miss matching preview_access.
    assert full_view.preview_access(_kv_access(disjoint_base, full_row)) == (0, full_row)
    disj_single = build(_latent_op({**base, "heads": 16, "kv_base_byte": disjoint_base}),
                        _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=full_view)).metadata["generic_latent_attention"]
    assert (disj_single["kv_hbm_read_bytes"], disj_single["cert_kv_hbm_read_bytes"],
            disj_single["kv_l2_hit_bytes"]) == (float(full_row), float(full_row), 0.0)
    assert disj_single["kv_residencies"] == ("hbm_cold",)
    disj_two = build(_latent_op({**base, "heads": 128, "kv_base_byte": disjoint_base}),
                     _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=full_view)).metadata["generic_latent_attention"]
    assert (disj_two["cert_kv_hbm_read_bytes"], disj_two["kv_hbm_read_bytes"],
            disj_two["kv_l2_hit_bytes"]) == (float(full_row), float(2 * full_row), 0.0)

    # 4. Version change at same address [0, 1152): version 0 resident, version 1 requested -> full miss.
    assert full_view.preview_access(_kv_access(0, full_row, version=1)) == (0, full_row)
    ver_single = build(_latent_op({**base, "heads": 16, "kv_base_byte": 0, "tensor_version": 1}),
                       _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=full_view)).metadata["generic_latent_attention"]
    assert (ver_single["kv_hbm_read_bytes"], ver_single["cert_kv_hbm_read_bytes"],
            ver_single["kv_l2_hit_bytes"]) == (float(full_row), float(full_row), 0.0)
    ver_two = build(_latent_op({**base, "heads": 128, "kv_base_byte": 0, "tensor_version": 1}),
                    _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=full_view)).metadata["generic_latent_attention"]
    assert (ver_two["cert_kv_hbm_read_bytes"], ver_two["kv_hbm_read_bytes"]) == (float(full_row), float(2 * full_row))

    # 5. Write-allocation eligibility: non-private write is unreadable when write_allocate=False, warm when True.
    no_wa_view = AdmissionMemoryView({0: l2_bytes}, write_allocate=False)
    no_wa_view.admit_access(_kv_access(0, full_row, direction="write", pipe="mte3"))
    assert no_wa_view.preview_access(_kv_access(0, full_row)) == (0, full_row)
    no_wa_m = build(_latent_op({**base, "heads": 16, "kv_base_byte": 0}),
                    _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=no_wa_view)).metadata["generic_latent_attention"]
    assert (no_wa_m["kv_hbm_read_bytes"], no_wa_m["cert_kv_hbm_read_bytes"]) == (float(full_row), float(full_row))

    wa_view = AdmissionMemoryView({0: l2_bytes}, write_allocate=True)
    wa_view.admit_access(_kv_access(0, full_row, direction="write", pipe="mte3"))
    assert wa_view.preview_access(_kv_access(0, full_row)) == (full_row, 0)
    wa_m = build(_latent_op({**base, "heads": 16, "kv_base_byte": 0}),
                 _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=wa_view)).metadata["generic_latent_attention"]
    assert (wa_m["kv_hbm_read_bytes"], wa_m["cert_kv_hbm_read_bytes"]) == (0.0, 0.0)


def test_batched_admission_view_address_run_residency_cases():
    """batch_ops() and batched build() reconcile full overlap, partial overlap, disjoint addresses, and version changes."""
    l2_bytes = 1024 * 1024
    full_row = 1152
    half_row = 576
    disjoint_base = 2304
    views = (
        RequestView("r0", q_len=1, context=0, samples=True, phase="decode"),
        RequestView("r1", q_len=1, context=0, samples=True, phase="decode"),
    )

    def _runtime(admission: AdmissionMemoryView | None = None):
        return SimpleNamespace(
            parallel=ParallelSpec(), kernels={"families": {}, "recipes": {}},
            attention_policy={"fused_batch": True}, l2_capacity_bytes=l2_bytes,
            admission_memory_view=admission,
        )

    base = {"heads": 128, "query_rows": 1, "keys": 1, "qk_dim": 576, "latent_dim": 512,
            "kv_row_bytes": full_row, "alloc_id": "kv", "tensor_version": 0, "rank": 0, "lifetime": "s"}

    # 1. Full overlap batched: [0, 1152) resident, both requests read [0, 1152) -> 0 HBM in batch_ops and build.
    full_view = AdmissionMemoryView({0: l2_bytes})
    full_view.admit_access(_kv_access(0, full_row))
    ops_full = [
        _latent_op({**base, "kv_base_byte": 0}, op_id="l0.f0", request_id="r0"),
        _latent_op({**base, "kv_base_byte": 0}, op_id="l0.f1", request_id="r1"),
    ]
    assert batch_ops(ops_full, ["l0.f0", "l0.f1"], runtime=_runtime(full_view), views=views, prefix="l0") == ["l0.latent_attention_batch"]
    fs = dict(ops_full[0].metadata)["latent_attention_schedule"]
    assert (fs["kv_hbm_read_bytes"], fs["cert_kv_hbm_read_bytes"]) == (0.0, 0.0)
    fm = build(ops_full[0], _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=full_view)).metadata["generic_latent_attention"]
    assert (fm["kv_hbm_read_bytes"], fm["cert_kv_hbm_read_bytes"], fm["kv_l2_hit_bytes"]) == (0.0, 0.0, float(4 * full_row))
    assert fm["kv_residencies"] == ("l2_warm", "l2_warm")

    # 2. Partial overlap batched: [0, 576) resident, both requests read [0, 1152) -> uncovered [576, 1152) billed once in cert, per owner in HBM.
    part_view = AdmissionMemoryView({0: l2_bytes})
    part_view.admit_access(_kv_access(0, half_row))
    ops_part = [
        _latent_op({**base, "kv_base_byte": 0}, op_id="l0.p0", request_id="r0"),
        _latent_op({**base, "kv_base_byte": 0}, op_id="l0.p1", request_id="r1"),
    ]
    assert batch_ops(ops_part, ["l0.p0", "l0.p1"], runtime=_runtime(part_view), views=views, prefix="l0") == ["l0.latent_attention_batch"]
    ps = dict(ops_part[0].metadata)["latent_attention_schedule"]
    assert (ps["cert_kv_hbm_read_bytes"], ps["kv_hbm_read_bytes"], ps["kv_l2_hit_bytes"]) == (
        float(half_row), float(2 * half_row), float(2 * half_row),
    )
    pp = build(ops_part[0], _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=part_view))
    pm = pp.metadata["generic_latent_attention"]
    assert (pm["cert_kv_hbm_read_bytes"], pm["kv_hbm_read_bytes"], pm["kv_l2_hit_bytes"]) == (
        float(half_row), float(4 * half_row), float(4 * half_row),
    )
    assert pm["kv_residencies"] == ("partial_l2_warm", "partial_l2_warm")
    st_p = _stage_totals(pp.program(_ctx(ops_part[0], cores=1)))
    assert st_p["hbm"] == pytest.approx(pp.work.resources["hbm"])
    assert st_p["mte2"] == pytest.approx(pp.work.resources["mte2"])

    # 3. Disjoint addresses batched: [0, 1152) resident; req0 reads [0, 1152) warm, req1 reads [2304, 3456) cold.
    # Also verify runtime without admission_memory_view still defers residency to build(geom.admission_memory_view).
    ops_disj = [
        _latent_op({**base, "kv_base_byte": 0}, op_id="l0.d0", request_id="r0"),
        _latent_op({**base, "kv_base_byte": disjoint_base}, op_id="l0.d1", request_id="r1"),
    ]
    assert batch_ops(ops_disj, ["l0.d0", "l0.d1"], runtime=_runtime(None), views=views, prefix="l0") == ["l0.latent_attention_batch"]
    assert "kv_residencies" not in dict(ops_disj[0].metadata)["latent_attention_schedule"]
    dp = build(ops_disj[0], _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=full_view))
    dm = dp.metadata["generic_latent_attention"]
    assert dm["kv_residencies"] == ("l2_warm", "hbm_cold")
    assert (dm["cert_kv_hbm_read_bytes"], dm["kv_hbm_read_bytes"], dm["kv_l2_hit_bytes"]) == (
        float(full_row), float(2 * full_row), float(2 * full_row),
    )
    st_d = _stage_totals(dp.program(_ctx(ops_disj[0], cores=1)))
    assert st_d["hbm"] == pytest.approx(dp.work.resources["hbm"])
    assert st_d["mte2"] == pytest.approx(dp.work.resources["mte2"])

    ops_disj_live = [
        _latent_op({**base, "kv_base_byte": disjoint_base}, op_id="l0.dl0", request_id="r0"),
        _latent_op({**base, "kv_base_byte": 2 * disjoint_base}, op_id="l0.dl1", request_id="r1"),
    ]
    assert batch_ops(ops_disj_live, ["l0.dl0", "l0.dl1"], runtime=_runtime(full_view), views=views, prefix="l0") == ["l0.latent_attention_batch"]
    dls = dict(ops_disj_live[0].metadata)["latent_attention_schedule"]
    assert (dls["cert_kv_hbm_read_bytes"], dls["kv_hbm_read_bytes"], dls["kv_l2_hit_bytes"]) == (
        float(2 * full_row), float(2 * full_row), 0.0,
    )

    # 4. Version change batched: [0, 1152) resident at version 0; req0 uses version 0 (warm), req1 uses version 1 (full miss).
    ops_ver = [
        _latent_op({**base, "kv_base_byte": 0, "tensor_version": 0}, op_id="l0.v0", request_id="r0"),
        _latent_op({**base, "kv_base_byte": 0, "tensor_version": 1}, op_id="l0.v1", request_id="r1"),
    ]
    assert batch_ops(ops_ver, ["l0.v0", "l0.v1"], runtime=_runtime(full_view), views=views, prefix="l0") == ["l0.latent_attention_batch"]
    vs = dict(ops_ver[0].metadata)["latent_attention_schedule"]
    assert (vs["cert_kv_hbm_read_bytes"], vs["kv_hbm_read_bytes"], vs["kv_l2_hit_bytes"]) == (
        float(full_row), float(full_row), float(full_row),
    )
    vm = build(ops_ver[0], _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=full_view)).metadata["generic_latent_attention"]
    assert vm["kv_residencies"] == ("l2_warm", "hbm_cold")
    assert (vm["cert_kv_hbm_read_bytes"], vm["kv_hbm_read_bytes"], vm["kv_l2_hit_bytes"]) == (
        float(full_row), float(2 * full_row), float(2 * full_row),
    )

    # Mixed explicit + unspecified residency preserves None so build() still consults AdmissionMemoryView for req1.
    ops_mix = [
        _latent_op({**base, "kv_base_byte": disjoint_base, "kv_residency": "l2_warm"}, op_id="l0.m0", request_id="r0"),
        _latent_op({**base, "kv_base_byte": 0}, op_id="l0.m1", request_id="r1"),
    ]
    assert batch_ops(ops_mix, ["l0.m0", "l0.m1"], runtime=_runtime(None), views=views, prefix="l0") == ["l0.latent_attention_batch"]
    assert dict(ops_mix[0].metadata)["latent_attention_schedule"]["kv_residencies"] == ("l2_warm", None)
    mm = build(ops_mix[0], _geom(ub_bytes=163840, l2_bytes=l2_bytes, admission=full_view)).metadata["generic_latent_attention"]
    assert mm["kv_residencies"] == ("l2_warm", "l2_warm")
    assert (mm["kv_hbm_read_bytes"], mm["cert_kv_hbm_read_bytes"]) == (0.0, 0.0)


def test_smooth_knee_admission_preview_single_and_batched():
    """Smooth-knee spill uses AdmissionMemoryView.preview_access in both build() and batch_ops()."""
    cap = 1 << 20
    row = 1152
    view = AdmissionMemoryView({0: cap}, smooth_knee=True)
    view.admit_access(_kv_access(0, 3 * cap // 2))
    hit, miss = view.preview_access(_kv_access(0, row))
    assert (hit, miss) == (576, 576)

    # Single request (1 head owner): realized split matches preview_access; cold-union cert stays 0.
    base = {"keys": 1, "kv_row_bytes": row, "alloc_id": "kv", "tensor_version": 0, "rank": 0, "lifetime": "s"}
    geom = _geom(ub_bytes=163840, l2_bytes=cap, admission=view)
    s_op = _latent_op({**base, "heads": 16})
    s_plan = build(s_op, geom)
    sm = s_plan.metadata["generic_latent_attention"]
    assert (sm["kv_l2_hit_bytes"], sm["kv_hbm_read_bytes"], sm["cert_kv_hbm_read_bytes"]) == (576.0, 576.0, 0.0)
    st_s = _stage_totals(s_plan.program(_ctx(s_op)))
    assert st_s["hbm"] == pytest.approx(s_plan.work.resources["hbm"])
    assert st_s["mte2"] == pytest.approx(s_plan.work.resources["mte2"])

    # 2 AIC head owners: unshared bills per-owner miss; proven resident=True counts first miss once.
    m_unshared = build(_latent_op({**base, "heads": 128}), geom).metadata["generic_latent_attention"]
    assert (m_unshared["kv_l2_hit_bytes"], m_unshared["kv_hbm_read_bytes"],
            m_unshared["cert_kv_hbm_read_bytes"]) == (1152.0, 1152.0, 0.0)
    m_shared = build(_latent_op({**base, "heads": 128, "resident": True}), geom).metadata["generic_latent_attention"]
    assert (m_shared["kv_l2_hit_bytes"], m_shared["kv_hbm_read_bytes"],
            m_shared["cert_kv_hbm_read_bytes"]) == (1728.0, 576.0, 0.0)

    # Batched path (batch_ops + build): repeated-owner, shared-reuse, and disjoint-address smooth spills.
    runtime = SimpleNamespace(
        parallel=ParallelSpec(), kernels={"families": {}, "recipes": {}},
        attention_policy={"fused_batch": True}, l2_capacity_bytes=cap, admission_memory_view=view,
    )
    views = (
        RequestView("r0", q_len=1, context=0, samples=True, phase="decode"),
        RequestView("r1", q_len=1, context=0, samples=True, phase="decode"),
    )
    for resident, base1, exp_batch, exp_build16, exp_build128 in (
        (False, 0, (1152.0, 1152.0), (1152.0, 1152.0), (2304.0, 2304.0)),
        (True, 0, (1728.0, 576.0), (1728.0, 576.0), (4032.0, 576.0)),
        (True, 2304, (1152.0, 1152.0), (1152.0, 1152.0), (3456.0, 1152.0)),
    ):
        for heads, exp_build in ((16, exp_build16), (128, exp_build128)):
            ops = [
                _latent_op({**base, "heads": heads, "resident": resident, "kv_base_byte": 0},
                           op_id="l0.s0", request_id="r0"),
                _latent_op({**base, "heads": heads, "resident": resident, "kv_base_byte": base1},
                           op_id="l0.s1", request_id="r1"),
            ]
            assert batch_ops(ops, ["l0.s0", "l0.s1"], runtime=runtime, views=views, prefix="l0") == [
                "l0.latent_attention_batch"
            ]
            bs = dict(ops[0].metadata)["latent_attention_schedule"]
            assert (bs["kv_l2_hit_bytes"], bs["kv_hbm_read_bytes"],
                    bs["cert_kv_hbm_read_bytes"]) == (*exp_batch, 0.0)
            bp = build(ops[0], geom)
            bm = bp.metadata["generic_latent_attention"]
            assert (bm["kv_l2_hit_bytes"], bm["kv_hbm_read_bytes"],
                    bm["cert_kv_hbm_read_bytes"]) == (*exp_build, 0.0)
            st_b = _stage_totals(bp.program(_ctx(ops[0], cores=1)))
            assert st_b["hbm"] == pytest.approx(bp.work.resources["hbm"])
            assert st_b["mte2"] == pytest.approx(bp.work.resources["mte2"])
