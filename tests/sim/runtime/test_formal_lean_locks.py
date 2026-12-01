# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Differential locks for the seven Lean specification modules.

[Role] Audit the formal kernel and compare its theorem domains with live simulation.
[Invariants] The source audit allows no proof escapes. Seeded oracles use exact
  arithmetic where the formal contracts do.
[Timeouts & Locks] Seeded trials and a bounded Lean check when available.
[Side-Effect Policy] Analytical replay and a temporary Lean parity fixture.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import math
from os import environ
from pathlib import Path
import random
import re
from shutil import which
from statistics import median
from types import SimpleNamespace

import pytest

from _support.axes import REPRESENTATIVE_SKUS
from mindie_agent.sim.api import optimize_ladder
from mindie_agent.sim.catalog.cache_pools import LINEAR_ATTENTION_KINDS as POOL_LINEAR_KINDS
from mindie_agent.sim.catalog.expert_slots import expert_slot_plan, routed_expert_weight_terms
from mindie_agent.sim.catalog.ops import gemm_op
from mindie_agent.sim.catalog.projection_placement import (
    ROLE_ATTENTION_OUTPUT, ROLE_LINEAR_INPUT, ROLE_LOGITS, placed_weight_shape,
)
from mindie_agent.sim.catalog.speculative_state import (
    LINEAR_ATTENTION_KINDS as SPEC_LINEAR_KINDS, MODE_CHECKPOINT, MODE_REPLAY, MODE_SINGLE,
    record_head_bytes, speculative_state_plan,
)
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.catalog.weight_terms import WeightTerm, _ceil_div, _sharded_shape, term_bytes
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.optimization import (
    BilinearContractionSpec, DagEdge, EventDagSpec,
    FarkasCertificate, OptimalityCertificate, ResourceChoiceProgram, TensorRangeObligation,
    build_dual_inputs_from_scenario, certify_lower_bound, check_farkas_dual,
    check_optimality_certificate, eval_checked_path,
    solve_checked_critical_path, solve_farkas_dual,
)
from mindie_agent.sim.rewrite.reload_bounds import (
    build_surplus_coupling_sites, direct_mac_pebble_reload_bound, verify_epoch_trace,
)
from mindie_agent.sim.prediction.collectives.startup import resolve_collective_startup, validate_steps
from mindie_agent.sim.prediction.network.peaks import extract_hardware_peaks
from mindie_agent.sim.prediction.operators.moe_routing.expert_slot_work import physical_slot_work
from mindie_agent.sim.prediction.network.exposed_breakdown import (
    ExposedClocks, advance_clocks, finish_breakdown, join_clocks as prod_join_clocks, roofline_clocks,
)
from mindie_agent.sim.prediction.fusion.graph import OpNode, TensorValue, TypedGraph
from mindie_agent.sim.prediction.sharding.local_tp import lower_local_projection_tp
from mindie_agent.sim.prediction.operators.recurrent.recover_ssm_commit import bind_recover_ssm_commits
from mindie_agent.sim.prediction.operators.recurrent.recover_ssm_work import FP32_RECORD_BYTES, emit_commit_op, gdn_record_head_bytes
from mindie_agent.sim.prediction.network.roofline_graph import (
    PhysicalWorkGraph, PhysicalWorkNode, RooflineTargets, critical_path_roofline,
)
from mindie_agent.sim.prediction.runtime.contracts import (
    AllocationBinding, AllocationKey, BackingKey, EventKey, OccurrenceKey, PoolKey,
)
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.prediction.runtime.engine import Engine, Resource
from mindie_agent.sim.prediction.runtime.ledger import Ledger, normalise_ranges, ranges_bytes
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.execution.weight_prefetch import PrefetchDecision, PrefetchPhysics, apply_to_work, plan_prefetch
from mindie_agent.sim.rewrite import CollectiveTransform, Edit, OpRef, ScenarioRequest, finalize_plan, prepare_scenario
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import RequestView
REPO_ROOT = Path(__file__).resolve().parents[3]
SIM_SRC_ROOT = REPO_ROOT / "src" if (REPO_ROOT / "mindie_agent" / "sim").is_dir() else REPO_ROOT
FORMAL_DIR = REPO_ROOT / "formal"
if (REPO_ROOT / "scripts" / "check_lean_no_sorry.py").is_file():
    from scripts.check_lean_no_sorry import FORBIDDEN_RE, strip_lean_comments_and_strings
else:
    FORBIDDEN_RE = None  # type: ignore[assignment]
    strip_lean_comments_and_strings = None  # type: ignore[assignment]

pytestmark = pytest.mark.tier0

_SKIP_NO_FORMAL = pytest.mark.skipif(
    not FORMAL_DIR.is_dir() or strip_lean_comments_and_strings is None,
    reason="stripped Tier-3 formal/ Lean proofs and scripts/check_lean_no_sorry.py",
)
EXPECTED_LEAN_MODULES = (
    "FourClock.lean", "PrefetchAndLedger.lean", "ShardingAndLayout.lean",
    "RecoverSSM.lean", "AllToAllRounds.lean", "RooflineAndMesh.lean", "OptimalityCertificate.lean",
)
SEED = 20261115
TRIALS = 250
ELAN_HOME = Path("/tmp/elan-mindie-s3b")
ELAN_LEAN = ELAN_HOME / "bin" / "lean"
LEAN = which("lean") or (str(ELAN_LEAN) if ELAN_LEAN.is_file() else None)

@_SKIP_NO_FORMAL
def test_formal_kernel_structure_and_zero_sorry_audit() -> None:
    umbrella, axiom_check = (strip_lean_comments_and_strings((FORMAL_DIR / name).read_text())
                             for name in ("MindIESimSpec.lean", "AxiomCheck.lean"))
    assert "import MindIESimSpec" in axiom_check
    for name in ("physical_ideal_le_predicted", "kMesh_capacity_partition"):
        assert f"#print axioms MindIESimSpec.RooflineAndMesh.{name}\n" in axiom_check
    for name in ("farkas_dual_le_any_feasible_schedule", "epoch_bilinear_pair_cap", "capacity_reload_trace_bound",
                 "max_plus_critical_path_bound", "certified_ladder_chain"):
        assert f"#print axioms MindIESimSpec.OptimalityCertificate.{name}\n" in axiom_check

    theorem_re = re.compile(r"\btheorem\s+[A-Za-z0-9_']+")
    spec_dir = FORMAL_DIR / "MindIESimSpec"
    assert sorted(p.name for p in spec_dir.glob("*.lean")) == sorted(EXPECTED_LEAN_MODULES)

    for mod_name in EXPECTED_LEAN_MODULES:
        stem = mod_name[:-5]
        assert f"import MindIESimSpec.{stem}" in umbrella
        assert f"#print axioms MindIESimSpec.{stem}." in axiom_check
        cleaned = strip_lean_comments_and_strings((spec_dir / mod_name).read_text())
        assert not FORBIDDEN_RE.search(cleaned), f"forbidden token in {mod_name}"
        count = len(theorem_re.findall(cleaned))
        assert count >= 4, f"expected >=4 theorems in {mod_name}, found {count}"

    kernel = strip_lean_comments_and_strings((spec_dir / "OptimalityCertificate.lean").read_text())
    for name in ("checkDagAcyclic", "evalCheckedPath"):
        assert re.search(rf"\bdef {name}\b", kernel)
    for name in ("max_plus_critical_path_bound", "certified_ladder_chain"):
        assert re.search(rf"\btheorem {name}\b", kernel)
    for lean_path in sorted(FORMAL_DIR.glob("*.lean")):
        cleaned = strip_lean_comments_and_strings(lean_path.read_text(encoding="utf-8"))
        assert not FORBIDDEN_RE.search(cleaned), f"forbidden token in {lean_path}"

def test_four_clock_max_plus_conservation_and_order_invariance() -> None:
    def _rc(c: float = 0.0, v: float = 0.0, m: float = 0.0, n: float = 0.0) -> ExposedClocks:
        return roofline_clocks(cube_ms=c, vector_ms=v, memory_ms=m, communication_ms=n)

    branch_a = advance_clocks([_rc(c=2.0)], _rc(n=8.0))
    branch_b = advance_clocks([_rc(c=5.0)], _rc(m=3.0))
    assert branch_a.all_ms > branch_b.all_ms
    assert branch_b.without_communication_ms > branch_a.without_communication_ms
    joined = prod_join_clocks([branch_a, branch_b])
    rep = finish_breakdown(joined, duration_ms=joined.all_ms, boundary="device_step")
    ms = rep["exposed_breakdown_ms"]
    assert (ms["cube"], ms["vector"], ms["memory"], ms["communication"]) == (5.0, 0.0, 3.0, 2.0)

    rng = random.Random(SEED)
    for _ in range(TRIALS):
        c_hid = float(rng.randint(0, 500))
        m_hid = float(rng.randint(0, int(c_hid)))
        hidden = finish_breakdown(
            _rc(c=c_hid, m=m_hid), duration_ms=c_hid, boundary="device_step",
        )["exposed_breakdown_ms"]
        assert (hidden["cube"], hidden["vector"], hidden["memory"], hidden["communication"]) == (
            c_hid, 0.0, 0.0, 0.0,
        )
        durs = [
            roofline_clocks(
                cube_ms=float(rng.randint(0, 80)), vector_ms=float(rng.randint(0, 80)),
                memory_ms=float(rng.randint(0, 80)), communication_ms=float(rng.randint(0, 80)),
            )
            for _ in range(12)
        ]
        clocks_a: list[ExposedClocks] = []
        clocks_b: list[ExposedClocks] = []
        for node in range(12):
            preds = rng.sample(range(node), rng.randint(1, min(4, node))) if node else []
            perm = list(preds)
            rng.shuffle(perm)
            ca = advance_clocks([clocks_a[p] for p in preds], durs[node])
            cb = advance_clocks([clocks_b[p] for p in perm], durs[node])
            assert ca == cb
            assert 0.0 <= ca.cube_ms <= ca.compute_ms <= ca.without_communication_ms <= ca.all_ms
            clocks_a.append(ca)
            clocks_b.append(cb)
        terminal = prod_join_clocks(clocks_a)
        done = finish_breakdown(terminal, duration_ms=terminal.all_ms, boundary="device_step")
        buckets = done["exposed_breakdown_ms"]
        assert all(v >= 0.0 for v in buckets.values())
        assert sum(buckets.values()) == pytest.approx(terminal.all_ms, abs=1e-9)
        if terminal.all_ms > 0.0:
            assert abs(math.fsum(done["exposed_breakdown_pct"].values()) - 100.0) <= 1e-9

def test_prefetch_byte_conservation_and_half_open_interval_ledger() -> None:
    state = SimpleNamespace(uid="rt-lock", capacity_domains={})
    pool = PoolKey(physical_domain="dom0", rank=0, tier="hbm", name="workspace")
    Ledger.ensure_domain(state, "dom0", capacities={pool: 512.0})
    shared_backing = BackingKey(physical_domain="dom0", rank=0, tier="hbm", storage_id="buf0", generation=0)
    occ = OccurrenceKey(runtime_uid="rt-lock", launch=0)
    k1 = AllocationKey(occurrence=occ, scope_kind="op", scope_ordinal=0, symbol=1, generation=0)
    k2 = AllocationKey(occurrence=occ, scope_kind="op", scope_ordinal=1, symbol=2, generation=0)
    ev1 = SimpleNamespace(key=EventKey(runtime_uid="rt-lock", sequence=1), done=True, time=1.0)
    ev2 = SimpleNamespace(key=EventKey(runtime_uid="rt-lock", sequence=2), done=True, time=2.0)

    g1 = Ledger.try_acquire(
        state, (AllocationBinding(key=k1, pool=pool, amount=64.0, backing=shared_backing, byte_ranges=((0, 64),)),),
        holder="op1", at=ev1,
    )
    assert g1.granted and Ledger.usage(state)["dom0"][pool] == 64.0 and Ledger.peaks(state)["dom0"][pool] == 64.0
    rel1 = Ledger.release(state, k1, after=ev1)
    assert rel1.released and Ledger.usage(state)["dom0"][pool] == 0.0

    g2 = Ledger.try_acquire(
        state, (AllocationBinding(key=k2, pool=pool, amount=96.0, backing=shared_backing, byte_ranges=((0, 96),)),),
        holder="op2", at=ev2,
    )
    assert g2.granted and Ledger.usage(state)["dom0"][pool] == 96.0
    assert Ledger.peaks(state)["dom0"][pool] == 96.0  # Disjoint reuse: peak is 96B, never 160B.
    assert Ledger.release(state, k2, after=ev2).released and Ledger.usage(state)["dom0"][pool] == 0.0

    k_static = AllocationKey(occurrence=occ, scope_kind="static", scope_ordinal=0, symbol=3, generation=0)
    k_tr = AllocationKey(occurrence=occ, scope_kind="op", scope_ordinal=2, symbol=4, generation=0)
    b_static = BackingKey(physical_domain="dom0", rank=0, tier="hbm", storage_id="static0", generation=0)
    assert Ledger.try_acquire(
        state,
        (
            AllocationBinding(key=k_static, pool=pool, amount=128.0, backing=b_static, byte_ranges=((0, 128),)),
            AllocationBinding(key=k_tr, pool=pool, amount=64.0, backing=shared_backing, byte_ranges=((0, 64),)),
        ),
        holder="step", at=ev2,
    ).granted
    assert Ledger.usage(state)["dom0"][pool] == 192.0 and Ledger.peaks(state)["dom0"][pool] == 192.0
    assert Ledger.release(state, k_tr, after=ev2).released
    assert Ledger.usage(state)["dom0"][pool] == 128.0
    assert ranges_bytes(normalise_ranges([(0, 128), (0, 64)])) == 128

    graph = TypedGraph(
        rows=16,
        values={
            "x": TensorValue("x", "bf16", (16, 128), role="activation"),
            "w": TensorValue("w", "bf16", (128, 128), role="weight", sharded=True),
            "y": TensorValue("y", "bf16", (16, 128), role="output", producer="gemm"),
        },
        ops={
            "gemm": OpNode(
                op_id="gemm", kind="matmul", resource="cube",
                inputs=("x", "w"), outputs=("y",), work=(("hbm", 32768.0),),
            ),
        },
    )
    physics = PrefetchPhysics(hbm_bytes_per_ms=1e7, onchip_bytes_per_ms=4e7, capacity_bytes=32768, alignment=256)
    prev_prefetched = -1
    for free_cap in (0, 4096, 16384, 32768):
        dec = plan_prefetch(
            graph, "gemm", window_ms=1.0, foreground_hbm_bytes=0.0,
            physics=physics, capacity_bytes=32768, resident_bytes=32768 - free_cap,
        )
        assert dec.conserved and dec.bytes_prefetched + dec.hbm_read_bytes == dec.weight_bytes == 32768
        assert 0 <= dec.bytes_prefetched <= free_cap
        assert dec.bytes_prefetched >= prev_prefetched
        prev_prefetched = dec.bytes_prefetched
        if dec.allowed:
            updated = dict(apply_to_work((("hbm", 32768.0),), dec))
            assert updated["hbm"] + updated["mte1"] == pytest.approx(32768.0)

    rng = random.Random(SEED + 1)
    for _ in range(TRIALS):
        w = rng.randint(0, 1_000_000)
        c_free = rng.randint(-200_000, 1_200_000)
        p = 0 if c_free <= 0 else min(w, c_free)
        dec = PrefetchDecision(
            "op", ("w0",), w, p, 0, w, 0, 1.0, 1e9, 0.0, False, "init", (),
            hbm_rate_ms=100.0, onchip_rate_ms=400.0, alignment=1,
        ).settled(p)
        assert dec.conserved and dec.bytes_prefetched + dec.hbm_read_bytes == w

def test_sharding_ceil_div_fractal_nz_and_redundant_expert_slot_growth() -> None:
    def fractal_nz_bytes(d: int, n: int, c0: int, elem: int) -> int:
        return _ceil_div(d, c0) * _ceil_div(n, 16) * 16 * c0 * elem

    q_bf16 = QuantSpec("bf16")
    par_local = ParallelSpec(dp=4, tp=1, ep=4, o_proj_tp=4, linear_proj_tp=2, lm_head_tp=2)
    machine = parse_case(compose_case("qwen3-32b", REPRESENTATIVE_SKUS["a3"], tp=4, dp=1, ep=1, layers=1)).machine
    software = Software(parallel=par_local)
    for role, category, shard, rows, cols in (
        (ROLE_ATTENTION_OUTPUT, "mla.o", "in_tp", 128, 256),
        (ROLE_LINEAR_INPUT, "kda.q", "out_tp", 256, 128),
        (ROLE_LOGITS, "lm_head", "out_tp", 256, 128),
    ):
        term = WeightTerm(category, rows=rows, cols=cols, category=category, shard=shard, quant=q_bf16, placement_role=role)
        sh_r, sh_c, _ = _sharded_shape(term, par_local, node_ranks=4)
        pl_r, pl_c, _ = placed_weight_shape(term, par_local, node_ranks=4)
        assert (sh_r, sh_c) == (pl_r, pl_c)
        ledger_bytes = term_bytes(term, q_bf16, par_local, node_ranks=4)
        assert ledger_bytes == pytest.approx(fractal_nz_bytes(sh_r, sh_c, 16, 2))
        single_tok_op = gemm_op(
            op_id=f"op_{category}", deps=("x",), stage=0, layer=0, requests=("r0",),
            m=1, n=rows, k=cols, quant=q_bf16, category=category, phase="decode",
        )
        lowered = lower_local_projection_tp(
            (single_tok_op,), model=None, runtime=software, machine=machine,
            replica=0, cohort_views={}, scope="target",
        )
        gemm_node = next(op for op in lowered if op.family in {"gemm", "output_projection", "qkv_projection", "logits", "projection"})
        _m_loc, n_loc, k_loc = gemm_node.local_shape
        frontend_cold_weight_bytes = fractal_nz_bytes(n_loc, k_loc, 16, 2)
        assert (n_loc, k_loc) == (sh_r, sh_c)
        assert ledger_bytes == pytest.approx(frontend_cold_weight_bytes)

    rng = random.Random(SEED + 2)
    for _ in range(TRIALS):
        a, b = rng.randint(0, 8192), rng.randint(1, 128)
        q = _ceil_div(a, b)
        assert a <= q * b < a + b and (a == 0 or q > 0)
        assert _ceil_div(b * (a // b), b) * b == b * (a // b)
        d = rng.randint(1, 512)
        n = rng.randint(1, 16) * 16 + rng.randint(0, 15)
        elem = rng.choice((1, 2))
        c0 = 32 // elem
        assert fractal_nz_bytes(d, n, c0, elem) >= d * n * elem
        d_al, n_al = _ceil_div(d, c0) * c0, _ceil_div(n, 16) * 16
        assert fractal_nz_bytes(d_al, n_al, c0, elem) == d_al * n_al * elem

        ep = rng.choice((2, 4, 8))
        e_routed = rng.randint(ep * 2, ep * 12)
        r_extra = rng.randint(1, max(1, min(3, e_routed - _ceil_div(e_routed, ep))))
        p_base = ParallelSpec(tp=ep, ep=ep, redundant_experts_per_rank=0)
        p_extra = ParallelSpec(tp=ep, ep=ep, redundant_experts_per_rank=r_extra)
        base_plan = expert_slot_plan(None, SimpleNamespace(num_experts=e_routed, index=0), p_base)
        extra_plan = expert_slot_plan(None, SimpleNamespace(num_experts=e_routed, index=0), p_extra)
        gate = WeightTerm("expert_gate", rows=64, cols=32, category="routed_expert",
                          shard="expert_gate_up", count=e_routed, quant=q_bf16)
        base_terms = routed_expert_weight_terms([gate], base_plan, ep_rank=0)
        extra_terms = routed_expert_weight_terms([gate], extra_plan, ep_rank=0)
        base_ledger = sum(term_bytes(t, q_bf16, p_base) for t in base_terms)
        extra_ledger = sum(term_bytes(t, q_bf16, p_extra) for t in extra_terms)
        assert extra_ledger > base_ledger
        incl = {e: 1.0 / e_routed for e in range(e_routed)}
        sat_base = physical_slot_work(slot_plan=base_plan, logical_inclusions=incl, global_tokens=10**9, packed_weight_bytes=64 * 32 * 2)
        sat_extra = physical_slot_work(slot_plan=extra_plan, logical_inclusions=incl, global_tokens=10**9, packed_weight_bytes=64 * 32 * 2)
        assert sat_extra.weight_read_bytes(0) == pytest.approx(extra_ledger)
        assert sat_base.weight_read_bytes(0) == pytest.approx(base_ledger)

def test_recover_ssm_commit_prefix_and_checkpoint_savings() -> None:
    expected_families = frozenset({"kda", "gdn", "mamba", "gla", "deltanet", "lightning", "retnet"})
    assert SPEC_LINEAR_KINDS == expected_families and POOL_LINEAR_KINDS == expected_families

    class _IntentBuilder:
        def __init__(self, layer_idx: int) -> None:
            self.plan = SimpleNamespace(scope="target", index=layer_idx)
            self.ops: list[OpSpec] = []

        def work(self, op_id, deps, shape, *, flops, vector, read, write, family, metadata):
            sh = tuple(shape)
            self.ops.append(OpSpec(
                op_id=op_id, family=family, phase="decode", stage=0, layer=self.plan.index,
                deps=tuple(deps), requests=(), semantic_shape=sh, local_shape=sh,
                padded_shape=sh, launch_shape=sh, flops=float(flops), vector_ops=float(vector),
                hbm_bytes=float(read + write), mte2_bytes=float(read), mte3_bytes=float(write),
                metadata=tuple(metadata),
            ))
            return op_id

    parallel = ParallelSpec(tp=1)
    heads, dk, dv = 16, 128, 128
    state_bytes = heads * dk * dv * FP32_RECORD_BYTES
    for idx, family in enumerate(sorted(expected_families)):
        plan = LayerPlan(
            index=idx, attention=family, ffn="dense", num_heads=heads, num_kv_heads=4,
            head_dim=dv, linear_heads=heads, linear_key_heads=heads, linear_value_heads=heads,
            linear_head_dim=dv, linear_key_head_dim=dk, conv_kernel=4,
            recurrent_state_elements=heads * dk * dv, conv_state_elements=heads * dv * 4,
        )
        single_off = speculative_state_plan(None, plan, parallel, query_tokens=1, recover_ssm=False, capacity_padded=True)
        single_on = speculative_state_plan(None, plan, parallel, query_tokens=1, recover_ssm=True, capacity_padded=True)
        assert single_off == single_on and single_on.mode == MODE_SINGLE and single_on.replay_bytes == 0

        ckpt = speculative_state_plan(None, plan, parallel, query_tokens=5, recover_ssm=False, capacity_padded=True)
        replay = speculative_state_plan(None, plan, parallel, query_tokens=5, recover_ssm=True, capacity_padded=True)
        expected_rec = ((dk + dv + 1) * FP32_RECORD_BYTES if family == "gdn" else dv * FP32_RECORD_BYTES + 2 * dk * 2)
        assert ckpt.mode == MODE_CHECKPOINT and ckpt.state_slots == 5
        assert replay.mode == MODE_REPLAY and replay.state_slots == 1
        assert replay.replay_bytes == pytest.approx(5 * heads * expected_rec)
        assert replay.total_bytes < ckpt.total_bytes
        record_size = gdn_record_head_bytes if family == "gdn" else record_head_bytes
        assert record_size(dk, dv) == expected_rec

        b_zero = _IntentBuilder(idx)
        assert emit_commit_op(
            b_zero, name=f"{family}_zero", deps=("v0",),
            views=(RequestView("r0", 1, 64, False, "decode"), RequestView("pad", 5, 64, False, "decode", padding=True)),
            heads=heads, dk=dk, dv=dv, state_dtype="fp32", attention_kind=family,
        ) is None
        commit_reads: dict[int, float] = {}
        for accepted in (2, 5):
            builder = _IntentBuilder(idx)
            view = RequestView("r0", 5, 64, False, "decode", draft_advanced_tokens=accepted)
            oid = emit_commit_op(
                builder, name=f"{family}_commit_{accepted}", deps=("verify0",),
                views=(view,), heads=heads, dk=dk, dv=dv, state_dtype="fp32", attention_kind=family,
            )
            assert oid is not None
            bound = bind_recover_ssm_commits(
                builder.ops, views=(view,), acceptance_events={"r0": "accept0"},
                state_bindings={f"layer{idx}": "base_state"},
                runtime=SimpleNamespace(mtp_acceptance_length=1.0, metadata=(("recover_ssm_readiness", "shipping"),)),
                machine=SimpleNamespace(arch_family="A5"),
            )
            op = bound[0]
            op_meta = dict(op.metadata)
            assert op_meta["recover_ssm_stage"] == "commit"
            assert op_meta["unique_record_read_bytes"] == pytest.approx(accepted * heads * expected_rec)
            expected_phys_rec = (
                accepted * heads * (op_meta["v_tiles"] * (dk + 1) + dv) * FP32_RECORD_BYTES
                if family == "gdn"
                else accepted * heads * (dv * FP32_RECORD_BYTES + op_meta["v_tiles"] * 2 * dk * 2)
            )
            assert op_meta["physical_tiled_record_read_bytes"] == pytest.approx(expected_phys_rec)
            assert op.mte2_bytes == pytest.approx(state_bytes + expected_phys_rec)
            assert op.mte3_bytes == pytest.approx(state_bytes)
            # Upstream-exact GDN & locked GA-09 KDA reverse accumulation: 2 * (u + 1) * E.
            assert op.vector_ops == pytest.approx(2 * (accepted + 1) * heads * dk * dv)
            commit_reads[accepted] = op.mte2_bytes
        assert commit_reads[2] < commit_reads[5]

def test_alltoall_round_scaling_and_step_bounds_against_collective_startup() -> None:
    log_128 = resolve_collective_startup(family="alltoallv", group_size=128, metadata={}, runtime_mode="log2", topology_protocols={})
    ring_128 = resolve_collective_startup(family="alltoallv", group_size=128, metadata={}, runtime_mode="ring", topology_protocols={})
    assert (log_128.startup_rounds, ring_128.startup_rounds) == (7, 127)
    assert log_128.peer_phases == ring_128.peer_phases == 127

    rng = random.Random(SEED + 4)
    for idx in range(TRIALS):
        g = [1, 2, 3, 4, 64, 128][idx] if idx < 6 else rng.randint(1, 4096)
        log_desc = resolve_collective_startup(family="alltoall", group_size=g, metadata={}, runtime_mode="log2", topology_protocols={})
        ring_desc = resolve_collective_startup(family="alltoall", group_size=g, metadata={}, runtime_mode="ring", topology_protocols={})
        lg = log_desc.startup_rounds
        assert g <= (1 << lg)
        if g <= 1:
            assert lg == 0 and ring_desc.startup_rounds == 0
            with pytest.raises(ModelingError):
                validate_steps(1, g)
        else:
            assert 1 <= lg <= g - 1 and ring_desc.startup_rounds == g - 1
            assert validate_steps(lg, g) == lg and validate_steps(1, g) == 1 and validate_steps(g - 1, g) == g - 1
            for bad in (g, 0, True):
                with pytest.raises(ModelingError):
                    validate_steps(bad, g)
        if g >= 4:
            assert lg < ring_desc.startup_rounds

def test_roofline_critical_path_monotonicity_and_direct_mesh_scaling() -> None:
    rng = random.Random(SEED + 5)
    for _ in range(TRIALS):
        n_nodes = rng.randint(2, 10)
        nodes = tuple(
            PhysicalWorkNode(
                node_id=f"n{idx}",
                cube_ms=float(rng.randint(0, 40)), vector_ms=float(rng.randint(0, 40)),
                hbm_ms=float(rng.randint(0, 40)), link_ms=float(rng.randint(0, 40)),
                predecessors=tuple(f"n{p}" for p in (rng.sample(range(idx), rng.randint(1, min(3, idx))) if idx else ())),
            )
            for idx in range(n_nodes)
        )
        graph = PhysicalWorkGraph(nodes=nodes)
        result = critical_path_roofline(graph, RooflineTargets())
        predicted = sum(max(n.cube_ms, n.vector_ms, n.hbm_ms, n.link_ms) for n in nodes)
        assert 0 <= result.physical_ideal_ms == result.target_duration_ms <= predicted

    for width in (2, 4, 8):
        case = compose_case("qwen3-32b", REPRESENTATIVE_SKUS["a5"], tp=width, dp=1, ep=1, layers=1)
        parsed = parse_case(case)
        peers = [link for link in parsed.machine.links if link.semantics == "per_pair"]
        assert peers
        b_peer = peers[0].capacity_bytes_per_ms * 1000
        assert extract_hardware_peaks(parsed)["link_peak_bytes_per_s"] == pytest.approx((width - 1) * b_peer)

def test_optimality_certificate_differential_zero_inversions() -> None:
    rng = random.Random(SEED + 6)
    solve_ms = []
    for trial in range(TRIALS):
        dimensions = rng.randint(1, 4)
        def work():
            return tuple(rng.randint(0, 50) for _ in range(dimensions))
        sites = tuple(tuple(work() for _ in range(rng.randint(2, 4))) for _ in range(rng.randint(1, 5)))
        zero = (0,) * dimensions
        program = (ResourceChoiceProgram(dimensions, zero, tuple((zero, *modes) for modes in sites))
                   if trial % 25 == 0 else ResourceChoiceProgram(dimensions, work(), sites))
        farkas, report = solve_farkas_dual(program)
        solve_ms.append(report.solve_ms)
        assert check_farkas_dual(program, farkas) is True
        if trial % 25 == 0:
            assert farkas.lower_bound_ns == report.lp_optimum_ns == 0
        mixtures = []
        for modes in program.site_modes:
            weights = [rng.randint(1, 8) for _ in modes]
            mixtures.append(tuple(Fraction(sum(a * b for a, b in zip(weights, column)), sum(weights))
                                  for column in zip(*modes)))
        mixture_wall_ns = max(map(sum, zip(program.global_work, *mixtures)))
        assert farkas.lower_bound_ns <= mixture_wall_ns, trial

        bits_a, bits_b = rng.choice((4, 8, 16)), rng.choice((4, 8, 16))
        capacity = rng.randint(128, 256)
        a = rng.randint(0, 8 * capacity // bits_a)
        b = (8 * capacity - a * bits_a) // bits_b
        assert 4 * bits_a * bits_b * a * b <= (8 * capacity) ** 2
        spec = BilinearContractionSpec("contract", 0, rng.randint(72, 96), rng.randint(72, 96),
                                       rng.randint(4, 8), bits_a, bits_b, 32, capacity, distinct_operands=True, address_injective_across_k=True)
        reload = direct_mac_pebble_reload_bound(spec)
        assert reload.eligible and reload.epochs > 1
        assert verify_epoch_trace(reload.epoch_accounts, reload.total_pairs) is True
        assert reload.total_pairs == spec.m * spec.n
        assert 0 < reload.min_io_bits <= spec.m * spec.n * (spec.k_red * (bits_a + bits_b) + 32)
        site, = build_surplus_coupling_sites({}, (reload,), alpha_rw=Fraction(1, 2))
        size = Fraction(reload.min_io_bytes)
        assert dict(site.modes) == {
            "mode_surplus_read": (("hbm_bus_r@d0", size), ("hbm_bus_w@d0", size / 2), ("mte2_total@d0", size)),
            "mode_surplus_write": (("hbm_bus_r@d0", size / 2), ("hbm_bus_w@d0", size), ("write_total@d0", size)),
        }

        quanta = tuple(rng.randint(1, 50) for _ in range(rng.randint(3, 9)))
        edges = [DagEdge(i, j, rng.randint(0, 20)) for j in range(1, len(quanta))
                 for i in range(j) if i == j - 1 or rng.random() < 0.4]
        rng.shuffle(edges)
        dag = EventDagSpec(quanta, tuple(edges))
        expected = []
        for j, quantum in enumerate(quanta):
            expected.append(quantum + max((expected[e.src] + e.wire_ns for e in edges if e.dst == j), default=0))
        path, sink, longest = solve_checked_critical_path(dag)
        assert eval_checked_path(dag, path, sink) == longest == max(expected)
        assert eval_checked_path(dag, (*path, len(edges)), sink) is None
        assert eval_checked_path(dag, (path[-1], path[-1]), sink) is None
        cert, _ = certify_lower_bound(program, dag)
        assert check_optimality_certificate(program, dag, cert) is True
        assert cert.l_star_lean_ns == max(farkas.lower_bound_ns, longest)
    assert median(solve_ms) < 5.0

    for kind in ("gdn", "kda"):
        rank_one = direct_mac_pebble_reload_bound(replace(spec, kind=kind))
        assert (rank_one.eligible, rank_one.min_io_bytes) == (False, 0)


def test_edited_collective_schedule_preserves_certified_bound():
    sku = REPRESENTATIVE_SKUS["a5"]
    case = compose_case("qwen3-32b", sku, tp=4, dp=1, layers=1)
    step = StepRequest("prefill", tokens=64, context=64)
    ladder = optimize_ladder(case, step, max_trials=4).ladder
    dossier = prepare_scenario(ScenarioRequest(case, step))
    scenario = dossier.handle.scenario
    collective = next(op for op in scenario.atomic_ops[0].ops if op.family == "allreduce")
    route, = scenario.case.machine.links
    edit = Edit("oneshot", operation=CollectiveTransform(OpRef("atom", collective.op_id), "oneshot", route.name))
    edited = finalize_plan(dossier.handle, replace(dossier.unmerge_plan, edits=(edit,)))
    row = next(row for row in edited.step_eval.operators if row.occurrence.op_id == collective.op_id)
    assert edited.verification.passed and row.implementation == "OneShotCollective"
    assert 0 < ladder.l_star_lean_ns == edited.verification.l_star_ns <= edited.wall_ns
    assert edited.wall_ns != dossier.u_wall_ns

DAG_CASES = (
    (EventDagSpec((10,), (DagEdge(0, 0, 0),)), (0,) * 10, 0, 110, None, False),
    (EventDagSpec((10, 10), (DagEdge(0, 1, 0), DagEdge(1, 0, 0))), (0, 1), 0, 30, None, False),
    (EventDagSpec((10, 10), (DagEdge(0, 1, 0), DagEdge(1, 0, 0))), (0,), 1, 20, 20, False),
    (EventDagSpec((10, 10), (DagEdge(0, 1, 0),)), (0,), 1, 20, 20, True),
)

@pytest.mark.parametrize("dag,path,sink,bound,path_ns,acyclic", DAG_CASES)
def test_certificate_requires_acyclic_graph_and_simple_path(dag, path, sink, bound, path_ns, acyclic):
    program = ResourceChoiceProgram(0, (), ())
    cert = OptimalityCertificate(FarkasCertificate(1, (), (), 0), path, sink, bound)
    assert eval_checked_path(dag, path, sink) == path_ns
    assert check_optimality_certificate(program, dag, cert) is acyclic

@_SKIP_NO_FORMAL
@pytest.mark.tier1
def test_lean_certificate_agrees_on_cycles_and_valid_path(tmp_path, lean_binary):
    from subprocess import run
    lean = lean_binary
    declarations = ["open MindIESimSpec.OptimalityCertificate"]
    for i, (dag, path, sink, bound, path_ns, acyclic) in enumerate(DAG_CASES):
        edges = ", ".join(f"⟨{e.src}, {e.dst}, {e.wire_ns}⟩" for e in dag.edges)
        accepted = str(acyclic).lower()
        expected = "none" if path_ns is None else f"some {path_ns}"
        declarations += [
            f"def dag{i} : EventDagSpec := ⟨{list(dag.node_quantum_ns)}, [{edges}]⟩",
            f"example : checkDagAcyclic dag{i} = {accepted} := by decide",
            f"example : evalCheckedPath dag{i} {list(path)} {sink} = {expected} := by decide",
            f"example : checkOptimalityCertificate ⟨0, [], []⟩ dag{i} "
            f"⟨⟨1, [], [], 0⟩, {list(path)}, {sink}, {bound}⟩ = {accepted} := by decide",
        ]
    lean_file = tmp_path / "Parity.lean"
    kernel = FORMAL_DIR / "MindIESimSpec" / "OptimalityCertificate.lean"
    lean_file.write_text("\n".join((kernel.read_text(), *declarations)), encoding="utf-8")
    env = {**environ, "ELAN_HOME": str(ELAN_HOME)} if lean == str(ELAN_LEAN) else None
    checked = run([lean, str(lean_file)], cwd=FORMAL_DIR, env=env, capture_output=True, text=True, timeout=60)
    assert checked.returncode == 0, checked.stdout + checked.stderr

def test_aliased_contraction_bound_respects_engine_wall():
    n = 16
    footprint = len({i + k for i in range(n) for k in range(n)})
    assert footprint == 2 * n - 1
    dev = Device(rank=0, compute_units=1, memory_bytes=1024, rates=(("hbm", 10**9),),
                 compute_peaks=(("int8", 10**13),))
    read = TensorRangeObligation(0, "x", 0, ((0, footprint),), "hbm_cold", "owner")
    region = SimpleNamespace(op_ids=(), semantic_work=(), read_obligations=(read,), write_obligations=())
    spec = BilinearContractionSpec("aliased", 0, n, n, n, 8, 8, 32, 512, write_free=True)
    for unproved in (spec, replace(spec, distinct_operands=True),
                     replace(spec, address_injective_across_k=True)):
        reload = direct_mac_pebble_reload_bound(unproved)
        assert not reload.eligible and reload.min_io_bytes == 0
        assert build_surplus_coupling_sites({}, (reload,)) == ()
    disjoint = direct_mac_pebble_reload_bound(replace(
        spec, distinct_operands=True, address_injective_across_k=True,
    ))
    assert disjoint.eligible and disjoint.epochs == 1
    assert disjoint.min_io_bits**2 == 4 * n**2 * n**2 * spec.bits_a * spec.bits_b
    assert disjoint.epoch_accounts[0].epoch_pair_cap == n**2
    program, dag, _ = build_dual_inputs_from_scenario(
        SimpleNamespace(machine=SimpleNamespace(dies=(dev,), links=()), bilinear_contractions=(spec,)),
        region_summaries=(region,),
    )
    cert, _ = certify_lower_bound(program, dag)
    eng = Engine((Resource("hbm", 10**6), Resource("cube", 10**10)), backend="python")
    loaded = eng.submit("read_x", {"hbm": 32})
    done = eng.submit("contract", {"cube": 2 * n**3}, after=(loaded,))
    eng.advance(until=(done,))
    wall_ns = eng.now * 10**6
    assert wall_ns == pytest.approx(32.8192)
    assert 0 < cert.l_star_lean_ns <= wall_ns


def test_storage_shape_determines_physical_weight_bytes_for_prefetch():
    from mindie_agent.sim.prediction.execution.weight_prefetch import PrefetchPhysics, plan_prefetch
    from mindie_agent.sim.prediction.fusion.graph import FeasibilityError

    w_nz = TensorValue("w", "bf16", (17, 17), role="weight", layout="nz", storage_shape=(2, 2, 16, 16))
    w_explicit = replace(w_nz, storage_bytes=2 * math.prod(w_nz.storage_shape))
    x = TensorValue("x", "bf16", (1, 17))
    y = TensorValue("y", "bf16", (1, 17), producer="mm")
    mm = OpNode("mm", "matmul", "cube", ("x", "w"), ("y",))
    physics = PrefetchPhysics(1000, 4000, 4096)

    for weight in (w_nz, w_explicit):
        graph = TypedGraph(1, {"x": x, "w": weight, "y": y}, {"mm": mm}, ("y",))
        graph.validate()
        plan = plan_prefetch(graph, "mm", window_ms=10, foreground_hbm_bytes=0, physics=physics)
        assert (weight.nbytes, plan.weight_bytes, plan.target_bytes) == (2048, 2048, 2048)

    # Explicit storage_bytes retains precedence over storage_shape, and empty storage_shape is rejected.
    assert replace(w_nz, storage_bytes=4096).nbytes == 4096
    with pytest.raises(FeasibilityError, match="tensor_storage_shape_invalid"):
        TensorValue("bad", "bf16", (17, 17), role="weight", layout="nz", storage_shape=())


def test_stars_depth_one_fifo_and_single_tile_setup_and_allreduce_basis():
    from tests.sim._support.operator_cases import declared_case
    from mindie_agent.sim import target_operators
    from mindie_agent.sim.catalog.ops import comm_op
    from mindie_agent.sim.prediction.execution.streams import _collective_native_basis
    from mindie_agent.sim.prediction.execution.submission import StarsDescriptorQueue
    from mindie_agent.sim.prediction.operators.recipe_book import build_recipe_book
    from mindie_agent.sim.prediction.program import RecipeContext
    from mindie_agent.sim.prediction.program.catalog import submit_program
    from mindie_agent.sim.schema.device_input import StarsSpec

    # 1. Depth-one STARS queue preserves same-stream credit FIFO across distinct ready events.
    finish_times = []
    for same_event in (True, False):
        eng = Engine([Resource("aic", 1, "ms")], backend="python")
        queue = StarsDescriptorQueue(StarsSpec("die", 1, 1, 1, 0, "descriptor_ready", "declared"))
        host = eng.submit("host")
        ready_a = eng.submit("a", after=(eng.submit("prepare", after=(host,)),))
        ready_b = eng.submit("b", after=(host,))
        for idx, ready in enumerate((ready_a, ready_a if same_event else ready_b)):
            done, _ = queue.submit_kernel(
                eng, replay=0, stream="main", kernel_occurrence=idx,
                descriptor_ready=ready, work={"aic": 0.1},
            )
        eng.advance()
        finish_times.append(round(done.time, 3))
    assert finish_times == [0.202, 0.202]

    # 2. One-tile state transfer preserves setup_ms latency without double-charging minimum_ms.
    op_tx = comm_op(
        op_id="send", deps=(), stage=0, layer=0, requests=("r",), link_bytes=16,
        family="state_transfer", phase="prefill", recipe="pcp_recurrent_state_step0", shape=(16,),
    )
    link = "link:fabric"
    ctx = RecipeContext(op_tx, {link: 16.0}, {"link": link}, {link: 16.0}, 2, setup_ms=2.0)
    e_tx = Engine((Resource(link, 16.0),), backend="python")
    prog = build_recipe_book().select(op_tx).lower(ctx)
    handle = submit_program(e_tx, prog, name="send", ready=e_tx.submit("ready"))
    e_tx.advance(until=(handle.done,), max_steps=32)
    assert handle.done.time == pytest.approx(3.0)

    # 3. Ring AllReduce normalizes primitive name and recovers exact per-rank native bytes.
    raw = declared_case(tp=4)
    raw["model"]["layers"] = 1
    ops = target_operators(raw, scope="body", phase="prefill", tokens=4, apply_body_defaults=False)
    ar4 = next(o for o in ops if o.recipe == "ring_allreduce" and o.local_shape == (4, 32))
    assert _collective_native_basis(ar4, 4) == ("all_reduce", math.prod(ar4.local_shape) * 2, "bf16")
    ar3 = comm_op(
        op_id="ar3", deps=(), stage=0, layer=0, requests=(), family="allreduce", phase="prefill",
        recipe="ring_allreduce", link_bytes=2 * 2 / 3 * 256, shape=(4, 32),
        metadata=(("group_axis", "tp"), ("payload_dtype", "bf16")),
    )
    assert _collective_native_basis(ar3, 3) == ("all_reduce", 256, "bf16")
    ar_sub = comm_op(
        op_id="ar_sub", deps=(), stage=0, layer=0, requests=(), family="allreduce", phase="prefill",
        recipe="ring_allreduce", link_bytes=384, shape=(6, 32),
        metadata=(("group_axis", "tp"), ("steps", 2), ("payload_dtype", "bf16")),
    )
    assert _collective_native_basis(ar_sub, 4) == ("all_reduce", 384, "bf16")


def test_scheduler_speculative_width_narrowing_and_pd_memory_scope():
    from tests.sim._support.builders import dense_case, linear_model
    from mindie_agent.sim.prediction.capacity import Memory, MemoryPolicy
    from mindie_agent.sim.prediction.pd_connector.connector import _build_flow_memory_weights
    from mindie_agent.sim.prediction.pd_connector.handoff import PDTransfer
    from mindie_agent.sim.prediction.scheduler import Scheduler
    from mindie_agent.sim.prediction.structure import parse_case

    # 1. Tight HBM narrows speculative verify width instead of retiring a feasible request.
    base = dense_case(
        layers=1, kv_block_size=1, gpu_memory_utilization=1.0, recover_ssm=True,
        metadata=(("spec_method", "ngram"), ("draft_proposal_tokens", 3)),
    )
    req = replace(base.workload.requests[0], prompt_tokens=4, output_tokens=5)
    base = parse_case(replace(base, model=linear_model("gdn", 1), workload=replace(base.workload, requests=(req,))))
    policy = MemoryPolicy(derive_workspace=False)
    mem0 = Memory(base, policy)
    cap = int(mem0.fixed_per_rank[0] + mem0.cache_bytes(8, query_tokens=2)[0])
    hw = replace(base.machine, dies=(replace(base.machine.dies[0], memory_bytes=cap),))
    for budget in (4, 2):
        case_b = replace(base, machine=hw, runtime=replace(base.runtime, max_num_batched_tokens=budget))
        sched = Scheduler(case_b, [req], Memory(case_b, policy))
        for tick in range(12):
            if sched.schedule(tick):
                sched.commit(tick + 1)
        assert (sched.states[0].generated, sched.states[0].reason) == (5, None)

    # 2. PD connector memory_work scopes strictly by (replica, stage, tier) even when request_id == "r0".
    transfers = (
        PDTransfer(0, 4, 100, source_stage=0, destination_stage=0, destination_tier="hbm",
                   source_storage="pd:kv:r0:prefill:r0:rank0", destination_storage="pd:kv:r0:decode:r0:rank4"),
        PDTransfer(0, 4, 900, source_stage=0, destination_stage=0, destination_tier="host",
                   source_storage="pd:kv:r0:prefill:r0:rank0", destination_storage="pd:host:r0:decode:r0"),
        PDTransfer(2, 6, 100, source_stage=0, destination_stage=0, destination_tier="hbm",
                   source_storage="pd:kv:r0:prefill:r1:rank2", destination_storage="pd:kv:r0:decode:r1:rank6"),
    )
    fake_plan = SimpleNamespace(
        flows=tuple(SimpleNamespace(flow=SimpleNamespace(payload_bytes=t.payload_bytes)) for t in transfers),
    )
    weights = _build_flow_memory_weights(fake_plan, {
        "prefill:memory@r0:s0": 1000.0,
        "prefill:memory@r1:s0": 100.0,
        "decode:memory@r0:s0": 100.0,
        "decode:host@r0:s0": 900.0,
        "decode:memory@r1:s0": 100.0,
    }, transfers=transfers)
    assert weights == [
        {"prefill:memory@r0:s0": 100.0, "decode:memory@r0:s0": 100.0},
        {"prefill:memory@r0:s0": 900.0, "decode:host@r0:s0": 900.0},
        {"prefill:memory@r1:s0": 100.0, "decode:memory@r1:s0": 100.0},
    ]


def test_by_region_many_to_many_occurrences_without_forged_ranks():
    from mindie_agent.sim.optimization.ladder import _by_region
    from mindie_agent.sim.prediction.results import FusedPipelineDescriptor
    from mindie_agent.sim.schema.step import OpOccurrence, OperatorSequenceRow

    def _row(occ: OpOccurrence, ordinal: int, start_ms: float, end_ms: float) -> OperatorSequenceRow:
        return OperatorSequenceRow(
            occurrence=occ, ordinal=ordinal, family="gemm", implementation="native",
            predecessors=(), stream="main", shape=(1,), dtype="bf16", work=(),
            ready_ms=start_ms, start_ms=start_ms, end_ms=end_ms,
        )

    occ_r0_a = OpOccurrence(0, 0, 0, "op_a")
    occ_r0_b = OpOccurrence(0, 0, 1, "op_b")
    occ_r0_rk2_b = OpOccurrence(0, 0, 2, "op_b")
    occ_r1_b = OpOccurrence(1, 0, 2, "op_b")
    occ_fused = OpOccurrence(0, 0, 0, "fused_ab")
    ev0 = SimpleNamespace(
        span_ms=3.0,
        operators=(
            _row(occ_r0_a, 0, 0.0, 1.0),
            _row(occ_r0_b, 1, 1.0, 3.0),
            _row(occ_r0_rk2_b, 2, 0.0, 1.5),
            _row(occ_r1_b, 3, 0.0, 2.0),
        ),
        pipelines=(),
    )
    pipe = FusedPipelineDescriptor(
        owner=occ_fused, family="rewrite_fused", implementation="fused_ab",
        member_op_ids=("fused_ab",), absorbed_source_op_ids=("op_a", "op_b"),
        phases=(), sources=(), member_occurrences=(occ_fused, occ_r0_a, occ_r0_b),
    )
    ev1 = SimpleNamespace(
        span_ms=2.0,
        operators=(_row(occ_fused, 0, 0.0, 2.0), _row(occ_r0_rk2_b, 1, 0.0, 1.5), _row(occ_r1_b, 2, 0.0, 2.0)),
        pipelines=(pipe,),
    )
    regions = _by_region((ev0, ev0, ev1, ev1))
    by_occ = {occ: reg for reg in regions for occ in reg.occurrences}
    forged = OpOccurrence(0, 0, 0, "op_b")
    assert forged not in by_occ, "forged rank-0 coordinate for rank-1 op_b"
    assert by_occ[occ_r0_a] is by_occ[occ_r0_b] is by_occ[occ_fused]
    assert by_occ[occ_r0_rk2_b] is not by_occ[occ_fused], "unrelated rank-2 op_b on same (replica, stage) must stay disjoint"
    assert by_occ[occ_r1_b] is not by_occ[occ_fused], "cross-replica op_b must stay disjoint"
    assert sum(r.u_wall_ns for r in regions) == 3_000_000
    assert sum(r.dsl_wall_ns for r in regions) == 2_000_000


def test_global_pre_lowering_bound_soundness_spill_invariance_and_import_hygiene() -> None:
    import ast
    from mindie_agent.sim.optimization.dual_bound import (
        build_global_pre_lowering_inputs,
        certify_global_pre_lowering_bound,
    )
    from mindie_agent.sim.primitives import load_primitives
    from mindie_agent.sim.rewrite import solve_global_pre_lowering_bound
    from mindie_agent.sim.schema.subgraphs import SemanticRegion

    # 1. Verified DualBoundCertificate(bound_scope="global_pre_lowering") & stateless DiT zero state write IO.
    pt_a5 = load_primitives(REPRESENTATIVE_SKUS["a5"])
    dit_case = compose_case(
        "hunyuan-video-dit", REPRESENTATIVE_SKUS["a5"],
        layers=1, tp=1, ep=1, dp=1, pp=1, num_devices=1,
    )
    dit_req = StepRequest(phase="decode", tokens=1, context=16, sequences=1, scope="model")
    dit_dossier = prepare_scenario(ScenarioRequest(dit_case, dit_req, primitive_table=pt_a5), primitive_table=pt_a5)
    dit_scen = dit_dossier.handle.scenario
    g_prog, g_dag, g_names = build_global_pre_lowering_inputs(
        dit_scen, primitive_table=pt_a5, rate_mode="certified_upper_capacity",
    )
    g_cert, g_rep = solve_global_pre_lowering_bound(
        dit_scen, primitive_table=pt_a5, rate_mode="certified_upper_capacity",
    )
    opt_cert, _ = certify_global_pre_lowering_bound(
        dit_scen, primitive_table=pt_a5, rate_mode="certified_upper_capacity",
    )
    assert g_cert.bound_scope == "global_pre_lowering"
    assert opt_cert.bound_scope == "global_pre_lowering"
    assert g_cert.l_star_lean_ns == opt_cert.l_star_lean_ns
    assert check_optimality_certificate(g_prog, g_dag, g_cert) is True
    assert g_rep.resource_names == g_names
    assert all(slot.kind == "stateless_dit" for reg in dit_scen.semantic_regions for slot in reg.state_slots)
    assert not any(name.startswith("hbm_bus_w@") for name in g_names)
    assert any(name.startswith("hbm_bus_r@") for name in g_names)
    c_prog, c_dag, _ = build_dual_inputs_from_scenario(
        dit_scen, primitive_table=pt_a5, rate_mode="certified_upper_capacity",
    )
    c_cert, _ = certify_lower_bound(c_prog, c_dag)
    assert 0 < g_cert.l_star_lean_ns <= c_cert.l_star_lean_ns <= dit_dossier.m_wall_ns
    with pytest.raises(ModelingError, match="dual_certificate_bound_scope_invalid"):
        OptimalityCertificate(g_cert.farkas, g_cert.path_edges, g_cert.sink_node_id, g_cert.l_star_lean_ns, bound_scope="global")  # type: ignore[arg-type]

    # 2. Intermediate HBM activation spills between unfused ops increase L_cur(ship) but leave L_global invariant.
    dev = Device(
        rank=0, compute_units=1, memory_bytes=1 << 30,
        rates=(("hbm", 10**9), ("vector", 10**12)),
        compute_peaks=(("bf16", 10**12),),
    )
    machine = SimpleNamespace(dies=(dev,), links=())
    spill_bytes = 64 * 1024 * 1024
    op_a_base = OpSpec(
        op_id="op_a", family="rmsnorm", phase="decode", stage=0, layer=0,
        requests=("r0",), semantic_shape=(1, 1024), local_shape=(1, 1024),
        padded_shape=(1, 1024), launch_shape=(1, 1024), vector_ops=10**9,
    )
    op_b_base = OpSpec(
        op_id="op_b", family="swiglu", phase="decode", stage=0, layer=0, deps=("op_a",),
        requests=("r0",), semantic_shape=(1, 1024), local_shape=(1, 1024),
        padded_shape=(1, 1024), launch_shape=(1, 1024), vector_ops=10**9,
    )
    regs = (
        SemanticRegion("r0", "norm_residual", "layernorm", "target", 0, 0, ("op_a",), (), ("op_a",)),
        SemanticRegion("r1", "norm_residual", "mlp", "target", 0, 0, ("op_b",), ("op_a",), ("op_b",)),
    )
    scen_clean = SimpleNamespace(
        machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(op_a_base, op_b_base)),),
        semantic_regions=regs,
    )
    spill_w = TensorRangeObligation(0, "act_spill_ab", 0, ((0, spill_bytes),), "onchip_resident", "device")
    spill_r = TensorRangeObligation(0, "act_spill_ab_in", 0, ((0, spill_bytes),), "hbm_cold", "owner")
    op_a_spill = replace(op_a_base, hbm_bytes=float(spill_bytes), mte3_bytes=float(spill_bytes), metadata=(("write_obligations", (spill_w,)),))
    op_b_spill = replace(op_b_base, hbm_bytes=float(spill_bytes), mte2_bytes=float(spill_bytes), metadata=(("read_obligations", (spill_r,)),))
    scen_spill = SimpleNamespace(
        machine=machine, atomic_ops=(SimpleNamespace(replica=0, ops=(op_a_spill, op_b_spill)),),
        semantic_regions=regs,
    )
    lg_clean, _ = solve_global_pre_lowering_bound(scen_clean, primitive_table=pt_a5)
    lg_spill, _ = solve_global_pre_lowering_bound(scen_spill, primitive_table=pt_a5)
    lc_clean, _ = certify_lower_bound(*build_dual_inputs_from_scenario(scen_clean)[:2])
    lc_spill, _ = certify_lower_bound(*build_dual_inputs_from_scenario(scen_spill)[:2])
    assert lg_spill.l_star_lean_ns == lg_clean.l_star_lean_ns > 0
    assert lc_spill.l_star_lean_ns > lc_clean.l_star_lean_ns
    assert lg_spill.l_star_lean_ns < lc_spill.l_star_lean_ns

    # 3. dual_cert.py must NOT import catalog_replay or abi_registry (static or dynamic).
    dual_cert_path = SIM_SRC_ROOT / "mindie_sim" / "rewrite" / "dual_cert.py"
    tree = ast.parse(dual_cert_path.read_text(encoding="utf-8"), filename=str(dual_cert_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "catalog_replay" not in alias.name and "abi_registry" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = {alias.name for alias in node.names}
            assert "catalog_replay" not in mod and "catalog_replay" not in names
            assert "abi_registry" not in mod and "abi_registry" not in names
        elif isinstance(node, ast.Call):
            fn = node.func
            call_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if call_name in {"import_module", "__import__"} and node.args and isinstance(node.args[0], ast.Constant):
                target = str(node.args[0].value)
                assert "catalog_replay" not in target and "abi_registry" not in target


def test_physical_feasibility_verdict_and_resolved_layer_geometry_invariants() -> None:
    from mindie_agent.sim.prediction.structure import parse_case
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.scenario import (
        PhysicalFeasibilityVerdict,
        ResolvedLayerGeometry,
        resolve_layer_geometry,
    )

    # 1. PhysicalFeasibilityVerdict fail-closed SRAM overflow lock.
    ok_verdict = PhysicalFeasibilityVerdict(
        feasible=True, required_sram_bytes=128, available_sram_bytes=256,
    )
    assert ok_verdict.feasible is True
    infeasible_verdict = PhysicalFeasibilityVerdict(
        feasible=False, reason_code="ub_overflow", detail="exceeds UB",
        required_sram_bytes=512, available_sram_bytes=256,
    )
    assert infeasible_verdict.feasible is False and infeasible_verdict.reason_code == "ub_overflow"
    with pytest.raises(ValueError, match="physical_feasibility_sram_overflow_must_be_infeasible"):
        PhysicalFeasibilityVerdict(
            feasible=True, required_sram_bytes=257, available_sram_bytes=256,
        )

    # 2. resolve_layer_geometry across kimi-k3.1 (KDA/MLA/MoE), qwen3.8-flash-next (GDN/GQA/MoE), hunyuan-video-dit (DiT).
    kimi = parse_case(compose_case("kimi-k3.1", REPRESENTATIVE_SKUS["a5"], tp=1, ep=1, dp=1, pp=1, num_devices=1)).model
    kimi_p = ParallelSpec(tp=8, ep=8, dp=1, pp=1, dcp=1, pcp=1)
    k0 = resolve_layer_geometry(kimi, kimi_p, 0)
    assert isinstance(k0, ResolvedLayerGeometry)
    assert k0.layer_index == 0 and k0.attention_type == "kda" and k0.ffn_type == "dense"
    assert k0.hidden_size == 7168 and k0.intermediate_size == 33792
    assert k0.linear_num_key_heads == 96 and k0.linear_num_value_heads == 96
    assert k0.linear_key_head_dim == 128 and k0.linear_value_head_dim == 128 and k0.linear_conv_kernel_dim == 4
    assert k0.num_routed_experts == 0 and k0.q_lora_rank == 0 and k0.kv_lora_rank == 0 and k0.index_topk == 0

    k1 = resolve_layer_geometry(kimi, kimi_p, 1)
    assert k1.ffn_type == "moe" and k1.num_routed_experts == 896 and k1.num_experts_per_tok == 16
    assert k1.moe_intermediate_size == 3072 and k1.num_shared_experts == 2 and k1.shared_expert_intermediate_size == 6144

    k3 = resolve_layer_geometry(kimi, kimi_p, 3)
    assert k3.attention_type == "mla" and k3.ffn_type == "moe"
    assert k3.num_heads == 96 and k3.num_kv_heads == 96 and k3.local_q_heads == 12 and k3.local_kv_heads == 12
    assert k3.head_dim == 192 and k3.v_head_dim == 128
    assert k3.q_lora_rank == 1536 and k3.kv_lora_rank == 512
    assert k3.qk_nope_head_dim == 128 and k3.qk_rope_head_dim == 64
    assert k3.index_n_heads == 32 and k3.index_head_dim == 128 and k3.index_topk == 2048
    assert k3.linear_num_key_heads == 0 and k3.tp == 8 and k3.ep == 8

    qwen = parse_case(compose_case("qwen3.8-flash-next", REPRESENTATIVE_SKUS["a5"], tp=1, ep=1, dp=1, pp=1, num_devices=1)).model
    qwen_p = ParallelSpec(tp=8, ep=8, dp=2, pp=1, dcp=2, pcp=1)
    q0 = resolve_layer_geometry(qwen, qwen_p, 0)
    assert q0.attention_type == "gdn" and q0.ffn_type == "moe" and q0.hidden_size == 2560
    assert q0.num_heads == 24 and q0.num_kv_heads == 2 and q0.local_q_heads == 3 and q0.local_kv_heads == 1
    assert q0.head_dim == 256 and q0.v_head_dim == 256
    assert q0.linear_num_key_heads == 16 and q0.linear_num_value_heads == 48
    assert q0.linear_key_head_dim == 128 and q0.linear_value_head_dim == 128 and q0.linear_conv_kernel_dim == 4
    assert q0.num_routed_experts == 512 and q0.num_experts_per_tok == 10 and q0.moe_intermediate_size == 640
    assert q0.num_shared_experts == 1 and q0.shared_expert_intermediate_size == 640 and q0.dcp == 2

    q3 = resolve_layer_geometry(qwen, qwen_p, 3)
    assert q3.attention_type == "gqa" and q3.qk_nope_head_dim == 192 and q3.qk_rope_head_dim == 64
    assert q3.index_n_heads == 4 and q3.index_head_dim == 128 and q3.index_topk == 2048
    assert q3.linear_num_key_heads == 0

    dit = parse_case(compose_case("hunyuan-video-dit", REPRESENTATIVE_SKUS["a5"], tp=1, ep=1, dp=1, pp=1, num_devices=1)).model
    dit_p = ParallelSpec(tp=4, ep=1, dp=1, pp=1, dcp=1, pcp=1)
    d0 = resolve_layer_geometry(dit, dit_p, 0)
    assert d0.attention_type == "gqa" and d0.ffn_type == "dense" and d0.hidden_size == 3072
    assert d0.num_heads == 24 and d0.num_kv_heads == 24 and d0.local_q_heads == 6 and d0.local_kv_heads == 6
    assert d0.head_dim == 128 and d0.v_head_dim == 128 and d0.intermediate_size == 12288
    assert d0.num_routed_experts == 0 and d0.linear_num_key_heads == 0 and d0.q_lora_rank == 0

    with pytest.raises(ModelingError, match="layer_index_out_of_range"):
        resolve_layer_geometry(dit, dit_p, 999)


def test_resolved_scenario_contract_threading_and_abi_validator_registry_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.sim.backends import abi_registry
    from mindie_agent.sim.backends.abi_registry import (
        OperatorAbiValidator,
        RegisteredAbiValidator,
        default_abi_registry,
        dispatch_operator_abi_validators,
        register_abi_validator,
        registered_abi_validators,
    )
    from mindie_agent.sim.rewrite import (
        ScenarioRequest,
        apply_plan,
        empty_plan,
        finalize_plan,
        prepare_scenario,
    )
    from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.schema.scenario import ScenarioContract
    from mindie_agent.sim.schema.stack import RuntimeQuantPlan

    # 1. prepare_scenario / apply_plan / finalize_plan preserve typed ScenarioContract & RuntimeQuantPlan.
    dit_case = compose_case(
        "hunyuan-video-dit", REPRESENTATIVE_SKUS["a5"],
        layers=1, tp=1, ep=1, dp=1, pp=1, num_devices=1,
    )
    req = StepRequest(phase="decode", tokens=1, context=16, sequences=1, scope="model")
    dossier = prepare_scenario(ScenarioRequest(dit_case, req))
    u_scen = dossier.handle._unmerge.scenario
    m_scen = dossier.handle._mainline.scenario
    for scen in (dossier.handle.scenario, u_scen, m_scen):
        assert isinstance(scen.scenario_contract, ScenarioContract)
        assert isinstance(scen.runtime_quant_plan, RuntimeQuantPlan)
        assert scen.scenario_contract == scen.atomic_step.scenario_contract
        assert scen.runtime_quant_plan == scen.atomic_step.runtime_quant_plan
    u_plan = empty_plan(u_scen.base_graph_sha256, u_scen.framing_sha256)
    m_plan = empty_plan(m_scen.base_graph_sha256, m_scen.framing_sha256)
    assert apply_plan(u_plan, u_scen).scenario_sha256 == u_scen.scenario_sha256
    assert finalize_plan(dossier.handle, u_plan).wall_ns > 0
    assert finalize_plan(dossier.handle, m_plan).wall_ns > 0
    assert isinstance(dossier.handle.scenario.scenario_contract, ScenarioContract)
    assert isinstance(dossier.handle.scenario.runtime_quant_plan, RuntimeQuantPlan)
    with pytest.raises(ModelingError, match="resolved_scenario_missing_scenario_contract"):
        replace(u_scen, scenario_contract=None)  # type: ignore[arg-type]

    # 2. Pluggable OperatorAbiValidator registry & ProbedAbiRegistry.verify parity across all 6 families.
    specs = registered_abi_validators()
    names = {spec.name for spec in specs}
    for required_name in (
        "m10_legality", "matmul_shape_equations", "collective_shape_equations",
        "megamoe_constraints", "dispatch_v2_shapes", "mla_prolog_shapes",
        "mqsmla_shapes", "kv_compress_and_rotary_fusion_shapes", "catlass_ffn_shapes",
    ):
        assert required_name in names
    assert all(isinstance(spec, RegisteredAbiValidator) and callable(spec.validator) for spec in specs)
    reg = default_abi_registry()
    snap = reg.get_snapshot("A5")
    ver, sku = snap.stack_or_cann_version, snap.sku_id

    def _entry(abi_id: str):
        return next(e for e in snap.entries if e.abi_id == abi_id and e.available_on_device)

    def _port(
        role: str, dtype: str, shape: tuple[int, ...], *, layout: str = "ND",
        quant_mode: str = "dense", group_shape: tuple[int, ...] = (), scale_dtype: str = "none",
    ) -> OperandPortSig:
        return OperandPortSig(
            role=role, dtype=dtype, layout=layout, transposed=False, shape=shape,  # type: ignore[arg-type]
            quant_mode=quant_mode, group_shape=group_shape, scale_dtype=scale_dtype, scale_shape=(),
        )

    def _query(
        abi_id: str,
        operands: tuple[OperandPortSig, ...],
        outputs: tuple[OperandPortSig, ...],
        *,
        world_size: int = 1,
        rank_placement: str = "local",
        activation_kind: str = "none",
        moe_expert_num: int = 0,
        top_k: int = 0,
        has_kpool_indexer: bool = False,
        dcp_size: int = 1,
    ) -> AbiQueryKey:
        return AbiQueryKey(
            soc_arch="A5", sku_id=sku, abi_id=abi_id, graph_motif=_entry(abi_id).graph_motif,
            model_scope="target", draft_quant_mode="none", pr_track="shipping",
            operands=operands, outputs=outputs,
            rank_placement=rank_placement, world_size=world_size,  # type: ignore[arg-type]
            comm_group_id="tp0", comm_domain_width=world_size, comm_dtype="bf16",
            reduction_kind="sum", activation_kind=activation_kind, activation_params=(),
            has_bias=False, has_active_mask=False, dispatch_quant_mode=0,
            shared_experts_per_rank=0, top_k=top_k, moe_expert_num=moe_expert_num,
            qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False, pcp_size=1,
            kv_cache_dtype="bf16", has_kpool_indexer=has_kpool_indexer, dcp_size=dcp_size,
            is_act_and_mul=True, enabled_stack_passes=frozenset(), stack_or_cann_version=ver,
        )

    mm_q = _query(
        "aclnnAllGatherMatmulV2",
        (_port("x1", "bf16", (4, 128)), _port("x2", "bf16", (64, 256))),
        (_port("y", "bf16", (8, 256)),),
        world_size=2, rank_placement="ub_ccu_intramachine",
    )
    coll_q = _query(
        "hcom_allReduce",
        (_port("x", "bf16", (4, 128)),),
        (_port("y", "bf16", (8, 128)),),
        world_size=2, rank_placement="layered_ub_roce",
    )
    megamoe_q = _query(
        "aclnnMegaMoe",
        (
            _port("context", "int32", (1,), quant_mode="none"),
            _port("x", "bf16", (4, 512)),
            _port("topk_ids", "int32", (4, 2), quant_mode="none"),
            _port("topk_weights", "fp32", (4, 2)),
            _port("weight1", "fp8_e4m3fn", (4, 1024, 512), layout="FRACTAL_NZ", quant_mode="mx_fp8", group_shape=(32,), scale_dtype="fp8_e8m0"),
            _port("weight2", "fp8_e4m3fn", (4, 512, 512), layout="FRACTAL_NZ", quant_mode="mx_fp8", group_shape=(32,), scale_dtype="fp8_e8m0"),
        ),
        (_port("y", "bf16", (4, 512)), _port("expert_token_nums", "int32", (4,))),
        world_size=2, rank_placement="ub_ccu_intramachine", activation_kind="gelu",
        moe_expert_num=0, top_k=2,
    )
    disp_q = _query(
        "aclnnMoeDistributeDispatchV2",
        (_port("x", "bf16", (4, 128)), _port("expert_ids", "int32", (4, 2), quant_mode="none")),
        (
            _port("expand_x", "bf16", (16, 64)),
            _port("dynamic_scales", "fp32", (16,)),
            _port("assist_info_for_combine", "int32", (16,)),
            _port("expert_token_nums", "int64", (4,)),
            _port("ep_recv_counts", "int32", (4,)),
            _port("tp_recv_counts", "int32", (4,)),
            _port("expand_scales", "fp32", (16,)),
        ),
        world_size=2, rank_placement="ub_ccu_intramachine", moe_expert_num=8, top_k=2,
    )
    rot_q = _query(
        "InplacePartialRotaryMul",
        (_port("x", "fp16", (1, 8, 64)), _port("cos", "fp16", (1, 1, 64)), _port("sin", "fp16", (1, 1, 64))),
        (_port("x", "fp16", (1, 8, 32)),),
        world_size=1, rank_placement="local",
    )
    m10_q = _query(
        "SparseFlashMla",
        (_port("q", "bf16", (1, 16, 128)),),
        (_port("attn_out", "bf16", (1, 16, 128)),),
        world_size=1, rank_placement="local", has_kpool_indexer=True, dcp_size=2,
    )
    for query, expected_substr in (
        (mm_q, "matmul_k_mismatch"),
        (coll_q, "collective_shape_mismatch"),
        (megamoe_q, "megamoe_expert_num_missing"),
        (disp_q, "dispatch_v2_hidden_mismatch"),
        (rot_q, "inplace_rotary_shape_mismatch"),
        (m10_q, "m10_kpool_requires_dcp_eq_1"),
    ):
        dispatched = dispatch_operator_abi_validators(_entry(query.abi_id), query)
        verdict = reg.verify(query)
        assert dispatched is not None and expected_substr in dispatched
        assert verdict.status == "rejected_abi" and verdict.rejection_reason == dispatched

    # Custom pluggable validator registration & duplicate rejection (isolated via monkeypatch).
    monkeypatch.setattr(abi_registry, "_ABI_VALIDATOR_REGISTRY", list(specs))
    class _CustomValidator:
        def __call__(self, entry, query) -> str | None:
            return "rejected_shape_or_align:custom_probe_sentinel"
    custom: OperatorAbiValidator = _CustomValidator()
    register_abi_validator(RegisteredAbiValidator(
        name="custom_sentinel_test", family_key="attention",
        predicate=lambda e, _q: e.abi_id == "InplacePartialRotaryMul", validator=custom,
    ))
    ok_rot_q = replace(rot_q, outputs=(_port("x", "fp16", (1, 8, 64)),))
    assert reg.verify(ok_rot_q).rejection_reason == "rejected_shape_or_align:custom_probe_sentinel"
    with pytest.raises(ModelingError, match="abi_validator_duplicate_name"):
        register_abi_validator(RegisteredAbiValidator(
            name="custom_sentinel_test", family_key="attention",
            predicate=lambda _e, _q: False, validator=custom,
        ))


def test_l3_pure_physical_feasibility_verdicts_and_abi_decoupling() -> None:
    from mindie_agent.sim.prediction.operators.linear_attention.common import (
        LinearAttentionContract, analyze_state_residency, check_linear_attn_physical_feasibility, compute_wy_chunk_work,
    )
    from mindie_agent.sim.prediction.operators.mc2.megamoe import MEGAMOE_BUFFERS, check_megamoe_physical_feasibility
    from mindie_agent.sim.prediction.operators.paged_mla.paged_mla import (
        BUFFERS as PAGED_MLA_BUFFERS, FLASH_BUFFERS as FLASH_MLA_BUFFERS, check_flash_mla_physical_feasibility,
    )
    from _support.hardware import machine
    from mindie_agent.sim.schema.datapath import datapath_for_die
    from mindie_agent.sim.schema.scenario import PhysicalFeasibilityVerdict

    a5_dp = datapath_for_die(machine(REPRESENTATIVE_SKUS["a5"]).dies[0])
    a3_dp = datapath_for_die(machine(REPRESENTATIVE_SKUS["a3"]).dies[0])
    ub_wall_a5 = int(a5_dp.usable_bytes("ub"))
    mm_ub = int(MEGAMOE_BUFFERS["ub"])

    # 1. MegaMoE pure hardware physics: accepts non-512 hidden dims, >128 experts/rank, and extended activations.
    for h_dim, act, n_exp, ep in ((1280, "swiglu", 64, 8), (1536, "geglu", 1024, 4), (3072, "situglu", 256, 8), (3584, "gelu", 128, 8)):
        ok_v = check_megamoe_physical_feasibility(
            arch_family="A5", datapath=a5_dp, num_experts=n_exp, ep_world_size=ep,
            hidden_dim=h_dim, activation=act, required_sram_bytes=mm_ub, available_sram_bytes=ub_wall_a5,
        )
        assert isinstance(ok_v, PhysicalFeasibilityVerdict) and ok_v.feasible is True
        assert ok_v.required_sram_bytes == mm_ub and ok_v.available_sram_bytes == ub_wall_a5

    assert check_megamoe_physical_feasibility(
        arch_family="A3", datapath=a3_dp, num_experts=64, ep_world_size=8,
        hidden_dim=1280, activation="swiglu", required_sram_bytes=mm_ub, available_sram_bytes=int(a3_dp.usable_bytes("ub")),
    ).feasible is True

    a2_rej = check_megamoe_physical_feasibility(
        arch_family="A2", datapath=a3_dp, num_experts=64, ep_world_size=8,
        hidden_dim=2048, activation="swiglu", required_sram_bytes=mm_ub, available_sram_bytes=ub_wall_a5,
    )
    assert a2_rej.feasible is False and a2_rej.reason_code == "megamoe_unsupported_on_a2"

    no_l0c_ub = replace(a5_dp, usable_paths=tuple(p for p in a5_dp.usable_paths if not (p.source == "l0c" and p.target == "ub")))
    l0c_rej = check_megamoe_physical_feasibility(
        arch_family="A5", datapath=no_l0c_ub, num_experts=64, ep_world_size=8,
        hidden_dim=2048, activation="swiglu", required_sram_bytes=mm_ub, available_sram_bytes=ub_wall_a5,
    )
    assert l0c_rej.feasible is False and l0c_rej.reason_code == "megamoe_arch35_requires_l0c_to_ub"

    div_rej = check_megamoe_physical_feasibility(
        arch_family="A5", datapath=a5_dp, num_experts=10, ep_world_size=4,
        hidden_dim=2048, activation="swiglu", required_sram_bytes=mm_ub, available_sram_bytes=ub_wall_a5,
    )
    assert div_rej.feasible is False and div_rej.reason_code == "megamoe_num_experts_not_divisible_by_ep"

    sram_over = ub_wall_a5 + 4096
    sram_rej = check_megamoe_physical_feasibility(
        arch_family="A5", datapath=a5_dp, num_experts=64, ep_world_size=8,
        hidden_dim=2048, activation="swiglu", required_sram_bytes=sram_over, available_sram_bytes=ub_wall_a5,
    )
    assert sram_rej.feasible is False and sram_rej.reason_code == "sram_capacity_overflow"
    assert sram_rej.required_sram_bytes == sram_over and sram_rej.available_sram_bytes == ub_wall_a5

    tiny_ub_dp = replace(a5_dp, buffers=tuple((k, 65536 if k == "ub" else v) for k, v in a5_dp.buffers))
    ub_rej = check_megamoe_physical_feasibility(
        arch_family="A5", datapath=tiny_ub_dp, num_experts=64, ep_world_size=8,
        hidden_dim=2048, activation="swiglu", required_sram_bytes=mm_ub, available_sram_bytes=ub_wall_a5,
    )
    assert ub_rej.feasible is False and ub_rej.reason_code == "ub_capacity_overflow"
    assert ub_rej.required_sram_bytes == mm_ub and ub_rej.available_sram_bytes == 65536

    # 2. FlashMLA / PagedMLA single score_release0 slot + fail-closed UB fit.
    flash_ub = int(FLASH_MLA_BUFFERS["ub"])
    fm_ok = check_flash_mla_physical_feasibility(
        is_flash=True, score_slots=1, release_stages=("score_release0",),
        required_ub_bytes=flash_ub, available_ub_bytes=max(ub_wall_a5, flash_ub),
    )
    assert fm_ok.feasible is True and fm_ok.reason_code == "flash_mla_single_slot_score_release0_verified"
    fm_dbl = check_flash_mla_physical_feasibility(
        is_flash=True, score_slots=2, release_stages=("score_release0", "score_release1"),
        required_ub_bytes=flash_ub, available_ub_bytes=max(ub_wall_a5, flash_ub),
    )
    assert fm_dbl.feasible is False and fm_dbl.reason_code == "flash_mla_single_score_slot_required"
    fm_ovf = check_flash_mla_physical_feasibility(
        is_flash=True, score_slots=1, release_stages=("score_release0",),
        required_ub_bytes=flash_ub, available_ub_bytes=flash_ub - 1024,
    )
    assert fm_ovf.feasible is False and fm_ovf.reason_code == "ub_capacity_overflow"
    assert fm_ovf.required_sram_bytes == flash_ub and fm_ovf.available_sram_bytes == flash_ub - 1024
    assert check_flash_mla_physical_feasibility(
        is_flash=False, score_slots=2, release_stages=("score_release0", "score_release1"),
        required_ub_bytes=int(PAGED_MLA_BUFFERS["ub"]), available_ub_bytes=max(ub_wall_a5, int(PAGED_MLA_BUFFERS["ub"])),
    ).feasible is True

    # 3. Linear attention WY transform + FP32 state + UB residency + RecoverSSM depth.
    wy = compute_wy_chunk_work(64, 128, 128, 64)
    wy_flops = (
        wy.kkt_flops + wy.qkt_flops + wy.offdiag_inv_flops + wy.kcd_flops
        + wy.u_flops + wy.r_flops + wy.o_inter_flops + wy.delta_flops + wy.o_intra_flops
    )
    contract = LinearAttentionContract(
        operation="kda_prefill", lengths=(64,), hq=12, hk=12, hv=12, dk=128, dv=128,
        bt=64, bv=128, bk=64, dtype="bf16", state_dtype="fp32",
    )
    residency = analyze_state_residency(contract, a5_dp, persistent=True, live_copies=1)
    lin_ok = check_linear_attn_physical_feasibility(
        chunk_size=64, wy_transform_flops=wy_flops, state_dtype="fp32",
        required_ub_bytes=residency.owner_ub_bytes, available_ub_bytes=ub_wall_a5, is_recover_ssm=True, rollback_depth=4,
    )
    assert lin_ok.feasible is True and lin_ok.reason_code == "linear_attn_wy_and_state_verified"
    assert check_linear_attn_physical_feasibility(
        chunk_size=64, wy_transform_flops=0, state_dtype="fp32",
        required_ub_bytes=residency.owner_ub_bytes, available_ub_bytes=ub_wall_a5,
    ).reason_code == "linear_attn_wy_transform_omitted"
    assert check_linear_attn_physical_feasibility(
        chunk_size=64, wy_transform_flops=wy_flops, state_dtype="bf16",
        required_ub_bytes=residency.owner_ub_bytes, available_ub_bytes=ub_wall_a5,
    ).reason_code == "linear_attn_state_precision_mismatch"
    lin_ovf = check_linear_attn_physical_feasibility(
        chunk_size=64, wy_transform_flops=wy_flops, state_dtype="fp32",
        required_ub_bytes=ub_wall_a5 + 2048, available_ub_bytes=ub_wall_a5,
    )
    assert lin_ovf.feasible is False and lin_ovf.reason_code == "linear_attn_state_ub_overflow"
    assert lin_ovf.required_sram_bytes == ub_wall_a5 + 2048 and lin_ovf.available_sram_bytes == ub_wall_a5
    assert check_linear_attn_physical_feasibility(
        chunk_size=1, wy_transform_flops=0, state_dtype="fp32",
        required_ub_bytes=residency.owner_ub_bytes, available_ub_bytes=ub_wall_a5, is_recover_ssm=True, rollback_depth=0,
    ).reason_code == "recover_ssm_rollback_depth_invalid"


def test_k2_k3_template_problem_builders_from_typed_regions_zero_metadata_fallbacks() -> None:
    from _support.hardware import machine
    from mindie_agent.sim.rewrite import ScenarioRequest, prepare_scenario
    from mindie_agent.sim.schema.datapath import datapath_for_die
    from mindie_agent.sim.schema.scenario import resolve_layer_geometry
    from mindie_agent.sim.schema.subgraphs import StateSlotRef
    from mindie_agent.sim.schema.workload import RequestView
    from mindie_agent.sim.templates.catlass_catalog import CatlassProblem, build_catlass_problem_from_op
    from mindie_agent.sim.templates.dsl_catalog import (
        COMMIT_KDA, FLASH_KDA, MEGA_KDA, MLA_PROLOG, MQSMLA, QSLI,
        CommitRecurrentKdaProblem, FlashKdaProblem, MegaRecurrentKdaProblem,
        MixedQuantSparseMlaProblem, MlaPrologProblem, QsliProblem,
        build_commit_recurrent_kda_problem_from_region, build_flash_kda_problem_from_region,
        build_mega_recurrent_kda_problem_from_region, build_mla_prolog_problem_from_region,
        build_mqsmla_problem_from_region, build_qsli_problem_from_region, describe_dsl_kernel,
    )

    a5_dp = datapath_for_die(machine(REPRESENTATIVE_SKUS["a5"]).dies[0])
    req_prefill = StepRequest(phase="prefill", tokens=128, context=0, sequences=1, scope="model")
    req_mega = StepRequest(phase="decode", tokens=4, context=128, sequences=8, scope="model")

    # 1. kimi-k3.1 (layer 0 KDA, layer 3 MLA+DSA) with metadata=() stripped on every OpSpec.
    kimi_case = compose_case("kimi-k3.1", REPRESENTATIVE_SKUS["a5"], layers=4, tp=8, ep=8, dp=1, pp=1, num_devices=8)
    kimi_scen = prepare_scenario(ScenarioRequest(kimi_case, req_prefill)).handle.scenario
    kimi_ops = {op.op_id: replace(op, metadata=()) for ro in kimi_scen.atomic_ops for op in ro.ops}
    kimi_regions, kimi_qplan = kimi_scen.semantic_regions, kimi_scen.runtime_quant_plan
    k0_geom = resolve_layer_geometry(kimi_scen.case.model, kimi_scen.case.runtime.parallel, 0)
    k3_geom = resolve_layer_geometry(kimi_scen.case.model, kimi_scen.case.runtime.parallel, 3)

    k0_catlass = [
        p for op in kimi_ops.values() if op.layer == 0
        for p in (build_catlass_problem_from_op(op, layer_geometry=k0_geom, arch_id=str(a5_dp.arch_id)),) if p is not None
    ]
    assert k0_catlass and all(isinstance(p, CatlassProblem) for p in k0_catlass)

    k0_lin = next(r for r in kimi_regions if r.layer == 0 and r.kind == "linear_attention")
    flash_k = build_flash_kda_problem_from_region(k0_lin, k0_geom, kimi_qplan, req_prefill, kimi_ops)
    assert isinstance(flash_k, FlashKdaProblem) and flash_k.value_heads == 12 and flash_k.query_heads == 12
    describe_dsl_kernel(FLASH_KDA, flash_k, a5_dp, aic_budget=min(32, a5_dp.aic_count))

    mega_k = build_mega_recurrent_kda_problem_from_region(k0_lin, k0_geom, kimi_qplan, req_mega, kimi_ops)
    assert isinstance(mega_k, MegaRecurrentKdaProblem) and mega_k.tp == 8 and mega_k.sequence == 4 and mega_k.num_heads == 96
    describe_dsl_kernel(MEGA_KDA, mega_k, a5_dp, aic_budget=8, aiv_budget=16)

    k0_rec = replace(k0_lin, state_slots=k0_lin.state_slots + (
        StateSlotRef("target.l0.rec.recover", "recover_ssm_ring", "target", 0, "target.l0.recurrent_state", "commit", 4),
    ))
    k_commit_views = tuple(
        RequestView(f"k{i}", 4, 128, True, "decode", draft_advanced_tokens=3)
        for i in range(8)
    )
    commit_k = build_commit_recurrent_kda_problem_from_region(
        k0_rec, k0_geom, kimi_qplan, req_mega, kimi_ops, request_views=k_commit_views,
    )
    assert isinstance(commit_k, CommitRecurrentKdaProblem) and commit_k.heads == 12 and commit_k.replay_capacity == 4
    describe_dsl_kernel(COMMIT_KDA, commit_k, a5_dp, aic_budget=min(32, a5_dp.aic_count))

    k3_mla = next(r for r in kimi_regions if r.layer == 3 and r.kind == "latent_attention")
    mla_p = build_mla_prolog_problem_from_region(k3_mla, k3_geom, kimi_qplan, req_prefill, kimi_ops)
    assert isinstance(mla_p, MlaPrologProblem) and mla_p.dim == 7168 and mla_p.q_lora == 1536 and mla_p.heads == 12
    describe_dsl_kernel(MLA_PROLOG, mla_p, a5_dp)

    qsli_k = build_qsli_problem_from_region(k3_mla, k3_geom, kimi_qplan, req_prefill, kimi_ops)
    assert isinstance(qsli_k, QsliProblem) and qsli_k.topk == 2048 and qsli_k.candidates == 128
    describe_dsl_kernel(QSLI, qsli_k, a5_dp)

    mqsmla_k = build_mqsmla_problem_from_region(k3_mla, k3_geom, kimi_qplan, req_prefill, kimi_ops)
    assert isinstance(mqsmla_k, MixedQuantSparseMlaProblem) and mqsmla_k.heads == 12 and mqsmla_k.head_dim == 512
    describe_dsl_kernel(MQSMLA, mqsmla_k, a5_dp)

    # 2. qwen3.8-flash-next (layer 0 GDN, layer 3 GQA+DSA) with metadata=() stripped on every OpSpec.
    qwen_case = compose_case("qwen3.8-flash-next", REPRESENTATIVE_SKUS["a5"], layers=4, tp=8, ep=8, dp=1, pp=1, num_devices=8)
    qwen_scen = prepare_scenario(ScenarioRequest(qwen_case, req_prefill)).handle.scenario
    qwen_ops = {op.op_id: replace(op, metadata=()) for ro in qwen_scen.atomic_ops for op in ro.ops}
    qwen_regions, qwen_qplan = qwen_scen.semantic_regions, qwen_scen.runtime_quant_plan
    q0_geom = resolve_layer_geometry(qwen_scen.case.model, qwen_scen.case.runtime.parallel, 0)
    q3_geom = resolve_layer_geometry(qwen_scen.case.model, qwen_scen.case.runtime.parallel, 3)

    q0_catlass = [
        p for op in qwen_ops.values() if op.layer == 0
        for p in (build_catlass_problem_from_op(op, layer_geometry=q0_geom, arch_id=str(a5_dp.arch_id)),) if p is not None
    ]
    assert q0_catlass and all(isinstance(p, CatlassProblem) for p in q0_catlass)

    q0_lin = next(r for r in qwen_regions if r.layer == 0 and r.kind == "linear_attention")
    flash_q = build_flash_kda_problem_from_region(q0_lin, q0_geom, qwen_qplan, req_prefill, qwen_ops)
    assert isinstance(flash_q, FlashKdaProblem) and flash_q.value_heads == 6 and flash_q.query_heads == 2
    assert build_mega_recurrent_kda_problem_from_region(q0_lin, q0_geom, qwen_qplan, req_mega, qwen_ops) is None

    q0_rec = replace(q0_lin, state_slots=q0_lin.state_slots + (
        StateSlotRef("target.l0.rec.recover", "recover_ssm_ring", "target", 0, "target.l0.recurrent_state", "commit", 2),
    ))
    q_commit_views = tuple(
        RequestView(f"q{i}", 2, 128, True, "decode", draft_advanced_tokens=2)
        for i in range(8)
    )
    commit_q = build_commit_recurrent_kda_problem_from_region(
        q0_rec, q0_geom, qwen_qplan, req_mega, qwen_ops, request_views=q_commit_views,
    )
    assert isinstance(commit_q, CommitRecurrentKdaProblem) and commit_q.heads == 6 and commit_q.replay_capacity == 2

    q3_attn = next(r for r in qwen_regions if r.layer == 3 and r.kind in {"softmax_attention", "latent_attention"})
    qsli_q = build_qsli_problem_from_region(q3_attn, q3_geom, qwen_qplan, req_prefill, qwen_ops)
    assert isinstance(qsli_q, QsliProblem) and qsli_q.topk == 2048
    describe_dsl_kernel(QSLI, qsli_q, a5_dp)
    assert build_mla_prolog_problem_from_region(q3_attn, q3_geom, qwen_qplan, req_prefill, qwen_ops) is None
    assert build_mqsmla_problem_from_region(q3_attn, q3_geom, qwen_qplan, req_prefill, qwen_ops) is None


def test_structural_commutativity_and_abi_port_sig_invariants() -> None:
    """Structural commutativity rejects nonlinear/allreduce fusion & ABI port_sig uses TensorPrecisionABI."""
    from mindie_agent.sim.optimization.abi_attribution import _build_port_sig
    from mindie_agent.sim.rewrite.schema import RewritePlan
    from mindie_agent.sim.rewrite.verify import AlgebraicTrait, _check_algebraic_commutativity, classify_op_traits
    from mindie_agent.sim.schema.common import ModelingError
    from mindie_agent.sim.schema.operators import OpSpec, TensorPrecisionABI

    pabi = TensorPrecisionABI(linear_method="none", input_dtype="bf16", output_dtype="fp16")
    shape = (4, 16)
    ar_op = OpSpec("op.ar", "allreduce", "decode", 0, 0, ("r0",), shape, shape, shape, shape, link_bytes=128.0, dtype="bf16")
    norm_op = OpSpec(
        "op.norm", "rmsnorm", "decode", 0, 0, ("r0",), shape, shape, shape, shape,
        vector_ops=64.0, deps=("op.ar",), dtype="bf16", precision_abi=pabi,
    )
    assert classify_op_traits(ar_op).trait == AlgebraicTrait.ASSOCIATIVE_COLLECTIVE
    assert classify_op_traits(ar_op).collective_op == "SUM"
    assert classify_op_traits(norm_op).trait == AlgebraicTrait.ROW_REDUCTION
    assert classify_op_traits(norm_op).is_nonlinear is True

    fused = OpSpec("rewrite:bad", "fused_region", "decode", 0, 0, ("r0",), shape, shape, shape, shape, dtype="bf16")
    applied_stub = SimpleNamespace(plan=RewritePlan(), handles={}, absorbed_atoms={"rewrite:bad": ("op.ar", "op.norm")})
    with pytest.raises(ModelingError, match="NON_COMMUTATIVE_REWRITE:collective_sum_fusion"):
        _check_algebraic_commutativity((ar_op, norm_op), (fused,), {"rewrite:bad": ("op.ar", "op.norm")}, applied_stub)

    reordered = (replace(norm_op, deps=()), replace(ar_op, deps=("op.norm",)))
    empty_stub = SimpleNamespace(plan=RewritePlan(), handles={}, absorbed_atoms={})
    with pytest.raises(ModelingError, match="NON_COMMUTATIVE_REWRITE:collective_sum_reorder"):
        _check_algebraic_commutativity((ar_op, norm_op), reordered, {}, empty_stub)

    assert _build_port_sig(norm_op, role="x").dtype == "bf16"
    assert _build_port_sig(norm_op, role="y").dtype == "fp16"
