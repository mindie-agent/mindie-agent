# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 5.1 bitwise locks for live CATLASS periodic folding, L2 residency, and CX-1..CX-8."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import math
import pytest

from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.api import compose_case
from mindie_agent.sim.prediction.engine_periodic import (
    CycleCorrespondence, CycleSkip, IntervalDelta, RunCorrespondence,
)
from mindie_agent.sim.prediction.mechanism import RecipeContext, Work
from mindie_agent.sim.prediction.program import KernelProgram, Stage
from mindie_agent.sim.prediction.runtime import accel_build, accel_loader, accel_terms
from mindie_agent.sim.prediction.runtime.accel_loader import AccelUnavailable
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Resource
from mindie_agent.sim.prediction.runtime.l2_residency import (
    AdmissionMemoryView, admit_memory_ledger, bind_memory_access,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun, AddressRunPlan, BurstTurnRule, ByteLedger, HbmBusSpec,
    MemoryAccessPattern, ReuseKey, VisibilityContract,
)
from mindie_agent.sim.prediction.runtime.tile_solver import TileInfeasibleError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.device_input import MemoryAccessSpec
from mindie_agent.sim.templates._catlass_periodic import (
    _bind_hbm_bus_on_engine, _pack_native_wave_plan, lower_catlass_periodic,
    supports_exact_periodic_catlass,
)
from mindie_agent.sim.templates._catlass_streaming import lower_catlass_streaming
from mindie_agent.sim.templates.catlass_catalog import enumerate_catlass_specs, matrix_problem
from mindie_agent.sim.templates.catlass_lower import lower_catlass_spec, solve_catlass_tile
from mindie_agent.sim.templates.contracts import ATTN_RES_SYSTEM_RESERVED_UB_BYTES
from mindie_agent.sim.templates.dsl_catalog import (
    _ARCH35_BASE_SKU_TAGS, _ARCH35_HIGH_BW_SKU_TAGS, describe_dsl_kernel,
)
from mindie_agent.sim.templates.fuse_region_live import _LiveAccess

pytestmark = pytest.mark.tier0

_VIS_READ = VisibilityContract(scope="device", live_out=False, private_workspace=False)
_VIS_PRIV = VisibilityContract(scope="die", live_out=False, private_workspace=True)


def _a5_datapath(*, aic: int = 4, l2_bytes: int = 8 * 1024 * 1024, l1_bytes: int | None = None):
    case = compose_case("kimi-k3.1", "Ascend950DT_9581")
    hw = parse_hardware(case.to_dict()["machine"])
    dp = datapath_for_die(hw.dies[0])
    bufs = dict(dp.buffers)
    bufs["l2"] = l2_bytes
    if l1_bytes is not None:
        bufs["l1"] = l1_bytes
    pairs = {i: (2 * i, 2 * i + 1) for i in range(aic)}
    return replace(dp, aic_count=aic, aiv_count=2 * aic, buffers=tuple(sorted(bufs.items())), aic_aiv_pairs=tuple(sorted(pairs.items())))


def _make_engine_and_ctx(dp, *, backend: str = "python", trace_limit: int = 0, with_pools: bool = True):
    pools = {k: float(v) for k, v in dict(dp.buffers).items() if k in {"l1", "l0a", "l0b", "l0c", "ub"}} if with_pools else {}
    pool_units = {k: dp.aiv_count if k == "ub" else dp.aic_count for k in pools}
    eng = Engine([
        Resource("cube", dp.aic_count * 1.0e12, units=dp.aic_count),
        Resource("mte1", dp.aic_count * 1.0e9, units=dp.aic_count),
        Resource("mte2_aic", dp.aic_count * 1.0e9, units=dp.aic_count),
        Resource("mte2_aiv", dp.aiv_count * 1.0e9, units=dp.aiv_count),
        Resource("mte3", dp.aiv_count * 1.0e9, units=dp.aiv_count),
        Resource("fixpipe", dp.aic_count * 1.0e9, units=dp.aic_count),
        Resource("vec_reduce", dp.aiv_count * 1.0e11, units=dp.aiv_count),
        Resource("l2", 8.0e9, units=1),
        Resource("hbm", 4.0e9, units=1),
    ], pools=pools, pool_units=pool_units, trace_limit=trace_limit, backend=backend)
    ctx = RecipeContext(
        op=None, work=Work(), core_count=dp.aic_count,
        resource_names={r: r for r in eng.resources},
        rates={r.name: r.rate for r in eng.resources.values()},
        compute_peaks={"bf16": dp.aic_count * 1.0e12, "fp16": dp.aic_count * 1.0e12, "fp8": dp.aic_count * 2.0e12},
        pool_names={k: k for k in pools},
        resource_units={r.name: r.units for r in eng.resources.values()},
        pool_units=pool_units,
    )
    return eng, ctx


def _warm_ab_view(dp, p, *, write_allocate: bool = True, ws_sweep=None) -> AdmissionMemoryView:
    view = AdmissionMemoryView(
        {0: dict(dp.buffers)["l2"]}, memory_access=dp.memory_access,
        ws_sweep=ws_sweep or {}, write_allocate=write_allocate,
    )
    a_bytes, b_bytes = p.m * p.k * 2, p.k * p.n * 2
    for tid, ver, sz, base in ((p.a_id, 0, a_bytes, 0), (p.b_id, p.b_version, b_bytes, p.b_base_byte)):
        key = ReuseKey(0, tid, ver, reuse_stream=f"{tid}:{ver}")
        pat = MemoryAccessPattern(
            tid, ver, 0, 0, "read", "mte2_aic", sz,
            AddressRunPlan((AddressRun(base, 1, sz, sz, "RowMajor"),), sector_bytes=32),
            key, None, _VIS_READ,
        )
        admit_memory_ledger(pat, view, commit=True)
    return view


def _assert_engine_bitwise_parity(e_ref: Engine, e_cand: Engine, *, require_deliveries: bool = False) -> None:
    assert e_cand.now.hex() == e_ref.now.hex(), f"span: {e_cand.now.hex()} != {e_ref.now.hex()}"
    assert set(e_cand.serviced) == set(e_ref.serviced)
    for r in e_ref.serviced:
        assert e_cand.serviced[r].hex() == e_ref.serviced[r].hex(), f"serviced[{r}]"
    assert set(e_cand.busy_ms) == set(e_ref.busy_ms)
    for r in e_ref.busy_ms:
        assert e_cand.busy_ms[r].hex() == e_ref.busy_ms[r].hex(), f"busy[{r}]"
    assert set(e_cand.delivered) == set(e_ref.delivered)
    if require_deliveries:
        assert e_ref.delivered, "expected non-empty delivery counters"
    for k in e_ref.delivered:
        assert e_cand.delivered[k].hex() == e_ref.delivered[k].hex(), f"delivered[{k}]"


def _assert_recorded_c_native(eng: Engine) -> dict:
    status = eng.accel_status()
    assert status["accel_backend"] == "c_native", status
    assert status["backend_reason"] is None, status
    assert status["native_steps"] > 0, status
    assert status["python_steps"] == 0, status
    assert status["fallbacks"] == 0, status
    assert eng._accel is not None and eng._accel.handbacks == 0
    return status


def _assert_bitwise_summary_parity(s_ref, s_cand, e_ref, e_cand, v_ref, v_cand) -> None:
    assert s_cand == s_ref
    for attr in ("realized_hbm_delivered_bytes", "dram_bus_service_bytes"):
        a, b = getattr(s_ref, attr), getattr(s_cand, attr)
        assert (a is None) == (b is None)
        if a is not None:
            assert float(a).hex() == float(b).hex(), f"{attr}: {a.hex()} != {b.hex()}"
    assert s_cand.realized_l2_miss_bytes == s_ref.realized_l2_miss_bytes
    assert s_cand.turnaround_service_bytes == s_ref.turnaround_service_bytes
    assert s_cand.read_obligations == s_ref.read_obligations
    assert s_cand.write_obligations == s_ref.write_obligations
    assert s_cand.sram_peaks_bytes == s_ref.sram_peaks_bytes
    _assert_engine_bitwise_parity(e_ref, e_cand)
    assert v_cand.residency_fingerprint(0) == v_ref.residency_fingerprint(0)


def _run_oracle_vs_periodic(
    dp, p, spec, base_view, *, backend: str = "python", live: bool = True,
    with_pools: bool = True, mid_interrupt_ms: float | None = None,
    post_interrupt_hook=None,
):
    v_ref, v_cand = deepcopy(base_view), deepcopy(base_view)
    e_ref, ctx_ref = _make_engine_and_ctx(dp, backend="python", with_pools=with_pools)
    e_cand, ctx_cand = _make_engine_and_ctx(dp, backend=backend, with_pools=with_pools)
    sol_r = solve_catlass_tile(spec, p, dp, memory_view=v_ref, die=0)
    sol_c = solve_catlass_tile(spec, p, dp, memory_view=v_cand, die=0)
    r_ref = lower_catlass_streaming(spec, p, dp, sol_r, context=ctx_ref, memory_view=v_ref, die=0, live_admission=live)
    r_cand = lower_catlass_periodic(spec, p, dp, sol_c, context=ctx_cand, memory_view=v_cand, die=0, live_admission=live)
    for e, res in ((e_ref, r_ref), (e_cand, r_cand)):
        ready = e.future("ready")
        e.resolve(ready)
        done = res.program.start(e, "mm", ready)
        if mid_interrupt_ms is not None:
            e.advance(until=(done,), horizon=mid_interrupt_ms)
            if post_interrupt_hook is not None:
                post_interrupt_hook(e, v_ref if e is e_ref else v_cand)
        e.advance(until=(done,))
    _assert_bitwise_summary_parity(r_ref.summary, r_cand.summary, e_ref, e_cand, v_ref, v_cand)
    return r_ref, r_cand, e_ref, e_cand, v_ref, v_cand


@pytest.mark.parametrize("backend", ["python", "c"])
def test_warm_flat_plateau_positive_skip_and_bitwise_parity(backend: str) -> None:
    dp = _a5_datapath(aic=4, l2_bytes=16 * 1024 * 1024)
    p = matrix_problem({"m": 128, "n": 512, "k": 2560, "dtype_a": "bf16", "dtype_b": "bf16", "dtype_c": "bf16", "dtype_acc": "fp32"})
    spec = next(s for s in enumerate_catlass_specs(p, dp) if s.scheduler == "dataparallel" and s.dispatch_policy == "MmadPingpong" and s.l1_tile_shape == (128, 128, 128))
    assert supports_exact_periodic_catlass(spec, p, live_admission=True)
    view = _warm_ab_view(dp, p)
    _, _, _, e_cand, _, _ = _run_oracle_vs_periodic(dp, p, spec, view, backend=backend, live=True)
    assert e_cand._live_read_skips_applied > 0
    assert e_cand._live_read_skip_last_cycles >= 2
    if backend == "c":
        status = e_cand.accel_status()
        assert status["requested"] == "c"
        assert status["library_ready"] is True
        assert status["backend_reason"] == "mixed_frontier"


def test_l2_max_commit_folded_read_periods_and_cx5_zero_mutation() -> None:
    dp = _a5_datapath(aic=4, l2_bytes=4 * 1024 * 1024)
    view = AdmissionMemoryView({0: 4 * 1024 * 1024}, memory_access=dp.memory_access)
    ka = ReuseKey(0, "A", 0, reuse_stream="A:0")
    kb = ReuseKey(0, "B", 0, reuse_stream="B:0")
    kc = ReuseKey(0, "C", 0, reuse_stream="C:0")
    for key, tid, sz in ((kc, "C", 4096), (ka, "A", 4096), (kb, "B", 4096)):
        pat = MemoryAccessPattern(
            tid, 0, 0, 0, "read", "mte2_aic", sz,
            AddressRunPlan((AddressRun(0, 1, sz, sz, "RowMajor"),), sector_bytes=32), key, None, _VIS_READ,
        )
        admit_memory_ledger(pat, view, commit=True)
    pat_a = MemoryAccessPattern("A", 0, 0, 0, "read", "mte2_aic", 256, AddressRunPlan((AddressRun(0, 1, 256, 256, "RowMajor"),), sector_bytes=32), ka, None, _VIS_READ)
    pat_b = MemoryAccessPattern("B", 0, 0, 0, "read", "mte2_aic", 256, AddressRunPlan((AddressRun(0, 1, 256, 256, "RowMajor"),), sector_bytes=32), kb, None, _VIS_READ)
    fp_before = view.residency_fingerprint(0)
    comps = ((pat_b, 256), (pat_a, 256), (pat_b, 256))
    assert view.max_folded_read_periods(comps, limit=20) == 16
    assert view.residency_fingerprint(0) == fp_before  # strictly pure
    view.commit_folded_read_periods(comps, count=4)
    assert list(view._resident.keys()) == [kc, ka, kb]  # last-occurrence order after untouched C
    # CX-5: failed/None admit_rect_read_ledger never mutates residency_fingerprint
    kd = ReuseKey(0, "D_cold", 0, reuse_stream="D_cold:0")
    fp_pre = view.residency_fingerprint(0)
    res_none = view.admit_rect_read_ledger(
        0, kd, 0, 0, 1, 256, 256, alignment_bytes=32, sector_bytes=32,
        l2_line_bytes=None, l2_sector_bytes=None, burst_granule=0,
    )
    assert res_none is None
    assert view.residency_fingerprint(0) == fp_pre


def test_excluded_cold_p05_strict_tails_and_rejected_trial_zero_pollution() -> None:
    # Cold shared fill + even gk=6 partial tail K=660 (CX-1/CX-2)
    dp_cold = _a5_datapath(aic=4, l2_bytes=256 * 1024)
    p660 = matrix_problem({"m": 100, "n": 400, "k": 660, "dtype_a": "bf16", "dtype_b": "bf16", "dtype_c": "bf16", "dtype_acc": "fp32"})
    spec = next(s for s in enumerate_catlass_specs(p660, dp_cold) if s.scheduler == "dataparallel" and s.dispatch_policy == "MmadPingpong" and s.l1_tile_shape == (128, 128, 128))
    v_cold = AdmissionMemoryView({0: 256 * 1024}, memory_access=dp_cold.memory_access)
    _, _, _, e_cold, _, _ = _run_oracle_vs_periodic(dp_cold, p660, spec, v_cold, live=True)
    assert e_cold._live_read_skips_applied == 0

    # Strict reset (192 KiB) & P05 smooth knee (CX-4)
    dp_sm = _a5_datapath(aic=4, l2_bytes=192 * 1024)
    p768 = matrix_problem({"m": 128, "n": 512, "k": 768, "dtype_a": "bf16", "dtype_b": "bf16", "dtype_c": "bf16", "dtype_acc": "fp32"})
    v_strict = AdmissionMemoryView({0: 192 * 1024}, memory_access=dp_sm.memory_access)
    _run_oracle_vs_periodic(dp_sm, p768, spec, v_strict, live=True)
    v_p05 = AdmissionMemoryView({0: 192 * 1024}, memory_access=dp_sm.memory_access, ws_sweep={64 * 1024: 8.0e12, 384 * 1024: 2.0e12})
    _run_oracle_vs_periodic(dp_sm, p768, spec, v_p05, live=True)

    # Uncommitted live lowering trial leaves dirty view & pending WBs 100% untouched + None pre-start delivery
    e_tr, ctx_tr = _make_engine_and_ctx(dp_sm)
    del e_tr
    v_dirty = AdmissionMemoryView({0: 192 * 1024}, memory_access=dp_sm.memory_access)
    k_priv = ReuseKey(0, "scratch", 0, reuse_stream="scratch:0")
    pat_w = MemoryAccessPattern("scratch", 0, 0, 0, "write", "fixpipe", 4096, AddressRunPlan((AddressRun(0, 1, 4096, 4096, "RowMajor"),), sector_bytes=32), k_priv, None, _VIS_PRIV)
    admit_memory_ledger(pat_w, v_dirty, commit=True)
    fp_trial = v_dirty.residency_fingerprint(0)
    wbs_trial = v_dirty.pending_writebacks(0)
    sol_tr = solve_catlass_tile(spec, p768, dp_sm, memory_view=v_dirty, die=0)
    res_trial = lower_catlass_periodic(spec, p768, dp_sm, sol_tr, context=ctx_tr, memory_view=v_dirty, die=0, live_admission=True)
    assert v_dirty.residency_fingerprint(0) == fp_trial
    assert v_dirty.pending_writebacks(0) == wbs_trial
    assert res_trial.summary.realized_hbm_delivered_bytes is None
    assert res_trial.summary.dram_bus_service_bytes is None
    assert res_trial.program.resource_work


def test_cx6_dirty_writeback_burst_service_and_write_allocate_provenance() -> None:
    ma = MemoryAccessSpec(sector_bytes=32, hbm_burst_granule_bytes=256)
    view = AdmissionMemoryView({0: 4096}, memory_access=ma, granule_bytes=64, write_allocate=False)
    k_s = ReuseKey(0, "priv", 0, reuse_stream="priv:0")
    # 64 B strided scratch (rows=2, row_bytes=32, stride=512) -> WB service = 512 B, read = 256 B -> 768 B total
    pat_w = MemoryAccessPattern("priv", 0, 0, 0, "write", "fixpipe", 64, AddressRunPlan((AddressRun(0, 2, 32, 512, "RowMajor"),), sector_bytes=32), k_s, None, _VIS_PRIV)
    admit_memory_ledger(pat_w, view, commit=True)
    # Trigger dirty eviction via a temporary full-capacity L2 reservation
    view.grant_reservation(0, "evict_priv", 4096)
    view.release_reservation(0, "evict_priv")
    assert len(view.pending_writebacks(0)) == 1
    bus = HbmBusSpec(0, 64.0, 64.0, 1.0, row_r="hbm:r", row_w="hbm:w", ctr_r="hbm:ctr_r", ctr_w="hbm:ctr_w", memory_access=ma)
    eng = Engine([Resource("mte2_aic", 1.0e9, units=1), Resource("l2", 1.0e9, units=1)])
    eng.add_hbm_bus(bus)
    pat_r = MemoryAccessPattern("priv", 0, 0, 0, "read", "mte2_aic", 256, AddressRunPlan((AddressRun(0, 1, 256, 256, "RowMajor"),), sector_bytes=32), k_s, None, _VIS_PRIV)
    bound = bind_memory_access(
        pat_r, None, hbm_bus=bus, copy_hit_bytes_per_ms=1.0e9, copy_miss_bytes_per_ms=1.0e9,
        l2_bytes_per_ms=1.0e9, pipe_row_id="mte2_aic", l2_row_id="l2", commit=False,
    )
    from collections import Counter
    from mindie_agent.sim.templates.fuse_region_live import _ReuseLifetimes
    delivered = Counter()
    ob = {"read": [], "write": []}
    ready = eng.future("r")
    eng.resolve(ready)
    la = _LiveAccess(bound, view, pat_r, None, delivered=delivered, lifetimes=_ReuseLifetimes(view, (pat_r,)), obligations=ob)
    done = la.start(eng, "wb_read", ready)
    eng.advance(until=(done,))
    assert delivered["dram_bus_service_bytes"] == 768.0
    assert delivered["turnaround_service_bytes"] == Fraction(768)

    # C write_allocate=True vs False provenance
    dp = _a5_datapath(aic=4, l2_bytes=4 * 1024 * 1024)
    p = matrix_problem({"m": 128, "n": 512, "k": 512, "dtype_a": "bf16", "dtype_b": "bf16", "dtype_c": "bf16", "dtype_acc": "fp32"})
    spec = next(s for s in enumerate_catlass_specs(p, dp) if s.scheduler == "dataparallel" and s.dispatch_policy == "MmadPingpong" and s.l1_tile_shape == (128, 128, 128))
    kc = ReuseKey(0, p.c_id, 1, reuse_stream=f"{p.c_id}:1")
    _, _, _, _, _, v_wa_t = _run_oracle_vs_periodic(dp, p, spec, _warm_ab_view(dp, p, write_allocate=True), live=True)
    _, _, _, _, _, v_wa_f = _run_oracle_vs_periodic(dp, p, spec, _warm_ab_view(dp, p, write_allocate=False), live=True)
    assert v_wa_t.entry_provenance(kc) == "write"
    assert v_wa_f.entry_provenance(kc) == "none"


def test_cx7_interrupt_reservation_foreign_contender_and_binary64_ulp() -> None:
    dp = _a5_datapath(aic=4, l2_bytes=16 * 1024 * 1024)
    p = matrix_problem({"m": 128, "n": 512, "k": 1536, "dtype_a": "bf16", "dtype_b": "bf16", "dtype_c": "bf16", "dtype_acc": "fp32"})
    spec = next(s for s in enumerate_catlass_specs(p, dp) if s.scheduler == "dataparallel" and s.dispatch_policy == "MmadPingpong" and s.l1_tile_shape == (128, 128, 128))
    view = _warm_ab_view(dp, p)

    def _inject_interference(eng: Engine, v: AdmissionMemoryView) -> None:
        v.grant_reservation(0, "foreign_resv", 15 * 1024 * 1024)
        eng.submit("foreign_bus", {"l2": 512.0 * 1024.0}, release=eng.now)

    _run_oracle_vs_periodic(
        dp, p, spec, view, live=True, mid_interrupt_ms=1.0e-5,
        post_interrupt_hook=_inject_interference,
    )

    # Direct _try_apply_live_read_skip bitwise binary64 ULP check (BurstTurnRule 0.1: 6x sequential += != 6*)
    eng = Engine([Resource("hbm", 1.0, units=1)])
    v = AdmissionMemoryView({0: 4096}, memory_access=MemoryAccessSpec(sector_bytes=32))
    ka = ReuseKey(0, "A", 0, reuse_stream="A:0")
    pat0 = MemoryAccessPattern("A", 0, 0, 0, "read", "mte2_aic", 256, AddressRunPlan((AddressRun(0, 1, 256, 256, "RowMajor"),), sector_bytes=32), ka, None, _VIS_READ)
    admit_memory_ledger(pat0, v, commit=True)
    eng._periodic_runs["r0"] = {"phase_ordinal": 0, "phase_end": 10, "next": 1, "finished": 1, "live_tiles": set(), "retire_tiles": {}, "slots": ()}
    step_val = 32.1
    delta = IntervalDelta(
        dt=step_val, issued_retired_by_run={"r0": (1, 1)}, sequence_count=1,
        service_by_resource={"hbm": step_val}, busy_by_resource={"hbm": step_val},
        allocation_event_count=0, per_unit_peaks={}, logical_completions=1,
        crossed_external_or_opaque=False, clock_steps=(step_val,),
    )
    corr = CycleCorrespondence(
        runs=(RunCorrespondence("r0", 0, 10, 1, 7, 1, 7, 6, 6),),
        window=(), event_sequence_offset=6, tile_offset_by_run={"r0": 6},
    )
    skip = CycleSkip(cycles=6, period=step_val, tile_strides_by_run={"r0": 1}, seq_stride=1, delta=delta, correspondence=corr)
    assert eng._try_apply_live_read_skip(skip, v, ((pat0, 0),), stop_at=1000.0)
    expected = 0.0
    for _ in range(6):
        expected += step_val
    assert eng.serviced["hbm"].hex() == expected.hex()
    assert eng.serviced["hbm"].hex() != (6.0 * step_val).hex()
    # Refusal when trace active leaves Engine untouched
    eng_tr = Engine([Resource("hbm", 1.0, units=1)], trace_limit=16)
    eng_tr._periodic_runs["r0"] = {"phase_ordinal": 0, "phase_end": 10, "next": 1, "finished": 1, "live_tiles": set(), "retire_tiles": {}, "slots": ()}
    assert not eng_tr._try_apply_live_read_skip(skip, v, ((pat0, 0),), stop_at=1000.0)
    assert eng_tr.now == 0.0 and eng_tr.serviced["hbm"] == 0.0


def test_cx8_infeasible_l1_with_context_and_partb_cleanups() -> None:
    dp = _a5_datapath(aic=4, l2_bytes=4 * 1024 * 1024)
    dp_tiny_l1 = _a5_datapath(aic=4, l2_bytes=4 * 1024 * 1024, l1_bytes=32 * 1024)
    p = matrix_problem({"m": 128, "n": 512, "k": 1024, "dtype_a": "bf16", "dtype_b": "bf16", "dtype_c": "bf16", "dtype_acc": "fp32"})
    spec = next(s for s in enumerate_catlass_specs(p, dp) if s.scheduler == "dataparallel" and s.dispatch_policy == "MmadPingpong" and s.l1_tile_shape == (128, 128, 128))
    _, ctx_tiny = _make_engine_and_ctx(dp_tiny_l1)
    sol = solve_catlass_tile(spec, p, dp)
    r_per = lower_catlass_periodic(spec, p, dp, sol)
    r_str = lower_catlass_streaming(spec, p, dp, sol)
    with pytest.raises(TileInfeasibleError):
        r_per.program.with_context(dp_tiny_l1, ctx_tiny)
    with pytest.raises(TileInfeasibleError):
        r_str.program.with_context(dp_tiny_l1, ctx_tiny)
    # Compatible with_context keeps summary bound
    _, ctx_ok = _make_engine_and_ctx(dp)
    rebound = r_per.program.with_context(dp, ctx_ok)
    assert rebound.summary is r_per.summary
    # Mutex & Split-K bitwise parity
    spec_mut = next(s for s in enumerate_catlass_specs(p, dp) if s.dispatch_policy == "MmadPingpongMutex" and s.l1_tile_shape == (128, 128, 128))
    _run_oracle_vs_periodic(dp, p, spec_mut, _warm_ab_view(dp, p), live=True)
    # AttnRes 8 KiB reserve & SKU tag alignment
    assert ATTN_RES_SYSTEM_RESERVED_UB_BYTES == 8 * 1024
    assert "ascend950dt_9581" in _ARCH35_HIGH_BW_SKU_TAGS
    assert "ascend950pr_958b" in _ARCH35_BASE_SKU_TAGS
    dp_full = _a5_datapath(aic=32, l2_bytes=128 * 1024 * 1024)
    attn_desc = describe_dsl_kernel("dsl.block_attn_res_update_rms_norm", {"tokens": 64, "hidden_size": 7168, "dtype": "bf16"}, dp_full)
    assert attn_desc[0].workspace_bytes_total >= 0


def _run_widened_cohort_parity(
    dp,
    kp: KernelProgram,
    *,
    backend: str = "c",
    mid_horizon_ms: float | None = None,
    require_native: bool = True,
) -> tuple[Engine, Engine]:
    eng_py, _ = _make_engine_and_ctx(dp, backend="python", with_pools=False)
    eng_cand, _ = _make_engine_and_ctx(dp, backend=backend, with_pools=False)
    done_by_eng = []
    for e in (eng_py, eng_cand):
        rdy = e.future("rdy")
        e.resolve(rdy)
        done_by_eng.append((e, kp.start(e, "wcoh", rdy)))
    if mid_horizon_ms is not None:
        for e, done in done_by_eng:
            e.advance(until=(done,), horizon=mid_horizon_ms)
        _assert_engine_bitwise_parity(eng_py, eng_cand, require_deliveries=True)
    for e, done in done_by_eng:
        e.advance(until=(done,))
    if require_native:
        _assert_recorded_c_native(eng_cand)
    _assert_engine_bitwise_parity(eng_py, eng_cand, require_deliveries=True)
    return eng_py, eng_cand


def test_track_c2_smooth_straddling_bulk_and_widened_cohort_locks() -> None:
    """Lock smooth-knee + 512B line-straddling bulk lowering and recorded C11 widened-cohort parity."""
    # 1. Smooth-knee + 512B L2 line-straddling (row_bytes=256B) static lowering 0-ULP parity vs streaming
    dp = _a5_datapath(aic=4, l2_bytes=512 * 1024)
    p = matrix_problem({"m": 128, "n": 1024, "k": 1024, "dtype_a": "bf16", "dtype_b": "bf16", "dtype_c": "bf16", "dtype_acc": "fp32"})
    spec = next(s for s in enumerate_catlass_specs(p, dp) if s.scheduler == "dataparallel" and s.dispatch_policy == "MmadPingpong" and s.l1_tile_shape == (128, 128, 128))
    sweep = {256 * 1024: 8.0e12, 1024 * 1024: 2.0e12}
    for wa in (True, False):
        v_ref = AdmissionMemoryView({0: 512 * 1024}, memory_access=dp.memory_access, ws_sweep=sweep, write_allocate=wa)
        v_cand = deepcopy(v_ref)
        _, ctx_r = _make_engine_and_ctx(dp)
        _, ctx_c = _make_engine_and_ctx(dp)
        sol_r = solve_catlass_tile(spec, p, dp, memory_view=v_ref, die=0)
        sol_c = solve_catlass_tile(spec, p, dp, memory_view=v_cand, die=0)
        r_ref = lower_catlass_streaming(spec, p, dp, sol_r, context=ctx_r, memory_view=v_ref, die=0, live_admission=False)
        r_cand = lower_catlass_periodic(spec, p, dp, sol_c, context=ctx_c, memory_view=v_cand, die=0, live_admission=False)
        assert r_cand.summary == r_ref.summary
        assert float(r_cand.summary.realized_hbm_delivered_bytes).hex() == float(r_ref.summary.realized_hbm_delivered_bytes).hex()
        assert float(r_cand.summary.dram_bus_service_bytes).hex() == float(r_ref.summary.dram_bus_service_bytes).hex()
        assert v_cand.residency_fingerprint(0) == v_ref.residency_fingerprint(0)

    # 2. Identical-placement uncoupled widened cohorts preserve 0-ULP C11 parity on recorded native steps
    units = (0, 1, 2, 3)
    members = {"mte1": tuple((u,) for u in units)}
    kp_base = KernelProgram((
        Stage(
            "l0a", {"mte1": 4.0 * 32768.0}, caps={"mte1": 4.0 * 1.0e9},
            placement={"mte1": units}, cohort_size=4, cohort_widened=("mte1",),
            cohort_members=members, deliveries=(("l0a_bytes", 131072.0),),
        ),
        Stage(
            "l0b", {"mte1": 4.0 * 49152.0}, caps={"mte1": 4.0 * 1.0e9},
            placement={"mte1": units}, cohort_size=4, cohort_widened=("mte1",),
            cohort_members=members, deliveries=(("l0b_bytes", 196608.0),),
        ),
    ))
    _, eng_c = _run_widened_cohort_parity(dp, kp_base, backend="c", require_native=True)
    assert eng_c.accel_status()["native_steps"] >= 2

    # 3. Cap ties (0.15e9 == 0.15e9), exact boundary rate (mc == 0.35e9 == share), solo boundary
    #    (mc == cap_pool == 1.0e9), remainder waves, and mid-wave partial delivery parity
    kp_ties = KernelProgram((
        Stage(
            "tie_a", {"mte1": 4.0 * 15000.0}, caps={"mte1": 4.0 * 0.15e9},
            placement={"mte1": units}, cohort_size=4, cohort_widened=("mte1",),
            cohort_members=members, deliveries=(("tie_a_bytes", 60000.0),),
        ),
        Stage(
            "tie_b", {"mte1": 4.0 * 24000.0}, caps={"mte1": 4.0 * 0.15e9},
            placement={"mte1": units}, cohort_size=4, cohort_widened=("mte1",),
            cohort_members=members, deliveries=(("tie_b_bytes", 96000.0),),
        ),
        Stage(
            "bound_c", {"mte1": 4.0 * 35000.0}, caps={"mte1": 4.0 * 0.35e9},
            placement={"mte1": units}, cohort_size=4, cohort_widened=("mte1",),
            cohort_members=members, deliveries=(("bound_c_bytes", 140000.0),),
        ),
        Stage(
            "tail_d", {"mte1": 4.0 * 90000.0}, caps={"mte1": 4.0 * 1.0e9},
            placement={"mte1": units}, cohort_size=4, cohort_widened=("mte1",),
            cohort_members=members, deliveries=(("tail_d_bytes", 360000.0),),
        ),
    ))
    _, eng_ties = _run_widened_cohort_parity(
        dp, kp_ties, backend="c", mid_horizon_ms=1.1e-4, require_native=True,
    )
    assert eng_ties.accel_status()["native_steps"] >= 4

    # 4. Multi-unit-per-member widened cohort (u_len=8, coh=4, cap_pool=2.0e9) + mid-flight cap tie
    aiv_units = tuple(range(8))
    aiv_members = {"mte2_aiv": ((0, 1), (2, 3), (4, 5), (6, 7))}
    kp_aiv = KernelProgram((
        Stage(
            "w_cap", {"mte2_aiv": 4.0 * 16000.0}, caps={"mte2_aiv": 4.0 * 0.4e9},
            placement={"mte2_aiv": aiv_units}, cohort_size=4, cohort_widened=("mte2_aiv",),
            cohort_members=aiv_members, deliveries=(("w_cap_bytes", 64000.0),),
        ),
        Stage(
            "w_bound", {"mte2_aiv": 4.0 * 52000.0}, caps={"mte2_aiv": 4.0 * 0.8e9},
            placement={"mte2_aiv": aiv_units}, cohort_size=4, cohort_widened=("mte2_aiv",),
            cohort_members=aiv_members, deliveries=(("w_bound_bytes", 208000.0),),
        ),
        Stage(
            "w_tail", {"mte2_aiv": 4.0 * 116000.0}, caps={"mte2_aiv": 4.0 * 2.0e9},
            placement={"mte2_aiv": aiv_units}, cohort_size=4, cohort_widened=("mte2_aiv",),
            cohort_members=aiv_members, deliveries=(("w_tail_bytes", 464000.0),),
        ),
        Stage(
            "w_next", {"mte2_aiv": 4.0 * 28000.0}, after=("w_cap",), caps={"mte2_aiv": 4.0 * 0.8e9},
            placement={"mte2_aiv": aiv_units}, cohort_size=4, cohort_widened=("mte2_aiv",),
            cohort_members=aiv_members, deliveries=(("w_next_bytes", 112000.0),),
        ),
    ))
    _, eng_aiv = _run_widened_cohort_parity(dp, kp_aiv, backend="c", require_native=True)
    assert eng_aiv.accel_status()["native_steps"] >= 4

    # 5. Non-power-of-two cohort (coh=3) 3-way repeating-fraction remainder waves (cap_pool/3 -> /2 -> /1)
    dp3 = _a5_datapath(aic=3, l2_bytes=512 * 1024)
    units3 = (0, 1, 2)
    members3 = {"mte1": tuple((u,) for u in units3)}
    kp_rem3 = KernelProgram((
        Stage(
            "rem_a", {"mte1": 3.0 * 17000.0}, caps={"mte1": 3.0 * 1.0e9},
            placement={"mte1": units3}, cohort_size=3, cohort_widened=("mte1",),
            cohort_members=members3, deliveries=(("rem_a_bytes", 51000.0),),
        ),
        Stage(
            "rem_b", {"mte1": 3.0 * 31000.0}, caps={"mte1": 3.0 * 1.0e9},
            placement={"mte1": units3}, cohort_size=3, cohort_widened=("mte1",),
            cohort_members=members3, deliveries=(("rem_b_bytes", 93000.0),),
        ),
        Stage(
            "rem_c", {"mte1": 3.0 * 53000.0}, caps={"mte1": 3.0 * 1.0e9},
            placement={"mte1": units3}, cohort_size=3, cohort_widened=("mte1",),
            cohort_members=members3, deliveries=(("rem_c_bytes", 159000.0),),
        ),
    ))
    _, eng_rem3 = _run_widened_cohort_parity(dp3, kp_rem3, backend="c", require_native=True)
    assert eng_rem3.accel_status()["native_steps"] >= 3


def test_periodic_live_and_widened_cohort_fallback_backends_preserve_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover backend='auto' and backend='python' fallback paths separately from C11 native sign-off."""
    dp_live = _a5_datapath(aic=4, l2_bytes=16 * 1024 * 1024)
    p = matrix_problem({"m": 128, "n": 512, "k": 2560, "dtype_a": "bf16", "dtype_b": "bf16", "dtype_c": "bf16", "dtype_acc": "fp32"})
    spec = next(s for s in enumerate_catlass_specs(p, dp_live) if s.scheduler == "dataparallel" and s.dispatch_policy == "MmadPingpong" and s.l1_tile_shape == (128, 128, 128))
    _, _, _, e_auto_live, _, _ = _run_oracle_vs_periodic(
        dp_live, p, spec, _warm_ab_view(dp_live, p), backend="auto", live=True,
    )
    assert e_auto_live._live_read_skips_applied > 0
    assert e_auto_live._live_read_skip_last_cycles >= 2

    dp = _a5_datapath(aic=4, l2_bytes=512 * 1024)
    units = (0, 1, 2, 3)
    members = {"mte1": tuple((u,) for u in units)}
    kp = KernelProgram((
        Stage(
            "l0a", {"mte1": 4.0 * 32768.0}, caps={"mte1": 4.0 * 1.0e9},
            placement={"mte1": units}, cohort_size=4, cohort_widened=("mte1",),
            cohort_members=members, deliveries=(("l0a_bytes", 131072.0),),
        ),
        Stage(
            "l0b", {"mte1": 4.0 * 49152.0}, caps={"mte1": 4.0 * 1.0e9},
            placement={"mte1": units}, cohort_size=4, cohort_widened=("mte1",),
            cohort_members=members, deliveries=(("l0b_bytes", 196608.0),),
        ),
    ))
    _, eng_py = _run_widened_cohort_parity(dp, kp, backend="python", require_native=False)
    py_status = eng_py.accel_status()
    assert py_status["accel_backend"] == "python"
    assert py_status["native_steps"] == 0
    assert py_status["python_steps"] > 0

    try:
        with monkeypatch.context() as mp:
            mp.setenv("PATH", "")
            mp.delenv("MINDIE_SIM_CC", raising=False)
            accel_build.reset_build_memo()
            _, eng_auto = _run_widened_cohort_parity(dp, kp, backend="auto", require_native=False)
            auto_status = eng_auto.accel_status()
            assert auto_status["accel_backend"] == "python_fallback"
            assert auto_status["native_steps"] == 0
            assert auto_status["python_steps"] > 0
            with pytest.raises(AccelUnavailable, match="compiler_unavailable"):
                _make_engine_and_ctx(dp, backend="c", with_pools=False)
    finally:
        accel_build.reset_build_memo()


def _static_multiwave_fixture(*, l2_bytes: int = 16 * 1024 * 1024):
    dp = _a5_datapath(aic=4, l2_bytes=l2_bytes)
    p = matrix_problem({
        "m": 512, "n": 768, "k": 1024,
        "dtype_a": "bf16", "dtype_b": "bf16", "dtype_c": "bf16", "dtype_acc": "fp32",
    })
    spec = next(
        s for s in enumerate_catlass_specs(p, dp)
        if s.scheduler == "dataparallel" and s.dispatch_policy == "MmadPingpong" and supports_exact_periodic_catlass(s, p)
    )
    sol = solve_catlass_tile(spec, p, dp)
    return dp, p, spec, sol


def _spy_native_periodic_waves(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    _, raw_lib = accel_loader.load_accel_cdll()
    lib = accel_terms.bind_terms_abi(raw_lib)
    orig = lib.msim_ctx_run_periodic_waves
    calls: list[int] = []

    def _wrapped(*args):
        rc = orig(*args)
        calls.append(int(rc))
        return rc

    monkeypatch.setattr(lib, "msim_ctx_run_periodic_waves", _wrapped)
    return calls


def _packed_cube_works(packed) -> tuple[float, ...]:
    cube_idx = packed.res_names.index("cube")
    st = packed.struct
    return tuple(
        float(st.lnk_work[i])
        for i in range(st.n_plinks)
        if int(st.lnk_res[i]) == cube_idx
    )


def _assert_native_periodic_wave_steps(eng: Engine) -> dict:
    status = eng.accel_status()
    assert status["native_steps"] > 0, status
    assert status["native_steps"] == eng.advance_steps, status
    assert status["python_steps"] == 0, status
    assert status["native_epochs_executed"] > 0, status
    assert status["fallbacks"] == 0, status
    return status


def test_static_periodic_multiwave_c_native_bitwise_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lock 0-ULP parity between independent Python and cold-memo C11 static multi-wave execution."""
    dp, p, spec, sol = _static_multiwave_fixture()
    calls = _spy_native_periodic_waves(monkeypatch)

    # 1. Non-deferred run: independent backend="python" vs cold-memo backend="c" observing actual C11 call.
    accel_terms.reset_wave_run_memo()
    e_py, ctx_py = _make_engine_and_ctx(dp, backend="python", with_pools=True)
    e_c, ctx_c = _make_engine_and_ctx(dp, backend="c", with_pools=True)
    r_py = lower_catlass_periodic(spec, p, dp, sol, context=ctx_py, live_admission=False)
    r_c = lower_catlass_periodic(spec, p, dp, sol, context=ctx_c, live_admission=False)
    assert len(r_c.program.waves) > 4
    for eng, res in ((e_py, r_py), (e_c, r_c)):
        ready = eng.future("ready")
        eng.resolve(ready)
        eng.advance(until=(res.program.start(eng, "r0:i0:s0.l0.mm", ready),))
    assert e_py.accel_status()["accel_backend"] == "python"
    assert e_py.accel_status()["native_steps"] == 0
    assert calls == [0]
    _assert_native_periodic_wave_steps(e_c)
    _assert_engine_bitwise_parity(e_py, e_c, require_deliveries=True)
    assert dict(e_c.peak_allocated) == dict(e_py.peak_allocated)

    # 2. Identical deferred floor + horizon=0.0 schedule: independent Python vs cold-memo C11 at exact 0-ULP.
    accel_terms.reset_wave_run_memo()
    calls.clear()
    e_def_py, ctx_def_py = _make_engine_and_ctx(dp, backend="python", with_pools=True)
    e_def_c, ctx_def_c = _make_engine_and_ctx(dp, backend="c", with_pools=True)
    r_def_py = lower_catlass_periodic(spec, p, dp, sol, context=ctx_def_py, live_admission=False)
    r_def_c = lower_catlass_periodic(spec, p, dp, sol, context=ctx_def_c, live_admission=False)
    floor_evs = []
    for eng, res in ((e_def_py, r_def_py), (e_def_c, r_def_c)):
        ready_d = eng.submit("input_ready", release=0.0)
        floor_ev = eng.submit("operator:minimum", latency=0.001, after=(ready_d,))
        prog_ev = res.program.start(eng, "operator:body:body:program", ready_d)
        join_ev = eng.submit("operator:body_complete", after=(floor_ev, prog_ev))
        eng.advance(horizon=0.0)
        assert eng.now == 0.0 and not any(eng.serviced.values())
        eng.advance(until=(join_ev,))
        floor_evs.append(floor_ev)
    assert e_def_py.accel_status()["accel_backend"] == "python"
    assert calls == [0]
    _assert_native_periodic_wave_steps(e_def_c)
    assert floor_evs[1].time == 0.001
    assert floor_evs[1].time.hex() == floor_evs[0].time.hex()
    _assert_engine_bitwise_parity(e_def_py, e_def_c, require_deliveries=True)
    assert dict(e_def_c.peak_allocated) == dict(e_def_py.peak_allocated)


def test_static_periodic_multiwave_warm_memo_hit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Warm wave-run memo serves exact 0-ULP results without re-invoking C11."""
    dp, p, spec, sol = _static_multiwave_fixture()
    calls = _spy_native_periodic_waves(monkeypatch)
    accel_terms.reset_wave_run_memo()

    e_py, ctx_py = _make_engine_and_ctx(dp, backend="python", with_pools=True)
    e_cold, ctx_cold = _make_engine_and_ctx(dp, backend="c", with_pools=True)
    e_warm, ctx_warm = _make_engine_and_ctx(dp, backend="c", with_pools=True)
    for eng, ctx in ((e_py, ctx_py), (e_cold, ctx_cold)):
        prog = lower_catlass_periodic(spec, p, dp, sol, context=ctx, live_admission=False).program
        ready = eng.future("ready")
        eng.resolve(ready)
        eng.advance(until=(prog.start(eng, "r0:i0:s0.l0.mm", ready),))
    assert calls == [0]

    calls.clear()
    prog_warm = lower_catlass_periodic(spec, p, dp, sol, context=ctx_warm, live_admission=False).program
    ready_w = e_warm.future("ready")
    e_warm.resolve(ready_w)
    e_warm.advance(until=(prog_warm.start(e_warm, "r0:i0:s0.l0.mm", ready_w),))
    assert calls == []
    _assert_native_periodic_wave_steps(e_warm)
    _assert_engine_bitwise_parity(e_py, e_warm, require_deliveries=True)
    assert dict(e_warm.peak_allocated) == dict(e_py.peak_allocated)


def test_rebound_periodic_program_with_context_invalidates_native_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rebinding via with_context resets packed C11 ABI plans so halved compute peaks double cube work."""
    dp, p, spec, sol = _static_multiwave_fixture()
    calls = _spy_native_periodic_waves(monkeypatch)

    # 1. Fast same-HW with_context path: halving compute_peaks["bf16"] must double packed cube work.
    e_fast, ctx_fast = _make_engine_and_ctx(dp, backend="c", with_pools=True)
    prog_fast = lower_catlass_periodic(spec, p, dp, sol, context=ctx_fast, live_admission=False).program
    accel_terms.reset_wave_run_memo()
    ready_f = e_fast.future("ready")
    e_fast.resolve(ready_f)
    e_fast.advance(until=(prog_fast.start(e_fast, "r0:i0:s0.l0.mm", ready_f),))
    assert calls == [0]
    assert not prog_fast._rebound_cache
    packed_fast = _pack_native_wave_plan(prog_fast, e_fast)
    assert packed_fast is not None
    fast_cube_works = _packed_cube_works(packed_fast)
    assert fast_cube_works and all(w > 0.0 for w in fast_cube_works)

    ctx_slow = replace(
        ctx_fast,
        compute_peaks={**ctx_fast.compute_peaks, "bf16": ctx_fast.compute_peaks["bf16"] / 2.0},
    )
    prog_slow = prog_fast.with_context(dp, ctx_slow)
    assert prog_slow._native_plan_cache == {}
    assert prog_slow._native_plan_cache is not prog_fast._native_plan_cache

    e_slow_py, _ = _make_engine_and_ctx(dp, backend="python", with_pools=True)
    e_slow_c, _ = _make_engine_and_ctx(dp, backend="c", with_pools=True)
    accel_terms.reset_wave_run_memo()
    calls.clear()
    for eng in (e_slow_py, e_slow_c):
        ready = eng.future("ready")
        eng.resolve(ready)
        eng.advance(until=(prog_slow.start(eng, "r0:i0:s0.l0.mm", ready),))
    assert calls == [0]
    _assert_native_periodic_wave_steps(e_slow_c)
    _assert_engine_bitwise_parity(e_slow_py, e_slow_c, require_deliveries=True)
    assert abs(e_slow_c.serviced["cube"] - 2.0 * e_fast.serviced["cube"]) <= 2.0 * math.ulp(e_slow_c.serviced["cube"])

    packed_slow = _pack_native_wave_plan(prog_slow, e_slow_c)
    assert packed_slow is not None
    assert packed_slow.digest != packed_fast.digest
    slow_cube_works = _packed_cube_works(packed_slow)
    assert len(slow_cube_works) == len(fast_cube_works)
    for w_fast, w_slow in zip(fast_cube_works, slow_cube_works):
        assert w_slow.hex() == (2.0 * w_fast).hex()

    # 2. Cached-geometry with_context path (reusing _rebound_cache) must also reset packed ABI plans.
    dp_alt = _a5_datapath(aic=4, l2_bytes=8 * 1024 * 1024)
    e_alt_fast, ctx_alt_fast = _make_engine_and_ctx(dp_alt, backend="c", with_pools=True)
    prog_alt_fast = prog_fast.with_context(dp_alt, ctx_alt_fast)
    assert prog_fast._rebound_cache
    _bind_hbm_bus_on_engine(e_alt_fast, prog_alt_fast.hbm_bus)
    packed_alt_fast = _pack_native_wave_plan(prog_alt_fast, e_alt_fast)
    assert packed_alt_fast is not None
    alt_fast_works = _packed_cube_works(packed_alt_fast)

    ctx_alt_slow = replace(
        ctx_alt_fast,
        compute_peaks={**ctx_alt_fast.compute_peaks, "bf16": ctx_alt_fast.compute_peaks["bf16"] / 2.0},
    )
    prog_alt_slow = prog_fast.with_context(dp_alt, ctx_alt_slow)
    assert prog_alt_slow._native_plan_cache == {}
    assert prog_alt_slow._native_plan_cache is not prog_alt_fast._native_plan_cache
    e_alt_py, _ = _make_engine_and_ctx(dp_alt, backend="python", with_pools=True)
    e_alt_c, _ = _make_engine_and_ctx(dp_alt, backend="c", with_pools=True)
    accel_terms.reset_wave_run_memo()
    calls.clear()
    for eng in (e_alt_py, e_alt_c):
        ready = eng.future("ready")
        eng.resolve(ready)
        eng.advance(until=(prog_alt_slow.start(eng, "r0:i0:s0.l0.mm", ready),))
    assert calls == [0]
    _assert_native_periodic_wave_steps(e_alt_c)
    _assert_engine_bitwise_parity(e_alt_py, e_alt_c, require_deliveries=True)
    packed_alt_slow = _pack_native_wave_plan(prog_alt_slow, e_alt_c)
    assert packed_alt_slow is not None
    for w_fast, w_slow in zip(alt_fast_works, _packed_cube_works(packed_alt_slow)):
        assert w_slow.hex() == (2.0 * w_fast).hex()

    # 3. Engine validation before packed-plan reuse rejects unit, policy, or HBM-bus-alias drift.
    e_fifo, _ = _make_engine_and_ctx(dp, backend="c", with_pools=True)
    _bind_hbm_bus_on_engine(e_fifo, prog_fast.hbm_bus)
    e_fifo.resources["cube"] = Resource("cube", e_fifo.resources["cube"].rate, units=dp.aic_count, policy="fifo")
    assert accel_terms.run_native_periodic_waves(e_fifo, packed_fast) is None
    e_units, _ = _make_engine_and_ctx(dp, backend="c", with_pools=True)
    _bind_hbm_bus_on_engine(e_units, prog_fast.hbm_bus)
    e_units.resources["cube"] = Resource("cube", e_units.resources["cube"].rate, units=dp.aic_count + 1)
    assert accel_terms.run_native_periodic_waves(e_units, packed_fast) is None
    e_bus, _ = _make_engine_and_ctx(dp, backend="c", with_pools=True)
    _bind_hbm_bus_on_engine(e_bus, prog_fast.hbm_bus)
    e_bus._hbm_bus_aliases = {"hbm": replace(prog_fast.hbm_bus, alpha_rw=0.5)}
    assert accel_terms.run_native_periodic_waves(e_bus, packed_fast) is None
