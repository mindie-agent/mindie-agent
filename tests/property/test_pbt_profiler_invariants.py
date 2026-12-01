# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Property-based invariants for `mindie_profiler` (HBM envelope, ABI honesty, rank merge, DFX cap, AST DAG)."""

from __future__ import annotations

import ast
import io
import json
import random
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mindie_agent.profiler.bench import abi
from mindie_agent.profiler.bench.campaign_runner import (
    _build_skipped_non_participant_entry,
    _merge_world_case_records,
    _subgraph_participates,
)
from mindie_agent.profiler.sources import _dfx_trace
from mindie_agent.profiler.sources.events import ProfilerUsageError

from ._pbt import for_all

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILER_ROOT = REPO_ROOT / "mindie_agent" / "profiler"


def _no_shrink(_value: Any) -> Iterator[Any]:
    return iter(())


# ---------------------------------------------------------------------------
# S5C: Dynamic HBM envelope property (mindie_profiler.bench.abi.vram_budget)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_s5c_vram_budget_envelope_and_monotonicity() -> None:
    """`vram_budget(free_bytes)` satisfies the exact S0 envelope and is monotonically non-decreasing."""
    gib = abi.GIB
    reserve = abi.S0_VRAM_RESERVE_BYTES
    ratio = abi.S0_VRAM_CAP_RATIO
    assert reserve == 4 * (1024**3)
    assert ratio == pytest.approx(0.85)

    def _gen_free_bytes(rng: random.Random) -> int:
        regime = rng.choice(
            (
                "sub_4g",
                "boundary_4g",
                "just_above_4g",
                "crossover_27g",
                "a2_32g",
                "a3_64g",
                "a5_128g_plus",
            )
        )
        if regime == "sub_4g":
            return rng.randint(1, reserve - 1)
        if regime == "boundary_4g":
            return reserve
        if regime == "just_above_4g":
            return rng.randint(reserve + 1, 8 * gib)
        if regime == "crossover_27g":
            return rng.randint(25 * gib, 29 * gib)
        if regime == "a2_32g":
            return rng.randint(20 * gib, 32 * gib)
        if regime == "a3_64g":
            return rng.randint(40 * gib, 64 * gib)
        return rng.randint(96 * gib, 512 * gib)

    def _check_single(free_bytes: int) -> None:
        if free_bytes <= reserve:
            with pytest.raises(ProfilerUsageError, match="bench_vram_budget_exhausted"):
                abi.vram_budget(free_bytes)
            return

        res = abi.vram_budget(free_bytes)
        cap = int(res["cap_bytes"])
        upper_float = min(ratio * free_bytes, max(0, free_bytes - reserve))
        expected_int = min(int(free_bytes * ratio), free_bytes - reserve)
        assert res["measured"] is True
        assert res["cap_limit_bytes"] == cap
        assert 0 < cap <= upper_float
        assert cap == expected_int
        assert free_bytes - cap >= reserve

    for_all(
        _gen_free_bytes,
        _check_single,
        examples=100,
        name="s5c_vram_budget_envelope",
        shrink=_no_shrink,
    )

    def _gen_ordered_pair(rng: random.Random) -> tuple[int, int]:
        a = rng.randint(reserve + 1, 512 * gib)
        b = rng.randint(reserve + 1, 512 * gib)
        return (a, b) if a <= b else (b, a)

    def _check_monotonic(pair: tuple[int, int]) -> None:
        lo, hi = pair
        cap_lo = int(abi.vram_budget(lo)["cap_bytes"])
        cap_hi = int(abi.vram_budget(hi)["cap_bytes"])
        assert cap_lo <= cap_hi, f"Non-monotonic vram_budget: {lo}->{cap_lo} > {hi}->{cap_hi}"

    for_all(
        _gen_ordered_pair,
        _check_monotonic,
        examples=100,
        name="s5c_vram_budget_monotonic",
        shrink=_no_shrink,
    )


# ---------------------------------------------------------------------------
# S2A P1-5: ABI probe honesty property (mindie_profiler.bench.abi)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_s2a_p1_5_abi_probe_honesty_across_failure_modes() -> None:
    """Any mem_get_info/device_properties/canary/schema failure yields status!='ok', degraded=True, non-empty abi_errors."""

    def _gen_failure_case(rng: random.Random) -> dict[str, Any]:
        modes = rng.sample(
            (
                "mem_runtime_error",
                "mem_os_error",
                "props_runtime_error",
                "canary_mismatch",
                "canary_runtime_error",
                "overload_schema_error",
            ),
            k=rng.randint(1, 4),
        )
        # Ensure mem_runtime_error and mem_os_error don't both claim independent mem errors.
        if "mem_runtime_error" in modes and "mem_os_error" in modes:
            modes.remove("mem_os_error")
        if "canary_mismatch" in modes and "canary_runtime_error" in modes:
            modes.remove("canary_runtime_error")
        wrong_val = rng.choice((-10.0, 0.0, 1.5, 2.5, 42.75, 999.0))
        return {
            "ordinal": rng.randint(0, 7),
            "modes": modes,
            "wrong_canary_val": wrong_val,
            "expected_canary": round(rng.uniform(-100.0, 100.0), 3),
            "canary_tol": rng.choice((1e-5, 1e-4, 1e-3, 1e-2, 5e-2)),
            "canary_sign": rng.choice((-1.0, 1.0)),
            "canary_mult": rng.uniform(1.25, 10.0),
        }

    def _check(case: dict[str, Any]) -> None:
        _dfx_trace.reset(active=False)
        modes = set(case["modes"])
        ordinal = int(case["ordinal"])
        wrong_val = float(case["wrong_canary_val"])

        class _FakeScalar:
            def __init__(self, value: float) -> None:
                self._value = value

            def item(self) -> float:
                return self._value

        class _FakeNpu:
            def set_device(self, _ord: int) -> None:
                return None

            def mem_get_info(self) -> tuple[int, int]:
                if "mem_runtime_error" in modes:
                    raise RuntimeError("aclrtGetMemInfo failed: code 507001")
                if "mem_os_error" in modes:
                    raise OSError("device memory ioctl failed")
                return (32 * abi.GIB, 64 * abi.GIB)

            def get_device_properties(self, _ord: int) -> Any:
                if "props_runtime_error" in modes:
                    raise RuntimeError("aclrtGetDeviceProperties failed")
                return SimpleNamespace(name="Ascend910_9392", total_memory=64 * abi.GIB, cube_core_num=24)

        class _FakeTorch:
            float32 = "float32"

            def __init__(self, npu_surface: Any) -> None:
                self.npu = npu_surface

            def ones(self, *_args: Any, **_kwargs: Any) -> _FakeScalar:
                return _FakeScalar(1.0)

            def add(self, _a: Any, _b: Any) -> _FakeScalar:
                if "canary_runtime_error" in modes:
                    raise RuntimeError("npu vector_add dispatch error")
                if "canary_mismatch" in modes:
                    return _FakeScalar(wrong_val)
                return _FakeScalar(2.0)

        namespaces: dict[str, Any] = {}
        if "overload_schema_error" in modes:

            class _BrokenOverload:
                @property
                def _schema(self) -> str:
                    raise RuntimeError("corrupt schema metadata")

            class _BrokenPacket:
                def overloads(self) -> list[str]:
                    return ["default"]

                default = _BrokenOverload()

            namespaces["npu"] = SimpleNamespace(npu_quant_matmul=_BrokenPacket())

        fake_npu = _FakeNpu()
        fake_torch = _FakeTorch(fake_npu)
        receipt = abi.build_abi_receipt(
            environ={abi.LOCAL_RANK_ENV: str(ordinal)},
            torch=fake_torch,
            torch_npu=fake_npu,
            resolver=lambda idx: idx,
            namespaces=namespaces,
        )
        assert receipt["status"] != "ok"
        assert receipt["status"] == "degraded"
        assert receipt["degraded"] is True
        assert len(receipt["abi_errors"]) >= len(modes) >= 1

        summary = abi.collect_abi_summary(abi_receipt=receipt)
        assert summary["status"] != "ok"
        assert summary["degraded"] is True
        assert int(summary["abi_error_count"]) >= len(modes) >= 1

        # Direct run_numeric_canary mismatch check across arbitrary magnitudes & tolerances.
        exp_val = float(case["expected_canary"])
        tol = float(case["canary_tol"])
        scale = max(1.0, abs(exp_val))
        bad_actual = exp_val + float(case["canary_sign"]) * tol * scale * float(case["canary_mult"])
        canary_res = abi.run_numeric_canary(
            "pbt_canary", lambda: bad_actual, exp_val, tolerance=tol
        )
        assert canary_res["status"] == "mismatch"
        assert "torch_npu" not in sys.modules

    try:
        for_all(
            _gen_failure_case,
            _check,
            examples=50,
            name="s2a_p1_5_abi_probe_honesty",
            shrink=_no_shrink,
        )
    finally:
        _dfx_trace.reset(active=False)


# ---------------------------------------------------------------------------
# S5C M3b: Non-participant rank filtering & merge preference
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_s5c_m3b_non_participant_rank_filtering_and_merge_preference() -> None:
    """Active participant records ALWAYS beat skipped non-participant records regardless of rank order."""

    def _gen(rng: random.Random) -> dict[str, Any]:
        world_size = rng.randint(2, 16)
        case_count = rng.randint(1, 6)
        all_ranks = list(range(world_size))
        cases: list[dict[str, Any]] = []
        for idx in range(case_count):
            # Bias 70% of cases to exclude rank 0 so non-participant rank 0 is heavily exercised.
            if rng.random() < 0.7 and world_size >= 2:
                pool = all_ranks[1:]
                k = rng.randint(1, len(pool))
                participants = sorted(rng.sample(pool, k=k))
            else:
                k = rng.randint(0, world_size)
                participants = sorted(rng.sample(all_ranks, k=k))
            cases.append(
                {
                    "idx": idx,
                    "participants": participants,
                    "skip_dest": rng.choice(("skipped", "cases")),
                }
            )
        order_a = list(all_ranks)
        order_b = list(all_ranks)
        rng.shuffle(order_a)
        rng.shuffle(order_b)
        return {
            "world_size": world_size,
            "cases": cases,
            "order_a": order_a,
            "order_b": order_b,
        }

    def _check(sample: dict[str, Any]) -> None:
        world_size = int(sample["world_size"])
        cases = list(sample["cases"])
        per_rank_records: dict[int, dict[int, dict[str, Any]]] = {r: {} for r in range(world_size)}

        for case in cases:
            idx = int(case["idx"])
            participants = list(case["participants"])
            part_set = set(participants)
            case_meta = {
                "acquisition_uid": f"acq-{idx}",
                "case_id": f"case-{idx}",
                "canonical_key_digest": f"digest-{idx:04d}",
                "group_ranks": participants,
            }
            for r in range(world_size):
                if participants:
                    assert _subgraph_participates(case_meta, r) is (r in part_set)
                    assert _subgraph_participates({"participants": participants}, r) is (r in part_set)
                if r in part_set:
                    per_rank_records[r][idx] = {
                        "dest": "cases",
                        "entry": {
                            "case_id": f"case-{idx}",
                            "status": "ok",
                            "rank": r,
                            "non_participant": False,
                            "measured_ns": 1000 + r,
                        },
                        "rows": [{"case_id": f"case-{idx}", "rank": r}],
                        "index_entry": None,
                        "hit": False,
                        "executed": True,
                    }
                else:
                    skipped_entry = _build_skipped_non_participant_entry(
                        case_meta,
                        rank=r,
                        participating_ranks=participants,
                        observed_clock_mhz=None,
                    )
                    per_rank_records[r][idx] = {
                        "dest": str(case["skip_dest"]),
                        "entry": skipped_entry,
                        "rows": [],
                        "index_entry": None,
                        "hit": False,
                        "executed": False,
                    }

        def _run_merge(gather_order: list[int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            class _FakeDist:
                def all_gather_object(self, out_list: list[Any], _local: Any) -> None:
                    for pos, rk in enumerate(gather_order):
                        out_list[pos] = (rk, per_rank_records[rk])

            runtime = SimpleNamespace(dist=_FakeDist())
            cases_out, blocked_out, _diag, _rows, _idx_entries, _hits, _exec, is_leader = (
                _merge_world_case_records(
                    per_rank_records[0],
                    plan_case_count=len(cases),
                    rank=0,
                    world_size=world_size,
                    runtime=runtime,
                )
            )
            assert is_leader is True
            return cases_out, blocked_out

        cases_a, blocked_a = _run_merge(list(sample["order_a"]))
        cases_b, blocked_b = _run_merge(list(sample["order_b"]))
        assert cases_a == cases_b, "Merged participant records must be invariant to rank gather order"
        assert blocked_a == blocked_b

        by_case_id = {entry["case_id"]: entry for entry in (*cases_a, *blocked_a)}
        assert len(by_case_id) == len(cases)
        for case in cases:
            cid = f"case-{case['idx']}"
            winner = by_case_id[cid]
            participants = list(case["participants"])
            if participants:
                assert winner["status"] == "ok", (
                    f"Skipped non-participant beat active participant for {cid}: {winner}"
                )
                assert winner["rank"] == min(participants)
                assert any(e["case_id"] == cid for e in cases_a)
            else:
                assert winner["status"] == "skipped_non_participant"
                assert winner["rank"] == 0

    for_all(
        _gen,
        _check,
        examples=50,
        name="s5c_m3b_non_participant_merge_preference",
        shrink=_no_shrink,
    )


# ---------------------------------------------------------------------------
# S2A P2-1: DFX sentinel <= 2048 B byte cap
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_pbt_s2a_p2_1_dfx_sentinel_strict_2048_byte_cap() -> None:
    """Emitted DFX sentinel stays strictly <= 2048 UTF-8 bytes even with 100..1024 missing ranks and huge diagnostics."""
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789_-:/\\ \"'\n\r测试"

    def _rand_text(rng: random.Random, lo: int, hi: int) -> str:
        return "".join(rng.choices(alphabet, k=rng.randint(lo, hi)))

    def _gen(rng: random.Random) -> dict[str, Any]:
        missing_count = rng.choice(
            (0, rng.randint(1, 32), rng.randint(100, 300), rng.randint(512, 1024))
        )
        max_rank = max(missing_count * 2, 1024)
        missing_ranks = rng.sample(range(max_rank), k=missing_count)
        degraded_count = rng.choice((0, rng.randint(1, 6), rng.randint(12, 36)))
        dropped_count = rng.choice((0, rng.randint(1, 6), rng.randint(12, 36)))
        return {
            "op_id": _rand_text(rng, 4, 240).replace("\n", "").replace("\r", ""),
            "command": _rand_text(rng, 4, 180).replace("\n", "").replace("\r", ""),
            "lock_key": _rand_text(rng, 4, 180).replace("\n", "").replace("\r", ""),
            "missing_ranks": missing_ranks,
            "degraded_msgs": [
                (f"code_{i}", _rand_text(rng, 80, 320)) for i in range(degraded_count)
            ],
            "dropped_reasons": [_rand_text(rng, 80, 260) for _ in range(dropped_count)],
            "exit_code": rng.choice((0, 1, 2, 124)),
        }

    def _check(sample: dict[str, Any]) -> None:
        _dfx_trace.reset(op_id=sample["op_id"], active=True)
        for phase in _dfx_trace.PHASE_KEYS:
            _dfx_trace.record_phase(phase, 12.345)
        _dfx_trace.record_lock_wait(sample["lock_key"], 4.5)
        for code, detail in sample["degraded_msgs"]:
            _dfx_trace.record_degraded(code, detail)
        _dfx_trace.record_integrity(
            missing_ranks=sample["missing_ranks"],
            dropped_records=len(sample["dropped_reasons"]),
            dropped_reasons=sample["dropped_reasons"],
            incomplete_window=bool(sample["missing_ranks"]),
        )

        buf = io.StringIO()
        line = _dfx_trace.emit_sentinel(
            buf, command=sample["command"], exit_code=int(sample["exit_code"])
        )
        assert line is not None
        assert line == buf.getvalue()
        raw_bytes = line.encode("utf-8")
        assert len(raw_bytes) <= _dfx_trace.MAX_SENTINEL_BYTES == 2048, (
            f"DFX sentinel exceeded 2048 bytes: {len(raw_bytes)} B"
        )
        assert line.startswith(f"{_dfx_trace.SENTINEL} ")
        assert line.endswith("\n")
        assert "\n" not in line[:-1] and "\r" not in line

        payload = json.loads(line[len(_dfx_trace.SENTINEL) + 1 :])
        assert payload["schema"] == _dfx_trace.SCHEMA
        assert payload["component"] == _dfx_trace.COMPONENT
        assert payload["degraded"] is bool(sample["degraded_msgs"])
        integ = payload["profiler_integrity"]
        assert integ["missing_ranks_total"] == len(sample["missing_ranks"])
        assert len(integ["missing_ranks"]) <= _dfx_trace.MISSING_RANKS_PREVIEW_MAX

    try:
        for_all(
            _gen,
            _check,
            examples=60,
            name="s2a_p2_1_dfx_sentinel_byte_cap",
            shrink=_no_shrink,
        )
    finally:
        _dfx_trace.reset(active=False)


# ---------------------------------------------------------------------------
# Wave P1A: Profiler AST DAG acyclicity, root hygiene & zero top-level torch
# ---------------------------------------------------------------------------


def _tarjan_cyclic_sccs(graph: Mapping[str, set[str]]) -> list[tuple[str, ...]]:
    """Return all strongly connected components containing a cycle (size > 1 or self-loop)."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cyclic: list[tuple[str, ...]] = []

    def _strongconnect(node: str) -> None:
        nonlocal index_counter
        indices[node] = index_counter
        lowlink[node] = index_counter
        index_counter += 1
        stack.append(node)
        on_stack.add(node)

        for nxt in sorted(graph.get(node, ())):
            if nxt not in indices:
                _strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])

        if lowlink[node] == indices[node]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == node:
                    break
            if len(comp) > 1 or node in graph.get(node, ()):
                cyclic.append(tuple(sorted(comp)))

    for v in sorted(graph):
        if v not in indices:
            _strongconnect(v)
    return cyclic


def _build_profiler_internal_import_graph(root: Path) -> tuple[dict[str, Path], dict[str, set[str]]]:
    modules: dict[str, Path] = {}
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if rel.parts[0] == "observed_contracts":
            continue
        if rel.name == "__init__.py":
            mod = (
                "mindie_profiler"
                if len(rel.parts) == 1
                else 'mindie_agent.profiler.' + ".".join(rel.parts[:-1])
            )
        else:
            mod = 'mindie_agent.profiler.' + ".".join((*rel.parts[:-1], rel.stem))
        modules[mod] = path

    graph: dict[str, set[str]] = {m: set() for m in modules}
    for mod, path in modules.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        is_pkg = path.name == "__init__.py"
        pkg_parts = mod.split(".") if is_pkg else mod.split(".")[:-1]
        edges = graph[mod]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in modules and alias.name != mod:
                        edges.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                lvl = node.level or 0
                if lvl > 0:
                    base = pkg_parts[: len(pkg_parts) - (lvl - 1)]
                    target_base = ".".join(
                        base + (node.module.split(".") if node.module else [])
                    )
                else:
                    target_base = node.module or ""
                if target_base in modules and target_base != mod:
                    edges.add(target_base)
                for alias in node.names:
                    cand = f"{target_base}.{alias.name}" if target_base else alias.name
                    if cand in modules and cand != mod:
                        edges.add(cand)
    return modules, graph


def _collect_top_level_forbidden_imports(path: Path, forbidden: frozenset[str]) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[str] = []

    def _walk_module_scope(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, ast.If):
            test = node.test
            if (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
            ):
                return
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".", 1)[0]
                if root_pkg in forbidden:
                    hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".", 1)[0]
            if root_pkg in forbidden:
                hits.append(node.module)
        for child in ast.iter_child_nodes(node):
            _walk_module_scope(child)

    _walk_module_scope(tree)
    return hits


@pytest.mark.tier0
def test_pbt_wave_p1a_profiler_ast_dag_acyclicity_root_hygiene_and_zero_torch() -> None:
    """Profiler non-`observed_contracts` import DAG has 0 cyclic SCCs, strictly 2 root `.py` files, and 0 top-level torch imports."""
    # 1. Soundness property of Tarjan SCC detector on random synthetic DAGs and cyclic graphs.
    def _gen_graph(rng: random.Random) -> dict[str, Any]:
        n = rng.randint(4, 14)
        nodes = [f"m{i}" for i in range(n)]
        graph: dict[str, set[str]] = {u: set() for u in nodes}
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.35:
                    graph[nodes[i]].add(nodes[j])
        inject_cycle = rng.random() < 0.5
        cycle_nodes: list[str] = []
        if inject_cycle:
            k = rng.randint(2, min(5, n))
            cycle_nodes = sorted(rng.sample(nodes, k=k))
            for idx in range(k):
                graph[cycle_nodes[idx]].add(cycle_nodes[(idx + 1) % k])
        return {"graph": graph, "inject_cycle": inject_cycle, "cycle_nodes": set(cycle_nodes)}

    def _check_tarjan(case: dict[str, Any]) -> None:
        sccs = _tarjan_cyclic_sccs(case["graph"])
        if case["inject_cycle"]:
            assert sccs, "Tarjan failed to detect injected cycle"
            merged = set().union(*sccs)
            assert case["cycle_nodes"].issubset(merged)
        else:
            assert sccs == [], f"Tarjan falsely reported cycle on DAG: {sccs}"

    for_all(_gen_graph, _check_tarjan, examples=40, name="wave_p1a_tarjan_soundness", shrink=_no_shrink)

    # 2. Real `src/mindie_profiler/` non-observed_contracts AST DAG must have 0 cyclic SCCs.
    modules, graph = _build_profiler_internal_import_graph(PROFILER_ROOT)
    assert len(modules) >= 100
    cyclic_sccs = _tarjan_cyclic_sccs(graph)
    assert cyclic_sccs == [], 'Cyclic SCCs found in mindie_agent/profiler/: '

    # 3. Root directory must contain STRICTLY 2 `.py` files: `__init__.py` and `__main__.py`.
    root_py_files = sorted(p.name for p in PROFILER_ROOT.glob("*.py"))
    assert root_py_files == ["__init__.py", "__main__.py"], (
        'Unexpected root .py files in mindie_agent/profiler/: '
    )

    # 4. Zero top-level `torch` or `torch_npu` imports across `src/mindie_profiler/`.
    forbidden = frozenset({"torch", "torch_npu"})
    violations: list[tuple[str, list[str]]] = []
    for path in sorted(PROFILER_ROOT.rglob("*.py")):
        hits = _collect_top_level_forbidden_imports(path, forbidden)
        if hits:
            violations.append((str(path.relative_to(PROFILER_ROOT)), hits))
    assert violations == [], f"Forbidden top-level torch/torch_npu imports: {violations}"
