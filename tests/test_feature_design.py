# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent geometry, arithmetic and kernel acceptance gates for structural design."""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from typing import Literal, TypedDict, cast

import pytest
from mindie_agent.core.process import Deadline, ProcessSpec, run_owned
from mindie_agent.feature_design.algebra import (
    Job,
    LayerBill,
    Ledger,
    Load,
    Wave,
    access,
    layer_bill,
    matrices,
    ring,
    routing,
    visits,
)
from mindie_agent.feature_design.api import (
    MLA,
    Edge,
    Graph,
    Hardware,
    Layer,
    Matrix,
    Mesh,
    Packing,
    Policy,
    Precision,
    Work,
    catalog,
    checkpoint_names,
    checkpoints_for,
    descriptor,
    emit_lean_certificate,
    envelope,
    meshes,
    partition,
    read_graph,
    recipe,
    recommend,
    solve,
    solve_summary,
    verify_with_lean,
)
from mindie_agent.feature_design.catalog import conflict
from mindie_agent.feature_design.domain import NS, Choice
from mindie_agent.feature_design.quantization import STANDARD, Binding, _hf
from mindie_agent.feature_design.topology import boundaries, dependencies

ROOT = Path(__file__).resolve().parents[1]
LEAN = shutil.which("lean")
REQUIRE_LEAN = os.environ.get("MINDIE_REQUIRE_LEAN") == "1"
DS, KIMI, GLM, FLASH, QWEN = (
    "deepseek-v4.1-flash",
    "kimi-k3.1",
    "glm-5.3",
    "glm-5.3-flash",
    "qwen4-35b-a3b",
)
# Independently counted raw parameters and state from the archived weight inventory.
P0 = {
    DS: ({"swa": 2, "csa2_c2": 18, "csa2_c1": 20}, 4, 8, 748494655088, 397312),
    KIMI: ({"kda": 69, "dsa": 24}, 24, 24, 2779663002208, 449372160),
    GLM: ({"dsa": 78}, 78, 21, 743377019904, 0),
    FLASH: ({"kda": 34, "dsa": 11}, 11, 11, 313326811966, 147664896),
    QWEN: ({"gdn": 30, "indexed_gqa": 10}, 10, 10, 55518065792, 64557056),
}


# Narrow JSON views for the independent checks below. Unknown fields are not
# used by the cost, feasibility or dominance oracle.
class _Pressure(TypedDict):
    schema: str
    model: object
    hardware: dict[str, int]
    precision: dict[str, object]
    workload: dict[str, int]
    slo: dict[str, int]
    assume: list[str]
    features: dict[str, object]
    search: dict[str, object]


class _Job(TypedDict):
    op: str
    work: list[int]
    ns: int
    children: list[int]
    terms: list[int]


class _Ledger(TypedDict):
    jobs: list[_Job]
    rates: list[int]
    terms: list[list[int]]
    term_columns: list[str]
    routing: list[list[object]]
    layers: list[list[int]]
    lanes: list[list[int]]
    storage: list[dict[str, object]]


class _Phase(TypedDict):
    work: dict[str, int]
    tokens_milli: int
    tps_upper: list[int] | None
    time_ns: int
    limit_ns: int
    cuts: list[int]
    stages: list[dict[str, int]]
    boundary_bytes: int
    crossings: list[list[int | str]]
    handoff_bytes: int
    job: int
    layers: list[list[int]]


class _Gap(TypedDict):
    resource: str
    demand: int
    limit: int
    reduce_by: list[int]


class _Prediction(TypedDict):
    kind: str
    parallel_positions: int
    step_jobs: list[int]
    resident_bytes: int
    serial_ns: int
    serial_steps: int
    cache_bytes: int
    feature_bytes: int
    feedback_bytes: int
    work: dict[str, int]
    job: int


class _Row(TypedDict):
    id: int
    can: str
    topology: int
    features: Choice
    hbm_bytes: int
    host_bytes: int
    commits_milli: int
    tpot_ns: list[int]
    prefill: _Phase
    decode: _Phase
    violations: list[_Gap]
    mtp: dict[str, int]
    conflict: str
    source_bounds: dict[str, int]
    missing: list[str]
    minimum_bandwidths: dict[str, int]
    max_collective_round_ns: int | None
    prediction: _Prediction
    quantization: str
    unsupported_modes: list[str]
    multiplicity: int
    screen: list[int]


class _Can(TypedDict):
    status: str
    witnesses: list[int]
    open: list[int]
    excluded: list[int]


class _Edit(TypedDict):
    plan: int
    changes: Choice


class _Must(TypedDict):
    forced_mechanisms: Choice
    minimum_values: dict[str, int]
    remaining_alternatives: dict[str, list[int | str | bool]]
    minimal_feature_sets: list[_Edit]
    minimum_bottleneck_reduction: _Gap
    common_reductions: list[_Gap]
    vllm_feature_mapping: list[dict[str, object]]


class _Switch(TypedDict):
    hbm_bytes: int
    latency_ns: list[int]
    plans: list[int]


class _Worth(TypedDict):
    pending: list[int]
    pareto: list[int]
    switching_thresholds: dict[str, list[_Switch]]
    quality_equivalence_assumed: bool


class _Scope(TypedDict):
    plans: list[int]
    can: _Can
    must: _Must
    worth: _Worth


class _Topology(TypedDict):
    mode: str
    prefill: dict[str, int]
    decode: dict[str, int]


class _Space(TypedDict):
    auto: bool
    statistics: dict[str, int]
    axes: list[tuple[str, list[int | bool | str]]]
    collapsed_axes: list[str]


class _Result(TypedDict):
    fixed: list[_Scope]
    joint: _Scope
    plans: list[_Row]
    ledger: _Ledger
    workload: dict[str, int]
    slo: dict[str, int]
    hardware: dict[str, int]
    topologies: list[_Topology]
    baseline: Choice
    derived_draft: bool
    space: _Space


def _solve(request: Mapping[str, object]) -> _Result:
    return cast(_Result, solve(dict(request)))


def benchmark(model: str) -> _Pressure:
    """A3-scale engineering envelope. Each time budget is fixed before solving."""
    devices = 64 if model == GLM else 32
    n = 131072 if model == QWEN else 32768

    def pack(bits: int) -> dict[str, int]:
        return dict(bits=bits, group_size=128, scale_bits=16, alignment_bytes=16)

    features: dict[str, object] = dict(
        chunk=[2048],
        output_tp=[4],
        shared_tp=[4],
        local_tp=[4],
        vocab_tp=[4],
        overlap=[False, True],
        drafts=[0, 2],
    )
    assumptions = []
    search: dict[str, object] = {"mesh": dict(tp=[1], pcp=[1], pp=[1], ep=[devices], etp=[1])}
    if model == GLM:
        features.update(
            output_tp=[4, 16],
            shared_tp=[8],
            local_tp=[4, 16],
            drafts=[0, 4],
            mla=["expand", "absorb"],
        )
        assumptions.append("independent_shared")
    elif model == KIMI:
        features.update(mla=["decode", "absorb"], local_tp=[4, 16])
    elif model == FLASH:
        features.update(mla=["expand", "decode", "absorb"])
    else:
        features.update(
            lookup=["hbm", "host", "shard"] if model == DS else ["hbm", "shard", "host"]
        )
        search["bandwidths"] = ["ingress", "fabric"]
        if model == QWEN:
            assumptions.append("include_pool_tail")
    return {
        "schema": "feature-design/2",
        "model": model,
        "hardware": dict(
            devices=devices,
            hbm_bytes=64 << 30,
            host_bytes=1 << 40,
            mac_per_s=240 * 10**12,
            hbm_bytes_per_s=16 * 10**11,
            fabric_bytes_per_s=392 * 10**9,
            ingress_bytes_per_s=32 * 10**9,
            collective_round_ns=100,
        ),
        "precision": dict(linear=pack(8), expert=pack(4), lookup=pack(8)),
        "workload": dict(
            batch=16,
            input_tokens=n,
            output_tokens=129,
            accepted_per_mille=750,
            draft_step_ns=300000,
            draft_weight_bytes=256 << 20,
        ),
        "slo": dict(
            ttft_ns=12 * NS * (n // 32768), tpot_ns=4000000, prefill_tps=48000, decode_tps=4000
        ),
        "assume": assumptions,
        "features": features,
        "search": search,
    }


@pytest.mark.parametrize("model", P0)
def test_catalog_geometry(model: str) -> None:
    g = read_graph(model)
    assert read_graph(json.loads(json.dumps(asdict(g)))) == g
    tags, kv, selectors, total, state = P0[model]
    assert Counter(x.tag for x in g.layers) == tags
    edges = Counter(e.kind for i, x in enumerate(g.layers) for e in x.edges if e.owner == i)
    assert (edges["kv"], edges["selection"]) == (kv, selectors)
    params = sum(
        m.rows * m.cols * m.copies * (x.experts if m.role == "expert" else 1)
        for x in g.layers
        for m in matrices(x, g.hidden, False)
    )
    tables = sum(e.rows * e.width for x in g.layers for e in x.edges if e.kind == "lookup")
    assert params + tables == total
    assert (
        sum(
            e.width * (4 if e.format == "fp32" else 2)
            for x in g.layers
            for e in x.edges
            if e.kind in {"state", "tail", "conv"}
        )
        == state
    )
    if model == KIMI:
        assert g.layers[3].routed_width == 3584
        assert g.layers[3].mla is not None and g.layers[3].mla.gated
    if model == DS:
        assert edges["candidates"] == 1 and edges["index"] == 4
        assert g.residual == 20480
        assert {e.format for x in g.layers for e in x.edges if e.kind == "kv"} == {"c1", "c2"}
    if model == FLASH:
        assert all(e.pool == 4 and e.tail for x in g.layers for e in x.edges if e.kind == "kv")
    if model == QWEN:
        assert "ple" in g.traits and "prepare" not in g.traits
        assert any(m.rows == 16 * 512 for m in g.layers[3].matrices if m.role == "attention")


def test_declarative_controls() -> None:
    rows = catalog()
    assert len(rows) == 5750 and len({x.primitive for x in rows}) == 70
    assert sum(x.status == "declared" for x in rows) == 1861
    assert Counter(x.surface for x in rows) == {
        "cli": 992,
        "env": 686,
        "additional_config": 237,
        "extension": 397,
        "config": 3438,
    }
    assert all(x.path and x.law and x.effect and x.source for x in rows)
    paths = {x.path for x in rows if x.surface == "additional_config" and x.status == "declared"}
    assert len(paths) == 214
    assert len([k for k in paths if not any(x.startswith(k + ".") for x in paths)]) == 186
    g = read_graph(GLM)
    assert "conflicts" in conflict({"mega_moe": True, "overlap": True}, g.traits)
    assert conflict({"mla": "absorb"}, read_graph(QWEN).traits)
    options = recommend(
        {
            "tp": 1,
            "dp": 16,
            "ep": 16,
            "pp": 2,
            "local_tp": 4,
            "output_tp": 8,
            "overlap": True,
            "drafts": 2,
        },
        g.traits,
        stage_sizes=(38, 40),
    )
    switches = {x["path"]: x["value"] for x in options if "value" in x}
    assert switches["VLLM_PP_LAYER_PARTITION"] == "38,40"
    assert switches["--speculative-config"] == {"method": "mtp", "num_speculative_tokens": 2}
    assert switches["additional_config.finegrained_tp_config.oproj_tensor_parallel_size"] == 8
    assert switches["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] == "0"
    # No model identifier or framework version enters this recommendation.
    proposal = recommend(
        {"kv": "hisparse", "disaggregate": True}, {"kv", "selector"}, pool="decode"
    )
    links = [x for x in proposal if x["path"] == "--kv-transfer-config"]
    assert len(links) == 1 and links[0]["adaptation"] == "needs_adapter"
    assert "MultiConnector" in str(links[0]["value"])


def test_row_packing_and_kpool() -> None:
    # 17 four-bit elements, two groups, separate scales and zero points.
    assert Packing(4, 16, 16, 4, 8).storage(3, 17, 2) == 6 * 16
    assert Packing.named("MXFP4").storage(2, 33) == 2 * (17 + 2)
    assert Packing.named("FP8").storage(2, 129) == 2 * (129 + 8)
    for stride, pool, tail in product((1, 2, 3), (2, 4), (False, True)):
        e = Edge("kv", 0, 8, stride=stride, limit=8, pool=pool, tail=tail)
        cumulative = 0
        for n in range(1, 100):
            rows = n // stride
            cumulative += min(8, rows // pool * pool) + (rows % pool if tail else 0)
            assert visits(n, e) == cumulative
    block = Edge("index", 0, 4, limit=16, block=8)
    assert visits(17, block) - visits(16, block) == 9
    assert visits(24, block) - visits(23, block) == 16
    assert ring(8, 1600) == Load(fabric=2800, rounds=14)


def _wave(policy: Policy, mesh: Mesh, work: Work) -> Wave:
    return Wave("decode", work, mesh, policy, Precision(), work.batch)


def test_serial_dispatch_shared_dag_and_conservation() -> None:
    # 2 jobs per rank. One 8-byte remote vector each way, one round apiece.
    layer = Layer("anonymous", (Matrix("expert", 4, 4), Matrix("shared", 4, 8)), (), 4, 2)
    graph = Graph(4, 4, (layer,))
    hw = Hardware(2, 1024, NS, NS, NS, NS, collective_round_ns=3)
    dag = Ledger(hw)

    def job(p: Policy) -> Job:
        w = _wave(p, Mesh(dp=2, ep=2), Work(2, 8, 2))
        return dag.jobs[layer_bill(dag, w, 0, layer, graph, False).job]

    serial = job(Policy())
    overlap = job(Policy(overlap=True))
    assert serial.load == overlap.load == Load(mac=64, hbm=160, fabric=16, rounds=2)
    assert serial.ns == (8 + 3) + 96 + (8 + 3) + 64
    assert overlap.ns == max((8 + 3) + 96 + (8 + 3), 64, 160)
    assert job(Policy(mega_moe=True)).ns == serial.ns - 32
    assert job(Policy(comm_overlap=True)).load.rounds == 4
    assert job(Policy(comm_overlap=True)).ns >= 160


def test_independent_dp_groups_do_not_share_one_wire() -> None:
    layer = Layer(
        "sparse",
        (Matrix("expert", 8, 4), Matrix("output", 4, 4)),
        (Edge("kv", 0, 16, mac=16, limit=4), Edge("lookup", 0, 8, limit=2, rows=100)),
        4,
        2,
    )
    g = Graph(4, 4, (layer,))

    def project(dp: int) -> Job:
        m = Mesh(tp=2, dp=dp, ep=2, dcp=2)
        w = _wave(Policy(lookup="host", kv="hisparse"), m, Work(2 * dp, 64, 2))
        dag = Ledger(Hardware(2 * dp, 2048, NS, NS, NS, NS, collective_round_ns=1))
        return dag.jobs[layer_bill(dag, w, 0, layer, g, False).job]

    assert project(1) == project(16)
    bill = project(16)
    assert bill.load.ingress == 2 * (2 * 16 + (2 + 1) * 32)
    assert bill.load.fabric == 2 * 16 + 2 * 8
    assert bill.load.rounds == 6


def test_shared_tensor_crosses_a_cut_once_per_producer() -> None:
    g = Graph(
        4,
        8,
        tuple(Layer("pass", (), (Edge("selection", 0, 3), Edge("kv", 0, 8))) for _ in range(5)),
    )
    deps = dependencies(g, frozenset())
    assert len(deps.optimistic) == 2
    w = _wave(Policy(), Mesh(pp=3, cuts=(1, 2)), Work(1, 8, 2))
    edges = [(s, w.wire(g, s)) for s in deps.optimistic]
    assert boundaries(5, 16, edges) == (16 + 12 + 9 * 16,) * 4
    q = benchmark(DS)
    q["model"] = asdict(g)
    q["precision"] = {}
    q["features"] = {}
    q["search"] = {"mesh": {"cuts": [1, 2]}}
    q["hardware"]["devices"] = 3
    q["workload"].update(batch=1, input_tokens=8, output_tokens=2)
    p = _solve(json.loads(json.dumps(q)))["plans"][0]
    assert p["decode"]["cuts"] == [1, 2]
    assert p["decode"]["boundary_bytes"] == 2 * (16 + 12 + 9 * 16)
    assert p["decode"]["stages"][-1]["boundary_bytes"] == 0


def test_mla_reassociation_and_gate() -> None:
    mla = MLA(heads=2, nope=2, rope=1, value=3, rank=4, query=5)
    e = Edge("kv", 0, 5)
    layer = Layer("new", (), (e,), mla=mla)
    graph = Graph(8, 8, (layer,))
    dag = Ledger(Hardware(1, 1 << 20, NS, NS))

    def run(mode: Literal["expand", "absorb"]) -> tuple[LayerBill, Load]:
        w = _wave(Policy(mla=mode), Mesh(), Work(1, 8, 2))
        b = layer_bill(dag, w, 0, layer, graph, False)
        return b, dag.jobs[b.job].load

    old, a = run("expand")
    new, b = run("absorb")
    assert a.mac == 6 * 5 + 9 * 10 * 4 + 8 * 6 + 9 * 2 * (2 + 1 + 3)
    assert b.mac == 10 * 5 + 8 * 8 + 9 * 2 * (4 + 1 + 4)
    assert (old.weights, new.weights) == (2 * (30 + 40 + 48), 2 * (50 + 64))
    assert a.hbm - b.hbm == old.weights - new.weights + 2 * 9 * 10 * 2 + 2 * 2 * 2 * (6 - 9)
    assert old.scratch > new.scratch
    assert replace(mla, gated=True).matrices(8, True)[-1] == Matrix("output", 8, 6)
    assert replace(mla, gated=True).matrices(8, True)[1] == Matrix("value", 6, 4)


def test_chunk_prefix_hot_placement_and_ingress() -> None:
    table = Edge("lookup", 0, 8, limit=2, rows=400)
    kv = Edge("kv", 0, 8, mac=8, limit=4)
    layer = Layer("anon", (Matrix("linear", 4, 8),), (kv, table))
    g = Graph(4, 4, (layer,))
    dag = Ledger(Hardware(1, 4096, NS, NS, NS, NS))

    def run(p: Policy) -> tuple[LayerBill, Load]:
        w = Wave("prefill", Work(1, 16, 2, reusable_prefix=8), Mesh(), p, Precision(), 1)
        b = layer_bill(dag, w, 0, layer, g, False)
        return b, dag.jobs[b.job].load

    a, full = run(Policy())
    b, chunk = run(Policy(chunk=4))
    assert a.scratch == 4 * b.scratch and a.weights == b.weights
    assert full.mac == chunk.mac and chunk.hbm >= full.hbm + 3 * 64
    assert run(Policy(reuse=True))[1].mac < full.mac
    w = _wave(Policy(kv="hisparse", lookup="host", weight_offload=True), Mesh(), Work(1, 16, 2))
    cpu = layer_bill(dag, w, 0, layer, g, False)
    assert cpu.host_weights == 64 and cpu.host_cache == 400 * 16 + 17 * 16
    assert dag.jobs[cpu.job].load.ingress == 2 * 16 + 4 * 16 + 16 + 64
    assert access(replace(w, policy=Policy(kv="offload")), layer, 0, kv).upload == 17 * 16
    assert access(w, layer, 0, kv).upload == 4 * 16
    moe = Layer("experts", (Matrix("expert", 8, 8),), (), 8, 2, routed_width=4)
    hot = _wave(Policy(), Mesh(dp=4, ep=4), Work(8, 16, 2, hot_jobs=6))
    plain = routing(hot, moe, 8)
    balanced = routing(replace(hot, policy=Policy(eplb=True, hot_copies=2)), moe, 8)
    assert (plain.slots, plain.peak) == (2, 9)
    assert (balanced.slots, balanced.peak) == (3, 4)
    # Three hot jobs share a slot. The fourth job needs one cold slot.
    assert balanced.active == plain.active == 2
    assert balanced.active < balanced.slots
    assert balanced.packet < plain.packet


def test_automatic_topology_and_dynamic_program_against_brute_force() -> None:
    assert len(list(meshes(32, 78))) == 2548
    for n in (1, 4, 6, 8):
        possible = {
            Mesh(tp, dp, pcp, dcp, ep, etp, pp)
            for tp, dp, pcp, dcp, ep, etp, pp in product(
                [v for v in range(1, n + 1) if n % v == 0], repeat=7
            )
            if tp * dp * pcp * pp == n
            and tp * pcp % dcp == 0
            and (ep * etp) % tp == 0
            and (tp * dp) % (ep * etp) == 0
            or (
                tp * dp * pcp * pp == n
                and tp * pcp % dcp == 0
                and (ep * etp) % (tp * dp) == 0
                and tp * dp * pcp % (ep * etp) == 0
            )
        }
        assert set(meshes(n, 8)) == possible
    for n in range(1, 9):
        weights = [(i * 11 + 7) % 9 for i in range(n)]
        scratch = [(i * 13 + 1) % 7 for i in range(n)]
        wire = [(i * 3 + 7) % 5 for i in range(n - 1)]
        for k in range(1, n + 1):
            for cap in (1, 12, 20, 100):
                ranked = []
                for cuts in combinations(range(1, n), k - 1):
                    peak = max(
                        sum(weights[a:b]) + max(scratch[a:b])
                        for a, b in zip((0, *cuts), (*cuts, n), strict=True)
                    )
                    ranked.append((max(0, peak - cap), sum(wire[i - 1] for i in cuts), peak))
                best = partition(weights, scratch, wire, k, cap)
                assert (max(0, best.peak - cap), best.wire, best.peak) == min(ranked)


def test_reader_uncertainty_and_robust_assignment() -> None:
    g = read_graph(GLM)
    links = dependencies(g, frozenset())
    writers = [
        i
        for i, x in enumerate(g.layers)
        if any(e.kind == "selection" and e.owner == i for e in x.edges)
    ]
    assert links.exact and len(links.uncertain) == 57 and len(writers) == 21
    for cut in range(1, 78):
        before = sum(x < cut for x in writers)
        after = sum(x >= cut for x in links.uncertain)
        assert sum(e.owner < cut <= e.last for e in links.robust) == min(before, after)
    q = benchmark(GLM)
    q["search"] = {"mesh": {"tp": [1], "pcp": [1], "pp": [2], "ep": [32]}}
    q["features"] = {"mla": ["absorb"], "chunk": [2048]}
    p = _solve(q)["plans"][0]
    bounds = p["source_bounds"]
    assert p["prefill"]["cuts"] == p["decode"]["cuts"]
    assert bounds["optimistic_bytes"] < bounds["robust_bytes"]
    assert any(x.startswith("graph.sources:") for x in p["missing"])
    q["assume"].append("nearest_full_index")
    fixed = _solve(q)["plans"][0]
    assert not fixed["missing"] and fixed["prefill"] == p["prefill"]


def test_speculative_union_and_zero_experts() -> None:
    w = _wave(Policy(drafts=2), Mesh(), Work(1, 32, 8))
    e = Edge("kv", 0, 8, limit=4)
    assert w.union(e) == 12
    assert replace(w, work=replace(w.work, sparse_union_per_mille=0)).union(e) == 4
    assert w.union(replace(e, kind="window")) == 6
    x = read_graph(
        {
            "hidden": 8,
            "layers": [
                {
                    "experts": 4,
                    "top_k": 3,
                    "zero_experts": 2,
                    "matrices": [{"role": "expert", "rows": 8, "cols": 4}],
                }
            ],
        }
    )
    assert x.layers[0].routed_bounds == (1, 3)
    assert x.layers[0].routed == 1 and "effective_routing" in x.assumptions
    with pytest.raises(ValueError, match="fanout"):
        replace(x.layers[0], routed=4, routed_known=True)


def test_deployment_handoff_and_open_rate() -> None:
    q = benchmark(QWEN)
    q["features"] = {"lookup": ["host"], "chunk": [2048]}
    q["search"].update(
        deployments=["colocated", "disaggregated"],
        prefill_devices=[16],
        prefill=dict(tp=[2], dcp=[1], pcp=[1], ep=[16], pp=[1]),
        decode=dict(tp=[1], pcp=[1], ep=[16], pp=[1]),
    )
    r = _solve(q)
    assert len(r["fixed"]) == 2
    colocated, split = r["plans"]
    assert not colocated["prefill"]["handoff_bytes"]
    p = split["prefill"]
    assert p["handoff_bytes"] > 0
    assert p["time_ns"] - sum(s["duration_ns"] for s in p["stages"]) == (
        p["handoff_bytes"] * NS + 392 * 10**9 - 1
    ) // (392 * 10**9)
    assert split["host_bytes"] == 2 * colocated["host_bytes"]
    assert split["minimum_bandwidths"]["ingress"] > 0
    for k, v in split["minimum_bandwidths"].items():
        for b, expected in ((v, True), (v - 1, False)):
            clone = q | {"hardware": q["hardware"] | {k + "_bytes_per_s": b}}
            assert (_solve(clone)["plans"][1]["can"] == "witness") == expected
    del q["hardware"]["collective_round_ns"]
    pending = _solve(q)["plans"][1]
    assert pending["can"] == "open" and pending["missing"] == ["hardware.collective_round_ns"]
    guard = pending["max_collective_round_ns"]
    assert guard is not None
    q["hardware"]["collective_round_ns"] = guard + 1
    assert _solve(q)["plans"][1]["can"] == "excluded"


def test_anonymous_invalid_inputs_and_single_token() -> None:
    q = benchmark(QWEN)
    q["model"] = {"hidden": 4, "layers": [{"matrices": [{"role": "linear", "cols": 4, "rows": 4}]}]}
    q["workload"] = {"batch": 1, "input_tokens": 3, "output_tokens": 1}
    q["slo"] = {"ttft_ns": 1000, "tpot_ns": 1}
    q["features"] = {}
    q["search"] = {}
    q["hardware"]["devices"] = 1
    r = _solve(q)["plans"][0]
    assert r["can"] == "witness" and not r["decode"]["time_ns"] and r["decode"]["tps_upper"] is None
    for bad in (
        {"features": {"overlap": [1]}},
        {"features": {"chunk": [-1]}},
        {"features": {"unknown": [0]}},
        {"model": "../outside"},
        {
            "model": {
                "hidden": 1,
                "layers": [{"edges": [{"kind": "selection", "owner": 1, "width": 1}]}],
            }
        },
    ):
        with pytest.raises(ValueError):
            _solve(q | bad)


def _audit_domain(report: _Result, scope: _Scope) -> None:
    rows = [report["plans"][i] for i in scope["plans"]]
    w, s, h = report["workload"], report["slo"], report["hardware"]
    cost: dict[int, tuple[int | Fraction, ...]] = {}
    eligible = {}
    edits = []
    for r in rows:
        if r["conflict"]:
            assert r["can"] == "excluded"
            continue
        p, d = r["prefill"], r["decode"]
        for stage in (p, d):
            assert sum(x["boundary_bytes"] for x in stage["stages"]) == stage["boundary_bytes"]
            assert stage["work"]["fabric"] >= stage["boundary_bytes"]
            assert stage["tps_upper"] is not None
            assert Fraction(*stage["tps_upper"]) == Fraction(
                stage["tokens_milli"] * 10**6, stage["time_ns"]
            )
        commits = Fraction(r["commits_milli"], 1000)
        assert commits == 1 + Fraction(w["accepted_per_mille"] * int(r["features"]["drafts"]), 1000)
        assert Fraction(*r["tpot_ns"]) == d["time_ns"] / commits
        a = Fraction(s["prefill_tps"] * p["time_ns"], w["batch"] * w["input_tokens"] * NS)
        b = Fraction(s["decode_tps"] * d["time_ns"], w["batch"] * NS) / commits
        split = report["topologies"][r["topology"]]["mode"] == "disaggregated"
        fits = (
            r["host_bytes"] <= h["host_bytes"]
            and p["time_ns"] <= s["ttft_ns"]
            and d["time_ns"] <= s["tpot_ns"] * commits
            and (max(a, b) if split else a + b) <= 1
        )
        if fits and not r["missing"]:
            eligible[r["id"]] = (r["hbm_bytes"], Fraction(*r["tpot_ns"]))
        fits &= r["hbm_bytes"] <= h["hbm_bytes"]
        assert r["can"] == ("excluded" if not fits else "open" if r["missing"] else "witness")
        assert bool(r["violations"]) != fits
        for gap in r["violations"]:
            assert Fraction(*gap["reduce_by"]) == 1 - Fraction(gap["limit"], gap["demand"]) > 0
        if fits:
            changes = r["features"] | {"disaggregate": split}
            edits.append({k: v for k, v in changes.items() if v != report["baseline"][k]})
        if r["can"] == "witness":
            cost[r["id"]] = (r["hbm_bytes"], r["host_bytes"], p["time_ns"], Fraction(*r["tpot_ns"]))
        if r["mtp"]:
            m = r["mtp"]
            assert m["minimum_accepted"] == d["time_ns"] // m["baseline_ns"]
            threshold = m["minimum_per_mille"]
            gain = m["baseline_ns"] * (1000 + m["drafts"] * threshold) - d["time_ns"] * 1000
            assert gain > 0 and (not threshold or gain <= m["baseline_ns"] * m["drafts"])
    can, must, worth = scope["can"], scope["must"], scope["worth"]
    assert set(can["witnesses"]) == set(cost)
    assert can["open"] == worth["pending"] == [x["id"] for x in rows if x["can"] == "open"]
    assert can["excluded"] == [x["id"] for x in rows if x["can"] == "excluded"]
    assert {frozenset(x["changes"].items()) for x in must["minimal_feature_sets"]} == {
        frozenset(x.items()) for x in edits if not any(y.items() < x.items() for y in edits)
    }
    want = [
        i
        for i, c in cost.items()
        if not any(v != c and all(a <= b for a, b in zip(v, c, strict=True)) for v in cost.values())
    ]
    assert want == worth["pareto"]
    if not edits:
        assert not must["forced_mechanisms"]
        assert Fraction(*must["minimum_bottleneck_reduction"]["reduce_by"]) == min(
            max(Fraction(*g["reduce_by"]) for g in r["violations"])
            for r in rows
            if not r["conflict"]
        )
    for cap, _ in eligible.values():
        best = min(t for c, t in eligible.values() if c <= cap)
        assert best == min(
            Fraction(*s["latency_ns"])
            for s in worth["switching_thresholds"]["hbm_bytes"]
            if s["hbm_bytes"] <= cap
        )


@pytest.mark.parametrize("model", P0)
def test_real_pressure_decisions(model: str) -> None:
    q = benchmark(model)
    r = _solve(q)
    assert len(r["fixed"]) == 1
    for scope in [*r["fixed"], r["joint"]]:
        _audit_domain(r, scope)
    must = r["joint"]["must"]
    forced = must["forced_mechanisms"]
    if model == DS:
        assert forced["lookup_distributed"]
        assert must["remaining_alternatives"] == {"lookup": ["host", "shard"]}
        assert r["plans"][0]["hbm_bytes"] > 194 << 30
        assert {x["changes"]["lookup"] for x in must["minimal_feature_sets"]} == {"host", "shard"}
    elif model == GLM:
        # Refusing the 48k simultaneous window is a valid answer. Do not
        # infer necessity from an empty survivor set.
        assert not forced and r["joint"]["can"]["status"] == "excluded"
        assert must["minimum_bottleneck_reduction"]["resource"] == "shared_window"
        assert not r["joint"]["worth"]["pareto"]
    elif model == KIMI:
        assert r["joint"]["can"]["status"] == "excluded"
        assert "decode.hbm" in {g["resource"] for g in must["common_reductions"]}
    elif model == FLASH:
        assert forced["decode_absorption"] and forced["drafts"] == 2
        assert {r["plans"][i]["features"]["mla"] for i in r["joint"]["can"]["witnesses"]} == {
            "decode",
            "absorb",
        }
    else:
        assert not forced and r["joint"]["can"]["status"] == "witness"
        local, shard, cpu = r["plans"][:3]
        assert local["hbm_bytes"] > shard["hbm_bytes"] > cpu["hbm_bytes"]
        assert local["host_bytes"] == shard["host_bytes"] == 0 < cpu["host_bytes"]


def test_automatic_pool_sizes_and_ep_under_pressure() -> None:
    q = benchmark(DS)
    q["slo"]["prefill_tps"] = 100000
    q["features"].update(overlap=[True], drafts=[0], lookup=["host"])
    q["assume"] = ["independent_shared"]
    grid = dict(tp=[1], pcp=[1], pp=[1], etp=[1])
    q["search"] = dict(
        deployments=["colocated", "disaggregated"], mesh=grid, prefill=grid, decode=grid
    )
    report = _solve(q)
    joint = report["joint"]
    _audit_domain(report, joint)
    topologies = report["topologies"]
    assert {t["prefill"]["dp"] for t in topologies if t["mode"] == "disaggregated"} == set(
        range(1, 32)
    )
    live = [topologies[report["plans"][i]["topology"]] for i in joint["can"]["witnesses"]]
    assert len(live) == 6
    assert {(t["prefill"]["ep"], t["decode"]["ep"]) for t in live} == set(
        product((6, 12), (5, 10, 20))
    )
    assert joint["must"]["forced_mechanisms"] == {
        "disaggregate": True,
        "prefill.dp": 12,
        "decode.dp": 20,
    }


def _require_kernel() -> str:
    if not LEAN:
        if REQUIRE_LEAN:
            pytest.fail("MINDIE_REQUIRE_LEAN=1 requires Lean 4.14.0")
        pytest.skip("kernel tests require the pinned Lean toolchain")
    return LEAN


@pytest.mark.parametrize("model", P0)
@pytest.mark.case_timeout(150)
def test_p0_certificate_in_lean(model: str) -> None:
    path = _require_kernel()
    report = _solve(benchmark(model))
    result = verify_with_lean(dict(report), lean=path, timeout=120)
    assert f"accepted {len(report['plans'])} plans" in result


@pytest.mark.parametrize("model", P0)
@pytest.mark.case_timeout(150)
def test_p0_tampered_certificate_fails_in_kernel(model: str) -> None:
    path = _require_kernel()
    report = _solve(benchmark(model))
    # Mutate the emitted source, after every Python step has completed.
    proof = emit_lean_certificate(dict(report))
    p = report["plans"][0]["prefill"]
    original = f"j{p['job']},{p['tokens_milli']},{p['limit_ns']}⟩"
    corrupt = proof.replace(original, f"j{p['job']},{p['tokens_milli']},{p['limit_ns'] + 1}⟩", 1)
    assert proof != corrupt
    result = run_owned(
        ProcessSpec(
            (path, "-s131072", "--stdin"), Deadline.from_timeout(120), stdin_bytes=corrupt.encode()
        )
    )
    output = (result.stdout + result.stderr).decode()
    assert not result.timed_out and result.exit_code == 1, output[-1000:]
    assert "decide" in output and "false" in output, output[-1000:]


@pytest.mark.case_timeout(90)
def test_cross_pool_and_cut_certificate() -> None:
    path = _require_kernel()
    q = benchmark(GLM)
    q["search"].update(
        deployments=["colocated", "disaggregated"],
        prefill_devices=[32],
        prefill=dict(tp=[2], dcp=[2], pcp=[1], ep=[16], pp=[2], etp=[1]),
        decode=dict(tp=[1], pcp=[1], ep=[32], pp=[1]),
    )
    q["features"] = {"mla": ["absorb"], "output_tp": [4], "chunk": [2048]}
    r = _solve(q)
    assert len(r["plans"]) == 2 and "source_bounds" in r["plans"][1]
    assert r["plans"][1]["prefill"]["handoff_bytes"] > 0
    assert "accepted 2 plans" in verify_with_lean(dict(r), lean=path, timeout=75)


def test_documented_cli() -> None:
    doc = (ROOT / "docs/architecture/feature-design/README.md").read_text(encoding="utf-8")
    en = (ROOT / "docs/architecture/feature-design/README.en.md").read_text(encoding="utf-8")
    assert [s.split("```", 1)[0] for s in doc.split("```json\n")[1:]] == [
        s.split("```", 1)[0] for s in en.split("```json\n")[1:]
    ]
    payload = doc.split("```json\n", 1)[1].split("```", 1)[0].encode()
    r = run_owned(
        ProcessSpec(
            (sys.executable, "-m", "mindie_agent.feature_design"),
            Deadline.from_timeout(20),
            cwd=ROOT,
            stdin_bytes=payload,
        )
    )
    assert r.exit_code == 0 and not r.stdout_truncated, r.stderr.decode()
    assert json.loads(r.stdout) == _solve(json.loads(payload))


def test_documented_sku_prediction_and_diffusion_decisions() -> None:
    doc = (ROOT / "docs/architecture/feature-design/README.md").read_text(encoding="utf-8")
    requests = [
        json.loads(block.split("```", 1)[0])
        for block in doc.split("```json\n")[1:]
        if '"hardware"' in block.split("```", 1)[0]
    ]
    _, switch, external, diffusion = requests
    for sku, expected in zip((SKUS[0], SKUS[1], SKUS[3]), ([], [0], [1]), strict=True):
        switch["hardware"]["sku"] = sku
        result = _solve(switch)
        assert result["joint"]["worth"]["pareto"] == expected
        if sku == SKUS[3]:
            assert [r["hbm_bytes"] for r in result["plans"]] == [59330225084, 52498722748]
            assert [r["tpot_ns"] for r in result["plans"]] == [[8881887, 1], [6951356, 1]]
        if sku == SKUS[1]:
            assert result["plans"][0]["tpot_ns"] == [21215131, 1]
    assert _solve(external)["joint"]["can"]["witnesses"] == [0]
    dit = _solve(diffusion)
    assert [r["prefill"]["time_ns"] for r in dit["plans"]] == [227891417, 186814517]
    assert dit["joint"]["worth"]["pareto"] == [1]


@pytest.mark.parametrize("model", [DS, QWEN])
@pytest.mark.case_timeout(90)
def test_pool_or_sparse_switch_in_lean(model: str) -> None:
    path = _require_kernel()
    q = benchmark(model)
    q["features"].update(drafts=[0], lookup=["host"])
    if model == DS:
        q["slo"]["prefill_tps"] = 100000
        q["features"]["overlap"] = [True]
        q["assume"] = ["independent_shared"]
        q["search"].update(
            deployments=["colocated", "disaggregated"],
            prefill_devices=[12],
            prefill=dict(tp=[1], pp=[1], pcp=[1], ep=[12]),
            decode=dict(tp=[1], pp=[1], pcp=[1], ep=[20]),
        )
        r = _solve(q)
        assert r["joint"]["must"]["forced_mechanisms"]["disaggregate"]
        shared, isolated = r["plans"]
        assert [x["resource"] for x in shared["violations"]] == ["shared_window"]
        assert isolated["prefill"]["handoff_bytes"] > 0 and isolated["can"] == "witness"
    else:
        q["features"].update(overlap=[False], kv=["resident", "offload", "hisparse"])
        r = _solve(q)
        local, full, sparse = r["plans"]
        assert full["can"] == "excluded" and local["can"] == sparse["can"] == "witness"
        curve = r["joint"]["worth"]["switching_thresholds"]["hbm_bytes"]
        assert [(x["plans"], x["hbm_bytes"]) for x in curve] == [
            ([2], sparse["hbm_bytes"]),
            ([0], local["hbm_bytes"]),
        ]
        assert full["decode"]["work"]["ingress"] > sparse["decode"]["work"]["ingress"]
    _audit_domain(r, r["joint"])
    assert "accepted" in verify_with_lean(dict(r), lean=path, timeout=75)


def test_local_projection_return_dcp_and_draft_floors() -> None:
    g = Graph(8, 8, (Layer("input", (Matrix("attention", 16, 8),), ()),))
    w = _wave(Policy(local_tp=4), Mesh(dp=4), Work(4, 16, 2))
    dag = Ledger(Hardware(4, 4096, NS, NS, NS, NS, collective_round_ns=10))
    b = layer_bill(dag, w, 0, g.layers[0], g, False)
    js = [dag.jobs[i] for i in dag.jobs[b.job].children]
    assert [x.op for x in js] == ["exchange", "projection", "exchange"]
    assert js[0].load == Load(fabric=3 * 16, rounds=3)
    assert js[-1].load == Load(fabric=3 * 8, rounds=3)
    assert js[1].load.mac == 16 * 8 and js[1].load.hbm == 16 * 8 * 2 // 4
    edge = Edge("kv", 0, 8, mac=32)
    layer = Layer("kv", (), (edge,))
    plain = replace(w, policy=Policy(), mesh=Mesh(pcp=4))
    stripe = replace(plain, mesh=Mesh(pcp=4, dcp=4))
    assert access(plain, layer, 0, edge).mac == 4 * 17 * 32
    assert access(stripe, layer, 0, edge).mac == 17 * 32
    # A measured step floor includes the service already covered by the
    # roofline. A faster replay must not subtract it a second time.
    step = dag.leaf("draft", Load(hbm=32, fixed_ns=50))
    for rate, want in ((NS // 2, 64), (NS, 50), (2 * NS, 50)):
        assert dag.at(step, (NS, rate, NS, NS, 0), {}) == want


def test_gated_projection_and_sparse_join_order() -> None:
    g = read_graph(KIMI)
    idx = next(i for i, x in enumerate(g.layers) if x.mla and x.experts)
    w = _wave(Policy(mla="absorb", kv="hisparse"), Mesh(dp=32, ep=32), Work(16, 32768, 129))
    dag = Ledger(Hardware(32, 64 << 30, 240 * 10**12, 16 * 10**11, 392 * 10**9, 32 * 10**9))
    b = layer_bill(dag, w, idx, g.layers[idx], g, False)

    def names(j: int) -> list[str]:
        job = dag.jobs[j]
        return [k for c in job.children for k in names(c)] if job.children else [job.op]

    seq = names(b.job)
    key = [
        "selection",
        "refill",
        "attention",
        "value",
        "output",
        "compress",
        "dispatch",
        "routed",
        "combine",
        "restore",
        "writeback",
    ]
    assert [op for op in seq if op in key] == key
    pooled = Edge("kv", 0, 4, limit=4, pool=4, tail=True)
    wave = _wave(Policy(drafts=2), Mesh(), Work(1, 12, 5, sparse_union_per_mille=0))
    assert wave.union(pooled) == 7  # 14, 15, 16 expose 6, 7, 4 rows


def test_kpool_conversion_and_dual_batch_conservation() -> None:
    g = read_graph(FLASH)
    i = next(i for i, x in enumerate(g.layers) if any(m.role == "prepare" for m in x.matrices))
    layer = g.layers[i]
    w = _wave(Policy(mla="absorb"), Mesh(dp=8, ep=8), Work(16, 32768, 129))
    dag = Ledger(Hardware(8, 64 << 30, 240 * 10**12, 16 * 10**11, 392 * 10**9, 32 * 10**9))
    resident = layer_bill(dag, w, i, layer, g, False)
    online = layer_bill(
        dag, replace(w, policy=replace(w.policy, prepare="online")), i, layer, g, False
    )
    saved = 4 * sum(x.rows * x.cols * x.copies for x in layer.matrices if x.role == "prepare")
    assert resident.weights - online.weights == online.scratch - resident.scratch == saved > 0
    assert dag.jobs[online.job].load.hbm > dag.jobs[resident.job].load.hbm
    q = benchmark(FLASH)
    q["features"] = dict(dual_batch=[True], comm_overlap=[True], mla=["absorb"], chunk=[2048])
    r = _solve(q)
    assert set(r["plans"][0]["missing"]) == {
        "assume.independent_tiles",
        "assume.dual_batch_service",
    }
    jobs = r["ledger"]["jobs"]
    active = [j for j in jobs if j["op"] == "parallel"]
    assert active
    for j in active:
        a, b = (jobs[k] for k in j["children"])
        assert j["work"] == [x + y for x, y in zip(a["work"], b["work"], strict=True)]
        assert j["ns"] == max(a["ns"], b["ns"], Load(*j["work"]).floor(tuple(r["ledger"]["rates"])))


@pytest.mark.case_timeout(120)
def test_joint_grid_and_threshold_in_lean() -> None:
    path = _require_kernel()
    q = benchmark(DS)
    q["search"] = {"mesh": dict(tp=[1, 8, 16], dcp=[1], pp=[1], pcp=[1], ep=[32], etp=[1])}
    q["features"].update(
        drafts=[0], overlap=[False], lookup=["shard"], local_tp=[0, 4], output_tp=[0, 4]
    )
    r = _solve(q)
    assert [g["prefill"]["tp"] for g in r["topologies"]] == [1, 8, 16]
    light, mid, wide = r["fixed"]
    assert (
        light["must"]["forced_mechanisms"]["output_tp"]
        == light["must"]["forced_mechanisms"]["local_tp"]
        == 4
    )
    assert mid["can"]["witnesses"] and wide["can"]["status"] == "excluded"
    assert "output_tp" not in r["joint"]["must"]["forced_mechanisms"]
    assert any(x["resource"] == "hbm_bytes" for x in wide["must"]["common_reductions"])
    assert r["plans"][3]["hbm_bytes"] < r["plans"][4]["hbm_bytes"]
    assert Fraction(*r["plans"][3]["tpot_ns"]) > Fraction(*r["plans"][4]["tpot_ns"])
    _audit_domain(r, r["joint"])
    assert "accepted 12 plans" in verify_with_lean(dict(r), lean=path, timeout=100)


@pytest.mark.case_timeout(150)
def test_glm_simultaneous_capacity_interval_in_lean() -> None:
    path = _require_kernel()
    q = benchmark(GLM)
    # Hold the 4 ms, 4000 TPS decode SLO and all other budgets fixed.
    # Locate two transitions on the simultaneous prefill axis.
    q["slo"]["prefill_tps"] = 44000
    r = _solve(q)
    forced = r["joint"]["must"]["forced_mechanisms"]
    assert forced["overlap"] and forced["output_tp"] == 16
    assert forced["mla"] == "absorb" and forced["drafts"] == 4
    assert len(r["joint"]["worth"]["pareto"]) == 2
    _audit_domain(r, r["joint"])
    assert "accepted 32 plans" in verify_with_lean(dict(r), lean=path, timeout=120)
    q["slo"]["prefill_tps"] = 40000
    assert "overlap" not in _solve(q)["joint"]["must"]["forced_mechanisms"]


@pytest.mark.case_timeout(90)
def test_pp_optimality_prefill_only_and_tamper() -> None:
    path = _require_kernel()
    q = benchmark(QWEN)
    graph = Graph(
        8,
        8,
        tuple(
            Layer("pp", (Matrix("linear", i + 1, 16),), (Edge("selection", 0, 4),))
            for i in range(7)
        ),
    )
    q["model"] = json.loads(json.dumps(asdict(graph)))
    q["workload"] = dict(batch=4, input_tokens=32, output_tokens=1)
    q["slo"] = dict(ttft_ns=2000000, tpot_ns=4000000, prefill_tps=48000)
    q["precision"] = {}
    q["features"] = {}
    q["search"] = {"mesh": dict(pp=[3])}
    q["hardware"].update(devices=3, hbm_bytes=1)
    r = _solve(q)
    p = r["plans"][0]
    assert p["violations"][0]["resource"] == "hbm_bytes"
    assert "accepted 1 plans" in verify_with_lean(dict(r), lean=path, timeout=45)
    # Modify the serialized report so the exporter must ask the kernel to
    # decide an incorrect boundary bill.
    edge = p["prefill"]["crossings"][0]
    edge[-1] = cast(int, edge[-1]) + 1
    with pytest.raises(RuntimeError, match="decide"):
        verify_with_lean(dict(r), lean=path, timeout=40)


def test_pcp_history_and_immutable_tables_across_microbatches() -> None:
    g = Graph(8, 8, (Layer("kv", (), (Edge("kv", 0, 8, mac=32),)),))
    w = Wave("prefill", Work(4, 32, 2), Mesh(pcp=4), Policy(), Precision(), 4)
    dag = Ledger(Hardware(4, 1 << 20, NS, NS, NS, NS, collective_round_ns=2))

    def bill(wave: Wave) -> Job:
        return dag.jobs[layer_bill(dag, wave, 0, g.layers[0], g, False).job]

    assert bill(w).load.fabric == 3 * 4 * 8 * 16
    assert bill(w).load.rounds == 3
    assert bill(replace(w, mesh=Mesh(pcp=4, dcp=4))).load.rounds == 6
    q = benchmark(QWEN)
    q["model"] = {
        "hidden": 8,
        "layers": [
            {"edges": [{"kind": "lookup", "owner": 0, "width": 16, "rows": 128, "limit": 4}]}
        ],
    }
    q["precision"] = {}
    q["features"] = {"lookup": ["hbm", "host"], "dual_batch": [False, True]}
    q["search"] = {}
    q["workload"] = {"batch": 4, "input_tokens": 32, "output_tokens": 8}
    q["hardware"]["devices"] = 1
    local, both, cpu, pair = _solve(q)["plans"]
    assert local["hbm_bytes"] == both["hbm_bytes"]
    assert cpu["host_bytes"] == pair["host_bytes"] == 128 * 16 * 2
    assert cpu["decode"]["work"]["ingress"] == pair["decode"]["work"]["ingress"] == 4 * 4 * 16 * 2


@pytest.mark.case_timeout(90)
def test_microbatch_and_unknown_service_certificate() -> None:
    path = _require_kernel()
    q = benchmark(FLASH)
    # Exercise the missing-external-service contract on the same target
    # without its now automatically derived native prediction layers.
    q["model"] = replace(read_graph(FLASH), draft=None, identifier="")
    q["workload"].update(batch=17, hot_jobs=12)
    q["features"].update(
        drafts=[2],
        dual_batch=[True],
        comm_overlap=[True],
        eplb=[True],
        hot_copies=[2],
        mla=["absorb"],
    )
    for key in ("draft_step_ns", "draft_weight_bytes", "accepted_per_mille"):
        del q["workload"][key]
    del q["hardware"]["collective_round_ns"]
    del q["hardware"]["fabric_bytes_per_s"]
    r = _solve(q)
    assert {x["can"] for x in r["plans"]} == {"open"}
    assert set(r["plans"][0]["missing"]) == {
        "workload.draft_step_ns",
        "workload.draft_weight_bytes",
        "workload.accepted_per_mille",
        "hardware.collective_round_ns",
        "hardware.fabric_bytes_per_s",
        "assume.dual_batch_service",
        "assume.independent_tiles",
    }
    assert all(len(group) == 2 for group in r["ledger"]["routing"] if group)
    assert "accepted 2 plans" in verify_with_lean(dict(r), lean=path, timeout=75)


# Phase 2. Every entry is loaded off disk. The header count in the checkpoint
# directory predates some rows, so it cannot be the source of the test matrix.
DATA = ROOT / "mindie_agent/sim/_data"
MODELS = tuple(p.stem for p in sorted((DATA / "model_configs").glob("*.json")))
SKUS = ("Ascend910B4", "Ascend910_9362", "Ascend910_9382", "Ascend950DT", "Ascend950PR")
PRO = "deepseek-v4-pro-0813"
M3 = "minimax-m3"
STEP = "step-5-preview"
GEMMA = "gemma-4-26b-a4b"
SPARK = "kimi-k3-dspark-block5"
DIT = "hunyuan-video-dit"
HF_PRO = "deepseek-ai/DeepSeek-V4-Pro-0813"
W4_PRO = "Eco-Tech/DeepSeek-V4-Pro-0813-w4a8"
W4_R1 = "Eco-Tech/DeepSeek-R1-0528-w4a8c8-mtp-QuaRot"
STEP_MX = "Eco-Tech/Step-5-Preview-w8a8-mxfp8"


def _config(name: str) -> dict[str, object]:
    data = json.loads((DATA / f"model_configs/{name}.json").read_bytes())
    return cast(dict[str, object], data.get("text_config", data))


def _case(
    model: str | Graph, sku: str = SKUS[1], dies: int = 1, *, batch: int = 1, tokens: int = 64
) -> dict[str, object]:
    g = read_graph(model)
    work = {"batch": batch, "input_tokens": tokens, "output_tokens": 8, "accepted_per_mille": 750}
    if g.iteration:
        work = {
            "batch": batch,
            "video_tokens": tokens,
            "text_tokens": 16,
            "steps": 3,
            "cfg_branches": 2,
        }
    return dict(
        model=model,
        hardware=dict(devices=dies, sku=sku),
        workload=work,
        slo=dict(ttft_ns=10**12, tpot_ns=10**9),
        assume=list(g.assumptions),
    )


def _fixed(
    model: str | Graph, sku: str = SKUS[1], dies: int = 1, *, batch: int = 1, tokens: int = 64
) -> dict[str, object]:
    ep = dies if "moe" in read_graph(model).traits else 1
    return _case(model, sku, dies, batch=batch, tokens=tokens) | dict(
        features={}, search=dict(mesh=dict(pp=[1], tp=[1], pcp=[1], dcp=[1], ep=[ep], etp=[1]))
    )


@pytest.mark.parametrize("name", MODELS)
def test_auto_catalog_and_all_candidates(name: str) -> None:
    assert len(MODELS) == 51
    g = read_graph(name)
    assert g == read_graph(json.loads(json.dumps(asdict(g))))
    assert g.layers and g.identifier == name
    assert read_graph(_config(name)).layers == g.layers
    req = _case(name)
    for options in ({"checkpoint": "default"}, {"checkpoints": "all"}):
        report = _solve(req | options)
        stats = report["space"]["statistics"]
        assert report["space"]["auto"]
        assert stats["raw_combinations"] >= stats["structurally_folded"] > 0
        assert stats["structurally_folded"] == sum(
            stats[k]
            for k in ("illegal", "lower_bound_pruned", "hardware_excluded", "exact_candidates")
        )
        assert stats["certificate_rows"] == len(report["plans"])
        assert sum(row["multiplicity"] for row in report["plans"]) == stats["structurally_folded"]
        assert not any(r["conflict"] and r["can"] != "excluded" for r in report["plans"])
        valid = [r for r in report["plans"] if not r["conflict"] and not r["violations"]]
        witnesses = [r["id"] for r in valid if not r["missing"]]
        conditional = [r["id"] for r in valid if r["missing"]]
        excluded = [r["id"] for r in report["plans"] if r["conflict"] or r["violations"]]
        assert report["joint"]["can"] == {
            "status": "witness" if witnesses else "open" if conditional else "excluded",
            "witnesses": witnesses,
            "open": conditional,
            "excluded": excluded,
        }
        assert bool(report["joint"]["worth"]["pareto"]) == bool(witnesses)
        axes = dict(report["space"]["axes"])
        if "moe" not in g.traits:
            assert not set(axes) & {"hot_copies", "mega_moe", "eplb", "comm_overlap"}
        if "mla" not in g.traits:
            assert "mla" not in axes
        if not g.draft:
            assert "drafts" not in axes
        if "checkpoints" in options:
            assert set(axes["quantization"]) == set(STANDARD).union(checkpoints_for(name))
            assert report["joint"]["worth"]["quality_equivalence_assumed"]


@pytest.mark.parametrize("sku", (*SKUS, "Ascend950PR_958b"))
def test_entire_descriptor_inventory_by_silicon(sku: str) -> None:
    raw = json.loads((DATA / "checkpoints/curated_checkpoints.json").read_bytes())["checkpoints"]
    assert set(checkpoint_names()) == set(raw)
    descriptions = [descriptor(k) for k in raw]
    assert len(descriptions) == 90
    assert sum(d.groups for d in descriptions) == 795
    assert sum(d.paths for d in descriptions) == 104915
    assert sum(d.exceptions for d in descriptions) == 89
    assert sum(d.hf is not None for d in descriptions) == 5
    assert sum(bool(d.buffers) for d in descriptions) == 80
    assert sum(len(d.caches) for d in descriptions) == 826
    hw = Hardware(devices=8, sku=sku)
    supported = set(hw.supported_modes)
    assert not supported.intersection(hw.unsupported_modes)
    assert sum(not d.rejected(hw) for d in descriptions) == (90 if "mxfp4" in supported else 65)
    for d in descriptions:
        assert d.revision == raw[d.name]["source_sha256"]
        assert set(d.rejected(hw)) == set(d.modes) - supported
    # Every compatible pair reaches an actual weight/cache and work ledger.
    mapped = set()
    pairs = 0
    for name in MODELS:
        ids = checkpoints_for(name)
        if not ids:
            continue
        report = _solve(_fixed(name, sku, 8) | {"checkpoints": list(ids)})
        rows = report["plans"]
        assert [p["quantization"] for p in rows] == list(ids)
        for row in rows:
            key = row["quantization"]
            mapped.add(key)
            pairs += 1
            if row["unsupported_modes"]:
                assert row["can"] == "excluded" and "unsupported native" in row["conflict"]
                assert set(row["unsupported_modes"]) <= set(hw.unsupported_modes)
            else:
                assert not row["conflict"] and row["hbm_bytes"] > 0
                assert row["prefill"]["work"]["raw_mac"] > 0
                assert (
                    row["decode"]["work"]["effective_cube_ops"] >= 2 * row["decode"]["work"]["mac"]
                )
    assert (pairs, len(mapped), len(set(raw) - mapped)) == (82, 77, 13)


@pytest.mark.parametrize(
    ("sku", "capacity", "aic", "aiv", "bandwidth", "link"),
    [
        (SKUS[0], 32, 20, 40, 800, 24),
        (SKUS[1], 64, 20, 40, 1600, 196),
        (SKUS[2], 64, 24, 48, 1600, 196),
        (SKUS[3], 96, 32, 64, 4000, 56),
        ("Ascend950DT_9572", 96, 28, 56, 4000, 56),
        (SKUS[4], 128, 28, 56, 1600, 56),
        ("Ascend950PR_958b", 112, 32, 64, 1600, 56),
    ],
)
def test_primitive_envelopes(
    sku: str, capacity: int, aic: int, aiv: int, bandwidth: int, link: int
) -> None:
    e = envelope(sku)
    assert (e.hbm_bytes, e.aic, e.aiv) == (capacity << 30, aic, aiv)
    assert (e.hbm_bytes_per_s, e.fabric_bytes_per_s) == (bandwidth * NS, link * NS)
    assert (
        min(
            e.mte1_a,
            e.mte1_b,
            e.mte2_aic,
            e.mte2_aiv,
            e.mte3,
            e.fixpipe,
            e.fixpipe_in,
            e.vector_alu_per_s,
            e.vector_sfu_per_s,
            e.vector_reduce_per_s,
            e.vector_cast_bytes_per_s,
            e.ingress_bytes_per_s,
            e.egress_bytes_per_s,
        )
        > 0
    )
    k = {x.mode: x.cube_k for x in e.lanes}
    assert (k["bf16"], k["int8"]) == (16, 32)
    if e.family == "a5":
        assert "int4" in e.unsupported_modes
        assert (k["fp8_e4m3"], k["mxfp8"], k["mxfp4"]) == (32, 32, 64)
    else:
        assert k["int4"] == 64 and "mxfp4" in e.unsupported_modes
    hw = Hardware(
        1, sku=sku, hbm_bytes=1024, cube_ops_per_s={"bf16": 2 * NS}, vector_cast_bytes_per_s=9 * NS
    )
    assert hw.hbm_bytes == 1024 and hw.mac_per_s == NS and hw.vector_cast_bytes_per_s == 9 * NS
    assert hw.hbm_bytes_per_s == e.hbm_bytes_per_s
    assert all(hw.tick_rate % lane.ops_per_s == 0 for lane in hw.lanes)
    if e.family == "a3":
        assert (e.ingress_bytes_per_s, e.egress_bytes_per_s) == (64 * NS, 48 * NS)


def test_precise_mixed_storage_exemptions_and_cache_intervals() -> None:
    d = descriptor(W4_R1)
    expected = {*range(3, 46), 48, 49, 51, 52, 53}
    assert {idx for kind, idx in d.caches if kind == "kv"} == expected
    g = read_graph("deepseek-r1")
    r = recipe(g, W4_R1)
    assert r.weight_quantized and r.kv_quantized
    for i, layout in enumerate(r.target):
        assert layout.kv.row(576) == (576 if i in expected else 1152)
        assert layout.kv.metadata(576) == (4608 if i in expected else 0)

    def binding(items: tuple[Binding, ...], module: str) -> Binding:
        return next(x for x in items if x.module == module)

    assert binding(r.target[60].weights, "experts.gate_proj").pack.bits == 4
    changed = binding(r.draft[0].weights, "experts.gate_proj")
    assert (changed.original, changed.tag, changed.source) == (
        "W4A8_DYNAMIC",
        "W8A8_DYNAMIC",
        "exception",
    )
    assert recipe(read_graph("glm-5.2"), "Eco-Tech/GLM-5.2-w4a8c8").kv_quantized is False
    index = recipe(read_graph(GLM), "Eco-Tech/GLM-5.3-W8A8C8-mxfp8")
    assert index.target[6].index.row(128) == 132 and index.target[7].index.row(128) == 256
    mx = recipe(read_graph("qwen3.6-27b"), "Eco-Tech/Qwen3.6-27B-w8a8c8-mxfp8")
    bank = mx.target[3].kv
    assert bank.split and bank.row(128) == 130 and bank.metadata(128) == 320
    a = descriptor(HF_PRO)
    assert a.hf and a.hf.storage(129, 257) == 129 * 257 + 2 * 3
    assert a.expert and a.expert.mode == "mxfp4" and a.expert.storage(2, 33) == 2 * (17 + 2)
    assert (
        _hf({"quant_method": "fp8", "scale_fmt": "ue8m0", "weight_block_size": [32]})[0].storage(
            2, 33
        )
        == 70
    )
    assert _hf({"quant_method": "mxfp8", "weight_block_size": 32})[0].storage(2, 33) == 70
    for name in ("stepfun-ai/Step-5-Preview", STEP_MX):
        step = recipe(read_graph(STEP), name)
        for i in (87, 88, 89, 90):
            item = binding(step.target[i].weights, "experts.down_proj")
            assert item.pack.bits == (8 if i == 87 else 16)
            if i != 87:
                assert item.source == ("ignored" if name.startswith("stepfun") else "exception")
        assert binding(step.target[3].weights, "sparse_indexer_q").pack.bits == 16
    mini = recipe(read_graph(M3), "MiniMax/MiniMax-M3-MXFP8")
    assert binding(mini.target[3].weights, "gate").source == "ignored"
    assert binding(mini.target[-1].weights, "lm_head").pack.bits == 16
    assert binding(mini.target[3].weights, "experts.gate_proj").pack.mode == "mxfp8"
    aux = recipe(read_graph("qwen3-32b"), "Eco-Tech/Qwen3-32B-w8a8c8")
    mixed = binding(aux.target[0].weights, "mlp.down_proj")
    assert mixed.pack.auxiliary_row_bits > 0 and mixed.pack.auxiliary_bytes > 0
    assert binding(aux.target[1].weights, "mlp.down_proj").pack.bits == 16
    assert binding(aux.target[3].weights, "mlp.down_proj").pack.bits == 8


def test_weighted_compression_hash_and_draft_schedules() -> None:
    for name in (PRO, "deepseek-v4-10t", "deepseek-v4-flash-0731"):
        cfg = _config(name)
        g = read_graph(name)
        assert g.draft and g.draft.prediction == "dspark" and g.draft.block_size == 5
        assert g.serial_draft and g.serial_draft.prediction == "nextn"
        assert g.draft.target_layer_ids == tuple(range(len(g.layers) - 3, len(g.layers)))
        assert len(g.draft.layers) == 3
        assert sum(e.kind == "hash" for layer in g.layers for e in layer.edges) == 3
        for i, (layer, ratio) in enumerate(
            zip(g.layers, cast(list[int], cfg["compress_ratios"])[:-3], strict=True)
        ):
            edges = {e.kind: e for e in layer.edges}
            assert edges["window"].limit == 128
            if i < 3:
                edge = edges["hash"]
                assert edge.rows == cfg["vocab_size"] and edge.width == layer.top_k
                bill = access(
                    Wave("decode", Work(1, 512, 4), Mesh(), Policy(), Precision(), 1),
                    layer,
                    i,
                    edge,
                )
                assert bill.resident == edge.rows * edge.width * 4 and bill.hbm == edge.width * 4
            if ratio:
                assert (edges["kv"].stride, edges["kv"].width) == (ratio, 512)
                assert ("index" in edges) == (ratio == 4)
                assert edges["conv"].width == (20480 if ratio == 4 else 131072)
                wo = next(x for x in layer.matrices if x.module == "wo_a")
                assert wo.groups == cfg["o_groups"] and wo.cols * wo.groups == layer.heads * 512
            else:
                assert layer.tag == "swa" and "kv" not in edges
    cfg = _config(PRO)
    ratios = cast(list[int], cfg["compress_ratios"])
    ratios[:3] = [0, 4, 64]
    assert [layer.tag for layer in read_graph(cfg).layers[:3]] == [
        "swa",
        "weighted_c4",
        "weighted_c64",
    ]
    with pytest.raises(ValueError, match="compression schedule"):
        read_graph(cfg | {"compress_ratios": ratios[:-1]})
    with pytest.raises(ValueError, match="target"):
        read_graph(cfg | {"dspark_target_layer_ids": [59, 60, 61]})


def test_region_block_causal_boundaries_and_heterogeneous_heads() -> None:
    step = read_graph(STEP)
    assert Counter(layer.tag for layer in step.layers) == {"swa": 69, "region_sparse": 23}
    assert sum(bool(layer.experts) for layer in step.layers) == 88
    assert (
        step.draft
        and len(step.draft.layers) == 3
        and not any(layer.experts for layer in step.draft.layers)
    )
    assert all(
        any(x.module == "g_proj" and x.rows == layer.heads for x in layer.matrices)
        for layer in step.layers
    )
    bank = next(e for e in step.layers[3].edges if e.kind == "kv")
    assert (bank.pool, bank.limit, bank.groups, bank.lag) == (8, 4096, 4, 1)
    assert [visits(n, bank) - visits(n - 1, bank) for n in (1, 8, 9, 4104, 4105)] == [
        1,
        8,
        9,
        4104,
        4097,
    ]
    cfg = _config(STEP)
    custom = read_graph(
        cfg
        | {
            "num_sliding_attention_heads": 32,
            "head_dim_sliding_attention": 128,
            "num_attention_groups_sliding_attention": 2,
        }
    )
    assert (custom.layers[0].heads, custom.layers[0].kv_heads, custom.layers[0].edges[0].width) == (
        32,
        2,
        512,
    )
    assert custom.layers[3] == step.layers[3]
    with pytest.raises(ValueError, match="contradictory"):
        read_graph(cfg | {"moe_layers_enum": "4,7,11"})
    with pytest.raises(ValueError, match="Boolean"):
        read_graph(cfg | {"use_head_wise_attn_gate": 1})
    for name, nblocks in ((M3, 57), ("minimax-m3.1-flash", 60)):
        g = read_graph(name)
        assert sum(layer.tag == "block_sparse" for layer in g.layers) == nblocks
        assert sum(bool(layer.experts) for layer in g.layers) == 57
        bank = next(e for e in g.layers[-1].edges if e.kind == "kv")
        assert (bank.block, bank.local, bank.groups) == (128, 1, 4)
        assert [visits(n, bank) - visits(n - 1, bank) for n in (2048, 2049, 2176, 2177)] == [
            2048,
            1921,
            2048,
            1921,
        ]
        c = _config(name)
        sparse = cast(dict[str, object], c["sparse_attention_config"])
        on = read_graph(
            c | {"sparse_attention_config": sparse | {"sparse_disable_index_value": [0] * 60}}
        )
        assert any(m.module == "index_v_proj" for m in on.layers[-1].matrices)
        assert not any(m.module == "index_v_proj" for m in g.layers[-1].matrices)
        assert next(e.width for e in on.layers[-1].edges if e.kind == "index") == 1024
        for params in (
            {"sparse_attention_freq": [0] * 59},
            {"sparse_init_block": 16},
            {"sparse_block_size": 0},
            {"use_sparse_attention": "false"},
        ):
            with pytest.raises(ValueError):
                read_graph(c | {"sparse_attention_config": sparse | params})
        with pytest.raises(ValueError, match="mask"):
            read_graph(c | {"moe_layer_freq": [1] * 59})


@pytest.mark.parametrize("width", [7, 16, 17, 20, 25])
def test_region_selection_intersects_sliding_retention(width: int) -> None:
    cfg = _config(STEP)
    spec = cast(dict[str, object], cfg["sparse_config"]) | dict(
        topk=2, apply_to_layer_types=["sliding_attention"]
    )
    graph = read_graph(cfg | dict(sparse_config=spec, sliding_window=width))
    layers = graph.layers
    assert Counter(layer.tag for layer in layers) == {"region_sparse": 69, "gqa": 23}
    edge = {e.kind: e for e in layers[0].edges}
    kv, index = edge["kv"], edge["index"]
    assert kv.retention == index.retention == width
    assert kv.pool == index.stride == 8
    counts = [min(n, width, 16 + (n - 1) % 8 + 1) for n in range(1, 81)]
    keys = [(n - 1) // 8 - max(0, n - width) // 8 for n in range(1, 81)]
    for n in range(1, 81):
        assert visits(n, kv) == sum(counts[:n])
        assert visits(n, index) == sum(keys[:n])
    for start, chunk in ((0, 13), (10, 8), (58, 5)):
        work = Work(1, 80, 3, reusable_prefix=start)
        wave = Wave("prefill", work, Mesh(), Policy(chunk=chunk, reuse=True), Precision(), 1)
        assert wave.union(index) == sum(
            min(i + chunk, 80) // 8 - max(0, i + 1 - width) // 8 for i in range(start, 80, chunk)
        )
        scored = access(wave, layers[0], 0, index)
        assert scored.mac == sum(k for k in keys[start:] if k > 2) * index.mac
        assert scored.resident == ((width + 7) // 8) * index.width
        assert access(wave, layers[0], 0, kv).resident == width * kv.width * 2
    bad = spec | dict(apply_to_layer_types=["unknown"])
    with pytest.raises(ValueError, match="apply_to_layer_types"):
        read_graph(cfg | dict(sparse_config=bad))


def test_tied_global_kv_and_optional_per_layer_inputs() -> None:
    for name, full, global_width, local_width in (
        (GEMMA, 5, 1280, 4096),
        ("gemma-4-31b", 10, 2560, 8192),
    ):
        base = read_graph(name)
        assert Counter(layer.tag for layer in base.layers) == {"swa": 5 * full, "gqa": full}
        assert ("moe" in base.traits) == (name == GEMMA)
        for layer in base.layers:
            is_global = layer.tag == "gqa"
            assert any(x.module == "v_proj" for x in layer.matrices) != is_global
            assert layer.edges[0].width == (global_width if is_global else local_width)
        cfg = _config(name)
        assert not any(e.kind == "lookup" for layer in base.layers for e in layer.edges)
        extra = read_graph(
            cfg | {"vocab_size_per_layer_input": 257, "hidden_size_per_layer_input": 32}
        )
        assert all(
            any(e.format == "per_layer" and (e.rows, e.width) == (257, 32) for e in layer.edges)
            for layer in extra.layers
        )
        a, b = (_solve(_fixed(g) | {"precision": "BF16"})["plans"][0] for g in (base, extra))
        assert b["hbm_bytes"] - a["hbm_bytes"] == len(base.layers) * 32 * 2 * (
            257 + 3 * base.hidden
        )
        with pytest.raises(ValueError, match="rows"):
            read_graph(cfg | {"vocab_size_per_layer_input": 0, "hidden_size_per_layer_input": 32})


def test_external_spark_and_native_nextn_are_composable() -> None:
    solo = read_graph(SPARK)
    assert solo.prediction == "dspark" and solo.block_size == 5
    assert (solo.target_depth, solo.target_layer_ids) == (93, (2, 23, 47, 71, 89))
    assert any(
        (m.module, m.rows, m.cols) == ("main_proj", 7168, 5 * 7168) for m in solo.layers[0].matrices
    )
    assert any((m.module, m.rows) == ("lm_head", 163840) for m in solo.layers[-1].matrices)
    alone = _solve(_fixed(SPARK, SKUS[3]) | {"precision": "BF16"})["plans"][0]
    assert alone["prediction"]["parallel_positions"] == 5 and alone["commits_milli"] == 5000
    assert alone["prediction"]["resident_bytes"] == sum(
        m.rows * m.cols * m.copies * 2
        for layer in solo.layers
        for m in matrices(layer, solo.hidden, False)
    )
    assert read_graph(KIMI).draft is None
    with pytest.raises(ValueError, match="draft"):
        read_graph({"catalog": KIMI, "draft": "kimi-k3-dspark"})
    with pytest.raises(ValueError, match="draft"):
        read_graph({"catalog": FLASH, "draft": SPARK})
    target = {"catalog": KIMI, "draft": SPARK}
    q = _fixed(KIMI, SKUS[3], 128) | dict(
        model=target,
        precision="W4A16",
        features=dict(drafts=[0, 5, 6]),
        search=dict(mesh=dict(pp=[2], tp=[2], pcp=[1], dcp=[1], ep=[64], etp=[1], cuts=[48])),
    )
    union = _solve(q)
    base, row, bad = union["plans"]
    assert union["derived_draft"] and bad["can"] == "excluded" and "block_size" in bad["conflict"]
    assert row["commits_milli"] == 4750
    d = row["prediction"]
    assert d["serial_steps"] == 1 and d["parallel_positions"] == 5 and d["serial_ns"] > 0
    assert d["feedback_bytes"] == 5 * 4 and d["feature_bytes"] == 6 * 5 * 7168 * 2
    assert d["resident_bytes"] > 0 and d["cache_bytes"] > 0 and d["work"]["fabric"] > 0
    assert row["decode"]["boundary_bytes"] - base["decode"]["boundary_bytes"] >= 3 * 6 * 7168 * 2
    assert row["decode"]["time_ns"] >= d["serial_ns"]
    assert row["hbm_bytes"] >= base["hbm_bytes"] and not row["missing"]
    assert [edge[0] for edge in row["decode"]["crossings"] if edge[2] == "feature"] == list(
        solo.target_layer_ids
    )

    native = _fixed(FLASH, SKUS[3], 32) | dict(precision="BF16", features=dict(drafts=[0, 1, 3]))
    results = _solve(native)
    _, one, three = results["plans"]
    a, b = one["prediction"], three["prediction"]
    assert b["kind"] == "nextn" and b["serial_steps"] == 3
    assert b["resident_bytes"] == a["resident_bytes"] > 0 and b["step_jobs"] == a["step_jobs"] * 3
    assert b["serial_ns"] == 3 * a["serial_ns"] > 0
    for port in ("mac", "hbm", "fabric"):
        assert b["work"][port] == 3 * a["work"][port] > 0
    manual = _solve(
        native
        | dict(workload=results["workload"] | dict(draft_weight_bytes=1234, draft_step_ns=100))
    )
    assert not manual["derived_draft"] and "prediction" not in manual["plans"][-1]


def test_bidirectional_iterations_ring_and_ulysses() -> None:
    g = read_graph(DIT)
    assert g.mode == "bidirectional_iterative" and g.iteration
    assert asdict(g.iteration) == dict(
        image_tokens=118800, text_tokens=256, steps=50, branches=2, patch_elements=64
    )
    assert [layer.tag for layer in g.layers] == ["double_stream"] * 20 + ["single_stream"] * 40
    hidden = g.hidden
    t = 64 + 16
    q = _fixed(DIT, SKUS[3], 4) | dict(
        precision="BF16",
        features=dict(context=["ring", "ulysses"]),
        search=dict(mesh=dict(tp=[1], dcp=[2], pcp=[4], pp=[1], ep=[1])),
    )
    r = _solve(q)
    assert r["workload"]["input_tokens"] == t
    single = _solve(q | dict(workload=r["workload"] | {"steps": 1}))
    both = 2
    local = both * (t // 4) * hidden * 2
    for x, y in zip(r["plans"], single["plans"], strict=True):
        assert x["can"] == "witness" and x["hbm_bytes"] == y["hbm_bytes"]
        assert (
            x["decode"]["time_ns"] == 0 and x["prefill"]["time_ns"] == 3 * y["prefill"]["time_ns"]
        )
        assert all(x["prefill"]["work"][k] == 3 * v for k, v in y["prefill"]["work"].items())
        # QKV into head groups, KV around the remaining ring, context back.
        sends = 6 * local if y["features"]["context"] == "ring" else 4 * (local // 2) + 2 * local
        assert y["prefill"]["work"]["fabric"] == sends * 60
        mlp = cast(int, _config(DIT)["ffn_hidden_size"])
        projection = t * (4 * hidden**2 + 2 * hidden * mlp) // 4
        attention = t * t * 2 * hidden // 4
        modulation = (20 * 12 + 40 * 3) * hidden**2
        patches = 2 * (64 // 4) * 64 * hidden
        assert y["prefill"]["work"]["mac"] == both * (
            60 * (projection + attention) + modulation + patches
        )
    assert r["plans"][1]["prefill"]["work"]["fabric"] < r["plans"][0]["prefill"]["work"]["fabric"]
    pipeline = _solve(q | dict(search=dict(mesh=dict(tp=[1], pcp=[2], dcp=[2], pp=[2], ep=[1]))))
    for plan in pipeline["plans"]:
        stage = plan["prefill"]
        assert stage["boundary_bytes"] == 3 * both * (t // 2) * hidden * 2
        assert (
            stage["work"]["fabric"]
            == stage["boundary_bytes"]
            + 3 * 60 * 2 * both * (t // 2) * hidden * 2
            + 2 * (64 // 2) * 64 * 2
        )
    for invalid in ({"output_tokens": 2}, {"steps": 0}, {"video_tokens": 11}):
        with pytest.raises(ValueError):
            _solve(q | dict(workload=r["workload"] | invalid))
    with pytest.raises(ValueError, match="DiT"):
        read_graph(_config(DIT) | {"single_stream_layers": 39})


def test_cube_tile_vector_cast_native_and_weight_only() -> None:
    graph = Graph(33, 33, (Layer("projection", (Matrix("linear", 17, 33),), ()),))

    def evaluate(fmt: str, sku: str = SKUS[1], **fields: object) -> _Result:
        q = _fixed(graph, sku)
        return _solve(
            q | dict(precision={"linear": fmt}, hardware=dict(devices=1, sku=sku, **fields))
        )

    a = evaluate("INT8")
    work = a["plans"][0]["decode"]["work"]
    assert work["raw_mac"] == 561 and work["effective_cube_ops"] == 2 * 16 * 32 * 64
    assert work["dequant_bytes"] == 0
    assert Packing(4, nz=True).storage(17, 33) == 64 * 48 // 2
    assert Packing(8, nz=True).storage(17, 33) == 32 * 48
    assert Packing(16, nz=True).storage(17, 33) == 32 * 48 * 2
    for name in ("FP8", "MXFP4"):
        assert evaluate(name)["plans"][0]["can"] == "excluded"
        native = evaluate(name, SKUS[3])["plans"][0]
        assert native["can"] == "witness" and native["decode"]["work"]["dequant_bytes"] == 0
        soft = evaluate(name + "_BF16", vector_cast_bytes_per_s=NS)["plans"][0]
        assert soft["can"] == "witness"
        assert soft["decode"]["work"]["effective_cube_ops"] == 2 * 16 * 32 * 48
        assert soft["decode"]["work"]["dequant_bytes"] == 2 * 17 * 33
        assert soft["decode"]["time_ns"] >= 2 * 17 * 33
    assert evaluate("INT4", SKUS[3])["plans"][0]["can"] == "excluded"
    assert evaluate("INT4")["plans"][0]["can"] == "witness"
    assert evaluate("W4A16")["plans"][0]["decode"]["work"]["dequant_bytes"] == 2 * 561
    with pytest.raises(ValueError, match="unsupported"):
        Hardware(1, sku=SKUS[0], cube_ops_per_s={"fp8": 6 * NS})


def _ragged_case() -> dict[str, object]:
    layer = Layer("expert", (Matrix("expert", 17, 33),), (), experts=1, routed=1)
    g = Graph(33, 33, (layer,))
    return _fixed(g, SKUS[1], tokens=300) | dict(
        model=json.loads(json.dumps(asdict(g))), precision="W8A8_DYNAMIC", features={"chunk": [128]}
    )


def test_sparse_expert_launch_geometry_and_short_last_chunk() -> None:
    request = _ragged_case()
    result = _solve(request)
    row = result["plans"][0]
    # This expert sees 128, 128, 44 rows. Redistributing the last chunk
    # across three launches would give 3*112 padded rows rather than 304.
    pre = row["prefill"]["work"]
    assert pre["raw_mac"] == 300 * 17 * 33
    assert pre["effective_cube_ops"] == 2 * (128 + 128 + 48) * 32 * 64
    assert row["decode"]["work"]["effective_cube_ops"] == 2 * 16 * 32 * 64
    rows = result["ledger"]
    columns = rows["term_columns"]
    expert = next(t for t in rows["terms"] if t[columns.index("calls")] == 300)
    assert [expert[columns.index(k)] for k in ("reads", "tail_calls", "tail_reads")] == [3, 44, 1]
    # One request reaches each of three experts in a batch smaller than M=16.
    g = Graph(33, 33, (Layer("expert", (Matrix("expert", 17, 33),), (), experts=8, routed=3),))
    sample = _solve(request | dict(model=g, features={}))["plans"][0]["decode"]["work"]
    assert sample["raw_mac"] == 3 * 17 * 33
    assert sample["effective_cube_ops"] == 3 * 2 * 16 * 32 * 64
    joint = _solve(
        _fixed(g) | dict(quant_recipes=["BF16", "W8A8_DYNAMIC"], features=dict(expert_bits=[8]))
    )
    assert [x["missing"] for x in joint["plans"]] == [["assume.equivalent_precision"], []]
    assert joint["joint"]["can"]["witnesses"] == [1]


def test_real_joint_quantization_switch_across_generations() -> None:
    for sku, front in ((SKUS[0], []), (SKUS[1], [0]), (SKUS[3], [1])):
        req = _fixed(PRO, sku, 32, batch=2, tokens=1024)
        work = cast(dict[str, int], req["workload"])
        r = _solve(req | dict(checkpoints=[W4_PRO, HF_PRO], workload=work | dict(output_tokens=32)))
        a, b = r["plans"]
        assert r["joint"]["worth"]["pareto"] == front
        assert r["joint"]["worth"]["quality_equivalence_assumed"]
        if sku == SKUS[3]:
            assert b["hbm_bytes"] < a["hbm_bytes"] and b["tpot_ns"][0] < a["tpot_ns"][0]
        else:
            assert set(b["unsupported_modes"]) == {"fp8_e4m3", "mxfp4"}
        if sku == SKUS[1]:
            assert r["joint"]["must"]["forced_mechanisms"]["quantization"] == W4_PRO
        if sku == SKUS[0]:
            assert "hbm_bytes" in {gap["resource"] for gap in a["violations"]}


def _budget_case() -> dict[str, object]:
    g = Graph(
        64,
        64,
        (
            Layer(
                "dense",
                (Matrix("linear", 1024, 1024),),
                (Edge("kv", 0, 1024, 128),),
                heads=1,
                kv_heads=1,
            ),
        ),
    )
    return _fixed(g, SKUS[1], 2, tokens=512, batch=2) | dict(
        hardware=dict(devices=2, sku=SKUS[1], hbm_bytes=1200000),
        quant_recipes=["BF16", "W8A8_DYNAMIC", "W4A16", "FP8_MXFP4"],
        features=dict(kv_bits=[16, 8], chunk=[0, 128]),
        assume=["equivalent_precision"],
        space=dict(prune=True),
    )


def _same_survivors(req: dict[str, object]) -> tuple[_Result, _Result]:
    brute, fast = (_solve(req | dict(space=dict(prune=flag))) for flag in (False, True))
    assert brute["topologies"] == fast["topologies"]

    def normalized(r: _Result, ids: list[int]) -> list[tuple[int, Choice, int, int, list[int]]]:
        return [
            (x["topology"], x["features"], x["hbm_bytes"], x["prefill"]["time_ns"], x["tpot_ns"])
            for i in ids
            for x in [r["plans"][i]]
        ]

    for x, y in zip(
        [*brute["fixed"], brute["joint"]], [*fast["fixed"], fast["joint"]], strict=True
    ):
        for status in ("witnesses", "open"):
            assert normalized(brute, x["can"][status]) == normalized(fast, y["can"][status])
        assert normalized(brute, x["worth"]["pareto"]) == normalized(fast, y["worth"]["pareto"])
        for key in ("forced_mechanisms", "minimum_values", "remaining_alternatives"):
            assert x["must"][key] == y["must"][key]
        assert [m["changes"] for m in x["must"]["minimal_feature_sets"]] == [
            m["changes"] for m in y["must"]["minimal_feature_sets"]
        ]
    start = 0
    for row in fast["plans"]:
        end = start + row["multiplicity"]
        block = brute["plans"][start:end]
        if row["multiplicity"] > 1 or row["screen"]:
            assert all(z["can"] == "excluded" for z in block)
            for leaf in block:
                if row["screen"] and not leaf["conflict"]:
                    dc, _, wt, state, reads, rounds, deadline = row["screen"][:7]
                    phase = leaf["decode"] if dc else leaf["prefill"]
                    assert wt + state <= sum(s["hbm_bytes"] for s in phase["stages"])
                    assert reads <= phase["work"]["hbm"] and rounds <= phase["work"]["rounds"]
                    assert deadline >= phase["limit_ns"]
        start = end
    assert start == len(brute["plans"])
    return brute, fast


def test_screen_soundness_quantized_must_and_all_pareto_ties() -> None:
    req = _budget_case()
    raw, fast = _same_survivors(req)
    assert len(raw["plans"]) == 16 and len(fast["plans"]) == 7
    stats = fast["space"]["statistics"]
    assert (stats["lower_bound_pruned"], stats["hardware_excluded"], stats["exact_candidates"]) == (
        8,
        4,
        4,
    )
    assert fast["joint"]["must"]["forced_mechanisms"] == {
        "weight_quantized": True,
        "kv_quantized": True,
        "quantization": "W4A16",
        "kv_bits": 8,
    }
    assert len(fast["joint"]["worth"]["pareto"]) == 2
    # Two schedules of a single wave are identical. Neither tie may disappear.
    ties = _same_survivors(req | dict(features=dict(kv_bits=[8], chunk=[0, 512])))[1]
    assert len(ties["joint"]["worth"]["pareto"]) == 2
    both = _same_survivors(
        req
        | dict(
            hardware=dict(devices=2, sku=SKUS[1]),
            search=dict(mesh=dict(tp=[1, 2], ep=[1], pp=[1], pcp=[1], dcp=[1])),
        )
    )[1]
    assert both["space"]["statistics"]["dominance_pruned"] > 0
    assert both["space"]["statistics"]["phase_reuses"] > 0
    assert not both["joint"]["must"]["forced_mechanisms"]
    for reason, fields in ((2, dict(hbm_bytes_per_s=10)), (3, dict(collective_round_ns=10**10))):
        _, pruned = _same_survivors(
            req
            | dict(
                hardware=dict(devices=2, sku=SKUS[1], **fields),
                search=dict(mesh=dict(tp=[2], ep=[1], pp=[1], pcp=[1], dcp=[1])),
            )
        )
        assert reason in {row["screen"][1] for row in pruned["plans"] if row["screen"]}


def test_summary_preserves_all_marginals_edits_and_ties_across_grids() -> None:
    split = _budget_case() | {
        "search": {"deployments": ["disaggregated", "colocated"]},
        "hardware": {"sku": SKUS[1], "devices": 2},
    }
    for req in (
        split,
        _budget_case(),
        _case("qwen3-0.6b", SKUS[1], 2) | {"quant_recipes": ["W4A16", "FP8_MXFP4"]},
        _case(DIT, SKUS[3], 2),
        _fixed("deepseek-v3.2-prune-3l", SKUS[3], 8) | {"checkpoint": "default"},
        _fixed(PRO, SKUS[0]) | {"checkpoint": HF_PRO},
    ):
        reference = _solve(req)
        joint = reference["joint"]
        compact = solve_summary(req)
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert solve_summary(req, executor=pool) == compact
        assert compact["topologies"] == reference["topologies"]
        assert compact["can"] == {
            "status": joint["can"]["status"],
            "counts": {
                "witness": len(joint["can"]["witnesses"]),
                "open": len(joint["can"]["open"]),
                "excluded": len(joint["can"]["excluded"]),
            },
        }
        before = cast(dict[str, object], joint["must"])
        assert compact["must"] == {
            k: before[k]
            for k in (
                "forced_mechanisms",
                "minimum_values",
                "remaining_alternatives",
                "minimal_feature_sets",
                "conditional",
            )
        }
        expected = []
        for idx in joint["worth"]["pareto"]:
            r = reference["plans"][idx]
            expected.append(
                {
                    "plan": idx,
                    "topology": r["topology"],
                    "features": r["features"],
                    "hbm_bytes": r["hbm_bytes"],
                    "host_bytes": r["host_bytes"],
                    "prefill_ns": r["prefill"]["time_ns"],
                    "tpot_ns": r["tpot_ns"],
                }
            )
        assert compact["worth"] == {
            "pareto": expected,
            "quality_equivalence_assumed": joint["worth"]["quality_equivalence_assumed"],
        }
        stats = cast(dict[str, int], compact["statistics"])
        for key, value in reference["space"]["statistics"].items():
            if key not in (
                "phase_reuses",
                "phase_evaluations",
                "layer_reuses",
                "dominated_clock_lines",
            ):
                assert stats[key] == value
        selected = cast(dict[str, object], compact["selected"])
        if joint["can"]["status"] == "excluded":
            assert not selected
            continue
        original = reference["plans"][cast(int, selected["plan"])]
        (point,) = cast(_Result, selected["report"])["plans"]
        assert point["features"] == original["features"]
        assert point["missing"] == original["missing"]
        assert point["decode"]["work"] == original["decode"]["work"]
        assert point["prefill"]["work"] == original["prefill"]["work"]
        assert point["can"] == joint["can"]["status"]


@pytest.mark.case_timeout(120)
def test_summary_selected_point_is_independently_replayable() -> None:
    path = _require_kernel()
    selected = cast(dict[str, object], solve_summary(_budget_case())["selected"])
    report = cast(dict[str, object], selected["report"])
    assert "accepted 1 plans" in verify_with_lean(report, lean=path, timeout=90)


def test_projection_is_conditional_and_launch_preserves_layer_scope() -> None:
    q = _fixed("deepseek-v3.2-prune-3l", SKUS[3], 8)
    r = _solve(q | dict(checkpoint="default"))
    assert r["plans"][0]["can"] == "open"
    assert "assume.project_checkpoint_geometry" in r["plans"][0]["missing"]

    def launch(r: _Result) -> dict[str, object]:
        items = r["joint"]["must"]["vllm_feature_mapping"]
        return {
            str(x["path"]): x.get("value") for x in cast(list[dict[str, object]], items[0]["both"])
        }

    c8 = launch(_solve(_fixed("deepseek-r1", SKUS[1], 32) | dict(checkpoint=W4_R1)))
    assert c8["--quantization"] == "ascend" and c8["--kv-cache-dtype"] == "auto"
    quant = cast(dict[str, dict[str, str]], c8["--quantization-config"])
    assert len(quant["cache_quantization"]) == 48 and "46" not in quant["cache_quantization"]
    assert quant["cache_quantization"]["48"] == "FAQuant"
    block = launch(_solve(_fixed(M3, SKUS[3], 32) | dict(precision="FP8_MXFP4")))
    assert "--attention-config" in block and "additional_config.fp8_mode" in block
    q = _fixed(KIMI, SKUS[3], 128) | dict(
        model={"catalog": KIMI, "draft": SPARK}, features=dict(drafts=[5]), precision="W4A16"
    )
    draft = cast(dict[str, object], launch(_solve(q))["--speculative-config"])
    assert draft["method"] == "dspark" and draft["block_size"] == 5 and draft["model"] == SPARK


def _acceptance(name: str) -> dict[str, object]:
    model_id, sku, n, pp, tp, pcp, dcp, extra = {
        "p0-ds": (DS, SKUS[1], 32, 1, 2, 1, 1, dict(lookup=["shard"], drafts=[3])),
        "p0-kimi": (KIMI, SKUS[1], 128, 1, 2, 1, 1, dict(mla=["absorb"])),
        "p0-glm": (GLM, SKUS[3], 32, 1, 2, 1, 1, dict(mla=["decode"])),
        "p0-flash": (FLASH, SKUS[1], 16, 1, 2, 1, 1, dict(drafts=[2])),
        "p0-qwen": (QWEN, SKUS[0], 8, 1, 2, 1, 1, dict(lookup=["shard"])),
        "compression": (PRO, SKUS[3], 64, 1, 2, 1, 1, dict(drafts=[5])),
        "blocks": (M3, SKUS[3], 32, 1, 2, 1, 1, dict(chunk=[128])),
        "region": (STEP, SKUS[3], 32, 1, 2, 1, 1, dict(drafts=[2])),
        "sliding": (GEMMA, SKUS[3], 4, 1, 2, 1, 1, {}),
        "layer-input": (GEMMA, SKUS[2], 4, 1, 2, 1, 1, dict(lookup=["shard"])),
        "external": (KIMI, SKUS[3], 128, 2, 2, 1, 1, dict(drafts=[5])),
        "standalone": (SPARK, SKUS[1], 1, 1, 1, 1, 1, {}),
        "iteration": (DIT, SKUS[3], 8, 2, 1, 4, 2, dict(context=["ring", "ulysses"])),
        "switch-a2": (PRO, SKUS[0], 32, 1, 1, 1, 1, {}),
        "switch-a3": (PRO, SKUS[1], 32, 1, 1, 1, 1, {}),
        "switch-a5": (PRO, SKUS[3], 32, 1, 1, 1, 1, {}),
        "software": (PRO, SKUS[1], 64, 1, 2, 1, 1, dict(chunk=[128])),
        "scoped": ("deepseek-r1", SKUS[1], 32, 1, 2, 1, 1, {}),
    }[name]
    mesh = dict(
        tp=[tp],
        ep=[n // pp if "moe" in read_graph(model_id).traits else 1],
        etp=[1],
        pcp=[pcp],
        dcp=[dcp],
        pp=[pp],
    )
    if name == "external":
        mesh["cuts"] = [48]
    if name == "iteration":
        mesh["cuts"] = [20]
    req = _case(model_id, sku, n, batch=2, tokens=4105 if name in ("blocks", "region") else 1024)
    req.update(features=extra, search=dict(mesh=mesh), checkpoint="default")
    if name == "external":
        req["model"] = {"catalog": KIMI, "draft": SPARK}
    if name == "layer-input":
        req["model"] = _config(GEMMA) | dict(
            vocab_size_per_layer_input=257, hidden_size_per_layer_input=32
        )
    if name.startswith("switch"):
        del req["checkpoint"]
        req["checkpoints"] = [W4_PRO, HF_PRO]
        cast(dict[str, int], req["workload"])["output_tokens"] = 32
    if name == "software":
        req.update(checkpoint=HF_PRO, execution="weight_only", layout="NZ")
    if name == "scoped":
        req["checkpoint"] = W4_R1
    return req


CASES = [
    "p0-ds",
    "p0-kimi",
    "p0-glm",
    "p0-flash",
    "p0-qwen",
    "compression",
    "blocks",
    "region",
    "sliding",
    "layer-input",
    "external",
    "standalone",
    "iteration",
    "switch-a2",
    "switch-a3",
    "switch-a5",
    "software",
    "scoped",
    "ragged",
    "mode-block",
    "read-block",
    "round-block",
]

FORGERIES = {
    "peak": "switch-a5",
    "fractal": "blocks",
    "exemption": "region",
    "admission": "switch-a3",
    "cast": "software",
    "cache": "scoped",
    "bound": "pruned",
    "erased": "pruned",
    "tail": "ragged",
    "dominance": "pruned",
}


def _proof_request(name: str) -> dict[str, object]:
    if name == "ragged":
        return _ragged_case()
    if name == "mode-block":
        return _case(GEMMA, SKUS[0], 2) | dict(precision="FP8_MXFP4")
    if name in ("read-block", "round-block"):
        q = _proof_request("pruned")
        overrides = (
            {"hbm_bytes_per_s": 10} if name == "read-block" else {"collective_round_ns": 10**10}
        )
        return q | dict(
            hardware=dict(devices=2, sku=SKUS[1], **overrides),
            search=dict(mesh=dict(tp=[2], ep=[1], pp=[1], pcp=[1], dcp=[1])),
        )
    if name == "pruned":
        g = cast(Graph, _budget_case()["model"])
        return _budget_case() | {"model": json.loads(json.dumps(asdict(g)))}
    return _acceptance(name)


def _mutate(report: _Result, kind: str) -> None:
    ledger = report["ledger"]
    if kind == "peak":
        ledger["lanes"][0][2] += 1
    if kind in ("fractal", "cast"):
        column = ledger["term_columns"].index(
            "dequant_bytes" if kind == "cast" else "effective_cube_ops"
        )
        term = next(t for t in ledger["terms"] if t[column])
        term[column] += 1
    if kind == "tail":
        i = ledger["term_columns"].index("tail_calls")
        term = next(t for t in ledger["terms"] if t[i])
        term[i] -= 1
    if kind == "dominance":
        report["space"]["statistics"]["dominance_pruned"] += 1
    if kind == "exemption":
        spec = cast(list[dict[str, object]], dict(report)["quantization"])[0]
        layouts = cast(list[dict[str, list[dict[str, object]]]], spec["layouts"])
        index = cast(list[int], spec["target"])[88]
        exempt = next(x for x in layouts[index]["weights"] if x["module"] == "experts.down_proj")
        pack = cast(dict[str, object], exempt["pack"])
        assert pack["bits"] == 16 and exempt["source"] == "exception"
        pack["bits"] = 8
    if kind == "admission":
        cast(list[str], cast(object, report["hardware"]["supported_modes"])).append("mxfp4")
    if kind == "cache":
        bank = next(
            x
            for storage in ledger["storage"]
            for x in cast(list[list[int]], storage["banks"])
            if x[2] == 8 and x[13] > 0
        )
        bank[13] -= 1
    if kind == "bound":
        report["plans"][0]["screen"][2] += 1
    if kind == "erased":
        pruned = report["plans"][0]
        assert pruned["multiplicity"] == 4
        pruned["screen"] = []
        report["space"]["statistics"]["lower_bound_pruned"] -= 4
        report["space"]["statistics"]["illegal"] += 4


@pytest.mark.parametrize("case", (*CASES, "pruned"))
@pytest.mark.case_timeout(180)
def test_lean_sku_architectures_and_pruned_domain(case: str) -> None:
    path = _require_kernel()
    r = _solve(_proof_request(case))
    assert r["joint"]["can"]["status"] == (
        "excluded" if case == "switch-a2" or case.endswith("-block") else "witness"
    )
    assert "axiom audits" in verify_with_lean(dict(r), lean=path, timeout=150)


@pytest.mark.parametrize("kind", FORGERIES)
@pytest.mark.case_timeout(180)
def test_lean_rejects_tampered_physics_and_exclusions(kind: str) -> None:
    path = _require_kernel()
    r = _solve(_proof_request(FORGERIES[kind]))
    _mutate(r, kind)
    source = emit_lean_certificate(dict(r)).encode()
    result = run_owned(
        ProcessSpec((path, "-s131072", "--stdin"), Deadline.from_timeout(150), stdin_bytes=source)
    )
    output = result.stdout + result.stderr
    assert not result.timed_out and result.exit_code != 0 and b"decide" in output
    assert b"false" in output or b"proposition" in output
