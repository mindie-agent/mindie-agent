# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exact fractional column generation and independently checkable DAG paths.

[Role] Price independent mode choices and certify integral lower bounds.
[Invariants] Fraction-free pivots use Bland's rule on a repeated basis.
[Timeouts & Locks] Finite simplex and linear DAG traversal, no locks.
[Side-Effect Policy] Read-only except for the diagnostic elapsed clock.
"""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
from math import lcm
from operator import mul
from time import perf_counter
from typing import TypeAlias

from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.ceiling_ir import (
    DagEdge,
    DualBoundCertificate,
    EventDagSpec,
    FarkasCertificate,
)
from mindie_agent.sim.schema.step import MS_PER_SECOND

from .contracts import DualSubgradientReport, ResourceChoiceProgram

_IntModes: TypeAlias = tuple[tuple[int, ...], ...]


def _dot(left: Iterable[int], right: Iterable[int]) -> int:
    multiply: Callable[[int, int], int] = mul
    return sum(map(multiply, left, right))


def _sparse_dot(terms: Iterable[tuple[int, int]], vector: Sequence[int]) -> int:
    return sum(value * vector[i] for i, value in terms)


def _integer_problem(program: ResourceChoiceProgram) -> bool:
    size = program.num_resources
    return (
        type(size) is int and size >= 0
        and len(program.global_work) == size
        and all(type(value) is int for value in program.global_work)
        and all(modes and all(
            len(mode) == size and all(type(value) is int for value in mode) for mode in modes
        ) for modes in program.site_modes)
    )


def check_farkas_dual(prog: ResourceChoiceProgram, cert: FarkasCertificate) -> bool:
    """INV-SOUND-GLOBAL-BOUND-AND-SURFACE checks all declared modes against the same resource weights."""
    if not (
        _integer_problem(prog)
        and type(cert.scale_d) is int and type(cert.lower_bound_ns) is int
        and all(type(value) is int for value in cert.lambda_num)
        and all(type(value) is int for value in cert.mu_num)
    ):
        return False
    lam = cert.lambda_num
    terms = tuple((i, value) for i, value in enumerate(lam) if value)
    return (
        cert.scale_d > 0
        and len(lam) == prog.num_resources
        and all(value >= 0 for value in lam)
        and sum(lam) <= cert.scale_d
        and len(cert.mu_num) == len(prog.site_modes)
        and all(
            all(mu <= _sparse_dot(terms, mode) for mode in modes)
            for mu, modes in zip(cert.mu_num, prog.site_modes, strict=True)
        )
        and cert.lower_bound_ns * cert.scale_d <= _sparse_dot(terms, prog.global_work) + sum(cert.mu_num)
    )


def _valid_edge(edge: DagEdge, size: int) -> bool:
    return (
        type(edge.src) is int and type(edge.dst) is int and type(edge.wire_ns) is int
        and 0 <= edge.src < size and 0 <= edge.dst < size and edge.wire_ns >= 0
    )


def eval_checked_path(dag: EventDagSpec, edge_indices: tuple[int, ...], sink_id: int) -> int | None:
    quanta = dag.node_quantum_ns
    if type(sink_id) is not int or not 0 <= sink_id < len(quanta) or type(quanta[sink_id]) is not int or quanta[sink_id] < 0:
        return None
    total, head, seen = quanta[sink_id], sink_id, {sink_id}
    for index in reversed(edge_indices):
        if type(index) is not int or not 0 <= index < len(dag.edges):
            return None
        edge = dag.edges[index]
        if not _valid_edge(edge, len(quanta)) or edge.dst != head or edge.src in seen:
            return None
        if type(quanta[edge.src]) is not int or quanta[edge.src] < 0:
            return None
        total += quanta[edge.src] + edge.wire_ns
        head = edge.src
        seen.add(head)
    return total


def _price(weights: Sequence[int], base: Sequence[int], sites: Sequence[_IntModes]) -> tuple[int, ...]:
    def price_mode(mode: tuple[int, ...]) -> int:
        return _dot(weights, mode)

    selected = [min(modes, key=price_mode) for modes in sites]
    columns: zip[tuple[int, ...]] = zip(base, *selected, strict=True)
    return tuple(sum(values) for values in columns)


def _solve_master(base: Sequence[int], sites: Sequence[_IntModes]) -> tuple[tuple[Fraction, ...], set[int], Fraction]:
    size = len(base)
    columns: list[tuple[int, ...] | None] = [None] * size + [_price((0,) * size, base, sites)]

    def priced_column(index: int) -> tuple[int, ...]:
        column = columns[index]
        assert column is not None
        return column
    basis = list(range(size))
    inverse = [[int(i == j) for j in range(size)] for i in range(size)]
    rhs = [1] * size
    denom = 1
    warm_bases: set[tuple[int, ...]] = set()
    bland = False
    while True:
        x = [0] * size
        for variable, row in zip(basis, inverse, strict=True):
            if variable >= size:
                x = [a + b for a, b in zip(x, row, strict=True)]
        key = tuple(sorted(basis))
        if key in warm_bases:
            bland = True
            warm_bases.clear()
        if not bland:
            warm_bases.add(key)

        column = _price(x, base, sites)
        reduced = _dot(x, column) - denom
        slack_index = min(range(size), key=x.__getitem__)
        if reduced >= 0 and x[slack_index] >= 0:
            slack = {var for var, value in zip(basis, rhs, strict=True) if var < size and value > 0}
            normalization = sum(x)
            return tuple(Fraction(value, normalization) for value in x), slack, Fraction(denom, normalization)

        if bland:
            entering = next((j for j, value in enumerate(x) if value < 0), None)
            if entering is None:
                entering = next((j for j in range(size, len(columns)) if _dot(x, priced_column(j)) < denom), None)
        else:
            entering = slack_index if x[slack_index] < min(0, reduced) else None
        if entering is None:
            if column not in columns:
                columns.append(column)
            entering = columns.index(column)

        if entering < size:
            direction = [row[entering] for row in inverse]
        else:
            direction = [_dot(row, priced_column(entering)) for row in inverse]
        leaving: int | None = None
        for i, value in enumerate(direction):
            if value <= 0:
                continue
            if leaving is None:
                leaving = i
                continue
            left, right = rhs[i] * direction[leaving], rhs[leaving] * value
            if left < right or (left == right and basis[i] < basis[leaving]):
                leaving = i
        if leaving is None:
            raise ModelingError("dual_bound_simplex_unbounded")
        pivot = direction[leaving]
        pivot_row = inverse[leaving]
        pivot_rhs = rhs[leaving]
        for i, factor in enumerate(direction):
            if i != leaving:
                inverse[i] = [(a * pivot - b * factor) // denom for a, b in zip(inverse[i], pivot_row, strict=True)]
                rhs[i] = (rhs[i] * pivot - pivot_rhs * factor) // denom
        basis[leaving] = entering
        denom = pivot


def _independent_masters(base: Sequence[int], sites: Sequence[_IntModes]) -> tuple[tuple[Fraction, ...], set[int]]:
    members = [{i for mode in modes for i, work in enumerate(mode) if work} for modes in sites]
    connected: defaultdict[int, list[int]] = defaultdict(list)
    for site, rows in enumerate(members):
        for row in rows:
            connected[row].append(site)
    unseen = set(connected)
    weights = [Fraction(0)] * len(base)
    optimum: int | Fraction = max((base[i] for i in range(len(base)) if i not in unseen), default=0)
    tight = {i for i, value in enumerate(base) if i not in unseen and value == optimum}
    for i in tight:
        weights[i] = Fraction(1, len(tight)) if optimum else Fraction(0)
    while unseen:
        pending = [min(unseen)]
        rows, group = set(), set()
        while pending:
            row = pending.pop()
            if row in rows:
                continue
            rows.add(row)
            for site in connected[row]:
                if site not in group:
                    group.add(site)
                    pending.extend(members[site])
        unseen.difference_update(rows)
        indices = sorted(rows)
        fixed = tuple(base[i] for i in indices)
        modes = [tuple(tuple(mode[i] for i in indices) for mode in sites[j]) for j in sorted(group)]
        shift = max(1, 1 - min(fixed))
        shifted = tuple(value + shift for value in fixed)
        if min(fixed) < 0:
            shifted += (shift,)
            modes = [tuple(mode + (0,) for mode in site) for site in modes]
        solution, slack, objective = _solve_master(shifted, modes)
        value = objective - shift
        if value > optimum:
            weights = [Fraction(0)] * len(base)
            for i, weight in zip(indices, solution[:len(indices)], strict=True):
                weights[i] = weight
            optimum, tight = value, set()
        if value == optimum:
            tight.update(row for i, row in enumerate(indices) if i not in slack)
    return tuple(weights), tight


def solve_farkas_dual(prog: ResourceChoiceProgram) -> tuple[FarkasCertificate, DualSubgradientReport]:
    start = perf_counter()
    size = prog.num_resources
    if not _integer_problem(prog):
        raise ValueError("inconsistent resource-choice dimensions")
    names = tuple(f"r{i}" for i in range(size))
    zero_modes: list[tuple[int, ...]] = []
    if all(w <= 0 for w in prog.global_work):
        for modes in prog.site_modes:
            mode = next((candidate for candidate in modes if max(candidate, default=0) <= 0), None)
            if mode is None:
                break
            zero_modes.append(mode)
    if len(zero_modes) == len(prog.site_modes) and all(w <= 0 for w in prog.global_work):
        weights = (Fraction(0),) * size
        zero_work: zip[tuple[int, ...]] = zip(prog.global_work, *zero_modes, strict=True)
        tight = tuple(name for name, values in zip(names, zero_work, strict=True) if sum(values) == 0)
    else:
        base = list(prog.global_work)
        sites = []
        for modes in prog.site_modes:
            work_by_resource: zip[tuple[int, ...]] = zip(*modes, strict=True)
            minimum = tuple(min(values) for values in work_by_resource)
            base = [a + b for a, b in zip(base, minimum, strict=True)]
            residuals = tuple({
                tuple(a - b for a, b in zip(mode, minimum, strict=True)): None
                for mode in modes
            })
            if all(any(mode) for mode in residuals):
                sites.append(residuals)
        if not sites:
            optimum = max(0, *base)
            tied = [i for i, value in enumerate(base) if value == optimum]
            weights = tuple(
                Fraction(1, len(tied)) if i in tied and optimum else Fraction(0) for i in range(size)
            )
            tight = tuple(names[i] for i in tied)
        else:
            weights, active = _independent_masters(base, sites)
            tight = tuple(name for i, name in enumerate(names) if i in active)

    scale = lcm(*(value.denominator for value in weights))
    lam = tuple(int(value * scale) for value in weights)
    terms = tuple((i, value) for i, value in enumerate(lam) if value)
    mu = tuple(min(_sparse_dot(terms, mode) for mode in modes) for modes in prog.site_modes)
    objective = Fraction(_sparse_dot(terms, prog.global_work) + sum(mu), scale)
    cert = FarkasCertificate(scale, lam, mu, max(0, objective.numerator // objective.denominator))
    if not check_farkas_dual(prog, cert):
        raise ModelingError("dual_bound_farkas_certificate_invalid")
    return cert, DualSubgradientReport(names, weights, tight, objective, (perf_counter() - start) * MS_PER_SECOND)


_CriticalPath: TypeAlias = tuple[tuple[int, ...], int, int]


def _critical_path(dag: EventDagSpec) -> _CriticalPath | str:
    """Return either a full path witness or the exact invalidity reason."""
    quanta = dag.node_quantum_ns
    size = len(quanta)
    if not size or any(type(q) is not int or q < 0 for q in quanta):
        return "event DAG requires nonnegative node quanta"
    outgoing: list[list[tuple[int, DagEdge]]] = [[] for _ in quanta]
    indegree = [0] * size
    for index, edge in enumerate(dag.edges):
        if not _valid_edge(edge, size):
            return "invalid event DAG edge"
        outgoing[edge.src].append((index, edge))
        indegree[edge.dst] += 1
    ready = deque(i for i, degree in enumerate(indegree) if not degree)
    distance = list(quanta)
    parent: list[int | None] = [None] * size
    visited = 0
    while ready:
        src = ready.popleft()
        visited += 1
        for index, edge in outgoing[src]:
            dst = edge.dst
            candidate = distance[src] + edge.wire_ns + quanta[dst]
            if candidate > distance[dst]:
                distance[dst], parent[dst] = candidate, index
            indegree[dst] -= 1
            if not indegree[dst]:
                ready.append(dst)
    if visited != size:
        return "cyclic event DAG"
    sink = node = max(range(size), key=distance.__getitem__)
    reverse_path = []
    while (parent_index := parent[node]) is not None:
        reverse_path.append(parent_index)
        node = dag.edges[parent_index].src
    path = tuple(reversed(reverse_path))
    if eval_checked_path(dag, path, sink) != distance[sink]:
        raise ModelingError("dual_bound_critical_path_mismatch")
    return path, sink, distance[sink]


def solve_checked_critical_path(dag: EventDagSpec) -> _CriticalPath:
    result = _critical_path(dag)
    if isinstance(result, str):
        raise ValueError(result)
    return result


def check_bound_certificate(
    program: ResourceChoiceProgram, dag: EventDagSpec, certificate: DualBoundCertificate,
) -> bool:
    """INV-CERT-PUBLISHED-FIELD binds the published bound to both witnesses.

    A feasible path need not be longest. Validate the entire event graph first
    so a malformed, disconnected component cannot hide outside the witness.
    """
    if type(certificate.l_star_lean_ns) is not int or not check_farkas_dual(program, certificate.farkas):
        return False
    if isinstance(_critical_path(dag), str):
        return False
    path = eval_checked_path(dag, certificate.path_edges, certificate.sink_node_id)
    return path is not None and certificate.l_star_lean_ns == max(path, certificate.farkas.lower_bound_ns)
