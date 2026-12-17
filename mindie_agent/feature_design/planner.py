# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Monotone relaxation of a Cartesian block. Only necessary costs enter here."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import prod
from typing import NamedTuple

from .domain import NS, Choice, Mesh, Problem, Work, ceil
from .graph import Graph, Record
from .quantization import Recipe
from .topology import Topology

# Tensor categories shared with FeatureDesign.floorMass. Every atom is a
# sum of unpadded bytes on one copy, before dividing by the *widest* split.
_ROLES = {
    "linear": 1,
    "compress": 1,
    "restore": 1,
    "value": 1,
    "attention": 2,
    "output": 3,
    "shared": 4,
    "embedding": 5,
    "head": 5,
    "markov": 5,
    "expert": 6,
    "expand": 1,
}
BOUND_AXES = frozenset(
    (
        "weight_offload",
        "lookup",
        "kv",
        "local_tp",
        "output_tp",
        "shared_tp",
        "vocab_tp",
        "expert_bits",
        "kv_bits",
        "drafts",
        "quantization",
    )
)
REASONS = ("", "hbm_bytes", "hbm_read", "collective_rounds")


class Atom(NamedTuple):
    kind: int
    param: int
    size: int
    reads: int


class Limits(NamedTuple):
    local: int
    output: int
    shared: int
    vocab: int
    output_min: int
    skip_weights: int
    skip_kv: int
    skip_lookup: int
    shard_lookup: int
    drafts: int


class Minimum(NamedTuple):
    weights: int
    state: int
    reads: int
    rounds: int


@dataclass(frozen=True, slots=True)
class Basis:
    atoms: tuple[Atom, ...]
    # Mandatory reductions, with communication on the busiest die.
    reductions: tuple[int, int, int, int]
    batch: int
    steps: int

    def report(self) -> Record:
        return {
            "atoms": [list(a) for a in self.atoms],
            "reductions": list(self.reductions),
            "batch": self.batch,
            "steps": self.steps,
        }

    def floor(self, m: Mesh, lim: Limits) -> Minimum:
        weights = state = reads = 0
        shards = (1, m.tp, lim.local, lim.output, lim.shared, lim.vocab, m.etp)
        batch = ceil(self.batch, m.dp)
        for kind, param, n, traffic in self.atoms:
            if kind <= 6:
                slots = ceil(param, m.ep) if kind == 6 else 1
                if not lim.skip_weights:
                    weights += n * slots // shards[kind]
                reads += traffic // shards[kind]
            elif kind == 7:  # recurrent and convolution state
                state += batch * (n // m.tp)
            elif kind == 8 or kind == 9:  # KV (optionally host) or resident window/index
                if kind == 9 or not lim.skip_kv:
                    state += batch * (n // (m.dcp * min(param, m.head_shards)))
            elif kind == 10:  # lookup
                if not lim.skip_lookup:
                    state += n // (m.dp if lim.shard_lookup else 1)
            else:  # integer routing table
                state += n
        ffn, out, moe, kv = self.reductions
        rounds = 2 * (
            ffn * (m.tp - 1) + out * (lim.output_min - 1) + moe * (m.ep - 1) + kv * (m.dcp - 1)
        )
        return Minimum(weights, state, reads * self.steps, rounds * self.steps)


class Geometry(NamedTuple):
    rows: int
    cols: int
    copies: int
    bits: int
    mandatory: bool


Groups = dict[tuple[int, int], Counter[Geometry]]


def ingredients(
    graph: Graph, work: Work, axes: dict[str, tuple[int | str | bool, ...]], spec: Recipe
) -> tuple[Groups, tuple[int, int, int, int]]:
    """Drop workspace, padding, auxiliary planes, unconfirmed traffic and draft work.

    Geometry is grouped before division to preserve integer rounding. Neither
    relative MLA projection shapes nor a particular PP cut are assumed.
    """
    groups: Groups = defaultdict(Counter)

    def add(
        kind: int, param: int, rows: int, cols: int, copies: int, bits: int, read: bool = False
    ) -> None:
        groups[kind, param][Geometry(rows, cols, copies, bits, read)] += 1

    def minimum(key: str, base: int) -> int:
        return min((base, *(int(x) for x in axes.get(key, ()) if x)))

    ffn = out = moe = kv = 0
    for j, (layer, layout) in enumerate(zip(graph.layers, spec.target, strict=True)):
        ffn += any(x.role == "linear" for x in layer.matrices)
        out += layer.mla is not None or any(x.role == "output" for x in layer.matrices)
        moe += layer.routed > 0
        kv += any(e.kind in ("kv", "window") for e in layer.edges)
        for x in layer.matrices:
            kind = _ROLES.get(x.role, 0)
            bits = layout.binding(x).pack.bits
            if x.role == "expert":
                bits = minimum("expert_bits", bits)
            read = x.role not in ("embedding", "expand") and (kind != 6 or layer.routed > 0)
            if x.stream == "text" and not work.text_tokens:
                read = False
            add(kind, layer.experts if kind == 6 else 1, x.rows, x.cols, x.copies, bits, read)
        for e in layer.edges:
            if j != e.owner:
                continue
            if e.kind in ("state", "tail", "conv"):
                add(
                    7, 1, 1, e.width, 1, 32 if e.format == "fp32" else spec.fmt.activation_bytes * 8
                )
            elif e.kind in ("kv", "index", "window"):
                rows = e.live_rows(work.input_tokens)
                bits = layout.index.pack.bits if e.kind == "index" else layout.kv.pack.bits
                if e.kind != "index":
                    if layout.kv.tag == "default" and e.format in ("c1", "c2"):
                        bits = spec.fmt.c1.bits if e.format == "c1" else spec.fmt.c2.bits
                    bits = minimum("kv_bits", bits)
                heads = max(1, layer.kv_heads) if e.kind != "index" else 1
                add(8 if e.kind == "kv" else 9, heads, rows, e.width, 1, bits)
            elif e.kind == "lookup":
                add(10, 1, e.rows, e.width, 1, layout.lookup.bits)
            elif e.kind == "hash":
                add(11, 1, e.rows, e.width, 1, 32)
    return groups, (ffn, out, moe, kv)


def basis(q: Problem, spec: Recipe) -> Basis:
    groups, reductions = ingredients(q.graph, q.work, q.axes, spec)
    atoms = []
    for (kind, param), items in sorted(groups.items()):
        size = reads = 0
        for x, n in items.items():
            raw = n * (x.rows * x.cols * x.copies * x.bits // 8)
            size += raw
            if x.mandatory:
                reads += raw
        atoms.append(Atom(kind, param, size, reads))
    return Basis(tuple(atoms), reductions, q.work.batch * q.work.cfg_branches, q.work.steps)


def limits(q: Problem, m: Mesh, prefix: Choice) -> Limits:
    """Extrema over the unexpanded suffix, never the first row's values."""

    def options(key: str, base: int | bool | str) -> tuple[int | bool | str, ...]:
        return (prefix[key],) if key in prefix else q.axes.get(key, (base,))

    def widths(key: str, base: int = 0) -> tuple[int, ...]:
        return tuple(int(x) or m.tp for x in options(key, base))

    return Limits(
        max(widths("local_tp")),
        max(widths("output_tp")),
        max(widths("shared_tp", 1)),
        max(widths("vocab_tp")),
        min(widths("output_tp")),
        int(True in options("weight_offload", False)),
        int(any(x != "resident" for x in options("kv", "resident"))),
        int("host" in options("lookup", "hbm")),
        int("shard" in options("lookup", "hbm")),
        max(int(x) for x in options("drafts", 0)),
    )


def screen(q: Problem, m: Mesh, value: Basis, lim: Limits, decode: bool) -> tuple[int, ...]:
    cost = value.floor(m, lim)
    if decode:
        a = q.work.accepted_per_mille
        commits = 1000 * q.proposed + lim.drafts * (1000 if a is None else a)
        target = q.slo.decode_tps
        tokens = q.work.batch * commits
        deadline = q.slo.tpot_ns * commits // 1000
    else:
        target = q.slo.prefill_tps
        tokens = q.work.batch * q.work.input_tokens * 1000
        deadline = q.slo.ttft_ns
    if target:
        deadline = min(deadline, tokens * 10**6 // target)
    if cost.weights + cost.state > m.pp * q.hw.hbm_bytes:
        reason = 1
    elif cost.reads * NS > deadline * q.hw.hbm_bytes_per_s:
        reason = 2
    elif cost.rounds * (q.hw.collective_round_ns or 0) > deadline:
        reason = 3
    else:
        return ()
    return (int(decode), reason, *cost, deadline, *lim)


class Screen:
    """A block is a fixed prefix and a full mixed-radix suffix."""

    def __init__(self, q: Problem):
        self.q = q
        self.axes = tuple(q.axes)
        self.sizes = tuple(
            prod(len(q.axes[k]) for k in self.axes[n:]) for n in range(len(self.axes) + 1)
        )
        self.bases = {s.name: basis(q, s) for s in q.recipes} if q.prune else {}
        self.cache: dict[tuple[Mesh, str, Limits, bool], tuple[int, ...]] = {}

    def exclude(self, mesh: Topology, prefix: Choice, spec: Recipe) -> tuple[int, ...]:
        for decode, m in ((False, mesh.prefill), (True, mesh.decode)):
            if decode and self.q.work.output_tokens == 1:
                continue
            lim = limits(self.q, m, prefix)
            key = (m, spec.name, lim, decode)
            if key not in self.cache:
                self.cache[key] = screen(self.q, m, self.bases[spec.name], lim, decode)
            if self.cache[key]:
                return self.cache[key]
        return ()
