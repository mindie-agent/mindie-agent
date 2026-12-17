# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Per-rank work and storage, before assigning contiguous pipeline stages.

Only an arithmetic kernel may overlap its own MAC and HBM. Every transport
has its own vertex. Parallel vertices retain both branch precedence and
shared-port conservation. Identical vertices are interned across all rows.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from math import gcd
from typing import Literal, NamedTuple

from .coupling import NO_SITE, Site, SparseRead
from .domain import NS, Hardware, Mesh, Packing, PhaseName, Policy, Precision, Problem, Work, ceil
from .graph import Edge, Graph, Layer, Matrix, Record
from .hardware import MODES, WIDTH
from .hardware import Rates as Rates
from .quantization import LayerFormat, module_key, projections
from .tails import RankTail, RoutingLaw, rank_tail
from .topology import Span

Op = Literal[
    "serial",
    "parallel",
    "projection",
    "attention",
    "output",
    "ffn",
    "shared",
    "routed",
    "dispatch",
    "combine",
    "all_reduce",
    "reduce_scatter",
    "exchange",
    "context",
    "lookup",
    "ingress",
    "writeback",
    "pipeline",
    "handoff",
    "draft",
    "convert",
    "head",
    "selection",
    "expand",
    "value",
    "refill",
    "compress",
    "restore",
    "feature_extract",
    "markov",
    "ulysses",
    "ring",
]


class Load(NamedTuple):
    mac: int = 0
    hbm: int = 0
    fabric: int = 0
    ingress: int = 0
    rounds: int = 0
    fixed_ns: int = 0

    cube_ticks: int = 0
    dequant_bytes: int = 0
    mte1_bytes: int = 0
    mte2_bytes: int = 0
    mte3_bytes: int = 0
    fixpipe_bytes: int = 0
    effective_cube_ops: int = 0
    egress: int = 0
    mte1_input_bytes: int = 0
    mte2_vector_bytes: int = 0
    fixpipe_input_bytes: int = 0

    def floor(self, rates: Rates) -> int:
        mac, hbm, fabric, ingress, latency = rates[:5]
        scalar = max(
            ceil(self.mac * NS, mac),
            ceil(self.hbm * NS, hbm),
            (ceil(self.fabric * NS, fabric) if fabric else 0) + self.rounds * latency,
            ceil(self.ingress * NS, ingress) if ingress else 0,
        )
        if self.egress:
            scalar = max(scalar, ceil(self.egress * NS, rates[11]))
        if not self.cube_ticks:
            return scalar
        return max(
            scalar,
            *(ceil(a * NS, b) for a, b in zip(self[6:12], rates[5:11], strict=True)),
            *(ceil(a * NS, b) for a, b in zip(self[14:], rates[12:], strict=True)),
        )


class TermHeader(NamedTuple):
    mode: int
    cube_k: int
    ops_per_s: int
    bits: int


class Term(NamedTuple):
    """One row-sharded matrix. Reads count complete packed blocks."""

    rows: int
    cols: int
    copies: int
    bits: int
    group: int
    scale: int
    zero: int
    alignment: int
    calls: int
    reads: int
    block: int
    group_rows: int = 1
    c0: int = 1
    aux_bits: int = 0
    auxiliary: int = 0
    mode: int = 0
    effective_cube_ops: int = 0
    dequant_bytes: int = 0
    tail_calls: int = 0
    tail_reads: int = 0

    @property
    def mac(self) -> int:
        return self.rows * self.cols * self.copies * self.calls


@dataclass(frozen=True, slots=True)
class Job:
    op: Op
    children: tuple[int, ...]
    load: Load
    ns: int
    terms: tuple[int, ...] = ()
    extra: tuple[int, int] = (0, 0)
    site: Site = NO_SITE


@dataclass(frozen=True, slots=True)
class PrefixRange:
    """Integer per-mille interval. Chunk boundaries can move inside it."""

    low: int
    high: int
    upper: bool

    def select(self, values: Iterable[int]) -> int:
        return max(values) if self.upper else min(values)

    def starts(self, end: int) -> Iterable[int]:
        # Include the half-per-mille central scenario when the sum is odd.
        yield min(end - 1, end * (self.low + self.high) // 2000)
        for p in range(self.low, self.high + 1):
            yield min(end - 1, end * p // 1000)


class Ledger:
    """A topologically ordered DAG. Vertex zero is the empty serial path."""

    def __init__(
        self,
        hw: Hardware,
        routing_law: RoutingLaw | None = None,
        *,
        distinguish_collectives: bool = False,
        prefix_range: PrefixRange | None = None,
    ) -> None:
        self.prefix_range = prefix_range
        self.routing_law = routing_law
        self.distinguish_collectives = distinguish_collectives
        self._ragged: dict[Term, tuple[Term, Load]] = {}
        self.rates = hw.rates
        self.lanes = {
            x.code: TermHeader(x.code, x.cube_k, x.ops_per_s, WIDTH[x.code]) for x in hw.lanes
        }
        self.hw = hw
        self.cells: list[LayerBill] = []
        self._costs: dict[Term, tuple[Term, Load]] = {}
        self._joins: dict[tuple[bool, tuple[int, ...]], int] = {}
        self._kernels: dict[tuple[Op, Load, tuple[Term, ...], Site], int] = {}
        self.lines: dict[int, tuple[tuple[int, int], ...]] = {}
        self.geometry: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        self.profiles: dict[tuple[object, ...], LayerBill] = {}
        self.cores: dict[tuple[object, ...], _Core] = {}
        self.prepared: dict[tuple[object, ...], LayerBill] = {}
        self.layouts: dict[tuple[str, bool], tuple[tuple[int, int, tuple[Matrix, ...]], ...]] = {}
        self.roles: dict[tuple[str, int], frozenset[str]] = {}
        self.cache_hits = 0
        self.lines_pruned = 0
        self.jobs: list[Job] = []
        self.terms: list[Term] = []
        self._ids: dict[Job, int] = {}
        self._terms: dict[Term, int] = {}
        self._intern(Job("serial", (), Load(), 0))

    def _intern(self, job: Job) -> int:
        idx = self._ids.setdefault(job, len(self.jobs))
        if idx == len(self.jobs):
            self.jobs.append(job)
        return idx

    def issue(self, t: Term, ragged: bool = False) -> tuple[Term, Load]:
        """Balance calls over touched expert matrices (or chunk launches), before padding."""
        costs = self._ragged if ragged else self._costs
        if t in costs:
            return costs[t]
        if not self.lanes or not t.calls:
            result = t, Load(t.mac, t.block * t.reads)
        else:
            lane = self.lanes[t.mode]
            n = ceil(t.rows, 16) * 16
            k = ceil(t.cols, lane.cube_k) * lane.cube_k

            # Balance hits only within the full or short launches. Moving
            # tokens between two different chunks would change tile fill.
            def padded(calls: int, reads: int) -> int:
                launches = max(1, reads)
                if ragged:
                    # Each nonempty expert can waste at most fifteen M rows.
                    return 16 * ((calls + 15 * launches) // 16)
                q, r = divmod(calls, launches)
                return 16 * ((launches - r) * ceil(q, 16) + r * ceil(q + 1, 16))

            if not (0 <= t.tail_calls <= t.calls and 0 <= t.tail_reads <= t.reads):
                raise ValueError("invalid suffix of a matrix launch sequence")
            m = padded(t.calls - t.tail_calls, t.reads - t.tail_reads)
            if t.tail_reads:
                m += padded(t.tail_calls, t.tail_reads)
            ops = 2 * m * n * k * t.copies
            converted = (
                ceil(t.rows * t.cols * lane.bits, 8) * t.copies * t.reads
                if t.bits < lane.bits
                else 0
            )
            result = (
                t._replace(effective_cube_ops=ops, dequant_bytes=converted),
                Load(
                    t.mac,
                    t.reads * t.block,
                    cube_ticks=ops * (self.hw.tick_rate // lane.ops_per_s),
                    dequant_bytes=converted,
                    mte1_bytes=ceil(n * k * lane.bits, 8) * t.copies * t.reads,
                    mte2_bytes=converted or t.block * t.reads,
                    mte3_bytes=converted,
                    fixpipe_bytes=2 * t.calls * t.rows * t.copies,
                    effective_cube_ops=ops,
                    mte1_input_bytes=ceil(m * k * lane.bits, 8),
                    mte2_vector_bytes=t.block * t.reads if converted else 0,
                    fixpipe_input_bytes=4 * m * n * t.copies,
                ),
            )
        costs[t] = result
        return result

    def term(self, term: Term, ragged: bool = False) -> int:
        term = self.issue(term, ragged)[0]
        i = self._terms.setdefault(term, len(self.terms))
        if i == len(self.terms):
            self.terms.append(term)
        return i

    def leaf(self, op: Op, work: Load, terms: Sequence[Term] = (), *, site: Site = NO_SITE) -> int:
        if not self.distinguish_collectives:
            site = NO_SITE
        key = op, work, tuple(terms), site
        if key in self._kernels:
            return self._kernels[key]
        ids = []
        extra = (work.mac, work.hbm)
        if work.mac and self.lanes:
            work = work._replace(
                cube_ticks=2 * work.mac * (self.hw.tick_rate // self.lanes[0].ops_per_s),
                effective_cube_ops=2 * work.mac,
            )
        if terms:
            if any(work[2:6]):
                raise ValueError("matrix kernels cannot include a transport or fixed service")
            ragged = (
                op == "routed"
                and self.routing_law is not None
                and self.routing_law.tier == "conservative"
            )
            ids = [self.term(t, ragged) for t in terms]
            loads = [self.issue(t, ragged)[1] for t in terms]
            work = Load(*(sum(xs) for xs in zip(work, *loads, strict=True)))
        if not any(work):
            return 0
        result = self._intern(
            Job(op, (), work, max(work.floor(self.rates), work.fixed_ns), tuple(ids), extra, site)
        )
        self._kernels[key] = result
        return result

    def join(self, *ids: int, parallel: bool = False) -> int:
        ids = tuple(i for i in ids if i)
        if len(ids) <= 1:
            return ids[0] if ids else 0
        key = parallel, ids
        if key in self._joins:
            return self._joins[key]
        jobs = [self.jobs[i] for i in ids]
        load = Load(*(sum(xs) for xs in zip(*(j.load for j in jobs), strict=True)))
        if parallel:
            time = max(load.floor(self.rates), max(j.ns for j in jobs))
            job = self._intern(Job("parallel", ids, load, time))
        else:
            job = self._intern(Job("serial", ids, load, sum(j.ns for j in jobs)))
        self._joins[key] = job
        return job

    def round_lines(self, root: int) -> tuple[tuple[int, int], ...]:
        """Exact max of affine functions of round latency, on the nonnegative half-line.

        At a parallel join the total port inequality has the largest slope.
        Serial paths combine by addition. A line below another in both
        intercept and slope cannot be critical at any nonnegative latency.
        """
        if root in self.lines:
            return self.lines[root]
        j = self.jobs[root]
        load = j.load
        rates = (*self.rates[:4], 0, *self.rates[5:])

        def keep(points: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
            # Upper convex envelope for x >= 0. Consecutive crossing
            # abscissas must strictly decrease in descending slope order.
            envelope: list[tuple[int, int]] = []
            ordered = sorted(points, reverse=True)
            for s, b in ordered:
                if envelope and (s == envelope[-1][0] or b <= envelope[-1][1]):
                    continue
                while len(envelope) >= 2:
                    u, v = envelope[-2]
                    p, q = envelope[-1]
                    if (q - v) * (p - s) > (b - q) * (u - p):
                        break
                    envelope.pop()
                envelope.append((s, b))
            self.lines_pruned += len(ordered) - len(envelope)
            return tuple(envelope)

        lines: tuple[tuple[int, int], ...]
        if not load.rounds:
            lines = ((0, j.ns),)
        elif j.op == "serial":
            base = slope = 0
            lines = ((0, 0),)
            for child, count in Counter(j.children).items():
                terms = self.round_lines(child)
                if len(terms) == 1:
                    slope += terms[0][0] * count
                    base += terms[0][1] * count
                else:
                    lines = keep((a + c * count, b + d * count) for a, b in lines for c, d in terms)
            lines = tuple((a + slope, b + base) for a, b in lines)
        else:
            transfer = ceil(load.fabric * NS, rates[2]) if rates[2] else 0
            flat = max(load.floor(rates), load.fixed_ns)
            lines = keep(
                [
                    (load.rounds, transfer),
                    (0, flat),
                    *(term for child in j.children for term in self.round_lines(child)),
                ]
            )
        self.lines[root] = lines
        return lines

    def at(self, root: int, rates: Rates, memo: dict[int, int]) -> int:
        """Re-evaluate the same schedule after changing a single service limit."""
        if root in memo:
            return memo[root]
        j = self.jobs[root]
        if j.children:
            spans = [self.at(i, rates, memo) for i in j.children]
            t = max(max(spans), j.load.floor(rates)) if j.op == "parallel" else sum(spans)
        else:
            t = max(j.load.floor(rates), j.load.fixed_ns)
        memo[root] = t
        return t

    def report(self) -> Record:
        return {
            "rates": list(self.rates),
            "lanes": [list(v) for v in self.lanes.values()],
            "term_columns": list(Term._fields),
            "work_columns": list(Load._fields),
            "terms": [list(t) for t in self.terms],
            "jobs": [
                {
                    "op": j.op,
                    "children": list(j.children),
                    "work": list(j.load),
                    "ns": j.ns,
                    **({"terms": list(j.terms), "extra": list(j.extra)} if j.terms else {}),
                }
                for j in self.jobs
            ],
        }


def ring(width: int, payload: int, calls: int = 1) -> Load:
    """Padded reduce-scatter then all-gather, per sender within one group."""
    if not payload or width == 1:
        return Load()
    return Load(fabric=2 * (width - 1) * ceil(payload, width), rounds=2 * (width - 1) * calls)


def _prefix(n: int, stride: int, cap: int = 0) -> int:
    stop = min(n, stride * cap) if cap else n
    groups, rem = divmod(stop, stride)
    return stride * groups * (groups - 1) // 2 + groups * (rem + 1) + (n - stop) * cap


def visits(n: int, e: Edge) -> int:
    """Causal sum. A KPool tail is outside the budget of complete groups."""
    if e.retention:
        if e.kind == "index":
            return _prefix(max(0, n - e.lag), e.stride) - _prefix(max(0, n - e.retention), e.stride)
        # Intersect the shortlist with the sliding window. A causal
        # partial block can lie inside (local) or outside (lag) top-k.
        if not (e.lag or e.local):
            return _prefix(n, 1, min(e.retention, e.limit or e.retention))
        block = e.pool if e.lag else e.block
        base = e.limit if e.lag else e.limit - block
        if e.retention <= base:
            return _prefix(n, 1, e.retention)
        runs, tail = divmod(max(0, n - base), block)
        excess = max(0, block + base - e.retention)
        last = max(0, tail + base - e.retention)
        return (
            visits(n, replace(e, retention=0))
            - (runs * excess * (excess + 1) + last * (last + 1)) // 2
        )
    if e.lag:
        if n <= 1:
            return n if e.kind == "kv" else 0
        return visits(n - 1, replace(e, lag=0)) + (n if e.kind == "kv" else 0)
    if e.block > 1 and (e.kind == "index" or e.local):
        # At most one shortlisted block is incomplete. Include its actual
        # remainder in place of a full block if the shortlist is saturated.
        gap = max(0, n - e.limit * e.stride)
        q, r = divmod(gap, e.block * e.stride)
        total = e.stride * e.block * (e.block - 1) // 2
        end, rem = divmod(r + 1, e.stride)
        short = max(0, end - 1) * (2 * e.block - end) // 2 * e.stride
        if end:
            short += rem * (e.block - end)
        return _prefix(n, e.stride, e.limit) - q * total - short
    if e.pool == 1:
        return _prefix(n, e.stride, e.limit)
    groups = _prefix(n, e.stride * e.pool, e.limit // e.pool)
    tail = _prefix(n, e.stride) - e.pool * _prefix(n, e.stride * e.pool) if e.tail else 0
    return e.pool * groups + tail


@lru_cache(maxsize=4096)
def _size(fmt: Precision, policy: Policy, e: Edge) -> int:
    if e.kind in {"selection", "candidates"} or e.format == "fp32":
        return e.width * 4
    if e.format == "activation" or e.kind in {"state", "conv", "tail"}:
        return e.width * fmt.activation_bytes
    if e.kind == "lookup":
        packing = fmt.lookup
    elif e.kind == "index":
        packing = fmt.index
    else:
        packing = fmt.c1 if e.format == "c1" else fmt.c2 if e.format == "c2" else fmt.kv
        if policy.kv_bits:
            packing = replace(packing, bits=policy.kv_bits)
    return packing.storage(1, e.width)


@dataclass(frozen=True, slots=True)
class Wave:
    phase: PhaseName
    work: Work
    mesh: Mesh
    policy: Policy
    fmt: Precision
    batch: int
    formats: tuple[LayerFormat, ...] = ()
    prefix_range: PrefixRange | None = None

    @property
    def end(self) -> int:
        return self.work.input_tokens if self.phase == "prefill" else self.work.last

    @property
    def start(self) -> int:
        if self.phase == "decode":
            return self.end - self.policy.drafts - 1
        return self.work.reusable_prefix if self.policy.reuse else 0

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def chunk(self) -> int:
        return (
            min(self.length, self.policy.chunk)
            if self.policy.chunk and self.phase == "prefill"
            else self.length
        )

    @property
    def chunks(self) -> int:
        return ceil(self.length, self.chunk)

    @property
    def local_batch(self) -> int:
        return ceil(self.batch, self.mesh.dp)

    def tokens(self, shards: int, length: int = 0) -> int:
        length = length or self.length
        if shards == self.mesh.tp:
            # PCP stripes prompt positions, not successive decode tokens.
            # A one-position decode has no fractional token on an idle rank.
            return self.local_batch * ceil(length, self.mesh.pcp)
        return ceil(self.batch * length, self.mesh.width // shards)

    def row(self, e: Edge) -> int:
        if self.formats:
            fmt = self.formats[e.owner]
            if e.kind == "lookup":
                return fmt.lookup.storage(1, e.width)
            if e.kind == "index":
                return fmt.index.row(e.width)
            if e.kind in ("window", "kv") and not self.policy.kv_bits and fmt.kv.tag != "default":
                return fmt.kv.row(e.width)
        return _size(self.fmt, self.policy, e)

    def metadata(self, e: Edge) -> int:
        if not self.formats:
            return 0
        fmt = self.formats[e.owner]
        if e.kind == "index":
            return fmt.index.metadata(e.width)
        if e.kind in ("window", "kv") and not self.policy.kv_bits:
            return fmt.kv.metadata(e.width)
        return 0

    @property
    def query_groups(self) -> int:
        """DCP first uses TP ranks. Further stripes consume PCP ranks."""
        m = self.mesh
        return m.pcp * gcd(m.tp, m.dcp) // m.dcp

    def stripes(self, layer: Layer, e: Edge) -> int:
        m = self.mesh
        heads = m.head_shards
        group = min(layer.kv_heads, heads) if e.kind in ("kv", "window") and layer.kv_heads else 1
        return m.dcp * group

    def state_at(self, layer: Layer, e: Edge, length: int) -> int:
        """Owned state at a position. Handoff does not depend on projection layout."""
        if e.kind in {"state", "conv", "tail"}:
            return self.local_batch * ceil(self.row(e), self.mesh.tp)
        if e.kind not in {"kv", "window", "index"}:
            return 0
        rows = e.live_rows(length)
        return self.local_batch * ceil(rows, self.stripes(layer, e)) * self.row(e)

    @property
    def absorb(self) -> bool:
        return self.policy.mla == "absorb" or (
            self.policy.mla == "decode" and self.phase == "decode"
        )

    def union(self, e: Edge, *, dense: bool = False) -> int:
        """Unique rows brought into a verification wave or a prefill chunk."""
        if self.phase == "decode":
            full = self.end // e.stride
            if e.retention:
                full -= max(0, self.start + 1 - e.retention) // e.stride
            if e.kind == "window":
                return min(full, e.limit + full - (self.start + 1) // e.stride)
            if not e.limit or dense:
                return full
            # An incomplete pool or shortlist can expose more rows just
            # before a boundary than at the final position of the wave.
            high = visits(self.end, e) - visits(self.end - 1, e)
            k = max(e.block, e.pool) * e.stride
            split = (self.end - e.lag) // k * k + e.lag
            if e.pool > 1 and split > self.start + 1:
                high = max(high, visits(split - 1, e) - visits(split - 2, e))
            if e.block > 1 and split > self.start:
                high = max(high, visits(split, e) - visits(split - 1, e))
            total = visits(self.end, e) - visits(self.start, e)
            return min(full, high + ceil((total - high) * self.work.sparse_union_per_mille, 1000))
        # A fresh full prefix expansion per chunk. Chunk ends are absolute
        # positions even when the caller supplied a cache hit.
        if self.prefix_range and self.policy.reuse:
            return _union_limit(
                self.prefix_range, self.end, self.policy.chunk, e.stride, e.retention
            )
        return _history_rows(self.start, self.end, self.chunk, e.stride, e.retention)

    def wire(self, graph: Graph, span: Span) -> int:
        e = next(
            e
            for e in graph.layers[span.owner].edges
            if e.kind == span.kind and e.owner == span.owner
        )
        if e.kind in {"kv", "window", "index"}:
            # Send the unique history once; consumers with different selectors
            # may require different subsets of the same physical tensor.
            rows = self.end // e.stride
            if e.kind == "window":
                rows = min(rows, e.limit + self.length - 1)
            if e.retention:
                rows -= max(0, self.start + 1 - e.retention) // e.stride
            return (
                self.local_batch
                * ceil(rows, self.stripes(graph.layers[span.owner], e))
                * self.row(e)
            )
        return self.tokens(self.mesh.tp) * self.row(e)


@lru_cache(maxsize=2048)
def _end_rows(start: int, end: int, block: int, stride: int) -> int:
    """Sum completed rows at block ends with a partial final block."""
    count = (end - start - 1) // block
    if block % stride == 0:
        return (
            count * (start // stride) + (block // stride) * count * (count + 1) // 2 + end // stride
        )
    return sum(i // stride for i in range(start + block, end, block)) + end // stride


class Access(NamedTuple):
    resident: int = 0
    host: int = 0
    staging: int = 0
    state: int = 0
    mac: int = 0
    hbm: int = 0
    upload: int = 0
    spill: int = 0
    fabric: int = 0
    expand: int = 0
    read_rows: int = 0
    write_rows: int = 0


def _history_rows(start: int, end: int, chunk: int, stride: int, retention: int) -> int:
    total = _end_rows(start, end, chunk, stride)
    if retention:
        first = start + 1 - retention
        last = first + ((end - start - 1) // chunk) * chunk
        if last > 0:
            begin = first + max(0, ceil(1 - first, chunk)) * chunk
            total -= _end_rows(begin - chunk, last, chunk, stride)
    return total


@lru_cache(maxsize=1024)
def _union_limit(span: PrefixRange, end: int, block: int, stride: int, retention: int) -> int:
    return span.select(
        _history_rows(start, end, block or end, stride, retention) for start in span.starts(end)
    )


def _scores(n: int, e: Edge, top: int) -> int:
    """Count only queries whose available key set exceeds the shortlist."""
    if not top:
        return visits(n, e)
    first = min(n, e.retention) if e.retention else n
    skip = min(first, (top + 1) * e.stride - 1 + e.lag)
    seen = visits(first, e)
    total = seen - visits(skip, e)
    if n > first:
        # After eviction the visible index count alternates between two
        # adjacent integers. At equality only the larger value is scored.
        low = (e.retention - e.lag) // e.stride
        extra = visits(n, e) - seen
        if low > top:
            total += extra
        elif low == top:
            total += (top + 1) * (extra - low * (n - first))
    return total


@lru_cache(maxsize=8192)
def _stripe_limits(
    span: PrefixRange, end: int, edge: Edge, top: int, tile: int, stripes: int, mac: int
) -> tuple[int, int]:
    """A shorter suffix can lose parallel stripes or end on a partial query tile."""
    total = _scores(end, edge, top)
    costs = [(total - _scores(start, edge, top), end - start) for start in span.starts(end)]
    return (
        span.select(ceil(n * mac, min(stripes, length)) for n, length in costs),
        span.select(ceil(n, min(tile, length)) for n, length in costs),
    )


def access(w: Wave, layer: Layer, index: int, e: Edge) -> Access:
    m, p, row = w.mesh, w.policy, w.row(e)
    local, batch = w.tokens(m.tp), w.local_batch
    owner = e.owner == index
    if e.kind == "hash":
        return Access(e.rows * row if owner else 0, hbm=local * row)
    if e.kind == "full":
        # One joint, bidirectional attention, irrespective of stream count.
        pieces = m.tp * m.pcp
        pairs = batch * ceil(w.length * w.length * e.mac, pieces)
        tile = batch * ceil(w.length * row, pieces)
        return Access(staging=tile, mac=pairs, hbm=2 * tile)
    if e.kind == "lookup":
        reads = local * e.limit * row
        if p.lookup == "host":
            return Access(
                host=e.rows * row if owner else 0,
                staging=w.tokens(m.tp, w.chunk) * e.limit * row,
                hbm=reads,
                upload=reads,
            )
        shards = (p.lookup_tp if p.lookup_tp > 1 else m.dp) if p.lookup == "shard" else 1
        wire = ceil(local * e.limit * (row + 4) * (shards - 1), shards)
        return Access(ceil(e.rows, shards) * row if owner else 0, hbm=reads, fabric=wire)
    if e.kind in {"selection", "candidates"}:
        return Access(staging=w.tokens(m.tp, w.chunk) * row, hbm=local * row)
    if e.kind in {"state", "conv", "tail"}:
        size = batch * ceil(row, m.tp)
        return Access(
            size if owner else 0,
            state=size if owner else 0,
            mac=ceil(local * e.mac, m.tp),
            hbm=2 * size * w.chunks,
        )

    length = w.end // e.stride
    live = e.live_rows(w.end)
    share = w.stripes(layer, e)
    per_request = visits(w.end, e) - visits(w.start, e)
    top = 0
    if e.kind == "index":
        # A completed key set that fits in the selection budget needs no scoring.
        top = next((x.limit // x.pool for x in layer.edges if x.kind == "kv"), 0)
        per_request = _scores(w.end, e, top) - _scores(w.start, e, top)
    mac = e.mac
    expand = activation = expanded_bytes = 0
    if e.kind == "kv" and layer.mla:
        a = layer.mla
        mac = a.pair_mac(w.absorb)
        query_width = a.rank if w.absorb else a.nope
        value_width = a.rank if w.absorb else a.value
        # Query and attended value each cross a kernel boundary. A nonlinear
        # gate requires a separate value up-map after latent attention.
        live_width = query_width + a.rope + value_width
        if w.absorb and a.gated:
            live_width += a.value
        activation = 2 * ceil(local * a.heads * live_width * w.fmt.activation_bytes, m.tp)
        if not w.absorb:
            expand = batch * ceil(w.union(e), m.dcp)
            expanded_bytes = ceil(
                a.heads * (a.nope + a.value) * w.fmt.activation_bytes, m.head_shards
            )
    # Independent query stripes can divide a long prompt. They cannot
    # divide a single decode query without an explicit DCP reduction.
    parallel = (m.tp * m.pcp // w.query_groups) * min(w.query_groups, w.length)
    pairs = ceil(batch * per_request * mac, parallel)
    if w.phase == "decode":
        reads = w.union(e) if per_request else 0
    else:
        # Query tiles reuse an entire key tile. At least one complete scan of
        # each visible chunk is required for a dense expansion.
        reads = ceil(per_request, min(w.work.query_tile, w.chunk))
        if w.prefix_range and p.reuse:
            block = min(w.work.query_tile, p.chunk or w.end)
            unsharded, reads = _stripe_limits(
                w.prefix_range, w.end, e, top, block, w.query_groups, batch * mac
            )
            pairs = ceil(unsharded, m.tp * m.pcp // w.query_groups)
        if not e.limit and (per_request or reads):
            reads = max(reads, w.union(e))
    if expand:
        activation += (expand + batch * ceil(reads, m.dcp)) * expanded_bytes
        reads = w.union(e)
    read_bytes = batch * ceil(reads, share) * row
    delta = length - w.start // e.stride
    write_bytes = batch * ceil(delta, share) * row if owner else 0
    persistent = batch * ceil(live, share) * row if owner else 0
    upload = spill = host = staging = 0
    if e.kind == "kv" and (p.kv == "offload" or (p.kv == "hisparse" and e.limit)):
        host = w.batch * live * row if owner else 0
        persistent = 0
        # Distinct selector outputs on the same KV producer can have
        # disjoint hits. A full restore needs just one owner transfer.
        selects = any(x.kind == "selection" and x.owner == index for x in layer.edges)
        if owner or (p.kv == "hisparse" and selects):
            # Refill and writeback are ordered. SKUs have directional DMA rates.
            fetch = (
                w.union(e, dense=p.kv == "offload")
                if w.phase == "decode" or p.kv == "offload"
                else reads
            )
            upload = batch * ceil(fetch, share) * row
            spill = write_bytes if owner else 0
        if p.kv == "hisparse":
            page = w.union(e) if w.phase == "decode" else min(live, e.limit + e.pool - 1)
        else:
            page = min(live, w.work.query_tile)
        staging = batch * ceil(page, share) * row
    state = batch * ceil(live, share) * row if owner else 0
    if expand:
        # K/V may stream through a tile in prefill. Decode materializes the
        # selected union once for every parallel verification position.
        tile = min(live, w.chunk) if w.phase == "prefill" else w.union(e)
        staging += batch * ceil(tile, m.dcp) * expanded_bytes
    return Access(
        persistent,
        host,
        staging,
        state,
        pairs,
        read_bytes + activation + write_bytes,
        upload,
        spill,
        expand=expand,
        read_rows=read_bytes // row,
        write_rows=write_bytes // row,
    )


class Routing(NamedTuple):
    slots: int
    peak: int
    active: int
    packet: int
    tokens: int
    hot: int
    source: int
    tail_peak: int = 0
    tail_active: int = 0


def routing(w: Wave, layer: Layer, hidden: int) -> Routing:
    if not layer.experts:
        return Routing(0, 0, 0, 0, 0, 0, 0)
    m, p = w.mesh, w.policy
    banks = m.width // (m.ep * m.etp)
    tokens = ceil(w.batch * w.length, banks)
    jobs = tokens * layer.routed
    hot = (
        ceil(tokens * w.work.hot_per_mille, 1000)
        if not w.work.hot_jobs
        else ceil(tokens * w.work.hot_jobs, w.work.batch)
    )
    hot = min(hot, jobs)
    copies = p.hot_copies
    hot_peak = ceil(hot, copies)
    average = ceil(jobs, m.ep)
    peak = max(average, hot_peak) if p.eplb else hot_peak + ceil(jobs - hot, m.ep)
    slots = ceil(layer.experts + copies - 1, m.ep)

    # Each touched slot is read once per chunk, including a partial last chunk.
    def touched(length: int) -> tuple[int, int]:
        n = ceil(w.batch * length, banks)
        h = ceil(n * hot, tokens)
        busiest = (
            max(ceil(n * layer.routed, m.ep), ceil(h, copies))
            if p.eplb
            else ceil(h, copies) + ceil(n * layer.routed - h, m.ep)
        )
        return busiest, min(slots, max(0, busiest - max(ceil(h, copies) - 1, 0)))

    count, tail = divmod(w.length, w.chunk)
    last_hits, last_slots = touched(tail) if tail else (0, 0)
    active = count * touched(w.chunk)[1] + last_slots
    # Balanced source/destination incidence, one vector per remote job.
    # Each die sends its contribution to dispatch and again to combine.
    source = ceil(tokens, m.ep) * layer.routed
    packet = (
        ceil(max(peak, source) * (m.ep - 1), m.ep)
        * (layer.routed_width or hidden)
        * w.fmt.activation_bytes
    )
    return Routing(slots, peak, active, packet, tokens, hot, source, last_hits, last_slots)


def _random_routing(
    w: Wave, layer: Layer, hidden: int, law: RoutingLaw
) -> tuple[Routing, tuple[tuple[int, RankTail], ...]]:
    """Price full and short launches separately, with a union over all EP banks."""
    m, p = w.mesh, w.policy
    banks = m.width // (m.ep * m.etp)
    slots = ceil(layer.experts + p.hot_copies - 1, m.ep)
    full, tail = divmod(w.length, w.chunk)
    peaks = reads = packets = sources = tokens = 0
    tail_hits = tail_reads = 0
    witnesses = []
    for count, length in ((full, w.chunk), (int(bool(tail)), tail)):
        if not count:
            continue
        n = ceil(w.batch * length, banks)
        proof = rank_tail(n * layer.routed, m.ep, p.hot_copies, p.eplb, law, banks, w.chunks)
        witnesses.append((count, proof))
        peak = proof.peak(law.tier)
        active = 1 if law.tier == "optimistic" else min(peak, slots)
        source = ceil(n, m.ep) * layer.routed
        traffic = max(peak, source)
        if law.tier == "optimistic" or m.ep == 1:
            traffic = 0
        elif law.tier == "median":
            traffic = ceil(traffic * (m.ep - 1), m.ep)
        tokens += count * n
        sources += count * source
        packets += count * traffic
        peaks += count * peak
        reads += count * active
        if length == tail:
            tail_hits, tail_reads = peak, active
    packet = packets * (layer.routed_width or hidden) * w.fmt.activation_bytes
    return Routing(slots, peaks, reads, packet, tokens, 0, sources, tail_hits, tail_reads), tuple(
        witnesses
    )


@dataclass(frozen=True, slots=True)
class LayerBill:
    weights: int
    cache: int
    host_weights: int
    host_cache: int
    scratch: int
    state: int
    job: int
    routes: tuple[tuple[Routing, tuple[int, ...]], ...]
    storage: tuple[tuple[int, int], ...]
    host_copies: int
    prompt_state: int
    draft: int = 0
    # Tensor provenance is separate from a term's shape so identical bills
    # can be interned without losing the binding to a physical layer.
    bindings: tuple[str, ...] = ()
    cache_terms: tuple[tuple[int, ...], ...] = ()
    draft_layers: tuple[LayerBill, ...] = ()
    draft_job: int = 0
    draft_repeats: int = 0
    feature_job: int = 0
    feedback_job: int = 0
    draft_order: tuple[int, ...] = ()
    main_job: int = 0
    nonbank: tuple[int, int, int, int] = (0, 0, 0, 0)
    iterations: int = 1
    # Extra activation, table and selection bytes, separate from typed rows.
    other_traffic: tuple[int, int] = (0, 0)
    tables: tuple[tuple[int, ...], ...] = ()
    rank_tails: tuple[tuple[int, RankTail], ...] = ()

    @property
    def resident(self) -> int:
        return self.weights + self.cache


@lru_cache(maxsize=32768)
def _term(x: Matrix, fmt: Packing, shards: int, calls: int, reads: int) -> Term:
    groups = x.groups // gcd(shards, x.groups)
    rows = x.rows // (shards * groups)
    copies = x.copies * groups
    return Term(
        rows,
        x.cols,
        copies,
        fmt.bits,
        fmt.group_size,
        fmt.scale_bits,
        fmt.zero_bits,
        fmt.alignment_bytes,
        calls,
        reads,
        fmt.storage(rows, x.cols, copies),
        fmt.group_rows,
        fmt.c0,
        fmt.auxiliary_row_bits,
        fmt.auxiliary_bytes,
        MODES.index(fmt.mode),
    )


def matrices(layer: Layer, hidden: int, absorb: bool) -> tuple[Matrix, ...]:
    return projections(layer, hidden, absorb)


def layout_error(dag: Ledger, g: Graph, m: Mesh, p: Policy, phase: PhaseName) -> str:
    if g.iteration:
        if phase != "prefill" or p.chunk or p.reuse or p.drafts or p.kv != "resident":
            return "bidirectional iteration has no causal chunks, KV cache or decode"
        if m.pcp % m.dcp:
            return "DiT context split requires DCP to divide PCP"
        degree = m.dcp if p.context == "ulysses" else 1
        if any(x.heads % (m.tp * degree) for x in g.layers):
            return "DiT head partition requires whole TP and Ulysses heads"
    elif p.context != "ring":
        return "Ulysses requires a bidirectional graph"
    absorb = p.mla == "absorb" or (p.mla == "decode" and phase == "decode")
    key = (g.prediction, absorb)
    if key not in dag.layouts:
        # Row divisibility and expert placement depend on a tiny part of
        # the graph. Preserve first-occurrence order for error reporting.
        distinct: dict[tuple[int, tuple[Matrix, ...]], int] = {}
        for i, layer in enumerate(g.layers):
            distinct.setdefault((layer.experts, matrices(layer, g.hidden, absorb)), i)
        dag.layouts[key] = tuple((i, n, xs) for (n, xs), i in distinct.items())
    for i, experts, xs in dag.layouts[key]:
        if experts and (p.hot_copies > m.ep or m.ep > experts + p.hot_copies - 1):
            return f"layer {i}: EP exceeds slots or cannot place distinct copies"
        for x in xs:
            s = p.shards(m, x)
            if m.width % s or x.rows % (s * (x.groups // gcd(s, x.groups))):
                return f"layer {i}: {x.role} has {x.rows} rows on {m.width} dies, cannot split {s} ways"
    if p.lookup == "shard" and (m.dp % p.lookup_tp or m.dp == 1):
        return "lookup sharding needs a nontrivial subgroup of DP"
    return ""


def _experts(
    dag: Ledger, w: Wave, layer: Layer, route: Routing, terms: dict[Op, list[Term]], hidden: int
) -> int:
    p, m, act = w.policy, w.mesh, w.fmt.activation_bytes
    expert, shared = terms["routed"], terms["shared"]
    rounds = (m.ep - 1) * w.chunks if route.packet else 0
    stage = 0 if p.mega_moe else 2 * route.peak * (layer.routed_width or hidden) * act

    def tile(i: int, count: int) -> tuple[int, int, int]:
        def split(n: int) -> int:
            return (n + count - i - 1) // count

        def tile_term(t: Term) -> Term:
            if count == 1:
                return t
            if not t.tail_reads:
                return t._replace(calls=split(t.calls), reads=split(t.reads))

            # Never issue a partial expert matrix twice for an odd-sized
            # tail. Each slot, with all its assigned tokens, goes to one tile.
            def hits(work: int, slots: int) -> int:
                q, r = divmod(work, slots)
                return q * split(slots) + split(r)

            end = hits(t.tail_calls, t.tail_reads)
            body = hits(t.calls - t.tail_calls, t.reads - t.tail_reads)
            return t._replace(
                calls=body + end,
                reads=split(t.reads - t.tail_reads) + split(t.tail_reads),
                tail_calls=end,
                tail_reads=split(t.tail_reads),
            )

        a2a = Load(fabric=split(route.packet), rounds=rounds)
        exchange = Site(ranks=m.ep, calls=w.chunks)
        dispatch = dag.leaf("dispatch", a2a, site=exchange)
        groups = split(route.slots)
        tokens = split(route.peak)
        ragged = bool(
            groups
            and (tokens % (groups * w.chunks) or route.hot or route.active < route.slots * w.chunks)
        )
        compute = dag.leaf(
            "routed",
            Load(hbm=split(stage)),
            [tile_term(t) for t in expert],
            site=Site(groups=groups, tokens=tokens, calls=w.chunks) if ragged else Site(),
        )
        reduction = dag.leaf(
            "all_reduce",
            ring(m.etp, split(route.peak) * (layer.routed_width or hidden) * act, w.chunks),
            site=Site(ranks=m.etp, calls=w.chunks),
        )
        return dispatch, dag.join(compute, reduction), dag.leaf("combine", a2a, site=exchange)

    if p.comm_overlap and route.packet and route.peak > 1 and route.active > 1:
        d1, r1, c1 = tile(0, 2)
        d2, r2, c2 = tile(1, 2)
        routed = dag.join(d1, dag.join(r1, d2, parallel=True), dag.join(c1, r2, parallel=True), c2)
    else:
        routed = dag.join(*tile(0, 1))
    if terms["compress"] or terms["restore"]:

        def projection(op: Op, width: int) -> int:
            if not terms[op]:
                return 0
            return dag.join(
                dag.leaf(op, Load(), terms[op]),
                dag.leaf(
                    "all_reduce",
                    ring(m.tp, w.tokens(m.tp) * width * act, w.chunks),
                    site=Site(ranks=m.tp, calls=w.chunks),
                ),
            )

        routed = dag.join(
            projection("compress", layer.routed_width), routed, projection("restore", hidden)
        )
    side = dag.leaf("shared", Load(), shared)
    if side:
        width = p.shared_tp
        transport = ring(width, w.tokens(width) * hidden * act, w.chunks)
        group = Site(ranks=width, calls=w.chunks)
        if width != m.tp:
            # All-gather independent requests and reduce-scatter the results.
            each = Load(fabric=transport.fabric // 2, rounds=transport.rounds // 2)
            reduce: Op = "reduce_scatter" if dag.distinguish_collectives else "all_reduce"
            side = dag.join(
                dag.leaf("exchange", each, site=group), side, dag.leaf(reduce, each, site=group)
            )
        else:
            side = dag.join(side, dag.leaf("all_reduce", transport, site=group))
    return dag.join(routed, side, parallel=p.overlap)


def _context(w: Wave, layer: Layer, i: int) -> Load:
    """All-gather new history between query stripes. Recurrent stripes
    also pass a state boundary per prompt chunk. DCP owns its history
    stripe and pays its own partial-result reduction after attention.
    """
    groups = w.query_groups
    if w.mesh.pcp == 1:
        return Load()
    history = state = 0
    for e in layer.edges:
        if e.owner != i:
            continue
        if e.kind in {"kv", "index", "window"}:
            delta = w.end // e.stride - w.start // e.stride
            history += w.local_batch * ceil(delta, w.stripes(layer, e)) * w.row(e)
        elif w.phase == "prefill" and e.kind in {"state", "conv", "tail"}:
            state += w.state_at(layer, e, w.end)
    hops = min(w.mesh.pcp, w.chunk) - 1
    return Load(
        fabric=(groups - 1) * ceil(history, groups) + state * hops * w.chunks,
        rounds=((groups - 1 if history else 0) + (hops if state else 0)) * w.chunks,
    )


def _context_parallel(w: Wave, h: int) -> tuple[Load, Load]:
    """Scatter Q/K/V by head, circulate K/V shards, restore the context."""
    u = w.mesh.dcp if w.policy.context == "ulysses" else 1
    r = w.mesh.pcp // u
    local = w.local_batch * ceil(w.length, w.mesh.pcp) * ceil(h, w.mesh.tp) * w.fmt.activation_bytes
    send = ceil(local * (u - 1), u)
    return Load(fabric=2 * (r - 1) * local, rounds=r - 1), Load(fabric=send, rounds=u - 1)


def _bank(w: Wave, layer: Layer, i: int, e: Edge, a: Access) -> tuple[int, ...]:
    """One row format, independent resident, reused, read and written row counts."""
    bank = w.formats[e.owner].index if e.kind == "index" else w.formats[e.owner].kv
    pack = bank.pack
    if bank.tag == "default" and e.format in ("c1", "c2"):
        pack = w.fmt.c1 if e.format == "c1" else w.fmt.c2
    if w.policy.kv_bits and e.kind != "index":
        pack = replace(pack, bits=w.policy.kv_bits)
    row = w.row(e)
    prompt = w.state_at(layer, e, w.work.input_tokens) if i == e.owner else 0
    return (
        int(e.kind == "index"),
        e.width,
        pack.bits,
        pack.group_size,
        pack.scale_bits,
        pack.zero_bits,
        pack.alignment_bytes,
        int(bank.split),
        row,
        a.resident // row,
        a.host // row,
        a.state // row,
        prompt // row,
        a.read_rows,
        a.write_rows,
        w.metadata(e) if i == e.owner else 0,
        bank.static_bits,
        int(i == e.owner),
        1 if e.kind == "index" else 2 if e.format == "c1" else 3 if e.format == "c2" else 0,
        0 if e.owner == i else e.owner + 1,
    )


class _Core(NamedTuple):
    bill: LayerBill
    before: tuple[int, ...]
    after: tuple[int, ...]
    terms: dict[Op, list[Term]]
    route: Routing


def _coordinates(
    dag: Ledger, w: Wave, i: int, layer: Layer, g: Graph, both: bool
) -> tuple[object, ...]:
    """Cache only coordinates present in this particular layer's equations.

    A ledger is request-local. Geometry index, graph part and recipe fix all
    matrix shapes, edge owners, packings, stream lengths and workload inputs.
    """
    key = (g.prediction, i)
    if key not in dag.roles:
        dag.roles[key] = frozenset(
            [*(x.role for x in layer.matrices), *(e.kind for e in layer.edges)]
        )
    roles = dag.roles[key]
    p, m = w.policy, w.mesh
    return (
        key,
        p.quantization,
        w.phase,
        w.batch,
        m.tp,
        m.dp,
        m.pcp,
        m.dcp,
        (m.ep, m.etp, p.eplb, p.hot_copies, p.expert_bits) if layer.experts else (),
        w.start,
        w.chunk,
        p.chunk if w.prefix_range and p.reuse else 0,
        p.weight_offload,
        p.kv,
        p.kv_bits,
        (p.lookup, p.lookup_tp) if "lookup" in roles else (),
        p.vocab_tp if not roles.isdisjoint(("head", "embedding", "markov")) else 0,
        p.prepare if "prepare" in roles else "",
        p.shared_tp if "shared" in roles else 1,
        p.output_tp if "output" in roles or layer.mla else 0,
        p.local_tp if "attention" in roles or layer.mla else 0,
        (w.absorb, both and p.mla == "decode") if layer.mla else (),
        p.context,
    )


def layer_bill(dag: Ledger, w: Wave, i: int, layer: Layer, g: Graph, both: bool) -> LayerBill:
    # Schedule variants share all accounting except the expert subgraph.
    p = w.policy
    key = _coordinates(dag, w, i, layer, g, both) if w.formats else ()
    scheduled = key + ((p.mega_moe, p.overlap, p.comm_overlap) if layer.experts else ())
    if key and scheduled in dag.prepared:
        dag.cache_hits += 1
        return dag.prepared[scheduled]
    if key and key in dag.cores:
        core = dag.cores[key]
        dag.cache_hits += 1
    else:
        core = _core(dag, w, i, layer, g, both)
        if key and layer.experts:
            dag.cores[key] = core
    middle = _experts(dag, w, layer, core.route, core.terms, g.hidden)
    bill = replace(core.bill, job=dag.join(*core.before, middle, *core.after))
    if key:
        dag.prepared[scheduled] = bill
    return bill


def _core(dag: Ledger, w: Wave, i: int, layer: Layer, g: Graph, both: bool) -> _Core:
    p, m, fmt = w.policy, w.mesh, w.fmt
    act, h = fmt.activation_bytes, g.hidden
    edges = [access(w, layer, i, e) for e in layer.edges]
    tails: tuple[tuple[int, RankTail], ...] = ()
    if dag.routing_law is not None and layer.experts:
        route, tails = _random_routing(w, layer, h, dag.routing_law)
    else:
        route = routing(w, layer, h)
    weights = streamed = embed = online = extra = 0
    storage: list[tuple[int, int]] = []
    bindings: list[str] = []
    layout = w.formats[i] if w.formats else None
    core_ops: tuple[Op, ...] = (
        "projection",
        "output",
        "ffn",
        "shared",
        "routed",
        "head",
        "markov",
        "expand",
        "value",
        "compress",
        "restore",
    )
    terms: dict[Op, list[Term]] = {key: [] for key in core_ops}
    for x in matrices(layer, h, w.absorb):
        role = x.role
        s = p.shards(m, x)
        calls = w.tokens(s)
        reads = w.chunks
        if x.stream != "all":
            if x.stream == "condition":
                calls = w.local_batch
            else:
                length = w.work.text_tokens if x.stream == "text" else w.length - w.work.text_tokens
                calls = w.tokens(s, length) if length else 0
            reads = int(calls > 0)
        pack = layout.binding(x).pack if layout else fmt.linear
        op: Op = "projection"
        if role == "expert":
            if not layout:
                pack = fmt.expert
            if p.expert_bits:
                pack = pack.repack(p.expert_bits)
            calls, reads, op = route.peak, route.active, "routed"
        elif role == "shared":
            op = "shared"
        elif role == "compress" or role == "restore":
            op = role
        elif role == "constant":
            pack, calls = (pack if layout else Packing(16)), 0
        elif role == "embedding":
            calls = reads = 0
            embed += w.tokens(m.tp) * replace(pack, nz=False).storage(1, x.cols, x.copies)
        elif role == "markov":
            op = "markov"
            # One serial low-rank bias update per predicted position.
            calls, reads = w.local_batch, 1
        elif role == "expand":
            calls = sum(a.expand for a in edges)
            op = "expand"
        elif role == "value":
            # V_B is evaluated on the attended latent vector, before applying
            # the data-dependent gate and the ordinary output projection.
            op = "value"
        elif role == "prepare":
            fp32 = x.rows * x.cols * x.copies * 4
            if p.prepare == "online":
                online += fp32
            else:
                raw = _term(x, pack, 1, 0, 0)
                bindings.append(module_key(x))
                storage.append((dag.term(raw), 1))
                weights += raw.block
                pack = Packing(32)
        elif role in {"head", "head_aux"}:
            if w.phase == "prefill":
                calls, reads = w.tokens(s, 1), 1
            op = "head"
        elif role == "output":
            op = "output"
        elif role in {"linear", "router"}:
            op = "ffn"
        tail_calls = tail_reads = 0
        if role == "expert":
            tail_calls, tail_reads = route.tail_peak, route.tail_active
        elif dag.lanes and reads > 1 and calls and role != "expand":
            suffix = w.length - w.chunk * (reads - 1)
            launch = w.tokens(s, w.chunk)
            calls = launch * (reads - 1) + w.tokens(s, suffix)
            if suffix < w.chunk:
                tail_calls, tail_reads = w.tokens(s, suffix), 1
        t = _term(x, pack, s, calls, reads)
        if tail_reads:
            t = t._replace(tail_calls=tail_calls, tail_reads=tail_reads)
        slots = route.slots if role == "expert" else 1
        if role == "head" and g.prediction == "nextn":
            # NextN reuses the target's last-stage vocabulary matrix.
            slots = 0
        bindings.append(
            "@prepared" if role == "prepare" and p.prepare == "resident" else module_key(x)
        )
        storage.append((dag.term(t), slots))
        weights += t.block * slots
        streamed += t.block * reads
        terms[op].append(t)
    if both and p.mla == "decode" and layer.mla:
        # Mixed expansion/absorption on the same dies keeps both forms.
        # A gated output map is shared across the two variants.
        for x in matrices(layer, h, not w.absorb)[len(layer.matrices) :]:
            if not (x.role == "output" and layer.mla.gated):
                variant = _term(
                    x, layout.binding(x).pack if layout else fmt.linear, p.shards(m, x), 0, 0
                )
                bindings.append(module_key(x))
                storage.append((dag.term(variant), 1))
                extra += variant.block
    weights += extra
    refill = sum(a.upload for e, a in zip(layer.edges, edges, strict=True) if e.kind == "kv")
    upload = sum(a.upload for a in edges) - refill + (streamed + embed if p.weight_offload else 0)
    scratch = (
        w.tokens(m.tp, w.chunk) * g.residual * (g.residual_bytes or act)
        + sum(a.staging for a in edges)
        + online
    )
    if g.iteration and i in (0, len(g.layers) - 1):
        # Patches enter the first block and leave the last. Only the image
        # stream is updated by the scheduler.
        scratch += w.tokens(m.tp, w.length - w.work.text_tokens) * g.iteration.patch_elements * act
    if g.prediction != "none" and i == 0:
        scratch += w.tokens(m.tp, w.chunk) * len(g.target_layer_ids) * h * act
    if p.weight_offload:
        scratch += max((t.block for group in terms.values() for t in group), default=0)
    out = p.output_tp or m.tp
    pre = p.local_tp or m.tp
    exchange = sum(a.fabric for a in edges)
    lookup_width = p.lookup_tp if p.lookup_tp > 1 else m.dp
    exchange_rounds = 2 * (lookup_width - 1) * w.chunks if exchange else 0
    scatter = Load()
    projected = sum(
        x.rows * x.copies for x in matrices(layer, h, w.absorb) if x.role == "attention"
    )
    if pre != m.tp and projected:
        # Within a local TP group, gather inputs, then return the projected
        # slices to each requester. Charge the busiest receiving owner too.
        exchange += ceil(w.tokens(pre) * h * act * (pre - 1), pre)
        exchange_rounds += (pre - 1) * w.chunks
        scatter = Load(
            fabric=ceil(w.tokens(m.tp) * projected * act * (pre - 1), pre),
            rounds=(pre - 1) * w.chunks,
        )
    before_output = Load()
    after_output = ring(out, w.tokens(out) * h * act, w.chunks)
    if terms["output"] and out != m.tp:
        # Split the context channels over the projection group, then
        # reduce-scatter the partial hidden rows back to their owners.
        context = terms["output"][0].cols
        before_output = Load(
            fabric=ceil(w.tokens(m.tp) * context * act * (out - 1), out),
            rounds=(out - 1) * w.chunks,
        )
        after_output = Load(fabric=after_output.fabric // 2, rounds=after_output.rounds // 2)
    vocab = p.vocab_tp or m.tp
    if vocab > 1 and embed:
        exchange += ceil(w.tokens(m.tp) * (h * act + 4) * (vocab - 1), vocab)
        exchange_rounds += 2 * (vocab - 1) * w.chunks
    head_gather = Load()
    if vocab > 1 and terms["head"]:
        head_rows = 1 if w.phase == "prefill" else w.length
        head_gather = Load(
            fabric=ceil(w.tokens(vocab, head_rows) * h * act * (vocab - 1), vocab),
            rounds=(vocab - 1) * (1 if w.phase == "prefill" else w.chunks),
        )
    kv = any(e.kind in ("kv", "window") for e in layer.edges)
    select = [
        a
        for e, a in zip(layer.edges, edges, strict=True)
        if e.kind in ("index", "selection", "candidates")
    ]
    choose = Load(sum(a.mac for a in select), sum(a.hbm for a in select))
    attend = Load(sum(a.mac for a in edges) - choose.mac, sum(a.hbm for a in edges) - choose.hbm)
    payload = w.tokens(m.tp) * h * act
    writeback = sum(a.spill for a in edges)
    cycle, alltoall = _context_parallel(w, h) if g.iteration else (Load(), Load())
    markov = dag.leaf("markov", Load(), terms["markov"])
    repeats = w.length if w.phase == "decode" else 1
    table_terms = tuple(
        _bank(w, layer, i, e, a)
        for e, a in zip(layer.edges, edges, strict=True)
        if layout and e.kind in ("kv", "index", "window")
    )
    static = sum(entry[15] for entry in table_terms)
    additional = [0, 0]
    tables = []
    for e, a in zip(layer.edges, edges, strict=True):
        channel = int(e.kind in ("index", "selection", "candidates"))
        row_bytes = w.row(e)
        additional[channel] += a.hbm - row_bytes * (a.read_rows + a.write_rows)
        if e.kind == "lookup":
            tables.append(
                (
                    e.width,
                    e.rows,
                    row_bytes,
                    a.resident // row_bytes,
                    a.host // row_bytes,
                    a.hbm // row_bytes,
                    lookup_width if p.lookup == "shard" else 1,
                )
            )
    additional[0] += static * w.chunks

    # Only indexed reads are eligible. Writes, dense activations and the
    # static cache metadata share the HBM budget but retain the original rate.
    def gather_site(kind: str) -> Site:
        if kind == "kv" and layer.edges and all(e.kind == "lookup" for e in layer.edges):
            return Site(
                reads=tuple(
                    SparseRead(w.row(e), a.hbm // w.row(e), e.rows)
                    for e, a in zip(layer.edges, edges, strict=True)
                    if a.hbm
                )
            )
        return Site(
            reads=tuple(
                SparseRead(
                    w.row(e),
                    a.read_rows,
                    w.local_batch * ceil(e.live_rows(w.end), w.stripes(layer, e)),
                )
                for e, a in zip(layer.edges, edges, strict=True)
                if e.kind == kind and a.read_rows and (e.limit or e.stride > 1 or e.block > 1)
            )
        )

    tp_group = Site(ranks=m.tp, calls=w.chunks)
    output_group = Site(ranks=out, calls=w.chunks)
    before = (
        dag.leaf("ingress", Load(hbm=upload, ingress=upload)),
        dag.leaf("exchange", Load(fabric=exchange, rounds=exchange_rounds)),
        dag.leaf("convert", Load(hbm=2 * online * w.chunks)),
        dag.leaf("projection", Load(hbm=embed), terms["projection"]),
        dag.leaf("exchange", scatter, site=Site(ranks=pre, calls=w.chunks)),
        dag.leaf("context", _context(w, layer, i)) if not g.iteration else 0,
        dag.leaf(
            "ulysses",
            Load(fabric=3 * alltoall.fabric, rounds=alltoall.rounds),
            site=Site(ranks=m.dcp),
        ),
        dag.leaf("ring", cycle),
        dag.leaf("selection", choose, site=gather_site("index")),
        dag.leaf("refill", Load(hbm=refill, ingress=refill)),
        dag.leaf("expand", Load(), terms["expand"]),
        dag.leaf(
            "lookup"
            if layer.edges and all(e.kind == "lookup" for e in layer.edges)
            else "attention",
            attend._replace(hbm=attend.hbm + static * w.chunks),
            site=gather_site("kv"),
        ),
        dag.leaf("ulysses", alltoall, site=Site(ranks=m.dcp)),
        dag.leaf(
            "all_reduce", ring(m.dcp, payload, w.chunks), site=Site(ranks=m.dcp, calls=w.chunks)
        )
        if kv
        else 0,
        dag.leaf("value", Load(), terms["value"]),
        dag.leaf("exchange", before_output, site=output_group),
        dag.leaf("output", Load(), terms["output"]),
        dag.leaf(
            "reduce_scatter" if dag.distinguish_collectives and out != m.tp else "all_reduce",
            after_output,
            site=output_group,
        )
        if terms["output"]
        else 0,
        dag.leaf("ffn", Load(), terms["ffn"]),
        dag.leaf("all_reduce", ring(m.tp, payload, w.chunks), site=tp_group)
        if any(x.role == "linear" for x in layer.matrices)
        else 0,
    )
    after = (
        dag.leaf(
            "exchange",
            head_gather,
            site=Site(ranks=vocab, calls=1 if w.phase == "prefill" else w.chunks),
        ),
        dag.leaf("head", Load(), terms["head"]),
        dag.join(*([markov] * repeats)) if markov else 0,
        dag.leaf(
            "writeback",
            Load(hbm=writeback, egress=writeback)
            if dag.hw.sku
            else Load(hbm=writeback, ingress=writeback),
        ),
    )
    cache = sum(a.resident for a in edges) + static
    host_cache = sum(a.host for a in edges)
    state = sum(a.state for a in edges)
    prompt_state = sum(
        w.state_at(layer, e, w.work.input_tokens) for e in layer.edges if e.owner == i
    )
    nonbank = tuple(
        v - sum(entry[8] * entry[k] for entry in table_terms)
        for v, k in zip(
            (cache - static, host_cache, state, prompt_state), range(9, 13), strict=True
        )
    )
    bill = LayerBill(
        0 if p.weight_offload else weights,
        cache,
        weights * m.width if p.weight_offload else 0,
        host_cache,
        scratch,
        state,
        0,
        (
            (
                route,
                (
                    layer.experts,
                    layer.routed,
                    m.ep,
                    p.hot_copies,
                    int(p.eplb),
                    (layer.routed_width or h) * act,
                    w.batch,
                    w.length,
                    w.chunk,
                    m.width // (m.ep * m.etp),
                    w.work.hot_jobs if w.work.hot_jobs else w.work.hot_per_mille,
                    w.work.batch if w.work.hot_jobs else 1000,
                ),
            ),
        )
        if layer.experts
        else (),
        tuple(storage),
        m.width if p.weight_offload else 0,
        prompt_state,
        other_traffic=(additional[0], additional[1]),
        tables=tuple(tables),
        rank_tails=tails,
        bindings=tuple(bindings),
        cache_terms=table_terms,
        nonbank=(nonbank[0], nonbank[1], nonbank[2], nonbank[3]),
    )

    return _Core(bill, before, after, terms, route)


def waves(problem: Problem, mesh: Mesh, policy: Policy, phase: PhaseName) -> tuple[Wave, ...]:
    n = problem.work.batch * problem.work.cfg_branches
    binding = problem.binding(policy)
    if problem.graph.prediction == "dspark" and phase == "decode":
        policy = replace(policy, drafts=problem.proposed - 1)
    sizes = (ceil(n, 2), n // 2) if policy.dual_batch else (n,)
    return tuple(
        Wave(phase, problem.work, mesh, policy, binding.fmt, batch, binding.target)
        for batch in sizes
    )


def _geometry(
    g: Graph, formats: tuple[LayerFormat, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Intern layer shapes and precision assignments once per request recipe."""
    positions = []
    representatives: list[int] = []
    seen: dict[tuple[object, ...], int] = {}
    for i, layer in enumerate(g.layers):
        # Absolute source ids affect transport only. Repeated local geometries
        # share the same job and placement formula.
        key = (
            formats[i],
            tuple(formats[e.owner].kv for e in layer.edges if e.owner != i and e.kind == "kv"),
            tuple(
                formats[e.owner].index for e in layer.edges if e.owner != i and e.kind == "index"
            ),
            layer.matrices,
            layer.experts,
            layer.routed,
            layer.routed_width,
            layer.mla,
            layer.kv_heads,
            tuple(
                (
                    e.kind,
                    0
                    if e.owner == i
                    else 1 + e.owner
                    if e.kind in ("kv", "index", "window")
                    else -1,
                    e.width,
                    e.mac,
                    e.stride,
                    e.limit,
                    e.pool,
                    e.tail,
                    e.rows,
                    e.format,
                    e.block,
                    e.groups,
                    e.lag,
                    e.initial,
                    e.local,
                    e.retention,
                )
                for e in layer.edges
            ),
        )
        index = seen.setdefault(key, len(seen))
        if index == len(representatives):
            representatives.append(i)
        positions.append(index)
    return tuple(representatives), tuple(positions)


def profile(
    dag: Ledger, problem: Problem, mesh: Mesh, policy: Policy, phase: PhaseName, both: bool
) -> tuple[LayerBill, ...]:
    ws = waves(problem, mesh, policy, phase)
    if dag.prefix_range and policy.reuse and phase == "prefill":
        ws = tuple(replace(w, prefix_range=dag.prefix_range) for w in ws)
    name = policy.quantization
    if name not in dag.geometry:
        dag.geometry[name] = _geometry(problem.graph, ws[0].formats)
    representatives, positions = dag.geometry[name]
    bills = []
    for i in representatives:
        layer = problem.graph.layers[i]
        coord = _coordinates(dag, ws[0], i, layer, problem.graph, both)
        key = coord + (len(ws), policy.mega_moe, policy.overlap, policy.comm_overlap)
        if key in dag.profiles:
            bills.append(dag.profiles[key])
            dag.cache_hits += 1
            continue
        parts = [layer_bill(dag, w, i, layer, problem.graph, both) for w in ws]
        bill = parts[0]
        if len(parts) > 1:
            # Static tables and weights are shared. Concurrent microbatches
            # need distinct states and workspaces and fetch their own rows.
            tables = [
                access(ws[0], layer, i, e) for e in layer.edges if e.kind in ("lookup", "hash")
            ]
            bill = replace(
                bill,
                cache=sum(a.cache for a in parts)
                - sum(x.resident for x in tables)
                - sum(x[15] for x in bill.cache_terms),
                other_traffic=(
                    sum(b.other_traffic[0] for b in parts),
                    sum(b.other_traffic[1] for b in parts),
                ),
                tables=tuple(
                    (*x[:5], x[5] + y[5], x[6])
                    for x, y in zip(parts[0].tables, parts[1].tables, strict=True)
                ),
                cache_terms=(
                    *bill.cache_terms,
                    *(t[:15] + (0, t[16], 0, *t[18:]) for t in parts[1].cache_terms),
                ),
                nonbank=(
                    sum(a.nonbank[0] for a in parts) - sum(x.resident for x in tables),
                    sum(a.nonbank[1] for a in parts) - sum(x.host for x in tables),
                    sum(a.nonbank[2] for a in parts),
                    sum(a.nonbank[3] for a in parts),
                ),
                host_cache=sum(a.host_cache for a in parts) - sum(x.host for x in tables),
                scratch=sum(a.scratch for a in parts),
                state=sum(a.state for a in parts),
                prompt_state=sum(a.prompt_state for a in parts),
                routes=tuple(route for part in parts for route in part.routes),
                rank_tails=tuple(t for part in parts for t in part.rank_tails),
                job=dag.join(*(a.job for a in parts), parallel=True),
            )
        if problem.graph.prediction != "none" and i == 0:
            size = (
                sum(w.tokens(mesh.tp) for w in ws)
                * len(problem.graph.target_layer_ids)
                * problem.graph.hidden
                * ws[0].fmt.activation_bytes
            )
            extract = dag.leaf("feature_extract", Load(hbm=2 * size))
            bill = replace(bill, job=dag.join(extract, bill.job))
        if problem.graph.iteration:
            steps = problem.work.steps
            bill = replace(
                bill, job=dag.join(*([bill.job] * steps)), iterations=steps, main_job=bill.job
            )
        dag.profiles[key] = bill
        bills.append(bill)
    bills = [bills[k] for k in positions]
    if problem.graph.iteration and mesh.pp > 1 and problem.work.steps > 1:
        work = problem.work
        # CFG branches collapse to one updated latent per sample. Return
        # that latent to the first pipeline stage between denoising steps.
        rows = ceil(work.batch, mesh.dp) * ceil(work.input_tokens - work.text_tokens, mesh.pcp)
        size = rows * problem.graph.iteration.patch_elements * ws[0].fmt.activation_bytes
        hop = dag.leaf("pipeline", Load(fabric=size, rounds=1))
        feedback = dag.join(*([hop] * (work.steps - 1)))
        bills[-1] = replace(bills[-1], job=dag.join(bills[-1].job, feedback), feedback_job=feedback)
    if policy.drafts and problem.derive_draft:
        bills[-1] = _attach_prediction(dag, problem, mesh, policy, phase, both, bills[-1])
    elif phase == "decode" and policy.drafts:
        work = problem.work
        size = work.draft_weight_bytes or 0
        draft_work = Load(mac=work.draft_mac_per_token * ceil(work.batch, mesh.dp), hbm=size)
        # draft_step_ns is the declared per-die latency floor including compute.
        step = dag.leaf("draft", draft_work._replace(fixed_ns=work.draft_step_ns or 0))
        first = bills[0]
        bills[0] = replace(
            first,
            weights=first.weights + size,
            draft=size,
            job=dag.join(*([step] * policy.drafts), first.job),
        )
    return tuple(bills)


def _attach_prediction(
    dag: Ledger, q: Problem, m: Mesh, p: Policy, phase: PhaseName, both: bool, last: LayerBill
) -> LayerBill:
    """Place prediction weights and their own cache on the target's final stage."""
    bound = q.binding(p)
    draft = bound.predictor
    if draft is None:
        raise ValueError("missing prediction graph")
    parallel = draft.prediction == "dspark"
    count = p.drafts if phase == "decode" else 1
    policy = replace(
        p,
        drafts=count - 1 if parallel else 0,
        dual_batch=False,
        weight_offload=False,
        kv="resident",
    )
    wave = Wave(phase, q.work, m, policy, bound.fmt, q.work.batch, bound.draft, dag.prefix_range)
    used = len(draft.layers) if parallel else min(len(draft.layers), p.drafts)
    parts = tuple(
        layer_bill(dag, wave, i, layer, draft, both) for i, layer in enumerate(draft.layers[:used])
    )
    order = (
        tuple(range(used))
        if parallel or phase == "prefill"
        else tuple(i % used for i in range(count))
    )
    step = dag.join(*(parts[k].job for k in order))
    tokens = wave.tokens(m.tp, p.drafts + 1 if phase == "decode" else wave.length)
    features = tokens * len(draft.target_layer_ids) * q.graph.hidden * wave.fmt.activation_bytes
    extract = dag.leaf("feature_extract", Load(hbm=2 * features))
    feedback = (
        dag.leaf("pipeline", Load(fabric=4 * wave.local_batch * count, rounds=1))
        if m.pp > 1 and phase == "decode"
        else 0
    )
    size = sum(x.weights for x in parts)
    return replace(
        last,
        weights=last.weights + size,
        cache=last.cache + sum(x.cache for x in parts),
        state=last.state + sum(x.state for x in parts),
        prompt_state=last.prompt_state + sum(x.prompt_state for x in parts),
        scratch=max(last.scratch + features, max(x.scratch for x in parts)),
        draft=size,
        draft_layers=parts,
        draft_job=step,
        main_job=last.job,
        feature_job=extract,
        feedback_job=feedback,
        draft_order=order,
        draft_repeats=1 if parallel or phase == "prefill" else count,
        job=dag.join(last.job, extract, step, feedback)
        if phase == "prefill"
        else dag.join(extract, step, feedback, last.job),
    )


def spans(
    problem: Problem, mesh: Mesh, policy: Policy, phase: PhaseName, links: Iterable[Span]
) -> tuple[int, tuple[tuple[Span, int], ...]]:
    ws = waves(problem, mesh, policy, phase)
    g = problem.graph
    residual = (
        sum(
            w.tokens(mesh.tp) * g.residual * (g.residual_bytes or w.fmt.activation_bytes)
            for w in ws
        )
        * problem.work.steps
    )
    transfers = [(span, sum(w.wire(g, span) for w in ws)) for span in links]
    predictor = problem.binding(policy).predictor
    if mesh.pp > 1 and policy.drafts and problem.derive_draft and predictor:
        last = len(g.layers) - 1
        size = sum(w.tokens(mesh.tp) * g.hidden * w.fmt.activation_bytes for w in ws)
        transfers.extend(
            (Span(j, last, "feature"), size) for j in predictor.target_layer_ids if j < last
        )
    return residual, tuple(transfers)
