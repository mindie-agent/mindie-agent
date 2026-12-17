# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Align profiler families with the actual leaves of the requested ledger slice."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict, cast

from mindie_agent.contracts.reconciliation import ObservedKernelRecord

from .domain import PhaseName, mapping
from .graph import Record
from .tails import TIERS

Category = Literal[
    "projection",
    "output",
    "linear",
    "attention",
    "mla_expand",
    "selection",
    "grouped_matmul",
    "shared_expert",
    "fused_moe",
    "all_reduce",
    "all_to_all",
    "reduce_scatter",
    "all_gather",
    "link",
    "host_dma",
    "lookup",
    "vector",
    "extra_copy",
    "unmapped",
]
SourceScope = Literal["phase", "layers", "excerpt"]

_OPERATIONS: dict[str, Category] = {
    "projection": "projection",
    "output": "output",
    "ffn": "linear",
    "head": "linear",
    "compress": "linear",
    "restore": "linear",
    "draft": "linear",
    "markov": "linear",
    "expand": "mla_expand",
    "value": "mla_expand",
    "attention": "attention",
    "selection": "selection",
    "routed": "grouped_matmul",
    "shared": "shared_expert",
    "dispatch": "all_to_all",
    "combine": "all_to_all",
    "ulysses": "all_to_all",
    "all_reduce": "all_reduce",
    "exchange": "all_gather",
    "reduce_scatter": "reduce_scatter",
    "pipeline": "link",
    "handoff": "link",
    "ring": "link",
    "context": "link",
    "ingress": "host_dma",
    "refill": "host_dma",
    "writeback": "host_dma",
    "lookup": "lookup",
    "convert": "vector",
    "feature_extract": "vector",
}

_COLLECTIVES: dict[str, Category] = {
    "allreduce": "all_reduce",
    "allgather": "all_gather",
    "reducescatter": "reduce_scatter",
    "alltoall": "all_to_all",
    "alltoallv": "all_to_all",
    "mc2_dispatch": "all_to_all",
    "mc2_combine": "all_to_all",
    "pp_p2p": "link",
    "pcp_dcp": "link",
    "broadcast": "link",
    "direct_peer": "link",
}

_FAMILIES: dict[str, Category] = {
    "mla_prolog": "projection",
    "mla": "attention",
    "paged_mla": "attention",
    "mqsmla": "attention",
    "attention": "attention",
    "gdn": "attention",
    "kda": "attention",
    "linear_attention": "attention",
    "causal_conv": "attention",
    "sparse_indexer": "selection",
    "moe_routing": "selection",
    "moe_transport": "all_to_all",
    "grouped_gemm": "grouped_matmul",
    "cache_store": "vector",
    "cache_transfer": "host_dma",
    "sdma": "host_dma",
    "embedding": "lookup",
    "norm": "vector",
    "quant": "vector",
    "rotary": "vector",
    "elementwise": "vector",
}

_MATRIX = {"linear", "projection", "output", "shared_expert", "mla_expand", "grouped_matmul"}


class Node(TypedDict):
    op: str
    children: list[int]
    scenario_ns: list[int]
    before_ns: list[int]
    coupling: NotRequired[Record]
    matrices_mnk: list[list[int]]
    work: list[list[int]]


@dataclass(frozen=True, slots=True)
class Projection:
    jobs: list[Node]
    roots: tuple[tuple[int, ...], ...]
    leaves: tuple[tuple[int, ...], ...]
    unmeasured: dict[int, str]
    before_unmeasured: dict[int, str]
    split_moe: bool
    calibrated: bool


def project(
    design: Record, plan: Record, phase: PhaseName, first: int, stop: int, repeats: int
) -> Projection:
    book = mapping(design["ledger"], "ledger")
    jobs = cast(list[Node], book["jobs"])
    paths = cast(list[dict[str, list[dict[str, int]]]], book["paths"])
    hardware = mapping(design["hardware"], "hardware")
    missing = {
        i: str(lane["name"])
        for i, lane in enumerate(cast(list[Record], hardware["lanes"]))
        if lane["conservative"] is None
    }
    added = cast(
        list[str], mapping(hardware.get("calibration", {}), "calibration").get("supplemented", [])
    )
    before = missing.copy()
    for i, lane in enumerate(cast(list[Record], hardware["lanes"])):
        metric = mapping(lane["source"], "metric")
        if str(metric["primitive"])[:3] + "." + str(metric["metric"]) in added:
            before[i] = str(lane["name"])
    points = cast(dict[str, dict[str, list[int]]], plan["points"])
    side = 0 if phase == "prefill" else 1

    def flatten(index: int) -> Iterator[int]:
        node = jobs[index]
        if node["children"]:
            for child in node["children"]:
                yield from flatten(child)
        elif node["op"] != "serial":
            yield index

    roots = []
    leaves = []
    for tier in TIERS:
        point = points[tier]
        layers = [
            x["job"] for x in paths[point["paths"][side]]["layers"] for _ in range(x["count"])
        ]
        if not layers or stop > len(layers):
            raise ValueError("phase or layer range not present in the selected plan")
        group = tuple(layers[first:stop]) if stop else (point["roots"][side],)
        roots.append(group * repeats)
        leaves.append(tuple(k for i in group for k in flatten(i)) * repeats)
    return Projection(
        jobs,
        tuple(roots),
        tuple(leaves),
        missing,
        dict(sorted(before.items())),
        bool(mapping(plan["features"], "features").get("comm_overlap")),
        "calibration" in hardware,
    )


def _matrix(row: ObservedKernelRecord, projection: Projection) -> Category:
    # Do not claim a projection role from a non-unique K dimension.
    shapes = row.input_shapes
    if shapes and len(shapes) >= 2 and len(shapes[0]) >= 2:
        width = shapes[0][-1]
        weight = shapes[1]
        names = set()
        for i in set(projection.leaves[0]):
            job = projection.jobs[i]
            bucket = _OPERATIONS[job["op"]]
            if bucket not in _MATRIX:
                continue
            for _, n, k in job["matrices_mnk"]:
                nz = len(weight) == 4 and (n, k) in (
                    (weight[0] * weight[2], weight[1] * weight[3]),
                    (weight[0] * weight[3], weight[1] * weight[2]),
                )
                if width == k and (weight in ((n, k), (k, n)) or nz):
                    names.add(bucket)
                elif bucket == "output" and (
                    (len(weight) == 2 and width == weight[1] and n * k == weight[0] * weight[1])
                    or (
                        len(weight) == 4
                        and width == weight[1] * weight[2]
                        and n * k == weight[0] * weight[3] * width
                    )
                ):
                    # Logical column split and observed row split can have equal areas.
                    names.add(bucket)
        if len(names) == 1:
            return next(iter(names))
    return "linear"


def category(row: ObservedKernelRecord, projection: Projection) -> Category:
    name = (row.name + " " + row.kernel_type).lower().replace("_", "")
    if "dispatchffncombine" in name:
        return "fused_moe"
    if row.collective_kind:
        # Mixed matrix+collective kernels require a composite budget.
        return _COLLECTIVES.get(row.collective_kind, "unmapped")
    if "sharedexpert" in name:
        return "shared_expert"
    if "groupedmatmul" in name or "groupedgemm" in name:
        return "grouped_matmul"
    if "qkv" in name and ("matmul" in name or "proj" in name):
        return "projection"
    if "oproj" in name or "outproj" in name:
        return "output"
    if "mlaexpand" in name:
        return "mla_expand"
    if any(x in name for x in ("d2d", "devicetodevice", "contiguous", "transdata")):
        return "extra_copy"
    # Reductions over attention outputs are not additional QK/AV passes.
    if any(
        k in name
        for k in (
            "attentionupdate",
            "attnresfwd",
            "attentionmetadata",
            "postupdatenumcomputedtokens",
        )
    ):
        return "vector"
    if "pagedcacheload" in name or "copypcpkvcache" in name:
        return "extra_copy"
    if row.family == "embedding" and row.kernel_type in ("IndexCheck", "Index"):
        return "vector"
    if row.family == "matrix":
        return _matrix(row, projection)
    if row.family in _FAMILIES:
        return _FAMILIES[row.family]
    for key, kind in _COLLECTIVES.items():
        if key in name:
            return kind
    if any(
        f in name for f in ("transpose", "rope", "rmsnorm", "cast", "quant", "add", "contiguous")
    ):
        return "vector"
    if any(f in name for f in ("h2d", "d2h", "hostdma", "memcpy")):
        return "host_dma"
    return "unmapped"


@dataclass(frozen=True, slots=True)
class Match:
    category: Category
    events: tuple[int, ...]
    jobs: tuple[tuple[int, ...], ...]
    alignment: Literal["occurrence", "category", "fragment", "unmapped", "partial"]


def align(projection: Projection, categories: tuple[Category, ...], excerpt: bool) -> list[Match]:
    observed: dict[Category, list[int]] = defaultdict(list)
    for i, kind in enumerate(categories):
        observed[kind].append(i)
    fused = (
        "fused_moe" in observed
        and "grouped_matmul" not in observed
        and "all_to_all" not in observed
        and not projection.split_moe
    )
    by_level: list[dict[Category, list[int]]] = []
    for leaves in projection.leaves:
        theory: dict[Category, list[int]] = defaultdict(list)
        for j in leaves:
            op = projection.jobs[j]["op"]
            bucket: Category = (
                "fused_moe"
                if fused and op in ("dispatch", "routed", "combine")
                else _OPERATIONS[op]
            )
            theory[bucket].append(j)
        by_level.append(theory)
    matches = []
    for kind, indices in observed.items():
        ids = tuple(tuple(t[kind]) for t in by_level)
        if kind in ("vector", "extra_copy") and not any(ids):
            matches.append(Match(kind, tuple(indices), ids, "fragment"))
        elif not all(ids):
            matches.append(Match(kind, tuple(indices), ((), (), ()), "unmapped"))
        elif kind == "fused_moe" and all(len(root) == 3 * len(indices) for root in ids):
            for k, index in enumerate(indices):
                matches.append(
                    Match(kind, (index,), tuple(js[3 * k : 3 * k + 3] for js in ids), "occurrence")
                )
        elif kind != "fused_moe" and all(len(root) == len(indices) for root in ids):
            for k, index in enumerate(indices):
                matches.append(Match(kind, (index,), tuple((js[k],) for js in ids), "occurrence"))
        elif excerpt:
            # A short capture cannot falsify the cost of a whole layer or phase.
            matches.append(Match(kind, tuple(indices), ((), (), ()), "partial"))
        else:
            matches.append(Match(kind, tuple(indices), ids, "category"))
    return matches
