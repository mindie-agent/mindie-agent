# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve physical region membership and compare semantic subtotals."""

from collections import defaultdict
from heapq import heappop, heappush

from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, SemanticRegion

from .contracts import Layer1OpDiff, Layer2RegionDiff, ObservedKernel
from .op_reconciler import error_percent

UNMAPPED = "unmapped_extra"
_REGION_KINDS = {
    "latent_attention": "attention_mla_dsa", "softmax_attention": "attention_mla_dsa",
    "linear_attention": "linear_gdn_kda", "moe_block": "moe_gmm_routing",
    "norm_residual": "norm_quant_residual", "speculative_control": "spec_draft_verify",
    "reshard_collective": "comm_collective",
}


def index_regions(regions: tuple[SemanticRegion, ...]) -> dict[tuple[int, str], SemanticRegion]:
    return {(region.stage, key): region for region in regions for key in region.op_ids}


def region_for(op: PhysicalKernelOp, by_op: dict[tuple[int, str], SemanticRegion]) -> SemanticRegion | None:
    _, stage, _, key = op.occurrence_key
    direct = by_op.get((stage, key))
    if direct is not None:
        return direct
    sources = {by_op[stage, source] for source in op.source_logical_ids if (stage, source) in by_op}
    return next(iter(sources)) if len(sources) == 1 else None


def region_kind(region: SemanticRegion) -> str:
    if region.layer < 0 and region.kind in {"embedding_table", "embedding_logits"}:
        return "embedding_logits"
    return _REGION_KINDS.get(region.kind, region.kind)


def extra_regions(observed: tuple[ObservedKernel, ...], matched: dict[int, str]) -> dict[int, str]:
    """Attribute extras to the shortest measured region window enclosing the event."""
    windows: dict[str, tuple[int, int]] = {}
    for index, region in matched.items():
        if region == UNMAPPED:
            continue
        start, stop = observed[index].interval_ns
        left, right = windows.get(region, (start, stop))
        windows[region] = min(left, start), max(right, stop)
    # Sweep start times. Two heaps surface the shortest active window and expire old ones.
    ordered = iter(sorted((left, right, region) for region, (left, right) in windows.items()))
    upcoming = next(ordered, None)
    active: list[tuple[int, int, str]] = []
    result = {}
    for index, obs in enumerate(observed):
        start, stop = obs.interval_ns
        while upcoming is not None and upcoming[0] <= start:
            left, right, region = upcoming
            heappush(active, (right - left, right, region))
            upcoming = next(ordered, None)
        while active and active[0][1] <= start:
            heappop(active)
        if index not in matched:
            enclosing = active[0][2] if active and active[0][1] >= stop else _enclosing(active, stop)
            result[index] = obs.region_id or enclosing
    return result


def _enclosing(active: list[tuple[int, int, str]], stop: int) -> str:
    return min((entry for entry in active if entry[1] >= stop), default=(0, 0, UNMAPPED))[2]


def region_diffs(ops: tuple[Layer1OpDiff, ...], regions: dict[str, SemanticRegion]) -> tuple[Layer2RegionDiff, ...]:
    groups: dict[str, list[Layer1OpDiff]] = defaultdict(list)
    for op in ops:
        groups[op.semantic_region].append(op)
    pred_total = sum(op.pred_duration_us or 0 for op in ops)
    obs_total = sum(op.obs_duration_us or 0 for op in ops)
    return tuple(_region_diff(key, values, regions.get(key), pred_total, obs_total) for key, values in groups.items())


def _region_diff(key, ops, region, pred_total, obs_total) -> Layer2RegionDiff:
    pred = sum(op.pred_duration_us or 0 for op in ops)
    obs = sum(op.obs_duration_us or 0 for op in ops)
    ape, bias = error_percent(pred, obs)
    return Layer2RegionDiff(
        region.layer if region is not None and region.layer >= 0 else None,
        region_kind(region) if region is not None else UNMAPPED,
        sum(op.pred_aclnn_symbol is not None for op in ops), sum(op.obs_kernel_name is not None for op in ops),
        sum(op.match_status == "matched" for op in ops),
        tuple(op.pred_aclnn_symbol for op in ops if op.match_status == "missing_in_silicon"),
        tuple(op.obs_kernel_name for op in ops if op.match_status == "extra_in_silicon"),
        pred, obs, ape, bias, pred / pred_total * 100 if pred_total else 0.0,
        obs / obs_total * 100 if obs_total else 0.0, key,
    )
