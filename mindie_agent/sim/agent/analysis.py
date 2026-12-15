# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real modeling/decision attribution and hard/conditional bound screening for ``sim.agent``.

[Role] Connect ``sim.agent.analyze()`` and ``sim.agent.compare()`` directly to
  ``sim.modeling.report_builder`` and ``sim.modeling.decision.screen_regions`` so
  bottleneck attribution, hard physical lower bounds (``L_hard``), and conditional
  fixed-environment bounds (``L_cond``) come from recorded real-Engine executions.
[Invariants] Strictly L7 read-only consumer of L5 ``sim.modeling``. Missing or
  unmatched scopes never fabricate a lower bound.
[Timeouts & Locks] Pure in-memory Engine trace capture and LP bound evaluation.
[Side-Effect Policy] Read-only over plans; releases Engine instances via
  ``record_plan_execution``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from mindie_agent.sim.ir.bindings import OccurrenceKey
from mindie_agent.sim.ir.decision_contracts import CandidateDecision, DecisionCandidate
from mindie_agent.sim.ir.modeling_contracts import ModelingReport
from mindie_agent.sim.ir.origin_receipt import ReceiptScope
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.modeling.contracts import ModelingExecution
from mindie_agent.sim.modeling.decision import screen_regions
from mindie_agent.sim.modeling.report_builder import build_modeling_report, record_plan_execution

_REGION_FAMILIES: dict[str, str] = {
    "attention": "attention",
    "mla": "attention",
    "linear_attention": "attention",
    "rotary": "attention",
    "cache_store": "attention",
    "sparse_indexer": "attention",
    "moe_dispatch": "moe",
    "moe_combine": "moe",
    "moe_routing": "moe",
    "grouped_gemm": "moe",
    "allreduce": "comm",
    "allgather": "comm",
    "reducescatter": "comm",
    "alltoall": "comm",
    "pp_p2p": "comm",
    "rmsnorm": "norm",
    "add_rmsnorm": "norm",
    "add": "norm",
    "swiglu": "ffn",
    "embedding": "embedding_lm_head",
}


@dataclass(frozen=True, slots=True)
class StepDecisionAnalysis:
    """Real modeling report plus hard/conditional lower bounds and region screens."""

    modeling_report: ModelingReport
    execution: ModelingExecution
    hard_lower_bound_ns: int
    conditional_lower_bound_ns: int
    region_decisions: tuple[CandidateDecision, ...]


def classify_op_region(op: PhysicalKernelOp) -> str:
    """Map one physical kernel op to a high-level semantic optimization region."""
    mapped = _REGION_FAMILIES.get(op.family)
    if mapped is not None:
        return mapped
    op_id = op.occurrence_key[-1].lower()
    if any(tok in op_id for tok in ("qkv", "o_proj", "attn", "rope", "kv_cache", "mla")):
        return "attention"
    if any(tok in op_id for tok in ("gate_up", "down", "mlp", "ffn", "swiglu")):
        return "ffn"
    if any(tok in op_id for tok in ("moe", "expert", "router", "dispatch", "combine")):
        return "moe"
    if any(tok in op_id for tok in ("allreduce", "allgather", "alltoall", "reducescatter", "pp")):
        return "comm"
    if any(tok in op_id for tok in ("embed", "lm_head", "final_norm")):
        return "embedding_lm_head"
    return op.family


def match_scope_occurrences(
    plan: PhysicalKernelPlan,
    target_scope: Sequence[str],
) -> tuple[OccurrenceKey, ...]:
    """Resolve intervention ``target_scope`` tokens to matching physical ``OccurrenceKey``s."""
    tokens = tuple(tok.strip().lower() for tok in target_scope if tok.strip())
    if not tokens:
        return ()
    matched: list[OccurrenceKey] = []
    seen: set[OccurrenceKey] = set()
    for _, rank_ops in plan.kernels_by_rank:
        for op in rank_ops:
            occ = op.occurrence_key
            if occ in seen:
                continue
            op_id_low = occ[-1].lower()
            fam_low = op.family.lower()
            region_low = classify_op_region(op).lower()
            sym_low = (op.abi_binding.aclnn_symbol or op.abi_binding.implementation_id).lower()
            src_lows = tuple(src.lower() for src in op.source_logical_ids)
            if any(
                tok in op_id_low
                or tok in (fam_low, region_low)
                or tok in sym_low
                or any(tok in src for src in src_lows)
                for tok in tokens
            ):
                seen.add(occ)
                matched.append(occ)
    return tuple(matched)


def screen_scope_bounds(
    execution: ModelingExecution,
    plan: PhysicalKernelPlan,
    *,
    arm_id: str,
    target_scope: Sequence[str],
    target_ns: int,
) -> tuple[int | None, str, int | None, str, tuple[OccurrenceKey, ...]]:
    """Screen a localized scope via ``modeling.decision.screen_regions`` (0% false pruning)."""
    matched = match_scope_occurrences(plan, target_scope)
    if not matched or target_ns <= 0:
        return None, "", None, "", matched
    known = {leaf.program.occurrence_key for leaf in execution.trace.leaves}
    known_matched = tuple(occ for occ in matched if occ in known)
    if not known_matched:
        return None, "", None, "", matched
    decisions = screen_regions(
        execution,
        (DecisionCandidate(arm_id, known_matched),),
        target_ns=target_ns,
        baseline_plan=plan,
    )
    if not decisions:
        return None, "", None, "", matched
    dec = decisions[0]
    hard_ns = dec.hard_lower_ns.value if dec.hard_lower_ns.present and dec.hard_lower_ns.value > 0 else None
    cond_ns = (
        dec.fixed_environment_lower_ns.value
        if dec.fixed_environment_lower_ns.present and dec.fixed_environment_lower_ns.value > 0
        else None
    )
    hard_ref = f"decision.retained_bound:{arm_id}:{len(known_matched)}ops" if hard_ns is not None else ""
    cond_ref = (
        f"decision.fixed_environment_bound:{arm_id}:{len(known_matched)}ops"
        if cond_ns is not None
        else ""
    )
    return hard_ns, hard_ref, cond_ns, cond_ref, matched


def run_step_analysis(
    plan: PhysicalKernelPlan,
    *,
    scope: ReceiptScope = "model",
    target_reduction_pct: int | float = 10,
) -> StepDecisionAnalysis:
    """Record a real Engine execution and compute ModelingReport + region decision screens."""
    _, execution = record_plan_execution(plan, scope)
    report = build_modeling_report(execution)
    span_ns = execution.trace.span_ns
    target_ns = max(1, round(span_ns * (100.0 - float(target_reduction_pct)) / 100.0))
    if target_ns >= span_ns and span_ns > 1:
        target_ns = span_ns - 1
    by_region: dict[str, list[OccurrenceKey]] = defaultdict(list)
    known = {leaf.program.occurrence_key for leaf in execution.trace.leaves}
    for _, rank_ops in plan.kernels_by_rank:
        for op in rank_ops:
            if op.occurrence_key in known:
                by_region[classify_op_region(op)].append(op.occurrence_key)
    candidates = tuple(
        DecisionCandidate(f"region:{name}", tuple(occs))
        for name, occs in sorted(by_region.items())
        if occs
    )
    region_decisions = (
        screen_regions(execution, candidates, target_ns=target_ns, baseline_plan=plan)
        if candidates and target_ns > 0
        else ()
    )
    return StepDecisionAnalysis(
        modeling_report=report,
        execution=execution,
        hard_lower_bound_ns=report.bounds.l_hw_global_ns,
        conditional_lower_bound_ns=report.bounds.l_arch_practical_ns,
        region_decisions=region_decisions,
    )
