# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Macro wall triggers and typed co-design opportunity collection.

[Role] Classify macro deployment walls (``HBM_CAPACITY_WALL``, ``LATENCY_WALL``,
  ``BALANCED``) and assemble typed ``CoDesignOpportunity`` records
  (``MegaFusionBound``, ``SpaceTimeTradeoffSpec``, ``CrossHwOffloadSpec``) from
  canonical ``EngineStepReceipt`` / ``ResidentMemoryReceipt`` / ``FuseRegion`` /
  ``DualTierLoweringReceipt`` / ``KernelSynthesisSpec`` inputs.
[Invariants] Host H2D bandwidth, shared root-complex ceiling, and startup
  latency honor canonical ``resolve_sku_host_dma_rates`` precedence (caller
  explicit device/channel overrides -> supplied/cached L0 ``P20_host_dma_sync``
  -> SKU transfer channels/member-scoped links; zero fabricated fallback rates),
  evaluated per physical die and shared root complex via exact event-driven
  fluid sharing with per-replica paired exposure. Space-time HBM feasibility
  compares every physical die's incremental ledger delta against that same
  die's ``ResidentMemoryReceipt`` headroom and enforces per-request role SLA
  limits without certifying unmeasured queueing or multi-step E2E bounds.
  TileLang dual-tier bounds delegate strictly to
  ``templates.fuse_region.resolve_tilelang_dual_tier_bounds`` or verified
  ``DualTierLoweringReceipt`` outcomes. Shipping readiness reflects verified
  ``FuseRegion.abi_verdict`` or explicit ``K1_shipping`` binding only.
[Timeouts & Locks] Pure bounded in-memory analysis; no I/O, locks, or device calls.
[Side-Effect Policy] Read-only over immutable inputs.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, TypeAlias

from mindie_agent.sim.catalog.cache import layer_stage_map
from mindie_agent.sim.catalog.cache_pools import LINEAR_ATTENTION_KINDS
from mindie_agent.sim.catalog.config import config_mapping, entry_value
from mindie_agent.sim.catalog.context_parallel import dcp_q_replicate_enabled
from mindie_agent.sim.catalog.draft_weights import require_model_quant
from mindie_agent.sim.catalog.hardware_family import resolve_sku_host_dma_rates
from mindie_agent.sim.catalog.ops import precision_abi_for_gemm
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.catalog.qwen4_components import is_ple_engram
from mindie_agent.sim.catalog.qwen4_exp import (
    _ple_row_bytes,
    ple_lookup_format,
)
from mindie_agent.sim.catalog.speculative_state import (
    resolve_speculative_proposals,
    runtime_recover_ssm,
)
from mindie_agent.sim.catalog.weight_layer_terms import layer_weight_terms
from mindie_agent.sim.catalog.weight_terms import WeightTerm, term_bytes
from mindie_agent.sim.catalog.weights import _expand_resident_terms, engram_table_terms
from mindie_agent.sim.compose.runtime import resolve_step_contracts
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.prediction.operators.kda.leaf import _resolve_kda_f_quant
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.rewrite.schema import FuseRegion
from mindie_agent.sim.rewrite.template_calibration import SEALED_TILELANG_CALIBRATION
from mindie_agent.sim.rewrite.verify import AlgebraicTrait, classify_op_traits
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.hardware import Device, Hardware, PhysicalRankMap
from mindie_agent.sim.schema.memory import DieResidentReceipt, ResidentMemoryReceipt
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.report import NS_PER_US
from mindie_agent.sim.schema.scenario import (
    HBM_WALL_UTIL_PCT,
    LATENCY_WALL_FREE_GIB,
    SLA_NEAR_BOUND_RATIO,
    SLA_SLACK_WALL_MS,
    CoDesignOpportunity,
    CrossHwOffloadSpec,
    MacroWallTrigger,
    MegaFusionBound,
    SpaceTimeTradeoffSpec,
    evaluate_macro_wall_trigger,
)
from mindie_agent.sim.schema.step import (
    EngineStepReceipt,
    LoweringRequest,
    OriginStepEvaluation,
    OriginStepRow,
    StageReceipt,
    StepEvaluation,
    StepRequest,
)
from mindie_agent.sim.schema.workload import RequestView, commit_tokens_for_view
from mindie_agent.sim.templates.contracts import (
    DualTierLoweringReceipt,
    KernelSynthesisSpec,
)
from mindie_agent.sim.templates.fuse_region import resolve_tilelang_dual_tier_bounds

from .contracts import MegaKernelFeasibilityProof, OptimizationProposal

Memory = CanonicalOriginSpine.Memory
recover_ssm_snapshot_ring_breakdown = CanonicalOriginSpine.recover_ssm_snapshot_ring_breakdown

__all__ = (
    "HBM_WALL_UTIL_PCT",
    "LATENCY_WALL_FREE_GIB",
    "SLA_NEAR_BOUND_RATIO",
    "SLA_SLACK_WALL_MS",
    "MacroWallTrigger",
    "collect_codesign_opportunities",
    "evaluate_macro_wall_trigger",
)

GIB_BYTES = 1024 * 1024 * 1024
MIN_FUSE_MEMBERS = 2
# Memory-only region members can have no vector instructions.
_MIN_VECTOR_OPS = 0
_HOST_LINK_MARKERS = ("h2d", "host", "pcie")
_EXPLICIT_DMA_SOURCES = frozenset({"explicit_device", "explicit_transfer_channel"})
_MLA_PREPARED_TERM_NAMES = frozenset({
    "mlapo_prepared_uk",
    "mlapo_prepared_uk_unpadded",
    "mlapo_prepared_uv",
})
_ENGRAM_RH2D_RECIPES = frozenset({"engram_cpu_decode_pinned_staging_h2d", "ple_host_uva_lookup"})
_ENGRAM_FAMILIES = frozenset({"engram_rh2d", "engram_gather", "ple", "engram"})
_DEFAULT_ROOT_COMPLEX_ID = "rc0"
_950PR_SKUS = frozenset({"Ascend950PR_9579", "Ascend950PR_958b"})
_HOST_DMA_PRIMITIVE = "P20_host_dma_sync"


def _kda_projection_representation(quant: QuantSpec, category: str) -> tuple[str | int | float | tuple[int, ...], ...]:
    q = quant.for_category(category)
    abi = precision_abi_for_gemm(q, category)
    if abi.linear_method == "dense":
        return (
            abi.linear_method, abi.input_dtype, abi.weight_dtype,
            abi.output_dtype, abi.compute_dtype, abi.accum_dtype,
        )
    return (
        abi.linear_method,
        abi.input_dtype,
        abi.weight_dtype,
        abi.output_dtype,
        abi.compute_dtype,
        abi.accum_dtype,
        abi.weight_layout,
        abi.weight_block,
        tuple(q.weight_block),
        int(q.expert_block),
        abi.weight_scale_dtype,
        float(q.execution_weight_scale_bytes() or q.scale_bytes or 0.0),
        str(q.execution_int8_weight_metadata() or ""),
        abi.act_group_size,
        abi.act_scale_dtype,
        abi.act_scale_pack,
    )


def _validate_kda_mixed_projection(plan: LayerPlan, model: ModelSpec, tp: int) -> None:
    heads = plan.linear_value_heads or plan.linear_heads
    keys = plan.linear_key_heads or plan.linear_heads
    dk = plan.linear_key_head_dim or plan.linear_head_dim
    if (heads != keys or heads % tp or plan.gate_rank
            or dk != plan.linear_head_dim or model.activation_dtype != 'bf16'):
        raise ModelingError('kda_mixed_projection_requires_integral_equal_heads_and_full_rank_bf16_gate')
    quant = _resolve_kda_f_quant(projection_quant(model.quant.value, plan))
    if len({_kda_projection_representation(quant, 'kda.' + role) for role in ('q', 'k', 'v')}) != 1:
        raise ModelingError('kda_qkv_group_requires_one_operand_representation')
    if any(quant.for_category('kda.' + role).format_for('kda.' + role) != 'bf16'
           for role in ('b', 'f_a', 'f_b', 'f', 'g')):
        raise ModelingError('kda_bfg_group_and_retained_decay_factors_require_bf16_weights')
    if len({_kda_projection_representation(quant, 'kda.' + role) for role in ('b', 'f', 'g')}) != 1:
        raise ModelingError('kda_bfg_group_requires_one_operand_representation')


def _missing_calibration(sku: str, primitive: str) -> UnmodeledCapabilityError:
    return UnmodeledCapabilityError(
        capability=primitive, entry="collect_codesign_opportunities", code="calibration_missing",
        message=f"Measured {primitive} calibration is required for {sku}",
    )


def _extract_p20_h2d(
    primitive_table: PrimitiveTable | None, *, allow_declared_rc: bool = True,
) -> tuple[float | None, float | None, float | None]:
    """Read optional ``(h2d_bps, startup_ns, rc_h2d_bps)`` from supplied ``P20_host_dma_sync``."""
    h2d_bps: float | None = None
    startup_ns: float | None = None
    rc_bps: float | None = None
    if primitive_table is None:
        return h2d_bps, startup_ns, rc_bps
    try:
        cell = primitive_table.cell(_HOST_DMA_PRIMITIVE)
    except (ModelingError, KeyError):
        return h2d_bps, startup_ns, rc_bps
    bw_band = cell.metrics.get("host_h2d_bytes_per_s")
    if bw_band is not None and bw_band.p50.present and bw_band.p50.value > 0.0:
        h2d_bps = float(bw_band.p50.value)
    for metric_name in ("pinned_h2d_startup_ns", "pinned_dma_startup_ns"):
        st_band = cell.metrics.get(metric_name)
        if st_band is not None and st_band.p50.present and st_band.p50.value >= 0.0:
            startup_ns = float(st_band.p50.value)
            break
    rc_band = cell.metrics.get("host_rc_h2d_bytes_per_s")
    if rc_band is not None:
        rate = rc_band.p50.value if rc_band.p50.present else None
        if allow_declared_rc and (rate is None or rate <= 0.0):
            rate = rc_band.certified_upper_capacity
        if rate is not None and rate > 0.0:
            rc_bps = float(rate)
    return h2d_bps, startup_ns, rc_bps


def _composed_host_dma_sources(case: Case) -> tuple[str, str]:
    policy = config_mapping(entry_value(case.runtime.metadata, "execution_policy").value_or(JsonNull.NULL))
    sources = config_mapping(policy.get("host_dma_sources", JsonNull.NULL))
    return str(sources.get("h2d", "")), str(sources.get("host_memory", ""))


def _positive_dma_rate(value: JsonValue) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def _is_stamped_default_device_rate(
    machine: Hardware,
    die: Device,
    role: Literal["h2d", "host_memory"],
    current_bps: float,
    composed_source: str,
) -> bool:
    """Detect an unmodified rate stamped by composition."""
    if not composed_source or composed_source in _EXPLICIT_DMA_SOURCES:
        return False
    probe_die = replace(die, rates=tuple((key, rate) for key, rate in die.rates if key != role))
    rates = resolve_sku_host_dma_rates(replace(machine, dies=(probe_die,)))
    default_bps = _positive_dma_rate(rates[f"{role}_bps"])
    return default_bps is not None and math.isclose(current_bps, default_bps, rel_tol=1e-6, abs_tol=1e-6)


def _match_member_host_link(case: Case, die: Device) -> tuple[float | None, float | None]:
    h2d_bps: float | None = None
    startup_ns: float | None = None
    for link in case.machine.links:
        if not any(marker in link.name.lower() or marker in link.channel.lower() for marker in _HOST_LINK_MARKERS):
            continue
        if link.members and die.rank not in link.members:
            continue
        rate_bpms = link.capacity_at(1)
        if h2d_bps is None and rate_bpms > 0:
            h2d_bps = rate_bpms * 1000.0
        if startup_ns is None:
            startup_ns = link.latency_us * NS_PER_US
    return h2d_bps, startup_ns


def _resolve_host_h2d_params(
    case: Case,
    primitive_table: PrimitiveTable | None,
    *,
    die: Device | None = None,
) -> tuple[float, float, float | None]:
    """Resolve ``(solo_h2d_bps, startup_ns, rc_h2d_bps)`` honoring canonical DMA precedence."""
    if die is None:
        raise ModelingError("codesign_host_h2d_placement_required")
    eff_die = die
    sku = eff_die.sku or case.machine.sku
    if sku in _950PR_SKUS:
        if (
            not isinstance(primitive_table, PrimitiveTable)
            or primitive_table.sku != sku
            or not primitive_table.provenance.calibrated
        ):
            raise _missing_calibration(sku, _HOST_DMA_PRIMITIVE)
        p20_bps, p20_startup_ns, p20_rc_bps = _extract_p20_h2d(primitive_table, allow_declared_rc=False)
        if p20_bps is None or p20_startup_ns is None:
            raise _missing_calibration(sku, _HOST_DMA_PRIMITIVE)
        return p20_bps, p20_startup_ns, p20_rc_bps
    target_machine = replace(case.machine, dies=(eff_die,), sku=eff_die.sku or case.machine.sku)
    host_rates = resolve_sku_host_dma_rates(target_machine)
    h2d_source, memory_source = _composed_host_dma_sources(case)
    p20_bps, startup_ns, p20_rc_bps = _extract_p20_h2d(primitive_table)

    h2d_bps: float | None
    rate = _positive_dma_rate(host_rates["h2d_bps"])
    source = host_rates["h2d_source"]
    if rate is not None and isinstance(source, str) and source in _EXPLICIT_DMA_SOURCES and not (
        source == "explicit_device"
        and _is_stamped_default_device_rate(target_machine, die, "h2d", rate, h2d_source)
    ):
        h2d_bps = rate
    else:
        h2d_bps = p20_bps if p20_bps is not None else rate
        solo = target_machine.host_solo_bw_gbps("h2d")
        if solo.present and solo.value > 0:
            solo_bps = solo.value * 1_000_000_000.0
            h2d_bps = solo_bps if h2d_bps is None else min(h2d_bps, solo_bps)

    latency = host_rates["h2d_latency_us"]
    if startup_ns is None and isinstance(latency, (int, float)):
        startup_ns = latency * NS_PER_US

    rc_bps: float | None
    memory_rate = _positive_dma_rate(host_rates["host_memory_bps"])
    if memory_rate is not None and host_rates["host_memory_source"] == "explicit_device" and not (
        _is_stamped_default_device_rate(target_machine, die, "host_memory", memory_rate, memory_source)
    ):
        rc_bps = memory_rate
    else:
        rc_bps = p20_rc_bps if p20_rc_bps is not None else memory_rate
    ceiling = target_machine.host_root_complex_ceiling_gbps("h2d")
    if ceiling.present and ceiling.value > 0:
        ceiling_bps = ceiling.value * 1_000_000_000.0
        rc_bps = ceiling_bps if rc_bps is None else min(rc_bps, ceiling_bps)

    if h2d_bps is None or startup_ns is None:
        link_bps, link_startup_ns = _match_member_host_link(case, eff_die)
        if h2d_bps is None and link_bps is not None:
            h2d_bps = link_bps
        if startup_ns is None and link_startup_ns is not None:
            startup_ns = link_startup_ns

    if h2d_bps is None or not math.isfinite(h2d_bps) or h2d_bps <= 0.0:
        raise ModelingError("codesign_host_h2d_rate_missing")
    if startup_ns is None or not math.isfinite(startup_ns) or startup_ns < 0.0:
        raise ModelingError("codesign_host_h2d_startup_required")
    return h2d_bps, startup_ns, rc_bps


def _node_exposed_us(node: _CodeSignNode) -> float:
    return max(0.0, node.exposed_dur_us) if isinstance(node, _ReceiptOpView) else 0.0


def _node_repeat(node: _CodeSignNode) -> int:
    return max(1, node.repeat_count) if isinstance(node, _ReceiptOpView) else 1


def _node_replica(node: _CodeSignNode) -> int:
    return node.replica if isinstance(node, _ReceiptOpView) else 0


def _is_recover_ssm_commit_node(node: _CodeSignNode) -> bool:
    """Identify post-accept writes using the recurrent execution contract."""
    spec = node.spec if isinstance(node, _ReceiptOpView) else node
    if spec is not None:
        return spec.execution.recurrent.state_contract.text_or() == "commit"
    return node.family == "recover_ssm_commit"


def _stage_bytes_by_pp(
    case: Case,
    target_plans: Sequence[LayerPlan],
    per_layer_bytes: Callable[[LayerPlan], int],
) -> tuple[int, ...]:
    """Sum per-layer incremental HBM bytes into canonical PP stages via ``layer_stage_map``."""
    pp = max(1, int(case.runtime.parallel.pp))
    stage_map = layer_stage_map(case.model, case.runtime.parallel, case.runtime.pp_layer_partition.value_or(()))
    stage_totals = [0] * pp
    for lp in target_plans:
        idx = lp.index
        st = stage_map[idx] if 0 <= idx < len(stage_map) else pp - 1
        stage_totals[st] += int(per_layer_bytes(lp))
    return tuple(stage_totals)


def _node_engram_h2d_payload_bytes(node: _CodeSignNode) -> float:
    if isinstance(node, _ReceiptOpView):
        h2d = node.h2d_bytes
    else:
        work = node.execution.lowering.resource_work
        h2d = sum(
            term.amount for term in work.value.extended if term.pipe == "h2d_dma" and term.unit == "bytes"
        ) if work.present else 0.0
    if not math.isfinite(h2d) or h2d <= 0.0:
        raise ModelingError(f"codesign_engram_h2d_payload_required:{node.op_id}")
    return h2d


def _active_views(views: Sequence[RequestView]) -> tuple[RequestView, ...]:
    return tuple(view for view in views if not view.padding)


def _per_replica_sequences(case: Case, step_request: StepRequest | None) -> tuple[int, ...]:
    """Resolve conserved non-negative active sequence count per DP replica."""
    dp = case.runtime.parallel.dp * case.runtime.parallel.external_dp
    if step_request is not None:
        if step_request.requests_by_replica:
            placed = dict(step_request.requests_by_replica)
            return tuple(len(_active_views(placed.get(replica, ()))) for replica in range(dp))
        if step_request.requests:
            return (len(_active_views(step_request.requests)),) * dp
        seqs = step_request.sequences
        if isinstance(seqs, tuple):
            return tuple(max(0, seqs[min(r, len(seqs) - 1)]) for r in range(dp)) if seqs else (0,) * dp
        return (max(0, seqs),) * dp
    total_reqs = len(case.workload.requests)
    if total_reqs <= 0:
        return (1,) + (0,) * (dp - 1)
    base, rem = divmod(total_reqs, dp)
    return tuple(base + (1 if r < rem else 0) for r in range(dp))


def _resolve_memory_receipt(
    case: Case,
    step_request: StepRequest | None,
    *,
    memory_receipt: ResidentMemoryReceipt | None = None,
) -> ResidentMemoryReceipt:
    """Return authoritative per-die memory evidence from the receipt or ledger."""
    if memory_receipt is not None and memory_receipt.dies:
        return memory_receipt
    mem = Memory(case)
    phase = step_request.phase if step_request is not None else "decode"
    if step_request is not None:
        if step_request.requests_by_replica:
            placed: dict[int, tuple[RequestView, ...]] = dict(step_request.requests_by_replica)
            return mem.resident_memory_receipt(phase=phase, request_views_by_replica=placed)
        if step_request.requests:
            return mem.resident_memory_receipt(phase=phase, request_views=step_request.requests)
    ctx = step_request.context if step_request is not None else 0
    q_tok = step_request.tokens if step_request is not None else 1
    per_rep = _per_replica_sequences(case, step_request)
    batch_arg: int | tuple[int, ...] = per_rep[0] if len(set(per_rep)) == 1 else per_rep
    return mem.resident_memory_receipt(
        phase=phase, sequence_tokens=ctx + q_tok, batch_per_dp=batch_arg, query_tokens=q_tok,
    )


def _view_verify_width(view: RequestView) -> int:
    return view.global_q_len or view.verify_query_len


def _scalar_scheduled_proposal_k(case: Case, step_request: StepRequest) -> int:
    """Match ``analysis_view``: scalar steps only speculate on ``model`` decode with ``tokens == 1 + K``."""
    runtime_k = resolve_speculative_proposals(case.runtime)
    if step_request.phase == "decode" and step_request.scope == "model" and step_request.tokens == 1 + runtime_k:
        return runtime_k
    return 0


def _resolve_recover_ssm_k_buckets_by_replica(
    case: Case,
    step_request: StepRequest | None,
) -> tuple[dict[int, dict[int, int]], int, int]:
    """Group placed active verification rows by their actual proposal width."""
    dp = case.runtime.parallel.dp * case.runtime.parallel.external_dp
    if step_request is not None and (step_request.requests or step_request.requests_by_replica):
        placed = dict(step_request.requests_by_replica) or dict.fromkeys(range(dp), step_request.requests)
        by_rep: dict[int, dict[int, int]] = {}
        for replica, views in placed.items():
            buckets: dict[int, int] = defaultdict(int)
            for view in _active_views(views):
                proposals = _view_verify_width(view) - 1
                if view.phase == "decode" and view.draft_verify and proposals > 0:
                    buckets[proposals] += 1
            if buckets:
                by_rep[replica] = dict(buckets)
        return (
            by_rep,
            max((sum(bucket.values()) for bucket in by_rep.values()), default=0),
            max((max(bucket) for bucket in by_rep.values()), default=0),
        )
    eff_k = (
        resolve_speculative_proposals(case.runtime) if step_request is None
        else _scalar_scheduled_proposal_k(case, step_request)
    )
    if eff_k <= 0:
        return {}, 0, 0
    per_rep = _per_replica_sequences(case, step_request)
    return {r: {eff_k: cnt} for r, cnt in enumerate(per_rep) if cnt > 0}, max(per_rep, default=0), eff_k


def _evaluate_per_die_space_time_hbm(
    dies: Sequence[DieResidentReceipt],
    delta_for_die: Callable[[DieResidentReceipt], int],
    fallback_delta: int,
) -> tuple[int, int, bool]:
    """Evaluate per-die HBM fit and return ``(delta, headroom)`` from ONE binding physical die."""
    if not dies:
        return int(fallback_delta), 0, bool(int(fallback_delta) <= 0)
    entries = [(d, int(delta_for_die(d)), int(d.free_hbm_headroom_bytes)) for d in dies]
    hbm_ok = all(delta_d <= headroom_d for _, delta_d, headroom_d in entries)
    affected = [e for e in entries if e[1] != 0]
    failing = [e for e in entries if e[1] > e[2]]
    failing_affected = [e for e in affected if e[1] > e[2]]

    def _margin_key(entry: tuple[DieResidentReceipt, int, int]) -> tuple[int, int, int, int, int, int]:
        die, delta_d, headroom_d = entry
        return (headroom_d - delta_d, -delta_d, headroom_d, int(die.replica), int(die.stage), int(die.rank))

    pool = failing_affected or failing or affected or entries
    _, rep_delta, rep_headroom = min(pool, key=_margin_key)
    return rep_delta, rep_headroom, hbm_ok


def _min_emitted_decode_tokens_per_seq(case: Case, step_request: StepRequest | None) -> float:
    """Resolve worst-case per-request committed decode tokens per step for TPOT SLA evaluation."""
    acc = float(case.runtime.mtp_acceptance_length.value_or(1.0))
    if step_request is not None and (step_request.requests or step_request.requests_by_replica):
        views = (
            tuple(view for _, group in step_request.requests_by_replica for view in group)
            if step_request.requests_by_replica else step_request.requests
        )
        per_req: list[float] = []
        for view in _active_views(views):
            if view.phase != "decode":
                continue
            if view.draft_acceptance_resolved or view.draft_advanced_tokens > 0:
                per_req.append(float(commit_tokens_for_view(view)))
            elif view.draft_accepted_tokens > 0:
                per_req.append(float(1 + view.draft_accepted_tokens))
            else:
                per_req.append(min(float(_view_verify_width(view)), acc) if view.draft_verify else 1.0)
        if per_req:
            return min(per_req)
    k = (
        resolve_speculative_proposals(case.runtime) if step_request is None
        else _scalar_scheduled_proposal_k(case, step_request)
    )
    return min(float(1 + k), max(1.0, acc))


def _declared_ttft_boundary(case: Case) -> str:
    spine = config_mapping(entry_value(case.runtime.metadata, "single_spine").value_or(JsonNull.NULL))
    scenario = config_mapping(spine.get("scenario_contract", JsonNull.NULL))
    sla = config_mapping(scenario.get("sla", JsonNull.NULL))
    return str(sla.get("ttft_boundary", "arrival_to_first_token")).strip().lower()


def _is_sla_feasible(
    case: Case,
    step_request: StepRequest | None,
    committed_stage: StageReceipt | None,
    delta_step_ms: float,
) -> bool:
    """Evaluate role-specific SLA strictly from verified committed timing (zero unmeasured passes)."""
    slo = case.slo
    if step_request is not None:
        phase = step_request.phase
    elif committed_stage is not None and committed_stage.step_eval.present:
        phase = committed_stage.step_eval.value.request.phase
    else:
        phase = "decode"

    # Multi-step E2E cannot be certified from an isolated step receipt (or missing timing).
    if slo.e2e_ms.present:
        return False

    if phase == "prefill":
        if not slo.ttft_ms.present:
            return True
        if committed_stage is None:
            return False
        if _declared_ttft_boundary(case) != "prefill_completion_only":
            return False
        candidate_ms = max(0.0, float(committed_stage.span_ns) / 1_000_000.0 + float(delta_step_ms))
        return candidate_ms <= slo.ttft_ms.value + 1e-9

    if not slo.tpot_ms.present and not slo.itl_ms.present:
        return True
    if committed_stage is None:
        return False
    candidate_ms = max(0.0, float(committed_stage.span_ns) / 1_000_000.0 + float(delta_step_ms))
    if slo.tpot_ms.present:
        emitted = _min_emitted_decode_tokens_per_seq(case, step_request)
        if emitted <= 0 or (candidate_ms / emitted) > slo.tpot_ms.value + 1e-9:
            return False
    return not (slo.itl_ms.present and candidate_ms > slo.itl_ms.value + 1e-9)


def _snapshot_ring_case(case: Case) -> Case:
    """Disable compact state records and their associated verify/commit lowerings."""
    flags = {"recover_ssm", "wy_cube_speculative_verify", "async_recover_ssm_commit"}
    runtime = case.runtime
    declarations = tuple((name, value) for name, value in runtime.metadata if name not in flags)
    essence = runtime.engine_feature_essence
    if essence.present:
        policy = replace(
            essence.value.speculative, recover_recurrent_state_enabled=False, cube_speculative_verify=False,
        )
        essence = Slot.of(replace(essence.value, speculative=policy))
    return replace(case, runtime=replace(
        runtime, recover_ssm=False, metadata=declarations, engine_feature_essence=essence,
    ))


def _snapshot_ring_delta_ms(
    case: Case, request: StepRequest | None, stage: StageReceipt | None,
) -> tuple[float, bool] | None:
    if (
        request is None or stage is None or not stage.step_eval.present
        or not isinstance(stage.step_eval.value, OriginStepEvaluation)
        or stage.step_eval.value.request != request
    ):
        return None
    step = stage.step_eval.value
    if step.physical_plan.rewrite_plan_digest or step.evaluated_origin.summary.step_span_ns != stage.span_ns:
        return None
    table = step.primitive_table.value if step.primitive_table.present else None
    alternate = CanonicalOriginSpine(
        _snapshot_ring_case(case),
        primitive_table=Slot.of(table) if isinstance(table, PrimitiveTable) and table.source.present else EMPTY_SLOT,
    )
    invocation = alternate.resolve_invocation(request)
    plan = alternate.compile_physical_plan(invocation.program, invocation)
    if plan.hardware_env.primitive_binding != step.physical_plan.hardware_env.primitive_binding:
        return None
    receipt = alternate.evaluate(plan, request.scope)
    delta_ms = (receipt.summary.step_span_ns - stage.span_ns) / (NS_PER_US * NS_PER_US)
    return delta_ms, receipt.memory.fits_hbm


def _recover_ssm_physical_delta_by_die(
    case: Case,
    step_request: StepRequest | None,
    k_buckets_by_rep: Mapping[int, Mapping[int, int]],
    cur_rec: ResidentMemoryReceipt,
) -> tuple[dict[tuple[int, int, int], int], int]:
    """Compute exact per-die HBM delta of switching ``recover_ssm=True -> False`` via ``Memory``."""
    snap_rec = _resolve_memory_receipt(_snapshot_ring_case(case), step_request)
    if cur_rec.dies and len(cur_rec.dies) == len(snap_rec.dies):
        cur_by_key = {(int(d.replica), int(d.stage), int(d.rank)): d for d in cur_rec.dies}
        deltas: dict[tuple[int, int, int], int] = {}
        for snap_d in snap_rec.dies:
            key = (int(snap_d.replica), int(snap_d.stage), int(snap_d.rank))
            cur_d = cur_by_key.get(key)
            if cur_d is not None:
                deltas[key] = int(snap_d.simultaneous_peak_hbm_bytes) - int(cur_d.simultaneous_peak_hbm_bytes)
        if deltas:
            return deltas, max(deltas.values(), default=0)

    pp = max(1, int(case.runtime.parallel.pp))
    bd_cache: dict[tuple[int, int], tuple[int, ...]] = {}
    stage_delta_by_rep: dict[int, tuple[int, ...]] = {}
    for rep, buckets in k_buckets_by_rep.items():
        totals = [0] * pp
        for k_val, cnt in buckets.items():
            bucket_key = (cnt, k_val)
            if bucket_key not in bd_cache:
                bd_cache[bucket_key] = recover_ssm_snapshot_ring_breakdown(
                    case, cnt, k_val,
                ).stage_delta_vs_recover_ssm_bytes
            for st, val in enumerate(bd_cache[bucket_key]):
                if st < pp:
                    totals[st] += int(val)
        stage_delta_by_rep[rep] = tuple(totals)
    fallback_delta = max(
        (val for st_vals in stage_delta_by_rep.values() for val in st_vals),
        default=0,
    )
    per_stage_map = {
        (rep, st, -1): int(val)
        for rep, st_vals in stage_delta_by_rep.items()
        for st, val in enumerate(st_vals)
    }
    return per_stage_map, fallback_delta


def _mla_absorbed_layer_delta_bytes(case: Case, lp: LayerPlan) -> int | None:
    """Return incremental placed HBM bytes of absorbed ``kv_b`` UK/UV weights, or ``None`` if absent."""
    terms = layer_weight_terms(lp, case.model)
    kv_b = next((term for term in terms if term.name == "kv_b"), None)
    if kv_b is None:
        return None
    if any(term.name in _MLA_PREPARED_TERM_NAMES for term in terms):
        return 0
    p = case.runtime.parallel
    has_sparse_mla = any(
        plan.indexer
        or plan.owns_topk
        or plan.topk_owner_layer_id >= 0
        or plan.index_k_owner_layer_id >= 0
        for plan in case.model.layer_plans
    )
    dcp_q_rep = (
        int(p.cp) > 1
        and dcp_q_replicate_enabled(
            Slot.of(case.runtime),
            pcp_factor=int(p.dcp_pcp_factor),
            dp_width=int(p.dcp_dp_width),
            sparse=has_sparse_mla,
        )
    )
    base_quant = case.model.quant.value_or(QuantSpec("bf16"))
    act_dtype = case.model.activation_dtype.strip()
    if not act_dtype:
        raise ModelingError("codesign_kv_rematerialization_activation_dtype_required")
    pairs = _expand_resident_terms(
        kv_b,
        case.runtime.parallel,
        False,
        dcp_q_replicate=dcp_q_rep,
        model=Slot.of(case.model),
    )
    return int(round(sum(
        term_bytes(
            replace(term, runtime_dtype=act_dtype),
            base_quant,
            placed_parallel,
            case.machine.ranks_per_node,
        )
        for term, placed_parallel in pairs
    )))


def _kda_composed_f_layer_delta_bytes(case: Case, lp: LayerPlan) -> int | None:
    """Return incremental HBM bytes of ``F = F_b @ F_a`` iff ``kda_f_a`` & ``kda_f_b`` exist."""
    terms = {term.name: term for term in layer_weight_terms(lp, case.model)}
    if "kda_f_a" not in terms or "kda_f_b" not in terms:
        return None
    if "kda_composed_f" in terms:
        return 0
    f_a, f_b = terms["kda_f_a"], terms["kda_f_b"]
    base_quant = case.model.quant.value_or(QuantSpec("bf16"))
    raw_quant = f_b.runtime_quant.value_or(f_b.quant.value_or(base_quant))
    resolved_quant = _resolve_kda_f_quant(raw_quant)
    composed_term = WeightTerm(
        name="kda_composed_f",
        rows=f_b.rows,
        cols=f_a.cols,
        category="kda.f",
        shard=f_b.shard,
        count=f_b.count,
        groups=f_b.groups,
        units=f_b.units,
        unit_width=f_b.unit_width,
        source_owned=False,
        quant=Slot.of(resolved_quant),
        runtime_dtype=f_b.runtime_dtype,
        runtime_quant=(Slot.of(resolved_quant) if f_b.runtime_quant.present else EMPTY_SLOT),
        placement_role=f_b.placement_role,
        placement_scope=f_b.placement_scope,
        resident_count=f_b.resident_count,
    )
    return int(round(term_bytes(composed_term, resolved_quant, case.runtime.parallel, case.machine.ranks_per_node)))


def _kda_shipping_rejections(case: Case, kda_plans: Sequence[LayerPlan]) -> tuple[str, ...]:
    """Collect ABI validation evidence for KDA layers outside the shipping track."""
    tp = max(1, int(case.runtime.parallel.tp))
    rejections = []
    for lp in kda_plans:
        try:
            _validate_kda_mixed_projection(lp, case.model, tp)
        except ModelingError as exc:
            rejections.append(f"kda_mixed_projection:layer={lp.index}:{exc}")
    return tuple(rejections)


def _collect_space_time_opportunities(
    case: Case,
    nodes: Sequence[_CodeSignNode],
    *,
    step_request: StepRequest | None,
    committed_stage: StageReceipt | None = None,
    memory_receipt: ResidentMemoryReceipt | None = None,
) -> list[CoDesignOpportunity]:
    """Build typed ``SpaceTimeTradeoffSpec`` records backed by per-die ``ResidentMemoryReceipt``."""
    out: list[CoDesignOpportunity] = []
    receipt = _resolve_memory_receipt(case, step_request, memory_receipt=memory_receipt)
    dies = receipt.dies
    plans = case.model.layer_plans
    linear_plans = [lp for lp in plans if lp.attention.lower() in LINEAR_ATTENTION_KINDS]
    recover_us = sum(
        _node_exposed_us(n) * _node_repeat(n)
        for n in nodes
        if _is_recover_ssm_commit_node(n)
    )
    if linear_plans and runtime_recover_ssm(case.runtime):
        k_buckets_by_rep, title_b, title_k = _resolve_recover_ssm_k_buckets_by_replica(
            case, step_request,
        )
        if k_buckets_by_rep:
            delta_map, fallback_delta = _recover_ssm_physical_delta_by_die(
                case, step_request, k_buckets_by_rep, receipt,
            )

            def _ring_die_delta(die: DieResidentReceipt) -> int:
                if not delta_map:
                    return 0
                exact = delta_map.get((int(die.replica), int(die.stage), int(die.rank)))
                if exact is not None:
                    return exact
                return delta_map.get((int(die.replica), int(die.stage), -1), 0)

            delta_b, headroom_b, hbm_ok = _evaluate_per_die_space_time_hbm(
                dies, _ring_die_delta, fallback_delta,
            )
            replayed = _snapshot_ring_delta_ms(case, step_request, committed_stage) if recover_us > 0 else None
            delta_step_ms, replay_fits = replayed if replayed is not None else (0.0, False)
            sla_ok = replay_fits and _is_sla_feasible(case, step_request, committed_stage, delta_step_ms)
            timing_evidence = ("snapshot_ring_origin_receipt",) if replayed is not None else ()
            direction: Literal["space_for_time", "time_for_space"] = (
                "space_for_time" if delta_b >= 0 else "time_for_space"
            )
            out.append(CoDesignOpportunity(
                opportunity_id="space_time_recover_ssm_snapshot_ring",
                kind="space_time_tradeoff",
                track="framework",
                readiness="proposed_pr",
                title=f"RecoverSSM Snapshot Ring [B={title_b}, K+1={title_k + 1}] vs {len(linear_plans)}-Layer Recompute",
                evidence_refs=("ResidentMemoryLedger", "recover_ssm_snapshot_ring_breakdown", *timing_evidence),
                space_time=Slot.of(SpaceTimeTradeoffSpec(
                    direction=direction,
                    mechanism="recover_ssm_snapshot_ring",
                    delta_hbm_bytes=delta_b,
                    free_hbm_headroom_bytes=headroom_b,
                    delta_step_ms=delta_step_ms,
                    delta_concurrency_per_dp=0,
                    delta_tps_per_die=0.0,
                    feasible_under_hbm_and_sla=bool(hbm_ok and sla_ok),
                )),
            ))

    mla_deltas_by_layer: dict[int, int] = {}
    mla_eligible_plans: list[LayerPlan] = []
    for lp in plans:
        layer_delta = _mla_absorbed_layer_delta_bytes(case, lp)
        if layer_delta is not None:
            mla_eligible_plans.append(lp)
            mla_deltas_by_layer[int(lp.index)] = layer_delta
    if mla_eligible_plans:
        mla_stage_deltas = _stage_bytes_by_pp(
            case, mla_eligible_plans, lambda lp: mla_deltas_by_layer[int(lp.index)],
        )
        delta_mla, headroom_mla, hbm_mla_ok = _evaluate_per_die_space_time_hbm(
            dies,
            lambda d: mla_stage_deltas[int(d.stage)] if 0 <= int(d.stage) < len(mla_stage_deltas) else 0,
            max(mla_stage_deltas, default=0),
        )
        sla_mla_ok = _is_sla_feasible(case, step_request, committed_stage, 0.0)
        out.append(CoDesignOpportunity(
            opportunity_id="space_time_absorbed_kv_projection",
            kind="space_time_tradeoff",
            track="framework",
            readiness="shipping",
            title=f"Absorbed MLA Projection Weights vs Factorized ({len(mla_eligible_plans)} MLA Layers)",
            evidence_refs=("ResidentMemoryLedger", "layer_weight_terms"),
            space_time=Slot.of(SpaceTimeTradeoffSpec(
                direction="space_for_time",
                mechanism="absorbed_kv_projection",
                delta_hbm_bytes=delta_mla,
                free_hbm_headroom_bytes=headroom_mla,
                delta_step_ms=0.0,
                delta_concurrency_per_dp=0,
                delta_tps_per_die=0.0,
                feasible_under_hbm_and_sla=bool(hbm_mla_ok and sla_mla_ok),
            )),
        ))

    kda_deltas_by_layer: dict[int, int] = {}
    kda_eligible_plans: list[LayerPlan] = []
    for lp in plans:
        layer_delta = _kda_composed_f_layer_delta_bytes(case, lp)
        if layer_delta is not None:
            kda_eligible_plans.append(lp)
            kda_deltas_by_layer[int(lp.index)] = layer_delta
    if kda_eligible_plans:
        kda_stage_deltas = _stage_bytes_by_pp(
            case,
            kda_eligible_plans,
            lambda lp: kda_deltas_by_layer[int(lp.index)],
        )
        delta_kda, headroom_kda, hbm_kda_ok = _evaluate_per_die_space_time_hbm(
            dies,
            lambda d: kda_stage_deltas[int(d.stage)] if 0 <= int(d.stage) < len(kda_stage_deltas) else 0,
            max(kda_stage_deltas, default=0),
        )
        sla_kda_ok = _is_sla_feasible(case, step_request, committed_stage, 0.0)
        kda_rejections = _kda_shipping_rejections(case, kda_eligible_plans)
        kda_shipping = not kda_rejections
        kda_track: Literal["framework", "kernel_new"] = "framework" if kda_shipping else "kernel_new"
        kda_readiness: Literal["shipping", "synthesized_target"] = (
            "shipping" if kda_shipping else "synthesized_target"
        )
        out.append(CoDesignOpportunity(
            opportunity_id="space_time_prepared_weight_materialization",
            kind="space_time_tradeoff",
            track=kda_track,
            readiness=kda_readiness,
            title=f"Prepared Materialized F = F_b @ F_a vs Factorized ({len(kda_eligible_plans)} KDA Layers)",
            evidence_refs=("ResidentMemoryLedger", "layer_weight_terms", *kda_rejections),
            space_time=Slot.of(SpaceTimeTradeoffSpec(
                direction="space_for_time",
                mechanism="prepared_weight_materialization",
                delta_hbm_bytes=delta_kda,
                free_hbm_headroom_bytes=headroom_kda,
                delta_step_ms=0.0,
                delta_concurrency_per_dp=0,
                delta_tps_per_die=0.0,
                feasible_under_hbm_and_sla=bool(hbm_kda_ok and sla_kda_ok),
            )),
        ))
    return out


def _layer_from_op_id(op_id: str) -> int | None:
    return next((int(token[1:]) for token in op_id.split(".") if token.startswith("l") and token[1:].isdigit()), None)


def _is_engram_rh2d_node(node: _CodeSignNode) -> bool:
    return (
        node.family.lower() == "engram_rh2d"
        or node.recipe.lower() in _ENGRAM_RH2D_RECIPES
        or (isinstance(node, _ReceiptOpView) and node.h2d_bytes > 0)
    )


def _node_interval_ms(node: _CodeSignNode) -> tuple[float, float] | None:
    if isinstance(node, _ReceiptOpView) and node.end_ms > node.start_ms:
        return node.start_ms, node.end_ms
    return None


def _interval_union_ms(intervals: Sequence[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    cur_lo, cur_hi = ordered[0]
    total = 0.0
    for lo, hi in ordered[1:]:
        if lo <= cur_hi:
            if hi > cur_hi:
                cur_hi = hi
        else:
            total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    return total + (cur_hi - cur_lo)


def _compute_engram_hide_window_by_replica(
    nodes: Sequence[_CodeSignNode],
    engram_nodes: Sequence[_CodeSignNode],
    first_k: int,
) -> dict[int, float]:
    """Intersect eligible compute intervals with ``[prefetch_ready, consumer_start]`` per replica."""
    engram_ids = {id(n) for n in engram_nodes}
    by_rep: dict[int, list[_ReceiptOpView]] = {}
    for n in nodes:
        if isinstance(n, _ReceiptOpView):
            by_rep.setdefault(n.replica, []).append(n)
    timed_hides: dict[int, float] = {}
    for rep, rep_nodes in by_rep.items():
        rep_engram = [n for n in rep_nodes if id(n) in engram_ids]
        rep_rh2d = [n for n in rep_engram if _is_engram_rh2d_node(n)]
        rep_cons = [n for n in rep_engram if not _is_engram_rh2d_node(n)] or rep_engram
        cons_starts = [
            n.start_ms for n in rep_cons
            if n.start_ms >= 0 and (_node_interval_ms(n) is not None or n.start_ms > 0)
        ]
        if not cons_starts:
            cons_starts = [
                n.end_ms for n in rep_rh2d if n.end_ms > 0
            ]
        if not cons_starts:
            continue
        win_end = min(cons_starts)
        if rep_rh2d:
            rh2d_ready = [
                n.ready_ms for n in rep_rh2d if n.ready_ms is not None and n.ready_ms >= 0
            ]
            rh2d_starts = [
                n.start_ms for n in rep_rh2d
                if n.start_ms >= 0 and (_node_interval_ms(n) is not None or n.start_ms > 0)
            ]
            win_start = min(rh2d_ready) if rh2d_ready else (min(rh2d_starts) if rh2d_starts else 0.0)
        else:
            win_start = 0.0
        if win_end <= win_start:
            timed_hides[rep] = 0.0
            continue
        clipped: list[tuple[float, float]] = []
        for n in rep_nodes:
            if id(n) in engram_ids:
                continue
            lyr = n.layer
            if lyr is not None and lyr >= first_k:
                continue
            span = _node_interval_ms(n)
            if span is None:
                continue
            lo = max(span[0], win_start)
            hi = min(span[1], win_end)
            if hi > lo:
                clipped.append((lo, hi))
        timed_hides[rep] = max(0.0, _interval_union_ms(clipped))
    return timed_hides


def _compute_engram_hide_window_ms(
    nodes: Sequence[_CodeSignNode],
    engram_nodes: Sequence[_CodeSignNode],
    first_k: int,
) -> float:
    """Intersect eligible compute intervals with ``[prefetch_ready, consumer_start]`` per occurrence."""
    timed_hides = _compute_engram_hide_window_by_replica(nodes, engram_nodes, first_k)
    if timed_hides:
        return max(0.0, min(timed_hides.values()))
    engram_ids = {id(n) for n in engram_nodes}
    hide_us = 0.0
    for node in nodes:
        if id(node) in engram_ids:
            continue
        lyr = node.layer
        if lyr is not None and 0 <= lyr < first_k:
            hide_us += _node_exposed_us(node) * _node_repeat(node)
    return max(0.0, hide_us / 1000.0)


@dataclass(frozen=True, slots=True)
class _H2dTransferEvent:
    replica: int
    stage: int
    rank: int
    payload_bytes: float
    interval_ms: tuple[float, float] | None
    repeat_count: int = 1


def _project_step_engram_transfers(
    case: Case,
    step_request: StepRequest | None,
) -> list[_H2dTransferEvent]:
    """Lower the proposed host-offload case and read its explicit transfer work."""
    if step_request is None or not case.model.engram.present or not case.model.engram.value.tables:
        raise ModelingError("codesign_engram_h2d_geometry_required")
    offload_case = replace(case, runtime=replace(case.runtime, engram_cpu_offload=True))
    placement = offload_case.machine.validate_placement(offload_case.runtime.parallel)
    spine = CanonicalOriginSpine(offload_case)
    scenario, quant, lowering = resolve_step_contracts(offload_case, step_request)
    lowered = spine.lower(
        offload_case, LoweringRequest(step=Slot.of(step_request)), scenario_contract=scenario,
        runtime_quant_plan=quant, stack_lowering_plan=lowering,
    )
    events = [
        event
        for entry in lowered.graph.executable
        for op in entry.ops if _is_engram_rh2d_node(op)
        for event in _engram_occurrence_events(case, op, entry.replica, op.stage, placement)
    ]
    if not events:
        raise ModelingError("codesign_engram_h2d_obligations_required")
    return events


def _engram_occurrence_events(
    case: Case,
    node: _CodeSignNode,
    replica: int,
    stage: int,
    placement: PhysicalRankMap,
    explicit_rank: int | None = None,
) -> list[_H2dTransferEvent]:
    payload = _node_engram_h2d_payload_bytes(node)
    ranks = placement.stage_ranks(replica, stage)
    if not ranks or (explicit_rank is not None and explicit_rank not in ranks):
        raise ModelingError(f"codesign_engram_placement_invalid:{replica}:{stage}:{explicit_rank}")
    interval = _node_interval_ms(node)
    repeat = _node_repeat(node)
    if explicit_rank is not None:
        return [_H2dTransferEvent(replica, stage, explicit_rank, payload, interval, repeat)]

    config = case.model.engram.value if case.model.engram.present else None
    tp = placement.parallel.tp
    if config is not None and is_ple_engram(config) and tp > 1:
        spec = node.spec if isinstance(node, _ReceiptOpView) else node
        lookups = spec.execution.token_work.lookups.value_or(0) if spec is not None else 0
        if lookups <= 0:
            raise ModelingError("codesign_ple_lookup_obligations_required")
        row_bytes = _ple_row_bytes(config.width, ple_lookup_format(case.model, Slot.of(case.runtime)))
        hits, remainder = divmod(lookups, tp)
        if payload != (hits + bool(remainder)) * row_bytes:
            raise ModelingError("codesign_ple_lookup_payload_mismatch")
        return [
            _H2dTransferEvent(replica, stage, int(rank), float(local_hits * row_bytes), interval, repeat)
            for lane, rank in enumerate(ranks)
            if (local_hits := hits + (lane % tp < remainder)) > 0
        ]
    return [_H2dTransferEvent(replica, stage, int(rank), payload, interval, repeat) for rank in ranks]


def _extract_engram_h2d_events(
    case: Case,
    engram_nodes: Sequence[_CodeSignNode],
    *,
    step_request: StepRequest | None,
) -> list[_H2dTransferEvent]:
    """Use witnessed DMA work from the step or lower the explicit offload scenario."""
    selected = tuple(node for node in engram_nodes if _is_engram_rh2d_node(node))
    if not selected:
        return _project_step_engram_transfers(case, step_request)

    placement = case.machine.validate_placement(case.runtime.parallel)
    events: list[_H2dTransferEvent] = []
    for node in selected:
        replica = _node_replica(node)
        rank = node.rank if isinstance(node, _ReceiptOpView) else None
        events.extend(_engram_occurrence_events(case, node, replica, node.stage, placement, rank))
    return events


def _waterfill_rc_rates(solo_by_die: Mapping[int, float], rc_bps: float | None) -> dict[int, float]:
    """Max-min fair per-die H2D rates bounded by each die's solo port and shared RC ceiling."""
    if rc_bps is None or rc_bps <= 0.0 or sum(solo_by_die.values()) <= rc_bps:
        return dict(solo_by_die)
    assigned: dict[int, float] = {}
    remaining = dict(solo_by_die)
    budget = float(rc_bps)
    while remaining:
        share = budget / float(len(remaining))
        capped = {dr: rate for dr, rate in remaining.items() if rate <= share}
        if not capped:
            for dr in remaining:
                assigned[dr] = share
            break
        for dr, rate in capped.items():
            assigned[dr] = rate
            budget -= rate
            del remaining[dr]
    return assigned


@dataclass(slots=True)
class _PhysicalDmaTask:
    release_ms: float
    payload_bytes: float
    startup_ms: float
    solo_bpms: float
    rc_key: tuple[int, str, str]
    replica: int
    seq_idx: int


def _simulate_engram_h2d_transfers(
    case: Case,
    events: Sequence[_H2dTransferEvent],
    *,
    primitive_table: PrimitiveTable | None,
) -> tuple[float, dict[int, float]]:
    """Simulate concurrent physical-die & shared-RC H2D DMA with exact release, startup, and water-filling."""
    if not events:
        return 0.0, {}
    placement = case.machine.validate_placement(case.runtime.parallel)
    params_cache: dict[int, tuple[float, float, float | None]] = {}

    queues: dict[int, list[_PhysicalDmaTask]] = {}
    rc_ceilings_bpms: dict[tuple[int, str, str], float] = {}
    rep_min_release: dict[int, float] = {}
    seq_counter = 0
    for ev in events:
        release_ms = float(ev.interval_ms[0]) if ev.interval_ms is not None else 0.0
        ranks = placement.stage_ranks(ev.replica, ev.stage)
        if ev.rank not in ranks:
            raise ModelingError(f"codesign_engram_placement_invalid:{ev.replica}:{ev.stage}:{ev.rank}")
        if not math.isfinite(ev.payload_bytes) or ev.payload_bytes <= 0.0:
            raise ModelingError(f"codesign_engram_h2d_payload_required:{ev.rank}")
        dr = ev.rank
        die = placement.die_for_rank(dr)
        if dr not in params_cache:
            params_cache[dr] = _resolve_host_h2d_params(case, primitive_table, die=die)
        solo_bps, startup_ns, rc_bps = params_cache[dr]
        rc_key = (
            die.node,
            die.root_complex_id or _DEFAULT_ROOT_COMPLEX_ID,
            "h2d",
        )
        if rc_bps is not None and rc_bps > 0.0:
            rc_bpms = rc_bps / 1000.0
            prev_rc = rc_ceilings_bpms.get(rc_key)
            if prev_rc is None or rc_bpms < prev_rc:
                rc_ceilings_bpms[rc_key] = rc_bpms
        for _ in range(max(1, int(ev.repeat_count))):
            queues.setdefault(dr, []).append(_PhysicalDmaTask(
                release_ms=release_ms,
                payload_bytes=ev.payload_bytes,
                startup_ms=startup_ns / 1_000_000.0,
                solo_bpms=solo_bps / 1000.0,
                rc_key=rc_key,
                replica=int(ev.replica),
                seq_idx=seq_counter,
            ))
            seq_counter += 1
        prev_rel = rep_min_release.get(int(ev.replica))
        if prev_rel is None or release_ms < prev_rel:
            rep_min_release[int(ev.replica)] = release_ms

    if not queues:
        return 0.0, {}
    for dr in queues:
        queues[dr].sort(key=lambda t: (t.release_ms, t.seq_idx))

    overall_start = min(t[0].release_ms for t in queues.values())
    now = overall_start
    startup_state: dict[int, tuple[float, _PhysicalDmaTask]] = {}
    active_state: dict[int, tuple[float, _PhysicalDmaTask]] = {}
    rep_max_finish: dict[int, float] = {}
    overall_finish = overall_start

    while any(queues.values()) or startup_state or active_state:
        tol_now = 1e-12 * max(1.0, abs(now))
        for dr, q in queues.items():
            if dr not in startup_state and dr not in active_state and q and q[0].release_ms <= now + tol_now:
                task = q.pop(0)
                if task.startup_ms > 0.0:
                    startup_state[dr] = (now + task.startup_ms, task)
                else:
                    active_state[dr] = (task.payload_bytes, task)
        for dr in [k for k, (t_end, _) in startup_state.items() if t_end <= now + tol_now]:
            _, task = startup_state.pop(dr)
            active_state[dr] = (task.payload_bytes, task)

        rates_bpms: dict[int, float] = {}
        by_rc: dict[tuple[int, str, str], dict[int, float]] = {}
        for dr, (_, task) in active_state.items():
            by_rc.setdefault(task.rc_key, {})[dr] = task.solo_bpms
        for rc_key, solo_map in by_rc.items():
            rates_bpms.update(_waterfill_rc_rates(solo_map, rc_ceilings_bpms.get(rc_key)))

        finish_times = {dr: now + rem / rates_bpms[dr] for dr, (rem, _) in active_state.items()}
        candidates: list[float] = []
        for dr, q in queues.items():
            if dr not in startup_state and dr not in active_state and q:
                candidates.append(q[0].release_ms)
        candidates.extend(t_end for t_end, _ in startup_state.values())
        candidates.extend(finish_times.values())
        if not candidates:
            break
        t_next = min(candidates)
        tol_next = 1e-12 * max(1.0, abs(t_next))
        dt = max(0.0, t_next - now)
        for dr in list(active_state):
            rem, task = active_state[dr]
            rem -= rates_bpms[dr] * dt
            if finish_times[dr] <= t_next + tol_next or rem <= max(1e-9, task.payload_bytes * 1e-12):
                del active_state[dr]
                overall_finish = max(overall_finish, t_next)
                prev_fin = rep_max_finish.get(task.replica, rep_min_release[task.replica])
                rep_max_finish[task.replica] = max(prev_fin, t_next)
            else:
                active_state[dr] = (rem, task)
        now = t_next

    by_replica = {
        rep: max(0.0, rep_max_finish.get(rep, start) - start)
        for rep, start in rep_min_release.items()
    }
    return max(0.0, overall_finish - overall_start), by_replica


def _collect_cross_hw_offload_opportunities(
    case: Case,
    nodes: Sequence[_CodeSignNode],
    *,
    primitive_table: PrimitiveTable | None,
    step_request: StepRequest | None = None,
) -> list[CoDesignOpportunity]:
    """Build ``CrossHwOffloadSpec`` for Engram/PLE Host DDR async H2D prefetch vs hide window."""
    plans = case.model.layer_plans
    engram_layers = [int(lp.index) for lp in plans if lp.engram]
    engram_tables = case.model.engram.value.tables if case.model.engram.present else ()
    engram_nodes = [
        n for n in nodes
        if n.family.lower() in _ENGRAM_FAMILIES
        or "engram" in n.op_id.lower()
        or "ple_" in n.op_id.lower()
    ]
    if not engram_layers and not engram_tables and not engram_nodes:
        return []

    first_k = (
        min(engram_layers) if engram_layers
        else (min((int(t.layer_id) for t in engram_tables), default=1) if engram_tables else 1)
    )
    opportunity_id = "cross_hw_engram_ple_host_ddr_prefetch"
    try:
        quant = require_model_quant(case.model)
        table_bytes = int(round(sum(
            term_bytes(term, quant, case.runtime.parallel, case.machine.ranks_per_node)
            for term in engram_table_terms(case.model)
        )))
        if table_bytes <= 0:
            raise ModelingError("codesign_engram_resident_table_bytes_required")
        events = _extract_engram_h2d_events(case, engram_nodes, step_request=step_request)
        overall_transfer_ms, transfer_by_rep = _simulate_engram_h2d_transfers(
            case, events, primitive_table=primitive_table,
        )
    except UnmodeledCapabilityError:
        raise
    except (ModelingError, ValueError) as exc:
        return [CoDesignOpportunity(
            opportunity_id=opportunity_id,
            kind="cross_hw_offload_multistream",
            track="framework",
            readiness="synthesized_target",
            title="Engram/PLE Host DDR Async H2D Prefetch (unsupported)",
            evidence_refs=(f"unsupported:{exc}",),
            cross_hw=Slot.of(CrossHwOffloadSpec("engram_ple_table", "host_ddr", "h2d", 0.0, 0.0, 0.0, 0, 0, 0.0)),
        )]
    hide_by_rep: dict[int, float] = _compute_engram_hide_window_by_replica(nodes, engram_nodes, first_k)
    if transfer_by_rep and hide_by_rep:
        def exposure_at(replica: int) -> tuple[float, float, float, int]:
            transfer = transfer_by_rep[replica]
            hide = hide_by_rep.get(replica, 0.0)
            return max(0.0, transfer - hide), transfer, -hide, -replica

        worst_rep = max(transfer_by_rep, key=exposure_at)
        transfer_ms = transfer_by_rep[worst_rep]
        hide_ms = hide_by_rep.get(worst_rep, 0.0)
    else:
        hide_ms = _compute_engram_hide_window_ms(nodes, engram_nodes, first_k)
        transfer_ms = overall_transfer_ms

    already_offloaded = case.runtime.engram_cpu_offload
    freed_hbm = 0 if already_offloaded else table_bytes
    net_exposed_ms = max(0.0, transfer_ms - hide_ms)
    return [CoDesignOpportunity(
        opportunity_id=opportunity_id,
        kind="cross_hw_offload_multistream",
        track="framework",
        readiness="shipping",
        title=f"Engram/PLE Host DDR Async H2D Prefetch vs NPU Layers 0..{max(0, first_k - 1)} Hide Window",
        evidence_refs=("P20_host_dma_sync",),
        cross_hw=Slot.of(CrossHwOffloadSpec(
            target_component="engram_ple_table",
            source_tier="host_ddr",
            transfer_engine="h2d",
            compute_hide_window_ms=hide_ms,
            transfer_ms=transfer_ms,
            net_exposed_ms=net_exposed_ms,
            freed_hbm_bytes=int(freed_hbm),
            delta_concurrency_per_dp=0,
            delta_tps_per_die=0.0,
        )),
    )]


def _dual_tier_from_receipt(
    receipt: DualTierLoweringReceipt,
) -> tuple[Slot[float], Slot[float], Slot[str]]:
    simt_gain_ms: Slot[float] = EMPTY_SLOT
    simd_gain_ms: Slot[float] = EMPTY_SLOT
    ub_warn: Slot[str] = EMPTY_SLOT
    predecessor_ns = int(receipt.predecessor_step_ns)
    for outcome in receipt.tier_outcomes:
        if outcome.ub_receipt.present and outcome.ub_receipt.value.ub_wall_warning and not ub_warn.present:
            ub_warn = Slot.of(outcome.ub_receipt.value.ub_wall_warning)
        if outcome.tier_kind == "tilelang_simt":
            if outcome.admitted and outcome.step_ns.present:
                simt_gain_ms = Slot.of(float(predecessor_ns - outcome.step_ns.value) / 1_000_000.0)
            else:
                simt_gain_ms = EMPTY_SLOT
        elif outcome.tier_kind in {"tilelang_simd", "ascendc", "catlass"} and outcome.admitted and outcome.step_ns.present:
            cand = float(predecessor_ns - outcome.step_ns.value) / 1_000_000.0
            simd_gain_ms = Slot.of(max(simd_gain_ms.value_or(cand), cand))
    return simt_gain_ms, simd_gain_ms, ub_warn


def _classify_spec_readiness(
    spec: KernelSynthesisSpec,
    region: FuseRegion | None,
) -> tuple[Literal["framework", "kernel_new"], Literal["shipping", "proposed_pr", "synthesized_target"]]:
    if region is not None and region.abi_verdict is not None:
        status = region.abi_verdict.status
        if status == "admitted_shipping":
            return "framework", "shipping"
        if status == "admitted_proposed_pr":
            return "framework", "proposed_pr"
        return "kernel_new", "synthesized_target"
    if spec.abi_tier == "K1_shipping" and spec.binding_state == "bound_implementation":
        return "framework", "shipping"
    if spec.abi_tier == "K1_proposed_pr" and spec.binding_state == "bound_implementation":
        return "framework", "proposed_pr"
    return "kernel_new", "synthesized_target"


@dataclass(frozen=True, slots=True)
class _ReceiptOpView:
    op_id: str
    family: str
    recipe: str
    exposed_dur_us: float
    vector_ops: float
    layer: int | None
    replica: int
    ready_ms: float | None
    start_ms: float
    end_ms: float
    h2d_bytes: float
    stage: int
    rank: int | None
    spec: OpSpec | None
    repeat_count: int = 1


_CodeSignNode: TypeAlias = OpSpec | _ReceiptOpView


def _region_vector_ops(spec: KernelSynthesisSpec, nodes: Sequence[_CodeSignNode]) -> float:
    """Sum member work per placed rank and use the busiest rank for the tier estimate."""
    members = set(spec.constituent_op_ids)
    if not members:
        return 0.0
    seen: set[str] = set()
    totals: dict[tuple[int | None, int | None], float] = defaultdict(float)
    for node in nodes:
        if node.op_id not in members:
            continue
        rank = node.rank if isinstance(node, _ReceiptOpView) else None
        vector_ops = node.vector_ops
        if not math.isfinite(vector_ops) or vector_ops < _MIN_VECTOR_OPS:
            raise ModelingError(f"codesign_region_vector_work_invalid:{spec.spec_id}:{node.op_id}")
        seen.add(node.op_id)
        totals[(_node_replica(node), rank)] += vector_ops * _node_repeat(node)
    if missing := members - seen:
        raise ModelingError(f"codesign_region_vector_work_missing:{spec.spec_id}:{','.join(sorted(missing))}")
    return max(totals.values())


def _committed_stage(step_receipt: EngineStepReceipt | None) -> StageReceipt | None:
    if step_receipt is None:
        return None
    for stage in reversed(step_receipt.stages):
        if stage.status == "committed":
            return stage
    return None


def _nodes_from_stage(committed: StageReceipt | None) -> tuple[_ReceiptOpView, ...]:
    if committed is None or not committed.step_eval.present:
        return ()
    exposed_map = dict(committed.exposed_ns_by_occ)
    out: list[_ReceiptOpView] = []
    for row in committed.step_eval.value.operators:
        occ = row.occurrence
        rank = occ.rank.value if occ.rank.present else None
        occ_key = f"r{occ.replica}.p{occ.stage}.d{rank if rank is not None else -1}:{occ.op_id}"
        exp_ns = exposed_map.get(occ_key, exposed_map.get(occ.op_id))
        spec = row.op_spec.value if row.op_spec.present else None
        out.append(_ReceiptOpView(
            op_id=occ.op_id,
            family=row.family,
            recipe=row.implementation,
            exposed_dur_us=exp_ns / NS_PER_US if exp_ns is not None else 0.0,
            layer=spec.layer if spec is not None else _layer_from_op_id(occ.op_id),
            replica=occ.replica,
            ready_ms=row.ready_ms.value if row.ready_ms.status == "present" else None,
            start_ms=row.start_ms.value if row.start_ms.status == "present" else 0.0,
            end_ms=row.end_ms.value if row.end_ms.status == "present" else 0.0,
            vector_ops=sum(w.amount for w in row.work if w.unit == "op"),
            h2d_bytes=sum(w.amount for w in row.work if w.unit == "bytes" and "h2d" in w.resource.lower()),
            stage=occ.stage,
            rank=rank,
            spec=spec,
        ))
    return tuple(out)


def _memory_receipt_from_step(step_receipt: EngineStepReceipt | None) -> ResidentMemoryReceipt | None:
    if step_receipt is not None:
        for stage in reversed(step_receipt.stages):
            if stage.status == "committed" and stage.memory_receipt.present:
                return stage.memory_receipt.value
    return None


def collect_codesign_opportunities(
    case: Case,
    nodes: Sequence[_CodeSignNode] = (),
    specs: Sequence[KernelSynthesisSpec] = (),
    tiler_opps: Sequence[CoDesignOpportunity] = (),
    *,
    primitive_table: PrimitiveTable | None = None,
    step_request: StepRequest | None = None,
    step_receipt: EngineStepReceipt | None = None,
    memory_receipt: ResidentMemoryReceipt | None = None,
    fuse_regions: Sequence[FuseRegion] = (),
    dual_tier_receipts: Sequence[DualTierLoweringReceipt] = (),
) -> tuple[CoDesignOpportunity, ...]:
    """Assemble typed ``MegaFusionBound``, ``SpaceTimeTradeoffSpec`` & ``CrossHwOffloadSpec`` records."""
    committed = _committed_stage(step_receipt)
    eff_step_request = step_request
    if eff_step_request is None and committed is not None and committed.step_eval.present:
        eff_step_request = committed.step_eval.value.request
    eff_nodes = tuple(nodes) if nodes else _nodes_from_stage(committed)
    eff_mem = memory_receipt if memory_receipt is not None else _memory_receipt_from_step(step_receipt)
    die = case.machine.dies[0]
    datapath = datapath_for_die(die)
    sku = die.sku or case.machine.sku
    default_cube_dtype = case.model.compute_dtype.strip()

    region_by_members: dict[tuple[str, ...], FuseRegion] = {
        tuple(ref.id for ref in reg.members): reg for reg in fuse_regions
    }
    receipt_by_region: dict[str, DualTierLoweringReceipt] = {
        rec.region_id: rec for rec in dual_tier_receipts
    }

    opps: list[CoDesignOpportunity] = []
    for spec in specs:
        if not spec.sram_verified or len(spec.constituent_op_ids) < MIN_FUSE_MEMBERS:
            continue
        exposed_us = spec.exposed_before_us.value_or(spec.before_us)
        before_ms = max(0.0, float(exposed_us) / 1000.0)
        tiled_ms = max(0.0, float(spec.target_us) / 1000.0)
        l_star_ms = max(0.0, float(spec.l_star_us) / 1000.0)
        ub_live = max(0, int(spec.ub_peak_bytes))
        ub_cap = max(0, int(spec.ub_budget_bytes))
        has_cube = AlgebraicTrait.BILINEAR_MATMUL.value in spec.constituent_traits
        matched_receipt = receipt_by_region.get(spec.spec_id)
        if matched_receipt is not None:
            simt_gain_ms, simd_gain_ms, ub_warn = _dual_tier_from_receipt(matched_receipt)
        elif spec.status_tag == "verified_replay":
            simt_gain_ms, simd_gain_ms, ub_warn = EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT
        else:
            # A 950PR projection requires a SKU-specific TileLang calibration.
            # The architecture-level resolver currently only provides the DT table.
            if sku in _950PR_SKUS:
                raise _missing_calibration(sku, "TileLang")
            vector_ops = _region_vector_ops(spec, eff_nodes)
            has_aiv = bool(vector_ops) or not has_cube or any(
                t != AlgebraicTrait.BILINEAR_MATMUL.value for t in spec.constituent_traits
            )
            cube_dt = default_cube_dtype if has_cube else ""
            simt_gain_ms, simd_gain_ms, ub_warn = resolve_tilelang_dual_tier_bounds(
                calibration_source=SEALED_TILELANG_CALIBRATION,
                datapath=datapath,
                before_ms=before_ms,
                l_star_ms=l_star_ms,
                tiled_ms=tiled_ms,
                ub_live_bytes=ub_live,
                has_cube=has_cube,
                has_aiv=has_aiv,
                cube_dtype=cube_dt,
                vector_ops=vector_ops,
                is_vector_or_norm_region=has_aiv,
            )
        matched_region = region_by_members.get(tuple(spec.constituent_op_ids))
        track, readiness = _classify_spec_readiness(spec, matched_region)
        opps.append(CoDesignOpportunity(
            opportunity_id=f"mega_{spec.spec_id}",
            kind="mega_fusion",
            track=track,
            readiness=readiness,
            title=f"{spec.kernel_name} ({spec.suggested_backend})",
            evidence_refs=tuple(spec.constituent_op_ids),
            mega_fusion=Slot.of(MegaFusionBound(
                region_op_ids=tuple(spec.constituent_op_ids),
                exposed_before_ms=before_ms,
                boundary_lower_bound_ms=l_star_ms,
                tiled_engine_ms=tiled_ms,
                gain_ceiling_ms=before_ms - l_star_ms,
                gain_expected_ms=before_ms - tiled_ms,
                eliminated_gm_bytes=max(0, int(spec.elided_hbm_bytes)),
                ub_live_bytes=ub_live,
                ub_capacity_bytes=ub_cap,
                requires_unabsorbed_split_cost_check=True,
                tilelang_simt_gain_ms=simt_gain_ms,
                tilelang_simd_or_ascendc_gain_ms=simd_gain_ms,
                ub_wall_warning=ub_warn if ub_warn.value_or("") else spec.ub_wall_warning,
            )),
        ))

    opps.extend(tiler_opps)
    opps.extend(_collect_space_time_opportunities(
        case,
        eff_nodes,
        step_request=eff_step_request,
        committed_stage=committed,
        memory_receipt=eff_mem,
    ))
    opps.extend(_collect_cross_hw_offload_opportunities(
        case,
        eff_nodes,
        primitive_table=primitive_table,
        step_request=eff_step_request,
    ))
    return tuple(opps)


def kernel_synthesis_specs(
    before: StepEvaluation, after: StepEvaluation, proposals: Sequence[OptimizationProposal],
) -> tuple[KernelSynthesisSpec, ...]:
    """Project synthesis evidence from selected physical occurrences and their source operations."""
    by_site = {(row.occurrence.replica, row.occurrence.stage, row.occurrence.rank, row.occurrence.op_id): row
               for row in before.operators if isinstance(row, OriginStepRow)}
    evaluated = {row.occurrence: row for row in after.operators if isinstance(row, OriginStepRow)}
    proofs = {
        frozenset(row.replaces_op_ids): row.feasibility for row in proposals
        if row.status == "committed" and row.feasibility is not None
    }
    whole_blocks: defaultdict[str, list[tuple[frozenset[str], MegaKernelFeasibilityProof]]] = defaultdict(list)
    for proposal in proposals:
        if proposal.status == "committed" and proposal.feasibility is not None and (
            proposal.tier == "l5_ultimate_mega_kernel"
        ):
            member_ids = frozenset(proposal.replaces_op_ids)
            for member in member_ids:
                whole_blocks[member].append((member_ids, proposal.feasibility))
    specs = []
    for pipeline in after.pipelines:
        members = pipeline.absorbed_source_op_ids
        member_ids = frozenset(members)
        proof = proofs.get(member_ids)
        if proof is None and members:
            proof = next((item for block, item in whole_blocks[members[0]] if member_ids <= block), None)
        if proof is None or not proof.pipeline_sram_fits:
            continue
        row = evaluated.get(pipeline.owner)
        if row is None:
            continue
        leaf = row.evaluated_kernel
        original = tuple(
            prior for member in members
            if (prior := by_site.get((pipeline.owner.replica, pipeline.owner.stage, pipeline.owner.rank, member))) is not None
        )
        if len(original) != len(members):
            continue
        total_ns = max(item.evaluated_kernel.end_ns for item in original) - min(
            item.evaluated_kernel.start_ns for item in original
        )
        total_us = total_ns / NS_PER_US
        baseline_hbm = sum(round(item.evaluated_kernel.hbm_total_bytes) for item in original)
        l0 = tuple((peak, budget) for pool, peak, budget in proof.pool_peaks if pool.startswith("l0"))
        specs.append(KernelSynthesisSpec(
            spec_id=pipeline.owner.op_id, kernel_name=pipeline.family, abi_tier="K3",
            suggested_backend=pipeline.implementation, status_tag="verified_replay", opt_pillar="fusion",
            constituent_op_ids=members,
            constituent_traits=tuple(
                classify_op_traits(item.op_spec.value).trait.value for item in original if item.op_spec.present
            ),
            symbolic_equations=(), input_tensors=tuple(port.port_name for port in row.physical_kernel.input_ports),
            output_tensors=tuple(port.port_name for port in row.physical_kernel.output_ports),
            elided_intermediates=(), elided_hbm_bytes=max(0, baseline_hbm - round(leaf.hbm_total_bytes)),
            tile_algorithm="placed", tile_shape=str(row.shape), ub_precision_mode=row.dtype,
            ub_peak_bytes=proof.ub_peak_bytes, ub_budget_bytes=proof.ub_budget_bytes,
            l1_peak_bytes=proof.l1_peak_bytes, l1_budget_bytes=proof.l1_budget_bytes,
            l0_peak_bytes=max((peak for peak, _ in l0), default=0),
            l0_budget_bytes=max((budget for _, budget in l0), default=0),
            sram_verified=True, l_star_us=leaf.l_star_us, before_us=total_us, target_us=leaf.duration_us,
            target_attainment_pct=100 * leaf.l_star_us / leaf.duration_us if leaf.duration_us else 0.0,
            binding_state="bound_implementation",
        ))
    return tuple(specs)
