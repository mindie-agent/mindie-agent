# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify deployment and KPI projections against their originating simulator receipts."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

from mindie_agent.contracts.diagnostic import OnboardingGapLedger
from mindie_agent.contracts.stage_e_admission import ProvenanceTier, StackReleasePin
from mindie_agent.sim.catalog.hardware_family import NS_PER_US
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt, StepSummaryMetrics
from mindie_agent.sim.ir.total_values import Metric
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonValue,
    is_wire_null,
)
from mindie_agent.sim.schema.report import (
    NS_PER_MS,
    ExportBundle,
    ServingPlanReceipt,
    StepKpiReceipt,
)
from mindie_agent.sim.schema.stack_contracts import validate_admission_commitment
from mindie_agent.sim.schema.step import NS_PER_SECOND

from .bundle import ExportBundle as SurfaceBundle
from .public_view import (
    ExportContractError,
    require_modeling_source,
    require_step_kpis,
)


def _metric_value(metric: Metric[float]) -> float | None:
    return metric.value if metric.status == "present" else None


class TamperedSurfaceProjectionError(ModelingError):
    """A reported metric or winner disagrees with its evaluated evidence."""


@dataclass(frozen=True, slots=True)
class SurfaceMetrics:
    winner_origin_sha256: str
    physical_plan_sha256: str
    step_span_ns: int
    step_ms: float
    goodput_cluster_tps: float
    throughput_per_die_tokens_per_s: float


def project_surface_metrics(receipts: tuple[EvaluatedOriginReceipt, ...]) -> SurfaceMetrics:
    """Project the fastest sealed step with a physical-plan digest tie break."""
    if not receipts:
        raise TamperedSurfaceProjectionError("surface_projection_requires_evaluated_receipts")

    def winner_key(receipt: EvaluatedOriginReceipt) -> tuple[int, str]:
        return receipt.summary.step_span_ns, receipt.physical_plan_sha256

    winner = min(receipts, key=winner_key)
    summary = winner.summary
    ns = summary.step_span_ns
    cluster = summary.effective_tokens_per_step / (ns / NS_PER_SECOND) if ns else 0.0
    per_die = cluster / summary.allocated_dies if summary.allocated_dies else 0.0
    return SurfaceMetrics(winner.receipt_sha256, winner.physical_plan_sha256, ns, ns / NS_PER_MS, cluster, per_die)


@runtime_checkable
class _SurfaceEvidence(Protocol):
    @property
    def evaluated_origins(self) -> tuple[EvaluatedOriginReceipt, ...]: ...


def surface_evidence(bundle: ExportBundle) -> tuple[EvaluatedOriginReceipt, ...]:
    return bundle.evaluated_origins if isinstance(bundle, _SurfaceEvidence) else ()


def admission_payload(receipt: EvaluatedOriginReceipt) -> dict[str, str]:
    return {
        "provenance_tier": receipt.provenance_tier.value,
        "admission_mode": receipt.admission_mode.value,
        "scope_sha256": receipt.scope_sha256,
        "ledger_sha256": receipt.ledger_sha256,
    }


def validate_export_bundle(bundle: ExportBundle | OnboardingGapLedger) -> ExportBundle:
    if isinstance(bundle, OnboardingGapLedger) or (
        bundle.effective_config.get("provenance_tier") == ProvenanceTier.DIAGNOSTIC_UNSEALED
    ):
        raise ModelingError("diagnostic_unsealed_execution_forbidden")
    evidence = surface_evidence(bundle)
    try:
        require_modeling_source(bundle)
    except ExportContractError as exc:
        raise TamperedSurfaceProjectionError(str(exc)) from exc
    config: dict[str, JsonValue] = dict(bundle.effective_config)
    for receipt in evidence:
        key = receipt.five_tuple_key
        stack = (StackReleasePin.IDEAL_TARGET.value
                 if key.present and key.value.stack_pin_and_cann == StackReleasePin.IDEAL_TARGET.value else "")
        validate_admission_commitment(receipt, stack_id=stack)
    verify_surface_projection(evidence, bundle)
    for receipt in evidence:
        if receipt.receipt_sha256 == bundle.origin_receipt_sha256:
            if bundle.graph_id != receipt.physical_plan_sha256 or bundle.model_name != receipt.five_tuple_key.value.family:
                raise ModelingError("export_receipt_plan_mismatch")
            if bundle.workload_binding_sha256 != receipt.workload_binding_sha256:
                raise ModelingError("export_receipt_workload_mismatch")
            for name, expected in admission_payload(receipt).items():
                if name in config and config[name] != expected:
                    raise ModelingError(f"export_receipt_admission_mismatch:{name}")
                config[name] = expected
    return replace(bundle, effective_config=config) if config != bundle.effective_config else bundle


def _verify_scalar(field: str, actual: JsonValue | None, expected: str | int | float) -> None:
    if isinstance(actual, bool) or actual != expected:
        raise TamperedSurfaceProjectionError(f"surface_projection_mismatch:{field}")


def _require_surface_references(
    receipts: tuple[EvaluatedOriginReceipt, ...], references: Sequence[JsonValue | None],
) -> None:
    verified = {receipt.receipt_sha256 for receipt in receipts}
    if not verified or any(isinstance(ref, str) and ref and ref not in verified for ref in references):
        raise TamperedSurfaceProjectionError("surface_projection_missing_verified_receipts")


def _bundle_references(bundle: ExportBundle) -> tuple[str, ...]:
    if isinstance(bundle, SurfaceBundle):
        return bundle.origin_receipt_sha256, bundle.winner_origin_sha256, bundle.challenger_origin_sha256
    return (bundle.origin_receipt_sha256,)


def _verify_derived_kpis(
    claims: Mapping[str, JsonValue | None], summary: StepSummaryMetrics, cluster: float,
) -> None:
    # A sealed step provides one latency sample for each phase it executed.
    # Its latency is also the percentile when this is the only sample.
    expected = {
        "goodput_tps_per_used_die": cluster / summary.used_dies if summary.used_dies else 0.0,
        "ttft_p95_ms": _metric_value(summary.ttft_ms),
        "tpot_p95_ms": _metric_value(summary.tpot_ms),
    }
    for field, scalar in expected.items():
        actual = claims.get(field)
        if scalar is not None and actual is not None and not is_wire_null(actual):
            _verify_scalar(field, actual, scalar)


def _step_kpi_claims(kpis: StepKpiReceipt) -> dict[str, float | None]:
    return {
        "goodput_tps_per_used_die": _metric_value(kpis.goodput_tps_per_used_die),
        "ttft_p95_ms": _metric_value(kpis.ttft_p95_ms),
    }


def _verify_plan_projection(
    receipts: tuple[EvaluatedOriginReceipt, ...], plan: ServingPlanReceipt, delivery_bundle: ExportBundle | None,
) -> SurfaceMetrics:
    _require_surface_references(receipts, (plan.winner_origin_sha256, plan.challenger_origin_sha256))
    metrics = project_surface_metrics(receipts)
    _verify_scalar("winner_origin_sha256", plan.winner_origin_sha256, metrics.winner_origin_sha256)
    winner = next(receipt for receipt in receipts if receipt.receipt_sha256 == metrics.winner_origin_sha256)
    cluster = _bundle_cluster(winner, metrics.goodput_cluster_tps, delivery_bundle)
    _verify_derived_kpis(_step_kpi_claims(plan.kpi_receipt), winner.summary, cluster)
    return metrics


def verify_surface_projection(
    receipts: tuple[EvaluatedOriginReceipt, ...],
    row_or_bundle: Mapping[str, JsonValue] | ExportBundle | ServingPlanReceipt,
    *, delivery_bundle: ExportBundle | None = None,
) -> SurfaceMetrics:
    """Reject scalar or winner claims inconsistent with the full receipt set."""
    if isinstance(row_or_bundle, ExportBundle):
        _require_surface_references(receipts, _bundle_references(row_or_bundle))
        return _verify_bundle_projection(receipts, row_or_bundle)
    if isinstance(row_or_bundle, ServingPlanReceipt):
        return _verify_plan_projection(receipts, row_or_bundle, delivery_bundle)
    _require_surface_references(receipts, tuple(row_or_bundle.get(field) for field in (
        "origin_receipt_sha256", "winner_origin_sha256", "receipt_sha256", "challenger_origin_sha256",
    )))
    metrics = project_surface_metrics(receipts)
    winner = next(receipt for receipt in receipts if receipt.receipt_sha256 == metrics.winner_origin_sha256)
    kpi_cluster = _bundle_cluster(winner, metrics.goodput_cluster_tps, delivery_bundle)
    expected: dict[str, str | int | float] = {
        "winner_origin_sha256": metrics.winner_origin_sha256,
        "origin_receipt_sha256": metrics.winner_origin_sha256,
        "receipt_sha256": metrics.winner_origin_sha256,
        "physical_plan_sha256": metrics.physical_plan_sha256,
        "step_span_ns": metrics.step_span_ns,
        "step_span_us": metrics.step_span_ns / NS_PER_US,
        "step_ms": metrics.step_ms,
        "step_latency_ms": metrics.step_ms,
        "goodput_cluster_tps": metrics.goodput_cluster_tps,
        "throughput_tokens_per_s": metrics.goodput_cluster_tps,
        "throughput_per_die_tokens_per_s": metrics.throughput_per_die_tokens_per_s,
        "goodput_tps_per_allocated_die": metrics.throughput_per_die_tokens_per_s,
        "serving_output_tps_per_die": metrics.throughput_per_die_tokens_per_s,
    }
    for field, scalar in expected.items():
        if field in row_or_bundle:
            _verify_scalar(field, row_or_bundle[field], scalar)
    _verify_derived_kpis(row_or_bundle, winner.summary, kpi_cluster)
    nested_kpis = row_or_bundle.get("kpi_receipt")
    if isinstance(nested_kpis, dict):
        _verify_derived_kpis(nested_kpis, winner.summary, kpi_cluster)
    return metrics


def _bundle_cluster(winner: EvaluatedOriginReceipt, cluster: float, bundle: ExportBundle | None) -> float:
    if isinstance(bundle, SurfaceBundle) and bundle.delivery is not None:
        if not winner.memory.fits_hbm:
            return 0.0
        if bundle.phase == "prefill":
            completes = bundle.context_tokens + bundle.tokens_per_seq >= bundle.prompt_tokens
            return cluster / bundle.tokens_per_seq if completes and bundle.scope == "model" and bundle.tokens_per_seq else 0.0
    return cluster


def _verify_bundle_projection(receipts: tuple[EvaluatedOriginReceipt, ...], bundle: ExportBundle) -> SurfaceMetrics:
    metrics = project_surface_metrics(receipts)
    winner = next(receipt for receipt in receipts if receipt.receipt_sha256 == metrics.winner_origin_sha256)
    summary = winner.summary
    cluster = _bundle_cluster(winner, metrics.goodput_cluster_tps, bundle)
    delivery = bundle.delivery if isinstance(bundle, SurfaceBundle) else None
    per_die = cluster / summary.allocated_dies if summary.allocated_dies else 0.0
    _verify_scalar("origin_receipt_sha256", bundle.origin_receipt_sha256, metrics.winner_origin_sha256)
    if isinstance(bundle, SurfaceBundle):
        _verify_scalar("winner_origin_sha256", bundle.winner_origin_sha256, metrics.winner_origin_sha256)
    _verify_scalar("step_span_ns", bundle.step_span_ns, metrics.step_span_ns)
    _verify_scalar("step_span_us", bundle.step_span_us, metrics.step_span_ns / NS_PER_US)
    _verify_scalar("throughput_tokens_per_s", bundle.throughput_tokens_per_s, cluster)
    _verify_scalar("throughput_per_die_tokens_per_s", bundle.throughput_per_die_tokens_per_s, per_die)
    if bundle.kpi_receipt.present:
        kpis = require_step_kpis(bundle)
        _verify_scalar("kpi.step_span_ns", kpis.step_span_ns, metrics.step_span_ns)
        _verify_scalar("kpi.allocated_dies", kpis.allocated_dies, summary.allocated_dies)
        _verify_scalar("kpi.used_dies", kpis.used_dies, summary.used_dies)
        _verify_scalar("kpi.step_latency_ms", _metric_value(kpis.step_latency_ms), metrics.step_ms)
        _verify_scalar("goodput_cluster_tps", _metric_value(kpis.goodput_cluster_tps), cluster)
        _verify_derived_kpis(_step_kpi_claims(kpis), summary, cluster)
        if summary.allocated_dies:
            _verify_scalar("goodput_tps_per_allocated_die", _metric_value(kpis.goodput_tps_per_allocated_die), per_die)
    if delivery is not None and summary.allocated_dies:
        _verify_scalar("serving_output_tps_per_die", _metric_value(delivery.serving_output_tps_per_die), per_die)
    return metrics
