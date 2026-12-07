# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Simulator capture inputs and the version 2 reconciliation report."""

from dataclasses import dataclass
from typing import Literal

from mindie_agent.contracts.reconciliation import (
    EXECUTION_SLICE_LABELS,
    LAW5_BUCKETS,
    OBSERVED_KERNEL_FAMILIES,
    PMU_PIPES,
    ClockIntervalSample,
    CounterfactualDeltaVerdict,
    DvfsEstimate,
    DvfsMode,
    FiveBucketShareParity,
    Law5BenchmarkVerdict,
    Law5Bucket,
    Law5TolerancePolicy,
    Law5VerdictStatus,
    Law5VolatilityBand,
    Layer2RegionDiff,
    Layer3CommDiff,
    Layer4HostBubbleDiff,
    LedgerSidecar,
    ObservedKernelFamily,
    ObservedKernelPMU,
    ObservedKernelRecord,
    ObservedStepAccounting,
    ObservedStepSelection,
    ObservedTraceStep,
    OpResidualSummary,
    ReconciliationCollectiveKind,
    ReconciliationExecutionSlice,
    ReconciliationTimingBasis,
    ReconciliationWaterfall,
    TopologyRankVerdict,
    classify_observed_kernel_signature,
    execution_slice_for_capture_mode,
)
from mindie_agent.sim.ir import OccurrenceKey
from mindie_agent.sim.ir.leaf_linkage import CaptureMode, CoreType
from mindie_agent.sim.ir.origin_receipt import (
    AccuracyGateVerdict,
    NonKernelRecordLedger,
    ReceiptScope,
)
from mindie_agent.sim.schema.json_wire import JsonObject, WireEncoder

ClockSample = ClockIntervalSample
TraceStep = ObservedTraceStep
StepSelection = ObservedStepSelection
ObservedKernel = ObservedKernelRecord
CaptureAccounting = ObservedStepAccounting
KernelPMU = ObservedKernelPMU
CollectiveKind = ReconciliationCollectiveKind
ExecutionSlice = ReconciliationExecutionSlice
TimingBasis = ReconciliationTimingBasis


@dataclass(frozen=True, slots=True)
class ProfilerCapture:
    capture_uri: str
    capture_sha256: str
    scope: ReceiptScope
    rank: int
    capture_mode: CaptureMode | ExecutionSlice | None
    kernels: tuple[ObservedKernel, ...]
    accounting: CaptureAccounting
    driver_version: str | None = None
    subgraph_ids: tuple[str, ...] = ()
    clock_samples: tuple[ClockSample, ...] = ()
    non_kernel_ledger: NonKernelRecordLedger = NonKernelRecordLedger()
    trace_origin_ns: int | None = None
    exposed_buckets_us: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class CapturePair:
    eager: ProfilerCapture
    aclgraph: ProfilerCapture
    pred_eager_step_us: float
    pred_aclgraph_step_us: float


@dataclass(frozen=True, slots=True)
class Layer1OpDiff:
    occurrence_key: OccurrenceKey | None
    semantic_region: str
    family: str
    pred_aclnn_symbol: str | None
    obs_kernel_name: str | None
    obs_kernel_type: str | None
    match_status: Literal["matched", "missing_in_silicon", "extra_in_silicon"]
    pred_core_type: CoreType | None = None
    obs_core_type: CoreType | None = None
    pred_duration_us: float | None = None
    obs_duration_us: float | None = None
    obs_wait_time_us: float | None = None
    pred_l_star_us: float | None = None
    ratio_obs_over_pred: float | None = None
    ape_pct: float | None = None
    signed_bias_pct: float | None = None
    pred_mfu: float | None = None
    obs_mfu: float | None = None
    pred_mbu: float | None = None
    obs_mbu: float | None = None
    pred_bound_type: str | None = None
    obs_bound_type: str | None = None
    l_star_floor_breach: bool = False
    fuzzy_match: bool = False
    communication: bool = False
    abi_diff: tuple[str, ...] = ()
    one_click_repro_cmd: str | None = None
    pred_duration_ns: int | None = None
    obs_duration_ns: int | None = None
    obs_dominant_pipe: str | None = None
    obs_block_num: int | None = None
    obs_mix_block_num: int | None = None
    pipe_bottleneck_match: bool | None = None

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "occurrence_key": encode(self.occurrence_key),
            "semantic_region": encode(self.semantic_region),
            "family": encode(self.family),
            "pred_aclnn_symbol": encode(self.pred_aclnn_symbol),
            "obs_kernel_name": encode(self.obs_kernel_name),
            "obs_kernel_type": encode(self.obs_kernel_type),
            "match_status": encode(self.match_status),
            "pred_core_type": encode(self.pred_core_type),
            "obs_core_type": encode(self.obs_core_type),
            "pred_duration_us": encode(self.pred_duration_us),
            "obs_duration_us": encode(self.obs_duration_us),
            "obs_wait_time_us": encode(self.obs_wait_time_us),
            "pred_l_star_us": encode(self.pred_l_star_us),
            "ratio_obs_over_pred": encode(self.ratio_obs_over_pred),
            "ape_pct": encode(self.ape_pct),
            "signed_bias_pct": encode(self.signed_bias_pct),
            "pred_mfu": encode(self.pred_mfu),
            "obs_mfu": encode(self.obs_mfu),
            "pred_mbu": encode(self.pred_mbu),
            "obs_mbu": encode(self.obs_mbu),
            "pred_bound_type": encode(self.pred_bound_type),
            "obs_bound_type": encode(self.obs_bound_type),
            "l_star_floor_breach": encode(self.l_star_floor_breach),
            "fuzzy_match": encode(self.fuzzy_match),
            "communication": encode(self.communication),
            "abi_diff": encode(self.abi_diff),
            "one_click_repro_cmd": encode(self.one_click_repro_cmd),
            "pred_duration_ns": encode(self.pred_duration_ns),
            "obs_duration_ns": encode(self.obs_duration_ns),
            "obs_dominant_pipe": encode(self.obs_dominant_pipe),
            "obs_block_num": encode(self.obs_block_num),
            "obs_mix_block_num": encode(self.obs_mix_block_num),
            "pipe_bottleneck_match": encode(self.pipe_bottleneck_match),
        }


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    schema_version: Literal["mindie-sim.reconciliation-report/2"]
    receipt_sha256: str
    physical_plan_sha256: str
    hardware_env_sha256: str
    scope: ReceiptScope
    sku_id: str
    driver_version: str | None
    capture_uri: str
    capture_sha256: str
    disjoint_from_fit_lineage: bool
    layer1_ops: tuple[Layer1OpDiff, ...]
    layer2_regions: tuple[Layer2RegionDiff, ...]
    layer3_comms: tuple[Layer3CommDiff, ...]
    layer4_host_bubble: Layer4HostBubbleDiff
    overall_step_ape_pct: float | None
    overall_step_signed_bias_pct: float | None
    overall_op_mape_pct: float | None
    overall_op_p90_ape_pct: float | None
    regression_flags: tuple[str, ...]
    dvfs: DvfsEstimate | None = None
    waterfall: ReconciliationWaterfall | None = None
    accuracy_gate: AccuracyGateVerdict | None = None
    non_kernel_ledger: NonKernelRecordLedger | None = None
    non_kernel_sidecar: LedgerSidecar | None = None
    exposed_bucket_gates: tuple[tuple[str, AccuracyGateVerdict], ...] = ()
    op_residuals: tuple[OpResidualSummary, ...] = ()
    supporting_capture_sha256s: tuple[str, ...] = ()
    decode_step_selection: StepSelection | None = None

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "schema_version": encode(self.schema_version),
            "receipt_sha256": encode(self.receipt_sha256),
            "physical_plan_sha256": encode(self.physical_plan_sha256),
            "hardware_env_sha256": encode(self.hardware_env_sha256),
            "scope": encode(self.scope),
            "sku_id": encode(self.sku_id),
            "driver_version": encode(self.driver_version),
            "capture_uri": encode(self.capture_uri),
            "capture_sha256": encode(self.capture_sha256),
            "disjoint_from_fit_lineage": encode(self.disjoint_from_fit_lineage),
            "layer1_ops": encode(self.layer1_ops),
            "layer2_regions": encode(self.layer2_regions),
            "layer3_comms": encode(self.layer3_comms),
            "layer4_host_bubble": encode(self.layer4_host_bubble),
            "overall_step_ape_pct": encode(self.overall_step_ape_pct),
            "overall_step_signed_bias_pct": encode(self.overall_step_signed_bias_pct),
            "overall_op_mape_pct": encode(self.overall_op_mape_pct),
            "overall_op_p90_ape_pct": encode(self.overall_op_p90_ape_pct),
            "regression_flags": encode(self.regression_flags),
            "dvfs": encode(self.dvfs),
            "waterfall": encode(self.waterfall),
            "accuracy_gate": encode(self.accuracy_gate),
            "non_kernel_ledger": encode(self.non_kernel_ledger),
            "non_kernel_sidecar": encode(self.non_kernel_sidecar),
            "exposed_bucket_gates": encode(self.exposed_bucket_gates),
            "op_residuals": encode(self.op_residuals),
            "supporting_capture_sha256s": encode(self.supporting_capture_sha256s),
            "decode_step_selection": encode(self.decode_step_selection),
        }


class CampaignIntegrityError(ValueError):
    """Fail-closed integrity, anti-spoofing, provenance, or conservation error."""


__all__ = [
    "CampaignIntegrityError",
    "CaptureAccounting",
    "CapturePair",
    "ClockSample",
    "CollectiveKind",
    "CounterfactualDeltaVerdict",
    "DvfsEstimate",
    "DvfsMode",
    "EXECUTION_SLICE_LABELS",
    "ExecutionSlice",
    "FiveBucketShareParity",
    "KernelPMU",
    "LAW5_BUCKETS",
    "Law5BenchmarkVerdict",
    "Law5Bucket",
    "Law5TolerancePolicy",
    "Law5VerdictStatus",
    "Law5VolatilityBand",
    "Layer1OpDiff",
    "Layer2RegionDiff",
    "Layer3CommDiff",
    "Layer4HostBubbleDiff",
    "LedgerSidecar",
    "OBSERVED_KERNEL_FAMILIES",
    "ObservedKernel",
    "ObservedKernelFamily",
    "OpResidualSummary",
    "PMU_PIPES",
    "ProfilerCapture",
    "ReconciliationReport",
    "ReconciliationWaterfall",
    "StepSelection",
    "TimingBasis",
    "TopologyRankVerdict",
    "TraceStep",
    "classify_observed_kernel_signature",
    "execution_slice_for_capture_mode",
]
