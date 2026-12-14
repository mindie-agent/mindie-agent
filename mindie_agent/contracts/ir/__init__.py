# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical immutable engineering records."""

from .calibration import CalibrationBundle as CalibrationBundle
from .calibration import CalibrationComparison as CalibrationComparison
from .calibration import CalibrationOverlay as CalibrationOverlay
from .calibration import CalibrationRecord as CalibrationRecord
from .calibration import CalibrationScope as CalibrationScope
from .calibration import CalibrationSplit as CalibrationSplit
from .calibration import RealizedMetrics as RealizedMetrics
from .calibration import SealedCalibrationBundle as SealedCalibrationBundle
from .calibration import SealedCalibrationOverlay as SealedCalibrationOverlay
from .capability import CapabilityGap as CapabilityGap
from .capability import ConditionExpr as ConditionExpr
from .capability import FrameworkCapabilityGap as FrameworkCapabilityGap
from .capability import MutualExclusionRule as MutualExclusionRule
from .capability import PolicyDisposition as PolicyDisposition
from .capability import QualificationContext as QualificationContext
from .capability import QualifiedPolicy as QualifiedPolicy
from .capability import ResolvedCaptureDomainBinding as ResolvedCaptureDomainBinding
from .capability import ResolvedDeploymentBinding as ResolvedDeploymentBinding
from .hardware import ChipArch as ChipArch
from .hardware import CollectiveProtocolBand as CollectiveProtocolBand
from .hardware import ComputeUnitSpec as ComputeUnitSpec
from .hardware import FabricLinkSpec as FabricLinkSpec
from .hardware import HardwareSpec as HardwareSpec
from .hardware import MemorySpec as MemorySpec
from .hardware import NominalComputeRate as NominalComputeRate
from .hardware import TopologySpec as TopologySpec
from .model import AttentionSpec as AttentionSpec
from .model import GdnSpec as GdnSpec
from .model import LayerPatternSpec as LayerPatternSpec
from .model import MlaSpec as MlaSpec
from .model import ModelSpec as ModelSpec
from .model import MoeSpec as MoeSpec
from .model import RequestSpec as RequestSpec
from .model import SloSpec as SloSpec
from .model import WorkloadSpec as WorkloadSpec
from .spine import IR_TYPES
from .spine import AbiAttribute as AbiAttribute
from .spine import AcquisitionInput as AcquisitionInput
from .spine import BenchCaseSpec as BenchCaseSpec
from .spine import BenchPlanSpec as BenchPlanSpec
from .spine import Boundary as Boundary
from .spine import CommPayload as CommPayload
from .spine import ComputeRateEntry as ComputeRateEntry
from .spine import Deployment as Deployment
from .spine import DispatchProof as DispatchProof
from .spine import DType as DType
from .spine import EvaluationReceipt as EvaluationReceipt
from .spine import ExecutionPlan as ExecutionPlan
from .spine import FractionMetric as FractionMetric
from .spine import Group as Group
from .spine import GroupIntent as GroupIntent
from .spine import Interval as Interval
from .spine import KernelBinding as KernelBinding
from .spine import LinearShardingPlan as LinearShardingPlan
from .spine import LinkUtil as LinkUtil
from .spine import MeasurementProvenance as MeasurementProvenance
from .spine import MemoryComponent as MemoryComponent
from .spine import MemoryPeak as MemoryPeak
from .spine import Mode as Mode
from .spine import NativeGeometry as NativeGeometry
from .spine import NodeGroupBinding as NodeGroupBinding
from .spine import OpEvalMetrics as OpEvalMetrics
from .spine import OpMeasurement as OpMeasurement
from .spine import ParallelSpec as ParallelSpec
from .spine import PeerBytes as PeerBytes
from .spine import Phase as Phase
from .spine import PhysicalBound as PhysicalBound
from .spine import Pool as Pool
from .spine import PrecisionSpec as PrecisionSpec
from .spine import Presence as Presence
from .spine import RaggedGeometry as RaggedGeometry
from .spine import RankCoord as RankCoord
from .spine import RankPlacement as RankPlacement
from .spine import RealizedBinding as RealizedBinding
from .spine import SealedBenchCase as SealedBenchCase
from .spine import ServiceMetrics as ServiceMetrics
from .spine import Split as Split
from .spine import SubgraphEdge as SubgraphEdge
from .spine import SubgraphOpNode as SubgraphOpNode
from .spine import SubgraphSpec as SubgraphSpec
from .spine import TensorDesc as TensorDesc
from .spine import TensorSlot as TensorSlot
from .spine import TimedLeaf as TimedLeaf
from .spine import TimingProtocolSpec as TimingProtocolSpec
from .spine import Transfer as Transfer
from .trace import ClockDomainSpec as ClockDomainSpec
from .trace import CommEventRecord as CommEventRecord
from .trace import CompareMetricDelta as CompareMetricDelta
from .trace import DeviceMemoryAttribution as DeviceMemoryAttribution
from .trace import KernelRecord as KernelRecord
from .trace import LayerDecompositionRow as LayerDecompositionRow
from .trace import MemoryProfileSummary as MemoryProfileSummary
from .trace import ProfileCompareResult as ProfileCompareResult
from .trace import StepDecomposition as StepDecomposition
from .trace import TraceSummary as TraceSummary
from .trace import TraceWindowSpec as TraceWindowSpec
from .types import AccuracyTier as AccuracyTier
from .types import ArtifactRetentionClass as ArtifactRetentionClass
from .types import AttentionKind as AttentionKind
from .types import BoundRegime as BoundRegime
from .types import CaptureMode as CaptureMode
from .types import ClockSourceKind as ClockSourceKind
from .types import CollectiveKind as CollectiveKind
from .types import CollectiveRendezvousKind as CollectiveRendezvousKind
from .types import DeploymentRole as DeploymentRole
from .types import ExecBoundary as ExecBoundary
from .types import FeatureTrack as FeatureTrack
from .types import FfnKind as FfnKind
from .types import HardwareLinkTier as HardwareLinkTier
from .types import KernelBackend as KernelBackend
from .types import KvTransferProtocol as KvTransferProtocol
from .types import MeasurementOrigin as MeasurementOrigin
from .types import MeshAxis as MeshAxis
from .types import MeshAxisName as MeshAxisName
from .types import QualificationStatus as QualificationStatus
from .types import QuantMode as QuantMode
from .types import ResidencyMode as ResidencyMode
from .types import StageKind as StageKind
from .types import TensorLayout as TensorLayout
from .types import TensorRole as TensorRole
from .types import TimingMode as TimingMode

# Existing hardware receipts use the original topology-tier enum.
LinkTier = HardwareLinkTier

RECORDS = (
    *IR_TYPES,
    NominalComputeRate,
    ComputeUnitSpec,
    MemorySpec,
    CollectiveProtocolBand,
    FabricLinkSpec,
    TopologySpec,
    HardwareSpec,
    AttentionSpec,
    MlaSpec,
    GdnSpec,
    MoeSpec,
    LayerPatternSpec,
    ModelSpec,
    RequestSpec,
    SloSpec,
    WorkloadSpec,
    ClockDomainSpec,
    TraceWindowSpec,
    KernelRecord,
    CommEventRecord,
    LayerDecompositionRow,
    StepDecomposition,
    TraceSummary,
    CompareMetricDelta,
    ProfileCompareResult,
    DeviceMemoryAttribution,
    MemoryProfileSummary,
    RealizedMetrics,
    CalibrationComparison,
    CalibrationRecord,
    CalibrationOverlay,
    CalibrationBundle,
    SealedCalibrationOverlay,
    SealedCalibrationBundle,
)
