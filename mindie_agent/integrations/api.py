# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed engine requests, placement and execution receipts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeAlias

from mindie_agent.contracts.feature_trace import FeatureTraceReport as FeatureTraceReport
from mindie_agent.contracts.feature_trace import TraceWindow as TraceWindow
from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.contracts.sim_screen import SimScreenEntry as SimScreenEntry
from mindie_agent.contracts.sim_screen import SimScreenResult as SimScreenResult
from mindie_agent.core.outcome import Deadline, OutcomeState, PreconditionError

from .feature_trace_reconcile import reconcile_feature_trace as reconcile_feature_trace
from .feature_trace_reconcile import verify_feature_trace as verify_feature_trace

JsonScalar: TypeAlias = None | bool | int | float | str
PlainJsonValue: TypeAlias = JsonScalar | list["PlainJsonValue"] | dict[str, "PlainJsonValue"]

DeploymentMode = Literal["colocated", "pd_disaggregated", "pd_prefill", "pd_decode"]

DEFAULT_SERVING_STACK = "vllm-ascend"
SUPPORTED_SERVING_STACKS = (DEFAULT_SERVING_STACK, "mindie-llm", "sglang", "ideal-target")


@dataclass(frozen=True, slots=True)
class CatalogModelConfig:
    key: str
    path: Path


@dataclass(frozen=True, slots=True)
class NormalizedLaunchInput:
    sha256: str
    utf8: bytes = field(repr=False)


class StackAdapterUnshippedError(PreconditionError):
    def __init__(self, gap: CapabilityGap) -> None:
        super().__init__(gap.code, gap.reason, gap.remediation)
        self.capability_gap = gap


@dataclass(frozen=True, slots=True)
class ProfilerHardware:
    sku: str
    architecture: str
    memory_bytes: int | None
    hbm_bytes_per_s: float
    vector_ops_per_s: float
    l2_bytes_per_die: int
    dies_per_package: int
    compute_peaks: Mapping[str, float]
    topology_preset: str | None


@dataclass(frozen=True, slots=True)
class AdvisorHardware:
    """Physical per-die inventory and topology rates resolved from a Sim SKU."""

    architecture: str
    memory_bytes: int
    hbm_bytes_per_s: float
    vector_ops_per_s: float
    l2_bytes_per_die: int
    dies_per_package: int
    compute_peaks: Mapping[str, float]
    intra_node_bytes_per_s: float
    inter_node_bytes_per_s: float
    physical_ranks_per_node: int


@dataclass(frozen=True, slots=True)
class IntegrationRequest:
    engine: Literal["sim", "profiler"]
    argv: tuple[str, ...]
    work_units: int = 1


@dataclass(frozen=True, slots=True)
class IntegrationTarget:
    host: str = "local"
    tier: Literal["T0", "T1", "T2", "T3"] = "T1"
    env: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class IntegrationBudget:
    deadline: Deadline
    max_output_bytes: int = 65_536


@dataclass(frozen=True, slots=True)
class IntegrationOutcome:
    outcome: OutcomeState
    exit_code: int
    parsed_json: Mapping[str, Any] | None
    stderr_tail: str | None = None
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True)
class HttpCaptureReceipt:
    """Honest three-state receipt for `mindie-agent profiler capture http {start|stop}`."""

    schema_version: Literal["mindie-profiler-http-capture/1"] = "mindie-profiler-http-capture/1"
    action: Literal["start", "stop"] = "start"
    endpoint: str = ""
    execution_id: str = ""
    outcome: OutcomeState = OutcomeState.UNKNOWN  # succeeded | failed | unknown (no blind retry)
    http_status: int | None = None
    request_dispatched: bool = False
    retry_forbidden: Literal[True] = True
    body_excerpt: str = ""
    error_reason: str | None = None


@dataclass(frozen=True, slots=True)
class EngineInfo:
    """Frozen capability & slot status descriptor for a sim or profiler engine backend."""

    domain: Literal["sim", "profiler"]
    backend: Literal["subprocess_external", "in_process_native"]
    package_name: Literal["mindie-sim", "mindie-profiler"]
    module_name: Literal["mindie_sim", "mindie_profiler"]
    installed: bool
    version: str | None = None
    slot_state: Literal["available", "missing", "degraded"] = "available"
    location: Literal["local", "remote"] = "local"
    target_host: str | None = None
    capabilities: tuple[str, ...] = ()
    remediation: str | None = None
