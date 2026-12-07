# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared generators and evidence helpers for the R3 property guards."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    MemoryCapacityReceipt,
    StepCaptureSummary,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    PhysicalKernelOp,
    PhysicalKernelPlan,
    SemanticRegion,
)
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.reconciliation import CaptureAccounting, ObservedKernel, ProfilerCapture
from tests.property._pbt import for_all

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "mindie_agent" / "sim" / "_data"


def property_examples(predicate, *, lower=1, upper=100, name):
    try:
        from hypothesis import given, settings, strategies
    except ModuleNotFoundError as exc:
        if exc.name != "hypothesis":
            raise
        for_all(lambda rng: rng.randint(lower, upper), predicate, name=name)
    else:
        @settings(derandomize=True, max_examples=50, deadline=None, database=None)
        @given(strategies.integers(min_value=lower, max_value=upper))
        def run(value):
            predicate(value)

        run()


def tree_digest(root):
    return {path.relative_to(root): sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.fixture
def inputs():
    hw = resolve_hardware_env("Ascend910_9382", mode="disabled")
    aiv = (0, 0, 0, "norm")
    hccl = (0, 0, 0, "comm")
    abi = ResolvedAbiCapability("native", "aclnnRmsNorm", True, Slot(), "aclnn", "auto_default", Slot())
    group = HcclCommGroup("tp", (0, 1), "HCCS", fabric_tier="d2d_intra_node")
    norm = PhysicalKernelOp(aiv, ("norm",), "norm", abi, (), (), VectorNormKernelSpec(), 0, Slot.empty(), 0,
                            "aclgraph_full", (), ())
    comm = replace(norm, occurrence_key=hccl, source_logical_ids=("comm",), family="allreduce",
                   abi_binding=replace(abi, aclnn_symbol="hcom_allReduce"), hccl_group=Slot.of(group),
                   spec=CollectiveKernelSpec(collective="allreduce", payload_bytes=1000))
    regions = (SemanticRegion("norm", "norm_residual", "target", 0, 0, ("norm",)),
               SemanticRegion("comm", "reshard_collective", "target", 0, 0, ("comm",)))
    plan = PhysicalKernelPlan("graph", hw, "stack", "rewrite", ((0, (norm, comm)),), regions, ())
    kernels = (
        EvaluatedKernelReceipt(aiv, abi.aclnn_symbol, "norm", 0, "AIV", 0, 10, 4, 6, 0, 0, 0, 0, 0, 0, 0, 0, "aiv"),
        EvaluatedKernelReceipt(hccl, "hcom_allReduce", "allreduce", 0, "HCCL", 5, 10, 1, 9, 0, 0, 0, 0,
                               1000, 0, 0, 0, "link", fabric_tier="d2d_intra_node"),
    )
    receipt = EvaluatedOriginReceipt(plan.physical_plan_sha256, hw, "model", kernels,
                                     MemoryCapacityReceipt(0, 0, 0, 0, 0, 0, 0, 0, True),
                                     StepSummaryMetrics(20, 1, 0, 0, 0, 0, 0, Metric.unobserved(), Metric.unobserved(), 0, 0,
                                                        host_dispatch_work_us=8, exposed_host_bubble_us=5),
                                     Metric.unobserved(), Slot.of(StepCaptureSummary("aclgraph_full")))
    observed = (ObservedKernel("norm", "aclnnRmsNorm", "AIV", 0, 10, 1),
                ObservedKernel("hcom_allReduce", "HcomAllReduce", "HCCL", 5000, 10, 1,
                               payload_bytes=1000, rank_durations_us=(8, 10, 12)))
    digest = "1" * 64
    capture = ProfilerCapture(f"capture://test/model/{digest}", digest, "model", 0, "aclgraph_full", observed,
                              CaptureAccounting(20, 15, 20, 5, 5), "26.2.rc1")
    return receipt, plan, capture


@pytest.fixture(scope="session", autouse=True)
def reconciliation_runtime():
    from mindie_agent.integrations.reconciliation_bridge import install_reconciliation_runtime
    from mindie_agent.sim.reconciliation.ruler import use_reconciliation_runtime

    with use_reconciliation_runtime(None):
        install_reconciliation_runtime()
        yield
