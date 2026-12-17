# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 1 checks of the catalog-backed metamorphic and conservation laws."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
from mindie_agent.sim.backends.ascend import profiles
from mindie_agent.sim.export.bundle import project_sealed_winner
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.model_catalog import ARCHITECTURE_PRESET_CATALOG, CATALOG
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.resolve.step import resolve_step_request
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RequestView,
    SimulationSpec,
    WorkloadSpec,
)

pytestmark = pytest.mark.tier1

SEED = 20261130
MODELS = tuple(sorted(CATALOG.keys() | ARCHITECTURE_PRESET_CATALOG.keys()))
SKUS = tuple(sorted(sku for sku in profiles() if sku.startswith(("Ascend910B", "Ascend910_93", "Ascend950"))))


@dataclass(frozen=True, slots=True)
class AnchorConfig:
    model: str
    sku: str
    phase: Literal["prefill", "decode"] = "decode"
    quant: str = "bf16"
    kv_cache_dtype: str | None = None
    layers: int = 1
    batch: int = 2
    seq_len: int = 128
    dp: int = 1
    tp: int = 1
    ep: int = 1
    pp: int = 1
    pcp: int = 1
    dcp: int = 1
    sp: bool = False

    def to_spec(self) -> SimulationSpec:
        devices = max(1, self.dp * self.tp * self.pp * self.pcp)
        return SimulationSpec(
            model=self.model,
            hardware=HardwareTarget(sku=self.sku, num_devices=devices),
            parallel=ParallelSpec(
                dp=self.dp, tp=self.tp, ep=self.ep, pp=self.pp, pcp=self.pcp, dcp=self.dcp, sp=self.sp,
            ),
            opt=OptimizationSpec(
                quant=self.quant,
                kv_cache_dtype=self.kv_cache_dtype if self.kv_cache_dtype is not None else UNSET,
            ),
            workload=WorkloadSpec(prompt_tokens=self.seq_len, output_tokens=16, concurrency=self.batch),
            expert=ExpertOverrides(layers=self.layers),
            admission_tier="structural_probe",
        )

    def global_request(self) -> PrefillRequest | DecodeRequest:
        """Declare one global list so DP partitions requests without replicating an implicit batch."""
        if self.phase == "prefill":
            prompts = tuple(
                RequestView.create(f"prompt_{i}", self.seq_len, 0, True, "prefill", prompt_tokens=self.seq_len)
                for i in range(self.batch)
            )
            return PrefillRequest(bs=self.batch, prompt_len=self.seq_len, request_views=prompts)
        queries = tuple(RequestView.create(f"query_{i}", 1, self.seq_len, True, "decode") for i in range(self.batch))
        return DecodeRequest(bs=self.batch, ctx=self.seq_len, request_views=queries)


ANCHORS: tuple[AnchorConfig, ...] = (
    AnchorConfig("qwen3-32b", "Ascend910_9362", phase="decode", dp=2, tp=1, batch=4),
    AnchorConfig("qwen3-32b", "Ascend910_9362", phase="prefill", dp=4, tp=1, batch=4),
    AnchorConfig("qwen3-32b", "Ascend950DT_9582", phase="decode", dp=4, tp=1, batch=8),
    AnchorConfig("qwen3-30b-a3b", "Ascend910_9362", phase="decode", tp=2, ep=2, sp=True, batch=2),
    AnchorConfig("deepseek-v3", "Ascend910_9362", phase="decode", tp=2, ep=2, batch=2),
    AnchorConfig("deepseek-v3.2", "Ascend910_9362", phase="decode", quant="bf16", tp=2, ep=2, dcp=2, batch=2),
    AnchorConfig("qwen3.6-35b-a3b", "Ascend950DT_9582", phase="decode", tp=2, ep=2, batch=2),
    AnchorConfig("qwen3-8b", "Ascend910_9362", phase="prefill", layers=2, tp=1, pp=2, pcp=2, batch=2),
)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    # Register the fixed filename with the active perf reporter before fixture setup.
    plugin_path = Path(__file__).resolve().with_name("conftest.py")
    perf = metafunc.config.pluginmanager.get_plugin(str(plugin_path))
    if perf is not None:
        perf.SUBSYSTEMS.setdefault("METAMORPHIC", perf.SUBSYSTEMS["L3"])


@pytest.mark.parametrize(
    ("index", "export"),
    (
        pytest.param(0, True, id="a3-dense-decode-dp2"),
        pytest.param(1, False, id="a3-dense-prefill-dp4"),
        pytest.param(2, False, id="a5-dense-decode-dp4"),
        pytest.param(3, False, id="a3-moe-sp"),
        pytest.param(4, True, id="a3-mla-bf16"),
        pytest.param(5, False, id="a3-dsa-dcp"),
        pytest.param(6, True, id="a5-gdn-decode"),
        pytest.param(7, False, id="a3-prefill-pp-pcp"),
    ),
)
def test_catalog_receipt_laws(index: int, export: bool) -> None:
    config = ANCHORS[index]
    scenario = resolve_scenario(config.to_spec())
    step = resolve_step(scenario, config.global_request())
    step_request = resolve_step_request(step)
    compiled = admit_and_compile_step(step, evaluate=True)
    receipt = compiled.evaluated_origin.value

    # Law 1 & 2: positive step span, l_star <= duration_us, non-negative gap, positive HBM accounting.
    assert receipt.summary.step_span_ns > 0
    assert receipt.summary.l_star_step_us <= receipt.summary.step_span_us + 1e-6
    assert receipt.memory.total_used_bytes > 0
    assert receipt.memory.weights_bytes > 0
    assert receipt.kernels
    for kernel in receipt.kernels:
        assert kernel.l_star_us <= kernel.duration_us + 1e-6
        assert kernel.gap_vs_l_star_us >= -1e-6

    # Law 4: DP rank-local batch partitioning conservation.
    if config.dp > 1:
        per_replica = tuple(len(dict(step_request.requests_by_replica)[r]) for r in range(config.dp))
        assert len(per_replica) == config.dp
        assert sum(per_replica) == config.batch
        assert per_replica == (config.batch // config.dp,) * config.dp

    # Law 3: Read-only export bundle strictly conserves step span and floor.
    if export:
        bundle = project_sealed_winner(
            receipt, compiled.physical_plan, step_request, prompt_tokens=config.seq_len,
            output_tokens=16, model_name=config.model,
        )
        assert bundle.step_span_ns == receipt.summary.step_span_ns
        assert bundle.step_l_star_ns <= bundle.step_span_ns


def test_sampler_catalog_and_topology_coverage() -> None:
    rng_a = random.Random(SEED)
    rng_b = random.Random(SEED)
    dp_choices = (2, 4, 8)
    first = tuple(
        (MODELS[i % len(MODELS)], SKUS[i % len(SKUS)], dp_choices[rng_a.randrange(len(dp_choices))])
        for i in range(2 * len(MODELS))
    )
    second = tuple(
        (MODELS[i % len(MODELS)], SKUS[i % len(SKUS)], dp_choices[rng_b.randrange(len(dp_choices))])
        for i in range(2 * len(MODELS))
    )
    assert first == second
    assert len(MODELS) >= 51
    assert {row[0] for row in first} == set(MODELS)
    assert {row[1] for row in first} == set(SKUS)
    assert {row[2] for row in first} == {2, 4, 8}


@pytest.mark.parametrize("degree", (2, 4, 8))
def test_global_batch_declares_equal_replica_partitions(degree: int) -> None:
    config = AnchorConfig("qwen3-32b", "Ascend910_9362", batch=degree * 3, dp=degree, tp=1)
    scenario = resolve_scenario(config.to_spec())
    request = config.global_request()
    step = resolve_step(scenario, request)
    deployment = resolve_deployment(step.scenario)
    step_request = resolve_step_request(step)
    assert deployment.runtime.parallel.dp == degree
    assert deployment.runtime.parallel.tp == 1
    per_replica = tuple(len(dict(step_request.requests_by_replica)[r]) for r in range(degree))
    assert per_replica == (3,) * degree
    assert sum(per_replica) == config.batch
    assert not step.step_identity.implicit_replicated
    assert sorted(v.request_id for _, views in step_request.requests_by_replica for v in views) == sorted(
        v.request_id for v in request.request_views
    )
    local = resolve_step(scenario, DecodeRequest(bs=3, ctx=config.seq_len))
    assert local.step_identity.implicit_replicated
    assert tuple(len(views) for _, views in local.requests_by_replica) == per_replica
