# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Sampling and shared-clock screening for candidate workload placements."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import fsum

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.origin_receipt import CohortIterationPlan, IterationEvents, MemoryBindings
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.ir.workload_distribution import PrefixLineage, WorkloadDistributionSpec
from mindie_agent.sim.prediction.engine import Engine, Event
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.sweep.resize import _PcpAttention
from mindie_agent.sim.workload.prefix_cache import PrefixCacheModel
from mindie_agent.sim.workload.sampler import (
    sample_prefill_snapshot,
    sample_steady_decode_snapshot,
)

DECODE_QUANTILES = (0.10, 0.35, 0.65, 0.90, 0.98)
DECODE_STRATUM_MASS = (0.225, 0.275, 0.275, 0.185, 0.04)
PREFILL_STRATA = 3
SCREEN_TAIL_MASS = 0.05
RISK_WEIGHT = 0.20


@dataclass(frozen=True, slots=True)
class WorkloadScreen:
    decode_step_ms: tuple[float, ...]
    prefill_step_ms: tuple[float, ...]
    expected_decode_ms: float
    cvar_p95_ms: float
    risk_adjusted_step_ms: float
    tail_status: str = "unresolved_tail"


class StratifiedWorkloadEvaluator:
    """Submit realized iteration plans without pooling away their replica assignments."""

    def __init__(
        self, case: Case, *, spine: CanonicalOriginSpine | None = None,
        admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
    ) -> None:
        self.case = case
        self.admission_mode = admission_mode
        self.spine = spine if spine is not None else CanonicalOriginSpine(case)

    def uniform_decode_views(
        self, replicas: tuple[int, ...], batch: int, context: int, proposals: int,
    ) -> tuple[tuple[int, tuple[RequestView, ...]], ...]:
        # Stateless attention consumes rows in order. With private KV and
        # no routing realization or speculative commit, the synthetic ID is
        # used only for phase lookup. Keep every row but share its geometry.
        share_geometry = (
            proposals == 0 and not self.case.runtime.routing
            and not any(layer.attention not in {_PcpAttention.GQA, _PcpAttention.MLA}
                        or layer.kv_owner_layer_id not in (-1, layer.index)
                        or layer.recurrent_state_elements or layer.engram
                        for layer in self.case.model.layer_plans)
        )
        rows = []
        for replica in replicas:
            view = RequestView.create(f"decode:{replica}:0", 1, context, True, "decode", draft_proposal_tokens=proposals)
            batch_views = ((view,) * batch if share_geometry else tuple(
                replace(view, request_id=f"decode:{replica}:{index}") for index in range(batch)
            ))
            rows.append((replica, batch_views))
        return tuple(rows)

    def submit(
        self, engine: Engine | None, cohort: CohortIterationPlan[IterationPlan], memory: MemoryBindings,
        participant_events: Mapping[int, Event], predecessor_events: tuple[Event, ...] = (),
    ) -> IterationEvents[Event]:
        clock = EMPTY_SLOT if engine is None else Slot.of(engine)
        return self.spine.submit_iteration_plan(
            clock, cohort, memory, participant_events, predecessor_events, admission_mode=self.admission_mode,
        )

    def measure(self, views_by_replica: tuple[tuple[int, tuple[RequestView, ...]], ...]) -> float:
        cohort = CohortIterationPlan(
            "screen", 0, tuple((replica, IterationPlan(views)) for replica, views in views_by_replica),
            tuple((int(die.rank), int(die.rank)) for die in self.case.machine.dies),
        )
        return self.spine.measure_iteration_ms(cohort, admission_mode=self.admission_mode)

    def screen(
        self, distribution: WorkloadDistributionSpec, *,
        prefix_caches: Mapping[int, PrefixCacheModel] | None = None,
    ) -> WorkloadScreen:
        """Screen independent strata against the supplied per-replica KV residency."""
        runtime = self.case.runtime
        decode = sample_steady_decode_snapshot(
            distribution, k_decode=len(DECODE_QUANTILES),
            max_model_len=runtime.max_model_len, page_size_tokens=runtime.kv_block_size,
        )
        prefill = sample_prefill_snapshot(
            distribution, k_prefill=PREFILL_STRATA,
            max_model_len=runtime.max_model_len, page_size_tokens=runtime.kv_block_size,
        )
        replicas = tuple(CanonicalOriginSpine.resolve_cohorts(runtime.parallel, self.case.machine)[0])

        hybrid = any(layer.recurrent_state_elements > 0 for layer in self.case.model.layer_plans)

        def request_view(view: RequestView, replica: int, lineage: PrefixLineage | None) -> RequestView:
            view = replace(view, request_id=f"{view.request_id}:{replica}")
            cache = prefix_caches.get(replica) if prefix_caches is not None else None
            if cache is not None and lineage is not None and lineage.block_hashes:
                hit = cache.lookup(lineage, view.prompt_tokens, hybrid=hybrid).first_replayed_token
                view = replace(view, context=hit, q_len=view.q_len - hit, prefix_tokens=hit)
            return view

        def measure(view: RequestView, lineage: PrefixLineage | None = None) -> float:
            return self.measure(tuple((replica, (request_view(view, replica, lineage),)) for replica in replicas))

        decode_ms = tuple(measure(sample.view) for sample in decode)
        prefill_ms = tuple(measure(sample.view, sample.prefix_lineage) for sample in prefill)
        expected = fsum(span * mass for span, mass in zip(decode_ms, DECODE_STRATUM_MASS[:len(decode_ms)], strict=True))
        cvar = upper_tail_mean(decode_ms, DECODE_STRATUM_MASS[:len(decode_ms)])
        return WorkloadScreen(decode_ms, prefill_ms, expected, cvar, expected + RISK_WEIGHT * (cvar - expected))


def upper_tail_mean(spans: Sequence[float], masses: Sequence[float]) -> float:
    remaining = SCREEN_TAIL_MASS
    terms: list[float] = []
    for span, mass in sorted(zip(spans, masses, strict=True), reverse=True):
        selected = min(remaining, mass)
        terms.append(span * selected)
        remaining -= selected
        if remaining <= 0:
            break
    return fsum(terms) / SCREEN_TAIL_MASS
