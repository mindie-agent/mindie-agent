# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Simulator execution implementations."""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

from mindie_agent.contracts.stage_e_admission import ProvenanceTier, SimulationAdmissionMode
from mindie_agent.core.memo_scope import IdentityKey
from mindie_agent.sim.schema.runtime_contracts import Case, reject_diagnostic_case

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.primitives.schema import PrimitiveTable
    from mindie_agent.sim.schema.step import StepRequest
    from mindie_agent.sim.schema.workload import IterationPlan

    IterationAdmission = Callable[[Case, Mapping[int, IterationPlan]], None]

AdmissionIdentity = tuple[str, str, str]
_IterationScope = frozenset[tuple[str, bool]] | tuple[tuple[int, "IterationPlan"], ...]


class _PredictionAdmission(Protocol):
    def __call__(
        self, case: Case, request: StepRequest | Mapping[int, IterationPlan], /, *,
        mode: SimulationAdmissionMode, table: PrimitiveTable | Literal[False] | None,
        resource_fusion: bool, captures: frozenset[str] = frozenset(),
    ) -> Slot[AdmissionIdentity]: ...


def _unbound_admission(
    case: Case, request: StepRequest | Mapping[int, IterationPlan], /, *,
    mode: SimulationAdmissionMode, table: PrimitiveTable | Literal[False] | None,
    resource_fusion: bool, captures: frozenset[str] = frozenset(),
) -> Slot[AdmissionIdentity]:
    raise RuntimeError("canonical_prediction_admission_unbound")


# The simulator package binds the canonical compiler during initialization.
admit_prediction: _PredictionAdmission = _unbound_admission


def require_admission_mode(mode: SimulationAdmissionMode) -> None:
    from mindie_agent.sim.schema.common import ModelingError

    if str(mode) == ProvenanceTier.DIAGNOSTIC_UNSEALED:
        raise ModelingError("diagnostic_unsealed_execution_forbidden")
    if not isinstance(mode, SimulationAdmissionMode):
        raise ModelingError(f"five_tuple_invalid_admission_mode:{mode!r}")


def serving_admission(
    mode: SimulationAdmissionMode, table: PrimitiveTable | Literal[False] | None, resource_fusion: bool,
) -> tuple[IterationAdmission, set[AdmissionIdentity]]:
    require_admission_mode(mode)
    identities: set[AdmissionIdentity] = set()
    admitted: set[tuple[IdentityKey[Case], _IterationScope]] = set()

    def admit(case: Case, plans: Mapping[int, IterationPlan]) -> None:
        reject_diagnostic_case(case)
        phases = frozenset((view.phase, view.media_encoded) for plan in plans.values() for view in plan.requests)
        if not phases:
            return
        # Shipping certification also binds exact geometry and capture. A probe's
        # provenance is independent of those dimensions after canonical admission.
        scope: _IterationScope = (
            tuple(sorted(plans.items())) if mode == SimulationAdmissionMode.CERTIFIED_SHIPPING else phases
        )
        key = (IdentityKey(case), scope)
        if key in admitted:
            return
        identity = admit_prediction(case, plans, mode=mode, table=table, resource_fusion=resource_fusion)
        if identity.present:
            identities.add(identity.value)
            admitted.add(key)

    return admit, identities
