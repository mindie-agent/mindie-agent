# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared fragment execution on the one causal Engine.

[Role] Lower ``ProgramFragment`` declarations into ordinary Engine tasks:
  ordered repeats, conditional/program/slot allocations, stream order, event
  ports, state visibility and bounded online aggregation.
[Invariants] One virtual clock and one Engine. A fragment keeps its complete
  executable semantics; unsupported executable semantics are rejected before
  work is admitted, never silently projected away. Repeats are sequential on
  the fragment stream and batch only when homogeneous. State reads bind at
  start and writes/commit/rollback apply once at completion; same-time commits
  need an explicit arbiter. Observations never feed durations back.
[Timeouts & Locks] One task per fragment unless repeats must expand, bounded by
  ``repeat_limit``. Homogeneous repeats use one aggregated task. No I/O or sleep.
[Side-Effect Policy] Mutates only the caller's Engine, the state ledger owned
  by that runtime and this conductor's bounded observation caches.
"""
from __future__ import annotations

import math
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from collections.abc import Sequence as _AbcSequence  # noqa: F401 - historical package attribute
from dataclasses import dataclass, replace
from importlib import import_module
from typing import Any

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import AllocationEffect, ProgramFragment, StateEffect

__all__ = [
    'Allocation',
    'AllocationEffect',
    'Any',
    'Engine',
    'Event',
    'FragmentConductor',
    'FragmentContractError',
    'FragmentHandle',
    'Mapping',
    'ModelingError',
    'OrderedDict',
    'ProgramFragment',
    'Sequence',
    'StateEffect',
    'StateLedger',
    'UnsupportedFragmentSemantics',
    'annotations',
    'dataclass',
    'deque',
    'math',
    'replace',
    'start_pipeline_template',
]

_EXPORT_LOADERS = {
    'Allocation': lambda: import_module('..engine', __name__).Allocation,
    'Engine': lambda: import_module('..engine', __name__).Engine,
    'Event': lambda: import_module('..engine', __name__).Event,
    'FragmentConductor': lambda: import_module('.conductor', __name__).FragmentConductor,
    'FragmentContractError': lambda: import_module('.state', __name__).FragmentContractError,
    'StateLedger': lambda: import_module('.state', __name__).StateLedger,
    'UnsupportedFragmentSemantics': lambda: import_module('.state', __name__).UnsupportedFragmentSemantics,
    '_MISSING': lambda: import_module('.state', __name__)._MISSING,
    '_STATE_ACTIONS_WRITE': lambda: import_module('.state', __name__)._STATE_ACTIONS_WRITE,
    '_nonnegative_int': lambda: import_module('.state', __name__)._nonnegative_int,
    '_version': lambda: import_module('.state', __name__)._version,
    'FragmentHandle': lambda: import_module('.submission', __name__).FragmentHandle,
    '_LiveRecord': lambda: import_module('.submission', __name__)._LiveRecord,
    '_AbcMapping': lambda: import_module('.templates', __name__)._AbcMapping,
    '_drop_periodic_run': lambda: import_module('.templates', __name__)._drop_periodic_run,
    '_indexed_scoped_allocations': lambda: import_module('.templates', __name__)._indexed_scoped_allocations,
    '_pipeline_scope': lambda: import_module('.templates', __name__)._pipeline_scope,
    '_scoped_allocations': lambda: import_module('.templates', __name__)._scoped_allocations,
    'start_pipeline_template': lambda: import_module('.templates', __name__).start_pipeline_template,
    '_AllocationPlan': lambda: import_module('.allocations', __name__)._AllocationPlan,
    '_PlannedAllocation': lambda: import_module('.allocations', __name__)._PlannedAllocation,
}


def __getattr__(name: str):
    try:
        load = _EXPORT_LOADERS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = load()
    globals()[name] = value
    return value
