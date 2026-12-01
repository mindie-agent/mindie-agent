# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Private exact-period detection for the existing finite pipeline Engine.

[Role] Detect a genuinely repeated *settled* Engine structure and return a
  precise, bounded skip description. The consumer owns Engine mutations.
  The package imports no Engine, scheduling or program code.
[Invariants] A cycle requires (a) exact structural identity of the supplied
  normalized state, (b) an identical active cohort/phase class, (c) two
  consecutive equal measured periods (each aggregated from real intervals),
  and (d) the same per-run issue, retire and sequence strides. Phase remaining
  bounds the number of cycles and stays outside the structural key. Floating
  rounding is tolerated only at a few ulps for measured time/service values;
  structural state values are compared deeply and exactly.  A cheap structural
  fingerprint may only fast-reject; a match always uses exact identity or
  full equality.  Mutable/opaque external state keeps the full validation path.
[Timeouts & Locks] Pure CPU, bounded observation history, no threads, sleeps,
  I/O, retries or engine access.  Unsafe or inconsistent input is rejected
  with ``PeriodicContractError`` rather than silently becoming a skip.
[Side-Effect Policy] ``CycleDetector.observe`` mutates only this detector's
  private observation history.  Returned records are frozen.  The caller must
  explicitly apply a ``CycleSkip`` and remains responsible for real event,
  allocation, peak, service, busy and sequence accounting.
"""
from __future__ import annotations

from importlib import import_module

__all__ = [
    'CanonicalState',
    'Cursor',
    'CycleCorrespondence',
    'CycleDetector',
    'CycleSkip',
    'IntervalDelta',
    'PeriodicContractError',
    'RunCorrespondence',
    'SettledFrontier',
    'StateInterner',
    'TemplateRef',
    'WindowTile',
    'metrics',
    'reset_metrics',
    'reset_state_caches',
    'structural_difference',
    'structural_equal',
]

_EXPORT_LOADERS = {
    'CanonicalState': lambda: import_module('.interner', __name__).CanonicalState,
    'StateInterner': lambda: import_module('.interner', __name__).StateInterner,
    'TemplateRef': lambda: import_module('.interner', __name__).TemplateRef,
    'metrics': lambda: import_module('.interner', __name__).metrics,
    'reset_metrics': lambda: import_module('.interner', __name__).reset_metrics,
    'reset_state_caches': lambda: import_module('.interner', __name__).reset_state_caches,
    'Cursor': lambda: import_module('.frontier', __name__).Cursor,
    'CycleCorrespondence': lambda: import_module('.frontier', __name__).CycleCorrespondence,
    'CycleSkip': lambda: import_module('.frontier', __name__).CycleSkip,
    'IntervalDelta': lambda: import_module('.frontier', __name__).IntervalDelta,
    'RunCorrespondence': lambda: import_module('.frontier', __name__).RunCorrespondence,
    'SettledFrontier': lambda: import_module('.frontier', __name__).SettledFrontier,
    'WindowTile': lambda: import_module('.frontier', __name__).WindowTile,
    'CycleDetector': lambda: import_module('.detector', __name__).CycleDetector,
    '_CycleEvidence': lambda: import_module('.detector', __name__)._CycleEvidence,
    '_HistoryFrame': lambda: import_module('.detector', __name__)._HistoryFrame,
    '_Observation': lambda: import_module('.detector', __name__)._Observation,
    'PeriodicContractError': lambda: import_module('.snapshots', __name__).PeriodicContractError,
    'structural_difference': lambda: import_module('.snapshots', __name__).structural_difference,
    'structural_equal': lambda: import_module('.snapshots', __name__).structural_equal,
    'split_engine_state': lambda: import_module('.engine_state', __name__).split_engine_state,
}


def __getattr__(name: str):
    try:
        load = _EXPORT_LOADERS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = load()
    globals()[name] = value
    return value
