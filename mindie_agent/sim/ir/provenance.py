# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Opaque evidence attached to IR without participating in causal semantics."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    label: str
    text: str


@dataclass(frozen=True, slots=True)
class OpaqueProvenance:
    """Carry evidence in insertion order, including repeated observations."""

    _entries: tuple[ProvenanceRecord, ...] = ()

    @classmethod
    def from_pairs(cls, pairs: Sequence[tuple[str, str]]) -> OpaqueProvenance:
        return cls(tuple(ProvenanceRecord(label, text) for label, text in pairs))

    @classmethod
    def from_diagnostic(cls, label: str, text: str) -> OpaqueProvenance:
        return cls((ProvenanceRecord(label, text),))

    def with_entry(self, label: str, text: str) -> OpaqueProvenance:
        return OpaqueProvenance((*self._entries, ProvenanceRecord(label, text)))

    def merged(self, other: OpaqueProvenance) -> OpaqueProvenance:
        return OpaqueProvenance((*self._entries, *other._entries))


EMPTY_PROVENANCE = OpaqueProvenance()


def export_provenance_records(prov: OpaqueProvenance) -> tuple[ProvenanceRecord, ...]:
    """EXPORT/DIAGNOSTIC BOUNDARY ONLY. Never call from causal code."""
    return prov._entries


def export_provenance_pairs(prov: OpaqueProvenance) -> tuple[tuple[str, str], ...]:
    """EXPORT/DIAGNOSTIC BOUNDARY ONLY. Never call from causal code."""
    return tuple((record.label, record.text) for record in prov._entries)
