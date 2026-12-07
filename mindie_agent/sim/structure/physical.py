# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only structure index and integrity digest."""
from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable, Mapping
from hashlib import sha256
from typing import TYPE_CHECKING, TypeGuard

if TYPE_CHECKING:
    from mindie_agent.sim.schema.json_wire import PlainJsonValue

    _Record = Mapping[str, PlainJsonValue]
    _RecordSink = Callable[[str, _Record], None]
    _IndexValue = PlainJsonValue | list[PlainJsonValue | _Record]

ARRAYS = ('nodes', 'source_calls', 'subgraphs', 'resource_operators')


SCHEMA_VERSION = 'mindie-model-structure-index/1'
# Source-role selection uses contracts, geometry, precision and lineage. The
# executable stage tree is already represented by physical_signature and work;
# retaining it for every layer/rank duplicates the largest metadata component.
_OMITTED_METADATA = frozenset({'program_execution'})


def _project_metadata(value: PlainJsonValue) -> PlainJsonValue:
    if isinstance(value, dict):
        return {key: _project_metadata(item) for key, item in value.items()
                if key not in _OMITTED_METADATA}
    if isinstance(value, list):
        return [_project_metadata(item) for item in value]
    return value


def _project_record(row: _Record) -> _Record:
    if 'operator' not in row:
        return row
    operator = row['operator']
    if not isinstance(operator, Mapping):
        raise TypeError('structure operator must be a mapping')
    return {**row, 'operator': {
        **operator, 'metadata': _project_metadata(operator.get('metadata', {}))}}


def _is_dict(row: _Record) -> TypeGuard[dict[str, PlainJsonValue]]:
    return isinstance(row, dict)


class _SharedValues:
    """Bounded hash-consing of read-only index values across layers and ranks."""
    def __init__(self) -> None:
        self.values: OrderedDict[bytes, PlainJsonValue] = OrderedDict()

    def share(self, value: PlainJsonValue) -> PlainJsonValue:
        if isinstance(value, dict):
            value = {key: self.share(item) for key, item in value.items()}
        elif isinstance(value, list):
            value = [self.share(item) for item in value]
        elif not isinstance(value, str):
            return value
        encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
        key = sha256(encoded.encode('utf-8')).digest()
        if key in self.values:
            self.values.move_to_end(key)
            return self.values[key]
        self.values[key] = value
        if len(self.values) > 8192:
            self.values.popitem(last=False)
        return value


def index_digest(index: Mapping[str, _IndexValue]) -> str:
    """Recompute index integrity independently of the retained full graph digest."""
    digest = sha256()
    encoder = json.JSONEncoder(sort_keys=True, separators=(',', ':'), allow_nan=False)
    fields = {k: v for k, v in index.items() if k != 'index_id'}
    for chunk in encoder.iterencode(fields):
        digest.update(chunk.encode('utf-8'))
    return 'sha256:' + digest.hexdigest()


def project_structure_index(scan: Callable[[_RecordSink], _Record]) -> dict[str, _IndexValue]:
    """Retain every node/subgraph and every peer, omitting only execution trees.

    Consumers verify ``index_id`` and retain ``graph_id`` as the full declaration
    identity. They must not verify this projection using the full export schema
    or reconstruct a cost model from its intentionally incomplete operators.
    """
    records: dict[str, list[PlainJsonValue | _Record]] = {key: [] for key in ARRAYS}
    shared = _SharedValues()

    def collect(key: str, row: _Record) -> None:
        projected = _project_record(row)
        records[key].append(shared.share(projected) if _is_dict(projected) else projected)

    identity = scan(collect)
    omitted_keys: list[PlainJsonValue] = list(sorted(_OMITTED_METADATA))
    payload: dict[str, _IndexValue] = {'schema_version': SCHEMA_VERSION, **identity, **records,
               'projection': {
                   'basis': 'complete_cohort_hash_before_record_projection',
                   'omitted_operator_metadata_keys': omitted_keys,
                   'cost_reconstruction_supported': False,
                   'record_values': 'read_only_shared_values; deepcopy_before_mutation',
               }}
    return {**payload, 'index_id': index_digest(payload)}
