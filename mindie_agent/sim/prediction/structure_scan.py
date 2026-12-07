# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Incremental canonical graph assembly for large cohort projections."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from hashlib import sha256
from tempfile import SpooledTemporaryFile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.network.unmodeled_gate import _BlockerRecord
    from mindie_agent.sim.prediction.structure_graph import _LegacyRecord, _LegacyValue
    from mindie_agent.sim.prediction.structure_inputs import StructureOptions
    from mindie_agent.sim.schema.json_wire import PlainJsonValue
    from mindie_agent.sim.schema.operators import OpSpec

ARRAYS = ('nodes', 'source_calls', 'subgraphs', 'resource_operators')


def _mutable_record(value: _LegacyValue) -> _LegacyRecord:
    if not isinstance(value, dict):
        raise TypeError("structure_rollup_must_be_an_object")
    record: _LegacyRecord = value
    return record


def _number(value: _LegacyValue) -> float:
    if not isinstance(value, (int, float)):
        raise TypeError("structure_rollup_total_must_be_numeric")
    return value


def _merge_math_rollup(total: _LegacyRecord | None, part: _LegacyValue) -> _LegacyRecord:
    """Sum per-replica family unions into the complete-export roll-up."""
    from mindie_agent.sim.prediction.structure_graph import _array, _record, _text

    rollup = _record(part)
    families = _record(rollup["families"])
    uncovered = _array(rollup["uncovered_node_ids"])
    if total is None:
        return {
            **rollup,
            'families': {key: dict(_record(row)) for key, row in families.items()},
            'uncovered_node_ids': list(uncovered),
        }
    totals = _mutable_record(total["families"])
    for family, value in families.items():
        row = _record(value)
        entry = totals.get(family)
        current = _mutable_record(entry) if entry is not None else None
        if current is None:
            totals[family] = dict(row)
            continue
        for key in ('subgraph_occurrences', 'member_node_count'):
            current[key] = _number(current[key]) + _number(row[key])
        for key in ('realized_hbm_bytes', 'parallel_comm_bytes',
                    'algebraic_cube_flops', 'algebraic_vector_ops',
                    'minimal_boundary_hbm_bytes'):
            current[key] = (None if current[key] is None or row[key] is None
                            else _number(current[key]) + _number(row[key]))
        reasons = (*_array(current['unavailable_reasons']), *_array(row['unavailable_reasons']))
        current['unavailable_reasons'] = list({_text(reason): None for reason in reasons})
    total['uncovered_node_ids'] = sorted(
        set(map(_text, _array(total['uncovered_node_ids']))) | set(map(_text, uncovered)))
    return total


def _merge_blockers(
    found: dict[tuple[int, str], _BlockerRecord], records: Sequence[_BlockerRecord],
) -> None:
    """Merge onboarding blockers with the full export's key/union rules."""
    for blocker in records:
        key = (int(blocker["layer_index"]), blocker["architecture"])
        if key not in found and key[0] < 0:
            same_core = next(
                (item for item in found if item[1] == key[1]), None)
            if same_core is not None:
                key = same_core
        record = found.get(key)
        if record is None:
            found[key] = {
                **blocker,
                "recipes": tuple(blocker["recipes"]),
                "op_ids": tuple(blocker["op_ids"]),
            }
            continue
        record["recipes"] = tuple(sorted(
            set(record["recipes"]) | set(blocker["recipes"])))
        record["op_ids"] = tuple(sorted(
            set(record["op_ids"]) | set(blocker["op_ids"])))


def _append_replica_rows(
    part: _LegacyRecord, streams: Mapping[str, SpooledTemporaryFile[bytes]], counts: dict[str, int],
    encoder: json.JSONEncoder, consume: Callable[[str, Mapping[str, _LegacyValue]], None],
) -> None:
    from mindie_agent.sim.prediction.structure_graph import _array, _record

    for key, stream in streams.items():
        for row in _array(part[key]):
            if counts[key]:
                stream.write(b',')
            stream.write(encoder.encode(row).encode('utf-8'))
            counts[key] += 1
            consume(key, _record(row))


def scan_structure(
    graphs: Mapping[int, Sequence[OpSpec]], options: StructureOptions,
    consume: Callable[[str, Mapping[str, _LegacyValue]], None],
) -> dict[str, PlainJsonValue]:
    """Hash the complete export while visiting one replica's records at a time."""
    from mindie_agent.sim.prediction.network.unmodeled_gate import (
        HINT_KEYS,
        _hint_for,
        collect_blockers,
    )
    from mindie_agent.sim.prediction.structure_graph import (
        SCHEMA_VERSION as _STRUCTURE_SCHEMA_VERSION,
    )
    from mindie_agent.sim.prediction.structure_graph import (
        _array,
        _json_value,
        _record,
        _text,
        build_structure_graph,
    )

    external: set[str] = set()
    all_ids: set[str] = set()
    blockers: dict[tuple[int, str], _BlockerRecord] = {}
    _merge_blockers(blockers, collect_blockers({"model": options['model']}))
    encoder = json.JSONEncoder(sort_keys=True, separators=(',', ':'), allow_nan=False)
    execution: PlainJsonValue = _json_value({
        **options['execution'], 'expand_calls': options['expand_calls'],
        'replicas': sorted(graphs), 'kernel_bindings': options['kernels'],
    })
    scalar: _LegacyRecord = {'schema_version': _STRUCTURE_SCHEMA_VERSION, 'model': _json_value(options['model']),
                             'execution': execution}
    math_rollup: _LegacyRecord | None = None
    with ExitStack() as stack:
        streams = {key: stack.enter_context(SpooledTemporaryFile[bytes](max_size=1024**2))
                   for key in ARRAYS}
        counts = dict.fromkeys(ARRAYS, 0)
        for replica, operators in sorted(graphs.items()):
            # Executed core holes are part of the hashed identity just like a
            # declared layer hole; collect them from this replica's operators
            # before serialization drops occurrence metadata.
            _merge_blockers(blockers, collect_blockers(None, operators))
            replica_options: StructureOptions = {**options, 'resource_graphs': {
                replica: options['resource_graphs'][replica],
            }}
            part = build_structure_graph({replica: operators}, **replica_options)
            if 'subgraph_math_by_family' in part:
                math_rollup = _merge_math_rollup(
                    math_rollup, part['subgraph_math_by_family'])
            external.update(map(_text, _array(part['external_inputs'])))
            for row in _array(part['nodes']):
                all_ids.add(_text(_record(row)['node_id']))
            _append_replica_rows(part, streams, counts, encoder, consume)
            del part
        # Per-replica exports see cross-replica dependencies as external. Full
        # identity excludes every declared node regardless of its replica.
        scalar['external_inputs'] = sorted(external - all_ids)
        if math_rollup is not None:
            scalar['subgraph_math_by_family'] = math_rollup
        if blockers:
            scalar[HINT_KEYS] = [
                _hint_for(blockers[key]) for key in sorted(blockers)]
        digest = sha256()
        digest.update(b'{')
        for index, key in enumerate(sorted((*scalar, *ARRAYS))):
            if index:
                digest.update(b',')
            digest.update(encoder.encode(key).encode('utf-8') + b':')
            if key in streams:
                digest.update(b'[')
                streams[key].seek(0)
                while chunk := streams[key].read(1024**2):
                    digest.update(chunk)
                digest.update(b']')
            else:
                for fragment in encoder.iterencode(scalar[key]):
                    digest.update(fragment.encode('utf-8'))
        digest.update(b'}')
    return {'graph_id': 'sha256:' + digest.hexdigest(), 'execution': execution,
            'record_counts': {key: count for key, count in counts.items()}}
