# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public topology, precondition and catalog-page Mapping ingress contracts.

[Role]
  Keep public metadata consumers equivalent across accepted Mapping carriers.
[Invariants]
  Nested read-only data is snapshotted, preserved and validated before use.
[Timeouts & Locks]
  TimeoutError and derived callback instances propagate unchanged.
[Side-Effect Policy]
  Only pytest temporary files may be written; no hardware work is performed.
"""

import json
from collections.abc import Mapping

import pytest
from catalog_page_fixtures import _reassemble
from mapping_fixtures import CARRIERS, _wrap
from mindie_agent.profiler.__main__ import main as cli
from mindie_agent.profiler.abi import op_api_paging as paging
from mindie_agent.profiler.abi import op_api_registry as registry
from mindie_agent.profiler.bench import fabric_probe
from mindie_agent.profiler.bench.fabric_probe_fit import fit_calibrated_fabric_profile


def _freeze(value, carrier):
    if isinstance(value, dict):
        return _wrap({key: _freeze(item, carrier) for key, item in value.items()}, carrier)
    if isinstance(value, list):
        return [_freeze(item, carrier) for item in value]
    return value


def _fingerprint(value):
    if isinstance(value, Mapping):
        return id(value), [(key, _fingerprint(item)) for key, item in value.items()]
    if isinstance(value, (list, tuple)):
        return id(value), [_fingerprint(item) for item in value]
    return id(value), value


def _topology():
    return {"tiers": [{"tier": "intra_node_hccs", "ranks": [0, 1]}]}


@pytest.mark.parametrize("carrier", CARRIERS)
def test_topology_public_and_cli_mapping(carrier, tmp_path, monkeypatch, capsys):
    data = _topology()
    payload = _freeze(data, carrier)
    before = _fingerprint(payload)
    expected = fabric_probe.build_fabric_probe_plan(world_size=2, topology=data)
    assert fabric_probe.build_fabric_probe_plan(world_size=2, topology=payload) == expected
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "topology.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cli(["fabric-probe", "--topology", str(path), "--world-size", "2"]) == 0
    captured = capsys.readouterr()
    assert not captured.err
    plan = json.loads(captured.out)
    assert plan == expected and plan["world_size"] == 2
    assert [(tier["tier"], tier["ranks"]) for tier in plan["tiers"]] == [
        ("intra_node_hccs", [0, 1]),
    ]
    assert _fingerprint(payload) == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("carrier", CARRIERS)
def test_fabric_plan_validation_and_fit_nested_mapping(carrier):
    plan = fabric_probe.build_fabric_probe_plan(world_size=2, topology=_topology())
    payload = _freeze(plan, carrier)
    before = _fingerprint(payload)
    assert fabric_probe.validate_plan(payload) == plan
    script = fabric_probe.emit_fabric_probe_script(payload)["script"]
    namespace = {"__name__": "mapping_plan_control"}
    exec(compile(script, "<probe>", "exec"), namespace)
    samples = [{"status": "aborted", "reason": "control"}]
    expected = fit_calibrated_fabric_profile(plan, samples)
    assert fit_calibrated_fabric_profile(payload, _freeze(samples, carrier)) == expected
    assert _fingerprint(payload) == before


@pytest.mark.parametrize("carrier", CARRIERS)
def test_catalog_pages_nested_mapping(carrier):
    name = "aclnnPagedAttention"
    entry = registry.catalog_entry(name)
    artifact = registry.inspect_op_abi(name)["artifact"]
    payload, reference = _freeze(entry, carrier), _freeze(artifact, carrier)
    before = _fingerprint([payload, reference])[1]
    paging._PAGE_CACHE.clear()
    pages, number = [], 0
    while True:
        page = paging.span_page(name, reference, payload, number)
        pages.append(page)
        if page["next_page"] is None:
            break
        number = page["next_page"]
    assert _reassemble(pages) == entry
    assert _fingerprint([payload, reference])[1] == before
