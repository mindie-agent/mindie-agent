# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


import json
from pathlib import Path

import pytest
from mindie_agent.contracts.cann_abi import cann_version_in_window
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.hub.abi_resolver import load_cann_abi_snapshot
from scripts.ci import check_sim_hub_dag as dag

pytestmark = pytest.mark.tier0


def write(root, path, content):
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content, encoding="utf-8")


@pytest.mark.parametrize("offline", ("calibration", "reconciliation", "observations", "onboarding"))
@pytest.mark.parametrize("source", ("schema/example.py", "prediction/operators/matrix/example.py", "sweep/example.py"))
def test_d8_rejects_even_lazy_and_type_checking_edges(tmp_path, offline, source):
    write(tmp_path, dag.SIM_PATH / source, (
        "import typing as t\nfrom importlib import import_module as load\n"
        f"if t.TYPE_CHECKING:\n    from mindie_agent.sim import {offline}\n"
        f"def probe():\n    return load('mindie_agent.sim.{offline}')\n"
    ))
    d8 = [item for item in dag.audit(tmp_path, "hub")["forbidden_edges"] if item["rule"] == "D8"]
    assert [(item["kind"], item["type_checking"]) for item in d8] == [("import", True), ("import_module", False)]


def test_d8_profiler_firewall_allows_shared_contracts_and_offline_readers(tmp_path):
    write(tmp_path, dag.SIM_PATH / "ir/math.py", "from mindie_agent.contracts import cann_abi\n")
    write(tmp_path, dag.SIM_PATH / "observations/view.py", "from ..ir import math\n")
    path = "mindie_agent/profiler/abi/check.py"
    write(tmp_path, path, "from mindie_agent.contracts import cann_abi\n")
    assert dag.audit(tmp_path, "hub")["status"] == "PASS"
    write(tmp_path, path, "from mindie_agent import sim as simulator\n")
    findings = dag.audit(tmp_path, "hub")["forbidden_edges"]
    assert [(item["rule"], item["reason"]) for item in findings] == [
        ("D8", "CALIBRATION_FIREWALL_VIOLATION"),
    ]


@pytest.mark.parametrize("source,symbol", (
    ("from ..prediction.native_binding import bind_native_call as bind\n", "bind_native_call"),
    ("from ..prediction.program import implementation_registry as reg\nx = reg.IMPLEMENTATIONS\n", "IMPLEMENTATIONS"),
    ("from ..prediction import physical_recipe_registry as recipes\n", "physical_recipe_registry"),
    ("from ..prediction.program.recipes import RecipeBook as Book\n", "RecipeBook"),
))
def test_d9_rejects_new_binding_sites(tmp_path, source, symbol):
    write(tmp_path, dag.SIM_PATH / "hub/evaluator.py", source)
    findings = dag.audit(tmp_path, "hub")["forbidden_edges"]
    assert [(item["rule"], item["dst"]) for item in findings] == [("D9", symbol)]


def test_d9_legacy_budget_rejects_growth_and_strict_rejects_remaining_use(tmp_path):
    path = dag.SIM_PATH / "hub/lowering.py"
    source = "from ..prediction.native_binding import bind_native_call\nbind_native_call(op)\n"
    write(tmp_path, path, source)
    assert dag.audit(tmp_path, "hub")["status"] == "PASS"
    strict = dag.audit(tmp_path, "all", strict_leaf_purity=True)
    assert [item["rule"] for item in strict["forbidden_edges"]] == ["D9", "D9"]
    write(tmp_path, path, source + "bind_native_call(other)\n")
    assert [item["rule"] for item in dag.audit(tmp_path, "hub")["forbidden_edges"]] == ["D9"]


@pytest.mark.parametrize("schema", ("1", "2"))
def test_a1_checks_nested_data_and_both_seals(tmp_path, schema):
    version = f"mindie-sim.abi-catalog/{schema}"
    matrix_name = "cann_abi_matrix_a2.json"
    data = {"schema_version": version, "device_arch": "A2", "entries": [
        {"entry_id": "z", "symbol_or_kernel": "aclnnZ", "provenance": {"note": "latency"}},
        {"entry_id": "a", "symbol_or_kernel": "aclnnA"},
    ]}
    data["payload_sha256"] = dag.abi_payload_sha256(data)
    index = {
        "schema": version, "soc_archs": ["A2"], "arch_manifest_pattern": "cann_abi_matrix_{arch}.json",
        "sealed_sha256": {"A2": data["payload_sha256"]},
    }
    directory = dag.SIM_PATH / "_data/abi"
    write(tmp_path, directory / "abi_schema_manifest.json", json.dumps(index))
    write(tmp_path, directory / matrix_name, json.dumps(data))
    assert not dag.abi_data_findings(tmp_path / directory)
    data["entries"][0]["provenance"]["P95_latency"] = 1
    write(tmp_path, directory / matrix_name, json.dumps(data))
    assert [item["dst"] for item in dag.abi_data_findings(tmp_path / directory)] == [
        "entries[0].provenance.P95_latency", "payload SHA-256 seal mismatch",
    ]
    del data["entries"][0]["provenance"]["P95_latency"]
    data["payload_sha256"] = "0" * 64
    write(tmp_path, directory / matrix_name, json.dumps(data))
    assert [item["dst"] for item in dag.abi_data_findings(tmp_path / directory)] == ["payload SHA-256 seal mismatch"]


def test_a1_shipping_symbols_match_resolver_snapshot():
    directory = Path(__file__).resolve().parents[2] / dag.SIM_PATH / "_data/abi"
    assert not dag.abi_data_findings(directory)
    def resolve(arch, version, providers):
        if not version:
            return load_cann_abi_snapshot(arch).available_symbols
        snapshot = default_abi_registry().snapshot_for(arch, version, installed_providers=providers)
        return frozenset(name for row in snapshot.entries if row.vllm_ascend_track == "merged"
                         for name in (row.abi_id, row.symbol_or_kernel))

    assert list(dag.abi_symbol_errors(directory, resolve, cann_version_in_window)) == []


def test_a1_symbol_parity_rejects_missing_and_phantom_symbols():
    assert list(dag.symbol_difference("catalog.json", "26.2.rc1", {"aclnnA"}, frozenset({"aclnnB"}))) == [
        ("catalog.json", "26.2.rc1 symbol parity mismatch missing=['aclnnA'] phantom=['aclnnB']"),
    ]
