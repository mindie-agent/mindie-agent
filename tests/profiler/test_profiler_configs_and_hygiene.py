# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contract tests for typed profiler configuration schemas and module hygiene."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from mindie_agent.profiler.analyze.aclgraph_multistream import effective_launch_floor_us
from mindie_agent.profiler.analyze.advisor_rules import evaluate_advisor_rules
from mindie_agent.profiler.sources.profiler_configs import (
    ACLGraphLaunchConfig,
    AdvisorConfig,
    CorrelationConfig,
    FusionRuleConfig,
    MemoryForensicsConfig,
    SimBridgeBottleneckPolicy,
    StructuralInferenceConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "mindie_agent" / "profiler"
_MAGIC_GATE = REPO_ROOT / "scripts" / "ci" / "profiler" / "check_no_magic_numbers.py"
_MAGIC_BASELINE = REPO_ROOT / "scripts" / "magic_number_baseline.json"
_MAGIC_EXCEPTIONS = REPO_ROOT / "scripts" / "magic_number_exceptions.json"
_EXAMPLES_STRUCTURE = REPO_ROOT / "examples" / "structure"


def test_typed_configs_enforce_immutability_and_type_bounds() -> None:
    cfg = CorrelationConfig()
    with pytest.raises(FrozenInstanceError):
        cfg.max_rows = 10  # type: ignore[misc]

    with pytest.raises(ValueError, match="must be int"):
        CorrelationConfig(max_rows=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="must be finite"):
        AdvisorConfig(cast_storm_share_ratio=float("nan"))

    with pytest.raises(ValueError, match="gc_high_severity_us"):
        AdvisorConfig(gc_gap_us=25_000, gc_high_severity_us=20_000)

    with pytest.raises(ValueError, match="max_savings_ratio"):
        FusionRuleConfig(min_savings_ratio=0.7, max_savings_ratio=0.4)

    with pytest.raises(ValueError, match="high_fragmentation_ratio"):
        MemoryForensicsConfig(high_fragmentation_ratio=0.04, moderate_fragmentation_ratio=0.10)

    assert StructuralInferenceConfig().candidate_step_upper_bound == 255
    assert SimBridgeBottleneckPolicy().comm_share_ratio == pytest.approx(0.35)


def test_typed_configs_thread_into_diagnostic_entrypoints() -> None:
    acl_cfg = ACLGraphLaunchConfig(
        superkernel_us=0.40,
        full_graph_us=1.50,
        piecewise_graph_us=1.90,
        eager_us=6.25,
    )
    assert effective_launch_floor_us("full", config=acl_cfg) == pytest.approx(1.50)
    assert effective_launch_floor_us("piecewise", config=acl_cfg) == pytest.approx(1.90)
    assert effective_launch_floor_us("none", config=acl_cfg) == pytest.approx(6.25)
    assert effective_launch_floor_us("full", superkernel=True, config=acl_cfg) == pytest.approx(0.40)

    adv_res = evaluate_advisor_rules(events=[], config=AdvisorConfig())
    assert adv_res["schema_version"] == "mindie-profile-advisor/1"


def test_production_modules_cohesion_headers_lf_and_magic_gate_clean() -> None:
    py_files = sorted(PKG_ROOT.rglob("*.py"))
    assert len(py_files) >= 140
    lic_spec = importlib.util.spec_from_file_location(
        "check_license_headers", REPO_ROOT / "scripts" / "ci" / "check_license_headers.py"
    )
    assert lic_spec is not None and lic_spec.loader is not None
    lic_mod = importlib.util.module_from_spec(lic_spec)
    lic_spec.loader.exec_module(lic_mod)
    required_tags = ("[Role]", "[Invariants]", "[Timeouts & Locks]", "[Side-Effect Policy]")
    for path in py_files:
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte in {path.name}"
        lines = lic_mod.strip_license_header(raw.decode("utf-8")).splitlines()
        if len(lines) >= 800:
            header = "\n".join(lines[:30])
            missing = [tag for tag in required_tags if tag not in header]
            assert not missing, f"{path.name} ({len(lines)} lines) missing top-30-line contract header tags: {missing}"


@pytest.mark.archive_integration
@pytest.mark.skipif(not _MAGIC_BASELINE.exists(), reason="stripped Tier-3 archive fixture: magic_number_baseline.json")
def test_production_modules_magic_number_baseline_ratchet() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(_MAGIC_GATE),
            "--root",
            f"profiler={PKG_ROOT}",
            "--baseline",
            str(_MAGIC_BASELINE),
            "--exceptions",
            str(_MAGIC_EXCEPTIONS),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.tier0
def test_token_budget_tables_unique_keys_and_collect_single_timeout_handler() -> None:
    """token_budget_tables has zero duplicate dict keys and collect.py has no duplicate TimeoutError."""
    import ast

    tables_path = PKG_ROOT / "abi" / "token_budget_tables.py"
    tables_tree = ast.parse(tables_path.read_text(encoding="utf-8"), filename=str(tables_path))
    for node in ast.walk(tables_tree):
        if isinstance(node, ast.Dict):
            const_keys = [
                k.value for k in node.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
            ]
            assert len(const_keys) == len(set(const_keys)), "Duplicate key in token_budget_tables"

    collect_path = PKG_ROOT / "capture" / "collect.py"
    collect_tree = ast.parse(collect_path.read_text(encoding="utf-8"), filename=str(collect_path))
    for node in ast.walk(collect_tree):
        if isinstance(node, ast.Try):
            timeout_handlers = 0
            for handler in node.handlers:
                if isinstance(handler.type, ast.Name) and handler.type.id == "TimeoutError":
                    timeout_handlers += 1
                elif isinstance(handler.type, ast.Tuple):
                    timeout_handlers += sum(
                        1 for elt in handler.type.elts
                        if isinstance(elt, ast.Name) and elt.id == "TimeoutError"
                    )
            assert timeout_handlers <= 1, f"Duplicate TimeoutError handler at collect.py:{node.lineno}"
