# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify retired shims are absent from source, Python API, and wire boundaries."""

import ast
import re
from dataclasses import fields
from importlib import import_module
from pathlib import Path

import pytest
from mindie_agent.sim.ir.cache_abi import CacheDtypeBinding, CacheStateABI
from mindie_agent.sim.ir.feature_plan import (
    GraphCaptureFeatureConfig,
    ParallelShardingFeatureConfig,
    ServingAndOffloadFeatureConfig,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.spec.codec import spec_from_dict
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from scripts.ci.check_sim_decouple import module_findings

pytestmark = pytest.mark.tier0

ROOT = Path(__file__).resolve().parents[3]
LOCAL_TP_KEYS = (
    "q_proj_tp", "o_proj_tp", "dcp_linear_tp", "mlp_tp", "shared_expert_tp",
    "linear_proj_tp", "lm_head_tp", "kda_proj_tp", "lmhead_tp_enable",
)
LOCAL_TP_MODULE_NAMES = (
    "LOCAL_PARALLEL_DEFAULTS", "LOCAL_TP_AXIS_NAMES", "PARALLEL_FEATURE_NAMES",
)
LOCAL_TP_PROPERTIES = (
    "effective_q_proj_tp", "effective_o_proj_tp", "has_local_tp", "local_tp_widths",
)
RETIRED_MODULE_NAMES = {
    "mindie_agent/sim/ir/__init__.py": ("ScopedTpConfig", "GraphCaptureMode", "CacheStateABI"),
    "mindie_agent/sim/ir/feature_plan.py": ("ScopedTpConfig", "GraphCaptureMode"),
    "mindie_agent/sim/schema/runtime_contracts.py": (),
    "mindie_agent/sim/schema/common.py": ("EPLB_VARIANCE_DAMPING",),
    "mindie_agent/sim/schema/parallel.py": LOCAL_TP_MODULE_NAMES,
    "mindie_agent/sim/schema/runtime_features.py": LOCAL_TP_MODULE_NAMES,
    "mindie_agent/sim/ir/memory_ledger.py": ("advance_l2_residency",),
    "mindie_agent/sim/catalog/context_parallel.py": (
        "validate_vllm_ascend_dcp_codomain", "legal_vllm_ascend_dcp_values",
    ),
    "mindie_agent/sim/schema/report.py": ("PENDING_KIND_TO_IMPLEMENT",),
    "mindie_agent/workflows/model_ceiling.py": ("_sim_case_report", "_materialized_workflow_hardware"),
}
RETIRED_SOURCE_NAMES = {
    **RETIRED_MODULE_NAMES,
    "mindie_agent/sim/ir/feature_plan.py": (
        "ScopedTpConfig", "GraphCaptureMode", "finegrained_tp", "FULL_DECODE_ONLY",
    ),
    "mindie_agent/sim/schema/runtime_contracts.py": ("pipeline_microbatches", "enable_dbo", *LOCAL_TP_KEYS),
    "mindie_agent/sim/schema/common.py": ("EPLB_VARIANCE_DAMPING", *LOCAL_TP_KEYS),
    "mindie_agent/sim/schema/parallel.py": (*LOCAL_TP_MODULE_NAMES, *LOCAL_TP_PROPERTIES, *LOCAL_TP_KEYS),
    "mindie_agent/sim/schema/report.py": ("PENDING_KIND_TO_IMPLEMENT", *LOCAL_TP_KEYS),
}


@pytest.mark.parametrize(("path", "names"), RETIRED_SOURCE_NAMES.items())
def test_cutover_names_absent_from_ast_and_strict_findings(path, names):
    tree = ast.parse((ROOT / path).read_bytes(), filename=path)
    spellings = set()
    for node in ast.walk(tree):
        for _, value in ast.iter_fields(node):
            if isinstance(value, str):
                spellings.update(re.findall(r"\b\w+\b", value.casefold()))
    retired = {name.casefold() for name in names}
    assert spellings.isdisjoint(retired), spellings & retired

    findings = tuple(
        finding for finding in module_findings(Path(path), tree, "b4_strict")
        if finding.message.rsplit(" ", 1)[-1].casefold() in retired
    )
    assert not findings, findings


@pytest.mark.parametrize(
    ("path", "name"),
    [(path, name) for path, names in RETIRED_MODULE_NAMES.items() for name in names],
)
def test_retired_module_names_cannot_be_imported(path, name):
    module_name = path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
    module = import_module(module_name)
    assert not hasattr(module, name)
    assert name not in getattr(module, "__all__", ())
    with pytest.raises(ImportError, match=name):
        exec(f"from {module_name} import {name}", {})


@pytest.mark.parametrize(
    ("value", "names"),
    (
        (ParallelShardingFeatureConfig(), ("finegrained_tp",)),
        (Software(), ("pipeline_microbatches", "enable_dbo")),
        (ServingAndOffloadFeatureConfig(), ("enable_dbo",)),
        (ParallelSpec(), (*LOCAL_TP_KEYS, *LOCAL_TP_PROPERTIES)),
    ),
)
def test_retired_fields_and_properties_are_absent(value, names):
    assert {field.name for field in fields(value)}.isdisjoint(names)
    assert all(not hasattr(value, name) for name in names)


@pytest.mark.parametrize("key", LOCAL_TP_KEYS)
def test_legacy_local_tp_keys_are_rejected(key):
    with pytest.raises(ModelingError, match=key):
        ParallelSpec.from_mapping({key: 1})
    with pytest.raises(SimDiagnosticError, match=key):
        spec_from_dict({"model": "qwen3-8b", "hardware": {"sku": "Ascend910_9362"}, "parallel": {key: 1}})

    assert key not in ParallelSpec().to_dict()


@pytest.mark.parametrize("key", ("pipeline_microbatches", "enable_dbo"))
def test_retired_runtime_keys_are_rejected(key):
    with pytest.raises(SimDiagnosticError, match=key):
        spec_from_dict({"model": "qwen3-8b", "hardware": {"sku": "Ascend910_9362"}, "opt": {key: True}})
    assert key not in {f.name for f in fields(Software)}


def test_retired_decode_capture_mode_is_rejected():
    with pytest.raises(ValueError, match="unsupported_capture_mode:FULL_DECODE_ONLY"):
        GraphCaptureFeatureConfig(capture_mode="FULL_DECODE_ONLY")


def test_canonical_replacements_remain_available():
    runtime = Software(pp_microbatches=2)
    assert runtime.pp_microbatches == 2
    assert CacheStateABI is not CacheDtypeBinding
    sharded = ParallelSpec.from_mapping({"dp": 4, "linear_sharding": {"attention_output": 4}})
    assert sharded.linear_sharding.width("attention_output") == 4
    assert ParallelSpec.from_mapping(sharded.to_dict()) == sharded
