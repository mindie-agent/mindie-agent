# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Decode case declarations before binding implementation choices."""
from collections.abc import Mapping

from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.catalog.serialization import parse_model_spec
from mindie_agent.sim.schema import runtime_features
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import ModelingError, _unknown
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import SloSpec, WorkloadSpec


def decode_case(value: Case | Mapping) -> Case:
    if not isinstance(value, Mapping):
        case = value
        if not isinstance(case.machine, Hardware):
            return Case(
                parse_hardware(case.machine.to_dict()),
                case.model,
                case.workload,
                Software.from_mapping(case.runtime.to_dict()),
                case.slo,
            )
        return case
    normalized = runtime_features.normalize_case_runtime(value)
    _unknown(
        normalized,
        {"machine", "model", "workload", "runtime", "slo",
         "schema", "structure_variant", "software"},
        "case",
    )
    missing = {"machine", "model", "workload"} - normalized.keys()
    if missing:
        raise ModelingError("case_missing_fields:" + ",".join(sorted(missing)))
    if normalized.get("structure_variant"):
        raise ModelingError("structure_variant_retired:use_model_layer_plans_or_layer_overrides")
    return Case(
        machine=parse_hardware(normalized["machine"]),
        model=parse_model_spec(normalized["model"]),
        workload=WorkloadSpec.from_mapping(normalized["workload"]),
        runtime=Software.from_mapping(normalized.get("runtime", {})),
        slo=SloSpec.from_mapping(normalized.get("slo")),
    )
