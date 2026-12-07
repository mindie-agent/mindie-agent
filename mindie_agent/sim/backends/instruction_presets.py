# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Opt-in source-bounded instruction capacity declarations.

[Role] Expand an explicit preset into neutral owner/pipe service metadata.
[Invariants] Sort32 is a full 32-element AscendC API repeat, not a Sort macro
  or native ISA issue. Theoretical throughput supplies no dependency latency.
  SKU clocks are declarations; no rate is enabled merely by choosing a SKU.
[Timeouts & Locks] Bounded metadata arithmetic; no waits or locks.
[Side-Effect Policy] Return new mappings; no device, file or network access.
"""
from collections.abc import Mapping
from copy import deepcopy

from mindie_agent.sim.ir.total_values import JsonNull, JsonObject, JsonValue
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import is_wire_null, wire_array, wire_mapping, wire_number


_REVISION = "56500ea0dc219380f50f4a17ce73ef5264f830fc"
_ROOT = "data/observations/sources/arch3510-physical-services/register-evidence/platform-units/"
_SOURCES = (
    ("vector_instruction_theoretical_perf_summary.md",
     "0d68bf9fb2584e21ca64bc3f4ab6643241186cedbf6d5e93a6f07901900c6600"),
    ("api_pipeline_type_summary.md",
     "04904132d7f803ab82a1c87297b6c9616fc6618f252ed08d92e7595872b82b02"),
)


def expand_instruction_presets(device: JsonObject, profile: Mapping[str, JsonValue], sku: str) -> JsonObject:
    """Resolve selected source bounds after the final per-device override."""
    arch = wire_mapping(device.get("compute_arch", {}), "ascend_compute_arch_invalid")
    presets = arch.get("presets", [])
    if is_wire_null(presets) or not presets:
        return device
    data = deepcopy(device)
    arch = wire_mapping(data["compute_arch"], "ascend_compute_arch_invalid")
    services = wire_mapping(arch.setdefault("instruction_services", {}), "ascend_instruction_services_invalid")
    clock = arch.get("clock_hz", JsonNull.NULL)
    if is_wire_null(clock):
        source = wire_mapping(profile["source"], "ascend_profile_source_invalid")
        configured = wire_mapping(source["declaration"], "ascend_profile_declaration_invalid")
        clock = wire_number(configured["configured_clock_mhz"], "configured_clock_mhz") * 1e6
        clock_source: JsonObject = {"kind": "sku_configuration", "sku": sku,
                        "field": "source.declaration.configured_clock_mhz"}
    else:
        clock_source = {"kind": "explicit_configuration", "field": "compute_arch.clock_hz"}
    for preset in wire_array(arch.pop("presets"), "instruction_service_presets_invalid"):
        if preset != "ascend_sort32_spec" or profile["architecture"] not in ("A2", "A3", "A5"):
            raise ModelingError(f"instruction_service_preset_unknown:{preset}")
        declaration: JsonObject = {
            "unit": "blocks32", "owner_axis": "vector", "resource": "vector",
            "cycles_per_unit": 16, "clock_hz": clock,
            "provenance": {
                "kind": "isa_spec_bound",
                "spec_level": "AscendC_API_theoretical_throughput",
                "api": "Sort32", "dtypes": ["half", "float"],
                "elements_per_cycle": 2, "elements_per_unit": 32,
                "pipeline": "AIV/PIPE_V", "clock": clock_source,
                "domain": "full independent Sort32 repeats; excludes Sort macro and MrgSort",
                "interpretation": "capacity bound, not ISA issue or completion latency",
                "sources": [{"path": _ROOT + name, "sha256": digest,
                             "revision": _REVISION,
                             "url": "https://raw.githubusercontent.com/hicann/asc-devkit/"
                                    + _REVISION + "/docs/zh/api/appendix/" + name}
                            for name, digest in _SOURCES],
            },
        }
        explicit = wire_mapping(services.get("vbitsort32", {}), "instruction_service_vbitsort32_invalid")
        if "per_owner_rate" in explicit or "issue_ns" in explicit:
            declaration.pop("cycles_per_unit")
            declaration.pop("clock_hz")
            declaration["provenance"] = {"kind": "explicit_capacity_override",
                                       "preset": preset}
        services["vbitsort32"] = {**declaration, **explicit}
    return data
