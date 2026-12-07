# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Static inspection of MindIE Service launchers and JSON configuration."""

from __future__ import annotations

import re
import shlex

from mindie_agent.sim.schema.json_wire import JsonObject, JsonValue, decode_json_object, is_wire_null, wire_mapping

_CONFIG_KEYS = {
    "ServerConfig": ("port", "managementPort", "metricsPort", "httpsEnabled", "inferMode"),
    "BackendConfig": ("backendName", "modelInstanceNumber", "npuDeviceIds", "multiNodesInferEnabled"),
    "ModelDeployConfig": ("maxSeqLen", "maxInputTokenLen", "truncation"),
    "ScheduleConfig": ("maxBatchSize", "cacheBlockSize", "maxPrefillBatchSize", "maxPrefillTokens"),
}
_VARIABLE = re.compile(r"\$\{?([A-Za-z_]\w*)")
_ENV_KEYS = {
    "WORLD_SIZE", "ASCEND_RT_VISIBLE_DEVICES", "NPU_MEMORY_FRACTION",
    "MINDIE_ASYNC_SCHEDULING_ENABLE", "HCCL_OP_EXPANSION_MODE",
}


def matches(source: str) -> bool:
    return bool(re.search(r"(?:\bmindieservice_daemon\b|[\"']ServerConfig[\"']\s*:|^\s*ServerConfig\s*:)", source, re.M))


def _yaml_config(source: str) -> JsonObject:
    """Read the scalar facts declared by the service configuration."""
    facts: JsonObject = {}
    keys = {key for section in _CONFIG_KEYS.values() for key in section}
    keys.update(("modelName", "worldSize", "backendType"))
    for match in re.finditer(r"^[ 	]*(?:-[ 	]+)?(\w+)[ 	]*:[ 	]*([^\r\n#]+)", source, re.M):
        key, raw = match.groups("")
        if key == "modelWeightPath":
            facts["checkpoint_declared"] = True
        elif key in keys:
            value = raw.strip().strip("'\"")
            if re.fullmatch(r"[A-Za-z0-9_.-]+", value):
                facts[key] = value
    return facts


def _substitutions(source: str) -> list[JsonValue]:
    return [name for name in sorted({match.groups("")[0] for match in _VARIABLE.finditer(source)})]


def extract(source: str) -> JsonObject:
    if source.lstrip().startswith("{"):
        config = decode_json_object(source)
        backend = wire_mapping(config.get("BackendConfig", {}), "BackendConfig")
        deploy = wire_mapping(backend.get("ModelDeployConfig", {}), "ModelDeployConfig")
        sections = {
            "ServerConfig": wire_mapping(config.get("ServerConfig", {}), "ServerConfig"),
            "BackendConfig": backend,
            "ModelDeployConfig": deploy,
            "ScheduleConfig": wire_mapping(backend.get("ScheduleConfig", {}), "ScheduleConfig"),
        }
        facts: JsonObject = {
            section: {key: values[key] for key in _CONFIG_KEYS[section] if key in values}
            for section, values in sections.items()
        }
        rows = deploy.get("ModelConfig", [])
        if not isinstance(rows, list):
            raise ValueError("ModelConfig must be a list")
        models = [wire_mapping(row, "ModelConfig entry") for row in rows]
        facts["models"] = [
            {key: model[key] for key in ("modelName", "worldSize", "backendType", "modelInstanceType")
             if key in model} | {"checkpoint_declared": bool(model.get("modelWeightPath")) and not is_wire_null(model["modelWeightPath"])}
            for model in models
        ]
        return {"source_format": "service_config", "declared": facts, "unresolved_substitutions": _substitutions(source)}
    if re.search(r"^\s*ServerConfig\s*:", source, re.M):
        return {"source_format": "service_config", "declared": _yaml_config(source),
                "unresolved_substitutions": _substitutions(source)}

    env: JsonObject = {}
    unresolved_env: set[str] = set()
    for match in re.finditer(r"^\s*(?:export\s+)?([A-Z_]\w*)=(.+)$", source, re.M):
        name, raw = match.groups("")
        if name not in _ENV_KEYS:
            continue
        words = shlex.split(raw, comments=True)
        if words and re.fullmatch(r"[A-Za-z0-9_.,+-]+", words[0]):
            env[name] = words[0]
        unresolved_env.update(match.groups("")[0] for match in _VARIABLE.finditer(raw))
    unresolved_values: list[JsonValue] = [name for name in sorted(unresolved_env)]
    return {"source_format": "bash", "declared": {"entrypoint": "mindieservice_daemon", "environment": env},
            "unresolved_substitutions": unresolved_values, "missing_inputs": ["service_config"]}
