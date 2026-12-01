# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Translate solver and case launch facts through the runtime stack codecs."""
from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from .workflow_catalog import normalize_hardware_probe

LAUNCH_CONFIG_SCHEMA = "mindie-sim.launch-config/1"


def _extract_launch_facts(plan_or_solution: Mapping[str, Any]) -> dict[str, Any]:
    facts = deepcopy(dict(plan_or_solution))
    rec = facts.get("recommended_deployment") or {}
    best = rec.get("best_configuration") or rec.get("best_colocated") or rec.get("best_pd")
    if best:
        facts = {**facts, **best}

    if "machine" in facts and isinstance(facts.get("model"), Mapping):
        par = (facts.get("runtime") or {}).get("parallel") or {}
        facts = {
            "model_name": facts["model"].get("name") or "model",
            "sku": facts["machine"].get("sku") or "Ascend910_9392",
            "hardware": facts["machine"].get("sku") or "Ascend910_9392",
            "tp": int((par or {}).get("tp") or 1),
            "dp": int((par or {}).get("dp") or 1),
            "ep": int((par or {}).get("ep") or 1),
            "pp": int((par or {}).get("pp") or 1),
            "dcp": int((par or {}).get("cp", par.get("dcp", 1))),
            "pcp": int((par or {}).get("pcp") or 1),
            "deployment_mode": facts.get("deployment_mode") or "colocated",
        }

    nested_par = facts.get("parallel") or {}
    for axis in _AXES:
        value = nested_par.get("cp", nested_par.get(axis)) if axis == "dcp" else nested_par.get(axis)
        if value is not None:
            facts.setdefault(axis, int(value))

    sku_val = str(
        facts.get("sku")
        or facts.get("hardware_sku")
        or facts.get("hardware")
        or "Ascend910_9392"
    )
    hw = normalize_hardware_probe(sku_val)
    if hw["supported"]:
        facts["sku"] = hw["sku"]
        facts["hardware"] = hw["sku"]
        facts["hardware_sku"] = hw["sku"]
    else:
        facts.setdefault("hardware", sku_val)
        facts.setdefault("hardware_sku", sku_val)
    model_field = facts.get("model")
    if not facts.get("model_name"):
        facts["model_name"] = (
            str(model_field.get("name") or "model")
            if isinstance(model_field, Mapping)
            else str(model_field or "model")
        )
    return facts


def _inject_runtime_binding_into_script(
    script: str,
    runtime_binding: Mapping[str, Any] | None,
) -> str:
    if not runtime_binding:
        return script
    env_prefix_lines: list[str] = []
    if runtime_binding.get("set_env_sh"):
        env_prefix_lines.append(f'source "{runtime_binding["set_env_sh"]}"')
    if runtime_binding.get("ascend_rt_visible_devices"):
        env_prefix_lines.append(
            f'export ASCEND_RT_VISIBLE_DEVICES="{runtime_binding["ascend_rt_visible_devices"]}"'
        )
    for env_key in ("hccl_socket_ifname", "gloo_socket_ifname", "tp_socket_ifname", "hccl_if_ip"):
        if runtime_binding.get(env_key):
            env_prefix_lines.append(f'export {env_key.upper()}="{runtime_binding[env_key]}"')
    if runtime_binding.get("profiler_dir"):
        env_prefix_lines.append(f'export VLLM_TORCH_PROFILER_DIR="{runtime_binding["profiler_dir"]}"')

    rendered = script
    extra_flags: list[str] = []
    if runtime_binding.get("host") and "--host " not in rendered:
        extra_flags.append(f'--host {runtime_binding["host"]}')
    if runtime_binding.get("port") and "--port " not in rendered:
        extra_flags.append(f'--port {int(runtime_binding["port"])}')
    if runtime_binding.get("served_model_name") and "--served-model-name " not in rendered:
        extra_flags.append(f'--served-model-name "{runtime_binding["served_model_name"]}"')
    if runtime_binding.get("trust_remote_code") and "--trust-remote-code" not in rendered:
        extra_flags.append("--trust-remote-code")
    if runtime_binding.get("enable_chunked_prefill") is True and "--enable-chunked-prefill" not in rendered:
        extra_flags.append("--enable-chunked-prefill")

    if extra_flags:
        rendered = rendered.rstrip() + " \\\n  " + " \\\n  ".join(extra_flags) + "\n"
    if env_prefix_lines:
        marker = "set -euo pipefail\n"
        block = "\n".join(env_prefix_lines) + "\n"
        if marker in rendered:
            rendered = rendered.replace(marker, marker + "\n" + block, 1)
        else:
            rendered = block + rendered
    return rendered


def render_stack_launch_config(
    plan_or_solution: Mapping[str, Any],
    *,
    stack: str = "vllm-ascend",
    runtime_binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render runnable stack launch scripts without emitting invalid CLI flags."""
    facts = _extract_launch_facts(plan_or_solution)
    norm_stack = str(stack or "vllm-ascend").strip().lower().replace("_", "-")
    dep_mode = str(facts.get("deployment_mode") or "colocated")
    warnings: list[str] = []

    if norm_stack in {"vllm-ascend", "vllm"}:
        return _render_vllm(facts, dep_mode, runtime_binding)

    model_target = str(
        (runtime_binding or {}).get("model_path") or facts.get("model_path") or f"/weights/{facts['model_name']}"
    )
    tp = int(facts.get("tp") or 1)
    dp = int(facts.get("dp") or 1)
    ep = int(facts.get("ep") or 1)
    pp = int(facts.get("pp") or 1)
    if norm_stack == "sglang":
        lines = [
            "#!/usr/bin/env bash",
            f"# Generated by mindie_sim workflow_facade (stack=sglang, sku={facts['sku']})",
            "set -euo pipefail",
            f'python3 -m sglang.launch_server --model-path "{model_target}" --device npu '
            f"--tp-size {tp} --dp-size {dp} --pp-size {pp}"
            + (f" --ep-size {ep}" if ep > 1 else ""),
        ]
        script_txt = "\n".join(lines) + "\n"
        warnings.append("template_launch_sheet_verify_flags_on_target_sglang")
        return {
            "schema": LAUNCH_CONFIG_SCHEMA,
            "stack": "sglang",
            "deployment_mode": dep_mode,
            "script": script_txt,
            "scripts": {dep_mode: script_txt},
            "codec_verified": False,
            "runtime_binding_applied": bool(runtime_binding),
            "warnings": warnings,
        }

    if norm_stack == "mindie-llm":
        cfg_patch = {
            "ModelDeployConfig": {
                "ModelConfig": [
                    {
                        "modelName": facts["model_name"],
                        "modelWeightPath": model_target,
                        "worldSize": tp * dp * pp,
                        "tp": tp,
                        "dp": dp,
                        "moe_ep": ep,
                        "pp": pp,
                    }
                ]
            }
        }
        script_txt = json.dumps(cfg_patch, indent=2, ensure_ascii=False) + "\n"
        warnings.append("template_launch_sheet_verify_flags_on_target_mindie_llm")
        return {
            "schema": LAUNCH_CONFIG_SCHEMA,
            "stack": "mindie-llm",
            "deployment_mode": dep_mode,
            "script": script_txt,
            "scripts": {dep_mode: script_txt},
            "config_patch": cfg_patch,
            "codec_verified": False,
            "runtime_binding_applied": bool(runtime_binding),
            "warnings": warnings,
        }

    raise ValueError(f"Unsupported runtime stack for launch config rendering: {stack!r}")


_AXES = ("tp", "dp", "ep", "pp", "dcp", "pcp")


def _render_vllm(
    facts: Mapping[str, Any], mode: str, runtime_binding: Mapping[str, Any] | None,
) -> dict[str, Any]:
    from mindie_agent.sim.stacks.registry import get_stack

    codec = get_stack("vllm-ascend").launch_codec
    roles = {"prefill": "pd_prefill", "decode": "pd_decode"} if mode == "pd_disaggregated" else {mode: mode}
    global_binding = facts.get("runtime_binding") or {}
    caller_binding = runtime_binding or {}
    scripts = {}
    warnings = []
    binding_applied = False
    for label, role in roles.items():
        short_role = role.removeprefix("pd_")
        role_facts = {
            **facts, **(facts.get(f"{short_role}_parallel") or {}),
            "deployment_mode": role, "role": role,
        }
        role_parallel = facts.get(f"{short_role}_parallel") or {}
        if "cp" in role_parallel:
            role_facts["dcp"] = role_parallel["cp"]
        sku = facts.get(f"{short_role}_sku") or facts["hardware_sku"]
        role_facts["hardware_sku"] = normalize_hardware_probe(sku)["sku"]
        binding = {
            **_role_binding(global_binding, short_role, role),
            **(facts.get(f"{short_role}_runtime_binding") or {}),
            **_role_binding(caller_binding, short_role, role),
        }
        if binding.get("model_path"):
            role_facts["model_ref"] = binding["model_path"]
        script = codec.render_launch_config(role_facts)
        script = _inject_runtime_binding_into_script(script, binding)
        ingress = codec.parse_launch_config(script)
        parallel = ingress.parallel
        rendered = (parallel.tp, parallel.dp, parallel.ep, parallel.pp, parallel.dcp, parallel.pcp)
        expected = tuple(int(role_facts.get(axis) or 1) for axis in _AXES)
        if expected != rendered:
            warnings.append(f"launch_codec_axis_mismatch:{label}:expected={expected}:rendered={rendered}")
        if role.startswith("pd_") and ingress.deployment_mode_hint != role:
            warnings.append(f"launch_codec_role_mismatch:{label}:rendered={ingress.deployment_mode_hint}")
        scripts[label] = script
        binding_applied |= bool(binding)
    return {
        "schema": LAUNCH_CONFIG_SCHEMA, "stack": "vllm-ascend", "deployment_mode": mode,
        "script": next(iter(scripts.values())), "scripts": scripts,
        "codec_verified": not warnings, "runtime_binding_applied": binding_applied, "warnings": warnings,
    }


def _role_binding(binding: Mapping[str, Any], label: str, role: str) -> dict[str, Any]:
    return {
        **{key: value for key, value in binding.items()
           if key not in {"prefill", "decode", "pd_prefill", "pd_decode", "colocated"}},
        **(binding.get(label) or binding.get(role) or {}),
    }
