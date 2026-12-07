# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Prepare the logical state and weight declarations for native KDA convolution."""

from dataclasses import replace

from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import JsonNull, JsonObject, JsonValue, project_json
from mindie_agent.sim.schema.model import ModelSpec

_CALLER_MODELS_KIMI_K3_NVIDIA_KDA_PY = SourceRef('', '', 'vllm/models/kimi_k3/nvidia/kda.py', '')

CONV = "ascend_causal_conv1d_update"

CONV_SPECULATIVE_WIDTH = 4

CONV_SUPPORTED_WIDTHS = frozenset({2, 3, CONV_SPECULATIVE_WIDTH})

CONV_SOURCE = {
    "path": "data/observations/sources/native-causal-conv-a4a7958",
    "revision": "a4a795857868729fbdbb0118c1e06c8655a7b31b",
    "kernel": "op_kernel/causal_conv1d.h",
    "ranges": ((310, 405), (463, 548), (888, 910), (1008, 1097), (1216, 1288)),
    "dispatch": "op_host/causal_conv1d_tiling_planner.h:25-73",
}

SOURCE_REFS: tuple[SourceRef, ...] = (
    SourceRef(
        "vllm-project/vllm-ascend",
        "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
        "vllm_ascend/ops/kimi_kda.py",
        "af37687463f9b34ca4797bdcefb14c333d3b70b2956d6aa1f15217815d5fbc10",
    ),
)

SOURCE = {
    "caller": {"path": SOURCE_REFS[0].relative_path,
               "sha256": "35365b3b353fc492b4dc5d75b88916431f6802c21bf51b61b4893d39d54f11f3",
               "lines": "233-255,386-430,544-555,635-648"},
    "kernel": CONV_SOURCE,
    "scope": "source_compatible_update_program; capture_binary_identity_unverified",
    "autocontiguous": "csrc/moe/causal_conv1d/op_host/causal_conv1d_def.cpp:24-28",
    "upstream_projection": {
        "path": _CALLER_MODELS_KIMI_K3_NVIDIA_KDA_PY.relative_path, "lines": "470-499",
        "sha256": "3663c3b273abf41e9727e2b1724e87628b64b6a9dc048a2c48d002b1f9085420"},
}


def _history_acceptance(raw: JsonValue) -> JsonObject:
    if raw is None or raw is JsonNull.NULL:
        return {}
    value = project_json(raw)
    if isinstance(value, dict):
        return value
    if not isinstance(value, list):
        raise ModelingError("operator_record_expected:causal_conv_history_acceptance")
    result: JsonObject = {}
    for pair in value:
        if not isinstance(pair, list):
            raise ModelingError("operator_array_expected:causal_conv_history_acceptance")
        name, entry = pair
        if not isinstance(name, str):
            raise ModelingError("operator_text_expected:causal_conv_history_acceptance")
        result[name] = entry
    return result


def prepare_model(model: ModelSpec, runtime: Software) -> ModelSpec:
    prepared: dict[str, JsonObject] = {}
    history = next((
        value for key, value in reversed(model.metadata)
        if key == "causal_conv_history_acceptance"
    ), JsonNull.NULL)
    acceptance = _history_acceptance(history)
    for layer in model.layer_plans:
        if layer.attention != "kda":
            continue
        heads = (layer.linear_key_heads or layer.linear_heads,
                 layer.linear_value_heads or layer.linear_heads)
        if any(count <= 0 or count % runtime.parallel.tp for count in heads):
            raise ModelingError("causal_conv_update_source_requires_integral_local_heads")
        if model.activation_dtype not in {"bf16", "fp16"}:
            raise ModelingError("causal_conv_update_requires_16bit_activation")
        if layer.conv_state_dtype != model.activation_dtype:
            raise ModelingError("causal_conv_update_state_dtype_must_match_activation")
        if layer.conv_kernel not in CONV_SUPPORTED_WIDTHS:
            raise ModelingError("causal_conv_update_requires_width2to4")
        width, elements = layer.conv_width, layer.conv_state_elements
        if width < 1 or elements < 0 or elements % width:
            raise ModelingError("causal_conv_update_state_capacity_not_a_whole_history_row")
        history_slots = elements // width
        if history_slots < layer.conv_kernel - 1:
            raise ModelingError("causal_conv_update_state_history_below_kernel_width")
        index = str(layer.index)
        entry: JsonObject = {
            "dtype": model.activation_dtype,
            "prepared_weight_policy": "retain_original_fp32_checkpoint_weight",
            "state_layout": "slots_history_channels",
            "state_history_slots": history_slots,
            "conv_width": width,
        }
        if index in acceptance:
            accepted = acceptance[index]
            if accepted is JsonNull.NULL:
                accepted = []
            if not isinstance(accepted, list):
                raise ModelingError(f"operator_array_expected:{index}")
            entry["history_acceptance"] = accepted
        prepared[index] = entry
    declarations = {key: project_json(value) for key, value in model.metadata}
    declarations["causal_conv_update"] = {
        "implementation": CONV, "layers": project_json(prepared), "source": project_json(SOURCE),
    }
    return replace(model, metadata=tuple(sorted(declarations.items())))
