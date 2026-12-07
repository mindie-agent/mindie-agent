# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify SIG-03 template coverage, profiler parity, and source pins.

[Role]
  Check the linear-attention and residual-mixer registry shard.
[Invariants]
  Matrix IDs resolve and profiler tensors retain their declared slot order.
[Timeouts & Locks]
  No waits or locks.
[Side-Effect Policy]
  Read repository fixtures without modifying them.
"""

import json
import re
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_registry.cann_linear_conv import TEMPLATES
from mindie_agent.contracts.abi_registry.fla_npu_torch_npu import TEMPLATES as TORCH_TEMPLATES
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import TEMPLATES as VLLM_TEMPLATES
from mindie_agent.contracts.abi_signatures import AbiSignatureRegistry

_PACKAGE = Path(__file__).resolve().parents[3] / "mindie_agent"
_REGISTRY = AbiSignatureRegistry(TEMPLATES)
_COMBINED = AbiSignatureRegistry((*TEMPLATES, *TORCH_TEMPLATES, *VLLM_TEMPLATES))
_PROFILER_OPERATORS = (
    "CausalConv1d",
    "ChunkGatedDeltaRule",
    "FusedRecurrentGatedDeltaRule",
    "RecurrentGatedDeltaRule",
    "HcPre",
    "HcPost",
)


@pytest.mark.parametrize("name", _PROFILER_OPERATORS)
def test_profiler_slot_order(name: str) -> None:
    path = _PACKAGE / "profiler/data/ascend_op_abi_registry.json"
    slots = json.loads(path.read_text(encoding="utf-8"))["operators"][name]["c_abi_slots"]
    template = _COMBINED.get(name)
    assert template is not None
    assert [slot.name for slot in template.inputs] == slots["input_slots"]
    assert [slot.name for slot in template.outputs] == slots["output_slots"]


@pytest.mark.parametrize("arch", ["a2", "a3", "a5"])
def test_cann_and_csrc_matrix_entries_resolve(arch: str) -> None:
    path = _PACKAGE / f"sim/_data/abi/cann_abi_matrix_{arch}.json"
    entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
    matching = [
        entry
        for entry in entries
        if entry["backend_kind"] in {"cann_aclnn", "vllm_ascend_csrc"}
        and entry["role"]
        in {"linear_attention", "residual_mixer", "hyper_connections", "recoverssm"}
    ]
    assert matching
    for entry in matching:
        abi_id = entry["abi_id"]
        if entry["backend_kind"] == "cann_aclnn":
            assert _REGISTRY.get(abi_id) is not None, abi_id
        template = _COMBINED.resolve(name=abi_id)
        assert template is not None, abi_id
        assert _COMBINED.resolve(name=entry["symbol_or_kernel"]) == template


def test_vllm_callsite_pins_are_declared_attrs() -> None:
    for template in TEMPLATES:
        kinds = {attr.name: attr.value_kind for attr in template.attrs}
        for pin in template.callsite_attrs_for("vllm-ascend"):
            assert kinds[pin.attr_name] == pin.value_kind
            assert re.fullmatch(r"vllm-ascend:[^#]+#L[1-9][0-9]*", pin.source_ref)

    template = _REGISTRY.get("aclnnTextGatedResidual")
    assert template is not None
    (pin,) = template.callsite_attrs_for("vllm-ascend")
    assert (pin.attr_name, pin.value) == ("need_backward", False)
    assert pin.source_ref == "vllm-ascend:vllm_ascend/models/qwen4_exp/hc_fused.py#L81"


def test_native_state_and_metadata_slots() -> None:
    template = _REGISTRY.get("aclnnRecurrentGatedDeltaRule")
    assert template is not None
    state = template.inputs[4]
    assert (state.name, state.c_name, state.optional) == ("state", "stateRef", False)
    assert [slot.c_name for slot in template.outputs] == ["out"]

    template = _REGISTRY.get("aclnnChunkKdaFwd")
    assert template is not None
    assert {attr.name for attr in template.attrs if attr.value_kind == "int_array"} == {
        "cu_seqlens",
        "chunk_indices",
    }
    assert template.inputs[-1].undefined_means_null
