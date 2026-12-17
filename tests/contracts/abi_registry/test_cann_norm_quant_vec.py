# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the SIG-04 CANN ABI templates.

[Role]
  Check namespace coverage, profiler parity, and source-grounded metadata.

[Invariants]
  Use checked-in catalog fixtures and require exact ordered profiler slot names.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  Read the profiler and simulation fixtures without modifying them.
"""

import json
from pathlib import Path

from mindie_agent.contracts.abi_registry.cann_norm_quant_vec import TEMPLATES

_DATA_ROOT = Path(__file__).resolve().parents[3] / "mindie_agent"
_BY_ID = {template.abi_id: template for template in TEMPLATES}
_MATRIX_OPS = {
    "AddRmsNormDynamicMxQuant",
    "AddRmsNormDynamicQuant",
    "Cat",
    "Clamp",
    "ClippedSwiglu",
    "ConstantPadNd",
    "DequantSituQuant",
    "DequantSwigluQuant",
    "DynamicBlockQuantV2",
    "GemmaRmsNorm",
    "Index",
    "IndexerQuantCache",
    "InplaceZero",
    "KvCompressEpilog",
    "KvRmsNormRopeCacheV2",
    "SwiGlu",
    "SwiGluQuant",
}
_OTHER_OPS = {
    "AddLayerNorm",
    "AddRmsNorm",
    "AddRmsNormDynamicQuantV2",
    "AddRmsNormQuant",
    "Adds",
    "ApplyRotaryPosEmb",
    "ApplyRotaryPosEmbV2",
    "Cast",
    "DynamicQuant",
    "DynamicQuantV2",
    "GeGlu",
    "GeScalar",
    "GtScalar",
    "IndexSelect",
    "InplaceCopy",
    "InplaceFillScalar",
    "InplacePartialRotaryMul",
    "LayerNorm",
    "Muls",
    "Repeat",
    "RmsNorm",
    "Round",
    "ScatterPaKvCache",
    "Silu",
    "Subs",
}


def test_namespace() -> None:
    assert len(TEMPLATES) == len(_BY_ID)
    assert "aclnnScatterPaKvCache" in _BY_ID
    assert set(_BY_ID) == {f"aclnn{name}" for name in _MATRIX_OPS | _OTHER_OPS}
    for template in TEMPLATES:
        assert template.ecosystem == "cann_aclnn"
        assert all(slot.direction == "input" for slot in template.inputs)
        assert all(slot.direction == "output" for slot in template.outputs)


def test_profiler_slot_parity() -> None:
    path = _DATA_ROOT / "profiler/data/ascend_op_abi_registry.json"
    operators = json.loads(path.read_text(encoding="utf-8"))["operators"]
    shared_ids = _BY_ID.keys() & operators.keys()
    assert {"aclnnSwiGlu", "aclnnApplyRotaryPosEmbV2"} <= shared_ids
    for abi_id in shared_ids:
        template = _BY_ID[abi_id]
        slots = operators[abi_id]["c_abi_slots"]
        assert [slot.name for slot in template.inputs] == slots["input_slots"], abi_id
        assert [slot.name for slot in template.outputs] == slots["output_slots"], abi_id


def test_matrix_coverage() -> None:
    assigned = {f"aclnn{name}" for name in _MATRIX_OPS | _OTHER_OPS}
    for arch in ("a2", "a3", "a5"):
        path = _DATA_ROOT / f"sim/_data/abi/cann_abi_matrix_{arch}.json"
        entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
        matching = {entry["abi_id"] for entry in entries} & assigned
        assert {f"aclnn{name}" for name in _MATRIX_OPS} <= matching
        assert matching <= _BY_ID.keys()


def test_tensor_lists_and_inplace_signatures() -> None:
    (cat_input,) = _BY_ID["aclnnCat"].inputs
    assert cat_input.c_name == "tensors"
    assert cat_input.is_list and not cat_input.optional

    _, indices = _BY_ID["aclnnIndex"].inputs
    assert indices.c_name == "indices" and indices.is_list

    copy = _BY_ID["aclnnInplaceCopy"]
    assert tuple(slot.c_name for slot in copy.inputs) == ("selfRef", "src")
    assert copy.outputs == ()


def test_versioned_quant_slots() -> None:
    group_index = _BY_ID["aclnnDynamicQuantV2"].inputs[-1]
    assert group_index.c_name == "groupIndexOptional"
    assert group_index.optional and group_index.undefined_means_null
    assert _BY_ID["aclnnDynamicQuantV2"].outputs[-1].c_name == "offsetOut"

    v2 = _BY_ID["aclnnAddRmsNormDynamicQuantV2"]
    assert v2.inputs[-1].c_name == "betaOptional"
    assert tuple(slot.c_name for slot in v2.outputs) == (
        "y1Out",
        "y2Out",
        "xOut",
        "scale1Out",
        "scale2Out",
    )


def test_vllm_ascend_callsite_attrs() -> None:
    for abi_id, attr, value, source in (
        (
            "aclnnSwiGlu",
            "dim",
            -1,
            "vllm-ascend:vllm_ascend/_310p/fused_moe/fused_moe.py#L94",
        ),
        (
            "aclnnInplacePartialRotaryMul",
            "rotary_mode",
            1,
            "vllm-ascend:vllm_ascend/device/device_op.py#L231",
        ),
    ):
        template = _BY_ID[abi_id]
        (fixed,) = template.callsite_attrs_for("vllm-ascend")
        assert (fixed.attr_name, fixed.value, fixed.source_ref) == (attr, value, source)
        assert fixed.value_kind == next(
            spec.value_kind for spec in template.attrs if spec.name == attr
        )
        assert template.callsite_attrs_for("torch-npu") == ()
