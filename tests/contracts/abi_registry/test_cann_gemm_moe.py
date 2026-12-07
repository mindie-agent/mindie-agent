# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the CANN GEMM and MoE signature shard against the checked-in catalogs.

[Role]
  Check registry identity, native slot metadata, and profiler and simulator coverage.

[Invariants]
  The profiler's declared projections retain their slot names and order.

[Timeouts & Locks]
  None.

[Side-Effect Policy]
  Read local JSON fixtures without mutating them or contacting a device.
"""

import json
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_registry.cann_gemm_moe import TEMPLATES
from mindie_agent.contracts.abi_signatures import AbiSignatureRegistry

_DATA_ROOT = Path(__file__).resolve().parents[3] / "mindie_agent"
_REGISTRY = AbiSignatureRegistry(TEMPLATES)
_REQUIRED = {
    "aclnnMatmul",
    "aclnnTransposeBatchMatMul",
    "aclnnQuantMatmulV4",
    "aclnnQuantMatmulV5",
    "aclnnWeightQuantBatchMatmulV2",
    "aclnnFusedMatmul",
    "aclnnGroupedMatmul",
    "aclnnGroupedMatmulV4",
    "aclnnGroupedMatmulSwigluQuant",
    "aclnnGroupedMatmulSwigluQuantV2",
    "aclnnGroupedMatmulSwigluQuantWeightNzV2",
    "aclnnMatmulWeightNz",
    "MoeInitRoutingV2",
    "aclnnMoeInitRoutingQuantV2",
    "MoeFinalizeRoutingV2",
    "aclnnMoeGatingTopK",
    "aclnnMoeGatingTopKSoftmaxV2",
    "aclnnMoeTokenPermute",
    "aclnnMoeTokenUnpermute",
}
_PROFILER_IDS = {
    "aclnnMatmul": "aclnnMatmul",
    "aclnnQuantMatmulV4": "aclnnQuantMatmulV4",
    "aclnnGroupedMatmulV4": "aclnnGroupedMatmulV4",
    "GroupedMatmulSwigluQuant": "aclnnGroupedMatmulSwigluQuant",
    "MoeInitRoutingV2": "MoeInitRoutingV2",
    "MoeFinalizeRoutingV2": "MoeFinalizeRoutingV2",
    "MoeGatingTopKSoftmax": "aclnnMoeGatingTopKSoftmaxV2",
}


def test_templates_resolve_with_consistent_metadata():
    assert all(_REGISTRY.resolve(name=name) is not None for name in _REQUIRED)
    assert {template.family for template in TEMPLATES} == {"matrix", "grouped_moe", "moe_routing"}
    for template in TEMPLATES:
        assert template.ecosystem == "cann_aclnn"
        for alias in template.aliases:
            assert _REGISTRY.resolve(name=alias) is template
        for direction, slots in (("input", template.inputs), ("output", template.outputs)):
            assert slots
            for slot in slots:
                assert slot.direction == direction
                assert slot.c_name
                assert not slot.undefined_means_null or slot.optional
        attrs = {attr.name: attr.value_kind for attr in template.attrs}
        for fixed in template.callsite_fixed_attrs:
            assert attrs[fixed.attr_name] == fixed.value_kind
            assert fixed.framework == "vllm-ascend"
            path, line = fixed.source_ref.removeprefix("vllm-ascend:").split("#L")
            assert path.startswith("vllm_ascend/")
            assert int(line) > 0


def test_profiler_slot_order():
    path = _DATA_ROOT / "profiler/data/ascend_op_abi_registry.json"
    operators = json.loads(path.read_text(encoding="utf-8"))["operators"]
    for name, abi_id in _PROFILER_IDS.items():
        template = _REGISTRY.get(abi_id)
        assert template is not None, name
        slots = operators[name]["c_abi_slots"]
        assert [slot.name for slot in template.inputs] == slots["input_slots"], name
        assert [slot.name for slot in template.outputs] == slots["output_slots"], name


@pytest.mark.parametrize("arch", ["a2", "a3", "a5"])
def test_simulator_catalog_coverage(arch):
    path = _DATA_ROOT / f"sim/_data/abi/cann_abi_matrix_{arch}.json"
    entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
    prefixes = (
        "aclnnMatmul",
        "aclnnTransposeBatchMatMul",
        "aclnnQuantMatmul",
        "aclnnGroupedMatmul",
        "aclnnMoeGating",
        "aclnnMoeToken",
        "aclnnMoeInitRouting",
        "aclnnMoeFinalizeRouting",
    )
    covered = set()
    for entry in entries:
        if entry["backend_kind"] != "cann_aclnn":
            continue
        symbol = entry["symbol_or_kernel"]
        if entry["abi_id"] not in _REQUIRED and not symbol.startswith(prefixes):
            continue
        assert _REGISTRY.resolve(name=symbol) is not None, entry["entry_id"]
        assert _REGISTRY.resolve(name=entry["abi_id"]) is not None, entry["entry_id"]
        covered.add(entry["abi_id"])

    assert {"aclnnMatmul", "aclnnQuantMatmulV4", "aclnnGroupedMatmul"} <= covered


def test_distinct_native_signatures():
    quant_v4 = _REGISTRY.get("aclnnQuantMatmulV4")
    quant_v5 = _REGISTRY.get("aclnnQuantMatmulV5")
    assert quant_v4 is not None and quant_v5 is not None
    assert len(quant_v4.inputs) == 6
    assert [slot.c_name for slot in quant_v5.inputs] == [
        "x1",
        "x2",
        "x1Scale",
        "x2Scale",
        "yScale",
        "x1Offset",
        "x2Offset",
        "yOffset",
        "bias",
    ]

    grouped = _REGISTRY.get("aclnnGroupedMatmul")
    grouped_v4 = _REGISTRY.get("aclnnGroupedMatmulV4")
    assert grouped is not None and grouped_v4 is not None
    assert "group_list" not in {slot.name for slot in grouped.inputs}
    assert ("group_list", "int_array") in {(attr.name, attr.value_kind) for attr in grouped.attrs}
    group_list = next(slot for slot in grouped_v4.inputs if slot.name == "group_list")
    assert group_list.undefined_means_null and not group_list.is_list
    assert all(slot.is_list for slot in grouped_v4.outputs)
    assert {
        fixed.attr_name: fixed.value for fixed in grouped_v4.callsite_attrs_for("vllm_ascend")
    } == {
        "split_item": 2,
        "group_type": 0,
        "group_list_type": 1,
    }

    native = _REGISTRY.get("aclnnGroupedMatmulSwigluQuantV2")
    assert native is not None
    assert native.inputs[1].is_list
    assert len(native.inputs) == 8
    assert _REGISTRY.resolve(name="aclnnGroupedMatmulSwigluQuantWeightNzV2") is native
