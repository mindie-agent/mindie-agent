# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the CATLASS and standalone AscendC template shard.

[Role]
  Check shard ownership, registry resolution, and declared tensor contracts.
[Invariants]
  Read repository fixtures without importing simulator or profiler code.
[Timeouts & Locks]
  No waits, timers, or locks.
[Side-Effect Policy]
  Read fixture JSON and inspect immutable signature templates.
"""

import json
from pathlib import Path

from mindie_agent.contracts.abi_registry.catlass_ascendc import TEMPLATES
from mindie_agent.contracts.abi_signatures import AbiSignatureRegistry

_ROOT = Path(__file__).resolve().parents[3]
_REQUIRED_IDS = {
    "catlass_grouped_gemm_bf16",
    "catlass_epilogue_dual_level_quant_mx",
    "CatlassMatmulAddFfn",
    "ascendc::deep_gemm",
    "ascendc::deepep_dispatch",
    "ascendc::deepep_combine",
    "ascendc::megamoe",
}


def _owns(abi_id: str) -> bool:
    return abi_id.lower().startswith("catlass") or abi_id.startswith("ascendc::")


def test_shard_ownership_and_tensor_flags() -> None:
    by_id = {template.abi_id: template for template in TEMPLATES}
    assert len(by_id) == len(TEMPLATES)
    assert by_id.keys() >= _REQUIRED_IDS
    for template in TEMPLATES:
        assert _owns(template.abi_id)
        expected_ecosystem = "ascendc" if template.abi_id.startswith("ascendc::") else "catlass"
        assert template.ecosystem == expected_ecosystem
        assert template.inputs and template.outputs
        for direction, slots in (("input", template.inputs), ("output", template.outputs)):
            for slot in slots:
                assert slot.direction == direction
                assert slot.name and slot.c_name and slot.role
                if slot.undefined_means_null:
                    assert slot.optional


def test_sim_matrix_resolves_every_owned_entry() -> None:
    registry = AbiSignatureRegistry(TEMPLATES)
    for chip in ("a2", "a3", "a5"):
        path = _ROOT / f"mindie_agent/sim/_data/abi/cann_abi_matrix_{chip}.json"
        matrix = json.loads(path.read_text(encoding="utf-8"))
        seen = set()
        for entry in matrix["entries"]:
            abi_id = entry["abi_id"]
            if not _owns(abi_id):
                continue
            seen.add(abi_id)
            template = registry.get(abi_id)
            assert template is not None, (chip, abi_id)
            assert registry.resolve(name=entry["symbol_or_kernel"]) is template
            if abi_id == "catlass_epilogue_dual_level_quant_mx":
                assert [slot.name for slot in template.inputs] == ["x"]
                output_names = [slot.name for slot in template.outputs]
                for allowed in entry["allowed_output_tuples"]:
                    assert output_names == [spec.split(":", 1)[0] for spec in allowed]
        assert {abi_id for abi_id in _REQUIRED_IDS if abi_id.lower().startswith("catlass")} <= seen


def test_profiler_slot_order_for_matching_operators() -> None:
    registry = AbiSignatureRegistry(TEMPLATES)
    path = _ROOT / "mindie_agent/profiler/data/ascend_op_abi_registry.json"
    profiler = json.loads(path.read_text(encoding="utf-8"))
    for name, spec in profiler["operators"].items():
        template = registry.resolve(name=name)
        if template is None and not _owns(name):
            continue
        assert template is not None, name
        slots = spec["c_abi_slots"]["slot_specs"]
        assert [slot.name for slot in template.inputs] == [slot["name"] for slot in slots["inputs"]]
        assert [slot.name for slot in template.outputs] == [
            slot["name"] for slot in slots["outputs"]
        ]


def test_deepep_epilogue_slot_order_and_nullable_outputs() -> None:
    registry = AbiSignatureRegistry(TEMPLATES)
    dispatch = registry.get("ascendc::deepep_dispatch_copy_epilogue")
    combine = registry.get("ascendc::deepep_combine_reduce_epilogue")
    assert dispatch is not None
    assert combine is not None
    assert [slot.c_name for slot in dispatch.outputs] == [
        "recv_x",
        "recv_sf",
        "recv_topk_weights",
        "recv_src_metadata",
    ]
    assert [slot.undefined_means_null for slot in dispatch.outputs] == [False, True, True, False]
    assert [slot.c_name for slot in combine.outputs] == ["combined_x", "combined_topk_weights"]
    assert [slot.undefined_means_null for slot in combine.outputs] == [False, True]
