# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the SIG-02 attention and MLA template shard.

[Role]
  Check template identity, profiler parity, simulator coverage, and callsite anchors.

[Invariants]
  Reference catalogs are read from the checkout.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  Read-only catalog access.
"""

import json
import re
from pathlib import Path

from mindie_agent.contracts.abi_registry.cann_attention_mla import TEMPLATES

_ROOT = Path(__file__).resolve().parents[3]
_BY_ID = {template.abi_id: template for template in TEMPLATES}
_PROFILER_IDS = {
    "aclnnFusedInferAttentionScoreV2",
    "aclnnFusedInferAttentionScoreV3",
    "aclnnFlashAttentionScore",
    "aclnnFlashAttentionVarLenScore",
    "aclnnFlashAttentionVarLenScoreV2",
    "aclnnFlashAttentionVarLenScoreV4",
    "MlaPrologV2",
    "MlaPrologV3",
    "QuantLightningIndexer",
}
_MATRIX_IDS = {
    "aclnnFusedInferAttentionScore",
    "aclnnFlashMla",
    "aclnnGenericBlockSparseAttention",
    "aclnnInnerLightningIndexerV2",
    "aclnnInnerQuantLightningIndexer",
    "aclnnLightningIndexer",
    "aclnnMixedQuantSparseFlashMla",
    "aclnnMlaPrologV3WeightNz",
    "aclnnMlaPrologV4WeightNz",
    "aclnnQuantLightningIndexerV2",
    "aclnnRingAttentionUpdateV2",
    "aclnnSparseFlashAttention",
}
_MATRIX_SYMBOLS = {
    "aclnnGenericBlockSparseAttention": "aclnnBlockSparseAttention",
    "aclnnRingAttentionUpdateV2": "aclnnRingAttentionUpdate",
}
_EXTRA_IDS = {
    "aclnnFusedInferAttentionScoreV4",
    "aclnnIncreFlashAttentionV4",
    "aclnnPromptFlashAttentionV3",
}


def test_template_identity_and_directions():
    assert len(TEMPLATES) == len(_BY_ID)
    assert _BY_ID.keys() == _PROFILER_IDS | _MATRIX_IDS | _EXTRA_IDS | set(_MATRIX_SYMBOLS.values())
    for template in TEMPLATES:
        assert template.ecosystem == "cann_aclnn"
        assert template.inputs
        assert template.outputs
        assert all(slot.direction == "input" for slot in template.inputs)
        assert all(slot.direction == "output" for slot in template.outputs)
        assert all(
            slot.optional
            for slot in (*template.inputs, *template.outputs)
            if slot.undefined_means_null
        )
        assert not set(template.aliases) & _BY_ID.keys()


def test_profiler_slot_parity():
    path = _ROOT / "mindie_agent/profiler/data/ascend_op_abi_registry.json"
    operators = json.loads(path.read_text(encoding="utf-8"))["operators"]
    assert _BY_ID.keys() & operators.keys() == _PROFILER_IDS
    for abi_id in _BY_ID.keys() & operators.keys():
        reference = operators[abi_id]["c_abi_slots"]
        template = _BY_ID[abi_id]
        for direction, slots in (("input", template.inputs), ("output", template.outputs)):
            specs = reference["slot_specs"][f"{direction}s"]
            assert [slot.name for slot in slots] == reference[f"{direction}_slots"], abi_id
            for slot, spec in zip(slots, specs, strict=True):
                assert slot.c_name == spec["c_name"], abi_id
                assert slot.role == spec["role"], abi_id
                assert slot.optional == spec["optional"], abi_id
                assert slot.is_list == (spec["cat"] == "tensor_list"), abi_id
                assert slot.undefined_means_null == spec.get("undefined_means_null", False), abi_id


def test_all_three_simulator_matrices_resolve_natively():
    for arch in ("a2", "a3", "a5"):
        path = _ROOT / f"mindie_agent/sim/_data/abi/cann_abi_matrix_{arch}.json"
        entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
        ids = {entry["abi_id"] for entry in entries}
        assert ids & _BY_ID.keys() == _MATRIX_IDS, arch
        for entry in entries:
            if entry["abi_id"] in _MATRIX_IDS:
                abi_id = entry["abi_id"]
                symbol = entry["symbol_or_kernel"]
                assert symbol == _MATRIX_SYMBOLS.get(abi_id, abi_id), entry["entry_id"]
                assert symbol in _BY_ID, entry["entry_id"]


def test_native_version_differences():
    fia_v3 = _BY_ID["aclnnFusedInferAttentionScoreV3"]
    fia_v4 = _BY_ID["aclnnFusedInferAttentionScoreV4"]
    assert [slot.c_name for slot in fia_v4.inputs] == [
        *(slot.c_name for slot in fia_v3.inputs),
        "dequantScaleQueryOptional",
        "learnableSinkOptional",
    ]
    assert [slot.name for slot in fia_v4.inputs if slot.is_list] == ["key", "value"]

    prolog_v3 = _BY_ID["aclnnMlaPrologV3WeightNz"]
    prolog_v4 = _BY_ID["aclnnMlaPrologV4WeightNz"]
    assert prolog_v3.inputs == prolog_v4.inputs
    assert prolog_v3.outputs == prolog_v4.outputs
    assert prolog_v4.attrs[:-1] == prolog_v3.attrs
    assert (prolog_v4.attrs[-1].name, prolog_v4.attrs[-1].value_kind) == ("do_rope", "bool")

    indexer = _BY_ID["aclnnLightningIndexer"]
    assert [slot.c_name for slot in indexer.outputs] == ["sparseIndicesOut", "sparseValuesOut"]
    assert not any("scale" in slot.name for slot in indexer.inputs)
    assert {"query_dequant_scale", "key_dequant_scale"} <= {
        slot.name for slot in _BY_ID["aclnnInnerQuantLightningIndexer"].inputs
    }


def test_vllm_ascend_pinned_attributes():
    expected = {
        "aclnnFusedInferAttentionScoreV3": {"inner_precise": 1, "softmax_lse_flag": True},
        "MlaPrologV3": {"cache_mode": "PA_BSND"},
        "QuantLightningIndexer": {"layout_query": "TND", "layout_key": "PA_BSND"},
        "aclnnLightningIndexer": {"layout_query": "TND", "layout_key": "PA_BSND"},
    }
    for template in TEMPLATES:
        declared = {attr.name: attr.value_kind for attr in template.attrs}
        fixed = template.callsite_attrs_for("vllm-ascend")
        by_name = {attr.attr_name: attr for attr in fixed}
        assert len(fixed) == len(by_name)
        for name, value in expected.get(template.abi_id, {}).items():
            assert by_name[name].value == value
        for attr in fixed:
            assert declared[attr.attr_name] == attr.value_kind
            assert re.fullmatch(r"vllm-ascend:vllm_ascend/.+\.py#L[1-9][0-9]*", attr.source_ref)
