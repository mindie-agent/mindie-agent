# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the additional public CANN workspace signatures and trace aliases.

[Role]
  Check the isolated template pack against representative ABI and trace contracts.

[Invariants]
  Exact aliases resolve to their assigned APIs and remain distinct from existing keys.

[Timeouts & Locks]
  No waits or locks.

[Side-Effect Policy]
  Tests construct an in-memory registry.
"""

from __future__ import annotations

import re

import pytest
from mindie_agent.contracts.abi_registry.cann_empirical_ops_ext import TEMPLATES
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY, AbiSignatureRegistry

pytestmark = pytest.mark.tier0

_EXPECTED_ALIASES = {
    "aclnnArgMax": ("ArgMaxV2",),
    "aclnnEmbedding": ("Embedding",),
    "aclnnIndexPutImpl": ("IndexPutV2",),
    "aclnnStack": ("Pack",),
    "aclnnTanh": ("Tanh",),
    "aclnnNeScalar": ("NotEqual",),
    "aclnnRepeatInterleave": ("RepeatInterleave",),
    "aclnnHistc": ("HistogramV2",),
    "aclnnInplaceScatter": ("ScatterElementsV2",),
    "aclnnInplaceScatterValue": (),
    "aclnnInplaceIndexCopy": ("ScatterUpdate",),
    "aclnnBatchMatMul": ("BatchMatMulV2",),
    "aclnnLayerNormWithImplMode": ("LayerNormV3", "LayerNormV4"),
    "aclnnMean": ("ReduceMean",),
    "aclnnScatterNdUpdate": ("ScatterNdUpdate",),
    "aclnnFlashAttentionScoreV4": (),
    "aclnnAsStrided": ("AsStrided",),
    "IndexCheck": (),
    "LinearIndex": (),
    "GatherV2": (),
}

_REGISTRY = AbiSignatureRegistry(TEMPLATES)
_BY_ID = {template.abi_id: template for template in TEMPLATES}


def test_template_keys_and_pinned_sources() -> None:
    assert len(TEMPLATES) == len(_EXPECTED_ALIASES)
    assert {template.abi_id: template.aliases for template in TEMPLATES} == _EXPECTED_ALIASES
    for template in TEMPLATES:
        assert template.ecosystem == "cann_aclnn"
        assert re.match(r"ops-(math|nn|transformer)@[a-f0-9]{40}:.+\.h#L[0-9]+", template.notes)
        for key in (template.abi_id, *template.aliases):
            assert _REGISTRY.resolve(op_type=key) is template
            registered = DEFAULT_ABI_REGISTRY.resolve(op_type=key)
            assert registered is None or registered is template


@pytest.mark.parametrize(
    ("op_type", "name", "abi_id"),
    [
        ("IndexPutV2", "aclnnInplaceIndexCopy_IndexPutV2_IndexPutV2", "aclnnInplaceIndexCopy"),
        (
            "ScatterUpdate",
            "aclnnInplaceScatterValue_ScatterUpdateAiCore_ScatterUpdate",
            "aclnnInplaceScatterValue",
        ),
        ("MemSet", "aclnnHistc_HistogramAiCore_MemSet", "aclnnHistc"),
        (
            "N/A",
            "aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore",
            "aclnnFlashAttentionScoreV4",
        ),
    ],
)
def test_trace_head_precedes_shared_kernel_alias(op_type: str, name: str, abi_id: str) -> None:
    assert _REGISTRY.resolve(op_type=op_type, name=name) is _BY_ID[abi_id]
    assert _REGISTRY.resolve(op_type="MemSet") is None


def test_list_slots_and_mutable_reference() -> None:
    stack = _BY_ID["aclnnStack"]
    assert [(slot.c_name, slot.is_list) for slot in stack.inputs] == [("tensors", True)]
    index_put = _BY_ID["aclnnIndexPutImpl"]
    assert [(slot.c_name, slot.is_list, slot.optional) for slot in index_put.inputs] == [
        ("selfRef", False, False),
        ("indices", True, False),
        ("values", False, False),
    ]
    assert index_put.outputs == ()
    assert [(attr.name, attr.value_kind, attr.required) for attr in index_put.attrs] == [
        ("accumulate", "bool", True),
        ("unsafe", "bool", True),
    ]


def test_scalar_scatter_and_embedding_public_inputs() -> None:
    scalar_scatter = _BY_ID["aclnnInplaceScatterValue"]
    assert [slot.c_name for slot in scalar_scatter.inputs] == ["selfRef", "index"]
    assert [(attr.name, attr.value_kind) for attr in scalar_scatter.attrs] == [
        ("dim", "int"),
        ("value", "float"),
        ("reduce", "int"),
    ]
    embedding = _BY_ID["aclnnEmbedding"]
    assert [slot.c_name for slot in embedding.inputs] == ["weight", "indices"]
    assert embedding.attrs == ()


def test_layer_norm_optional_affine_and_statistics_slots() -> None:
    template = _BY_ID["aclnnLayerNormWithImplMode"]
    assert [(slot.c_name, slot.optional) for slot in template.inputs] == [
        ("input", False),
        ("weightOptional", True),
        ("biasOptional", True),
    ]
    assert [(slot.c_name, slot.optional) for slot in template.outputs] == [
        ("out", False),
        ("meanOutOptional", True),
        ("rstdOutOptional", True),
    ]
    assert [(attr.name, attr.value_kind) for attr in template.attrs] == [
        ("normalized_shape", "int_array"),
        ("eps", "float"),
        ("impl_mode", "int"),
    ]


def test_flash_attention_v4_slot_order_and_optional_arrays() -> None:
    template = _BY_ID["aclnnFlashAttentionScoreV4"]
    assert [slot.c_name for slot in template.inputs if not slot.optional] == [
        "query",
        "key",
        "value",
    ]
    assert [slot.c_name for slot in template.inputs if slot.optional] == [
        "realShiftOptional",
        "dropMaskOptional",
        "paddingMaskOptional",
        "attenMaskOptional",
        "queryRopeOptional",
        "keyRopeOptional",
        "dScaleQOptional",
        "dScaleKOptional",
        "dScaleVOptional",
        "sinkOptional",
    ]
    assert [(slot.c_name, slot.optional) for slot in template.outputs] == [
        ("softmaxMaxOut", False),
        ("softmaxSumOut", False),
        ("softmaxOutOut", True),
        ("attentionOutOut", False),
    ]
    assert [
        attr.name for attr in template.attrs if attr.value_kind == "int_array" and not attr.required
    ] == [
        "prefix",
        "actual_seq_q_len",
        "actual_seq_kv_len",
        "q_start_idx",
        "kv_start_idx",
    ]


def test_split_indexing_view_and_gather_templates_are_distinct() -> None:
    as_strided = DEFAULT_ABI_REGISTRY.resolve(
        op_type="AsStrided", name="aclnnInplaceCopy_AsStridedAiCore_AsStrided"
    )
    assert as_strided is _BY_ID["aclnnAsStrided"]
    assert as_strided.family == "view"
    assert [s.name for s in as_strided.input_slots_for_arity(4)] == [
        "x",
        "size",
        "stride",
        "storage_offset",
    ]
    assert [s.name for s in as_strided.input_slots_for_arity(1)] == ["x"]

    index_check = DEFAULT_ABI_REGISTRY.resolve(
        op_type="IndexCheck", name="aclnnIndex_IndexCheck_IndexCheck"
    )
    assert index_check is _BY_ID["IndexCheck"]
    assert [(s.name, s.is_list) for s in index_check.inputs] == [
        ("bounds", False),
        ("indices_list", True),
    ]
    assert index_check.outputs == ()

    linear_index = DEFAULT_ABI_REGISTRY.resolve(
        op_type="LinearIndex", name="aclnnInplaceScatter_LinearIndex_LinearIndex"
    )
    assert linear_index is _BY_ID["LinearIndex"]
    assert [s.name for s in linear_index.inputs] == ["indices", "shape"]
    assert [s.name for s in linear_index.outputs] == ["index"]

    gather_v2 = DEFAULT_ABI_REGISTRY.resolve(
        op_type="GatherV2", name="aclnnEmbedding_GatherV2AiCore_GatherV2"
    )
    assert gather_v2 is _BY_ID["GatherV2"]
    assert [s.name for s in gather_v2.inputs] == ["params", "indices", "axis"]
    assert [s.name for s in gather_v2.outputs] == ["out"]
