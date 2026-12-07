# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import pytest
from mindie_agent.core.trace_structure import StepMarker, detect_structure, structure_event

_INDEXER = "FusedLightningIndexerManage"
_ATTENTION = "FusedScatterCopySparseFlashAttention"
_DECODE_STEPS = 43
_LAYERS = 4


@pytest.mark.parametrize("layout", ("adjacent", "separated", "indexer_only"))
def test_sparse_mixer_counts_one_layer_per_attention_launch(layout: str) -> None:
    embedding = ("Embedding", ("64,8;3", "BF16;INT32", "", "3,8", "BF16", ""))
    indexer = (_INDEXER, ("3,8", "BF16", "", ";".join(["3,8"] * 7), ";".join(["INT32"] * 7), ""))
    attention = (_ATTENTION, ("3,8", "BF16", "", "3,8", "BF16", ""))
    projection = ("MatMulV3", ("3,8;8,8", "BF16;BF16", "", "3,8", "BF16", ""))
    exit_op = ("SwiGlu", ("3,16", "BF16", "", "3,8", "BF16", ""))
    head = ("MatMulV3", ("3,8;8,64", "BF16;BF16", "", "3,64", "BF16", ""))
    mixer = {
        "adjacent": (indexer, attention),
        "separated": (indexer, projection, attention),
        "indexer_only": (indexer, projection),
    }[layout]
    step = (embedding, *((*mixer, exit_op) * _LAYERS), head)
    rows = [
        structure_event(row_index=i, start_ns=i * 3, end_ns=i * 3 + 2, op_type=name,
                        name=name, stream_id="5", descriptors=descriptors)
        for i, (name, descriptors) in enumerate(step * _DECODE_STEPS)
    ]
    step_ticks = len(step) * 3
    markers = tuple(StepMarker(i, i * step_ticks, (i + 1) * step_ticks) for i in range(_DECODE_STEPS))
    result = detect_structure(rows, markers)

    assert {row.role for row in rows if row.native_type == _INDEXER} == {"auxiliary"}
    if layout == "indexer_only":
        assert result.layer_count is None
        assert result.complete_forward_count == 0
    else:
        assert {row.role for row in rows if row.native_type == _ATTENTION} == {"attention"}
        assert (result.layer_count, result.step_count, result.complete_forward_count) == (_LAYERS, _DECODE_STEPS, _DECODE_STEPS)
        assert all(forward.layer_count == _LAYERS and forward.complete for forward in result.forwards)
