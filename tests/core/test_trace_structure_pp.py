# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from mindie_agent.core.trace_structure import StructureEvent, detect_structure


def test_pp_receive_bodies_close_at_local_vocabulary_projection():
    layer = [("attention", 0, 0), ("matrix", 4096, 12288), ("ffn", 0, 0), ("matrix", 6144, 4096)]
    forward = [("receive", 0, 0), *layer * 18, ("matrix", 4096, 75968)]
    rows = [
        StructureEvent(index, index * 3, index * 3 + 2, role, role,
                       input_width=left, output_width=right,
                       weight=(right, left) if role == "matrix" else ())
        for index, (role, left, right) in enumerate(forward * 17)
    ]
    result = detect_structure(rows)
    assert (result.layer_count, result.step_count, result.complete_forward_count) == (18, 17, 17)
    assert [(item.endpoint, item.complete) for item in result.forwards] == [("lm_head", True)] * 17
    assert result.components[0].vocab_width == 75968

    interrupted = detect_structure(rows[:len(forward) - 1])
    assert (interrupted.layer_count, interrupted.step_count, interrupted.complete_forward_count) == (18, None, 0)
