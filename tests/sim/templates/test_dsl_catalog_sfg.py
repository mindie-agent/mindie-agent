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
from mindie_agent.sim.templates.dsl_catalog import (
    ATTN_RES,
    ATTN_RES_HIDDEN_SIZE,
    AttnResProblem,
    _decode_dsl_problem,
)

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(("fields", "dtype"), [({}, "bf16"), ({"dtype": "fp16"}, "fp16")])
def test_decode_attn_res_dtype(fields, dtype):
    problem = _decode_dsl_problem(ATTN_RES, {
        "tokens": 1,
        "hidden_size": ATTN_RES_HIDDEN_SIZE,
        **fields,
    })
    assert problem == AttnResProblem(tokens=1, hidden_size=ATTN_RES_HIDDEN_SIZE, dtype=dtype)
