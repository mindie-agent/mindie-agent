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
from mindie_agent.sim.catalog.serialization import explicit_model

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(
    ("fields", "activation", "compute"),
    [
        ({"activation_dtype": "fp16"}, "fp16", "fp16"),
        ({"activation_dtype": "fp8"}, "fp8", "fp8"),
        ({"activation_dtype": "fp8", "compute_dtype": "fp16"}, "fp8", "fp16"),
        ({}, "bf16", "bf16"),
    ],
)
def test_explicit_model_compute_dtype(fields, activation, compute):
    model = explicit_model({
        "name": "dtype-test",
        "layers": 1,
        "hidden_size": 128,
        "num_heads": 2,
        "head_dim": 64,
        "intermediate_size": 256,
        "vocab_size": 1024,
        **fields,
    })
    assert model.activation_dtype == activation
    assert model.compute_dtype == compute
