# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared exact requests and narrow, checked views into the exported JSON contracts."""

from __future__ import annotations

from pathlib import Path
from typing import cast

Record = dict[str, object]
A3 = "Ascend910_9362"
A3B = "Ascend910_9382"
A5 = "Ascend950DT_9582"
PR = "Ascend950PR_9579"
SKUS = ("Ascend910B4", A3, A3B, A5, PR, "Ascend950PR_958b")
FIXTURES = Path(__file__).resolve().parents[1] / "profiler" / "fixtures"


def obj(data: object) -> Record:
    assert isinstance(data, dict)
    return cast(Record, data)


def records(data: object) -> list[Record]:
    assert isinstance(data, list)
    return [obj(x) for x in data]


def number(x: object) -> int:
    assert type(x) is int
    return x


def timing(plan: Record, level: str) -> Record:
    point = obj(obj(plan["points"])[level])
    assert (point["timing"] is None) != (point["conditional_at_missing_floors"] is None)
    return obj(point["timing"] or point["conditional_at_missing_floors"])


def cast_case(active: int = 3) -> Record:
    return dict(
        schema="feature-design/3",
        model="llama-3.1-8b",
        hardware=dict(devices=2, sku=A3),
        envelope=dict(active_cast_aivs=active, calibration_overlay="base"),
        workload=dict(batch=1, input_tokens=128, output_tokens=16),
        features={},
        quant_recipes=["W8A8_DYNAMIC", "W4A8_DYNAMIC"],
        search=dict(mesh=dict(pp=[1], pcp=[1], dcp=[1])),
        slo=dict(ttft_ns=200000000, tpot_ns=5500000),
    )


def mixed_case() -> Record:
    return dict(
        model="glm-5.3",
        hardware=dict(devices=32, sku=A3B),
        workload=dict(
            batch=32,
            input_tokens=8192,
            output_tokens=128,
            routing=dict(model="hotspot", hot_per_mille=180),
            accepted_per_mille=[800, 950],
            prefix_hit_per_mille=[100, 700],
            sparse_union_per_mille=[50, 800],
        ),
        features=dict(reuse=[True], eplb=[True], hot_copies=[4], drafts=[2]),
        slo=dict(tpot_ns=100000000, ttft_ns=3000000000),
        search=dict(mesh=dict(tp=[1], pp=[1], dp=[32], ep=[32])),
    )


def dense_case(sku: str = A3) -> Record:
    return dict(
        model={
            "hidden": 4096,
            "layers": [{"matrices": [{"role": "linear", "rows": 4096, "cols": 4096}]}],
        },
        workload=dict(batch=1, input_tokens=32, output_tokens=1),
        hardware=dict(sku=sku, devices=1),
        features={},
        quant_recipes=["BF16"],
        slo=dict(ttft_ns=10000000, tpot_ns=10000000),
    )


def routed_case() -> Record:
    return dict(
        model={
            "hidden": 128,
            "layers": [
                {
                    "experts": 8,
                    "routed": 2,
                    "matrices": [{"role": "expert", "rows": 256, "cols": 128}],
                }
            ],
        },
        hardware=dict(devices=4, sku="Ascend910_9382"),
        quant_recipes=["BF16"],
        workload=dict(
            batch=128,
            input_tokens=300,
            output_tokens=32,
            routing=dict(model="hotspot", hot_per_mille=300),
            draft_weight_bytes=1024,
            draft_step_ns=500,
            draft_mac_per_token=128,
            accepted_per_mille=[650, 900],
        ),
        features=dict(drafts=[2], eplb=[True], hot_copies=[2], chunk=[128]),
        search=dict(mesh=dict(tp=[1], pp=[1], dp=[4], ep=[4])),
        slo=dict(ttft_ns=100000000, tpot_ns=5000000),
    )
