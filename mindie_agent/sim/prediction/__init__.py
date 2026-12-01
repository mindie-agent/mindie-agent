# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lazy compatibility exports for the whole-network prediction API."""

__all__ = ["predict", "graph_costs", "PrimitiveKey", "PrimitiveStore", "PrimitiveTiming"]


def __getattr__(name: str):
    match name:
        case "predict":
            from .api import predict
            return predict
        case "graph_costs":
            from .graph_analysis import graph_costs
            return graph_costs
        case "PrimitiveKey" | "PrimitiveStore" | "PrimitiveTiming":
            from .program.primitives import PrimitiveKey, PrimitiveStore, PrimitiveTiming
            return {"PrimitiveKey": PrimitiveKey, "PrimitiveStore": PrimitiveStore, "PrimitiveTiming": PrimitiveTiming}[name]
    raise AttributeError(name)
