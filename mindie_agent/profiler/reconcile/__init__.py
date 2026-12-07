# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Reconcile predicted kernel plans with profiler evidence."""

from importlib import import_module

_LAZY_EXPORTS = {
    "ExpectedPlanClockReplay": ".engine",
    "DvfsReplayMode": ".engine",
    "ReconciliationCapabilityGap": ".engine",
    "reconcile_four_layer": ".engine",
    "estimate_dvfs": ".dvfs",
    "apply_piecewise_dvfs": ".dvfs",
    "read_kernel_details": ".ingest",
    "select_steady_decode_step": ".ingest",
    "align_kernels": ".op_align",
    "dense_moe_mismatch": ".op_align",
    "classify_observed_kernel_signature": ".classify",
    "classify_observed_pmu_bottleneck": ".classify",
}
__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
