# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Match ordered kernel occurrences and compare frozen physical work."""

import re
from collections import defaultdict, deque

from mindie_agent.sim.hub.roofline import coupled_hbm_mbu
from mindie_agent.sim.ir import OccurrenceKey, ResolvedHardwareEnv
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp

from .contracts import Layer1OpDiff, ObservedKernel

_PHASES = ("exact", "stem", "family")


def _stem(symbol: str) -> str:
    return re.split(r"[_:/]", symbol.strip(), maxsplit=1)[0].casefold()


def _symbol(symbol: str) -> str:
    return symbol.strip().casefold()


def align_kernels(
    predicted: tuple[EvaluatedKernelReceipt, ...],
    physical: dict[OccurrenceKey, PhysicalKernelOp], observed: tuple[ObservedKernel, ...],
) -> dict[int, int]:
    """Allocate exact matches globally before trying stems or explicit family evidence."""
    pending: dict[int, int] = {}
    used: set[int] = set()
    for phase in _PHASES:
        _match_phase(phase, predicted, physical, observed, pending, used)
    return pending


def _match_phase(phase, predicted, physical, observed, matches, used) -> None:
    index = defaultdict(deque)
    for i, row in enumerate(observed):
        name = row.kernel_type or row.name
        tokens = {"exact": (_symbol(name), _symbol(row.name)), "stem": (_stem(name), _stem(row.name)),
                  "family": (row.family,)}[phase]
        for token in dict.fromkeys(tokens):
            if token:
                index[token, row.core_type, row.input_shapes].append(i)
    for i, kernel in enumerate(predicted):
        if i in matches:
            continue
        token = {"exact": _symbol(kernel.aclnn_symbol), "stem": _stem(kernel.aclnn_symbol),
                 "family": kernel.family}[phase]
        op: PhysicalKernelOp = physical[kernel.occurrence_key]
        shapes = tuple(layout.logical_shape for layout in op.inputs) or None
        physical_shapes = tuple(layout.physical_shape for layout in op.inputs) or None
        candidates = [index[token, core, shape] for core in (kernel.core_type, None)
                      for shape in dict.fromkeys((shapes, physical_shapes, None))]
        for queue in candidates:
            while queue and queue[0] in used:
                queue.popleft()
        chosen = min((queue[0] for queue in candidates if queue), default=None)
        if chosen is not None:
            matches[i] = chosen
            used.add(chosen)


def error_percent(predicted: float, observed: float) -> tuple[float | None, float | None]:
    if not observed:
        return (None, None) if predicted else (0.0, 0.0)
    bias = (predicted - observed) / observed * 100
    return abs(bias), bias


def _observed_mbu(predicted: EvaluatedKernelReceipt, duration_us: float, hw: ResolvedHardwareEnv) -> float:
    if not predicted.hbm_total_bytes:
        return 0.0
    arch = hw.microarch
    if arch is None or (predicted.traffic_basis == "legacy_declared"):
        read, write, alpha = hw.hbm_peak_gbps, hw.hbm_peak_gbps, 1.0
    else:
        read, write, alpha = arch.hbm_read_gbps, arch.hbm_write_gbps, arch.hbm_rw_alpha
    return coupled_hbm_mbu(predicted.hbm_read_bytes, predicted.hbm_write_bytes, duration_us, read, write, alpha)


def compare_op(pred: EvaluatedKernelReceipt, obs: ObservedKernel | None,
               region: str, hw: ResolvedHardwareEnv) -> Layer1OpDiff:
    base = dict(pred_core_type=pred.core_type, pred_duration_us=pred.duration_us, pred_l_star_us=pred.l_star_us,
                pred_mfu=pred.mfu, pred_mbu=pred.mbu, pred_bound_type=pred.bound_type)
    if obs is None:
        return Layer1OpDiff(pred.occurrence_key, region, pred.family, pred.aclnn_symbol, None, None,
                            "missing_in_silicon", **base)
    ape, bias = error_percent(pred.duration_us, obs.duration_us)
    bound = pred.bound_type
    if (bound not in {"link", "host_dma", "launch", "overlap_wait", "zero_work"}
        and obs.duration_us <= 6.0 and pred.l_star_us < 0.25 * obs.duration_us):
        bound = "launch"
    return Layer1OpDiff(
        pred.occurrence_key, region, pred.family, pred.aclnn_symbol, obs.name, obs.kernel_type, "matched",
        **base, obs_core_type=obs.core_type, obs_duration_us=obs.duration_us, obs_wait_time_us=obs.wait_us,
        ratio_obs_over_pred=obs.duration_us / pred.duration_us if pred.duration_us else None,
        ape_pct=ape, signed_bias_pct=bias,
        obs_mfu=pred.mfu * pred.duration_us / obs.duration_us if obs.duration_us else None,
        obs_mbu=_observed_mbu(pred, obs.duration_us, hw) if obs.duration_us else None,
        obs_bound_type=bound, l_star_floor_breach=obs.duration_us < pred.l_star_us * 0.95,
        fuzzy_match=all(_stem(pred.aclnn_symbol) != _stem(name) for name in (obs.kernel_type, obs.name)),
    )


def extra_op(obs: ObservedKernel, region: str) -> Layer1OpDiff:
    return Layer1OpDiff(None, region, obs.family or "unmapped_extra", None, obs.name, obs.kernel_type,
                        "extra_in_silicon", obs_core_type=obs.core_type, obs_duration_us=obs.duration_us,
                        obs_wait_time_us=obs.wait_us)
