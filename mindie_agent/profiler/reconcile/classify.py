# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared kernel classification and interval primitives for reconciliation."""

from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
from math import isfinite
from re import compile as re_compile
from typing import Literal

from mindie_agent.contracts.cann_op_taxonomy import (
    classify_cann_broadcast,
    extract_cann_compound_api_stem,
    strip_cann_host_api_prefix,
)
from mindie_agent.contracts.reconciliation import (
    PMU_PIPES,
    ObservedKernelFamily,
    ObservedKernelRecord,
    ReconciliationCollectiveKind,
    SuperKernelAdmissionEvidence,
)
from mindie_agent.contracts.reconciliation import (
    classify_observed_kernel_signature as _classify_contract_signature,
)
from mindie_agent.profiler.sources.comm_normalize import (
    DEFAULT_HCCL_SHADOW_TOLERANCE_NS as DEFAULT_HCCL_SHADOW_TOLERANCE_NS,
)
from mindie_agent.profiler.sources.comm_normalize import (
    FUSED_QKV_ROTARY_KERNELS as FUSED_QKV_ROTARY_KERNELS,
)
from mindie_agent.profiler.sources.comm_normalize import CommEventRole as CommEventRole
from mindie_agent.profiler.sources.comm_normalize import capture_compute_family
from mindie_agent.profiler.sources.comm_normalize import (
    classify_comm_event_role as classify_comm_event_role,
)
from mindie_agent.profiler.sources.comm_normalize import hccl_wrapper_pairs as hccl_wrapper_pairs
from mindie_agent.profiler.sources.comm_normalize import (
    parse_hccl_wrapper_identity as parse_hccl_wrapper_identity,
)
from mindie_agent.profiler.sources.comm_normalize import pp_direction as pp_direction

LOW_PIPE_UTILIZATION = 0.15
SHORT_KERNEL_US = 6.0

_PMU_RATIO_KEYS = frozenset(key for name, alias, _ in PMU_PIPES for key in (f"{name}_ratio", alias))
# float() accepts separators between digits and Unicode decimal digits and spaces.
# The ASCII separators U+001C through U+001F match \s but float() rejects them.
_FLOAT_TEXT = re_compile(
    r"[^\S\x1c-\x1f]*[+-]?(?:\d(?:_?\d)*(?:\.(?:\d(?:_?\d)*)?)?|\.\d(?:_?\d)*)"
    r"(?:[eE][+-]?\d(?:_?\d)*)?[^\S\x1c-\x1f]*"
)

_MHC_PRE = frozenset({"hcpre", "hcpresinkhorn", "mhcpresinkhornpremix", "npu_hc_pre_v2", "hc_pre", "hc_pre_sinkhorn"})
_MHC_POST = frozenset({"hcpost", "npu_hc_post", "hc_post"})
_CAPTURE_FAMILIES: dict[str, ObservedKernelFamily] = {
    "fusedscattercopysparseflashattention": "attention",
    "fusedlightningindexermanage": "sparse_indexer",
    "scatterndupdatesk": "cache_store",
}
_RECONCILIATION_FAMILIES = frozenset({"mhc", "rotary", "sampling", *_CAPTURE_FAMILIES.values()})


def mhc_stage(*labels: str) -> Literal["hc_pre", "hc_post"] | None:
    for label in labels:
        stem = extract_cann_compound_api_stem(label) or label.rsplit(".", 1)[-1]
        operator = strip_cann_host_api_prefix(stem).casefold()
        if operator in _MHC_PRE:
            return "hc_pre"
        if operator in _MHC_POST:
            return "hc_post"
    return None


@lru_cache(maxsize=4096)
def classify_observed_kernel_signature(
    name: str, kernel_type: str, *, core: str = "",
) -> tuple[ObservedKernelFamily | Literal["mhc"], ReconciliationCollectiveKind | None]:
    """Refine the shared capture taxonomy using reconciliation's ABI families."""
    if core and classify_cann_broadcast(name, kernel_type, core=core) == "HCCL_Comm":
        return "collective", "broadcast"
    family, collective = _classify_contract_signature(name, kernel_type)
    if capture_family := capture_compute_family(name, kernel_type):
        return capture_family, None
    if family in {"elementwise", "unknown"} and mhc_stage(kernel_type, name):
        return "mhc", None
    if collective is None and family != "hccl_aicpu_schedule" and pp_direction(kernel_type, name):
        return "collective", "pp_p2p"
    if family in {"elementwise", "unknown"}:
        for label in (kernel_type, name):
            stem = extract_cann_compound_api_stem(label)
            for symbol in (stem or label, label.rsplit("_", 1)[-1] if stem else ""):
                if refined := _CAPTURE_FAMILIES.get(strip_cann_host_api_prefix(symbol).strip().casefold()):
                    return refined, None
    return family, collective


def with_observed_signature(row: ObservedKernelRecord) -> ObservedKernelRecord:
    """Fill missing identity for captures constructed directly or before classified ingest."""
    if is_superkernel(row):
        return replace(row, family="super_kernel", collective_kind=None)
    family, collective = classify_observed_kernel_signature(row.name, row.kernel_type, core=row.core_type or "")
    if family == "hccl_aicpu_schedule":
        return replace(row, family=family, collective_kind=None, core_type="AICPU")
    observed_family: str
    if collective == "broadcast" or (
        family == "elementwise" and classify_cann_broadcast(row.name, row.kernel_type) == "Copy_Layout"
    ):
        observed_family, kind = family, collective
    else:
        kind = row.collective_kind or collective
        observed_family = family if family == "sdma" or (
            row.family in {"elementwise", "norm", "unknown"} and family in _RECONCILIATION_FAMILIES
        ) else row.family or family
    core = "HCCL" if kind is not None and row.name.casefold() == "aivkernel" else row.core_type
    if (observed_family, kind, core) == (row.family, row.collective_kind, row.core_type):
        return row
    return replace(row, family=observed_family, collective_kind=kind, core_type=core)


def is_superkernel(row: ObservedKernelRecord) -> bool:
    """Recognize a SuperKernel by its capture name or reported type."""
    name, kind = row.name.casefold(), row.kernel_type.casefold()
    return (name in {"superkernel", "super_kernel"} or name.startswith(("sk_", "super_kernel_"))
            or kind.startswith("sk_") or "superkernel" in kind.replace("_", ""))


_SHA256 = re_compile(r"[0-9a-fA-F]{64}")


def superkernel_evidence(row: ObservedKernelRecord) -> SuperKernelAdmissionEvidence | None:
    """Return the compiler receipt when it identifies this fused launch and its core class."""
    evidence = row.superkernel_admission
    raw_core = row.pmu.raw_core_type if row.pmu is not None else None
    if (
        evidence is None
        or row.core_type not in {"MIX", "AIV"}
        or raw_core not in (None, "", "MIX_AIC" if row.core_type == "MIX" else "AI_VECTOR_CORE")
        or not evidence.region_id.strip()
        or row.region_id not in (None, evidence.region_id)
        or not evidence.abi_symbol.strip()
        or evidence.abi_symbol.casefold() not in {row.name.casefold(), row.kernel_type.casefold()}
        or not evidence.compiler_revision.strip()
        or not _SHA256.fullmatch(evidence.compiler_receipt_sha256)
        or any(not pattern.strip() for pattern in evidence.dcci_after_kernel_end)
    ):
        return None
    return evidence


def classify_observed_pmu_bottleneck(obs: ObservedKernelRecord) -> tuple[str | None, str | None]:
    """Resolve a bottleneck using the recorded pipe ratios and kernel identity."""
    if obs.collective_kind is not None or obs.core_type == "HCCL":
        return "comm_or_aicpu", "link"
    if obs.core_type == "AICPU":
        return "comm_or_aicpu", "aicpu"
    if obs.pmu is None:
        return None, None
    ratios: dict[str, float] = {}
    for counter, raw_ratio in obs.pmu.counters:
        key = counter.strip().casefold()
        if key not in _PMU_RATIO_KEYS or not _FLOAT_TEXT.fullmatch(raw_ratio):
            continue
        parsed = float(raw_ratio)
        if isfinite(parsed) and parsed >= 0:
            ratios[key] = max(parsed, ratios.get(key, parsed))
    vector_mte2 = obs.core_type == "AIV" or obs.pmu.raw_core_type == "MIX_AIV"
    best_ratio = -1.0
    best_pipe = best_bound = None
    for name, alias, bound in PMU_PIPES:
        ratio = ratios.get(f"{name}_ratio")
        if ratio is None and (alias != "mte2_ratio" or name == ("aiv_mte2" if vector_mte2 else "aic_mte2")):
            ratio = ratios.get(alias)
        if ratio is not None and ratio > best_ratio:
            best_pipe, best_ratio, best_bound = name, ratio, bound
    if best_pipe is None:
        return None, None
    if best_ratio < LOW_PIPE_UTILIZATION:
        return ("launch_or_prologue" if obs.duration_us <= SHORT_KERNEL_US else "low_util_or_sync"), "launch"
    return best_pipe, best_bound


def union_ns(intervals: Sequence[tuple[int, int]]) -> int:
    """Measure the union of nonempty half-open intervals in nanoseconds."""
    total = 0
    end = None
    for start, stop in sorted(intervals):
        if stop > start and (end is None or stop > end):
            total += stop - (start if end is None else max(start, end))
            end = stop
    return total
