# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Identity and provenance carried by a profiler capture."""

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ClockSource = Literal["trace_aicore_freq", "db_aicore_freq", "capture_meta"]
DvfsStatus = Literal["observed", "unobserved"]
CanonicalCaptureMode = Literal[
    "eager", "piecewise", "decode_only_graph_capture", "full_and_piecewise", "full", "xlite_graph", "unobserved",
]

_CAPTURE_MODE_ALIASES: dict[str, CanonicalCaptureMode] = {
    "NONE": "eager",
    "EAGER": "eager",
    "PIECEWISE": "piecewise",
    "DECODE_ONLY_GRAPH_CAPTURE": "decode_only_graph_capture",
    "FULL_DECODE": "decode_only_graph_capture",
    "DECODE_ONLY": "decode_only_graph_capture",
    "FULL_AND_PIECEWISE": "full_and_piecewise",
    "FULL": "full",
    "ACLGRAPH": "full",
    "XLITE_GRAPH": "xlite_graph",
    "UNOBSERVED": "unobserved",
}


def canonicalize_capture_mode(raw: str | None) -> CanonicalCaptureMode | None:
    return None if raw is None else _CAPTURE_MODE_ALIASES.get(raw.strip().upper())


def positive_clock_mhz(value: object) -> float | None:
    if type(value) is not int and type(value) is not float:
        return None
    if not 0 < value <= sys.float_info.max:
        return None
    return float(value)


@dataclass(frozen=True, slots=True)
class ObservedClockSample:
    timestamp_ns: int
    freq_mhz: float
    die_id: int | None = None
    source: ClockSource = "trace_aicore_freq"

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp_ns, int) or isinstance(self.timestamp_ns, bool) or self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be a non-negative integer")
        if not isinstance(self.freq_mhz, float) or not math.isfinite(self.freq_mhz) or self.freq_mhz <= 0:
            raise ValueError("freq_mhz must be a finite positive float")
        if self.die_id is not None and (
            not isinstance(self.die_id, int) or isinstance(self.die_id, bool) or self.die_id < 0
        ):
            raise ValueError("die_id must be a non-negative integer")
        if self.source not in ("trace_aicore_freq", "db_aicore_freq", "capture_meta"):
            raise ValueError("invalid clock source")


@dataclass(frozen=True, slots=True)
class DvfsEvidence:
    status: DvfsStatus
    observed_aicore_freq_mhz: float | None = None
    source: str | None = None
    samples: tuple[ObservedClockSample, ...] = ()
    unobserved_reason: str | None = None

    def __post_init__(self) -> None:
        if self.status == "observed":
            if positive_clock_mhz(self.observed_aicore_freq_mhz) is None:
                raise ValueError("observed DVFS evidence requires a finite positive frequency")
            if not isinstance(self.source, str) or not self.source.strip():
                raise ValueError("observed DVFS evidence requires a source")
            if self.unobserved_reason is not None:
                raise ValueError("observed DVFS evidence cannot have an unobserved reason")
        elif self.status == "unobserved":
            if self.observed_aicore_freq_mhz is not None or self.samples != ():
                raise ValueError("unobserved DVFS evidence cannot have a frequency or samples")
            if not isinstance(self.unobserved_reason, str) or not self.unobserved_reason.strip():
                raise ValueError("unobserved DVFS evidence requires a reason")
        else:
            raise ValueError("invalid DVFS status")


@dataclass(frozen=True, slots=True)
class CaptureModeProvenance:
    canonical_mode: CanonicalCaptureMode
    raw_mode: str | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        if self.canonical_mode not in (
            "eager", "piecewise", "decode_only_graph_capture", "full_and_piecewise", "full", "xlite_graph", "unobserved",
        ):
            raise ValueError("invalid canonical capture mode")


@dataclass(frozen=True, slots=True)
class CaptureReference:
    path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class ObservedRequest:
    prompt_tokens: int | None
    completion_tokens: int | None
    ttft_ms: float | None
    tpot_ms: float | None
    e2e_ms: float | None


@dataclass(frozen=True, slots=True)
class RequestBatch:
    concurrency: int
    requests: tuple[ObservedRequest, ...]


@dataclass(frozen=True, slots=True)
class RankDeclaration:
    filename: str
    devices: tuple[int, ...] = ()
    replica: int | None = None
    local_rank: int | None = None
    sha256: str | None = None
    relative_path: str | None = None


@dataclass(frozen=True, slots=True)
class LaunchDeclaration:
    framework: str | None
    graph_mode: str | None
    tp: int | None
    dp: int | None
    pp: int | None
    ep: int | None
    ep_enabled: bool | None
    quantization: str | None
    kv_cache_dtype: str | None
    static_kernel: bool | None
    superkernel: bool | None
    capture_sizes: tuple[int, ...]
    max_model_len: int | None
    max_num_seqs: int | None
    max_num_batched_tokens: int | None
    block_size: int | None
    chunked_prefill: bool | None
    prefix_caching: bool | None
    speculative_config_sha256: str | None


@dataclass(frozen=True, slots=True)
class BatchDeclaration:
    mode: str | None
    prompt_lengths: tuple[int, ...]
    max_tokens: int | None
    shared_prefix_tokens: int | None
    prefix_hit_requests: int | None
    image_size: int | None


@dataclass(frozen=True, slots=True)
class CaptureEvidence:
    root: Path
    capture_id: str | None
    model: str | None = None
    model_type: str | None = None
    model_config_sha256: str | None = None
    checkpoint_identity: str | None = None
    weights_mode: str | None = None
    quantization_recipe_sha256: str | None = None
    quantization_initialization: str | None = None
    sku: str | None = None
    cann_version: str | None = None
    clock_mhz: int | None = None
    elapsed_s: float | None = None
    phase: str | None = None
    devices: tuple[int, ...] = ()
    ranks: tuple[RankDeclaration, ...] = ()
    launch: LaunchDeclaration | None = None
    batch: BatchDeclaration | None = None
    requests: tuple[RequestBatch, ...] = ()
    references: tuple[CaptureReference, ...] = ()
    confirmed_stream_exhaustion: bool = False
    driver_version: str | None = None
    dvfs: DvfsEvidence | None = None
    capture_mode: CaptureModeProvenance | None = None
    pipe_utilization_present: bool | None = None
    release_receipt_path: str | None = None
