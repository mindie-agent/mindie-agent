# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Event, stream-blocker and cold-ring timing protocol for the bench suite.

[Role]
  Own the S0 protocol: read ``LOCAL_RANK``, admit the VRAM envelope, lock the
  AIC clock with 30 BF16 ``4096x4096`` GEMMs inside the measured budget,
  calibrate a ``2.5 ms`` ``StreamBlocker`` on its own stream, preallocate
  events, run 5 warmups plus 3 trials x 20 repeats, time eager and
  stream-saturated ``< 50 us`` calls and ``4 KiB`` collectives, and allocate
  ``>= 3x L2`` cold rings paired with a hot control.

[Invariants]
  * A trial's latency is the median of its 20 event repeats; raw repeats stay.
  * ``startup_ms`` is ``0.0`` for the inclusive ``minimum_ms``: the timed
    window opens at the first launch, so no invented startup term is added.
  * Device events are mandatory unless ``allow_cpu_smoke=True`` is explicitly
    requested for offline CPU smoke tests; ``host_fallback`` fails closed by
    default and is never marked qualified.
  * ``ColdRing.slice_bytes`` views the narrowed slice (``sliced.view(dtype)``),
    never the full backing buffer.
  * Missing L2/free-memory facts are explicit refusals.

[Timeouts & Locks]
  No wall-clock deadline of its own: the caller's container budget bounds the
  process.  Events, streams and the ring are preallocated once per context.

[Side-Effect Policy]
  Allocates device memory through the admitted ``torch`` handle and releases it
  through ``close()``; writes nothing.
"""

from __future__ import annotations

import contextlib
import csv
import json
import logging
import math
import os
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.capture import lease_receipt
from mindie_agent.profiler.capture.bundle_verify import (
    trace_aicore_frequency_mhz,
    write_bundle_sha256sums,
)
from mindie_agent.profiler.capture.collector_evidence import (
    collect_text_profile,
    make_text_profiler,
    text_profile_output,
)
from mindie_agent.profiler.sources import _dfx_trace
from mindie_agent.profiler.sources.events import ProfilerQueryError, ProfilerUsageError

from ...contracts.ir import TimingProtocolSpec
from .abi import parse_allowed_phy_ids
from .l0_presets import DAV_2201, build_bench_suite_plan, parse_bench_suites
from .operators_common import (
    DTYPE_NAMES,
    ELEMENT_BYTES,
    FA_CAUSAL_MASK_BYTES,
    OP_CFG,
    dim_int,
    resolve_indexer_head_dims,
    resolve_kv_sequence_geometry,
)
from .operators_recurrent_state import chunk_kda_working_set_bytes, indexed_kda_working_set_bytes
from .profiles import profile_section
from .timing_ring import (
    CONTEXT_SCHEMA,
    HOT_CONTROL_OFFSET,
    RING_SCHEMA,
    ColdRing,
    build_admitted_context,
    close_context,
    cold_ring_plan,
    lock_clock,
    make_blocker_unit_op,
)

_LOGGER = logging.getLogger(__name__)

TIMING_SCHEMA = "mindie-bench-timing/1"
CLOCK_OPERATOR_BUSY_UNION = "busy_union"
CLOCK_OPERATOR_ELAPSED_SPAN = "elapsed_span"
COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE = "same_stream_all_reduce"
_HOST_SUBMISSION_SPAN = "host_submission_span"

_UNITS = profile_section("units")
_CFG = profile_section("timing")

KIB = int(_UNITS["kib"])
MIB = int(_UNITS["mib"])
HZ_PER_MHZ = int(_UNITS["hz_per_mhz"])
CACHELINE_BYTES = int(_CFG["cacheline_bytes"])
GEMM_LOCK_SIZE = int(_CFG["gemm_lock_size"])
GEMM_LOCK_REPEATS = int(_CFG["gemm_lock_repeats"])
WARMUPS = int(_CFG["warmups"])
TRIALS = int(_CFG["trials"])
REPEATS = int(_CFG["repeats"])
BLOCKER_TARGET_MS = float(_CFG["blocker_target_ms"])
BLOCKER_MAX_REPEATS = int(_CFG["blocker_max_repeats"])
BLOCKER_UNIT_SIZE = int(_CFG["blocker_unit_size"])
BLOCKER_MAX_HOLD_MS = float(_CFG["blocker_max_hold_ms"])
_BLOCKER_CAL_WARMUPS = int(_CFG["blocker_cal_warmups"])
_BLOCKER_CAL_BURST = int(_CFG["blocker_cal_burst"])
_BLOCKER_DEVICE_HOST_RATIO = float(_CFG["blocker_device_host_ratio"])
_BLOCKER_SAFETY_FACTOR = float(_CFG["blocker_safety_factor"])
_BLOCKER_ADAPT_UTIL_RATIO = float(_CFG["blocker_adapt_util_ratio"])
_BLOCKER_QUAL_MARGIN = float(_CFG["blocker_qual_margin"])
_BLOCKER_MAX_RETRIES = int(_CFG["blocker_max_retries"])
_BLOCKER_MAX_BURST_REPEATS = int(_CFG["blocker_max_burst_repeats"])
_BLOCKER_BIMODAL_MIN_ENQUEUE_US = float(_CFG["blocker_bimodal_min_enqueue_us"])
_BLOCKER_BIMODAL_HOST_FLOOR_RATIO = float(_CFG["blocker_bimodal_host_floor_ratio"])
_BLOCKER_BIMODAL_TAIL_RATIO = float(_CFG["blocker_bimodal_tail_ratio"])
_BLOCKER_BIMODAL_CV_PCT = float(_CFG["blocker_bimodal_cv_pct"])
_BLOCKER_HOST_FLOOR_LOW_RATIO = float(_CFG["blocker_host_floor_low_ratio"])
_BLOCKER_HOST_FLOOR_HIGH_RATIO = float(_CFG["blocker_host_floor_high_ratio"])
_BLOCKER_HOST_FLOOR_DROP_RATIO = float(_CFG["blocker_host_floor_drop_ratio"])
_HOST_DISPATCH_SATURATION_RATIO = float(_CFG["host_dispatch_saturation_ratio"])
_CAL_LOW_RATIO = float(_CFG["blocker_cal_low_ratio"])
_CAL_HIGH_RATIO = float(_CFG["blocker_cal_high_ratio"])
_US_PER_MS = math.sqrt(float(HZ_PER_MHZ))
SMALL_OP_US = float(_CFG["small_op_us"])
SMALL_COLLECTIVE_BYTES = int(_CFG["small_collective_bytes"])
L2_RING_MULTIPLE = int(_CFG["l2_ring_multiple"])
L2_EVICT_MULTIPLE = int(_CFG["l2_evict_multiple"])
DEFAULT_SLOT_BYTES = int(_CFG["default_slot_bytes"])
_ROUND_US = int(_CFG["round_us_digits"])
_ROUND_MS = int(_CFG["round_ms_digits"])
_P25 = float(_CFG["p25_quantile"])
_P75 = float(_CFG["p75_quantile"])
_P95 = 0.95
_P90 = float(_CFG["p90_quantile"])
_P99 = float(_CFG["p99_quantile"])
_PCT_SCALE = float(_CFG["pct_scale"])
_MAX_CLOCK_HZ = float(_CFG["max_clock_hz"])

STREAM_SATURATION_MODES = ("eager", "stream_saturated")
BF16_ELEMENT_BYTES = 2
GEMM_LOCK_BYTES = GEMM_LOCK_SIZE * GEMM_LOCK_SIZE * BF16_ELEMENT_BYTES
CLOCK_LOCK_BYTES = GEMM_LOCK_BYTES * 2

UNAVAILABLE = "unavailable"
MEASURED = "measured"
HOST_FALLBACK = "host_fallback"

_SHAPE_ELEMENT_KEYS = (
    "tokens", "m", "n", "k", "e", "rows", "width", "heads", "head_dim",
    "kv_len", "seq_len", "block_size", "sequences", "state_len", "latent", "rope", "length",
)
_SHAPE_BYTE_KEYS = ("bytes", "row_bytes", "expert_bytes", "l2_span_bytes")
_KV_WIDTH_BUILDERS = frozenset({
    "kv_compress_epilog", "scatter_pa_kv_cache", "scatter_index_cache",
    "lightning_indexer", "pool_key_indexer", "mla_kv_compressor",
    "key_pool", "indexer_quant_cache",
})


def _kv_width_working_set_bytes(
    case: Mapping[str, Any],
    shape: Mapping[str, Any],
    *,
    builder: str,
    tokens: int,
    width: int,
    elem_bytes: int,
) -> int:
    """Estimate active per-step working set for KV-width cache/indexer builders."""
    seq_mode = "phase_aware" if builder in {"lightning_indexer", "pool_key_indexer"} else "one"
    def_blk = int(OP_CFG["qli_v2_block_size"]) if builder == "lightning_indexer" else None
    geom = resolve_kv_sequence_geometry(
        {**case, "shape": shape},
        builder=builder,
        tokens_override=tokens,
        default_sequences_mode=seq_mode,
        default_block_size=def_blk,
    )
    if builder == "lightning_indexer":
        idx_heads, idx_hd = resolve_indexer_head_dims(case, shape, width)
        return (tokens * idx_heads + geom.total_blocks * geom.block_size) * idx_hd * elem_bytes
    if builder == "pool_key_indexer":
        idx_heads, idx_hd = resolve_indexer_head_dims(case, shape, width)
        pool_size = dim_int(shape, "pool_size", int(OP_CFG["pool_key_size_default"]))
        pool_rows = max(1, (geom.total_kv_tokens + pool_size - 1) // pool_size)
        return (tokens * idx_heads + pool_rows) * idx_hd * elem_bytes
    if builder == "kv_compress_epilog":
        return tokens * width * elem_bytes + geom.total_blocks * geom.block_size * width
    if builder == "scatter_pa_kv_cache":
        return (tokens + 2 * geom.total_blocks * geom.block_size) * width * elem_bytes
    return (tokens + geom.total_kv_tokens) * width * elem_bytes


def _working_set_element_bytes(case: Mapping[str, Any], shape: Mapping[str, Any]) -> int:
    canonical = case.get("canonical_key")
    canonical_dtypes = (
        canonical.get("dtypes") if isinstance(canonical, Mapping) and "legacy_case_id" not in case else None
    )
    operand_maps = [value for value in (case.get("dtypes"), canonical_dtypes) if isinstance(value, Mapping)]
    fields = ("dtype", "weight_dtype", "cache_dtype", "kv_dtype", "output_dtype")
    input_declared = "dtype" in case or "dtype" in shape or (
        any("input" in dtypes for dtypes in operand_maps)
    )
    declared = [source[field] for source in (case, shape) for field in fields if field in source]
    for dtypes in operand_maps:
        declared.extend(dtypes.values())
    widths = []
    matmul = "m" in shape and "k" in shape
    for dtype in declared:
        name = str(dtype).strip().lower().removeprefix("torch.")
        width = ELEMENT_BYTES.get(name) or ELEMENT_BYTES.get(DTYPE_NAMES.get(name, ""))
        if width is None:
            raise ProfilerUsageError(f"bench_working_set_dtype_unresolved: {dtype!r}")
        # Mixed-precision matmuls use wider activations/outputs than packed weights.
        widths.append(max(width, BF16_ELEMENT_BYTES) if matmul and name in {
            "mxfp4", "mxfp8", "w4a8", "w4a16", "int4", "int8", "fp8",
            "fp8_e4m3", "float8_e4m3fn", "fp8_e5m2", "float8_e5m2", "hif8",
        } else width)
    if any(key in shape for key in _SHAPE_ELEMENT_KEYS) and not input_declared:
        raise ProfilerUsageError("bench_working_set_dtype_unresolved: input dtype missing")
    return max(widths, default=0)


def estimate_working_set_bytes(case: Mapping[str, Any]) -> int:
    """Upper-bound the resident device working set a case builder may allocate.

    Estimates strictly from operand tensor shapes, declared byte dimensions,
    per-node shapes, explicit ``estimated_bytes``, preserved v1
    ``resident_hbm_bytes``. HBM traffic counters (``work_bytes``,
    ``physical_work.hbm_bytes``) are NEVER folded into resident memory
    admission.
    """
    explicit = _positive_int(case.get("estimated_bytes"))
    shape = case.get("shape") if isinstance(case.get("shape"), Mapping) else {}
    if not shape:
        shape = {
            key: case[key]
            for key in _SHAPE_ELEMENT_KEYS + _SHAPE_BYTE_KEYS
            if key in case
        }
    declared = next(
        (
            _positive_int(shape.get(key))
            for key in _SHAPE_BYTE_KEYS
            if _positive_int(shape.get(key)) is not None
        ),
        None,
    )
    elem_bytes = _working_set_element_bytes(case, shape)
    m, n, k = (_positive_int(shape.get(key)) for key in ("m", "n", "k"))
    tokens, width = _positive_int(shape.get("tokens")), _positive_int(shape.get("width"))
    heads, head_dim = _positive_int(shape.get("heads")), _positive_int(shape.get("head_dim"))
    kv_heads = _positive_int(shape.get("kv_heads")) or heads
    builder = str(case.get("builder") or "")
    if builder == "chunk_kda_fwd":
        shaped = chunk_kda_working_set_bytes(case)
    elif builder == "absorbed_mla" and tokens is not None and heads is not None:
        geom = resolve_kv_sequence_geometry(
            {**case, "shape": shape},
            builder="absorbed_mla",
            default_sequences_mode="decode_tokens",
        )
        latent = (
            _positive_int(shape.get("kv_lora_rank"))
            or _positive_int(shape.get("latent"))
            or int(OP_CFG["mla_latent_dim"])
        )
        rope = (
            _positive_int(shape.get("qk_rope_head_dim"))
            or _positive_int(shape.get("rope"))
            or int(OP_CFG["mla_rope_dim"])
        )
        shaped = (tokens * heads + geom.total_blocks * geom.block_size) * (latent + rope) * max(elem_bytes, BF16_ELEMENT_BYTES)
    elif m is not None and k is not None:
        experts = max(1, _positive_int(shape.get("e")) or 1)
        shaped = m * k * elem_bytes
        if n is not None:
            shaped += (experts * k * n + m * n) * elem_bytes
    elif tokens is not None and heads is not None and head_dim is not None:
        batch = _positive_int(shape.get("sequences"))
        state_len = _positive_int(shape.get("state_len"))
        seq_mode = "tokens" if builder == "incre_flash_attention" else "one"
        geom = resolve_kv_sequence_geometry(
            {**case, "shape": shape}, builder=builder, default_sequences_mode=seq_mode
        )
        kv_tokens = (
            geom.total_blocks * geom.block_size
            if builder in {"mixed_quant_sparse_mla"} or (builder == "fused_infer_attention" and (bool(case.get("paged")) or bool(shape.get("block_table"))))
            else geom.total_kv_tokens
        )
        shaped = (tokens * heads + 2 * kv_tokens * int(kv_heads or heads)) * head_dim * elem_bytes
        if (
            (builder == "fusion_attention" and case.get("causal"))
            or (
                builder == "incre_flash_attention"
                and case.get("causal")
                and batch is not None
                and tokens > batch
            )
        ):
            shaped += FA_CAUSAL_MASK_BYTES
        elif builder == "fused_recurrent_kda" and "q_len" in shape and batch and state_len:
            key = case.get("canonical_key")
            canonical_dtypes = key.get("dtypes") if isinstance(key, Mapping) else None
            node_dtypes = case.get("dtypes")
            input_dtype = (
                case.get("dtype") or shape.get("dtype")
                or (node_dtypes.get("input") if isinstance(node_dtypes, Mapping) else None)
                or (canonical_dtypes.get("input") if isinstance(canonical_dtypes, Mapping) else None)
            )
            shaped = indexed_kda_working_set_bytes(tokens, batch, heads, head_dim, state_len, str(input_dtype))
        elif builder in {"fused_recurrent_kda", "recurrent_gated_delta_rule", "recurrent_gdn_recover_ssm"}:
            shaped += tokens * heads * head_dim * head_dim * ELEMENT_BYTES["fp32"] * 2
    elif tokens is not None and width is not None:
        if builder in _KV_WIDTH_BUILDERS:
            shaped = _kv_width_working_set_bytes(
                case, shape, builder=builder, tokens=tokens, width=width, elem_bytes=elem_bytes
            )
        else:
            shaped = tokens * width * elem_bytes
    else:
        elements = sum(
            val
            for val in (_positive_int(shape.get(key)) for key in _SHAPE_ELEMENT_KEYS)
            if val is not None
        )
        shaped = elements * elem_bytes
    nodes = case.get("nodes")
    nodes_total = 0
    has_estimated_nodes = False
    if isinstance(nodes, Sequence) and not isinstance(nodes, (str, bytes, bytearray)):
        single_node = len(nodes) == 1
        for node in nodes:
            if not isinstance(node, Mapping) or node.get("kind") == "boundary" or node.get("builder") == "graph_boundary":
                continue
            has_estimated_nodes = True
            if single_node:
                child = dict(node)
                for inherited in ("work_flops", "work_bytes", "canonical_key", "dtype", "legacy_case_id"):
                    if child.get(inherited) is None and case.get(inherited) is not None:
                        child[inherited] = case[inherited]
                nodes_total += estimate_working_set_bytes(child)
            else:
                nodes_total += estimate_working_set_bytes(node)
    resident_hbm = _positive_int(case.get("resident_hbm_bytes"))
    total = max(
        shaped,
        int(declared or 0),
        int(resident_hbm or 0),
        int(nodes_total),
        int(explicit or 0),
    )
    if total <= 0 and builder != "empty_event_pair" and not has_estimated_nodes:
        raise ProfilerUsageError("bench_working_set_unresolved")
    return total


def case_over_budget(case: Mapping[str, Any], budget: Mapping[str, Any] | None) -> bool:
    """True when the declared working set cannot fit the admitted S0 cap."""
    working_set = estimate_working_set_bytes(case)
    cap = budget.get("cap_bytes") if isinstance(budget, Mapping) else None
    return cap is not None and working_set > int(cap)


def _align(value: int, alignment: int) -> int:
    return -(-value // alignment) * alignment


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value <= 0 or not math.isfinite(float(value)):
        return None
    return int(value)


def _median(values: Sequence[float]) -> float:
    ordered = sorted(float(item) for item in values)
    if not ordered:
        return 0.0
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(item) for item in values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * fraction
    low, high = int(math.floor(position)), int(math.ceil(position))
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def _cv_pct(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    nums = [float(item) for item in values]
    mean = sum(nums) / len(nums)
    if mean <= 0.0 or not math.isfinite(mean):
        return 0.0
    variance = sum((val - mean) ** 2 for val in nums) / len(nums)
    return math.sqrt(variance) / mean * _PCT_SCALE


def compute_busy_union_us(intervals: Sequence[tuple[float, float]]) -> float:
    """Compute exact union duration (us) of traced device kernel ``(start_us, end_us)`` intervals."""
    clean = sorted(
        (float(start), float(end))
        for start, end in intervals
        if math.isfinite(float(start)) and math.isfinite(float(end)) and float(end) > float(start)
    )
    if not clean:
        return 0.0
    total = 0.0
    cur_start, cur_end = clean[0]
    for start, end in clean[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    return total + (cur_end - cur_start)


def _resolve_traced_repeat_samples(
    traced_intervals_us: Sequence[Any] | None,
    *,
    total_repeats: int,
) -> list[float] | None:
    """Resolve verified per-repeat busy-union durations; return None if trace evidence mismatches."""
    if not traced_intervals_us or total_repeats < 1:
        return None
    items = list(traced_intervals_us)
    first = items[0]
    is_flat_pair = (
        isinstance(first, (tuple, list))
        and len(first) == 2
        and isinstance(first[0], (int, float))
        and not isinstance(first[0], bool)
    )
    if is_flat_pair:
        if total_repeats != 1:
            return None
        val = compute_busy_union_us(items)
        return [val] if val > 0.0 else None
    if len(items) != total_repeats:
        return None
    resolved: list[float] = []
    for rep_intervals in items:
        if not isinstance(rep_intervals, (tuple, list)):
            return None
        val = compute_busy_union_us(rep_intervals)
        if val <= 0.0:
            return None
        resolved.append(val)
    return resolved


def reset_peak_memory_stats(
    torch_npu: Any, ordinal: int = 0, *, torch: Any = None
) -> bool:
    """Reset peak allocated NPU memory telemetry before one case execution."""
    surface = getattr(torch, "npu", None) if torch is not None else None
    for holder in (surface, torch_npu):
        reset_fn = getattr(holder, "reset_peak_memory_stats", None) if holder is not None else None
        if not callable(reset_fn):
            continue
        try:
            reset_fn(int(ordinal))
            return True
        except TimeoutError:
            raise
        except Exception as exc:
            _LOGGER.warning("Could not reset peak memory for the device: %s", exc)
            continue
    return False


def measure_peak_allocated_bytes(
    torch_npu: Any, ordinal: int = 0, *, torch: Any = None
) -> int | None:
    """Read real peak allocated HBM bytes via ``torch.npu.max_memory_allocated``."""
    surface = getattr(torch, "npu", None) if torch is not None else None
    for holder in (surface, torch_npu):
        getter = getattr(holder, "max_memory_allocated", None) if holder is not None else None
        if not callable(getter):
            continue
        try:
            raw = getter(int(ordinal))
        except TimeoutError:
            raise
        except Exception as exc:
            _LOGGER.warning("Could not read peak memory for the device: %s", exc)
            continue
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw >= 0:
            return int(raw)
    return None


def make_l2_flush_op(
    torch: Any,
    l2_bytes: int | None,
    ordinal: int = 0,
    *,
    cap_bytes: int = 0,
) -> Callable[[], Any] | None:
    """Create an explicit ``> 2x L2`` streaming flush op between repeats (incl. ACLGraph)."""
    size = _positive_int(l2_bytes)
    if size is None or torch is None:
        return None
    flush_bytes = L2_EVICT_MULTIPLE * size + CACHELINE_BYTES
    if cap_bytes > 0 and flush_bytes > cap_bytes:
        return None
    empty = getattr(torch, "empty", None)
    uint8 = getattr(torch, "uint8", None)
    if not callable(empty) or uint8 is None:
        return None
    try:
        scratch = empty(flush_bytes, dtype=uint8, device=f"npu:{int(ordinal)}")
    except TimeoutError:
        raise
    except Exception as exc:
        _LOGGER.warning("Could not allocate the L2 flush buffer: %s", exc)
        return None
    zero_ = getattr(scratch, "zero_", None)
    if callable(zero_):
        return lambda: zero_()
    fill_ = getattr(scratch, "fill_", None)
    if callable(fill_):
        return lambda: fill_(0)
    return None


class TorchTimingRuntime:
    """Adapter over the torch NPU event/stream primitives."""

    def __init__(self, torch: Any, *, allow_cpu_smoke: bool = False) -> None:
        self.torch = torch
        self.npu = getattr(torch, "npu", None)
        event_factory = getattr(self.npu, "Event", None)
        self.available = callable(event_factory)
        self.allow_cpu_smoke = bool(allow_cpu_smoke)
        self.source = (
            "torch.npu.Event(enable_timing=True)"
            if self.available
            else "perf_counter_host_fallback"
        )

    def require_device_timing(self) -> None:
        if not self.available and not self.allow_cpu_smoke:
            raise ProfilerUsageError(
                "bench_host_fallback_forbidden: torch.npu.Event is unavailable; "
                "pass --allow-cpu-smoke explicitly for offline CPU smoke runs"
            )

    def new_event(self) -> Any:
        return self.npu.Event(enable_timing=True)

    def new_stream(self) -> Any:
        factory = getattr(self.npu, "Stream", None)
        if not callable(factory):
            raise ProfilerQueryError("npu_stream_isolation_failed: torch.npu.Stream is unavailable")
        try:
            return factory()
        except TimeoutError:
            raise
        except Exception as exc:
            raise ProfilerQueryError(f"npu_stream_isolation_failed: could not create a benchmark stream: {exc}") from exc

    def current_stream(self) -> Any:
        factory = getattr(self.npu, "current_stream", None)
        return factory() if callable(factory) else None

    def stream_context(self, stream: Any) -> Any:
        if stream is None:
            return contextlib.nullcontext()
        factory = getattr(self.npu, "stream", None)
        if not callable(factory):
            raise ProfilerQueryError("npu_stream_isolation_failed: torch.npu.stream is unavailable")
        try:
            return factory(stream)
        except TimeoutError:
            raise
        except Exception as exc:
            raise ProfilerQueryError(
                f"npu_stream_isolation_failed: could not enter the benchmark stream context: {exc}"
            ) from exc

    def record(self, event: Any, stream: Any = None) -> None:
        if stream is None:
            event.record()
        else:
            event.record(stream)

    def wait_event(self, stream: Any, event: Any) -> bool:
        waiter = getattr(stream, "wait_event", None)
        if callable(waiter):
            waiter(event)
            return True
        current = self.current_stream()
        current_waiter = getattr(current, "wait_event", None)
        if callable(current_waiter):
            current_waiter(event)
            return True
        return False

    def synchronize_event(self, event: Any) -> None:
        synchronize = getattr(event, "synchronize", None)
        if callable(synchronize):
            synchronize()
            return
        self.synchronize()

    def query_event(self, event: Any) -> bool | None:
        """Return True if ``event`` already completed on device, False if pending, None if unsupported."""
        query = getattr(event, "query", None)
        if not callable(query):
            return None
        try:
            result = query()
        except TimeoutError:
            raise
        except Exception as exc:
            _LOGGER.warning("Could not query benchmark event completion: %s", exc)
            return None
        return bool(result) if isinstance(result, bool) else None

    def elapsed_us(self, start: Any, end: Any) -> float:
        elapsed_ms = float(start.elapsed_time(end))
        return elapsed_ms * _US_PER_MS

    def synchronize(self) -> None:
        sync = getattr(self.npu, "synchronize", None)
        if callable(sync):
            sync()


def _is_bimodal_underrun(
    durations_us: Sequence[float], enqueue_samples_us: Sequence[float]
) -> bool:
    """Detect mid-burst underrun where fast device repeats mix with host-launch-floor tail."""
    if len(durations_us) < 2 or not enqueue_samples_us:
        return False
    enq_p50 = _median(enqueue_samples_us)
    if enq_p50 < _BLOCKER_BIMODAL_MIN_ENQUEUE_US:
        return False
    min_d = min(durations_us)
    max_d = max(durations_us)
    if max_d < _BLOCKER_BIMODAL_HOST_FLOOR_RATIO * enq_p50:
        return False
    if max_d < _BLOCKER_BIMODAL_TAIL_RATIO * max(min_d, 1.0):
        return False
    return _cv_pct(durations_us) >= _BLOCKER_BIMODAL_CV_PCT


def _is_host_floor_suspect(
    durations_us: Sequence[float], enqueue_samples_us: Sequence[float]
) -> bool:
    """True when every repeat sits on the host-enqueue floor (candidate full-burst underrun)."""
    if not durations_us or not enqueue_samples_us:
        return False
    enq_p50 = _median(enqueue_samples_us)
    if enq_p50 < _BLOCKER_BIMODAL_MIN_ENQUEUE_US:
        return False
    min_d = min(durations_us)
    med_d = _median(durations_us)
    low = _BLOCKER_HOST_FLOOR_LOW_RATIO * enq_p50
    high = _BLOCKER_HOST_FLOOR_HIGH_RATIO * enq_p50
    return low <= min_d <= high and low <= med_d <= high


def _evaluate_saturation(
    *,
    blocked: bool,
    blocker_ms: float | None,
    blocker_net_hold_ms: float | None,
    blocker_arm_us: float | None,
    enqueue_us: float,
    blocked_enqueue_us: float | None,
    blocker_completed_early: bool | None,
    bimodal_underrun: bool = False,
) -> tuple[bool | None, bool, bool]:
    """Return ``(qualified, underrun, near_limit)`` for a stream-blocked sample or burst."""
    if blocker_ms is None:
        return None, False, False
    blocker_us = float(blocker_ms) * _US_PER_MS
    net_limit_us = (
        float(blocker_net_hold_ms) * _US_PER_MS
        if blocker_net_hold_ms is not None
        else None
    )
    if not blocked or blocker_us <= 0.0 or blocked_enqueue_us is None:
        return False, True, True
    wall_overrun = blocked_enqueue_us > blocker_us * _BLOCKER_QUAL_MARGIN
    net_overrun = (
        net_limit_us is not None
        and (net_limit_us <= 0.0 or enqueue_us > net_limit_us * _BLOCKER_QUAL_MARGIN)
    )
    arm_overrun = (
        blocker_arm_us is not None
        and blocker_arm_us >= blocker_us * _BLOCKER_QUAL_MARGIN
    )
    underrun = bool(
        blocker_completed_early is True
        or wall_overrun
        or net_overrun
        or arm_overrun
        or bimodal_underrun
    )
    near_limit = bool(
        underrun
        or blocked_enqueue_us > blocker_us * _BLOCKER_ADAPT_UTIL_RATIO
        or (net_limit_us is not None and enqueue_us > net_limit_us * _BLOCKER_ADAPT_UTIL_RATIO)
    )
    return (not underrun), underrun, near_limit


class AdaptiveBlockerArm:
    """Callable stream-blocker prefix supporting adaptive hold-budget scaling."""

    def __init__(
        self,
        blocker: StreamBlocker,
        unit_op: Callable[[], Any],
        *,
        max_hold_ms: float = BLOCKER_MAX_HOLD_MS,
    ) -> None:
        self.blocker = blocker
        self.unit_op = unit_op
        self.max_hold_ms = float(max_hold_ms)
        self.scalable = bool(
            blocker.calibrated
            and blocker.unit_ms is not None
            and blocker.unit_ms > 0.0
            and blocker.net_unit_hold_ms > 0.0
        )

    def __call__(self) -> None:
        for _ in range(int(self.blocker.repeats)):
            self.unit_op()

    def scale_for_hold_ms(
        self, desired_hold_ms: float
    ) -> tuple[Callable[[], None], float, float, int]:
        """Return ``(arm_fn, total_device_ms, net_hold_ms, repeats)`` for ``desired_hold_ms``."""
        repeats, total_ms, net_ms = self.blocker.size_for_hold_ms(
            desired_hold_ms, max_hold_ms=self.max_hold_ms
        )
        unit_op = self.unit_op

        def _arm() -> None:
            for _ in range(repeats):
                unit_op()

        return _arm, total_ms, net_ms, repeats


class StreamBlocker:
    """Recalibrated each run to ~2.5 ms of queued work on a private stream, scalable on demand."""

    def __init__(
        self,
        *,
        target_ms: float = BLOCKER_TARGET_MS,
        max_repeats: int = BLOCKER_MAX_REPEATS,
        max_hold_ms: float = BLOCKER_MAX_HOLD_MS,
    ) -> None:
        self.target_ms = float(target_ms)
        self.max_repeats = int(max_repeats)
        self.max_hold_ms = float(max_hold_ms)
        self.unit_ms: float | None = None
        self.unit_host_ms: float | None = None
        self.repeats = 0
        self.estimated_ms = 0.0
        self.calibrated = False

    def calibrate(self, unit_ms: Any, *, unit_host_ms: float | None = None) -> StreamBlocker:
        if isinstance(unit_ms, bool) or not isinstance(unit_ms, (int, float)):
            raise ProfilerUsageError("bench_blocker_unit_invalid: unit op duration unknown")
        measured = float(unit_ms)
        if measured <= 0 or not math.isfinite(measured):
            raise ProfilerUsageError("bench_blocker_unit_invalid: unit op duration unknown")
        host_ms = (
            float(unit_host_ms)
            if isinstance(unit_host_ms, (int, float)) and not isinstance(unit_host_ms, bool)
            and 0 <= unit_host_ms <= sys.float_info.max
            else None
        )
        repeats = min(max(1, int(round(self.target_ms / measured))), self.max_repeats)
        self.unit_ms = measured
        self.unit_host_ms = host_ms
        self.repeats = repeats
        self.estimated_ms = measured * repeats
        self.calibrated = (
            host_ms is not None and self.target_ms * _CAL_LOW_RATIO
            <= self.estimated_ms
            <= self.target_ms * _CAL_HIGH_RATIO
        )
        return self

    @property
    def net_unit_hold_ms(self) -> float:
        if self.unit_ms is None or self.unit_ms <= 0.0 or self.unit_host_ms is None:
            return 0.0
        return max(0.0, self.unit_ms - self.unit_host_ms)

    @property
    def effective_hold_ms(self) -> float:
        """Net post-arming device hold window remaining after host finishes launching the blocker."""
        if self.unit_ms is None or self.repeats <= 0 or self.unit_host_ms is None:
            return 0.0
        if self.unit_host_ms <= 0.0:
            return float(self.estimated_ms)
        if self.unit_ms > self.unit_host_ms:
            return float(self.repeats) * (self.unit_ms - self.unit_host_ms)
        return float(self.unit_ms)

    @property
    def device_bound(self) -> bool:
        if self.unit_ms is None or self.unit_ms <= 0.0 or self.unit_host_ms is None:
            return False
        if self.unit_host_ms <= 0.0:
            return True
        return self.unit_ms >= _BLOCKER_DEVICE_HOST_RATIO * self.unit_host_ms

    def size_for_hold_ms(
        self, desired_hold_ms: float, *, max_hold_ms: float | None = None
    ) -> tuple[int, float, float]:
        """Size ``(repeats, total_device_ms, net_hold_ms)`` to hold at least ``desired_hold_ms``."""
        if self.unit_ms is None or self.unit_ms <= 0.0 or self.unit_host_ms is None:
            return self.repeats, self.estimated_ms, self.effective_hold_ms
        cap_ms = max(self.estimated_ms, self.max_hold_ms if max_hold_ms is None else float(max_hold_ms))
        cap_repeats = min(self.max_repeats, max(self.repeats, int(math.floor(cap_ms / self.unit_ms))))
        net_per_rep = self.unit_ms - self.unit_host_ms
        if net_per_rep <= 0.0:
            return self.repeats, self.estimated_ms, float(self.unit_ms)
        target_net = max(float(desired_hold_ms), self.effective_hold_ms)
        needed = int(math.ceil(target_net / net_per_rep))
        repeats = min(cap_repeats, max(self.repeats, needed))
        return repeats, float(repeats) * self.unit_ms, float(repeats) * net_per_rep

    def build_arm(
        self, unit_op: Callable[[], Any], *, max_hold_ms: float | None = None
    ) -> AdaptiveBlockerArm:
        return AdaptiveBlockerArm(
            self,
            unit_op,
            max_hold_ms=self.max_hold_ms if max_hold_ms is None else float(max_hold_ms),
        )

    @property
    def blocked_us(self) -> float:
        return float(self.estimated_ms) * _US_PER_MS

    def receipt(self) -> dict[str, Any]:
        return {
            "target_ms": self.target_ms,
            "unit_ms": self.unit_ms,
            "unit_host_ms": round(self.unit_host_ms, _ROUND_US) if self.unit_host_ms is not None else None,
            "repeats": self.repeats,
            "estimated_ms": round(self.estimated_ms, _ROUND_US),
            "effective_hold_ms": round(self.effective_hold_ms, _ROUND_US),
            "max_hold_ms": round(self.max_hold_ms, _ROUND_US),
            "blocked_us": round(self.blocked_us, _ROUND_US),
            "calibrated": self.calibrated,
            "device_bound": self.device_bound,
            "basis": "measured single-unit device time on blocker_stream",
        }


def calibrate_blocker(
    runtime: TorchTimingRuntime,
    unit_op: Callable[[], Any],
    *,
    blocker: StreamBlocker | None = None,
    stream: Any = None,
) -> StreamBlocker:
    """Measure one unit op's device and host launch times on the blocker stream."""
    active = blocker or StreamBlocker()
    if not runtime.available:
        runtime.require_device_timing()
        active.unit_ms = None
        active.unit_host_ms = None
        active.repeats = 0
        active.estimated_ms = 0.0
        active.calibrated = False
        return active
    unit_stream = stream if stream is not None else runtime.new_stream()
    start, end = runtime.new_event(), runtime.new_event()
    with runtime.stream_context(unit_stream):
        for _ in range(_BLOCKER_CAL_WARMUPS):
            unit_op()
    runtime.synchronize()
    with runtime.stream_context(unit_stream):
        runtime.record(start, unit_stream)
        host_begin = time.perf_counter_ns()
        for _ in range(_BLOCKER_CAL_BURST):
            unit_op()
        host_end = time.perf_counter_ns()
        runtime.record(end, unit_stream)
    runtime.synchronize_event(end)
    elapsed_ms = runtime.elapsed_us(start, end) / (_US_PER_MS * _BLOCKER_CAL_BURST)
    unit_host_ms = (host_end - host_begin) / (float(HZ_PER_MHZ) * _BLOCKER_CAL_BURST)
    return active.calibrate(elapsed_ms, unit_host_ms=unit_host_ms)


class EventTimer:
    """Preallocated start/end events (plus reusable burst pairs) and optional blocker prefix."""

    def __init__(self, runtime: TorchTimingRuntime) -> None:
        self.runtime = runtime
        self.start = runtime.new_event() if runtime.available else None
        self.end = runtime.new_event() if runtime.available else None
        self._burst_events: list[tuple[Any, Any]] = []

    def _ensure_burst_events(self, count: int) -> list[tuple[Any, Any]]:
        while len(self._burst_events) < count:
            self._burst_events.append((self.runtime.new_event(), self.runtime.new_event()))
        return self._burst_events[:count]

    def measure(
        self,
        enqueue: Callable[[], Any],
        *,
        stream: Any = None,
        blocker: Callable[[], Any] | None = None,
        blocker_ms: float | None = None,
        blocker_net_hold_ms: float | None = None,
        blocker_stream: Any = None,
        blocker_done: Any = None,
        rendezvous: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        if not self.runtime.available:
            self.runtime.require_device_timing()
            return self._host_measure(enqueue)
        blocker_begin = time.perf_counter_ns() if blocker is not None else None
        blocked = False
        if blocker is not None:
            with self.runtime.stream_context(blocker_stream):
                blocker()
            if blocker_done is not None:
                self.runtime.record(blocker_done, blocker_stream)
                blocked = self.runtime.wait_event(stream, blocker_done)
        if callable(rendezvous):
            with self.runtime.stream_context(stream):
                rendezvous()
        host_begin = time.perf_counter_ns()
        self.runtime.record(self.start, stream)
        with self.runtime.stream_context(stream):
            enqueue()
        self.runtime.record(self.end, stream)
        host_end = time.perf_counter_ns()
        enqueue_us = (host_end - host_begin) / _US_PER_MS
        blocker_arm_us = (host_begin - blocker_begin) / _US_PER_MS if blocker_begin is not None else None
        blocked_enqueue_us = (host_end - blocker_begin) / _US_PER_MS if blocker_begin is not None else None
        blocker_completed_early = (
            self.runtime.query_event(blocker_done)
            if (blocker is not None and blocker_done is not None)
            else None
        )
        self.runtime.synchronize_event(self.end)
        duration_us = self.runtime.elapsed_us(self.start, self.end)
        qualified, underrun, near_limit = _evaluate_saturation(
            blocked=blocked,
            blocker_ms=blocker_ms,
            blocker_net_hold_ms=blocker_net_hold_ms,
            blocker_arm_us=blocker_arm_us,
            enqueue_us=enqueue_us,
            blocked_enqueue_us=blocked_enqueue_us,
            blocker_completed_early=blocker_completed_early,
        )
        return {
            "duration_us": duration_us,
            "enqueue_us": enqueue_us,
            "blocker_arm_us": blocker_arm_us,
            "blocked_enqueue_us": blocked_enqueue_us,
            "blocker_ms": blocker_ms,
            "blocker_completed_early": blocker_completed_early,
            "underrun": underrun,
            "near_limit": near_limit,
            "stream_saturated_qualified": qualified,
            "mode": "stream_saturated" if blocker is not None else "eager",
        }

    def measure_burst(
        self,
        enqueue: Callable[[], Any],
        count: int,
        *,
        stream: Any = None,
        blocker: Callable[[], Any] | None = None,
        blocker_ms: float | None = None,
        blocker_net_hold_ms: float | None = None,
        blocker_stream: Any = None,
        blocker_done: Any = None,
        rendezvous: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        """Queue ``count`` back-to-back timed repeats behind one blocker arming."""
        n_reps = max(1, int(count))
        if not self.runtime.available:
            self.runtime.require_device_timing()
            samples = [self._host_measure(enqueue) for _ in range(n_reps)]
            return {
                "durations_us": [s["duration_us"] for s in samples],
                "enqueue_us_samples": [],
                "burst_enqueue_us": None,
                "blocker_arm_us": None,
                "blocked_enqueue_us": None,
                "blocker_ms": None,
                "blocker_completed_early": None,
                "bimodal_underrun": False,
                "underrun": False,
                "near_limit": False,
                "stream_saturated_qualified": None,
                "mode": HOST_FALLBACK,
            }
        if n_reps == 1:
            one = self.measure(
                enqueue,
                stream=stream,
                blocker=blocker,
                blocker_ms=blocker_ms,
                blocker_net_hold_ms=blocker_net_hold_ms,
                blocker_stream=blocker_stream,
                blocker_done=blocker_done,
                rendezvous=rendezvous,
            )
            return {
                "durations_us": [one["duration_us"]],
                "enqueue_us_samples": [one["enqueue_us"]] if one["enqueue_us"] is not None else [],
                "burst_enqueue_us": one["enqueue_us"],
                "blocker_arm_us": one.get("blocker_arm_us"),
                "blocked_enqueue_us": one.get("blocked_enqueue_us"),
                "blocker_ms": blocker_ms,
                "blocker_completed_early": one.get("blocker_completed_early"),
                "bimodal_underrun": False,
                "underrun": bool(one.get("underrun")),
                "near_limit": bool(one.get("near_limit")),
                "stream_saturated_qualified": one["stream_saturated_qualified"],
                "mode": one["mode"],
            }
        pairs = self._ensure_burst_events(n_reps)
        blocker_begin = time.perf_counter_ns() if blocker is not None else None
        blocked = False
        if blocker is not None:
            with self.runtime.stream_context(blocker_stream):
                blocker()
            if blocker_done is not None:
                self.runtime.record(blocker_done, blocker_stream)
                blocked = self.runtime.wait_event(stream, blocker_done)
        if callable(rendezvous):
            with self.runtime.stream_context(stream):
                rendezvous()
        host_begin = time.perf_counter_ns()
        per_repeat_enqueue_us: list[float] = []
        with self.runtime.stream_context(stream):
            for start_ev, end_ev in pairs:
                rep_begin = time.perf_counter_ns()
                self.runtime.record(start_ev, stream)
                enqueue()
                self.runtime.record(end_ev, stream)
                per_repeat_enqueue_us.append((time.perf_counter_ns() - rep_begin) / _US_PER_MS)
        host_end = time.perf_counter_ns()
        burst_enqueue_us = (host_end - host_begin) / _US_PER_MS
        blocker_arm_us = (host_begin - blocker_begin) / _US_PER_MS if blocker_begin is not None else None
        blocked_enqueue_us = (host_end - blocker_begin) / _US_PER_MS if blocker_begin is not None else None
        blocker_completed_early = (
            self.runtime.query_event(blocker_done)
            if (blocker is not None and blocker_done is not None)
            else None
        )
        self.runtime.synchronize_event(pairs[-1][1])
        durations_us = [self.runtime.elapsed_us(start_ev, end_ev) for start_ev, end_ev in pairs]
        bimodal = (
            _is_bimodal_underrun(durations_us, per_repeat_enqueue_us)
            if blocker is not None
            else False
        )
        qualified, underrun, near_limit = _evaluate_saturation(
            blocked=blocked,
            blocker_ms=blocker_ms,
            blocker_net_hold_ms=blocker_net_hold_ms,
            blocker_arm_us=blocker_arm_us,
            enqueue_us=burst_enqueue_us,
            blocked_enqueue_us=blocked_enqueue_us,
            blocker_completed_early=blocker_completed_early,
            bimodal_underrun=bimodal,
        )
        return {
            "durations_us": durations_us,
            "enqueue_us_samples": per_repeat_enqueue_us,
            "burst_enqueue_us": burst_enqueue_us,
            "blocker_arm_us": blocker_arm_us,
            "blocked_enqueue_us": blocked_enqueue_us,
            "blocker_ms": blocker_ms,
            "blocker_completed_early": blocker_completed_early,
            "bimodal_underrun": bimodal,
            "underrun": underrun,
            "near_limit": near_limit,
            "stream_saturated_qualified": qualified,
            "mode": "stream_saturated" if blocker is not None else "eager",
        }

    def _host_measure(self, enqueue: Callable[[], Any]) -> dict[str, Any]:
        begin = time.perf_counter_ns()
        enqueue()
        self.runtime.synchronize()
        duration_us = (time.perf_counter_ns() - begin) / _US_PER_MS
        return {
            "duration_us": duration_us,
            "enqueue_us": None,
            "stream_saturated_qualified": None,
            "mode": HOST_FALLBACK,
        }


def measurement_modes(
    kind: str, *, nbytes: int | None = None, observed_us: float | None = None
) -> tuple[str, ...]:
    """Return the qualified timing modes for one case."""
    small = bool(observed_us is not None and observed_us < SMALL_OP_US)
    if nbytes is not None and kind == "collective" and nbytes <= SMALL_COLLECTIVE_BYTES:
        small = True
    return STREAM_SATURATION_MODES if small else ("eager",)


class MeasurementProtocol:
    """5 warmups + 3 trials x 20 device-event repeats per qualified mode."""

    def __init__(
        self,
        runtime: TorchTimingRuntime,
        *,
        warmups: int = WARMUPS,
        trials: int = TRIALS,
        repeats: int = REPEATS,
    ) -> None:
        self.runtime = runtime
        self.timer = EventTimer(runtime)
        self.warmups = int(warmups)
        self.trials = int(trials)
        self.repeats = int(repeats)
        self.blocker_stream = runtime.new_stream() if runtime.available else None
        self.blocker_done = runtime.new_event() if runtime.available else None

    @staticmethod
    def _resolve_blocker_plan(
        blocker: Any,
        blocker_receipt: Mapping[str, Any] | None,
        desired_hold_ms: float | None = None,
    ) -> tuple[Callable[[], Any] | None, float | None, float | None, bool, float]:
        """Return ``(arm_fn, total_ms, net_hold_ms, scalable, max_hold_ms)``."""
        if blocker is None:
            return None, None, None, False, 0.0
        scale_fn = getattr(blocker, "scale_for_hold_ms", None)
        if callable(scale_fn) and getattr(blocker, "scalable", False):
            target = (
                float(desired_hold_ms)
                if desired_hold_ms is not None
                else float((blocker_receipt or {}).get("estimated_ms") or BLOCKER_TARGET_MS)
            )
            arm_fn, total_ms, net_ms, _reps = scale_fn(target)
            max_hold = float(getattr(blocker, "max_hold_ms", BLOCKER_MAX_HOLD_MS))
            return arm_fn, total_ms, net_ms, True, max(total_ms, max_hold)
        est_raw = (blocker_receipt or {}).get("estimated_ms")
        est_ms = float(est_raw) if isinstance(est_raw, (int, float)) and not isinstance(est_raw, bool) else None
        net_raw = (blocker_receipt or {}).get("effective_hold_ms")
        net_ms = (
            float(net_raw)
            if isinstance(net_raw, (int, float)) and not isinstance(net_raw, bool) and net_raw > 0
            else None
        )
        return blocker, est_ms, net_ms, False, float(est_ms or 0.0)

    @staticmethod
    def _choose_burst_size(
        remaining: int,
        est_enqueue_us: float,
        *,
        max_net_hold_ms: float,
        max_burst: int,
    ) -> int:
        limit = max(1, min(int(remaining), int(max_burst)))
        if limit <= 1 or est_enqueue_us <= 0.0 or max_net_hold_ms <= 0.0:
            return limit
        safe_budget_us = (float(max_net_hold_ms) * _US_PER_MS) / _BLOCKER_SAFETY_FACTOR
        fit = int(safe_budget_us // max(float(est_enqueue_us), 1.0))
        return max(1, min(limit, fit))

    def _call_timer_measure(
        self,
        enqueue: Callable[[], Any],
        *,
        stream: Any,
        blocker: Callable[[], Any] | None,
        blocker_ms: float | None,
        blocker_net_hold_ms: float | None,
        rendezvous: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "stream": stream,
            "blocker": blocker,
            "blocker_ms": blocker_ms,
            "blocker_stream": self.blocker_stream,
            "blocker_done": self.blocker_done,
        }
        if blocker_net_hold_ms is not None:
            kwargs["blocker_net_hold_ms"] = blocker_net_hold_ms
        if callable(rendezvous):
            kwargs["rendezvous"] = rendezvous
        return self.timer.measure(enqueue, **kwargs)

    def _measure_saturated_single(
        self,
        enqueue: Callable[[], Any],
        *,
        stream: Any,
        blocker: Any,
        blocker_receipt: Mapping[str, Any] | None,
        est_enqueue_us: float,
        desired_hold_ms: float,
        pre_repeat: Callable[[], Any] | None = None,
        deadline_monotonic: float | None = None,
        allow_retries: bool = True,
        rendezvous: Callable[[], Any] | None = None,
    ) -> tuple[dict[str, Any], float, float, int, bool]:
        """Run one blocked measurement with adaptive hold scaling & underrun retry."""
        base_ms = float((blocker_receipt or {}).get("estimated_ms") or BLOCKER_TARGET_MS)
        target_ms = max(base_ms, float(desired_hold_ms))
        if est_enqueue_us > 0.0:
            target_ms = max(target_ms, _BLOCKER_SAFETY_FACTOR * est_enqueue_us / _US_PER_MS)
        retries = 0
        deadline_hit = False
        sample: dict[str, Any] = {}
        max_attempts = (_BLOCKER_MAX_RETRIES + 1) if allow_retries else 1
        for attempt in range(max_attempts):
            if allow_retries and deadline_monotonic is not None and time.monotonic() >= float(deadline_monotonic):
                deadline_hit = True
                break
            arm_fn, total_ms, net_ms, scalable, max_hold = self._resolve_blocker_plan(
                blocker, blocker_receipt, target_ms
            )
            if callable(pre_repeat):
                pre_repeat()
            sample = self._call_timer_measure(
                enqueue,
                stream=stream,
                blocker=arm_fn,
                blocker_ms=total_ms,
                blocker_net_hold_ms=net_ms,
                rendezvous=rendezvous,
            )
            enq_us = sample.get("enqueue_us")
            if isinstance(enq_us, (int, float)) and enq_us > 0.0:
                est_enqueue_us = max(est_enqueue_us, float(enq_us))
            underrun = bool(sample.get("underrun")) or (sample.get("stream_saturated_qualified") is False)
            near_limit = bool(sample.get("near_limit"))
            if not allow_retries:
                return sample, est_enqueue_us, target_ms, retries, deadline_hit
            if not underrun and not (near_limit and scalable and total_ms is not None and total_ms < max_hold):
                return sample, est_enqueue_us, target_ms, retries, deadline_hit
            if attempt >= _BLOCKER_MAX_RETRIES:
                break
            if scalable and total_ms is not None and total_ms < max_hold:
                obs_ms = max(est_enqueue_us, float(sample.get("blocked_enqueue_us") or 0.0)) / _US_PER_MS
                target_ms = min(max_hold, max(total_ms * 2.0, _BLOCKER_SAFETY_FACTOR * obs_ms))
                retries += 1
                continue
            limit_us = float(total_ms or 0.0) * _US_PER_MS * _BLOCKER_QUAL_MARGIN
            if not underrun or (isinstance(enq_us, (int, float)) and float(enq_us) > limit_us):
                break
            if retries >= 1:
                break
            retries += 1
        return sample, est_enqueue_us, target_ms, retries, deadline_hit

    def _measure_saturated_subburst(
        self,
        enqueue: Callable[[], Any],
        *,
        chunk: int,
        stream: Any,
        blocker: Any,
        blocker_receipt: Mapping[str, Any] | None,
        est_enqueue_us: float,
        desired_hold_ms: float,
        host_floor_verified: bool,
        deadline_monotonic: float | None = None,
    ) -> tuple[dict[str, Any], int, float, float, int, bool, bool]:
        """Run one sub-burst behind a scaled blocker, catching both HIGH285 and LOW22 underruns."""
        cur_chunk = max(1, int(chunk))
        base_ms = float((blocker_receipt or {}).get("estimated_ms") or BLOCKER_TARGET_MS)
        target_ms = max(base_ms, float(desired_hold_ms))
        retries = 0
        deadline_hit = False
        burst: dict[str, Any] = {}
        for attempt in range(_BLOCKER_MAX_RETRIES + 1):
            if deadline_monotonic is not None and time.monotonic() >= float(deadline_monotonic):
                deadline_hit = True
                break
            if est_enqueue_us > 0.0:
                target_ms = max(target_ms, _BLOCKER_SAFETY_FACTOR * (cur_chunk * est_enqueue_us) / _US_PER_MS)
            arm_fn, total_ms, net_ms, scalable, max_hold = self._resolve_blocker_plan(
                blocker, blocker_receipt, target_ms
            )
            burst = self.timer.measure_burst(
                enqueue,
                cur_chunk,
                stream=stream,
                blocker=arm_fn,
                blocker_ms=total_ms,
                blocker_net_hold_ms=net_ms,
                blocker_stream=self.blocker_stream,
                blocker_done=self.blocker_done,
            )
            enq_list = burst.get("enqueue_us_samples") or ()
            if enq_list:
                est_enqueue_us = max(est_enqueue_us, float(_median(enq_list)))
            underrun = bool(burst.get("underrun")) or (burst.get("stream_saturated_qualified") is False)
            durs = burst.get("durations_us") or ()
            if (
                not underrun
                and not host_floor_verified
                and _is_host_floor_suspect(durs, enq_list)
                and ((scalable and total_ms is not None and total_ms < max_hold) or cur_chunk > 1)
            ):
                verify_ms = min(
                    max_hold,
                    max(float(total_ms or base_ms) * 2.0, _BLOCKER_SAFETY_FACTOR * est_enqueue_us / _US_PER_MS),
                )
                v_arm, v_total, v_net, _, _ = self._resolve_blocker_plan(blocker, blocker_receipt, verify_ms)
                probe_v = self._call_timer_measure(
                    enqueue,
                    stream=stream,
                    blocker=v_arm,
                    blocker_ms=v_total,
                    blocker_net_hold_ms=v_net,
                )
                if float(probe_v["duration_us"]) <= _BLOCKER_HOST_FLOOR_DROP_RATIO * min(durs):
                    underrun = True
                    burst["underrun"] = True
                    burst["stream_saturated_qualified"] = False
                    target_ms = verify_ms
                else:
                    host_floor_verified = True
            if not underrun:
                return burst, cur_chunk, est_enqueue_us, target_ms, retries, host_floor_verified, deadline_hit
            if attempt >= _BLOCKER_MAX_RETRIES:
                break
            can_expand = bool(scalable and total_ms is not None and total_ms < max_hold)
            obs_burst_ms = max(
                float(burst.get("burst_enqueue_us") or 0.0),
                float(burst.get("blocked_enqueue_us") or 0.0),
            ) / _US_PER_MS
            if can_expand:
                next_ms = min(max_hold, max(float(total_ms or base_ms) * 2.0, _BLOCKER_SAFETY_FACTOR * obs_burst_ms))
                if next_ms > target_ms:
                    target_ms = next_ms
                    if cur_chunk > 1 and _BLOCKER_SAFETY_FACTOR * obs_burst_ms > max_hold:
                        cur_chunk = max(1, cur_chunk // 2)
                    retries += 1
                    continue
            if cur_chunk > 1:
                cur_chunk = max(1, cur_chunk // 2)
                retries += 1
                continue
            limit_us = float(total_ms or 0.0) * _US_PER_MS * _BLOCKER_QUAL_MARGIN
            if est_enqueue_us > limit_us:
                break
            if retries >= 1:
                break
            retries += 1
        return burst, cur_chunk, est_enqueue_us, target_ms, retries, host_floor_verified, deadline_hit

    def _run_saturated_trial(
        self,
        enqueue: Callable[[], Any],
        *,
        eff_repeats: int,
        stream: Any,
        blocker: Any,
        blocker_receipt: Mapping[str, Any] | None,
        est_enqueue_us: float,
        desired_hold_ms: float,
        pre_repeat: Callable[[], Any] | None,
        cold_ring: ColdRing | None,
        deadline_monotonic: float | None,
        spmd_lockstep: bool = False,
        require_single_repeat_mode: bool = False,
        max_burst_repeats: int = _BLOCKER_MAX_BURST_REPEATS,
        collective_rendezvous: Callable[[], Any] | None = None,
    ) -> tuple[list[float], list[float], list[bool], float, float, int, bool, bool]:
        """Execute one ``stream_saturated`` trial with adaptive sub-bursting and bimodal verification."""
        use_single = bool(
            require_single_repeat_mode
            or spmd_lockstep
            or callable(pre_repeat)
            or callable(collective_rendezvous)
            or eff_repeats <= 1
        )
        _arm, _tot, net_ms, scalable, max_hold = self._resolve_blocker_plan(
            blocker, blocker_receipt, desired_hold_ms
        )
        max_net = max_hold if scalable else float(net_ms if net_ms is not None else max_hold)
        ring_slots = (
            int(cold_ring.plan["slots"])
            if isinstance(cold_ring, ColdRing) and cold_ring.allocated
            else _BLOCKER_MAX_BURST_REPEATS
        )
        max_burst = max(1, min(max_burst_repeats, eff_repeats, ring_slots))
        burst_size = self._choose_burst_size(
            eff_repeats, est_enqueue_us, max_net_hold_ms=max_net, max_burst=max_burst
        )
        total_retries = 0
        host_floor_verified = False
        deadline_hit = False
        for trial_attempt in range(1 if spmd_lockstep else 2):
            repeats_out: list[float] = []
            enqueue_samples: list[float] = []
            qualified_samples: list[bool] = []
            if use_single:
                for _ in range(eff_repeats):
                    sample, est_enqueue_us, desired_hold_ms, used, d_hit = self._measure_saturated_single(
                        enqueue,
                        stream=stream,
                        blocker=blocker,
                        blocker_receipt=blocker_receipt,
                        est_enqueue_us=est_enqueue_us,
                        desired_hold_ms=desired_hold_ms,
                        pre_repeat=pre_repeat,
                        deadline_monotonic=(None if spmd_lockstep else deadline_monotonic),
                        allow_retries=not spmd_lockstep,
                        rendezvous=collective_rendezvous,
                    )
                    total_retries += used
                    if d_hit or not sample:
                        deadline_hit = True
                        break
                    repeats_out.append(float(sample["duration_us"]))
                    if sample.get("enqueue_us") is not None:
                        enqueue_samples.append(float(sample["enqueue_us"]))
                    if sample.get("stream_saturated_qualified") is not None:
                        qualified_samples.append(bool(sample["stream_saturated_qualified"]))
            else:
                while len(repeats_out) < eff_repeats:
                    chunk = min(eff_repeats - len(repeats_out), burst_size)
                    burst, used_chunk, est_enqueue_us, desired_hold_ms, used, host_floor_verified, d_hit = (
                        self._measure_saturated_subburst(
                            enqueue,
                            chunk=chunk,
                            stream=stream,
                            blocker=blocker,
                            blocker_receipt=blocker_receipt,
                            est_enqueue_us=est_enqueue_us,
                            desired_hold_ms=desired_hold_ms,
                            host_floor_verified=host_floor_verified,
                            deadline_monotonic=deadline_monotonic,
                        )
                    )
                    total_retries += used
                    burst_size = min(burst_size, used_chunk)
                    if d_hit or not burst:
                        deadline_hit = True
                        break
                    repeats_out.extend(float(v) for v in (burst.get("durations_us") or ()))
                    enqueue_samples.extend(float(v) for v in (burst.get("enqueue_us_samples") or ()))
                    if burst.get("stream_saturated_qualified") is not None:
                        qualified_samples.append(bool(burst["stream_saturated_qualified"]))
            if deadline_hit:
                return repeats_out, enqueue_samples, qualified_samples, est_enqueue_us, desired_hold_ms, total_retries, True, True
            bimodal = _is_bimodal_underrun(repeats_out, enqueue_samples)
            if not bimodal:
                underrun_any = bool(qualified_samples and not all(qualified_samples))
                return repeats_out, enqueue_samples, qualified_samples, est_enqueue_us, desired_hold_ms, total_retries, underrun_any, False
            can_retry = (not spmd_lockstep) and trial_attempt == 0 and (
                (scalable and desired_hold_ms < max_hold) or (not use_single and burst_size > 1)
            )
            if can_retry:
                total_retries += 1
                burst_size = max(1, burst_size // 2)
                desired_hold_ms = min(max_hold, max(desired_hold_ms * 2.0, _BLOCKER_SAFETY_FACTOR * est_enqueue_us / _US_PER_MS))
                continue
            qualified_samples = [False]
            return repeats_out, enqueue_samples, qualified_samples, est_enqueue_us, desired_hold_ms, total_retries, True, False
        return [], [], [False], est_enqueue_us, desired_hold_ms, total_retries, True, deadline_hit

    def run(
        self,
        enqueue: Callable[[], Any],
        *,
        case_id: str,
        kind: str = "operator",
        nbytes: int | None = None,
        blocker: Callable[[], Any] | None = None,
        blocker_receipt: Mapping[str, Any] | None = None,
        stream: Any = None,
        cold_ring: ColdRing | None = None,
        hot_enqueue: Callable[[], Any] | None = None,
        hot_control_allowed: Callable[[], bool] | None = None,
        probe_reduce: Callable[[float], float] | None = None,
        collective_rendezvous: Callable[[], Any] | None = None,
        collective_rendezvous_kind: str | None = None,
        multi_op: bool = False,
        captured: bool = False,
        pre_repeat: Callable[[], Any] | None = None,
        traced_intervals_us: Sequence[tuple[float, float]] | None = None,
        warmups: int | None = None,
        trials: int | None = None,
        repeats: int | None = None,
        timing_modes: Sequence[str] | None = None,
        deadline_monotonic: float | None = None,
        world_size: int = 1,
        protocol_spec: TimingProtocolSpec | None = None,
    ) -> dict[str, Any]:
        """[Cohesive-Pipeline] Warmup, mode selection, repeat trials, and quantile summary."""
        eff_warmups = self.warmups if warmups is None else int(warmups)
        eff_trials = self.trials if trials is None else int(trials)
        eff_repeats = self.repeats if repeats is None else int(repeats)
        if protocol_spec is not None:
            eff_warmups = protocol_spec.warmups
            eff_trials = protocol_spec.trials
            eff_repeats = protocol_spec.repeats_per_trial
            timing_modes = protocol_spec.timing_modes or None
        if eff_warmups < 0 or eff_trials < 1 or eff_repeats < 1:
            raise ProfilerUsageError("bench_timing_protocol_invalid")
        self.runtime.require_device_timing()
        spmd_lockstep = bool(int(world_size) > 1 or callable(probe_reduce))
        eff_deadline = None if spmd_lockstep else deadline_monotonic
        deadline_hit = eff_deadline is not None and time.monotonic() >= float(eff_deadline)
        warmup_enq_us: list[float] = []
        for _ in range(eff_warmups):
            if eff_deadline is not None and time.monotonic() >= float(eff_deadline):
                deadline_hit = True
                break
            w_begin = time.perf_counter_ns()
            enqueue()
            warmup_enq_us.append((time.perf_counter_ns() - w_begin) / _US_PER_MS)
        self.runtime.synchronize()
        steady_warmups = warmup_enq_us[1:] if len(warmup_enq_us) > 1 else warmup_enq_us
        est_enqueue_us = float(_median(steady_warmups)) if steady_warmups else 0.0
        blocker_ready = (
            blocker is not None and (blocker_receipt or {}).get("calibrated") is True
            and (blocker_receipt or {}).get("estimated_ms", 0) > 0
        )
        if callable(probe_reduce):
            # Unconditionally participate across all ranks (no short-circuit) so a
            # MAX all-reduce returns > 0.0 whenever any rank lacks a calibrated blocker.
            blocker_unready = float(probe_reduce(0.0 if blocker_ready else 1.0))
            blocker_ready = bool(blocker_ready and blocker_unready <= 0.0)
        desired_hold_ms = float((blocker_receipt or {}).get("estimated_ms") or BLOCKER_TARGET_MS)
        probe_retries = 0
        lockstep_unreduced = bool(spmd_lockstep and not callable(probe_reduce))
        if timing_modes:
            modes = tuple(str(m) for m in timing_modes)
        elif lockstep_unreduced:
            # Multi-rank lockstep without a cross-rank probe reducer must never select
            # modes from rank-local probe timings or rank-local blocker readiness.
            modes = ("eager",)
        else:
            probe_blocker = (
                blocker
                if (blocker_ready and not (captured and kind == "collective"))
                else None
            )
            if probe_blocker is not None:
                probe, est_enqueue_us, desired_hold_ms, probe_retries, p_dead = (
                    self._measure_saturated_single(
                        enqueue,
                        stream=stream,
                        blocker=probe_blocker,
                        blocker_receipt=blocker_receipt,
                        est_enqueue_us=est_enqueue_us,
                        desired_hold_ms=desired_hold_ms,
                        deadline_monotonic=eff_deadline,
                        allow_retries=not spmd_lockstep,
                        rendezvous=collective_rendezvous,
                    )
                )
                if p_dead:
                    deadline_hit = True
            else:
                probe = self._call_timer_measure(
                    enqueue,
                    stream=stream,
                    blocker=None,
                    blocker_ms=None,
                    blocker_net_hold_ms=None,
                    rendezvous=collective_rendezvous,
                )
            observed = float(probe.get("duration_us") or 0.0)
            if callable(probe_reduce):
                observed = float(probe_reduce(observed))
            modes = measurement_modes(kind, nbytes=nbytes, observed_us=observed)
            probe_enq = probe.get("enqueue_us")
            if isinstance(probe_enq, (int, float)) and probe_enq > 0.0:
                est_enqueue_us = max(est_enqueue_us, float(probe_enq))
            if (
                not spmd_lockstep
                and blocker_ready
                and probe_blocker is not None
                and "stream_saturated" not in modes
                and probe_enq is not None
                and float(probe_enq) >= _HOST_DISPATCH_SATURATION_RATIO * max(observed, 1.0)
            ):
                modes = STREAM_SATURATION_MODES
        if not timing_modes and not lockstep_unreduced:
            if multi_op and not captured:
                modes = ("stream_saturated",) if blocker_ready else ("eager",)
            elif captured and (kind == "collective" or not blocker_ready):
                modes = ("eager",)
            elif captured and multi_op and blocker_ready and "stream_saturated" not in modes:
                modes = STREAM_SATURATION_MODES
        traced_samples = _resolve_traced_repeat_samples(
            traced_intervals_us, total_repeats=eff_trials * eff_repeats
        )
        has_traced = traced_samples is not None
        clock_operator = CLOCK_OPERATOR_BUSY_UNION if has_traced else CLOCK_OPERATOR_ELAPSED_SPAN
        rendezvous_label = (
            str(collective_rendezvous_kind or COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE)
            if (callable(collective_rendezvous) and self.runtime.available)
            else None
        )
        payload: dict[str, Any] = {
            "schema": TIMING_SCHEMA,
            "case_id": str(case_id),
            "protocol": "warmups + trials x repeats device events",
            "warmups": eff_warmups,
            "trials": eff_trials,
            "repeats": eff_repeats,
            "kind": kind,
            "nbytes": nbytes,
            "startup_ms": 0.0,
            "inclusive_minimum": True,
            "timer_source": self.runtime.source,
            "clock_operator": clock_operator,
            "traced_interval_verified": has_traced,
            "blocker": dict(blocker_receipt) if blocker_receipt else None,
            "stream_saturated": "stream_saturated" in modes,
            "stream_saturated_available": bool(blocker_ready),
            "explicit_l2_flush": callable(pre_repeat),
            "collective_rendezvous": rendezvous_label,
            "spmd_lockstep": bool(spmd_lockstep),
            "deadline_exceeded": bool(deadline_hit),
            "modes": {},
        }
        if has_traced and traced_samples is not None:
            payload["traced_busy_union_us"] = round(_median(traced_samples), _ROUND_US)
        qualified = bool(self.runtime.available and not deadline_hit)
        host_timed = (
            not self.runtime.available
            or self.runtime.source == "perf_counter_host_fallback"
        )
        if "stream_saturated" in modes and not blocker_ready:
            qualified = False
        sat_underrun_detected = False
        for mode in modes:
            active_blocker = blocker if mode == "stream_saturated" and blocker_ready else None
            trials_out: list[dict[str, Any]] = []
            all_repeats: list[float] = []
            all_enqueue: list[float] = []
            sample_cursor = 0
            mode_underrun = False
            mode_retries = probe_retries if mode == "stream_saturated" else 0
            for trial_index in range(eff_trials):
                repeats_out: list[float] = []
                enqueue_samples: list[float] = []
                qualified_samples: list[bool] = []
                if active_blocker is not None and not host_timed:
                    (
                        raw_durs,
                        enqueue_samples,
                        qualified_samples,
                        est_enqueue_us,
                        desired_hold_ms,
                        t_retries,
                        t_underrun,
                        t_dead,
                    ) = self._run_saturated_trial(
                        enqueue,
                        eff_repeats=eff_repeats,
                        stream=stream,
                        blocker=active_blocker,
                        blocker_receipt=blocker_receipt,
                        est_enqueue_us=est_enqueue_us,
                        desired_hold_ms=desired_hold_ms,
                        pre_repeat=pre_repeat,
                        cold_ring=cold_ring,
                        deadline_monotonic=eff_deadline,
                        spmd_lockstep=spmd_lockstep,
                        require_single_repeat_mode=bool(protocol_spec and protocol_spec.require_single_repeat_mode),
                        max_burst_repeats=(protocol_spec.burst_repeats_per_arm if protocol_spec
                                           else _BLOCKER_MAX_BURST_REPEATS),
                        collective_rendezvous=collective_rendezvous,
                    )
                    mode_retries += t_retries
                    if t_underrun:
                        mode_underrun = True
                    if t_dead:
                        deadline_hit = True
                        qualified = False
                    for dur in raw_durs:
                        if traced_samples is not None and sample_cursor < len(traced_samples):
                            repeats_out.append(traced_samples[sample_cursor])
                        else:
                            repeats_out.append(dur)
                        sample_cursor += 1
                    all_enqueue.extend(enqueue_samples)
                else:
                    for _ in range(eff_repeats):
                        if eff_deadline is not None and time.monotonic() >= float(eff_deadline):
                            deadline_hit = True
                            qualified = False
                            break
                        if callable(pre_repeat):
                            pre_repeat()
                        sample = self._call_timer_measure(
                            enqueue,
                            stream=stream,
                            blocker=None,
                            blocker_ms=None,
                            blocker_net_hold_ms=None,
                            rendezvous=collective_rendezvous,
                        )
                        dur_us = (
                            traced_samples[sample_cursor]
                            if traced_samples is not None
                            else sample["duration_us"]
                        )
                        sample_cursor += 1
                        repeats_out.append(dur_us)
                        if sample["enqueue_us"] is not None:
                            enqueue_samples.append(sample["enqueue_us"])
                            all_enqueue.append(sample["enqueue_us"])
                        if sample["stream_saturated_qualified"] is not None:
                            qualified_samples.append(bool(sample["stream_saturated_qualified"]))
                if repeats_out:
                    all_repeats.extend(repeats_out)
                    trials_out.append(
                        {
                            "trial": trial_index,
                            "median_us": round(_median(repeats_out), _ROUND_US),
                            "min_us": round(min(repeats_out), _ROUND_US),
                            "max_us": round(max(repeats_out), _ROUND_US),
                            "repeats_us": [round(val, _ROUND_US) for val in repeats_out],
                            "enqueue_us": (
                                round(_median(enqueue_samples), _ROUND_US)
                                if enqueue_samples
                                else None
                            ),
                            "enqueue_us_samples": [
                                round(val, _ROUND_US) for val in enqueue_samples
                            ],
                            "stream_saturated_qualified": (
                                all(qualified_samples) if qualified_samples else None
                            ),
                        }
                    )
                if qualified_samples and not all(qualified_samples):
                    qualified = False
                if deadline_hit:
                    break
            if deadline_hit or host_timed or mode == HOST_FALLBACK or not all_repeats:
                mode_qualified = False
            elif mode == "stream_saturated":
                if not blocker_ready:
                    for trial in trials_out:
                        trial["stream_saturated_qualified"] = False
                    mode_qualified = False
                else:
                    mode_qualified = all(
                        trial.get("stream_saturated_qualified") is True
                        for trial in trials_out
                    ) and not mode_underrun
                    if mode_underrun:
                        sat_underrun_detected = True
            else:
                mode_qualified = not multi_op or captured
            mode_summary = self._mode_summary(
                trials_out,
                all_repeats,
                all_enqueue,
                mode_qualified,
                clock_operator=clock_operator,
                warmups=eff_warmups,
                trials_count=eff_trials,
                repeats_count=eff_repeats,
            )
            if mode == "stream_saturated":
                mode_summary["underrun_detected"] = bool(mode_underrun)
                mode_summary["blocker_retries"] = int(mode_retries)
                mode_summary["effective_hold_ms"] = round(desired_hold_ms, _ROUND_US)
            payload["modes"][mode] = mode_summary
            if multi_op and not captured and not mode_qualified:
                payload["modes"][mode]["boundary"] = _HOST_SUBMISSION_SPAN
            if not mode_qualified:
                qualified = False
        payload["deadline_exceeded"] = bool(deadline_hit)
        payload["stream_blocker_underrun"] = bool(sat_underrun_detected)
        sat = payload["modes"].get("stream_saturated")
        primary = (
            sat
            if (sat is not None and sat.get("qualified") is True)
            else (payload["modes"].get("eager") or payload["modes"][modes[0]])
        )
        minimum_ms = primary["minimum_us"] / _US_PER_MS
        median_ms = primary["median_us"] / _US_PER_MS
        payload["minimum_ms"] = round(minimum_ms, _ROUND_MS)
        payload["median_ms"] = round(median_ms, _ROUND_MS)
        payload["qualified"] = bool(qualified and not deadline_hit)
        if "boundary" in primary:
            payload["boundary"] = primary["boundary"]
        if isinstance(cold_ring, ColdRing) and cold_ring.allocated:
            payload["cold_ring"] = cold_ring.receipt()
            if callable(hot_enqueue) and (
                hot_control_allowed is None or bool(hot_control_allowed())
            ):
                payload["hot_control"] = self._hot_control(hot_enqueue, stream=stream)
                if multi_op and not captured:
                    payload["hot_control"].update(qualified=False, boundary=_HOST_SUBMISSION_SPAN)
        return payload

    @staticmethod
    def _mode_summary(
        trials: Sequence[Mapping[str, Any]],
        all_repeats: Sequence[float],
        all_enqueue: Sequence[float],
        mode_qualified: bool,
        *,
        clock_operator: str = CLOCK_OPERATOR_ELAPSED_SPAN,
        warmups: int = WARMUPS,
        trials_count: int = TRIALS,
        repeats_count: int = REPEATS,
    ) -> dict[str, Any]:
        if not all_repeats:
            return {
                "trials": list(trials),
                "trial_medians_us": [],
                "median_us": 0.0,
                "minimum_us": 0.0,
                "min_us": 0.0,
                "p25_us": 0.0,
                "p50_us": 0.0,
                "p75_us": 0.0,
                "p90_us": 0.0,
                "p95_us": 0.0,
                "p99_us": 0.0,
                "max_us": 0.0,
                "iqr_us": 0.0,
                "cv_pct": 0.0,
                "clock_operator": clock_operator,
                "stats_us": {
                    "min": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0,
                    "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "iqr": 0.0,
                    "cv_pct": 0.0, "enqueue_p50": None,
                    "warmups": int(warmups), "trials": int(trials_count),
                    "repeats": int(repeats_count), "repeat_count": 0,
                    "trial_medians": [],
                },
                "enqueue_us": None,
                "repeat_count": 0,
                "qualified": False,
            }
        p25 = round(_percentile(all_repeats, _P25), _ROUND_US)
        p50 = round(_percentile(all_repeats, 0.5), _ROUND_US)
        p75 = round(_percentile(all_repeats, _P75), _ROUND_US)
        p90 = round(_percentile(all_repeats, _P90), _ROUND_US)
        p95 = round(_percentile(all_repeats, _P95), _ROUND_US)
        p99 = round(_percentile(all_repeats, _P99), _ROUND_US)
        min_v = round(min(all_repeats), _ROUND_US)
        max_v = round(max(all_repeats), _ROUND_US)
        iqr_v = round(max(0.0, p75 - p25), _ROUND_US)
        cv_v = round(_cv_pct(all_repeats), _ROUND_US)
        enq_p50 = round(_median(all_enqueue), _ROUND_US) if all_enqueue else None
        trial_medians = [item["median_us"] for item in trials]
        return {
            "trials": trials,
            "trial_medians_us": trial_medians,
            "median_us": round(_median(trial_medians), _ROUND_US),
            "minimum_us": min_v,
            "min_us": min_v,
            "p25_us": p25,
            "p50_us": p50,
            "p75_us": p75,
            "p90_us": p90,
            "p95_us": p95,
            "p99_us": p99,
            "max_us": max_v,
            "iqr_us": iqr_v,
            "cv_pct": cv_v,
            "clock_operator": clock_operator,
            "stats_us": {
                "min": min_v,
                "p25": p25,
                "p50": p50,
                "p75": p75,
                "p90": p90,
                "p95": p95,
                "p99": p99,
                "max": max_v,
                "iqr": iqr_v,
                "cv_pct": cv_v,
                "enqueue_p50": enq_p50,
                "warmups": int(warmups),
                "trials": int(trials_count),
                "repeats": int(repeats_count),
                "repeat_count": len(all_repeats),
                "trial_medians": trial_medians,
            },
            "repeat_count": len(all_repeats),
            "enqueue_us": enq_p50,
            "enqueue_us_samples": [round(val, _ROUND_US) for val in all_enqueue],
            "stream_saturated_qualified": (
                all(
                    item["stream_saturated_qualified"]
                    for item in trials
                    if item["stream_saturated_qualified"] is not None
                )
                if any(
                    item["stream_saturated_qualified"] is not None for item in trials
                )
                else None
            ),
            "qualified": bool(mode_qualified),
        }

    def _hot_control(self, enqueue: Callable[[], Any], *, stream: Any) -> dict[str, Any]:
        """Paired fixed-offset ``hot=True`` pass over the same ring buffer."""
        repeats: list[float] = []
        enqueue_samples: list[float] = []
        for _ in range(self.repeats):
            sample = self.timer.measure(enqueue, stream=stream)
            repeats.append(sample["duration_us"])
            if sample["enqueue_us"] is not None:
                enqueue_samples.append(sample["enqueue_us"])
        return {
            "kind": "hot_control",
            "offset_bytes": HOT_CONTROL_OFFSET,
            "repeats_us": [round(val, _ROUND_US) for val in repeats],
            "median_us": round(_median(repeats), _ROUND_US),
            "enqueue_us": (
                round(_median(enqueue_samples), _ROUND_US) if enqueue_samples else None
            ),
            "mode": HOST_FALLBACK if not self.runtime.available else "eager",
        }


def admit_context(**kwargs: Any) -> dict[str, Any]:
    """Bind, admit the S0 envelope, lock clocks and size the cold ring."""
    return build_admitted_context(TorchTimingRuntime, MeasurementProtocol, **kwargs)


__all__ = [
    "AdaptiveBlockerArm", "BLOCKER_MAX_HOLD_MS", "BLOCKER_TARGET_MS", "CACHELINE_BYTES",
    "CLOCK_LOCK_BYTES", "CLOCK_OPERATOR_BUSY_UNION", "CLOCK_OPERATOR_ELAPSED_SPAN",
    "COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE", "CONTEXT_SCHEMA", "ColdRing",
    "DEFAULT_SLOT_BYTES", "EventTimer", "GEMM_LOCK_BYTES",
    "GEMM_LOCK_REPEATS", "GEMM_LOCK_SIZE", "HOST_FALLBACK", "L2_EVICT_MULTIPLE",
    "L2_RING_MULTIPLE", "MEASURED", "MeasurementProtocol", "REPEATS", "RING_SCHEMA",
    "SMALL_COLLECTIVE_BYTES", "SMALL_OP_US", "STREAM_SATURATION_MODES",
    "StreamBlocker", "TIMING_SCHEMA", "TRIALS", "TorchTimingRuntime",
    "UNAVAILABLE", "WARMUPS", "admit_context", "calibrate_blocker",
    "case_over_budget", "close_context", "cold_ring_plan", "compute_busy_union_us",
    "estimate_working_set_bytes", "lock_clock", "make_blocker_unit_op",
    "make_l2_flush_op", "measure_peak_allocated_bytes", "measurement_modes",
    "parse_allowed_phy_ids", "reset_peak_memory_stats",
]


_SUITE_WORKER_TIMEOUT_S = 600.0
_SUITE_SMI_TIMEOUT_S = 45.0


@dataclass(frozen=True, slots=True)
class _ProfiledSuiteCase:
    case: Mapping[str, Any]
    enqueue: Callable[[], Any]
    graph_outputs: Any
    graph: Any


def _suite_enqueue(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any],
) -> Callable[[], Any]:
    from .operators import build_operator_enqueue
    from .operators_attention_mla import (
        build_kv_rmsnorm_rope_cache,
        build_paged_dsa,
        build_transpose_batchmatmul,
    )
    from .operators_kv_cache import build_scatter_pa_cache
    from .operators_moe_comm import build_groupwise_w4a8_quant_matmul
    from .operators_norm_quant import build_dynamic_mx_quant, build_rmsnorm_matmul

    builder = {
        "sparse_flash_attention": build_paged_dsa,
        "lightning_indexer": build_paged_dsa,
        "kv_rmsnorm_rope_cache": build_kv_rmsnorm_rope_cache,
        "transpose_batchmatmul": build_transpose_batchmatmul,
        "scatter_pa_cache": build_scatter_pa_cache,
        "dynamic_mx_quant": build_dynamic_mx_quant,
        "rmsnorm_matmul": build_rmsnorm_matmul,
    }.get(case["op"])
    if builder is not None:
        return builder(torch, case, context)
    if case["op"] == "quant_matmul" and case["dtype"] == "w4a8":
        return build_groupwise_w4a8_quant_matmul(torch, case, context)
    return build_operator_enqueue(torch, case, context, hot=True)


def _prepare_suite_case(
    torch: Any, case: Mapping[str, Any], context: Mapping[str, Any], warmup_iters: int,
) -> _ProfiledSuiteCase:
    enqueue = _suite_enqueue(torch, case, context)
    for _ in range(warmup_iters):
        enqueue()
    torch.npu.synchronize()
    if case["capture_mode"] == "eager":
        return _ProfiledSuiteCase(case, enqueue, None, None)
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            outputs = enqueue()
        for _ in range(warmup_iters):
            graph.replay()
        torch.npu.synchronize()
    except BaseException:
        graph.reset()
        raise
    return _ProfiledSuiteCase(case, graph.replay, outputs, graph)


def _measure_suite_case(torch: Any, prepared: _ProfiledSuiteCase, iterations: int) -> dict[str, Any]:
    case = prepared.case
    burst = int(case["burst_len"]) if "burst_len" in case else 1
    calls = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(iterations)]
    submit_us = []
    start_ns = time.time_ns()
    with torch.autograd.profiler.record_function(str(case["case_id"])):
        for begin, end in calls:
            begin.record()
            started = time.perf_counter_ns()
            for _ in range(burst):
                prepared.enqueue()
            submit_us.append((time.perf_counter_ns() - started) / 1000.0 / burst)
            end.record()
            end.synchronize()
    end_ns = time.time_ns()
    samples = [float(begin.elapsed_time(end)) * 1000.0 for begin, end in calls]
    if any(not math.isfinite(value) or value <= 0 for value in samples):
        raise ProfilerUsageError(f"invalid NPU event durations for {case['case_id']}")
    return {
        "case_id": case["case_id"], "op": case["op"], "shape": case["shape"],
        "dtype": case["dtype"], "output_dtype": case["output_dtype"],
        "burst_len": burst, "samples_us": samples,
        "device_event_p50_us": _median(samples), "device_event_mean_us": statistics.fmean(samples),
        "device_event_p90_us": _percentile(samples, 0.9), "host_submit_us_per_op": _median(submit_us),
        "wall_start_ns": start_ns, "wall_end_ns": end_ns, "kernel_summary": {},
    }


def _assign_suite_kernel_rows(path: Path, timings: list[dict[str, Any]]) -> None:
    from bisect import bisect_right
    from decimal import Decimal, InvalidOperation

    starts = [row["wall_start_ns"] for row in timings]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for kernel in csv.DictReader(stream):
            try:
                start = int(Decimal(kernel["Start Time(us)"].strip()) * 1000)
                duration = float(kernel["Duration(us)"])
                name = kernel["Name"].strip()
            except (KeyError, ValueError, OverflowError, InvalidOperation) as exc:
                _dfx_trace.record_degraded("kernel_attribution_invalid_row", str(exc))
                continue
            index = bisect_right(starts, start) - 1
            if index < 0 or not name or not math.isfinite(duration) or duration <= 0:
                continue
            timing = timings[index]
            if start + round(duration * 1000) > timing["wall_end_ns"]:
                continue
            summary = timing["kernel_summary"].setdefault(name, {"count": 0, "total_duration_us": 0.0,
                                                                 "min_duration_us": duration})
            summary["count"] += 1
            summary["total_duration_us"] += duration
            summary["min_duration_us"] = min(summary["min_duration_us"], duration)
    for row in timings:
        row["kernel_attribution"] = "epoch_window" if row["kernel_summary"] else "unavailable"


def _summarize_p15(timings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def floor(ops: tuple[str, ...]) -> float | None:
        kernels = [
            entry["min_duration_us"] for row in timings if row["op"] in ops and row["burst_len"] == 1
            for entry in row["kernel_summary"].values()
        ]
        return min(kernels) if kernels else None

    return {
        "aic_first_issue_us": floor(("matmul",)),
        "aiv_floor_us": floor(("rms_norm", "vector_add")),
        "kernel_floor_source": "minimum_observed_kernel_duration_us",
        "host_submit_burst_us_per_op": [
            {"op": row["op"], "burst_len": row["burst_len"], "p50_us_per_op": row["host_submit_us_per_op"]}
            for row in timings if row["burst_len"] > 1
        ],
    }


def _run_profiled_bench_suite_in_process(
    suite: str, *, output_dir: Path, mode: str, aic_metrics: str, sku: str | None,
    warmup_iters: int, profiled_iters: int, max_cases: int | None,
    precheck: Mapping[str, Any] | None, devices: Sequence[int] = (),
) -> dict[str, Any]:
    from .operators_common import bootstrap_vllm_ascend_custom_op_env

    bootstrap_vllm_ascend_custom_op_env(allow_cpu_smoke=False)
    import torch
    import torch_npu

    from .env_fingerprint import infer_soc_arch, probe_cann_version, probe_driver_version

    torch.npu.set_device(0)
    torch.npu.synchronize()
    observed_sku = torch.npu.get_device_name(0)
    observed_arch = infer_soc_arch(observed_sku)
    if observed_arch != "A5":
        torch.npu.config.allow_internal_format = True
    driver = precheck["driver_version"] if precheck is not None else probe_driver_version()
    plan = build_bench_suite_plan(
        suite, sku=observed_sku if sku is None else sku, mode=mode, aic_metrics=aic_metrics,
        driver_version=driver, max_cases=max_cases,
    )
    if sku is not None and observed_arch != "unknown" and observed_arch != plan["soc_arch"]:
        raise ProfilerUsageError(f"declared SKU {sku!r} conflicts with observed device {observed_sku!r}")
    context = {"device": {"ordinal": 0}, "torch_npu": torch_npu, "soc_arch": plan["soc_arch"], "hot": True}
    prepared: list[_ProfiledSuiteCase] = []
    skipped = list(plan["skipped_cases"])
    timings: list[dict[str, Any]] = []
    receipt: dict[str, Any] = {
        "status": "failed", "plan": plan, "suite": suite, "mode": mode, "aic_metrics": aic_metrics,
        "hardware_guards_applied": plan["hardware_guards_applied"], "skipped_cases": skipped,
        "timed_cases": 0,
    }
    try:
        with torch.inference_mode(), tempfile.TemporaryDirectory(prefix=".suite-", dir=output_dir) as scratch:
            for case in plan["cases"]:
                try:
                    prepared.append(_prepare_suite_case(torch, case, context, warmup_iters))
                except TimeoutError:
                    raise
                except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError, ProfilerUsageError) as exc:
                    skipped.append({"case_id": case["case_id"], "op": case["op"], "shape": case["shape"],
                                    "error": f"{type(exc).__name__}: {exc}"})
            if not prepared:
                receipt["error"] = "no runnable NPU cases"
                return receipt
            with make_text_profiler(
                torch_npu, Path(scratch), aic_metrics=aic_metrics, data_simplification=False,
            ):
                for active in prepared:
                    timings.append(_measure_suite_case(torch, active, profiled_iters))
            artifact = collect_text_profile(text_profile_output(Path(scratch)), output_dir)
            artifact["physical_device_ids"] = list(devices)
            kernel_csv_path = output_dir / artifact["relative_path"]
            _assign_suite_kernel_rows(kernel_csv_path, timings)
            p15 = _summarize_p15(timings) if suite == "p15_launch_floor" else None
            atomic_write_text(
                output_dir / "case_timings.jsonl",
                "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in timings),
            )
            suite_status = "partial" if any("case_id" in row for row in skipped) else "ok"
            meta = {
                "schema_version": "mindie-profiled-bench-suite/1", "suite": suite, "model": suite,
                "status": suite_status,
                "sku": plan["sku"], "observed_sku": observed_sku, "driver_version": driver,
                "cann_version": probe_cann_version()["cann_version"], "execution_mode": mode,
                "aic_metrics": aic_metrics, "kernel_details_sha256": artifact["sha256"],
                "kernel_details_path": artifact["relative_path"], "devices": list(devices),
                "kernel_csvs": [artifact], "hardware_guards_applied": plan["hardware_guards_applied"],
                "precheck_log": "npu_smi_precheck.txt" if precheck is not None else None,
                "skipped_cases": skipped, "timed_cases": len(timings), "p15_summary": p15,
            }
            observed = trace_aicore_frequency_mhz(kernel_csv_path.with_name("trace_view.json"))
            if observed is not None:
                meta["observed_aicore_freq_mhz"] = observed
            if aic_metrics == "PipeUtilization" and not artifact["pipe_utilization_present"]:
                receipt["error"] = "kernel export has no PipeUtilization values"
                return receipt
            atomic_write_text(output_dir / "capture_meta.json", json.dumps(meta, indent=2, sort_keys=True) + "\n")
            receipt.update(status=suite_status,
                           timed_cases=len(timings), p15_summary=p15, kernel_csvs=[artifact],
                           capture_meta_path=str(output_dir / "capture_meta.json"))
            return receipt
    finally:
        try:
            torch.npu.synchronize()
            for item in prepared:
                if item.graph is not None:
                    item.graph.reset()
        finally:
            prepared.clear()
            torch.npu.empty_cache()
            atomic_write_text(output_dir / "suite_receipt.json", json.dumps(receipt, indent=2, sort_keys=True) + "\n")


def _suite_worker_cli() -> int:
    options = json.loads(sys.argv[1])
    options["output_dir"] = Path(options["output_dir"])
    receipt = _run_profiled_bench_suite_in_process(**options)
    return 1 if receipt["status"] == "failed" else 0


def run_profiled_bench_suite(
    suite: str, *, output_dir: str | Path, mode: str = "eager", aic_metrics: str = "PipeUtilization",
    sku: str | None = None, devices: str | Sequence[int] | None = None,
    require_idle_dies: bool = False, emit_release_receipt: bool = False, warmup_iters: int = 3,
    profiled_iters: int = 8, max_cases: int | None = None, dry_run: bool = False,
    isolate_subprocess: bool = True,
) -> dict[str, Any]:
    if type(warmup_iters) is not int or type(profiled_iters) is not int or warmup_iters < 0 or profiled_iters < 1:
        raise ProfilerUsageError("warmup_iters must be non-negative and profiled_iters must be positive")
    suites = parse_bench_suites(suite)
    if mode not in ("eager", "aclgraph") or not aic_metrics.strip():
        raise ProfilerUsageError(f"invalid benchmark suite, mode or metrics: {suite}, {mode}, {aic_metrics}")
    if max_cases is not None and (type(max_cases) is not int or max_cases < 1):
        raise ProfilerUsageError("max_cases must be a positive integer")
    if len(suites) > 1:
        if dry_run:
            plans = [
                build_bench_suite_plan(
                    name, sku=DAV_2201 if sku is None else sku, mode=mode,
                    aic_metrics=aic_metrics, max_cases=max_cases,
                )
                for name in suites
            ]
            return {
                "status": "dry_run",
                "suites": list(suites),
                "mode": mode,
                "aic_metrics": aic_metrics,
                "sku_source": "declared" if sku is not None else "default_placeholder",
                "plans": plans,
            }
        root_out = Path(output_dir).absolute()
        root_out.mkdir(parents=True, exist_ok=True)
        suite_results: list[dict[str, Any]] = []
        for name in suites:
            suite_results.append(run_profiled_bench_suite(
                name, output_dir=root_out / name, mode=mode, aic_metrics=aic_metrics,
                sku=sku, devices=devices, require_idle_dies=require_idle_dies,
                emit_release_receipt=emit_release_receipt, warmup_iters=warmup_iters,
                profiled_iters=profiled_iters, max_cases=max_cases, dry_run=False,
                isolate_subprocess=isolate_subprocess,
            ))
        statuses = [str(item.get("status") or "failed") for item in suite_results]
        if any(state not in {"ok", "partial"} for state in statuses):
            agg_status = "failed"
        elif any(state == "partial" for state in statuses):
            agg_status = "partial"
        else:
            agg_status = "ok"
        summary: dict[str, Any] = {
            "status": agg_status,
            "suites": list(suites),
            "mode": mode,
            "aic_metrics": aic_metrics,
            "output_dir": str(root_out),
            "results": suite_results,
        }
        atomic_write_text(
            root_out / "multi_suite_receipt.json",
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
        )
        return summary
    suite = suites[0]
    if dry_run:
        plan = build_bench_suite_plan(
            suite, sku=DAV_2201 if sku is None else sku, mode=mode, aic_metrics=aic_metrics, max_cases=max_cases,
        )
        return {"status": "dry_run", "plan": plan, "hardware_guards_applied": plan["hardware_guards_applied"],
                "aic_metrics": aic_metrics, "mode": mode, "suite": suite,
                "sku_source": "declared" if sku is not None else "default_placeholder"}
    out_dir = Path(output_dir).absolute()
    mask = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") if devices is None else devices
    dies = () if mask is None else lease_receipt.parse_phy_id_list(
        mask if isinstance(mask, str) else tuple(mask), field_name="devices",
    )
    if (require_idle_dies or emit_release_receipt) and not dies:
        raise ProfilerUsageError("idle admission and release receipts require physical device IDs")
    out_dir.mkdir(parents=True, exist_ok=True)
    if any((out_dir / name).exists() for name in ("suite_receipt.json", "kernel_details.csv", "ASCEND_PROFILER_OUTPUT")):
        raise ProfilerUsageError(f"benchmark output already contains a capture: {out_dir}")
    precheck = None
    if require_idle_dies:
        precheck = lease_receipt.verify_idle_dies(
            dies, Deadline.from_timeout(_SUITE_SMI_TIMEOUT_S),
            precheck_output=out_dir / "npu_smi_precheck.txt",
            receipt_output=out_dir / "npu_smi_precheck_receipt.json",
        ).to_dict()
    options = {
        "suite": suite, "output_dir": str(out_dir), "mode": mode, "aic_metrics": aic_metrics, "sku": sku,
        "warmup_iters": warmup_iters, "profiled_iters": profiled_iters, "max_cases": max_cases, "precheck": precheck,
        "devices": list(dies),
    }
    from .operators_common import discover_custom_op_env_overrides

    env = discover_custom_op_env_overrides()
    if dies:
        env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(map(str, dies))
    receipt: dict[str, Any] | None = None
    try:
        if isolate_subprocess and os.environ.get("MINDIE_BENCH_SUITE_IN_WORKER") != "1":
            script = "from mindie_agent.profiler.bench.timing import _suite_worker_cli; raise SystemExit(_suite_worker_cli())"
            result = run_owned(ProcessSpec(
                argv=(sys.executable, "-c", script, json.dumps(options)),
                env_overrides=tuple({**env, "MINDIE_BENCH_SUITE_IN_WORKER": "1"}.items()),
                deadline=Deadline.from_timeout(_SUITE_WORKER_TIMEOUT_S),
            ))
            atomic_write_text(out_dir / "suite_worker.log",
                              result.stdout.decode("utf-8", errors="replace")
                              + result.stderr.decode("utf-8", errors="replace"))
            path = out_dir / "suite_receipt.json"
            receipt = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {
                "suite": suite, "mode": mode, "aic_metrics": aic_metrics,
            }
            if result.exit_code != 0 or result.timed_out or not path.is_file():
                receipt.update(status="failed", exit_code=result.exit_code, timed_out=result.timed_out,
                               worker_log="suite_worker.log")
                atomic_write_text(path, json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        else:
            with lease_receipt.scoped_lease_env({"env": env}):
                receipt = _run_profiled_bench_suite_in_process(
                    suite, output_dir=out_dir, mode=mode, aic_metrics=aic_metrics, sku=sku,
                    warmup_iters=warmup_iters, profiled_iters=profiled_iters, max_cases=max_cases, precheck=precheck,
                    devices=dies,
                )
        return receipt
    finally:
        try:
            if emit_release_receipt:
                released = lease_receipt.emit_release_receipt(
                    dies, Deadline.from_timeout(_SUITE_SMI_TIMEOUT_S),
                    output_path=out_dir / "npu_smi_release_receipt.json", raw_output_path=out_dir / "npu_smi_after.txt",
                )
                if receipt is not None:
                    receipt["release_receipt"] = released.to_dict()
                    atomic_write_text(out_dir / "suite_receipt.json", json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        except TimeoutError:
            raise
        except (ProfilerUsageError, OSError) as exc:
            if receipt is not None:
                receipt.update(status="failed", release_error=str(exc))
                atomic_write_text(out_dir / "suite_receipt.json", json.dumps(receipt, indent=2, sort_keys=True) + "\n")
            raise
        finally:
            write_bundle_sha256sums(out_dir)


__all__ += ["run_profiled_bench_suite"]
