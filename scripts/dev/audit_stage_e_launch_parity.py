# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Audit ordered Stage E device launches against profiler CSV occurrences.

The JSON manifest has a ``cases`` array. Each case supplies ``case_id``,
``family``, ``model``, ``hardware``, ``options`` for ``from_launch`` and ``step``
for ``StepWorkloadRequest``. ``stack_pin`` selects a canonical Stage E stack and CANN
release. Positive cases supply ``captures`` mapping decimal physical
rank IDs to CSV paths relative to the manifest. A CSV must contain exactly
the profiler rows for the model step and rank under audit. Negative golden
probes supply ``expected_error`` with the literal diagnostic to require.

For milestone audits the manifest must also declare its ``required_families``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mindie_agent.contracts.abi_registry import all_registry_templates, resolve_captured_signature
from mindie_agent.contracts.abi_signatures import AbiSignatureRegistry
from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_ACTIVE_SKUS,
    STAGE_E_OFFICIAL_TRACK_PINS,
    StackReleasePin,
)
from mindie_agent.sim.agent import predict
from mindie_agent.sim.hub.abi_resolver import SuperKernelAbiBinding
from mindie_agent.sim.ir.bindings import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalKernelPlan,
    PhysicalTensorLayout,
    kernel_work_totals,
)
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec import (
    DecodeRequest,
    DenoiseRequest,
    PrefillRequest,
    SimDiagnosticError,
    StepWorkloadRequest,
    VerifyRequest,
    from_launch,
)

_TIER_ONE_FAMILY_COUNT = 7
_NEGATIVE_GOLDEN_COUNT = 33


class Launch(NamedTuple):
    symbol: str
    stream: str | None = None
    input_shapes: tuple[str, ...] | None = None
    input_dtypes: tuple[str, ...] | None = None
    output_shapes: tuple[str, ...] | None = None
    output_dtypes: tuple[str, ...] | None = None
    duration_us: float | None = None
    parent: int | None = None
    abi: str | None = None
    capture_mode: str | None = None
    input_layouts: tuple[str, ...] | None = None
    output_layouts: tuple[str, ...] | None = None
    signal_events: tuple[str, ...] = ()
    wait_events: tuple[str, ...] = ()
    core_type: str | None = None
    block_num: int | None = None
    mix_block_num: int | None = None
    concurrent_other_stream: bool | None = None
    overlap_ord_span: tuple[int, int] | None = None
    model_id: str | None = None


class Divergence(TypedDict):
    idx: int
    sil_op: str | None
    sim_op: str | None
    sil_shapes: tuple[tuple[str, ...] | None, tuple[str, ...] | None] | None
    sim_shapes: tuple[tuple[str, ...] | None, tuple[str, ...] | None] | None
    differing_fields: list[str]
    silicon: dict[str, object] | None
    simulator: dict[str, object] | None


class LaunchComparison(TypedDict):
    predicted_launches: int
    observed_launches: int
    matched_launches: int
    lcs_length: int
    lcs_over_silicon: float | None
    lcs_over_simulator: float | None
    lcs_ratio: float
    missing: dict[str, int]
    unexpected: dict[str, int]
    missing_duration_us: float
    phantom_duration_us: float
    missing_launches_without_duration: int
    phantom_launches_without_duration: int
    observed_work_us: float | None
    absolute_work_error_us: float | None
    operator_l1_pct: float | None
    unshared_signature_fields: dict[str, int]
    stream_pairs_compared: int
    stream_topology_matches: bool | None
    first_divergence: Divergence | None
    passed: bool
    exact_ordered_match: bool


_SIGNATURE_FIELDS = ("input_shapes", "input_dtypes", "output_shapes", "output_dtypes")
_TILELANG_MQSMLA_SYMBOL = re.compile(r"_Z[1-9]\d*kernel_MqsmlaKernel___call__[A-Za-z0-9_]*")
_DTYPE_ALIASES = {
    "float": "fp32", "float32": "fp32", "half": "fp16", "float16": "fp16",
    "double": "fp64", "float64": "fp64", "bfloat16": "bf16",
    "float8_e4m3fn": "fp8_e4m3", "float8_e8m0": "fp8_e8m0",
    "float8_e5m2": "fp8_e5m2", "float4_e2m1": "fp4_e2m1",
}
_EMPTY_PORT_TOKENS = frozenset({"", "undefined", "dt_undefined", "null", "none", "n/a"})
_RAW_LAYOUT_NULLS = frozenset({"", "NULL", "NONE", "UNDEFINED", "N/A"})
_CAPTURE_MODE_NULLS = frozenset({"", "n/a", "null", "undefined"})
_CANN_NZ_FORMATS = frozenset({"FRACTAL_NZ", "NZ", "FRACTAL_ZN", "PA_NZ", "PA_NZ_SCALE"})
_CANN_ND_FORMATS = frozenset({
    "ND", "NCHW", "NHWC", "NCL", "NCDHW", "NDHWC", "NDCWH", "NCDWH", "BSH", "SBH", "BHSD",
    "CONTIGUOUS", "DENSE", "FLAT", "TN", "ROW_MAJOR", "ROWMAJOR", "COL_MAJOR", "COLUMN_MAJOR",
    "COLUMNMAJOR", "PA_ND", "K_ONLY", "EXPERT_GROUPED", "BSND", "BNSD", "TND", "PA_BSND",
    "PA_BBND", "PACKED_LATENT", "INT4PACK", "TURBOQUANT_V4", "TURBOQUANT_SFA", "C8_MXFP",
    "MXFP8", "MXFP4", "N2TGD", "PACKED_ROW",
})
_CORE_TYPE_ALIASES: dict[str, str] = {
    "AI_CORE": "AIC",
    "AIC": "AIC",
    "AICORE": "AIC",
    "AI_VECTOR_CORE": "AIV",
    "AIV": "AIV",
    "AIV_KERNEL": "AIV",
    "AIVKERNEL": "AIV",
    "MIX": "MIX",
    "MIX_AIC": "MIX",
    "MIX_AIV": "MIX",
    "AI_CPU": "AICPU",
    "AICPU": "AICPU",
    "COMMUNICATION": "HCCL",
    "HCCL": "HCCL",
    "SDMA": "HCCL",
    "HCCS": "HCCL",
    "COMM": "HCCL",
    "LAUNCH": "LAUNCH",
}
_ACLGRAPH_CAPTURE_MODES = frozenset({
    "aclgraph", "aclgraph_full", "aclgraph_piecewise",
    "full", "piecewise", "full_and_piecewise", "decode_only_graph_capture",
})
_EAGER_CAPTURE_MODES = frozenset({"eager", "none"})
_EAGER_MODEL_IDS = frozenset({"4294967295", "-1"})
_CANN_LEADING_WORKSPACE_OPS = frozenset({
    "MoeDistributeDispatchV3",
    "MoeDistributeCombineV3",
    "MegaMoe",
    "MegaMoeArch35",
})
_INTEGER_DTYPES = frozenset({"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"})
_ABI_LEADING_NON_ACT_ROLES = frozenset({
    "workspace", "kv_cache", "index", "position", "group_list", "weight", "scale",
})
_DTYPE_HYGIENE_OPS = frozenset({"Cast"})
_LAYOUT_HYGIENE_OPS = frozenset({
    "ViewCopy", "TransData", "TensorMove", "Transpose", "TransposeD",
    "AsStrided", "Contiguous", "Permute",
})
_SHAPE_HYGIENE_OPS = frozenset({
    "Slice", "SliceV2", "StridedSlice", "StridedSliceV2",
    "Split", "SplitD", "SplitV", "SplitVD",
    "Concat", "ConcatD", "ConcatV2", "ConcatV2D",
    "Reshape", "Expand", "ExpandD", "BroadcastTo", "BroadcastToD",
    "Tile", "TileD", "Pad", "PadD", "PadV3",
    "MemSet", "Fill", "FillD", "FillV2", "FillV2D", "ZerosLike", "OnesLike",
})
_GRAPH_HYGIENE_OPS = _DTYPE_HYGIENE_OPS | _LAYOUT_HYGIENE_OPS | _SHAPE_HYGIENE_OPS
_LAYOUT_PROXY_OPS = _LAYOUT_HYGIENE_OPS | frozenset({
    "Slice", "SliceV2", "StridedSlice", "StridedSliceV2",
})
_HCCL_AICPU_PREFIXES = (
    "allgather", "allreduce", "reduce_scatter", "reducescatter", "alltoall",
    "broadcast", "send", "recv", "receive", "hccl", "hcom_",
)
_MIN_INTER_REGION_PRIMARY_OPS = 6
_TOP_DIAGNOSTIC_LIMIT = 10


def _dtype(value: str) -> str:
    name = value.strip().lower().removeprefix("dt_")
    alias = _DTYPE_ALIASES.get(name)
    return name if alias is None else alias


def _raw_layout_token(value: str) -> str:
    token = value.strip().upper().removeprefix("FORMAT_")
    return "" if token in _RAW_LAYOUT_NULLS else token


def _cann_layout_family(value: str) -> str:
    token = _raw_layout_token(value)
    if not token:
        return ""
    if token in _CANN_NZ_FORMATS or token.startswith("FRACTAL_NZ_C0_"):
        return "FRACTAL_NZ"
    if token in _CANN_ND_FORMATS:
        return "ND"
    return token


def _optional_int(value: int | str | None) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    token = value.strip()
    if not token or token.upper() in _RAW_LAYOUT_NULLS:
        return None
    if token.isascii() and token.isdecimal():
        return int(token)
    return None


def _optional_ord_span(value: Sequence[int] | None) -> tuple[int, int] | None:
    if value is None or isinstance(value, (str, bytes)) or len(value) != 2:
        return None
    lo, hi = value[0], value[1]
    if isinstance(lo, bool) or isinstance(hi, bool) or not isinstance(lo, int) or not isinstance(hi, int):
        return None
    return (lo, hi) if lo <= hi else (hi, lo)


def _raw_core_type_token(value: str | None) -> str | None:
    if value is None:
        return None
    token = value.strip().upper()
    return None if token in _RAW_LAYOUT_NULLS else token


def _normalize_core_type(value: str | None, *, mix_block_num: int | None = None) -> str | None:
    token = _raw_core_type_token(value)
    if token is None:
        return None
    if mix_block_num == 0:
        if token == "MIX_AIV":
            return "AIV"
        if token == "MIX_AIC":
            return "AIC"
    alias = _CORE_TYPE_ALIASES.get(token)
    return token if alias is None else alias


def _format_core_type_diag(raw: str | None, canonical: str, mix_block_num: int | None = None) -> str:
    raw_tok = _raw_core_type_token(raw)
    if raw_tok is None or raw_tok == canonical:
        return canonical
    if mix_block_num is not None and raw_tok in {"MIX_AIC", "MIX_AIV"}:
        return f"{canonical}({raw_tok},mix={mix_block_num})"
    return f"{canonical}({raw_tok})"


def _normalize_capture_mode(value: str | None) -> str | None:
    if value is None:
        return None
    token = value.strip().lower()
    if token in _EAGER_CAPTURE_MODES:
        return "eager"
    if token in _CAPTURE_MODE_NULLS:
        return None
    if token in _ACLGRAPH_CAPTURE_MODES:
        return "aclgraph"
    return token


def _raw_model_id_token(value: str | None) -> str | None:
    if value is None:
        return None
    token = value.strip()
    if not token or token.upper() in _RAW_LAYOUT_NULLS:
        return None
    return token


def _valid_graph_model_id(token: str | None) -> str | None:
    """Return canonical numeric ACLGraph Model ID, or None for sentinels/empty."""
    raw = _raw_model_id_token(token)
    if raw is None or raw in _EAGER_MODEL_IDS:
        return None
    return raw if raw.isascii() and raw.isdecimal() else None


def _obs_capture_mode(model_id: str | None, *, explicit: str | None = None) -> str | None:
    """Single-row fallback capture_mode from Model ID; compare_launches_v2 uses sequence bracketing."""
    if explicit is not None:
        return _normalize_capture_mode(explicit)
    token = _raw_model_id_token(model_id)
    if token is None:
        return None
    if token in _EAGER_MODEL_IDS:
        return "eager"
    if token.isascii() and token.isdecimal():
        return "aclgraph"
    return None


def _resolve_observed_capture_modes(launches: tuple[Launch, ...]) -> tuple[str | None, ...]:
    """Resolve observed capture_mode across the full ordered step trace before pair matching.

    CANN ``msprof`` writes sentinel ``Model ID`` (``4294967295`` / ``-1``) on non-GE
    Triton, TileLang, SuperKernel, and HCCL-AICPU launcher kernels even when captured
    inside an unbroken ACLGraph. A sentinel bracketed by the same valid numeric Model ID
    on both sides (ignoring empty/``N/A`` rows) belongs to that ACLGraph; sentinels at
    PIECEWISE breaks (``prev != next``), pre/post-graph edges, or pure eager steps
    resolve to ``"eager"``.
    """
    n = len(launches)
    raw_mids = [_raw_model_id_token(row.model_id) for row in launches]
    valid_mids = [_valid_graph_model_id(tok) for tok in raw_mids]
    prev_valid: list[str | None] = [None] * n
    last_valid: str | None = None
    for idx, mid in enumerate(valid_mids):
        prev_valid[idx] = last_valid
        if mid is not None:
            last_valid = mid
    next_valid: list[str | None] = [None] * n
    upcoming_valid: str | None = None
    for idx in range(n - 1, -1, -1):
        next_valid[idx] = upcoming_valid
        if valid_mids[idx] is not None:
            upcoming_valid = valid_mids[idx]
    resolved: list[str | None] = []
    for idx, row in enumerate(launches):
        raw_mid = raw_mids[idx]
        if valid_mids[idx] is not None:
            resolved.append("aclgraph")
        elif raw_mid in _EAGER_MODEL_IDS:
            p_mid, n_mid = prev_valid[idx], next_valid[idx]
            if p_mid is not None and n_mid is not None and p_mid == n_mid:
                resolved.append("aclgraph")
            else:
                resolved.append("eager")
        elif raw_mid is not None:
            resolved.append(None)
        else:
            resolved.append(_normalize_capture_mode(row.capture_mode))
    return tuple(resolved)


@lru_cache(maxsize=1)
def _abi_registry() -> AbiSignatureRegistry:
    return AbiSignatureRegistry(all_registry_templates())


@lru_cache(maxsize=1024)
def _abi_primary_input_spec(symbol: str) -> tuple[int, int] | None:
    """Return ``(act_idx, required_input_count)`` when ABI has required non-activation leading slots."""
    template = resolve_captured_signature(_abi_registry(), op_type=symbol, name=symbol)
    if template is None or not template.inputs:
        return None
    act_idx = next(
        (idx for idx, slot in enumerate(template.inputs) if slot.role == "activation" and not slot.optional),
        None,
    )
    if act_idx is None or act_idx == 0:
        return None
    leading = template.inputs[:act_idx]
    if any(
        slot.optional or slot.role == "activation" or slot.role not in _ABI_LEADING_NON_ACT_ROLES
        for slot in leading
    ):
        return None
    required_count = sum(1 for slot in template.inputs if not slot.optional)
    return act_idx, max(required_count, act_idx + 1)


def _primary_input_index(
    symbol: str,
    shapes: tuple[str, ...] | None,
    dtypes: tuple[str, ...] | None,
) -> int:
    """Resolve canonical primary payload input port index from CANN ABI semantics (zero cross-side peeking)."""
    n_ports = len(shapes) if shapes is not None else (len(dtypes) if dtypes is not None else 0)
    if n_ports < 2:
        return 0
    bare = symbol.removeprefix("aclnn")
    if bare in _CANN_LEADING_WORKSPACE_OPS and dtypes is not None and len(dtypes) >= 2:
        first_sh_1d = shapes is None or (len(shapes) >= 2 and "," not in shapes[0])
        if first_sh_1d and dtypes[0] in _INTEGER_DTYPES:
            return 1
    spec = _abi_primary_input_spec(symbol)
    if spec is not None:
        act_idx, required_count = spec
        if n_ports >= required_count and act_idx < n_ports:
            return act_idx
    return 0


def _layout_signature(value: str | None) -> tuple[str, ...] | None:
    if value is None or value.strip() in {"", "N/A", '""'}:
        return None
    fields = value.strip().removeprefix('"').removesuffix('"').split(";")
    tokens = tuple(_raw_layout_token(field) for field in fields)
    return tokens if any(tokens) else None


def _signature(value: str | None, *, dtype: bool = False) -> tuple[str, ...] | None:
    if value is None or value.strip() in {"", "N/A", '""'}:
        return None
    fields = value.strip().removeprefix('"').removesuffix('"').split(";")
    return tuple(_dtype(field) if dtype else "".join(field.split()) for field in fields)


def canonicalize_symbol(symbol: str) -> str:
    """Canonicalize Itanium-mangled TileLang MqsmlaKernel device symbols."""
    if _TILELANG_MQSMLA_SYMBOL.fullmatch(symbol.strip()):
        return "MqsmlaKernel"
    return symbol


def _normalize_launch(row: Launch | str) -> Launch:
    if isinstance(row, str):
        return Launch(canonicalize_symbol(row))
    symbol = canonicalize_symbol(row.symbol)
    return row if symbol == row.symbol else row._replace(symbol=symbol)


def observed_launch(
    symbol: str, stream: str | None, in_shapes: str | None, in_dtypes: str | None,
    out_shapes: str | None, out_dtypes: str | None, duration_us: float | None,
    *,
    in_formats: str | None = None,
    out_formats: str | None = None,
    core_type: str | None = None,
    model_id: str | None = None,
    op_state: str | None = None,
    capture_mode: str | None = None,
    block_num: int | str | None = None,
    mix_block_num: int | str | None = None,
    concurrent_other_stream: bool | None = None,
    overlap_ord_span: Sequence[int] | None = None,
) -> Launch:
    if not symbol.strip():
        raise ValueError("missing device Type")
    _ = op_state  # Accepted for schema parity; capture_mode is determined strictly by Model ID.
    return Launch(
        canonicalize_symbol(symbol), stream if stream not in {"", "N/A"} else None,
        _signature(in_shapes), _signature(in_dtypes, dtype=True),
        _signature(out_shapes), _signature(out_dtypes, dtype=True), duration_us,
        capture_mode=_obs_capture_mode(model_id, explicit=capture_mode),
        input_layouts=_layout_signature(in_formats),
        output_layouts=_layout_signature(out_formats),
        core_type=_raw_core_type_token(core_type),
        block_num=_optional_int(block_num),
        mix_block_num=_optional_int(mix_block_num),
        concurrent_other_stream=concurrent_other_stream if isinstance(concurrent_other_stream, bool) else None,
        overlap_ord_span=_optional_ord_span(overlap_ord_span),
        model_id=None if capture_mode is not None else _raw_model_id_token(model_id),
    )


def read_device_types(path: Path) -> tuple[Launch, ...]:
    """Read one rank's capture in CSV row order, including graph and helper launches."""
    observed: list[Launch] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if not rows.fieldnames or rows.fieldnames.count("Type") != 1:
            raise ValueError(f"{path}: expected exactly one CSV Type column")
        for row in rows:
            duration = row.get("Duration(us)")
            try:
                observed.append(observed_launch(
                    row["Type"], row.get("Stream ID"), row.get("Input Shapes"), row.get("Input Data Types"),
                    row.get("Output Shapes"), row.get("Output Data Types"),
                    float(duration) if duration not in {None, "", "N/A"} else None,
                    in_formats=row.get("Input Formats"),
                    out_formats=row.get("Output Formats"),
                    core_type=row.get("Accelerator Core"),
                    model_id=row.get("Model ID"),
                    op_state=row.get("OP State"),
                    block_num=row.get("Block Num"),
                    mix_block_num=row.get("Mix Block Num"),
                ))
            except (ValueError, AttributeError) as exc:
                raise ValueError(f"{path}:{rows.line_num}: {exc}") from exc
    if not observed:
        raise ValueError(f"{path}: empty capture")
    return tuple(observed)


def _ports(
    contracts: tuple[TensorPortContract, ...], layouts: tuple[PhysicalTensorLayout, ...],
) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None, tuple[str, ...] | None]:
    ports = contracts or layouts
    if not ports:
        return None, None, None
    return (
        tuple(",".join(map(str, port.physical_shape)) for port in ports),
        tuple(_dtype(port.dtype) for port in ports),
        tuple(_raw_layout_token(port.storage_format) for port in ports),
    )


def _derive_kernel_core_type(kernel: PhysicalKernelOp, symbol: str, receipt_core_type: str | None) -> str | None:
    """Derive canonical simulated executor core class from receipt/program (zero dummy fallback)."""
    abi = kernel.abi_binding
    sym_lower = symbol.strip().lower()
    is_aicpu_helper = sym_lower.endswith("aicpukernel") or kernel.family == "aicpu_comm"
    if receipt_core_type is not None:
        if (
            abi.launch_path == "hccl"
            and receipt_core_type != "AICPU"
            and not is_aicpu_helper
            and sym_lower.startswith(("hcom_", "hccl"))
        ):
            return "HCCL"
        return receipt_core_type
    if isinstance(abi, SuperKernelAbiBinding):
        return _normalize_core_type(abi.core_type)
    if is_aicpu_helper or abi.launch_path == "aicpu":
        return "AICPU"
    if abi.launch_path == "hccl" or kernel.spec.kind == "collective":
        return "HCCL"
    aic_flops, aiv_ops = kernel_work_totals(kernel)
    has_aic = aic_flops > 0
    has_aiv = aiv_ops > 0
    if has_aic and has_aiv:
        return "MIX"
    if has_aic:
        return "AIC"
    if has_aiv or kernel.spec.kind in {"vector_norm", "cache_commit", "moe_routing"}:
        return "AIV"
    return None


def _expand(
    kernel: PhysicalKernelOp,
    ordinal: int,
    duration_us: float,
    *,
    core_type: str | None = None,
    capture_mode: str | None = None,
) -> tuple[Launch, ...]:
    abi: ResolvedAbiCapability = kernel.abi_binding
    symbols = abi.device_kernel_expansion
    if len(symbols) == 1:
        if abi.declared_launch_ports.present and kernel.input_ports and kernel.output_ports:
            in_p, out_p = abi.project_launch_ports(kernel.input_ports, kernel.output_ports)
            in_shapes, in_dtypes, in_layouts = tuple(",".join(map(str, p.physical_shape)) for p in in_p), tuple(_dtype(p.dtype) for p in in_p), tuple(_raw_layout_token(p.storage_format) for p in in_p)
            out_shapes, out_dtypes, out_layouts = tuple(",".join(map(str, p.physical_shape)) for p in out_p), tuple(_dtype(p.dtype) for p in out_p), tuple(_raw_layout_token(p.storage_format) for p in out_p)
        else:
            in_shapes, in_dtypes, in_layouts = _ports(kernel.input_ports, kernel.inputs)
            out_shapes, out_dtypes, out_layouts = _ports(kernel.output_ports, kernel.outputs)
    else:
        in_shapes = in_dtypes = in_layouts = out_shapes = out_dtypes = out_layouts = None
    overlap = kernel.stream_overlap.value if kernel.stream_overlap.present else None
    wait_events = tuple(item.event_id for item in overlap.wait_events) if overlap is not None else ()
    signal_events = tuple(item.event_id for item in overlap.signal_events) if overlap is not None else ()
    eff_capture = capture_mode if capture_mode is not None else kernel.capture_mode
    last_idx = len(symbols) - 1
    return tuple(
        Launch(
            symbol, str(kernel.stream_id), in_shapes, in_dtypes, out_shapes, out_dtypes,
            duration_us, ordinal, abi.aclnn_symbol, eff_capture,
            in_layouts, out_layouts,
            signal_events if idx == last_idx else (),
            wait_events if idx == 0 else (),
            core_type=_derive_kernel_core_type(kernel, symbol, core_type),
        )
        for idx, symbol in enumerate(symbols)
    )


def plan_launches(plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt, rank: int) -> tuple[Launch, ...]:
    """Expand ABI symbols in evaluated receipt order using the sealed rank's physical ops."""
    for plan_rank, kernels in plan.kernels_by_rank:
        if plan_rank == rank:
            physical = {kernel.occurrence_key: kernel for kernel in kernels}
            launches: list[Launch] = []
            for ordinal, row in enumerate(receipt.kernels):
                kernel = physical.get(row.occurrence_key)
                if kernel is None:
                    continue
                eff_capture = (
                    row.capture_lineage.value.capture.effective_capture_mode
                    if row.capture_lineage.present
                    else kernel.capture_mode
                )
                launches.extend(_expand(
                    kernel, ordinal, row.duration_us,
                    core_type=row.core_type, capture_mode=eff_capture,
                ))
            return tuple(launches)
    raise ModelingError(f"device_kernel_launch_rank_missing:{rank}")


def _same(sim: Launch, sil: Launch) -> bool:
    return sim.symbol == sil.symbol and all(
        left is None or right is None or left == right
        for left, right in zip(sim[2:6], sil[2:6], strict=True)
    )


def _lcs(sim: tuple[Launch, ...], sil: tuple[Launch, ...], prefix: int) -> list[tuple[int, int]]:
    """Reconstruct one LCS with a sparse patience search over equal-symbol candidates."""
    by_symbol: dict[str, list[int]] = {}
    for index in range(prefix, len(sim)):
        by_symbol.setdefault(sim[index].symbol, []).append(index)
    ends: list[int] = []
    links: list[tuple[int, int, int]] = []
    tails: list[int] = []
    for sil_idx in range(prefix, len(sil)):
        for sim_idx in reversed(by_symbol.get(sil[sil_idx].symbol) or ()):
            if not _same(sim[sim_idx], sil[sil_idx]):
                continue
            depth = bisect_left(ends, sim_idx)
            if depth < len(ends) and ends[depth] == sim_idx:
                continue
            previous = tails[depth - 1] if depth else -1
            link = len(links)
            links.append((sim_idx, sil_idx, previous))
            if depth == len(ends):
                ends.append(sim_idx)
                tails.append(link)
            else:
                ends[depth] = sim_idx
                tails[depth] = link
    matched: list[tuple[int, int]] = []
    link = tails[-1] if tails else -1
    while link != -1:
        sim_idx, sil_idx, link = links[link]
        matched.append((sim_idx, sil_idx))
    return [(index, index) for index in range(prefix)] + matched[::-1]


def _unmatched(launches: tuple[Launch, ...], matched: set[int]) -> tuple[dict[str, int], float, int]:
    counts: dict[str, int] = {}
    parents = {launches[index].parent for index in matched}
    charged: set[int] = set()
    duration = 0.0
    unknown = 0
    for index, launch in enumerate(launches):
        if index in matched:
            continue
        counts[launch.symbol] = counts.setdefault(launch.symbol, 0) + 1
        if launch.duration_us is None or (launch.parent is not None and launch.parent in parents):
            unknown += 1
        elif launch.parent not in charged:
            duration += launch.duration_us
            if launch.parent is not None:
                charged.add(launch.parent)
    return counts, duration, unknown


def _operator_error(
    sim: tuple[Launch, ...], sil: tuple[Launch, ...], pairs: Sequence[tuple[int, int]],
) -> tuple[float, float] | None:
    """Return observed work and non-cancelling error, in microseconds.

    An expanded ABI repeats the *parent* service duration on every symbol.
    Charge it once against the sum of its matched silicon occurrences. An
    unmatched observed occurrence contributes its full duration. A parent with
    no match likewise contributes its full prediction. A missing duration is
    unknown, never a zero-cost launch.
    """
    if not sil:
        return None
    observed: list[float] = []
    for row in sil:
        duration = row.duration_us
        if duration is None or duration < 0 or not math.isfinite(duration) or row.parent is not None:
            return None
        observed.append(duration)
    by_launch = dict(pairs)
    predicted: dict[tuple[bool, int], float] = {}
    aligned: dict[tuple[bool, int], float] = {}
    for index, row in enumerate(sim):
        duration = row.duration_us
        if duration is None or duration < 0 or not math.isfinite(duration):
            return None
        key = (False, index) if row.parent is None else (True, row.parent)
        if predicted.setdefault(key, duration) != duration:
            raise ValueError(f"inconsistent parent duration for occurrence {row.parent}")
        aligned.setdefault(key, 0.0)
        if index in by_launch:
            aligned[key] += observed[by_launch[index]]
    matched = set(by_launch.values())
    missing = math.fsum(value for index, value in enumerate(observed) if index not in matched)
    error = math.fsum(abs(value - aligned[key]) for key, value in predicted.items())
    return math.fsum(observed), missing + error


def compare_launches(predicted: Sequence[Launch | str], observed: Sequence[Launch | str]) -> LaunchComparison:
    if not isinstance(predicted, Sequence) or not isinstance(observed, Sequence) or isinstance(
        predicted, (str, bytes)
    ) or isinstance(observed, (str, bytes)):
        raise TypeError("ordered launch sequences required")
    sim, sil = (tuple(_normalize_launch(row) for row in rows) for rows in (predicted, observed))
    prefix = next(
        (idx for idx, pair in enumerate(zip(sim, sil, strict=False)) if not _same(*pair)),
        min(len(sim), len(sil)),
    )
    passed = prefix == len(sim) == len(sil)
    pairs = _lcs(sim, sil, prefix)
    lcs = len(pairs)
    work = _operator_error(sim, sil, pairs)
    missing, missing_us, missing_unknown = _unmatched(sil, {sil_idx for _, sil_idx in pairs})
    phantom, phantom_us, phantom_unknown = _unmatched(sim, {sim_idx for sim_idx, _ in pairs})
    unshared: dict[str, int] = {}
    stream_pairs: set[tuple[str, str]] = set()
    stream_pairs_compared = 0
    for sim_idx, sil_idx in pairs:
        sim_row, sil_row = sim[sim_idx], sil[sil_idx]
        if sim_row.stream is not None and sil_row.stream is not None:
            stream_pairs.add((sim_row.stream, sil_row.stream))
            stream_pairs_compared += 1
        for field, left, right in zip(_SIGNATURE_FIELDS, sim_row[2:6], sil_row[2:6], strict=True):
            if (left is None) != (right is None):
                unshared[field] = unshared.setdefault(field, 0) + 1
    divergent: Divergence | None = None
    if not passed:
        sim_row = sim[prefix] if prefix < len(sim) else None
        sil_row = sil[prefix] if prefix < len(sil) else None
        fields = ["occurrence"]
        if sim_row is not None and sil_row is not None:
            fields = [
                field for field, left, right in zip(
                    ("symbol", *_SIGNATURE_FIELDS),
                    (sim_row.symbol, *sim_row[2:6]),
                    (sil_row.symbol, *sil_row[2:6]),
                    strict=True,
                )
                if left is not None and right is not None and left != right
            ]
        divergent = {
            "idx": prefix,
            "sil_op": sil_row.symbol if sil_row else None, "sim_op": sim_row.symbol if sim_row else None,
            "sil_shapes": (sil_row.input_shapes, sil_row.output_shapes) if sil_row else None,
            "sim_shapes": (sim_row.input_shapes, sim_row.output_shapes) if sim_row else None,
            "differing_fields": fields, "silicon": sil_row._asdict() if sil_row else None,
            "simulator": sim_row._asdict() if sim_row else None,
        }
    return {
        "predicted_launches": len(sim), "observed_launches": len(sil), "matched_launches": lcs,
        "lcs_length": lcs, "lcs_over_silicon": lcs / len(sil) if sil else None,
        "lcs_over_simulator": lcs / len(sim) if sim else None,
        "lcs_ratio": lcs / max(len(sim), len(sil)) if sim or sil else 1.0,
        "missing": missing, "unexpected": phantom, "missing_duration_us": missing_us,
        "phantom_duration_us": phantom_us, "missing_launches_without_duration": missing_unknown,
        "phantom_launches_without_duration": phantom_unknown, "unshared_signature_fields": unshared,
        "observed_work_us": work[0] if work is not None else None,
        "absolute_work_error_us": work[1] if work is not None else None,
        "operator_l1_pct": 100 * work[1] / work[0] if work is not None and work[0] > 0 else None,
        "stream_pairs_compared": stream_pairs_compared,
        "stream_topology_matches": (
            len(stream_pairs) == len({sim_stream for sim_stream, _ in stream_pairs})
            == len({sil_stream for _, sil_stream in stream_pairs}) if stream_pairs else None
        ),
        "first_divergence": divergent, "passed": passed, "exact_ordered_match": passed,
    }


ForkJoinMode = Literal[
    "explicit_event",
    "asymmetric_causal",
    "unannotated_bracket",
    "single_stream",
    "stream_unlabeled",
]


class HygieneCategoryCounts(TypedDict):
    dtype: int
    layout: int
    shape: int


class LayoutHygieneProxy(TypedDict):
    obs_count: int
    sim_count: int
    missing_count: int
    unexpected_count: int
    missing_by_op: dict[str, int]
    unexpected_by_op: dict[str, int]


class StreamRoleSummary(TypedDict):
    sim_count: int
    obs_count: int
    lcs_length: int
    lcs_ratio: float


class ForkJoinMismatch(TypedDict):
    stream_role: str
    kind: str
    obs_fork: str | None
    sim_fork: str | None
    obs_join: str | None
    sim_join: str | None
    obs_branch_top: list[tuple[str, int]]
    sim_branch_top: list[tuple[str, int]]


class StructuralMetricsV2(TypedDict):
    predicted_launches: int
    observed_launches: int
    matched_symbol_count: int
    missing_count: int
    unexpected_count: int
    missing_rate: float
    unexpected_rate: float
    sym_precision: float
    sym_recall: float
    sym_f1: float
    sym_overlap_ratio: float
    matched_abi_acc: float
    core_obs_count: int
    core_sim_count: int
    core_matched_count: int
    core_missing_count: int
    core_unexpected_count: int
    core_sym_precision: float
    core_sym_recall: float
    core_sym_f1: float
    hygiene_obs_count: int
    hygiene_sim_count: int
    hygiene_matched_count: int
    hygiene_missing_count: int
    hygiene_unexpected_count: int
    hygiene_missing_by_kind: HygieneCategoryCounts
    hygiene_unexpected_by_kind: HygieneCategoryCounts
    top_core_missing: list[tuple[str, int]]
    top_core_unexpected: list[tuple[str, int]]
    top_hygiene_missing: list[tuple[str, int]]
    top_hygiene_unexpected: list[tuple[str, int]]
    stream_oracle_available: bool
    stream_mode: str
    per_stream_sym_lcs: int | None
    per_stream_sym_lcs_ratio: float | None
    per_stream_sym_lcs_over_obs: float | None
    per_stream_roles: dict[str, StreamRoleSummary]
    fork_join_mode: ForkJoinMode
    fork_join_total: int
    fork_join_aligned: int
    fork_join_exact_anchor_aligned: int
    fork_aligned_count: int
    join_aligned_count: int
    fork_join_boundary_acc: float | None
    fork_join_exact_anchor_acc: float | None
    mean_fork_slack: float | None
    mean_join_slack: float | None
    fork_slack_sum: int
    join_slack_sum: int
    fork_slack_count: int
    fork_join_mismatches: list[ForkJoinMismatch]
    shape_compared_count: int
    shape_exact_matched_count: int
    primary_shape_matched_count: int
    port_arity_matched_count: int
    matched_shape_acc: float | None
    matched_primary_shape_acc: float | None
    matched_port_arity_acc: float | None
    top_primary_shape_mismatches: list[tuple[str, str, str, int]]
    top_port_arity_mismatches: list[tuple[str, str, str, int]]
    dtype_compared_count: int
    dtype_exact_matched_count: int
    primary_dtype_matched_count: int
    matched_dtype_acc: float | None
    matched_primary_dtype_acc: float | None
    top_primary_dtype_mismatches: list[tuple[str, str, str, int]]
    top_full_dtype_mismatches: list[tuple[str, str, str, int]]
    layout_oracle_available: bool
    layout_compared_count: int
    layout_exact_matched_count: int
    primary_layout_matched_count: int
    matched_layout_acc: float | None
    matched_primary_layout_acc: float | None
    top_layout_mismatches: list[tuple[str, str, str, int]]
    sim_layout_distribution: dict[str, int]
    layout_hygiene_proxy: LayoutHygieneProxy
    core_type_oracle_available: bool
    core_type_compared_count: int
    core_type_matched_count: int
    matched_core_type_acc: float | None
    top_core_type_mismatches: list[tuple[str, str, str, int]]
    capture_mode_oracle_available: bool
    capture_mode_compared_count: int
    capture_mode_matched_count: int
    matched_capture_mode_acc: float | None
    top_capture_mode_mismatches: list[tuple[str, str, str, int]]
    hw_overlap_oracle_available: bool
    obs_hw_concurrent_op_count: int
    obs_unlabeled_stream_hw_concurrent_op_count: int
    obs_unlabeled_stream_hw_overlap_detected: bool
    fork_join_hw_overlap_verified_count: int
    fork_join_hw_overlap_verified_ratio: float | None


@dataclass(frozen=True, slots=True)
class _ForkJoinRegion:
    stream_role: str
    fork_p_idx: int | None
    fork_symbol: str | None
    join_p_idx: int | None
    join_symbol: str | None
    explicit_events: bool
    secondary_global_indices: tuple[int, ...]
    secondary_symbols: tuple[str, ...]


def _is_hccl_symbol(symbol: str) -> bool:
    lower = symbol.strip().lower()
    if lower.startswith(("hcom_", "hccl")):
        return True
    return lower.endswith("aicpukernel") and lower.startswith(_HCCL_AICPU_PREFIXES)


def _hygiene_kind(symbol: str) -> Literal["dtype", "layout", "shape"] | None:
    if symbol in _DTYPE_HYGIENE_OPS:
        return "dtype"
    if symbol in _LAYOUT_HYGIENE_OPS:
        return "layout"
    if symbol in _SHAPE_HYGIENE_OPS:
        return "shape"
    return None


def _precision_recall_f1(matched: int, sim_total: int, obs_total: int) -> tuple[float, float, float]:
    if sim_total == 0 and obs_total == 0:
        return 1.0, 1.0, 1.0
    precision = matched / sim_total if sim_total else 0.0
    recall = matched / obs_total if obs_total else 0.0
    f1 = (2.0 * matched) / (sim_total + obs_total)
    return precision, recall, f1


def _symbol_lcs_pairs(sim_syms: Sequence[str], sil_syms: Sequence[str]) -> list[tuple[int, int]]:
    """Reconstruct one exact symbol-only LCS via sparse patience search."""
    prefix = 0
    limit = min(len(sim_syms), len(sil_syms))
    while prefix < limit and sim_syms[prefix] == sil_syms[prefix]:
        prefix += 1
    by_symbol: dict[str, list[int]] = {}
    for index in range(prefix, len(sim_syms)):
        by_symbol.setdefault(sim_syms[index], []).append(index)
    ends: list[int] = []
    links: list[tuple[int, int, int]] = []
    tails: list[int] = []
    for sil_idx in range(prefix, len(sil_syms)):
        for sim_idx in reversed(by_symbol.get(sil_syms[sil_idx]) or ()):
            depth = bisect_left(ends, sim_idx)
            if depth < len(ends) and ends[depth] == sim_idx:
                continue
            previous = tails[depth - 1] if depth else -1
            link = len(links)
            links.append((sim_idx, sil_idx, previous))
            if depth == len(ends):
                ends.append(sim_idx)
                tails.append(link)
            else:
                ends[depth] = sim_idx
                tails[depth] = link
    matched: list[tuple[int, int]] = []
    link = tails[-1] if tails else -1
    while link != -1:
        sim_idx, sil_idx, link = links[link]
        matched.append((sim_idx, sil_idx))
    return [(index, index) for index in range(prefix)] + matched[::-1]


def _assign_stream_roles(launches: tuple[Launch, ...]) -> tuple[str, ...]:
    """Map opaque hardware stream IDs to model-agnostic structural stream roles."""
    by_stream: dict[str, list[int]] = {}
    event_streams: set[str] = set()
    for index, row in enumerate(launches):
        if row.stream is not None and (row.signal_events or row.wait_events):
            event_streams.add(row.stream)
        if not _is_hccl_symbol(row.symbol) and row.stream is not None:
            by_stream.setdefault(row.stream, []).append(index)
    if not by_stream:
        return tuple("comm_hccl" if _is_hccl_symbol(row.symbol) else "compute_primary" for row in launches)
    prim_stream = max(by_stream, key=lambda stream: (len(by_stream[stream]), -by_stream[stream][0]))
    prim_first, prim_last = by_stream[prim_stream][0], by_stream[prim_stream][-1]
    stream_role_map: dict[str, str] = {prim_stream: "compute_primary"}
    concurrent_streams: list[str] = []
    for stream, indices in by_stream.items():
        if stream == prim_stream:
            continue
        inside_prim = sum(1 for index in indices if prim_first < index < prim_last)
        if inside_prim == 0 and stream not in event_streams:
            stream_role_map[stream] = "compute_primary"
        else:
            concurrent_streams.append(stream)
    concurrent_streams.sort(key=lambda stream: (-len(by_stream[stream]), by_stream[stream][0]))
    for rank, stream in enumerate(concurrent_streams):
        stream_role_map[stream] = "compute_secondary" if rank == 0 else f"compute_aux_{rank + 1}"
    return tuple(
        "comm_hccl"
        if _is_hccl_symbol(row.symbol)
        else (stream_role_map[row.stream] if row.stream is not None else "compute_primary")
        for row in launches
    )


def _primary_maps(
    launches: tuple[Launch, ...], roles: tuple[str, ...],
) -> tuple[list[int], list[str], dict[int, int], list[int]]:
    """Return primary global indices, symbols, global->p_idx map, and prefix counts."""
    p_globals: list[int] = []
    p_symbols: list[str] = []
    global_to_p: dict[int, int] = {}
    prefix_counts: list[int] = [0] * (len(launches) + 1)
    count = 0
    for idx, (row, role) in enumerate(zip(launches, roles, strict=True)):
        if role == "compute_primary":
            global_to_p[idx] = count
            p_globals.append(idx)
            p_symbols.append(row.symbol)
            count += 1
        prefix_counts[idx + 1] = count
    return p_globals, p_symbols, global_to_p, prefix_counts


def _last_primary_before(prefix_counts: list[int], global_idx: int) -> int | None:
    count = prefix_counts[global_idx]
    return count - 1 if count > 0 else None


def _first_primary_after(prefix_counts: list[int], global_idx: int, total_primary: int) -> int | None:
    count = prefix_counts[global_idx + 1]
    return count if count < total_primary else None


def _extract_explicit_regions(
    launches: tuple[Launch, ...], roles: tuple[str, ...],
) -> list[_ForkJoinRegion]:
    """Extract event-delimited fork/join regions using open-until-join-signal semantics."""
    _, p_symbols, global_to_p, prefix_counts = _primary_maps(launches, roles)
    event_producer_p: dict[str, int] = {}
    event_consumers_p: dict[str, list[int]] = {}
    primary_raw_streams: set[str] = set()
    for idx, (row, role) in enumerate(zip(launches, roles, strict=True)):
        if role == "compute_primary":
            p_idx = global_to_p[idx]
            if row.stream is not None:
                primary_raw_streams.add(row.stream)
            for ev in row.signal_events:
                event_producer_p.setdefault(ev, p_idx)
            for ev in row.wait_events:
                event_consumers_p.setdefault(ev, []).append(p_idx)
    raw_streams_ordered: list[str] = []
    seen_streams: set[str] = set()
    for row, role in zip(launches, roles, strict=True):
        if row.stream is None or row.stream in seen_streams:
            continue
        has_secondary_role = role not in {"compute_primary", "comm_hccl"}
        has_cross_event = row.stream not in primary_raw_streams and (
            any(ev in event_producer_p for ev in row.wait_events)
            or any(ev in event_consumers_p for ev in row.signal_events)
        )
        if has_secondary_role or has_cross_event:
            seen_streams.add(row.stream)
            raw_streams_ordered.append(row.stream)
    regions: list[_ForkJoinRegion] = []
    for raw_stream in raw_streams_ordered:
        s_indices = [idx for idx, row in enumerate(launches) if row.stream == raw_stream]
        role_counts = Counter(
            roles[idx] for idx in s_indices if roles[idx] not in {"compute_primary", "comm_hccl"}
        )
        region_role = role_counts.most_common(1)[0][0] if role_counts else "comm_hccl"
        cur_all: list[int] = []
        cur_fork_ps: list[int] = []
        cur_join_ps: list[int] = []
        for idx in s_indices:
            row = launches[idx]
            cur_all.append(idx)
            for ev in row.wait_events:
                if ev in event_producer_p:
                    cur_fork_ps.append(event_producer_p[ev])
            for ev in row.signal_events:
                if ev in event_consumers_p:
                    cur_join_ps.extend(event_consumers_p[ev])
            if cur_join_ps:
                fork_p = min(cur_fork_ps) if cur_fork_ps else _last_primary_before(prefix_counts, cur_all[0])
                join_p = max(cur_join_ps)
                sec = tuple(i for i in cur_all if roles[i] == region_role) or tuple(cur_all)
                regions.append(_ForkJoinRegion(
                    stream_role=region_role,
                    fork_p_idx=fork_p,
                    fork_symbol=p_symbols[fork_p] if fork_p is not None else None,
                    join_p_idx=join_p,
                    join_symbol=p_symbols[join_p],
                    explicit_events=True,
                    secondary_global_indices=sec,
                    secondary_symbols=tuple(launches[i].symbol for i in sec),
                ))
                cur_all, cur_fork_ps, cur_join_ps = [], [], []
        if cur_all:
            fork_p = min(cur_fork_ps) if cur_fork_ps else _last_primary_before(prefix_counts, cur_all[0])
            sec = tuple(i for i in cur_all if roles[i] == region_role) or tuple(cur_all)
            regions.append(_ForkJoinRegion(
                stream_role=region_role,
                fork_p_idx=fork_p,
                fork_symbol=p_symbols[fork_p] if fork_p is not None else None,
                join_p_idx=None,
                join_symbol=None,
                explicit_events=True,
                secondary_global_indices=sec,
                secondary_symbols=tuple(launches[i].symbol for i in sec),
            ))
    return regions


def _bimodal_gap_split_threshold(gaps: Sequence[int]) -> int | None:
    distinct = sorted(set(gaps))
    best_threshold: int | None = None
    best_ratio = 0.0
    for low, high in zip(distinct, distinct[1:], strict=False):
        if high >= max(_MIN_INTER_REGION_PRIMARY_OPS, 2 * low + 2):
            ratio = (high + 1.0) / (low + 1.0)
            if ratio > best_ratio:
                best_ratio = ratio
                best_threshold = high
    return best_threshold


def _extract_unannotated_regions(
    launches: tuple[Launch, ...], roles: tuple[str, ...],
) -> list[_ForkJoinRegion]:
    """Extract secondary compute concurrent regions via bimodal primary-gap segmentation."""
    _, p_symbols, _, prefix_counts = _primary_maps(launches, roles)
    total_primary = len(p_symbols)
    secondary_roles = sorted({role for role in roles if role not in {"compute_primary", "comm_hccl"}})
    regions: list[_ForkJoinRegion] = []
    for role in secondary_roles:
        s_indices = [idx for idx, item in enumerate(roles) if item == role]
        if not s_indices:
            continue
        gaps = [prefix_counts[b] - prefix_counts[a] for a, b in zip(s_indices, s_indices[1:], strict=False)]
        threshold = _bimodal_gap_split_threshold(gaps)
        groups: list[list[int]] = [[s_indices[0]]]
        for idx, gap in zip(s_indices[1:], gaps, strict=True):
            if threshold is not None and gap >= threshold:
                groups.append([idx])
            else:
                groups[-1].append(idx)
        for group in groups:
            fork_p = _last_primary_before(prefix_counts, group[0])
            join_p = _first_primary_after(prefix_counts, group[-1], total_primary)
            sec = tuple(group)
            regions.append(_ForkJoinRegion(
                stream_role=role,
                fork_p_idx=fork_p,
                fork_symbol=p_symbols[fork_p] if fork_p is not None else None,
                join_p_idx=join_p,
                join_symbol=p_symbols[join_p] if join_p is not None else None,
                explicit_events=False,
                secondary_global_indices=sec,
                secondary_symbols=tuple(launches[i].symbol for i in sec),
            ))
    return regions


def _region_mismatch(
    role: str, kind: str, obs_reg: _ForkJoinRegion | None, sim_reg: _ForkJoinRegion | None,
    *, obs_fork: str | None = None, obs_join: str | None = None,
) -> ForkJoinMismatch:
    return {
        "stream_role": role,
        "kind": kind,
        "obs_fork": obs_fork if obs_fork is not None else (obs_reg.fork_symbol if obs_reg else None),
        "sim_fork": sim_reg.fork_symbol if sim_reg else None,
        "obs_join": obs_join if obs_join is not None else (obs_reg.join_symbol if obs_reg else None),
        "sim_join": sim_reg.join_symbol if sim_reg else None,
        "obs_branch_top": Counter(obs_reg.secondary_symbols).most_common(3) if obs_reg else [],
        "sim_branch_top": Counter(sim_reg.secondary_symbols).most_common(3) if sim_reg else [],
    }


def _region_hw_overlap_verified(
    sil: tuple[Launch, ...],
    obs_sec: Sequence[int],
    g_fork: int,
    g_join: int,
) -> bool:
    """Verify via pure ordinal topology that an aligned region physically overlapped on NPU."""
    lo_w, hi_w = (g_fork, g_join) if g_fork <= g_join else (g_join, g_fork)
    for idx in obs_sec:
        row = sil[idx]
        if row.concurrent_other_stream is not True:
            continue
        if row.overlap_ord_span is None:
            return True
        ov_lo, ov_hi = row.overlap_ord_span
        if ov_lo <= hi_w and ov_hi >= lo_w:
            return True
    return False


def _align_symmetric_regions(
    sim_regions: list[_ForkJoinRegion],
    obs_regions: list[_ForkJoinRegion],
    primary_lcs_set: set[tuple[int, int]],
    sil: tuple[Launch, ...],
    sil_p_globals: Sequence[int],
) -> tuple[int, int, int, int, int, int, list[int], list[int], list[ForkJoinMismatch]]:
    """Exact 1-to-1 monotone matching of fork/join regions using compute_primary LCS."""
    total = aligned = exact_aligned = fork_ok_total = join_ok_total = hw_ov_verified = 0
    fork_slacks: list[int] = []
    join_slacks: list[int] = []
    mismatches: list[ForkJoinMismatch] = []
    sil_last = max(len(sil) - 1, 0)
    roles = sorted({r.stream_role for r in sim_regions} | {r.stream_role for r in obs_regions})
    for role in roles:
        s_list = [r for r in sim_regions if r.stream_role == role]
        o_list = [r for r in obs_regions if r.stream_role == role]
        m, n = len(s_list), len(o_list)
        total += max(m, n)
        if m == 0:
            for obs_reg in o_list:
                if len(mismatches) < _TOP_DIAGNOSTIC_LIMIT:
                    mismatches.append(_region_mismatch(role, "missing_region", obs_reg, None))
            continue
        if n == 0:
            for sim_reg in s_list:
                if len(mismatches) < _TOP_DIAGNOSTIC_LIMIT:
                    mismatches.append(_region_mismatch(role, "unexpected_region", None, sim_reg))
            continue

        def _check(s_reg: _ForkJoinRegion, o_reg: _ForkJoinRegion) -> tuple[bool, bool]:
            f_ok = (
                (s_reg.fork_p_idx is None and o_reg.fork_p_idx is None)
                or (
                    s_reg.fork_p_idx is not None
                    and o_reg.fork_p_idx is not None
                    and s_reg.fork_symbol == o_reg.fork_symbol
                    and (s_reg.fork_p_idx, o_reg.fork_p_idx) in primary_lcs_set
                )
            )
            j_ok = (
                (s_reg.join_p_idx is None and o_reg.join_p_idx is None)
                or (
                    s_reg.join_p_idx is not None
                    and o_reg.join_p_idx is not None
                    and s_reg.join_symbol == o_reg.join_symbol
                    and (s_reg.join_p_idx, o_reg.join_p_idx) in primary_lcs_set
                )
            )
            return f_ok, j_ok

        # DP maximizing (both_aligned_count, fork_or_join_count, paired_count).
        dp: list[list[tuple[int, int, int]]] = [[(0, 0, 0)] * (n + 1) for _ in range(m + 1)]
        choice: list[list[int]] = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                best = dp[i - 1][j]
                pick = 1  # skip sim
                if dp[i][j - 1] > best:
                    best = dp[i][j - 1]
                    pick = 2  # skip obs
                f_ok, j_ok = _check(s_list[i - 1], o_list[j - 1])
                prev = dp[i - 1][j - 1]
                cand = (prev[0] + int(f_ok and j_ok), prev[1] + int(f_ok) + int(j_ok), prev[2] + 1)
                if cand > best:
                    best = cand
                    pick = 3  # pair
                dp[i][j] = best
                choice[i][j] = pick
        paired_s: set[int] = set()
        paired_o: set[int] = set()
        pairs: list[tuple[int, int]] = []
        i, j = m, n
        while i > 0 and j > 0:
            pick = choice[i][j]
            if pick == 3:
                pairs.append((i - 1, j - 1))
                paired_s.add(i - 1)
                paired_o.add(j - 1)
                i -= 1
                j -= 1
            elif pick == 1:
                i -= 1
            else:
                j -= 1
        for s_idx, o_idx in reversed(pairs):
            s_reg, o_reg = s_list[s_idx], o_list[o_idx]
            f_ok, j_ok = _check(s_reg, o_reg)
            fork_ok_total += int(f_ok)
            join_ok_total += int(j_ok)
            if f_ok and j_ok:
                aligned += 1
                exact_aligned += 1
                fork_slacks.append(0)
                join_slacks.append(0)
                g_fork = sil_p_globals[o_reg.fork_p_idx] if o_reg.fork_p_idx is not None else 0
                g_join = sil_p_globals[o_reg.join_p_idx] if o_reg.join_p_idx is not None else sil_last
                if _region_hw_overlap_verified(sil, o_reg.secondary_global_indices, g_fork, g_join):
                    hw_ov_verified += 1
            elif len(mismatches) < _TOP_DIAGNOSTIC_LIMIT:
                kind = "join_mismatch" if f_ok else ("fork_mismatch" if j_ok else "fork_and_join_mismatch")
                mismatches.append(_region_mismatch(role, kind, o_reg, s_reg))
        for o_idx, o_reg in enumerate(o_list):
            if o_idx not in paired_o and len(mismatches) < _TOP_DIAGNOSTIC_LIMIT:
                mismatches.append(_region_mismatch(role, "missing_region", o_reg, None))
        for s_idx, s_reg in enumerate(s_list):
            if s_idx not in paired_s and len(mismatches) < _TOP_DIAGNOSTIC_LIMIT:
                mismatches.append(_region_mismatch(role, "unexpected_region", None, s_reg))
    return total, aligned, exact_aligned, fork_ok_total, join_ok_total, hw_ov_verified, fork_slacks, join_slacks, mismatches


def _has_internal_repeated_boundary(
    projected_un_j: list[int],
    un_launches: tuple[Launch, ...],
    un_p_symbols: list[str],
    un_prefix: list[int],
    join_symbol: str | None,
    fork_symbol: str | None,
    un_op_to_region: Mapping[int, int],
    un_region_counters: Sequence[Counter[str]],
) -> bool:
    """Detect a single over-wide event region swallowing multiple concurrent regions."""
    if len(projected_un_j) < 2:
        return False
    ordered = sorted(projected_un_j)
    for split in range(len(ordered) - 1):
        left, right = ordered[split], ordered[split + 1]
        left_syms = {un_launches[idx].symbol for idx in ordered[:split + 1]}
        right_syms = {un_launches[idx].symbol for idx in ordered[split + 1:]}
        if not (left_syms & right_syms):
            continue
        if (
            left in un_op_to_region
            and right in un_op_to_region
            and un_op_to_region[left] != un_op_to_region[right]
            and un_region_counters[un_op_to_region[left]] == un_region_counters[un_op_to_region[right]]
        ):
            return True
        if not join_symbol or not fork_symbol:
            continue
        p_start = un_prefix[left + 1]
        p_end = un_prefix[right]
        if p_end - p_start < 2:
            continue
        mid_syms = un_p_symbols[p_start:p_end]
        for idx, sym in enumerate(mid_syms):
            if sym == join_symbol and fork_symbol in mid_syms[idx + 1:]:
                return True
    return False


def _align_asymmetric_regions(
    ev_regions: list[_ForkJoinRegion],
    un_launches: tuple[Launch, ...],
    un_roles: tuple[str, ...],
    un_regions: list[_ForkJoinRegion],
    ev_to_un_p: dict[int, int],
    ev_to_un_s_by_role: dict[str, dict[int, int]],
    sil: tuple[Launch, ...],
    sil_p_globals: Sequence[int],
    *,
    ev_is_sim: bool,
) -> tuple[int, int, int, int, int, int, list[int], list[int], list[ForkJoinMismatch]]:
    """Project explicit-event regions onto an unannotated stream via secondary LCS."""
    _, un_p_symbols, _, un_prefix = _primary_maps(un_launches, un_roles)
    un_total_p = len(un_p_symbols)
    sil_last = max(len(sil) - 1, 0)
    total = aligned = exact_aligned = fork_ok_total = join_ok_total = hw_ov_verified = 0
    fork_slacks: list[int] = []
    join_slacks: list[int] = []
    mismatches: list[ForkJoinMismatch] = []
    roles = sorted({r.stream_role for r in ev_regions} | {r.stream_role for r in un_regions})
    for role in roles:
        ev_r = [r for r in ev_regions if r.stream_role == role]
        un_r = [r for r in un_regions if r.stream_role == role]
        ev_to_un_s: dict[int, int] = {}
        if role in ev_to_un_s_by_role:
            ev_to_un_s = ev_to_un_s_by_role[role]
        if not ev_r:
            total += len(un_r)
            for u_reg in un_r:
                if len(mismatches) < _TOP_DIAGNOSTIC_LIMIT:
                    kind = "missing_region" if ev_is_sim else "unexpected_region"
                    mismatches.append(_region_mismatch(role, kind, u_reg if ev_is_sim else None, None if ev_is_sim else u_reg))
            continue
        covered_un_ops: set[int] = set()
        projected_by_ev: list[list[int]] = []
        for ev_reg in ev_r:
            proj = [ev_to_un_s[idx] for idx in ev_reg.secondary_global_indices if idx in ev_to_un_s]
            projected_by_ev.append(proj)
            covered_un_ops.update(proj)
        uncovered_un_r = [
            u_reg for u_reg in un_r if not (set(u_reg.secondary_global_indices) & covered_un_ops)
        ]
        un_op_to_region = {
            op_idx: reg_idx
            for reg_idx, u_reg in enumerate(un_r)
            for op_idx in u_reg.secondary_global_indices
        }
        un_region_counters = [Counter(u_reg.secondary_symbols) for u_reg in un_r]
        total += len(ev_r) + len(uncovered_un_r)
        for ev_reg, proj in zip(ev_r, projected_by_ev, strict=True):
            ev_fork_un = ev_to_un_p.get(ev_reg.fork_p_idx) if ev_reg.fork_p_idx is not None else None
            ev_join_un = ev_to_un_p.get(ev_reg.join_p_idx) if ev_reg.join_p_idx is not None else None
            if not proj:
                if len(mismatches) < _TOP_DIAGNOSTIC_LIMIT:
                    kind = "branch_unmatched" if un_r else ("unexpected_region" if ev_is_sim else "missing_region")
                    mismatches.append(_region_mismatch(role, kind, None if ev_is_sim else ev_reg, ev_reg if ev_is_sim else None))
                continue
            j_first, j_last = min(proj), max(proj)
            un_fork_p = _last_primary_before(un_prefix, j_first)
            un_join_p = _first_primary_after(un_prefix, j_last, un_total_p)
            un_fork_sym = un_p_symbols[un_fork_p] if un_fork_p is not None else None
            un_join_sym = un_p_symbols[un_join_p] if un_join_p is not None else None
            swallows_uncovered = (
                ev_fork_un is not None
                and ev_join_un is not None
                and any(
                    u_reg.fork_p_idx is not None
                    and u_reg.join_p_idx is not None
                    and ev_fork_un <= u_reg.fork_p_idx
                    and u_reg.join_p_idx <= ev_join_un
                    for u_reg in uncovered_un_r
                )
            )
            swallows_repeated = _has_internal_repeated_boundary(
                proj, un_launches, un_p_symbols, un_prefix, ev_reg.join_symbol, ev_reg.fork_symbol,
                un_op_to_region, un_region_counters,
            )
            swallowed = swallows_uncovered or swallows_repeated
            fork_ok = (
                ev_fork_un is not None
                and ev_join_un is not None
                and un_fork_p is not None
                and ev_fork_un <= un_fork_p < ev_join_un
            )
            join_ok = (
                ev_fork_un is not None
                and ev_join_un is not None
                and un_join_p is not None
                and ev_fork_un < un_join_p <= ev_join_un
            )
            if not swallowed:
                fork_ok_total += int(fork_ok)
                join_ok_total += int(join_ok)
            if (
                fork_ok
                and join_ok
                and not swallowed
                and ev_fork_un is not None
                and ev_join_un is not None
                and un_fork_p is not None
                and un_join_p is not None
            ):
                aligned += 1
                fork_slack = un_fork_p - ev_fork_un
                join_slack = ev_join_un - un_join_p
                fork_slacks.append(fork_slack)
                join_slacks.append(join_slack)
                if fork_slack == 0 and join_slack == 0:
                    exact_aligned += 1
                if ev_is_sim:
                    obs_sec: Sequence[int] = proj
                    g_fork = sil_p_globals[ev_fork_un]
                    g_join = sil_p_globals[ev_join_un]
                else:
                    obs_sec = ev_reg.secondary_global_indices
                    g_fork = sil_p_globals[ev_reg.fork_p_idx] if ev_reg.fork_p_idx is not None else 0
                    g_join = sil_p_globals[ev_reg.join_p_idx] if ev_reg.join_p_idx is not None else sil_last
                if _region_hw_overlap_verified(sil, obs_sec, g_fork, g_join):
                    hw_ov_verified += 1
            elif len(mismatches) < _TOP_DIAGNOSTIC_LIMIT:
                if swallowed:
                    kind = "swallowed_multiple_regions"
                elif ev_reg.join_p_idx is None:
                    kind = "missing_join_sync"
                elif fork_ok and not join_ok:
                    kind = "join_mismatch"
                elif join_ok and not fork_ok:
                    kind = "fork_mismatch"
                else:
                    kind = "fork_and_join_mismatch"
                proj_reg = _ForkJoinRegion(
                    stream_role=role,
                    fork_p_idx=un_fork_p,
                    fork_symbol=un_fork_sym,
                    join_p_idx=un_join_p,
                    join_symbol=un_join_sym,
                    explicit_events=False,
                    secondary_global_indices=tuple(sorted(proj)),
                    secondary_symbols=tuple(un_launches[k].symbol for k in sorted(proj)),
                )
                mismatches.append(
                    _region_mismatch(role, kind, proj_reg, ev_reg)
                    if ev_is_sim
                    else _region_mismatch(role, kind, ev_reg, proj_reg)
                )
        for u_reg in uncovered_un_r:
            if len(mismatches) < _TOP_DIAGNOSTIC_LIMIT:
                kind = "missing_region" if ev_is_sim else "unexpected_region"
                mismatches.append(_region_mismatch(role, kind, u_reg if ev_is_sim else None, None if ev_is_sim else u_reg))
    return total, aligned, exact_aligned, fork_ok_total, join_ok_total, hw_ov_verified, fork_slacks, join_slacks, mismatches


def _pair_matched_launches(
    sim: tuple[Launch, ...],
    sil: tuple[Launch, ...],
    sim_roles: tuple[str, ...],
    sil_roles: tuple[str, ...],
    role_lcs_global: dict[str, list[tuple[int, int]]],
) -> list[tuple[int, int]]:
    """3-stage deterministic pairing (zero shape/dtype/layout peeking)."""
    used_sim: set[int] = set()
    used_sil: set[int] = set()
    pairs: list[tuple[int, int]] = []
    # Stage 1: Per-stream symbol LCS pairs prevent 1 extra/missing prologue op from shifting layers.
    for role in sorted(role_lcs_global):
        for sim_idx, sil_idx in role_lcs_global[role]:
            pairs.append((sim_idx, sil_idx))
            used_sim.add(sim_idx)
            used_sil.add(sil_idx)
    # Stage 2: Residual unused launches paired within (role, symbol) in per-stream order.
    rem_sim_rs: dict[tuple[str, str], list[int]] = {}
    rem_sil_rs: dict[tuple[str, str], list[int]] = {}
    for idx, (row, role) in enumerate(zip(sim, sim_roles, strict=True)):
        if idx not in used_sim:
            rem_sim_rs.setdefault((role, row.symbol), []).append(idx)
    for idx, (row, role) in enumerate(zip(sil, sil_roles, strict=True)):
        if idx not in used_sil:
            rem_sil_rs.setdefault((role, row.symbol), []).append(idx)
    for key in sorted(set(rem_sim_rs) & set(rem_sil_rs)):
        for sim_idx, sil_idx in zip(rem_sim_rs[key], rem_sil_rs[key], strict=False):
            pairs.append((sim_idx, sil_idx))
            used_sim.add(sim_idx)
            used_sil.add(sil_idx)
    # Stage 3: Residual cross-role same-symbol launches in trace order.
    rem_sim_s: dict[str, list[int]] = {}
    rem_sil_s: dict[str, list[int]] = {}
    for idx, row in enumerate(sim):
        if idx not in used_sim:
            rem_sim_s.setdefault(row.symbol, []).append(idx)
    for idx, row in enumerate(sil):
        if idx not in used_sil:
            rem_sil_s.setdefault(row.symbol, []).append(idx)
    for symbol in sorted(set(rem_sim_s) & set(rem_sil_s)):
        for sim_idx, sil_idx in zip(rem_sim_s[symbol], rem_sil_s[symbol], strict=False):
            pairs.append((sim_idx, sil_idx))
    return pairs


def _active_direction_ports(
    shapes: tuple[str, ...] | None,
    dtypes: tuple[str, ...] | None,
    layouts: tuple[str, ...] | None,
) -> tuple[
    tuple[str, ...] | None,
    tuple[str, ...] | None,
    tuple[str, ...] | None,
    tuple[str, ...] | None,
]:
    """Strip unbound CANN optional ABI placeholder ports without cross-channel deletion."""
    if shapes is None and dtypes is None and layouts is None:
        return None, None, None, None
    indices: list[int] = []
    if shapes is not None:
        indices = [idx for idx, tok in enumerate(shapes) if tok.strip().lower() not in _EMPTY_PORT_TOKENS]
        if not indices and dtypes is not None:
            indices = [idx for idx, tok in enumerate(dtypes) if tok.strip().lower() not in _EMPTY_PORT_TOKENS]
    elif dtypes is not None:
        indices = [idx for idx, tok in enumerate(dtypes) if tok.strip().lower() not in _EMPTY_PORT_TOKENS]
    elif layouts is not None:
        indices = [idx for idx, tok in enumerate(layouts) if tok.strip().lower() not in _EMPTY_PORT_TOKENS]
    act_shapes = tuple(shapes[idx] for idx in indices if idx < len(shapes)) if shapes is not None else None
    act_dtypes = tuple(dtypes[idx] for idx in indices if idx < len(dtypes)) if dtypes is not None else None
    act_raw_layouts = (
        tuple(_raw_layout_token(layouts[idx]) for idx in indices if idx < len(layouts))
        if layouts is not None
        else None
    )
    act_layouts = (
        tuple(_cann_layout_family(tok) for tok in act_raw_layouts)
        if act_raw_layouts is not None
        else None
    )
    return act_shapes, act_dtypes, act_layouts, act_raw_layouts


def _comparable_layout_ports(
    sim_ly: tuple[str, ...] | None,
    obs_ly: tuple[str, ...] | None,
    sim_raw: tuple[str, ...] | None,
    obs_raw: tuple[str, ...] | None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None:
    if sim_ly is None or obs_ly is None:
        return None
    s_raws = sim_raw if sim_raw is not None else sim_ly
    o_raws = obs_raw if obs_raw is not None else obs_ly
    quads = [
        (s_tok, o_tok, s_r, o_r)
        for s_tok, o_tok, s_r, o_r in zip(sim_ly, obs_ly, s_raws, o_raws, strict=False)
        if s_tok and o_tok
    ]
    if not quads:
        return None
    return (
        tuple(q[0] for q in quads),
        tuple(q[1] for q in quads),
        tuple(q[2] for q in quads),
        tuple(q[3] for q in quads),
    )


def _primary_matches(left: tuple[str, ...] | None, right: tuple[str, ...] | None) -> bool:
    if left is None or right is None:
        return True
    if not left and not right:
        return True
    return bool(left) and bool(right) and left[0] == right[0]


def _primary_at_matches(
    left: tuple[str, ...] | None,
    left_idx: int,
    right: tuple[str, ...] | None,
    right_idx: int,
) -> bool:
    if left is None or right is None:
        return True
    if not left and not right:
        return True
    return left_idx < len(left) and right_idx < len(right) and left[left_idx] == right[right_idx]


def _format_primary_pair(
    in_vals: tuple[str, ...] | None,
    out_vals: tuple[str, ...] | None,
    *,
    in_idx: int = 0,
) -> str:
    in_tok = in_vals[in_idx] if in_vals is not None and in_idx < len(in_vals) else "-"
    out_tok = out_vals[0] if out_vals else "-"
    return f"in={in_tok}|out={out_tok}"


def _format_tuple_pair(in_vals: tuple[str, ...] | None, out_vals: tuple[str, ...] | None) -> str:
    in_tok = ";".join(in_vals) if in_vals is not None else "-"
    out_tok = ";".join(out_vals) if out_vals is not None else "-"
    return f"in={in_tok}|out={out_tok}"


def _format_layout_diag_pair(
    in_fam: tuple[str, ...] | None,
    out_fam: tuple[str, ...] | None,
    in_raw: tuple[str, ...] | None,
    out_raw: tuple[str, ...] | None,
) -> str:
    def _fmt(fams: tuple[str, ...] | None, raws: tuple[str, ...] | None) -> str:
        if fams is None:
            return "-"
        if raws is None:
            return ";".join(fams)
        return ";".join(r if r == f else f"{f}({r})" for f, r in zip(fams, raws, strict=True))
    return f"in={_fmt(in_fam, in_raw)}|out={_fmt(out_fam, out_raw)}"


def compare_launches_v2(
    predicted: Sequence[Launch | str], observed: Sequence[Launch | str],
) -> StructuralMetricsV2:
    """Compute pure structural/ABI/stream/fork-join/shape/dtype/layout metrics V2 (zero timings)."""
    if (
        not isinstance(predicted, Sequence)
        or not isinstance(observed, Sequence)
        or isinstance(predicted, (str, bytes))
        or isinstance(observed, (str, bytes))
    ):
        raise TypeError("ordered launch sequences required")
    sim = tuple(_normalize_launch(row) for row in predicted)
    sil = tuple(_normalize_launch(row) for row in observed)
    sim_syms = tuple(row.symbol for row in sim)
    sil_syms = tuple(row.symbol for row in sil)
    sim_counts, sil_counts = Counter(sim_syms), Counter(sil_syms)
    matched_count = (sim_counts & sil_counts).total()
    missing_counter = sil_counts - sim_counts
    unexpected_counter = sim_counts - sil_counts
    missing_count = missing_counter.total()
    unexpected_count = unexpected_counter.total()
    sym_prec, sym_rec, sym_f1 = _precision_recall_f1(matched_count, len(sim), len(sil))
    denom = max(len(sim), len(sil))
    sym_overlap = matched_count / denom if denom else 1.0

    # Dimension 1: Core vs Graph-Hygiene split (exact partition: core + hygiene == total).
    core_sim_c = Counter({s: c for s, c in sim_counts.items() if s not in _GRAPH_HYGIENE_OPS})
    core_obs_c = Counter({s: c for s, c in sil_counts.items() if s not in _GRAPH_HYGIENE_OPS})
    hyg_sim_c = Counter({s: c for s, c in sim_counts.items() if s in _GRAPH_HYGIENE_OPS})
    hyg_obs_c = Counter({s: c for s, c in sil_counts.items() if s in _GRAPH_HYGIENE_OPS})
    core_matched = (core_sim_c & core_obs_c).total()
    core_missing = core_obs_c - core_sim_c
    core_unexpected = core_sim_c - core_obs_c
    hyg_matched = (hyg_sim_c & hyg_obs_c).total()
    hyg_missing = hyg_obs_c - hyg_sim_c
    hyg_unexpected = hyg_sim_c - hyg_obs_c
    core_prec, core_rec, core_f1 = _precision_recall_f1(core_matched, core_sim_c.total(), core_obs_c.total())
    hyg_miss_kind: HygieneCategoryCounts = {"dtype": 0, "layout": 0, "shape": 0}
    hyg_unexp_kind: HygieneCategoryCounts = {"dtype": 0, "layout": 0, "shape": 0}
    for sym, cnt in hyg_missing.items():
        kind = _hygiene_kind(sym)
        if kind is not None:
            hyg_miss_kind[kind] += cnt
    for sym, cnt in hyg_unexpected.items():
        kind = _hygiene_kind(sym)
        if kind is not None:
            hyg_unexp_kind[kind] += cnt

    # Dimension 2: Stream-aware ordering + Fork/Join Boundary Alignment.
    obs_has_streams = any(row.stream is not None for row in sil)
    sim_has_streams = any(row.stream is not None for row in sim)
    stream_available = obs_has_streams and sim_has_streams
    role_lcs_global: dict[str, list[tuple[int, int]]] = {}
    per_stream_roles: dict[str, StreamRoleSummary] = {}
    if not stream_available:
        stream_mode = (
            "unlabeled"
            if not obs_has_streams and not sim_has_streams
            else ("obs_unlabeled" if not obs_has_streams else "sim_unlabeled")
        )
        sim_roles = tuple("unlabeled" for _ in sim)
        sil_roles = tuple("unlabeled" for _ in sil)
        role_lcs_global["unlabeled"] = _symbol_lcs_pairs(sim_syms, sil_syms)
        per_stream_lcs: int | None = None
        per_stream_lcs_ratio: float | None = None
        per_stream_lcs_over_obs: float | None = None
        fj_mode: ForkJoinMode = "stream_unlabeled"
        fj_total = fj_aligned = fj_exact = fj_fork_ok = fj_join_ok = fj_hw_ov_verified = 0
        fork_slacks: list[int] = []
        join_slacks: list[int] = []
        fj_mismatches: list[ForkJoinMismatch] = []
    else:
        sim_roles = _assign_stream_roles(sim)
        sil_roles = _assign_stream_roles(sil)
        all_roles = sorted(set(sim_roles) | set(sil_roles))
        role_lcs_local: dict[str, list[tuple[int, int]]] = {}
        for role in all_roles:
            s_idx = [i for i, r in enumerate(sim_roles) if r == role]
            o_idx = [j for j, r in enumerate(sil_roles) if r == role]
            local_pairs = _symbol_lcs_pairs([sim[i].symbol for i in s_idx], [sil[j].symbol for j in o_idx])
            role_lcs_local[role] = local_pairs
            role_lcs_global[role] = [(s_idx[a], o_idx[b]) for a, b in local_pairs]
            r_denom = max(len(s_idx), len(o_idx))
            per_stream_roles[role] = {
                "sim_count": len(s_idx),
                "obs_count": len(o_idx),
                "lcs_length": len(local_pairs),
                "lcs_ratio": len(local_pairs) / r_denom if r_denom else 1.0,
            }
        per_stream_lcs = sum(len(pairs) for pairs in role_lcs_global.values())
        per_stream_lcs_ratio = per_stream_lcs / denom if denom else 1.0
        per_stream_lcs_over_obs = per_stream_lcs / len(sil) if sil else None

        sil_p_globals, _, _, _ = _primary_maps(sil, sil_roles)
        sim_has_events = any(row.signal_events or row.wait_events for row in sim)
        obs_has_events = any(row.signal_events or row.wait_events for row in sil)
        sim_regions = _extract_explicit_regions(sim, sim_roles) if sim_has_events else _extract_unannotated_regions(sim, sim_roles)
        obs_regions = _extract_explicit_regions(sil, sil_roles) if obs_has_events else _extract_unannotated_regions(sil, sil_roles)
        stream_mode = "multi_stream" if (sim_regions or obs_regions) else "single_stream"
        primary_pairs: list[tuple[int, int]] = []
        if "compute_primary" in role_lcs_local:
            primary_pairs = role_lcs_local["compute_primary"]
        if not sim_regions and not obs_regions:
            fj_mode = "single_stream"
            fj_total = fj_aligned = fj_exact = fj_fork_ok = fj_join_ok = fj_hw_ov_verified = 0
            fork_slacks, join_slacks, fj_mismatches = [], [], []
        elif sim_has_events and obs_has_events:
            fj_mode = "explicit_event"
            (fj_total, fj_aligned, fj_exact, fj_fork_ok, fj_join_ok, fj_hw_ov_verified, fork_slacks, join_slacks, fj_mismatches) = (
                _align_symmetric_regions(sim_regions, obs_regions, set(primary_pairs), sil, sil_p_globals)
            )
        elif sim_has_events or obs_has_events:
            fj_mode = "asymmetric_causal"
            if sim_has_events:
                ev_to_un_p = dict(primary_pairs)
                ev_to_un_s = {role: dict(pairs) for role, pairs in role_lcs_global.items()}
                (fj_total, fj_aligned, fj_exact, fj_fork_ok, fj_join_ok, fj_hw_ov_verified, fork_slacks, join_slacks, fj_mismatches) = (
                    _align_asymmetric_regions(
                        sim_regions, sil, sil_roles, obs_regions, ev_to_un_p, ev_to_un_s,
                        sil, sil_p_globals, ev_is_sim=True,
                    )
                )
            else:
                ev_to_un_p = {o_p: s_p for s_p, o_p in primary_pairs}
                ev_to_un_s = {
                    role: {o_i: s_i for s_i, o_i in pairs} for role, pairs in role_lcs_global.items()
                }
                (fj_total, fj_aligned, fj_exact, fj_fork_ok, fj_join_ok, fj_hw_ov_verified, fork_slacks, join_slacks, fj_mismatches) = (
                    _align_asymmetric_regions(
                        obs_regions, sim, sim_roles, sim_regions, ev_to_un_p, ev_to_un_s,
                        sil, sil_p_globals, ev_is_sim=False,
                    )
                )
        else:
            fj_mode = "unannotated_bracket"
            (fj_total, fj_aligned, fj_exact, fj_fork_ok, fj_join_ok, fj_hw_ov_verified, fork_slacks, join_slacks, fj_mismatches) = (
                _align_symmetric_regions(sim_regions, obs_regions, set(primary_pairs), sil, sil_p_globals)
            )

    # Dimension 3: Independent Redline Accuracies via 3-stage deterministic pairing.
    obs_capture_modes = _resolve_observed_capture_modes(sil)
    matched_pairs = _pair_matched_launches(sim, sil, sim_roles, sil_roles, role_lcs_global)
    shape_compared = shape_exact = primary_shape_ok = port_arity_ok = 0
    dtype_compared = dtype_exact = primary_dtype_ok = 0
    layout_compared = layout_exact = primary_layout_ok = 0
    core_type_compared = core_type_matched = 0
    capture_mode_compared = capture_mode_matched = 0
    primary_shape_diffs: Counter[tuple[str, str, str]] = Counter()
    port_arity_diffs: Counter[tuple[str, str, str]] = Counter()
    primary_dtype_diffs: Counter[tuple[str, str, str]] = Counter()
    full_dtype_diffs: Counter[tuple[str, str, str]] = Counter()
    layout_diffs: Counter[tuple[str, str, str]] = Counter()
    core_type_diffs: Counter[tuple[str, str, str]] = Counter()
    capture_mode_diffs: Counter[tuple[str, str, str]] = Counter()

    for sim_idx, sil_idx in matched_pairs:
        s_row, o_row = sim[sim_idx], sil[sil_idx]
        s_in_sh, s_in_dt, s_in_ly, s_in_ly_raw = _active_direction_ports(
            s_row.input_shapes, s_row.input_dtypes, s_row.input_layouts,
        )
        s_out_sh, s_out_dt, s_out_ly, s_out_ly_raw = _active_direction_ports(
            s_row.output_shapes, s_row.output_dtypes, s_row.output_layouts,
        )
        o_in_sh, o_in_dt, o_in_ly, o_in_ly_raw = _active_direction_ports(
            o_row.input_shapes, o_row.input_dtypes, o_row.input_layouts,
        )
        o_out_sh, o_out_dt, o_out_ly, o_out_ly_raw = _active_direction_ports(
            o_row.output_shapes, o_row.output_dtypes, o_row.output_layouts,
        )
        s_in_idx = _primary_input_index(s_row.symbol, s_in_sh, s_in_dt)
        o_in_idx = _primary_input_index(o_row.symbol, o_in_sh, o_in_dt)

        in_sh_cmp = s_in_sh is not None and o_in_sh is not None
        out_sh_cmp = s_out_sh is not None and o_out_sh is not None
        if in_sh_cmp or out_sh_cmp:
            shape_compared += 1
            if (not in_sh_cmp or s_in_sh == o_in_sh) and (not out_sh_cmp or s_out_sh == o_out_sh):
                shape_exact += 1
            if _primary_at_matches(s_in_sh, s_in_idx, o_in_sh, o_in_idx) and _primary_matches(s_out_sh, o_out_sh):
                primary_shape_ok += 1
            else:
                primary_shape_diffs[(
                    s_row.symbol,
                    _format_primary_pair(o_in_sh if in_sh_cmp else None, o_out_sh if out_sh_cmp else None, in_idx=o_in_idx),
                    _format_primary_pair(s_in_sh if in_sh_cmp else None, s_out_sh if out_sh_cmp else None, in_idx=s_in_idx),
                )] += 1
            in_ar_ok = not in_sh_cmp or len(s_in_sh or ()) == len(o_in_sh or ())
            out_ar_ok = not out_sh_cmp or len(s_out_sh or ()) == len(o_out_sh or ())
            if in_ar_ok and out_ar_ok:
                port_arity_ok += 1
            else:
                o_ar = f"in={len(o_in_sh) if in_sh_cmp and o_in_sh is not None else '-'},out={len(o_out_sh) if out_sh_cmp and o_out_sh is not None else '-'}"
                s_ar = f"in={len(s_in_sh) if in_sh_cmp and s_in_sh is not None else '-'},out={len(s_out_sh) if out_sh_cmp and s_out_sh is not None else '-'}"
                port_arity_diffs[(s_row.symbol, o_ar, s_ar)] += 1

        in_dt_cmp = s_in_dt is not None and o_in_dt is not None
        out_dt_cmp = s_out_dt is not None and o_out_dt is not None
        if in_dt_cmp or out_dt_cmp:
            dtype_compared += 1
            if (not in_dt_cmp or s_in_dt == o_in_dt) and (not out_dt_cmp or s_out_dt == o_out_dt):
                dtype_exact += 1
            else:
                full_dtype_diffs[(
                    s_row.symbol,
                    _format_tuple_pair(o_in_dt if in_dt_cmp else None, o_out_dt if out_dt_cmp else None),
                    _format_tuple_pair(s_in_dt if in_dt_cmp else None, s_out_dt if out_dt_cmp else None),
                )] += 1
            if _primary_at_matches(s_in_dt, s_in_idx, o_in_dt, o_in_idx) and _primary_matches(s_out_dt, o_out_dt):
                primary_dtype_ok += 1
            else:
                primary_dtype_diffs[(
                    s_row.symbol,
                    _format_primary_pair(o_in_dt if in_dt_cmp else None, o_out_dt if out_dt_cmp else None, in_idx=o_in_idx),
                    _format_primary_pair(s_in_dt if in_dt_cmp else None, s_out_dt if out_dt_cmp else None, in_idx=s_in_idx),
                )] += 1

        in_ly_quad = _comparable_layout_ports(s_in_ly, o_in_ly, s_in_ly_raw, o_in_ly_raw)
        out_ly_quad = _comparable_layout_ports(s_out_ly, o_out_ly, s_out_ly_raw, o_out_ly_raw)
        if in_ly_quad is not None or out_ly_quad is not None:
            layout_compared += 1
            s_in_lc, o_in_lc, s_in_rc, o_in_rc = in_ly_quad if in_ly_quad is not None else (None, None, None, None)
            s_out_lc, o_out_lc, s_out_rc, o_out_rc = out_ly_quad if out_ly_quad is not None else (None, None, None, None)
            if (in_ly_quad is None or s_in_lc == o_in_lc) and (out_ly_quad is None or s_out_lc == o_out_lc):
                layout_exact += 1
            else:
                layout_diffs[(
                    s_row.symbol,
                    _format_layout_diag_pair(o_in_lc, o_out_lc, o_in_rc, o_out_rc),
                    _format_layout_diag_pair(s_in_lc, s_out_lc, s_in_rc, s_out_rc),
                )] += 1
            s_in_p = s_in_ly[s_in_idx] if s_in_ly is not None and s_in_idx < len(s_in_ly) and s_in_ly[s_in_idx] else None
            o_in_p = o_in_ly[o_in_idx] if o_in_ly is not None and o_in_idx < len(o_in_ly) and o_in_ly[o_in_idx] else None
            prim_in_ly_ok = (
                s_in_p == o_in_p
                if s_in_p is not None and o_in_p is not None
                else _primary_matches(s_in_lc, o_in_lc)
            )
            s_out_p = s_out_ly[0] if s_out_ly and s_out_ly[0] else None
            o_out_p = o_out_ly[0] if o_out_ly and o_out_ly[0] else None
            prim_out_ly_ok = (
                s_out_p == o_out_p
                if s_out_p is not None and o_out_p is not None
                else _primary_matches(s_out_lc, o_out_lc)
            )
            if prim_in_ly_ok and prim_out_ly_ok:
                primary_layout_ok += 1

        s_ct = _normalize_core_type(s_row.core_type, mix_block_num=s_row.mix_block_num)
        o_ct = _normalize_core_type(o_row.core_type, mix_block_num=o_row.mix_block_num)
        if s_ct is not None and o_ct is not None:
            core_type_compared += 1
            if s_ct == o_ct:
                core_type_matched += 1
            else:
                core_type_diffs[(
                    s_row.symbol,
                    _format_core_type_diag(o_row.core_type, o_ct, o_row.mix_block_num),
                    _format_core_type_diag(s_row.core_type, s_ct, s_row.mix_block_num),
                )] += 1

        s_cap = _normalize_capture_mode(s_row.capture_mode)
        o_cap = obs_capture_modes[sil_idx]
        if s_cap is not None and o_cap is not None:
            capture_mode_compared += 1
            if s_cap == o_cap:
                capture_mode_matched += 1
            else:
                s_raw_cap = (s_row.capture_mode or s_cap).strip()
                capture_mode_diffs[(s_row.symbol, o_cap, s_raw_cap)] += 1

    layout_oracle_available = any(
        row.input_layouts is not None or row.output_layouts is not None for row in sil
    )
    core_type_oracle_available = any(
        _normalize_core_type(row.core_type, mix_block_num=row.mix_block_num) is not None for row in sil
    )
    capture_mode_oracle_available = any(mode is not None for mode in obs_capture_modes)
    hw_overlap_oracle_available = any(
        row.concurrent_other_stream is not None or row.overlap_ord_span is not None for row in sil
    )
    obs_hw_concurrent_op_count = sum(1 for row in sil if row.concurrent_other_stream is True)
    obs_unlabeled_stream_hw_concurrent = sum(
        1 for row in sil if row.stream is None and row.concurrent_other_stream is True
    )
    fj_hw_ov_ratio = (
        fj_hw_ov_verified / fj_aligned
        if hw_overlap_oracle_available and fj_aligned > 0
        else None
    )
    sim_layout_dist: Counter[str] = Counter()
    for row in sim:
        for layouts in (row.input_layouts, row.output_layouts):
            if layouts is not None:
                for tok in layouts:
                    if tok:
                        sim_layout_dist[tok] += 1
    proxy_obs = Counter({s: c for s, c in sil_counts.items() if s in _LAYOUT_PROXY_OPS})
    proxy_sim = Counter({s: c for s, c in sim_counts.items() if s in _LAYOUT_PROXY_OPS})
    proxy_miss = proxy_obs - proxy_sim
    proxy_unexp = proxy_sim - proxy_obs
    layout_proxy: LayoutHygieneProxy = {
        "obs_count": proxy_obs.total(),
        "sim_count": proxy_sim.total(),
        "missing_count": proxy_miss.total(),
        "unexpected_count": proxy_unexp.total(),
        "missing_by_op": dict(proxy_miss.most_common(_TOP_DIAGNOSTIC_LIMIT)),
        "unexpected_by_op": dict(proxy_unexp.most_common(_TOP_DIAGNOSTIC_LIMIT)),
    }

    return {
        "predicted_launches": len(sim),
        "observed_launches": len(sil),
        "matched_symbol_count": matched_count,
        "missing_count": missing_count,
        "unexpected_count": unexpected_count,
        "missing_rate": missing_count / len(sil) if sil else 0.0,
        "unexpected_rate": unexpected_count / len(sim) if sim else 0.0,
        "sym_precision": sym_prec,
        "sym_recall": sym_rec,
        "sym_f1": sym_f1,
        "sym_overlap_ratio": sym_overlap,
        "matched_abi_acc": sym_f1,
        "core_obs_count": core_obs_c.total(),
        "core_sim_count": core_sim_c.total(),
        "core_matched_count": core_matched,
        "core_missing_count": core_missing.total(),
        "core_unexpected_count": core_unexpected.total(),
        "core_sym_precision": core_prec,
        "core_sym_recall": core_rec,
        "core_sym_f1": core_f1,
        "hygiene_obs_count": hyg_obs_c.total(),
        "hygiene_sim_count": hyg_sim_c.total(),
        "hygiene_matched_count": hyg_matched,
        "hygiene_missing_count": hyg_missing.total(),
        "hygiene_unexpected_count": hyg_unexpected.total(),
        "hygiene_missing_by_kind": hyg_miss_kind,
        "hygiene_unexpected_by_kind": hyg_unexp_kind,
        "top_core_missing": core_missing.most_common(_TOP_DIAGNOSTIC_LIMIT),
        "top_core_unexpected": core_unexpected.most_common(_TOP_DIAGNOSTIC_LIMIT),
        "top_hygiene_missing": hyg_missing.most_common(_TOP_DIAGNOSTIC_LIMIT),
        "top_hygiene_unexpected": hyg_unexpected.most_common(_TOP_DIAGNOSTIC_LIMIT),
        "stream_oracle_available": stream_available,
        "stream_mode": stream_mode,
        "per_stream_sym_lcs": per_stream_lcs,
        "per_stream_sym_lcs_ratio": per_stream_lcs_ratio,
        "per_stream_sym_lcs_over_obs": per_stream_lcs_over_obs,
        "per_stream_roles": per_stream_roles,
        "fork_join_mode": fj_mode,
        "fork_join_total": fj_total,
        "fork_join_aligned": fj_aligned,
        "fork_join_exact_anchor_aligned": fj_exact,
        "fork_aligned_count": fj_fork_ok,
        "join_aligned_count": fj_join_ok,
        "fork_join_boundary_acc": fj_aligned / fj_total if fj_total else None,
        "fork_join_exact_anchor_acc": fj_exact / fj_total if fj_total else None,
        "mean_fork_slack": sum(fork_slacks) / len(fork_slacks) if fork_slacks else None,
        "mean_join_slack": sum(join_slacks) / len(join_slacks) if join_slacks else None,
        "fork_slack_sum": sum(fork_slacks),
        "join_slack_sum": sum(join_slacks),
        "fork_slack_count": len(fork_slacks),
        "fork_join_mismatches": fj_mismatches,
        "shape_compared_count": shape_compared,
        "shape_exact_matched_count": shape_exact,
        "primary_shape_matched_count": primary_shape_ok,
        "port_arity_matched_count": port_arity_ok,
        "matched_shape_acc": shape_exact / shape_compared if shape_compared else None,
        "matched_primary_shape_acc": primary_shape_ok / shape_compared if shape_compared else None,
        "matched_port_arity_acc": port_arity_ok / shape_compared if shape_compared else None,
        "top_primary_shape_mismatches": [
            (sym, obs_s, sim_s, cnt) for (sym, obs_s, sim_s), cnt in primary_shape_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
        ],
        "top_port_arity_mismatches": [
            (sym, obs_a, sim_a, cnt) for (sym, obs_a, sim_a), cnt in port_arity_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
        ],
        "dtype_compared_count": dtype_compared,
        "dtype_exact_matched_count": dtype_exact,
        "primary_dtype_matched_count": primary_dtype_ok,
        "matched_dtype_acc": dtype_exact / dtype_compared if dtype_compared else None,
        "matched_primary_dtype_acc": primary_dtype_ok / dtype_compared if dtype_compared else None,
        "top_primary_dtype_mismatches": [
            (sym, obs_d, sim_d, cnt) for (sym, obs_d, sim_d), cnt in primary_dtype_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
        ],
        "top_full_dtype_mismatches": [
            (sym, obs_d, sim_d, cnt) for (sym, obs_d, sim_d), cnt in full_dtype_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
        ],
        "layout_oracle_available": layout_oracle_available,
        "layout_compared_count": layout_compared,
        "layout_exact_matched_count": layout_exact,
        "primary_layout_matched_count": primary_layout_ok,
        "matched_layout_acc": layout_exact / layout_compared if layout_compared else None,
        "matched_primary_layout_acc": primary_layout_ok / layout_compared if layout_compared else None,
        "top_layout_mismatches": [
            (sym, obs_l, sim_l, cnt) for (sym, obs_l, sim_l), cnt in layout_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
        ],
        "sim_layout_distribution": dict(sim_layout_dist.most_common()),
        "layout_hygiene_proxy": layout_proxy,
        "core_type_oracle_available": core_type_oracle_available,
        "core_type_compared_count": core_type_compared,
        "core_type_matched_count": core_type_matched,
        "matched_core_type_acc": core_type_matched / core_type_compared if core_type_compared else None,
        "top_core_type_mismatches": [
            (sym, obs_c, sim_c, cnt) for (sym, obs_c, sim_c), cnt in core_type_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
        ],
        "capture_mode_oracle_available": capture_mode_oracle_available,
        "capture_mode_compared_count": capture_mode_compared,
        "capture_mode_matched_count": capture_mode_matched,
        "matched_capture_mode_acc": capture_mode_matched / capture_mode_compared if capture_mode_compared else None,
        "top_capture_mode_mismatches": [
            (sym, obs_m, sim_m, cnt) for (sym, obs_m, sim_m), cnt in capture_mode_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
        ],
        "hw_overlap_oracle_available": hw_overlap_oracle_available,
        "obs_hw_concurrent_op_count": obs_hw_concurrent_op_count,
        "obs_unlabeled_stream_hw_concurrent_op_count": obs_unlabeled_stream_hw_concurrent,
        "obs_unlabeled_stream_hw_overlap_detected": obs_unlabeled_stream_hw_concurrent > 0,
        "fork_join_hw_overlap_verified_count": fj_hw_ov_verified if hw_overlap_oracle_available else 0,
        "fork_join_hw_overlap_verified_ratio": fj_hw_ov_ratio,
    }


def aggregate_metrics_v2(items: Sequence[StructuralMetricsV2]) -> dict[str, object]:
    """Micro-average pure structural V2 metrics across a suite (honest None when coverage is 0)."""
    if not items:
        return {"count": 0}
    sim_tot = sum(item["predicted_launches"] for item in items)
    obs_tot = sum(item["observed_launches"] for item in items)
    matched_tot = sum(item["matched_symbol_count"] for item in items)
    missing_tot = sum(item["missing_count"] for item in items)
    unexp_tot = sum(item["unexpected_count"] for item in items)
    sym_prec, sym_rec, sym_f1 = _precision_recall_f1(matched_tot, sim_tot, obs_tot)
    denom = max(sim_tot, obs_tot)

    core_obs = sum(item["core_obs_count"] for item in items)
    core_sim = sum(item["core_sim_count"] for item in items)
    core_matched = sum(item["core_matched_count"] for item in items)
    core_miss_tot = sum(item["core_missing_count"] for item in items)
    core_unexp_tot = sum(item["core_unexpected_count"] for item in items)
    core_prec, core_rec, core_f1 = _precision_recall_f1(core_matched, core_sim, core_obs)

    hyg_obs = sum(item["hygiene_obs_count"] for item in items)
    hyg_sim = sum(item["hygiene_sim_count"] for item in items)
    hyg_matched = sum(item["hygiene_matched_count"] for item in items)
    hyg_miss_tot = sum(item["hygiene_missing_count"] for item in items)
    hyg_unexp_tot = sum(item["hygiene_unexpected_count"] for item in items)
    hyg_miss_kind: HygieneCategoryCounts = {
        "dtype": sum(item["hygiene_missing_by_kind"]["dtype"] for item in items),
        "layout": sum(item["hygiene_missing_by_kind"]["layout"] for item in items),
        "shape": sum(item["hygiene_missing_by_kind"]["shape"] for item in items),
    }
    hyg_unexp_kind: HygieneCategoryCounts = {
        "dtype": sum(item["hygiene_unexpected_by_kind"]["dtype"] for item in items),
        "layout": sum(item["hygiene_unexpected_by_kind"]["layout"] for item in items),
        "shape": sum(item["hygiene_unexpected_by_kind"]["shape"] for item in items),
    }

    stream_items = [item for item in items if item["stream_oracle_available"]]
    if stream_items:
        ps_lcs = sum(item["per_stream_sym_lcs"] or 0 for item in stream_items)
        ps_obs = sum(item["observed_launches"] for item in stream_items)
        ps_sim = sum(item["predicted_launches"] for item in stream_items)
        ps_denom = max(ps_obs, ps_sim)
        ps_ratio: float | None = round(ps_lcs / ps_denom, 5) if ps_denom else 1.0
        ps_over_obs: float | None = round(ps_lcs / ps_obs, 5) if ps_obs else None
    else:
        ps_lcs = 0
        ps_ratio = None
        ps_over_obs = None

    fj_modes = Counter(item["fork_join_mode"] for item in items)
    fj_tot = sum(item["fork_join_total"] for item in stream_items)
    fj_aligned = sum(item["fork_join_aligned"] for item in stream_items)
    fj_exact = sum(item["fork_join_exact_anchor_aligned"] for item in stream_items)
    fj_fork_ok = sum(item["fork_aligned_count"] for item in stream_items)
    fj_join_ok = sum(item["join_aligned_count"] for item in stream_items)
    fj_slack_cnt = sum(item["fork_slack_count"] for item in stream_items)
    fj_fork_slack = sum(item["fork_slack_sum"] for item in stream_items) / fj_slack_cnt if fj_slack_cnt else None
    fj_join_slack = sum(item["join_slack_sum"] for item in stream_items) / fj_slack_cnt if fj_slack_cnt else None

    sh_cmp = sum(item["shape_compared_count"] for item in items)
    sh_exact = sum(item["shape_exact_matched_count"] for item in items)
    sh_prim = sum(item["primary_shape_matched_count"] for item in items)
    sh_ar = sum(item["port_arity_matched_count"] for item in items)

    dt_cmp = sum(item["dtype_compared_count"] for item in items)
    dt_exact = sum(item["dtype_exact_matched_count"] for item in items)
    dt_prim = sum(item["primary_dtype_matched_count"] for item in items)

    ly_avail = sum(1 for item in items if item["layout_oracle_available"])
    ly_cmp = sum(item["layout_compared_count"] for item in items)
    ly_exact = sum(item["layout_exact_matched_count"] for item in items)
    ly_prim = sum(item["primary_layout_matched_count"] for item in items)

    ct_avail = sum(1 for item in items if item["core_type_oracle_available"])
    ct_cmp = sum(item["core_type_compared_count"] for item in items)
    ct_matched = sum(item["core_type_matched_count"] for item in items)

    cap_avail = sum(1 for item in items if item["capture_mode_oracle_available"])
    cap_cmp = sum(item["capture_mode_compared_count"] for item in items)
    cap_matched = sum(item["capture_mode_matched_count"] for item in items)

    hw_ov_items = [item for item in items if item["hw_overlap_oracle_available"]]
    hw_ov_avail = len(hw_ov_items)
    hw_ov_obs_conc = sum(item["obs_hw_concurrent_op_count"] for item in hw_ov_items)
    hw_ov_unlab_conc = sum(item["obs_unlabeled_stream_hw_concurrent_op_count"] for item in hw_ov_items)
    hw_ov_unlab_entries = sum(1 for item in hw_ov_items if item["obs_unlabeled_stream_hw_overlap_detected"])
    hw_ov_fj_verified = sum(item["fork_join_hw_overlap_verified_count"] for item in hw_ov_items)
    hw_ov_fj_aligned = sum(
        item["fork_join_aligned"] for item in hw_ov_items if item["stream_oracle_available"]
    )

    top_core_miss: Counter[str] = Counter()
    top_core_unexp: Counter[str] = Counter()
    top_hyg_miss: Counter[str] = Counter()
    top_hyg_unexp: Counter[str] = Counter()
    top_sh_diffs: Counter[tuple[str, str, str]] = Counter()
    top_ar_diffs: Counter[tuple[str, str, str]] = Counter()
    top_dt_diffs: Counter[tuple[str, str, str]] = Counter()
    top_ly_diffs: Counter[tuple[str, str, str]] = Counter()
    top_ct_diffs: Counter[tuple[str, str, str]] = Counter()
    top_cap_diffs: Counter[tuple[str, str, str]] = Counter()
    sim_ly_dist: Counter[str] = Counter()
    proxy_miss_ops: Counter[str] = Counter()
    proxy_unexp_ops: Counter[str] = Counter()
    fj_mismatch_kinds: Counter[str] = Counter()
    for item in items:
        for sym, cnt in item["top_core_missing"]:
            top_core_miss[sym] += cnt
        for sym, cnt in item["top_core_unexpected"]:
            top_core_unexp[sym] += cnt
        for sym, cnt in item["top_hygiene_missing"]:
            top_hyg_miss[sym] += cnt
        for sym, cnt in item["top_hygiene_unexpected"]:
            top_hyg_unexp[sym] += cnt
        for sym, obs_v, sim_v, cnt in item["top_primary_shape_mismatches"]:
            top_sh_diffs[(sym, obs_v, sim_v)] += cnt
        for sym, obs_v, sim_v, cnt in item["top_port_arity_mismatches"]:
            top_ar_diffs[(sym, obs_v, sim_v)] += cnt
        for sym, obs_v, sim_v, cnt in item["top_primary_dtype_mismatches"]:
            top_dt_diffs[(sym, obs_v, sim_v)] += cnt
        for sym, obs_v, sim_v, cnt in item["top_layout_mismatches"]:
            top_ly_diffs[(sym, obs_v, sim_v)] += cnt
        for sym, obs_v, sim_v, cnt in item["top_core_type_mismatches"]:
            top_ct_diffs[(sym, obs_v, sim_v)] += cnt
        for sym, obs_v, sim_v, cnt in item["top_capture_mode_mismatches"]:
            top_cap_diffs[(sym, obs_v, sim_v)] += cnt
        sim_ly_dist.update(item["sim_layout_distribution"])
        proxy_miss_ops.update(item["layout_hygiene_proxy"]["missing_by_op"])
        proxy_unexp_ops.update(item["layout_hygiene_proxy"]["unexpected_by_op"])
        for mm in item["fork_join_mismatches"]:
            fj_mismatch_kinds[mm["kind"]] += 1

    return {
        "count": len(items),
        "observed_launches": obs_tot,
        "simulated_launches": sim_tot,
        "matched_symbols": matched_tot,
        "missing_count": missing_tot,
        "unexpected_count": unexp_tot,
        "missing_rate": round(missing_tot / obs_tot, 5) if obs_tot else 0.0,
        "unexpected_rate": round(unexp_tot / sim_tot, 5) if sim_tot else 0.0,
        "sym_precision": round(sym_prec, 5),
        "sym_recall": round(sym_rec, 5),
        "sym_f1": round(sym_f1, 5),
        "sym_overlap_ratio": round(matched_tot / denom, 5) if denom else 1.0,
        "matched_abi_acc": round(sym_f1, 5),
        "median_sym_f1": round(statistics.median(item["sym_f1"] for item in items), 5),
        "core": {
            "obs": core_obs, "sim": core_sim, "matched": core_matched,
            "missing": core_miss_tot, "unexpected": core_unexp_tot,
            "precision": round(core_prec, 5), "recall": round(core_rec, 5), "f1": round(core_f1, 5),
            "top_missing": top_core_miss.most_common(_TOP_DIAGNOSTIC_LIMIT),
            "top_unexpected": top_core_unexp.most_common(_TOP_DIAGNOSTIC_LIMIT),
        },
        "hygiene": {
            "obs": hyg_obs, "sim": hyg_sim, "matched": hyg_matched,
            "missing": hyg_miss_tot, "unexpected": hyg_unexp_tot,
            "missing_by_kind": hyg_miss_kind, "unexpected_by_kind": hyg_unexp_kind,
            "top_missing": top_hyg_miss.most_common(_TOP_DIAGNOSTIC_LIMIT),
            "top_unexpected": top_hyg_unexp.most_common(_TOP_DIAGNOSTIC_LIMIT),
        },
        "stream": {
            "oracle_labeled_entries": len(stream_items),
            "total_entries": len(items),
            "per_stream_sym_lcs": ps_lcs if stream_items else None,
            "per_stream_sym_lcs_ratio": ps_ratio,
            "per_stream_sym_lcs_over_obs": ps_over_obs,
            "fork_join_modes": dict(fj_modes),
            "fork_join_total": fj_tot,
            "fork_join_aligned": fj_aligned,
            "fork_join_exact_anchor_aligned": fj_exact,
            "fork_aligned_count": fj_fork_ok,
            "join_aligned_count": fj_join_ok,
            "fork_join_boundary_acc": round(fj_aligned / fj_tot, 5) if fj_tot else None,
            "fork_join_exact_anchor_acc": round(fj_exact / fj_tot, 5) if fj_tot else None,
            "mean_fork_slack": round(fj_fork_slack, 3) if fj_fork_slack is not None else None,
            "mean_join_slack": round(fj_join_slack, 3) if fj_join_slack is not None else None,
            "fork_join_mismatch_kinds": dict(fj_mismatch_kinds.most_common()),
        },
        "shape": {
            "compared": sh_cmp,
            "matched_shape_acc": round(sh_exact / sh_cmp, 5) if sh_cmp else None,
            "matched_primary_shape_acc": round(sh_prim / sh_cmp, 5) if sh_cmp else None,
            "matched_port_arity_acc": round(sh_ar / sh_cmp, 5) if sh_cmp else None,
            "top_primary_mismatches": [
                (sym, obs_v, sim_v, cnt) for (sym, obs_v, sim_v), cnt in top_sh_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
            ],
            "top_port_arity_mismatches": [
                (sym, obs_v, sim_v, cnt) for (sym, obs_v, sim_v), cnt in top_ar_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
            ],
        },
        "dtype": {
            "compared": dt_cmp,
            "matched_dtype_acc": round(dt_exact / dt_cmp, 5) if dt_cmp else None,
            "matched_primary_dtype_acc": round(dt_prim / dt_cmp, 5) if dt_cmp else None,
            "top_primary_mismatches": [
                (sym, obs_v, sim_v, cnt) for (sym, obs_v, sim_v), cnt in top_dt_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
            ],
        },
        "layout": {
            "oracle_available_entries": ly_avail,
            "total_entries": len(items),
            "compared": ly_cmp,
            "matched_layout_acc": round(ly_exact / ly_cmp, 5) if ly_cmp else None,
            "matched_primary_layout_acc": round(ly_prim / ly_cmp, 5) if ly_cmp else None,
            "top_mismatches": [
                (sym, obs_v, sim_v, cnt) for (sym, obs_v, sim_v), cnt in top_ly_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
            ],
            "sim_layout_distribution": dict(sim_ly_dist.most_common()),
            "hygiene_proxy": {
                "obs_count": sum(item["layout_hygiene_proxy"]["obs_count"] for item in items),
                "sim_count": sum(item["layout_hygiene_proxy"]["sim_count"] for item in items),
                "missing_count": sum(item["layout_hygiene_proxy"]["missing_count"] for item in items),
                "unexpected_count": sum(item["layout_hygiene_proxy"]["unexpected_count"] for item in items),
                "missing_by_op": dict(proxy_miss_ops.most_common(_TOP_DIAGNOSTIC_LIMIT)),
                "unexpected_by_op": dict(proxy_unexp_ops.most_common(_TOP_DIAGNOSTIC_LIMIT)),
            },
        },
        "core_type": {
            "oracle_available_entries": ct_avail,
            "total_entries": len(items),
            "compared": ct_cmp,
            "matched": ct_matched,
            "matched_core_type_acc": round(ct_matched / ct_cmp, 5) if ct_cmp else None,
            "top_mismatches": [
                (sym, obs_v, sim_v, cnt) for (sym, obs_v, sim_v), cnt in top_ct_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
            ],
        },
        "capture_mode": {
            "oracle_available_entries": cap_avail,
            "total_entries": len(items),
            "compared": cap_cmp,
            "matched": cap_matched,
            "matched_capture_mode_acc": round(cap_matched / cap_cmp, 5) if cap_cmp else None,
            "top_mismatches": [
                (sym, obs_v, sim_v, cnt) for (sym, obs_v, sim_v), cnt in top_cap_diffs.most_common(_TOP_DIAGNOSTIC_LIMIT)
            ],
        },
        "hw_overlap": {
            "oracle_available_entries": hw_ov_avail,
            "total_entries": len(items),
            "obs_hw_concurrent_op_count": hw_ov_obs_conc,
            "obs_unlabeled_stream_hw_concurrent_op_count": hw_ov_unlab_conc,
            "obs_unlabeled_stream_hw_overlap_entries": hw_ov_unlab_entries,
            "fork_join_hw_overlap_verified_count": hw_ov_fj_verified,
            "fork_join_aligned_with_hw_overlap_oracle": hw_ov_fj_aligned,
            "fork_join_hw_overlap_verified_ratio": (
                round(hw_ov_fj_verified / hw_ov_fj_aligned, 5) if hw_ov_fj_aligned else None
            ),
        },
    }


def reject_prediction_overrides(value: object) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str) and key.startswith("predicted_"):
                raise ValueError(f"caller-supplied prediction is forbidden: {key}")
            reject_prediction_overrides(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_prediction_overrides(item)


def _step_request_from_manifest(step: Mapping[str, object]) -> StepWorkloadRequest:
    phase = str(step.get("phase") or "decode").strip().lower()
    raw_seqs = step.get("sequences")
    if isinstance(raw_seqs, list) and raw_seqs and all(type(item) is int for item in raw_seqs):
        seq_ctxs = tuple(int(item) for item in raw_seqs)
        bs, ctx = len(seq_ctxs), max(seq_ctxs)
    else:
        seq_ctxs = ()
        bs = int(raw_seqs) if isinstance(raw_seqs, int) and not isinstance(raw_seqs, bool) else 1
        ctx_raw = step.get("context")
        ctx = int(ctx_raw) if isinstance(ctx_raw, int) and not isinstance(ctx_raw, bool) else 1024
    tokens_raw = step.get("tokens")
    tokens = int(tokens_raw) if isinstance(tokens_raw, int) and not isinstance(tokens_raw, bool) else 1
    if phase == "prefill":
        prefix_raw = step["prefix_tokens"] if "prefix_tokens" in step else step.get("prefix_len")
        prefix = int(prefix_raw) if isinstance(prefix_raw, int) and not isinstance(prefix_raw, bool) else 0
        prompt_len = max(1, tokens if tokens > 1 else ctx)
        return PrefillRequest(bs=bs, prompt_len=prompt_len, prefix_len=min(prefix, max(0, prompt_len - 1)))
    if phase == "verify":
        prop_raw = step["proposal_tokens"] if "proposal_tokens" in step else max(1, tokens - 1)
        prop = int(prop_raw) if isinstance(prop_raw, int) and not isinstance(prop_raw, bool) else 1
        return VerifyRequest(bs=bs, ctx=ctx, proposal_tokens=prop)
    if phase in {"denoise", "denoise_step"}:
        lat_raw = step["latent_tokens"] if "latent_tokens" in step else max(1, tokens)
        lat = int(lat_raw) if isinstance(lat_raw, int) and not isinstance(lat_raw, bool) else max(1, tokens)
        return DenoiseRequest(bs=bs, latent_tokens=lat)
    if seq_ctxs:
        return DecodeRequest(bs=bs, ctx=ctx, context_lens=seq_ctxs)
    return DecodeRequest(bs=bs, ctx=ctx)


def _launch_inputs_from_options(
    model: str,
    options: Mapping[str, object],
    pin: StackReleasePin | None,
    cann_version: str | None,
) -> tuple[dict[str, object], dict[str, object]]:
    payload: dict[str, object] = {"model": model}
    overrides: dict[str, object] = {}
    parallel: dict[str, object] = {}
    additional: dict[str, object] = {}
    speculative: dict[str, object] = {}
    compilation: dict[str, object] = {}
    workload: dict[str, object] = {}
    expert: dict[str, object] = {}
    if pin is not None:
        payload["stack_pin"] = pin.value
    if cann_version is not None:
        payload["cann_version"] = cann_version
    for axis in ("tp", "dp", "ep", "pp", "pcp", "dcp", "cp", "sp"):
        if axis in options and options[axis] is not None:
            parallel[axis] = options[axis]
    if "pp_layer_partition" in options and options["pp_layer_partition"] is not None:
        overrides["parallel.pp_layer_partition"] = options["pp_layer_partition"]
    for src_key, add_key in (
        ("enable_fused_mc2", "enable_fused_mc2"), ("fused_mc2", "enable_fused_mc2"),
        ("enable_flashcomm1", "enable_flashcomm1"), ("flashcomm1", "enable_flashcomm1"),
        ("enable_force_eplb", "enable_force_eplb"), ("force_eplb", "enable_force_eplb"),
        ("enable_mlapo", "enable_mlapo"), ("mlapo", "enable_mlapo"),
        ("enable_shared_expert_dp", "enable_shared_expert_dp"),
        ("multistream_overlap_shared_expert", "multistream_overlap_shared_expert"),
        ("multistream_shared_expert", "multistream_overlap_shared_expert"),
        ("enable_npugraph_ex", "enable_npugraph_ex"), ("npugraph_ex", "enable_npugraph_ex"),
        ("enable_sfa_dcp_sharded_indexer", "sfa_dcp_sharded_indexer"),
        ("sfa_dcp_sharded_indexer", "sfa_dcp_sharded_indexer"),
        ("scoped_tp_config", "finegrained_tp_config"), ("scoped_tp", "finegrained_tp_config"),
    ):
        if src_key in options and options[src_key] is not None:
            additional[add_key] = options[src_key]
    if "quant" in options and options["quant"] is not None:
        raw_q = options["quant"]
        payload["quantization"] = str(raw_q["name"]) if isinstance(raw_q, Mapping) and "name" in raw_q else str(raw_q)
    for k in ("kv_cache_dtype", "indexer_kv_dtype", "role", "block_size", "max_model_len", "max_num_seqs", "max_num_batched_tokens"):
        if k in options and options[k] is not None:
            payload[k] = options[k]
    if (gm := options.get("graph_capture_mode") or options.get("cudagraph_mode")) is not None:
        compilation["cudagraph_mode"] = str(gm)
    for src_key, spec_key in (
        ("spec_method", "method"), ("mtp_proposal_tokens", "num_speculative_tokens"),
        ("proposal_tokens", "num_speculative_tokens"), ("mtp_acceptance_length", "acceptance_length"),
        ("draft_model", "draft_model"), ("draft_enforce_eager", "draft_enforce_eager"),
        ("recover_ssm", "recover_ssm"),
    ):
        if src_key in options and options[src_key] is not None:
            speculative[spec_key] = options[src_key]
    for wl_key in ("prompt_tokens", "output_tokens", "concurrency", "prefix_tokens"):
        if wl_key in options and options[wl_key] is not None:
            workload[wl_key] = options[wl_key]
    for exp_key in ("layers", "n_routed_experts", "num_experts_per_tok", "promote_dense_to_moe", "language_model_only"):
        if exp_key in options and options[exp_key] is not None:
            expert[exp_key] = options[exp_key]
    if parallel:
        payload["parallel"] = parallel
    if additional:
        payload["additional_config"] = additional
    if speculative:
        payload["speculative_config"] = speculative
    if compilation:
        payload["compilation_config"] = compilation
    if workload:
        payload["workload"] = workload
    if expert:
        overrides["expert"] = expert
    if "serve_argv" in options and options["serve_argv"] is not None:
        payload["serve_argv"] = options["serve_argv"]
    return payload, overrides


def _audit_case(entry: dict, root: Path) -> dict:
    reject_prediction_overrides(entry)
    expected_error = entry.get("expected_error")
    result = {"case_id": entry["case_id"], "family": entry["family"], "negative": expected_error is not None}
    if entry["hardware"] not in STAGE_E_ACTIVE_SKUS:
        raise ValueError(f"{entry['case_id']}: expected a canonical Stage E hardware SKU")
    request = _step_request_from_manifest(entry["step"])
    pin = StackReleasePin(entry["stack_pin"]) if "stack_pin" in entry else None
    version = STAGE_E_OFFICIAL_TRACK_PINS[pin] if pin is not None else None
    try:
        payload, overrides = _launch_inputs_from_options(entry["model"], entry["options"], pin, version)
        spec, launch_receipt = from_launch(
            payload,
            hardware=entry["hardware"],
            overrides=overrides or {},
            admission_tier="structural_probe",
        )
        scenario = resolve_scenario(spec, launch_receipt=launch_receipt)
        resolved_step = resolve_step(scenario, request)
        prediction = predict(resolved_step)
        if prediction.physical_plan is None or prediction.evaluated_origin is None:
            raise ModelingError("launch_parity_requires_native_origin_evaluation")
        plan = prediction.physical_plan
        plan.validate_executable_abis()
        receipt = prediction.evaluated_origin
    except (ModelingError, SimDiagnosticError) as exc:
        diagnostic = str(exc)
        return {**result, "passed": bool(expected_error and expected_error in diagnostic), "diagnostic": diagnostic}
    if expected_error is not None:
        return {**result, "passed": False, "diagnostic": "expected rejection, compiled an executable plan"}
    ranks = {
        rank: compare_launches(plan_launches(plan, receipt, int(rank)), read_device_types(root / path))
        for rank, path in entry["captures"].items()
    }
    return {**result, "ranks": ranks, "passed": all(row["passed"] for row in ranks.values())}


def _validate_manifest(manifest: dict) -> None:
    reject_prediction_overrides(manifest)
    cases = manifest["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("manifest requires a nonempty cases array")
    ids = set()
    for entry in cases:
        for key in ("case_id", "family", "model", "hardware"):
            if not isinstance(entry[key], str) or not entry[key].strip():
                raise ValueError(f"case {key} must be nonempty text")
        case_id = entry["case_id"]
        if case_id in ids:
            raise ValueError(f"duplicate case_id: {case_id}")
        ids.add(case_id)
        if not isinstance(entry["options"], dict) or not isinstance(entry["step"], dict):
            raise ValueError(f"{case_id}: options and step must be objects")
        if "expected_error" in entry:
            if "captures" in entry or not isinstance(entry["expected_error"], str) or not entry["expected_error"].strip():
                raise ValueError(f"{case_id}: negative probes require a nonempty expected_error")
        else:
            captures = entry["captures"]
            if not isinstance(captures, dict) or not captures or any(
                not rank.isascii() or not rank.isdecimal() or str(int(rank)) != rank
                or not isinstance(path, str) or not path.strip() for rank, path in captures.items()
            ):
                raise ValueError(f"{case_id}: captures must map canonical rank IDs to CSV paths")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--require-milestone", action="store_true", help="require seven families and 33 negative probes")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        _validate_manifest(manifest)
        rows = [_audit_case(entry, args.manifest.parent) for entry in manifest["cases"]]
        families = {row["family"] for row in rows if not row["negative"]}
        negatives = sum(row["negative"] for row in rows)
        required = manifest.get("required_families")
        if "required_families" in manifest and (
            not isinstance(required, list) or any(not isinstance(family, str) or not family.strip() for family in required)
        ):
            raise ValueError("required_families must be an array of family names")
        milestone_covered = (
            isinstance(required, list)
            and len(required) == len(set(required)) == _TIER_ONE_FAMILY_COUNT
            and set(required) == families
            and negatives == _NEGATIVE_GOLDEN_COUNT
            and all("stack_pin" in entry for entry in manifest["cases"])
        )
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        parser.error(str(exc))
    passed = all(row["passed"] for row in rows) and (milestone_covered or not args.require_milestone)
    print(json.dumps({
        "passed": passed, "milestone_covered": milestone_covered, "families": sorted(families),
        "negative_probes": negatives, "cases": rows,
    }, sort_keys=True, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
