# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Attach canonical captured ABI invocations to profiler events and trace rows.

[Role]
  Read captured field aliases, build derivation context, and summarize ABI coverage.

[Invariants]
  Captured tensor values pass through to the canonical parser as supplied.
  Each enrichment call derives at most once per exact event signature and
  preserves existing invocations. Repro rows only gain attributes with provenance.

[Timeouts & Locks]
  In-memory operations with no timers or locks.

[Side-Effect Policy]
  Updates only the ABI field of supplied events. Repro enrichment makes a
  copy of the row and its attributes. No I/O or global-state mutation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from operator import attrgetter
from typing import Any

from mindie_agent.contracts.abi_derivation import CaptureContext, derive_captured_abi_invocation
from mindie_agent.contracts.abi_invocation import AbiInvocationSpec, AbiSourceOrigin
from mindie_agent.profiler.sources.events import Event

_ROW_FIELDS = {
    "op_type": ("opType", "OP Type", "Op Type", "Type", "operator", "kind"),
    "name": ("op_name", "opName", "Name", "Op Name", "kernel_name", "Kernel Name", "Operation Name"),
    "task_type": ("taskType", "Task Type", "Kernel Type"),
    "input_shapes": ("inputShapes", "Input Shapes", "Input Shape", "Input"),
    "input_dtypes": (
        "inputDtypes", "inputDataTypes", "Input Dtypes", "Input DTypes",
        "Input Data Types", "Input DataType",
    ),
    "input_formats": ("inputFormats", "Input Formats", "Input Format"),
    "output_shapes": ("outputShapes", "Output Shapes", "Output Shape"),
    "output_dtypes": (
        "outputDtypes", "outputDataTypes", "Output Dtypes", "Output DTypes",
        "Output Data Types", "Output DataType",
    ),
    "output_formats": ("outputFormats", "Output Formats", "Output Format"),
}
_EVENT_ABI_VALUES = attrgetter(*_ROW_FIELDS)


def _first_present(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row:
            return row[key]
    return None


def capture_context_from_mapping(
    model_config: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    parallel: Mapping[str, Any] | None = None,
    world_size: int | None = None,
    cann_version: str | None = None,
    framework: str | None = None,
) -> CaptureContext:
    """Build context with explicit overrides and prefer parallel dimensions from ``parallel``."""
    metadata = {} if metadata is None else metadata
    parallel = {} if parallel is None else parallel

    def parallel_value(*keys: str) -> Any:
        value = _first_present(parallel, *keys)
        return value if value is not None else _first_present(metadata, *keys)

    cfg = model_config or {}
    block_size_val = metadata.get("block_size")
    if block_size_val is None:
        block_size_val = cfg.get("block_size")
    softmax_scale_val = metadata.get("softmax_scale")
    if softmax_scale_val is None:
        softmax_scale_val = cfg.get("softmax_scale")

    return CaptureContext.from_model_config(
        model_config,
        world_size=world_size if world_size is not None else parallel_value("world_size"),
        tp_size=parallel_value("tp_size", "tensor_parallel_size", "tp"),
        dp_size=parallel_value("dp_size", "data_parallel_size", "dp"),
        ep_size=parallel_value("ep_size", "expert_parallel_size", "ep"),
        block_size=block_size_val,
        softmax_scale=softmax_scale_val,
        cann_version=cann_version if cann_version is not None else metadata.get("cann_version"),
        framework=framework if framework is not None else metadata.get("framework"),
    )


def derive_row_abi_invocation(
    row: Mapping[str, Any],
    *,
    source_origin: AbiSourceOrigin = "captured_json",
    context: CaptureContext | None = None,
    explicit_attrs: Mapping[str, Any] | None = None,
) -> AbiInvocationSpec:
    """Use the first present field alias and apply explicit attribute overrides."""
    attrs: dict[str, Any] = {}
    for label, values in (
        ("attrs", row.get("attrs")),
        ("explicit_attrs", row.get("explicit_attrs")),
        ("explicit_attrs argument", explicit_attrs),
    ):
        if values is None:
            continue
        if not isinstance(values, Mapping):
            raise TypeError(f"{label} must be a mapping")
        attrs.update((name, value) for name, value in values.items() if value is not None)
    spec = derive_captured_abi_invocation(
        **{field: _first_present(row, field, *aliases) for field, aliases in _ROW_FIELDS.items()},
        input_tensor_list_lengths=_first_present(
            row, "input_tensor_list_lengths", "inputTensorListLengths", "Input Tensor List Lengths"
        ),
        output_tensor_list_lengths=_first_present(
            row, "output_tensor_list_lengths", "outputTensorListLengths", "Output Tensor List Lengths"
        ),
        input_names=_first_present(row, "input_names", "inputNames") or (),
        output_names=_first_present(row, "output_names", "outputNames") or (),
        explicit_attrs=attrs,
        source_origin=source_origin,
        context=context,
    )
    # MatMulV2 exposes the cube math mode. Shape evidence alone cannot resolve it.
    op_type = _first_present(row, "op_type", *_ROW_FIELDS["op_type"])
    if op_type == "MatMulV2" and spec.abi_id == "aclnnMatmul":
        updated = tuple(replace(attr, required=True) if attr.name == "cube_math_type" else attr
                        for attr in spec.attrs)
        missing = tuple(sorted(attr.name for attr in updated if attr.required and attr.provenance == "unobserved"))
        status = "partial_missing_attrs" if missing and spec.status == "complete" else spec.status
        return replace(spec, attrs=updated, missing_required_attrs=missing, status=status)
    return spec


def _event_source_origin(source_kind: str) -> AbiSourceOrigin:
    if source_kind == "db" or source_kind.endswith("_db"):
        return "captured_db"
    if source_kind == "csv" or source_kind.endswith("_csv"):
        return "captured_csv"
    return "captured_json"


def enrich_events_abi(
    events: Sequence[Event],
    *,
    context: CaptureContext | None = None,
    source_origin: AbiSourceOrigin | None = None,
) -> list[Event]:
    """Attach shared immutable specs while retaining event order and identity."""
    cache: dict[tuple[str, ...], AbiInvocationSpec] = {}
    for event in events:
        if event.abi_invocation is not None:
            continue
        origin = source_origin if source_origin is not None else _event_source_origin(event.source_kind)
        values = _EVENT_ABI_VALUES(event)
        signature = (*values, origin)
        spec = cache.get(signature)
        if spec is None:
            spec = derive_captured_abi_invocation(
                **dict(zip(_ROW_FIELDS, values, strict=True)),
                source_origin=origin,
                context=context,
            )
            cache[signature] = spec
        event.abi_invocation = spec
    return list(events)


def summarize_abi_invocations(
    specs: Sequence[AbiInvocationSpec | Event],
    *,
    top_k_missing: int = 8,
) -> dict[str, Any]:
    """Count all occurrences and use populated specs for ABI coverage counts."""
    statuses: Counter[str] = Counter()
    ecosystems: Counter[str] = Counter()
    missing_attrs: Counter[str] = Counter()
    digested_specs: dict[int, AbiInvocationSpec] = {}
    signatures: set[str] = set()
    for item in specs:
        spec = item.abi_invocation if isinstance(item, Event) else item
        if spec is None:
            continue
        statuses[spec.status] += 1
        ecosystems[spec.ecosystem] += 1
        missing_attrs.update(spec.missing_required_attrs)
        spec_id = id(spec)
        if spec_id not in digested_specs:
            signatures.add(spec.signature_digest())
            digested_specs[spec_id] = spec

    top_missing = sorted(missing_attrs.items(), key=lambda item: (-item[1], item[0]))
    return {
        "schema_version": "mindie.abi_invocation_summary/1",
        "total_events": len(specs),
        "unique_signatures": len(signatures),
        "status_counts": dict(sorted(statuses.items())),
        "ecosystem_counts": dict(sorted(ecosystems.items())),
        "top_missing_required_attrs": [
            {"attr": name, "count": count} for name, count in top_missing[:max(0, top_k_missing)]
        ],
    }


def enrich_trace_row_for_repro(
    row: Mapping[str, Any],
    *,
    context: CaptureContext | None = None,
    source_origin: AbiSourceOrigin = "captured_json",
) -> tuple[AbiInvocationSpec, dict[str, Any]]:
    """Copy a trace row and supplement its observed attributes for repro."""
    spec = derive_row_abi_invocation(row, context=context, source_origin=source_origin)
    attrs = dict(row.get("attrs") or {})
    for attr in spec.attrs:
        if attr.provenance != "unobserved" and attrs.get(attr.name) is None:
            attrs[attr.name] = attr.value
    enriched_row = {
        **row,
        "attrs": attrs,
        "abi_invocation": spec.to_compact_dict(),
        "missing_required_attrs": list(spec.missing_required_attrs),
    }
    return spec, enriched_row
