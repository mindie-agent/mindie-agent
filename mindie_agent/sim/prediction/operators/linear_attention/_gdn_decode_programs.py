# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical programs for the non-interleaved GDN decode caller.

[Role] Bind native update-convolution and Triton gating to shared resources.
[Invariants] Each logical program retains its physical AIV. Speculation writes
  history from input tokens; acceptance changes addresses, never query work.
  A padding slot executes its physical query rows but reloads no prior history
  and writes no checkpoint. FP32 gate stores never use a BF16 scalar-store
  response parameter.
[Timeouts & Locks] Per-owner lazy sequence/tile windows; no locks or device I/O.
[Side-Effect Policy] Pure plans and virtual Engine submission only.
"""
from dataclasses import dataclass, replace
import math
from typing import Any, Literal, Mapping

from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

from ...mechanism import OperatorPlan, Work
from ...ownership import read_role, unit_group
from ...program import KernelProgram, ParallelProgram, PipelineProgram, Stage
from ...transactions import QueuedStore
from ...values.rewrite import add_input_ports
from mindie_agent.sim.prediction.operators.causal_conv import (
    CONV as CONV,
    CONV_SOURCE as CONV_SOURCE,
    CONV_SPECULATIVE_WIDTH as CONV_SPECULATIVE_WIDTH,
    CONV_SUPPORTED_WIDTHS as CONV_SUPPORTED_WIDTHS,
    conv_plan as conv_plan,
    conv_schedule as conv_schedule,
    conv_spec_terms as conv_spec_terms,
    conv_task_runs as conv_task_runs,
    conv_token_ops as conv_token_ops,
    update_geometry as update_geometry,
)

GATING_SOURCE = {
    "path": "data/observations/sources/gdn-image-c3d00a196905/fused_gdn_gating.py.txt",
    "sha256": "5587bf3440e64eda125899f5de2d1ab609061e2b5336f847af101ada51d81058",
    "kernel_lines": [14, 56], "wrapper_lines": [59, 101],
}

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
GATING = "ascend_gdn_decode_gating"
BF16_BYTES = int(dtype_bytes("bf16"))
FP32_BYTES = int(dtype_bytes("fp32"))
# fused_gdn_gating.py:67-77: BLK_BATCHES=64, BLK_HEADS=8 masked 2D Triton tile.
GATING_TILE_ROWS = 64
GATING_TILE_HEADS = 8
GATING_DMA_ALIGN_BYTES = GATING_TILE_HEADS * BF16_BYTES
# fused_gdn_gating.py:48-56: 12 ALU + 4 SFU (exp, log, exp, rcp) per tile element;
# hoisted per-head -tl.exp(A_log) adds 1 ALU + 1 SFU per head (8 lanes, not 64x8).
GATING_PER_ELEMENT_ALU_OPS = 12
GATING_PER_ELEMENT_SFU_OPS = 4
GATING_PER_ELEMENT_OPS = GATING_PER_ELEMENT_ALU_OPS + GATING_PER_ELEMENT_SFU_OPS
GATING_TILE_PARAM_ALU_OPS = 1
GATING_TILE_PARAM_SFU_OPS = 1
GATING_TILE_PARAM_OPS = GATING_TILE_PARAM_ALU_OPS + GATING_TILE_PARAM_SFU_OPS
GATING_INPUT_TENSORS = 2
GATING_PARAM_TENSORS = 2
GATING_DECLARED_OUTPUT_COUNT = 2
MS_PER_S_GDN = 1000.0
DEFAULT_BETA_QUEUE_RESOURCE = "scalar_store_issue"
AUTO_HARDWARE_SENTINEL = "auto"
_BETA_STORE_ALLOWED_FIELDS = frozenset({"bytes_per_element", "resource", "queue", "from_hardware"})
_BETA_QUEUE_REQUIRED_FIELDS = frozenset({"outstanding", "granule_bytes", "response_ms"})
_BETA_QUEUE_ALLOWED_FIELDS = _BETA_QUEUE_REQUIRED_FIELDS | frozenset({"row_control_ms"})
_BETA_STORE_FORBIDDEN_RESOURCES = frozenset({
    "hbm", "mte2", "mte2_aiv", "mte2_aic", "mte3", "vector", "cube", "fixpipe",
})


@dataclass(frozen=True, slots=True)
class GatingQueuedRun:
    """One strided scalar-store run emitted for misaligned or partial-tail beta rows."""

    rows: int
    cols: int
    row_stride_bytes: int
    offset_bytes: int


@dataclass(frozen=True, slots=True)
class GatingTileStorePlan:
    """Exact partition of beta BF16 stores between 16B-aligned DMA and queued scalar runs."""

    dma_rows: int
    dma_elements: int
    dma_bytes: int
    scalar_rows: int
    scalar_elements: int
    scalar_bytes: int
    queued_runs: tuple[GatingQueuedRun, ...]


def classify_gating_store_slice(
    *,
    first_row: int,
    row_count: int,
    first_head: int,
    valid_cols: int,
    row_stride_bytes: int,
    offset_bytes: int,
    queued: bool,
) -> GatingTileStorePlan:
    """Classify every beta row in ``[first_row, first_row + row_count)`` once.

    Full 8-head (16B) column tiles whose row byte offset is 16B-aligned emit
    vectorized MTE3 DMA. Partial column tails (``valid_cols < 8``) or non-16B-
    aligned row offsets emit ``QueuedStore`` scalar-store runs when a hardware
    or explicit beta store queue is configured.
    """
    if row_count <= 0 or valid_cols <= 0:
        return GatingTileStorePlan(0, 0, 0, 0, 0, 0, ())
    if not queued:
        dma_elems = row_count * valid_cols
        return GatingTileStorePlan(row_count, dma_elems, dma_elems * BF16_BYTES, 0, 0, 0, ())
    tile_base = offset_bytes + first_row * row_stride_bytes + first_head * BF16_BYTES
    if valid_cols < GATING_TILE_HEADS:
        scalar_elems = row_count * valid_cols
        run = GatingQueuedRun(row_count, valid_cols, row_stride_bytes, tile_base)
        return GatingTileStorePlan(0, 0, 0, row_count, scalar_elems, scalar_elems * BF16_BYTES, (run,))
    align = GATING_DMA_ALIGN_BYTES
    step_gcd = math.gcd(row_stride_bytes, align)
    period = align // step_gcd
    if tile_base % step_gcd != 0:
        scalar_elems = row_count * valid_cols
        run = GatingQueuedRun(row_count, valid_cols, row_stride_bytes, tile_base)
        return GatingTileStorePlan(0, 0, 0, row_count, scalar_elems, scalar_elems * BF16_BYTES, (run,))
    if period == 1:
        dma_elems = row_count * valid_cols
        return GatingTileStorePlan(row_count, dma_elems, dma_elems * BF16_BYTES, 0, 0, 0, ())
    dma_rows = 0
    runs: list[GatingQueuedRun] = []
    for rem in range(min(period, row_count)):
        count = (row_count - 1 - rem) // period + 1
        rem_offset = tile_base + rem * row_stride_bytes
        if rem_offset % align == 0:
            dma_rows += count
        else:
            runs.append(GatingQueuedRun(count, valid_cols, period * row_stride_bytes, rem_offset))
    scalar_rows = row_count - dma_rows
    dma_elems = dma_rows * valid_cols
    scalar_elems = scalar_rows * valid_cols
    return GatingTileStorePlan(
        dma_rows, dma_elems, dma_elems * BF16_BYTES,
        scalar_rows, scalar_elems, scalar_elems * BF16_BYTES,
        tuple(runs),
    )


def classify_gating_beta_stores(
    *,
    rows: int,
    heads: int,
    row_stride_bytes: int,
    offset_bytes: int,
    queued: bool,
) -> tuple[int, int, int, int]:
    """Aggregate beta store partition across all column tiles using the tile classifier."""
    if rows <= 0 or heads <= 0:
        return 0, 0, 0, 0
    columns = math.ceil(heads / GATING_TILE_HEADS)
    dma_elems = dma_bytes = scalar_elems = scalar_bytes = 0
    for col in range(columns):
        first_head = col * GATING_TILE_HEADS
        valid_cols = min(GATING_TILE_HEADS, heads - first_head)
        part = classify_gating_store_slice(
            first_row=0, row_count=rows, first_head=first_head, valid_cols=valid_cols,
            row_stride_bytes=row_stride_bytes, offset_bytes=offset_bytes, queued=queued,
        )
        dma_elems += part.dma_elements
        dma_bytes += part.dma_bytes
        scalar_elems += part.scalar_elements
        scalar_bytes += part.scalar_bytes
    return dma_elems, dma_bytes, scalar_elems, scalar_bytes


def _hardware_beta_store(machine: Any) -> dict[str, Any]:
    """Resolve hardware BF16 scalar store queue declaration from machine dies."""
    if machine is None:
        return {"resource": DEFAULT_BETA_QUEUE_RESOURCE, "from_hardware": AUTO_HARDWARE_SENTINEL}
    dies = getattr(machine, "dies", ()) or ()
    queues = [dict(dict(d.store_queues).get(DEFAULT_BETA_QUEUE_RESOURCE, ())) for d in dies]
    if (
        queues
        and queues[0].get("element_bytes") == BF16_BYTES
        and all(q == queues[0] for q in queues)
        and all(DEFAULT_BETA_QUEUE_RESOURCE in dict(d.rates) for d in dies)
    ):
        return {"resource": DEFAULT_BETA_QUEUE_RESOURCE, "from_hardware": True}
    return {}


def resolve_gating_beta_store(
    runtime: Any,
    gating_beta_store: dict[str, Any] | None = None,
    *,
    machine: Any = None,
    auto_hardware: bool = False,
) -> dict[str, Any]:
    """Validate and resolve the BF16 beta store queue policy for Triton gating."""
    if gating_beta_store is None:
        declared = (
            runtime.kernels.get("families", {}).get("gdn_gating", {})
            if runtime is not None and getattr(runtime, "kernels", None) else {}
        )
        outputs = declared.get("outputs", ()) if declared.get("kind") == "tiled_pointwise" else ()
        if len(outputs) == GATING_DECLARED_OUTPUT_COUNT and "queue" in outputs[1]:
            gating_beta_store = dict(outputs[1])
        elif auto_hardware:
            return _hardware_beta_store(machine)
        else:
            gating_beta_store = {}
    if gating_beta_store and gating_beta_store.get("bytes_per_element", BF16_BYTES) != BF16_BYTES:
        raise ModelingError("gdn_decode_scalar_beta_store_requires_bf16_payload")
    if set(gating_beta_store) - _BETA_STORE_ALLOWED_FIELDS:
        raise ModelingError("gdn_decode_beta_store_unknown_fields")
    if gating_beta_store:
        hardware_queue = gating_beta_store.get("from_hardware", False)
        if ((not hardware_queue and "queue" not in gating_beta_store)
                or not gating_beta_store.get("resource")):
            raise ModelingError("gdn_decode_beta_store_requires_queue_and_issue_resource")
        if gating_beta_store["resource"] in _BETA_STORE_FORBIDDEN_RESOURCES:
            raise ModelingError("gdn_decode_beta_store_requires_scalar_issue_units")
        if hardware_queue:
            if hardware_queue is not True or "queue" in gating_beta_store:
                raise ModelingError("gdn_decode_store_queue_requires_one_parameter_source")
        else:
            if not _BETA_QUEUE_REQUIRED_FIELDS <= gating_beta_store["queue"].keys():
                raise ModelingError("gdn_decode_beta_store_queue_parameters_required")
            if set(gating_beta_store["queue"]) - _BETA_QUEUE_ALLOWED_FIELDS:
                raise ModelingError("gdn_decode_beta_store_unknown_queue_fields")
    return {key: value for key, value in gating_beta_store.items() if key != "bytes_per_element"}


def emit_bf16_gdn_gating(
    b: Any,
    *,
    deps: tuple[str, ...],
    rows: int,
    heads: int,
    runtime: Any = None,
    machine: Any = None,
    gating_beta_store: dict[str, Any] | None = None,
    gating_programs: int | None = None,
    auto_hardware: bool = False,
    source_boundary: str = "",
    input_views: tuple[Any, ...] = (),
    beta_row_stride_bytes: int | None = None,
    beta_offset_bytes: int = 0,
    extra_metadata: tuple[tuple[str, Any], ...] = (),
) -> str:
    """Emit the single Triton BF16 ``fused_gdn_gating`` operator for prefill and decode."""
    beta_store = resolve_gating_beta_store(
        runtime, gating_beta_store, machine=machine, auto_hardware=auto_hardware,
    )
    stride_bytes = heads * BF16_BYTES if beta_row_stride_bytes is None else int(beta_row_stride_bytes)
    offset_bytes = int(beta_offset_bytes)
    gate_reads, gate_writes, gate_vector = gating_spec_terms(rows, heads)
    base_meta: tuple[tuple[str, Any], ...] = (
        ("source", GATING_SOURCE),
        ("beta_store", beta_store),
        ("beta_row_stride_bytes", stride_bytes),
        ("beta_offset_bytes", offset_bytes),
        ("logical_programs", gating_programs),
        ("outputs", ("fp32_decay", "bf16_beta")),
        ("semantic_read_bytes", gate_reads),
        ("semantic_write_bytes", gate_writes),
    )
    gated = b.work(
        "delta_gates", deps, (rows, heads),
        family="gdn_gating", dtype="bf16", recipe=GATING,
        metadata=base_meta + tuple(extra_metadata),
    )
    b.ops[-1] = replace(
        b.ops[-1],
        recipe=GATING,
        source_boundary=source_boundary,
        hbm_bytes=float(gate_reads + gate_writes),
        mte2_bytes=float(gate_reads),
        mte3_bytes=float(gate_writes),
        vector_ops=float(gate_vector),
    )
    gate_ports = tuple(
        {"op": value.producer, "output": value.output}
        for value in input_views
        if isinstance(getattr(value, "output", None), str) and value.output
    )
    if gate_ports:
        b.ops[-1] = add_input_ports(b.ops[-1], gate_ports)
    return gated


def gating_spec_terms(rows, heads):
    """Unpadded ``(reads, writes, vector)`` lower bound of the gating kernel.

    Every element is loaded, gated and stored once and the per-head
    parameters are read at least once; tile padding only adds work.
    """
    if rows <= 0 or heads <= 0:
        return 0, 0, 0
    elements = rows * heads
    reads = elements * GATING_INPUT_TENSORS * BF16_BYTES + heads * GATING_PARAM_TENSORS * FP32_BYTES
    writes = elements * (FP32_BYTES + BF16_BYTES)
    return reads, writes, elements * GATING_PER_ELEMENT_OPS


def _resolve_beta_layout(meta: dict[str, Any], beta_store: dict[str, Any], heads: int) -> tuple[int, int]:
    """Resolve exact ``(row_stride_bytes, offset_bytes)`` for beta BF16 stores."""
    min_stride = heads * BF16_BYTES
    raw_stride = meta.get("beta_row_stride_bytes", beta_store.get("row_stride_bytes"))
    raw_offset = meta.get("beta_offset_bytes", beta_store.get("offset_bytes"))
    beta_layout = meta.get("beta_layout")
    if isinstance(beta_layout, dict):
        strides = beta_layout.get("strides")
        if raw_stride is None and isinstance(strides, (list, tuple)) and strides:
            raw_stride = int(strides[0]) * BF16_BYTES
        if raw_offset is None and "offset" in beta_layout:
            raw_offset = int(beta_layout["offset"]) * BF16_BYTES
    row_stride_bytes = min_stride if raw_stride is None else raw_stride
    offset_bytes = 0 if raw_offset is None else raw_offset
    if (
        isinstance(row_stride_bytes, bool)
        or not isinstance(row_stride_bytes, int)
        or row_stride_bytes < min_stride
    ):
        raise ModelingError(f"gdn_gating_invalid_beta_row_stride:{row_stride_bytes}:{min_stride}")
    if isinstance(offset_bytes, bool) or not isinstance(offset_bytes, int) or offset_bytes < 0:
        raise ModelingError(f"gdn_gating_invalid_beta_offset:{offset_bytes}")
    return row_stride_bytes, offset_bytes


def _beta_tile_stages(
    *,
    tile_store: GatingTileStorePlan,
    context: Any,
    owned: dict[str, tuple[int, ...]],
    scalar: str,
    selected_queue: dict[str, Any] | None,
    owner: int,
    units: int,
) -> list[Stage]:
    """Emit beta BF16 DMA and/or queued scalar-store stages matching ``tile_store``."""
    stages: list[Stage] = []
    prev = "g_fp32"
    has_queued = bool(tile_store.queued_runs)
    if tile_store.dma_bytes > 0 or not has_queued:
        stage_name = "beta_bf16" if not has_queued else "beta_bf16_dma"
        stages.append(Stage(
            stage_name,
            context.bind(Work(resources={"hbm": tile_store.dma_bytes, "mte3": tile_store.dma_bytes})),
            after=(prev,),
            placement=owned,
        ))
        prev = stage_name
    if has_queued:
        name = context.resource_names[scalar]
        issue_units = context.resource_units.get(scalar, units)
        issue_owners = unit_group(owner, units, issue_units)
        issue_rate = context.rates[name] / issue_units * len(issue_owners)
        hbm_name = context.resource_names["hbm"]
        for run_idx, run in enumerate(tile_store.queued_runs):
            stage_name = (
                "beta_bf16"
                if (len(tile_store.queued_runs) == 1 and not stages)
                else f"beta_bf16_queued_{run_idx}"
            )
            beta = QueuedStore(
                run.rows, run.cols, run.row_stride_bytes, BF16_BYTES,
                run.offset_bytes, 1, name, issue_rate, hbm_name,
                issue_placement=issue_owners, **(selected_queue or {}),
            )
            stages.append(Stage(stage_name, after=(prev,), program=beta))
            prev = stage_name
    return stages


def _gdn_vector_stage_caps(
    context: Any,
    owned: Mapping[str, tuple[int, ...]],
    *,
    primitive_id: str,
    metric: str,
    valid_cols: int = GATING_TILE_HEADS,
) -> dict[str, float]:
    """Cap a GDN gating vector stage at sealed P07/P08 per-AIV rate with BLK_HEADS SIMD util."""
    table = getattr(context, "primitive_table", None)
    if table is None or not hasattr(table, "cell"):
        return {}
    try:
        cell = table.cell(primitive_id)
        per_aiv = cell.band(metric).p50
    except (ModelingError, KeyError, AttributeError):
        return {}
    if per_aiv is None or float(per_aiv) <= 0.0:
        return {}
    vec_key = context.resource_names.get("vector", "vector")
    full_rate_ms = float(context.rates.get(vec_key, 0.0) or 0.0)
    if full_rate_ms <= 0.0:
        return {}
    params = getattr(cell, "parameters", None) or {}
    fp32_lanes = params.get("fp32_lanes")
    # A masked 64x8 Triton tile always issues BLK_HEADS SIMD lanes regardless of
    # valid_cols <= BLK_HEADS; never double-penalize partial head tails by shrinking
    # the rate below BLK_HEADS while keeping full per-tile issued ALU/SFU ops.
    issued_cols = max(GATING_TILE_HEADS, int(valid_cols))
    simd_util = 1.0
    if fp32_lanes is not None and float(fp32_lanes) > 0.0:
        simd_util = min(1.0, float(issued_cols) / float(fp32_lanes))
    total_units = max(1, int(context.resource_units.get("vector", 1) or 1))
    placed = len(owned.get(vec_key, ())) or total_units
    placed_vec_ms = full_rate_ms * (placed / float(total_units))
    cap_ms = float(per_aiv) * simd_util * placed / MS_PER_S_GDN
    if cap_ms >= placed_vec_ms:
        return {}
    return {vec_key: cap_ms}


def gdn_alu_stage_caps(
    context: Any, owned: Mapping[str, tuple[int, ...]], *, valid_cols: int = GATING_TILE_HEADS,
) -> dict[str, float]:
    """Cap the GDN gating ALU stage at sealed ``P07_vec_alu`` rate with ``BLK_HEADS`` lane util."""
    return _gdn_vector_stage_caps(
        context, owned,
        primitive_id="P07_vec_alu",
        metric="vec_alu_ops_per_s_per_aiv",
        valid_cols=valid_cols,
    )


def gdn_sfu_stage_caps(
    context: Any, owned: Mapping[str, tuple[int, ...]], *, valid_cols: int = GATING_TILE_HEADS,
) -> dict[str, float]:
    """Cap the GDN gating SFU stage at sealed ``P08_vec_sfu`` rate with ``BLK_HEADS`` lane util."""
    return _gdn_vector_stage_caps(
        context, owned,
        primitive_id="P08_vec_sfu",
        metric="vec_sfu_ops_per_s_per_aiv",
        valid_cols=valid_cols,
    )


def gating_plan(op, geometry):
    """Build single-owner Triton 64x8 masked GDN gating plan with hoisted params & P08 SFU."""
    meta = dict(op.metadata)
    rows, heads = op.local_shape
    if rows <= 0:
        return OperatorPlan(Work(), lambda context: KernelProgram(()),
                            metadata={"empty_active_sequences": True, "p12_issued": False})
    if isinstance(heads, bool) or not isinstance(heads, int) or heads < 1:
        raise ModelingError(f"gdn_gating_invalid_heads:{heads}")
    units = geometry.resource_units.get("vector", geometry.compute_units)
    programs = meta.get("logical_programs") or units
    # fused_gdn_gating.py:74-77: row_per_core = cdiv(batch, progs); ROW_ITER = cdiv(row_per_core, 64).
    row_per_core = math.ceil(rows / programs)
    row_iterations = math.ceil(row_per_core / GATING_TILE_ROWS)
    columns = math.ceil(heads / GATING_TILE_HEADS)
    read = read_role(geometry.resource_units, aiv=0)
    beta_store = dict(meta.get("beta_store") or {})
    queue = beta_store.get("queue")
    from_hw = beta_store.get("from_hardware", False)
    has_queue_policy = bool(queue) or bool(from_hw)
    scalar = beta_store.get("resource", DEFAULT_BETA_QUEUE_RESOURCE) if has_queue_policy else "mte3"
    if from_hw == AUTO_HARDWARE_SENTINEL:
        queued = scalar in geometry.rates and scalar in geometry.resource_units
    else:
        queued = has_queue_policy
    row_stride_bytes, offset_bytes = _resolve_beta_layout(meta, beta_store, heads)
    (
        beta_dma_elems, beta_dma_bytes, beta_scalar_elems, beta_scalar_bytes,
    ) = classify_gating_beta_stores(
        rows=rows, heads=heads, row_stride_bytes=row_stride_bytes,
        offset_bytes=offset_bytes, queued=queued,
    )
    input_bytes = GATING_INPUT_TENSORS * BF16_BYTES
    parameter_bytes = GATING_PARAM_TENSORS * FP32_BYTES
    output_bytes = FP32_BYTES + BF16_BYTES
    semantic_reads, semantic_writes, semantic_vector = gating_spec_terms(rows, heads)
    reads = rows * heads * input_bytes + programs * row_iterations * heads * parameter_bytes
    writes = rows * heads * output_bytes
    tile_elems = GATING_TILE_ROWS * GATING_TILE_HEADS
    per_tile_alu = GATING_PER_ELEMENT_ALU_OPS * tile_elems + GATING_TILE_PARAM_ALU_OPS * GATING_TILE_HEADS
    per_tile_sfu = GATING_PER_ELEMENT_SFU_OPS * tile_elems + GATING_TILE_PARAM_SFU_OPS * GATING_TILE_HEADS
    per_tile = per_tile_alu + per_tile_sfu
    total_tiles = programs * row_iterations * columns
    active_row_tiles = math.ceil(rows / GATING_TILE_ROWS)
    active_programs = min(programs, math.ceil(active_row_tiles / max(1, row_iterations)))
    occupied_tiles = active_row_tiles * columns
    tile_occupancy = (rows * heads) / float(max(1, total_tiles * tile_elems))
    resources = {
        "hbm": reads + writes,
        read: reads,
        "mte3": rows * heads * FP32_BYTES + beta_dma_bytes,
        "vector": total_tiles * per_tile,
    }
    p12_issued = beta_scalar_elems > 0
    if p12_issued:
        resources[scalar] = beta_scalar_elems
    plan_meta = {
        "beta_store_mode": (
            "queued_only" if beta_dma_elems == 0 and p12_issued
            else "hybrid_dma_and_queued" if beta_dma_elems > 0 and p12_issued
            else "dma_only"
        ),
        "beta_dma_elements": beta_dma_elems,
        "beta_scalar_elements": beta_scalar_elems,
        "beta_dma_bytes": beta_dma_bytes,
        "beta_scalar_bytes": beta_scalar_bytes,
        "beta_row_stride_bytes": row_stride_bytes,
        "beta_offset_bytes": offset_bytes,
        "beta_align_bytes": GATING_DMA_ALIGN_BYTES,
        "p12_issued": p12_issued,
        "tile_rows": GATING_TILE_ROWS,
        "tile_heads": GATING_TILE_HEADS,
        "logical_programs": programs,
        "active_programs": active_programs,
        "row_iterations": row_iterations,
        "columns": columns,
        "total_tiles": total_tiles,
        "occupied_tiles": occupied_tiles,
        "tile_occupancy": tile_occupancy,
        "hoisted_per_head_ops": GATING_TILE_PARAM_OPS,
        "per_tile_alu_ops": per_tile_alu,
        "per_tile_sfu_ops": per_tile_sfu,
        "semantic_read_bytes": semantic_reads,
        "semantic_write_bytes": semantic_writes,
        "semantic_hbm_bytes": semantic_reads + semantic_writes,
        "semantic_vector_ops": semantic_vector,
    }

    def program(context):
        selected_queue = queue
        if p12_issued and from_hw:
            declared = context.store_queues.get(scalar, {})
            if declared.get("element_bytes") != BF16_BYTES:
                raise ValueError("gdn_beta_requires_current_hardware_bf16_store_queue")
            selected_queue = {key: value for key, value in declared.items() if key != "element_bytes"}

        def tile(index, logical, owner):
            row, col = divmod(index, columns)
            first = (logical * row_iterations + row) * GATING_TILE_ROWS
            first_head = col * GATING_TILE_HEADS
            valid_rows = max(0, min(GATING_TILE_ROWS, rows - first))
            valid_cols = min(GATING_TILE_HEADS, heads - first_head)
            elements = valid_rows * valid_cols
            owned = context.owned(owner, units, ("vector", read, "mte3"))
            alu_caps = gdn_alu_stage_caps(context, owned, valid_cols=valid_cols)
            sfu_caps = gdn_sfu_stage_caps(context, owned, valid_cols=valid_cols)
            incoming = elements * input_bytes + valid_cols * parameter_bytes
            g_bytes = elements * FP32_BYTES
            tile_store = classify_gating_store_slice(
                first_row=first, row_count=valid_rows,
                first_head=first_head, valid_cols=valid_cols,
                row_stride_bytes=row_stride_bytes, offset_bytes=offset_bytes,
                queued=queued,
            )
            stages = [
                Stage("inputs", context.bind(Work(resources={"hbm": incoming, read: incoming})), placement=owned),
                Stage("gates_alu", context.bind(Work(resources={"vector": per_tile_alu})),
                      after=("inputs",), placement=owned, caps=alu_caps),
                Stage("gates_sfu", context.bind(Work(resources={"vector": per_tile_sfu})),
                      after=("gates_alu",), placement=owned, caps=sfu_caps),
                Stage("g_fp32", context.bind(Work(resources={"hbm": g_bytes, "mte3": g_bytes})),
                      after=("gates_sfu",), placement=owned),
            ]
            stages.extend(_beta_tile_stages(
                tile_store=tile_store, context=context, owned=owned,
                scalar=scalar, selected_queue=selected_queue, owner=owner, units=units,
            ))
            return stages

        def physical_program(owner):
            def logical(index):
                program_id = owner + index * units
                return (Stage("logical", program=PipelineProgram(
                    row_iterations * columns, 1,
                    lambda tile_id: tile(tile_id, program_id, owner))),)
            return PipelineProgram((programs - 1 - owner) // units + 1, 1, logical)

        # Every owner keeps its exact program: an owner whose 64-row window is
        # past the active rows still declares the source's per-tile gate work
        # (``per_tile`` is not scaled by rows), so dropping it would remove
        # real serviced work. Symmetric owners are combined by summing that
        # work, never by deleting it.
        from ...program import coalesce_programs
        return ParallelProgram(coalesce_programs(tuple(
            physical_program(owner)
            for owner in range(min(programs, units)))))
    return OperatorPlan(Work(resources=resources), program, metadata=plan_meta)
