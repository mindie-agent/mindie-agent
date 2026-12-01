# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Native CANN 9.3 sparse-attention, paged KV scatter, compress epilog, and candidate merge recipes.

[Role]
  Emit unified native cache-write ``OpSpec`` nodes (``emit_index_cache_write``)
  with port-exact KV plane ownership (``key`` + optional ``value`` with
  independent ``Dk, Dv`` and one ``slot_mapping`` per invocation), and lower
  paged KV scatter, ``kv_compress_epilog``, and sharded ``candidate_merge`` via
  work-conserving AIV ``PlannedRecipe`` builders grounded in sealed ``P01``–``P12``
  hardware primitives and runtime ``AdmissionMemoryView`` residency.

[Invariants]
  * Shared-KV or ``owns_index_k=False`` consumer layers emit zero cache writes.
  * Every ``OperatorPlan`` strictly conserves ``Work`` across ``hbm``, ``l2``,
    ``mte2_aiv`` (or ``mte2``), ``vector``, and ``mte3`` with per-owner AIV
    ``ctx.owned(...)`` placement and dynamic ``geometry.buffers`` checks.
  * Compulsory ``hbm`` bytes never embed blanket ``x2`` duplication, blanket
    ``<4096 B`` RFO, blind read-gather-as-write proxies, or ungrounded sync
    multipliers; cold entry pays first slot-table read unless runtime
    ``AdmissionMemoryView`` proves L2 residency.
  * Zero model-name branches or ``ResourceEnvelope`` fallbacks participate.

[Timeouts & Locks]
  O(1) operator construction and O(AIV owners) finite stage construction; no I/O
  or locks.

[Side-Effect Policy]
  Pure immutable ``OpSpec`` and ``OperatorPlan`` construction.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Mapping

from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.prediction.mechanism import Geometry, OperatorPlan, PlannedRecipe, Work
from mindie_agent.sim.prediction.ownership import read_role, unit_group
from mindie_agent.sim.prediction.program import KernelProgram, ParallelProgram, Stage
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    AddressRunPlan,
    MemoryAccessPattern,
    ReuseKey,
)
from mindie_agent.sim.primitives.loader import resolve_gather_cold_bw
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec

C8_INDEXER_CACHE_RECIPE = "cann_indexer_quant_cache_c8"
SCATTER_PA_KV_RECIPE = "scatter_pa_kv_cache"
QSA_DUAL_CACHE_RECIPE = "qsa_index_cache_write"
REGION_SUMMARY_RECIPE = "region_summary_cache_update"
KV_COMPRESS_EPILOG_RECIPE = "kv_compress_epilog"
KV_STORE_RECIPE = "kv_store"
COMPRESSED_STORE_RECIPE = "compressed_store"
CACHE_KEY_RECIPE = "cache_key"
CACHE_VALUE_RECIPE = "cache_value"
CANDIDATE_MERGE_RECIPE = "candidate_merge"
REGION_SUMMARY_MODE = "region_summary_update"
QKNORM_ROPE_CACHE_KERNEL = "_minimax_qknorm_rope_cache_kernel"

INDEXER_QUANT_CACHE_FAMILY = "indexer_quant_cache"
KV_CACHE_WRITE_FAMILY = "kv_cache_write"
KV_COMPRESS_EPILOG_FAMILY = "kv_compress_epilog"

SLOT_INDEX_BYTES = 8
QUANT_OPS_PER_ELEMENT = 4
POOL_REDUCE_OPS_PER_ELEMENT = 3
SSMAX_OPS_PER_ELEMENT = 6
DEFAULT_SCALE_GROUP_WIDTH = 128
DEFAULT_REGION_SUMMARY_BLOCK = 8
DEFAULT_QSA_COMPRESS_RATIO = 4
MIN_WRITER_UB_BYTES = 16384
WRITER_AIV_WAVE_UNITS = 64

# Upstream CANN scatter_pa_kv_cache_normal_common.h:37-55: each UB chunk runs
# DataCopyPad(in) -> EnQue/DeQue -> DataCopyPad(out) = 2 intracore pipe flags.
SCATTER_LOOP_FLAGS_PER_CHUNK = 2
SCATTER_QUANT_EXTRA_FLAGS_PER_CHUNK = 1
# Upstream CANN 9.3 scatter_pa_kv_cache_normal_fully_load.h:229-241 (Arch35) &
# scatter_pa_kv_cache_normal.h:102-128 (Arch22): per-row CopyOut scalar slot
# decode (GetValue + bounds + int64 div/mod + stride) + MTE3 DataCopyPad issue;
# Arch22 additionally pays blocking GM slot GetValue + unpipelined MTE2<->MTE3
# row turnaround in ProcessFullyLoad/Process (units: P12 intracore flag).
SCATTER_COPYOUT_SLOT_ISSUE_FLAGS_PER_ROW_PLANE = 13
ARCH22_UNPIPELINED_ROW_TURN_FLAGS = 128
# Sealed P01_datacopy.parameters.payload_ramp_bytes_per_s cold-evicted payload
# read/write buckets capturing AIV first-issue + blocking cold HBM read-miss RTT
# and sub-saturation cold HBM read ramp.
COLD_READ_RAMP_BUCKET_KEY = "16KB"
COLD_READ_RAMP_BUCKET_BYTES = 16 * 1024
COLD_RAMP_KEY_SUFFIX = "KB"
BYTES_PER_KIB = 1024.0
DEFAULT_CACHE_LINE_BYTES = 128
DEFAULT_HBM_BURST_GRANULE_BYTES = 256
# Upstream vllm-ascend kv_compress_epilog_v2_kernel.h:66-135: multi-pass FP32
# group absmax + scale + quant ALU/reduce ops and dependent per-row pipe turns.
KV_COMPRESS_ALU_OPS_PER_ELEM = 14
KV_COMPRESS_REDUCE_OPS_PER_ELEM = 2
KV_COMPRESS_QUANT_SYNC_FLAGS_PER_ROW = 4
KV_COMPRESS_SCATTER_SYNC_FLAGS_PER_ROW = 2
KV_COMPRESS_ROW_ALIGN_BYTES = 32
SCATTER_DEFAULT_STRIDE_BURST_MULT = 8.0
KV_PORT_TUPLE_MIN_LEN = 5
KV_PORT_ROW_BYTES_INDEX = 4
DEFAULT_MERGE_SYNC_TURNS_PER_ITER = 1
MS_PER_SECOND = 1000.0
NS_PER_SECOND = 1_000_000_000.0
NS_TO_MS = 1e-6
_SCATTER_ND_UPDATE_NATIVE_KINDS = frozenset({
    "aclnnscatterndupdate",
    "scatterndupdate",
    "scatterndupdatesk",
})

SFA_INDEXER_CACHE_SOURCE = {
    "repository": "vllm-project/vllm-ascend",
    "revision": "405617bae227fe5b097ff163efaa60bb7f22c698",
    "relative_path": "vllm_ascend/attention/sfa_v1.py",
    "source_sha256": "058aeb723a4ef3cdb0e07a5fc0180ec53f8227f62d98710144ecffb9cc66678f",
}
SCATTER_PA_KV_SOURCE = {
    "repository": "cann-toolkit",
    "revision": "9.3.0-20261112_192141454",
    "relative_path": "include/aclnnop/aclnn_scatter_pa_kv_cache.h",
    "source_sha256": "a58ed454d3bde31eafb2fea8c87d272571776f9c0079fa143acac1fd05943587",
}
QSA_CACHE_SOURCE = {
    "repository": "vllm-project/vllm-ascend",
    "revision": "405617bae227fe5b097ff163efaa60bb7f22c698",
    "relative_path": "vllm_ascend/models/qwen4_exp/qsa.py",
    "source_sha256": "f4881d5e8b3574a39509700eea4b430d357bb7c7e310cf94331953c9cd2069f0",
}
REGION_SUMMARY_SOURCE = {
    "repository": "vllm-project/vllm-ascend",
    "revision": "405617bae227fe5b097ff163efaa60bb7f22c698",
    "relative_path": "vllm_ascend/models/step5/sparse_attention.py",
    "source_sha256": "3fabfbd4f115f296472d9c567fec4d243587611dc503cdad2e32b819f4aef4a6",
}

from mindie_agent.sim.prediction.operators.sparse_indexer.common import (
    is_block_msa_indexer,
    is_region_csa_indexer,
)


def _region_view_counts(view, region: int) -> tuple[int, int]:
    """Return ``(summary_rows, tail_rows)`` owned by this rank for one live view."""
    ctx_len = int(view.context)
    raw_ranges = getattr(view, "query_ranges", None) or ()
    if raw_ranges:
        owned = tuple((int(s), int(e)) for s, e in raw_ranges if int(e) > int(s))
        global_q = max(
            int(getattr(view, "global_q_len", 0) or 0),
            max((e for _, e in owned), default=0),
        )
    else:
        global_q = max(0, int(view.q_len))
        owned = ((0, global_q),) if global_q > 0 else ()
    if global_q <= 0 or not owned:
        return 0, 0
    total_end = ctx_len + global_q
    completed = sum(
        max(0, (ctx_len + e) // region - (ctx_len + s) // region)
        for s, e in owned
    )
    tail_len = total_end % region
    tail_lo = max(0, global_q - tail_len)
    tail = sum(max(0, min(e, global_q) - max(s, tail_lo)) for s, e in owned)
    return completed, tail


def _resolve_mode(mode: str, *, cache_dtype: str, compress_ratio: int, region_summary: bool = False) -> str:
    tag = str(mode or "auto").strip().lower()
    if tag != "auto":
        if tag.endswith("_summary_update"):
            return REGION_SUMMARY_MODE
        return tag
    if region_summary:
        return REGION_SUMMARY_MODE
    if compress_ratio > 1:
        return "qsa_dual_pages"
    return "scatter_pa_kv_cache" if cache_dtype in {"bf16", "fp16", "bfloat16", "float16"} else "c8_indexer_quant_cache"


ARCH22_FAMILIES = frozenset({"A2", "A3"})
ARCH22_PRESET = "npu_arch_2201"


def _is_arch22_target(runtime: Any, machine: Any) -> bool:
    """True when target architecture is Arch22 (INT8 C8/NZ, no native FP8)."""
    if machine is not None:
        m_fam = str(getattr(machine, "arch_family", "") or "").strip().upper()
        if m_fam:
            return m_fam in ARCH22_FAMILIES
        compute_arch = getattr(machine, "compute_arch", None)
        if compute_arch is None:
            dies = tuple(getattr(machine, "dies", ()) or ())
            if dies:
                compute_arch = getattr(dies[0], "compute_arch", None)
        preset = str(getattr(compute_arch, "preset", "") or getattr(compute_arch, "arch_id", "") or "")
        if preset:
            return preset == ARCH22_PRESET
    if runtime is not None:
        rt_meta = dict(getattr(runtime, "metadata", ()) or ())
        r_fam = str(rt_meta.get("arch_family") or "").strip().upper()
        if r_fam:
            return r_fam in ARCH22_FAMILIES
    return False


def emit_index_cache_write(
    *, mode: str = "auto", op_id: str = "", prefix: str = "", deps: tuple[str, ...] = (),
    stage: int = 0, layer: int = 0, requests: tuple[str, ...] = (), phase: str = "decode",
    rows: int, completed_rows: int | None = None, raw_rows: int | None = None,
    views: Any = None, dim: int = 0, index_dim: int | None = None,
    heads: int = 1, input_dtype: str | None = None, cache_dtype: str | None = None,
    scale_dtype: str | None = None, group_size: int = DEFAULT_SCALE_GROUP_WIDTH,
    compress_ratio: int | None = None, block_size: int | None = None,
    owns_index_k: bool | None = None, row_bytes: int | float | None = None,
    value_dim: int | None = None, value_heads: int | None = None,
    value_dtype: str | None = None, value_cache_dtype: str | None = None,
    value_row_bytes: int | float | None = None, slot_dtype: str = "int64",
    dest_offset_bytes: int = 0, dest_stride_bytes: int | None = None,
    plan: Any = None, model: Any = None, quant: Any = None, runtime: Any = None,
    machine: Any = None, metadata: tuple[tuple[str, Any], ...] = (),
) -> list[OpSpec]:
    """[Cohesive-Pipeline] Emit the single native paged index/KV cache write op for a layer."""
    arch22 = _is_arch22_target(runtime, machine)
    resolved_owns = owns_index_k if owns_index_k is not None else (
        bool(getattr(plan, "owns_index_k", False) or getattr(plan, "indexer", False)) if plan is not None else True
    )
    width = int(index_dim if index_dim is not None else dim)
    if not resolved_owns or width <= 0:
        return []
    resolved_op_id = str(op_id or (f"{prefix}.index_store" if prefix else "index_store"))
    total_rows, head_count = max(0, int(rows)), max(1, int(heads))
    written_rows = max(0, int(completed_rows)) if completed_rows is not None else total_rows
    resolved_in_dtype = str(input_dtype or (getattr(model, "activation_dtype", None) if model is not None else None) or "bf16")
    default_cache = "int8" if arch22 else "fp8_e4m3"
    resolved_cache_dtype = str(cache_dtype or (getattr(quant, "index_dtype", None) if quant is not None else None) or default_cache)
    if arch22 and resolved_cache_dtype == "fp8_e4m3":
        raise ModelingError("index_cache_writer_fp8_unsupported_on_arch22")
    default_scale = "none" if resolved_cache_dtype in {"bf16", "fp16", "bfloat16", "float16"} else "fp32"
    resolved_scale_dtype = str(scale_dtype or (getattr(quant, "index_scale_dtype", None) if quant is not None else None) or default_scale)
    plan_kpool = int(getattr(plan, "index_kpool", 1) or 1) if plan is not None else 1
    plan_compress = int(getattr(plan, "compress_ratio", 1) or 1) if plan is not None else 1
    resolved_ratio = int(compress_ratio) if compress_ratio is not None else max(
        1, plan_kpool if getattr(plan, "index_kpool_compress", False) else 1, plan_compress
    )
    region_summary = is_region_csa_indexer(plan)
    resolved_block = int(block_size) if block_size is not None else (plan_kpool if region_summary and plan_kpool > 1 else DEFAULT_REGION_SUMMARY_BLOCK)
    in_bytes, out_elem = float(dtype_bytes(resolved_in_dtype)), float(dtype_bytes(resolved_cache_dtype))
    scale_bytes = float(dtype_bytes(resolved_scale_dtype)) if resolved_scale_dtype != "none" else 0.0
    slot_elem_bytes = float(dtype_bytes(slot_dtype))
    selected = _resolve_mode(mode, cache_dtype=resolved_cache_dtype, compress_ratio=resolved_ratio, region_summary=region_summary)
    extra_meta = (
        (("qknorm_rope_cache_kernel", QKNORM_ROPE_CACHE_KERNEL),)
        if is_block_msa_indexer(plan) else ()
    )

    if selected in {"scatter_pa_kv_cache", "bf16_scatter_pa"}:
        key_in_row = float(head_count * width) * in_bytes
        key_out_row = float(row_bytes) if row_bytes is not None else float(head_count * width) * out_elem
        has_value = value_dim is not None and int(value_dim) > 0
        if has_value:
            v_heads = max(1, int(value_heads if value_heads is not None else head_count))
            v_dim = int(value_dim)
            v_in_dt = str(value_dtype or resolved_in_dtype)
            v_out_dt = str(value_cache_dtype or resolved_cache_dtype)
            val_in_row = float(v_heads * v_dim) * float(dtype_bytes(v_in_dt))
            val_out_row = (
                float(value_row_bytes)
                if value_row_bytes is not None
                else float(v_heads * v_dim) * float(dtype_bytes(v_out_dt))
            )
            kv_ports = (
                ("key", head_count, width, resolved_cache_dtype, key_out_row),
                ("value", v_heads, v_dim, v_out_dt, val_out_row),
            )
            payload_elems = written_rows * (head_count * width + v_heads * v_dim)
            read_payload = float(written_rows) * (key_in_row + val_in_row)
            write_bytes = float(written_rows) * (key_out_row + val_out_row)
        else:
            v_dim = 0
            val_out_row = 0.0
            kv_ports = (("key", head_count, width, resolved_cache_dtype, key_out_row),)
            payload_elems = written_rows * head_count * width
            read_payload = float(written_rows) * key_in_row
            write_bytes = float(written_rows) * key_out_row
        # Exactly one slot_mapping read per invocation regardless of 1 vs 2 planes.
        slot_bytes = float(written_rows) * slot_elem_bytes
        return [vector_op(
            op_id=resolved_op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase,
            family=KV_CACHE_WRITE_FAMILY, recipe=SCATTER_PA_KV_RECIPE, dtype=resolved_cache_dtype,
            elements=int(payload_elems), ops_per_element=0.0,
            read_bytes_override=read_payload + slot_bytes,
            write_bytes_override=write_bytes, shape=(written_rows, head_count, width),
            metadata=metadata + extra_meta + (
                ("native_kind", "aclnnScatterPaKvCache"), ("read_pipe", "aiv"),
                ("kv_ports", kv_ports), ("kv_plane_count", len(kv_ports)),
                ("key_head_dim", width), ("value_head_dim", v_dim),
                ("key_row_bytes", key_out_row), ("value_row_bytes", val_out_row),
                ("slot_mapping_count", 1), ("slot_dtype", str(slot_dtype)),
                ("slot_table_bytes", slot_bytes), ("slot_table_included_in_hbm", True),
                ("dest_offset_bytes", max(0, int(dest_offset_bytes))),
                ("dest_stride_bytes", max(0, int(dest_stride_bytes)) if dest_stride_bytes is not None else 0),
                ("zero_external_casts", True), ("native_source", SCATTER_PA_KV_SOURCE),
            ),
        )]

    if selected == "qsa_dual_pages":
        ratio = max(1, int(resolved_ratio or DEFAULT_QSA_COMPRESS_RATIO))
        live_views = (
            tuple(v for v in views if not getattr(v, "padding", False))
            if views is not None else None
        )
        if completed_rows is not None:
            comp_rows = max(0, int(completed_rows))
        elif live_views is not None:
            comp_rows = sum(
                max(0, (int(v.context) + max(0, int(v.q_len))) // ratio - int(v.context) // ratio)
                for v in live_views
            )
        else:
            comp_rows = total_rows // ratio
        if live_views is not None:
            raw_tail_rows = sum(min(max(0, int(v.q_len)), 2 * ratio) for v in live_views)
        elif raw_rows is not None:
            raw_tail_rows = max(0, int(raw_rows))
        else:
            raw_tail_rows = min(total_rows, max(1, len(requests)) * 2 * ratio)
        group = max(1, int(group_size or width))
        groups = max(1, math.ceil(width / group))
        comp_per_row = (
            float(row_bytes)
            if row_bytes is not None
            else float(head_count) * (width * out_elem + groups * scale_bytes)
        )
        slot_bytes = float(total_rows) * slot_elem_bytes
        elements = total_rows * head_count * width
        read_bytes = float(elements * in_bytes) + slot_bytes
        write_bytes = float(raw_tail_rows * head_count * width * in_bytes) + float(comp_rows) * comp_per_row
        return [vector_op(
            op_id=resolved_op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase,
            family=KV_CACHE_WRITE_FAMILY, recipe=QSA_DUAL_CACHE_RECIPE, dtype=resolved_cache_dtype,
            elements=elements, ops_per_element=float(POOL_REDUCE_OPS_PER_ELEMENT),
            read_bytes_override=read_bytes, write_bytes_override=write_bytes,
            shape=(max(total_rows, comp_rows), head_count, width),
            metadata=metadata + (
                ("read_pipe", "aiv"), ("slot_table_bytes", slot_bytes),
                ("slot_table_included_in_hbm", True), ("slot_mapping_count", 1),
                ("compress_ratio", ratio), ("raw_circular_rows", raw_tail_rows),
                ("compressed_rows", comp_rows), ("native_source", QSA_CACHE_SOURCE),
            ),
        )]

    if selected == REGION_SUMMARY_MODE:
        region = max(1, int(resolved_block or DEFAULT_REGION_SUMMARY_BLOCK))
        live_views = (
            tuple(v for v in views if not getattr(v, "padding", False))
            if views is not None else None
        )
        view_counts = (
            tuple(_region_view_counts(v, region) for v in live_views)
            if live_views is not None else None
        )
        if completed_rows is not None:
            summary_rows = max(0, int(completed_rows))
        elif view_counts is not None:
            summary_rows = sum(done for done, _ in view_counts)
        else:
            summary_rows = math.ceil(total_rows / region) if total_rows > 0 else 0
        if view_counts is not None:
            tail_rows = sum(tail for _, tail in view_counts)
        elif raw_rows is not None:
            tail_rows = max(0, int(raw_rows))
        else:
            tail_rows = min(total_rows, max(1, len(requests)) * region)
        slot_bytes = float(summary_rows) * slot_elem_bytes
        read_bytes = float(total_rows * head_count * width * in_bytes) + slot_bytes
        write_bytes = float(summary_rows * head_count * (width * out_elem + scale_bytes) + tail_rows * head_count * width * in_bytes)
        return [vector_op(
            op_id=resolved_op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase,
            family=INDEXER_QUANT_CACHE_FAMILY, recipe=REGION_SUMMARY_RECIPE, dtype=resolved_cache_dtype,
            elements=total_rows * head_count * width, ops_per_element=float(SSMAX_OPS_PER_ELEMENT),
            read_bytes_override=read_bytes, write_bytes_override=write_bytes,
            shape=(max(total_rows, summary_rows), head_count, width),
            metadata=metadata + (
                ("read_pipe", "aiv"), ("slot_table_bytes", slot_bytes),
                ("slot_table_included_in_hbm", True), ("slot_mapping_count", 1),
                ("region_block_size", region), ("summary_rows", summary_rows),
                ("tail_rows", tail_rows), ("summary_reduction", "ssmax"),
                ("native_source", REGION_SUMMARY_SOURCE),
            ),
        )]

    if selected == "c8_indexer_quant_cache":
        group = max(1, int(group_size or width))
        groups = max(1, math.ceil(width / group))
        per_row = float(row_bytes) if row_bytes is not None else head_count * (width * out_elem + groups * scale_bytes)
        slot_bytes, payload = float(written_rows) * slot_elem_bytes, written_rows * head_count * width
        return [vector_op(
            op_id=resolved_op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase,
            family=INDEXER_QUANT_CACHE_FAMILY, recipe=C8_INDEXER_CACHE_RECIPE, dtype=resolved_cache_dtype,
            elements=payload, ops_per_element=float(QUANT_OPS_PER_ELEMENT),
            read_bytes_override=float(payload) * in_bytes + slot_bytes,
            write_bytes_override=float(written_rows) * per_row, shape=(written_rows, head_count, width),
            metadata=metadata + extra_meta + (
                ("native_kind", "aclnnIndexerQuantCache"), ("read_pipe", "aiv"),
                ("kv_ports", (("key", head_count, width, resolved_cache_dtype, per_row),)),
                ("kv_plane_count", 1), ("slot_mapping_count", 1),
                ("slot_table_bytes", slot_bytes), ("slot_table_included_in_hbm", True),
                ("payload_dtype", resolved_cache_dtype), ("scale_dtype", resolved_scale_dtype),
                ("group_size", group), ("single_read_single_write", True),
                ("native_source", SFA_INDEXER_CACHE_SOURCE),
            ),
        )]

    raise ModelingError(f"unsupported_index_cache_write_mode:{mode}")


def _effective_l2(geometry: Geometry) -> float:
    view = getattr(geometry, "admission_memory_view", None)
    if view is not None:
        return float(view.effective_l2_bytes(geometry.rank or 0))
    mechanisms = getattr(geometry, "physical_mechanisms", None)
    hierarchy = getattr(mechanisms, "memory_hierarchy", None)
    if hierarchy is not None:
        return float(hierarchy.effective_l2_bytes)
    return float((geometry.buffers or {}).get("l2", 0))


def _primitive_p50(table: Any, primitive_id: str, metric: str) -> float | None:
    if table is None or primitive_id not in getattr(table, "primitives", ()):
        return None
    band = table.cell(primitive_id).metrics.get(metric)
    if band is None or band.p50 is None or float(band.p50) <= 0.0:
        return None
    return float(band.p50)


def _primitive_params(table: Any, primitive_id: str) -> Mapping[str, Any]:
    if table is None or primitive_id not in getattr(table, "primitives", ()):
        return {}
    return table.cell(primitive_id).parameters or {}


def _view_sector_bytes(view: Any, die: int) -> int:
    """Return the active L2 sector width (bytes) for ``die`` from ``AdmissionMemoryView``."""
    access_spec = view.memory_access_for(die)
    if access_spec is not None:
        spec_sector = int(
            getattr(access_spec, "l2_sector_bytes", 0)
            or getattr(access_spec, "sector_bytes", 0)
            or 0
        )
        if spec_sector > 0:
            return spec_sector
    granule = int(getattr(view, "granule_bytes", 0) or 0)
    return granule if granule > 0 else DEFAULT_CACHE_LINE_BYTES


def _resolve_slot_table_l2_read(
    op: OpSpec,
    geometry: Geometry,
    meta: Mapping[str, Any],
    slot_bytes: float,
    l2_cap: float,
) -> tuple[float, str]:
    """Resolve retained slot-table L2 bytes strictly from runtime residency (never capacity alone)."""
    if slot_bytes <= 0.0 or l2_cap <= 0.0:
        return 0.0, "cold_entry"
    view = getattr(geometry, "admission_memory_view", None)
    die = int(getattr(geometry, "rank", 0) or 0)
    if view is not None:
        raw_key = meta.get("slot_table_reuse_key")
        if isinstance(raw_key, ReuseKey):
            slot_key = raw_key
        else:
            alloc_id = str(meta.get("slot_table_allocation_id") or f"{op.op_id}:slot_mapping")
            ver = int(meta.get("slot_table_version") or 0)
            slot_key = ReuseKey(die=die, backing_allocation=alloc_id, tensor_version=ver)
        prov = view.entry_provenance(slot_key)
        if prov == "none":
            return 0.0, "cold_entry"
        slot_int = int(math.ceil(slot_bytes))
        slot_offset = max(0, int(meta.get("slot_table_offset_bytes") or 0))
        sector = _view_sector_bytes(view, slot_key.die)
        slot_pattern = MemoryAccessPattern(
            tensor_id=slot_key.backing_allocation,
            version=slot_key.tensor_version,
            die=slot_key.die,
            owner=0,
            direction="read",
            pipe="mte2_aiv",
            logical_bytes=slot_int,
            runs=AddressRunPlan(
                runs=(AddressRun(base_byte=slot_offset, rows=1, row_bytes=slot_int, stride_bytes=slot_int),),
                alignment_bytes=1,
                sector_bytes=sector,
            ),
            reuse_key=slot_key,
        )
        hit_bytes, _ = view.preview_access(slot_pattern, aligned_bytes=slot_int)
        retained = min(slot_bytes, float(view.effective_l2_bytes(slot_key.die)), float(max(0, hit_bytes)))
        if retained <= 0.0:
            return 0.0, "cold_entry"
        return retained, f"l2_retained:{prov}"
    explicit_retained = meta.get("slot_table_resident_bytes")
    if explicit_retained is not None:
        retained = min(slot_bytes, l2_cap, max(0.0, float(explicit_retained)))
        return retained, ("explicit_retained" if retained > 0.0 else "cold_entry")
    return 0.0, "cold_entry"


def _resolve_sector_and_write_policy(geometry: Geometry, meta: Mapping[str, Any]) -> tuple[int, bool, bool]:
    """Return ``(sector_bytes, write_allocate, dest_resident)`` from runtime admission view."""
    view = getattr(geometry, "admission_memory_view", None)
    die = int(getattr(geometry, "rank", 0) or 0)
    sector = DEFAULT_CACHE_LINE_BYTES
    write_allocate = True
    dest_resident = False
    if view is not None:
        sector = _view_sector_bytes(view, die)
        write_allocate = bool(view.write_allocate_for(die))
        raw_dest = meta.get("dest_reuse_key")
        dest_alloc = meta.get("dest_allocation_id")
        if isinstance(raw_dest, ReuseKey):
            dest_resident = view.entry_provenance(raw_dest) != "none"
        elif dest_alloc:
            dest_key = ReuseKey(
                die=die,
                backing_allocation=str(dest_alloc),
                tensor_version=int(meta.get("dest_version") or 0),
            )
            dest_resident = view.entry_provenance(dest_key) != "none"
        return sector, write_allocate, dest_resident
    mechanisms = getattr(geometry, "physical_mechanisms", None)
    hierarchy = getattr(mechanisms, "memory_hierarchy", None)
    if hierarchy is not None:
        line_b = int(getattr(hierarchy, "cache_line_bytes", 0) or 0)
        if line_b > 0:
            sector = line_b
        if hasattr(hierarchy, "write_allocate"):
            write_allocate = bool(getattr(hierarchy, "write_allocate"))
    return sector, write_allocate, bool(meta.get("dest_l2_resident", False))


def _resolve_plane_rows(meta: Mapping[str, Any], write_bytes: float, rows: int) -> tuple[tuple[str, float], ...]:
    raw_ports = meta.get("kv_ports")
    if isinstance(raw_ports, (tuple, list)) and raw_ports:
        planes: list[tuple[str, float]] = []
        for entry in raw_ports:
            if isinstance(entry, (tuple, list)) and len(entry) >= KV_PORT_TUPLE_MIN_LEN:
                planes.append((str(entry[0]), max(0.0, float(entry[KV_PORT_ROW_BYTES_INDEX]))))
        if planes:
            return tuple(planes)
    per_row = write_bytes / float(max(1, rows))
    return (("default", max(0.0, per_row)),)


def _plane_partial_rfo_bytes(
    row_bytes: float,
    *,
    offset_bytes: int,
    sector_bytes: int,
    write_allocate: bool,
    dest_resident: bool,
) -> tuple[float, int]:
    """Compute exact partial-sector RFO bytes per row from alignment, sector policy, and residency."""
    row_int = int(math.ceil(row_bytes))
    if row_int <= 0 or sector_bytes <= 0:
        return 0.0, 0
    first_sec = offset_bytes // sector_bytes
    last_sec = (offset_bytes + row_int - 1) // sector_bytes
    touched = last_sec - first_sec + 1
    head_partial = (offset_bytes % sector_bytes) != 0
    tail_partial = ((offset_bytes + row_int) % sector_bytes) != 0
    if touched == 1:
        partial_sectors = 1 if (head_partial or tail_partial) else 0
    else:
        partial_sectors = int(head_partial) + int(tail_partial)
    if not write_allocate or dest_resident or partial_sectors == 0:
        return 0.0, partial_sectors
    return float(partial_sectors * sector_bytes), partial_sectors


def _burst_turn_penalty_bytes(table: Any, row_bytes: float, stride_bytes: int) -> float:
    """Resolve sealed ``P01_datacopy.parameters.burst_turn_penalty`` extra bytes per scattered row."""
    params = _primitive_params(table, "P01_datacopy")
    entries = params.get("burst_turn_penalty")
    if not isinstance(entries, (list, tuple)) or row_bytes <= 0.0:
        return 0.0
    eff_stride = stride_bytes if stride_bytes > 0 else int(
        max(
            row_bytes * 2.0,
            float(params.get("hbm_burst_granule_bytes") or DEFAULT_HBM_BURST_GRANULE_BYTES)
            * SCATTER_DEFAULT_STRIDE_BURST_MULT,
        )
    )
    for item in entries:
        if not isinstance(item, Mapping):
            continue
        min_r = float(item.get("min_row_bytes") or 0.0)
        max_r = item.get("max_row_bytes")
        min_s = float(item.get("min_stride_bytes") or 0.0)
        max_s = item.get("max_stride_bytes")
        if row_bytes < min_r or (max_r is not None and row_bytes > float(max_r)):
            continue
        if eff_stride < min_s or (max_s is not None and eff_stride > float(max_s)):
            continue
        return max(0.0, float(item.get("penalty_bytes") or 0.0))
    return 0.0


def _scatter_hbm_write_cap_bytes_per_ms(
    context: Any,
    planes: tuple[tuple[str, float], ...],
    *,
    offset_bytes: int,
    stride_bytes: int,
    sector_bytes: int,
    write_allocate: bool,
    dest_resident: bool,
) -> float | None:
    """Derive non-compulsory scattered-store HBM service ceiling from P01 burst + alignment + RFO."""
    table = getattr(context, "primitive_table", None)
    if table is None:
        return None
    hbm_write_bps = _primitive_p50(table, "P01_datacopy", "hbm_write_bytes_per_s")
    hbm_rw11_bps = _primitive_p50(table, "P01_datacopy", "hbm_rw11_bytes_per_s")
    base_bps = min(v for v in (hbm_write_bps, hbm_rw11_bps) if v is not None) if (hbm_write_bps or hbm_rw11_bps) else None
    if base_bps is None or base_bps <= 0.0:
        return None
    p01_params = _primitive_params(table, "P01_datacopy")
    burst_granule = max(1, int(p01_params.get("hbm_burst_granule_bytes") or DEFAULT_HBM_BURST_GRANULE_BYTES))
    logical_sum = 0.0
    tx_sum = 0.0
    for _, plane_row in planes:
        if plane_row <= 0.0:
            continue
        logical_sum += plane_row
        burst_aligned = float(math.ceil(plane_row / float(burst_granule)) * burst_granule)
        rfo_b, _ = _plane_partial_rfo_bytes(
            plane_row, offset_bytes=offset_bytes, sector_bytes=sector_bytes,
            write_allocate=write_allocate, dest_resident=dest_resident,
        )
        turn_b = _burst_turn_penalty_bytes(table, plane_row, stride_bytes)
        tx_sum += burst_aligned + rfo_b + turn_b
    if logical_sum <= 0.0 or tx_sum <= 0.0:
        return None
    eff_bps = base_bps * min(1.0, logical_sum / tx_sum)
    return eff_bps / MS_PER_SECOND


def _with_hbm_cap(context: Any, cap_bytes_per_ms: float | None):
    if cap_bytes_per_ms is None or cap_bytes_per_ms <= 0.0:
        return context
    hbm_name = context.resource_names.get("hbm")
    if not hbm_name:
        return context
    base_rate = float(context.rates.get(hbm_name, 0.0))
    if base_rate <= 0.0 or cap_bytes_per_ms >= base_rate:
        return context
    caps = dict(getattr(context, "service_caps", {}) or {})
    prev = caps.get(hbm_name)
    caps[hbm_name] = min(prev, cap_bytes_per_ms) if prev is not None else cap_bytes_per_ms
    return replace(context, service_caps=caps)


def _with_vector_cap(context: Any, cap_ops_per_ms: float | None):
    if cap_ops_per_ms is None or cap_ops_per_ms <= 0.0:
        return context
    vec_name = context.resource_names.get("vector")
    if not vec_name:
        return context
    base_rate = float(context.rates.get(vec_name, 0.0))
    if base_rate <= 0.0 or cap_ops_per_ms >= base_rate:
        return context
    caps = dict(getattr(context, "service_caps", {}) or {})
    prev = caps.get(vec_name)
    caps[vec_name] = min(prev, cap_ops_per_ms) if prev is not None else cap_ops_per_ms
    return replace(context, service_caps=caps)


def _is_arch22_geometry(geometry: Geometry, context: Any) -> bool:
    """True when active execution geometry targets Arch22 (A2/A3, no Arch35 bulk slot-load)."""
    for carrier in (
        context,
        getattr(context, "datapath", None),
        geometry,
        getattr(geometry, "datapath", None),
    ):
        ca = getattr(carrier, "compute_arch", None) if carrier is not None else None
        if ca is None:
            continue
        arch_id = str(getattr(ca, "arch_id", "") or getattr(ca, "preset", "") or "").strip().lower()
        if arch_id:
            return arch_id == ARCH22_PRESET or "2201" in arch_id or "910b" in arch_id
    return False


def _cold_ramp_read_time_ns(table: Any, payload_bytes: float) -> float | None:
    """Interpolate sealed ``P01_datacopy.parameters.payload_ramp_bytes_per_s`` cold read time (ns)."""
    if table is None or payload_bytes <= 0.0:
        return None
    ramp = _primitive_params(table, "P01_datacopy").get("payload_ramp_bytes_per_s")
    if not isinstance(ramp, Mapping):
        return None
    points: list[tuple[float, float]] = []
    for key, entry in ramp.items():
        if not isinstance(key, str) or not key.endswith(COLD_RAMP_KEY_SUFFIX) or not isinstance(entry, Mapping):
            continue
        try:
            bucket_bytes = float(key[:-len(COLD_RAMP_KEY_SUFFIX)]) * BYTES_PER_KIB
        except ValueError:
            continue
        read_bps = float(entry.get("read_bps") or 0.0)
        if bucket_bytes > 0.0 and read_bps > 0.0:
            points.append((bucket_bytes, (bucket_bytes / read_bps) * NS_PER_SECOND))
    if not points:
        return None
    points.sort()
    if payload_bytes <= points[0][0]:
        return points[0][1]
    if payload_bytes >= points[-1][0]:
        last_bytes, last_ns = points[-1]
        hbm_read_bps = _primitive_p50(table, "P01_datacopy", "hbm_read_bytes_per_s") or 0.0
        if hbm_read_bps > 0.0:
            return last_ns + ((payload_bytes - last_bytes) / hbm_read_bps) * NS_PER_SECOND
        return last_ns * (payload_bytes / last_bytes)
    for (s0, t0), (s1, t1) in zip(points, points[1:]):
        if s0 <= payload_bytes <= s1:
            frac = (payload_bytes - s0) / (s1 - s0)
            return t0 + frac * (t1 - t0)
    return points[-1][1]


def _cold_ramp_read_cap_bytes_per_ms(
    table: Any,
    payload_bytes: float,
    *,
    entry_latency_ms: float = 0.0,
    active_owners: int = 1,
    total_aiv_units: int = 1,
) -> float | None:
    """Derive non-compulsory cold HBM read ceiling (B/ms) from sealed P01 payload ramp."""
    if payload_bytes <= 0.0:
        return None
    ramp_ns = _cold_ramp_read_time_ns(table, payload_bytes)
    if ramp_ns is None or ramp_ns <= 0.0:
        return None
    fill_frac = min(1.0, float(max(1, active_owners)) / float(max(1, total_aiv_units)))
    entry_ns = max(0.0, entry_latency_ms) / NS_TO_MS
    effective_ramp_ns = entry_ns + max(0.0, ramp_ns - entry_ns) * fill_frac
    if effective_ramp_ns <= 0.0:
        return None
    return payload_bytes / (effective_ramp_ns * NS_TO_MS)


def _resolve_cold_slot_entry_ms(
    table: Any,
    *,
    is_scatter_nd_update: bool,
    cold_slot_entry: bool,
    active_owners: int = 1,
    total_aiv_units: int = 1,
) -> float:
    """Derive cold blocking slot/indices entry latency (ms) from sealed P01/P11/P13/P15."""
    if table is None:
        return 0.0
    first_issue_ns = _primitive_p50(table, "P15_rts_stars", "aiv_first_issue_ns") or 0.0
    issue_interval_ns = _primitive_p50(table, "P15_rts_stars", "issue_interval_ns") or 0.0
    cold_read_16k_ns = 0.0
    cold_write_16k_ns = 0.0
    if cold_slot_entry:
        p01_params = _primitive_params(table, "P01_datacopy")
        ramp = p01_params.get("payload_ramp_bytes_per_s")
        entry_16k = ramp.get(COLD_READ_RAMP_BUCKET_KEY) if isinstance(ramp, Mapping) else None
        read_16k_bps = float(entry_16k.get("read_bps") or 0.0) if isinstance(entry_16k, Mapping) else 0.0
        write_16k_bps = float(entry_16k.get("write_bps") or 0.0) if isinstance(entry_16k, Mapping) else 0.0
        hbm_read_bps = _primitive_p50(table, "P01_datacopy", "hbm_read_bytes_per_s") or 0.0
        hbm_write_bps = _primitive_p50(table, "P01_datacopy", "hbm_write_bytes_per_s") or 0.0
        if read_16k_bps > 0.0:
            raw_16k_ns = (float(COLD_READ_RAMP_BUCKET_BYTES) / read_16k_bps) * NS_PER_SECOND
            xfer_16k_ns = (
                (float(COLD_READ_RAMP_BUCKET_BYTES) / hbm_read_bps) * NS_PER_SECOND
                if hbm_read_bps > 0.0
                else 0.0
            )
            cold_read_16k_ns = max(0.0, raw_16k_ns - xfer_16k_ns)
        if write_16k_bps > 0.0:
            raw_w_ns = (float(COLD_READ_RAMP_BUCKET_BYTES) / write_16k_bps) * NS_PER_SECOND
            xfer_w_ns = (
                (float(COLD_READ_RAMP_BUCKET_BYTES) / hbm_write_bps) * NS_PER_SECOND
                if hbm_write_bps > 0.0
                else 0.0
            )
            cold_write_16k_ns = max(0.0, raw_w_ns - xfer_w_ns)
    if is_scatter_nd_update:
        # CANN 9.3 ops-nn scatter_nd_update_tiling_regbase.cpp:1086-1088 launches all AIVs
        # (full-die dispatch = first_issue + issue_interval) with SIMT launch on Arch35
        # (scatter_nd_update_simt.h / scatter_nd_update_deterministic_simt.h) or a cross-core
        # SyncAll barrier on Arch22.
        eff_first_ns = first_issue_ns if first_issue_ns > 0.0 else issue_interval_ns
        base_dispatch_ns = max(eff_first_ns, issue_interval_ns) + issue_interval_ns
        cold_rtt_only_ns = max(0.0, cold_read_16k_ns - eff_first_ns) if cold_read_16k_ns > 0.0 else 0.0
        simt_launch_ns = _primitive_p50(table, "P11_simt", "simt_launch_ns") or 0.0
        if simt_launch_ns > 0.0:
            total_ns = base_dispatch_ns + simt_launch_ns + cold_rtt_only_ns
        else:
            barrier_ns = _primitive_p50(table, "P13_crosscore_sync", "mode0_aiv_barrier_ns") or 0.0
            total_ns = base_dispatch_ns + barrier_ns + cold_rtt_only_ns
        return total_ns * NS_TO_MS
    if cold_read_16k_ns <= 0.0:
        return 0.0
    fill_frac = min(1.0, float(max(1, active_owners)) / float(max(1, total_aiv_units)))
    if first_issue_ns > 0.0 and cold_write_16k_ns > 0.0 and fill_frac < 1.0:
        single_aiv_ns = min(cold_read_16k_ns, first_issue_ns + cold_write_16k_ns)
        return (single_aiv_ns + (cold_read_16k_ns - single_aiv_ns) * fill_frac) * NS_TO_MS
    return cold_read_16k_ns * NS_TO_MS


def build_index_cache_writer(op: OpSpec, geometry: Geometry) -> OperatorPlan:
    """[Cohesive-Pipeline] Build a work-conserving AIV row-scatter program for paged cache writes."""
    ub_cap = int((geometry.buffers or {}).get("ub", 0))
    if ub_cap > 0 and ub_cap < MIN_WRITER_UB_BYTES:
        raise ModelingError("index_cache_writer_ub_capacity_insufficient")

    aiv_units = max(1, int(
        (geometry.resource_units or {}).get(
            "vector", max(1, 2 * int(geometry.compute_units or 1))
        )
    ))
    rows = max(1, int(op.local_shape[0]) if op.local_shape else 1)
    active_owners = min(aiv_units, rows, WRITER_AIV_WAVE_UNITS)
    read_bytes = float(op.mte2_bytes)
    write_bytes = float(op.mte3_bytes)
    vec_ops = float(op.vector_ops)
    meta = dict(op.metadata)
    source = meta.get("native_source") or SFA_INDEXER_CACHE_SOURCE
    if read_bytes <= 0.0 and write_bytes <= 0.0 and vec_ops <= 0.0 and float(op.hbm_bytes) <= 0.0:
        return OperatorPlan(
            Work(),
            lambda _ctx: KernelProgram((Stage("empty_cache_write", keep_empty=True),)),
            {
                "execution_class": "vector",
                "active_aiv_owners": 0,
                "l2_slot_table_bytes": 0.0,
                "slot_table_residency": "cold_entry",
                "source_program": source,
            },
            traffic_rewrite_capable=True,
        )

    has_l2 = bool((geometry.rates or {}).get("l2", 0.0)
                  or (geometry.resource_units or {}).get("l2", 0))
    l2_cap = _effective_l2(geometry) if has_l2 else 0.0
    declared_slot = meta.get("slot_table_bytes")
    if declared_slot is not None:
        slot_bytes = min(read_bytes, max(0.0, float(declared_slot)))
    elif meta.get("summary_rows") is not None:
        slot_bytes = min(read_bytes, float(int(meta["summary_rows"]) * SLOT_INDEX_BYTES))
    else:
        slot_bytes = min(read_bytes, float(rows * SLOT_INDEX_BYTES))

    op_hbm = max(0.0, float(op.hbm_bytes))
    slot_included_in_hbm = bool(
        meta.get("slot_table_included_in_hbm", op.family != "cache_store")
    )
    if slot_included_in_hbm:
        l2_read, slot_residency = _resolve_slot_table_l2_read(op, geometry, meta, slot_bytes, l2_cap)
        l2_read = min(l2_read, max(0.0, op_hbm - write_bytes))
        if l2_read <= 0.0:
            l2_read, slot_residency = 0.0, "cold_entry"
    else:
        l2_read, slot_residency = 0.0, "cold_entry"

    gm_total = max(0.0, op_hbm - l2_read)
    gm_write = min(gm_total, write_bytes)
    gm_read = max(0.0, gm_total - gm_write)

    sector_bytes, write_allocate, dest_resident = _resolve_sector_and_write_policy(geometry, meta)
    planes = _resolve_plane_rows(meta, write_bytes, rows)
    offset_bytes = max(0, int(meta.get("dest_offset_bytes") or 0))
    stride_bytes = max(0, int(meta.get("dest_stride_bytes") or 0))
    rfo_per_row = sum(
        _plane_partial_rfo_bytes(
            plane_row, offset_bytes=offset_bytes, sector_bytes=sector_bytes,
            write_allocate=write_allocate, dest_resident=dest_resident,
        )[0]
        for _, plane_row in planes
    )

    rpipe = read_role(geometry.resource_units or {}, aiv=0)
    plan_resources: dict[str, float] = {
        "hbm": gm_total,
        rpipe: read_bytes,
        "mte3": write_bytes,
    }
    if l2_read > 0.0:
        plan_resources["l2"] = l2_read
    if vec_ops > 0.0:
        plan_resources["vector"] = vec_ops
    total_work = Work(resources=plan_resources)
    ub_per_owner = min(ub_cap, MIN_WRITER_UB_BYTES) if ub_cap > 0 else 0
    indexed_source_gather = bool(meta.get("indexed_source_gather", False))
    native_lo = str(meta.get("native_kind") or "").strip().lower()
    is_scatter_nd_update = native_lo in _SCATTER_ND_UPDATE_NATIVE_KINDS
    cold_slot_entry = slot_residency == "cold_entry" and gm_read > 0.0 and slot_bytes > 0.0

    def program(context):
        """[Cohesive-Pipeline] Lower per-owner AIV scatter stages with sealed P01 cold ramp."""
        pipe = read_role(context.resource_names, aiv=0)
        table = getattr(context, "primitive_table", None)
        flag_ms = (_primitive_p50(table, "P12_intracore_flag", "flag_ns") or 0.0) * NS_TO_MS
        cold_entry_ms = _resolve_cold_slot_entry_ms(
            table, is_scatter_nd_update=is_scatter_nd_update, cold_slot_entry=cold_slot_entry,
            active_owners=active_owners, total_aiv_units=aiv_units,
        )
        # Only use gather_v2_cold_surface on actual indexed source reads (never as a blind write proxy).
        read_ctx = context
        if indexed_source_gather and planes:
            mean_row = sum(p_row for _, p_row in planes) / float(len(planes))
            gather_bps = resolve_gather_cold_bw(table, mean_row, scatter=True) if mean_row > 0.0 else None
            if gather_bps is not None and gather_bps > 0.0:
                read_ctx = _with_hbm_cap(context, gather_bps / MS_PER_SECOND)
        else:
            rw11_bps = _primitive_p50(table, "P01_datacopy", "hbm_rw11_bytes_per_s")
            if rw11_bps is not None and rw11_bps > 0.0 and write_bytes > 0.0:
                read_ctx = _with_hbm_cap(context, rw11_bps / MS_PER_SECOND)
            if cold_slot_entry and not is_scatter_nd_update and gm_read > 0.0:
                cold_cap = _cold_ramp_read_cap_bytes_per_ms(
                    table, gm_read, entry_latency_ms=cold_entry_ms,
                    active_owners=active_owners, total_aiv_units=aiv_units,
                )
                read_ctx = _with_hbm_cap(read_ctx, cold_cap)
        write_cap = _scatter_hbm_write_cap_bytes_per_ms(
            context, planes, offset_bytes=offset_bytes, stride_bytes=stride_bytes,
            sector_bytes=sector_bytes, write_allocate=write_allocate, dest_resident=dest_resident,
        )
        write_ctx = _with_hbm_cap(context, write_cap)
        chunk_bytes = max(1, ub_per_owner if ub_per_owner > 0 else MIN_WRITER_UB_BYTES)
        chunks_per_row = sum(
            max(1, math.ceil(plane_row / float(chunk_bytes)))
            for _, plane_row in planes
            if plane_row > 0.0
        ) or 1
        flags_per_chunk = SCATTER_LOOP_FLAGS_PER_CHUNK + (
            SCATTER_QUANT_EXTRA_FLAGS_PER_CHUNK if vec_ops > 0.0 else 0
        )
        # CANN 9.3 per-row CopyOut scalar slot-decode/issue loop (Arch35:
        # scatter_pa_kv_cache_normal_fully_load.h:229-241; Arch22: unpipelined
        # ProcessFullyLoad/Process scatter_pa_kv_cache_normal.h:60-77,102-128).
        plane_count = max(1, sum(1 for _, plane_row in planes if plane_row > 0.0))
        is_arch22 = _is_arch22_geometry(geometry, context)
        slot_issue_flags_per_row = plane_count * SCATTER_COPYOUT_SLOT_ISSUE_FLAGS_PER_ROW_PLANE + (
            ARCH22_UNPIPELINED_ROW_TURN_FLAGS if is_arch22 else 0
        )
        row_copyout_ms = float(chunks_per_row * flags_per_chunk + slot_issue_flags_per_row) * flag_ms

        hbm_name = context.resource_names.get("hbm")
        owner_programs = []
        base_rows, rem_rows = divmod(rows, active_owners)
        for owner in range(active_owners):
            my_rows = base_rows + (1 if owner < rem_rows else 0)
            share = float(my_rows) / float(rows)
            hbm_share = {hbm_name: share} if hbm_name else None
            owned = context.owned(owner, aiv_units, (pipe, "vector", "mte3"))
            alloc = (
                (context.allocate(
                    f"writer_ub_{owner}", "ub", ub_per_owner,
                    unit_group(owner, aiv_units, context.pool_units.get("ub", aiv_units)),
                ),)
                if ("ub" in context.pool_names and ub_per_owner > 0) else ()
            )
            load_res: dict[str, float] = {
                "hbm": gm_read * share,
                pipe: read_bytes * share,
            }
            if l2_read > 0.0:
                load_res["l2"] = l2_read * share
            load_bound = read_ctx.bind(Work(resources=load_res))
            stages = [
                Stage("load_rows", load_bound,
                      acquire=alloc, latency=cold_entry_ms, placement=owned,
                      caps=read_ctx.stage_caps_for(load_bound, share=hbm_share)),
            ]
            prev = "load_rows"
            if vec_ops > 0.0:
                stages.append(Stage(
                    "quantize_or_pool",
                    context.bind(Work(resources={"vector": vec_ops * share})),
                    after=(prev,), placement=owned,
                ))
                prev = "quantize_or_pool"
            owner_gm_write = gm_write * share
            owner_mte3 = write_bytes * share
            if row_copyout_ms > 0.0 and (owner_gm_write > 0.0 or owner_mte3 > 0.0):
                if my_rows == 1:
                    write_bound = write_ctx.bind(Work(resources={
                        "hbm": owner_gm_write,
                        "mte3": owner_mte3,
                    }))
                    stages.append(Stage(
                        "decode_scatter_slots",
                        after=(prev,), latency=row_copyout_ms, placement=owned,
                    ))
                    stages.append(Stage(
                        "scatter_pages",
                        write_bound,
                        after=("decode_scatter_slots",), free=alloc, placement=owned,
                        caps=write_ctx.stage_caps_for(write_bound, share=hbm_share),
                    ))
                else:
                    body_frac = float(my_rows - 1) / float(my_rows)
                    body_gm_write = owner_gm_write * body_frac
                    tail_gm_write = owner_gm_write - body_gm_write
                    body_mte3 = owner_mte3 * body_frac
                    tail_mte3 = owner_mte3 - body_mte3
                    body_bound = write_ctx.bind(Work(resources={
                        "hbm": body_gm_write,
                        "mte3": body_mte3,
                    }))
                    tail_bound = write_ctx.bind(Work(resources={
                        "hbm": tail_gm_write,
                        "mte3": tail_mte3,
                    }))
                    stages.append(Stage(
                        "decode_first_slot",
                        after=(prev,), latency=row_copyout_ms, placement=owned,
                    ))
                    stages.append(Stage(
                        "scatter_pages",
                        body_bound,
                        after=("decode_first_slot",),
                        latency=float(my_rows - 1) * row_copyout_ms,
                        placement=owned,
                        caps=write_ctx.stage_caps_for(body_bound, share=hbm_share),
                    ))
                    stages.append(Stage(
                        "scatter_pages_tail",
                        tail_bound,
                        after=("scatter_pages",), free=alloc, placement=owned,
                        caps=write_ctx.stage_caps_for(tail_bound, share=hbm_share),
                    ))
            else:
                write_bound = write_ctx.bind(Work(resources={
                    "hbm": owner_gm_write,
                    "mte3": owner_mte3,
                }))
                stages.append(Stage(
                    "scatter_pages",
                    write_bound,
                    after=(prev,), free=alloc, placement=owned,
                    caps=write_ctx.stage_caps_for(write_bound, share=hbm_share),
                ))
            owner_programs.append(KernelProgram(tuple(stages)))
        return ParallelProgram(tuple(owner_programs))

    return OperatorPlan(total_work, program, {
        "execution_class": "vector",
        "active_aiv_owners": active_owners,
        "kv_plane_count": len(planes),
        "slot_mapping_count": int(meta.get("slot_mapping_count", 1)),
        "l2_slot_table_bytes": l2_read,
        "slot_table_residency": slot_residency,
        "sector_bytes": sector_bytes,
        "write_allocate": write_allocate,
        "dest_l2_resident": dest_resident,
        "partial_rfo_bytes_per_row": rfo_per_row,
        "source_program": source,
    }, traffic_rewrite_capable=True)


def build_kv_compress_epilog(op: OpSpec, geometry: Geometry) -> OperatorPlan:
    """Build source-backed quantizing vs same-format ``kv_compress_epilog`` plan."""
    meta = dict(op.metadata)
    epilog_work = dict(meta.get("kv_epilog_work") or {})
    epilog_meta = dict(meta.get("cache_epilog") or {})
    native_kind = str(meta.get("native_kind") or epilog_meta.get("kind") or "")
    quantizing = bool(epilog_work.get("quantizing")) if "quantizing" in epilog_work else (
        native_kind in {"aclnnKvCompressEpilog", "aclnnDynamicBlockQuant"}
        or (
            epilog_meta.get("quantized_payload_dtype") is not None
            and str(epilog_meta.get("quantized_payload_dtype")) != str(op.dtype)
        )
    )
    if not quantizing:
        return build_index_cache_writer(op, geometry)

    aiv_units = max(1, int(
        (geometry.resource_units or {}).get(
            "vector", max(1, 2 * int(geometry.compute_units or 1))
        )
    ))
    rows = max(1, int(epilog_work.get("rows") or (op.local_shape[0] if op.local_shape else 1)))
    active_owners = min(aiv_units, rows)
    read_bytes = float(op.mte2_bytes)
    write_bytes = float(op.mte3_bytes)
    vec_ops = float(op.vector_ops)
    gm_total = max(0.0, float(op.hbm_bytes))
    if read_bytes <= 0.0 and write_bytes <= 0.0 and vec_ops <= 0.0 and gm_total <= 0.0:
        return OperatorPlan(
            Work(),
            lambda _ctx: KernelProgram((Stage("empty_kv_compress_epilog", keep_empty=True),)),
            {"execution_class": "vector", "quantizing": True, "active_aiv_owners": 0},
            traffic_rewrite_capable=True,
        )

    alu_per_elem = float(epilog_work.get("alu_ops_per_elem", KV_COMPRESS_ALU_OPS_PER_ELEM))
    red_per_elem = float(epilog_work.get("reduce_ops_per_elem", KV_COMPRESS_REDUCE_OPS_PER_ELEM))
    total_per_elem = max(1.0, alu_per_elem + red_per_elem)
    alu_ops = vec_ops * (alu_per_elem / total_per_elem)
    reduce_ops = max(0.0, vec_ops - alu_ops)
    sync_turns = int(epilog_work.get("sync_turns_per_row", KV_COMPRESS_QUANT_SYNC_FLAGS_PER_ROW))
    gm_write = min(gm_total, write_bytes)
    gm_read = max(0.0, gm_total - gm_write)
    sector_bytes, write_allocate, dest_resident = _resolve_sector_and_write_policy(geometry, meta)
    out_row = float(epilog_work.get("row_bytes") or epilog_meta.get("row_bytes") or (write_bytes / float(rows)))
    offset_bytes = max(0, int(meta.get("dest_offset_bytes") or 0))
    stride_bytes = max(0, int(meta.get("dest_stride_bytes") or 0))
    rpipe = read_role(geometry.resource_units or {}, aiv=0)
    plan_res: dict[str, float] = {"hbm": gm_total, rpipe: read_bytes, "mte3": write_bytes}
    if vec_ops > 0.0:
        plan_res["vector"] = vec_ops
    total_work = Work(resources=plan_res)

    def program(context):
        pipe = read_role(context.resource_names, aiv=0)
        table = getattr(context, "primitive_table", None)
        flag_ns = _primitive_p50(table, "P12_intracore_flag", "flag_ns") or 0.0
        flag_ms = flag_ns * NS_TO_MS
        rw11_bps = _primitive_p50(table, "P01_datacopy", "hbm_rw11_bytes_per_s")
        read_ctx = _with_hbm_cap(context, rw11_bps / MS_PER_SECOND) if rw11_bps else context
        cold_entry_ms = _resolve_cold_slot_entry_ms(
            table,
            is_scatter_nd_update=False,
            cold_slot_entry=gm_read > 0.0,
            active_owners=active_owners,
            total_aiv_units=aiv_units,
        )
        if gm_read > 0.0:
            cold_cap = _cold_ramp_read_cap_bytes_per_ms(
                table, gm_read, entry_latency_ms=cold_entry_ms,
                active_owners=active_owners, total_aiv_units=aiv_units,
            )
            read_ctx = _with_hbm_cap(read_ctx, cold_cap)
        write_cap = _scatter_hbm_write_cap_bytes_per_ms(
            context, (("compressed_kv", out_row),),
            offset_bytes=offset_bytes, stride_bytes=stride_bytes,
            sector_bytes=sector_bytes, write_allocate=write_allocate, dest_resident=dest_resident,
        )
        write_ctx = _with_hbm_cap(context, write_cap)
        p09_per_aiv = _primitive_p50(table, "P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv")
        red_ctx = (
            _with_vector_cap(context, (p09_per_aiv * float(aiv_units)) / MS_PER_SECOND)
            if p09_per_aiv is not None and p09_per_aiv > 0.0
            else context
        )
        hbm_name = context.resource_names.get("hbm")
        vec_name = context.resource_names.get("vector")
        owner_programs = []
        base_rows, rem_rows = divmod(rows, active_owners)
        for owner in range(active_owners):
            my_rows = base_rows + (1 if owner < rem_rows else 0)
            share = float(my_rows) / float(rows)
            hbm_share = {hbm_name: share} if hbm_name else None
            owned = context.owned(owner, aiv_units, (pipe, "vector", "mte3"))
            placed_aivs = len(owned.get(vec_name, ())) if vec_name else 1
            vec_share = {vec_name: float(max(1, placed_aivs)) / float(aiv_units)} if vec_name else None
            in_bound = read_ctx.bind(Work(resources={"hbm": gm_read * share, pipe: read_bytes * share}))
            stages = [
                Stage(
                    "copy_in",
                    in_bound,
                    latency=cold_entry_ms,
                    placement=owned,
                    caps=read_ctx.stage_caps_for(in_bound, share=hbm_share),
                ),
            ]
            prev = "copy_in"
            if reduce_ops > 0.0:
                red_bound = red_ctx.bind(Work(resources={"vector": reduce_ops * share}))
                stages.append(Stage(
                    "group_reduce",
                    red_bound,
                    after=(prev,), placement=owned,
                    caps=red_ctx.stage_caps_for(red_bound, share=vec_share),
                ))
                prev = "group_reduce"
            if alu_ops > 0.0:
                stages.append(Stage(
                    "quant_alu",
                    context.bind(Work(resources={"vector": alu_ops * share})),
                    after=(prev,), placement=owned,
                ))
                prev = "quant_alu"
            sync_ms = float(my_rows * sync_turns) * flag_ms
            out_bound = write_ctx.bind(Work(resources={"hbm": gm_write * share, "mte3": write_bytes * share}))
            stages.append(Stage(
                "copy_out_scatter",
                out_bound,
                after=(prev,), latency=sync_ms, placement=owned,
                caps=write_ctx.stage_caps_for(out_bound, share=hbm_share),
            ))
            owner_programs.append(KernelProgram(tuple(stages)))
        return ParallelProgram(tuple(owner_programs))

    return OperatorPlan(total_work, program, {
        "execution_class": "vector",
        "quantizing": True,
        "active_aiv_owners": active_owners,
        "alu_ops_per_elem": alu_per_elem,
        "reduce_ops_per_elem": red_per_elem,
        "sync_turns_per_row": sync_turns,
        "sector_bytes": sector_bytes,
        "write_allocate": write_allocate,
        "dest_l2_resident": dest_resident,
    }, traffic_rewrite_capable=True)


def build_sharded_candidate_merge(op: OpSpec, geometry: Geometry) -> OperatorPlan:
    """Build source-backed AIV/sort plan for ``_merge_owner_prefix`` vs ``_merge_candidates``."""
    meta = dict(op.metadata)
    merge_work = dict(meta.get("candidate_merge_work") or {})
    exec_unit = str(merge_work.get("execution_unit") or "aiv_vector")
    aiv_units = max(1, int(
        (geometry.resource_units or {}).get(
            "vector", max(1, 2 * int(geometry.compute_units or 1))
        )
    ))
    rows = max(1, int(merge_work.get("tile_rows") or (op.local_shape[0] if op.local_shape else 1)))
    active_owners = min(aiv_units, rows)
    read_bytes = float(op.mte2_bytes)
    write_bytes = float(op.mte3_bytes)
    vec_ops = float(op.vector_ops)
    gm_total = max(0.0, float(op.hbm_bytes))
    gm_write = min(gm_total, write_bytes)
    gm_read = max(0.0, gm_total - gm_write)
    rpipe = read_role(geometry.resource_units or {}, aiv=0)
    plan_res: dict[str, float] = {"hbm": gm_total, rpipe: read_bytes, "mte3": write_bytes}
    if vec_ops > 0.0:
        plan_res["vector"] = vec_ops
    total_work = Work(resources=plan_res)
    presorted = bool(merge_work.get("presorted", meta.get("sharded_presorted", False)))
    return_local = bool(merge_work.get("return_local", True))
    search_iters = max(0, int(merge_work.get("search_iterations", 0)))
    uses_sort_unit = bool(merge_work.get("uses_sort_unit", not presorted))
    sync_turns_per_iter = max(1, int(merge_work.get("sync_turns_per_iter", DEFAULT_MERGE_SYNC_TURNS_PER_ITER)))
    simt_supported = bool(merge_work.get("simt_supported", False))

    def program(context):
        pipe = read_role(context.resource_names, aiv=0)
        table = getattr(context, "primitive_table", None)
        if exec_unit in {"simt", "aiv_simt_stream"} and table is not None and "P11_simt" in getattr(table, "primitives", ()):
            p11_cell = table.cell("P11_simt")
            p11_supported = bool((p11_cell.parameters or {}).get("supported", p11_cell.status != "unsupported"))
            if not p11_supported:
                if exec_unit == "simt":
                    raise ModelingError("sharded_candidate_merge_simt_unsupported_on_arch")
                effective_unit = "aiv_vector"
            else:
                effective_unit = exec_unit
        else:
            effective_unit = exec_unit
        flag_ns = _primitive_p50(table, "P12_intracore_flag", "flag_ns") or 0.0
        flag_ms = flag_ns * NS_TO_MS
        merge_ctx = context
        if uses_sort_unit and table is not None:
            p10_per_aiv = _primitive_p50(table, "P10_sort_topk", "sort_elems_per_s_per_aiv")
            if p10_per_aiv is not None and p10_per_aiv > 0.0:
                merge_ctx = _with_vector_cap(context, (p10_per_aiv * float(aiv_units)) / MS_PER_SECOND)
        rw11_bps = _primitive_p50(table, "P01_datacopy", "hbm_rw11_bytes_per_s")
        io_ctx = _with_hbm_cap(context, rw11_bps / MS_PER_SECOND) if (rw11_bps and effective_unit == "aiv_simt_stream") else context
        hbm_name = context.resource_names.get("hbm")
        vec_name = context.resource_names.get("vector")
        owner_programs = []
        base_rows, rem_rows = divmod(rows, active_owners)
        for owner in range(active_owners):
            my_rows = base_rows + (1 if owner < rem_rows else 0)
            share = float(my_rows) / float(rows)
            hbm_share = {hbm_name: share} if hbm_name else None
            owned = context.owned(owner, aiv_units, (pipe, "vector", "mte3"))
            placed_aivs = len(owned.get(vec_name, ())) if vec_name else 1
            vec_share = {vec_name: float(max(1, placed_aivs)) / float(aiv_units)} if vec_name else None
            load_bound = io_ctx.bind(Work(resources={"hbm": gm_read * share, pipe: read_bytes * share}))
            stages = [
                Stage(
                    "load_candidates",
                    load_bound,
                    placement=owned,
                    caps=io_ctx.stage_caps_for(load_bound, share=hbm_share),
                ),
            ]
            prev = "load_candidates"
            if vec_ops > 0.0:
                iter_sync_ms = (
                    float(my_rows * search_iters * sync_turns_per_iter) * flag_ms
                    if (presorted and return_local)
                    else 0.0
                )
                merge_bound = merge_ctx.bind(Work(resources={"vector": vec_ops * share}))
                stages.append(Stage(
                    "merge_search_or_sort",
                    merge_bound,
                    after=(prev,), latency=iter_sync_ms, placement=owned,
                    caps=merge_ctx.stage_caps_for(merge_bound, share=vec_share),
                ))
                prev = "merge_search_or_sort"
            store_bound = io_ctx.bind(Work(resources={"hbm": gm_write * share, "mte3": write_bytes * share}))
            stages.append(Stage(
                "store_winners",
                store_bound,
                after=(prev,), placement=owned,
                caps=io_ctx.stage_caps_for(store_bound, share=hbm_share),
            ))
            owner_programs.append(KernelProgram(tuple(stages)))
        return ParallelProgram(tuple(owner_programs))

    return OperatorPlan(total_work, program, {
        "execution_class": "vector",
        "active_aiv_owners": active_owners,
        "execution_unit": exec_unit,
        "simt_supported": simt_supported,
        "presorted": presorted,
        "return_local": return_local,
        "search_iterations": search_iters,
        "uses_sort_unit": uses_sort_unit,
    }, traffic_rewrite_capable=True)


def _build_kv_store_or_epilog(op: OpSpec, geometry: Geometry) -> OperatorPlan:
    meta = dict(op.metadata)
    if op.family == KV_COMPRESS_EPILOG_FAMILY or "kv_epilog_work" in meta:
        return build_kv_compress_epilog(op, geometry)
    return build_index_cache_writer(op, geometry)


def recipes() -> dict[str, PlannedRecipe]:
    """Return all registered native index/KV cache writer, epilog, and merge ``PlannedRecipe``s."""
    writer = PlannedRecipe(build_index_cache_writer, traffic_rewrite_capable=True)
    epilog = PlannedRecipe(build_kv_compress_epilog, traffic_rewrite_capable=True)
    store_or_epilog = PlannedRecipe(_build_kv_store_or_epilog, traffic_rewrite_capable=True)
    merge = PlannedRecipe(build_sharded_candidate_merge, traffic_rewrite_capable=True)
    return {
        C8_INDEXER_CACHE_RECIPE: writer,
        SCATTER_PA_KV_RECIPE: writer,
        QSA_DUAL_CACHE_RECIPE: writer,
        REGION_SUMMARY_RECIPE: writer,
        KV_COMPRESS_EPILOG_RECIPE: epilog,
        KV_STORE_RECIPE: store_or_epilog,
        COMPRESSED_STORE_RECIPE: store_or_epilog,
        CACHE_KEY_RECIPE: writer,
        CACHE_VALUE_RECIPE: writer,
        CANDIDATE_MERGE_RECIPE: merge,
    }


__all__ = [
    "C8_INDEXER_CACHE_RECIPE",
    "CANDIDATE_MERGE_RECIPE",
    "KV_COMPRESS_EPILOG_RECIPE",
    "QSA_DUAL_CACHE_RECIPE",
    "REGION_SUMMARY_RECIPE",
    "SCATTER_PA_KV_RECIPE",
    "SLOT_INDEX_BYTES",
    "emit_index_cache_write",
    "build_index_cache_writer",
    "build_kv_compress_epilog",
    "build_sharded_candidate_merge",
    "recipes",
]
