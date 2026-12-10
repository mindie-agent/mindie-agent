# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit index cache quantization and scatter declarations."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.hf_config import canonical_kv_dtype
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_contracts import KvPortGeometry, OpPortContract, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.indexer_call_geometry import (
    is_region_csa_indexer,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.operators import OpSpec

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.workload import RequestView

C8_INDEXER_CACHE_RECIPE = "cann_indexer_quant_cache_c8"


SCATTER_PA_KV_RECIPE = "scatter_pa_kv_cache"


QSA_DUAL_CACHE_RECIPE = "qsa_index_cache_write"


REGION_SUMMARY_RECIPE = "region_summary_cache_update"


REGION_SUMMARY_MODE = "region_summary_update"


INDEXER_QUANT_CACHE_FAMILY = "indexer_quant_cache"


KV_CACHE_WRITE_FAMILY = "kv_cache_write"


SLOT_INDEX_BYTES = 8


QUANT_OPS_PER_ELEMENT = 4


POOL_REDUCE_OPS_PER_ELEMENT = 3


SSMAX_OPS_PER_ELEMENT = 6


DEFAULT_SCALE_GROUP_WIDTH = 128


DEFAULT_REGION_SUMMARY_BLOCK = 8


DEFAULT_QSA_COMPRESS_RATIO = 4


SFA_INDEXER_CACHE_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="vllm_ascend/attention/sfa_v1.py",
    source_sha256="058aeb723a4ef3cdb0e07a5fc0180ec53f8227f62d98710144ecffb9cc66678f",
).to_declaration("cache_write")


SCATTER_PA_KV_SOURCE = SourceRef(
    repository="cann-toolkit",
    revision="9.3.0-20261112_192141454",
    relative_path="include/aclnnop/aclnn_scatter_pa_kv_cache.h",
    source_sha256="a58ed454d3bde31eafb2fea8c87d272571776f9c0079fa143acac1fd05943587",
).to_declaration("cache_write")


QSA_CACHE_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="vllm_ascend/models/qwen4_exp/qsa.py",
    source_sha256="f4881d5e8b3574a39509700eea4b430d357bb7c7e310cf94331953c9cd2069f0",
).to_declaration("cache_write")


REGION_SUMMARY_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="vllm_ascend/models/step5/sparse_attention.py",
    source_sha256="3fabfbd4f115f296472d9c567fec4d243587611dc503cdad2e32b819f4aef4a6",
).to_declaration("cache_write")


def _region_view_counts(view: RequestView, region: int) -> tuple[int, int]:
    """Return ``(summary_rows, tail_rows)`` owned by this rank for one live view."""
    ctx_len = int(view.context)
    raw_ranges = view.query_ranges or ()
    if raw_ranges:
        owned = tuple((int(s), int(e)) for s, e in raw_ranges if int(e) > int(s))
        global_q = max(
            int(view.global_q_len or 0),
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


def _is_arch22_target(runtime: Software | None, machine: Hardware | Device | None) -> bool:
    """True when target architecture is Arch22 (INT8 C8/NZ, no native FP8)."""
    if machine is not None:
        m_fam = str((machine.arch_family if machine is not None else "") or "").strip().upper()
        if m_fam:
            return m_fam in ARCH22_FAMILIES
        compute_arch = machine.compute_arch if isinstance(machine, Device) else None
        if isinstance(machine, Hardware) and machine.dies:
            compute_arch = machine.dies[0].compute_arch
        preset = compute_arch.preset if compute_arch is not None else ""
        if preset:
            return preset == ARCH22_PRESET
    if runtime is not None:
        r_fam = str(declared_field(runtime.metadata, "arch_family").value_or("")).strip().upper()
        if r_fam:
            return r_fam in ARCH22_FAMILIES
    return False


def emit_index_cache_write(
    *, mode: str = "auto", op_id: str = "", prefix: str = "", deps: tuple[str, ...] = (),
    stage: int = 0, layer: int = 0, requests: tuple[str, ...] = (), phase: str = "decode",
    rows: int, completed_rows: int | None = None, raw_rows: int | None = None,
    views: Sequence[RequestView] | None = None, dim: int = 0, index_dim: int | None = None,
    heads: int = 1, input_dtype: str | None = None, cache_dtype: str | None = None,
    scale_dtype: str | None = None, group_size: int = DEFAULT_SCALE_GROUP_WIDTH,
    compress_ratio: int | None = None, block_size: int | None = None,
    owns_index_k: bool | None = None, row_bytes: int | float | None = None,
    value_dim: int | None = None, value_heads: int | None = None,
    value_dtype: str | None = None, value_cache_dtype: str | None = None,
    value_row_bytes: int | float | None = None, slot_dtype: str = "int64",
    plan: LayerPlan | None = None, model: ModelSpec | None = None,
    quant: QuantSpec | None = None, runtime: Software | None = None,
    machine: Hardware | Device | None = None,
) -> list[OpSpec]:
    """[Cohesive-Pipeline] Emit the single native paged index/KV cache write op for a layer."""
    arch22 = _is_arch22_target(runtime, machine)
    resolved_owns = owns_index_k if owns_index_k is not None else (
        bool((plan.owns_index_k if plan is not None else False) or (plan.indexer if plan is not None else False)) if plan is not None else True
    )
    width = int(index_dim if index_dim is not None else dim)
    if not resolved_owns or width <= 0:
        return []
    resolved_op_id = str(op_id or (f"{prefix}.index_store" if prefix else "index_store"))
    total_rows, head_count = max(0, int(rows)), max(1, int(heads))
    written_rows = max(0, int(completed_rows)) if completed_rows is not None else total_rows
    resolved_in_dtype = input_dtype if input_dtype is not None else (model.activation_dtype if model is not None else None)
    if not isinstance(resolved_in_dtype, str) or not resolved_in_dtype.strip():
        raise ModelingError(f"index_cache_writer_input_dtype_required:{resolved_op_id}")
    default_cache = "int8" if arch22 else "fp8_e4m3"
    resolved_cache_dtype = canonical_kv_dtype(cache_dtype or (quant.index_dtype if quant is not None else "") or default_cache)
    if arch22 and resolved_cache_dtype == "fp8_e4m3":
        raise ModelingError("index_cache_writer_fp8_unsupported_on_arch22")
    if resolved_cache_dtype in {"bf16", "fp16", "bfloat16", "float16"}:
        default_scale = "none"
    else:
        default_scale = "fp32"
    resolved_scale_dtype = str(scale_dtype or (quant.index_scale_dtype if quant is not None else None) or default_scale)
    plan_kpool = int((plan.index_kpool if plan is not None else 1) or 1) if plan is not None else 1
    plan_compress = int((plan.compress_ratio if plan is not None else 1) or 1) if plan is not None else 1
    resolved_ratio = int(compress_ratio) if compress_ratio is not None else max(
        1, plan_kpool if (plan.index_kpool_compress if plan is not None else False) else 1, plan_compress
    )
    region_summary = is_region_csa_indexer(plan)
    resolved_block = int(block_size) if block_size is not None else (plan_kpool if region_summary and plan_kpool > 1 else DEFAULT_REGION_SUMMARY_BLOCK)
    in_bytes, out_elem = float(dtype_bytes(resolved_in_dtype)), float(dtype_bytes(resolved_cache_dtype))
    scale_bytes = float(dtype_bytes(resolved_scale_dtype)) if resolved_scale_dtype != "none" else 0.0
    slot_elem_bytes = float(dtype_bytes(slot_dtype))
    selected = _resolve_mode(mode, cache_dtype=resolved_cache_dtype, compress_ratio=resolved_ratio, region_summary=region_summary)
    def lowering(source: DeclarationSource, kind: str = "") -> OpLoweringContract:
        return OpLoweringContract(
            native_source=Slot.of(source),
            native_kind=Slot.of(SymbolName(kind)) if kind else EMPTY_SLOT,
        )

    def plane(port: str, heads: int, width: int, dtype: str, size: float) -> KvPortGeometry:
        return KvPortGeometry(PortName(port), heads, width, DTypeCode(canonical_format(dtype)), Slot.of(int(size)))

    kv_ports: tuple[KvPortGeometry, ...]
    if selected in {"scatter_pa_kv_cache", "bf16_scatter_pa"}:
        key_in_row = float(head_count * width) * in_bytes
        key_out_row = float(row_bytes) if row_bytes is not None else float(head_count * width) * out_elem
        if value_dim is not None and value_dim > 0:
            v_heads = max(1, int(value_heads if value_heads is not None else head_count))
            v_dim = int(value_dim)
            v_in_dt = str(value_dtype or resolved_in_dtype)
            v_out_dt = canonical_kv_dtype(value_cache_dtype or resolved_cache_dtype)
            val_in_row = float(v_heads * v_dim) * float(dtype_bytes(v_in_dt))
            val_out_row = (
                float(value_row_bytes)
                if value_row_bytes is not None
                else float(v_heads * v_dim) * float(dtype_bytes(v_out_dt))
            )
            kv_ports = (
                plane("key", head_count, width, resolved_cache_dtype, key_out_row),
                plane("value", v_heads, v_dim, v_out_dt, val_out_row),
            )
            payload_elems = written_rows * (head_count * width + v_heads * v_dim)
            read_payload = float(written_rows) * (key_in_row + val_in_row)
            write_bytes = float(written_rows) * (key_out_row + val_out_row)
        else:
            kv_ports = (plane("key", head_count, width, resolved_cache_dtype, key_out_row),)
            payload_elems = written_rows * head_count * width
            read_payload = float(written_rows) * key_in_row
            write_bytes = float(written_rows) * key_out_row
        # Exactly one slot_mapping read per invocation regardless of 1 vs 2 planes.
        slot_bytes = float(written_rows) * slot_elem_bytes
        return [vector_op(
            op_id=resolved_op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase,
            family=KV_CACHE_WRITE_FAMILY, recipe=SCATTER_PA_KV_RECIPE, dtype=resolved_cache_dtype,
            elements=int(payload_elems), ops_per_element=0.0,
            read_bytes_override=Slot.of(read_payload + slot_bytes),
            write_bytes_override=Slot.of(write_bytes) if write_bytes is not None else EMPTY_SLOT, shape=Slot.of((written_rows, head_count, width)),
            ports=OpPortContract(kv_ports=kv_ports),
            quant_contract=OpQuantContract(slot_dtype=Slot.of(DTypeCode(slot_dtype))),
            execution=OpExecutionContract(
                attention=OpAttentionContract(kv_plane_count=Slot.of(len(kv_ports)), value_head_dim=Slot.of(int(value_dim or 0))),
                memory=OpMemoryContract(
                    read_pipe=Slot.of("aiv"), key_row_bytes=Slot.of(key_out_row), slot_table_bytes=Slot.of(slot_bytes),
                ),
                lowering=lowering(SCATTER_PA_KV_SOURCE, cann_symbols.ScatterPaKvCache),
            ),
        )]

    if selected == "qsa_dual_pages":
        ratio = max(1, int(resolved_ratio or DEFAULT_QSA_COMPRESS_RATIO))
        live_views = (
            tuple(v for v in views if not v.padding)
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
            read_bytes_override=Slot.of(read_bytes) if read_bytes is not None else EMPTY_SLOT, write_bytes_override=Slot.of(write_bytes) if write_bytes is not None else EMPTY_SLOT,
            shape=Slot.of((max(total_rows, comp_rows), head_count, width)),
            execution=OpExecutionContract(
                attention=OpAttentionContract(
                    compress_ratio=Slot.of(ratio), tail_rows=Slot.of(raw_tail_rows), valid_store_rows=Slot.of(comp_rows),
                ),
                memory=OpMemoryContract(read_pipe=Slot.of("aiv"), slot_table_bytes=Slot.of(slot_bytes)),
                lowering=lowering(QSA_CACHE_SOURCE),
            ),
        )]

    if selected == REGION_SUMMARY_MODE:
        region = max(1, int(resolved_block or DEFAULT_REGION_SUMMARY_BLOCK))
        live_views = (
            tuple(v for v in views if not v.padding)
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
            read_bytes_override=Slot.of(read_bytes) if read_bytes is not None else EMPTY_SLOT, write_bytes_override=Slot.of(write_bytes) if write_bytes is not None else EMPTY_SLOT,
            shape=Slot.of((max(total_rows, summary_rows), head_count, width)),
            quant_contract=OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(resolved_in_dtype)),
                payload_dtype=Slot.of(DTypeCode(resolved_cache_dtype)),
                scale_dtype=Slot.of(DTypeCode(resolved_scale_dtype)) if resolved_scale_dtype != "none" else EMPTY_SLOT,
            ),
            execution=OpExecutionContract(
                attention=OpAttentionContract(
                    kv_block_size=Slot.of(region), valid_store_rows=Slot.of(summary_rows), tail_rows=Slot.of(tail_rows),
                ),
                memory=OpMemoryContract(read_pipe=Slot.of("aiv"), slot_table_bytes=Slot.of(slot_bytes)),
                lowering=lowering(REGION_SUMMARY_SOURCE),
            ),
        )]

    if selected == "c8_indexer_quant_cache":
        group = max(1, int(group_size or width))
        groups = max(1, math.ceil(width / group))
        per_row = float(row_bytes) if row_bytes is not None else head_count * (width * out_elem + groups * scale_bytes)
        slot_bytes = float(written_rows) * dtype_bytes("int32")
        payload = written_rows * head_count * width
        return [vector_op(
            op_id=resolved_op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase,
            family=INDEXER_QUANT_CACHE_FAMILY, recipe=C8_INDEXER_CACHE_RECIPE, dtype=resolved_cache_dtype,
            elements=payload, ops_per_element=float(QUANT_OPS_PER_ELEMENT),
            read_bytes_override=Slot.of(float(payload) * in_bytes + slot_bytes),
            write_bytes_override=Slot.of(float(written_rows) * per_row), shape=Slot.of((written_rows, head_count, width)),
            ports=OpPortContract(kv_ports=(plane("key", head_count, width, resolved_cache_dtype, per_row),)),
            quant_contract=OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(resolved_in_dtype)),
                payload_dtype=Slot.of(DTypeCode(canonical_format(resolved_cache_dtype))), group_size=Slot.of(group),
                scale_dtype=Slot.of(DTypeCode(canonical_format(resolved_scale_dtype))) if resolved_scale_dtype != "none" else EMPTY_SLOT,
                slot_dtype=Slot.of(DTypeCode.INT32),
            ),
            execution=OpExecutionContract(
                attention=OpAttentionContract(kv_plane_count=Slot.of(1)),
                memory=OpMemoryContract(
                    read_pipe=Slot.of("aiv"), slot_table_bytes=Slot.of(slot_bytes),
                    single_read_single_write=Slot.of(True),
                ),
                lowering=lowering(SFA_INDEXER_CACHE_SOURCE, cann_symbols.IndexerQuantCache),
            ),
        )]

    raise ModelingError(f"unsupported_index_cache_write_mode:{mode}")
