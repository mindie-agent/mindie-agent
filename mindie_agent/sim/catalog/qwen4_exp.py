# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural PLE, low-rank gated HC, and QSA shared-slab adapters.

[Role]
  Normalize per-layer n-gram conv PLE tables (1-based ``ple_layer_ids``, prime
  head layouts, conv kernel), low-rank gated hyper-connection matrices, QSA
  indexer weight terms, pure L1 PLE ``OpSpec`` lowering, and shared-slab pool
  breakdown delegation to canonical ``catalog.cache_pools.evaluate_hybrid_pool_receipt``.

[Invariants]
  * Zero imports from ``mindie_sim.prediction.*`` (AG010 clean).
  * Zero AG014 model-name comparisons; PLE detection uses structural
    ``storage_kind == 'ple_ngram_conv'`` / ``ple_conv_kernel_size``.
  * Zero hardcoded ``arch_family='A5'``, ``readiness='shipping'``, ``64``-owner
    caps, or silent ``bf16``/``int8`` fallbacks.
  * ``ple_layer_ids`` are one-based; a table's ``layer_id`` is ``ple_id - 1``.

[Timeouts & Locks]
  Pure integer/float arithmetic bounded by layer and head counts; no I/O or locks.

[Side-Effect Policy]
  No filesystem, network, device, or global mutation.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.cache_pools import (
    REGIME_SHARED_SLAB_PRIVATE_AUX,
    _align_up,
    _ceil_div,
    evaluate_hybrid_pool_receipt,
    exact_element_bytes,
)
from mindie_agent.sim.catalog.config import _int
from mindie_agent.sim.catalog.draft_weights import (
    lowrank_hc_draft_head_terms,
    lowrank_hc_draft_terms,
)
from mindie_agent.sim.catalog.hf_value_formats import native_dtype
from mindie_agent.sim.catalog.ops import comm_op, gemm_op, vector_op, with_host_staging
from mindie_agent.sim.catalog.speculative_state import (
    PHASE_DECODE,
)
from mindie_agent.sim.ir.affine_legalize import BITS_PER_BYTE, AffinePortRealization
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    DTypeCode,
    NodeId,
    PortName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.leaf_specs import CausalConvParams, RecurrentKernelSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpShardingContract, PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import wire_array, wire_integer
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import EngramSpec, EngramTableSpec, merge_source
from mindie_agent.sim.schema.operators import (
    OpSpec,
    OwnerMemoryResidency,
    OwnerScheduleSpec,
    SerialPhaseSpec,
)
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.tensors import TensorLayout

from .qwen4_components import (
    DEFAULT_PLE_CONV_KERNEL,
    PLE_STORAGE_KIND,
    is_ple_engram,
    lowrank_hc_head_terms,
    ple_conv_kernel_size,
    ple_gate_terms_by_layer,
    ple_table_terms,
)
from .qwen4_components import (
    is_qwen4_exp_ple as is_qwen4_exp_ple,
)
from .qwen4_components import (
    lowrank_hc_layer_terms as lowrank_hc_layer_terms,
)
from .qwen4_components import (
    ple_conv_state_bytes as ple_conv_state_bytes,
)
from .qwen4_components import (
    qsa_indexer_terms as qsa_indexer_terms,
)

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.workload import RequestView

MX_GROUP = 32
INT8_SCALE_BYTES = 4
MXFP8_SCALE_BYTES = 1
PLE_HBM_SECTOR_BYTES = 128
PLE_OWNER_CAPACITY_DEFAULT = 64
PLE_UVA_RECIPE = "ple_host_uva_lookup"
PLE_QUANTIZED_FORMATS = frozenset({"int8", "mxfp8"})
PLE_FLOAT_FORMATS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
DEFAULT_PLE_DIVISOR = 128
PLE_GATE_OPS_PER_ELEM = 6.0
PLE_LOOKUP_OPS_PER_ELEM = 2.0
PLE_ALLREDUCE_TRAFFIC_FACTOR = 2
PLE_RESIDENCY_DOUBLE_BUFFER = 2
PLE_GATE_READ_HC_FACTOR = 2
PLE_GATE_WRITE_HC_FACTOR = 2
PLE_CONV_OPS_FACTOR = 2
PLE_CONV_BIAS_OPS = 2
PLE_GATE_NORM_OPS_PER_ELEM = 4.0
PLE_GATE_BLEND_OPS_PER_ELEM = 2.0

QWEN4_EXP_PLE_SOURCE: dict[str, str] = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="vllm_ascend/models/qwen4_exp/ple.py",
    source_sha256="1327d2f777c8d262696865f0d5ffad1b061826e6f54b8d711a3af14e30f38033",
).to_dict()
_SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_MILLER_RABIN_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def _is_prime_64(value: int) -> bool:
    if value < 2:
        return False
    for prime in _SMALL_PRIMES:
        if value % prime == 0:
            return value == prime
    exponent = value - 1
    shifts = 0
    while exponent % 2 == 0:
        exponent //= 2
        shifts += 1
    for base in _MILLER_RABIN_BASES:
        if base % value == 0:
            continue
        witness = pow(base, exponent, value)
        if witness in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            witness = pow(witness, 2, value)
            if witness == value - 1:
                break
        else:
            return False
    return True


def _nth_prime_after(start: int, count: int) -> int:
    prime = int(start)
    for _ in range(count):
        candidate = prime + 1
        if candidate <= 2:
            prime = 2
            continue
        if candidate % 2 == 0:
            candidate += 1
        while not _is_prime_64(candidate):
            candidate += 2
        prime = candidate
    return prime


def build_ple_spec(c: Mapping[str, JsonValue]) -> EngramSpec:
    """Build structural ``EngramSpec`` for per-layer n-gram conv PLE tables."""
    ple_layers = [wire_integer(v, "catalog_numeric_value_invalid") for v in wire_array(c.get("ple_layer_ids", []) or [], "invalid_ple_layer_ids")]
    max_ngram = _int(c, "ngram_size")
    heads = _int(c, "heads_per_ngram")
    embed = _int(c, "ple_embed_dim")
    base_rows = _int(c, "ngram_vocab_size_base")
    ngram_heads = (max_ngram - 1) * heads
    if max_ngram < 2 or heads <= 0 or embed <= 0 or ngram_heads <= 0:
        raise ModelingError("model_config_ple_geometry_missing")
    if embed % ngram_heads:
        raise ModelingError("model_config_ple_geometry_missing")
    width = embed // ngram_heads
    divisor = _int(c, "make_ngram_vocab_size_divisible_by", DEFAULT_PLE_DIVISOR)
    conv_k = _int(c, "ple_conv_kernel_size", DEFAULT_PLE_CONV_KERNEL)
    elem_bytes = exact_element_bytes(1, native_dtype(c))
    tables: list[EngramTableSpec] = []
    for index, ple_id in enumerate(ple_layers):
        if ple_id <= 0:
            raise ModelingError("model_config_ple_layer_id_invalid")
        total = 0
        for local_head in range(ngram_heads):
            global_head = index * ngram_heads + local_head
            total += _nth_prime_after(base_rows - 1, global_head + 1)
        tables.append(EngramTableSpec(
            layer_id=ple_id - 1,
            table_id=index,
            rows=_align_up(total, divisor),
            width=width,
        ))
    return EngramSpec(
        tables=tuple(tables),
        max_ngram=max_ngram,
        heads=heads,
        width=width,
        pad_token_id=_int(c, "engram_pad_token_id", 0),
        host_response_bytes=width * elem_bytes,
        source=merge_source(
            QWEN4_EXP_PLE_SOURCE,
            Slot.of({
                "storage_kind": PLE_STORAGE_KIND,
                "ple_layers": str(len(tables)),
                "ple_conv_kernel_size": str(conv_k),
                "ple_embed_dim": str(embed),
            }),
        ),
    )


def _normalize_float_format(raw: str) -> str:
    low = str(raw or "").strip().lower()
    if low in {"bfloat16", "bf16"}:
        return "bf16"
    if low in {"float16", "fp16"}:
        return "fp16"
    if low in {"float32", "fp32"}:
        return "fp32"
    return low


def _table_marker_format(quant: QuantSpec) -> str:
    """Resolve declared PLE table format from checkpoint markers, or ``None``."""
    overrides = dict(quant.category_overrides or ())
    for role in ("ple_table", "engram_table"):
        if role in overrides:
            fields = dict(overrides[role])
            wf = str(fields.get("weight_format", "") or "").lower().replace("-", "_")
            if wf in PLE_FLOAT_FORMATS:
                return _normalize_float_format(wf)
            if wf in {"mxfp8", "mx_fp8", "fp8_e4m3", "fp8"}:
                sf = str(fields.get("scale_format", "") or quant.scale_format or "").lower()
                return "mxfp8" if sf in {"fp8_e8m0", "ue8m0"} or "mx" in wf else "int8"
            if wf in {"int8", "w8a8"}:
                return "int8"
    exclusions = set(quant.exclusions or ())
    if exclusions & {"ple_table", "engram_table", "ple"}:
        native = _normalize_float_format(str(quant.native_format or ""))
        if not native:
            raise ModelingError("ple_lookup_format_undeclared")
        return native
    table_fmt = str(quant.engram_table_format or "").lower().replace("-", "_")
    if table_fmt in PLE_FLOAT_FORMATS:
        return _normalize_float_format(table_fmt)
    if table_fmt in {"mxfp8", "mx_fp8", "fp8_e4m3", "fp8"}:
        sf = str(quant.scale_format or "").lower()
        return "mxfp8" if sf in {"fp8_e8m0", "ue8m0"} else "int8"
    if table_fmt == "int8":
        return "int8"
    return ""


def ple_lookup_format(model: ModelSpec, runtime: Slot[Software] = EMPTY_SLOT) -> str:
    """Resolve declared PLE table precision strictly from checkpoint/runtime contracts."""
    marker_fmt = _table_marker_format(model.quant.value) if model.quant.present else ""
    if marker_fmt in PLE_FLOAT_FORMATS:
        return marker_fmt
    fields = runtime.value.metadata if runtime.present else ()
    declared = str(declared_field(fields, "ple_lookup_format").value_or("") or "").strip().lower()
    pass_active = runtime.present and "ple_quantized_lookup" in runtime.value.lowering_passes
    if declared:
        if declared in PLE_QUANTIZED_FORMATS or declared in PLE_FLOAT_FORMATS:
            return _normalize_float_format(declared)
        raise ModelingError(f"ple_lookup_format_unsupported:{declared}")
    if marker_fmt in PLE_QUANTIZED_FORMATS:
        return marker_fmt
    if pass_active:
        raise ModelingError("ple_lookup_format_undeclared")
    model_native = _normalize_float_format(str(model.activation_dtype or ""))
    if model_native in PLE_FLOAT_FORMATS:
        return model_native
    raise ModelingError("ple_lookup_format_undeclared")


def _ple_owned_hits(lookups: int, tp: int) -> int:
    lookups_i, tp_i = int(lookups), max(1, int(tp))
    if lookups_i <= 0:
        return 0
    return _ceil_div(lookups_i, tp_i)


def _ple_row_bytes(width: int, lookup_format: str) -> int:
    width_i = int(width)
    if lookup_format in PLE_FLOAT_FORMATS:
        return exact_element_bytes(width_i, lookup_format)
    scale_bytes = MXFP8_SCALE_BYTES if lookup_format == "mxfp8" else INT8_SCALE_BYTES
    return width_i + _ceil_div(width_i, MX_GROUP) * scale_bytes


def _ple_read_bytes(
    hits_local: int, width: int, lookup_format: str, *, sector_aligned: bool = False,
) -> float:
    row_bytes = _ple_row_bytes(width, lookup_format)
    if sector_aligned and row_bytes > 0:
        row_bytes = _align_up(row_bytes, PLE_HBM_SECTOR_BYTES)
    return float(int(hits_local) * row_bytes)


def _runtime_aiv_capacity(runtime: Slot[Software]) -> int:
    """Optional hardware AIV core ceiling from runtime metadata; 0 means hardware-unbound."""
    if not runtime.present:
        return 0
    fields = runtime.value.metadata if runtime.present else ()
    raw = declared_field(fields, "aiv_cores").value_or(0) or declared_field(fields, "die_aiv_cores").value_or(0) or 0
    return max(0, wire_integer(raw or 0, "catalog_numeric_value_invalid"))


def _ple_lookup_owner_schedule(
    hits_local: int,
    read_bytes: float,
    write_bytes: float,
    index_ops: float,
    dequant_ops: float,
    row_bytes: int,
    *,
    aiv_capacity: int = 0,
) -> OwnerScheduleSpec:
    cap = aiv_capacity if aiv_capacity > 0 else PLE_OWNER_CAPACITY_DEFAULT
    tiles = max(1, int(hits_local))
    owners = max(1, min(cap, tiles))
    max_tiles = _ceil_div(tiles, owners)
    owner_share = float(max_tiles) / float(tiles)
    per_owner_read = read_bytes * owner_share
    per_owner_write = write_bytes * owner_share
    phases = [
        SerialPhaseSpec("index_address", "vec_alu", index_ops * owner_share, "op"),
        SerialPhaseSpec("table_gather", "mte2", per_owner_read, "bytes"),
    ]
    if dequant_ops > 0.0:
        phases.append(SerialPhaseSpec("table_dequant", "vec_alu", dequant_ops * owner_share, "op"))
    phases.append(SerialPhaseSpec("activation_publish", "mte3", per_owner_write, "bytes"))
    return OwnerScheduleSpec(
        owner_kind="aiv",
        tiling_strategy="lookup_row_owners",
        parallel_axis="lookup_rows",
        work_tiles=tiles,
        launched_owners=owners,
        active_owners=owners,
        total_owners=cap,
        max_tiles_per_owner=max_tiles,
        residency=OwnerMemoryResidency(
            ub_live_bytes=max(
                PLE_HBM_SECTOR_BYTES,
                max_tiles * max(1, row_bytes) * PLE_RESIDENCY_DOUBLE_BUFFER,
            ),
            ub_capacity_bytes=0,
            owner_mte2_bytes=per_owner_read,
            owner_mte3_bytes=per_owner_write,
            shared_hbm_read_bytes=read_bytes,
            shared_hbm_write_bytes=write_bytes,
            l2_admission_mode="bypass",
        ),
        serial_phases=tuple(phases),
        dispatch_envelope_source="L1_structural_ple",
    )


def _ple_gate_owner_schedule(
    padded_tokens: int,
    hc_mult: int,
    hidden: int,
    act_bytes: int,
    read_bytes: float,
    write_bytes: float,
    *,
    aiv_capacity: int = 0,
) -> OwnerScheduleSpec:
    cap = aiv_capacity if aiv_capacity > 0 else PLE_OWNER_CAPACITY_DEFAULT
    rows = max(1, int(padded_tokens))
    owners = max(1, min(cap, rows))
    max_tiles = _ceil_div(rows, owners)
    owner_share = float(max_tiles) / float(rows)
    per_owner_read = read_bytes * owner_share
    per_owner_write = write_bytes * owner_share
    elems_per_owner = float(max_tiles * hc_mult * hidden)
    return OwnerScheduleSpec(
        owner_kind="aiv",
        tiling_strategy="token_row_reduction",
        parallel_axis="token_rows",
        work_tiles=rows,
        launched_owners=owners,
        active_owners=owners,
        total_owners=cap,
        max_tiles_per_owner=max_tiles,
        residency=OwnerMemoryResidency(
            ub_live_bytes=max(PLE_HBM_SECTOR_BYTES, int(hc_mult * hidden * act_bytes)),
            ub_capacity_bytes=0,
            owner_mte2_bytes=per_owner_read,
            owner_mte3_bytes=per_owner_write,
            shared_hbm_read_bytes=read_bytes,
            shared_hbm_write_bytes=write_bytes,
            l2_admission_mode="reuse",
        ),
        serial_phases=(
            SerialPhaseSpec("kv_query_load", "mte2", per_owner_read, "bytes"),
            SerialPhaseSpec("rms_norm_dot", "vec_alu", elems_per_owner * PLE_GATE_NORM_OPS_PER_ELEM, "op"),
            SerialPhaseSpec("gate_blend", "vec_alu", elems_per_owner * PLE_GATE_BLEND_OPS_PER_ELEM, "op"),
            SerialPhaseSpec("gated_store", "mte3", per_owner_write, "bytes"),
        ),
        dispatch_envelope_source="L1_structural_ple",
    )


def _build_ple_table_lookup_op(
    *, prefix: str, table: EngramTableSpec, query_id: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, padded_tokens: int, embed: int,
    width: int, lookups: int, hits_local: int, lookup_format: str,
    act_dtype: str, read_bytes: float, activation_bytes: float, dequant_ops: float,
    tp: int, has_host: bool, aiv_capacity: int,
) -> OpSpec:
    token_work = OpTokenWorkContract(table_id=Slot.of(table.table_id), lookups=Slot.of(lookups))
    sharding = OpShardingContract(tp=Slot.of(tp))
    provenance = OpaqueProvenance.from_diagnostic("columns_per_table", str(embed // width))
    if has_host:
        host = vector_op(
            op_id=f"{prefix}.ple_host_uva_t{table.table_id}", deps=(query_id,),
            stage=stage, layer=layer, requests=requests,
            elements=0, ops_per_element=0.0,
            dtype=act_dtype, family="engram_rh2d", phase=mode,
            recipe=PLE_UVA_RECIPE, shape=Slot.of((padded_tokens, embed)),
            read_bytes_override=Slot.of(0.0), write_bytes_override=Slot.of(0.0),
            sharding=sharding, provenance=provenance,
            execution=OpExecutionContract(token_work=token_work),
        )
        return with_host_staging(
            host, host_read_bytes=read_bytes, transfer_bytes=read_bytes,
            host_vector_ops=float(lookups * PLE_LOOKUP_OPS_PER_ELEM),
        )
    sector_read = _ple_read_bytes(hits_local, width, lookup_format, sector_aligned=True)
    index_pack_ops = float(lookups * PLE_LOOKUP_OPS_PER_ELEM + hits_local * width)
    sched = _ple_lookup_owner_schedule(
        hits_local, sector_read, activation_bytes, index_pack_ops, dequant_ops,
        _ple_row_bytes(width, lookup_format), aiv_capacity=aiv_capacity,
    )
    lookup = vector_op(
        op_id=f"{prefix}.ple_device_lookup_t{table.table_id}", deps=(query_id,),
        stage=stage, layer=layer, requests=requests,
        elements=max(1, padded_tokens * embed),
        ops_per_element=PLE_LOOKUP_OPS_PER_ELEM, dtype=act_dtype,
        family="engram_gather", phase=mode, recipe="ple_device_lookup",
        shape=Slot.of((padded_tokens, embed)),
        read_bytes_override=Slot.of(sector_read),
        write_bytes_override=Slot.of(activation_bytes),
        vector_ops_override=Slot.of(index_pack_ops + dequant_ops),
        sharding=sharding, provenance=provenance,
        execution=OpExecutionContract(
            token_work=token_work,
            lowering=OpLoweringContract(
                invocation_class=Slot.of("vector"), vector_submode=Slot.of("outer_axis_reduction"),
                launched_blocks=Slot.of(sched.launched_owners), active_aivs=Slot.of(sched.active_owners),
            ),
        ),
    )
    return replace(lookup, owner_schedule=Slot.of(sched))


def lower_ple(
    *, prefix: str, plan: LayerPlan, stage: int, deps: str, model: ModelSpec,
    parallel: ParallelSpec, quant: QuantSpec, mode: str, padded_tokens: int,
    views: Sequence[RequestView], runtime: Slot[Software],
) -> tuple[list[OpSpec], str]:
    """Emit pure L1 PLE ``OpSpec``s (hardware-agnostic; zero L1->L3 imports)."""
    if not model.engram.present or not is_ple_engram(model.engram.value):
        raise ModelingError(f"catalog_ple_missing:layer{plan.index}")
    engram = model.engram.value
    engram.validate()
    requests = tuple(view.request_id for view in views)
    h = int(model.hidden_size)
    hc_mult = int(plan.hc_mult or 1)
    columns = int(engram.columns_per_table)
    width = int(engram.width)
    embed = columns * width
    act_dtype = str(model.activation_dtype or "").strip()
    act_bytes = exact_element_bytes(1, act_dtype)
    lookups = max(1, int(padded_tokens) * int(engram.lookups_per_token_per_table))
    lookup_format = ple_lookup_format(model, runtime)
    hits_local = _ple_owned_hits(lookups, parallel.tp)
    read_bytes = _ple_read_bytes(hits_local, width, lookup_format)
    aiv_capacity = _runtime_aiv_capacity(runtime)
    conv_k = ple_conv_kernel_size(engram)
    state_bytes = ple_conv_state_bytes(model, runtime) * max(1, len(views))
    conv_input = float(padded_tokens * hc_mult * h * act_bytes)
    gated_output = float(padded_tokens * hc_mult * h * act_bytes)
    outer_residual = float(padded_tokens * hc_mult * h * act_bytes)
    activation_bytes = float(int(padded_tokens) * columns * width * act_bytes)
    dequant_ops = float(hits_local * width) if lookup_format in PLE_QUANTIZED_FORMATS else 0.0
    has_host = bool(runtime.value.engram_cpu_offload if runtime.present else False)
    prefill_lengths = tuple(view.logical_q_len for view in views
                            if view.phase == "prefill" and view.logical_q_len > 0)
    ops: list[OpSpec] = []
    last = ""
    for table in engram.tables:
        if table.layer_id != plan.index:
            continue
        query = vector_op(
            op_id=f"{prefix}.ple_ngram_ids_t{table.table_id}", deps=(deps,),
            stage=stage, layer=plan.index, requests=requests,
            elements=lookups, ops_per_element=PLE_LOOKUP_OPS_PER_ELEM,
            dtype="fp32", family="engram_query", phase=mode, recipe="ple_ngram_ids",
            shape=Slot.of((padded_tokens, engram.lookups_per_token_per_table)),
            provenance=OpaqueProvenance.from_pairs((("columns_per_table", str(columns)),)),
            execution=OpExecutionContract(token_work=OpTokenWorkContract(table_id=Slot.of(table.table_id), lookups=Slot.of(lookups))),
        )
        ops.append(query)
        lookup = _build_ple_table_lookup_op(
            prefix=prefix, table=table, query_id=query.op_id, stage=stage,
            layer=plan.index, requests=requests, mode=mode,
            padded_tokens=padded_tokens, embed=embed, width=width,
            lookups=lookups, hits_local=hits_local, lookup_format=lookup_format,
            act_dtype=act_dtype, read_bytes=read_bytes, activation_bytes=activation_bytes,
            dequant_ops=dequant_ops, tp=parallel.tp, has_host=has_host,
            aiv_capacity=aiv_capacity,
        )
        ops.append(lookup)
        gathered = lookup.op_id
        if parallel.tp > 1:
            reduce = comm_op(
                op_id=f"{prefix}.ple_allreduce_t{table.table_id}", deps=(gathered,),
                stage=stage, layer=plan.index, requests=requests,
                family="tp_allreduce", phase=mode, recipe="ple_tp_allreduce",
                dtype=act_dtype,
                link_bytes=float(
                    PLE_ALLREDUCE_TRAFFIC_FACTOR * padded_tokens * embed * act_bytes
                    * (parallel.tp - 1) / parallel.tp
                ),
                shape=(padded_tokens, embed),
            )
            ops.append(reduce)
            gathered = reduce.op_id
        kv = gemm_op(
            op_id=f"{prefix}.ple_kv_proj_t{table.table_id}", deps=(gathered,),
            stage=stage, layer=plan.index, requests=requests, m=padded_tokens,
            n=(hc_mult + 1) * h, k=embed, quant=quant, category="ple_proj",
            phase=mode, family="gemm", recipe="ple_kv_proj",
            execution=OpExecutionContract(token_work=OpTokenWorkContract(table_id=Slot.of(table.table_id))),
        )
        gate_read = float((PLE_GATE_READ_HC_FACTOR * hc_mult + 1) * h * padded_tokens * act_bytes)
        gate_write = float(PLE_GATE_WRITE_HC_FACTOR * hc_mult * h * padded_tokens * act_bytes)
        gate_sched = _ple_gate_owner_schedule(
            padded_tokens, hc_mult, h, act_bytes, gate_read, gate_write,
            aiv_capacity=aiv_capacity,
        )
        gate = vector_op(
            op_id=f"{prefix}.ple_gate_t{table.table_id}", deps=(kv.op_id,),
            stage=stage, layer=plan.index, requests=requests,
            elements=max(1, padded_tokens * hc_mult * h),
            ops_per_element=PLE_GATE_OPS_PER_ELEM, dtype=act_dtype,
            family="engram_apply", phase=mode, recipe="ple_gate",
            shape=Slot.of((padded_tokens, PLE_GATE_WRITE_HC_FACTOR * hc_mult * h)),
            read_bytes_override=Slot.of(gate_read),
            write_bytes_override=Slot.of(gate_write),
            execution=OpExecutionContract(token_work=OpTokenWorkContract(table_id=Slot.of(table.table_id)), lowering=OpLoweringContract(invocation_class=Slot.of('vector'), vector_submode=Slot.of('outer_axis_reduction'), launched_blocks=Slot.of(gate_sched.launched_owners), active_aivs=Slot.of(gate_sched.active_owners))),
        )
        gate = replace(gate, owner_schedule=Slot.of(gate_sched))
        conv_ports = OpPortContract()
        if mode == "prefill" and prefill_lengths:
            channels = hc_mult * h
            packed = TensorLayout.contiguous((len(prefill_lengths), max(prefill_lengths), channels))
            port = PortName("conv_input")
            gate = gate.with_ports(replace(gate.ports, tensor_outputs=(
                TensorGeometry(port, Slot.of(DTypeCode(act_dtype)), Slot.of(packed.shape)),
                TensorGeometry(PortName("gate_residual"), Slot.of(DTypeCode(act_dtype)),
                               Slot.of((padded_tokens, channels))),
            )))
            permuted = packed.permute((0, 2, 1))
            bits = int(BITS_PER_BYTE * act_bytes)
            conv_ports = OpPortContract(
                input_bindings=Slot.of((PortBindingRecord(NodeId(gate.op_id), port),)),
                affine_realizations=(AffinePortRealization(
                    port.value, Slot.of(BitAffineIndexMap(permuted.shape, 0,
                                                         tuple(stride * bits for stride in permuted.strides), bits)),
                ),),
            )
        conv = vector_op(
            op_id=f"{prefix}.ple_short_conv_t{table.table_id}",
            deps=(gate.op_id, deps), stage=stage, layer=plan.index,
            requests=requests, elements=max(1, padded_tokens * hc_mult * h),
            ops_per_element=float(PLE_CONV_OPS_FACTOR * conv_k + PLE_CONV_BIAS_OPS),
            dtype=act_dtype, family="conv1d", phase=mode,
            recipe="ple_short_conv", shape=Slot.of((padded_tokens, hc_mult * h)),
            read_bytes_override=Slot.of(conv_input + outer_residual + state_bytes),
            write_bytes_override=Slot.of(gated_output + state_bytes),
            ports=conv_ports,
            execution=OpExecutionContract(kernels=Slot.of(KernelExecutionDeclarations(
                recurrent=Slot.of(RecurrentKernelSpec(
                    variant="causal_conv_prefill" if mode == "prefill" else "causal_conv_update",
                    lengths=(padded_tokens,), dtype=parse_dtype_code(act_dtype), state_dtype=parse_dtype_code(act_dtype),
                    causal_conv=Slot.of(CausalConvParams(
                        hc_mult * h, conv_k, "varlen" if mode == "prefill" else "incremental",
                        activation="none", state_history_slots=conv_k - 1, has_residual_add=True,
                    )),
                )),
            ))),
        )
        ops.extend([kv, gate, conv])
        last = conv.op_id
        if parallel.pcp > 1 and conv_k > 1 and any(v.phase == "prefill" for v in views):
            prefill_reqs = sum(1 for v in views if v.phase == "prefill")
            pcp_conv_bytes = float(
                prefill_reqs * (conv_k - 1) * hc_mult * h * act_bytes
                * (2 * parallel.pcp - 1) / parallel.pcp
            )
            pcp_conv = comm_op(
                op_id=f"{prefix}.pcp_ple_conv_state_t{table.table_id}",
                deps=(last,), stage=stage, layer=plan.index, requests=requests,
                family="allgather", phase=mode, recipe="pcp_ple_conv_state_step",
                dtype=act_dtype,
                link_bytes=pcp_conv_bytes,
                shape=(prefill_reqs * (conv_k - 1), hc_mult * h),
                sharding=OpShardingContract(group_axis=Slot.of(AxisName('pcp'))),
            )
            ops.append(pcp_conv)
            last = pcp_conv.op_id
    if not last:
        raise ModelingError(f"catalog_engram_table_not_at_layer:{plan.index}")
    return ops, last


def qwen4_exp_pool_breakdown(
    model: ModelSpec, parallel: ParallelSpec, sequence_tokens: int, *,
    runtime: Slot[Software] = EMPTY_SLOT, query_tokens: Slot[int] = EMPTY_SLOT,
) -> Slot[JsonObject]:
    """Delegate shared-slab pool breakdown uniformly to canonical ``evaluate_hybrid_pool_receipt``."""
    if not model.engram.present or not is_ple_engram(model.engram.value):
        return EMPTY_SLOT
    if int(parallel.cp or 1) > 1 or int(parallel.pcp or 1) > 1:
        return EMPTY_SLOT
    receipt = evaluate_hybrid_pool_receipt(
        model, parallel, sequence_tokens,
        num_requests=1, runtime=runtime, query_tokens=query_tokens, phase=PHASE_DECODE,
    )
    contract = receipt.contract
    if contract.pool_regime != REGIME_SHARED_SLAB_PRIVATE_AUX:
        return EMPTY_SLOT
    total_pool = float(sum(receipt.total_pool_bytes_by_stage))
    total_reserve = float(sum(receipt.stride_reserve_by_stage))
    total_replay = float(sum(receipt.outside_replay_bytes_by_stage))
    return Slot.of({
        "slot_count": int(sum(contract.local_slot_counts)),
        "manager_block_size": int(contract.normalized_block_size),
        "state_stride": int(contract.main_page_bytes),
        "pool_bytes_per_block": int(sum(receipt.pool_unit_bytes_by_stage)),
        "qsa_blocks": int(receipt.qsa_blocks_per_request),
        "gdn_state_groups": int(sum(contract.mamba_group_counts)),
        "raw_blocks": int(receipt.raw_blocks_per_request),
        "ple_blocks": int(receipt.ple_blocks_per_request),
        "total_pool_blocks": int(receipt.blocks_per_request),
        "private_ple_bytes": float(receipt.per_request_ple_page_bytes if sequence_tokens > 0 else 0),
        "total_pool_bytes": total_pool,
        "stride_reserve_bytes": total_reserve,
        "outside_replay_bytes": total_replay,
    })


__all__ = (
    "build_ple_spec",
    "is_qwen4_exp_ple",
    "lower_ple",
    "ple_lookup_format",
    "ple_table_terms",
    "ple_gate_terms_by_layer",
    "lowrank_hc_layer_terms",
    "lowrank_hc_head_terms",
    "lowrank_hc_draft_terms",
    "lowrank_hc_draft_head_terms",
    "qsa_indexer_terms",
    "ple_conv_state_bytes",
    "qwen4_exp_pool_breakdown",
)
