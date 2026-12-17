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
  indexer weight terms, pure L1 PLE ``LogicalOpNode`` lowering, and shared-slab pool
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
from enum import StrEnum
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.cache_pools import (
    REGIME_SHARED_SLAB_PRIVATE_AUX,
    _align_up,
    _ceil_div,
    evaluate_hybrid_pool_receipt,
    exact_element_bytes,
)
from mindie_agent.sim.catalog.checkpoint_reader import EngramStorageMode
from mindie_agent.sim.catalog.config import _int
from mindie_agent.sim.catalog.draft_weights import (
    lowrank_hc_draft_head_terms,
    lowrank_hc_draft_terms,
)
from mindie_agent.sim.catalog.hf_value_formats import native_dtype
from mindie_agent.sim.catalog.ops import (
    comm_logical,
    gemm_logical,
    vector_logical,
    with_host_staging_logical,
)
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
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.leaf_linkage import SpeculativeStepContract
from mindie_agent.sim.ir.leaf_specs import (
    CausalConvParams,
    RecurrentKernelSpec,
    SpecializedVectorAbi,
)
from mindie_agent.sim.ir.logical_graph import CaptureIntentSpec, LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpShardingContract, PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import NativeCallDeclaration, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import wire_array, wire_integer
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import (
    MX_SCALE_GROUP_SIZE,
    EngramSpec,
    EngramTableSpec,
    merge_source,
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
    from mindie_agent.sim.schema.model import LayerPlan
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.runtime_contracts import Software
    from mindie_agent.sim.schema.workload import RequestView

MX_GROUP = MX_SCALE_GROUP_SIZE
INT8_SCALE_BYTES = 4
MXFP8_SCALE_BYTES = 1
PLE_HBM_SECTOR_BYTES = 128
PLE_OWNER_CAPACITY_DEFAULT = 64
PLE_FLOAT_FORMATS = frozenset({DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32})
PLE_INT8_LOOKUP_KERNEL = SpecializedVectorAbi.ENGRAM_INT8_LOOKUP.value
DEFAULT_PLE_DIVISOR = 128
PLE_LOOKUP_OPS_PER_ELEM = 2.0
PLE_GATE_WRITE_HC_FACTOR = 2
PLE_NGRAM_IDS_KERNEL = "_ple_ngram_ids_kernel"
PLE_GATE_KERNEL = "_ple_gate_kernel"
PLE_CONV_DECODE_KERNEL = "_ple_conv_decode_kernel"
PLE_CONV_SPEC_KERNEL = "_ple_conv_spec_kernel"

QWEN4_EXP_PLE_SOURCE: dict[str, str] = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="vllm_ascend/models/qwen4_exp/ple.py",
    source_sha256="1327d2f777c8d262696865f0d5ffad1b061826e6f54b8d711a3af14e30f38033",
).to_dict()
_SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_MILLER_RABIN_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


class _PlePhase(StrEnum):
    PREFILL = "prefill"
    DECODE = "decode"
    VERIFY = "verify"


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
    layer_ids = wire_array(c["ple_layer_ids"], "invalid_ple_layer_ids") if "ple_layer_ids" in c else ()
    ple_layers = [wire_integer(v, "catalog_numeric_value_invalid") for v in layer_ids]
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


def _table_marker_format(quant: QuantSpec) -> DTypeCode:
    """Keep the table's physical representation independent of the GEMM recipe."""
    storage = EngramStorageMode(quant.engram_table_mode)
    if storage.device_int8:
        return DTypeCode.INT8
    if storage in {EngramStorageMode.HOST_FP8_E8M0, EngramStorageMode.DEVICE_MXFP8_E8M0}:
        return DTypeCode.MXFP8
    overrides = dict(quant.category_overrides)
    for role in ("ple_table", "engram_table"):
        if role in overrides and "weight_format" in dict(overrides[role]):
            table = quant.for_category(role)
            dtype = (DTypeCode.INT8 if table.weight_format in _PLE_INT8_ALIASES
                     else parse_dtype_code(table.weight_format))
            if dtype is DTypeCode.FP8_E4M3:
                return DTypeCode.MXFP8 if _PLE_SCALE_DTYPES.get(table.scale_format) is DTypeCode.FP8_E8M0 else DTypeCode.INT8
            return dtype
    if set(quant.exclusions).intersection(("ple_table", "engram_table", "ple")):
        return parse_dtype_code(quant.native_format)
    return parse_dtype_code(quant.engram_table_format)


_PLE_INT8_ALIASES = {"w8a8": DTypeCode.INT8}
_PLE_SCALE_DTYPES = {"fp8_e8m0": DTypeCode.FP8_E8M0, "ue8m0": DTypeCode.FP8_E8M0, "e8m0": DTypeCode.FP8_E8M0}


def ple_lookup_format(model: ModelSpec, runtime: Slot[Software] = EMPTY_SLOT) -> DTypeCode:
    """Resolve declared PLE table precision strictly from checkpoint/runtime contracts."""
    if model.quant.present:
        declared = _table_marker_format(model.quant.value)
        if declared in PLE_FLOAT_FORMATS or declared in (DTypeCode.INT8, DTypeCode.MXFP8):
            return declared
    if runtime.present and "ple_quantized_lookup" in runtime.value.lowering_passes:
        raise ModelingError("ple_lookup_format_undeclared")
    native = parse_dtype_code(model.activation_dtype)
    if native in PLE_FLOAT_FORMATS:
        return native
    raise ModelingError("ple_lookup_format_undeclared")


def _ple_owned_hits(lookups: int, tp: int) -> int:
    lookups_i, tp_i = int(lookups), max(1, int(tp))
    if lookups_i <= 0:
        return 0
    return _ceil_div(lookups_i, tp_i)


def _ple_row_bytes(width: int, lookup_format: DTypeCode) -> int:
    width_i = int(width)
    if lookup_format in PLE_FLOAT_FORMATS:
        return exact_element_bytes(width_i, lookup_format)
    if width_i % MX_GROUP:
        raise ModelingError(f"ple_invalid_quant_group_width:{width_i}:{MX_GROUP}")
    scale_bytes = MXFP8_SCALE_BYTES if lookup_format is DTypeCode.MXFP8 else INT8_SCALE_BYTES
    return width_i + _ceil_div(width_i, MX_GROUP) * scale_bytes


def _ple_read_bytes(
    hits_local: int, width: int, lookup_format: DTypeCode, *, sector_aligned: bool = False,
) -> float:
    row_bytes = _ple_row_bytes(width, lookup_format)
    if sector_aligned and row_bytes > 0:
        row_bytes = _align_up(row_bytes, PLE_HBM_SECTOR_BYTES)
    return float(int(hits_local) * row_bytes)


def _ple_owners(tiles: int, aiv_capacity: int) -> int:
    cap = aiv_capacity if aiv_capacity > 0 else PLE_OWNER_CAPACITY_DEFAULT
    return max(1, min(cap, max(1, int(tiles))))


def _ple_conv_lengths(views: Sequence[RequestView], padded_tokens: int, mode: str) -> tuple[int, ...]:
    """Preserve per-request sequence lengths for PLE short-conv instead of folding B>1 into batch=1."""
    lengths = tuple(max(1, int(v.q_len)) for v in views if int(v.q_len) > 0)
    if not lengths:
        return (padded_tokens,) if padded_tokens > 0 else ()
    total = sum(lengths)
    if total < padded_tokens:
        pad = padded_tokens - total
        return (*lengths, pad) if mode == _PlePhase.PREFILL else (*lengths, *(1,) * pad)
    return lengths


def _quantized_ple_call(
    table: EngramTableSpec, tp: int, lookups: int, output: tuple[int, int], act_dtype: str, query_id: str,
    lookup_format: DTypeCode,
) -> NativeCallDeclaration:
    """Declare the per-TP table partition and its FP32 scale plane for selected rows."""
    rows, width = _ceil_div(table.rows, tp), table.width
    mx = lookup_format is DTypeCode.MXFP8
    payload = DTypeCode.FP8_E4M3 if mx else DTypeCode.INT8
    scales = DTypeCode.FP8_E8M0 if mx else DTypeCode.FP32
    return NativeCallDeclaration(
        abi_id=Slot.of(PLE_INT8_LOOKUP_KERNEL), native_kinds=(PLE_INT8_LOOKUP_KERNEL,),
        inputs=(
            TensorGeometry(PortName("weight"), Slot.of(payload), Slot.of((rows, width))),
            TensorGeometry(PortName("scale"), Slot.of(scales), Slot.of((rows, width // MX_GROUP))),
            TensorGeometry(
                PortName("ids"), Slot.of(DTypeCode.INT64), Slot.of((lookups,)),
                producer=Slot.of(NodeId(query_id)), producer_port=Slot.of(PortName("output")),
            ),
        ),
        outputs=(TensorGeometry(PortName("output"), Slot.of(parse_dtype_code(act_dtype)), Slot.of(output)),),
    )


def _build_ple_table_lookup_logical(
    *, prefix: str, table: EngramTableSpec, query_id: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, padded_tokens: int, embed: int, width: int,
    lookups: int, hits_local: int, act_dtype: str, read_bytes: float, tp: int, has_host: bool, aiv_capacity: int,
    lookup_format: DTypeCode,
    capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
) -> LogicalOpNode:
    """Emit pure SSA PLE table lookup ``LogicalOpNode``."""
    token_work = OpTokenWorkContract(table_id=Slot.of(table.table_id), lookups=Slot.of(lookups))
    sharding, provenance = OpShardingContract(tp=Slot.of(tp)), OpaqueProvenance.from_diagnostic("columns_per_table", str(embed // width))
    if has_host:
        host = vector_logical(
            capture_intent=capture_intent,
            op_id=f"{prefix}.ple_host_uva_t{table.table_id}", deps=(query_id,), stage=stage, layer=layer,
            requests=requests, dtype=act_dtype, family="engram_rh2d", phase=mode, shape=(padded_tokens, embed),
            sharding=sharding, provenance=provenance, execution=OpExecutionContract(token_work=token_work),
        )
        return with_host_staging_logical(host, host_read_bytes=read_bytes, transfer_bytes=read_bytes, host_vector_ops=float(lookups * PLE_LOOKUP_OPS_PER_ELEM))
    owners = _ple_owners(hits_local, aiv_capacity)
    lowering = OpLoweringContract(
        invocation_class=Slot.of("vector"), vector_submode=Slot.of("outer_axis_reduction"),
        launched_blocks=Slot.of(owners), active_aivs=Slot.of(owners),
    )
    memory = OpMemoryContract(random_row_cache_line_bytes=Slot.of(read_bytes))
    if lookup_format in {DTypeCode.INT8, DTypeCode.MXFP8}:
        memory = replace(memory, storage_mode=Slot.of("device_int8" if lookup_format is DTypeCode.INT8 else "device_mxfp8"))
        lowering = replace(
            lowering, native_kind=Slot.of(SymbolName(PLE_INT8_LOOKUP_KERNEL)),
            native_implementation=Slot.of(_quantized_ple_call(
                table, tp, lookups, (padded_tokens, embed), act_dtype, query_id, lookup_format,
            )),
        )
    return vector_logical(
        capture_intent=capture_intent,
        op_id=f"{prefix}.ple_device_lookup_t{table.table_id}", deps=(query_id,), stage=stage, layer=layer,
        requests=requests, dtype=act_dtype, family="engram_gather", phase=mode, shape=(padded_tokens, embed),
        sharding=sharding, provenance=provenance,
        execution=OpExecutionContract(
            token_work=replace(token_work, charged_lookups=Slot.of(hits_local)),
            memory=memory, lowering=lowering,
        ),
    )


def _lower_ple_logical(
    *, prefix: str, plan: LayerPlan, stage: int, deps: str, model: ModelSpec, parallel: ParallelSpec,
    quant: QuantSpec, mode: str, padded_tokens: int, views: Sequence[RequestView], runtime: Slot[Software],
    aiv_capacity: int = 0,
    capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT,
) -> tuple[list[LogicalOpNode], str]:
    """Emit pure L1 SSA PLE ``LogicalOpNode``s (hardware-agnostic; zero L1->L3 imports)."""
    if not model.engram.present or not is_ple_engram(model.engram.value):
        raise ModelingError(f"catalog_ple_missing:layer{plan.index}")
    engram = model.engram.value
    engram.validate()
    requests, h, hc_mult = tuple(view.request_id for view in views), int(model.hidden_size), int(plan.hc_mult or 1)
    columns, width = int(engram.columns_per_table), int(engram.width)
    embed, act_dtype = columns * width, str(model.activation_dtype or "").strip()
    act_bytes, lookups = exact_element_bytes(1, act_dtype), max(1, int(padded_tokens) * int(engram.lookups_per_token_per_table))
    lookup_format, hits_local = ple_lookup_format(model, runtime), _ple_owned_hits(lookups, parallel.tp)
    read_bytes, conv_k = _ple_read_bytes(hits_local, width, lookup_format), ple_conv_kernel_size(engram)
    has_host = bool(runtime.value.engram_cpu_offload if runtime.present else False)
    prefill_lengths = tuple(v.logical_q_len for v in views if v.phase == _PlePhase.PREFILL and v.logical_q_len > 0)
    gate_owners = _ple_owners(padded_tokens, aiv_capacity)
    is_spec_decode = mode == _PlePhase.VERIFY or any(not v.padding and v.phase in {_PlePhase.DECODE, _PlePhase.VERIFY} and int(v.q_len) > 1 for v in views)
    nodes, last = list[LogicalOpNode](), ""
    for table in engram.tables:
        if table.layer_id != plan.index:
            continue
        query = vector_logical(
            capture_intent=capture_intent,
            op_id=f"{prefix}.ple_ngram_ids_t{table.table_id}", deps=(deps,), stage=stage, layer=plan.index,
            requests=requests, dtype=DTypeCode.INT64 if lookup_format in {DTypeCode.INT8, DTypeCode.MXFP8} and not has_host else DTypeCode.FP32,
            family="engram_query", phase=mode, shape=(padded_tokens, engram.lookups_per_token_per_table),
            provenance=OpaqueProvenance.from_pairs((("columns_per_table", str(columns)),)),
            execution=OpExecutionContract(
                token_work=OpTokenWorkContract(table_id=Slot.of(table.table_id), lookups=Slot.of(lookups)),
                lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(PLE_NGRAM_IDS_KERNEL))),
            ),
        )
        lookup = _build_ple_table_lookup_logical(
            capture_intent=capture_intent,
            prefix=prefix, table=table, query_id=query.op_id, stage=stage, layer=plan.index, requests=requests,
            mode=mode, padded_tokens=padded_tokens, embed=embed, width=width, lookups=lookups, hits_local=hits_local,
            act_dtype=act_dtype, read_bytes=read_bytes, tp=parallel.tp, has_host=has_host, aiv_capacity=aiv_capacity,
            lookup_format=lookup_format,
        )
        nodes.extend((query, lookup))
        gathered = lookup.op_id
        if parallel.tp > 1:
            reduce = comm_logical(
                capture_intent=capture_intent,
                op_id=f"{prefix}.ple_allreduce_t{table.table_id}", deps=(gathered,), stage=stage,
                layer=plan.index, requests=requests, family="tp_allreduce", phase=mode,
                dtype=act_dtype, shape=(padded_tokens, embed),
            )
            nodes.append(reduce)
            gathered = reduce.op_id
        kv = gemm_logical(
            capture_intent=capture_intent,
            op_id=f"{prefix}.ple_kv_proj_t{table.table_id}", deps=(gathered,), stage=stage, layer=plan.index,
            requests=requests, m=padded_tokens, n=(hc_mult + 1) * h, k=embed, quant=quant, category="ple_proj", phase=mode, family="gemm",
            execution=OpExecutionContract(token_work=OpTokenWorkContract(table_id=Slot.of(table.table_id))),
        )
        gate_ports, conv_ports, gate_id = OpPortContract(), OpPortContract(), f"{prefix}.ple_gate_t{table.table_id}"
        if mode == _PlePhase.PREFILL and prefill_lengths:
            channels = hc_mult * h
            packed, port = TensorLayout.contiguous((len(prefill_lengths), max(prefill_lengths), channels)), PortName("conv_input")
            gate_ports = OpPortContract(tensor_outputs=(
                TensorGeometry(port, Slot.of(DTypeCode(act_dtype)), Slot.of(packed.shape)),
                TensorGeometry(PortName("gate_residual"), Slot.of(DTypeCode(act_dtype)), Slot.of((padded_tokens, channels))),
            ))
            permuted, bits = packed.permute((0, 2, 1)), int(BITS_PER_BYTE * act_bytes)
            conv_ports = OpPortContract(
                input_bindings=Slot.of((PortBindingRecord(NodeId(gate_id), port),)),
                affine_realizations=(AffinePortRealization(port.value, Slot.of(BitAffineIndexMap(permuted.shape, 0, tuple(s * bits for s in permuted.strides), bits))),),
            )
        gate = vector_logical(
            capture_intent=capture_intent,
            op_id=gate_id, deps=(kv.op_id,), stage=stage, layer=plan.index, requests=requests, dtype=act_dtype,
            family="engram_apply", phase=mode, shape=(padded_tokens, PLE_GATE_WRITE_HC_FACTOR * hc_mult * h), ports=gate_ports,
            execution=OpExecutionContract(
                token_work=OpTokenWorkContract(table_id=Slot.of(table.table_id)),
                lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(PLE_GATE_KERNEL)), invocation_class=Slot.of("vector"), vector_submode=Slot.of("outer_axis_reduction"), launched_blocks=Slot.of(gate_owners), active_aivs=Slot.of(gate_owners)),
            ),
        )
        conv_lengths = _ple_conv_lengths(views, padded_tokens, mode)
        max_q = max(conv_lengths, default=1)
        ple_spec = mode != _PlePhase.PREFILL and is_spec_decode
        state_slots = (conv_k - 1) + (max(0, max_q - 1) if ple_spec else 0)
        spec_contract = (
            Slot.of(SpeculativeStepContract(
                method="mtp", step_role="target_verify",
                num_speculative_tokens=max(1, max_q - 1), verify_width=max_q,
                accepted_tokens_expected=float(max_q), transient_slots_per_req=max_q,
                rollback_slots_expected=0.0,
            ))
            if ple_spec
            else EMPTY_SLOT
        )
        conv_lowering = OpLoweringContract() if mode == _PlePhase.PREFILL else OpLoweringContract(native_kind=Slot.of(SymbolName(PLE_CONV_SPEC_KERNEL if is_spec_decode else PLE_CONV_DECODE_KERNEL)))
        conv = vector_logical(
            capture_intent=capture_intent,
            op_id=f"{prefix}.ple_short_conv_t{table.table_id}", deps=(gate.op_id, deps), stage=stage, layer=plan.index,
            requests=requests, dtype=act_dtype, family="conv1d", phase=mode, shape=(padded_tokens, hc_mult * h), ports=conv_ports,
            execution=OpExecutionContract(
                lowering=conv_lowering,
                kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(RecurrentKernelSpec(
                    variant="causal_conv_prefill" if mode == _PlePhase.PREFILL else "causal_conv_update",
                    lengths=conv_lengths, dtype=parse_dtype_code(act_dtype), state_dtype=parse_dtype_code(act_dtype),
                    speculative=spec_contract,
                    causal_conv=Slot.of(CausalConvParams(
                        hc_mult * h, conv_k, "varlen" if mode == _PlePhase.PREFILL else "incremental",
                        activation="silu", state_history_slots=state_slots,
                        seq_lengths=conv_lengths, has_residual_add=True,
                    )),
                )))),
            ),
        )
        nodes.extend((kv, gate, conv))
        last = conv.op_id
        if parallel.pcp > 1 and conv_k > 1 and any(v.phase == _PlePhase.PREFILL for v in views):
            prefill_reqs = sum(1 for v in views if v.phase == _PlePhase.PREFILL)
            pcp_conv = comm_logical(
                capture_intent=capture_intent,
                op_id=f"{prefix}.pcp_ple_conv_state_t{table.table_id}", deps=(last,), stage=stage, layer=plan.index,
                requests=requests, family="allgather", phase=mode, dtype=act_dtype,
                shape=(prefill_reqs * (conv_k - 1), hc_mult * h), sharding=OpShardingContract(group_axis=Slot.of(AxisName("pcp"))),
            )
            nodes.append(pcp_conv)
            last = pcp_conv.op_id
    if not last:
        raise ModelingError(f"catalog_engram_table_not_at_layer:{plan.index}")
    return nodes, last


lower_ple_logical = _lower_ple_logical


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
    "lower_ple_logical",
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
