# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Plan sparse KV offload memory and deployment declarations."""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING, Protocol, TypedDict

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.symbols import CANN_ARCH22_BINARY_SUPPORT
from mindie_agent.sim.catalog.cache import index_row_bytes, packed_region_row_bytes
from mindie_agent.sim.catalog.speculative_state import resolve_speculative_query_tokens
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.prediction.frontend.sparse_builders import strip_case as strip_case
from mindie_agent.sim.schema.case import (
    LayerIntEntry,
    Software,
    SparseKvOffloadBudgetSpec,
    SparseKvOffloadOptions,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import project_json, wire_array, wire_integer, wire_number
from mindie_agent.sim.schema.model_types import CachePageGroupSpec
from mindie_agent.sim.schema.stack import StackValue

if TYPE_CHECKING:
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec, WorkloadSpec


class SparseOffloadConfig:
    """Structured accessor over projected sparse KV offload budget payloads."""

    def __init__(self, source: StackValue | None) -> None:
        self._source = source if isinstance(source, Mapping) else {}

    def __contains__(self, key: str) -> bool:
        return key in self._source

    def items(self) -> Iterable[tuple[str, StackValue]]:
        return self._source.items()

    def entry(self, key: str) -> Slot[StackValue]:
        value = self._source.get(key)
        return EMPTY_SLOT if value is None or value is JsonNull.NULL else Slot.of(value)

    def record(self, key: str) -> SparseOffloadConfig:
        return SparseOffloadConfig(self._source.get(key))

    def number(self, key: str, default: float = 0.0) -> float:
        value = self.entry(key).value_or(default)
        if isinstance(value, (int, float, str)):
            return float(value)
        raise ModelingError(f"sparse_offload_config_number_expected:{key}")

    def integer(self, key: str, default: int = 0) -> int:
        return int(self.number(key, default))

    def flag(self, key: str) -> bool:
        return bool(self.entry(key).value_or(False))

    def text(self, key: str) -> str:
        value = self.entry(key).value_or("")
        if isinstance(value, str):
            return value
        raise ModelingError(f"sparse_offload_config_text_expected:{key}")

    @staticmethod
    def _integer_row(value: StackValue) -> tuple[int, ...]:
        if isinstance(value, (list, tuple)) and all(isinstance(item, int) for item in value):
            return tuple(item for item in value if isinstance(item, int))
        raise ModelingError("sparse_offload_config_integer_row_expected")

    def shape(self, key: str) -> tuple[int, ...]:
        return self._integer_row(self.entry(key).value_or(()))

    def rows(self, key: str) -> tuple[tuple[int, ...], ...]:
        value = self.entry(key).value_or(())
        if isinstance(value, (list, tuple)):
            return tuple(self._integer_row(row) for row in value)
        raise ModelingError(f"sparse_offload_config_integer_rows_expected:{key}")

    def json_fields(self) -> JsonObject:
        return {key: project_json(value) for key, value in self._source.items()}


class _SparseOffloadSelection(Protocol):
    @property
    def options(self) -> Mapping[str, JsonValue | None]: ...


class _SparseOffloadOptions(TypedDict):
    dram_size_per_dp_gb: float
    topk_buffer_size: int
    miss_rate: int | float | str
    use_fused_copy_sfa: bool
    use_fused_overlap: bool
    keep_device_kv_cache: bool
    store_index_k_on_host: bool
    layerwise_kv_offload: bool
    num_shared_layers: int
    soc_family: str | None
    page_size: int


class SparseOffloadBudget(TypedDict):
    implementation: str
    options: _SparseOffloadOptions
    tp: int
    tp_groups: tuple[tuple[int, ...], ...]
    offload_layers: tuple[int, ...]
    offload_layers_by_stage: tuple[tuple[int, ...], ...]
    full_indexer_layers: tuple[int, ...]
    shared_indexer_layers: tuple[int, ...]
    kv_row_bytes: int
    index_row_bytes: int
    kv_row_bytes_by_layer: dict[int, int]
    index_row_bytes_by_layer: dict[int, int]
    block_size: int
    topk_buffer_size: int
    copy_sfa_pool_capacity: int
    topk_buffer_rows: int
    topk_buffer_width: int
    topk_buffer_bytes_per_layer: int
    lru_table_bytes_per_layer: int
    slot_map_bytes_per_layer: int
    static_npu_bytes_per_offload_layer: int
    static_npu_bytes_per_stage_rank: tuple[float, ...]
    dram_pool_bytes_per_dp: int
    dram_alignment_reserve_bytes: int
    usable_dram_bytes_per_dp: int
    usable_dram_bytes_per_layer: int
    dram_block_bytes: int
    dram_limit_blocks: int
    dram_max_tokens_per_dp: int
    workload_limit_blocks: int
    active_npu_kv_layers: int
    h2d_effective_bw_gbps: float
    d2h_effective_bw_gbps: float
    h2d_alpha_us: float | None
    d2h_alpha_us: float | None
    hardware_support: dict[str, JsonValue]
    source: _MemfabricSource


class _MemfabricSource(TypedDict):
    repository: str
    version: str
    kernels: tuple[str, ...]
    caller: str


def sparse_miss_fraction(value: int | float | str | Fraction) -> Fraction:
    """Interpret wire decimals exactly before multiplying them by a token count."""
    try:
        fraction = Fraction(str(value))
    except (ValueError, ZeroDivisionError) as error:
        raise ModelingError("sparse_kv_offload_miss_rate_must_be_in_0_1") from error
    if not 0 <= fraction <= 1:
        raise ModelingError("sparse_kv_offload_miss_rate_must_be_in_0_1")
    return fraction


def _resolve_options(raw_options: Mapping[str, JsonValue | None] | None) -> _SparseOffloadOptions:
    raw = dict(raw_options or {})
    def option(key: str, default: JsonValue) -> JsonValue:
        value = raw.get(key, default)
        return JsonNull.NULL if value is None else value

    def integer(key: str, default: int) -> int:
        return wire_integer(project_json(option(key, default)), f"sparse_kv_offload_invalid_option:{key}")

    def number(key: str, default: float) -> float:
        return wire_number(project_json(option(key, default)), f"sparse_kv_offload_invalid_option:{key}")

    def flag(key: str, default: bool) -> bool:
        value = option(key, default)
        return value is not JsonNull.NULL and bool(value)

    soc = option("soc_family", JsonNull.NULL)
    miss_rate = option("miss_rate", DEFAULT_OPTIONS["miss_rate"])
    if isinstance(miss_rate, bool) or not isinstance(miss_rate, (int, float, str)):
        raise ModelingError("sparse_kv_offload_invalid_option:miss_rate")
    sparse_miss_fraction(miss_rate)
    opts: _SparseOffloadOptions = {
        "dram_size_per_dp_gb": number("dram_size_per_dp_gb", DEFAULT_OPTIONS["dram_size_per_dp_gb"]),
        "topk_buffer_size": integer("topk_buffer_size", DEFAULT_OPTIONS["topk_buffer_size"]),
        "miss_rate": miss_rate,
        "use_fused_copy_sfa": flag("use_fused_copy_sfa", DEFAULT_OPTIONS["use_fused_copy_sfa"]),
        "use_fused_overlap": flag("use_fused_overlap", DEFAULT_OPTIONS["use_fused_overlap"]),
        "keep_device_kv_cache": flag("keep_device_kv_cache", DEFAULT_OPTIONS["keep_device_kv_cache"]),
        "store_index_k_on_host": flag("store_index_k_on_host", DEFAULT_OPTIONS["store_index_k_on_host"]),
        "layerwise_kv_offload": flag("layerwise_kv_offload", DEFAULT_OPTIONS["layerwise_kv_offload"]),
        "num_shared_layers": integer("num_shared_layers", DEFAULT_OPTIONS["num_shared_layers"]),
        "soc_family": None if soc is JsonNull.NULL else str(soc),
        "page_size": integer("page_size", DEFAULT_OPTIONS["page_size"]),
    }
    if opts["dram_size_per_dp_gb"] <= 0:
        raise ModelingError("sparse_kv_offload_requires_positive_dram_size_per_dp_gb")
    topk_buffer_size = int(opts["topk_buffer_size"])
    if topk_buffer_size <= 0:
        raise ModelingError("sparse_kv_offload_requires_positive_topk_buffer_size")
    if int(opts["num_shared_layers"]) < 1:
        raise ModelingError("sparse_kv_offload_num_shared_layers_must_be_positive")
    if int(opts["page_size"]) < 1:
        raise ModelingError("sparse_kv_offload_page_size_must_be_positive")
    # Resolve effective decode sparse-offload mode once for validation, budgeting, and lowering.
    if opts["use_fused_overlap"]:
        opts["use_fused_copy_sfa"] = False
    if opts["layerwise_kv_offload"] and "use_fused_copy_sfa" not in raw:
        opts["use_fused_copy_sfa"] = False
    if opts["layerwise_kv_offload"] and "use_fused_overlap" not in raw:
        opts["use_fused_overlap"] = False
    if opts["use_fused_copy_sfa"] and (topk_buffer_size < COPY_SFA_MIN_TOPK_BUFFER_SIZE
            or topk_buffer_size % COPY_SFA_TOPK_BUFFER_ALIGNMENT != 0):
        raise ModelingError("sparse_kv_offload_copy_sfa_requires_topk_buffer_ge_2048_aligned_256")
    return opts


def _machine_channel_spec(machine: Hardware | None, channel: str) -> tuple[float | None, float | None]:
    channels = dict((machine.transfer_channels if machine is not None else ()) or ())
    entry = dict(channels.get(channel, ()) or ())
    bw = entry.get("effective_uni_bw_gbps")
    alpha = entry.get("alpha_us")
    bw_val = float(bw) if isinstance(bw, (int, float)) and bw > 0 else None
    alpha_val = float(alpha) if isinstance(alpha, (int, float)) and alpha >= 0 else None
    return bw_val, alpha_val


def sparse_kv_offload_memory_budget(
    model: ModelSpec,
    runtime: Software,
    machine: Hardware | None,
    workload: WorkloadSpec | None = None,
    options: Mapping[str, JsonValue | None] | None = None,
    *,
    shipping_available: Callable[[str, str], bool] | None = None,
) -> SparseOffloadBudget:
    """[Cohesive-Pipeline] Derive NPU HBM vs. MemFabric Host DRAM capacity and static buffer budgets."""
    opts = _resolve_options(options)
    mla_layers = tuple(
        p for p in model.layer_plans
        if p.attention == "mla" and str(p.mla_variant or "") == "latent_mla"
    )
    indexed_layers = tuple(p for p in mla_layers if p.index_topk > 0)
    layerwise = bool(opts["layerwise_kv_offload"])
    if not indexed_layers and not layerwise:
        raise ModelingError("sparse_kv_offload_requires_indexed_mla_or_layerwise_offload")

    offload_plans = mla_layers if layerwise else indexed_layers
    offload_layers = tuple(p.index for p in offload_plans)
    full_indexer_layers = tuple(p.index for p in indexed_layers if p.owns_index_k)
    shared_indexer_layers = tuple(
        p.index for p in indexed_layers if not p.owns_index_k and p.topk_owner_layer_id >= 0
    )

    kv_row_bytes_by_layer: dict[int, int] = {}
    index_row_bytes_by_layer: dict[int, int] = {}
    for layer_plan in offload_plans:
        kv_elements = layer_plan.cache_row_elements or (
            layer_plan.kv_lora_rank + layer_plan.qk_rope_head_dim
        )
        kv_row_bytes_by_layer[layer_plan.index] = int(
            packed_region_row_bytes(model, "mla_kv", kv_elements, plan=Slot.of(layer_plan) if layer_plan is not None else EMPTY_SLOT)
        )
        index_row_bytes_by_layer[layer_plan.index] = (
            int(index_row_bytes(model, layer_plan.index_dim))
            if layer_plan.index_dim > 0 else 0
        )
    kv_row_bytes = kv_row_bytes_by_layer[offload_layers[0]]
    idx_row_bytes = index_row_bytes_by_layer[offload_layers[0]]

    block_size = int(runtime.kv_block_size or opts["page_size"])
    max_seqs = int(runtime.max_num_seqs)
    max_model_len = int(runtime.max_model_len)
    max_blocks_per_req = (max_model_len + block_size - 1) // block_size
    topk_buffer_size = int(opts["topk_buffer_size"])

    pool_cap = copy_sfa_pool_capacity(max_seqs)
    decode_hot_buffer = (not layerwise) or bool(opts["use_fused_copy_sfa"]) or bool(opts["use_fused_overlap"])
    if not decode_hot_buffer:
        topk_rows = 0
        buffer_width = 0
        topk_buffer_bytes_per_layer = 0
        lru_bytes_per_layer = 0
        slot_map_bytes_per_layer = 0
    elif opts["use_fused_copy_sfa"]:
        topk_rows = 2 * pool_cap
        buffer_width = topk_buffer_size + 2 * block_size
        topk_buffer_bytes_per_layer = topk_rows * buffer_width * kv_row_bytes
        lru_bytes_per_layer = pool_cap * topk_buffer_size * OFFLOAD_INDEX_ELEMENT_BYTES
        slot_map_bytes_per_layer = pool_cap * max_blocks_per_req * block_size * OFFLOAD_INDEX_ELEMENT_BYTES
    else:
        acceptance = runtime.mtp_acceptance_length.value if runtime.mtp_acceptance_length.present else None
        decode_width = (
            resolve_speculative_query_tokens(runtime)
            if acceptance is None else max(1, math.ceil(acceptance))
        )
        topk_rows = min(int(runtime.max_num_batched_tokens), max_seqs * decode_width)
        buffer_width = topk_buffer_size
        topk_buffer_bytes_per_layer = topk_rows * buffer_width * kv_row_bytes
        lru_bytes_per_layer = 0
        slot_map_bytes_per_layer = 0

    static_npu_bytes_per_offload_layer = (
        topk_buffer_bytes_per_layer + lru_bytes_per_layer + slot_map_bytes_per_layer
    )
    p = runtime.parallel
    counts = runtime.pp_layer_partition.value_or(()) or tuple(
        model.layers // p.pp + int(stage < model.layers % p.pp) for stage in range(p.pp)
    )
    layer_stage = tuple(stage for stage, count in enumerate(counts) for _ in range(count))
    static_npu_bytes_per_stage = [0.0] * p.pp
    full_indexer_set = frozenset(full_indexer_layers)
    for layer_idx in offload_layers:
        layer_topk = (topk_rows * buffer_width * kv_row_bytes_by_layer[layer_idx]) if decode_hot_buffer else 0
        layer_lim = (lru_bytes_per_layer + slot_map_bytes_per_layer) if layer_idx in full_indexer_set else 0
        static_npu_bytes_per_stage[layer_stage[layer_idx]] += float(layer_topk + layer_lim)
    die_ranks = tuple(int(d.rank) for d in ((machine.dies if machine is not None else ()) or ()))
    tp_groups = (
        tuple(die_ranks[i:i + max(1, int(p.tp))] for i in range(0, len(die_ranks), max(1, int(p.tp))))
        if die_ranks else ()
    )

    # MemFabric Scene.SHARED Host DRAM pool per DP replica (shared across TP ranks).
    bytes_per_gib: int = 1024 ** GIB_EXPONENT
    dram_pool_bytes_per_dp = int(float(opts["dram_size_per_dp_gb"]) * bytes_per_gib)
    dram_alignment_reserve_bytes = len(offload_layers) * HOST_BUFFER_POOLS * 2 * 1024 * 1024
    usable_dram_bytes_per_dp = max(0, dram_pool_bytes_per_dp - dram_alignment_reserve_bytes)
    usable_dram_per_layer = usable_dram_bytes_per_dp // max(1, len(offload_layers))
    dram_block_bytes = block_size * kv_row_bytes
    total_dram_block_bytes = sum(block_size * kv_row_bytes_by_layer[idx] for idx in offload_layers)
    dram_limit_blocks = max(0, usable_dram_bytes_per_dp // max(1, total_dram_block_bytes) - 1)
    dram_max_tokens_per_dp = dram_limit_blocks * block_size

    workload_blocks = max_seqs * max_blocks_per_req
    if workload is not None and workload.requests:
        req_blocks = sum(
            (r.prompt_tokens + r.output_tokens + block_size - 1) // block_size
            for r in workload.requests
        )
        workload_blocks = max(workload_blocks, req_blocks)

    independent_layers = model.layers - len(offload_layers)
    num_shared_layers = int(opts["num_shared_layers"])
    offload_by_stage: list[list[int]] = [[] for _ in range(p.pp)]
    for layer_idx in offload_layers:
        stage_idx = layer_stage[layer_idx] if 0 <= layer_idx < len(layer_stage) else p.pp - 1
        offload_by_stage[stage_idx].append(layer_idx)
    offload_layers_by_stage = tuple(tuple(stage_layers) for stage_layers in offload_by_stage)
    active_npu_kv_layers = (
        independent_layers + sum(min(num_shared_layers, len(stage_layers)) for stage_layers in offload_layers_by_stage)
        if layerwise else (model.layers if opts["keep_device_kv_cache"] else 0)
    )

    arch_family = (machine.arch_family if machine is not None else "generic")
    soc_family = opts["soc_family"] or (
        "Ascend950" if arch_family == "A5" else "Ascend910_93" if arch_family == "A3" else "Ascend910B"
    )
    h2d_bw_gbps, h2d_alpha_us = _machine_channel_spec(machine, "h2d")
    d2h_bw_gbps, d2h_alpha_us = _machine_channel_spec(machine, "d2h")
    if h2d_bw_gbps is None or d2h_bw_gbps is None:
        raise ModelingError("sparse_kv_offload_host_channel_bw_missing")

    arch_upper = str(arch_family or "").strip().upper()
    if arch_upper not in {"A2", "A3", "A5"}:
        indexer_shipping = False
        sfa_shipping = False
        abi_verification = "unprobed_non_ascend_arch"
    elif shipping_available is not None:
        indexer_shipping = shipping_available(cann_symbols.LightningIndexer, arch_upper)
        sfa_shipping = shipping_available(cann_symbols.SparseFlashAttention, arch_upper)
        abi_verification = "verified_via_probed_abi_registry"
    else:
        indexer_shipping = False
        sfa_shipping = False
        abi_verification = "unprobed_abi_registry_missing"
    hardware_support: dict[str, JsonValue] = {
        "soc_family": soc_family,
        "arch_family": arch_family,
        "abi_verification": abi_verification,
        "memfabric_acc_offload": "host_gva_dma_modeled",
        "npu_lightning_indexer": (
            "probed_abi_shipping" if indexer_shipping else "native_indexer_modeled"
        ),
        "npu_sparse_flash_attention": (
            "probed_abi_shipping" if sfa_shipping else "native_sfa_modeled"
        ),
        "fused_lightning_indexer_manage": (
            CANN_ARCH22_BINARY_SUPPORT if arch_family in {"A2", "A3"} else "analytical_model"
        ),
        "copy_sfa_attention": (
            CANN_ARCH22_BINARY_SUPPORT if arch_family in {"A2", "A3"} else "analytical_model"
        ),
        "fused_sparse_attention_overlap": "ascendc_overlap_modeled",
    }

    return {
        "implementation": IMPLEMENTATION, "options": opts, "tp": int(p.tp),
        "tp_groups": tp_groups, "offload_layers": offload_layers,
        "offload_layers_by_stage": offload_layers_by_stage,
        "full_indexer_layers": full_indexer_layers, "shared_indexer_layers": shared_indexer_layers,
        "kv_row_bytes": kv_row_bytes, "index_row_bytes": idx_row_bytes,
        "kv_row_bytes_by_layer": kv_row_bytes_by_layer,
        "index_row_bytes_by_layer": index_row_bytes_by_layer,
        "block_size": block_size,
        "topk_buffer_size": topk_buffer_size, "copy_sfa_pool_capacity": pool_cap,
        "topk_buffer_rows": topk_rows, "topk_buffer_width": buffer_width,
        "topk_buffer_bytes_per_layer": topk_buffer_bytes_per_layer,
        "lru_table_bytes_per_layer": lru_bytes_per_layer,
        "slot_map_bytes_per_layer": slot_map_bytes_per_layer,
        "static_npu_bytes_per_offload_layer": static_npu_bytes_per_offload_layer,
        "static_npu_bytes_per_stage_rank": tuple(static_npu_bytes_per_stage),
        "dram_pool_bytes_per_dp": dram_pool_bytes_per_dp,
        "dram_alignment_reserve_bytes": dram_alignment_reserve_bytes,
        "usable_dram_bytes_per_dp": usable_dram_bytes_per_dp,
        "usable_dram_bytes_per_layer": usable_dram_per_layer,
        "dram_block_bytes": dram_block_bytes, "dram_limit_blocks": dram_limit_blocks,
        "dram_max_tokens_per_dp": dram_max_tokens_per_dp,
        "workload_limit_blocks": workload_blocks, "active_npu_kv_layers": active_npu_kv_layers,
        "h2d_effective_bw_gbps": h2d_bw_gbps, "d2h_effective_bw_gbps": d2h_bw_gbps,
        "h2d_alpha_us": h2d_alpha_us, "d2h_alpha_us": d2h_alpha_us,
        "hardware_support": hardware_support, "source": MEMFABRIC_SOURCE,
    }


def _typed_offload_budget(budget: SparseOffloadBudget) -> SparseKvOffloadBudgetSpec:
    """Project a computed ``SparseOffloadBudget`` onto the frozen typed schema contract."""
    opts = budget["options"]
    typed_opts = SparseKvOffloadOptions(
        dram_size_per_dp_gb=Slot.of(float(opts["dram_size_per_dp_gb"])),
        topk_buffer_size=Slot.of(int(opts["topk_buffer_size"])),
        miss_rate=Slot.of(float(opts["miss_rate"])),
        use_fused_copy_sfa=Slot.of(bool(opts["use_fused_copy_sfa"])),
        use_fused_overlap=Slot.of(bool(opts["use_fused_overlap"])),
        keep_device_kv_cache=Slot.of(bool(opts["keep_device_kv_cache"])),
        store_index_k_on_host=Slot.of(bool(opts["store_index_k_on_host"])),
        layerwise_kv_offload=Slot.of(bool(opts["layerwise_kv_offload"])),
        num_shared_layers=Slot.of(int(opts["num_shared_layers"])),
        soc_family=Slot.of(opts["soc_family"]) if opts["soc_family"] else EMPTY_SLOT,
        page_size=Slot.of(int(opts["page_size"])),
    )
    prov_pairs: list[tuple[str, str]] = [
        (key, value if isinstance(value, str) else str(value))
        for key, value in sorted(budget["hardware_support"].items())
        if value is not None and value is not JsonNull.NULL
    ]
    source = budget["source"]
    prov_pairs.extend((
        ("repository", source["repository"]),
        ("version", source["version"]),
        ("kernels", ",".join(source["kernels"])),
        ("caller", source["caller"]),
    ))
    stage_bytes = budget["static_npu_bytes_per_stage_rank"]
    return SparseKvOffloadBudgetSpec(
        implementation=budget["implementation"],
        options=Slot.of(typed_opts),
        tp=budget["tp"],
        tp_groups=budget["tp_groups"],
        offload_layers=budget["offload_layers"],
        offload_layers_by_stage=budget["offload_layers_by_stage"],
        full_indexer_layers=budget["full_indexer_layers"],
        shared_indexer_layers=budget["shared_indexer_layers"],
        kv_row_bytes=budget["kv_row_bytes"],
        index_row_bytes=budget["index_row_bytes"],
        kv_row_bytes_by_layer=tuple(
            LayerIntEntry(layer_index=idx, value=val)
            for idx, val in sorted(budget["kv_row_bytes_by_layer"].items())
        ),
        index_row_bytes_by_layer=tuple(
            LayerIntEntry(layer_index=idx, value=val)
            for idx, val in sorted(budget["index_row_bytes_by_layer"].items())
        ),
        block_size=budget["block_size"],
        topk_buffer_size=budget["topk_buffer_size"],
        copy_sfa_pool_capacity=budget["copy_sfa_pool_capacity"],
        topk_buffer_rows=budget["topk_buffer_rows"],
        topk_buffer_width=budget["topk_buffer_width"],
        topk_buffer_bytes_per_layer=budget["topk_buffer_bytes_per_layer"],
        lru_table_bytes_per_layer=budget["lru_table_bytes_per_layer"],
        slot_map_bytes_per_layer=budget["slot_map_bytes_per_layer"],
        static_npu_bytes_per_offload_layer=budget["static_npu_bytes_per_offload_layer"],
        static_npu_bytes_per_stage_rank=Slot.of(stage_bytes) if stage_bytes else EMPTY_SLOT,
        dram_pool_bytes_per_dp=budget["dram_pool_bytes_per_dp"],
        dram_alignment_reserve_bytes=budget["dram_alignment_reserve_bytes"],
        usable_dram_bytes_per_dp=budget["usable_dram_bytes_per_dp"],
        usable_dram_bytes_per_layer=budget["usable_dram_bytes_per_layer"],
        dram_block_bytes=budget["dram_block_bytes"],
        dram_limit_blocks=budget["dram_limit_blocks"],
        dram_max_tokens_per_dp=budget["dram_max_tokens_per_dp"],
        workload_limit_blocks=budget["workload_limit_blocks"],
        active_npu_kv_layers=budget["active_npu_kv_layers"],
        h2d_effective_bw_gbps=budget["h2d_effective_bw_gbps"],
        d2h_effective_bw_gbps=budget["d2h_effective_bw_gbps"],
        h2d_alpha_us=float(budget["h2d_alpha_us"]) if budget["h2d_alpha_us"] is not None else 0.0,
        d2h_alpha_us=float(budget["d2h_alpha_us"]) if budget["d2h_alpha_us"] is not None else 0.0,
        provenance=OpaqueProvenance.from_pairs(prov_pairs),
    )


def prepare_case(
    model: ModelSpec, runtime: Software, machine: Hardware | None, workload: WorkloadSpec | None, binding: _SparseOffloadSelection,
    *, shipping_available: Callable[[str, str], bool] | None = None,
) -> tuple[ModelSpec, Software]:
    """Attach sparse KV offload memory/execution contracts to model and runtime."""
    budget = sparse_kv_offload_memory_budget(
        model, runtime, machine, workload, binding.options,
        shipping_available=shipping_available,
    )
    opts = budget["options"]
    offload_layers = budget["offload_layers"]

    # Configure CachePages groups so Memory(case) reflects NPU HBM residency:
    # - When keep_device_kv_cache=False (Decode offload), main mla_kv has 0 dynamic
    #   per-request pages in NPU HBM (hot topk_buffers are reserved statically),
    #   while index_k stays full-sequence in NPU HBM!
    # - When layerwise_kv_offload=True (Prefill layerwise offload), only
    #   active_npu_kv_layers retain NPU HBM mla_kv residency simultaneously.
    memory_cfg = dict(runtime.memory)
    base_slot = runtime.execution_overrides.sparse_kv_offload_base_page_groups
    if base_slot.present:
        base_group_specs = base_slot.value
        existing_groups: list[JsonValue] = [spec.to_wire_dict() for spec in base_group_specs]
    else:
        raw_base = memory_cfg.get("cache_page_groups", [])
        existing_groups = list(wire_array(raw_base, "sparse_kv_offload_invalid_page_groups"))
        base_group_specs = tuple(
            CachePageGroupSpec.from_mapping(item)
            for item in existing_groups
            if isinstance(item, Mapping)
        )
    row_by_layer: Mapping[int, int] = budget.get("kv_row_bytes_by_layer") or {}
    num_shared = max(0, int(opts["num_shared_layers"]))
    if not opts["keep_device_kv_cache"] and not opts["layerwise_kv_offload"]:
        target_zero_layers = offload_layers
    elif opts["layerwise_kv_offload"]:
        stage_groups = budget.get("offload_layers_by_stage") or (offload_layers,)
        def layer_size_key(lid: int) -> tuple[int, int]:
            return -int(row_by_layer.get(lid, budget["kv_row_bytes"])), lid

        target_zero_layers = tuple(
            layer_idx
            for stage_layers in stage_groups
            for layer_idx in sorted(
                stage_layers,
                key=layer_size_key,
            )[num_shared:]
        )
    else:
        target_zero_layers = ()
    grouped_by_page_bytes: dict[int, list[int]] = {}
    for layer_idx in target_zero_layers:
        page_b = budget["block_size"] * int(row_by_layer.get(layer_idx, budget["kv_row_bytes"]))
        grouped_by_page_bytes.setdefault(page_b, []).append(layer_idx)
    for page_b, group_layers in grouped_by_page_bytes.items():
        existing_groups.append({
            "layers": list(group_layers),
            "tokens_per_page": budget["block_size"],
            "bytes_per_layer_page": page_b,
            "components": ["mla_kv"],
            "resident_tokens": 0,
        })
    memory_cfg["cache_page_groups"] = existing_groups

    typed_budget = _typed_offload_budget(budget)
    updated_cache_policy = replace(
        model.cache_policy,
        sparse_kv_offload=True,
        sparse_kv_offload_base_page_groups=Slot.of(base_group_specs),
    )
    updated_exec = replace(
        runtime.execution_overrides,
        sparse_kv_offload=True,
        sparse_kv_offload_budget=Slot.of(typed_budget),
        sparse_kv_offload_base_page_groups=Slot.of(base_group_specs),
    )
    return (
        replace(model, cache_policy=updated_cache_policy),
        replace(runtime, memory=memory_cfg, execution_overrides=updated_exec),
    )


_CALLER_ATTENTION_SFA_KV_OFFLOAD_PY_SPARSE_KV_OFFLOAD_MANAGER_PY = SourceRef('', '', 'vllm_ascend/attention/sfa_kv_offload.py & sparse_kv_offload_manager.py', '')


COPY_SFA_MIN_TOPK_BUFFER_SIZE = 2048


COPY_SFA_POOL_SLACK = 2


COPY_SFA_TOPK_BUFFER_ALIGNMENT = 256


GIB_EXPONENT = 3


HOST_BUFFER_POOLS = 3


OFFLOAD_INDEX_ELEMENT_BYTES = 4


IMPLEMENTATION = "ascend_sparse_kv_offload"


MEMFABRIC_SOURCE: _MemfabricSource = {
    "repository": "https://gitcode.com/Ascend/memfabric_hybrid",
    "version": "1.3.0",
    "kernels": (
        "acc_offload_sparse_copy.h (OffloadMoeSparseCopyKernel / OffloadKVSparseCopyKernel)",
        "acc_offload_kv_exchange.h (OffloadKVExchangeKernel, 2 AIV cores blockDim-2..blockDim-1)",
        "acc_offload_entry_gather.h (OffloadEntryGatherKernel, 120 KiB ping-pong UB)",
    ),
    "caller": _CALLER_ATTENTION_SFA_KV_OFFLOAD_PY_SPARSE_KV_OFFLOAD_MANAGER_PY.relative_path,
}


DEFAULT_OPTIONS: _SparseOffloadOptions = {
    "dram_size_per_dp_gb": 128.0, "topk_buffer_size": 2048, "miss_rate": 0.15,
    "use_fused_copy_sfa": True, "use_fused_overlap": False, "keep_device_kv_cache": False,
    "store_index_k_on_host": False, "layerwise_kv_offload": False, "num_shared_layers": 2,
    "soc_family": None, "page_size": 128,
}


def copy_sfa_pool_capacity(max_num_seqs: int) -> int:
    """Match vllm-ascend CopySfaTopkSlots capacity: max_num_seqs + 2."""
    return max(1, int(max_num_seqs)) + COPY_SFA_POOL_SLACK
