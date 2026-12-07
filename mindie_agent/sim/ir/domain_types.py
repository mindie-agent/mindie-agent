# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validated identities and immutable domain-keyed tables"""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from itertools import pairwise
from math import isfinite
from re import fullmatch
from typing import Generic, Literal, Self, TypeVar

from .bindings import (
    AllocatorConfSemantics,
    CannVersionSpec,
    CanonicalValueEncoder,
    DTypeCode,
    HcclOpExpansionMode,
    ModelingError,
)
from .bindings import AxisName as AxisName
from .bindings import BufferName as BufferName
from .bindings import (
    CommunicatorId as CommunicatorId,
)
from .bindings import ComputePeakAliasEntry as ComputePeakAliasEntry
from .bindings import DTypePeakEntry as DTypePeakEntry
from .bindings import HcclAlgoOverride as HcclAlgoOverride
from .bindings import InvocationFloorEntry as InvocationFloorEntry
from .bindings import KernelId as KernelId
from .bindings import LayerGroupId as LayerGroupId
from .bindings import (
    ModelKey as ModelKey,
)
from .bindings import (
    NodeId as NodeId,
)
from .bindings import OpFamilyId as OpFamilyId
from .bindings import PipeRateEntry as PipeRateEntry
from .bindings import PipeRateScopeEntry as PipeRateScopeEntry
from .bindings import (
    PortName as PortName,
)
from .bindings import PrimitiveBandEntry as PrimitiveBandEntry
from .bindings import RegionId as RegionId
from .bindings import ResourceKey as ResourceKey
from .bindings import (
    SafetensorsTensorName as SafetensorsTensorName,
)
from .bindings import ServiceModeRateEntry as ServiceModeRateEntry
from .bindings import ServiceModeRoleEntry as ServiceModeRoleEntry
from .bindings import SymbolName as SymbolName
from .bindings import (
    ValidatedDomainId as ValidatedDomainId,
)
from .bindings import VerifiedMemberHash as VerifiedMemberHash
from .feature_plan import AbiPinBinding as AbiPinBinding
from .feature_plan import CaptureBoundaryPolicy, QuantizedCommPolicy, SpeculativeExecutionPolicy
from .feature_plan import LayerGroupCacheDigest as LayerGroupCacheDigest
from .feature_plan import RegionConcurrencyPair as RegionConcurrencyPair
from .feature_plan import ShapeDimExtent as ShapeDimExtent
from .feature_plan import ShapeSignatureBucket as ShapeSignatureBucket
from .feature_plan import StreamForkJoinEdge as StreamForkJoinEdge
from .linear_sharding import ChildPartitionOverride as ChildPartitionOverride
from .linear_sharding import QuantFormatSpec
from .total_values import EMPTY_SLOT, JsonNull, JsonObject, Slot

K = TypeVar("K", bound=Enum | int | ValidatedDomainId)
V = TypeVar("V")
_TableOrderKey = tuple[str, str, int, str]


def _table_order_key(key: Enum | int | ValidatedDomainId) -> _TableOrderKey:
    if isinstance(key, Enum):
        enum = type(key)
        return enum.__module__, enum.__qualname__, 0, key.name
    if isinstance(key, ValidatedDomainId):
        kind = type(key)
        return kind.__module__, kind.__qualname__, 0, key.value
    if type(key) is int:
        return "builtins", "int", key, ""
    raise ValueError(f"invalid_canonical_table_key:{key!r}")


@dataclass(frozen=True, slots=True)
class ParameterSelectorId(ValidatedDomainId):
    """Parameter identity with wildcard layer coordinates."""

    def __post_init__(self) -> None:
        if not isinstance(self.value, str) or fullmatch(r"[A-Za-z0-9_.:/@+*\-]+", self.value) is None:
            raise ModelingError(f"invalid_parameter_selector_id:{self.value!r}")


@dataclass(frozen=True, slots=True)
class TableEntry(Generic[K, V]):
    key: K
    value: V

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"key": encode(self.key), "value": encode(self.value)}


@dataclass(frozen=True, slots=True)
class CanonicalTable(Generic[K, V]):
    """Sorted by key class, then integer value, ID value, or enum member name."""
    entries: tuple[TableEntry[K, V], ...] = ()

    def __post_init__(self) -> None:
        keys = tuple(_table_order_key(entry.key) for entry in self.entries)
        if type(self.entries) is not tuple or any(left >= right for left, right in pairwise(keys)):
            raise ValueError("canonical_table_keys_must_be_unique_and_sorted")

    def get(self, key: K) -> Slot[V]:
        target = _table_order_key(key)
        keys = tuple(_table_order_key(entry.key) for entry in self.entries)
        index = bisect_left(keys, target)
        if index < len(keys) and keys[index] == target:
            return Slot.of(self.entries[index].value)
        return EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"entries": encode(self.entries)}


@dataclass(frozen=True, slots=True)
class DTypeFlops:
    dtype: DTypeCode
    flops: float
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"dtype": encode(self.dtype), "flops": encode(self.flops)}


def dtype_flop_entries(pairs: Iterable[tuple[str, float]]) -> tuple[DTypeFlops, ...]:
    try:
        return tuple(DTypeFlops(DTypeCode(dtype), amount) for dtype, amount in pairs)
    except ValueError as exc:
        raise ModelingError(f"matrix_flops_dtype_invalid:{exc}") from exc


@dataclass(frozen=True, slots=True)
class PortPrecisionReq:
    port: PortName
    dtype: DTypeCode
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"port": encode(self.port), "dtype": encode(self.dtype)}


@dataclass(frozen=True, slots=True)
class CannSymbolEntry:
    symbol: SymbolName
    abi_ids: tuple[KernelId, ...] = ()
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"symbol": encode(self.symbol), "abi_ids": encode(self.abi_ids)}


@dataclass(frozen=True, slots=True)
class StackBindingEntry:
    selector: str
    implementation: KernelId
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"selector": encode(self.selector), "implementation": encode(self.implementation)}


@dataclass(frozen=True, slots=True)
class HostDmaRateEntry:
    channel: ResourceKey
    rate_bytes_per_ms: float
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"channel": encode(self.channel), "rate_bytes_per_ms": encode(self.rate_bytes_per_ms)}


@dataclass(frozen=True, slots=True)
class SramBufferBytes:
    buffer: BufferName
    bytes: int
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"buffer": encode(self.buffer), "bytes": encode(self.bytes)}


@dataclass(frozen=True, slots=True)
class SubmissionScheduleSpec:
    graph_replay_ms: Slot[float] = EMPTY_SLOT
    scheduler_ms: float = 0
    completion_ms: float = 0
    kernel_launch_ms: Slot[float] = EMPTY_SLOT
    piecewise_sync_ms: float = 0.0
    framework_dispatch_ms: Slot[float] = EMPTY_SLOT
    graph_replay_host_ms: float = 0.0
    device_only: bool = False

    @classmethod
    def from_options(cls, fields: Mapping[str, V]) -> Self:
        unknown = set(fields) - {
            "graph_replay_ms", "scheduler_ms", "completion_ms", "kernel_launch_ms",
            "piecewise_sync_ms", "framework_dispatch_ms", "graph_replay_host_ms", "device_only",
        }
        if unknown:
            raise ModelingError(f"submission_option_unknown:{sorted(unknown)}")

        def number(key: str) -> Slot[float]:
            value = fields.get(key, JsonNull.NULL)
            if value is JsonNull.NULL:
                return EMPTY_SLOT
            if not isinstance(value, (int, float)):
                raise ModelingError(f"operator_number_expected:{key}")
            return Slot.of(float(value))

        device_only = fields.get("device_only", JsonNull.NULL)
        return cls(
            graph_replay_ms=number("graph_replay_ms"), scheduler_ms=number("scheduler_ms").value_or(0.0),
            completion_ms=number("completion_ms").value_or(0.0), kernel_launch_ms=number("kernel_launch_ms"),
            piecewise_sync_ms=number("piecewise_sync_ms").value_or(0.0),
            framework_dispatch_ms=number("framework_dispatch_ms"),
            graph_replay_host_ms=number("graph_replay_host_ms").value_or(0.0),
            device_only=device_only is not JsonNull.NULL and bool(device_only),
        )

    def __post_init__(self) -> None:
        for name, value in (
            ("graph_replay_ms", self.graph_replay_ms.value_or(0.0)), ("scheduler_ms", self.scheduler_ms),
            ("completion_ms", self.completion_ms), ("kernel_launch_ms", self.kernel_launch_ms.value_or(0.0)),
            ("piecewise_sync_ms", self.piecewise_sync_ms),
            ("framework_dispatch_ms", self.framework_dispatch_ms.value_or(0.0)),
            ("graph_replay_host_ms", self.graph_replay_host_ms),
        ):
            if not isfinite(value) or value < 0:
                raise ModelingError(f"submission_cost_invalid:{name}:{value}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "graph_replay_ms": encode(self.graph_replay_ms), "scheduler_ms": encode(self.scheduler_ms),
            "completion_ms": encode(self.completion_ms), "kernel_launch_ms": encode(self.kernel_launch_ms),
            "piecewise_sync_ms": encode(self.piecewise_sync_ms),
            "framework_dispatch_ms": encode(self.framework_dispatch_ms),
            "graph_replay_host_ms": encode(self.graph_replay_host_ms), "device_only": encode(self.device_only),
        }


@dataclass(frozen=True, slots=True)
class AscendRuntimeOptions:
    """Resolved Ascend runtime settings."""

    cann_version: Slot[CannVersionSpec] = EMPTY_SLOT
    installed_providers: tuple[ResourceKey, ...] = ()
    allocator_conf: Slot[AllocatorConfSemantics] = EMPTY_SLOT
    task_queue_level: Slot[Literal[0, 1, 2]] = EMPTY_SLOT
    pp_layer_partition: Slot[tuple[int, ...]] = EMPTY_SLOT
    max_model_len: Slot[int] = EMPTY_SLOT
    max_num_seqs: Slot[int] = EMPTY_SLOT
    max_num_batched_tokens: Slot[int] = EMPTY_SLOT
    enable_prefix_caching: Slot[bool] = EMPTY_SLOT
    enable_torch_compile: Slot[bool] = EMPTY_SLOT
    use_ubatching: Slot[bool] = EMPTY_SLOT
    gdn_internal_prefill_checkpoints: Slot[bool] = EMPTY_SLOT
    enable_mlapo: Slot[bool] = EMPTY_SLOT
    enable_weight_nz_layout: Slot[bool] = EMPTY_SLOT
    sparse_kv_offload: Slot[bool] = EMPTY_SLOT
    enable_npugraph_ex: Slot[bool] = EMPTY_SLOT
    mamba_cache_dtype: Slot[DTypeCode] = EMPTY_SLOT
    mamba_ssm_cache_dtype: Slot[DTypeCode] = EMPTY_SLOT
    mamba_cache_mode: Slot[Literal["none", "align"]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cann_version": encode(self.cann_version), "installed_providers": encode(self.installed_providers),
            "allocator_conf": encode(self.allocator_conf), "task_queue_level": encode(self.task_queue_level),
            "pp_layer_partition": encode(self.pp_layer_partition), "max_model_len": encode(self.max_model_len),
            "max_num_seqs": encode(self.max_num_seqs),
            "max_num_batched_tokens": encode(self.max_num_batched_tokens),
            "enable_prefix_caching": encode(self.enable_prefix_caching),
            "enable_torch_compile": encode(self.enable_torch_compile),
            "use_ubatching": encode(self.use_ubatching),
            "gdn_internal_prefill_checkpoints": encode(self.gdn_internal_prefill_checkpoints),
            "enable_mlapo": encode(self.enable_mlapo),
            "enable_weight_nz_layout": encode(self.enable_weight_nz_layout),
            "sparse_kv_offload": encode(self.sparse_kv_offload),
            "enable_npugraph_ex": encode(self.enable_npugraph_ex),
            "mamba_cache_dtype": encode(self.mamba_cache_dtype),
            "mamba_ssm_cache_dtype": encode(self.mamba_ssm_cache_dtype),
            "mamba_cache_mode": encode(self.mamba_cache_mode),
        }


@dataclass(frozen=True, slots=True)
class AscendCommunicationOptions:
    """Resolved HCCL and context-parallel choices."""

    op_expansion_mode: Slot[HcclOpExpansionMode] = EMPTY_SLOT
    buffer_mib: Slot[int] = EMPTY_SLOT
    expert_buffer_mib: Slot[int] = EMPTY_SLOT
    enable_fused_mc2: Slot[int] = EMPTY_SLOT
    cp_kv_cache_interleave_size: Slot[int] = EMPTY_SLOT
    intra_roce: Slot[bool] = EMPTY_SLOT
    intra_pcie: Slot[bool] = EMPTY_SLOT
    enable_mega_moe: Slot[bool] = EMPTY_SLOT
    enable_prefill_mc2: Slot[bool] = EMPTY_SLOT
    enable_shared_expert_dp: Slot[bool] = EMPTY_SLOT
    multistream_overlap_shared_expert: Slot[bool] = EMPTY_SLOT
    universal_dcp_query_gather: Slot[bool] = EMPTY_SLOT
    dcp_q_replicate: Slot[bool] = EMPTY_SLOT
    enable_pcp_o_proj_weight_sharding: Slot[bool] = EMPTY_SLOT
    enable_sfa_dcp_sharded_indexer: Slot[bool] = EMPTY_SLOT
    algorithm_overrides: tuple[HcclAlgoOverride, ...] = ()
    quantized_collectives: Slot[QuantizedCommPolicy] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "op_expansion_mode": encode(self.op_expansion_mode), "buffer_mib": encode(self.buffer_mib),
            "expert_buffer_mib": encode(self.expert_buffer_mib),
            "enable_fused_mc2": encode(self.enable_fused_mc2),
            "cp_kv_cache_interleave_size": encode(self.cp_kv_cache_interleave_size),
            "intra_roce": encode(self.intra_roce), "intra_pcie": encode(self.intra_pcie),
            "enable_mega_moe": encode(self.enable_mega_moe),
            "enable_prefill_mc2": encode(self.enable_prefill_mc2),
            "enable_shared_expert_dp": encode(self.enable_shared_expert_dp),
            "multistream_overlap_shared_expert": encode(self.multistream_overlap_shared_expert),
            "universal_dcp_query_gather": encode(self.universal_dcp_query_gather),
            "dcp_q_replicate": encode(self.dcp_q_replicate),
            "enable_pcp_o_proj_weight_sharding": encode(self.enable_pcp_o_proj_weight_sharding),
            "enable_sfa_dcp_sharded_indexer": encode(self.enable_sfa_dcp_sharded_indexer),
            "algorithm_overrides": encode(self.algorithm_overrides),
            "quantized_collectives": encode(self.quantized_collectives),
        }


@dataclass(frozen=True, slots=True)
class AscendQuantOptions:
    """Resolved checkpoint and activation choices."""

    weights: Slot[QuantFormatSpec] = EMPTY_SLOT
    activations: Slot[QuantFormatSpec] = EMPTY_SLOT
    kv_cache: Slot[QuantFormatSpec] = EMPTY_SLOT
    checkpoint_quantization: Slot[str] = EMPTY_SLOT
    safetensors_load_strategy: Slot[str] = EMPTY_SLOT
    model_dtype: Slot[DTypeCode] = EMPTY_SLOT
    draft_dtype: Slot[DTypeCode] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "weights": encode(self.weights), "activations": encode(self.activations),
            "kv_cache": encode(self.kv_cache), "checkpoint_quantization": encode(self.checkpoint_quantization),
            "safetensors_load_strategy": encode(self.safetensors_load_strategy),
            "model_dtype": encode(self.model_dtype), "draft_dtype": encode(self.draft_dtype),
        }


@dataclass(frozen=True, slots=True)
class SealedAscendStackState:
    """Sealed stack identity and resolved launch-time decisions."""

    model: Slot[ModelKey] = EMPTY_SLOT
    stack: Slot[ResourceKey] = EMPTY_SLOT
    stack_revision: Slot[str] = EMPTY_SLOT
    runtime: Slot[AscendRuntimeOptions] = EMPTY_SLOT
    quant: Slot[AscendQuantOptions] = EMPTY_SLOT
    capture: Slot[CaptureBoundaryPolicy] = EMPTY_SLOT
    comm: Slot[AscendCommunicationOptions] = EMPTY_SLOT
    speculation: Slot[SpeculativeExecutionPolicy] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "model": encode(self.model), "stack": encode(self.stack),
            "stack_revision": encode(self.stack_revision), "runtime": encode(self.runtime),
            "quant": encode(self.quant), "capture": encode(self.capture), "comm": encode(self.comm),
            "speculation": encode(self.speculation),
        }
