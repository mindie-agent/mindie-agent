# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared public ABI contracts, snapshot loading, and SuperKernel guards.

[Role]
  Define immutable public ABI descriptor and call-context records, sealed CANN
  snapshot projection, port-role helpers, and SuperKernel admission guards
  shared across ``mindie_agent.sim.hub.abi``.
[Invariants]
  Strictly Layer 3 foundation; imports only ``contracts/``, ``sim/backends/``,
  ``sim/ir/``, and ``sim/schema/`` with zero cycles and fail-closed gaps.
[Timeouts & Locks]
  In-memory LRU-cached snapshot projection only; no I/O, subprocesses, or locks.
[Side-Effect Policy]
  Strictly read-only; never mutates input graphs, global registries, or disk.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import lru_cache
from math import isfinite
from types import MappingProxyType
from typing import Literal, NoReturn, Protocol, TypeAlias

from mindie_agent.contracts.abi_invocation import AbiEcosystem, L1BackendKind
from mindie_agent.contracts.abi_registry.symbols import (
    CANN_API_BACKEND,
    CANN_CALL_NAMESPACE,
    CannCallNamespace,
)
from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import SCATTER_PA_KV_CACHE
from mindie_agent.contracts.cann_abi import CannVersionSpec, parse_cann_version
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry as ProbedAbiRegistry
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.backends.abi_registry import mqsmla_heads_supported as mqsmla_heads_supported
from mindie_agent.sim.catalog.cache_format import index_storage_format
from mindie_agent.sim.ir.bindings import (
    CanonicalBytesEncoder,
    CanonicalValueEncoder,
    DTypeCode,
    OpFamilyId,
    domain_id_text,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import CannSymbolEntry, KernelId, SymbolName
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.ir.hub_contracts import (
    AbiEntryRecord,
    CannAbiSnapshot,
    LayerQuantBinding,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    StackBindingPolicy,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, SuperKernelRegionSpec
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_extended_contracts import LogicalAbiDeclaration
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics, NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.abi import (
    AbiBackendKind,
    AbiQueryKey,
    OperandPortSig,
    ProbedAbiEntry,
    SocArch,
    resolve_l1_backend_kind,
)
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.model_types import MX_SCALE_GROUP_SIZE


class _IndexRole(StrEnum):
    SLOTS = "slots"
    SLOT_MAPPING = "slot_mapping"
    QUERY_ENDS = "query_ends"
    ACTUAL_SEQ_LENGTHS = "actual_seq_lengths"
    SSM_STATE_INDICES = "ssm_state_indices"
    NUM_ACCEPTED_TOKENS = "num_accepted_tokens"


class _TableRole(StrEnum):
    WEIGHT = "weight"
    SCALE = "scale"
    IDS = "ids"


class NativeQuantMode(StrEnum):
    NONE = "none"
    PER_CHANNEL_INT8 = "per_channel_int8"
    MX_FP8 = "mx_fp8"


_INDEX_ROLES = frozenset(_IndexRole)
_TABLE_RANK = 2


def native_index_port(port: OperandPortSig) -> OperandPortSig:
    if port.dtype in {DTypeCode.INT32, DTypeCode.INT64} and port.role in _INDEX_ROLES:
        return replace(port, quant_mode=NativeQuantMode.NONE.value)
    return port


@dataclass(frozen=True, slots=True)
class QuantizedLookupPorts:
    """The local payload, scale plane and row selectors form one native lookup."""

    weight: OperandPortSig
    scale: OperandPortSig
    ids: OperandPortSig

    @classmethod
    def from_ports(cls, ports: tuple[OperandPortSig, ...]) -> "QuantizedLookupPorts":
        if len(ports) != len(_TableRole):
            raise ModelingError("engram_int8_lookup_operand_arity")
        return cls(*ports)

    def project(self) -> tuple[OperandPortSig, ...]:
        weight, scale, ids = self.weight, self.scale, self.ids
        if (weight.role, scale.role, ids.role) != tuple(_TableRole):
            raise ModelingError("engram_int8_lookup_operand_roles")
        if (len(weight.shape) != _TABLE_RANK or min(weight.shape) < 1
                or weight.shape[1] % MX_SCALE_GROUP_SIZE
                or scale.shape != (weight.shape[0], weight.shape[1] // MX_SCALE_GROUP_SIZE)
                or len(ids.shape) != 1):
            raise ModelingError("engram_int8_lookup_operand_geometry")
        if parse_dtype_code(weight.dtype) is DTypeCode.FP8_E4M3:
            payload = replace(
                weight, quant_mode=NativeQuantMode.MX_FP8.value, scale_dtype=scale.dtype,
                group_shape=(MX_SCALE_GROUP_SIZE,), scale_shape=scale.shape,
            )
        else:
            payload = replace(weight, quant_mode=NativeQuantMode.PER_CHANNEL_INT8.value, scale_dtype=scale.dtype)
        return payload, scale, replace(ids, quant_mode=NativeQuantMode.NONE.value)


LaunchPath: TypeAlias = Literal[
    CannCallNamespace, "catlass", "triton", "fla_npu", "hccl", "shmem", "megamoe",
    "ascendc", "tilelang", "pto", "third_party_wheel", "ascend_custom_ops", "torch_npu",
]
BindingOrigin: TypeAlias = Literal["caller", "stack_policy", "auto_default"]
SwiGluBoundary: TypeAlias = Literal["shared_dequant", "shared_accumulator", "grouped_epilogue"]
SuperKernelCore: TypeAlias = Literal["MIX_AIC", "AI_VECTOR_CORE"]
AbiCompileKey: TypeAlias = tuple[
    str, str, bool, str, int, bool, LogicalOpAttributes,
    tuple[str, ...], Slot[str], Slot[str], str, str, str, int,
]

ABI_BACKEND_BY_LAUNCH: Mapping[LaunchPath, AbiBackendKind] = MappingProxyType({
    CANN_CALL_NAMESPACE: CANN_API_BACKEND,
    "catlass": "catlass",
    "triton": "triton",
    "fla_npu": "third_party_wheel",
    "hccl": "hccl_mc2",
    "shmem": "hccl_mc2",
    "megamoe": "hccl_mc2",
    "ascendc": "ascendc",
    "tilelang": "tilelang",
    "pto": L1BackendKind.TILELANG_PTO.value,
    "third_party_wheel": "third_party_wheel",
    "ascend_custom_ops": "ascend_custom_ops",
    "torch_npu": "torch_npu",
})
LAUNCH_BY_BACKEND: Mapping[str, LaunchPath] = MappingProxyType({
    CANN_API_BACKEND: CANN_CALL_NAMESPACE,
    "hccl_mc2": "hccl",
    "triton": "triton",
    "catlass": "catlass",
    L1BackendKind.CUSTOM_CSRC: "ascend_custom_ops",
    L1BackendKind.TRITON_ASCEND: "triton",
    L1BackendKind.TILELANG_PTO: "pto",
    "ascendc": "ascendc",
    "tilelang": "tilelang",
    "third_party_wheel": "third_party_wheel",
    "ascend_custom_ops": "ascend_custom_ops",
    "torch_npu": "torch_npu",
    "pto": "pto",
    "fla_npu": "fla_npu",
    "shmem": "shmem",
    "megamoe": "megamoe",
})

ARCH22 = frozenset({"A2", "A3"})
FLOAT16_DTYPES = frozenset({"bf16", "bfloat16", "fp16", "float16"})
MXFP4_DTYPES = frozenset({"mxfp4", "mx_fp4", "fp4_e2m1", "float4_e2m1fn_x2"})
# vllm_ascend/ops/triton/quantize_mxfp4_indexer.py accepts one fixed
# row width. Only the payload plane packs two E2M1 values per byte.
MXFP4_INDEX_WIDTH = 128
MXFP4_SLOT_COORDS = 2  # page and row within the page
MXFP4_INDEX_FORMAT = index_storage_format("mxfp4", "fp8_e8m0", MXFP4_INDEX_WIDTH)
MXFP4_INDEX_DATA_BYTES, MXFP4_INDEX_SCALE_BYTES, _ = MXFP4_INDEX_FORMAT.row_parts(MXFP4_INDEX_WIDTH)
MXFP8_DTYPES = frozenset({"mxfp8", "mx_fp8"})
NATIVE_MX_DTYPES = MXFP4_DTYPES | MXFP8_DTYPES | frozenset({
    "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "float8_e4m3fn", "float8_e5m2", "hifloat8",
})
DECODE_ROLES = frozenset({"decode", "draft", "verify"})
QFA_PROVIDER = "cann_ops_transformer.ops.quant_flash_attn"
NORM_QUANT_KINDS = frozenset({"add_rmsnorm_quant", "rmsnorm_quant", "ascend_native_norm_quant"})

GROUPED_SWIGLU_RECIPE = "grouped_gate_up_swiglu_quant"
SHARED_SWIGLU_RECIPE = "ascend_shared_dequant_swiglu_quant"
SHARED_SWIGLU_GATE_RECIPE = "shared_gate_up_int32"
SUPERKERNEL_FAMILY = "super_kernel"
DCCI_AFTER_KERNEL_END = "dcci_after_kernel_end"
SUPERKERNEL_MOTIFS: Mapping[SuperKernelCore, str] = MappingProxyType({
    "MIX_AIC": "superkernel_mix_aic",
    "AI_VECTOR_CORE": "superkernel_aiv",
})
_SEALED_MSO_SUPERKERNEL_MARKERS = frozenset({
    "sk_scope_kernel_begin_dav_2201",
    "sk_placeholder_kernel_dav_2201",
    "sk_scope_kernel_end_dav_2201",
    "sk_scope_kernel_begin_dav_3510",
    "sk_placeholder_kernel_dav_3510",
    "sk_scope_kernel_end_dav_3510",
})
_GDN_CHUNK_HEAD_DIM = 128
_GDN_VALUE_HEAD_MULTIPLIERS = frozenset({1, 2, 3, 4})
_SHARED_SWIGLU_ALIGNMENT = 64
_SHARED_SWIGLU_MIN_GATE_WIDTH = 128
_SNAPSHOT_CACHE_MAXSIZE = 64


def resolve_abi_registry() -> ProbedAbiRegistry:
    """Return the sealed ProbedAbiRegistry via the authorized Hub L2 resolver boundary."""
    return default_abi_registry()


def is_shipping_abi_available(symbol: str, soc_arch: str) -> bool:
    """Return True iff ``symbol`` is shipping-available on ``soc_arch`` via the Hub L2 boundary."""
    return default_abi_registry().is_shipping_available(symbol, soc_arch)


def load_cann_abi_snapshot(
    soc_arch: SocArch,
    cann_version: str | CannVersionSpec = "9.3",
    *,
    installed_providers: tuple[str, ...] | frozenset[str] = (),
) -> CannAbiSnapshot:
    """Project one immutable registry revision at a release and provider installation."""
    return _load_cann_abi_snapshot(
        default_abi_registry(), soc_arch, cann_version, frozenset(installed_providers),
    )


class _SnapshotLoader(Protocol):
    def __call__(
        self, registry: ProbedAbiRegistry, soc_arch: SocArch, cann_version: str | CannVersionSpec,
        installed_providers: frozenset[str],
    ) -> CannAbiSnapshot: ...


_snapshot_cache: Callable[[_SnapshotLoader], _SnapshotLoader] = lru_cache(maxsize=_SNAPSHOT_CACHE_MAXSIZE)


@_snapshot_cache
def _load_cann_abi_snapshot(
    registry: ProbedAbiRegistry, soc_arch: SocArch, cann_version: str | CannVersionSpec,
    installed_providers: frozenset[str],
) -> CannAbiSnapshot:
    selected = registry.snapshot_for(soc_arch, cann_version, installed_providers=installed_providers)
    soc_arch = selected.catalog.device_arch
    seal = selected.catalog.payload_sha256
    index: dict[str, list[str]] = {}
    records = []
    for row in selected.entries:
        for symbol in sorted({row.abi_id, row.symbol_or_kernel}):
            index.setdefault(symbol, []).append(row.entry_id)
        records.append(AbiEntryRecord(
            row.entry_id, row.abi_id, row.symbol_or_kernel, row.min_cann_version, row.max_cann_version,
            row.optional_provider_pkg.value_or(""), row.device_kernel_expansion, source_ref_for(row),
            graph_motif=row.graph_motif,
        ))
    return CannAbiSnapshot(
        selected.cann_version, soc_arch, tuple(index), registry.catalog_source_ref(soc_arch),
        tuple(CannSymbolEntry(SymbolName(sym), tuple(map(KernelId, ids))) for sym, ids in index.items()),
        seal, tuple(records),
    )


def source_ref_for(row: ProbedAbiEntry) -> str:
    ref = row.source_ref
    return f"{ref.repository}@{ref.revision}:{ref.relative_path}"


def release_for(snapshot: CannAbiSnapshot) -> CannVersionSpec:
    version = snapshot.cann_version
    return parse_cann_version(version.removeprefix("cann-").partition("+")[0]) if isinstance(version, str) else version


def gdn_chunk64_supported(keys: int, values: int, key_dim: int, value_dim: int) -> bool:
    """Check the BF16/FP32 stack wrapper's local GDN geometry."""
    return (
        keys > 0
        and values in {mult * keys for mult in _GDN_VALUE_HEAD_MULTIPLIERS}
        and (key_dim, value_dim) == (_GDN_CHUNK_HEAD_DIM, _GDN_CHUNK_HEAD_DIM)
    )


def shared_swiglu_fused_width(revision: str, width: int) -> bool:
    """Apply the selected shared caller's local-width contract."""
    release, _, commit = revision.strip().lower().partition("+")[0].partition("@")
    rc1, _, rc1_commit = StackReleasePin.ASCEND_V0340RC1.value.partition("@")
    nightly, _, nightly_commit = StackReleasePin.ASCEND_NIGHTLY.value.partition("@")
    gate_width = 2 * width
    if gate_width % _SHARED_SWIGLU_ALIGNMENT and (
        release in {rc1, rc1.removeprefix("v"), "rc1"}
        or commit.startswith(rc1_commit) or release.startswith(rc1_commit)
    ):
        raise ModelingError(
            f"NGP#17:dequant_swiglu_quant_v2_lastdim_alignment:{rc1}:"
            f"lastdim={gate_width}:requires_multiple_of_{_SHARED_SWIGLU_ALIGNMENT}"
        )
    if release in {"nightly", nightly} or commit.startswith(nightly_commit) or release.startswith(nightly_commit):
        return gate_width >= _SHARED_SWIGLU_MIN_GATE_WIDTH and gate_width % _SHARED_SWIGLU_ALIGNMENT == 0
    return True


def dense_port(port: OperandPortSig, role: str) -> OperandPortSig:
    quant_mode = "dense" if port.quant_mode == "none" and port.scale_dtype == "none" else port.quant_mode
    return replace(port, role=role, quant_mode=quant_mode)


def project_ports(
    query: AbiQueryKey, inputs: tuple[str, ...], outputs: tuple[str, ...],
) -> AbiQueryKey:
    if len(query.operands) != len(inputs) or len(query.outputs) != len(outputs):
        return query
    return replace(
        query,
        operands=tuple(
            replace(port, role=role[1:]) if role.startswith("-") else dense_port(port, role)
            for port, role in zip(query.operands, inputs, strict=True)
        ),
        outputs=tuple(replace(port, role=role) for port, role in zip(query.outputs, outputs, strict=True)),
    )


def collective_rank_count(op: LogicalOpNode) -> int:
    semantics = op.semantics.value if op.semantics.present else None
    if isinstance(semantics, CollectiveSemantics) and semantics.collective_kind in {"allgather", "reduce_scatter"}:
        return len(semantics.ordered_group_ranks)
    return 0


def has_metadata_input(op: LogicalOpNode) -> bool:
    return any(
        value_id == f"{producer}.metadata" and op.logical_inputs[index].name == value_id
        for index, producer, value_id in op.input_producers
    )


def is_superkernel_primitive(name: str) -> bool:
    lower = name.casefold()
    if lower in _SEALED_MSO_SUPERKERNEL_MARKERS:
        return False
    compact = lower.replace("_", "").replace("-", "")
    return lower.startswith("sk_") or "superkernel" in compact


def is_dcci_primitive(name: str) -> bool:
    return name.casefold().replace("_", "").replace("-", "").startswith("dcci")


def deferred_primitive(name: str) -> bool:
    compact = name.casefold().replace("_", "").replace("-", "")
    return any(primitive in compact for primitive in ("updatablegraph", "load3d", "nddma", "sqcq"))


def superkernel_capability_gap(primitive: str, reason: str, *, entry: str) -> NoReturn:
    raise UnmodeledCapabilityError(
        capability=primitive, entry=entry, code="SIM_CAPABILITY_GAP_V021", message=f"{reason}:{primitive}",
    )


def superkernel_dcci_floor(
    hw: ResolvedHardwareEnv, symbol: str, core_type: SuperKernelCore, *, dcci_enabled: bool,
) -> float:
    arch = hw.microarch.value if hw.microarch.present else None
    if (arch is None or arch.aiv_count <= 0 or (core_type == "MIX_AIC" and arch.aic_count <= 0)
            or arch.l2_bytes * arch.l2_effective_fraction <= 0
            or not isfinite(hw.l2_service_bytes_per_s) or hw.l2_service_bytes_per_s <= 0):
        superkernel_capability_gap(symbol, "superkernel_l2_hardware_evidence_required", entry="superkernel")
    if not dcci_enabled:
        return 0.0
    floor = next((ms for name, ms in arch.invocation_floors_ms if name == DCCI_AFTER_KERNEL_END), 0.0)
    if not isfinite(floor) or floor <= 0:
        superkernel_capability_gap(
            DCCI_AFTER_KERNEL_END, "superkernel_dcci_hardware_timing_required", entry="superkernel",
        )
    return floor


@dataclass(frozen=True, slots=True)
class AbiDescriptor:
    implementation: str
    symbol: str
    launch: LaunchPath = CANN_CALL_NAMESPACE
    source: str = ""
    cann_entry: str = ""

    def binding(
        self,
        origin: BindingOrigin,
        reason: Slot[str],
        snapshot: CannAbiSnapshot,
        row: ProbedAbiEntry,
        *,
        verified_ports: bool = False,
    ) -> ResolvedAbiCapability:
        basis: Literal[
            "verified_shipping", "range_inferred_shipping", "proposed_pr",
            "caller_unverified", "composite_fallback",
        ] = (
            "proposed_pr" if row.upstream_track == "unmerged_pr"
            else row.verification_basis(release_for(snapshot)).value if verified_ports
            else "range_inferred_shipping"
        )
        is_scale_scatter = self.implementation == "index_scale_scatter"
        expansion = ("ScatterNdUpdate",) if is_scale_scatter else row.device_kernel_expansion
        if (not is_scale_scatter and row.symbol_or_kernel == SCATTER_PA_KV_CACHE
                and snapshot.soc_arch == "A2" and "ScatterPaKvCache" not in expansion):
            expansion = ("ScatterPaKvCache", *expansion)
        return ResolvedAbiCapability(
            self.implementation, self.cann_entry or row.symbol_or_kernel, True, reason,
            self.launch, origin, Slot(), upstream_source_ref=source_ref_for(row), abi_id=row.abi_id,
            abi_verification_basis=basis, device_kernel_expansion=expansion,
            l1_backend=resolve_l1_backend_kind(
                row.backend_kind, role=row.role, abi_id=row.abi_id, symbol=row.symbol_or_kernel,
            ),
        )


@dataclass(frozen=True, slots=True)
class SourceLogicalAbi(LogicalAbiDeclaration):
    """Caller geometry and execution facts needed by the ABI resolver."""

    moe_comm_method: Slot[str] = EMPTY_SLOT
    kv_heads: Slot[int] = EMPTY_SLOT
    pcp: Slot[int] = EMPTY_SLOT
    dcp: Slot[int] = EMPTY_SLOT
    kv_lora_rank: Slot[int] = EMPTY_SLOT
    page_size: Slot[int] = EMPTY_SLOT
    state_dtype: Slot[str] = EMPTY_SLOT
    sp: Slot[bool] = EMPTY_SLOT
    lora: Slot[bool] = EMPTY_SLOT
    semantic_family: Slot[OpFamilyId] = EMPTY_SLOT
    kernel: Slot[str] = EMPTY_SLOT
    output_format: Slot[str] = EMPTY_SLOT
    activation_group_size: Slot[int] = EMPTY_SLOT
    linear_method: Slot[str] = EMPTY_SLOT
    reduction_width: Slot[int] = EMPTY_SLOT
    norm_has_bias: Slot[bool] = EMPTY_SLOT
    value_head_dim: Slot[int] = EMPTY_SLOT
    scale_count: Slot[int] = EMPTY_SLOT
    metadata_batch: Slot[int] = EMPTY_SLOT
    swiglu_boundary: Slot[SwiGluBoundary] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            **LogicalAbiDeclaration.canonical_fields(self, encode),
            "moe_comm_method": encode(self.moe_comm_method), "kv_heads": encode(self.kv_heads),
            "pcp": encode(self.pcp), "dcp": encode(self.dcp), "kv_lora_rank": encode(self.kv_lora_rank),
            "page_size": encode(self.page_size), "state_dtype": encode(self.state_dtype),
            "sp": encode(self.sp), "lora": encode(self.lora), "semantic_family": encode(self.semantic_family),
            "kernel": encode(self.kernel), "output_format": encode(self.output_format),
            "activation_group_size": encode(self.activation_group_size),
            "linear_method": encode(self.linear_method), "reduction_width": encode(self.reduction_width),
            "norm_has_bias": encode(self.norm_has_bias), "value_head_dim": encode(self.value_head_dim),
            "scale_count": encode(self.scale_count), "metadata_batch": encode(self.metadata_batch),
            "swiglu_boundary": encode(self.swiglu_boundary),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            *LogicalAbiDeclaration.canonical_slots(self, wire),
            wire(self.moe_comm_method), wire(self.kv_heads), wire(self.pcp), wire(self.dcp),
            wire(self.kv_lora_rank), wire(self.page_size), wire(self.state_dtype), wire(self.sp),
            wire(self.lora), wire(self.semantic_family), wire(self.kernel), wire(self.output_format),
            wire(self.activation_group_size), wire(self.linear_method), wire(self.reduction_width),
            wire(self.norm_has_bias), wire(self.value_head_dim), wire(self.scale_count),
            wire(self.metadata_batch), wire(self.swiglu_boundary),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class SuperKernelAbiBinding(ResolvedAbiCapability):
    """Exact joint ABI and compiler evidence, sealed with the physical occurrence."""

    region: SuperKernelRegionSpec
    query: AbiQueryKey
    core_type: SuperKernelCore
    ecosystem: AbiEcosystem
    dcci_enabled: bool
    snapshot_sha256: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = ResolvedAbiCapability.canonical_fields(self, encode)
        fields.update(
            region=encode(self.region), query=encode(self.query.to_dict()),
            core_type=encode(self.core_type), dcci_enabled=encode(self.dcci_enabled),
            ecosystem=encode(self.ecosystem), snapshot_sha256=encode(self.snapshot_sha256),
        )
        return fields


_EMPTY_LOGICAL_ABI = LogicalAbiDeclaration()
_EMPTY_SOURCE_ABI = SourceLogicalAbi()


@dataclass(frozen=True, slots=True)
class AbiCallContext:
    op: LogicalOpNode
    arch: SocArch
    quant: LayerQuantBinding
    layout: str
    policy: StackBindingPolicy
    feature_plan: Slot[ResolvedFeaturePlan]
    providers: frozenset[str]
    aic_count: int = 0

    @property
    def fused_mode(self) -> int:
        mode = self.op.logical_attrs.enable_fused_mc2
        if self.op.semantic_kind == "megamoe" and mode.present:
            return mode.value
        return self.feature_plan.value.moe.enable_fused_mc2 if self.feature_plan.present else mode.value_or(
            2 if self.op.semantic_kind == "megamoe" else 0
        )

    @property
    def moe_comm_method(self) -> str:
        if self.feature_plan.present and self.feature_plan.value.moe.moe_comm_policy != "auto":
            return self.feature_plan.value.moe.moe_comm_policy
        return self.source.moe_comm_method.value_or("")

    @property
    def mc2_comm_alg(self) -> str:
        return self.feature_plan.value.moe.mc2_comm_alg if self.feature_plan.present else self.abi.mc2_comm_alg.value_or("default")

    @property
    def abi(self) -> LogicalAbiDeclaration:
        return self.op.logical_attrs.abi.value_or(_EMPTY_LOGICAL_ABI)

    @property
    def source(self) -> SourceLogicalAbi:
        abi = self.abi
        return abi if isinstance(abi, SourceLogicalAbi) else _EMPTY_SOURCE_ABI

    @property
    def swiglu_boundary(self) -> Slot[SwiGluBoundary]:
        return self.source.swiglu_boundary

    @property
    def native_kind(self) -> str:
        nk = domain_id_text(self.op.logical_attrs.native_kind)
        return nk if nk else domain_id_text(self.op.execution.lowering.native_kind)

    @property
    def group_axis(self) -> str:
        axis = self.op.logical_attrs.group_axis
        return axis.value.value if axis.present else ""

    @property
    def norm_weight_offset(self) -> float:
        offset = self.op.logical_attrs.norm_weight_offset
        semantics = self.op.semantics.value if self.op.semantics.present else None
        return offset.value_or(semantics.gamma_offset if isinstance(semantics, NormPointwiseSemantics) else 0.0)

    @property
    def norm_caller_weight_offset(self) -> float:
        return self.op.logical_attrs.norm_caller_weight_offset.value_or(0.0)

    @property
    def decode(self) -> bool:
        return self.op.role in DECODE_ROLES or (self.op.role == "mixed" and self.policy.role == "pd_decode")

    @property
    def combine(self) -> bool:
        return self.op.semantic_kind == "mc2_combine" or self.abi.comm_stage.text_or("") == "combine"
