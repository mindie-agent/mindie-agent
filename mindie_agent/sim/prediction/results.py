# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure immutable domain result and request records for the unified sim SDK.

[Role] Define typed request/evaluation value objects (``StepEvaluation``,
  ``ThreeTierEvaluation``, ``AlignedSequenceTable``, ``FusedPipelineSpec``,
  ``FusedPipelineDescriptor``, ``WaveBreakdown``, SLA/sweep/structure records)
  and deterministic recursive JSON freezing/materialization helpers.
[Invariants] Zero Excel/OOXML or Perfetto serialization code resides here.
  All public result dataclasses are frozen, slotted and finite-number checked.
  ``FusedPipelineSpec`` stays on ``OperatorPlan`` and never enters C11
  ``Stage`` metadata.
[Timeouts & Locks] Pure in-memory value construction and bounded recursive
  JSON projection; no I/O or locks.
[Side-Effect Policy] Never mutates caller mappings or input records.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict, runtime_checkable

from mindie_agent.contracts.abi_registry.symbols import (
    CANN_API_BACKEND,
    CANN_CALL_NAMESPACE,
    CANN_ENTRY_PREFIX,
)
from mindie_agent.sim.ir.bindings import ResolvedAbiCapability, validate_executable_abi
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import NativeCallDeclaration
from mindie_agent.sim.ir.op_execution_contracts import OpLoweringContract
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.abi import ProbedAbiEntry
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import PlainJsonValue
from mindie_agent.sim.schema.operators import (
    KERNEL_BACKENDS,
    KernelBackend,
    KernelBinding,
    KernelReadiness,
)
from mindie_agent.sim.schema.stack_contracts import StackValue
from mindie_agent.sim.schema.step import (
    ARCH20_TOKENS,
    ARCH22_TOKENS,
    ARCH35_TOKENS,
)
from mindie_agent.sim.schema.step import (
    FusedPipelineDescriptor as FusedPipelineDescriptor,
)
from mindie_agent.sim.schema.step import (
    FusedPipelineSpec as FusedPipelineSpec,
)
from mindie_agent.sim.schema.step import (
    OpOccurrence as OpOccurrence,
)
from mindie_agent.sim.schema.step import (
    PipelinePhase as PipelinePhase,
)
from mindie_agent.sim.schema.step import (
    WorkItem as WorkItem,
)

from .program.binding import _MetadataValue

if TYPE_CHECKING:
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan


def _device_kernel_launches(plan: PhysicalKernelPlan, rank: int) -> tuple[str, ...]:
    """Export the ordered Layer-3 launches sealed on a physical rank's ABI bindings."""
    for plan_rank, kernels in plan.kernels_by_rank:
        if plan_rank == rank:
            return tuple(name for kernel in kernels for name in kernel.abi_binding.device_kernel_expansion)
    raise ModelingError(f"device_kernel_launch_rank_missing:{rank}")


_TransportValue = (
    None | bool | int | float | str
    | tuple["_TransportValue", ...] | list["_TransportValue"]
    | dict[Hashable, "_TransportValue"]
)
_TransportRecord = dict[str, _TransportValue]


class _TransportReceiptFields(TypedDict, total=False):
    transport_obligations: _TransportRecord
    transport_bound_ms: float
    evaluated_group_ranks: list[list[int]] | None


_OperatorPayload = Mapping[str, "StackValue | Mapping[str, StackValue]"]
_PreparedMetaDiff = tuple[dict[str, "StackValue"], tuple[str, ...]]


class _OperatorCostRow(_TransportReceiptFields):
    physical_id: str
    operator: _OperatorPayload
    occurrences: int
    program: str
    declared_service: dict[str, float]
    service_delta: dict[str, float]
    duration_ms: float
    total_ms: float
    input_ready_ms: float
    service_before_input: dict[str, float]
    serviced: dict[str, float]
    peak_buffers: dict[str, float]
    peak_buffers_per_unit: dict[str, float]
    remaining_buffers: dict[str, float]
    live_tasks: int
    basis: dict[str, _MetadataValue]
    replica: NotRequired[int]
    cohort_id: NotRequired[str]
    warm_duration_ms: NotRequired[float]
    joint_native_service: NotRequired[dict[str, _MetadataValue]]
    analytical_reference_work: NotRequired[dict[str, float]]
    work_basis: NotRequired[str]
    service_regime: NotRequired[dict[str, _MetadataValue]]
    diagnostic_primitive: NotRequired[dict[str, PlainJsonValue]]
    communication: NotRequired[_MetadataValue]
    isolation_boundary: NotRequired[str]
    cohort_replicas: NotRequired[list[int]]
    cohort_duration_ms: NotRequired[float]
    service_attribution: NotRequired[str]
    local_copy_bytes: NotRequired[list[int]]


_COLLECTIVE_KERNEL_FAMILIES = frozenset({
    "allreduce", "allgather", "reducescatter", "reduce_scatter", "alltoall",
    "alltoallv", "mc2", "mc2_transport", "mc2_protocol", "dispatch", "combine",
    "collective", "hccl", "p2p", "tp_allreduce", "engram_ids", "engram_broadcast",
})
_LOGICAL_KERNEL_FAMILIES = frozenset({
    "barrier", "control", "noop", "idle", "wait", "sync", "event", "release", "tensor_view", "attention_metadata",
})
_BACKEND_STACK_PREFERENCE: Mapping[str, tuple[str, ...]] = MappingProxyType({
    CANN_CALL_NAMESPACE: (CANN_API_BACKEND, "ascend_custom_ops", "catlass", "third_party_wheel", "torch_npu"),
    "hccl": ("hccl_mc2", CANN_API_BACKEND), "mc2": ("hccl_mc2", CANN_API_BACKEND),
    "triton": ("triton", "third_party_wheel", "ascend_custom_ops"),
    "tilelang": ("third_party_wheel", "triton"), "torch_npu": ("torch_npu", CANN_API_BACKEND),
})
_NAMESPACE_TO_KERNEL_BACKEND: Mapping[str, KernelBackend] = MappingProxyType({
    CANN_CALL_NAMESPACE: "CANN", CANN_API_BACKEND: "CANN", "cann_kernel": "CANN",
    "hccl": "HCCL/MC2", "hccl_mc2": "HCCL/MC2", "mc2": "HCCL/MC2",
    "triton": "Triton", "tilelang": "TileLang", "ascendc": "AscendC", "catlass": "Catlass",
    "torch": "PyTorch-NPU", "torch_npu": "PyTorch-NPU",
    "ascend_custom_ops": "Custom-Ops", "third_party_wheel": "Custom-Ops",
    "host": "Host", "logical": "Logical", "view_reshape": "Logical",
})
_BANNED_LEGACY_DSL = "cann" + "bot"


_MULTI_KERNEL_AUXILIARY_SYMBOLS: frozenset[str] = frozenset({
    "Slice", "ViewCopy", "Cast", "MemSet", "TensorMove", "TransData", "IndexCheck",
})


def _ground_symbol_in_abi_registry(
    symbol: str, soc_arch: str, *, backend_stack: str, prefer_proposed: bool = False,
) -> tuple[str, str, str, SourceRef | None] | None:
    from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry

    registry = resolve_abi_registry()
    if not symbol or soc_arch not in registry.archs:
        return None
    snap = registry.get_snapshot(soc_arch)
    targets = {symbol, symbol if symbol.startswith(CANN_ENTRY_PREFIX) else f"{CANN_ENTRY_PREFIX}{symbol}"}
    cands = (
        [e for e in snap.entries if e.available_on_device and (e.abi_id in targets or e.symbol_or_kernel in targets)]
        or [
            e for e in snap.entries
            if e.available_on_device
            and symbol in e.device_kernel_expansion
            and (len(e.device_kernel_expansion) == 1 or symbol not in _MULTI_KERNEL_AUXILIARY_SYMBOLS)
        ]
    )
    if not cands:
        return None
    pref = _BACKEND_STACK_PREFERENCE.get(backend_stack, (CANN_API_BACKEND, "hccl_mc2", "triton", "ascend_custom_ops", "catlass", "third_party_wheel", "torch_npu"))
    want_track = "unmerged_pr" if prefer_proposed else "merged"

    def preference(entry: ProbedAbiEntry) -> tuple[int, int]:
        return (0 if entry.upstream_track == want_track else 1,
                pref.index(entry.backend_kind) if entry.backend_kind in pref else len(pref))

    best = min(cands, key=preference)
    best_preference = preference(best)
    if any(preference(entry) == best_preference and entry.device_kernel_expansion != best.device_kernel_expansion
           for entry in cands):
        return None
    launches = best.device_kernel_expansion
    return (launches[0], best.backend_kind, best.upstream_track, best.source_ref) if launches else None


@runtime_checkable
class _ResolvedKernelBinding(Protocol):
    @property
    def kernel_binding(self) -> KernelBinding | None: ...


@runtime_checkable
class _ResolvedSources(Protocol):
    @property
    def sources(self) -> Sequence[SourceRef]: ...


def _node_binding_label(lowering: OpLoweringContract, fallback: str) -> str:
    for text in (
        lowering.implementation.value if lowering.implementation.present else "",
        lowering.kernel.value.value if lowering.kernel.present else "",
        lowering.aclnn_symbol.value.value if lowering.aclnn_symbol.present else "",
        lowering.native_kind.value.value if lowering.native_kind.present else "",
    ):
        if text:
            return text
    return fallback


def _resolve_kernel_binding_logical(
    node: LogicalOpNode | PhysicalKernelOp | None, *, family: str, implementation: str, arch_family: str,
    resolved: _ResolvedKernelBinding | _ResolvedSources | None = None, abi: ResolvedAbiCapability | None = None,
    require_executable: bool = False, recipe_hint: str = "",
) -> KernelBinding | None:
    if isinstance(node, PhysicalKernelOp):
        abi, family, implementation = abi or node.abi_binding, family or node.family, implementation or node.abi_binding.implementation_id
    if abi is not None:
        try:
            binding = validate_executable_abi(abi)
        except ValueError as exc:
            if require_executable:
                raise ModelingError(f"unresolved_executable_kernel_binding:{abi.implementation_id}") from exc
            return None
        if binding.abi_verification_basis in {"caller_unverified", "composite_fallback"} or not binding.device_kernel_expansion:
            if require_executable:
                code = "unverified_executable_kernel_binding" if binding.abi_verification_basis in {"caller_unverified", "composite_fallback"} else "missing_device_kernel_expansion"
                raise ModelingError(f"{code}:{binding.implementation_id}")
            return None
        return KernelBinding(
            kernel_id=binding.device_kernel_expansion[0],
            backend=_NAMESPACE_TO_KERNEL_BACKEND.get(binding.launch_path) or "Custom-Ops",
            arch_family=arch_family,
            readiness="proposed_pr" if binding.abi_verification_basis == "proposed_pr" else "shipping",
            recipe_id=binding.implementation_id,
        )
    if require_executable:
        raise ModelingError(f"canonical_executable_abi_required:{implementation}")
    if isinstance(resolved, _ResolvedKernelBinding) and isinstance(resolved_binding := resolved.kernel_binding, KernelBinding):
        return resolved_binding
    logical = node if isinstance(node, LogicalOpNode) else None
    lowering = logical.execution.lowering if logical is not None else OpLoweringContract()
    fam = str(family or (logical.semantic_kind if logical is not None else "") or "").strip().lower()
    impl = str(implementation or "").strip()
    recipe = str(recipe_hint or _node_binding_label(lowering, impl)).strip()
    arch_norm = str(arch_family or "Arch22").strip() or "Arch22"
    arch_up = arch_norm.upper()
    soc_arch = "A5" if arch_up in ARCH35_TOKENS else ("A3" if arch_up in ARCH22_TOKENS else ("A2" if arch_up in ARCH20_TOKENS else arch_up))
    res_sources = resolved.sources if isinstance(resolved, _ResolvedSources) else ()
    src_ref = res_sources[0] if (res_sources and isinstance(res_sources[0], SourceRef)) else None
    if fam in _LOGICAL_KERNEL_FAMILIES or (logical is not None and logical.source_boundary == "call"):
        return KernelBinding(
            kernel_id=fam or "logical_op", backend="Logical", arch_family=arch_norm, readiness="shipping",
            source_ref=Slot.of(src_ref) if src_ref is not None else Slot(), recipe_id=recipe,
        )
    call = lowering.native_call.value_or(NativeCallDeclaration())
    symbol = (
        (lowering.aclnn_symbol.value.value if lowering.aclnn_symbol.present else "")
        or lowering.abi_id.value_or("") or call.abi_id.value_or("")
        or (lowering.native_kind.value.value if lowering.native_kind.present else "")
        or (lowering.native_kinds[0].value if lowering.native_kinds else "")
        or (call.native_kinds[0] if call.native_kinds else "")
    )
    if not symbol:
        return None
    readiness: KernelReadiness = "synthesized_target" if impl.startswith("rewrite_formula:") else "shipping"
    abi_bk = ""
    if readiness not in {"synthesized_target", "tiler_extension"}:
        grounded = _ground_symbol_in_abi_registry(symbol, soc_arch, backend_stack=CANN_CALL_NAMESPACE, prefer_proposed=False)
        if grounded is None:
            return None
        symbol, abi_bk, g_track, g_src = grounded
        src_ref, readiness = src_ref or g_src, ("proposed_pr" if g_track == "unmerged_pr" else "shipping")
    if not symbol or _BANNED_LEGACY_DSL in symbol.lower():
        return None
    sym_low = symbol.lower()
    backend: KernelBackend = (
        _NAMESPACE_TO_KERNEL_BACKEND.get(abi_bk)
        or ("HCCL/MC2" if (fam in _COLLECTIVE_KERNEL_FAMILIES or sym_low.startswith(("hccl", "hcom_", "mc2")))
            else "Catlass" if sym_low.startswith("catlass.") else "TileLang" if sym_low.startswith(("dsl.", "tilelang."))
            else "Triton" if sym_low.startswith(("triton.", "_triton")) else "PyTorch-NPU" if sym_low.startswith(("torch_npu.", "torch."))
            else "Host" if fam in {"host", "h2d", "d2h", "engram_rh2d"} else "CANN")
    )
    return KernelBinding(
        kernel_id=symbol, backend=(backend if backend in KERNEL_BACKENDS else "CANN"), arch_family=arch_norm,
        readiness=readiness, source_ref=Slot.of(src_ref) if src_ref is not None else Slot(), recipe_id=recipe,
    )


def resolve_operator_kernel_binding(
    op: LogicalOpNode | PhysicalKernelOp | None, *, family: str, implementation: str, arch_family: str,
    resolved: _ResolvedKernelBinding | _ResolvedSources | None = None, abi: ResolvedAbiCapability | None = None,
    require_executable: bool = False,
) -> KernelBinding | None:
    """Resolve an immutable truthful hardware ``KernelBinding`` from ABI/registry evidence."""
    return _resolve_kernel_binding_logical(
        op, family=family, implementation=implementation, arch_family=arch_family,
        resolved=resolved, abi=abi, require_executable=require_executable,
    )
